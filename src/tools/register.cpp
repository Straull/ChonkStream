// register.cpp - the routes of the capabilities lane (contract B3, B4), registered through hooks.h.
//
//   GET  /api/tools                       the enabled tools as OpenAI tool objects (sorted by name) + meta
//   GET  /api/tools/settings              tools.json
//   PUT  /api/tools/settings              replace it (the whole object; folders must exist)
//   POST /api/tools/call                  {"call_id","name","arguments","conversation_id","project_id","untrusted","program"} -> done | needs_approval
//   GET  /api/tools/untrusted/{conversation}   the text from outside a conversation holds: tier, sources, flagged passages
//   GET  /api/tools/approvals             pending approvals
//   POST /api/tools/approvals/{id}        {"decision":"allow_once"|"allow_always"|"allow_chat"|"deny"}
//   GET, DELETE /api/tools/programs/{conversation}   do the programs of this chat run without a question? DELETE: ask again
//   DELETE /api/tools/programs            ask again in every chat
//   GET  /api/tools/audit?limit=100       latest audit lines first
//   GET  /api/mcp/servers                 the MCP servers of mcp.json, their state, and the review of a server that waits
//   POST /api/mcp/approvals/{id}          {"decision":"approve"|"deny"}: the answer to such a review. It can only confirm
//                                         exactly what the review shows; no route adds or edits a server
//   GET  /api/retrieval/indexes           local retrieval indexes (B6); POST builds one (202)
//   GET  /api/retrieval/indexes/{name}    one index; DELETE removes it
//   POST /api/retrieval/indexes/{name}/query   {"query","k","max_tokens"} -> results + <sources> context
//   POST /api/pdf/render                  PDF pages for the vision path (B7): 501 not_implemented in this build (the
//                                         toolchain has no Windows.Data.Pdf headers)
#include "register.h"

#include <cctype>
#include <cstdlib>
#include <thread>

#include "../mcp/client.h"
#include "../mcp/server.h"
#include "../retrieval/index.h"
#include "../server/hooks.h"
#include "../server/remote.h"
#include "exec.h"
#include "settings.h"
#include "taint.h"
#include "tjson.h"
#include "toolbox.h"

namespace nc::caps {

void set_data_dir(const std::string& dir) { tools::set_data_dir(dir); }
void set_tools(bool on) { tools::set_tools_switch(on); }
void start_mcp(bool on) {
    // access entries left by a sandbox broker that died (crash, power loss) are removed at every server start, on a
    // thread of its own; the first sandboxed program waits for it (sandbox_cleanup_once)
    std::thread([] {
        tools::sandbox_cleanup_once();
        tools::program_leftovers_remove(tools::widen(tools::data_dir() + "\\tools\\run"));      // texts of a chat do not stay after a crash
    }).detach();
    mcp::start(on);
}
void stop_mcp() { mcp::stop(); }

namespace {

using hooks::HttpCall;
using hooks::HttpReply;

void json_reply(HttpReply& r, int status, std::string body) {
    r.status = status;
    r.content_type = "application/json";
    r.body = std::move(body);
    r.headers.push_back({"Cache-Control", "no-store"});
}
bool method_not_allowed(HttpReply& r, const char* allow) {
    r = hooks::error_reply(405, std::string("method not allowed (allowed: ") + allow + ")");
    r.headers.push_back({"Allow", allow});
    return true;
}
bool is_get(const HttpCall& c) { return c.method == "GET" || c.method == "HEAD"; }
std::string query_param(const std::string& q, const std::string& key) {
    size_t p = 0;
    while (p <= q.size()) {
        size_t e = q.find('&', p);
        if (e == std::string::npos) e = q.size();
        std::string kv = q.substr(p, e - p);
        size_t eq = kv.find('=');
        if (kv.substr(0, eq) == key) return eq == std::string::npos ? "" : kv.substr(eq + 1);
        p = e + 1;
    }
    return "";
}
bool valid_id(const std::string& s, size_t max) {
    if (s.empty() || s.size() > max) return false;
    for (char c : s) if (!(isalnum((unsigned char)c) || c == '_' || c == '-')) return false;
    return true;
}

bool tools_route(const HttpCall& c, HttpReply& r) {
    const std::string& p = c.path;
    if (p == "/api/tools") {
        if (!is_get(c)) return method_not_allowed(r, "GET");
        std::string list = tools::tools_list_json(c.page), err;
        if (tj::Value all; c.closed && tj::parse(list, all, err)) {      // another computer: without the tools that are closed to it
            tj::Value open = tj::Value::array(), meta = tj::Value::object();
            for (const tj::Value& t : all.get("tools")->a) {
                const std::string n = t.get("function")->str_or("name", "");
                if (tools::tool_reach(n) & c.closed) continue;
                open.push(t);
                if (const tj::Value* m = all.get("meta")->get(n)) meta.set(n, *m);
            }
            all.set("tools", open);
            all.set("meta", meta);
            list = all.dump();
        }
        json_reply(r, 200, list);
        return true;
    }
    if (p == "/api/tools/settings") {
        if (is_get(c)) {
            std::string le = tools::load_error();
            if (!le.empty()) { r = hooks::error_reply(500, le + " (store valid settings with PUT /api/tools/settings)", "invalid_settings"); return true; }
            json_reply(r, 200, tools::settings_get().to_json().dump());
            return true;
        }
        if (c.method != "PUT") return method_not_allowed(r, "GET, PUT");
        tj::Value j;
        std::string err;
        if (!tj::parse(c.body, j, err)) { r = hooks::error_reply(400, "malformed JSON body: " + err, "invalid_json"); return true; }
        tools::Settings st;
        if (!tools::settings_put(j, st, err)) { r = hooks::error_reply(err == "cannot write tools.json" ? 500 : 400, err); return true; }
        tools::programs_settings_changed(st);
        json_reply(r, 200, st.to_json().dump());
        return true;
    }
    if (p == "/api/tools/call") {
        if (c.method != "POST") return method_not_allowed(r, "POST");
        tj::Value j;
        std::string err;
        if (!tj::parse(c.body, j, err) || !j.is_obj()) { r = hooks::error_reply(400, "the body must be a JSON object", "invalid_json"); return true; }
        const tj::Value* name = j.get("name");
        if (!name || !name->is_str() || name->s.empty() || name->s.size() > 128) {
            r = hooks::error_reply(400, "\"name\" must be a tool name"); return true;
        }
        if (const unsigned shut = tools::tool_reach(name->s) & c.closed) {
            r = hooks::error_reply(403, "closed to other computers: " + remote::names(shut), "closed_to_remote"); return true;
        }
        std::string args;
        if (const tj::Value* a = j.get("arguments"); a && !a->is_null()) {
            if (a->is_str()) args = a->s;
            else if (a->is_obj()) args = a->dump();
            else { r = hooks::error_reply(400, "\"arguments\" must be a JSON string"); return true; }
        }
        std::string call_id = j.str_or("call_id", "");
        if (!call_id.empty() && !valid_id(call_id, 64)) { r = hooks::error_reply(400, "\"call_id\" must match ^[A-Za-z0-9_-]{1,64}$"); return true; }
        std::string conv = j.str_or("conversation_id", "");
        if (conv.size() > 128) { r = hooks::error_reply(400, "\"conversation_id\" is too long"); return true; }
        std::string project = j.str_or("project_id", "");
        if (!project.empty() && !tools::valid_project_id(project)) { r = hooks::error_reply(400, "\"project_id\" must match ^[A-Za-z0-9_-]{1,64}$"); return true; }
        tools::From from{c.page, nullptr, c.gone};
        if (const tj::Value* g = j.get("program")) {
            auto in = std::make_shared<tools::ProgramInput>();
            if (name->s != "run_python") { r = hooks::error_reply(400, "\"program\" is only for run_python"); return true; }
            if (!tools::program_input_parse(*g, *in, err)) { r = hooks::error_reply(400, err); return true; }
            from.program = in;
        }
        json_reply(r, 200, tools::tool_call(call_id, name->s, args, conv, project, j.get("untrusted"), nullptr, &from));
        return true;
    }
    if (p.rfind("/api/tools/untrusted/", 0) == 0) {
        if (!is_get(c)) return method_not_allowed(r, "GET");
        std::string conv = p.substr(21);
        if (!valid_id(conv, 64)) { r = hooks::error_reply(400, "invalid conversation id"); return true; }
        json_reply(r, 200, std::string("{\"tier\":\"") + (taint::tainted(conv) ? "strict" : "normal") + "\",\"untrusted\":" + taint::card_json(conv) + "}");
        return true;
    }
    if (p == "/api/tools/programs" || p.rfind("/api/tools/programs/", 0) == 0) {
        if (p == "/api/tools/programs") {
            if (c.method != "DELETE") return method_not_allowed(r, "DELETE");
            json_reply(r, 200, "{\"ended\":" + std::to_string(tools::programs_ask_again_all()) + "}");
            return true;
        }
        const std::string conv = p.substr(20);
        if (!is_get(c) && c.method != "DELETE") return method_not_allowed(r, "GET, DELETE");
        if (!valid_id(conv, 128)) { r = hooks::error_reply(400, "invalid conversation id"); return true; }
        json_reply(r, 200, is_get(c) ? tools::programs_json(conv) : tools::programs_ask_again(conv));
        return true;
    }
    if (p == "/api/tools/approvals") {
        if (!is_get(c)) return method_not_allowed(r, "GET");
        json_reply(r, 200, tools::approvals_json(c.page));
        return true;
    }
    if (p.rfind("/api/tools/approvals/", 0) == 0) {
        std::string id = p.substr(21);
        if (c.method != "POST") return method_not_allowed(r, "POST");
        if (!valid_id(id, 64)) { r = hooks::error_reply(404, "no pending approval with this id", "approval_not_found"); return true; }
        tj::Value j;
        std::string err;
        if (!tj::parse(c.body, j, err) || !j.is_obj()) { r = hooks::error_reply(400, "the body must be a JSON object", "invalid_json"); return true; }
        int status = 200;
        const std::string decision = j.str_or("decision", "");
        if (c.closed) {
            // "always allow" is a setting; and the question may be about a tool that is closed to this visitor
            unsigned need = decision == "allow_always" ? (unsigned)guard::F_Settings : 0u;
            tj::Value open;
            if (tj::parse(tools::approvals_json(), open, err))
                for (const tj::Value& q : open.get("data")->a) if (q.str_or("approval_id", "") == id && decision != "deny") need |= tools::tool_reach(q.str_or("tool", ""));
            if (need & c.closed) { r = hooks::error_reply(403, "closed to other computers: " + remote::names(need & c.closed), "closed_to_remote"); return true; }
        }
        std::string body = tools::approval_decide(id, decision, status, {c.page, nullptr, c.gone});
        json_reply(r, status, body);
        return true;
    }
    if (p == "/api/tools/audit") {
        if (!is_get(c)) return method_not_allowed(r, "GET");
        std::string l = query_param(c.query, "limit");
        int limit = l.empty() ? 100 : atoi(l.c_str());
        json_reply(r, 200, tools::audit_json(limit <= 0 ? 100 : limit, !(c.closed & guard::F_Never)));
        return true;
    }
    return false;
}

bool mcp_route(const HttpCall& c, HttpReply& r) {
    if (c.path.rfind("/api/mcp/approvals/", 0) == 0) {
        if (c.method != "POST") return method_not_allowed(r, "POST");
        std::string id = c.path.substr(19), err;
        if (!valid_id(id, 64)) { r = hooks::error_reply(404, "no MCP server waits for this approval", "approval_not_found"); return true; }
        tj::Value j;
        if (!tj::parse(c.body, j, err) || !j.is_obj()) { r = hooks::error_reply(400, "the body must be a JSON object", "invalid_json"); return true; }
        std::string d = j.str_or("decision", "");
        if (d != "approve" && d != "deny") { r = hooks::error_reply(400, "decision must be approve or deny"); return true; }
        int st = mcp::review_decide(id, d == "approve", err);
        if (st != 200) { r = hooks::error_reply(st, err, st == 404 ? "approval_not_found" : ""); return true; }
        json_reply(r, 200, "{\"status\":\"" + std::string(d == "approve" ? "approved" : "denied") + "\"}");
        return true;
    }
    if (c.path != "/api/mcp/servers") {
        if (c.path == "/api/mcp") { r = hooks::error_reply(404, "unknown route (see /api/mcp/servers)", "not_found"); return true; }
        return false;
    }
    if (!is_get(c)) return method_not_allowed(r, "GET");
    json_reply(r, 200, mcp::servers_json());
    return true;
}

bool retrieval_route(const HttpCall& c, HttpReply& r) {
    const std::string base = "/api/retrieval/indexes";
    const std::string& p = c.path;
    if (p == "/api/retrieval") { r = hooks::error_reply(404, "unknown route (see /api/retrieval/indexes)", "not_found"); return true; }
    if (p.rfind(base, 0) != 0 || (p.size() > base.size() && p[base.size()] != '/')) return false;
    int status = 200;
    auto body_obj = [&](tj::Value& j) {
        std::string err;
        if (!tj::parse(c.body, j, err) || !j.is_obj()) { r = hooks::error_reply(400, "the body must be a JSON object", "invalid_json"); return false; }
        return true;
    };
    if (p == base || p == base + "/") {
        if (is_get(c)) { json_reply(r, 200, retrieval::list_indexes()); return true; }
        if (c.method != "POST") return method_not_allowed(r, "GET, POST");
        tj::Value j;
        if (!body_obj(j)) return true;
        std::string b = retrieval::create_index(j, status);
        json_reply(r, status, b);
        return true;
    }
    std::string rest = p.substr(base.size() + 1);
    size_t sl = rest.find('/');
    std::string name = rest.substr(0, sl);
    std::string tail = sl == std::string::npos ? "" : rest.substr(sl);
    if (tail.empty()) {
        if (is_get(c)) { std::string b = retrieval::get_index(name, status); json_reply(r, status, b); return true; }
        if (c.method != "DELETE") return method_not_allowed(r, "GET, DELETE");
        std::string b = retrieval::delete_index(name, status);
        json_reply(r, status, b);
        return true;
    }
    if (tail == "/query") {
        if (c.method != "POST") return method_not_allowed(r, "POST");
        tj::Value j;
        if (!body_obj(j)) return true;
        std::string b = retrieval::query_index(name, j, status);
        json_reply(r, status, b);
        return true;
    }
    r = hooks::error_reply(404, "unknown route", "not_found");
    return true;
}

// B7: Windows.Data.Pdf through the raw WinRT ABI needs the windows.data.pdf.h interface header, which the toolchain
// of this build does not have; the route therefore answers the documented 501 (the page hides its PDF control).
bool pdf_route(const HttpCall& c, HttpReply& r) {
    if (c.path != "/api/pdf/render") {
        if (c.path == "/api/pdf") { r = hooks::error_reply(404, "unknown route (see /api/pdf/render)", "not_found"); return true; }
        return false;
    }
    if (c.method != "POST") return method_not_allowed(r, "POST");
    r = hooks::error_reply(501, "PDF rendering is not available in this build (no Windows.Data.Pdf interface headers in its toolchain)",
                           "not_implemented");
    return true;
}

bool register_retrieval_tool() {
    tools::ToolDef d;
    d.name = "retrieval_search";
    d.risk = "read";
    d.offered = [](const tools::Settings& s) { return !s.folders.empty() && !retrieval::ready_names().empty(); };
    d.description = [](const tools::Settings&) {
        std::string names;
        for (auto& n : retrieval::ready_names()) { if (!names.empty()) names += ", "; names += n; }
        return "Search a local index of the user's files (lexical, BM25) and return the best passages as numbered "
               "<source> blocks. Cite the sources you use as [1], [2]. Indexes: " + names + ".";
    };
    d.parameters = [](const tools::Settings&) {
        return std::string(R"({"type":"object","properties":{"index":{"type":"string"},"query":{"type":"string"},"k":{"type":"integer","minimum":1,"maximum":50,"default":8}},"required":["query"]})");
    };
    d.run = [](const tools::Settings& s, const tj::Value& a, const tools::CallCtx&) { return retrieval::search_tool(s, a); };
    tools::add_tool(std::move(d));
    return true;
}

const bool registered_tools = hooks::add_route("/api/tools", tools_route);
const bool registered_mcp = hooks::add_route("/api/mcp", mcp_route);
const bool registered_mcp_feature = hooks::add_feature("mcp", [] { return mcp::switch_on(); });
const bool registered_mcp_health = hooks::add_health([] { return mcp::health_json(); });
const bool registered_retrieval = hooks::add_route("/api/retrieval", retrieval_route);
const bool registered_pdf = hooks::add_route("/api/pdf", pdf_route);
const bool registered_retrieval_tool = register_retrieval_tool();
const bool registered_retrieval_feature = hooks::add_feature("retrieval", [] { return tools::tools_switch() && tools::settings_get().enabled; });
const bool registered_pdf_feature = hooks::add_feature("pdf", [] { return false; });
const bool registered_switch = hooks::add_feature("tools_switch", [] { return tools::tools_switch(); });      // --tools; "tools" also needs tools.json
const bool registered_feature = hooks::add_feature("tools", [] { return tools::tools_switch() && tools::settings_get().enabled; });

} // namespace
} // namespace nc::caps
