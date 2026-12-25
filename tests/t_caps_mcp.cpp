// t_caps_mcp.cpp - self-checking test of the capabilities lane, stage 2 (contract B5, B8): the MCP client against
// three servers written for this test, and "nc mcp" against a mock of nc serve. No model, no GPU, no network beyond
// 127.0.0.1, nothing downloaded.
//
//   * stdio server 1: tests/mcp_test_server.ps1 (Windows PowerShell), two pages of tools, an error result, an image part;
//   * the same script as a server that hangs, that ends by itself, and one started by a .cmd with spaces in its path and arguments;
//   * HTTP server: a streamable-HTTP MCP endpoint served here (JSON and SSE answers, Mcp-Session-Id, a forgotten session);
//   * this program itself as a local server: refused, its folder is the engine folder (never opened to a sandbox);
//   * nc mcp called directly, forwarding to a mock nc serve served here.
// Local servers run in the sandbox, which never opens the engine folder: SCRATCH_DIR must be outside the source tree
// (default: nc-check-tmp next to it, or the folder of NC_CHECK_TMP; removed at the end).
// Calls go through the /api/tools routes (hooks::routes()), as nc serve does, approvals included.
//
//   t_caps_mcp [SCRATCH_DIR]                 prints "ALL: PASS" and returns 0 on success
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <winsock2.h>
#include <windows.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>

#include "mcp/client.h"
#include "mcp/server.h"
#include "server/hooks.h"
#include "server/http.h"
#include "net/egress_text.h"
#include "tools/settings.h"
#include "tools/tjson.h"
#include "tools/toolbox.h"

using namespace nc;

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                                              \
    do {                                                                           \
        g_checks++;                                                                \
        if (!(c)) {                                                                \
            g_fail++;                                                              \
            printf("  FAIL %s:%d: %s | ", __FILE__, __LINE__, #c);                 \
            printf(__VA_ARGS__);                                                   \
            printf("\n");                                                          \
        }                                                                          \
    } while (0)

static hooks::HttpReply route(const std::string& method, const std::string& target, const std::string& body = "") {
    hooks::HttpCall c;
    c.method = method;
    size_t q = target.find('?');
    c.path = target.substr(0, q);
    c.query = q == std::string::npos ? "" : target.substr(q + 1);
    c.body = body;
    c.engine_ready = true;
    hooks::HttpReply r;
    for (auto& rt : hooks::routes())
        if (c.path == rt.prefix || c.path.rfind(rt.prefix + "/", 0) == 0)
            if (rt.fn(c, r)) return r;
    r.status = 404;
    r.body = "{}";
    return r;
}
static tj::Value J(const std::string& s) {
    tj::Value v;
    std::string e;
    if (!tj::parse(s, v, e)) printf("  (unparsable JSON: %s: %.200s)\n", e.c_str(), s.c_str());
    return v;
}
// the text of a tool between the markers of the engine ("" when it is not marked)
static std::string inner(const tj::Value& r) {
    std::string c = r.str_or("content", "");
    if (c.find("<untrusted_content id=\"") == std::string::npos) return "";
    c = net::unwrap_untrusted(c);
    if (!c.empty() && c.back() == '\n') c.pop_back();       // the marker starts on its own line
    return c;
}
static tj::Value call(const std::string& name, const std::string& args) {
    auto r = route("POST", "/api/tools/call", "{\"name\":" + tj::quoted(name) + ",\"arguments\":" + tj::quoted(args) + ",\"conversation_id\":\"conv_mcp\"}");
    return J(r.body);
}
static tj::Value decide(const tj::Value& pending, const std::string& d) {
    auto r = route("POST", "/api/tools/approvals/" + pending.str_or("approval_id", ""), "{\"decision\":" + tj::quoted(d) + "}");
    return J(r.body);
}
// a call that must ask first; approves it with decision d and returns the done object
static tj::Value call_approved(const std::string& name, const std::string& args, const std::string& d = "allow_once", std::string* summary = nullptr) {
    tj::Value r = call(name, args);
    if (r.str_or("status", "") != "needs_approval") { printf("  (%s did not ask: %s)\n", name.c_str(), r.dump().c_str()); return r; }
    if (summary) *summary = r.str_or("summary", "");
    return decide(r, d);
}
static void write_file(const std::string& p, const std::string& s) {
    FILE* f = _wfopen(tools::widen(p).c_str(), L"wb");
    if (f) { fwrite(s.data(), 1, s.size(), f); fclose(f); }
}
static std::string read_text(const std::string& p) {
    std::string s;
    if (FILE* f = _wfopen(tools::widen(p).c_str(), L"rb")) { char b[4096]; for (size_t n; (n = fread(b, 1, sizeof b, f)) > 0;) s.append(b, n); fclose(f); }
    return s;
}
static std::string exe_path() {
    wchar_t b[32768];
    DWORD n = GetModuleFileNameW(nullptr, b, 32768);
    return tools::narrow(std::wstring(b, n));
}
static const tj::Value* server_entry(const tj::Value& list, const std::string& name) {
    if (const tj::Value* d = list.get("data"); d && d->is_arr())
        for (auto& s : d->a) if (s.str_or("name", "") == name) return &s;
    return nullptr;
}
static std::string tool_names(const tj::Value* s) {
    std::string o;
    if (!s) return o;
    if (const tj::Value* t = s->get("tools"); t && t->is_arr())
        for (auto& x : t->a) { if (!o.empty()) o += ","; o += x.s; }
    return o;
}
static std::string last_user(const tj::Value& body) {
    std::string u;
    if (const tj::Value* m = body.get("messages"); m && m->is_arr())
        for (auto& x : m->a) if (x.str_or("role", "") == "user") u = x.str_or("content", "");
    return u;
}

// ---------------------------------------------------------------------------------------------- the HTTP MCP server
static std::atomic<int> g_inits{0}, g_deletes{0};
static std::atomic<bool> g_forget{false};
static std::string g_session;
static std::mutex g_sess_mu;

static void mcp_http(http::Request& rq, http::Exchange& ex) {
    if (rq.path != "/mcp") { ex.respond(404, "text/plain", "no"); return; }
    const std::string* sh = rq.header("mcp-session-id");
    if (rq.method == "DELETE") { g_deletes++; ex.respond(200, "text/plain", ""); return; }
    if (rq.method != "POST") { ex.respond(405, "text/plain", ""); return; }
    const std::string* acc = rq.header("accept");
    if (!acc || acc->find("text/event-stream") == std::string::npos || acc->find("application/json") == std::string::npos) {
        ex.respond(406, "text/plain", "bad Accept"); return;
    }
    tj::Value m = J(rq.body);
    std::string method = m.str_or("method", "");
    const tj::Value* id = m.get("id");
    auto result = [&](const tj::Value& r) {
        tj::Value o = tj::Value::object();
        o.set("jsonrpc", tj::Value::string("2.0"));
        o.set("id", *id);
        o.set("result", r);
        return o.dump();
    };
    if (method == "initialize") {
        g_inits++;
        std::string sid;
        { std::lock_guard<std::mutex> g(g_sess_mu); g_session = "sess-" + std::to_string(g_inits.load()); sid = g_session; }
        g_forget = false;
        ex.respond(200, "application/json", result(J(R"({"protocolVersion":"2025-06-18","capabilities":{"tools":{}},"serverInfo":{"name":"http-test","version":"1"}})")),
                   {{"Mcp-Session-Id", sid}});
        return;
    }
    {
        std::lock_guard<std::mutex> g(g_sess_mu);
        if (!sh || *sh != g_session || g_forget) { ex.respond(404, "text/plain", "unknown session"); return; }
    }
    const std::string* pv = rq.header("mcp-protocol-version");
    if (!pv || *pv != "2025-06-18") { ex.respond(400, "text/plain", "missing MCP-Protocol-Version"); return; }
    if (!id) { ex.respond(202, "text/plain", ""); return; }      // notifications
    if (method == "tools/list") {
        std::string ev = "event: message\ndata: " +
                         result(J(R"({"tools":[{"name":"search","description":"Search the test index.","inputSchema":{"type":"object","properties":{"q":{"type":"string"},"max_results":{"type":"integer"}},"required":["q"]}}]})")) + "\n\n";
        ex.respond(200, "text/event-stream", ev);
        return;
    }
    if (method == "tools/call") {
        const tj::Value* p = m.get("params");
        const tj::Value* a = p ? p->get("arguments") : nullptr;
        std::string q = a ? a->str_or("q", "?") : "?";
        long long n = a ? (long long)a->int_or("max_results", -1) : -1;
        tj::Value r = tj::Value::object();
        tj::Value c = tj::Value::array();
        tj::Value part = tj::Value::object();
        part.set("type", tj::Value::string("text"));
        part.set("text", tj::Value::string("results for " + q + " (" + std::to_string(n) + ")"));
        c.push(part);
        r.set("content", c);
        // a progress notification first, then the answer, in CRLF-framed events (both framings are legal)
        std::string ev = "event: message\r\ndata: {\"jsonrpc\":\"2.0\",\"method\":\"notifications/progress\",\"params\":{\"progress\":1}}\r\n\r\n"
                         "event: message\r\ndata: " + result(r) + "\r\n\r\n";
        ex.respond(200, "text/event-stream", ev);
        return;
    }
    tj::Value o = J("{\"jsonrpc\":\"2.0\",\"error\":{\"code\":-32601,\"message\":\"no\"}}");
    o.set("id", *id);
    ex.respond(200, "application/json", o.dump());
}

// ---------------------------------------------------------------------------------------------- the mock nc serve
static std::atomic<bool> g_loading{false};
static void mock_serve(http::Request& rq, http::Exchange& ex) {
    if (rq.path == "/health") {
        ex.respond(200, "application/json", g_loading ? R"({"status":"loading","loading":{"phase":"experts","progress":0.42}})" : R"({"status":"ok"})");
        return;
    }
    const std::string* au = rq.header("authorization");
    if (!au || *au != "Bearer k1") { ex.respond(401, "application/json", R"({"error":{"message":"missing or invalid API key","type":"authentication_error","param":null,"code":"invalid_api_key"}})"); return; }
    if (g_loading) {
        ex.respond(503, "application/json", R"({"error":{"message":"the model is loading","type":"overloaded_error","param":null,"code":"model_loading"}})", {{"Retry-After", "2"}});
        return;
    }
    tj::Value b = J(rq.body);
    if (rq.path == "/v1/chat/completions") {
        std::string sys;
        if (const tj::Value* m = b.get("messages"); m && m->is_arr() && !m->a.empty() && m->a[0].str_or("role", "") == "system") sys = m->a[0].str_or("content", "");
        if (last_user(b) == "slow") std::this_thread::sleep_for(std::chrono::milliseconds(500));
        std::string content = "echo[" + b.str_or("reasoning_effort", "?") + "," + std::to_string((long long)b.int_or("max_tokens", -1)) +
                              (sys.empty() ? "" : ",sys=" + sys) + (b.bool_or("stream", true) ? ",stream" : "") + "]:" + last_user(b);
        tj::Value r = J(R"({"object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant"},"finish_reason":"stop"}]})");
        if (last_user(b) == "think long") {          // the limit was reached before the answer began
            r.get("choices")->a[0].set("finish_reason", tj::Value::string("length"));
            content = "";
        }
        r.get("choices")->a[0].get("message")->set("content", tj::Value::string(content));
        ex.respond(200, "application/json", r.dump());
        return;
    }
    if (rq.path == "/v1/tokenize") {
        ex.respond(200, "application/json", "{\"object\":\"tokenize\",\"count\":" + std::to_string(b.str_or("text", "").size()) + "}");
        return;
    }
    ex.respond(404, "application/json", R"({"error":{"message":"unknown route","type":"not_found_error","param":null,"code":"not_found"}})");
}

int main(int argc, char** argv) {
    std::string exe = exe_path();
    std::string root = exe.substr(0, exe.find_last_of('\\'));
    root = root.substr(0, root.find_last_of('\\'));           // <worktree>\build -> <worktree>
    const char* tmp = getenv("NC_CHECK_TMP");
    std::string scratch = argc > 1 ? std::string(argv[1]) : (tmp ? std::string(tmp) : root.substr(0, root.find_last_of('\\')) + "\\nc-check-tmp") + "\\mcp";
    for (auto& c : scratch) if (c == '/') c = '\\';
    system(("cmd /c if exist \"" + scratch + "\" rmdir /s /q \"" + scratch + "\"").c_str());
    tools::make_dirs(scratch + "\\data");
    tools::set_data_dir(scratch + "\\data");
    std::string allowed = scratch + "\\allowed", outside = scratch + "\\outside";
    tools::make_dirs(allowed);
    tools::make_dirs(outside);
    write_file(allowed + "\\a.txt", "hello file\n");
    write_file(outside + "\\secret.txt", "secret\n");
    system(("cmd /c mklink /J \"" + allowed + "\\link\" \"" + outside + "\" >nul").c_str());

    std::string srv = scratch + "\\srv", script = srv + "\\mcp_test_server.ps1";
    tools::make_dirs(srv);
    CHECK(CopyFileW(tools::widen(root + "\\tests\\mcp_test_server.ps1").c_str(), tools::widen(script).c_str(), FALSE), "copy of the test server");

    http::Options ho;
    ho.port = 0;
    http::Server mcp_srv(ho, mcp_http), serve_srv(ho, mock_serve);
    std::string e1 = mcp_srv.start(), e2 = serve_srv.start();
    CHECK(e1.empty() && e2.empty(), "%s %s", e1.c_str(), e2.c_str());
    std::string mcp_url = "http://127.0.0.1:" + std::to_string(mcp_srv.port()) + "/mcp";
    std::string serve_url = "http://127.0.0.1:" + std::to_string(serve_srv.port());

    printf("--- mcp.json\n");
    {
        std::vector<mcp::ServerConf> cs;
        std::string err;
        CHECK(!mcp::parse_config(R"({"mcpServers":{"x":{"type":"sse","url":"http://a/"}}})", cs, err) && err.find("not supported") != std::string::npos, "%s", err.c_str());
        CHECK(!mcp::parse_config(R"({"mcpServers":{"x":{"args":["a"]}}})", cs, err) && err.find("needs \"command\"") != std::string::npos, "%s", err.c_str());
        CHECK(mcp::parse_config(R"({"mcpServers":{"x":{"command":"a","disabled":true},"y":{"url":"https://h/mcp","headers":{"Authorization":"Bearer t"}}}})", cs, err) &&
              cs.size() == 2 && !cs[0].enabled && cs[1].http && cs[1].headers.size() == 1, "%s", err.c_str());
        CHECK(mcp::exposed_name("my server", "a.b/c") == "mcp__my_server__a_b_c", "%s", mcp::exposed_name("my server", "a.b/c").c_str());
        CHECK(mcp::exposed_name("s", std::string(100, 'x')).size() == 64, "cut to 64");
        CHECK(J(route("GET", "/api/mcp/servers").body).get("data")->a.empty(), "nothing before start");
        // held by another program at the start: said, not taken for "no servers"
        write_file(scratch + "\\data\\mcp.json", "{\"mcpServers\":{}}");
        const HANDLE h = CreateFileW(tools::widen(scratch + "\\data\\mcp.json").c_str(), GENERIC_READ, 0, nullptr, OPEN_EXISTING, 0, nullptr);
        mcp::start(true);
        CloseHandle(h);
        CHECK(J(route("GET", "/api/mcp/servers").body).str_or("config_error", "").find("another program holds it") != std::string::npos, "%s", route("GET", "/api/mcp/servers").body.c_str());
        mcp::stop();
    }

    tj::Value cfg = tj::Value::object();
    tj::Value ms = tj::Value::object();
    {
        tj::Value ps = tj::Value::object();
        ps.set("command", tj::Value::string("powershell"));
        tj::Value a = tj::Value::array();
        for (const char* s : {"-NoLogo", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File"}) a.push(tj::Value::string(s));
        a.push(tj::Value::string(script));
        ps.set("args", a);
        tj::Value env = tj::Value::object();
        env.set("NC_TEST_VAR", tj::Value::string("v1"));
        ps.set("env", env);
        tj::Value sb = tj::Value::object(), fl = tj::Value::array();
        fl.push(tj::Value::string(srv));
        sb.set("folders", fl);
        ps.set("sandbox", sb);
        ms.set("ps", ps);
        tj::Value web = tj::Value::object();
        web.set("url", tj::Value::string(mcp_url));
        tj::Value h = tj::Value::object();
        h.set("X-Test", tj::Value::string("1"));
        web.set("headers", h);
        ms.set("web", web);
        tj::Value nc = tj::Value::object();
        nc.set("command", tj::Value::string(exe));
        tj::Value na = tj::Value::array();
        na.push(tj::Value::string("--help"));
        nc.set("args", na);
        ms.set("nc", nc);
        // a server that refuses to start without its folder: declared, not declared
        for (const char* n : {"dir", "undeclared"}) {
            tj::Value d = ps;
            d.get("args")->push(tj::Value::string("-Root"));
            d.get("args")->push(tj::Value::string(allowed));
            d.set("sandbox", J(std::string(n) == "dir" ? "{\"folders\":[" + tj::quoted(allowed) + "]}" : "{}"));
            ms.set(n, d);
        }
        tj::Value odd = ps;
        odd.get("args")->push(tj::Value::string("-Odd"));
        odd.set("timeout_s", tj::Value::integer(8));
        ms.set("odd", odd);
        const std::string dir = scratch + "\\my srv";
        tools::make_dirs(dir);
        CopyFileW(tools::widen(script).c_str(), tools::widen(dir + "\\mcp_test_server.ps1").c_str(), FALSE);
        CopyFileW(tools::widen(script).c_str(), tools::widen(srv + "\\copy.ps1").c_str(), FALSE);
        write_file(dir + "\\start.cmd", "@powershell -NoLogo -NoProfile -NonInteractive -ExecutionPolicy Bypass -File \"%~dp0mcp_test_server.ps1\" -Odd %*\r\n");
        write_file(srv + "\\start.cmd", "@powershell -NoLogo -NoProfile -NonInteractive -ExecutionPolicy Bypass -File \"%~dp0copy.ps1\" -Odd %*\r\n");
        for (auto& [n, cmd] : std::vector<std::pair<std::string, std::string>>{{"batch", dir + "\\start.cmd"}, {"batch2", srv + "\\start.cmd"}}) {
            tj::Value b = tj::Value::object(), a = tj::Value::array();
            b.set("command", tj::Value::string(cmd));
            a.push(tj::Value::string("-Label"));
            a.push(tj::Value::string(" two words & 50% more"));
            b.set("args", a);
            ms.set(n, b);
        }
        ms.set("off", J(R"({"command":"powershell","enabled":false})"));
        ms.set("bad", J(R"({"command":"no-such-program-here"})"));
    }
    cfg.set("mcpServers", ms);
    write_file(scratch + "\\data\\mcp.json", cfg.dump());

    // web_search through the HTTP server's tool
    {
        tools::Settings s = tools::settings_get();
        tj::Value sj = s.to_json();
        sj.get("web")->set("search", J(R"({"provider":"mcp","url":"","tool":"web/search"})"));
        auto pr = route("PUT", "/api/tools/settings", sj.dump());
        CHECK(pr.status == 200, "%s", pr.body.c_str());
    }

    printf("--- start (--mcp on)\n");
    caps::start_mcp(true);
    tj::Value list;
    auto settle = [&] {
        auto t0 = std::chrono::steady_clock::now();
        while (std::chrono::steady_clock::now() - t0 < std::chrono::seconds(30)) {
            list = J(route("GET", "/api/mcp/servers").body);
            bool starting = false;
            for (auto& s : list.get("data")->a) if (s.str_or("state", "") == "starting") starting = true;
            if (!starting) break;
            Sleep(200);
        }
    };
    settle();
    CHECK(server_entry(list, "ps")->str_or("state", "") == "new" && server_entry(list, "web")->str_or("state", "") == "new", "new servers wait: %s", list.dump().c_str());
    CHECK(!J(route("GET", "/api/tools").body).get("meta")->get("mcp__ps__echo") && !J(route("GET", "/api/tools").body).get("meta")->get("web_search"), "nothing offered before the approval");
    {   // quarantine: an empty folder in place of the real one, gone afterwards; the card says so
        const tj::Value* d = server_entry(list, "dir");
        std::string log = read_text(scratch + "\\data\\logs\\mcp-dir.log");
        CHECK(d->str_or("state", "") == "new" && d->get("review")->get("empty_folders")->dump() == J("[" + tj::quoted(allowed) + "]").dump() && d->get("review")->get("tools")->a.size() == 1, "%s", d->dump().c_str());
        CHECK(log.find("folder1, entries: 0") != std::string::npos && log.find(allowed) == std::string::npos, "the empty folder: %s", log.c_str());
        WIN32_FIND_DATAW fd;
        int left = 0;
        HANDLE h = FindFirstFileW(tools::widen(scratch + "\\data\\mcp\\run\\mcp-*").c_str(), &fd);
        if (h != INVALID_HANDLE_VALUE) { do left++; while (FindNextFileW(h, &fd)); FindClose(h); }
        CHECK(left == 0, "%d temporary folders are left", left);
        d = server_entry(list, "undeclared");
        CHECK(d->str_or("state", "") == "failed" && d->str_or("error", "").find("sandbox") != std::string::npos, "%s", d->dump().c_str());
    }
    for (const char* n : {"ps", "web", "dir", "odd", "batch", "batch2"}) {
        const tj::Value* rv = server_entry(list, n)->get("review");
        std::string id = rv ? rv->str_or("approval_id", "") : "";
        CHECK(route("POST", "/api/mcp/approvals/" + id, "{\"decision\":\"approve\"}").status == 200, "%s", n);
    }
    settle();
    printf("  %s\n", list.dump().c_str());
    const tj::Value* ps = server_entry(list, "ps");
    const tj::Value* web = server_entry(list, "web");
    const tj::Value* ncs = server_entry(list, "nc");
    const tj::Value* off = server_entry(list, "off");
    const tj::Value* bad = server_entry(list, "bad");
    CHECK(ps && ps->str_or("state", "") == "ready" && ps->str_or("transport", "") == "stdio" && tool_names(ps) == "add,echo,fail,picture", "ps");
    CHECK(web && web->str_or("state", "") == "ready" && web->str_or("transport", "") == "http" && tool_names(web) == "search", "web");
    CHECK(ncs && ncs->str_or("state", "") == "failed" && ncs->str_or("error", "").find("the sandbox refused to start") != std::string::npos, "a program of the engine folder");
    CHECK(ps && ps->get("sandbox") && ps->get("sandbox")->int_or("level", -1) == 0 && !ps->get("sandbox")->bool_or("network", true), "sandbox state shown");
    CHECK(off && off->str_or("state", "") == "disabled", "off");
    CHECK(bad && bad->str_or("state", "") == "failed" && bad->str_or("error", "").find("cannot find the program") != std::string::npos, "bad");
    CHECK(list.bool_or("enabled", false), "enabled");

    printf("--- tool list\n");
    {
        tj::Value tl = J(route("GET", "/api/tools").body);
        const tj::Value* meta = tl.get("meta");
        const tj::Value* me = meta ? meta->get("mcp__ps__echo") : nullptr;
        CHECK(me && me->str_or("risk", "") == "mcp" && me->str_or("asks", "") == "always" && me->str_or("source", "") == "mcp:ps", "%s", tl.dump().c_str());
        CHECK(meta && meta->get("web_search") && !meta->get("mcp__nc__ask") && meta->get("mcp__web__search") && meta->get("mcp__ps__fail"), "listed");
        std::string body = tl.dump();
        size_t at = body.find("\"name\":\"mcp__ps__echo\",\"description\":\"A tool of the MCP server \\\"ps\\\". The text between the two markers");
        CHECK(at != std::string::npos && body.find("source=\\\"MCP server ps, tool echo\\\"\\u003e\\nEcho a text.\\n\\u003c/untrusted_content id=", at) != std::string::npos, "%.900s", body.c_str());
        CHECK(route("GET", "/api/tools").body == route("GET", "/api/tools").body, "stable bytes");
        CHECK(route("POST", "/api/mcp/servers", "{}").status == 405, "read only");
    }

    printf("--- stdio calls\n");
    {
        CHECK(server_entry(list, "dir")->str_or("state", "") == "ready" && inner(call_approved("mcp__dir__count", "{}")) == "2", "after the approval it has the real folder: %s", server_entry(list, "dir")->dump().c_str());
        std::string summary;
        tj::Value r = call_approved("mcp__ps__echo", "{\"text\":\"hi <there>\"}", "allow_once", &summary);
        CHECK(r.str_or("status", "") == "done" && !r.bool_or("is_error", true) && inner(r) == "echo: hi <there> (env v1)", "%s", r.dump().c_str());
        CHECK(summary.find("\"echo\" of the MCP server \"ps\"") != std::string::npos && summary.find("{\"text\":\"hi \\u003cthere\\u003e\"}") != std::string::npos, "%s", summary.c_str());
        r = call_approved("mcp__ps__add", "{\"a\":2,\"b\":3.5}");
        CHECK(inner(r) == "5.5", "%s", r.dump().c_str());
        std::string e;
        CHECK(tools::settings_trust_tool("mcp__ps__add", e), "%s", e.c_str());
        r = call("mcp__ps__add", "{\"a\":1,\"b\":1}");       // the descriptions of the server are text from outside
        CHECK(r.str_or("status", "") == "needs_approval" && r.str_or("tier", "") == "strict" && !r.bool_or("can_always", true), "trusted, still asks: %s", r.dump().c_str());
        CHECK(inner(decide(r, "allow_once")) == "2", "allowed once");
        CHECK(J(route("GET", "/api/tools").body).get("meta")->get("mcp__ps__add")->str_or("asks", "") == "always", "a trusted name changes nothing");
        r = call_approved("mcp__ps__fail", "{}");
        CHECK(r.bool_or("is_error", false) && inner(r) == "it failed", "%s", r.dump().c_str());
        r = call_approved("mcp__ps__picture", "");
        CHECK(!r.bool_or("is_error", true) && inner(r) == "[image content omitted]\nafter", "%s", r.dump().c_str());
        tj::Value pend = call("mcp__ps__echo", "{\"text\":\"no\"}");
        r = decide(pend, "deny");
        CHECK(r.str_or("status", "") == "denied", "%s", r.dump().c_str());
    }

    printf("--- a server started by a .cmd, one that ends, one that hangs and reads nothing more\n");
    {
        for (const char* n : {"mcp__batch__echo", "mcp__batch2__echo"}) {
            const std::string t = inner(call_approved(n, "{\"text\":\"hi\"}"));
            CHECK(t == "echo: hi (env ) two words & 50% more", "%s: %s", n, t.c_str());
        }
        auto ready = [&] {
            for (int k = 0; k < 150; k++) { if (server_entry(J(route("GET", "/api/mcp/servers").body), "odd")->str_or("state", "") == "ready") return true; Sleep(200); }
            return false;
        };
        tj::Value r = call_approved("mcp__odd__die", "{}");
        CHECK(r.bool_or("is_error", false) && r.str_or("content", "").find("exit code 3") != std::string::npos, "%s", r.dump().c_str());
        Sleep(700);
        list = J(route("GET", "/api/mcp/servers").body);
        CHECK(server_entry(list, "odd")->str_or("state", "") != "ready" || server_entry(list, "odd")->str_or("error", "").empty(), "%s", list.dump().c_str());
        CHECK(ready(), "started again");
        const std::string big = "{\"text\":\"" + std::string(300000, 'x') + "\"}";
        CHECK(!call_approved("mcp__odd__echo", big).bool_or("is_error", true), "300 KB");
        auto t0 = std::chrono::steady_clock::now();
        auto took = [&] { const auto n = std::chrono::steady_clock::now(); const double s = std::chrono::duration<double>(n - t0).count(); t0 = n; return s; };
        r = call_approved("mcp__odd__hang", "{}");
        CHECK(r.str_or("content", "").find("did not answer within 8 s") != std::string::npos && took() < 12, "%s", r.dump().c_str());
        r = call_approved("mcp__odd__echo", big);
        CHECK(r.str_or("content", "").find("did not read what was sent to it for 8 s and was ended") != std::string::npos && took() < 14, "%s", r.dump().c_str());
        Sleep(700);
        CHECK(ready() && !call_approved("mcp__odd__echo", "{\"text\":\"a\"}").bool_or("is_error", true), "started again after it was ended");
    }

    printf("--- HTTP calls\n");
    {
        std::string summary;
        tj::Value r = call_approved("web_search", "{\"query\":\"cats\",\"count\":3}", "allow_once", &summary);
        CHECK(inner(r) == "results for cats (3)", "%s", r.dump().c_str());
        CHECK(summary.find("MCP server \"web\"") != std::string::npos, "%s", summary.c_str());
        g_forget = true;           // the server forgets the session: the client starts a new one, once
        int before = g_inits.load();
        r = call_approved("mcp__web__search", "{\"q\":\"dogs\"}");
        CHECK(inner(r) == "results for dogs (-1)" && g_inits.load() == before + 1, "%s inits %d", r.dump().c_str(), g_inits.load());
        r = call_approved("web_search", "{\"query\":\"birds\"}");
        CHECK(inner(r) == "results for birds (8)", "%s", r.dump().c_str());
    }

    printf("--- nc mcp directly\n");
    {
        mcp::NcMcpOptions o;
        o.url = serve_url;
        o.api_key = "k1";
        o.allow_dirs = {allowed};
        tj::Value r = J(mcp::ncmcp_handle(o, R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"t","version":"1"}}})"));
        const tj::Value* res = r.get("result");
        CHECK(res && res->str_or("protocolVersion", "") == "2024-11-05" && res->get("serverInfo")->str_or("name", "") == "nc" &&
              res->get("capabilities")->get("tools"), "%s", r.dump().c_str());
        r = J(mcp::ncmcp_handle(o, R"({"jsonrpc":"2.0","id":2,"method":"initialize","params":{"protocolVersion":"1999-01-01"}})"));
        CHECK(r.get("result")->str_or("protocolVersion", "") == "2025-06-18", "%s", r.dump().c_str());
        CHECK(mcp::ncmcp_handle(o, R"({"jsonrpc":"2.0","method":"notifications/initialized"})").empty(), "no reply to a notification");
        CHECK(J(mcp::ncmcp_handle(o, "{nope")).get("error")->int_or("code", 0) == -32700, "parse error");
        CHECK(J(mcp::ncmcp_handle(o, R"({"jsonrpc":"2.0","id":3,"method":"nope"})")).get("error")->int_or("code", 0) == -32601, "unknown method");
        r = J(mcp::ncmcp_handle(o, R"([{"jsonrpc":"2.0","id":4,"method":"ping"},{"jsonrpc":"2.0","method":"x"}])"));
        CHECK(r.is_arr() && r.a.size() == 1, "batch: %s", r.dump().c_str());
        auto tcall = [&](const mcp::NcMcpOptions& oo, const std::string& name, const std::string& args) {
            return J(mcp::ncmcp_handle(oo, "{\"jsonrpc\":\"2.0\",\"id\":9,\"method\":\"tools/call\",\"params\":{\"name\":" + tj::quoted(name) + ",\"arguments\":" + args + "}}"));
        };
        auto text = [](const tj::Value& v) { const tj::Value* r = v.get("result"); return r ? r->get("content")->a[0].str_or("text", "") : std::string("<no result>"); };
        auto is_err = [](const tj::Value& v) { const tj::Value* r = v.get("result"); return r && r->bool_or("isError", false); };
        r = tcall(o, "summarize_file", "{\"path\":" + tj::quoted(outside + "\\secret.txt") + "}");
        CHECK(is_err(r) && text(r).find("path_not_allowed") != std::string::npos, "%s", r.dump().c_str());
        r = tcall(o, "ask", "{\"prompt\":\"hello\",\"system\":\"be brief\",\"max_tokens\":50}");
        CHECK(!is_err(r) && text(r) == "echo[high,50,sys=be brief]:hello", "%s", r.dump().c_str());
        r = tcall(o, "ask", "{\"prompt\":\"hello\"}");
        CHECK(!is_err(r) && text(r) == "echo[high,-1]:hello", "no limit of its own: the default of nc serve counts: %s", r.dump().c_str());
        r = tcall(o, "ask", "{\"prompt\":\"think long\"}");
        CHECK(is_err(r) && text(r).find("still thinking") != std::string::npos, "no answer is an error: %s", r.dump().c_str());
        {   // progress while a tool runs, only when the client asks for it; the reply is the same
            mcp::NcMcpOptions fast = o;
            fast.progress_ms = 100;
            std::vector<tj::Value> got;
            auto on = [&](const std::string& l) { got.push_back(J(l)); };
            const std::string head = R"({"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"ask","arguments":{"prompt":"slow"})";
            const std::string quiet = mcp::ncmcp_handle(fast, head + "}}", on);
            CHECK(got.empty() && quiet.find("]:slow") != std::string::npos, "no token, no progress: %s", quiet.c_str());
            CHECK(mcp::ncmcp_handle(fast, head + R"(,"_meta":{"progressToken":"p1"}}})", on) == quiet && got.size() >= 2 && got.size() <= 5, "%zu notifications", got.size());
            double last = 0;
            for (auto& n : got) {
                const tj::Value* p = n.get("params");
                CHECK(n.str_or("method", "") == "notifications/progress" && !n.get("id") && p && p->str_or("progressToken", "") == "p1" && p->num_or("progress", 0) > last, "%s", n.dump().c_str());
                if (p) last = p->num_or("progress", 0);
            }
        }
        r = tcall(o, "summarize_file", "{\"path\":" + tj::quoted(allowed + "\\a.txt") + ",\"instructions\":\"One line.\"}");
        CHECK(text(r) == "echo[high,-1]:<file path=\"allowed/a.txt\">\nhello file\n</file>\n\nOne line.", "%s", r.dump().c_str());
        r = tcall(o, "summarize_file", "{\"path\":" + tj::quoted(allowed + "\\link\\secret.txt") + "}");
        CHECK(is_err(r) && text(r).find("path_not_allowed") != std::string::npos, "junction: %s", r.dump().c_str());
        {   // a path outside is refused before it is opened: nothing connects, and the answer does not tell what exists
            const std::string pipe = "\\\\.\\pipe\\nc_t_caps_mcp_" + std::to_string(GetCurrentProcessId());
            HANDLE ph = CreateNamedPipeA(pipe.c_str(), PIPE_ACCESS_DUPLEX, PIPE_TYPE_BYTE | PIPE_NOWAIT, 1, 64, 64, 0, nullptr);
            CHECK(ph != INVALID_HANDLE_VALUE, "test pipe: %lu", GetLastError());
            for (const std::string& p : {pipe, "\\\\localhost\\pipe" + pipe.substr(8), "\\\\?\\pipe" + pipe.substr(8), "//./pipe" + pipe.substr(8)}) {
                r = tcall(o, "count_tokens", "{\"path\":" + tj::quoted(p) + "}");
                ConnectNamedPipe(ph, nullptr);
                CHECK(GetLastError() == ERROR_PIPE_LISTENING, "%s was opened", p.c_str());
                CHECK(is_err(r) && text(r).find("path_not_allowed") != std::string::npos, "%s: %s", p.c_str(), r.dump().c_str());
            }
            HANDLE c = CreateFileA(pipe.c_str(), GENERIC_READ, 0, nullptr, OPEN_EXISTING, 0, nullptr);
            CHECK(!ConnectNamedPipe(ph, nullptr) && GetLastError() == ERROR_PIPE_CONNECTED, "control: the pipe sees a client");
            if (c != INVALID_HANDLE_VALUE) CloseHandle(c);
            CloseHandle(ph);
            auto same = [&](const std::string& p) {
                std::string t = text(tcall(o, "count_tokens", "{\"path\":" + tj::quoted(p) + "}"));
                size_t k = t.find(p);
                return k == std::string::npos ? t : t.replace(k, p.size(), "PATH");
            };
            CHECK(same(outside + "\\secret.txt") == same(outside + "\\missing.txt"), "a file that exists outside: %s", same(outside + "\\secret.txt").c_str());
        }
        r = tcall(o, "count_tokens", "{\"path\":" + tj::quoted(allowed + "\\a.txt") + "}");
        CHECK(!is_err(r) && text(r) == "11 tokens", "%s", r.dump().c_str());
        g_loading = true;
        r = tcall(o, "ask", "{\"prompt\":\"x\"}");
        CHECK(is_err(r) && text(r).find("HTTP 503: the model is loading") != std::string::npos && text(r).find("status: loading (phase experts, 42%)") != std::string::npos,
              "%s", r.dump().c_str());
        g_loading = false;
        mcp::NcMcpOptions down = o;
        down.url = "http://127.0.0.1:1";
        r = tcall(down, "ask", "{\"prompt\":\"x\"}");
        CHECK(is_err(r) && text(r).find("not reachable") != std::string::npos, "%s", r.dump().c_str());
        mcp::NcMcpOptions nokey = o;
        nokey.api_key.clear();
        r = tcall(nokey, "count_tokens", "{\"text\":\"a\"}");
        CHECK(is_err(r) && text(r).find("HTTP 401") != std::string::npos, "%s", r.dump().c_str());
    }

    printf("--- audit\n");
    {
        tj::Value a = J(route("GET", "/api/tools/audit?limit=200").body);
        int echo_once = 0, deny = 0, trusted = 0;
        for (auto& l : a.get("data")->a) {
            if (l.str_or("tool", "") == "mcp__ps__echo" && l.str_or("decision", "") == "user_allow_once" && l.str_or("risk", "") == "mcp") echo_once++;
            if (l.str_or("tool", "") == "mcp__ps__echo" && l.str_or("decision", "") == "user_deny") deny++;
            if (l.str_or("tool", "") == "mcp__ps__add" && l.str_or("decision", "") == "user_allow_once" && l.str_or("tier", "") == "strict") trusted++;
        }
        CHECK(echo_once == 1 && deny == 1 && trusted == 2, "%d %d %d", echo_once, deny, trusted);
    }

    printf("--- stop, while a server hangs with a full pipe\n");
    std::thread stuck([] {
        tj::Value a = tj::Value::object();
        std::thread h([] { mcp::call_tool("odd", "hang", tj::Value::object()); });
        Sleep(500);
        a.set("text", tj::Value::string(std::string(300000, 'x')));
        mcp::call_tool("odd", "echo", a);
        h.join();
    });
    Sleep(1500);
    const auto stop0 = std::chrono::steady_clock::now();
    caps::stop_mcp();
    stuck.join();
    CHECK(std::chrono::steady_clock::now() - stop0 < std::chrono::seconds(45), "the stop took too long");
    list = J(route("GET", "/api/mcp/servers").body);
    CHECK(server_entry(list, "ps")->str_or("state", "") == "failed" && server_entry(list, "ps")->str_or("error", "") == "stopped", "%s", list.dump().c_str());
    CHECK(J(route("GET", "/api/tools").body).get("meta")->get("mcp__ps__echo") == nullptr, "tools gone after stop");
    CHECK(g_deletes.load() == 2, "HTTP sessions deleted, the first one and the approved one: %d", g_deletes.load());
    mcp_srv.stop();
    serve_srv.stop();
    if (argc <= 1) system(("cmd /c rmdir /s /q \"" + scratch + "\"").c_str());

    printf("%d checks, %d failed\nALL: %s\n", g_checks, g_fail, g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
