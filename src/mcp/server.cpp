// server.cpp - see server.h.
#include "server.h"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>

#include "../common/winpath.h"
#include "../server/hooks.h"
#include "../tools/settings.h"
#include "../tools/tjson.h"
#include "../tools/web.h"
#include "http_client.h"

#if __has_include("../common/version.h")
#include "../common/version.h"
#endif
#ifndef NC_VERSION
#define NC_VERSION "1.6.0"
#endif

namespace nc::mcp {

namespace {

void logf(const std::string& s) { fprintf(stderr, "nc mcp: %s\n", s.c_str()); fflush(stderr); }

bool protocol_ok(const std::string& v) { return v == "2025-06-18" || v == "2025-03-26" || v == "2024-11-05"; }

std::wstring full_path(const std::string& p) {
    std::wstring w = tools::widen(p);
    wchar_t buf[32768];
    DWORD n = GetFullPathNameW(w.c_str(), 32768, buf, nullptr);
    if (n == 0 || n >= 32768) return L"";
    return std::wstring(buf, n);
}

// Opens a file inside one of the allowed folders and reads it (at most max bytes). shown: "<folder leaf>/<relative path>".
// The place of the path is checked before anything is opened: opening a path of another computer connects to it and offers
// it the account's credentials, and an answer "cannot open" would tell which files of this computer exist.
bool read_allowed(const NcMcpOptions& o, const std::string& path, size_t max, std::string& text, std::string& shown, std::string& err) {
    if (path.empty()) { err = "missing \"path\""; return false; }
    err = "path_not_allowed: " + path + " cannot be opened, or is not a file inside an allowed folder (--allow-dir)";
    const std::wstring fp = full_path(path);
    if (fp.size() < 4 || fp.compare(0, 4, L"\\\\.\\") == 0 || fp.compare(0, 4, L"\\\\?\\") == 0) return false;      // a device
    HANDLE h = INVALID_HANDLE_VALUE;
    for (auto& d : o.allow_dirs) {
        const std::wstring dp = full_path(d), dr = dp.empty() ? L"" : winpath::final_folder(dp);       // as given, and where it really is
        if (dr.empty()) continue;
        std::wstring rel;                                                                              // from its first backslash on
        for (const std::wstring& r : {dp, winpath::plain(dr)})
            if (rel.empty() && winpath::within(fp, r)) rel = fp.substr(r.back() == L'\\' ? r.size() - 1 : r.size());
        if (rel.size() < 2) continue;
        std::wstring root = dr;
        while (root.back() == L'\\') root.pop_back();
        const std::wstring p = root + rel;
        if (!winpath::links_stay_inside(dr, p)) continue;
        h = CreateFileW(p.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | winpath::kAnonymous, nullptr);
        if (h == INVALID_HANDLE_VALUE) continue;
        const std::wstring real = winpath::final_path(h);
        BY_HANDLE_FILE_INFORMATION fi{};
        if (winpath::within(real, dr) && GetFileInformationByHandle(h, &fi) && !(fi.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) {
            shown = tools::narrow(root.substr(root.find_last_of(L'\\') + 1) + real.substr(root.size()));
            for (auto& ch : shown) if (ch == '\\') ch = '/';
            break;
        }
        CloseHandle(h);
        h = INVALID_HANDLE_VALUE;
    }
    if (h == INVALID_HANDLE_VALUE) return false;
    err.clear();
    LARGE_INTEGER sz{};
    GetFileSizeEx(h, &sz);
    if ((unsigned long long)sz.QuadPart > max) {
        CloseHandle(h);
        err = path + " is larger than " + std::to_string(max >> 20) + " MB";
        return false;
    }
    text.assign((size_t)sz.QuadPart, '\0');
    size_t got = 0;
    while (got < text.size()) {
        DWORD rd = 0;
        if (!ReadFile(h, text.data() + got, (DWORD)std::min<size_t>(text.size() - got, 1u << 24), &rd, nullptr) || rd == 0) break;
        got += rd;
    }
    CloseHandle(h);
    text.resize(got);
    if (text.size() >= 3 && (unsigned char)text[0] == 0xEF && (unsigned char)text[1] == 0xBB && (unsigned char)text[2] == 0xBF) text.erase(0, 3);
    if (text.find('\0') != std::string::npos) { err = path + " is not a text file"; return false; }
    text = tj::utf8_sanitize(text);
    return true;
}

std::string health_state(const NcMcpOptions& o) {
    HttpRequest rq;
    rq.method = "GET";
    rq.url = o.url + "/health";
    rq.timeout_ms = 5000;
    HttpResponse rs;
    std::string err;
    if (!http_request(rq, rs, err)) return "";
    tj::Value h;
    if (!tj::parse(rs.body, h, err) || !h.is_obj()) return "";
    std::string st = h.str_or("status", "");
    std::string out = "nc serve status: " + st;
    if (const tj::Value* l = h.get("loading"); l && l->is_obj()) {
        out += " (phase " + l->str_or("phase", "?");
        double p = l->num_or("progress", -1);
        if (p >= 0) out += ", " + std::to_string((int)(p * 100)) + "%";
        std::string e = l->str_or("error", "");
        if (!e.empty()) out += ", error: " + e;
        out += ")";
    }
    return out;
}

// POST a JSON body to nc serve. Returns false with a message for the model (not reachable, loading, refused, ...).
bool serve_post(const NcMcpOptions& o, const std::string& route, const tj::Value& body, int timeout_ms, tj::Value& out, std::string& err) {
    HttpRequest rq;
    rq.url = o.url + route;
    rq.body = body.dump();
    rq.timeout_ms = timeout_ms;
    rq.headers.push_back({"Content-Type", "application/json"});
    if (!o.api_key.empty()) rq.headers.push_back({"Authorization", "Bearer " + o.api_key});
    HttpResponse rs;
    std::string e;
    if (!http_request(rq, rs, e, {})) {
        err = "nc serve is not reachable at " + o.url + " (" + e + "). Start it with \"nc serve\", or pass --url.";
        return false;
    }
    tj::Value j;
    std::string pe;
    bool parsed = tj::parse(rs.body, j, pe);
    if (rs.status != 200) {
        std::string msg;
        if (parsed && j.is_obj())
            if (const tj::Value* ev = j.get("error"); ev && ev->is_obj()) msg = ev->str_or("message", "");
        err = "nc serve answered HTTP " + std::to_string(rs.status) + (msg.empty() ? "" : ": " + msg);
        if (rs.status == 503 || rs.status == 404) {
            std::string hs = health_state(o);
            if (!hs.empty()) err += " (" + hs + ")";
        }
        return false;
    }
    if (!parsed || !j.is_obj()) { err = "nc serve sent an answer that is not JSON"; return false; }
    out = std::move(j);
    return true;
}

struct Result { std::string text; bool error = false; };

Result chat(const NcMcpOptions& o, const std::string& system, const std::string& user, const std::string& effort, const tj::Value& args) {
    tj::Value b = tj::Value::object();
    tj::Value msgs = tj::Value::array();
    if (!system.empty()) {
        tj::Value m = tj::Value::object();
        m.set("role", tj::Value::string("system"));
        m.set("content", tj::Value::string(system));
        msgs.push(m);
    }
    tj::Value m = tj::Value::object();
    m.set("role", tj::Value::string("user"));
    m.set("content", tj::Value::string(user));
    msgs.push(m);
    b.set("messages", msgs);
    b.set("stream", tj::Value::boolean(false));
    b.set("reasoning_effort", tj::Value::string(effort));
    // without a limit from the caller the default of nc serve counts: the thinking is part of it, so a small one ends inside the thought
    const tj::Value* limit = args.get("max_tokens");
    if (limit && limit->is_num()) b.set("max_tokens", tj::Value::integer(std::max<int64_t>(1, args.int_or("max_tokens", 1))));
    tj::Value r;
    std::string err;
    if (!serve_post(o, "/v1/chat/completions", b, 3600 * 1000, r, err)) return {err, true};
    const tj::Value* ch = r.get("choices");
    if (!ch || !ch->is_arr() || ch->a.empty()) return {"nc serve sent no choices", true};
    const tj::Value& c0 = ch->a[0];
    const tj::Value* msg = c0.get("message");
    std::string text = msg && msg->is_obj() ? msg->str_or("content", "") : "";
    if (c0.str_or("finish_reason", "") == "length") {
        if (text.empty()) return {"no answer: the model reached the limit of tokens while it was still thinking. Give a larger max_tokens, or a lower reasoning_effort.", true};
        text += "\n[the answer was cut at max_tokens]";
    }
    return {text, false};
}

const char* kTools = R"JSON([{"name":"ask","description":"Ask the local model (served by nc serve on this machine) and return its answer.","inputSchema":{"type":"object","properties":{"prompt":{"type":"string","description":"the question or task"},"system":{"type":"string","description":"optional system prompt"},"reasoning_effort":{"type":"string","enum":["low","high","max"],"default":"high"},"max_tokens":{"type":"integer","minimum":1,"description":"the most tokens, thinking included; without it the default of nc serve, which leaves room for both"}},"required":["prompt"]}},{"name":"summarize_file","description":"Summarise a local UTF-8 text file (at most 32 MB, inside the allowed folders) with the local model.","inputSchema":{"type":"object","properties":{"path":{"type":"string","description":"file path (absolute, or relative to the folder nc mcp was started in)"},"instructions":{"type":"string","description":"what the summary should focus on"},"max_tokens":{"type":"integer","minimum":1,"description":"the most tokens, thinking included; without it the default of nc serve, which leaves room for both"}},"required":["path"]}},{"name":"count_tokens","description":"Count the tokens of a text or of a local file (inside the allowed folders) with the local model's tokenizer.","inputSchema":{"type":"object","properties":{"text":{"type":"string"},"path":{"type":"string"}}}}])JSON";

std::string attr_escape(const std::string& s) {
    std::string o;
    for (char c : s) {
        if (c == '"') o += "&quot;";
        else if (c == '<') o += "&lt;";
        else if (c == '>') o += "&gt;";
        else if (c == '&') o += "&amp;";
        else o += c;
    }
    return o;
}

Result run_tool(const NcMcpOptions& o, const std::string& name, const tj::Value& a) {
    if (name == "ask") {
        std::string p = a.str_or("prompt", "");
        if (p.empty()) return {"missing \"prompt\"", true};
        std::string eff = a.str_or("reasoning_effort", "high");
        if (eff != "low" && eff != "high" && eff != "max") return {"reasoning_effort must be low, high or max", true};
        return chat(o, a.str_or("system", ""), p, eff, a);
    }
    if (name == "summarize_file") {
        std::string text, shown, err;
        if (!read_allowed(o, a.str_or("path", ""), (size_t)32 << 20, text, shown, err)) return {err, true};
        std::string ins = a.str_or("instructions", "");
        if (ins.empty()) ins = "Summarise this file: its purpose, its main points and anything notable.";
        std::string user = "<file path=\"" + attr_escape(shown) + "\">\n" + text + (text.empty() || text.back() == '\n' ? "" : "\n") + "</file>\n\n" + ins;
        return chat(o, "", user, "high", a);
    }
    if (name == "count_tokens") {
        std::string text;
        const tj::Value* t = a.get("text");
        std::string path = a.str_or("path", "");
        if (t && t->is_str() && !path.empty()) return {"give either \"text\" or \"path\", not both", true};
        if (t && t->is_str()) text = t->s;
        else if (!path.empty()) {
            std::string shown, err;
            if (!read_allowed(o, path, (size_t)32 << 20, text, shown, err)) return {err, true};
        } else return {"give \"text\" or \"path\"", true};
        tj::Value b = tj::Value::object();
        b.set("text", tj::Value::string(text));
        tj::Value r;
        std::string err;
        if (!serve_post(o, "/v1/tokenize", b, 600 * 1000, r, err)) return {err, true};
        const tj::Value* c = r.get("count");
        if (!c || !c->is_num()) return {"nc serve sent no count", true};
        return {std::to_string((long long)c->d) + " tokens", false};
    }
    return {"unknown tool: " + name.substr(0, 80), true};
}

tj::Value rpc_error(const tj::Value& id, int code, const std::string& msg) {
    tj::Value m = tj::Value::object();
    m.set("jsonrpc", tj::Value::string("2.0"));
    m.set("id", id);
    tj::Value e = tj::Value::object();
    e.set("code", tj::Value::integer(code));
    e.set("message", tj::Value::string(msg));
    m.set("error", e);
    return m;
}
tj::Value rpc_result(const tj::Value& id, tj::Value r) {
    tj::Value m = tj::Value::object();
    m.set("jsonrpc", tj::Value::string("2.0"));
    m.set("id", id);
    m.set("result", std::move(r));
    return m;
}

using Notify = std::function<void(const std::string&)>;

// Sends notifications/progress while it exists: many clients give up on a call after 60 s without a sign of life.
class Progress {
  public:
    Progress(const NcMcpOptions& o, const tj::Value* token, const Notify& notify) {
        if (!notify || !token || !(token->is_str() || token->is_num())) return;
        th_ = std::thread([this, ms = o.progress_ms, t = *token, notify] {
            const auto t0 = std::chrono::steady_clock::now();
            std::unique_lock<std::mutex> lk(m_);
            while (!cv_.wait_for(lk, std::chrono::milliseconds(ms), [&] { return done_; })) {
                const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                tj::Value p = tj::Value::object();
                p.set("progressToken", t);
                p.set("progress", tj::Value::number(s));            // it grows with every notification, as the protocol asks
                p.set("message", tj::Value::string("the local model is still working (" + std::to_string((long long)s) + " s)"));
                tj::Value n = tj::Value::object();
                n.set("jsonrpc", tj::Value::string("2.0"));
                n.set("method", tj::Value::string("notifications/progress"));
                n.set("params", std::move(p));
                notify(n.dump());
            }
        });
    }
    ~Progress() {
        if (!th_.joinable()) return;
        { std::lock_guard<std::mutex> g(m_); done_ = true; }
        cv_.notify_all();
        th_.join();
    }
  private:
    std::mutex m_;
    std::condition_variable cv_;
    bool done_ = false;
    std::thread th_;
};

// returns false when no reply is due
bool handle_one(const NcMcpOptions& o, const tj::Value& m, tj::Value& reply, const Notify& notify) {
    if (!m.is_obj()) { reply = rpc_error(tj::Value(), -32600, "invalid request"); return true; }
    const tj::Value* idp = m.get("id");
    const tj::Value* mp = m.get("method");
    if (!mp || !mp->is_str()) {
        if (idp && (m.get("result") || m.get("error"))) return false;     // an answer from the client: nothing to do
        reply = rpc_error(idp ? *idp : tj::Value(), -32600, "invalid request");
        return true;
    }
    if (!idp) return false;          // notifications (initialized, cancelled, ...)
    const tj::Value id = *idp;
    const std::string& method = mp->s;
    const tj::Value* pp = m.get("params");
    tj::Value params = pp && pp->is_obj() ? *pp : tj::Value::object();
    if (method == "initialize") {
        std::string want = params.str_or("protocolVersion", "");
        tj::Value r = tj::Value::object();
        r.set("protocolVersion", tj::Value::string(protocol_ok(want) ? want : "2025-06-18"));
        tj::Value caps = tj::Value::object();
        caps.set("tools", tj::Value::object());
        r.set("capabilities", caps);
        tj::Value si = tj::Value::object();
        si.set("name", tj::Value::string("nc"));
        si.set("version", tj::Value::string(NC_VERSION));
        r.set("serverInfo", si);
        r.set("instructions", tj::Value::string("Tools that forward to a local model served by nc serve on this machine."));
        reply = rpc_result(id, r);
        return true;
    }
    if (method == "ping") { reply = rpc_result(id, tj::Value::object()); return true; }
    if (method == "tools/list") {
        tj::Value tl;
        std::string e;
        tj::parse(kTools, tl, e);
        tj::Value r = tj::Value::object();
        r.set("tools", tl);
        reply = rpc_result(id, r);
        return true;
    }
    if (method == "tools/call") {
        std::string name = params.str_or("name", "");
        const tj::Value* ap = params.get("arguments");
        tj::Value args = ap && ap->is_obj() ? *ap : tj::Value::object();
        if (name != "ask" && name != "summarize_file" && name != "count_tokens") {
            reply = rpc_error(id, -32602, "unknown tool: " + name.substr(0, 80));
            return true;
        }
        const tj::Value* meta = params.get("_meta");
        Result res;
        {
            Progress progress(o, meta && meta->is_obj() ? meta->get("progressToken") : nullptr, notify);
            res = run_tool(o, name, args);
        }
        tj::Value r = tj::Value::object();
        tj::Value content = tj::Value::array();
        tj::Value part = tj::Value::object();
        part.set("type", tj::Value::string("text"));
        part.set("text", tj::Value::string(res.text));
        content.push(part);
        r.set("content", content);
        r.set("isError", tj::Value::boolean(res.error));
        reply = rpc_result(id, r);
        return true;
    }
    reply = rpc_error(id, -32601, "method not found: " + method.substr(0, 80));
    return true;
}

} // namespace

NcMcpOptions ncmcp_options(const std::map<std::string, std::string>& kv) {
    NcMcpOptions o;
    auto get = [&](const char* k) -> std::string { auto it = kv.find(k); return it == kv.end() ? "" : it->second; };
    if (std::string u = get("url"); !u.empty()) o.url = u;
    while (!o.url.empty() && o.url.back() == '/') o.url.pop_back();
    o.api_key = get("api-key");
    if (o.api_key.empty()) {
        wchar_t buf[4096];
        DWORD n = GetEnvironmentVariableW(L"NC_API_KEY", buf, 4096);
        if (n > 0 && n < 4096) o.api_key = tools::narrow(std::wstring(buf, n));
    }
    std::string ad = get("allow-dir");
    size_t p = 0;
    while (p <= ad.size() && !ad.empty()) {
        size_t e = ad.find(';', p);
        if (e == std::string::npos) e = ad.size();
        std::string d = ad.substr(p, e - p);
        while (!d.empty() && d.front() == ' ') d.erase(0, 1);
        while (!d.empty() && d.back() == ' ') d.pop_back();
        if (!d.empty()) o.allow_dirs.push_back(d);
        p = e + 1;
    }
    if (o.allow_dirs.empty()) o.allow_dirs.push_back(".");
    return o;
}

std::string ncmcp_handle(const NcMcpOptions& o, const std::string& line, const std::function<void(const std::string&)>& notify) {
    tj::Value m;
    std::string err;
    if (!tj::parse(line, m, err)) return rpc_error(tj::Value(), -32700, "parse error: " + err).dump();
    if (m.is_arr()) {
        if (m.a.empty()) return rpc_error(tj::Value(), -32600, "empty batch").dump();
        tj::Value out = tj::Value::array();
        for (auto& x : m.a) { tj::Value r; if (handle_one(o, x, r, notify)) out.push(r); }
        return out.a.empty() ? "" : out.dump();
    }
    tj::Value r;
    return handle_one(o, m, r, notify) ? r.dump() : "";
}

int ncmcp_main(const std::map<std::string, std::string>& kv) {
    NcMcpOptions o = ncmcp_options(kv);
    tools::Url u;
    std::string e;
    if (!tools::parse_url(o.url, u, e)) { logf("bad --url: " + e); return 2; }
    logf("forwarding to " + o.url + " (" + std::to_string(o.allow_dirs.size()) + " allowed folder(s)); reading JSON-RPC on stdin");
    HANDLE in = GetStdHandle(STD_INPUT_HANDLE), out = GetStdHandle(STD_OUTPUT_HANDLE);
    std::mutex wmu;
    auto send = [&](const std::string& s) {
        if (s.empty()) return;
        std::lock_guard<std::mutex> g(wmu);
        std::string l = s + "\n";
        DWORD w = 0;
        WriteFile(out, l.data(), (DWORD)l.size(), &w, nullptr);
    };
    std::string buf;
    char tmp[16384];
    DWORD n = 0;
    while (ReadFile(in, tmp, sizeof tmp, &n, nullptr) && n > 0) {
        buf.append(tmp, n);
        size_t p;
        while ((p = buf.find('\n')) != std::string::npos) {
            std::string line = buf.substr(0, p);
            buf.erase(0, p + 1);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.find_first_not_of(" \t") == std::string::npos) continue;
            // a tool call can take minutes: it runs on its own thread so that pings and other calls are answered
            if (line.find("\"tools/call\"") != std::string::npos)
                std::thread([&o, &send, line] { send(ncmcp_handle(o, line, send)); }).detach();
            else send(ncmcp_handle(o, line));
        }
        if (buf.size() > (256u << 20)) { logf("a message larger than 256 MB: stopping"); ExitProcess(1); }
    }
    logf("stdin closed: exiting");
    fflush(stderr);
    ExitProcess(0);     // calls still running on their threads end with the process
}

static const bool registered_command = hooks::add_command("mcp", ncmcp_main);

} // namespace nc::mcp
