// client.cpp - see client.h.
#include "client.h"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <thread>

#include "../net/egress.h"
#include "../net/egress_text.h"
#include "../tools/exec.h"
#include "../tools/sandbox_client.h"
#include "../tools/settings.h"
#include "../tools/toolbox.h"
#include "../tools/web.h"
#include "http_client.h"

#if __has_include("../common/version.h")
#include "../common/version.h"
#endif
#ifndef NC_VERSION
#define NC_VERSION "1.2.0-dev"
#endif

namespace nc::mcp {

namespace {

const char* kProtocol = "2025-06-18";
const char* kClientVersion = NC_VERSION;
bool protocol_ok(const std::string& v) { return v == "2025-06-18" || v == "2025-03-26" || v == "2024-11-05"; }

void log_line(const std::string& s) { fprintf(stderr, "mcp: %s\n", s.c_str()); fflush(stderr); }

std::string rpc_error_text(const tj::Value& e) {
    if (!e.is_obj()) return "MCP error";
    std::string m = e.str_or("message", "");
    return "MCP error " + std::to_string((long long)e.int_or("code", 0)) + (m.empty() ? "" : ": " + tj::utf8_sanitize(m.substr(0, 2000)));
}
bool is_response(const tj::Value& m) { return m.is_obj() && !m.get("method") && m.get("id") && (m.get("result") || m.get("error")); }
bool id_is(const tj::Value& m, int64_t id) {
    const tj::Value* v = m.get("id");
    return v && v->is_num() && v->is_int && v->i == id;
}
std::string safe_file_name(const std::string& s) {
    std::string o;
    for (char c : s) o += (isalnum((unsigned char)c) || c == '-' || c == '_') ? c : '_';
    return o.empty() ? "server" : o.substr(0, 64);
}

// ------------------------------------------------------------------------------------------------ transports
struct Transport {
    virtual ~Transport() = default;
    virtual bool open(std::string& err) = 0;
    // sends a request and waits for its answer: result receives the "result" member. A JSON-RPC error is a failure
    // ("MCP error code: message"). session_lost: the HTTP server forgot the session (404).
    virtual bool request(const std::string& method, const tj::Value& params, tj::Value& result, std::string& err,
                         int timeout_ms, bool* session_lost) = 0;
    virtual void notify(const std::string& method, const tj::Value& params) = 0;
    virtual void close() = 0;
    virtual void reset_session() {}
    std::string protocol;                 // negotiated version ("" before initialize)
    std::atomic<bool>* stopping = nullptr;
};

bool file_exists(const std::wstring& p) {
    DWORD a = GetFileAttributesW(p.c_str());
    return a != INVALID_FILE_ATTRIBUTES && !(a & FILE_ATTRIBUTE_DIRECTORY);
}
std::wstring lower_w(std::wstring s) { for (auto& c : s) c = (wchar_t)towlower(c); return s; }
// the program to start: an explicit path, or a name searched on PATH with .exe/.cmd/.bat/.com
std::wstring resolve_command(const std::string& cmd) {
    std::wstring w = tools::widen(cmd);
    bool has_ext = false;
    size_t slash = w.find_last_of(L"\\/");
    size_t dot = w.find_last_of(L'.');
    if (dot != std::wstring::npos && (slash == std::wstring::npos || dot > slash)) has_ext = true;
    static const wchar_t* exts[] = {L".exe", L".cmd", L".bat", L".com"};
    auto try_base = [&](const std::wstring& base) -> std::wstring {
        if (has_ext && file_exists(base)) return base;
        for (auto e : exts) if (file_exists(base + e)) return base + e;
        return L"";
    };
    if (slash != std::wstring::npos || w.find(L':') != std::wstring::npos) return try_base(w);
    DWORD n = GetEnvironmentVariableW(L"PATH", nullptr, 0);
    std::wstring path(n, L'\0');
    if (n) path.resize(GetEnvironmentVariableW(L"PATH", path.data(), n));
    size_t p = 0;
    while (p <= path.size()) {
        size_t e = path.find(L';', p);
        if (e == std::wstring::npos) e = path.size();
        std::wstring dir = path.substr(p, e - p);
        p = e + 1;
        if (dir.size() >= 2 && dir.front() == L'"' && dir.back() == L'"') dir = dir.substr(1, dir.size() - 2);
        if (dir.empty()) continue;
        if (dir.back() != L'\\' && dir.back() != L'/') dir += L'\\';
        std::wstring r = try_base(dir + w);
        // the Microsoft Store alias stubs (WindowsApps) cannot start inside the sandbox
        if (!r.empty() && lower_w(r).find(L"\\microsoft\\windowsapps\\") == std::wstring::npos) return r;
    }
    return L"";
}
std::wstring slashes(std::wstring p) { for (auto& c : p) if (c == L'/') c = L'\\'; return p; }
std::wstring folder_of(const std::wstring& p) {
    size_t k = p.find_last_of(L"\\/");
    return k == std::wstring::npos ? std::wstring() : p.substr(0, k);
}
bool reserved_env(const std::string& k) {
    std::string K;
    for (char c : k) K += (char)toupper((unsigned char)c);
    for (const char* r : {"PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "COMSPEC", "PATHEXT", "SYSTEMDRIVE", "HTTP_PROXY",
                          "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "NC_SANDBOX_LEVEL", "NC_SANDBOX_ISOLATION"})
        if (K == r) return true;
    return false;
}

} // namespace

int sandbox_level(const ServerConf& c) { return c.network ? 2 : c.write ? 1 : 0; }
bool folders_granted(const ServerConf& c) { return !c.network || c.folders_with_network; }

std::vector<std::string> sandbox_warnings(const ServerConf& c) {
    std::vector<std::string> w;
    if (c.http) {
        tools::Url u;
        std::string e;
        w.push_back("This server is reached over HTTP at " + (tools::parse_url(c.url, u, e) ? u.scheme + "://" + u.host + ":" + std::to_string(u.port) : std::string("?")) +
                    ": the arguments below are sent to it.");
        return w;
    }
    if (c.network) {
        w.push_back("This MCP server has network access (sandbox level 2): it can send anything it can read to the internet. "
                    "That includes its own program folder and the arguments below. The engine cannot force its traffic through the egress proxy.");
        if (folders_granted(c) && !c.folders.empty())
            w.push_back("It can read these folders, and send them out: " + [&] {
                std::string t;
                for (auto& f : c.folders) t += (t.empty() ? "" : ", ") + f;
                return t;
            }() + ".");
    } else {
        w.push_back(std::string("This MCP server runs in the sandbox without network access (level ") + (c.write ? "1: it writes only in its own scratch folder)." : "0: it writes nowhere)."));
    }
    return w;
}

// The broker command line of a stdio server: the sandbox is built from mcp.json, the engine and data folders are
// deny roots, and the fallback token is never allowed.
bool sandbox_command(const ServerConf& c, const std::wstring& exe, const std::string& proxy, const std::string& call_id,
                     std::wstring& broker, std::wstring& cmdline, std::vector<std::pair<std::wstring, std::wstring>>& extra_env,
                     std::string& err) {
    extra_env.clear();
    using nc::sandbox::detail::quote;
    wchar_t b[4096];
    DWORD n = GetModuleFileNameW(nullptr, b, 4096);
    broker = folder_of(std::wstring(b, n)) + L"\\nc-sandbox.exe";
    if (GetFileAttributesW(broker.c_str()) == INVALID_FILE_ATTRIBUTES) {
        err = "nc-sandbox.exe was not found next to the engine: local MCP servers do not start without the sandbox";
        return false;
    }
    std::wstring app = exe;
    std::vector<std::wstring> args;
    std::wstring ext = lower_w(exe.substr(exe.find_last_of(L'.') == std::wstring::npos ? exe.size() : exe.find_last_of(L'.')));
    if (ext == L".cmd" || ext == L".bat") {
        wchar_t sys[MAX_PATH];
        UINT k = GetSystemDirectoryW(sys, MAX_PATH);
        app = std::wstring(sys, k) + L"\\cmd.exe";
        args = {L"/d", L"/c", exe};
    }
    for (auto& a : c.args) args.push_back(tools::widen(a));
    std::string runs = tools::data_dir() + "\\mcp\\run", logs = tools::data_dir() + "\\logs";
    tools::make_dirs(runs);
    tools::make_dirs(logs);
    std::wstring a = L"run --stream --level " + std::to_wstring(sandbox_level(c)) + L" --fallback no";
    a += L" --scratch-base " + quote(tools::widen(runs)) + L" --log " + quote(tools::widen(logs + "\\sandbox.jsonl"));
    a += L" --call-id " + quote(tools::widen(call_id));
    a += L" --mem-mb " + std::to_wstring(c.memory_mb) + L" --cpu-s 31536000 --wall-s 31536000 --procs 64";
    for (auto& d : tools::sandbox_deny_roots()) a += L" --deny-root " + quote(d);
    std::wstring pdir = folder_of(exe);
    if (tools::personal_folder(pdir)) {
        err = "the program " + tools::narrow(exe) + " lies directly in a personal folder, which the sandbox does not open: move it to a folder of its own";
        return false;
    }
    if (!pdir.empty() && !tools::readable_by_app_packages(pdir))   // the server's own program folder (read-only)
        a += L" --grant " + quote(pdir) + L" --allow-root " + quote(pdir) + L" --path-add " + quote(pdir);
    if (folders_granted(c)) {
        std::vector<std::string> fl = c.folders;
        if (!c.cwd.empty()) fl.push_back(c.cwd);
        for (auto& f : fl) { std::wstring w = slashes(tools::widen(f)); a += L" --grant " + quote(w) + L" --allow-root " + quote(w); }
    }
    for (auto& [k, v] : c.env) {
        if (reserved_env(k)) { err = "the variable " + k + " cannot be set for a sandboxed server"; return false; }
        a += L" --env-pass " + quote(tools::widen(k));
        extra_env.push_back({L"NC_SBX_ENV_" + tools::widen(k), tools::widen(v)});
    }
    if (c.network && !proxy.empty()) {
        a += L" --proxy-pass";
        extra_env.push_back({L"NC_SBX_PROXY", tools::widen(proxy)});
    }
    a += L" -- " + quote(app);
    for (auto& x : args) a += L" " + quote(x);
    cmdline = quote(broker) + L" " + a;
    return true;
}

namespace {

// the engine's environment plus extra (names compared without case), as a CreateProcess block
std::wstring environment_with(const std::vector<std::pair<std::wstring, std::wstring>>& extra) {
    std::vector<std::wstring> v;
    if (wchar_t* e = GetEnvironmentStringsW()) {
        for (wchar_t* p = e; *p; p += wcslen(p) + 1) {
            std::wstring kv = p;
            if (_wcsnicmp(kv.c_str(), L"NC_SBX_", 7) != 0) v.push_back(kv);
        }
        FreeEnvironmentStringsW(e);
    }
    for (auto& [k, x] : extra) v.push_back(k + L"=" + x);
    auto key = [](const std::wstring& s) { return s.substr(0, s.find(L'=', 1)); };   // "=C:=C:\\dir" entries start with '='
    std::stable_sort(v.begin(), v.end(), [&](const std::wstring& a, const std::wstring& b) { return _wcsicmp(key(a).c_str(), key(b).c_str()) < 0; });
    std::wstring b;
    for (auto& s : v) { b += s; b.push_back(L'\0'); }
    b.push_back(L'\0');
    return b;
}

class Stdio : public Transport {
  public:
    explicit Stdio(ServerConf c) : c_(std::move(c)) {}
    ~Stdio() override { close(); }

    bool open(std::string& err) override {
        std::wstring exe = resolve_command(c_.command);
        if (exe.empty()) { err = "cannot find the program \"" + c_.command + "\" (give a full path, or put it on PATH)"; return false; }
        tools::sandbox_cleanup_once();
        // level 2: an egress proxy of its own, with the hosts of mcp.json. It is advice: the sandboxed process may
        // ignore it, and an AppContainer cannot even reach 127.0.0.1 (see docs/next/security.md)
        std::string proxy;
        if (c_.network) {
            net::Policy pp;
            pp.allowed_hosts = c_.allowed_hosts;
            pp.ask_other_hosts = false;
            eg_ = std::make_unique<net::Egress>(pp, net::Limits{}, &tools::egress_ledger());
            px_ = std::make_unique<net::Proxy>(*eg_);
            std::string why;
            if (!px_->start(why)) { err = "the egress proxy of this server could not start: " + why; return false; }
            std::string tok = px_->add_client("mcp:" + c_.name);
            if (tok.empty()) { err = "no secure random number for the proxy token"; return false; }
            proxy = "nc:" + tok + "@127.0.0.1:" + std::to_string(px_->port());
        }
        std::string id = "mcp-" + safe_file_name(c_.name).substr(0, 24) + "-" + tools::random_id("").substr(0, 8);
        std::wstring app, cmdline;
        std::vector<std::pair<std::wstring, std::wstring>> extra_env;
        if (!sandbox_command(c_, exe, proxy, id, app, cmdline, extra_env, err)) return false;
        std::wstring envb = environment_with(extra_env);
        std::wstring cl = cmdline;
        job_ = CreateJobObjectW(nullptr, nullptr);
        if (!job_) { err = "CreateJobObject failed"; return false; }
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION li{};
        li.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        SetInformationJobObject(job_, JobObjectExtendedLimitInformation, &li, sizeof li);
        SECURITY_ATTRIBUTES sa{sizeof sa, nullptr, TRUE};
        HANDLE in_r = nullptr, out_w = nullptr;
        if (!CreatePipe(&in_r, &in_w_, &sa, 1 << 16)) { err = "CreatePipe failed"; return false; }
        if (!CreatePipe(&out_r_, &out_w, &sa, 1 << 16)) { CloseHandle(in_r); err = "CreatePipe failed"; return false; }
        SetHandleInformation(in_w_, HANDLE_FLAG_INHERIT, 0);
        SetHandleInformation(out_r_, HANDLE_FLAG_INHERIT, 0);
        std::string logs = tools::data_dir() + "\\logs";
        tools::make_dirs(logs);
        HANDLE errh = CreateFileW(tools::widen(logs + "\\mcp-" + safe_file_name(c_.name) + ".log").c_str(), FILE_APPEND_DATA,
                                  FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (errh == INVALID_HANDLE_VALUE) errh = CreateFileW(L"NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, nullptr);
        HANDLE inherit[3] = {in_r, out_w, errh};
        SIZE_T asz = 0;
        InitializeProcThreadAttributeList(nullptr, 1, 0, &asz);
        std::vector<char> abuf(asz);
        auto* attrs = (LPPROC_THREAD_ATTRIBUTE_LIST)abuf.data();
        bool attr_ok = InitializeProcThreadAttributeList(attrs, 1, 0, &asz) &&
                       UpdateProcThreadAttribute(attrs, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherit, sizeof inherit, nullptr, nullptr);
        STARTUPINFOEXW si{};
        si.StartupInfo.cb = sizeof si;
        si.StartupInfo.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
        si.StartupInfo.wShowWindow = SW_HIDE;
        si.StartupInfo.hStdInput = in_r;
        si.StartupInfo.hStdOutput = out_w;
        si.StartupInfo.hStdError = errh;
        si.lpAttributeList = attrs;
        // the broker gets the server's stdin, stdout and the log file as its own handles (--stream), and builds the
        // server's environment from scratch
        PROCESS_INFORMATION pi{};
        BOOL started = attr_ok && errh != INVALID_HANDLE_VALUE &&
                       CreateProcessW(app.c_str(), cl.data(), nullptr, nullptr, TRUE,
                                      CREATE_SUSPENDED | CREATE_NO_WINDOW | EXTENDED_STARTUPINFO_PRESENT | CREATE_UNICODE_ENVIRONMENT,
                                      envb.data(), tools::widen(tools::data_dir()).c_str(), &si.StartupInfo, &pi);
        DWORD cerr = GetLastError();
        if (attr_ok) DeleteProcThreadAttributeList(attrs);
        CloseHandle(in_r);
        CloseHandle(out_w);
        if (errh != INVALID_HANDLE_VALUE) CloseHandle(errh);
        if (!started) { err = "cannot start the sandbox broker for " + tools::narrow(exe) + " (error " + std::to_string(cerr) + ")"; return false; }
        if (!AssignProcessToJobObject(job_, pi.hProcess)) {
            TerminateProcess(pi.hProcess, 1);
            CloseHandle(pi.hThread); CloseHandle(pi.hProcess);
            err = "cannot put the server in its job object"; return false;
        }
        proc_ = pi.hProcess;
        ResumeThread(pi.hThread);
        CloseHandle(pi.hThread);
        reader_ = std::thread([this] { read_loop(); });
        return true;
    }

    bool request(const std::string& method, const tj::Value& params, tj::Value& result, std::string& err, int timeout_ms, bool*) override {
        int64_t id = next_++;
        tj::Value m = tj::Value::object();
        m.set("jsonrpc", tj::Value::string("2.0"));
        m.set("id", tj::Value::integer(id));
        m.set("method", tj::Value::string(method));
        m.set("params", params);
        {
            std::lock_guard<std::mutex> g(mu_);
            if (dead_) { err = dead_why_; return false; }
            waiting_[id] = tj::Value();
        }
        if (!write_line(m.dump())) {
            std::lock_guard<std::mutex> g(mu_);
            waiting_.erase(id);
            err = "cannot write to the MCP server";
            return false;
        }
        auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        std::unique_lock<std::mutex> lk(mu_);
        while (true) {
            auto it = waiting_.find(id);
            if (it != waiting_.end() && !it->second.is_null()) {
                tj::Value msg = std::move(it->second);
                waiting_.erase(it);
                if (const tj::Value* e = msg.get("error")) { err = rpc_error_text(*e); return false; }
                const tj::Value* r = msg.get("result");
                result = r ? *r : tj::Value::object();
                return true;
            }
            if (dead_) { waiting_.erase(id); err = dead_why_; return false; }
            if ((stopping && stopping->load()) || std::chrono::steady_clock::now() >= until) {
                waiting_.erase(id);
                lk.unlock();
                tj::Value p = tj::Value::object();
                p.set("requestId", tj::Value::integer(id));
                p.set("reason", tj::Value::string("timeout"));
                notify("notifications/cancelled", p);
                err = stopping && stopping->load() ? "the MCP client is stopping"
                                                   : "the MCP server did not answer within " + std::to_string(timeout_ms / 1000) + " s";
                return false;
            }
            cv_.wait_for(lk, std::chrono::milliseconds(100));
        }
    }

    void notify(const std::string& method, const tj::Value& params) override {
        tj::Value m = tj::Value::object();
        m.set("jsonrpc", tj::Value::string("2.0"));
        m.set("method", tj::Value::string(method));
        if (!params.is_null()) m.set("params", params);
        write_line(m.dump());
    }

    void close() override {
        if (closed_.exchange(true)) return;
        {
            std::lock_guard<std::mutex> g(wmu_);
            if (in_w_) { CloseHandle(in_w_); in_w_ = nullptr; }     // EOF on the server's stdin: the polite way to stop
        }
        // the broker removes its grants after the server exits; if it is ended here instead, the next start's
        // cleanup removes them
        if (proc_ && WaitForSingleObject(proc_, 5000) != WAIT_OBJECT_0 && job_) TerminateJobObject(job_, 1);
        if (job_) TerminateJobObject(job_, 1);        // anything the server started
        if (reader_.joinable()) reader_.join();
        if (out_r_) { CloseHandle(out_r_); out_r_ = nullptr; }
        if (proc_) { CloseHandle(proc_); proc_ = nullptr; }
        if (job_) { CloseHandle(job_); job_ = nullptr; }
        if (px_) px_->stop();
    }

  private:
    bool write_line(const std::string& s) {
        std::lock_guard<std::mutex> g(wmu_);
        if (!in_w_) return false;
        std::string l = s + "\n";
        DWORD w = 0;
        return WriteFile(in_w_, l.data(), (DWORD)l.size(), &w, nullptr) && w == l.size();
    }
    void reply(const tj::Value& id, const tj::Value* result, int code, const char* msg) {
        tj::Value m = tj::Value::object();
        m.set("jsonrpc", tj::Value::string("2.0"));
        m.set("id", id);
        if (result) m.set("result", *result);
        else {
            tj::Value e = tj::Value::object();
            e.set("code", tj::Value::integer(code));
            e.set("message", tj::Value::string(msg));
            m.set("error", e);
        }
        write_line(m.dump());
    }
    void on_message(tj::Value&& m) {
        if (is_response(m)) {
            const tj::Value* idv = m.get("id");
            if (!idv->is_num() || !idv->is_int) return;
            std::lock_guard<std::mutex> g(mu_);
            auto it = waiting_.find(idv->i);
            if (it != waiting_.end()) { it->second = std::move(m); cv_.notify_all(); }
            return;
        }
        std::string method = m.str_or("method", "");
        const tj::Value* id = m.get("id");
        if (!id) return;          // a notification (progress, log, list_changed): nothing to do
        if (method == "ping") { tj::Value r = tj::Value::object(); reply(*id, &r, 0, nullptr); }
        else if (method == "roots/list") { tj::Value r = tj::Value::object(); r.set("roots", tj::Value::array()); reply(*id, &r, 0, nullptr); }
        else reply(*id, nullptr, -32601, "method not supported by this client");
    }
    void read_loop() {
        std::string buf;
        char tmp[16384];
        DWORD n = 0;
        while (ReadFile(out_r_, tmp, sizeof tmp, &n, nullptr) && n > 0) {
            buf.append(tmp, n);
            size_t p;
            while ((p = buf.find('\n')) != std::string::npos) {
                std::string line = buf.substr(0, p);
                buf.erase(0, p + 1);
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (line.find_first_not_of(" \t") == std::string::npos) continue;
                tj::Value v;
                std::string e;
                if (!tj::parse(line, v, e)) { log_line(c_.name + ": ignored a line that is not JSON (" + e + ")"); continue; }
                if (v.is_arr()) { for (auto& x : v.a) on_message(std::move(x)); }
                else on_message(std::move(v));
            }
            if (buf.size() > (64u << 20)) { log_line(c_.name + ": a message larger than 64 MB, the server is stopped"); break; }
        }
        DWORD code = 0;
        if (proc_) { WaitForSingleObject(proc_, 1000); GetExitCodeProcess(proc_, &code); }
        std::lock_guard<std::mutex> g(mu_);
        dead_ = true;
        dead_why_ = code == 2 ? "the sandbox refused to start the MCP server (its reason is the last line of logs\\mcp-" + safe_file_name(c_.name) + ".log)"
                  : "the MCP server exited" + (code == STILL_ACTIVE ? std::string() : " (exit code " + std::to_string((long)code) + ")") +
                    "; see logs\\mcp-" + safe_file_name(c_.name) + ".log";
        cv_.notify_all();
    }

    ServerConf c_;
    HANDLE job_ = nullptr, proc_ = nullptr, in_w_ = nullptr, out_r_ = nullptr;
    std::unique_ptr<net::Egress> eg_;      // before px_: the proxy uses it
    std::unique_ptr<net::Proxy> px_;
    std::thread reader_;
    std::mutex mu_, wmu_;
    std::condition_variable cv_;
    std::map<int64_t, tj::Value> waiting_;     // null until the answer arrives
    bool dead_ = false;
    std::string dead_why_;
    std::atomic<int64_t> next_{1};
    std::atomic<bool> closed_{false};
};

class Http : public Transport {
  public:
    explicit Http(ServerConf c) : c_(std::move(c)) {}
    ~Http() override { close(); }
    bool open(std::string&) override { return true; }
    void reset_session() override { std::lock_guard<std::mutex> g(mu_); session_.clear(); }

    bool request(const std::string& method, const tj::Value& params, tj::Value& result, std::string& err, int timeout_ms, bool* lost) override {
        int64_t id = next_++;
        tj::Value m = tj::Value::object();
        m.set("jsonrpc", tj::Value::string("2.0"));
        m.set("id", tj::Value::integer(id));
        m.set("method", tj::Value::string(method));
        m.set("params", params);
        tj::Value msg;
        if (!post(m, id, &msg, err, timeout_ms, lost)) return false;
        if (const tj::Value* e = msg.get("error")) { err = rpc_error_text(*e); return false; }
        const tj::Value* r = msg.get("result");
        result = r ? *r : tj::Value::object();
        return true;
    }
    void notify(const std::string& method, const tj::Value& params) override {
        tj::Value m = tj::Value::object();
        m.set("jsonrpc", tj::Value::string("2.0"));
        m.set("method", tj::Value::string(method));
        if (!params.is_null()) m.set("params", params);
        std::string err;
        post(m, 0, nullptr, err, 10000, nullptr);
    }
    void close() override {
        if (closed_.exchange(true)) return;
        std::string s;
        { std::lock_guard<std::mutex> g(mu_); s = session_; }
        if (s.empty()) return;
        HttpRequest rq;
        rq.method = "DELETE";
        rq.url = c_.url;
        rq.ledger = &tools::egress_ledger();
        rq.client = "mcp:" + c_.name;
        rq.headers = c_.headers;
        rq.headers.push_back({"Mcp-Session-Id", s});
        rq.timeout_ms = 3000;
        HttpResponse rs;
        std::string err;
        http_request(rq, rs, err);
    }

  private:
    bool post(const tj::Value& m, int64_t want, tj::Value* out, std::string& err, int timeout_ms, bool* lost) {
        HttpRequest rq;
        rq.url = c_.url;
        rq.ledger = &tools::egress_ledger();
        rq.client = "mcp:" + c_.name;
        rq.body = m.dump();
        rq.timeout_ms = timeout_ms;
        rq.want_headers = {"Mcp-Session-Id"};
        rq.headers.push_back({"Content-Type", "application/json"});
        rq.headers.push_back({"Accept", "application/json, text/event-stream"});
        std::string sess;
        { std::lock_guard<std::mutex> g(mu_); sess = session_; }
        if (!sess.empty()) rq.headers.push_back({"Mcp-Session-Id", sess});
        if (!protocol.empty()) rq.headers.push_back({"MCP-Protocol-Version", protocol});
        for (auto& h : c_.headers) rq.headers.push_back(h);
        bool found = false;
        std::string sse;          // pending SSE text
        auto take = [&](const std::string& data) {
            tj::Value v;
            std::string e;
            if (!tj::parse(data, v, e)) return;
            auto look = [&](tj::Value& x) {
                if (!found && want && is_response(x) && id_is(x, want)) { found = true; if (out) *out = std::move(x); }
            };
            if (v.is_arr()) { for (auto& x : v.a) look(x); } else look(v);
        };
        auto on_sse = [&](std::string_view piece) {
            sse.append(piece);
            while (true) {
                // events end with a blank line (LF LF, or CR LF CR LF)
                size_t a = sse.find("\n\n"), b = sse.find("\r\n\r\n");
                if (a == std::string::npos && b == std::string::npos) break;
                size_t end, skip;
                if (b != std::string::npos && (a == std::string::npos || b < a)) { end = b; skip = 4; } else { end = a; skip = 2; }
                std::string ev = sse.substr(0, end);
                sse.erase(0, end + skip);
                std::string data;
                size_t q = 0;
                while (q <= ev.size()) {
                    size_t e = ev.find('\n', q);
                    if (e == std::string::npos) e = ev.size();
                    std::string line = ev.substr(q, e - q);
                    q = e + 1;
                    if (!line.empty() && line.back() == '\r') line.pop_back();
                    if (line.rfind("data:", 0) == 0) {
                        std::string d = line.substr(5);
                        if (!d.empty() && d[0] == ' ') d.erase(0, 1);
                        if (!data.empty()) data += '\n';
                        data += d;
                    }
                }
                if (!data.empty()) take(data);
                if (found) return false;
            }
            return sse.size() < (64u << 20);
        };
        HttpResponse rs;
        // http_request fills status and content type before the first body byte, so the stream is parsed as it comes
        // (an SSE answer may stay open after the response we wait for)
        bool ok = http_request(rq, rs, err, [&](std::string_view piece) {
            if (rs.content_type == "text/event-stream") return on_sse(piece);
            return true;
        });
        if (!ok) return false;
        if (const std::string* s = rs.header("Mcp-Session-Id"); s && !s->empty()) { std::lock_guard<std::mutex> g(mu_); session_ = *s; }
        if (rs.status == 404 && !sess.empty()) { if (lost) *lost = true; err = "the MCP server ended the session"; return false; }
        if (rs.status >= 300) {
            err = "the MCP server answered HTTP " + std::to_string(rs.status);
            std::string b = tj::utf8_sanitize(rs.body.substr(0, 300));
            if (!b.empty()) err += ": " + b;
            return false;
        }
        if (!want) return true;
        if (rs.content_type == "text/event-stream") { if (!found) on_sse("\n\n"); }   // a last event without its blank line
        else take(rs.body);
        if (!found) { err = "the MCP server sent no answer to the request"; return false; }
        return true;
    }

    ServerConf c_;
    std::mutex mu_;
    std::string session_;
    std::atomic<int64_t> next_{1};
    std::atomic<bool> closed_{false};
};

// ------------------------------------------------------------------------------------------------ servers
struct Tool {
    std::string name, exposed, description;
    tj::Value schema;
};
struct Server {
    ServerConf conf;
    std::mutex mu;
    std::string state = "starting", error;
    std::vector<Tool> tools;
    std::unique_ptr<Transport> t;
    std::thread th;
    std::atomic<bool> stopping{false};
};

std::mutex g_mu;
// never destroyed: a server thread may still run when the process exits
std::vector<std::shared_ptr<Server>>& g_servers = *new std::vector<std::shared_ptr<Server>>();
std::string g_config_error;
std::atomic<bool> g_on{false};
bool g_started = false;

std::shared_ptr<Server> find_server(const std::string& name) {
    std::lock_guard<std::mutex> g(g_mu);
    for (auto& s : g_servers) if (s->conf.name == name) return s;
    return nullptr;
}
void set_state(Server& s, const std::string& st, const std::string& err) {
    std::lock_guard<std::mutex> g(s.mu);
    s.state = st;
    s.error = err;
}

bool initialize(Server& s, std::string& err) {
    tj::Value p = tj::Value::object();
    p.set("protocolVersion", tj::Value::string(kProtocol));
    p.set("capabilities", tj::Value::object());
    tj::Value ci = tj::Value::object();
    ci.set("name", tj::Value::string("nc"));
    ci.set("version", tj::Value::string(kClientVersion));
    p.set("clientInfo", ci);
    s.t->protocol.clear();
    s.t->reset_session();
    tj::Value r;
    if (!s.t->request("initialize", p, r, err, s.conf.timeout_s * 1000, nullptr)) { err = "initialize failed: " + err; return false; }
    std::string v = r.str_or("protocolVersion", "");
    if (!protocol_ok(v)) { err = "the server speaks MCP version \"" + v.substr(0, 40) + "\", which this client does not support"; return false; }
    s.t->protocol = v;
    s.t->notify("notifications/initialized", tj::Value());
    return true;
}

std::string short_text(const std::string& s, size_t n) {
    size_t cut = tj::utf8_prefix(s, n);
    return cut < s.size() ? s.substr(0, cut) + " [...]" : s;
}

void register_tool(const ServerConf& conf, const Tool& t) {
    const std::string& server = conf.name;
    std::vector<std::string> warn = sandbox_warnings(conf);
    bool out = conf.http || conf.network;
    tools::ToolDef d;
    d.name = t.exposed;
    d.risk = "mcp";
    d.source = "mcp:" + server;
    std::string srv = server, tool = t.name, exposed = t.exposed;
    std::string desc = "(tool \"" + tool + "\" of the MCP server \"" + server + "\") " + net::deface_markers(t.description);
    std::string schema = t.schema.dump();
    d.offered = [srv, tool](const tools::Settings&) { return tool_ready(srv, tool); };
    d.description = [desc](const tools::Settings&) { return desc; };
    d.parameters = [schema](const tools::Settings&) { return schema; };
    d.check = [srv, tool, exposed, warn, out](const tools::Settings& s, const tj::Value& a) {
        tools::Check c;
        c.ask = std::find(s.mcp_trusted.begin(), s.mcp_trusted.end(), exposed) == s.mcp_trusted.end();
        c.can_always = true;
        c.summary = "Call the tool \"" + tool + "\" of the MCP server \"" + srv + "\" with these arguments:\n" + short_text(a.dump(), 4000);
        c.warnings = warn;
        c.sends_out = out;
        return c;
    };
    d.run = [srv, tool](const tools::Settings&, const tj::Value& a, const tools::CallCtx&) { return call_tool(srv, tool, a); };
    tools::add_tool(std::move(d));
}

void run_server(std::shared_ptr<Server> sp) {
    Server& s = *sp;
    std::string err;
    // a server that cannot be used does not keep running
    if (!s.t->open(err) || !initialize(s, err)) { set_state(s, "failed", err); log_line(s.conf.name + ": " + err); s.t->close(); return; }
    std::vector<Tool> list;
    std::set<std::string> seen;
    std::string cursor;
    for (int page = 0; page < 50; page++) {
        tj::Value p = tj::Value::object();
        if (!cursor.empty()) p.set("cursor", tj::Value::string(cursor));
        tj::Value r;
        if (!s.t->request("tools/list", p, r, err, s.conf.timeout_s * 1000, nullptr)) { set_state(s, "failed", "tools/list failed: " + err); s.t->close(); return; }
        if (const tj::Value* ts = r.get("tools"); ts && ts->is_arr()) {
            for (auto& x : ts->a) {
                if (list.size() >= 500) break;
                Tool t;
                t.name = x.str_or("name", "");
                if (t.name.empty() || t.name.size() > 128) continue;
                t.exposed = exposed_name(s.conf.name, t.name);
                if (!seen.insert(t.exposed).second) { log_line(s.conf.name + ": two tools share the name " + t.exposed + "; the second is ignored"); continue; }
                t.description = short_text(tj::utf8_sanitize(x.str_or("description", x.str_or("title", ""))), 4000);
                const tj::Value* sc = x.get("inputSchema");
                if (sc && sc->is_obj()) t.schema = *sc;
                else { t.schema = tj::Value::object(); t.schema.set("type", tj::Value::string("object")); t.schema.set("properties", tj::Value::object()); }
                if (t.schema.dump().size() > 65536) { log_line(s.conf.name + ": the schema of " + t.name + " is larger than 64 KB; the tool is ignored"); continue; }
                list.push_back(std::move(t));
            }
        }
        cursor = r.str_or("nextCursor", "");
        if (cursor.empty()) break;
    }
    {
        // a name of another server is never taken over ("a"/"b__c" and "a__b"/"c" are exposed alike): the user may
        // have trusted it there
        static std::mutex mu;
        static std::map<std::string, std::string> owner;
        std::lock_guard<std::mutex> g(mu);
        std::vector<Tool> keep;
        for (auto& t : list) {
            auto it = owner.emplace(t.exposed, s.conf.name).first;
            if (it->second == s.conf.name) keep.push_back(std::move(t));
            else log_line(s.conf.name + ": the tool name " + t.exposed + " already belongs to the server " + it->second + "; ignored");
        }
        list = std::move(keep);
    }
    for (auto& t : list) register_tool(s.conf, t);
    {
        std::lock_guard<std::mutex> g(s.mu);
        s.tools = std::move(list);
        s.state = "ready";
        s.error.clear();
    }
    log_line(s.conf.name + ": ready");
}

std::string read_text_file(const std::string& path, bool& exists) {
    exists = false;
    HANDLE h = CreateFileW(tools::widen(path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return "";
    exists = true;
    LARGE_INTEGER sz{};
    GetFileSizeEx(h, &sz);
    std::string t((size_t)std::min<long long>(sz.QuadPart, 4ll << 20), '\0');
    DWORD rd = 0;
    if (!t.empty()) ReadFile(h, t.data(), (DWORD)t.size(), &rd, nullptr);
    CloseHandle(h);
    t.resize(rd);
    if (t.size() >= 3 && (unsigned char)t[0] == 0xEF && (unsigned char)t[1] == 0xBB && (unsigned char)t[2] == 0xBF) t.erase(0, 3);
    return t;
}

bool string_map(const tj::Value* v, const char* what, std::vector<std::pair<std::string, std::string>>& out, std::string& err) {
    if (!v || v->is_null()) return true;
    if (!v->is_obj()) { err = std::string("\"") + what + "\" must be an object of strings"; return false; }
    for (auto& [k, x] : v->o) {
        if (!x.is_str()) { err = std::string("\"") + what + "\"." + k + " must be a string"; return false; }
        out.push_back({k, x.s});
    }
    return true;
}

} // namespace

std::string exposed_name(const std::string& server, const std::string& tool) {
    std::string n = "mcp__" + server + "__" + tool;
    for (auto& c : n) if (!(isalnum((unsigned char)c) || c == '_' || c == '-')) c = '_';
    return n.substr(0, 64);
}

bool parse_config(const std::string& text, std::vector<ServerConf>& out, std::string& err) {
    out.clear();
    tj::Value j;
    if (!tj::parse(text, j, err)) { err = "mcp.json is not valid JSON: " + err; return false; }
    if (!j.is_obj()) { err = "mcp.json must hold a JSON object"; return false; }
    const tj::Value* ms = j.get("mcpServers");
    if (!ms || ms->is_null()) return true;
    if (!ms->is_obj()) { err = "\"mcpServers\" must be an object"; return false; }
    for (auto& [name, v] : ms->o) {
        std::string where = "mcpServers." + name + ": ";
        if (name.empty() || name.size() > 64) { err = "a server name must have 1 to 64 characters"; return false; }
        if (!v.is_obj()) { err = where + "must be an object"; return false; }
        ServerConf c;
        c.name = name;
        std::string type = v.str_or("type", "");
        if (type == "sse") { err = where + "the old HTTP+SSE transport is not supported; use the streamable HTTP endpoint (\"url\")"; return false; }
        if (const tj::Value* u = v.get("url"); u && !u->is_null()) {
            if (!u->is_str()) { err = where + "\"url\" must be a string"; return false; }
            c.http = true;
            c.url = u->s;
            tools::Url pu;
            std::string e;
            if (!tools::parse_url(c.url, pu, e)) { err = where + "\"url\": " + e; return false; }
            if (!string_map(v.get("headers"), "headers", c.headers, err)) { err = where + err; return false; }
            for (auto& [hk, hv] : c.headers)
                for (char ch : hk + hv) if (ch == '\r' || ch == '\n') { err = where + "a header contains a line break"; return false; }
        } else {
            const tj::Value* cmd = v.get("command");
            if (!cmd || !cmd->is_str() || cmd->s.empty()) { err = where + "needs \"command\" (stdio) or \"url\" (HTTP)"; return false; }
            c.command = cmd->s;
            if (const tj::Value* a = v.get("args"); a && !a->is_null()) {
                if (!a->is_arr()) { err = where + "\"args\" must be an array of strings"; return false; }
                for (auto& x : a->a) {
                    if (!x.is_str()) { err = where + "\"args\" must be an array of strings"; return false; }
                    c.args.push_back(x.s);
                }
            }
            if (!string_map(v.get("env"), "env", c.env, err)) { err = where + err; return false; }
            c.cwd = v.str_or("cwd", "");
            if (!c.cwd.empty() && !tools::is_directory(c.cwd)) { err = where + "\"cwd\" is not a folder"; return false; }
            for (auto& [k, x] : c.env) if (reserved_env(k)) { err = where + "the variable " + k + " cannot be set for a sandboxed server"; return false; }
        }
        // a member of "sandbox" with a wrong type or an unknown name is an error, never a silent default
        if (const tj::Value* sb = v.get("sandbox"); sb && !sb->is_null()) {
            if (c.http) { err = where + "\"sandbox\" is for local servers (\"command\"), not for \"url\""; return false; }
            if (!sb->is_obj()) { err = where + "\"sandbox\" must be an object"; return false; }
            for (auto& [k, x] : sb->o) {
                bool* flag = k == "network" ? &c.network : k == "write" ? &c.write : k == "folders_with_network" ? &c.folders_with_network : nullptr;
                std::vector<std::string>* list = k == "folders" ? &c.folders : k == "allowed_hosts" ? &c.allowed_hosts : nullptr;
                if (flag) {
                    if (!x.is_bool()) { err = where + "\"sandbox." + k + "\" must be true or false"; return false; }
                    *flag = x.b;
                } else if (list) {
                    bool ok = x.is_arr();
                    if (ok) for (auto& y : x.a) { if (!y.is_str() || y.s.empty()) ok = false; else list->push_back(y.s); }
                    if (!ok) { err = where + "\"sandbox." + k + "\" must be an array of strings"; return false; }
                } else if (k == "memory_mb") {
                    int64_t mb = sb->int_or("memory_mb", 0);
                    if (mb < 64 || mb > 65536) { err = where + "\"sandbox.memory_mb\" must be 64..65536"; return false; }
                    c.memory_mb = (int)mb;
                } else { err = where + "unknown member \"sandbox." + k + "\""; return false; }
            }
        }
        c.enabled = v.bool_or("enabled", true) && !v.bool_or("disabled", false);
        c.timeout_s = (int)std::clamp<int64_t>(v.int_or("timeout_s", 60), 1, 3600);
        out.push_back(std::move(c));
    }
    return true;
}

void start(bool on) {
    std::vector<std::shared_ptr<Server>> run;
    {
        std::lock_guard<std::mutex> g(g_mu);
        if (g_started) return;
        g_started = true;
        g_on.store(on);
        bool exists = false;
        std::string path = tools::data_dir() + "\\mcp.json";
        std::string text = read_text_file(path, exists);
        if (!exists) return;
        std::vector<ServerConf> confs;
        std::string err;
        if (!parse_config(text, confs, err)) { g_config_error = err; log_line(err); return; }
        for (auto& c : confs) {
            auto s = std::make_shared<Server>();
            s->conf = c;
            if (!on) { s->state = "disabled"; s->error = "MCP is off (start nc serve with --mcp on)"; }
            else if (!c.enabled) { s->state = "disabled"; s->error = "disabled in mcp.json"; }
            else {
                if (c.http) s->t = std::make_unique<Http>(c); else s->t = std::make_unique<Stdio>(c);
                s->t->stopping = &s->stopping;
                run.push_back(s);
            }
            g_servers.push_back(s);
        }
    }
    for (auto& s : run) s->th = std::thread(run_server, s);
}

void stop() {
    std::vector<std::shared_ptr<Server>> all;
    {
        std::lock_guard<std::mutex> g(g_mu);
        all = g_servers;
    }
    for (auto& s : all) s->stopping.store(true);
    for (auto& s : all) {
        if (s->th.joinable()) s->th.join();
        if (s->t) s->t->close();
        std::lock_guard<std::mutex> g(s->mu);
        if (s->state != "disabled") { s->state = "failed"; s->error = "stopped"; }
    }
}

bool switch_on() { return g_on.load(); }

std::string servers_json() {
    std::vector<std::shared_ptr<Server>> all;
    std::string cfg_err;
    {
        std::lock_guard<std::mutex> g(g_mu);
        all = g_servers;
        cfg_err = g_config_error;
    }
    std::string o = "{\"data\":[";
    bool first = true;
    for (auto& s : all) {
        std::lock_guard<std::mutex> g(s->mu);
        if (!first) o += ",";
        first = false;
        o += "{\"name\":" + tj::quoted(s->conf.name) + ",\"transport\":\"" + (s->conf.http ? "http" : "stdio") + "\",\"state\":" +
             tj::quoted(s->state) + ",\"error\":" + (s->error.empty() ? std::string("null") : tj::quoted(s->error)) + ",\"tools\":[";
        for (size_t k = 0; k < s->tools.size(); k++) { if (k) o += ","; o += tj::quoted(s->tools[k].name); }
        o += "]";
        if (!s->conf.http) {
            const ServerConf& c = s->conf;
            o += ",\"sandbox\":{\"level\":" + std::to_string(sandbox_level(c)) + ",\"network\":" + (c.network ? "true" : "false") + ",\"folders\":[";
            if (folders_granted(c)) for (size_t k = 0; k < c.folders.size(); k++) o += (k ? "," : "") + tj::quoted(c.folders[k]);
            o += "],\"folders_not_granted\":[";
            if (!folders_granted(c)) for (size_t k = 0; k < c.folders.size(); k++) o += (k ? "," : "") + tj::quoted(c.folders[k]);
            o += "]}";
        }
        o += ",\"notes\":[";
        std::vector<std::string> notes = sandbox_warnings(s->conf);
        for (size_t k = 0; k < notes.size(); k++) o += (k ? "," : "") + tj::quoted(notes[k]);
        o += "]}";
    }
    o += "]";
    if (!cfg_err.empty()) o += ",\"config_error\":" + tj::quoted(cfg_err);
    return o + ",\"enabled\":" + (g_on.load() ? "true" : "false") + "}";
}

std::string health_json() {
    std::lock_guard<std::mutex> g(g_mu);
    int ready = 0;
    for (auto& s : g_servers) { std::lock_guard<std::mutex> g2(s->mu); if (s->state == "ready") ready++; }
    return "\"mcp\":{\"enabled\":" + std::string(g_on.load() ? "true" : "false") + ",\"servers\":" + std::to_string(g_servers.size()) +
           ",\"ready\":" + std::to_string(ready) + "}";
}

bool tool_ready(const std::string& server, const std::string& tool, tj::Value* schema) {
    auto s = find_server(server);
    if (!s) return false;
    std::lock_guard<std::mutex> g(s->mu);
    if (s->state != "ready") return false;
    for (auto& t : s->tools)
        if (t.name == tool) { if (schema) *schema = t.schema; return true; }
    return false;
}

std::vector<std::string> server_warnings(const std::string& server) {
    auto s = find_server(server);
    return s ? sandbox_warnings(s->conf) : std::vector<std::string>();
}

tools::ToolOut call_tool(const std::string& server, const std::string& tool, const tj::Value& args) {
    auto s = find_server(server);
    if (!s || !tool_ready(server, tool)) return tools::ToolOut::error("The MCP tool " + server + "/" + tool + " is not available now.");
    tj::Value p = tj::Value::object();
    p.set("name", tj::Value::string(tool));
    p.set("arguments", args.is_obj() ? args : tj::Value::object());
    tj::Value r;
    std::string err;
    bool lost = false;
    bool ok = s->t->request("tools/call", p, r, err, s->conf.timeout_s * 1000, &lost);
    if (!ok && lost) {
        // the HTTP server forgot the session: start a new one, once
        std::string e2;
        if (initialize(*s, e2)) { lost = false; ok = s->t->request("tools/call", p, r, err, s->conf.timeout_s * 1000, &lost); }
        else err += "; " + e2;
    }
    if (!ok) return tools::ToolOut::error("The MCP server \"" + server + "\" failed: " + err);
    std::string text;
    bool first = true;
    if (const tj::Value* c = r.get("content"); c && c->is_arr()) {
        for (auto& part : c->a) {
            std::string type = part.str_or("type", "");
            if (!first) text += "\n";
            first = false;
            if (type == "text") text += part.str_or("text", "");
            else text += "[" + (type.empty() ? std::string("unknown") : type.substr(0, 40)) + " content omitted]";
        }
    }
    if (first) {
        if (const tj::Value* sc = r.get("structuredContent"); sc && !sc->is_null()) text = sc->dump();
        else text = "(the tool returned no content)";
    }
    tools::ToolOut o = tools::ToolOut::ok(tj::utf8_sanitize(text));
    o.is_error = r.bool_or("isError", false);
    return o;
}

} // namespace nc::mcp
