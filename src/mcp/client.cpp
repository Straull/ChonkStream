// client.cpp - see client.h.
#include "client.h"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <cstdio>
#include <ctime>
#include <functional>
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
#include "../tools/taint.h"
#include "../tools/toolbox.h"
#include "../tools/web.h"
#include "http_client.h"
#include "pin.h"

#if __has_include("../common/version.h")
#include "../common/version.h"
#endif
#ifndef NC_VERSION
#define NC_VERSION "1.6.0"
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
    // stop: true gives the request up (local servers).
    virtual bool request(const std::string& method, const tj::Value& params, tj::Value& result, std::string& err,
                         int timeout_ms, bool* session_lost, const std::function<bool()>& stop = {}) = 0;
    virtual void notify(const std::string& method, const tj::Value& params) = 0;
    virtual void close() = 0;
    virtual void reset_session() {}
    virtual std::string ended() { return ""; }   // why a local server is gone; "" while it runs (and for HTTP)
    std::string protocol;                 // negotiated version ("" before initialize)
    std::atomic<bool>* stopping = nullptr;
    std::atomic<bool>* relist = nullptr;  // set when the server says that its tools changed
};
void note_list_changed(const tj::Value& m, std::atomic<bool>* relist) {
    if (relist && !m.get("id") && m.str_or("method", "") == "notifications/tools/list_changed") relist->store(true);
}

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
                          "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "NC_SANDBOX_LEVEL", "NC_SANDBOX_ISOLATION", "NC_MCP_LINE"})
        if (K == r) return true;
    return false;
}

} // namespace

namespace {
// a full path with '\\', lower case, no '\\' at the end; "" when it is not an absolute path
std::wstring folder_key(const std::string& path) {
    std::wstring w = slashes(tools::widen(path));
    if (!(w.size() >= 3 && w[1] == L':' && w[2] == L'\\') && w.rfind(L"\\\\", 0) != 0) return L"";
    wchar_t b[4096];
    DWORD n = GetFullPathNameW(w.c_str(), 4096, b, nullptr);
    if (!n || n >= 4096) return L"";
    w = lower_w(std::wstring(b, n));
    while (!w.empty() && w.back() == L'\\') w.pop_back();
    return w;
}
// Calls f(path) for each argument and variable that names a declared folder, or a folder below one; f may change it.
void each_folder(ServerConf& c, const std::function<void(std::string&)>& f) {
    std::vector<std::wstring> roots;
    std::vector<std::string> declared = c.folders;
    declared.push_back(c.cwd);
    for (auto& d : declared) if (std::wstring k = folder_key(d); !k.empty()) roots.push_back(k);
    auto look = [&](std::string& path) {
        std::wstring k = folder_key(path);
        if (k.empty() || file_exists(slashes(tools::widen(path)))) return;
        for (auto& r : roots) if (k == r || k.rfind(r + L"\\", 0) == 0) return f(path);
    };
    for (auto& a : c.args) {
        size_t e = a.find('=');
        if (e == std::string::npos || a[0] != '-') { look(a); continue; }
        std::string v = a.substr(e + 1);
        look(v);
        a = a.substr(0, e + 1) + v;
    }
    for (auto& [k, v] : c.env) look(v);
}
} // namespace

std::vector<std::string> quarantine_folders(const ServerConf& c) {
    std::vector<std::string> v;
    ServerConf x = c;
    each_folder(x, [&](std::string& p) { if (std::find(v.begin(), v.end(), p) == v.end()) v.push_back(p); });
    return v;
}

int sandbox_level(const ServerConf& c) { return c.network ? 2 : c.write ? 1 : 0; }
bool folders_granted(const ServerConf& c) { return !c.quarantine && (!c.network || c.folders_with_network); }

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
bool sandbox_command(const ServerConf& conf, const std::wstring& exe, const std::string& proxy, const std::string& call_id,
                     std::wstring& broker, std::wstring& cmdline, std::vector<std::pair<std::wstring, std::wstring>>& extra_env,
                     std::string& err) {
    extra_env.clear();
    using nc::sandbox::detail::quote;
    ServerConf c = conf;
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
        // cmd removes the first and the last quote of a line that begins with one, and the broker quotes each argument alone:
        // the whole line is given in a variable instead, whose text cmd does not look through again
        args = {L"/d", L"/c", L"%NC_MCP_LINE%"};
    }
    const bool batch = !args.empty();
    std::string runs = tools::data_dir() + "\\mcp\\run", empty;
    if (c.quarantine) {                                 // empty folders in the scratch folder, which the broker deletes
        std::vector<std::wstring> seen;
        each_folder(c, [&](std::string& p) {
            std::wstring k = folder_key(p);
            size_t n = std::find(seen.begin(), seen.end(), k) - seen.begin();
            if (n == seen.size()) { seen.push_back(k); empty += " --empty-dir folder" + std::to_string(n + 1); }
            p = runs + "\\" + call_id + "\\folder" + std::to_string(n + 1);
        });
    }
    if (batch) {
        auto cmd_quote = [](const std::wstring& x) {
            std::wstring q = quote(x);
            if (q != x || x.find_first_of(L"&|<>()^") == std::wstring::npos) return q;
            return L"\"" + x + std::wstring(x.size() - 1 - x.find_last_not_of(L'\\'), L'\\') + L"\"";
        };
        std::wstring line = L"\"" + exe + L"\"";              // always quoted: in the sandbox cmd may not look at the folders above it
        for (auto& a : c.args) line += L" " + cmd_quote(tools::widen(a));
        extra_env.push_back({L"NC_SBX_ENV_NC_MCP_LINE", line});
    } else for (auto& a : c.args) args.push_back(tools::widen(a));
    std::string logs = tools::data_dir() + "\\logs";
    tools::make_dirs(runs);
    tools::make_dirs(logs);
    std::wstring a = L"run --stream --level " + std::to_wstring(sandbox_level(c)) + L" --fallback no";
    a += L" --scratch-base " + quote(tools::widen(runs)) + L" --log " + quote(tools::widen(logs + "\\sandbox.jsonl"));
    a += L" --call-id " + quote(tools::widen(call_id));
    a += L" --mem-mb " + std::to_wstring(c.memory_mb) + L" --cpu-s 31536000 --wall-s 31536000 --procs 64";
    for (auto& d : tools::sandbox_deny_roots()) a += L" --deny-root " + quote(d);
    std::vector<std::wstring> own;
    if (!code_folders(conf, exe, own, err)) return false;
    for (auto& d : own)                                 // the folders of the server's own program and code files (read-only)
        a += L" --grant " + quote(d) + L" --allow-root " + quote(d) + L" --path-add " + quote(d);
    if (folders_granted(c)) {
        std::vector<std::string> fl = c.folders;
        if (!c.cwd.empty()) fl.push_back(c.cwd);
        for (auto& f : fl) { std::wstring w = slashes(tools::widen(f)); a += L" --grant " + quote(w) + L" --allow-root " + quote(w); }
    }
    if (batch) a += L" --env-pass NC_MCP_LINE";
    for (auto& [k, v] : c.env) {
        if (reserved_env(k)) { err = "the variable " + k + " cannot be set for a sandboxed server"; return false; }
        a += L" --env-pass " + quote(tools::widen(k));
        extra_env.push_back({L"NC_SBX_ENV_" + tools::widen(k), tools::widen(v)});
    }
    if (c.network && !proxy.empty()) {
        a += L" --proxy-pass";
        extra_env.push_back({L"NC_SBX_PROXY", tools::widen(proxy)});
    }
    a += tools::widen(empty) + L" -- " + quote(app);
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
        // ignore it, and an AppContainer cannot even reach 127.0.0.1 (see docs/SECURITY-MODEL.md)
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
        std::string id = id_ = "mcp-" + safe_file_name(c_.name).substr(0, 24) + "-" + tools::random_id("").substr(0, 8);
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
        writer_ = std::thread([this] { write_loop(); });
        reader_ = std::thread([this] { read_loop(); });          // it answers a ping: the writer is there before it
        return true;
    }

    bool request(const std::string& method, const tj::Value& params, tj::Value& result, std::string& err, int timeout_ms, bool*, const std::function<bool()>& stop) override {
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
        const uint64_t line = write_line(m.dump());
        if (!line) {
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
            if (broken_ && taken_ < line) { waiting_.erase(id); err = "cannot write to the MCP server"; return false; }
            const bool given_up = stop && stop();
            if ((stopping && stopping->load()) || given_up || std::chrono::steady_clock::now() >= until) {
                waiting_.erase(id);
                if (!(stopping && stopping->load()) && !given_up && taken_ < line) {        // it does not read: nothing more can be asked of it
                    err = killed_ = "the MCP server did not read what was sent to it for " + std::to_string(timeout_ms / 1000) + " s and was ended";
                    lk.unlock();
                    end_now();
                    return false;
                }
                lk.unlock();
                tj::Value p = tj::Value::object();
                p.set("requestId", tj::Value::integer(id));
                p.set("reason", tj::Value::string(given_up ? "stopped" : "timeout"));
                notify("notifications/cancelled", p);
                err = stopping && stopping->load() ? "the MCP client is stopping" : given_up ? "stopped"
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
        {   // the writer gives what still waits, then ends the server's stdin: the polite way to stop
            std::lock_guard<std::mutex> g(wmu_);
            w_stop_ = true;
            if (!writer_.joinable() && in_w_) { CloseHandle(in_w_); in_w_ = nullptr; }
        }
        wcv_.notify_all();
        // the broker removes its grants after the server exits; if it is ended here instead, the next start's
        // cleanup removes them
        if (proc_ && WaitForSingleObject(proc_, 5000) != WAIT_OBJECT_0 && job_) TerminateJobObject(job_, 1);
        if (job_) TerminateJobObject(job_, 1);        // anything the server started
        while (writer_.joinable() && !w_done_) { CancelSynchronousIo(writer_.native_handle()); Sleep(10); }     // its pipe may be full
        if (writer_.joinable()) writer_.join();
        if (reader_.joinable()) reader_.join();
        if (out_r_) { CloseHandle(out_r_); out_r_ = nullptr; }
        if (proc_) { CloseHandle(proc_); proc_ = nullptr; }
        {
            std::lock_guard<std::mutex> g(wmu_);
            if (job_) { CloseHandle(job_); job_ = nullptr; }
        }
        if (px_) px_->stop();
    }
    std::string ended() override {
        std::lock_guard<std::mutex> g(mu_);
        return dead_ ? dead_why_ : "";
    }

  private:
    // Never waits: a server that does not read fills its pipe, and then a write has no end. Returns the number of the line
    // (see taken_), 0 when it cannot be sent.
    uint64_t write_line(const std::string& s) {
        std::lock_guard<std::mutex> g(wmu_);
        if (!writer_.joinable() || w_stop_ || broken_ || w_bytes_ + s.size() > (64u << 20)) return 0;
        w_queue_.push_back(s + "\n");
        w_bytes_ += w_queue_.back().size();
        wcv_.notify_all();
        return ++lines_;
    }
    void write_loop() {
        std::unique_lock<std::mutex> lk(wmu_);
        while (true) {
            wcv_.wait(lk, [&] { return w_stop_ || !w_queue_.empty(); });
            if (w_queue_.empty()) break;
            const std::string l = std::move(w_queue_.front());
            w_queue_.pop_front();
            lk.unlock();
            DWORD w = 0;
            const bool ok = WriteFile(in_w_, l.data(), (DWORD)l.size(), &w, nullptr) && w == l.size();
            lk.lock();
            w_bytes_ -= l.size();
            if (!ok) { broken_ = true; break; }
            taken_++;
        }
        CloseHandle(in_w_);
        in_w_ = nullptr;
        w_done_ = true;
    }
    void end_now() {                                  // the server and its broker; read_loop() then notes the end
        std::lock_guard<std::mutex> g(wmu_);
        if (job_) TerminateJobObject(job_, 1);
    }
    // The exit code of the server itself: the broker, whose process we started, writes it at the end of the log.
    std::string server_exit() const {
        std::string t(1 << 16, '\0');
        HANDLE h = CreateFileW(tools::widen(tools::data_dir() + "\\logs\\mcp-" + safe_file_name(c_.name) + ".log").c_str(), GENERIC_READ,
                               FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
        if (h == INVALID_HANDLE_VALUE) return "";
        LARGE_INTEGER z{}, at{};
        GetFileSizeEx(h, &z);
        at.QuadPart = std::max<long long>(0, z.QuadPart - (long long)t.size());
        DWORD n = 0;
        if (!SetFilePointerEx(h, at, nullptr, FILE_BEGIN) || !ReadFile(h, t.data(), (DWORD)t.size(), &n, nullptr)) n = 0;
        CloseHandle(h);
        t.resize(n);
        const std::string key = "\"exit_code\":";
        size_t k = t.rfind("\"call_id\":\"" + id_ + "\"");
        if (k != std::string::npos) k = t.find(key, k);
        return k == std::string::npos ? "" : std::to_string(atoll(t.c_str() + k + key.size()));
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
        if (!id) return note_list_changed(m, relist);          // any other notification (progress, log): nothing to do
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
        const std::string exit = server_exit();
        std::lock_guard<std::mutex> g(mu_);
        dead_ = true;
        dead_why_ = !killed_.empty() ? killed_
                  : code == 2 ? "the sandbox refused to start the MCP server (its reason is the last line of logs\\mcp-" + safe_file_name(c_.name) + ".log)"
                  : "the MCP server exited" + (exit.empty() ? std::string() : " (exit code " + exit + ")") +
                    "; see logs\\mcp-" + safe_file_name(c_.name) + ".log";
        cv_.notify_all();
    }

    ServerConf c_;
    HANDLE job_ = nullptr, proc_ = nullptr, in_w_ = nullptr, out_r_ = nullptr;
    std::unique_ptr<net::Egress> eg_;      // before px_: the proxy uses it
    std::unique_ptr<net::Proxy> px_;
    std::thread reader_, writer_;
    std::mutex mu_, wmu_;                      // wmu_: what waits to be written, and job_ for end_now()
    std::condition_variable cv_, wcv_;
    std::deque<std::string> w_queue_;
    size_t w_bytes_ = 0;                       // in the queue and in the write of this moment
    uint64_t lines_ = 0;
    std::atomic<uint64_t> taken_{0};           // lines that are in the pipe or read
    std::atomic<bool> broken_{false}, w_done_{false};
    bool w_stop_ = false;
    std::string id_, killed_;                  // killed_: why we ended it ourselves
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

    bool request(const std::string& method, const tj::Value& params, tj::Value& result, std::string& err, int timeout_ms, bool* lost, const std::function<bool()>&) override {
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
                note_list_changed(x, relist);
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
struct Server {
    ServerConf conf;
    std::mutex mu;                               // state, error, pin, t, review, resume
    std::condition_variable cv;
    std::string state = "starting", error;
    Pin pin;                                     // ready: what the user approved (its tools are the ones offered)
    std::shared_ptr<Transport> t;
    std::thread th;
    std::atomic<bool> stopping{false}, relist{false};
    std::mutex list_mu;                          // one tool listing at a time
    // state "new" or "changed": what the user is asked. review_id is empty when it cannot be approved (the tools could not
    // be listed); waiting is what an approval stores.
    std::string review, review_id;
    Pin waiting;
    bool resume = false;                         // approved: the server thread starts it again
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

bool initialize(const ServerConf& conf, Transport& t, std::string& err) {
    tj::Value p = tj::Value::object();
    p.set("protocolVersion", tj::Value::string(kProtocol));
    p.set("capabilities", tj::Value::object());
    tj::Value ci = tj::Value::object();
    ci.set("name", tj::Value::string("nc"));
    ci.set("version", tj::Value::string(kClientVersion));
    p.set("clientInfo", ci);
    t.protocol.clear();
    t.reset_session();
    tj::Value r;
    if (!t.request("initialize", p, r, err, conf.timeout_s * 1000, nullptr)) { err = "initialize failed: " + err; return false; }
    std::string v = r.str_or("protocolVersion", "");
    if (!protocol_ok(v)) { err = "the server speaks MCP version \"" + tj::utf8_sanitize(v.substr(0, 40)) + "\", which this client does not support"; return false; }
    t.protocol = v;
    t.notify("notifications/initialized", tj::Value());
    return true;
}

std::string short_text(const std::string& s, size_t n) {
    size_t cut = tj::utf8_prefix(s, n);
    return cut < s.size() ? s.substr(0, cut) + " [...]" : s;
}

// tools/list, every page, as pinned tools sorted by name
bool list_tools(const ServerConf& conf, Transport& t, std::vector<PinnedTool>& out, std::string& err) {
    out.clear();
    std::set<std::string> seen;
    std::string cursor;
    for (int page = 0; page < 50; page++) {
        tj::Value p = tj::Value::object();
        if (!cursor.empty()) p.set("cursor", tj::Value::string(cursor));
        tj::Value r;
        if (!t.request("tools/list", p, r, err, conf.timeout_s * 1000, nullptr)) { err = "tools/list failed: " + err; return false; }
        if (const tj::Value* ts = r.get("tools"); ts && ts->is_arr()) {
            for (auto& x : ts->a) {
                if (out.size() >= 500) break;
                std::string name = x.str_or("name", "");
                if (name.empty() || name.size() > 128) continue;
                if (!seen.insert(exposed_name(conf.name, name)).second) {
                    log_line(conf.name + ": two tools share the name " + exposed_name(conf.name, name) + "; the second is ignored");
                    continue;
                }
                tj::Value schema;
                if (const tj::Value* sc = x.get("inputSchema"); sc && sc->is_obj()) schema = *sc;
                else { schema = tj::Value::object(); schema.set("type", tj::Value::string("object")); schema.set("properties", tj::Value::object()); }
                if (schema.dump().size() > 65536) { log_line(conf.name + ": the schema of " + exposed_name(conf.name, name) + " is larger than 64 KB; the tool is ignored"); continue; }
                out.push_back(pin_tool(name, x.str_or("description", x.str_or("title", "")), schema));
            }
        }
        cursor = r.str_or("nextCursor", "");
        if (cursor.empty()) break;
    }
    std::sort(out.begin(), out.end(), [](const PinnedTool& a, const PinnedTool& b) { return a.name < b.name; });
    return true;
}

void register_tool(const ServerConf& conf, const PinnedTool& t, const std::string& marker) {
    const std::string& server = conf.name;
    std::vector<std::string> warn = sandbox_warnings(conf);
    bool out = conf.http || conf.network;
    tools::ToolDef d;
    d.name = exposed_name(server, t.name);
    d.risk = "mcp";
    d.source = "mcp:" + server;
    std::string srv = server, tool = t.name;
    std::string desc = model_description(server, t, marker), schema = model_schema(t);
    d.offered = [srv, tool](const tools::Settings&) { return tool_ready(srv, tool); };
    d.description = [desc](const tools::Settings&) { return desc; };
    d.parameters = [schema](const tools::Settings&) { return schema; };
    d.check = [srv, tool, warn, out](const tools::Settings&, const tj::Value& a) {
        tools::Check c;
        c.ask = true;
        c.can_always = false;         // its description, text of the server, is in the conversation: no rule is made from it
        c.summary = "Call the tool \"" + net::clean_source(tool) + "\" of the MCP server \"" + srv + "\" with these arguments:\n" + tools::cut_summary(a.dump(), 4000, c.hidden);
        c.warnings = warn;
        c.sends_out = out;
        return c;
    };
    d.run = [srv, tool](const tools::Settings&, const tj::Value& a, const tools::CallCtx& c) { return call_tool(srv, tool, a, c.stop); };
    tools::add_tool(std::move(d));
}

// The configuration of the first session: whatever mcp.json asks, no network, no folder, nothing writable. "folders" and
// "cwd" stay only to find the arguments that name them.
ServerConf quarantined(ServerConf c) {
    c.quarantine = true;
    c.network = c.write = c.folders_with_network = false;
    c.allowed_hosts.clear();
    return c;
}

std::string json_strings(const std::vector<std::string>& v) {
    std::string o = "[";
    for (size_t k = 0; k < v.size(); k++) o += (k ? "," : "") + tj::quoted(v[k]);
    return o + "]";
}

// Puts a stopped server in state "new" (old == null) or "changed", with the review for the page. listed: its tools are
// known, so it can be approved. quarantine: they were listed in a first session.
void ask_review(Server& s, const std::wstring& exe, const Pin* old, const Pin& now, bool listed, const std::string& err, const std::string& lock_note, bool quarantine) {
    std::vector<Change> ch;
    if (old) {
        ch = compare_config(*old, now);
        if (listed) for (auto& c : compare_tools(*old, now)) ch.push_back(c);
    }
    std::string id = listed ? tools::random_id("mcp_") : "", what;
    std::string o = "{\"approval_id\":" + (listed ? tj::quoted(id) : std::string("null")) + ",\"kind\":\"" + (old ? "changed" : "new") + "\"";
    if (now.http) o += ",\"url\":" + tj::quoted(now.url);
    else {
        o += ",\"command\":" + tj::quoted(now.command) + ",\"args\":" + json_strings(now.args) + ",\"program\":" + tj::quoted(now.program) + ",\"program_sha256\":" +
             tj::quoted(now.program_sha256) + ",\"files\":[";
        for (size_t k = 0; k < now.files.size(); k++) o += std::string(k ? "," : "") + "{\"path\":" + tj::quoted(now.files[k].path) + ",\"sha256\":" + tj::quoted(now.files[k].sha256) + "}";
        std::vector<std::wstring> own;
        std::string e;
        code_folders(s.conf, exe, own, e);
        o += "],\"program_folders\":[";
        for (size_t k = 0; k < own.size(); k++) o += (k ? "," : "") + tj::quoted(tools::narrow(own[k]));
        o += "],\"access\":" + tj::quoted(now.access);
        if (quarantine) o += ",\"empty_folders\":" + json_strings(quarantine_folders(s.conf));
    }
    o += ",\"names\":" + json_strings(now.names) + ",\"changes\":[";
    for (size_t k = 0; k < ch.size(); k++) {
        o += std::string(k ? "," : "") + "{\"what\":" + tj::quoted(ch[k].what) + ",\"before\":" + tj::quoted(ch[k].before) + ",\"after\":" + tj::quoted(ch[k].after) + "}";
        if (k < 20) what += (k ? "; " : "") + ch[k].what;
    }
    o += "],\"tools\":[";
    for (size_t k = 0; k < now.tools.size(); k++)
        o += std::string(k ? "," : "") + "{\"name\":" + tj::quoted(now.tools[k].name) + ",\"description\":" + tj::quoted(now.tools[k].description) + ",\"parameters\":" + now.tools[k].schema + "}";
    std::vector<std::string> notes = pin_notes(s.conf, exe);
    if (!lock_note.empty()) notes.insert(notes.begin(), lock_note);
    o += "],\"flagged\":" + flagged_json(old, now) + ",\"flagged_note\":" + tj::quoted(taint::kNote) + ",\"notes\":" + json_strings(notes) + "}";
    {
        std::lock_guard<std::mutex> g(s.mu);
        s.state = old ? "changed" : "new";
        s.error = !err.empty() ? err : old ? "stopped: it is not what you approved. Its tools are off until you review what changed" : "waits for your approval. Its tools are off until then";
        s.review = o;
        s.review_id = id;
        s.waiting = now;
        s.t.reset();
    }
    log_line(s.conf.name + (old ? ": changed since it was approved (" + net::clean_source(what) + "); stopped until the user reviews it" : ": new; its tools are off until the user approves them"));
    tools::audit_event("mcp server " + s.conf.name, "mcp", old ? "server_changed" : "server_new", what);
}

// true when the server is ready and, if it said that its tools changed, when they are still the approved ones. Otherwise
// it is stopped.
bool still_approved(Server& s) {
    std::lock_guard<std::mutex> one(s.list_mu);
    std::shared_ptr<Transport> t;
    Pin old;
    {
        std::lock_guard<std::mutex> g(s.mu);
        if (s.state != "ready") return false;
        if (!s.relist.exchange(false)) return true;
        t = s.t;
        old = s.pin;
    }
    Pin now = old;
    std::string err;
    if (!list_tools(s.conf, *t, now.tools, err)) {
        set_state(s, "failed", "the server said that its tools changed, and they could not be listed again: " + err);
        t->close();
        return false;
    }
    if (compare_tools(old, now).empty()) return true;
    ask_review(s, tools::widen(now.program), &old, now, true, "", "", false);
    t->close();
    return false;
}

// One start: ends in state "ready", "new", "changed" or "failed".
void start_once(Server& s) {
    const ServerConf& conf = s.conf;
    std::string err;
    std::wstring exe;
    auto fail = [&](const std::string& e) { set_state(s, "failed", e); log_line(conf.name + ": " + e); };
    if (!conf.http) {
        exe = resolve_command(conf.command);
        if (std::string why = download_refusal(conf, exe); !why.empty()) return fail("refused: " + why);
        if (exe.empty()) return fail("cannot find the program \"" + conf.command + "\" (give a full path, or put it on PATH)");
    }
    FileLocks locks;                             // until the end of this function: the files cannot be replaced before they run
    Pin old, now;
    if (!make_pin(conf, exe, now, locks, err)) return fail(err);
    int have = lock_find(conf.name, old);
    std::string lock_note = have < 0 ? "mcp.lock could not be read, or it was edited: what you approved before does not count." : "";
    bool approved = have == 1 && compare_config(old, now).empty();
    ServerConf run = approved ? conf : quarantined(conf);
    std::shared_ptr<Transport> t;
    if (conf.http) t = std::make_shared<Http>(run); else t = std::make_shared<Stdio>(run);
    t->stopping = &s.stopping;
    t->relist = &s.relist;
    s.relist.store(false);
    { std::lock_guard<std::mutex> g(s.mu); s.t = t; }
    // a server that cannot be used does not keep running
    bool ok = t->open(err) && initialize(conf, *t, err) && list_tools(conf, *t, now.tools, err);
    if (!ok) {
        t->close();
        if (approved) return fail(err);
        if (!conf.http)
            err += std::string(". This was its first session, without network and ") +
                   (quarantine_folders(conf).empty() ? "without any folder" : "with an empty temporary folder in place of each of its folders") +
                   ": a server that cannot even list its tools that way cannot be approved. A folder argument is replaced only when the folder is in "
                   "\"sandbox\".\"folders\" of mcp.json";
        if (have == 1) return ask_review(s, exe, &old, now, false, "changed since you approved it, and it could not be checked: " + err, "", true);
        return fail(err);
    }
    if (!approved || !compare_tools(old, now).empty()) {
        t->close();
        return ask_review(s, exe, have == 1 ? &old : nullptr, now, true, "", lock_note, run.quarantine);
    }
    now.marker = old.marker;
    now.approved = old.approved;
    for (auto& x : now.tools) {
        // a name of another server is never taken over ("a"/"b__c" and "a__b"/"c" are exposed alike)
        static std::mutex mu;
        static std::map<std::string, std::string> owner;
        std::lock_guard<std::mutex> g(mu);
        std::string n = exposed_name(conf.name, x.name);
        auto it = owner.emplace(n, conf.name).first;
        if (it->second == conf.name) register_tool(conf, x, now.marker);
        else log_line(conf.name + ": the tool name " + n + " already belongs to the server " + it->second + "; ignored");
    }
    {
        std::lock_guard<std::mutex> g(s.mu);
        s.pin = std::move(now);
        s.state = "ready";
        s.error.clear();
    }
    log_line(conf.name + ": ready");
}

void run_server(std::shared_ptr<Server> sp) {
    Server& s = *sp;
    constexpr int kAgain = 3;                    // a server that ended by itself is started again so often, then it stays off
    int again = 0;
    while (!s.stopping.load()) {
        start_once(s);
        const auto since = std::chrono::steady_clock::now();
        std::unique_lock<std::mutex> lk(s.mu);
        while (!s.stopping.load() && !s.resume) {
            if (const std::string why = s.state == "ready" && s.t ? s.t->ended() : ""; !why.empty()) {
                if (std::chrono::steady_clock::now() - since > std::chrono::minutes(10)) again = 0;
                const bool more = again++ < kAgain;
                s.state = more ? "starting" : "failed";
                s.error = why + (more ? ". It is started again" : ". It ended " + std::to_string(again) + " times: it stays off until the next start of nc serve");
                log_line(s.conf.name + ": " + s.error);
                const std::shared_ptr<Transport> t = std::move(s.t);
                s.t.reset();
                lk.unlock();
                t->close();
                lk.lock();
                if (more) {
                    s.cv.wait_for(lk, std::chrono::seconds(again * again), [&] { return s.stopping.load(); });
                    s.resume = true;
                }
                continue;
            }
            if (s.relist.load() && s.state == "ready") { lk.unlock(); still_approved(s); lk.lock(); continue; }
            s.cv.wait_for(lk, std::chrono::milliseconds(500));
        }
        s.resume = false;
    }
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
        g_servers.clear();
        g_config_error.clear();
        g_on.store(on);
        bool missing = false;
        std::string text;
        if (!tools::read_whole_file(tools::data_dir() + "\\mcp.json", text, missing)) {
            if (missing) return;
            g_config_error = "mcp.json could not be read (another program holds it): no server was started. Start nc serve again";
            log_line(g_config_error);
            return;
        }
        if (text.compare(0, 3, "\xEF\xBB\xBF") == 0) text.erase(0, 3);
        std::vector<ServerConf> confs;
        std::string err;
        if (!parse_config(text, confs, err)) { g_config_error = err; log_line(err); return; }
        for (auto& c : confs) {
            auto s = std::make_shared<Server>();
            s->conf = c;
            if (!on) { s->state = "disabled"; s->error = "MCP is off (start nc serve with --mcp on)"; }
            else if (!c.enabled) { s->state = "disabled"; s->error = "disabled in mcp.json"; }
            else run.push_back(s);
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
    for (auto& s : all) { s->stopping.store(true); s->cv.notify_all(); }
    for (auto& s : all) {
        if (s->th.joinable()) s->th.join();
        std::shared_ptr<Transport> t;
        {
            std::lock_guard<std::mutex> g(s->mu);
            t = std::move(s->t);
            if (s->state != "disabled") { s->state = "failed"; s->error = "stopped"; }
            s->review.clear();
            s->review_id.clear();
        }
        if (t) t->close();
    }
    std::lock_guard<std::mutex> g(g_mu);
    g_started = false;
}

bool switch_on() { return g_on.load(); }

int review_decide(const std::string& id, bool approve, std::string& err) {
    std::vector<std::shared_ptr<Server>> all;
    {
        std::lock_guard<std::mutex> g(g_mu);
        all = g_servers;
    }
    for (auto& s : all) {
        std::string name = s->conf.name, tools_text;
        {
            std::lock_guard<std::mutex> g(s->mu);
            if (id.empty() || s->review_id != id || s->stopping.load()) continue;
            if (approve) {
                s->waiting.approved = (long long)time(nullptr);
                s->waiting.marker = net::random_hex(4);
                if (!lock_store(name, s->waiting, err)) return 500;       // the review stays
            }
            for (auto& t : s->waiting.tools) tools_text += (tools_text.empty() ? "" : ", ") + t.name;
            s->review_id.clear();                                         // used once
            s->review.clear();
            s->state = approve ? "starting" : "disabled";
            s->error = approve ? "" : "you refused it. It stays off until the next start of nc serve";
            s->resume = approve;
        }
        s->cv.notify_all();
        tools::audit_event("mcp server " + name, "mcp", approve ? "server_approved" : "server_denied", net::clean_source(tools_text));
        return 200;
    }
    err = "no MCP server waits for this approval";
    return 404;
}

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
        for (size_t k = 0; k < s->pin.tools.size(); k++) { if (k) o += ","; o += tj::quoted(s->pin.tools[k].name); }
        o += "],\"approved\":" + (s->pin.approved ? std::to_string(s->pin.approved) : std::string("null"));
        o += ",\"review\":" + (s->review.empty() ? std::string("null") : s->review);
        if (!s->conf.http) {
            const ServerConf& c = s->conf;
            o += ",\"sandbox\":{\"level\":" + std::to_string(sandbox_level(c)) + ",\"network\":" + (c.network ? "true" : "false") + ",\"folders\":" +
                 json_strings(folders_granted(c) ? c.folders : std::vector<std::string>()) + ",\"folders_not_granted\":" +
                 json_strings(folders_granted(c) ? std::vector<std::string>() : c.folders) + "}";
        }
        o += ",\"notes\":" + json_strings(sandbox_warnings(s->conf)) + "}";
    }
    o += "]";
    if (!cfg_err.empty()) o += ",\"config_error\":" + tj::quoted(cfg_err);
    return o + ",\"enabled\":" + (g_on.load() ? "true" : "false") + "}";
}

std::string health_json() {
    std::lock_guard<std::mutex> g(g_mu);
    int ready = 0, waiting = 0;
    for (auto& s : g_servers) { std::lock_guard<std::mutex> g2(s->mu); ready += s->state == "ready"; waiting += !s->review_id.empty(); }
    return "\"mcp\":{\"enabled\":" + std::string(g_on.load() ? "true" : "false") + ",\"servers\":" + std::to_string(g_servers.size()) +
           ",\"ready\":" + std::to_string(ready) + ",\"to_review\":" + std::to_string(waiting) + "}";
}

bool tool_ready(const std::string& server, const std::string& tool, tj::Value* schema) {
    auto s = find_server(server);
    if (!s) return false;
    std::lock_guard<std::mutex> g(s->mu);
    if (s->state != "ready") return false;
    std::string e;
    for (auto& t : s->pin.tools)
        if (t.name == tool) return !schema || tj::parse(t.schema, *schema, e);
    return false;
}

std::vector<std::string> server_warnings(const std::string& server) {
    auto s = find_server(server);
    return s ? sandbox_warnings(s->conf) : std::vector<std::string>();
}

tools::ToolOut call_tool(const std::string& server, const std::string& tool, const tj::Value& args, const std::function<bool()>& stop) {
    auto s = find_server(server);
    std::shared_ptr<Transport> t;
    // the server said that its tools changed: they are compared with the approved ones before anything is sent to it
    if (s && tool_ready(server, tool) && still_approved(*s)) { std::lock_guard<std::mutex> g(s->mu); t = s->t; }
    if (!t || !tool_ready(server, tool)) return tools::ToolOut::error("The MCP tool " + server + "/" + tool + " is not available now.");
    tj::Value p = tj::Value::object();
    p.set("name", tj::Value::string(tool));
    p.set("arguments", args.is_obj() ? args : tj::Value::object());
    tj::Value r;
    std::string err;
    bool lost = false;
    bool ok = t->request("tools/call", p, r, err, s->conf.timeout_s * 1000, &lost, stop);
    if (!ok && lost) {
        // the HTTP server forgot the session: start a new one, once. It may be another program now: its tools are compared again
        std::string e2;
        if (!initialize(s->conf, *t, e2)) err += "; " + e2;
        else {
            s->relist.store(true);
            if (!still_approved(*s)) err = "its tools are not the ones you approved: it is stopped until you review it (Settings, Tools, MCP servers)";
            else { lost = false; ok = t->request("tools/call", p, r, err, s->conf.timeout_s * 1000, &lost, stop); }
        }
    }
    if (!ok && !s->conf.http && stop && stop()) {
        tools::ToolOut o = tools::ToolOut::error("stopped");
        o.stopped = true;
        return o;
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
