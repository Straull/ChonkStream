// sandbox_client.h - starts one command through the tool sandbox broker (nc-sandbox.exe, tools/sandbox/) and returns its
// output, its exit code, the limits it hit and what the broker refused. Header only, Win32 only, no other dependency.
//
//   nc::sandbox::Request q;
//   q.level = 1;                                      // 0 read grants only, 1 + write the scratch folder, 2 + network
//   q.program = L"C:\\Windows\\System32\\cmd.exe";    // absolute path (the broker never searches PATH)
//   q.args = {L"/c", L"echo hi"};
//   q.scratch_base = data_dir + L"\\tools\\run";      // the call's working folder is <scratch_base>\<call id>
//   q.grants = {notes}; q.allow_roots = {notes};      // read-only folders, and where grants may come from
//   q.deny_roots = {engine_dir, data_dir};            // never granted
//   nc::sandbox::Result r = nc::sandbox::run(q);
//   if (!r.ran) -> r.refused says why nothing ran; else r.out, r.err, r.exit_code, r.limits_hit, r.exit_reason
//
// The broker answers one JSON object on its stdout; Result::json keeps it whole. The broker is looked for next to the
// current executable unless Request::broker is set. If the broker itself does not answer within wall_s + 60 s it is
// terminated; its job object then kills the command, and the next broker start removes the grants it left.
#pragma once
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace nc {
namespace sandbox {

struct Request {
    std::wstring broker;                                     // nc-sandbox.exe; "" = next to the current executable
    int level = 0;
    std::wstring program;                                    // absolute path of the program
    std::vector<std::wstring> args;
    std::vector<std::wstring> grants, allow_roots, deny_roots, path_add;
    std::vector<std::pair<std::wstring, std::wstring>> env;  // extra variables (reserved names are refused)
    std::wstring scratch_base, state_dir, log_file, proxy, call_id;
    unsigned mem_mb = 1024, cpu_s = 30, wall_s = 30, procs = 16;
    uint64_t out_max = 1 << 20;
    std::string fallback = "no";                             // no | auto | only (see docs/SECURITY-MODEL.md)
    bool send_stdin = false;                                 // give stdin_data to the command (else it reads end of file)
    std::string stdin_data;
    std::wstring stdin_file;                                 // when set, stdin_data becomes this file of the scratch folder instead
    bool keep_scratch = false;
    bool log_args = false;
    bool scratch_ready = false;                              // <scratch_base>\<call_id> exists already, filled by the caller
    std::wstring cwd;                                        // a folder of the scratch folder: current directory of the command
    unsigned disk_mb = 0;                                    // the call ends when it has written more than this (0 = no limit)
    std::function<bool()> stop;                              // asked several times per second; true: the call is ended
};

struct Result {
    bool ran = false;                                        // the command was started
    std::string refused;                                     // why nothing ran ("" when it ran)
    std::vector<std::pair<std::string, std::string>> denied; // refused grants: path, reason
    int exit_code = 0;
    std::string exit_reason;                                 // exited | wall_time | cpu_time | memory
    std::string isolation;                                   // appcontainer | restricted_token
    std::string network;                                     // what the network isolation is for this call
    std::string out, err;
    bool out_truncated = false, err_truncated = false;
    bool stopped = false;                                    // ended by Request::stop
    std::vector<std::string> limits_hit;                     // wall_time cpu_time memory processes output disk leftover_processes_killed
    std::wstring scratch;                                    // kept scratch folder (keep_scratch)
    uint64_t duration_ms = 0;
    std::string json;                                        // the broker's whole answer
};

namespace detail {

inline std::string w2u(const std::wstring& w) {
    if (w.empty()) return {};
    int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), nullptr, 0, nullptr, nullptr);
    std::string s(n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), s.data(), n, nullptr, nullptr);
    return s;
}
inline std::wstring u2w(const std::string& s) {
    if (s.empty()) return {};
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
    std::wstring w(n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), w.data(), n);
    return w;
}
inline std::wstring quote(const std::wstring& a) {
    if (!a.empty() && a.find_first_of(L" \t\n\v\"") == std::wstring::npos) return a;
    std::wstring o = L"\"";
    for (size_t i = 0;; i++) {
        size_t bs = 0;
        while (i < a.size() && a[i] == L'\\') { bs++; i++; }
        if (i == a.size()) { o.append(bs * 2, L'\\'); break; }
        if (a[i] == L'"') { o.append(bs * 2 + 1, L'\\'); o += L'"'; }
        else { o.append(bs, L'\\'); o += a[i]; }
    }
    return o + L"\"";
}

// a small JSON reader for the broker's answer
struct J {
    enum T { Null, Bool, Num, Str, Arr, Obj } t = Null;
    bool b = false;
    double n = 0;
    std::string s;
    std::vector<J> a;
    std::vector<std::pair<std::string, J>> o;
    const J* get(const char* k) const {
        for (auto& p : o) if (p.first == k) return &p.second;
        return nullptr;
    }
    std::string str(const char* k) const { const J* v = get(k); return v && v->t == Str ? v->s : std::string(); }
    double num(const char* k) const { const J* v = get(k); return v && v->t == Num ? v->n : 0; }
    bool boolean(const char* k) const { const J* v = get(k); return v && v->t == Bool && v->b; }
};
struct Parser {
    const std::string& s;
    size_t i = 0;
    bool bad = false;
    explicit Parser(const std::string& x) : s(x) {}
    void ws() { while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) i++; }
    static void put_utf8(std::string& o, unsigned cp) {
        if (cp < 0x80) o += (char)cp;
        else if (cp < 0x800) { o += (char)(0xC0 | (cp >> 6)); o += (char)(0x80 | (cp & 0x3F)); }
        else if (cp < 0x10000) { o += (char)(0xE0 | (cp >> 12)); o += (char)(0x80 | ((cp >> 6) & 0x3F)); o += (char)(0x80 | (cp & 0x3F)); }
        else { o += (char)(0xF0 | (cp >> 18)); o += (char)(0x80 | ((cp >> 12) & 0x3F)); o += (char)(0x80 | ((cp >> 6) & 0x3F)); o += (char)(0x80 | (cp & 0x3F)); }
    }
    std::string string() {
        std::string o;
        i++;
        while (i < s.size() && s[i] != '"') {
            char c = s[i++];
            if (c != '\\') { o += c; continue; }
            if (i >= s.size()) { bad = true; break; }
            char e = s[i++];
            switch (e) {
                case 'n': o += '\n'; break;
                case 'r': o += '\r'; break;
                case 't': o += '\t'; break;
                case 'b': o += '\b'; break;
                case 'f': o += '\f'; break;
                case 'u': {
                    if (i + 4 > s.size()) { bad = true; return o; }
                    unsigned cp = (unsigned)strtoul(s.substr(i, 4).c_str(), nullptr, 16);
                    i += 4;
                    if (cp >= 0xD800 && cp < 0xDC00 && i + 6 <= s.size() && s[i] == '\\' && s[i + 1] == 'u') {
                        unsigned lo = (unsigned)strtoul(s.substr(i + 2, 4).c_str(), nullptr, 16);
                        if (lo >= 0xDC00 && lo < 0xE000) { cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00); i += 6; }
                    }
                    put_utf8(o, cp);
                    break;
                }
                default: o += e;
            }
        }
        if (i >= s.size()) bad = true;
        i++;
        return o;
    }
    J value(int depth = 0) {
        J v;
        ws();
        if (i >= s.size() || depth > 32) { bad = true; return v; }
        char c = s[i];
        if (c == '{') {
            v.t = J::Obj; i++; ws();
            if (i < s.size() && s[i] == '}') { i++; return v; }
            while (!bad) {
                ws();
                if (i >= s.size() || s[i] != '"') { bad = true; break; }
                std::string k = string();
                ws();
                if (i >= s.size() || s[i] != ':') { bad = true; break; }
                i++;
                v.o.push_back({k, value(depth + 1)});
                ws();
                if (i < s.size() && s[i] == ',') { i++; continue; }
                if (i < s.size() && s[i] == '}') { i++; break; }
                bad = true;
            }
        } else if (c == '[') {
            v.t = J::Arr; i++; ws();
            if (i < s.size() && s[i] == ']') { i++; return v; }
            while (!bad) {
                v.a.push_back(value(depth + 1));
                ws();
                if (i < s.size() && s[i] == ',') { i++; continue; }
                if (i < s.size() && s[i] == ']') { i++; break; }
                bad = true;
            }
        } else if (c == '"') { v.t = J::Str; v.s = string(); }
        else if (s.compare(i, 4, "true") == 0) { v.t = J::Bool; v.b = true; i += 4; }
        else if (s.compare(i, 5, "false") == 0) { v.t = J::Bool; i += 5; }
        else if (s.compare(i, 4, "null") == 0) { i += 4; }
        else {
            char* e = nullptr;
            v.t = J::Num; v.n = strtod(s.c_str() + i, &e);
            if (e == s.c_str() + i) bad = true;
            i = (size_t)(e - s.c_str());
        }
        return v;
    }
};

inline std::wstring broker_next_to_module() {
    wchar_t b[4096];
    DWORD n = GetModuleFileNameW(nullptr, b, 4096);
    std::wstring p(b, n);
    size_t k = p.find_last_of(L"\\/");
    return (k == std::wstring::npos ? std::wstring() : p.substr(0, k + 1)) + L"nc-sandbox.exe";
}

// runs the broker with a command line; returns its stdout ("" + err on failure)
inline bool run_broker(const std::wstring& broker, const std::wstring& args, const std::string* stdin_data, DWORD timeout_ms,
                       std::string& out, std::string& err, const std::function<bool()>* stop = nullptr) {
    SECURITY_ATTRIBUTES sa{sizeof sa, nullptr, TRUE};
    HANDLE out_r, out_w, in_r, in_w;
    if (!CreatePipe(&out_r, &out_w, &sa, 0)) { err = "pipe"; return false; }
    if (!CreatePipe(&in_r, &in_w, &sa, 0)) { CloseHandle(out_r); CloseHandle(out_w); err = "pipe"; return false; }
    SetHandleInformation(out_r, HANDLE_FLAG_INHERIT, 0);
    SetHandleInformation(in_w, HANDLE_FLAG_INHERIT, 0);
    HANDLE nul = CreateFileW(L"NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, nullptr);
    HANDLE inherit[3] = {in_r, out_w, nul};
    SIZE_T sz = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &sz);
    std::vector<BYTE> al(sz);
    auto attrs = (LPPROC_THREAD_ATTRIBUTE_LIST)al.data();
    InitializeProcThreadAttributeList(attrs, 1, 0, &sz);
    UpdateProcThreadAttribute(attrs, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherit, nul != INVALID_HANDLE_VALUE ? sizeof inherit : 2 * sizeof(HANDLE), nullptr, nullptr);
    STARTUPINFOEXW si{};
    si.StartupInfo.cb = sizeof si;
    si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    si.StartupInfo.hStdInput = in_r;
    si.StartupInfo.hStdOutput = out_w;
    si.StartupInfo.hStdError = nul != INVALID_HANDLE_VALUE ? nul : out_w;
    si.lpAttributeList = attrs;
    std::wstring cmd = quote(broker) + L" " + args;
    PROCESS_INFORMATION pi{};
    BOOL ok = CreateProcessW(broker.c_str(), cmd.data(), nullptr, nullptr, TRUE, EXTENDED_STARTUPINFO_PRESENT | CREATE_NO_WINDOW,
                             nullptr, nullptr, &si.StartupInfo, &pi);
    DWORD e = GetLastError();
    DeleteProcThreadAttributeList(attrs);
    CloseHandle(out_w); CloseHandle(in_r);
    if (nul != INVALID_HANDLE_VALUE) CloseHandle(nul);
    if (!ok) { CloseHandle(out_r); CloseHandle(in_w); err = "cannot_start_broker_" + std::to_string(e); return false; }
    CloseHandle(pi.hThread);
    std::thread tin([in_w, stdin_data] {
        if (stdin_data) {
            size_t off = 0;
            while (off < stdin_data->size()) {
                DWORD w = 0, n = (DWORD)std::min<size_t>(stdin_data->size() - off, 1 << 16);
                if (!WriteFile(in_w, stdin_data->data() + off, n, &w, nullptr)) break;
                off += w;
            }
        }
        CloseHandle(in_w);
    });
    std::thread tout([&out, out_r] {
        char buf[65536]; DWORD n = 0;
        while (ReadFile(out_r, buf, sizeof buf, &n, nullptr) && n) out.append(buf, n);
    });
    bool done = false, stopped = false;
    for (const ULONGLONG until = GetTickCount64() + timeout_ms; !done && !stopped && GetTickCount64() < until;) {
        done = WaitForSingleObject(pi.hProcess, stop ? 100 : timeout_ms) == WAIT_OBJECT_0;
        stopped = !done && stop && (*stop)();
    }
    if (!done) { TerminateProcess(pi.hProcess, 1); WaitForSingleObject(pi.hProcess, 5000); err = stopped ? "stopped" : "broker_timeout"; }
    tout.join();
    CloseHandle(out_r);
    CancelSynchronousIo(tin.native_handle());
    tin.join();
    CloseHandle(pi.hProcess);
    return done;
}

}  // namespace detail

inline Result run(const Request& q) {
    using detail::quote;
    Result r;
    std::wstring a = L"run --level " + std::to_wstring(q.level);
    for (auto& g : q.grants) a += L" --grant " + quote(g);
    for (auto& g : q.allow_roots) a += L" --allow-root " + quote(g);
    for (auto& g : q.deny_roots) a += L" --deny-root " + quote(g);
    for (auto& g : q.path_add) a += L" --path-add " + quote(g);
    for (auto& [k, v] : q.env) a += L" --env " + quote(k + L"=" + v);
    if (!q.scratch_base.empty()) a += L" --scratch-base " + quote(q.scratch_base);
    if (!q.state_dir.empty()) a += L" --state-dir " + quote(q.state_dir);
    if (!q.log_file.empty()) a += L" --log " + quote(q.log_file);
    if (!q.proxy.empty()) a += L" --proxy " + quote(q.proxy);
    if (!q.call_id.empty()) a += L" --call-id " + quote(q.call_id);
    a += L" --mem-mb " + std::to_wstring(q.mem_mb) + L" --cpu-s " + std::to_wstring(q.cpu_s) + L" --wall-s " +
         std::to_wstring(q.wall_s) + L" --procs " + std::to_wstring(q.procs) + L" --out-max " + std::to_wstring(q.out_max);
    a += L" --fallback " + std::wstring(q.fallback.begin(), q.fallback.end());
    if (!q.stdin_file.empty()) a += L" --stdin-file " + quote(q.stdin_file);
    else if (q.send_stdin) a += L" --stdin";
    if (q.keep_scratch) a += L" --keep-scratch";
    if (q.log_args) a += L" --log-args";
    if (q.scratch_ready) a += L" --scratch-ready";
    if (!q.cwd.empty()) a += L" --cwd " + quote(q.cwd);
    if (q.disk_mb) a += L" --disk-mb " + std::to_wstring(q.disk_mb);
    a += L" -- " + quote(q.program);
    for (auto& x : q.args) a += L" " + quote(x);
    std::wstring broker = q.broker.empty() ? detail::broker_next_to_module() : q.broker;
    std::string out, err;
    detail::run_broker(broker, a, q.send_stdin || !q.stdin_file.empty() ? &q.stdin_data : nullptr, (q.wall_s + 60) * 1000, out, err, q.stop ? &q.stop : nullptr);
    r.json = out;
    detail::Parser p(out);
    detail::J v = p.value();
    if (p.bad || v.t != detail::J::Obj) {
        r.refused = err.empty() ? "broker_answer_unreadable" : err;
        r.stopped = err == "stopped";
        return r;
    }
    r.ran = v.boolean("ok");
    r.refused = r.ran ? "" : (v.str("refused").empty() ? "refused" : v.str("refused"));
    if (const detail::J* d = v.get("denied"))
        for (auto& x : d->a) r.denied.push_back({x.str("path"), x.str("reason")});
    if (const detail::J* l = v.get("limits_hit"))
        for (auto& x : l->a) if (x.t == detail::J::Str) r.limits_hit.push_back(x.s);
    r.exit_code = (int)v.num("exit_code");
    r.exit_reason = v.str("exit_reason");
    r.isolation = v.str("isolation");
    r.network = v.str("network");
    r.out = v.str("stdout");
    r.err = v.str("stderr");
    r.out_truncated = v.boolean("stdout_truncated");
    r.err_truncated = v.boolean("stderr_truncated");
    r.scratch = detail::u2w(v.str("scratch"));
    r.duration_ms = (uint64_t)v.num("duration_ms");
    return r;
}

// removes the grants left by brokers that died; returns the broker's answer
inline std::string cleanup_stale(const std::wstring& broker, const std::wstring& state_dir) {
    std::wstring a = L"cleanup";
    if (!state_dir.empty()) a += L" --state-dir " + detail::quote(state_dir);
    std::string out, err;
    detail::run_broker(broker.empty() ? detail::broker_next_to_module() : broker, a, nullptr, 120000, out, err);
    return out.empty() ? err : out;
}

}  // namespace sandbox
}  // namespace nc
