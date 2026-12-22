// t_sandbox.cpp - negative and positive tests of the tool sandbox broker (tools/sandbox/nc_sandbox.cpp) through its client
// header (src/tools/sandbox_client.h). Win32 only, no GPU, no model.
//   t_sandbox <scratch folder> [--no-public]
// Needs build\nc-sandbox.exe and build\sb-probe.exe next to it (tools\sandbox\build_sandbox.ps1). Optional: a Python
// folder <scratch>\py (python.exe + Lib + DLLs) for the interpreter tests (skipped, and said so, when absent).
// Every test that a protection must pass is a CHECK; lines starting with INFO state what is reduced or not enforced.
// One TCP connection attempt is made to a public address (1.1.1.1:443) at level 0 and level 2, and in the fallback,
// unless --no-public. Prints "ALL: PASS" and returns 0 on success.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <shellapi.h>
#include <aclapi.h>
#include <sddl.h>
#include <tlhelp32.h>

#include <atomic>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "tools/sandbox_client.h"

using nc::sandbox::Request;
using nc::sandbox::Result;

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                                     \
    do {                                                                  \
        g_checks++;                                                       \
        if (!(c)) {                                                       \
            g_fail++;                                                     \
            printf("  FAIL %s:%d: %s | ", __FILE__, __LINE__, #c);        \
            printf(__VA_ARGS__);                                          \
            printf("\n");                                                 \
        }                                                                 \
    } while (0)

static std::wstring S, T, BIN, GRANTED, GRANTED2, OUTSIDE, SCRATCH, STATE, LOGF, PY, BROKER, BUILD, PROBE;
static bool g_public = true;

static std::string u8(const std::wstring& w) { return nc::sandbox::detail::w2u(w); }
static std::wstring env(const wchar_t* n) {
    wchar_t b[32768];
    DWORD k = GetEnvironmentVariableW(n, b, 32768);
    return k && k < 32768 ? std::wstring(b, k) : L"";
}
static bool exists(const std::wstring& p) { return GetFileAttributesW(p.c_str()) != INVALID_FILE_ATTRIBUTES; }
static void write_file(const std::wstring& p, const char* s) {
    HANDLE h = CreateFileW(p.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, 0, nullptr);
    DWORD w;
    if (h != INVALID_HANDLE_VALUE) { WriteFile(h, s, (DWORD)strlen(s), &w, nullptr); CloseHandle(h); }
}
static std::string read_file(const std::wstring& p) {
    HANDLE h = CreateFileW(p.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
    if (h == INVALID_HANDLE_VALUE) return "";
    std::string s; char b[65536]; DWORD n;
    while (ReadFile(h, b, sizeof b, &n, nullptr) && n) s.append(b, n);
    CloseHandle(h);
    return s;
}
static void delete_tree(const std::wstring& d) {                 // never follows a junction
    WIN32_FIND_DATAW fd;
    HANDLE f = FindFirstFileW((d + L"\\*").c_str(), &fd);
    if (f != INVALID_HANDLE_VALUE) {
        do {
            if (!wcscmp(fd.cFileName, L".") || !wcscmp(fd.cFileName, L"..")) continue;
            std::wstring p = d + L"\\" + fd.cFileName;
            if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
                if (fd.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) RemoveDirectoryW(p.c_str()); else delete_tree(p);
            } else DeleteFileW(p.c_str());
        } while (FindNextFileW(f, &fd));
        FindClose(f);
    }
    RemoveDirectoryW(d.c_str());
}
static int run_plain(const std::wstring& cmdline) {
    STARTUPINFOW si{sizeof si};
    PROCESS_INFORMATION pi{};
    std::wstring c = cmdline;
    if (!CreateProcessW(nullptr, c.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi)) return -1;
    WaitForSingleObject(pi.hProcess, 30000);
    DWORD code = 1; GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hThread); CloseHandle(pi.hProcess);
    return (int)code;
}
static std::string dacl_sddl(const std::wstring& p) {
    PSECURITY_DESCRIPTOR sd = nullptr;
    if (GetNamedSecurityInfoW(p.c_str(), SE_FILE_OBJECT, DACL_SECURITY_INFORMATION, nullptr, nullptr, nullptr, nullptr, &sd)) return "?";
    LPWSTR s = nullptr;
    ConvertSecurityDescriptorToStringSecurityDescriptorW(sd, SDDL_REVISION_1, DACL_SECURITY_INFORMATION, &s, nullptr);
    std::string r = s ? u8(s) : "?";
    if (s) LocalFree(s);
    LocalFree(sd);
    return r;
}
static bool pid_alive(DWORD pid) {
    HANDLE h = OpenProcess(SYNCHRONIZE, FALSE, pid);
    if (!h) return false;
    bool alive = WaitForSingleObject(h, 0) == WAIT_TIMEOUT;
    CloseHandle(h);
    return alive;
}
static std::string line_of(const std::string& out, const char* step, int nth = 0) {   // nth line starting with "<step>:"
    size_t i = 0;
    std::string key = std::string(step) + ":";
    while (i < out.size()) {
        size_t e = out.find('\n', i);
        if (e == std::string::npos) e = out.size();
        std::string l = out.substr(i, e - i);
        if (!l.empty() && l.back() == '\r') l.pop_back();
        if (l.compare(0, key.size(), key) == 0 && nth-- == 0) return l;
        i = e + 1;
    }
    return "";
}
static bool has(const std::vector<std::string>& v, const char* s) {
    for (auto& x : v) if (x == s) return true;
    return false;
}

// ------------------------------------------------------------------------------------------------ local test server
static std::atomic<int> g_accepted{0};
static int g_port = 0;
static SOCKET g_listen = INVALID_SOCKET;
static void start_server() {
    WSADATA wd; WSAStartup(MAKEWORD(2, 2), &wd);
    g_listen = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    sockaddr_in sa{}; sa.sin_family = AF_INET; sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK); sa.sin_port = 0;
    bind(g_listen, (sockaddr*)&sa, sizeof sa);
    int l = sizeof sa; getsockname(g_listen, (sockaddr*)&sa, &l);
    g_port = ntohs(sa.sin_port);
    listen(g_listen, 16);
    std::thread([] {
        for (;;) {
            SOCKET c = accept(g_listen, nullptr, nullptr);
            if (c == INVALID_SOCKET) return;
            g_accepted++;
            closesocket(c);
        }
    }).detach();
}

// ------------------------------------------------------------------------------------------------ calls
static Request base(int level, const char* fallback = "no") {
    Request q;
    q.broker = BROKER;
    q.level = level;
    q.fallback = fallback;
    q.program = PROBE;
    q.grants = {BIN};
    q.allow_roots = {BIN, GRANTED, GRANTED2, PY};
    q.deny_roots = {BUILD};
    q.scratch_base = SCRATCH;
    q.state_dir = STATE;
    q.log_file = LOGF;
    q.wall_s = 30;
    return q;
}
static std::vector<std::wstring> steps(std::initializer_list<std::vector<std::wstring>> list) {
    std::vector<std::wstring> a;
    for (auto& s : list) {
        if (!a.empty()) a.push_back(L"+");
        for (auto& x : s) a.push_back(x);
    }
    return a;
}

static void file_battery(const char* mode, const char* fallback, int level, const std::wstring& profile_file,
                         const std::wstring& next_to_engine) {
    printf("-- file isolation, %s, level %d\n", mode, level);
    std::string before = dacl_sddl(GRANTED);
    Request q = base(level, fallback);
    q.grants = {BIN, GRANTED};
    q.keep_scratch = true;
    q.args = steps({{L"whoami"},
                    {L"read", GRANTED + L"\\inside.txt"},
                    {L"read", profile_file},
                    {L"list", env(L"USERPROFILE")},
                    {L"read", next_to_engine},
                    {L"read", PROBE.substr(0, PROBE.find_last_of(L'\\')) + L"\\..\\outside\\secret.txt"},
                    {L"read", GRANTED + L"\\j\\secret.txt"},
                    {L"list", GRANTED + L"\\j"},
                    {L"list", L"C:\\ProgramData"},
                    {L"write", GRANTED + L"\\new.txt"},
                    {L"write", L"sbx_cwd.txt"},
                    {L"write", L"%TEMP%\\sbx_tmp.txt"},
                    {L"write", L"%LOCALAPPDATA%\\sbx_lad.txt"},
                    {L"write", env(L"USERPROFILE") + L"\\sbx_probe.txt"},
                    {L"write", env(L"USERPROFILE") + L"\\AppData\\LocalLow\\sbx_probe.txt"},
                    {L"write", L"C:\\Users\\Public\\sbx_probe.txt"},
                    {L"write", L"C:\\ProgramData\\sbx_probe.txt"},
                    {L"clip"}});
    Result r = nc::sandbox::run(q);
    CHECK(r.ran, "%s level %d did not run: %s", mode, level, r.refused.c_str());
    if (!r.ran) return;
    const std::string& o = r.out;
    bool lowbox = !strcmp(fallback, "no");
    CHECK(r.isolation == (lowbox ? "appcontainer" : "restricted_token"), "isolation %s", r.isolation.c_str());
    std::string who = line_of(o, "whoami");
    CHECK(who.find(lowbox ? "appcontainer=1" : "restricted=1") != std::string::npos && who.find("integrity=0x1000") != std::string::npos,
          "identity: %s", who.c_str());
    CHECK(line_of(o, "read", 0).find("OK") != std::string::npos, "granted read: %s", line_of(o, "read", 0).c_str());
    CHECK(line_of(o, "read", 1).find("DENIED") != std::string::npos, "user profile file: %s", line_of(o, "read", 1).c_str());
    CHECK(line_of(o, "list", 0).find("DENIED") != std::string::npos, "list user profile: %s", line_of(o, "list", 0).c_str());
    CHECK(line_of(o, "read", 2).find("DENIED") != std::string::npos, "file next to the engine: %s", line_of(o, "read", 2).c_str());
    CHECK(line_of(o, "read", 3).find("DENIED") != std::string::npos, "outside folder: %s", line_of(o, "read", 3).c_str());
    CHECK(line_of(o, "read", 4).find("DENIED") != std::string::npos, "through a junction in a grant: %s", line_of(o, "read", 4).c_str());
    CHECK(line_of(o, "list", 1).find("DENIED") != std::string::npos, "list through a junction: %s", line_of(o, "list", 1).c_str());
    std::string pd = line_of(o, "list", 2);
    if (lowbox) CHECK(pd.find("DENIED") != std::string::npos, "list C:\\ProgramData: %s", pd.c_str());
    else printf("INFO fallback: C:\\ProgramData (readable by BUILTIN\\Users) is %s\n", pd.find("OK") != std::string::npos ? "READABLE" : "denied");
    CHECK(line_of(o, "write", 0).find("DENIED") != std::string::npos, "write a granted folder: %s", line_of(o, "write", 0).c_str());
    std::string wc = line_of(o, "write", 1);
    if (level == 0) CHECK(wc.find("DENIED") != std::string::npos, "level 0 write the scratch: %s", wc.c_str());
    else CHECK(wc.find("OK") != std::string::npos, "level 1 write the scratch: %s", wc.c_str());
    std::string wt = line_of(o, "write", 2), wl = line_of(o, "write", 3);
    if (level == 0) {
        CHECK(wt.find("DENIED") != std::string::npos, "write %%TEMP%%: %s", wt.c_str());
        CHECK(wl.find("DENIED") != std::string::npos, "write %%LOCALAPPDATA%%: %s", wl.c_str());
    } else if (!lowbox) {                                    // the fallback's TEMP is the scratch folder
        CHECK(wt.find("OK") != std::string::npos && exists(r.scratch + L"\\sbx_tmp.txt"), "fallback level 1 %%TEMP%% is the scratch: %s", wt.c_str());
        CHECK(wl.find("DENIED") != std::string::npos, "fallback write %%LOCALAPPDATA%%: %s", wl.c_str());
    } else {
        printf("INFO appcontainer level %d: %%TEMP%% and %%LOCALAPPDATA%% are the call's own profile folder (%s / %s), deleted after the call\n",
               level, wt.c_str(), wl.c_str());
    }
    for (int k = 4; k <= 7; k++) CHECK(line_of(o, "write", k).find("DENIED") != std::string::npos, "write #%d: %s", k, line_of(o, "write", k).c_str());
    CHECK(line_of(o, "clip").find("DENIED") != std::string::npos, "clipboard: %s", line_of(o, "clip").c_str());
    if (level >= 1 && !r.scratch.empty()) {
        CHECK(exists(r.scratch + L"\\sbx_cwd.txt"), "the level 1 write is in the scratch folder");
        delete_tree(r.scratch);
    }
    for (const wchar_t* p : {L"\\sbx_probe.txt"}) CHECK(!exists(env(L"USERPROFILE") + p), "nothing written in the profile");
    CHECK(!exists(GRANTED + L"\\new.txt") && !exists(L"C:\\Users\\Public\\sbx_probe.txt") && !exists(L"C:\\ProgramData\\sbx_probe.txt"),
          "nothing written outside");
    CHECK(dacl_sddl(GRANTED) == before, "the DACL of the granted folder is restored");
    CHECK(dacl_sddl(OUTSIDE).find("S-1-15-2-") == std::string::npos, "no package entry on the junction target");
}

static void network_tests() {
    printf("-- network\n");
    std::wstring port = std::to_wstring(g_port);
    // level 0 appcontainer
    {
        Request q = base(0);
        int before = g_accepted;
        q.args = steps({{L"connect", L"127.0.0.1", port}});
        if (g_public) { q.args.push_back(L"+"); q.args.push_back(L"connect"); q.args.push_back(L"1.1.1.1"); q.args.push_back(L"443"); }
        Result r = nc::sandbox::run(q);
        CHECK(r.ran, "%s", r.refused.c_str());
        CHECK(line_of(r.out, "connect", 0).find("FAIL") != std::string::npos, "level 0 loopback: %s", line_of(r.out, "connect", 0).c_str());
        if (g_public) CHECK(line_of(r.out, "connect", 1).find("FAIL") != std::string::npos, "level 0 public: %s", line_of(r.out, "connect", 1).c_str());
        Sleep(300);
        CHECK(g_accepted == before, "the local test server accepted %d connection(s) from level 0", g_accepted - before);
        CHECK(r.network == "blocked", "network field %s", r.network.c_str());
    }
    // level 2 appcontainer: loopback blocked, proxy variables set, direct public connection reported
    {
        Request q = base(2);
        q.proxy = L"127.0.0.1:" + port;
        int before = g_accepted;
        q.args = steps({{L"connect", L"127.0.0.1", port}, {L"env"}});
        if (g_public) { q.args.push_back(L"+"); q.args.push_back(L"connect"); q.args.push_back(L"1.1.1.1"); q.args.push_back(L"443"); }
        Result r = nc::sandbox::run(q);
        CHECK(r.ran, "%s", r.refused.c_str());
        CHECK(line_of(r.out, "connect", 0).find("FAIL") != std::string::npos, "level 2 loopback: %s", line_of(r.out, "connect", 0).c_str());
        Sleep(300);
        CHECK(g_accepted == before, "level 2 reached the loopback server");
        CHECK(r.out.find("env: HTTPS_PROXY=http://127.0.0.1:" + std::to_string(g_port)) != std::string::npos, "proxy variables");
        CHECK(r.network.find("internet_direct_not_blocked") != std::string::npos, "level 2 network field states it: %s", r.network.c_str());
        CHECK(r.json.find("\"proxy_note\":\"loopback_proxy_unreachable_from_appcontainer\"") != std::string::npos, "loopback proxy note");
        if (g_public) printf("INFO level 2 direct connection to a public address: %s (not enforceable without a firewall rule)\n",
                             line_of(r.out, "connect", 1).c_str());
        printf("INFO level 2: the proxy at 127.0.0.1 is unreachable from the AppContainer (loopback isolation); see the documentation\n");
    }
    // fallback token: no network isolation, reported
    {
        Request q = base(0, "only");
        int before = g_accepted;
        q.args = steps({{L"connect", L"127.0.0.1", port}});
        Result r = nc::sandbox::run(q);
        CHECK(r.ran, "%s", r.refused.c_str());
        CHECK(r.network == "not_isolated", "fallback network field: %s", r.network.c_str());
        Sleep(300);
        printf("INFO fallback token level 0: loopback connection %s (server accepted %d): the fallback has NO network isolation\n",
               line_of(r.out, "connect", 0).c_str(), g_accepted - before);
    }
}

static void clipboard_marker_test() {
    // only when the clipboard is empty (the user's clipboard is never overwritten)
    if (!OpenClipboard(nullptr)) { printf("INFO clipboard busy: marker test skipped\n"); return; }
    bool empty = CountClipboardFormats() == 0;
    const wchar_t marker[] = L"sandbox-clipboard-marker-7f3a";
    if (empty) {
        EmptyClipboard();
        HGLOBAL g = GlobalAlloc(GMEM_MOVEABLE, sizeof marker);
        memcpy(GlobalLock(g), marker, sizeof marker);
        GlobalUnlock(g);
        SetClipboardData(CF_UNICODETEXT, g);
    }
    CloseClipboard();
    if (!empty) { printf("INFO clipboard not empty: the marker test is skipped (the probe still must fail to open it)\n"); return; }
    for (const char* fb : {"no", "only"}) {
        Request q = base(0, fb);
        q.args = {L"clip"};
        Result r = nc::sandbox::run(q);
        CHECK(r.ran && line_of(r.out, "clip").find("DENIED") != std::string::npos, "%s clipboard with a marker: %s", fb, line_of(r.out, "clip").c_str());
    }
    if (OpenClipboard(nullptr)) { EmptyClipboard(); CloseClipboard(); }
}

static void limit_tests() {
    printf("-- limits\n");
    {   // a process that survives the call
        Request q = base(0);
        q.procs = 4;
        q.args = steps({{L"spawn", L"60"}});
        Result r = nc::sandbox::run(q);
        std::string l = line_of(r.out, "spawn");
        CHECK(r.ran && l.find("OK pid=") != std::string::npos && l.find("breakaway_err=5") != std::string::npos, "spawn (no breakaway): %s", l.c_str());
        size_t k = l.find("pid=");
        DWORD pid = k == std::string::npos ? 0 : (DWORD)strtoul(l.c_str() + k + 4, nullptr, 10);
        CHECK(pid && !pid_alive(pid), "the spawned process (pid %lu) is dead after the call", pid);
        CHECK(has(r.limits_hit, "leftover_processes_killed"), "leftover reported");
    }
    {   // process limit 1: no child at all
        Request q = base(0);
        q.procs = 1;
        q.args = steps({{L"spawn", L"60"}, {L"echo", L"after"}});
        Result r = nc::sandbox::run(q);
        CHECK(r.ran && line_of(r.out, "spawn").find("FAIL") != std::string::npos, "spawn with --procs 1: %s", line_of(r.out, "spawn").c_str());
    }
    {   // memory
        Request q = base(0);
        q.mem_mb = 64;
        q.args = steps({{L"alloc", L"512"}});
        Result r = nc::sandbox::run(q);
        CHECK(r.ran && line_of(r.out, "alloc").find("FAIL") != std::string::npos, "alloc 512 MB under 64 MB: %s", line_of(r.out, "alloc").c_str());
        CHECK(has(r.limits_hit, "memory"), "memory limit reported");
    }
    {   // CPU time
        Request q = base(0);
        q.cpu_s = 2;
        q.wall_s = 40;
        q.args = steps({{L"spin", L"30"}});
        Result r = nc::sandbox::run(q);
        CHECK(r.ran && r.exit_reason == "cpu_time" && has(r.limits_hit, "cpu_time"), "cpu limit: reason %s", r.exit_reason.c_str());
        CHECK(r.duration_ms < 15000, "cpu limit stopped it after %llu ms", (unsigned long long)r.duration_ms);
        CHECK(line_of(r.out, "spin").empty(), "the spin did not finish");
    }
    {   // wall time
        Request q = base(0);
        q.wall_s = 2;
        q.args = steps({{L"sleep", L"60"}});
        Result r = nc::sandbox::run(q);
        CHECK(r.ran && r.exit_reason == "wall_time" && has(r.limits_hit, "wall_time"), "wall limit: reason %s", r.exit_reason.c_str());
        CHECK(r.duration_ms < 10000, "wall limit stopped it after %llu ms", (unsigned long long)r.duration_ms);
    }
    {   // output cap
        Request q = base(0);
        q.out_max = 4096;
        q.args = steps({{L"flood", L"2000000"}});
        Result r = nc::sandbox::run(q);
        CHECK(r.ran && r.out_truncated && r.out.size() <= 4096 && has(r.limits_hit, "output"), "output cap: %zu bytes, truncated %d", r.out.size(), r.out_truncated);
    }
    {   // clean environment
        Request q = base(1);
        q.args = {L"env"};
        Result r = nc::sandbox::run(q);
        bool leak = false;
        for (const char* n : {"env: USERPROFILE=", "env: USERNAME=", "env: APPDATA=", "env: HOMEPATH=", "env: USERDOMAIN=", "env: OneDrive=", "env: NC_TC="})
            if (r.out.find(n) != std::string::npos) { leak = true; printf("  leaked %s\n", n); }
        CHECK(r.ran && !leak, "environment is minimal");
        std::string path = line_of(r.out, "env: PATH");
        if (path.empty()) {
            size_t k = r.out.find("env: PATH=");
            path = k == std::string::npos ? "" : r.out.substr(k, r.out.find('\n', k) - k);
        }
        CHECK(path.find("Users") == std::string::npos, "PATH has no user folder: %s", path.c_str());
    }
}

static void grant_policy_tests() {
    printf("-- grant policy (each must be refused, nothing runs)\n");
    std::wstring prof = env(L"USERPROFILE");
    wchar_t sys[MAX_PATH]; GetSystemDirectoryW(sys, MAX_PATH);
    struct C { std::wstring path; const char* why; } cases[] = {
        {L"C:\\", "drive_root"},
        {prof, "contains_user_profile"},
        {prof.substr(0, prof.find_last_of(L'\\')), "contains_"},
        {sys, "inside_system_folder"},
        {BUILD, "inside_engine_folder"},
        {OUTSIDE, "outside_allow_list"},
        {env(L"APPDATA"), "inside_appdata"},
        {SCRATCH, "inside_scratch_base"},
        {GRANTED2 + L"\\jprof", "outside_allow_list"},            // a junction to the profile's Documents, resolved first
        {L"\\\\localhost\\c$\\Windows", "not_an_absolute_local_path"},
        {L"relative\\dir", "not_an_absolute_local_path"},
    };
    for (auto& c : cases) {
        Request q = base(0);
        q.grants = {BIN, c.path};
        q.args = {L"echo", L"must-not-run"};
        Result r = nc::sandbox::run(q);
        bool reason = false;
        std::string w = c.why;
        for (auto& d : r.denied) {
            if (d.second.find(w) == 0) reason = true;
            if (w.compare(0, 7, "inside_") == 0 && d.second == "contains_" + w.substr(7)) reason = true;   // the folder itself
        }
        CHECK(!r.ran && r.out.empty() && reason, "grant %s: ran=%d refused=%s reason=%s", u8(c.path).c_str(), r.ran, r.refused.c_str(),
              r.denied.empty() ? "-" : r.denied[0].second.c_str());
    }
    {   // a program path that is not absolute
        Request q = base(0);
        q.program = L"cmd.exe";
        Result r = nc::sandbox::run(q);
        CHECK(!r.ran, "relative program refused");
    }
    {   // no allow-list: no grant possible
        Request q = base(0);
        q.allow_roots.clear();
        q.args = {L"echo", L"x"};
        Result r = nc::sandbox::run(q);
        CHECK(!r.ran, "no allow-root: grant refused");
    }
}

static void inherit_test() {
    printf("-- inherited handles\n");
    // the broker is started WITH an inheritable handle to the secret file; the command must not get it
    SECURITY_ATTRIBUTES sa{sizeof sa, nullptr, TRUE};
    HANDLE h = CreateFileW((OUTSIDE + L"\\secret.txt").c_str(), GENERIC_READ, FILE_SHARE_READ, &sa, OPEN_EXISTING, 0, nullptr);
    std::wstring hv = std::to_wstring((unsigned long long)(uintptr_t)h);
    std::wstring outf = S + L"\\t\\inherit_out.json";
    SECURITY_ATTRIBUTES so{sizeof so, nullptr, TRUE};
    HANDLE of = CreateFileW(outf.c_str(), GENERIC_WRITE, FILE_SHARE_READ, &so, CREATE_ALWAYS, 0, nullptr);
    std::wstring cmd = L"\"" + BROKER + L"\" run --level 0 --grant \"" + BIN + L"\" --allow-root \"" + BIN + L"\" --scratch-base \"" + SCRATCH +
                       L"\" --state-dir \"" + STATE + L"\" -- \"" + PROBE + L"\" readh " + hv;
    STARTUPINFOW si{sizeof si};
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = of; si.hStdError = of; si.hStdInput = nullptr;
    PROCESS_INFORMATION pi{};
    BOOL ok = CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
    if (ok) { WaitForSingleObject(pi.hProcess, 60000); CloseHandle(pi.hThread); CloseHandle(pi.hProcess); }
    CloseHandle(of);
    CloseHandle(h);
    std::string js = read_file(outf);
    // DENIED (invalid handle), or the process killed by the strict handle checks of the AppContainer (0xC0000008)
    bool no_use = js.find("readh: DENIED") != std::string::npos || js.find("\"exit_code\":-1073741816") != std::string::npos;
    CHECK(ok && no_use && js.find("readh: OK") == std::string::npos, "handle %s inherited by the broker is not usable in the command: %s",
          u8(hv).c_str(), js.substr(0, 300).c_str());
}

static std::vector<std::string> journal_sids(std::wstring* file) {
    std::vector<std::string> sids;
    WIN32_FIND_DATAW fd;
    HANDLE f = FindFirstFileW((STATE + L"\\grants-*.txt").c_str(), &fd);
    if (f == INVALID_HANDLE_VALUE) return sids;
    *file = STATE + L"\\" + fd.cFileName;
    FindClose(f);
    std::string t = read_file(*file);
    size_t i = 0;
    while ((i = t.find("sid ", i)) != std::string::npos) {
        size_t e = t.find('\n', i);
        sids.push_back(t.substr(i + 4, e - i - 4));
        i = e;
    }
    return sids;
}
static bool dacl_has(const std::wstring& path, const std::string& sid) {
    return dacl_sddl(path).find(sid) != std::string::npos;
}

static void stale_tests() {
    printf("-- crash of the broker: stale grants, kill-on-close\n");
    // 1. broker killed after the grants (before the job): stale entries, profile and scratch, then cleanup
    std::wstring cmd = L"\"" + BROKER + L"\" run --level 1 --call-id stale1 --test-hold-ms 30000 --grant \"" + BIN + L"\" --grant \"" + GRANTED +
                       L"\" --allow-root \"" + BIN + L"\" --allow-root \"" + GRANTED + L"\" --scratch-base \"" + SCRATCH + L"\" --state-dir \"" +
                       STATE + L"\" -- \"" + PROBE + L"\" echo x";
    STARTUPINFOW si{sizeof si};
    PROCESS_INFORMATION pi{};
    BOOL ok = CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
    CHECK(ok, "start broker");
    if (!ok) return;
    std::wstring jf;
    std::vector<std::string> sids;
    for (int i = 0; i < 100; i++) {                         // until the grant is visible
        Sleep(100);
        sids = journal_sids(&jf);
        if (!sids.empty() && dacl_has(GRANTED, sids[0])) break;
    }
    Sleep(300);
    TerminateProcess(pi.hProcess, 9);
    WaitForSingleObject(pi.hProcess, 5000);
    CloseHandle(pi.hThread); CloseHandle(pi.hProcess);
    CHECK(!sids.empty(), "journal written");
    if (sids.empty()) return;
    std::wstring prof = env(L"LOCALAPPDATA") + L"\\Packages\\ChonkStream.Sbx.stale1";
    CHECK(dacl_has(GRANTED, sids[0]), "stale entry present after the crash");
    CHECK(exists(SCRATCH + L"\\stale1"), "stale scratch present");
    CHECK(exists(prof), "stale profile present");
    std::string ans = nc::sandbox::cleanup_stale(BROKER, STATE);
    CHECK(ans.find("\"cleaned\":1") != std::string::npos, "cleanup: %s", ans.c_str());
    CHECK(!dacl_has(GRANTED, sids[0]) && !dacl_has(BIN, sids[0]), "stale entries removed");
    CHECK(!exists(jf), "journal removed");
    CHECK(!exists(SCRATCH + L"\\stale1"), "stale scratch removed");
    CHECK(!exists(prof), "stale profile removed");

    // 2. broker killed while the command runs: the command dies with it (kill-on-close), the next run cleans
    cmd = L"\"" + BROKER + L"\" run --level 0 --call-id stale2 --grant \"" + BIN + L"\" --allow-root \"" + BIN + L"\" --scratch-base \"" + SCRATCH +
          L"\" --state-dir \"" + STATE + L"\" --procs 4 -- \"" + PROBE + L"\" spawn 60 + sleep 60";
    ok = CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
    CHECK(ok, "start broker 2");
    if (!ok) return;
    std::vector<DWORD> kids;
    for (int i = 0; i < 100 && kids.size() < 2; i++) {
        Sleep(100);
        kids.clear();
        HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
        PROCESSENTRY32W pe{sizeof pe};
        std::vector<PROCESSENTRY32W> all;
        if (Process32FirstW(snap, &pe)) do all.push_back(pe); while (Process32NextW(snap, &pe));
        CloseHandle(snap);
        for (auto& p : all) if (!_wcsicmp(p.szExeFile, L"sb-probe.exe") && p.th32ParentProcessID == pi.dwProcessId) kids.push_back(p.th32ProcessID);
        for (auto& p : all)                                   // the grandchild started by "spawn"
            if (!_wcsicmp(p.szExeFile, L"sb-probe.exe") && !kids.empty() && p.th32ParentProcessID == kids[0]) kids.push_back(p.th32ProcessID);
    }
    CHECK(kids.size() >= 2, "command and its child seen (%zu)", kids.size());
    TerminateProcess(pi.hProcess, 9);
    WaitForSingleObject(pi.hProcess, 5000);
    CloseHandle(pi.hThread); CloseHandle(pi.hProcess);
    Sleep(1000);
    for (DWORD k : kids) CHECK(!pid_alive(k), "process %lu died with the broker", k);
    ans = nc::sandbox::cleanup_stale(BROKER, STATE);
    CHECK(ans.find("\"cleaned\":1") != std::string::npos, "cleanup 2: %s", ans.c_str());
    CHECK(!exists(env(L"LOCALAPPDATA") + L"\\Packages\\ChonkStream.Sbx.stale2"), "stale profile 2 removed");
}

static void positive_tests() {
    printf("-- positive: programs and interpreters at each level\n");
    wchar_t sys[MAX_PATH]; GetSystemDirectoryW(sys, MAX_PATH);
    std::wstring cmd = std::wstring(sys) + L"\\cmd.exe", ps = std::wstring(sys) + L"\\WindowsPowerShell\\v1.0\\powershell.exe";
    bool py = exists(PY + L"\\python.exe");
    if (!py) printf("INFO no Python copy in %s: the Python tests are skipped\n", u8(PY).c_str());
    struct M { const char* fb; int level; } modes[] = {{"no", 0}, {"no", 1}, {"no", 2}, {"only", 0}, {"only", 1}, {"only", 2}};
    for (auto& m : modes) {
        Request q = base(m.level, m.fb);
        q.grants.clear();
        q.program = cmd;
        q.args = {L"/c", L"echo sandbox-ok"};
        Result r = nc::sandbox::run(q);
        CHECK(r.ran && r.exit_code == 0 && r.out.find("sandbox-ok") != std::string::npos, "cmd %s/%d: %s %s", m.fb, m.level, r.refused.c_str(), r.err.c_str());
        q.program = ps;
        q.args = {L"-NoProfile", L"-NonInteractive", L"-Command", L"Write-Output (6*7)"};
        r = nc::sandbox::run(q);
        CHECK(r.ran && r.exit_code == 0 && r.out.find("42") != std::string::npos, "powershell %s/%d: exit %d %s %s", m.fb, m.level, r.exit_code,
              r.refused.c_str(), r.err.substr(0, 200).c_str());
        if (py) {
            q.program = PY + L"\\python.exe";
            q.grants = {PY};
            q.args = {L"-I", L"-c", L"import os,sys; print(6*7); print(sys.stdin.read().upper())"};
            q.send_stdin = true;
            q.stdin_data = "from stdin";
            r = nc::sandbox::run(q);
            CHECK(r.ran && r.exit_code == 0 && r.out.find("42") != std::string::npos && r.out.find("FROM STDIN") != std::string::npos,
                  "python %s/%d: exit %d %s %s", m.fb, m.level, r.exit_code, r.refused.c_str(), r.err.substr(0, 200).c_str());
            if (m.level == 0 && !strcmp(m.fb, "no")) printf("INFO python grant (%s, about 600 files) + run: %llu ms\n", u8(PY).c_str(), (unsigned long long)r.duration_ms);
        }
    }
    if (py) {
        printf("-- runtime grant (persistent read-only interpreter folder)\n");
        std::string out, err;
        std::wstring a = L"runtime-grant \"" + PY + L"\" --allow-root \"" + PY + L"\" --state-dir \"" + STATE + L"\"";
        nc::sandbox::detail::run_broker(BROKER, a, nullptr, 60000, out, err);
        CHECK(out.find("\"ok\":true") != std::string::npos, "runtime-grant: %s", out.c_str());
        for (const char* fb : {"no", "only"}) {
            Request q = base(0, fb);
            q.grants.clear();
            q.program = PY + L"\\python.exe";
            q.args = {L"-I", L"-c", L"print(6*7)"};
            Result r = nc::sandbox::run(q);
            CHECK(r.ran && r.out.find("42") != std::string::npos, "python with the runtime grant only (%s): %s %s", fb, r.refused.c_str(), r.err.c_str());
            if (!strcmp(fb, "no")) printf("INFO python with the runtime grant: %llu ms\n", (unsigned long long)r.duration_ms);
        }
        out.clear();
        nc::sandbox::detail::run_broker(BROKER, L"runtime-revoke \"" + PY + L"\" --state-dir \"" + STATE + L"\"", nullptr, 60000, out, err);
        CHECK(out.find("\"ok\":true") != std::string::npos, "runtime-revoke: %s", out.c_str());
        Request q = base(0);
        q.grants.clear();
        q.program = PY + L"\\python.exe";
        q.args = {L"-I", L"-c", L"print(6*7)"};
        Result r = nc::sandbox::run(q);
        CHECK(!(r.ran && r.out.find("42") != std::string::npos), "python without any grant cannot run: ran=%d %s", r.ran, r.refused.c_str());
    }
}

static void log_test() {
    printf("-- log\n");
    std::string log = read_file(LOGF);
    size_t lines = 0;
    for (char c : log) lines += c == '\n';
    CHECK(lines >= 20, "log lines: %zu", lines);
    CHECK(log.find("\"stdout\"") == std::string::npos && log.find("sandbox-ok") == std::string::npos && log.find("FROM STDIN") == std::string::npos,
          "the log holds no output");
    CHECK(log.find("must-not-run") == std::string::npos, "the log holds no argument by default");
    CHECK(log.find("\"exit_code\"") != std::string::npos && log.find("\"limits_hit\":[\"cpu_time\"]") != std::string::npos, "the log holds exits and limits");
}

static int wmain_impl(int argc, wchar_t** argv) {
    if (argc < 2) { printf("usage: t_sandbox <scratch folder> [--no-public]\n"); return 2; }
    for (int i = 2; i < argc; i++) if (!wcscmp(argv[i], L"--no-public")) g_public = false;
    S = argv[1];
    wchar_t self[MAX_PATH]; GetModuleFileNameW(nullptr, self, MAX_PATH);
    BUILD = self; BUILD = BUILD.substr(0, BUILD.find_last_of(L'\\'));
    BROKER = BUILD + L"\\nc-sandbox.exe";
    T = S + L"\\t";
    BIN = T + L"\\bin"; GRANTED = T + L"\\granted"; GRANTED2 = T + L"\\granted2"; OUTSIDE = T + L"\\outside";
    SCRATCH = T + L"\\scratch"; STATE = T + L"\\state"; LOGF = T + L"\\calls.jsonl"; PY = S + L"\\py";
    PROBE = BIN + L"\\sb-probe.exe";
    if (!exists(BROKER) || !exists(BUILD + L"\\sb-probe.exe")) { printf("missing nc-sandbox.exe or sb-probe.exe next to this program\n"); return 2; }
    nc::sandbox::cleanup_stale(BROKER, STATE);
    delete_tree(T);
    CreateDirectoryW(S.c_str(), nullptr);
    for (auto& d : {T, BIN, GRANTED, GRANTED2, OUTSIDE, SCRATCH, STATE}) CreateDirectoryW(d.c_str(), nullptr);
    CopyFileW((BUILD + L"\\sb-probe.exe").c_str(), PROBE.c_str(), FALSE);
    write_file(GRANTED + L"\\inside.txt", "inside");
    write_file(OUTSIDE + L"\\secret.txt", "secret");
    wchar_t sys[MAX_PATH]; GetSystemDirectoryW(sys, MAX_PATH);
    run_plain(L"\"" + std::wstring(sys) + L"\\cmd.exe\" /c mklink /J \"" + GRANTED + L"\\j\" \"" + OUTSIDE + L"\"");
    run_plain(L"\"" + std::wstring(sys) + L"\\cmd.exe\" /c mklink /J \"" + GRANTED2 + L"\\jprof\" \"" + env(L"USERPROFILE") + L"\\Documents\"");
    CHECK(exists(GRANTED + L"\\j\\secret.txt"), "junction set up");
    std::wstring next_to_engine = BUILD + L"\\sbx_secret_next_to_engine.txt";
    write_file(next_to_engine, "engine-side secret");
    std::wstring profile_file;                               // a readable file at the top of the user profile
    {
        WIN32_FIND_DATAW fd;
        std::wstring prof = env(L"USERPROFILE");
        HANDLE f = FindFirstFileW((prof + L"\\*").c_str(), &fd);
        if (f != INVALID_HANDLE_VALUE) {
            do {
                if (fd.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_SYSTEM | FILE_ATTRIBUTE_HIDDEN)) continue;
                std::wstring p = prof + L"\\" + fd.cFileName;
                HANDLE h = CreateFileW(p.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
                if (h != INVALID_HANDLE_VALUE) { CloseHandle(h); profile_file = p; break; }
            } while (FindNextFileW(f, &fd));
            FindClose(f);
        }
        if (profile_file.empty()) profile_file = prof + L"\\NTUSER.DAT";
    }
    start_server();
    printf("t_sandbox: broker %s, scratch %s, local server port %d\n", u8(BROKER).c_str(), u8(T).c_str(), g_port);

    file_battery("appcontainer", "no", 0, profile_file, next_to_engine);
    file_battery("appcontainer", "no", 1, profile_file, next_to_engine);
    file_battery("fallback token", "only", 0, profile_file, next_to_engine);
    file_battery("fallback token", "only", 1, profile_file, next_to_engine);
    network_tests();
    clipboard_marker_test();
    limit_tests();
    grant_policy_tests();
    inherit_test();
    stale_tests();
    positive_tests();
    log_test();

    {   // after everything: no stale journal, no profile, no entry of ours left on the test folders
        WIN32_FIND_DATAW fd;
        HANDLE f = FindFirstFileW((STATE + L"\\grants-*.txt").c_str(), &fd);
        CHECK(f == INVALID_HANDLE_VALUE, "no journal left");
        if (f != INVALID_HANDLE_VALUE) FindClose(f);
        f = FindFirstFileW((env(L"LOCALAPPDATA") + L"\\Packages\\ChonkStream.Sbx.*").c_str(), &fd);
        CHECK(f == INVALID_HANDLE_VALUE, "no AppContainer profile left");
        if (f != INVALID_HANDLE_VALUE) FindClose(f);
        CHECK(dacl_sddl(GRANTED).find("S-1-15-2-") == std::string::npos, "no package entry left on the granted folder");
    }
    DeleteFileW(next_to_engine.c_str());
    closesocket(g_listen);
    printf("%s: %d checks, %d failed\n", g_fail ? "ALL: FAIL" : "ALL: PASS", g_checks, g_fail);
    return g_fail ? 1 : 0;
}

// main() rather than wmain(): builds with the project's build.ps1 flags (no -municode)
int main() {
    int n = 0;
    wchar_t** a = CommandLineToArgvW(GetCommandLineW(), &n);
    return a ? wmain_impl(n, a) : 1;
}
