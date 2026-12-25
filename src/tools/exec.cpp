// exec.cpp - see exec.h.
#include "exec.h"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <algorithm>
#include <cctype>
#include <mutex>
#include <vector>

#include "python_small.h"
#include "sandbox_client.h"

namespace nc::tools {

namespace {

std::wstring lower_w(std::wstring s) { for (auto& c : s) c = (wchar_t)towlower(c); return s; }
std::wstring parent_of(const std::wstring& p) {
    size_t k = p.find_last_of(L"\\/");
    return k == std::wstring::npos ? std::wstring() : p.substr(0, k);
}
std::wstring exe_dir() {
    wchar_t b[4096];
    DWORD n = GetModuleFileNameW(nullptr, b, 4096);
    return parent_of(std::wstring(b, n));
}
bool inside(const std::wstring& child, const std::wstring& parent) {
    std::wstring c = lower_w(child), p = lower_w(parent);
    while (!p.empty() && (p.back() == L'\\' || p.back() == L'/')) p.pop_back();
    for (auto& ch : c) if (ch == L'/') ch = L'\\';
    for (auto& ch : p) if (ch == L'/') ch = L'\\';
    return !p.empty() && c.size() >= p.size() && c.compare(0, p.size(), p) == 0 && (c.size() == p.size() || c[p.size()] == L'\\');
}

} // namespace

std::vector<std::wstring> sandbox_deny_roots() {
    std::vector<std::wstring> v;
    std::wstring e = exe_dir();
    if (!e.empty()) {
        v.push_back(e);
        size_t k = e.find_last_of(L"\\/");
        std::wstring leaf = k == std::wstring::npos ? L"" : lower_w(e.substr(k + 1));
        if (leaf == L"build" || leaf == L"dist") v.push_back(e.substr(0, k));
    }
    std::wstring d = widen(data_dir());
    if (!d.empty()) v.push_back(d);
    return v;
}

void sandbox_cleanup_once() {
    static std::once_flag f;
    std::call_once(f, [] { nc::sandbox::cleanup_stale(L"", L""); });
}

bool personal_folder(const std::wstring& dir0) {
    std::wstring d = lower_w(dir0);
    for (auto& c : d) if (c == L'/') c = L'\\';
    while (!d.empty() && d.back() == L'\\') d.pop_back();
    auto same = [&](std::wstring p) {
        p = lower_w(p);
        while (!p.empty() && p.back() == L'\\') p.pop_back();
        return !p.empty() && p == d;
    };
    wchar_t up[MAX_PATH] = {};
    DWORD n = GetEnvironmentVariableW(L"USERPROFILE", up, MAX_PATH);
    if (n && n < MAX_PATH)
        for (const wchar_t* s : {L"", L"\\Desktop", L"\\Documents", L"\\Downloads", L"\\Pictures", L"\\Music", L"\\Videos", L"\\OneDrive"})
            if (same(std::wstring(up) + s)) return true;
    // the places these folders were moved to
    typedef HRESULT(WINAPI * Known)(const GUID*, DWORD, HANDLE, PWSTR*);
    static HMODULE sh = LoadLibraryExW(L"shell32.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    static Known kf = sh ? (Known)(void*)GetProcAddress(sh, "SHGetKnownFolderPath") : nullptr;
    static const GUID ids[] = {{0xB4BFCC3A, 0xDB2C, 0x424C, {0xB0, 0x29, 0x7F, 0xE9, 0x9A, 0x87, 0xC6, 0x41}},    // Desktop
                               {0xFDD39AD0, 0x238F, 0x46AF, {0xAD, 0xB4, 0x6C, 0x85, 0x48, 0x03, 0x69, 0xC7}},    // Documents
                               {0x374DE290, 0x123F, 0x4565, {0x91, 0x64, 0x39, 0xC4, 0x92, 0x5E, 0x46, 0x7B}},    // Downloads
                               {0x33E28130, 0x4E1E, 0x4676, {0x83, 0x5A, 0x98, 0x39, 0x5C, 0x3B, 0xC3, 0xBB}}};   // Pictures
    if (kf)
        for (auto& id : ids) {
            PWSTR w = nullptr;
            bool hit = SUCCEEDED(kf(&id, 0, nullptr, &w)) && w && same(w);
            if (w) {
                static HMODULE ole = LoadLibraryExW(L"ole32.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
                static auto fr = ole ? (void(WINAPI*)(void*))(void*)GetProcAddress(ole, "CoTaskMemFree") : nullptr;
                if (fr) fr(w);
            }
            if (hit) return true;
        }
    return false;
}

bool readable_by_app_packages(const std::wstring& dir) {
    wchar_t w[MAX_PATH] = {};
    GetSystemWindowsDirectoryW(w, MAX_PATH);
    if (inside(dir, w)) return true;
    for (const wchar_t* v : {L"ProgramFiles", L"ProgramFiles(x86)", L"ProgramW6432"}) {
        wchar_t b[MAX_PATH] = {};
        DWORD n = GetEnvironmentVariableW(v, b, MAX_PATH);
        if (n && n < MAX_PATH && inside(dir, b)) return true;
    }
    return false;
}

std::string powershell_path() {
    wchar_t sys[MAX_PATH];
    UINT n = GetSystemDirectoryW(sys, MAX_PATH);
    if (n == 0 || n >= MAX_PATH) return "";
    std::wstring p = std::wstring(sys, n) + L"\\WindowsPowerShell\\v1.0\\powershell.exe";
    return GetFileAttributesW(p.c_str()) == INVALID_FILE_ATTRIBUTES ? "" : narrow(p);
}

std::string find_python() {
    DWORD need = GetEnvironmentVariableW(L"PATH", nullptr, 0);
    if (!need) return "";
    std::wstring path(need, L'\0');
    path.resize(GetEnvironmentVariableW(L"PATH", path.data(), need));
    size_t a = 0;
    while (a <= path.size()) {
        size_t b = path.find(L';', a);
        if (b == std::wstring::npos) b = path.size();
        std::wstring d = path.substr(a, b - a);
        a = b + 1;
        if (d.empty()) continue;
        if (d.size() >= 2 && d.front() == L'"' && d.back() == L'"') d = d.substr(1, d.size() - 2);
        std::wstring low = d;
        for (auto& c : low) c = (wchar_t)towlower(c);
        if (low.find(L"\\windowsapps") != std::wstring::npos) continue;     // the Store alias stub
        if (d.back() != L'\\') d += L'\\';
        std::wstring exe = d + L"python.exe";
        DWORD at = GetFileAttributesW(exe.c_str());
        if (at == INVALID_FILE_ATTRIBUTES || (at & FILE_ATTRIBUTE_DIRECTORY)) continue;
        // the Python install manager puts a launcher on PATH, with the real program named in a text file next to it;
        // inside the sandbox the launcher could not open that other folder
        HANDLE t = CreateFileW((exe + L".__target__").c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
        if (t != INVALID_HANDLE_VALUE) {
            char b2[2048];
            DWORD n2 = 0;
            BOOL rd = ReadFile(t, b2, sizeof b2, &n2, nullptr);
            CloseHandle(t);
            std::string to(b2, rd ? n2 : 0);
            if (to.rfind("\xEF\xBB\xBF", 0) == 0) to.erase(0, 3);
            while (!to.empty() && isspace((unsigned char)to.back())) to.pop_back();
            std::wstring wt = widen(to);
            DWORD at2 = wt.size() > 3 && wt[1] == L':' ? GetFileAttributesW(wt.c_str()) : INVALID_FILE_ATTRIBUTES;
            if (at2 != INVALID_FILE_ATTRIBUTES && !(at2 & FILE_ATTRIBUTE_DIRECTORY)) return to;
            continue;
        }
        return narrow(exe);
    }
    return "";
}

std::string exec_sandbox_text(const Settings& s) {
    std::string t = s.exec_scratch_write
        ? "Sandbox level 1: no network; writes only in a temporary scratch folder deleted after the run"
        : "Sandbox level 0: no network; nothing writable";
    t += s.exec_read_folders ? "; reads the tool folders (read-only), Windows and the program's own folder"
                             : "; reads only Windows, Program Files and the program's own folder (not your files)";
    return t + ".";
}

namespace {

std::string clean_call_id(const std::string& call_id) {
    std::string id;
    for (char c : call_id) if (isalnum((unsigned char)c) || c == '_' || c == '-') id += c;
    if (id.size() > 40) id = id.substr(id.size() - 40);
    // the broker refuses a scratch folder that already exists: a unique suffix per run
    std::string r = random_id("");
    id = (id.empty() ? std::string("run") : id.substr(0, 31)) + "-" + r.substr(0, 8);
    return id;
}

ToolOut run_sandboxed(const Settings& s, const std::wstring& program, std::vector<std::wstring> args, const std::string& stdin_data, const std::wstring& stdin_file,
                      const std::vector<std::wstring>& extra_grants, const std::string& call_id, const std::function<bool()>& stop, const ProgramInput* in = nullptr) {
    sandbox_cleanup_once();
    nc::sandbox::Request q;
    q.level = s.exec_scratch_write ? 1 : 0;
    q.program = program;
    q.args = std::move(args);
    for (auto& g : extra_grants) { q.grants.push_back(g); q.allow_roots.push_back(g); q.path_add.push_back(g); }
    if (s.exec_read_folders)
        for (auto& f : s.folders) { std::wstring w = widen(f.path); for (auto& c : w) if (c == L'/') c = L'\\'; q.grants.push_back(w); q.allow_roots.push_back(w); }
    q.deny_roots = sandbox_deny_roots();
    std::string runs = data_dir() + "\\tools\\run";
    make_dirs(runs);
    q.scratch_base = widen(runs);
    q.log_file = widen(data_dir() + "\\tools\\sandbox.jsonl");
    q.call_id = in ? program_run_id(call_id) : widen(clean_call_id(call_id));
    struct Folder { std::wstring d; ~Folder() { if (!d.empty()) delete_run_folder(d); } } folder;      // of a run with files: gone on every way out
    if (in) {
        const std::wstring d = q.scratch_base + L"\\" + q.call_id;
        std::string e;
        if (!CreateDirectoryW(d.c_str(), nullptr)) return ToolOut::error("The folder of the run could not be made (is the drive full?).");
        folder.d = d;
        if (!program_input_write(*in, d, e)) return ToolOut::error("The program did not run: " + e + ".");
        q.scratch_ready = true;
    }
    q.mem_mb = (unsigned)s.memory_mb;
    q.cpu_s = q.wall_s = (unsigned)s.timeout_s;
    q.procs = 16;
    q.out_max = 1u << 20;
    q.fallback = "no";                    // AppContainer or nothing: never the unisolated fallback token
    q.send_stdin = true;
    q.stdin_data = stdin_data;
    q.stdin_file = stdin_file;
    q.stop = stop;
    nc::sandbox::Result r = nc::sandbox::run(q);
    if (r.stopped) {
        nc::sandbox::cleanup_stale(L"", L"");      // the broker was ended: its programs ended with it, the access is removed here
        ToolOut o = ToolOut::error("stopped");
        o.stopped = true;
        return o;
    }
    if (!r.ran) {
        std::string m = "The sandbox refused to run the program (" + r.refused + ")";
        for (auto& [p, why] : r.denied) m += "\n  " + p + ": " + why;
        if (r.refused == "cannot_start_broker_2" || r.refused.rfind("cannot_start_broker", 0) == 0)
            m += "\nnc-sandbox.exe was not found next to the engine: nothing runs without it.";
        return ToolOut::error(m + ".");
    }
    std::string out = tj::utf8_sanitize(r.out);
    if (!r.err.empty()) {
        if (!out.empty() && out.back() != '\n') out += '\n';
        out += tj::utf8_sanitize(r.err);
    }
    if (in) out = program_output_cut(out, in->max_chars);
    if (r.out_truncated || r.err_truncated) out += "\n[output cut at 1 MB]";
    if (!out.empty() && out.back() != '\n') out += '\n';
    bool timed = std::find(r.limits_hit.begin(), r.limits_hit.end(), "wall_time") != r.limits_hit.end() ||
                 std::find(r.limits_hit.begin(), r.limits_hit.end(), "cpu_time") != r.limits_hit.end();
    if (timed) out += "[stopped: time limit of " + std::to_string(s.timeout_s) + " s]\n";
    else if (std::find(r.limits_hit.begin(), r.limits_hit.end(), "memory") != r.limits_hit.end()) out += "[the job reached its memory limit]\n";
    out += "[exit code " + std::to_string((long)r.exit_code) + "]";
    ToolOut t = ToolOut::ok(out);
    t.is_error = timed || r.exit_code != 0;
    return t;
}

} // namespace

ToolOut run_powershell(const Settings& s, const tj::Value& args, const std::string& call_id, const std::function<bool()>& stop) {
    if (!s.exec_powershell) return ToolOut::error("run_powershell is turned off in the tool settings");
    const tj::Value* sc = args.get("script");
    if (!sc || !sc->is_str() || sc->s.empty()) return ToolOut::error("\"script\" must be a non-empty string");
    std::string ps = powershell_path();
    if (ps.empty()) return ToolOut::error("powershell.exe was not found");
    // the broker puts the script in the run's scratch folder (with a byte order mark: PowerShell 5 reads it as UTF-8).
    // Not -Command: where nothing is writable, PowerShell gives a command line only its constrained language.
    std::string script = "\xEF\xBB\xBF$ProgressPreference='SilentlyContinue';[Console]::OutputEncoding=[Text.Encoding]::UTF8;"
                         "$OutputEncoding=[Text.Encoding]::UTF8;"
                         // PowerShell cannot enter a folder whose parents it may not read; a drive rooted there works
                         "[void](New-PSDrive -Name scratch -PSProvider FileSystem -Root $PSScriptRoot -Scope Global);Set-Location scratch:;"
                         "& {" + sc->s + "\n}\nexit $LASTEXITCODE\n";
    return run_sandboxed(s, widen(ps), {L"-NoLogo", L"-NoProfile", L"-NonInteractive", L"-ExecutionPolicy", L"Bypass", L"-File", L"script.ps1"},
                         script, L"script.ps1", {}, call_id, stop);
}

static ToolOut run_python_(const Settings& s, const tj::Value& args, const std::string& call_id, const std::function<bool()>& stop, const ProgramInput* in) {
    if (!s.exec_python) return ToolOut::error("run_python is turned off in the tool settings");
    const tj::Value* sc = args.get("code");
    if (!sc || !sc->is_str() || sc->s.empty()) return ToolOut::error("\"code\" must be a non-empty string");
    std::string py = find_python();
    if (py.empty()) return ToolOut::error("python.exe was not found on PATH");
    std::wstring wpy = widen(py), dir = parent_of(wpy);
    std::vector<std::wstring> grants;
    if (!readable_by_app_packages(dir)) {   // the interpreter and its standard library
        if (personal_folder(dir)) return ToolOut::error("python.exe is directly in a personal folder: the sandbox does not open that folder. Install Python in a folder of its own.");
        if (in) {
            std::string why;
            const std::string small = small_python(py, small_python_base(), why);
            if (!small.empty()) { wpy = widen(small); dir = parent_of(wpy); }
            else fprintf(stderr, "tools: no small copy of Python, programs start slower: %s\n", why.c_str());
        }
        grants.push_back(dir);
    }
    return run_sandboxed(s, wpy, {L"-I", L"-X", L"utf8", L"-"}, sc->s + "\n", L"", grants, call_id, stop, in);
}
ToolOut run_python(const Settings& s, const tj::Value& args, const std::string& call_id, const std::function<bool()>& stop, const ProgramInput* in) {
    ToolOut t = run_python_(s, args, call_id, stop, in);
    if (in && !t.stopped) t.after = program_runs_left(in->left);
    return t;
}

} // namespace nc::tools
