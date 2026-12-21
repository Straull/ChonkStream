// exec.cpp - see exec.h.
#include "exec.h"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cctype>
#include <thread>
#include <vector>

namespace nc::tools {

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
        if (at != INVALID_FILE_ATTRIBUTES && !(at & FILE_ATTRIBUTE_DIRECTORY)) return narrow(exe);
    }
    return "";
}

bool run_limited(const std::wstring& cmdline, const std::wstring& dir, int timeout_s, int memory_mb, RunResult& r, std::string& err) {
    r = RunResult();
    auto t0 = std::chrono::steady_clock::now();
    HANDLE job = CreateJobObjectW(nullptr, nullptr);
    if (!job) { err = "CreateJobObject failed"; return false; }
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION li{};
    li.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_JOB_MEMORY |
                                          JOB_OBJECT_LIMIT_ACTIVE_PROCESS | JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION;
    li.BasicLimitInformation.ActiveProcessLimit = 32;
    li.JobMemoryLimit = (SIZE_T)memory_mb << 20;
    JOBOBJECT_BASIC_UI_RESTRICTIONS ui{};
    ui.UIRestrictionsClass = JOB_OBJECT_UILIMIT_DESKTOP | JOB_OBJECT_UILIMIT_DISPLAYSETTINGS | JOB_OBJECT_UILIMIT_EXITWINDOWS |
                             JOB_OBJECT_UILIMIT_GLOBALATOMS | JOB_OBJECT_UILIMIT_HANDLES | JOB_OBJECT_UILIMIT_READCLIPBOARD |
                             JOB_OBJECT_UILIMIT_SYSTEMPARAMETERS | JOB_OBJECT_UILIMIT_WRITECLIPBOARD;
    if (!SetInformationJobObject(job, JobObjectExtendedLimitInformation, &li, sizeof li) ||
        !SetInformationJobObject(job, JobObjectBasicUIRestrictions, &ui, sizeof ui)) {
        CloseHandle(job); err = "cannot set the job limits"; return false;
    }
    SECURITY_ATTRIBUTES sa{sizeof sa, nullptr, TRUE};
    HANDLE rd = nullptr, wr = nullptr;
    if (!CreatePipe(&rd, &wr, &sa, 1 << 16)) { CloseHandle(job); err = "CreatePipe failed"; return false; }
    SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);
    HANDLE nul = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, nullptr);
    // only these two handles are inherited (never the server's sockets)
    HANDLE inherit[2] = {wr, nul};
    SIZE_T asz = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &asz);
    std::vector<char> abuf(asz);
    auto* attrs = (LPPROC_THREAD_ATTRIBUTE_LIST)abuf.data();
    bool attr_ok = InitializeProcThreadAttributeList(attrs, 1, 0, &asz) &&
                   UpdateProcThreadAttribute(attrs, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherit, sizeof inherit, nullptr, nullptr);
    if (!attr_ok || nul == INVALID_HANDLE_VALUE) {
        CloseHandle(rd); CloseHandle(wr); if (nul != INVALID_HANDLE_VALUE) CloseHandle(nul); CloseHandle(job);
        err = "cannot prepare the process attributes"; return false;
    }
    STARTUPINFOEXW si{};
    si.StartupInfo.cb = sizeof si;
    si.StartupInfo.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
    si.StartupInfo.wShowWindow = SW_HIDE;
    si.StartupInfo.hStdInput = nul;
    si.StartupInfo.hStdOutput = wr;
    si.StartupInfo.hStdError = wr;
    si.lpAttributeList = attrs;
    PROCESS_INFORMATION pi{};
    std::wstring cl = cmdline;
    BOOL started = CreateProcessW(nullptr, cl.data(), nullptr, nullptr, TRUE,
                                  CREATE_SUSPENDED | CREATE_NO_WINDOW | EXTENDED_STARTUPINFO_PRESENT | CREATE_UNICODE_ENVIRONMENT,
                                  nullptr, dir.c_str(), &si.StartupInfo, &pi);
    DWORD cerr = GetLastError();
    DeleteProcThreadAttributeList(attrs);
    CloseHandle(wr);
    CloseHandle(nul);
    if (!started) { CloseHandle(rd); CloseHandle(job); err = "cannot start the program (error " + std::to_string(cerr) + ")"; return false; }
    if (!AssignProcessToJobObject(job, pi.hProcess)) {
        TerminateProcess(pi.hProcess, 1);
        CloseHandle(pi.hThread); CloseHandle(pi.hProcess); CloseHandle(rd); CloseHandle(job);
        err = "cannot put the program in its job object"; return false;
    }
    std::string out;
    bool truncated = false;
    std::thread reader([&] {
        char buf[8192];
        DWORD n = 0;
        while (ReadFile(rd, buf, sizeof buf, &n, nullptr) && n > 0) {
            if (out.size() < (1u << 20)) out.append(buf, std::min<size_t>(n, (1u << 20) - out.size()));
            else truncated = true;
        }
    });
    ResumeThread(pi.hThread);
    CloseHandle(pi.hThread);
    DWORD w = WaitForSingleObject(pi.hProcess, (DWORD)timeout_s * 1000);
    if (w != WAIT_OBJECT_0) r.timed_out = true;
    TerminateJobObject(job, 1);          // the program and anything it started; also ends the pipe for the reader
    WaitForSingleObject(pi.hProcess, 5000);
    DWORD code = 0;
    GetExitCodeProcess(pi.hProcess, &code);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION q{};
    if (QueryInformationJobObject(job, JobObjectExtendedLimitInformation, &q, sizeof q, nullptr))
        r.memory_hit = q.PeakJobMemoryUsed + (4u << 20) >= li.JobMemoryLimit;
    reader.join();
    CloseHandle(rd);
    CloseHandle(pi.hProcess);
    CloseHandle(job);
    r.output = std::move(out);
    r.truncated = truncated;
    r.exit_code = code;
    r.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

namespace {
std::string run_dir(const std::string& call_id) {
    std::string id;
    for (char c : call_id) if (isalnum((unsigned char)c) || c == '_') id += c;
    if (id.empty() || id.size() > 64) id = random_id("call_");
    std::string d = data_dir() + "\\tools\\run\\" + id;
    make_dirs(d);
    return d;
}
ToolOut finish(const RunResult& rr, int timeout_s) {
    std::string out = tj::utf8_sanitize(rr.output);
    if (rr.truncated) out += "\n[output cut at 1 MB]";
    if (!out.empty() && out.back() != '\n') out += '\n';
    if (rr.timed_out) out += "[stopped: time limit of " + std::to_string(timeout_s) + " s]\n";
    else if (rr.memory_hit) out += "[the job reached its memory limit]\n";
    out += "[exit code " + std::to_string((long)rr.exit_code) + "]";
    ToolOut t = ToolOut::ok(out);
    t.is_error = rr.timed_out || rr.exit_code != 0;
    return t;
}
} // namespace

ToolOut run_powershell(const Settings& s, const tj::Value& args, const std::string& call_id) {
    if (!s.exec_powershell) return ToolOut::error("run_powershell is turned off in the tool settings");
    const tj::Value* sc = args.get("script");
    if (!sc || !sc->is_str() || sc->s.empty()) return ToolOut::error("\"script\" must be a non-empty string");
    std::string ps = powershell_path();
    if (ps.empty()) return ToolOut::error("powershell.exe was not found");
    std::string dir = run_dir(call_id);
    std::string file = dir + "\\script.ps1";
    std::string body = "\xEF\xBB\xBF[Console]::OutputEncoding = [Text.Encoding]::UTF8\r\n$OutputEncoding = [Text.Encoding]::UTF8\r\n"
                       "$ProgressPreference = 'SilentlyContinue'\r\n" + sc->s + "\r\n";
    if (!atomic_write_file(file, body)) return ToolOut::error("cannot write the script file");
    std::wstring cl = L"\"" + widen(ps) + L"\" -NoLogo -NoProfile -NonInteractive -ExecutionPolicy Bypass -File \"" + widen(file) + L"\"";
    RunResult rr;
    std::string err;
    if (!run_limited(cl, widen(dir), s.timeout_s, s.memory_mb, rr, err)) return ToolOut::error(err);
    return finish(rr, s.timeout_s);
}

ToolOut run_python(const Settings& s, const tj::Value& args, const std::string& call_id) {
    if (!s.exec_python) return ToolOut::error("run_python is turned off in the tool settings");
    const tj::Value* sc = args.get("code");
    if (!sc || !sc->is_str() || sc->s.empty()) return ToolOut::error("\"code\" must be a non-empty string");
    std::string py = find_python();
    if (py.empty()) return ToolOut::error("python.exe was not found on PATH");
    std::string dir = run_dir(call_id);
    std::string file = dir + "\\script.py";
    if (!atomic_write_file(file, sc->s + "\n")) return ToolOut::error("cannot write the script file");
    std::wstring cl = L"\"" + widen(py) + L"\" -I -X utf8 \"" + widen(file) + L"\"";
    RunResult rr;
    std::string err;
    if (!run_limited(cl, widen(dir), s.timeout_s, s.memory_mb, rr, err)) return ToolOut::error(err);
    return finish(rr, s.timeout_s);
}

} // namespace nc::tools
