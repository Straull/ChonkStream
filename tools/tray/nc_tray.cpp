// nc_tray.cpp - ChonkStream notification-area companion (Windows, Win32 API only).
//
// Shows the state of the local server started by start.ps1 (stopped, loading, idle, generating) by polling
// GET /health on 127.0.0.1, and offers a menu: open the chat page, start / stop / restart the server, open the log
// folder, quit. The icon is a filled disc whenever the model holds GPU memory (loading, idle, generating) and a hollow
// grey ring only when no engine is running, so a forgotten server is always visible; the tooltip says it in words.
//
//   nc_tray.exe                              run (one instance per user session)
//   nc_tray.exe --port 8090                  the port of the chat page (default: "Port" of start.settings.json, else 8080)
//   nc_tray.exe --hotkey Ctrl+Alt+C          global hotkey that opens the chat page (off by default)
//   nc_tray.exe --notify-after 20            balloon when a generation longer than 20 s finishes (0: never; default 20)
//   nc_tray.exe --command stop               send open | start | stop | restart | logs | quit to the running tray
// Advanced / tests: --root DIR (the folder of start.ps1), --poll-ms N, --engine-name nc.exe, --start-cmd "CMD",
//                   --stop-cmd "CMD" (replace the built-in start / stop), --trace FILE (log of states and actions),
//                   --no-shell (log the pages / folders it would open instead of opening them).
//
// It never starts with Windows by itself (see install_shortcuts.ps1), sends nothing anywhere and only talks to
// 127.0.0.1.
//
// Start: start.ps1 -NoBrowser -Port N in a new, minimised console window (the window stays in the taskbar: closing
// it also stops the server). Stop: the same as pressing Q in that window (the tray writes the key into its console),
// so start.ps1 stops the engine cleanly and the usage statistics are saved; an engine that was not started by a
// PowerShell window receives Ctrl+C in its console instead. The engine is never killed.
#ifndef UNICODE
#define UNICODE
#endif
#ifndef _UNICODE
#define _UNICODE
#endif
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <shellapi.h>
#include <tlhelp32.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cwchar>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

// ------------------------------------------------------------------------------------------------ options
struct Options {
    std::wstring root;               // folder of start.ps1
    int port = 0;
    int poll_ms = 2000;
    int notify_after_s = 20;
    std::wstring hotkey;             // "" = off
    std::wstring engine_name = L"nc.exe";
    std::wstring start_cmd, stop_cmd;
    std::wstring trace;
    bool no_shell = false;
    std::wstring command;            // --command: forward to the running instance
};
Options g_opt;

const wchar_t kClass[] = L"ChonkStreamTrayWindow";
const UINT WM_TRAY = WM_APP + 1;
const UINT WM_STATE = WM_APP + 2;
const UINT WM_BALLOON = WM_APP + 3;
enum Cmd : UINT { ID_STATUS = 100, ID_OPEN, ID_START, ID_STOP, ID_RESTART, ID_LOGS, ID_QUIT };

std::string utf8(const std::wstring& w) {
    if (w.empty()) return {};
    int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), nullptr, 0, nullptr, nullptr);
    std::string s((size_t)n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), s.data(), n, nullptr, nullptr);
    return s;
}
std::wstring wide(const std::string& s) {
    if (s.empty()) return {};
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
    std::wstring w((size_t)n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), w.data(), n);
    return w;
}

std::mutex g_trace_m;
void trace(const std::wstring& line) {
    if (g_opt.trace.empty()) return;
    std::lock_guard<std::mutex> g(g_trace_m);
    FILE* f = _wfopen(g_opt.trace.c_str(), L"ab");
    if (!f) return;
    SYSTEMTIME t;
    GetLocalTime(&t);
    fprintf(f, "%02d:%02d:%02d.%03d %s\n", t.wHour, t.wMinute, t.wSecond, t.wMilliseconds, utf8(line).c_str());
    fclose(f);
}

bool file_exists(const std::wstring& p) {
    DWORD a = GetFileAttributesW(p.c_str());
    return a != INVALID_FILE_ATTRIBUTES && !(a & FILE_ATTRIBUTE_DIRECTORY);
}
std::wstring parent_dir(const std::wstring& p) {
    size_t k = p.find_last_of(L"\\/");
    return k == std::wstring::npos ? std::wstring() : p.substr(0, k);
}
std::wstring exe_path() {
    std::wstring b(32768, L'\0');
    DWORD n = GetModuleFileNameW(nullptr, b.data(), (DWORD)b.size());
    b.resize(n);
    return b;
}

// the folder of start.ps1: next to the exe, or one level up (build\nc_tray.exe, dist\nc_tray.exe)
std::wstring find_root() {
    std::wstring d = parent_dir(exe_path());
    for (int i = 0; i < 3 && !d.empty(); i++, d = parent_dir(d))
        if (file_exists(d + L"\\start.ps1")) return d;
    return parent_dir(exe_path());
}

// "Port" of start.settings.json (written by start.ps1 at every start); 0 if absent
int saved_port(const std::wstring& root) {
    FILE* f = _wfopen((root + L"\\start.settings.json").c_str(), L"rb");
    if (!f) return 0;
    std::string s;
    char buf[4096];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0 && s.size() < (1u << 20)) s.append(buf, n);
    fclose(f);
    size_t k = s.find("\"Port\"");
    if (k == std::string::npos) return 0;
    k = s.find(':', k);
    if (k == std::string::npos) return 0;
    k++;
    while (k < s.size() && (s[k] == ' ' || s[k] == '\t' || s[k] == '\r' || s[k] == '\n')) k++;
    int v = 0;
    while (k < s.size() && s[k] >= '0' && s[k] <= '9' && v < 100000) v = v * 10 + (s[k++] - '0');
    return v >= 1 && v <= 65535 ? v : 0;
}

// ------------------------------------------------------------------------------------------------ /health
struct HttpResult {
    int code = 0;            // 0: nothing answered
    std::string body;
};
HttpResult http_get(int port, const char* path, int timeout_ms) {
    HttpResult r;
    SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET) return r;
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons((u_short)port);
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    u_long nb = 1;
    ioctlsocket(s, FIONBIO, &nb);
    bool ok = false;
    if (connect(s, (sockaddr*)&a, sizeof a) == 0) ok = true;
    else if (WSAGetLastError() == WSAEWOULDBLOCK) {
        fd_set w, e;
        FD_ZERO(&w); FD_ZERO(&e);
        FD_SET(s, &w); FD_SET(s, &e);
        timeval tv{timeout_ms / 1000, (timeout_ms % 1000) * 1000};
        if (select(0, nullptr, &w, &e, &tv) == 1 && FD_ISSET(s, &w)) {
            int err = 0, len = sizeof err;
            getsockopt(s, SOL_SOCKET, SO_ERROR, (char*)&err, &len);
            ok = err == 0;
        }
    }
    if (!ok) { closesocket(s); return r; }
    nb = 0;
    ioctlsocket(s, FIONBIO, &nb);
    DWORD to = (DWORD)timeout_ms;
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, (const char*)&to, sizeof to);
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, (const char*)&to, sizeof to);
    std::string req = std::string("GET ") + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nAccept: application/json\r\n\r\n";
    if (send(s, req.data(), (int)req.size(), 0) != (int)req.size()) { closesocket(s); return r; }
    std::string resp;
    char buf[4096];
    for (;;) {
        int n = recv(s, buf, sizeof buf, 0);
        if (n <= 0) break;
        resp.append(buf, (size_t)n);
        if (resp.size() > (1u << 20)) break;
        // stop as soon as the whole body is there (a server that keeps the connection open)
        size_t he = resp.find("\r\n\r\n");
        if (he != std::string::npos) {
            size_t cl = resp.find("Content-Length:");
            if (cl == std::string::npos) cl = resp.find("content-length:");
            if (cl != std::string::npos && cl < he) {
                size_t want = (size_t)strtoul(resp.c_str() + cl + 15, nullptr, 10);
                if (resp.size() >= he + 4 + want) break;
            }
        }
    }
    closesocket(s);
    if (resp.compare(0, 5, "HTTP/") != 0) return r;
    size_t sp = resp.find(' ');
    if (sp == std::string::npos) return r;
    r.code = atoi(resp.c_str() + sp + 1);
    size_t he = resp.find("\r\n\r\n");
    if (he != std::string::npos) r.body = resp.substr(he + 4);
    return r;
}

// the value of a JSON string member "key":"..." (first occurrence; enough for /health)
std::string json_str(const std::string& j, const char* key) {
    std::string k = std::string("\"") + key + "\"";
    size_t p = j.find(k);
    if (p == std::string::npos) return {};
    p = j.find(':', p + k.size());
    if (p == std::string::npos) return {};
    p = j.find_first_not_of(" \t\r\n", p + 1);
    if (p == std::string::npos || j[p] != '"') return {};
    std::string out;
    for (size_t i = p + 1; i < j.size(); i++) {
        if (j[i] == '"') break;
        if (j[i] == '\\' && i + 1 < j.size()) { i++; out += j[i] == 'n' ? ' ' : j[i]; continue; }
        out += j[i];
    }
    return out;
}
bool json_true(const std::string& j, const char* key) {
    std::string k = std::string("\"") + key + "\"";
    size_t p = j.find(k);
    if (p == std::string::npos) return false;
    p = j.find(':', p + k.size());
    if (p == std::string::npos) return false;
    p = j.find_first_not_of(" \t\r\n", p + 1);
    return p != std::string::npos && j.compare(p, 4, "true") == 0;
}

// ------------------------------------------------------------------------------------------------ processes
struct Proc {
    DWORD pid, parent;
    std::wstring name;
};
std::vector<Proc> list_processes() {
    std::vector<Proc> v;
    HANDLE h = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (h == INVALID_HANDLE_VALUE) return v;
    PROCESSENTRY32W e{};
    e.dwSize = sizeof e;
    if (Process32FirstW(h, &e)) do v.push_back({e.th32ProcessID, e.th32ParentProcessID, e.szExeFile}); while (Process32NextW(h, &e));
    CloseHandle(h);
    return v;
}
std::wstring image_path(DWORD pid) {
    HANDLE p = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
    if (!p) return {};
    wchar_t b[32768];
    DWORD n = 32768;
    std::wstring r;
    if (QueryFullProcessImageNameW(p, 0, b, &n)) r.assign(b, n);
    CloseHandle(p);
    return r;
}
bool ieq(const std::wstring& a, const std::wstring& b) { return _wcsicmp(a.c_str(), b.c_str()) == 0; }
bool istarts(const std::wstring& s, const std::wstring& pre) { return s.size() >= pre.size() && _wcsnicmp(s.c_str(), pre.c_str(), pre.size()) == 0; }

// the command line of a process of this account; "" if it cannot be read
std::wstring command_line(DWORD pid) {
    struct Text { USHORT bytes, room; wchar_t* p; };               // UNICODE_STRING
    typedef LONG(WINAPI * Query)(HANDLE, int, void*, ULONG, ULONG*);
    static const Query query = (Query)(void*)GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "NtQueryInformationProcess");
    HANDLE h = query ? OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid) : nullptr;
    if (!h) return {};
    std::vector<unsigned long long> b(sizeof(Text) / 8 + 65536 / 8 + 1);
    ULONG n = 0;
    std::wstring r;
    const int kCommandLine = 60;                                    // ProcessCommandLineInformation
    if (query(h, kCommandLine, b.data(), (ULONG)(b.size() * 8), &n) >= 0) {
        const Text* t = (const Text*)b.data();
        if (t->p) r.assign(t->p, t->bytes / sizeof(wchar_t));
    }
    CloseHandle(h);
    return r;
}
// "nc.exe serve ..."? nc.exe mcp (started by an editor) and nc.exe run (a chat in a console) are not the server, and another program
// may have the same name. unread: the answer when the command line cannot be read.
bool serves(DWORD pid, bool unread) {
    const std::wstring c = command_line(pid);
    if (c.empty()) return unread;
    int n = 0;
    wchar_t** v = CommandLineToArgvW(c.c_str(), &n);
    const bool yes = v && n > 1 && ieq(v[1], L"serve");
    LocalFree(v);
    return yes;
}

// the engine processes: those under the root folder first; any server of that name if there is none
std::vector<Proc> engine_processes() {
    std::vector<Proc> all = list_processes(), mine, any;
    const bool engine = ieq(g_opt.engine_name, L"nc.exe");          // (a test gives the name of its stand-in)
    for (auto& p : all) {
        if (!ieq(p.name, g_opt.engine_name)) continue;
        const bool here = istarts(image_path(p.pid), g_opt.root + L"\\");
        if (engine && !serves(p.pid, here)) continue;
        any.push_back(p);
        if (here) mine.push_back(p);
    }
    return mine.empty() ? any : mine;
}

// ------------------------------------------------------------------------------------------------ state
enum class State { Stopped, Loading, Idle, Generating };
struct Status {
    State st = State::Stopped;
    std::wstring detail;
};
std::mutex g_status_m;
Status g_status;

Status poll_once() {
    Status s;
    HttpResult h = http_get(g_opt.port, "/health", 1500);
    if (h.code == 200 && json_str(h.body, "status") == "loading") {      // the engine answers while it loads
        s.st = State::Loading;
        s.detail = wide(json_str(h.body, "phase"));
        return s;
    }
    if (h.code == 200) {
        s.st = json_true(h.body, "busy") ? State::Generating : State::Idle;
        if (s.st == State::Generating) s.detail = L"generating";
        return s;
    }
    if (h.code == 503 && json_str(h.body, "status") == "loading") {
        s.st = State::Loading;
        s.detail = wide(json_str(h.body, "detail"));
        return s;
    }
    if (!engine_processes().empty()) {           // the engine runs but does not answer (loading without the relay)
        s.st = State::Loading;
        s.detail = L"engine process running";
        return s;
    }
    if (h.code != 0 && h.code != 503) s.detail = L"port " + std::to_wstring(g_opt.port) + L" is used by another program";
    return s;
}

const wchar_t* state_word(State s) {
    switch (s) {
    case State::Stopped: return L"stopped";
    case State::Loading: return L"loading";
    case State::Idle: return L"idle";
    case State::Generating: return L"generating";
    }
    return L"?";
}

// ------------------------------------------------------------------------------------------------ icons
// a disc (filled: the model holds GPU memory) or a ring (nothing loaded), drawn at run time
HICON make_icon(int sz, COLORREF fill, COLORREF edge, bool filled, bool dot) {
    BITMAPINFO bi{};
    bi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    bi.bmiHeader.biWidth = sz;
    bi.bmiHeader.biHeight = -sz;
    bi.bmiHeader.biPlanes = 1;
    bi.bmiHeader.biBitCount = 32;
    bi.bmiHeader.biCompression = BI_RGB;
    void* bits = nullptr;
    HDC dc = GetDC(nullptr);
    HBITMAP color = CreateDIBSection(dc, &bi, DIB_RGB_COLORS, &bits, nullptr, 0);
    ReleaseDC(nullptr, dc);
    if (!color) return nullptr;
    auto* px = (unsigned char*)bits;
    const double c = (sz - 1) / 2.0, r = sz * 0.46, w = std::max(1.5, sz * 0.13), rd = sz * 0.16;
    auto cov = [](double x) { return x < 0 ? 0.0 : x > 1 ? 1.0 : x; };
    for (int y = 0; y < sz; y++)
        for (int x = 0; x < sz; x++) {
            double d = std::sqrt((x - c) * (x - c) + (y - c) * (y - c));
            double outer = cov(r + 0.5 - d), inner = cov(r - w + 0.5 - d);
            double a;
            COLORREF col;
            if (filled) {
                a = outer;
                col = inner > 0.5 ? fill : edge;
                if (dot && cov(rd + 0.5 - d) > 0.5) col = RGB(255, 255, 255);
            } else {
                a = outer - inner;
                col = edge;
            }
            unsigned char* p = px + ((size_t)y * sz + x) * 4;
            p[0] = GetBValue(col); p[1] = GetGValue(col); p[2] = GetRValue(col);
            p[3] = (unsigned char)std::lround(a * 255);
        }
    std::vector<unsigned char> zeros((size_t)((sz + 15) / 16 * 2) * sz, 0);
    HBITMAP mask = CreateBitmap(sz, sz, 1, 1, zeros.data());
    ICONINFO ii{};
    ii.fIcon = TRUE;
    ii.hbmColor = color;
    ii.hbmMask = mask;
    HICON ic = CreateIconIndirect(&ii);
    DeleteObject(color);
    DeleteObject(mask);
    return ic;
}
HICON g_icons[4];
void make_icons() {
    int sz = GetSystemMetrics(SM_CXSMICON);
    if (sz < 16) sz = 16;
    g_icons[(int)State::Stopped] = make_icon(sz, RGB(0, 0, 0), RGB(140, 140, 140), false, false);
    g_icons[(int)State::Loading] = make_icon(sz, RGB(240, 170, 20), RGB(150, 100, 0), true, false);
    g_icons[(int)State::Idle] = make_icon(sz, RGB(40, 180, 70), RGB(15, 100, 35), true, false);
    g_icons[(int)State::Generating] = make_icon(sz, RGB(40, 120, 230), RGB(15, 60, 140), true, true);
}

// ------------------------------------------------------------------------------------------------ tray icon
HWND g_wnd = nullptr;
NOTIFYICONDATAW g_nid{};
UINT g_taskbar_created = 0;
State g_shown = State::Stopped;
std::wstring g_shown_detail;
ULONGLONG g_gen_start = 0;
bool g_hotkey_on = false;

std::wstring tooltip(const Status& s) {
    std::wstring t;
    switch (s.st) {
    case State::Stopped: t = L"ChonkStream: stopped (no GPU memory used)"; break;
    case State::Loading: t = L"ChonkStream: LOADING - uses GPU memory"; break;
    case State::Idle: t = L"ChonkStream: model LOADED, idle - uses GPU memory"; break;
    case State::Generating: t = L"ChonkStream: model LOADED, generating"; break;
    }
    t += L"\nport " + std::to_wstring(g_opt.port);
    if (!s.detail.empty() && s.st != State::Generating) t += L" - " + s.detail;
    if (t.size() > 127) t.resize(127);
    return t;
}

void tray_update(const Status& s, DWORD msg) {
    g_nid.uFlags = NIF_ICON | NIF_TIP | NIF_MESSAGE;
    g_nid.hIcon = g_icons[(int)s.st];
    std::wstring t = tooltip(s);
    wcsncpy(g_nid.szTip, t.c_str(), 127);
    g_nid.szTip[127] = 0;
    Shell_NotifyIconW(msg, &g_nid);
}

void balloon(const std::wstring& title, const std::wstring& text) {
    trace(L"balloon: " + title + L" | " + text);
    NOTIFYICONDATAW n = g_nid;
    n.uFlags = NIF_INFO;
    wcsncpy(n.szInfoTitle, title.c_str(), 63);
    n.szInfoTitle[63] = 0;
    wcsncpy(n.szInfo, text.c_str(), 255);
    n.szInfo[255] = 0;
    n.dwInfoFlags = NIIF_INFO;
    Shell_NotifyIconW(NIM_MODIFY, &n);
}
// from any thread
void post_balloon(const std::wstring& title, const std::wstring& text) {
    auto* p = new std::pair<std::wstring, std::wstring>(title, text);
    if (!PostMessageW(g_wnd, WM_BALLOON, 0, (LPARAM)p)) delete p;
}

std::wstring duration_text(ULONGLONG ms) {
    ULONGLONG s = (ms + 500) / 1000;
    if (s < 60) return std::to_wstring(s) + L" s";
    return std::to_wstring(s / 60) + L" min " + std::to_wstring(s % 60) + L" s";
}

void on_state(const Status& s) {
    State old = g_shown;
    if (s.st == old && s.detail == g_shown_detail) return;
    g_shown = s.st;
    g_shown_detail = s.detail;
    tray_update(s, NIM_MODIFY);
    trace(std::wstring(L"state: ") + state_word(s.st) + (s.detail.empty() ? L"" : L" (" + s.detail + L")"));
    if (s.st == old) return;
    ULONGLONG now = GetTickCount64();
    if (s.st == State::Generating) g_gen_start = now;
    if (old == State::Generating && s.st == State::Idle && g_gen_start) {
        ULONGLONG ms = now - g_gen_start;
        if (g_opt.notify_after_s > 0 && ms >= (ULONGLONG)g_opt.notify_after_s * 1000)
            balloon(L"ChonkStream", L"Generation finished after " + duration_text(ms) + L".");
        g_gen_start = 0;
    }
    if (old == State::Loading && s.st == State::Idle)
        balloon(L"ChonkStream", L"The model is loaded: the chat page is ready at http://127.0.0.1:" + std::to_wstring(g_opt.port) + L"/");
    if (old != State::Stopped && s.st == State::Stopped)
        balloon(L"ChonkStream", L"The server stopped: the GPU memory is free.");
}

// ------------------------------------------------------------------------------------------------ actions
void shell_open(const std::wstring& target) {
    trace(L"open: " + target);
    if (g_opt.no_shell) return;
    ShellExecuteW(nullptr, L"open", target.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
}

// runs a command line; returns the process handle (nullptr on failure)
HANDLE run(const std::wstring& cmdline, bool console_window, const std::wstring& cwd) {
    STARTUPINFOW si{};
    si.cb = sizeof si;
    DWORD flags = 0;
    if (console_window) {
        si.dwFlags = STARTF_USESHOWWINDOW;
        si.wShowWindow = SW_SHOWMINNOACTIVE;
        flags = CREATE_NEW_CONSOLE;
    } else flags = CREATE_NO_WINDOW;
    PROCESS_INFORMATION pi{};
    std::wstring c = cmdline;
    if (!CreateProcessW(nullptr, c.data(), nullptr, nullptr, FALSE, flags, nullptr, cwd.empty() ? nullptr : cwd.c_str(), &si, &pi)) {
        trace(L"run failed (" + std::to_wstring(GetLastError()) + L"): " + cmdline);
        return nullptr;
    }
    CloseHandle(pi.hThread);
    return pi.hProcess;
}

std::wstring powershell_exe() {
    wchar_t sys[MAX_PATH];
    UINT n = GetSystemDirectoryW(sys, MAX_PATH);
    std::wstring p = std::wstring(sys, n) + L"\\WindowsPowerShell\\v1.0\\powershell.exe";
    return file_exists(p) ? p : L"powershell.exe";
}

bool do_start() {
    std::wstring cmd = !g_opt.start_cmd.empty()
                           ? g_opt.start_cmd
                           : L"\"" + powershell_exe() + L"\" -NoProfile -ExecutionPolicy Bypass -File \"" + g_opt.root +
                                 L"\\start.ps1\" -NoBrowser -Port " + std::to_wstring(g_opt.port);
    trace(L"start: " + cmd);
    HANDLE p = run(cmd, g_opt.start_cmd.empty(), g_opt.root);
    if (!p) { post_balloon(L"ChonkStream", L"Could not start the server (see start.ps1)."); return false; }
    CloseHandle(p);
    if (g_opt.start_cmd.empty())
        post_balloon(L"ChonkStream", L"Starting the server: its window is minimised in the taskbar.");
    return true;
}

// writes the key Q into the console of process pid (start.ps1 stops cleanly on Q)
bool send_q(DWORD pid) {
    FreeConsole();
    if (!AttachConsole(pid)) return false;
    HANDLE in = CreateFileW(L"CONIN$", GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
    bool ok = false;
    if (in != INVALID_HANDLE_VALUE) {
        INPUT_RECORD r[2]{};
        for (int i = 0; i < 2; i++) {
            r[i].EventType = KEY_EVENT;
            r[i].Event.KeyEvent.bKeyDown = i == 0;
            r[i].Event.KeyEvent.wRepeatCount = 1;
            r[i].Event.KeyEvent.wVirtualKeyCode = 'Q';
            r[i].Event.KeyEvent.wVirtualScanCode = (WORD)MapVirtualKeyW('Q', MAPVK_VK_TO_VSC);
            r[i].Event.KeyEvent.uChar.UnicodeChar = L'q';
        }
        DWORD n = 0;
        ok = WriteConsoleInputW(in, r, 2, &n) && n == 2;
        CloseHandle(in);
    }
    FreeConsole();
    return ok;
}
// Ctrl+C to every process of the console of pid (the engine stops cleanly on Ctrl+C); this process ignores it
bool send_ctrl_c(DWORD pid) {
    FreeConsole();
    if (!AttachConsole(pid)) return false;
    SetConsoleCtrlHandler(nullptr, TRUE);
    bool ok = GenerateConsoleCtrlEvent(CTRL_C_EVENT, 0) != 0;
    Sleep(200);
    FreeConsole();
    SetConsoleCtrlHandler(nullptr, FALSE);
    return ok;
}

bool wait_stopped(int seconds) {
    for (int i = 0; i < seconds * 4; i++) {
        if (engine_processes().empty() && http_get(g_opt.port, "/health", 500).code != 200) return true;
        Sleep(250);
    }
    return false;
}

bool do_stop() {
    if (!g_opt.stop_cmd.empty()) {
        trace(L"stop: " + g_opt.stop_cmd);
        HANDLE p = run(g_opt.stop_cmd, false, g_opt.root);
        if (!p) return false;
        WaitForSingleObject(p, 60000);
        CloseHandle(p);
        return true;
    }
    std::vector<Proc> eng = engine_processes();
    if (eng.empty()) {
        trace(L"stop: no engine process");
        post_balloon(L"ChonkStream", L"No ChonkStream engine is running.");
        return true;
    }
    std::vector<Proc> all = list_processes();
    for (auto& e : eng) {
        std::wstring pname;
        for (auto& p : all) if (p.pid == e.parent) pname = p.name;
        bool ps = ieq(pname, L"powershell.exe") || ieq(pname, L"pwsh.exe");
        bool ok = ps ? send_q(e.parent) : send_ctrl_c(e.pid);
        trace(L"stop: engine pid " + std::to_wstring(e.pid) + (ps ? L": Q to start.ps1 pid " + std::to_wstring(e.parent) : L": Ctrl+C") +
              (ok ? L"" : L" (failed)"));
    }
    post_balloon(L"ChonkStream", L"Stopping the server (it saves its usage statistics)...");
    if (!wait_stopped(60)) {
        post_balloon(L"ChonkStream", L"The engine is still running after 60 s: close its window to stop it.");
        return false;
    }
    return true;
}

std::atomic<bool> g_action_busy{false};
void action_async(UINT id) {
    if (g_action_busy.exchange(true)) { trace(L"action ignored: another one is running"); return; }
    std::thread([id] {
        State st;
        { std::lock_guard<std::mutex> g(g_status_m); st = g_status.st; }
        if (id == ID_START) {
            if (st != State::Stopped) post_balloon(L"ChonkStream", L"The server is already running.");
            else do_start();
        } else if (id == ID_STOP) {
            do_stop();
        } else if (id == ID_RESTART) {
            if (do_stop()) do_start();
        }
        g_action_busy = false;
    }).detach();
}

void command(UINT id) {
    switch (id) {
    case ID_OPEN: trace(L"command: open"); shell_open(L"http://127.0.0.1:" + std::to_wstring(g_opt.port) + L"/"); break;
    case ID_START: trace(L"command: start"); action_async(id); break;
    case ID_STOP: trace(L"command: stop"); action_async(id); break;
    case ID_RESTART: trace(L"command: restart"); action_async(id); break;
    case ID_LOGS: {
        trace(L"command: logs");
        std::wstring d = g_opt.root + L"\\logs";
        DWORD a = GetFileAttributesW(d.c_str());
        if (a == INVALID_FILE_ATTRIBUTES || !(a & FILE_ATTRIBUTE_DIRECTORY)) { balloon(L"ChonkStream", L"No log folder yet: the server has not been started from start.ps1."); break; }
        shell_open(d);
        break;
    }
    case ID_QUIT: trace(L"command: quit"); DestroyWindow(g_wnd); break;
    }
}

// ------------------------------------------------------------------------------------------------ hotkey
bool parse_hotkey(const std::wstring& spec, UINT& mods, UINT& vk) {
    mods = MOD_NOREPEAT;
    vk = 0;
    size_t i = 0;
    while (i <= spec.size()) {
        size_t j = spec.find(L'+', i);
        if (j == std::wstring::npos) j = spec.size();
        std::wstring t = spec.substr(i, j - i);
        i = j + 1;
        if (t.empty()) continue;
        if (ieq(t, L"ctrl") || ieq(t, L"control")) mods |= MOD_CONTROL;
        else if (ieq(t, L"alt")) mods |= MOD_ALT;
        else if (ieq(t, L"shift")) mods |= MOD_SHIFT;
        else if (ieq(t, L"win")) mods |= MOD_WIN;
        else if (t.size() == 1 && iswalnum(t[0])) vk = (UINT)towupper(t[0]);
        else if ((t[0] == L'F' || t[0] == L'f') && t.size() <= 3) {
            int n = _wtoi(t.c_str() + 1);
            if (n >= 1 && n <= 24) vk = VK_F1 + (UINT)(n - 1);
        } else return false;
    }
    return vk != 0 && (mods & ~MOD_NOREPEAT) != 0;
}

void tray_menu() {
    Status s;
    { std::lock_guard<std::mutex> g(g_status_m); s = g_status; }
    HMENU m = CreatePopupMenu();
    std::wstring head;
    switch (s.st) {
    case State::Stopped: head = L"Stopped: no GPU memory used"; break;
    case State::Loading: head = L"Loading the model (uses GPU memory)"; break;
    case State::Idle: head = L"Model loaded, idle (uses GPU memory)"; break;
    case State::Generating: head = L"Model loaded, generating"; break;
    }
    bool running = s.st != State::Stopped, busy = g_action_busy.load();
    AppendMenuW(m, MF_STRING | MF_GRAYED, ID_STATUS, head.c_str());
    AppendMenuW(m, MF_SEPARATOR, 0, nullptr);
    AppendMenuW(m, MF_STRING | (running ? 0 : MF_GRAYED), ID_OPEN, L"&Open the chat page");
    AppendMenuW(m, MF_SEPARATOR, 0, nullptr);
    AppendMenuW(m, MF_STRING | (!running && !busy ? 0 : MF_GRAYED), ID_START, L"&Start the server");
    AppendMenuW(m, MF_STRING | (running && !busy ? 0 : MF_GRAYED), ID_STOP, L"S&top the server (frees the GPU)");
    AppendMenuW(m, MF_STRING | (running && !busy ? 0 : MF_GRAYED), ID_RESTART, L"&Restart the server");
    AppendMenuW(m, MF_SEPARATOR, 0, nullptr);
    AppendMenuW(m, MF_STRING, ID_LOGS, L"Open the &log folder");
    AppendMenuW(m, MF_STRING, ID_QUIT, running ? L"&Quit the tray (the server keeps running)" : L"&Quit");
    SetMenuDefaultItem(m, ID_OPEN, FALSE);
    POINT pt;
    GetCursorPos(&pt);
    SetForegroundWindow(g_wnd);
    TrackPopupMenu(m, TPM_RIGHTBUTTON | TPM_BOTTOMALIGN, pt.x, pt.y, 0, g_wnd, nullptr);
    PostMessageW(g_wnd, WM_NULL, 0, 0);
    DestroyMenu(m);
}

// ------------------------------------------------------------------------------------------------ poll thread
HANDLE g_quit = nullptr;
void poll_loop() {
    for (;;) {
        Status s = poll_once();
        bool changed;
        {
            std::lock_guard<std::mutex> g(g_status_m);
            changed = s.st != g_status.st || s.detail != g_status.detail;
            g_status = s;
        }
        if (changed) PostMessageW(g_wnd, WM_STATE, 0, 0);
        DWORD wait = s.st == State::Generating || s.st == State::Loading ? (DWORD)std::min(g_opt.poll_ms, 1000) : (DWORD)g_opt.poll_ms;
        if (WaitForSingleObject(g_quit, wait) == WAIT_OBJECT_0) return;
    }
}

// ------------------------------------------------------------------------------------------------ window
LRESULT CALLBACK wnd_proc(HWND h, UINT msg, WPARAM wp, LPARAM lp) {
    if (msg == g_taskbar_created && g_taskbar_created) {            // Explorer restarted: add the icon again
        Status s;
        { std::lock_guard<std::mutex> g(g_status_m); s = g_status; }
        tray_update(s, NIM_ADD);
        return 0;
    }
    switch (msg) {
    case WM_TRAY:
        if (lp == WM_RBUTTONUP || lp == WM_CONTEXTMENU) tray_menu();
        else if (lp == WM_LBUTTONDBLCLK) command(ID_OPEN);
        return 0;
    case WM_STATE: {
        Status s;
        { std::lock_guard<std::mutex> g(g_status_m); s = g_status; }
        on_state(s);
        return 0;
    }
    case WM_BALLOON: {
        auto* p = (std::pair<std::wstring, std::wstring>*)lp;
        balloon(p->first, p->second);
        delete p;
        return 0;
    }
    case WM_COMMAND: command(LOWORD(wp)); return 0;
    case WM_HOTKEY: trace(L"hotkey"); command(ID_OPEN); return 0;
    case WM_DESTROY:
        if (g_hotkey_on) UnregisterHotKey(h, 1);
        Shell_NotifyIconW(NIM_DELETE, &g_nid);
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcW(h, msg, wp, lp);
}

const wchar_t kUsage[] =
    L"nc_tray.exe - ChonkStream notification-area companion\n\n"
    L"--port N            port of the chat page (default: start.settings.json, else 8080)\n"
    L"--hotkey SPEC       global hotkey that opens the chat page, e.g. Ctrl+Alt+C (off by default)\n"
    L"--notify-after S    balloon when a generation longer than S seconds finishes (0: never; default 20)\n"
    L"--command NAME      send open | start | stop | restart | logs | quit to the running tray\n"
    L"--root DIR          folder of start.ps1 (default: found from the location of nc_tray.exe)\n"
    L"--poll-ms N         polling period of /health (default 2000)\n"
    L"--engine-name NAME  process name of the engine (default nc.exe)\n"
    L"--start-cmd CMD     command line that replaces the built-in start\n"
    L"--stop-cmd CMD      command line that replaces the built-in stop\n"
    L"--trace FILE        append states and actions to FILE\n"
    L"--no-shell          log the pages and folders it would open instead of opening them";

bool parse_args(std::wstring& err) {
    int argc = 0;
    LPWSTR* argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    if (!argv) return true;
    bool ok = true;
    for (int i = 1; i < argc && ok; i++) {
        std::wstring a = argv[i];
        auto val = [&](std::wstring& out) {
            if (i + 1 >= argc) { err = L"missing value after " + a; ok = false; return; }
            out = argv[++i];
        };
        auto num = [&](int& out, int lo, int hi) {
            std::wstring v;
            val(v);
            if (!ok) return;
            wchar_t* end = nullptr;
            long n = wcstol(v.c_str(), &end, 10);
            if (v.empty() || *end || n < lo || n > hi) { err = L"bad value for " + a + L": " + v; ok = false; return; }
            out = (int)n;
        };
        if (a == L"--port") num(g_opt.port, 1, 65535);
        else if (a == L"--poll-ms") num(g_opt.poll_ms, 200, 60000);
        else if (a == L"--notify-after") num(g_opt.notify_after_s, 0, 86400);
        else if (a == L"--hotkey") val(g_opt.hotkey);
        else if (a == L"--root") val(g_opt.root);
        else if (a == L"--engine-name") val(g_opt.engine_name);
        else if (a == L"--start-cmd") val(g_opt.start_cmd);
        else if (a == L"--stop-cmd") val(g_opt.stop_cmd);
        else if (a == L"--trace") val(g_opt.trace);
        else if (a == L"--command") val(g_opt.command);
        else if (a == L"--no-shell") g_opt.no_shell = true;
        else if (a == L"--help" || a == L"-h" || a == L"/?") { err = kUsage; ok = false; }
        else { err = L"unknown option " + a + L"\n\n" + kUsage; ok = false; }
    }
    LocalFree(argv);
    while (!g_opt.root.empty() && (g_opt.root.back() == L'\\' || g_opt.root.back() == L'/')) g_opt.root.pop_back();
    return ok;
}

}  // namespace

int WINAPI wWinMain(HINSTANCE inst, HINSTANCE, PWSTR, int) {
    std::wstring err;
    if (!parse_args(err)) {
        MessageBoxW(nullptr, err.c_str(), L"ChonkStream tray", err == kUsage ? MB_ICONINFORMATION : MB_ICONERROR);
        return err == kUsage ? 0 : 2;
    }
    if (!g_opt.command.empty()) {                 // forward a command to the running instance
        static const std::pair<const wchar_t*, UINT> names[] = {{L"open", ID_OPEN}, {L"start", ID_START}, {L"stop", ID_STOP},
                                                                {L"restart", ID_RESTART}, {L"logs", ID_LOGS}, {L"quit", ID_QUIT}};
        UINT id = 0;
        for (auto& n : names) if (ieq(g_opt.command, n.first)) id = n.second;
        if (!id) { MessageBoxW(nullptr, (L"unknown command " + g_opt.command).c_str(), L"ChonkStream tray", MB_ICONERROR); return 2; }
        HWND w = FindWindowW(kClass, nullptr);
        if (!w) return 1;
        return PostMessageW(w, WM_COMMAND, id, 0) ? 0 : 1;
    }
    HANDLE single = CreateMutexW(nullptr, TRUE, L"Local\\ChonkStreamTray");
    if (GetLastError() == ERROR_ALREADY_EXISTS) {
        MessageBoxW(nullptr, L"The ChonkStream tray is already running (see the notification area).", L"ChonkStream tray", MB_ICONINFORMATION);
        return 0;
    }
    if (g_opt.root.empty()) g_opt.root = find_root();
    if (!g_opt.port) g_opt.port = saved_port(g_opt.root);
    if (!g_opt.port) g_opt.port = 8080;
    WSADATA wd;
    WSAStartup(MAKEWORD(2, 2), &wd);
    trace(L"tray: root " + g_opt.root + L", port " + std::to_wstring(g_opt.port));

    WNDCLASSEXW wc{};
    wc.cbSize = sizeof wc;
    wc.lpfnWndProc = wnd_proc;
    wc.hInstance = inst;
    wc.lpszClassName = kClass;
    RegisterClassExW(&wc);
    // a hidden top-level window (not message-only: it must receive TaskbarCreated, a broadcast)
    g_wnd = CreateWindowExW(0, kClass, L"ChonkStream tray", WS_OVERLAPPED, 0, 0, 0, 0, nullptr, nullptr, inst, nullptr);
    if (!g_wnd) return 1;
    g_taskbar_created = RegisterWindowMessageW(L"TaskbarCreated");
    make_icons();

    g_nid.cbSize = sizeof g_nid;
    g_nid.hWnd = g_wnd;
    g_nid.uID = 1;
    g_nid.uCallbackMessage = WM_TRAY;
    g_status = poll_once();
    g_shown = g_status.st;
    g_shown_detail = g_status.detail;
    tray_update(g_status, NIM_ADD);
    trace(std::wstring(L"state: ") + state_word(g_status.st) + (g_status.detail.empty() ? L"" : L" (" + g_status.detail + L")"));
    if (g_status.st == State::Generating) g_gen_start = GetTickCount64();

    if (!g_opt.hotkey.empty()) {
        UINT mods, vk;
        if (!parse_hotkey(g_opt.hotkey, mods, vk)) balloon(L"ChonkStream", L"Hotkey not understood: " + g_opt.hotkey + L" (example: Ctrl+Alt+C)");
        else if (!RegisterHotKey(g_wnd, 1, mods, vk)) balloon(L"ChonkStream", L"Hotkey " + g_opt.hotkey + L" is used by another program.");
        else { g_hotkey_on = true; trace(L"hotkey: " + g_opt.hotkey); }
    }

    g_quit = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    std::thread poller(poll_loop);
    MSG m;
    while (GetMessageW(&m, nullptr, 0, 0) > 0) {
        TranslateMessage(&m);
        DispatchMessageW(&m);
    }
    SetEvent(g_quit);
    poller.join();
    trace(L"tray: quit");
    WSACleanup();
    if (single) CloseHandle(single);
    return 0;
}
