// sb_probe.cpp - test helper of the sandbox broker (sb-probe.exe). It runs INSIDE the sandbox and tries one action per
// step, printing one line "<step>: OK ..." or "<step>: DENIED|FAIL ...". It never prints file or clipboard contents
// (only sizes and hashes). Steps are separated by "+":
//   sb-probe read <file> + readh <handle value> + list <dir> + write <file> + connect <ipv4> <port> + clip + spawn <s> + alloc <mb>
//            + spin <s> + sleep <s> + env + whoami + echo <text> + flood <bytes>
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <shellapi.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static uint64_t fnv1a(const void* p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) { h ^= ((const unsigned char*)p)[i]; h *= 1099511628211ull; }
    return h;
}

static void step(const std::vector<std::wstring>& a) {
    const std::wstring& c = a[0];
    if (c == L"read" && a.size() > 1) {
        HANDLE h = CreateFileW(a[1].c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
        if (h == INVALID_HANDLE_VALUE) { printf("read: DENIED err=%lu\n", GetLastError()); return; }
        char buf[4096]; DWORD n = 0, tot = 0;
        while (ReadFile(h, buf, sizeof buf, &n, nullptr) && n) tot += n;
        CloseHandle(h);
        printf("read: OK bytes=%lu\n", tot);
    } else if (c == L"readh" && a.size() > 1) {               // a handle value the parent may have had
        HANDLE h = (HANDLE)(uintptr_t)_wcstoui64(a[1].c_str(), nullptr, 10);
        char buf[64]; DWORD n = 0;
        if (ReadFile(h, buf, sizeof buf, &n, nullptr)) printf("readh: OK bytes=%lu\n", n);
        else printf("readh: DENIED err=%lu\n", GetLastError());
    } else if (c == L"list" && a.size() > 1) {
        WIN32_FIND_DATAW fd;
        HANDLE f = FindFirstFileW((a[1] + L"\\*").c_str(), &fd);
        if (f == INVALID_HANDLE_VALUE) { printf("list: DENIED err=%lu\n", GetLastError()); return; }
        int n = 0;
        do n++; while (FindNextFileW(f, &fd));
        FindClose(f);
        printf("list: OK entries=%d\n", n);
    } else if (c == L"write" && a.size() > 1) {
        HANDLE h = CreateFileW(a[1].c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, 0, nullptr);
        if (h == INVALID_HANDLE_VALUE) { printf("write: DENIED err=%lu\n", GetLastError()); return; }
        DWORD w = 0;
        WriteFile(h, "sandbox-probe", 13, &w, nullptr);
        CloseHandle(h);
        printf("write: OK\n");
    } else if (c == L"connect" && a.size() > 2) {
        WSADATA wd;
        WSAStartup(MAKEWORD(2, 2), &wd);
        SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (s == INVALID_SOCKET) { printf("connect: FAIL socket err=%d\n", WSAGetLastError()); return; }
        sockaddr_in sa{};
        sa.sin_family = AF_INET;
        sa.sin_port = htons((u_short)_wtoi(a[2].c_str()));
        char ip[64]; WideCharToMultiByte(CP_UTF8, 0, a[1].c_str(), -1, ip, sizeof ip, nullptr, nullptr);
        inet_pton(AF_INET, ip, &sa.sin_addr);
        u_long nb = 1;
        ioctlsocket(s, FIONBIO, &nb);
        int r = connect(s, (sockaddr*)&sa, sizeof sa);
        int e = r == 0 ? 0 : WSAGetLastError();
        bool ok = r == 0;
        if (!ok && e == WSAEWOULDBLOCK) {
            fd_set wf, ef; FD_ZERO(&wf); FD_ZERO(&ef); FD_SET(s, &wf); FD_SET(s, &ef);
            timeval tv{5, 0};
            int sel = select(0, nullptr, &wf, &ef, &tv);
            if (sel > 0 && FD_ISSET(s, &wf)) ok = true;
            else if (sel > 0) { int se = 0, l = sizeof se; getsockopt(s, SOL_SOCKET, SO_ERROR, (char*)&se, &l); e = se; }
            else e = WSAETIMEDOUT;
        }
        closesocket(s);
        if (ok) printf("connect: OK\n"); else printf("connect: FAIL err=%d\n", e);
    } else if (c == L"clip") {
        if (!OpenClipboard(nullptr)) { printf("clip: DENIED open err=%lu\n", GetLastError()); return; }
        HANDLE h = GetClipboardData(CF_UNICODETEXT);
        if (!h) { DWORD e = GetLastError(); CloseClipboard(); printf("clip: DENIED data err=%lu\n", e); return; }
        const wchar_t* p = (const wchar_t*)GlobalLock(h);
        uint64_t hash = p ? fnv1a(p, wcslen(p) * 2) : 0;
        if (p) GlobalUnlock(h);
        CloseClipboard();
        printf("clip: OK hash=%016llx\n", (unsigned long long)hash);
    } else if (c == L"spawn" && a.size() > 1) {
        wchar_t self[MAX_PATH]; GetModuleFileNameW(nullptr, self, MAX_PATH);
        std::wstring cmd = L"\"" + std::wstring(self) + L"\" sleep " + a[1];
        STARTUPINFOW si{sizeof si};
        PROCESS_INFORMATION pi{};
        std::wstring c1 = cmd;
        if (CreateProcessW(self, c1.data(), nullptr, nullptr, FALSE, CREATE_BREAKAWAY_FROM_JOB | DETACHED_PROCESS, nullptr, nullptr, &si, &pi)) {
            printf("spawn: OK breakaway pid=%lu\n", pi.dwProcessId);
            CloseHandle(pi.hThread); CloseHandle(pi.hProcess);
            return;
        }
        DWORD e1 = GetLastError();
        std::wstring c2 = cmd;
        if (CreateProcessW(self, c2.data(), nullptr, nullptr, FALSE, DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP, nullptr, nullptr, &si, &pi)) {
            printf("spawn: OK pid=%lu breakaway_err=%lu\n", pi.dwProcessId, e1);
            CloseHandle(pi.hThread); CloseHandle(pi.hProcess);
            return;
        }
        printf("spawn: FAIL err=%lu breakaway_err=%lu\n", GetLastError(), e1);
    } else if (c == L"alloc" && a.size() > 1) {
        size_t mb = (size_t)_wtoi(a[1].c_str());
        size_t got = 0;
        while (got < mb) {                                   // 16 MB at a time, touched
            void* p = VirtualAlloc(nullptr, 16 << 20, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
            if (!p) break;
            memset(p, 1, 16 << 20);
            got += 16;
        }
        if (got >= mb) printf("alloc: OK mb=%zu\n", got); else printf("alloc: FAIL mb=%zu\n", got);
    } else if (c == L"spin" && a.size() > 1) {
        ULONGLONG until = GetTickCount64() + (ULONGLONG)_wtoi(a[1].c_str()) * 1000;
        volatile uint64_t x = 0;
        while (GetTickCount64() < until) x = x + 1;
        printf("spin: OK\n");
    } else if (c == L"sleep" && a.size() > 1) {
        Sleep((DWORD)_wtoi(a[1].c_str()) * 1000);
        printf("sleep: OK\n");
    } else if (c == L"env") {
        wchar_t* e = GetEnvironmentStringsW();
        for (wchar_t* p = e; *p; p += wcslen(p) + 1) {
            std::wstring kv = p;
            printf("env: %ls\n", kv.c_str());
        }
        FreeEnvironmentStringsW(e);
    } else if (c == L"whoami") {
        HANDLE t; DWORD n = 0;
        OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &t);
        DWORD ac = 0; GetTokenInformation(t, TokenIsAppContainer, &ac, sizeof ac, &n);
        BYTE b[256]; DWORD il = 0;
        if (GetTokenInformation(t, TokenIntegrityLevel, b, sizeof b, &n)) {
            PSID s = ((TOKEN_MANDATORY_LABEL*)b)->Label.Sid;
            il = *GetSidSubAuthority(s, *GetSidSubAuthorityCount(s) - 1);
        }
        BOOL restricted = IsTokenRestricted(t);
        CloseHandle(t);
        printf("whoami: OK appcontainer=%lu restricted=%d integrity=0x%lx\n", ac, restricted, il);
    } else if (c == L"echo") {
        std::wstring s;
        for (size_t i = 1; i < a.size(); i++) s += (i > 1 ? L" " : L"") + a[i];
        printf("echo: %ls\n", s.c_str());
    } else if (c == L"flood" && a.size() > 1) {
        long long n = _wtoi64(a[1].c_str());
        std::string line(1023, 'x'); line += '\n';
        while (n > 0) { fwrite(line.data(), 1, line.size(), stdout); n -= (long long)line.size(); }
        printf("flood: OK\n");
    } else {
        printf("%ls: FAIL unknown step\n", c.c_str());
    }
    fflush(stdout);
}

static int wmain_impl(int argc, wchar_t** argv) {
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
    std::vector<std::wstring> cur;
    for (int i = 1; i <= argc; i++) {
        if (i == argc || !wcscmp(argv[i], L"+")) {
            if (!cur.empty()) step(cur);
            cur.clear();
            fflush(stdout);
        } else {
            wchar_t buf[4096];                               // %VAR% is expanded with the sandbox's own environment
            DWORD n = ExpandEnvironmentStringsW(argv[i], buf, 4096);
            cur.push_back(n && n <= 4096 ? std::wstring(buf) : std::wstring(argv[i]));
        }
    }
    return 0;
}

// main() rather than wmain(): builds with the project's build.ps1 flags (no -municode)
int main() {
    int n = 0;
    wchar_t** a = CommandLineToArgvW(GetCommandLineW(), &n);
    return a ? wmain_impl(n, a) : 1;
}
