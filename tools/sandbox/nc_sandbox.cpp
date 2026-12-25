// nc_sandbox.cpp - the tool sandbox broker (nc-sandbox.exe). Win32 only.
//
// Every tool process, script and local MCP server is started through this program. It starts ONE command:
//   * in a job object: limits on processes, committed memory, user-mode CPU time and wall time, kill-on-close (nothing
//     outlives the broker), no breakaway, and the UI restrictions (no clipboard, desktop switch, global atoms, display
//     settings, system parameters, shutdown, or handles of windows outside the job);
//   * inside an AppContainer whose package identity is new for every call (its profile is created for the call and
//     deleted afterwards), or, only when the
//     caller allows it, a restricted low-integrity token (never the user's full token); if neither can be set up the
//     call is refused;
//   * with access to the file system given by access-control entries for that identity: read-only on the folders the
//     caller grants (after resolving junctions and symbolic links, inside the caller's allow-list, never a drive root,
//     the user profile root, AppData, credential folders, system folders or the engine's own folders), read-write on a
//     scratch folder created for the call at level 1 and 2; the entries are removed afterwards, and a journal lets the
//     next start remove those of a broker that crashed;
//   * with a minimal environment, the scratch folder as current directory, only its three standard handles inherited,
//     output capped.
// Levels: 0 = read the grants, no network capability; 1 = level 0 + write the scratch folder; 2 = level 1 + the
// internetClient capability and the proxy variables (direct connections to public addresses are NOT blocked: see
// docs/SECURITY-MODEL.md).
//
// The result is one JSON object on stdout; one JSON line per call is appended to --log. Exit code of this program:
// 0 = the command ran (its own exit code is in the JSON), 2 = refused (nothing ran), 3 = internal error, 1 = usage.
// Usage: nc-sandbox help.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#undef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00   // Windows 10: job lists, security capabilities, child-process policy
#include <windows.h>
#include <shellapi.h>
#include <aclapi.h>
#include <bcrypt.h>
#include <sddl.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "common/winpath.h"

#define NC_SANDBOX_VERSION "1.5.0-sandbox.1"

// ------------------------------------------------------------------------------------------------ small helpers
static std::string w2u(const std::wstring& w) {
    if (w.empty()) return {};
    int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), nullptr, 0, nullptr, nullptr);
    std::string s(n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), s.data(), n, nullptr, nullptr);
    return s;
}
static std::wstring u2w(const std::string& s) {
    if (s.empty()) return {};
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
    std::wstring w(n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), w.data(), n);
    return w;
}
static std::wstring lc(std::wstring s) {
    if (!s.empty()) CharLowerBuffW(s.data(), (DWORD)s.size());
    return s;
}
static std::wstring strip_slash(std::wstring p) {
    while (p.size() > 3 && (p.back() == L'\\' || p.back() == L'/')) p.pop_back();
    if (p.size() == 3 && p[1] == L':' && p[2] == L'\\') p.pop_back();   // "C:\" -> "C:"
    return p;
}
// child == parent, or child is below parent (both final paths)
static bool is_inside(const std::wstring& child, const std::wstring& parent) {
    if (parent.empty()) return false;
    std::wstring c = lc(strip_slash(child)), p = lc(strip_slash(parent));
    if (c == p) return true;
    return c.size() > p.size() && c.compare(0, p.size(), p) == 0 && c[p.size()] == L'\\';
}
static std::string json_str(const std::string& s) {   // s must be UTF-8; invalid bytes become U+FFFD
    std::string o = "\"";
    size_t i = 0, n = s.size();
    while (i < n) {
        unsigned char c = (unsigned char)s[i];
        if (c < 0x80) {
            switch (c) {
                case '"': o += "\\\""; break;
                case '\\': o += "\\\\"; break;
                case '\n': o += "\\n"; break;
                case '\r': o += "\\r"; break;
                case '\t': o += "\\t"; break;
                default:
                    if (c < 0x20 || c == 0x7f) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; }
                    else o += (char)c;
            }
            i++;
            continue;
        }
        int len = (c >= 0xC2 && c <= 0xDF) ? 2 : (c >= 0xE0 && c <= 0xEF) ? 3 : (c >= 0xF0 && c <= 0xF4) ? 4 : 0;
        bool ok = len && i + len <= n;
        for (int k = 1; ok && k < len; k++) ok = ((unsigned char)s[i + k] & 0xC0) == 0x80;
        if (ok && len == 3) {
            unsigned char c1 = (unsigned char)s[i + 1];
            if ((c == 0xE0 && c1 < 0xA0) || (c == 0xED && c1 >= 0xA0)) ok = false;
        }
        if (ok && len == 4) {
            unsigned char c1 = (unsigned char)s[i + 1];
            if ((c == 0xF0 && c1 < 0x90) || (c == 0xF4 && c1 >= 0x90)) ok = false;
        }
        if (ok) { o.append(s, i, len); i += len; }
        else { o += "\xEF\xBF\xBD"; i++; }
    }
    return o + "\"";
}
static std::string jw(const std::wstring& w) { return json_str(w2u(w)); }
static uint64_t fnv1a(const std::string& s) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ull; }
    return h;
}
static std::string hex64(uint64_t v) { char b[20]; snprintf(b, sizeof b, "%016llx", (unsigned long long)v); return b; }
static std::string now_iso() {
    SYSTEMTIME st; GetSystemTime(&st);
    char b[40];
    snprintf(b, sizeof b, "%04u-%02u-%02uT%02u:%02u:%02u.%03uZ", st.wYear, st.wMonth, st.wDay, st.wHour, st.wMinute,
             st.wSecond, st.wMilliseconds);
    return b;
}
static std::wstring env_w(const wchar_t* name) {
    wchar_t buf[32768];
    DWORD n = GetEnvironmentVariableW(name, buf, 32768);
    return (n && n < 32768) ? std::wstring(buf, n) : std::wstring();
}
static std::string sid_str(PSID sid) {
    LPWSTR s = nullptr;
    if (!sid || !ConvertSidToStringSidW(sid, &s)) return "?";
    std::string r = w2u(s);
    LocalFree(s);
    return r;
}
static std::string random_hex(int bytes) {
    std::vector<unsigned char> b(bytes);
    if (BCryptGenRandom(nullptr, b.data(), (ULONG)b.size(), BCRYPT_USE_SYSTEM_PREFERRED_RNG) != 0) {
        LARGE_INTEGER q; QueryPerformanceCounter(&q);           // never reached on a working system
        for (int i = 0; i < bytes; i++) b[i] = (unsigned char)((q.QuadPart >> (i % 8 * 8)) ^ GetCurrentProcessId() ^ i);
    }
    std::string s;
    for (unsigned char c : b) { char t[3]; snprintf(t, 3, "%02x", c); s += t; }
    return s;
}
static bool write_all_file(const std::wstring& path, const std::string& data) {
    HANDLE h = CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    DWORD w = 0;
    BOOL ok = WriteFile(h, data.data(), (DWORD)data.size(), &w, nullptr) && w == data.size();
    ok = FlushFileBuffers(h) && ok;
    CloseHandle(h);
    return ok;
}
static bool read_all_file(const std::wstring& path, std::string& out) {
    HANDLE h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    LARGE_INTEGER sz{};
    GetFileSizeEx(h, &sz);
    if (sz.QuadPart > (16 << 20)) { CloseHandle(h); return false; }
    out.resize((size_t)sz.QuadPart);
    DWORD r = 0;
    BOOL ok = out.empty() || (ReadFile(h, out.data(), (DWORD)out.size(), &r, nullptr) && r == out.size());
    CloseHandle(h);
    return ok;
}
static void append_line(const std::wstring& path, const std::string& line) {
    if (path.empty()) return;
    HANDLE h = CreateFileW(path.c_str(), FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_ALWAYS,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) { fprintf(stderr, "nc-sandbox: cannot open the log file (error %lu)\n", GetLastError()); return; }
    std::string l = line + "\n";
    DWORD w = 0;
    WriteFile(h, l.data(), (DWORD)l.size(), &w, nullptr);
    CloseHandle(h);
}

// ------------------------------------------------------------------------------------------------ path resolution
// Resolves every junction and symbolic link of an existing folder (GetFinalPathNameByHandle) and returns "C:\a\b".
// Refuses relative, UNC, device and non-directory paths.
static bool final_dir(const std::wstring& in, std::wstring& out, std::string& why) {
    if (in.size() < 3 || !iswalpha(in[0]) || in[1] != L':' || (in[2] != L'\\' && in[2] != L'/')) {
        why = "not_an_absolute_local_path";
        return false;
    }
    HANDLE h = CreateFileW(in.c_str(), FILE_READ_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
    if (h == INVALID_HANDLE_VALUE) { why = "not_found"; return false; }
    BY_HANDLE_FILE_INFORMATION fi{};
    bool isdir = GetFileInformationByHandle(h, &fi) && (fi.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY);
    wchar_t buf[4096];
    DWORD n = GetFinalPathNameByHandleW(h, buf, 4096, FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
    CloseHandle(h);
    if (!isdir) { why = "not_a_folder"; return false; }
    if (!n || n >= 4096) { why = "cannot_resolve"; return false; }
    std::wstring f(buf, n);
    if (f.compare(0, 8, L"\\\\?\\UNC\\") == 0) { why = "network_path"; return false; }
    if (f.compare(0, 4, L"\\\\?\\") == 0) f = f.substr(4);
    if (f.size() < 2 || f[1] != L':') { why = "not_a_drive_path"; return false; }
    out = strip_slash(f);
    if (out.size() == 2) out += L"\\";
    return true;
}
// best effort: final path if it exists, else the normalised input
static std::wstring final_or_same(const std::wstring& p) {
    if (p.empty()) return p;
    std::wstring f; std::string why;
    if (final_dir(p, f, why)) return f;
    wchar_t buf[4096];
    DWORD n = GetFullPathNameW(p.c_str(), 4096, buf, nullptr);
    return (n && n < 4096) ? strip_slash(std::wstring(buf, n)) : p;
}

// ------------------------------------------------------------------------------------------------ dynamic Win32 APIs
typedef HRESULT(WINAPI* PFN_DeriveAC)(PCWSTR, PSID*);
typedef BOOL(WINAPI* PFN_DeriveCap)(LPCWSTR, PSID**, DWORD*, PSID**, DWORD*);
static PFN_DeriveAC p_derive_ac() {
    static PFN_DeriveAC f = [] {
        HMODULE m = LoadLibraryExW(L"userenv.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        return m ? (PFN_DeriveAC)(void*)GetProcAddress(m, "DeriveAppContainerSidFromAppContainerName") : nullptr;
    }();
    return f;
}
typedef HRESULT(WINAPI* PFN_CreateACP)(PCWSTR, PCWSTR, PCWSTR, PSID_AND_ATTRIBUTES, DWORD, PSID*);
typedef HRESULT(WINAPI* PFN_DeleteACP)(PCWSTR);
static HMODULE userenv() {
    static HMODULE m = LoadLibraryExW(L"userenv.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    return m;
}
static PFN_CreateACP p_create_acp() { return userenv() ? (PFN_CreateACP)(void*)GetProcAddress(userenv(), "CreateAppContainerProfile") : nullptr; }
static PFN_DeleteACP p_delete_acp() { return userenv() ? (PFN_DeleteACP)(void*)GetProcAddress(userenv(), "DeleteAppContainerProfile") : nullptr; }
static void delete_profile(const std::wstring& name) {
    if (!name.empty() && p_delete_acp()) p_delete_acp()(name.c_str());
}
static PFN_DeriveCap p_derive_cap() {
    static PFN_DeriveCap f = [] {
        PFN_DeriveCap r = nullptr;
        for (const wchar_t* dll : {L"kernelbase.dll", L"advapi32.dll"}) {
            HMODULE m = LoadLibraryExW(dll, nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
            if (m && (r = (PFN_DeriveCap)(void*)GetProcAddress(m, "DeriveCapabilitySidsFromName"))) break;
        }
        return r;
    }();
    return f;
}
// the capability SID every sandboxed process carries, for the persistent read-only "runtime" grants (interpreters)
static PSID runtime_sid() {
    static PSID sid = [] {
        PSID r = nullptr;
        PFN_DeriveCap f = p_derive_cap();
        if (!f) return r;
        PSID *g = nullptr, *c = nullptr;
        DWORD ng = 0, nc = 0;
        if (f(L"chonkstreamSandboxRuntime", &g, &ng, &c, &nc) && nc >= 1) {
            DWORD len = GetLengthSid(c[0]);
            r = (PSID)LocalAlloc(LPTR, len);
            CopySid(len, r, c[0]);
        }
        for (DWORD i = 0; i < ng; i++) LocalFree(g[i]);
        for (DWORD i = 0; i < nc; i++) LocalFree(c[i]);
        if (g) LocalFree(g);
        if (c) LocalFree(c);
        return r;
    }();
    return sid;
}

// ------------------------------------------------------------------------------------------------ access-control entries
// One named mutex serialises every DACL edit of every broker (read-modify-write of the same folder). Its DACL names
// only the user, so a restricted child cannot hold it.
static HANDLE acl_mutex() {
    static HANDLE m = [] {
        HANDLE tok; std::string usid = "";
        if (OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &tok)) {
            BYTE buf[256]; DWORD n = 0;
            if (GetTokenInformation(tok, TokenUser, buf, sizeof buf, &n)) usid = sid_str(((TOKEN_USER*)buf)->User.Sid);
            CloseHandle(tok);
        }
        std::wstring sddl = L"D:P(A;;GA;;;" + u2w(usid) + L")(A;;GA;;;SY)";
        SECURITY_ATTRIBUTES sa{sizeof sa, nullptr, FALSE};
        PSECURITY_DESCRIPTOR sd = nullptr;
        if (ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl.c_str(), SDDL_REVISION_1, &sd, nullptr)) sa.lpSecurityDescriptor = sd;
        return CreateMutexW(&sa, FALSE, L"Local\\ChonkStreamSandboxAcl");
    }();
    return m;
}
struct AclLock {
    bool ok = false;
    AclLock() {
        HANDLE m = acl_mutex();
        if (!m) return;
        DWORD r = WaitForSingleObject(m, 60000);
        ok = (r == WAIT_OBJECT_0 || r == WAIT_ABANDONED);
    }
    ~AclLock() { if (ok) ReleaseMutex(acl_mutex()); }
};
// grant (inheritable, propagated to the existing children) or revoke every explicit entry of `sid` on a folder
static DWORD acl_edit(const std::wstring& path, PSID sid, DWORD mask, bool grant) {
    PACL dacl = nullptr;
    PSECURITY_DESCRIPTOR sd = nullptr;
    DWORD e = GetNamedSecurityInfoW(path.c_str(), SE_FILE_OBJECT, DACL_SECURITY_INFORMATION, nullptr, nullptr, &dacl, nullptr, &sd);
    if (e != ERROR_SUCCESS) return e;
    SECURITY_DESCRIPTOR_CONTROL ctl = 0; DWORD rev = 0;
    GetSecurityDescriptorControl(sd, &ctl, &rev);
    EXPLICIT_ACCESS_W ea{};
    ea.grfAccessPermissions = mask;
    ea.grfAccessMode = grant ? GRANT_ACCESS : REVOKE_ACCESS;
    ea.grfInheritance = grant ? SUB_CONTAINERS_AND_OBJECTS_INHERIT : NO_INHERITANCE;
    ea.Trustee.TrusteeForm = TRUSTEE_IS_SID;
    ea.Trustee.TrusteeType = TRUSTEE_IS_WELL_KNOWN_GROUP;
    ea.Trustee.ptstrName = (LPWSTR)sid;
    PACL nd = nullptr;
    e = SetEntriesInAclW(1, &ea, dacl, &nd);
    if (e == ERROR_SUCCESS) {
        SECURITY_INFORMATION si = DACL_SECURITY_INFORMATION |
            ((ctl & SE_DACL_PROTECTED) ? PROTECTED_DACL_SECURITY_INFORMATION : UNPROTECTED_DACL_SECURITY_INFORMATION);
        e = SetNamedSecurityInfoW((LPWSTR)path.c_str(), SE_FILE_OBJECT, si, nullptr, nullptr, nd, nullptr);
        LocalFree(nd);
    }
    LocalFree(sd);
    return e;
}
static DWORD set_low_label(const std::wstring& path) {
    PSECURITY_DESCRIPTOR sd = nullptr;
    if (!ConvertStringSecurityDescriptorToSecurityDescriptorW(L"S:(ML;OICI;NW;;;LW)", SDDL_REVISION_1, &sd, nullptr)) return GetLastError();
    PACL sacl = nullptr; BOOL present = FALSE, def = FALSE;
    GetSecurityDescriptorSacl(sd, &present, &sacl, &def);
    DWORD e = SetNamedSecurityInfoW((LPWSTR)path.c_str(), SE_FILE_OBJECT, LABEL_SECURITY_INFORMATION, nullptr, nullptr, nullptr, sacl);
    LocalFree(sd);
    return e;
}
static const DWORD kReadMask = FILE_GENERIC_READ | FILE_GENERIC_EXECUTE;
static const DWORD kWriteMask = FILE_GENERIC_READ | FILE_GENERIC_WRITE | FILE_GENERIC_EXECUTE | DELETE | FILE_DELETE_CHILD;

// Walks a granted tree once (no reparse point is followed) to count entries and find the reparse points inside.
static void walk_tree(const std::wstring& dir, size_t& entries, std::vector<std::wstring>& reparse, size_t limit) {
    std::vector<std::wstring> stack{dir};
    while (!stack.empty() && entries < limit) {
        std::wstring d = stack.back(); stack.pop_back();
        WIN32_FIND_DATAW fd;
        HANDLE f = FindFirstFileExW((d + L"\\*").c_str(), FindExInfoBasic, &fd, FindExSearchNameMatch, nullptr, FIND_FIRST_EX_LARGE_FETCH);
        if (f == INVALID_HANDLE_VALUE) continue;
        do {
            if (!wcscmp(fd.cFileName, L".") || !wcscmp(fd.cFileName, L"..")) continue;
            entries++;
            std::wstring p = d + L"\\" + fd.cFileName;
            if (fd.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) { if (reparse.size() < 64) reparse.push_back(p); }
            else if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) stack.push_back(p);
        } while (entries < limit && FindNextFileW(f, &fd));
        FindClose(f);
    }
}
// The size of a tree in bytes; no reparse point is followed.
static uint64_t tree_bytes(const std::wstring& dir, bool exact) {
    uint64_t n = 0;
    if (dir.empty()) return 0;
    std::vector<std::wstring> stack{dir};
    while (!stack.empty()) {
        std::wstring d = stack.back(); stack.pop_back();
        WIN32_FIND_DATAW fd;
        HANDLE f = FindFirstFileExW((d + L"\\*").c_str(), FindExInfoBasic, &fd, FindExSearchNameMatch, nullptr, FIND_FIRST_EX_LARGE_FETCH);
        if (f == INVALID_HANDLE_VALUE) continue;
        do {
            if (!wcscmp(fd.cFileName, L".") || !wcscmp(fd.cFileName, L"..") || (fd.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) continue;
            if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) stack.push_back(d + L"\\" + fd.cFileName);
            else {
                uint64_t z = ((uint64_t)fd.nFileSizeHigh << 32) | fd.nFileSizeLow;
                if (exact) {                             // the directory entry of a file that is open for writing lags behind
                    HANDLE h = CreateFileW((d + L"\\" + fd.cFileName).c_str(), FILE_READ_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                                           FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
                    LARGE_INTEGER a;
                    if (h != INVALID_HANDLE_VALUE) { if (GetFileSizeEx(h, &a)) z = std::max(z, (uint64_t)a.QuadPart); CloseHandle(h); }
                }
                n += z;
            }
        } while (FindNextFileW(f, &fd));
        FindClose(f);
    }
    return n;
}
static uint64_t free_bytes(const std::wstring& dir) {
    ULARGE_INTEGER f{};
    return GetDiskFreeSpaceExW(dir.c_str(), &f, nullptr, nullptr) ? f.QuadPart : 0;
}
// Deletes a tree without ever following a reparse point (a link is removed, never its target).
static void delete_tree(const std::wstring& dir) {
    WIN32_FIND_DATAW fd;
    HANDLE f = FindFirstFileExW((dir + L"\\*").c_str(), FindExInfoBasic, &fd, FindExSearchNameMatch, nullptr, 0);
    if (f != INVALID_HANDLE_VALUE) {
        do {
            if (!wcscmp(fd.cFileName, L".") || !wcscmp(fd.cFileName, L"..")) continue;
            std::wstring p = dir + L"\\" + fd.cFileName;
            if (fd.dwFileAttributes & FILE_ATTRIBUTE_READONLY) SetFileAttributesW(p.c_str(), fd.dwFileAttributes & ~FILE_ATTRIBUTE_READONLY);
            if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
                if (fd.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) RemoveDirectoryW(p.c_str());
                else delete_tree(p);
            } else DeleteFileW(p.c_str());
        } while (FindNextFileW(f, &fd));
        FindClose(f);
    }
    RemoveDirectoryW(dir.c_str());
}

// the restricting SID of the fallback token for the runtime grants (restricted tokens refuse capability SIDs); fixed
static PSID runtime_fb_sid() {
    static PSID sid = [] {
        PSID r = nullptr;
        ConvertStringSidToSidW(L"S-1-5-21-3792861745-1123448821-2875004390-1801", &r);
        return r;
    }();
    return sid;
}
// %LOCALAPPDATA%\Packages\<name>: the folder CreateAppContainerProfile made ("" if absent)
static std::wstring profile_folder(const std::wstring& name) {
    std::wstring la = env_w(L"LOCALAPPDATA");
    if (la.empty()) return L"";
    std::wstring p = la + L"\\Packages\\" + name;
    DWORD a = GetFileAttributesW(p.c_str());
    return (a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY)) ? p : L"";
}
// removes every entry of the package SID in its profile tree, then gives it read access only
static DWORD make_profile_read_only(const std::wstring& pf, PSID sid) {
    std::vector<std::wstring> dirs{pf};
    for (size_t i = 0; i < dirs.size() && dirs.size() < 4096; i++) {
        WIN32_FIND_DATAW fd;
        HANDLE f = FindFirstFileExW((dirs[i] + L"\\*").c_str(), FindExInfoBasic, &fd, FindExSearchNameMatch, nullptr, 0);
        if (f == INVALID_HANDLE_VALUE) continue;
        do {
            if (!wcscmp(fd.cFileName, L".") || !wcscmp(fd.cFileName, L"..")) continue;
            if ((fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) && !(fd.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT))
                dirs.push_back(dirs[i] + L"\\" + fd.cFileName);
        } while (FindNextFileW(f, &fd));
        FindClose(f);
    }
    AclLock lk;
    if (!lk.ok) return ERROR_TIMEOUT;
    for (size_t i = dirs.size(); i-- > 0;) {
        DWORD e = acl_edit(dirs[i], sid, 0, false);
        if (e != ERROR_SUCCESS) return e;
    }
    return acl_edit(pf, sid, kReadMask, true);
}

// ------------------------------------------------------------------------------------------------ grant policy
struct Policy {
    std::vector<std::wstring> allow;                         // final paths
    std::vector<std::pair<std::wstring, std::string>> no_contain;   // a grant may neither be nor contain these
    std::vector<std::pair<std::wstring, std::string>> no_inside;    // a grant may not be inside these
    std::wstring appdata, interp1, interp2;                  // profile\AppData; LOCALAPPDATA\Programs, LOCALAPPDATA\Python
    std::vector<std::wstring> creds;                         // credential folders of the profile
};
static std::wstring self_dir() {
    wchar_t b[4096];
    DWORD n = GetModuleFileNameW(nullptr, b, 4096);
    std::wstring p(b, n);
    size_t k = p.find_last_of(L"\\/");
    return final_or_same(k == std::wstring::npos ? p : p.substr(0, k));
}
static Policy make_policy(const std::vector<std::wstring>& allow_in, const std::vector<std::wstring>& deny_in,
                          const std::wstring& state_dir, const std::wstring& scratch_base) {
    Policy P;
    for (auto& a : allow_in) { std::wstring f; std::string why; if (final_dir(a, f, why)) P.allow.push_back(f); }
    wchar_t wd[MAX_PATH] = {};
    GetSystemWindowsDirectoryW(wd, MAX_PATH);
    std::wstring windows = final_or_same(wd);
    std::wstring profile = final_or_same(env_w(L"USERPROFILE"));
    std::wstring users;
    if (!profile.empty()) { size_t k = profile.find_last_of(L'\\'); if (k != std::wstring::npos) users = profile.substr(0, k); }
    auto add_both = [&](const std::wstring& p, const char* name) {
        if (p.empty()) return;
        P.no_contain.push_back({p, name});
        P.no_inside.push_back({p, name});
    };
    if (!profile.empty()) P.no_contain.push_back({profile, "user_profile"});
    if (users.size() > 3) P.no_contain.push_back({users, "users_folder"});
    add_both(windows, "system_folder");
    add_both(final_or_same(env_w(L"ProgramFiles")), "program_files");
    add_both(final_or_same(env_w(L"ProgramW6432")), "program_files");
    add_both(final_or_same(env_w(L"ProgramFiles(x86)")), "program_files");
    add_both(final_or_same(env_w(L"ProgramData")), "program_data");
    add_both(self_dir(), "engine_folder");
    add_both(final_or_same(state_dir), "sandbox_state");
    add_both(final_or_same(scratch_base), "scratch_base");
    for (auto& d : deny_in) add_both(final_or_same(d), "engine_folder");
    if (!profile.empty()) {
        P.appdata = profile + L"\\AppData";
        std::wstring la = final_or_same(env_w(L"LOCALAPPDATA"));
        if (la.empty()) la = P.appdata + L"\\Local";
        P.interp1 = la + L"\\Programs";
        P.interp2 = la + L"\\Python";
        for (const wchar_t* c : {L".ssh", L".aws", L".azure", L".gnupg", L".kube", L".docker", L".config", L".git-credentials",
                                 L"OneDrive", L"NTUSER.DAT"})
            P.creds.push_back(profile + L"\\" + c);
    }
    return P;
}
// "" if the (final) folder may be granted, else the reason. Forbidden places are compared by name and by identity (volume
// and file index): a drive mounted twice gives one folder two final paths. The allow list is compared by name only.
static std::string check_grant(const Policy& P, const std::wstring& f) {
    if (f.size() <= 3) return "drive_root";
    const nc::winpath::FileId fid = nc::winpath::file_id(f);
    const std::vector<nc::winpath::FileId> above = nc::winpath::chain(f);
    auto is_inside = [&](const std::wstring& child, const std::wstring& parent) {
        if (::is_inside(child, parent)) return true;
        if (child == f) return nc::winpath::same_or_inside(above, nc::winpath::file_id(parent));
        return nc::winpath::same_or_inside(nc::winpath::chain(child), fid);
    };
    for (auto& [p, name] : P.no_contain) if (is_inside(p, f)) return "contains_" + name;
    for (auto& [p, name] : P.no_inside) if (is_inside(f, p)) return "inside_" + name;
    if (!P.appdata.empty() && is_inside(f, P.appdata) && !is_inside(f, P.interp1) && !is_inside(f, P.interp2)) return "inside_appdata";
    for (auto& c : P.creds) if (is_inside(f, c) || is_inside(c, f)) return "credentials_folder";
    bool allowed = false;
    for (auto& a : P.allow) if (::is_inside(f, a)) allowed = true;
    if (!allowed) return "outside_allow_list";
    return "";
}

// ------------------------------------------------------------------------------------------------ journal (stale grants)
// state\grants-<pid>-<start>.txt, written BEFORE the first entry is added:
//   pid N / start N / sid S-1-.. / grant <path> ... / scratch <path> / keep 0|1
static uint64_t process_start(HANDLE h) {
    FILETIME c, e, k, u;
    if (!GetProcessTimes(h, &c, &e, &k, &u)) return 0;
    return ((uint64_t)c.dwHighDateTime << 32) | c.dwLowDateTime;
}
static bool process_alive(DWORD pid, uint64_t start) {
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
    if (!h) return GetLastError() == ERROR_ACCESS_DENIED;   // exists but not ours: treat as alive (never touch it)
    DWORD code = 0;
    bool alive = GetExitCodeProcess(h, &code) && code == STILL_ACTIVE && process_start(h) == start;
    CloseHandle(h);
    return alive;
}
struct Journal {
    std::wstring file;
    DWORD pid = 0;
    uint64_t start = 0;
    std::vector<std::string> sids;
    std::vector<std::wstring> grants;
    std::wstring scratch, profile;
    bool keep = false;
    std::string text() const {
        std::string s = "pid " + std::to_string(pid) + "\nstart " + std::to_string(start) + "\n";
        for (auto& x : sids) s += "sid " + x + "\n";
        if (!profile.empty()) s += "profile " + w2u(profile) + "\n";
        for (auto& g : grants) s += "grant " + w2u(g) + "\n";
        if (!scratch.empty()) s += "scratch " + w2u(scratch) + "\n";
        s += std::string("keep ") + (keep ? "1" : "0") + "\n";
        return s;
    }
    bool parse(const std::string& t) {
        size_t i = 0;
        while (i < t.size()) {
            size_t e = t.find('\n', i);
            if (e == std::string::npos) e = t.size();
            std::string l = t.substr(i, e - i);
            i = e + 1;
            size_t sp = l.find(' ');
            if (sp == std::string::npos) continue;
            std::string k = l.substr(0, sp), v = l.substr(sp + 1);
            if (k == "pid") pid = (DWORD)strtoul(v.c_str(), nullptr, 10);
            else if (k == "start") start = strtoull(v.c_str(), nullptr, 10);
            else if (k == "sid") sids.push_back(v);
            else if (k == "grant") grants.push_back(u2w(v));
            else if (k == "scratch") scratch = u2w(v);
            else if (k == "profile") profile = u2w(v);
            else if (k == "keep") keep = v == "1";
        }
        return pid && !sids.empty();
    }
};
// removes the entries of brokers that died; returns the number of journals cleaned
static int cleanup_stale(const std::wstring& state_dir, std::string* report) {
    int n = 0;
    if (state_dir.empty()) return 0;
    WIN32_FIND_DATAW fd;
    HANDLE f = FindFirstFileW((state_dir + L"\\grants-*.txt").c_str(), &fd);
    if (f == INVALID_HANDLE_VALUE) return 0;
    std::vector<std::wstring> files;
    do files.push_back(state_dir + L"\\" + fd.cFileName); while (FindNextFileW(f, &fd));
    FindClose(f);
    for (auto& file : files) {
        std::string t;
        Journal j;
        if (!read_all_file(file, t) || !j.parse(t)) continue;
        if (j.pid == GetCurrentProcessId() || process_alive(j.pid, j.start)) continue;
        std::vector<PSID> sids;
        for (auto& s : j.sids) { PSID p = nullptr; if (ConvertStringSidToSidW(u2w(s).c_str(), &p)) sids.push_back(p); }
        bool all = sids.size() == j.sids.size();
        {
            AclLock lk;
            if (!lk.ok) { for (PSID p : sids) LocalFree(p); continue; }
            for (auto& g : j.grants)
                for (PSID p : sids) {
                    DWORD e = acl_edit(g, p, 0, false);
                    if (e != ERROR_SUCCESS && e != ERROR_FILE_NOT_FOUND && e != ERROR_PATH_NOT_FOUND) all = false;
                }
            if (!j.scratch.empty()) {
                if (j.keep) { for (PSID p : sids) acl_edit(j.scratch, p, 0, false); }
                else delete_tree(j.scratch);
            }
        }
        for (PSID p : sids) LocalFree(p);
        if (j.profile.compare(0, 16, L"ChonkStream.Sbx.") == 0) delete_profile(j.profile);
        if (all) { DeleteFileW(file.c_str()); n++; }
        for (auto& s : j.sids) { if (report) *report += (report->empty() ? "" : ",") + json_str(s); }
    }
    return n;
}
static std::wstring default_state_dir() {
    std::wstring la = env_w(L"LOCALAPPDATA");
    if (la.empty()) return L"";
    return la + L"\\ChonkStream\\sandbox";
}
static bool ensure_dir(const std::wstring& d) {
    if (d.empty()) return false;
    if (CreateDirectoryW(d.c_str(), nullptr) || GetLastError() == ERROR_ALREADY_EXISTS) return true;
    size_t k = d.find_last_of(L'\\');
    if (k == std::wstring::npos || k < 3) return false;
    if (!ensure_dir(d.substr(0, k))) return false;
    return CreateDirectoryW(d.c_str(), nullptr) || GetLastError() == ERROR_ALREADY_EXISTS;
}

// ------------------------------------------------------------------------------------------------ command line
static std::wstring quote_arg(const std::wstring& a) {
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

struct Opts {
    int level = 0;
    std::vector<std::wstring> grants, allow, deny, path_add;
    std::vector<std::pair<std::wstring, std::wstring>> env;
    std::wstring scratch_base, state_dir, log, proxy, call_id, exe;
    std::vector<std::wstring> args;
    uint64_t mem_mb = 1024, cpu_s = 30, wall_s = 30, procs = 16, out_max = 1 << 20;
    std::string fallback = "no";                             // no | auto | only
    std::wstring stdin_file;
    std::vector<std::wstring> empty_dirs;                    // empty folders made in the scratch folder
    bool stdin_fwd = false, keep_scratch = false, log_args = false;
    bool stream = false;                                     // the command uses this program's own standard handles
                                                             // (a long-lived server); the result goes to stderr
    bool scratch_ready = false;                              // the scratch folder exists already (the engine filled it)
    std::wstring cwd;                                        // a folder of the scratch folder: current directory of the command
    uint64_t disk_mb = 0;                                    // limit on what the call may add to the disk (0 = none)
    int test_hold_ms = 0;                                    // tests only: sleep after the grants (crash simulation)
};
static void usage() {
    fputs(
        "nc-sandbox " NC_SANDBOX_VERSION " - starts one command in a job object inside an AppContainer.\n"
        "  nc-sandbox run [options] -- <absolute path of the program> [arguments...]\n"
        "    --level 0|1|2        0 read the grants only, no network; 1 + write the scratch folder; 2 + network\n"
        "    --grant DIR          read-only access to DIR for this call (repeat); resolved, checked against --allow-root\n"
        "    --allow-root DIR     grants must be inside one of these (repeat; no allow-root = no grant possible)\n"
        "    --deny-root DIR      folders never granted, nor any folder containing them (engine and data folders)\n"
        "    --scratch-base DIR   required: the scratch folder is DIR\\<call id> (current directory of the command)\n"
        "    --state-dir DIR      journal of the grants (default %LOCALAPPDATA%\\ChonkStream\\sandbox)\n"
        "    --log FILE           one JSON line per call is appended to FILE\n"
        "    --proxy HOST:PORT    level 2: HTTP_PROXY, HTTPS_PROXY, ALL_PROXY (and lower-case) point there\n"
        "    --mem-mb N (1024) --cpu-s N (30, user-mode CPU time) --wall-s N (30) --procs N (16)\n"
        "                         (times: at most one year, for long-lived servers)\n"
        "    --out-max BYTES (1048576, for stdout and for stderr)\n"
        "    --path-add DIR       appended to the PATH of the command (it must be readable to it: grant or runtime grant)\n"
        "    --env NAME=VALUE     extra variable (not PATH, SystemRoot, TEMP, TMP, the proxy variables)\n"
        "    --env-pass NAME      extra variable whose value is this program's own variable NC_SBX_ENV_<NAME>: a key or a\n"
        "                         password is not visible on a command line\n"
        "    --proxy-pass         as --proxy, with the value of this program's own variable NC_SBX_PROXY\n"
        "    --fallback no|auto|only   no (default): AppContainer or refuse; auto: restricted low-integrity token when\n"
        "                         the AppContainer cannot be set up or the command fails to start in it; only: that token\n"
        "                         (the token gives NO network isolation: see the JSON field network)\n"
        "    --stdin-file NAME    write this program's standard input (at most 16 MB) to the file NAME of the scratch folder\n"
        "                         before the command starts; the command itself reads end of file\n"
        "    --empty-dir NAME     an empty folder NAME ([A-Za-z0-9_-]{1,40}) in the scratch folder (repeat), made before the\n"
        "                         command starts, with the same access as the scratch folder and deleted with it\n"
        "    --scratch-ready      the folder DIR\\<call id> of --scratch-base exists already, with files for the command: it is\n"
        "                         used as the scratch folder (a plain folder, not a link) and deleted or kept like a new one\n"
        "    --cwd NAME           the current directory of the command is the folder NAME ([A-Za-z0-9_-]{1,40}) of the scratch folder\n"
        "    --disk-mb N          the call is ended when its scratch folder and its profile folder have grown by more than N MB\n"
        "    --stdin              forward this program's standard input to the command (else it reads end of file)\n"
        "    --stream             the command gets this program's own stdin, stdout and stderr (a long-lived server\n"
        "                         speaking on its pipes, such as an MCP server); no output cap; the JSON result is\n"
        "                         written to stderr at the end instead of stdout\n"
        "    --keep-scratch       keep the scratch folder (its path is in the result); default: deleted\n"
        "    --call-id ID         [A-Za-z0-9_-]{1,40}; default random\n"
        "    --log-args           also log the arguments (default: their count and a hash only)\n"
        "  nc-sandbox cleanup [--state-dir DIR]   remove the grants left by a broker that died\n"
        "  nc-sandbox runtime-grant DIR --allow-root R [--deny-root D] [--state-dir DIR]   persistent read-only grant of\n"
        "                         an interpreter folder to every sandboxed command (same checks as --grant)\n"
        "  nc-sandbox runtime-revoke DIR | runtime-list   [--state-dir DIR]\n"
        "  nc-sandbox version\n",
        stdout);
}
static bool valid_id(const std::wstring& s) {
    if (s.empty() || s.size() > 40) return false;
    for (wchar_t c : s) if (!(iswalnum(c) || c == L'-' || c == L'_')) return false;
    return true;
}
static bool parse_u64(const wchar_t* s, uint64_t& v, uint64_t lo, uint64_t hi) {
    wchar_t* e = nullptr;
    unsigned long long x = wcstoull(s, &e, 10);
    if (!e || *e || x < lo || x > hi) return false;
    v = x;
    return true;
}

// ------------------------------------------------------------------------------------------------ result
struct Result {
    std::string refused_reason;                              // non-empty: nothing ran
    std::vector<std::pair<std::wstring, std::string>> denied;   // grants refused (path, reason)
    std::vector<std::wstring> granted;
    std::vector<std::string> limits_hit;
    std::string isolation, ac_error, exit_reason = "exited", network, proxy_note;
    DWORD exit_code = 0;
    std::string out, err;
    uint64_t out_bytes = 0, err_bytes = 0;
    bool out_trunc = false, err_trunc = false;
    std::wstring scratch;
    uint64_t duration_ms = 0, peak_mem = 0;
    size_t tree_entries = 0;
    std::vector<std::wstring> reparse;
    int stale_cleaned = 0;
    std::string internal;
};

struct Reader {
    HANDLE h = nullptr;
    std::string data;
    uint64_t total = 0, cap = 0;
    std::thread t;
    void start() {
        t = std::thread([this] {
            char buf[16384];
            DWORD n = 0;
            while (ReadFile(h, buf, sizeof buf, &n, nullptr) && n) {
                total += n;
                if (data.size() < cap) data.append(buf, (size_t)std::min<uint64_t>(n, cap - data.size()));
            }
        });
    }
};

static std::wstring build_env(const Opts& o, const std::wstring& scratch, bool lowbox) {
    std::vector<std::wstring> v;
    wchar_t wd[MAX_PATH] = {};
    GetSystemWindowsDirectoryW(wd, MAX_PATH);
    std::wstring win = wd;
    std::wstring sys = win + L"\\System32";
    std::wstring path = sys + L";" + win + L";" + sys + L"\\Wbem;" + sys + L"\\WindowsPowerShell\\v1.0";
    for (auto& p : o.path_add) path += L";" + p;
    v.push_back(L"SystemRoot=" + win);
    v.push_back(L"windir=" + win);
    v.push_back(L"SystemDrive=" + win.substr(0, 2));
    v.push_back(L"ComSpec=" + sys + L"\\cmd.exe");
    v.push_back(L"PATHEXT=.COM;.EXE;.BAT;.CMD");
    v.push_back(L"PATH=" + path);
    v.push_back(L"TEMP=" + scratch);
    v.push_back(L"TMP=" + scratch);
    v.push_back(L"OS=Windows_NT");
    v.push_back(L"PROCESSOR_ARCHITECTURE=AMD64");
    SYSTEM_INFO si; GetNativeSystemInfo(&si);
    v.push_back(L"NUMBER_OF_PROCESSORS=" + std::to_wstring(si.dwNumberOfProcessors));
    v.push_back(L"PYTHONDONTWRITEBYTECODE=1");
    v.push_back(L"PYTHONNOUSERSITE=1");
    v.push_back(L"PYTHONIOENCODING=utf-8");
    v.push_back(L"PSModulePath=" + sys + L"\\WindowsPowerShell\\v1.0\\Modules");
    if (lowbox) v.push_back(L"LOCALAPPDATA=" + env_w(L"LOCALAPPDATA"));   // CreateProcess rewrites it (and TEMP, TMP) to the profile's AC folder
    v.push_back(L"NC_SANDBOX_LEVEL=" + std::to_wstring(o.level));
    v.push_back(std::wstring(L"NC_SANDBOX_ISOLATION=") + (lowbox ? L"appcontainer" : L"restricted_token"));
    if (o.level == 2 && !o.proxy.empty()) {
        std::wstring u = L"http://" + o.proxy;
        for (const wchar_t* n : {L"HTTP_PROXY", L"HTTPS_PROXY", L"ALL_PROXY", L"http_proxy", L"https_proxy", L"all_proxy"}) v.push_back(std::wstring(n) + L"=" + u);
        v.push_back(L"NO_PROXY=");
        v.push_back(L"no_proxy=");
    }
    for (auto& [k, val] : o.env) v.push_back(k + L"=" + val);
    std::sort(v.begin(), v.end(), [](const std::wstring& a, const std::wstring& b) {
        std::wstring ka = a.substr(0, a.find(L'=')), kb = b.substr(0, b.find(L'='));
        return _wcsicmp(ka.c_str(), kb.c_str()) < 0;
    });
    std::wstring blk;
    for (auto& s : v) { blk += s; blk.push_back(L'\0'); }
    blk.push_back(L'\0');
    return blk;
}

static PSID well_known(WELL_KNOWN_SID_TYPE t) {
    DWORD n = SECURITY_MAX_SID_SIZE;
    PSID s = (PSID)LocalAlloc(LPTR, n);
    if (!CreateWellKnownSid(t, nullptr, s, &n)) { LocalFree(s); return nullptr; }
    return s;
}

// The fallback token: the user's token restricted (every privilege but bypass-traverse removed; restricting SIDs =
// the call identity, the runtime capability, ALL APPLICATION PACKAGES and the logon SID, so an object is opened only
// if its DACL also grants one of those), at low integrity (no write to anything not labelled low), with a default DACL
// for those SIDs.
static HANDLE make_fallback_token(PSID call_sid, std::string& why) {
    HANDLE tok = nullptr, rt = nullptr;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_DUPLICATE | TOKEN_QUERY | TOKEN_ASSIGN_PRIMARY | TOKEN_ADJUST_DEFAULT, &tok)) {
        why = "open_token_" + std::to_string(GetLastError());
        return nullptr;
    }
    std::vector<BYTE> gb(4096); DWORD n = 0;
    PSID logon = nullptr, user = nullptr;
    std::vector<BYTE> ub(512);
    if (GetTokenInformation(tok, TokenUser, ub.data(), (DWORD)ub.size(), &n)) user = ((TOKEN_USER*)ub.data())->User.Sid;
    if (!GetTokenInformation(tok, TokenGroups, gb.data(), (DWORD)gb.size(), &n)) {
        gb.resize(n);
        GetTokenInformation(tok, TokenGroups, gb.data(), (DWORD)gb.size(), &n);
    }
    TOKEN_GROUPS* tg = (TOKEN_GROUPS*)gb.data();
    for (DWORD i = 0; i < tg->GroupCount; i++) if (tg->Groups[i].Attributes & SE_GROUP_LOGON_ID) logon = tg->Groups[i].Sid;
    PSID users = well_known(WinBuiltinUsersSid), restricted = well_known(WinRestrictedCodeSid), everyone = well_known(WinWorldSid);
    std::vector<SID_AND_ATTRIBUTES> rs;
    rs.push_back({call_sid, 0});
    if (runtime_fb_sid()) rs.push_back({runtime_fb_sid(), 0});
    if (users) rs.push_back({users, 0});              // system files and folders (they grant BUILTIN\Users)
    if (restricted) rs.push_back({restricted, 0});    // objects that grant RESTRICTED (registry, some system objects)
    if (logon) rs.push_back({logon, 0});              // the window station and desktop
    if (everyone) rs.push_back({everyone, 0});        // needed by the DLL start-up of most programs (objects granting Everyone)
    BOOL ok = CreateRestrictedToken(tok, DISABLE_MAX_PRIVILEGE, 0, nullptr, 0, nullptr, (DWORD)rs.size(), rs.data(), &rt);
    if (!ok) { why = "create_restricted_token_" + std::to_string(GetLastError()); rt = nullptr; }
    if (rt) {
        PSID low = nullptr;
        ConvertStringSidToSidW(L"S-1-16-4096", &low);
        TOKEN_MANDATORY_LABEL ml{};
        ml.Label.Sid = low;
        ml.Label.Attributes = SE_GROUP_INTEGRITY;
        if (!SetTokenInformation(rt, TokenIntegrityLevel, &ml, sizeof ml + GetLengthSid(low))) {
            why = "set_integrity_" + std::to_string(GetLastError());
            CloseHandle(rt); rt = nullptr;
        }
        LocalFree(low);
    }
    if (rt) {
        PSID sys = well_known(WinLocalSystemSid);
        EXPLICIT_ACCESS_W ea[4]{};
        PSID who[4] = {user, call_sid, logon, sys};
        int k = 0;
        for (PSID s : who) {
            if (!s) continue;
            ea[k].grfAccessPermissions = GENERIC_ALL;
            ea[k].grfAccessMode = GRANT_ACCESS;
            ea[k].Trustee.TrusteeForm = TRUSTEE_IS_SID;
            ea[k].Trustee.ptstrName = (LPWSTR)s;
            k++;
        }
        PACL dacl = nullptr;
        if (SetEntriesInAclW(k, ea, nullptr, &dacl) == ERROR_SUCCESS) {
            TOKEN_DEFAULT_DACL dd{dacl};
            if (!SetTokenInformation(rt, TokenDefaultDacl, &dd, sizeof dd)) { why = "default_dacl_" + std::to_string(GetLastError()); CloseHandle(rt); rt = nullptr; }
            LocalFree(dacl);
        } else { why = "default_dacl"; CloseHandle(rt); rt = nullptr; }
        if (sys) LocalFree(sys);
    }
    if (users) LocalFree(users);
    if (restricted) LocalFree(restricted);
    if (everyone) LocalFree(everyone);
    CloseHandle(tok);
    return rt;
}

struct Child {
    HANDLE process = nullptr, thread = nullptr;
    DWORD pid = 0;
};
// Creates the process suspended, already inside the job, with only the three pipe ends inherited.
static bool create_child(const Opts& o, bool lowbox, PSID call_sid, HANDLE job, HANDLE in_r, HANDLE out_w, HANDLE err_w,
                         const std::wstring& scratch, Child& c, std::string& why) {
    std::vector<SID_AND_ATTRIBUTES> caps;
    PSID inet = nullptr;
    if (o.level == 2) {
        ConvertStringSidToSidW(L"S-1-15-3-1", &inet);        // internetClient (outbound to the internet, no loopback, no LAN)
        if (inet) caps.push_back({inet, SE_GROUP_ENABLED});
    }
    if (runtime_sid()) caps.push_back({runtime_sid(), SE_GROUP_ENABLED});
    SECURITY_CAPABILITIES sc{};
    sc.AppContainerSid = call_sid;
    sc.Capabilities = caps.empty() ? nullptr : caps.data();
    sc.CapabilityCount = (DWORD)caps.size();
    HANDLE inherit[3] = {in_r, out_w, err_w};
    SIZE_T sz = 0;
    int nattr = 2 + (lowbox ? 1 : 0);
    InitializeProcThreadAttributeList(nullptr, nattr, 0, &sz);
    std::vector<BYTE> al(sz);
    auto attrs = (LPPROC_THREAD_ATTRIBUTE_LIST)al.data();
    bool ok = InitializeProcThreadAttributeList(attrs, nattr, 0, &sz) &&
              UpdateProcThreadAttribute(attrs, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherit, sizeof inherit, nullptr, nullptr) &&
              UpdateProcThreadAttribute(attrs, 0, PROC_THREAD_ATTRIBUTE_JOB_LIST, &job, sizeof job, nullptr, nullptr);
    if (ok && lowbox) ok = UpdateProcThreadAttribute(attrs, 0, PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES, &sc, sizeof sc, nullptr, nullptr);
    if (!ok) { why = "attributes_" + std::to_string(GetLastError()); if (inet) LocalFree(inet); return false; }
    STARTUPINFOEXW si{};
    si.StartupInfo.cb = sizeof si;
    si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    si.StartupInfo.hStdInput = in_r;
    si.StartupInfo.hStdOutput = out_w;
    si.StartupInfo.hStdError = err_w;
    si.lpAttributeList = attrs;
    std::wstring cmd = quote_arg(o.exe);
    for (auto& a : o.args) cmd += L" " + quote_arg(a);
    std::wstring envb = build_env(o, scratch, lowbox);
    const std::wstring cwd = o.cwd.empty() ? scratch : scratch + L"\\" + o.cwd;
    PROCESS_INFORMATION pi{};
    DWORD flags = EXTENDED_STARTUPINFO_PRESENT | CREATE_SUSPENDED | CREATE_UNICODE_ENVIRONMENT | CREATE_NO_WINDOW;
    BOOL r;
    if (lowbox) {
        r = CreateProcessW(o.exe.c_str(), cmd.data(), nullptr, nullptr, TRUE, flags, (LPVOID)envb.data(), cwd.c_str(),
                           &si.StartupInfo, &pi);
    } else {
        std::string tw;
        HANDLE tok = make_fallback_token(call_sid, tw);
        if (!tok) { why = "fallback_token:" + tw; DeleteProcThreadAttributeList(attrs); if (inet) LocalFree(inet); return false; }
        r = CreateProcessAsUserW(tok, o.exe.c_str(), cmd.data(), nullptr, nullptr, TRUE, flags, (LPVOID)envb.data(),
                                 cwd.c_str(), &si.StartupInfo, &pi);
        CloseHandle(tok);
    }
    DWORD e = GetLastError();
    DeleteProcThreadAttributeList(attrs);
    if (inet) LocalFree(inet);
    if (!r) { why = "create_process_" + std::to_string(e); return false; }
    c.process = pi.hProcess; c.thread = pi.hThread; c.pid = pi.dwProcessId;
    return true;
}

// ------------------------------------------------------------------------------------------------ run
static int run_call(Opts& o, Result& R) {
    ULONGLONG t0 = GetTickCount64();
    if (o.call_id.empty()) o.call_id = u2w(random_hex(8));
    if (o.state_dir.empty()) o.state_dir = default_state_dir();
    if (!ensure_dir(o.state_dir)) { R.refused_reason = "state_dir_unavailable"; return 2; }
    o.state_dir = final_or_same(o.state_dir);
    R.stale_cleaned = cleanup_stale(o.state_dir, nullptr);
    if (o.exe.size() < 3 || o.exe[1] != L':' || GetFileAttributesW(o.exe.c_str()) == INVALID_FILE_ATTRIBUTES) {
        R.refused_reason = "program_not_found_or_not_absolute";
        return 2;
    }
    if (o.scratch_base.empty() || !ensure_dir(o.scratch_base)) { R.refused_reason = "scratch_base_unavailable"; return 2; }
    o.scratch_base = final_or_same(o.scratch_base);
    if (o.level == 2 && o.proxy.empty()) { /* allowed: network without a proxy; reported */ }

    // 1. grant checks (all of them before anything is changed: one refused grant refuses the call)
    Policy P = make_policy(o.allow, o.deny, o.state_dir, o.scratch_base);
    std::vector<std::wstring> finals;
    for (auto& g : o.grants) {
        std::wstring f; std::string why;
        if (!final_dir(g, f, why)) { R.denied.push_back({g, why}); continue; }
        std::string r = check_grant(P, f);
        if (!r.empty()) { R.denied.push_back({g, r}); continue; }
        bool dup = false;
        for (auto& x : finals) if (lc(x) == lc(f)) dup = true;
        if (!dup) finals.push_back(f);
    }
    for (auto& p : o.path_add) {                              // PATH entries must not point into a forbidden folder
        std::wstring f; std::string why;
        if (!final_dir(p, f, why)) { R.denied.push_back({p, "path_add_" + why}); continue; }
        bool ok = false;
        for (auto& x : finals) if (is_inside(f, x)) ok = true;
        wchar_t wd[MAX_PATH] = {}; GetSystemWindowsDirectoryW(wd, MAX_PATH);
        if (is_inside(f, final_or_same(wd))) ok = true;
        if (!ok) {
            std::string t; read_all_file(o.state_dir + L"\\runtime.txt", t);
            size_t i = 0;
            while (i < t.size()) { size_t e = t.find('\n', i); if (e == std::string::npos) e = t.size(); std::wstring rp = u2w(t.substr(i, e - i)); if (!rp.empty() && is_inside(f, rp)) ok = true; i = e + 1; }
        }
        if (!ok) R.denied.push_back({p, "path_add_not_granted"});
    }
    if (!R.denied.empty()) { R.refused_reason = "grant_refused"; return 2; }
    for (auto& f : finals) {
        size_t entries = 0;
        walk_tree(f, entries, R.reparse, 200000);
        R.tree_entries += entries;
        if (entries >= 200000) { R.denied.push_back({f, "too_many_entries"}); R.refused_reason = "grant_refused"; return 2; }
    }

    // 2. identities of the call: a fresh AppContainer package SID, and, when the fallback may be used, a fresh random
    //    SID that the restricted token carries as a restricting SID (restricted tokens refuse S-1-15-* SIDs)
    std::wstring ac_name = L"ChonkStream.Sbx." + o.call_id;
    PSID ac_sid = nullptr, fb_sid = nullptr;
    if (o.fallback != "only") {
        PFN_DeriveAC dac = p_derive_ac();
        if (!dac || FAILED(dac(ac_name.c_str(), &ac_sid))) { ac_sid = nullptr; R.ac_error = "derive_appcontainer_sid"; }
        if (!ac_sid && o.fallback == "no") { R.refused_reason = "appcontainer_unavailable"; return 2; }
    }
    if (o.fallback != "no") {
        std::string h = random_hex(16);
        std::wstring s = L"S-1-5-21";
        for (int i = 0; i < 4; i++) s += L"-" + std::to_wstring(strtoul(h.substr(i * 8, 8).c_str(), nullptr, 16));
        if (!ConvertStringSidToSidW(s.c_str(), &fb_sid)) fb_sid = nullptr;
    }
    if (!ac_sid && !fb_sid) { R.refused_reason = "no_identity"; return 2; }
    bool lowbox = ac_sid != nullptr;
    std::vector<PSID> sids;
    if (ac_sid) sids.push_back(ac_sid);
    if (fb_sid) sids.push_back(fb_sid);
    auto free_sid = [&] { if (ac_sid) FreeSid(ac_sid); if (fb_sid) LocalFree(fb_sid); ac_sid = fb_sid = nullptr; sids.clear(); };

    // 3. journal first, then the profile and the entries
    R.scratch = o.scratch_base + L"\\" + o.call_id;
    Journal J;
    HANDLE self = GetCurrentProcess();
    J.pid = GetCurrentProcessId(); J.start = process_start(self); J.grants = finals; J.scratch = R.scratch;
    for (PSID s : sids) J.sids.push_back(sid_str(s));
    J.keep = o.keep_scratch;
    J.profile = lowbox ? ac_name : L"";
    J.file = o.state_dir + L"\\grants-" + std::to_wstring(J.pid) + L"-" + std::to_wstring(J.start) + L".txt";
    if (!write_all_file(J.file, J.text())) { R.refused_reason = "journal_write_failed"; free_sid(); R.scratch.clear(); return 2; }
    // the per-call AppContainer profile (CreateProcess needs it); deleted after the call, or by the next start's cleanup
    bool profile_made = false;
    if (lowbox) {
        PFN_CreateACP cp = p_create_acp();
        PSID psid = nullptr;
        HRESULT hr = cp ? cp(ac_name.c_str(), ac_name.c_str(), L"ChonkStream tool sandbox call", nullptr, 0, &psid) : E_NOTIMPL;
        if (psid) FreeSid(psid);
        if (SUCCEEDED(hr)) profile_made = true;
        else {
            char hb[16]; snprintf(hb, sizeof hb, "%08lx", (unsigned long)hr);
            R.ac_error = std::string("create_profile_") + hb;
            if (!fb_sid) { R.refused_reason = "appcontainer_unavailable"; DeleteFileW(J.file.c_str()); free_sid(); R.scratch.clear(); return 2; }
            lowbox = false;
        }
    }
    if (profile_made && o.level == 0) {
        // level 0 writes nowhere: the container's own profile folder becomes read-only to it
        std::wstring pf = profile_folder(ac_name);
        if (pf.empty() || make_profile_read_only(pf, ac_sid) != ERROR_SUCCESS) {
            R.refused_reason = "profile_lockdown_failed"; delete_profile(ac_name); DeleteFileW(J.file.c_str()); free_sid(); R.scratch.clear(); return 2;
        }
    }
    const DWORD sat = o.scratch_ready ? GetFileAttributesW(R.scratch.c_str()) : INVALID_FILE_ATTRIBUTES;
    const bool there = sat != INVALID_FILE_ATTRIBUTES && (sat & FILE_ATTRIBUTE_DIRECTORY) && !(sat & FILE_ATTRIBUTE_REPARSE_POINT);
    if (o.scratch_ready ? !there : !CreateDirectoryW(R.scratch.c_str(), nullptr)) {
        R.refused_reason = "scratch_exists_or_failed"; if (profile_made) delete_profile(ac_name);
        DeleteFileW(J.file.c_str()); free_sid(); R.scratch.clear(); return 2;
    }
    auto undo = [&] {
        AclLock lk;
        for (auto& f : finals) for (PSID s : sids) acl_edit(f, s, 0, false);
        if (o.keep_scratch) { for (PSID s : sids) acl_edit(R.scratch, s, 0, false); }
        else delete_tree(R.scratch);
        if (profile_made) delete_profile(ac_name);
        DeleteFileW(J.file.c_str());
    };
    {
        AclLock lk;
        if (!lk.ok) { R.refused_reason = "acl_lock_timeout"; delete_tree(R.scratch); if (profile_made) delete_profile(ac_name); DeleteFileW(J.file.c_str()); free_sid(); R.scratch.clear(); return 2; }
        for (auto& f : finals) {
            DWORD e = ERROR_SUCCESS;
            for (PSID s : sids) if (e == ERROR_SUCCESS) e = acl_edit(f, s, kReadMask, true);
            R.granted.push_back(f);
            if (e != ERROR_SUCCESS) { R.denied.push_back({f, "cannot_set_acl_" + std::to_string(e)}); break; }
        }
        if (R.denied.empty()) {
            DWORD e = ERROR_SUCCESS;
            for (PSID s : sids) if (e == ERROR_SUCCESS) e = acl_edit(R.scratch, s, o.level >= 1 ? kWriteMask : kReadMask, true);
            if (e != ERROR_SUCCESS) R.denied.push_back({R.scratch, "cannot_set_acl_" + std::to_string(e)});
            else if (o.level >= 1 && (e = set_low_label(R.scratch)) != ERROR_SUCCESS) R.denied.push_back({R.scratch, "cannot_label_" + std::to_string(e)});
        }
    }
    if (!R.denied.empty()) {
        R.refused_reason = "grant_failed";
        undo();
        free_sid(); R.granted.clear(); R.scratch.clear();
        return 2;
    }
    if (!o.stdin_file.empty()) {                             // the script of the call, readable but not writable at level 0
        bool fok = o.stdin_file.size() <= 64 && !o.stream && !o.stdin_fwd && o.stdin_file[0] != L'.';
        for (wchar_t ch : o.stdin_file) fok = fok && (iswalnum(ch) || ch == L'.' || ch == L'_' || ch == L'-');
        HANDLE f = fok ? CreateFileW((R.scratch + L"\\" + o.stdin_file).c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr) : INVALID_HANDLE_VALUE;
        fok = f != INVALID_HANDLE_VALUE;
        HANDLE src = GetStdHandle(STD_INPUT_HANDLE);
        std::vector<char> buf(65536);
        DWORD n = 0, w = 0;
        uint64_t total = 0;
        while (fok && src && ReadFile(src, buf.data(), (DWORD)buf.size(), &n, nullptr) && n) {
            total += n;
            fok = total <= (16u << 20) && WriteFile(f, buf.data(), n, &w, nullptr) && w == n;
        }
        if (f != INVALID_HANDLE_VALUE) CloseHandle(f);
        if (!fok) {
            R.refused_reason = "stdin_file_failed";
            undo();
            free_sid(); R.granted.clear(); R.scratch.clear();
            return 2;
        }
    }
    for (auto& d : o.empty_dirs)                             // it inherits the entries of the scratch folder
        if (!CreateDirectoryW((R.scratch + L"\\" + d).c_str(), nullptr)) {
            R.refused_reason = "empty_dir_failed";
            undo();
            free_sid(); R.granted.clear(); R.scratch.clear();
            return 2;
        }
    if (o.test_hold_ms > 0) Sleep(o.test_hold_ms);           // tests: the broker is killed here to leave stale grants

    // 4. job object
    HANDLE job = CreateJobObjectW(nullptr, nullptr);
    HANDLE port = CreateIoCompletionPort(INVALID_HANDLE_VALUE, nullptr, 0, 1);
    bool jok = job && port;
    if (jok) {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION li{};
        li.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION |
                                              JOB_OBJECT_LIMIT_ACTIVE_PROCESS | JOB_OBJECT_LIMIT_JOB_MEMORY | JOB_OBJECT_LIMIT_JOB_TIME;
        li.BasicLimitInformation.ActiveProcessLimit = (DWORD)o.procs;
        li.BasicLimitInformation.PerJobUserTimeLimit.QuadPart = (LONGLONG)o.cpu_s * 10000000LL;
        li.JobMemoryLimit = (SIZE_T)(o.mem_mb << 20);
        jok = SetInformationJobObject(job, JobObjectExtendedLimitInformation, &li, sizeof li);
        JOBOBJECT_BASIC_UI_RESTRICTIONS ui{JOB_OBJECT_UILIMIT_ALL};
        jok = jok && SetInformationJobObject(job, JobObjectBasicUIRestrictions, &ui, sizeof ui);
        JOBOBJECT_ASSOCIATE_COMPLETION_PORT cp{job, port};
        jok = jok && SetInformationJobObject(job, JobObjectAssociateCompletionPortInformation, &cp, sizeof cp);
    }
    if (!jok) {
        R.refused_reason = "job_object_failed_" + std::to_string(GetLastError());
        undo(); if (job) CloseHandle(job); if (port) CloseHandle(port); free_sid(); R.granted.clear(); R.scratch.clear();
        return 2;
    }

    // 5. pipes and the process (AppContainer first; the fallback token only if allowed)
    SECURITY_ATTRIBUTES sa{sizeof sa, nullptr, TRUE};
    HANDLE in_r = nullptr, in_w = nullptr, out_r = nullptr, out_w = nullptr, err_r = nullptr, err_w = nullptr;
    if (o.stream) {
        // the command speaks on our own pipes: inheritable copies of the three standard handles
        HANDLE self_p = GetCurrentProcess();
        HANDLE* dst[3] = {&in_r, &out_w, &err_w};
        DWORD which[3] = {STD_INPUT_HANDLE, STD_OUTPUT_HANDLE, STD_ERROR_HANDLE};
        bool hok = true;
        for (int k = 0; k < 3; k++) {
            HANDLE h = GetStdHandle(which[k]);
            if (!h || h == INVALID_HANDLE_VALUE || !DuplicateHandle(self_p, h, self_p, dst[k], 0, TRUE, DUPLICATE_SAME_ACCESS)) hok = false;
        }
        if (!hok) {
            for (HANDLE* p : dst) if (*p) CloseHandle(*p);
            R.refused_reason = "stream_handles_unavailable";
            CloseHandle(job); CloseHandle(port); undo(); free_sid(); R.granted.clear(); R.scratch.clear();
            return 2;
        }
    } else {
        CreatePipe(&in_r, &in_w, &sa, 0); CreatePipe(&out_r, &out_w, &sa, 0); CreatePipe(&err_r, &err_w, &sa, 0);
        SetHandleInformation(in_w, HANDLE_FLAG_INHERIT, 0);
        SetHandleInformation(out_r, HANDLE_FLAG_INHERIT, 0);
        SetHandleInformation(err_r, HANDLE_FLAG_INHERIT, 0);
    }
    Child c;
    std::string why;
    bool started = create_child(o, lowbox, lowbox ? ac_sid : fb_sid, job, in_r, out_w, err_w, R.scratch, c, why);
    if (!started && lowbox && fb_sid) {
        R.ac_error = why;
        lowbox = false;
        started = create_child(o, false, fb_sid, job, in_r, out_w, err_w, R.scratch, c, why);
    }
    CloseHandle(in_r); CloseHandle(out_w); CloseHandle(err_w);
    if (!started) {
        R.refused_reason = lowbox ? "appcontainer_start_failed:" + why : "fallback_start_failed:" + why;
        if (in_w) CloseHandle(in_w);
        if (out_r) CloseHandle(out_r);
        if (err_r) CloseHandle(err_r);
        CloseHandle(job); CloseHandle(port); undo(); free_sid(); R.granted.clear(); R.scratch.clear();
        return 2;
    }
    R.isolation = lowbox ? "appcontainer" : "restricted_token";
    if (lowbox) R.network = o.level == 2 ? "internet_direct_not_blocked;loopback_blocked;private_network_blocked" : "blocked";
    else R.network = "not_isolated";
    if (lowbox && o.level == 2 && !o.proxy.empty()) {
        std::wstring hp = o.proxy.substr(o.proxy.find(L'@') == std::wstring::npos ? 0 : o.proxy.find(L'@') + 1);   // user:token@host:port
        std::wstring h = lc(hp.substr(0, hp.rfind(L':')));
        if (h == L"localhost" || h.compare(0, 4, L"127.") == 0 || h == L"[::1]" || h == L"::1") R.proxy_note = "loopback_proxy_unreachable_from_appcontainer";
    }

    Reader ro, re;
    ro.h = out_r; ro.cap = o.out_max; re.h = err_r; re.cap = o.out_max;
    if (!o.stream) { ro.start(); re.start(); }
    std::thread tin;
    if (o.stream) { /* the command holds our own handles */ }
    else if (o.stdin_fwd) {
        tin = std::thread([in_w] {
            HANDLE src = GetStdHandle(STD_INPUT_HANDLE);
            char buf[16384]; DWORD n = 0, w = 0;
            while (src && ReadFile(src, buf, sizeof buf, &n, nullptr) && n) if (!WriteFile(in_w, buf, n, &w, nullptr)) break;
            CloseHandle(in_w);
        });
        tin.detach();
    } else CloseHandle(in_w);
    ResumeThread(c.thread);
    CloseHandle(c.thread);

    // 6. wait: main process exit, job limits, wall time
    ULONGLONG deadline = GetTickCount64() + o.wall_s * 1000ull;
    bool main_done = false;
    // --disk-mb: the sizes are read once per second; exactly (each file is opened) every 5 s, and at once when the free space of
    // the drive falls
    const std::wstring pfdir = o.disk_mb && lowbox ? profile_folder(ac_name) : L"";
    const uint64_t disk_max = o.disk_mb << 20, size0 = disk_max ? tree_bytes(R.scratch, false) + tree_bytes(pfdir, false) : 0;
    uint64_t free0 = disk_max ? free_bytes(R.scratch) : 0;
    ULONGLONG disk_next = GetTickCount64() + 1000, exact_next = disk_next + 4000;
    auto hit = [&](const char* s) { for (auto& x : R.limits_hit) if (x == s) return; R.limits_hit.push_back(s); };
    while (!main_done) {
        ULONGLONG now = GetTickCount64();
        if (now >= deadline) { hit("wall_time"); R.exit_reason = "wall_time"; TerminateJobObject(job, 0xC0000102); break; }
        if (disk_max) {
            const uint64_t fr = free_bytes(R.scratch);
            const bool exact = now >= exact_next || fr + disk_max / 4 < free0;
            if (exact || now >= disk_next) {
                if (exact) { free0 = fr; exact_next = now + 5000; }
                if (tree_bytes(R.scratch, exact) + tree_bytes(pfdir, exact) > size0 + disk_max) { hit("disk"); R.exit_reason = "disk"; TerminateJobObject(job, 0xC000007F); break; }
                disk_next = GetTickCount64() + 1000;
            }
        }
        DWORD msg = 0; ULONG_PTR key = 0; LPOVERLAPPED ov = nullptr;
        DWORD wait = (DWORD)std::min<ULONGLONG>(deadline - now, 100);
        if (GetQueuedCompletionStatus(port, &msg, &key, &ov, wait)) {
            switch (msg) {
                case JOB_OBJECT_MSG_END_OF_JOB_TIME: hit("cpu_time"); R.exit_reason = "cpu_time"; break;
                case JOB_OBJECT_MSG_JOB_MEMORY_LIMIT: case JOB_OBJECT_MSG_PROCESS_MEMORY_LIMIT: hit("memory"); break;
                case JOB_OBJECT_MSG_ACTIVE_PROCESS_LIMIT: hit("processes"); break;
                default: break;
            }
        }
        if (WaitForSingleObject(c.process, 0) == WAIT_OBJECT_0) main_done = true;
    }
    // drain the messages already queued (a limit hit just before the exit)
    {
        DWORD msg = 0; ULONG_PTR key = 0; LPOVERLAPPED ov = nullptr;
        while (GetQueuedCompletionStatus(port, &msg, &key, &ov, 0)) {
            if (msg == JOB_OBJECT_MSG_END_OF_JOB_TIME) { hit("cpu_time"); R.exit_reason = "cpu_time"; }
            else if (msg == JOB_OBJECT_MSG_JOB_MEMORY_LIMIT || msg == JOB_OBJECT_MSG_PROCESS_MEMORY_LIMIT) hit("memory");
            else if (msg == JOB_OBJECT_MSG_ACTIVE_PROCESS_LIMIT) hit("processes");
        }
    }
    // nothing outlives the main process of the call
    JOBOBJECT_BASIC_ACCOUNTING_INFORMATION acc{};
    QueryInformationJobObject(job, JobObjectBasicAccountingInformation, &acc, sizeof acc, nullptr);
    if (acc.ActiveProcesses > 0) {
        // processes still running after the main one exited are killed; the console host of the call is not reported
        struct { JOBOBJECT_BASIC_PROCESS_ID_LIST l; ULONG_PTR more[255]; } ids{};
        ids.l.NumberOfAssignedProcesses = 256;
        int real = 0;
        if (QueryInformationJobObject(job, JobObjectBasicProcessIdList, &ids, sizeof ids, nullptr)) {
            for (DWORD k = 0; k < ids.l.NumberOfProcessIdsInList; k++) {
                HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, (DWORD)ids.l.ProcessIdList[k]);
                wchar_t nm[MAX_PATH]; DWORD nn = MAX_PATH;
                bool conhost = h && QueryFullProcessImageNameW(h, 0, nm, &nn) && lc(std::wstring(nm, nn)).size() >= 12 &&
                               lc(std::wstring(nm, nn)).compare(nn - 12, 12, L"\\conhost.exe") == 0;
                if (h) CloseHandle(h);
                if (!conhost) real++;
            }
        } else real = 1;
        if (main_done && real) hit("leftover_processes_killed");
        TerminateJobObject(job, 0xC000013A);
    }
    for (int i = 0; i < 100; i++) {
        QueryInformationJobObject(job, JobObjectBasicAccountingInformation, &acc, sizeof acc, nullptr);
        if (acc.ActiveProcesses == 0) break;
        Sleep(50);
    }
    WaitForSingleObject(c.process, 5000);
    GetExitCodeProcess(c.process, &R.exit_code);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION li{};
    if (QueryInformationJobObject(job, JobObjectExtendedLimitInformation, &li, sizeof li, nullptr)) R.peak_mem = li.PeakJobMemoryUsed;
    CloseHandle(c.process);
    for (Reader* r : {&ro, &re}) {
        if (o.stream) break;
        ULONGLONG until = GetTickCount64() + 3000;
        while (GetTickCount64() < until) { DWORD avail = 0; if (!PeekNamedPipe(r->h, nullptr, 0, nullptr, &avail, nullptr)) break; Sleep(20); }
        CancelSynchronousIo(r->t.native_handle());
        r->t.join();
        CloseHandle(r->h);
    }
    R.out = std::move(ro.data); R.err = std::move(re.data);
    R.out_bytes = ro.total; R.err_bytes = re.total;
    R.out_trunc = ro.total > ro.cap; R.err_trunc = re.total > re.cap;
    if (R.out_trunc || R.err_trunc) hit("output");
    if (R.exit_reason == "exited" && std::find(R.limits_hit.begin(), R.limits_hit.end(), "memory") != R.limits_hit.end() && R.exit_code != 0)
        R.exit_reason = "memory";

    // 7. clean: the job (kill-on-close), the entries, the scratch folder, the journal
    CloseHandle(job);
    CloseHandle(port);
    undo();
    free_sid();
    if (!o.keep_scratch) R.scratch.clear();
    R.duration_ms = GetTickCount64() - t0;
    return 0;
}

static std::string result_json(const Opts& o, const Result& R, bool for_log) {
    std::string s = "{";
    s += "\"version\":\"" NC_SANDBOX_VERSION "\"";
    if (for_log) s += ",\"ts\":\"" + now_iso() + "\"";
    s += ",\"call_id\":" + jw(o.call_id);
    s += ",\"ok\":" + std::string(R.refused_reason.empty() ? "true" : "false");
    if (!R.refused_reason.empty()) s += ",\"refused\":" + json_str(R.refused_reason);
    s += ",\"level\":" + std::to_string(o.level);
    s += ",\"isolation\":" + json_str(R.isolation.empty() ? "none" : R.isolation);
    if (!R.ac_error.empty()) s += ",\"appcontainer_error\":" + json_str(R.ac_error);
    s += ",\"network\":" + json_str(R.network.empty() ? "none" : R.network);
    s += ",\"exe\":" + jw(o.exe);
    std::string allargs;
    for (auto& a : o.args) allargs += w2u(a) + '\0';
    s += ",\"argc\":" + std::to_string(o.args.size()) + ",\"args_hash\":\"" + hex64(fnv1a(allargs)) + "\"";
    if (for_log && o.log_args) {
        s += ",\"args\":[";
        for (size_t i = 0; i < o.args.size(); i++) s += (i ? "," : "") + json_str(w2u(o.args[i]).substr(0, 512));
        s += "]";
    }
    s += ",\"grants\":[";
    for (size_t i = 0; i < R.granted.size(); i++) s += (i ? "," : "") + jw(R.granted[i]);
    s += "],\"denied\":[";
    for (size_t i = 0; i < R.denied.size(); i++)
        s += std::string(i ? "," : "") + "{\"path\":" + jw(R.denied[i].first) + ",\"reason\":" + json_str(R.denied[i].second) + "}";
    s += "],\"reparse_points_in_grants\":[";
    for (size_t i = 0; i < R.reparse.size(); i++) s += (i ? "," : "") + jw(R.reparse[i]);
    s += "],\"limits\":{\"mem_mb\":" + std::to_string(o.mem_mb) + ",\"cpu_s\":" + std::to_string(o.cpu_s) +
         ",\"wall_s\":" + std::to_string(o.wall_s) + ",\"procs\":" + std::to_string(o.procs) + ",\"out_max\":" + std::to_string(o.out_max) + ",\"disk_mb\":" + std::to_string(o.disk_mb) + "}";
    s += ",\"limits_hit\":[";
    for (size_t i = 0; i < R.limits_hit.size(); i++) s += (i ? "," : "") + json_str(R.limits_hit[i]);
    s += "]";
    if (o.level == 2) {   // a proxy token (user:token@host:port) is never written out
        size_t at = o.proxy.find(L'@');
        s += ",\"proxy\":" + jw(at == std::wstring::npos ? o.proxy : L"[token]@" + o.proxy.substr(at + 1));
    }
    if (o.stream) s += ",\"stream\":true";
    if (!R.proxy_note.empty()) s += ",\"proxy_note\":" + json_str(R.proxy_note);
    if (R.refused_reason.empty()) {
        s += ",\"exit_code\":" + std::to_string((long long)(int)R.exit_code) + ",\"exit_reason\":" + json_str(R.exit_reason);
        s += ",\"stdout_bytes\":" + std::to_string(R.out_bytes) + ",\"stderr_bytes\":" + std::to_string(R.err_bytes);
        s += ",\"stdout_truncated\":" + std::string(R.out_trunc ? "true" : "false") + ",\"stderr_truncated\":" + std::string(R.err_trunc ? "true" : "false");
        s += ",\"peak_memory_bytes\":" + std::to_string(R.peak_mem);
        if (!for_log) s += ",\"stdout\":" + json_str(R.out) + ",\"stderr\":" + json_str(R.err);
    }
    if (!R.scratch.empty()) s += ",\"scratch\":" + jw(R.scratch);
    s += ",\"stale_cleaned\":" + std::to_string(R.stale_cleaned);
    s += ",\"duration_ms\":" + std::to_string(R.duration_ms);
    return s + "}";
}

static int runtime_cmd(const std::wstring& sub, const std::wstring& dir, const std::vector<std::wstring>& allow,
                       const std::vector<std::wstring>& deny, std::wstring state_dir) {
    if (state_dir.empty()) state_dir = default_state_dir();
    if (!ensure_dir(state_dir)) { puts("{\"ok\":false,\"refused\":\"state_dir_unavailable\"}"); return 2; }
    state_dir = final_or_same(state_dir);
    std::wstring file = state_dir + L"\\runtime.txt";
    std::string t; read_all_file(file, t);
    std::vector<std::wstring> list;
    size_t i = 0;
    while (i < t.size()) { size_t e = t.find('\n', i); if (e == std::string::npos) e = t.size(); if (e > i) list.push_back(u2w(t.substr(i, e - i))); i = e + 1; }
    PSID rs = runtime_sid();
    if (sub == L"runtime-list") {
        std::string s = "{\"ok\":true,\"runtime_sid\":" + json_str(rs ? sid_str(rs) : "") + ",\"folders\":[";
        for (size_t k = 0; k < list.size(); k++) s += (k ? "," : "") + jw(list[k]);
        puts((s + "]}").c_str());
        return 0;
    }
    if (!rs) { puts("{\"ok\":false,\"refused\":\"capability_sids_unavailable\"}"); return 2; }
    std::wstring f; std::string why;
    if (!final_dir(dir, f, why)) { printf("{\"ok\":false,\"refused\":%s}\n", json_str(why).c_str()); return 2; }
    if (sub == L"runtime-grant") {
        Policy P = make_policy(allow, deny, state_dir, L"");
        std::string r = check_grant(P, f);
        if (!r.empty()) { printf("{\"ok\":false,\"refused\":%s,\"path\":%s}\n", json_str(r).c_str(), jw(f).c_str()); return 2; }
        AclLock lk;
        if (!lk.ok) { puts("{\"ok\":false,\"refused\":\"acl_lock_timeout\"}"); return 2; }
        DWORD e = acl_edit(f, rs, kReadMask, true);
        if (!e && runtime_fb_sid()) e = acl_edit(f, runtime_fb_sid(), kReadMask, true);
        if (e) { printf("{\"ok\":false,\"refused\":\"cannot_set_acl_%lu\"}\n", e); return 2; }
        bool have = false;
        for (auto& x : list) if (lc(x) == lc(f)) have = true;
        if (!have) list.push_back(f);
    } else {
        AclLock lk;
        if (!lk.ok) { puts("{\"ok\":false,\"refused\":\"acl_lock_timeout\"}"); return 2; }
        DWORD e = acl_edit(f, rs, 0, false);
        if (!e && runtime_fb_sid()) e = acl_edit(f, runtime_fb_sid(), 0, false);
        if (e) { printf("{\"ok\":false,\"refused\":\"cannot_set_acl_%lu\"}\n", e); return 2; }
        list.erase(std::remove_if(list.begin(), list.end(), [&](const std::wstring& x) { return lc(x) == lc(f); }), list.end());
    }
    std::string out;
    for (auto& x : list) out += w2u(x) + "\n";
    write_all_file(file, out);
    printf("{\"ok\":true,\"path\":%s}\n", jw(f).c_str());
    return 0;
}

static int wmain_impl(int argc, wchar_t** argv) {
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
    if (argc < 2) { usage(); return 1; }
    std::wstring cmd = argv[1];
    if (cmd == L"version") { puts("{\"version\":\"" NC_SANDBOX_VERSION "\"}"); return 0; }
    if (cmd == L"help" || cmd == L"--help") { usage(); return 0; }
    Opts o;
    std::wstring rt_dir;
    int i = 2;
    if (cmd == L"runtime-grant" || cmd == L"runtime-revoke") {
        if (argc < 3) { usage(); return 1; }
        rt_dir = argv[2];
        i = 3;
    }
    for (; i < argc; i++) {
        std::wstring a = argv[i];
        auto need = [&](const wchar_t* name) -> const wchar_t* {
            if (i + 1 >= argc) { fprintf(stderr, "nc-sandbox: %ls needs a value\n", name); exit(1); }
            return argv[++i];
        };
        if (a == L"--") {
            if (i + 1 >= argc) { fputs("nc-sandbox: no program after --\n", stderr); return 1; }
            o.exe = argv[i + 1];
            for (int k = i + 2; k < argc; k++) o.args.push_back(argv[k]);
            break;
        }
        if (a == L"--level") { uint64_t v; if (!parse_u64(need(L"--level"), v, 0, 2)) { fputs("nc-sandbox: --level 0, 1 or 2\n", stderr); return 1; } o.level = (int)v; }
        else if (a == L"--grant") o.grants.push_back(need(L"--grant"));
        else if (a == L"--allow-root") o.allow.push_back(need(L"--allow-root"));
        else if (a == L"--deny-root") o.deny.push_back(need(L"--deny-root"));
        else if (a == L"--scratch-base") o.scratch_base = need(L"--scratch-base");
        else if (a == L"--state-dir") o.state_dir = need(L"--state-dir");
        else if (a == L"--log") o.log = need(L"--log");
        else if (a == L"--proxy") o.proxy = need(L"--proxy");
        else if (a == L"--path-add") o.path_add.push_back(need(L"--path-add"));
        else if (a == L"--call-id") { o.call_id = need(L"--call-id"); if (!valid_id(o.call_id)) { fputs("nc-sandbox: bad --call-id\n", stderr); return 1; } }
        else if (a == L"--mem-mb") { if (!parse_u64(need(L"--mem-mb"), o.mem_mb, 16, 1 << 20)) { fputs("nc-sandbox: bad --mem-mb\n", stderr); return 1; } }
        else if (a == L"--cpu-s") { if (!parse_u64(need(L"--cpu-s"), o.cpu_s, 1, 31536000)) { fputs("nc-sandbox: bad --cpu-s\n", stderr); return 1; } }
        else if (a == L"--wall-s") { if (!parse_u64(need(L"--wall-s"), o.wall_s, 1, 31536000)) { fputs("nc-sandbox: bad --wall-s\n", stderr); return 1; } }
        else if (a == L"--procs") { if (!parse_u64(need(L"--procs"), o.procs, 1, 1024)) { fputs("nc-sandbox: bad --procs\n", stderr); return 1; } }
        else if (a == L"--out-max") { if (!parse_u64(need(L"--out-max"), o.out_max, 0, 256ull << 20)) { fputs("nc-sandbox: bad --out-max\n", stderr); return 1; } }
        else if (a == L"--fallback") {
            o.fallback = w2u(need(L"--fallback"));
            if (o.fallback != "no" && o.fallback != "auto" && o.fallback != "only") { fputs("nc-sandbox: --fallback no|auto|only\n", stderr); return 1; }
        }
        else if (a == L"--proxy-pass") o.proxy = env_w(L"NC_SBX_PROXY");
        else if (a == L"--env" || a == L"--env-pass") {
            std::wstring kv = need(a.c_str());
            if (a == L"--env-pass") {
                if (kv.find(L'=') != std::wstring::npos) { fputs("nc-sandbox: --env-pass takes a name only\n", stderr); return 1; }
                kv += L"=" + env_w((L"NC_SBX_ENV_" + kv).c_str());
            }
            size_t eq = kv.find(L'=');
            std::wstring k = eq == std::wstring::npos ? L"" : kv.substr(0, eq);
            bool ok = !k.empty() && (iswalpha(k[0]) || k[0] == L'_');
            for (wchar_t ch : k) if (!(iswalnum(ch) || ch == L'_')) ok = false;
            std::wstring K = k; CharUpperBuffW(K.data(), (DWORD)K.size());
            for (const wchar_t* r : {L"PATH", L"SYSTEMROOT", L"WINDIR", L"TEMP", L"TMP", L"COMSPEC", L"PATHEXT", L"SYSTEMDRIVE",
                                     L"HTTP_PROXY", L"HTTPS_PROXY", L"ALL_PROXY", L"NO_PROXY", L"NC_SANDBOX_LEVEL", L"NC_SANDBOX_ISOLATION"})
                if (K == r) ok = false;
            if (!ok) { fputs("nc-sandbox: bad or reserved --env name\n", stderr); return 1; }
            o.env.push_back({k, kv.substr(eq + 1)});
        }
        else if (a == L"--stdin") o.stdin_fwd = true;
        else if (a == L"--stdin-file") o.stdin_file = need(L"--stdin-file");
        else if (a == L"--empty-dir") { o.empty_dirs.push_back(need(L"--empty-dir")); if (!valid_id(o.empty_dirs.back())) { fputs("nc-sandbox: bad --empty-dir\n", stderr); return 1; } }
        else if (a == L"--stream") o.stream = true;
        else if (a == L"--keep-scratch") o.keep_scratch = true;
        else if (a == L"--log-args") o.log_args = true;
        else if (a == L"--scratch-ready") o.scratch_ready = true;
        else if (a == L"--cwd") { o.cwd = need(L"--cwd"); if (!valid_id(o.cwd)) { fputs("nc-sandbox: bad --cwd\n", stderr); return 1; } }
        else if (a == L"--disk-mb") { if (!parse_u64(need(L"--disk-mb"), o.disk_mb, 1, 1 << 20)) { fputs("nc-sandbox: bad --disk-mb\n", stderr); return 1; } }
        else if (a == L"--test-hold-ms") { uint64_t v; if (!parse_u64(need(L"--test-hold-ms"), v, 0, 600000)) return 1; o.test_hold_ms = (int)v; }
        else { fprintf(stderr, "nc-sandbox: unknown option %ls (nc-sandbox help)\n", a.c_str()); return 1; }
    }
    if (cmd == L"cleanup") {
        std::wstring sd = o.state_dir.empty() ? default_state_dir() : o.state_dir;
        std::string rep;
        int n = cleanup_stale(final_or_same(sd), &rep);
        printf("{\"ok\":true,\"cleaned\":%d,\"sids\":[%s]}\n", n, rep.c_str());
        return 0;
    }
    if (cmd == L"runtime-grant" || cmd == L"runtime-revoke" || cmd == L"runtime-list") return runtime_cmd(cmd, rt_dir, o.allow, o.deny, o.state_dir);
    if (cmd != L"run" || o.exe.empty()) { usage(); return 1; }
    Result R;
    int rc;
    try { rc = run_call(o, R); } catch (...) { R.refused_reason = "internal_error"; rc = 3; }
    std::string js = result_json(o, R, false);
    FILE* dst = o.stream ? stderr : stdout;   // stream: stdout belongs to the command's protocol
    fwrite(js.data(), 1, js.size(), dst);
    fputc('\n', dst);
    fflush(dst);
    append_line(o.log, result_json(o, R, true));
    return rc;
}

// main() rather than wmain(): builds with the project's build.ps1 flags (no -municode)
int main() {
    int n = 0;
    wchar_t** a = CommandLineToArgvW(GetCommandLineW(), &n);
    return a ? wmain_impl(n, a) : 1;
}
