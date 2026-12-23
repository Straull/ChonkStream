// files.cpp - see files.h.
#include "files.h"

#include <algorithm>
#include <chrono>

#include "../common/winpath.h"
#include "../mcp/pin.h"                // sha256_hex
#include "../tools/settings.h"

namespace nc::agent {

using tools::narrow;
using tools::widen;

double now_s() { return (double)std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count() / 1e3; }
std::string lower_path(const std::string& s) {
    std::wstring w = widen(s);
    if (!w.empty()) CharLowerBuffW(w.data(), (DWORD)w.size());
    return narrow(w);
}
std::string sha(const std::string& s) { return mcp::sha256_hex(s.data(), s.size()); }
std::wstring backslashed(const std::string& rel) {
    std::wstring w = widen(rel);
    for (wchar_t& c : w) if (c == L'/') c = L'\\';
    return w;
}
std::string slashed(const std::wstring& final_path) {
    std::string s = narrow(winpath::plain(final_path));
    for (char& c : s) if (c == '\\') c = '/';
    return s;
}
bool file_there(const std::wstring& p) { return GetFileAttributesW(p.c_str()) != INVALID_FILE_ATTRIBUTES; }

bool read_handle(HANDLE h, std::string& out, unsigned long long max) {
    LARGE_INTEGER z{}, zero{};
    if (!GetFileSizeEx(h, &z) || (unsigned long long)z.QuadPart > max || !SetFilePointerEx(h, zero, nullptr, FILE_BEGIN)) return false;
    out.resize((size_t)z.QuadPart);
    for (size_t at = 0; at < out.size();) {
        DWORD n = 0;
        if (!ReadFile(h, out.data() + at, (DWORD)std::min<size_t>(out.size() - at, 1 << 26), &n, nullptr) || !n) return false;
        at += n;
    }
    return true;
}
bool write_handle(HANDLE h, const std::string& data) {
    LARGE_INTEGER zero{};
    if (!SetFilePointerEx(h, zero, nullptr, FILE_BEGIN)) return false;
    for (size_t at = 0; at < data.size();) {
        DWORD n = 0;
        if (!WriteFile(h, data.data() + at, (DWORD)std::min<size_t>(data.size() - at, 1 << 26), &n, nullptr) || !n) return false;
        at += n;
    }
    return SetEndOfFile(h) && FlushFileBuffers(h);
}
bool read_whole(const std::wstring& p, std::string& out, unsigned long long max) {
    HANDLE h = CreateFileW(p.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN | winpath::kAnonymous, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    const bool ok = read_handle(h, out, max);
    CloseHandle(h);
    return ok;
}
bool make_folders(const std::wstring& d) {
    const DWORD a = GetFileAttributesW(d.c_str());
    if (a != INVALID_FILE_ATTRIBUTES) return (a & FILE_ATTRIBUTE_DIRECTORY) != 0;
    const size_t k = d.find_last_of(L'\\');
    if (k == std::wstring::npos || k < 7 || !make_folders(d.substr(0, k))) return false;
    return CreateDirectoryW(d.c_str(), nullptr) || GetLastError() == ERROR_ALREADY_EXISTS;
}
bool write_whole(const std::wstring& p, const std::string& data) {
    if (!make_folders(p.substr(0, p.find_last_of(L'\\')))) return false;
    const std::wstring t = p + L".nc-tmp";
    HANDLE h = CreateFileW(t.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    const bool ok = write_handle(h, data);
    CloseHandle(h);
    if (ok && MoveFileExW(t.c_str(), p.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) return true;
    DeleteFileW(t.c_str());
    return false;
}
void delete_tree(const std::wstring& dir) {
    if (dir.size() < 8) return;
    const DWORD top = GetFileAttributesW(dir.c_str());
    if (top == INVALID_FILE_ATTRIBUTES) return;
    if (!(top & FILE_ATTRIBUTE_REPARSE_POINT)) {
        WIN32_FIND_DATAW fd;
        HANDLE f = FindFirstFileExW((dir + L"\\*").c_str(), FindExInfoBasic, &fd, FindExSearchNameMatch, nullptr, 0);
        if (f != INVALID_HANDLE_VALUE) {
            do {
                if (!wcscmp(fd.cFileName, L".") || !wcscmp(fd.cFileName, L"..")) continue;
                const std::wstring p = dir + L"\\" + fd.cFileName;
                if (fd.dwFileAttributes & FILE_ATTRIBUTE_READONLY) SetFileAttributesW(p.c_str(), fd.dwFileAttributes & ~FILE_ATTRIBUTE_READONLY);
                if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) delete_tree(p);          // of a link: only the link
                else DeleteFileW(p.c_str());
            } while (FindNextFileW(f, &fd));
            FindClose(f);
        }
    }
    RemoveDirectoryW(dir.c_str());
}
std::wstring agent_folder() {
    wchar_t b[32768];
    const std::wstring d = backslashed(tools::data_dir() + "\\agent");
    const DWORD n = GetFullPathNameW(d.c_str(), 32768, b, nullptr);
    std::wstring w = n && n < 32768 ? std::wstring(b, n) : d;
    return w.size() > 2 && w[1] == L':' ? L"\\\\?\\" + w : w;
}

} // namespace nc::agent
