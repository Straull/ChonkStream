// python_small.cpp - see python_small.h.
#include "python_small.h"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <mutex>

#include "program_input.h"
#include "settings.h"

namespace nc::tools {

namespace {

constexpr unsigned long long kMaxBytes = 300ull << 20;      // of a copy: more is not the installation we know
constexpr size_t kMaxFiles = 5000;

struct Entry { std::wstring name; bool dir = false; unsigned long long size = 0, time = 0; };
std::vector<Entry> list(const std::wstring& dir) {          // without links
    std::vector<Entry> v;
    WIN32_FIND_DATAW fd;
    HANDLE f = FindFirstFileW((dir + L"\\*").c_str(), &fd);
    if (f == INVALID_HANDLE_VALUE) return v;
    do {
        if (!wcscmp(fd.cFileName, L".") || !wcscmp(fd.cFileName, L"..") || (fd.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) continue;
        v.push_back({fd.cFileName, (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0, ((unsigned long long)fd.nFileSizeHigh << 32) | fd.nFileSizeLow,
                     ((unsigned long long)fd.ftLastWriteTime.dwHighDateTime << 32) | fd.ftLastWriteTime.dwLowDateTime});
    } while (FindNextFileW(f, &fd));
    FindClose(f);
    return v;
}
std::wstring lower(std::wstring s) { for (auto& c : s) c = (wchar_t)towlower(c); return s; }
bool starts(const std::wstring& s, const wchar_t* p) { return s.compare(0, wcslen(p), p) == 0; }
bool ends(const std::wstring& s, const wchar_t* p) { const size_t n = wcslen(p); return s.size() >= n && s.compare(s.size() - n, n, p) == 0; }
bool there(const std::wstring& p) { return GetFileAttributesW(p.c_str()) != INVALID_FILE_ATTRIBUTES; }

uint32_t crc32(uint32_t crc, const char* p, size_t n) {
    static const auto t = [] {
        std::vector<uint32_t> v(256);
        for (uint32_t i = 0; i < 256; i++) { uint32_t c = i; for (int k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1; v[i] = c; }
        return v;
    }();
    crc = ~crc;
    for (size_t i = 0; i < n; i++) crc = t[(crc ^ (unsigned char)p[i]) & 255] ^ (crc >> 8);
    return ~crc;
}
void le(std::string& o, uint32_t v, int bytes) { for (int k = 0; k < bytes; k++) o += (char)(v >> (8 * k)); }

void library(const std::wstring& dir, const std::string& rel, std::vector<std::pair<std::string, std::wstring>>& out, unsigned long long& bytes) {
    for (const Entry& e : list(dir)) {
        const std::wstring l = lower(e.name);
        if (e.dir) {
            bool skip = false;
            for (const wchar_t* s : {L"test", L"tests", L"idlelib", L"tkinter", L"ensurepip", L"site-packages", L"turtledemo", L"lib2to3", L"__pycache__", L"venv", L"pydoc_data"}) skip |= l == s;
            if (!skip && out.size() < kMaxFiles) library(dir + L"\\" + e.name, rel + narrow(e.name) + "/", out, bytes);
        } else if (ends(l, L".py")) { out.push_back({rel + narrow(e.name), dir + L"\\" + e.name}); bytes += e.size; }
    }
}

} // namespace

bool zip_store(const std::wstring& zip, const std::vector<std::pair<std::string, std::wstring>>& files, std::string& why) {
    if (files.size() > 65000) { why = "too many files for a zip"; return false; }
    HANDLE z = CreateFileW(zip.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (z == INVALID_HANDLE_VALUE) { why = "the zip of the library could not be made"; return false; }
    std::string central, buf, data;
    unsigned long long at = 0;
    bool ok = true;
    auto put = [&](const std::string& s) { DWORD w = 0; ok = ok && WriteFile(z, s.data(), (DWORD)s.size(), &w, nullptr) && w == s.size(); at += s.size(); };
    for (auto& [name, path] : files) {
        bool missing = false;
        if (!read_whole_file(narrow(path), data, missing)) { why = narrow(path) + " could not be read"; ok = false; break; }
        const uint32_t crc = crc32(0, data.data(), data.size());
        if (at + data.size() > 0xF0000000ull) { why = "the library is too large"; ok = false; break; }
        // version 2.0, names in UTF-8, stored, 1 January 1980
        std::string head;
        le(head, 20, 2); le(head, 0x800, 2); le(head, 0, 2); le(head, 0, 2); le(head, 0x21, 2);
        le(head, crc, 4); le(head, (uint32_t)data.size(), 4); le(head, (uint32_t)data.size(), 4); le(head, (uint32_t)name.size(), 2); le(head, 0, 2);
        le(central, 0x02014b50, 4); le(central, 20, 2);
        central += head;
        le(central, 0, 2); le(central, 0, 2); le(central, 0, 2); le(central, 0, 4); le(central, (uint32_t)at, 4);
        central += name;
        buf.clear();
        le(buf, 0x04034b50, 4);
        put(buf + head + name);
        put(data);
        if (!ok) break;
    }
    if (ok) {
        const uint32_t start = (uint32_t)at, size = (uint32_t)central.size(), n = (uint32_t)files.size();
        le(central, 0x06054b50, 4); le(central, 0, 4); le(central, n, 2); le(central, n, 2); le(central, size, 4); le(central, start, 4); le(central, 0, 2);
        put(central);
    }
    CloseHandle(z);
    if (!ok) { DeleteFileW(zip.c_str()); if (why.empty()) why = "the zip of the library could not be written (is the drive full?)"; }
    return ok;
}

static std::string g_base;
void set_small_python_base_for_tests(const std::string& base) { g_base = base; }
std::string small_python_base() {
    if (!g_base.empty()) return g_base;
    wchar_t b[4096];
    const DWORD n = GetEnvironmentVariableW(L"LOCALAPPDATA", b, 4096);
    return n > 3 && n < 4096 ? narrow(std::wstring(b, n)) + "\\Programs\\ChonkStream Python" : "";
}

std::string small_python(const std::string& exe, const std::string& base, std::string& why) {
    static std::mutex mu;
    std::lock_guard<std::mutex> g(mu);
    why.clear();
    const std::wstring wexe = widen(exe), src = wexe.substr(0, wexe.find_last_of(L"\\/"));
    if (base.empty()) { why = "there is no folder for application data"; return ""; }
    std::vector<std::pair<std::wstring, std::wstring>> copy;           // from, name
    unsigned long long bytes = 0;
    std::wstring version;                                              // "python314"
    std::string id = "2|" + exe;
    for (const Entry& e : list(src)) {
        const std::wstring l = lower(e.name);
        const bool dll = ends(l, L".dll"), main = dll && starts(l, L"python3") && l.size() > 11 && std::all_of(l.begin() + 7, l.end() - 4, iswdigit);
        if (e.dir || !(dll || l == L"python.exe")) continue;
        if (main) version = l.substr(0, l.size() - 4);
        if (main || !dll) id += "|" + std::to_string(e.size) + "|" + std::to_string(e.time);
        copy.push_back({src + L"\\" + e.name, e.name});
        bytes += e.size;
    }
    if (version.empty() || !there(src + L"\\Lib\\os.py")) { why = "this Python has no DLL or no library beside python.exe"; return ""; }
    const std::wstring wbase = widen(base), key = widen(hex64(fnv1a64(id.data(), id.size()))), dir = wbase + L"\\" + key;
    const auto complete = [&](const std::wstring& d) { return there(d + L"\\python.exe") && there(d + L"\\" + version + L".zip") && there(d + L"\\" + version + L"._pth"); };
    if (complete(dir)) return narrow(dir + L"\\python.exe");

    for (const Entry& e : list(src + L"\\DLLs")) {
        const std::wstring l = lower(e.name);
        if (e.dir || !(ends(l, L".pyd") || ends(l, L".dll")) || starts(l, L"tcl") || starts(l, L"tk") || starts(l, L"libtommath") || starts(l, L"_tkinter") ||
            starts(l, L"_test") || starts(l, L"_ctypes_test") || starts(l, L"xx")) continue;
        copy.push_back({src + L"\\DLLs\\" + e.name, e.name});
        bytes += e.size;
    }
    std::vector<std::pair<std::string, std::wstring>> lib;
    library(src + L"\\Lib", "", lib, bytes);
    if (bytes > kMaxBytes || lib.size() >= kMaxFiles) { why = "this Python is too large to copy"; return ""; }

    // Made beside its place and renamed: a copy with its name is always whole. Two engines may do this at the same time.
    make_dirs(base);
    const std::wstring part = wbase + L"\\" + key + L".part-" + widen(random_id("").substr(0, 8));
    if (!CreateDirectoryW(part.c_str(), nullptr)) { why = narrow(part) + " could not be made"; return ""; }
    for (auto& [from, name] : copy)
        if (!CopyFileW(from.c_str(), (part + L"\\" + name).c_str(), TRUE)) { why = narrow(from) + " could not be copied"; break; }
    const std::string v = narrow(version);
    if (why.empty()) zip_store(part + L"\\" + version + L".zip", lib, why);
    if (why.empty() && !atomic_write_file(narrow(part) + "\\" + v + "._pth", v + ".zip\n.\nimport site\n")) why = "the list of the library could not be written";
    if (why.empty() && !there(dir)) MoveFileExW(part.c_str(), dir.c_str(), 0);
    if (why.empty() && !complete(dir)) {                               // it lost files (a cleaning program): put aside, and the new one takes its place
        const std::wstring old = part + L"-old";
        if (MoveFileExW(dir.c_str(), old.c_str(), 0)) { MoveFileExW(part.c_str(), dir.c_str(), 0); delete_run_folder(old); }
        if (!complete(dir)) why = narrow(dir) + " could not be made";
    }
    if (there(part)) delete_run_folder(part);
    if (!why.empty()) return "";
    // Copies of an earlier Python, and parts of a start that was ended. A folder with a running program in it cannot be renamed: it stays.
    FILETIME ft;
    GetSystemTimeAsFileTime(&ft);
    const unsigned long long now = ((unsigned long long)ft.dwHighDateTime << 32) | ft.dwLowDateTime;
    for (const Entry& e : list(wbase)) {
        const size_t dot = e.name.find(L".part-");
        if (!e.dir || e.name == key || (dot == std::wstring::npos ? e.name : e.name.substr(0, dot)).size() != 16 || (dot != std::wstring::npos && now - e.time < 36000000000ull)) continue;
        const std::wstring old = wbase + L"\\" + e.name.substr(0, 16) + L".part-" + widen(random_id("").substr(0, 8));
        if (MoveFileExW((wbase + L"\\" + e.name).c_str(), old.c_str(), 0)) delete_run_folder(old);
    }
    return narrow(dir + L"\\python.exe");
}

} // namespace nc::tools
