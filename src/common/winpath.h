// winpath.h - which file or folder a path really is: shared by the folder tools, the tool settings, the search indexes,
// "nc mcp" and the sandbox broker (header only: the broker is a program of its own).
//
//   * a path names a folder by text; a folder has many names (a share of this computer, a second mount point, subst).
//     file_id() / same_or_inside() compare the folders themselves (volume serial number and file index).
//   * opening a path follows its links. A symbolic link may point to another computer, and the open alone connects to it
//     and offers the account's credentials. links_stay_inside() reads the links first, without following them.
#pragma once
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winioctl.h>

#include <cstring>
#include <string>
#include <vector>

namespace nc::winpath {

// for every open of a path that the model or another program chose: a server behind a pipe or share cannot act as the user
constexpr DWORD kAnonymous = SECURITY_SQOS_PRESENT | SECURITY_ANONYMOUS;

// The real path of an open handle in the form "\\?\C:\a\b" or "\\?\UNC\server\share\a" ("" on failure).
inline std::wstring final_path(HANDLE h) {
    std::wstring buf(1024, L'\0');
    DWORD n = GetFinalPathNameByHandleW(h, buf.data(), (DWORD)buf.size(), FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
    if (n >= buf.size()) {
        buf.assign(n + 1, L'\0');
        n = GetFinalPathNameByHandleW(h, buf.data(), (DWORD)buf.size(), FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
    }
    if (n == 0 || n >= buf.size()) return {};
    buf.resize(n);
    return buf;
}
inline HANDLE open_folder(const std::wstring& p) {
    return CreateFileW(p.c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
}
inline std::wstring final_folder(const std::wstring& p) {
    HANDLE h = open_folder(p);
    if (h == INVALID_HANDLE_VALUE) return {};
    std::wstring f = final_path(h);
    CloseHandle(h);
    return f;
}
// "\\?\C:\a" -> "C:\a", "\\?\UNC\s\x" -> "\\s\x"
inline std::wstring plain(const std::wstring& p) {
    if (p.compare(0, 8, L"\\\\?\\UNC\\") == 0) return L"\\\\" + p.substr(8);
    return p.compare(0, 4, L"\\\\?\\") == 0 ? p.substr(4) : p;
}
// The text of child is that of root, or below it (both absolute and normalised; the case does not count).
inline bool within(const std::wstring& child, const std::wstring& root) {
    size_t n = root.size();
    while (n && root[n - 1] == L'\\') n--;
    if (!n || child.size() < n || (child.size() > n && child[n] != L'\\')) return false;
    return CompareStringOrdinal(child.data(), (int)n, root.data(), (int)n, TRUE) == CSTR_EQUAL;
}

// ---- the folder itself, whatever its name
struct FileId {
    DWORD volume = 0;
    unsigned long long index = 0;
    bool ok = false;
    bool same(const FileId& o) const { return ok && o.ok && volume == o.volume && index == o.index; }
};
inline FileId file_id(const std::wstring& p) {
    FileId r;
    HANDLE h = open_folder(p);
    if (h == INVALID_HANDLE_VALUE) return r;
    BY_HANDLE_FILE_INFORMATION fi{};
    if (GetFileInformationByHandle(h, &fi)) {
        r.volume = fi.dwVolumeSerialNumber;
        r.index = ((unsigned long long)fi.nFileIndexHigh << 32) | fi.nFileIndexLow;
        r.ok = r.index != 0;
    }
    CloseHandle(h);
    return r;
}
// the folder and every folder above it, up to the root of its drive or share
inline std::vector<FileId> chain(const std::wstring& path) {
    std::vector<FileId> v;
    std::wstring p = final_folder(path);
    while (p.size() > 4) {
        FileId id = file_id(p);
        if (id.ok) v.push_back(id);
        if (p.back() == L'\\') break;               // the root of a drive
        size_t k = p.find_last_of(L'\\');
        if (k == std::wstring::npos || k < 4) break;
        p.resize(p[k - 1] == L':' ? k + 1 : k);
    }
    return v;
}
// the folder of the chain is parent, or below it, whatever their names (false when one of them does not exist)
inline bool same_or_inside(const std::vector<FileId>& child_chain, const FileId& parent) {
    for (auto& id : child_chain) if (id.same(parent)) return true;
    return false;
}

// ---- links
// 0: no link (or nothing there), 1: a link, target = the absolute path it names, -1: a link that is not followed here
inline int read_link(const std::wstring& p, std::wstring& target) {
    DWORD a = GetFileAttributesW(p.c_str());                    // of the link itself
    if (a == INVALID_FILE_ATTRIBUTES || !(a & FILE_ATTRIBUTE_REPARSE_POINT)) return 0;
    HANDLE h = CreateFileW(p.c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                           FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (h == INVALID_HANDLE_VALUE) return -1;
    std::vector<unsigned char> b(MAXIMUM_REPARSE_DATA_BUFFER_SIZE);
    DWORD n = 0;
    BOOL ok = DeviceIoControl(h, FSCTL_GET_REPARSE_POINT, nullptr, 0, b.data(), (DWORD)b.size(), &n, nullptr);
    CloseHandle(h);
    if (!ok || n < 8) return -1;
    DWORD tag;
    memcpy(&tag, b.data(), 4);
    const bool sym = tag == IO_REPARSE_TAG_SYMLINK;
    if (!sym && tag != IO_REPARSE_TAG_MOUNT_POINT) return 0;    // a cloud file, a compressed file, ...: it is the file
    // REPARSE_DATA_BUFFER: tag, length, 0, name offset, name length, print offset, print length, [flags], names
    const size_t names = sym ? 20 : 16;
    if (n < names) return -1;
    unsigned short off, len;
    DWORD flags = 0;
    memcpy(&off, &b[8], 2);
    memcpy(&len, &b[10], 2);
    if (sym) memcpy(&flags, &b[16], 4);
    if (names + off + len > n || len < 2 || len % 2) return -1;
    std::wstring t(len / 2, L'\0');
    memcpy(t.data(), &b[names + off], len);
    for (auto& c : t) if (c == L'/') c = L'\\';
    if (flags & 1) {                                            // relative to the folder of the link
        if (t[0] == L'\\') return -1;
        std::wstring base = p.substr(0, p.find_last_of(L'\\'));
        for (size_t k = 0; k <= t.size();) {
            size_t e = t.find(L'\\', k);
            if (e == std::wstring::npos) e = t.size();
            std::wstring s = t.substr(k, e - k);
            if (s == L"..") {
                size_t c = base.find_last_of(L'\\');
                if (c == std::wstring::npos || c < 6) return -1;
                base.resize(c);
            } else if (!s.empty() && s != L".") base += L"\\" + s;
            k = e + 1;
        }
        target = base;
        return 1;
    }
    if (t.compare(0, 4, L"\\??\\") != 0) return -1;
    if (!sym && t.compare(4, 7, L"Volume{") == 0) return 0;     // a drive mounted in a folder: always local
    t[1] = L'\\';                                               // now "\\?\C:\..." or "\\?\UNC\..."
    while (t.size() > 7 && t.back() == L'\\') t.pop_back();
    target = t;
    return 1;
}
// path (root + "\" + validated segments, root = a final_path) stays below root through every link on the way. Reads the
// links one by one and never opens a target that lies elsewhere. What does not exist is no link.
inline bool links_stay_inside(const std::wstring& root, std::wstring path) {
    size_t base = root.size();
    while (base && root[base - 1] == L'\\') base--;
    for (int hop = 0; hop < 32; hop++) {
        if (!within(path, root)) return false;
        bool moved = false;
        for (size_t p = base; !moved && p < path.size();) {
            size_t e = path.find(L'\\', p + 1);
            if (e == std::wstring::npos) e = path.size();
            std::wstring target;
            int k = read_link(path.substr(0, e), target);
            if (k < 0) return false;
            if (k == 1) { path = target + path.substr(e); moved = true; }
            p = e;
        }
        if (!moved) return true;
    }
    return false;
}

// CON, NUL, COM1, ... name a device in most programs, whatever follows the first dot: a file of that name can hardly be
// opened or deleted afterwards.
inline bool device_name(const std::wstring& segment) {
    std::wstring b = segment.substr(0, segment.find(L'.'));
    while (!b.empty() && b.back() == L' ') b.pop_back();
    for (auto& c : b) if (c >= L'a' && c <= L'z') c = (wchar_t)(c - 32);
    if (b == L"CON" || b == L"PRN" || b == L"AUX" || b == L"NUL" || b == L"CONIN$" || b == L"CONOUT$") return true;
    if (b.size() != 4 || (b.compare(0, 3, L"COM") != 0 && b.compare(0, 3, L"LPT") != 0)) return false;
    return (b[3] >= L'0' && b[3] <= L'9') || b[3] == 0xB9 || b[3] == 0xB2 || b[3] == 0xB3;      // also superscript 1, 2, 3
}

} // namespace nc::winpath
