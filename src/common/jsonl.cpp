// jsonl.cpp - see jsonl.h.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "jsonl.h"

#include <windows.h>

#include <cstdio>
#include <cstdlib>

namespace nc {

static std::wstring wide(const std::string& s) {
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
    std::wstring w((size_t)n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), w.data(), n);
    for (wchar_t& c : w) if (c == L'/') c = L'\\';
    return w;
}

JsonlCount jsonl_remove(const std::string& path, const LineTest& drop, bool dry) {
    JsonlCount r;
    const std::wstring w = wide(path);
    HANDLE h = CreateFileW(w.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, 0, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        const DWORD e = GetLastError();
        r.ok = e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND;
        return r;
    }
    std::string t, keep;
    char b[65536];
    DWORD n = 0;
    while (ReadFile(h, b, sizeof b, &n, nullptr) && n) t.append(b, n);
    CloseHandle(h);
    for (size_t p = 0; p < t.size();) {
        size_t e = t.find('\n', p);
        e = e == std::string::npos ? t.size() : e + 1;
        std::string_view l(t.data() + p, e - p);
        while (!l.empty() && (l.back() == '\n' || l.back() == '\r')) l.remove_suffix(1);
        if (!l.empty() && drop(l)) { r.lines++; r.bytes += e - p; }
        else if (!dry) keep.append(t, p, e - p);
        p = e;
    }
    if (dry || r.lines == 0) return r;
    bool ok = false;
    if (keep.empty()) ok = DeleteFileW(w.c_str());
    else {
        const std::wstring tmp = w + L".tmp";
        h = CreateFileW(tmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h != INVALID_HANDLE_VALUE) {
            ok = true;
            for (size_t p = 0; ok && p < keep.size(); p += n) {
                const DWORD c = (DWORD)(keep.size() - p > (1u << 24) ? (1u << 24) : keep.size() - p);
                ok = WriteFile(h, keep.data() + p, c, &n, nullptr) && n;
            }
            CloseHandle(h);
            ok = ok && MoveFileExW(tmp.c_str(), w.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH);
            if (!ok) DeleteFileW(tmp.c_str());
        }
    }
    if (!ok) { r = JsonlCount(); r.ok = false; }
    return r;
}

long long jsonl_time_ms(std::string_view l) {
    size_t p = l.find("\"ts\":");
    if (p == std::string_view::npos) return 0;
    p += 5;
    const std::string v(l.substr(p, 40));
    if (v.empty() || v[0] != '"') return (long long)(strtod(v.c_str(), nullptr) * 1000);
    SYSTEMTIME st{};
    int y, mo, d, hh, mi, s;
    if (sscanf(v.c_str(), "\"%d-%d-%dT%d:%d:%d", &y, &mo, &d, &hh, &mi, &s) != 6) return 0;
    st.wYear = (WORD)y; st.wMonth = (WORD)mo; st.wDay = (WORD)d; st.wHour = (WORD)hh; st.wMinute = (WORD)mi; st.wSecond = (WORD)s;
    FILETIME ft;
    if (!SystemTimeToFileTime(&st, &ft)) return 0;
    return (long long)((((unsigned long long)ft.dwHighDateTime << 32 | ft.dwLowDateTime) / 10000ull)) - 11644473600000ll;
}

bool jsonl_has(std::string_view l, std::string_view key, std::string_view value) {
    std::string s = "\"";
    s.append(key).append("\":\"").append(value).append("\"");
    return l.find(s) != std::string_view::npos;
}

} // namespace nc
