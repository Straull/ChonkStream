// fstools.cpp - see fstools.h.
#include "fstools.h"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cctype>
#include <functional>
#include <regex>
#include <vector>

#include "../common/winpath.h"
#include "../net/egress_text.h"

namespace nc::tools {

namespace {

struct Handle {
    HANDLE h = INVALID_HANDLE_VALUE;
    Handle() = default;
    explicit Handle(HANDLE x) : h(x) {}
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
    Handle(Handle&& o) noexcept : h(o.h) { o.h = INVALID_HANDLE_VALUE; }
    Handle& operator=(Handle&& o) noexcept {
        if (this != &o) { if (h != INVALID_HANDLE_VALUE) CloseHandle(h); h = o.h; o.h = INVALID_HANDLE_VALUE; }
        return *this;
    }
    ~Handle() { if (h != INVALID_HANDLE_VALUE) CloseHandle(h); }
    bool ok() const { return h != INVALID_HANDLE_VALUE; }
};

using winpath::final_path;
using winpath::links_stay_inside;
using winpath::within;

const DWORD kShare = FILE_SHARE_READ | FILE_SHARE_WRITE;    // no FILE_SHARE_DELETE: no rename while we use it

struct Target {
    const Folder* folder = nullptr;
    std::vector<std::string> segs;     // validated relative segments
    std::string display;               // "<folder>/<a>/<b>"
    std::wstring root;                 // final path of the folder
};

bool split_path(const Settings& s, std::string_view path, Target& t, std::string& err) {
    if (path.empty()) { err = "empty path"; return false; }
    if (path.size() > 4096) { err = "path too long"; return false; }
    std::vector<std::string> parts;
    std::string cur;
    for (char c : path) {
        if (c == '/' || c == '\\') { parts.push_back(cur); cur.clear(); }
        else cur += c;
    }
    parts.push_back(cur);
    // a trailing separator ("notes/") is allowed; leading or doubled ones are not
    if (parts.size() > 1 && parts.back().empty()) parts.pop_back();
    const std::string& fname = parts[0];
    t.folder = s.folder(fname);
    if (!t.folder) {
        std::string names;
        for (auto& f : s.folders) { if (!names.empty()) names += ", "; names += f.name; }
        err = "\"" + fname + "\" is not an allowed folder" + (names.empty() ? std::string(" (no folder is allowed)") : " (allowed: " + names + ")");
        return false;
    }
    t.display = fname;
    for (size_t k = 1; k < parts.size(); k++) {
        const std::string& g = parts[k];
        if (g.empty() || g == "." || g == "..") { err = "path segments \"\", \".\" and \"..\" are not allowed"; return false; }
        for (unsigned char c : g)
            if (c < 0x20 || c == ':' || c == '*' || c == '?' || c == '"' || c == '<' || c == '>' || c == '|') {
                err = "invalid character in path"; return false;
            }
        if (g.back() == '.' || g.back() == ' ') { err = "a path segment may not end with a dot or a space"; return false; }
        if (winpath::device_name(widen(g))) { err = "\"" + g + "\" is a device name of Windows: not allowed in a path"; return false; }
        t.segs.push_back(g);
        t.display += "/" + g;
    }
    // the folder itself
    std::string fp = t.folder->path;
    for (auto& c : fp) if (c == '/') c = '\\';
    Handle r(CreateFileW(widen(fp).c_str(), FILE_READ_ATTRIBUTES, kShare, nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr));
    if (!r.ok()) { err = "the folder \"" + fname + "\" is not available"; return false; }
    t.root = final_path(r.h);
    if (t.root.empty()) { err = "the folder \"" + fname + "\" is not available"; return false; }
    return true;
}
std::wstring join(const std::wstring& base, const std::vector<std::string>& segs, size_t n) {
    std::wstring p = base;
    for (size_t k = 0; k < n && k < segs.size(); k++) { if (p.back() != L'\\') p += L'\\'; p += widen(segs[k]); }
    return p;
}
// Opens an existing object below the folder and checks where it really is: its links before the open, which could already
// contact another computer, and the final path after it.
Handle open_checked(const Target& t, DWORD access, std::string& err, std::wstring* fin = nullptr, DWORD disp = OPEN_EXISTING) {
    std::wstring p = join(t.root, t.segs, t.segs.size());
    if (!links_stay_inside(t.root, p)) { err = "path_not_allowed: " + t.display + " resolves outside the folder"; return Handle(); }
    Handle h(CreateFileW(p.c_str(), access, kShare, nullptr, disp, FILE_FLAG_BACKUP_SEMANTICS | winpath::kAnonymous, nullptr));
    if (!h.ok()) {
        DWORD e = GetLastError();
        err = e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND ? "not found: " + t.display
            : e == ERROR_ACCESS_DENIED ? "access denied: " + t.display
            : e == ERROR_SHARING_VIOLATION ? "the file is in use: " + t.display
            : "cannot open " + t.display + " (error " + std::to_string(e) + ")";
        return Handle();
    }
    std::wstring f = final_path(h.h);
    if (!within(f, t.root)) { err = "path_not_allowed: " + t.display + " resolves outside the folder"; return Handle(); }
    if (fin) *fin = f;
    return h;
}
bool is_dir_handle(HANDLE h) {
    BY_HANDLE_FILE_INFORMATION bi{};
    return GetFileInformationByHandle(h, &bi) && (bi.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY);
}
std::string lower_ascii(std::string s) { for (auto& c : s) c = (char)tolower((unsigned char)c); return s; }
std::string fmt_size(unsigned long long n) { return std::to_string(n); }

ToolOut deny_path(const std::string& err) {
    return ToolOut::error(err, err.rfind("path_not_allowed", 0) == 0 || err.find("not an allowed folder") != std::string::npos ||
                                   err.find("not allowed") != std::string::npos ? "path_not_allowed" : "");
}

struct Entry { std::string name; bool dir; unsigned long long size; bool link; };
std::vector<Entry> list_dir(const std::wstring& dir) {
    std::vector<Entry> v;
    WIN32_FIND_DATAW fd;
    std::wstring pat = dir;
    if (pat.back() != L'\\') pat += L'\\';
    pat += L'*';
    HANDLE f = FindFirstFileExW(pat.c_str(), FindExInfoBasic, &fd, FindExSearchNameMatch, nullptr, FIND_FIRST_EX_LARGE_FETCH);
    if (f == INVALID_HANDLE_VALUE) return v;
    do {
        std::wstring n = fd.cFileName;
        if (n == L"." || n == L"..") continue;
        Entry e;
        e.name = narrow(n);
        e.dir = (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0;
        e.link = (fd.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0;
        e.size = ((unsigned long long)fd.nFileSizeHigh << 32) | fd.nFileSizeLow;
        v.push_back(std::move(e));
    } while (FindNextFileW(f, &fd));
    FindClose(f);
    std::sort(v.begin(), v.end(), [](const Entry& a, const Entry& b) { return a.name < b.name; });
    return v;
}

bool read_handle(HANDLE h, unsigned long long offset, size_t max, std::string& out, unsigned long long& total) {
    LARGE_INTEGER sz{};
    if (!GetFileSizeEx(h, &sz)) return false;
    total = (unsigned long long)sz.QuadPart;
    out.clear();
    if (offset >= total) return true;
    size_t want = (size_t)std::min<unsigned long long>(max, total - offset);
    out.resize(want);
    LARGE_INTEGER off; off.QuadPart = (LONGLONG)offset;
    if (!SetFilePointerEx(h, off, nullptr, FILE_BEGIN)) return false;
    size_t got = 0;
    while (got < want) {
        DWORD rd = 0;
        DWORD chunk = (DWORD)std::min<size_t>(want - got, 1 << 24);
        if (!ReadFile(h, out.data() + got, chunk, &rd, nullptr)) return false;
        if (rd == 0) break;
        got += rd;
    }
    out.resize(got);
    return true;
}
bool looks_binary(std::string_view s) {
    size_t n = std::min<size_t>(s.size(), 8192);
    for (size_t k = 0; k < n; k++) if (s[k] == '\0') return true;
    return false;
}
bool high(std::string_view s) { return std::any_of(s.begin(), s.end(), [](char c) { return (unsigned char)c >= 128; }); }
bool valid_utf8(std::string_view s) { return !high(s) || tj::utf8_sanitize(s) == s; }
std::string from_1252(std::string_view s) {
    std::wstring w(s.size(), L'\0');
    w.resize((size_t)std::max(0, MultiByteToWideChar(1252, 0, s.data(), (int)s.size(), w.data(), (int)w.size())));
    return narrow(w);
}
bool utf16_mark(std::string_view s) { return s.substr(0, 2) == "\xFF\xFE" || s.substr(0, 2) == "\xFE\xFF"; }
std::string from_utf16(std::string_view s, bool big_endian) {
    std::wstring w;
    w.reserve(s.size() / 2);
    for (size_t k = 0; k + 1 < s.size(); k += 2) {
        const unsigned a = (unsigned char)s[k], b = (unsigned char)s[k + 1];
        w += (wchar_t)(big_endian ? a << 8 | b : b << 8 | a);
    }
    return narrow(w);
}
// lower case beyond a to z, for text with accents
std::string lower_text(std::string_view s) {
    std::wstring w = widen(std::string(s));
    if (!w.empty()) CharLowerBuffW(w.data(), (DWORD)w.size());
    return narrow(w);
}
// drop an incomplete UTF-8 sequence at the end (the next read starts there)
size_t utf8_clean_end(std::string_view s) {
    size_t n = s.size();
    size_t k = n;
    int back = 0;
    while (k > 0 && back < 4 && (((unsigned char)s[k - 1]) & 0xC0) == 0x80) { k--; back++; }
    if (k == 0) return n;
    unsigned char lead = (unsigned char)s[k - 1];
    int len = lead >= 0xF0 ? 4 : lead >= 0xE0 ? 3 : lead >= 0xC0 ? 2 : 1;
    if (len > 1 && back + 1 < len) return k - 1;
    return n;
}

} // namespace

std::string text_utf8(std::string data, std::string& enc) {
    enc.clear();
    if (utf16_mark(data)) { enc = "UTF-16"; return from_utf16(std::string_view(data).substr(2), data[0] == '\xFE'); }
    if (valid_utf8(data)) return data;
    enc = "Windows-1252";
    std::string o;
    o.reserve(data.size() + data.size() / 8);
    for (size_t a = 0; a < data.size();) {
        const size_t e = std::min(data.find('\n', a), data.size() - 1) + 1;
        const std::string_view l(data.data() + a, e - a);
        if (valid_utf8(l)) o += l; else o += from_1252(l);
        a = e;
    }
    return o;
}

bool glob_match(std::string_view p, std::string_view n) {
    size_t pi = 0, ni = 0, star = std::string_view::npos, mark = 0;
    while (ni < n.size()) {
        if (pi < p.size() && (p[pi] == '?' || tolower((unsigned char)p[pi]) == tolower((unsigned char)n[ni]))) { pi++; ni++; }
        else if (pi < p.size() && p[pi] == '*') { star = pi++; mark = ni; }
        else if (star != std::string_view::npos) { pi = star + 1; ni = ++mark; }
        else return false;
    }
    while (pi < p.size() && p[pi] == '*') pi++;
    return pi == p.size();
}

std::string fs_check_path(const Settings& s, std::string_view path, bool write, std::string& display) {
    Target t;
    std::string err;
    if (!split_path(s, path, t, err)) return err;
    display = t.display;
    if (write && !t.folder->write) return "path_not_allowed: the folder \"" + t.folder->name + "\" is read-only";
    if (write && t.segs.empty()) return "a file name is needed";
    // the person says yes to the name as it is shown: "photo<U+202E>gpj.bat" is shown as phototab.jpg
    if (write && net::misleading_chars(display, true)) return "the path holds characters that change the direction of the text: not allowed in the name of a file to write";
    return "";
}

std::string fs_resolve_dir(const Settings& s, std::string_view path, std::wstring& dir_final, std::wstring& root_final,
                           std::string& display) {
    Target t;
    std::string err;
    if (!split_path(s, path, t, err)) return err.find("not an allowed folder") != std::string::npos ? "path_not_allowed: " + err : err;
    display = t.display;
    root_final = t.root;
    Handle h = open_checked(t, FILE_READ_ATTRIBUTES, err, &dir_final);
    if (!h.ok()) return err;
    if (!is_dir_handle(h.h)) return t.display + " is a file, not a folder";
    return "";
}

std::string fs_read_bytes(const Settings& s, std::string_view path, size_t max, std::string& out, unsigned long long& size) {
    Target t;
    std::string err;
    out.clear();
    size = 0;
    if (!split_path(s, path, t, err)) return err;
    Handle h = open_checked(t, GENERIC_READ, err);
    if (!h.ok()) return err;
    if (is_dir_handle(h.h)) return t.display + " is a folder";
    if (!read_handle(h.h, 0, max, out, size)) return "cannot read " + t.display;
    if (size > max) return t.display + " is larger than the limit";
    return "";
}
std::vector<std::string> fs_names(const Settings& s, std::string_view path) {
    Target t;
    std::string err;
    std::wstring fin;
    std::vector<std::string> v;
    if (!split_path(s, path, t, err)) return v;
    Handle h = open_checked(t, FILE_READ_ATTRIBUTES, err, &fin);
    if (!h.ok() || !is_dir_handle(h.h)) return v;
    for (const Entry& e : list_dir(fin)) if (!e.link) v.push_back(e.dir ? e.name + "/" : e.name);
    return v;
}

// ------------------------------------------------------------------------------------------------ fs_list
ToolOut fs_list(const Settings& s, const tj::Value& args) {
    std::string path = args.str_or("path", "");
    if (path.empty()) {
        // no path: the allowed folders themselves
        std::string out;
        for (auto& f : s.folders) out += "d " + f.name + "/" + (f.write ? "  (writable)" : "") + "\n";
        if (out.empty()) return ToolOut::error("no folder is allowed", "path_not_allowed");
        return ToolOut::ok(out);
    }
    int depth = (int)std::clamp<int64_t>(args.int_or("depth", 1), 1, 6);
    Target t;
    std::string err;
    if (!split_path(s, path, t, err)) return deny_path(err);
    std::wstring fin;
    Handle h = open_checked(t, FILE_READ_ATTRIBUTES, err, &fin);
    if (!h.ok()) return deny_path(err);
    if (!is_dir_handle(h.h)) return ToolOut::error(t.display + " is a file, not a folder");
    std::string out;
    size_t count = 0;
    const size_t kMax = 2000;
    bool cut = false;
    std::function<void(const std::wstring&, const std::string&, int)> walk = [&](const std::wstring& dir, const std::string& rel, int d) {
        for (auto& e : list_dir(dir)) {
            if (count >= kMax) { cut = true; return; }
            count++;
            std::string name = rel + e.name;
            if (e.dir) {
                out += "d " + name + "/" + (e.link ? "  (link, not followed)" : "") + "\n";
                if (!e.link && d < depth) {
                    std::wstring sub = dir;
                    if (sub.back() != L'\\') sub += L'\\';
                    walk(sub + widen(e.name), name + "/", d + 1);
                }
            } else {
                out += "f " + name + " " + fmt_size(e.size) + (e.link ? "  (link)" : "") + "\n";
            }
        }
    };
    walk(fin, "", 1);
    if (cut) out += "[listing stopped after " + std::to_string(kMax) + " entries]\n";
    if (out.empty()) out = "(empty folder)\n";
    return ToolOut::ok(out);
}

// ------------------------------------------------------------------------------------------------ fs_read
ToolOut fs_read(const Settings& s, const tj::Value& args) {
    std::string path = args.str_or("path", "");
    if (path.empty()) return ToolOut::error("missing \"path\"");
    int64_t offset = std::max<int64_t>(0, args.int_or("offset", 0));
    int64_t max_bytes = std::clamp<int64_t>(args.int_or("max_bytes", 200000), 1, 1000000);
    Target t;
    std::string err;
    if (!split_path(s, path, t, err)) return deny_path(err);
    Handle h = open_checked(t, GENERIC_READ, err);
    if (!h.ok()) return deny_path(err);
    if (is_dir_handle(h.h)) return ToolOut::error(t.display + " is a folder: use fs_list");
    std::string data;
    unsigned long long total = 0;
    std::string mark, text, note;
    if (!read_handle(h.h, 0, 2, mark, total)) return ToolOut::error("cannot read " + t.display);
    const bool wide = utf16_mark(mark);
    if (wide) { offset = std::max<int64_t>(2, offset & ~1ll); max_bytes = std::max<int64_t>(4, max_bytes & ~1ll); }
    if (!read_handle(h.h, (unsigned long long)offset, (size_t)max_bytes, data, total)) return ToolOut::error("cannot read " + t.display);
    if (!wide && looks_binary(data)) return ToolOut::error(t.display + " looks like a binary file (it contains NUL bytes)");
    size_t keep = data.size();
    const bool more = (unsigned long long)offset + data.size() < total;
    if (wide) {
        const bool big = mark[0] == '\xFE';
        if (more && keep >= 4 && ((unsigned char)data[keep - (big ? 2 : 1)] & 0xFC) == 0xD8) keep -= 2;       // half of a character
        text = tj::utf8_sanitize(from_utf16(std::string_view(data).substr(0, keep), big));
        note = "\n[This file is UTF-16 text. fs_write stores UTF-8.]";
    } else {
        if (more) keep = utf8_clean_end(data);
        if (!keep) keep = data.size();
        size_t first = 0;                        // the part may begin inside a character
        while (offset > 0 && first < 3 && first < keep && ((unsigned char)data[first] & 0xC0) == 0x80) first++;
        if (valid_utf8(std::string_view(data).substr(first, keep - first))) text = tj::utf8_sanitize(std::string_view(data).substr(0, keep));
        else {
            text = tj::utf8_sanitize(text_utf8(data.substr(0, keep), note));
            note = "\n[This file is not UTF-8 text. It was read as Windows-1252: if its letters look wrong, it is in another encoding. fs_write stores UTF-8.]";
        }
    }
    unsigned long long next = (unsigned long long)offset + keep;
    if (next < total)
        text += "\n[" + std::to_string(total - next) + " more bytes: call fs_read with offset " + std::to_string(next) + "]";
    return ToolOut::ok(text + note);
}

// ------------------------------------------------------------------------------------------------ fs_search
// A character of a line for std::regex that ends the search when the time is over: "(a+)+b" can take for ever on one line.
struct TimedChar {
    using iterator_category = std::bidirectional_iterator_tag;
    using value_type = char;
    using difference_type = ptrdiff_t;
    using pointer = const char*;
    using reference = const char&;
    struct Clock { std::chrono::steady_clock::time_point end; unsigned n = 0; };
    const char* p = nullptr;
    Clock* c = nullptr;
    reference operator*() const {
        if (c && (++c->n & 4095) == 0 && std::chrono::steady_clock::now() > c->end) throw std::regex_error(std::regex_constants::error_complexity);
        return *p;
    }
    TimedChar& operator++() { ++p; return *this; }
    TimedChar operator++(int) { TimedChar t = *this; ++p; return t; }
    TimedChar& operator--() { --p; return *this; }
    TimedChar operator--(int) { TimedChar t = *this; --p; return t; }
    bool operator==(const TimedChar& o) const { return p == o.p; }
    bool operator!=(const TimedChar& o) const { return p != o.p; }
};
ToolOut fs_search(const Settings& s, const tj::Value& args) {
    std::string query = args.str_or("query", "");
    if (query.empty() || query.size() > 1000) return ToolOut::error("\"query\" must be 1..1000 characters");
    std::string glob = args.str_or("glob", "");
    bool use_regex = args.bool_or("regex", false);
    int max_results = (int)std::clamp<int64_t>(args.int_or("max_results", 50), 1, 500);
    std::regex re;
    if (use_regex) {
        try { re = std::regex(query, std::regex::ECMAScript | std::regex::icase); }
        catch (const std::regex_error& e) { return ToolOut::error(std::string("invalid regular expression: ") + e.what()); }
    }
    const bool accents = high(query);                          // then upper and lower case are those of Unicode
    std::string q = accents ? lower_text(query) : lower_ascii(query);
    std::vector<std::pair<std::wstring, std::string>> roots;    // final path, display prefix
    std::string path = args.str_or("path", "");
    std::string err;
    if (!path.empty()) {
        Target t;
        if (!split_path(s, path, t, err)) return deny_path(err);
        std::wstring fin;
        Handle h = open_checked(t, FILE_READ_ATTRIBUTES, err, &fin);
        if (!h.ok()) return deny_path(err);
        roots.push_back({fin, t.display});
    } else {
        for (auto& f : s.folders) {
            Target t;
            if (!split_path(s, f.name, t, err)) continue;
            roots.push_back({t.root, f.name});
        }
        if (roots.empty()) return ToolOut::error("no folder is allowed", "path_not_allowed");
    }
    auto t0 = std::chrono::steady_clock::now();
    TimedChar::Clock re_clock{t0 + std::chrono::seconds(15)};
    const unsigned long long kMaxFile = 64ull << 20, kMaxTotal = 512ull << 20;
    const size_t kMaxFiles = 50000;
    unsigned long long scanned = 0;
    size_t files = 0;
    int results = 0;
    std::string out, stop;
    // what was not searched, or not all of it, is said: "no match" alone would mean that the text is not there
    struct Missed { const char* why; size_t n = 0; std::string names; };
    Missed large{"larger than 64 MB"}, closed{"could not be opened (in use, or no permission)"}, other{"not plain text"}, cut{"with lines of which a regular expression sees only the first 4,000 characters"};
    auto miss = [](Missed& m, const std::string& disp) { if (++m.n <= 3) m.names += (m.n > 1 ? ", " : "") + disp; };
    auto line_holds = [&](std::string_view l) {
        if (!use_regex) return accents ? high(l) && lower_text(l).find(q) != std::string::npos : lower_ascii(std::string(l)).find(q) != std::string::npos;
        std::string_view m = l.substr(0, std::min<size_t>(l.size(), 4000));
        return std::regex_search(TimedChar{m.data(), &re_clock}, TimedChar{m.data() + m.size(), &re_clock}, re);
    };
    std::function<void(const std::wstring&, const std::string&)> scan_file = [&](const std::wstring& p, const std::string& disp) {
        Handle h(CreateFileW(p.c_str(), GENERIC_READ, kShare, nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr));
        if (!h.ok()) return miss(closed, disp);
        std::string data, dec;
        unsigned long long total = 0;
        LARGE_INTEGER z{};
        if (GetFileSizeEx(h.h, &z) && (unsigned long long)z.QuadPart > kMaxFile) return miss(large, disp);
        if (!read_handle(h.h, 0, (size_t)kMaxFile, data, total)) return miss(closed, disp);
        scanned += data.size();
        if (utf16_mark(data)) data = from_utf16(std::string_view(data).substr(2), data[0] == '\xFE');
        else if (looks_binary(data)) return miss(other, disp);
        const bool legacy = !valid_utf8(data);
        bool shortened = false;
        size_t line = 0, pos = 0;
        while (pos <= data.size() && results < max_results) {
            size_t e = data.find('\n', pos);
            if (e == std::string::npos) e = data.size();
            line++;
            std::string_view l(data.data() + pos, e - pos);
            if (!l.empty() && l.back() == '\r') l.remove_suffix(1);
            bool hit;
            try {
                hit = line_holds(l);
                if (legacy && !valid_utf8(l)) {                // an older encoding, line by line as in text_utf8()
                    dec = from_1252(l);
                    l = dec;
                    hit = hit || line_holds(l);
                }
            } catch (const std::regex_error&) { stop = "this regular expression takes too long, use a simpler one"; return; }
            shortened |= use_regex && !hit && l.size() > 4000;
            if (hit) {
                std::string text(l.substr(0, tj::utf8_prefix(l, 300)));
                size_t a = text.find_first_not_of(" \t");
                text = a == std::string::npos ? "" : text.substr(a);
                out += disp + ":" + std::to_string(line) + ": " + tj::utf8_sanitize(text) + "\n";
                results++;
            }
            pos = e + 1;
        }
        if (shortened) miss(cut, disp);
    };
    std::function<void(const std::wstring&, const std::string&)> walk = [&](const std::wstring& dir, const std::string& disp) {
        for (auto& e : list_dir(dir)) {
            if (results >= max_results || !stop.empty()) return;
            if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(15)) { stop = "time limit of 15 s"; return; }
            if (files >= kMaxFiles) { stop = "file limit"; return; }
            if (scanned >= kMaxTotal) { stop = "512 MB read"; return; }
            if (e.link) continue;      // links are not followed
            std::wstring p = dir;
            if (p.back() != L'\\') p += L'\\';
            p += widen(e.name);
            if (e.dir) { walk(p, disp + "/" + e.name); continue; }
            if (!glob.empty() && !glob_match(glob, e.name)) continue;
            files++;
            scan_file(p, disp + "/" + e.name);
        }
    };
    bool named = false;                                        // the path names one file
    for (auto& r : roots) {
        DWORD a = GetFileAttributesW(r.first.c_str());
        if (a != INVALID_FILE_ATTRIBUTES && !(a & FILE_ATTRIBUTE_DIRECTORY)) { named = true; scan_file(r.first, r.second); }
        else walk(r.first, r.second);
    }
    if (named)
        for (const Missed* m : {&large, &closed, &other}) if (m->n) return ToolOut::error(m->names + " was not searched: " + m->why);
    if (out.empty()) out = "no match\n";
    if (results >= max_results) out += "[stopped at max_results " + std::to_string(max_results) + "]\n";
    if (!stop.empty()) out += "[search stopped: " + stop + "]\n";
    for (const Missed* m : {&large, &closed, &other, &cut})
        if (m->n) out += std::string(m == &cut ? "[" : "[not searched: ") + std::to_string(m->n) + (m->n == 1 ? " file " : " files ") + m->why + ": " + m->names + (m->n > 3 ? ", ..." : "") + "]\n";
    return ToolOut::ok(out);
}

// ------------------------------------------------------------------------------------------------ fs_write
std::vector<std::string> fs_write_notes(const Settings& s, const tj::Value& args, std::string& refuse) {
    std::vector<std::string> v;
    std::string old, enc;
    unsigned long long size = 0;
    const std::string text = args.str_or("content", ""), mode = args.str_or("mode", "create"), path = args.str_or("path", "");
    refuse.clear();
    if (mode == "overwrite" || mode == "append") fs_read_bytes(s, path, 16u << 20, old, size);       // the first 16 MB say enough
    if (old.size() < size) old.resize(utf8_clean_end(old));
    const bool binary = !utf16_mark(old) && looks_binary(old);
    old = binary ? "" : text_utf8(std::move(old), enc);
    if (binary) v.push_back("The file that is there is not a text file.");
    else if (!enc.empty() && mode == "append") {
        if (enc == "UTF-16" || high(text))
            refuse = path + " is not UTF-8 text (" + enc + "): text added to it would be in another encoding and spoil the file. Read it with fs_read and write all of it with mode overwrite.";
    } else if (!enc.empty()) v.push_back("The file that is there is not UTF-8 text but in an older encoding. It is written as UTF-8 from now on.");
    if (text.find("\xEF\xBF\xBD") != std::string::npos && old.find("\xEF\xBF\xBD") == std::string::npos)
        v.push_back("The new text holds the sign U+FFFD, which stands for letters that could not be read: those letters would be lost.");
    return v;
}
ToolOut fs_write(const Settings& s, const tj::Value& args) {
    std::string path = args.str_or("path", "");
    const tj::Value* cv = args.get("content");
    if (path.empty()) return ToolOut::error("missing \"path\"");
    if (!cv || !cv->is_str()) return ToolOut::error("\"content\" must be a string");
    if (cv->s.size() > (16u << 20)) return ToolOut::error("\"content\" is larger than 16 MB");
    std::string mode = args.str_or("mode", "create");
    if (mode != "create" && mode != "overwrite" && mode != "append") return ToolOut::error("\"mode\" must be create, overwrite or append");
    Target t;
    std::string err;
    if (!split_path(s, path, t, err)) return deny_path(err);
    if (!t.folder->write) return ToolOut::error("path_not_allowed: the folder \"" + t.folder->name + "\" is read-only", "path_not_allowed");
    if (t.segs.empty()) return ToolOut::error("a file name is needed");
    if (!links_stay_inside(t.root, join(t.root, t.segs, t.segs.size())))
        return ToolOut::error("path_not_allowed: " + t.display + " resolves outside the folder", "path_not_allowed");
    // the parent directory must exist and be inside the folder
    std::wstring parent = join(t.root, t.segs, t.segs.size() - 1);
    Handle ph(CreateFileW(parent.c_str(), FILE_READ_ATTRIBUTES, kShare, nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr));
    if (!ph.ok()) return ToolOut::error("the parent folder of " + t.display + " does not exist");
    std::wstring pf = final_path(ph.h);
    if (!within(pf, t.root) || !is_dir_handle(ph.h)) return ToolOut::error("path_not_allowed: " + t.display + " resolves outside the folder", "path_not_allowed");
    std::wstring target = pf;
    if (target.back() != L'\\') target += L'\\';
    target += widen(t.segs.back());
    Handle fh;
    bool created = false;
    if (mode != "create") {
        fh = Handle(CreateFileW(target.c_str(), GENERIC_WRITE, kShare, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | winpath::kAnonymous, nullptr));
        if (fh.ok()) {
            std::wstring f = final_path(fh.h);
            if (!within(f, t.root)) return ToolOut::error("path_not_allowed: " + t.display + " resolves outside the folder", "path_not_allowed");
            BY_HANDLE_FILE_INFORMATION bi{};
            if (!GetFileInformationByHandle(fh.h, &bi)) return ToolOut::error("cannot open " + t.display + " for writing");
            if (bi.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) return ToolOut::error(t.display + " is a folder");
            if (bi.nNumberOfLinks > 1)           // a hard link: the same file has another name, perhaps outside the folder
                return ToolOut::error("path_not_allowed: " + t.display + " is the same file as another one (hard link), perhaps outside the folder: write a new file",
                                      "path_not_allowed");
        } else if (GetLastError() != ERROR_FILE_NOT_FOUND) {
            return ToolOut::error("cannot open " + t.display + " for writing (error " + std::to_string(GetLastError()) + ")");
        }
    }
    if (!fh.ok()) {
        fh = Handle(CreateFileW(target.c_str(), GENERIC_WRITE, kShare, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL | winpath::kAnonymous, nullptr));
        if (!fh.ok()) {
            DWORD e = GetLastError();
            if (e == ERROR_FILE_EXISTS || e == ERROR_ALREADY_EXISTS) return ToolOut::error(t.display + " exists: use mode \"overwrite\" or \"append\"");
            return ToolOut::error("cannot create " + t.display + " (error " + std::to_string(e) + ")");
        }
        created = true;
        std::wstring f = final_path(fh.h);
        if (!within(f, t.root)) return ToolOut::error("path_not_allowed: " + t.display + " resolves outside the folder", "path_not_allowed");
    }
    std::string text = cv->s, was;
    if (!created) {
        std::string refuse, old;
        unsigned long long size = 0;
        fs_write_notes(s, args, refuse);
        if (!refuse.empty()) return ToolOut::error(refuse);
        fs_read_bytes(s, path, 16u << 20, old, size);
        if (utf16_mark(old)) was = ", UTF-16 before and UTF-8 now";
        else if (!looks_binary(old)) {                         // its line ends and its first bytes are kept
            const auto lf = std::count(old.begin(), old.end(), '\n'), cr = std::count(old.begin(), old.end(), '\r');
            if (cr && lf < 2 * cr && old.find("\r\n") != std::string::npos && text.find('\r') == std::string::npos && text.find('\n') != std::string::npos) {
                std::string x;
                for (char c : text) { if (c == '\n') x += '\r'; x += c; }
                text = std::move(x);
                was = ", with the CR LF line ends it had";
            }
            if (mode == "overwrite" && old.compare(0, 3, "\xEF\xBB\xBF") == 0 && text.compare(0, 3, "\xEF\xBB\xBF") != 0) text.insert(0, "\xEF\xBB\xBF");
            if (mode == "overwrite" && !valid_utf8(std::string_view(old).substr(0, old.size() < size ? utf8_clean_end(old) : old.size()))) was += ", in an older encoding before and UTF-8 now";
        }
        LARGE_INTEGER z{};
        if (mode == "overwrite") {
            if (!SetFilePointerEx(fh.h, z, nullptr, FILE_BEGIN) || !SetEndOfFile(fh.h)) return ToolOut::error("cannot truncate " + t.display);
        } else {
            if (!SetFilePointerEx(fh.h, z, nullptr, FILE_END)) return ToolOut::error("cannot append to " + t.display);
        }
    }
    const std::string& c = text;
    size_t done = 0;
    while (done < c.size()) {
        DWORD w = 0;
        DWORD chunk = (DWORD)std::min<size_t>(c.size() - done, 1 << 24);
        if (!WriteFile(fh.h, c.data() + done, chunk, &w, nullptr) || w == 0) return ToolOut::error("write failed after " + std::to_string(done) + " bytes");
        done += w;
    }
    return ToolOut::ok("wrote " + std::to_string(done) + " bytes to " + t.display + (created ? " (new file)" : mode == "append" ? " (appended" + was + ")" : " (overwritten" + was + ")"));
}

} // namespace nc::tools
