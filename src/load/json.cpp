// json.cpp — recursive-descent JSON parser + small Win32 file helpers. See json.h for the behaviour contract.
#include "json.h"

#include <algorithm>
#include <charconv>

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <shellapi.h>

namespace nc {

namespace {

const size_t kIndexThreshold = 12;   // objects with more members get a sorted index
const int kMaxDepth = 256;

struct Parser {
    const char* base;
    const char* p;
    const char* end;

    [[noreturn]] void fail(const char* what) const { die("json: %s at byte %zu", what, (size_t)(p - base)); }

    void skip_ws() {
        while (p < end) {
            unsigned char c = (unsigned char)*p;
            if (c == ' ' || c == '\n' || c == '\r' || c == '\t') p++;
            else break;
        }
    }

    static int hex(unsigned char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    }

    u32 hex4() {
        if (end - p < 4) fail("truncated \\u escape");
        u32 v = 0;
        for (int k = 0; k < 4; k++) {
            int h = hex((unsigned char)p[k]);
            if (h < 0) fail("bad hex digit in \\u escape");
            v = (v << 4) | (u32)h;
        }
        p += 4;
        return v;
    }

    static void put_utf8(std::string& out, u32 cp) {
        if (cp < 0x80) {
            out.push_back((char)cp);
        } else if (cp < 0x800) {
            out.push_back((char)(0xC0 | (cp >> 6)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back((char)(0xE0 | (cp >> 12)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else {
            out.push_back((char)(0xF0 | (cp >> 18)));
            out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        }
    }

    // p points just after the opening quote; on return p is just after the closing quote
    void string(std::string& out) {
        const char* s = p;
        // fast path: no escapes
        while (p < end) {
            unsigned char c = (unsigned char)*p;
            if (c == '"') {
                out.assign(s, (size_t)(p - s));
                p++;
                return;
            }
            if (c == '\\') break;
            if (c < 0x20) fail("control character in string");
            p++;
        }
        if (p >= end) fail("unterminated string");
        out.assign(s, (size_t)(p - s));
        while (true) {
            if (p >= end) fail("unterminated string");
            unsigned char c = (unsigned char)*p;
            if (c == '"') { p++; return; }
            if (c < 0x20) fail("control character in string");
            if (c != '\\') {
                const char* r = p;
                while (p < end && *p != '"' && *p != '\\' && (unsigned char)*p >= 0x20) p++;
                out.append(r, (size_t)(p - r));
                continue;
            }
            p++;
            if (p >= end) fail("unterminated escape");
            char e = *p++;
            switch (e) {
            case '"': out.push_back('"'); break;
            case '\\': out.push_back('\\'); break;
            case '/': out.push_back('/'); break;
            case 'b': out.push_back('\b'); break;
            case 'f': out.push_back('\f'); break;
            case 'n': out.push_back('\n'); break;
            case 'r': out.push_back('\r'); break;
            case 't': out.push_back('\t'); break;
            case 'u': {
                u32 cp = hex4();
                if (cp >= 0xD800 && cp <= 0xDBFF) {
                    // high surrogate: needs \uDC00..\uDFFF right after it
                    if (end - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                        const char* save = p;
                        p += 2;
                        u32 lo = hex4();
                        if (lo >= 0xDC00 && lo <= 0xDFFF) {
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        } else {
                            p = save;      // not a low surrogate: re-read it as its own escape
                            cp = 0xFFFD;
                        }
                    } else {
                        cp = 0xFFFD;
                    }
                } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                    cp = 0xFFFD;           // unpaired low surrogate
                }
                put_utf8(out, cp);
                break;
            }
            default:
                p--;
                fail("invalid escape");
            }
        }
    }

    void number(Json& out) {
        const char* s = p;
        bool neg = false;
        if (p < end && *p == '-') { neg = true; p++; }
        if (p >= end || *p < '0' || *p > '9') fail("invalid number");
        const char* d0 = p;
        if (*p == '0') {
            p++;
            if (p < end && *p >= '0' && *p <= '9') fail("leading zero in number");
        } else {
            while (p < end && *p >= '0' && *p <= '9') p++;
        }
        size_t ndig = (size_t)(p - d0);
        bool is_float = false;
        if (p < end && *p == '.') {
            is_float = true;
            p++;
            if (p >= end || *p < '0' || *p > '9') fail("digit expected after '.'");
            while (p < end && *p >= '0' && *p <= '9') p++;
        }
        if (p < end && (*p == 'e' || *p == 'E')) {
            is_float = true;
            p++;
            if (p < end && (*p == '+' || *p == '-')) p++;
            if (p >= end || *p < '0' || *p > '9') fail("digit expected in exponent");
            while (p < end && *p >= '0' && *p <= '9') p++;
        }
        out.t = Json::NUM;
        if (!is_float) {
            if (ndig <= 18) {
                i64 v = 0;
                for (const char* q = d0; q < d0 + ndig; q++) v = v * 10 + (*q - '0');
                out.int_ = true;
                out.i = neg ? -v : v;
                return;
            }
            i64 v = 0;
            auto r = std::from_chars(s, p, v);
            if (r.ec == std::errc() && r.ptr == p) {
                out.int_ = true;
                out.i = v;
                return;
            }
            // does not fit an int64: fall through to double
        }
        double v = 0.0;
        auto r = std::from_chars(s, p, v);
        if (r.ptr != p) { p = s; fail("invalid number"); }
        if (r.ec == std::errc::result_out_of_range) {
            // from_chars leaves v unmodified on overflow/underflow: saturate like strtod
            bool tiny = false;
            for (const char* q = s; q < p; q++)
                if (*q == 'e' || *q == 'E') { tiny = (q + 1 < p && q[1] == '-'); break; }
            v = tiny ? 0.0 : HUGE_VAL;
            if (neg) v = -v;
        }
        out.int_ = false;
        out.d = v;
    }

    void literal(const char* word, size_t n) {
        if ((size_t)(end - p) < n || memcmp(p, word, n) != 0) fail("invalid literal");
        p += n;
    }

    void build_index(Json& o) {
        size_t n = o.keys.size();
        if (n <= kIndexThreshold) {
            for (size_t a = 1; a < n; a++)
                for (size_t c = 0; c < a; c++)
                    if (o.keys[a] == o.keys[c]) die("json: duplicate object key \"%s\"", o.keys[a].c_str());
            return;
        }
        o.index.resize(n);
        for (size_t k = 0; k < n; k++) o.index[k] = (u32)k;
        std::sort(o.index.begin(), o.index.end(), [&](u32 a, u32 c) { return o.keys[a] < o.keys[c]; });
        for (size_t k = 1; k < n; k++)
            if (o.keys[o.index[k]] == o.keys[o.index[k - 1]])
                die("json: duplicate object key \"%s\"", o.keys[o.index[k]].c_str());
    }

    void value(Json& out, int depth) {
        skip_ws();
        if (p >= end) fail("unexpected end of input");
        char c = *p;
        switch (c) {
        case '{': {
            if (depth >= kMaxDepth) fail("nesting too deep");
            p++;
            out.t = Json::OBJ;
            skip_ws();
            if (p < end && *p == '}') { p++; return; }
            while (true) {
                skip_ws();
                if (p >= end || *p != '"') fail("object key expected");
                p++;
                out.keys.emplace_back();
                string(out.keys.back());
                skip_ws();
                if (p >= end || *p != ':') fail("':' expected");
                p++;
                out.items.emplace_back();
                value(out.items.back(), depth + 1);
                skip_ws();
                if (p >= end) fail("unterminated object");
                if (*p == ',') { p++; continue; }
                if (*p == '}') { p++; break; }
                fail("',' or '}' expected");
            }
            build_index(out);
            return;
        }
        case '[': {
            if (depth >= kMaxDepth) fail("nesting too deep");
            p++;
            out.t = Json::ARR;
            skip_ws();
            if (p < end && *p == ']') { p++; return; }
            while (true) {
                out.items.emplace_back();
                value(out.items.back(), depth + 1);
                skip_ws();
                if (p >= end) fail("unterminated array");
                if (*p == ',') { p++; continue; }
                if (*p == ']') { p++; break; }
                fail("',' or ']' expected");
            }
            return;
        }
        case '"':
            p++;
            out.t = Json::STR;
            string(out.s);
            return;
        case 't':
            literal("true", 4);
            out.t = Json::BOOL;
            out.b = true;
            return;
        case 'f':
            literal("false", 5);
            out.t = Json::BOOL;
            out.b = false;
            return;
        case 'n':
            literal("null", 4);
            out.t = Json::NUL;
            return;
        default:
            if (c == '-' || (c >= '0' && c <= '9')) { number(out); return; }
            fail("unexpected character");
        }
    }
};

const char* type_name(Json::Type t) {
    switch (t) {
    case Json::NUL: return "null";
    case Json::BOOL: return "bool";
    case Json::NUM: return "number";
    case Json::STR: return "string";
    case Json::ARR: return "array";
    case Json::OBJ: return "object";
    }
    return "?";
}

} // namespace

// ------------------------------------------------------------------------------------------------ accessors
const Json* Json::find(std::string_view key) const {
    if (t != OBJ) return nullptr;
    if (index.empty()) {
        for (size_t k = 0; k < keys.size(); k++)
            if (std::string_view(keys[k]) == key) return &items[k];
        return nullptr;
    }
    size_t lo = 0, hi = index.size();
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        int c = std::string_view(keys[index[mid]]).compare(key);
        if (c == 0) return &items[index[mid]];
        if (c < 0) lo = mid + 1;
        else hi = mid;
    }
    return nullptr;
}

const Json& Json::at(std::string_view key) const {
    if (t != OBJ) die("json: at(\"%.*s\") on a %s", (int)key.size(), key.data(), type_name(t));
    const Json* j = find(key);
    if (!j) die("json: missing key \"%.*s\"", (int)key.size(), key.data());
    return *j;
}

const Json& Json::at_index(size_t k) const {
    if (t != ARR && t != OBJ) die("json: at(%zu) on a %s", k, type_name(t));
    if (k >= items.size()) die("json: index %zu out of range (size %zu)", k, items.size());
    return items[k];
}

const std::string& Json::key(size_t k) const {
    if (t != OBJ) die("json: key(%zu) on a %s", k, type_name(t));
    if (k >= keys.size()) die("json: key index %zu out of range (size %zu)", k, keys.size());
    return keys[k];
}

const std::string& Json::as_string() const {
    if (t != STR) die("json: string expected, got %s", type_name(t));
    return s;
}

double Json::as_double() const {
    if (t != NUM) die("json: number expected, got %s", type_name(t));
    return int_ ? (double)i : d;
}

i64 Json::as_i64() const {
    if (t != NUM) die("json: integer expected, got %s", type_name(t));
    if (int_) return i;
    if (d >= -9.2e18 && d <= 9.2e18 && d == std::floor(d)) return (i64)d;
    die("json: integer expected, got %.17g", d);
}

bool Json::as_bool() const {
    if (t != BOOL) die("json: bool expected, got %s", type_name(t));
    return b;
}

i64 Json::i64_or(std::string_view key, i64 dflt) const {
    const Json* j = find(key);
    return (j && !j->is_null()) ? j->as_i64() : dflt;
}
double Json::double_or(std::string_view key, double dflt) const {
    const Json* j = find(key);
    return (j && !j->is_null()) ? j->as_double() : dflt;
}
bool Json::bool_or(std::string_view key, bool dflt) const {
    const Json* j = find(key);
    return (j && !j->is_null()) ? j->as_bool() : dflt;
}
std::string Json::string_or(std::string_view key, const std::string& dflt) const {
    const Json* j = find(key);
    return (j && !j->is_null()) ? j->as_string() : dflt;
}

// ------------------------------------------------------------------------------------------------ parse
Json Json::parse(const char* p, size_t n) {
    Parser ps{p, p, p + n};
    if (n >= 3 && (unsigned char)p[0] == 0xEF && (unsigned char)p[1] == 0xBB && (unsigned char)p[2] == 0xBF) ps.p += 3;
    Json root;
    ps.value(root, 0);
    ps.skip_ws();
    if (ps.p != ps.end) ps.fail("trailing characters after the JSON value");
    return root;
}

Json Json::parse_file(const std::string& path) {
    std::vector<char> buf;
    if (!read_file(path, buf)) die("json: cannot open %s", path.c_str());
    return parse(buf.data(), buf.size());
}

// ------------------------------------------------------------------------------------------------ files
static std::wstring g_start_dir;            // written once, before there are other threads
void pin_start_dir(bool on) {
    g_start_dir.clear();
    const DWORD need = on ? GetCurrentDirectoryW(0, nullptr) : 0;
    if (!need) return;
    std::wstring d((size_t)need, L'\0');
    const DWORD got = GetCurrentDirectoryW(need, d.data());
    if (got == 0 || got >= need) return;
    d.resize((size_t)got);
    if (d.back() != L'\\') d += L'\\';
    g_start_dir = d;
}
// a relative path (backslashes) from the start folder on
static std::wstring from_start(const std::wstring& w) {
    if (g_start_dir.empty() || w.empty() || (w.size() > 1 && (w[1] == L':' || (w[0] == L'\\' && w[1] == L'\\')))) return w;
    wchar_t dev[16];                        // NUL, CON, ...
    const DWORD n = GetFullPathNameW(w.c_str(), 16, dev, nullptr);
    if (n > 0 && n < 16 && !wcsncmp(dev, L"\\\\.\\", 4)) return w;
    if (w[0] == L'\\') return g_start_dir[1] == L':' ? g_start_dir.substr(0, 2) + w : w;
    return g_start_dir + w;
}
static std::string utf8_of(const wchar_t* w, int n) {
    std::string s((size_t)n * 3, '\0');
    s.resize(n ? (size_t)WideCharToMultiByte(CP_UTF8, 0, w, n, s.data(), (int)s.size(), nullptr, nullptr) : 0);
    return s;
}
std::string env_utf8(const char* name) {
    const std::wstring key(name, name + strlen(name));
    std::wstring v(256, L'\0');
    for (;;) {
        const DWORD n = GetEnvironmentVariableW(key.c_str(), v.data(), (DWORD)v.size());
        if (n < v.size()) return utf8_of(v.data(), (int)n);
        v.resize(n);
    }
}
std::vector<std::string> args_utf8() {
    int n = 0;
    wchar_t** w = CommandLineToArgvW(GetCommandLineW(), &n);
    if (!w) die("CommandLineToArgvW failed");
    std::vector<std::string> v;
    for (int i = 1; i < n; i++) v.push_back(utf8_of(w[i], (int)wcslen(w[i])));
    LocalFree(w);
    return v;
}
std::string full_path(const std::string& utf8_path) {
    const std::wstring w = widen_path(utf8_path);
    wchar_t b[4096];
    const DWORD n = w.empty() || w.compare(0, 4, L"\\\\?\\") == 0 ? 0 : GetFullPathNameW(w.c_str(), 4096, b, nullptr);
    if (n == 0 || n >= 4096) return utf8_path;
    return utf8_of(b, (int)n);
}

std::wstring widen_path(const std::string& utf8_path) {
    std::wstring w;
    if (!utf8_path.empty()) {
        int n = MultiByteToWideChar(CP_UTF8, 0, utf8_path.data(), (int)utf8_path.size(), nullptr, 0);
        if (n <= 0) die("invalid UTF-8 in path %s", utf8_path.c_str());
        w.resize((size_t)n);
        MultiByteToWideChar(CP_UTF8, 0, utf8_path.data(), (int)utf8_path.size(), w.data(), n);
    }
    for (auto& c : w)
        if (c == L'/') c = L'\\';
    bool prefixed = w.size() >= 4 && w[0] == L'\\' && w[1] == L'\\' && (w[2] == L'?' || w[2] == L'.') && w[3] == L'\\';
    if (prefixed || w.empty()) return w;
    w = from_start(w);
    // Long paths. Without a prefix Win32 refuses paths of MAX_PATH (260; 248 for directories) or more characters; the
    // \\?\ prefix lifts that limit but also switches OFF every normalisation ("." and ".." segments, doubled
    // separators, relative paths), so the prefix may only be put in front of the fully resolved absolute path.
    // What counts is the length of the RESOLVED path: a relative path can be long once the current directory is
    // prepended, and a long spelling with "." segments can resolve to a short one.
    DWORD need = GetFullPathNameW(w.c_str(), 0, nullptr, nullptr);        // accepts inputs longer than MAX_PATH
    if (need == 0) return w;
    std::wstring full((size_t)need, L'\0');
    DWORD got = GetFullPathNameW(w.c_str(), need, full.data(), nullptr);
    if (got == 0 || got >= need) return w;
    full.resize((size_t)got);
    if (full.size() < 248) return w.size() < 248 ? w : full;              // short once resolved: no prefix needed
    if (full.size() >= 2 && full[0] == L'\\' && full[1] == L'\\') return L"\\\\?\\UNC\\" + full.substr(2);   // \\server\share\...
    return L"\\\\?\\" + full;
}

bool file_exists(const std::string& path) {
    DWORD a = GetFileAttributesW(widen_path(path).c_str());
    return a != INVALID_FILE_ATTRIBUTES && !(a & FILE_ATTRIBUTE_DIRECTORY);
}

bool read_file(const std::string& path, std::vector<char>& out) {
    HANDLE h = CreateFileW(widen_path(path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(h, &sz)) die("cannot get the size of %s (error %lu)", path.c_str(), GetLastError());
    if ((u64)sz.QuadPart > ((u64)1 << 31)) die("%s is too large to read whole (%lld bytes)", path.c_str(), sz.QuadPart);
    std::vector<char> buf((size_t)sz.QuadPart);
    size_t done = 0;
    while (done < buf.size()) {
        DWORD want = (DWORD)std::min<size_t>(buf.size() - done, (size_t)1 << 26), got = 0;
        if (!ReadFile(h, buf.data() + done, want, &got, nullptr))
            die("read error in %s at offset %zu (error %lu)", path.c_str(), done, GetLastError());
        if (got == 0) die("unexpected end of file in %s at offset %zu", path.c_str(), done);
        done += got;
    }
    CloseHandle(h);
    out.swap(buf);
    return true;
}

} // namespace nc
