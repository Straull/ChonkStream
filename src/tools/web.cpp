// web.cpp - see web.h.
#include "web.h"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <winhttp.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cctype>
#include <cstring>
#include <mutex>

namespace nc::tools {

static std::atomic<bool> g_allow_loopback{false};
void web_allow_loopback_for_tests(bool on) { g_allow_loopback.store(on); }

// ------------------------------------------------------------------------------------------------ WinHTTP at run time
namespace {
struct WinHttp {
    bool ok = false;
    decltype(&::WinHttpOpen) Open = nullptr;
    decltype(&::WinHttpConnect) Connect = nullptr;
    decltype(&::WinHttpOpenRequest) OpenRequest = nullptr;
    decltype(&::WinHttpSetOption) SetOption = nullptr;
    decltype(&::WinHttpQueryOption) QueryOption = nullptr;
    decltype(&::WinHttpSetTimeouts) SetTimeouts = nullptr;
    decltype(&::WinHttpSendRequest) SendRequest = nullptr;
    decltype(&::WinHttpReceiveResponse) ReceiveResponse = nullptr;
    decltype(&::WinHttpQueryHeaders) QueryHeaders = nullptr;
    decltype(&::WinHttpQueryDataAvailable) QueryDataAvailable = nullptr;
    decltype(&::WinHttpReadData) ReadData = nullptr;
    decltype(&::WinHttpCloseHandle) CloseHandle = nullptr;
};
const WinHttp& winhttp() {
    static WinHttp w;
    static std::once_flag once;
    std::call_once(once, [] {
        wchar_t sys[MAX_PATH];
        UINT n = GetSystemDirectoryW(sys, MAX_PATH);
        if (n == 0 || n >= MAX_PATH) return;
        std::wstring p = std::wstring(sys, n) + L"\\winhttp.dll";
        HMODULE m = LoadLibraryExW(p.c_str(), nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!m) return;
#define NC_WH(field, name) w.field = (decltype(w.field))(void*)GetProcAddress(m, name); if (!w.field) return;
        NC_WH(Open, "WinHttpOpen") NC_WH(Connect, "WinHttpConnect") NC_WH(OpenRequest, "WinHttpOpenRequest")
        NC_WH(SetOption, "WinHttpSetOption") NC_WH(QueryOption, "WinHttpQueryOption") NC_WH(SetTimeouts, "WinHttpSetTimeouts")
        NC_WH(SendRequest, "WinHttpSendRequest") NC_WH(ReceiveResponse, "WinHttpReceiveResponse")
        NC_WH(QueryHeaders, "WinHttpQueryHeaders") NC_WH(QueryDataAvailable, "WinHttpQueryDataAvailable")
        NC_WH(ReadData, "WinHttpReadData") NC_WH(CloseHandle, "WinHttpCloseHandle")
#undef NC_WH
        w.ok = true;
    });
    return w;
}
struct HInet {
    HINTERNET h = nullptr;
    ~HInet() { if (h) winhttp().CloseHandle(h); }
};

std::string lower(std::string s) { for (auto& c : s) c = (char)tolower((unsigned char)c); return s; }

// ------------------------------------------------------------------------------------------------ addresses
bool v4_public(const unsigned char* a, bool allow_loop) {
    unsigned b0 = a[0], b1 = a[1], b2 = a[2];
    if (b0 == 127) return allow_loop;
    if (b0 == 0 || b0 == 10 || b0 >= 224) return false;
    if (b0 == 100 && (b1 & 0xC0) == 64) return false;
    if (b0 == 169 && b1 == 254) return false;
    if (b0 == 172 && (b1 & 0xF0) == 16) return false;
    if (b0 == 192 && b1 == 168) return false;
    if (b0 == 192 && b1 == 0 && (b2 == 0 || b2 == 2)) return false;
    if (b0 == 198 && (b1 & 0xFE) == 18) return false;
    if (b0 == 198 && b1 == 51 && b2 == 100) return false;
    if (b0 == 203 && b1 == 0 && b2 == 113) return false;
    return true;
}
bool v6_public(const unsigned char* a, bool allow_loop) {
    static const unsigned char zero[16] = {};
    if (memcmp(a, zero, 15) == 0 && (a[15] == 0 || a[15] == 1)) return a[15] == 1 ? allow_loop : false;
    // ::ffff:a.b.c.d and ::a.b.c.d (deprecated compatible form)
    if (memcmp(a, zero, 10) == 0 && ((a[10] == 0xff && a[11] == 0xff) || (a[10] == 0 && a[11] == 0))) return v4_public(a + 12, allow_loop);
    if (a[0] == 0x00 && a[1] == 0x64 && a[2] == 0xff && a[3] == 0x9b) return v4_public(a + 12, allow_loop);   // NAT64
    if (a[0] == 0x20 && a[1] == 0x02) return v4_public(a + 2, false);                                         // 6to4
    if ((a[0] & 0xFE) == 0xFC) return false;               // ULA
    if (a[0] == 0xFE && (a[1] & 0xC0) == 0x80) return false;  // link-local
    if (a[0] == 0xFE && (a[1] & 0xC0) == 0xC0) return false;  // site-local
    if (a[0] == 0xFF) return false;                        // multicast
    if (a[0] == 0x20 && a[1] == 0x01 && a[2] == 0x0d && a[3] == 0xb8) return false;   // documentation
    if (a[0] == 0x01 && a[1] == 0x00 && memcmp(a + 2, zero, 6) == 0) return false;    // discard 100::/64
    return true;
}
bool sockaddr_public(const sockaddr* sa, bool allow_private, bool allow_loop) {
    if (allow_private) return true;
    if (sa->sa_family == AF_INET) return v4_public((const unsigned char*)&((const sockaddr_in*)sa)->sin_addr, allow_loop);
    if (sa->sa_family == AF_INET6) return v6_public((const unsigned char*)&((const sockaddr_in6*)sa)->sin6_addr, allow_loop);
    return false;
}
bool resolve_public(const std::string& host, bool allow_private, bool allow_loop, std::string& err) {
    static std::once_flag wsa;
    std::call_once(wsa, [] { WSADATA d; WSAStartup(MAKEWORD(2, 2), &d); });
    addrinfoW hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    addrinfoW* res = nullptr;
    if (GetAddrInfoW(widen(host).c_str(), nullptr, &hints, &res) != 0 || !res) { err = "cannot resolve " + host; return false; }
    bool ok = true;
    for (addrinfoW* p = res; p; p = p->ai_next)
        if (!sockaddr_public(p->ai_addr, allow_private, allow_loop)) ok = false;
    FreeAddrInfoW(res);
    if (!ok) err = host + " resolves to a local or private address: refused";
    return ok;
}

std::string pct_encode_unsafe(std::string_view s) {
    static const char* hx = "0123456789ABCDEF";
    std::string o;
    for (unsigned char c : s) {
        if (c <= 0x20 || c >= 0x7F || c == '"' || c == '<' || c == '>' || c == '\\' || c == '^' || c == '`' || c == '{' || c == '|' || c == '}') {
            o += '%'; o += hx[c >> 4]; o += hx[c & 15];
        } else o += (char)c;
    }
    return o;
}
std::string url_encode_component(std::string_view s) {
    static const char* hx = "0123456789ABCDEF";
    std::string o;
    for (unsigned char c : s) {
        if (isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') o += (char)c;
        else { o += '%'; o += hx[c >> 4]; o += hx[c & 15]; }
    }
    return o;
}

std::wstring query_header(HINTERNET req, DWORD what) {
    const WinHttp& w = winhttp();
    DWORD len = 0;
    w.QueryHeaders(req, what, WINHTTP_HEADER_NAME_BY_INDEX, nullptr, &len, WINHTTP_NO_HEADER_INDEX);
    if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || len == 0) return {};
    std::wstring buf(len / sizeof(wchar_t) + 1, L'\0');
    if (!w.QueryHeaders(req, what, WINHTTP_HEADER_NAME_BY_INDEX, buf.data(), &len, WINHTTP_NO_HEADER_INDEX)) return {};
    buf.resize(len / sizeof(wchar_t));
    return buf;
}

std::string resolve_location(const Url& base, const std::string& loc) {
    std::string l = loc;
    std::string ll = lower(l);
    if (ll.rfind("http://", 0) == 0 || ll.rfind("https://", 0) == 0) return l;
    if (l.rfind("//", 0) == 0) return base.scheme + ":" + l;
    std::string origin = base.scheme + "://" + (base.host.find(':') != std::string::npos ? "[" + base.host + "]" : base.host);
    bool dflt = (base.scheme == "http" && base.port == 80) || (base.scheme == "https" && base.port == 443);
    if (!dflt) origin += ":" + std::to_string(base.port);
    if (!l.empty() && l[0] == '/') return origin + l;
    std::string dir = base.path_query.substr(0, base.path_query.find('?'));
    dir = dir.substr(0, dir.rfind('/') + 1);
    if (dir.empty()) dir = "/";
    return origin + dir + l;
}

} // namespace

std::string Url::str() const {
    std::string h = host.find(':') != std::string::npos ? "[" + host + "]" : host;
    bool dflt = (scheme == "http" && port == 80) || (scheme == "https" && port == 443);
    return scheme + "://" + h + (dflt ? "" : ":" + std::to_string(port)) + path_query;
}

bool parse_url(std::string_view s, Url& u, std::string& err) {
    u = Url();
    size_t a = s.find_first_not_of(" \t\r\n");
    size_t b = s.find_last_not_of(" \t\r\n");
    if (a == std::string_view::npos) { err = "empty URL"; return false; }
    s = s.substr(a, b - a + 1);
    if (s.size() > 8192) { err = "URL too long"; return false; }
    size_t c = s.find("://");
    if (c == std::string_view::npos) { err = "not an absolute URL"; return false; }
    u.scheme = lower(std::string(s.substr(0, c)));
    if (u.scheme != "http" && u.scheme != "https") { err = "only http and https URLs are fetched"; return false; }
    std::string_view rest = s.substr(c + 3);
    size_t e = rest.find_first_of("/?#");
    std::string_view auth = rest.substr(0, e);
    std::string_view tail = e == std::string_view::npos ? std::string_view() : rest.substr(e);
    if (auth.find('@') != std::string_view::npos) { err = "URLs with a user name or password are refused"; return false; }
    std::string_view hostp = auth, portp;
    if (!auth.empty() && auth[0] == '[') {
        size_t r = auth.find(']');
        if (r == std::string_view::npos) { err = "bad IPv6 address in URL"; return false; }
        hostp = auth.substr(1, r - 1);
        if (r + 1 < auth.size()) {
            if (auth[r + 1] != ':') { err = "bad URL authority"; return false; }
            portp = auth.substr(r + 2);
        }
    } else {
        size_t k = auth.rfind(':');
        if (k != std::string_view::npos) { hostp = auth.substr(0, k); portp = auth.substr(k + 1); }
    }
    u.host = lower(std::string(hostp));
    if (u.host.empty()) { err = "URL without a host"; return false; }
    for (char ch : u.host)
        if (!(isalnum((unsigned char)ch) || ch == '-' || ch == '.' || ch == ':' || ch == '_' || (unsigned char)ch >= 0x80)) {
            err = "bad character in host name"; return false;
        }
    u.port = u.scheme == "https" ? 443 : 80;
    if (!portp.empty()) {
        if (portp.size() > 5) { err = "bad port"; return false; }
        int p = 0;
        for (char ch : portp) { if (!isdigit((unsigned char)ch)) { err = "bad port"; return false; } p = p * 10 + (ch - '0'); }
        if (p < 1 || p > 65535) { err = "bad port"; return false; }
        u.port = p;
    }
    std::string t(tail.substr(0, tail.find('#')));
    if (t.empty() || t[0] != '/') t = "/" + t;
    u.path_query = pct_encode_unsafe(t);
    return true;
}

// ------------------------------------------------------------------------------------------------ GET
bool http_get(const std::string& url0, const FetchOptions& o, FetchResult& r, std::string& err) {
    const WinHttp& w = winhttp();
    if (!w.ok) { err = "WinHTTP is not available on this system"; return false; }
    r = FetchResult();
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(o.timeout_ms);
    auto left_ms = [&]() -> int {
        auto d = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now()).count();
        return (int)std::max<long long>(1, d);
    };
    const bool loop_ok = g_allow_loopback.load();
    HInet ses;
    ses.h = w.Open(L"Mozilla/5.0 (compatible; nc-web-fetch/1.2)", WINHTTP_ACCESS_TYPE_NO_PROXY, WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
    if (!ses.h) { err = "WinHttpOpen failed"; return false; }
    std::string cur = url0;
    std::string first_host;
    for (int hop = 0; hop <= o.max_redirects; hop++) {
        Url u;
        if (!parse_url(cur, u, err)) return false;
        if (hop == 0) first_host = u.host;
        else if (u.host != first_host && !(o.host_ok && o.host_ok(u.host))) {
            r.redirect_blocked = u.str();
            r.url = u.str();
            return true;
        }
        if (!resolve_public(u.host, o.allow_private, loop_ok, err)) return false;
        int t = left_ms();
        w.SetTimeouts(ses.h, t, t, t, t);
        HInet con;
        con.h = w.Connect(ses.h, widen(u.host).c_str(), (INTERNET_PORT)u.port, 0);
        if (!con.h) { err = "cannot connect to " + u.host; return false; }
        HInet req;
        req.h = w.OpenRequest(con.h, L"GET", widen(u.path_query).c_str(), nullptr, WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES,
                              u.scheme == "https" ? WINHTTP_FLAG_SECURE : 0);
        if (!req.h) { err = "WinHttpOpenRequest failed"; return false; }
        DWORD v = WINHTTP_DISABLE_REDIRECTS;
        w.SetOption(req.h, WINHTTP_OPTION_DISABLE_FEATURE, &v, sizeof v);
        v = WINHTTP_DISABLE_COOKIES;
        w.SetOption(req.h, WINHTTP_OPTION_DISABLE_FEATURE, &v, sizeof v);
        v = WINHTTP_AUTOLOGON_SECURITY_LEVEL_HIGH;
        w.SetOption(req.h, WINHTTP_OPTION_AUTOLOGON_POLICY, &v, sizeof v);
#ifdef WINHTTP_OPTION_DECOMPRESSION
        v = WINHTTP_DECOMPRESSION_FLAG_ALL;
        w.SetOption(req.h, WINHTTP_OPTION_DECOMPRESSION, &v, sizeof v);
#endif
        const wchar_t* hdrs = L"Accept: text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.5\r\nAccept-Language: en;q=0.9,*;q=0.5\r\n";
        if (!w.SendRequest(req.h, hdrs, (DWORD)-1L, WINHTTP_NO_REQUEST_DATA, 0, 0, 0) || !w.ReceiveResponse(req.h, nullptr)) {
            DWORD e = GetLastError();
            err = e == ERROR_WINHTTP_TIMEOUT ? "the request timed out"
                : e == ERROR_WINHTTP_SECURE_FAILURE ? "TLS certificate or handshake failure"
                : e == ERROR_WINHTTP_NAME_NOT_RESOLVED ? "cannot resolve " + u.host
                : e == ERROR_WINHTTP_CANNOT_CONNECT ? "cannot connect to " + u.host
                : "request failed (WinHTTP error " + std::to_string(e) + ")";
            return false;
        }
        // the address really used (DNS rebinding check)
        WINHTTP_CONNECTION_INFO ci{};
        DWORD cl = sizeof ci;
        ci.cbSize = sizeof ci;
        if (!w.QueryOption(req.h, WINHTTP_OPTION_CONNECTION_INFO, &ci, &cl)) { err = "cannot read the connection address"; return false; }
        if (!sockaddr_public((const sockaddr*)&ci.RemoteAddress, o.allow_private, loop_ok)) {
            err = u.host + " connected to a local or private address: refused"; return false;
        }
        DWORD status = 0, sl = sizeof status;
        w.QueryHeaders(req.h, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER, WINHTTP_HEADER_NAME_BY_INDEX, &status, &sl, WINHTTP_NO_HEADER_INDEX);
        r.status = (int)status;
        r.url = u.str();
        if (status == 301 || status == 302 || status == 303 || status == 307 || status == 308) {
            std::string loc = narrow(query_header(req.h, WINHTTP_QUERY_LOCATION));
            if (loc.empty()) { err = "redirect without a Location"; return false; }
            cur = resolve_location(u, loc);
            if (hop == o.max_redirects) { err = "more than " + std::to_string(o.max_redirects) + " redirects"; return false; }
            continue;
        }
        std::string ct = lower(narrow(query_header(req.h, WINHTTP_QUERY_CONTENT_TYPE)));
        size_t semi = ct.find(';');
        r.content_type = ct.substr(0, semi);
        while (!r.content_type.empty() && r.content_type.back() == ' ') r.content_type.pop_back();
        size_t cs = ct.find("charset=");
        if (cs != std::string::npos) {
            std::string c = ct.substr(cs + 8);
            c = c.substr(0, c.find_first_of("; "));
            c.erase(std::remove(c.begin(), c.end(), '"'), c.end());
            r.charset = c;
        }
        while (true) {
            if (std::chrono::steady_clock::now() > deadline) { err = "the request timed out (20 s)"; return false; }
            DWORD avail = 0;
            if (!w.QueryDataAvailable(req.h, &avail)) { err = "read failed"; return false; }
            if (avail == 0) break;
            size_t room = o.max_bytes - r.body.size();
            size_t take = std::min<size_t>(avail, room);
            size_t old = r.body.size();
            r.body.resize(old + take);
            DWORD rd = 0;
            if (take && !w.ReadData(req.h, r.body.data() + old, (DWORD)take, &rd)) { err = "read failed"; return false; }
            r.body.resize(old + rd);
            if (r.body.size() >= o.max_bytes) { r.truncated = true; break; }
        }
        return true;
    }
    err = "too many redirects";
    return false;
}

// ------------------------------------------------------------------------------------------------ HTML to text
namespace {
void put_utf8(std::string& o, unsigned c) {
    if (c == 0 || c > 0x10FFFF || (c >= 0xD800 && c < 0xE000)) c = 0xFFFD;
    if (c < 0x80) o += (char)c;
    else if (c < 0x800) { o += (char)(0xC0 | (c >> 6)); o += (char)(0x80 | (c & 63)); }
    else if (c < 0x10000) { o += (char)(0xE0 | (c >> 12)); o += (char)(0x80 | ((c >> 6) & 63)); o += (char)(0x80 | (c & 63)); }
    else { o += (char)(0xF0 | (c >> 18)); o += (char)(0x80 | ((c >> 12) & 63)); o += (char)(0x80 | ((c >> 6) & 63)); o += (char)(0x80 | (c & 63)); }
}
// decodes the entity at s[i] == '&'; returns the number of bytes consumed (0 = not an entity)
size_t entity(std::string_view s, size_t i, std::string& o) {
    size_t e = s.find(';', i);
    if (e == std::string_view::npos || e - i > 12) return 0;
    std::string_view n = s.substr(i + 1, e - i - 1);
    if (n.empty()) return 0;
    if (n[0] == '#') {
        unsigned v = 0;
        bool hex = n.size() > 1 && (n[1] == 'x' || n[1] == 'X');
        std::string_view d = n.substr(hex ? 2 : 1);
        if (d.empty()) return 0;
        for (char c : d) {
            int x = isdigit((unsigned char)c) ? c - '0' : hex && isxdigit((unsigned char)c) ? (tolower((unsigned char)c) - 'a' + 10) : -1;
            if (x < 0) return 0;
            v = v * (hex ? 16 : 10) + x;
            if (v > 0x10FFFF) v = 0xFFFD;
        }
        put_utf8(o, v);
        return e - i + 1;
    }
    static const struct { const char* n; unsigned c; } ents[] = {
        {"amp", '&'}, {"lt", '<'}, {"gt", '>'}, {"quot", '"'}, {"apos", '\''}, {"nbsp", ' '}, {"copy", 0xA9}, {"reg", 0xAE},
        {"trade", 0x2122}, {"mdash", 0x2014}, {"ndash", 0x2013}, {"hellip", 0x2026}, {"laquo", 0xAB}, {"raquo", 0xBB},
        {"lsquo", 0x2018}, {"rsquo", 0x2019}, {"ldquo", 0x201C}, {"rdquo", 0x201D}, {"bull", 0x2022}, {"middot", 0xB7},
        {"deg", 0xB0}, {"euro", 0x20AC}, {"pound", 0xA3}, {"yen", 0xA5}, {"times", 0xD7}, {"divide", 0xF7}, {"para", 0xB6},
        {"sect", 0xA7}, {"eacute", 0xE9}, {"egrave", 0xE8}, {"ecirc", 0xEA}, {"agrave", 0xE0}, {"acirc", 0xE2}, {"ccedil", 0xE7},
        {"ocirc", 0xF4}, {"ucirc", 0xFB}, {"ugrave", 0xF9}, {"iuml", 0xEF}, {"euml", 0xEB}, {"auml", 0xE4}, {"ouml", 0xF6},
        {"uuml", 0xFC}, {"szlig", 0xDF}, {"Eacute", 0xC9}, {"aacute", 0xE1}, {"iacute", 0xED}, {"oacute", 0xF3}, {"uacute", 0xFA},
        {"ntilde", 0xF1}, {"shy", 0xAD}, {"zwj", 0x200D}, {"zwnj", 0x200C}, {"thinsp", 0x2009}, {"ensp", 0x2002}, {"emsp", 0x2003},
        {"larr", 0x2190}, {"rarr", 0x2192}, {"uarr", 0x2191}, {"darr", 0x2193}, {"le", 0x2264}, {"ge", 0x2265}, {"ne", 0x2260},
        {"plusmn", 0xB1}, {"minus", 0x2212}, {"infin", 0x221E}, {"micro", 0xB5}, {"frac12", 0xBD}, {"frac14", 0xBC},
    };
    for (auto& x : ents) if (n == x.n) { put_utf8(o, x.c); return e - i + 1; }
    return 0;
}
bool is_block(const std::string& t) {
    static const char* b[] = {"p", "div", "br", "h1", "h2", "h3", "h4", "h5", "h6", "li", "tr", "table", "section", "article",
                              "header", "footer", "nav", "ul", "ol", "pre", "blockquote", "hr", "dd", "dt", "dl", "form",
                              "main", "aside", "figure", "figcaption", "caption", "tbody", "thead", "address", "details", "summary"};
    for (auto* x : b) if (t == x) return true;
    return false;
}
} // namespace

std::string html_to_text(std::string_view h, std::string* title) {
    std::string raw;          // text with '\n' marks for blocks, whitespace not yet collapsed
    raw.reserve(h.size() / 2);
    int pre = 0;
    bool in_title = false;
    std::string ttl;
    size_t i = 0, n = h.size();
    auto ci_find = [&](size_t from, std::string_view needle) -> size_t {
        for (size_t k = from; k + needle.size() <= n; k++) {
            bool m = true;
            for (size_t j = 0; j < needle.size(); j++)
                if (tolower((unsigned char)h[k + j]) != needle[j]) { m = false; break; }
            if (m) return k;
        }
        return std::string_view::npos;
    };
    while (i < n) {
        char c = h[i];
        if (c == '<') {
            if (h.compare(i, 4, "<!--") == 0) {
                size_t e = h.find("-->", i + 4);
                i = e == std::string_view::npos ? n : e + 3;
                continue;
            }
            if (i + 1 < n && (h[i + 1] == '!' || h[i + 1] == '?')) {
                size_t e = h.find('>', i);
                i = e == std::string_view::npos ? n : e + 1;
                continue;
            }
            size_t j = i + 1;
            bool closing = j < n && h[j] == '/';
            if (closing) j++;
            size_t ns = j;
            while (j < n && (isalnum((unsigned char)h[j]) || h[j] == '-')) j++;
            if (j == ns) { raw += c; i++; continue; }      // a lone '<'
            std::string tag = lower(std::string(h.substr(ns, j - ns)));
            // end of the tag (quotes respected)
            char q = 0;
            while (j < n) {
                char d = h[j];
                if (q) { if (d == q) q = 0; }
                else if (d == '"' || d == '\'') q = d;
                else if (d == '>') break;
                j++;
            }
            i = j < n ? j + 1 : n;
            if (!closing && (tag == "script" || tag == "style" || tag == "noscript" || tag == "template" || tag == "svg" ||
                             tag == "iframe" || tag == "object" || tag == "canvas" || tag == "math")) {
                size_t e = ci_find(i, "</" + tag);
                if (e == std::string_view::npos) { i = n; continue; }
                size_t g = h.find('>', e);
                i = g == std::string_view::npos ? n : g + 1;
                continue;
            }
            if (tag == "title") { in_title = !closing; continue; }
            if (tag == "pre") pre += closing ? -1 : 1;
            if (pre < 0) pre = 0;
            if (tag == "li") raw += closing ? "" : "\n- ";
            else if (tag == "td" || tag == "th") raw += closing ? "" : " | ";
            else if (tag == "h1" || tag == "h2" || tag == "h3") raw += closing ? "\n\n" : "\n\n# ";
            else if (is_block(tag)) raw += tag == "p" || tag == "blockquote" ? "\n\n" : "\n";
            continue;
        }
        std::string& dst = in_title ? ttl : raw;
        if (c == '&') {
            size_t used = entity(h, i, dst);
            if (used) { i += used; continue; }
        }
        if (pre && !in_title) {
            dst += c == '\n' ? '\x01' : c == ' ' || c == '\t' ? '\x02' : c;    // \x01, \x02: a line break, a space to keep
        } else {
            dst += (c == '\n' || c == '\r' || c == '\t') ? ' ' : c;
        }
        i++;
    }
    // collapse: spaces into one, at most one blank line
    std::string out;
    out.reserve(raw.size());
    int nl = 0;
    bool space = false;
    for (char c : raw) {
        if (c == '\n' || c == '\x01') {
            while (!out.empty() && out.back() == ' ') out.pop_back();
            if (c == '\x01') { out += '\n'; nl = 1; space = false; continue; }
            if (nl < 2 && !out.empty()) { out += '\n'; nl++; }
            space = false;
            continue;
        }
        if (c == ' ') { space = true; continue; }
        if (space && nl == 0 && !out.empty()) out += ' ';
        space = false;
        nl = 0;
        out += c == '\x02' ? ' ' : c;
    }
    while (!out.empty() && (out.back() == '\n' || out.back() == ' ')) out.pop_back();
    if (title) {
        std::string t;
        bool sp = false;
        for (char c : ttl) { if (c == ' ') { sp = !t.empty(); continue; } if (sp) t += ' '; sp = false; t += c; }
        *title = t;
    }
    return out;
}

// ------------------------------------------------------------------------------------------------ the tools
namespace {
UINT codepage_of(const std::string& cs) {
    if (cs.empty() || cs == "utf-8" || cs == "utf8") return CP_UTF8;
    if (cs == "iso-8859-1" || cs == "latin1" || cs == "latin-1" || cs == "us-ascii" || cs == "ascii" || cs == "windows-1252") return 1252;
    if (cs.rfind("windows-125", 0) == 0 && cs.size() == 12) return 1250 + (cs[11] - '0');
    if (cs == "iso-8859-2") return 28592;
    if (cs == "iso-8859-15") return 28605;
    if (cs == "shift_jis" || cs == "sjis") return 932;
    if (cs == "euc-jp") return 20932;
    if (cs == "gb2312" || cs == "gbk" || cs == "gb18030") return 936;
    if (cs == "euc-kr") return 949;
    if (cs == "big5") return 950;
    if (cs == "koi8-r") return 20866;
    return CP_UTF8;
}
std::string to_utf8(const std::string& body, const std::string& charset) {
    UINT cp = codepage_of(charset);
    if (cp == CP_UTF8) {
        if (body.size() >= 3 && (unsigned char)body[0] == 0xEF && (unsigned char)body[1] == 0xBB && (unsigned char)body[2] == 0xBF)
            return tj::utf8_sanitize(std::string_view(body).substr(3));
        return tj::utf8_sanitize(body);
    }
    if (body.empty()) return {};
    int wn = MultiByteToWideChar(cp, 0, body.data(), (int)body.size(), nullptr, 0);
    if (wn <= 0) return tj::utf8_sanitize(body);
    std::wstring w((size_t)wn, L'\0');
    MultiByteToWideChar(cp, 0, body.data(), (int)body.size(), w.data(), wn);
    return narrow(w);
}
std::string meta_charset(const std::string& body) {
    std::string head = lower(body.substr(0, 4096));
    size_t k = head.find("charset=");
    if (k == std::string::npos) return "";
    k += 8;
    while (k < head.size() && (head[k] == '"' || head[k] == '\'' || head[k] == ' ')) k++;
    size_t e = k;
    while (e < head.size() && (isalnum((unsigned char)head[e]) || head[e] == '-' || head[e] == '_')) e++;
    return head.substr(k, e - k);
}
bool texty(const std::string& ct) {
    return ct.empty() || ct.rfind("text/", 0) == 0 || ct == "application/xhtml+xml" || ct == "application/json" ||
           ct == "application/xml" || ct == "application/rss+xml" || ct == "application/atom+xml" || ct == "application/javascript" ||
           (ct.size() > 5 && ct.compare(ct.size() - 5, 5, "+json") == 0) || (ct.size() > 4 && ct.compare(ct.size() - 4, 4, "+xml") == 0);
}
} // namespace

ToolOut web_fetch(const Settings& s, const tj::Value& args, const std::string& approved_host) {
    if (!s.web_fetch) return ToolOut::error("web_fetch is turned off in the tool settings");
    std::string url = args.str_or("url", "");
    int64_t max_chars = std::clamp<int64_t>(args.int_or("max_chars", 40000), 100, 100000);
    Url u;
    std::string err;
    if (!parse_url(url, u, err)) return ToolOut::error(err);
    FetchOptions o;
    o.host_ok = [&](const std::string& h) { return h == approved_host || s.host_allowed(h); };
    FetchResult r;
    if (!http_get(u.str(), o, r, err)) return ToolOut::error("fetch failed: " + err);
    if (!r.redirect_blocked.empty())
        return ToolOut::error("The page redirects to another host: " + r.redirect_blocked +
                              "\nIt was not followed. Call web_fetch with that URL to fetch it (the user is asked again).");
    std::string head = "URL: " + r.url + "\n";
    if (r.status >= 400) head += "HTTP status: " + std::to_string(r.status) + "\n";
    if (!texty(r.content_type))
        return ToolOut::error(head + "The page is of type " + r.content_type + " (" + std::to_string(r.body.size()) + " bytes), not text: it was not read.");
    bool html = r.content_type == "text/html" || r.content_type == "application/xhtml+xml" ||
                (r.content_type.empty() && lower(r.body.substr(0, 512)).find("<html") != std::string::npos);
    std::string cs = r.charset.empty() && html ? meta_charset(r.body) : r.charset;
    std::string text = to_utf8(r.body, cs);
    std::string title;
    if (html) text = html_to_text(text, &title);
    std::string out = "Title: " + (title.empty() ? std::string("(none)") : title) + "\n" + head + "\n";
    size_t cut = tj::utf8_prefix(text, (size_t)max_chars);
    if (cut < text.size()) {
        size_t more = tj::utf8_length(std::string_view(text).substr(cut));
        out += text.substr(0, cut) + "\n[truncated: " + std::to_string(more) + " more characters]";
    } else {
        out += text;
    }
    if (r.truncated) out += "\n[the page is larger than 8 MB: only the first 8 MB were read]";
    ToolOut t = ToolOut::ok(out);
    t.is_error = r.status >= 400;
    return t;
}

ToolOut web_search(const Settings& s, const tj::Value& args) {
    std::string q = args.str_or("query", "");
    if (q.empty() || q.size() > 500) return ToolOut::error("\"query\" must be 1..500 characters");
    int count = (int)std::clamp<int64_t>(args.int_or("count", 8), 1, 20);
    if (s.search_provider != "searxng") return ToolOut::error("no web search provider is configured");
    std::string base = s.search_url;
    while (!base.empty() && base.back() == '/') base.pop_back();
    std::string url = base + "/search?q=" + url_encode_component(q) + "&format=json";
    FetchOptions o;
    o.allow_private = true;       // the provider is the user's own configured service (often on this machine)
    o.max_redirects = 0;
    o.max_bytes = 4u << 20;
    FetchResult r;
    std::string err;
    if (!http_get(url, o, r, err)) return ToolOut::error("search failed: " + err);
    if (r.status != 200) return ToolOut::error("search failed: HTTP status " + std::to_string(r.status));
    tj::Value j;
    if (!tj::parse(r.body, j, err)) return ToolOut::error("the search provider did not answer JSON: " + err);
    const tj::Value* res = j.get("results");
    if (!res || !res->is_arr()) return ToolOut::error("the search provider answered without \"results\"");
    std::string out;
    int k = 0;
    for (auto& it : res->a) {
        if (k >= count) break;
        if (!it.is_obj()) continue;
        std::string title = tj::utf8_sanitize(it.str_or("title", "")), link = tj::utf8_sanitize(it.str_or("url", ""));
        std::string snip = tj::utf8_sanitize(it.str_or("content", ""));
        for (auto& c : snip) if (c == '\n' || c == '\r') c = ' ';
        for (auto& c : title) if (c == '\n' || c == '\r') c = ' ';
        if (link.empty()) continue;
        k++;
        out += std::to_string(k) + ". " + title + "\n   " + link + "\n   " + snip.substr(0, tj::utf8_prefix(snip, 400)) + "\n";
    }
    if (out.empty()) out = "no results\n";
    return ToolOut::ok(out);
}

} // namespace nc::tools
