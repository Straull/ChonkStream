// egress.cpp - the single network exit: address and URL rules, signals, ledger, the proxy and the WinHTTP fetch.
// See egress.h for the rules. WinHTTP, iphlpapi and bcrypt are loaded from System32 at run time (no new link library).
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <winhttp.h>
#include <iphlpapi.h>

#include "egress.h"
#include "egress_text.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <thread>

namespace nc::net {

// ================================================================================================ small helpers
static uint64_t now_ms() { return GetTickCount64(); }

static std::string lower(std::string_view s) {
    std::string r(s);
    for (auto& c : r) c = (char)std::tolower((unsigned char)c);
    return r;
}
static bool ieq(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); i++)
        if (std::tolower((unsigned char)a[i]) != std::tolower((unsigned char)b[i])) return false;
    return true;
}
static bool starts_with_ci(std::string_view s, std::string_view p) { return s.size() >= p.size() && ieq(s.substr(0, p.size()), p); }
static std::string_view trim(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) s.remove_suffix(1);
    return s;
}
static bool is_digit(char c) { return c >= '0' && c <= '9'; }
static bool is_hex(char c) { return is_digit(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'); }
static int hexval(char c) { return is_digit(c) ? c - '0' : (std::tolower((unsigned char)c) - 'a' + 10); }

static std::string json_escape(std::string_view s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (unsigned char c : s) {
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
    }
    return o;
}

static std::wstring widen(std::string_view s) {
    if (s.empty()) return {};
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
    std::wstring w(n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), w.data(), n);
    return w;
}
static std::string narrow(const wchar_t* w, int n = -1) {
    if (!w) return {};
    if (n < 0) n = (int)wcslen(w);
    if (n == 0) return {};
    int m = WideCharToMultiByte(CP_UTF8, 0, w, n, nullptr, 0, nullptr, nullptr);
    std::string s(m, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, n, s.data(), m, nullptr, nullptr);
    return s;
}

// System DLLs only from System32 (no search of the current or application folder).
static HMODULE load_system_dll(const wchar_t* name) { return LoadLibraryExW(name, nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32); }

static bool secure_random(void* p, size_t n) {
    using Fn = LONG(WINAPI*)(void*, unsigned char*, ULONG, ULONG);
    static Fn fn = [] {
        HMODULE h = load_system_dll(L"bcrypt.dll");
        return h ? (Fn)(void*)GetProcAddress(h, "BCryptGenRandom") : (Fn) nullptr;
    }();
    if (!fn) return false;
    return fn(nullptr, (unsigned char*)p, (ULONG)n, 0x00000002 /*BCRYPT_USE_SYSTEM_PREFERRED_RNG*/) == 0;
}

std::string random_hex(size_t bytes) {
    std::vector<unsigned char> r(bytes);
    if (!bytes || !secure_random(r.data(), bytes)) return {};
    static const char* hx = "0123456789abcdef";
    std::string o;
    for (unsigned char c : r) { o += hx[c >> 4]; o += hx[c & 15]; }
    return o;
}

// ================================================================================================ addresses
bool IpAddr::operator==(const IpAddr& o) const { return v6 == o.v6 && memcmp(b, o.b, v6 ? 16 : 4) == 0; }

bool parse_ipv4_literal(std::string_view s, IpAddr& out) {
    IpAddr a;
    size_t i = 0;
    for (int part = 0; part < 4; part++) {
        size_t j = i;
        unsigned v = 0;
        while (j < s.size() && is_digit(s[j])) {
            if (j - i >= 3) return false;
            v = v * 10 + (unsigned)(s[j] - '0');
            j++;
        }
        if (j == i || v > 255) return false;
        if (j - i > 1 && s[i] == '0') return false;   // leading zero: octal in some parsers
        a.b[part] = (uint8_t)v;
        i = j;
        if (part < 3) {
            if (i >= s.size() || s[i] != '.') return false;
            i++;
        }
    }
    if (i != s.size()) return false;
    out = a;
    return true;
}

bool parse_ipv6_literal(std::string_view s, IpAddr& out) {
    if (s.empty() || s.size() > 45) return false;
    uint16_t g[8] = {};
    int n = 0, gap = -1;
    size_t i = 0;
    if (s.size() >= 2 && s[0] == ':' && s[1] == ':') { gap = 0; i = 2; }
    else if (s[0] == ':') return false;
    while (i < s.size()) {
        if (n >= 8) return false;
        size_t j = i;
        unsigned v = 0;
        while (j < s.size() && is_hex(s[j]) && j - i < 5) { v = v * 16 + (unsigned)hexval(s[j]); j++; }
        if (j == i) return false;
        if (j < s.size() && s[j] == '.') {        // embedded dotted quad, last 32 bits
            IpAddr v4;
            if (n > 6 || !parse_ipv4_literal(s.substr(i), v4)) return false;
            g[n++] = (uint16_t)(v4.b[0] << 8 | v4.b[1]);
            g[n++] = (uint16_t)(v4.b[2] << 8 | v4.b[3]);
            i = s.size();
            break;
        }
        if (j - i > 4) return false;
        g[n++] = (uint16_t)v;
        i = j;
        if (i == s.size()) break;
        if (s[i] != ':') return false;
        i++;
        if (i < s.size() && s[i] == ':') {
            if (gap >= 0) return false;
            gap = n;
            i++;
            if (i == s.size()) break;
        } else if (i == s.size()) return false;
    }
    uint16_t full[8] = {};
    if (gap >= 0) {
        if (n > 7) return false;
        int tail = n - gap;
        for (int k = 0; k < gap; k++) full[k] = g[k];
        for (int k = 0; k < tail; k++) full[8 - tail + k] = g[gap + k];
    } else {
        if (n != 8) return false;
        for (int k = 0; k < 8; k++) full[k] = g[k];
    }
    IpAddr a;
    a.v6 = true;
    for (int k = 0; k < 8; k++) { a.b[2 * k] = (uint8_t)(full[k] >> 8); a.b[2 * k + 1] = (uint8_t)full[k]; }
    out = a;
    return true;
}

std::string ip_to_string(const IpAddr& a) {
    char buf[64];
    if (!a.v6) { snprintf(buf, sizeof buf, "%u.%u.%u.%u", a.b[0], a.b[1], a.b[2], a.b[3]); return buf; }
    std::string r;
    for (int k = 0; k < 8; k++) {
        snprintf(buf, sizeof buf, "%x", (unsigned)(a.b[2 * k] << 8 | a.b[2 * k + 1]));
        if (k) r += ':';
        r += buf;
    }
    return r;
}

static const char* v4_class(const uint8_t* b) {
    uint8_t a = b[0], c = b[1];
    if (a == 0) return "unspecified (0.0.0.0/8)";
    if (a == 10) return "private";
    if (a == 100 && (c & 0xC0) == 64) return "carrier-grade NAT";
    if (a == 127) return "loopback";
    if (a == 169 && c == 254) return "link-local";
    if (a == 172 && (c & 0xF0) == 16) return "private";
    if (a == 192 && c == 0 && b[2] == 0) return "reserved (192.0.0.0/24)";
    if (a == 192 && c == 0 && b[2] == 2) return "documentation";
    if (a == 192 && c == 88 && b[2] == 99) return "reserved (6to4 relay)";
    if (a == 192 && c == 168) return "private";
    if (a == 198 && (c & 0xFE) == 18) return "benchmark (198.18.0.0/15)";
    if (a == 198 && c == 51 && b[2] == 100) return "documentation";
    if (a == 203 && c == 0 && b[2] == 113) return "documentation";
    if (a >= 224 && a < 240) return "multicast";
    if (a >= 240) return "reserved / broadcast";
    return nullptr;
}

const char* refused_address_class(const IpAddr& a) {
    if (!a.v6) return v4_class(a.b);
    const uint8_t* b = a.b;
    static const uint8_t zero[16] = {};
    if (memcmp(b, zero, 16) == 0) return "unspecified (::)";
    if (memcmp(b, zero, 15) == 0 && b[15] == 1) return "loopback";
    if (memcmp(b, zero, 10) == 0 && b[10] == 0xff && b[11] == 0xff) return "IPv4-mapped";
    if (memcmp(b, zero, 12) == 0) return "IPv4-compatible";
    if (b[0] == 0x00 && b[1] == 0x64 && b[2] == 0xff && b[3] == 0x9b) {
        if (memcmp(b + 4, zero, 8) == 0) { const char* c = v4_class(b + 12); return c ? "NAT64 of a non-public IPv4 address" : nullptr; }
        if (b[4] == 0x00 && b[5] == 0x01) return "local-use NAT64";
        return "reserved";
    }
    if (b[0] == 0x01 && b[1] == 0x00 && memcmp(b + 2, zero, 6) == 0) return "discard (100::/64)";
    if (b[0] == 0x20 && b[1] == 0x01 && b[2] == 0x00 && b[3] == 0x00) return "Teredo";
    if (b[0] == 0x20 && b[1] == 0x01 && b[2] == 0x0d && b[3] == 0xb8) return "documentation";
    if (b[0] == 0x20 && b[1] == 0x01 && b[2] == 0x00 && (b[3] & 0xF0) == 0x10) return "reserved (ORCHID)";
    if (b[0] == 0x20 && b[1] == 0x01 && b[2] == 0x00 && (b[3] & 0xF0) == 0x20) return "reserved (ORCHIDv2)";
    if (b[0] == 0x20 && b[1] == 0x02) return "6to4";
    if (b[0] == 0x3f && b[1] == 0xff && (b[2] & 0xF0) == 0x00) return "documentation";
    if ((b[0] & 0xFE) == 0xFC) return "unique-local (private)";
    if (b[0] == 0xFE && (b[1] & 0xC0) == 0x80) return "link-local";
    if (b[0] == 0xFE && (b[1] & 0xC0) == 0xC0) return "site-local";
    if (b[0] == 0xFF) return "multicast";
    if ((b[0] & 0xE0) != 0x20) return "not global unicast";
    return nullptr;
}

std::vector<LocalNet> local_networks() {
    using Fn = ULONG(WINAPI*)(ULONG, ULONG, PVOID, PIP_ADAPTER_ADDRESSES, PULONG);
    static const Fn fn = [] {
        HMODULE h = load_system_dll(L"iphlpapi.dll");
        return h ? (Fn)(void*)GetProcAddress(h, "GetAdaptersAddresses") : (Fn) nullptr;
    }();
    std::vector<LocalNet> v;
    ULONG size = 32768, e = ERROR_BUFFER_OVERFLOW;
    std::vector<ULONG64> buf;
    for (int k = 0; fn && k < 4 && e == ERROR_BUFFER_OVERFLOW; k++) {
        buf.assign(size / 8 + 1, 0);
        e = fn(AF_UNSPEC, GAA_FLAG_SKIP_ANYCAST | GAA_FLAG_SKIP_MULTICAST | GAA_FLAG_SKIP_DNS_SERVER | GAA_FLAG_SKIP_FRIENDLY_NAME, nullptr, (PIP_ADAPTER_ADDRESSES)buf.data(), &size);
    }
    if (e != ERROR_SUCCESS) return v;
    for (auto* a = (PIP_ADAPTER_ADDRESSES)buf.data(); a; a = a->Next)
        for (auto* u = a->FirstUnicastAddress; u; u = u->Next) {
            const sockaddr* s = u->Address.lpSockaddr;
            LocalNet n;
            if (s && s->sa_family == AF_INET) memcpy(n.address.b, &((const sockaddr_in*)s)->sin_addr, 4);
            else if (s && s->sa_family == AF_INET6) { n.address.v6 = true; memcpy(n.address.b, &((const sockaddr_in6*)s)->sin6_addr, 16); }
            else continue;
            n.prefix = u->OnLinkPrefixLength;
            v.push_back(n);
        }
    return v;
}
const char* local_address_class(const IpAddr& a, const std::vector<LocalNet>& nets) {
    for (const LocalNet& n : nets) if (n.address == a) return "this computer";
    for (const LocalNet& n : nets) {
        const int most = a.v6 ? 128 : 32;
        if (n.address.v6 != a.v6 || n.prefix < (a.v6 ? 48 : 16) || n.prefix > most) continue;
        bool same = true;
        for (int k = 0; k < n.prefix && same; k++) same = ((a.b[k / 8] ^ n.address.b[k / 8]) >> (7 - k % 8) & 1) == 0;
        if (same) return "your local network";
    }
    return nullptr;
}
const char* refused_address(const IpAddr& a) {
    const char* c = refused_address_class(a);
    return c ? c : local_address_class(a, local_networks());
}

// ================================================================================================ names
static const char* kReservedSuffixes[] = {"localhost", "local", "localdomain", "internal", "intranet", "lan", "home",
                                          "home.arpa", "corp", "private", "onion", "invalid", "test", "arpa", "example"};

static bool ends_in_number(std::string_view h) {
    size_t dot = h.rfind('.');
    std::string_view last = dot == std::string_view::npos ? h : h.substr(dot + 1);
    if (last.empty()) return false;
    bool digits = std::all_of(last.begin(), last.end(), is_digit);
    if (digits) return true;
    if (last.size() >= 2 && last[0] == '0' && (last[1] == 'x' || last[1] == 'X'))
        return std::all_of(last.begin() + 2, last.end(), is_hex);
    return false;
}

bool valid_host_name(std::string_view h, std::string& why) {
    if (h.empty()) { why = "empty host"; return false; }
    if (h.size() > 253) { why = "host name too long"; return false; }
    if (h.back() == '.') { why = "host name with a trailing dot"; return false; }
    if (ends_in_number(h)) { why = "unusual numeric address form (only canonical dotted IPv4 is accepted)"; return false; }
    int labels = 0;
    size_t i = 0;
    while (i <= h.size()) {
        size_t j = h.find('.', i);
        if (j == std::string_view::npos) j = h.size();
        std::string_view l = h.substr(i, j - i);
        if (l.empty() || l.size() > 63) { why = "invalid host name label"; return false; }
        for (char c : l)
            if (!((c >= 'a' && c <= 'z') || is_digit(c) || c == '-')) { why = "invalid character in host name"; return false; }
        if (l.front() == '-' || l.back() == '-') { why = "invalid host name label"; return false; }
        labels++;
        i = j + 1;
        if (j == h.size()) break;
    }
    if (labels < 2) { why = "single-label host names are refused"; return false; }
    for (const char* suf : kReservedSuffixes) {
        std::string_view s(suf);
        if (h == s || (h.size() > s.size() && h.substr(h.size() - s.size()) == s && h[h.size() - s.size() - 1] == '.')) {
            why = "reserved or local host name (." + std::string(s) + ")";
            return false;
        }
    }
    return true;
}

bool host_matches(const std::vector<std::string>& patterns, std::string_view host) {
    std::string h = lower(host);
    for (const auto& p0 : patterns) {
        std::string p = lower(trim(p0));
        if (p.empty()) continue;
        if (p.size() > 2 && p[0] == '*' && p[1] == '.') {
            std::string suf = p.substr(1);   // ".example.org"
            if (h.size() > suf.size() && h.compare(h.size() - suf.size(), suf.size(), suf) == 0) return true;
        } else if (h == p) return true;
    }
    return false;
}

// ================================================================================================ URLs
std::string Url::authority() const {
    std::string h = host_is_ip && ip.v6 ? "[" + host + "]" : host;
    int def = scheme == "https" ? 443 : 80;
    if (port != def) h += ":" + std::to_string(port);
    return h;
}
std::string Url::target() const { return query.empty() ? path : path + "?" + query; }
std::string Url::str() const { return scheme + "://" + authority() + target(); }
std::string Url::str_no_query() const { return scheme + "://" + authority() + path; }

std::string percent_decode(std::string_view s) {
    std::string o;
    o.reserve(s.size());
    for (size_t i = 0; i < s.size(); i++) {
        if (s[i] == '%' && i + 2 < s.size() && is_hex(s[i + 1]) && is_hex(s[i + 2])) {
            o += (char)(hexval(s[i + 1]) * 16 + hexval(s[i + 2]));
            i += 2;
        } else if (s[i] == '+') o += ' ';
        else o += s[i];
    }
    return o;
}

// encode bytes that may not appear raw in a request target (non-ASCII, space, quotes, angle brackets)
static std::string encode_target_part(std::string_view s) {
    static const char* hx = "0123456789ABCDEF";
    std::string o;
    for (unsigned char c : s) {
        if (c >= 0x80 || c == ' ' || c == '"' || c == '<' || c == '>' || c == '`' || c == '{' || c == '}') {
            o += '%'; o += hx[c >> 4]; o += hx[c & 15];
        } else o += (char)c;
    }
    return o;
}

bool parse_url(std::string_view text, Url& out, std::string& why) {
    std::string_view s = trim(text);
    if (s.empty()) { why = "empty URL"; return false; }
    if (s.size() > 8192) { why = "URL too long"; return false; }
    for (unsigned char c : s)
        if (c < 0x20 || c == 0x7f) { why = "control character in URL"; return false; }
    size_t colon = s.find(':');
    if (colon == std::string_view::npos || colon == 0) { why = "URL without a scheme"; return false; }
    std::string scheme = lower(s.substr(0, colon));
    for (char c : scheme)
        if (!(c >= 'a' && c <= 'z')) { why = "invalid URL scheme"; return false; }
    if (scheme != "http" && scheme != "https") { why = "only http and https URLs are allowed"; return false; }
    std::string_view rest = s.substr(colon + 1);
    if (rest.size() < 2 || rest[0] != '/' || rest[1] != '/') { why = "URL must start with " + scheme + "://"; return false; }
    rest.remove_prefix(2);
    size_t aend = rest.find_first_of("/?#");
    std::string_view auth = rest.substr(0, aend);
    std::string_view tail = aend == std::string_view::npos ? std::string_view() : rest.substr(aend);
    if (auth.find('@') != std::string_view::npos) { why = "user information in URLs is refused"; return false; }
    if (auth.find('\\') != std::string_view::npos || tail.find('\\') != std::string_view::npos) { why = "backslash in URL"; return false; }
    if (auth.find('%') != std::string_view::npos) { why = "percent-encoded host"; return false; }
    for (unsigned char c : auth)
        if (c >= 0x80 || c == ' ') { why = "non-ASCII host (use the xn-- form)"; return false; }
    Url u;
    u.scheme = scheme;
    std::string_view hostpart, portpart;
    bool have_port = false;
    if (!auth.empty() && auth[0] == '[') {
        size_t rb = auth.find(']');
        if (rb == std::string_view::npos) { why = "unterminated IPv6 address"; return false; }
        std::string_view inner = auth.substr(1, rb - 1);
        if (inner.find('%') != std::string_view::npos) { why = "IPv6 zone identifiers are refused"; return false; }
        if (!parse_ipv6_literal(inner, u.ip)) { why = "invalid IPv6 address"; return false; }
        u.host = lower(inner);
        u.host = ip_to_string(u.ip);
        u.host_is_ip = true;
        std::string_view after = auth.substr(rb + 1);
        if (!after.empty()) {
            if (after[0] != ':') { why = "invalid characters after IPv6 address"; return false; }
            portpart = after.substr(1);
            have_port = true;
        }
    } else {
        size_t pc = auth.rfind(':');
        if (pc != std::string_view::npos) { hostpart = auth.substr(0, pc); portpart = auth.substr(pc + 1); have_port = true; }
        else hostpart = auth;
        if (hostpart.find(':') != std::string_view::npos || hostpart.find('[') != std::string_view::npos ||
            hostpart.find(']') != std::string_view::npos) { why = "invalid host"; return false; }
        std::string h = lower(hostpart);
        if (h.empty()) { why = "empty host"; return false; }
        if (parse_ipv4_literal(h, u.ip)) { u.host = h; u.host_is_ip = true; }
        else {
            if (!valid_host_name(h, why)) return false;
            u.host = h;
        }
    }
    if (have_port) {
        if (portpart.empty() || portpart.size() > 5) { why = "invalid port"; return false; }
        int p = 0;
        for (char c : portpart) {
            if (!is_digit(c)) { why = "invalid port"; return false; }
            p = p * 10 + (c - '0');
        }
        if (p < 1 || p > 65535) { why = "invalid port"; return false; }
        u.port = p;
    } else u.port = scheme == "https" ? 443 : 80;
    // path and query; the fragment is never sent
    size_t hash = tail.find('#');
    if (hash != std::string_view::npos) tail = tail.substr(0, hash);
    size_t q = tail.find('?');
    std::string_view path = q == std::string_view::npos ? tail : tail.substr(0, q);
    std::string_view query = q == std::string_view::npos ? std::string_view() : tail.substr(q + 1);
    u.path = path.empty() ? "/" : encode_target_part(path);
    u.query = encode_target_part(query);
    out = u;
    return true;
}

bool resolve_location(const Url& base, std::string_view location, Url& out, std::string& why) {
    std::string_view l = trim(location);
    if (l.empty()) { why = "empty redirect location"; return false; }
    for (unsigned char c : l)
        if (c < 0x20 || c == 0x7f) { why = "control character in redirect location"; return false; }
    if (l.find('\\') != std::string_view::npos) { why = "backslash in redirect location"; return false; }
    // absolute: scheme ':' before any of "/?#"
    size_t colon = l.find(':');
    size_t first_sep = l.find_first_of("/?#");
    std::string abs;
    if (colon != std::string_view::npos && (first_sep == std::string_view::npos || colon < first_sep)) abs = std::string(l);
    else if (l.size() >= 2 && l[0] == '/' && l[1] == '/') abs = base.scheme + ":" + std::string(l);
    else if (l[0] == '/') abs = base.scheme + "://" + base.authority() + std::string(l);
    else if (l[0] == '?') abs = base.scheme + "://" + base.authority() + base.path + std::string(l);
    else if (l[0] == '#') abs = base.str();
    else {
        std::string dir = base.path.substr(0, base.path.rfind('/') + 1);
        abs = base.scheme + "://" + base.authority() + dir + std::string(l);
    }
    return parse_url(abs, out, why);
}

bool redirect_allowed(const Url& from, const Url& to, std::string& why) {
    if (from.scheme == "https" && to.scheme != "https") { why = "redirect from https to http refused"; return false; }
    if (to.scheme != "http" && to.scheme != "https") { why = "redirect to a non-http scheme"; return false; }
    return true;
}

// ================================================================================================ resolution
static bool wsa_ready() {
    static bool ok = [] { WSADATA d; return WSAStartup(MAKEWORD(2, 2), &d) == 0; }();
    return ok;
}

bool system_resolve(const std::string& host, std::vector<IpAddr>& out, std::string& why) {
    if (!wsa_ready()) { why = "network stack unavailable"; return false; }
    addrinfo hints = {};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_protocol = IPPROTO_TCP;
    addrinfo* res = nullptr;
    if (getaddrinfo(host.c_str(), nullptr, &hints, &res) != 0 || !res) { why = "cannot resolve " + host; return false; }
    for (addrinfo* p = res; p; p = p->ai_next) {
        IpAddr a;
        if (p->ai_family == AF_INET) { memcpy(a.b, &((sockaddr_in*)p->ai_addr)->sin_addr, 4); }
        else if (p->ai_family == AF_INET6) {
            a.v6 = true;
            memcpy(a.b, &((sockaddr_in6*)p->ai_addr)->sin6_addr, 16);
        } else continue;
        if (std::find(out.begin(), out.end(), a) == out.end()) out.push_back(a);
    }
    freeaddrinfo(res);
    if (out.empty()) { why = "no address for " + host; return false; }
    return true;
}

// ================================================================================================ signals
static const size_t kShingle = 24;
static const uint64_t kBase = 1099511628211ull;

template <class F>
static void normalised_windows(std::string_view text, F&& f) {
    // normalised stream: ASCII letters lower-cased, digits, every non-ASCII byte; everything else dropped
    static uint64_t pw = [] { uint64_t p = 1; for (size_t i = 0; i < kShingle; i++) p *= kBase; return p; }();
    uint64_t h = 0;
    std::vector<unsigned char> ring(kShingle);
    size_t n = 0;
    for (unsigned char c : text) {
        if (c >= 'A' && c <= 'Z') c = (unsigned char)(c + 32);
        else if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c >= 0x80)) continue;
        h = h * kBase + c + 1;
        if (n >= kShingle) h -= pw * (uint64_t)(ring[n % kShingle] + 1);
        ring[n % kShingle] = c;
        n++;
        if (n >= kShingle) {
            uint64_t m = h ^ (h >> 29);
            m *= 0xbf58476d1ce4e5b9ull;
            m ^= m >> 32;
            if ((m & 3) == 0) f(m);   // sampled: one window in four on average
        }
    }
}

void PrivateContext::add(std::string_view text) {
    const size_t cap = 4u << 20;
    if (used_ >= cap) return;
    if (text.size() > cap - used_) text = text.substr(0, cap - used_);
    used_ += text.size();
    normalised_windows(text, [&](uint64_t m) { hashes_.push_back(m); });
    std::sort(hashes_.begin(), hashes_.end());
    hashes_.erase(std::unique(hashes_.begin(), hashes_.end()), hashes_.end());
}

size_t PrivateContext::shared_chars(std::string_view outgoing) const {
    if (hashes_.empty()) return 0;
    size_t hits = 0;
    normalised_windows(outgoing, [&](uint64_t m) {
        if (std::binary_search(hashes_.begin(), hashes_.end(), m)) hits++;
    });
    return hits ? hits * 4 + kShingle : 0;
}

static bool b64ch(unsigned char c) { return std::isalnum(c) || c == '+' || c == '/' || c == '-' || c == '_'; }

// Is a run of the path of an address made of words and numbers only ("wiki/Championnat_de_France_de_football_2023-2024")? A piece between
// two separators is one when it changes at most once from small to capital letters ("YouTube") and, if it is short, once between letters
// and digits ("covid19"). A piece of base64 changes all the time, and one such piece is enough: the whole run counts then.
static bool readable_path(std::string_view run) {
    for (size_t i = 0; i < run.size();) {
        const size_t e = std::min(run.find_first_of("/-_+", i), run.size());
        const std::string_view p = run.substr(i, e - i);
        int caps = 0, mixed = 0;
        for (size_t k = 1; k < p.size(); k++) {
            caps += std::islower((unsigned char)p[k - 1]) && std::isupper((unsigned char)p[k]);
            mixed += is_digit(p[k - 1]) != is_digit(p[k]);
        }
        if (caps > 1 || mixed > 1 || p.size() > 30 || (mixed && p.size() > 12) || (!mixed && !p.empty() && is_digit(p[0]) && p.size() > 14)) return false;
        i = e + 1;
    }
    return true;
}

std::vector<std::string> exfil_signals(std::string_view outgoing, const PrivateContext* ctx) {
    std::vector<std::string> w;
    size_t best_b64 = 0, best_hex = 0;
    for (size_t i = 0; i < outgoing.size();) {
        if (!b64ch((unsigned char)outgoing[i])) { i++; continue; }
        size_t j = i;
        bool up = false, lo = false, dg = false;
        while (j < outgoing.size() && b64ch((unsigned char)outgoing[j])) {
            unsigned char c = (unsigned char)outgoing[j];
            up |= (c >= 'A' && c <= 'Z');
            lo |= (c >= 'a' && c <= 'z');
            dg |= is_digit((char)c);
            j++;
        }
        size_t len = j - i;
        // the path of a URL, up to its query: the target of a URL begins with '/', the arguments of a tool with a name
        const bool path = outgoing[0] == '/' && i < outgoing.find_first_of("?\n");
        if (len >= 40 && up && lo && dg && !(path && readable_path(outgoing.substr(i, len)))) best_b64 = std::max(best_b64, len);
        // hexadecimal runs inside the run
        size_t k = i;
        while (k < j) {
            if (!is_hex(outgoing[k])) { k++; continue; }
            size_t m = k;
            while (m < j && is_hex(outgoing[m])) m++;
            if (m - k >= 32) best_hex = std::max(best_hex, m - k);
            k = m;
        }
        i = j;
    }
    if (best_b64) w.push_back("long base64-like run (" + std::to_string(best_b64) + " characters) in the outgoing request");
    if (best_hex) w.push_back("long hexadecimal run (" + std::to_string(best_hex) + " characters) in the outgoing request");
    if (ctx) {
        size_t shared = ctx->shared_chars(outgoing);
        if (shared) w.push_back("about " + std::to_string(shared) + " characters of the outgoing request also appear in the private context");
    }
    return w;
}

std::vector<std::string> host_signals(std::string_view host, const PrivateContext* ctx) {
    std::vector<std::string> w;
    size_t i = 0;
    while (i <= host.size()) {
        size_t j = host.find('.', i);
        if (j == std::string_view::npos) j = host.size();
        std::string_view l = host.substr(i, j - i);
        bool dg = std::any_of(l.begin(), l.end(), [](char c) { return is_digit(c); });
        bool al = std::any_of(l.begin(), l.end(), [](char c) { return std::isalpha((unsigned char)c) != 0; });
        if (l.size() >= 32 && dg && al) {
            w.push_back("long encoded-looking label (" + std::to_string(l.size()) + " characters) in the host name");
            break;
        }
        if (j == host.size()) break;
        i = j + 1;
    }
    if (ctx) {
        size_t shared = ctx->shared_chars(host);
        if (shared) w.push_back("the host name shares about " + std::to_string(shared) + " characters with the private context");
    }
    return w;
}

// ================================================================================================ ledger
Ledger::Ledger(std::string path, uint64_t max_bytes, int keep) : path_(std::move(path)), max_bytes_(max_bytes), keep_(std::max(1, keep)) {}

static std::string utc_now_iso() {
    SYSTEMTIME st;
    GetSystemTime(&st);
    char b[40];
    snprintf(b, sizeof b, "%04u-%02u-%02uT%02u:%02u:%02u.%03uZ", st.wYear, st.wMonth, st.wDay, st.wHour, st.wMinute, st.wSecond,
             st.wMilliseconds);
    return b;
}

std::string Ledger::to_json(const LedgerEntry& e) {
    std::string o = "{\"ts\":\"" + json_escape(e.ts) + "\",\"client\":\"" + json_escape(e.client) + "\",\"project\":\"" +
                    json_escape(e.project) + "\",\"conversation\":\"" + json_escape(e.conversation) + "\",\"method\":\"" +
                    json_escape(e.method) + "\",\"scheme\":\"" + json_escape(e.scheme) + "\",\"host\":\"" + json_escape(e.host) +
                    "\",\"port\":" + std::to_string(e.port) + ",\"path\":\"" + json_escape(e.path) +
                    "\",\"bytes_out\":" + std::to_string(e.bytes_out) + ",\"bytes_in\":" + std::to_string(e.bytes_in) +
                    ",\"status\":" + std::to_string(e.status) + ",\"decision\":\"" + json_escape(e.decision) + "\",\"reason\":\"" +
                    json_escape(e.reason) + "\",\"outcome\":\"" + json_escape(e.outcome) + "\",\"warnings\":[";
    for (size_t i = 0; i < e.warnings.size(); i++) o += (i ? ",\"" : "\"") + json_escape(e.warnings[i]) + "\"";
    return o + "]}";
}

bool Ledger::append(LedgerEntry e) {
    if (e.ts.empty()) e.ts = utc_now_iso();
    // never a query string, never more than 256 bytes of path
    size_t q = e.path.find('?');
    if (q != std::string::npos) e.path.resize(q);
    if (e.path.size() > 256) e.path = e.path.substr(0, 256) + "...";
    std::string line = to_json(e) + "\n";
    std::lock_guard<std::mutex> lk(mu_);
    std::wstring wp = widen(path_);
    WIN32_FILE_ATTRIBUTE_DATA fa;
    if (GetFileAttributesExW(wp.c_str(), GetFileExInfoStandard, &fa)) {
        uint64_t sz = ((uint64_t)fa.nFileSizeHigh << 32) | fa.nFileSizeLow;
        if (sz + line.size() > max_bytes_) {
            DeleteFileW(widen(path_ + "." + std::to_string(keep_)).c_str());
            for (int k = keep_ - 1; k >= 1; k--)
                MoveFileExW(widen(path_ + "." + std::to_string(k)).c_str(), widen(path_ + "." + std::to_string(k + 1)).c_str(), MOVEFILE_REPLACE_EXISTING);
            MoveFileExW(wp.c_str(), widen(path_ + ".1").c_str(), MOVEFILE_REPLACE_EXISTING);
        }
    }
    HANDLE h = CreateFileW(wp.c_str(), FILE_APPEND_DATA, FILE_SHARE_READ, nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    DWORD wr = 0;
    BOOL ok = WriteFile(h, line.data(), (DWORD)line.size(), &wr, nullptr);
    CloseHandle(h);
    return ok && wr == line.size();
}

JsonlCount Ledger::remove(const LineTest& drop, bool dry) {
    std::lock_guard<std::mutex> lk(mu_);
    JsonlCount n = jsonl_remove(path_, drop, dry);
    for (int k = 1; k <= keep_; k++) n.add(jsonl_remove(path_ + "." + std::to_string(k), drop, dry));
    return n;
}

// minimal reader for the ledger's own flat lines
static bool read_json_string(std::string_view s, size_t& i, std::string& out) {
    if (i >= s.size() || s[i] != '"') return false;
    i++;
    out.clear();
    while (i < s.size() && s[i] != '"') {
        if (s[i] == '\\' && i + 1 < s.size()) {
            char c = s[i + 1];
            if (c == 'n') out += '\n';
            else if (c == 't') out += '\t';
            else if (c == 'r') out += '\r';
            else if (c == 'u' && i + 5 < s.size()) { out += '?'; i += 4; }
            else out += c;
            i += 2;
        } else out += s[i++];
    }
    if (i >= s.size()) return false;
    i++;
    return true;
}
static std::map<std::string, std::string> parse_flat(std::string_view s) {
    std::map<std::string, std::string> m;
    size_t i = 0;
    while (i < s.size()) {
        size_t q = s.find('"', i);
        if (q == std::string_view::npos) break;
        i = q;
        std::string key, val;
        if (!read_json_string(s, i, key)) break;
        while (i < s.size() && (s[i] == ':' || s[i] == ' ')) i++;
        if (i < s.size() && s[i] == '"') { if (!read_json_string(s, i, val)) break; }
        else if (i < s.size() && s[i] == '[') {
            int depth = 0;
            size_t st = i;
            bool inq = false;
            for (; i < s.size(); i++) {
                if (inq) { if (s[i] == '\\') i++; else if (s[i] == '"') inq = false; continue; }
                if (s[i] == '"') inq = true;
                else if (s[i] == '[') depth++;
                else if (s[i] == ']' && --depth == 0) { i++; break; }
            }
            val = std::string(s.substr(st, i - st));
        } else {
            size_t st = i;
            while (i < s.size() && s[i] != ',' && s[i] != '}') i++;
            val = std::string(s.substr(st, i - st));
        }
        m[key] = val;
        while (i < s.size() && (s[i] == ',' || s[i] == ' ' || s[i] == '}')) i++;
    }
    return m;
}

std::string Ledger::summary_json(std::string_view conversation) const {
    struct HostSum { uint64_t req = 0, denied = 0, out = 0, in = 0; std::set<std::string> clients; };
    std::map<std::string, HostSum> hosts;
    uint64_t req = 0, allowed = 0, denied = 0, out = 0, in = 0;
    std::string first, last;
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<std::string> files;
    for (int k = keep_; k >= 1; k--) files.push_back(path_ + "." + std::to_string(k));
    files.push_back(path_);
    for (const auto& f : files) {
        HANDLE h = CreateFileW(widen(f).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
        if (h == INVALID_HANDLE_VALUE) continue;
        std::string data;
        char buf[65536];
        DWORD got = 0;
        while (ReadFile(h, buf, sizeof buf, &got, nullptr) && got) data.append(buf, got);
        CloseHandle(h);
        size_t p = 0;
        while (p < data.size()) {
            size_t e = data.find('\n', p);
            if (e == std::string::npos) e = data.size();
            std::string_view line(data.data() + p, e - p);
            p = e + 1;
            if (line.size() < 2) continue;
            auto m = parse_flat(line);
            if (!conversation.empty() && m["conversation"] != conversation) continue;
            req++;
            bool deny = m["decision"] != "allow";
            (deny ? denied : allowed)++;
            uint64_t bo = strtoull(m["bytes_out"].c_str(), nullptr, 10), bi = strtoull(m["bytes_in"].c_str(), nullptr, 10);
            out += bo;
            in += bi;
            if (first.empty()) first = m["ts"];
            last = m["ts"];
            std::string hk = m["host"].find(':') != std::string::npos ? "[" + m["host"] + "]" : m["host"];
            auto& hs = hosts[hk + (m["port"] == "443" || m["port"] == "80" ? "" : ":" + m["port"])];
            hs.req++;
            hs.denied += deny;
            hs.out += bo;
            hs.in += bi;
            hs.clients.insert(m["client"]);
        }
    }
    std::string o = "{\"conversation\":\"" + json_escape(conversation) + "\",\"requests\":" + std::to_string(req) +
                    ",\"allowed\":" + std::to_string(allowed) + ",\"denied\":" + std::to_string(denied) +
                    ",\"bytes_out\":" + std::to_string(out) + ",\"bytes_in\":" + std::to_string(in) + ",\"first\":\"" +
                    json_escape(first) + "\",\"last\":\"" + json_escape(last) + "\",\"hosts\":[";
    bool firsth = true;
    for (auto& [h, s] : hosts) {
        o += firsth ? "" : ",";
        firsth = false;
        o += "{\"host\":\"" + json_escape(h) + "\",\"requests\":" + std::to_string(s.req) + ",\"denied\":" + std::to_string(s.denied) +
             ",\"bytes_out\":" + std::to_string(s.out) + ",\"bytes_in\":" + std::to_string(s.in) + ",\"clients\":[";
        bool fc = true;
        for (auto& c : s.clients) { o += (fc ? "\"" : ",\"") + json_escape(c) + "\""; fc = false; }
        o += "]}";
    }
    return o + "]}";
}

// ================================================================================================ policy
Egress::Egress(Policy policy, Limits limits, Ledger* ledger) : policy_(std::move(policy)), limits_(limits), ledger_(ledger) {
    if (limits_.max_redirects < 0) limits_.max_redirects = 0;
    if (limits_.max_redirects > 10) limits_.max_redirects = 10;
}

void Egress::set_allowed_hosts(std::vector<std::string> hosts) {
    std::lock_guard<std::mutex> lk(mu_);
    policy_.allowed_hosts = std::move(hosts);
}

bool Egress::host_allowed(std::string_view host) const {
    std::lock_guard<std::mutex> lk(mu_);
    return host_matches(policy_.allowed_hosts, host);
}

bool Egress::port_allowed(int port) const {
    return std::find(policy_.ports.begin(), policy_.ports.end(), port) != policy_.ports.end();
}

Egress::Verdict Egress::decide(const EgressAsk& ask) const {
    bool allowed = host_allowed(ask.host);
    if (allowed && ask.warnings.empty()) return {true, "allow-list"};
    if (!allowed && !policy_.ask_other_hosts) return {false, "host not allowed"};
    if (!policy_.approve)
        return {false, allowed ? "exfiltration signal and no approval callback" : "host not allowed and no approval callback"};
    EgressAsk a = ask;
    a.host_allowed = allowed;
    bool yes = false;
    try { yes = policy_.approve(a); } catch (...) { yes = false; }
    return yes ? Verdict{true, allowed ? "approved (signal)" : "approved"} : Verdict{false, "denied by the user"};
}

bool Egress::address_ok(const IpAddr& a, std::string& why) const {
    const char* cls = refused_address(a);
    if (!cls) return true;
    for (const auto& t : policy_.test_allow_addresses)
        if (t == a) return true;
    for (const auto& t : policy_.configured_addresses)
        if (t == a) return true;
    why = std::string("address refused (") + cls + ")";
    return false;
}

bool Egress::resolve_checked(const std::string& host, std::vector<IpAddr>& out, std::string& why) const {
    out.clear();
    IpAddr lit;
    if (parse_ipv4_literal(host, lit) || parse_ipv6_literal(host, lit)) {
        if (!address_ok(lit, why)) return false;
        out.push_back(lit);
        return true;
    }
    std::string w;
    if (!valid_host_name(host, w)) { why = w; return false; }
    std::vector<IpAddr> addrs;
    bool ok = policy_.resolve ? policy_.resolve(host, addrs, w) : system_resolve(host, addrs, w);
    if (!ok || addrs.empty()) { why = w.empty() ? "cannot resolve " + host : w; return false; }
    for (const auto& a : addrs) {   // one refused address refuses the name (no mixed answers)
        std::string r;
        if (!address_ok(a, r)) { why = host + " resolves to a refused address: " + r; return false; }
    }
    out = addrs;
    return true;
}

// ================================================================================================ sockets
namespace {

struct Sock {
    SOCKET s = INVALID_SOCKET;
    Sock() = default;
    explicit Sock(SOCKET x) : s(x) {}
    Sock(const Sock&) = delete;
    Sock& operator=(const Sock&) = delete;
    Sock(Sock&& o) noexcept : s(o.s) { o.s = INVALID_SOCKET; }
    ~Sock() { close(); }
    void close() { if (s != INVALID_SOCKET) { closesocket(s); s = INVALID_SOCKET; } }
};

int remaining(uint64_t deadline) {
    uint64_t t = now_ms();
    return t >= deadline ? 0 : (int)std::min<uint64_t>(deadline - t, 0x7fffffff);
}

// waits until readable (or writable); 1 ready, 0 timeout, -1 error
int wait_sock(SOCKET s, bool write, int ms) {
    fd_set fs;
    FD_ZERO(&fs);
    FD_SET(s, &fs);
    timeval tv{ms / 1000, (ms % 1000) * 1000};
    int r = select(0, write ? nullptr : &fs, write ? &fs : nullptr, nullptr, &tv);
    return r < 0 ? -1 : (r == 0 ? 0 : 1);
}

bool send_all(SOCKET s, const char* p, size_t n, uint64_t deadline) {
    while (n) {
        int ms = remaining(deadline);
        if (ms == 0 || wait_sock(s, true, ms) != 1) return false;
        int k = send(s, p, (int)std::min<size_t>(n, 1 << 20), 0);
        if (k <= 0) return false;
        p += k;
        n -= (size_t)k;
    }
    return true;
}
bool send_str(SOCKET s, const std::string& x, uint64_t deadline) { return send_all(s, x.data(), x.size(), deadline); }

// reads until "\r\n\r\n"; head gets the header block, extra the bytes after it
bool read_head(SOCKET s, std::string& head, std::string& extra, size_t cap, uint64_t deadline) {
    std::string buf;
    char tmp[4096];
    while (true) {
        size_t e = buf.find("\r\n\r\n");
        if (e != std::string::npos) {
            head = buf.substr(0, e + 4);
            extra = buf.substr(e + 4);
            return true;
        }
        if (buf.size() > cap) return false;
        int ms = remaining(deadline);
        if (ms == 0 || wait_sock(s, false, ms) != 1) return false;
        int k = recv(s, tmp, sizeof tmp, 0);
        if (k <= 0) return false;
        buf.append(tmp, (size_t)k);
    }
}

bool read_exact(SOCKET s, std::string& into, size_t want, uint64_t deadline) {
    char tmp[16384];
    while (into.size() < want) {
        int ms = remaining(deadline);
        if (ms == 0 || wait_sock(s, false, ms) != 1) return false;
        int k = recv(s, tmp, (int)std::min<size_t>(sizeof tmp, want - into.size()), 0);
        if (k <= 0) return false;
        into.append(tmp, (size_t)k);
    }
    return true;
}

SOCKET connect_checked(const std::vector<IpAddr>& addrs, int port, uint64_t deadline, std::string& why) {
    for (const auto& a : addrs) {
        SOCKET s = socket(a.v6 ? AF_INET6 : AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (s == INVALID_SOCKET) continue;
        u_long nb = 1;
        ioctlsocket(s, FIONBIO, &nb);
        sockaddr_storage ss = {};
        int len;
        if (a.v6) {
            auto* p = (sockaddr_in6*)&ss;
            p->sin6_family = AF_INET6;
            p->sin6_port = htons((u_short)port);
            memcpy(&p->sin6_addr, a.b, 16);
            len = sizeof(sockaddr_in6);
        } else {
            auto* p = (sockaddr_in*)&ss;
            p->sin_family = AF_INET;
            p->sin_port = htons((u_short)port);
            memcpy(&p->sin_addr, a.b, 4);
            len = sizeof(sockaddr_in);
        }
        int r = connect(s, (sockaddr*)&ss, len);
        if (r == 0 || WSAGetLastError() == WSAEWOULDBLOCK) {
            int ms = std::min(remaining(deadline), 10000);
            if (ms > 0 && wait_sock(s, true, ms) == 1) {
                int err = 0, el = sizeof err;
                getsockopt(s, SOL_SOCKET, SO_ERROR, (char*)&err, &el);
                if (err == 0) return s;
            }
        }
        closesocket(s);
        if (remaining(deadline) == 0) break;
    }
    why = "connection failed";
    return INVALID_SOCKET;
}

// Copies both ways until one side closes, the deadline passes, cap_in bytes came from upstream, or stop is set.
std::string relay(SOCKET client, SOCKET up, uint64_t deadline, uint64_t cap_in, std::atomic<uint64_t>& out_bytes,
                  std::atomic<uint64_t>& in_bytes, const std::atomic<bool>* stop) {
    std::vector<char> buf(65536);
    while (true) {
        if (stop && stop->load()) return "stopped";
        int ms = remaining(deadline);
        if (ms == 0) return "time cap";
        fd_set rf;
        FD_ZERO(&rf);
        FD_SET(client, &rf);
        FD_SET(up, &rf);
        int slice = std::min(ms, 200);
        timeval tv{slice / 1000, (slice % 1000) * 1000};
        int r = select(0, &rf, nullptr, nullptr, &tv);
        if (r < 0) return "error";
        if (r == 0) continue;
        if (FD_ISSET(client, &rf)) {
            int k = recv(client, buf.data(), (int)buf.size(), 0);
            if (k <= 0) return "closed";
            if (!send_all(up, buf.data(), (size_t)k, deadline)) return "closed";
            out_bytes += (uint64_t)k;
        }
        if (FD_ISSET(up, &rf)) {
            int k = recv(up, buf.data(), (int)buf.size(), 0);
            if (k <= 0) return "closed";
            if (in_bytes.load() + (uint64_t)k > cap_in) return "size cap";
            if (!send_all(client, buf.data(), (size_t)k, deadline)) return "closed";
            in_bytes += (uint64_t)k;
        }
    }
}

// does the peer of an accepted 127.0.0.1 connection belong to this process? (fail closed)
bool peer_is_this_process(SOCKET s) {
    using Fn = DWORD(WINAPI*)(PVOID, PDWORD, BOOL, ULONG, TCP_TABLE_CLASS, ULONG);
    static Fn fn = [] {
        HMODULE h = load_system_dll(L"iphlpapi.dll");
        return h ? (Fn)(void*)GetProcAddress(h, "GetExtendedTcpTable") : (Fn) nullptr;
    }();
    if (!fn) return false;
    sockaddr_in peer = {}, self = {};
    int pl = sizeof peer, sl = sizeof self;
    if (getpeername(s, (sockaddr*)&peer, &pl) != 0 || getsockname(s, (sockaddr*)&self, &sl) != 0) return false;
    if (peer.sin_family != AF_INET) return false;
    for (int attempt = 0; attempt < 3; attempt++) {
        DWORD size = 0;
        fn(nullptr, &size, FALSE, AF_INET, TCP_TABLE_OWNER_PID_CONNECTIONS, 0);
        std::vector<char> buf(size + 4096);
        size = (DWORD)buf.size();
        if (fn(buf.data(), &size, FALSE, AF_INET, TCP_TABLE_OWNER_PID_CONNECTIONS, 0) != NO_ERROR) continue;
        auto* t = (MIB_TCPTABLE_OWNER_PID*)buf.data();
        for (DWORD i = 0; i < t->dwNumEntries; i++) {
            const auto& r = t->table[i];
            if (r.dwLocalAddr == peer.sin_addr.s_addr && (u_short)r.dwLocalPort == peer.sin_port &&
                r.dwRemoteAddr == self.sin_addr.s_addr && (u_short)r.dwRemotePort == self.sin_port)
                return r.dwOwningPid == GetCurrentProcessId();
        }
    }
    return false;
}

std::string base64_decode(std::string_view s) {
    auto val = [](char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+') return 62;
        if (c == '/') return 63;
        return -1;
    };
    std::string o;
    int acc = 0, bits = 0;
    for (char c : s) {
        if (c == '=') break;
        int v = val(c);
        if (v < 0) return {};
        acc = (acc << 6) | v;
        bits += 6;
        if (bits >= 8) { bits -= 8; o += (char)((acc >> bits) & 0xff); }
    }
    return o;
}

bool const_time_eq(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    unsigned char d = 0;
    for (size_t i = 0; i < a.size(); i++) d |= (unsigned char)(a[i] ^ b[i]);
    return d == 0;
}

struct Head {
    std::string method, target, version;
    std::vector<std::pair<std::string, std::string>> headers;   // original names, trimmed values
    std::string get(std::string_view name) const {
        for (auto& [k, v] : headers) if (ieq(k, name)) return v;
        return {};
    }
    int count(std::string_view name) const {
        int n = 0;
        for (auto& kv : headers) n += ieq(kv.first, name);
        return n;
    }
};

bool parse_head(const std::string& raw, Head& h) {
    size_t e = raw.find("\r\n");
    if (e == std::string::npos) return false;
    std::string_view line(raw.data(), e);
    size_t a = line.find(' '), b = line.rfind(' ');
    if (a == std::string_view::npos || b == a) return false;
    h.method = std::string(line.substr(0, a));
    h.target = std::string(line.substr(a + 1, b - a - 1));
    h.version = std::string(line.substr(b + 1));
    if (h.version != "HTTP/1.1" && h.version != "HTTP/1.0") return false;
    if (h.target.find(' ') != std::string::npos) return false;
    size_t p = e + 2;
    while (p < raw.size()) {
        size_t q = raw.find("\r\n", p);
        if (q == std::string::npos || q == p) break;
        std::string_view l(raw.data() + p, q - p);
        p = q + 2;
        size_t c = l.find(':');
        if (c == std::string_view::npos || c == 0) return false;
        std::string_view k = l.substr(0, c);
        for (char ch : k) if (ch == ' ' || ch == '\t') return false;   // no obs-fold, no space before colon
        h.headers.emplace_back(std::string(k), std::string(trim(l.substr(c + 1))));
    }
    return true;
}

// host:port of a CONNECT target (IPv6 in brackets)
bool parse_authority(std::string_view t, std::string& host, int& port) {
    std::string_view hp;
    std::string_view pp;
    if (!t.empty() && t[0] == '[') {
        size_t rb = t.find(']');
        if (rb == std::string_view::npos || rb + 1 >= t.size() || t[rb + 1] != ':') return false;
        hp = t.substr(1, rb - 1);
        pp = t.substr(rb + 2);
        IpAddr a;
        if (!parse_ipv6_literal(hp, a)) return false;
        host = ip_to_string(a);
    } else {
        size_t c = t.rfind(':');
        if (c == std::string_view::npos) return false;
        hp = t.substr(0, c);
        pp = t.substr(c + 1);
        host = lower(hp);
        if (host.find_first_of(":[]@%\\") != std::string::npos) return false;
    }
    if (pp.empty() || pp.size() > 5) return false;
    port = 0;
    for (char c : pp) { if (!is_digit(c)) return false; port = port * 10 + (c - '0'); }
    return port >= 1 && port <= 65535;
}

bool host_syntax_ok(const std::string& host, std::string& why) {
    IpAddr a;
    if (parse_ipv4_literal(host, a) || parse_ipv6_literal(host, a)) return true;
    return valid_host_name(host, why);
}

const char* kHopHeaders[] = {"proxy-connection", "proxy-authorization", "connection", "keep-alive", "te", "trailer",
                             "upgrade", "proxy-authenticate"};

}  // namespace

// ================================================================================================ proxy core
// One engine for both uses: the PUBLIC proxy (token per client, policy decisions, ledger) and the PRIVATE tunnel of
// one fetch (connections from this process only, exactly the host and port the fetch approved for the current hop).
// WinHTTP never sends a request for 127.0.0.1 through a proxy, whatever its bypass list says, so it would leave the
// tunnel. A fetch of a loopback address therefore names this host, which the tunnel reads as the approved address.
static const char* const kLoopbackAlias = "loopback.nc-egress.invalid";

struct ProxyCore {
    Egress& eg;
    bool internal = false;
    ProxyLimits lim;
    Sock listener;
    int port = 0;
    std::atomic<bool> stopping{false};
    std::thread accept_thread;
    std::mutex mu;
    std::set<SOCKET> open_socks;
    int active = 0;

    struct Client { std::string label, project, conversation; const PrivateContext* ctx; };
    std::map<std::string, Client> clients;   // token -> client (public proxy)

    // private tunnel state (one fetch)
    std::string exp_host;
    int exp_port = 0;
    bool exp_tunnel = false;
    bool exp_alias = false;                // the request names kLoopbackAlias and means exp_host
    uint64_t deadline = 0;
    uint64_t cap_in = 0;
    std::atomic<uint64_t> wire_in{0}, wire_out{0};
    std::atomic<int> connections{0};
    std::string refused;   // last refusal of the private tunnel

    explicit ProxyCore(Egress& e) : eg(e) {}

    bool start(std::string& why) {
        if (!wsa_ready()) { why = "network stack unavailable"; return false; }
        SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (s == INVALID_SOCKET) { why = "cannot create the proxy socket"; return false; }
        listener.s = s;
        BOOL excl = TRUE;
        setsockopt(s, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, (const char*)&excl, sizeof excl);
        sockaddr_in a = {};
        a.sin_family = AF_INET;
        a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        a.sin_port = 0;
        if (bind(s, (sockaddr*)&a, sizeof a) != 0 || listen(s, 16) != 0) { why = "cannot bind the proxy on 127.0.0.1"; listener.close(); return false; }
        int al = sizeof a;
        getsockname(s, (sockaddr*)&a, &al);
        port = ntohs(a.sin_port);
        accept_thread = std::thread([this] { accept_loop(); });
        return true;
    }

    void stop() {
        stopping = true;
        if (accept_thread.joinable()) accept_thread.join();
        listener.close();
        {
            std::lock_guard<std::mutex> lk(mu);
            for (SOCKET s : open_socks) shutdown(s, SD_BOTH);
        }
        while (true) {   // workers are detached: wait until each one has left handle()
            {
                std::lock_guard<std::mutex> lk(mu);
                for (SOCKET s : open_socks) shutdown(s, SD_BOTH);
                if (active == 0) break;
            }
            Sleep(10);
        }
    }

    void accept_loop() {
        while (!stopping) {
            if (wait_sock(listener.s, false, 100) != 1) continue;
            SOCKET c = accept(listener.s, nullptr, nullptr);
            if (c == INVALID_SOCKET) continue;
            std::lock_guard<std::mutex> lk(mu);
            if (active >= lim.max_connections) { closesocket(c); continue; }
            active++;
            open_socks.insert(c);
            std::thread([this, c] {
                handle(c);
                std::lock_guard<std::mutex> lk2(mu);
                open_socks.erase(c);
                closesocket(c);
                active--;
            }).detach();
        }
    }

    void track(SOCKET s, bool add) {
        std::lock_guard<std::mutex> lk(mu);
        if (add) open_socks.insert(s); else open_socks.erase(s);
    }

    void refuse(SOCKET c, int code, const std::string& reason, uint64_t dl) {
        const char* txt = code == 407 ? "Proxy Authentication Required" : code == 400 ? "Bad Request" : code == 411 ? "Length Required" : code == 502 ? "Bad Gateway" : "Forbidden";
        std::string body = "egress refused: " + reason + "\n";
        std::string r = "HTTP/1.1 " + std::to_string(code) + " " + txt + "\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Length: " +
                        std::to_string(body.size()) + "\r\nConnection: close\r\n";
        if (code == 407) r += "Proxy-Authenticate: Basic realm=\"nc-egress\"\r\n";
        r += "\r\n" + body;
        send_str(c, r, dl);
        if (internal) { std::lock_guard<std::mutex> lk(mu); refused = reason; }
    }

    void log(const Client* cl, const std::string& method, const std::string& scheme, const std::string& host, int p,
             const std::string& path, uint64_t bo, uint64_t bi, int status, bool allow, const std::string& reason,
             const std::string& outcome, const std::vector<std::string>& warnings) {
        if (internal || !eg.ledger()) return;
        LedgerEntry e;
        e.client = cl ? "proxy:" + cl->label : "proxy:unknown";
        if (cl) { e.project = cl->project; e.conversation = cl->conversation; }
        e.method = method;
        e.scheme = scheme;
        e.host = host;
        e.port = p;
        e.path = warnings.empty() ? path : "[redacted]";
        e.bytes_out = bo;
        e.bytes_in = bi;
        e.status = status;
        e.decision = allow ? "allow" : "deny";
        e.reason = reason;
        e.outcome = outcome;
        e.warnings = warnings;
        eg.ledger()->append(std::move(e));
    }

    void handle(SOCKET c) {
        uint64_t dl_head = now_ms() + (uint64_t)lim.head_timeout_ms;
        if (internal) {
            if (!peer_is_this_process(c)) return;   // nobody else may use the private tunnel
            connections++;
            std::lock_guard<std::mutex> lk(mu);
            dl_head = std::min(dl_head, deadline);
        }
        std::string raw, extra;
        if (!read_head(c, raw, extra, 16384, dl_head)) { refuse(c, 400, "malformed or slow request head", dl_head); return; }
        Head h;
        if (!parse_head(raw, h)) { refuse(c, 400, "malformed request head", dl_head); return; }

        const Client* cl = nullptr;
        Client clcopy;
        if (!internal) {
            std::string pa = h.get("Proxy-Authorization");
            std::string tok;
            if (starts_with_ci(pa, "basic ")) {
                std::string dec = base64_decode(trim(std::string_view(pa).substr(6)));
                size_t colon = dec.find(':');
                if (colon != std::string::npos) tok = dec.substr(colon + 1);
            }
            {
                std::lock_guard<std::mutex> lk(mu);
                for (auto& [t, v] : clients)
                    if (!tok.empty() && const_time_eq(t, tok)) { clcopy = v; cl = &clcopy; }
            }
            if (!cl) { refuse(c, 407, "proxy token missing or wrong", dl_head); return; }
        }

        bool tunnel = h.method == "CONNECT";
        std::string host;
        int tport = 0;
        Url u;
        std::string why;
        if (tunnel) {
            if (!parse_authority(h.target, host, tport)) { refuse(c, 400, "invalid CONNECT target", dl_head); return; }
            if (!host_syntax_ok(host, why)) { log(cl, "CONNECT", "https", host, tport, "", 0, 0, 0, false, why, "refused", {}); refuse(c, 403, why, dl_head); return; }
        } else {
            if (!starts_with_ci(h.target, "http://")) {
                refuse(c, 400, starts_with_ci(h.target, "https://") ? "use CONNECT for https" : "absolute http:// URL or CONNECT required", dl_head);
                return;
            }
            if (internal) {
                std::lock_guard<std::mutex> lk(mu);
                const std::string pre = std::string("http://") + kLoopbackAlias;
                char next = h.target.size() > pre.size() ? h.target[pre.size()] : '/';
                if (exp_alias && starts_with_ci(h.target, pre) && (next == ':' || next == '/'))
                    h.target = "http://" + (exp_host.find(':') != std::string::npos ? "[" + exp_host + "]" : exp_host) + h.target.substr(pre.size());
            }
            if (!parse_url(h.target, u, why)) { log(cl, h.method, "http", "", 0, "", 0, 0, 0, false, why, "refused", {}); refuse(c, 403, why, dl_head); return; }
            host = u.host;
            tport = u.port;
            if (h.method != "GET" && h.method != "HEAD" && h.method != "POST" && h.method != "PUT" && h.method != "DELETE" &&
                h.method != "PATCH" && h.method != "OPTIONS") { refuse(c, 400, "method not supported", dl_head); return; }
            if (h.count("Transfer-Encoding") || h.count("Content-Length") > 1) { refuse(c, 411, "only a single Content-Length request body is accepted", dl_head); return; }
        }

        // body of a forwarded request (read before the decision: signals look at it)
        std::string body = tunnel ? std::string() : extra;
        if (!tunnel) {
            std::string cls = h.get("Content-Length");
            size_t want = 0;
            if (!cls.empty()) {
                for (char ch : cls) if (!is_digit(ch)) { refuse(c, 400, "invalid Content-Length", dl_head); return; }
                want = (size_t)strtoull(cls.c_str(), nullptr, 10);
            }
            if (want > eg.limits().max_request_body) { refuse(c, 403, "request body too large", dl_head); return; }
            if (body.size() > want) body.resize(want);
            if (!read_exact(c, body, want, dl_head)) { refuse(c, 400, "request body incomplete", dl_head); return; }
        }

        std::vector<std::string> warnings;
        bool allow = false;
        std::string reason;
        if (internal) {
            std::lock_guard<std::mutex> lk(mu);
            allow = host == exp_host && tport == exp_port && tunnel == exp_tunnel;
            reason = allow ? "fetch" : "target differs from the approved request";
        } else {
            if (!eg.port_allowed(tport)) { log(cl, h.method, tunnel ? "https" : "http", host, tport, "", 0, 0, 0, false, "port not allowed", "refused", {}); refuse(c, 403, "port not allowed", dl_head); return; }
            EgressAsk ask;
            ask.client = "proxy:" + cl->label;
            ask.project = cl->project;
            ask.conversation = cl->conversation;
            ask.method = h.method;
            ask.host = host;
            ask.port = tport;
            ask.tunnel = tunnel;
            if (tunnel) {
                ask.url = "https://" + (host.find(':') != std::string::npos ? "[" + host + "]" : host) + ":" + std::to_string(tport);
                warnings = host_signals(host, cl->ctx);
            } else {
                ask.url = u.str();
                warnings = exfil_signals(percent_decode(u.target()) + "\n" + body, cl->ctx);
                auto hw = host_signals(host, cl->ctx);
                warnings.insert(warnings.end(), hw.begin(), hw.end());
            }
            ask.warnings = warnings;
            auto v = eg.decide(ask);
            allow = v.allow;
            reason = v.reason;
        }
        if (!allow) {
            log(cl, h.method, tunnel ? "https" : "http", host, tport, u.path, 0, 0, 0, false, reason, "refused", warnings);
            refuse(c, 403, reason, dl_head);
            return;
        }
        uint64_t dl = internal ? deadline : now_ms() + (uint64_t)lim.tunnel_timeout_ms;
        uint64_t cap = internal ? cap_in : lim.tunnel_max_bytes;
        std::vector<IpAddr> addrs;
        if (!eg.resolve_checked(host, addrs, why)) {
            log(cl, h.method, tunnel ? "https" : "http", host, tport, u.path, 0, 0, 0, false, why, "refused", warnings);
            refuse(c, 403, why, dl_head);
            return;
        }
        Sock up(connect_checked(addrs, tport, dl, why));
        if (up.s == INVALID_SOCKET) {
            log(cl, h.method, tunnel ? "https" : "http", host, tport, u.path, 0, 0, 0, true, reason, "error: " + why, warnings);
            refuse(c, 502, why, dl_head);
            return;
        }
        track(up.s, true);
        std::atomic<uint64_t> bo{0}, bi{0};
        std::atomic<uint64_t>& out_ctr = internal ? wire_out : bo;
        std::atomic<uint64_t>& in_ctr = internal ? wire_in : bi;
        std::string end;
        if (tunnel) {
            if (!send_str(c, "HTTP/1.1 200 Connection established\r\n\r\n", dl)) { track(up.s, false); return; }
            if (!extra.empty()) { send_str(up.s, extra, dl); out_ctr += extra.size(); }
            end = relay(c, up.s, dl, cap, out_ctr, in_ctr, &stopping);
        } else {
            std::string fwd = h.method + " " + u.target() + " HTTP/1.1\r\n";
            bool have_host = false;
            for (auto& [k, v] : h.headers) {
                std::string lk = lower(k);
                bool hop = false;
                for (const char* x : kHopHeaders) hop |= lk == x;
                if (hop) continue;
                if (!internal && (lk == "cookie" || lk == "authorization")) continue;   // plain http: no credentials
                if (lk == "host") { have_host = true; fwd += "Host: " + u.authority() + "\r\n"; continue; }
                fwd += k + ": " + v + "\r\n";
            }
            if (!have_host) fwd += "Host: " + u.authority() + "\r\n";
            fwd += "Connection: close\r\n\r\n";
            if (!send_str(up.s, fwd, dl) || (!body.empty() && !send_str(up.s, body, dl))) end = "closed";
            else {
                out_ctr += fwd.size() + body.size();
                end = relay(c, up.s, dl, cap, out_ctr, in_ctr, &stopping);
            }
        }
        track(up.s, false);
        if (internal && (end == "time cap" || end == "size cap")) {
            std::lock_guard<std::mutex> lk(mu);
            refused = end;
        }
        log(cl, h.method, tunnel ? "https" : "http", host, tport, tunnel ? "" : u.path, bo.load(), bi.load(), 0, true, reason,
            end == "closed" ? "ok" : end, warnings);
    }
};

struct Proxy::Impl {
    ProxyCore core;
    explicit Impl(Egress& e) : core(e) {}
};

Proxy::Proxy(Egress& egress, ProxyLimits limits) : impl_(new Impl(egress)) { impl_->core.lim = limits; }
Proxy::~Proxy() { stop(); }
bool Proxy::start(std::string& why) { return impl_->core.start(why); }
void Proxy::stop() { if (impl_) impl_->core.stop(); }
int Proxy::port() const { return impl_->core.port; }

std::string Proxy::add_client(std::string label, std::string project, std::string conversation, const PrivateContext* ctx) {
    unsigned char r[16];
    if (!secure_random(r, sizeof r)) return {};
    static const char* hx = "0123456789abcdef";
    std::string tok;
    for (unsigned char b : r) { tok += hx[b >> 4]; tok += hx[b & 15]; }
    std::lock_guard<std::mutex> lk(impl_->core.mu);
    impl_->core.clients[tok] = ProxyCore::Client{std::move(label), std::move(project), std::move(conversation), ctx};
    return tok;
}
void Proxy::remove_client(const std::string& token) {
    std::lock_guard<std::mutex> lk(impl_->core.mu);
    impl_->core.clients.erase(token);
}
std::string Proxy::proxy_url(const std::string& token) const {
    return "http://nc:" + token + "@127.0.0.1:" + std::to_string(impl_->core.port);
}

// ================================================================================================ WinHTTP fetch
std::function<void(int port)> g_test_tunnel_hook;

namespace {

struct WinHttp {
    bool ok = false;
    decltype(&WinHttpOpen) Open = nullptr;
    decltype(&WinHttpConnect) Connect = nullptr;
    decltype(&WinHttpOpenRequest) OpenRequest = nullptr;
    decltype(&WinHttpSetOption) SetOption = nullptr;
    decltype(&WinHttpSetTimeouts) SetTimeouts = nullptr;
    decltype(&WinHttpSendRequest) SendRequest = nullptr;
    decltype(&WinHttpReceiveResponse) ReceiveResponse = nullptr;
    decltype(&WinHttpQueryHeaders) QueryHeaders = nullptr;
    decltype(&WinHttpReadData) ReadData = nullptr;
    decltype(&WinHttpCloseHandle) CloseHandle = nullptr;
};
const WinHttp& winhttp() {
    static WinHttp w = [] {
        WinHttp a;
        HMODULE h = load_system_dll(L"winhttp.dll");
        if (!h) return a;
#define NC_LOAD(f, n) a.f = (decltype(a.f))(void*)GetProcAddress(h, n); if (!a.f) return a;
        NC_LOAD(Open, "WinHttpOpen")
        NC_LOAD(Connect, "WinHttpConnect")
        NC_LOAD(OpenRequest, "WinHttpOpenRequest")
        NC_LOAD(SetOption, "WinHttpSetOption")
        NC_LOAD(SetTimeouts, "WinHttpSetTimeouts")
        NC_LOAD(SendRequest, "WinHttpSendRequest")
        NC_LOAD(ReceiveResponse, "WinHttpReceiveResponse")
        NC_LOAD(QueryHeaders, "WinHttpQueryHeaders")
        NC_LOAD(ReadData, "WinHttpReadData")
        NC_LOAD(CloseHandle, "WinHttpCloseHandle")
#undef NC_LOAD
        a.ok = true;
        return a;
    }();
    return w;
}

struct HInet {
    HINTERNET h = nullptr;
    explicit HInet(HINTERNET x = nullptr) : h(x) {}
    ~HInet() { if (h) winhttp().CloseHandle(h); }
    HInet(const HInet&) = delete;
    HInet& operator=(const HInet&) = delete;
};

std::string query_header(HINTERNET r, DWORD which) {
    DWORD len = 0;
    winhttp().QueryHeaders(r, which, WINHTTP_HEADER_NAME_BY_INDEX, nullptr, &len, WINHTTP_NO_HEADER_INDEX);
    if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || len == 0) return {};
    std::wstring w(len / sizeof(wchar_t) + 1, L'\0');
    if (!winhttp().QueryHeaders(r, which, WINHTTP_HEADER_NAME_BY_INDEX, w.data(), &len, WINHTTP_NO_HEADER_INDEX)) return {};
    return narrow(w.c_str(), (int)(len / sizeof(wchar_t)));
}

}  // namespace

FetchResult Egress::fetch(const FetchRequest& req) {
    FetchResult res;
    const uint64_t deadline = now_ms() + (uint64_t)std::max(1, limits_.timeout_ms);
    auto fail = [&](std::string e) { res.ok = false; res.error = std::move(e); return res; };
    const WinHttp& W = winhttp();
    if (!W.ok) return fail("WinHTTP is not available");
    std::string method = req.method.empty() ? "GET" : req.method;
    for (auto& ch : method) ch = (char)std::toupper((unsigned char)ch);
    bool method_ok = method == "GET" || method == "HEAD" || method == "POST" || (req.configured_endpoint && method == "DELETE");
    if (!method_ok) return fail("method not allowed (GET, HEAD or POST)");
    std::string body = method == "POST" ? req.body : std::string();
    if (body.size() > limits_.max_request_body) return fail("request body too large");
    // extra headers: tokens only, no line breaks, nothing that changes the framing, the target or the credentials
    std::wstring extra_hdrs;
    std::string body_type = req.content_type;
    bool have_accept = false;
    for (const auto& [k, val] : req.headers) {
        if (k.empty() || k.size() > 64 || val.size() > 8192) return fail("invalid request header");
        for (char ch : k)
            if (!(std::isalnum((unsigned char)ch) || ch == '-' || ch == '_')) return fail("invalid request header name");
        for (unsigned char ch : val)
            if (ch == '\r' || ch == '\n' || ch == 0) return fail("a request header contains a line break");
        std::string lk = lower(k);
        if (lk == "host" || lk == "content-length" || lk == "transfer-encoding" || lk == "connection" || lk == "cookie" ||
            lk == "upgrade" || lk == "te" || lk.rfind("proxy-", 0) == 0)
            return fail("request header not allowed: " + k);
        if (lk == "content-type") { body_type = val; continue; }
        if (lk == "accept") have_accept = true;
        extra_hdrs += widen(k) + L": " + widen(val) + L"\r\n";
    }

    Url url;
    std::string why;
    if (!parse_url(req.url, url, why)) return fail("URL refused: " + why);

    // the private tunnel: WinHTTP connects only to it, it connects only to the approved, checked address
    ProxyCore tun(*this);
    tun.internal = true;
    tun.lim.max_connections = 4;
    if (!tun.start(why)) return fail("egress tunnel: " + why);
    struct Stopper { ProxyCore& t; ~Stopper() { t.stop(); } } stopper{tun};
    if (g_test_tunnel_hook) g_test_tunnel_hook(tun.port);

    std::wstring proxy = L"127.0.0.1:" + std::to_wstring(tun.port);
    HInet session(W.Open(L"nc-egress/1.2", WINHTTP_ACCESS_TYPE_NAMED_PROXY, proxy.c_str(), L"<-loopback>", 0));
    if (!session.h) return fail("WinHTTP session failed");
    DWORD v = WINHTTP_OPTION_REDIRECT_POLICY_NEVER;
    W.SetOption(session.h, WINHTTP_OPTION_REDIRECT_POLICY, &v, sizeof v);
    v = WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_2 | WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_3;
    if (!W.SetOption(session.h, WINHTTP_OPTION_SECURE_PROTOCOLS, &v, sizeof v)) {
        v = WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_2;
        if (!W.SetOption(session.h, WINHTTP_OPTION_SECURE_PROTOCOLS, &v, sizeof v)) return fail("cannot require TLS 1.2");
    }

    std::set<std::string> approved_hosts;   // asked once per host per fetch
    uint64_t decoded_total = 0;
    for (int hop = 0;; hop++) {
        if (hop > limits_.max_redirects) return fail("too many redirects (more than " + std::to_string(limits_.max_redirects) + ")");
        // checks of this hop
        if (url.host_is_ip && !address_ok(url.ip, why)) return fail("URL refused: " + why);
        if (!port_allowed(url.port)) return fail("port " + std::to_string(url.port) + " not allowed");
        EgressAsk ask;
        ask.client = req.client;
        ask.project = req.project;
        ask.conversation = req.conversation;
        ask.method = method;
        ask.url = url.str();
        ask.host = url.host;
        ask.port = url.port;
        if (!req.configured_endpoint) {
            ask.warnings = exfil_signals(percent_decode(url.target()) + "\n" + body, req.private_ctx);
            auto hw = host_signals(url.host, req.private_ctx);
            ask.warnings.insert(ask.warnings.end(), hw.begin(), hw.end());
        }
        Verdict vd;
        if (ask.warnings.empty() && approved_hosts.count(url.host)) vd = {true, "approved"};
        else vd = decide(ask);
        LedgerEntry le;
        le.client = req.client;
        le.project = req.project;
        le.conversation = req.conversation;
        le.method = method;
        le.scheme = url.scheme;
        le.host = url.host;
        le.port = url.port;
        le.path = ask.warnings.empty() ? url.path : "[redacted]";
        le.warnings = ask.warnings;
        le.reason = vd.reason;
        auto finish = [&](const std::string& outcome) {
            if (!ledger_) return;
            LedgerEntry e = le;
            e.outcome = outcome;
            ledger_->append(std::move(e));
        };
        if (!vd.allow) {
            le.decision = "deny";
            finish("refused");
            return fail("request refused: " + vd.reason + " (" + url.host + ")");
        }
        le.decision = "allow";
        if (!ask.warnings.empty()) res.warnings.insert(res.warnings.end(), ask.warnings.begin(), ask.warnings.end());
        approved_hosts.insert(url.host);

        bool https = url.scheme == "https";
        const char* cls = url.host_is_ip ? refused_address_class(url.ip) : nullptr;
        bool loop = cls && !strcmp(cls, "loopback");
        if (loop && https) { finish("refused"); return fail("https to a loopback address is not supported: use http"); }
        {
            std::lock_guard<std::mutex> lk(tun.mu);
            tun.exp_host = url.host;
            tun.exp_port = url.port;
            tun.exp_tunnel = https;
            tun.exp_alias = loop;
            tun.deadline = deadline;
            tun.cap_in = limits_.max_wire_bytes;
            tun.refused.clear();
        }
        tun.wire_in = 0;
        tun.wire_out = 0;
        int conns_before = tun.connections.load();
        auto tunnel_refusal = [&]() -> std::string { std::lock_guard<std::mutex> lk(tun.mu); return tun.refused; };
        auto hop_fail = [&](std::string e) {
            std::string r = tunnel_refusal();
            if (!r.empty()) e = r == "time cap" ? "time limit reached" : r == "size cap" ? "response larger than the size cap" : r;
            le.bytes_in = tun.wire_in;
            le.bytes_out = tun.wire_out;
            res.bytes_in += le.bytes_in;
            res.bytes_out += le.bytes_out;
            finish("error: " + e);
            return fail(e);
        };

        std::wstring whost = widen(loop ? std::string(kLoopbackAlias) : url.host);
        HInet conn(W.Connect(session.h, whost.c_str(), (INTERNET_PORT)url.port, 0));
        if (!conn.h) return hop_fail("WinHTTP connect failed");
        std::wstring wtarget = widen(url.target()), wmethod = widen(method);
        DWORD flags = WINHTTP_FLAG_ESCAPE_DISABLE | WINHTTP_FLAG_ESCAPE_DISABLE_QUERY | (https ? WINHTTP_FLAG_SECURE : 0);
        HInet rq(W.OpenRequest(conn.h, wmethod.c_str(), wtarget.c_str(), nullptr, WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, flags));
        if (!rq.h) return hop_fail("WinHTTP request failed");
        v = WINHTTP_DISABLE_COOKIES | WINHTTP_DISABLE_REDIRECTS | WINHTTP_DISABLE_AUTHENTICATION | WINHTTP_DISABLE_KEEP_ALIVE;
        if (!W.SetOption(rq.h, WINHTTP_OPTION_DISABLE_FEATURE, &v, sizeof v)) return hop_fail("cannot disable cookies and authentication");
        v = WINHTTP_AUTOLOGON_SECURITY_LEVEL_HIGH;
        if (!W.SetOption(rq.h, WINHTTP_OPTION_AUTOLOGON_POLICY, &v, sizeof v)) return hop_fail("cannot disable automatic logon");
        if (https && !W.SetOption(rq.h, WINHTTP_OPTION_CLIENT_CERT_CONTEXT, WINHTTP_NO_CLIENT_CERT_CONTEXT, 0))
            return hop_fail("cannot disable client certificates");
        v = WINHTTP_DECOMPRESSION_FLAG_GZIP | WINHTTP_DECOMPRESSION_FLAG_DEFLATE;
        bool decompress = W.SetOption(rq.h, WINHTTP_OPTION_DECOMPRESSION, &v, sizeof v) != FALSE;
        int ms = remaining(deadline);
        if (ms == 0) return hop_fail("time limit reached");
        W.SetTimeouts(rq.h, ms, ms, ms, ms);
        std::wstring hdrs = have_accept ? std::wstring() : L"Accept: text/html,application/xhtml+xml,text/plain;q=0.9,application/json;q=0.8,*/*;q=0.1\r\n";
        hdrs += extra_hdrs;
        if (!body.empty()) hdrs += L"Content-Type: " + widen(body_type.empty() ? "application/x-www-form-urlencoded" : body_type) + L"\r\n";
        if (!W.SendRequest(rq.h, hdrs.c_str(), (DWORD)-1, body.empty() ? WINHTTP_NO_REQUEST_DATA : (LPVOID)body.data(),
                           (DWORD)body.size(), (DWORD)body.size(), 0)) {
            DWORD e = GetLastError();
            if (e == ERROR_WINHTTP_SECURE_FAILURE) return hop_fail("TLS certificate validation failed");
            if (e == ERROR_WINHTTP_TIMEOUT) return hop_fail("time limit reached");
            return hop_fail("send failed (WinHTTP error " + std::to_string(e) + ")");
        }
        if (!W.ReceiveResponse(rq.h, nullptr)) {
            DWORD e = GetLastError();
            if (e == ERROR_WINHTTP_SECURE_FAILURE) return hop_fail("TLS certificate validation failed");
            if (e == ERROR_WINHTTP_TIMEOUT) return hop_fail("time limit reached");
            return hop_fail("no response (WinHTTP error " + std::to_string(e) + ")");
        }
        // a refusal of the tunnel is a refusal, never an answer of the site
        if (!tunnel_refusal().empty()) return hop_fail(tunnel_refusal());
        if (tun.connections.load() == conns_before) return hop_fail("the request did not go through the egress tunnel");
        DWORD status = 0, sl = sizeof status;
        W.QueryHeaders(rq.h, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER, WINHTTP_HEADER_NAME_BY_INDEX, &status, &sl, WINHTTP_NO_HEADER_INDEX);
        res.status = (int)status;
        le.status = (int)status;
        res.final_url = url.str();
        if (status == 301 || status == 302 || status == 303 || status == 307 || status == 308) {
            std::string loc = query_header(rq.h, WINHTTP_QUERY_LOCATION);
            le.bytes_in = tun.wire_in;
            le.bytes_out = tun.wire_out;
            res.bytes_in += le.bytes_in;
            res.bytes_out += le.bytes_out;
            Url next;
            if (loc.empty()) { finish("error: redirect without location"); return fail("redirect without a Location header"); }
            if (!resolve_location(url, loc, next, why)) { finish("error: redirect refused"); return fail("redirect refused: " + why); }
            if (!redirect_allowed(url, next, why)) { finish("error: redirect refused"); return fail(why); }
            finish("redirect");
            if (status == 303 || ((status == 301 || status == 302) && method == "POST")) { method = "GET"; body.clear(); }
            url = next;
            res.redirects++;
            continue;
        }
        res.content_type = query_header(rq.h, WINHTTP_QUERY_CONTENT_TYPE);
        res.content_encoding = lower(trim(query_header(rq.h, WINHTTP_QUERY_CONTENT_ENCODING)));
        std::string clen = query_header(rq.h, WINHTTP_QUERY_CONTENT_LENGTH);
        if (!clen.empty()) res.content_length = (int64_t)strtoll(clen.c_str(), nullptr, 10);
        if (!res.content_encoding.empty() && res.content_encoding != "identity") {
            bool known = res.content_encoding == "gzip" || res.content_encoding == "deflate" || res.content_encoding == "x-gzip";
            if (!known || !decompress) return hop_fail("unsupported content encoding: " + res.content_encoding);
        }
        if (!req.configured_endpoint && !res.content_type.empty() && !content_type_is_text(res.content_type))
            return hop_fail("content type not allowed: " + std::string(trim(res.content_type.substr(0, res.content_type.find(';')))));
        if (res.content_length > 0 && (uint64_t)res.content_length > limits_.max_wire_bytes) return hop_fail("response larger than the size cap");
        for (const auto& name : req.want_headers) {
            std::wstring wn = widen(name);
            DWORD len = 0;
            W.QueryHeaders(rq.h, WINHTTP_QUERY_CUSTOM, wn.c_str(), nullptr, &len, WINHTTP_NO_HEADER_INDEX);
            if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || len == 0) continue;
            std::wstring w(len / sizeof(wchar_t) + 1, L'\0');
            if (!W.QueryHeaders(rq.h, WINHTTP_QUERY_CUSTOM, wn.c_str(), w.data(), &len, WINHTTP_NO_HEADER_INDEX)) continue;
            res.headers.push_back({name, narrow(w.c_str(), (int)(len / sizeof(wchar_t)))});
        }
        if (req.on_head) req.on_head(res);
        if (method != "HEAD") {
            std::vector<char> buf(65536);
            while (true) {
                if (remaining(deadline) == 0) return hop_fail("time limit reached");
                DWORD got = 0;
                if (!W.ReadData(rq.h, buf.data(), (DWORD)buf.size(), &got)) {
                    DWORD e = GetLastError();
                    return hop_fail(e == ERROR_WINHTTP_TIMEOUT ? "time limit reached" : "read failed (WinHTTP error " + std::to_string(e) + ")");
                }
                if (got == 0) break;
                decoded_total += got;
                if (decoded_total > limits_.max_decoded_bytes) return hop_fail("decoded body larger than the cap (decompression bomb?)");
                if (tun.wire_in.load() > limits_.max_wire_bytes) return hop_fail("response larger than the size cap");
                res.body.append(buf.data(), got);
                if (req.on_data && !req.on_data(std::string_view(buf.data(), got))) { res.body_truncated = true; break; }
            }
            if (!res.body_truncated && !tunnel_refusal().empty())
                return hop_fail(tunnel_refusal() == "time cap" ? "time limit reached" : "response larger than the size cap");
        }
        if (res.content_type.empty()) {   // no type: accepted as text only without NUL bytes
            if (res.body.find('\0') != std::string::npos) return hop_fail("content type missing and the body is binary");
        }
        le.bytes_in = tun.wire_in;
        le.bytes_out = tun.wire_out;
        res.bytes_in += le.bytes_in;
        res.bytes_out += le.bytes_out;
        finish("ok");
        res.ok = true;
        return res;
    }
}

bool configured_endpoint(const std::string& url0, Policy& out, std::string& why, std::string* fixed_url) {
    out = Policy();
    std::string url = url0;
    // "localhost" is a single-label name (refused by parse_url): read it as 127.0.0.1 for a configured service
    for (const char* pre : {"http://localhost", "https://localhost"}) {
        size_t n = strlen(pre);
        if (url.size() >= n && lower(url.substr(0, n)) == pre && (url.size() == n || strchr(":/?#", url[n])))
            url = std::string(pre).substr(0, n - 9) + "127.0.0.1" + url.substr(n);
    }
    Url u;
    if (!parse_url(url, u, why)) return false;
    if (fixed_url) *fixed_url = url;
    std::vector<IpAddr> addrs;
    if (u.host_is_ip) addrs.push_back(u.ip);
    else if (!system_resolve(u.host, addrs, why) || addrs.empty()) { if (why.empty()) why = "cannot resolve " + u.host; return false; }
    out.allowed_hosts = {u.host};
    out.ask_other_hosts = false;
    out.ports = {u.port};
    for (const auto& a : addrs) if (refused_address(a)) out.configured_addresses.push_back(a);
    return true;
}

}  // namespace nc::net
