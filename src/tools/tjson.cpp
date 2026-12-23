// tjson.cpp - see tjson.h.
#include "tjson.h"

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace nc::tj {

const Value* Value::get(std::string_view k) const {
    if (t != OBJ) return nullptr;
    for (auto& m : o) if (m.first == k) return &m.second;
    return nullptr;
}
Value* Value::get(std::string_view k) {
    if (t != OBJ) return nullptr;
    for (auto& m : o) if (m.first == k) return &m.second;
    return nullptr;
}
Value& Value::set(std::string k, Value v) {
    if (t != OBJ) { *this = object(); }
    for (auto& m : o) if (m.first == k) { m.second = std::move(v); return m.second; }
    o.emplace_back(std::move(k), std::move(v));
    return o.back().second;
}
std::string Value::str_or(std::string_view k, const std::string& dflt) const {
    const Value* v = get(k);
    return v && v->t == STR ? v->s : dflt;
}
double Value::num_or(std::string_view k, double dflt) const {
    const Value* v = get(k);
    return v && v->t == NUM ? v->d : dflt;
}
int64_t Value::int_or(std::string_view k, int64_t dflt) const {
    const Value* v = get(k);
    if (!v || v->t != NUM) return dflt;
    if (v->is_int) return v->i;
    if (std::isfinite(v->d) && v->d == std::floor(v->d) && std::fabs(v->d) < 9.0e15) return (int64_t)v->d;
    return dflt;
}
bool Value::bool_or(std::string_view k, bool dflt) const {
    const Value* v = get(k);
    return v && v->t == BOOL ? v->b : dflt;
}

void quote(std::string& o, std::string_view s) {
    static const char* hx = "0123456789abcdef";
    o += '"';
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += (char)c; }
        else if (c == '\n') o += "\\n";
        else if (c == '\r') o += "\\r";
        else if (c == '\t') o += "\\t";
        else if (c < 0x20 || c == '<' || c == '>' || c == '&' || c == 0x7f) { o += "\\u00"; o += hx[c >> 4]; o += hx[c & 15]; }
        else o += (char)c;
    }
    o += '"';
}
std::string quoted(std::string_view s) { std::string o; quote(o, s); return o; }

void Value::dump(std::string& out) const {
    switch (t) {
    case NUL: out += "null"; break;
    case BOOL: out += b ? "true" : "false"; break;
    case NUM: {
        char buf[40];
        if (is_int) snprintf(buf, sizeof buf, "%lld", (long long)i);
        else if (!std::isfinite(d)) snprintf(buf, sizeof buf, "null");
        else if (d == std::floor(d) && std::fabs(d) < 9.0e15) snprintf(buf, sizeof buf, "%.0f", d);
        else snprintf(buf, sizeof buf, "%.17g", d);
        out += buf;
        break;
    }
    case STR: quote(out, s); break;
    case ARR:
        out += '[';
        for (size_t k = 0; k < a.size(); k++) { if (k) out += ','; a[k].dump(out); }
        out += ']';
        break;
    case OBJ:
        out += '{';
        for (size_t k = 0; k < o.size(); k++) {
            if (k) out += ',';
            quote(out, o[k].first);
            out += ':';
            o[k].second.dump(out);
        }
        out += '}';
        break;
    }
}
std::string Value::dump() const { std::string s; dump(s); return s; }

namespace {
struct Parser {
    const char* b; const char* p; const char* e;
    std::string err;
    bool fail(const char* what) {
        if (err.empty()) { char buf[96]; snprintf(buf, sizeof buf, "%s at byte %zu", what, (size_t)(p - b)); err = buf; }
        return false;
    }
    void ws() { while (p < e && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++; }
    static void put_utf8(std::string& o, uint32_t c) {
        if (c < 0x80) o += (char)c;
        else if (c < 0x800) { o += (char)(0xC0 | (c >> 6)); o += (char)(0x80 | (c & 63)); }
        else if (c < 0x10000) { o += (char)(0xE0 | (c >> 12)); o += (char)(0x80 | ((c >> 6) & 63)); o += (char)(0x80 | (c & 63)); }
        else { o += (char)(0xF0 | (c >> 18)); o += (char)(0x80 | ((c >> 12) & 63)); o += (char)(0x80 | ((c >> 6) & 63)); o += (char)(0x80 | (c & 63)); }
    }
    bool hex4(uint32_t& v) {
        if (e - p < 4) return fail("bad \\u escape");
        v = 0;
        for (int k = 0; k < 4; k++) {
            char c = p[k]; v <<= 4;
            if (c >= '0' && c <= '9') v |= c - '0';
            else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10;
            else return fail("bad \\u escape");
        }
        p += 4;
        return true;
    }
    bool str(std::string& o) {
        p++;   // opening quote
        while (true) {
            if (p >= e) return fail("unterminated string");
            unsigned char c = (unsigned char)*p;
            if (c == '"') { p++; return true; }
            if (c < 0x20) return fail("control character in string");
            if (c != '\\') { o += (char)c; p++; continue; }
            p++;
            if (p >= e) return fail("unterminated string");
            char x = *p++;
            switch (x) {
            case '"': o += '"'; break;
            case '\\': o += '\\'; break;
            case '/': o += '/'; break;
            case 'b': o += '\b'; break;
            case 'f': o += '\f'; break;
            case 'n': o += '\n'; break;
            case 'r': o += '\r'; break;
            case 't': o += '\t'; break;
            case 'u': {
                uint32_t v;
                if (!hex4(v)) return false;
                if (v >= 0xD800 && v < 0xDC00) {
                    if (e - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                        const char* save = p;
                        p += 2;
                        uint32_t w;
                        if (!hex4(w)) return false;
                        if (w >= 0xDC00 && w < 0xE000) v = 0x10000 + ((v - 0xD800) << 10) + (w - 0xDC00);
                        else { v = 0xFFFD; p = save; }
                    } else v = 0xFFFD;
                } else if (v >= 0xDC00 && v < 0xE000) v = 0xFFFD;
                put_utf8(o, v);
                break;
            }
            default: p--; return fail("bad escape");
            }
        }
    }
    bool num(Value& v) {
        const char* s = p;
        if (p < e && *p == '-') p++;
        if (p >= e) return fail("bad number");
        if (*p == '0') p++;
        else if (*p >= '1' && *p <= '9') { while (p < e && *p >= '0' && *p <= '9') p++; }
        else return fail("bad number");
        bool integral = true;
        if (p < e && *p == '.') {
            integral = false; p++;
            if (p >= e || *p < '0' || *p > '9') return fail("bad number");
            while (p < e && *p >= '0' && *p <= '9') p++;
        }
        if (p < e && (*p == 'e' || *p == 'E')) {
            integral = false; p++;
            if (p < e && (*p == '+' || *p == '-')) p++;
            if (p >= e || *p < '0' || *p > '9') return fail("bad number");
            while (p < e && *p >= '0' && *p <= '9') p++;
        }
        std::string t(s, p);
        v.t = Value::NUM;
        v.d = strtod(t.c_str(), nullptr);
        if (integral) {                              // every whole number that fits is kept exactly: a seed may use all 64 bits
            errno = 0;
            const long long x = strtoll(t.c_str(), nullptr, 10);
            if (errno != ERANGE) { v.is_int = true; v.i = x; }
        }
        return true;
    }
    bool lit(const char* w) {
        size_t n = strlen(w);
        if ((size_t)(e - p) < n || memcmp(p, w, n) != 0) return fail("unexpected character");
        p += n;
        return true;
    }
    bool value(Value& v, int depth) {
        if (depth > 64) return fail("nesting too deep");
        ws();
        if (p >= e) return fail("unexpected end");
        char c = *p;
        if (c == '{') {
            v.t = Value::OBJ; p++; ws();
            if (p < e && *p == '}') { p++; return true; }
            while (true) {
                ws();
                if (p >= e || *p != '"') return fail("expected a key");
                std::string k;
                if (!str(k)) return false;
                for (auto& m : v.o) if (m.first == k) return fail("duplicate key");
                ws();
                if (p >= e || *p != ':') return fail("expected ':'");
                p++;
                Value x;
                if (!value(x, depth + 1)) return false;
                v.o.emplace_back(std::move(k), std::move(x));
                ws();
                if (p < e && *p == ',') { p++; continue; }
                if (p < e && *p == '}') { p++; return true; }
                return fail("expected ',' or '}'");
            }
        }
        if (c == '[') {
            v.t = Value::ARR; p++; ws();
            if (p < e && *p == ']') { p++; return true; }
            while (true) {
                Value x;
                if (!value(x, depth + 1)) return false;
                v.a.push_back(std::move(x));
                ws();
                if (p < e && *p == ',') { p++; continue; }
                if (p < e && *p == ']') { p++; return true; }
                return fail("expected ',' or ']'");
            }
        }
        if (c == '"') { v.t = Value::STR; return str(v.s); }
        if (c == 't') { if (!lit("true")) return false; v.t = Value::BOOL; v.b = true; return true; }
        if (c == 'f') { if (!lit("false")) return false; v.t = Value::BOOL; v.b = false; return true; }
        if (c == 'n') { if (!lit("null")) return false; v.t = Value::NUL; return true; }
        if (c == '-' || (c >= '0' && c <= '9')) return num(v);
        return fail("unexpected character");
    }
};
} // namespace

bool parse(std::string_view text, Value& out, std::string& err) {
    Parser ps{text.data(), text.data(), text.data() + text.size(), {}};
    Value v;
    if (!ps.value(v, 0)) { err = ps.err; return false; }
    ps.ws();
    if (ps.p != ps.e) { ps.fail("trailing characters"); err = ps.err; return false; }
    out = std::move(v);
    return true;
}

std::string utf8_sanitize(std::string_view s) {
    std::string o;
    o.reserve(s.size());
    size_t k = 0, n = s.size();
    while (k < n) {
        unsigned char c = (unsigned char)s[k];
        if (c < 0x80) { o += (char)c; k++; continue; }
        int len = c >= 0xF0 && c <= 0xF4 ? 4 : c >= 0xE0 ? (c <= 0xEF ? 3 : 0) : c >= 0xC2 ? 2 : 0;
        bool ok = len > 0 && k + len <= n;
        if (ok) {
            for (int j = 1; j < len; j++) if (((unsigned char)s[k + j] & 0xC0) != 0x80) { ok = false; break; }
        }
        if (ok) {
            unsigned char c1 = (unsigned char)s[k + 1];
            if (len == 3 && c == 0xE0 && c1 < 0xA0) ok = false;          // overlong
            if (len == 3 && c == 0xED && c1 >= 0xA0) ok = false;         // surrogate
            if (len == 4 && c == 0xF0 && c1 < 0x90) ok = false;          // overlong
            if (len == 4 && c == 0xF4 && c1 >= 0x90) ok = false;         // > U+10FFFF
        }
        if (ok) { o.append(s.data() + k, len); k += len; }
        else { o += "\xEF\xBF\xBD"; k++; }
    }
    return o;
}

size_t utf8_length(std::string_view s) {
    size_t n = 0;
    for (unsigned char c : s) if ((c & 0xC0) != 0x80) n++;
    return n;
}
size_t utf8_prefix(std::string_view s, size_t n) {
    size_t cnt = 0;
    for (size_t k = 0; k < s.size(); k++) {
        if (((unsigned char)s[k] & 0xC0) != 0x80) {
            if (cnt == n) return k;
            cnt++;
        }
    }
    return s.size();
}

} // namespace nc::tj
