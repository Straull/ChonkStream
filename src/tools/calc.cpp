// calc.cpp - see calc.h.
#include "calc.h"

#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace nc::tools {

namespace {
struct Calc {
    std::string_view s;
    size_t p = 0;
    int depth = 0;
    std::string err;

    bool fail(const std::string& m) {
        if (err.empty()) err = m + " at position " + std::to_string(p + 1);
        return false;
    }
    void ws() { while (p < s.size() && isspace((unsigned char)s[p])) p++; }
    bool peek(char c) { ws(); return p < s.size() && s[p] == c; }

    bool expr(double& v) {
        if (++depth > 200) return fail("expression nested too deeply");
        if (!term(v)) return false;
        while (true) {
            ws();
            if (p < s.size() && (s[p] == '+' || s[p] == '-')) {
                char op = s[p++];
                double r;
                if (!term(r)) return false;
                v = op == '+' ? v + r : v - r;
            } else break;
        }
        depth--;
        return true;
    }
    bool term(double& v) {
        if (!unary(v)) return false;
        while (true) {
            ws();
            if (p < s.size() && (s[p] == '*' || s[p] == '/' || s[p] == '%')) {
                char op = s[p++];
                double r;
                if (!unary(r)) return false;
                if (op == '*') v *= r;
                else if (op == '/') { if (r == 0) return fail("division by zero"); v /= r; }
                else { if (r == 0) return fail("modulo by zero"); v = std::fmod(v, r); }
            } else break;
        }
        return true;
    }
    bool unary(double& v) {
        ws();
        if (p < s.size() && (s[p] == '+' || s[p] == '-')) {
            char op = s[p++];
            if (++depth > 200) return fail("expression nested too deeply");
            if (!unary(v)) return false;
            depth--;
            if (op == '-') v = -v;
            return true;
        }
        return power(v);
    }
    bool power(double& v) {
        if (!atom(v)) return false;
        ws();
        if (p < s.size() && s[p] == '^') {
            p++;
            double r;
            if (++depth > 200) return fail("expression nested too deeply");
            if (!unary(r)) return false;
            depth--;
            v = std::pow(v, r);
        }
        return true;
    }
    bool atom(double& v) {
        ws();
        if (p >= s.size()) return fail("unexpected end of expression");
        char c = s[p];
        if (c == '(') {
            p++;
            if (!expr(v)) return false;
            if (!peek(')')) return fail("missing ')'");
            p++;
            return true;
        }
        if (isdigit((unsigned char)c) || c == '.') {
            size_t q = p;
            while (q < s.size() && (isdigit((unsigned char)s[q]) || s[q] == '.')) q++;
            if (q < s.size() && (s[q] == 'e' || s[q] == 'E')) {
                size_t r = q + 1;
                if (r < s.size() && (s[r] == '+' || s[r] == '-')) r++;
                if (r < s.size() && isdigit((unsigned char)s[r])) {
                    q = r;
                    while (q < s.size() && isdigit((unsigned char)s[q])) q++;
                }
            }
            std::string t(s.substr(p, q - p));
            if (t.find('.') != t.rfind('.') || t == ".") return fail("bad number");
            char* endp = nullptr;
            v = strtod(t.c_str(), &endp);
            if (!endp || *endp) return fail("bad number");
            p = q;
            return true;
        }
        if (isalpha((unsigned char)c)) {
            size_t q = p;
            while (q < s.size() && (isalnum((unsigned char)s[q]) || s[q] == '_')) q++;
            std::string name(s.substr(p, q - p));
            for (auto& ch : name) ch = (char)tolower((unsigned char)ch);
            p = q;
            if (name == "pi") { v = 3.14159265358979323846; return true; }
            if (name == "e") { v = 2.71828182845904523536; return true; }
            static const struct { const char* n; double (*f)(double); } fns[] = {
                {"sqrt", [](double x) { return std::sqrt(x); }}, {"ln", [](double x) { return std::log(x); }},
                {"log10", [](double x) { return std::log10(x); }}, {"log", [](double x) { return std::log10(x); }},
                {"sin", [](double x) { return std::sin(x); }}, {"cos", [](double x) { return std::cos(x); }},
                {"tan", [](double x) { return std::tan(x); }}, {"abs", [](double x) { return std::fabs(x); }},
                {"exp", [](double x) { return std::exp(x); }}, {"floor", [](double x) { return std::floor(x); }},
                {"ceil", [](double x) { return std::ceil(x); }}, {"round", [](double x) { return std::round(x); }},
                {"asin", [](double x) { return std::asin(x); }}, {"acos", [](double x) { return std::acos(x); }},
                {"atan", [](double x) { return std::atan(x); }},
            };
            for (auto& f : fns) {
                if (name == f.n) {
                    if (!peek('(')) return fail("'(' expected after " + name);
                    p++;
                    double a;
                    if (!expr(a)) return false;
                    if (!peek(')')) return fail("missing ')'");
                    p++;
                    v = f.f(a);
                    return true;
                }
            }
            return fail("unknown name '" + name + "'");
        }
        size_t n = 1;                                            // the whole character, not its first byte
        while (p + n < s.size() && ((unsigned char)s[p + n] & 0xC0) == 0x80) n++;
        return fail("unexpected character '" + std::string(s.substr(p, n)) + "'");
    }
};
} // namespace

bool calc_eval(std::string_view expr, double& value, std::string& err) {
    if (expr.size() > 4096) { err = "expression longer than 4096 characters"; return false; }
    Calc c;
    c.s = expr;
    double v = 0;
    if (!c.expr(v)) { err = c.err; return false; }
    c.ws();
    if (c.p != expr.size()) { c.fail("unexpected text"); err = c.err; return false; }
    if (!std::isfinite(v)) { err = std::isnan(v) ? "the result is not a number" : "the result is infinite"; return false; }
    value = v;
    return true;
}

std::string calc_format(double v) {
    char buf[64];
    if (v == std::floor(v) && std::fabs(v) < 1e15) snprintf(buf, sizeof buf, "%.0f", v == 0 ? 0.0 : v);
    else if (v == std::floor(v)) snprintf(buf, sizeof buf, "%.15g (rounded to 15 digits)", v);      // a large whole number: say so
    else snprintf(buf, sizeof buf, "%.15g", v);
    return buf;
}

} // namespace nc::tools
