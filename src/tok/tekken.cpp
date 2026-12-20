// tekken.cpp — see tekken.h. Spec: docs/spec/07-tokenizer-and-chat-template.md.
#include "tekken.h"

#include <algorithm>
#include <cwchar>

#include "unicode_tables.h"

namespace nc {

// ====================================================================================================== Unicode
namespace uni {

u8 category(u32 cp) {
    if (cp >= 0x110000u) return GC_Cn;
    u32 lo = 0, hi = UNI_GC_N;                    // invariant: UNI_GC_START[lo] <= cp < UNI_GC_START[hi]
    while (hi - lo > 1) {
        u32 mid = (lo + hi) >> 1;
        if (UNI_GC_START[mid] <= cp) lo = mid; else hi = mid;
    }
    return UNI_GC_CAT[lo];
}

bool is_white_space(u32 cp) {
    for (u32 i = 0; i < UNI_WS_N; i++) {
        if (cp < UNI_WS[i][0]) return false;
        if (cp <= UNI_WS[i][1]) return true;
    }
    return false;
}

const char* version() { return UNI_VERSION; }

} // namespace uni

// Character classes of the Tekken pre-split pattern (spec 2.3).
enum : u8 {
    F_L = 1,       // \p{L}
    F_U = 2,       // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]
    F_W = 4,       // [\p{Ll}\p{Lm}\p{Lo}\p{M}]
    F_N = 8,       // \p{N}
    F_WS = 16,     // \s
    F_NL = 32,     // CR or LF
    F_SLASH = 64,  // '/'
    F_SP = 128,    // ' '
};

static u8 flags_from(u32 cp, u8 gc) {
    using namespace uni;
    u8 f = 0;
    switch (gc) {
        case GC_Lu: case GC_Lt: f = F_L | F_U; break;
        case GC_Ll: f = F_L | F_W; break;
        case GC_Lm: case GC_Lo: f = F_L | F_U | F_W; break;
        case GC_Mn: case GC_Mc: case GC_Me: f = F_U | F_W; break;
        case GC_Nd: case GC_Nl: case GC_No: f = F_N; break;
        default: break;
    }
    if (is_white_space(cp)) f |= F_WS;
    if (cp == '\r' || cp == '\n') f |= F_NL;
    if (cp == '/') f |= F_SLASH;
    if (cp == ' ') f |= F_SP;
    return f;
}

struct AsciiTab {
    u8 gc[128], fl[128];
    AsciiTab() {
        for (u32 c = 0; c < 128; c++) { gc[c] = uni::category(c); fl[c] = flags_from(c, gc[c]); }
    }
};
static const AsciiTab& ascii_tab() { static const AsciiTab t; return t; }

// ====================================================================================================== UTF-8
Utf8 utf8_next(const u8* p, size_t n, u32* cp, int* len) {
    u8 b0 = p[0];
    *len = 1;
    if (b0 < 0x80) { *cp = b0; return Utf8::OK; }
    if (b0 < 0xC2 || b0 > 0xF4) return Utf8::INVALID;          // continuation byte, overlong lead, or > U+10FFFF
    int need;
    u8 lo = 0x80, hi = 0xBF;
    u32 c;
    if (b0 < 0xE0) { need = 2; c = b0 & 0x1F; }
    else if (b0 < 0xF0) { need = 3; c = b0 & 0x0F; if (b0 == 0xE0) lo = 0xA0; if (b0 == 0xED) hi = 0x9F; }
    else { need = 4; c = b0 & 0x07; if (b0 == 0xF0) lo = 0x90; if (b0 == 0xF4) hi = 0x8F; }
    for (int i = 1; i < need; i++) {
        if ((size_t)i >= n) { *len = i; return Utf8::INCOMPLETE; }
        u8 b = p[i];
        if (b < lo || b > hi) { *len = i; return Utf8::INVALID; }
        c = (c << 6) | (b & 0x3F);
        lo = 0x80; hi = 0xBF;
    }
    *len = need;
    *cp = c;
    return Utf8::OK;
}

void utf8_append(std::string& out, u32 cp) {
    if (cp < 0x80) out.push_back((char)cp);
    else if (cp < 0x800) { out.push_back((char)(0xC0 | (cp >> 6))); out.push_back((char)(0x80 | (cp & 0x3F))); }
    else if (cp < 0x10000) {
        out.push_back((char)(0xE0 | (cp >> 12))); out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else {
        NC_CHECK(cp < 0x110000u, "code point out of range");
        out.push_back((char)(0xF0 | (cp >> 18))); out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F))); out.push_back((char)(0x80 | (cp & 0x3F)));
    }
}

static const char REPLACEMENT[] = "\xEF\xBF\xBD";   // U+FFFD

// Moves every complete sequence of buf[0..n) to `out`; returns the number of bytes consumed. With final == false
// an incomplete tail is left unconsumed, otherwise it becomes one U+FFFD.
static size_t utf8_drain(const char* buf, size_t n, bool final, std::string& out) {
    const u8* p = (const u8*)buf;
    size_t i = 0;
    while (i < n) {
        if (p[i] < 0x80) {                                      // ASCII run
            size_t j = i + 1;
            while (j < n && p[j] < 0x80) j++;
            out.append(buf + i, j - i);
            i = j;
            continue;
        }
        u32 cp; int len;
        Utf8 st = utf8_next(p + i, n - i, &cp, &len);
        if (st == Utf8::OK) out.append(buf + i, (size_t)len);
        else if (st == Utf8::INVALID) out.append(REPLACEMENT, 3);
        else { if (!final) break; out.append(REPLACEMENT, 3); }
        i += (size_t)len;
    }
    return i;
}

std::string utf8_sanitize(std::string_view bytes) {
    std::string out;
    out.reserve(bytes.size());
    utf8_drain(bytes.data(), bytes.size(), true, out);
    return out;
}

// ====================================================================================================== Regex
struct Regex {
    struct Item { u8 kind; bool neg; u32 lo, hi; };            // kind 0: range lo..hi ; 1: category mask in lo ; 2: \s
    struct Set {
        bool neg = false;
        std::vector<Item> items;
        bool has(u32 cp, u8 gc) const {
            for (const Item& it : items) {
                bool x;
                if (it.kind == 0) x = cp >= it.lo && cp <= it.hi;
                else if (it.kind == 1) x = (it.lo >> gc) & 1u;
                else x = uni::is_white_space(cp);
                if (x != it.neg) return !neg;
            }
            return neg;
        }
    };
    enum Op : u8 { SET, SPLIT, JMP, LOOK, MATCH };
    struct Ins { u8 op; bool neg; int a, b; };                  // SET: a = set ; SPLIT: try a then b ; JMP a ;
                                                                // LOOK: body at pc+1 (ends in MATCH), continue at a
    std::vector<Set> sets;
    std::vector<Ins> code;
};

namespace {

const int REP_INF = -1;
const int REP_LIMIT = 256;

struct RxNode {
    enum T : u8 { SET, SEQ, ALT, REP, LOOK, EMPTY } t = EMPTY;
    int set = -1;
    std::vector<int> kids;
    int mn = 0, mx = 0;
    bool greedy = true, neg = false;
};

struct RxParser {
    std::vector<u32> p;          // pattern code points
    size_t i = 0;
    std::vector<RxNode> nodes;
    Regex* rx = nullptr;
    std::string err;

    bool fail(const std::string& m) {
        if (err.empty()) err = m + strf(" (at pattern character %zu)", i);
        return false;
    }
    bool more() const { return i < p.size(); }
    u32 cur() const { return p[i]; }
    int add(const RxNode& n) { nodes.push_back(n); return (int)nodes.size() - 1; }
    int add_set(const Regex::Set& s) {
        rx->sets.push_back(s);
        RxNode n; n.t = RxNode::SET; n.set = (int)rx->sets.size() - 1;
        return add(n);
    }

    // escape after the backslash (i points at the character following '\'); yields one set item
    bool escape(Regex::Item& it) {
        if (!more()) return fail("dangling backslash");
        u32 c = p[i++];
        it = Regex::Item{0, false, c, c};
        switch (c) {
            case 'r': it.lo = it.hi = '\r'; return true;
            case 'n': it.lo = it.hi = '\n'; return true;
            case 't': it.lo = it.hi = '\t'; return true;
            case 'f': it.lo = it.hi = '\f'; return true;
            case 'v': it.lo = it.hi = '\v'; return true;
            case 's': it.kind = 2; return true;
            case 'S': it.kind = 2; it.neg = true; return true;
            case 'p': case 'P': {
                if (!more() || cur() != '{') return fail("\\p must be followed by {Name}");
                i++;
                std::string name;
                while (more() && cur() != '}') {
                    if (cur() >= 128) return fail("bad property name");
                    name.push_back((char)p[i++]);
                }
                if (!more()) return fail("unterminated \\p{");
                i++;
                u32 mask = 0;
                for (int g = 0; g < uni::GC_COUNT; g++) {
                    const char* gn = uni::GC_NAME[g];
                    if ((name.size() == 1 && gn[0] == name[0]) || name == gn) mask |= 1u << g;
                }
                if (!mask) return fail("unsupported Unicode property \\p{" + name + "}");
                it.kind = 1; it.neg = (c == 'P'); it.lo = mask; it.hi = 0;
                return true;
            }
            default: break;
        }
        if (c < 128 && !((c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'))) return true;   // \. \/ \\ ...
        return fail(strf("unsupported escape \\%c", c < 128 ? (char)c : '?'));
    }

    bool char_class(int* out) {                   // i points after '['
        Regex::Set s;
        if (more() && cur() == '^') { s.neg = true; i++; }
        if (more() && cur() == ']') return fail("']' as the first class member is not supported");
        for (;;) {
            if (!more()) return fail("unterminated character class");
            u32 c = p[i++];
            if (c == ']') break;
            Regex::Item it{0, false, c, c};
            if (c == '\\') { if (!escape(it)) return false; }
            else if (c == '[') return fail("nested character classes are not supported");
            else if (c == '&' && more() && cur() == '&') return fail("class intersection is not supported");
            if (more() && cur() == '-' && i + 1 < p.size() && p[i + 1] != ']') {
                if (it.kind != 0) return fail("bad range in character class");
                i++;
                u32 d = p[i++];
                Regex::Item hi{0, false, d, d};
                if (d == '\\') { if (!escape(hi)) return false; }
                else if (d == '[') return fail("nested character classes are not supported");
                if (hi.kind != 0 || hi.lo < it.lo) return fail("bad range in character class");
                it.hi = hi.lo;
            }
            s.items.push_back(it);
        }
        if (s.items.empty()) return fail("empty character class");
        *out = add_set(s);
        return true;
    }

    bool number(int* v) {
        if (!more() || cur() < '0' || cur() > '9') return fail("number expected in {..}");
        long x = 0;
        while (more() && cur() >= '0' && cur() <= '9') {
            x = x * 10 + (long)(p[i++] - '0');
            if (x > REP_LIMIT) return fail("repeat count too large");
        }
        *v = (int)x;
        return true;
    }

    bool atom(int* out) {
        u32 c = p[i++];
        if (c == '(') {
            bool look = false, neg = false;
            if (more() && cur() == '?') {
                if (i + 1 >= p.size()) return fail("bad group");
                u32 k = p[i + 1];
                if (k == ':') i += 2;
                else if (k == '=') { look = true; i += 2; }
                else if (k == '!') { look = true; neg = true; i += 2; }
                else return fail("unsupported group construct (?" + std::string(1, k < 128 ? (char)k : '?') + ")");
            }
            int body;
            if (!alt(&body)) return false;
            if (!more() || cur() != ')') return fail("missing ')'");
            i++;
            if (look) { RxNode n; n.t = RxNode::LOOK; n.neg = neg; n.kids.push_back(body); *out = add(n); }
            else *out = body;
            return true;
        }
        if (c == '[') return char_class(out);
        Regex::Set s;
        Regex::Item it{0, false, c, c};
        if (c == '\\') { if (!escape(it)) return false; }
        else if (c == '.' || c == '^' || c == '$' || c == '{' || c == '}' || c == ']' || c == '*' || c == '+' || c == '?')
            return fail(strf("unsupported or misplaced metacharacter '%c'", (char)c));
        s.items.push_back(it);
        *out = add_set(s);
        return true;
    }

    bool quantified(int* out) {
        int a;
        if (!atom(&a)) return false;
        if (!more()) { *out = a; return true; }
        u32 c = cur();
        int mn, mx;
        if (c == '?') { mn = 0; mx = 1; i++; }
        else if (c == '*') { mn = 0; mx = REP_INF; i++; }
        else if (c == '+') { mn = 1; mx = REP_INF; i++; }
        else if (c == '{') {
            i++;
            if (!number(&mn)) return false;
            mx = mn;
            if (more() && cur() == ',') {
                i++;
                if (more() && cur() == '}') mx = REP_INF;
                else { if (!number(&mx)) return false; if (mx < mn) return fail("bad repeat range"); }
            }
            if (!more() || cur() != '}') return fail("missing '}'");
            i++;
        } else { *out = a; return true; }
        if (nodes[a].t == RxNode::LOOK) return fail("quantifier on a look-ahead");
        RxNode n; n.t = RxNode::REP; n.mn = mn; n.mx = mx; n.kids.push_back(a);
        if (more() && cur() == '?') { n.greedy = false; i++; }
        if (more() && (cur() == '+' || cur() == '*' || cur() == '?' || cur() == '{'))
            return fail("possessive or stacked quantifiers are not supported");
        *out = add(n);
        return true;
    }

    bool seq(int* out) {
        RxNode n; n.t = RxNode::SEQ;
        while (more() && cur() != '|' && cur() != ')') {
            int q;
            if (!quantified(&q)) return false;
            n.kids.push_back(q);
        }
        if (n.kids.empty()) n.t = RxNode::EMPTY;
        *out = n.kids.size() == 1 ? n.kids[0] : add(n);
        return true;
    }

    bool alt(int* out) {
        RxNode n; n.t = RxNode::ALT;
        for (;;) {
            int s;
            if (!seq(&s)) return false;
            n.kids.push_back(s);
            if (more() && cur() == '|') { i++; continue; }
            break;
        }
        *out = n.kids.size() == 1 ? n.kids[0] : add(n);
        return true;
    }

    bool nullable(int id) const {
        const RxNode& n = nodes[id];
        switch (n.t) {
            case RxNode::SET: return false;
            case RxNode::SEQ: for (int k : n.kids) if (!nullable(k)) return false; return true;
            case RxNode::ALT: for (int k : n.kids) if (nullable(k)) return true; return false;
            case RxNode::REP: return n.mn == 0 || nullable(n.kids[0]);
            default: return true;
        }
    }

    bool emit(int id) {
        // by value: nodes is not modified during emission, but keep the code robust
        const RxNode n = nodes[id];
        auto& code = rx->code;
        switch (n.t) {
            case RxNode::EMPTY: return true;
            case RxNode::SET: code.push_back({Regex::SET, false, n.set, 0}); return true;
            case RxNode::SEQ: for (int k : n.kids) if (!emit(k)) return false; return true;
            case RxNode::ALT: {
                std::vector<int> jumps;
                for (size_t k = 0; k < n.kids.size(); k++) {
                    int split = -1;
                    if (k + 1 < n.kids.size()) { split = (int)code.size(); code.push_back({Regex::SPLIT, false, split + 1, 0}); }
                    if (!emit(n.kids[k])) return false;
                    if (split >= 0) {
                        jumps.push_back((int)code.size());
                        code.push_back({Regex::JMP, false, 0, 0});
                        code[split].b = (int)code.size();
                    }
                }
                for (int j : jumps) code[j].a = (int)code.size();
                return true;
            }
            case RxNode::REP: {
                for (int k = 0; k < n.mn; k++) if (!emit(n.kids[0])) return false;
                if (n.mx == REP_INF) {
                    if (nullable(n.kids[0])) { err = "unbounded repeat of a pattern that can match the empty string"; return false; }
                    int split = (int)code.size();
                    code.push_back({Regex::SPLIT, false, 0, 0});
                    if (!emit(n.kids[0])) return false;
                    code.push_back({Regex::JMP, false, split, 0});
                    int out = (int)code.size();
                    if (n.greedy) { code[split].a = split + 1; code[split].b = out; }
                    else { code[split].a = out; code[split].b = split + 1; }
                } else {
                    std::vector<int> splits;
                    for (int k = n.mn; k < n.mx; k++) {
                        splits.push_back((int)code.size());
                        code.push_back({Regex::SPLIT, false, 0, 0});
                        if (!emit(n.kids[0])) return false;
                    }
                    int out = (int)code.size();
                    for (int s : splits) {
                        if (n.greedy) { code[s].a = s + 1; code[s].b = out; }
                        else { code[s].a = out; code[s].b = s + 1; }
                    }
                }
                return true;
            }
            case RxNode::LOOK: {
                int look = (int)code.size();
                code.push_back({Regex::LOOK, n.neg, 0, 0});
                if (!emit(n.kids[0])) return false;
                code.push_back({Regex::MATCH, false, 0, 0});
                code[look].a = (int)code.size();
                return true;
            }
        }
        return true;
    }
};

struct RxThread { int pc, pos; };

int rx_run(const Regex& rx, const u32* cps, const u8* gcs, int n, int pc, int pos, std::vector<RxThread>& st, u64& steps) {
    size_t base = st.size();
    const Regex::Ins* code = rx.code.data();
    for (;;) {
        if (++steps > 200000000ull) die("regex: step budget exceeded (pathological pattern or input)");
        const Regex::Ins& in = code[pc];
        bool ok = false;
        switch (in.op) {
            case Regex::SET:
                if (pos < n && rx.sets[in.a].has(cps[pos], gcs[pos])) { pc++; pos++; ok = true; }
                break;
            case Regex::SPLIT: st.push_back({in.b, pos}); pc = in.a; ok = true; break;
            case Regex::JMP: pc = in.a; ok = true; break;
            case Regex::LOOK: {
                int e = rx_run(rx, cps, gcs, n, pc + 1, pos, st, steps);
                if ((e >= 0) != in.neg) { pc = in.a; ok = true; }
                break;
            }
            case Regex::MATCH: st.resize(base); return pos;
        }
        if (ok) continue;
        if (st.size() == base) return -1;
        pc = st.back().pc; pos = st.back().pos;
        st.pop_back();
    }
}

} // namespace

std::shared_ptr<const Regex> regex_compile(const std::string& pattern, std::string* error) {
    auto rx = std::make_shared<Regex>();
    RxParser ps;
    ps.rx = rx.get();
    const u8* b = (const u8*)pattern.data();
    for (size_t i = 0; i < pattern.size();) {
        u32 cp; int len;
        if (utf8_next(b + i, pattern.size() - i, &cp, &len) != Utf8::OK) { if (error) *error = "pattern is not valid UTF-8"; return nullptr; }
        ps.p.push_back(cp);
        i += (size_t)len;
    }
    int root = -1;
    bool ok = ps.alt(&root);
    if (ok && ps.more()) ok = ps.fail("unbalanced ')'");
    if (ok) ok = ps.emit(root);
    if (!ok) { if (error) *error = ps.err.empty() ? "regex compile error" : ps.err; return nullptr; }
    rx->code.push_back({Regex::MATCH, false, 0, 0});
    return rx;
}

int regex_match_at(const Regex& rx, const std::vector<u32>& cps, const std::vector<u8>& gcs, int pos) {
    static thread_local std::vector<RxThread> st;
    st.clear();
    u64 steps = 0;
    return rx_run(rx, cps.data(), gcs.data(), (int)cps.size(), 0, pos, st, steps);
}

// ====================================================================================================== pre-split
const char* presplit_name(Presplit m) {
    return m == Presplit::DIGIT_SINGLE ? "tekken" : m == Presplit::DIGIT_GROUP3 ? "tekken-num3" : "generic-regex";
}

#define NC_TK_HEAD "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+" \
                   "|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|"
#define NC_TK_TAIL "| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
// The substring llama.cpp's converter tests for ("tekken-num3"); the alternative after it is its paraphrase.
#define NC_TK_NUM3 "\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))"

const std::string& presplit_pattern(Presplit m) {
    static const std::string single = NC_TK_HEAD "\\p{N}" NC_TK_TAIL;
    static const std::string group3 = NC_TK_HEAD NC_TK_NUM3 "|\\p{N}{1,2}" NC_TK_TAIL;
    static const std::string none;
    return m == Presplit::DIGIT_SINGLE ? single : m == Presplit::DIGIT_GROUP3 ? group3 : none;
}

namespace {

struct Decoded {
    std::vector<u8> fl;      // class flags per character
    std::vector<u32> off;    // byte offset per character, plus the total length at [n]
    std::vector<u32> cp;     // only when want_cp
    std::vector<u8> gc;      // only when want_cp
};

void decode_text(std::string_view text, bool want_cp, Decoded& d) {
    NC_CHECK(text.size() < 0x7FFFFFFFull, "text too long for the tokenizer (2 GiB limit)");
    const AsciiTab& at = ascii_tab();
    const u8* p = (const u8*)text.data();
    size_t n = text.size();
    d.fl.reserve(n); d.off.reserve(n + 1);
    if (want_cp) { d.cp.reserve(n); d.gc.reserve(n); }
    for (size_t i = 0; i < n;) {
        u8 b = p[i];
        u32 cp; u8 gc, fl; int len = 1;
        if (b < 0x80) { cp = b; gc = at.gc[b]; fl = at.fl[b]; }
        else if (utf8_next(p + i, n - i, &cp, &len) == Utf8::OK) { gc = uni::category(cp); fl = flags_from(cp, gc); }
        else { cp = 0x110000u + b; gc = uni::GC_Cn; fl = 0; len = 1; }     // invalid byte: one opaque character
        d.fl.push_back(fl);
        d.off.push_back((u32)i);
        if (want_cp) { d.cp.push_back(cp); d.gc.push_back(gc); }
        i += (size_t)len;
    }
    d.off.push_back((u32)n);
}

inline bool in_P(u8 f) { return !(f & (F_NL | F_L | F_N)); }    // [^\r\n\p{L}\p{N}]
inline bool in_X(u8 f) { return !(f & (F_WS | F_L | F_N)); }    // [^\s\p{L}\p{N}]

// One match of the pattern anchored at p < n (alternatives A1..A7 of spec 2.3, except that the digit alternative
// A3 is handled by the caller). Returns the end index (> p).
int match_fast(const u8* f, int n, int p) {
    const u8 c = f[p];
    const int pre0 = in_P(c) ? 1 : 0;
    // A1: P? U* W+   (U* is greedy and gives characters back until W+ can start)
    for (int pre = pre0; pre >= 0; pre--) {
        int s = p + pre;
        int u = s;
        while (u < n && (f[u] & F_U)) u++;
        for (int k = u; k >= s; k--) {
            if (k < n && (f[k] & F_W)) {
                int e = k + 1;
                while (e < n && (f[e] & F_W)) e++;
                return e;
            }
        }
    }
    // A2: P? U+ W*
    for (int pre = pre0; pre >= 0; pre--) {
        int s = p + pre;
        int u = s;
        while (u < n && (f[u] & F_U)) u++;
        if (u > s) {
            while (u < n && (f[u] & F_W)) u++;
            return u;
        }
    }
    // A4: ' '? X+ [\r\n/]*
    {
        int s = p;
        if ((c & F_SP) && p + 1 < n && in_X(f[p + 1])) s = p + 1;
        if (in_X(f[s])) {
            int e = s + 1;
            while (e < n && in_X(f[e])) e++;
            while (e < n && (f[e] & (F_NL | F_SLASH))) e++;
            return e;
        }
    }
    if (c & F_WS) {
        int r = p, last_nl = -1;
        while (r < n && (f[r] & F_WS)) { if (f[r] & F_NL) last_nl = r; r++; }
        if (last_nl >= 0) return last_nl + 1;       // A5: \s*[\r\n]+
        if (r == n) return r;                       // A6: \s+(?!\S) at the end of the text
        if (r - p >= 2) return r - 1;               // A6: leaves one whitespace character
        return r;                                   // A7: \s+
    }
    die("pre-split: no alternative matches at character %d (class flags 0x%02x) — internal error", p, c);
}

} // namespace

void presplit(std::string_view text, Presplit mode, const Regex* rx, std::vector<u32>& ends) {
    if (text.empty()) return;
    Decoded d;
    decode_text(text, mode == Presplit::GENERIC, d);
    const int n = (int)d.fl.size();
    const u8* f = d.fl.data();
    const u32* off = d.off.data();
    if (mode == Presplit::GENERIC) {
        NC_CHECK(rx != nullptr, "generic pre-split needs a compiled pattern");
        for (int p = 0; p < n;) {
            int e = regex_match_at(*rx, d.cp, d.gc, p);
            if (e <= p) die("pre-split pattern does not match (or matches empty) at byte offset %u: the reference would drop text here", off[p]);
            ends.push_back(off[e]);
            p = e;
        }
        return;
    }
    const bool group3 = mode == Presplit::DIGIT_GROUP3;
    for (int p = 0; p < n;) {
        if (f[p] & F_N) {
            // A3. A number character can only be matched by A3 (it is in none of P, U, W, X, \s), so a run of them is
            // cut by A3 alone: single characters, or right-aligned groups of three (first group ((r-1) mod 3)+1).
            int r = p;
            while (r < n && (f[r] & F_N)) r++;
            if (group3) {
                int k = (r - p - 1) % 3 + 1;
                for (int q = p + k; q <= r; q += 3) ends.push_back(off[q]);
            } else {
                for (int q = p + 1; q <= r; q++) ends.push_back(off[q]);
            }
            p = r;
            continue;
        }
        int e = match_fast(f, n, p);
        ends.push_back(off[e]);
        p = e;
    }
}

// ====================================================================================================== JSON (private, pull-style)
namespace {

struct JCur {
    const char* p;
    const char* end;
    const char* begin;
    const char* origin;

    [[noreturn]] void fail(const char* msg) const { die("%s: JSON error at byte %zu: %s", origin, (size_t)(p - begin), msg); }
    void ws() { while (p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) p++; }
    char peek() { ws(); if (p >= end) fail("unexpected end of file"); return *p; }
    bool consume(char c) { if (peek() == c) { p++; return true; } return false; }
    void expect(char c) { if (!consume(c)) { char m[64]; snprintf(m, sizeof m, "expected '%c'", c); fail(m); } }
    bool literal(const char* lit) {
        ws();
        size_t n = strlen(lit);
        if ((size_t)(end - p) >= n && memcmp(p, lit, n) == 0) { p += n; return true; }
        return false;
    }
    static int hex(char c) { return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1; }
    u32 hex4() {
        if (end - p < 4) fail("truncated \\u escape");
        u32 v = 0;
        for (int k = 0; k < 4; k++) { int h = hex(p[k]); if (h < 0) fail("bad \\u escape"); v = v * 16 + (u32)h; }
        p += 4;
        return v;
    }
    void string(std::string& out) {
        out.clear();
        expect('"');
        for (;;) {
            const char* s = p;
            while (p < end && *p != '"' && *p != '\\') p++;
            out.append(s, (size_t)(p - s));
            if (p >= end) fail("unterminated string");
            if (*p++ == '"') return;
            if (p >= end) fail("unterminated string");
            char c = *p++;
            switch (c) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    u32 v = hex4();
                    if (v >= 0xD800 && v < 0xDC00) {
                        if (end - p < 2 || p[0] != '\\' || p[1] != 'u') fail("lone surrogate in string");
                        p += 2;
                        u32 w = hex4();
                        if (w < 0xDC00 || w > 0xDFFF) fail("lone surrogate in string");
                        v = 0x10000 + ((v - 0xD800) << 10) + (w - 0xDC00);
                    } else if (v >= 0xDC00 && v <= 0xDFFF) fail("lone surrogate in string");
                    utf8_append(out, v);
                    break;
                }
                default: fail("bad escape in string");
            }
        }
    }
    void skip_string() {
        expect('"');
        for (;;) {
            while (p < end && *p != '"' && *p != '\\') p++;
            if (p >= end) fail("unterminated string");
            if (*p++ == '"') return;
            if (p >= end) fail("unterminated string");
            p++;
        }
    }
    i64 integer() {
        ws();
        const char* s = p;
        bool neg = false;
        if (p < end && *p == '-') { neg = true; p++; }
        if (p >= end || *p < '0' || *p > '9') { p = s; fail("integer expected"); }
        i64 v = 0;
        while (p < end && *p >= '0' && *p <= '9') {
            if (v > (INT64_MAX - 9) / 10) fail("integer too large");
            v = v * 10 + (*p++ - '0');
        }
        if (p < end && (*p == '.' || *p == 'e' || *p == 'E')) { p = s; fail("integer expected, found a fraction"); }
        return neg ? -v : v;
    }
    void skip() {                                   // any value
        char c = peek();
        if (c == '"') { skip_string(); return; }
        if (c == '{') {
            p++;
            if (consume('}')) return;
            do { skip_string(); expect(':'); skip(); } while (consume(','));
            expect('}');
            return;
        }
        if (c == '[') {
            p++;
            if (consume(']')) return;
            do { skip(); } while (consume(','));
            expect(']');
            return;
        }
        if (literal("true") || literal("false") || literal("null")) return;
        if (c == '-' || (c >= '0' && c <= '9')) {
            p++;
            while (p < end && ((*p >= '0' && *p <= '9') || *p == '.' || *p == 'e' || *p == 'E' || *p == '+' || *p == '-')) p++;
            return;
        }
        fail("unexpected character");
    }
};

struct B64 {
    signed char v[256];
    B64() {
        memset(v, -1, sizeof v);
        const char* a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int i = 0; i < 64; i++) v[(u8)a[i]] = (signed char)i;
    }
};

// standard alphabet, '=' padding required as produced by Python's base64.b64encode; appends to out
bool b64_decode(const std::string& s, std::string& out) {
    static const B64 t;
    size_t n = s.size();
    if (n % 4 != 0) return false;
    for (size_t i = 0; i < n; i += 4) {
        int pad = 0;
        u32 acc = 0;
        for (int k = 0; k < 4; k++) {
            u8 c = (u8)s[i + k];
            int v;
            if (c == '=') {
                if (i + 4 != n || k < 2) return false;
                pad++; v = 0;
            } else {
                if (pad) return false;
                v = t.v[c];
                if (v < 0) return false;
            }
            acc = (acc << 6) | (u32)v;
        }
        out.push_back((char)(acc >> 16));
        if (pad < 2) out.push_back((char)(acc >> 8));
        if (pad < 1) out.push_back((char)acc);
    }
    return true;
}

inline u64 hash_bytes(const u8* p, size_t n) {
    u64 h = 0x9E3779B97F4A7C15ull ^ ((u64)n * 0xD6E8FEB86659FD93ull);
    while (n >= 8) {
        u64 v; memcpy(&v, p, 8);
        h = (h ^ v) * 0x9FB21C651E98DF25ull; h ^= h >> 32;
        p += 8; n -= 8;
    }
    if (n) {
        u64 v = 0; memcpy(&v, p, n);
        h = (h ^ v) * 0x9FB21C651E98DF25ull; h ^= h >> 32;
    }
    h *= 0xD6E8FEB86659FD93ull;
    return h ^ (h >> 29);
}

const u32 NONE = 0xFFFFFFFFu;

} // namespace

// ====================================================================================================== load
// fopen for a path that may be UTF-8 (converted to UTF-16) or in the ANSI code page (used as is when it is not UTF-8)
static FILE* open_read(const std::string& path) {
    std::wstring w;
    const u8* p = (const u8*)path.data();
    for (size_t i = 0; i < path.size();) {
        u32 cp; int len;
        if (utf8_next(p + i, path.size() - i, &cp, &len) != Utf8::OK) return fopen(path.c_str(), "rb");
        if (cp >= 0x10000) { cp -= 0x10000; w.push_back((wchar_t)(0xD800 + (cp >> 10))); w.push_back((wchar_t)(0xDC00 + (cp & 0x3FF))); }
        else w.push_back((wchar_t)cp);
        i += (size_t)len;
    }
    return _wfopen(w.c_str(), L"rb");
}

Tekken Tekken::load(const std::string& path, const TekkenOptions& opt) {
    FILE* f = open_read(path);
    if (!f) die("cannot open tokenizer file %s", path.c_str());
    std::string data;
    char buf[1 << 16];
    size_t k;
    while ((k = fread(buf, 1, sizeof buf, f)) > 0) {
        data.append(buf, k);
        if (data.size() > (1ull << 30)) die("%s: larger than 1 GiB, not a tekken.json", path.c_str());
    }
    if (ferror(f)) die("read error on %s", path.c_str());
    fclose(f);
    return parse(data.data(), data.size(), opt, path.c_str());
}

Tekken Tekken::parse(const char* json, size_t n, const TekkenOptions& opt, const char* origin) {
    Tekken t;
    JCur c{json, json + n, json, origin};
    if (n >= 3 && memcmp(json, "\xEF\xBB\xBF", 3) == 0) c.p += 3;            // UTF-8 BOM

    struct Sp { i64 rank = -1; std::string str; bool has_str = false, ctrl = true; };
    std::vector<Sp> sps;
    bool have_config = false, have_vocab = false, have_special = false, have_pattern = false;
    i64 cfg_vocab = -1, cfg_nspecial = -1, first_bad_rank = -1;
    std::vector<u32> offs;
    std::string blob, key, s;
    offs.push_back(0);

    c.expect('{');
    if (c.peek() != '}') do {
        c.string(key);
        c.expect(':');
        if (key == "config") {
            if (have_config) c.fail("duplicate key \"config\"");
            have_config = true;
            c.expect('{');
            if (c.peek() != '}') do {
                c.string(key);
                c.expect(':');
                if (key == "pattern") { c.string(t.pattern); have_pattern = true; }
                else if (key == "default_vocab_size") cfg_vocab = c.integer();
                else if (key == "default_num_special_tokens") cfg_nspecial = c.integer();
                else if (key == "version" && c.peek() == '"') c.string(t.version);
                else c.skip();
            } while (c.consume(','));
            c.expect('}');
        } else if (key == "vocab") {
            if (have_vocab) c.fail("duplicate key \"vocab\"");
            have_vocab = true;
            c.expect('[');
            if (c.peek() != ']') do {
                i64 rank = -1;
                bool have_bytes = false;
                c.expect('{');
                if (c.peek() != '}') do {
                    c.string(key);
                    c.expect(':');
                    if (key == "rank") rank = c.integer();
                    else if (key == "token_bytes") {
                        c.string(s);
                        if (!b64_decode(s, blob)) c.fail("vocab entry: token_bytes is not valid base64");
                        have_bytes = true;
                    } else c.skip();
                } while (c.consume(','));
                c.expect('}');
                if (!have_bytes) c.fail("vocab entry without token_bytes");
                if (blob.size() >= 0xFFFFFFF0ull) c.fail("vocabulary too large");
                if (rank != (i64)offs.size() - 1 && first_bad_rank < 0) first_bad_rank = (i64)offs.size() - 1;
                offs.push_back((u32)blob.size());
            } while (c.consume(','));
            c.expect(']');
        } else if (key == "special_tokens") {
            if (have_special) c.fail("duplicate key \"special_tokens\"");
            if (c.peek() != '[') c.fail("special_tokens must be an array (a v15 tekken.json defines its special tokens)");
            have_special = true;
            c.expect('[');
            if (c.peek() != ']') do {
                Sp sp;
                c.expect('{');
                if (c.peek() != '}') do {
                    c.string(key);
                    c.expect(':');
                    if (key == "rank") sp.rank = c.integer();
                    else if (key == "token_str") { c.string(sp.str); sp.has_str = true; }
                    else if (key == "is_control") {
                        if (c.literal("true")) sp.ctrl = true;
                        else if (c.literal("false")) sp.ctrl = false;
                        else c.fail("is_control must be true or false");
                    } else c.skip();
                } while (c.consume(','));
                c.expect('}');
                if (sp.rank < 0 || !sp.has_str) c.fail("special token entry needs rank and token_str");
                sps.push_back(std::move(sp));
            } while (c.consume(','));
            c.expect(']');
        } else c.skip();
    } while (c.consume(','));
    c.expect('}');
    c.ws();
    if (c.p != c.end) c.fail("trailing data after the top-level object");

    // ---- configuration (spec 1.2, 9.3)
    if (!have_config) die("%s: no \"config\" object", origin);
    if (!have_vocab) die("%s: no \"vocab\" array", origin);
    if (!have_special) die("%s: no \"special_tokens\" array", origin);
    if (!have_pattern) die("%s: config.pattern is missing", origin);
    if (cfg_vocab < 0) die("%s: config.default_vocab_size is missing", origin);
    if (cfg_nspecial < 0) die("%s: config.default_num_special_tokens is missing", origin);
    if (cfg_nspecial < 1 || cfg_nspecial > (1 << 24)) die("%s: implausible default_num_special_tokens %lld", origin, (long long)cfg_nspecial);
    if (cfg_vocab > (1 << 28)) die("%s: implausible default_vocab_size %lld", origin, (long long)cfg_vocab);
    t.n_special = (int)cfg_nspecial;
    t.vocab_size = (int)cfg_vocab;
    t.n_vocab_file = (int)offs.size() - 1;
    const int nb = t.vocab_size - t.n_special;
    if (nb < 256) die("%s: vocab_size %d - num_special_tokens %d = %d BPE tokens, need at least the 256 bytes", origin, t.vocab_size, t.n_special, nb);
    if (t.n_vocab_file < nb) die("%s: the vocab array has %d entries, vocab_size - num_special_tokens needs %d", origin, t.n_vocab_file, nb);
    if (first_bad_rank >= 0 && first_bad_rank < nb) die("%s: vocab[%lld].rank differs from its index", origin, (long long)first_bad_rank);

    // ---- BPE vocabulary: the first nb entries, id = n_special + rank (spec 1.2, 9.2)
    offs.resize((size_t)nb + 1);
    blob.resize(offs[nb]);
    blob.shrink_to_fit();
    t.blob_ = std::move(blob);
    t.tok_off_ = std::move(offs);
    for (int r = 0; r < nb; r++) {
        u32 len = t.tok_off_[r + 1] - t.tok_off_[r];
        if (len == 0) die("%s: vocab[%d] has empty token_bytes", origin, r);
        if (r < 256 && (len != 1 || (u8)t.blob_[t.tok_off_[r]] != (u8)r)) die("%s: vocab[%d] is not the single byte 0x%02x", origin, r, r);
        if ((int)len > t.max_token_len) t.max_token_len = (int)len;
    }
    u32 cap = 1024;
    while (cap < (u32)nb * 2u) cap <<= 1;
    t.table_.assign(cap, 0);
    t.table_mask_ = cap - 1;
    const u8* bb = (const u8*)t.blob_.data();
    for (int r = 0; r < nb; r++) {
        const u8* p = bb + t.tok_off_[r];
        size_t len = t.tok_off_[r + 1] - t.tok_off_[r];
        u32 i = (u32)hash_bytes(p, len) & t.table_mask_;
        while (t.table_[i]) {
            u32 q = t.table_[i] - 1;
            if (t.tok_off_[q + 1] - t.tok_off_[q] == len && memcmp(bb + t.tok_off_[q], p, len) == 0)
                die("%s: vocab[%d] and vocab[%u] have the same bytes", origin, r, q);
            i = (i + 1) & t.table_mask_;
        }
        t.table_[i] = (u32)r + 1;
    }

    // ---- special tokens: id == rank; undefined slots are fillers (spec 1.2)
    t.special_names_.assign((size_t)t.n_special, std::string());
    t.special_ctrl_.assign((size_t)t.n_special, 1);
    std::vector<u8> defined((size_t)t.n_special, 0);
    bool order_ok = true;
    for (size_t i = 0; i < sps.size(); i++) {
        const Sp& sp = sps[i];
        if (sp.rank >= t.n_special) die("%s: special token \"%s\" has rank %lld >= num_special_tokens %d", origin, sp.str.c_str(), (long long)sp.rank, t.n_special);
        if (defined[(size_t)sp.rank]) die("%s: two special tokens have rank %lld", origin, (long long)sp.rank);
        if (sp.str.empty()) die("%s: special token of rank %lld has an empty token_str", origin, (long long)sp.rank);
        if (sp.rank != (i64)i) order_ok = false;
        defined[(size_t)sp.rank] = 1;
        t.special_names_[(size_t)sp.rank] = sp.str;
        t.special_ctrl_[(size_t)sp.rank] = sp.ctrl ? 1 : 0;
    }
    t.n_special_defined = (int)sps.size();
    for (int i = 0; i < t.n_special; i++)
        if (!defined[(size_t)i]) t.special_names_[(size_t)i] = strf("<SPECIAL_%d>", i);
    t.special_sorted_.resize((size_t)t.n_special);
    for (int i = 0; i < t.n_special; i++) t.special_sorted_[(size_t)i] = (u32)i;
    std::sort(t.special_sorted_.begin(), t.special_sorted_.end(),
              [&](u32 a, u32 b) { return t.special_names_[a] < t.special_names_[b]; });
    for (int i = 1; i < t.n_special; i++) {
        u32 a = t.special_sorted_[(size_t)i - 1], b = t.special_sorted_[(size_t)i];
        if (t.special_names_[a] == t.special_names_[b]) die("%s: special tokens %u and %u are both named \"%s\"", origin, a, b, t.special_names_[a].c_str());
    }
    if (!order_ok) t.warnings.push_back("special_tokens[] is not listed in rank order; ids are taken from the rank field (spec 1.2). "
                                        "mistral-common indexes the list by position when decoding, so the two views differ for this file.");
    t.bos = t.find_special("<s>");
    t.eos = t.find_special("</s>");
    t.unk = t.find_special("<unk>");
    t.pad = t.find_special("<pad>");
    if (t.bos < 0 || t.eos < 0) die("%s: special tokens \"<s>\" and \"</s>\" are required", origin);

    // ---- pre-split pattern (spec 2.3, 9.1)
    if (t.pattern == presplit_pattern(Presplit::DIGIT_SINGLE)) t.presplit_mode = Presplit::DIGIT_SINGLE;
    else if (t.pattern == presplit_pattern(Presplit::DIGIT_GROUP3)) t.presplit_mode = Presplit::DIGIT_GROUP3;
    else {
        bool num3 = t.pattern.find(NC_TK_NUM3) != std::string::npos;
        if (!opt.generic_regex)
            die("%s: config.pattern is not byte-identical to an implemented pre-split pattern (it %s the tekken-num3 digit "
                "group). Refusing to tokenize with a guessed pattern. Pattern in the file:\n  %s\nKnown patterns:\n  %s\n  %s\n"
                "To interpret the file's pattern with the generic regex engine instead, load with TekkenOptions::generic_regex "
                "(t_tok: --generic).",
                origin, num3 ? "contains" : "does not contain", t.pattern.c_str(),
                presplit_pattern(Presplit::DIGIT_SINGLE).c_str(), presplit_pattern(Presplit::DIGIT_GROUP3).c_str());
        std::string err;
        t.regex_ = regex_compile(t.pattern, &err);
        if (!t.regex_) die("%s: config.pattern cannot be compiled by the generic regex engine: %s\n  %s", origin, err.c_str(), t.pattern.c_str());
        t.presplit_mode = Presplit::GENERIC;
        t.warnings.push_back("config.pattern is not one of the two known Tekken patterns; it is interpreted by the generic regex engine (slower, unverified)");
    }
    if (t.version.empty()) t.warnings.push_back("config.version is missing (the chat template of spec 07 is the v15 one)");
    else if (t.version != "v15") t.warnings.push_back("config.version is \"" + t.version + "\", the chat template of spec 07 is the v15 one");
    if (!opt.quiet)
        for (const std::string& w : t.warnings) fprintf(stderr, "tekken: warning: %s\n", w.c_str());
    return t;
}

// ====================================================================================================== lookups
int Tekken::find_special(const std::string& token_str) const {
    auto it = std::lower_bound(special_sorted_.begin(), special_sorted_.end(), token_str,
                               [&](u32 id, const std::string& s) { return special_names_[id] < s; });
    if (it != special_sorted_.end() && special_names_[*it] == token_str) return (int)*it;
    return -1;
}

int Tekken::special(const std::string& token_str) const {
    int id = find_special(token_str);
    if (id < 0) die("tokenizer has no special token \"%s\"", token_str.c_str());
    return id;
}

const std::string& Tekken::special_name(int id) const {
    if (id < 0 || id >= n_special) die("special_name: id %d is not a special token (n_special %d)", id, n_special);
    return special_names_[(size_t)id];
}

bool Tekken::is_control(int id) const {
    if (id < 0 || id >= n_special) die("is_control: id %d is not a special token (n_special %d)", id, n_special);
    return special_ctrl_[(size_t)id] != 0;
}

u32 Tekken::lookup(const u8* p, size_t n) const {
    if (n == 1) return p[0];                                    // ranks 0..255 are the bytes (checked at load)
    if (n > (size_t)max_token_len || n == 0) return NONE;
    const u8* bb = (const u8*)blob_.data();
    u32 i = (u32)hash_bytes(p, n) & table_mask_;
    for (;;) {
        u32 v = table_[i];
        if (!v) return NONE;
        u32 r = v - 1;
        if (tok_off_[r + 1] - tok_off_[r] == n && memcmp(bb + tok_off_[r], p, n) == 0) return r;
        i = (i + 1) & table_mask_;
    }
}

int Tekken::rank_of(std::string_view bytes) const {
    u32 r = lookup((const u8*)bytes.data(), bytes.size());
    return r == NONE ? -1 : (int)r;
}

int Tekken::count_unsplittable() const {
    int bad = 0;
    const u8* bb = (const u8*)blob_.data();
    for (int r = 256; r < n_bpe(); r++) {
        const u8* p = bb + tok_off_[r];
        size_t len = tok_off_[r + 1] - tok_off_[r];
        bool ok = false;
        for (size_t k = 1; k < len && !ok; k++) ok = lookup(p, k) != NONE && lookup(p + k, len - k) != NONE;
        if (!ok) bad++;
    }
    return bad;
}

void Tekken::check_model_vocab(int model_vocab) const {
    if (vocab_size != model_vocab)
        die("tokenizer vocab_size %d differs from the model's vocab_size %d (spec 07 section 9.3)", vocab_size, model_vocab);
}

// ====================================================================================================== BPE
// Byte-level BPE of one piece (spec 2.4): whole-piece shortcut, otherwise repeatedly merge the adjacent pair whose
// CONCATENATION has the lowest rank (leftmost on ties) until no adjacent pair is a token.
void Tekken::encode_piece(std::string_view piece, std::vector<int>& out) const {
    const u8* p = (const u8*)piece.data();
    const int n = (int)piece.size();
    if (n == 0) return;
    if (n == 1) { out.push_back(n_special + p[0]); return; }
    u32 whole = lookup(p, (size_t)n);
    if (whole != NONE) { out.push_back(n_special + (int)whole); return; }

    enum { SMALL = 48 };
    if (n <= SMALL) {
        // parts i = bytes [st[i], st[i+1]) ; pr[i] = rank of parts i and i+1 joined ; id[i] = rank of part i
        int st[SMALL + 1];
        u32 pr[SMALL], id[SMALL];
        int cnt = n;
        for (int i = 0; i < n; i++) { st[i] = i; id[i] = p[i]; }
        st[n] = n;
        for (int i = 0; i + 1 < n; i++) pr[i] = lookup(p + i, 2);
        pr[n - 1] = NONE;
        for (;;) {
            u32 best = NONE;
            int bi = -1;
            for (int i = 0; i + 1 < cnt; i++)
                if (pr[i] < best) { best = pr[i]; bi = i; }
            if (bi < 0) break;
            id[bi] = best;
            int tail = cnt - bi - 2;                                   // parts after bi+1
            memmove(st + bi + 1, st + bi + 2, sizeof(int) * (size_t)(tail + 1));
            memmove(pr + bi + 1, pr + bi + 2, sizeof(u32) * (size_t)tail);
            memmove(id + bi + 1, id + bi + 2, sizeof(u32) * (size_t)tail);
            cnt--;
            pr[cnt - 1] = NONE;
            pr[bi] = bi + 1 < cnt ? lookup(p + st[bi], (size_t)(st[bi + 2] - st[bi])) : NONE;
            if (bi > 0) pr[bi - 1] = lookup(p + st[bi - 1], (size_t)(st[bi + 1] - st[bi - 1]));
        }
        for (int i = 0; i < cnt; i++) out.push_back(n_special + (int)id[i]);
        return;
    }

    // Long piece: the same procedure in O(n log n). Parts are addressed by their start offset; a min-heap holds
    // (rank, start) of candidate pairs, so the minimum is the lowest rank and, among equal ranks, the leftmost.
    // An entry is current iff the part still starts there and its pair rank is unchanged (a pair's bytes only ever
    // grow, and distinct byte strings have distinct ranks, so a stale entry can never look current).
    std::vector<u32> len((size_t)n, 1), id((size_t)n), pr((size_t)n, NONE);
    std::vector<int> prv((size_t)n);
    std::vector<u64> heap;
    heap.reserve((size_t)n);
    for (int i = 0; i < n; i++) { id[i] = p[i]; prv[i] = i - 1; }
    for (int i = 0; i + 1 < n; i++) {
        pr[i] = lookup(p + i, 2);
        if (pr[i] != NONE) heap.push_back(((u64)pr[i] << 32) | (u32)i);
    }
    auto cmp = [](u64 a, u64 b) { return a > b; };
    std::make_heap(heap.begin(), heap.end(), cmp);
    while (!heap.empty()) {
        std::pop_heap(heap.begin(), heap.end(), cmp);
        u64 e = heap.back();
        heap.pop_back();
        u32 r = (u32)(e >> 32);
        int i = (int)(u32)e;
        if (len[i] == 0 || pr[i] != r) continue;                       // stale
        int j = i + (int)len[i];                                       // right part
        len[i] += len[j];
        len[j] = 0;
        id[i] = r;
        int k = i + (int)len[i];                                       // part after the merged one
        if (k < n) {
            prv[k] = i;
            pr[i] = lookup(p + i, (size_t)(len[i] + len[k]));
            if (pr[i] != NONE) { heap.push_back(((u64)pr[i] << 32) | (u32)i); std::push_heap(heap.begin(), heap.end(), cmp); }
        } else pr[i] = NONE;
        int h = prv[i];
        if (h >= 0) {
            pr[h] = lookup(p + h, (size_t)(len[h] + len[i]));
            if (pr[h] != NONE) { heap.push_back(((u64)pr[h] << 32) | (u32)h); std::push_heap(heap.begin(), heap.end(), cmp); }
        }
    }
    for (int i = 0; i < n; i += (int)len[i]) out.push_back(n_special + (int)id[i]);
}

void Tekken::presplit_ends(std::string_view text, std::vector<u32>& ends) const {
    presplit(text, presplit_mode, regex_.get(), ends);
}

void Tekken::encode(std::string_view text, std::vector<int>& out) const {
    std::vector<u32> ends;
    presplit_ends(text, ends);
    u32 start = 0;
    for (u32 e : ends) {
        encode_piece(text.substr(start, e - start), out);
        start = e;
    }
    NC_CHECK(start == text.size(), "pre-split did not cover the text");
}

std::vector<int> Tekken::encode(std::string_view text) const {
    std::vector<int> out;
    encode(text, out);
    return out;
}

// ====================================================================================================== decode
std::string_view Tekken::bpe_bytes(int id) const {
    if (id < n_special || id >= vocab_size) die("bpe_bytes: id %d is not a BPE token (n_special %d, vocab_size %d)", id, n_special, vocab_size);
    u32 r = (u32)(id - n_special);
    return std::string_view(blob_.data() + tok_off_[r], tok_off_[r + 1] - tok_off_[r]);
}

std::string Tekken::token_bytes(int id) const {
    if (id < 0 || id >= vocab_size) die("token id %d out of range (vocab_size %d)", id, vocab_size);
    if (id < n_special) return special_names_[(size_t)id];
    return std::string(bpe_bytes(id));
}

std::string Tekken::decode_bytes(const std::vector<int>& ids, bool keep_special) const {
    std::string out;
    for (int id : ids) {
        if (id < 0 || id >= vocab_size) die("token id %d out of range (vocab_size %d)", id, vocab_size);
        if (id < n_special) { if (keep_special) out += special_names_[(size_t)id]; }
        else out += bpe_bytes(id);
    }
    return out;
}

std::string Tekken::decode(const std::vector<int>& ids, bool keep_special) const {
    return utf8_sanitize(decode_bytes(ids, keep_special));
}

std::string StreamDecoder::feed_bytes(std::string_view bytes) {
    std::string out;
    if (buf.empty()) {                                          // common case: no partial sequence pending
        size_t used = utf8_drain(bytes.data(), bytes.size(), false, out);
        buf.assign(bytes.data() + used, bytes.size() - used);
        return out;
    }
    buf.append(bytes.data(), bytes.size());
    size_t used = utf8_drain(buf.data(), buf.size(), false, out);
    buf.erase(0, used);
    return out;
}

std::string StreamDecoder::feed(int id) {
    if (id < 0 || id >= tok->vocab_size) die("token id %d out of range (vocab_size %d)", id, tok->vocab_size);
    if (id < tok->n_special) return keep_special ? feed_bytes(tok->special_name(id)) : std::string();
    return feed_bytes(tok->bpe_bytes(id));
}

std::string StreamDecoder::finish() {
    std::string out;
    utf8_drain(buf.data(), buf.size(), true, out);
    buf.clear();
    return out;
}

} // namespace nc
