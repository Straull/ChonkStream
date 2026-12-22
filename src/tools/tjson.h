// tjson.h - a small mutable JSON value for the tools lane (settings files, tool arguments, MCP messages).
//
// Unlike src/load/json.h (which dies on any error, as it reads trusted model files), parse() here never aborts: it
// returns false with a message, so text written by the model or by a remote server can be checked safely. Strict
// RFC 8259 grammar, depth limit 64, duplicate keys refused, \u escapes decoded (an unpaired surrogate becomes
// U+FFFD). Objects keep their member order. dump() writes compact JSON; strings are escaped like hooks::json_str
// (control characters and < > & as \u00XX), so the output can be embedded anywhere.
#pragma once
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace nc::tj {

struct Value {
    enum Type : uint8_t { NUL, BOOL, NUM, STR, ARR, OBJ };
    Type t = NUL;
    bool b = false;
    double d = 0;
    bool is_int = false;         // written without fraction / exponent and fits int64
    int64_t i = 0;
    std::string s;
    std::vector<Value> a;                               // ARR
    std::vector<std::pair<std::string, Value>> o;       // OBJ, in order

    Value() = default;
    static Value null() { return Value(); }
    static Value boolean(bool v) { Value x; x.t = BOOL; x.b = v; return x; }
    static Value number(double v) { Value x; x.t = NUM; x.d = v; return x; }
    static Value integer(int64_t v) { Value x; x.t = NUM; x.d = (double)v; x.i = v; x.is_int = true; return x; }
    static Value string(std::string v) { Value x; x.t = STR; x.s = std::move(v); return x; }
    static Value array() { Value x; x.t = ARR; return x; }
    static Value object() { Value x; x.t = OBJ; return x; }

    bool is_null() const { return t == NUL; }
    bool is_bool() const { return t == BOOL; }
    bool is_num() const { return t == NUM; }
    bool is_str() const { return t == STR; }
    bool is_arr() const { return t == ARR; }
    bool is_obj() const { return t == OBJ; }

    const Value* get(std::string_view k) const;           // object member or nullptr
    Value* get(std::string_view k);
    Value& set(std::string k, Value v);                    // replaces or appends
    void push(Value v) { a.push_back(std::move(v)); }

    // typed member helpers: dflt when absent, null or of another type
    std::string str_or(std::string_view k, const std::string& dflt) const;
    double num_or(std::string_view k, double dflt) const;
    int64_t int_or(std::string_view k, int64_t dflt) const;
    bool bool_or(std::string_view k, bool dflt) const;

    std::string dump() const;
    void dump(std::string& out) const;
};

// Parses the whole text (surrounding whitespace allowed). Returns false and sets err ("... at byte N") on any error.
bool parse(std::string_view text, Value& out, std::string& err);

// JSON string literal of s (with quotes), escaped as described above.
void quote(std::string& out, std::string_view s);
std::string quoted(std::string_view s);

// Makes s valid UTF-8: every invalid byte sequence becomes U+FFFD.
std::string utf8_sanitize(std::string_view s);
// Number of UTF-8 code points (continuation bytes are not counted).
size_t utf8_length(std::string_view s);
// Byte offset of the first n code points (s.size() if s is shorter).
size_t utf8_prefix(std::string_view s, size_t n);

} // namespace nc::tj
