// json.h — minimal JSON DOM for params.json, safetensors headers (2.5 MB) and tekken.json (33 MB).
//
// Additions to DESIGN.md §5.1 (nothing removed): has(), key(i), type(), is_int(), the *_or() helpers and the two
// file helpers at the bottom (also used by ckpt.cpp).
//
// Behaviour:
//   * strict RFC 8259 grammar for structure, numbers and escapes; any error is fatal (die() with the byte offset);
//   * strings are stored as UTF-8. \uXXXX escapes are decoded, UTF-16 surrogate pairs are combined; an unpaired
//     surrogate becomes U+FFFD. Raw bytes inside strings are passed through unchanged (no UTF-8 validation);
//   * integers without fraction/exponent that fit an int64 are kept exactly (as_i64 is exact); everything else is a
//     double. as_i64() on a non-integral number dies;
//   * object members keep their file order (key(i) / at(i)); a duplicate key in one object is fatal;
//   * a parsed Json is immutable in practice: all accessors are const and safe to call from several threads.
#pragma once
#include <concepts>
#include <string_view>

#include "../common/base.h"

namespace nc {

struct Json {
    enum Type : u8 { NUL, BOOL, NUM, STR, ARR, OBJ };

    Type type() const { return t; }
    bool is_null() const { return t == NUL; }
    bool is_bool() const { return t == BOOL; }
    bool is_number() const { return t == NUM; }
    bool is_int() const { return t == NUM && int_; }       // number written without '.', 'e', and inside int64
    bool is_string() const { return t == STR; }
    bool is_array() const { return t == ARR; }
    bool is_object() const { return t == OBJ; }

    // number of array elements or object members (0 for scalars)
    size_t size() const { return items.size(); }

    // object lookup: nullptr if this is not an object or the key is absent
    const Json* find(std::string_view key) const;
    bool has(std::string_view key) const { return find(key) != nullptr; }
    // object lookup, dies if this is not an object or the key is absent
    const Json& at(std::string_view key) const;
    // i-th array element, or i-th object member value in file order; dies if out of range
    template <std::integral I> const Json& at(I i) const { return at_index((size_t)i); }
    // key of the i-th object member in file order
    const std::string& key(size_t i) const;

    const std::string& as_string() const;   // dies unless string
    double as_double() const;               // dies unless number
    i64 as_i64() const;                     // dies unless an integral number
    bool as_bool() const;                   // dies unless bool

    // member-with-default helpers: the default is returned when the key is absent or its value is null
    i64 i64_or(std::string_view key, i64 dflt) const;
    double double_or(std::string_view key, double dflt) const;
    bool bool_or(std::string_view key, bool dflt) const;
    std::string string_or(std::string_view key, const std::string& dflt) const;

    static Json parse(const char* p, size_t n);
    static Json parse_file(const std::string& path);   // dies if the file cannot be read

    // ---- storage (public so that the parser can fill it; treat as read-only)
    Type t = NUL;
    bool b = false;
    bool int_ = false;
    union {
        double d;
        i64 i = 0;
    };
    std::string s;                    // STR
    std::vector<Json> items;          // ARR elements / OBJ member values, file order
    std::vector<std::string> keys;    // OBJ member keys, file order
    std::vector<u32> index;           // OBJ with many members: member positions sorted by key (binary search)

  private:
    const Json& at_index(size_t i) const;
};

// ---- file helpers (Win32, UTF-8 paths, '/' or '\\', long paths handled)
// UTF-8 path -> UTF-16 with backslashes. A path whose RESOLVED absolute form has 248+ characters is returned resolved
// (relative paths, "." / ".." segments) with the \\?\ prefix; shorter paths keep the caller's spelling.
std::wstring widen_path(const std::string& utf8_path);
// Reads a whole file. Returns false (out untouched) if the file does not exist or cannot be opened; dies on a read
// error after a successful open.
bool read_file(const std::string& path, std::vector<char>& out);
bool file_exists(const std::string& path);

} // namespace nc
