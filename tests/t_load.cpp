// t_load — self-checking test of src/load (json, config, ckpt, dense).
//
//   part 1  JSON unit tests + parse speed on a synthetic 33 MB tokenizer-like file
//   part 2  FP8 conversion: fast path against the scalar formula, exhaustively (65536 bf16 patterns x 255 scales)
//   part 3  a tiny synthetic checkpoint written by this test (2 shards, deterministic content): every byte read back,
//           every loader checked against the raw tensors; variants (GDP scaled, no scales at all, params spellings)
//   part 4  fatal-error paths, each in a child process (t_load.exe --die <case>): must exit 1 with the expected message
//   part 5  the REAL checkpoint ($NC_CKPT, params override $NC_ROOT/assets/params.nano.json)
//   part 6  optional: the tiny checkpoint of ref/make_tiny.py if it exists at $NC_ROOT/build/tl_reftiny Inputs: & tests\make_inputs.ps1.
//   part 7  adversarial review tests with references that share nothing with the module (own safetensors reader,
//           own nearest-even E4M3 quantiser, own pattern scan, double-precision constants): FP8 codes for every
//           bf16 pattern x scale byte, random JSON documents, random layer patterns, the tiny checkpoint (two slot
//           layouts), path spellings, concurrent loaders, and the REAL checkpoint (blocks 0, 2, 3, 37, MTP, head)
//
// usage: t_load.exe            (all parts; part 5 is skipped with a loud notice if the checkpoint is not there)
//        t_load.exe --no-real  (parts 1-4, 6)
//        t_load.exe --dump <ckpt dir> <out file> <b0,b1,...,mtp,head> [params override]
//                              (not a test: fp32 dump of the engine-ready tensors for the cross-check against
//                               ref/ncref.py's own loader, see build/tl_xref.py)
//        t_load.exe --all [verify]  (not a test: loads all 40 blocks, the MTP head, all expert locations and the head of
//                               the real checkpoint once and prints the timings = the engine's dense start-up cost)
#include "../src/load/dense.h"

#include <algorithm>
#include <atomic>
#include <map>
#include <set>
#include <thread>

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#define PSAPI_VERSION 2
#include <windows.h>
#include <psapi.h>

using namespace nc;

static int fails = 0;
#define EXPECT(c) \
    do { if (!(c)) { printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); fails++; } } while (0)
#define EXPECT_EQ(a, b) \
    do { auto va_ = (a); auto vb_ = (b); if (!(va_ == vb_)) { printf("FAIL %s:%d %s == %s  (%lld vs %lld)\n", __FILE__, __LINE__, #a, #b, (long long)va_, (long long)vb_); fails++; } } while (0)

static void section(const char* name) { printf("\n=== %s ===\n", name); fflush(stdout); }

static double peak_ws_mb() {
    PROCESS_MEMORY_COUNTERS pmc;
    memset(&pmc, 0, sizeof pmc);
    GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc);
    return (double)pmc.PeakWorkingSetSize / 1048576.0;
}
static double cur_ws_mb() {
    PROCESS_MEMORY_COUNTERS pmc;
    memset(&pmc, 0, sizeof pmc);
    GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc);
    return (double)pmc.WorkingSetSize / 1048576.0;
}

static std::string exe_path() {
    wchar_t buf[2048];
    DWORD n = GetModuleFileNameW(nullptr, buf, 2048);
    std::string s;
    int m = WideCharToMultiByte(CP_UTF8, 0, buf, (int)n, nullptr, 0, nullptr, nullptr);
    s.resize((size_t)m);
    WideCharToMultiByte(CP_UTF8, 0, buf, (int)n, s.data(), m, nullptr, nullptr);
    return s;
}
static std::string dir_of(const std::string& p) {
    size_t k = p.find_last_of("/\\");
    return k == std::string::npos ? "." : p.substr(0, k);
}
static void write_file(const std::string& path, const void* data, size_t n) {
    HANDLE h = CreateFileW(widen_path(path).c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) die("test: cannot create %s (error %lu)", path.c_str(), GetLastError());
    const u8* p = (const u8*)data;
    while (n > 0) {
        DWORD want = (DWORD)std::min<size_t>(n, (size_t)1 << 26), put = 0;
        if (!WriteFile(h, p, want, &put, nullptr) || put == 0) die("test: write error in %s", path.c_str());
        p += put;
        n -= put;
    }
    CloseHandle(h);
}
static void make_dir(const std::string& path) { CreateDirectoryW(widen_path(path).c_str(), nullptr); }
static void remove_file(const std::string& path) { DeleteFileW(widen_path(path).c_str()); }

// deterministic pseudo-random
static u64 mix64(u64 x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
static u64 hash_str(const std::string& s) {
    u64 h = 0xCBF29CE484222325ull;
    for (unsigned char c : s) h = (h ^ c) * 0x100000001B3ull;
    return h;
}
static f32 unit(u64 r) { return (f32)((r >> 11) & 0xFFFFFF) / 8388608.0f - 1.0f; }   // [-1, 1)

// ====================================================================================================== part 1: JSON
static Json J(const std::string& s) { return Json::parse(s.data(), s.size()); }

// Relative paths and names with accents. A side thread that compiles GPU kernels moves the current directory of the process: a
// relative path must still mean the folder the process was started in.
static void test_start_dir(const std::string& tmp_dir) {
    wchar_t old[2048];
    const DWORD n = GetCurrentDirectoryW(2048, old);
    EXPECT(n > 0 && n < 2048);
    const std::string a = tmp_dir + "/tl_start \xC3\xA9", b = tmp_dir + "/tl_elsewhere", f = "r\xC3\xA9sum\xC3\xA9.txt";
    make_dir(a);
    make_dir(b);
    write_file(a + "/" + f, "abc", 3);
    EXPECT(SetCurrentDirectoryW(widen_path(a).c_str()));
    pin_start_dir();
    EXPECT(SetCurrentDirectoryW(widen_path(b).c_str()));           // what the compilation does
    std::vector<char> t;
    EXPECT(file_exists(f) && read_file(f, t) && t.size() == 3 && read_file("./" + f, t) && read_file("..\\tl_elsewhere\\../tl_start \xC3\xA9/" + f, t));
    write_file("new.txt", "x", 1);
    EXPECT(file_exists(a + "/new.txt") && !file_exists(b + "/new.txt"));
    const std::string full = full_path(f);
    EXPECT(full.size() > f.size() + 3 && full[1] == ':' && file_exists(full) && full_path(full) == full && full_path("").empty());
    EXPECT(widen_path("NUL") == L"NUL" && widen_path("C:\\x") == L"C:\\x" && widen_path("\\x").substr(1) == L":\\x" && widen_path("//s/x") == L"\\\\s\\x");
    if (FILE* g = _wfopen(widen_path(f).c_str(), L"rb")) fclose(g); else EXPECT(!"_wfopen");
    SetEnvironmentVariableW(L"NC_TL_PATH", widen_path(a).c_str());  // getenv() gives it in the code page of the system
    EXPECT(file_exists(env_utf8("NC_TL_PATH") + "/" + f) && env_utf8("NC_TL_NOT_SET").empty());
    SetEnvironmentVariableW(L"NC_TL_PATH", std::wstring(600, L'\u00E9').c_str());
    EXPECT(env_utf8("NC_TL_PATH").size() == 1200);
    SetEnvironmentVariableW(L"NC_TL_PATH", nullptr);
    pin_start_dir(false);
    EXPECT(!file_exists(f));                                         // the live directory again
    SetCurrentDirectoryW(old);
    remove_file(a + "/new.txt");
    remove_file(a + "/" + f);
    RemoveDirectoryW(widen_path(a).c_str());
    RemoveDirectoryW(widen_path(b).c_str());
}

static void test_json(const std::string& tmp_dir) {
    section("part 1: JSON");
    // scalars
    EXPECT(J("null").is_null());
    EXPECT(J(" true ").as_bool() == true && J("false").as_bool() == false);
    EXPECT(J("0").as_i64() == 0 && J("0").is_int());
    EXPECT(J("-0").as_i64() == 0);
    EXPECT(J("123").as_i64() == 123 && J("-45").as_i64() == -45);
    EXPECT(J("9223372036854775807").as_i64() == INT64_MAX && J("9223372036854775807").is_int());
    EXPECT(J("-9223372036854775808").as_i64() == INT64_MIN);
    EXPECT(J("123456789012345678").as_i64() == 123456789012345678ll);
    EXPECT(!J("18446744073709551615").is_int() && J("18446744073709551615").as_double() == 18446744073709551615.0);
    EXPECT(J("1.5").as_double() == 1.5 && !J("1.5").is_int());
    EXPECT(J("-2.5e3").as_double() == -2500.0 && J("1E+2").as_double() == 100.0 && J("1e-05").as_double() == 1e-05);
    EXPECT(J("0.1").as_double() == 0.1 && J("3.16").as_double() == 3.16 && J("1e-06").as_double() == 1e-06);
    EXPECT(J("3.0").as_i64() == 3 && J("1e3").as_i64() == 1000);
    EXPECT(J("63283851710").as_i64() == 63283851710ll);
    EXPECT(J("1e999").as_double() == HUGE_VAL && J("-1e999").as_double() == -HUGE_VAL && J("1e-999").as_double() == 0.0);
    // strings and escapes
    EXPECT(J("\"\"").as_string().empty());
    EXPECT(J("\"a\\\"b\\\\c\\/d\\b\\f\\n\\r\\t\"").as_string() == std::string("a\"b\\c/d\b\f\n\r\t"));
    EXPECT(J("\"\\u0041\\u00e9\\u20AC\"").as_string() == "A\xC3\xA9\xE2\x82\xAC");
    EXPECT(J("\"\\ud83d\\ude00\"").as_string() == "\xF0\x9F\x98\x80");                 // surrogate pair -> U+1F600
    EXPECT(J("\"x\\uD834\\uDD1Ey\"").as_string() == "x\xF0\x9D\x84\x9Ey");            // U+1D11E
    EXPECT(J("\"\\ud83dx\"").as_string() == "\xEF\xBF\xBDx");                          // lone high surrogate -> U+FFFD
    EXPECT(J("\"\\ude00\"").as_string() == "\xEF\xBF\xBD");                            // lone low surrogate
    EXPECT(J("\"\\ud83d\\u0041\"").as_string() == "\xEF\xBF\xBD" "A");                 // high + non-surrogate escape
    EXPECT(J("\"\\ud83d\\ud83d\\ude00\"").as_string() == "\xEF\xBF\xBD\xF0\x9F\x98\x80");
    EXPECT(J("\"\\u0000\"").as_string() == std::string(1, '\0'));
    EXPECT(J("\"caf\xC3\xA9 \xE2\x9C\x93\"").as_string() == "caf\xC3\xA9 \xE2\x9C\x93");   // raw UTF-8 passes through
    EXPECT(J("\"abc\\n\"").as_string().size() == 4);
    // nesting, order, lookup
    Json j = J("\xEF\xBB\xBF \n{\"a\": [1, 2, {\"b\": null}], \"c\": {\"d\": [[], {}]}, \"e\": \"x\", \"f\": 1.25, \"g\": true}\r\n\t ");
    EXPECT(j.is_object() && j.size() == 5);
    EXPECT(j.key(0) == "a" && j.key(1) == "c" && j.key(4) == "g");
    EXPECT(j.at("a").is_array() && j.at("a").size() == 3 && j.at("a").at(1).as_i64() == 2);
    EXPECT(j.at("a").at(2).at("b").is_null());
    EXPECT(j.at("c").at("d").size() == 2 && j.at("c").at("d").at(0).is_array() && j.at("c").at("d").at(0).size() == 0);
    EXPECT(j.at("c").at("d").at(1).is_object() && j.at("c").at("d").at(1).size() == 0);
    EXPECT(j.find("zz") == nullptr && j.find("e") != nullptr && j.has("f") && !j.has("F"));
    EXPECT(j.at(2).as_string() == "x" && j.at((size_t)3).as_double() == 1.25 && j.at(4u).as_bool());
    EXPECT(j.i64_or("nope", 7) == 7 && j.double_or("f", 0.0) == 1.25 && j.bool_or("g", false) && j.string_or("e", "q") == "x");
    EXPECT(J("{\"k\": null}").i64_or("k", 5) == 5);
    EXPECT(j.at("a").find("a") == nullptr);          // find on a non-object
    // large object (sorted index path) with adversarial key order
    {
        std::string s = "{";
        const int n = 5000;
        for (int k = 0; k < n; k++) s += strf("%s\"key_%llu\": %d", k ? "," : "", (unsigned long long)(mix64((u64)k) % 1000000007ull), k);
        s += "}";
        Json o = J(s);
        EXPECT(o.size() == (size_t)n && !o.index.empty());
        int bad = 0;
        for (int k = 0; k < n; k++) {
            std::string key = strf("key_%llu", (unsigned long long)(mix64((u64)k) % 1000000007ull));
            const Json* v = o.find(key);
            if (!v || v->as_i64() != k || o.key((size_t)k) != key) bad++;
        }
        EXPECT(bad == 0);
        EXPECT(o.find("key_") == nullptr && o.find("key_x") == nullptr && o.find("") == nullptr);
    }
    // numbers: exact round trip of %.17g doubles and of int64
    {
        std::string s = "[";
        std::vector<double> ref;
        std::vector<i64> iref;
        for (int k = 0; k < 20000; k++) {
            u64 r = mix64((u64)k * 77 + 5);
            double d = std::ldexp((double)(i64)(r >> 11) / 9007199254740992.0 - 0.5, (int)(r % 120) - 60);
            ref.push_back(d);
            s += strf("%s%.17g", k ? "," : "", d);
        }
        for (int k = 0; k < 20000; k++) {
            i64 v = (i64)mix64((u64)k + 99);
            if (k % 3 == 0) v >>= (k % 60);
            iref.push_back(v);
            s += strf(",%lld", (long long)v);
        }
        s += "]";
        Json a = J(s);
        EXPECT(a.size() == 40000);
        int bad = 0;
        for (int k = 0; k < 20000; k++)
            if (a.at(k).as_double() != ref[(size_t)k]) bad++;
        for (int k = 0; k < 20000; k++)
            if (!a.at(20000 + k).is_int() || a.at(20000 + k).as_i64() != iref[(size_t)k]) bad++;
        EXPECT(bad == 0);
    }
    // deep nesting within the limit
    {
        std::string s(200, '[');
        s += std::string(200, ']');
        Json d = J(s);
        int depth = 0;
        const Json* p = &d;
        while (p->is_array() && p->size() == 1) { p = &p->at(0); depth++; }
        EXPECT(depth == 199 && p->is_array() && p->size() == 0);
    }
    printf("json unit tests: %s\n", fails ? "FAIL" : "ok");

    // ---- speed: a 33 MB tokenizer-like document (vocab list of objects with base64 and escaped strings)
    {
        std::string s;
        s.reserve(36u << 20);
        s += "{\"config\": {\"pattern\": \"\\\\p{L}+|\\\\p{N}{1,3}\", \"num_vocab_tokens\": 262144, \"default_vocab_size\": 262144, \"version\": \"v15\"},\n \"vocab\": [\n";
        static const char b64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        int rank = 0;
        while (s.size() < (33u << 20)) {
            u64 r = mix64((u64)rank);
            if (rank) s += ",\n";
            s += strf("  {\"rank\": %d, \"token_bytes\": \"", rank);
            int nb = 4 + (int)(r % 5) * 4;
            for (int k = 0; k < nb; k++) s.push_back(b64[(mix64(r + (u64)k) >> 7) & 63]);
            s += "\", \"token_str\": \"";
            switch (r % 6) {
            case 0: s += "\\u00e9t\\u00e9 \\ud83d\\ude00"; break;
            case 1: s += "line\\nbreak\\t\\\"quoted\\\""; break;
            case 2: s += "\xE4\xB8\xAD\xE6\x96\x87 raw utf8"; break;
            default: s += strf(" token%llu", (unsigned long long)(r % 100000)); break;
            }
            s += "\"}";
            rank++;
        }
        s += "\n ],\n \"special_tokens\": [{\"rank\": 0, \"token_str\": \"<unk>\", \"is_control\": true}, {\"rank\": 1, \"token_str\": \"<s>\", \"is_control\": true}]\n}\n";
        Timer t;
        Json doc = Json::parse(s.data(), s.size());
        double ms_mem = t.ms();
        EXPECT(doc.at("vocab").size() == (size_t)rank);
        EXPECT(doc.at("vocab").at(rank - 1).at("rank").as_i64() == rank - 1);
        EXPECT(doc.at("special_tokens").at(1).at("token_str").as_string() == "<s>");
        std::string path = tmp_dir + "/tl_big.json";
        write_file(path, s.data(), s.size());
        t.reset();
        Json doc2 = Json::parse_file(path);
        double ms_file = t.ms();
        remove_file(path);
        EXPECT(doc2.at("vocab").size() == (size_t)rank);
        int bad = 0;
        for (int k = 0; k < rank; k += 997) {
            const Json& a = doc.at("vocab").at(k);
            const Json& b = doc2.at("vocab").at(k);
            if (a.at("token_bytes").as_string() != b.at("token_bytes").as_string() || a.at("token_str").as_string() != b.at("token_str").as_string()) bad++;
        }
        EXPECT(bad == 0);
        printf("json speed: %.1f MB, %d vocab entries: parse %.0f ms (%.0f MB/s), parse_file %.0f ms\n", (double)s.size() / 1048576.0, rank, ms_mem,
               (double)s.size() / 1048576.0 / (ms_mem / 1e3), ms_file);
        EXPECT(ms_mem < 1000.0 && ms_file < 1000.0);
    }
}

// ====================================================================================================== part 2: FP8
static void test_fp8() {
    section("part 2: FP8 conversion (fast path vs scalar formula)");
    // exhaustive: every bf16 bit pattern under every valid scale byte
    const int cols = 65536;
    std::vector<u16> w((size_t)cols);
    for (int h = 0; h < cols; h++) w[(size_t)h] = (u16)h;
    std::vector<u8> sc((size_t)cols / 32), out((size_t)cols);
    size_t mism = 0, nan_total = 0, checked = 0;
    Timer t;
    double fast_s = 0;
    for (int sb = 0; sb < 255; sb++) {
        std::fill(sc.begin(), sc.end(), (u8)sb);
        Timer tf;
        size_t nan = fp8_encode(w.data(), sc.data(), 1, cols, out.data());
        fast_s += tf.sec();
        nan_total += nan;
        f32 s = e8m0_to_f32((u8)sb);
        size_t nan_ref = 0;
        for (int h = 0; h < cols; h++) {
            u8 ref = f32_to_e4m3(bf16_to_f32((u16)h) / s);
            if ((ref & 0x7F) == 0x7F) nan_ref++;
            if (ref != out[(size_t)h]) {
                if (mism < 5) printf("  mismatch: bf16 %04x scale byte %d: fast %02x scalar %02x\n", h, sb, out[(size_t)h], ref);
                mism++;
            }
            checked++;
        }
        if (nan != nan_ref || nan != 254) mism++;      // 2 * 127 NaN patterns per scale
    }
    printf("exhaustive: %zu (pattern, scale) pairs, %zu mismatches, fast path %.2f ns/weight, total %.1f s\n", checked, mism,
           fast_s * 1e9 / (double)checked, t.sec());
    EXPECT(mism == 0);
    EXPECT(nan_total == 254u * 255u);

    // make_linear / host_mat_get / concat_rows on a small random matrix (rows not a multiple of anything, 3 blocks)
    const int R = 7, C = 96;
    std::vector<u16> wm((size_t)R * C);
    std::vector<f32> qs((size_t)R * (C / 32));
    for (size_t k = 0; k < wm.size(); k++) {
        u64 r = mix64(k + 1000);
        f32 v = unit(r) * ((r & 7) == 0 ? 500.0f : (r & 7) == 1 ? 1e-5f : 0.3f);
        if ((r & 0xFF) == 3) v = 0.0f;
        if ((r & 0xFF) == 4) v = -0.0f;
        wm[k] = f32_to_bf16(v);
    }
    for (size_t k = 0; k < qs.size(); k++) qs[k] = std::ldexp(1.0f, -(int)(mix64(k + 5) % 14) - 2);
    HostMat fm = make_linear(wm.data(), qs.data(), R, C, "test");
    HostMat bm = make_linear(wm.data(), nullptr, R, C, "test");
    EXPECT(fm.kind == MatKind::FP8 && fm.rows == R && fm.cols == C && fm.w.size() == (size_t)R * C && fm.s.size() == (size_t)R * 3);
    EXPECT(bm.kind == MatKind::BF16 && bm.w.size() == (size_t)R * C * 2 && bm.s.empty());
    int bad = 0, sat = 0, zero = 0;
    for (int r = 0; r < R; r++)
        for (int c = 0; c < C; c++) {
            f32 s = qs[(size_t)r * 3 + (size_t)c / 32];
            f32 x = bf16_to_f32(wm[(size_t)r * C + (size_t)c]);
            u8 code = f32_to_e4m3(x / s);
            if (fm.w[(size_t)r * C + (size_t)c] != code) bad++;
            if (host_mat_get(fm, r, c) != e4m3_to_f32(code) * s) bad++;
            if (host_mat_get(bm, r, c) != x && !(x == 0.0f)) bad++;
            if ((code & 0x7F) == 0x7E) sat++;
            if ((code & 0x7F) == 0) zero++;
            u8 eb = 0;
            f32_pow2_to_e8m0(s, &eb);
            if (fm.s[(size_t)r * 3 + (size_t)c / 32] != eb) bad++;
        }
    EXPECT(bad == 0);
    EXPECT(sat > 0 && zero > 0);       // the edge cases were really exercised
    HostMat cat = concat_rows({&fm, &fm, &fm});
    EXPECT(cat.kind == MatKind::FP8 && cat.rows == 3 * R && cat.cols == C && cat.w.size() == 3 * fm.w.size() && cat.s.size() == 3 * fm.s.size());
    HostMat catb = concat_rows({&bm, &bm});
    EXPECT(catb.kind == MatKind::BF16 && catb.rows == 2 * R && catb.w.size() == 2 * bm.w.size() && catb.s.empty());
    bad = 0;
    for (int r = 0; r < R; r++)
        for (int c = 0; c < C; c++) {
            if (host_mat_get(cat, r + 2 * R, c) != host_mat_get(fm, r, c) || host_mat_get(cat, r + R, c) != host_mat_get(fm, r, c)) bad++;
            f32 a = host_mat_get(catb, r + R, c), b = host_mat_get(bm, r, c);
            if (f32_bits(a) != f32_bits(b)) bad++;
        }
    EXPECT(bad == 0);
    printf("make_linear / host_mat_get / concat_rows: %s (%d saturated, %d zero codes in the sample)\n", bad ? "FAIL" : "ok", sat, zero);
}

// ====================================================================================================== tiny checkpoint writer
struct TT {
    std::string name;
    std::string dtype;
    std::vector<i64> shape;
    std::vector<u8> data;
    int shard;
};

static u16 gen_w(const std::string& name, size_t i) {            // BF16 matrix element
    u64 r = mix64(hash_str(name) + (u64)i * 0x9E3779B97F4A7C15ull);
    u32 sel = (u32)(r & 0xFF);
    f32 u = unit(r);
    f32 v;
    if (sel < 3) v = 0.0f;
    else if (sel < 5) v = -0.0f;
    else if (sel < 9) v = u * 900.0f;       // saturates the FP8 grid for small scales
    else if (sel < 15) v = u * 2e-6f;       // subnormal grid / rounds to zero
    else v = u * 0.08f;
    return f32_to_bf16(v);
}
static u16 gen_p(const std::string& name, size_t i) {            // BF16 1-D parameter
    return f32_to_bf16(unit(mix64(hash_str(name) + (u64)i * 0x9E3779B97F4A7C15ull)) * 2.5f);
}
static f32 gen_scale(const std::string& name, size_t i) {        // power-of-two FP8 scale
    return std::ldexp(1.0f, -(int)(mix64(hash_str(name) + (u64)i * 0x9E3779B97F4A7C15ull) % 12) - 3);
}
static f32 gen_f(const std::string& name, size_t i) { return unit(mix64(hash_str(name) + (u64)i * 0x9E3779B97F4A7C15ull)) * 0.3f; }
static u8 gen_b(const std::string& name, size_t i) { return (u8)(mix64(hash_str(name) + (u64)i * 0x9E3779B97F4A7C15ull) >> 17); }

struct Tiny {
    // dimensions (the tiny configuration of the assignment)
    int dim = 96, vocab = 512, ffn_hidden = 384;
    std::string pattern = "M-M*EMEM*EM-";
    int H = 2, dk = 32, dv = 16, R = 3, conv = 4;
    int ah = 2, ahd = 32, ih = 2, idim = 32;
    int E = 16, topk = 4, L = 32, F = 64;
    std::vector<TT> ts;
    std::string params;
    int mut = 0;

    int shard_of(const std::string& name) const {
        if (name.size() > 14 && name.compare(name.size() - 14, 14, ".qscale_weight") == 0) return 0;   // scales away from their weights
        if (name.compare(0, 7, "layers.") == 0) return atoi(name.c_str() + 7) <= 5 ? 0 : 1;
        if (name == "tok_embeddings.weight") return 0;
        return 1;
    }
    void add(const std::string& name, const char* dtype, std::vector<i64> shape, std::vector<u8> data) {
        ts.push_back(TT{name, dtype, std::move(shape), std::move(data), shard_of(name)});
    }
    void mat(const std::string& name, int rows, int cols) {
        std::vector<u8> d((size_t)rows * cols * 2);
        for (size_t k = 0; k < (size_t)rows * cols; k++) {
            u16 h = gen_w(name, k);
            memcpy(&d[k * 2], &h, 2);
        }
        add(name, "BF16", {rows, cols}, std::move(d));
    }
    void scale(const std::string& base, int rows, int cols) {
        std::string name = base + ".qscale_weight";
        std::vector<u8> d((size_t)rows * (cols / 32) * 4);
        for (size_t k = 0; k < (size_t)rows * (cols / 32); k++) {
            f32 v = gen_scale(name, k);
            memcpy(&d[k * 4], &v, 4);
        }
        add(name, "F32", {rows, cols / 32}, std::move(d));
    }
    void lin(const std::string& base, int rows, int cols, bool scaled) {
        mat(base + ".weight", rows, cols);
        if (scaled && mut != 101) scale(base, rows, cols);
    }
    void par(const std::string& name, int n) {
        std::vector<u8> d((size_t)n * 2);
        for (size_t k = 0; k < (size_t)n; k++) {
            u16 h = gen_p(name, k);
            memcpy(&d[k * 2], &h, 2);
        }
        add(name, "BF16", {n}, std::move(d));
    }
    void f32v(const std::string& name, int n) {
        std::vector<u8> d((size_t)n * 4);
        for (size_t k = 0; k < (size_t)n; k++) {
            f32 v = gen_f(name, k);
            memcpy(&d[k * 4], &v, 4);
        }
        add(name, "F32", {n}, std::move(d));
    }
    void bytes(const std::string& name, int rows, int cols) {
        std::vector<u8> d((size_t)rows * cols);
        for (size_t k = 0; k < d.size(); k++) d[k] = gen_b(name, k);
        add(name, "U8", {rows, cols}, std::move(d));
    }
    void conn(const std::string& p) {
        par(p + ".reader.read_logit", 3);
        par(p + ".writer.write_logit", 3);
        par(p + ".writer.discount.retention_logit", 3);
    }
    void gdp(const std::string& p) {
        bool sc = mut == 100;                       // variant: the whole GDP family carries scales
        lin(p + "wq", H * dk, dim, sc);
        lin(p + "wk", H * R * dk, dim, sc);
        lin(p + "wv", H * R * dv, dim, sc);
        lin(p + "wo_gate", H * dv, dim, sc);
        lin(p + "wo", dim, H * dv, sc);
        lin(p + "w_decay", H, dim, sc || (mut == 10 && p == "layers.0.attention."));
        lin(p + "w_beta", H * R, dim, sc);
        mat(p + "q_conv1d.weight", H * dk, conv);
        mat(p + "k_conv1d.weight", H * R * dk, conv);
        mat(p + "v_conv1d.weight", H * R * dv, conv);
        if (!(mut == 9 && p == "layers.0.attention.")) par(p + "o_norm.weight", H * dv);
        par(p + "decay.A_log", H);
        par(p + "decay.dt_bias", H);
    }
    void att(const std::string& p) {
        lin(p + "wq", ah * ahd, dim, true);
        lin(p + "wk", ahd, dim, true);
        lin(p + "wv", ahd, dim, true);
        lin(p + "wo", dim, ah * ahd, !(mut == 12 && p == "layers.3.attention."));
        lin(p + "indexer.wq_b", ih * idim, dim, true);
        mat(p + "indexer.wk.weight", idim, dim);
        mat(p + "indexer.weights_proj.weight", ih, dim);
        par(p + "indexer.q_input_norm.weight", dim);
        par(p + "indexer.q_input_norm.bias", dim);
        par(p + "indexer.k_norm.weight", idim);
        par(p + "indexer.k_norm.bias", idim);
    }
    void moe(const std::string& p) {
        bool trunk = p.compare(0, 4, "mtp_") != 0;
        par(p + "shortcut_moe_pre_norm.weight", dim);
        mat(p + "gate.weight", E, dim);
        f32v(p + "router_biases", E);
        lin(p + "routed_expert_down_proj", L, dim, mut == 11 && trunk);
        par(p + "routed_expert_norm.weight", L);
        lin(p + "routed_expert_up_proj", dim, L, mut == 11 && trunk);
        lin(p + "shared_experts.w1", F, dim, true);
        lin(p + "shared_experts.w2", dim, F, true);
        int ne = E + ((mut == 13 && p == "layers.5.") ? 1 : 0);
        for (int e = 0; e < ne; e++) {
            std::string q = p + "experts." + std::to_string(e) + ".";
            if (mut == 104 && p == "layers.5." && e == 1) {     // review: all four tensors present, physically in the wrong order
                bytes(q + "w1.weight", F, L / 2);
                bytes(q + "w2.weight", L, F / 2);
                bytes(q + "w1.weight_scale", F, L / 32);
                bytes(q + "w2.weight_scale", L, F / 32);
                continue;
            }
            bytes(q + "w1.weight", F, L / 2);
            if (mut == 1 && p == "layers.5." && e == 3) bytes("layers.5.zz_gap", 4, 4);
            bytes(q + "w1.weight_scale", F, L / 32);
            if (mut == 8 && p == "layers.5." && e == 2) {
                std::vector<u8> d((size_t)L * (F / 2));
                add(q + "w2.weight", "BF16", {L, F / 4}, std::move(d));
            } else {
                bytes(q + "w2.weight", L, F / 2);
            }
            bytes(q + "w2.weight_scale", L, F / 32);
        }
    }

    void build(int mutation) {
        mut = mutation;
        ts.clear();
        for (int slot = 0; slot < (int)pattern.size(); slot++) {
            char ch = pattern[(size_t)slot];
            std::string p = "layers." + std::to_string(slot) + ".";
            if (ch == 'M' || ch == '*') {
                par(p + "attention_norm.weight", dim);
                conn(p + "attention_connection");
                if (ch == 'M') gdp(p + "attention.");
                else att(p + "attention.");
                if (slot + 1 < (int)pattern.size() && pattern[(size_t)slot + 1] == 'E') {
                    // review variants 102/103: the FFN norm + connection of an MoE block stored under the E slot index
                    // (the alternative layout of spec 01 OQ #1); 103 additionally keeps a copy under the mixer slot
                    std::string pf = (mut == 102 || mut == 103) ? "layers." + std::to_string(slot + 1) + "." : p;
                    par(pf + "ffn_norm.weight", dim);
                    conn(pf + "ffn_connection");
                    if (mut == 103) par(p + "ffn_norm.weight", dim);
                    par(p + "shortcut_moe_reader.read_logit", 3);
                    moe(p);
                }
            } else if (ch == '-') {
                par(p + "ffn_norm.weight", dim);
                conn(p + "ffn_connection");
                lin(p + "ffn.ffn.w1", ffn_hidden, dim, true);
                lin(p + "ffn.ffn.w2", dim, ffn_hidden, true);
            }
        }
        mat("tok_embeddings.weight", vocab, dim);
        mat("output.weight", vocab, dim);
        par("norm.weight", dim);
        par("wide_residual_readout.read_logit", 3);
        lin("mtp_linear", dim, 2 * dim, true);
        par("mtp_norm.weight", dim);
        par("mtp_norm_e.weight", dim);
        par("mtp_norm_h.weight", dim);
        par("mtp_layers.0.attention_norm.weight", dim);
        att("mtp_layers.0.attention.");
        par("mtp_layers.0.ffn_norm.weight", dim);
        moe("mtp_layers.0.");
        // ignorable extras
        mat("vision_encoder.transformer.layers.0.attention.wq.weight", 8, 8);
        par("pre_mm_projector_norm.weight", 8);
        f32v("layers.1.ffn.ffn.w1.qscale_act", 4);

        // content mutations
        auto find = [&](const std::string& n) -> TT& {
            for (TT& t : ts)
                if (t.name == n) return t;
            die("test: tiny tensor %s not found", n.c_str());
        };
        if (mut == 2) {
            f32 v = 3.0f;
            memcpy(&find("layers.1.ffn.ffn.w1.qscale_weight").data[5 * 4], &v, 4);
        }
        if (mut == 3) {
            TT& t = find("layers.1.ffn.ffn.w2.qscale_weight");
            t.shape = {dim, 6};
            t.data.resize((size_t)dim * 6 * 4);
        }
        if (mut == 4) {
            TT dup = find("norm.weight");
            dup.shard = 0;
            ts.push_back(dup);
        }
        if (mut == 14) {
            u16 nanv = 0x7FC1;
            memcpy(&find("layers.1.ffn.ffn.w1.weight").data[77 * 2], &nanv, 2);
        }
        // ---- review mutations
        if (mut == 105) {                                   // second half of one expert lives in the other shard
            find("layers.5.experts.2.w2.weight").shard = 1;
            find("layers.5.experts.2.w2.weight_scale").shard = 1;
        }
        if (mut == 106) find("layers.0.attention.k_conv1d.weight").shape = {(i64)H * R * dk * 2, conv / 2};   // same bytes, wrong shape
        if (mut == 107) find("norm.weight").shape = {dim + 1};                                               // bytes != prod(shape) * 2
        if (mut == 108) {                                   // E8M0 bytes instead of FP32 scales
            TT& t = find("layers.1.ffn.ffn.w1.qscale_weight");
            t.dtype = "U8";
            t.data.assign((size_t)ffn_hidden * (size_t)(dim / 32), (u8)120);
        }
        // a shape whose element count is 2^62: times 4 bytes it wraps to 0 and would match an empty data range
        if (mut == 111) add("zz_bogus.weight", "F32", {(i64)1 << 31, (i64)1 << 31}, {});
        if (mut == 110) {                                   // an infinite weight in an FP8 tensor (must saturate, not die)
            u16 pinf = 0x7F80, ninf = 0xFF80;
            memcpy(&find("layers.1.ffn.ffn.w1.weight").data[5 * 2], &pinf, 2);
            memcpy(&find("layers.1.ffn.ffn.w1.weight").data[6 * 2], &ninf, 2);
        }

        std::string sharing = "[";
        for (size_t k = 0; k < pattern.size(); k++) sharing += strf("%s\"%s\"", k ? ", " : "", pattern[k] == '*' ? "full" : "off");
        sharing += "]";
        params = strf(R"({
  "dim": %d, "n_layers": %d, "head_dim": %d, "hidden_dim": %d, "n_heads": %d, "n_kv_heads": 1,
  "rope_theta": 10000.0, "norm_eps": 1e-05, "vocab_size": %d, "tied_embeddings": false,
  "max_seq_len": 4096, "nope": "nope", "ssmax_scaling": false, "lerope": false,
  "dsa": {"topk": 8, "n_heads": %d, "head_dim": %d, "rope_head_dim": 0, "match_nope": true, "ssmax_scaling": false,
          "norm_eps": 1e-06, "fp8_indexer": true, "fp8_kv_cache": true, "sharing": %s},
  "moe": {"route_every_n": 1, "first_k_dense_replace": 0, "num_experts": %d, "num_experts_per_tok": %d,
          "num_expert_groups": 1, "num_expert_groups_per_tok": 1, "routed_scale": 3.16, "expert_hidden_dim": %d,
          "num_shared_experts": 1, "expert_latent_dim": %d, "expert_latent_rms_norm": true, "shortcut_moe_pos1": true,
          "experts_fake_quant": "mxfp4", "renorm_strategy": "NORMALIZED_SIGMOID", "use_load_balancing_bias": true,
          "router_bias_space": "score"},
  "mtp": {"n_layers": 1, "depth": 3, "norm_strategy": "megatron", "is_moe": true, "nope": "nope", "shortcut_moe": true,
          "dsa": {"topk": 8, "n_heads": %d, "head_dim": %d, "norm_eps": 1e-06, "sharing": null, "fp8_indexer": true, "fp8_kv_cache": false}},
  "hybrid_layer_pattern": "%s", "layer_naming_convention": "megatron", "ffn_type": "squared_relu",
  "squared_relu_tanh_clamp_scale": 16.0, "unemb_logits_in_fp32": true,
  "gdp": {"n_qk_heads": %d, "n_v_heads": %d, "qk_head_dim": %d, "v_head_dim": %d, "conv_kernel_size": %d,
          "output_gate": "mamba2", "decay": {"activation": "softplus", "lower_bound": null}, "num_householder": %d},
  "residual": {"wide_residual": {"num_residuals": 3, "wide_embedding": false, "write_init_scale": 0.01,
               "retention": {"init": 0.999, "max_forget": 0.1}, "residual_discount": null}},
  "quantization": {"qscheme_act": "BLOCK", "qformat_weight": "fp8_e4m3", "qdynamic_act": true, "qscheme_weight": "BLOCK",
                   "use_ue8m0_for_qscales": true, "block_size_out": 1, "block_size_in": 32, "qformat_act": "fp8_e4m3"},
  "converted": {"PackMxfp4RoutedExperts": true}
})",
                      dim, (int)pattern.size(), ahd, ffn_hidden, ah, vocab, ih, idim, sharing.c_str(), E, topk, F, L, ih, idim, pattern.c_str(), H, H, dk,
                      dv, conv, R);
    }

    // Writes the two shards (+ index, + params.json unless with_params is false). The JSON header lists the tensors
    // in REVERSE data order and shard 0 carries a __metadata__ entry: the reader must not depend on either.
    void write(const std::string& dir, bool with_params = true) const {
        make_dir(dir);
        static const char* files[2] = {"consolidated-00001-of-00002.safetensors", "consolidated-00002-of-00002.safetensors"};
        u64 total = 0;
        std::string index = "{\n  \"metadata\": {\"total_size\": @TOTAL@},\n  \"weight_map\": {\n";
        bool first = true;
        for (int s = 0; s < 2; s++) {
            std::vector<const TT*> mine;
            for (const TT& t : ts)
                if (t.shard == s) mine.push_back(&t);
            std::vector<u64> off(mine.size());
            u64 pos = 0;
            for (size_t k = 0; k < mine.size(); k++) {
                off[k] = pos;
                pos += mine[k]->data.size();
            }
            total += pos;
            std::string hdr = "{";
            if (s == 0) hdr += "\"__metadata__\":{\"format\":\"pt\"},";
            for (size_t k = mine.size(); k-- > 0;) {
                const TT& t = *mine[k];
                hdr += "\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
                for (size_t d = 0; d < t.shape.size(); d++) hdr += strf(d ? ",%lld" : "%lld", (long long)t.shape[d]);
                u64 end = off[k] + t.data.size();
                if (mut == 5 && s == 1 && k + 1 == mine.size()) end += 64;          // declared range leaves the file
                hdr += strf("],\"data_offsets\":[%llu,%llu]}", (unsigned long long)off[k], (unsigned long long)end);
                if (k) hdr += ",";
            }
            hdr += "}";
            while (hdr.size() % 8) hdr += ' ';
            std::vector<u8> file(8 + hdr.size() + (size_t)pos);
            u64 hl = hdr.size();
            if (mut == 109 && s == 1) hl = file.size();                              // review: header length runs past the file
            memcpy(file.data(), &hl, 8);
            memcpy(file.data() + 8, hdr.data(), hdr.size());
            for (size_t k = 0; k < mine.size(); k++) memcpy(file.data() + 8 + hdr.size() + off[k], mine[k]->data.data(), mine[k]->data.size());
            write_file(dir + "/" + files[s], file.data(), file.size());
            for (const TT* t : mine) {
                if (mut == 4 && t->name == "norm.weight" && s == 0) continue;
                index += strf("%s    \"%s\": \"%s\"", first ? "" : ",\n", t->name.c_str(), files[s]);
                first = false;
            }
        }
        if (mut == 7) index += ",\n    \"layers.99.ghost.weight\": \"consolidated-00002-of-00002.safetensors\"";
        index += "\n  }\n}\n";
        index.replace(index.find("@TOTAL@"), 7, std::to_string(total));
        write_file(dir + "/consolidated.safetensors.index.json", index.data(), index.size());
        if (with_params) write_file(dir + "/params.json", params.data(), params.size());
        else remove_file(dir + "/params.json");
    }
};

static std::string replaced(std::string s, const std::string& from, const std::string& to) {
    size_t k = s.find(from);
    if (k == std::string::npos) die("test: \"%s\" not found in the params template", from.c_str());
    s.replace(k, from.size(), to);
    return s;
}

// ====================================================================================================== generic verification
// Recomputes every engine-ready tensor of a block from RAW checkpoint reads (ck.read + scalar formulas of the spec)
// and compares with what the loaders returned. Returns the number of mismatching items.
struct Expect {
    std::string name;   // "<base>.weight"
    bool fp8;
};

static size_t verify_mat(const Checkpoint& ck, const HostMat& m, const std::vector<Expect>& parts, const char* label) {
    size_t bad = 0;
    bool fp8 = parts[0].fp8;
    if ((m.kind == MatKind::FP8) != fp8) { printf("  %s: kind is %s, expected %s\n", label, m.kind == MatKind::FP8 ? "FP8" : "BF16", fp8 ? "FP8" : "BF16"); return 1; }
    size_t row0 = 0;
    for (const Expect& p : parts) {
        const TensorInfo& t = ck.get(p.name);
        size_t rows = (size_t)t.shape[0], cols = (size_t)t.shape[1];
        if ((int)cols != m.cols || row0 + rows > (size_t)m.rows) { printf("  %s: shape mismatch at %s\n", label, p.name.c_str()); return bad + 1; }
        std::vector<u16> raw(rows * cols);
        ck.read(t, raw.data());
        if (!fp8) {
            if (memcmp(raw.data(), m.w.data() + row0 * cols * 2, rows * cols * 2) != 0) { printf("  %s: BF16 bytes differ for %s\n", label, p.name.c_str()); bad++; }
        } else {
            std::string sname = p.name.substr(0, p.name.size() - 7) + ".qscale_weight";
            std::vector<f32> sc = ck.read_f32(sname);
            size_t nb = cols / 32;
            if (sc.size() != rows * nb) { printf("  %s: scale size mismatch for %s\n", label, sname.c_str()); return bad + 1; }
            size_t diff = 0;
            for (size_t r = 0; r < rows; r++) {
                for (size_t b = 0; b < nb; b++) {
                    f32 s = sc[r * nb + b];
                    u8 eb = 0;
                    if (!f32_pow2_to_e8m0(s, &eb) || m.s[(row0 + r) * nb + b] != eb) diff++;
                    const u16* src = &raw[r * cols + b * 32];
                    const u8* got = &m.w[(row0 + r) * cols + b * 32];
                    for (int j = 0; j < 32; j++)
                        if (got[j] != f32_to_e4m3(bf16_to_f32(src[j]) / s)) diff++;
                }
            }
            if (diff) { printf("  %s: %zu FP8 code/scale mismatches for %s\n", label, diff, p.name.c_str()); bad++; }
        }
        row0 += rows;
    }
    if (row0 != (size_t)m.rows) { printf("  %s: %d rows, expected %zu\n", label, m.rows, row0); bad++; }
    size_t per = (size_t)m.rows * (size_t)m.cols;
    if (m.w.size() != (fp8 ? per : per * 2) || m.s.size() != (fp8 ? (size_t)m.rows * (size_t)(m.cols / 32) : 0)) { printf("  %s: buffer sizes wrong\n", label); bad++; }
    return bad;
}

static bool vec_eq(const std::vector<f32>& a, const std::vector<f32>& b) {
    return a.size() == b.size() && (a.empty() || memcmp(a.data(), b.data(), a.size() * 4) == 0);
}
static bool close_rel(double a, double b, double tol) { return std::fabs(a - b) <= tol * std::max(1.0, std::fabs(b)); }

static size_t verify_conn(const Checkpoint& ck, const std::string& prefix, const char* branch, const ConnConst& k) {
    size_t bad = 0;
    std::string b = prefix + branch;
    std::vector<f32> rl = ck.read_f32(b + "_connection.reader.read_logit");
    std::vector<f32> wl = ck.read_f32(b + "_connection.writer.write_logit");
    std::vector<f32> tl = ck.read_f32(b + "_connection.writer.discount.retention_logit");
    if (rl.size() != 3 || wl.size() != 3 || tl.size() != 3) return 1;
    for (int s = 0; s < 3; s++) {
        double r = 1.0 / (1.0 + std::exp(-(double)rl[(size_t)s]));
        double w = 2.0 / (1.0 + std::exp(-(double)wl[(size_t)s]));
        double rho = 1.0 - (double)ck.cfg.max_forget / (1.0 + std::exp((double)tl[(size_t)s]));     // 1 - mf * sigmoid(-x)
        // the loader folds in fp32 (base.h sigmoidf): allow a few ulp against the double-precision value; saturated
        // logits legitimately give exactly 0, 1 or 2
        bool ok = close_rel(k.r[s], r, 5e-7) && close_rel(k.w[s], w, 5e-7) && close_rel(k.rho[s], rho, 5e-7) && k.r[s] >= 0 && k.r[s] <= 1 && k.w[s] >= 0 &&
                  k.w[s] <= 2 && k.rho[s] >= 1.0f - ck.cfg.max_forget - 1e-6f && k.rho[s] <= 1.0f;
        if (!ok) {
            printf("  %s_connection stream %d: logits %.9g %.9g %.9g -> r %.9g (want %.9g), w %.9g (want %.9g), rho %.9g (want %.9g)\n", b.c_str(), s, (double)rl[(size_t)s],
                   (double)wl[(size_t)s], (double)tl[(size_t)s], (double)k.r[s], r, (double)k.w[s], w, (double)k.rho[s], rho);
            bad++;
        }
    }
    return bad;
}

static size_t verify_att(const Checkpoint& ck, const std::string& p, const AttHost& a) {
    const ModelConfig& c = ck.cfg;
    size_t bad = 0;
    auto sc = [&](const char* leaf) { return ck.has(p + leaf + ".qscale_weight"); };
    bad += verify_mat(ck, a.wqkv, {{p + "attention.wq.weight", sc("attention.wq")}, {p + "attention.wk.weight", sc("attention.wk")}, {p + "attention.wv.weight", sc("attention.wv")}}, "wqkv");
    bad += verify_mat(ck, a.wo, {{p + "attention.wo.weight", sc("attention.wo")}}, "att.wo");
    bad += verify_mat(ck, a.idx_wq, {{p + "attention.indexer.wq_b.weight", sc("attention.indexer.wq_b")}}, "idx_wq");
    bad += verify_mat(ck, a.idx_wkw, {{p + "attention.indexer.wk.weight", false}, {p + "attention.indexer.weights_proj.weight", false}}, "idx_wkw");
    if (a.wqkv.rows != c.att_qdim() + 2 * c.att_head_dim || a.wqkv.cols != c.dim || a.wo.rows != c.dim || a.wo.cols != c.att_qdim() ||
        a.idx_wq.rows != c.idx_qdim() || a.idx_wq.cols != c.dim || a.idx_wkw.rows != c.idx_dim + c.idx_heads || a.idx_wkw.cols != c.dim ||
        a.idx_wkw.kind != MatKind::BF16) { printf("  attention shapes wrong (%s)\n", p.c_str()); bad++; }
    if (!vec_eq(a.qn_w, ck.read_f32(p + "attention.indexer.q_input_norm.weight")) || !vec_eq(a.qn_b, ck.read_f32(p + "attention.indexer.q_input_norm.bias")) ||
        !vec_eq(a.kn_w, ck.read_f32(p + "attention.indexer.k_norm.weight")) || !vec_eq(a.kn_b, ck.read_f32(p + "attention.indexer.k_norm.bias")) ||
        (int)a.qn_w.size() != c.dim || (int)a.kn_b.size() != c.idx_dim) { printf("  indexer norms wrong (%s)\n", p.c_str()); bad++; }
    return bad;
}

static size_t verify_moe(const Checkpoint& ck, const std::string& p, const MoeHost& m, bool latent_fp8) {
    const ModelConfig& c = ck.cfg;
    size_t bad = 0;
    bad += verify_mat(ck, m.gate_down, {{p + "gate.weight", false}, {p + "routed_expert_down_proj.weight", false}}, "gate_down");
    bad += verify_mat(ck, m.up, {{p + "routed_expert_up_proj.weight", latent_fp8}}, "up");
    bad += verify_mat(ck, m.sw1, {{p + "shared_experts.w1.weight", ck.has(p + "shared_experts.w1.qscale_weight")}}, "sw1");
    bad += verify_mat(ck, m.sw2, {{p + "shared_experts.w2.weight", ck.has(p + "shared_experts.w2.qscale_weight")}}, "sw2");
    if (m.gate_down.rows != c.n_experts + c.latent || m.gate_down.cols != c.dim || m.gate_down.kind != MatKind::BF16 || m.up.rows != c.dim ||
        m.up.cols != c.latent || m.sw1.rows != c.shared_hidden || m.sw1.cols != c.dim || m.sw2.rows != c.dim || m.sw2.cols != c.shared_hidden) {
        printf("  MoE shapes wrong (%s)\n", p.c_str());
        bad++;
    }
    if (!vec_eq(m.rbias, ck.read_f32(p + "router_biases")) || (int)m.rbias.size() != c.n_experts || !vec_eq(m.lnorm, ck.read_f32(p + "routed_expert_norm.weight")) ||
        (int)m.lnorm.size() != c.latent) { printf("  MoE vectors wrong (%s)\n", p.c_str()); bad++; }
    return bad;
}

static size_t verify_block(const Checkpoint& ck, int block, const BlockHost& b) {
    const ModelConfig& c = ck.cfg;
    const BlockSpec& sp = c.blocks[(size_t)block];
    size_t bad = 0;
    std::string pm = strf("layers.%d.", sp.mixer_slot);
    // FFN-side tensors: dense under the '-' slot, MoE under the mixer slot (inventory fact); resolve like the loader
    auto fname = [&](const char* leaf) { return ck.block_name(block, leaf); };
    if (b.spec.mixer != sp.mixer || b.spec.ffn != sp.ffn || b.spec.mixer_slot != sp.mixer_slot || b.spec.ffn_slot != sp.ffn_slot) bad++;
    if (!vec_eq(b.g_mix, ck.read_f32(pm + "attention_norm.weight")) || (int)b.g_mix.size() != c.dim) { printf("  g_mix wrong\n"); bad++; }
    bad += verify_conn(ck, pm, "attention", b.c_mix);
    if (sp.mixer == 'M') {
        const GdpHost& g = b.gdp;
        bool f = ck.gdp_fp8;
        bad += verify_mat(ck, g.wqkvg, {{pm + "attention.wq.weight", f}, {pm + "attention.wk.weight", f}, {pm + "attention.wv.weight", f}, {pm + "attention.wo_gate.weight", f}}, "wqkvg");
        bad += verify_mat(ck, g.wdb, {{pm + "attention.w_decay.weight", false}, {pm + "attention.w_beta.weight", false}}, "wdb");
        bad += verify_mat(ck, g.wo, {{pm + "attention.wo.weight", f}}, "gdp.wo");
        if (g.wqkvg.rows != c.gdp_channels() + c.gdp_odim() || g.wqkvg.cols != c.dim || g.wdb.rows != c.gdp_heads * (1 + c.gdp_r) || g.wdb.cols != c.dim ||
            g.wdb.kind != MatKind::BF16 || g.wo.rows != c.dim || g.wo.cols != c.gdp_odim()) { printf("  GDP shapes wrong\n"); bad++; }
        std::vector<f32> conv = ck.read_f32(pm + "attention.q_conv1d.weight");
        std::vector<f32> kc = ck.read_f32(pm + "attention.k_conv1d.weight"), vc = ck.read_f32(pm + "attention.v_conv1d.weight");
        conv.insert(conv.end(), kc.begin(), kc.end());
        conv.insert(conv.end(), vc.begin(), vc.end());
        if (!vec_eq(g.conv, conv) || (int)g.conv.size() != c.gdp_channels() * c.gdp_conv) { printf("  conv wrong\n"); bad++; }
        std::vector<f32> al = ck.read_f32(pm + "attention.decay.A_log");
        if ((int)g.negA.size() != c.gdp_heads || (int)al.size() != c.gdp_heads) bad++;
        else
            for (int h = 0; h < c.gdp_heads; h++)
                if (!close_rel(g.negA[(size_t)h], -std::exp((double)al[(size_t)h]), 3e-7) || !(g.negA[(size_t)h] < 0)) { printf("  negA[%d] wrong\n", h); bad++; }
        if (!vec_eq(g.dt_bias, ck.read_f32(pm + "attention.decay.dt_bias")) || (int)g.dt_bias.size() != c.gdp_heads) { printf("  dt_bias wrong\n"); bad++; }
        if (!vec_eq(g.onorm, ck.read_f32(pm + "attention.o_norm.weight")) || (int)g.onorm.size() != c.gdp_odim()) { printf("  onorm wrong\n"); bad++; }
        if (!b.att.wqkv.w.empty() || !b.att.qn_w.empty()) bad++;
    } else {
        bad += verify_att(ck, pm, b.att);
        if (!b.gdp.wqkvg.w.empty() || !b.gdp.conv.empty()) bad++;
    }
    if (sp.ffn) {
        std::string pf = fname("ffn_norm.weight");
        pf = pf.substr(0, pf.size() - strlen("ffn_norm.weight"));
        if (!vec_eq(b.g_ffn, ck.read_f32(pf + "ffn_norm.weight")) || (int)b.g_ffn.size() != c.dim) { printf("  g_ffn wrong\n"); bad++; }
        bad += verify_conn(ck, pf, "ffn", b.c_ffn);
    } else {
        if (!b.g_ffn.empty() || b.c_ffn.r[0] != 0 || b.c_ffn.w[2] != 0) bad++;
    }
    if (sp.ffn == '-') {
        std::string pf = strf("layers.%d.", sp.ffn_slot);
        bad += verify_mat(ck, b.ffn.w1, {{pf + "ffn.ffn.w1.weight", ck.has(pf + "ffn.ffn.w1.qscale_weight")}}, "ffn.w1");
        bad += verify_mat(ck, b.ffn.w2, {{pf + "ffn.ffn.w2.weight", ck.has(pf + "ffn.ffn.w2.qscale_weight")}}, "ffn.w2");
        if (b.ffn.w1.rows != c.ffn_hidden || b.ffn.w1.cols != c.dim || b.ffn.w2.rows != c.dim || b.ffn.w2.cols != c.ffn_hidden) { printf("  FFN shapes wrong\n"); bad++; }
    } else if (!b.ffn.w1.w.empty()) bad++;
    if (sp.ffn == 'E') {
        std::string pe = fname("gate.weight");
        pe = pe.substr(0, pe.size() - strlen("gate.weight"));
        if (!vec_eq(b.g_sc, ck.read_f32(pe + "shortcut_moe_pre_norm.weight")) || (int)b.g_sc.size() != c.dim) { printf("  g_sc wrong\n"); bad++; }
        std::vector<f32> rl = ck.read_f32(pe + "shortcut_moe_reader.read_logit");
        for (int s = 0; s < 3; s++)
            if (!close_rel(b.r_sc[s], 1.0 / (1.0 + std::exp(-(double)rl[(size_t)s])), 5e-7)) { printf("  r_sc wrong\n"); bad++; }
        bad += verify_moe(ck, pe, b.moe, ck.latent_fp8);
    } else if (!b.moe.gate_down.w.empty() || !b.g_sc.empty()) bad++;
    return bad;
}

static size_t verify_mtp(const Checkpoint& ck, const MtpHost& m) {
    const ModelConfig& c = ck.cfg;
    size_t bad = 0;
    bad += verify_mat(ck, m.lin, {{"mtp_linear.weight", ck.has("mtp_linear.qscale_weight")}}, "mtp_linear");
    if (m.lin.rows != c.dim || m.lin.cols != 2 * c.dim) bad++;
    if (!vec_eq(m.g_e, ck.read_f32("mtp_norm_e.weight")) || !vec_eq(m.g_h, ck.read_f32("mtp_norm_h.weight")) || !vec_eq(m.g_out, ck.read_f32("mtp_norm.weight"))) bad++;
    const BlockHost& b = m.blk;
    if (b.spec.mixer != '*' || b.spec.ffn != 'E' || b.spec.moe_ord != c.n_moe || b.spec.att_ord != c.n_att) bad++;
    if (!vec_eq(b.g_mix, ck.read_f32("mtp_layers.0.attention_norm.weight")) || !vec_eq(b.g_ffn, ck.read_f32("mtp_layers.0.ffn_norm.weight")) ||
        !vec_eq(b.g_sc, ck.read_f32("mtp_layers.0.shortcut_moe_pre_norm.weight"))) bad++;
    if (b.c_mix.r[0] != 1 || b.c_mix.r[1] != 0 || b.c_mix.w[0] != 1 || b.c_mix.rho[0] != 1 || b.c_ffn.w[0] != 1 || b.c_ffn.w[1] != 0 || b.r_sc[0] != 1 || b.r_sc[2] != 0) bad++;
    bad += verify_att(ck, "mtp_layers.0.", b.att);
    bad += verify_moe(ck, "mtp_layers.0.", b.moe, ck.mtp_latent_fp8);
    return bad;
}

// expert_locs + bytes: the 4 tensors read one by one must equal one contiguous read at the returned location
static size_t verify_experts(const Checkpoint& ck, int moe_ord, int step) {
    const ModelConfig& c = ck.cfg;
    std::vector<ExpertLoc> locs = expert_locs(ck, moe_ord);
    size_t bad = 0;
    if ((int)locs.size() != c.n_experts) return 1;
    std::string prefix;
    if (moe_ord == c.n_moe) prefix = "mtp_layers.0.";
    else
        for (int b = 0; b < c.n_blocks; b++)
            if (c.blocks[(size_t)b].moe_ord == moe_ord) prefix = strf("layers.%d.", c.blocks[(size_t)b].mixer_slot);
    size_t eb = expert_bytes(c);
    std::vector<u8> whole(eb), parts(eb);
    for (int e = 0; e < c.n_experts; e += step) {
        ck.read_bytes(locs[(size_t)e].shard, locs[(size_t)e].offset, eb, whole.data());
        size_t pos = 0;
        for (const char* leaf : {"w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale"}) {
            const TensorInfo& t = ck.get(prefix + "experts." + std::to_string(e) + "." + leaf);
            if (pos + t.nbytes > eb) return bad + 1;
            ck.read(t, parts.data() + pos);
            pos += (size_t)t.nbytes;
        }
        if (pos != eb || memcmp(whole.data(), parts.data(), eb) != 0) bad++;
    }
    return bad;
}

// ====================================================================================================== part 3: tiny checkpoint
static void check_tiny_config(const ModelConfig& c, const Tiny& T) {
    EXPECT_EQ(c.dim, T.dim);
    EXPECT_EQ(c.vocab, T.vocab);
    EXPECT_EQ(c.n_slots, 12);
    EXPECT_EQ(c.n_blocks, 7);
    EXPECT_EQ(c.n_streams, 3);
    EXPECT(c.norm_eps == 1e-5f && c.max_forget == 0.1f && c.act_clamp == 16.0f && c.idx_eps == 1e-6f && c.routed_scale == 3.16f);
    EXPECT(c.ffn_hidden == 384 && c.gdp_heads == 2 && c.gdp_dk == 32 && c.gdp_dv == 16 && c.gdp_r == 3 && c.gdp_conv == 4);
    EXPECT(c.att_heads == 2 && c.att_head_dim == 32 && c.idx_heads == 2 && c.idx_dim == 32 && c.idx_topk == 8);
    EXPECT(c.n_experts == 16 && c.top_k == 4 && c.latent == 32 && c.exp_hidden == 64 && c.shared_hidden == 64 && c.bias_in_score_space && c.has_mtp);
    EXPECT(c.n_gdp == 5 && c.n_att == 2 && c.n_moe == 3 && c.n_dense == 2 && c.max_ctx == 4096 && c.mtp_depth == 3);
    // pattern "M-M*EMEM*EM-": blocks M-(0,1) M(2) *E(3,4) ME(5,6) M(7) *E(8,9) M-(10,11)
    const char mix[7] = {'M', 'M', '*', 'M', 'M', '*', 'M'};
    const char ffn[7] = {'-', 0, 'E', 'E', 0, 'E', '-'};
    const int ms[7] = {0, 2, 3, 5, 7, 8, 10}, fs[7] = {1, -1, 4, 6, -1, 9, 11};
    const int go[7] = {0, 1, -1, 2, 3, -1, 4}, ao[7] = {-1, -1, 0, -1, -1, 1, -1}, mo[7] = {-1, -1, 0, 1, -1, 2, -1};
    for (int b = 0; b < 7 && b < c.n_blocks; b++) {
        const BlockSpec& s = c.blocks[(size_t)b];
        EXPECT(s.mixer == mix[b] && s.ffn == ffn[b] && s.mixer_slot == ms[b] && s.ffn_slot == fs[b] && s.gdp_ord == go[b] && s.att_ord == ao[b] && s.moe_ord == mo[b]);
    }
    const int bos[12] = {0, 0, 1, 2, 2, 3, 3, 4, 5, 5, 6, 6};
    for (int i = 0; i < 12; i++) EXPECT_EQ(c.block_of_slot[(size_t)i], bos[i]);
}

static void test_tiny(const std::string& root) {
    section("part 3: tiny synthetic checkpoint (written by this test)");
    Tiny T;
    T.build(0);
    std::string dir = root + "/tl_tiny";
    T.write(dir);
    Checkpoint ck = Checkpoint::open(dir);
    check_tiny_config(ck.cfg, T);
    EXPECT_EQ(ck.n_shards(), 2);
    EXPECT_EQ(ck.tensors().size(), T.ts.size());
    EXPECT(!ck.gdp_fp8 && !ck.latent_fp8 && !ck.mtp_latent_fp8 && ck.any_qscale);
    EXPECT(ck.slot_name(5, "gate.weight") == "layers.5.gate.weight");
    EXPECT(ck.block_name(3, "ffn_norm.weight") == "layers.5.ffn_norm.weight" && ck.block_name(0, "ffn_norm.weight") == "layers.1.ffn_norm.weight");
    EXPECT(ck.find_block_name(1, "ffn_norm.weight").empty() && !ck.has("layers.4.ffn_norm.weight") && ck.find("nope") == nullptr);
    // every tensor: metadata and every byte through read()
    size_t bad = 0;
    for (const TT& t : T.ts) {
        const TensorInfo* ti = ck.find(t.name);
        if (!ti || ti->shape != t.shape || ti->nbytes != t.data.size() || ti->shard != t.shard ||
            std::string(dtype_name(ti->dtype)) != t.dtype) { bad++; continue; }
        std::vector<u8> buf(t.data.size());
        ck.read(*ti, buf.data());
        if (buf != t.data) bad++;
        // an inner byte range through read_bytes
        if (t.data.size() > 10) {
            std::vector<u8> part(t.data.size() - 7);
            ck.read_bytes(ti->shard, ti->offset + 3, part.size(), part.data());
            if (memcmp(part.data(), t.data.data() + 3, part.size()) != 0) bad++;
        }
    }
    EXPECT(bad == 0);
    printf("open + raw reads of %zu tensors in 2 shards: %s\n", T.ts.size(), bad ? "FAIL" : "ok");
    // read_f32 against the generator
    {
        std::vector<f32> v = ck.read_f32("layers.5.router_biases");
        EXPECT(v.size() == 16);
        for (size_t k = 0; k < v.size(); k++) EXPECT(v[k] == gen_f("layers.5.router_biases", k));
        std::vector<f32> g = ck.read_f32("norm.weight");
        EXPECT(g.size() == 96);
        for (size_t k = 0; k < g.size(); k++) EXPECT(g[k] == bf16_to_f32(gen_p("norm.weight", k)));
    }
    // blocks
    size_t vb = 0;
    for (int b = 0; b < ck.cfg.n_blocks; b++) {
        BlockHost bh = load_block(ck, b);
        vb += verify_block(ck, b, bh);
    }
    EXPECT(vb == 0);
    // explicit layout spot checks against the generator (independent of verify_block's name logic)
    {
        BlockHost b0 = load_block(ck, 0);
        const GdpHost& g = b0.gdp;
        EXPECT(g.wqkvg.kind == MatKind::BF16 && g.wqkvg.rows == 64 + 192 + 96 + 32 && g.wqkvg.cols == 96);
        auto raw = [&](const HostMat& m, int r, int c2) { u16 h; memcpy(&h, &m.w[((size_t)r * m.cols + c2) * 2], 2); return h; };
        EXPECT(raw(g.wqkvg, 0, 0) == gen_w("layers.0.attention.wq.weight", 0));
        EXPECT(raw(g.wqkvg, 63, 95) == gen_w("layers.0.attention.wq.weight", 63 * 96 + 95));
        EXPECT(raw(g.wqkvg, 64, 1) == gen_w("layers.0.attention.wk.weight", 1));
        EXPECT(raw(g.wqkvg, 64 + 192, 2) == gen_w("layers.0.attention.wv.weight", 2));
        EXPECT(raw(g.wqkvg, 64 + 192 + 96 + 31, 95) == gen_w("layers.0.attention.wo_gate.weight", 31 * 96 + 95));
        EXPECT(raw(g.wdb, 1, 5) == gen_w("layers.0.attention.w_decay.weight", 96 + 5) && raw(g.wdb, 2, 0) == gen_w("layers.0.attention.w_beta.weight", 0));
        EXPECT(g.conv.size() == (size_t)(64 + 192 + 96) * 4);
        EXPECT(g.conv[3] == bf16_to_f32(gen_w("layers.0.attention.q_conv1d.weight", 3)));
        EXPECT(g.conv[64 * 4 + 2] == bf16_to_f32(gen_w("layers.0.attention.k_conv1d.weight", 2)));
        EXPECT(g.conv[(64 + 192) * 4 + 7] == bf16_to_f32(gen_w("layers.0.attention.v_conv1d.weight", 7)));
        EXPECT(g.negA[1] == -std::exp(bf16_to_f32(gen_p("layers.0.attention.decay.A_log", 1))));
        EXPECT(b0.ffn.w1.kind == MatKind::FP8 && b0.ffn.w2.kind == MatKind::FP8);
        {   // FP8 element (row 100, col 70) of the dense FFN w1: code and scale byte from the generator
            f32 s = gen_scale("layers.1.ffn.ffn.w1.qscale_weight", 100 * 3 + 2);
            u8 code = f32_to_e4m3(bf16_to_f32(gen_w("layers.1.ffn.ffn.w1.weight", 100 * 96 + 70)) / s), eb = 0;
            f32_pow2_to_e8m0(s, &eb);
            EXPECT(b0.ffn.w1.w[100 * 96 + 70] == code && b0.ffn.w1.s[100 * 3 + 2] == eb);
        }
        f32 rl = bf16_to_f32(gen_p("layers.0.attention_connection.reader.read_logit", 2));
        f32 tl = bf16_to_f32(gen_p("layers.1.ffn_connection.writer.discount.retention_logit", 0));
        f32 wl = bf16_to_f32(gen_p("layers.1.ffn_connection.writer.write_logit", 1));
        EXPECT(b0.c_mix.r[2] == sigmoidf(rl) && b0.c_ffn.rho[0] == 1.0f - 0.1f * sigmoidf(-tl) && b0.c_ffn.w[1] == 2.0f * sigmoidf(wl));
        BlockHost b2 = load_block(ck, 2);     // "*E": MoE tensors live under the mixer slot 3
        EXPECT(b2.att.wqkv.kind == MatKind::FP8 && b2.att.wqkv.rows == 64 + 32 + 32 && b2.att.idx_wkw.rows == 32 + 2);
        EXPECT(raw(b2.moe.gate_down, 16, 0) == gen_w("layers.3.routed_expert_down_proj.weight", 0) && raw(b2.moe.gate_down, 15, 95) == gen_w("layers.3.gate.weight", 15 * 96 + 95));
        EXPECT(raw(b2.att.idx_wkw, 32, 4) == gen_w("layers.3.attention.indexer.weights_proj.weight", 4));
        EXPECT(b2.r_sc[1] == sigmoidf(bf16_to_f32(gen_p("layers.3.shortcut_moe_reader.read_logit", 1))));
        EXPECT(b2.moe.rbias[7] == gen_f("layers.3.router_biases", 7));
    }
    // experts
    EXPECT_EQ(expert_bytes(ck.cfg), (size_t)(64 * 16 + 64 * 1 + 32 * 32 + 32 * 2));
    size_t ve = 0;
    for (int o = 0; o <= ck.cfg.n_moe; o++) ve += verify_experts(ck, o, 1);
    EXPECT(ve == 0);
    {
        std::vector<ExpertLoc> l1 = expert_locs(ck, 1);          // block 3 (slot 5)
        std::vector<u8> rec(expert_bytes(ck.cfg));
        ck.read_bytes(l1[9].shard, l1[9].offset, rec.size(), rec.data());
        size_t wrong = 0;
        for (size_t k = 0; k < 1024; k++) wrong += rec[k] != gen_b("layers.5.experts.9.w1.weight", k);
        for (size_t k = 0; k < 64; k++) wrong += rec[1024 + k] != gen_b("layers.5.experts.9.w1.weight_scale", k);
        for (size_t k = 0; k < 1024; k++) wrong += rec[1088 + k] != gen_b("layers.5.experts.9.w2.weight", k);
        for (size_t k = 0; k < 64; k++) wrong += rec[2112 + k] != gen_b("layers.5.experts.9.w2.weight_scale", k);
        EXPECT(wrong == 0);
    }
    // head, embedding, MTP, audit
    HeadHost hh = load_head(ck);
    EXPECT(hh.out.kind == MatKind::BF16 && hh.out.rows == 512 && hh.out.cols == 96 && hh.g_out.size() == 96);
    EXPECT(verify_mat(ck, hh.out, {{"output.weight", false}}, "output") == 0);
    EXPECT(hh.r_out[0] == sigmoidf(bf16_to_f32(gen_p("wide_residual_readout.read_logit", 0))) && vec_eq(hh.g_out, ck.read_f32("norm.weight")));
    std::vector<f32> emb(96);
    for (int tok : {0, 1, 77, 511}) {
        read_embedding(ck, tok, emb.data());
        for (int k = 0; k < 96; k++) EXPECT(f32_bits(emb[(size_t)k]) == f32_bits(bf16_to_f32(gen_w("tok_embeddings.weight", (size_t)tok * 96 + (size_t)k))));
    }
    MtpHost mh = load_mtp(ck);
    EXPECT(verify_mtp(ck, mh) == 0);
    EXPECT(mh.lin.kind == MatKind::FP8 && mh.blk.moe.gate_down.kind == MatKind::BF16);
    std::vector<std::string> unk = unknown_tensors(ck);
    EXPECT(unk.empty());
    for (const std::string& u : unk) printf("  unknown tensor: %s\n", u.c_str());
    // load_linear + concat_rows reproduce the block matrices
    {
        HostMat q = load_linear(ck, "layers.3.attention.wq.weight"), k = load_linear(ck, "layers.3.attention.wk.weight"), v = load_linear(ck, "layers.3.attention.wv.weight");
        HostMat cat = concat_rows({&q, &k, &v});
        BlockHost b2 = load_block(ck, 2);
        EXPECT(cat.kind == b2.att.wqkv.kind && cat.rows == b2.att.wqkv.rows && cat.w == b2.att.wqkv.w && cat.s == b2.att.wqkv.s);
        HostMat g = load_linear(ck, "layers.0.attention.wo_gate.weight");
        EXPECT(g.kind == MatKind::BF16 && g.rows == 32 && g.cols == 96);
    }
    printf("blocks / experts / head / embedding / MTP / audit on the tiny checkpoint: %s\n", fails ? "FAIL" : "ok");

    // ---- threads: concurrent positional reads from 8 threads
    {
        std::atomic<int> tbad{0};
        std::vector<std::thread> th;
        for (int w = 0; w < 8; w++)
            th.emplace_back([&, w] {
                std::vector<u8> buf;
                for (int it = 0; it < 300; it++) {
                    const TT& t = T.ts[(size_t)(mix64((u64)w * 1000 + (u64)it) % T.ts.size())];
                    const TensorInfo& ti = ck.get(t.name);
                    buf.resize(t.data.size());
                    ck.read(ti, buf.data());
                    if (buf != t.data) tbad++;
                }
                std::vector<f32> e(96);
                for (int it = 0; it < 200; it++) {
                    int tok = (int)(mix64((u64)w * 77 + (u64)it) % 512);
                    read_embedding(ck, tok, e.data());
                    if (e[5] != bf16_to_f32(gen_w("tok_embeddings.weight", (size_t)tok * 96 + 5))) tbad++;
                }
            });
        for (auto& x : th) x.join();
        EXPECT(tbad.load() == 0);
        printf("concurrent reads from 8 threads: %s\n", tbad.load() ? "FAIL" : "ok");
    }

    // ---- params override: same directory without params.json
    {
        std::string dir2 = root + "/tl_tiny_np";
        T.write(dir2, false);
        std::string pov = root + "/tl_tiny_params.json";
        write_file(pov, T.params.data(), T.params.size());
        Checkpoint c2 = Checkpoint::open(dir2 + "/", pov);
        check_tiny_config(c2.cfg, T);
        EXPECT(c2.params.at("dim").as_i64() == 96);
        Checkpoint c3 = Checkpoint::open(dir, root + "/does_not_exist.json");     // dir/params.json wins, override unused
        EXPECT(c3.cfg.dim == 96);
        Checkpoint copy = c2;                                                    // handle copies share the files
        std::vector<f32> e1(96), e2(96);
        read_embedding(copy, 3, e1.data());
        read_embedding(ck, 3, e2.data());
        EXPECT(e1 == e2);
    }

    // ---- variant: every GDP linear (and w_decay / w_beta) carries scales -> GDP mixers are MXFP8, wdb stays raw
    {
        printf("variant 'GDP family scaled' (notes about ignored w_decay / w_beta scales are expected on stderr)\n");
        fflush(stdout);
        Tiny V;
        V.build(100);
        std::string dv = root + "/tl_tiny_v1";
        V.write(dv);
        Checkpoint cv = Checkpoint::open(dv);
        EXPECT(cv.gdp_fp8 && !cv.latent_fp8);
        size_t b = 0;
        for (int k = 0; k < cv.cfg.n_blocks; k++) {
            BlockHost bh = load_block(cv, k);
            b += verify_block(cv, k, bh);
            if (bh.spec.mixer == 'M') EXPECT(bh.gdp.wqkvg.kind == MatKind::FP8 && bh.gdp.wo.kind == MatKind::FP8 && bh.gdp.wdb.kind == MatKind::BF16);
        }
        EXPECT(b == 0);
        EXPECT(unknown_tensors(cv).empty());
        fflush(stderr);
    }
    // ---- variant: no scale tensor at all -> every linear raw BF16
    {
        Tiny V;
        V.build(101);
        std::string dv = root + "/tl_tiny_v2";
        V.write(dv);
        Checkpoint cv = Checkpoint::open(dv);
        EXPECT(!cv.any_qscale && !cv.gdp_fp8);
        size_t b = 0;
        for (int k = 0; k < cv.cfg.n_blocks; k++) {
            BlockHost bh = load_block(cv, k);
            b += verify_block(cv, k, bh);
            if (bh.spec.ffn == '-') EXPECT(bh.ffn.w1.kind == MatKind::BF16);
            if (bh.spec.mixer == '*') EXPECT(bh.att.wqkv.kind == MatKind::BF16 && bh.att.idx_wq.kind == MatKind::BF16);
        }
        EXPECT(b == 0);
        MtpHost mh2 = load_mtp(cv);
        EXPECT(mh2.lin.kind == MatKind::BF16 && verify_mtp(cv, mh2) == 0);
    }

    // ---- params spellings that must be accepted
    {
        auto cfg_of = [&](const std::string& s) { return ModelConfig::from_params(J(s)); };
        std::string list = "[";
        for (size_t k = 0; k < T.pattern.size(); k++) list += strf("%s\"%s\"", k ? ", " : "", T.pattern[k] == '*' ? "full" : "off");
        list += "]";
        std::string csv;
        for (size_t k = 0; k < T.pattern.size(); k++) csv += strf("%s%s", k ? "," : "", T.pattern[k] == '*' ? "full" : "off");
        std::string key = "\"sharing\": " + list;
        ModelConfig a = cfg_of(replaced(T.params, key, "\"sharing\": \"" + csv + "\""));      // comma-separated string
        ModelConfig b = cfg_of(replaced(T.params, key, "\"sharing\": null"));                  // null
        ModelConfig c = cfg_of(replaced(T.params, key, "\"sharing\": \"full\""));              // one entry, repeated
        ModelConfig d = cfg_of(replaced(T.params, key, "\"sharing\": [\"off\", \"shared\", \"full\", \"full\", \"off\", \"off\"]"));   // tiled 2x: '*' at 3 and 8 -> full
        ModelConfig e = cfg_of(replaced(T.params, key, "\"sharing\": \" off, off ,off,full,off,off,off,off,full,off,off,off\""));     // spaces
        for (const ModelConfig* m : {&a, &b, &c, &d, &e}) EXPECT(m->n_blocks == 7 && m->n_att == 2);
        ModelConfig f = cfg_of(replaced(T.params, "\"router_bias_space\": \"score\"", "\"router_bias_space\": \"logit\""));
        EXPECT(!f.bias_in_score_space);
        ModelConfig g = cfg_of(replaced(T.params, "\"max_seq_len\": 4096", "\"max_seq_len\": 4096, \"max_position_embeddings\": 1048576"));
        EXPECT(g.max_ctx == 1048576);
        std::string no_mtp = T.params;
        size_t m0 = no_mtp.find("\"mtp\":"), m1 = no_mtp.find("\"hybrid_layer_pattern\"");
        no_mtp.erase(m0, m1 - m0);
        ModelConfig h = cfg_of(no_mtp);
        EXPECT(!h.has_mtp && h.mtp_depth == 0);
        ModelConfig i = cfg_of(replaced(T.params, "\"num_shared_experts\": 1", "\"num_shared_experts\": 2"));
        EXPECT(i.shared_hidden == 128);
    }
}

// ====================================================================================================== part 4: fatal paths
struct DieCase {
    int id;
    const char* what;
    const char* expect;   // substring of the fatal message
};
static const DieCase kDieCases[] = {
    {1, "expert tensors not contiguous", "does not directly follow"},
    {2, "FP8 scale that is not a power of two", "is not a positive power of two"},
    {3, "FP8 scale tensor with the wrong shape", "one scale per 32 input columns"},
    {4, "tensor name present in two shards", "appears twice"},
    {5, "tensor byte range beyond the end of its shard", "outside the file"},
    {6, "no params.json and no override", "no params.json"},
    {7, "shard index lists a tensor that no shard has", "listed in the shard index"},
    {8, "routed expert stored as BF16", "expected U8"},
    {9, "missing tensor (o_norm of block 0)", "has no tensor \"attention.o_norm.weight\""},
    {10, "GDP family only partly scaled", "must all carry FP8 scales or none"},
    {11, "latent projections FP8-scaled (gate|down cannot be one BF16 matrix)", "cannot be assembled"},
    {12, "MXFP8 target without its scale", "is an MXFP8 linear but"},
    {13, "more experts than params declare", "declare only 16 experts"},
    {14, "NaN weight in an FP8 tensor", "NaN weight"},
    {15, "read past the end of a shard", "is outside"},
    {16, "load_linear on a non-BF16 tensor", "expected BF16"},
    {17, "read_embedding with an out-of-range token", "out of range"},
    {18, "checkpoint directory does not exist", "is not a directory"},
    {19, "directory without any shard", "no *.safetensors file"},
    {20, "params: ffn_type", "unsupported ffn_type"},
    {21, "params: dsa.sharing not full at a '*' slot", "requires \"full\""},
    {22, "params: num_residuals != 3", "num_residuals"},
    {23, "params: pattern grammar", "hybrid_layer_pattern"},
    {24, "params: router_bias_space", "router_bias_space"},
    {25, "params: n_kv_heads", "n_kv_heads"},
    {26, "params: layer_naming_convention", "layer_naming_convention"},
    {27, "params: shortcut_moe_pos1", "shortcut_moe_pos1"},
    {28, "params: expert_latent_rms_norm", "expert_latent_rms_norm"},
    {29, "params: renorm_strategy", "renorm_strategy"},
    {30, "params: quantization block size", "unsupported quantization"},
    {31, "params: tied_embeddings", "tied_embeddings"},
    {32, "params: gdp.output_gate", "output_gate"},
    {33, "params: mtp.n_layers", "mtp.n_layers"},
    {34, "params: dsa without topk", "dsa with a positive topk"},
    {35, "params: n_layers != len(pattern)", "symbols but n_layers"},
    {36, "params: gdp decay lower_bound", "lower_bound"},
    {37, "params: sharing length does not divide n_layers", "cannot be expanded"},
    {38, "params: PackMxfp4RoutedExperts false", "PackMxfp4RoutedExperts"},
    {39, "params: nope", "unsupported nope"},
    {40, "json: trailing comma in object", "json:"},
    {41, "json: missing comma in array", "json:"},
    {42, "json: unterminated string", "unterminated string"},
    {43, "json: duplicate key", "duplicate object key"},
    {44, "json: leading zero", "leading zero"},
    {45, "json: bad \\u escape", "bad hex digit"},
    {46, "json: trailing garbage", "trailing characters"},
    {47, "json: at() on a missing key", "missing key"},
    {48, "json: as_i64 on a fraction", "integer expected"},
    // ---- added by the review pass
    {49, "block leaf present under both slots of a block", "under both of its slots"},
    {50, "expert tensors all present but physically out of order", "does not directly follow"},
    {51, "expert split across two shards", "does not directly follow"},
    {52, "conv kernel with the wrong shape", "k_conv1d.weight\" has shape"},
    {53, "tensor bytes inconsistent with its shape", "bytes but its shape needs"},
    {54, "FP8 scale stored as U8", "expected F32"},
    {55, "header length beyond the file", "implausible header length"},
    {56, "json: 100000 nested arrays (must not overflow the stack)", "nesting too deep"},
    {57, "make_linear: negative power-of-two scale", "is not a positive power of two"},
    {58, "make_linear: zero scale", "is not a positive power of two"},
    {59, "make_linear: infinite scale", "is not a positive power of two"},
    {60, "make_linear: subnormal power-of-two scale", "is not a positive power of two"},
    {61, "make_linear: NaN scale", "is not a positive power of two"},
    {62, "make_linear: FP8 with a column count that is not a multiple of 32", "not a multiple of 32"},
    {63, "load_block with block == n_blocks", "out of range"},
    {64, "expert_locs with moe_ord == n_moe + 1", "out of range"},
    {65, "json: raw control character inside a string", "control character"},
    {66, "json: lone minus sign", "invalid number"},
    {67, "json: invalid escape", "invalid escape"},
    {68, "json: truncated literal", "invalid literal"},
    {69, "json: empty input", "unexpected end of input"},
    {70, "json: unterminated object", "unterminated object"},
    {71, "params: pattern starting with an FFN symbol", "hybrid_layer_pattern"},
    {72, "params: unknown pattern symbol", "hybrid_layer_pattern"},
    {73, "fp8_encode: E8M0 byte 255", "E8M0 scale byte 255"},
    {74, "read_f32 on a U8 tensor", "neither BF16 nor F32"},
    {75, "load_mtp without an mtp block in the params", "no MTP head"},
    {76, "json: array index out of range", "out of range"},
    {77, "params: two FFN symbols after one mixer", "hybrid_layer_pattern"},
    {78, "json: number with a trailing dot", "digit expected"},
    {79, "expert_locs for the MTP block without an mtp block in the params", "no MTP head"},
    {80, "shape with 2^62 elements and an empty data range (byte count wraps to 0)", "overflowing shape"},
};

// Child side: runs the operation of one case; returning from here means the code did NOT die.
static void run_die_case(int id, const std::string& root) {
    Tiny T;
    std::string dir = root + "/tl_neg";
    auto P = [&](const std::string& from, const std::string& to) {
        T.build(0);
        ModelConfig::from_params(J(replaced(T.params, from, to)));
    };
    switch (id) {
    case 1: T.build(1); T.write(dir); expert_locs(Checkpoint::open(dir), 1); break;
    case 2: T.build(2); T.write(dir); load_block(Checkpoint::open(dir), 0); break;
    case 3: T.build(3); T.write(dir); load_block(Checkpoint::open(dir), 0); break;
    case 4: T.build(4); T.write(dir); Checkpoint::open(dir); break;
    case 5: T.build(5); T.write(dir); Checkpoint::open(dir); break;
    case 6: T.build(0); T.write(dir, false); Checkpoint::open(dir); break;
    case 7: T.build(7); T.write(dir); Checkpoint::open(dir); break;
    case 8: T.build(8); T.write(dir); expert_locs(Checkpoint::open(dir), 1); break;
    case 9: T.build(9); T.write(dir); load_block(Checkpoint::open(dir), 0); break;
    case 10: T.build(10); T.write(dir); Checkpoint::open(dir); break;
    case 11: T.build(11); T.write(dir); load_block(Checkpoint::open(dir), 2); break;
    case 12: T.build(12); T.write(dir); load_block(Checkpoint::open(dir), 2); break;
    case 13: T.build(13); T.write(dir); expert_locs(Checkpoint::open(dir), 1); break;
    case 14: T.build(14); T.write(dir); load_block(Checkpoint::open(dir), 0); break;
    case 15: { T.build(0); T.write(dir); Checkpoint c = Checkpoint::open(dir); u8 b[16]; c.read_bytes(0, c.shard_size(0) - 8, 16, b); break; }
    case 16: T.build(0); T.write(dir); load_linear(Checkpoint::open(dir), "layers.5.experts.0.w1.weight"); break;
    case 17: { T.build(0); T.write(dir); f32 e[96]; read_embedding(Checkpoint::open(dir), 512, e); break; }
    case 18: Checkpoint::open(root + "/tl_does_not_exist"); break;
    case 19: make_dir(root + "/tl_empty"); Checkpoint::open(root + "/tl_empty"); break;
    case 20: P("\"ffn_type\": \"squared_relu\"", "\"ffn_type\": \"relu\""); break;
    case 21: P("\"off\", \"off\", \"off\", \"full\"", "\"off\", \"off\", \"off\", \"shared\""); break;
    case 22: P("\"num_residuals\": 3", "\"num_residuals\": 2"); break;
    case 23: P("M-M*EMEM*EM-", "M-E*MMEM*EM-"); break;
    case 24: P("\"router_bias_space\": \"score\"", "\"router_bias_space\": \"prob\""); break;
    case 25: P("\"n_kv_heads\": 1", "\"n_kv_heads\": 2"); break;
    case 26: P("\"layer_naming_convention\": \"megatron\"", "\"layer_naming_convention\": \"hf\""); break;
    case 27: P("\"shortcut_moe_pos1\": true", "\"shortcut_moe_pos1\": false"); break;
    case 28: P("\"expert_latent_rms_norm\": true", "\"expert_latent_rms_norm\": false"); break;
    case 29: P("\"renorm_strategy\": \"NORMALIZED_SIGMOID\"", "\"renorm_strategy\": \"SOFTMAX\""); break;
    case 30: P("\"block_size_in\": 32", "\"block_size_in\": 16"); break;
    case 31: P("\"tied_embeddings\": false", "\"tied_embeddings\": true"); break;
    case 32: P("\"output_gate\": \"mamba2\"", "\"output_gate\": \"none\""); break;
    case 33: P("\"mtp\": {\"n_layers\": 1", "\"mtp\": {\"n_layers\": 2"); break;
    case 34: P("\"dsa\": {\"topk\": 8, \"n_heads\": 2, \"head_dim\": 32, \"rope_head_dim\"", "\"dsa\": {\"topk\": 0, \"n_heads\": 2, \"head_dim\": 32, \"rope_head_dim\""); break;
    case 35: P("\"n_layers\": 12", "\"n_layers\": 13"); break;
    case 36: P("\"lower_bound\": null", "\"lower_bound\": -5.0"); break;
    case 37: P("\"off\", \"off\", \"off\", \"full\", ", "\"off\", \"off\", \"full\", "); break;
    case 38: P("\"PackMxfp4RoutedExperts\": true", "\"PackMxfp4RoutedExperts\": false"); break;
    case 39: P("\"max_seq_len\": 4096, \"nope\": \"nope\"", "\"max_seq_len\": 4096, \"nope\": \"rope\""); break;
    case 40: J("{\"a\": 1,}"); break;
    case 41: J("[1 2]"); break;
    case 42: J("{\"a\": \"abc}"); break;
    case 43: J("{\"a\": 1, \"b\": 2, \"a\": 3}"); break;
    case 44: J("[01]"); break;
    case 45: J("\"\\ud83d\\u00zz\""); break;
    case 46: J("{} x"); break;
    case 47: J("{\"a\": 1}").at("b"); break;
    case 48: J("1.5").as_i64(); break;
    // ---- added by the review pass
    case 49: T.build(103); T.write(dir); load_block(Checkpoint::open(dir), 2); break;
    case 50: T.build(104); T.write(dir); expert_locs(Checkpoint::open(dir), 1); break;
    case 51: T.build(105); T.write(dir); expert_locs(Checkpoint::open(dir), 1); break;
    case 52: T.build(106); T.write(dir); load_block(Checkpoint::open(dir), 0); break;
    case 53: T.build(107); T.write(dir); Checkpoint::open(dir); break;
    case 54: T.build(108); T.write(dir); load_block(Checkpoint::open(dir), 0); break;
    case 55: T.build(109); T.write(dir); Checkpoint::open(dir); break;
    case 56: J(std::string(100000, '[')); break;
    case 57: case 58: case 59: case 60: case 61: {
        std::vector<u16> w(64, f32_to_bf16(0.25f));
        f32 bad = id == 57 ? -0.25f : id == 58 ? 0.0f : id == 59 ? HUGE_VALF : id == 60 ? std::ldexp(1.0f, -130) : bits_f32(0x7FC00000u);
        f32 sc[2] = {0.25f, bad};
        make_linear(w.data(), sc, 1, 64, "review");
        break;
    }
    case 62: { std::vector<u16> w(48, 0); f32 sc[2] = {0.25f, 0.25f}; make_linear(w.data(), sc, 1, 48, "review"); break; }
    case 63: T.build(0); T.write(dir); load_block(Checkpoint::open(dir), 7); break;
    case 64: T.build(0); T.write(dir); expert_locs(Checkpoint::open(dir), 4); break;
    case 65: J("\"a\tb\""); break;
    case 66: J("[-]"); break;
    case 67: J("\"\\x\""); break;
    case 68: J("[tru]"); break;
    case 69: J(""); break;
    case 70: J("{\"a\":1"); break;
    case 71: P("M-M*EMEM*EM-", "-MM*EMEM*EMM"); break;
    case 72: P("M-M*EMEM*EM-", "M-M*EMXM*EM-"); break;
    case 73: { std::vector<u16> w(32, 0); u8 sb = 255, out[32]; fp8_encode(w.data(), &sb, 1, 32, out); break; }
    case 74: T.build(0); T.write(dir); Checkpoint::open(dir).read_f32("layers.5.experts.0.w1.weight"); break;
    case 75: case 79: {
        T.build(0);
        size_t m0 = T.params.find("\"mtp\":"), m1 = T.params.find("\"hybrid_layer_pattern\"");
        T.params.erase(m0, m1 - m0);
        T.write(dir);
        Checkpoint c = Checkpoint::open(dir);
        if (id == 75) load_mtp(c);
        else expert_locs(c, c.cfg.n_moe);
        break;
    }
    case 76: J("[1, 2]").at(2); break;
    case 77: P("M-M*EMEM*EM-", "M-M*EME-*EMM"); break;
    case 78: J("[2.]"); break;
    case 80: T.build(111); T.write(dir); Checkpoint::open(dir).read_f32("zz_bogus.weight"); break;
    default: die("test: unknown die case %d", id);
    }
}

static bool spawn_die_case(const std::string& exe, int id, const std::string& root, std::string& err_text, DWORD& code) {
    std::string out_path = root + "/tl_child.txt";
    SECURITY_ATTRIBUTES sa;
    memset(&sa, 0, sizeof sa);
    sa.nLength = sizeof sa;
    sa.bInheritHandle = TRUE;
    HANDLE hf = CreateFileW(widen_path(out_path).c_str(), GENERIC_WRITE, FILE_SHARE_READ, &sa, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hf == INVALID_HANDLE_VALUE) return false;
    std::wstring cmd = L"\"" + widen_path(exe) + L"\" --die " + std::to_wstring(id);
    STARTUPINFOW si;
    memset(&si, 0, sizeof si);
    si.cb = sizeof si;
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = nullptr;
    si.hStdOutput = hf;
    si.hStdError = hf;
    PROCESS_INFORMATION pi;
    memset(&pi, 0, sizeof pi);
    std::vector<wchar_t> cl(cmd.begin(), cmd.end());
    cl.push_back(0);
    BOOL ok = CreateProcessW(nullptr, cl.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
    CloseHandle(hf);
    if (!ok) return false;
    WaitForSingleObject(pi.hProcess, 120000);
    code = 999;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    std::vector<char> buf;
    read_file(out_path, buf);
    err_text.assign(buf.begin(), buf.end());
    remove_file(out_path);
    return true;
}

static void test_fatal(const std::string& exe, const std::string& root) {
    section("part 4: fatal-error paths (child processes)");
    int ok = 0, n = 0;
    for (const DieCase& dc : kDieCases) {
        n++;
        std::string text;
        DWORD code = 0;
        if (!spawn_die_case(exe, dc.id, root, text, code)) { printf("FAIL case %d: cannot start the child process\n", dc.id); fails++; continue; }
        bool good = code == 1 && text.find("fatal: ") != std::string::npos && text.find(dc.expect) != std::string::npos;
        if (good) ok++;
        else {
            printf("FAIL case %d (%s): exit code %lu, expected message containing \"%s\", output: %s\n", dc.id, dc.what, code, dc.expect, text.c_str());
            fails++;
        }
    }
    // show two representative messages
    for (int id : {1, 21}) {
        std::string text;
        DWORD code = 0;
        spawn_die_case(exe, id, root, text, code);
        while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) text.pop_back();
        printf("  example (case %d): %s\n", id, text.c_str());
    }
    printf("fatal paths: %d / %d died with the expected message\n", ok, n);
}

// ====================================================================================================== part 5: real checkpoint
// tools/inspect_st.py's name -> pattern function
static std::string inv_pattern(const std::string& name) {
    std::string p = name;
    auto digits_after = [](const std::string& s, size_t pos) { size_t k = pos; while (k < s.size() && s[k] >= '0' && s[k] <= '9') k++; return k; };
    if (p.compare(0, 7, "layers.") == 0) {
        size_t e = digits_after(p, 7);
        if (e > 7 && e < p.size() && p[e] == '.') p = "layers.<i>." + p.substr(e + 1);
    }
    if (p.compare(0, 11, "mtp_layers.") == 0) {
        size_t e = digits_after(p, 11);
        if (e > 11 && e < p.size() && p[e] == '.') p = "mtp_layers.<i>." + p.substr(e + 1);
    }
    {
        size_t k = p.find(".experts.");
        if (k != std::string::npos) {
            size_t e = digits_after(p, k + 9);
            if (e > k + 9 && e < p.size() && p[e] == '.') p = p.substr(0, k) + ".experts.<e>." + p.substr(e + 1);
        }
    }
    if (p.compare(0, 6, "vision") == 0 || p.compare(0, 3, "mm_") == 0) {
        std::string out;
        size_t i = 0;
        while (i < p.size()) {
            bool done = false;
            for (const char* w : {"transformer.", "layers."}) {
                size_t wl = strlen(w);
                if (p.compare(i, wl, w) == 0) {
                    size_t j = i + wl;
                    if (p.compare(j, 7, "layers.") == 0) j += 7;
                    size_t e = digits_after(p, j);
                    if (e > j && e < p.size() && p[e] == '.') {
                        out += std::string(w, wl - 1) + ".<n>.";
                        i = e + 1;
                        done = true;
                        break;
                    }
                }
            }
            if (!done) out.push_back(p[i++]);
        }
        p = out;
    }
    return p;
}

struct Agg {
    i64 count = 0;
    u64 bytes = 0;
    std::map<std::string, i64> dtypes;
    std::map<std::string, i64> shapes;
    std::set<int> idx;
};

static std::string trim(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n");
    return a == std::string::npos ? "" : s.substr(a, b - a + 1);
}
static std::vector<std::string> split_on(const std::string& s, const std::string& sep) {
    std::vector<std::string> out;
    size_t a = 0;
    while (true) {
        size_t k = s.find(sep, a);
        out.push_back(s.substr(a, k == std::string::npos ? std::string::npos : k - a));
        if (k == std::string::npos) break;
        a = k + sep.size();
    }
    return out;
}
static std::vector<int> ints_in(const std::string& s) {
    std::vector<int> v;
    size_t k = 0;
    while (k < s.size()) {
        if (s[k] >= '0' && s[k] <= '9') {
            int x = 0;
            while (k < s.size() && s[k] >= '0' && s[k] <= '9') x = x * 10 + (s[k++] - '0');
            v.push_back(x);
        } else k++;
    }
    return v;
}

// Re-derives the facts of docs/ckpt_inventory.txt from the opened checkpoint and compares them with the file.
static void check_inventory(const Checkpoint& ck, const std::string& inv_path) {
    std::vector<char> buf;
    if (!read_file(inv_path, buf)) { printf("FAIL: cannot read %s\n", inv_path.c_str()); fails++; return; }
    std::vector<std::string> lines = split_on(std::string(buf.begin(), buf.end()), "\n");
    // ours
    std::map<std::string, Agg> agg;
    std::set<int> present;
    std::map<std::string, i64> dcount;
    std::map<std::string, u64> dbytes;
    i64 n_weight_scale = 0, n_qscale = 0;
    for (const TensorInfo& t : ck.tensors()) {
        Agg& a = agg[inv_pattern(t.name)];
        a.count++;
        a.bytes += t.nbytes;
        a.dtypes[dtype_name(t.dtype)]++;
        std::string sh = "[";
        for (size_t k = 0; k < t.shape.size(); k++) sh += strf(k ? ", %lld" : "%lld", (long long)t.shape[k]);
        a.shapes[sh + "]"]++;
        if (t.name.compare(0, 7, "layers.") == 0) {
            int li = atoi(t.name.c_str() + 7);
            a.idx.insert(li);
            present.insert(li);
        }
        dcount[dtype_name(t.dtype)]++;
        dbytes[dtype_name(t.dtype)] += t.nbytes;
        if (t.name.size() > 13 && t.name.compare(t.name.size() - 13, 13, ".weight_scale") == 0) n_weight_scale++;
        if (t.name.size() > 14 && t.name.compare(t.name.size() - 14, 14, ".qscale_weight") == 0) n_qscale++;
    }
    // theirs
    int n_pat = 0, bad = 0;
    bool in_table = false, saw_total = false, saw_empty = false, saw_hist = false, saw_comp = false;
    std::set<std::string> seen;
    for (const std::string& raw : lines) {
        std::string line = trim(raw);
        if (line.compare(0, 9, "tensors: ") == 0) {
            saw_total = true;
            if (atoll(line.c_str() + 9) != (long long)ck.tensors().size()) { printf("  inventory: tensor count %s vs %zu\n", line.c_str() + 9, ck.tensors().size()); bad++; }
        }
        if (line.compare(0, 16, "dtype histogram ") == 0) {
            saw_hist = true;
            std::string mine = strf("dtype histogram (count, GB): BF16: %lld / %.3f, F32: %lld / %.3f, U8: %lld / %.3f", (long long)dcount["BF16"], (double)dbytes["BF16"] / 1e9,
                                    (long long)dcount["F32"], (double)dbytes["F32"] / 1e9, (long long)dcount["U8"], (double)dbytes["U8"] / 1e9);
            if (mine != line) { printf("  inventory: histogram differs:\n    file: %s\n    code: %s\n", line.c_str(), mine.c_str()); bad++; }
        }
        if (line.compare(0, 31, "layer indices with NO tensors: ") == 0) {
            saw_empty = true;
            std::vector<int> want = ints_in(line.substr(31)), got;
            for (int i = 0; i < ck.cfg.n_slots; i++)
                if (!present.count(i)) got.push_back(i);
            std::vector<int> e_slots;
            for (int i = 0; i < ck.cfg.n_slots; i++)
                if (ck.cfg.pattern[(size_t)i] == 'E') e_slots.push_back(i);
            if (want != got || got != e_slots) { printf("  inventory: empty layer indices differ (or are not exactly the E slots)\n"); bad++; }
            else printf("empty slot indices = the %zu 'E' slots: ok\n", got.size());
        }
        if (line.compare(0, 23, "other companion kinds: ") == 0) {
            saw_comp = true;
            std::vector<int> v = ints_in(line.substr(line.find('{')));
            // Counter({'weight_scale': 29696, 'qscale_weight': 112})
            if (v.size() != 2 || v[0] != n_weight_scale || v[1] != n_qscale) { printf("  inventory: companion counts differ (%lld weight_scale, %lld qscale_weight)\n", (long long)n_weight_scale, (long long)n_qscale); bad++; }
        }
        if (line.compare(0, 33, "=== pattern-aggregated inventory ") == 0) { in_table = true; continue; }
        if (in_table && line.empty()) { in_table = false; continue; }
        if (!in_table) continue;
        std::vector<std::string> f = split_on(line, " | ");
        if (f.size() < 5) { printf("  inventory: cannot parse line: %s\n", line.c_str()); bad++; continue; }
        n_pat++;
        seen.insert(f[0]);
        auto it = agg.find(f[0]);
        if (it == agg.end()) { printf("  inventory: pattern %s not found in the checkpoint\n", f[0].c_str()); bad++; continue; }
        const Agg& a = it->second;
        bool ok = atoll(f[1].c_str()) == a.count && strf("%.4f", (double)a.bytes / 1e9) == f[2];
        // dtypes: {'BF16': 32, 'F32': 8}
        {
            std::map<std::string, i64> want;
            for (const std::string& part : split_on(f[3].substr(1, f[3].size() - 2), ", ")) {
                std::vector<std::string> kv = split_on(part, ": ");
                if (kv.size() == 2) want[kv[0].substr(1, kv[0].size() - 2)] = atoll(kv[1].c_str());
            }
            if (want != a.dtypes) ok = false;
        }
        // shapes: [9216, 3072]x32, [256, 3072]x8
        {
            std::map<std::string, i64> want;
            size_t k = 0;
            const std::string& s = f[4];
            while (k < s.size()) {
                size_t rb = s.find("]x", k);
                if (rb == std::string::npos) break;
                std::string shape = s.substr(k, rb + 1 - k);
                size_t e = rb + 2;
                i64 cnt = 0;
                while (e < s.size() && s[e] >= '0' && s[e] <= '9') cnt = cnt * 10 + (s[e++] - '0');
                want[shape] = cnt;
                k = e + 2;      // skip ", "
            }
            if (want != a.shapes) ok = false;
        }
        if (f.size() >= 6) {
            std::vector<int> v = ints_in(f[5].substr(f[5].find(':')));
            if (std::set<int>(v.begin(), v.end()) != a.idx) ok = false;
        } else if (!a.idx.empty()) ok = false;
        if (!ok) { printf("  inventory: mismatch for pattern %s\n", f[0].c_str()); bad++; }
    }
    for (const auto& kv : agg)
        if (!seen.count(kv.first)) { printf("  inventory: checkpoint pattern %s is not in the inventory\n", kv.first.c_str()); bad++; }
    if (!saw_total || !saw_empty || !saw_hist || !saw_comp || n_pat == 0) { printf("  inventory: expected lines not found in %s\n", inv_path.c_str()); bad++; }
    printf("inventory re-check: %d patterns compared (count, GB, dtypes, shapes, layer indices), %zu tensors, %lld weight_scale + %lld qscale_weight companions: %s\n",
           n_pat, ck.tensors().size(), (long long)n_weight_scale, (long long)n_qscale, bad ? "FAIL" : "ok");
    EXPECT(bad == 0);
}

static double mat_mb(const HostMat& m) { return (double)(m.w.size() + m.s.size()) / 1048576.0; }
static double block_mb(const BlockHost& b) {
    return mat_mb(b.gdp.wqkvg) + mat_mb(b.gdp.wdb) + mat_mb(b.gdp.wo) + mat_mb(b.att.wqkv) + mat_mb(b.att.wo) + mat_mb(b.att.idx_wq) + mat_mb(b.att.idx_wkw) +
           mat_mb(b.ffn.w1) + mat_mb(b.ffn.w2) + mat_mb(b.moe.gate_down) + mat_mb(b.moe.up) + mat_mb(b.moe.sw1) + mat_mb(b.moe.sw2);
}
static const char* kind_str(const BlockSpec& s) {
    if (s.mixer == 'M') return s.ffn == '-' ? "M-" : s.ffn == 'E' ? "ME" : "M";
    return s.ffn == '-' ? "*-" : s.ffn == 'E' ? "*E" : "*";
}
static const char* mk(const HostMat& m) { return m.kind == MatKind::FP8 ? "FP8" : "BF16"; }

static void test_real(const std::string& ckpt_dir, const std::string& nc_root) {
    section("part 5: REAL checkpoint");
    printf("checkpoint: %s\n", ckpt_dir.c_str());
    std::string params_path = nc_root + "/assets/params.nano.json";
    Timer t;
    Checkpoint ck = Checkpoint::open(ckpt_dir, params_path);
    double open_ms = t.ms();
    const ModelConfig& c = ck.cfg;
    u64 hdr_bytes = 0;
    for (int s = 0; s < ck.n_shards(); s++) {
        u8 lb[8];
        ck.read_bytes(s, 0, 8, lb);
        u64 hl;
        memcpy(&hl, lb, 8);
        hdr_bytes += hl;
    }
    printf("open: %.1f ms (%d shards, %.2f MB of JSON headers + 5.2 MB shard index, %zu tensors); params from %s\n", open_ms, ck.n_shards(),
           (double)hdr_bytes / 1048576.0, ck.tensors().size(), file_exists(ckpt_dir + "/params.json") ? "the checkpoint directory" : "assets/params.nano.json (override)");
    {   // JSON speed on the largest real header alone
        const TensorInfo* any = nullptr;
        for (const TensorInfo& ti : ck.tensors())
            if (ti.shard == 1) { any = &ti; break; }
        u8 lb[8];
        ck.read_bytes(1, 0, 8, lb);
        u64 hl;
        memcpy(&hl, lb, 8);
        std::vector<char> hb((size_t)hl);
        ck.read_bytes(1, 8, hl, hb.data());
        Timer tj;
        Json h = Json::parse(hb.data(), hb.size());
        printf("json: real header of shard 2 (%.2f MB, %zu entries) parsed in %.1f ms\n", (double)hl / 1048576.0, h.size(), tj.ms());
        EXPECT(any && h.find(any->name) != nullptr);
    }
    EXPECT_EQ(ck.n_shards(), 4);

    // ---- config
    EXPECT(c.dim == 3072 && c.vocab == 262144 && c.n_slots == 72 && c.n_blocks == 40 && c.n_streams == 3);
    EXPECT(c.norm_eps == 1e-5f && c.max_forget == 0.1f && c.act_clamp == 16.0f);
    EXPECT(c.ffn_hidden == 12288);
    EXPECT(c.gdp_heads == 24 && c.gdp_dk == 128 && c.gdp_dv == 64 && c.gdp_r == 3 && c.gdp_conv == 4);
    EXPECT(c.gdp_qdim() == 3072 && c.gdp_kdim() == 9216 && c.gdp_vdim() == 4608 && c.gdp_odim() == 1536 && c.gdp_channels() == 16896);
    EXPECT(c.att_heads == 16 && c.att_head_dim == 256 && c.att_qdim() == 4096);
    EXPECT(c.idx_heads == 4 && c.idx_dim == 128 && c.idx_topk == 2048 && c.idx_eps == 1e-6f && c.idx_qdim() == 512);
    EXPECT(c.n_experts == 512 && c.top_k == 10 && c.latent == 768 && c.exp_hidden == 4096 && c.shared_hidden == 4096);
    EXPECT(c.routed_scale == 3.16f && c.bias_in_score_space && c.has_mtp && c.mtp_depth == 3);
    EXPECT(c.n_gdp == 32 && c.n_att == 8 && c.n_moe == 28 && c.n_dense == 4 && c.max_ctx == 1048576);
    EXPECT_EQ(expert_bytes(c), (size_t)3342336);
    printf("config: dim %d vocab %d slots %d blocks %d | GDP %dx(dk %d, dv %d) R %d conv %d | att %dx%d | idx %dx%d topk %d | MoE %d top-%d latent %d hidden %d "
           "shared %d scale %.2f bias %s | ffn %d | eps %g clamp %g max_forget %g | mtp %s depth %d | max_ctx %lld\n",
           c.dim, c.vocab, c.n_slots, c.n_blocks, c.gdp_heads, c.gdp_dk, c.gdp_dv, c.gdp_r, c.gdp_conv, c.att_heads, c.att_head_dim, c.idx_heads, c.idx_dim,
           c.idx_topk, c.n_experts, c.top_k, c.latent, c.exp_hidden, c.shared_hidden, (double)c.routed_scale, c.bias_in_score_space ? "score" : "logit",
           c.ffn_hidden, (double)c.norm_eps, (double)c.act_clamp, (double)c.max_forget, c.has_mtp ? "yes" : "no", c.mtp_depth, (long long)c.max_ctx);
    // block table (spec 02 §1.2)
    static const char* want_kind[40] = {"M-", "M-", "M",  "*E", "ME", "ME", "M",  "*E", "ME", "ME", "ME", "M",  "*E", "ME", "ME", "ME", "M",  "*E", "ME", "ME",
                                        "ME", "M",  "*E", "ME", "ME", "ME", "M",  "*E", "ME", "ME", "ME", "M",  "*E", "ME", "ME", "M",  "*E", "ME", "M-", "M-"};
    static const int want_mix[40] = {0,  2,  4,  5,  7,  9,  11, 12, 14, 16, 18, 20, 21, 23, 25, 27, 29, 30, 32, 34,
                                     36, 38, 39, 41, 43, 45, 47, 48, 50, 52, 54, 56, 57, 59, 61, 63, 64, 66, 68, 70};
    printf("block table (block: kind mixer_slot/ffn_slot gdp/att/moe ordinal):\n");
    int go = 0, ao = 0, mo = 0;
    for (int b = 0; b < c.n_blocks && b < 40; b++) {
        const BlockSpec& s = c.blocks[(size_t)b];
        printf("  %2d: %-2s %2d/%-2d g%-2d a%-2d m%-2d%s", b, kind_str(s), s.mixer_slot, s.ffn_slot, s.gdp_ord, s.att_ord, s.moe_ord, (b % 4 == 3) ? "\n" : "   ");
        EXPECT(std::string(kind_str(s)) == want_kind[b] && s.mixer_slot == want_mix[b]);
        EXPECT(s.ffn_slot == (s.ffn ? s.mixer_slot + 1 : -1));
        EXPECT(s.gdp_ord == (s.mixer == 'M' ? go : -1) && s.att_ord == (s.mixer == '*' ? ao : -1) && s.moe_ord == (s.ffn == 'E' ? mo : -1));
        if (s.mixer == 'M') go++; else ao++;
        if (s.ffn == 'E') mo++;
        EXPECT(c.block_of_slot[(size_t)s.mixer_slot] == b && (s.ffn_slot < 0 || c.block_of_slot[(size_t)s.ffn_slot] == b));
    }

    // ---- inventory facts
    EXPECT(!ck.gdp_fp8 && !ck.latent_fp8 && !ck.mtp_latent_fp8 && ck.any_qscale);
    printf("scale families: gdp_fp8=%d latent_fp8=%d mtp_latent_fp8=%d any_qscale=%d (GDP mixers and latent projections are raw BF16)\n", ck.gdp_fp8, ck.latent_fp8,
           ck.mtp_latent_fp8, ck.any_qscale);
    check_inventory(ck, nc_root + "/docs/ckpt_inventory.txt");
    {
        Timer ta;
        std::vector<std::string> unk = unknown_tensors(ck);
        printf("name audit: %zu tensors the engine does not know (%.1f ms)\n", unk.size(), ta.ms());
        for (size_t k = 0; k < unk.size() && k < 10; k++) printf("  unknown: %s\n", unk[k].c_str());
        EXPECT(unk.empty());
    }
    // every MoE tensor under the mixer slot, nothing under the E slot
    for (int b = 0; b < c.n_blocks; b++) {
        const BlockSpec& s = c.blocks[(size_t)b];
        if (s.ffn != 'E') continue;
        EXPECT(ck.block_name(b, "ffn_norm.weight") == ck.slot_name(s.mixer_slot, "ffn_norm.weight"));
        EXPECT(ck.block_name(b, "gate.weight") == ck.slot_name(s.mixer_slot, "gate.weight"));
    }

    // ---- one block of each kind: load (timed twice), shapes, full comparison against raw reads + scalar formulas
    struct Pick { int block; const char* kind; };
    for (Pick pk : {Pick{0, "M-"}, Pick{2, "M"}, Pick{3, "*E"}, Pick{4, "ME"}}) {
        EXPECT(std::string(kind_str(c.blocks[(size_t)pk.block])) == pk.kind);
        Timer tb;
        BlockHost b = load_block(ck, pk.block);
        double ms1 = tb.ms();
        double mb = block_mb(b);
        { BlockHost again = load_block(ck, pk.block); (void)again; }
        tb.reset();
        BlockHost b2 = load_block(ck, pk.block);
        double ms2 = tb.ms();
        EXPECT(b2.gdp.wqkvg.w == b.gdp.wqkvg.w && b2.att.wqkv.w == b.att.wqkv.w && b2.ffn.w1.w == b.ffn.w1.w && b2.moe.sw1.w == b.moe.sw1.w);
        b2 = BlockHost{};
        printf("load_block(%d) \"%s\": %.0f ms first call, %.0f ms repeated (%.0f MB of engine tensors, %.2f GB/s)\n", pk.block, pk.kind, ms1, ms2, mb, mb / 1024.0 / (ms2 / 1e3));
        EXPECT(ms2 < 1000.0);
        if (b.spec.mixer == 'M') {
            EXPECT(b.gdp.wqkvg.kind == MatKind::BF16 && b.gdp.wqkvg.rows == 18432 && b.gdp.wqkvg.cols == 3072);
            EXPECT(b.gdp.wdb.kind == MatKind::BF16 && b.gdp.wdb.rows == 96 && b.gdp.wdb.cols == 3072);
            EXPECT(b.gdp.wo.kind == MatKind::BF16 && b.gdp.wo.rows == 3072 && b.gdp.wo.cols == 1536);
            EXPECT(b.gdp.conv.size() == 16896u * 4 && b.gdp.negA.size() == 24 && b.gdp.dt_bias.size() == 24 && b.gdp.onorm.size() == 1536);
            printf("    GDP: wqkvg %s [%d, %d], wdb %s [%d, %d], wo %s [%d, %d], conv [%zu][4]; negA[0..2] = %.4f %.4f %.4f, dt_bias[0..2] = %.4f %.4f %.4f\n", mk(b.gdp.wqkvg),
                   b.gdp.wqkvg.rows, b.gdp.wqkvg.cols, mk(b.gdp.wdb), b.gdp.wdb.rows, b.gdp.wdb.cols, mk(b.gdp.wo), b.gdp.wo.rows, b.gdp.wo.cols, b.gdp.conv.size() / 4,
                   b.gdp.negA[0], b.gdp.negA[1], b.gdp.negA[2], b.gdp.dt_bias[0], b.gdp.dt_bias[1], b.gdp.dt_bias[2]);
        } else {
            EXPECT(b.att.wqkv.kind == MatKind::FP8 && b.att.wqkv.rows == 4608 && b.att.wqkv.cols == 3072);
            EXPECT(b.att.wo.kind == MatKind::FP8 && b.att.wo.rows == 3072 && b.att.wo.cols == 4096);
            EXPECT(b.att.idx_wq.kind == MatKind::FP8 && b.att.idx_wq.rows == 512 && b.att.idx_wq.cols == 3072);
            EXPECT(b.att.idx_wkw.kind == MatKind::BF16 && b.att.idx_wkw.rows == 132 && b.att.idx_wkw.cols == 3072);
            EXPECT(b.att.qn_w.size() == 3072 && b.att.qn_b.size() == 3072 && b.att.kn_w.size() == 128 && b.att.kn_b.size() == 128);
            printf("    attention: wqkv %s [%d, %d], wo %s [%d, %d], idx_wq %s [%d, %d], idx_wkw %s [%d, %d]\n", mk(b.att.wqkv), b.att.wqkv.rows, b.att.wqkv.cols, mk(b.att.wo),
                   b.att.wo.rows, b.att.wo.cols, mk(b.att.idx_wq), b.att.idx_wq.rows, b.att.idx_wq.cols, mk(b.att.idx_wkw), b.att.idx_wkw.rows, b.att.idx_wkw.cols);
        }
        if (b.spec.ffn == '-') {
            EXPECT(b.ffn.w1.kind == MatKind::FP8 && b.ffn.w1.rows == 12288 && b.ffn.w1.cols == 3072 && b.ffn.w1.s.size() == 12288u * 96);
            EXPECT(b.ffn.w2.kind == MatKind::FP8 && b.ffn.w2.rows == 3072 && b.ffn.w2.cols == 12288 && b.ffn.w2.s.size() == 3072u * 384);
            printf("    dense FFN: w1 %s [%d, %d], w2 %s [%d, %d]\n", mk(b.ffn.w1), b.ffn.w1.rows, b.ffn.w1.cols, mk(b.ffn.w2), b.ffn.w2.rows, b.ffn.w2.cols);
        }
        if (b.spec.ffn == 'E') {
            EXPECT(b.moe.gate_down.kind == MatKind::BF16 && b.moe.gate_down.rows == 1280 && b.moe.gate_down.cols == 3072);
            EXPECT(b.moe.up.kind == MatKind::BF16 && b.moe.up.rows == 3072 && b.moe.up.cols == 768);
            EXPECT(b.moe.sw1.kind == MatKind::FP8 && b.moe.sw1.rows == 4096 && b.moe.sw1.cols == 3072);
            EXPECT(b.moe.sw2.kind == MatKind::FP8 && b.moe.sw2.rows == 3072 && b.moe.sw2.cols == 4096);
            EXPECT(b.moe.rbias.size() == 512 && b.moe.lnorm.size() == 768 && b.g_sc.size() == 3072);
            f32 bmin = 1e30f, bmax = -1e30f;
            for (f32 v : b.moe.rbias) { bmin = std::min(bmin, v); bmax = std::max(bmax, v); }
            printf("    MoE: gate_down %s [%d, %d], up %s [%d, %d], sw1 %s [%d, %d], sw2 %s [%d, %d]; router_biases in [%.4f, %.4f]; r_sc = %.4f %.4f %.4f\n", mk(b.moe.gate_down),
                   b.moe.gate_down.rows, b.moe.gate_down.cols, mk(b.moe.up), b.moe.up.rows, b.moe.up.cols, mk(b.moe.sw1), b.moe.sw1.rows, b.moe.sw1.cols, mk(b.moe.sw2),
                   b.moe.sw2.rows, b.moe.sw2.cols, bmin, bmax, b.r_sc[0], b.r_sc[1], b.r_sc[2]);
        }
        EXPECT(b.g_mix.size() == 3072 && (b.spec.ffn ? b.g_ffn.size() == 3072 : b.g_ffn.empty()));
        printf("    c_mix: r = %.4f %.4f %.4f  w = %.4f %.4f %.4f  rho = %.5f %.5f %.5f", b.c_mix.r[0], b.c_mix.r[1], b.c_mix.r[2], b.c_mix.w[0], b.c_mix.w[1], b.c_mix.w[2],
               b.c_mix.rho[0], b.c_mix.rho[1], b.c_mix.rho[2]);
        if (b.spec.ffn)
            printf(" | c_ffn: r = %.4f %.4f %.4f  w = %.4f %.4f %.4f  rho = %.5f %.5f %.5f", b.c_ffn.r[0], b.c_ffn.r[1], b.c_ffn.r[2], b.c_ffn.w[0], b.c_ffn.w[1], b.c_ffn.w[2],
                   b.c_ffn.rho[0], b.c_ffn.rho[1], b.c_ffn.rho[2]);
        printf("\n");
        Timer tv;
        size_t vb = verify_block(ck, pk.block, b);
        printf("    full comparison against raw tensor reads + scalar spec formulas: %s (%.1f s)\n", vb ? "FAIL" : "ok", tv.sec());
        EXPECT(vb == 0);
        for (f32 v : b.g_mix) if (!(v == v) || std::fabs(v) > 1e4f) { EXPECT(!"g_mix not finite"); break; }
    }
    printf("peak working set so far: %.0f MB\n", peak_ws_mb());

    // ---- FP8 sanity on real MXFP8 tensors
    for (const char* wname : {"layers.5.attention.wq.weight", "layers.1.ffn.ffn.w1.weight", "layers.5.shared_experts.w2.weight", "mtp_linear.weight"}) {
        Timer tl;
        HostMat m = load_linear(ck, wname);
        double ms = tl.ms();
        EXPECT(m.kind == MatKind::FP8);
        const TensorInfo& ti = ck.get(wname);
        std::vector<u16> raw((size_t)ti.numel());
        ck.read(ti, raw.data());
        size_t n = raw.size(), on_grid = 0, nan = 0, sat = 0, zero_w = 0, code_mis = 0, clamped = 0, to_zero = 0, top_blocks = 0;
        double max_rel = 0.0, sum_rel = 0.0;
        size_t n_rel = 0;
        int smin = 255, smax = 0;
        for (u8 sb : m.s) { smin = std::min(smin, (int)sb); smax = std::max(smax, (int)sb); }
        size_t nb = (size_t)m.cols / 32;
        for (size_t r = 0; r < (size_t)m.rows; r++)
            for (size_t b = 0; b < nb; b++) {      // is the scale the smallest power of two with block amax / s <= 448 ?
                f32 s = e8m0_to_f32(m.s[r * nb + b]), amax = 0.0f;
                for (size_t j = 0; j < 32; j++) amax = std::max(amax, std::fabs(bf16_to_f32(raw[r * (size_t)m.cols + b * 32 + j])));
                if (amax / s > 224.0f && amax / s <= 448.0f) top_blocks++;
            }
        for (size_t r = 0; r < (size_t)m.rows; r++)
            for (size_t col = 0; col < (size_t)m.cols; col++) {
                size_t k = r * (size_t)m.cols + col;
                u8 code = m.w[k];
                f32 s = e8m0_to_f32(m.s[r * nb + col / 32]);
                f32 w = bf16_to_f32(raw[k]);
                if (code != f32_to_e4m3(w / s)) code_mis++;
                if ((code & 0x7F) == 0x7F) nan++;
                if ((code & 0x7F) == 0x7E) sat++;
                if (std::fabs(w / s) > 448.0f) clamped++;
                if ((code & 0x7F) == 0 && w != 0.0f) to_zero++;
                f32 weff = e4m3_to_f32(code) * s;
                if (weff == w) on_grid++;
                if (w == 0.0f) zero_w++;
                else {
                    double rel = std::fabs((double)weff - (double)w) / std::fabs((double)w);
                    max_rel = std::max(max_rel, rel);
                    sum_rel += rel;
                    n_rel++;
                }
            }
        printf("FP8 %s [%d, %d]: load_linear %.0f ms; %.4f%% of weights already exactly on the grid, max rel diff %.4g, mean rel diff %.3g, "
               "%zu codes at +-448 of which %zu clamped (|W/s| > 448), %zu non-zero weights rounded to 0, %zu NaN codes, %zu zero weights, "
               "%.3f%% of blocks have amax/s in (224, 448], scale bytes %d..%d (2^%d..2^%d), fast-vs-scalar mismatches %zu\n",
               wname, m.rows, m.cols, ms, 100.0 * (double)on_grid / (double)n, max_rel, n_rel ? sum_rel / (double)n_rel : 0.0, sat, clamped, to_zero, nan,
               zero_w, 100.0 * (double)top_blocks / (double)(m.s.size()), smin, smax, smin - 127, smax - 127, code_mis);
        EXPECT(nan == 0 && code_mis == 0);
    }

    // ---- expert locations: all 29 x 512
    {
        Timer te;
        std::vector<std::vector<ExpertLoc>> all;
        for (int o = 0; o <= c.n_moe; o++) all.push_back(expert_locs(ck, o));
        double ms = te.ms();
        size_t eb = expert_bytes(c), n = 0, bad = 0;
        std::vector<i64> per_shard((size_t)ck.n_shards(), 0);
        std::set<std::pair<int, u64>> uniq;
        for (const auto& v : all) {
            EXPECT(v.size() == 512);
            for (const ExpertLoc& l : v) {
                n++;
                if (l.shard < 0 || l.shard >= ck.n_shards() || l.offset + eb > ck.shard_size(l.shard)) { bad++; continue; }
                per_shard[(size_t)l.shard]++;
                uniq.insert({l.shard, l.offset});
            }
        }
        EXPECT(bad == 0 && n == 29u * 512u && uniq.size() == n);
        // overlap check: sorted starts within a shard must be at least expert_bytes apart
        u64 prev = 0;
        int prev_shard = -1;
        size_t overlap = 0;
        for (const auto& pr : uniq) {
            if (pr.first == prev_shard && pr.second < prev + eb) overlap++;
            prev_shard = pr.first;
            prev = pr.second;
        }
        EXPECT(overlap == 0);
        // the two placements listed in docs/ckpt_inventory.txt (data offset + 8 + header length)
        u8 lb[8];
        u64 h1, h2;
        ck.read_bytes(1, 0, 8, lb); memcpy(&h1, lb, 8);
        ck.read_bytes(2, 0, 8, lb); memcpy(&h2, lb, 8);
        EXPECT(all[0][0].shard == 1 && all[0][0].offset == 8 + h1 + 14842231314ull);
        EXPECT(all[0][1].shard == 1 && all[0][1].offset == 8 + h1 + 14845573650ull);
        EXPECT(all[28][0].shard == 2 && all[28][0].offset == 8 + h2 + 19976777500ull);
        printf("expert_locs: %zu experts (29 x 512) verified in %.1f ms; %zu bytes each; per shard:", n, ms, eb);
        for (size_t s = 0; s < per_shard.size(); s++) printf(" %lld", (long long)per_shard[s]);
        printf("; no overlap: %s\n", overlap ? "FAIL" : "ok");
        size_t ve = verify_experts(ck, 0, 97) + verify_experts(ck, 13, 131) + verify_experts(ck, 28, 173);
        EXPECT(ve == 0);
        printf("contiguous read == 4 separate tensor reads for sampled experts of MoE ordinals 0, 13, 28 (MTP): %s\n", ve ? "FAIL" : "ok");

        // decode statistics of one real expert (MoE ordinal 0 = layers.5, expert 0)
        std::vector<u8> rec(eb);
        Timer tr;
        ck.read_bytes(all[0][0].shard, all[0][0].offset, eb, rec.data());
        double rms = tr.ms();
        size_t F = (size_t)c.exp_hidden, Lt = (size_t)c.latent;
        const u8* w1 = rec.data();
        const u8* s1 = w1 + F * (Lt / 2);
        const u8* w2 = s1 + F * (Lt / 32);
        const u8* s2 = w2 + Lt * (F / 2);
        for (int which = 0; which < 2; which++) {
            const u8* codes = which ? w2 : w1;
            const u8* scales = which ? s2 : s1;
            size_t rows = which ? Lt : F, in = which ? F : Lt;
            u64 hist[16] = {0};
            for (size_t k = 0; k < rows * (in / 2); k++) { hist[codes[k] & 15]++; hist[codes[k] >> 4]++; }
            int smin = 255, smax = 0;
            u64 shist[256] = {0};
            for (size_t k = 0; k < rows * (in / 32); k++) { smin = std::min(smin, (int)scales[k]); smax = std::max(smax, (int)scales[k]); shist[scales[k]]++; }
            int smode = 0;
            for (int k = 0; k < 256; k++) if (shist[k] > shist[smode]) smode = k;
            double sum2 = 0, amax = 0;
            for (size_t r = 0; r < rows; r++)
                for (size_t col = 0; col < in; col++) {
                    double v = mxfp4_weight(codes + r * (in / 2), scales + r * (in / 32), col);
                    sum2 += v * v;
                    amax = std::max(amax, std::fabs(v));
                }
            double total = (double)(rows * in);
            printf("expert layers.5.experts.0 %s [%zu, %zu]: code histogram (%% of weights; value)", which ? "w2" : "w1", rows, in);
            for (int k = 0; k < 16; k++) printf(" %s%g:%.2f", (k & 8) ? "-" : "+", (double)MXFP4_MAG[k & 7], 100.0 * (double)hist[k] / total);
            printf("; scale bytes %d..%d (mode %d = 2^%d); decoded rms %.4g, max |w| %.4g\n", smin, smax, smode, smode - 127, std::sqrt(sum2 / total), amax);
            EXPECT(smax < 255 && smin > 0 && sum2 > 0 && std::isfinite(sum2));
            u64 hsum = 0;
            for (int k = 0; k < 16; k++) hsum += hist[k];
            EXPECT(hsum == (u64)(rows * in));
        }
        printf("(expert record read: %.2f ms for %.2f MB)\n", rms, (double)eb / 1048576.0);
    }

    // ---- embeddings + the block-0 read sanity check of spec 02 §2.5
    {
        BlockHost b0 = load_block(ck, 0);
        const TensorInfo& emb = ck.get("tok_embeddings.weight");
        std::vector<f32> e((size_t)c.dim), x((size_t)c.dim);
        std::vector<u16> rawrow((size_t)c.dim);
        double rsum = (double)b0.c_mix.r[0] + (double)b0.c_mix.r[1] + (double)b0.c_mix.r[2];
        double t_emb = 0;
        for (int tok : {0, 1, 2, 1000, 65535, 131072, 262143}) {
            Timer tq;
            read_embedding(ck, tok, e.data());
            t_emb += tq.us();
            ck.read_bytes(emb.shard, emb.offset + (u64)tok * (u64)c.dim * 2, (u64)c.dim * 2, rawrow.data());
            size_t bad = 0;
            double ss = 0, ssx = 0, max_dev = 0;
            // 3 streams all equal to e: stream-by-stream mix vs (r0 + r1 + r2) * e
            for (int k = 0; k < c.dim; k++) {
                if (f32_bits(e[(size_t)k]) != ((u32)rawrow[(size_t)k] << 16)) bad++;
                f32 S[3] = {e[(size_t)k], e[(size_t)k], e[(size_t)k]};
                f32 m = b0.c_mix.r[0] * S[0] + b0.c_mix.r[1] * S[1] + b0.c_mix.r[2] * S[2];
                double want = rsum * (double)e[(size_t)k];
                max_dev = std::max(max_dev, std::fabs((double)m - want) / std::max(1e-30, std::fabs(want)));
                x[(size_t)k] = m;
                ss += (double)m * (double)m;
            }
            double inv = 1.0 / std::sqrt(ss / c.dim + (double)c.norm_eps);
            size_t nonfinite = 0;
            for (int k = 0; k < c.dim; k++) {
                double xn = (double)x[(size_t)k] * inv;          // normalised mix before the gain
                ssx += xn * xn;
                f32 out = (f32)(xn * (double)b0.g_mix[(size_t)k]);
                if (!std::isfinite(out)) nonfinite++;
            }
            double erms = std::sqrt(ss / c.dim) / rsum;
            printf("token %6d: embedding rms %.5f; block-0 mix = (r0+r1+r2) e with max rel dev %.2g; mean square of the normalised read %.6f (expected %.6f)\n", tok, erms,
                   max_dev, ssx / c.dim, (ss / c.dim) / (ss / c.dim + (double)c.norm_eps));
            EXPECT(bad == 0 && nonfinite == 0 && max_dev < 1e-6);
            EXPECT(std::fabs(ssx / c.dim - (ss / c.dim) / (ss / c.dim + (double)c.norm_eps)) < 1e-9);
        }
        // constants of block 0 recomputed in double from the raw logits (done inside verify_conn); print the read sum
        EXPECT(verify_conn(ck, "layers.0.", "attention", b0.c_mix) == 0);
        printf("block 0 mixer read: r = %.6f %.6f %.6f (sum %.6f), attention_norm gain mean %.4f; read_embedding %.0f us per row (first touches)\n", b0.c_mix.r[0],
               b0.c_mix.r[1], b0.c_mix.r[2], rsum, [&] { double s = 0; for (f32 v : b0.g_mix) s += v; return s / c.dim; }(), t_emb / 7);
    }

    // ---- MTP head
    {
        Timer tm;
        MtpHost m = load_mtp(ck);
        double ms = tm.ms();
        EXPECT(m.lin.kind == MatKind::FP8 && m.lin.rows == 3072 && m.lin.cols == 6144 && m.g_e.size() == 3072 && m.g_h.size() == 3072 && m.g_out.size() == 3072);
        EXPECT(m.blk.att.wqkv.rows == 4608 && m.blk.moe.gate_down.rows == 1280 && m.blk.moe.up.kind == MatKind::BF16);
        size_t vm = verify_mtp(ck, m);
        printf("load_mtp: %.0f ms; mtp_linear %s [%d, %d]; full comparison against raw reads: %s\n", ms, mk(m.lin), m.lin.rows, m.lin.cols, vm ? "FAIL" : "ok");
        EXPECT(vm == 0);
    }

    // ---- head last (output.weight is 1.6 GB: everything else has been freed)
    {
        double ws0 = cur_ws_mb();
        Timer th;
        HeadHost h = load_head(ck);
        double ms = th.ms();
        EXPECT(h.out.kind == MatKind::BF16 && h.out.rows == 262144 && h.out.cols == 3072 && h.out.w.size() == 262144ull * 3072 * 2 && h.out.s.empty());
        EXPECT(h.g_out.size() == 3072);
        printf("load_head: %.0f ms for %.2f GB (%.2f GB/s); r_out = %.4f %.4f %.4f; working set before %.0f MB, now %.0f MB\n", ms, (double)h.out.w.size() / 1e9,
               (double)h.out.w.size() / 1e9 / (ms / 1e3), h.r_out[0], h.r_out[1], h.r_out[2], ws0, cur_ws_mb());
        const TensorInfo& ot = ck.get("output.weight");
        std::vector<u8> row((size_t)c.dim * 2);
        size_t bad = 0;
        // rows around the 16 MB job boundaries, the 256 MB / 1 GB read-chunk boundaries and the ends
        for (int r : {0, 1, 2730, 2731, 43690, 43691, 87381, 131071, 174762, 174763, 218453, 262142, 262143}) {
            ck.read_bytes(ot.shard, ot.offset + (u64)r * row.size(), row.size(), row.data());
            if (memcmp(row.data(), h.out.w.data() + (size_t)r * row.size(), row.size()) != 0) bad++;
        }
        EXPECT(bad == 0);
        auto checksum = [&] {
            u64 acc = 0;
            const u8* p = h.out.w.data();
            size_t n8 = h.out.w.size() / 8;
            for (size_t k = 0; k < n8; k++) {
                u64 v;
                memcpy(&v, p + k * 8, 8);
                acc = (acc ^ v) * 0x9E3779B97F4A7C15ull + (acc >> 29);
            }
            return acc;
        };
        u64 c1 = checksum();
        Timer tr;
        ck.read(ot, h.out.w.data());          // one call for 1.61 GB: exercises the internal chunking (> 1 GB)
        double ms2 = tr.ms();
        u64 c2 = checksum();
        EXPECT(c1 == c2);
        printf("output.weight: 13 sampled rows equal direct row reads: %s; single 1.61 GB read() call (chunked) reproduces the same bytes: %s (%.0f ms)\n", bad ? "FAIL" : "ok",
               c1 == c2 ? "ok" : "FAIL", ms2);
    }
    double peak = peak_ws_mb();
    printf("peak working set of the whole test: %.0f MB (limit 2048 MB)\n", peak);
    EXPECT(peak < 2048.0);
}

// ====================================================================================================== part 6: ref tiny
// ====================================================================================================== --all: load everything once
static void tally(const HostMat& m, double& fp8_weights, double& bf16_bytes) {
    if (m.kind == MatKind::FP8) fp8_weights += (double)m.rows * (double)m.cols;
    else bf16_bytes += (double)m.w.size();
}
static int bench_all(const std::string& ckpt_dir, const std::string& nc_root, bool verify) {
    Timer t0;
    Checkpoint ck = Checkpoint::open(ckpt_dir, nc_root + "/assets/params.nano.json");
    printf("open: %.0f ms\n", t0.ms());
    const ModelConfig& c = ck.cfg;
    double fp8_w = 0, bf16_b = 0, total_ms = 0, worst = 0;
    size_t vbad = 0;
    for (int b = 0; b < c.n_blocks; b++) {
        Timer tb;
        BlockHost bh = load_block(ck, b);
        double ms = tb.ms();
        total_ms += ms;
        worst = std::max(worst, ms);
        for (const HostMat* m : {&bh.gdp.wqkvg, &bh.gdp.wdb, &bh.gdp.wo, &bh.att.wqkv, &bh.att.wo, &bh.att.idx_wq, &bh.att.idx_wkw, &bh.ffn.w1, &bh.ffn.w2, &bh.moe.gate_down,
                                 &bh.moe.up, &bh.moe.sw1, &bh.moe.sw2})
            if (!m->w.empty()) tally(*m, fp8_w, bf16_b);
        printf("block %2d %-2s: %6.1f ms  %6.1f MB%s", b, kind_str(bh.spec), ms, block_mb(bh), (b % 3 == 2) ? "\n" : "   ");
        if (verify) vbad += verify_block(ck, b, bh);
    }
    printf("\n");
    Timer tm;
    {
        MtpHost m = load_mtp(ck);
        if (verify) vbad += verify_mtp(ck, m);
        tally(m.lin, fp8_w, bf16_b);
        for (const HostMat* x : {&m.blk.att.wqkv, &m.blk.att.wo, &m.blk.att.idx_wq, &m.blk.att.idx_wkw, &m.blk.moe.gate_down, &m.blk.moe.up, &m.blk.moe.sw1, &m.blk.moe.sw2}) tally(*x, fp8_w, bf16_b);
    }
    double mtp_ms = tm.ms();
    Timer te;
    size_t n_exp = 0;
    for (int o = 0; o <= c.n_moe; o++) n_exp += expert_locs(ck, o).size();
    double exp_ms = te.ms();
    Timer th;
    double head_gb = 0;
    {
        HeadHost h = load_head(ck);
        head_gb = (double)h.out.w.size() / 1e9;
    }
    double head_ms = th.ms();
    printf("all %d blocks: %.0f ms (slowest block %.0f ms); MTP head %.0f ms; expert_locs for %zu experts %.0f ms; load_head (%.2f GB) %.0f ms\n", c.n_blocks, total_ms, worst,
           mtp_ms, n_exp, exp_ms, head_gb, head_ms);
    printf("dense tensors incl. MTP, excl. output.weight: %.3f B FP8 weights (%.2f GB as E4M3 + scales), %.2f GB raw BF16\n", fp8_w / 1e9, fp8_w * (1.0 + 1.0 / 32.0) / 1e9,
           bf16_b / 1e9);
    printf("total wall time incl. open: %.2f s; peak working set %.0f MB\n", t0.sec(), peak_ws_mb());
    if (verify) printf("all %d blocks + MTP head compared against raw tensor reads + scalar spec formulas: %s\n", c.n_blocks, vbad ? "FAIL" : "ok");
    return vbad ? 1 : 0;
}

// ====================================================================================================== --dump: for cross-checks
// Writes the engine-ready tensors of the selected blocks as plain fp32 records (u32 name length, name, u64 count,
// f32 data) so that an independent implementation (ref/ncref.py, see build/tl_xref.py) can compare its own loader.
struct DumpFile {
    HANDLE h;
    explicit DumpFile(const std::string& path) {
        h = CreateFileW(widen_path(path).c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) die("dump: cannot create %s", path.c_str());
    }
    ~DumpFile() { CloseHandle(h); }
    void raw(const void* p, size_t n) {
        const u8* q = (const u8*)p;
        while (n) {
            DWORD want = (DWORD)std::min<size_t>(n, (size_t)1 << 26), put = 0;
            if (!WriteFile(h, q, want, &put, nullptr) || !put) die("dump: write error");
            q += put;
            n -= put;
        }
    }
    void rec(const std::string& name, const f32* v, size_t n) {
        u32 nl = (u32)name.size();
        u64 cnt = n;
        raw(&nl, 4);
        raw(name.data(), nl);
        raw(&cnt, 8);
        raw(v, n * 4);
    }
    void vec(const std::string& name, const std::vector<f32>& v) { rec(name, v.data(), v.size()); }
    void mat(const std::string& name, const HostMat& m) {
        std::vector<f32> v((size_t)m.rows * (size_t)m.cols);
        size_t nb = (size_t)m.cols / 32;
        for (size_t r = 0; r < (size_t)m.rows; r++)
            for (size_t c2 = 0; c2 < (size_t)m.cols; c2++) {
                size_t k = r * (size_t)m.cols + c2;
                if (m.kind == MatKind::BF16) {
                    u16 hh;
                    memcpy(&hh, &m.w[k * 2], 2);
                    v[k] = bf16_to_f32(hh);
                } else {
                    v[k] = e4m3_to_f32(m.w[k]) * e8m0_to_f32(m.s[r * nb + c2 / 32]);
                }
            }
        vec(name, v);
    }
};

static void dump_att(DumpFile& d, const std::string& p, const AttHost& a) {
    d.mat(p + "att.wqkv", a.wqkv); d.mat(p + "att.wo", a.wo); d.mat(p + "att.idx_wq", a.idx_wq); d.mat(p + "att.idx_wkw", a.idx_wkw);
    d.vec(p + "att.qn_w", a.qn_w); d.vec(p + "att.qn_b", a.qn_b); d.vec(p + "att.kn_w", a.kn_w); d.vec(p + "att.kn_b", a.kn_b);
}
static void dump_moe(DumpFile& d, const std::string& p, const Checkpoint& ck, const MoeHost& m, int moe_ord) {
    const ModelConfig& c = ck.cfg;
    d.mat(p + "moe.gate_down", m.gate_down); d.mat(p + "moe.up", m.up); d.mat(p + "moe.sw1", m.sw1); d.mat(p + "moe.sw2", m.sw2);
    d.vec(p + "moe.rbias", m.rbias); d.vec(p + "moe.lnorm", m.lnorm);
    std::vector<ExpertLoc> locs = expert_locs(ck, moe_ord);
    size_t F = (size_t)c.exp_hidden, Lt = (size_t)c.latent;
    std::vector<u8> rec(expert_bytes(c));
    for (int e : {0, c.n_experts - 1}) {
        ck.read_bytes(locs[(size_t)e].shard, locs[(size_t)e].offset, rec.size(), rec.data());
        const u8* w1 = rec.data();
        const u8* s1 = w1 + F * (Lt / 2);
        const u8* w2 = s1 + F * (Lt / 32);
        const u8* s2 = w2 + Lt * (F / 2);
        std::vector<f32> v1(F * Lt), v2(Lt * F);
        for (size_t r = 0; r < F; r++)
            for (size_t k = 0; k < Lt; k++) v1[r * Lt + k] = mxfp4_weight(w1 + r * (Lt / 2), s1 + r * (Lt / 32), k);
        for (size_t r = 0; r < Lt; r++)
            for (size_t k = 0; k < F; k++) v2[r * F + k] = mxfp4_weight(w2 + r * (F / 2), s2 + r * (F / 32), k);
        d.vec(p + strf("exp%d.w1", e), v1);
        d.vec(p + strf("exp%d.w2", e), v2);
    }
}
static int dump_blocks(const std::string& dir, const std::string& out, const std::string& which, const std::string& params) {
    Checkpoint ck = Checkpoint::open(dir, params);
    const ModelConfig& c = ck.cfg;
    DumpFile d(out);
    for (const std::string& tok : split_on(which, ",")) {
        if (tok == "mtp") {
            MtpHost m = load_mtp(ck);
            d.mat("mtp.lin", m.lin); d.vec("mtp.g_e", m.g_e); d.vec("mtp.g_h", m.g_h); d.vec("mtp.g_out", m.g_out);
            d.vec("mtp.g_mix", m.blk.g_mix); d.vec("mtp.g_ffn", m.blk.g_ffn); d.vec("mtp.g_sc", m.blk.g_sc);
            dump_att(d, "mtp.", m.blk.att);
            dump_moe(d, "mtp.", ck, m.blk.moe, c.n_moe);
        } else if (tok == "head") {
            HeadHost h = load_head(ck);
            d.rec("head.r_out", h.r_out, 3);
            d.vec("head.g_out", h.g_out);
            std::vector<f32> e((size_t)c.dim);
            for (int t : {0, 1, c.vocab / 2, c.vocab - 1}) {
                read_embedding(ck, t, e.data());
                d.vec(strf("emb.%d", t), e);
                std::vector<f32> row((size_t)c.dim);
                for (int k = 0; k < c.dim; k++) row[(size_t)k] = host_mat_get(h.out, t, k);
                d.vec(strf("out.%d", t), row);
            }
        } else {
            int b = atoi(tok.c_str());
            BlockHost bh = load_block(ck, b);
            std::string p = strf("b%d.", b);
            d.vec(p + "g_mix", bh.g_mix);
            f32 cm[9];
            memcpy(cm, bh.c_mix.r, 12); memcpy(cm + 3, bh.c_mix.w, 12); memcpy(cm + 6, bh.c_mix.rho, 12);
            d.rec(p + "c_mix", cm, 9);
            if (bh.spec.ffn) {
                d.vec(p + "g_ffn", bh.g_ffn);
                memcpy(cm, bh.c_ffn.r, 12); memcpy(cm + 3, bh.c_ffn.w, 12); memcpy(cm + 6, bh.c_ffn.rho, 12);
                d.rec(p + "c_ffn", cm, 9);
            }
            if (bh.spec.mixer == 'M') {
                d.mat(p + "gdp.wqkvg", bh.gdp.wqkvg); d.mat(p + "gdp.wdb", bh.gdp.wdb); d.mat(p + "gdp.wo", bh.gdp.wo);
                d.vec(p + "gdp.conv", bh.gdp.conv); d.vec(p + "gdp.negA", bh.gdp.negA); d.vec(p + "gdp.dt_bias", bh.gdp.dt_bias); d.vec(p + "gdp.onorm", bh.gdp.onorm);
            } else {
                dump_att(d, p, bh.att);
            }
            if (bh.spec.ffn == '-') { d.mat(p + "ffn.w1", bh.ffn.w1); d.mat(p + "ffn.w2", bh.ffn.w2); }
            if (bh.spec.ffn == 'E') {
                d.vec(p + "g_sc", bh.g_sc);
                d.rec(p + "r_sc", bh.r_sc, 3);
                dump_moe(d, p, ck, bh.moe, bh.spec.moe_ord);
            }
        }
    }
    printf("dump written: %s\n", out.c_str());
    return 0;
}

static void test_ref_tiny(const std::string& dir) {
    section("part 6: tiny checkpoint written by ref/make_tiny.py");
    if (!file_exists(dir + "/params.json")) {
        printf("not present at %s — skipped (optional cross-check; create it with: python -I ref/make_tiny.py build/tl_reftiny)\n", dir.c_str());
        return;
    }
    Checkpoint ck = Checkpoint::open(dir);
    const ModelConfig& c = ck.cfg;
    printf("%zu tensors, %d shards, pattern %s, %d blocks, gdp_fp8=%d latent_fp8=%d\n", ck.tensors().size(), ck.n_shards(), c.pattern.c_str(), c.n_blocks, ck.gdp_fp8, ck.latent_fp8);
    size_t bad = 0;
    for (int b = 0; b < c.n_blocks; b++) {
        BlockHost bh = load_block(ck, b);
        bad += verify_block(ck, b, bh);
    }
    for (int o = 0; o <= c.n_moe; o++) bad += verify_experts(ck, o, 1);
    MtpHost m = load_mtp(ck);
    bad += verify_mtp(ck, m);
    HeadHost h = load_head(ck);
    bad += verify_mat(ck, h.out, {{"output.weight", false}}, "output");
    std::vector<f32> e((size_t)c.dim);
    read_embedding(ck, c.vocab - 1, e.data());
    std::vector<std::string> unk = unknown_tensors(ck);
    for (const std::string& u : unk) printf("  unknown tensor: %s\n", u.c_str());
    EXPECT(bad == 0 && unk.empty());
    printf("all loaders on the ref tiny checkpoint, compared with raw reads: %s\n", bad ? "FAIL" : "ok");
}

// ====================================================================================================== part 7: adversarial review
// Added by the review pass. The references of this part are written directly from docs/spec/01 §0, §5.2-5.3,
// docs/spec/02 §1.2, §2.2-2.3 and DESIGN.md §5.1 and deliberately share nothing with the module under test:
//   * shard bytes come from an own reader (stdio + a textual scan of the raw safetensors header), not from
//     Json / Checkpoint::read*;
//   * the E4M3 quantiser is a nearest-value search over the 127 magnitudes of the format, not base.h;
//   * the block table comes from an own pattern scan; constants are evaluated in double precision.
namespace adv {

static std::wstring wide(const std::string& s) {
    std::wstring w((size_t)MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), w.data(), (int)w.size());
    for (auto& c : w)
        if (c == L'/') c = L'\\';
    return w;
}

// ---- number formats, from their definitions
// bfloat16 = sign(1) exponent(8) mantissa(7), the upper half of an IEEE binary32
static double bf16_val(u16 h) {
    int s = h >> 15, e = (h >> 7) & 0xFF, m = h & 0x7F;
    double v;
    if (e == 0) v = std::ldexp((double)m, -133);                     // (m / 128) * 2^-126
    else if (e == 255) v = m ? (double)NAN : (double)INFINITY;
    else v = std::ldexp((double)(128 + m), e - 134);                 // (1 + m / 128) * 2^(e - 127)
    return s ? -v : v;
}
static const double* bf16_tab() {
    static const std::vector<double> t = [] {
        std::vector<double> v(65536);
        for (u32 h = 0; h < 65536; h++) v[h] = bf16_val((u16)h);
        return v;
    }();
    return t.data();
}
// E4M3 magnitude of the 7-bit code c = EEEE MMM (spec 01 §5.3): E == 0: M * 2^-9 ; else (8 + M) * 2^(E - 10). c = 127 is NaN.
static const double* e4m3_mags() {
    static const std::vector<double> t = [] {
        std::vector<double> v(127);
        for (int c = 0; c < 127; c++) {
            int E = c >> 3, M = c & 7;
            v[(size_t)c] = E == 0 ? std::ldexp((double)M, -9) : std::ldexp((double)(8 + M), E - 10);
        }
        return v;
    }();
    return t.data();
}
// q = RNE_E4M3(clamp(y, -448, +448)) (spec 01 §5.2): the nearest representable value, a tie goes to the even code
static u8 e4m3_encode(double y) {
    const double* mg = e4m3_mags();
    u8 sign = std::signbit(y) ? 0x80 : 0;
    double a = std::fabs(y);
    if (a > 448.0) a = 448.0;
    int lo = 0, hi = 126;                                            // magnitudes increase strictly with the code
    while (hi - lo > 1) {
        int mid = (lo + hi) / 2;
        if (mg[mid] <= a) lo = mid;
        else hi = mid;
    }
    double dl = a - mg[lo], dh = mg[hi] - a;                          // exact: all operands are short dyadic numbers
    int pick = dl < dh ? lo : dh < dl ? hi : ((lo & 1) ? hi : lo);
    return (u8)(sign | (u8)pick);
}
static double e4m3_value(u8 code) {
    double v = e4m3_mags()[code & 0x7F];
    return (code & 0x80) ? -v : v;
}
static u32 le32(const u8* p) { return (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24); }
static u16 le16(const u8* p) { return (u16)(p[0] | (p[1] << 8)); }

// ---- own safetensors access
struct RawTensor {
    int shard = -1;
    std::string dtype;
    std::vector<i64> shape;
    u64 abs = 0, nbytes = 0;      // absolute file offset = 8 + header length + data_offsets[0]
};
struct RawCkpt {
    std::vector<FILE*> f;
    std::vector<std::string> hdr;
    std::vector<u64> data0;
    ~RawCkpt() {
        for (FILE* x : f)
            if (x) fclose(x);
    }
    // shards are named consolidated-0000k-of-0000n.safetensors (released checkpoint, ref/make_tiny.py, this test's writer)
    bool open(const std::string& dir) {
        int n = 0;
        for (int cand = 1; cand <= 64 && !n; cand++) {
            FILE* t = _wfopen(wide(dir + strf("/consolidated-%05d-of-%05d.safetensors", 1, cand)).c_str(), L"rb");
            if (t) { fclose(t); n = cand; }
        }
        if (!n) return false;
        for (int k = 1; k <= n; k++) {
            FILE* t = _wfopen(wide(dir + strf("/consolidated-%05d-of-%05d.safetensors", k, n)).c_str(), L"rb");
            if (!t) return false;
            f.push_back(t);
            u8 lb[8];
            if (fread(lb, 1, 8, t) != 8) return false;
            u64 hl = 0;
            for (int b = 7; b >= 0; b--) hl = (hl << 8) | lb[b];
            if (hl > (64u << 20)) return false;
            std::string h((size_t)hl, '\0');
            if (fread(h.data(), 1, (size_t)hl, t) != (size_t)hl) return false;
            hdr.push_back(std::move(h));
            data0.push_back(8 + hl);
        }
        return true;
    }
    static size_t skip_ws(const std::string& h, size_t q) {
        while (q < h.size() && (h[q] == ' ' || h[q] == '\n' || h[q] == '\r' || h[q] == '\t')) q++;
        return q;
    }
    static bool ints_after(const std::string& body, const char* key, std::vector<i64>& out) {
        size_t k = body.find(key);
        if (k == std::string::npos) return false;
        k = body.find('[', k);
        size_t e = body.find(']', k);
        if (k == std::string::npos || e == std::string::npos) return false;
        out.clear();
        i64 v = 0;
        bool in = false;
        for (size_t q = k + 1; q <= e; q++) {
            char c = body[q];
            if (c >= '0' && c <= '9') { v = v * 10 + (c - '0'); in = true; }
            else { if (in) out.push_back(v); v = 0; in = false; }
        }
        return true;
    }
    // textual lookup of  "<name>" : { "dtype": "...", "shape": [...], "data_offsets": [b, e] }  in the raw header bytes;
    // true only if the key occurs exactly once over all shards
    bool locate(const std::string& name, RawTensor& out) const {
        std::string key = "\"" + name + "\"";
        int hits = 0;
        for (size_t s = 0; s < hdr.size(); s++) {
            const std::string& h = hdr[s];
            for (size_t pos = h.find(key); pos != std::string::npos; pos = h.find(key, pos + 1)) {
                size_t q = skip_ws(h, pos + key.size());
                if (q >= h.size() || h[q] != ':') continue;
                q = skip_ws(h, q + 1);
                if (q >= h.size() || h[q] != '{') continue;
                size_t close = h.find('}', q);
                if (close == std::string::npos) return false;
                std::string body = h.substr(q, close - q + 1);
                size_t d = body.find("\"dtype\"");
                if (d == std::string::npos) return false;
                size_t d0 = body.find('"', body.find(':', d) + 1), d1 = body.find('"', d0 + 1);
                if (d0 == std::string::npos || d1 == std::string::npos) return false;
                std::vector<i64> offs;
                RawTensor t;
                t.dtype = body.substr(d0 + 1, d1 - d0 - 1);
                if (!ints_after(body, "\"shape\"", t.shape) || !ints_after(body, "\"data_offsets\"", offs) || offs.size() != 2) return false;
                t.shard = (int)s;
                t.abs = data0[s] + (u64)offs[0];
                t.nbytes = (u64)(offs[1] - offs[0]);
                out = t;
                hits++;
            }
        }
        return hits == 1;
    }
    bool has(const std::string& name) const {
        RawTensor t;
        return locate(name, t);
    }
    std::vector<u8> read_at(int shard, u64 abs, size_t n) const {
        std::vector<u8> b(n);
        if (_fseeki64(f[(size_t)shard], (long long)abs, SEEK_SET) != 0 || fread(b.data(), 1, n, f[(size_t)shard]) != n) die("review test: raw read failed");
        return b;
    }
    std::vector<u8> read(const RawTensor& t) const { return read_at(t.shard, t.abs, (size_t)t.nbytes); }
};

struct Dims {
    int dim, vocab, ffn_hidden, H, dk, dv, R, conv, ah, ahd, ih, idim, E, L, F;
    double max_forget;
};
struct Blk {
    char mixer = 0, ffn = 0;
    int ms = -1, fs = -1, gdp_ord = -1, att_ord = -1, moe_ord = -1;
};
// spec 02 §1.2: a block is [M*][-E]?; the block counter increments on every mixer symbol
static std::vector<Blk> blocks_of(const std::string& pattern) {
    std::vector<Blk> v;
    int g = 0, a = 0, m = 0;
    for (int i = 0; i < (int)pattern.size(); i++) {
        char ch = pattern[(size_t)i];
        if (ch == 'M' || ch == '*') {
            Blk b;
            b.mixer = ch;
            b.ms = i;
            if (ch == 'M') b.gdp_ord = g++;
            else b.att_ord = a++;
            v.push_back(b);
        } else {
            v.back().ffn = ch;
            v.back().fs = i;
            if (ch == 'E') v.back().moe_ord = m++;
        }
    }
    return v;
}

static int g_notes = 0;
static size_t note(const std::string& s) {
    if (g_notes++ < 40) printf("    review mismatch: %s\n", s.c_str());
    return 1;
}

// rows [row0, row0 + rows) of m must hold the tensor "<base>.weight" [rows, cols]: raw BF16 bytes, or (want_fp8) its
// E4M3 codes under the E8M0 exponents of "<base>.qscale_weight" [rows, cols / 32]
static size_t cmp_part(const RawCkpt& raw, const HostMat& m, size_t row0, const std::string& base, i64 rows, i64 cols, bool want_fp8) {
    RawTensor wt;
    if (!raw.locate(base + ".weight", wt) || wt.dtype != "BF16" || wt.shape != std::vector<i64>{rows, cols} || wt.nbytes != (u64)(rows * cols * 2))
        return note(base + ".weight: not found once as BF16 with the expected shape");
    if (raw.has(base + ".qscale_weight") != want_fp8) return note(base + ": scale companion presence differs from the inventory");
    if ((m.kind == MatKind::FP8) != want_fp8) return note(base + ": HostMat kind");
    if (m.cols != cols || row0 + (size_t)rows > (size_t)m.rows) return note(base + ": HostMat shape");
    std::vector<u8> w = raw.read(wt);
    size_t C = (size_t)cols;
    if (!want_fp8) {
        if (m.w.size() != (size_t)m.rows * C * 2) return note(base + ": BF16 buffer size");
        return memcmp(m.w.data() + row0 * C * 2, w.data(), w.size()) != 0 ? note(base + ": BF16 bytes differ") : 0;
    }
    RawTensor st;
    size_t nb = C / 32;
    if (C % 32 || !raw.locate(base + ".qscale_weight", st) || st.dtype != "F32" || st.shape != std::vector<i64>{rows, (i64)nb})
        return note(base + ".qscale_weight: not found once as F32 [rows, cols/32]");
    if (m.w.size() != (size_t)m.rows * C || m.s.size() != (size_t)m.rows * nb) return note(base + ": FP8 buffer sizes");
    std::vector<u8> sb = raw.read(st);
    const double* bt = bf16_tab();
    size_t bad_scale = 0, bad_code = 0;
    for (size_t r = 0; r < (size_t)rows; r++)
        for (size_t b = 0; b < nb; b++) {
            u32 bits = le32(&sb[(r * nb + b) * 4]);
            u32 ef = (bits >> 23) & 0xFF;
            if ((bits & 0x807FFFFFu) != 0 || ef == 0 || ef == 255) { bad_scale++; continue; }       // not a positive normal power of two
            if (m.s[(row0 + r) * nb + b] != ef) bad_scale++;
            double s = std::ldexp(1.0, (int)ef - 127);
            const u8* src = &w[(r * C + b * 32) * 2];
            const u8* got = &m.w[(row0 + r) * C + b * 32];
            for (int j = 0; j < 32; j++)
                if (got[j] != e4m3_encode(bt[le16(src + 2 * j)] / s)) bad_code++;
        }
    if (bad_scale || bad_code) return note(base + strf(": %zu scale bytes and %zu E4M3 codes differ from the independent quantiser", bad_scale, bad_code));
    return 0;
}

static bool raw_vec(const RawCkpt& raw, const std::string& name, i64 n, std::vector<f32>& out) {
    RawTensor t;
    if (!raw.locate(name, t) || t.shape != std::vector<i64>{n}) return false;
    std::vector<u8> b = raw.read(t);
    out.resize((size_t)n);
    if (t.dtype == "BF16" && b.size() == (size_t)n * 2) {
        for (size_t k = 0; k < (size_t)n; k++) out[k] = (f32)bf16_tab()[le16(&b[k * 2])];
    } else if (t.dtype == "F32" && b.size() == (size_t)n * 4) {
        memcpy(out.data(), b.data(), b.size());
    } else {
        return false;
    }
    return true;
}
static size_t cmp_vec(const RawCkpt& raw, const std::string& name, i64 n, const std::vector<f32>& got) {
    std::vector<f32> want;
    if (!raw_vec(raw, name, n, want)) return note(name + ": not found once with the expected shape");
    if (got.size() != want.size() || memcmp(got.data(), want.data(), want.size() * 4) != 0) return note(name + ": values differ");
    return 0;
}
static bool close_to(double got, double want) { return std::fabs(got - want) <= 2e-6 * std::fabs(want) + 1e-30; }

// spec 02 §2.2-2.3: r = sigmoid(read), w = 2 sigmoid(write), rho = 1 - max_forget * sigmoid(-retention)
static size_t cmp_conn(const RawCkpt& raw, const std::string& conn, const ConnConst& k, double max_forget) {
    std::vector<f32> rl, wl, tl;
    if (!raw_vec(raw, conn + ".reader.read_logit", 3, rl) || !raw_vec(raw, conn + ".writer.write_logit", 3, wl) ||
        !raw_vec(raw, conn + ".writer.discount.retention_logit", 3, tl))
        return note(conn + ": logits not found");
    size_t bad = 0;
    for (size_t s = 0; s < 3; s++) {
        double r = 1.0 / (1.0 + std::exp(-(double)rl[s]));
        double w = 2.0 / (1.0 + std::exp(-(double)wl[s]));
        double rho = 1.0 - max_forget / (1.0 + std::exp((double)tl[s]));
        if (!close_to(k.r[s], r) || !close_to(k.w[s], w) || !close_to(k.rho[s], rho))
            bad += note(conn + strf(" stream %zu: r %.9g/%.9g w %.9g/%.9g rho %.9g/%.9g", s, (double)k.r[s], r, (double)k.w[s], w, (double)k.rho[s], rho));
        // the sign of the retention logit matters: the wrong sign would give 1 - mf * sigmoid(+x)
        double wrong = 1.0 - max_forget / (1.0 + std::exp(-(double)tl[s]));
        if (std::fabs(rho - wrong) > 1e-4 && close_to(k.rho[s], wrong)) bad += note(conn + ": retention sign");
    }
    return bad;
}

static size_t check_gdp(const RawCkpt& raw, const std::string& p, const GdpHost& g, const Dims& d) {
    size_t bad = 0;
    i64 q = (i64)d.H * d.dk, k = (i64)d.H * d.R * d.dk, v = (i64)d.H * d.R * d.dv, o = (i64)d.H * d.dv;
    if (g.wqkvg.rows != q + k + v + o || g.wdb.rows != d.H + d.H * d.R || g.wo.rows != d.dim) bad += note(p + ": GDP row counts");
    bad += cmp_part(raw, g.wqkvg, 0, p + "wq", q, d.dim, false);
    bad += cmp_part(raw, g.wqkvg, (size_t)q, p + "wk", k, d.dim, false);
    bad += cmp_part(raw, g.wqkvg, (size_t)(q + k), p + "wv", v, d.dim, false);
    bad += cmp_part(raw, g.wqkvg, (size_t)(q + k + v), p + "wo_gate", o, d.dim, false);
    bad += cmp_part(raw, g.wdb, 0, p + "w_decay", d.H, d.dim, false);
    bad += cmp_part(raw, g.wdb, (size_t)d.H, p + "w_beta", (i64)d.H * d.R, d.dim, false);
    bad += cmp_part(raw, g.wo, 0, p + "wo", d.dim, o, false);
    // conv [C][taps], channels q | k | v, taps in file order (the last tap multiplies the current token, spec 03 §4.2)
    std::vector<f32> conv;
    const char* cn[3] = {"q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight"};
    const i64 ch[3] = {q, k, v};
    for (int i = 0; i < 3; i++) {
        RawTensor t;
        if (!raw.locate(p + cn[i], t) || t.dtype != "BF16" || t.shape != std::vector<i64>{ch[i], (i64)d.conv}) { bad += note(p + cn[i] + ": conv tensor"); continue; }
        std::vector<u8> b = raw.read(t);
        for (size_t e = 0; e < b.size() / 2; e++) conv.push_back((f32)bf16_tab()[le16(&b[e * 2])]);
    }
    if (conv.size() != g.conv.size() || memcmp(conv.data(), g.conv.data(), conv.size() * 4) != 0) bad += note(p + ": conv kernel");
    std::vector<f32> al;
    if (!raw_vec(raw, p + "decay.A_log", d.H, al) || (int)g.negA.size() != d.H) bad += note(p + "decay.A_log");
    else
        for (size_t h = 0; h < (size_t)d.H; h++)
            if (!close_to(g.negA[h], -std::exp((double)al[h])) || !(g.negA[h] < 0)) bad += note(p + strf("negA[%zu] = %.9g, want %.9g", h, (double)g.negA[h], -std::exp((double)al[h])));
    bad += cmp_vec(raw, p + "decay.dt_bias", d.H, g.dt_bias);
    bad += cmp_vec(raw, p + "o_norm.weight", o, g.onorm);
    return bad;
}

static size_t check_att(const RawCkpt& raw, const std::string& p, const AttHost& a, const Dims& d) {
    size_t bad = 0;
    i64 q = (i64)d.ah * d.ahd;
    if (a.wqkv.rows != q + 2 * d.ahd || a.wo.rows != d.dim || a.idx_wq.rows != d.ih * d.idim || a.idx_wkw.rows != d.idim + d.ih) bad += note(p + ": attention row counts");
    bad += cmp_part(raw, a.wqkv, 0, p + "wq", q, d.dim, true);
    bad += cmp_part(raw, a.wqkv, (size_t)q, p + "wk", d.ahd, d.dim, true);
    bad += cmp_part(raw, a.wqkv, (size_t)(q + d.ahd), p + "wv", d.ahd, d.dim, true);
    bad += cmp_part(raw, a.wo, 0, p + "wo", d.dim, q, true);
    bad += cmp_part(raw, a.idx_wq, 0, p + "indexer.wq_b", (i64)d.ih * d.idim, d.dim, true);
    bad += cmp_part(raw, a.idx_wkw, 0, p + "indexer.wk", d.idim, d.dim, false);
    bad += cmp_part(raw, a.idx_wkw, (size_t)d.idim, p + "indexer.weights_proj", d.ih, d.dim, false);
    bad += cmp_vec(raw, p + "indexer.q_input_norm.weight", d.dim, a.qn_w);
    bad += cmp_vec(raw, p + "indexer.q_input_norm.bias", d.dim, a.qn_b);
    bad += cmp_vec(raw, p + "indexer.k_norm.weight", d.idim, a.kn_w);
    bad += cmp_vec(raw, p + "indexer.k_norm.bias", d.idim, a.kn_b);
    return bad;
}

static size_t check_moe(const RawCkpt& raw, const std::string& p, const MoeHost& m, const Dims& d) {
    size_t bad = 0;
    if (m.gate_down.rows != d.E + d.L || m.up.rows != d.dim || m.sw1.rows != d.F || m.sw2.rows != d.dim) bad += note(p + ": MoE row counts");
    bad += cmp_part(raw, m.gate_down, 0, p + "gate", d.E, d.dim, false);
    bad += cmp_part(raw, m.gate_down, (size_t)d.E, p + "routed_expert_down_proj", d.L, d.dim, false);
    bad += cmp_part(raw, m.up, 0, p + "routed_expert_up_proj", d.dim, d.L, false);
    bad += cmp_part(raw, m.sw1, 0, p + "shared_experts.w1", d.F, d.dim, true);
    bad += cmp_part(raw, m.sw2, 0, p + "shared_experts.w2", d.dim, d.F, true);
    RawTensor rb;
    if (!raw.locate(p + "router_biases", rb) || rb.dtype != "F32") bad += note(p + "router_biases: dtype");
    bad += cmp_vec(raw, p + "router_biases", d.E, m.rbias);
    bad += cmp_vec(raw, p + "routed_expert_norm.weight", d.L, m.lnorm);
    return bad;
}

// expert_locs / expert_bytes: the record is the 4 U8 tensors [F, L/2] [F, L/32] [L, F/2] [L, F/32], contiguous in this order
static size_t check_experts(const Checkpoint& ck, const RawCkpt& raw, const std::string& p, int moe_ord, const Dims& d, int step) {
    size_t bad = 0;
    std::vector<ExpertLoc> locs = expert_locs(ck, moe_ord);
    size_t rec = (size_t)d.F * (size_t)(d.L / 2) + (size_t)d.F * (size_t)(d.L / 32) + (size_t)d.L * (size_t)(d.F / 2) + (size_t)d.L * (size_t)(d.F / 32);
    if (expert_bytes(ck.cfg) != rec) bad += note("expert_bytes");
    if ((int)locs.size() != d.E) return bad + note(p + ": expert_locs size");
    const char* leaf[4] = {"w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale"};
    const i64 shp[4][2] = {{d.F, d.L / 2}, {d.F, d.L / 32}, {d.L, d.F / 2}, {d.L, d.F / 32}};
    std::vector<u8> got(rec);
    for (int e = 0; e < d.E; e += step) {
        RawTensor t[4];
        bool ok = true;
        for (int q = 0; q < 4; q++) {
            ok = ok && raw.locate(p + "experts." + std::to_string(e) + "." + leaf[q], t[q]) && t[q].dtype == "U8" && t[q].shape == std::vector<i64>{shp[q][0], shp[q][1]};
            if (ok && q > 0) ok = t[q].shard == t[q - 1].shard && t[q].abs == t[q - 1].abs + t[q - 1].nbytes;
        }
        if (!ok) { bad += note(p + strf("experts.%d: raw header does not describe 4 contiguous U8 tensors", e)); continue; }
        if (locs[(size_t)e].shard != t[0].shard || locs[(size_t)e].offset != t[0].abs) { bad += note(p + strf("experts.%d: location", e)); continue; }
        std::vector<u8> want = raw.read_at(t[0].shard, t[0].abs, rec);
        ck.read_bytes(locs[(size_t)e].shard, locs[(size_t)e].offset, rec, got.data());
        if (got != want) bad += note(p + strf("experts.%d: record bytes", e));
    }
    return bad;
}

static size_t check_block(const Checkpoint& ck, const RawCkpt& raw, const std::string& pattern, int block, const Dims& d) {
    std::vector<Blk> blks = blocks_of(pattern);
    const Blk& bk = blks[(size_t)block];
    BlockHost b = load_block(ck, block);
    size_t bad = 0;
    std::string pm = strf("layers.%d.", bk.ms);
    if (b.spec.mixer != bk.mixer || b.spec.ffn != bk.ffn || b.spec.mixer_slot != bk.ms || b.spec.ffn_slot != bk.fs || b.spec.gdp_ord != bk.gdp_ord ||
        b.spec.att_ord != bk.att_ord || b.spec.moe_ord != bk.moe_ord)
        bad += note(strf("block %d: BlockSpec", block));
    bad += cmp_vec(raw, pm + "attention_norm.weight", d.dim, b.g_mix);
    bad += cmp_conn(raw, pm + "attention_connection", b.c_mix, d.max_forget);
    if (bk.mixer == 'M') {
        bad += check_gdp(raw, pm + "attention.", b.gdp, d);
        if (!b.att.wqkv.w.empty() || !b.att.qn_w.empty()) bad += note("attention part filled in a GDP block");
    } else {
        bad += check_att(raw, pm + "attention.", b.att, d);
        if (!b.gdp.wqkvg.w.empty() || !b.gdp.conv.empty()) bad += note("GDP part filled in an attention block");
    }
    if (bk.ffn == 0) {
        static const ConnConst zero{};
        if (!b.g_ffn.empty() || memcmp(&b.c_ffn, &zero, sizeof zero) != 0 || !b.ffn.w1.w.empty() || !b.moe.gate_down.w.empty()) bad += note("FFN parts filled in a block without FFN");
        return bad;
    }
    // the FFN norm + connection: dense under the '-' slot; MoE under exactly one of the two slots of the block
    std::string pf = strf("layers.%d.", bk.fs);
    if (bk.ffn == 'E') {
        bool at_m = raw.has(pm + "ffn_norm.weight"), at_f = raw.has(pf + "ffn_norm.weight");
        if (at_m == at_f) return bad + note(strf("block %d: ffn_norm.weight must exist under exactly one slot", block));
        if (at_m) pf = pm;
    }
    bad += cmp_vec(raw, pf + "ffn_norm.weight", d.dim, b.g_ffn);
    bad += cmp_conn(raw, pf + "ffn_connection", b.c_ffn, d.max_forget);
    if (bk.ffn == '-') {
        std::string p = strf("layers.%d.", bk.fs);
        bad += cmp_part(raw, b.ffn.w1, 0, p + "ffn.ffn.w1", d.ffn_hidden, d.dim, true);
        bad += cmp_part(raw, b.ffn.w2, 0, p + "ffn.ffn.w2", d.dim, d.ffn_hidden, true);
        if (b.ffn.w1.rows != d.ffn_hidden || b.ffn.w2.rows != d.dim || !b.moe.gate_down.w.empty() || !b.g_sc.empty()) bad += note("dense FFN shape / stray MoE parts");
    } else {
        bad += cmp_vec(raw, pm + "shortcut_moe_pre_norm.weight", d.dim, b.g_sc);
        std::vector<f32> rl;
        if (!raw_vec(raw, pm + "shortcut_moe_reader.read_logit", 3, rl)) bad += note(pm + "shortcut_moe_reader.read_logit");
        else
            for (size_t s = 0; s < 3; s++)
                if (!close_to(b.r_sc[s], 1.0 / (1.0 + std::exp(-(double)rl[s])))) bad += note(pm + "r_sc");
        bad += check_moe(raw, pm, b.moe, d);
        bad += check_experts(ck, raw, pm, bk.moe_ord, d, std::max(1, d.E / 5));
        if (!b.ffn.w1.w.empty()) bad += note("dense FFN filled in an MoE block");
    }
    return bad;
}

static size_t check_mtp(const Checkpoint& ck, const RawCkpt& raw, const std::string& pattern, const Dims& d) {
    size_t bad = 0;
    MtpHost m = load_mtp(ck);
    int n_moe = 0, n_att = 0;
    for (const Blk& b : blocks_of(pattern)) { n_moe += b.ffn == 'E'; n_att += b.mixer == '*'; }
    bad += cmp_part(raw, m.lin, 0, "mtp_linear", d.dim, 2 * (i64)d.dim, true);
    if (m.lin.rows != d.dim) bad += note("mtp_linear rows");
    bad += cmp_vec(raw, "mtp_norm_e.weight", d.dim, m.g_e);
    bad += cmp_vec(raw, "mtp_norm_h.weight", d.dim, m.g_h);
    bad += cmp_vec(raw, "mtp_norm.weight", d.dim, m.g_out);
    bad += cmp_vec(raw, "mtp_layers.0.attention_norm.weight", d.dim, m.blk.g_mix);
    bad += cmp_vec(raw, "mtp_layers.0.ffn_norm.weight", d.dim, m.blk.g_ffn);
    bad += cmp_vec(raw, "mtp_layers.0.shortcut_moe_pre_norm.weight", d.dim, m.blk.g_sc);
    bad += check_att(raw, "mtp_layers.0.attention.", m.blk.att, d);
    bad += check_moe(raw, "mtp_layers.0.", m.blk.moe, d);
    bad += check_experts(ck, raw, "mtp_layers.0.", n_moe, d, std::max(1, d.E / 5));
    // single residual stream expressed with 3-stream constants (dense.h): x' = 1 * x + 1 * u on stream 0, streams 1, 2 unused
    const BlockHost& b = m.blk;
    for (int s = 0; s < 3; s++) {
        f32 one = s == 0 ? 1.0f : 0.0f;
        if (b.c_mix.r[s] != one || b.c_mix.w[s] != one || b.c_mix.rho[s] != one || b.c_ffn.r[s] != one || b.c_ffn.w[s] != one || b.c_ffn.rho[s] != one || b.r_sc[s] != one)
            bad += note("MTP single-stream constants");
    }
    if (b.spec.mixer != '*' || b.spec.ffn != 'E' || b.spec.moe_ord != n_moe || b.spec.att_ord != n_att) bad += note("MTP BlockSpec");
    return bad;
}

static size_t check_embedding(const Checkpoint& ck, const RawCkpt& raw, const Dims& d, std::initializer_list<int> tokens) {
    RawTensor t;
    if (!raw.locate("tok_embeddings.weight", t) || t.dtype != "BF16" || t.shape != std::vector<i64>{d.vocab, d.dim}) return note("tok_embeddings.weight");
    size_t bad = 0;
    std::vector<f32> got((size_t)d.dim + 2);
    for (int tok : tokens) {
        got[0] = got[(size_t)d.dim + 1] = 1234.5f;                                    // guard words around the destination
        read_embedding(ck, tok, got.data() + 1);
        std::vector<u8> row = raw.read_at(t.shard, t.abs + (u64)tok * (u64)d.dim * 2, (size_t)d.dim * 2);
        for (int k = 0; k < d.dim; k++)
            if (f32_bits(got[(size_t)k + 1]) != f32_bits((f32)bf16_tab()[le16(&row[(size_t)k * 2])])) { bad += note(strf("embedding row %d", tok)); break; }
        if (got[0] != 1234.5f || got[(size_t)d.dim + 1] != 1234.5f) bad += note("read_embedding wrote outside its row");
    }
    return bad;
}

// ---- JSON: random documents, own serialiser (random whitespace and escape spellings), compared node by node
struct JV {
    int type = 0;            // 0 null, 1 bool, 2 int, 3 double, 4 string, 5 array, 6 object
    bool b = false;
    i64 i = 0;
    double d = 0;
    std::string s;           // expected UTF-8 value
    std::string text;        // JSON spelling of a string / number
    std::vector<JV> items;
    std::vector<JV> keys;    // type 4 nodes
};
struct Rng {
    u64 x;
    u64 next() { return x = mix64(x); }
    u32 below(u32 n) { return (u32)(next() >> 33) % n; }
};
static void put_utf8(std::string& out, u32 cp) {
    if (cp < 0x80) out.push_back((char)cp);
    else if (cp < 0x800) { out.push_back((char)(0xC0 | (cp >> 6))); out.push_back((char)(0x80 | (cp & 0x3F))); }
    else if (cp < 0x10000) { out.push_back((char)(0xE0 | (cp >> 12))); out.push_back((char)(0x80 | ((cp >> 6) & 0x3F))); out.push_back((char)(0x80 | (cp & 0x3F))); }
    else { out.push_back((char)(0xF0 | (cp >> 18))); out.push_back((char)(0x80 | ((cp >> 12) & 0x3F))); out.push_back((char)(0x80 | ((cp >> 6) & 0x3F))); out.push_back((char)(0x80 | (cp & 0x3F))); }
}
static void put_u(std::string& text, u32 unit, Rng& g) { text += strf(g.below(2) ? "\\u%04x" : "\\u%04X", unit); }
static JV gen_string(Rng& g, const std::string& suffix = "") {
    JV v;
    v.type = 4;
    v.text = "\"";
    int n = (int)g.below(12);
    for (int k = 0; k < n; k++) {
        u32 cls = g.below(12), cp;
        if (cls < 4) cp = 0x20 + g.below(0x5F);
        else if (cls == 4) cp = g.below(0x20);
        else if (cls == 5) cp = g.below(2) ? '"' : '\\';
        else if (cls == 6) cp = '/';
        else if (cls == 7) cp = 0x80 + g.below(0x780);
        else if (cls == 8) { cp = 0x800 + g.below(0xF800); if (cp >= 0xD800 && cp <= 0xDFFF) cp = 0x20AC; }
        else if (cls == 9) cp = 0x10000 + g.below(0x100000);
        else if (cls == 10) {                                         // unpaired high surrogate, then a plain character
            put_u(v.text, 0xD800 + g.below(0x400), g);
            v.text += "x";
            v.s += "\xEF\xBF\xBDx";
            continue;
        } else {                                                      // a plain character, then an unpaired low surrogate
            v.text += "y";
            put_u(v.text, 0xDC00 + g.below(0x400), g);
            v.s += "y\xEF\xBF\xBD";
            continue;
        }
        put_utf8(v.s, cp);
        bool must_escape = cp < 0x20 || cp == '"' || cp == '\\';
        if (!must_escape && g.below(3)) { put_utf8(v.text, cp); continue; }
        static const char shortc[] = "\"\\/\b\f\n\r\t";
        static const char shortn[] = "\"\\/bfnrt";
        const char* sp = cp < 0x80 ? strchr(shortc, (int)cp) : nullptr;
        if (sp && cp != 0 && g.below(2)) { v.text += '\\'; v.text += shortn[sp - shortc]; }
        else if (cp < 0x10000) put_u(v.text, cp, g);
        else { put_u(v.text, 0xD800 + ((cp - 0x10000) >> 10), g); put_u(v.text, 0xDC00 + ((cp - 0x10000) & 0x3FF), g); }
    }
    v.s += suffix;
    v.text += suffix + "\"";
    return v;
}
static JV gen_value(Rng& g, int depth) {
    JV v;
    u32 cls = g.below(depth >= 5 ? 6 : 9);
    if (cls == 0) return v;
    if (cls == 1) { v.type = 1; v.b = g.below(2) != 0; return v; }
    if (cls == 2) {
        v.type = 2;
        u32 k = g.below(8);
        v.i = k == 0 ? INT64_MAX : k == 1 ? INT64_MIN : k == 2 ? 0 : ((i64)g.next() >> g.below(63));
        v.text = strf("%lld", (long long)v.i);
        return v;
    }
    if (cls == 3) {
        v.type = 3;
        u32 k = g.below(6);
        double x = std::ldexp((double)(i64)(g.next() >> 11) / 9007199254740992.0 - 0.5, (int)g.below(600) - 300);
        if (k == 0) x = -0.0;
        if (k == 1) x = (double)(i64)g.below(1000);                    // integral value written with a fraction / exponent
        v.d = x;
        v.text = strf(k == 2 ? "%.17e" : k == 3 ? "%.17E" : "%.17g", x);
        if (v.text.find_first_of(".eE") == std::string::npos) v.text += g.below(2) ? ".0" : "e0";
        return v;
    }
    if (cls == 4 || cls == 5) return gen_string(g);
    int n = (int)g.below(g.below(4) == 0 ? 40 : 6);
    if (cls == 6 || cls == 7) {
        v.type = 5;
        for (int k = 0; k < n; k++) v.items.push_back(gen_value(g, depth + 1));
    } else {
        v.type = 6;
        for (int k = 0; k < n; k++) {
            v.keys.push_back(gen_string(g, strf("#%d;", k)));          // the suffix makes the keys of one object distinct
            v.items.push_back(gen_value(g, depth + 1));
        }
    }
    return v;
}
static void ws(std::string& out, Rng& g) {
    static const char* sp[] = {"", "", "", " ", "\n", "\t", "\r\n ", "  "};
    out += sp[g.below(8)];
}
static void serialise(const JV& v, std::string& out, Rng& g) {
    ws(out, g);
    switch (v.type) {
    case 0: out += "null"; break;
    case 1: out += v.b ? "true" : "false"; break;
    case 2: case 3: case 4: out += v.text; break;
    case 5:
        out += "[";
        for (size_t k = 0; k < v.items.size(); k++) { if (k) out += ","; serialise(v.items[k], out, g); }
        ws(out, g);
        out += "]";
        break;
    default:
        out += "{";
        for (size_t k = 0; k < v.items.size(); k++) {
            if (k) out += ",";
            ws(out, g);
            out += v.keys[k].text;
            ws(out, g);
            out += ":";
            serialise(v.items[k], out, g);
        }
        ws(out, g);
        out += "}";
    }
    ws(out, g);
}
static bool same(const JV& v, const Json& j) {
    switch (v.type) {
    case 0: return j.is_null();
    case 1: return j.is_bool() && j.as_bool() == v.b;
    case 2: return j.is_number() && j.is_int() && j.as_i64() == v.i && j.as_double() == (double)v.i;
    case 3: { if (!j.is_number() || j.is_int()) return false; double x = j.as_double(); return memcmp(&x, &v.d, 8) == 0; }
    case 4: return j.is_string() && j.as_string() == v.s;
    case 5:
        if (!j.is_array() || j.size() != v.items.size()) return false;
        for (size_t k = 0; k < v.items.size(); k++)
            if (!same(v.items[k], j.at(k))) return false;
        return true;
    default:
        if (!j.is_object() || j.size() != v.items.size()) return false;
        for (size_t k = 0; k < v.items.size(); k++) {
            if (j.key(k) != v.keys[k].s || j.find(v.keys[k].s) != &j.at(k) || !same(v.items[k], j.at(k))) return false;
            if (j.find(v.keys[k].s + "?") != nullptr || j.find(v.keys[k].s.substr(0, v.keys[k].s.size() - 1)) != nullptr) return false;
        }
        return true;
    }
}

static size_t count_key(const Json& j, const char* name) {
    size_t n = 0;
    if (j.is_object()) {
        for (size_t k = 0; k < j.size(); k++) {
            if (j.key(k) == name) n++;
            n += count_key(j.at(k), name);
        }
    } else if (j.is_array()) {
        for (size_t k = 0; k < j.size(); k++) n += count_key(j.at(k), name);
    }
    return n;
}

// every engine tensor of two loads of the same block must be identical
static bool same_mat(const HostMat& a, const HostMat& b) { return a.kind == b.kind && a.rows == b.rows && a.cols == b.cols && a.w == b.w && a.s == b.s; }
static bool same_block(const BlockHost& a, const BlockHost& b) {
    return memcmp(&a.c_mix, &b.c_mix, sizeof a.c_mix) == 0 && memcmp(&a.c_ffn, &b.c_ffn, sizeof a.c_ffn) == 0 && memcmp(a.r_sc, b.r_sc, sizeof a.r_sc) == 0 &&
           a.g_mix == b.g_mix && a.g_ffn == b.g_ffn && a.g_sc == b.g_sc && same_mat(a.gdp.wqkvg, b.gdp.wqkvg) && same_mat(a.gdp.wdb, b.gdp.wdb) &&
           same_mat(a.gdp.wo, b.gdp.wo) && a.gdp.conv == b.gdp.conv && a.gdp.negA == b.gdp.negA && a.gdp.dt_bias == b.gdp.dt_bias && a.gdp.onorm == b.gdp.onorm &&
           same_mat(a.att.wqkv, b.att.wqkv) && same_mat(a.att.wo, b.att.wo) && same_mat(a.att.idx_wq, b.att.idx_wq) && same_mat(a.att.idx_wkw, b.att.idx_wkw) &&
           a.att.qn_w == b.att.qn_w && a.att.qn_b == b.att.qn_b && a.att.kn_w == b.att.kn_w && a.att.kn_b == b.att.kn_b && same_mat(a.ffn.w1, b.ffn.w1) &&
           same_mat(a.ffn.w2, b.ffn.w2) && same_mat(a.moe.gate_down, b.moe.gate_down) && same_mat(a.moe.up, b.moe.up) && same_mat(a.moe.sw1, b.moe.sw1) &&
           same_mat(a.moe.sw2, b.moe.sw2) && a.moe.rbias == b.moe.rbias && a.moe.lnorm == b.moe.lnorm;
}

} // namespace adv

static void test_review(const std::string& root, const char* real_ckpt, const std::string& nc_root) {
    section("part 7: adversarial review tests (independent references)");
    int fails0 = fails;

    // ---- R1: the FP8 formula W byte = RNE_E4M3(clamp(W_bf16 / s, +-448)) against the independent quantiser, for every
    //          bf16 bit pattern under every E8M0 byte 0..254, and the decoded effective weight
    {
        const int cols = 65536;
        std::vector<u16> w((size_t)cols);
        for (int h = 0; h < cols; h++) w[(size_t)h] = (u16)h;
        std::vector<u8> sc((size_t)cols / 32), out((size_t)cols);
        const double* bt = adv::bf16_tab();
        size_t mism = 0, checked = 0, ties = 0, sat = 0, sub = 0;
        for (int sb = 0; sb < 255; sb++) {
            std::fill(sc.begin(), sc.end(), (u8)sb);
            std::fill(out.begin(), out.end(), (u8)0x55);
            fp8_encode(w.data(), sc.data(), 1, cols, out.data());
            double s = std::ldexp(1.0, sb - 127);
            for (int h = 0; h < cols; h++) {
                double x = bt[h];
                if (x != x) continue;                                 // NaN weights are rejected by the loaders (die case 14)
                double y = x / s;
                u8 want = adv::e4m3_encode(y);
                if (out[(size_t)h] != want) {
                    if (mism < 5) printf("  R1 mismatch: bf16 %04x, scale byte %d: module %02x, independent %02x\n", h, sb, out[(size_t)h], want);
                    mism++;
                }
                double a = std::fabs(y), v = adv::e4m3_value(want & 0x7F);
                if (a > 448.0) sat++;
                else if (a != v && a < 448.0) {
                    // the chosen value must be at least as close as both neighbours (nearest), and on an exact tie even
                    const double* mg = adv::e4m3_mags();
                    int c = want & 0x7F;
                    double dn = c > 0 ? std::fabs(a - mg[c - 1]) : 1e300, up = c < 126 ? std::fabs(a - mg[c + 1]) : 1e300, me = std::fabs(a - v);
                    if (me > dn || me > up) mism++;
                    if (me == dn || me == up) { ties++; if (c & 1) mism++; }
                }
                if (a != 0 && a < 0.015625) sub++;
                checked++;
            }
        }
        printf("R1 FP8 codes vs independent nearest-even quantiser: %zu (pattern, scale) pairs, %zu mismatches (%zu exact ties, %zu saturated, %zu in the subnormal range)\n",
               checked, mism, ties, sat, sub);
        EXPECT(mism == 0 && checked == (size_t)(65536 - 254) * 255 && ties > 1000 && sat > 1000 && sub > 1000);

        // make_linear + host_mat_get on a matrix with every scale exponent the format allows (1..254) and awkward shapes
        const int R = 5, C = 32 * 254;
        std::vector<u16> wm((size_t)R * C);
        std::vector<f32> qs((size_t)R * (C / 32));
        for (int r = 0; r < R; r++)
            for (int b = 0; b < C / 32; b++) {
                int ef = 1 + (b + r * 37) % 254;
                qs[(size_t)r * (C / 32) + (size_t)b] = bits_f32((u32)ef << 23);
                for (int j = 0; j < 32; j++) {
                    // weights around the block scale: |W / s| spread over 2^-12 .. 2^11 so that all code ranges occur
                    u64 rr = mix64((u64)(r * 1000003 + b * 131 + j));
                    int e = ef + (int)(rr % 24) - 12;
                    e = std::min(254, std::max(1, e));
                    u16 h = (u16)(((rr >> 8) & 1) << 15 | (u32)e << 7 | ((rr >> 16) & 0x7F));
                    if ((rr >> 30) % 61 == 0) h = (u16)(((rr >> 8) & 1) << 15);            // +-0
                    wm[((size_t)r * C) + (size_t)b * 32 + (size_t)j] = h;
                }
            }
        HostMat fm = make_linear(wm.data(), qs.data(), R, C, "review");
        size_t bad = 0;
        std::set<int> codes;
        for (int r = 0; r < R; r++)
            for (int c = 0; c < C; c++) {
                int ef = (int)((f32_bits(qs[(size_t)r * (C / 32) + (size_t)(c / 32)]) >> 23) & 0xFF);
                double s = std::ldexp(1.0, ef - 127);
                u8 want = adv::e4m3_encode(bt[wm[(size_t)r * C + (size_t)c]] / s);
                codes.insert(want);
                if (fm.w[(size_t)r * C + (size_t)c] != want || fm.s[(size_t)r * (C / 32) + (size_t)(c / 32)] != ef) bad++;
                double eff = adv::e4m3_value(want) * s;                       // exactly representable in fp32 or over/underflows like it
                f32 got = host_mat_get(fm, r, c);
                if ((double)got != (double)(f32)eff || std::signbit(got) != std::signbit(eff)) bad++;
            }
        printf("R1 make_linear / host_mat_get over all 254 scale exponents: %zu mismatches, %zu distinct codes produced\n", bad, codes.size());
        EXPECT(bad == 0 && codes.size() > 200);
    }

    // ---- R2: random JSON documents against an own serialiser
    {
        size_t bad = 0, bytes = 0, nodes_obj = 0;
        for (int doc = 0; doc < 400; doc++) {
            adv::Rng g{(u64)doc * 7919 + 17};
            adv::JV v = adv::gen_value(g, doc % 3 == 0 ? 0 : 3);
            if (doc % 3 == 0) { v = adv::JV{}; v.type = 6; int n = 1 + (int)g.below(60); for (int k = 0; k < n; k++) { v.keys.push_back(adv::gen_string(g, strf("#%d;", k))); v.items.push_back(adv::gen_value(g, 2)); } }
            std::string text;
            adv::serialise(v, text, g);
            bytes += text.size();
            Json j = Json::parse(text.data(), text.size());
            if (!adv::same(v, j)) { if (bad < 3) printf("  R2 mismatch in document %d (%zu bytes)\n", doc, text.size()); bad++; }
            nodes_obj += v.type == 6 ? v.items.size() : 0;
        }
        // keys that are prefixes of each other, with embedded NUL, in an indexed (> 12 members) object
        std::string s = "{";
        std::vector<std::string> keys;
        for (int k = 0; k < 40; k++) {
            std::string key(1 + (size_t)(k % 8), 'a');
            if (k >= 8) key += std::string(1, '\0') + std::string((size_t)(k / 8), (char)('a' + k % 3));
            if (k >= 24) key += strf("%d", k);
            keys.push_back(key);
            std::string spelled;
            for (char c : key) spelled += c ? std::string(1, c) : std::string("\\u0000");
            s += strf("%s\"%s\": %d", k ? "," : "", spelled.c_str(), k);
        }
        s += "}";
        Json o = Json::parse(s.data(), s.size());
        bool uniq = std::set<std::string>(keys.begin(), keys.end()).size() == keys.size();
        for (int k = 0; k < 40 && uniq; k++) {
            const Json* f = o.find(keys[(size_t)k]);
            if (!f || f->as_i64() != k) bad++;
            if (o.find(keys[(size_t)k] + std::string(1, '\0')) != nullptr) bad++;
        }
        EXPECT(uniq);
        // exact integers beyond 2^53, 19-digit boundaries, and depth exactly at the limit
        EXPECT(J("9007199254740993").as_i64() == 9007199254740993ll && J("-9007199254740993").as_i64() == -9007199254740993ll);
        EXPECT(J("1000000000000000000").as_i64() == 1000000000000000000ll && J("999999999999999999").is_int());
        EXPECT(!J("9223372036854775808").is_int() && J("9223372036854775808").as_double() == 9223372036854775808.0);
        EXPECT(!J("-9223372036854775809").is_int());
        EXPECT(J("1e18").as_i64() == 1000000000000000000ll && J("-0.0").as_double() == 0.0 && std::signbit(J("-0.0").as_double()));
        EXPECT(J("4.9e-324").as_double() == 4.9e-324 && J("1.7976931348623157e308").as_double() == 1.7976931348623157e308);
        EXPECT(J("0e0").as_double() == 0.0 && J("0E-0").as_double() == 0.0 && J("-0").is_int());
        { std::string d(256, '['); d += std::string(256, ']'); Json dj = J(d); EXPECT(dj.is_array() && dj.size() == 1); }
        printf("R2 JSON: 400 random documents (%.1f MB, %zu top-level object members), prefix / NUL keys, integer and depth limits: %zu mismatches\n",
               (double)bytes / 1048576.0, nodes_obj, bad);
        EXPECT(bad == 0);
    }

    // ---- R3: ModelConfig block table against an own scan of random valid patterns; params spellings
    {
        Tiny T;
        T.build(0);
        size_t bad = 0;
        for (int it = 0; it < 300; it++) {
            adv::Rng g{(u64)it + 4242};
            std::string pat;
            int nb = 1 + (int)g.below(30);
            for (int b = 0; b < nb; b++) {
                pat += g.below(3) ? 'M' : '*';
                u32 f = g.below(3);
                if (f) pat += f == 1 ? '-' : 'E';
            }
            std::string p = replaced(T.params, "\"hybrid_layer_pattern\": \"" + T.pattern + "\"", "\"hybrid_layer_pattern\": \"" + pat + "\"");
            p = replaced(p, strf("\"n_layers\": %d", (int)T.pattern.size()), strf("\"n_layers\": %d", (int)pat.size()));
            size_t s0 = p.find("\"sharing\": ["), s1 = p.find(']', s0);
            p.replace(s0, s1 - s0 + 1, "\"sharing\": null");
            ModelConfig c = ModelConfig::from_params(J(p));
            std::vector<adv::Blk> want = adv::blocks_of(pat);
            bool ok = c.n_slots == (int)pat.size() && c.n_blocks == (int)want.size() && c.blocks.size() == want.size() && c.block_of_slot.size() == pat.size() && c.pattern == pat;
            int ng = 0, na = 0, nm = 0, nd = 0;
            for (size_t b = 0; ok && b < want.size(); b++) {
                const BlockSpec& x = c.blocks[b];
                const adv::Blk& y = want[b];
                ok = x.mixer == y.mixer && x.ffn == y.ffn && x.mixer_slot == y.ms && x.ffn_slot == y.fs && x.gdp_ord == y.gdp_ord && x.att_ord == y.att_ord && x.moe_ord == y.moe_ord &&
                     c.block_of_slot[(size_t)y.ms] == (int)b && (y.fs < 0 || c.block_of_slot[(size_t)y.fs] == (int)b);
                ng += y.mixer == 'M'; na += y.mixer == '*'; nm += y.ffn == 'E'; nd += y.ffn == '-';
            }
            if (!ok || c.n_gdp != ng || c.n_att != na || c.n_moe != nm || c.n_dense != nd) bad++;
        }
        EXPECT(bad == 0);
        auto cfg_of = [&](const std::string& s) { return ModelConfig::from_params(J(s)); };
        // max_ctx = max(max_position_embeddings or 0, max_seq_len or 128000) (spec 01 §1.1)
        EXPECT(cfg_of(replaced(T.params, "\"max_seq_len\": 4096, ", "")).max_ctx == 128000);
        EXPECT(cfg_of(replaced(T.params, "\"max_seq_len\": 4096", "\"max_seq_len\": 0")).max_ctx == 128000);
        EXPECT(cfg_of(replaced(T.params, "\"max_seq_len\": 4096", "\"max_seq_len\": null, \"max_position_embeddings\": 1000")).max_ctx == 128000);
        EXPECT(cfg_of(replaced(T.params, "\"max_seq_len\": 4096", "\"max_position_embeddings\": 300000")).max_ctx == 300000);
        EXPECT(cfg_of(replaced(T.params, "\"max_seq_len\": 4096", "\"max_seq_len\": 200000, \"max_position_embeddings\": 1000")).max_ctx == 200000);
        // reference defaults (mistral.py:579-596): routed_scale 1.0, one shared expert, score-space bias
        ModelConfig d1 = cfg_of(replaced(replaced(replaced(T.params, "\"routed_scale\": 3.16, ", ""), "\"num_shared_experts\": 1, ", ""), "\"router_bias_space\": \"score\"", "\"zz_unused\": 0"));
        EXPECT(d1.routed_scale == 1.0f && d1.shared_hidden == d1.exp_hidden && d1.bias_in_score_space);
        // gdp.decay absent -> softplus with decay_lower_bound (None when absent)
        EXPECT(cfg_of(replaced(T.params, "\"decay\": {\"activation\": \"softplus\", \"lower_bound\": null}, ", "")).gdp_r == 3);
        // an mtp block that is null or {} means "no MTP head" (reference: `if isinstance(mtp, dict) and mtp`)
        {
            size_t m0 = T.params.find("\"mtp\":"), m1 = T.params.find("\"hybrid_layer_pattern\"");
            std::string a = T.params, b = T.params;
            a.replace(m0, m1 - m0, "\"mtp\": null, ");
            b.replace(m0, m1 - m0, "\"mtp\": {}, ");
            EXPECT(!cfg_of(a).has_mtp && !cfg_of(b).has_mtp);
        }
        // quantization absent or null is accepted (BF16 trunk presets)
        {
            size_t q0 = T.params.find("\"quantization\":"), q1 = T.params.find("\"converted\"");
            std::string a = T.params, b = T.params;
            a.erase(q0, q1 - q0);
            b.replace(q0, q1 - q0, "\"quantization\": null, ");
            EXPECT(cfg_of(a).dim == 96 && cfg_of(b).dim == 96);
        }
        printf("R3 config: 300 random patterns against an own block scan (%zu mismatches); max_ctx / default / optional-block rules: %s\n", bad, fails == fails0 ? "ok" : "FAIL");
    }

    // ---- R4: the tiny checkpoint through the own reader; alternative slot layout; infinite weight; long path spellings
    adv::Dims td{};
    {
        Tiny T;
        T.build(0);
        td = adv::Dims{T.dim, T.vocab, T.ffn_hidden, T.H, T.dk, T.dv, T.R, T.conv, T.ah, T.ahd, T.ih, T.idim, T.E, T.L, T.F, 0.1};
        struct Var { int mut; const char* dir; const char* what; };
        for (Var var : {Var{0, "/tl_tiny", "default layout"}, Var{102, "/tl_tiny_v3", "MoE ffn_norm / ffn_connection under the E slot"}}) {
            Tiny V;
            V.build(var.mut);
            std::string dir = root + var.dir;
            V.write(dir);
            Checkpoint ck = Checkpoint::open(dir);
            adv::RawCkpt raw;
            EXPECT(raw.open(dir));
            size_t bad = 0;
            for (int b = 0; b < ck.cfg.n_blocks; b++) bad += adv::check_block(ck, raw, V.pattern, b, td);
            bad += adv::check_mtp(ck, raw, V.pattern, td);
            bad += adv::check_embedding(ck, raw, td, {0, 1, 255, 511});
            HeadHost hh = load_head(ck);
            bad += adv::cmp_part(raw, hh.out, 0, "output", td.vocab, td.dim, false);
            bad += adv::cmp_vec(raw, "norm.weight", td.dim, hh.g_out);
            std::vector<f32> rl;
            if (!adv::raw_vec(raw, "wide_residual_readout.read_logit", 3, rl)) bad++;
            else
                for (size_t s = 0; s < 3; s++)
                    if (!adv::close_to(hh.r_out[s], 1.0 / (1.0 + std::exp(-(double)rl[s])))) bad++;
            if (var.mut == 102) {
                EXPECT(ck.block_name(2, "ffn_norm.weight") == "layers.4.ffn_norm.weight" && ck.block_name(2, "gate.weight") == "layers.3.gate.weight");
                EXPECT(unknown_tensors(ck).empty());
            }
            printf("R4 tiny checkpoint (%s) through the own reader: all %d blocks, MTP, head, embedding rows: %zu mismatches\n", var.what, ck.cfg.n_blocks, bad);
            EXPECT(bad == 0);
        }
        // an infinite stored weight saturates at +-448 (clamp of spec 01 §5.2); it is not a NaN and must not be fatal
        {
            Tiny V;
            V.build(110);
            std::string dir = root + "/tl_tiny_v3";
            V.write(dir);
            Checkpoint ck = Checkpoint::open(dir);
            BlockHost b0 = load_block(ck, 0);
            EXPECT(b0.ffn.w1.kind == MatKind::FP8 && b0.ffn.w1.w[5] == 0x7E && b0.ffn.w1.w[6] == 0xFE);
            adv::RawCkpt raw;
            EXPECT(raw.open(dir) && adv::cmp_part(raw, b0.ffn.w1, 0, "layers.1.ffn.ffn.w1", td.ffn_hidden, td.dim, true) == 0);
        }
        // path spellings: backslashes, a trailing separator, and a spelling longer than MAX_PATH that normalises to the
        // same short directory ("/./" segments): the Win32 long-path prefix must not switch normalisation off
        {
            std::string dir = root + "/tl_tiny";
            std::string back = dir;
            for (char& ch : back)
                if (ch == '/') ch = '\\';
            Checkpoint c1 = Checkpoint::open(back + "\\");
            EXPECT(c1.cfg.dim == 96 && c1.tensors().size() > 400);
            std::string dotted = root;
            while (dotted.size() < 300) dotted += "/.";
            dotted += "/tl_tiny";
            EXPECT(file_exists(dotted + "/params.json"));
            EXPECT(file_exists(root + "/tl_tiny/../tl_tiny/./params.json"));
            std::vector<char> pbuf;
            EXPECT(read_file(dotted + "/params.json", pbuf) && pbuf.size() > 100);
            Checkpoint c2 = Checkpoint::open(dotted);
            std::vector<f32> e1(96), e2(96);
            read_embedding(c1, 7, e1.data());
            read_embedding(c2, 7, e2.data());
            EXPECT(c2.cfg.dim == 96 && e1 == e2);
            EXPECT(!file_exists(dotted + "/no_such_file.json") && !file_exists(dotted));       // a directory is not a file
            printf("R4 path spellings (backslashes, trailing separator, %zu-character dotted path): %s\n", dotted.size(), fails == fails0 ? "ok" : "FAIL");
        }
    }

    // ---- R5: loaders called from several threads at once (each loader also runs its own worker threads)
    {
        Checkpoint ck = Checkpoint::open(root + "/tl_tiny");
        std::vector<BlockHost> base;
        for (int b = 0; b < ck.cfg.n_blocks; b++) base.push_back(load_block(ck, b));
        std::vector<std::vector<ExpertLoc>> locs;
        for (int o = 0; o <= ck.cfg.n_moe; o++) locs.push_back(expert_locs(ck, o));
        MtpHost mbase = load_mtp(ck);
        std::atomic<int> tbad{0};
        std::vector<std::thread> th;
        for (int w = 0; w < 8; w++)
            th.emplace_back([&, w] {
                Checkpoint mine = ck;                                   // handle copies share the open files
                for (int it = 0; it < 40; it++) {
                    int b = (int)(mix64((u64)w * 131 + (u64)it) % (u64)ck.cfg.n_blocks);
                    BlockHost x = load_block(it & 1 ? mine : ck, b);
                    if (!adv::same_block(x, base[(size_t)b])) tbad++;
                    int o = (int)(mix64((u64)w * 17 + (u64)it) % (u64)(ck.cfg.n_moe + 1));
                    std::vector<ExpertLoc> l = expert_locs(mine, o);
                    for (size_t e = 0; e < l.size(); e++)
                        if (l[e].shard != locs[(size_t)o][e].shard || l[e].offset != locs[(size_t)o][e].offset) tbad++;
                    if (it % 10 == 0) {
                        MtpHost m = load_mtp(mine);
                        if (!adv::same_mat(m.lin, mbase.lin) || !adv::same_block(m.blk, mbase.blk)) tbad++;
                    }
                }
            });
        for (auto& x : th) x.join();
        printf("R5 8 threads x 40 concurrent load_block / expert_locs / load_mtp calls: %d mismatches\n", tbad.load());
        EXPECT(tbad.load() == 0);
    }

    // ---- R6: the REAL checkpoint through the own reader (one block of each kind incl. the last MoE block, MTP head,
    //          embedding rows). output.weight is not loaded here (1.6 GB; part 5 checks it).
    if (real_ckpt) {
        const std::string nano = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";       // spec 02 §1.2
        adv::Dims nd{3072, 262144, 12288, 24, 128, 64, 3, 4, 16, 256, 4, 128, 512, 768, 4096, 0.1};                // DESIGN.md §1, inventory
        Checkpoint ck = Checkpoint::open(real_ckpt, nc_root + "/assets/params.nano.json");
        adv::RawCkpt raw;
        EXPECT(raw.open(real_ckpt) && raw.hdr.size() == 4);
        Timer t;
        size_t bad = 0;
        EXPECT(ck.cfg.pattern == nano);
        for (int b : {0, 2, 3, 37}) {
            size_t x = adv::check_block(ck, raw, nano, b, nd);
            printf("R6 real block %2d through the own reader + independent quantiser: %zu mismatches (%.1f s)\n", b, x, t.sec());
            bad += x;
            t.reset();
        }
        bad += adv::check_mtp(ck, raw, nano, nd);
        bad += adv::check_embedding(ck, raw, nd, {0, 1, 2, 12345, 131071, 262143});
        // offsets of the inventory (docs/ckpt_inventory.txt "top-level tensors", [begin, end) relative to the data section)
        adv::RawTensor out_t, emb_t;
        EXPECT(raw.locate("output.weight", out_t) && out_t.shard == 3 && out_t.abs == raw.data0[3] + 12621312ull && out_t.nbytes == 1623234048ull - 12621312ull);
        EXPECT(raw.locate("tok_embeddings.weight", emb_t) && emb_t.shard == 2 && emb_t.abs == raw.data0[2] + 1370283804ull);
        const TensorInfo& oi = ck.get("output.weight");
        EXPECT(oi.shard == out_t.shard && oi.offset == out_t.abs && oi.nbytes == out_t.nbytes);
        // every tensor of the module's map: offset, size and shard equal the textual scan of the headers (sampled)
        size_t off_bad = 0, sampled = 0;
        for (size_t k = 0; k < ck.tensors().size(); k += 97) {
            const TensorInfo& ti = ck.tensors()[k];
            adv::RawTensor rt;
            if (!raw.locate(ti.name, rt) || rt.shard != ti.shard || rt.abs != ti.offset || rt.nbytes != ti.nbytes || rt.shape != ti.shape || rt.dtype != dtype_name(ti.dtype)) off_bad++;
            sampled++;
        }
        printf("R6 MTP head, 6 embedding rows, %zu sampled name -> (shard, offset, size, shape, dtype) entries: %zu + %zu mismatches (%.1f s)\n", sampled, bad, off_bad, t.sec());
        EXPECT(bad == 0 && off_bad == 0);
        // the checkpoint's own params.json (when it is there): must give exactly the configuration of the stand-in
        // assets/params.nano.json that the rest of the project was developed against
        {
            std::string real_params = std::string(real_ckpt) + "/params.json";
            if (file_exists(real_params)) {
                ModelConfig a = ModelConfig::from_params(Json::parse_file(real_params));
                ModelConfig s = ModelConfig::from_params(Json::parse_file(nc_root + "/assets/params.nano.json"));
                bool same_cfg = a.dim == s.dim && a.vocab == s.vocab && a.n_slots == s.n_slots && a.n_blocks == s.n_blocks && a.n_streams == s.n_streams &&
                                a.norm_eps == s.norm_eps && a.max_forget == s.max_forget && a.act_clamp == s.act_clamp && a.ffn_hidden == s.ffn_hidden &&
                                a.gdp_heads == s.gdp_heads && a.gdp_dk == s.gdp_dk && a.gdp_dv == s.gdp_dv && a.gdp_r == s.gdp_r && a.gdp_conv == s.gdp_conv &&
                                a.att_heads == s.att_heads && a.att_head_dim == s.att_head_dim && a.idx_heads == s.idx_heads && a.idx_dim == s.idx_dim &&
                                a.idx_topk == s.idx_topk && a.idx_eps == s.idx_eps && a.n_experts == s.n_experts && a.top_k == s.top_k && a.latent == s.latent &&
                                a.exp_hidden == s.exp_hidden && a.shared_hidden == s.shared_hidden && a.routed_scale == s.routed_scale &&
                                a.bias_in_score_space == s.bias_in_score_space && a.has_mtp == s.has_mtp && a.pattern == s.pattern && a.max_ctx == s.max_ctx &&
                                a.mtp_depth == s.mtp_depth && a.block_of_slot == s.block_of_slot;
                EXPECT(same_cfg && a.pattern == nano && ck.cfg.pattern == nano);
                printf("R6 params.json of the checkpoint directory: accepted, configuration identical to assets/params.nano.json: %s\n", same_cfg ? "ok" : "FAIL");
            } else {
                printf("R6 params.json is not in the checkpoint directory: comparison with the stand-in skipped\n");
            }
        }
        // the real tekken.json (when it is there): the 33 MB document the parser was specified for. Structure counts are
        // taken from the raw text with plain substring counting.
        {
            std::string tk = std::string(real_ckpt) + "/tekken.json";
            std::vector<char> rawtk;
            if (read_file(tk, rawtk)) {
                Timer tj;
                Json doc = Json::parse(rawtk.data(), rawtk.size());
                double ms_parse = tj.ms();
                tj.reset();
                Json doc2 = Json::parse_file(tk);
                double ms_file = tj.ms();
                auto count = [&](const char* needle) {
                    size_t n = 0, len = strlen(needle);
                    const char* p = rawtk.data();
                    const char* end = p + rawtk.size();
                    while (p + len <= end) {
                        const char* q = (const char*)memchr(p, needle[0], (size_t)(end - p) - len + 1);
                        if (!q) break;
                        if (memcmp(q, needle, len) == 0) {
                            // a key is followed by ':'; the same characters at the end of a string VALUE (the token text
                            // quote-r-a-n-k is spelled with an escaped quote and ends with the closing quote) are followed by ',' or '}'
                            const char* a = q + len;
                            while (a < end && (*a == ' ' || *a == '\n' || *a == '\r' || *a == '\t')) a++;
                            if (a < end && *a == ':') n++;
                        }
                        p = q + 1;
                    }
                    return n;
                };
                const Json* vocab = doc.find("vocab");
                const Json* cfgj = doc.find("config");
                size_t n_vocab = vocab && vocab->is_array() ? vocab->size() : 0;
                // every key of the raw text must be a key of the DOM and vice versa
                size_t tb = count("\"token_bytes\""), rk = count("\"rank\"");
                size_t tb_dom = adv::count_key(doc, "token_bytes"), rk_dom = adv::count_key(doc, "rank");
                bool ok = vocab && cfgj && n_vocab > 0 && tb == tb_dom && rk == rk_dom && tb_dom >= n_vocab && doc2.at("vocab").size() == n_vocab &&
                          adv::count_key(doc2, "rank") == rk;
                size_t bad_rank = 0, empty_bytes = 0;
                for (size_t k = 0; ok && k < n_vocab; k++) {
                    const Json& e = vocab->at(k);
                    if (!e.is_object() || !e.at("rank").is_int() || e.at("rank").as_i64() != (i64)k) bad_rank++;
                    else if (e.at("token_bytes").as_string().empty()) empty_bytes++;
                }
                // rank 0 is the NUL byte ("AA==") spelled \u0000 in token_str: the escape must decode to one 0x00 character
                bool nul_ok = ok && vocab->at(0).at("token_bytes").as_string() == "AA==" && vocab->at(0).find("token_str") &&
                              (vocab->at(0).at("token_str").is_null() ||
                               (!vocab->at(0).at("token_str").as_string().empty() && vocab->at(0).at("token_str").as_string()[0] == '\0'));
                i64 declared = cfgj && cfgj->find("default_vocab_size") ? cfgj->at("default_vocab_size").as_i64() : -1;
                size_t n_special = doc.find("special_tokens") && doc.at("special_tokens").is_array() ? doc.at("special_tokens").size() : 0;
                printf("R6 real tekken.json: %.1f MB parsed in %.0f ms (parse_file %.0f ms); %zu vocab entries, %zu special tokens, default_vocab_size %lld; "
                       "\"token_bytes\" keys raw / DOM %zu / %zu, \"rank\" keys %zu / %zu; ranks in order: %s; working set with both DOMs %.0f MB\n",
                       (double)rawtk.size() / 1048576.0, ms_parse, ms_file, n_vocab, n_special, (long long)declared, tb, tb_dom, rk, rk_dom, bad_rank ? "FAIL" : "ok",
                       cur_ws_mb());
                EXPECT(ok && bad_rank == 0 && empty_bytes == 0 && nul_ok);
                EXPECT(ms_parse < 1000.0 && ms_file < 1000.0);
                EXPECT(declared == nd.vocab);
                EXPECT(cfgj && cfgj->at("pattern").as_string().find("\\p{L}") != std::string::npos);      // "\\p{L}" in the file = \p{L}
            } else {
                printf("R6 tekken.json is not in the checkpoint directory: real-file JSON test skipped\n");
            }
        }
        // the head: all 1.61 GB of output.weight against a streamed read through the own reader (one copy in memory)
        {
            t.reset();
            HeadHost h = load_head(ck);
            size_t hb = 0;
            if (h.out.kind != MatKind::BF16 || h.out.rows != nd.vocab || h.out.cols != nd.dim || h.out.w.size() != out_t.nbytes || !h.out.s.empty()) hb++;
            else {
                const size_t chunk = (size_t)32 << 20;
                for (u64 off = 0; off < out_t.nbytes; off += chunk) {
                    size_t n = (size_t)std::min<u64>(chunk, out_t.nbytes - off);
                    std::vector<u8> buf = raw.read_at(out_t.shard, out_t.abs + off, n);
                    if (memcmp(buf.data(), h.out.w.data() + off, n) != 0) hb++;
                }
            }
            hb += adv::cmp_vec(raw, "norm.weight", nd.dim, h.g_out);
            std::vector<f32> rl;
            if (!adv::raw_vec(raw, "wide_residual_readout.read_logit", 3, rl)) hb++;
            else
                for (size_t s = 0; s < 3; s++)
                    if (!adv::close_to(h.r_out[s], 1.0 / (1.0 + std::exp(-(double)rl[s])))) hb++;
            printf("R6 load_head: output.weight (%.2f GB), norm.weight, r_out against the own reader: %zu mismatches (%.1f s); peak working set %.0f MB\n",
                   (double)out_t.nbytes / 1e9, hb, t.sec(), peak_ws_mb());
            EXPECT(hb == 0 && peak_ws_mb() < 2048.0);
        }
    } else {
        printf("R6 real checkpoint through the own reader: SKIPPED (no checkpoint)\n");
    }
    printf("review tests: %s (%d review notes)\n", fails == fails0 ? "ok" : "FAIL", adv::g_notes);
}

int main(int argc, char** argv) {
    std::string exe = exe_path();
    std::string root = dir_of(exe);          // scratch files go next to the executable (build/)
    if (argc >= 3 && std::string(argv[1]) == "--die") {
        run_die_case(atoi(argv[2]), root);
        printf("NOT DEAD\n");
        return 0;
    }
    bool no_real = argc >= 2 && std::string(argv[1]) == "--no-real";
    const char* env_root = getenv("NC_ROOT");
    std::string nc_root = env_root ? env_root : dir_of(root);
    if (argc >= 5 && std::string(argv[1]) == "--dump") return dump_blocks(argv[2], argv[3], argv[4], argc >= 6 ? argv[5] : "");
    if (argc >= 2 && std::string(argv[1]) == "--all") {
        const char* dir = getenv("NC_CKPT");
        if (!dir) die("--all needs NC_CKPT");
        return bench_all(dir, nc_root, argc >= 3 && std::string(argv[2]) == "verify");
    }

    test_json(root);
    test_start_dir(root);
    test_fp8();
    test_tiny(root);
    test_fatal(exe, root);
    const char* env_ckpt = getenv("NC_CKPT");
    bool real_done = false;
    if (no_real) {
        printf("\n=== part 5: REAL checkpoint: SKIPPED (--no-real) ===\n");
    } else if (!env_ckpt || !file_exists(std::string(env_ckpt) + "/consolidated.safetensors.index.json")) {
        printf("\n=== part 5: REAL checkpoint: SKIPPED — NC_CKPT is not set or holds no checkpoint. THE REAL-CHECKPOINT TESTS DID NOT RUN. ===\n");
    } else {
        test_real(env_ckpt, nc_root);
        real_done = true;
    }
    test_ref_tiny(root + "/tl_reftiny");
    test_review(root, real_done ? env_ckpt : nullptr, nc_root);
    printf("\nreal checkpoint tests: %s\n", real_done ? "run" : "NOT RUN");
    printf("ALL: %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
