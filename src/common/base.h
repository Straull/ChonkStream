// base.h — shared primitives for the ChonkStream engine. Header-only, no dependencies beyond libc/libc++.
// Number formats here are normative for the whole engine (see docs/spec/01-checkpoint-and-quant-formats.md).
#pragma once
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace nc {

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
typedef int32_t i32;
typedef int64_t i64;
typedef float f32;

// ------------------------------------------------------------------ errors / logging
// die() ends the process. Not on a thread where a SoftErrors lives: there it throws a FatalError with the same text. nc serve has
// one around everything that only reads a request (its JSON, its texts, its pictures): one bad request must never end the server
// for everybody. Never around work of the engine on its state: after an error there nothing can go on.
struct FatalError : std::runtime_error { using std::runtime_error::runtime_error; };
inline thread_local int g_soft_errors = 0;
struct SoftErrors {
    SoftErrors() { g_soft_errors++; }
    ~SoftErrors() { g_soft_errors--; }
    SoftErrors(const SoftErrors&) = delete;
    SoftErrors& operator=(const SoftErrors&) = delete;
};
[[noreturn]] inline void die(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    if (g_soft_errors > 0) {
        char b[1024];
        vsnprintf(b, sizeof b, fmt, ap);
        va_end(ap);
        fprintf(stderr, "error: %s\n", b);
        throw FatalError(b);
    }
    fprintf(stderr, "fatal: ");
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    va_end(ap);
    fflush(stderr);
    exit(1);
}
#define NC_CHECK(cond, ...) \
    do { if (!(cond)) ::nc::die("%s:%d: check failed: %s — " __VA_ARGS__, __FILE__, __LINE__, #cond); } while (0)
#define NC_ASSERT(cond) \
    do { if (!(cond)) ::nc::die("%s:%d: assertion failed: %s", __FILE__, __LINE__, #cond); } while (0)

inline std::string strf(const char* fmt, ...) {
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int n = vsnprintf(nullptr, 0, fmt, ap);
    va_end(ap);
    std::string s(n > 0 ? n : 0, '\0');
    if (n > 0) vsnprintf(s.data(), (size_t)n + 1, fmt, ap2);
    va_end(ap2);
    return s;
}

// ------------------------------------------------------------------ time
struct Timer {
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    void reset() { t0 = std::chrono::steady_clock::now(); }
    double sec() const { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }
    double ms() const { return sec() * 1e3; }
    double us() const { return sec() * 1e6; }
};

// ------------------------------------------------------------------ aligned memory
inline void* aligned_malloc(size_t bytes, size_t align = 64) {
    void* p = _aligned_malloc(bytes ? bytes : align, align);
    if (!p) die("out of memory (%zu bytes)", bytes);
    return p;
}
inline void aligned_free(void* p) { _aligned_free(p); }

// ------------------------------------------------------------------ bit casts
inline u32 f32_bits(f32 x) { u32 u; memcpy(&u, &x, 4); return u; }
inline f32 bits_f32(u32 u) { f32 x; memcpy(&x, &u, 4); return x; }

// ------------------------------------------------------------------ bfloat16
// bf16 = the upper 16 bits of an IEEE float32.
inline f32 bf16_to_f32(u16 h) { return bits_f32((u32)h << 16); }
// round-to-nearest-even, NaN preserved as a quiet NaN
inline u16 f32_to_bf16(f32 x) {
    u32 u = f32_bits(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (u16)((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (u16)(u >> 16);
}
inline f32 round_bf16(f32 x) { return bf16_to_f32(f32_to_bf16(x)); }

// ------------------------------------------------------------------ FP8 E4M3 (OCP / torch float8_e4m3fn)
// byte = s eeee mmm ; E==0: (-1)^s * (m/8) * 2^-6 ; else (-1)^s * (1 + m/8) * 2^(E-7) ; 0x7F / 0xFF = NaN.
// Largest finite magnitude: 0x7E = 1.75 * 2^8 = 448.
inline f32 e4m3_to_f32(u8 b) {
    u32 s = b >> 7, e = (b >> 3) & 15, m = b & 7;
    if ((b & 0x7F) == 0x7F) return bits_f32(0x7FC00000u);
    f32 v = e == 0 ? (f32)m * (1.0f / 512.0f) : std::ldexp(1.0f + (f32)m * 0.125f, (int)e - 7);
    return s ? -v : v;
}
// round-to-nearest-even, saturating at +-448 (never produces the NaN code); NaN input -> 0x7F
inline u8 f32_to_e4m3(f32 x) {
    if (x != x) return 0x7F;
    u8 s = std::signbit(x) ? 0x80 : 0;
    f32 a = std::fabs(x);
    if (a >= 448.0f) return s | 0x7E;
    // subnormal grid: multiples of 2^-9 up to 7 * 2^-9 ; normals start at 2^-6
    if (a < 0.015625f) {
        f32 q = std::nearbyint(a * 512.0f);          // RNE under the default rounding mode
        if (q >= 8.0f) return s | 0x08;               // rounds up to 2^-6 (E=1, m=0)
        return s | (u8)q;
    }
    int e;
    f32 fr = std::frexp(a, &e);                       // a = fr * 2^e, fr in [0.5, 1)
    f32 mant = fr * 2.0f;                             // [1, 2)
    int ex = e - 1;                                   // a = mant * 2^ex
    f32 q = std::nearbyint((mant - 1.0f) * 8.0f);     // 0..8
    if (q >= 8.0f) { q = 0.0f; ex += 1; }
    int E = ex + 7;
    if (E > 15 || (E == 15 && q > 6.0f)) return s | 0x7E;
    return s | (u8)(E << 3) | (u8)q;
}

// ------------------------------------------------------------------ E8M0 power-of-two scales
// byte b encodes 2^(b - 127), i.e. the biased exponent field of the float32 scale.
inline f32 e8m0_to_f32(u8 b) { return std::ldexp(1.0f, (int)b - 127); }
// exact power-of-two float -> byte ; returns false if x is not a positive normal power of two
inline bool f32_pow2_to_e8m0(f32 x, u8* out) {
    u32 u = f32_bits(x);
    if ((u & 0x807FFFFFu) != 0) return false;
    u32 e = u >> 23;
    if (e == 0 || e == 255) return false;
    *out = (u8)e;
    return true;
}

// ------------------------------------------------------------------ MXFP4 (E2M1 codes + E8M0 block scales)
// code bit3 = sign, bits 2..0 index the magnitude table. Element c of a row lives in byte c>>1:
// even c in the LOW nibble, odd c in the HIGH nibble. One scale byte per 32 consecutive input columns of a row.
static const f32 MXFP4_MAG[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
inline f32 mxfp4_code_to_f32(u8 code) { f32 v = MXFP4_MAG[code & 7]; return (code & 8) ? -v : v; }
inline u8 mxfp4_get_code(const u8* row_codes, size_t c) { u8 b = row_codes[c >> 1]; return (c & 1) ? (b >> 4) : (b & 0x0F); }
inline f32 mxfp4_weight(const u8* row_codes, const u8* row_scales, size_t c) {
    return mxfp4_code_to_f32(mxfp4_get_code(row_codes, c)) * e8m0_to_f32(row_scales[c >> 5]);
}

// ------------------------------------------------------------------ model activation
// act(a) = relu(16 * tanh(a / 16))^2 : tanh soft-clamp, then ReLU, then square. Range [0, 256).
inline f32 clamped_relu2(f32 a, f32 clamp = 16.0f) {
    if (!(a > 0.0f)) return 0.0f;
    f32 c = clamp * std::tanh(a / clamp);
    return c * c;
}
inline f32 sigmoidf(f32 x) { return 1.0f / (1.0f + std::exp(-x)); }
inline f32 siluf(f32 x) { return x / (1.0f + std::exp(-x)); }
inline f32 softplusf(f32 x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }

} // namespace nc
