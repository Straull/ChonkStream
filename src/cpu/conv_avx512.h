// conv_avx512.h - byte and dword transposes shared by the record converters (cpuexp_avx512.cpp, compact_avx512.cpp).
// Only for translation units compiled with the AVX-512 sets (build.ps1: *_avx512.cpp).
#pragma once
#include <immintrin.h>

#include "../common/base.h"
#include "expert_kernel.h"

namespace nc::conv512 {
namespace {

using ek::NB1;

#define NC_INL inline __attribute__((always_inline))

NC_INL __m512i sel(__m512i mask, __m512i a, __m512i b) { return _mm512_ternarylogic_epi64(mask, a, b, 0xCA); }
NC_INL __m512i ld(const u8* p) { return _mm512_loadu_si512((const void*)p); }
NC_INL void put(u8* p, __m512i v, bool nt) {
    if (nt) _mm512_stream_si512((__m512i*)p, v);
    else _mm512_storeu_si512((void*)p, v);
}

NC_INL void lanes4x4(__m512i x0, __m512i x1, __m512i x2, __m512i x3, __m512i& o0, __m512i& o1, __m512i& o2, __m512i& o3) {
    const __m512i a = _mm512_shuffle_i32x4(x0, x1, 0x44), b = _mm512_shuffle_i32x4(x0, x1, 0xEE);
    const __m512i c = _mm512_shuffle_i32x4(x2, x3, 0x44), d = _mm512_shuffle_i32x4(x2, x3, 0xEE);
    o0 = _mm512_shuffle_i32x4(a, c, 0x88);
    o1 = _mm512_shuffle_i32x4(a, c, 0xDD);
    o2 = _mm512_shuffle_i32x4(b, d, 0x88);
    o3 = _mm512_shuffle_i32x4(b, d, 0xDD);
}

NC_INL void tr16_dwords(const __m512i* r, __m512i* o) {
    __m512i a[16], b[16];
    for (int p = 0; p < 8; p++) {
        a[2 * p] = _mm512_unpacklo_epi32(r[2 * p], r[2 * p + 1]);
        a[2 * p + 1] = _mm512_unpackhi_epi32(r[2 * p], r[2 * p + 1]);
    }
    for (int qd = 0; qd < 4; qd++)
        for (int h = 0; h < 2; h++) {
            b[4 * qd + 2 * h] = _mm512_unpacklo_epi64(a[4 * qd + h], a[4 * qd + 2 + h]);
            b[4 * qd + 2 * h + 1] = _mm512_unpackhi_epi64(a[4 * qd + h], a[4 * qd + 2 + h]);
        }
    for (int c4 = 0; c4 < 4; c4++) lanes4x4(b[c4], b[4 + c4], b[8 + c4], b[12 + c4], o[c4], o[4 + c4], o[8 + c4], o[12 + c4]);
}

NC_INL void tr16_bytes(const __m512i* r, __m512i* o) {
    __m512i a[16], b[16];
    for (int p = 0; p < 8; p++) {
        a[2 * p] = _mm512_unpacklo_epi8(r[2 * p], r[2 * p + 1]);
        a[2 * p + 1] = _mm512_unpackhi_epi8(r[2 * p], r[2 * p + 1]);
    }
    for (int qd = 0; qd < 4; qd++)
        for (int h = 0; h < 2; h++) {
            b[4 * qd + 2 * h] = _mm512_unpacklo_epi16(a[4 * qd + h], a[4 * qd + 2 + h]);
            b[4 * qd + 2 * h + 1] = _mm512_unpackhi_epi16(a[4 * qd + h], a[4 * qd + 2 + h]);
        }
    for (int o8 = 0; o8 < 2; o8++)
        for (int cq = 0; cq < 4; cq++) {
            a[8 * o8 + 2 * cq] = _mm512_unpacklo_epi32(b[8 * o8 + cq], b[8 * o8 + 4 + cq]);
            a[8 * o8 + 2 * cq + 1] = _mm512_unpackhi_epi32(b[8 * o8 + cq], b[8 * o8 + 4 + cq]);
        }
    for (int ce = 0; ce < 8; ce++) {
        o[2 * ce] = _mm512_unpacklo_epi64(a[ce], a[8 + ce]);
        o[2 * ce + 1] = _mm512_unpackhi_epi64(a[ce], a[8 + ce]);
    }
}

NC_INL void tr64_bytes(const __m512i* in, __m512i* out) {
    __m512i t[4][16];
    for (int g = 0; g < 4; g++) tr16_bytes(in + 16 * g, t[g]);
    for (int k = 0; k < 16; k++) lanes4x4(t[0][k], t[1][k], t[2][k], t[3][k], out[k], out[16 + k], out[32 + k], out[48 + k]);
}

NC_INL void touch(const u8* p, size_t n) {
    __m512i a = _mm512_setzero_si512();
    for (size_t k = 0; k + 64 <= n; k += 64) a = _mm512_xor_si512(a, ld(p + k));
    volatile int sink = _mm512_cvtsi512_si32(a);
    (void)sink;
}

struct Tables {
    alignas(64) u8 sc_fwd[64];
    alignas(64) u8 sc_inv[64];
    alignas(64) i32 row24[16];
    constexpr Tables() : sc_fwd(), sc_inv(), row24() {
        for (int j = 0; j < 4; j++)
            for (int L = 0; L < 16; L++) { sc_fwd[16 * j + L] = (u8)(4 * L + j); sc_inv[4 * L + j] = (u8)(16 * j + L); }
        for (int L = 0; L < 16; L++) row24[L] = L * NB1;
    }
};
constexpr Tables TB{};

NC_INL __m512i w1_nib_fwd(__m512i v) {
    const __m512i cl = _mm512_set1_epi64(0x2C2824200C080400ll), ch = _mm512_set1_epi64(0x3834302C1814100Cll);
    return sel(_mm512_set1_epi8(0x0F), _mm512_multishift_epi64_epi8(cl, v), _mm512_multishift_epi64_epi8(ch, v));
}
NC_INL __m512i w1_nib_inv(__m512i v) {
    const __m512i cl = _mm512_set1_epi64(0x3424302014041000ll), ch = _mm512_set1_epi64(0x3828342418081404ll);
    return sel(_mm512_set1_epi8(0x0F), _mm512_multishift_epi64_epi8(cl, v), _mm512_multishift_epi64_epi8(ch, v));
}

} // namespace
} // namespace nc::conv512
