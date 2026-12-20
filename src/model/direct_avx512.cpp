// direct_avx512.cpp — AVX-512 MXFP4 matvec for DirectProvider (separate AVX-512 translation unit).
#include "direct_avx512.h"

#include <immintrin.h>
#include <mutex>

#pragma clang fp contract(off)

namespace nc {

void mv_mxfp4_avx512(const u8* codes, const u8* scales, int rows, int cols, const f32* xe, const f32* xo, f32* y) {
    static f32 scale_tab[256];
    static std::once_flag once;
    std::call_once(once, [] { for (int b = 0; b < 256; b++) scale_tab[b] = e8m0_to_f32((u8)b); });
    const __m512 tab = _mm512_setr_ps(0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f);
    const __m512i m15 = _mm512_set1_epi32(15);
    const int nb = cols / 32;
    for (int r = 0; r < rows; r++) {
        const u8* c = codes + (size_t)r * (size_t)(cols / 2);
        const u8* s = scales + (size_t)r * (size_t)nb;
        __m512 tot = _mm512_setzero_ps();
        for (int b = 0; b < nb; b++) {
            __m512i v = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(c + (size_t)b * 16)));
            __m512 lo = _mm512_permutexvar_ps(_mm512_and_si512(v, m15), tab);       // even columns (low nibbles)
            __m512 hi = _mm512_permutexvar_ps(_mm512_srli_epi32(v, 4), tab);        // odd columns (high nibbles)
            __m512 a = _mm512_mul_ps(lo, _mm512_loadu_ps(xe + (size_t)b * 16));
            a = _mm512_fmadd_ps(hi, _mm512_loadu_ps(xo + (size_t)b * 16), a);
            tot = _mm512_fmadd_ps(a, _mm512_set1_ps(scale_tab[s[b]]), tot);
        }
        y[r] = _mm512_reduce_add_ps(tot);
    }
}

} // namespace nc
