// direct_avx2.cpp — AVX2 MXFP4 matvec for DirectProvider (compiled with -march=x86-64-v3).
// Matches mv_mxfp4_avx512 bit for bit: exact 16-entry MXFP4 decode (including -0.0f), exact FMA placements,
// and the exact same 16-lane pairwise tree reduction order as clang's _mm512_reduce_add_ps.
#include "direct_avx2.h"

#include <immintrin.h>
#include <mutex>

#pragma clang fp contract(off)

namespace nc {

void mv_mxfp4_avx2(const u8* codes, const u8* scales, int rows, int cols, const f32* xe, const f32* xo, f32* y) {
    static f32 scale_tab[256];
    static std::once_flag once;
    std::call_once(once, [] { for (int b = 0; b < 256; b++) scale_tab[b] = e8m0_to_f32((u8)b); });
    const __m256 tpos = _mm256_setr_ps(0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f);
    const __m256 sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32((int)0x80000000u));
    const int nb = cols / 32;
    for (int r = 0; r < rows; r++) {
        const u8* c = codes + (size_t)r * (size_t)(cols / 2);
        const u8* s = scales + (size_t)r * (size_t)nb;
        __m256 tot0 = _mm256_setzero_ps();
        __m256 tot1 = _mm256_setzero_ps();
        for (int b = 0; b < nb; b++) {
            const __m256i v0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(c + (size_t)b * 16)));
            const __m256i v1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(c + (size_t)b * 16 + 8)));

            const __m256 slo0 = _mm256_and_ps(_mm256_castsi256_ps(_mm256_slli_epi32(v0, 28)), sign_mask);
            const __m256 shi0 = _mm256_and_ps(_mm256_castsi256_ps(_mm256_slli_epi32(v0, 24)), sign_mask);
            const __m256 lo0 = _mm256_xor_ps(_mm256_permutevar8x32_ps(tpos, v0), slo0);
            const __m256 hi0 = _mm256_xor_ps(_mm256_permutevar8x32_ps(tpos, _mm256_srli_epi32(v0, 4)), shi0);

            const __m256 slo1 = _mm256_and_ps(_mm256_castsi256_ps(_mm256_slli_epi32(v1, 28)), sign_mask);
            const __m256 shi1 = _mm256_and_ps(_mm256_castsi256_ps(_mm256_slli_epi32(v1, 24)), sign_mask);
            const __m256 lo1 = _mm256_xor_ps(_mm256_permutevar8x32_ps(tpos, v1), slo1);
            const __m256 hi1 = _mm256_xor_ps(_mm256_permutevar8x32_ps(tpos, _mm256_srli_epi32(v1, 4)), shi1);

            __m256 a0 = _mm256_mul_ps(lo0, _mm256_loadu_ps(xe + (size_t)b * 16));
            __m256 a1 = _mm256_mul_ps(lo1, _mm256_loadu_ps(xe + (size_t)b * 16 + 8));
            a0 = _mm256_fmadd_ps(hi0, _mm256_loadu_ps(xo + (size_t)b * 16), a0);
            a1 = _mm256_fmadd_ps(hi1, _mm256_loadu_ps(xo + (size_t)b * 16 + 8), a1);

            const __m256 vs = _mm256_set1_ps(scale_tab[s[b]]);
            tot0 = _mm256_fmadd_ps(a0, vs, tot0);
            tot1 = _mm256_fmadd_ps(a1, vs, tot1);
        }
        // Same pairwise reduction tree and operand order as clang's _mm512_reduce_add_ps(tot).
        const __m256 s8 = _mm256_add_ps(tot1, tot0);
        const __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(s8), _mm256_extractf128_ps(s8, 1));
        const __m128 s2 = _mm_add_ps(s4, _mm_castpd_ps(_mm_shuffle_pd(_mm_castps_pd(s4), _mm_castps_pd(s4), 1)));
        const __m128 s1 = _mm_add_ss(s2, _mm_movehdup_ps(s2));
        y[r] = _mm_cvtss_f32(s1);
    }
}

} // namespace nc
