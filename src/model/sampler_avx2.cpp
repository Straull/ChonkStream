// sampler_avx2.cpp — AVX2 argmax and min_p filter scan (compiled with -march=x86-64-v3).
// Matches sampler_avx512 bit for bit for all inputs (NaN, +-inf, +-0, subnormals, ties).
#include "sampler_avx2.h"

#include <cmath>
#include <immintrin.h>

#pragma clang fp contract(off)

namespace nc {

int sampler_argmax_avx2(const f32* x, int n) {
    // pass 1: the maximum (MAXPS returns its second operand when the first is NaN, so NaN never enters)
    __m256 m0 = _mm256_set1_ps(-INFINITY);
    __m256 m1 = m0;
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        m0 = _mm256_max_ps(_mm256_loadu_ps(x + i), m0);
        m1 = _mm256_max_ps(_mm256_loadu_ps(x + i + 8), m1);
    }
    for (; i + 8 <= n; i += 8) m0 = _mm256_max_ps(_mm256_loadu_ps(x + i), m0);
    // Neither m0 nor m1 can contain NaN (initialized to -inf, NaN never enters).
    const __m256 m8 = _mm256_max_ps(m0, m1);
    const __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(m8), _mm256_extractf128_ps(m8, 1));
    const __m128 m2 = _mm_max_ps(m4, _mm_castpd_ps(_mm_shuffle_pd(_mm_castps_pd(m4), _mm_castps_pd(m4), 1)));
    const __m128 m1s = _mm_max_ss(m2, _mm_movehdup_ps(m2));
    f32 mx = _mm_cvtss_f32(m1s);
    for (; i < n; i++) if (x[i] > mx) mx = x[i];
    // pass 2: the first index that holds mx (_CMP_EQ_OQ treats -0.0f == +0.0f and is false for NaN)
    const __m256 vm = _mm256_set1_ps(mx);
    for (i = 0; i + 8 <= n; i += 8) {
        const unsigned k = (unsigned)_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(x + i), vm, _CMP_EQ_OQ));
        if (k) return i + (int)__builtin_ctz(k);
    }
    for (; i < n; i++) if (x[i] == mx) return i;
    return -1;      // every logit is NaN
}

void sampler_filter_scan_avx2(const f32* logits, int n, f32 T, bool scale, f32 thr, std::vector<int>& ids, std::vector<f32>& out_l) {
    const __m256 vT = _mm256_set1_ps(T), vthr = _mm256_set1_ps(thr), vninf = _mm256_set1_ps(-INFINITY);
    alignas(32) f32 tmp[8];
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(logits + i);
        if (scale) v = _mm256_div_ps(v, vT);
        const __m256 keep = _mm256_and_ps(_mm256_cmp_ps(v, vthr, _CMP_GE_OQ), _mm256_cmp_ps(v, vninf, _CMP_GT_OQ));
        const unsigned k = (unsigned)_mm256_movemask_ps(keep);
        if (!k) continue;
        _mm256_store_ps(tmp, v);
        for (unsigned kk = k; kk; kk &= kk - 1) {
            int j = __builtin_ctz(kk);
            ids.push_back(i + j);
            out_l.push_back(tmp[j]);
        }
    }
    for (; i < n; i++) {
        f32 v = scale ? logits[i] / T : logits[i];
        if (!(v >= thr) || !(v > -INFINITY)) continue;
        ids.push_back(i);
        out_l.push_back(v);
    }
}

} // namespace nc
