// sampler_avx512.cpp — AVX-512 argmax and min_p filter scan (separate AVX-512 translation unit).
#include "sampler_avx512.h"

#include <cmath>
#include <immintrin.h>

#pragma clang fp contract(off)

namespace nc {

int sampler_argmax_avx512(const f32* x, int n) {
    // pass 1: the maximum (MAXPS returns its second operand when the first is NaN, so NaN never enters)
    __m512 m = _mm512_set1_ps(-INFINITY);
    int i = 0;
    for (; i + 16 <= n; i += 16) m = _mm512_max_ps(_mm512_loadu_ps(x + i), m);
    f32 mx = _mm512_reduce_max_ps(m);
    for (; i < n; i++) if (x[i] > mx) mx = x[i];
    // the first index that holds it
    const __m512 vm = _mm512_set1_ps(mx);
    for (i = 0; i + 16 <= n; i += 16) {
        __mmask16 k = _mm512_cmp_ps_mask(_mm512_loadu_ps(x + i), vm, _CMP_EQ_OQ);
        if (k) return i + (int)__builtin_ctz((unsigned)k);
    }
    for (; i < n; i++) if (x[i] == mx) return i;
    return -1;      // every logit is NaN
}

void sampler_filter_scan_avx512(const f32* logits, int n, f32 T, bool scale, f32 thr, std::vector<int>& ids, std::vector<f32>& out_l) {
    const __m512 vT = _mm512_set1_ps(T), vthr = _mm512_set1_ps(thr), vninf = _mm512_set1_ps(-INFINITY);
    alignas(64) f32 tmp[16];
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512 v = _mm512_loadu_ps(logits + i);
        if (scale) v = _mm512_div_ps(v, vT);
        __mmask16 k = _mm512_cmp_ps_mask(v, vthr, _CMP_GE_OQ) & _mm512_cmp_ps_mask(v, vninf, _CMP_GT_OQ);
        if (!k) continue;
        _mm512_store_ps(tmp, v);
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
