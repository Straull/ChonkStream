// expert_kernel_avx2.h — AVX2 (x86-64-v3) fallback expert kernel entry points.
#pragma once
#include "expert_kernel_internal.h"

namespace ek {
const KernelOps& kernel_ops_avx2();
// Exposed for bit-exact unit testing against canon::act (8 lanes at a time).
void act_avx2_batch(const float* in, float* out, int n);

// 8-lane canonical activation, bit-for-bit identical to canon::act(z, 0.125f, 16.0f) and AVX-512 act_ps.
inline __attribute__((always_inline)) __m256 act_ps_avx2(__m256 z) {
    const __m256 zero = _mm256_setzero_ps();
    // MAXPS returns its second operand when the first is NaN or (-0, +0): max(NaN, 0) = +0, max(-0, +0) = +0.
    const __m256 zz = _mm256_max_ps(z, zero);
    const __m256 a = _mm256_min_ps(_mm256_mul_ps(zz, _mm256_set1_ps(0.125f)), _mm256_set1_ps(40.0f));
    const __m256 na = _mm256_sub_ps(zero, a);
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(na, _mm256_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693145751953125f), na);
    r = _mm256_fnmadd_ps(n, _mm256_set1_ps(1.428606765330187e-06f), r);
    __m256 q = _mm256_set1_ps(1.0f / 5040);
    q = _mm256_fmadd_ps(q, r, _mm256_set1_ps(1.0f / 720));
    q = _mm256_fmadd_ps(q, r, _mm256_set1_ps(1.0f / 120));
    q = _mm256_fmadd_ps(q, r, _mm256_set1_ps(1.0f / 24));
    q = _mm256_fmadd_ps(q, r, _mm256_set1_ps(1.0f / 6));
    q = _mm256_fmadd_ps(q, r, _mm256_set1_ps(0.5f));
    const __m256 rr = _mm256_mul_ps(r, r);
    const __m256 p = _mm256_fmadd_ps(rr, q, r);
    // n is an exact integer in [-58, 0], so n + 127 is in [69, 127] (always a normal fp32 exponent).
    const __m256 s = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23));
    const __m256 sm1 = _mm256_sub_ps(s, _mm256_set1_ps(1.0f));
    const __m256 em1 = _mm256_fmadd_ps(s, p, sm1);
    const __m256 num = _mm256_sub_ps(zero, em1);
    const __m256 den = _mm256_add_ps(_mm256_set1_ps(2.0f), em1);
    const __m256 t = _mm256_div_ps(num, den);
    const __m256 c = _mm256_mul_ps(t, _mm256_set1_ps(16.0f));
    return _mm256_mul_ps(c, c);
}
} // namespace ek
