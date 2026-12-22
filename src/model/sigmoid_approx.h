// sigmoid_approx.h - 8 sigmoids at once, close to sigmoidf() but not equal to it. The router uses them to find the few
// experts that can be among the top k; their keys are then computed with sigmoidf itself, so the routing is exact
// (route_topk, engine.cpp). kSigmoidApproxErr bounds |sigmoid8(x) - sigmoidf(x)| for every float x that is not NaN
// (tests/t_avx2 walks through the floats; the largest difference over all 2^32 of them is 1.2e-7).
#pragma once
#include "../common/base.h"

#include <immintrin.h>

namespace nc {

constexpr f32 kSigmoidApproxErr = 1e-6f;

// NaN lanes give a finite value: the caller tests for NaN
inline __m256 sigmoid8(__m256 x) {
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.0f)), _mm256_set1_ps(87.0f));
    const __m256 y = _mm256_sub_ps(_mm256_setzero_ps(), x);                                     // e = exp(-x)
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(y, _mm256_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693145751953125f), y);
    r = _mm256_fnmadd_ps(n, _mm256_set1_ps(1.428606765330187e-06f), r);
    __m256 p = _mm256_set1_ps(1.0f / 720);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 120));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    const __m256 s = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23));
    return _mm256_div_ps(_mm256_set1_ps(1.0f), _mm256_fmadd_ps(p, s, _mm256_set1_ps(1.0f)));
}

} // namespace nc
