// sampler_avx512.h — AVX-512 argmax and min_p scan for Sampler (separate AVX-512 translation unit).
#pragma once
#include "../common/base.h"

#include <vector>

namespace nc {
int sampler_argmax_avx512(const f32* x, int n);
void sampler_filter_scan_avx512(const f32* logits, int n, f32 T, bool scale, f32 thr, std::vector<int>& ids, std::vector<f32>& out_l);
} // namespace nc
