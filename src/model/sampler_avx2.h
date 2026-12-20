// sampler_avx2.h — AVX2 argmax and min_p filter scan (bit-identical to sampler_avx512).
#pragma once
#include "../common/base.h"

#include <vector>

namespace nc {
int sampler_argmax_avx2(const f32* x, int n);
void sampler_filter_scan_avx2(const f32* logits, int n, f32 T, bool scale, f32 thr, std::vector<int>& ids, std::vector<f32>& out_l);
} // namespace nc
