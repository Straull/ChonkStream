// expert_kernel_avx2.h — AVX2 (x86-64-v3) fallback expert kernel entry points.
#pragma once
#include "expert_kernel_internal.h"

namespace ek {
const KernelOps& kernel_ops_avx2();
// Exposed for bit-exact unit testing against canon::act (8 lanes at a time).
void act_avx2_batch(const float* in, float* out, int n);
} // namespace ek
