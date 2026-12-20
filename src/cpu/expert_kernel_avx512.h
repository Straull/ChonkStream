// expert_kernel_avx512.h — AVX-512 expert kernel entry points (compiled in its own AVX-512 translation unit).
#pragma once
#include "expert_kernel_internal.h"

namespace ek {
const KernelOps& kernel_ops_avx512();
} // namespace ek
