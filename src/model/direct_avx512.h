// direct_avx512.h — AVX-512 MXFP4 matvec for DirectProvider (separate AVX-512 translation unit).
#pragma once
#include "../common/base.h"

namespace nc {
void mv_mxfp4_avx512(const u8* codes, const u8* scales, int rows, int cols, const f32* xe, const f32* xo, f32* y);
} // namespace nc
