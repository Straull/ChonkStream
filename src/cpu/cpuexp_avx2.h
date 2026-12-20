// cpuexp_avx2.h — AVX2 vectorized canonical <-> ek-record converters (lossless, bit-identical to ek::convert_expert).
#pragma once
#include "../common/base.h"

namespace nc {
size_t convert_fast_avx2(const u8* can, u8* rec, bool nt);
void unconvert_fast_avx2(const u8* rec, u8* can);
} // namespace nc
