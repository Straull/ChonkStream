// cpuexp_avx512.h — AVX-512 vectorized canonical <-> ek-record converters (separate AVX-512 translation unit).
#pragma once
#include "../common/base.h"

namespace nc {
size_t convert_fast_avx512(const u8* can, u8* rec, bool nt);
void unconvert_fast_avx512(const u8* rec, u8* can);
} // namespace nc
