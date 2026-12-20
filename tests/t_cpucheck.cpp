// t_cpucheck.cpp — order test of the start-up processor check (src/common/cpucheck.cpp). Linked like nc.exe:
// src/common/cpucheck.cpp built for baseline x86-64, src/common/cpufeat.cpp and this file with the engine's flags, and
// -Wl,--entry=nc_cpucheck_entry. This file has a static initialiser built with -march that writes a line to stderr.
//   t_cpucheck.exe                                  -> "static initialiser", "main", exit 0
//   NC_CPUCHECK_TEST=report t_cpucheck.exe          -> the check's line FIRST, then the two lines above, exit 0
//   NC_CPUCHECK_TEST=lack:avx512vbmi t_cpucheck.exe -> the check's "fatal:" line only, exit 1 (nothing else ran)
// Run the three cases and compare the output with the lines above (the program is linked like nc by build.ps1).
#include <cstdio>
#include <immintrin.h>

static int init_value() {
    // SIMD code matching the build's target in a static initialiser: what the check must precede
#if defined(__AVX512F__)
    alignas(64) int v[16];
    _mm512_store_si512((__m512i*)v, _mm512_add_epi32(_mm512_set1_epi32(20), _mm512_set1_epi32(22)));
    std::fprintf(stderr, "static initialiser (AVX-512): %d\n", v[3]);
    return v[3];
#else
    alignas(32) int v[8];
    _mm256_store_si256((__m256i*)v, _mm256_add_epi32(_mm256_set1_epi32(20), _mm256_set1_epi32(22)));
    std::fprintf(stderr, "static initialiser (AVX2): %d\n", v[3]);
    return v[3];
#endif
}
static int g_init = init_value();

int main() {
    std::fprintf(stderr, "main: %d\n", g_init);
    return 0;
}
