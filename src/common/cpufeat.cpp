// cpufeat.cpp — the instruction sets this build of nc.exe may use, for the start-up check of src/common/cpucheck.cpp.
// Compiled with the engine's own flags (NC_CXXFLAGS, -march=...): the compiler's feature macros say what it was allowed
// to generate. Constant data only (no code runs here), so it is safe to read before the processor is checked.
// The bit order is the order of kFeat in cpucheck.cpp: keep both in step.

#define NC_F(k, on) ((on) ? (1ull << (k)) : 0ull)
#ifdef __SSE3__
#define NC_SSE3 1
#else
#define NC_SSE3 0
#endif
#ifdef __SSSE3__
#define NC_SSSE3 1
#else
#define NC_SSSE3 0
#endif
#ifdef __SSE4_1__
#define NC_SSE41 1
#else
#define NC_SSE41 0
#endif
#ifdef __SSE4_2__
#define NC_SSE42 1
#else
#define NC_SSE42 0
#endif
#ifdef __POPCNT__
#define NC_POPCNT 1
#else
#define NC_POPCNT 0
#endif
#ifdef __GCC_HAVE_SYNC_COMPARE_AND_SWAP_16
#define NC_CX16 1
#else
#define NC_CX16 0
#endif
#ifdef __MOVBE__
#define NC_MOVBE 1
#else
#define NC_MOVBE 0
#endif
#ifdef __F16C__
#define NC_F16C 1
#else
#define NC_F16C 0
#endif
#ifdef __FMA__
#define NC_FMA 1
#else
#define NC_FMA 0
#endif
#ifdef __AVX__
#define NC_AVX 1
#else
#define NC_AVX 0
#endif
#ifdef __AVX2__
#define NC_AVX2 1
#else
#define NC_AVX2 0
#endif
#ifdef __BMI__
#define NC_BMI 1
#else
#define NC_BMI 0
#endif
#ifdef __BMI2__
#define NC_BMI2 1
#else
#define NC_BMI2 0
#endif
#ifdef __ADX__
#define NC_ADX 1
#else
#define NC_ADX 0
#endif
#ifdef __LZCNT__
#define NC_LZCNT 1
#else
#define NC_LZCNT 0
#endif
#ifdef __PRFCHW__
#define NC_PRFCHW 1
#else
#define NC_PRFCHW 0
#endif
#ifdef __GFNI__
#define NC_GFNI 1
#else
#define NC_GFNI 0
#endif
#ifdef __AVX512F__
#define NC_512F 1
#else
#define NC_512F 0
#endif
#ifdef __AVX512CD__
#define NC_512CD 1
#else
#define NC_512CD 0
#endif
#ifdef __AVX512BW__
#define NC_512BW 1
#else
#define NC_512BW 0
#endif
#ifdef __AVX512DQ__
#define NC_512DQ 1
#else
#define NC_512DQ 0
#endif
#ifdef __AVX512VL__
#define NC_512VL 1
#else
#define NC_512VL 0
#endif
#ifdef __AVX512IFMA__
#define NC_512IFMA 1
#else
#define NC_512IFMA 0
#endif
#ifdef __AVX512VBMI__
#define NC_512VBMI 1
#else
#define NC_512VBMI 0
#endif
#ifdef __AVX512VBMI2__
#define NC_512VBMI2 1
#else
#define NC_512VBMI2 0
#endif
#ifdef __AVX512VNNI__
#define NC_512VNNI 1
#else
#define NC_512VNNI 0
#endif
#ifdef __AVX512BITALG__
#define NC_512BITALG 1
#else
#define NC_512BITALG 0
#endif
#ifdef __AVX512VPOPCNTDQ__
#define NC_512VPOPCNTDQ 1
#else
#define NC_512VPOPCNTDQ 0
#endif
#ifdef __AVX512BF16__
#define NC_512BF16 1
#else
#define NC_512BF16 0
#endif
#ifdef __AVXVNNI__
#define NC_AVXVNNI 1
#else
#define NC_AVXVNNI 0
#endif

extern "C" {
extern const unsigned long long nc_build_features;
extern const char nc_build_target[];

const unsigned long long nc_build_features =
    NC_F(0, NC_SSE3) | NC_F(1, NC_SSSE3) | NC_F(2, NC_SSE41) | NC_F(3, NC_SSE42) | NC_F(4, NC_POPCNT) | NC_F(5, NC_CX16) |
    NC_F(6, NC_MOVBE) | NC_F(7, NC_F16C) | NC_F(8, NC_FMA) | NC_F(9, NC_AVX) | NC_F(10, NC_AVX2) | NC_F(11, NC_BMI) |
    NC_F(12, NC_BMI2) | NC_F(13, NC_ADX) | NC_F(14, NC_LZCNT) | NC_F(15, NC_PRFCHW) | NC_F(16, NC_GFNI) | NC_F(17, NC_512F) |
    NC_F(18, NC_512CD) | NC_F(19, NC_512BW) | NC_F(20, NC_512DQ) | NC_F(21, NC_512VL) | NC_F(22, NC_512IFMA) |
    NC_F(23, NC_512VBMI) | NC_F(24, NC_512VBMI2) | NC_F(25, NC_512VNNI) | NC_F(26, NC_512BITALG) | NC_F(27, NC_512VPOPCNTDQ) |
    NC_F(28, NC_512BF16) | NC_F(29, NC_AVXVNNI);

// the processor the build targets, for the message (NC_MARCH_NAME may be given by the build; else the compiler's macro)
const char nc_build_target[] =
#if defined(NC_MARCH_NAME)
    NC_MARCH_NAME;
#elif defined(__znver5__)
    "AMD Zen 5 (-march=znver5)";
#elif defined(__znver4__)
    "AMD Zen 4 (-march=znver4)";
#elif defined(__znver3__)
    "AMD Zen 3 (-march=znver3)";
#elif defined(__sapphirerapids__)
    "Intel Sapphire Rapids (-march=sapphirerapids)";
#elif defined(__icelake_server__) || defined(__icelake_client__)
    "Intel Ice Lake (-march=icelake-...)";
#elif defined(__tigerlake__)
    "Intel Tiger Lake (-march=tigerlake)";
#elif !defined(__AVX512F__) && defined(__AVX2__) && defined(__FMA__) && defined(__BMI2__)
    "x86-64-v3 (AVX2 + dynamic AVX-512)";
#else
    "another processor (see NC_MARCH / NC_CXXFLAGS of the build)";
#endif
}
