// cpucheck.cpp — the first code nc.exe runs: checks that this processor (and the operating system) supports every
// instruction set the build allowed the compiler to use, and otherwise prints one line and exits with code 1 instead of
// dying on an illegal instruction with no message.
//
// WHY A SEPARATE, BASELINE TRANSLATION UNIT. The engine is compiled with -march (default x86-64-v3: AVX2, FMA, BMI2;
// NC_MARCH = 'znver5' adds AVX-512 and the rest of Zen 5's instruction sets), and the compiler may use those
// instructions anywhere in a file built with it, static initialisers included. So this file is compiled for plain
// x86-64 (no -march; the #error below enforces it) and it runs before any of that code:
//   * as the program's entry point: nc.exe is linked with -Wl,--entry=nc_cpucheck_entry, which runs the check and then
//     hands over to the C runtime's own entry (mainCRTStartup), before the runtime initialises anything or runs a
//     single static initialiser of the engine;
//   * as a fallback, a constructor of the highest priority (101), for a build linked without the entry option.
// It uses nothing but CPUID, XGETBV and four kernel32 functions (no C runtime, which is not initialised yet).
//
// WHAT IS CHECKED. The list of instruction sets comes from src/common/cpufeat.cpp, which is compiled with the build's
// own flags and records the compiler's feature macros (__AVX512F__, ...) as constant data (no code). Every feature the
// compiler may generate on its own is checked (SSE3 .. SSE4.2, POPCNT, LZCNT, BMI, BMI2, MOVBE, CX16, F16C, FMA, AVX,
// AVX2, ADX, PRFCHW, GFNI, AVX-512 F / CD / BW / DQ / VL / IFMA / VBMI / VBMI2 / VNNI / BITALG / VPOPCNTDQ / BF16, AVX-VNNI),
// and for AVX / AVX-512 that the operating system saves their registers (XCR0). The x86-64-v3 sets (kBaseline below) are
// checked in every build, whatever its flags: the AVX2 fallback units are always compiled for them. The five AVX-512
// sets of the CPU kernel are NOT required by a build that does not list them: src/common/cpudispatch.cpp selects the
// AVX-512 or the AVX2 kernel at run time. Features reachable only through
// explicit intrinsics that the engine does not use (AES, SHA, PCLMUL, VAES, VPCLMULQDQ, RDRAND, VP2INTERSECT, ...) are
// not checked, so that a build for a newer processor of the same family still runs where it can.
//
// TESTING on a processor that has everything: NC_CPUCHECK_TEST=lack:avx512vbmi,avxvnni (names as in the message)
// treats those features as missing; NC_CPUCHECK_TEST=noos as if the operating system did not enable AVX / AVX-512
// registers; NC_CPUCHECK_TEST=noos512 as if only AVX-512 state is disabled in XCR0; NC_CPUCHECK_TEST=report prints
// what was checked and the selected CPU kernel, and continues.
#if defined(__AVX__) || defined(__SSE4_1__) || defined(__SSSE3__) || defined(__SSE3__)
#error "src/common/cpucheck.cpp must be compiled for baseline x86-64 (without -march): it runs before the CPU is known to support more"
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <cpuid.h>

extern "C" {
// src/common/cpufeat.cpp (built with the engine's flags): bit k set = feature k of kFeat below is required
extern const unsigned long long nc_build_features;
extern const char nc_build_target[];
int mainCRTStartup(void);       // the C runtime's entry point (mingw-w64 crtexe)
}

namespace {

enum Reg { EAX, EBX, ECX, EDX };
struct Feat {
    const char* name;            // as printed (and as NC_CPUCHECK_TEST=lack: expects)
    unsigned leaf, sub;
    Reg reg;
    int bit;
    int os;                      // 0 = none, 1 = needs the AVX state enabled (XCR0 bits 1, 2), 2 = AVX-512 state (+ 5, 6, 7)
};
// The order is the bit order of nc_build_features (src/common/cpufeat.cpp): keep both in step.
const Feat kFeat[] = {
    {"sse3", 1, 0, ECX, 0, 0},           {"ssse3", 1, 0, ECX, 9, 0},          {"sse4.1", 1, 0, ECX, 19, 0},
    {"sse4.2", 1, 0, ECX, 20, 0},        {"popcnt", 1, 0, ECX, 23, 0},        {"cx16", 1, 0, ECX, 13, 0},
    {"movbe", 1, 0, ECX, 22, 0},         {"f16c", 1, 0, ECX, 29, 1},          {"fma", 1, 0, ECX, 12, 1},
    {"avx", 1, 0, ECX, 28, 1},           {"avx2", 7, 0, EBX, 5, 1},           {"bmi", 7, 0, EBX, 3, 0},
    {"bmi2", 7, 0, EBX, 8, 0},           {"adx", 7, 0, EBX, 19, 0},           {"lzcnt", 0x80000001u, 0, ECX, 5, 0},
    {"prfchw", 0x80000001u, 0, ECX, 8, 0}, {"gfni", 7, 0, ECX, 8, 0},         {"avx512f", 7, 0, EBX, 16, 2},
    {"avx512cd", 7, 0, EBX, 28, 2},      {"avx512bw", 7, 0, EBX, 30, 2},      {"avx512dq", 7, 0, EBX, 17, 2},
    {"avx512vl", 7, 0, EBX, 31, 2},      {"avx512ifma", 7, 0, EBX, 21, 2},    {"avx512vbmi", 7, 0, ECX, 1, 2},
    {"avx512vbmi2", 7, 0, ECX, 6, 2},    {"avx512vnni", 7, 0, ECX, 11, 2},    {"avx512bitalg", 7, 0, ECX, 12, 2},
    {"avx512vpopcntdq", 7, 0, ECX, 14, 2}, {"avx512bf16", 7, 1, EAX, 5, 2},   {"avxvnni", 7, 1, EAX, 4, 1},
};
const int kNumFeat = (int)(sizeof kFeat / sizeof kFeat[0]);
// Baseline x86-64-v3 instruction sets required by any build (AVX2 fallback kernel + general code).
// Without one of these, no build of ChonkStream can run on this processor.
const char* const kBaseline[] = {
    "sse3", "ssse3", "sse4.1", "sse4.2", "popcnt", "cx16", "movbe",
    "f16c", "fma",   "avx",    "avx2",   "bmi",    "bmi2", "lzcnt",
};
// AVX-512 sets checked at runtime to select the AVX-512 kernel over the AVX2 fallback.
const char* const kAvx512Kernel[] = {"avx512f", "avx512bw", "avx512vl", "avx512vbmi", "avx512vnni"};

// ---- tiny string helpers (no C runtime)
struct Line {
    char b[700];
    int n = 0;
    void add(const char* s) { while (*s && n < (int)sizeof b - 3) b[n++] = *s++; }
    void num(unsigned v) {
        char t[12];
        int k = 0;
        do { t[k++] = (char)('0' + v % 10); v /= 10; } while (v && k < 11);
        while (k) { if (n < (int)sizeof b - 3) b[n++] = t[--k]; else --k; }
    }
    void out() {
        b[n++] = '\r';
        b[n++] = '\n';
        HANDLE h = GetStdHandle(STD_ERROR_HANDLE);
        DWORD w = 0;
        if (h && h != INVALID_HANDLE_VALUE) WriteFile(h, b, (DWORD)n, &w, nullptr);
    }
};
bool same(const char* a, const char* b, int nb) {      // a (NUL-terminated) == b[0..nb)
    int i = 0;
    for (; i < nb; i++) if (a[i] != b[i]) return false;
    return a[i] == 0;
}
bool listed(const char* list, const char* name) {       // name in a comma-separated list
    for (const char* p = list; *p;) {
        const char* e = p;
        while (*e && *e != ',') e++;
        if (same(name, p, (int)(e - p))) return true;
        p = *e ? e + 1 : e;
    }
    return false;
}
bool prefix(const char* s, const char* p) { while (*p) if (*s++ != *p++) return false; return true; }

unsigned cpuid(unsigned leaf, unsigned sub, Reg r) {
    unsigned a = 0, b = 0, c = 0, d = 0;
    __cpuid_count(leaf, sub, a, b, c, d);
    return r == EAX ? a : r == EBX ? b : r == ECX ? c : d;
}

volatile int g_done = 0;

void cpucheck_run() {
    if (g_done) return;
    g_done = 1;
    char test[512];
    DWORD tl = GetEnvironmentVariableA("NC_CPUCHECK_TEST", test, sizeof test);
    if (tl >= sizeof test) tl = 0;
    test[tl] = 0;
    const char* lack = prefix(test, "lack:") ? test + 5 : "";
    const bool noos = same("noos", test, (int)tl);
    const bool noos512 = same("noos512", test, (int)tl);
    const bool report = same("report", test, (int)tl);

    const unsigned max_leaf = cpuid(0, 0, EAX), max_ext = cpuid(0x80000000u, 0, EAX);
    const unsigned max_sub7 = max_leaf >= 7 ? cpuid(7, 0, EAX) : 0;
    // registers saved by the operating system (XCR0), readable only when OSXSAVE is set
    unsigned long long xcr0 = 0;
    if (max_leaf >= 1 && (cpuid(1, 0, ECX) >> 27) & 1) {
        unsigned lo, hi;
        __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
        xcr0 = ((unsigned long long)hi << 32) | lo;
    }
    const bool os_avx = !noos && (xcr0 & 6) == 6;
    const bool os_avx512 = !noos && !noos512 && os_avx && (xcr0 & 0xE0) == 0xE0;

    Line miss, os_miss, rep;
    int n_miss = 0, n_os = 0, n_req = 0;
    bool baseline_missing = false;
    bool has_avx512_hw = os_avx512;
    for (int k = 0; k < kNumFeat; k++) {
        const Feat& f = kFeat[k];
        bool has;
        if (f.leaf >= 0x80000000u) has = max_ext >= f.leaf;
        else has = max_leaf >= f.leaf && (f.leaf != 7 || f.sub <= max_sub7);
        has = has && ((cpuid(f.leaf, f.sub, f.reg) >> f.bit) & 1) && !listed(lack, f.name);
        for (const char* kn : kAvx512Kernel) if (listed(kn, f.name) && !has) has_avx512_hw = false;
        // The AVX2 fallback units (*_avx2.cpp) are compiled for x86-64-v3 whatever NC_MARCH says, and they run whenever
        // the AVX-512 kernel is not usable: the baseline is required by every build, also by one whose general code was
        // built for less (NC_MARCH = 'native' on an older processor, 'x86-64-v2', ...).
        bool required = ((nc_build_features >> k) & 1) != 0;
        for (const char* bn : kBaseline) if (listed(bn, f.name)) required = true;
        if (!required) continue;
        n_req++;
        if (report) { rep.add(n_req > 1 ? " " : ""); rep.add(f.name); }
        if (!has) {
            miss.add(n_miss++ ? ", " : "");
            miss.add(f.name);
            for (const char* bn : kBaseline) if (listed(bn, f.name)) baseline_missing = true;
        } else if ((f.os == 1 && !os_avx) || (f.os == 2 && !os_avx512)) {
            os_miss.add(n_os++ ? ", " : "");
            os_miss.add(f.name);
        }
    }
    if (report) {
        char kenv[64];
        DWORD kl = GetEnvironmentVariableA("NC_CPU_KERNEL", kenv, sizeof kenv);
        if (kl >= sizeof kenv) kl = 0;
        kenv[kl] = 0;
        const bool forced_avx2 = (kl == 4 &&
            (kenv[0] == 'a' || kenv[0] == 'A') && (kenv[1] == 'v' || kenv[1] == 'V') &&
            (kenv[2] == 'x' || kenv[2] == 'X') && kenv[3] == '2');
        Line l;
        l.add("cpucheck: this nc.exe was built for ");
        l.add(nc_build_target);
        l.add("; ");
        l.num((unsigned)n_req);
        l.add(" instruction sets checked (");
        rep.b[rep.n] = 0;
        l.add(rep.b);
        l.add("): ");
        l.add(n_miss || n_os ? "NOT all usable" : "all present");
        l.add("; CPU kernel: ");
        if (has_avx512_hw && !forced_avx2) l.add("AVX-512");
        else if (has_avx512_hw && forced_avx2) l.add("AVX2 (forced by NC_CPU_KERNEL)");
        else l.add("AVX2 (fallback)");
        l.out();
    }
    if (!n_miss && !n_os) return;
    Line l;
    l.add("fatal: this nc.exe was built for ");
    l.add(nc_build_target);
    if (n_miss) {
        miss.b[miss.n] = 0;
        l.add("; this CPU lacks ");
        l.add(miss.b);
        if (baseline_missing)
            l.add(". This processor is not supported: ChonkStream requires an x86-64-v3 CPU (AVX2, FMA, BMI2)");
        else
            l.add(". Rebuild nc.exe with the default portable target ($env:NC_MARCH = 'x86-64-v3', or unset NC_MARCH) "
                  "or for this CPU ($env:NC_MARCH = 'native') in a new PowerShell window, then build again from a clean "
                  "build folder (docs/INSTALL.md)");
    } else {
        os_miss.b[os_miss.n] = 0;
        l.add("; the CPU has ");
        l.add(os_miss.b);
        l.add(" but the operating system has not enabled their registers (XCR0), so nc.exe cannot run on this system");
    }
    l.out();
    ExitProcess(1);
}

} // namespace

// The program's entry point (linked with -Wl,--entry=nc_cpucheck_entry): the check, then the C runtime's own entry.
extern "C" int nc_cpucheck_entry(void) {
    cpucheck_run();
    return mainCRTStartup();
}

// Fallback for a build linked without the entry option: before every static initialiser of default priority.
__attribute__((constructor(101))) static void nc_cpucheck_ctor() { cpucheck_run(); }
