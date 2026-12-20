// cpudispatch.cpp — see cpudispatch.h.
#include "cpudispatch.h"

#include <cpuid.h>

#include <atomic>
#include <cctype>
#include <cstdlib>

namespace nc {

namespace {

bool detect_avx512_hw() {
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    __cpuid_count(0, 0, eax, ebx, ecx, edx);
    const unsigned max_leaf = eax;
    if (max_leaf < 7) return false;

    // OSXSAVE (leaf 1, ECX bit 27) + AVX (bit 28) + FMA (bit 12)
    __cpuid_count(1, 0, eax, ebx, ecx, edx);
    if (!((ecx >> 27) & 1u)) return false;

    // XCR0: bits 1 (SSE), 2 (AVX), 5 (opmask), 6 (ZMM_Hi256), 7 (Hi16_ZMM) => 0xE6
    unsigned lo = 0, hi = 0;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    const unsigned long long xcr0 = ((unsigned long long)hi << 32) | lo;
    if ((xcr0 & 0xE6ull) != 0xE6ull) return false;

    // Leaf 7, subleaf 0: AVX-512 F (EBX 16), BW (EBX 30), VL (EBX 31), VBMI (ECX 1), VNNI (ECX 11)
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    const unsigned need_ebx = (1u << 16) | (1u << 30) | (1u << 31);
    const unsigned need_ecx = (1u << 1) | (1u << 11);
    return ((ebx & need_ebx) == need_ebx) && ((ecx & need_ecx) == need_ecx);
}

bool env_forces_avx2() {
    const char* v = std::getenv("NC_CPU_KERNEL");
    if (!v || !*v) return false;
    // case-insensitive match for "avx2"
    const char target[] = "avx2";
    for (int i = 0; i < 4; i++) {
        if (std::tolower((unsigned char)v[i]) != target[i]) return false;
    }
    return v[4] == '\0';
}

// Bit 0 = initialized, bit 1 = hw_avx512, bit 2 = forced_avx2
std::atomic<unsigned> g_state{0};

unsigned load_state() {
    unsigned s = g_state.load(std::memory_order_acquire);
    if (s & 1u) return s;
    const unsigned hw = detect_avx512_hw() ? 2u : 0u;
    const unsigned forced = env_forces_avx2() ? 4u : 0u;
    s = 1u | hw | forced;
    g_state.store(s, std::memory_order_release);
    return s;
}

} // namespace

bool cpu_has_avx512() { return (load_state() & 2u) != 0; }

bool cpu_use_avx512() {
    const unsigned s = load_state();
    return (s & 2u) != 0 && (s & 4u) == 0;
}

bool cpu_avx2_forced() {
    const unsigned s = load_state();
    return (s & 2u) != 0 && (s & 4u) != 0;
}

const char* cpu_kernel_name() { return cpu_use_avx512() ? "AVX-512" : "AVX2"; }

void cpu_refresh_dispatch() {
    const unsigned hw = detect_avx512_hw() ? 2u : 0u;
    const unsigned forced = env_forces_avx2() ? 4u : 0u;
    g_state.store(1u | hw | forced, std::memory_order_release);
}

} // namespace nc
