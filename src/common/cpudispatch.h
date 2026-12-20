// cpudispatch.h — runtime x86-64 CPUID + XCR0 dispatch between the AVX-512 and AVX2 kernels.
//
// Portable across Windows and Linux x86-64 (no OS headers).
// Environment override: NC_CPU_KERNEL=avx2 forces the AVX2 kernel even on an AVX-512 processor
// (for testing and benchmarking, analogous to NC_CPUCHECK_TEST).
#pragma once

namespace nc {

// True iff CPUID reports AVX-512 F, BW, VL, VBMI and VNNI AND the OS enabled AVX + AVX-512 state in XCR0.
bool cpu_has_avx512();

// True iff the runtime should dispatch to the AVX-512 kernels (cpu_has_avx512() && NC_CPU_KERNEL != "avx2").
bool cpu_use_avx512();

// True iff the CPU supports AVX-512 but NC_CPU_KERNEL=avx2 forced the AVX2 path.
bool cpu_avx2_forced();

// "AVX-512" or "AVX2" according to cpu_use_avx512().
const char* cpu_kernel_name();

// Re-reads NC_CPU_KERNEL and updates the cached dispatch state (for tests).
void cpu_refresh_dispatch();

} // namespace nc
