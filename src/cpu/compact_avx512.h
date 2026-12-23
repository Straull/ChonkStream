// compact_avx512.h - the AVX-512 kernel of the compact expert record (compact.h), in its own translation unit
// (compact_avx512.cpp, compiled with the AVX-512 sets by build.ps1). Call it only when nc::cpu_has_avx512() is true:
// compact.cpp does (cx::alt_kernel() is null and cx::Pool refuses to evaluate without AVX-512). There is no AVX2 form:
// on a processor without AVX-512 the RAM arena holds the first expert file's records, evaluated by the AVX2 kernel.
#pragma once
#include "compact.h"
#include "expert_kernel.h"

namespace nc::cx::avx512 {

constexpr size_t TASK_SCRATCH = 4096;     // bytes of a task's private scratch (64-byte aligned)

// One canonical task: units 64u .. 64u+63 of the compact record `rec` -> its partial out[NO] (from +0).
// pf .. pf_end: the next task's W1 code stream, prefetched while this task decodes W2 (null: nothing).
void run_task(void* scratch, const ek::XDigits& xq, const u8* rec, int u, float* out, const u8* pf, const u8* pf_end, bool touch_w2,
              bool prefetch_scales, bool pair_w1);
// out[0..63] = +0 + pp[0][sl ..] + pp[1][sl ..] + ... + pp[NTASK - 1][sl ..], added in task order.
void reduce_slice(float* const* pp, int sl, float* out);
// The AltKernel of ek::Pool (expert_kernel.h) for compact records.
const ek::AltKernel* alt_kernel();
// cx::to_canonical (compact.h). mode: how the output is written: 0 = plain stores, 1 = streaming stores, 2 = streaming
// stores with the W2 codes gathered 512 bytes of a row at a time (1 and 2: plain stores when `canonical` is not 64-byte
// aligned).
void to_canonical(const u8* rec, u8* canonical, int mode);
// cx::encode (compact.h) without its test arguments: the same bytes and the same Info.
size_t encode(const u8* raw, u8* out, Info* info);
// memcpy with streaming stores (plain ones when dst is not 64-byte aligned): the copy leaves nothing in the caches.
void copy_nt(u8* dst, const u8* src, size_t n);

} // namespace nc::cx::avx512
