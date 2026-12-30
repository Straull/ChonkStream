// compact_avx2.h - the AVX2 kernel of the compact expert record (compact.h), for processors without AVX-512. Its own
// translation unit (compact_avx2.cpp, compiled for x86-64-v3 by build.ps1: *_avx2.cpp). The same tasks and the same bits as
// compact_avx512.h's kernel and as the canonical arithmetic (canon.h); compact.cpp selects one of the two.
#pragma once
#include "compact.h"
#include "expert_kernel.h"

namespace nc::cx::avx2 {

// The AltKernel of ek::Pool (expert_kernel.h) for compact records.
const ek::AltKernel* alt_kernel();
// memcpy with streaming stores (plain ones when dst is not 32-byte aligned): the copy leaves nothing in the caches.
void copy_nt(u8* dst, const u8* src, size_t n);

} // namespace nc::cx::avx2
