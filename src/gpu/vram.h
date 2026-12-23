// vram.h - how much video memory may the expert slab and the attention caches count on?
//
// Today's rule ("budget"): gpu::mem_free(), i.e. cuMemGetInfo. Under WDDM that is the budget Windows gives this process
// minus what it uses, not the memory that is physically free: on a 16 GB card with an idle desktop it reads about 750 MB
// less. The physical rule counts what NVML reports as free on the card and keeps `floor` bytes of it for everybody else
// (desktop, browser, games). It is process-wide, off until vram_phys_open(), and only the slab and the growing caches ask:
// long prompts (Engine::ingest) and other borrowers of VRAM run under the budget rule (VramBudgetRule).
//
// Placement only: which experts lie in VRAM, never what is computed.
#pragma once
#include <string>
#include "cuda.h"

namespace nc::gpu {

// Turns the physical rule on. From then on vram_free() = physically free - floor + reserve, so that every test of the form
// "vram_free() >= bytes + reserve" means "at least floor bytes stay physically free". Returns "" or why today's rule
// stays: no NVML, the CUDA device not found there, or figures that disagree with CUDA's.
std::string vram_phys_open(size_t floor, size_t reserve);
void   vram_phys_close();
bool   vram_phys_on();
size_t vram_phys_floor();
// Physically free bytes (0 when the rule is off). NVML shows an allocation up to 2 ms late, so a reading is only taken when
// this process has allocated nothing for 20 ms, at most every 50 ms; in between, the process's own allocations since the
// last reading are counted from it (gpu::device_bytes).
size_t vram_phys_free();
// After `bytes` were allocated since vram_phys_open(): does NVML show them (within a tenth)? Waits for the figure to
// settle. False = the two disagree; the rule is off again.
bool   vram_phys_check(size_t bytes);

size_t vram_free();                      // the figure of the rule in effect, to be compared with bytes + reserve
// Between two tokens: true when less than the floor is physically free (or NVML stopped answering and the slab is larger
// than today's rule allows). Reads NVML at most every 250 ms (about 50 us), else a clock.
bool   vram_low();
// Any thread, no CUDA context needed: free bytes on the card from NVML now; false when the rule is off.
bool   vram_phys_poll(size_t* free_bytes);

// Today's rule for the life of the object (nests).
struct VramBudgetRule { VramBudgetRule(); ~VramBudgetRule(); VramBudgetRule(const VramBudgetRule&) = delete; VramBudgetRule& operator=(const VramBudgetRule&) = delete; };
// The physical rule again inside a VramBudgetRule (the slab grows back at the end of an ingestion).
struct VramPhysRule { int depth; VramPhysRule(); ~VramPhysRule(); VramPhysRule(const VramPhysRule&) = delete; VramPhysRule& operator=(const VramPhysRule&) = delete; };

// Test seam: replaces NVML's figure (total, free); returns false = NVML does not answer. nullptr = the real one.
void vram_dbg_set_reader(bool (*fn)(u64* total, u64* free));

} // namespace nc::gpu
