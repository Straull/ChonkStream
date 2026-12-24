// expert.h — routed MXFP4 experts resident in VRAM (DESIGN.md §5.4, spec 05 §3.2 and §4.5).
//
//   z[b] = sum_k weight[b][k] * W2_k act(W1_k r[b])        act(a) = relu(clamp * tanh(a / clamp))^2
//
// A slab holds n_slots expert records in the checkpoint's canonical byte layout, unchanged:
//   w1 codes  [hidden][latent/2]   U8, low nibble = even column, E2M1 magnitude {0,.5,1,1.5,2,3,4,6}, bit 3 = sign
//   w1 scales [hidden][latent/32]  U8, E8M0: 2^(byte-127) for the 32 consecutive input columns of that row
//   w2 codes  [latent][hidden/2]
//   w2 scales [latent][hidden/32]
// (Nano: latent 768, hidden 4096, 3,342,336 bytes.) latent and hidden must be multiples of 32 and <= 32768.
//
// DEVIATIONS FROM DESIGN.md §5.4 (semantics kept):
//  1. slab_create(const ModelConfig&, int) is a function template over the config type: it reads cfg.latent,
//     cfg.exp_hidden and cfg.top_k and forwards to slab_create_dims(). The call `slab_create(cfg, n)` is unchanged; the
//     template only removes this header's dependency on src/load/config.h.
//  2. The (slot, weight) list is not uploaded to a device buffer: it travels inside the two kernel launches as a
//     by-value kernel argument (no cuMemcpy at all, hence no implicit synchronisation). A device-buffer upload path
//     exists as a fallback for very large top_k (and can be forced with ExpertTune::pairs_by_value = 0).
//
// CONVENTIONS
//  * slots / weights are [B][top_k] with FIXED stride top_k: the pairs of row b are slots[b*top_k + k],
//    weights[b*top_k + k] for k < n[b]; entries k >= n[b] are ignored. For B == 1 this is simply the first n[0] entries.
//  * 0 <= n[b] <= top_k, 1 <= B <= EXPERT_MAX_B. A row with n[b] == 0 gives z[b] = 0. z is overwritten.
//  * The same slot may appear several times (in one row or in several rows); every pair is evaluated independently.
//  * r is [B][latent] fp32, z is [B][latent] fp32, both 4-byte aligned device pointers (16-byte alignment of r is
//    used when present). r is only read by the first launch and z only written by the second.
//  * |r| must be < 2^31 and 0 < clamp <= 1024 (the kernels work on inputs pre-multiplied by 2^96, see expert.cpp).
//  * experts_run queues two kernel launches (one if no row has a pair) and returns; it never synchronises.
//    Consecutive calls on the same slab may be queued back to back (they share one scratch buffer, in stream order).
//  * Scale bytes 0..255 are all decoded as finite 2^(byte-127) (two-factor product), so an all-zero block with
//    scale byte 255 contributes exactly 0 (base.h's mxfp4_weight gives 0 * inf = NaN for that case).
//  * A used slot must have been filled by slab_upload; anything else dies.
#pragma once
#include "cuda.h"

namespace nc::gpu {

constexpr int EXPERT_MAX_B = 4;      // = NC_MAX_B of DESIGN.md

struct ExpertSlab;

// Launch geometry / kernel variants. 0 (or -1) = automatic; only tests and benchmarks need to set anything.
struct ExpertTune {
    int r1 = 0, ru1 = 0;         // phase 1 (h = W1 r): rows per thread block, rows whose loads are issued together
    int r2 = 0, ru2 = 0;         // phase 2 (z += w * W2 g): same
    int pl2 = 0;                 // phase 2: pairs of a batch row evaluated concurrently inside one thread block
    int pairs_by_value = -1;     // 1: pair list as a kernel argument, 0: uploaded to a device buffer, -1: auto
    int dec = 0;                 // nibble decode: 0 = native (the E2M1 code used as an fp32 bit pattern, default),
                                 // 1 = 16-entry table held in a 32-bit constant, 2 = arithmetic with a fix-up,
                                 // 3 = benchmark only: loads without decode (read ceiling, garbage output)
    int phases = 3;              // benchmark only: 1 = launch phase 1 only, 2 = phase 2 only (reads a stale scratch)
    int bug = 0;                 // checker self-test only: 1 = wrong magnitude for some codes, 2 = single-factor
                                 // scale, 3 = nibble order swapped. Must make the test FAIL.
};

size_t expert_record_bytes(int latent, int hidden);        // latent * hidden * 17 / 16

// n_slots records of VRAM, NOT initialised; plus a small scratch buffer. The records are allocated in chunks of
// chunk_slots consecutive slots (one device allocation each; the last chunk may be shorter). chunk_slots <= 0 = the
// default: as many slots as fit in 1 GiB. The chunk is the unit in which slab_shrink gives memory back.
ExpertSlab* slab_create_dims(int latent, int hidden, int top_k, int n_slots, const ExpertTune* tune = nullptr, int chunk_slots = 0);
template <class Cfg> inline ExpertSlab* slab_create(const Cfg& cfg, int n_slots, int chunk_slots = 0) {
    return slab_create_dims(cfg.latent, cfg.exp_hidden, cfg.top_k, n_slots, nullptr, chunk_slots);
}
void slab_free(ExpertSlab*);                               // waits for the queued kernels (gpu::sync), then releases

// ---- giving VRAM back (e.g. to growing attention caches)
// slab_shrink(s, keep): the slab keeps slots [0, keep) and releases every chunk that lies entirely at or beyond `keep`.
// keep must be a chunk boundary (the first slot of an allocated chunk: a multiple of slab_chunk_slots until slab_grow
// appended chunks after a short one) or >= slab_slots (no-op); 0 releases every record.
// Slots [0, keep) keep their number, address and content; slots >= keep no longer exist (experts_run / slab_upload /
// slab_slot_ptr die on them). Synchronises with the GPU first (gpu::sync: kernels queued earlier may still read the
// released records), then releases. Returns the bytes released (the device allocations' sizes). The scratch buffer
// stays. The caller must make sure that nothing still refers to the released slots (src/tier: Tiers::shrink_vram).
size_t slab_shrink(ExpertSlab*, int keep);
// the slab grows back: appends chunks of slab_chunk_slots slots (the last one shorter if needed) until
// the slab has n_slots slots, as long as at least min_free bytes of VRAM stay free after each allocation (vram_free(),
// vram.h, is checked before every chunk). Existing slots keep their number, address and content; new slots are empty (never
// uploaded). Chunks may have different sizes (a short chunk can sit in the middle after a grow): "chunk boundary" means
// the first slot of an allocated chunk. No synchronisation (nothing queued can refer to the new slots). Returns the
// slots added (0 when not even one chunk fits).
int    slab_grow(ExpertSlab*, int n_slots, size_t min_free);
// Game mode (src/tier/vmode.h): slab_grow never takes the slab past max_slots slots (< 0 = no limit, the default),
// whoever asks (a reset's regrow, an ingestion, slab_to). Existing slots are not touched: shrinking is the caller's.
void   slab_set_limit(ExpertSlab*, int max_slots);
int    slab_limit(const ExpertSlab*);
size_t slab_stride(const ExpertSlab*);                     // bytes of VRAM per slot (the record rounded up to 256)
int    slab_chunk_slots(const ExpertSlab*);                // slots per chunk
// The largest chunk boundary `keep` < slab_slots() whose slab_shrink(keep) releases at least `bytes` (0 if even
// releasing everything is not enough, i.e. then keep = 0 releases what there is). bytes == 0 -> slab_slots().
int    slab_shrink_target(const ExpertSlab*, size_t bytes);
size_t slab_bytes(const ExpertSlab*);                      // bytes of the record chunks currently allocated

// Copies one canonical record (expert_record_bytes) into a slot. Synchronous (gpu::upload); may overwrite a used slot.
void slab_upload(ExpertSlab*, int slot, const u8* canonical_record);
// Asynchronous variants (gpu::upload_async / download_async on the calling thread's CURRENT stream, i.e. ordered like a
// kernel: kernels queued before still read the old record, kernels queued after read the new one). The host buffer
// must be page-locked (gpu::alloc_pinned) for the copy to be truly asynchronous, and must stay unchanged (upload) /
// unread (download) until an event recorded after the copy has completed. slab_upload_async marks the slot filled.
void slab_upload_async(ExpertSlab*, int slot, const u8* pinned_canonical_record);
void slab_download_async(ExpertSlab*, int slot, u8* pinned_dst);
// The canonical record of a slot, synchronously (the slot itself may hold another order: slab_set_cols).
void slab_download(ExpertSlab*, int slot, u8* dst);

// W2 BY COLUMNS. A slab can be told to keep the second matrix of its records by columns, codes
// [hidden][latent/2] | scales [hidden/32][latent] (the order gpu/pexp.h gives the slots of its bank), so that experts_run_y and
// experts_run_y_pair read only the columns whose hidden activation is not zero. Same bits. Records still enter and leave in the
// canonical order: an upload writes it into the slot, and two small kernels turn W2 in place, at the first use of the slot
// (experts_run_y*) or before, in slab_turn: the slots written on the default stream and not turned yet, if there are at least
// `least` (about 10 us each; returns their number).
// slab_slot_cols: what the slot holds now, for whoever reads slab_slot_ptr. slab_download* turn it back on the way out.
// Uses, slab_turn, downloads and slab_set_cols belong to the default stream; off turns every slot back. experts_run and
// experts_run_listed die on such a slab. Takes four W2 of VRAM (6.4 MB for Nano). slab_can_cols: the dimensions allow it.
void slab_set_cols(ExpertSlab*, bool on);
bool slab_cols(const ExpertSlab*);
bool slab_slot_cols(const ExpertSlab*, int slot);
int  slab_turn(ExpertSlab*, int least = 1);
void slab_turn(ExpertSlab*, const int* slots, int n);      // these slots, whose copies are complete (whatever stream wrote them)
bool slab_can_cols(int latent, int hidden, int top_k);

// z[b][latent] = sum_{k < n[b]} weights[b*top_k + k] * W2 act(W1 r[b]) of slot slots[b*top_k + k]
void experts_run(ExpertSlab*, dptr r, dptr z, int B, const int* n, const int* slots, const f32* weights, f32 clamp);

// experts_run for one row whose pair list a KERNEL has written (a slab created with ExpertTune::pairs_by_value = 0): the
// host does not know how many of the at most top_k pairs there are. slab_pairs gives where the list goes: device address and
// layout {u64 record address[maxp]; f32 weight[maxp]; i32 start[EXPERT_MAX_B + 1] = {0, n, n, ..}; i32 total = n}.
struct SlabPairs { dptr list = 0; int maxp = 0; };
SlabPairs slab_pairs(const ExpertSlab*);
void experts_run_listed(ExpertSlab*, dptr r, dptr z, f32 clamp);

// Canonical per-expert outputs, B = 1: Y[rows[p]][latent] = W2_p act(W1_p r) for the record in slot
// slots[p], UNWEIGHTED, p < n, in the canonical arithmetic of src/cpu/canon.h — bit-identical to the CPU's
// CpuExperts::evaluate_each and to canon::eval_canonical (tests/t_canon; tests/t_tier R). Rows not named are not written.
// r: latent floats (4-byte aligned); Y: 16-byte aligned, rows of latent floats. 0 <= n <= 4 * top_k (rounded up to even).
// Two launches (none if n == 0); shares the slab's scratch with experts_run (stream order). latent <= 1024.
void experts_run_y(ExpertSlab*, dptr r, dptr Y, int n, const int* slots, const int* rows, f32 clamp);
// Launch geometry and load scheduling of experts_run_y (time only, same values); read at every call, variants are kept.
struct ExpertYTune {
    int r1 = 32, ru1 = 4;      // (r1 = 0: chosen by the number of pairs, see y_init) phase 1: hidden units per thread block, rows whose loads are issued together
    int r2 = 4, ru2 = 4;       // phase 2: output rows per thread block, rows whose loads are issued together
    int pipe = 0;              // phase 1 issues the loads of the next ru1 rows before it consumes the current ones
    int w2pre = 0;             // phase 1 prefetches the pairs' W2 into the L2
};
extern ExpertYTune experty_tune;
// The same for two inputs at once (two consecutive tokens): pair p applies the record in slots[p] to input inputs[p] (0 or 1,
// at r + inputs[p] * r_stride floats) and writes Y[rows[p]]. A record named for both inputs is read and decoded once. The
// bits of experts_run_y. 0 <= n <= 2 * top_k. Two launches.
void experts_run_y_pair(ExpertSlab*, dptr r, int r_stride, dptr Y, int n, const int* slots, const int* inputs, const int* rows, f32 clamp);

// EXPERTS QUEUED BEFORE THEIR LIST IS KNOWN (one input; a slab with W2 by columns). experts_early_queue queues, on the current
// stream, a gate and the two kernels of experts_run_y, which take their list from memory: the caller can then submit them
// together with kernels of another stream that run at the same time. The gate polls a host-mapped word until the host has
// released its ticket, at most limit_us of GPU time (1 .. 100000); then it hands the list over, or an empty one.
//   experts_early_release: once per ticket, in ticket order, with the list of experts_run_y (n = 0: nothing is computed; at
//     most top_k). Every slot must be slab_ready (a caller computes the others with experts_run_y).
//   experts_early_outcome: 1 the kernels got the released list, 0 the gate gave up before (nothing is computed: queue the
//     experts again), -1 not known yet. Of the last 7 tickets.
// r_stride > 0: two inputs, as experts_run_y_pair (r_stride floats apart); the list then comes with inputs and holds at most 2 top_k.
// Same bits as experts_run_y. ORDER IS THE CALLER'S BUSINESS (events): the kernels read r and the slots, write Y and use the
// slab's scratch, like experts_run_y; whatever writes a slot must be ordered against them both ways.
u32  experts_early_queue(ExpertSlab*, dptr r, dptr Y, f32 clamp, u32 limit_us, int r_stride = 0);
void experts_early_release(ExpertSlab*, u32 ticket, int n, const int* slots, const int* rows, const int* inputs = nullptr);
int  experts_early_outcome(const ExpertSlab*, u32 ticket);
void experts_early_prepare(ExpertSlab*, bool pair = false);                   // compiles the kernels now rather than at the first use
bool slab_ready(const ExpertSlab*, int slot);              // the slot holds a record with W2 by columns
struct EarlyTune {                                         // time only
    int rows = 128;                                        // output rows per thread block of the second kernel: 64 or 128
    bool pair_pipe = false;                                // two inputs: the first kernel issues the loads of its next rows early (nc --ffn-cols)
};
extern EarlyTune early_tune;

int    slab_slots(const ExpertSlab*);                      // current number of slots (reduced by slab_shrink)
int    slab_top_k(const ExpertSlab*);
size_t slab_record_bytes(const ExpertSlab*);
bool   slab_filled(const ExpertSlab*, int slot);
dptr   slab_slot_ptr(const ExpertSlab*, int slot);         // device address of the record (16-byte aligned; W2 by columns if slab_slot_cols)
const ExpertTune& slab_tune(const ExpertSlab*);            // the geometry actually used (auto values resolved)

} // namespace nc::gpu
