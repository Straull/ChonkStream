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
// the slab has n_slots slots, as long as at least min_free bytes of VRAM stay free after each allocation (mem_free() is
// checked before every chunk). Existing slots keep their number, address and content; new slots are empty (never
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

// z[b][latent] = sum_{k < n[b]} weights[b*top_k + k] * W2 act(W1 r[b]) of slot slots[b*top_k + k]
void experts_run(ExpertSlab*, dptr r, dptr z, int B, const int* n, const int* slots, const f32* weights, f32 clamp);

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

int    slab_slots(const ExpertSlab*);                      // current number of slots (reduced by slab_shrink)
int    slab_top_k(const ExpertSlab*);
size_t slab_record_bytes(const ExpertSlab*);
bool   slab_filled(const ExpertSlab*, int slot);
dptr   slab_slot_ptr(const ExpertSlab*, int slot);         // device address of the record (16-byte aligned)
const ExpertTune& slab_tune(const ExpertSlab*);            // the geometry actually used (auto values resolved)

} // namespace nc::gpu
