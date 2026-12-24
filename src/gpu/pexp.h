// pexp.h — GROUPED routed-expert products for the layer-major ingestion ("prefill") engine.
// Spec 05 §3.2 (packed MXFP4 records) and §4.5 (h = W1 r ; g = act(h) ; z += weight * (W2 g)).
//
// One MoE block of a layer-major pass over T tokens: every token t has up to top_k (expert, weight) pairs. Grouped by
// expert, expert e serves n_e tokens. For each expert present, pexp_run computes
//     H = act(R[tok] W1^T)   [n_e][hidden]          (rows of R gathered by token index)
//     Y = H W2^T             [n_e][latent]
// and adds weight * Y[row] into Z[tok]. These are real matrix products (each decoded weight is used by up to 64
// tokens from shared memory): compute-bound, fp32 FMA, exactly decoded weights.
//
//   Z[t] = (accumulate ? Z[t] : 0) + sum over the pairs of t given to the call of weight * W2_e act(W1_e R[t])
//
// NUMERICS / DETERMINISM
//  * fp32 activations, fp32 accumulation, weights decoded exactly (sign * E2M1 magnitude * 2^(scale - 127), all scale
//    bytes 0..255; a zero code is exactly 0 for every scale byte; a weight whose true value exceeds fp32 is +-inf,
//    like the spec formula). Every dot product is ONE sequential fp32 FMA chain over the input columns in ascending
//    order (k = 0, 1, ...), independent of the tile geometry and of the scheduling.
//  * The weighted sum into Z is done by a separate ordered reduction (no atomics): for every token, the pairs of one
//    "sub-run" (see below) are added one after the other, z = z + w * y (rounded product, then rounded sum, no FMA),
//    in ascending RANK order (PexpGroup::rank = position of the pair in the token's routing list, i.e. descending
//    routing key = the order of ref/ncref.py moe_routed), ties / no rank -> order of the groups in the call.
//    When all the pairs of a token are processed in one sub-run (always the case when the call's pair count is
//    <= max_pairs) the result is EXACTLY the reference's summation order: z = ((0 + w0 y0) + w1 y1) + ...
//  * Results are bitwise reproducible: same inputs, same bank parameters -> same bits (no dependence on timing).
//  * A call whose pairs exceed max_pairs is split into sub-runs ("waves") (consecutive groups; a group bigger than the space left
//    is split by tokens). Sub-runs are added to Z one after the other in call order: still deterministic, but a token
//    whose pairs straddle two sub-runs gets the summation order (sum of sub-run 1 in rank order) then sub-run 2 ...
//    Likewise a caller that splits one block's experts into several pexp_run calls (accumulate = true) gets the order
//    "call by call, rank order inside a call".
//
// EXPERT RECORDS = the checkpoint's canonical layout, unchanged (same as expert.h):
//   w1 codes [hidden][latent/2] | w1 scales [hidden][latent/32] | w2 codes [latent][hidden/2] | w2 scales [latent][hidden/32]
//   (low nibble = even column, magnitudes {0,.5,1,1.5,2,3,4,6}, bit 3 = sign; E8M0 scale per row and 32 input columns)
// latent and hidden must be multiples of 32 (tiny: 32 / 64, Nano: 768 / 4096 -> 3,342,336 bytes).
// In a slot of the bank, pexp_run may turn W2 to columns (codes [hidden][latent/2] | scales [hidden/32][latent]) when the
// expert serves many tokens; the next staging of the slot starts from the canonical order again. See PexpTune::flip_rows.
// A record is read either from a SLOT of the bank (staged by pexp_stage*, dependencies tracked automatically) or from
// any device address (e.g. gpu::slab_slot_ptr of the decode engine's VRAM slab: no copy at all; the caller then
// guarantees that the record is valid when the queued kernels run). Records must be 16-byte aligned.
//
// STREAMS
//  * pexp_run queues its work (one small metadata copy + ~6 kernels per chunk of rows in flight + 1 reduction launch per GiB of slots per sub-run) on the CALLING THREAD's current
//    stream (gpu::set_stream) and returns without waiting for the GPU. All runs of one bank must use the same stream
//    (checked). R must be ready on that stream; Z is final once that stream reaches the point of the call.
//    With PexpTune::streams = 2 every other chunk of a run goes to a stream of the bank, which waits for what the caller's
//    stream has queued and which the caller's stream waits for before the reduction: the rules for the caller are the same.
//  * Staging copies run on the bank's own non-blocking COPY STREAM, so that staging the next experts overlaps the
//    products of the current ones. Ordering is automatic: a run waits (on the device) for the last staging of every
//    slot it uses; a staging waits (on the device) for the last run that read the slot.
//  * Host sources of pexp_stage must stay valid and unchanged until pexp_stage_done(slot) (or pexp_stage_wait). Use
//    pinned memory (gpu::alloc_pinned) for truly asynchronous copies at full PCIe rate.
//  * The host blocks inside pexp_run (yielding the CPU) when it is more than 4 sub-runs or more than 8 chunks of rows
//    in flight ahead of the GPU: at most ~0.1 s of work (Nano) is ever queued, whatever T (display responsiveness).
//    With two streams: 16 chunks, in two submissions of 8.
//  * A bank is NOT thread-safe: the "asynchronous" staging is asynchronous on the DEVICE. All the calls on one bank
//    (pexp_stage*, pexp_run, pexp_free) must come from one thread or be serialised by the caller (an I/O thread that
//    stages while another thread is inside pexp_run would race on the slot bookkeeping and on the events).
//  * A record given by address (PexpGroup::rec) has no dependency tracking at all, even when the address lies inside
//    this bank's slots: use slot numbers for staged records.
#pragma once
#include "cuda.h"

namespace nc::gpu {

struct PexpBank;

struct PexpTune {
    int mode = 0;          // 0 = nibbles decoded inside the products (default, measured best)
                           // 1 = benchmark only: each expert decoded once into a transient fp32 copy (25 MB per Nano
                           //     expert) followed by the plain fp32 tiled GEMM. At most dec_max experts per sub-run.
    int dec_max = 8;       // mode 1: experts per sub-run (scratch = dec_max * 4 * latent * hidden * 2 bytes)
    int t64 = 48;          // tile choice for the tokens of one expert: 64-row tiles while >= t64 rows remain,
    int t32 = 16;          //   then a 32-row tile while > t32 rows remain, then 16-row tiles
    int rows_inflight = 0; // rows of a chunk (0 = 8192); clamped to pexp_rows_cap and max_pairs. Results do not depend on it.
    int streams = 1;       // 2 = consecutive chunks go to two streams in turn, each with its own H (rows * hidden * 4 more
                           //     bytes, 128 MiB on Nano): the end of a launch then shares the GPU with the next chunk. Pays for
                           //     runs of several chunks. Results do not depend on it.
    long long launch_fma = 0; // max multiply-adds of one GEMM launch, counting the PADDED tile rows (0 = 2^35). A launch
                           // always holds at least one tile. Also bounds a reduction launch to launch_fma / latent pairs
                           // (at least one token). Results do not depend on it (tests use tiny values).
    int flip_rows = 0;     // phase 2 of an expert that serves at least this many tokens of a call reads only the hidden
                           //     units that are not zero, on a W2 stored by columns: the first such call turns the slot's
                           //     W2 in place (0 = 128 tokens, -1 = never: every unit is multiplied, as for a record given by
                           //     address). Turning costs about 9 us, what one call gets back with about 128 tokens; a caller that
                           //     runs a slot through several calls can ask for less. Results do not depend on it.
    int bug = 0;          // checker self-test only: 1 = wrong magnitudes, 2 = scale off by one, 3 = nibble order,
                           // 4 = reduction order reversed. Must make the test FAIL (except 4: bitwise change only).
};

// latent, hidden: multiples of 32. n_slots >= 0 staging slots of record size in VRAM.
// max_pairs >= 1: per-pair OUTPUT SLOTS Y [max_pairs][latent] fp32 = the pairs of one wave. Give 10 T (top_k * T) to
// get one wave per call, hence exactly the reference summation order for every token.
// The kernels are compiled once per (latent, hidden, mode) and kept for the life of the process (creating a bank per
// prompt costs no recompilation).
// The activations H are bounded by the rows in flight: rows = min(tune.rows_inflight (0 = 8192), pexp_rows_cap,
// max_pairs) rows of [hidden] fp32, for each stream. Dies on bad dimensions or OOM.
// DEVICE MEMORY (pexp_device_bytes_for): n_slots * record (256-aligned) + streams * rows * hidden * 4 + max_pairs * latent * 4
//   + 4 * max_pairs * 52 (metadata ring; the same amount of pinned host memory) + 8 W2 matrices (13 MB) [+ mode 1 decode buffers].
//   Nano, max_pairs = 10 T, rows 8192: 128 MiB + T * 32,800 bytes (+ slots: 3.19 MiB each):
//   T = 4096: 270 MiB, T = 16384: 654 MiB, T = 65536: 2191 MiB (of which 1920 MiB = 1.875 GiB of output slots)
//   (measured with pexp_device_bytes; + 2,080 bytes per token of pinned host memory for the metadata ring).
// KERNEL DURATION: every GEMM launch covers at most `rows` rows of one chunk AND at most PEXP_LAUNCH_FMA = 2^35
//   multiply-adds counting the padded rows of its tiles (a 1-row group still costs a 16-row tile: the launch is cut by
//   tile count, 170 / 341 / 682 tiles of 64 / 32 / 16 rows at Nano size), a few ms on the RTX 5070 Ti whatever T and
//   whatever the group sizes. The ordered reduction of a wave is cut into launches over token ranges that read at
//   most 1 GiB of output slots each (measured: the whole reduction of 1.88 GiB of slots, T = 65,536, takes less than
//   29 ms, i.e. < 15 ms per launch).
PexpBank* pexp_create_dims(int latent, int hidden, int n_slots, int max_pairs, const PexpTune* tune = nullptr);
template <class Cfg> inline PexpBank* pexp_create(const Cfg& cfg, int n_slots, int max_pairs) {
    return pexp_create_dims(cfg.latent, cfg.exp_hidden, n_slots, max_pairs, nullptr);
}
void   pexp_load(int latent, int hidden);            // compiles and loads the kernels of such banks (any thread, gpu::use_context)
void   pexp_free(PexpBank*);             // gpu::sync() first, then releases everything
size_t pexp_record_bytes(int latent, int hidden);   // latent * hidden * 17 / 16
size_t pexp_device_bytes(const PexpBank*);           // slots + scratch + metadata ring
size_t pexp_device_bytes_for(int latent, int hidden, int n_slots, int max_pairs, const PexpTune* tune = nullptr);  // before creating
int    pexp_rows_cap(int latent, int hidden);        // max rows per launch: max(64, 2^35 / (latent * hidden))
int    pexp_slots(const PexpBank*);
int    pexp_max_pairs(const PexpBank*);
int    pexp_rows_inflight(const PexpBank*);
dptr   pexp_slot_ptr(const PexpBank*, int slot);     // device address of a slot (256-byte aligned; W2 perhaps by columns, see above)

// ---- staging (asynchronous, on the bank's copy stream)
void pexp_stage(PexpBank*, int slot, const void* host_record);     // host -> slot (pinned memory recommended)
void pexp_stage_dev(PexpBank*, int slot, dptr src_record);        // device -> slot (e.g. from the VRAM slab)
bool pexp_stage_done(PexpBank*, int slot);    // non-blocking: the last staging of this slot has completed
void pexp_stage_wait(PexpBank*, int slot);    // blocking
Stream pexp_copy_stream(const PexpBank*);

// ---- the products
struct PexpGroup {
    int slot = -1;              // >= 0: the record staged in this slot of the bank ...
    dptr rec = 0;               // ... else this device address (slot must be -1)
    bool rec_cols = false;      // the W2 of the record at rec is by columns (gpu/expert.h slab_slot_cols)
    int n = 0;                  // tokens served by this expert (0 allowed: the group is skipped)
    const i32* tok = nullptr;   // [n] token indices in [0, T); a token may appear at most ONCE per group (checked, dies)
    const f32* w = nullptr;     // [n] mixing weights
    const i32* rank = nullptr;  // [n] optional: position of the pair in the token's routing list (>= 0), the order of
                                // the reduction; nullptr = the order of the groups in the call
};
// R [T][latent] fp32 (16-byte aligned), Z [T][latent] fp32 (4-byte aligned); 1 <= T. 0 < clamp <= 1e30.
// accumulate = false: Z is zeroed first (tokens without any pair get 0). Host arrays may be reused at once on return.
void pexp_run(PexpBank*, dptr R, dptr Z, int T, const PexpGroup* groups, int n_groups, f32 clamp, bool accumulate);

// ---- an estimate of a routing, for the order of reads: out[e] (int32 [E], on the device) = the largest margin over the M rows
// between the key of expert e (as nc::route_topk forms it) and the row's K-th largest key, in steps of 2^-20: >= 0 when at
// least one row routes e. logits [M][E], bias [E]; first = out is started, else the rows are added to it. E <= 1024.
void pexp_margins(PexpBank*, dptr logits, dptr bias, int M, int E, int K, bool score_space, dptr out, bool first);

// ---- routing helper: token-major routing lists -> expert-major groups
// The pairs of token t are ids[t*top_k + j], w[t*top_k + j] for j < n[t] (descending routing key, ref order).
// Dies on an id outside [0, n_experts), n[t] outside [0, top_k], or an expert listed twice for one token.
struct PexpRouting {
    int n_experts = 0, top_k = 0, T = 0;
    std::vector<i32> start;     // [n_experts + 1]: the pairs of expert e are start[e] .. start[e+1]-1
    std::vector<i32> tok, rank; // tokens ascending within each expert
    std::vector<f32> w;
    int count(int e) const { return start[e + 1] - start[e]; }
    // group of expert e read from slot (or from rec when slot < 0)
    PexpGroup group(int e, int slot, dptr rec = 0) const {
        PexpGroup g; g.slot = slot; g.rec = slot >= 0 ? 0 : rec; g.n = count(e);
        g.tok = tok.data() + start[e]; g.w = w.data() + start[e]; g.rank = rank.data() + start[e];
        return g;
    }
};
PexpRouting pexp_route(int n_experts, int top_k, int T, const int* n, const int* ids, const f32* w);

} // namespace nc::gpu
