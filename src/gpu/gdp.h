// gdp.h — Gated DeltaProduct (GDP) linear-attention step on the GPU (docs/spec/03, DESIGN.md §5.3).
//
// The engine runs the projections; this module owns everything between them:
//     qkvg = mv(wqkvg, x) ; db = mv(wdb, x) ; y = gdp_step(qkvg, db) ; out = mv(wo, y)
// One kernel launch per step (H thread blocks, one per head), never a sync. State lives on the GPU.
//
// DEVIATIONS from DESIGN.md §5.3 (semantics unchanged):
//   * src/load/config.h did not exist when this module was written, so the module does not include it. The real
//     constructor takes a small GdpDims; `gdp_create(const ModelConfig&, conv, negA, dt_bias, onorm)` of DESIGN.md is
//     provided as a constrained template that reads cfg.gdp_heads / gdp_dk / gdp_dv / gdp_r / gdp_conv / norm_eps,
//     so the call site is exactly the one of the contract.
//   * Additions: gdp_create_geo (explicit thread geometry), gdp_destroy, gdp_dims, gdp_state_floats / gdp_save /
//     gdp_load (device-side snapshot for MTP rollback, spec 03 §6.1 option (b)), gdp_S / gdp_hist (raw state
//     pointers, used by the tests).
//   * The state update uses the rank-R rewrite of spec 03 §5 (one read pass + one write pass over S) instead of the
//     literal loop; tests/t_gdp.cpp compares it with the literal loop (fp32 and double).
//   * Everything is fp32 except the last step of the decay factor alpha = exp(g), g = negA * softplus(d + dt_bias):
//     for |g| < 1/32 one thread per head evaluates exp(g) by its Taylor series in double precision and rounds to fp32
//     (= the correctly rounded fp32 value). The GPU's single-precision expf is biased near 0 and the bias compounds in
//     the state of long-memory heads (see gdp.cpp; tests/t_gdp.cpp "long memory").
//   * Default thread geometry: more than 256 threads per block only for head shapes no bigger than Nano's
//     (R <= 3, W <= 4, dv <= 64, <= 16 state columns per thread); everything else uses 256 threads, which always launch.
#pragma once
#include "cuda.h"

#ifndef NC_MAX_B
#define NC_MAX_B 4
#endif

namespace nc::gpu {

struct GdpDims {
    int heads;      // H
    int dk;         // key / query head dim
    int dv;         // value head dim
    int r;          // delta-rule updates per token (num_householder)
    int conv;       // W, conv kernel size (>= 1); history = W-1 raw frames
    f32 norm_eps;   // eps of the per-head output RMS norm (params.json norm_eps)
    int channels() const { return heads * dk + heads * r * dk + heads * r * dv; }   // C
    int qkvg_cols() const { return channels() + heads * dv; }                       // row width of qkvg
    int db_cols() const { return heads + heads * r; }                               // row width of db
    int out_cols() const { return heads * dv; }                                     // row width of y
};

struct GdpCore;

// conv    [C][W]   depthwise taps, channel order q | k | v (head-major inside each part), tap W-1 = current token
// negA    [H]      -exp(A_log)
// dt_bias [H]
// onorm   [H*dv]   gain of the per-head RMS norm
GdpCore* gdp_create(const GdpDims&, const std::vector<f32>& conv, const std::vector<f32>& negA,
                    const std::vector<f32>& dt_bias, const std::vector<f32>& onorm);

// Same with an explicit thread geometry (tests / tuning): `threads` per block (multiple of 32, <= 1024) and `tpr`
// threads per row of S (power of two <= 32). threads == 0 selects the default geometry.
GdpCore* gdp_create_geo(const GdpDims&, const std::vector<f32>& conv, const std::vector<f32>& negA,
                        const std::vector<f32>& dt_bias, const std::vector<f32>& onorm, int threads, int tpr);

// DESIGN.md signature: gdp_create(const ModelConfig&, conv, negA, dt_bias, onorm)
template <class Cfg>
    requires requires(const Cfg& c) { c.gdp_heads; c.gdp_dk; c.gdp_dv; c.gdp_r; c.gdp_conv; c.norm_eps; }
inline GdpCore* gdp_create(const Cfg& c, const std::vector<f32>& conv, const std::vector<f32>& negA,
                           const std::vector<f32>& dt_bias, const std::vector<f32>& onorm) {
    return gdp_create(GdpDims{c.gdp_heads, c.gdp_dk, c.gdp_dv, c.gdp_r, c.gdp_conv, c.norm_eps}, conv, negA, dt_bias, onorm);
}

// qkvg[B][C + H*dv]  : raw projections, channels q | k | v (C = H*dk + H*R*dk + H*R*dv) then the output-gate logits
// db[B][H + H*R]     : decay logits | beta logits (beta index h*R + u)
// y[B][H*dv]         : gated, group-normed read (the input of wo). Must not alias qkvg or db.
// Applies conv+SiLU, gates, L2 norms, the R delta-rule updates and the read for B consecutive tokens, in order
// (spec 03 §4.2-4.6); updates the conv history and the state S. 1 <= B <= NC_MAX_B. Asynchronous (one launch).
void gdp_step(GdpCore*, dptr qkvg, dptr db, dptr y, int B);
// Two consecutive tokens like gdp_step(.., 2), of which the second may have to be taken back: rows qkvg[b * qkvg_stride],
// db[b * db_stride] (floats; so the db values may stand behind the qkvg values of the same row), and the state after the
// FIRST token is also written to S0 [H][dv][dk] and hist0 [C][W-1]. Copying both back over gdp_S / gdp_hist undoes the
// second token. Under set_run_if the launch does nothing at all when its word is 0. Same bits as two gdp_step(.., 1).
void gdp_step_pair(GdpCore*, dptr qkvg, dptr db, dptr y, int qkvg_stride, int db_stride, dptr S0, dptr hist0);
void gdp_reset(GdpCore*);                                     // zero state and history (asynchronous)
void gdp_destroy(GdpCore*);

const GdpDims& gdp_dims(const GdpCore*);
dptr gdp_S(GdpCore*);                                         // S[H][dv][dk] fp32
dptr gdp_hist(GdpCore*);                                      // hist[C][W-1] fp32, oldest frame first
size_t gdp_state_floats(const GdpCore*);                      // H*dv*dk + C*(W-1)
void gdp_save(GdpCore*, dptr dst);                            // dst[gdp_state_floats] <- S | hist   (ordered with the kernels)
void gdp_load(GdpCore*, dptr src);                            // S | hist <- src

// ---------------------------------------------------------------------------------------------------------------------
// PREFILL (additive): M consecutive tokens at once, M = 1 .. any (thousands). Same layouts as gdp_step:
//     qkvg[M][C + H*dv], db[M][H + H*R], y[M][H*dv] (y must not alias qkvg or db).
// Continues from and updates S and the conv history exactly as M successive gdp_step(.., 1) calls would, and the
// results are BIT-IDENTICAL to them (same fp32 operations in the same order, same thread geometry for the row sums of
// S; tests/t_gdp.cpp checks equality to the bit on 80+ shapes / geometries, every scan setting, and long sequences).
// It can be mixed freely with gdp_step, gdp_save / gdp_load and gdp_reset on the same core.
// Work split (all asynchronous, no sync, queued on the current stream), per chunk of tokens:
//   1. prep  (parallel over tokens x heads): conv + SiLU with the carried history, gates, the Gram products of the
//            raw keys / query and their L2 factors, silu(output gate)  -> a per-(token, head) record in `scratch`
//   2. scan  (parallel over heads x rows of S, sequential over the tokens): the rank-R state update of spec 03 §5 and
//            the gated read (rows of S are independent in the recurrence; only the RMS norm couples them). Default:
//            the records of a few tokens at a time are staged in shared memory (cp.async, double-buffered).
//   3. norm  (parallel): per-head RMS norm of the gated read, in place in y
// then one history update. The chunk length is scratch_bytes / gdp_prefill_bytes_per_token, at most 4096 tokens per
// launch (kernel-duration bound: the scan launch is sequential over its chunk, ~0.5 us per token at Nano size, so the
// longest launch measured is ~2 ms; any M is accepted; there is no other device allocation).
// Shapes much larger than Nano : the tokens per launch are also bounded by a work budget of 3e10 multiply-adds
// (gdp.cpp pf_launch_cap; Nano = 9.4e5 per token, so every shape up to 8 x Nano's work per token keeps 4096). Measured
// with it, RTX 5070 Ti, longest launch: Nano 1.9 ms (4096 tokens) ; 24 heads dk 512 dv 256: 5.9 ms for 1024 tokens
// (cap 2274) ; 8 heads dk 1024 dv 1024: 13.3 ms at its cap of 880 tokens (without the budget: 62 ms, and 0.5 s for
// 64 such heads) ; 96 Nano heads: 2.4 ms for 2048 tokens. The chunk length never changes the results.
// Measured (RTX 5070 Ti, Nano shape, queued, one sync at the end): 0.72-0.78 us per token per
// layer for M = 2048 .. 8192 (prep 0.23, scan 0.48, norm 0.01), i.e. ~23-25 us per token for the 32 GDP layers;
// gdp_step B = 4 on the same tokens: 5.3 us per token.
size_t gdp_prefill_bytes_per_token(const GdpCore*);           // Nano, default geometry: 88,320 bytes (24 heads x 920 floats)
// scratch: device buffer of scratch_bytes >= gdp_prefill_bytes_per_token, 16-byte aligned, not used by anything else
// until the queued work is done (one scratch can serve every GDP layer of a model when they run in order on one stream).
void gdp_prefill(GdpCore*, dptr qkvg, dptr db, dptr y, int M, dptr scratch, size_t scratch_bytes);
// Same with a scratch owned by the module: one buffer shared by every core, chunks of 1024 tokens (90 MB at Nano size;
// fewer tokens for a shape whose 1024 tokens would exceed 256 MB), grown on first use for a larger shape (that growth
// is the only sync). Not for concurrent use from several streams.
void gdp_prefill(GdpCore*, dptr qkvg, dptr db, dptr y, int M);
void gdp_prefill_release_scratch();                           // frees the module-owned scratch (syncs first)

// Tuning and diagnostics (tests / benchmarks; results are bit-identical whatever the setting):
//   gdp_prefill_tune: settings read when a core compiles its prefill kernels (its first gdp_prefill), so set them
//   BEFORE creating the cores they should apply to. variant: -1 automatic (= 2 when two batches of records fit in
//   48 kB of shared memory, else 1), 1 = scan reading the records from L2, 2 = scan staging the records in shared
//   memory; threads: threads per scan block (0 automatic: 256, capped at dv * threads-per-row); tokens_per_batch:
//   staged batch (0 automatic: as many as fit, <= 16). Dies on a setting that would break the scan's row / warp
//   layout: variant must be -1, 1 or 2; threads 0 or a multiple of 32 in 32..1024; tokens_per_batch >= 0.
//   (`threads` applies to the staged scan only; the L2 scan always uses 64 threads per block.)
void gdp_prefill_tune(int variant, int threads, int tokens_per_batch);
int gdp_prefill_variant(GdpCore*);                            // the scan variant this core uses (compiles if needed)
struct GdpPrefillProfile { double prep_ms = 0, scan_ms = 0, norm_ms = 0, max_launch_ms = 0; long chunks = 0; };
void gdp_prefill_profile(bool on);                            // on: time every phase with events (syncs per chunk!)
GdpPrefillProfile gdp_prefill_profile_read();                 // accumulated since the last gdp_prefill_profile(true)

} // namespace nc::gpu
