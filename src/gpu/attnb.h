// attnb.h — BATCHED attention for the layer-major ingestion ("prefill") engine: the '*' mixer over M consecutive
// tokens at once, on an existing AttCore (src/gpu/attn.h) whose caches it appends to exactly as attn_step does.
//
//     o = attn_prefill(core, qkv, ikw, iq, M, pos0)   ==   for t in 0..M-1: attn_step(core, qkv[t], ikw[t], iq[t], o[t], B=1, pos0+t)
//
// RESULT CONTRACT (tests/t_attnb.cpp checks all three on fp32 and FP8 caches, with and without progressive reservation):
//   * cache bytes: IDENTICAL to M successive attn_step calls (same append / FP8 quantisation kernel: attn_append of
//     attn.cpp, compiled from attn.cpp's own source with the core's own defines);
//   * selected positions: IDENTICAL (the indexer score of every (query, key) pair is computed with exactly the fp32
//     operation sequence of attn_score - same per-lane partial chains, same butterfly tree, same head order - so the
//     scores are bit-identical, and the exact top-idx_topk selection is done by attn.cpp's own selection kernels:
//     total order (score descending, position ascending), -0 == +0, NaN ranks like -inf);
//   * outputs o: BIT-IDENTICAL to attn_step with B = 1 (the engine's decode path): every row is attended by blocks of
//     J rows with J chosen by attn_step's B = 1 rule for that row, and combined in the same order. (attn_step with
//     B > 1 chooses J from the LAST row of its batch, so it differs from B = 1 in the fp32 summation order only.)
//   Rows are causal per row: row t (position p = pos0 + t) sees positions 0..p only, dense while p + 1 <= idx_topk,
//   sparse beyond, so a micro-batch may straddle the threshold.
//
// SCHEDULE (all on the calling thread's current stream; no sync but the one of the fused search and of the profile):
//   1. attn_begin_append (commits progressive memory, may call the allocation hook BEFORE anything is queued),
//      attn_append for the M rows (one launch).
//   2. dense rows (p + 1 <= idx_topk): attention blocks + combine, in chunks of AttbOpts::part_rows rows.
//   3. sparse rows, in passes of nq rows (nq * context <= the score budget, nq <= max_pass_rows):
//        [FP8 query quantisation] ; tiled indexer scores [nq][L] (SQ x SK tiles of queries x keys, every head) ;
//        level-1 histogram ; attn_sel_hist x 2 ; attn_sel_count ; attn_sel_write (attn.cpp's multi-block selection) ;
//        attention blocks through the index lists + combine, in chunks of part_rows rows.
//      From AttbOpts::fused_from tokens on the scores are not stored: a sampled threshold, one scoring pass that keeps the
//      candidates at or above it, an exact selection from those lists (attnb.cpp, "the fused search"). Passes are then
//      max_pass_rows rows at any context. The call ends with one synchronisation of the stream (to learn which rows, if
//      any, must be searched again the plain way); without the fused search it queues only.
//      attnb_dbg_capture_scores switches to the plain search (it needs every score).
//   Scratch: fixed by AttbOpts (does not grow with the context: the pass shrinks instead), see attnb_scratch_bytes.
//   Every launch is bounded: the largest is one score tile grid of at most score_bytes / 4 (query, key) pairs.
#pragma once
#include "attn.h"

namespace nc::gpu {

struct AttbOpts {
    // fp32 score scratch of one pass: nq * L * 4 bytes <= this. A pass should hold at least one score tile of 32 query
    // rows, i.e. score_bytes >= 128 * context. Below that a tile is paid in full for the few rows it scores (measured at
    // 262,144 with 8 MB = 8 rows per pass: indexer 74 us per token instead of 21).
    // 0 (default) = automatic: max(32 MB, 128 bytes x the core's max_ctx), i.e. 32 MB up to a context window of
    // 262,144 tokens (the value used before the automatic rule existed), 64 MB at 524,288, 128 MB at 1,048,576.
    // The pass size never changes the results (attnb_score_budget gives the value in effect).
    size_t score_bytes = 0;
    int part_rows = 32;               // rows per attention launch (scratch: part_rows * NBLKMAX * (2*heads + heads*hd) floats)
    int max_pass_rows = 256;          // most query rows of one sparse pass
    // target thread blocks of one selection launch (all rows of a pass together; at most 256 per row). The selection is the
    // same for any value. 0 (default) = by context L: 1024 below 40,960 tokens, 4096 below 163,840, 8192 from there on.
    // Measured, selection only, us per token at 16K / 64K / 256K / 1M tokens: 1024 blocks 0.41 / 2.47 / 9.4 / 37.6,
    // 4096 0.64 / 1.96 / 9.3 / 36.9, 8192 1.10 / 2.16 / 7.6 / 29.4.
    int sel_blocks = 0;
    // Smallest context of the fused search (0 = default, -1 = never, n > 0 = from n tokens on): the threshold of each row is
    // guessed from a sample of the keys, one pass over the keys keeps only the candidates at or above it, and the exact
    // top idx_topk is taken from that list. A row whose list turns out too short or too long is redone by the plain
    // search, so the selected positions are the same for any value. One synchronisation per call.
    int fused_from = 0;
    int fused_stride = 0;             // sampling stride (0 = by context); speed only
    // Smallest context at which the fused search starts with an integer pre-filter (0 = default, -1 = never; FP8 caches): an
    // upper bound of every score from 8-bit dot products discards most positions, the exact scores are computed for the
    // others only (attnb.cpp, ab_coarse, with the proof of the bound). Same lists for any value.
    int coarse_from = 0;
};

// qkv [M][qkv_cols], ikw [M][ikw_cols], iq [M][iq_cols] (may be 0 if pos0 + M <= idx_topk), o [M][out_cols] (must not
// alias the inputs; qkv 16-byte aligned). pos0 <= attn_len(core) (rows >= pos0 are replaced, as attn_step), pos0 + M <= max_ctx, M >= 1.
void attn_prefill(AttCore*, dptr qkv, dptr ikw, dptr iq, dptr o, int M, int pos0, const AttbOpts& opts = {});

// Device bytes of the scratch attn_prefill allocates for this core's shape with these options (allocated on first use,
// kept and shared by every core of the same shape; grown if a later call asks for more).
size_t attnb_scratch_bytes(const AttCore*, const AttbOpts& opts = {});
// The score budget in effect for this core with these options (AttbOpts::score_bytes, or the automatic value for 0).
size_t attnb_score_budget(const AttCore*, const AttbOpts& opts = {});
void attnb_load(AttCore*);        // compiles and loads the kernels now (any thread, gpu::use_context)
void attnb_release_scratch();     // frees the scratch of every shape (waits for queued kernels)

// Profiling (benchmarks): while set, attn_prefill records GPU timing events around its phases, synchronises at its end
// and adds the elapsed milliseconds. ms: 0 append, 1 indexer scores (+ query quantisation), 2 selection
// (+ the sampled threshold of the fused search), 3 attention. fused_rows / redone_rows: rows of the fused search, and those
// of them searched again the plain way. coarse_rows: rows of the integer pre-filter, long_rows: those it kept too much for.
struct AttbProfile { double ms[4] = {0, 0, 0, 0}; long long launches = 0, passes = 0, calls = 0, fused_rows = 0, redone_rows = 0, coarse_rows = 0, long_rows = 0; };
void attnb_set_profile(AttbProfile*);

// Test seam: while dst != 0, every sparse pass copies its index lists to dst + row * idx_topk int32 (row = batch row of
// the call); dense rows are left untouched. dst must hold M * idx_topk int32.
void attnb_dbg_capture_sel(dptr dst);
// Test seam : while dst != 0, every sparse pass also copies the fp32 indexer scores of its rows: the
// L = pos0 + row + 1 scores of batch row `row` go to dst + row * stride fp32 (stride >= pos0 + M). One device copy per
// row: for tests only.
void attnb_dbg_capture_scores(dptr dst, int stride);

} // namespace nc::gpu
