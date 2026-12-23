// attn.h — '*' mixers on the GPU: softmax MQA attention with the DSA indexer and K / V / indexer-key caches
// (docs/spec/04, DESIGN.md §5.3). Caches: fp32 (default) or FP8 (AttOpts::fp8); allocated in full (default) or grown on
// demand inside a reserved address range (AttOpts::grow).
//
// The engine runs the projections; this module owns everything between them:
//     qkv = mv(wqkv, x) ; ikw = mv(idx_wkw, x) ; [iq = mv(idx_wq, layernorm(x, qn_w, qn_b))] ;
//     o = attn_step(qkv, ikw, iq) ; out = mv(wo, o)
// attn_step never syncs. Launches per attn_step: 2 in the dense regime (every context of the batch <= idx_topk; 3 with
// FP8 caches), 8 in the sparse regime (5 with the single-block selection kernel, see AttOpts::big_select_from).
//
// Semantics fixed by this module where the spec leaves a choice:
//   * by default the caches are fp32 and hold the values as given (no FP8 fake-quantisation: DESIGN.md §3); with
//     AttOpts::fp8 they hold the FP8 rows of spec 04 §3.4 / §5 and every reader sees the dequantised values;
//   * top-k ties: the lower index wins (spec 04 Q3: unspecified in the reference); a score of -0 equals +0; a NaN
//     score ranks like -inf (as in ref/ncref.py);
//   * no forced inclusion of the current token in the sparse regime (spec 04 §3.5).
//
// DEVIATIONS from DESIGN.md §5.3 (semantics unchanged):
//   * src/load/config.h did not exist when this module was written, so the module does not include it. The real
//     constructor takes a small AttDims; `attn_create(const ModelConfig&, qn_w, qn_b, kn_w, kn_b, max_ctx)` of
//     DESIGN.md is provided as a constrained template reading cfg.dim / att_heads / att_head_dim / idx_heads /
//     idx_dim / idx_topk / idx_eps, so the call site is exactly the one of the contract.
//   * attn_step accepts pos0 <= attn_len(): rows >= pos0 are dropped first (an implicit attn_truncate(pos0)), so a
//     rejected speculative batch can simply be overwritten. pos0 > attn_len() (a gap) is fatal.
//   * Additions: attn_destroy, attn_dims, attn_max_ctx, and read-only debug accessors used by the tests
//     (attn_K / attn_V / attn_IK caches, attn_dbg_scores / attn_dbg_sel of the last sparse step).
//   * Additions for long contexts: AttOpts (FP8 caches, FP8 indexer query, progressive reservation), the allocation
//     hook, attn_reserve and the memory accessors. attn_create(cfg, qn_w, qn_b, kn_w, kn_b, max_ctx) is unchanged.
//   * Additions for sessions (save / restore a conversation, src/model/session): attn_cache_layout, attn_export,
//     attn_import (tests/t_session.cpp).
#pragma once
#include "cuda.h"

#ifndef NC_MAX_B
#define NC_MAX_B 4
#endif

namespace nc::gpu {

struct AttDims {
    int dim;        // model dim (length of the indexer query norm qn_w / qn_b)
    int heads;      // query heads
    int head_dim;   // hd: one shared K head and one shared V head of this size (MQA)
    int idx_heads;  // indexer heads
    int idx_dim;    // indexer head dim (= length of an indexer key)
    int idx_topk;   // dense attention while the context length is <= idx_topk
    f32 idx_eps;    // eps of the two indexer LayerNorms (dsa.norm_eps)
    int qkv_cols() const { return heads * head_dim + 2 * head_dim; }
    int ikw_cols() const { return idx_dim + idx_heads; }
    int iq_cols() const { return idx_heads * idx_dim; }
    int out_cols() const { return heads * head_dim; }
};

struct AttCore;

// Options of one core. The default (all false / 0) is the original behaviour: fp32 caches allocated in full.
struct AttOpts {
    // FP8 caches (spec 04 §3.4, §5). At cache write K and V are quantised per group of 128 consecutive values (the
    // last group of a head_dim that is not a multiple of 128 is shorter) and the k_norm'ed indexer key as one group:
    // scale = amax / 448 rounded UP to a power of two (exact powers unchanged, amax 0 -> scale 0), codes =
    // RNE_E4M3(clamp(x / scale, +-448)). Stored: codes + one scale byte per group (the biased exponent of the scale).
    // Everything that reads the caches (dense and sparse attention, indexer scores, a token attending to itself)
    // uses exactly the fp32 values code * scale (the indexer score of a key is computed on its codes and multiplied by
    // its scale, a power of two). Bytes per token: attn_bytes_per_token() (Nano: 516 + 132 = 648 instead of 2560).
    // One more launch per dense step (3): the rows are quantised before they are attended.
    bool fp8 = false;
    // FP8 quantisation of the indexer QUERY (spec 04 §3.4): each head's query is replaced by its FP8 value (one scale
    // per (token, head)) before scoring. Only changes which idx_topk positions are selected. Independent of `fp8`.
    bool fp8_query = false;
    // Progressive reservation: every cache array is one reserved device address range of max_ctx tokens, backed by
    // memory chunk by chunk (CUDA virtual memory management) as the context grows; attn_step commits what the batch
    // needs before it queues its kernels. If the driver has no VMM support the caches are allocated in full
    // (attn_progressive() tells). See attn_set_alloc_hook.
    bool grow = false;
    // Growth step of one cache array in bytes (0 = 2 MB), rounded up to the driver's granularity (2 MB here). Once an
    // array holds more than 8 steps it grows by 1/8 of its committed size.
    size_t chunk_bytes = 0;
    // Sparse contexts of at least this many tokens use the multi-block selection (8 launches per step), shorter ones the
    // original single-block kernel (5 launches). Same result. 0 = default = 1: always multi-block, which is the faster
    // one at every length on the RTX 5070 Ti (the selection alone: 4 launches of 6 us at any length, against 28 us at
    // 2,049 candidates and 700 us at 262,144 for the single block). A huge value forces the single-block kernel (kept
    // for cross-checks).
    int big_select_from = 0;
};

// qn_w, qn_b [dim]     : indexer.q_input_norm (only uploaded here; the engine applies it with layernorm())
// kn_w, kn_b [idx_dim] : indexer.k_norm, applied by attn_step to the indexer key projection
// max_ctx              : cache capacity in tokens. VRAM per core with the default options: max_ctx * (2*hd + idx_dim)
//                        * 4 bytes; with AttOpts::grow only what the context needs, rounded up to chunks
//                        (+ scratch shared by all cores of the same shape: NC_MAX_B * max_ctx * 4 bytes of scores).
AttCore* attn_create(const AttDims&, const std::vector<f32>& qn_w, const std::vector<f32>& qn_b,
                     const std::vector<f32>& kn_w, const std::vector<f32>& kn_b, int max_ctx, const AttOpts& opts = {});

// DESIGN.md signature: attn_create(const ModelConfig&, qn_w, qn_b, kn_w, kn_b, max_ctx [, opts])
template <class Cfg>
    requires requires(const Cfg& c) { c.dim; c.att_heads; c.att_head_dim; c.idx_heads; c.idx_dim; c.idx_topk; c.idx_eps; }
inline AttCore* attn_create(const Cfg& c, const std::vector<f32>& qn_w, const std::vector<f32>& qn_b,
                            const std::vector<f32>& kn_w, const std::vector<f32>& kn_b, int max_ctx, const AttOpts& opts = {}) {
    return attn_create(AttDims{c.dim, c.att_heads, c.att_head_dim, c.idx_heads, c.idx_dim, c.idx_topk, c.idx_eps},
                       qn_w, qn_b, kn_w, kn_b, max_ctx, opts);
}

// ---- progressive reservation (cores created with AttOpts::grow) ------------------------------------------------------
// Process-wide allocation hook. Before a growth step that does not fit in the free VRAM (gpu::vram_free() <
// bytes_needed, where bytes_needed = the step + the headroom below), `hook(bytes_needed, user)` is called: it should
// free at least that much device memory (e.g. evict routed experts) and return true = "retry", or return false. It is
// called again as long as the step still does not fit and it keeps returning true (at most 64 times). If there is no hook, if
// the hook returns false, or after 64 fruitless calls, the step is still made when 128 MB stay free (one warning), else the
// module die()s with the sizes involved; attn_try_reserve() reports that instead.
// The hook runs inside attn_create / attn_step / attn_reserve, before the step queues any kernel; it may sync.
void attn_set_alloc_hook(bool (*hook)(size_t bytes_needed, void* user), void* user);
void attn_set_alloc_headroom(size_t bytes);                   // VRAM that must stay free after a growth step (default 0)
void attn_reserve(AttCore*, int tokens);                      // commit memory for `tokens` rows now (e.g. before a long prompt)
bool attn_try_reserve(AttCore*, int tokens, std::string* err);   // the same; false = no VRAM for it (what was committed stays), *err says why
void attn_trim(AttCore*, int tokens);                         // gives back the chunks behind row `tokens` (>= attn_len(); syncs when there are any)
bool   attn_progressive(const AttCore*);                      // caches really grow on demand (grow requested and VMM available)
size_t attn_bytes_per_token(const AttCore*);                  // cache bytes per token of this core (all arrays)
size_t attn_bytes_committed(const AttCore*);                  // device memory currently backing the caches of this core
int    attn_capacity(const AttCore*);                         // rows that fit in the committed memory (<= max_ctx)
const AttOpts& attn_opts(const AttCore*);

// True LayerNorm, row by row: y[b][i] = (x[b][i] - mean_b) / sqrt(var_b + eps) * w[i] + b[i], biased variance.
// x == y (in place) is allowed. One launch, any B >= 1, any n >= 1.
void layernorm_load();                  // compiles and loads its kernel now (any thread, gpu::use_context)
void layernorm(dptr x, dptr w, dptr b, dptr y, int B, int n, f32 eps);
dptr attn_qn_w(AttCore*);  dptr attn_qn_b(AttCore*);                      // device copies of the indexer query norm

// qkv[B][heads*hd + 2*hd] : q (head-major) | k | v          ikw[B][idx_dim + idx_heads] : indexer key proj | head weights
// iq[B][idx_heads*idx_dim] : indexer queries (head-major); may be 0 while every context of the call is <= idx_topk
// o[B][heads*hd]           : attention output, head-major (the input of wo). Must not alias the inputs.
// Appends the B rows at positions pos0..pos0+B-1 (K, V and the k_norm'ed indexer key), then row i attends causally over
// its context of L = pos0 + i + 1 rows: all of them if L <= idx_topk, else the idx_topk rows with the highest indexer
// score sum_g ikw[idx_dim+g]/sqrt(idx_dim*idx_heads) * relu(iq_g . IK_j)  (spec 04). 1 <= B <= NC_MAX_B.
// Row i of a batch has the bits of the one-row step at its position: the context is split as for that row's own length.
void attn_step(AttCore*, dptr qkv, dptr ikw, dptr iq, dptr o, int B, int pos0);
// Only the first half of attn_step: appends M >= 1 rows (any number) at pos0, nothing is attended. q in qkv is not read.
void attn_append_rows(AttCore*, dptr qkv, dptr ikw, int M, int pos0);
// Empty caches. With AttOpts::grow: releases every chunk but the first of each array (this waits for the queued
// kernels, i.e. it syncs, when there is something to release).
void attn_reset(AttCore*);
int  attn_len(AttCore*);                                      // rows currently cached
void attn_truncate(AttCore*, int len);                        // drop rows >= len (rollback); len <= attn_len(). Keeps the memory.
void attn_destroy(AttCore*);

const AttDims& attn_dims(const AttCore*);
int  attn_max_ctx(const AttCore*);
// fp32 caches (0 for a core with FP8 caches). With AttOpts::grow only the first attn_capacity() rows are mapped.
dptr attn_K(AttCore*);                                        // K[max_ctx][hd]
dptr attn_V(AttCore*);                                        // V[max_ctx][hd]
dptr attn_IK(AttCore*);                                       // IK[max_ctx][idx_dim]
// FP8 caches (0 for a core with fp32 caches), bytes. With hd4 = head_dim rounded up to 4, ng = ceil(head_dim / 128),
// id4 = idx_dim rounded up to 4:
//   KV row (attn_kv8_stride() bytes) = K codes [hd4] | V codes [hd4] | K scale bytes [ng] | V scale bytes [ng] | pad
//   IK row (attn_ik8_stride() bytes) = codes [id4] | scale byte | 3 pad bytes
// code = E4M3 byte; scale byte b = biased exponent of the scale: value = E4M3(code) * 2^(b - 127), and 0 for b = 0.
dptr attn_KV8(AttCore*);
dptr attn_IK8(AttCore*);
int  attn_kv8_stride(const AttCore*);
int  attn_ik8_stride(const AttCore*);
// Test seam: replaces gpu::vram_free() in the "does the growth step fit" test (0 = the real one).
void attn_dbg_set_mem_free(size_t (*fn)(void* user), void* user);
// Test seam: declares the first `len` rows as cached WITHOUT writing them (their content is whatever the cache memory
// holds, e.g. rows uploaded through attn_K / attn_KV8 ...); commits the memory they need. 0 <= len <= max_ctx.
void attn_dbg_set_len(AttCore*, int len);
// ---- export / import of the caches (session save / restore, src/model/session) -------------------------------------
// The cache state of a core is its attn_len() and, per cache array, the first attn_len() rows (nothing else persists
// between steps: the scratch is rewritten by every step). The arrays of a core, in this fixed order:
//   fp32 caches: 0 = K [hd floats], 1 = V [hd floats], 2 = indexer keys [idx_dim floats]           (3 arrays)
//   FP8 caches : 0 = KV rows [attn_kv8_stride bytes], 1 = IK rows [attn_ik8_stride bytes]          (2 arrays)
// Rows are stored contiguously (row r of array x at byte r * stride[x]), so a range of rows is one memcpy.
struct AttCacheLayout {
    bool fp8 = false;                  // AttOpts::fp8 of the core
    int n_arrays = 0;                  // 3 (fp32) or 2 (FP8)
    size_t stride[3] = {0, 0, 0};      // bytes per row of each array (0 beyond n_arrays)
    size_t bytes_per_token = 0;        // sum of the strides (= attn_bytes_per_token)
};
AttCacheLayout attn_cache_layout(const AttCore*);
// Copies rows [row0, row0 + n) of every array to host memory: dst[x] receives n * stride[x] bytes (raw cache bytes,
// FP8 pad bytes included). 0 <= row0, row0 + n <= attn_len(). Synchronous like gpu::download: it waits for the kernels
// queued on the calling thread's CURRENT stream only (cuda.h); if another stream may still be writing the caches, call
// gpu::sync() first (session_save does). n == 0: no-op. A range may span any number of chunks of a progressive cache.
void attn_export(AttCore*, int row0, int n, void* const* dst);
// The inverse: writes rows [row0, row0 + n) of every array from host memory (src[x]: n * stride[x] bytes) and sets
// attn_len() = row0 + n; rows >= row0 that were cached are dropped first, as with attn_step (row0 <= attn_len(), no
// gap). Commits memory first with AttOpts::grow (may call the allocation hook, may die like attn_reserve). row0 + n <=
// max_ctx. Synchronous upload, ordered with the kernels queued on the calling thread's current stream (as gpu::upload;
// work on other streams that still reads the caches must be over: gpu::sync()). With the layout of the exporting core
// (same fp8 mode and strides) the round trip is exact byte for byte; the caller checks the layout (attn_cache_layout).
void attn_import(AttCore*, int row0, int n, const void* const* src);

// Scratch of the last attn_step that took the sparse path (shared by all cores of the same shape, overwritten by the
// next such step of any of them): scores[NC_MAX_B][max_ctx] (row i valid for j < pos0+i+1 when that is > idx_topk)
// and the selected rows sel[NC_MAX_B][idx_topk] (int32, ascending; min(L, idx_topk) entries valid per row).
dptr attn_dbg_scores(AttCore*);
dptr attn_dbg_sel(AttCore*);

// ---- access for the batched (prefill) path, src/gpu/attnb (additive; nothing above depends on it) -------------------
// attnb compiles this module's kernel source with the core's own defines (plus its kernels appended), so that the
// append / quantisation code, the selection kernels and the arithmetic of the attention blocks are the same code.
std::string attn_kernel_source();                              // COMMON + ATT source of this module
std::vector<std::string> attn_kernel_defines(const AttCore*);  // the -D list the core's module was compiled with
// geometry of attn_part for this core: JMAX, NBLKMAX, and the NBLK_TARGET constant of attn_step's J rule
void attn_part_geometry(const AttCore*, int* jmax, int* nblkmax, int* nblk_target);
dptr attn_kn_w(AttCore*);  dptr attn_kn_b(AttCore*);           // device copies of the indexer k_norm
// The raw cache arrays as attn_step passes them to its kernels: K, V, IK (fp32 caches) or KV8, KV8, IK8 (FP8 caches).
void attn_cache_ptrs(AttCore*, dptr* K, dptr* V, dptr* IK);
// ---- one cache memory lent to several cores (the ingestion pass of a very long prompt: Engine::ingest "parked caches")
// Device memory that attn_reserve(a, tokens) would still commit now, growth steps included (0: nothing to do).
size_t attn_reserve_bytes(const AttCore* a, int tokens);
// Progressive cores: gives back all the memory of the caches; attn_len() is kept, so the caller must hold a copy of the
// rows (attn_export or its own copies) and write them back before the core is used on its own memory again. Syncs.
void attn_release_memory(AttCore* a);
// a uses the cache memory of w (same shape and cache mode; w may be a itself) until attn_lend(a, nullptr). While it is
// lent, only attn_cache_ptrs, attn_array_ptr, attn_begin_append, attn_len and the options / dims accessors may be used on
// a; the rows must fit attn_capacity(w) (nothing grows). The caller copies the rows in and out.
void attn_lend(AttCore* a, const AttCore* w);
dptr attn_array_ptr(const AttCore* a, int x);         // device address of cache array x (AttCacheLayout order), lent or own
// Validates an append of n rows at pos0 exactly as attn_step does (pos0 <= attn_len(), pos0 + n <= max_ctx; rows >=
// pos0 dropped first), commits the memory the rows need (AttOpts::grow; may call the allocation hook, may die), and
// sets attn_len() = pos0 + n. The caller then queues the kernels that write the rows. n >= 1.
void attn_begin_append(AttCore*, int pos0, int n);

} // namespace nc::gpu
