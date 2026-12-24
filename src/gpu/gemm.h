// gemm.h — dense BATCHED kernels of the layer-major ingestion ("prefill") engine: compute-bound matrix products on
// the dense weights as uploaded by linear.h (FP8 block-scaled, BF16, packed-12 BF16, or fp32 decoded once), the FFN,
// and the element-wise passes over M tokens at once (streams init, residual write/read, RMSNorm, add, row gather /
// scatter for token subsets).
//
// Everything only QUEUES kernels on the calling thread's current stream (no gpu::sync() in any hot path; the only
// synchronisation is a one-time 4-byte download the first time a given packed-12 matrix is used, see below).
// Kernels are compiled lazily by NVRTC and cached. Not thread-safe (like everything in nc::gpu).
//
// ===================================================================================================================
// NUMERICS of the GEMM (all formats, all launch geometries):
//     Y[m][r] = fma chain over c = 0, 1, ..., cols-1 of W_eff[r][c] * X[m][c], starting from +0.0f, fp32 fmaf
// i.e. ONE sequential fp32 accumulator per output, columns in increasing order, W_eff the exact fp32 weight:
//     BF16  : the bf16 bits << 16
//     FP8   : (e4m3(code) * 2^((s>>1)-63)) * 2^((s-(s>>1))-64)   (s = E8M0 byte; exact for every code and every s in
//             0..255 whenever |W_eff| < 2^128; a weight beyond that, only possible with s >= 240, becomes +-inf)
//     F32   : the stored value
//     P12   : the BF16 value for regular weights; exception weights (delta 15) enter the chain as +0.0f and are added
//             AFTER the chain, in increasing column order (fmaf), exactly like the packed mat-vec of linear.cpp.
// then (GEMM_ACCUM) v = v + Y_old, then (GEMM_ACT) v = act(v) computed exactly as linear.cpp's fused activation
// (c = clamp * tanhf(v / clamp); v = v > 0 ? c * c : 0). The result of an output therefore does NOT depend on M,
// on the row's position in the batch, on the tile configuration or on BK: the token-by-token engine (gpu::mv, 4 FMA
// chains + warp trees) and this GEMM agree up to fp32 summation order only, and a scalar host loop with std::fma
// reproduces the GEMM bit for bit (tests/t_gemm does exactly that).
//
// Design: SIMT fp32 (tensor cores would change the numerics), block tile BM x BN in {128,64} x {128,64}, 8 x 8
// outputs per thread as four 4 x 4 quadrants, BK = 16 columns per k-tile (8 selectable), double-buffered shared
// memory filled through registers (global loads of tile k+1 in flight while tile k is computed), the weights DECODED
// ON THE FLY while they are stored into shared memory, grouped block order (8 M-tiles per group) so that each W tile
// is reused from L2. The tile configuration is chosen per launch by a timing model (gemm.cpp) fed with the occupancy
// reported by the driver. Every product is split over M into launches of at most gemm_tune.max_launch_flop flops
// (kernel-duration rule: the GPU also drives the display), so M may be as large as the caller's buffers allow.
//
// MEASURED (t_gemm --bench, RTX 5070 Ti, 18 Dec 2026, flops = 2 * M * rows * cols, median of 5 synchronised calls):
//   big shapes (18432x3072, 12288x3072, 3072x12288, 4608x3072, 3072x4096, 3072x1536, 3072x768), M = 2048..4096:
//   26-30 TFLOP/s (128x64 tiles, 3 blocks per SM), FP8 and BF16 alike; M = 512: 24-29 TFLOP/s.
//   small-row shapes are latency-bound (one sequential chain of `cols` FMAs per output): 96x3072 1.9 / 7.5 / 11.8
//   TFLOP/s and 132x3072 2.6 / 10 / 12.8 at M = 512 / 2048 / 4096 (0.16-0.26 ms per call).
//   Whole layer-major pass, the 248 dense matrices of the 40 blocks (6.77 GFLOP per token): 24.4 / 28.5 / 27.7
//   TFLOP/s effective = 278 / 238 / 245 us per token at micro-batch M = 512 / 2048 / 4096 (3600 / 4200 / 4100
//   tokens/s for the dense products alone).
//   Decode-once (mat_decode_f32 + gemm_f32) is NOT faster than decoding on the fly for FP8 / plain BF16 (-6 % .. +3 %,
//   within noise) and costs 4 bytes per weight of VRAM: call gemm() on those matrices directly.
//
// INDEPENDENT RE-RUN (t_gemm section [6] holds its tests: independent decode + chain on row-range Mats with poison neighbours, guards, geometry independence,
// M = 65536, operands against unmapped memory):
//   * the figures above are reproduced within 2 %: whole pass 24.3 / 28.0 / 27.1 TFLOP/s effective (278 / 242 / 250
//     us per token) by GPU events, and 23.5 / 26.9 / 26.8 TFLOP/s (288 / 252 / 252 us per token) with the HOST clock
//     around products queued back to back with one sync (the way an engine runs them).
//   * PACKED-12 matrices (what linear's mat_upload returns for BF16 matrices of >= 2^20 weights when NC_PACK12 is on)
//     had not been measured: decoded on the fly they run 15-20 % SLOWER than plain BF16 (18432x3072: 24.1 / 24.0 /
//     23.4 TFLOP/s at M = 512 / 2048 / 4096 against 28.8 / 29.5 / 28.2; 3072x1536: 21.2 / 24.5 / 24.5; 1280x3072:
//     12.2 / 22.8 / 20.1; 3072x768: 20.3 / 23.7 / 24.1), i.e. the whole pass 310 / 273 / 281 us per token (21.8 / 24.8
//     / 24.1 TFLOP/s effective). For a packed-12 matrix decode-once DOES pay: mat_decode_f32 (0.45 ms for 18432x3072,
//     once per block and pass) + gemm_f32 runs at the plain rate (26.4-27.6 TFLOP/s) and gives the bits of the plain
//     BF16 product. An ingestion engine running with NC_PACK12 should decode each packed matrix once per block into a
//     transient fp32 buffer (226 MB for the largest), or upload plain BF16 for its pass.
//   * the automatic configuration loses up to 15 % to the best of the sweep on a few mid-size shapes at M = 512
//     (4096x3072: 20.6 against 23.7 TFLOP/s) and 13 % on 512x3072 at M = 4096; 0-4 % elsewhere; whole pass 2.4 % /
//     0.4 % / 1.2 % at M = 512 / 2048 / 4096. Prefer micro-batches of 2048 rows or more.
//   * element-wise kernels, one launch each, M = 32768, H = 3072 (every row checked): residual write + 2 reads
//     4.8 ms, rmsnorm 1.2 ms, axpy 2.1 ms, streams_init 2.7 ms; M = 65536 is twice that (one thread block per row).
//   * against the token-by-token kernels the difference is fp32 summation order only: measured |gemm - mv| <= 7.4e-7 *
//     sum|w x| on the tested shapes and 1.3e-6 * sum|w h| through the 12288-wide FFN (one sequential chain here, 4
//     chains + shuffle trees there). Which of the two is closer to the exact sum was not measured; the GEMM itself
//     stays within 0.15 of the standard recursive-summation bound cols * 2^-24 * sum|w x| (fuzz test, cols <= 320).
//   * NOT verified: the real checkpoint's matrices (random and synthetic matrices only); buffers beyond 4 GB (byte
//     offsets are 64-bit by inspection, the largest tested buffer is 1.2 GB); the out-of-bounds test saw no fault,
//     but a deliberate fault was not provoked to prove that the unmapped guard traps (machine safety).
// ===================================================================================================================
#pragma once
#include "linear.h"

namespace nc::gpu {

// ===================================================================================================================
// ACCUMULATION ORDER (flag GEMM_MV). Without the flag ("seq", the default of this module) the numerics are those above: one fma chain per output. With GEMM_MV every output is computed with
// the SAME fp32 operations in the SAME order as gpu::mv / gpu::ffn of linear.cpp on the same matrix, i.e. BIT-IDENTICAL
// to the token engine's mat-vec:
//   for each 32-column block j:   p_q = fma chain over the columns c = 32j + q, 32j + q + 4, ..., 32j + q + 28 (q = 0..3)
//       starting from +0 (weights UNSCALED for FP8: the e4m3 value; packed-12 exceptions as +0)
//       v_j = (p_0 + p_1) + (p_2 + p_3)          FP8: v_j = (v_j * 2^((s>>1)-63)) * 2^((s-(s>>1))-64)
//   blocks are grouped by 32 ("warps" of the mat-vec): w_g = xor-butterfly tree of v_{32g} .. v_{32g+31} as lane 0 of
//       __shfl_xor 16, 8, 4, 2, 1 computes it (absent blocks past the row end count as +0)
//   t = ((+0 + w_0) + w_1) + ... over the groups of one column SEGMENT; packed-12: exceptions fma'd onto t in increasing
//       column order (first segment only); later segments: t_s + y (gpu::mv's accum)
//   then GEMM_ACCUM (t + Y_old) and GEMM_ACT (linear's fused activation).
// The column segmentation is gpu::mv's: rows wider than the compiled mat-vec kernel's launchable block are split; it
// depends on the kernel linear.cpp would use at batch gemm_tune.mv_batch (default 1 = the engine's Engine::step) and is
// queried from linear (mv_info / mv_info_p12). It is ONE segment for every Nano shape. GEMM_ACCUM together with a
// multi-segment row dies (unused combination). Weight formats: FP8, BF16, packed-12 (whole matrices and, through
// gemm_range, row ranges) and decoded fp32 (gemm_f32: the order of the plain BF16 mat-vec). Results do not depend on
// M, on the tile configuration or on row ranges.
// The mat-vec order of a BF16 matrix depends on its STORAGE: packed-12 adds the exception weights after
// the chains, plain BF16 keeps them inside. GEMM_MV reproduces the mat-vec of the Mat it is given, so a caller that wants
// the bits of an engine running with packing (the default of `nc run` / `nc bench`) must upload with linear_set_pack12
// (pf_prefill --pack12 on --pack12-head on); measured on the real model: the mv pass's state hash differs between
// --pack12 on and off (the seq pass's does not), and each equals the per-token path on the same matrices.
// VERIFIED (t_gemm [7], --mv-real): host emulation == gpu::mv == GEMM_MV bit for bit on random / edge matrices of all
// formats, every tile configuration, B = 1..4 incl. 3- and 4-segment rows, and on every dense matrix kind of the real
// checkpoint (blocks 0, 3, 4 and the head; plain and packed-12 with the real exceptions).
// MEASURED (t_gemm --bench-mv, 19 Dec): 12-16 TFLOP/s (the seq kernel: 24-30) on the big shapes; FASTER on the 96- and
// 132-row shapes at M = 512..2048 (4.3 / 5.9 against 1.9 / 2.6 TFLOP/s); whole pass 437-450 against 237 us/token of
// dense products (x 1.84-1.9). Pass wall time (pf_prefill --gemm-order mv): +4.7 % at 4K (read-bound), +29.9 % at 16K,
// +32.0 % at 64K. Hence NOT the default.
// ===================================================================================================================

// ------------------------------------------------------------------------------------------------ GEMM
enum : unsigned { GEMM_ACCUM = 1u, GEMM_ACT = 2u, GEMM_MV = 4u,
                  GEMM_SAME_X = 8u,     // GEMM_MV hint: X holds what it held at the previous product (gemm_mv_scratch)
                  GEMM_TINY = 16u };    // GEMM_MV hint: X may hold values so small that a FP8 weight multiplied by its scale would
                                        // round them (the second matrix of an FFN); same bits with and without (gemm_mv_weights)

// Y[m][r] = sum_c W[r][c] X[m][c]          X: [M][W.cols] fp32, Y: [M][W.rows] fp32, 1 <= M
void gemm(const Mat& W, dptr X, dptr Y, int M);
// General form: rows of X are ldx floats apart (ldx >= W.cols), rows of Y ldy floats apart (ldy >= W.rows).
// flags: GEMM_ACCUM -> Y = Y_old + X W^T ; GEMM_ACT -> Y = act(...) (clamp > 0 required).
// Requirements (die()): X 16-byte aligned and ldx % 4 == 0; Y 4-byte aligned; M >= 1; W a valid Mat (cols % 32 == 0);
// the byte range of Y must overlap neither X nor the weights. A packed-12 Mat must be a whole matrix (row-prefix
// views die); FP8 / plain BF16 Mats may be any row range of a larger matrix (w and s advanced by whole rows).
void gemm_ex(const Mat& W, dptr X, int ldx, dptr Y, int ldy, int M, unsigned flags = 0, f32 clamp = 0.0f);
// Rows [r0, r0 + nr) of W (Y receives nr columns), any format INCLUDING packed-12 (whole packed matrix given; its
// exception table is indexed from r0). Same numerics as gemm_ex on the corresponding row view.
void gemm_range(const Mat& W, int r0, int nr, dptr X, int ldx, dptr Y, int ldy, int M, unsigned flags = 0, f32 clamp = 0.0f);

// y = W2 act(W1 x) for M rows: tmp [M][W1.rows] receives act(W1 x) (as linear's ffn), Y [M][W2.rows].
// Two launches. tmp must not overlap X or Y. order: 0 or GEMM_MV (accumulation order of both products).
void ffn_batch(const Mat& W1, const Mat& W2, dptr X, dptr tmp, dptr Y, int M, f32 clamp, unsigned order = 0);

// ---- "decode once": W_eff expanded to a transient fp32 matrix [rows][cols] (4 bytes per weight).
// The GEMM on the decoded matrix gives results BIT-IDENTICAL to gemm() on the original (FP8 / BF16) matrix; for a
// packed-12 matrix the exceptions are then part of the chain (ordinary column order) instead of being added last.
struct MatF32 { int rows = 0, cols = 0; dptr w = 0; };   // row-major fp32, w 16-byte aligned, cols % 32 == 0
size_t mat_f32_bytes(const Mat& W);                      // rows * cols * 4
MatF32 mat_decode_f32(const Mat& W, dptr dst);           // queues the decode into dst (mat_f32_bytes(W) bytes)
void gemm_f32(const MatF32& W, dptr X, int ldx, dptr Y, int ldy, int M, unsigned flags = 0, f32 clamp = 0.0f);

// ---- geometry control (tests / benchmarks). config: 0 = 128x128 (256 threads), 1 = 128x64 (128 threads),
// 2 = 64x128 (128 threads), 3 = 64x64 (64 threads) as BM x BN; -1 = automatic. bk: 8 or 16, 0 = automatic.
// max_launch_flop: every product is split over M into launches of at most this many flops (2*rows*cols per row of X,
// rounded up to a multiple of 128 rows, at least 128 rows). Default 2.5e11 flops = ~12 ms at the measured rate of the
// big shapes, well under the ~200 ms per-launch rule (the display shares this GPU) even for a shape running 10x
// slower; an ingestion engine may therefore pass M = 65536 (or more) in one call. The split never changes a result.
// min_blocks: minimum resident blocks per SM asked of the compiler (register cap), -1 = built-in per config, 0 = none.
// GEMM_MV only: mv_config = tile configuration of the mat-vec-order kernel (0 = 64x64, 1 = 64x32, 2 = 32x64,
// 3 = 128x32, 4 = 32x128 as BM x BN, 4 x 4 outputs per thread; -1 = automatic); mv_batch = the gpu::mv batch B whose
// column segmentation is reproduced (1..4; the engine runs B = 1).
struct GemmTune { int config = -1; int bk = 0; int group_m = 8; double max_launch_flop = 2.5e11; int min_blocks = -1; int mv_config = -1; int mv_batch = 1; };
extern GemmTune gemm_tune;
// GEMM_MV: 32-column blocks per column segment of gpu::mv on this matrix (cols / 32 when the row is one segment), with
// or without the fused activation, at batch gemm_tune.mv_batch. Compiles linear's kernel if needed.
int gemm_mv_segment(const Mat& W, bool act);

// GEMM_MV, wide form: 1.1 to 1.4 times faster, same bits. It reads X through a rearranged copy, for which the caller lends
// `bytes` of device memory (rows x cols rounded up to 1024 x 4 bytes at a time; less memory = more launches; 0, 0 = take it
// back, the plain kernel then runs). The memory must stay valid until the products queued with it have run. Used for
// matrices of 256 rows or more whose width is a multiple of 256; the others keep the plain kernel.
void gemm_mv_scratch(dptr p, size_t bytes);
// GEMM_MV, wide form with the weights decoded once: 1.2 to 1.5 times faster than the wide form alone, same bits. The caller
// lends memory (256-byte aligned) for the decoded weights of the matrices it uses again and again, gemm_mv_weights_bytes(W)
// each (2 bytes per weight); a matrix is decoded at its first product and kept until the memory is full (then all of
// them are dropped) or gemm_mv_forget() is called: call it when another matrix takes the address of a matrix used before.
// A matrix that does not fit takes the wide form above. 0, 0 = take the memory back.
// The decoded FP8 weights carry their scale, which very small or very large inputs do not allow: the product is then done
// again by the wide form above. With GEMM_TINY the scales are kept apart (1/16 more memory) and no input needs that.
void gemm_mv_weights(dptr p, size_t bytes);
size_t gemm_mv_weights_bytes(const Mat& W, bool tiny = false);      // 0 = this matrix does not use the wide form; tiny: with GEMM_TINY
void gemm_mv_forget();
void gemm_mv_forget_at(dptr w);                  // the matrices whose weights start at w only
// A FP8 matrix of which only some rows at a time are in memory by rows (an FFN stored by columns), decoded as a whole into the
// memory of gemm_mv_weights: gemm_mv_parts takes the room (None: there is none, multiply the parts one by one; Ready: it is
// decoded already), gemm_mv_part queues the decoding of the rows from r0 (a multiple of 128) on, which may be overwritten
// behind it, and once all of them are, gemm_mv_parts_run gives the bits of GEMM_MV on the whole matrix. key = an address that
// stands for the matrix.
enum class MvParts { None, Empty, Ready };
MvParts gemm_mv_parts(dptr key, int rows, int cols);
void gemm_mv_part(dptr key, int rows, int cols, const Mat& part, int r0);
void gemm_mv_parts_run(dptr key, int rows, int cols, dptr X, int ldx, dptr Y, int ldy, int M);
// Compiles and loads the kernels that GEMM_MV products of W[r0, r0 + nr) use (wide: with gemm_mv_scratch; decoded: with
// gemm_mv_weights too; tiny: with GEMM_TINY), and batch_load those of the element-wise functions below for rows of H and L values. Products of
// other threads may be running. gemm_mv_form() looks W up in the table of the packed matrices and
// checks it as the first product would: on the engine's thread.
struct MvForm { int kind, cols; };
MvForm gemm_mv_form(const Mat& W);
void gemm_mv_load(MvForm W, int nr, bool decoded, bool tiny = false);
void batch_load(int H, int L);
long long gemm_launch_count();   // GEMM kernel launches queued so far by this module (tests)
struct GemmPlan { int config, bk, bm, bn, threads, blocks, occupancy /*blocks per SM*/, regs; };
GemmPlan gemm_plan(MatKind kind, bool f32_weights, int rows, int cols, int M);   // what gemm would launch
GemmPlan gemm_plan(const Mat& W, int M);   // the same for an uploaded matrix (also packed-12), for ONE launch of M rows
GemmPlan gemm_plan_mv(const Mat& W, int M); // GEMM_MV: the mat-vec-order kernel's configuration (bk = 32), ONE M chunk

// ------------------------------------------------------------------------------------------------ element-wise, M tokens
// All of them run the SAME per-row code as their small-batch counterparts in linear.cpp (same kernel source, same
// thread-block size rule, linear_tune.resid_threads honoured), so row t of a batch call is BIT-IDENTICAL to the
// small-batch call on that row alone. M may be anything >= 1 (no NC_MAX_B limit). Aliasing rules as in linear.h.
void streams_init_batch(dptr S, dptr e, int M, int H);                     // S[t][s][c] = e[t][c], s = 0..2
// one pass over S[M][3][H]: optional write S = rho*S + w*(u [+ u2]), then n_reads (0..2) RMSNorm reads (linear.h)
void residual_batch(dptr S, int M, int H, dptr u, dptr u2, const f32* w, const f32* rho, const Read* reads, int n_reads, f32 eps);
void rmsnorm_batch(dptr x, dptr gain, dptr y, int M, int n, f32 eps);      // y[t] = x[t] / sqrt(mean(x[t]^2) + eps) * gain
void axpy_batch(dptr a, dptr b, dptr y, size_t n);                         // y[i] = a[i] + b[i] (y may equal a or b)

// ---- token subsets. idx: DEVICE array of k int32 row indices (uploaded by the caller), each in [0, rows of the big
// buffer); not checked on the device.
//   gather_rows : dst[i][c] = src[idx[i]][c]                                  i < k, c < n
//   scatter_rows: dst[idx[i]][c] = wv * src[i][c]           (accumulate == false)
//                 dst[idx[i]][c] = fmaf(wv, src[i][c], dst[idx[i]][c])  (accumulate == true)
//                 with wv = wts ? wts[i] : 1.0f (wts: device array of k floats or 0). The indices of ONE scatter call
//                 must be distinct (one call per expert token list: deterministic; calls run in queue order).
// ld_*: row strides in floats (>= n). src and dst must not overlap.
void gather_rows(dptr src, int ld_src, dptr idx, int k, dptr dst, int ld_dst, int n);
void scatter_rows(dptr src, int ld_src, dptr idx, dptr wts, int k, dptr dst, int ld_dst, int n, bool accumulate);

} // namespace nc::gpu
