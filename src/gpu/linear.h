// linear.h — dense GPU kernels of the engine (DESIGN.md §5.2): mat-vec on FP8 block-scaled and BF16 weights,
// the clamped-ReLU^2 FFN, the wide-residual write/read pass, RMSNorm and two small element-wise helpers.
//
// Everything here only QUEUES kernels on the default stream (no gpu::sync(), no download): results exist after the
// caller's next synchronisation point. Kernels are compiled lazily by NVRTC on first use and cached
// (mv: per kind x B x load-unroll x fused-activation; residual: per write/read arity x channels-per-thread).
//
// Deviations from / additions to DESIGN.md §5.2 (semantics of the listed functions are unchanged):
//   * HostMat / MatKind come from src/load/dense.h when that file exists; otherwise (or when NC_LINEAR_OWN_HOSTMAT is
//     defined) an identical minimal declaration is provided here (NC_LINEAR_HOSTMAT_FALLBACK is then defined).
//   * ffn(): `tmp` receives act(W1 x), not W1 x — the activation is fused into the output stage of the first mat-vec
//     (2 launches instead of 3).
//   * extras: mv_geom / mv_g / mv_info (launch geometry, for tests and tuning), Read::gain == 0 and rmsnorm gain == 0
//     mean "no gain", linear_tune (benchmark knob).
//   * linear.cpp reads three attributes straight from nvcuda.dll (cuFuncGetAttribute, cuDeviceGetAttribute) because
//     cuda.h has no accessor: the launchable block size and register count of a compiled kernel, the SM count.
// Not thread-safe: call from the thread that owns the CUDA context (as everything in nc::gpu).
//
// Requirements checked with die():  cols % 32 == 0, cols <= 32768, 1 <= B <= 4, x 16-byte aligned for mv/ffn
// (any gpu::alloc pointer, or one offset by a multiple of 4 floats), residual/rmsnorm width <= 65536.
// mv is ONE launch whenever cols/32 threads of the compiled kernel fit in a thread block (the driver reports the
// limit; every Nano and tiny shape does); wider rows are split in column segments, one queued launch per segment.
// Aliasing (checked with die(), byte ranges): mv/ffn outputs must not overlap their inputs; residual outputs must not
// overlap S, u, u2, a gain vector or each other, and u/u2 must not overlap S; streams_init: e must not overlap S;
// act is in place; rmsnorm and axpy2 may run exactly in place (y == x, y == a or y == b) but not partially overlapped.
// act and ffn require clamp > 0.
#pragma once
#include "cuda.h"

#if !defined(NC_LINEAR_OWN_HOSTMAT) && __has_include("../load/dense.h")
#include "../load/dense.h"
#else
#define NC_LINEAR_HOSTMAT_FALLBACK 1
namespace nc {
enum class MatKind { BF16, FP8 };
struct HostMat { MatKind kind; int rows, cols; std::vector<u8> w;   // BF16: rows*cols*2 bytes LE ; FP8: rows*cols E4M3 bytes
                 std::vector<u8> s; };                               // FP8 only: rows*(cols/32) E8M0 bytes
}
#endif

namespace nc::gpu {

// Device matrix, row-major, the host bytes unchanged:
//   FP8 : w = rows*cols E4M3 bytes, s = rows*(cols/32) E8M0 bytes; W[r][c] = e4m3(w[r*cols+c]) * 2^(s[r*(cols/32)+c/32]-127)
//   BF16: w = rows*cols little-endian u16 (the upper half of the fp32 bit pattern), s = 0
// w must be 16-byte aligned. mat_upload puts w and s in ONE allocation (s = w + padded weight bytes).
struct Mat { MatKind kind; int rows, cols; dptr w, s; };
Mat  mat_upload(const HostMat&);          // validates sizes and (FP8) the absence of the NaN codes 0x7F / 0xFF
void mat_release(Mat&);                   // only for a Mat returned by mat_upload

// y[b][r] = sum_c W[r][c] x[b][c]        x: [B][cols] fp32, y: [B][rows] fp32, fp32 accumulation
void mv(const Mat& W, dptr x, dptr y, int B);

// in place: v[i] = relu(clamp * tanh(v[i] / clamp))^2  (0 for v <= 0 and for NaN), n = total number of elements
void act(dptr v, int n, f32 clamp);

// y = W2 act(W1 x)      x: [B][W1.cols], tmp: [B][W1.rows] (receives act(W1 x)), y: [B][W2.rows]; W2.cols == W1.rows
// When W2 is column-stored (mat_upload_cols): ONE launch, see "SINGLE-LAUNCH FFN" below; otherwise two launches.
void ffn(const Mat& W1, const Mat& W2, dptr x, dptr tmp, dptr y, int B, f32 clamp);
// The same; with a column-stored W2 and stat_slot in [0, 128) the launch also counts, in that slot, the hidden units
// of BATCH ROW 0 whose column of W2 it read (those that are not +0) and the hidden units of the FFN (ffn_cols_stats;
// at B > 1 the other batch rows are not counted).
void ffn_s(const Mat& W1, const Mat& W2, dptr x, dptr tmp, dptr y, int B, f32 clamp, int stat_slot);

// =====================================================================================================================
// SINGLE-LAUNCH FFN WITH A COLUMN-STORED SECOND MATRIX
//
// mat_upload_cols(h) uploads an FP8 matrix [rows][cols] by COLUMNS: wt[c][r] = E4M3 byte of W[r][c] (Mat::w, rows
// bytes per column) and st[b][r] = E8M0 scale byte of row r, column block b (Mat::s = w + round64(rows*cols)); same
// VRAM as mat_upload. Such a Mat is accepted ONLY as the W2 of ffn() / ffn_s() (every other function, and gemm.cpp,
// dies on it); mat_cols_to_rows() writes the ordinary row-major copy into a caller buffer (e.g. for a GEMM).
//
// ffn() with a column-stored W2 (W1 FP8 row-major, B = 1..4) is ONE kernel launch whose outputs are bit-identical to
// the two-launch ffn() on the row-major W2:
//   * tmp = act(W1 x): the same per-row arithmetic as kernel C with the fused activation (4 fma chains per 32-column
//     block, the block scale as two exact factors, the warp xor-butterfly, warp sums added in order from +0);
//   * y = W2 tmp: for every output row and 32-column block of W2 the same 4 fma chains in increasing column order,
//     except that, for each batch row, a column whose hidden value is +0 is NOT READ; the 32 block values of each
//     group of 1024 columns are combined by lane 0's butterfly tree, the groups in order from +0 (and the column
//     segments of kernel C, if any, in its order).
//   Why skipping is exact: act() returns +0 (never -0, NaN or inf) for every input <= 0 or NaN, and the weights are
//   finite (NaN codes are refused at upload), so a skipped term is fma(w, +0, p) = p + (+-0) = p exactly for every
//   chain value p except p = -0, which it turns into +0 when w >= +0. Skipping therefore changes at most the SIGN OF
//   A ZERO chain, and such a sign never reaches y: the chain is then only (a) an fma addend, fma(w, h, +-0) giving the
//   same value for a nonzero exact product w*h (rounded once, underflow included) and a zero otherwise; (b) a term of
//   the block sum, the butterfly or the group sum, where z + v = v for v != 0 and zero + zero is a zero; (c) multiplied
//   by the positive scale factors (a zero stays a zero). So the two executions differ at most in the sign of zero
//   intermediate values, and every output is formed as +0 + t (kernel C starts its warp sum from +0; so does this
//   kernel, per segment): +0 + (+-0) = +0 and +0 + v = v. A block whose 32 hidden values are all +0 has chains +0 and
//   value +0 * scale = +0, so its scale byte is not read either. NaN / inf inputs x give hidden values +0 or finite
//   (act maps NaN and -inf to +0, +inf to clamp^2), so they need nothing more.
// Scheduling (one launch, no grid barrier): every WARP takes work items in increasing order from a device counter.
// Phase-1 items: 4 rows of W1 (tmp for 4 hidden units), counted per block of 32 hidden units. Phase-2 items: one
// 32-column block of W2 (by default) x 128 output rows: wait for that block's 8 phase-1 items, read the block's 32
// hidden values, skip the +0 ones, write the block value of each row; the last block of a group of 32 (ticket) forms
// the group's butterfly tree, the last group of a row chunk adds the groups in order and writes y. A wait is bounded
// (~70 ms; the launch then completes with wrong values and FfnColsStats::wait_errors counts it): with items taken in
// order, a waiting warp only waits for items already held by running warps, so no wait can be circular.
// Cost: about 5 MB of partials per Nano dense FFN at B = 1 (one float per block and output row; B times that at
// batch B), allocated once by the first call. At B > 1 every batch row skips its own +0 columns (the bytes of the
// other rows are then read again, mostly from L1); measured slower than the two launches (t_ffn1 --bench), so the
// engine (B = 1) is the intended user.
Mat  mat_upload_cols(const HostMat& h);        // FP8 only; rows % 4 == 0; released by mat_release
bool mat_is_cols(const Mat& W);
size_t mat_cols_rows_bytes(const Mat& W, int nr = -1);        // bytes mat_cols_to_rows needs at dst for nr rows (-1: all)
// queues the transposes of rows [r0, r0 + nr) (nr = -1: to the last row); returns the row-major FP8 Mat of those rows
// living at dst (nr x cols, a plain matrix for mv / gemm)
Mat  mat_cols_to_rows(const Mat& W, dptr dst, int r0 = 0, int nr = -1);
struct FfnColsStats {
    u64 launches = 0;                          // FFNs on a column-stored W2 queued (host count)
    u64 split = 0;                             // of them in two launches (LinearTune::ffn_cols)
    u64 wait_errors = 0;                       // waits that hit the bound (must be 0)
    std::vector<u64> slots;                    // [slot][2]: hidden units read (in two launches: those that some row needs), hidden units in total
};
FfnColsStats ffn_cols_stats();                 // downloads (synchronises)
struct FfnColsKernel { int regs, max_threads, rows_per_lane, blocks_per_item, loads; };
FfnColsKernel ffn_cols_kernel(int B, int hidden);   // the kernel ffn() would use at batch B for that hidden width (compiles it)
void ffn_cols_stats_reset();

struct Read { f32 r[3]; dptr gain; dptr out; };   // out[B][H] = RMSNorm(sum_s r[s] S[b][s]) * gain[H]   (gain 0: no gain)
// One launch, one pass over the streams S[B][3][H]:
//   if u != 0:  S[b][s][c] = rho[s]*S[b][s][c] + w[s]*(u[b][c] [+ u2[b][c] if u2 != 0])       (u, u2: [B][H])
//   then for each of the n_reads (0..2) reads, taken from the post-write streams:
//       m[c] = r[0]*S[b][0][c] + r[1]*S[b][1][c] + r[2]*S[b][2][c] ;  out[b][c] = m[c] / sqrt(mean_c(m^2) + eps) * gain[c]
// w and rho are not read when u == 0 and u2 == 0.
void residual(dptr S, int B, int H, dptr u, dptr u2, const f32* w, const f32* rho, const Read* reads, int n_reads, f32 eps);

void streams_init(dptr S, dptr e, int B, int H);              // S[b][s][c] = e[b][c] for the 3 streams
// y[b][c] = x[b][c] / sqrt(mean_c(x[b]^2) + eps) * gain[c]     x, y: [B][n]; gain: [n] or 0
void rmsnorm(dptr x, dptr gain, dptr y, int B, int n, f32 eps);
void axpy2(dptr a, dptr b, dptr y, int n);                    // y[i] = a[i] + b[i]

// ---- explicit launch geometry (tests / tuning). R = rows per thread block, RU = rows whose loads are issued together.
struct MvGeom { int R, RU; };
MvGeom mv_geom(MatKind kind, int rows, int cols, int B);      // what mv() uses (compiles the kernel if needed); dies on an invalid shape or B
void mv_g(const Mat& W, dptr x, dptr y, int B, MvGeom g);
struct MvInfo { int regs, max_threads; };                    // registers per thread of the compiled kernel, launchable block size
MvInfo mv_info(MatKind kind, int B, int RU, bool fused_act);  // compiles the kernel if needed
struct LinearTune {
    int resid_threads = 0;            // threads per residual/rmsnorm block, 0 = automatic
    // ---- packed-12 knobs (see "PACKED 12-BIT BF16" below)
    long long p12_min_weights = -1;   // pack only matrices with rows*cols >= this; -1 = built-in default (kP12MinWeights)
    double p12_max_exc = 1.0 / 64;    // fall back to plain BF16 when more than this fraction of the weights are exceptions
    int p12_fault = 0;                // TEST ONLY: corrupt the packed host buffer before the load-time verification
                                      //   1 sign|mantissa byte, 2 delta nibble, 3 block exponent, 4 exception value,
                                      //   5 exception column, 6 drop an exception, 7 delta 15 on a regular weight
    bool p12_l2pre = false;           // the packed kernel prefetches its block's first weight row into the L2 before it reads x (same values)
    int p12_variant = 0;              // BENCHMARK ONLY, exception handling of packed mat-vecs without fused activation
                                      //   (mv, the second half of ffn): 0 = in-kernel CSR (default),
                                      //   1 = exceptions ignored (WRONG results: lower bound), 2 = one extra launch per
                                      //   mat-vec that adds them, 3 = in-kernel with the first entry prefetched at start
    // ---- single-launch FFN knobs (0 = automatic)
    int ffn1_threads = 0;             // threads per thread block (multiple of 32; 0 = 256)
    int ffn1_rpl = 0, ffn1_lps = 0, ffn1_cb = 0;   // phase-2 geometry (0 = default): rows per lane, blocks per item, loads in flight
    bool ffn1_w2pre = false;          // phase 1 prefetches into the L2 the columns of W2 that phase 2 will read (B = 1; same values)
    int ffn1_minb = 0;                // minimum resident thread blocks per SM asked of the compiler (register cap; 0 = default)
    int ffn1_blocks_per_sm = 0;       // resident thread blocks per SM the grid is sized for
    // an FFN of one or two rows as two launches: W1 by the plain mat-vec, then a kernel that reads each needed column of W2 once
    // for all rows (nc --ffn-cols; same values). Needs a column-stored W2 and a hidden width that is a multiple of 1024; anything
    // else takes the single launch. ffn1_w2pre and the ffn1_* geometry do not apply to it
    bool ffn_cols = false;
    int ffn1_mode = 0;                // BENCHMARK: 0 = one launch, 1 = W1 by kernel C then the column kernel (two launches), 2 = phase 1 only (y not written)
    int ffn1_fault = 0;               // TEST ONLY (wrong results): 1 = denormal hidden values skipped too, 2 = groups added in reverse order
};
extern LinearTune linear_tune;
// cuda.h "WEIGHT RUN-AHEAD": run_ahead() for the first max_bytes of a matrix's weights
void run_ahead_mat(const Mat& W, size_t max_bytes = ~(size_t)0);
size_t mat_row_bytes(const Mat& W);         // bytes from one stored row to the next, in the matrix's own packing

// =====================================================================================================================
// PACKED 12-BIT BF16 ("p12") — a bit-exact, lossless re-encoding of BF16 matrices that the mat-vec reads instead of
// the 16-bit weights (12.25 bits per weight + exceptions).
//
// Encoding, per row and per block of 32 consecutive columns: E = a block exponent byte chosen by the packer (the
// largest exponent field of the block's normal weights, or, when some of them are more than 14 binades below it,
// the top of the 15-binade window that holds the most of them). A weight with exponent field e is REGULAR iff
// 1 <= e <= 254 and 0 <= E - e <= 14; it is stored as sign(1) | mantissa(7) in one byte and delta = E - e in a
// nibble. Every other weight (zero, subnormal, inf, NaN, or out of the window) is an EXCEPTION: byte 0, delta 15,
// and an entry (column << 16 | bf16 bits) in the row's exception list (rows are CSR: rowptr[rows + 1], entries in
// increasing column order). Decode of a regular weight (GPU and host verifier):
//     fp32 bits = ((b & 0x80) << 24 | (b & 0x7F) << 16) + (E << 23) - (delta << 23)
// Device layout: row r at w + r*rb, rb = p12_row_bytes(cols) = round16(cols + cols/2 + cols/32):
//     [0, cols)                sign|mantissa byte of column c
//     [cols, cols + cols/2)    delta nibbles: column c in byte cols + c/2, low nibble for even c
//     [3*cols/2, +cols/32)     block exponent bytes, then zero padding to rb
// so that a warp reads 1024 + 512 + 32 contiguous bytes per row (fully coalesced 128-bit loads, like kernel C).
// The kernel is kernel C with this decode: regular weights are decoded exactly to their fp32 value and enter the
// same 4 FMA chains in the same order, so a row WITHOUT exceptions gives bit-identical results to the BF16 kernel;
// a block containing an exception takes a (rare, warp-divergent) path that zeroes its delta-15 weights, and the
// thread that writes y[row] adds the row's exceptions w * x[col] (fp32 fma, column order) after the warp sums,
// before the fused activation: same value as the BF16 kernel up to fp32 summation order. No extra launch.
//
// Device exception table (its own allocation, at Mat::s): u32 rowptr[rows + 1] (rowptr[0] = 0), immediately followed
// by the rowptr[rows] u32 entries; allocations are rows*rb + 64 and 4*(rows + 1 + n_exc) + 64 bytes, and
// mat_vram_bytes() returns their sum. src/gpu/gemm.cpp reads this table directly and recognises a WHOLE packed
// matrix by that size: change the layout or the padding only together with gemm.cpp (and tests rv2::readback).
//
// Mat of a packed matrix: kind = BF16, w = row data, s = the device exception table (nonzero: that is the marker);
// a host-side registry keyed by w holds the rest (row stride, entry pointer). A row-PREFIX view
// Mat{kind, rows' <= rows, cols, w, s} of a packed matrix is valid (the engine's lookahead gate view). Any other Mat
// whose w lies inside a packed allocation is rejected with die().
//
// Upload (mat_upload, when linear_set_pack12(true) and the matrix is BF16 with rows*cols >= the threshold): the
// matrix is packed in row chunks by all hardware threads, and EVERY chunk is decoded again by an independent host
// decoder (the formula above, the exception lists walked in step) and compared bit for bit with the original BF16
// words before it is uploaded: die() on the first difference. A matrix whose exception fraction exceeds
// linear_tune.p12_max_exc is uploaded as plain BF16 instead (counted in P12Stats::fallbacks).
// =====================================================================================================================
//
// Measured (t_linear --p12-bench / --p12-variants, stream-cold, RTX 5070 Ti; time per launch BF16 -> packed):
//   18432x3072 B=1 142.6 -> 111.9 us (-21.5 %), B=4 158.1 -> 125.2 us (-20.8 %); 262144x3072 B=1 1951 -> 1513 us
//   (-22.5 %), B=4 -21.9 %; 3072x1536 -13 %; 1280x3072 B=1 +-0 %, B=4 -13 %; 3072x768 -2 %; 96x3072 +4..7 % (slower:
//   latency-bound, the decode and the exception tail cannot be hidden). Hence the default threshold kP12MinWeights =
//   2^20 weights: every Nano BF16 matrix except w_decay|w_beta (96x3072) and indexer wk|weights_proj is packed (the
//   ones near the threshold gain little time but 23 % of their VRAM). Exceptions in the kernel (CSR read by the thread
//   that writes the row) cost 0.4-0.6 us on the small shapes and ~2 % on the large ones against ignoring them; a
//   second launch for them costs ~4 us per mat-vec.
// Start-up on the real model (t_linear --p12-startup): 161 BF16 matrices, 2.96 G weights, 0.0085 % exceptions (worst
// matrix 0.025 %); host packing 0.85 s + verifying 0.33 s on 16 threads (7 / 18 GB/s of BF16 input); through
// mat_upload with the default threshold (121 matrices packed) +0.83 s over the plain upload.
// Engine (NC_PACK12=1, same binary): `nc check` on build\e2_real.npz ALL: PASS; dense VRAM 7.554 -> 6.126 GB (+428
// expert slots in the automatic slab); `nc bench --replay` floor 14.4-14.6 -> 13.0-13.4 ms per token (quiet passes).
// Re-measurement on the REAL tensors (t_linear --rvb-bench-real, interleaved passes, quiet GPU): 18432x3072
// B=1 144.7 -> 113.8 us (-21.4 %), B=4 156.3 -> 128.7 us (-17.7 %); 262144x3072 -23.1 % / -22.8 %; 3072x1536 -13.0 % /
// -9.2 %; 1280x3072 -3.8 % / -9.2 %; 3072x768 -0.7 % / -1.6 %; 96x3072 +7.5 % / +1.4 % (not packed by default); sum
// over a token's BF16 mat-vecs 7.88 -> 6.38 ms (B=1), 8.59 -> 7.16 ms per 4-token step (B=4); start-up +0.73 s.
// NOTE linear_tune.p12_variant = 1 computes WRONG results on purpose (benchmark lower bound): never set it outside
// t_linear --p12-variants.
void linear_set_pack12(bool on);         // process-wide switch read by mat_upload; default OFF (initial value ON when
bool linear_pack12();                    // the environment variable NC_PACK12 is "1": validation of unchanged binaries)
const long long kP12MinWeights = 1 << 20;   // default packing threshold in weights (rows * cols)
bool   mat_is_p12(const Mat&);           // packed (or a row-prefix view of a packed matrix); also true for the 11-bit rows of mix11.h
size_t mat_vram_bytes(const Mat&);       // device bytes owned by a matrix returned by mat_upload (whole matrix, also for a view)
size_t p12_row_bytes(int cols);
struct P12Stats { long long mats = 0, fallbacks = 0, weights = 0, exceptions = 0; double pack_s = 0, verify_s = 0, wall_s = 0; };
P12Stats p12_stats();                    // cumulative over every packing mat_upload of the process
// Host side (tests / tools): pack a whole BF16 matrix, verify a packed matrix against its source (die() on the first
// difference, with row / column / both bit patterns). Both multi-threaded.
struct P12Host { int rows = 0, cols = 0; size_t rb = 0; std::vector<u8> d; std::vector<u32> rowptr, ent; };
P12Host p12_pack(const HostMat&);
void    p12_verify(const HostMat&, const P12Host&);
// Rows [r0, r0 + n) of a BF16 matrix packed into d (n * p12_row_bytes(cols) bytes) and verified bit for bit against
// the source (die() on the first difference): rowptr has rows + 1 entries, rowptr[r0] == ent.size() on entry; the
// chunk's exceptions are appended to ent and rowptr[r0 + 1 .. r0 + n] are set. Multi-threaded (src/gpu/head2.cpp).
void    p12_pack_chunk(const HostMat& h, int r0, int n, std::vector<u8>& d, std::vector<u32>& rowptr, std::vector<u32>& ent);
MvGeom  mv_geom_p12(int rows, int cols, int B);       // automatic geometry of the packed kernel
MvInfo  mv_info_p12(int B, int RU, bool fused_act);

} // namespace nc::gpu
