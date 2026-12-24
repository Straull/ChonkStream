// head2.h — the output head (unembedding, rows = vocabulary) in two complementary planes, with a certified two-pass
// candidate selection for sampling (docs/DESIGN.md "Two-pass certified output head").
//
// STORAGE. The 12-bit packed layout of linear.h (p12: per weight a sign|mantissa byte b and a delta nibble d, per
// 32-column block an exponent byte E; exceptions in a CSR table) is split, without adding or dropping a bit, into
//   plane H, row stride hb = round16(cols + cols/32):  [0, cols)  byte (b & 0xF0) | d  = sign | 3 high mantissa bits |
//                                                                 delta;  [cols, cols + cols/32)  the block exponents
//   plane L, row stride lb = cols/2:                    column c in byte c/2 (low nibble for even c): b & 0x0F
// and the same exception table. H + L = the p12 row bytes (12.25 bits per weight), so the head costs exactly the VRAM
// of its packed copy. Exceptions are stored as H byte 0x0F (delta 15), L nibble 0, as in p12.
//
// FULL PASS (head2_full): y = W x with the p12 kernel's arithmetic (linear.cpp MVP_SRC): the weights decode to the
// same fp32 values, enter the same 4 FMA chains in the same column order, the same warp tree, the same sum over the
// 3 warps of a 3072-column row, the exceptions added after it in column order. BIT-IDENTICAL to gpu::mv on the p12
// matrix (tests/t_head2 checks it on the real head and on synthetic rows).
//
// TWO-PASS SELECTION (head2_select), for a delta <= 0 (Sampler::cand_delta):
//   1. coarse pass over plane H only (8.25 bits per weight): a_r = sum_c w^_c x_c with w^ = the weight whose 4 low
//      mantissa bits are replaced by 1000b (exceptions exactly), and L_r = sum_c eta_c |x_c|, eta_c = 2^(e_c - 131)
//      the largest |w_c - w^_c| (e_c = E - d the weight's exponent field), X_r = sum_exc |w x|. Upper bound
//      U_r = a_r + B_r, B_r = L_r k1 + X_r k2 + kabs, both rounded UP (__fmaf_ru, __fadd_ru). Proof that U_r >= the
//      full pass's computed logit z_r: docs/DESIGN.md; k1, k2 from the row's exception count (Head2Mat).
//   2. r* = argmax U (lowest row on ties); its EXACT logit e* (the full pass's arithmetic for that row); e* <= max z.
//   3. selected: every row with U_r >= T = e* + delta - 2e-4 (1 + |e*| + |delta|) (double precision); this contains
//      every row whose computed logit is >= max z + delta - 1e-4 (1 + |max z| + |delta|), i.e. everything
//      gpu::logits_cand returns on the full row (at most cap2 rows are kept in the scratch list).
//   4. every selected row re-scored exactly (same arithmetic as the full pass: same bits).
//   5. gpu::logits_cand's rule (same fp32 expressions) applied to the re-scored rows, whose maximum is max z.
// out (cand_out_bytes(cap) bytes, small.h): u32 header[4] = {count, bits of max z, status, rows selected}, then the
// first min(count, cap) pairs {u32 row, f32 exact logit}: the SAME set, maximum and values as gpu::logits_cand on the
// full row, but in no particular order (sort by row). status 0 = valid; 1 = void (non-finite x, or a bound that is not
// finite or above 2^100); 2 = more than cap2 rows selected: in both cases the caller must run the full pass.
// U: rows floats of device scratch (receives U_r); scratch: head2_scratch_bytes(rows, cap2) bytes. 6 launches, B = 1.
//
// Only for a matrix that head2_upload accepts (BF16, packable, every regular weight's exponent field >= 5, every
// exception finite, cols / 32 <= 1024); otherwise the caller keeps gpu::mat_upload / gpu::mv.
// Not thread-safe; queues on the current stream like linear.h.
#pragma once
#include <string>

#include "cuda.h"
#include "linear.h"

namespace nc::gpu {

struct Head2Mat {
    int rows = 0, cols = 0;
    size_t hb = 0, lb = 0;          // row strides of plane H and plane L
    dptr H = 0, L = 0;              // plane L lives in the same allocation as plane H (L = H + rows * hb, padded)
    dptr tab = 0, ent = 0;          // exception table: u32 rowptr[rows + 1], then the entries (col << 16 | bf16 bits)
    size_t n_exc = 0;
    int max_exc = 0;                // most exceptions in one row
    float k1 = 0, k2 = 0, kabs = 0, bmax = 0;   // bound constants (see head2.cpp head2_constants)
    size_t bytes = 0;               // device bytes (both planes + exception table), = mat_vram_bytes of the p12 copy
    double upload_s = 0;
};

// Builds the two planes from h (packed with the p12 packer and verified against h, then split and verified against
// the packed bytes). Returns false with a reason (nothing allocated) when the matrix is not eligible.
bool   head2_upload(const HostMat& h, Head2Mat& m, std::string* why);
void   head2_release(Head2Mat& m);
size_t head2_scratch_bytes(int rows, int cap2);
void   head2_full(const Head2Mat& m, dptr x, dptr y);
void   head2_select(const Head2Mat& m, dptr x, f32 delta, dptr U, dptr scratch, int cap2, dptr out, int cap);
// Steps 2-5 of head2_select after any first pass: U = the values to select on (upper bounds for a certified result),
// part[np] = the first pass's partial maxima (key = order-preserving value << 32 | ~row). window > 0: the threshold is
// the largest key's value - window instead of (exact logit of that row) + delta: a ranking without proof.
// order: which row U[i] belongs to when a first pass keeps the rows in another order, or reads a part of them: row perm[i] for the n
// first ones, or with a list of groups of 64 places row perm[64 list[i / 64] + i % 64].
struct RankOrder { dptr perm = 0, list = 0; int n = 0; };
void   head2_tail(const Head2Mat& m, dptr x, f32 delta, f32 window, dptr U, dptr part, int np, dptr scratch, int cap2, dptr out, int cap, const RankOrder& order = RankOrder());
// the bound constants for a row structure (cols / 32 blocks, at most max_exc exceptions per row); exposed for tests
void   head2_constants(int cols, int max_exc, float* k1, float* k2, float* kabs, float* bmax);
// TEST ONLY: the coarse value a_r and bound B_r of every row (2 * rows floats at ab: a then B), one launch
void   head2_coarse_debug(const Head2Mat& m, dptr x, dptr ab);
// where head2_select keeps its first pass's partial maxima inside the scratch (rows / 4 u64 fit there)
dptr   head2_part(dptr scratch);

} // namespace nc::gpu
