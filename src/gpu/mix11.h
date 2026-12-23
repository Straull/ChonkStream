// mix11.h — the large mixer matrices at about 11.35 bits per weight: a second lossless form of a packed 12-bit matrix
// (linear.h "PACKED 12-BIT BF16"). The mat-vec reads 7 % fewer bytes and gives bit-identical outputs.
//
// FORMAT. Everything of the 12-bit form is kept (sign|mantissa bytes, delta nibbles, block exponents, exception table);
// only the nibbles and the exponents are written in fewer bits. Per row, for nb = cols / 32 blocks in nw = nb / 32 groups
// of 1024 columns (one warp each), offsets in bytes:
//     [0, cols)                  sign|mantissa byte of column c, as in the 12-bit form
//     [cols, + 12 nb)            3-bit deltas, 32 per block = 96 bits: the first 64 bits of every block (8 nb bytes), then the
//                                last 32 bits of every block (4 nb bytes). A delta of 7 to 15 is stored as 7 (an "escape")
//     [.., + 4 (4 + pw) nw)      per group: 4 words of 32 nibbles, base - block exponent of its blocks; then pw words, the
//                                real deltas of the group's escapes, one nibble each, in increasing column order
//     [.., + 4)                  the largest block exponent of each group ("base"), one byte per group
//     zero padding to a multiple of 16
// pw is one constant per matrix.
// LIMITS: cols a multiple of 1024 and at most 4096; at most 16 escapes in a block; exponent offsets at most 15; a pool
// small enough for the row to be shorter than the 12-bit one. A matrix outside them keeps the 12-bit form.
//
// The matrix stays an ordinary packed matrix for its owner: kind BF16, s = the same exception table, mat_is_p12() true,
// mat_vram_bytes / mat_release / run_ahead_mat / mv work. Its row bytes differ, so gemm.cpp, which knows only the 12-bit
// rows, refuses it (its size check): the reading of prompts opens it into a buffer first (mix11_open).
//
// MEASURED on the 32 mixers of the model, 18528 x 3072 each (t_mix11, RTX 5070 Ti): 11.37 bits on average, exception table
// included, 204 MB less; largest pool 81, at most 13 escapes in a block, offsets up to 5; conversion and check 0.13 s in all.
// Product alone: 1 row 108.6 -> 100.3 us, 2 rows 115 -> 109 us; behind 24 MB read ahead 7.1 and 7.5 us less. With 3 and 4
// rows it is SLOWER (+16 and +80 us: too many registers), so an engine built for more than 2 rows keeps the 12-bit form.
#pragma once
#include "linear.h"

namespace nc::gpu {

struct Mix11Stats { int mats = 0, kept = 0; long long bytes12 = 0, bytes11 = 0; int max_pool = 0, max_block = 0, max_off = 0; double sec = 0; };
Mix11Stats mix11_stats();                      // cumulative over mix11_close; kept = matrices left in the 12-bit form

// 12-bit form -> 11-bit form. Packs on the GPU, opens the result again into a scratch buffer and compares it with the
// 12-bit rows word for word (those rows were verified against the checkpoint by mat_upload); only then the 12-bit rows are
// released and m points to the new ones. false: m is unchanged and *why says what does not fit. Synchronises.
bool mix11_close(Mat& m, std::string* why = nullptr);
bool mat_is_mix11(const Mat& m);
// 11-bit form -> 12-bit form in a new allocation (for comparisons in one process). Synchronises.
void mix11_reopen(Mat& m);

// Queues the opening of m into dst (mix11_open_bytes(m) bytes, 16-byte aligned) and returns the 12-bit matrix living
// there, valid for mv and gemm_range until dst is used again. mix11_forget(dst) before dst is released.
size_t mix11_open_bytes(const Mat& m);         // 0 when m is not in the 11-bit form
Mat    mix11_open(const Mat& m, dptr dst);
void   mix11_forget(dptr dst);

struct Mix11Tune {
    int rows[5] = {0, 4, 32, 16, 16};          // rows per thread block at B = 1 .. 4 (t_mix11 --bench)
    int fault = 0;                             // TEST ONLY, mix11_close: 1..5 = one wrong bit before the check (3-bit word, last word, pool, offset, base)
};
extern Mix11Tune mix11_tune;
struct Mix11Kernel { int regs, max_threads; };
Mix11Kernel mix11_kernel(int B);

// ---- between linear.cpp and mix11.cpp: the registry of packed matrices
struct PackInfo { int rows, cols; size_t rb; dptr w, tab, ent; size_t n_exc, wbytes, tbytes; int pw = 0; };    // pw > 0: 11-bit form
const PackInfo* pack_find(const Mat& W, const char* who);      // null: not packed; dies on a bad view
void pack_set(const PackInfo& i);                              // adds or replaces the entry of i.w
void pack_drop(dptr w);
int  kernel_attr(Fn f, int attr);                              // cuFuncGetAttribute (linear.cpp)
void mix11_mv(const PackInfo& i, int rows, dptr x, dptr y, int B);

} // namespace nc::gpu
