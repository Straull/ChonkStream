// headdraft.h — the draft head: a cheap ranking of the vocabulary rows that proposes the next token, and the certified
// pass for four hidden states at once that proves or corrects the proposals later (docs/HOW-IT-WORKS.md, EngineOptions::
// draft_head). Both work next to the two-plane head of head2.h, which holds the weights.
//
//   draft_prepare   x -> x' = crms x in 8 bit planes, u1 . x; and a copy of x with its norm for the certified pass
//   draft_rank      1 bit per weight (the sign), one scale and one rank-1 correction per row: Z ~ W x, WITHOUT a proof.
//                   head2_tail(window > 0) then scores the best rows exactly
//   draft_rank_some the same for a part of the rows: they lie in groups of 64 similar ones, the card scores the centres of the
//                   groups first and reads the rows of the best groups. For guesses, which may miss a row
//   cert_piece      piece i of n of the certified pass: U_r >= the computed exact logit of row r for each of the four
//                   saved states (plane H of head2.h; bound = one stored number per row times a norm of the state; the
//                   proof is in docs/CORRECTNESS.md). head2_tail(window = 0) then gives the candidates of head2_select
//   StateCopy       copies a list of device buffers into one block and back in one launch (checkpoints of the mixers)
// Everything is queued on the current stream. Not thread-safe.
#pragma once
#include <string>
#include <utility>
#include <vector>

#include "cuda.h"
#include "head2.h"

namespace nc::gpu {

struct DraftMat {
    int rows = 0;
    dptr S = 0;                 // signs: groups of 32 rows, [24 steps][32 rows] uint4
    dptr rc = 0;                // per row {scale, rank-1 correction}
    dptr en = 0;                // per row the bound's number e_r (rounded up)
    dptr crms = 0, u1 = 0, dinv = 0;
    dptr planes = 0, meta = 0;  // the prepared state
    // groups of similar rows (draft_upload with groups = true, else 0): S and rc are in the order of the places, place i holds row perm[i]
    int groups = 0;
    dptr perm = 0;
    dptr cs = 0, cc = 0;        // centres in 2 bits per weight; {scale, spread of the group}
    dptr cq = 0, best = 0;      // of the last draft_rank_some: the groups' scores, the groups read
    size_t bytes = 0;
    double sec = 0;
};
static constexpr int kCertBlockRows = 64;                       // rows per thread block of the certified pass

// h: the matrix of m. false with a reason (nothing allocated) when the shape is not the supported one. groups: also puts the rows into
// groups of similar ones, computed here from the weights (about 1 s and 300 MB of host memory for the time being; 4 MB of VRAM).
bool draft_upload(const HostMat& h, const Head2Mat& m, DraftMat& d, std::string* why, bool groups = false);
void draft_release(DraftMat& d);
// xs: 3072 floats that receive x; hn: one float that receives ||x / D|| rounded up
void draft_prepare(const DraftMat& d, dptr x, dptr xs, dptr hn);
void draft_rank(const DraftMat& d, dptr Z, dptr part);          // Z: rows floats, part: draft_parts(rows) u64
inline int draft_parts(int rows) { return rows / 128; }
inline RankOrder draft_order(const DraftMat& d) { return {d.perm, 0, d.rows}; }                  // for head2_tail behind it
void draft_rank_some(const DraftMat& d, int k, dptr Z, dptr part);      // the k best groups, a multiple of 4: Z: 64 k floats, part: k / 2 u64
inline RankOrder draft_order_some(const DraftMat& d, int k) { return {d.perm, d.best, 64 * k}; }
// X4: [4][3072] floats, hn4: 4 floats, U4: [4][rows] floats, part4: [4][cert_parts(rows)] u64
void cert_piece(const Head2Mat& m, const DraftMat& d, dptr X4, dptr hn4, dptr U4, dptr part4, int i, int n);
// Up to `most` pieces of n that the host chooses after the launch: at `word` (device address of a host-mapped u64) it writes
// want << 32 | number of pieces << 8 | the first piece. what: a u32 of device memory for these two launches. When no word has come after
// 10 ms nothing is computed and *late (host-mapped u32) becomes 1.
void cert_pieces_asked(const Head2Mat& m, const DraftMat& d, dptr X4, dptr hn4, dptr U4, dptr part4, int n, int most, dptr word, u32 want, dptr what, dptr late);
inline int cert_parts(int rows) { return (rows + kCertBlockRows - 1) / kCertBlockRows; }

struct StateCopy {
    dptr tab = 0;
    int chunks = 0;
    size_t bytes = 0;           // size of the block that holds one copy of all the buffers
};
StateCopy state_copy_create(const std::vector<std::pair<dptr, size_t>>& bufs);     // sizes in bytes, multiples of 16
void state_copy_release(StateCopy& s);
void state_copy_run(const StateCopy& s, dptr block, bool restore);

} // namespace nc::gpu
