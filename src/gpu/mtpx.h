// mtpx.h - the routed experts of the draft head (src/model/mtpdraft.h) in 2 bits per weight. A draft is only a proposal, so its
// experts need not be exact; the experts of the model itself never come here.
//
//   z = sum_p weight_p W2_p act(W1_p r)        act(a) = max(clamp tanh(a / clamp), 0)^2
//
// Code: a weight is +-1 or +-3 times the scale of its block of 32 columns: one bit for the sign, one for the magnitude, one byte per
// block for the scale (5 bits of exponent, 3 of mantissa; the one with the least squared error): 2.25 bits per weight.
// A matrix [rows][cols]: rows x cols/32 pairs {u32 signs, u32 magnitudes}, column c in bit c % 32, then rows x cols/32 scale bytes.
// Queued on the current stream; not thread-safe.
#pragma once
#include "cuda.h"

namespace nc::gpu {

inline size_t q2_bytes(int rows, int cols) { return (size_t)rows * (size_t)(cols / 32) * 9; }
void q2_encode(const f32* w, int rows, int cols, u8* out);       // cols: a multiple of 32. Thread-safe

struct DraftExperts {
    int L = 0, H = 0, n = 0, K = 0;
    size_t rec = 0;             // bytes from one record to the next: W1 [H][L], then W2 [L][H]
    dptr mem = 0, g = 0;
    Fn p1 = nullptr, p2 = nullptr;
    dptr at(int i) const { return mem + (dptr)i * (dptr)rec; }
};
// L latent and H hidden width (multiples of 32), n records, at most K routed per token; maxp, max_b: the list of mtpg.h mtp_route
DraftExperts dx_create(int L, int H, int n, int K, int maxp, int max_b);
void dx_free(DraftExperts& d);
void dx_run(const DraftExperts& d, dptr list, dptr r, dptr z, f32 clamp);       // r, z: L floats

} // namespace nc::gpu
