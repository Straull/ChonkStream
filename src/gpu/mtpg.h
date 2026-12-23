// mtpg.h - the small kernels of the draft head's block (src/model/mtpdraft.h): norms, additions, and the routing done on the GPU
// so that a draft never waits for the host. B rows are B pairs (embedding, hidden state). Everything is queued on the current
// stream. The values are ordinary fp32 formulas; nothing requires the bits of another kernel here, a draft is only a proposal.
#pragma once
#include "cuda.h"

namespace nc::gpu {

struct MtpKernels {
    int H = 0, E = 0, K = 0, L = 0, maxp = 0, max_b = 0;
    f32 eps = 0;
    Fn in = nullptr, split = nullptr, route = nullptr, addn = nullptr, out = nullptr, gate = nullptr;
};
// H dim, E experts (<= 1024), K routed per token, maxp / max_b: the pair list of expert.h SlabPairs
MtpKernels mtp_kernels(int H, int E, int K, int L, int maxp, int max_b, bool score_space, f32 routed_scale, f32 eps);
// zn[b] = [rmsnorm(e_b) ge | rmsnorm(h_b) gh], [B][2 H]. The rows of e and h are contiguous
void mtp_in(const MtpKernels&, dptr e, dptr h, dptr ge, dptr gh, dptr zn, int B);
// two rows whose e and h are anywhere
void mtp_in2(const MtpKernels&, dptr e0, dptr h0, dptr e1, dptr h1, dptr ge, dptr gh, dptr zn);
// a[b] = rmsnorm(x_b) ga for every row; s = rmsnorm(x_{B-1}) gs of the last one (s = 0: not wanted)
void mtp_split(const MtpKernels&, dptr x, dptr ga, dptr gs, dptr a, dptr s, int B);
// route_topk of the logits (the K largest keys, weights sigmoid / sum of the K sigmoids x scale) and the pair list of those that
// have a record: rec[E] = device address or 0
void mtp_route(const MtpKernels&, dptr logits, dptr rbias, dptr rec, dptr list);
void mtp_add_norm(const MtpKernels&, dptr x, dptr a, dptr g, dptr r, dptr f);              // r = x + a ; f = rmsnorm(r) g
void mtp_out(const MtpKernels&, dptr routed, dptr shared, dptr r, dptr g, dptr m);         // m = rmsnorm((routed + shared) + r) g
// The kernels queued behind it wait until the host-mapped word bell_d holds seq, at most limit_us; then dst = the H floats of the
// host-mapped src, written by the host before it rang. res_d (host-mapped) receives 2 seq, or 2 seq + 1 when the time was up: dst
// is unchanged then and what follows is worthless.
struct MtpGate { dptr bell_d = 0, res_d = 0; u32 seq = 0; int limit_us = 4000, sleep_ns = 0; };
void mtp_gate(const MtpKernels&, dptr src, dptr dst, const MtpGate& g);

} // namespace nc::gpu
