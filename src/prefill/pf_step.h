// pf_step.h — a TOKEN-BY-TOKEN path over a prefill::ModelRef (the same device weights and the same cores as the
// ingestion pass), written for validation: Engine::step's sequence (engine.cpp 579-786) with the
// per-token kernels — gpu::streams_init / residual (fused write + reads, as the engine), gdp_step, attn_step (B = 1),
// layernorm, rmsnorm — and the engine's own routing function. It exists because the Engine exposes neither its cores
// nor its streams: with this path, "N tokens through the pass" and "N tokens through the per-token kernels" can be
// compared STATE BYTE FOR STATE BYTE on the same inputs, and a pass can be continued by token steps.
//
//   products = MV   : gpu::mv / gpu::ffn, the engine's products. Differs from the pass by the fp32 summation order of
//                     every dense product (mv: 4 chains + trees; GEMM: one chain) -> compare within a tolerance.
//   products = GEMM : gpu::gemm with M = 1 / ffn_batch, the pass's product kernels (an output of the GEMM does not
//                     depend on M nor on row ranges, gemm.h). Then EVERY operation of a token has the same inputs and
//                     the same fp32 operation sequence as in the pass, provided the residual reads also agree:
//   fused_reads = true  : the engine's arities (write + next block's reads in one launch),
//   fused_reads = false : the pass's arities (read-only passes at block entry; the mixer write fused with the f read
//                     only in dense-FFN blocks). The streams S are bit-identical either way; a READ may differ in the
//                     last bit between arities if their thread-block sizes differ (docs/PREFILL-DESIGN.md 1.2).
//   With GEMM products and the pass's arities the final state (GDP S and conv history, attention cache rows, fp32 or
//   FP8) and h of every token are BIT-IDENTICAL to the pass (tests/t_prefill T10; pf_prefill --token-steps).
//
// Routed experts: gpu::pexp with T = 1 (rank-order reduction = the pass's order). Records live in a device bank of
// `slots` slots used as an LRU over (MoE block, expert) and are read from the checkpoint on a miss (buffered
// Checkpoint::read_bytes, then a synchronous staging copy): a few tokens per second on the real model, meant for
// tens to hundreds of tokens. slots = 0: one slot per expert of every MoE block (tiny models).
// Everything runs on the default stream of the calling thread. Not thread-safe.
#pragma once
#include <functional>
#include <vector>

#include "prefill.h"

namespace nc::prefill {

struct TokenPathOptions {
    bool gemm = false;             // products by the pass's GEMM kernels (M = 1) instead of gpu::mv
    bool fused_reads = true;       // residual arities of Engine::step; false = the pass's arities
    int slots = 0;                 // device expert slots (LRU); 0 = all experts of all MoE blocks; >= top_k otherwise
    // routed experts by the TOKEN ENGINE's own GPU kernels (gpu::experts_run on a
    // gpu::ExpertSlab, pairs in routing order = what Engine::step queues when the provider puts every pair of the token
    // on the GPU) instead of gpu::pexp. With products = MV and fused_reads = true this path then runs the engine's
    // kernel sequence end to end: its h must equal the engine's (compare the logits with `nc logits --provider direct
    // --gpu-experts N --gpu-rule all`). The cores it leaves are NOT those of the pass (pexp sums in another order).
    bool engine_experts = false;
    size_t vram_reserve = (size_t)1 << 30;   // the bank is not created if it would leave less than this free (dies)
};

class TokenPath {
  public:
    TokenPath(const Checkpoint& ck, const ModelRef& m, const TokenPathOptions& o);
    ~TokenPath();
    TokenPath(const TokenPath&) = delete;
    TokenPath& operator=(const TokenPath&) = delete;
    void set_pos(int pos) { pos_ = pos; }      // must equal attn_len() of the attention cores (attn_step checks gaps)
    int pos() const { return pos_; }
    // one token at pos(); returns the final hidden h [dim] (host; valid until the next step)
    const f32* step(int token);
    // optional: called right after the host routing of a MoE block (t = position), may overwrite ids / w
    std::function<void(int block, int t, const f32* logits, int* ids, f32* w)> route_hook;
    // optional: the routed ids of every MoE block of the step (rank order)
    std::function<void(int block, int t, const int* ids)> on_route;
    unsigned long long pairs = 0, misses = 0;  // routed pairs, records read from the checkpoint

  private:
    struct Impl;
    Impl* m_;
    int pos_ = 0;
};

} // namespace nc::prefill
