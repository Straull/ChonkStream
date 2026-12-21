// mtp.h — the MTP draft head (multi-token prediction) on the GPU (docs/spec/06 §3-4, docs/spec/05 §6.1).
//
// One extra single-stream "*E" block between an input projection and a final norm; it shares the trunk's token
// embedding (read on the host with read_embedding) and the trunk's unembedding (a gpu::Mat given by the caller).
// Per step (spec 06 §3.2, ncref.py MtpHead.step):
//     x      = mtp_linear @ [ rmsnorm(E[tok], g_e) ; rmsnorm(g, g_h) ]            embedding FIRST, hidden second
//     a      = wo @ MQA(rmsnorm(x, attention_norm))            own K / V / indexer-key cache, row `slot`
//     r      = x + a
//     s_in   = rmsnorm(x, shortcut_moe_pre_norm)               router + latent down-projection input (block INPUT x)
//     z      = sum of the 10 routed experts (ExpertProvider, moe_ord = cfg.n_moe) on down_proj @ s_in
//     routed = up_proj @ rmsnorm(z, routed_expert_norm) ;  shared = shared_experts(rmsnorm(r, ffn_norm))
//     m      = rmsnorm((routed + shared) + r, mtp_norm)        ONE vector: the logits input and the fed-back hidden
//     logits = output.weight @ m                               (only when asked)
//
// Pairing (spec 06 §4.1): slot p is written by the TRUE pair (tok = t_{p+1}, g = h_p = the trunk's final normed hidden
// of position p) and its logits predict t_{p+2}. Drafting at round state (P, h_P, s = t_{P+1}) is
//     step(s, h_P, slot P) -> d_1 ; step(d_1, m, slot P+1) -> d_2 ; step(d_2, m, slot P+2) -> d_3 ...
// Slots P+1.. written while chaining are speculative: a later step at a slot <= len() first drops every row >= that
// slot (rollback = truncation, nothing else: the head has no recurrent state). The catch-up after a verification
// with `a` accepted drafts rewrites slots P+1..P+a with the true pairs (d_j, H[j-1]) without logits.
//
// Synchronisation points of a step (everything else is only queued on the default stream):
//     the embedding row upload, the router logits + latent download (sync A), the z_cpu upload when the provider had CPU
//     work (sync B); argmax() / logits() / hidden() download (and therefore wait) when called. A step without logits
//     leaves its tail queued.
// Capacity: a step at slot p needs p < MtpOptions::max_ctx (fatal otherwise), so draft(.., P, K, ..) needs
// P + K <= max_ctx. A caller that bounds K by what the trunk can still verify (positions P+1..P+K+1 < the trunk's
// max_ctx) never reaches that limit with the same max_ctx.
// Progressive cache (kv_grow): the row of a step is committed at the START of the step, before the routing, so the
// process-wide allocation hook (the engine's VRAM hand-over) never runs between ExpertProvider::begin and finish.
// The head knows nothing about stop tokens: a chain goes on after a draft that is EOS (the caller must not accept
// anything behind an accepted stop token, spec 06 §5.2).
// Not thread-safe; use from the thread that owns the CUDA context (kernels go to that thread's current stream; all
// heads of a process share the argmax scratch, so two heads must not run on two streams at the same time). B = 1.
#pragma once
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "../gpu/attn.h"
#include "../gpu/expert.h"
#include "../gpu/linear.h"
#include "../load/dense.h"
#include "provider.h"

namespace nc {

enum class MtpHeadKind { FULL, SPLIT, INT4, SHORT64K };

struct MtpOptions {
    int max_ctx = 4096;        // MTP cache capacity in slots (one per trunk position); same meaning as EngineOptions::max_ctx
    bool kv_fp8 = false;       // FP8 K / V / indexer-key cache (AttOpts::fp8; ncref --kv fp8 applies it to the head too)
    bool iq_fp8 = false;       // FP8 indexer query (AttOpts::fp8_query)
    bool kv_grow = false;      // progressive reservation of the cache (AttOpts::grow; uses the process-wide allocation hook)
    size_t kv_chunk = 0;       // AttOpts::chunk_bytes
    bool trace = false;        // record the intermediates of every step (adds downloads; validation only)
    bool flush = true;         // flush the driver queue before the provider's CPU work (as the engine does)
    bool verbose = false;
    MtpHeadKind head_kind = MtpHeadKind::FULL; // Phase 3.4: draft unembedding mode (FULL, SPLIT, INT4, SHORT64K)
    int sched = 1;             // 1 = Schedule D (host-mapped, overlapping mixer+shared), 0 = old
    bool rank_sum = true;      // canonical rank-order sum when provider supports ranked()
};

enum MtpPhase {
    MP_EMBED,      // embedding row read + upload of the token row and (host input) of the hidden vector
    MP_QUEUE,      // host time queueing kernels
    MP_SYNC_A,     // router logits + latent download
    MP_ROUTE,      // route_topk + ExpertProvider::begin
    MP_FINISH,     // ExpertProvider::finish (CPU experts, overlaps the queued attention + shared expert)
    MP_SYNC_B,     // z_cpu upload
    MP_ARGMAX,     // argmax() / logits() downloads (wait for the tail of the step incl. the unembedding)
    MP_COUNT
};
const char* mtp_phase_name(int ph);

struct MtpStats {
    double sec[MP_COUNT] = {};
    u64 steps = 0, logit_steps = 0, gpu_pairs = 0, cpu_pairs = 0, cpu_steps = 0;
    double total() const { double s = 0; for (double v : sec) s += v; return s; }
};

// Intermediates of the LAST step, by ncref.py's dump keys without the "mtp." prefix and the step axis:
// f: "x", "a", "w", "z", "routed", "shared", "m" (and "logits" for a step with logits); i: "ids".
struct MtpTrace {
    std::map<std::string, std::vector<f32>> f;
    std::map<std::string, std::vector<int>> i;
};

class MtpHead {
  public:
    // ck: the checkpoint (cfg.has_mtp required). out: the trunk's unembedding output.weight on the GPU (the engine's;
    // tests upload their own from load_head) — not owned, must outlive the head. prov: evaluates the head's routed
    // experts with moe_ord = cfg.n_moe (global ids n_moe * n_experts + e); not owned. slab: where the provider's GPU
    // pairs live (the engine's slab; may be null if the provider never returns GPU pairs).
    MtpHead(const Checkpoint& ck, const gpu::Mat& out, ExpertProvider* prov, gpu::ExpertSlab* slab, const MtpOptions& opt = {},
            const gpu::SplitHead* out_split = nullptr);
    ~MtpHead();
    MtpHead(const MtpHead&) = delete;
    MtpHead& operator=(const MtpHead&) = delete;

    void set_provider(ExpertProvider* p, gpu::ExpertSlab* slab) { prov_ = p; slab_ = slab; }
    void reset();                         // new sequence: empty cache
    int len() const;                      // slots currently cached (= the next free slot)
    void truncate(int slots);             // drop slots >= `slots` (slots <= len()); keeps the memory

    // One step on the pair (tok, g) written to cache row `slot` (0 <= slot <= len(); rows >= slot are dropped first).
    // g: hidden vector [dim] on the host (step) or on the device (step_dev; may be hidden_dev() itself = chaining).
    // want_logits: also queue the unembedding and a GPU argmax; read them with argmax() / logits().
    void step(int tok, const f32* g_host, int slot, bool want_logits);
    void step_dev(int tok, gpu::dptr g_dev, int slot, bool want_logits);

    // Results of the last step. Each call downloads (syncs) on first use after a step.
    int argmax();                         // first maximum of the logits (NaN counts as the largest value, as numpy)
    f32 max_logit();                      // the logit at argmax()
    f32 max_prob();                       // softmax probability p(argmax()) of the last draft step
    const f32* logits();                  // host copy [vocab] of the last step's logits (valid until the next step)
    const std::vector<f32>& hidden();     // host copy [dim] of m (the output hidden)
    gpu::dptr hidden_dev() const;         // device m [dim], valid until the next step
    gpu::dptr logits_dev() const;         // device logits [vocab] of the last step with logits

    // Greedy chain (spec 06 §4.3): step(s, h_P, P) then K-1 steps on (previous draft, previous m) at slots P+1..P+K-1.
    // Writes the K draft tokens to drafts[K]; logits_out (optional) receives [K][vocab]. Requires 1 <= K, P <= len().
    // After the call len() == P + K: slots P+1.. are speculative (truncate / overwrite them before writing true pairs).
    void draft(int s, const f32* h_P_host, int P, int K, int* drafts, f32* logits_out = nullptr);
    void draft_dev(int s, gpu::dptr h_P_dev, int P, int K, int* drafts, f32* logits_out = nullptr);

    const ModelConfig& cfg() const { return cfg_; }
    const MtpOptions& options() const { return opt_; }
    MtpStats& stats() { return st_; }
    void reset_stats() { st_ = MtpStats(); }
    void set_trace(bool on) { opt_.trace = on; }
    const MtpTrace& trace() const { return tr_; }
    // Validation only: called after the host routing with the router logits [n_experts] and the selection; may
    // overwrite ids / w (to follow a reference through a near-tie). Trace mode also records "rlogits".
    typedef std::function<void(const f32* logits, int* ids, f32* w)> RouteHook;
    void set_route_hook(RouteHook h) { hook_ = std::move(h); }
    size_t vram_bytes() const { return vram_; }       // weights + cache (as committed at construction) + scratch
    gpu::AttCore* att() { return att_; }

  private:
    struct Impl;
    void run(int tok, int slot, bool want_logits);    // the hidden input is already in place (zin + dim)
    void trv(const char* key, gpu::dptr src, size_t n);

    Checkpoint ck_;
    ModelConfig cfg_;
    MtpOptions opt_;
    gpu::Mat out_{};
    const gpu::SplitHead* out_split_ = nullptr;
    ExpertProvider* prov_ = nullptr;
    gpu::ExpertSlab* slab_ = nullptr;
    gpu::AttCore* att_ = nullptr;
    Impl* m_ = nullptr;
    MtpStats st_;
    MtpTrace tr_;
    RouteHook hook_;
    size_t vram_ = 0;
};

// The GPU argmax used by the head, exposed for tests: index of the first maximum of x[0..n) (NaN = largest, the first
// NaN wins), written as {index, float bits of the value} to out2 (device, 2 ints). Queued (no sync).
void mtp_argmax(gpu::dptr x, int n, gpu::dptr out2);
// Same, plus softmax probability p(argmax) as float bits in out3[2].
void mtp_argmax_prob(gpu::dptr x, int n, gpu::dptr out3);

} // namespace nc
