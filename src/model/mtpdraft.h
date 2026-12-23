// mtpdraft.h - the MTP block as a draft head (docs/DESIGN.md): given the token that will be fed next, a guess of the one
// after it, computed on the GPU without waiting for the host. The block is the one of mtp.h (which stays its reference), but
// only a fixed set of its routed experts is kept, in VRAM; the others are skipped. A draft is a proposal: nothing here can
// change a generated token.
//
// Pairs. The block's own attention cache has one row per pair (t_{p+1}, h_p): h_p the trunk's final hidden state of position p,
// t_{p+1} the token that followed. The row of pair p, computed with its K, V and indexer key only from that pair, is all that
// later drafts see of it. So a pair costs three products when the text is given (a prompt, an accepted draft), and the
// whole block runs only for the last one, the pair (token to be fed, h of the last position).
//
// Positions. hidden_at / hidden_set: the engine puts the final hidden state of every position into a ring of 32. feed(pos, ..):
// a token goes to position pos; its pair is computed together with the next draft (at most two rows at once). forget(pos): the
// sequence is back to pos tokens. A pair whose hidden state is not known (after a session was loaded, for
// example) is left out: the block has no notion of distance, so a missing row only removes one thing to attend to.
//
// The cache holds the last `window` pairs (when it is full the older half goes), so its memory is constant: it neither
// grows with the context nor takes part in the VRAM hand-over.
// Not thread-safe; everything is queued on the current stream.
#pragma once
#include <functional>
#include <vector>

#include "../gpu/attn.h"
#include "../gpu/expert.h"
#include "../gpu/linear.h"
#include "../gpu/mtpg.h"
#include "../gpu/mtpx.h"
#include "../load/dense.h"
#include "../prefill/prefill.h"
#include "sampler.h"

namespace nc {

struct LogitCands;

struct MtpDraftOptions {
    int experts = 64;          // routed experts kept in VRAM: the first of mtpset.h (0 .. n_experts)
    int bits = 4;              // of a stored expert weight: 4, the checkpoint's own code, or 2 (mtpx.h)
    int window = 32768;        // pairs the attention cache holds
    bool kv_fp8 = false, iq_fp8 = false;      // as the trunk's caches (a session file has one cache mode)
    bool ffn1 = false;         // shared expert in one launch (EngineOptions::ffn1)
};

class MtpDraft {
  public:
    MtpDraft(const Checkpoint& ck, const MtpDraftOptions& o);
    ~MtpDraft();
    MtpDraft(const MtpDraft&) = delete;
    MtpDraft& operator=(const MtpDraft&) = delete;

    gpu::dptr hidden_at(int pos, int B) const;      // where the hidden states of pos .. pos+B-1 (B <= 2) are to be written, row after row
    void hidden_set(int pos, int B);                // they are (or will be, in stream order)
    void feed(int pos, int key, const f32* emb);    // the token `key` (-1: no token, an image row) with embedding emb goes to position pos
    // The block on the pair (key, h_{pos-1}); returns its output hidden state on the device (the input of the unembedding), 0 when
    // h_{pos-1} is not known. The row stays: feeding the same token at pos next costs nothing more.
    gpu::dptr draft(int pos, int key, const f32* emb);
    // The same queued before the token at pos is known: the kernels wait behind `gate` for its embedding. ahead_token gives it; then
    // the caller rings. The row is the draft's as above; when the gate gave up or no token comes, the caller drops it with ahead_drop.
    gpu::dptr draft_ahead(int pos, const gpu::MtpGate& gate);
    void ahead_token(int key, const f32* emb);
    void ahead_drop(int pos) { drop_from_(pos - 1); }
    void forget(int pos);
    void reset() { forget(0); runs_.clear(); rows_ = 0; gpu::attn_truncate(att_, 0); }
    int rows() const { return rows_ + (int)pend_.size(); }      // pairs known
    bool ready(int pos) const { return pos > 0 && known_(pos - 1) && (rows() + 1 >= pos || rows() >= kMinRows); }

    // Ingestion of tokens at positions pos .. pos+n-1: begin (the pair before them must have been fed), then the pass's hidden
    // states in order. emb(p, dst): the embedding of the token at position p. from(): first row worth computing.
    void ingest_begin(int pos, int n);
    int  ingest_from() const { return ing_from_; }
    void ingest_rows(const prefill::Request::Hidden& q, const std::function<void(int, f32*)>& emb);

    // The cache for a session file: exactly the rows of the pairs before pos - 1. restored(): the core was filled by session_load.
    gpu::AttCore* core_for_save(int pos);
    gpu::AttCore* core() const { return att_; }
    void restored(int pos);

    size_t vram_bytes() const { return vram_; }
    int experts() const { return opt_.experts; }
    int window() const { return opt_.window; }
    gpu::dptr dbg(int what) const;                  // tests: 0 x, 1 attention output, 2 z, 3 routed, 4 shared (last row)
    struct Stats { u64 drafts = 0, pairs = 0, flushes = 0, slides = 0; } st;
    static constexpr int kRing = 32, kMinRows = 64;

  private:
    struct Run { int pos, row, n; };                // rows [row, row + n) hold the pairs pos .. pos + n - 1
    struct Pend { int p, key; int slot; };          // a pair without its row: embedding in emb_h_[slot]
    bool known_(int p) const { return p >= 0 && hpos_[p % kRing] == p; }
    int last_() const { return runs_.empty() ? -1 : runs_.back().pos + runs_.back().n - 1; }
    void append_(int p, int n);
    void drop_from_(int p);                         // rows and waiting pairs of positions >= p
    void slide_(int need);
    int  emb_put_(const f32* emb);
    void run_(bool full, const gpu::MtpGate* gate = nullptr);      // the waiting pairs; full: the last of them through the whole block

    Checkpoint ck_;
    ModelConfig cfg_;
    MtpDraftOptions opt_;
    size_t vram_ = 0;
    gpu::Mat lin_{}, wqkv_{}, wkv_{}, idx_wq_{}, idx_wkw_{}, wo_{}, gate_down_{}, up_{}, sw1_{}, sw2_{};      // wkv_: a view of wqkv_
    gpu::dptr g_e_ = 0, g_h_ = 0, g_out_ = 0, g_mix_ = 0, g_ffn_ = 0, g_sc_ = 0, lnorm_ = 0, rbias_ = 0, rec_ = 0;
    gpu::AttCore* att_ = nullptr;
    gpu::ExpertSlab* slab_ = nullptr;               // the experts in 4 bits
    gpu::DraftExperts dx_;                          // or in 2
    gpu::dptr list_ = 0;                            // the pairs of the token, written by mtp_route (0: no experts)
    gpu::MtpKernels k_;
    std::vector<gpu::dptr> own_;
    gpu::dptr ring_ = 0, zn_ = 0, x_ = 0, ain_ = 0, sin_ = 0, gd_ = 0, qkv_ = 0, ikw_ = 0, xn_ = 0, iq_ = 0, o_ = 0, a_ = 0, r_ = 0, f_ = 0, ftmp_ = 0, shared_ = 0, z_ = 0,
              zl_ = 0, routed_ = 0, m_ = 0, eg_ = 0;
    static constexpr int kEmb = 64;
    f32* emb_h_ = nullptr;                          // host-mapped ring of embeddings
    gpu::dptr emb_d_ = 0;
    u32 emb_n_ = 0;
    int hpos_[kRing];                               // position whose hidden state is at hp_, -1: none
    gpu::dptr hp_[kRing];
    std::vector<Run> runs_;
    int rows_ = 0;
    int last_key_ = -1;                             // token of the newest row
    int ahead_slot_ = 0;                            // draft_ahead: where the embedding is to go
    std::vector<Pend> pend_;                        // at most two, the newest pairs
    int ing_last_ = -1, ing_from_ = 0, ing_pos_ = 0;
};

// The token to propose and how sure the head is of it. The sampler will draw the token with its next random number, which is
// already known: the proposal is what the head's distribution gives for that number. The confidence is the share of 32
// repetitions, with noise (standard deviation sigma, in logits) on the head's logits, that agree on the token.
struct MtpPick { int tok = -1; f32 conf = 0; };
class MtpPicker {
  public:
    explicit MtpPicker(const Sampler& s) : s_(s) {}
    MtpPick pick(const LogitCands* c, const Sampler& now, f32 sigma = 2.0f);
    // The window of candidates to ask the head for, given the sampler's own (Sampler::cand_delta). At temperature 0 that one is empty and
    // near 0 it is narrow: the runners-up would be missing, and every repetition would agree on the only candidate.
    static f32 window(f32 delta) { return delta < kWindow ? delta : kWindow; }
    static constexpr f32 kWindow = -5.3f;        // that of temperature 1 with min_p 0.005
  private:
    Sampler s_;
    std::vector<f32> v_;
};

} // namespace nc
