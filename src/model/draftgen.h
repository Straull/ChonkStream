// draftgen.h — generation with the draft head (EngineOptions::draft_head, docs/HOW-IT-WORKS.md).
//
// The engine runs ahead on tokens proposed by the draft head. Every four steps form a window; the certified pass over a
// window's four hidden states runs during the next window, each draw is repeated with the same random state on the
// certified candidates, and a difference takes the engine back to the last checkpoint. next() hands out only certified
// tokens: exactly the tokens, in the order and with the random states, of the loop
//     step_cands(tok) -> Sampler::sample_cands (or the whole row)
//
// Contract: the caller holds a token `tok` that is not fed yet (sampled from the engine's last step).
//   t = next(tok, budget)   as if tok had been fed and t sampled; the sampler's random state is the one after t's draw.
//                           budget >= 1: how many tokens the caller still accepts, t included (nothing is computed beyond)
//   pos()                   the position the plain loop would be at (Engine::pos() may be ahead)
//   settle()                brings the engine itself there: everything fed up to, not including, the last token handed out.
//                           Needed before anything else reads or changes the engine's state (session save, another request,
//                           ingestion); the destructor does it. next() may be called again afterwards, with any token.
// Tokens come out in groups of up to four; the first group after a start needs two windows of steps.
#pragma once
#include <deque>

#include "engine.h"
#include "sampler.h"

namespace nc {

// tests: deliberate disturbances; none may change the tokens handed out. Every `every`-th drafted token (or token handed
// out, mode 4): 1 = another token is proposed; 2 = the end-of-text token is proposed; 3 = 1, and a proposed end of text is
// always replaced (missed end); 4 = settle(); 5 = the certified candidates are ignored (whole row); 6 = 1 + 4 + 5; 7 = 1 with
// the pause of 128 tokens after two wrong drafts (the other modes never pause)
struct DraftFault { int mode = 0, every = 7; };

class DraftGen {
  public:
    DraftGen(Engine& eng, Sampler& smp, f32 delta, int eos, DraftFault fault = DraftFault());
    ~DraftGen();
    DraftGen(const DraftGen&) = delete;
    DraftGen& operator=(const DraftGen&) = delete;
    int next(int tok, int budget);
    void settle();
    int pos() const { return P_; }

  private:
    struct Rs { u64 s[4]; };                          // a random state
    struct Step { int out = -1; bool exact = false; Rs r0, r1; };       // proposed token, random state before / after its draw
    struct Win { int slot = 0, pos0 = 0, n = 0; bool started = false; Step st[4]; };   // slot: state bank and checkpoint
    struct Ready { int tok; Rs r; };
    static Rs state(const Sampler& s) { Rs r; for (int i = 0; i < 4; i++) r.s[i] = s.rng().s[i]; return r; }
    int sample_(Sampler& s, const LogitCands* cd);    // from the engine's last step
    void fill_(int tok, int budget);
    void step_(int tok);
    void verify_();                                   // decides the oldest window
    void restore_(int p);
    void drop_() { nw_ = 0; eng_.cert_abort(); }

    Engine& eng_;
    Sampler& smp_;
    Sampler dsmp_, csmp_;                             // the draft's and the certification's draws
    f32 delta_;
    int eos_, vocab_, max_ctx_;
    DraftFault fault_;
    u64 n_draft_ = 0, n_out_ = 0, n_cert_ = 0;
    int P_ = 0, last_ = -1;                           // the last token handed out goes to position P_
    std::deque<Ready> ready_;                         // certified, not handed out yet
    Win w_[2];
    int nw_ = 0;                                      // windows not certified yet, oldest first
    int ck_[2] = {-1, -1};                            // position of each checkpoint, -1 = none
    int hist_[32] = {};                               // token fed at position p: hist_[p % 32]
    int plain_ = 0;                                   // tokens left without the draft (too many wrong ones)
    u64 wrong_at_ = ~0ull;                            // tokens handed out at the last wrong draft
};

} // namespace nc
