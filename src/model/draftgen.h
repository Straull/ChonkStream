// draftgen.h — generation with the draft head (EngineOptions::draft_head, docs/HOW-IT-WORKS.md) and with the MTP head
// (EngineOptions::mtp and two_rows, docs/DESIGN.md), together or one of them alone.
//
// The engine runs ahead on tokens proposed by the draft head. Every four steps form a window; the certified pass over a
// window's four hidden states runs during the next window, each draw is repeated with the same random state on the
// certified candidates, and a difference takes the engine back to the last checkpoint. next() hands out only certified
// tokens: exactly the tokens, in the order and with the random states, of the loop
//     step_cands(tok) -> Sampler::sample_cands (or the whole row)
//
// The MTP head adds a second token to a step: its guess of the token after `tok` runs along at the next position. When the
// token drawn from the step's logits is the guess, the next state of the window is already there and only its output head runs;
// else the second token is taken back. So a wrong draft of the output head and a wrong guess of the MTP head are independent: the
// second is undone inside the engine before anything depends on it, the first by the checkpoint of its window, which also undoes
// every step made with two tokens since. The second token stays undecided until the next step is wanted.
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
#include <functional>
#include <string>

#include "engine.h"
#include "mtpdraft.h"
#include "sampler.h"

namespace nc {

// tests: deliberate disturbances; none may change the tokens handed out. Every `every`-th drafted token (or token handed
// out, mode 4): 1 = another token is proposed; 2 = the end-of-text token is proposed; 3 = 1, and a proposed end of text is
// always replaced (missed end); 4 = settle(); 5 = the certified candidates are ignored (whole row); 6 = 1 + 4 + 5; 7 = 1 with
// the pause of 128 tokens after two wrong drafts (the other modes never pause)
struct DraftFault { int mode = 0, every = 7; };

// How the guesses of the MTP head are used, and whether they pay. It never changes a token.
struct MtpSpec {
    bool on = false;
    f32 gate = 0.5f;           // least confidence of a guess that runs ahead (MtpPick::conf)
    f32 sigma = 2.0f;          // MtpPicker::pick
    bool ahead = true;         // a guess is queued behind the output head of the step before (Engine::mtp_ahead)
    bool always = false;       // every guess that reaches the gate runs; no pauses (measurement)
    int fault = 0;             // tests: > 0: every guess runs whatever its confidence, and every fault-th one is a wrong token
    std::function<int(int pos)> oracle;       // tests: the guess of the token that will go to position pos, instead of the head's
};
// The automatic part: a guess runs when the time it is expected to save is positive, from the times of the last steps of each
// kind and from how often guesses of its confidence were right in this text. When the last 64 guesses were not worth their own
// time on balance, the next 128 tokens go without guesses, then 256, .. 2,048 if that does not change, and back to 128 after a
// stretch that paid. The times stay known from one answer to the next (one object per engine), the rest starts with each text.
class MtpPolicy {
  public:
    MtpPolicy() { new_text(); }
    void new_text();
    bool ask();                              // before a step: guess at all? false during a pause (which it counts down)
    f32 right(f32 conf) const { return (f32)(hit_[bin_(conf)] / n_[bin_(conf)]); }     // the expected share of right guesses
    double gain(f32 conf) const;             // expected milliseconds saved by running it
    void guessed(double gain_ms);            // a guess was made; gain_ms: that of running it, 0 when it does not run
    void seen(f32 conf, bool ok);            // the token came
    // loads: SSD loads of the step, of its first token alone when it has two
    // (the first times of a one-token step count more: the other two are compared with it, and it must not rest on the expectation)
    void single(double ms, double loads = 0) { if (nt1_ < 32) nt1_++; ema_(t1_, ms, nt1_ < 28 ? nt1_ + 4 : 32); mean_(l1_, n1_, loads); twos_ = 0; }
    void kept(double ms, double loads = 0) { mean_(l2_, n2_, loads); ema_(tk_, ms - one()); twos_++; }              // both heads included
    void dropped(double ms, double loads = 0) { mean_(l2_, n2_, loads); ema_(td_, ms - one()); twos_++; }
    // every guess ran for a while: the next step takes one token, so that its time stays known
    bool single_due() const { return twos_ >= (nt1_ < 8 ? 8 : 32); }
    // what a step with one token would cost where a guess runs: the steps that do have one token are those where the head was
    // unsure, and these load more from the SSD (most of all at temperature 0)
    double one() const {
        const double d = n1_ < 8 || n2_ < 8 ? 0.0 : kLoad * (l2_ - l1_);
        return t1_ + (d < -3.0 ? -3.0 : d > 3.0 ? 3.0 : d);
    }
    void guess_ms(double ms) { ema_(tg_, ms); }
    bool paused() const { return pause_ > 0; }
    u64 pauses() const { return n_pause_; }
    std::string line() const;
  private:
    static int bin_(f32 c) { const int b = (int)(c * 5.0f); return b < 0 ? 0 : b > 5 ? 5 : b; }        // 5: all votes agree
    static void ema_(double& m, double x, int n = 32) { const double hi = 3.0 * (m > 4.0 ? m : 4.0); m += ((x > hi ? hi : x < -hi ? -hi : x) - m) / n; }
    static void mean_(double& m, int& n, double x) { if (n < 32) n++; m += (x - m) / n; }
    // milliseconds: a step with one token; what a second token adds when it is kept / taken back; a guess
    static constexpr double kKept = 6.0, kDropped = 5.5;                  // before anything was measured
    static constexpr double kLoad = 0.6;                                  // an SSD load in a step (measured: 0.54 to 0.71)
    double l1_ = 0, l2_ = 0;                 // loads of a step with one token / of the first token of a step with two
    int n1_ = 0, n2_ = 0, nt1_ = 0, twos_ = 0;
    double t1_ = 13.0, tk_ = kKept, td_ = kDropped, tg_ = 0.65;
    double hit_[6], n_[6];                   // by confidence, forgetting (half after 64 guesses of the kind)
    double net_ = 0;                         // mean gain per guess, its own time taken off
    int since_ = 0, pause_ = 0, len_ = 128;
    u64 n_pause_ = 0;
};

class DraftGen {
  public:
    // head: use the draft head when the engine has one. mtp.on: use the MTP head (the engine needs mtp and two_rows); policy:
    // the caller's, or null for one of its own. At least one of the two heads must be there.
    DraftGen(Engine& eng, Sampler& smp, f32 delta, int eos, DraftFault fault = DraftFault(), const MtpSpec& mtp = MtpSpec(), MtpPolicy* policy = nullptr, bool head = true);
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
    void step_(int tok, int room);                   // room: tokens the caller accepts beyond the one this step gives
    const LogitCands* feed_(int tok, int room, const Sampler& s, int bank, int v, bool* exact);      // bank -1: no draft head
    void unpair_(int tok);                            // takes the open second token back unless it is tok
    void came_(int tok);                              // the token the last guess was about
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
    const bool head_;                                 // with the draft head
    // MTP
    const MtpSpec mtp_;
    MtpPolicy own_policy_;
    MtpPolicy& pol_;
    MtpPicker picker_;
    MtpPick guess_;                                   // the last one, until its token came
    int pair_tok_ = -1, pair_v_ = 0;                  // the engine's open second token; the place of the first in its window
    double pair_ms_ = 0;                              // host time of that step
    EngineStats::SpecStats::Kind mark_, pair_k_;      // phase times and loads: at the start of a step; of the open two-token step
    double step_loads_ = 0;                           // of the open two-token step, first token
    void mark_now_();
    void since_(EngineStats::SpecStats::Kind& k) const;                    // adds what came since mark_now_()
    u64 n_guess_ = 0;
};

} // namespace nc
