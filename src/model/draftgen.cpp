// draftgen.cpp — see draftgen.h. Invariants:
//   * the engine steps only when ready_ is empty: every token before the oldest open window has then been handed out, so
//     no caller can ask for a position before that window's checkpoint, and the other checkpoint may be overwritten;
//   * a checkpoint at position p holds the state after the tokens at positions < p; those tokens were right if p <= the
//     position of the first token that is not certified: restore_ keeps only such checkpoints.
#include "draftgen.h"

#include <cstring>

namespace nc {

DraftGen::DraftGen(Engine& eng, Sampler& smp, f32 delta, int eos, DraftFault fault)
    : eng_(eng), smp_(smp), dsmp_(smp), csmp_(smp), delta_(delta), eos_(eos), vocab_(eng.cfg().vocab), max_ctx_(eng.options().max_ctx), fault_(fault), P_(eng.pos()) {
    if (!eng.draft_ready()) die("DraftGen: %s", eng.draft_status().c_str());
    if (fault_.every < 1) die("DraftGen: fault every %d", fault_.every);
}

DraftGen::~DraftGen() { settle(); }

int DraftGen::sample_(Sampler& s, const LogitCands* cd) {
    int t = cd ? s.sample_cands(cd->id, cd->val, cd->n, cd->max) : -1;
    if (t < 0) t = s.sample(eng_.fetch_logits(), vocab_);
    return t;
}

int DraftGen::next(int tok, int budget) {
    if (budget < 1) die("DraftGen: budget %d", budget);
    if (tok != last_) settle();                       // not the token handed out last: whatever was drafted behind it is void
    if (ready_.empty()) fill_(tok, budget);
    const Ready r = ready_.front();
    ready_.pop_front();
    smp_.set_rng(r.r.s);
    last_ = r.tok;
    P_++;
    n_out_++;
    if ((fault_.mode == 4 || fault_.mode == 6) && n_out_ % (u64)fault_.every == 0) settle();
    return last_;
}

void DraftGen::settle() {
    drop_();
    ready_.clear();
    restore_(P_);
}

void DraftGen::restore_(int p) {
    int k = -1;
    for (int i = 0; i < 2; i++) {
        if (ck_[i] > p) ck_[i] = -1;
        if (ck_[i] >= 0 && (k < 0 || ck_[i] > ck_[k])) k = i;
    }
    if (eng_.pos() == p) return;
    if (k < 0 || eng_.pos() < p) die("DraftGen: internal error: no checkpoint for position %d (engine at %d)", p, eng_.pos());
    eng_.stats().dh.restores++;
    eng_.ckpt_load(k, ck_[k]);
    for (int q = ck_[k]; q < p; q++) {
        eng_.step(hist_[q % 32], false);
        eng_.stats().dh.replayed++;
    }
}

void DraftGen::step_(int tok) {
    if (nw_ == 0 || w_[nw_ - 1].n == 4) {             // a new window: checkpoint; the full one before it is certified meanwhile
        if (nw_ == 0) dsmp_.set_rng(smp_.rng().s);
        Win& w = w_[nw_];
        w = Win();
        w.slot = nw_ ? 1 - w_[0].slot : 0;
        w.pos0 = eng_.pos();
        eng_.ckpt_save(w.slot);
        ck_[w.slot] = w.pos0;
        nw_++;
        if (nw_ == 2) {
            Win& o = w_[0];
            bool all = true;
            for (int i = 0; i < o.n; i++) all &= o.st[i].exact;
            if (!all) { eng_.cert_start(o.slot, o.n, delta_); o.started = true; }
        }
    }
    Win& w = w_[nw_ - 1];
    Step& s = w.st[w.n];
    hist_[eng_.pos() % 32] = tok;
    const LogitCands* cd = eng_.step_draft(tok, delta_, w.slot, w.n, &s.exact);
    s.r0 = state(dsmp_);
    s.out = sample_(dsmp_, cd);
    s.r1 = state(dsmp_);
    w.n++;
    if (fault_.mode) {
        const bool now = ++n_draft_ % (u64)fault_.every == 0;
        const int was = s.out;
        if (now && fault_.mode == 2) s.out = eos_;
        if ((now && (fault_.mode == 1 || fault_.mode == 3 || fault_.mode >= 6)) || (fault_.mode == 3 && s.out == eos_)) s.out = s.out ? s.out - 1 : 1;
        if (s.out != was || fault_.mode == 5) s.exact = false;
    }
}

void DraftGen::verify_() {
    const Win w = w_[0];
    bool all = true;
    for (int i = 0; i < w.n; i++) all &= w.st[i].exact;
    if (!all) {
        if (!w.started) eng_.cert_start(w.slot, w.n, delta_);
        eng_.cert_wait();
    }
    w_[0] = w_[1];
    nw_--;
    for (int i = 0; i < w.n; i++) {
        const Step& s = w.st[i];
        if (s.exact) { ready_.push_back({s.out, s.r1}); continue; }
        csmp_.set_rng(s.r0.s);
        const LogitCands* cd = eng_.cert_cands(i);
        if ((fault_.mode == 5 || fault_.mode == 6) && ++n_cert_ % (u64)fault_.every == 0) cd = nullptr;
        int t = cd ? csmp_.sample_cands(cd->id, cd->val, cd->n, cd->max) : -1;
        if (t < 0) t = csmp_.sample(eng_.cert_row(w.slot, i), vocab_);
        const Rs r = state(csmp_);
        ready_.push_back({t, r});
        if (t == s.out && !memcmp(&r, &s.r1, sizeof r)) continue;
        // a wrong draft: everything after it is void. The engine goes back when the caller has taken the certified tokens
        drop_();
        eng_.stats().dh.wrong++;
        eng_.stats().dh.slot[i]++;
        // two of them within 64 tokens: the draft does not suit this text, the next 128 tokens go without it
        if ((!fault_.mode || fault_.mode == 7) && wrong_at_ != ~0ull && n_out_ - wrong_at_ < 64) plain_ = 128;
        wrong_at_ = n_out_;
        return;
    }
}

void DraftGen::fill_(int tok, int budget) {
    if (nw_ == 0) {
        restore_(P_);
        if (plain_ > 0) {
            plain_--;
            const LogitCands* cd = eng_.step_cands(tok, delta_);
            hist_[P_ % 32] = tok;
            const int t = sample_(smp_, cd);
            ready_.push_back({t, state(smp_)});
            return;
        }
        step_(tok);
    }
    for (;;) {
        const Win& c = w_[nw_ - 1];
        const int open = (nw_ == 2 ? w_[0].n : 0) + c.n;
        const int out = c.st[c.n - 1].out;
        if (open >= budget || out == eos_ || eng_.pos() >= max_ctx_ || (nw_ == 2 && c.n == 4)) { verify_(); return; }
        step_(out);
    }
}

} // namespace nc
