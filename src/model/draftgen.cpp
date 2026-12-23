// draftgen.cpp — see draftgen.h. Invariants:
//   * the engine steps only when ready_ is empty: every token before the oldest open window has then been handed out, so
//     no caller can ask for a position before that window's checkpoint, and the other checkpoint may be overwritten;
//   * a checkpoint at position p holds the state after the tokens at positions < p; those tokens were right if p <= the
//     position of the first token that is not certified: restore_ keeps only such checkpoints;
//   * an open second token (Engine::pair_open) sits at the engine's position and is not part of any state above: whoever feeds
//     a token there keeps it (the same token) or takes it back; ckpt_load drops it by itself.
#include "draftgen.h"

#include <chrono>
#include <cstring>

namespace nc {

// ------------------------------------------------------------------------------------------------ do the guesses pay
// before anything was seen: measured on four texts, worth 16 guesses each
static const double kRight[6] = {0.10, 0.22, 0.42, 0.54, 0.74, 0.92};
void MtpPolicy::new_text() {
    for (int i = 0; i < 6; i++) { n_[i] = 16; hit_[i] = 16 * kRight[i]; }
    net_ = 0;
    since_ = pause_ = 0;
    len_ = 128;
}
bool MtpPolicy::ask() {
    if (pause_ == 0) return true;
    if (--pause_ == 0) {                              // another try: half of what was learned is forgotten
        net_ = 0;
        since_ = 0;
        for (int i = 0; i < 6; i++) { n_[i] = 0.5 * n_[i] + 8; hit_[i] = 0.5 * hit_[i] + 8 * kRight[i]; }
        tk_ = 0.5 * (tk_ + kKept);
        td_ = 0.5 * (td_ + kDropped);
    }
    return false;
}
double MtpPolicy::gain(f32 conf) const { const double p = right(conf); return p * (one() - tk_) - (1.0 - p) * td_; }
void MtpPolicy::guessed(double g) {
    since_++;
    net_ += (g - tg_ - net_) / (since_ < 64 ? since_ : 64);
    if (since_ < 64) return;
    if (net_ > 0) { len_ = 128; return; }
    pause_ = len_;
    len_ = len_ < 2048 ? 2 * len_ : 2048;
    n_pause_++;
}
void MtpPolicy::seen(f32 conf, bool ok) {
    const int b = bin_(conf);
    const double k = 1.0 - 1.0 / 92.0;
    n_[b] = n_[b] * k + 1.0;
    hit_[b] = hit_[b] * k + ok;
}
std::string MtpPolicy::line() const {
    return strf("one token %.2f ms (where a guess runs %.2f), a second one +%.2f kept / +%.2f taken back, a guess %.2f; expected right by confidence %.2f %.2f %.2f %.2f %.2f %.2f; "
                "last balance %+.2f ms per guess", t1_, one(), tk_, td_, tg_, hit_[0] / n_[0], hit_[1] / n_[1], hit_[2] / n_[2], hit_[3] / n_[3], hit_[4] / n_[4], hit_[5] / n_[5], net_);
}

// ------------------------------------------------------------------------------------------------ the loop
DraftGen::DraftGen(Engine& eng, Sampler& smp, f32 delta, int eos, DraftFault fault, const MtpSpec& mtp, MtpPolicy* policy, bool head)
    : eng_(eng), smp_(smp), dsmp_(smp), csmp_(smp), delta_(delta), eos_(eos), vocab_(eng.cfg().vocab), max_ctx_(eng.options().max_ctx), fault_(fault), P_(eng.pos()),
      head_(head && eng.draft_ready()), mtp_(mtp), pol_(policy ? *policy : own_policy_), picker_(smp) {
    if (mtp_.on && !eng.mtp_ready()) die("DraftGen: no MTP head: %s", eng.mtp_status().c_str());
    if (!head_ && !mtp_.on) die("DraftGen: %s", eng.draft_status().c_str());
    if (mtp_.on) pol_.new_text();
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
    unpair_(-1);
    guess_ = MtpPick();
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

static void add(EngineStats::SpecStats::Kind& a, const EngineStats::SpecStats::Kind& b) {
    for (int p = 0; p < PH_COUNT; p++) a.sec[p] += b.sec[p];
    a.loads += b.loads;
    a.loads1 += b.loads1;
}
void DraftGen::mark_now_() {
    for (int p = 0; p < PH_COUNT; p++) mark_.sec[p] = eng_.stats().sec[p];
    mark_.loads = eng_.expert_loads();
    mark_.loads1 = eng_.expert_loads(true);
}
void DraftGen::since_(EngineStats::SpecStats::Kind& k) const {
    for (int p = 0; p < PH_COUNT; p++) k.sec[p] += eng_.stats().sec[p] - mark_.sec[p];
    const u64 l = eng_.expert_loads();
    k.loads += l >= mark_.loads ? l - mark_.loads : l;
    const u64 l1 = eng_.expert_loads(true);
    k.loads1 += l1 >= mark_.loads1 ? l1 - mark_.loads1 : l1;
}

void DraftGen::unpair_(int tok) {
    if (!eng_.pair_open() || tok == pair_tok_) return;
    const auto t0 = std::chrono::steady_clock::now();
    eng_.pair_drop();
    if (tok < 0) return;                              // abandoned, not wrong
    EngineStats::SpecStats& st = eng_.stats().spec;
    const double ms = pair_ms_ + std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    st.dropped[pair_v_]++;
    st.ms_dropped += ms;
    add(st.by[2], pair_k_);
    pol_.dropped(ms, step_loads_);
}

void DraftGen::came_(int tok) {
    if (guess_.tok < 0) return;
    const bool ok = tok == guess_.tok;
    eng_.stats().spec.seen++;
    eng_.stats().spec.right += ok;
    pol_.seen(guess_.conf, ok);
    guess_ = MtpPick();
}

// tok goes to the engine's position: only the head of a second token that ran before, else a step, with a guess of the next token
// when one is sure enough. s: the sampler as it is after tok was drawn
const LogitCands* DraftGen::feed_(int tok, int room, const Sampler& s, int bank, int v, bool* exact) {
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto ms = [&](std::chrono::steady_clock::time_point a) { return std::chrono::duration<double, std::milli>(now() - a).count(); };
    if (!mtp_.on) return bank < 0 ? eng_.step_cands(tok, delta_) : eng_.step_draft(tok, delta_, bank, v, exact);
    EngineStats::SpecStats& st = eng_.stats().spec;
    unpair_(tok);
    const LogitCands* cd;
    // will the token after this one be guessed for? `room` counts it: then a second token must still be wanted
    auto ahead = [&] { eng_.mtp_ahead(mtp_.ahead && room > 1 && !mtp_.oracle && (mtp_.fault || mtp_.always || !pol_.paused()), MtpPicker::window(delta_)); };
    auto t0 = now();
    if (eng_.pair_open()) {
        mark_now_();
        ahead();
        cd = bank < 0 ? eng_.pair_keep(delta_) : eng_.pair_keep_draft(delta_, bank, v, exact);
        const double t = pair_ms_ + ms(t0);
        st.kept[pair_v_]++;
        st.ms_kept += t;
        since_(pair_k_);
        add(st.by[1], pair_k_);
        pol_.kept(t, step_loads_);
        return cd;
    }
    bool two = false;
    guess_ = MtpPick();
    if (room > 0 && (mtp_.oracle || eng_.mtp_ready()) && eng_.pair_ready()) {        // (the head may have been given up: Engine::handover)
        if (mtp_.oracle) {
            guess_ = {mtp_.oracle(eng_.pos() + 1), 1.0f};
            two = true;
        } else if (!mtp_.fault && !eng_.mtp()->ready(eng_.pos())) {
            // too little of the text is known to the head (after a session without its cache, for example): costs nothing
        } else if (mtp_.fault || mtp_.always || pol_.ask()) {
            guess_ = picker_.pick(eng_.mtp_draft(tok, MtpPicker::window(delta_)), s, mtp_.sigma);
            pol_.guess_ms(ms(t0));
            if (mtp_.fault) {
                two = true;
                if (guess_.tok < 0) guess_.tok = 0;
                if (++n_guess_ % (u64)mtp_.fault == 0) guess_.tok = (guess_.tok + 1) % vocab_;
            } else {
                const double g = pol_.gain(guess_.conf);
                two = guess_.tok >= 0 && guess_.tok != eos_ && guess_.conf >= mtp_.gate && (mtp_.always || (g > 0 && !pol_.single_due()));
                const u64 n0 = pol_.pauses();
                if (!mtp_.always) pol_.guessed(two ? g : 0.0);
                st.pauses += pol_.pauses() - n0;
            }
            t0 = now();
        } else st.paused++;
    }
    mark_now_();
    ahead();
    if (two) {
        pair_tok_ = guess_.tok;
        pair_v_ = bank < 0 ? 4 : v;
        cd = bank < 0 ? eng_.step_pair(tok, pair_tok_, delta_) : eng_.step_pair_draft(tok, pair_tok_, delta_, bank, v, exact);
        pair_ms_ = ms(t0);
        pair_k_ = EngineStats::SpecStats::Kind();
        since_(pair_k_);
        step_loads_ = (double)(pair_k_.loads - pair_k_.loads1);
    } else {
        cd = bank < 0 ? eng_.step_cands(tok, delta_) : eng_.step_draft(tok, delta_, bank, v, exact);
        const double t = ms(t0);
        const u64 n0 = st.by[0].loads;
        st.single++;
        st.ms_single += t;
        since_(st.by[0]);
        pol_.single(t, (double)(st.by[0].loads - n0));
    }
    return cd;
}

void DraftGen::step_(int tok, int room) {
    unpair_(tok);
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
    const LogitCands* cd = feed_(tok, room, dsmp_, w.slot, w.n, &s.exact);
    s.r0 = state(dsmp_);
    s.out = sample_(dsmp_, cd);
    s.r1 = state(dsmp_);
    came_(s.out);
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
        if (plain_ > 0 || !head_) {
            if (plain_ > 0) plain_--;
            hist_[P_ % 32] = tok;
            const LogitCands* cd = feed_(tok, budget - 1, smp_, -1, 0, nullptr);
            const int t = sample_(smp_, cd);
            came_(t);
            ready_.push_back({t, state(smp_)});
            return;
        }
        step_(tok, budget - 1);
    }
    for (;;) {
        const Win& c = w_[nw_ - 1];
        const int open = (nw_ == 2 ? w_[0].n : 0) + c.n;
        const int out = c.st[c.n - 1].out;
        if (open >= budget || out == eos_ || eng_.pos() >= max_ctx_ || (nw_ == 2 && c.n == 4)) { verify_(); return; }
        step_(out, budget - open - 1);
    }
}

} // namespace nc
