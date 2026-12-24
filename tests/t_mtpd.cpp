// t_mtpd.cpp - the MTP draft head (src/model/mtpdraft.h, docs/DESIGN.md) on tiny checkpoints.
//   A. the block against its reference implementation (src/model/mtp.h): all experts, a part of them (in the checkpoint's 4 bits), across the limit of the
//      dense attention, with drafts and pairs that are only stored mixed;
//   B. the engine: the head changes no logits; drafts after pairs kept and taken back, checkpoints and wrong drafts are those of
//      a plain sequence; the window; ingestion against token steps; session files with and without the head.
//      The experts in 2 bits, which the engine uses: their code and their kernels.
//   C. DraftGen with the MTP head alone (these checkpoints are too small for the draft of the output head): the tokens, the random
//      state and the final state of the plain loop, with guesses that are right, wrong or the head's own, settle() at any time,
//      small budgets and tokens other than the one drawn; the head given up half-way because the context needs its VRAM.
// Needs NC_ROOT and NC_PY (env.ps1). No option.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <random>

#include "../src/cpu/cpuexp.h"
#include "../src/gpu/linear.h"
#include "../src/gpu/mtpx.h"
#include "../src/model/draftgen.h"
#include "../src/model/engine.h"
#include "../src/model/mtp.h"
#include "../src/model/mtpdraft.h"
#include "../src/model/session.h"
#include "../src/tier/tprov.h"

using namespace nc;
using gpu::dptr;

static int g_checks = 0, g_fails = 0;
template <class... A>
static void check(bool ok, const char* fmt, A... a) {
    g_checks++;
    g_fails += !ok;
    printf("  %s  ", ok ? "ok  " : "FAIL");
    printf(fmt, a...);
    printf("\n");
}
typedef std::mt19937_64 Rnd;
static std::vector<f32> get(dptr p, size_t n) { std::vector<f32> v(n); gpu::download(v.data(), p, n * 4); return v; }
static double rel(const std::vector<f32>& a, const std::vector<f32>& b) {
    double m = 0, d = 0;
    for (size_t i = 0; i < a.size(); i++) { m = std::max(m, (double)std::fabs(b[i])); d = std::max(d, (double)std::fabs(a[i] - b[i])); if (a[i] != a[i]) return 1e9; }
    return m > 0 ? d / m : d;
}

// every expert of the MTP block in a slab
struct AllGpu : ExpertProvider {
    gpu::ExpertSlab* slab;
    AllGpu(const Checkpoint& ck) {
        const ModelConfig& c = ck.cfg;
        slab = gpu::slab_create(c, c.n_experts);
        const std::vector<ExpertLoc> loc = expert_locs(ck, c.n_moe);
        std::vector<u8> b(expert_bytes(c));
        for (int e = 0; e < c.n_experts; e++) { ck.read_bytes(loc[(size_t)e].shard, loc[(size_t)e].offset, b.size(), b.data()); gpu::slab_upload(slab, e, b.data()); }
    }
    ~AllGpu() { gpu::slab_free(slab); }
    void begin(int, const int* ids, const f32* w, int k, std::vector<int>& gs, std::vector<f32>& gw) override { gs.assign(ids, ids + k); gw.assign(w, w + k); }
    void finish(const f32*, f32*) override {}
    bool has_cpu_work() const override { return false; }
};

static void test_block(const Checkpoint& ck, const char* name, bool fp8, int keep, int T) {
    const ModelConfig& c = ck.cfg;
    const size_t H = (size_t)c.dim;
    Rnd r(3);
    std::normal_distribution<f32> nd(0, 1);
    HeadHost hh = load_head(ck);
    gpu::Mat out = gpu::mat_upload(hh.out);
    AllGpu prov(ck);
    MtpOptions mo;
    mo.max_ctx = T + 8;
    mo.kv_fp8 = mo.iq_fp8 = fp8;
    MtpHead ref(ck, out, &prov, prov.slab, mo);
    if (keep < c.n_experts) ref.set_route_hook([&](const f32*, int* ids, f32* w) { for (int i = 0; i < c.top_k; i++) if (ids[i] >= keep) w[i] = 0.0f; });
    MtpDraftOptions d;
    d.experts = keep;
    d.window = T + 8;
    d.kv_fp8 = d.iq_fp8 = fp8;
    d.ffn1 = true;
    MtpDraft head(ck, d);
    std::vector<f32> h(H), emb(H);
    double worst = 0;
    int n = 0;
    auto hidden = [&](int p) {
        for (f32& x : h) x = nd(r);
        gpu::upload(head.hidden_at(p, 1), h.data(), H * 4);
        head.hidden_set(p, 1);
    };
    hidden(0);
    for (int p = 0; p < T; p++) {
        const int tok = (int)(r() % (u64)c.vocab), what = (int)(r() % 4);
        read_embedding(ck, tok, emb.data());
        if (what == 0 && p > 0) {                                     // a draft of another token first
            std::vector<f32> e2(H);
            const int t2 = (tok + 1) % c.vocab;
            read_embedding(ck, t2, e2.data());
            head.draft(p + 1, t2, e2.data());
        }
        ref.step(tok, h.data(), p, false);
        if (what < 3) {
            const dptr m = head.draft(p + 1, tok, emb.data());
            if (!m) die("t_mtpd: no draft at %d", p);
            worst = std::max(worst, rel(get(m, H), ref.hidden()));
            n++;
        }
        head.feed(p + 1, tok, emb.data());
        hidden(p + 1);
    }
    check(worst < 5e-6 && head.rows() == T, "%s, %s cache, %d of %d experts: %d drafts of %d positions against the reference block: largest relative difference %.1e", name,
          fp8 ? "FP8" : "fp32", keep, c.n_experts, n, T, worst);
    gpu::mat_release(out);
}

// the experts in 2 bits (gpu/mtpx.h): the code, then the kernels against the decoded matrices
static void test_q2(int L, int H, int n) {
    Rnd r(5);
    std::normal_distribution<f32> nd(0, 1);
    const int K = 4;
    gpu::DraftExperts dx = gpu::dx_create(L, H, n, K, K, 1);
    std::vector<std::vector<f32>> W;                                  // decoded: W1, W2 of record 0, of record 1, ..
    double worst = 0;
    for (int i = 0; i < n; i++) {
        std::vector<u8> rec(dx.rec, 0);
        u8* out = rec.data();
        for (int k = 0; k < 2; k++) {
            const int rows = k ? L : H, cols = k ? H : L;
            std::vector<f32> w((size_t)rows * (size_t)cols), v(w.size());
            for (size_t j = 0; j < w.size(); j++) w[j] = nd(r) * std::ldexp(1.0f, -8 + (int)(j / 32 % 5));
            for (int j = 0; j < 32; j++) w[(size_t)j] = 0;             // an empty block
            gpu::q2_encode(w.data(), rows, cols, out);
            const size_t nb = w.size() / 32;
            for (size_t b = 0; b < nb; b++) {
                u32 c[2];
                memcpy(c, out + 8 * b, 8);
                const int q = out[8 * nb + b];
                const f32 unit = std::ldexp(1.0f + (f32)(q & 7) / 8, (q >> 3) - 23);
                double e = 0, s = 0;
                for (int j = 0; j < 32; j++) {
                    v[32 * b + (size_t)j] = ((c[0] >> j) & 1 ? -unit : unit) * ((c[1] >> j) & 1 ? 3.0f : 1.0f);
                    const double x = w[32 * b + (size_t)j], y = x - v[32 * b + (size_t)j];
                    s += x * x; e += y * y;
                }
                if (b) worst = std::max(worst, e / s);
            }
            out += gpu::q2_bytes(rows, cols);
            W.push_back(v);
        }
        gpu::upload(dx.at(i), rec.data(), rec.size());
    }
    const dptr list = gpu::alloc(256), in = gpu::alloc_n<f32>((size_t)L), z = gpu::alloc_n<f32>((size_t)L);
    double d = 0;
    for (int total = 0; total <= std::min(K, n); total++) {
        struct { u64 rec[4]; f32 w[4]; int start[2], total; } l = {};
        std::vector<f32> x((size_t)L), want((size_t)L);
        std::vector<double> ref((size_t)L, 0.0);
        for (f32& a : x) a = 4 * nd(r);
        l.start[1] = l.total = total;
        for (int p = 0; p < total; p++) {
            const int e = n - 1 - p;
            l.rec[p] = dx.at(e);
            l.w[p] = 0.3f + 0.1f * (f32)p;
            const std::vector<f32>&w1 = W[2 * (size_t)e], &w2 = W[2 * (size_t)e + 1];
            std::vector<double> g((size_t)H);
            for (int h = 0; h < H; h++) {
                double t = 0;
                for (int i = 0; i < L; i++) t += (double)w1[(size_t)h * (size_t)L + (size_t)i] * x[(size_t)i];
                t = std::max(16.0 * std::tanh(t / 16.0), 0.0);
                g[(size_t)h] = t * t;
            }
            for (int i = 0; i < L; i++) for (int h = 0; h < H; h++) ref[(size_t)i] += (double)l.w[p] * w2[(size_t)i * (size_t)H + (size_t)h] * g[(size_t)h];
        }
        for (int i = 0; i < L; i++) want[(size_t)i] = (f32)ref[(size_t)i];
        gpu::upload(list, &l, sizeof l);
        gpu::upload(in, x.data(), x.size() * 4);
        gpu::dx_run(dx, list, in, z, 16.0f);
        d = std::max(d, rel(get(z, (size_t)L), want));
    }
    check(worst < 0.35 && d < 2e-5, "experts in 2 bits, latent %d, hidden %d: largest squared error of a block %.2f of its square, kernels against the decoded matrices %.1e", L, H, worst, d);
    for (dptr p : {list, in, z}) gpu::release(p);
    gpu::dx_free(dx);
}

// ------------------------------------------------------------------------------------------------ B
struct Rig {
    std::unique_ptr<Engine> eng;
    std::unique_ptr<CpuExperts> cpu;
    std::unique_ptr<Tiers> tiers;
    std::unique_ptr<TierProvider> prov;
    Rig(const Checkpoint& ck, int ctx, bool mtp, int window = 32768, size_t reserve = (size_t)512 << 20) {
        EngineOptions eo;
        eo.verbose = false;
        eo.max_ctx = ctx;
        eo.kv_fp8 = eo.iq_fp8 = eo.kv_grow = true;
        eo.vram_slots = 20;
        eo.bell = eo.early_cpu = eo.ffn1 = true;
        eo.two_rows = true;
        eo.mtp = mtp;
        if (mtp) { eo.slab_cols = true; eo.expert_tail = 7; eo.graphs = true; eo.gpu_reader_mb = 24; eo.chain_gates = true; }       // with the head, the steps of one token run the experts beside the mixer
        eo.mtp_experts = 8;
        eo.mtp_window = window;
        eo.vram_reserve = reserve;
        eng.reset(new Engine(ck, eo));
        cpu.reset(new CpuExperts(ck.cfg));
        TierOptions to;
        to.ram_bytes = 24 * ((expert_bytes(ck.cfg) + 63) & ~(size_t)63);
        to.vram_slots = 20;
        to.lock_memory = false;
        to.verbose = false;
        to.max_rows = 2;
        tiers.reset(new Tiers(ck, eng->slab(), *cpu, to));
        tiers->load_initial();
        prov.reset(new TierProvider(*tiers));
        eng->set_provider(prov.get());
        eng->set_vram_vacate([this](int keep) { return prov->vacate_vram(keep); });
        eng->set_vram_grow([this](int n) { return prov->grow_vram(n); });
    }
    ~Rig() { eng->set_provider(nullptr); }
};
struct Cand { std::vector<int> id; std::vector<f32> v; };
static Cand cand(const LogitCands* c) { Cand r; if (c) { r.id.assign(c->id, c->id + c->n); r.v.assign(c->val, c->val + c->n); } return r; }
static bool same(const Cand& a, const Cand& b) { return a.id == b.id && a.v.size() == b.v.size() && !memcmp(a.v.data(), b.v.data(), a.v.size() * 4); }

static void test_engine(const Checkpoint& ck, const char* name, const std::string& dir, int T) {
    const ModelConfig& c = ck.cfg;
    const size_t V = (size_t)c.vocab;
    Rnd r(17);
    std::vector<int> ids((size_t)T + 2);
    for (int& i : ids) i = (int)(r() % V);
    const f32 delta = -3.0f;
    std::vector<std::vector<f32>> lg;
    std::vector<Cand> dr;                            // drafts of the plain sequence: before feeding ids[p]
    {
        Rig a(ck, T + 8, false);
        for (int p = 0; p < T; p++) { const f32* l = a.eng->step(ids[(size_t)p], true); lg.emplace_back(l, l + V); }
    }
    Rig b(ck, T + 8, true);
    Engine& e = *b.eng;
    int bad = 0, none = 0;
    for (int p = 0; p < T; p++) {
        dr.push_back(cand(e.mtp_draft(ids[(size_t)p], delta)));
        none += dr.back().id.empty();
        e.step_cands(ids[(size_t)p], delta);
        if (p % 3 == 0) e.mtp_draft(ids[(size_t)p + 1], delta);       // before the logits are read: they are computed again
        bad += memcmp(e.fetch_logits(), lg[(size_t)p].data(), V * 4) != 0;
    }
    check(!bad && none == 1, "%s: %d positions with a draft before each: %d logits rows differ from the engine without the head; %d without a draft (the first)", name, T, bad, none);
    check(e.stats().tail.blocks > 0, "%s: %llu MoE blocks of them with their experts beside the mixer", name, (unsigned long long)e.stats().tail.blocks);
    // the same drafts whatever way the sequence was built: pairs kept, pairs taken back, checkpoints, steps without logits
    e.reset();
    bad = 0;
    int n = 0, kept = 0, dropped = 0, loads = 0, badl = 0;
    int ck_pos = -1;
    for (int p = 0; p < T;) {
        const int tok = ids[(size_t)p], what = (int)(r() % 8);
        if (what < 6) { n++; bad += !same(cand(e.mtp_draft(tok, delta)), dr[(size_t)p]); }
        if (what == 7 && ck_pos >= 0 && p - ck_pos < 12) { loads++; p = ck_pos; e.reset(); for (int q = 0; q < p; q++) e.step(ids[(size_t)q], q % 2 == 0); ck_pos = -1; continue; }
        if (what < 4 && p + 1 < T && e.pair_ready()) {
            const bool right = what < 2;
            const int t1 = right ? ids[(size_t)p + 1] : (ids[(size_t)p + 1] + 1) % (int)V;
            e.step_pair(tok, t1, delta);
            badl += memcmp(e.fetch_logits(), lg[(size_t)p].data(), V * 4) != 0;
            if (right) { e.pair_keep(delta); badl += memcmp(e.fetch_logits(), lg[(size_t)p + 1].data(), V * 4) != 0; p += 2; kept++; }
            else { e.pair_drop(); p++; dropped++; }
        } else { e.step(tok, what % 2 == 0); p++; }
        if (r() % 16 == 0) ck_pos = p;
    }
    check(!bad && !badl, "%s: %d drafts in a sequence with %d pairs kept, %d taken back, %d restarts: %d drafts and %d logits rows differ from the plain sequence", name, n, kept, dropped,
          loads, bad, badl);
    // session files: with the head, without it, and a file of an engine without it
    const std::string f1 = dir + "\\s1.nc", f0 = dir + "\\s0.nc";
    std::string err;
    const int P = T / 2;
    auto save = [&](Engine& x, const std::string& f) {
        SessionMeta m;
        m.pos = x.pos();
        m.tokens.assign(ids.begin(), ids.begin() + m.pos);
        std::vector<gpu::AttCore*> a = x.attn_cores();
        SessionSaveOpts so;
        so.durable = false;
        if (gpu::AttCore* k = x.mtp_core_for_save()) { a.push_back(k); so.aux_att = 1; }
        if (!session_save(f, 1, m, x.gdp_cores(), a, &err, so)) die("%s", err.c_str());
    };
    e.reset();
    for (int p = 0; p < P; p++) e.step(ids[(size_t)p], false);
    e.mtp_draft(ids[(size_t)P], delta);
    save(e, f1);
    const bool go_on = same(cand(e.mtp_draft(ids[(size_t)P], delta)), dr[(size_t)P]);        // saving disturbs nothing
    SessionMeta m;
    SessionLoadOpts lo;
    for (int k = 0; k < 2; k++) {
        std::vector<gpu::AttCore*> a = e.attn_cores();
        if (k == 0) a.push_back(e.mtp()->core());
        lo.skip_att = k;
        if (!session_load(f1, 1, e.gdp_cores(), a, &m, &err, lo)) die("%s", err.c_str());
        e.restore_pos(m.pos, k == 0);
        const int rows = e.mtp()->rows();
        const bool no = e.mtp_draft(ids[(size_t)P], delta) == nullptr;       // h of the last position is not in the file
        bool ok = true;
        for (int p = P; p < std::min(T, P + 40); p++) {
            const f32* l = e.step(ids[(size_t)p], true);
            ok = ok && !memcmp(l, lg[(size_t)p].data(), V * 4);
        }
        const bool draft = e.mtp_draft(ids[(size_t)std::min(T, P + 40)], delta) != nullptr;
        check(ok && no && rows == (k == 0 ? P - 1 : 0) && draft == (k == 0), "%s: a session file with the head, loaded %s: same logits, %d pairs, %s", name, k == 0 ? "with it" : "without it", rows,
              draft ? "drafts from the second token on" : "no draft before 64 pairs are known");
    }
    check(go_on, "%s: a draft after saving is the same", name);
    {
        Rig a(ck, T + 8, false);
        for (int p = 0; p < P; p++) a.eng->step(ids[(size_t)p], false);
        save(*a.eng, f0);
        lo.skip_att = 1;
        const bool ok = session_load(f1, 1, a.eng->gdp_cores(), a.eng->attn_cores(), &m, &err, lo);
        if (ok) a.eng->restore_pos(m.pos);
        lo.skip_att = 0;
        const bool refused = !session_load(f1, 1, a.eng->gdp_cores(), a.eng->attn_cores(), &m, &err, lo);
        check(ok && refused && !memcmp(a.eng->step(ids[(size_t)P], true), lg[(size_t)P].data(), V * 4), "%s: that file in an engine without the head", name);
    }
    lo.skip_att = 0;
    if (!session_load(f0, 1, e.gdp_cores(), e.attn_cores(), &m, &err, lo)) die("%s", err.c_str());
    e.restore_pos(m.pos);
    check(e.mtp()->rows() == 0 && !memcmp(e.step(ids[(size_t)P], true), lg[(size_t)P].data(), V * 4), "%s: a file without the head", name);
}

static void test_ingest(const Checkpoint& ck, const char* name, int T, int window) {
    const ModelConfig& c = ck.cfg;
    Rnd r(23);
    std::vector<int> ids((size_t)T + 40);
    for (int& i : ids) i = (int)(r() % (u64)c.vocab);
    Rig a(ck, T + 64, true, window), b(ck, T + 64, true, window);
    double worst = 0;
    int slides = 0;
    IngestOptions io;
    io.vram_margin = (size_t)64 << 20;
    IngestStats st;
    const int first = 5;                              // five tokens by steps, then the pass, then steps
    for (int p = 0; p < first; p++) { a.eng->step(ids[(size_t)p], false); b.eng->step(ids[(size_t)p], false); }
    if (a.eng->ingest(ids.data() + first, T - first, io, &st) != T - first) { check(false, "%s: ingestion: %s", name, st.note.c_str()); return; }
    for (int p = first; p < T; p++) b.eng->step(ids[(size_t)p], false);
    const int rows = a.eng->mtp()->rows();
    for (int p = T; p < T + 40; p++) {
        std::vector<f32> emb((size_t)c.dim);
        read_embedding(ck, ids[(size_t)p], emb.data());
        const dptr x = a.eng->mtp()->draft(p, ids[(size_t)p], emb.data()), y = b.eng->mtp()->draft(p, ids[(size_t)p], emb.data());
        if (!x || !y) { check(false, "%s: no draft at %d", name, p); return; }
        if (window >= T + 40) worst = std::max(worst, rel(get(x, (size_t)c.dim), get(y, (size_t)c.dim)));
        a.eng->step(ids[(size_t)p], false);
        b.eng->step(ids[(size_t)p], false);
    }
    slides = (int)b.eng->mtp()->st.slides;
    if (window >= T + 40) check(worst < 1e-4 && rows == T - 1, "%s: %d tokens ingested: %d pairs; 40 drafts against those after token steps: largest relative difference %.1e", name, T - first, rows, worst);
    else check(rows <= window && slides > 0, "%s: %d tokens, a window of %d pairs: %d kept by the ingestion, %d by steps (moved %d times)", name, T, window, rows, b.eng->mtp()->rows(), slides);
}

static void test_loop(const Checkpoint& ck, const char* name, int T) {
    const size_t V = (size_t)ck.cfg.vocab;
    SamplerParams sp;
    sp.min_p = 0.2f;
    sp.seed = 9;
    auto fed_other = [](int k) { return k % 97 == 50; };                 // the caller feeds another token than the one drawn
    std::vector<int> drawn, seq{1};                                       // seq[p]: the token at position p
    std::vector<f32> last;
    u64 rng[4];
    Rig a(ck, T + 40, true);
    Engine& e = *a.eng;
    f32 delta = 0;
    {
        Sampler s(sp);
        if (!s.cand_delta(&delta)) die("no candidates");
        int tok = 1;
        for (int k = 0; k < T; k++) {
            const LogitCands* c = e.step_cands(tok, delta);
            int t = c ? s.sample_cands(c->id, c->val, c->n, c->max) : -1;
            if (t < 0) t = s.sample(e.fetch_logits(), (int)V);
            drawn.push_back(t);
            tok = fed_other(k) ? (t + 3) % (int)V : t;
            seq.push_back(tok);
        }
        const f32* l = e.step(tok, true);
        last.assign(l, l + V);
        memcpy(rng, s.rng().s, sizeof rng);
    }
    for (int mode = 0; mode < 7; mode++) {                              // 6: the context takes the head's VRAM in the middle of the text
        MtpSpec m;
        m.on = true;
        // the token right at every position but each 3rd / 1st / none; the head's guesses: as in use, all of them, disturbed
        if (mode == 6) { m.always = true; m.gate = 0; }
        const int wrong = mode == 0 ? 0 : mode == 1 ? 3 : 1;
        if (mode < 3) m.oracle = [&, wrong](int p) { const int t = p < (int)seq.size() ? seq[(size_t)p] : 0; return wrong && p % wrong == 0 ? (t + 1) % (int)V : t; };
        if (mode == 4) { m.always = true; m.gate = 0; }
        if (mode == 5) m.fault = 2;
        e.reset();
        e.reset_stats();
        Sampler s(sp);
        Rnd r(mode + 40);
        int bad = 0, settles = 0, tok = 1;
        {
            DraftGen g(e, s, delta, -1, DraftFault(), m, nullptr, false);
            for (int k = 0; k < T; k++) {
                if (mode == 6 && k == T / 2) {
                    g.settle();
                    while (e.mtp_ready() && e.handover((size_t)1 << 40)) {}
                    bad += e.mtp_ready() || e.slab_slots() != 0;
                }
                const int budget = r() % 5 == 0 ? 1 + (int)(r() % 3) : T - k;
                const int t = g.next(tok, budget);
                bad += t != drawn[(size_t)k];
                tok = seq[(size_t)k + 1];
                if (r() % 11 == 0) { g.settle(); settles++; bad += e.pos() != k + 1 || e.pair_open(); }
            }
        }
        const EngineStats::SpecStats& st = e.stats().spec;
        const u64 kept = st.n_kept(), dropped = st.n_dropped();
        const bool rs = !memcmp(rng, s.rng().s, sizeof rng), fin = !memcmp(e.step(tok, true), last.data(), V * 4);
        const char* const what[7] = {"all guesses right", "one in three wrong", "all wrong", "the head, automatic", "the head, all of them", "the head, disturbed", "the head, given up half-way"};
        check(!bad && rs && fin, "%s: loop of %d tokens, %s: %d wrong tokens, random state %s, final logits %s; %llu second tokens kept, %llu taken back, %d times settled, %llu pauses", name, T,
              what[mode], bad, rs ? "same" : "DIFFERS", fin ? "same" : "DIFFER", (unsigned long long)kept, (unsigned long long)dropped, settles, (unsigned long long)st.pauses);
    }
}

// the automatic part alone, fed with invented times: a text on which the guesses lose, then one on which they win
// a card that is nearly full: the engine starts without the head and says why
static void test_no_room(const Checkpoint& ck, const char* name) {
    Rig a(ck, 64, true, 64, (size_t)1 << 40);
    check(!a.eng->mtp_ready() && a.eng->mtp_status().find("not enough VRAM") == 0 && a.eng->step(1, true), "%s: no room for the head: %s", name, a.eng->mtp_status().c_str());
}

static void test_policy() {
    MtpPolicy p;
    int asked[2] = {0, 0}, ran[2] = {0, 0}, back = -1;
    const int n = 6000;
    for (int phase = 0; phase < 2; phase++)
        for (int i = 0; i < n; i++) {
            const bool right = phase == 1 ? i % 10 != 0 : i % 4 == 0;
            p.single(13.0);
            if (!p.ask()) continue;
            asked[phase]++;
            p.guess_ms(0.55);
            const double g = p.gain(0.7f);
            p.guessed(g > 0 ? g : 0.0);
            if (g > 0) { ran[phase]++; if (phase == 1 && back < 0) back = i; if (right) p.kept(19.0); else p.dropped(19.5); }
            p.seen(0.7f, right);
        }
    check(asked[0] < n / 5 && ran[0] < 100 && asked[1] > n / 2 && ran[1] > n / 2 && back >= 0 && back < 2400,
          "automatic: %d tokens with 25%% right guesses: %d guesses, %d run; then with 90%% right: back after %d tokens, %d guesses, %d run, %llu pauses in all", n, asked[0], ran[0], back,
          asked[1], ran[1], (unsigned long long)p.pauses());
    // the steps with one token load more than those a guess would replace (temperature 0): seen in their loads
    MtpPolicy q;
    int with = 0;
    for (int i = 0; i < 3000; i++) {
        if (!q.ask()) { q.single(13.0, 6.0); continue; }
        q.guess_ms(0.5);
        const double g = i % 3 ? q.gain(0.7f) : 0.0;
        q.guessed(g > 0 ? g : 0.0);
        if (g > 0) { with++; if (i & 1) q.kept(19.2, 6.0); else q.dropped(20.2, 6.0); q.seen(0.7f, i & 1); }
        else q.single(15.4, 10.0);
    }
    check(with < 900 && q.one() < 14.0, "automatic: dear steps with one token: %d of 3000 guesses run, %llu pauses, a step where a guess runs %.2f ms", with, (unsigned long long)q.pauses(), q.one());
    // every guess runs (temperature 0 on an easy text): one step in 9, then in 33, still takes one token, and its time is learned
    MtpPolicy s;
    int singles = 0;
    for (int i = 0; i < 1000; i++) { if (s.single_due()) { s.single(11.0); singles++; } else s.kept(16.0); }
    check(singles > 25 && singles < 45 && std::fabs(s.one() - 11.0) < 0.2, "automatic: guesses that always run: %d of 1000 steps with one token, which takes %.2f ms", singles, s.one());
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const char* root_e = getenv("NC_ROOT");
    const char* py_e = getenv("NC_PY");
    if (!root_e || !py_e) die("NC_ROOT / NC_PY are not set (dot-source env.ps1)");
    const std::string root = root_e, py = py_e;
    gpu::init();
    test_policy();
    test_q2(64, 160, 5);
    test_q2(1536, 2048, 3);
    for (int topk : {2048, 8}) {
        const std::string dir = root + strf("\\build\\tmd_%d", topk);
        if (system(("\"\"" + py + "\" \"" + root + "\\ref\\make_tiny.py\" \"" + dir + strf("\" --seed 21 --topk %d > NUL\"", topk)).c_str())) die("make_tiny.py failed");
        const char* name = topk == 8 ? "topk 8" : "topk 2048";
        const Checkpoint ck = Checkpoint::open(dir);
        printf("%s: dim %d, %d experts, vocabulary %d\n", name, ck.cfg.dim, ck.cfg.n_experts, ck.cfg.vocab);
        test_block(ck, name, true, ck.cfg.n_experts, 60);
        test_block(ck, name, false, ck.cfg.n_experts / 2, 60);
        test_engine(ck, name, dir, topk == 8 ? 200 : 600);
        test_loop(ck, name, topk == 8 ? 300 : 2100);
        test_no_room(ck, name);
        test_ingest(ck, name, 300, 32768);
        test_ingest(ck, name, 300, 64);
    }
    gpu::sync();
    printf("%d checks, %d failed\nALL: %s\n", g_checks, g_fails, g_fails ? "FAIL" : "PASS");
    return g_fails ? 1 : 0;
}
