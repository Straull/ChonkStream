// t_prefill.cpp — tests of the layer-major ingestion engine (src/prefill) on tiny synthetic checkpoints
// (ref/make_tiny.py; well under 500 MB of VRAM and 1 GB of RAM: no GPU lock needed). Inputs: & tests\make_inputs.ps1.
//
//   T1  every intermediate of every block and token against the token ENGINE's trace (snapshot Engine + DirectProvider,
//       stepped token by token), routed ids exact, sparse selections exact, final logits; prompts of 1, 2, 3, 33, 300
//       tokens; dense (ta, idx_topk 2048) and sparse (tk, idx_topk 8) models; segment / micro-batch / chunk varied.
//   T1s a token-by-token path over the SAME weights and core API (Stepper: mv, gdp_step, attn_step, residual as
//       Engine::step, experts through pexp with T = 1) checked against the Engine, then the final STATES (GDP S and conv
//       history, attention caches) of the pass against the stepper's: within an fp32 bound.
//   T3  invariance, BIT-EXACT: segments 1/2/3/7/mixed/n, micro-batches 1/2/5/64, pexp chunks 1/3/n: h of every row and
//       every byte of the final state identical.
//       The same when only some rows are wanted (the last block then computes only its mixer's state for the micro-batches
//       before them), for submissions of 1, 2 and 3 micro-batches and experts on two streams.
//   T4  packed-12 decode-once == plain BF16, bit-exact (packing threshold lowered to 0).
//   T5  continuation: pass(n) then steps(k) vs steps(n + k); steps(n) then pass(k) vs steps(n + k); a pass whose
//       caches/states start non-empty (pos0 > 0) is also part of T3 (segments).
//   T6  FP8 caches: pass vs Engine (fp8), loose.
//   T7  negative controls (faults) must FAIL the comparison at the stated block; fault 20 must die (child process).
//   U4  ExpertReader vs Checkpoint::read_bytes on random needed sets (bytes identical, coalescing, back-pressure).
//   U5  route_follow on synthetic logits.
// added (adversarial tests of the first schedule; each kills a mutant that the tests above let through, or covers
// a case they did not):
//   T10 pass == PER-TOKEN KERNELS, BIT FOR BIT: the same tokens through pf_step's TokenPath with the pass's products
//       (GEMM, M = 1) and the pass's residual arities, but gdp_step / attn_step / streams_init / residual / rmsnorm per
//       token: h of every row and every state byte (GDP S + conv history, cache rows) identical, fp32 AND FP8 caches,
//       dense and sparse models; and a 2,100-token run on the dense model that crosses its idx_topk = 2,048.
//   T11 continuation over 50 tokens: pass(n) + 50 token steps with the ENGINE's kernels (mv, fused reads) against the
//       Engine's own logits of rows n..n+49; bit-exact against the GEMM token path; negative control (one prompt token
//       changed).
//   T12 edges: a segment / request boundary exactly at idx_topk and idx_topk + 1, micro-batches of 1 and of prime
//       sizes, routing forced to the smallest (top_k) and the largest (all experts) needed set of a block: bit-exact.
//   T4b packed-12 decode-once with SEVERAL segments (the decode buffer is reused by every block and segment).
//   T14 session: pass(n) -> session_save -> session_load into fresh cores -> same state bytes; continuation bit-exact.
//   U7  the VRAM reserve: a run whose buffers do not fit above the reserve dies with a message (child process).
// [gemm order] added:
//   T18 Options::gemm_order = mv: pass == TokenPath with gpu::mv products (the token engine's mat-vec) and pass
//       arities, BIT FOR BIT (h + every state byte; fp32 / FP8 caches; dense / sparse); the seq pass is not (control);
//       invariance to segment / micro / chunk / schedule / request split under mv; packed-12 matrices read packed
//       (row ranges). t_prefill --only-t18 runs only this block.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#define PSAPI_VERSION 2
#include <windows.h>
#include <psapi.h>

#include <algorithm>
#include <map>
#include <random>
#include <set>

#include "../model/direct.h"
#include "../model/engine.h"
#include "../prefill/pf_check.h"
#include "../prefill/pf_io.h"
#include "../prefill/pf_load.h"
#include "../prefill/pf_step.h"
#include "../model/session.h"

using namespace nc;
using namespace nc::prefill;
using gpu::dptr;

static int g_fail = 0, g_pass = 0;
static bool g_only18 = false;        // --only-t18: only the gemm-order block T18 (both tiny models)
static void check(bool ok, const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    printf("  [%s] ", ok ? "PASS" : "FAIL");
    vprintf(fmt, ap);
    printf("\n");
    va_end(ap);
    (ok ? g_pass : g_fail)++;
}

static std::string g_root, g_exe;

// ------------------------------------------------------------------------------------------------ engine reference
struct EngRef {
    std::map<std::string, std::vector<std::vector<f32>>> f;   // key -> per token
    std::map<std::string, std::vector<std::vector<int>>> i;
};
static EngRef engine_trace(const Checkpoint& ck, const std::vector<int>& ids, bool fp8) {
    EngineOptions eo;
    eo.trace = true;
    eo.verbose = false;
    eo.vram_slots = 0;
    eo.max_ctx = (int)ids.size() + 8;
    eo.kv_fp8 = fp8;
    eo.iq_fp8 = fp8;
    Engine eng(ck, eo);
    DirectProvider p(ck, DirectOptions());
    eng.set_provider(&p);
    EngRef r;
    for (size_t t = 0; t < ids.size(); t++) {
        eng.step(ids[t], true);
        const Trace& tr = eng.trace();
        for (auto& kv : tr.f) { auto& v = r.f[kv.first]; v.resize(ids.size()); v[t] = kv.second; }
        for (auto& kv : tr.i) { auto& v = r.i[kv.first]; v.resize(ids.size()); v[t] = kv.second; }
    }
    eng.set_provider(nullptr);
    return r;
}

// ------------------------------------------------------------------------------------------------ token path over ModelRef
// Engine::step's sequence (engine.cpp 579-786) with the model's own Mats and the given cores; experts by pexp (T = 1).
struct Stepper {
    const Checkpoint& ck;
    const ModelConfig& c;
    ModelRef M;
    const Model& model;
    gpu::PexpBank* bank = nullptr;
    dptr emb, S, x, xs, f, u, u2, h, gd, z, zn, routed, ftmp, qkvg, db, y, qkv, ikw, iq, xn, o, logits;
    int pos = 0;
    Stepper(const Checkpoint& ck_, const Model& m, const ModelRef& r) : ck(ck_), c(ck_.cfg), M(r), model(m) {
        const int H = c.dim;
        auto fl = [](size_t n) { return gpu::alloc_n<f32>(std::max<size_t>(n, 64)); };
        emb = fl(H); S = fl(3 * H); x = fl(H); xs = fl(H); f = fl(H); u = fl(H); u2 = fl(H); h = fl(H);
        gd = fl((size_t)c.n_experts + c.latent); z = fl(c.latent); zn = fl(c.latent); routed = fl(H);
        ftmp = fl((size_t)std::max(c.ffn_hidden, c.shared_hidden));
        qkvg = fl((size_t)c.gdp_channels() + c.gdp_odim()); db = fl((size_t)c.gdp_heads * (1 + c.gdp_r)); y = fl(c.gdp_odim());
        qkv = fl((size_t)c.att_qdim() + 2 * c.att_head_dim); ikw = fl((size_t)c.idx_dim + c.idx_heads); iq = fl(c.idx_qdim()); xn = fl(H); o = fl(c.att_qdim());
        logits = fl(c.vocab);
        bank = gpu::pexp_create_dims(c.latent, c.exp_hidden, c.n_moe * c.n_experts, c.top_k);
        std::vector<u8> rec(expert_bytes(c));
        for (int mo = 0; mo < c.n_moe; mo++) {
            std::vector<ExpertLoc> L = expert_locs(ck, mo);
            for (int e = 0; e < c.n_experts; e++) {
                ck.read_bytes(L[(size_t)e].shard, L[(size_t)e].offset, rec.size(), rec.data());
                gpu::pexp_stage(bank, mo * c.n_experts + e, rec.data());
                gpu::pexp_stage_wait(bank, mo * c.n_experts + e);
            }
        }
    }
    ~Stepper() {
        gpu::sync();
        gpu::pexp_free(bank);
        for (dptr p : {emb, S, x, xs, f, u, u2, h, gd, z, zn, routed, ftmp, qkvg, db, y, qkv, ikw, iq, xn, o, logits}) gpu::release(p);
    }
    int next_reads(int b, gpu::Read* rd) {
        const int nb = (int)M.blk.size();
        if (b + 1 < nb) {
            const BlockRef& n = M.blk[(size_t)b + 1];
            memcpy(rd[0].r, n.c_mix.r, sizeof rd[0].r); rd[0].gain = n.g_mix; rd[0].out = x;
            if (n.spec.ffn != 'E') return 1;
            memcpy(rd[1].r, n.r_sc, sizeof rd[1].r); rd[1].gain = n.g_sc; rd[1].out = xs;
            return 2;
        }
        memcpy(rd[0].r, M.r_out, sizeof rd[0].r); rd[0].gain = M.g_out; rd[0].out = h;
        return 1;
    }
    // one token; returns h (host)
    std::vector<f32> step(int token) {
        const int H = c.dim, E = c.n_experts, K = c.top_k, L = c.latent;
        const f32 eps = c.norm_eps;
        std::vector<f32> he((size_t)H);
        read_embedding(ck, token, he.data());
        gpu::upload(emb, he.data(), (size_t)H * 4);
        gpu::streams_init(S, emb, 1, H);
        gpu::Read rd[2];
        int nr = next_reads(-1, rd);
        gpu::residual(S, 1, H, 0, 0, nullptr, nullptr, rd, nr, eps);
        for (size_t b = 0; b < M.blk.size(); b++) {
            const BlockRef& k = M.blk[b];
            if (k.spec.ffn == 'E') {
                gpu::mv(k.gate_down, xs, gd, 1);
                std::vector<f32> hg((size_t)E + L);
                gpu::download(hg.data(), gd, hg.size() * 4);
                int ids[64];
                f32 w[64];
                route_topk(hg.data(), k.rbias && !k.rbias->empty() ? k.rbias->data() : nullptr, E, K, c.routed_scale, c.bias_in_score_space, ids, w);
                std::vector<gpu::PexpGroup> g((size_t)K);
                static const i32 zero = 0;
                std::vector<i32> rank((size_t)K);
                for (int j = 0; j < K; j++) {
                    rank[(size_t)j] = j;
                    g[(size_t)j].slot = k.spec.moe_ord * E + ids[j]; g[(size_t)j].n = 1; g[(size_t)j].tok = &zero; g[(size_t)j].w = &w[j]; g[(size_t)j].rank = &rank[(size_t)j];
                }
                gpu::pexp_run(bank, gd + (dptr)E * 4, z, 1, g.data(), K, c.act_clamp, false);
            }
            if (k.spec.mixer == 'M') {
                gpu::mv(k.wqkvg, x, qkvg, 1); gpu::mv(k.wdb, x, db, 1); gpu::gdp_step(k.gdp, qkvg, db, y, 1); gpu::mv(k.wo, y, u, 1);
            } else {
                gpu::mv(k.wqkv, x, qkv, 1); gpu::mv(k.idx_wkw, x, ikw, 1);
                const bool sparse = pos + 1 > c.idx_topk;
                if (sparse) { gpu::layernorm(x, gpu::attn_qn_w(k.att), gpu::attn_qn_b(k.att), xn, 1, H, c.idx_eps); gpu::mv(k.idx_wq, xn, iq, 1); }
                gpu::attn_step(k.att, qkv, ikw, sparse ? iq : 0, o, 1, pos);
                gpu::mv(k.wo, o, u, 1);
            }
            if (k.spec.ffn == 0) {
                nr = next_reads((int)b, rd);
                gpu::residual(S, 1, H, u, 0, k.c_mix.w, k.c_mix.rho, rd, nr, eps);
            } else {
                gpu::Read rf;
                memcpy(rf.r, k.c_ffn.r, sizeof rf.r); rf.gain = k.g_ffn; rf.out = f;
                gpu::residual(S, 1, H, u, 0, k.c_mix.w, k.c_mix.rho, &rf, 1, eps);
                nr = next_reads((int)b, rd);
                if (k.spec.ffn == '-') {
                    gpu::ffn(k.w1, k.w2, f, ftmp, u2, 1, c.act_clamp);
                    gpu::residual(S, 1, H, u2, 0, k.c_ffn.w, k.c_ffn.rho, rd, nr, eps);
                } else {
                    gpu::ffn(k.sw1, k.sw2, f, ftmp, u2, 1, c.act_clamp);
                    gpu::rmsnorm(z, k.lnorm, zn, 1, L, eps);
                    gpu::mv(k.up, zn, routed, 1);
                    gpu::residual(S, 1, H, routed, u2, k.c_ffn.w, k.c_ffn.rho, rd, nr, eps);
                }
            }
        }
        pos++;
        return gpu::download_vec<f32>(h, (size_t)H);
    }
};

// ------------------------------------------------------------------------------------------------ helpers
static std::vector<f32> head_logits(const Model& m, const f32* hrow, int H, int V) {
    dptr dh = gpu::alloc((size_t)H * 4), dl = gpu::alloc((size_t)V * 4);
    gpu::upload(dh, hrow, (size_t)H * 4);
    gpu::mv(m.head(), dh, dl, 1);
    std::vector<f32> r = gpu::download_vec<f32>(dl, (size_t)V);
    gpu::release(dh); gpu::release(dl);
    return r;
}
static double arr_err(const f32* a, const f32* b, size_t n) {
    double md = 0, mb = 0;
    for (size_t i = 0; i < n; i++) { md = std::max(md, std::fabs((double)a[i] - b[i])); mb = std::max(mb, std::fabs((double)b[i])); }
    return mb > 0 ? md / mb : md;
}
// raw state bytes of a core set: GDP S|hist then attention rows (attn_export, every array)
static std::vector<u8> state_bytes(const Model& m, const CoreSet& cs) {
    gpu::sync();
    std::vector<u8> out;
    for (gpu::GdpCore* g : m.gdp_list(cs)) {
        const gpu::GdpDims& d = gpu::gdp_dims(g);
        std::vector<f32> s = gpu::download_vec<f32>(gpu::gdp_S(g), (size_t)d.heads * d.dv * d.dk);
        std::vector<f32> h = gpu::download_vec<f32>(gpu::gdp_hist(g), (size_t)d.channels() * (d.conv - 1));
        out.insert(out.end(), (u8*)s.data(), (u8*)(s.data() + s.size()));
        out.insert(out.end(), (u8*)h.data(), (u8*)(h.data() + h.size()));
    }
    for (gpu::AttCore* a : m.att_list(cs)) {
        const gpu::AttCacheLayout lay = gpu::attn_cache_layout(a);
        const int rows = gpu::attn_len(a);
        std::vector<std::vector<u8>> arr((size_t)lay.n_arrays);
        void* dst[3] = {nullptr, nullptr, nullptr};
        for (int x = 0; x < lay.n_arrays; x++) { arr[(size_t)x].resize((size_t)rows * lay.stride[x] + 1); dst[x] = arr[(size_t)x].data(); }
        if (rows) gpu::attn_export(a, 0, rows, dst);
        out.insert(out.end(), (u8*)&rows, (u8*)&rows + 4);
        for (auto& v : arr) out.insert(out.end(), v.begin(), v.end() - 1);
    }
    return out;
}
// fp32 view of the state for a relative comparison (fp32 caches): max |a-b| / max |b| per GDP core / cache array
static double state_rel_err(const Model& m, const CoreSet& a, const CoreSet& b) {
    double worst = 0;
    auto cmpv = [&](const std::vector<f32>& x, const std::vector<f32>& y) { worst = std::max(worst, arr_err(x.data(), y.data(), x.size())); };
    std::vector<gpu::GdpCore*> ga = m.gdp_list(a), gb = m.gdp_list(b);
    for (size_t i = 0; i < ga.size(); i++) {
        const gpu::GdpDims& d = gpu::gdp_dims(ga[i]);
        const size_t ns = (size_t)d.heads * d.dv * d.dk, nh = (size_t)d.channels() * (d.conv - 1);
        cmpv(gpu::download_vec<f32>(gpu::gdp_S(ga[i]), ns), gpu::download_vec<f32>(gpu::gdp_S(gb[i]), ns));
        cmpv(gpu::download_vec<f32>(gpu::gdp_hist(ga[i]), nh), gpu::download_vec<f32>(gpu::gdp_hist(gb[i]), nh));
    }
    std::vector<gpu::AttCore*> aa = m.att_list(a), ab = m.att_list(b);
    for (size_t i = 0; i < aa.size(); i++) {
        if (gpu::attn_len(aa[i]) != gpu::attn_len(ab[i])) return INFINITY;
        const gpu::AttCacheLayout lay = gpu::attn_cache_layout(aa[i]);
        if (lay.fp8) continue;
        const int rows = gpu::attn_len(aa[i]);
        if (!rows) continue;
        std::vector<std::vector<f32>> x(3), y(3);
        void* dx[3]; void* dy[3];
        for (int q = 0; q < 3; q++) { x[(size_t)q].resize((size_t)rows * lay.stride[q] / 4); y[(size_t)q].resize(x[(size_t)q].size()); dx[q] = x[(size_t)q].data(); dy[q] = y[(size_t)q].data(); }
        gpu::attn_export(aa[i], 0, rows, dx);
        gpu::attn_export(ab[i], 0, rows, dy);
        for (int q = 0; q < 3; q++) cmpv(x[(size_t)q], y[(size_t)q]);
    }
    return worst;
}
static std::vector<int> rand_ids(int n, int vocab, u32 seed) {
    std::mt19937 g(seed);
    std::vector<int> v((size_t)n);
    for (int& x : v) x = (int)(g() % (u32)vocab);
    return v;
}
struct PassOut { std::vector<f32> h; Stats st; };
// one pass over ids (pos0 = attn_len of the cores) with all rows' h
static PassOut run_pass(const Checkpoint& ck, const ModelRef& r, const Options& o, const std::vector<int>& ids, int pos0 = 0, Checker* chk = nullptr,
                        std::function<void(int, int, int, const i32*)> on_sel = nullptr) {
    Prefill pf(ck, r, nullptr, o);
    PassOut out;
    const int n = (int)ids.size(), H = r.cfg->dim;
    std::vector<int> rows((size_t)n);
    for (int i = 0; i < n; i++) rows[(size_t)i] = i;
    out.h.resize((size_t)n * H);
    Request rq;
    rq.ids = ids.data(); rq.n = n; rq.pos0 = pos0;
    rq.h_rows = rows.data(); rq.n_h = n; rq.h_out = out.h.data();
    if (chk) {
        rq.capture = [chk, pos0](const char* key, int block, int t0, int nt, dptr src, int cols, int ld) { chk->capture(key, block, pos0 + t0, nt, src, cols, ld); };
        rq.route_hook = [chk, pos0](int block, int t, const f32* lg, int* id, f32* w) { chk->route_hook(block, pos0 + t, lg, id, w); };
    }
    if (on_sel) rq.on_select = on_sel;
    pf.run(rq, &out.st);
    if (!out.st.no_room.empty()) die("%s", out.st.no_room.c_str());
    return out;
}
static Checker make_engine_checker(const ModelRef& r, const EngRef& ref, double tol) {
    CheckConfig cc;
    cc.tol = tol;
    cc.quiet = true;
    cc.follow = false;      // tiny keys are far apart: any routing difference is a failure
    return Checker(
        r,
        [&ref](const std::string& key, int t, std::vector<f32>& out) {
            auto it = ref.f.find(key);
            if (it == ref.f.end() || t < 0 || t >= (int)it->second.size() || it->second[(size_t)t].empty()) return false;
            out = it->second[(size_t)t];
            return true;
        },
        [&ref](const std::string& key, int t, std::vector<int>& out) {
            auto it = ref.i.find(key);
            if (it == ref.i.end() || t < 0 || t >= (int)it->second.size() || it->second[(size_t)t].empty()) return false;
            out = it->second[(size_t)t];
            return true;
        },
        cc, stdout);
}

// ------------------------------------------------------------------------------------------------ tests
static void test_route_follow() {
    printf("U5 route_follow (synthetic logits):\n");
    const int E = 16, K = 4;
    std::vector<f32> lg((size_t)E);
    for (int e = 0; e < E; e++) lg[(size_t)e] = -2.0f + 0.25f * e;
    int ids[K]; f32 w[K];
    route_topk(lg.data(), nullptr, E, K, 2.5f, true, ids, w);      // 15 14 13 12
    // near-tie: the reference took 11 instead of 12, and our key of 11 is within 1e-6 of 12's
    std::vector<f32> lg2 = lg;
    lg2[11] = lg2[12] - 3e-6f;
    route_topk(lg2.data(), nullptr, E, K, 2.5f, true, ids, w);
    int ref[K] = {15, 14, 13, 11};
    double gap = 0;
    int r = route_follow(lg2.data(), nullptr, E, K, 2.5f, true, ref, ids, w, 2e-5f, &gap);
    f32 s = 0, ew[K];
    for (int j = 0; j < K; j++) { ew[j] = sigmoidf(lg2[(size_t)ref[j]]); s = s + ew[j]; }
    bool wok = true;
    for (int j = 0; j < K; j++) wok = wok && w[j] == (ew[j] / s) * 2.5f && ids[j] == ref[j];
    check(r == 1 && gap < 2e-6 && wok, "near-tie (gap %.2e) followed, ids and weights = route_topk's formula on the reference ids", gap);
    route_topk(lg.data(), nullptr, E, K, 2.5f, true, ids, w);
    int ref2[K] = {15, 14, 13, 3};
    r = route_follow(lg.data(), nullptr, E, K, 2.5f, true, ref2, ids, w, 2e-5f, &gap);
    check(r == 3 && ids[3] == 12, "a real difference (gap %.2e) is a mismatch and is NOT followed", gap);
    int ref3[K] = {14, 15, 13, 12};
    route_topk(lg.data(), nullptr, E, K, 2.5f, true, ids, w);
    r = route_follow(lg.data(), nullptr, E, K, 2.5f, true, ref3, ids, w, 1.0f, &gap);
    check(r == 2, "order-only difference classified as such");
}

static void test_reader(const Checkpoint& ck) {
    printf("U4 ExpertReader (unbuffered, coalesced) vs Checkpoint::read_bytes:\n");
    const ModelConfig& c = ck.cfg;
    const size_t rec = expert_bytes(c);
    std::mt19937 g(5);
    int bad = 0, sets = 0;
    u64 reqs = 0, recs = 0;
    for (int run_records : {1, 3, 8})
        for (int bufs : {1, 2, 5}) {
            ExpertReader rd(ck, rec, bufs, run_records, 2);
            for (int mo = 0; mo <= c.n_moe; mo++) {          // n_moe = the MTP bank
                std::vector<ExpertLoc> L = expert_locs(ck, mo);
                for (int trial = 0; trial < 4; trial++) {
                    std::vector<int> need;
                    if (trial == 0) for (int e = 0; e < c.n_experts; e++) need.push_back(e);
                    else if (trial == 1) need = {(int)(g() % (u32)c.n_experts)};
                    else for (int e = 0; e < c.n_experts; e++) if (g() % 3 == 0) need.push_back(e);
                    std::shuffle(need.begin(), need.end(), g);
                    std::map<int, std::vector<u8>> got;
                    std::set<int> pending;
                    rd.begin(mo, need);
                    rd.drain([&](int e, const u8* p) { got[e].assign(p, p + rec); pending.insert(e); }, [&](int e) { return true; });
                    std::vector<u8> ref(rec);
                    for (int e : need) {
                        ck.read_bytes(L[(size_t)e].shard, L[(size_t)e].offset, rec, ref.data());
                        if (!got.count(e) || got[e] != ref) bad++;
                    }
                    if (got.size() != need.size()) bad++;
                    sets++;
                }
            }
            reqs += rd.stats().requests;
            recs += rd.stats().records;
        }
    check(bad == 0, "%d sets (all / one / random, trunk and MTP banks, 1-8 records per request, 1-5 buffers): every record byte-identical; %llu records in %llu requests",
          sets, (unsigned long long)recs, (unsigned long long)reqs);
    {   // destroyed with reads in flight
        ExpertReader rd(ck, rec, 4, 2, 4);
        std::vector<int> all;
        for (int e = 0; e < c.n_experts; e++) all.push_back(e);
        rd.begin(0, all);
        rd.service([](int, const u8*) {}, [](int) { return false; });
    }
    check(true, "reader destroyed with requests in flight (no crash)");
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    char buf[MAX_PATH];
    GetModuleFileNameA(nullptr, buf, MAX_PATH);
    g_exe = buf;
    const char* root = getenv("NC_ROOT");
    if (!root) die("NC_ROOT not set (dot-source env.ps1)");
    g_root = root;
    const std::string ta = g_root + "\\build\\pf\\tiny\\ta", tk = g_root + "\\build\\pf\\tiny\\tk";
    if (argc >= 2 && !strcmp(argv[1], "--child-stale")) {            // U6 child: fault 20 must die naming the slot
        Checkpoint ck = Checkpoint::open(ta);
        LoadOptions lo; lo.verbose = false; lo.max_ctx = 64;
        Model m(ck, lo);
        Options o; o.fault = 20; o.fault_block = 6;                   // tiny: blocks 4 and 6 are MoE (4 ME, 6 M- ... see pattern)
        o.schedule = argc >= 3 ? atoi(argv[2]) : 1; o.bank_sets = 1;   // both schedules; 1 set: the stale slot holds ANOTHER block's record
        for (size_t b = 0; b < m.ref().blk.size(); b++) if (m.ref().blk[b].spec.ffn == 'E') o.fault_block = (int)b;
        run_pass(ck, m.ref(), o, rand_ids(40, ck.cfg.vocab, 9));
        printf("child: no death\n");
        return 0;
    }
    if (argc >= 5 && !strcmp(argv[1], "--child-ioerr")) {            // U8 child: a read error / a short read must die with a message
        Checkpoint ck = Checkpoint::open(ta);
        LoadOptions lo; lo.verbose = false; lo.max_ctx = 64;
        Model m(ck, lo);
        Options o;
        o.schedule = atoi(argv[2]); o.io_buffers = 2; o.io_run_records = 1; o.io_inflight = 2;
        if (atoi(argv[3]) == 0) o.io_dbg_fail_request = atoi(argv[4]); else o.io_dbg_short_request = atoi(argv[4]);
        PassOut po = run_pass(ck, m.ref(), o, rand_ids(40, ck.cfg.vocab, 9));
        printf("child: no death (%llu requests)\n", (unsigned long long)po.st.read_requests);
        return 0;
    }
    if (argc >= 2 && !strcmp(argv[1], "--child-reserve")) {          // U7 child: buffers that do not fit above the reserve must die
        Checkpoint ck = Checkpoint::open(ta);
        LoadOptions lo; lo.verbose = false; lo.max_ctx = 64;
        Model m(ck, lo);
        Options o;
        o.vram_reserve = gpu::mem_free() - ((size_t)(argc >= 3 ? atoi(argv[2]) : 0) << 10);     // free VRAM minus argv[2] KB
        PassOut po = run_pass(ck, m.ref(), o, rand_ids(40, ck.cfg.vocab, 9));
        printf("child: no death; smallest free VRAM %.1f MB, reserve %.1f MB\n", po.st.vram_min_free / 1048576.0, o.vram_reserve / 1048576.0);
        return 0;
    }
    gpu::init();
    g_only18 = argc >= 2 && !strcmp(argv[1], "--only-t18");
    if (!g_only18) test_route_follow();

    for (int variant = 0; variant < 2; variant++) {
        const std::string dir = variant ? tk : ta;
        Checkpoint ck = Checkpoint::open(dir);
        const ModelConfig& c = ck.cfg;
        printf("\n==== %s (%s, idx_topk %d, %d blocks, %d MoE)\n", dir.c_str(), variant ? "sparse" : "dense", c.idx_topk, c.n_blocks, c.n_moe);
        if (variant == 0 && !g_only18) test_reader(ck);
        LoadOptions lo; lo.verbose = false; lo.max_ctx = 512;
        Model m(ck, lo);
        m.load_head();
        const ModelRef& R = m.ref();
        const CoreSet own = m.cores();
        int moe_blk = -1, gdp_moe_blk = -1, att_blk = -1;
        for (size_t b = 0; b < R.blk.size(); b++) {
            if (R.blk[b].spec.ffn == 'E') { moe_blk = (int)b; if (R.blk[b].spec.mixer == 'M') gdp_moe_blk = (int)b; }
            if (R.blk[b].spec.mixer == '*' && att_blk < 0) att_blk = (int)b;
        }

        // ---- T18 [gemm order] Options::gemm_order = mv: the pass is BIT-IDENTICAL to the per-token path with the
        // token engine's REAL mat-vec kernels (TokenPath products = gpu::mv / gpu::ffn, pass arities); invariance to
        // segment / micro-batch / chunk / request split still holds under the new order; packed-12 matrices (read packed)
        // equal the packed mat-vec. Negative controls: the default (seq) pass is NOT identical to that token path; a
        // token changed in the token path changes the state.
        auto t18 = [&]() {
            printf("T18 [gemm order] pass with gemm_order = mv vs per-token kernels with gpu::mv products (pass arities): BIT-EXACT h and state:\n");
            for (int fp8 = 0; fp8 < 2; fp8++) {
                LoadOptions lx = lo;
                lx.kv_fp8 = lx.iq_fp8 = fp8 != 0;
                Model mx(ck, lx);
                const CoreSet ox = mx.cores();
                CoreSet tx = mx.new_cores();
                for (int n : {1, 2, 9, 10, 70}) {
                    std::vector<int> ids = rand_ids(n, c.vocab, 18000 + n);
                    mx.reset_cores(ox);
                    Options o; o.gemm_order = 1;
                    PassOut po = run_pass(ck, mx.ref(), o, ids);
                    const std::vector<u8> sp = mx.state_bytes(ox);
                    mx.reset_cores(ox);
                    Options os;
                    PassOut ps = run_pass(ck, mx.ref(), os, ids);
                    const std::vector<u8> ss = mx.state_bytes(ox);
                    mx.reset_cores(tx);
                    TokenPathOptions to; to.gemm = false; to.fused_reads = false;
                    std::vector<f32> hs;
                    {
                        TokenPath tp(ck, mx.ref_with(tx), to);
                        for (int t = 0; t < n; t++) { const f32* h = tp.step(ids[(size_t)t]); hs.insert(hs.end(), h, h + c.dim); }
                    }
                    const std::vector<u8> st = mx.state_bytes(tx);
                    const bool same = st == sp && !memcmp(hs.data(), po.h.data(), hs.size() * 4);
                    const bool seq_same = ss == st && !memcmp(hs.data(), ps.h.data(), hs.size() * 4);
                    check(same && !seq_same, "%s caches, n = %d: mv pass == gpu::mv token path (h of every row, %zu state bytes): %s; control: seq pass == token path: %s (h differs by %.1e)",
                          fp8 ? "FP8" : "fp32", n, sp.size(), same ? "identical" : "DIFFERENT", seq_same ? "IDENTICAL (control failed)" : "no", arr_err(ps.h.data(), hs.data(), hs.size()));
                }
                {   // negative control: one token different in the token path -> must differ
                    std::vector<int> ids = rand_ids(20, c.vocab, 18100);
                    mx.reset_cores(ox);
                    Options o; o.gemm_order = 1;
                    run_pass(ck, mx.ref(), o, ids);
                    const std::vector<u8> sp = mx.state_bytes(ox);
                    mx.reset_cores(tx);
                    TokenPathOptions to; to.gemm = false; to.fused_reads = false;
                    {
                        TokenPath tp(ck, mx.ref_with(tx), to);
                        ids[7] = (ids[7] + 1) % c.vocab;
                        for (int t = 0; t < 20; t++) tp.step(ids[(size_t)t]);
                    }
                    check(mx.state_bytes(tx) != sp, "%s caches: negative control (token 7 changed in the token path): state bytes differ", fp8 ? "FP8" : "fp32");
                }
                mx.free_cores(tx);
            }
            {   // invariance under the mv order
                const int n = variant ? 70 : 100;
                std::vector<int> ids = rand_ids(n, c.vocab, 18242);
                m.reset_cores(own);
                Options o0; o0.gemm_order = 1;
                PassOut base = run_pass(ck, R, o0, ids);
                std::vector<u8> sbase = state_bytes(m, own);
                struct Cfg { int seg, micro, chunk, sched; const char* what; };
                const Cfg cfgs[] = {{1, 1, 0, 1, "segments of 1"}, {3, 2, 0, 1, "segments of 3"}, {7, 5, 3, 1, "segments of 7, micro 5, chunk 3"},
                                    {0, 64, 1, 1, "one segment, micro 64, chunk 1"}, {7, 5, 3, 0, "schedule 0, segments of 7, micro 5, chunk 3"},
                                    {-1, 4, 0, 1, "requests 5 + 1 + 1 + rest"}};
                for (const Cfg& g : cfgs) {
                    m.reset_cores(own);
                    Options o; o.gemm_order = 1;
                    o.micro = g.micro; o.pexp_chunk = g.chunk; o.schedule = g.sched;
                    std::vector<f32> h;
                    if (g.seg >= 0) { o.segment = g.seg; h = run_pass(ck, R, o, ids).h; }
                    else {
                        int p = 0;
                        for (int len : {5, 1, 1, n - 7}) {
                            PassOut q = run_pass(ck, R, o, std::vector<int>(ids.begin() + p, ids.begin() + p + len), p);
                            h.insert(h.end(), q.h.begin(), q.h.end());
                            p += len;
                        }
                    }
                    std::vector<u8> s = state_bytes(m, own);
                    check(h.size() == base.h.size() && !memcmp(h.data(), base.h.data(), h.size() * 4) && s == sbase, "mv order, %s: identical (%zu state bytes)", g.what, s.size());
                }
            }
            if (variant == 0) {   // packed-12 matrices under the mv order: == the token path on the same packed matrices (gpu::mv packed kernel)
                const int n = 40;
                std::vector<int> ids = rand_ids(n, c.vocab, 18404);
                const long long old = gpu::linear_tune.p12_min_weights;
                const double old_exc = gpu::linear_tune.p12_max_exc;
                gpu::linear_tune.p12_min_weights = 0;
                gpu::linear_tune.p12_max_exc = 1.0;
                gpu::linear_set_pack12(true);
                Model mp(ck, lo);
                gpu::linear_set_pack12(false);
                gpu::linear_tune.p12_min_weights = old;
                gpu::linear_tune.p12_max_exc = old_exc;
                int packed = 0;
                long long nexc = 0;
                for (const BlockRef& k : mp.ref().blk)
                    for (const gpu::Mat* W : {&k.wqkvg, &k.wdb, &k.wo, &k.wqkv, &k.idx_wq, &k.idx_wkw, &k.w1, &k.w2, &k.gate_down, &k.up, &k.sw1, &k.sw2}) packed += W->w && gpu::mat_is_p12(*W);
                nexc = gpu::p12_stats().exceptions;
                const CoreSet pown = mp.cores();
                Options o; o.gemm_order = 1; o.segment = 7; o.micro = 5;
                PassOut pk = run_pass(ck, mp.ref(), o, ids);
                const std::vector<u8> sp = mp.state_bytes(pown);
                CoreSet tx = mp.new_cores();
                mp.reset_cores(tx);
                TokenPathOptions to; to.gemm = false; to.fused_reads = false;
                std::vector<f32> hs;
                {
                    TokenPath tp(ck, mp.ref_with(tx), to);
                    for (int t = 0; t < n; t++) { const f32* h = tp.step(ids[(size_t)t]); hs.insert(hs.end(), h, h + c.dim); }
                }
                check(packed > 0 && mp.state_bytes(tx) == sp && !memcmp(hs.data(), pk.h.data(), hs.size() * 4),
                      "packed-12 (%d packed matrices, %lld exceptions packed in this process), mv order, segments of 7, micro 5 (row ranges of packed matrices): pass == gpu::mv token path, h and state", packed, nexc);
                mp.free_cores(tx);
            }
        };
        // ---- T19 [gemm order] TokenPathOptions::engine_experts: gpu::mv products + the engine's
        // residual arities + the token engine's own GPU expert kernels (gpu::experts_run) is Engine::step with every pair
        // on the GPU: its h must be BIT-IDENTICAL to the snapshot Engine driven by a DirectProvider with GpuRule::ALL.
        // (This is what shows, on the real model, that an all-GPU token engine and the mv pass differ ONLY by the routed
        // experts: the same token path with pexp experts is bit-identical to the mv pass, T18.) Control: with pexp experts
        // the token path's h is not the engine's.
        auto t19 = [&]() {
            printf("T19 [review, gemm order] token path with the ENGINE's expert kernels (mv products, engine arities) vs the token Engine with all experts on the GPU:\n");
            const int n = 40;
            const std::vector<int> ids = rand_ids(n, c.vocab, 19001);
            std::vector<f32> he;
            unsigned long long cpu_pairs = 1, gpu_pairs = 0;
            {
                EngineOptions eo;
                eo.trace = true; eo.verbose = false; eo.max_ctx = n + 8; eo.kv_fp8 = false; eo.iq_fp8 = false;
                eo.vram_slots = c.n_moe * c.n_experts;
                Engine eng(ck, eo);
                DirectOptions dopt;
                dopt.rule = GpuRule::ALL;
                DirectProvider p(ck, dopt, eng.slab());
                eng.set_provider(&p);
                for (int t = 0; t < n; t++) {
                    eng.step(ids[(size_t)t], true);
                    const std::vector<f32>& h = eng.trace().f.at("h");
                    he.insert(he.end(), h.begin(), h.end());
                }
                eng.set_provider(nullptr);
                cpu_pairs = p.cpu_pairs(); gpu_pairs = p.gpu_pairs();
            }
            LoadOptions lx = lo;
            lx.kv_fp8 = lx.iq_fp8 = false;
            Model mx(ck, lx);
            CoreSet tx = mx.new_cores();
            std::vector<f32> hx[2];
            for (int e = 0; e < 2; e++) {
                mx.reset_cores(tx);
                TokenPathOptions to; to.gemm = false; to.fused_reads = true; to.engine_experts = e == 0;
                TokenPath tp(ck, mx.ref_with(tx), to);
                for (int t = 0; t < n; t++) { const f32* h = tp.step(ids[(size_t)t]); hx[e].insert(hx[e].end(), h, h + c.dim); }
            }
            mx.free_cores(tx);
            const bool same = he.size() == hx[0].size() && !memcmp(he.data(), hx[0].data(), he.size() * 4);
            const bool pexp_same = he.size() == hx[1].size() && !memcmp(he.data(), hx[1].data(), he.size() * 4);
            check(cpu_pairs == 0 && gpu_pairs == (unsigned long long)n * c.n_moe * c.top_k && same,
                  "engine with every pair on the GPU (%llu GPU pairs, %llu CPU pairs) == token path with engine experts, h of %d rows: %s", gpu_pairs, cpu_pairs, n,
                  same ? "identical" : "DIFFERENT");
            check(!pexp_same, "control: token path with pexp experts == engine: %s (h differs by %.1e)", pexp_same ? "IDENTICAL (control failed)" : "no",
                  arr_err(hx[1].data(), he.data(), he.size()));
        };
        if (g_only18) { t18(); t19(); continue; }

        // ---- U9 nothing is left behind by run(): handles (shard files, events), VRAM, pinned / committed host memory
        auto u9 = [&](const char* when) {
            printf("U9 [review B] repeated passes leave no handle, no VRAM and no host memory behind (%s):\n", when);
            const int n = variant ? 70 : 100;
            std::vector<int> ids = rand_ids(n, c.vocab, 1919);
            auto snap = [&](DWORD* hc, size_t* vr, size_t* commit) {
                gpu::sync();
                GetProcessHandleCount(GetCurrentProcess(), hc);
                *vr = gpu::mem_free();
                PROCESS_MEMORY_COUNTERS pmc; memset(&pmc, 0, sizeof pmc); pmc.cb = sizeof pmc;
                GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc);
                *commit = pmc.PagefileUsage;
            };
            // Handles and VRAM must be exactly stable. The commit charge is sampled every 10 passes: the CUDA driver keeps
            // freed pinned / device bookkeeping in pools of its own, so the charge may step up a few times (seen: +50 to
            // +84 MB once), but a leak of the module would grow with EVERY pass: the last 30 passes must add < 8 MB.
            // An external change of the free VRAM (the desktop, another process: seen, -296 MB once during a run) is told
            // from a leak by a second attempt: a leak of the module shows in every attempt.
            const int reps = 64;
            bool ok = false;
            std::string msg, vsteps;
            for (int attempt = 0; attempt < 2 && !ok; attempt++) {
                size_t vprev = gpu::mem_free();
                vsteps = strf(" before: %.1f", vprev / 1048576.0);
                DWORD h0 = 0, h1 = 0; size_t v0 = 0, v1 = 0, cm[8] = {};
                int nc = 0;
                for (int rep = 0; rep < reps; rep++) {
                    m.reset_cores(own);
                    Options o; o.schedule = rep & 1; o.segment = 23; o.micro = 5; o.bank_sets = 1 + (rep >> 1 & 1);
                    o.spec_tokens = 1; o.spec_min_tokens = 1; o.spec_frac = 0.0;
                    run_pass(ck, R, o, ids);
                    if (rep % 10 == 3) { DWORD h = 0; size_t v = 0; snap(&h, &v, &cm[nc++]); if (rep == 3) { h0 = h; v0 = v; } h1 = h; v1 = v; }
                    { gpu::sync(); const size_t v = gpu::mem_free(); if (v != vprev) { vsteps += strf(" pass %d: %.1f", rep, v / 1048576.0); vprev = v; } }
                }
                std::string series;
                for (int q = 0; q < nc; q++) series += strf(" %.1f", cm[q] / 1048576.0);
                const long long dv = (long long)v1 - (long long)v0;
                ok = h1 == h0 && dv >= -((long long)8 << 20) && cm[nc - 1] <= cm[nc - 4] + ((size_t)8 << 20);
                msg = strf("attempt %d: after 4 and after %d passes: %lu / %lu handles, %.1f / %.1f MB of VRAM free; MB committed every 10 passes:%s", attempt + 1, reps, (unsigned long)h0,
                           (unsigned long)h1, v0 / 1048576.0, v1 / 1048576.0, series.c_str());
            }
            check(ok, "%s", msg.c_str());
            printf("       VRAM free (MB) whenever it changed:%s\n", vsteps.c_str());
        };
        u9("before any Engine was built in this process variant");

        // ---- T1: against the Engine's trace
        printf("T1 every intermediate against the token engine's trace (tolerance 2e-4, ids exact, selections exact):\n");
        for (int n : {1, 2, 3, 33, 300}) {
            std::vector<int> ids = rand_ids(n, c.vocab, 100 + n);
            EngRef ref = engine_trace(ck, ids, false);
            for (auto cfg : std::vector<std::pair<int, int>>{{0, 2048}, {7, 5}}) {
                if (n < 4 && cfg.first) continue;
                m.reset_cores(own);
                Checker chk = make_engine_checker(R, ref, 2e-4);
                Options o; o.segment = cfg.first; o.micro = cfg.second;
                long sel_cmp = 0, sel_bad = 0;
                auto on_sel = [&](int block, int t0, int nt, const i32* sel) {
                    for (int i = 0; i < nt; i++) {
                        const i32* s = sel + (size_t)i * c.idx_topk;
                        if (s[0] < 0) continue;
                        auto it = ref.i.find(strf("b%d.sel", block));
                        if (it == ref.i.end() || it->second[(size_t)(t0 + i)].empty()) { sel_bad++; continue; }
                        std::vector<int> a(s, s + c.idx_topk), b = it->second[(size_t)(t0 + i)];
                        std::sort(a.begin(), a.end()); std::sort(b.begin(), b.end());
                        sel_cmp++;
                        if (a != b) sel_bad++;
                    }
                };
                PassOut po = run_pass(ck, R, o, ids, 0, &chk, on_sel);
                double lg_err = 0;
                for (int t = 0; t < n; t++) {
                    std::vector<f32> lg = head_logits(m, po.h.data() + (size_t)t * c.dim, c.dim, c.vocab);
                    chk.final_logits(t, lg.data(), c.vocab);
                    lg_err = std::max(lg_err, arr_err(lg.data(), ref.f["logits"][(size_t)t].data(), (size_t)c.vocab));
                }
                check(chk.pass() && chk.mismatches() == 0 && sel_bad == 0, "n = %d, segment %d, micro %d: %ld rows compared, worst x %.2e y %.2e o %.2e z %.2e S %.2e, final logits %.2e; "
                      "%ld sparse selections compared, %ld differ%s%s",
                      n, po.st.segment, po.st.micro, chk.compared(), chk.worst("x"), chk.worst("y"), chk.worst("o"), chk.worst("z"), chk.worst("S"), lg_err, sel_cmp, sel_bad,
                      chk.first_fail().empty() ? "" : " — ", chk.first_fail().c_str());
            }
        }

        // ---- T1s: the stepper against the Engine, then STATES of the pass against the stepper
        printf("T1s token path over the same weights / cores (Stepper) and final states:\n");
        CoreSet sc = m.new_cores();
        for (int n : {1, 3, 33, 300}) {
            std::vector<int> ids = rand_ids(n, c.vocab, 500 + n);
            EngRef ref = engine_trace(ck, ids, false);
            m.reset_cores(sc);
            Stepper sp(ck, m, m.ref_with(sc));
            double e_st = 0;
            std::vector<f32> hs;
            for (int t = 0; t < n; t++) {
                std::vector<f32> h = sp.step(ids[(size_t)t]);
                std::vector<f32> lg = head_logits(m, h.data(), c.dim, c.vocab);
                e_st = std::max(e_st, arr_err(lg.data(), ref.f["logits"][(size_t)t].data(), (size_t)c.vocab));
                hs.insert(hs.end(), h.begin(), h.end());
            }
            check(e_st <= 2e-5, "n = %d: stepper final logits vs Engine: worst array error %.2e (experts summed in another order only)", n, e_st);
            m.reset_cores(own);
            Options o; o.micro = 16;
            PassOut po = run_pass(ck, R, o, ids);
            const double es = state_rel_err(m, own, sc);
            const double eh = arr_err(po.h.data(), hs.data(), hs.size());
            check(es <= 1e-4 && eh <= 1e-4, "n = %d: final state of the pass vs the stepper: GDP states, conv histories and caches %.2e, h of every row %.2e (bound 1e-4: fp32 "
                  "summation order of the products only)", n, es, eh);
        }

        // ---- T5 continuation
        printf("T5 continuation:\n");
        {
            const int n = 60, k = 7;
            std::vector<int> ids = rand_ids(n + k, c.vocab, 777);
            m.reset_cores(sc);
            Stepper ref_sp(ck, m, m.ref_with(sc));
            std::vector<std::vector<f32>> href;
            for (int t = 0; t < n + k; t++) href.push_back(ref_sp.step(ids[(size_t)t]));
            // (a) pass(n) then steps(k) on the pass's cores
            m.reset_cores(own);
            Options o; o.micro = 16;
            run_pass(ck, R, o, std::vector<int>(ids.begin(), ids.begin() + n));
            Stepper sp(ck, m, R);
            sp.pos = n;
            double ea = 0;
            for (int t = n; t < n + k; t++) { std::vector<f32> h = sp.step(ids[(size_t)t]); ea = std::max(ea, arr_err(h.data(), href[(size_t)t].data(), h.size())); }
            // (b) steps(n) then pass(k)
            m.reset_cores(own);
            Stepper sp2(ck, m, R);
            for (int t = 0; t < n; t++) sp2.step(ids[(size_t)t]);
            PassOut po = run_pass(ck, R, o, std::vector<int>(ids.begin() + n, ids.end()), n);
            double eb = 0;
            for (int t = 0; t < k; t++) eb = std::max(eb, arr_err(po.h.data() + (size_t)t * c.dim, href[(size_t)(n + t)].data(), (size_t)c.dim));
            check(ea <= 1e-4 && eb <= 1e-4, "pass(%d) + %d steps vs %d steps: h %.2e; %d steps + pass(%d) vs %d steps: h %.2e", n, k, n + k, ea, n, k, n + k, eb);
        }
        m.free_cores(sc);

        // ---- T3 invariance, bit-exact
        printf("T3 invariance to segment / micro-batch / pexp chunk (bit-exact h of every row and final state):\n");
        {
            const int n = variant ? 70 : 100;
            std::vector<int> ids = rand_ids(n, c.vocab, 4242);
            m.reset_cores(own);
            Options o0;
            PassOut base = run_pass(ck, R, o0, ids);
            std::vector<u8> sbase = state_bytes(m, own);
            struct Cfg { int seg, micro, chunk, inflight; const char* what; };
            const Cfg cfgs[] = {{1, 1, 0, 2, "segments of 1"}, {2, 2, 0, 2, "segments of 2"}, {3, 2, 0, 1, "segments of 3, inflight 1"}, {7, 5, 3, 2, "segments of 7, micro 5, chunk 3"},
                                {0, 64, 1, 2, "one segment, micro 64, chunk 1"}, {0, 5, 0, 1000, "micro 5, pacing off"}, {-1, 4, 0, 2, "requests 5 + 1 + 1 + rest"}};
            for (const Cfg& g : cfgs) {
                m.reset_cores(own);
                Options o;
                o.micro = g.micro; o.pexp_chunk = g.chunk; o.inflight_mb = g.inflight;
                std::vector<f32> h;
                if (g.seg >= 0) { o.segment = g.seg; h = run_pass(ck, R, o, ids).h; }
                else {
                    int p = 0;
                    for (int len : {5, 1, 1, n - 7}) {
                        PassOut q = run_pass(ck, R, o, std::vector<int>(ids.begin() + p, ids.begin() + p + len), p);
                        h.insert(h.end(), q.h.begin(), q.h.end());
                        p += len;
                    }
                }
                std::vector<u8> s = state_bytes(m, own);
                check(h.size() == base.h.size() && !memcmp(h.data(), base.h.data(), h.size() * 4) && s == sbase, "%s: identical (%zu state bytes)", g.what, s.size());
            }
            for (int order = 0; order < 2; order++) {
                Options ob; ob.gemm_order = order;
                m.reset_cores(own);
                const std::vector<f32> hall = run_pass(ck, R, ob, ids).h;
                const std::vector<u8> sall = state_bytes(m, own);
                struct Want { std::vector<int> rows; int seg, micro, submit, streams_min; bool skip; };
                const Want ws[] = {{{n - 1}, 0, 8, 2, 0, true}, {{n - 1}, 30, 4, 3, 1, true}, {{n - 1}, 33, 7, 1, 1, true}, {{}, 0, 8, 2, 1, true},
                                   {{17, 40}, 0, 5, 2, 0, true}, {{n - 1}, 0, 2, 2, 0, true}, {{n - 1}, 0, 8, 2, 1, false}};
                for (const Want& w : ws) {
                    Options o = ob;
                    o.segment = w.seg; o.micro = w.micro; o.submit_mb = w.submit; o.two_streams_min = w.streams_min; o.skip_tail = w.skip;
                    m.reset_cores(own);
                    std::vector<f32> h(w.rows.size() * (size_t)c.dim + 1);
                    Request rq;
                    rq.ids = ids.data(); rq.n = n; rq.h_rows = w.rows.data(); rq.n_h = (int)w.rows.size(); rq.h_out = h.data();
                    Prefill pf(ck, R, nullptr, o);
                    Stats st;
                    pf.run(rq, &st);
                    bool same = st.no_room.empty() && state_bytes(m, own) == sall && st.pexp_streams == (w.streams_min ? 2 : 1);
                    for (size_t i = 0; i < w.rows.size(); i++) same = same && !memcmp(h.data() + i * (size_t)c.dim, hall.data() + (size_t)w.rows[i] * c.dim, (size_t)c.dim * 4);
                    check(same, "%s order, %zu row(s) wanted, segment %d, micro %d, %d per submission, experts on %d stream(s)%s: those rows and the state identical", order ? "mv" : "seq",
                          w.rows.size(), st.segment, w.micro, w.submit, st.pexp_streams, w.skip ? "" : ", last block whole");
                }
            }
            // fault 7 (GDP reset at segment boundaries) must break it
            m.reset_cores(own);
            Options of; of.segment = 10; of.fault = 7; of.fault_block = 0;
            std::vector<f32> hf = run_pass(ck, R, of, ids).h;
            check(memcmp(hf.data(), base.h.data(), (size_t)10 * c.dim * 4) == 0 && memcmp(hf.data(), base.h.data(), hf.size() * 4) != 0,
                  "negative control: GDP reset at segment boundaries leaves rows < 10 identical and changes later rows");
        }

        // ---- T7 negative controls against the Engine trace
        printf("T7 negative controls (each must FAIL at the stated block):\n");
        {
            const int n = 33;
            std::vector<int> ids = rand_ids(n, c.vocab, 31337);
            EngRef ref = engine_trace(ck, ids, false);
            struct F { int fault; int block; int micro; const char* key; };
            std::vector<F> fs = {{6, moe_blk, 2048, "xs"}, {11, moe_blk, 2048, "f"}, {12, moe_blk, 2048, "z"}, {15, moe_blk, 2048, "w"}, {13, gdp_moe_blk, 7, "y"}};
            if (variant == 1) fs.push_back({8, att_blk, 2048, "o"});
            for (const F& f : fs) {
                m.reset_cores(own);
                Checker chk = make_engine_checker(R, ref, 2e-4);
                Options o; o.micro = f.micro; o.fault = f.fault; o.fault_block = f.block;
                run_pass(ck, R, o, ids, 0, &chk);
                const std::string want = strf("block %d", f.block);
                check(!chk.pass() && chk.first_fail().find(want) != std::string::npos, "fault %d in block %d: %s", f.fault, f.block, chk.first_fail().substr(0, 150).c_str());
            }
            for (int lf : {1, 2, 3, 4, 5}) {
                LoadOptions l2 = lo; l2.fault = lf; l2.fault_block = moe_blk;
                Model mf(ck, l2);
                Checker chk = make_engine_checker(mf.ref(), ref, 2e-4);
                Options o;
                run_pass(ck, mf.ref(), o, ids, 0, &chk);
                check(!chk.pass() && chk.first_fail().find(strf("block %d", moe_blk)) != std::string::npos, "load fault %d in block %d: %s", lf, moe_blk, chk.first_fail().substr(0, 150).c_str());
            }
        }


        // ================================================================== added tests
        // ---- T10 pass == per-token kernels, bit for bit
        printf("T10 [review] pass vs per-token kernels on identical inputs (TokenPath, GEMM products, pass arities): BIT-EXACT h and state:\n");
        for (int fp8 = 0; fp8 < 2; fp8++) {
            LoadOptions lx = lo;
            lx.kv_fp8 = lx.iq_fp8 = fp8 != 0;
            Model mx(ck, lx);
            const CoreSet ox = mx.cores();
            CoreSet tx = mx.new_cores();
            for (int n : {1, 2, 9, 10, 70}) {
                std::vector<int> ids = rand_ids(n, c.vocab, 9000 + n);
                mx.reset_cores(ox);
                Options o;
                PassOut po = run_pass(ck, mx.ref(), o, ids);
                const std::vector<u8> sp = mx.state_bytes(ox);
                double worst_engine_arity = 0;
                bool ok = true;
                for (int arity = 0; arity < 2; arity++) {       // 0 = the pass's arities (must be bit-exact), 1 = the engine's (reported)
                    mx.reset_cores(tx);
                    TokenPathOptions to;
                    to.gemm = true;
                    to.fused_reads = arity == 1;
                    TokenPath tp(ck, mx.ref_with(tx), to);
                    std::vector<f32> hs;
                    for (int t = 0; t < n; t++) { const f32* h = tp.step(ids[(size_t)t]); hs.insert(hs.end(), h, h + c.dim); }
                    const std::vector<u8> st = mx.state_bytes(tx);
                    const bool same = st == sp && !memcmp(hs.data(), po.h.data(), hs.size() * 4);
                    if (arity == 0) ok = same;
                    else worst_engine_arity = same ? 0.0 : std::max(arr_err(hs.data(), po.h.data(), hs.size()), 1e-30);
                }
                check(ok, "%s caches, n = %d: h of every row and all %zu state bytes identical to the per-token kernels (engine residual arities: %s%.1e)",
                      fp8 ? "FP8" : "fp32", n, sp.size(), worst_engine_arity == 0 ? "also bit-identical, " : "h differs by ", worst_engine_arity);
            }
            {   // negative control: one token different in the token path -> must differ
                std::vector<int> ids = rand_ids(20, c.vocab, 9100);
                mx.reset_cores(ox);
                Options o;
                run_pass(ck, mx.ref(), o, ids);
                const std::vector<u8> sp = mx.state_bytes(ox);
                mx.reset_cores(tx);
                TokenPathOptions to; to.gemm = true; to.fused_reads = false;
                TokenPath tp(ck, mx.ref_with(tx), to);
                ids[7] = (ids[7] + 1) % c.vocab;
                for (int t = 0; t < 20; t++) tp.step(ids[(size_t)t]);
                check(mx.state_bytes(tx) != sp, "%s caches: negative control (token 7 changed in the token path): state bytes differ", fp8 ? "FP8" : "fp32");
            }
            mx.free_cores(tx);
        }
        if (variant == 0) {     // the real threshold value: idx_topk = 2,048 on the dense tiny model, 2,100 tokens
            LoadOptions lx = lo;
            lx.max_ctx = 2304;
            Model mx(ck, lx);
            const CoreSet ox = mx.cores();
            const int n = 2100;
            std::vector<int> ids = rand_ids(n, c.vocab, 20481);
            Options o;
            PassOut base = run_pass(ck, mx.ref(), o, ids);
            const std::vector<u8> sb = mx.state_bytes(ox);
            CoreSet tx = mx.new_cores();
            TokenPathOptions to; to.gemm = true; to.fused_reads = false;
            {
                TokenPath tp(ck, mx.ref_with(tx), to);
                std::vector<f32> hs;
                for (int t = 0; t < n; t++) { const f32* h = tp.step(ids[(size_t)t]); hs.insert(hs.end(), h, h + c.dim); }
                check(mx.state_bytes(tx) == sb && !memcmp(hs.data(), base.h.data(), hs.size() * 4),
                      "idx_topk = %d, n = %d (52 sparse rows): pass (one segment, micro 2048) identical to %d token steps (attn_step / gdp_step), h and %zu state bytes", c.idx_topk, n, n, sb.size());
            }
            mx.free_cores(tx);
            struct Cfg { int seg, micro; const char* what; };
            for (const Cfg& g : {Cfg{2048, 2048, "segment boundary exactly at idx_topk (2048 + 52)"}, Cfg{2049, 2048, "segment boundary at idx_topk + 1 (2049 + 51)"},
                                 Cfg{0, 997, "micro-batches of 997 (prime; the third straddles the threshold)"}, Cfg{0, 2049, "micro-batch ending at the first sparse row"},
                                 Cfg{2047, 1024, "segment boundary at idx_topk - 1"}}) {
                mx.reset_cores(ox);
                Options og; og.segment = g.seg; og.micro = g.micro;
                PassOut q = run_pass(ck, mx.ref(), og, ids);
                check(!memcmp(q.h.data(), base.h.data(), q.h.size() * 4) && mx.state_bytes(ox) == sb, "idx_topk = %d: %s: identical", c.idx_topk, g.what);
            }
            // requests split at the threshold (pos0 = 2048 and 2049: a request that STARTS in the sparse regime)
            for (int cut : {2048, 2049}) {
                mx.reset_cores(ox);
                PassOut q1 = run_pass(ck, mx.ref(), o, std::vector<int>(ids.begin(), ids.begin() + cut));
                PassOut q2 = run_pass(ck, mx.ref(), o, std::vector<int>(ids.begin() + cut, ids.end()), cut);
                std::vector<f32> h = q1.h;
                h.insert(h.end(), q2.h.begin(), q2.h.end());
                check(!memcmp(h.data(), base.h.data(), h.size() * 4) && mx.state_bytes(ox) == sb, "idx_topk = %d: two requests, the second at pos0 = %d: identical", c.idx_topk, cut);
            }
        }

        // ---- T11 continuation over 50 tokens
        t18();
        t19();
        printf("T11 [review] continuation: pass(n) then 50 token steps:\n");
        {
            const int n = 40, k = 50;
            std::vector<int> ids = rand_ids(n + k, c.vocab, 5150);
            EngRef ref = engine_trace(ck, ids, false);
            LoadOptions lx = lo;
            Model mx(ck, lx);
            mx.load_head();
            const CoreSet ox = mx.cores();
            Options o; o.micro = 16;
            auto cont = [&](const std::vector<int>& prompt, bool gemm, std::vector<f32>* hs) {
                mx.reset_cores(ox);
                run_pass(ck, mx.ref(), o, prompt);
                TokenPathOptions to; to.gemm = gemm; to.fused_reads = !gemm;
                TokenPath tp(ck, mx.ref(), to);
                tp.set_pos(n);
                double e = 0;
                for (int t = n; t < n + k; t++) {
                    const f32* h = tp.step(ids[(size_t)t]);
                    if (hs) hs->insert(hs->end(), h, h + c.dim);
                    std::vector<f32> lg = head_logits(mx, h, c.dim, c.vocab);
                    e = std::max(e, arr_err(lg.data(), ref.f["logits"][(size_t)t].data(), (size_t)c.vocab));
                }
                return e;
            };
            const std::vector<int> prompt(ids.begin(), ids.begin() + n);
            const double e_mv = cont(prompt, false, nullptr);
            check(e_mv <= 2e-5, "pass(%d) + %d steps with the engine's kernels (mv, fused reads): logits of rows %d..%d vs the Engine: worst array error %.2e (bound 2e-5)", n, k, n,
                  n + k - 1, e_mv);
            std::vector<f32> h_pg;
            cont(prompt, true, &h_pg);
            const std::vector<u8> s_pg = mx.state_bytes(ox);
            mx.reset_cores(ox);
            std::vector<f32> h_tok;
            {
                TokenPathOptions to; to.gemm = true; to.fused_reads = false;
                TokenPath tp(ck, mx.ref(), to);
                for (int t = 0; t < n + k; t++) { const f32* h = tp.step(ids[(size_t)t]); if (t >= n) h_tok.insert(h_tok.end(), h, h + c.dim); }
            }
            check(h_tok.size() == h_pg.size() && !memcmp(h_tok.data(), h_pg.data(), h_tok.size() * 4) && mx.state_bytes(ox) == s_pg,
                  "pass(%d) + %d GEMM token steps vs %d GEMM token steps only: h of the %d rows and the final state bit-identical", n, k, n + k, k);
            std::vector<int> bad = prompt;
            bad[n / 2] = (bad[n / 2] + 1) % c.vocab;
            const double e_bad = cont(bad, false, nullptr);
            check(e_bad > 1e-3, "negative control: one prompt token changed before the continuation: worst array error %.2e (> 1e-3)", e_bad);
        }

        // ---- T12 edges
        printf("T12 [review] edges (bit-exact against the default pass / the token path):\n");
        {
            const int n = variant ? 70 : 100;
            std::vector<int> ids = rand_ids(n, c.vocab, 1212);
            m.reset_cores(own);
            Options o0;
            PassOut base = run_pass(ck, R, o0, ids);
            const std::vector<u8> sbase = m.state_bytes(own);
            struct Cfg { int seg, micro; const char* what; };
            std::vector<Cfg> cfgs = {{0, 1, "one segment, micro-batches of 1"}, {0, 7, "micro-batches of 7"}, {0, 13, "micro-batches of 13"}, {0, 31, "micro-batches of 31"},
                                     {11, 3, "segments of 11, micro 3"}};
            if (variant == 1)
                for (const Cfg& g : {Cfg{c.idx_topk, 2048, "segments of idx_topk (a segment starts at the first sparse row)"}, Cfg{c.idx_topk + 1, 2048, "segments of idx_topk + 1"},
                                     Cfg{0, c.idx_topk + 1, "micro-batch ending at the first sparse row"}, Cfg{0, c.idx_topk, "micro-batch ending at the last dense row"},
                                     Cfg{c.idx_topk - 1, 3, "segments of idx_topk - 1, micro 3"}})
                    cfgs.push_back(g);
            for (const Cfg& g : cfgs) {
                m.reset_cores(own);
                Options o; o.segment = g.seg; o.micro = g.micro;
                PassOut q = run_pass(ck, R, o, ids);
                check(!memcmp(q.h.data(), base.h.data(), q.h.size() * 4) && m.state_bytes(own) == sbase, "%s: identical", g.what);
            }
            if (variant == 1)
                for (int cut : {c.idx_topk - 1, c.idx_topk, c.idx_topk + 1}) {     // a request that starts at / around the threshold
                    m.reset_cores(own);
                    PassOut q1 = run_pass(ck, R, o0, std::vector<int>(ids.begin(), ids.begin() + cut));
                    PassOut q2 = run_pass(ck, R, o0, std::vector<int>(ids.begin() + cut, ids.end()), cut);
                    std::vector<f32> h = q1.h;
                    h.insert(h.end(), q2.h.begin(), q2.h.end());
                    check(!memcmp(h.data(), base.h.data(), h.size() * 4) && m.state_bytes(own) == sbase, "two requests, the second at pos0 = %d: identical", cut);
                }
            // forced routing: the smallest needed set (every token the same top_k experts) and the largest (all experts)
            CoreSet tx = m.new_cores();
            for (int mode = 0; mode < 2; mode++) {
                const int E = c.n_experts, K = c.top_k;
                auto hook = [&, mode](int block, int t, const f32* lg, int* rid, f32* w) {
                    (void)block; (void)lg;
                    for (int j = 0; j < K; j++) { rid[j] = mode ? (t * K + j) % E : (E - 1 - j); w[j] = c.routed_scale * (f32)(j + 1) / (f32)(K * (K + 1) / 2); }
                };
                m.reset_cores(own);
                Prefill pf(ck, R, nullptr, Options());
                std::vector<int> rows((size_t)n);
                for (int i = 0; i < n; i++) rows[(size_t)i] = i;
                std::vector<f32> hp((size_t)n * c.dim);
                Request rq;
                rq.ids = ids.data(); rq.n = n; rq.h_rows = rows.data(); rq.n_h = n; rq.h_out = hp.data();
                rq.route_hook = hook;
                Stats st;
                pf.run(rq, &st);
                int need_min = E, need_max = 0;
                for (int v : st.needed) { need_min = std::min(need_min, v); need_max = std::max(need_max, v); }
                m.reset_cores(tx);
                TokenPathOptions to; to.gemm = true; to.fused_reads = false;
                TokenPath tp(ck, m.ref_with(tx), to);
                tp.route_hook = hook;
                std::vector<f32> hs;
                for (int t = 0; t < n; t++) { const f32* h = tp.step(ids[(size_t)t]); hs.insert(hs.end(), h, h + c.dim); }
                check(need_min == (mode ? E : K) && need_max == need_min && !memcmp(hs.data(), hp.data(), hs.size() * 4) && m.state_bytes(tx) == m.state_bytes(own),
                      "routing forced to %s (%d..%d experts needed per block): pass identical to the token path", mode ? "ALL the experts of every block" : "the same top_k experts for every token",
                      need_min, need_max);
            }
            m.free_cores(tx);
        }

        // ---- T15 schedule 1 == schedule 0, bit for bit
        printf("T15 schedule 1 (jobs, read-ahead, 2 sets of slots, pipelined routing, balanced segments, checkpoints) == schedule 0, bit-exact:\n");
        {
            const int n = variant ? 70 : 100;
            std::vector<int> ids = rand_ids(n, c.vocab, 1515);
            m.reset_cores(own);
            Options oa; oa.schedule = 0;
            PassOut base = run_pass(ck, R, oa, ids);
            const std::vector<u8> sbase = m.state_bytes(own);
            struct Cfg { int seg, micro, sets, spec, bufs, runrec; double frac; const char* what; };
            // spec: 0 = default rule (never at tiny sizes), 1 = read ahead every job as a whole bank, 2 = only the first
            const Cfg cfgs[] = {{0, 2048, 0, 0, 0, 8, 0.85, "defaults"},
                                {0, 2048, 1, 1, 0, 8, 0.0, "1 set, every job read ahead"},
                                {0, 2048, 2, 1, 0, 8, 0.0, "2 sets, every job read ahead"},
                                {7, 5, 2, 1, 0, 8, 0.0, "segments of 7, micro 5, 2 sets, read-ahead across segments"},
                                {7, 5, 1, 1, 0, 8, 0.0, "segments of 7, micro 5, 1 set, read-ahead across segments"},
                                {11, 3, 2, 1, 1, 1, 0.0, "segments of 11, micro 3, 2 sets, read-ahead, 1 buffer of 1 record (back-pressure)"},
                                {11, 3, 2, 2, 2, 2, 2.0, "segments of 11, first job read ahead then exact sets, 2 buffers of 2 records"},
                                {13, 4, 1, 1, 3, 3, 0.0, "segments of 13, micro 4, 1 set, 3 buffers of 3 records"},
                                {0, 1, 2, 1, 0, 8, 0.0, "micro-batches of 1, 2 sets, read-ahead"}};
            for (const Cfg& g : cfgs) {
                m.reset_cores(own);
                Options o; o.schedule = 1; o.segment = g.seg; o.micro = g.micro; o.bank_sets = g.sets; o.io_buffers = g.bufs; o.io_run_records = g.runrec;
                if (g.spec >= 1) { o.spec_tokens = 1; o.spec_min_tokens = 1; o.spec_frac = g.frac; }
                for (int early = g.sets == 1 && g.spec ? 1 : 0; early >= 0; early--) {       // the reads ahead in the order of the early router, then in file order
                m.reset_cores(own);
                o.rank_below = early ? 1 << 30 : 0;
                PassOut q = run_pass(ck, R, o, ids);
                check(!memcmp(q.h.data(), base.h.data(), q.h.size() * 4) && m.state_bytes(own) == sbase,
                      "%s%s: identical (%d set(s), %d job(s) read ahead, %llu records withdrawn, %llu read but not needed, %llu records read)", g.what, early ? ", early router" : "", q.st.bank_sets, q.st.spec_jobs,
                      (unsigned long long)q.st.records_cancelled, (unsigned long long)q.st.records_unneeded, (unsigned long long)q.st.records_read);
                }
            }
            // balanced segments: 'segment 0' with a tiny VRAM budget is not reachable here; check the arithmetic through plan()
            {
                Options o; o.schedule = 1; o.segment = 0;
                Prefill pf(ck, R, nullptr, o);
                const Plan p = pf.plan(n, 0);
                check(p.n_segments == (n + p.segment - 1) / p.segment && p.segment >= 1, "plan: %d tokens -> %d segment(s) of %d, %d set(s)", n, p.n_segments, p.segment, p.bank_sets);
                // Plan::fits: true with the default reserve, false when the reserve is all the free VRAM (the run
                // itself then dies: U7) or leaves less than the plan needs
                Options ob = o; ob.bank_sets = 1;                       // (fixed set count: the totals below are comparable)
                const Plan pb = Prefill(ck, R, nullptr, ob).plan(n, 0);
                Options o2 = ob; o2.vram_reserve = gpu::mem_free();
                const Plan p2 = Prefill(ck, R, nullptr, o2).plan(n, 0);
                Options o3 = ob; o3.vram_reserve = gpu::mem_free() - pb.vram_total + 4096;
                const Plan p3 = Prefill(ck, R, nullptr, o3).plan(n, 0);
                Options o4 = ob; o4.vram_reserve = gpu::mem_free() - pb.vram_total - ((size_t)300 << 20);
                const Plan p4 = Prefill(ck, R, nullptr, o4).plan(n, 0);
                check(p.fits && p.vram_needed == p.vram_total + p.att_grow + o.vram_reserve && !p2.fits && !p3.fits && p4.fits,
                      "Plan::fits: default reserve %d, reserve = all free VRAM %d, 4 KB short %d, 300 MB to spare %d (needs %.1f MB)", (int)p.fits, (int)p2.fits, (int)p3.fits, (int)p4.fits,
                      p.vram_needed / 1048576.0);
            }
            // checkpoints: the state at every segment boundary (on_segment) == the state of a stage-A pass over the prefix
            {
                m.reset_cores(own);
                Options o; o.schedule = 1; o.segment = 23; o.micro = 5; o.bank_sets = 2; o.spec_tokens = 1; o.spec_min_tokens = 1; o.spec_frac = 0.0;
                Prefill pf(ck, R, nullptr, o);
                Request rq; rq.ids = ids.data(); rq.n = n;
                std::vector<std::pair<int, std::vector<u8>>> snaps;
                rq.on_segment = [&](int pos) { snaps.push_back({pos, m.state_bytes(own)}); };
                Stats st;
                pf.run(rq, &st);
                int same = 0;
                for (auto& s : snaps) {
                    CoreSet tx = m.new_cores();
                    run_pass(ck, m.ref_with(tx), oa, std::vector<int>(ids.begin(), ids.begin() + s.first));
                    same += m.state_bytes(tx) == s.second;
                    m.free_cores(tx);
                }
                check((int)snaps.size() == (n + 22) / 23 && same == (int)snaps.size() && snaps.back().second == sbase, "on_segment at %zu boundaries: every state identical to a stage-A pass over the prefix (%d of %zu)",
                      snaps.size(), same, snaps.size());
            }
            // negative control: the stale-slot fault in schedule 1 (slot-tag check skipped) must change the result
            {
                m.reset_cores(own);
                Options o; o.schedule = 1; o.fault = 12; o.fault_block = moe_blk; o.bank_sets = 1; o.spec_tokens = 1; o.spec_min_tokens = 1; o.spec_frac = 0.0; o.segment = 11;
                PassOut q = run_pass(ck, R, o, ids);
                check(memcmp(q.h.data(), base.h.data(), q.h.size() * 4) != 0, "negative control: fault 12 (one expert of block %d not staged, tag check skipped) under schedule 1: h differs: %.2e",
                      moe_blk, arr_err(q.h.data(), base.h.data(), q.h.size()));
            }
        }

        // ---- T20 block 0: input products once per distinct token id
        printf("T20 Options::fold_ids (input products of block 0 once per distinct token id) == one product per row, bit-exact:\n");
        for (int order = 0; order < 2; order++)
            for (int few : {3, 9, 40}) {                   // 40: more ids than the shared memory holds slots at some segment lengths
                const int n = variant ? 70 : 100;
                std::vector<int> ids = rand_ids(n, few, 2020 + few);
                PassOut q[2];
                std::vector<u8> st[2];
                for (int f = 0; f < 2; f++) {
                    m.reset_cores(own);
                    Options o; o.gemm_order = order; o.segment = 41; o.micro = 16; o.fold_ids = f == 1;
                    q[f] = run_pass(ck, R, o, ids);
                    st[f] = m.state_bytes(own);
                }
                check(!memcmp(q[0].h.data(), q[1].h.data(), q[0].h.size() * 4) && st[0] == st[1] && q[0].st.folded == 0 && (few > 9 || q[1].st.folded > 0),
                      "gemm order %d, %d ids, segments of 41, micro 16: identical, %lld of %d rows copied", order, few, q[1].st.folded, n);
            }

        // ---- T16 the live engine's fuse_db layout (wdb behind wqkvg in ONE matrix, BlockRef::wdb empty)
        printf("T16 [review B] fuse_db layout (wqkvg | wdb in one matrix, row views) == separate matrices, bit-exact:\n");
        {
            const int n = variant ? 70 : 100;
            std::vector<int> ids = rand_ids(n, c.vocab, 1616);
            m.reset_cores(own);
            Options o; o.segment = 23; o.micro = 5;
            PassOut base = run_pass(ck, R, o, ids);
            const std::vector<u8> sbase = m.state_bytes(own);
            LoadOptions lf = lo; lf.fuse_db = true;
            Model mf(ck, lf);
            int fused = 0, gdp = 0;
            for (const BlockRef& k : mf.ref().blk) { gdp += k.gdp != nullptr; fused += k.gdp && !k.wdb.w; }
            PassOut q = run_pass(ck, mf.ref(), o, ids);
            check(fused > 0 && !memcmp(q.h.data(), base.h.data(), q.h.size() * 4) && mf.state_bytes(mf.cores()) == sbase,
                  "%d of %d GDP blocks fused: h of every row and the state bytes identical to the separate matrices", fused, gdp);
        }

        // ---- T17 reader stress: completions observed late and out of order, tiny buffer counts
        printf("T17 [review B] schedule 1 under a slow / shuffled reader (IoDebug) and tiny buffer counts == schedule 0, bit-exact:\n");
        {
            const int n = variant ? 70 : 100;
            std::vector<int> ids = rand_ids(n, c.vocab, 1717);
            m.reset_cores(own);
            Options oa; oa.schedule = 0;
            PassOut base = run_pass(ck, R, oa, ids);
            const std::vector<u8> sbase = m.state_bytes(own);
            struct Cfg { int seg, micro, sets, bufs, runrec, inflight, delay, jitter, chunk; const char* what; };
            const Cfg cfgs[] = {{0, 2048, 2, 0, 0, 0, 0, 3, 0, "2 sets, default buffers, jitter 0-3 ms"},
                                {11, 3, 2, 1, 1, 1, 2, 0, 0, "segments of 11, 2 sets, 1 buffer of 1 record, every completion 2 ms late"},
                                {11, 3, 1, 1, 1, 1, 0, 2, 0, "segments of 11, 1 set, 1 buffer of 1 record, jitter"},
                                {7, 5, 2, 2, 1, 2, 1, 4, 0, "segments of 7, 2 sets, 2 buffers of 1 record, 2 in flight, jitter 1-5 ms"},
                                {13, 4, 2, 3, 2, 3, 0, 5, 0, "segments of 13, 2 sets, 3 buffers of 2 records, 3 in flight, jitter"},
                                {0, 1, 1, 2, 3, 2, 0, 2, 0, "micro-batches of 1, 1 set, 2 buffers of 3 records, jitter"},
                                // several pexp chunks per block: a record of the job that REUSES the slots must not be
                                // staged between two chunks of the block that still reads them
                                {11, 3, 2, 0, 0, 0, 0, 0, 2, "segments of 11, 2 sets, pexp chunks of 2 tokens, no delay"},
                                {11, 3, 1, 0, 0, 0, 0, 0, 2, "segments of 11, 1 set, pexp chunks of 2 tokens, no delay"},
                                {23, 5, 1, 2, 2, 2, 0, 1, 3, "segments of 23, 1 set, pexp chunks of 3 tokens, 2 buffers of 2 records, jitter 0-1 ms"}};
            for (const Cfg& g : cfgs) {
                m.reset_cores(own);
                Options o; o.schedule = 1; o.segment = g.seg; o.micro = g.micro; o.bank_sets = g.sets; o.io_buffers = g.bufs; o.io_run_records = g.runrec; o.io_inflight = g.inflight; o.pexp_chunk = g.chunk;
                o.spec_tokens = 1; o.spec_min_tokens = 1; o.spec_frac = 0.0;      // every job read ahead as a whole bank
                o.io_dbg_delay_ms = g.delay; o.io_dbg_jitter_ms = g.jitter;
                PassOut q = run_pass(ck, R, o, ids);
                check(!memcmp(q.h.data(), base.h.data(), q.h.size() * 4) && m.state_bytes(own) == sbase,
                      "%s: identical (%d job(s) read ahead, %llu withdrawn, %llu read but not needed, %llu records in %llu requests, waited %.2f s for reads)", g.what, q.st.spec_jobs,
                      (unsigned long long)q.st.records_cancelled, (unsigned long long)q.st.records_unneeded, (unsigned long long)q.st.records_read, (unsigned long long)q.st.read_requests,
                      q.st.sec_wait_reads);
            }
            // the same stress with the exact-set path only (no read-ahead: reads issued after the routing)
            {
                m.reset_cores(own);
                Options o; o.schedule = 1; o.segment = 11; o.micro = 3; o.bank_sets = 2; o.io_buffers = 1; o.io_run_records = 1; o.io_inflight = 1;
                o.spec_tokens = 1 << 30; o.spec_frac = 2.0; o.io_dbg_jitter_ms = 3;
                PassOut q = run_pass(ck, R, o, ids);
                check(!memcmp(q.h.data(), base.h.data(), q.h.size() * 4) && m.state_bytes(own) == sbase && q.st.spec_jobs == 0,
                      "no read-ahead, 1 buffer of 1 record, jitter: identical (%llu records read, %llu not needed)", (unsigned long long)q.st.records_read, (unsigned long long)q.st.records_unneeded);
            }
        }

        u9("after the other tests");

        // ---- T14 session round trip
        printf("T14 [review] session: save after the pass, load into fresh cores, continue:\n");
        {
            const int n = variant ? 40 : 60, k = 20;
            std::vector<int> ids = rand_ids(n + k, c.vocab, 1414);
            m.reset_cores(own);
            Options o; o.micro = 16;
            PassOut full = run_pass(ck, R, o, ids);
            const std::vector<u8> sfull = m.state_bytes(own);
            m.reset_cores(own);
            run_pass(ck, R, o, std::vector<int>(ids.begin(), ids.begin() + n));
            const std::vector<u8> sn = m.state_bytes(own);
            const std::string path = g_root + "\\build\\pf\\pfr_t_session.bin";
            SessionMeta meta;
            meta.pos = n;
            meta.tokens.assign(ids.begin(), ids.begin() + n);
            std::string err;
            bool ok = session_save(path, session_identity(ck), meta, m.gdp_list(own), m.att_list(own), &err);
            CoreSet lc = m.new_cores();
            SessionMeta got;
            ok = ok && session_load(path, session_identity(ck), m.gdp_list(lc), m.att_list(lc), &got, &err);
            const bool same_state = ok && m.state_bytes(lc) == sn && got.pos == n && got.tokens == meta.tokens;
            bool same_cont = false;
            if (ok) {
                PassOut q = run_pass(ck, m.ref_with(lc), o, std::vector<int>(ids.begin() + n, ids.end()), n);
                same_cont = !memcmp(q.h.data(), full.h.data() + (size_t)n * c.dim, q.h.size() * 4) && m.state_bytes(lc) == sfull;
            }
            check(same_state && same_cont, "pass(%d) -> session_save -> session_load (fresh cores): state bytes %s, pos / tokens restored; pass(%d) on the loaded cores: h and final state %s%s%s",
                  n, same_state ? "identical" : "DIFFER", k, same_cont ? "identical to the uninterrupted pass" : "DIFFER", err.empty() ? "" : " — ", err.c_str());
            m.free_cores(lc);
            DeleteFileA(path.c_str());
        }

        // ---- T6 FP8 caches (loose): only meaningful in the sparse model
        if (variant == 1) {
            printf("T6 FP8 caches and FP8 indexer query (loose):\n");
            const int n = 80;
            std::vector<int> ids = rand_ids(n, c.vocab, 99);
            EngRef ref = engine_trace(ck, ids, true);
            LoadOptions l8 = lo; l8.kv_fp8 = l8.iq_fp8 = true;
            Model m8(ck, l8);
            m8.load_head();
            Options o; o.micro = 16;
            PassOut po = run_pass(ck, m8.ref(), o, ids);
            double e = 0;
            int top1 = 0;
            for (int t = 0; t < n; t++) {
                std::vector<f32> lg = head_logits(m8, po.h.data() + (size_t)t * c.dim, c.dim, c.vocab);
                const std::vector<f32>& rl = ref.f["logits"][(size_t)t];
                e = std::max(e, arr_err(lg.data(), rl.data(), lg.size()));
                top1 += std::max_element(lg.begin(), lg.end()) - lg.begin() == std::max_element(rl.begin(), rl.end()) - rl.begin();
            }
            check(e <= 1e-2 && top1 >= n - 1, "%d tokens, FP8 K/V/indexer caches + FP8 query, pass vs Engine: worst final-logits array error %.2e, argmax equal on %d of %d rows", n, e, top1, n);
        }

        // ---- T4 packed-12 decode-once == plain
        if (variant == 0) {
            printf("T4 packed-12 (decode once per block) vs plain BF16:\n");
            const int n = 40;
            std::vector<int> ids = rand_ids(n, c.vocab, 1234);
            m.reset_cores(own);
            Options o; o.micro = 16;
            PassOut plain = run_pass(ck, R, o, ids);
            const long long old = gpu::linear_tune.p12_min_weights;
            const double old_exc = gpu::linear_tune.p12_max_exc;
            gpu::linear_tune.p12_min_weights = 0;
            gpu::linear_tune.p12_max_exc = 1.0;
            gpu::linear_set_pack12(true);
            Model mp(ck, lo);
            gpu::linear_set_pack12(false);
            gpu::linear_tune.p12_min_weights = old;
            gpu::linear_tune.p12_max_exc = old_exc;
            int packed = 0;
            for (const BlockRef& k : mp.ref().blk)
                for (const gpu::Mat* W : {&k.wqkvg, &k.wdb, &k.wo, &k.wqkv, &k.idx_wq, &k.idx_wkw, &k.w1, &k.w2, &k.gate_down, &k.up, &k.sw1, &k.sw2}) packed += W->w && gpu::mat_is_p12(*W);
            PassOut pk = run_pass(ck, mp.ref(), o, ids);
            check(packed > 0 && !memcmp(pk.h.data(), plain.h.data(), pk.h.size() * 4), "%d packed matrices: h of every row bit-identical to the plain-BF16 pass", packed);
            // T4b: the same with SEVERAL segments (decode-once buffer reused by every block of every segment)
            const CoreSet pown = mp.cores();
            const std::vector<u8> sp1 = mp.state_bytes(pown);
            mp.reset_cores(pown);
            Options o7; o7.segment = 7; o7.micro = 5;
            PassOut pk7 = run_pass(ck, mp.ref(), o7, ids);
            check(!memcmp(pk7.h.data(), plain.h.data(), pk7.h.size() * 4) && mp.state_bytes(pown) == sp1, "T4b [review] packed-12, segments of 7, micro 5: h and state bit-identical to one segment / plain BF16");
        }
    }

    // ---- U6 stale slot: child must die naming the slot
    printf("\nU6 slot-tag check (child process with fault 20, schedules 0 and 1):\n");
    for (int sched = 0; sched < 2; sched++) {
        const std::string out = g_exe + ".child.log";                  // next to the executable: never another build's log
        const std::string cmd = "\"\"" + g_exe + "\" --child-stale " + std::to_string(sched) + " > \"" + out + "\" 2>&1\"";
        const int rc = system(cmd.c_str());
        std::string txt;
        if (FILE* f = fopen(out.c_str(), "rb")) { char b[4096]; size_t k; while ((k = fread(b, 1, sizeof b, f)) > 0) txt.append(b, k); fclose(f); }
        check(rc != 0 && txt.find("stale slot") != std::string::npos, "child exit code %d, message: %s", rc, txt.substr(txt.find("fatal") == std::string::npos ? 0 : txt.find("fatal"), 160).c_str());
    }
    printf("\nU8 [review B] read error / short read (child processes, schedules 0 and 1): must die with a message, never compute:\n");
    for (int sched = 0; sched < 2; sched++)
        for (int kind = 0; kind < 2; kind++)
            for (int req : {0, 3}) {
                const std::string out = g_exe + ".child.log";
                const std::string cmd = "\"\"" + g_exe + "\" --child-ioerr " + std::to_string(sched) + " " + std::to_string(kind) + " " + std::to_string(req) + " > \"" + out + "\" 2>&1\"";
                const int rc = system(cmd.c_str());
                std::string txt;
                if (FILE* f = fopen(out.c_str(), "rb")) { char b[4096]; size_t k; while ((k = fread(b, 1, sizeof b, f)) > 0) txt.append(b, k); fclose(f); }
                const char* want = kind ? "short read" : "ReadFile";
                check(rc == 1 && txt.find(want) != std::string::npos && txt.find("no death") == std::string::npos, "schedule %d, %s at request %d: child exit code %d, message: %s", sched,
                      kind ? "short read" : "read error", req, rc, txt.substr(txt.find("fatal") == std::string::npos ? 0 : txt.find("fatal"), 150).c_str());
            }
    printf("\nU7 [review] VRAM reserve (child processes):\n");
    for (int kb : {0, 4096}) {     // the reserve = everything that is free, and free minus 4 MB (the tiny pass needs more)
        const std::string out = g_exe + ".child.log";
        const std::string cmd = "\"\"" + g_exe + "\" --child-reserve " + std::to_string(kb) + " > \"" + out + "\" 2>&1\"";
        const int rc = system(cmd.c_str());
        std::string txt;
        if (FILE* f = fopen(out.c_str(), "rb")) { char b[4096]; size_t k; while ((k = fread(b, 1, sizeof b, f)) > 0) txt.append(b, k); fclose(f); }
        check(rc != 0 && txt.find("reserve") != std::string::npos && txt.find("no death") == std::string::npos, "reserve = free VRAM - %d KB: child exit code %d, message: %s", kb, rc,
              txt.substr(txt.find("fatal") == std::string::npos ? 0 : txt.find("fatal"), 200).c_str());
    }
    printf("\nt_prefill: %d passed, %d FAILED\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
