// t_attn — self-checking test of src/gpu/attn.* against a scalar CPU implementation of docs/spec/04 (literal loops,
// double accumulators): LayerNorm, cache append, dense causal MQA attention, indexer scores, top-k with ties,
// sparse attention, B = 1 versus batches, reset / truncate / overwrite; FP8 caches and FP8 indexer query against a
// scalar quantiser, progressive reservation (growth across chunk boundaries, allocation hook), 300,000-token caches.
// Prints "ALL: PASS" and returns 0 on success.
// Build:  . .\env.ps1; Invoke-NcBuild t_attn.exe tests\t_attn.cpp src\gpu\attn.cpp src\gpu\cuda.cpp
// Usage: t_attn.exe [--noperf | --perfonly | --base | --adv | --lc [fp8|grow|big|huge|perf] | --rev | --real <dump dir>]
//   (no option) everything; --noperf: every correctness test; --perfonly: every measurement
//   --base  only the original module tests (fp32 caches, default options)
//   --adv   only the adversarial tests (namespace adv: independent model, operation fuzz, tie stress, peaked softmax)
//   --lc    only the long-context tests (namespace lc), or one group of them: fp8 (FP8 caches / query, both selection
//           kernels), grow (progressive reservation), big (300,000-token caches), perf (long-context measurements)
//           huge (on request only, not in --lc alone: caches of 1,048,576 tokens FP8 and 524,288 fp32, CPU reference)
//   --rev   only the review tests of the long-context work (namespace lcr: injected scores up to 1,048,576 positions,
//           growth at exactly the chunk boundary, a token attending to its dequantised self)
//   --real  only the comparison with dumps of the real checkpoint made with ref/ncref.py (see adv::real_check)
#include "../src/gpu/attn.h"
#include "../src/load/config.h"      // nc::ModelConfig: only the struct is used (no link dependency on src/load)
#include <algorithm>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
using namespace nc;

static int fails = 0;
#define EXPECT(c) do { if (!(c)) { printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); fails++; } } while (0)
static const double TOL = 1e-4;

struct Rng {
    u64 s;
    explicit Rng(u64 seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
    u64 next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    f32 uni() { return (f32)((next() >> 40) + 0.5) / 16777216.0f; }
    f32 uni(f32 a, f32 b) { return a + (b - a) * uni(); }
    f32 gauss() { f32 u1 = uni(), u2 = uni(); return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853f * u2); }
    int below(int n) { return (int)(next() % (u64)n); }
};

// err = max_i |got_i - ref_i| / (|ref_i| + rms(ref)) : relative to the element or to the vector's scale
static double err_scaled(const f32* got, const f32* ref, size_t n) {
    double ss = 0.0;
    for (size_t i = 0; i < n; i++) ss += (double)ref[i] * ref[i];
    const double rms = std::sqrt(ss / (double)(n ? n : 1));
    double worst = 0.0;
    for (size_t i = 0; i < n; i++) {
        if (!(got[i] == got[i])) return 1e30;
        worst = std::max(worst, std::fabs((double)got[i] - (double)ref[i]) / (std::fabs((double)ref[i]) + rms + 1e-30));
    }
    return worst;
}
static double max_abs_diff(const f32* a, const f32* b, size_t n) {
    double w = 0.0;
    for (size_t i = 0; i < n; i++) { if (!(a[i] == a[i])) return 1e30; w = std::max(w, std::fabs((double)a[i] - (double)b[i])); }
    return w;
}

// ------------------------------------------------------------------ scalar reference (spec 04)
static void ref_layernorm(const f32* x, const f32* w, const f32* b, f32* y, int n, f32 eps) {
    double mean = 0.0;
    for (int i = 0; i < n; i++) mean += x[i];
    mean /= n;
    double var = 0.0;
    for (int i = 0; i < n; i++) var += (x[i] - mean) * (x[i] - mean);
    var /= n;                                               // biased variance
    const double r = 1.0 / std::sqrt(var + (double)eps);
    for (int i = 0; i < n; i++) y[i] = (f32)((x[i] - mean) * r * w[i] + b[i]);
}

// the idx_topk highest scores, ties -> lower index first; returned in ascending index order
static std::vector<int> ref_topk(const std::vector<f32>& score, int k) {
    std::vector<int> idx(score.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return score[a] > score[b]; });
    idx.resize(k);
    std::sort(idx.begin(), idx.end());
    return idx;
}

struct RefAtt {
    gpu::AttDims d;
    std::vector<f32> knw, knb;
    std::vector<f32> K, V, IK;
    int len = 0;
    RefAtt(const gpu::AttDims& d_, std::vector<f32> w, std::vector<f32> b) : d(d_), knw(std::move(w)), knb(std::move(b)) {}
    void truncate(int n) { len = n; K.resize((size_t)n * d.head_dim); V.resize((size_t)n * d.head_dim); IK.resize((size_t)n * d.idx_dim); }
    // 6.2: K[p] = k, V[p] = v, IK[p] = LayerNorm_k(W_ik x)
    void append(const f32* qkv, const f32* ikw) {
        const int hd = d.head_dim, nq = d.heads * hd;
        K.insert(K.end(), qkv + nq, qkv + nq + hd);
        V.insert(V.end(), qkv + nq + hd, qkv + nq + 2 * hd);
        IK.resize((size_t)(len + 1) * d.idx_dim);
        ref_layernorm(ikw, knw.data(), knb.data(), IK.data() + (size_t)len * d.idx_dim, d.idx_dim, d.idx_eps);
        len++;
    }
    // indexer scores of the candidates 0..L-1 (3.3)
    std::vector<f32> scores(int L, const f32* ikw, const f32* iq) const {
        std::vector<f32> sc(L);
        const double wscale = 1.0 / std::sqrt((double)d.idx_dim * d.idx_heads);
        for (int j = 0; j < L; j++) {
            double s = 0.0;
            for (int g = 0; g < d.idx_heads; g++) {
                double dot = 0.0;
                for (int e = 0; e < d.idx_dim; e++) dot += (double)iq[g * d.idx_dim + e] * IK[(size_t)j * d.idx_dim + e];
                s += (double)ikw[d.idx_dim + g] * wscale * std::max(0.0, dot);
            }
            sc[j] = (f32)s + 0.0f;
        }
        return sc;
    }
    // attention of the token at position p (context L = p + 1; rows 0..p must have been appended) over the set S
    void attend_set(const std::vector<int>& S, const f32* qkv, f32* o) const {
        const int hd = d.head_dim;
        std::vector<double> lg(S.size()), acc(hd);
        for (int h = 0; h < d.heads; h++) {
            double m = -1e300;
            for (size_t x = 0; x < S.size(); x++) {
                double dot = 0.0;
                for (int e = 0; e < hd; e++) dot += (double)qkv[h * hd + e] * K[(size_t)S[x] * hd + e];
                lg[x] = dot / std::sqrt((double)hd);
                m = std::max(m, lg[x]);
            }
            double den = 0.0;
            std::fill(acc.begin(), acc.end(), 0.0);
            for (size_t x = 0; x < S.size(); x++) {
                const double w = std::exp(lg[x] - m);
                den += w;
                for (int e = 0; e < hd; e++) acc[e] += w * V[(size_t)S[x] * hd + e];
            }
            for (int e = 0; e < hd; e++) o[h * hd + e] = (f32)(acc[e] / den);
        }
    }
    // full rule of 6.2 for the token at position p ; optionally returns the scores and the selected set
    void attend(int p, const f32* qkv, const f32* ikw, const f32* iq, f32* o, std::vector<f32>* sc_out = nullptr, std::vector<int>* sel_out = nullptr) const {
        const int L = p + 1;
        NC_ASSERT(L <= len);
        std::vector<int> S;
        if (L <= d.idx_topk) {
            S.resize(L);
            std::iota(S.begin(), S.end(), 0);
        } else {
            std::vector<f32> sc = scores(L, ikw, iq);
            S = ref_topk(sc, d.idx_topk);
            if (sc_out) *sc_out = sc;
        }
        if (sel_out) *sel_out = S;
        attend_set(S, qkv, o);
    }
};

// ------------------------------------------------------------------ test data
struct Stream {
    gpu::AttDims d;
    int T;
    std::vector<f32> qnw, qnb, knw, knb;
    std::vector<f32> qkv, ikw, iq;      // [T][...]
};

// ties > 0: every `ties`-th token reuses the indexer-key projection of an earlier token (identical IK rows -> exactly
// equal scores), some queries are all-zero (every score 0) and some have all head weights zero.
static Stream make_stream(const gpu::AttDims& d, int T, u64 seed, int ties) {
    Stream s;
    s.d = d;
    s.T = T;
    Rng r(seed);
    s.qnw.resize(d.dim); s.qnb.resize(d.dim); s.knw.resize(d.idx_dim); s.knb.resize(d.idx_dim);
    for (auto& x : s.qnw) x = r.uni(0.5f, 1.5f);
    for (auto& x : s.qnb) x = 0.3f * r.gauss();
    for (auto& x : s.knw) x = r.uni(0.5f, 1.5f);
    for (auto& x : s.knb) x = 0.3f * r.gauss();
    const int qc = d.qkv_cols(), ic = d.ikw_cols(), iqc = d.iq_cols(), nq = d.heads * d.head_dim;
    s.qkv.resize((size_t)T * qc); s.ikw.resize((size_t)T * ic); s.iq.resize((size_t)T * iqc);
    for (int t = 0; t < T; t++) {
        f32* q = s.qkv.data() + (size_t)t * qc;
        f32* k = s.ikw.data() + (size_t)t * ic;
        f32* i = s.iq.data() + (size_t)t * iqc;
        const f32 qamp = (t % 11 == 7) ? 10.0f : 2.0f;                 // some very peaked softmaxes
        for (int x = 0; x < nq; x++) q[x] = qamp * r.gauss();
        for (int x = nq; x < qc; x++) q[x] = r.gauss();
        if (t % 13 == 9) for (int x = 0; x < nq; x++) q[x] = 0.0f;     // zero query: uniform attention
        if (t % 17 == 5) for (int x = 0; x < d.head_dim; x++) q[x] = 0.0f;   // head 0 only
        for (int x = 0; x < ic; x++) k[x] = r.gauss();
        for (int x = 0; x < iqc; x++) i[x] = r.gauss();
        if (ties > 0 && t > 0) {
            if (t % ties == 1) { const int src = r.below(t); memcpy(k, s.ikw.data() + (size_t)src * ic, sizeof(f32) * d.idx_dim); }
            if (t % 7 == 3) for (int x = 0; x < iqc; x++) i[x] = 0.0f;
            if (t % 7 == 5) for (int g = 0; g < d.idx_heads; g++) k[d.idx_dim + g] = 0.0f;
            if (t % 7 == 6) for (int g = 0; g < d.idx_heads; g++) k[d.idx_dim + g] = -std::fabs(k[d.idx_dim + g]);   // relu zeros win
        }
    }
    return s;
}

struct GpuStream {
    gpu::dptr qkv, ikw, iq, o;
    explicit GpuStream(const Stream& s) {
        qkv = gpu::upload_new(s.qkv); ikw = gpu::upload_new(s.ikw); iq = gpu::upload_new(s.iq);
        o = gpu::alloc_n<f32>((size_t)s.T * s.d.out_cols());
    }
    ~GpuStream() { gpu::release(qkv); gpu::release(ikw); gpu::release(iq); gpu::release(o); }
};

static void gstep(gpu::AttCore* a, const Stream& s, const GpuStream& g, int t, int B, bool with_iq = true) {
    const gpu::AttDims& d = s.d;
    gpu::attn_step(a, g.qkv + (size_t)t * d.qkv_cols() * 4, g.ikw + (size_t)t * d.ikw_cols() * 4,
                   with_iq ? g.iq + (size_t)t * d.iq_cols() * 4 : 0, g.o + (size_t)t * d.out_cols() * 4, B, t);
}

// ------------------------------------------------------------------ layernorm
static void test_layernorm() {
    const int f0 = fails;
    double worst = 0.0;
    struct Case { int B, n; };
    for (Case c : {Case{1, 3072}, Case{4, 3072}, Case{3, 96}, Case{2, 100}, Case{1, 7}, Case{5, 1}, Case{2, 257}, Case{1, 40000}}) {
        Rng r(100 + c.n + c.B);
        std::vector<f32> x((size_t)c.B * c.n), w(c.n), b(c.n), yr((size_t)c.B * c.n);
        for (auto& v : x) v = 3.0f * r.gauss() + 1.5f;
        for (auto& v : w) v = r.uni(0.5f, 1.5f);
        for (auto& v : b) v = r.gauss();
        if (c.B > 1) for (int i = 0; i < c.n; i++) x[(size_t)c.n + i] = 2.5f;       // constant row: var = 0 -> y = bias
        const f32 eps = c.n == 96 ? 1e-2f : 1e-6f;
        for (int bb = 0; bb < c.B; bb++) ref_layernorm(x.data() + (size_t)bb * c.n, w.data(), b.data(), yr.data() + (size_t)bb * c.n, c.n, eps);
        gpu::dptr dx = gpu::upload_new(x), dw = gpu::upload_new(w), db = gpu::upload_new(b), dy = gpu::alloc_n<f32>(x.size());
        gpu::fill8(dy, 0xFF, x.size() * 4);
        gpu::layernorm(dx, dw, db, dy, c.B, c.n, eps);
        auto y = gpu::download_vec<f32>(dy, x.size());
        gpu::layernorm(dx, dw, db, dx, c.B, c.n, eps);                                // in place
        auto y2 = gpu::download_vec<f32>(dx, x.size());
        for (int bb = 0; bb < c.B; bb++) {
            const double e = err_scaled(y.data() + (size_t)bb * c.n, yr.data() + (size_t)bb * c.n, c.n);
            worst = std::max(worst, e);
            EXPECT(e <= TOL);
        }
        if (c.B > 1 && c.n > 1) EXPECT(max_abs_diff(y.data() + c.n, b.data(), c.n) <= 1e-6);
        EXPECT(max_abs_diff(y.data(), y2.data(), x.size()) == 0.0);
        gpu::release(dx); gpu::release(dw); gpu::release(db); gpu::release(dy);
    }
    printf("layernorm vs scalar (B 1..5, n 1..40000, constant rows, in place): worst %.2e : %s\n", worst, fails == f0 ? "PASS" : "FAIL");
}

// ------------------------------------------------------------------ full sequence checks
// Runs the stream token by token (B = 1) and in batches, compares every output (or only the rows >= check_from) with
// the reference; in the sparse regime also the scores and the selected sets.
static void run_seq(const char* name, const gpu::AttDims& d, int T, u64 seed, int ties, int check_from = 0) {
    const int f0 = fails;
    Stream s = make_stream(d, T, seed, ties);
    const int qc = d.qkv_cols(), ic = d.ikw_cols(), iqc = d.iq_cols(), oc = d.out_cols();
    const int max_ctx = T + 3;
    gpu::AttCore* a = gpu::attn_create(d, s.qnw, s.qnb, s.knw, s.knb, max_ctx);
    GpuStream g(s);
    EXPECT(gpu::attn_len(a) == 0 && gpu::attn_max_ctx(a) == max_ctx);

    // reference
    RefAtt ref(d, s.knw, s.knb);
    std::vector<f32> oref((size_t)T * oc, 0.0f);
    std::vector<std::vector<f32>> sc_ref(T);
    std::vector<std::vector<int>> sel_ref(T);
    for (int t = 0; t < T; t++) {
        ref.append(s.qkv.data() + (size_t)t * qc, s.ikw.data() + (size_t)t * ic);
        if (t >= check_from)
            ref.attend(t, s.qkv.data() + (size_t)t * qc, s.ikw.data() + (size_t)t * ic, s.iq.data() + (size_t)t * iqc,
                       oref.data() + (size_t)t * oc, &sc_ref[t], &sel_ref[t]);
    }

    // (a) B = 1. In the sparse regime download scores + selection after every step and check them exactly.
    gpu::fill8(g.o, 0xFF, (size_t)T * oc * 4);
    double e_sc = 0.0;
    int sel_bad = 0, sel_vs_ref_bad = 0, n_sparse = 0;
    for (int t = 0; t < T; t++) {
        gstep(a, s, g, t, 1, t + 1 > d.idx_topk);            // iq = 0 while dense: must be accepted
        EXPECT(gpu::attn_len(a) == t + 1);
        if (t + 1 > d.idx_topk && t >= check_from) {
            n_sparse++;
            auto gsc = gpu::download_vec<f32>(gpu::attn_dbg_scores(a), t + 1);
            auto gsel = gpu::download_vec<i32>(gpu::attn_dbg_sel(a), d.idx_topk);
            e_sc = std::max(e_sc, err_scaled(gsc.data(), sc_ref[t].data(), t + 1));
            std::vector<int> want = ref_topk(gsc, d.idx_topk);        // brute force on the engine's own scores: exact
            for (int x = 0; x < d.idx_topk; x++) if (gsel[x] != want[x]) { sel_bad++; break; }
            for (int x = 0; x < d.idx_topk; x++) if (gsel[x] != sel_ref[t][x]) { sel_vs_ref_bad++; break; }
        }
    }
    auto o1 = gpu::download_vec<f32>(g.o, (size_t)T * oc);
    double e_o1 = 0.0;
    for (int t = check_from; t < T; t++) e_o1 = std::max(e_o1, err_scaled(o1.data() + (size_t)t * oc, oref.data() + (size_t)t * oc, oc));
    EXPECT(e_o1 <= TOL);
    EXPECT(e_sc <= TOL);
    EXPECT(sel_bad == 0);
    EXPECT(sel_vs_ref_bad == 0);
    // caches: K and V are copies (exact), IK is the LayerNorm
    auto gK = gpu::download_vec<f32>(gpu::attn_K(a), (size_t)T * d.head_dim);
    auto gV = gpu::download_vec<f32>(gpu::attn_V(a), (size_t)T * d.head_dim);
    auto gIK = gpu::download_vec<f32>(gpu::attn_IK(a), (size_t)T * d.idx_dim);
    EXPECT(max_abs_diff(gK.data(), ref.K.data(), gK.size()) == 0.0);
    EXPECT(max_abs_diff(gV.data(), ref.V.data(), gV.size()) == 0.0);
    double e_ik = 0.0;
    for (int t = 0; t < T; t++) e_ik = std::max(e_ik, err_scaled(gIK.data() + (size_t)t * d.idx_dim, ref.IK.data() + (size_t)t * d.idx_dim, d.idx_dim));
    EXPECT(e_ik <= TOL);
    // first token on an empty cache: softmax over one row -> every head returns V_0 exactly
    if (check_from == 0) {
        bool ok = true;
        for (int h = 0; h < d.heads; h++)
            for (int e = 0; e < d.head_dim; e++) ok = ok && o1[h * d.head_dim + e] == s.qkv[d.heads * d.head_dim + d.head_dim + e];
        EXPECT(ok);
    }

    // (b) reset, batches of 4 (ragged tail)
    gpu::attn_reset(a);
    EXPECT(gpu::attn_len(a) == 0);
    gpu::fill8(g.o, 0xFF, (size_t)T * oc * 4);
    for (int t = 0; t < T;) { int B = std::min(4, T - t); gstep(a, s, g, t, B); t += B; }
    EXPECT(gpu::attn_len(a) == T);
    auto o4 = gpu::download_vec<f32>(g.o, (size_t)T * oc);
    double e_o4 = 0.0, d_14 = 0.0;
    for (int t = check_from; t < T; t++) {
        e_o4 = std::max(e_o4, err_scaled(o4.data() + (size_t)t * oc, oref.data() + (size_t)t * oc, oc));
        d_14 = std::max(d_14, err_scaled(o4.data() + (size_t)t * oc, o1.data() + (size_t)t * oc, oc));
    }
    EXPECT(e_o4 <= TOL);
    EXPECT(d_14 <= 1e-5);

    // (c) reset, batch sizes 1,2,3,4,1,... (a batch of 4 straddles the dense/sparse boundary when idx_topk is 8)
    gpu::attn_reset(a);
    gpu::fill8(g.o, 0xFF, (size_t)T * oc * 4);
    for (int t = 0, i = 0; t < T; i++) { int B = std::min(1 + i % 4, T - t); gstep(a, s, g, t, B); t += B; }
    auto om = gpu::download_vec<f32>(g.o, (size_t)T * oc);
    double e_om = 0.0, d_1m = 0.0;
    for (int t = check_from; t < T; t++) {
        e_om = std::max(e_om, err_scaled(om.data() + (size_t)t * oc, oref.data() + (size_t)t * oc, oc));
        d_1m = std::max(d_1m, err_scaled(om.data() + (size_t)t * oc, o1.data() + (size_t)t * oc, oc));
    }
    EXPECT(e_om <= TOL);
    EXPECT(d_1m <= 1e-5);

    // (d) rollback: truncate the last `cutn` rows, append OTHER tokens there (taken from the start of the stream),
    //     once with attn_truncate + B = 1 and once by overwriting (pos0 < len) with one batch
    double e_tr = 0.0, e_ow = 0.0;
    const int cutn = std::min(3, T - 1);
    if (cutn >= 1 && T - cutn >= check_from) {
        const int keep = T - cutn;
        ref.truncate(keep);
        std::vector<f32> oalt((size_t)cutn * oc);
        for (int x = 0; x < cutn; x++) {      // token x of the stream re-used at position keep + x
            ref.append(s.qkv.data() + (size_t)x * qc, s.ikw.data() + (size_t)x * ic);
            ref.attend(keep + x, s.qkv.data() + (size_t)x * qc, s.ikw.data() + (size_t)x * ic, s.iq.data() + (size_t)x * iqc, oalt.data() + (size_t)x * oc);
        }
        gpu::dptr oo = gpu::alloc_n<f32>((size_t)cutn * oc);
        gpu::attn_truncate(a, keep);
        EXPECT(gpu::attn_len(a) == keep);
        gpu::fill8(oo, 0xFF, (size_t)cutn * oc * 4);
        for (int x = 0; x < cutn; x++)
            gpu::attn_step(a, g.qkv + (size_t)x * qc * 4, g.ikw + (size_t)x * ic * 4, g.iq + (size_t)x * iqc * 4, oo + (size_t)x * oc * 4, 1, keep + x);
        auto ot = gpu::download_vec<f32>(oo, (size_t)cutn * oc);
        for (int x = 0; x < cutn; x++) e_tr = std::max(e_tr, err_scaled(ot.data() + (size_t)x * oc, oalt.data() + (size_t)x * oc, oc));
        EXPECT(gpu::attn_len(a) == T);
        // put the original rows back by overwriting from `keep` in one batch: must reproduce the first run
        gpu::fill8(g.o + (size_t)keep * oc * 4, 0xFF, (size_t)cutn * oc * 4);
        gstep(a, s, g, keep, cutn);
        EXPECT(gpu::attn_len(a) == T);
        auto ow = gpu::download_vec<f32>(g.o + (size_t)keep * oc * 4, (size_t)cutn * oc);
        for (int x = 0; x < cutn; x++) e_ow = std::max(e_ow, err_scaled(ow.data() + (size_t)x * oc, oref.data() + (size_t)(keep + x) * oc, oc));
        EXPECT(e_tr <= TOL);
        EXPECT(e_ow <= TOL);
        gpu::release(oo);
    }

    printf("%-38s heads=%d hd=%d idx=%dx%d topk=%d T=%d : %s\n"
           "    vs scalar reference (criterion <= 1e-4): o(B=1) %.2e  o(B=4) %.2e  o(B=1..4) %.2e  IK %.2e  after truncate %.2e  after overwrite %.2e\n"
           "    GPU vs GPU: B4-B1 %.1e  mixed-B1 %.1e | sparse steps checked %d: scores %.2e, selection != brute force on GPU scores %d, != reference selection %d\n",
           name, d.heads, d.head_dim, d.idx_heads, d.idx_dim, d.idx_topk, T, fails == f0 ? "PASS" : "FAIL",
           e_o1, e_o4, e_om, e_ik, e_tr, e_ow, d_14, d_1m, n_sparse, e_sc, sel_bad, sel_vs_ref_bad);
    gpu::attn_destroy(a);
}

// Long contexts at Nano-like width: fill the cache in batches of 4, check only the rows listed (all of them near
// block-count / chunk-size boundaries or at the end). Also: several cores of the same shape share the scratch buffers.
static void run_long(const char* name, const gpu::AttDims& d, int T, u64 seed, int ties, std::vector<int> rows) {
    const int f0 = fails;
    Stream s = make_stream(d, T, seed, ties);
    const int qc = d.qkv_cols(), ic = d.ikw_cols(), iqc = d.iq_cols(), oc = d.out_cols();
    gpu::AttCore* a = gpu::attn_create(d, s.qnw, s.qnb, s.knw, s.knb, T);
    gpu::AttCore* a2 = gpu::attn_create(d, s.qnw, s.qnb, s.knw, s.knb, T);      // second core, same shape: shared scratch
    GpuStream g(s);
    gpu::dptr o2 = gpu::alloc_n<f32>((size_t)T * oc);
    RefAtt ref(d, s.knw, s.knb);
    for (int t = 0; t < T; t++) ref.append(s.qkv.data() + (size_t)t * qc, s.ikw.data() + (size_t)t * ic);
    gpu::fill8(g.o, 0xFF, (size_t)T * oc * 4);
    for (int t = 0; t < T;) {
        int B = std::min(4, T - t);
        gstep(a, s, g, t, B);
        // interleave the second core (a different sequence: the stream reversed in blocks) to prove the cores are independent
        gpu::attn_step(a2, g.qkv + (size_t)(T - t - B) * qc * 4, g.ikw + (size_t)(T - t - B) * ic * 4, g.iq + (size_t)(T - t - B) * iqc * 4,
                       o2 + (size_t)t * oc * 4, B, t);
        t += B;
    }
    auto o = gpu::download_vec<f32>(g.o, (size_t)T * oc);
    double e_o = 0.0, e_o1 = 0.0, e_sc = 0.0;
    int sel_bad = 0, sel_vs_ref = 0, nsp = 0;
    std::vector<f32> oref(oc);
    gpu::dptr otmp = gpu::alloc_n<f32>(oc);
    std::sort(rows.begin(), rows.end(), [](int x, int y) { return x > y; });   // descending: each check truncates to its row
    for (int t : rows) {
        if (t < 0 || t >= T) continue;
        std::vector<f32> scr;
        std::vector<int> selr;
        ref.attend(t, s.qkv.data() + (size_t)t * qc, s.ikw.data() + (size_t)t * ic, s.iq.data() + (size_t)t * iqc, oref.data(), &scr, &selr);
        e_o = std::max(e_o, err_scaled(o.data() + (size_t)t * oc, oref.data(), oc));
        // the same row again as a single-token step on a truncated cache (B = 1 path at this context length);
        // the rows above t stay in the buffers but are no longer visible
        gpu::attn_truncate(a, t);
        gpu::fill8(otmp, 0xFF, (size_t)oc * 4);
        gpu::attn_step(a, g.qkv + (size_t)t * qc * 4, g.ikw + (size_t)t * ic * 4, g.iq + (size_t)t * iqc * 4, otmp, 1, t);
        auto ob = gpu::download_vec<f32>(otmp, oc);
        e_o1 = std::max(e_o1, err_scaled(ob.data(), oref.data(), oc));
        if (t + 1 > d.idx_topk) {
            nsp++;
            auto gsc = gpu::download_vec<f32>(gpu::attn_dbg_scores(a), t + 1);
            auto gsel = gpu::download_vec<i32>(gpu::attn_dbg_sel(a), d.idx_topk);
            e_sc = std::max(e_sc, err_scaled(gsc.data(), scr.data(), t + 1));
            std::vector<int> want = ref_topk(gsc, d.idx_topk);
            for (int x = 0; x < d.idx_topk; x++) if (gsel[x] != want[x]) { sel_bad++; break; }
            for (int x = 0; x < d.idx_topk; x++) if (gsel[x] != selr[x]) { sel_vs_ref++; break; }
        }
    }
    EXPECT(e_o <= TOL);
    EXPECT(e_o1 <= TOL);
    EXPECT(e_sc <= TOL);
    EXPECT(sel_bad == 0);
    EXPECT(sel_vs_ref == 0);
    printf("%-38s heads=%d hd=%d idx=%dx%d topk=%d T=%d, %zu rows checked : %s\n"
           "    vs scalar reference: o(B=4 fill) %.2e  o(B=1 re-step) %.2e | sparse rows %d: scores %.2e, selection != brute force %d, != reference %d\n",
           name, d.heads, d.head_dim, d.idx_heads, d.idx_dim, d.idx_topk, T, rows.size(), fails == f0 ? "PASS" : "FAIL",
           e_o, e_o1, nsp, e_sc, sel_bad, sel_vs_ref);
    gpu::release(o2); gpu::release(otmp);
    gpu::attn_destroy(a); gpu::attn_destroy(a2);
}

// ------------------------------------------------------------------ performance (Nano dimensions)
static void perf() {
    gpu::AttDims d{3072, 16, 256, 4, 128, 2048, 1e-6f};
    const int max_ctx = 8192;
    Stream s = make_stream(d, 8, 777, 0);
    gpu::AttCore* a = gpu::attn_create(d, s.qnw, s.qnb, s.knw, s.knb, max_ctx);
    GpuStream g(s);
    const int qc = d.qkv_cols();
    auto fill_to = [&](int n) {                        // cache holds n rows afterwards
        while (gpu::attn_len(a) < n) {
            int B = std::min(4, n - gpu::attn_len(a));
            gpu::attn_step(a, g.qkv + (size_t)(gpu::attn_len(a) % 4) * qc * 4, g.ikw, g.iq, g.o, B, gpu::attn_len(a));
        }
    };
    printf("PERF attn_step Nano (16 heads x 256, 1 K/V head, indexer 4 x 128, topk 2048), cache capacity %d:\n", max_ctx);
    for (int L : {1, 64, 512, 2048, 2049, 4096, 8192}) {
        for (int B : {1, 4}) {
            if (B == 4 && L != 2048 && L != 8192) continue;
            fill_to(L - B);
            std::vector<double> queued, synced;
            for (int rep = 0; rep < 7; rep++) {
                const int N = L > 2048 ? 300 : 1000;
                gpu::sync();
                Timer t;
                for (int i = 0; i < N; i++) gpu::attn_step(a, g.qkv, g.ikw, g.iq, g.o, B, L - B);     // overwrites the last B rows
                gpu::sync();
                queued.push_back(t.us() / N);
                const int M = 100;
                Timer t2;
                for (int i = 0; i < M; i++) { gpu::attn_step(a, g.qkv, g.ikw, g.iq, g.o, B, L - B); gpu::sync(); }
                synced.push_back(t2.us() / M);
            }
            std::sort(queued.begin(), queued.end());
            std::sort(synced.begin(), synced.end());
            printf("PERF   L=%-5d B=%d (%s, %d launches) : %8.2f us/step queued without sync (median of 7; min %.2f), %7.1f us launch+sync\n",
                   L, B, L > d.idx_topk ? "sparse" : "dense ", L > d.idx_topk ? 8 : 2, queued[3], queued[0], synced[3]);
        }
    }
    // The engine's situation: 8 attention layers, each touched once per token, with gigabytes of weights read in
    // between (the K / V caches are then no longer in the GPU's L2 cache). Emulated with 8 cores of 2048 rows stepped
    // in turn; "cold" = a 256 MB buffer is overwritten before every round, the time of that flush is subtracted.
    {
        const int NL = 8, L = 2048;
        std::vector<gpu::AttCore*> cores;
        for (int i = 0; i < NL; i++) {
            cores.push_back(gpu::attn_create(d, s.qnw, s.qnb, s.knw, s.knb, L));
            for (int t = 0; t < L; t += 4) gpu::attn_step(cores[i], g.qkv + (size_t)((t / 4) % 4) * qc * 4, g.ikw, g.iq, g.o, 4, t);
        }
        gpu::sync();
        const size_t JB = 256u << 20;
        gpu::dptr junk = gpu::alloc(JB);
        std::vector<double> hot, fl, cold;
        for (int rep = 0; rep < 31; rep++) {
            { Timer t; for (int r = 0; r < 20; r++) for (auto* c : cores) gpu::attn_step(c, g.qkv, g.ikw, g.iq, g.o, 1, L - 1); gpu::sync(); hot.push_back(t.us() / (20 * NL)); }
            { gpu::sync(); Timer t; gpu::fill8(junk, (u8)rep, JB); gpu::sync(); fl.push_back(t.us()); }
            { gpu::sync(); Timer t; gpu::fill8(junk, (u8)(rep + 1), JB); for (auto* c : cores) gpu::attn_step(c, g.qkv, g.ikw, g.iq, g.o, 1, L - 1); gpu::sync(); cold.push_back(t.us()); }
        }
        std::sort(hot.begin(), hot.end()); std::sort(fl.begin(), fl.end()); std::sort(cold.begin(), cold.end());
        printf("PERF   L=2048 B=1, 8 cores in turn : %.2f us/step queued (hot) ; %.2f us/step with the L2 cache flushed before each round of 8 "
               "(median flush+8 steps+sync %.0f us - median flush+sync %.0f us, /8)\n",
               hot[15], (cold[15] - fl[15]) / NL, cold[15], fl[15]);
        gpu::release(junk);
        for (auto* c : cores) gpu::attn_destroy(c);
    }
    // layernorm of the indexer query path
    {
        std::vector<f32> x(4 * 3072, 1.0f);
        Rng r(5);
        for (auto& v : x) v = r.gauss();
        gpu::dptr dx = gpu::upload_new(x), dy = gpu::alloc_n<f32>(x.size());
        gpu::layernorm(dx, gpu::attn_qn_w(a), gpu::attn_qn_b(a), dy, 1, 3072, 1e-6f);     // first call compiles the kernel
        for (int B : {1, 4}) {
            gpu::sync();
            const int N = 2000;
            Timer t;
            for (int i = 0; i < N; i++) gpu::layernorm(dx, gpu::attn_qn_w(a), gpu::attn_qn_b(a), dy, B, 3072, 1e-6f);
            gpu::sync();
            printf("PERF   layernorm n=3072 B=%d : %.2f us queued without sync\n", B, t.us() / N);
        }
        gpu::release(dx); gpu::release(dy);
    }
    auto o = gpu::download_vec<f32>(g.o, d.out_cols());
    bool ok = true;
    for (f32 v : o) ok = ok && v == v;
    EXPECT(ok);
    gpu::attn_destroy(a);
}

// A stand-in for nc::ModelConfig (src/load/config.h): only the members the DESIGN.md constructor reads.
struct FakeCfg {
    int dim = 96, att_heads = 2, att_head_dim = 32, idx_heads = 2, idx_dim = 32, idx_topk = 2048;
    f32 idx_eps = 1e-6f, norm_eps = 1e-5f;
};

static gpu::AttCore* tiny_core(int topk, int max_ctx, Stream* out) {
    gpu::AttDims d{96, 2, 32, 2, 32, topk, 1e-6f};
    *out = make_stream(d, 16, 4711, 0);
    return gpu::attn_create(d, out->qnw, out->qnb, out->knw, out->knb, max_ctx);
}

// Child mode: perform one invalid call; the module must die() (exit code 1). Reaching the end is the failure.
static int child_die(const char* what) {
    gpu::init();
    Stream s;
    if (!strcmp(what, "gap")) {            // rows must be appended without a gap
        gpu::AttCore* a = tiny_core(2048, 32, &s);
        GpuStream g(s);
        gstep(a, s, g, 0, 1);
        gpu::attn_step(a, g.qkv, g.ikw, g.iq, g.o, 1, 2);
    } else if (!strcmp(what, "cap")) {     // capacity
        gpu::AttCore* a = tiny_core(2048, 6, &s);
        GpuStream g(s);
        gstep(a, s, g, 0, 4);
        gstep(a, s, g, 4, 3);
    } else if (!strcmp(what, "noiq")) {    // sparse regime without indexer queries
        gpu::AttCore* a = tiny_core(4, 32, &s);
        GpuStream g(s);
        gstep(a, s, g, 0, 4, false);
        gstep(a, s, g, 4, 1, false);
    } else if (!strcmp(what, "trunc")) {
        gpu::AttCore* a = tiny_core(2048, 32, &s);
        GpuStream g(s);
        gstep(a, s, g, 0, 2);
        gpu::attn_truncate(a, 3);
    } else if (!strcmp(what, "b5")) {
        gpu::AttCore* a = tiny_core(2048, 32, &s);
        GpuStream g(s);
        gstep(a, s, g, 0, 5);
    } else if (!strcmp(what, "knorm")) {   // wrong k_norm size
        gpu::AttDims d{96, 2, 32, 2, 32, 2048, 1e-6f};
        std::vector<f32> w(96, 1.0f), k(31, 1.0f);
        gpu::attn_create(d, w, w, k, k, 8);
    }
    gpu::sync();
    printf("child '%s': NOT dead\n", what);
    return 0;
}

static void test_fatal_inputs(const char* exe) {
    const int f0 = fails;
    int n = 0;
    for (const char* what : {"gap", "cap", "noiq", "trunc", "b5", "knorm"}) {
        std::string cmd = strf("\"\"%s\" --child-die %s >NUL 2>&1\"", exe, what);
        const int rc = system(cmd.c_str());
        if (rc != 1) { printf("FAIL invalid input '%s' did not die (exit code %d)\n", what, rc); fails++; }
        n++;
    }
    printf("invalid inputs die with exit code 1 (%d cases, child processes): %s\n", n, fails == f0 ? "PASS" : "FAIL");
}

static void test_design_signature() {
    const int f0 = fails;
    FakeCfg cfg;
    std::vector<f32> w(cfg.dim, 1.0f), b(cfg.dim, 0.5f), kw(cfg.idx_dim, 1.0f), kb(cfg.idx_dim, 0.0f);
    gpu::AttCore* a = gpu::attn_create(cfg, w, b, kw, kb, 16);          // attn_create(const ModelConfig&, ...) of DESIGN.md
    const gpu::AttDims& d = gpu::attn_dims(a);
    EXPECT(d.dim == 96 && d.heads == 2 && d.head_dim == 32 && d.idx_heads == 2 && d.idx_dim == 32 && d.idx_topk == 2048 && d.idx_eps == 1e-6f);
    auto gw = gpu::download_vec<f32>(gpu::attn_qn_w(a), cfg.dim);
    auto gb = gpu::download_vec<f32>(gpu::attn_qn_b(a), cfg.dim);
    EXPECT(gw == w && gb == b);
    gpu::attn_destroy(a);
    printf("DESIGN.md constructor (config struct) + attn_qn_w / attn_qn_b: %s\n", fails == f0 ? "PASS" : "FAIL");
}

// =====================================================================================================================
// ADVERSARIAL TESTS. Independent of RefAtt / make_stream / run_seq above: its own model
// of spec 04 (a plain list of cached tokens, everything recomputed from them), its own top-k, its own data.
// =====================================================================================================================
namespace adv {

struct Tok { std::vector<f32> qkv, ikw, iq; };

struct Model {
    gpu::AttDims d;
    std::vector<f32> knw, knb;
    std::vector<Tok> rows;                      // row j = the token cached at position j
    std::vector<std::vector<double>> ik;        // its indexer key (spec 04 §3.1)
    void cut(int n) { rows.resize(n); ik.resize(n); }
    void push(const Tok& t) {
        const int n = d.idx_dim;
        double mean = 0.0, var = 0.0;
        for (int e = 0; e < n; e++) mean += t.ikw[e];
        mean /= n;
        for (int e = 0; e < n; e++) var += (t.ikw[e] - mean) * (t.ikw[e] - mean);
        var /= n;
        std::vector<double> y(n);
        for (int e = 0; e < n; e++) y[e] = (t.ikw[e] - mean) / std::sqrt(var + (double)d.idx_eps) * knw[e] + knb[e];
        rows.push_back(t);
        ik.push_back(std::move(y));
    }
    // §3.3 : score of the candidates 0..L-1 for the query token q
    std::vector<f32> scores(int L, const Tok& q) const {
        std::vector<f32> sc(L);
        const int ID = d.idx_dim, IH = d.idx_heads;
        for (int j = 0; j < L; j++) {
            double s = 0.0;
            for (int g = 0; g < IH; g++) {
                double dot = 0.0;
                for (int e = 0; e < ID; e++) dot += (double)q.iq[g * ID + e] * ik[j][e];
                if (dot > 0.0) s += (double)q.ikw[ID + g] / std::sqrt((double)ID * IH) * dot;
            }
            sc[j] = (f32)s;
        }
        return sc;
    }
    // §2.3 over the visible set S
    void attend(const Tok& q, const std::vector<int>& S, f32* o) const {
        const int hd = d.head_dim, nq = d.heads * hd;
        std::vector<double> l(S.size()), acc(hd);
        for (int h = 0; h < d.heads; h++) {
            double mx = -1e300;
            for (size_t x = 0; x < S.size(); x++) {
                const f32* K = rows[S[x]].qkv.data() + nq;
                double dot = 0.0;
                for (int e = 0; e < hd; e++) dot += (double)q.qkv[h * hd + e] * K[e];
                l[x] = dot / std::sqrt((double)hd);
                mx = std::max(mx, l[x]);
            }
            double Z = 0.0;
            std::fill(acc.begin(), acc.end(), 0.0);
            for (size_t x = 0; x < S.size(); x++) {
                const double p = std::exp(l[x] - mx);
                const f32* V = rows[S[x]].qkv.data() + nq + hd;
                Z += p;
                for (int e = 0; e < hd; e++) acc[e] += p * V[e];
            }
            for (int e = 0; e < hd; e++) o[h * hd + e] = (f32)(acc[e] / Z);
        }
    }
};

// the k highest scores, equal scores -> lower index; ascending. (threshold by nth_element, then one ordered sweep)
static std::vector<int> pick(const std::vector<f32>& sc, int k) {
    std::vector<f32> c(sc);
    std::nth_element(c.begin(), c.begin() + (k - 1), c.end(), [](f32 a, f32 b) { return a > b; });
    const f32 thr = c[k - 1];
    int need = k;
    for (f32 v : sc) if (v > thr) need--;
    std::vector<int> out;
    for (int j = 0; j < (int)sc.size(); j++) {
        if (sc[j] > thr) out.push_back(j);
        else if (sc[j] == thr && need > 0) { out.push_back(j); need--; }
    }
    return out;
}

struct Eng {
    gpu::AttDims d;
    gpu::AttCore* a;
    int max_ctx;
    gpu::dptr dq, dk, di, dout;
    Eng(const gpu::AttDims& d_, const std::vector<f32>& knw, const std::vector<f32>& knb, int max_ctx_) : d(d_), max_ctx(max_ctx_) {
        std::vector<f32> qw(d.dim, 1.0f), qb(d.dim, 0.0f);
        a = gpu::attn_create(d, qw, qb, knw, knb, max_ctx);
        dq = gpu::alloc_n<f32>((size_t)NC_MAX_B * d.qkv_cols());
        dk = gpu::alloc_n<f32>((size_t)NC_MAX_B * d.ikw_cols());
        di = gpu::alloc_n<f32>((size_t)NC_MAX_B * d.iq_cols());
        dout = gpu::alloc_n<f32>((size_t)NC_MAX_B * d.out_cols());
    }
    ~Eng() { gpu::release(dq); gpu::release(dk); gpu::release(di); gpu::release(dout); gpu::attn_destroy(a); }
    Eng(const Eng&) = delete;
    // one attn_step; o [B][oc]. When a row of the batch has a context > idx_topk: its scores [L] and selection [topk].
    void step(const std::vector<Tok>& toks, int pos0, std::vector<f32>& o, std::vector<std::vector<f32>>& sc,
              std::vector<std::vector<i32>>& sel, bool pass_iq) {
        const int B = (int)toks.size();
        std::vector<f32> q, k, i;
        for (const Tok& t : toks) { q.insert(q.end(), t.qkv.begin(), t.qkv.end()); k.insert(k.end(), t.ikw.begin(), t.ikw.end()); i.insert(i.end(), t.iq.begin(), t.iq.end()); }
        gpu::upload_vec(dq, q); gpu::upload_vec(dk, k); gpu::upload_vec(di, i);
        gpu::fill8(dout, 0xFF, (size_t)NC_MAX_B * d.out_cols() * 4);          // NaN: an unwritten output fails
        gpu::attn_step(a, dq, dk, pass_iq ? di : 0, dout, B, pos0);
        o = gpu::download_vec<f32>(dout, (size_t)B * d.out_cols());
        sc.assign(B, {}); sel.assign(B, {});
        for (int b = 0; b < B; b++) {
            const int L = pos0 + b + 1;
            if (L <= d.idx_topk) continue;
            sc[b] = gpu::download_vec<f32>(gpu::attn_dbg_scores(a) + (size_t)b * max_ctx * 4, L);
            sel[b] = gpu::download_vec<i32>(gpu::attn_dbg_sel(a) + (size_t)b * d.idx_topk * 4, d.idx_topk);
        }
    }
};

struct Stats {
    double e_o = 0.0, e_sc = 0.0;
    int rows = 0, sparse = 0, sel_bad = 0, sel_ref_diff = 0, steps = 0, mixed = 0;
};

// Applies one batch at pos0 to the model and to the engine and checks every row of it.
static void apply(Eng& e, Model& m, const std::vector<Tok>& toks, int pos0, Stats& st, bool check, bool pass_iq = true) {
    const gpu::AttDims& d = e.d;
    const int B = (int)toks.size(), oc = d.out_cols();
    m.cut(pos0);
    for (const Tok& t : toks) m.push(t);
    std::vector<f32> o;
    std::vector<std::vector<f32>> sc;
    std::vector<std::vector<i32>> sel;
    e.step(toks, pos0, o, sc, sel, pass_iq);
    st.steps++;
    if (pos0 + 1 <= d.idx_topk && pos0 + B > d.idx_topk) st.mixed++;       // the batch straddles the dense/sparse boundary
    if (!check) return;
    std::vector<f32> oref(oc);
    for (int i = 0; i < B; i++) {
        const int L = pos0 + i + 1;
        std::vector<int> S;
        if (L <= d.idx_topk) {
            S.resize(L);
            std::iota(S.begin(), S.end(), 0);
        } else {
            const std::vector<f32> ref = m.scores(L, toks[i]);
            st.e_sc = std::max(st.e_sc, err_scaled(sc[i].data(), ref.data(), L));
            S = pick(sc[i], d.idx_topk);                                   // exact top-k of the engine's own scores
            bool same = true;
            for (int x = 0; x < d.idx_topk; x++) same = same && sel[i][x] == S[x];
            if (!same) st.sel_bad++;
            if (pick(ref, d.idx_topk) != S) st.sel_ref_diff++;
            st.sparse++;
        }
        m.attend(toks[i], S, oref.data());
        st.e_o = std::max(st.e_o, err_scaled(o.data() + (size_t)i * oc, oref.data(), oc));
        st.rows++;
    }
}

struct Gen {
    gpu::AttDims d;
    Rng r;
    std::vector<std::vector<f32>> pool;     // a few indexer-key projections shared by many tokens -> exactly equal scores
    f32 pool_p;
    Gen(const gpu::AttDims& d_, u64 seed, int npool, f32 pool_p_) : d(d_), r(seed), pool_p(pool_p_) {
        for (int i = 0; i < npool; i++) { std::vector<f32> k(d.idx_dim); for (auto& x : k) x = r.gauss(); pool.push_back(k); }
    }
    void norms(std::vector<f32>& w, std::vector<f32>& b) {
        w.resize(d.idx_dim); b.resize(d.idx_dim);
        for (auto& x : w) x = r.uni(0.5f, 1.5f) * (r.uni() < 0.2f ? -1.0f : 1.0f);
        for (auto& x : b) x = 0.4f * r.gauss();
    }
    Tok tok() {
        Tok t;
        const int nq = d.heads * d.head_dim;
        t.qkv.resize(d.qkv_cols()); t.ikw.resize(d.ikw_cols()); t.iq.resize(d.iq_cols());
        const f32 u = r.uni(), amp = u < 0.1f ? 0.0f : u < 0.3f ? 12.0f : 2.0f;
        for (int x = 0; x < nq; x++) t.qkv[x] = amp * r.gauss();
        for (int x = nq; x < d.qkv_cols(); x++) t.qkv[x] = r.gauss();
        for (auto& x : t.ikw) x = r.gauss();
        if (!pool.empty() && r.uni() < pool_p) { const auto& k = pool[r.next() % pool.size()]; std::copy(k.begin(), k.end(), t.ikw.begin()); }
        const f32 w = r.uni();
        for (int g = 0; g < d.idx_heads; g++) {
            f32& x = t.ikw[d.idx_dim + g];
            if (w < 0.08f) x = 0.0f; else if (w < 0.25f) x = -std::fabs(x); else if (w < 0.4f) x = std::fabs(x);
        }
        for (auto& x : t.iq) x = r.gauss();
        if (r.uni() < 0.08f) for (auto& x : t.iq) x = 0.0f;
        return t;
    }
};

static bool caches_ok(Eng& e, const Model& m) {
    const gpu::AttDims& d = e.d;
    const int n = (int)m.rows.size(), hd = d.head_dim, nq = d.heads * hd;
    if (gpu::attn_len(e.a) != n) return false;
    if (n == 0) return true;
    auto K = gpu::download_vec<f32>(gpu::attn_K(e.a), (size_t)n * hd);
    auto V = gpu::download_vec<f32>(gpu::attn_V(e.a), (size_t)n * hd);
    auto IK = gpu::download_vec<f32>(gpu::attn_IK(e.a), (size_t)n * d.idx_dim);
    bool ok = true;
    for (int j = 0; j < n && ok; j++) {
        for (int x = 0; x < hd; x++) ok = ok && K[(size_t)j * hd + x] == m.rows[j].qkv[nq + x] && V[(size_t)j * hd + x] == m.rows[j].qkv[nq + hd + x];
        std::vector<f32> want(m.ik[j].begin(), m.ik[j].end());
        ok = ok && err_scaled(IK.data() + (size_t)j * d.idx_dim, want.data(), d.idx_dim) <= TOL;
    }
    return ok;
}

// ---- test 1: random operation sequences on two cores that share the scratch buffers ---------------------------------
// append with B = 1..4, overwrite of the last rows (pos0 < len), truncate, reset, wrap back when the capacity is
// reached: the context keeps crossing idx_topk in both directions, batches straddle the dense/sparse boundary, stale
// rows stay in the buffers behind the logical length. Every output row is checked.
static void fuzz_ops(const char* name, const gpu::AttDims& d, int max_ctx, int n_ops, u64 seed, int npool) {
    const int f0 = fails;
    Gen gen(d, seed, npool, 0.6f);
    std::vector<f32> knw, knb;
    gen.norms(knw, knb);
    Eng e0(d, knw, knb, max_ctx), e1(d, knw, knb, max_ctx);
    Model m0{d, knw, knb, {}, {}}, m1{d, knw, knb, {}, {}};
    Stats st;
    Rng& r = gen.r;
    int n_trunc = 0, n_over = 0, n_reset = 0;
    for (int op = 0; op < n_ops; op++) {
        const bool first = r.uni() < 0.5f;
        Eng& e = first ? e0 : e1;
        Model& m = first ? m0 : m1;
        const int len = (int)m.rows.size();
        const f32 u = r.uni();
        if (u < 0.03f) { gpu::attn_reset(e.a); m.cut(0); n_reset++; continue; }
        if (u < 0.12f) { const int nl = len - (int)(r.next() % (u64)(std::min(len, 6) + 1)); gpu::attn_truncate(e.a, nl); m.cut(nl); n_trunc++; continue; }
        const int B = 1 + (int)(r.next() % 4);
        int pos0 = len;
        if (r.uni() < 0.25f) { pos0 = len - (int)(r.next() % (u64)(std::min(len, 3) + 1)); if (pos0 < len) n_over++; }
        if (pos0 + B > max_ctx) {                         // full: roll back to a random earlier length
            pos0 = (int)(r.next() % (u64)(max_ctx / 2));
            gpu::attn_truncate(e.a, pos0);
            n_trunc++;
        }
        std::vector<Tok> toks;
        for (int b = 0; b < B; b++) toks.push_back(gen.tok());
        const bool dense_only = pos0 + B <= d.idx_topk;
        apply(e, m, toks, pos0, st, true, !(dense_only && r.uni() < 0.5f));
        EXPECT(gpu::attn_len(e.a) == pos0 + B);
    }
    EXPECT(st.e_o <= TOL);
    EXPECT(st.e_sc <= TOL);
    EXPECT(st.sel_bad == 0);
    EXPECT(caches_ok(e0, m0));
    EXPECT(caches_ok(e1, m1));
    EXPECT(st.sparse > 0 && st.mixed > 0 && n_over > 0 && n_trunc > 0);       // the run did exercise what it claims
    printf("ADV ops fuzz %-10s heads=%d hd=%d idx=%dx%d topk=%d ctx=%d : %s   %d steps on 2 cores (%d rows, %d sparse, %d straddling batches, %d overwrites, "
           "%d truncates, %d resets): o %.2e, scores %.2e, selection != exact top-k of the GPU scores %d (differs from the double model's: %d)\n",
           name, d.heads, d.head_dim, d.idx_heads, d.idx_dim, d.idx_topk, max_ctx, fails == f0 ? "PASS" : "FAIL",
           st.steps, st.rows, st.sparse, st.mixed, n_over, n_trunc, n_reset, st.e_o, st.e_sc, st.sel_bad, st.sel_ref_diff);
}

// ---- test 2: long fill with only a handful of distinct indexer keys --------------------------------------------------
// Every score is one of `npool` values, so the top-k cut always falls inside a huge group of exactly equal scores that
// is spread over all the selection threads; the selected set is then fully determined by the tie rule and must equal
// the model's (no rounding ambiguity). Random batch sizes; rows are checked around idx_topk, at the end and sampled.
static void long_ties(const char* name, const gpu::AttDims& d, int T, u64 seed, int npool) {
    const int f0 = fails;
    Gen gen(d, seed, npool, 1.0f);
    std::vector<f32> knw, knb;
    gen.norms(knw, knb);
    Eng e(d, knw, knb, T + 5);
    Model m{d, knw, knb, {}, {}};
    Stats st;
    Rng& r = gen.r;
    for (int t = 0, step = 0; t < T; step++) {
        int B = std::min(1 + (int)(r.next() % 4), T - t);
        if (t < d.idx_topk && t + B >= d.idx_topk) {       // make the batch that reaches idx_topk straddle it
            const int need = d.idx_topk - t + 1;           // rows up to context idx_topk + 1
            B = need <= 4 ? std::max(B, need) : d.idx_topk - t - 1;
            B = std::min(B, T - t);
        }
        std::vector<Tok> toks;
        for (int b = 0; b < B; b++) toks.push_back(gen.tok());
        const bool near_cut = t + B >= d.idx_topk - 5 && t <= d.idx_topk + 9;
        apply(e, m, toks, t, st, near_cut || t + B >= T - 10 || step % 97 == 0);
        t += B;
    }
    // overwrite the tail with a different batch, then a single token on top
    {
        std::vector<Tok> toks;
        for (int b = 0; b < 3; b++) toks.push_back(gen.tok());
        apply(e, m, toks, T - 3, st, true);
        gpu::attn_truncate(e.a, T - 1);
        apply(e, m, {gen.tok()}, T - 1, st, true);
    }
    EXPECT(st.e_o <= TOL);
    EXPECT(st.e_sc <= TOL);
    EXPECT(st.sel_bad == 0);
    EXPECT(st.sel_ref_diff == 0);
    EXPECT(st.mixed > 0 || d.idx_topk >= T);
    EXPECT(caches_ok(e, m));
    printf("ADV long ties %-9s heads=%d hd=%d idx=%dx%d topk=%d T=%d, %d distinct indexer keys : %s   %d rows checked (%d sparse, %d straddling batches): "
           "o %.2e, scores %.2e, selection != exact top-k %d, != model %d\n",
           name, d.heads, d.head_dim, d.idx_heads, d.idx_dim, d.idx_topk, T, npool, fails == f0 ? "PASS" : "FAIL",
           st.rows, st.sparse, st.mixed, st.e_o, st.e_sc, st.sel_bad, st.sel_ref_diff);
}

// ---- test 3: one-hot and split softmaxes, and a causality trap -------------------------------------------------------
// Queries that are a large multiple of one cached key: head h must return the value of exactly that row, wherever its
// partial block is and whether the row comes from the cache or from the current batch. Two rows with the same key far
// apart must share the weight exactly. A query aimed at a LATER row of the same batch (already in the buffers when
// the step runs) must not see it.
static void peaked(const char* name, const gpu::AttDims& d, int L0, u64 seed) {
    const int f0 = fails;
    Gen gen(d, seed, 0, 0.0f);
    std::vector<f32> knw, knb;
    gen.norms(knw, knb);
    const int hd = d.head_dim, nq = d.heads * hd, oc = d.out_cols();
    NC_ASSERT(L0 + 4 <= d.idx_topk && L0 >= 40);
    Eng e(d, knw, knb, L0 + 8);
    Model m{d, knw, knb, {}, {}};
    Stats st;
    std::vector<Tok> all;
    for (int t = 0; t < L0 + 4; t++) all.push_back(gen.tok());
    std::copy(all[3].qkv.begin() + nq, all[3].qkv.begin() + nq + hd, all[L0 - 2].qkv.begin() + nq);    // K[L0-2] == K[3], V differ
    const f32 gains[6] = {1e4f, 300.0f, 1e3f, 30.0f, 3e3f, 1e2f};
    int future_rows = 0;
    double e_onehot = 0.0;
    std::vector<std::pair<int, int>> onehot;     // (output row index within the batch * heads + head, expected row)
    for (int i = 0; i < 4; i++) {
        Tok& q = all[L0 + i];
        for (int h = 0; h < d.heads; h++) {
            int target;
            switch (h % 6) {
                case 0: target = (int)(gen.r.next() % (u64)L0); break;          // a cached row, any block
                case 1: target = L0 + i; break;                                  // the token itself (read from the batch)
                case 2: target = i > 0 ? L0 + i - 1 : 0; break;                  // an earlier row of the same batch
                case 3: target = 3; break;                                       // duplicated key: 50/50 with row L0-2
                case 4: target = i < 3 ? L0 + i + 1 : L0 - 1; if (i < 3) future_rows++; break;   // a FUTURE row of the batch
                default: target = (h * 37) % L0; break;
            }
            const f32 g = gains[(h + i) % 6];
            for (int x = 0; x < hd; x++) q.qkv[h * hd + x] = g * all[target].qkv[nq + x];
            if (h % 6 != 3 && h % 6 != 4 && target != 3 && target != L0 - 2) onehot.push_back({i * d.heads + h, target});
        }
    }
    for (int t = 0; t < L0;) { int B = std::min(4, L0 - t); apply(e, m, std::vector<Tok>(all.begin() + t, all.begin() + t + B), t, st, false); t += B; }
    {   // the batch of 4, checked against the model, and the one-hot heads directly against V of the target row
        std::vector<Tok> toks(all.begin() + L0, all.begin() + L0 + 4);
        apply(e, m, toks, L0, st, true, false);
        auto o = gpu::download_vec<f32>(e.dout, (size_t)4 * oc);
        if (hd >= 16)                           // with |K|^2 >= ~16 a gain >= 30 separates the target by tens of logits
            for (auto [oh, target] : onehot)
                e_onehot = std::max(e_onehot, err_scaled(o.data() + (size_t)oh * hd, all[target].qkv.data() + nq + hd, hd));
    }
    // the same four tokens one by one must give the same result
    gpu::attn_truncate(e.a, L0);
    for (int i = 0; i < 4; i++) apply(e, m, {all[L0 + i]}, L0 + i, st, true);
    EXPECT(st.e_o <= TOL);
    EXPECT(e_onehot <= 1e-5);
    EXPECT(future_rows > 0 || d.heads < 5);
    printf("ADV peaked %-10s heads=%d hd=%d L=%d..%d : %s   o %.2e vs model (%d rows) ; one-hot heads vs V[target] %.2e (%zu heads) ; %d heads aimed at a future batch row\n",
           name, d.heads, hd, L0 + 1, L0 + 4, fails == f0 ? "PASS" : "FAIL", st.e_o, st.rows, e_onehot, onehot.size(), future_rows);
}

// ---- test 4: shapes whose kernels are near the 48 KB shared-memory limit of a block ---------------------------------
// Found in review: with the original rule (q in shared memory whenever heads*head_dim <= 8192) the first three did not
// even compile ("attn_part uses too much shared data") and attn_create died. Dense steps, checked against the model.
static void big_shapes() {
    const int f0 = fails;
    struct C { gpu::AttDims d; int max_ctx; };
    const C cs[] = {
        {{16, 32, 256, 2, 32, 8192, 1e-6f}, 8200},      // 32 KB of q + 16 KB of logits
        {{16, 16, 512, 2, 32, 16384, 1e-6f}, 16400},
        {{16, 64, 128, 2, 32, 4096, 1e-6f}, 4100},
        {{16, 64, 100, 3, 20, 1 << 20, 1e-6f}, 300},    // idx_topk far above the capacity
        {{16, 8, 1024, 4, 128, 16000, 1e-6f}, 20000},   // JMAX 256
        {{16, 1, 8192, 1, 8192, 2048, 1e-6f}, 64},      // the largest q and indexer query the kernels accept in shared memory
        {{16, 47, 174, 2, 32, 3000, 1e-6f}, 3100},      // 8178 q values: just under the old threshold
    };
    double worst = 0.0;
    int n = 0;
    for (const C& c : cs) {
        Gen gen(c.d, 600 + n, 0, 0.0f);
        std::vector<f32> knw, knb;
        gen.norms(knw, knb);
        Eng e(c.d, knw, knb, c.max_ctx);
        Model m{c.d, knw, knb, {}, {}};
        Stats st;
        for (int t = 0; t < 22;) {
            const int B = std::min(1 + (int)(gen.r.next() % 4), 22 - t);
            std::vector<Tok> toks;
            for (int b = 0; b < B; b++) toks.push_back(gen.tok());
            apply(e, m, toks, t, st, true, B & 1);
            t += B;
        }
        EXPECT(st.e_o <= TOL);
        EXPECT(caches_ok(e, m));
        worst = std::max(worst, st.e_o);
        n++;
    }
    printf("ADV big shapes: %d shapes at the shared-memory limits (32x256 topk 8192, 16x512 topk 16384, 64x128 topk 4096, 1x8192, ...) : %s   worst o %.2e\n",
           n, fails == f0 ? "PASS" : "FAIL", worst);
}

// ---- optional: real weights ------------------------------------------------------------------------------------------
// `t_attn --real <dir>`: <dir> holds raw little-endian fp32 dumps of attention blocks of the REAL checkpoint produced
// with ref/ncref.py (per block b: att<b>_qkv [T][4608], _ikw [T][132], _iq [T][512], _knw, _knb [128], _qnw, _qnb,
// _x [T][3072], and ncref's own results _o [T][4096], _IK [T][128]). Not part of the default run.
static std::vector<f32> read_f32(const std::string& path, bool must = true) {
    std::vector<f32> v;
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { if (must) die("cannot open %s", path.c_str()); return v; }
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    v.resize((size_t)n / 4);
    if (fread(v.data(), 4, v.size(), f) != v.size()) die("short read on %s", path.c_str());
    fclose(f);
    return v;
}

static void real_check(const std::string& dir) {
    int nb = 0;
    for (int b = 0; b < 72; b++) {
        const std::string p = dir + "/att" + std::to_string(b) + "_";
        const std::vector<f32> qkv = read_f32(p + "qkv.bin", false);
        if (qkv.empty()) continue;
        const int f0 = fails;
        const std::vector<f32> ikw = read_f32(p + "ikw.bin"), iq = read_f32(p + "iq.bin"), knw = read_f32(p + "knw.bin"), knb = read_f32(p + "knb.bin");
        const std::vector<f32> qnw = read_f32(p + "qnw.bin"), qnb = read_f32(p + "qnb.bin"), x = read_f32(p + "x.bin");
        const std::vector<f32> oref = read_f32(p + "o.bin"), IKref = read_f32(p + "IK.bin");
        gpu::AttDims d{3072, 16, 256, 4, 128, 2048, 1e-6f};              // Mistral 5 Nano (assets/params.nano.json)
        const int qc = d.qkv_cols(), ic = d.ikw_cols(), iqc = d.iq_cols(), oc = d.out_cols();
        const int T = (int)(qkv.size() / qc);
        NC_ASSERT(T >= 1 && qkv.size() == (size_t)T * qc && ikw.size() == (size_t)T * ic && iq.size() == (size_t)T * iqc && oref.size() == (size_t)T * oc);
        auto tok = [&](int t) {
            Tok k;
            k.qkv.assign(qkv.begin() + (size_t)t * qc, qkv.begin() + (size_t)(t + 1) * qc);
            k.ikw.assign(ikw.begin() + (size_t)t * ic, ikw.begin() + (size_t)(t + 1) * ic);
            k.iq.assign(iq.begin() + (size_t)t * iqc, iq.begin() + (size_t)(t + 1) * iqc);
            return k;
        };
        // (1) the real configuration (dense regime): engine vs ncref's o and IK, and vs the double model
        double e_ncref = 0.0, e_ik = 0.0;
        Stats st;
        {
            Eng e(d, knw, knb, T + 4);
            Model m{d, knw, knb, {}, {}};
            Rng r(40 + b);
            for (int t = 0; t < T;) {
                const int B = std::min(1 + (int)(r.next() % 4), T - t);
                std::vector<Tok> toks;
                for (int i = 0; i < B; i++) toks.push_back(tok(t + i));
                apply(e, m, toks, t, st, true, false);
                auto o = gpu::download_vec<f32>(e.dout, (size_t)B * oc);
                for (int i = 0; i < B; i++) e_ncref = std::max(e_ncref, err_scaled(o.data() + (size_t)i * oc, oref.data() + (size_t)(t + i) * oc, oc));
                t += B;
            }
            auto IK = gpu::download_vec<f32>(gpu::attn_IK(e.a), (size_t)T * d.idx_dim);
            for (int t = 0; t < T; t++) e_ik = std::max(e_ik, err_scaled(IK.data() + (size_t)t * d.idx_dim, IKref.data() + (size_t)t * d.idx_dim, d.idx_dim));
            EXPECT(caches_ok(e, m));
        }
        EXPECT(e_ncref <= TOL);
        EXPECT(e_ik <= TOL);
        EXPECT(st.e_o <= TOL);
        // (2) the same real tokens with idx_topk = 24: the sparse regime on real indexer keys / queries / head weights
        Stats sp;
        {
            gpu::AttDims d2 = d;
            d2.idx_topk = 24;
            Eng e(d2, knw, knb, T + 4);
            Model m{d2, knw, knb, {}, {}};
            Rng r(50 + b);
            for (int t = 0; t < T;) {
                const int B = std::min(1 + (int)(r.next() % 4), T - t);
                std::vector<Tok> toks;
                for (int i = 0; i < B; i++) toks.push_back(tok(t + i));
                apply(e, m, toks, t, sp, true);
                t += B;
            }
        }
        EXPECT(sp.e_o <= TOL);
        EXPECT(sp.e_sc <= TOL);
        EXPECT(sp.sel_bad == 0);
        // (3) layernorm() with the real q_input_norm on the real mixer inputs
        double e_ln = 0.0;
        {
            const int n = d.dim, Tn = (int)(x.size() / n);
            gpu::dptr dx = gpu::upload_new(x), dw = gpu::upload_new(qnw), db = gpu::upload_new(qnb), dy = gpu::alloc_n<f32>(x.size());
            gpu::fill8(dy, 0xFF, x.size() * 4);
            for (int t = 0; t < Tn;) { const int B = std::min(4, Tn - t); gpu::layernorm(dx + (size_t)t * n * 4, dw, db, dy + (size_t)t * n * 4, B, n, d.idx_eps); t += B; }
            auto y = gpu::download_vec<f32>(dy, x.size());
            std::vector<f32> yr(n);
            for (int t = 0; t < Tn; t++) {
                ref_layernorm(x.data() + (size_t)t * n, qnw.data(), qnb.data(), yr.data(), n, d.idx_eps);
                e_ln = std::max(e_ln, err_scaled(y.data() + (size_t)t * n, yr.data(), n));
            }
            gpu::release(dx); gpu::release(dw); gpu::release(db); gpu::release(dy);
        }
        EXPECT(e_ln <= TOL);
        printf("REAL attention block %d, T=%d : %s   o: engine vs ncref %.2e, vs double model %.2e ; IK vs ncref %.2e ; "
               "topk forced to 24: o %.2e, scores %.2e, %d sparse rows, selection != exact top-k %d (differs from the double model's: %d) ; "
               "q_input_norm layernorm %.2e\n",
               b, T, fails == f0 ? "PASS" : "FAIL", e_ncref, st.e_o, e_ik, sp.e_o, sp.e_sc, sp.sparse, sp.sel_bad, sp.sel_ref_diff, e_ln);
        nb++;
    }
    if (nb == 0) { printf("FAIL --real: no att<b>_qkv.bin in %s\n", dir.c_str()); fails++; }
}

// The real nc::ModelConfig (src/load/config.h did not exist when the module was written; the module tests only used a
// stand-in struct): the DESIGN.md call site attn_create(const ModelConfig&, ...) must compile and read the right members.
static void real_model_config() {
    const int f0 = fails;
    ModelConfig cfg;
    cfg.dim = 96; cfg.att_heads = 2; cfg.att_head_dim = 32; cfg.idx_heads = 2; cfg.idx_dim = 32; cfg.idx_topk = 2048; cfg.idx_eps = 1e-6f;
    cfg.norm_eps = 1e-5f;       // must NOT be the eps the attention module picks up
    std::vector<f32> w(cfg.dim, 1.0f), b(cfg.dim, 0.5f), kw(cfg.idx_dim, 1.0f), kb(cfg.idx_dim, 0.0f);
    gpu::AttCore* a = gpu::attn_create(cfg, w, b, kw, kb, 16);
    const gpu::AttDims& d = gpu::attn_dims(a);
    EXPECT(d.dim == 96 && d.heads == 2 && d.head_dim == 32 && d.idx_heads == 2 && d.idx_dim == 32 && d.idx_topk == 2048 && d.idx_eps == 1e-6f);
    EXPECT(d.qkv_cols() == cfg.att_qdim() + 2 * cfg.att_head_dim && d.iq_cols() == cfg.idx_qdim() && d.out_cols() == cfg.att_qdim());
    gpu::attn_destroy(a);
    printf("ADV attn_create(const nc::ModelConfig&, ...) with the real src/load/config.h : %s\n", fails == f0 ? "PASS" : "FAIL");
}

static void run_all() {
    real_model_config();
    big_shapes();
    fuzz_ops("tiny", {96, 2, 32, 2, 32, 37, 1e-6f}, 150, 900, 501, 6);
    fuzz_ops("nano width", {3072, 16, 256, 4, 128, 70, 1e-6f}, 200, 260, 502, 5);
    fuzz_ops("odd", {10, 5, 13, 3, 7, 11, 1e-3f}, 64, 700, 503, 0);
    fuzz_ops("all dims 1", {4, 1, 1, 1, 1, 3, 1e-6f}, 20, 300, 504, 2);
    long_ties("topk 700", {64, 4, 32, 2, 24, 700, 1e-6f}, 5000, 511, 5);
    long_ties("64 heads", {16, 64, 8, 2, 8, 4500, 1e-6f}, 5200, 512, 4);          // J = 64: more than 64 partial blocks
    long_ties("topk 1", {16, 2, 8, 1, 4, 1, 1e-6f}, 3000, 513, 3);
    peaked("nano", {3072, 16, 256, 4, 128, 2048, 1e-6f}, 300, 521);
    peaked("nano 2040", {3072, 16, 256, 4, 128, 2048, 1e-6f}, 2040, 522);
    peaked("tiny", {96, 2, 32, 2, 32, 2048, 1e-6f}, 45, 523);
    peaked("13 heads", {32, 13, 24, 2, 8, 400, 1e-6f}, 390, 524);
}

} // namespace adv

// =====================================================================================================================
// LONG-CONTEXT TESTS: FP8 caches, FP8 indexer query, progressive reservation, multi-block selection, 300,000-token
// caches. The FP8 reference below is written from spec 04 §3.4 / §5 and shares nothing with the kernels nor with the
// encoder of src/common/base.h: scales by frexp, rounding by search over the 127 E4M3 magnitudes.
// =====================================================================================================================
namespace lc {

static const int SINGLE = 1 << 30;      // AttOpts::big_select_from that forces the single-block selection kernel
static gpu::AttOpts mk_opts(bool fp8, bool q8 = false, bool grow = false, int big_from = 0) {
    gpu::AttOpts o;
    o.fp8 = fp8; o.fp8_query = q8; o.grow = grow; o.big_select_from = big_from;
    return o;
}

// ---- E4M3 / power-of-two scale, scalar and literal ---------------------------------------------------------------
static const std::vector<double>& grid() {              // the 127 finite non-negative E4M3 magnitudes; index == code
    static std::vector<double> g;
    if (g.empty())
        for (int c = 0; c < 127; c++) {
            const int E = c >> 3, m = c & 7;
            g.push_back(E == 0 ? m * std::ldexp(1.0, -9) : (8 + m) * std::ldexp(1.0, E - 10));
        }
    return g;
}
// smallest power of two >= fp32(amax / 448); 0 for a zero quotient; 2^-126 for a subnormal one
static f32 ref_pow2_scale(f32 amax) {
    volatile f32 s = amax / 448.0f;
    if (s == 0.0f) return 0.0f;
    int e;
    const f32 m = std::frexp((f32)s, &e);               // s = m * 2^e, m in [0.5, 1)
    f32 p = m == 0.5f ? std::ldexp(1.0f, e - 1) : std::ldexp(1.0f, e);
    if (p < 1.17549435e-38f) p = 1.17549435e-38f;
    return p;
}
// y in [0, 448]: the nearest magnitude, ties -> the even code. Exhaustive search (the definition) ...
static int nearest_code_slow(double y) {
    const auto& g = grid();
    int best = 0;
    double bd = 1e300;
    for (int c = 0; c < 127; c++) {
        const double dd = std::fabs(y - g[c]);
        if (dd < bd || (dd == bd && (c & 1) == 0)) { bd = dd; best = c; }
    }
    return best;
}
// ... and the same by bisection (used for the bulk of the data; checked against the exhaustive search in selfcheck())
static int nearest_code(double y) {
    const auto& g = grid();
    const int hi = (int)(std::lower_bound(g.begin(), g.end(), y) - g.begin());      // first magnitude >= y
    if (hi == 0) return 0;
    if (hi >= 127) return 126;
    const int lo = hi - 1;
    const double dl = y - g[lo], dh = g[hi] - y;
    if (dl < dh) return lo;
    if (dh < dl) return hi;
    return (lo & 1) == 0 ? lo : hi;
}
// one group: codes[n] and the scale
static f32 ref_quant_group(const f32* x, int n, u8* codes) {
    f32 amax = 0.0f;
    for (int i = 0; i < n; i++) amax = std::max(amax, std::fabs(x[i]));
    const f32 sc = ref_pow2_scale(amax);
    for (int i = 0; i < n; i++) {
        double y = sc == 0.0f ? 0.0 : std::fabs((double)x[i]) / (double)sc;        // exact: a power of two
        if (y > 448.0) y = 448.0;
        codes[i] = (u8)(nearest_code(y) | (std::signbit(x[i]) ? 0x80 : 0));
    }
    return sc;
}
static u8 scale_to_byte(f32 sc) { return sc == 0.0f ? 0 : (u8)(std::ilogb(sc) + 127); }
static f32 byte_to_scale(u8 b) { return b ? std::ldexp(1.0f, (int)b - 127) : 0.0f; }
static f32 deq(u8 code, f32 sc) {
    const double v = grid()[code & 0x7F] * (double)sc;
    return (f32)((code & 0x80) ? -v : v);
}

static void selfcheck() {
    const int f0 = fails;
    const auto& g = grid();
    Rng r(1);
    int bad = 0, n = 0;
    for (int c = 0; c < 126; c++)
        for (double y : {g[c], 0.5 * (g[c] + g[c + 1]), std::nextafter(0.5 * (g[c] + g[c + 1]), 0.0), std::nextafter(0.5 * (g[c] + g[c + 1]), 1e9)}) {
            bad += nearest_code(y) != nearest_code_slow(y);
            n++;
        }
    for (int i = 0; i < 200000; i++) {
        const double y = std::min(448.0, std::ldexp((double)r.uni(), (int)(r.next() % 24) - 14));
        bad += nearest_code(y) != nearest_code_slow(y);
        n++;
    }
    EXPECT(bad == 0);
    EXPECT(g[126] == 448.0 && g[8] == 0.015625 && g[1] == 0.001953125 && nearest_code(448.0) == 126 && nearest_code(0.0) == 0);
    // ties to even at the first midpoints: 2^-10 -> code 0, 3 * 2^-10 -> code 2
    EXPECT(nearest_code(std::ldexp(1.0, -10)) == 0 && nearest_code(3 * std::ldexp(1.0, -10)) == 2);
    EXPECT(ref_pow2_scale(448.0f) == 1.0f && ref_pow2_scale(449.0f) == 2.0f && ref_pow2_scale(std::nextafter(448.0f, 1e9f)) == 2.0f &&
           ref_pow2_scale(447.0f) == 1.0f && ref_pow2_scale(0.0f) == 0.0f && ref_pow2_scale(3.5f) == 0.0078125f &&
           ref_pow2_scale(1e-45f) == 0.0f && ref_pow2_scale(1e-40f) == 1.17549435e-38f);
    EXPECT(scale_to_byte(1.0f) == 127 && scale_to_byte(0.0f) == 0 && byte_to_scale(127) == 1.0f && byte_to_scale(1) == 1.17549435e-38f && byte_to_scale(0) == 0.0f);
    printf("test reference: bisection == exhaustive nearest-even search on %d values, scale rule on its fixed points : %s\n", n, fails == f0 ? "PASS" : "FAIL");
}

// ---- layout of the engine's FP8 rows (attn.h) ----------------------------------------------------------------------
struct Lay {
    int hd, id, hd4, id4, ng, kvstr, ikstr;
    explicit Lay(const gpu::AttDims& d) : hd(d.head_dim), id(d.idx_dim) {
        hd4 = (hd + 3) / 4 * 4; id4 = (id + 3) / 4 * 4; ng = (hd + 127) / 128;
        kvstr = 2 * hd4 + (2 * ng + 3) / 4 * 4; ikstr = id4 + 4;
    }
    // the KV row a token must produce
    void kv_row(const f32* k, const f32* v, u8* row) const {
        memset(row, 0, kvstr);
        for (int g = 0; g < ng; g++) {
            const int n = std::min(128, hd - 128 * g);
            row[2 * hd4 + g] = scale_to_byte(ref_quant_group(k + 128 * g, n, row + 128 * g));
            row[2 * hd4 + ng + g] = scale_to_byte(ref_quant_group(v + 128 * g, n, row + hd4 + 128 * g));
        }
    }
    void ik_row(const f32* y, u8* row) const {
        memset(row, 0, ikstr);
        row[id4] = scale_to_byte(ref_quant_group(y, id, row));
    }
    void kv_values(const u8* row, f32* K, f32* V) const {
        for (int x = 0; x < hd; x++) {
            K[x] = deq(row[x], byte_to_scale(row[2 * hd4 + x / 128]));
            V[x] = deq(row[hd4 + x], byte_to_scale(row[2 * hd4 + ng + x / 128]));
        }
    }
    void ik_values(const u8* row, f32* IK) const {
        for (int x = 0; x < id; x++) IK[x] = deq(row[x], byte_to_scale(row[id4]));
    }
};

// Is the engine's indexer row a correct FP8 quantisation of the reference key y? y is a LayerNorm result, which the
// engine computes in fp32 with another summation order, so its values differ from y by a few 1e-7 and a value sitting
// on a rounding boundary may legitimately take the neighbouring code. The quantiser Q is monotone: the stored value
// must lie between Q(y - tol) and Q(y + tol) for the row's own scale, and that scale must be the reference's unless
// the key's maximum is within tol of a scale boundary.
static bool ik_row_ok(const Lay& L, const f32* y, const u8* row, bool* identical) {
    std::vector<u8> want(L.ikstr);
    L.ik_row(y, want.data());
    *identical = memcmp(want.data(), row, L.ikstr) == 0;
    if (*identical) return true;
    for (int x = L.id; x < L.id4; x++) if (row[x]) return false;
    for (int x = 1; x < 4; x++) if (row[L.id4 + x]) return false;
    double rms = 0.0, amax = 0.0;
    for (int x = 0; x < L.id; x++) { rms += (double)y[x] * y[x]; amax = std::max(amax, std::fabs((double)y[x])); }
    rms = std::sqrt(rms / L.id);
    const double sc = byte_to_scale(row[L.id4]), scw = byte_to_scale(want[L.id4]);
    if (sc != scw) {
        const double tol = 3e-6 * (amax + rms), lo = ref_pow2_scale((f32)std::max(0.0, amax - tol)), hi = ref_pow2_scale((f32)(amax + tol));
        if (!(sc >= lo && sc <= hi)) return false;
    }
    auto Q = [&](double v) {
        if (sc == 0.0) return 0.0;
        const double q = grid()[nearest_code(std::min(std::fabs(v) / sc, 448.0))] * sc;
        return v < 0 ? -q : q;
    };
    for (int x = 0; x < L.id; x++) {
        const double tol = 3e-6 * (std::fabs((double)y[x]) + rms), got = deq(row[x], (f32)sc);
        if (!(got >= Q(y[x] - tol) && got <= Q(y[x] + tol))) return false;
    }
    return true;
}

// ---- reference for any cache mode ------------------------------------------------------------------------------------
// fp32 caches: exactly RefAtt. FP8 caches: K and V go through the scalar quantiser; the indexer key row is the engine's
// own row (validated with ik_row_ok by the caller), so that scores and selections can be compared exactly.
struct RefX : RefAtt {
    gpu::AttOpts o;
    Lay lay;
    RefX(const gpu::AttDims& d_, std::vector<f32> w, std::vector<f32> b, const gpu::AttOpts& o_) : RefAtt(d_, std::move(w), std::move(b)), o(o_), lay(d_) {}
    std::vector<f32> ln_key(const f32* ikw) const {
        std::vector<f32> y(d.idx_dim);
        ref_layernorm(ikw, knw.data(), knb.data(), y.data(), d.idx_dim, d.idx_eps);
        return y;
    }
    void push(const f32* qkv, const f32* ikw, const u8* engine_ik_row) {
        if (!o.fp8) { append(qkv, ikw); return; }
        const int hd = d.head_dim, nq = d.heads * hd;
        std::vector<u8> row(lay.kvstr);
        lay.kv_row(qkv + nq, qkv + nq + hd, row.data());
        K.resize((size_t)(len + 1) * hd); V.resize((size_t)(len + 1) * hd); IK.resize((size_t)(len + 1) * d.idx_dim);
        lay.kv_values(row.data(), K.data() + (size_t)len * hd, V.data() + (size_t)len * hd);
        lay.ik_values(engine_ik_row, IK.data() + (size_t)len * d.idx_dim);
        len++;
    }
    // the indexer queries the scores are computed with
    std::vector<f32> query(const f32* iq) const {
        std::vector<f32> q(iq, iq + d.iq_cols());
        if (o.fp8_query)
            for (int g = 0; g < d.idx_heads; g++) {
                std::vector<u8> c(d.idx_dim);
                const f32 sc = ref_quant_group(iq + g * d.idx_dim, d.idx_dim, c.data());
                for (int e = 0; e < d.idx_dim; e++) q[g * d.idx_dim + e] = deq(c[e], sc);
            }
        return q;
    }
    void attend_x(int p, const f32* qkv, const f32* ikw, const f32* iq, f32* out, std::vector<f32>* sc_out = nullptr, std::vector<int>* sel_out = nullptr) const {
        const std::vector<f32> q = query(iq);
        attend(p, qkv, ikw, q.data(), out, sc_out, sel_out);
    }
};

// engine cache rows [row0, row0 + n) as bytes (FP8) or floats (fp32)
struct Rows {
    std::vector<u8> kv, ik;         // FP8
    std::vector<f32> K, V, IK;      // fp32
    bool operator==(const Rows& b) const { return kv == b.kv && ik == b.ik && K == b.K && V == b.V && IK == b.IK; }
};
static Rows fetch_rows(gpu::AttCore* a, int n, int row0 = 0) {
    Rows r;
    const gpu::AttDims& d = gpu::attn_dims(a);
    if (gpu::attn_opts(a).fp8) {
        const size_t ks = gpu::attn_kv8_stride(a), is = gpu::attn_ik8_stride(a);
        r.kv = gpu::download_vec<u8>(gpu::attn_KV8(a) + row0 * ks, (size_t)n * ks);
        r.ik = gpu::download_vec<u8>(gpu::attn_IK8(a) + row0 * is, (size_t)n * is);
    } else {
        r.K = gpu::download_vec<f32>(gpu::attn_K(a) + (size_t)row0 * d.head_dim * 4, (size_t)n * d.head_dim);
        r.V = gpu::download_vec<f32>(gpu::attn_V(a) + (size_t)row0 * d.head_dim * 4, (size_t)n * d.head_dim);
        r.IK = gpu::download_vec<f32>(gpu::attn_IK(a) + (size_t)row0 * d.idx_dim * 4, (size_t)n * d.idx_dim);
    }
    return r;
}
struct RowStats { int kv_bad = 0, ik_bad = 0, ik_not_identical = 0; double e_ik = 0.0; };
// Compares the engine's cache row `row` (of r) with what the token (qkv, ikw) must have produced, then pushes the
// token onto the reference.
static void check_and_push(RefX& ref, const Rows& r, int row, const f32* qkv, const f32* ikw, RowStats& st) {
    const gpu::AttDims& d = ref.d;
    const int hd = d.head_dim, nq = d.heads * hd;
    const std::vector<f32> y = ref.ln_key(ikw);
    if (ref.o.fp8) {
        const Lay& L = ref.lay;
        std::vector<u8> want(L.kvstr);
        L.kv_row(qkv + nq, qkv + nq + hd, want.data());
        if (memcmp(want.data(), r.kv.data() + (size_t)row * L.kvstr, L.kvstr) != 0) st.kv_bad++;
        bool same = false;
        const u8* ik = r.ik.data() + (size_t)row * L.ikstr;
        if (!ik_row_ok(L, y.data(), ik, &same)) st.ik_bad++;
        if (!same) st.ik_not_identical++;
        ref.push(qkv, ikw, ik);
    } else {
        if (memcmp(r.K.data() + (size_t)row * hd, qkv + nq, 4 * hd) != 0 || memcmp(r.V.data() + (size_t)row * hd, qkv + nq + hd, 4 * hd) != 0) st.kv_bad++;
        const double e = err_scaled(r.IK.data() + (size_t)row * d.idx_dim, y.data(), d.idx_dim);
        st.e_ik = std::max(st.e_ik, e);
        if (!(e <= TOL)) st.ik_bad++;
        ref.push(qkv, ikw, nullptr);
    }
}

// ---- edge cases for the FP8 quantiser inside full attention runs ---------------------------------------------------
// (moderate magnitudes: the softmax must stay comparable) zero K / V rows, a zero group next to a live one, maxima that
// land exactly on the top code (448 x scale), values far below the group's scale, every rounding midpoint, negative
// zeros; indexer keys equal to the k_norm bias (constant projection) - all-zero keys when the bias is zero.
static void edge_cases(Stream& s, bool zero_bias) {
    const gpu::AttDims& d = s.d;
    const int hd = d.head_dim, nq = d.heads * hd, qc = d.qkv_cols(), ic = d.ikw_cols();
    const auto& g = grid();
    if (zero_bias) for (auto& x : s.knb) x = 0.0f;
    for (int t = 0; t < s.T; t++) {
        f32* k = s.qkv.data() + (size_t)t * qc + nq;
        f32* v = k + hd;
        switch (t % 8) {
            case 1: for (int x = 0; x < hd; x++) k[x] = 0.0f; break;
            case 2: for (int x = 0; x < hd; x++) v[x] = 0.0f; break;
            case 3:
                for (int x = 0; x < hd; x++) k[x] = std::max(-6.9f, std::min(6.9f, 4.0f * k[x]));
                k[t % hd] = (t & 8) ? -7.0f : 7.0f;                      // 448 * 2^-6: the top code, exactly
                for (int x = 0; x < d.idx_dim; x++) s.ikw[(size_t)t * ic + x] = 5.0f;      // constant projection: key = k_norm bias
                break;
            case 4:
                for (int x = 0; x < hd; x++) k[x] *= 1e-3f;              // far below the scale set by one element
                k[(3 * t) % hd] = 3.0f;
                break;
            case 5:
                for (int x = 0; x < hd; x++) v[x] *= (x < 128 ? 1e4f : 1e-6f);
                v[1 % hd] = 28672.0f;                                      // 448 * 2^6
                break;
            case 6:
                for (int x = 0; x < hd; x++) { const int c = (x * 7 + t) % 126; k[x] = (f32)(0.5 * (g[c] + g[c + 1]) * 0.0625) * ((x & 1) ? -1.0f : 1.0f); }
                k[0] = 28.0f;                                              // 448 * 2^-4 pins the scale: every other value is a midpoint
                break;
            case 7:
                for (int x = 0; x < hd; x++) { if (x < 128 && hd > 128) v[x] = 0.0f; else if (x % 3 == 0) v[x] = -0.0f; }
                break;
            default: break;
        }
    }
}

// ---- generic sequence check for any option set --------------------------------------------------------------------
// Like run_seq, but the engine runs first: (a) token by token, with the scores and the selection of every sparse step,
// (b) batches of 4, (c) batch sizes 1,2,3,4,..., (d) truncate + other tokens + overwrite. Cache rows are compared with
// the scalar quantiser (FP8: K / V bytes exactly, indexer rows with ik_row_ok) or with the inputs (fp32).
static void run_x(const char* name, const gpu::AttDims& d, int T, u64 seed, int ties, const gpu::AttOpts& o, int edge = 0) {
    const int f0 = fails;
    Stream s = make_stream(d, T, seed, ties);
    if (edge) edge_cases(s, edge == 2);
    const int qc = d.qkv_cols(), ic = d.ikw_cols(), iqc = d.iq_cols(), oc = d.out_cols();
    const int max_ctx = T + 3;
    gpu::AttCore* a = gpu::attn_create(d, s.qnw, s.qnb, s.knw, s.knb, max_ctx, o);
    GpuStream g(s);
    EXPECT(gpu::attn_opts(a).fp8 == o.fp8 && gpu::attn_progressive(a) == o.grow);
    // (a) B = 1
    gpu::fill8(g.o, 0xFF, (size_t)T * oc * 4);
    std::vector<std::vector<f32>> gsc(T);
    std::vector<std::vector<i32>> gsel(T);
    for (int t = 0; t < T; t++) {
        gstep(a, s, g, t, 1, t + 1 > d.idx_topk);
        if (t + 1 > d.idx_topk) {
            gsc[t] = gpu::download_vec<f32>(gpu::attn_dbg_scores(a), t + 1);
            gsel[t] = gpu::download_vec<i32>(gpu::attn_dbg_sel(a), d.idx_topk);
        }
    }
    auto o1 = gpu::download_vec<f32>(g.o, (size_t)T * oc);
    const Rows r1 = fetch_rows(a, T);
    // reference
    RefX ref(d, s.knw, s.knb, o);
    RowStats rs;
    for (int t = 0; t < T; t++) check_and_push(ref, r1, t, s.qkv.data() + (size_t)t * qc, s.ikw.data() + (size_t)t * ic, rs);
    EXPECT(rs.kv_bad == 0);
    EXPECT(rs.ik_bad == 0);
    std::vector<f32> oref((size_t)T * oc, 0.0f);
    double e_o1 = 0.0, e_sc = 0.0;
    int sel_bad = 0, sel_vs_ref = 0, n_sparse = 0, n_zero = 0;
    for (int t = 0; t < T; t++) {
        std::vector<f32> scr;
        std::vector<int> selr;
        ref.attend_x(t, s.qkv.data() + (size_t)t * qc, s.ikw.data() + (size_t)t * ic, s.iq.data() + (size_t)t * iqc, oref.data() + (size_t)t * oc, &scr, &selr);
        e_o1 = std::max(e_o1, err_scaled(o1.data() + (size_t)t * oc, oref.data() + (size_t)t * oc, oc));
        if (t + 1 > d.idx_topk) {
            n_sparse++;
            e_sc = std::max(e_sc, err_scaled(gsc[t].data(), scr.data(), t + 1));
            std::vector<int> want = ref_topk(gsc[t], d.idx_topk);
            for (int x = 0; x < d.idx_topk; x++) if (gsel[t][x] != want[x]) { sel_bad++; break; }
            for (int x = 0; x < d.idx_topk; x++) if (gsel[t][x] != selr[x]) { sel_vs_ref++; break; }
            bool allz = true;
            for (f32 v : gsc[t]) allz = allz && v == 0.0f;
            n_zero += allz;
        }
    }
    EXPECT(e_o1 <= TOL);
    EXPECT(e_sc <= TOL);
    EXPECT(sel_bad == 0);
    EXPECT(sel_vs_ref == 0);
    // (b) batches of 4: same outputs, byte-identical caches
    gpu::attn_reset(a);
    gpu::fill8(g.o, 0xFF, (size_t)T * oc * 4);
    for (int t = 0; t < T;) { int B = std::min(4, T - t); gstep(a, s, g, t, B); t += B; }
    auto o4 = gpu::download_vec<f32>(g.o, (size_t)T * oc);
    EXPECT(fetch_rows(a, T) == r1);
    double e_o4 = 0.0, d_14 = 0.0;
    for (int t = 0; t < T; t++) {
        e_o4 = std::max(e_o4, err_scaled(o4.data() + (size_t)t * oc, oref.data() + (size_t)t * oc, oc));
        d_14 = std::max(d_14, err_scaled(o4.data() + (size_t)t * oc, o1.data() + (size_t)t * oc, oc));
    }
    EXPECT(e_o4 <= TOL);
    EXPECT(d_14 <= 1e-5);
    // (c) batch sizes 1,2,3,4,1,...
    gpu::attn_reset(a);
    gpu::fill8(g.o, 0xFF, (size_t)T * oc * 4);
    for (int t = 0, i = 0; t < T; i++) { int B = std::min(1 + i % 4, T - t); gstep(a, s, g, t, B); t += B; }
    auto om = gpu::download_vec<f32>(g.o, (size_t)T * oc);
    double e_om = 0.0, d_1m = 0.0;
    for (int t = 0; t < T; t++) {
        e_om = std::max(e_om, err_scaled(om.data() + (size_t)t * oc, oref.data() + (size_t)t * oc, oc));
        d_1m = std::max(d_1m, err_scaled(om.data() + (size_t)t * oc, o1.data() + (size_t)t * oc, oc));
    }
    EXPECT(e_om <= TOL);
    EXPECT(d_1m <= 1e-5);
    // (d) rollback: truncate, append the first tokens of the stream there one by one, then overwrite with the originals
    double e_tr = 0.0, e_ow = 0.0;
    const int cutn = std::min(3, T - 1), keep = T - cutn;
    if (cutn >= 1) {
        ref.truncate(keep);
        std::vector<f32> oalt((size_t)cutn * oc);
        const Lay& L = ref.lay;
        for (int x = 0; x < cutn; x++) {              // the engine's indexer row of token x is the one it wrote at row x
            ref.push(s.qkv.data() + (size_t)x * qc, s.ikw.data() + (size_t)x * ic, o.fp8 ? r1.ik.data() + (size_t)x * L.ikstr : nullptr);
            ref.attend_x(keep + x, s.qkv.data() + (size_t)x * qc, s.ikw.data() + (size_t)x * ic, s.iq.data() + (size_t)x * iqc, oalt.data() + (size_t)x * oc);
        }
        gpu::dptr oo = gpu::alloc_n<f32>((size_t)cutn * oc);
        gpu::attn_truncate(a, keep);
        gpu::fill8(oo, 0xFF, (size_t)cutn * oc * 4);
        for (int x = 0; x < cutn; x++)
            gpu::attn_step(a, g.qkv + (size_t)x * qc * 4, g.ikw + (size_t)x * ic * 4, g.iq + (size_t)x * iqc * 4, oo + (size_t)x * oc * 4, 1, keep + x);
        auto ot = gpu::download_vec<f32>(oo, (size_t)cutn * oc);
        for (int x = 0; x < cutn; x++) e_tr = std::max(e_tr, err_scaled(ot.data() + (size_t)x * oc, oalt.data() + (size_t)x * oc, oc));
        gpu::fill8(g.o + (size_t)keep * oc * 4, 0xFF, (size_t)cutn * oc * 4);
        gstep(a, s, g, keep, cutn);
        auto ow = gpu::download_vec<f32>(g.o + (size_t)keep * oc * 4, (size_t)cutn * oc);
        for (int x = 0; x < cutn; x++) e_ow = std::max(e_ow, err_scaled(ow.data() + (size_t)x * oc, oref.data() + (size_t)(keep + x) * oc, oc));
        EXPECT(fetch_rows(a, T) == r1);
        EXPECT(e_tr <= TOL);
        EXPECT(e_ow <= TOL);
        gpu::release(oo);
    }
    const std::string ikinfo = o.fp8 ? std::string("") : strf(", IK err %.1e", rs.e_ik);
    printf("%-36s %s%s%s%s heads=%d hd=%d idx=%dx%d topk=%d T=%d : %s\n"
           "    cache rows vs scalar reference: K/V rows wrong %d, indexer rows wrong %d (not byte-identical to the double LayerNorm's: %d%s) | "
           "o(B=1) %.2e  o(B=4) %.2e  o(B=1..4) %.2e  truncate %.2e  overwrite %.2e | B4-B1 %.1e mixed-B1 %.1e, caches byte-identical\n"
           "    sparse steps %d (%d with every score 0): scores %.2e, selection != brute force on GPU scores %d, != reference selection %d\n",
           name, o.fp8 ? "FP8" : "fp32", o.fp8_query ? "+q8" : "", o.grow ? "+grow" : "", o.big_select_from == SINGLE ? "+single-block select" : "",
           d.heads, d.head_dim, d.idx_heads, d.idx_dim, d.idx_topk, T, fails == f0 ? "PASS" : "FAIL",
           rs.kv_bad, rs.ik_bad, rs.ik_not_identical, ikinfo.c_str(),
           e_o1, e_o4, e_om, e_tr, e_ow, d_14, d_1m, n_sparse, n_zero, e_sc, sel_bad, sel_vs_ref);
    gpu::attn_destroy(a);
}

// ---- the FP8 quantiser on extreme rows, byte for byte --------------------------------------------------------------
// q = 0 (outputs are not looked at). k_norm weight = 0 makes the indexer key equal to the k_norm bias exactly, so the
// indexer row is deterministic too and can be compared byte for byte.
static void fp8_rows_exact() {
    const int f0 = fails;
    const gpu::AttDims shapes[] = {{16, 16, 256, 4, 128, 2048, 1e-6f}, {16, 2, 32, 2, 32, 2048, 1e-6f}, {16, 3, 40, 3, 20, 2048, 1e-6f},
                                   {16, 2, 600, 1, 300, 2048, 1e-6f}, {16, 5, 13, 3, 7, 2048, 1e-6f}, {16, 1, 129, 1, 1, 2048, 1e-6f}};
    const auto& g = grid();
    int rows = 0, kv_bad = 0, ik_bad = 0, sat = 0, zero_groups = 0, far = 0, pad_bad = 0, lay_bad = 0;
    long long vals = 0;
    for (const gpu::AttDims& d : shapes) {
        const Lay L(d);
        const int hd = d.head_dim, nq = d.heads * hd, qc = d.qkv_cols(), ic = d.ikw_cols();
        for (int variant = 0; variant < 6; variant++) {
            Rng r(900 + variant + hd);
            const int T = 48;
            std::vector<f32> qnw(d.dim, 1.0f), qnb(d.dim, 0.0f), knw(d.idx_dim, 0.0f), knb(d.idx_dim);
            for (int x = 0; x < d.idx_dim; x++) {
                switch (variant) {
                    case 0: knb[x] = 0.0f; break;                                                           // zero key: scale 0
                    case 1: knb[x] = r.gauss(); break;
                    case 2: knb[x] = (f32)(0.5 * (g[(x * 5) % 126] + g[(x * 5) % 126 + 1]) * 8.0); break;     // midpoints at scale 8
                    case 3: knb[x] = 1e-4f * r.gauss(); break;                                              // far below the scale
                    case 4: knb[x] = 1e25f * r.gauss(); break;
                    default: knb[x] = (x & 1) ? 3e-39f : 1e-41f; break;                                     // subnormal key
                }
            }
            if (variant == 2) knb[0] = 448.0f * 8.0f;
            if (variant == 3) knb[d.idx_dim - 1] = 448.0f * 0.25f;
            std::vector<f32> qkv((size_t)T * qc, 0.0f), ikw((size_t)T * ic), iq((size_t)NC_MAX_B * d.iq_cols(), 0.0f);
            for (auto& x : ikw) x = r.gauss();
            for (int t = 0; t < T; t++) {
                f32* kv = qkv.data() + (size_t)t * qc + nq;                 // k then v: 2 * hd values
                const f32 mag = std::ldexp(1.0f, (int)(r.next() % 121) - 60);
                for (int x = 0; x < 2 * hd; x++) kv[x] = mag * r.gauss();
                switch (t % 12) {
                    case 0: for (int x = 0; x < 2 * hd; x++) kv[x] = 0.0f; break;
                    case 1: for (int x = 0; x < 2 * hd; x++) kv[x] = (x % 5 == 0) ? -0.0f : 0.0f; break;
                    case 2: kv[r.below(2 * hd)] = 448.0f * std::ldexp(1.0f, (int)(r.next() % 200) - 100); break;                         // may be the maximum: exact power
                    case 3: for (int x = 0; x < 2 * hd; x++) kv[x] *= 0.01f; kv[r.below(hd)] = std::nextafter(448.0f * mag, 1e38f); break;   // just above 448 * 2^n
                    case 4: for (int x = 0; x < 2 * hd; x++) kv[x] *= 0.01f; kv[hd + r.below(hd)] = -std::nextafter(448.0f * mag, 0.0f); break;   // just below
                    case 5:
                        for (int x = 0; x < 2 * hd; x++) kv[x] = (f32)(0.5 * (g[x % 126] + g[x % 126 + 1])) * mag * ((x & 2) ? -1.0f : 1.0f);    // every midpoint
                        kv[0] = 448.0f * mag; kv[hd] = -448.0f * mag;
                        if (hd > 128) { kv[128] = 448.0f * mag; kv[hd + 128] = 448.0f * mag; }
                        break;
                    case 6: for (int x = 0; x < 2 * hd; x++) kv[x] = 1e30f * r.gauss(); kv[1 % hd] = 1e-30f; break;
                    case 7: for (int x = 0; x < 2 * hd; x++) kv[x] = (x % 3 == 0 ? 3e-39f : 1e-42f) * r.gauss(); break;                   // subnormal inputs
                    case 8: for (int x = 0; x < 2 * hd; x++) kv[x] = 1e-36f * r.gauss(); break;                                           // scales around 2^-126
                    case 9: for (int x = 0; x < 2 * hd; x++) kv[x] *= std::ldexp(1.0f, -(int)(r.next() % 30)); break;                      // far below the scale
                    case 10: for (int x = 0; x < std::min(hd, 128); x++) kv[x] = hd > 128 ? 0.0f : kv[x]; break;                           // zero group next to a live one
                    default: break;
                }
            }
            gpu::AttCore* a = gpu::attn_create(d, qnw, qnb, knw, knb, T, mk_opts(true));
            gpu::dptr dq = gpu::upload_new(qkv), dk = gpu::upload_new(ikw), di = gpu::upload_new(iq), dout = gpu::alloc_n<f32>((size_t)NC_MAX_B * d.out_cols());
            for (int t = 0, i = 0; t < T; i++) {
                const int B = std::min(1 + i % 4, T - t);
                gpu::attn_step(a, dq + (size_t)t * qc * 4, dk + (size_t)t * ic * 4, di, dout, B, t);
                t += B;
            }
            const Rows rr = fetch_rows(a, T);
            lay_bad += !(gpu::attn_kv8_stride(a) == L.kvstr && gpu::attn_ik8_stride(a) == L.ikstr && gpu::attn_bytes_per_token(a) == (size_t)(L.kvstr + L.ikstr) &&
                         gpu::attn_K(a) == 0 && gpu::attn_KV8(a) != 0);
            std::vector<u8> want(L.kvstr), wik(L.ikstr);
            L.ik_row(knb.data(), wik.data());
            for (int t = 0; t < T; t++) {
                const f32* kv = qkv.data() + (size_t)t * qc + nq;
                L.kv_row(kv, kv + hd, want.data());
                const u8* got = rr.kv.data() + (size_t)t * L.kvstr;
                if (memcmp(want.data(), got, L.kvstr) != 0) kv_bad++;
                if (memcmp(wik.data(), rr.ik.data() + (size_t)t * L.ikstr, L.ikstr) != 0) ik_bad++;
                for (int x = hd; x < L.hd4; x++) pad_bad += got[x] != 0 || got[L.hd4 + x] != 0;
                for (int x = 0; x < 2 * L.ng; x++) zero_groups += want[2 * L.hd4 + x] == 0;
                for (int x = 0; x < hd; x++) {
                    sat += (want[x] & 0x7F) == 0x7E; sat += (want[L.hd4 + x] & 0x7F) == 0x7E;
                    far += (want[x] & 0x78) == 0 && kv[x] != 0.0f; far += (want[L.hd4 + x] & 0x78) == 0 && kv[hd + x] != 0.0f;
                }
                rows++;
                vals += 2 * hd + d.idx_dim;
            }
            gpu::release(dq); gpu::release(dk); gpu::release(di); gpu::release(dout);
            gpu::attn_destroy(a);
        }
    }
    EXPECT(kv_bad == 0);
    EXPECT(ik_bad == 0);
    EXPECT(pad_bad == 0);
    EXPECT(lay_bad == 0);
    EXPECT(sat > 100 && zero_groups > 100 && far > 1000);
    printf("FP8 cache rows vs the scalar quantiser, byte for byte (6 shapes incl. hd 600 / 13 / 129, idx 300 / 7 / 1; magnitudes 2^-60..2^60, 1e30, "
           "subnormals, zero and half-zero rows, maxima at / just above / just below 448 x 2^n, every midpoint) : %s\n"
           "    %d rows, %lld values: K/V rows differing %d, indexer rows differing %d, non-zero padding %d, layout mismatches %d ; %d values on the top code, "
           "%d zero-scale groups, %d non-zero inputs stored with a subnormal code or as 0\n",
           fails == f0 ? "PASS" : "FAIL", rows, vals, kv_bad, ik_bad, pad_bad, lay_bad, sat, zero_groups, far);
}

// ---- progressive reservation ------------------------------------------------------------------------------------------
// The free-VRAM figure the module sees is faked: a budget for the caches of g_core minus what they have committed. The
// hook "frees" memory by raising the budget.
static gpu::AttCore* g_core = nullptr;
static size_t g_budget = 0, g_hook_bytes = 0;
static int g_hook_calls = 0, g_hook_mode = 0;
static size_t fake_free(void*) {
    const size_t c = g_core ? gpu::attn_bytes_committed(g_core) : 0;
    return g_budget > c ? g_budget - c : 0;
}
// mode 0: frees at once; 1: every odd call frees nothing and still returns true (the module must ask again); 2: refuses
static bool test_hook(size_t bytes, void* user) {
    g_hook_calls++;
    g_hook_bytes = bytes;
    if (user != (void*)&g_budget) return false;
    if (g_hook_mode == 2) return false;
    if (g_hook_mode == 1 && (g_hook_calls & 1)) return true;
    g_budget = (g_core ? gpu::attn_bytes_committed(g_core) : 0) + bytes;
    return true;
}

static void test_growth(const char* name, const gpu::AttDims& d, int T, u64 seed, bool fp8) {
    const int f0 = fails;
    if (!gpu::vmm_available()) { printf("FAIL growth: CUDA virtual memory management is not available on this driver\n"); fails++; return; }
    const size_t G = gpu::vmm_granularity();
    Stream s = make_stream(d, T, seed, 3);
    const int qc = d.qkv_cols(), ic = d.ikw_cols(), iqc = d.iq_cols(), oc = d.out_cols();
    gpu::AttOpts o = mk_opts(fp8, false, true);
    const int max_ctx = 1 << 20;                       // the reservation is for the model's full window
    gpu::sync();
    const size_t free0 = gpu::mem_free();
    gpu::AttCore* a = gpu::attn_create(d, s.qnw, s.qnb, s.knw, s.knb, max_ctx, o);
    const int narr = fp8 ? 2 : 3;
    const size_t bpt = gpu::attn_bytes_per_token(a), first = gpu::attn_bytes_committed(a);
    EXPECT(gpu::attn_progressive(a));
    EXPECT(first == (size_t)narr * G);                 // one chunk per array, although max_ctx is 1,048,576
    const long long d_create = (long long)free0 - (long long)gpu::mem_free();
    auto gp = std::make_unique<GpuStream>(s);
    GpuStream& g = *gp;
    g_core = a; g_budget = (size_t)1 << 40; g_hook_calls = 0; g_hook_mode = 0;
    gpu::attn_dbg_set_mem_free(fake_free, nullptr);
    gpu::attn_set_alloc_hook(test_hook, &g_budget);
    gpu::fill8(g.o, 0xFF, (size_t)T * oc * 4);
    int ev_single = 0, ev_straddle = 0, ev = 0, calls_plenty = -1, calls_scarce = 0, grows_scarce = 0;
    size_t committed = first, hook_bytes_seen = 0;
    bool hook_ok = true;
    const size_t headroom = 3u << 20;
    std::vector<int> watch;                            // rows whose output is compared with the reference
    for (int pos = 0; pos < T;) {
        const int cap = gpu::attn_capacity(a);         // rows that fit in the committed memory
        const bool straddle = (ev & 1) == 0;
        int B;
        if (cap >= T) B = 4;
        else if (pos < cap - 2) B = std::min(4, cap - 2 - pos);
        else if (pos == cap - 2) B = straddle ? 4 : 2;                 // rows cap-2 .. cap+1 straddle the boundary / stop right at it
        else B = 1;                                                    // pos == cap: a single token opens the new chunk
        B = std::min(B, T - pos);
        const bool grows = pos + B > cap;
        if (grows && ev >= 2) {                        // from the third growth on there is no room: the hook must make it
            if (calls_plenty < 0) calls_plenty = g_hook_calls;
            g_budget = gpu::attn_bytes_committed(a);
            g_hook_mode = (ev & 2) ? 1 : 0;
            gpu::attn_set_alloc_headroom((ev & 4) ? headroom : 0);
            g_hook_calls = 0;
        }
        gstep(a, s, g, pos, B);                        // never a sync nor a download between the steps
        if (grows) {
            const size_t now = gpu::attn_bytes_committed(a);
            EXPECT(now > committed && (now - committed) % G == 0);
            if (ev >= 2) {
                const int steps = (int)((now - committed) / G);         // chunk commits of this step
                grows_scarce += steps;
                calls_scarce += g_hook_calls;
                hook_ok = hook_ok && g_hook_calls == steps * (g_hook_mode == 1 ? 2 : 1) && g_hook_bytes == G + ((ev & 4) ? headroom : 0);
                hook_bytes_seen = g_hook_bytes;
            }
            committed = now;
            if (B == 1) ev_single++; else if (B == 4 && pos < cap) ev_straddle++;
            for (int x = std::max(0, cap - 4); x < std::min(T, cap + 6); x++) watch.push_back(x);
            ev++;
        } else EXPECT(gpu::attn_bytes_committed(a) == committed);
        pos += B;
    }
    if (calls_plenty < 0) calls_plenty = g_hook_calls;
    EXPECT(calls_plenty == 0);
    EXPECT(hook_ok);
    EXPECT(ev >= 5 && ev_single >= 1 && ev_straddle >= 2 && grows_scarce >= 3);
    gpu::attn_set_alloc_headroom(0);
    for (int x = 0; x < T; x += 41) watch.push_back(x);
    for (int x = std::max(0, T - 6); x < T; x++) watch.push_back(x);
    std::sort(watch.begin(), watch.end());
    watch.erase(std::unique(watch.begin(), watch.end()), watch.end());
    auto o1 = gpu::download_vec<f32>(g.o, (size_t)T * oc);
    const Rows r1 = fetch_rows(a, T);
    RefX ref(d, s.knw, s.knb, o);
    RowStats rs;
    for (int t = 0; t < T; t++) check_and_push(ref, r1, t, s.qkv.data() + (size_t)t * qc, s.ikw.data() + (size_t)t * ic, rs);   // every cache row
    EXPECT(rs.kv_bad == 0 && rs.ik_bad == 0);
    std::vector<f32> oref((size_t)T * oc);
    double e_o = 0.0;
    for (int t : watch) {
        ref.attend_x(t, s.qkv.data() + (size_t)t * qc, s.ikw.data() + (size_t)t * ic, s.iq.data() + (size_t)t * iqc, oref.data() + (size_t)t * oc);
        e_o = std::max(e_o, err_scaled(o1.data() + (size_t)t * oc, oref.data() + (size_t)t * oc, oc));
    }
    EXPECT(e_o <= TOL);
    // truncate keeps the memory; reset releases everything beyond the first chunk of each array (really: mem_free)
    const size_t top = gpu::attn_bytes_committed(a);
    gpu::attn_truncate(a, 1);
    EXPECT(gpu::attn_bytes_committed(a) == top && gpu::attn_capacity(a) >= T && gpu::attn_len(a) == 1);
    gpu::sync();
    const size_t fr_before = gpu::mem_free();
    gpu::attn_reset(a);
    const long long freed = (long long)gpu::mem_free() - (long long)fr_before;
    EXPECT(gpu::attn_bytes_committed(a) == first && gpu::attn_len(a) == 0);
    EXPECT(std::llabs(freed - (long long)(top - first)) <= (long long)(8u << 20));     // other programs move a few MB
    // refill after the reset: attn_reserve commits up front, the steps then grow nothing
    g_budget = (size_t)1 << 40; g_hook_calls = 0; g_hook_mode = 0;
    gpu::attn_reserve(a, T);
    const size_t reserved_now = gpu::attn_bytes_committed(a);
    EXPECT(gpu::attn_capacity(a) >= T && reserved_now >= (size_t)T * bpt);
    gpu::fill8(g.o, 0xFF, (size_t)T * oc * 4);
    for (int t = 0; t < T;) { int B = std::min(4, T - t); gstep(a, s, g, t, B); t += B; }
    EXPECT(gpu::attn_bytes_committed(a) == reserved_now && g_hook_calls == 0);
    auto o2 = gpu::download_vec<f32>(g.o, (size_t)T * oc);
    double e_o2 = 0.0;
    for (int t : watch) e_o2 = std::max(e_o2, err_scaled(o2.data() + (size_t)t * oc, oref.data() + (size_t)t * oc, oc));
    EXPECT(e_o2 <= TOL);
    EXPECT(fetch_rows(a, T) == r1);
    gpu::attn_set_alloc_hook(nullptr, nullptr);
    gpu::attn_dbg_set_mem_free(nullptr, nullptr);
    g_core = nullptr;
    gpu::attn_destroy(a);
    gp.reset();
    gpu::sync();
    const long long leak = (long long)free0 - (long long)gpu::mem_free();
    printf("growth %-9s %s heads=%d hd=%d idx=%dx%d topk=%d, %zu bytes/token, max_ctx %d, %d tokens : %s\n"
           "    committed at creation %.0f MB (%d arrays x %.0f MB; mem_free -%.0f MB with the 16 MB score scratch of a 1,048,576-token window), %.0f MB after %d tokens in %d growing steps (%d by a single token "
           "opening the chunk, %d by a batch of 4 straddling the boundary), earlier kernels still queued\n"
           "    hook: %d calls while memory was plentiful; %d calls for %d chunk commits when it was not (asked again after a fruitless 'true'; bytes_needed "
           "%.0f MB with the headroom) | all %d cache rows checked: K/V wrong %d, indexer wrong %d ; o of %zu rows around the boundaries %.2e | truncate keeps "
           "%.0f MB, reset returns %.0f MB (mem_free +%.0f MB) | refill after attn_reserve: no growth, o %.2e, caches byte-identical | "
           "mem_free after destroy - before create: %+.1f MB\n",
           name, fp8 ? "FP8 " : "fp32", d.heads, d.head_dim, d.idx_heads, d.idx_dim, d.idx_topk, bpt, max_ctx, T, fails == f0 ? "PASS" : "FAIL",
           first / 1048576.0, narr, G / 1048576.0, d_create / 1048576.0, top / 1048576.0, T, ev, ev_single, ev_straddle,
           calls_plenty, calls_scarce, grows_scarce, hook_bytes_seen / 1048576.0, T, rs.kv_bad, rs.ik_bad, watch.size(), e_o,
           top / 1048576.0, (top - first) / 1048576.0, freed / 1048576.0, e_o2, -leak / 1048576.0);
}

// No hook call can free anything: the step goes into the headroom while 128 MB stay free; below that attn_try_reserve says no and
// the core works on with the rows it had; attn_trim gives back what was taken for nothing.
static void test_growth_refused() {
    const int f0 = fails;
    if (!gpu::vmm_available()) return;
    const size_t G = gpu::vmm_granularity(), MB = (size_t)1 << 20;
    const gpu::AttDims d{16, 1, 4096, 1, 64, 100, 1e-6f};
    Stream s = make_stream(d, 8, 5, 0);
    gpu::AttCore* a = gpu::attn_create(d, s.qnw, s.qnb, s.knw, s.knb, 1 << 20, mk_opts(true, false, true));
    const size_t first = gpu::attn_bytes_committed(a), base = first + 900 * MB;
    const int cap = gpu::attn_capacity(a);
    g_core = a;
    g_hook_mode = 2; g_hook_calls = 0;
    gpu::attn_set_alloc_hook(test_hook, &g_budget);
    gpu::attn_set_alloc_headroom(1024 * MB);
    gpu::attn_dbg_set_mem_free(fake_free, nullptr);
    std::string why;
    g_budget = base;                               // 900 MB free, the headroom is 1024
    EXPECT(gpu::attn_try_reserve(a, cap + 1, &why) && gpu::attn_capacity(a) > cap && g_hook_calls >= 1 && why.empty());
    const int cap1 = gpu::attn_capacity(a);
    gpu::attn_reserve(a, cap1 + 1);                // the same for a caller that would end the process
    EXPECT(gpu::attn_capacity(a) > cap1);
    const int cap2 = gpu::attn_capacity(a);
    g_budget = gpu::attn_bytes_committed(a) + 128 * MB + G + G / 2;      // room for one more chunk of the K/V rows, not for two
    EXPECT(!gpu::attn_try_reserve(a, 3 * cap2, &why) && !why.empty());
    EXPECT(gpu::attn_capacity(a) >= cap2 && gpu::attn_len(a) == 0);
    gpu::attn_trim(a, cap2);
    EXPECT(gpu::attn_capacity(a) == cap2);
    gpu::attn_trim(a, 1);
    EXPECT(gpu::attn_bytes_committed(a) == first);
    gpu::attn_set_alloc_hook(nullptr, nullptr);
    gpu::attn_set_alloc_headroom(0);
    gpu::attn_dbg_set_mem_free(nullptr, nullptr);
    g_core = nullptr;
    gpu::attn_destroy(a);
    printf("a growth that nobody can make room for: into the headroom while 128 MB stay free, then refused without a stop : %s\n", fails == f0 ? "PASS" : "FAIL");
}

// child modes: a growth that cannot be satisfied must die (exit code 1)
static int child_grow(const char* what) {
    gpu::init();
    gpu::AttDims d{16, 1, 4096, 1, 64, 100, 1e-6f};
    Stream s = make_stream(d, 8, 5, 0);
    g_core = nullptr;
    g_budget = 1000;                                    // 1000 bytes of "free VRAM"
    if (!strcmp(what, "nohook")) {                      // no room and no hook, already at creation
        gpu::attn_dbg_set_mem_free(fake_free, nullptr);
        gpu::attn_create(d, s.qnw, s.qnb, s.knw, s.knb, 4096, mk_opts(true, false, true));
    } else {                                            // "refuse": the hook returns false ; "loop": it returns true for ever without freeing
        gpu::AttCore* a = gpu::attn_create(d, s.qnw, s.qnb, s.knw, s.knb, 4096, mk_opts(false, false, true));
        gpu::attn_dbg_set_mem_free(fake_free, nullptr);
        g_hook_mode = 2;
        if (!strcmp(what, "refuse")) gpu::attn_set_alloc_hook(test_hook, &g_budget);
        else gpu::attn_set_alloc_hook(+[](size_t, void*) { return true; }, nullptr);
        gpu::attn_reserve(a, 4000);                     // needs more chunks
    }
    gpu::sync();
    printf("child '%s': NOT dead\n", what);
    return 0;
}

static void test_growth_fatal(const char* exe) {
    const int f0 = fails;
    for (const char* what : {"nohook", "refuse", "loop"}) {
        std::string cmd = strf("\"\"%s\" --child-grow %s >NUL 2>&1\"", exe, what);
        const int rc = system(cmd.c_str());
        if (rc != 1) { printf("FAIL growth '%s' did not die (exit code %d)\n", what, rc); fails++; }
    }
    printf("a growth that cannot be satisfied dies with exit code 1 (no hook; hook returns false; hook returns true 64 times without freeing) : %s\n",
           fails == f0 ? "PASS" : "FAIL");
}

// ---- 300,000-token cache ----------------------------------------------------------------------------------------------
// The cache is filled with synthetic rows by upload (attn_dbg_set_len); then single tokens and one batch of 4 are
// stepped at a few context lengths, and scores, selection and output are checked on the CPU over the whole context.
static void big_cache(bool fp8, int LMAX) {
    const int f0 = fails;
    const gpu::AttDims d{64, 16, 64, 4, 128, 2048, 1e-6f};
    const Lay L(d);
    const int hd = d.head_dim, id = d.idx_dim, qc = d.qkv_cols(), ic = d.ikw_cols(), iqc = d.iq_cols(), oc = d.out_cols(), nq = d.heads * hd;
    Rng r(fp8 ? 4242 : 4343);
    std::vector<f32> qnw(d.dim, 1.0f), qnb(d.dim, 0.0f), knw(id), knb(id);
    for (auto& x : knw) x = r.uni(0.5f, 1.5f);
    for (auto& x : knb) x = 0.3f * r.gauss();
    gpu::AttOpts o = mk_opts(fp8, false, true);
    gpu::sync();
    const size_t free0 = gpu::mem_free();
    gpu::AttCore* a = gpu::attn_create(d, qnw, qnb, knw, knb, LMAX, o);
    gpu::attn_dbg_set_len(a, LMAX);
    const double committed_mb = gpu::attn_bytes_committed(a) / 1048576.0, dfree_mb = ((double)free0 - (double)gpu::mem_free()) / 1048576.0;
    // Synthetic rows. Indexer keys: every third row is one of 7 pool keys (large groups of exactly equal scores, spread
    // over every block of the selection); rows 5 mod 1000 are zero keys.
    RefX ref(d, knw, knb, o);
    ref.K.resize((size_t)LMAX * hd); ref.V.resize((size_t)LMAX * hd); ref.IK.resize((size_t)LMAX * id);
    ref.len = LMAX;
    {
        std::vector<f32> pool(7 * (size_t)id);
        for (auto& x : pool) x = r.gauss();
        if (fp8) {
            std::vector<u8> kv((size_t)LMAX * L.kvstr), ik((size_t)LMAX * L.ikstr), prow(7 * (size_t)L.ikstr);
            for (int p = 0; p < 7; p++) L.ik_row(pool.data() + (size_t)p * id, prow.data() + (size_t)p * L.ikstr);
            for (int j = 0; j < LMAX; j++) {
                u8* kr = kv.data() + (size_t)j * L.kvstr;
                for (int x = 0; x < 2 * L.hd4; x += 8) { const u64 v = r.next() & 0xF7F7F7F7F7F7F7F7ull; memcpy(kr + x, &v, 8); }     // E <= 14: never the NaN code
                kr[2 * L.hd4] = (u8)(119 + r.below(4)); kr[2 * L.hd4 + 1] = (u8)(119 + r.below(4));
                u8* ir = ik.data() + (size_t)j * L.ikstr;
                if (j % 3 == 0) memcpy(ir, prow.data() + (size_t)((j / 3) % 7) * L.ikstr, L.ikstr);
                else if (j % 1000 != 5) {
                    for (int x = 0; x < id; x += 8) { const u64 v = r.next() & 0xF7F7F7F7F7F7F7F7ull; memcpy(ir + x, &v, 8); }
                    ir[L.id4] = (u8)(118 + r.below(3));
                }
                L.kv_values(kr, ref.K.data() + (size_t)j * hd, ref.V.data() + (size_t)j * hd);
                L.ik_values(ir, ref.IK.data() + (size_t)j * id);
            }
            gpu::upload(gpu::attn_KV8(a), kv.data(), kv.size());
            gpu::upload(gpu::attn_IK8(a), ik.data(), ik.size());
        } else {
            for (auto& x : ref.K) x = r.uni(-1.0f, 1.0f);
            for (auto& x : ref.V) x = r.uni(-1.0f, 1.0f);
            for (int j = 0; j < LMAX; j++) {
                f32* ir = ref.IK.data() + (size_t)j * id;
                if (j % 3 == 0) memcpy(ir, pool.data() + (size_t)((j / 3) % 7) * id, 4 * (size_t)id);
                else if (j % 1000 == 5) memset(ir, 0, 4 * (size_t)id);
                else for (int x = 0; x < id; x++) ir[x] = r.uni(-2.0f, 2.0f);
            }
            gpu::upload_vec(gpu::attn_K(a), ref.K);
            gpu::upload_vec(gpu::attn_V(a), ref.V);
            gpu::upload_vec(gpu::attn_IK(a), ref.IK);
        }
    }
    gpu::sync();
    const double dfree_up_mb = ((double)free0 - (double)gpu::mem_free()) / 1048576.0;      // after the uploads
    gpu::dptr dq = gpu::alloc_n<f32>((size_t)NC_MAX_B * qc), dk = gpu::alloc_n<f32>((size_t)NC_MAX_B * ic), di = gpu::alloc_n<f32>((size_t)NC_MAX_B * iqc),
              dout = gpu::alloc_n<f32>((size_t)NC_MAX_B * oc);
    double e_o = 0.0, e_sc = 0.0, d_b = 0.0;
    int rows = 0, sel_bad = 0, sel_ref_diff = 0, sel_ref_unexplained = 0, zero_rows = 0, tie_cut = 0, b_bitequal = 0, row_bad = 0;
    // one engine step of B tokens at pos0 (rows >= pos0 are dropped first); every row of it is checked; returns the outputs
    auto step = [&](int pos0, int B, const std::vector<f32>& tq, const std::vector<f32>& tk, const std::vector<f32>& ti) {
        gpu::upload(dq, tq.data(), (size_t)B * qc * 4); gpu::upload(dk, tk.data(), (size_t)B * ic * 4); gpu::upload(di, ti.data(), (size_t)B * iqc * 4);
        gpu::fill8(dout, 0xFF, (size_t)NC_MAX_B * oc * 4);
        gpu::attn_step(a, dq, dk, di, dout, B, pos0);
        std::vector<f32> go = gpu::download_vec<f32>(dout, (size_t)B * oc);
        ref.truncate(pos0);                             // mirror: the rows the step wrote replace the reference rows
        const Rows rr = fetch_rows(a, B, pos0);
        RowStats rs;
        for (int b = 0; b < B; b++) check_and_push(ref, rr, b, tq.data() + (size_t)b * qc, tk.data() + (size_t)b * ic, rs);
        row_bad += rs.kv_bad + rs.ik_bad;
        std::vector<f32> oref(oc);
        for (int b = 0; b < B; b++) {
            const int Lb = pos0 + b + 1;
            const auto gsc = gpu::download_vec<f32>(gpu::attn_dbg_scores(a) + (size_t)b * LMAX * 4, Lb);
            const auto gsel = gpu::download_vec<i32>(gpu::attn_dbg_sel(a) + (size_t)b * d.idx_topk * 4, d.idx_topk);
            const std::vector<f32> q = ref.query(ti.data() + (size_t)b * iqc);
            const std::vector<f32> scr = ref.scores(Lb, tk.data() + (size_t)b * ic, q.data());
            e_sc = std::max(e_sc, err_scaled(gsc.data(), scr.data(), Lb));
            const std::vector<int> want = ref_topk(gsc, d.idx_topk);           // brute force on the engine's own scores: exact
            bool same = true;
            for (int x = 0; x < d.idx_topk; x++) same = same && gsel[x] == want[x];
            if (!same) sel_bad++;
            // against the selection made from the reference's scores: the two may only differ in positions whose
            // score is within rounding distance of the cut
            const std::vector<int> selr = ref_topk(scr, d.idx_topk);
            std::vector<f32> sorted(scr);
            std::nth_element(sorted.begin(), sorted.begin() + (d.idx_topk - 1), sorted.end(), [](f32 x, f32 y) { return x > y; });
            const double thr = sorted[d.idx_topk - 1];
            std::vector<int> diff;
            std::set_symmetric_difference(want.begin(), want.end(), selr.begin(), selr.end(), std::back_inserter(diff));
            if (!diff.empty()) sel_ref_diff++;
            for (int j : diff) if (std::fabs((double)scr[j] - thr) > 1e-5 * (std::fabs(thr) + 1e-3)) { sel_ref_unexplained++; break; }
            f32 gthr = gsc[want[0]];
            for (int j : want) gthr = std::min(gthr, gsc[j]);
            long long n_eq = 0, n_eq_sel = 0;
            for (int x = 0; x < Lb; x++) n_eq += gsc[x] == gthr;
            for (int j : want) n_eq_sel += gsc[j] == gthr;
            if (n_eq_sel < n_eq) tie_cut++;                                    // the cut falls inside a group of equal scores
            bool allz = true;
            for (int x = 0; x < Lb && allz; x++) allz = gsc[x] == 0.0f;
            if (allz) { zero_rows++; for (int x = 0; x < d.idx_topk; x++) if (gsel[x] != x) { sel_bad++; break; } }
            const std::vector<int> S(gsel.begin(), gsel.end());
            ref.attend_set(S, tq.data() + (size_t)b * qc, oref.data());
            e_o = std::max(e_o, err_scaled(go.data() + (size_t)b * oc, oref.data(), oc));
            rows++;
        }
        return go;
    };
    auto token = [&](int kind, std::vector<f32>& tq, std::vector<f32>& tk, std::vector<f32>& ti) {
        const size_t q0 = tq.size(), k0 = tk.size(), i0 = ti.size();
        tq.resize(q0 + qc); tk.resize(k0 + ic); ti.resize(i0 + iqc);
        for (int x = 0; x < nq; x++) tq[q0 + x] = 2.0f * r.gauss();
        for (int x = nq; x < qc; x++) tq[q0 + x] = r.gauss();
        for (int x = 0; x < ic; x++) tk[k0 + x] = r.gauss();
        for (int x = 0; x < iqc; x++) ti[i0 + x] = r.gauss();
        if (kind == 1) for (int x = 0; x < iqc; x++) ti[i0 + x] = 0.0f;                                        // every score 0
        if (kind == 2) for (int x = 0; x < d.idx_heads; x++) tk[k0 + id + x] = -std::fabs(tk[k0 + id + x]);     // scores <= 0: the zeros win
        if (kind == 3) for (int x = 0; x < d.idx_heads; x++) tk[k0 + id + x] = std::fabs(tk[k0 + id + x]);
    };
    // a batch of 4 at the top, then the same four tokens one by one
    {
        std::vector<f32> tq, tk, ti;
        for (int b = 0; b < 4; b++) token(b, tq, tk, ti);
        const std::vector<f32> o4 = step(LMAX - 4, 4, tq, tk, ti);
        for (int b = 0; b < 4; b++) {
            const std::vector<f32> o1 = step(LMAX - 4 + b, 1, std::vector<f32>(tq.begin() + (size_t)b * qc, tq.begin() + (size_t)(b + 1) * qc),
                                             std::vector<f32>(tk.begin() + (size_t)b * ic, tk.begin() + (size_t)(b + 1) * ic),
                                             std::vector<f32>(ti.begin() + (size_t)b * iqc, ti.begin() + (size_t)(b + 1) * iqc));
            d_b = std::max(d_b, err_scaled(o1.data(), o4.data() + (size_t)b * oc, oc));
            b_bitequal += memcmp(o1.data(), o4.data() + (size_t)b * oc, 4 * (size_t)oc) == 0;
        }
    }
    int kind = 0;
    std::string lens;
    for (int Lc : {LMAX, 524288, 262144, 131073, 65536, 20000, 2049}) {       // descending: each step truncates to its context
        if (Lc > LMAX) continue;
        for (int rep = 0; rep < 2; rep++) {
            std::vector<f32> tq, tk, ti;
            token(kind++ % 4, tq, tk, ti);
            step(Lc - 1, 1, tq, tk, ti);
        }
        lens += strf("%d ", Lc);
    }
    EXPECT(e_o <= TOL);
    EXPECT(e_sc <= TOL);
    EXPECT(sel_bad == 0);
    EXPECT(sel_ref_unexplained == 0);
    EXPECT(row_bad == 0);
    EXPECT(zero_rows >= 3 && tie_cut >= 3);
    EXPECT(d_b <= 1e-5);
    printf("%d-token cache, %s, heads=%d hd=%d idx=%dx%d topk=%d, synthetic rows (1/3 from 7 pool keys, zero keys), committed %.0f MB (mem_free -%.0f MB; -%.0f MB after uploading the rows) : %s\n"
           "    a batch of 4 at the top + single tokens at contexts %s: %d rows checked on the CPU over their whole context: scores %.2e, selection != brute "
           "force on the GPU scores %d, o %.2e ; rows with every score 0: %d (positions 0..%d selected) ; rows whose cut falls inside a group of equal "
           "scores: %d ; selection differs from the double reference's in %d rows (%d not explained by scores within 1e-5 of the cut) ; appended rows "
           "wrong %d ; B=4 vs the same tokens one by one: %.1e (%d of 4 rows bit-identical)\n",
           LMAX, fp8 ? "FP8 " : "fp32", d.heads, hd, d.idx_heads, id, d.idx_topk, committed_mb, dfree_mb, dfree_up_mb, fails == f0 ? "PASS" : "FAIL",
           lens.c_str(), rows, e_sc, sel_bad, e_o, zero_rows, d.idx_topk - 1, tie_cut, sel_ref_diff, sel_ref_unexplained, row_bad, d_b, b_bitequal);
    gpu::release(dq); gpu::release(dk); gpu::release(di); gpu::release(dout);
    gpu::attn_destroy(a);
}

// ---- performance at long contexts (Nano dimensions, one layer) -----------------------------------------------------
static void perf_long(bool fp8, int LMAX) {
    const gpu::AttDims d{3072, 16, 256, 4, 128, 2048, 1e-6f};
    const Lay L(d);
    gpu::AttOpts o = mk_opts(fp8, false, true);
    Stream s = make_stream(d, 8, 777, 0);
    gpu::sync();
    const size_t free0 = gpu::mem_free();
    gpu::AttCore* a = gpu::attn_create(d, s.qnw, s.qnb, s.knw, s.knb, LMAX, o);
    Timer tg;
    gpu::attn_dbg_set_len(a, LMAX);
    const double t_reserve = tg.ms();
    Rng r(99);
    {   // synthetic rows
        const gpu::dptr base[3] = {fp8 ? gpu::attn_KV8(a) : gpu::attn_K(a), fp8 ? gpu::attn_IK8(a) : gpu::attn_V(a), fp8 ? 0 : gpu::attn_IK(a)};
        const size_t stride[3] = {fp8 ? (size_t)L.kvstr : (size_t)d.head_dim * 4, fp8 ? (size_t)L.ikstr : (size_t)d.head_dim * 4, (size_t)d.idx_dim * 4};
        for (int x = 0; x < (fp8 ? 2 : 3); x++) {
            std::vector<u8> buf((size_t)LMAX * stride[x] + 8);
            if (fp8) {
                for (size_t i = 0; i + 8 <= buf.size(); i += 8) { const u64 v = r.next() & 0xF7F7F7F7F7F7F7F7ull; memcpy(&buf[i], &v, 8); }
                for (int j = 0; j < LMAX; j++) {
                    u8* row = buf.data() + (size_t)j * stride[x];
                    if (x == 0) for (int q = 0; q < 4; q++) row[2 * L.hd4 + q] = (u8)(118 + (j + q) % 5);
                    else { row[L.id4] = (u8)(119 + j % 3); row[L.id4 + 1] = row[L.id4 + 2] = row[L.id4 + 3] = 0; }
                }
            } else {
                f32* f = (f32*)buf.data();
                for (size_t i = 0; i < (size_t)LMAX * stride[x] / 4; i++) f[i] = (f32)((int)(r.next() >> 40) - 8388608) * (1.0f / 8388608.0f);
            }
            gpu::upload(base[x], buf.data(), (size_t)LMAX * stride[x]);
        }
    }
    GpuStream g(s);
    std::vector<f32> zq((size_t)NC_MAX_B * d.iq_cols(), 0.0f);
    gpu::dptr dzero = gpu::upload_new(zq);
    printf("PERF long contexts, Nano dimensions, one layer, %s caches (%zu bytes/token), progressive reservation: %d tokens committed in %.1f ms = %.0f MB "
           "(mem_free -%.0f MB)\n", fp8 ? "FP8" : "fp32", gpu::attn_bytes_per_token(a), LMAX, t_reserve, gpu::attn_bytes_committed(a) / 1048576.0,
           ((double)free0 - (double)gpu::mem_free()) / 1048576.0);
    const size_t JB = 160u << 20;
    gpu::dptr junk = gpu::alloc(JB);
    auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    for (int Lc : {2049, 8192, 32768, 65536, 131072, 262144}) {
        if (Lc > LMAX) continue;
        for (int B : {1, 4}) {
            if (B == 4 && Lc != 262144 && Lc != 8192) continue;
            gpu::attn_dbg_set_len(a, Lc - B);
            gpu::attn_step(a, g.qkv, g.ikw, g.iq, g.o, B, Lc - B);
            gpu::sync();
            const int N = Lc > 100000 ? 40 : 120;
            std::vector<double> queued, synced, fl, cold, ties;
            for (int rep = 0; rep < 7; rep++) {
                gpu::sync();
                Timer t;
                for (int i = 0; i < N; i++) gpu::attn_step(a, g.qkv, g.ikw, g.iq, g.o, B, Lc - B);      // overwrites the last B rows
                gpu::sync();
                queued.push_back(t.us() / N);
                Timer t2;
                for (int i = 0; i < 20; i++) { gpu::attn_step(a, g.qkv, g.ikw, g.iq, g.o, B, Lc - B); gpu::sync(); }
                synced.push_back(t2.us() / 20);
                // The engine's situation: gigabytes of weights are read between two steps of a layer, so nothing of the
                // cache is left in the GPU's L2 cache. Emulated by overwriting a 160 MB buffer before the step.
                { gpu::sync(); Timer t3; gpu::fill8(junk, (u8)rep, JB); gpu::sync(); fl.push_back(t3.us()); }
                { gpu::sync(); Timer t3; gpu::fill8(junk, (u8)(rep + 1), JB); gpu::attn_step(a, g.qkv, g.ikw, g.iq, g.o, B, Lc - B); gpu::sync(); cold.push_back(t3.us()); }
                gpu::sync();
                Timer t4;                                                                             // every score equal (zero query)
                for (int i = 0; i < N; i++) gpu::attn_step(a, g.qkv, g.ikw, dzero, g.o, B, Lc - B);
                gpu::sync();
                ties.push_back(t4.us() / N);
            }
            printf("PERF   %s L=%-6d B=%d : %7.1f us/step queued without sync (median of 7; min %.1f) | launch+sync %7.1f us | cache-cold %7.1f us "
                   "(flush+step+sync %.0f - flush+sync %.0f) | every score equal %7.1f us\n",
                   fp8 ? "FP8 " : "fp32", Lc, B, med(queued), *std::min_element(queued.begin(), queued.end()), med(synced),
                   med(cold) - med(fl), med(cold), med(fl), med(ties));
        }
    }
    auto ov = gpu::download_vec<f32>(g.o, d.out_cols());
    bool ok = true;
    for (f32 v : ov) ok = ok && v == v;
    EXPECT(ok);
    gpu::release(junk); gpu::release(dzero);
    gpu::attn_destroy(a);
}

// The dense regime (the usual one) with FP8 caches against fp32 caches, same measurement as perf(): tokens stepped
// through attn_step itself, the last B rows overwritten N times.
static void perf_dense() {
    const gpu::AttDims d{3072, 16, 256, 4, 128, 2048, 1e-6f};
    Stream s = make_stream(d, 8, 777, 0);
    GpuStream g(s);
    const int qc = d.qkv_cols();
    const size_t JB = 160u << 20;
    gpu::dptr junk = gpu::alloc(JB);
    auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    for (int fp8 = 0; fp8 <= 1; fp8++) {
        gpu::AttCore* a = gpu::attn_create(d, s.qnw, s.qnb, s.knw, s.knb, 8192, mk_opts(fp8 != 0, false, true));
        for (int L : {1, 64, 512, 2048}) {
            for (int B : {1, 4}) {
                if (B == 4 && L != 2048) continue;
                while (gpu::attn_len(a) < L - B) {
                    const int n = std::min(4, L - B - gpu::attn_len(a));
                    gpu::attn_step(a, g.qkv + (size_t)(gpu::attn_len(a) % 4) * qc * 4, g.ikw, g.iq, g.o, n, gpu::attn_len(a));
                }
                std::vector<double> queued, synced, fl, cold;
                for (int rep = 0; rep < 7; rep++) {
                    const int N = 1000;
                    gpu::sync();
                    Timer t;
                    for (int i = 0; i < N; i++) gpu::attn_step(a, g.qkv, g.ikw, g.iq, g.o, B, L - B);
                    gpu::sync();
                    queued.push_back(t.us() / N);
                    Timer t2;
                    for (int i = 0; i < 50; i++) { gpu::attn_step(a, g.qkv, g.ikw, g.iq, g.o, B, L - B); gpu::sync(); }
                    synced.push_back(t2.us() / 50);
                    { gpu::sync(); Timer t3; gpu::fill8(junk, (u8)rep, JB); gpu::sync(); fl.push_back(t3.us()); }
                    { gpu::sync(); Timer t3; gpu::fill8(junk, (u8)(rep + 1), JB); gpu::attn_step(a, g.qkv, g.ikw, g.iq, g.o, B, L - B); gpu::sync(); cold.push_back(t3.us()); }
                }
                printf("PERF   dense %s L=%-5d B=%d (%d launches) : %7.2f us/step queued without sync (median of 7; min %.2f) | launch+sync %6.1f us | "
                       "cache-cold %6.1f us (flush+step+sync %.0f - flush+sync %.0f)\n",
                       fp8 ? "FP8 " : "fp32", L, B, fp8 ? 3 : 2, med(queued), *std::min_element(queued.begin(), queued.end()), med(synced),
                       med(cold) - med(fl), med(cold), med(fl));
            }
        }
        gpu::attn_destroy(a);
    }
    gpu::release(junk);
}

// latency of a growth step in the middle of generation: wall time of the attn_step calls that commit a chunk
static void perf_growth() {
    for (int fp8 = 0; fp8 <= 1; fp8++) {
        const gpu::AttDims d{16, 1, 4096, 1, 2048, 64, 1e-6f};       // 8-40 KB per token: a chunk every few hundred tokens
        Stream s = make_stream(d, 4, 31, 0);
        gpu::AttCore* a = gpu::attn_create(d, s.qnw, s.qnb, s.knw, s.knb, 1 << 20, mk_opts(fp8 != 0, false, true));
        GpuStream g(s);
        std::vector<double> grow, plain;
        size_t committed = gpu::attn_bytes_committed(a), biggest = 0;
        for (int t = 0; t < 6000; t++) {
            Timer tm;
            gpu::attn_step(a, g.qkv, g.ikw, g.iq, g.o, 1, t);
            const double us = tm.us();
            const size_t now = gpu::attn_bytes_committed(a);
            if (now != committed) { grow.push_back(us); biggest = std::max(biggest, now - committed); } else plain.push_back(us);
            committed = now;
        }
        gpu::sync();
        std::sort(grow.begin(), grow.end()); std::sort(plain.begin(), plain.end());
        Timer tr;
        gpu::attn_reset(a);
        const double t_reset = tr.us();
        printf("PERF   growth %s: %zu attn_step calls committed memory while earlier kernels were queued (steps of 2 MB up to %.0f MB): median %.0f us, "
               "max %.0f us, against %.1f us for a call that does not grow ; attn_reset releasing %.0f MB: %.0f us\n",
               fp8 ? "FP8 " : "fp32", grow.size(), biggest / 1048576.0, grow[grow.size() / 2], grow.back(), plain[plain.size() / 2],
               (committed - gpu::attn_bytes_committed(a)) / 1048576.0, t_reset);
        gpu::attn_destroy(a);
    }
}

static void run_fp8() {
    selfcheck();
    fp8_rows_exact();
    // dense regime
    run_x("tiny, dense", {96, 2, 32, 2, 32, 2048, 1e-6f}, 70, 101, 0, mk_opts(true));
    run_x("tiny, dense, edge rows", {96, 2, 32, 2, 32, 2048, 1e-6f}, 70, 102, 0, mk_opts(true), 1);
    run_x("nano, dense, edge rows", {3072, 16, 256, 4, 128, 2048, 1e-6f}, 90, 103, 0, mk_opts(true), 1);
    run_x("nano, dense, edge rows, zero bias", {3072, 16, 256, 4, 128, 2048, 1e-6f}, 60, 104, 0, mk_opts(true), 2);
    run_x("odd sizes, dense, edge rows", {50, 3, 40, 3, 20, 1000, 1e-5f}, 75, 105, 0, mk_opts(true), 1);
    run_x("hd 600 (5 groups, last of 88)", {64, 2, 600, 1, 300, 4096, 1e-6f}, 30, 106, 0, mk_opts(true), 1);
    run_x("q read from global (40 heads x 256)", {64, 40, 256, 2, 32, 4096, 1e-6f}, 21, 107, 0, mk_opts(true));
    // sparse regime
    run_x("tiny, topk 8, ties", {96, 2, 32, 2, 32, 8, 1e-6f}, 70, 108, 5, mk_opts(true));
    run_x("tiny, topk 8, ties, edge, zero bias", {96, 2, 32, 2, 32, 8, 1e-6f}, 70, 109, 5, mk_opts(true), 2);
    run_x("nano width, topk 8, ties, edge", {3072, 16, 256, 4, 128, 8, 1e-6f}, 60, 110, 4, mk_opts(true), 1);
    run_x("nano width, topk 8, ties, edge", {3072, 16, 256, 4, 128, 8, 1e-6f}, 60, 110, 4, mk_opts(true, true), 1);
    run_x("odd sizes, topk 13, ties, eps .3", {50, 3, 40, 3, 20, 13, 0.3f}, 90, 111, 6, mk_opts(true, true), 1);
    run_x("1 indexer head, topk 5, ties", {32, 3, 24, 1, 16, 5, 1e-6f}, 80, 112, 3, mk_opts(true));
    run_x("topk 1", {32, 2, 16, 2, 16, 1, 1e-6f}, 40, 113, 4, mk_opts(true));
    run_x("nano, 300 tokens, topk 64, ties", {3072, 16, 256, 4, 128, 64, 1e-6f}, 300, 114, 3, mk_opts(true, false, true), 1);
    // FP8 query with fp32 caches; the single-block selection kernel; reserved-range caches with small shapes
    run_x("tiny, topk 8, ties", {96, 2, 32, 2, 32, 8, 1e-6f}, 70, 115, 5, mk_opts(false, true));
    run_x("nano width, topk 8, ties", {3072, 16, 256, 4, 128, 8, 1e-6f}, 60, 116, 4, mk_opts(false, true));
    run_x("tiny, topk 8, ties", {96, 2, 32, 2, 32, 8, 1e-6f}, 70, 117, 5, mk_opts(false, false, false, SINGLE));
    run_x("tiny, topk 8, ties", {96, 2, 32, 2, 32, 8, 1e-6f}, 70, 118, 5, mk_opts(true, false, false, SINGLE));
    run_x("many candidates, topk 64, ties", {64, 4, 64, 2, 32, 64, 1e-6f}, 1500, 119, 3, mk_opts(true, false, true));
    run_x("many candidates, topk 64, ties", {64, 4, 64, 2, 32, 64, 1e-6f}, 1500, 119, 3, mk_opts(false, false, true));
    run_x("many candidates, topk 64, ties", {64, 4, 64, 2, 32, 64, 1e-6f}, 1500, 119, 3, mk_opts(false, false, false, SINGLE));
}

static void run_grow(const char* exe) {
    test_growth_fatal(exe);
    test_growth_refused();
    test_growth("wide K/V", {16, 1, 4096, 1, 64, 100, 1e-6f}, 700, 201, false);       // K, V: 128 tokens per 2 MB chunk
    test_growth("wide K/V", {16, 1, 4096, 1, 64, 100, 1e-6f}, 1300, 202, true);       // KV row of 8256 bytes: 254.02 tokens per chunk
    test_growth("wide key", {16, 2, 32, 1, 8192, 100, 1e-6f}, 400, 203, false);       // indexer key: 64 tokens per chunk
    test_growth("wide key", {16, 2, 32, 1, 8192, 100, 1e-6f}, 1300, 204, true);       // 8196 bytes: 255.9 tokens per chunk
}

} // namespace lc

// =====================================================================================================================
// LONG-CONTEXT ADVERSARIAL TESTS (namespace lcr): written independently, sharing nothing with namespace lc.
//   * inject(): the indexer scores are INJECTED exactly. With 4 indexer heads, queries (+1, -1, x, 0) on the first key
//     dimension and head weights (+c, -c, 0, 0) with c = sqrt(4 * idx_dim), the score of a cached position is exactly
//     the first value of its indexer key, of either sign (c / sqrt(idx_heads * idx_dim) = 1 exactly). The test uploads
//     keys whose first values follow adversarial distributions (huge tie groups, cuts inside a tie group, values that
//     differ only in the low / middle key bits, +-0, +-inf, NaN scores, denormals, monotone ramps) into caches of up to
//     1,048,576 positions and checks, for B = 4 and B = 1 at many context lengths: every score bit for bit, the
//     selection against a plain partial sort (ties -> lower position; NaN ranks like -inf, as in ref/ncref.py), and
//     the attention output (q = 0 -> the mean of the selected V rows).
//   * grow_exact(): commits at exactly the chunk boundary (a row that ends on the last byte of a chunk must not grow,
//     the next row must), for an fp32 and an FP8 array; overwrite / truncate / reset; chunk_bytes; attn_reserve.
//   * self_fp8(): a token alone in its context returns its own DEQUANTISED V, not the fp32 V it was given.
// =====================================================================================================================
namespace lcr {

static double e4(u8 c) { const int E = (c >> 3) & 15, m = c & 7; const double v = E ? (8 + m) * std::ldexp(1.0, E - 10) : m / 512.0; return (c & 0x80) ? -v : v; }
static double sb2(u8 b) { return b ? std::ldexp(1.0, (int)b - 127) : 0.0; }

// positions of the k largest scores among sc[0..L), ties -> the lower position, NaN ranks like -inf; ascending
static std::vector<int> pick(const f32* sc, int L, int k) {
    std::vector<int> idx(L);
    std::iota(idx.begin(), idx.end(), 0);
    auto key = [&](int j) { const f32 v = sc[j]; return v != v ? -std::numeric_limits<f32>::infinity() : v; };
    auto before = [&](int x, int y) { const f32 a = key(x), b = key(y); return a > b || (a == b && x < y); };
    if (k < L) std::nth_element(idx.begin(), idx.begin() + k, idx.end(), before);      // `before` is a strict total order
    idx.resize(k);
    std::sort(idx.begin(), idx.end());
    return idx;
}

struct Key8 { u8 code, sb; };
static const int NKIND = 16;
static const char* kind_name(int k) {
    static const char* n[NKIND] = {"random", "all equal", "all zero", "two levels", "K-1 above a plateau", "K above a plateau", "K+1 above a plateau",
                                   "low key bits", "middle key bits", "increasing", "decreasing", "non-positive with +-0", "+-inf", "NaN scores",
                                   "denormals", "-1 / 0 / +1"};
    return n[k];
}
// key[j]: the first value of the indexer key of position j (what is uploaded) ; k8[j]: its FP8 code and scale byte.
// The expected score is key[j], except in the NaN mode (kind 13, fp32 only) where a key of +inf scores NaN.
static void fill(int kind, bool fp8, int LMAX, int K, u64 seed, std::vector<f32>& key, std::vector<Key8>& k8) {
    Rng r(seed);
    const f32 inf = std::numeric_limits<f32>::infinity();
    key.assign(LMAX, 0.0f);
    k8.assign(fp8 ? LMAX : 0, Key8{0, 0});
    auto put = [&](int j, f32 v32, int code, int sb) {
        if (fp8) { k8[j] = Key8{(u8)code, (u8)sb}; key[j] = (f32)(e4((u8)code) * sb2((u8)sb)); }
        else key[j] = v32;
    };
    auto rnd32 = [&] { return bits_f32((u32)((r.next() & 1) << 31) | (u32)((100 + r.below(51)) << 23) | (u32)(r.next() & 0x7FFFFF)); };
    auto rnd8 = [&] { return (int)(r.below(127) | ((r.next() & 1) << 7)); };
    if (fp8 && (kind == 12 || kind == 13)) kind = 0;                       // no infinities in an FP8 cache
    for (int j = 0; j < LMAX; j++) {
        switch (kind) {
            case 0: put(j, rnd32(), rnd8(), 100 + r.below(51)); break;
            case 1: put(j, 3.25f, 0x55, 127); break;
            case 2: put(j, 0.0f, 0, 0); break;
            case 3: { const bool hi = r.next() & 1; put(j, hi ? 2.0f : 1.0f, hi ? 0x45 : 0x44, 127); break; }
            case 4: case 5: case 6: put(j, 1.0f, 0x38, 127); break;
            case 7: put(j, bits_f32(0x40490000u | (u32)(r.next() & 0x3FF)), 0x50 + r.below(8), 127); break;
            case 8: put(j, bits_f32(0x40400000u | ((u32)(r.next() & 0x7FF) << 10)), 0x40 + r.below(48), 127); break;
            case 9: case 10: {
                const int jj = kind == 9 ? j : LMAX - 1 - j;
                const long long idx = (long long)jj * (127 * 30) / LMAX;
                put(j, (f32)(jj / 7), (int)(idx % 127), (int)(110 + idx / 127));
                break;
            }
            case 11:
                if (r.below(4) == 0) { const bool neg = r.next() & 1; put(j, neg ? -0.0f : 0.0f, neg ? 0x80 : 0, r.below(2) ? 127 : 0); }
                else put(j, -std::fabs(rnd32()), 0x80 | (1 + r.below(126)), 100 + r.below(51));
                break;
            case 12: put(j, j % 3 == 1 ? -inf : r.below(LMAX / 10 + 1) == 0 ? inf : rnd32(), 0, 0); break;
            case 13: put(j, j % 5 == 2 ? -inf : ((j < 4 * K && r.below(8) == 0) || r.below(100) == 0) ? inf : ((r.next() & 1) ? 2.0f : 1.0f), 0, 0); break;
            case 14: put(j, bits_f32((u32)((r.next() & 1) << 31) | (u32)(1 + r.next() % 0x7FFFFF)), (int)(r.below(16) | ((r.next() & 1) << 7)), 1 + r.below(3)); break;
            default: { const int s = r.below(3); put(j, (f32)(s - 1), s == 0 ? 0xB8 : s == 1 ? 0x00 : 0x38, 127); break; }
        }
    }
    if (kind >= 4 && kind <= 6) {                                           // exactly K-1 / K / K+1 positions above the plateau
        const int span = std::min(LMAX, 3 * K + 5), want = std::min(span, K - 5 + kind);
        std::vector<int> pos(span);
        std::iota(pos.begin(), pos.end(), 0);
        for (int x = 0; x < want; x++) { std::swap(pos[x], pos[x + r.below(span - x)]); put(pos[x], 2.0f, 0x38, 128); }
    }
}

struct Stat { long long rows = 0, sparse_rows = 0, score_bad = 0, sel_bad = 0, o_bad = 0, ident_bad = 0, tie_cut = 0, nan_rows = 0, self_out = 0; double e_o = 0.0; };

static void inject(const char* name, bool fp8, int ID, int K, int LMAX, int max_ctx, const std::vector<int>& kinds, std::vector<int> lens, int big_from = 0) {
    const int f0 = fails;
    Timer tm;
    const gpu::AttDims d{8, 1, 4, 4, ID, K, 1e-6f};
    const int hd = 4, qc = d.qkv_cols(), ic = d.ikw_cols(), iqc = d.iq_cols(), oc = d.out_cols(), id4 = (ID + 3) / 4 * 4;
    const size_t ikstr = fp8 ? (size_t)id4 + 4 : (size_t)ID * 4, kvstr = fp8 ? 12 : 16;
    gpu::AttOpts o;
    o.fp8 = fp8; o.grow = true; o.big_select_from = big_from;      // big_from = 1 << 30: the single-block selection kernel
    const f32 selfs[2] = {0.0f, 1.75f * 1048576.0f};        // key value of the tokens appended by the steps (exact in FP8 too)
    const f32 vself[4] = {1.75f, -1.75f, 0.875f, 0.0f};      // their V (exact in FP8 too)
    struct Core { gpu::AttCore* a; std::vector<f32> Vm; } core[2];
    Rng r0(77 + ID + K);
    gpu::sync();
    const size_t free0 = gpu::mem_free();
    for (int c = 0; c < 2; c++) {
        std::vector<f32> qnw(d.dim, 1.0f), qnb(d.dim, 0.0f), knw(ID, 0.0f), knb(ID, 0.0f);
        knb[0] = selfs[c];
        core[c].a = gpu::attn_create(d, qnw, qnb, knw, knb, max_ctx, o);
        gpu::attn_dbg_set_len(core[c].a, LMAX);
        core[c].Vm.resize((size_t)LMAX * hd);
        if (fp8) {
            std::vector<u8> kv((size_t)LMAX * kvstr, 0);
            for (int j = 0; j < LMAX; j++) {
                u8* row = kv.data() + (size_t)j * kvstr;
                for (int x = 0; x < 8; x++) { u8 cde = (u8)r0.below(256); if ((cde & 0x7F) == 0x7F) cde ^= 1; row[x] = cde; }
                row[8] = (u8)(125 + r0.below(4)); row[9] = (u8)(126 + r0.below(3));
                for (int x = 0; x < hd; x++) core[c].Vm[(size_t)j * hd + x] = (f32)(e4(row[4 + x]) * sb2(row[9]));
            }
            gpu::upload(gpu::attn_KV8(core[c].a), kv.data(), kv.size());
        } else {
            std::vector<f32> Kh((size_t)LMAX * hd);
            for (auto& x : Kh) x = r0.uni(-1.0f, 1.0f);
            for (auto& x : core[c].Vm) x = (f32)(r0.below(4001) - 2000) * 0.125f;
            gpu::upload_vec(gpu::attn_K(core[c].a), Kh);
            gpu::upload_vec(gpu::attn_V(core[c].a), core[c].Vm);
        }
    }
    gpu::sync();
    const double vram_mb = ((double)free0 - (double)gpu::mem_free()) / 1048576.0;
    gpu::dptr dq = gpu::alloc_n<f32>((size_t)NC_MAX_B * qc), dk = gpu::alloc_n<f32>((size_t)NC_MAX_B * ic), di = gpu::alloc_n<f32>((size_t)NC_MAX_B * iqc),
              dout = gpu::alloc_n<f32>((size_t)NC_MAX_B * oc);
    {
        std::vector<f32> tq((size_t)NC_MAX_B * qc, 0.0f), tk((size_t)NC_MAX_B * ic, 0.0f);
        const f32 cw = std::sqrt((f32)(4 * ID));                            // 2 for idx_dim 1, 16 for idx_dim 64: exact
        NC_ASSERT(cw * cw == (f32)(4 * ID));
        for (int b = 0; b < NC_MAX_B; b++) {
            f32* q = tq.data() + (size_t)b * qc;                             // q = 0 | k | v
            q[4] = 0.5f; q[5] = -0.25f; q[6] = 0.0f; q[7] = 1.0f;
            for (int x = 0; x < 4; x++) q[8 + x] = vself[x];
            f32* k = tk.data() + (size_t)b * ic;                             // key projection 0 (-> the k_norm bias) | head weights
            k[ID] = cw; k[ID + 1] = -cw;
        }
        gpu::upload_vec(dq, tq); gpu::upload_vec(dk, tk);
    }
    std::sort(lens.begin(), lens.end(), std::greater<int>());
    lens.erase(std::unique(lens.begin(), lens.end()), lens.end());
    Stat st;
    std::vector<f32> key;
    std::vector<Key8> k8;
    std::vector<f32> expect;                                                 // expected score of every position
    int nk = 0;
    for (int kind : kinds) {
        const int ci = nk++ & 1;
        Core& C = core[ci];
        const bool nanmode = kind == 13 && !fp8;
        fill(kind, fp8, LMAX, K, 1000 + 31 * kind + ID + (fp8 ? 7 : 0), key, k8);
        expect = key;
        if (nanmode) for (auto& v : expect) if (v == std::numeric_limits<f32>::infinity()) v = std::numeric_limits<f32>::quiet_NaN();
        gpu::attn_dbg_set_len(C.a, LMAX);
        if (fp8) {
            std::vector<u8> ik((size_t)LMAX * ikstr, 0);
            for (int j = 0; j < LMAX; j++) { ik[(size_t)j * ikstr] = k8[j].code; ik[(size_t)j * ikstr + id4] = k8[j].sb; }
            gpu::upload(gpu::attn_IK8(C.a), ik.data(), ik.size());
        } else {
            std::vector<f32> ik((size_t)LMAX * ID, 0.0f);
            for (int j = 0; j < LMAX; j++) ik[(size_t)j * ID] = key[j];
            gpu::upload_vec(gpu::attn_IK(C.a), ik);
        }
        {
            std::vector<f32> ti((size_t)NC_MAX_B * iqc, 0.0f);
            for (int b = 0; b < NC_MAX_B; b++) { f32* q = ti.data() + (size_t)b * iqc; q[0] = 1.0f; q[ID] = -1.0f; q[2 * ID] = nanmode ? 1.0f : 0.0f; }
            gpu::upload_vec(di, ti);
        }
        for (int L : lens) {
            if (L > LMAX) continue;
            for (int B : {4, 1}) {
                const int pos0 = L - B;
                if (pos0 < 0) continue;
                gpu::fill8(dout, 0xFF, (size_t)NC_MAX_B * oc * 4);
                gpu::attn_step(C.a, dq, dk, di, dout, B, pos0);
                for (int b = 0; b < B; b++) {                                // mirror the rows the step wrote
                    expect[pos0 + b] = selfs[ci];
                    for (int x = 0; x < hd; x++) C.Vm[(size_t)(pos0 + b) * hd + x] = vself[x];
                }
                const std::vector<f32> go = gpu::download_vec<f32>(dout, (size_t)B * oc);
                const bool sparse_step = pos0 + B > K;
                for (int b = 0; b < B; b++) {
                    const int Lb = pos0 + b + 1;
                    std::vector<int> S;
                    if (Lb > K) {
                        const auto gsc = gpu::download_vec<f32>(gpu::attn_dbg_scores(C.a) + (size_t)b * max_ctx * 4, Lb);
                        const auto gsel = gpu::download_vec<i32>(gpu::attn_dbg_sel(C.a) + (size_t)b * K * 4, K);
                        bool sc_ok = true, has_nan = false;
                        for (int j = 0; j < Lb && sc_ok; j++) {
                            const f32 e = expect[j], g = gsc[j];
                            if (e != e) { has_nan = true; sc_ok = g != g; }
                            else sc_ok = f32_bits(g) == f32_bits(e + 0.0f);
                        }
                        if (!sc_ok) st.score_bad++;
                        st.nan_rows += has_nan;
                        S = pick(expect.data(), Lb, K);
                        bool same = true;
                        for (int x = 0; x < K && same; x++) same = gsel[x] == S[x];
                        if (!same) st.sel_bad++;
                        // statistics: the cut falls inside a group of equal scores ; the current token is not selected
                        f32 thr = std::numeric_limits<f32>::infinity();
                        for (int j : S) { const f32 v = expect[j] != expect[j] ? -std::numeric_limits<f32>::infinity() : expect[j]; thr = std::min(thr, v); }
                        long long n_eq = 0, n_eq_sel = 0;
                        for (int j = 0; j < Lb; j++) { const f32 v = expect[j] != expect[j] ? -std::numeric_limits<f32>::infinity() : expect[j]; n_eq += v == thr; }
                        for (int j : S) { const f32 v = expect[j] != expect[j] ? -std::numeric_limits<f32>::infinity() : expect[j]; n_eq_sel += v == thr; }
                        st.tie_cut += n_eq_sel < n_eq;
                        st.self_out += S.back() != Lb - 1;
                        st.sparse_rows++;
                    } else {
                        S.resize(Lb);
                        std::iota(S.begin(), S.end(), 0);
                        if (sparse_step) {                                   // dense row of a mixed batch: identity list
                            const auto gsel = gpu::download_vec<i32>(gpu::attn_dbg_sel(C.a) + (size_t)b * K * 4, Lb);
                            for (int x = 0; x < Lb; x++) if (gsel[x] != x) { st.ident_bad++; break; }
                        }
                    }
                    double e = 0.0, rms = 0.0, want[4];
                    for (int x = 0; x < hd; x++) {
                        double m = 0.0;
                        for (int j : S) m += C.Vm[(size_t)j * hd + x];
                        want[x] = m / (double)S.size();
                        rms += want[x] * want[x];
                    }
                    rms = std::sqrt(rms / hd);
                    for (int x = 0; x < hd; x++) {
                        const double g = go[(size_t)b * oc + x];
                        const double ex = g == g ? std::fabs(g - want[x]) / (std::fabs(want[x]) + rms + 1e-30) : 1e9;
                        e = std::max(e, ex);
                    }
                    st.e_o = std::max(st.e_o, e);
                    if (!(e <= TOL)) st.o_bad++;
                    st.rows++;
                }
            }
        }
    }
    EXPECT(st.score_bad == 0);
    EXPECT(st.sel_bad == 0);
    EXPECT(st.o_bad == 0);
    EXPECT(st.ident_bad == 0);
    EXPECT(st.sparse_rows > 0 && st.tie_cut > 0);
    std::string ks;
    for (int k : kinds) ks += strf("%s%s", ks.empty() ? "" : ", ", kind_name(k));
    printf("injected scores %-13s %s%s idx 4x%d topk=%d, %d cached positions (max_ctx %d, %.0f MB of VRAM for 2 cores, %.1f s) : %s\n"
           "    %zu distributions (%s) x %zu context lengths (%d .. %d) x B=4,1: %lld rows, %lld sparse: scores not bit-exact %lld, selection != partial sort %lld, "
           "o wrong %lld (max err %.1e), identity lists wrong %lld ; cut inside a tie group in %lld rows, current token not selected in %lld, rows with NaN scores %lld\n",
           name, fp8 ? "FP8 " : "fp32", big_from ? " single-block select" : "", ID, K, LMAX, max_ctx, vram_mb, tm.ms() / 1000.0, fails == f0 ? "PASS" : "FAIL", kinds.size(), ks.c_str(), lens.size(), lens.back(), lens.front(),
           st.rows, st.sparse_rows, st.score_bad, st.sel_bad, st.o_bad, st.e_o, st.ident_bad, st.tie_cut, st.self_out, st.nan_rows);
    gpu::release(dq); gpu::release(dk); gpu::release(di); gpu::release(dout);
    for (int c = 0; c < 2; c++) gpu::attn_destroy(core[c].a);
}

// commits at exactly the chunk boundary
static void grow_exact() {
    const int f0 = fails;
    if (!gpu::vmm_available()) { printf("FAIL grow_exact: no CUDA virtual memory management\n"); fails++; return; }
    const size_t G = gpu::vmm_granularity();
    for (int fp8 = 0; fp8 <= 1; fp8++) {
        // fp32: K and V rows of 16384 bytes -> exactly 128 rows per 2 MB chunk (indexer rows: 256 bytes)
        // FP8 : indexer rows of 4092 + 4 = 4096 bytes -> exactly 512 rows per chunk (K/V rows: 20 bytes)
        const gpu::AttDims d = fp8 ? gpu::AttDims{8, 1, 8, 1, 4092, 100000, 1e-6f} : gpu::AttDims{8, 1, 4096, 1, 64, 100000, 1e-6f};
        const int R = fp8 ? 512 : 128;                    // rows per chunk of the tight array(s)
        const int tight = fp8 ? 1 : 2, narr = fp8 ? 2 : 3;
        const int hd = d.head_dim, qc = d.qkv_cols(), ic = d.ikw_cols(), oc = d.out_cols();
        gpu::AttOpts o;
        o.fp8 = fp8 != 0; o.grow = true;
        std::vector<f32> qnw(d.dim, 1.0f), qnb(d.dim, 0.0f), knw(d.idx_dim, 1.0f), knb(d.idx_dim, 0.0f);
        gpu::AttCore* a = gpu::attn_create(d, qnw, qnb, knw, knb, 1 << 20, o);
        EXPECT(gpu::attn_progressive(a) && gpu::attn_bytes_committed(a) == narr * G && gpu::attn_capacity(a) == R);
        EXPECT(gpu::attn_bytes_per_token(a) == (fp8 ? (size_t)(2 * 8 + 4 + 4096) : (size_t)(2 * 4096 * 4 + 64 * 4)));
        // tokens: q = 0 (uniform attention), V = a pattern exact in FP8 (one group, maximum 1.75 * 2^k), so o = mean of V
        const int T = 2 * R + 8;
        Rng r(5 + fp8);
        std::vector<f32> qkv((size_t)T * qc, 0.0f), ikw((size_t)T * ic), oref((size_t)T * oc);
        for (auto& x : ikw) x = r.gauss();
        std::vector<double> acc(hd, 0.0);
        for (int t = 0; t < T; t++) {
            f32* v = qkv.data() + (size_t)t * qc + hd + hd;     // heads == 1: q[hd] | k[hd] | v[hd]
            for (int x = 0; x < hd; x++) v[x] = (f32)(r.below(15) - 7) * 0.25f;        // multiples of 1.75 / 7: on the grid of scale 2^-8
            v[t % hd] = (t & 1) ? -1.75f : 1.75f;
            for (int x = 0; x < hd; x++) { acc[x] += v[x]; oref[(size_t)t * oc + x] = (f32)(acc[x] / (t + 1)); }
        }
        gpu::dptr dq = gpu::upload_new(qkv), dk = gpu::upload_new(ikw), dout = gpu::alloc_n<f32>((size_t)T * oc);
        gpu::fill8(dout, 0xFF, (size_t)T * oc * 4);
        auto step = [&](int pos0, int B) { gpu::attn_step(a, dq + (size_t)pos0 * qc * 4, dk + (size_t)pos0 * ic * 4, 0, dout + (size_t)pos0 * oc * 4, B, pos0); };
        for (int t = 0; t < R - 4; t += 4) step(t, 4);
        EXPECT(gpu::attn_bytes_committed(a) == narr * G);
        step(R - 4, 4);                                   // rows R-4 .. R-1: the last one ends on the last byte of the chunk
        EXPECT(gpu::attn_bytes_committed(a) == narr * G && gpu::attn_capacity(a) == R && gpu::attn_len(a) == R);
        step(R - 3, 3);                                   // overwrite up to the boundary: still no growth
        EXPECT(gpu::attn_bytes_committed(a) == narr * G);
        step(R, 1);                                       // one token opens the second chunk of the tight array(s) only
        EXPECT(gpu::attn_bytes_committed(a) == (narr + tight) * G && gpu::attn_capacity(a) == 2 * R);
        for (int t = R + 1; t < 2 * R - 3; t++) step(t, 1);
        EXPECT(gpu::attn_bytes_committed(a) == (narr + tight) * G);
        step(2 * R - 3, 4);                               // rows 2R-3 .. 2R: the batch straddles the boundary by one row
        EXPECT(gpu::attn_bytes_committed(a) == (narr + 2 * tight) * G && gpu::attn_capacity(a) == 3 * R);
        for (int t = 2 * R + 1; t < T; t++) step(t, 1);
        const auto ov = gpu::download_vec<f32>(dout, (size_t)T * oc);
        const double e = err_scaled(ov.data(), oref.data(), ov.size());
        double emax = 0.0;
        for (int t = 0; t < T; t++) emax = std::max(emax, err_scaled(ov.data() + (size_t)t * oc, oref.data() + (size_t)t * oc, oc));
        EXPECT(emax <= TOL);
        (void)e;
        // truncate keeps the memory, a step below the old length does not grow, reset returns to one chunk per array
        const size_t top = gpu::attn_bytes_committed(a);
        gpu::attn_truncate(a, 3);
        step(3, 4);
        EXPECT(gpu::attn_bytes_committed(a) == top && gpu::attn_len(a) == 7);
        gpu::attn_reset(a);
        EXPECT(gpu::attn_bytes_committed(a) == narr * G && gpu::attn_len(a) == 0 && gpu::attn_capacity(a) == R);
        // after the reset the released range is committed again on demand and holds what is written to it
        gpu::fill8(dout, 0xFF, (size_t)T * oc * 4);
        for (int t = 0; t < T;) { const int B = std::min(4, T - t); step(t, B); t += B; }
        const auto ov2 = gpu::download_vec<f32>(dout, (size_t)T * oc);
        double emax2 = 0.0;
        for (int t = 0; t < T; t++) emax2 = std::max(emax2, err_scaled(ov2.data() + (size_t)t * oc, oref.data() + (size_t)t * oc, oc));
        EXPECT(emax2 <= TOL && gpu::attn_bytes_committed(a) == top);
        // attn_reserve: geometric steps beyond 16 MB keep the slack below max(one chunk, 12.5 %) per array
        const int big = fp8 ? 40000 : 5000;               // about 165 MB of rows in both modes
        gpu::attn_reserve(a, big);
        const size_t need = (size_t)big * gpu::attn_bytes_per_token(a), got = gpu::attn_bytes_committed(a);
        EXPECT(gpu::attn_capacity(a) >= big && got >= need && got <= need + need / 8 + narr * G && got % G == 0);
        gpu::attn_reserve(a, 10);                         // never shrinks
        EXPECT(gpu::attn_bytes_committed(a) == got);
        gpu::release(dq); gpu::release(dk); gpu::release(dout);
        gpu::attn_destroy(a);
        // chunk_bytes is rounded up to the granularity
        o.chunk_bytes = 5u << 20;
        gpu::AttCore* a2 = gpu::attn_create(d, qnw, qnb, knw, knb, 1 << 20, o);
        EXPECT(gpu::attn_bytes_committed(a2) == narr * 3 * G);
        gpu::attn_destroy(a2);
        printf("growth at exactly the chunk boundary, %s (%d rows per 2 MB chunk) : %s\n"
               "    row %d ends on the last byte of chunk 1: no growth; row %d commits exactly one chunk per tight array; a batch of 4 straddling by one row; "
               "overwrite / truncate keep %.0f MB, reset returns to %.0f MB, refill o err %.1e / %.1e; attn_reserve(%d) commits %.0f MB for %.0f MB of rows; "
               "chunk_bytes 5 MB -> 6 MB steps\n",
               fp8 ? "FP8 indexer rows of 4096 bytes" : "fp32 K / V rows of 16384 bytes", R, fails == f0 ? "PASS" : "FAIL", R - 1, R,
               top / 1048576.0, narr * G / 1048576.0, emax, emax2, big, got / 1048576.0, need / 1048576.0);
    }
}

// A token alone in its context: o == its own cached V for every head. With FP8 caches that is the dequantised V.
static void self_fp8() {
    const int f0 = fails;
    const gpu::AttDims d{16, 16, 256, 4, 128, 2048, 1e-6f};
    Rng r(4711);
    std::vector<f32> qnw(d.dim, 1.0f), qnb(d.dim, 0.0f), knw(d.idx_dim, 1.0f), knb(d.idx_dim, 0.0f);
    const int qc = d.qkv_cols(), ic = d.ikw_cols(), oc = d.out_cols(), hd = d.head_dim, nq = d.heads * hd;
    std::vector<f32> qkv(qc), ikw(ic);
    for (auto& x : qkv) x = 3.0f * r.gauss();
    for (auto& x : ikw) x = r.gauss();
    gpu::dptr dq = gpu::upload_new(qkv), dk = gpu::upload_new(ikw), dout = gpu::alloc_n<f32>(oc);
    double e8 = 0.0, raw_diff = 0.0, e32 = 0.0;
    for (int fp8 = 0; fp8 <= 1; fp8++) {
        gpu::AttOpts o;
        o.fp8 = fp8 != 0;
        gpu::AttCore* a = gpu::attn_create(d, qnw, qnb, knw, knb, 16, o);
        gpu::attn_step(a, dq, dk, 0, dout, 1, 0);
        const auto ov = gpu::download_vec<f32>(dout, oc);
        const f32* v = qkv.data() + nq + hd;
        if (fp8) {
            const auto row = gpu::download_vec<u8>(gpu::attn_KV8(a), gpu::attn_kv8_stride(a));
            for (int h = 0; h < d.heads; h++)
                for (int x = 0; x < hd; x++) {
                    const double want = e4(row[hd + x]) * sb2(row[2 * hd + 2 + x / 128]);     // V codes at hd, V scale bytes after the 2 K scale bytes
                    e8 = std::max(e8, std::fabs(ov[(size_t)h * hd + x] - want));
                    raw_diff = std::max(raw_diff, std::fabs((double)ov[(size_t)h * hd + x] - v[x]));
                }
        } else
            for (int h = 0; h < d.heads; h++)
                for (int x = 0; x < hd; x++) e32 = std::max(e32, std::fabs((double)ov[(size_t)h * hd + x] - v[x]));
        gpu::attn_destroy(a);
    }
    EXPECT(e8 <= 1e-6 && e32 <= 1e-6 && raw_diff > 0.02);
    printf("a token alone in its context returns its cached V: fp32 caches |o - v| %.1e ; FP8 caches |o - dequantised V| %.1e while |o - fp32 v| is %.3f : %s\n",
           e32, e8, raw_diff, fails == f0 ? "PASS" : "FAIL");
    gpu::release(dq); gpu::release(dk); gpu::release(dout);
}

static void run_all() {
    std::vector<int> all(NKIND);
    std::iota(all.begin(), all.end(), 0);
    self_fp8();
    grow_exact();
    // small top-k: every distribution, mixed dense / sparse batches right at the top-k boundary
    inject("small top-k", false, 64, 5, 6000, 6000, all, {6000, 4097, 2049, 1025, 257, 130, 66, 65, 12, 9, 8, 7, 6});
    inject("small top-k", true, 64, 64, 6000, 6000, all, {6000, 4097, 2049, 1025, 257, 130, 68, 67, 66, 65});
    inject("top-k 1", true, 64, 1, 3000, 3000, all, {3000, 2049, 513, 9, 5, 4, 3, 2});
    // the model's top-k at long contexts
    const std::vector<int> lens = {300000, 262145, 262144, 131072, 65537, 8193, 4097, 2052, 2050, 2049};
    inject("long context", false, 64, 2048, 300000, 300000, all, lens);
    inject("long context", true, 64, 2048, 300000, 300000, all, lens);
    // the single-block selection kernel (kept for cross-checks) on the same distributions
    inject("small top-k", false, 64, 5, 6000, 6000, all, {6000, 4097, 2049, 257, 66, 12, 9, 8, 7, 6}, 1 << 30);
    inject("long context", true, 64, 2048, 300000, 300000, all, {300000, 131072, 8193, 2050, 2049}, 1 << 30);
    // the full window of the model: 1,048,576 positions (address arithmetic, 4096 candidates per scoring block)
    const std::vector<int> some = {0, 3, 5, 6, 11, 13, 15};
    inject("full window", false, 1, 2048, 1 << 20, 1 << 20, some, {1 << 20, (1 << 20) - 1, 1000000, 524289, 2049});
    inject("full window", true, 64, 2048, 1 << 20, 1 << 20, some, {1 << 20, (1 << 20) - 1, 1000000, 524289, 2049});
}

} // namespace lcr

static void run_base(const char* exe) {
    test_design_signature();
    test_fatal_inputs(exe);
    test_layernorm();
    // dense regime (context never exceeds topk)
    run_seq("tiny, dense", {96, 2, 32, 2, 32, 2048, 1e-6f}, 70, 1, 0);
    run_seq("nano, dense, 90 tokens", {3072, 16, 256, 4, 128, 2048, 1e-6f}, 90, 2, 0);
    run_seq("odd sizes, dense", {50, 3, 40, 3, 20, 1000, 1e-5f}, 75, 3, 0);
    run_seq("q read from global (40 heads x 256)", {64, 40, 256, 2, 32, 4096, 1e-6f}, 21, 4, 0);
    run_seq("hd 600 (several dims per thread)", {64, 2, 600, 1, 300, 4096, 1e-6f}, 30, 5, 0);
    // sparse regime with a small topk, ties included
    run_seq("tiny, topk 8, ties", {96, 2, 32, 2, 32, 8, 1e-6f}, 70, 6, 5);
    run_seq("tiny, topk 8, no ties", {96, 2, 32, 2, 32, 8, 1e-6f}, 70, 7, 0);
    run_seq("nano width, topk 8, ties", {3072, 16, 256, 4, 128, 8, 1e-6f}, 60, 8, 4);
    run_seq("1 indexer head, topk 5, ties", {32, 3, 24, 1, 16, 5, 1e-6f}, 80, 9, 3);
    run_seq("odd sizes, topk 13, ties, eps .3", {50, 3, 40, 3, 20, 13, 0.3f}, 90, 10, 6);   // large idx_eps: its use is observable
    run_seq("topk 1", {32, 2, 16, 2, 16, 1, 1e-6f}, 40, 11, 4);
    // long contexts
    run_long("nano, dense up to 2048", {3072, 16, 256, 4, 128, 2048, 1e-6f}, 2048,  12, 0,
             {2047, 2046, 2045, 2044, 1025, 1024, 1023, 513, 512, 511, 449, 448, 447, 65, 64, 63, 9, 8, 7, 0});
    run_long("nano, crossing topk 2048", {3072, 16, 256, 4, 128, 2048, 1e-6f}, 2304, 13, 0,
             {2303, 2302, 2301, 2300, 2050, 2049, 2048, 2047, 2046});
    run_long("many candidates, topk 64, ties", {64, 4, 64, 2, 32, 64, 1e-6f}, 6000, 14, 3,
             {5999, 5998, 5997, 5996, 4097, 2049, 1025, 1024, 1023, 300, 65, 64, 63});
    run_long("topk 200 (J 8, 25 blocks), ties", {64, 2, 32, 4, 64, 200, 1e-6f}, 1500, 15, 2,
             {1499, 1498, 1497, 1496, 777, 202, 201, 200, 199});
}

int main(int argc, char** argv) {
    bool do_perf = true, perf_only = false, adv_only = false, base_only = false, lc_only = false, rev_only = false;
    const char* real_dir = nullptr;
    const char* lc_group = "";
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--noperf")) do_perf = false;
        else if (!strcmp(argv[i], "--perfonly")) perf_only = true;
        else if (!strcmp(argv[i], "--adv")) adv_only = true;
        else if (!strcmp(argv[i], "--base")) base_only = true;
        else if (!strcmp(argv[i], "--rev")) rev_only = true;
        else if (!strcmp(argv[i], "--lc")) {
            lc_only = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') lc_group = argv[++i];
            if (*lc_group && strcmp(lc_group, "fp8") && strcmp(lc_group, "grow") && strcmp(lc_group, "big") && strcmp(lc_group, "huge") && strcmp(lc_group, "perf"))
                die("--lc takes one of: fp8, grow, big, huge, perf");
        }
        else if (!strcmp(argv[i], "--real") && i + 1 < argc) real_dir = argv[++i];
        else if (!strcmp(argv[i], "--child-die") && i + 1 < argc) return child_die(argv[i + 1]);
        else if (!strcmp(argv[i], "--child-grow") && i + 1 < argc) return lc::child_grow(argv[i + 1]);
        else die("usage: t_attn [--noperf | --perfonly | --base | --adv | --lc [fp8|grow|big|huge|perf] | --rev | --real <dump dir>]");
    }
    gpu::init();
    printf("gpu: %s\n", gpu::device_name());
    auto lc_perf = [] { lc::perf_dense(); lc::perf_long(true, 262144); lc::perf_long(false, 262144); lc::perf_growth(); };
    auto lc_run = [&](const char* grp) {
        if (!*grp || !strcmp(grp, "fp8")) lc::run_fp8();
        if (!*grp || !strcmp(grp, "grow")) lc::run_grow(argv[0]);
        if (!*grp || !strcmp(grp, "big")) { lc::big_cache(true, 300000); lc::big_cache(false, 300000); }
        // beyond the default window, on request only (--lc huge): the model's full window of 1,048,576 positions (FP8)
        // and 524,288 (fp32), CPU reference over the whole context of every checked row
        if (!strcmp(grp, "huge")) { lc::big_cache(true, 1 << 20); lc::big_cache(false, 1 << 19); }
    };
    if (real_dir) { adv::real_check(real_dir); printf("ALL: %s (real-weight dumps only, the rest NOT run)\n", fails ? "FAIL" : "PASS"); return fails ? 1 : 0; }
    if (perf_only) { perf(); lc_perf(); printf("ALL: %s (performance only, correctness NOT run)\n", fails ? "FAIL" : "PASS"); return fails ? 1 : 0; }
    if (adv_only) { adv::run_all(); printf("ALL: %s (adversarial tests only, the rest NOT run)\n", fails ? "FAIL" : "PASS"); return fails ? 1 : 0; }
    if (rev_only) { lcr::run_all(); printf("ALL: %s (review tests of the long-context work only, the rest NOT run)\n", fails ? "FAIL" : "PASS"); return fails ? 1 : 0; }
    if (base_only) { run_base(argv[0]); printf("ALL: %s (original module tests only, the rest NOT run)\n", fails ? "FAIL" : "PASS"); return fails ? 1 : 0; }
    if (lc_only) {
        if (!strcmp(lc_group, "perf")) lc_perf(); else lc_run(lc_group);
        printf("ALL: %s (long-context tests%s%s only, the rest NOT run)\n", fails ? "FAIL" : "PASS", *lc_group ? ": " : "", lc_group);
        return fails ? 1 : 0;
    }
    run_base(argv[0]);
    adv::run_all();
    lc_run("");
    lcr::run_all();
    if (do_perf) { perf(); lc_perf(); }
    printf("ALL: %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
