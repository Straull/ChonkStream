// t_gdp — self-checking test of src/gpu/gdp.* against a scalar CPU implementation of docs/spec/03 §4.2-4.6
// (the LITERAL recurrence: decay, R delta-rule updates in order, read; the GPU kernel uses the rank-R rewrite of §5).
// Prints "ALL: PASS" and returns 0 on success.
// Usage: t_gdp.exe [--noperf | --perfonly | --adv | --real <dump dir>] [--geo <threads> <threads per row>]
//   --adv   only the adversarial tests (namespace adv: independent model, closed forms, shape fuzz)
//   --real  only the comparison with dumps of the real checkpoint made with ref/ncref.py (see adv::real_check)
#include "../src/gpu/gdp.h"
#include "../src/load/config.h"      // nc::ModelConfig: only the struct is used (no link dependency on src/load)
#include <algorithm>
using namespace nc;

static int fails = 0;
#define EXPECT(c) do { if (!(c)) { printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); fails++; } } while (0)

// ------------------------------------------------------------------ random numbers
struct Rng {
    u64 s;
    explicit Rng(u64 seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
    u64 next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    f32 uni() { return (f32)((next() >> 40) + 0.5) / 16777216.0f; }                 // (0, 1)
    f32 uni(f32 a, f32 b) { return a + (b - a) * uni(); }
    f32 gauss() { f32 u1 = uni(), u2 = uni(); return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853f * u2); }
};

// ------------------------------------------------------------------ scalar reference (spec 03, literal)
// F = f32 : the reference of the contract (fp32 like the engine). F = double : the same loops in double precision,
// used to tell the engine's rounding error from the fp32 reference's own rounding error.
template <class F> struct RefGdp {
    gpu::GdpDims d;
    std::vector<f32> conv, negA, dtb, onorm;   // conv [C][W]
    std::vector<F> S;                           // [H][dv][dk]
    std::vector<f32> hist;                      // [C][W-1], oldest first
    int C;
    RefGdp(const gpu::GdpDims& d_, std::vector<f32> conv_, std::vector<f32> negA_, std::vector<f32> dtb_, std::vector<f32> onorm_)
        : d(d_), conv(std::move(conv_)), negA(std::move(negA_)), dtb(std::move(dtb_)), onorm(std::move(onorm_)) {
        C = d.channels();
        reset();
    }
    void reset() {
        S.assign((size_t)d.heads * d.dv * d.dk, (F)0);
        hist.assign((size_t)C * (d.conv - 1), 0.0f);
    }
    static F sigm(F x) { return (F)1 / ((F)1 + std::exp(-x)); }
    static F softplus(F x) { return x > (F)20 ? x : std::log1p(std::exp(x)); }
    // one token: qkvg[C + H*dv], db[H + H*R] -> y[H*dv]
    void step(const f32* qkvg, const f32* db, F* y) {
        const int H = d.heads, dk = d.dk, dv = d.dv, R = d.r, W = d.conv;
        // 4.2 conv + SiLU, history takes the RAW input
        std::vector<F> m(C);
        for (int c = 0; c < C; c++) {
            F a = 0;
            for (int tap = 0; tap < W - 1; tap++) a += (F)hist[(size_t)c * (W - 1) + tap] * (F)conv[(size_t)c * W + tap];
            a += (F)qkvg[c] * (F)conv[(size_t)c * W + (W - 1)];
            m[c] = a * sigm(a);
            for (int tap = 0; tap + 1 < W - 1; tap++) hist[(size_t)c * (W - 1) + tap] = hist[(size_t)c * (W - 1) + tap + 1];
            if (W > 1) hist[(size_t)c * (W - 1) + (W - 2)] = qkvg[c];
        }
        const F* q = m.data();                       // [h][dk]
        const F* k = m.data() + H * dk;              // [h][u][dk]
        const F* v = m.data() + H * dk + H * R * dk; // [h][u][dv]
        const f32* gate = qkvg + C;                  // [h][dv]
        std::vector<F> qn(dk), kn(dk), e(dv), z(dv);
        for (int h = 0; h < H; h++) {
            // 4.3 gates
            const F g = (F)negA[h] * softplus((F)db[h] + (F)dtb[h]);
            const F alpha = std::exp(g);
            // 4.4 L2 norm of q
            F ss = 0;
            for (int j = 0; j < dk; j++) ss += q[h * dk + j] * q[h * dk + j];
            F rn = (F)1 / std::sqrt(ss + (F)1e-6);
            for (int j = 0; j < dk; j++) qn[j] = q[h * dk + j] * rn;
            // 4.5 decay once
            F* Sh = S.data() + (size_t)h * dv * dk;
            for (int i = 0; i < dv * dk; i++) Sh[i] *= alpha;
            // R delta-rule updates in order
            for (int u = 0; u < R; u++) {
                const F* ku = k + (size_t)(h * R + u) * dk;
                const F* vu = v + (size_t)(h * R + u) * dv;
                const F beta = sigm((F)db[H + h * R + u]);
                ss = 0;
                for (int j = 0; j < dk; j++) ss += ku[j] * ku[j];
                rn = (F)1 / std::sqrt(ss + (F)1e-6);
                for (int j = 0; j < dk; j++) kn[j] = ku[j] * rn;
                for (int i = 0; i < dv; i++) {
                    F sk = 0;
                    for (int j = 0; j < dk; j++) sk += Sh[(size_t)i * dk + j] * kn[j];
                    e[i] = beta * (vu[i] - sk);
                }
                for (int i = 0; i < dv; i++)
                    for (int j = 0; j < dk; j++) Sh[(size_t)i * dk + j] += e[i] * kn[j];
            }
            // read after the writes, scale dk^-0.5 ; 4.6 gate then per-head RMS norm
            const F scale = (F)1 / std::sqrt((F)dk);
            F sq = 0;
            for (int i = 0; i < dv; i++) {
                F o = 0;
                for (int j = 0; j < dk; j++) o += Sh[(size_t)i * dk + j] * qn[j];
                o *= scale;
                const F gt = (F)gate[h * dv + i];
                z[i] = o * (gt * sigm(gt));
                sq += z[i] * z[i];
            }
            const F r = (F)1 / std::sqrt(sq / (F)dv + (F)d.norm_eps);
            for (int i = 0; i < dv; i++) y[h * dv + i] = z[i] * r * (F)onorm[h * dv + i];
        }
    }
};

// ------------------------------------------------------------------ comparison
// PASS criterion: err(got, ref) = max_i |got_i - ref_i| / (|ref_i| + rms(ref))  <= 1e-4, i.e. relative to the element
// or, for elements much smaller than the vector, to the vector's scale. (An fp32 sum of dk products cannot be accurate
// relative to a result that is itself a cancellation: the fp32 literal reference differs from the same loops in double
// by up to ~1e-4 of such elements. The stricter figure below is printed for information and bounded against the
// double-precision reference.)
static double err_scaled(const f32* got, const f32* ref, size_t n) {
    double ss = 0.0;
    for (size_t i = 0; i < n; i++) ss += (double)ref[i] * ref[i];
    const double rms = std::sqrt(ss / (double)(n ? n : 1));
    double worst = 0.0;
    for (size_t i = 0; i < n; i++) {
        if (!(got[i] == got[i])) return 1e30;      // NaN
        const double den = std::fabs((double)ref[i]) + rms + 1e-30;
        worst = std::max(worst, std::fabs((double)got[i] - (double)ref[i]) / den);
    }
    return worst;
}
// strict: relative error per element with a floor of only 1% of the vector's RMS in the denominator
static double rel_err(const f32* got, const f32* ref, size_t n) {
    double ss = 0.0;
    for (size_t i = 0; i < n; i++) ss += (double)ref[i] * ref[i];
    const double rms = std::sqrt(ss / (double)(n ? n : 1));
    double worst = 0.0;
    for (size_t i = 0; i < n; i++) {
        if (!(got[i] == got[i])) return 1e30;      // NaN
        const double den = std::fabs((double)ref[i]) + 0.01 * rms + 1e-30;
        worst = std::max(worst, std::fabs((double)got[i] - (double)ref[i]) / den);
    }
    return worst;
}
static double max_abs_diff(const f32* a, const f32* b, size_t n) {
    double w = 0.0;
    for (size_t i = 0; i < n; i++) { if (!(a[i] == a[i])) return 1e30; w = std::max(w, std::fabs((double)a[i] - (double)b[i])); }
    return w;
}

static const double TOL = 1e-4;

struct Problem {
    gpu::GdpDims d;
    std::vector<f32> conv, negA, dtb, onorm;
    std::vector<f32> qkvg, db;      // [T][...]
    int T;
};

static Problem make_problem(const gpu::GdpDims& d, int T, u64 seed) {
    Problem p;
    p.d = d;
    p.T = T;
    Rng r(seed);
    const int C = d.channels(), H = d.heads;
    p.conv.resize((size_t)C * d.conv);
    for (auto& x : p.conv) x = 0.6f * r.gauss();
    p.negA.resize(H);
    for (auto& x : p.negA) x = -std::exp(r.uni(-3.0f, 0.5f));
    p.dtb.resize(H);
    for (auto& x : p.dtb) x = r.uni(-2.0f, 2.0f);
    p.onorm.resize((size_t)H * d.dv);
    for (auto& x : p.onorm) x = r.uni(0.5f, 1.5f);
    p.qkvg.resize((size_t)T * d.qkvg_cols());
    p.db.resize((size_t)T * d.db_cols());
    for (int t = 0; t < T; t++) {
        f32* q = p.qkvg.data() + (size_t)t * d.qkvg_cols();
        f32* b = p.db.data() + (size_t)t * d.db_cols();
        // tokens 20..25 are tiny: after the conv window is filled with them, |q|^2 and |k|^2 are of the order of the
        // L2 eps (1e-6) and mean(z^2) of the order of norm_eps, so the placement of both eps matters
        const f32 amp = (t >= 20 && t <= 25) ? 3e-4f : (t % 7 == 3) ? 4.0f : 1.0f;
        for (int i = 0; i < d.qkvg_cols(); i++) q[i] = amp * r.gauss();
        for (int i = 0; i < d.db_cols(); i++) b[i] = 2.0f * r.gauss();
        if (t % 9 == 4) for (int h = 0; h < H; h += 2) b[h] = 25.0f + r.uni();    // softplus linear branch (z > 20)
        if (t % 9 == 5) for (int h = 0; h < H; h++) b[h] = -30.0f;                 // alpha ~ 1
        if (t == 5) for (int i = 0; i < d.qkvg_cols(); i++) q[i] = 0.0f;           // an all-zero token in mid-sequence
        if (t == 6) for (int i = 0; i < C; i += 3) q[i] = 0.0f;
        if (t >= 20 && t <= 25) for (int i = C; i < d.qkvg_cols(); i++) q[i] = r.gauss();   // gate logits stay O(1)
    }
    return p;
}

static void run_config(const char* name, const gpu::GdpDims& d, int T, u64 seed, int geo_threads = 0, int geo_tpr = 0) {
    Problem p = make_problem(d, T, seed);
    const int qc = d.qkvg_cols(), dc = d.db_cols(), oc = d.out_cols();
    RefGdp<f32> ref(d, p.conv, p.negA, p.dtb, p.onorm);
    std::vector<f32> yref((size_t)T * oc);
    for (int t = 0; t < T; t++) ref.step(p.qkvg.data() + (size_t)t * qc, p.db.data() + (size_t)t * dc, yref.data() + (size_t)t * oc);
    // the same literal loops in double: tells how much of a difference is the fp32 reference's own rounding
    RefGdp<double> refd(d, p.conv, p.negA, p.dtb, p.onorm);
    std::vector<f32> yd((size_t)T * oc), Sd;
    {
        std::vector<double> tmp(oc);
        for (int t = 0; t < T; t++) {
            refd.step(p.qkvg.data() + (size_t)t * qc, p.db.data() + (size_t)t * dc, tmp.data());
            for (int i = 0; i < oc; i++) yd[(size_t)t * oc + i] = (f32)tmp[i];
        }
        Sd.assign(refd.S.begin(), refd.S.end());
    }

    gpu::GdpCore* g = geo_threads ? gpu::gdp_create_geo(d, p.conv, p.negA, p.dtb, p.onorm, geo_threads, geo_tpr)
                                  : gpu::gdp_create(d, p.conv, p.negA, p.dtb, p.onorm);
    gpu::dptr dq = gpu::upload_new(p.qkvg), dd = gpu::upload_new(p.db);
    gpu::dptr dy = gpu::alloc_n<f32>((size_t)T * oc);
    const size_t nS = (size_t)d.heads * d.dv * d.dk, nH = (size_t)d.channels() * (d.conv - 1);
    const int f0 = fails;

    // state must start at zero
    {
        auto S0 = gpu::download_vec<f32>(gpu::gdp_S(g), nS);
        auto H0 = gpu::download_vec<f32>(gpu::gdp_hist(g), nH);
        bool z = true;
        for (f32 x : S0) z = z && x == 0.0f;
        for (f32 x : H0) z = z && x == 0.0f;
        EXPECT(z);
    }

    // (a) B = 1, token by token
    gpu::fill8(dy, 0xFF, (size_t)T * oc * 4);      // NaN pattern: an unwritten output fails
    for (int t = 0; t < T; t++) gpu::gdp_step(g, dq + (size_t)t * qc * 4, dd + (size_t)t * dc * 4, dy + (size_t)t * oc * 4, 1);
    auto y1 = gpu::download_vec<f32>(dy, (size_t)T * oc);
    double e_first = err_scaled(y1.data(), yref.data(), oc);              // first token, empty state
    double e_y1 = 0.0, e_tiny = 0.0;
    for (int t = 0; t < T; t++) {
        const double e = err_scaled(y1.data() + (size_t)t * oc, yref.data() + (size_t)t * oc, oc);
        e_y1 = std::max(e_y1, e);
        if (t >= 20 && t <= 25) e_tiny = std::max(e_tiny, e);
    }
    auto S1 = gpu::download_vec<f32>(gpu::gdp_S(g), nS);
    auto H1 = gpu::download_vec<f32>(gpu::gdp_hist(g), nH);
    double e_S = err_scaled(S1.data(), ref.S.data(), nS);
    double e_H = nH ? max_abs_diff(H1.data(), ref.hist.data(), nH) : 0.0;  // history is a plain copy: must be exact
    // strict metric against the double-precision loops: engine, and the fp32 literal reference itself
    double s_y = 0.0, s_yref = 0.0;
    for (int t = 0; t < T; t++) {
        s_y = std::max(s_y, rel_err(y1.data() + (size_t)t * oc, yd.data() + (size_t)t * oc, oc));
        s_yref = std::max(s_yref, rel_err(yref.data() + (size_t)t * oc, yd.data() + (size_t)t * oc, oc));
    }
    double s_S = rel_err(S1.data(), Sd.data(), nS), s_Sref = rel_err(ref.S.data(), Sd.data(), nS);
    EXPECT(e_first <= TOL);
    EXPECT(e_y1 <= TOL);
    EXPECT(e_S <= TOL);
    EXPECT(e_H == 0.0);
    // the engine must not be materially less accurate than the literal fp32 loop
    EXPECT(s_y <= std::max(1e-4, 4.0 * s_yref));
    EXPECT(s_S <= std::max(1e-4, 4.0 * s_Sref));

    // (b) reset, then batches of 4 (and a ragged tail); must agree with B = 1 and with the reference
    gpu::gdp_reset(g);
    gpu::fill8(dy, 0xFF, (size_t)T * oc * 4);
    for (int t = 0; t < T;) {
        int B = std::min(4, T - t);
        gpu::gdp_step(g, dq + (size_t)t * qc * 4, dd + (size_t)t * dc * 4, dy + (size_t)t * oc * 4, B);
        t += B;
    }
    auto y4 = gpu::download_vec<f32>(dy, (size_t)T * oc);
    double e_y4 = 0.0;
    for (int t = 0; t < T; t++) e_y4 = std::max(e_y4, err_scaled(y4.data() + (size_t)t * oc, yref.data() + (size_t)t * oc, oc));
    double d_14 = max_abs_diff(y4.data(), y1.data(), (size_t)T * oc);
    auto S4 = gpu::download_vec<f32>(gpu::gdp_S(g), nS);
    auto H4 = gpu::download_vec<f32>(gpu::gdp_hist(g), nH);
    double d_S14 = max_abs_diff(S4.data(), S1.data(), nS);
    EXPECT(e_y4 <= TOL);
    EXPECT(rel_err(y4.data(), y1.data(), (size_t)T * oc) <= 1e-5);
    EXPECT(err_scaled(S4.data(), ref.S.data(), nS) <= TOL);
    EXPECT(rel_err(S4.data(), S1.data(), nS) <= 1e-5);
    EXPECT(nH == 0 || max_abs_diff(H4.data(), ref.hist.data(), nH) == 0.0);

    // (c) reset, mixed batch sizes 1,2,3,4,1,2,... ; snapshot after `cut` tokens, run on, restore, re-run
    gpu::gdp_reset(g);
    gpu::fill8(dy, 0xFF, (size_t)T * oc * 4);
    gpu::dptr snap = gpu::alloc_n<f32>(gpu::gdp_state_floats(g));
    EXPECT(gpu::gdp_state_floats(g) == nS + nH);
    int cut = -1;
    for (int t = 0, i = 0; t < T; i++) {
        int B = std::min(1 + i % 4, T - t);
        if (cut < 0 && t >= T / 2) { cut = t; gpu::gdp_save(g, snap); }
        gpu::gdp_step(g, dq + (size_t)t * qc * 4, dd + (size_t)t * dc * 4, dy + (size_t)t * oc * 4, B);
        t += B;
    }
    auto ym = gpu::download_vec<f32>(dy, (size_t)T * oc);
    EXPECT(rel_err(ym.data(), y1.data(), (size_t)T * oc) <= 1e-5);
    double d_1m = max_abs_diff(ym.data(), y1.data(), (size_t)T * oc);
    // rollback: restore the snapshot and recompute the tail token by token
    EXPECT(cut >= 0);
    gpu::gdp_load(g, snap);
    gpu::fill8(dy, 0xFF, (size_t)T * oc * 4);
    for (int t = cut; t < T; t++) gpu::gdp_step(g, dq + (size_t)t * qc * 4, dd + (size_t)t * dc * 4, dy + (size_t)t * oc * 4, 1);
    auto yr = gpu::download_vec<f32>(dy, (size_t)T * oc);
    double d_roll = max_abs_diff(yr.data() + (size_t)cut * oc, y1.data() + (size_t)cut * oc, (size_t)(T - cut) * oc);
    EXPECT(rel_err(yr.data() + (size_t)cut * oc, y1.data() + (size_t)cut * oc, (size_t)(T - cut) * oc) <= 1e-5);

    // (d) reset really clears: the first tokens reproduce the first run exactly
    gpu::gdp_reset(g);
    {
        auto S0 = gpu::download_vec<f32>(gpu::gdp_S(g), nS);
        auto H0 = gpu::download_vec<f32>(gpu::gdp_hist(g), nH);
        bool z = true;
        for (f32 x : S0) z = z && x == 0.0f;
        for (f32 x : H0) z = z && x == 0.0f;
        EXPECT(z);
    }
    int n0 = std::min(T, 3);
    for (int t = 0; t < n0; t++) gpu::gdp_step(g, dq + (size_t)t * qc * 4, dd + (size_t)t * dc * 4, dy + (size_t)t * oc * 4, 1);
    auto y0 = gpu::download_vec<f32>(dy, (size_t)n0 * oc);
    EXPECT(max_abs_diff(y0.data(), y1.data(), (size_t)n0 * oc) == 0.0);

    // (e) all-zero first token on an empty state: output exactly zero, no NaN, state stays zero
    gpu::gdp_reset(g);
    {
        std::vector<f32> zq(qc, 0.0f), zd(dc, 0.0f);
        gpu::dptr dzq = gpu::upload_new(zq), dzd = gpu::upload_new(zd);
        gpu::fill8(dy, 0xFF, (size_t)oc * 4);
        gpu::gdp_step(g, dzq, dzd, dy, 1);
        auto yz = gpu::download_vec<f32>(dy, oc);
        bool z = true;
        for (f32 x : yz) z = z && x == 0.0f;
        EXPECT(z);
        auto S0 = gpu::download_vec<f32>(gpu::gdp_S(g), nS);
        z = true;
        for (f32 x : S0) z = z && x == 0.0f;
        EXPECT(z);
        gpu::release(dzq); gpu::release(dzd);
    }

    printf("%-30s H=%d dk=%d dv=%d R=%d W=%d T=%d : %s\n"
           "    vs fp32 literal reference (criterion <= 1e-4): y(B=1) %.2e  first token %.2e  tiny tokens %.2e  y(B=4) %.2e  S %.2e  hist %.1e\n"
           "    max abs diff GPU vs GPU: B4-B1 %.1e  mixed-B1 %.1e  rollback %.1e  S(B4)-S(B1) %.1e\n"
           "    strict (1%% floor) vs double loops: y engine %.2e / fp32 literal %.2e ; S engine %.2e / fp32 literal %.2e\n",
           name, d.heads, d.dk, d.dv, d.r, d.conv, T, fails == f0 ? "PASS" : "FAIL",
           e_y1, e_first, e_tiny, e_y4, e_S, e_H, d_14, d_1m, d_roll, d_S14, s_y, s_yref, s_S, s_Sref);
    gpu::release(dq); gpu::release(dd); gpu::release(dy); gpu::release(snap);
    gpu::gdp_destroy(g);
}

// the literal loop must itself match the rank-R rewrite on the CPU in double precision (sanity of the algebra used
// by the kernel, independent of the GPU): one head, random data
static void check_algebra() {
    const int dk = 24, dv = 10, R = 4;
    Rng r(99);
    std::vector<double> S(dv * dk), k(R * dk), q(dk), v(R * dv), beta(R);
    for (auto& x : S) x = r.gauss();
    for (auto& x : v) x = r.gauss();
    for (auto& x : beta) x = r.uni();
    auto unit = [&](double* p) { double s = 0; for (int j = 0; j < dk; j++) { p[j] = r.gauss(); s += p[j] * p[j]; } s = std::sqrt(s); for (int j = 0; j < dk; j++) p[j] /= s; };
    for (int u = 0; u < R; u++) unit(k.data() + u * dk);
    unit(q.data());
    const double alpha = 0.83;
    // literal
    std::vector<double> A = S, oA(dv);
    for (auto& x : A) x *= alpha;
    for (int u = 0; u < R; u++) {
        std::vector<double> e(dv);
        for (int i = 0; i < dv; i++) { double sk = 0; for (int j = 0; j < dk; j++) sk += A[i * dk + j] * k[u * dk + j]; e[i] = beta[u] * (v[u * dv + i] - sk); }
        for (int i = 0; i < dv; i++) for (int j = 0; j < dk; j++) A[i * dk + j] += e[i] * k[u * dk + j];
    }
    for (int i = 0; i < dv; i++) { double o = 0; for (int j = 0; j < dk; j++) o += A[i * dk + j] * q[j]; oA[i] = o; }
    // rewrite
    auto G = [&](int g, int j) { return g < R ? k[g * dk + j] : q[j]; };
    double worst = 0;
    for (int i = 0; i < dv; i++) {
        std::vector<double> P(R + 1, 0.0), e(R);
        for (int g = 0; g <= R; g++) for (int j = 0; j < dk; j++) P[g] += S[i * dk + j] * G(g, j);
        for (int u = 0; u < R; u++) {
            double acc = v[u * dv + i] - alpha * P[u];
            for (int m = 0; m < u; m++) { double c = 0; for (int j = 0; j < dk; j++) c += G(m, j) * G(u, j); acc -= c * e[m]; }
            e[u] = beta[u] * acc;
        }
        double o = alpha * P[R];
        for (int u = 0; u < R; u++) { double c = 0; for (int j = 0; j < dk; j++) c += G(u, j) * G(R, j); o += c * e[u]; }
        worst = std::max(worst, std::fabs(o - oA[i]));
        for (int j = 0; j < dk; j++) {
            double s = alpha * S[i * dk + j];
            for (int u = 0; u < R; u++) s += e[u] * k[u * dk + j];
            worst = std::max(worst, std::fabs(s - A[i * dk + j]));
        }
    }
    EXPECT(worst < 1e-12);
    printf("algebra (rank-R rewrite vs literal loop, double, R=4): max abs diff %.2e : %s\n", worst, worst < 1e-12 ? "PASS" : "FAIL");
}

static void perf(int geo_threads, int geo_tpr) {
    gpu::GdpDims d{24, 128, 64, 3, 4, 1e-5f};
    Problem p = make_problem(d, 8, 4242);
    gpu::GdpCore* g = geo_threads ? gpu::gdp_create_geo(d, p.conv, p.negA, p.dtb, p.onorm, geo_threads, geo_tpr)
                                  : gpu::gdp_create(d, p.conv, p.negA, p.dtb, p.onorm);
    if (geo_threads) printf("PERF geometry override: %d threads, %d threads per row\n", geo_threads, geo_tpr);
    gpu::dptr dq = gpu::upload_new(p.qkvg), dd = gpu::upload_new(p.db);
    gpu::dptr dy = gpu::alloc_n<f32>((size_t)8 * d.out_cols());
    const int qc = d.qkvg_cols(), dc = d.db_cols();
    for (int i = 0; i < 200; i++) gpu::gdp_step(g, dq, dd, dy, 1);
    gpu::sync();
    for (int B : {1, 4}) {
        std::vector<double> queued, synced;
        for (int rep = 0; rep < 7; rep++) {
            const int N = 2000;
            Timer t;
            for (int i = 0; i < N; i++) gpu::gdp_step(g, dq + (size_t)(B == 1 ? i % 8 : 0) * qc * 4, dd + (size_t)(B == 1 ? i % 8 : 0) * dc * 4, dy, B);
            gpu::sync();
            queued.push_back(t.us() / N);
            const int M = 300;
            Timer t2;
            for (int i = 0; i < M; i++) { gpu::gdp_step(g, dq, dd, dy, B); gpu::sync(); }
            synced.push_back(t2.us() / M);
        }
        std::sort(queued.begin(), queued.end());
        std::sort(synced.begin(), synced.end());
        printf("PERF gdp_step Nano (H 24, dk 128, dv 64, R 3, C 16896) B=%d : %.2f us/step queued without sync (median of 7 x 2000; min %.2f), "
               "%.1f us launch+sync\n", B, queued[3], queued[0], synced[3]);
    }
    auto y = gpu::download_vec<f32>(dy, d.out_cols());
    bool ok = true;
    for (f32 x : y) ok = ok && x == x;
    EXPECT(ok);

    // The engine's situation: 32 GDP layers, each touched once per token, with gigabytes of weights read in between
    // (state, history and conv taps are then no longer in the GPU's L2 cache). Emulated with 32 cores stepped in turn;
    // "cold" = a 256 MB buffer is overwritten before every round of 32 steps, and the time of that flush is subtracted.
    if (!geo_threads) {
        const int NL = 32;
        std::vector<gpu::GdpCore*> cores;
        for (int i = 0; i < NL; i++) cores.push_back(gpu::gdp_create(d, p.conv, p.negA, p.dtb, p.onorm));
        for (int w = 0; w < 4; w++) for (auto* c : cores) gpu::gdp_step(c, dq, dd, dy, 1);
        gpu::sync();
        const size_t JB = 256u << 20;
        gpu::dptr junk = gpu::alloc(JB);
        std::vector<double> hot, fl, cold;
        for (int rep = 0; rep < 31; rep++) {
            { Timer t; for (int r = 0; r < 20; r++) for (auto* c : cores) gpu::gdp_step(c, dq, dd, dy, 1); gpu::sync(); hot.push_back(t.us() / (20 * NL)); }
            { gpu::sync(); Timer t; gpu::fill8(junk, (u8)rep, JB); gpu::sync(); fl.push_back(t.us()); }
            { gpu::sync(); Timer t; gpu::fill8(junk, (u8)(rep + 1), JB); for (auto* c : cores) gpu::gdp_step(c, dq, dd, dy, 1); gpu::sync(); cold.push_back(t.us()); }
        }
        std::sort(hot.begin(), hot.end()); std::sort(fl.begin(), fl.end()); std::sort(cold.begin(), cold.end());
        printf("PERF gdp_step Nano, 32 cores in turn, B=1 : %.2f us/step queued (hot) ; %.2f us/step with the L2 cache flushed before each round of 32 "
               "(median flush+32 steps+sync %.0f us - median flush+sync %.0f us, /32)\n",
               hot[15], (cold[15] - fl[15]) / NL, cold[15], fl[15]);
        gpu::release(junk);
        for (auto* c : cores) gpu::gdp_destroy(c);
    }
    gpu::release(dq); gpu::release(dd); gpu::release(dy);
    gpu::gdp_destroy(g);
}

// A stand-in for nc::ModelConfig (src/load/config.h): only the members the DESIGN.md constructor reads.
struct FakeCfg {
    int gdp_heads = 2, gdp_dk = 32, gdp_dv = 16, gdp_r = 3, gdp_conv = 4;
    f32 norm_eps = 1e-5f;
    int dim = 96;
};

static void test_design_signature() {
    const int f0 = fails;
    FakeCfg cfg;
    gpu::GdpDims d{2, 32, 16, 3, 4, 1e-5f};
    Problem p = make_problem(d, 6, 31);
    gpu::GdpCore* a = gpu::gdp_create(cfg, p.conv, p.negA, p.dtb, p.onorm);      // gdp_create(const ModelConfig&, ...) of DESIGN.md
    gpu::GdpCore* b = gpu::gdp_create(d, p.conv, p.negA, p.dtb, p.onorm);
    const gpu::GdpDims& da = gpu::gdp_dims(a);
    EXPECT(da.heads == 2 && da.dk == 32 && da.dv == 16 && da.r == 3 && da.conv == 4 && da.norm_eps == 1e-5f);
    EXPECT(d.channels() == 2 * 32 + 2 * 3 * 32 + 2 * 3 * 16 && d.qkvg_cols() == d.channels() + 32 && d.db_cols() == 8 && d.out_cols() == 32);
    gpu::dptr dq = gpu::upload_new(p.qkvg), dd = gpu::upload_new(p.db);
    gpu::dptr ya = gpu::alloc_n<f32>(6 * d.out_cols()), yb = gpu::alloc_n<f32>(6 * d.out_cols());
    gpu::gdp_step(a, dq, dd, ya, 4);
    gpu::gdp_step(a, dq + (size_t)4 * d.qkvg_cols() * 4, dd + (size_t)4 * d.db_cols() * 4, ya + (size_t)4 * d.out_cols() * 4, 2);
    gpu::gdp_step(b, dq, dd, yb, 4);
    gpu::gdp_step(b, dq + (size_t)4 * d.qkvg_cols() * 4, dd + (size_t)4 * d.db_cols() * 4, yb + (size_t)4 * d.out_cols() * 4, 2);
    auto va = gpu::download_vec<f32>(ya, 6 * d.out_cols()), vb = gpu::download_vec<f32>(yb, 6 * d.out_cols());
    EXPECT(max_abs_diff(va.data(), vb.data(), va.size()) == 0.0);                // two cores of one shape are independent
    gpu::release(dq); gpu::release(dd); gpu::release(ya); gpu::release(yb);
    gpu::gdp_destroy(a); gpu::gdp_destroy(b);
    printf("DESIGN.md constructor (config struct), two independent cores of one shape: %s\n", fails == f0 ? "PASS" : "FAIL");
}

// Child mode: perform one invalid call; the module must die() (exit code 1). Reaching the end is the failure.
static int child_die(const char* what) {
    gpu::init();
    gpu::GdpDims d{2, 32, 16, 3, 4, 1e-5f};
    Problem p = make_problem(d, 6, 31);
    if (!strcmp(what, "conv")) { p.conv.pop_back(); gpu::gdp_create(d, p.conv, p.negA, p.dtb, p.onorm); }
    else if (!strcmp(what, "onorm")) { p.onorm.push_back(1.0f); gpu::gdp_create(d, p.conv, p.negA, p.dtb, p.onorm); }
    else if (!strcmp(what, "dims")) { d.r = 0; gpu::gdp_create(d, p.conv, p.negA, p.dtb, p.onorm); }
    else {
        gpu::GdpCore* g = gpu::gdp_create(d, p.conv, p.negA, p.dtb, p.onorm);
        gpu::dptr dq = gpu::upload_new(p.qkvg), dd = gpu::upload_new(p.db), y = gpu::alloc_n<f32>(6 * d.out_cols());
        if (!strcmp(what, "b5")) gpu::gdp_step(g, dq, dd, y, 5);
        else if (!strcmp(what, "b0")) gpu::gdp_step(g, dq, dd, y, 0);
        else if (!strcmp(what, "null")) gpu::gdp_step(g, dq, 0, y, 1);
    }
    gpu::sync();
    printf("child '%s': NOT dead\n", what);
    return 0;
}

static void test_fatal_inputs(const char* exe) {
    const int f0 = fails;
    int n = 0;
    for (const char* what : {"conv", "onorm", "dims", "b5", "b0", "null"}) {
        std::string cmd = strf("\"\"%s\" --child-die %s >NUL 2>&1\"", exe, what);
        const int rc = system(cmd.c_str());
        if (rc != 1) { printf("FAIL invalid input '%s' did not die (exit code %d)\n", what, rc); fails++; }
        n++;
    }
    printf("invalid inputs die with exit code 1 (%d cases, child processes): %s\n", n, fails == f0 ? "PASS" : "FAIL");
}

// =====================================================================================================================
// ADVERSARIAL TESTS. Everything below is independent of RefGdp / make_problem above:
// its own scalar model of spec 03 §4.2-4.6, its own data, and two closed-form properties that need no model at all.
// =====================================================================================================================
namespace adv {

struct Seq {
    gpu::GdpDims d;
    int T = 0;
    std::vector<f32> conv, negA, dtb, onorm;   // conv [C][W]
    std::vector<f32> x, db;                    // [T][C + H*dv], [T][H + H*R]
};

// Scalar model written from spec 03 for the review. Structured differently from RefGdp on purpose: no rolling history
// (the conv indexes the whole raw input sequence by absolute token, frames before token 0 are zero), channels are
// addressed through named index functions, the state is one matrix per head.
template <class F> struct Model {
    const Seq& s;
    int H, dk, dv, R, W, C, QC, DC;
    explicit Model(const Seq& s_) : s(s_) {
        H = s.d.heads; dk = s.d.dk; dv = s.d.dv; R = s.d.r; W = s.d.conv;
        C = H * dk + H * R * dk + H * R * dv; QC = C + H * dv; DC = H + H * R;
    }
    int cq(int h, int j) const { return h * dk + j; }                                   // §4.2 split
    int ck(int h, int u, int j) const { return H * dk + (h * R + u) * dk + j; }
    int cv(int h, int u, int i) const { return H * dk + H * R * dk + (h * R + u) * dv + i; }
    F raw(int t, int c) const { return t < 0 ? (F)0 : (F)s.x[(size_t)t * QC + c]; }
    F act(int t, int c) const {                                                         // §4.2 conv (tap W-1 = token t) + SiLU
        F a = 0;
        for (int tap = 0; tap < W; tap++) a += raw(t - (W - 1) + tap, c) * (F)s.conv[(size_t)c * W + tap];
        return a / ((F)1 + std::exp(-a));
    }
    F gate(int t, int h, int i) const { const F g = (F)s.x[(size_t)t * QC + C + h * dv + i]; return g / ((F)1 + std::exp(-g)); }
    F alpha(int t, int h) const {                                                       // §4.3
        const F z = (F)s.db[(size_t)t * DC + h] + (F)s.dtb[h];
        const F sp = z > (F)20 ? z : std::log1p(std::exp(z));
        return std::exp((F)s.negA[h] * sp);
    }
    F beta(int t, int h, int u) const { return (F)1 / ((F)1 + std::exp(-(F)s.db[(size_t)t * DC + H + h * R + u])); }
    // y [T][H*dv], S [H][dv][dk] after the last token
    void run(std::vector<F>& y, std::vector<F>& S) const {
        y.assign((size_t)s.T * H * dv, (F)0);
        S.assign((size_t)H * dv * dk, (F)0);
        std::vector<F> q(dk), k(dk), v(dv), z(dv);
        for (int t = 0; t < s.T; t++)
            for (int h = 0; h < H; h++) {
                F* M = S.data() + (size_t)h * dv * dk;
                const F al = alpha(t, h);
                for (int x = 0; x < dv * dk; x++) M[x] = al * M[x];                     // §4.5 decay, once
                for (int u = 0; u < R; u++) {
                    F ss = 0;
                    for (int j = 0; j < dk; j++) { k[j] = act(t, ck(h, u, j)); ss += k[j] * k[j]; }
                    const F inv = (F)1 / std::sqrt(ss + (F)1e-6);                       // §4.4
                    for (int j = 0; j < dk; j++) k[j] *= inv;
                    const F be = beta(t, h, u);
                    for (int i = 0; i < dv; i++) {
                        F sk = 0;
                        for (int j = 0; j < dk; j++) sk += M[(size_t)i * dk + j] * k[j];
                        v[i] = be * (act(t, cv(h, u, i)) - sk);
                    }
                    for (int i = 0; i < dv; i++)
                        for (int j = 0; j < dk; j++) M[(size_t)i * dk + j] += v[i] * k[j];
                }
                F ss = 0;
                for (int j = 0; j < dk; j++) { q[j] = act(t, cq(h, j)); ss += q[j] * q[j]; }
                const F inv = (F)1 / std::sqrt(ss + (F)1e-6);
                F ms = 0;
                for (int i = 0; i < dv; i++) {
                    F o = 0;
                    for (int j = 0; j < dk; j++) o += M[(size_t)i * dk + j] * (q[j] * inv);
                    z[i] = o / std::sqrt((F)dk) * gate(t, h, i);                        // read after the writes; §4.6 gate
                    ms += z[i] * z[i];
                }
                const F rr = (F)1 / std::sqrt(ms / (F)dv + (F)s.d.norm_eps);
                for (int i = 0; i < dv; i++) y[((size_t)t * H + h) * dv + i] = z[i] * rr * (F)s.onorm[h * dv + i];
            }
    }
    // The same sequence through the low-pass-count form of spec 03 §5 (one read pass P = S_prev.G, one rank-R write),
    // scalar. folded = false: explicitly normalised vectors. folded = true: the kernel's variant, dot products on the
    // RAW vectors and the L2 normalisation applied as scalar factors rn[g]. Diagnostic only (used with F = f32 to tell
    // what part of the engine's rounding error is inherent to that form in fp32 and what part is the GPU's own).
    void run_rewrite(std::vector<F>& y, std::vector<F>& S, bool folded = false) const {
        y.assign((size_t)s.T * H * dv, (F)0);
        S.assign((size_t)H * dv * dk, (F)0);
        const int NG = R + 1;
        std::vector<F> G((size_t)NG * dk), c((size_t)NG * NG), P(NG), e(R), z(dv), rn(NG);
        for (int t = 0; t < s.T; t++)
            for (int h = 0; h < H; h++) {
                F* M = S.data() + (size_t)h * dv * dk;
                const F al = alpha(t, h);
                for (int g = 0; g < NG; g++) {
                    F ss = 0;
                    for (int j = 0; j < dk; j++) { const F a = act(t, g < R ? ck(h, g, j) : cq(h, j)); G[(size_t)g * dk + j] = a; ss += a * a; }
                    const F inv = (F)1 / std::sqrt(ss + (F)1e-6);
                    if (folded) rn[g] = inv;
                    else { rn[g] = (F)1; for (int j = 0; j < dk; j++) G[(size_t)g * dk + j] *= inv; }
                }
                for (int a = 0; a < NG; a++)
                    for (int b = a + 1; b < NG; b++) {
                        F d = 0;
                        for (int j = 0; j < dk; j++) d += G[(size_t)a * dk + j] * G[(size_t)b * dk + j];
                        c[(size_t)a * NG + b] = d;
                    }
                F ms = 0;
                for (int i = 0; i < dv; i++) {
                    for (int g = 0; g < NG; g++) {
                        F d = 0;
                        for (int j = 0; j < dk; j++) d += M[(size_t)i * dk + j] * G[(size_t)g * dk + j];
                        P[g] = d;
                    }
                    for (int u = 0; u < R; u++) {             // e[u] carries the factor rn[u], as in the kernel
                        F acc = act(t, cv(h, u, i)) - al * (rn[u] * P[u]);
                        for (int mm = 0; mm < u; mm++) acc -= (c[(size_t)mm * NG + u] * rn[u]) * e[mm];
                        e[u] = beta(t, h, u) * acc * rn[u];
                    }
                    F o = al * P[R];
                    for (int u = 0; u < R; u++) o += c[(size_t)u * NG + R] * e[u];
                    o *= rn[R];
                    for (int j = 0; j < dk; j++) {
                        F v = al * M[(size_t)i * dk + j];
                        for (int u = 0; u < R; u++) v += e[u] * G[(size_t)u * dk + j];
                        M[(size_t)i * dk + j] = v;
                    }
                    z[i] = o / std::sqrt((F)dk) * gate(t, h, i);
                    ms += z[i] * z[i];
                }
                const F rr = (F)1 / std::sqrt(ms / (F)dv + (F)s.d.norm_eps);
                for (int i = 0; i < dv; i++) y[((size_t)t * H + h) * dv + i] = z[i] * rr * (F)s.onorm[h * dv + i];
            }
    }
};

static std::vector<int> split_ones(int T) { return std::vector<int>(T, 1); }
static std::vector<int> split_random(int T, Rng& r) {
    std::vector<int> v;
    for (int t = 0; t < T;) { int B = std::min(1 + (int)(r.next() % 4), T - t); v.push_back(B); t += B; }
    return v;
}

// Runs the sequence on the GPU with the given batch split. y is pre-filled with NaN bytes.
static std::vector<f32> gpu_run(const Seq& s, const std::vector<int>& split, std::vector<f32>* S_out = nullptr, int geo_t = 0, int geo_tpr = 0) {
    const gpu::GdpDims& d = s.d;
    const int qc = d.qkvg_cols(), dc = d.db_cols(), oc = d.out_cols();
    gpu::GdpCore* g = geo_t ? gpu::gdp_create_geo(d, s.conv, s.negA, s.dtb, s.onorm, geo_t, geo_tpr) : gpu::gdp_create(d, s.conv, s.negA, s.dtb, s.onorm);
    gpu::dptr dx = gpu::upload_new(s.x), dd = gpu::upload_new(s.db), dy = gpu::alloc_n<f32>((size_t)s.T * oc);
    gpu::fill8(dy, 0xFF, (size_t)s.T * oc * 4);
    int t = 0;
    for (int B : split) { gpu::gdp_step(g, dx + (size_t)t * qc * 4, dd + (size_t)t * dc * 4, dy + (size_t)t * oc * 4, B); t += B; }
    NC_ASSERT(t == s.T);
    auto y = gpu::download_vec<f32>(dy, (size_t)s.T * oc);
    if (S_out) *S_out = gpu::download_vec<f32>(gpu::gdp_S(g), (size_t)d.heads * d.dv * d.dk);
    gpu::release(dx); gpu::release(dd); gpu::release(dy);
    gpu::gdp_destroy(g);
    return y;
}

template <class F> static std::vector<f32> to_f32(const std::vector<F>& v) { return std::vector<f32>(v.begin(), v.end()); }

// worst err_scaled over the T rows of width n
static double rows_err(const std::vector<f32>& got, const std::vector<f32>& ref, int T, int n) {
    double w = 0.0;
    for (int t = 0; t < T; t++) w = std::max(w, err_scaled(got.data() + (size_t)t * n, ref.data() + (size_t)t * n, n));
    return w;
}

static Seq base_seq(const gpu::GdpDims& d, int T, Rng& r) {
    Seq s;
    s.d = d; s.T = T;
    const int C = d.channels(), H = d.heads;
    s.conv.resize((size_t)C * d.conv);
    for (auto& x : s.conv) x = 0.6f * r.gauss();
    s.negA.resize(H); for (auto& x : s.negA) x = -std::exp(r.uni(-3.0f, 0.5f));
    s.dtb.resize(H); for (auto& x : s.dtb) x = r.uni(-2.0f, 2.0f);
    s.onorm.resize((size_t)H * d.dv); for (auto& x : s.onorm) x = r.uni(0.5f, 1.5f) * (r.uni() < 0.3f ? -1.0f : 1.0f);
    s.x.resize((size_t)T * d.qkvg_cols()); for (auto& x : s.x) x = r.gauss();
    s.db.resize((size_t)T * d.db_cols()); for (auto& x : s.db) x = 2.0f * r.gauss();
    return s;
}

// ---- test 1: hostile data against the independent model -------------------------------------------------------------
// Long sequence without decay (alpha = 1 for long stretches: the state accumulates), keys of one token that are exact
// or near duplicates of each other (the cross terms kn_m . kn_u of the rank-R rewrite are then ~1 and its e_u are
// differences of nearly equal numbers), q aligned with a key, beta saturated at 1 and at 0, state wipes, big tokens.
static void hostile(const char* name, const gpu::GdpDims& d, int T, u64 seed) {
    const int f0 = fails;
    Rng r(seed);
    Seq s = base_seq(d, T, r);
    Model<double> md(s);
    const int H = d.heads, R = d.r, dk = d.dk, W = d.conv, QC = d.qkvg_cols(), DC = d.db_cols();
    for (int h = 0; h < H; h++)
        for (int j = 0; j < dk; j++) {
            for (int u = 1; u < R; u++)       // equal raw inputs -> equal keys: same taps for all keys of a head
                for (int tap = 0; tap < W; tap++) s.conv[(size_t)md.ck(h, u, j) * W + tap] = s.conv[(size_t)md.ck(h, 0, j) * W + tap];
            if (h & 1) for (int tap = 0; tap < W; tap++) s.conv[(size_t)md.cq(h, j) * W + tap] = s.conv[(size_t)md.ck(h, 0, j) * W + tap];
        }
    for (int t = 0; t < T; t++) {
        f32* x = s.x.data() + (size_t)t * QC;
        f32* b = s.db.data() + (size_t)t * DC;
        const int phase = (t / 12) % 5;
        if (t % 10 == 7) for (int c = 0; c < QC; c++) x[c] *= 20.0f;
        const f32 noise = phase == 1 ? 0.0f : phase == 2 ? 1e-3f : phase == 3 ? 0.05f : -1.0f;      // -1: independent keys
        if (noise >= 0.0f)
            for (int h = 0; h < H; h++)
                for (int j = 0; j < dk; j++) {
                    const f32 k0 = x[md.ck(h, 0, j)];
                    for (int u = 1; u < R; u++) x[md.ck(h, u, j)] = k0 * (1.0f + noise * r.gauss());
                    if ((h & 1) && phase != 2) x[md.cq(h, j)] = k0;                                  // q == k_0 on odd heads
                }
        for (int h = 0; h < H; h++) {
            if ((t / 25) % 3 != 1) b[h] = -30.0f - s.dtb[h];           // alpha = 1: no decay for 25 tokens at a time
            if (t % 31 == 30 && (h % 3) == 0) b[h] = 25.0f;            // wipe
            for (int u = 0; u < R; u++) {
                const f32 p = r.uni();
                if (phase >= 1 && phase <= 3 && p < 0.5f) b[H + h * R + u] = 30.0f;      // beta = 1
                else if (p > 0.9f) b[H + h * R + u] = -30.0f;                            // beta = 0
            }
        }
    }
    std::vector<double> yd, Sd;
    md.run(yd, Sd);
    std::vector<f32> yf, Sf;
    { Model<f32> mf(s); mf.run(yf, Sf); }
    const std::vector<f32> yref = to_f32(yd), Sref = to_f32(Sd);
    const int oc = d.out_cols();
    std::vector<f32> S1, Sm;
    const std::vector<f32> y1 = gpu_run(s, split_ones(T), &S1);
    Rng rs(seed + 77);
    const std::vector<f32> ym = gpu_run(s, split_random(T, rs), &Sm);
    const double e_y = rows_err(y1, yref, T, oc), e_lit = rows_err(yf, yref, T, oc);
    const double e_S = err_scaled(S1.data(), Sref.data(), S1.size()), e_Slit = err_scaled(Sf.data(), Sref.data(), Sf.size());
    // the engine may not be materially less accurate than the literal fp32 loop on the same data
    EXPECT(e_y <= std::max(1e-4, 4.0 * e_lit));
    EXPECT(e_S <= std::max(1e-4, 4.0 * e_Slit));
    EXPECT(max_abs_diff(ym.data(), y1.data(), y1.size()) == 0.0);      // random batch split == token by token
    EXPECT(max_abs_diff(Sm.data(), S1.data(), S1.size()) == 0.0);
    printf("ADV hostile %-12s H=%d dk=%d dv=%d R=%d W=%d T=%d : %s   vs double model: y engine %.2e (fp32 literal %.2e), S engine %.2e (fp32 literal %.2e)\n",
           name, d.heads, d.dk, d.dv, d.r, d.conv, T, fails == f0 ? "PASS" : "FAIL", e_y, e_lit, e_S, e_Slit);
}

// ---- test 2: closed forms that need no recurrence model -------------------------------------------------------------
// (A) "the last write is read back". If beta[h][R-1] = 1 and q == k[h][R-1] (same raw inputs and taps), then after the
//     token's last update S.kn = v[h][R-1] whatever the state was, hence
//         o[h] = silu(conv(v[h][R-1])) * dk^-0.5      for EVERY token and any history.
//     Wrong if the read came before the last write, if the wrong update index were last, if q and k were normalised
//     differently, if the read scale or the v / gate / onorm layout were off, or if the conv mixed up taps or frames.
// (B) "one decay per token". Token 0 writes once (beta = 1, 0, 0 on a zero state: S = v_0 (x) kn_0); later tokens do
//     not write (beta = sigmoid(-40) ~ 4e-18), so
//         o_t[h] = (alpha_1 ... alpha_t) * v_0 * (kn_0 . qn_t) * dk^-0.5
static void closed_forms(const char* name, const gpu::GdpDims& d, u64 seed) {
    const int f0 = fails;
    const int H = d.heads, R = d.r, dk = d.dk, dv = d.dv, W = d.conv, oc = d.out_cols();
    double eA = 0.0, eB = 0.0;
    {   // ---------------- (A)
        const int T = 90;
        Rng r(seed);
        Seq s = base_seq(d, T, r);
        Model<double> m(s);
        for (int h = 0; h < H; h++)
            for (int j = 0; j < dk; j++)
                for (int tap = 0; tap < W; tap++) s.conv[(size_t)m.cq(h, j) * W + tap] = s.conv[(size_t)m.ck(h, R - 1, j) * W + tap];
        for (int t = 0; t < T; t++) {
            f32* x = s.x.data() + (size_t)t * m.QC;
            if (t % 9 == 4) for (int c = 0; c < m.C; c++) x[c] *= 5.0f;
            for (int h = 0; h < H; h++) {
                for (int j = 0; j < dk; j++) x[m.cq(h, j)] = x[m.ck(h, R - 1, j)];
                s.db[(size_t)t * m.DC + H + h * R + (R - 1)] = 40.0f;        // sigmoid(40) == 1 in fp32
            }
        }
        std::vector<f32> want((size_t)T * oc);
        std::vector<double> z(dv);
        for (int t = 0; t < T; t++)
            for (int h = 0; h < H; h++) {
                double ms = 0.0;
                for (int i = 0; i < dv; i++) { z[i] = m.act(t, m.cv(h, R - 1, i)) / std::sqrt((double)dk) * m.gate(t, h, i); ms += z[i] * z[i]; }
                const double rr = 1.0 / std::sqrt(ms / dv + (double)d.norm_eps);
                for (int i = 0; i < dv; i++) want[((size_t)t * H + h) * dv + i] = (f32)(z[i] * rr * s.onorm[h * dv + i]);
            }
        Rng rs(seed + 5);
        const std::vector<f32> y1 = gpu_run(s, split_ones(T)), ym = gpu_run(s, split_random(T, rs));
        eA = std::max(rows_err(y1, want, T, oc), rows_err(ym, want, T, oc));
        EXPECT(eA <= 5e-4);     // S.kn = v holds up to fp32 rounding of a dk-term cancellation and (1e-6 / |k|^2)
    }
    {   // ---------------- (B)
        const int T = 24;
        Rng r(seed + 1000);
        Seq s = base_seq(d, T, r);
        Model<double> m(s);
        for (auto& x : s.negA) x = -r.uni(0.05f, 0.25f);
        for (int t = 0; t < T; t++)
            for (int h = 0; h < H; h++)
                for (int u = 0; u < R; u++) s.db[(size_t)t * m.DC + H + h * R + u] = (t == 0 && u == 0) ? 40.0f : -40.0f;
        std::vector<f32> want((size_t)T * oc);
        std::vector<double> z(dv), kn(dk), qn(dk);
        for (int h = 0; h < H; h++) {
            double ss = 0.0;
            for (int j = 0; j < dk; j++) { kn[j] = m.act(0, m.ck(h, 0, j)); ss += kn[j] * kn[j]; }
            for (int j = 0; j < dk; j++) kn[j] /= std::sqrt(ss + 1e-6);
            double prod = 1.0;
            for (int t = 0; t < T; t++) {
                if (t > 0) prod *= m.alpha(t, h);
                ss = 0.0;
                for (int j = 0; j < dk; j++) { qn[j] = m.act(t, m.cq(h, j)); ss += qn[j] * qn[j]; }
                double kq = 0.0;
                for (int j = 0; j < dk; j++) kq += kn[j] * qn[j] / std::sqrt(ss + 1e-6);
                double ms = 0.0;
                for (int i = 0; i < dv; i++) { z[i] = prod * m.act(0, m.cv(h, 0, i)) * kq / std::sqrt((double)dk) * m.gate(t, h, i); ms += z[i] * z[i]; }
                const double rr = 1.0 / std::sqrt(ms / dv + (double)d.norm_eps);
                for (int i = 0; i < dv; i++) want[((size_t)t * H + h) * dv + i] = (f32)(z[i] * rr * s.onorm[h * dv + i]);
            }
        }
        Rng rs(seed + 6);
        const std::vector<f32> y1 = gpu_run(s, split_ones(T)), ym = gpu_run(s, split_random(T, rs));
        eB = std::max(rows_err(y1, want, T, oc), rows_err(ym, want, T, oc));
        EXPECT(eB <= 1e-4);
    }
    printf("ADV closed forms %-8s H=%d dk=%d dv=%d R=%d W=%d eps=%g : %s   (A) last write read back %.2e   (B) one decay per token %.2e\n",
           name, H, dk, dv, R, W, (double)d.norm_eps, fails == f0 ? "PASS" : "FAIL", eA, eB);
}

// ---- test 3: random shapes and thread geometries against the independent model --------------------------------------
static void fuzz_shapes(u64 seed, int n_random) {
    const int f0 = fails;
    struct Cfg { gpu::GdpDims d; int gt, gtpr; };
    std::vector<Cfg> cfgs = {
        {{1, 1, 1, 1, 1, 1e-5f}, 0, 0},            // every dimension 1
        {{3, 1, 5, 2, 3, 1e-5f}, 0, 0},            // scalar keys
        {{2, 7, 1, 3, 2, 1e-3f}, 0, 0},            // scalar values (norm over one element)
        {{2, 37, 11, 1, 6, 1e-5f}, 64, 16},        // dk not a multiple of tpr, B < W-1
        {{1, 130, 70, 5, 4, 1e-5f}, 96, 32},       // 96 threads: 3 rows per pass, 24 passes
        {{4, 17, 33, 2, 5, 1e-2f}, 128, 1},
        {{2, 64, 9, 4, 8, 1e-5f}, 32, 2},
        // default geometry on both sides of the "more than 256 threads" rule of gdp_create_geo. A shape whose kernel
        // needs more registers than its thread count allows dies in gdp_step with CUDA error 701 (no ALL: PASS).
        // Found in review: the first six died with the original rule (R <= 4, CPT <= 16, dv <= 128, W <= 8 -> 512 threads).
        {{1, 256, 128, 4, 8, 1e-5f}, 0, 0}, {{1, 128, 128, 4, 8, 1e-5f}, 0, 0}, {{2, 256, 128, 4, 4, 1e-5f}, 0, 0},
        {{3, 255, 65, 4, 8, 1e-5f}, 0, 0},  {{1, 512, 128, 4, 8, 1e-5f}, 0, 0}, {{1, 128, 128, 4, 4, 1e-5f}, 0, 0},
        // just outside the rule
        {{1, 128, 128, 3, 8, 1e-5f}, 0, 0}, {{1, 128, 64, 4, 4, 1e-5f}, 0, 0},  {{1, 128, 64, 3, 5, 1e-5f}, 0, 0},
        {{1, 512, 64, 3, 4, 1e-5f}, 0, 0},  {{1, 128, 65, 3, 4, 1e-5f}, 0, 0},
        // inside the rule (more than 256 threads): Nano's head shape and its neighbours
        {{1, 128, 64, 3, 4, 1e-5f}, 0, 0},  {{2, 128, 64, 1, 1, 1e-5f}, 0, 0},  {{1, 120, 64, 3, 4, 1e-5f}, 0, 0},
        {{1, 128, 61, 3, 4, 1e-5f}, 0, 0},  {{1, 256, 32, 3, 4, 1e-5f}, 0, 0},  {{1, 512, 16, 3, 4, 1e-5f}, 0, 0},
        {{1, 128, 40, 3, 4, 1e-5f}, 0, 0},  {{1, 113, 64, 2, 3, 1e-5f}, 0, 0},  {{1, 250, 31, 3, 4, 1e-5f}, 0, 0},
    };
    Rng r(seed);
    const int tprs[6] = {1, 2, 4, 8, 16, 32}, thr[5] = {32, 64, 96, 128, 256};
    for (int i = 0; i < n_random; i++) {
        Cfg c;
        c.d = gpu::GdpDims{1 + (int)(r.next() % 4), 1 + (int)(r.next() % 150), 1 + (int)(r.next() % 90), 1 + (int)(r.next() % 5),
                           1 + (int)(r.next() % 6), r.uni() < 0.5f ? 1e-5f : 1e-2f};
        const bool def = r.uni() < 0.4f;
        c.gt = def ? 0 : thr[r.next() % 5];
        c.gtpr = def ? 0 : tprs[r.next() % 6];
        cfgs.push_back(c);
    }
    double wy = 0.0, wS = 0.0;
    int n = 0;
    for (const Cfg& c : cfgs) {
        const int T = 37;
        Seq s = base_seq(c.d, T, r);
        for (int t = 0; t < T; t++) if (t % 11 == 6) for (int x = 0; x < c.d.channels(); x++) s.x[(size_t)t * c.d.qkvg_cols() + x] *= 1e-3f;
        std::vector<double> yd, Sd;
        Model<double>(s).run(yd, Sd);
        std::vector<f32> yf, Sf;
        Model<f32>(s).run(yf, Sf);
        const std::vector<f32> yref = to_f32(yd), Sref = to_f32(Sd);
        std::vector<f32> S1, Sm;
        const std::vector<f32> y1 = gpu_run(s, split_ones(T), &S1, c.gt, c.gtpr);
        const std::vector<f32> ym = gpu_run(s, split_random(T, r), &Sm, c.gt, c.gtpr);
        const int oc = c.d.out_cols();
        const double e_y = rows_err(y1, yref, T, oc), e_lit = rows_err(yf, yref, T, oc);
        const double e_S = err_scaled(S1.data(), Sref.data(), S1.size()), e_Slit = err_scaled(Sf.data(), Sref.data(), Sf.size());
        const bool ok = e_y <= std::max(1e-4, 4.0 * e_lit) && e_S <= std::max(1e-4, 4.0 * e_Slit) &&
                        max_abs_diff(ym.data(), y1.data(), y1.size()) == 0.0 && max_abs_diff(Sm.data(), S1.data(), S1.size()) == 0.0;
        if (!ok) {
            printf("FAIL ADV fuzz shape H=%d dk=%d dv=%d R=%d W=%d eps=%g geo %dx%d : y %.2e (literal %.2e) S %.2e (literal %.2e) batch-vs-single %.1e\n",
                   c.d.heads, c.d.dk, c.d.dv, c.d.r, c.d.conv, (double)c.d.norm_eps, c.gt, c.gtpr, e_y, e_lit, e_S, e_Slit,
                   max_abs_diff(ym.data(), y1.data(), y1.size()));
            fails++;
        }
        wy = std::max(wy, e_y); wS = std::max(wS, e_S);
        n++;
    }
    printf("ADV fuzz: %d shapes / thread geometries (dims of 1, dk not a multiple of the row split, 96 threads, ...) : %s   worst y %.2e, worst S %.2e vs double model\n",
           n, fails == f0 ? "PASS" : "FAIL", wy, wS);
}

// ---- optional: real weights ------------------------------------------------------------------------------------------
// `t_gdp --real <dir>`: <dir> holds raw little-endian fp32 dumps of GDP blocks of the REAL checkpoint produced with
// ref/ncref.py (per block b: gdp<b>_qkvg [T][18432], _db [T][96], _conv [16896][4], _negA, _dtb, _onorm, and ncref's
// own results _y [T][1536], _S, _hist). Not part of the default run (the dumps are not in the repository).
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

static void real_check(const std::string& dir, int geo_t = 0, int geo_tpr = 0) {
    const gpu::GdpDims d{24, 128, 64, 3, 4, 1e-5f};       // Mistral 5 Nano (assets/params.nano.json)
    int nb = 0;
    for (int b = 0; b < 72; b++) {
        const std::string p = dir + "/gdp" + std::to_string(b) + "_";
        Seq s;
        s.d = d;
        s.x = read_f32(p + "qkvg.bin", false);
        if (s.x.empty()) continue;
        const int f0 = fails;
        s.db = read_f32(p + "db.bin"); s.conv = read_f32(p + "conv.bin"); s.negA = read_f32(p + "negA.bin");
        s.dtb = read_f32(p + "dtb.bin"); s.onorm = read_f32(p + "onorm.bin");
        const std::vector<f32> yref = read_f32(p + "y.bin"), Sref = read_f32(p + "S.bin"), Href = read_f32(p + "hist.bin");
        s.T = (int)(s.x.size() / d.qkvg_cols());
        NC_ASSERT(s.T >= 1 && s.x.size() == (size_t)s.T * d.qkvg_cols() && s.db.size() == (size_t)s.T * d.db_cols());
        NC_ASSERT(s.conv.size() == (size_t)d.channels() * d.conv && yref.size() == (size_t)s.T * d.out_cols());
        std::vector<double> yd, Sd;
        Model<double>(s).run(yd, Sd);
        const std::vector<f32> ymod = to_f32(yd), Smod = to_f32(Sd);
        std::vector<f32> S1, Sm;
        const std::vector<f32> y1 = gpu_run(s, split_ones(s.T), &S1);
        Rng rs(900 + b);
        const std::vector<f32> ym = gpu_run(s, split_random(s.T, rs), &Sm);
        const int oc = d.out_cols();
        const double e_ref = rows_err(y1, yref, s.T, oc), e_mod = rows_err(y1, ymod, s.T, oc), e_refmod = rows_err(yref, ymod, s.T, oc);
        const double eS_ref = err_scaled(S1.data(), Sref.data(), S1.size()), eS_mod = err_scaled(S1.data(), Smod.data(), S1.size());
        EXPECT(e_ref <= 1e-4);
        EXPECT(e_mod <= std::max(1e-4, 4.0 * e_refmod));
        EXPECT(eS_ref <= 1e-4);
        EXPECT(eS_mod <= 1e-4);
        EXPECT(max_abs_diff(ym.data(), y1.data(), y1.size()) == 0.0);
        EXPECT(max_abs_diff(Sm.data(), S1.data(), S1.size()) == 0.0);
        double qk = 0.0;        // how correlated are the keys of one token in the real model? (largest |kn_0 . kn_1|)
        {
            Model<double> m(s);
            for (int t = s.T - 8; t < s.T; t++)
                for (int h = 0; h < d.heads; h++) {
                    double a = 0, bb = 0, ab = 0;
                    for (int j = 0; j < d.dk; j++) { const double k0 = m.act(t, m.ck(h, 0, j)), k1 = m.act(t, m.ck(h, 1, j)); a += k0 * k0; bb += k1 * k1; ab += k0 * k1; }
                    qk = std::max(qk, std::fabs(ab) / std::sqrt((a + 1e-6) * (bb + 1e-6)));
                }
        }
        printf("REAL gdp block %d, T=%d : %s   y: engine vs ncref %.2e, engine vs double model %.2e (ncref vs double model %.2e) ; "
               "S: engine vs ncref %.2e, vs double model %.2e ; batches == single: %s ; max |kn0.kn1| %.3f\n",
               b, s.T, fails == f0 ? "PASS" : "FAIL", e_ref, e_mod, e_refmod, eS_ref, eS_mod,
               max_abs_diff(ym.data(), y1.data(), y1.size()) == 0.0 ? "yes" : "NO", qk);
        (void)Href;
        if (s.T >= 400) {       // does the rounding error grow with the sequence length? (worst row per tenth of the run)
            std::vector<f32> yrw, Srw, yfo, Sfo, ylit, Slit, y32;
            { Model<f32> mf(s); mf.run_rewrite(yrw, Srw, false); mf.run_rewrite(yfo, Sfo, true); mf.run(ylit, Slit); }
            if (geo_t) y32 = gpu_run(s, split_ones(s.T), nullptr, geo_t, geo_tpr);
            printf("    y error vs double model per tenth of the sequence: engine / ncref (fp32 literal) / scalar fp32 literal / scalar fp32 rewrite / "
                   "scalar fp32 rewrite with folded normalisation%s\n   ", geo_t ? " / engine with the --geo geometry" : "");
            for (int k = 0; k < 10; k++) {
                const int t0 = (int)((long long)s.T * k / 10), n = (int)((long long)s.T * (k + 1) / 10) - t0;
                auto part = [&](const std::vector<f32>& v) { return std::vector<f32>(v.begin() + (size_t)t0 * oc, v.begin() + (size_t)(t0 + n) * oc); };
                const std::vector<f32> mm = part(ymod);
                printf(" %.1e/%.1e/%.1e/%.1e/%.1e", rows_err(part(y1), mm, n, oc), rows_err(part(yref), mm, n, oc), rows_err(part(ylit), mm, n, oc),
                       rows_err(part(yrw), mm, n, oc), rows_err(part(yfo), mm, n, oc));
                if (geo_t) printf("/%.1e", rows_err(part(y32), mm, n, oc));
            }
            printf("\n    S after the last token vs double model: engine %.2e, scalar fp32 literal %.2e, scalar fp32 rewrite %.2e, folded %.2e\n",
                   eS_mod, err_scaled(Slit.data(), Smod.data(), Slit.size()), err_scaled(Srw.data(), Smod.data(), Srw.size()),
                   err_scaled(Sfo.data(), Smod.data(), Sfo.size()));
            // per head: relative Frobenius error of S (engine, scalar literal) and the mean / max decay factor alpha
            Model<double> m(s);
            printf("    per head [mean alpha, max alpha | S rel. error engine, scalar fp32 literal]:\n   ");
            const size_t hs = (size_t)d.dv * d.dk;
            for (int h = 0; h < d.heads; h++) {
                double am = 0, ax = 0, n2 = 0, de = 0, dl = 0;
                for (int t = 0; t < s.T; t++) { const double a = m.alpha(t, h); am += a; ax = std::max(ax, a); }
                for (size_t x = 0; x < hs; x++) {
                    const double r = Smod[h * hs + x];
                    n2 += r * r; de += (S1[h * hs + x] - r) * (S1[h * hs + x] - r); dl += (Slit[h * hs + x] - r) * (Slit[h * hs + x] - r);
                }
                printf(" [%.4f %.6f | %.1e %.1e]", am / s.T, ax, std::sqrt(de / n2), std::sqrt(dl / n2));
                if (h % 6 == 5) printf("\n   ");
            }
            printf("\n");
        }
        nb++;
    }
    if (nb == 0) { printf("FAIL --real: no gdp<b>_qkvg.bin in %s\n", dir.c_str()); fails++; }
}

// The real nc::ModelConfig (src/load/config.h did not exist when the module was written; the module tests only used a
// stand-in struct): the DESIGN.md call site gdp_create(const ModelConfig&, ...) must compile and read the right members.
static void real_model_config() {
    const int f0 = fails;
    ModelConfig cfg;
    cfg.dim = 96; cfg.gdp_heads = 2; cfg.gdp_dk = 32; cfg.gdp_dv = 16; cfg.gdp_r = 3; cfg.gdp_conv = 4; cfg.norm_eps = 1e-5f;
    Rng r(71);
    Seq s = base_seq({2, 32, 16, 3, 4, 1e-5f}, 1, r);
    gpu::GdpCore* g = gpu::gdp_create(cfg, s.conv, s.negA, s.dtb, s.onorm);
    const gpu::GdpDims& d = gpu::gdp_dims(g);
    EXPECT(d.heads == 2 && d.dk == 32 && d.dv == 16 && d.r == 3 && d.conv == 4 && d.norm_eps == 1e-5f);
    EXPECT(d.channels() == cfg.gdp_channels() && d.out_cols() == cfg.gdp_odim() && d.qkvg_cols() == cfg.gdp_channels() + cfg.gdp_odim());
    gpu::gdp_destroy(g);
    printf("ADV gdp_create(const nc::ModelConfig&, ...) with the real src/load/config.h : %s\n", fails == f0 ? "PASS" : "FAIL");
}

// ---- test 4: long-memory heads -----------------------------------------------------------------------------------------
// Found in review on dumps of the real checkpoint: the decay factor alpha multiplies the whole state at every token,
// so a BIAS in it compounds over the memory length of a head. The kernel used the GPU's single-precision expf, whose
// error near 0 has a mean of about +0.2 ulp: heads with alpha in 0.998 .. 0.99999 drifted linearly away from every
// fp32 CPU implementation (S: 2e-5 after 1500 real tokens against 4e-6, and growing with the length).
// Here: decay factors just below 1 (as in the long-memory heads of the real block 0), weak writes (small beta) so that
// the state really remembers ~all tokens, 1500 tokens. The engine's state may not be less accurate than the scalar
// fp32 literal loop by more than a small factor; a biased alpha fails this by an order of magnitude.
static void long_memory(const char* name, const gpu::GdpDims& d, int T, u64 seed) {
    const int f0 = fails;
    Rng r(seed);
    Seq s = base_seq(d, T, r);
    const int H = d.heads, R = d.r, DC = d.db_cols();
    for (int h = 0; h < H; h++) { s.negA[h] = -r.uni(0.01f, 0.05f); s.dtb[h] = 0.0f; }
    for (int t = 0; t < T; t++)
        for (int h = 0; h < H; h++) {
            s.db[(size_t)t * DC + h] = -r.uni(2.5f, 8.0f);                       // alpha = exp(negA * softplus(.)) in ~0.996 .. 0.99999
            for (int u = 0; u < R; u++) s.db[(size_t)t * DC + H + h * R + u] = -6.0f + r.gauss();      // beta ~ 0.0025
        }
    std::vector<double> yd, Sd;
    Model<double> md(s);
    md.run(yd, Sd);
    std::vector<f32> yf, Sf, S1;
    Model<f32>(s).run(yf, Sf);
    const std::vector<f32> y1 = gpu_run(s, split_random(T, r), &S1);
    const std::vector<f32> yref = to_f32(yd);
    // relative Frobenius error of the final state per head, worst head
    double e_eng = 0.0, e_lit = 0.0, amin = 1.0, amax = 0.0;
    const size_t hs = (size_t)d.dv * d.dk;
    for (int h = 0; h < H; h++) {
        double n2 = 0, de = 0, dl = 0;
        for (size_t x = 0; x < hs; x++) {
            const double v = Sd[h * hs + x];
            n2 += v * v; de += (S1[h * hs + x] - v) * (S1[h * hs + x] - v); dl += (Sf[h * hs + x] - v) * (Sf[h * hs + x] - v);
        }
        e_eng = std::max(e_eng, std::sqrt(de / n2)); e_lit = std::max(e_lit, std::sqrt(dl / n2));
        for (int t = 0; t < T; t++) { const double a = md.alpha(t, h); amin = std::min(amin, a); amax = std::max(amax, a); }
    }
    const int oc = d.out_cols(), tail = T - T / 10;
    const std::vector<f32> yt(y1.begin() + (size_t)tail * oc, y1.end()), yrt(yref.begin() + (size_t)tail * oc, yref.end()), yft(yf.begin() + (size_t)tail * oc, yf.end());
    const double ey = rows_err(yt, yrt, T - tail, oc), eyl = rows_err(yft, yrt, T - tail, oc);
    EXPECT(e_eng <= 3.0 * e_lit + 5e-7);
    EXPECT(ey <= 3.0 * eyl + 2e-6);
    printf("ADV long memory %-6s H=%d dk=%d dv=%d R=%d T=%d, alpha in [%.5f, %.6f] : %s   final S, relative error of the worst head vs double model: "
           "engine %.2e (scalar fp32 literal %.2e) ; y of the last tenth: engine %.2e (literal %.2e)\n",
           name, H, d.dk, d.dv, R, T, amin, amax, fails == f0 ? "PASS" : "FAIL", e_eng, e_lit, ey, eyl);
}

static void run_all() {
    real_model_config();
    long_memory("tiny", {4, 32, 16, 3, 4, 1e-5f}, 1500, 401);
    long_memory("nano", {3, 128, 64, 3, 4, 1e-5f}, 1500, 402);
    hostile("tiny", {2, 32, 16, 3, 4, 1e-5f}, 330, 101);
    hostile("nano", {24, 128, 64, 3, 4, 1e-5f}, 150, 102);
    hostile("R5 odd", {3, 50, 21, 5, 3, 1e-5f}, 200, 103);
    closed_forms("tiny", {2, 32, 16, 3, 4, 0.02f}, 201);
    closed_forms("nano", {24, 128, 64, 3, 4, 1e-5f}, 202);
    closed_forms("odd", {3, 45, 19, 2, 6, 1e-3f}, 203);
    fuzz_shapes(301, 14);
}

} // namespace adv

// =====================================================================================================================
// PREFILL (gdp_prefill): must reproduce M successive gdp_step(.., 1) calls BIT FOR BIT (outputs, S and history), for
// any split into prefill calls, mixed with gdp_step, any chunk length (scratch size), any shape / thread geometry.
// =====================================================================================================================
static void test_strided() {
    const int f0 = fails;
    const gpu::GdpDims d{24, 128, 64, 3, 4, 1e-5f};
    const int T = 16, QC = d.qkvg_cols(), DC = d.db_cols(), STR = QC + DC;
    Rng r(3131);
    adv::Seq s = adv::base_seq(d, T, r);
    std::vector<f32> interleaved((size_t)T * STR, 0.0f);
    for (int t = 0; t < T; t++) {
        memcpy(interleaved.data() + (size_t)t * STR, s.x.data() + (size_t)t * QC, (size_t)QC * 4);
        memcpy(interleaved.data() + (size_t)t * STR + QC, s.db.data() + (size_t)t * DC, (size_t)DC * 4);
    }
    for (int B : {1, 2, 3, 4}) {
        gpu::GdpCore* g0 = gpu::gdp_create(d, s.conv, s.negA, s.dtb, s.onorm);
        gpu::GdpCore* g1 = gpu::gdp_create(d, s.conv, s.negA, s.dtb, s.onorm);
        gpu::dptr dx = gpu::upload_new(s.x), ddb = gpu::upload_new(s.db), di = gpu::upload_new(interleaved);
        gpu::dptr dy0 = gpu::alloc_n<f32>((size_t)T * d.out_cols()), dy1 = gpu::alloc_n<f32>((size_t)T * d.out_cols());
        for (int pos = 0; pos < T; pos += B) {
            const int n = std::min(B, T - pos);
            gpu::gdp_step(g0, dx + (size_t)pos * QC * 4, ddb + (size_t)pos * DC * 4, dy0 + (size_t)pos * d.out_cols() * 4, n);
            gpu::gdp_step_strided(g1, di + (size_t)pos * STR * 4, STR, di + ((size_t)pos * STR + QC) * 4, STR, dy1 + (size_t)pos * d.out_cols() * 4, n);
        }
        std::vector<f32> y0 = gpu::download_vec<f32>(dy0, (size_t)T * d.out_cols());
        std::vector<f32> y1 = gpu::download_vec<f32>(dy1, (size_t)T * d.out_cols());
        std::vector<f32> S0 = gpu::download_vec<f32>(gpu::gdp_S(g0), (size_t)d.heads * d.dv * d.dk);
        std::vector<f32> S1 = gpu::download_vec<f32>(gpu::gdp_S(g1), (size_t)d.heads * d.dv * d.dk);
        EXPECT(memcmp(y0.data(), y1.data(), y0.size() * 4) == 0);
        EXPECT(memcmp(S0.data(), S1.data(), S0.size() * 4) == 0);
        gpu::release(dx); gpu::release(ddb); gpu::release(di); gpu::release(dy0); gpu::release(dy1);
        gpu::gdp_destroy(g0); gpu::gdp_destroy(g1);
    }
    printf("gdp_step_strided (B=1..4 interleaved [qkvg|db] bit-exact) : %s\n", fails == f0 ? "PASS" : "FAIL");
}

static void test_rollback() {
    const int f0 = fails;
    const gpu::GdpDims d{24, 128, 64, 3, 4, 1e-5f};
    const int T = 16, QC = d.qkvg_cols(), DC = d.db_cols(), OC = d.out_cols();
    Rng r(9001);
    adv::Seq s = adv::base_seq(d, T, r);
    for (int drop : {0, 1, 2, 3, 4}) {
        gpu::GdpCore* gref = gpu::gdp_create(d, s.conv, s.negA, s.dtb, s.onorm);
        gpu::GdpCore* grb = gpu::gdp_create(d, s.conv, s.negA, s.dtb, s.onorm);
        gpu::gdp_enable_rollback(grb);
        gpu::dptr dx = gpu::upload_new(s.x), ddb = gpu::upload_new(s.db);
        gpu::dptr dy0 = gpu::alloc_n<f32>((size_t)T * OC), dy1 = gpu::alloc_n<f32>((size_t)T * OC);
        // Warmup 5 tokens
        for (int t = 0; t < 5; t++) {
            gpu::gdp_step(gref, dx + (size_t)t * QC * 4, ddb + (size_t)t * DC * 4, dy0 + (size_t)t * OC * 4, 1);
            gpu::gdp_step(grb, dx + (size_t)t * QC * 4, ddb + (size_t)t * DC * 4, dy1 + (size_t)t * OC * 4, 1);
        }
        // Speculative verify of B=4, rollback `drop`, then continue 4 more tokens
        gpu::gdp_step_verify(grb, dx + 5 * QC * 4, QC, ddb + 5 * DC * 4, DC, dy1 + 5 * OC * 4, 4);
        gpu::gdp_rollback(grb, drop);
        const int keep = 4 - drop;
        for (int t = 5; t < 5 + keep; t++)
            gpu::gdp_step(gref, dx + (size_t)t * QC * 4, ddb + (size_t)t * DC * 4, dy0 + (size_t)t * OC * 4, 1);
        const int pos = 5 + keep;
        for (int t = 0; t < 4; t++) {
            gpu::gdp_step(gref, dx + (size_t)(pos + t) * QC * 4, ddb + (size_t)(pos + t) * DC * 4, dy0 + (size_t)(pos + t) * OC * 4, 1);
            gpu::gdp_step(grb, dx + (size_t)(pos + t) * QC * 4, ddb + (size_t)(pos + t) * DC * 4, dy1 + (size_t)(pos + t) * OC * 4, 1);
        }
        auto y0 = gpu::download_vec<f32>(dy0 + (size_t)pos * OC * 4, (size_t)4 * OC);
        auto y1 = gpu::download_vec<f32>(dy1 + (size_t)pos * OC * 4, (size_t)4 * OC);
        auto S0 = gpu::download_vec<f32>(gpu::gdp_S(gref), (size_t)d.heads * d.dv * d.dk);
        auto S1 = gpu::download_vec<f32>(gpu::gdp_S(grb), (size_t)d.heads * d.dv * d.dk);
        EXPECT(memcmp(y0.data(), y1.data(), y0.size() * 4) == 0);
        EXPECT(memcmp(S0.data(), S1.data(), S0.size() * 4) == 0);
        gpu::release(dx); gpu::release(ddb); gpu::release(dy0); gpu::release(dy1);
        gpu::gdp_destroy(gref); gpu::gdp_destroy(grb);
    }
    printf("gdp_rollback (drop=0..4 O(1) ring bit-exact) : %s\n", fails == f0 ? "PASS" : "FAIL");
}

int main_existing_entry_placeholder(void); // unused
static int main_existing(int argc, char** argv);


namespace pf {

static bool bits_equal(const std::vector<f32>& a, const std::vector<f32>& b) {
    return a.size() == b.size() && (a.empty() || memcmp(a.data(), b.data(), a.size() * 4) == 0);
}
static size_t first_diff(const std::vector<f32>& a, const std::vector<f32>& b) {
    for (size_t i = 0; i < a.size() && i < b.size(); i++) if (memcmp(&a[i], &b[i], 4)) return i;
    return a.size() == b.size() ? (size_t)-1 : std::min(a.size(), b.size());
}

struct Run { std::vector<f32> y, S, H; };

// One piece of a schedule: kind 's' = gdp_step with B = n (n <= 4), 'p' = gdp_prefill of n tokens; 'r' = save state
// (n ignored), 'l' = restore the saved state and rewind the token counter to where it was saved.
struct Piece { char kind; int n; };

// Runs the problem on a fresh core with the given schedule. chunk > 0: explicit scratch of `chunk` tokens; 0: the
// module-owned scratch.
static Run run(const gpu::GdpDims& d, const std::vector<f32>& conv, const std::vector<f32>& negA, const std::vector<f32>& dtb,
               const std::vector<f32>& onorm, gpu::dptr dq, gpu::dptr dd, int T, const std::vector<Piece>& sched, int chunk,
               int geo_t = 0, int geo_tpr = 0) {
    const int qc = d.qkvg_cols(), dc = d.db_cols(), oc = d.out_cols();
    gpu::GdpCore* g = geo_t ? gpu::gdp_create_geo(d, conv, negA, dtb, onorm, geo_t, geo_tpr) : gpu::gdp_create(d, conv, negA, dtb, onorm);
    gpu::dptr dy = gpu::alloc_n<f32>((size_t)T * oc);
    gpu::fill8(dy, 0xFF, (size_t)T * oc * 4);
    const size_t per = gpu::gdp_prefill_bytes_per_token(g);
    gpu::dptr scr = chunk > 0 ? gpu::alloc(per * chunk) : 0;
    gpu::dptr snap = gpu::alloc_n<f32>(gpu::gdp_state_floats(g));
    int t = 0, t_saved = 0;
    for (const Piece& p : sched) {
        if (p.kind == 'r') { gpu::gdp_save(g, snap); t_saved = t; continue; }
        if (p.kind == 'l') { gpu::gdp_load(g, snap); t = t_saved; continue; }
        NC_ASSERT(t + p.n <= T);
        gpu::dptr q = dq + (size_t)t * qc * 4, b = dd + (size_t)t * dc * 4, y = dy + (size_t)t * oc * 4;
        if (p.kind == 's') gpu::gdp_step(g, q, b, y, p.n);
        else if (chunk > 0) gpu::gdp_prefill(g, q, b, y, p.n, scr, per * chunk);
        else gpu::gdp_prefill(g, q, b, y, p.n);
        t += p.n;
    }
    NC_ASSERT(t == T);
    Run r;
    r.y = gpu::download_vec<f32>(dy, (size_t)T * oc);
    r.S = gpu::download_vec<f32>(gpu::gdp_S(g), (size_t)d.heads * d.dv * d.dk);
    r.H = gpu::download_vec<f32>(gpu::gdp_hist(g), (size_t)d.channels() * (d.conv - 1));
    gpu::release(dy); gpu::release(snap);
    if (scr) gpu::release(scr);
    gpu::gdp_destroy(g);
    return r;
}

static std::vector<Piece> ones(int T) { return std::vector<Piece>(T, Piece{'s', 1}); }

// Compares a schedule with token-by-token gdp_step; prints and counts a failure if not bit-identical.
static bool same(const char* what, const Run& a, const Run& ref) {
    const bool ok = bits_equal(a.y, ref.y) && bits_equal(a.S, ref.S) && bits_equal(a.H, ref.H);
    if (!ok) {
        printf("FAIL prefill %s: not bit-identical to gdp_step (first diff y %lld S %lld hist %lld; max |dy| %.2e |dS| %.2e)\n", what,
               (long long)first_diff(a.y, ref.y), (long long)first_diff(a.S, ref.S), (long long)first_diff(a.H, ref.H),
               max_abs_diff(a.y.data(), ref.y.data(), a.y.size()), max_abs_diff(a.S.data(), ref.S.data(), a.S.size()));
        fails++;
    }
    return ok;
}

// Every schedule of the list against token-by-token gdp_step, on the problem of make_problem (edge tokens included),
// plus the reference loop of the existing test (fp32 literal, criterion TOL) for the full prefill.
static void schedules(const char* name, const gpu::GdpDims& d, int T, u64 seed, int geo_t = 0, int geo_tpr = 0, bool with_ref = true) {
    const int f0 = fails;
    Problem p = make_problem(d, T, seed);
    const int qc = d.qkvg_cols(), dc = d.db_cols(), oc = d.out_cols();
    gpu::dptr dq = gpu::upload_new(p.qkvg), dd = gpu::upload_new(p.db);
    const Run ref = run(d, p.conv, p.negA, p.dtb, p.onorm, dq, dd, T, ones(T), 0, geo_t, geo_tpr);
    int n = 0;
    auto chk = [&](const char* what, const std::vector<Piece>& s, int chunk) { same(strf("%s %s chunk %d", name, what, chunk).c_str(), run(d, p.conv, p.negA, p.dtb, p.onorm, dq, dd, T, s, chunk, geo_t, geo_tpr), ref); n++; };
    chk("one call", {{'p', T}}, 0);
    chk("one call", {{'p', T}}, 1);                    // chunk of one token
    chk("one call", {{'p', T}}, 7);
    chk("one call", {{'p', T}}, T);
    {   // M = 1 repeatedly, then M = 2, then M = 5
        std::vector<Piece> s1(T, Piece{'p', 1});
        chk("M=1 x T", s1, 0);
        std::vector<Piece> s2, s5;
        for (int t = 0; t < T; t += 2) s2.push_back({'p', std::min(2, T - t)});
        for (int t = 0; t < T; t += 5) s5.push_back({'p', std::min(5, T - t)});
        chk("M=2 pieces", s2, 3);
        chk("M=5 pieces", s5, 0);
    }
    chk("two calls", {{'p', T / 3}, {'p', T - T / 3}}, 0);
    chk("two calls, tiny first", {{'p', 2}, {'p', T - 2}}, 5);
    {   // mixed with gdp_step, random sizes
        Rng r(seed + 99);
        std::vector<Piece> s;
        for (int t = 0; t < T;) {
            const bool st = r.uni() < 0.5f;
            const int nn = std::min(T - t, st ? 1 + (int)(r.next() % 4) : 1 + (int)(r.next() % 23));
            s.push_back({st ? 's' : 'p', nn});
            t += nn;
        }
        chk("mixed step/prefill", s, 4);
    }
    {   // save before a prefill, run it, restore, redo it in another split (rollback across prefill)
        const int a = T / 2;
        chk("save/prefill/restore/redo", {{'s', 1}, {'p', a - 1}, {'r', 0}, {'p', T - a}, {'l', 0}, {'s', 1}, {'p', T - a - 1}}, 0);
    }
    double e_ref = 0.0;
    if (with_ref) {
        RefGdp<f32> rf(d, p.conv, p.negA, p.dtb, p.onorm);
        std::vector<f32> yref((size_t)T * oc);
        for (int t = 0; t < T; t++) rf.step(p.qkvg.data() + (size_t)t * qc, p.db.data() + (size_t)t * dc, yref.data() + (size_t)t * oc);
        const Run a = run(d, p.conv, p.negA, p.dtb, p.onorm, dq, dd, T, {{'p', T}}, 0, geo_t, geo_tpr);
        for (int t = 0; t < T; t++) e_ref = std::max(e_ref, err_scaled(a.y.data() + (size_t)t * oc, yref.data() + (size_t)t * oc, oc));
        const double eS = err_scaled(a.S.data(), rf.S.data(), a.S.size());
        EXPECT(e_ref <= TOL);
        EXPECT(eS <= TOL);
        EXPECT(a.H.empty() || max_abs_diff(a.H.data(), rf.hist.data(), a.H.size()) == 0.0);
        e_ref = std::max(e_ref, eS);
    }
    gpu::release(dq); gpu::release(dd);
    printf("PREFILL %-34s H=%d dk=%d dv=%d R=%d W=%d T=%d geo %dx%d : %s   %d schedules bit-identical to gdp_step%s",
           name, d.heads, d.dk, d.dv, d.r, d.conv, T, geo_t, geo_tpr, fails == f0 ? "PASS" : "FAIL", n, with_ref ? "" : "\n");
    if (with_ref) printf(" ; vs fp32 literal reference %.2e\n", e_ref);
}

// Long sequences at Nano size: one prefill call vs T gdp_step calls, bit for bit; the fp32 literal reference on a
// prefix (the CPU loop is slow) and the double-precision independent model on 3 heads for the whole length.
static void long_nano(int T, u64 seed) {
    const int f0 = fails;
    const gpu::GdpDims d{24, 128, 64, 3, 4, 1e-5f};
    Problem p = make_problem(d, T, seed);
    gpu::dptr dq = gpu::upload_new(p.qkvg), dd = gpu::upload_new(p.db);
    const Run ref = run(d, p.conv, p.negA, p.dtb, p.onorm, dq, dd, T, ones(T), 0);
    const Run a = run(d, p.conv, p.negA, p.dtb, p.onorm, dq, dd, T, {{'p', T}}, 0);
    same(strf("Nano T=%d one call", T).c_str(), a, ref);
    const Run b = run(d, p.conv, p.negA, p.dtb, p.onorm, dq, dd, T, {{'p', 1}, {'s', 3}, {'p', T / 2 - 4}, {'p', T - T / 2}}, 300);
    same(strf("Nano T=%d split, chunk 300", T).c_str(), b, ref);
    bool finite = true;
    for (f32 x : a.y) finite = finite && std::isfinite(x);
    for (f32 x : a.S) finite = finite && std::isfinite(x);
    EXPECT(finite);
    gpu::release(dq); gpu::release(dd);
    printf("PREFILL Nano long T=%d : %s   one call and a 4-piece split (chunk 300) bit-identical to %d gdp_step calls (y, S, hist)\n",
           T, fails == f0 ? "PASS" : "FAIL", T);
}

// Independent model (adv::Model, double) on a long sequence with long-memory heads: state drift of the prefill path.
static void long_memory_prefill(const gpu::GdpDims& d, int T, u64 seed) {
    const int f0 = fails;
    Rng r(seed);
    adv::Seq s = adv::base_seq(d, T, r);
    const int H = d.heads, R = d.r, DC = d.db_cols(), oc = d.out_cols();
    for (int h = 0; h < H; h++) { s.negA[h] = -r.uni(0.01f, 0.05f); s.dtb[h] = 0.0f; }
    for (int t = 0; t < T; t++)
        for (int h = 0; h < H; h++) {
            s.db[(size_t)t * DC + h] = (h % 2) ? -r.uni(2.5f, 8.0f) : r.uni(-3.0f, 1.0f);     // long and short memory heads
            for (int u = 0; u < R; u++) s.db[(size_t)t * DC + H + h * R + u] = (h % 2 ? -6.0f : 0.0f) + r.gauss();
        }
    std::vector<double> yd, Sd;
    adv::Model<double>(s).run(yd, Sd);
    std::vector<f32> yf, Sf;
    adv::Model<f32>(s).run(yf, Sf);
    gpu::dptr dq = gpu::upload_new(s.x), dd = gpu::upload_new(s.db);
    const Run a = run(d, s.conv, s.negA, s.dtb, s.onorm, dq, dd, T, {{'p', T}}, 0);
    const Run ref = run(d, s.conv, s.negA, s.dtb, s.onorm, dq, dd, T, ones(T), 0);
    same(strf("long memory T=%d", T).c_str(), a, ref);
    double e_eng = 0.0, e_lit = 0.0;
    const size_t hs = (size_t)d.dv * d.dk;
    for (int h = 0; h < H; h++) {
        double n2 = 0, de = 0, dl = 0;
        for (size_t x = 0; x < hs; x++) {
            const double v = Sd[h * hs + x];
            n2 += v * v; de += (a.S[h * hs + x] - v) * (a.S[h * hs + x] - v); dl += (Sf[h * hs + x] - v) * (Sf[h * hs + x] - v);
        }
        e_eng = std::max(e_eng, std::sqrt(de / n2)); e_lit = std::max(e_lit, std::sqrt(dl / n2));
    }
    const std::vector<f32> yref = adv::to_f32(yd);
    const int tail = T - T / 10;
    const std::vector<f32> yt(a.y.begin() + (size_t)tail * oc, a.y.end()), yrt(yref.begin() + (size_t)tail * oc, yref.end()),
        yft(yf.begin() + (size_t)tail * oc, yf.end());
    const double ey = adv::rows_err(yt, yrt, T - tail, oc), eyl = adv::rows_err(yft, yrt, T - tail, oc);
    EXPECT(e_eng <= 3.0 * e_lit + 5e-7);
    EXPECT(ey <= 3.0 * eyl + 2e-6);
    gpu::release(dq); gpu::release(dd);
    printf("PREFILL long memory H=%d dk=%d dv=%d T=%d : %s   final S worst-head rel. error vs double model: prefill %.2e (scalar fp32 literal %.2e) ; "
           "y last tenth %.2e (literal %.2e)\n", H, d.dk, d.dv, T, fails == f0 ? "PASS" : "FAIL", e_eng, e_lit, ey, eyl);
}

// Random shapes / thread geometries (the fuzz list of the review plus random ones): bit-identity with gdp_step.
static void fuzz(u64 seed, int n_random) {
    const int f0 = fails;
    struct Cfg { gpu::GdpDims d; int gt, gtpr; };
    std::vector<Cfg> cfgs = {
        {{1, 1, 1, 1, 1, 1e-5f}, 0, 0}, {{3, 1, 5, 2, 3, 1e-5f}, 0, 0}, {{2, 7, 1, 3, 2, 1e-3f}, 0, 0},
        {{2, 37, 11, 1, 6, 1e-5f}, 64, 16}, {{1, 130, 70, 5, 4, 1e-5f}, 96, 32}, {{4, 17, 33, 2, 5, 1e-2f}, 128, 1},
        {{2, 64, 9, 4, 8, 1e-5f}, 32, 2}, {{1, 256, 128, 4, 8, 1e-5f}, 0, 0}, {{1, 1100, 3, 2, 4, 1e-5f}, 0, 0},
        {{1, 64, 600, 2, 2, 1e-5f}, 0, 0}, {{2, 48, 24, 6, 4, 1e-5f}, 0, 0}, {{1, 128, 65, 3, 4, 1e-5f}, 0, 0},
        {{24, 128, 64, 3, 4, 1e-5f}, 256, 4}, {{24, 128, 64, 3, 4, 1e-5f}, 256, 32}, {{24, 128, 64, 3, 4, 1e-5f}, 32, 1},
        {{24, 128, 64, 3, 4, 1e-5f}, 64, 8},
        // W = 2 (the conv rounding sequence is pinned per W in the prefill kernel, see gdp.cpp) and W = 3, several geometries
        {{24, 128, 64, 3, 2, 1e-5f}, 0, 0}, {{24, 128, 64, 3, 2, 1e-5f}, 256, 4}, {{2, 33, 17, 1, 2, 1e-5f}, 32, 1},
        {{3, 90, 40, 2, 2, 1e-2f}, 128, 16}, {{24, 128, 64, 3, 3, 1e-5f}, 0, 0}, {{2, 1, 1, 1, 2, 1e-5f}, 0, 0},
    };
    Rng r(seed);
    const int tprs[6] = {1, 2, 4, 8, 16, 32}, thr[5] = {32, 64, 96, 128, 256};
    for (int i = 0; i < n_random; i++) {
        Cfg c;
        c.d = gpu::GdpDims{1 + (int)(r.next() % 4), 1 + (int)(r.next() % 150), 1 + (int)(r.next() % 90), 1 + (int)(r.next() % 5),
                           1 + (int)(r.next() % 6), r.uni() < 0.5f ? 1e-5f : 1e-2f};
        const bool def = r.uni() < 0.4f;
        c.gt = def ? 0 : thr[r.next() % 5];
        c.gtpr = def ? 0 : tprs[r.next() % 6];
        cfgs.push_back(c);
    }
    int n = 0;
    for (const Cfg& c : cfgs) {
        const int T = 41;
        adv::Seq s = adv::base_seq(c.d, T, r);
        for (int t = 0; t < T; t++) if (t % 11 == 6) for (int x = 0; x < c.d.channels(); x++) s.x[(size_t)t * c.d.qkvg_cols() + x] *= 1e-3f;
        gpu::dptr dq = gpu::upload_new(s.x), dd = gpu::upload_new(s.db);
        const Run ref = run(c.d, s.conv, s.negA, s.dtb, s.onorm, dq, dd, T, ones(T), 0, c.gt, c.gtpr);
        const std::string nm = strf("fuzz H=%d dk=%d dv=%d R=%d W=%d geo %dx%d", c.d.heads, c.d.dk, c.d.dv, c.d.r, c.d.conv, c.gt, c.gtpr);
        same(nm.c_str(), run(c.d, s.conv, s.negA, s.dtb, s.onorm, dq, dd, T, {{'p', T}}, 0, c.gt, c.gtpr), ref);
        same((nm + " split").c_str(), run(c.d, s.conv, s.negA, s.dtb, s.onorm, dq, dd, T, {{'p', 2}, {'s', 1}, {'p', 17}, {'p', T - 20}}, 6, c.gt, c.gtpr), ref);
        gpu::release(dq); gpu::release(dd);
        n++;
    }
    printf("PREFILL fuzz: %d shapes / thread geometries : %s   (one call and a split with chunk 6, bit-identical to gdp_step)\n", n, fails == f0 ? "PASS" : "FAIL");
}

static void zero_first_token() {
    const int f0 = fails;
    const gpu::GdpDims d{24, 128, 64, 3, 4, 1e-5f};
    std::vector<f32> conv((size_t)d.channels() * 4, 0.3f), negA(24, -1.0f), dtb(24, 0.0f), onorm(24 * 64, 1.0f);
    std::vector<f32> zq((size_t)3 * d.qkvg_cols(), 0.0f), zd((size_t)3 * d.db_cols(), 0.0f);
    gpu::dptr dq = gpu::upload_new(zq), dd = gpu::upload_new(zd);
    const Run a = run(d, conv, negA, dtb, onorm, dq, dd, 3, {{'p', 3}}, 0);
    bool z = true;
    for (f32 x : a.y) z = z && x == 0.0f;
    for (f32 x : a.S) z = z && x == 0.0f;
    EXPECT(z);
    gpu::release(dq); gpu::release(dd);
    printf("PREFILL all-zero tokens on an empty state: output and state exactly zero : %s\n", fails == f0 ? "PASS" : "FAIL");
}

static int child_die(const char* what) {
    gpu::init();
    gpu::GdpDims d{2, 32, 16, 3, 4, 1e-5f};
    Problem p = make_problem(d, 6, 31);
    gpu::GdpCore* g = gpu::gdp_create(d, p.conv, p.negA, p.dtb, p.onorm);
    gpu::dptr dq = gpu::upload_new(p.qkvg), dd = gpu::upload_new(p.db), y = gpu::alloc_n<f32>(6 * d.out_cols());
    const size_t per = gpu::gdp_prefill_bytes_per_token(g);
    gpu::dptr scr = gpu::alloc(per * 4);
    if (!strcmp(what, "pf0")) gpu::gdp_prefill(g, dq, dd, y, 0);
    else if (!strcmp(what, "pfneg")) gpu::gdp_prefill(g, dq, dd, y, -3, scr, per * 4);
    else if (!strcmp(what, "pfnull")) gpu::gdp_prefill(g, dq, 0, y, 2);
    else if (!strcmp(what, "pfscr")) gpu::gdp_prefill(g, dq, dd, y, 2, scr, per - 1);
    else if (!strcmp(what, "pfscr0")) gpu::gdp_prefill(g, dq, dd, y, 2, 0, per * 4);
    else if (!strcmp(what, "pfalign")) gpu::gdp_prefill(g, dq, dd, y, 2, scr + 4, per * 3);
    // review: scan settings that would break the row / warp layout must be refused, not accepted silently
    else if (!strcmp(what, "pftune100")) gpu::gdp_prefill_tune(2, 100, 0);
    else if (!strcmp(what, "pftune16")) gpu::gdp_prefill_tune(-1, 16, 0);
    else if (!strcmp(what, "pftune2048")) gpu::gdp_prefill_tune(-1, 2048, 0);
    else if (!strcmp(what, "pftunevar")) gpu::gdp_prefill_tune(3, 0, 0);
    else if (!strcmp(what, "pftunetb")) gpu::gdp_prefill_tune(-1, 0, -1);
    gpu::sync();
    printf("child '%s': NOT dead\n", what);
    return 0;
}

static void fatal_inputs(const char* exe) {
    const int f0 = fails;
    int n = 0;
    for (const char* what : {"pf0", "pfneg", "pfnull", "pfscr", "pfscr0", "pfalign", "pftune100", "pftune16", "pftune2048", "pftunevar", "pftunetb"}) {
        std::string cmd = strf("\"\"%s\" --child-die-pf %s >NUL 2>&1\"", exe, what);
        const int rc = system(cmd.c_str());
        if (rc != 1) { printf("FAIL prefill invalid input '%s' did not die (exit code %d)\n", what, rc); fails++; }
        n++;
    }
    printf("PREFILL invalid inputs die with exit code 1 (%d cases, child processes): %s\n", n, fails == f0 ? "PASS" : "FAIL");
}

// Time per token per layer, Nano shape, for each scan setting; `chunk` = scratch length in tokens. Then the phase
// breakdown and the longest single launch (timing events, one sync per chunk) at the largest chunk.
static void perf() {
    const gpu::GdpDims d{24, 128, 64, 3, 4, 1e-5f};
    const int MMAX = 8192;
    struct Set { int variant, threads, tb; const char* name; };
    const Set sets[] = {{1, 0, 0, "L2 scan, 64 thr"}, {2, 64, 4, "staged, 64 thr, batch 4"}, {2, 128, 0, "staged, 128 thr"}, {2, 512, 0, "staged, 512 thr"},
                        {2, 256, 0, "staged, 256 thr"}, {2, 256, 2, "staged, 256 thr, batch 2"}};
    Problem p = make_problem(d, 64, 777);
    size_t per_max = 0;
    for (const Set& s : sets) {
        gpu::gdp_prefill_tune(s.variant, s.threads, s.tb);
        gpu::GdpCore* g = gpu::gdp_create(d, p.conv, p.negA, p.dtb, p.onorm);
        per_max = std::max(per_max, gpu::gdp_prefill_bytes_per_token(g));
        gpu::gdp_destroy(g);
    }
    const size_t need = (size_t)MMAX * (d.qkvg_cols() + d.db_cols() + d.out_cols()) * 4 + (size_t)4096 * per_max;
    printf("PERF prefill: free VRAM %.0f MB, this benchmark needs ~%.0f MB\n", gpu::mem_free() / 1e6, need / 1e6);
    if (gpu::mem_free() < need + (1100u << 20)) { printf("PERF prefill: SKIPPED (not enough free VRAM: the run must leave 1 GB for the desktop)\n"); return; }
    std::vector<f32> q((size_t)MMAX * d.qkvg_cols()), b((size_t)MMAX * d.db_cols());
    for (int t = 0; t < MMAX; t++) {
        memcpy(q.data() + (size_t)t * d.qkvg_cols(), p.qkvg.data() + (size_t)(t % 64) * d.qkvg_cols(), (size_t)d.qkvg_cols() * 4);
        memcpy(b.data() + (size_t)t * d.db_cols(), p.db.data() + (size_t)(t % 64) * d.db_cols(), (size_t)d.db_cols() * 4);
    }
    gpu::dptr dq = gpu::upload_new(q), dd = gpu::upload_new(b), dy = gpu::alloc_n<f32>((size_t)MMAX * d.out_cols());
    q.clear(); q.shrink_to_fit(); b.clear(); b.shrink_to_fit();
    gpu::dptr scr = gpu::alloc(per_max * 4096);
    for (const Set& s : sets) {
        gpu::gdp_prefill_tune(s.variant, s.threads, s.tb);
        gpu::GdpCore* g = gpu::gdp_create(d, p.conv, p.negA, p.dtb, p.onorm);
        const size_t per = gpu::gdp_prefill_bytes_per_token(g);
        printf("PERF prefill [%s] variant %d, scratch %zu bytes per token\n", s.name, gpu::gdp_prefill_variant(g), per);
        for (int M : {512, 2048, 8192})
            for (int chunk : {512, 1024, 2048, 4096}) {
                if (chunk > M) continue;
                gpu::gdp_prefill(g, dq, dd, dy, M, scr, per * chunk);       // warm-up (compile + caches)
                gpu::sync();
                std::vector<double> v;
                for (int rep = 0; rep < 5; rep++) {
                    Timer t;
                    gpu::gdp_prefill(g, dq, dd, dy, M, scr, per * chunk);
                    gpu::sync();
                    v.push_back(t.us() / M);
                }
                std::sort(v.begin(), v.end());
                printf("PERF   M=%5d chunk %4d : %.3f us per token per layer (median of 5; min %.3f) -> 32 layers %.1f us/token\n",
                       M, chunk, v[2], v[0], 32 * v[2]);
            }
        gpu::gdp_prefill_profile(true);
        gpu::gdp_prefill(g, dq, dd, dy, MMAX, scr, per * 4096);
        gpu::sync();
        const gpu::GdpPrefillProfile pr = gpu::gdp_prefill_profile_read();
        gpu::gdp_prefill_profile(false);
        printf("PERF   phases, M=%d in %ld chunks: prep %.3f  scan %.3f  norm %.3f us per token ; longest launch %.2f ms\n", MMAX, pr.chunks,
               1e3 * pr.prep_ms / MMAX, 1e3 * pr.scan_ms / MMAX, 1e3 * pr.norm_ms / MMAX, pr.max_launch_ms);
        if (s.variant == 2 && s.threads == 256 && s.tb == 0) {   // reference point: the same tokens through gdp_step B = 4
            const int M = 2048;
            gpu::sync();
            Timer t;
            for (int i = 0; i < M; i += 4) gpu::gdp_step(g, dq + (size_t)i * d.qkvg_cols() * 4, dd + (size_t)i * d.db_cols() * 4, dy + (size_t)i * d.out_cols() * 4, 4);
            gpu::sync();
            printf("PERF gdp_step B=4 over the same %d tokens: %.3f us per token per layer\n", M, t.us() / M);
        }
        gpu::gdp_destroy(g);
    }
    gpu::gdp_prefill_tune(-1, 0, 0);
    gpu::release(dq); gpu::release(dd); gpu::release(dy); gpu::release(scr);
}

// REAL weights and activations (dumps of ref/ncref.py on a real prompt, format of adv::real_check): one gdp_prefill
// call and a split vs T gdp_step calls (bit for bit), and the drift of the final state vs the double-precision model.
static void real_prefill(const std::string& dir) {
    const gpu::GdpDims d{24, 128, 64, 3, 4, 1e-5f};
    int nb = 0;
    for (int b = 0; b < 72; b++) {
        const std::string p = dir + "/gdp" + std::to_string(b) + "_";
        adv::Seq s;
        s.d = d;
        s.x = adv::read_f32(p + "qkvg.bin", false);
        if (s.x.empty()) continue;
        const int f0 = fails;
        s.db = adv::read_f32(p + "db.bin"); s.conv = adv::read_f32(p + "conv.bin"); s.negA = adv::read_f32(p + "negA.bin");
        s.dtb = adv::read_f32(p + "dtb.bin"); s.onorm = adv::read_f32(p + "onorm.bin");
        const std::vector<f32> yref = adv::read_f32(p + "y.bin"), Sref = adv::read_f32(p + "S.bin");
        s.T = (int)(s.x.size() / d.qkvg_cols());
        const int T = s.T, oc = d.out_cols();
        gpu::dptr dq = gpu::upload_new(s.x), dd = gpu::upload_new(s.db);
        const Run ref = run(d, s.conv, s.negA, s.dtb, s.onorm, dq, dd, T, ones(T), 0);
        const Run a = run(d, s.conv, s.negA, s.dtb, s.onorm, dq, dd, T, {{'p', T}}, 0);
        const Run c = run(d, s.conv, s.negA, s.dtb, s.onorm, dq, dd, T, {{'p', 7}, {'s', 2}, {'p', T / 2}, {'p', T - T / 2 - 9}}, 333);
        same(strf("real block %d one call", b).c_str(), a, ref);
        same(strf("real block %d split", b).c_str(), c, ref);
        gpu::release(dq); gpu::release(dd);
        std::vector<double> yd, Sd;
        adv::Model<double>(s).run(yd, Sd);
        // per-head relative Frobenius error of the final state: engine (= prefill) and ncref (fp32 literal) vs double
        const size_t hs = (size_t)d.dv * d.dk;
        double we = 0, wn = 0, me = 0, mn = 0;
        for (int h = 0; h < d.heads; h++) {
            double n2 = 0, de = 0, dn = 0;
            for (size_t x = 0; x < hs; x++) {
                const double v = Sd[h * hs + x];
                n2 += v * v; de += (a.S[h * hs + x] - v) * (a.S[h * hs + x] - v); dn += (Sref[h * hs + x] - v) * (Sref[h * hs + x] - v);
            }
            const double e = std::sqrt(de / std::max(n2, 1e-300)), n = std::sqrt(dn / std::max(n2, 1e-300));
            we = std::max(we, e); wn = std::max(wn, n); me += e / d.heads; mn += n / d.heads;
        }
        const double ey = adv::rows_err(a.y, adv::to_f32(yd), T, oc), eyn = adv::rows_err(yref, adv::to_f32(yd), T, oc);
        EXPECT(we <= 3.0 * wn + 1e-6);
        printf("PREFILL REAL gdp block %d, T=%d : %s   prefill (one call, split) bit-identical to gdp_step ; final S rel. error vs double model, "
               "worst head / mean: engine %.2e / %.2e, ncref fp32 %.2e / %.2e ; y: engine %.2e, ncref %.2e\n",
               b, T, fails == f0 ? "PASS" : "FAIL", we, me, wn, mn, ey, eyn);
        nb++;
    }
    if (!nb) { printf("FAIL PREFILL REAL: no dump gdp<b>_qkvg.bin in %s\n", dir.c_str()); fails++; }
}

// The bit-identity suites under every scan setting (the L2 scan, the staged scan with other block sizes / batches).
static void scan_settings() {
    struct Set { int variant, threads, tb; };
    for (const Set s : {Set{1, 0, 0}, Set{2, 128, 0}, Set{2, 256, 3}, Set{2, 32, 1}}) {
        gpu::gdp_prefill_tune(s.variant, s.threads, s.tb);
        printf("PREFILL --- scan setting: variant %d, threads %d, batch %d\n", s.variant, s.threads, s.tb);
        schedules("tiny", {2, 32, 16, 3, 4, 1e-5f}, 64, 1);
        schedules("nano", {24, 128, 64, 3, 4, 1e-5f}, 72, 2);
        schedules("multi-pass (dv 600)", {1, 64, 600, 2, 2, 1e-5f}, 53, 5);
        schedules("nano M=300", {24, 128, 64, 3, 4, 1e-5f}, 300, 21, 0, 0, false);
        fuzz(777 + s.threads + s.tb, 15);
    }
    gpu::gdp_prefill_tune(-1, 0, 0);
}

static void run_all(const char* exe) {
    fatal_inputs(exe);
    zero_first_token();
    schedules("tiny", {2, 32, 16, 3, 4, 1e-5f}, 64, 1);
    schedules("nano", {24, 128, 64, 3, 4, 1e-5f}, 72, 2);
    schedules("odd (dk 40, R 2, W 3), eps .05", {3, 40, 20, 2, 3, 0.05f}, 61, 3);
    schedules("no history (W 1), R 1, dk 33", {2, 33, 7, 1, 1, 1e-6f}, 55, 4);
    schedules("multi-pass (dv 600)", {1, 64, 600, 2, 2, 1e-5f}, 53, 5);
    schedules("dk 100, R 4, W 5, eps .3", {2, 100, 50, 4, 5, 0.3f}, 57, 6);
    schedules("wide keys (dk 1100)", {1, 1100, 3, 2, 4, 1e-5f}, 51, 7);
    schedules("long history (W 9), 5 heads", {5, 16, 8, 3, 9, 1e-5f}, 60, 8);
    schedules("nano, geo 256x4", {24, 128, 64, 3, 4, 1e-5f}, 60, 10, 256, 4);
    schedules("nano, geo 32x1 (CPT 128)", {24, 128, 64, 3, 4, 1e-5f}, 40, 12, 32, 1);
    schedules("nano M=1000", {24, 128, 64, 3, 4, 1e-5f}, 1000, 21);
    long_nano(5000, 22);
    long_memory_prefill({4, 128, 64, 3, 4, 1e-5f}, 3000, 23);
    fuzz(501, 60);
    scan_settings();
}

} // namespace pf

// =====================================================================================================================
// PREFILL, ADVERSARIAL TESTS (independent of namespaces pf / adv and of RefGdp):
// own data generator (three flavours: plain; long memory + saturated gates + near-duplicate consecutive tokens; extreme
// magnitudes / zero tokens), own double-precision model written from docs/spec/03 §4.2-4.6, and a harness in which
//   * the scratch is filled with NaN bytes before EVERY gdp_prefill call (stale or unwritten scratch must never matter),
//   * y and the scratch sit between guard zones that must come back untouched (out-of-bounds writes at ragged sizes),
//   * every schedule is run twice (two runs of the same input must be identical to the bit: races),
//   * shapes go well past the fuzz of namespace pf (R up to 30, dk up to 1000, dv up to 1024, 40 heads), with random
//     gdp_step geometries, scan variants, scan block sizes and staged batch sizes, random step / prefill schedules.
// Criterion: bit-identity with token-by-token gdp_step (y, S, history) + guards; y and S against the double model
// (2e-4 scaled) for the plain flavour.
// =====================================================================================================================
#include <random>
namespace pfr {
using gpu::dptr;


struct Data {
    gpu::GdpDims d;
    int T = 0;
    std::vector<f32> conv, negA, dtb, onorm, x, db;
};

static Data gen(const gpu::GdpDims& d, int T, std::mt19937_64& g, int flavour) {
    Data s;
    s.d = d; s.T = T;
    std::normal_distribution<float> N(0.0f, 1.0f);
    std::uniform_real_distribution<float> U(0.0f, 1.0f);
    const int C = d.channels(), H = d.heads, QC = d.qkvg_cols(), DC = d.db_cols();
    s.conv.resize((size_t)C * d.conv); for (auto& v : s.conv) v = 0.5f * N(g);
    s.negA.resize(H); s.dtb.resize(H);
    for (int h = 0; h < H; h++) { s.negA[h] = -std::exp(-4.0f + 4.5f * U(g)); s.dtb[h] = -2.0f + 4.0f * U(g); }
    s.onorm.resize((size_t)H * d.dv); for (auto& v : s.onorm) v = (0.3f + 1.5f * U(g)) * (U(g) < 0.25f ? -1.0f : 1.0f);
    s.x.resize((size_t)T * QC); for (auto& v : s.x) v = N(g);
    s.db.resize((size_t)T * DC); for (auto& v : s.db) v = 1.5f * N(g);
    if (flavour == 1) {          // long memory, saturated gates, near-duplicate consecutive tokens
        for (int h = 0; h < H; h++) s.negA[h] = -(0.001f + 0.02f * U(g));
        for (int t = 0; t < T; t++) {
            for (int h = 0; h < H; h++) s.db[(size_t)t * DC + h] = (h & 1) ? -20.0f * U(g) - 3.0f : 30.0f * U(g);
            for (int i = H; i < DC; i++) s.db[(size_t)t * DC + i] = (U(g) < 0.3f ? 40.0f : -40.0f) * U(g);
            if (t > 0 && U(g) < 0.6f)
                for (int c = 0; c < C; c++) s.x[(size_t)t * QC + c] = s.x[(size_t)(t - 1) * QC + c] * (1.0f + 1e-3f * N(g));
        }
    } else if (flavour == 2) {   // extreme magnitudes, zero tokens, huge gate logits
        for (int t = 0; t < T; t++) {
            const float r = U(g);
            const float amp = r < 0.2f ? 1e-5f : r < 0.4f ? 60.0f : r < 0.5f ? 0.0f : 1.0f;
            for (int c = 0; c < C; c++) s.x[(size_t)t * QC + c] *= amp;
            for (int c = C; c < QC; c++) s.x[(size_t)t * QC + c] *= (U(g) < 0.1f ? 50.0f : 1.0f);
            if (U(g) < 0.2f) for (int i = 0; i < DC; i++) s.db[(size_t)t * DC + i] = (U(g) < 0.5f ? 60.0f : -60.0f);
        }
    }
    return s;
}

// docs/spec/03 §4.2-4.6, literal, double precision (activations double; inputs / weights are the fp32 values)
static void ref_double(const Data& s, std::vector<double>& y, std::vector<double>& S) {
    const int H = s.d.heads, dk = s.d.dk, dv = s.d.dv, R = s.d.r, W = s.d.conv;
    const int C = s.d.channels(), QC = s.d.qkvg_cols(), DC = s.d.db_cols();
    y.assign((size_t)s.T * H * dv, 0.0);
    S.assign((size_t)H * dv * dk, 0.0);
    std::vector<double> m(C), kn(dk), e(dv), z(dv);
    for (int t = 0; t < s.T; t++) {
        for (int c = 0; c < C; c++) {
            double a = 0.0;
            for (int w = 0; w < W; w++) {
                const int tt = t - (W - 1) + w;
                if (tt >= 0) a += (double)s.x[(size_t)tt * QC + c] * (double)s.conv[(size_t)c * W + w];
            }
            m[c] = a / (1.0 + std::exp(-a));
        }
        const double* q = m.data();
        const double* k = m.data() + (size_t)H * dk;
        const double* v = m.data() + (size_t)H * dk + (size_t)H * R * dk;
        const f32* gate = s.x.data() + (size_t)t * QC + C;
        const f32* db = s.db.data() + (size_t)t * DC;
        for (int h = 0; h < H; h++) {
            double* M = S.data() + (size_t)h * dv * dk;
            const double zz = (double)db[h] + (double)s.dtb[h];
            const double alpha = std::exp((double)s.negA[h] * (zz > 20.0 ? zz : std::log1p(std::exp(zz))));
            for (int i = 0; i < dv * dk; i++) M[i] *= alpha;
            for (int u = 0; u < R; u++) {
                const double* ku = k + (size_t)(h * R + u) * dk;
                const double* vu = v + (size_t)(h * R + u) * dv;
                double ss = 0.0;
                for (int j = 0; j < dk; j++) ss += ku[j] * ku[j];
                const double inv = 1.0 / std::sqrt(ss + 1e-6);
                for (int j = 0; j < dk; j++) kn[j] = ku[j] * inv;
                const double beta = 1.0 / (1.0 + std::exp(-(double)db[H + h * R + u]));
                for (int i = 0; i < dv; i++) {
                    double sk = 0.0;
                    for (int j = 0; j < dk; j++) sk += M[(size_t)i * dk + j] * kn[j];
                    e[i] = beta * (vu[i] - sk);
                }
                for (int i = 0; i < dv; i++) for (int j = 0; j < dk; j++) M[(size_t)i * dk + j] += e[i] * kn[j];
            }
            double ss = 0.0;
            for (int j = 0; j < dk; j++) ss += q[h * dk + j] * q[h * dk + j];
            const double inv = 1.0 / std::sqrt(ss + 1e-6);
            double ms = 0.0;
            for (int i = 0; i < dv; i++) {
                double o = 0.0;
                for (int j = 0; j < dk; j++) o += M[(size_t)i * dk + j] * (q[h * dk + j] * inv);
                o *= 1.0 / std::sqrt((double)dk);
                const double gt = gate[h * dv + i];
                z[i] = o * (gt / (1.0 + std::exp(-gt)));
                ms += z[i] * z[i];
            }
            const double r = 1.0 / std::sqrt(ms / dv + (double)s.d.norm_eps);
            for (int i = 0; i < dv; i++) y[((size_t)t * H + h) * dv + i] = z[i] * r * (double)s.onorm[h * dv + i];
        }
    }
}

struct Piece { char k; int n; };
struct Out { std::vector<f32> y, S, Hs; bool guards = true; };

static const size_t GUARD = 1024;   // floats on each side

static bool all_ff(const std::vector<u32>& v) { for (u32 x : v) if (x != 0xFFFFFFFFu) return false; return true; }

static Out run_gpu(const Data& s, dptr dx, dptr dd, int gt, int gtpr, const std::vector<Piece>& sched, int chunk) {
    const gpu::GdpDims& d = s.d;
    const int qc = d.qkvg_cols(), dc = d.db_cols(), oc = d.out_cols(), T = s.T;
    gpu::GdpCore* g = gt ? gpu::gdp_create_geo(d, s.conv, s.negA, s.dtb, s.onorm, gt, gtpr) : gpu::gdp_create(d, s.conv, s.negA, s.dtb, s.onorm);
    const size_t ny = (size_t)T * oc;
    dptr ybuf = gpu::alloc_n<f32>(ny + 2 * GUARD);
    gpu::fill8(ybuf, 0xFF, (ny + 2 * GUARD) * 4);
    dptr dy = ybuf + GUARD * 4;
    const size_t per = gpu::gdp_prefill_bytes_per_token(g);
    const size_t sb = chunk > 0 ? per * (size_t)chunk : 0;
    dptr sbuf = chunk > 0 ? gpu::alloc(sb + 2 * GUARD * 4) : 0;
    dptr scr = sbuf ? sbuf + GUARD * 4 : 0;
    if (sbuf) gpu::fill8(sbuf, 0xFF, sb + 2 * GUARD * 4);     // guards defined even if the schedule has no prefill
    int t = 0;
    for (const Piece& p : sched) {
        NC_ASSERT(t + p.n <= T);
        dptr q = dx + (size_t)t * qc * 4, b = dd + (size_t)t * dc * 4, y = dy + (size_t)t * oc * 4;
        if (p.k == 's') gpu::gdp_step(g, q, b, y, p.n);
        else if (chunk > 0) {
            gpu::fill8(sbuf, 0xFF, sb + 2 * GUARD * 4);      // poison: stale / unwritten scratch must never matter
            gpu::gdp_prefill(g, q, b, y, p.n, scr, sb);
        } else gpu::gdp_prefill(g, q, b, y, p.n);
        t += p.n;
    }
    NC_ASSERT(t == T);
    Out o;
    o.y = gpu::download_vec<f32>(dy, ny);
    o.S = gpu::download_vec<f32>(gpu::gdp_S(g), (size_t)d.heads * d.dv * d.dk);
    o.Hs = gpu::download_vec<f32>(gpu::gdp_hist(g), (size_t)d.channels() * (d.conv - 1));
    o.guards = all_ff(gpu::download_vec<u32>(ybuf, GUARD)) && all_ff(gpu::download_vec<u32>(dy + ny * 4, GUARD));
    if (sbuf) o.guards = o.guards && all_ff(gpu::download_vec<u32>(sbuf, GUARD)) && all_ff(gpu::download_vec<u32>(scr + sb, GUARD));
    gpu::release(ybuf);
    if (sbuf) gpu::release(sbuf);
    gpu::gdp_destroy(g);
    return o;
}

static bool beq(const std::vector<f32>& a, const std::vector<f32>& b) {
    return a.size() == b.size() && (a.empty() || !memcmp(a.data(), b.data(), a.size() * 4));
}
static double maxdiff(const std::vector<f32>& a, const std::vector<f32>& b) {
    double w = 0;
    for (size_t i = 0; i < a.size() && i < b.size(); i++) {
        if (!memcmp(&a[i], &b[i], 4)) continue;
        const double dlt = std::fabs((double)a[i] - (double)b[i]);
        w = std::max(w, dlt == dlt ? dlt : 1e30);
    }
    return w;
}
static long long firstdiff(const std::vector<f32>& a, const std::vector<f32>& b) {
    for (size_t i = 0; i < a.size() && i < b.size(); i++) if (memcmp(&a[i], &b[i], 4)) return (long long)i;
    return -1;
}

static bool check(const std::string& what, const Out& a, const Out& ref) {
    const bool ok = beq(a.y, ref.y) && beq(a.S, ref.S) && beq(a.Hs, ref.Hs) && a.guards;
    if (!ok) {
        printf("FAIL %s: y %s (first %lld, max %.2e) S %s (first %lld, max %.2e) hist %s guards %s\n", what.c_str(),
               beq(a.y, ref.y) ? "ok" : "DIFF", firstdiff(a.y, ref.y), maxdiff(a.y, ref.y), beq(a.S, ref.S) ? "ok" : "DIFF",
               firstdiff(a.S, ref.S), maxdiff(a.S, ref.S), beq(a.Hs, ref.Hs) ? "ok" : "DIFF", a.guards ? "ok" : "OVERWRITTEN");
        fails++;
    }
    return ok;
}

static std::vector<Piece> rand_sched(int T, std::mt19937_64& g, bool with_steps) {
    std::vector<Piece> s;
    for (int t = 0; t < T;) {
        const u64 r = g();
        Piece p;
        if (with_steps && (r & 3) == 0) p = {'s', 1 + (int)((r >> 8) % 4)};
        else {
            const int mode = (int)((r >> 4) % 4);
            p = {'p', mode == 0 ? 1 : mode == 1 ? 1 + (int)((r >> 8) % 4) : mode == 2 ? 1 + (int)((r >> 8) % 40) : T};
        }
        p.n = std::min(p.n, T - t);
        s.push_back(p);
        t += p.n;
    }
    bool any = false;
    for (const Piece& p : s) any = any || p.k == 'p';
    if (!any) s[0].k = 'p';                              // never a schedule without a prefill call
    return s;
}

struct Case { gpu::GdpDims d; int gt, gtpr, variant, threads, tb, T, flavour; };

static void run_case(const Case& c, std::mt19937_64& g, bool math, const char* tag) {
    const int f0 = fails;
    Data s = gen(c.d, c.T, g, c.flavour);
    dptr dx = gpu::upload_new(s.x), dd = gpu::upload_new(s.db);
    const std::string nm = strf("%s H=%d dk=%d dv=%d R=%d W=%d eps=%g geo %dx%d tune(%d,%d,%d) T=%d fl=%d", tag, c.d.heads, c.d.dk, c.d.dv,
                                c.d.r, c.d.conv, (double)c.d.norm_eps, c.gt, c.gtpr, c.variant, c.threads, c.tb, c.T, c.flavour);
    gpu::gdp_prefill_tune(c.variant, c.threads, c.tb);
    const Out ref = run_gpu(s, dx, dd, c.gt, c.gtpr, std::vector<Piece>(c.T, Piece{'s', 1}), 0);
    check(nm + " [one call, module scratch]", run_gpu(s, dx, dd, c.gt, c.gtpr, {{'p', c.T}}, 0), ref);
    const int chunks[] = {1, 2, 3, 5, 8, 13, 16, 17, 33, c.T, c.T + 3};
    const int chunk = chunks[g() % 11];
    const std::vector<Piece> sch = rand_sched(c.T, g, true);
    const Out a = run_gpu(s, dx, dd, c.gt, c.gtpr, sch, chunk);
    check(nm + strf(" [random schedule, chunk %d, poisoned scratch]", chunk), a, ref);
    const Out b = run_gpu(s, dx, dd, c.gt, c.gtpr, sch, chunk);
    if (!(beq(a.y, b.y) && beq(a.S, b.S))) { printf("FAIL %s: two identical runs differ (race)\n", nm.c_str()); fails++; }
    check(nm + " [one call, chunk = 1]", run_gpu(s, dx, dd, c.gt, c.gtpr, {{'p', c.T}}, 1), ref);
    if (math) {
        std::vector<double> yd, Sd;
        ref_double(s, yd, Sd);
        const int oc = c.d.out_cols();
        double worst = 0.0;
        for (int t = 0; t < c.T; t++) {
            double ss = 0.0;
            for (int i = 0; i < oc; i++) ss += yd[(size_t)t * oc + i] * yd[(size_t)t * oc + i];
            const double rms = std::sqrt(ss / oc);
            for (int i = 0; i < oc; i++) {
                const double r = yd[(size_t)t * oc + i], gq = ref.y[(size_t)t * oc + i];
                const double e = gq == gq ? std::fabs(gq - r) / (std::fabs(r) + rms + 1e-30) : 1e30;
                worst = std::max(worst, e);
            }
        }
        double n2 = 0, d2 = 0;
        for (size_t i = 0; i < Sd.size(); i++) { n2 += Sd[i] * Sd[i]; d2 += (ref.S[i] - Sd[i]) * (ref.S[i] - Sd[i]); }
        const double eS = std::sqrt(d2 / std::max(n2, 1e-300));
        if (!(worst <= 2e-4) || !(eS <= 2e-4)) { printf("FAIL %s: vs double model: y %.2e S %.2e\n", nm.c_str(), worst, eS); fails++; }
    }
    gpu::release(dx); gpu::release(dd);
    if (fails != f0) fflush(stdout);
}

static int pick(std::mt19937_64& g, std::initializer_list<int> l) { return *(l.begin() + g() % l.size()); }

static void fuzz(u64 seed, int n) {
    const int f0 = fails;
    std::mt19937_64 g(seed);
    Timer tm;
    for (int i = 0; i < n; i++) {
        Case c;
        const int dkm = (int)(g() % 4), dvm = (int)(g() % 4), rm = (int)(g() % 8);
        c.d.heads = 1 + (int)(g() % 4);
        c.d.dk = dkm == 0 ? 1 + (int)(g() % 40) : dkm == 1 ? 60 + (int)(g() % 81) : dkm == 2 ? 200 + (int)(g() % 101) : pick(g, {16, 32, 64, 128, 256});
        c.d.dv = dvm == 0 ? 1 + (int)(g() % 12) : dvm == 1 ? 13 + (int)(g() % 88) : dvm == 2 ? 150 + (int)(g() % 151) : pick(g, {8, 16, 32, 64, 128});
        c.d.r = rm < 5 ? 1 + (int)(g() % 3) : rm < 7 ? 4 + (int)(g() % 3) : 7 + (int)(g() % 6);
        c.d.conv = 1 + (int)(g() % 7);
        c.d.norm_eps = pick(g, {0, 1, 2}) == 0 ? 1e-2f : 1e-5f;
        const bool def = g() % 5 < 2;
        c.gt = def ? 0 : pick(g, {32, 64, 96, 128, 160, 192, 224, 256});
        c.gtpr = def ? 0 : pick(g, {1, 2, 4, 8, 16, 32});
        c.variant = pick(g, {-1, -1, 1, 2, 2});
        c.threads = pick(g, {0, 0, 32, 64, 96, 128, 160, 192, 224, 256});
        c.tb = pick(g, {0, 0, 1, 2, 3, 5, 16});
        c.T = 1 + (int)(g() % 70);
        c.flavour = (int)(g() % 3);
        run_case(c, g, c.flavour == 0, strf("fuzz#%d", i).c_str());
    }
    gpu::gdp_prefill_tune(-1, 0, 0);
    printf("PREFILL REVIEW fuzz seed %llu: %d cases, %s (%.0f s)\n", (unsigned long long)seed, n, fails != f0 ? "FAIL" : "PASS", tm.us() / 1e6);
}

static void special() {
    const int f0 = fails;
    std::mt19937_64 g(4242);
    Timer tm;
    const Case cs[] = {
        {{1, 8, 4, 30, 2, 1e-5f}, 0, 0, -1, 0, 0, 9, 0},            // R at its maximum
        {{2, 5, 3, 17, 1, 1e-5f}, 64, 4, 2, 64, 0, 11, 0},
        {{1, 1000, 10, 8, 2, 1e-5f}, 0, 0, -1, 0, 0, 7, 0},         // 9080 conv channels per head; records too big to stage
        {{1, 300, 20, 8, 3, 1e-5f}, 0, 0, 2, 0, 0, 12, 0},
        {{1, 64, 1024, 1, 1, 1e-5f}, 0, 0, -1, 0, 0, 9, 0},         // dv at its maximum
        {{1, 4, 1024, 2, 3, 1e-5f}, 256, 1, 2, 256, 0, 6, 0},
        {{40, 24, 12, 2, 4, 1e-5f}, 0, 0, -1, 0, 0, 30, 0},         // many heads
        {{24, 128, 64, 3, 4, 1e-5f}, 0, 0, 2, 512, 0, 37, 1},       // Nano, 512 / 1024-thread staged scan
        {{24, 128, 64, 3, 4, 1e-5f}, 0, 0, 2, 1024, 0, 37, 1},
        {{2, 128, 300, 3, 4, 1e-5f}, 0, 0, 2, 1024, 0, 9, 0},
        {{24, 128, 64, 3, 4, 1e-5f}, 0, 0, 2, 256, 16, 100, 2},     // batch larger than fits: clamped
        {{24, 128, 64, 3, 4, 1e-5f}, 0, 0, -1, 0, 0, 100, 1},
        {{1, 1, 1, 1, 1, 1e-5f}, 0, 0, -1, 0, 0, 1, 2},
        {{3, 2, 2, 1, 2, 1e-5f}, 32, 32, 1, 0, 0, 3, 2},
        {{2, 129, 65, 3, 4, 1e-5f}, 0, 0, -1, 0, 0, 20, 0},         // one past Nano on both axes
        {{2, 127, 63, 3, 4, 1e-5f}, 0, 0, -1, 0, 0, 20, 0},
        {{2, 128, 64, 1, 2, 1e-5f}, 0, 0, -1, 0, 0, 20, 0},         // two-product sums everywhere (R 1, W 2)
        {{2, 128, 64, 2, 2, 1e-5f}, 512, 8, -1, 0, 0, 20, 0},
    };
    int i = 0;
    for (const Case& c : cs) { run_case(c, g, c.flavour == 0, strf("special#%d", i).c_str()); i++; }
    gpu::gdp_prefill_tune(-1, 0, 0);
    printf("PREFILL REVIEW special: %d cases, %s\n", i, fails != f0 ? "FAIL" : "PASS");
}

static void longrun(int T) {
    const int f0 = fails;
    std::mt19937_64 g(99);
    const gpu::GdpDims d{2, 16, 8, 2, 3, 1e-5f};
    Data s = gen(d, T, g, 1);
    dptr dx = gpu::upload_new(s.x), dd = gpu::upload_new(s.db);
    const Out ref = run_gpu(s, dx, dd, 0, 0, std::vector<Piece>(T, Piece{'s', 1}), 0);
    check(strf("long T=%d one call, scratch of T+5 tokens (launch cap)", T), run_gpu(s, dx, dd, 0, 0, {{'p', T}}, T + 5), ref);
    check(strf("long T=%d one call, module scratch", T), run_gpu(s, dx, dd, 0, 0, {{'p', T}}, 0), ref);
    check(strf("long T=%d split 4097 | rest, chunk 4096", T), run_gpu(s, dx, dd, 0, 0, {{'p', std::min(T - 1, 4097)}, {'p', T - std::min(T - 1, 4097)}}, 4096), ref);
    bool fin = true;
    for (f32 v : ref.y) fin = fin && std::isfinite(v);
    if (!fin) { printf("FAIL long: non-finite output\n"); fails++; }
    gpu::release(dx); gpu::release(dd);
    printf("PREFILL REVIEW long T=%d: %s\n", T, fails != f0 ? "FAIL" : "PASS");
}


static void run_all() {
    special();
    fuzz(20261218, 24);
    longrun(9000);
}

} // namespace pfr

int main(int argc, char** argv) {
    for (int i = 1; i + 1 < argc; i++)
        if (!strcmp(argv[i], "--child-die-pf")) return pf::child_die(argv[i + 1]);
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--prefill") || !strcmp(argv[i], "--pfperf")) {
            gpu::init();
            printf("gpu: %s\n", gpu::device_name());
            if (!strcmp(argv[i], "--prefill")) { pf::run_all(argv[0]); pfr::run_all(); }
            else pf::perf();
            printf("ALL: %s (%s only, the rest NOT run)\n", fails ? "FAIL" : "PASS", argv[i] + 2);
            return fails ? 1 : 0;
        }
        if (!strcmp(argv[i], "--pfreal") && i + 1 < argc) {
            gpu::init();
            pf::real_prefill(argv[i + 1]);
            printf("ALL: %s (pfreal only)\n", fails ? "FAIL" : "PASS");
            return fails ? 1 : 0;
        }
        if (!strcmp(argv[i], "--pfreview")) {      // adversarial tests only; optional: <seed> <cases> for another fuzz slice
            gpu::init();
            if (i + 2 < argc) pfr::fuzz(strtoull(argv[i + 1], 0, 10), atoi(argv[i + 2]));
            else pfr::run_all();
            printf("ALL: %s (pfreview only)\n", fails ? "FAIL" : "PASS");
            return fails ? 1 : 0;
        }
        if (!strcmp(argv[i], "--pffuzz")) {
            gpu::init();
            pf::fuzz(501, 60);
            printf("ALL: %s (pffuzz only)\n", fails ? "FAIL" : "PASS");
            return fails ? 1 : 0;
        }
        if (!strcmp(argv[i], "--pflong") && i + 1 < argc) {
            gpu::init();
            pf::long_nano(atoi(argv[i + 1]), 31);
            printf("ALL: %s (pflong only)\n", fails ? "FAIL" : "PASS");
            return fails ? 1 : 0;
        }
    }
    return main_existing(argc, argv);
}

static int main_existing(int argc, char** argv) {
    bool do_perf = true, perf_only = false, adv_only = false;
    int gt = 0, gtpr = 0;
    const char* real_dir = nullptr;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--noperf")) do_perf = false;
        else if (!strcmp(argv[i], "--perfonly")) perf_only = true;
        else if (!strcmp(argv[i], "--adv")) adv_only = true;
        else if (!strcmp(argv[i], "--real") && i + 1 < argc) real_dir = argv[++i];
        else if (!strcmp(argv[i], "--geo") && i + 2 < argc) { gt = atoi(argv[i + 1]); gtpr = atoi(argv[i + 2]); i += 2; }
        else if (!strcmp(argv[i], "--child-die") && i + 1 < argc) return child_die(argv[i + 1]);
        else die("usage: t_gdp [--noperf | --perfonly | --adv | --real <dump dir>] [--geo <threads> <threads per row>]   (--geo: performance run only)");
    }
    gpu::init();
    printf("gpu: %s\n", gpu::device_name());
    if (real_dir) { adv::real_check(real_dir, gt, gtpr); printf("ALL: %s (real-weight dumps only, the rest NOT run)\n", fails ? "FAIL" : "PASS"); return fails ? 1 : 0; }
    if (perf_only) { perf(gt, gtpr); printf("ALL: %s (performance only, correctness NOT run)\n", fails ? "FAIL" : "PASS"); return fails ? 1 : 0; }
    if (adv_only) { adv::run_all(); printf("ALL: %s (adversarial tests only, the rest NOT run)\n", fails ? "FAIL" : "PASS"); return fails ? 1 : 0; }
    test_design_signature();
    test_strided();
    test_rollback();
    test_fatal_inputs(argv[0]);
    check_algebra();
    run_config("tiny", {2, 32, 16, 3, 4, 1e-5f}, 64, 1);
    run_config("nano", {24, 128, 64, 3, 4, 1e-5f}, 72, 2);
    run_config("odd (dk 40, R 2, W 3), eps .05", {3, 40, 20, 2, 3, 0.05f}, 61, 3);   // large norm_eps: the read scale dk^-0.5 is observable
    run_config("no history (W 1), R 1, dk 33", {2, 33, 7, 1, 1, 1e-6f}, 55, 4);
    run_config("multi-pass (dv 600)", {1, 64, 600, 2, 2, 1e-5f}, 53, 5);
    run_config("dv 100, 512 threads, 2 passes", {2, 128, 100, 3, 4, 1e-5f}, 53, 16);
    run_config("dk 100, R 4, W 5, eps .3", {2, 100, 50, 4, 5, 0.3f}, 57, 6);
    run_config("wide keys (dk 1100)", {1, 1100, 3, 2, 4, 1e-5f}, 51, 7);
    run_config("long history (W 9), 5 heads", {5, 16, 8, 3, 9, 1e-5f}, 60, 8);
    run_config("R 6 (256-thread geometry)", {2, 48, 24, 6, 4, 1e-5f}, 56, 9);
    // the same kernel source under other thread geometries (state not held in registers, many passes, 1 thread/row)
    run_config("nano, geo 256x4 (SREG, 1 pass)", {24, 128, 64, 3, 4, 1e-5f}, 60, 10, 256, 4);
    run_config("nano, geo 256x32 (8 passes)", {24, 128, 64, 3, 4, 1e-5f}, 60, 11, 256, 32);
    run_config("nano, geo 32x1 (CPT 128)", {24, 128, 64, 3, 4, 1e-5f}, 60, 12, 32, 1);
    run_config("nano, geo 64x8 (no SREG)", {24, 128, 64, 3, 4, 1e-5f}, 60, 13, 64, 8);
    run_config("nano, geo 32x8 (16 passes)", {24, 128, 64, 3, 4, 1e-5f}, 60, 15, 32, 8);
    run_config("tiny, geo 32x32", {2, 32, 16, 3, 4, 1e-5f}, 64, 14, 32, 32);
    adv::run_all();
    pf::run_all(argv[0]);
    pfr::run_all();
    if (do_perf) { perf(0, 0); pf::perf(); }
    printf("ALL: %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
