// t_attnb — self-checking test + benchmark of src/gpu/attnb (batched attention for the layer-major ingestion engine).
//
// Reference: attn_step (src/gpu/attn, itself validated against a scalar CPU implementation of spec 04 by t_attn) on an
// identical core, token by token (B = 1, the engine's decode path). For every case, core A steps every token while
// core B runs a plan of segments ("prefill n" = one attn_prefill of n rows, "step n" = n attn_step calls of B = 1);
// after every segment the test requires
//   * outputs BIT-IDENTICAL to A's (and reports the difference to attn_step with B = 4, which differs in summation
//     order only: J of attn_step comes from the last row of its batch),
//   * index lists of every sparse row IDENTICAL (attnb_dbg_capture_sel against attn_dbg_sel after each A step),
//   * cache bytes IDENTICAL (attn_export of every row of every array).
// Prints "ALL: PASS" and returns 0 on success.
//
// Build:  . .\env.ps1; Invoke-NcBuild ab_t_attnb.exe tests\t_attnb.cpp src\gpu\attnb.cpp src\gpu\attn.cpp src\gpu\cuda.cpp src\gpu\gemm.cpp src\gpu\linear.cpp
// Usage:  ab_t_attnb.exe [--tiny | --nano | --ref | --reftiny | --refnano | --refbig | --refhuge | --bench [fp8|fp32|both] | --all]
//   default --all = tiny + nano + ref (independent CPU reference, tiny and Nano shapes) + refbig (contexts 262,144 and
//   65,536 against attn_step and the CPU reference), no bench. --refhuge (not in --all): windows of 1,048,576 and
//   524,288 tokens, against attn_step and the CPU reference (~3 GB of VRAM, ~5 GB of host memory).
//   --bench: env AB_LMAX (multiple of 16384, default 262144) extends the table to 524,288 / 1,048,576.
//   Nano cases and the benchmark use up to ~1.5 GB of VRAM: run them inside the GPU lock (tools/gpu_lock.ps1).
#include "../src/gpu/attnb.h"
#include "../src/gpu/gemm.h"
#include <algorithm>
#include <numeric>
#include <string>
using namespace nc;

static int fails = 0;
#define EXPECT(c) do { if (!(c)) { printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); fails++; } } while (0)

struct Rng {
    u64 s;
    explicit Rng(u64 seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
    u64 next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    f32 uni() { return (f32)((next() >> 40) + 0.5) / 16777216.0f; }
    f32 uni(f32 a, f32 b) { return a + (b - a) * uni(); }
    f32 gauss() { f32 u1 = uni(), u2 = uni(); return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853f * u2); }
    int below(int n) { return (int)(next() % (u64)n); }
};

// ------------------------------------------------------------------ token data (as t_attn's make_stream)
struct Stream {
    gpu::AttDims d;
    int T = 0;
    std::vector<f32> qnw, qnb, knw, knb, qkv, ikw, iq;
};
// ties > 0: every `ties`-th token reuses the indexer-key projection of an earlier token (identical IK rows -> exactly
// equal scores for every query), some queries are all zero (every score 0: the selection is the first idx_topk
// positions), some tokens have all head weights zero or negative (relu zeros), some attention queries are zero.
static Stream make_stream(const gpu::AttDims& d, int T, u64 seed, int ties) {
    Stream s;
    s.d = d; s.T = T;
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
        const f32 qamp = (t % 11 == 7) ? 10.0f : 2.0f;
        for (int x = 0; x < nq; x++) q[x] = qamp * r.gauss();
        for (int x = nq; x < qc; x++) q[x] = r.gauss();
        if (t % 13 == 9) for (int x = 0; x < nq; x++) q[x] = 0.0f;
        for (int x = 0; x < ic; x++) k[x] = r.gauss();
        for (int x = 0; x < iqc; x++) i[x] = r.gauss();
        if (ties > 0 && t > 0) {
            if (t % ties == 1) { const int src = r.below(t); memcpy(k, s.ikw.data() + (size_t)src * ic, sizeof(f32) * d.idx_dim); }
            if (t % 7 == 3) for (int x = 0; x < iqc; x++) i[x] = 0.0f;
            if (t % 7 == 5) for (int g = 0; g < d.idx_heads; g++) k[d.idx_dim + g] = 0.0f;
            if (t % 7 == 6) for (int g = 0; g < d.idx_heads; g++) k[d.idx_dim + g] = -std::fabs(k[d.idx_dim + g]);
        }
    }
    return s;
}

struct Dev {
    gpu::dptr qkv = 0, ikw = 0, iq = 0;
    explicit Dev(const Stream& s) { qkv = gpu::upload_new(s.qkv); ikw = gpu::upload_new(s.ikw); iq = gpu::upload_new(s.iq); }
    ~Dev() { gpu::release(qkv); gpu::release(ikw); gpu::release(iq); }
};

static gpu::AttOpts mkopt(bool fp8, bool q8, bool grow) {
    gpu::AttOpts o;
    o.fp8 = fp8; o.fp8_query = q8; o.grow = grow;
    return o;
}

static std::vector<std::vector<u8>> cache_bytes(gpu::AttCore* a) {
    const gpu::AttCacheLayout l = gpu::attn_cache_layout(a);
    const int n = gpu::attn_len(a);
    std::vector<std::vector<u8>> out(l.n_arrays);
    std::vector<void*> dst(l.n_arrays);
    for (int x = 0; x < l.n_arrays; x++) { out[x].resize((size_t)n * l.stride[x]); dst[x] = out[x].data(); }
    gpu::sync();
    if (n) gpu::attn_export(a, 0, n, dst.data());
    return out;
}

// ------------------------------------------------------------------ one case
struct Seg { bool prefill; int n; };
struct CaseResult { long long rows = 0, out_diff_rows = 0, sel_rows = 0, sel_bad = 0; bool cache_ok = true; double b4_err = 0.0; };

static const char* plan_str(const std::vector<Seg>& plan) {
    static std::string s;
    s.clear();
    for (auto& g : plan) s += strf("%s%d ", g.prefill ? "P" : "s", g.n);
    return s.c_str();
}

// T0 tokens stepped (B = 4) on core A, copied to core B by export / import; then the plan on B, B = 1 steps on A.
static void run_case(const char* name, const gpu::AttDims& d, const gpu::AttOpts& o, int T0, std::vector<Seg> plan, int ties, u64 seed,
                     const gpu::AttbOpts& bo = {}, bool b4_check = true) {
    const int f0 = fails;
    int T = T0;
    for (auto& g : plan) T += g.n;
    Stream s = make_stream(d, T, seed, ties);
    Dev g(s);
    const int qc = d.qkv_cols(), ic = d.ikw_cols(), iqc = d.iq_cols(), oc = d.out_cols(), K = d.idx_topk;
    const int maxctx = T + 3;
    gpu::AttCore* A = gpu::attn_create(d, s.qnw, s.qnb, s.knw, s.knb, maxctx, o);
    gpu::AttCore* B = gpu::attn_create(d, s.qnw, s.qnb, s.knw, s.knb, maxctx, o);
    gpu::AttCore* C = b4_check ? gpu::attn_create(d, s.qnw, s.qnb, s.knw, s.knb, maxctx, o) : nullptr;   // attn_step B = 4
    gpu::dptr oA = gpu::alloc_n<f32>((size_t)T * oc), oB = gpu::alloc_n<f32>((size_t)T * oc), oC = gpu::alloc_n<f32>((size_t)T * oc);
    auto step = [&](gpu::AttCore* a, gpu::dptr out, int t, int n) {
        gpu::attn_step(a, g.qkv + (size_t)t * qc * 4, g.ikw + (size_t)t * ic * 4, g.iq + (size_t)t * iqc * 4, out + (size_t)t * oc * 4, n, t);
    };
    for (int t = 0; t < T0; t += NC_MAX_B) step(A, oA, t, std::min(NC_MAX_B, T0 - t));
    if (T0 > 0) {   // B (and C) get exactly A's prefix rows
        const gpu::AttCacheLayout l = gpu::attn_cache_layout(A);
        std::vector<std::vector<u8>> buf(l.n_arrays);
        std::vector<void*> dst(l.n_arrays);
        for (int x = 0; x < l.n_arrays; x++) { buf[x].resize((size_t)T0 * l.stride[x]); dst[x] = buf[x].data(); }
        gpu::sync();
        gpu::attn_export(A, 0, T0, dst.data());
        gpu::attn_import(B, 0, T0, (const void* const*)dst.data());
        if (C) gpu::attn_import(C, 0, T0, (const void* const*)dst.data());
    }
    std::vector<i32> selA((size_t)T * K, -1), selB((size_t)T * K, -1);
    gpu::dptr dcap = gpu::alloc_n<i32>((size_t)T * K);
    CaseResult R;
    int t = T0;
    for (auto& seg : plan) {
        // A: B = 1 steps, capturing the index list of every sparse row
        for (int u = t; u < t + seg.n; u++) {
            step(A, oA, u, 1);
            if (u + 1 > K) gpu::download(selA.data() + (size_t)u * K, gpu::attn_dbg_sel(A), (size_t)K * 4);
        }
        if (C) for (int u = t; u < t + seg.n; u += NC_MAX_B) step(C, oC, u, std::min(NC_MAX_B, t + seg.n - u));
        if (seg.prefill) {
            gpu::attnb_dbg_capture_sel(dcap + (size_t)t * K * 4);
            gpu::attn_prefill(B, g.qkv + (size_t)t * qc * 4, g.ikw + (size_t)t * ic * 4, g.iq + (size_t)t * iqc * 4, oB + (size_t)t * oc * 4, seg.n, t, bo);
            gpu::attnb_dbg_capture_sel(0);
            const int sp0 = std::max(t, K);                // first sparse row
            if (sp0 < t + seg.n) gpu::download(selB.data() + (size_t)sp0 * K, dcap + (size_t)sp0 * K * 4, (size_t)(t + seg.n - sp0) * K * 4);
        } else {
            for (int u = t; u < t + seg.n; u++) {
                step(B, oB, u, 1);
                if (u + 1 > K) gpu::download(selB.data() + (size_t)u * K, gpu::attn_dbg_sel(B), (size_t)K * 4);
            }
        }
        t += seg.n;
        // compare this segment
        const int r0 = t - seg.n;
        std::vector<f32> a = gpu::download_vec<f32>(oA + (size_t)r0 * oc * 4, (size_t)seg.n * oc);
        std::vector<f32> b = gpu::download_vec<f32>(oB + (size_t)r0 * oc * 4, (size_t)seg.n * oc);
        for (int r = 0; r < seg.n; r++) {
            R.rows++;
            if (memcmp(a.data() + (size_t)r * oc, b.data() + (size_t)r * oc, (size_t)oc * 4) != 0) {
                if (R.out_diff_rows < 3) {
                    double w = 0; for (int x = 0; x < oc; x++) w = std::max(w, (double)std::fabs(a[(size_t)r * oc + x] - b[(size_t)r * oc + x]));
                    printf("    row %d (position %d): output differs, max |diff| %.3g\n", r, r0 + r, w);
                }
                R.out_diff_rows++;
            }
            const int u = r0 + r;
            if (u + 1 > K) {
                R.sel_rows++;
                if (memcmp(selA.data() + (size_t)u * K, selB.data() + (size_t)u * K, (size_t)K * 4) != 0) {
                    if (R.sel_bad < 3) printf("    position %d: index list differs\n", u);
                    R.sel_bad++;
                }
            }
        }
        if (C) {
            std::vector<f32> c = gpu::download_vec<f32>(oC + (size_t)r0 * oc * 4, (size_t)seg.n * oc);
            for (int r = 0; r < seg.n; r++) {
                double ss = 0, w = 0;
                for (int x = 0; x < oc; x++) ss += (double)a[(size_t)r * oc + x] * a[(size_t)r * oc + x];
                const double rms = std::sqrt(ss / oc) + 1e-30;
                for (int x = 0; x < oc; x++) w = std::max(w, (double)std::fabs(c[(size_t)r * oc + x] - b[(size_t)r * oc + x]) / rms);
                R.b4_err = std::max(R.b4_err, w);
            }
        }
        const auto ca = cache_bytes(A), cb = cache_bytes(B);
        EXPECT(gpu::attn_len(A) == gpu::attn_len(B));
        bool same = ca.size() == cb.size();
        for (size_t x = 0; same && x < ca.size(); x++) same = ca[x] == cb[x];
        if (!same) printf("    cache bytes differ after the segment ending at %d\n", t);
        R.cache_ok = R.cache_ok && same;
    }
    EXPECT(R.out_diff_rows == 0);
    EXPECT(R.sel_bad == 0);
    EXPECT(R.cache_ok);
    if (C) EXPECT(R.b4_err < 1e-5);
    printf("%s %-34s %s%s%s T0=%-6d plan [%s] rows %lld: outputs bit-identical %lld/%lld, index lists identical %lld/%lld, caches %s",
           fails == f0 ? "PASS" : "FAIL", name, o.fp8 ? "fp8" : "f32", o.fp8_query ? "+q8" : "", gpu::attn_progressive(A) ? "+grow" : "",
           T0, plan_str(plan), R.rows, R.rows - R.out_diff_rows, R.rows, R.sel_rows - R.sel_bad, R.sel_rows, R.cache_ok ? "identical" : "DIFFER");
    if (C) printf(", vs attn_step B=4 max |diff|/rms %.2e", R.b4_err);
    printf("\n");
    gpu::release(oA); gpu::release(oB); gpu::release(oC); gpu::release(dcap);
    gpu::attn_destroy(A); gpu::attn_destroy(B);
    if (C) gpu::attn_destroy(C);
}

static std::vector<Seg> P(int n) { return {{true, n}}; }

// ------------------------------------------------------------------ tiny shapes (topk small: every path cheaply)
static void tiny() {
    printf("== tiny shapes\n");
    struct Shape { const char* name; gpu::AttDims d; };
    const Shape shapes[] = {
        {"h4x32 id32 ih2 k16", {48, 4, 32, 2, 32, 16, 1e-6f}},          // FP8: SCAN8 path (ID % 32 == 0, IH*ID <= 512)
        {"h3x40 id20 ih3 k24", {40, 3, 40, 3, 20, 24, 1e-6f}},          // lanes without dims, FP8 non-SCAN8, hd % 32 != 0
        {"h2x160 id48 ih4 k33", {64, 2, 160, 4, 48, 33, 1e-5f}},        // hd > 128 (two FP8 groups), odd topk
        {"h16x64 id128 ih4 k64", {64, 16, 64, 4, 128, 64, 1e-6f}},      // Nano-like indexer (SCAN8), small heads
    };
    gpu::AttbOpts small;
    small.score_bytes = 4096; small.part_rows = 5; small.max_pass_rows = 7;   // many passes, ragged chunks
    for (const Shape& sh : shapes) {
        const int K = sh.d.idx_topk;
        for (int mode = 0; mode < 4; mode++) {
            const gpu::AttOpts o = mkopt(mode & 1, mode == 3, mode & 2);
            run_case(sh.name, sh.d, o, 0, P(1), 3, 11 + mode);
            run_case(sh.name, sh.d, o, 0, P(3), 3, 12 + mode);
            run_case(sh.name, sh.d, o, 0, P(K + 40), 3, 13 + mode);              // straddles the threshold
            run_case(sh.name, sh.d, o, K - 2, P(5), 3, 14 + mode);               // straddles, starts dense
            run_case(sh.name, sh.d, o, 3 * K, P(120), 3, 15 + mode);
            run_case(sh.name, sh.d, o, 5, {{true, 2 * K}, {false, 7}, {true, 50}, {false, 3}, {true, 1}}, 3, 16 + mode);
            run_case(sh.name, sh.d, o, 2 * K + 1, {{true, 90}, {true, 33}}, 3, 17 + mode, small);
            run_case(sh.name, sh.d, o, 0, P(500), 4, 18 + mode, small);
            // the fused search from the first sparse row on; score_bytes >= the lists of a few rows (else: plain search)
            for (int stride : {1, 2, 3}) {                   // 3: stride 1 without the integer pre-filter
                gpu::AttbOpts fu;
                fu.fused_from = 1; fu.fused_stride = stride == 3 ? 1 : stride; fu.coarse_from = stride == 3 ? -1 : 1; fu.max_pass_rows = 37; fu.score_bytes = 65536;
                gpu::AttbProfile prof;
                gpu::attnb_set_profile(&prof);
                run_case(sh.name, sh.d, o, 0, P(K + 40), 3, 13 + mode, fu);
                run_case(sh.name, sh.d, o, 5, {{true, 2 * K}, {false, 7}, {true, 50}, {false, 3}, {true, 1}}, 3, 16 + mode, fu);
                run_case(sh.name, sh.d, o, 0, P(700), 0, 18 + mode, fu);
                gpu::attnb_set_profile(nullptr);
                printf("     fused search, stride %d: %lld rows (%lld with the pre-filter, too long for %lld), %lld redone by the plain search\n", stride, prof.fused_rows, prof.coarse_rows, prof.long_rows, prof.redone_rows);
                EXPECT(prof.fused_rows > 700);
            }
        }
    }
    // rows >= pos0 replaced (pos0 < attn_len): prefill over rows that a step had written
    {
        const gpu::AttDims d{48, 4, 32, 2, 32, 16, 1e-6f};
        for (int fp8 = 0; fp8 < 2; fp8++) {
            const int f0 = fails;
            Stream s = make_stream(d, 80, 99, 3), s2 = make_stream(d, 80, 98, 3);
            Dev g(s), g2(s2);
            gpu::AttOpts o = mkopt(fp8, false, false);
            gpu::AttCore* A = gpu::attn_create(d, s.qnw, s.qnb, s.knw, s.knb, 100, o);
            gpu::AttCore* B = gpu::attn_create(d, s.qnw, s.qnb, s.knw, s.knb, 100, o);
            gpu::dptr oa = gpu::alloc_n<f32>(80 * d.out_cols()), ob = gpu::alloc_n<f32>(80 * d.out_cols());
            for (int t = 0; t < 80; t++) gpu::attn_step(A, g.qkv + (size_t)t * d.qkv_cols() * 4, g.ikw + (size_t)t * d.ikw_cols() * 4, g.iq + (size_t)t * d.iq_cols() * 4, oa + (size_t)t * d.out_cols() * 4, 1, t);
            gpu::attn_prefill(B, g2.qkv, g2.ikw, g2.iq, ob, 60, 0);                 // garbage rows first
            gpu::attn_prefill(B, g.qkv, g.ikw, g.iq, ob, 30, 0);                    // replace from 0
            gpu::attn_prefill(B, g.qkv + 30ull * d.qkv_cols() * 4, g.ikw + 30ull * d.ikw_cols() * 4, g.iq + 30ull * d.iq_cols() * 4, ob + 30ull * d.out_cols() * 4, 50, 30);
            auto a = gpu::download_vec<f32>(oa, 80 * d.out_cols()), b = gpu::download_vec<f32>(ob, 80 * d.out_cols());
            EXPECT(a == b);
            EXPECT(cache_bytes(A) == cache_bytes(B));
            printf("%s overwrite: prefill over rows already cached (%s)\n", fails == f0 ? "PASS" : "FAIL", fp8 ? "fp8" : "f32");
            gpu::release(oa); gpu::release(ob);
            gpu::attn_destroy(A); gpu::attn_destroy(B);
        }
    }
}

// ------------------------------------------------------------------ Nano shapes
static const gpu::AttDims NANO{3072, 16, 256, 4, 128, 2048, 1e-6f};
static void nano() {
    printf("== Nano shapes (16 x 256, indexer 4 x 128, idx_topk 2048)\n");
    for (int mode = 0; mode < 4; mode++) {
        const gpu::AttOpts o = mkopt(mode & 1, mode == 1 || mode == 3, mode >= 2);
        run_case("nano M=1", NANO, o, 0, P(1), 3, 101);
        run_case("nano M=3 dense", NANO, o, 7, P(3), 3, 102);
        run_case("nano M=2048 dense", NANO, o, 0, P(2048), 5, 103);
        run_case("nano M=500 straddle", NANO, o, 1800, P(500), 5, 104);
        run_case("nano M=2048 straddle", NANO, o, 1000, P(2048), 5, 105, {}, mode == 0);
        run_case("nano ctx 3000", NANO, o, 3000, {{true, 500}, {false, 5}, {true, 3}}, 5, 106);
        run_case("nano ctx 3000 M=2048", NANO, o, 3000, P(2048), 0, 107, {}, false);
    }
    run_case("nano ctx 20000 M=2048", NANO, mkopt(true, true, true), 20000, {{true, 2048}, {false, 4}}, 5, 108, {}, false);
    run_case("nano ctx 20000 M=500", NANO, mkopt(false, false, false), 20000, {{false, 3}, {true, 500}, {false, 2}}, 5, 109, {}, false);
}

// ------------------------------------------------------------------ benchmark
static gpu::dptr g_junk = 0;
static void flush_l2() { gpu::fill8(g_junk, 1, 160u << 20); }

static HostMat rand_mat(MatKind kind, int rows, int cols, u64 seed) {
    HostMat m;
    m.kind = kind; m.rows = rows; m.cols = cols;
    Rng r(seed);
    if (kind == MatKind::FP8) {
        m.w.resize((size_t)rows * cols); m.s.resize((size_t)rows * (cols / 32));
        for (auto& c : m.w) { u8 v = (u8)(r.next() >> 24); if ((v & 0x7F) == 0x7F) v ^= 0x10; c = v; }
        for (auto& s : m.s) s = (u8)(118 + r.below(8));
    } else {
        m.w.resize((size_t)rows * cols * 2);
        for (size_t i = 0; i < (size_t)rows * cols; i++) { const f32 v = 0.05f * r.gauss(); u32 u; memcpy(&u, &v, 4); const u16 h = (u16)(u >> 16); memcpy(&m.w[2 * i], &h, 2); }
    }
    return m;
}

static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

static void bench(bool fp8) {
    const gpu::AttDims d = NANO;
    const int qc = d.qkv_cols(), ic = d.ikw_cols(), iqc = d.iq_cols(), oc = d.out_cols();
    // AB_LMAX: window of the benchmark core (default 262,144; contexts of the table up to it, e.g. 1048576)
    const int LMAX = getenv("AB_LMAX") ? atoi(getenv("AB_LMAX")) : 262144;
    if (LMAX < 16384 || LMAX % 16384) die("AB_LMAX=%d: a multiple of 16384", LMAX);
    printf("== BENCH %s caches%s, Nano dimensions, one '*' layer, progressive reservation, RTX 5070 Ti\n", fp8 ? "FP8" : "fp32", fp8 ? " + FP8 indexer query" : "");
    gpu::AttOpts o = mkopt(fp8, fp8, true);
    Stream s = make_stream(d, 2048, 777, 0);
    if (getenv("AB_ZEROQ")) {                            // review: every indexer score exactly 0 (one histogram bucket: the selection's worst case)
        std::fill(s.iq.begin(), s.iq.end(), 0.0f);
        printf("   AB_ZEROQ: all indexer queries are zero, every score ties at 0\n");
    }
    if (getenv("AB_POSW")) {                             // review: head weights >= 0, so every score is >= 0 and a share of them ties at exactly 0
        for (int t = 0; t < 2048; t++) for (int gg = 0; gg < d.idx_heads; gg++) { f32& w = s.ikw[(size_t)t * ic + d.idx_dim + gg]; w = std::fabs(w); }
        printf("   AB_POSW: head weights made non-negative\n");
    }
    Dev g(s);
    gpu::dptr dout = gpu::alloc_n<f32>((size_t)2048 * oc);
    gpu::AttCore* a = gpu::attn_create(d, s.qnw, s.qnb, s.knw, s.knb, LMAX, o);
    gpu::sync();
    const size_t free0 = gpu::mem_free();
    gpu::attn_reserve(a, LMAX);
    {   // synthetic rows for the whole capacity
        Rng r(99);
        gpu::dptr K, V, IK;
        gpu::attn_cache_ptrs(a, &K, &V, &IK);
        const gpu::AttCacheLayout l = gpu::attn_cache_layout(a);
        const gpu::dptr base[3] = {K, fp8 ? IK : V, IK};
        for (int x = 0; x < l.n_arrays; x++) {
            const size_t CH = 16384;
            std::vector<u8> buf(CH * l.stride[x]);
            for (int j0 = 0; j0 < LMAX; j0 += (int)CH) {
                if (fp8) {
                    for (size_t i = 0; i + 8 <= buf.size(); i += 8) { const u64 v = r.next() & 0xF7F7F7F7F7F7F7F7ull; memcpy(&buf[i], &v, 8); }
                    const int hd4 = (d.head_dim + 3) / 4 * 4, id4 = (d.idx_dim + 3) / 4 * 4;
                    for (size_t j = 0; j < CH; j++) {
                        u8* row = buf.data() + j * l.stride[x];
                        if (x == 0) for (int q = 0; q < 4; q++) row[2 * hd4 + q] = (u8)(118 + (j + q) % 5);
                        else { row[id4] = (u8)(119 + j % 3); row[id4 + 1] = row[id4 + 2] = row[id4 + 3] = 0; }
                    }
                } else {
                    f32* f = (f32*)buf.data();
                    for (size_t i = 0; i < buf.size() / 4; i++) f[i] = (f32)((int)(r.next() >> 40) - 8388608) * (1.0f / 8388608.0f);
                }
                gpu::upload(base[x] + (size_t)j0 * l.stride[x], buf.data(), CH * l.stride[x]);
            }
        }
    }
    printf("   caches: %zu bytes/token, %.0f MB committed for %d tokens\n", gpu::attn_bytes_per_token(a), gpu::attn_bytes_committed(a) / 1048576.0, LMAX);
    // projections of one layer (as the ingestion engine would run them): qkv, indexer key | weights, LayerNorm + indexer
    // query, output. FP8 / BF16 as the checkpoint's formats.
    gpu::Mat wqkv = gpu::mat_upload(rand_mat(MatKind::FP8, qc, d.dim, 1)), wkw = gpu::mat_upload(rand_mat(MatKind::BF16, ic, d.dim, 2));
    gpu::Mat wq = gpu::mat_upload(rand_mat(MatKind::FP8, iqc, d.dim, 3)), wo = gpu::mat_upload(rand_mat(MatKind::FP8, d.dim, oc, 4));
    gpu::dptr X = gpu::alloc_n<f32>((size_t)2048 * d.dim), Xn = gpu::alloc_n<f32>((size_t)2048 * d.dim), Y = gpu::alloc_n<f32>((size_t)2048 * d.dim);
    gpu::dptr Pqkv = gpu::alloc_n<f32>((size_t)2048 * qc), Pikw = gpu::alloc_n<f32>((size_t)2048 * ic), Piq = gpu::alloc_n<f32>((size_t)2048 * iqc);
    {
        std::vector<f32> x((size_t)2048 * d.dim);
        Rng r(5);
        for (auto& v : x) v = r.gauss();
        gpu::upload_vec(X, x);
    }
    g_junk = gpu::alloc(160u << 20);
    gpu::AttbOpts bo;
    if (const char* e = getenv("AB_SEL")) bo.sel_blocks = atoi(e);                  // sweeps
    if (const char* e = getenv("AB_SCORE_MB")) bo.score_bytes = (size_t)atoi(e) << 20;
    if (const char* e = getenv("AB_FUSED")) bo.fused_from = atoi(e);
    if (const char* e = getenv("AB_COARSE")) bo.coarse_from = atoi(e);
    if (const char* e = getenv("AB_STRIDE")) bo.fused_stride = atoi(e);
    if (const char* e = getenv("AB_PART")) bo.part_rows = atoi(e);
    printf("   sel_blocks %d\n", bo.sel_blocks);
    printf("   attnb scratch (default AttbOpts: score %zu MB, part_rows %d, max_pass_rows %d): %.1f MB\n", gpu::attnb_score_budget(a, bo) >> 20, bo.part_rows,
           bo.max_pass_rows, gpu::attnb_scratch_bytes(a, bo) / 1048576.0);
    printf("   VRAM used by this benchmark core: caches %.0f MB (mem_free %.0f MB before reserve)\n", gpu::attn_bytes_committed(a) / 1048576.0, free0 / 1048576.0);
    printf("   %-9s %5s | %9s | %9s %9s %9s %9s | %9s | %s\n", "context", "M", "proj", "append", "indexer", "select", "attend", "attn tot", "attnb launches/passes");
    const int REPS = 5;
    for (int C : {2048, 16384, 65536, 262144, 524288, 1048576}) {
        if (C > LMAX) continue;
        for (int M : {512, 2048}) {
            const int pos0 = C - M;                      // the batch ends at context C (C = 2048: dense rows only)
            // projections (independent of the context)
            std::vector<double> tp, ta;
            for (int rep = 0; rep < REPS; rep++) {
                flush_l2(); gpu::sync();
                Timer t;
                gpu::gemm(wqkv, X, Pqkv, M);
                gpu::gemm(wkw, X, Pikw, M);
                gpu::layernorm(X, gpu::attn_qn_w(a), gpu::attn_qn_b(a), Xn, M, d.dim, d.idx_eps);
                gpu::gemm(wq, Xn, Piq, M);
                gpu::gemm(wo, dout, Y, M);
                gpu::sync();
                tp.push_back(t.us());
            }
            gpu::AttbProfile prof;
            for (int rep = 0; rep < REPS; rep++) {
                gpu::attn_dbg_set_len(a, pos0);
                flush_l2(); gpu::sync();
                Timer t;
                gpu::attn_prefill(a, g.qkv, g.ikw, g.iq, dout, M, pos0, bo);
                gpu::sync();
                ta.push_back(t.us());
            }
            gpu::attnb_set_profile(&prof);
            for (int rep = 0; rep < REPS; rep++) { gpu::attn_dbg_set_len(a, pos0); flush_l2(); gpu::sync(); gpu::attn_prefill(a, g.qkv, g.ikw, g.iq, dout, M, pos0, bo); }
            gpu::attnb_set_profile(nullptr);
            gpu::attnb_dbg_capture_sel(0);
            const double n = (double)REPS * M;
            const double tot = median(ta) / M;
            printf("   %-9d %5d | %7.2f us | %7.2f us %7.2f us %7.2f us %7.2f us | %7.2f us | %lld / %lld   (us per token per layer; phases from GPU events)\n",
                   C, M, median(tp) / M, prof.ms[0] * 1e3 / n, prof.ms[1] * 1e3 / n, prof.ms[2] * 1e3 / n, prof.ms[3] * 1e3 / n, tot,
                   prof.launches / REPS, prof.passes / REPS);
            if (prof.fused_rows) printf("   fused search: %lld rows, %lld redone, %lld with the pre-filter (too long for %lld)\n", prof.fused_rows, prof.redone_rows, prof.coarse_rows, prof.long_rows);
            printf("BENCHROW %s C=%d M=%d proj=%.2f attn=%.2f append=%.2f idx=%.2f sel=%.2f att=%.2f x8=%.1f\n", fp8 ? "fp8" : "f32", C, M, median(tp) / M, tot,
                   prof.ms[0] * 1e3 / n, prof.ms[1] * 1e3 / n, prof.ms[2] * 1e3 / n, prof.ms[3] * 1e3 / n, 8 * tot);
            fflush(stdout);
        }
    }
    auto ov = gpu::download_vec<f32>(dout, (size_t)2048 * oc);
    bool ok = true;
    for (f32 v : ov) ok = ok && v == v;
    EXPECT(ok);
    gpu::mat_release(wqkv); gpu::mat_release(wkw); gpu::mat_release(wq); gpu::mat_release(wo);
    for (gpu::dptr p : {X, Xn, Y, Pqkv, Pikw, Piq, dout, g_junk}) gpu::release(p);
    gpu::attn_destroy(a);
    gpu::attnb_release_scratch();
}

// ====================================================================================================================
// INDEPENDENT CPU REFERENCE (added by the review of attnb). Nothing in this section uses attn_step for its verdict:
// the expected cache rows, indexer scores, selections and outputs are recomputed here in scalar code written from
// docs/spec/04 (sections 2.3, 3.1-3.5, 5, 6.3) and the cache layout documented in attn.h:
//   * cache rows  : fp32 K / V = the given values; FP8 K / V rows recomputed BYTE FOR BYTE (own E4M3 encoder, own
//                   round-up-to-power-of-two scale); indexer keys = LayerNorm in double (fp32 caches: within 2e-5;
//                   FP8 caches: the stored value must be a correct E4M3 rounding of it: scale within [amax/448,
//                   2 amax/448), |stored - exact| <= half a grid step);
//   * scores      : sum_g w_g/sqrt(ID*IH) * relu(iq_g . IK_j) in double over the DECODED cache rows 0..L-1 (FP8 query
//                   requantised here), against the fp32 scores of the engine (attnb_dbg_capture_scores) within
//                   2e-5 * sum_g |w_g| sum_d |iq.IK| (fp32 rounding of a 128-term dot product); non-finite scores
//                   must be of the same kind (+inf / -inf / NaN);
//   * selection   : exact top-idx_topk of the engine's own fp32 scores by a CPU partial sort with the total order
//                   (score descending, position ascending, -0 == +0, NaN ranks as -inf), index list IDENTICAL,
//                   strictly ascending and every index < L (per-row causality);
//   * outputs     : softmax attention in double over rows 0..L-1 (dense) or the CPU-selected list, within 1e-4 * rms.
// "controls" re-run the checker on deliberately wrong data (one future row attended, a tie resolved toward the higher
// position, one output value off by 3e-4, one score off by 1e-3, one cache byte flipped) and require each to be caught.
// With vs_step, attn_step (B = 1) on a second core must in addition give bit-identical fp32 SCORES (not only the same
// lists), outputs, lists and cache bytes.
namespace rv {

static double e4m3_val(u8 c) {                       // spec 04 §3.4: sign, 4-bit exponent, 3-bit mantissa; subnormal step 2^-9
    const int e = (c >> 3) & 15, m = c & 7;
    const double v = e ? std::ldexp(1.0 + m / 8.0, e - 7) : std::ldexp((double)m, -9);
    return (c & 0x80) ? -v : v;
}
static u8 e4m3_enc(f32 y) {                          // |y| <= 448, round to nearest, ties to even
    const double a = std::fabs((double)y);
    int code;
    if (a < 0.015625) code = (int)std::nearbyint(a * 512.0);
    else {
        int e;
        std::frexp(a, &e);
        e -= 1;                                      // a in [2^e, 2^(e+1))
        int r = (int)std::nearbyint(std::ldexp(a, 3 - e));   // in 8..16
        if (r == 16) { r = 8; e++; }
        code = ((e + 7) << 3) | (r - 8);
    }
    return (u8)(code | (std::signbit(y) ? 0x80 : 0));
}
static f32 pow2_up(f32 s) {                          // smallest power of two >= s (0 for 0)
    if (!(s > 0.0f)) return 0.0f;
    int e;
    const f32 f = std::frexp(s, &e);
    return f == 0.5f ? s : std::ldexp(1.0f, e);
}
static u8 exp_byte(f32 sc) { if (!(sc > 0.0f)) return 0; int e; std::frexp(sc, &e); return (u8)(e - 1 + 127); }
static double sbyte_val(u8 b) { return b ? std::ldexp(1.0, (int)b - 127) : 0.0; }
// one group: scale = amax/448 rounded up to a power of two, codes = e4m3(clamp(x / scale)); deq may alias x
static void quant_group(const f32* x, int n, u8* codes, u8* sb, f32* deq) {
    f32 amax = 0.0f;
    for (int i = 0; i < n; i++) amax = std::max(amax, std::fabs(x[i]));
    const f32 sc = pow2_up(amax / 448.0f), inv = sc > 0.0f ? 1.0f / sc : 0.0f;
    for (int i = 0; i < n; i++) {
        f32 y = x[i] * inv;
        y = y > 448.0f ? 448.0f : (y < -448.0f ? -448.0f : y);
        const u8 c = e4m3_enc(y);
        if (codes) codes[i] = c;
        if (deq) deq[i] = (f32)(e4m3_val(c) * (double)sc);
    }
    if (sb) *sb = exp_byte(sc);
}

struct Cache {                                       // host copy of the cache arrays + decoders (layout of attn.h)
    gpu::AttDims d;
    bool fp8 = false;
    int rows = 0;
    gpu::AttCacheLayout l;
    std::vector<std::vector<u8>> a;
    int hd4() const { return (d.head_dim + 3) / 4 * 4; }
    int id4() const { return (d.idx_dim + 3) / 4 * 4; }
    int ng() const { return (d.head_dim + 127) / 128; }
    u8* kvrow(int j) { return a[0].data() + (size_t)j * l.stride[0]; }
    const u8* kvrow(int j) const { return a[0].data() + (size_t)j * l.stride[0]; }
    const u8* ikrow(int j) const { const int x = fp8 ? 1 : 2; return a[x].data() + (size_t)j * l.stride[x]; }
    void kv(int j, double* K, double* V) const {
        const int hd = d.head_dim;
        if (!fp8) {
            for (int x = 0; x < hd; x++) {
                f32 k, v;
                memcpy(&k, a[0].data() + ((size_t)j * hd + x) * 4, 4);
                memcpy(&v, a[1].data() + ((size_t)j * hd + x) * 4, 4);
                K[x] = k; V[x] = v;
            }
        } else {
            const u8* r = kvrow(j);
            for (int x = 0; x < hd; x++) {
                K[x] = e4m3_val(r[x]) * sbyte_val(r[2 * hd4() + x / 128]);
                V[x] = e4m3_val(r[hd4() + x]) * sbyte_val(r[2 * hd4() + ng() + x / 128]);
            }
        }
    }
    void ik(int j, f32* out) const {
        const u8* r = ikrow(j);
        if (!fp8) memcpy(out, r, (size_t)d.idx_dim * 4);
        else { const double sc = sbyte_val(r[id4()]); for (int x = 0; x < d.idx_dim; x++) out[x] = (f32)(e4m3_val(r[x]) * sc); }
    }
};
static Cache grab(gpu::AttCore* a) {
    Cache c;
    c.d = gpu::attn_dims(a); c.fp8 = gpu::attn_opts(a).fp8; c.rows = gpu::attn_len(a); c.l = gpu::attn_cache_layout(a);
    c.a.resize(c.l.n_arrays);
    std::vector<void*> dst;
    for (int x = 0; x < c.l.n_arrays; x++) { c.a[x].resize((size_t)c.rows * c.l.stride[x]); dst.push_back(c.a[x].data()); }
    gpu::sync();
    if (c.rows) gpu::attn_export(a, 0, c.rows, dst.data());
    return c;
}
static std::vector<f32> decode_ik(const Cache& c) {
    std::vector<f32> IK((size_t)c.rows * c.d.idx_dim);
    for (int j = 0; j < c.rows; j++) c.ik(j, IK.data() + (size_t)j * c.d.idx_dim);
    return IK;
}

struct Got { int K = 0, oc = 0, scstride = 0; std::vector<f32> o, sc; std::vector<i32> sel; };   // engine results, per batch row
struct Stats {
    long long rows = 0, dense = 0, sparse = 0, kv_bad = 0, ik_bad = 0, sc_cmp = 0, sc_bad = 0, sc_edge = 0, sel_bad = 0, sel_shape = 0,
              tiecut = 0, nan_rows = 0, self_out = 0, out_rows = 0, out_bad = 0;
    double sc_err = 0, out_err = 0, ik_err = 0;
    bool ok() const { return !kv_bad && !ik_bad && !sc_bad && !sel_bad && !sel_shape && !out_bad; }
};

// cache rows [row0, row0 + n) against the token data of stream rows [srow0, srow0 + n)
static void check_appended(const Cache& c, int row0, int n, const Stream& s, int srow0, Stats& st) {
    const gpu::AttDims& d = c.d;
    const int hd = d.head_dim, id = d.idx_dim, qc = d.qkv_cols(), ic = d.ikw_cols(), nq = d.heads * hd, hd4 = c.hd4(), ngr = c.ng(), id4 = c.id4();
    std::vector<u8> ex(c.fp8 ? c.l.stride[0] : 0);
    std::vector<double> y(id);
    std::vector<f32> got(id);
    for (int r = 0; r < n; r++) {
        const int j = row0 + r;
        const f32* k = s.qkv.data() + (size_t)(srow0 + r) * qc + nq;
        const f32* v = k + hd;
        if (!c.fp8) {
            if (memcmp(c.a[0].data() + (size_t)j * hd * 4, k, (size_t)hd * 4) || memcmp(c.a[1].data() + (size_t)j * hd * 4, v, (size_t)hd * 4)) st.kv_bad++;
        } else {
            std::fill(ex.begin(), ex.end(), (u8)0);
            for (int g = 0; g < ngr; g++) {
                const int nn = std::min(128, hd - 128 * g);
                quant_group(k + 128 * g, nn, ex.data() + 128 * g, ex.data() + 2 * hd4 + g, nullptr);
                quant_group(v + 128 * g, nn, ex.data() + hd4 + 128 * g, ex.data() + 2 * hd4 + ngr + g, nullptr);
            }
            if (memcmp(ex.data(), c.kvrow(j), ex.size())) st.kv_bad++;
        }
        const f32* x = s.ikw.data() + (size_t)(srow0 + r) * ic;
        double m = 0, var = 0, amax = 0;
        for (int e = 0; e < id; e++) m += x[e];
        m /= id;
        for (int e = 0; e < id; e++) var += (x[e] - m) * (x[e] - m);
        var /= id;
        const double rs = 1.0 / std::sqrt(var + (double)d.idx_eps);
        for (int e = 0; e < id; e++) { y[e] = (x[e] - m) * rs * s.knw[e] + s.knb[e]; amax = std::max(amax, std::fabs(y[e])); }
        c.ik(j, got.data());
        bool bad = false;
        if (!c.fp8) {
            for (int e = 0; e < id; e++) {
                const double er = std::fabs(got[e] - y[e]) / (1.0 + std::fabs(y[e]));
                st.ik_err = std::max(st.ik_err, er);
                if (!(er <= 2e-5)) bad = true;
            }
        } else {
            const u8* rr = c.ikrow(j);
            const double sc = sbyte_val(rr[id4]);
            if (amax > 0 && !(sc * 448.0 >= amax * (1 - 1e-5) && sc * 448.0 < 2 * amax * (1 + 1e-5))) bad = true;
            for (int e = 0; e < id; e++) {
                const double tol = std::max(std::fabs(y[e]) / 16.0, sc / 1024.0) * 1.001 + 1e-5 * amax;
                if (!(std::fabs(got[e] - y[e]) <= tol)) bad = true;
            }
            for (int e = id; e < id4; e++) if (rr[e]) bad = true;
            if (rr[id4 + 1] || rr[id4 + 2] || rr[id4 + 3]) bad = true;
        }
        if (bad) st.ik_bad++;
    }
}

// exact top-K of sc[0..L) (L > K): score descending, position ascending, -0 == +0, NaN as -inf; out ascending
static void topk_ref(const f32* sc, int L, int K, std::vector<i32>& out, bool* tiecut) {
    std::vector<i32> idx(L);
    std::iota(idx.begin(), idx.end(), 0);
    auto key = [&](i32 j) { const f32 v = sc[j]; return v != v ? -HUGE_VALF : v; };
    auto before = [&](i32 a, i32 b) { const f32 ka = key(a), kb = key(b); return ka > kb || (ka == kb && a < b); };
    std::nth_element(idx.begin(), idx.begin() + K, idx.end(), before);
    if (tiecut) {
        const i32 worst = *std::max_element(idx.begin(), idx.begin() + K, before);
        const i32 best = *std::min_element(idx.begin() + K, idx.end(), before);
        *tiecut = key(worst) == key(best);
    }
    out.assign(idx.begin(), idx.begin() + K);
    std::sort(out.begin(), out.end());
}

static void attend_ref(const Cache& c, const f32* q, const std::vector<i32>& S, std::vector<double>& o) {
    const int hd = c.d.head_dim, nh = c.d.heads, n = (int)S.size();
    std::vector<double> Kd((size_t)n * hd), Vd((size_t)n * hd), p(n), qd(hd);
    for (int i = 0; i < n; i++) c.kv(S[i], &Kd[(size_t)i * hd], &Vd[(size_t)i * hd]);
    const double scale = 1.0 / std::sqrt((double)hd);
    o.assign((size_t)nh * hd, 0.0);
    for (int h = 0; h < nh; h++) {
        for (int x = 0; x < hd; x++) qd[x] = q[(size_t)h * hd + x];
        double m = -HUGE_VAL;
        for (int i = 0; i < n; i++) {
            double dot = 0;
            const double* k = &Kd[(size_t)i * hd];
            for (int x = 0; x < hd; x++) dot += qd[x] * k[x];
            p[i] = dot * scale;
            m = std::max(m, p[i]);
        }
        double sum = 0;
        double* oh = &o[(size_t)h * hd];
        for (int i = 0; i < n; i++) {
            const double w = std::exp(p[i] - m);
            sum += w;
            const double* v = &Vd[(size_t)i * hd];
            for (int x = 0; x < hd; x++) oh[x] += w * v[x];
        }
        for (int x = 0; x < hd; x++) oh[x] /= sum;
    }
}

static int kind_of(double x) { return x != x ? 3 : (x == HUGE_VAL ? 1 : (x == -HUGE_VAL ? 2 : 0)); }

// Checks the n batch rows at cache positions row0.. (token data: stream rows srow0..; engine results: rows goff.. of g).
// causal_shift > 0 makes the REFERENCE of the dense rows attend that many future rows (control: must be flagged).
static Stats verify(const gpu::AttOpts& o, const Stream& s, int srow0, int row0, int n, const Cache& c, const std::vector<f32>& IK, const Got& g,
                    int goff, int out_every, int causal_shift, bool cache_checks) {
    Stats st;
    const gpu::AttDims& d = c.d;
    const int id = d.idx_dim, ih = d.idx_heads, K = d.idx_topk, oc = d.out_cols(), qc = d.qkv_cols(), ic = d.ikw_cols(), iqc = d.iq_cols();
    if (cache_checks) check_appended(c, row0, n, s, srow0, st);
    std::vector<f32> q(iqc);
    std::vector<double> w(ih), oref;
    std::vector<i32> S, ref;
    for (int r = 0; r < n; r++) {
        const int p = row0 + r, L = p + 1, t = srow0 + r;
        st.rows++;
        if (L > K) {
            st.sparse++;
            const f32* gs = g.sc.data() + (size_t)(goff + r) * g.scstride;
            memcpy(q.data(), s.iq.data() + (size_t)t * iqc, (size_t)iqc * 4);
            if (o.fp8_query) for (int gg = 0; gg < ih; gg++) quant_group(q.data() + gg * id, id, nullptr, nullptr, q.data() + gg * id);
            for (int gg = 0; gg < ih; gg++) w[gg] = (double)s.ikw[(size_t)t * ic + id + gg] / std::sqrt((double)id * ih);
            bool rownan = false;
            for (int j = 0; j < L; j++) {
                const f32* k = IK.data() + (size_t)j * id;
                double sc = 0, mag = 0;
                bool edge = false;
                for (int gg = 0; gg < ih; gg++) {
                    const f32* qq = q.data() + gg * id;
                    double dot = 0, a = 0;
                    for (int x = 0; x < id; x++) { const double pr = (double)qq[x] * (double)k[x]; dot += pr; a += std::fabs(pr); }
                    const double rl = dot > 0 ? dot : 0;
                    sc += w[gg] * rl;
                    if (std::isfinite(w[gg])) mag += std::fabs(w[gg]) * a;
                    else if (std::fabs(dot) <= 2e-5 * a) edge = true;     // sign of an almost-zero dot product decides inf * 0
                }
                const double gv = gs[j];
                st.sc_cmp++;
                if (gv != gv) rownan = true;
                if (kind_of(gv) != kind_of(sc)) { if (edge) st.sc_edge++; else st.sc_bad++; }
                else if (kind_of(sc) == 0) {
                    const double e = std::fabs(gv - sc);
                    if (mag > 0) st.sc_err = std::max(st.sc_err, e / mag);
                    if (!(e <= 2e-5 * mag + 1e-30)) st.sc_bad++;
                }
            }
            if (rownan) st.nan_rows++;
            bool tc = false;
            topk_ref(gs, L, K, ref, &tc);
            if (tc) st.tiecut++;
            const i32* gl = g.sel.data() + (size_t)(goff + r) * K;
            bool shape = true;
            for (int x = 0; x < K; x++) if (gl[x] < 0 || gl[x] >= L || (x && gl[x] <= gl[x - 1])) shape = false;
            if (!shape) st.sel_shape++;
            if (memcmp(gl, ref.data(), (size_t)K * 4) != 0) st.sel_bad++;
            if (!std::binary_search(ref.begin(), ref.end(), p)) st.self_out++;
            S = ref;
        } else {
            st.dense++;
            S.resize(std::min(L + causal_shift, c.rows));
            std::iota(S.begin(), S.end(), 0);
        }
        const bool chk = out_every > 0 && (r % out_every == 0 || r < 4 || r >= n - 4 || std::abs(L - K) <= 2);
        if (chk) {
            attend_ref(c, s.qkv.data() + (size_t)t * qc, S, oref);
            const f32* go = g.o.data() + (size_t)(goff + r) * oc;
            double ss = 0, e = 0;
            for (int x = 0; x < oc; x++) ss += oref[x] * oref[x];
            const double rms = std::sqrt(ss / oc) + 1e-30;
            for (int x = 0; x < oc; x++) { const double dd = std::fabs(go[x] - oref[x]) / rms; e = dd == dd ? std::max(e, dd) : HUGE_VAL; }
            st.out_rows++;
            st.out_err = std::max(st.out_err, e);
            if (!(e <= 1e-4)) st.out_bad++;
        }
    }
    return st;
}

// kind 0: Gaussian data. kind 1: 3 of 4 indexer keys come from a pool of `pool` keys (identical cache rows -> exactly
// equal scores, the cut falls inside a tie group in almost every row), zero queries, zero / negative head weights.
// kind 2: kind 1 + head weights of +inf, -inf, NaN (scores +inf, -inf and NaN = inf * relu 0).
// K / V rows: row scales over 2^-6..2^6 (V), entries 1e-5 times smaller (E4M3 subnormals), exact 0 and -0, all-zero rows.
static Stream make_adv(const gpu::AttDims& d, int T, u64 seed, int kind, int pool) {
    Stream s;
    s.d = d; s.T = T;
    Rng r(seed);
    s.qnw.resize(d.dim); s.qnb.resize(d.dim); s.knw.resize(d.idx_dim); s.knb.resize(d.idx_dim);
    for (auto& x : s.qnw) x = r.uni(0.5f, 1.5f);
    for (auto& x : s.qnb) x = 0.3f * r.gauss();
    for (auto& x : s.knw) x = r.uni(0.5f, 1.5f);
    for (auto& x : s.knb) x = 0.3f * r.gauss();
    const int qc = d.qkv_cols(), ic = d.ikw_cols(), iqc = d.iq_cols(), nq = d.heads * d.head_dim, hd = d.head_dim;
    std::vector<f32> pk((size_t)std::max(pool, 1) * d.idx_dim);
    for (auto& x : pk) x = r.gauss();
    s.qkv.resize((size_t)T * qc); s.ikw.resize((size_t)T * ic); s.iq.resize((size_t)T * iqc);
    for (int t = 0; t < T; t++) {
        f32* q = s.qkv.data() + (size_t)t * qc;
        f32* k = s.ikw.data() + (size_t)t * ic;
        f32* i = s.iq.data() + (size_t)t * iqc;
        const f32 qamp = (t % 11 == 7) ? 8.0f : 2.0f;
        for (int x = 0; x < nq; x++) q[x] = qamp * r.gauss();
        if (t % 13 == 9) for (int x = 0; x < nq; x++) q[x] = 0.0f;
        const f32 kamp = std::ldexp(1.0f, r.below(5) - 3), vamp = std::ldexp(1.0f, r.below(13) - 6);
        for (int x = 0; x < hd; x++) { q[nq + x] = kamp * r.gauss(); q[nq + hd + x] = vamp * r.gauss(); }
        if (t % 17 == 3) for (int x = 0; x < 2 * hd; x += 5) q[nq + x] *= (x % 3 == 0) ? 1e-5f : (x % 3 == 1 ? 0.0f : -0.0f);
        if (t % 29 == 11) for (int x = 0; x < hd; x++) q[nq + x] = (x & 1) ? 0.0f : -0.0f;
        for (int x = 0; x < ic; x++) k[x] = r.gauss();
        for (int x = 0; x < iqc; x++) i[x] = r.gauss();
        if (kind >= 1) {
            if (pool > 0 && r.below(4) != 0) memcpy(k, pk.data() + (size_t)r.below(pool) * d.idx_dim, sizeof(f32) * d.idx_dim);
            if (t % 9 == 2) for (int x = 0; x < iqc; x++) i[x] = 0.0f;
            if (t % 7 == 5) for (int g = 0; g < d.idx_heads; g++) k[d.idx_dim + g] = 0.0f;
            if (t % 7 == 6) for (int g = 0; g < d.idx_heads; g++) k[d.idx_dim + g] = -std::fabs(k[d.idx_dim + g]);
        }
        if (kind >= 2) {
            if (t % 10 == 4) k[d.idx_dim + r.below(d.idx_heads)] = HUGE_VALF;
            if (t % 10 == 8) k[d.idx_dim + r.below(d.idx_heads)] = -HUGE_VALF;
            if (t % 25 == 12) k[d.idx_dim + r.below(d.idx_heads)] = std::nanf("");
        }
    }
    return s;
}

static void print_stats(const Stats& st) {
    printf("    rows %lld (dense %lld, sparse %lld): cache K/V rows wrong %lld, indexer keys wrong %lld (max rel err %.1e) ; scores wrong %lld of %lld "
           "(max err / bound-scale %.1e, inf*0 sign edge cases %lld) ; index lists != CPU top-k %lld, malformed or non-causal %lld ; outputs wrong %lld of %lld "
           "(max |diff|/rms %.1e)\n    cut inside a tie group in %lld rows, rows with NaN scores %lld, current token not selected in %lld\n",
           st.rows, st.dense, st.sparse, st.kv_bad, st.ik_bad, st.ik_err, st.sc_bad, st.sc_cmp, st.sc_err, st.sc_edge, st.sel_bad, st.sel_shape,
           st.out_bad, st.out_rows, st.out_err, st.tiecut, st.nan_rows, st.self_out);
}

// plan: sizes of the successive attn_prefill calls from an empty cache. max_ctx = T exactly.
static void ref_case(const char* name, const gpu::AttDims& d, const gpu::AttOpts& o, const std::vector<int>& plan, int kind, int pool, u64 seed,
                     const std::vector<gpu::AttbOpts>& bos, int out_every, bool vs_step, bool controls) {
    const int f0 = fails;
    Timer tm;
    int T = 0;
    for (int n : plan) T += n;
    const int K = d.idx_topk, qc = d.qkv_cols(), ic = d.ikw_cols(), iqc = d.iq_cols(), oc = d.out_cols();
    Stream s = make_adv(d, T, seed, kind, pool);
    Dev g(s);
    gpu::AttCore* B = gpu::attn_create(d, s.qnw, s.qnb, s.knw, s.knb, T, o);
    const bool any_sparse = T > K;
    gpu::dptr oB = gpu::alloc_n<f32>((size_t)T * oc), dsel = gpu::alloc_n<i32>((size_t)T * K), dsc = gpu::alloc_n<f32>(any_sparse ? (size_t)T * T : 4);
    int t = 0, seg = 0;
    for (int n : plan) {
        const gpu::AttbOpts bo = bos.empty() ? gpu::AttbOpts{} : bos[seg++ % bos.size()];   // a change of options between calls regrows the scratch
        gpu::attnb_dbg_capture_sel(dsel + (size_t)t * K * 4);            // the seams index by the batch row of the call
        gpu::attnb_dbg_capture_scores(any_sparse ? dsc + (size_t)t * T * 4 : 0, T);
        gpu::attn_prefill(B, g.qkv + (size_t)t * qc * 4, g.ikw + (size_t)t * ic * 4, g.iq + (size_t)t * iqc * 4, oB + (size_t)t * oc * 4, n, t, bo);
        t += n;
    }
    gpu::attnb_dbg_capture_sel(0);
    gpu::attnb_dbg_capture_scores(0, 0);
    Got G;
    G.K = K; G.oc = oc; G.scstride = T;
    G.o = gpu::download_vec<f32>(oB, (size_t)T * oc);
    G.sel = gpu::download_vec<i32>(dsel, (size_t)T * K);
    if (any_sparse) G.sc = gpu::download_vec<f32>(dsc, (size_t)T * T);
    Cache c = grab(B);
    EXPECT(c.rows == T);
    const std::vector<f32> IK = decode_ik(c);
    const Stats st = verify(o, s, 0, 0, T, c, IK, G, 0, out_every, 0, true);
    EXPECT(st.ok());
    // attn_step, B = 1, on a second core: bit-identical scores / lists / outputs / cache bytes
    long long step_sc = 0, step_sel = 0, step_out = 0;
    bool step_cache = true;
    if (vs_step) {
        gpu::AttCore* A = gpu::attn_create(d, s.qnw, s.qnb, s.knw, s.knb, T, o);
        gpu::dptr oA = gpu::alloc_n<f32>((size_t)T * oc);
        std::vector<f32> sc(T);
        std::vector<i32> sl(K);
        for (int u = 0; u < T; u++) {
            gpu::attn_step(A, g.qkv + (size_t)u * qc * 4, g.ikw + (size_t)u * ic * 4, g.iq + (size_t)u * iqc * 4, oA + (size_t)u * oc * 4, 1, u);
            if (u + 1 > K) {
                gpu::download(sc.data(), gpu::attn_dbg_scores(A), (size_t)(u + 1) * 4);
                gpu::download(sl.data(), gpu::attn_dbg_sel(A), (size_t)K * 4);
                if (memcmp(sc.data(), G.sc.data() + (size_t)u * T, (size_t)(u + 1) * 4) != 0) step_sc++;
                if (memcmp(sl.data(), G.sel.data() + (size_t)u * K, (size_t)K * 4) != 0) step_sel++;
            }
        }
        const std::vector<f32> a = gpu::download_vec<f32>(oA, (size_t)T * oc);
        for (int u = 0; u < T; u++) if (memcmp(a.data() + (size_t)u * oc, G.o.data() + (size_t)u * oc, (size_t)oc * 4) != 0) step_out++;
        const Cache ca = grab(A);
        step_cache = ca.a == c.a;
        EXPECT(step_sc == 0); EXPECT(step_sel == 0); EXPECT(step_out == 0); EXPECT(step_cache);
        gpu::release(oA);
        gpu::attn_destroy(A);
    }
    // controls: the checker must flag deliberately wrong data
    int caught = 0, tried = 0;
    if (controls) {
        {   // one future row attended by every dense row
            const int nd = std::min(T - 1, K);
            const Stats m = verify(o, s, 0, 0, nd, c, IK, G, 0, out_every, 1, false);
            tried++;
            if (m.out_bad >= (m.out_rows + 1) / 2 && m.out_rows > 0) caught++; else printf("    CONTROL MISSED: future row attended (%lld of %lld rows flagged)\n", m.out_bad, m.out_rows);
        }
        {   // one output value off by 3e-4 of itself
            const int r = T / 2;
            size_t best = 0;
            for (int x = 0; x < oc; x++) if (std::fabs(G.o[(size_t)r * oc + x]) > std::fabs(G.o[(size_t)r * oc + best])) best = x;
            const f32 keep = G.o[(size_t)r * oc + best];
            G.o[(size_t)r * oc + best] = keep * 1.0003f + 3e-4f;
            const Stats m = verify(o, s, r, r, 1, c, IK, G, r, 1, 0, false);
            G.o[(size_t)r * oc + best] = keep;
            tried++;
            if (m.out_bad == 1) caught++; else printf("    CONTROL MISSED: output value off by 3e-4\n");
        }
        {   // one cache byte / value changed
            const int r = T / 3;
            u8* p = c.kvrow(r) + 1;
            *p ^= 1;
            Stats m;
            check_appended(c, r, 1, s, r, m);
            *p ^= 1;
            tried++;
            if (m.kv_bad == 1) caught++; else printf("    CONTROL MISSED: cache byte flipped\n");
        }
        if (any_sparse) {
            int rt = -1;      // a sparse row whose cut falls inside a tie group
            std::vector<i32> ref;
            for (int r = K; r < T && rt < 0; r++) { bool tc = false; topk_ref(G.sc.data() + (size_t)r * T, r + 1, K, ref, &tc); if (tc) rt = r; }
            if (rt >= 0) {   // the tie resolved toward a HIGHER position: drop the last selected member of the tie group, take the next unselected one
                const f32* sc = G.sc.data() + (size_t)rt * T;
                auto key = [&](i32 j) { const f32 v = sc[j]; return v != v ? -HUGE_VALF : v; };
                f32 tk = HUGE_VALF;
                for (i32 j : ref) tk = std::min(tk, key(j));
                i32 jsel = -1, jun = -1;
                for (i32 j : ref) if (key(j) == tk) jsel = j;
                for (int j = 0; j <= rt && jun < 0; j++) if (key(j) == tk && !std::binary_search(ref.begin(), ref.end(), j)) jun = j;
                i32* gl = G.sel.data() + (size_t)rt * K;
                std::vector<i32> keep(gl, gl + K), mut;
                for (i32 j : keep) if (j != jsel) mut.push_back(j);
                mut.push_back(jun);
                std::sort(mut.begin(), mut.end());
                tried++;
                if ((int)mut.size() == K && jun > jsel) {
                    memcpy(gl, mut.data(), (size_t)K * 4);
                    const Stats m = verify(o, s, rt, rt, 1, c, IK, G, rt, 0, 0, false);
                    memcpy(gl, keep.data(), (size_t)K * 4);
                    if (m.sel_bad == 1) caught++; else printf("    CONTROL MISSED: tie resolved toward the higher position\n");
                } else printf("    CONTROL NOT APPLICABLE: tie group of row %d (jsel %d, jun %d)\n", rt, jsel, jun);
            }
            {   // one score off by 1e-3 of the largest finite |score| of a row
                const int r = T - 1;
                f32* sc = G.sc.data() + (size_t)r * T;
                int jb = -1;
                for (int j = 0; j <= r; j++) if (std::isfinite(sc[j]) && (jb < 0 || std::fabs(sc[j]) > std::fabs(sc[jb]))) jb = j;
                tried++;
                if (jb >= 0 && sc[jb] != 0.0f) {
                    const f32 keep = sc[jb];
                    sc[jb] = keep * 1.001f;
                    const Stats m = verify(o, s, r, r, 1, c, IK, G, r, 0, 0, false);
                    sc[jb] = keep;
                    if (m.sc_bad >= 1) caught++; else printf("    CONTROL MISSED: score off by 1e-3\n");
                } else { caught++; }     // every score of the row is 0 or non-finite: nothing to perturb
            }
        }
        EXPECT(caught == tried);
    }
    std::string ps;
    for (int n : plan) ps += strf("P%d ", n);
    printf("%s REF %-26s %s%s%s kind %d pool %d plan [%s] (%.1f s)\n", fails == f0 ? "PASS" : "FAIL", name, o.fp8 ? "fp8" : "f32", o.fp8_query ? "+q8" : "",
           gpu::attn_progressive(B) ? "+grow" : "", kind, pool, ps.c_str(), tm.sec());
    print_stats(st);
    if (vs_step) printf("    vs attn_step B=1: rows with fp32 scores not bit-identical %lld, lists %lld, outputs %lld, caches %s\n", step_sc, step_sel, step_out, step_cache ? "identical" : "DIFFER");
    if (controls) printf("    controls (wrong data the checker must flag): %d of %d caught\n", caught, tried);
    fflush(stdout);
    gpu::release(oB); gpu::release(dsel); gpu::release(dsc);
    gpu::attn_destroy(B);
}

} // namespace rv

static void ref_tiny() {
    printf("== independent CPU reference, tiny shapes\n");
    struct Shape { const char* name; gpu::AttDims d; };
    const Shape shapes[] = {
        {"h4x32 id32 ih2 k16", {48, 4, 32, 2, 32, 16, 1e-6f}},          // FP8: SCAN8
        {"h3x40 id20 ih3 k24", {40, 3, 40, 3, 20, 24, 1e-6f}},          // FP8 non-SCAN8, lanes without dims
        {"h2x160 id48 ih4 k33", {64, 2, 160, 4, 48, 33, 1e-5f}},        // two FP8 groups, the second shorter
        {"h16x64 id128 ih4 k64", {64, 16, 64, 4, 128, 64, 1e-6f}},      // Nano's indexer
        {"h4x32 id256 ih2 k16", {48, 4, 32, 2, 256, 16, 1e-6f}},        // permuted row 256: score tiles 16 x 32 (SCAN8 with FP8)
        {"h3x40 id200 ih3 k24", {40, 3, 40, 3, 200, 24, 1e-6f}},        // tiles 16 x 32, FP8 non-SCAN8
        {"h2x32 id600 ih1 k20", {40, 2, 32, 1, 600, 20, 1e-6f}},        // permuted row 640: score tiles 4 x 8
        {"h16x768 id32 ih2 k16", {64, 16, 768, 2, 32, 16, 1e-6f}},      // q not in shared memory (QSH = 0), 6 FP8 groups
    };
    gpu::AttbOpts small;
    small.score_bytes = 4096; small.part_rows = 5; small.max_pass_rows = 7;
    gpu::AttbOpts big, one, wide;
    big.score_bytes = 40u << 20; big.part_rows = 40; big.max_pass_rows = 300; big.sel_blocks = 1;            // one selection block per row
    one.score_bytes = 4096; one.part_rows = 1; one.max_pass_rows = 1; one.sel_blocks = 1000000;                // one row per pass, smallest blocks
    wide.score_bytes = 48u << 20; wide.part_rows = 64; wide.max_pass_rows = 1000; wide.sel_blocks = 3;
    for (const Shape& sh : shapes) {
        const int K = sh.d.idx_topk;
        for (int mode = 0; mode < 6; mode++) {
            const gpu::AttOpts o = mkopt(mode & 1, mode >= 4, mode == 2 || mode == 3);    // f32, fp8, f32+grow, fp8+grow, f32+q8, fp8+q8
            rv::ref_case(sh.name, sh.d, o, {K + 40, 60, 50, 30, 20}, 2, 4, 241 + mode, {small, {}, big, one, wide}, 1, true, true);   // scratch regrown between calls
            rv::ref_case(sh.name, sh.d, o, {K + 150}, 2, 5, 201 + mode, {}, 1, true, true);
            rv::ref_case(sh.name, sh.d, o, {K - 3, 7, 1, 3, 2 * K, 120}, 1, 2, 211 + mode, {}, 1, true, true);
            rv::ref_case(sh.name, sh.d, o, {1, 2 * K + 5, 333}, 2, 9, 221 + mode, {small}, 1, true, true);
            rv::ref_case(sh.name, sh.d, o, {3 * K, 97}, 0, 0, 231 + mode, {small}, 1, true, false);
        }
    }
}

static void ref_nano() {
    printf("== independent CPU reference, Nano shapes\n");
    gpu::AttbOpts small;
    small.score_bytes = 300000; small.part_rows = 7; small.max_pass_rows = 50;
    gpu::AttbOpts one, wide;
    one.score_bytes = 16384; one.part_rows = 1; one.max_pass_rows = 1; one.sel_blocks = 1000000;
    wide.score_bytes = 48u << 20; wide.part_rows = 64; wide.max_pass_rows = 1000; wide.sel_blocks = 1;       // all the sparse rows of a call in one pass, one selection block per row
    rv::ref_case("nano adversarial", NANO, mkopt(true, true, true), {1500, 1000, 2048, 3, 1, 500}, 2, 37, 301, {}, 5, true, true);
    rv::ref_case("nano fp8 key only", NANO, mkopt(true, false, false), {2100, 300, 100}, 1, 11, 302, {gpu::AttbOpts{}, wide, one}, 5, true, true);
    rv::ref_case("nano fp32 small budget", NANO, mkopt(false, false, false), {2040, 20, 700}, 0, 0, 303, {small}, 5, true, true);
    rv::ref_case("nano fp32 + q8", NANO, mkopt(false, true, true), {500, 2048, 300}, 2, 3, 304, {}, 7, true, true);
}

// Long contexts: a cache of C - M synthetic rows (70 % of the indexer keys from a pool of 61 rows: exact ties), then
// the M last rows by one attn_prefill on core B and by M attn_step (B = 1) on core A. Bit-identity between the two, and
// the CPU reference on every row of the batch.
static void ref_big(bool fp8, int C, int M, u64 seed, bool cpu) {
    const int f0 = fails;
    Timer tm;
    const gpu::AttDims d = NANO;
    const int K = d.idx_topk, qc = d.qkv_cols(), ic = d.ikw_cols(), iqc = d.iq_cols(), oc = d.out_cols(), P0 = C - M;
    const gpu::AttOpts o = mkopt(fp8, fp8, true);
    Stream s = rv::make_adv(d, M, seed, 2, 5);
    Dev g(s);
    gpu::AttCore* A = gpu::attn_create(d, s.qnw, s.qnb, s.knw, s.knb, C, o);
    gpu::AttCore* B = gpu::attn_create(d, s.qnw, s.qnb, s.knw, s.knb, C, o);
    {
        const gpu::AttCacheLayout l = gpu::attn_cache_layout(A);
        std::vector<std::vector<u8>> syn(l.n_arrays);
        std::vector<const void*> src;
        Rng r(seed + 1);
        const int POOL = 61, ikx = fp8 ? 1 : 2;
        for (int x = 0; x < l.n_arrays; x++) syn[x].resize((size_t)P0 * l.stride[x] + 8);
        auto fill_row = [&](u8* row, size_t n, bool ikrow) {
            if (fp8) {
                for (size_t i = 0; i < n; i += 8) { const u64 v = r.next() & 0xF7F7F7F7F7F7F7F7ull; memcpy(row + i, &v, std::min<size_t>(8, n - i)); }
                if (ikrow) { row[n - 4] = (u8)(117 + r.below(6)); row[n - 3] = row[n - 2] = row[n - 1] = 0; }
                else for (int q = 0; q < 4; q++) row[n - 4 + q] = (u8)(116 + r.below(8));
            } else {
                for (size_t i = 0; i < n; i += 4) { const f32 v = r.gauss(); memcpy(row + i, &v, 4); }
            }
        };
        std::vector<u8> pool((size_t)POOL * l.stride[ikx]);
        for (int p = 0; p < POOL; p++) fill_row(pool.data() + (size_t)p * l.stride[ikx], l.stride[ikx], true);
        for (int x = 0; x < l.n_arrays; x++) {
            for (int j = 0; j < P0; j++) {
                u8* row = syn[x].data() + (size_t)j * l.stride[x];
                if (x == ikx && r.below(10) < 7) memcpy(row, pool.data() + (size_t)r.below(POOL) * l.stride[x], l.stride[x]);
                else fill_row(row, l.stride[x], x == ikx);
            }
            src.push_back(syn[x].data());
        }
        gpu::attn_import(A, 0, P0, src.data());
        gpu::attn_import(B, 0, P0, src.data());
    }
    gpu::dptr oA = gpu::alloc_n<f32>((size_t)M * oc), oB = gpu::alloc_n<f32>((size_t)M * oc), dsel = gpu::alloc_n<i32>((size_t)M * K), dsc = gpu::alloc_n<f32>(cpu ? (size_t)M * C : 4);
    gpu::attnb_dbg_capture_sel(dsel);
    gpu::attnb_dbg_capture_scores(cpu ? dsc : 0, C);
    gpu::AttbProfile prof;
    gpu::attnb_set_profile(&prof);                       // counts the sparse passes (timing only: same results)
    gpu::attn_prefill(B, g.qkv, g.ikw, g.iq, oB, M, P0);
    gpu::attnb_set_profile(nullptr);
    // the automatic score budget holds 32 query rows over the whole window (attnb.h), so the batch takes
    // ceil(M / 32) passes at most (more only if max_pass_rows were below 32)
    const size_t budget = gpu::attnb_score_budget(B);
    EXPECT(budget >= (size_t)128 * C);
    EXPECT(prof.passes <= (M + 31) / 32 + prof.redone_rows);
    gpu::attnb_dbg_capture_sel(0);
    gpu::attnb_dbg_capture_scores(0, 0);
    rv::Got G;
    G.K = K; G.oc = oc; G.scstride = C;
    G.o = gpu::download_vec<f32>(oB, (size_t)M * oc);
    G.sel = gpu::download_vec<i32>(dsel, (size_t)M * K);
    if (cpu) G.sc = gpu::download_vec<f32>(dsc, (size_t)M * C);
    long long step_sc = 0, step_sel = 0, step_out = 0;
    {
        std::vector<f32> sc(C);
        std::vector<i32> sl(K);
        for (int u = 0; u < M; u++) {
            gpu::attn_step(A, g.qkv + (size_t)u * qc * 4, g.ikw + (size_t)u * ic * 4, g.iq + (size_t)u * iqc * 4, oA + (size_t)u * oc * 4, 1, P0 + u);
            if (cpu) gpu::download(sc.data(), gpu::attn_dbg_scores(A), (size_t)(P0 + u + 1) * 4);
            gpu::download(sl.data(), gpu::attn_dbg_sel(A), (size_t)K * 4);
            if (cpu && memcmp(sc.data(), G.sc.data() + (size_t)u * C, (size_t)(P0 + u + 1) * 4) != 0) step_sc++;
            if (memcmp(sl.data(), G.sel.data() + (size_t)u * K, (size_t)K * 4) != 0) step_sel++;
        }
        const std::vector<f32> a = gpu::download_vec<f32>(oA, (size_t)M * oc);
        for (int u = 0; u < M; u++) if (memcmp(a.data() + (size_t)u * oc, G.o.data() + (size_t)u * oc, (size_t)oc * 4) != 0) step_out++;
    }
    rv::Cache c = rv::grab(B);
    bool step_cache;
    { const rv::Cache ca = rv::grab(A); step_cache = ca.a == c.a; }
    EXPECT(step_sc == 0); EXPECT(step_sel == 0); EXPECT(step_out == 0); EXPECT(step_cache);
    rv::Stats st;
    if (cpu) {
        const std::vector<f32> IK = rv::decode_ik(c);
        st = rv::verify(o, s, 0, P0, M, c, IK, G, 0, 1, 0, true);
        EXPECT(st.sparse == M);
    } else rv::check_appended(c, P0, M, s, 0, st);       // the appended cache rows only
    EXPECT(st.ok());
    printf("%s REF long context %d, M=%d %s%s; score budget %zu MB, %lld sparse passes (%.1f s)\n", fails == f0 ? "PASS" : "FAIL", C, M,
           fp8 ? "fp8+q8+grow" : "f32+grow", cpu ? "" : " (against attn_step only; CPU reference for the appended cache rows)", budget >> 20,
           prof.passes, tm.sec());
    if (cpu) rv::print_stats(st);
    else printf("    appended cache rows: K/V wrong %lld, indexer keys wrong %lld\n", st.kv_bad, st.ik_bad);
    printf("    vs attn_step B=1 (%d rows): rows with fp32 scores not bit-identical %s, lists %lld, outputs %lld, caches %s\n", M,
           cpu ? strf("%lld", step_sc).c_str() : "(not compared)", step_sel, step_out, step_cache ? "identical" : "DIFFER");
    fflush(stdout);
    gpu::release(oA); gpu::release(oB); gpu::release(dsel); gpu::release(dsc);
    gpu::attn_destroy(A); gpu::attn_destroy(B);
    gpu::attnb_release_scratch();
}

int main(int argc, char** argv) {
    gpu::init();
    printf("device %s, %.0f MB free\n", gpu::device_name(), gpu::mem_free() / 1048576.0);
    std::string mode = argc > 1 ? argv[1] : "--all";
    Timer t;
    if (mode == "--tiny" || mode == "--all") tiny();
    if (mode == "--nano" || mode == "--all") nano();
    if (mode == "--ref" || mode == "--reftiny" || mode == "--all") ref_tiny();
    if (mode == "--ref" || mode == "--refnano" || mode == "--all") ref_nano();
    if (mode == "--refbig" || mode == "--all") {
        ref_big(true, 262144, 36, 401, true);
        ref_big(false, 65536, 40, 402, true);
        ref_big(true, 262144, 2048, 403, false);          // the benchmark's largest case: 64 passes of 32 rows
        ref_big(false, 131072, 700, 404, false);
    }
    // beyond the default window (not in --all: several GB of host memory, about a minute of CPU reference)
    if (mode == "--refhuge") {
        ref_big(true, 1 << 20, 36, 405, true);            // the model's full window: CPU reference on every row
        ref_big(false, 1 << 19, 40, 406, true);           // fp32 caches at 524,288
        ref_big(true, 1 << 19, 300, 407, false);          // 10 passes of 32 rows against attn_step
    }
    if (mode == "--bench") {
        const std::string w = argc > 2 ? argv[2] : "both";
        if (w == "fp8" || w == "both") bench(true);
        if (w == "fp32" || w == "both") bench(false);
    }
    gpu::sync();
    printf("%.1f s\n%s (%d failures)\n", t.sec(), fails ? "ALL: FAIL" : "ALL: PASS", fails);
    return fails ? 1 : 0;
}
