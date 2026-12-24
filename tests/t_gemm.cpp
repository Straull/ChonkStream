// t_gemm — self-checking test + benchmark of src/gpu/gemm (batched kernels of the ingestion engine).
//   t_gemm.exe               correctness tests (prints ALL: PASS / exit 0)
//   t_gemm.exe --bench [reps] benchmark only: TFLOP/s per Nano shape x M x weight format x configuration, decode-once
//                            comparison, projected dense time per token of a whole layer-major pass
//   t_gemm.exe --quick       correctness without the large Nano shapes
//   t_gemm.exe --die-case N  internal: child process of the die() tests
//   t_gemm.exe --oob-case    internal: child process of the review's out-of-bounds test (operands against unmapped memory)
// Section [6] holds the adversarial review's own tests (namespace rv below): an independently written decode and
// reference, guards around every operand, launch-geometry independence, M = 65536 and the element-wise kernels at
// M = 32768 with every output checked.
// References: a plain host loop with std::fma in the order gemm.h specifies (one fp32 fma chain per output, columns
// in increasing order; packed-12 exceptions added after the chain) => the GPU must match BIT FOR BIT. The token-by-
// token kernels of linear.cpp (mv, ffn) are compared with a tolerance (fp32 summation order differs); residual /
// rmsnorm / streams_init / axpy must match their linear.cpp counterparts bit for bit.
#if __has_include("../src/gpu/gemm.h")
#include "../src/gpu/gemm.h"
#else
#include "../gpu/gemm.h"      // staged build trees (build/go/go_build.ps1): tests/ sits next to gpu/
#endif
#include <algorithm>
#include <atomic>
#include <functional>
#include <thread>
using namespace nc;
using namespace nc::gpu;

static int fails = 0;
#define EXPECT(c) do { if (!(c)) { printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); fails++; } } while (0)

struct Rng {
    u64 s;
    explicit Rng(u64 seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) { next(); next(); }
    u64 next() {
        s += 0x9E3779B97F4A7C15ull;
        u64 z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    double uni() { return (double)(next() >> 11) / 9007199254740992.0; }
    f32 sym(f32 a = 1.0f) { return (f32)((uni() * 2.0 - 1.0) * a); }
    int range(int lo, int hi) { return lo + (int)(next() % (u64)(hi - lo + 1)); }
};

template <class F> static void par_for(int n, F f) {   // f(i) for i < n, dynamic scheduling, 8 threads
    std::atomic<int> next{0};
    auto work = [&] { for (;;) { int i = next.fetch_add(1); if (i >= n) break; f(i); } };
    std::vector<std::thread> th;
    for (int t = 1; t < 8; t++) th.emplace_back(work);
    work();
    for (auto& t : th) t.join();
}

// ------------------------------------------------------------------------------------------------ host matrices
static HostMat new_mat(MatKind kind, int rows, int cols) {
    HostMat m;
    m.kind = kind; m.rows = rows; m.cols = cols;
    if (kind == MatKind::FP8) { m.w.resize((size_t)rows * cols); m.s.resize((size_t)rows * (cols / 32)); }
    else m.w.resize((size_t)rows * cols * 2);
    return m;
}
static u8 rand_code(Rng& r) { u8 v = (u8)(r.next() >> 24); if ((v & 0x7F) == 0x7F) v ^= 0x10; return v; }
static HostMat rand_fp8(int rows, int cols, u64 seed) {
    HostMat m = new_mat(MatKind::FP8, rows, cols);
    Rng r(seed);
    for (auto& c : m.w) c = rand_code(r);
    for (auto& s : m.s) s = (u8)r.range(118, 126);             // realistic-ish block scales (weights ~ 1e-2..1)
    return m;
}
// FP8 edge matrix: row classes (row % 4): 0 every code with scale bytes 0..255 cycling over the blocks; 1 subnormal
// codes only (|code| < 8) with scale bytes 0..255; 2 every code with scale bytes 0..239 (no overflow possible);
// 3 zero codes (+0 / -0) with arbitrary scale bytes.
static HostMat edge_fp8(int rows, int cols, u64 seed) {
    HostMat m = new_mat(MatKind::FP8, rows, cols);
    const int nb = cols / 32;
    Rng r(seed);
    for (int row = 0; row < rows; row++) {
        const int cls = row & 3;
        u8* w = &m.w[(size_t)row * cols];
        u8* s = &m.s[(size_t)row * nb];
        for (int c = 0; c < cols; c++) {
            if (cls == 0 || cls == 2) w[c] = (u8)((row * 37 + c) & 0xFF);
            else if (cls == 1) w[c] = (u8)(((row + c) & 7) | ((c & 8) << 4));
            else w[c] = (c & 1) ? 0x80 : 0x00;
            if ((w[c] & 0x7F) == 0x7F) w[c] ^= 0x01;
        }
        for (int j = 0; j < nb; j++) s[j] = cls == 2 ? (u8)((row * 7 + j * 13) % 240) : (u8)((row * 7 + j * 13 + r.range(0, 3)) & 0xFF);
    }
    return m;
}
static HostMat rand_bf16(int rows, int cols, u64 seed, f32 amp = 0.05f) {
    HostMat m = new_mat(MatKind::BF16, rows, cols);
    Rng r(seed);
    u16* w = (u16*)m.w.data();
    for (size_t i = 0; i < (size_t)rows * cols; i++) w[i] = f32_to_bf16(r.sym(amp));
    return m;
}
// BF16 with special values: zeros of both signs, subnormals, tiny and huge normals (no inf/NaN)
static HostMat special_bf16(int rows, int cols, u64 seed) {
    HostMat m = rand_bf16(rows, cols, seed);
    Rng r(seed + 99);
    u16* w = (u16*)m.w.data();
    for (size_t i = 0; i < (size_t)rows * cols; i++) {
        const int k = r.range(0, 15);
        if (k == 0) w[i] = 0x0000;
        else if (k == 1) w[i] = 0x8000;
        else if (k == 2) w[i] = (u16)(r.range(1, 0x7F) | ((r.next() & 1) << 15));          // subnormal
        else if (k == 3) w[i] = (u16)((r.range(1, 20) << 7) | r.range(0, 127));              // tiny normal
        else if (k == 4) w[i] = (u16)((r.range(140, 160) << 7) | r.range(0, 127) | ((r.next() & 1) << 15));   // ~2^13..2^33
    }
    return m;
}
// BF16 matrix that packs to p12 WITH exceptions: zeros, subnormals and out-of-window values in some rows
static HostMat p12_bf16(int rows, int cols, u64 seed) {
    HostMat m = rand_bf16(rows, cols, seed);
    Rng r(seed + 7);
    u16* w = (u16*)m.w.data();
    for (int row = 0; row < rows; row++) {
        if (row % 3 == 1) continue;                                  // some rows without exceptions
        const int n = r.range(1, 5);
        for (int k = 0; k < n; k++) {
            const int c = r.range(0, cols - 1);
            const int t = r.range(0, 3);
            u16 v = t == 0 ? 0x0000 : t == 1 ? (u16)r.range(1, 0x7F) : t == 2 ? (u16)(0x0080 | r.range(0, 127)) /*2^-126*/
                                                                    : (u16)(0x2000 | r.range(0, 127));      /*2^-63*/
            if (r.next() & 1) v |= 0x8000;
            w[(size_t)row * cols + c] = v;
        }
    }
    return m;
}
// [mat-vec order] packed-12 exceptions that MATTER. p12_bf16's exceptions are zeros and values
// below 2^-63: no sum of O(1) terms can see them, so a GEMM_MV kernel that added the exceptions in the WRONG ORDER
// passed section [7] (mutant "rexrev", build\go\gor_mutants.ps1). Here 2..6 weights of three rows out of four are
// 2^15..2^17 times the others, i.e. far above their block's 15-binade window: the packer makes THEM the exceptions,
// the first two in the same block, so the result depends on where the exception terms enter the sum and in which
// order. Rows with row % 4 == 3 keep small sums (the chain / tree order stays visible there).
static HostMat p12_bf16_sig(int rows, int cols, u64 seed) {
    HostMat m = rand_bf16(rows, cols, seed);
    Rng r(seed + 13);
    u16* w = (u16*)m.w.data();
    for (int row = 0; row < rows; row++) {
        if (row % 4 == 3) continue;
        const int n = r.range(2, 6), c0 = r.range(0, cols - 1);
        for (int k = 0; k < n; k++) {
            const int c = k == 0 ? c0 : k == 1 ? (c0 ^ 1) : r.range(0, cols - 1);
            const f32 mag = (0.5f + 0.5f * (f32)r.range(0, 1000) / 1000.0f) * (f32)(1 << r.range(11, 13));
            w[(size_t)row * cols + c] = f32_to_bf16((r.next() & 1) ? -mag : mag);
        }
    }
    return m;
}

// effective weight, computed EXACTLY as gemm.h specifies
static f32 sc1(u32 s) { return bits_f32(((s >> 1) + 64u) << 23); }
static f32 sc2(u32 s) { return bits_f32(((s - (s >> 1)) + 63u) << 23); }
static f32 weff(const HostMat& m, int r, int c) {
    if (m.kind == MatKind::BF16) return bf16_to_f32(((const u16*)m.w.data())[(size_t)r * m.cols + c]);
    const u32 s = m.s[(size_t)r * (m.cols / 32) + c / 32];
    return (e4m3_to_f32(m.w[(size_t)r * m.cols + c]) * sc1(s)) * sc2(s);
}
// packed-12 regular weight? (exponent field 1..254 inside the block window chosen by the packer). Decide from the
// packed host copy (p12_pack) so that the test follows the packer exactly.
struct P12Ref { std::vector<u8> isx; };   // 1 = exception
static P12Ref p12_ref(const HostMat& h) {
    P12Host p = p12_pack(h);
    P12Ref r;
    r.isx.assign((size_t)h.rows * h.cols, 0);
    for (int row = 0; row < h.rows; row++)
        for (u32 e = p.rowptr[row]; e < p.rowptr[row + 1]; e++) r.isx[(size_t)row * h.cols + (p.ent[e] >> 16)] = 1;
    return r;
}

// Y[m][n] (m in rows_to_check) = fma chain over k; p12 != 0: exceptions zeroed in the chain, added after it.
static std::vector<f32> wT(const HostMat& W, const P12Ref* p12) {     // W_eff transposed [K][N]
    std::vector<f32> t((size_t)W.cols * W.rows);
    par_for(W.rows, [&](int n) {
        for (int k = 0; k < W.cols; k++) t[(size_t)k * W.rows + n] = (p12 && p12->isx[(size_t)n * W.cols + k]) ? 0.0f : weff(W, n, k);
    });
    return t;
}
static void ref_rows(const HostMat& W, const std::vector<f32>& WT, const P12Ref* p12, const f32* X, int ldx,
                     const std::vector<int>& ms, std::vector<f32>& Y /* [ms.size()][N] */) {
    const int N = W.rows, K = W.cols;
    Y.assign(ms.size() * (size_t)N, 0.0f);
    par_for((int)ms.size(), [&](int i) {
        f32* acc = &Y[(size_t)i * N];
        const f32* x = X + (size_t)ms[i] * ldx;
        for (int k = 0; k < K; k++) {
            const f32 xk = x[k];
            const f32* w = &WT[(size_t)k * N];
            for (int n = 0; n < N; n++) acc[n] = std::fma(xk, w[n], acc[n]);
        }
        if (p12)
            for (int n = 0; n < N; n++)
                for (int k = 0; k < K; k++)
                    if (p12->isx[(size_t)n * K + k]) acc[n] = std::fma(weff(W, n, k), x[k], acc[n]);
    });
}

static bool same_bits(f32 a, f32 b) { return f32_bits(a) == f32_bits(b) || (a != a && b != b); }
// counts mismatches; prints the first few
static long long cmp_exact(const char* what, const f32* got, const f32* want, size_t n, int print = 3) {
    long long bad = 0;
    for (size_t i = 0; i < n; i++)
        if (!same_bits(got[i], want[i])) {
            if (bad < print) printf("  %s: [%zu] got %.9g (0x%08x) want %.9g (0x%08x)\n", what, i, got[i], f32_bits(got[i]), want[i], f32_bits(want[i]));
            bad++;
        }
    return bad;
}

static std::vector<f32> rand_vec(size_t n, u64 seed, f32 amp = 1.0f) {
    Rng r(seed);
    std::vector<f32> v(n);
    for (auto& x : v) x = r.sym(amp);
    return v;
}
static std::vector<int> pick_rows(int M, int max_rows) {
    std::vector<int> ms;
    if (M <= max_rows) { for (int i = 0; i < M; i++) ms.push_back(i); return ms; }
    for (int i = 0; i < max_rows; i++) ms.push_back((int)((long long)i * (M - 1) / (max_rows - 1)));
    ms.push_back(1); ms.push_back(M - 2);
    std::sort(ms.begin(), ms.end());
    ms.erase(std::unique(ms.begin(), ms.end()), ms.end());
    return ms;
}

// ------------------------------------------------------------------------------------------------ GEMM exactness
// One matrix, several M, every configuration x BK: GPU == host chain bit for bit (only the checked rows).
static void check_gemm(const char* name, const HostMat& H, const std::vector<int>& Ms, int max_check_rows, bool all_cfgs, bool p12 = false) {
    if (p12) { linear_set_pack12(true); linear_tune.p12_min_weights = 0; linear_tune.p12_max_exc = 1.0; }
    Mat W = mat_upload(H);
    if (p12) { linear_set_pack12(false); linear_tune.p12_min_weights = -1; linear_tune.p12_max_exc = 1.0 / 64; }
    if (p12 && !mat_is_p12(W)) { printf("FAIL %s: matrix not packed\n", name); fails++; mat_release(W); return; }
    P12Ref pr;
    if (p12) pr = p12_ref(H);
    const std::vector<f32> WT = wT(H, p12 ? &pr : nullptr);
    const int N = H.rows, K = H.cols;
    for (int M : Ms) {
        const std::vector<f32> X = rand_vec((size_t)M * K, 1000 + M * 7 + N);
        const dptr dX = upload_new(X), dY = alloc((size_t)M * N * 4);
        const std::vector<int> ms = pick_rows(M, max_check_rows);
        std::vector<f32> ref;
        ref_rows(H, WT, p12 ? &pr : nullptr, X.data(), K, ms, ref);
        std::vector<std::pair<int, int>> cfgs = {{-1, 0}};
        if (all_cfgs) for (int c = 0; c < 4; c++) for (int bk : {8, 16}) cfgs.push_back({c, bk});
        for (auto [c, bk] : cfgs) {
            gemm_tune.config = c; gemm_tune.bk = bk;
            fill8(dY, 0xFF, (size_t)M * N * 4);            // NaN sentinel: every output must be written
            gemm(W, dX, dY, M);
            std::vector<f32> Y = download_vec<f32>(dY, (size_t)M * N);
            std::vector<f32> got(ms.size() * (size_t)N);
            for (size_t i = 0; i < ms.size(); i++) memcpy(&got[i * N], &Y[(size_t)ms[i] * N], (size_t)N * 4);
            const long long bad = cmp_exact(name, got.data(), ref.data(), got.size());
            long long nan_left = 0;          // rows not compared: must at least be written (sentinel 0xFFFFFFFF is a NaN)
            for (size_t i = 0; i < Y.size(); i++) nan_left += f32_bits(Y[i]) == 0xFFFFFFFFu;
            if (bad || nan_left) {
                printf("FAIL gemm %s N=%d K=%d M=%d config %d bk %d: %lld of %zu outputs differ, %lld unwritten\n", name, N, K, M, c, bk, bad, got.size(), nan_left);
                fails++;
            }
        }
        gemm_tune.config = -1; gemm_tune.bk = 0;
        release(dX); release(dY);
    }
    mat_release(W);
    printf("  gemm %-12s %5d x %-5d M in {", name, N, K);
    for (int M : Ms) printf(" %d", M);
    printf(" }%s: checked\n", all_cfgs ? " (all configs x BK)" : "");
}

// ------------------------------------------------------------------------------------------------ GEMM vs mv / ffn
static void check_vs_mv(const char* name, const HostMat& H, int M) {
    Mat W = mat_upload(H);
    const int N = H.rows, K = H.cols;
    const std::vector<f32> X = rand_vec((size_t)M * K, 77 + N);
    const dptr dX = upload_new(X), dY = alloc((size_t)M * N * 4), dYm = alloc((size_t)M * N * 4);
    gemm(W, dX, dY, M);
    for (int m = 0; m < M; m += 4) { const int B = std::min(4, M - m); mv(W, dX + (size_t)m * K * 4, dYm + (size_t)m * N * 4, B); }
    const std::vector<f32> Y = download_vec<f32>(dY, (size_t)M * N), Ym = download_vec<f32>(dYm, (size_t)M * N);
    double worst = 0;
    long long bad = 0, skipped = 0;
    std::vector<char> ovf(N, 0);     // rows holding a weight |W| >= 2^128 (FP8 scale >= 240): not representable in fp32
    for (int n = 0; n < N; n++)
        for (int k = 0; k < K; k++) if (std::isinf(weff(H, n, k))) ovf[n] = 1;
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            double sa = 0;
            for (int k = 0; k < K; k++) sa += std::fabs((double)weff(H, n, k) * X[(size_t)m * K + k]);
            if (ovf[n] || !(sa < 3.0e38)) { skipped++; continue; }
            const double d = std::fabs((double)Y[(size_t)m * N + n] - Ym[(size_t)m * N + n]);
            const double rel = sa > 0 ? d / sa : d;
            worst = std::max(worst, rel);
            if (!(rel <= 64 * 1.2e-7)) bad++;
        }
    printf("  vs mv  %-12s %5d x %-5d M=%d: max |gemm - mv| / sum|w x| = %.3g (bound %.3g)%s\n", name, N, K, M, worst, 64 * 1.2e-7,
           skipped ? strf(", %lld outputs skipped (weights beyond fp32 range)", skipped).c_str() : "");
    if (bad) { printf("FAIL vs mv %s: %lld outputs beyond the bound\n", name, bad); fails++; }
    release(dX); release(dY); release(dYm);
    mat_release(W);
}

static void check_ffn(const char* name, const HostMat& H1, const HostMat& H2, int M, f32 clamp) {
    Mat W1 = mat_upload(H1), W2 = mat_upload(H2);
    const int D = H1.cols, F = H1.rows, O = H2.rows;
    const std::vector<f32> X = rand_vec((size_t)M * D, 5 + M, 2.0f);
    const dptr dX = upload_new(X), dT = alloc((size_t)M * F * 4), dY = alloc((size_t)M * O * 4);
    const dptr dT0 = alloc((size_t)M * F * 4), dTm = alloc((size_t)M * F * 4), dYm = alloc((size_t)M * O * 4);
    ffn_batch(W1, W2, dX, dT, dY, M, clamp);
    // 1) tmp == act(gemm(W1)) with linear's act kernel, bit for bit
    gemm(W1, dX, dT0, M);
    act(dT0, M * F, clamp);
    const std::vector<f32> T = download_vec<f32>(dT, (size_t)M * F), T0 = download_vec<f32>(dT0, (size_t)M * F);
    long long b1 = cmp_exact("ffn tmp", T.data(), T0.data(), T.size());
    // 2) Y == host chain of W2 on the device tmp, bit for bit
    const std::vector<f32> WT2 = wT(H2, nullptr);
    std::vector<int> ms(M);
    for (int i = 0; i < M; i++) ms[i] = i;
    std::vector<f32> ref;
    ref_rows(H2, WT2, nullptr, T.data(), F, ms, ref);
    const std::vector<f32> Y = download_vec<f32>(dY, (size_t)M * O);
    long long b2 = cmp_exact("ffn out", Y.data(), ref.data(), Y.size());
    // 3) against linear's ffn token by token (tolerance: the hidden activations differ by reordering noise)
    for (int m = 0; m < M; m += 4) {
        const int B = std::min(4, M - m);
        ffn(W1, W2, dX + (size_t)m * D * 4, dTm + (size_t)m * F * 4, dYm + (size_t)m * O * 4, B, clamp);
    }
    const std::vector<f32> Ym = download_vec<f32>(dYm, (size_t)M * O), Tm = download_vec<f32>(dTm, (size_t)M * F);
    double worst = 0;
    for (int m = 0; m < M; m++)
        for (int o = 0; o < O; o++) {
            double sa = 0;
            for (int f = 0; f < F; f++) sa += std::fabs((double)weff(H2, o, f) * Tm[(size_t)m * F + f]);
            const double d = std::fabs((double)Y[(size_t)m * O + o] - Ym[(size_t)m * O + o]);
            worst = std::max(worst, sa > 0 ? d / sa : d);
        }
    printf("  ffn_batch %-9s %d -> %d -> %d M=%d: tmp exact %s, out exact %s, max |batch - ffn| / sum|w h| = %.3g\n", name, D, F, O, M,
           b1 ? "NO" : "yes", b2 ? "NO" : "yes", worst);
    if (b1 || b2 || !(worst < 1e-5)) { printf("FAIL ffn_batch %s\n", name); fails++; }
    for (dptr p : {dX, dT, dY, dT0, dTm, dYm}) release(p);
    mat_release(W1); mat_release(W2);
}

// ACCUM / ACT / strides / decode-once
static void check_flags_strides(const HostMat& H, int M) {
    Mat W = mat_upload(H);
    const int N = H.rows, K = H.cols, ldx = K + 36, ldy = N + 5;
    const f32 clamp = 3.0f;
    const std::vector<f32> X = rand_vec((size_t)M * ldx, 91, 1.5f);
    const std::vector<f32> Y0 = rand_vec((size_t)M * ldy, 92, 4.0f);
    const dptr dX = upload_new(X), dY = upload_new(Y0), dP = alloc((size_t)M * N * 4);
    // plain contiguous result P (verified elsewhere), then Y = act(Y0 + X W^T) with strides
    std::vector<f32> Xc((size_t)M * K);
    for (int m = 0; m < M; m++) memcpy(&Xc[(size_t)m * K], &X[(size_t)m * ldx], (size_t)K * 4);
    const dptr dXc = upload_new(Xc);
    gemm(W, dXc, dP, M);
    gemm_ex(W, dX, ldx, dY, ldy, M, GEMM_ACCUM | GEMM_ACT, clamp);
    // expected: act(Y0 + P) using linear's act on the device
    std::vector<f32> P = download_vec<f32>(dP, (size_t)M * N);
    std::vector<f32> E((size_t)M * N);
    for (size_t i = 0; i < E.size(); i++) E[i] = Y0[(i / N) * ldy + i % N] + P[i];
    const dptr dE = upload_new(E);
    act(dE, M * N, clamp);
    E = download_vec<f32>(dE, (size_t)M * N);
    const std::vector<f32> Y = download_vec<f32>(dY, (size_t)M * ldy);
    long long bad = 0, pad = 0;
    for (int m = 0; m < M; m++) {
        bad += cmp_exact("accum+act", &Y[(size_t)m * ldy], &E[(size_t)m * N], N, bad ? 0 : 3);
        for (int n = N; n < ldy; n++) pad += !same_bits(Y[(size_t)m * ldy + n], Y0[(size_t)m * ldy + n]);
    }
    // ACT alone on the strided output
    gemm_ex(W, dX, ldx, dY, ldy, M, GEMM_ACT, clamp);
    act(dP, M * N, clamp);
    const std::vector<f32> Y2 = download_vec<f32>(dY, (size_t)M * ldy), A = download_vec<f32>(dP, (size_t)M * N);
    long long bad2 = 0;
    for (int m = 0; m < M; m++) bad2 += cmp_exact("act", &Y2[(size_t)m * ldy], &A[(size_t)m * N], N, bad2 ? 0 : 3);
    printf("  flags/strides %s %d x %d M=%d ldx=%d ldy=%d: ACCUM|ACT %lld bad, ACT %lld bad, padding touched %lld\n",
           H.kind == MatKind::FP8 ? "FP8" : "BF16", N, K, M, ldx, ldy, bad, bad2, pad);
    if (bad || bad2 || pad) { printf("FAIL flags/strides\n"); fails++; }
    for (dptr p : {dX, dY, dP, dXc, dE}) release(p);
    mat_release(W);
}

static void check_decode_once(const char* name, const HostMat& H, int M, bool p12) {
    if (p12) { linear_set_pack12(true); linear_tune.p12_min_weights = 0; linear_tune.p12_max_exc = 1.0; }
    Mat W = mat_upload(H);
    if (p12) { linear_set_pack12(false); linear_tune.p12_min_weights = -1; linear_tune.p12_max_exc = 1.0 / 64; }
    const int N = H.rows, K = H.cols;
    const dptr dD = alloc(mat_f32_bytes(W));
    const MatF32 F = mat_decode_f32(W, dD);
    const std::vector<f32> D = download_vec<f32>(dD, (size_t)N * K);
    std::vector<f32> E((size_t)N * K);
    for (int n = 0; n < N; n++) for (int k = 0; k < K; k++) E[(size_t)n * K + k] = weff(H, n, k);
    const long long b1 = cmp_exact("decode", D.data(), E.data(), D.size());
    // gemm on the decoded matrix == gemm on the original (for p12: == gemm on the plain BF16 upload)
    Mat Wp = p12 ? mat_upload(H) : W;
    const std::vector<f32> X = rand_vec((size_t)M * K, 4242);
    const dptr dX = upload_new(X), dY1 = alloc((size_t)M * N * 4), dY2 = alloc((size_t)M * N * 4);
    gemm(Wp, dX, dY1, M);
    gemm_f32(F, dX, K, dY2, N, M);
    const std::vector<f32> Y1 = download_vec<f32>(dY1, (size_t)M * N), Y2 = download_vec<f32>(dY2, (size_t)M * N);
    const long long b2 = cmp_exact("gemm_f32", Y2.data(), Y1.data(), Y1.size());
    printf("  decode-once %-10s %d x %d: decode %s, gemm_f32 == gemm %s\n", name, N, K, b1 ? "WRONG" : "exact", b2 ? "NO" : "bit-identical");
    if (b1 || b2) { printf("FAIL decode-once %s\n", name); fails++; }
    if (p12) mat_release(Wp);
    for (dptr p : {dD, dX, dY1, dY2}) release(p);
    mat_release(W);
}

// Splitting over M (kernel-duration rule): a product forced into many launches == the same product in one launch,
// bit for bit, with ACCUM|ACT and strides; launch count as specified.
static void check_split(const HostMat& H, int M) {
    Mat W = mat_upload(H);
    const int N = H.rows, K = H.cols, ldx = K + 4, ldy = N + 3;
    const std::vector<f32> X = rand_vec((size_t)M * ldx, 191), Y0 = rand_vec((size_t)M * ldy, 192, 2.0f);
    const dptr dX = upload_new(X), dA = upload_new(Y0), dB = upload_new(Y0);
    const double save = gemm_tune.max_launch_flop;
    gemm_tune.max_launch_flop = 1e300;
    long long l0 = gemm_launch_count();
    gemm_ex(W, dX, ldx, dA, ldy, M, GEMM_ACCUM | GEMM_ACT, 2.0f);
    const long long one = gemm_launch_count() - l0;
    gemm_tune.max_launch_flop = 2.0 * N * K * 300;           // 300 rows -> chunks of 256 rows
    l0 = gemm_launch_count();
    gemm_ex(W, dX, ldx, dB, ldy, M, GEMM_ACCUM | GEMM_ACT, 2.0f);
    const long long many = gemm_launch_count() - l0;
    gemm_tune.max_launch_flop = save;
    const std::vector<f32> A = download_vec<f32>(dA, (size_t)M * ldy), B = download_vec<f32>(dB, (size_t)M * ldy);
    const long long bad = cmp_exact("split", B.data(), A.data(), A.size());
    const long long want = (M + 255) / 256;
    printf("  split over M %s %d x %d M=%d: %lld launch -> %lld launches (expected %lld), %lld differences\n",
           H.kind == MatKind::FP8 ? "FP8" : "BF16", N, K, M, one, many, want, bad);
    if (bad || one != 1 || many != want) { printf("FAIL split\n"); fails++; }
    for (dptr p : {dX, dA, dB}) release(p);
    mat_release(W);
}

// The largest M the ingestion engine may pass (65536 rows) on a Nano shape with the DEFAULT split: sampled rows ==
// host chain, every launch timed (must stay far below the ~200 ms rule).
static void check_huge_m(const HostMat& H, int M) {
    const int N = H.rows, K = H.cols;
    const size_t need = ((size_t)M * (K + N) + (size_t)N * K) * 4 + ((size_t)1 << 30);
    if (mem_free() < need) { printf("  huge M: SKIPPED (%zu MB free, %zu MB needed incl. 1 GB for the desktop)\n", mem_free() >> 20, need >> 20); return; }
    Mat W = mat_upload(H);
    const std::vector<int> ms = pick_rows(M, 12);
    std::vector<f32> Xs((size_t)M * K);
    {
        Rng r(555);
        for (auto& v : Xs) v = r.sym(1.0f);
    }
    const dptr dX = upload_new(Xs), dY = alloc((size_t)M * N * 4);
    const std::vector<f32> WT = wT(H, nullptr);
    std::vector<f32> ref;
    ref_rows(H, WT, nullptr, Xs.data(), K, ms, ref);
    Xs = std::vector<f32>();
    fill8(dY, 0xFF, (size_t)M * N * 4);
    const long long l0 = gemm_launch_count();
    Event a = event_create(false, true), b = event_create(false, true);
    record(a);
    gemm(W, dX, dY, M);
    record(b);
    event_wait(b);
    const double ms_total = event_ms(a, b);
    const long long nl = gemm_launch_count() - l0;
    event_destroy(a); event_destroy(b);
    long long bad = 0, unwritten = 0;
    std::vector<f32> row(N);
    for (size_t i = 0; i < ms.size(); i++) {
        download(row.data(), dY + (size_t)ms[i] * N * 4, (size_t)N * 4);
        bad += cmp_exact("huge M", row.data(), &ref[i * N], N);
    }
    {   // every output written: scan the last rows (the last launch) and a middle block for the NaN sentinel
        std::vector<f32> tail((size_t)1000 * N);
        download(tail.data(), dY + (size_t)(M - 1000) * N * 4, tail.size() * 4);
        for (f32 v : tail) unwritten += f32_bits(v) == 0xFFFFFFFFu;
    }
    printf("  huge M %s %d x %d M=%d: %lld launches, %.1f ms total (%.1f ms per launch, %.2f TFLOP/s), %lld differences on %zu sampled rows, %lld unwritten\n",
           H.kind == MatKind::FP8 ? "FP8" : "BF16", N, K, M, nl, ms_total, ms_total / nl, 2.0 * M * N * K / ms_total * 1e-9, bad, ms.size(), unwritten);
    if (bad || unwritten || nl < 2 || ms_total / nl > 100.0) { printf("FAIL huge M\n"); fails++; }
    release(dX); release(dY);
    mat_release(W);
}

// ------------------------------------------------------------------------------------------------ element-wise
static void check_residual(int M, int H) {
    const f32 eps = 1e-5f;
    const std::vector<f32> S0 = rand_vec((size_t)M * 3 * H, 11 + H, 3.0f), U = rand_vec((size_t)M * H, 12 + H), U2 = rand_vec((size_t)M * H, 13 + H);
    const std::vector<f32> G1 = rand_vec(H, 14 + H, 2.0f), G2 = rand_vec(H, 15 + H, 2.0f);
    const dptr dSa = upload_new(S0), dSb = upload_new(S0), dU = upload_new(U), dU2 = upload_new(U2), dG1 = upload_new(G1), dG2 = upload_new(G2);
    const dptr o[4] = {alloc((size_t)M * H * 4), alloc((size_t)M * H * 4), alloc((size_t)M * H * 4), alloc((size_t)M * H * 4)};
    const f32 w[3] = {0.7f, 1.3f, 0.2f}, rho[3] = {0.99f, 0.5f, 1.0f};
    long long bad = 0;
    int variants = 0;
    for (int nu = 0; nu <= 2; nu++)
        for (int nr = 0; nr <= 2; nr++)
            for (int gains = 0; gains <= 1; gains++) {
                if (nu == 0 && nr == 0) continue;
                variants++;
                Read ra[2] = {{{0.3f, -1.1f, 0.8f}, gains ? dG1 : 0, o[0]}, {{1.0f, 0.25f, -0.5f}, gains ? dG2 : 0, o[1]}};
                Read rb[2] = {{{0.3f, -1.1f, 0.8f}, gains ? dG1 : 0, o[2]}, {{1.0f, 0.25f, -0.5f}, gains ? dG2 : 0, o[3]}};
                const dptr u = nu >= 1 ? dU : 0, u2 = nu >= 2 ? dU2 : 0;
                residual_batch(dSa, M, H, u, u2, w, rho, ra, nr, eps);
                for (int m = 0; m < M; m += 4) {
                    const int B = std::min(4, M - m);
                    const size_t off = (size_t)m * H * 4;
                    Read r2[2] = {rb[0], rb[1]};
                    r2[0].out += off; r2[1].out += off;
                    residual(dSb + 3 * off, B, H, u ? u + off : 0, u2 ? u2 + off : 0, w, rho, r2, nr, eps);
                }
                const std::vector<f32> Sa = download_vec<f32>(dSa, (size_t)M * 3 * H), Sb = download_vec<f32>(dSb, (size_t)M * 3 * H);
                bad += cmp_exact("resid S", Sa.data(), Sb.data(), Sa.size());
                for (int i = 0; i < nr; i++) {
                    const std::vector<f32> A = download_vec<f32>(o[i], (size_t)M * H), B = download_vec<f32>(o[2 + i], (size_t)M * H);
                    bad += cmp_exact("resid read", A.data(), B.data(), A.size());
                }
            }
    printf("  residual_batch M=%d H=%d: %d variants vs residual (4 rows per call): %lld differences\n", M, H, variants, bad);
    if (bad) { printf("FAIL residual_batch M=%d H=%d\n", M, H); fails++; }
    for (dptr p : {dSa, dSb, dU, dU2, dG1, dG2, o[0], o[1], o[2], o[3]}) release(p);
}

static void check_small_elt(int M, int H) {
    const std::vector<f32> X = rand_vec((size_t)M * H, 21 + H, 5.0f), G = rand_vec(H, 22 + H), Z = rand_vec((size_t)M * H, 23 + H);
    const dptr dX = upload_new(X), dG = upload_new(G), dZ = upload_new(Z);
    const dptr y1 = alloc((size_t)M * H * 4), y2 = alloc((size_t)M * H * 4);
    long long bad = 0;
    for (int g = 0; g <= 1; g++) {
        rmsnorm_batch(dX, g ? dG : 0, y1, M, H, 1e-6f);
        for (int m = 0; m < M; m += 4) rmsnorm(dX + (size_t)m * H * 4, g ? dG : 0, y2 + (size_t)m * H * 4, std::min(4, M - m), H, 1e-6f);
        const std::vector<f32> a = download_vec<f32>(y1, (size_t)M * H), b = download_vec<f32>(y2, (size_t)M * H);
        bad += cmp_exact("rmsnorm", a.data(), b.data(), a.size());
    }
    // in place
    copy(y1, dX, (size_t)M * H * 4);
    rmsnorm_batch(y1, dG, y1, M, H, 1e-6f);
    rmsnorm_batch(dX, dG, y2, M, H, 1e-6f);
    {
        const std::vector<f32> a = download_vec<f32>(y1, (size_t)M * H), b = download_vec<f32>(y2, (size_t)M * H);
        bad += cmp_exact("rmsnorm in place", a.data(), b.data(), a.size());
    }
    // axpy
    axpy_batch(dX, dZ, y1, (size_t)M * H);
    axpy2(dX, dZ, y2, M * H);
    {
        const std::vector<f32> a = download_vec<f32>(y1, (size_t)M * H), b = download_vec<f32>(y2, (size_t)M * H);
        bad += cmp_exact("axpy", a.data(), b.data(), a.size());
    }
    // streams init
    const dptr S1 = alloc((size_t)M * 3 * H * 4), S2 = alloc((size_t)M * 3 * H * 4);
    streams_init_batch(S1, dX, M, H);
    for (int m = 0; m < M; m += 4) streams_init(S2 + (size_t)m * 3 * H * 4, dX + (size_t)m * H * 4, std::min(4, M - m), H);
    {
        const std::vector<f32> a = download_vec<f32>(S1, (size_t)M * 3 * H), b = download_vec<f32>(S2, (size_t)M * 3 * H);
        bad += cmp_exact("streams_init", a.data(), b.data(), a.size());
    }
    // gather / scatter (host reference)
    Rng r(31 + M);
    const int k = std::max(1, M / 3);
    std::vector<int> perm(M);
    for (int i = 0; i < M; i++) perm[i] = i;
    for (int i = M - 1; i > 0; i--) std::swap(perm[i], perm[r.range(0, i)]);
    std::vector<int> idx(perm.begin(), perm.begin() + k);
    std::vector<f32> wts = rand_vec(k, 32);
    const int ld = H + 3;
    const dptr dI = upload_new(idx), dW = upload_new(wts), dg = alloc((size_t)k * ld * 4);
    gather_rows(dX, H, dI, k, dg, ld, H);
    const std::vector<f32> gg = download_vec<f32>(dg, (size_t)k * ld);
    long long bg = 0;
    for (int i = 0; i < k; i++) bg += cmp_exact("gather", &gg[(size_t)i * ld], &X[(size_t)idx[i] * H], H, 0);
    copy(y1, dZ, (size_t)M * H * 4);
    scatter_rows(dg, ld, dI, dW, k, y1, H, H, true);
    copy(y2, dZ, (size_t)M * H * 4);
    scatter_rows(dg, ld, dI, 0, k, y2, H, H, false);
    const std::vector<f32> s1 = download_vec<f32>(y1, (size_t)M * H), s2 = download_vec<f32>(y2, (size_t)M * H);
    std::vector<f32> e1 = Z, e2 = Z;
    for (int i = 0; i < k; i++)
        for (int c = 0; c < H; c++) {
            e1[(size_t)idx[i] * H + c] = std::fma(wts[i], gg[(size_t)i * ld + c], Z[(size_t)idx[i] * H + c]);
            e2[(size_t)idx[i] * H + c] = 1.0f * gg[(size_t)i * ld + c];
        }
    bg += cmp_exact("scatter acc", s1.data(), e1.data(), e1.size());
    bg += cmp_exact("scatter", s2.data(), e2.data(), e2.size());
    printf("  element-wise M=%d H=%d: rmsnorm/axpy/streams_init vs linear %lld differences, gather/scatter vs host %lld\n", M, H, bad, bg);
    if (bad || bg) { printf("FAIL element-wise M=%d H=%d\n", M, H); fails++; }
    for (dptr p : {dX, dG, dZ, y1, y2, S1, S2, dI, dW, dg}) release(p);
}

// ------------------------------------------------------------------------------------------------ die() paths
static int die_case(int n) {
    init();
    HostMat h = rand_bf16(64, 64, 1);
    Mat W;
    if (n == 1) {   // packed-12 row-prefix view
        linear_set_pack12(true); linear_tune.p12_min_weights = 0; linear_tune.p12_max_exc = 1.0;
        W = mat_upload(p12_bf16(64, 64, 5));
        Mat v = W; v.rows = 32;
        const dptr x = alloc(64 * 4 * 4), y = alloc(64 * 4 * 4);
        gemm(v, x, y, 4);
        sync();
        return 0;
    }
    if (n == 7) {   // review: a whole packed matrix verified and released, a LARGER one uploaded at the same addresses:
                    // a row-prefix view of the new one must not pass on the old verdict (exit 3: addresses not reused)
        linear_set_pack12(true); linear_tune.p12_min_weights = 0; linear_tune.p12_max_exc = 1.0;
        Mat A = mat_upload(p12_bf16(32, 64, 5));
        const dptr x = alloc(64 * 4 * 4), y = alloc(64 * 4 * 4);
        fill8(x, 0, 64 * 4 * 4);
        gemm(A, x, y, 4);
        sync();
        const dptr aw = A.w, as = A.s;
        mat_release(A);
        Mat B = mat_upload(p12_bf16(64, 64, 6));
        if (B.w != aw || B.s != as) return 3;
        Mat v = B; v.rows = 32;
        gemm(v, x, y, 4);
        sync();
        return 0;
    }
    W = mat_upload(h);
    const dptr x = alloc(1 << 16), y = alloc(1 << 16);
    switch (n) {
        case 2: gemm(W, x + 4, y, 4); break;                                   // X misaligned
        case 3: gemm(W, x, x + 64 * 4, 4); break;                              // Y overlaps X
        case 4: gemm_ex(W, x, 64, y, 64, 4, GEMM_ACT, 0.0f); break;            // ACT without clamp
        case 5: gemm_ex(W, x, 60, y, 64, 4); break;                            // ldx < cols
        case 6: gemm(W, x, y, 0); break;                                       // M = 0
        default: return 0;
    }
    sync();
    return 0;
}
static void check_die_paths(const char* exe) {
    int ok = 0, untestable = 0;
    for (int n = 1; n <= 7; n++) {
        const std::string cmd = strf("\"\"%s\" --die-case %d >nul 2>nul\"", exe, n);
        const int rc = system(cmd.c_str());
        if (rc == 1) ok++;
        else if (n == 7 && rc == 3) untestable++;
        else { printf("FAIL die case %d: exit code %d (expected 1)\n", n, rc); fails++; }
    }
    printf("  die() paths: %d / %d died as expected%s\n", ok, 7 - untestable,
           untestable ? " (case 7, stale packed-12 verdict, not testable in this run: the allocator did not reuse the addresses)" : "");
}

// ------------------------------------------------------------------------------------------------ benchmark
// per_pass: matrices of this shape in the 40 blocks. p12: uploaded as packed-12 (linear.h). pp12: matrices of this row
// in a pass of an engine running with NC_PACK12 (BF16 matrices of >= 2^20 weights are then packed).
struct Shape { const char* name; int rows, cols; MatKind kind; int per_pass; bool p12; int pp12; };
// median over reps of one call each, synchronised after every call (never more than one product queued: the
// kernel-duration / display rule), the first call (compiles, warms L2) not counted
static double time_ms(int reps, const std::function<void()>& f) {
    Event a = event_create(false, true), b = event_create(false, true);
    f(); sync();
    std::vector<double> t;
    for (int i = 0; i < reps; i++) {
        record(a);
        f();
        record(b);
        event_wait(b);
        t.push_back(event_ms(a, b));
    }
    event_destroy(a); event_destroy(b);
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}
static const char* g_only = nullptr;   // --only <substring>: benchmark only the shapes whose name contains it
// register cap sweep: config x min_blocks -> registers, occupancy, TFLOP/s (M = 2048)
static void bench_minb(int reps) {
    const Shape shapes[] = {{"gdp wqkvg", 18432, 3072, MatKind::BF16, 32}, {"ffn w2", 3072, 12288, MatKind::FP8, 4},
                            {"shared w1", 4096, 3072, MatKind::FP8, 28}, {"moe gate_down", 1280, 3072, MatKind::BF16, 28}};
    const int M = 2048;
    const dptr dX = alloc((size_t)M * 12288 * 4), dY = alloc((size_t)M * 18432 * 4);
    upload(dX, rand_vec((size_t)M * 12288, 1).data(), (size_t)M * 12288 * 4);
    for (const Shape& s : shapes) {
        HostMat h = s.kind == MatKind::FP8 ? rand_fp8(s.rows, s.cols, 3) : rand_bf16(s.rows, s.cols, 3);
        Mat W = mat_upload(h);
        const double fl = 2.0 * M * s.rows * s.cols;
        for (int c = 0; c < 4; c++) {
            printf("%-14s c%d:", s.name, c);
            for (int mb = 0; mb <= 6; mb++) {
                gemm_tune.config = c; gemm_tune.bk = 16; gemm_tune.min_blocks = mb;
                const GemmPlan p = gemm_plan(s.kind, false, s.rows, s.cols, M);
                const double t = time_ms(reps, [&] { gemm(W, dX, dY, M); });
                printf("  mb%d %3dr occ%d %5.1f", mb, p.regs, p.occupancy, fl / t * 1e-9);
            }
            printf("\n");
        }
        gemm_tune = GemmTune();
        mat_release(W);
    }
    release(dX); release(dY);
}

static void bench(int reps) {
    printf("device %s, %zu MB free\n", device_name(), mem_free() >> 20);
    // Nano dense matrices of one layer-major pass (kinds as loaded by dense.cpp for the released checkpoint)
    const Shape shapes[] = {
        {"gdp wqkvg", 18432, 3072, MatKind::BF16, 32, false, 0}, {"gdp wdb", 96, 3072, MatKind::BF16, 32, false, 32}, {"gdp wo", 3072, 1536, MatKind::BF16, 32, false, 0},
        {"att wqkv", 4608, 3072, MatKind::FP8, 8, false, 8}, {"att wo", 3072, 4096, MatKind::FP8, 8, false, 8}, {"att idx_wq", 512, 3072, MatKind::FP8, 8, false, 8},
        {"att idx_wkw", 132, 3072, MatKind::BF16, 8, false, 8},
        {"moe gate_down", 1280, 3072, MatKind::BF16, 28, false, 0}, {"moe up", 3072, 768, MatKind::BF16, 28, false, 0},
        {"shared w1", 4096, 3072, MatKind::FP8, 28, false, 28}, {"shared w2", 3072, 4096, MatKind::FP8, 28, false, 28},
        {"ffn w1", 12288, 3072, MatKind::FP8, 4, false, 4}, {"ffn w2", 3072, 12288, MatKind::FP8, 4, false, 4},
        // the same BF16 matrices as the engine holds them with NC_PACK12=1 (review: not measured before)
        {"p12 wqkvg", 18432, 3072, MatKind::BF16, 0, true, 32}, {"p12 gdp wo", 3072, 1536, MatKind::BF16, 0, true, 32},
        {"p12 gate_down", 1280, 3072, MatKind::BF16, 0, true, 28}, {"p12 moe up", 3072, 768, MatKind::BF16, 0, true, 28},
    };
    const int Ms[] = {512, 2048, 4096};
    double pass_ms[3] = {0, 0, 0}, pass_best[3] = {0, 0, 0}, pass_flop[3] = {0, 0, 0}, pass_wall[3] = {0, 0, 0}, pass_p12[3] = {0, 0, 0};
    const size_t maxx = (size_t)4096 * 12288, maxy = (size_t)4096 * 18432;
    {
        const size_t need = (maxx + maxy + (size_t)18432 * 3072) * 4 + ((size_t)18432 * 3072 * 2) + ((size_t)1 << 30) /* desktop */;
        if (mem_free() < need) die("bench: %zu MB of VRAM free, %zu MB needed (incl. 1 GB left for the desktop): stopping", mem_free() >> 20, need >> 20);
    }
    const dptr dX = alloc(maxx * 4), dY = alloc(maxy * 4), dF = alloc((size_t)18432 * 3072 * 4);
    {
        const std::vector<f32> X = rand_vec(maxx, 1);
        upload(dX, X.data(), maxx * 4);
    }
    printf("%-14s %5s %5s %4s %5s | %-26s | %8s %7s %8s | %7s %7s | cfg sweep TFLOP/s (c0 c1 c2 c3, bk 16 / bk 8 of auto)\n", "matrix", "rows", "cols", "kind", "M",
           "plan", "ms", "TFLOP/s", "tok/s", "f32 ms", "TFLOP/s");
    for (const Shape& s : shapes) {
        if (g_only && !strstr(s.name, g_only)) continue;
        HostMat h = s.kind == MatKind::FP8 ? rand_fp8(s.rows, s.cols, 3) : rand_bf16(s.rows, s.cols, 3);
        if (s.p12) { linear_set_pack12(true); linear_tune.p12_min_weights = 0; }
        Mat W = mat_upload(h);
        if (s.p12) { linear_set_pack12(false); linear_tune.p12_min_weights = -1; }
        if (s.p12 != mat_is_p12(W)) die("bench: %s: packed-12 state of the uploaded matrix is not the requested one", s.name);
        h = HostMat();
        const MatF32 F = mat_decode_f32(W, dF);
        const double dec_ms = time_ms(reps, [&] { mat_decode_f32(W, dF); });
        for (int mi = 0; mi < 3; mi++) {
            const int M = Ms[mi];
            const double fl = 2.0 * M * s.rows * s.cols;
            const GemmPlan p = gemm_plan(W, M);
            const double ms = time_ms(reps, [&] { gemm(W, dX, dY, M); });
            const double ms32 = time_ms(reps, [&] { gemm_f32(F, dX, s.cols, dY, s.rows, M); });
            // review cross-check with the HOST clock: nq products queued back to back (at most ~0.12 s of work), one
            // sync; median of 3. Independent of the event timer, and the way an engine queues its products.
            double wall;
            {
                const int nq = std::max(1, std::min(32, (int)(120.0 / ms)));
                double tw[3];
                for (int rep = 0; rep < 3; rep++) {
                    sync();
                    Timer t;
                    for (int i = 0; i < nq; i++) gemm(W, dX, dY, M);
                    sync();
                    tw[rep] = t.ms() / nq;
                }
                std::sort(tw, tw + 3);
                wall = tw[1];
            }
            printf("%-14s %5d %5d %4s %5d | c%d bk%2d %3dx%-3d %5d blk occ %d | %8.3f %7.2f %8.0f | %7.3f %7.2f |", s.name, s.rows, s.cols,
                   s.kind == MatKind::FP8 ? "FP8" : "BF16", M, p.config, p.bk, p.bm, p.bn, p.blocks, p.occupancy, ms, fl / ms * 1e-9, M / ms * 1e3, ms32, fl / ms32 * 1e-9);
            double best = ms;
            if (!s.p12) {
                for (int c = 0; c < 4; c++) {
                    gemm_tune.config = c;
                    gemm_tune.bk = 16;
                    const double a = time_ms(reps, [&] { gemm(W, dX, dY, M); });
                    best = std::min(best, a);
                    printf(" %5.1f", fl / a * 1e-9);
                }
                gemm_tune.config = p.config; gemm_tune.bk = 8;
                printf(" / %5.1f", fl / time_ms(reps, [&] { gemm(W, dX, dY, M); }) * 1e-9);
                gemm_tune.config = -1; gemm_tune.bk = 0;
                printf(" | auto/best %.2f", ms / best);
            }
            printf(" | host clock %.3f ms %.2f TFLOP/s\n", wall, fl / wall * 1e-9);
            pass_ms[mi] += ms * s.per_pass;
            pass_best[mi] += best * s.per_pass;
            pass_flop[mi] += fl * s.per_pass;
            pass_wall[mi] += wall * s.per_pass;
            pass_p12[mi] += ms * s.pp12;
        }
        printf("%-14s decode once to fp32: %.3f ms (%.0f GB/s written)\n", s.name, dec_ms, (double)s.rows * s.cols * 4 / dec_ms * 1e-6);
        mat_release(W);
    }
    for (int mi = 0; mi < 3; mi++)
        printf("PROJECTED dense GEMM time of a whole pass (40 blocks, %d matrices, no head, %.3f GFLOP/token), micro-batch M=%d: %.2f ms per %d tokens = "
               "%.1f us/token = %.0f tokens/s = %.2f TFLOP/s effective (best-of-sweep config: %.1f us/token)\n",
               32 * 3 + 8 * 4 + 28 * 4 + 4 * 2, pass_flop[mi] / Ms[mi] * 1e-9, Ms[mi], pass_ms[mi], Ms[mi], pass_ms[mi] * 1e3 / Ms[mi],
               Ms[mi] / pass_ms[mi] * 1e3, pass_flop[mi] / pass_ms[mi] * 1e-9, pass_best[mi] * 1e3 / Ms[mi]);
    if (!g_only)
        for (int mi = 0; mi < 3; mi++)
            printf("REVIEW cross-checks, M=%d: host clock (queued products, one sync) %.1f us/token = %.2f TFLOP/s effective; "
                   "with the 120 large BF16 matrices packed-12 (NC_PACK12) %.1f us/token = %.2f TFLOP/s effective\n",
                   Ms[mi], pass_wall[mi] * 1e3 / Ms[mi], pass_flop[mi] / pass_wall[mi] * 1e-9, pass_p12[mi] * 1e3 / Ms[mi], pass_flop[mi] / pass_p12[mi] * 1e-9);
    // element-wise passes
    {
        const int M = 4096, H = 3072;
        const dptr S = alloc((size_t)M * 3 * H * 4), u = alloc((size_t)M * H * 4), o1 = alloc((size_t)M * H * 4), o2 = alloc((size_t)M * H * 4);
        fill8(S, 0, (size_t)M * 3 * H * 4); fill8(u, 0, (size_t)M * H * 4);
        const f32 w[3] = {1, 1, 1}, rho[3] = {1, 1, 1};
        Read rd[2] = {{{1, 1, 1}, 0, o1}, {{1, 0, 1}, 0, o2}};
        const double t = time_ms(reps, [&] { residual_batch(S, M, H, u, 0, w, rho, rd, 2, 1e-5f); });
        const double bytes = (double)M * H * 4 * (3 + 3 + 1 + 2);
        printf("residual_batch M=%d H=%d write + 2 reads: %.3f ms = %.2f us/token (%.0f GB/s)\n", M, H, t, t * 1e3 / M, bytes / t * 1e-6);
        const double t2 = time_ms(reps, [&] { rmsnorm_batch(o1, 0, o2, M, H, 1e-5f); });
        printf("rmsnorm_batch M=%d n=%d: %.3f ms (%.0f GB/s)\n", M, H, t2, (double)M * H * 8 / t2 * 1e-6);
        for (dptr p : {S, u, o1, o2}) release(p);
    }
    release(dX); release(dY); release(dF);
}

// =====================================================================================================================
// ADVERSARIAL TESTS. Written from the format definitions (linear.h, DESIGN.md §3); they share
// no decode, reference or matrix-construction code with the checks above:
//   * weights are decoded in double precision from the bit fields (ldexp), never through sc1 / sc2 / e4m3_to_f32;
//   * the matrices are hand-built Mats that are ROW RANGES inside a larger device buffer whose neighbouring rows are
//     poison (inf / NaN weights); X has NaN guard rows and NaN padding columns; Y has guards in front, behind and in
//     the row padding: a read or a write outside the operands shows up as a wrong output or a touched guard;
//   * EVERY output of every case is compared (no row sampling), under every tile configuration x BK, several block
//     group sizes and forced splits over M; the outputs are also bounded against the exact (double) dot product, and
//     the activation against the formula of the spec evaluated in double.
namespace rv {

static double e4m3_d(u8 b) {
    const int e = (b >> 3) & 15, m = b & 7;
    const double v = e ? std::ldexp(1.0 + m / 8.0, e - 7) : std::ldexp(m / 8.0, -6);
    return (b & 0x80) ? -v : v;
}
static f32 to_f32(double d) {      // exact for every weight below 2^128 (also subnormal ones); beyond: +-inf (gemm.h)
    if (std::fabs(d) >= std::ldexp(1.0, 128)) return d < 0 ? -INFINITY : INFINITY;
    return (f32)d;
}
static f32 w_fp8(u8 code, u8 s) { return to_f32(std::ldexp(e4m3_d(code), (int)s - 127)); }
static f32 w_bf16(u16 h) {
    const int e = (h >> 7) & 0xFF, m = h & 0x7F;
    double v = e == 0 ? std::ldexp(m / 128.0, -126) : std::ldexp(1.0 + m / 128.0, e - 127);
    if (e == 255) v = m ? (double)NAN : (double)INFINITY;
    return (f32)((h & 0x8000) ? -v : v);
}
static std::vector<f32> decode_host(const HostMat& H) {     // [rows][cols], independent decode of a HostMat
    std::vector<f32> w((size_t)H.rows * H.cols);
    par_for(H.rows, [&](int n) {
        for (int k = 0; k < H.cols; k++) {
            const size_t i = (size_t)n * H.cols + k;
            w[i] = H.kind == MatKind::FP8 ? w_fp8(H.w[i], H.s[(size_t)n * (H.cols / 32) + k / 32]) : w_bf16(((const u16*)H.w.data())[i]);
        }
    });
    return w;
}

// a matrix that is a row range [G, G + N) of a device buffer of N + 2G rows; the G rows on either side are poison
struct GMat {
    Mat W{};
    dptr bw = 0, bs = 0;
    int N = 0, K = 0;
    std::vector<f32> w;            // [N][K]
    void free() { release(bw); if (bs) release(bs); bw = bs = 0; }
};
static GMat make_gmat(MatKind kind, int N, int K, int flavour, Rng& r) {
    const int G = 3, R = N + 2 * G, nb = K / 32;
    GMat g;
    g.N = N; g.K = K;
    g.w.resize((size_t)N * K);
    if (kind == MatKind::FP8) {
        std::vector<u8> code((size_t)R * K, 0x7E), sc((size_t)R * nb, 0xFF);        // poison: 448 * 2^128 -> inf
        for (int n = 0; n < N; n++) {
            for (int j = 0; j < nb; j++)
                sc[(size_t)(G + n) * nb + j] = flavour == 0 ? (u8)r.range(112, 128) : flavour == 1 ? (u8)r.range(0, 255) : (u8)r.range(0, 30);
            for (int k = 0; k < K; k++) {
                u8 c = (u8)(r.next() >> 13);
                if (flavour == 2) c &= 0x87;                                   // subnormal codes and +-0 only
                if (flavour == 1 && (r.next() & 7) == 0) c &= 0x80;            // more zeros of both signs
                if ((c & 0x7F) == 0x7F) c ^= 0x02;                             // no NaN code
                code[(size_t)(G + n) * K + k] = c;
                g.w[(size_t)n * K + k] = w_fp8(c, sc[(size_t)(G + n) * nb + k / 32]);
            }
        }
        g.bw = upload_new(code); g.bs = upload_new(sc);
        g.W = Mat{MatKind::FP8, N, K, g.bw + (size_t)G * K, g.bs + (size_t)G * nb};
    } else {
        std::vector<u16> h((size_t)R * K, 0x7FC0);                                  // poison: NaN
        for (int n = 0; n < N; n++)
            for (int k = 0; k < K; k++) {
                const u16 sign = (u16)((r.next() & 1) << 15);
                const int t = flavour == 0 ? 9 : r.range(0, 9);
                u16 v;
                if (t == 0) v = sign;                                                             // +-0
                else if (t == 1) v = (u16)(r.range(1, 0x7F) | sign);                              // subnormal
                else if (t == 2) v = (u16)((r.range(1, 30) << 7) | r.range(0, 127) | sign);       // tiny normal
                else if (t == 3 && flavour == 2) v = (u16)((r.range(220, 254) << 7) | r.range(0, 127) | sign);   // huge (sums overflow)
                else v = (u16)((r.range(110, 130) << 7) | r.range(0, 127) | sign);
                h[(size_t)(G + n) * K + k] = v;
                g.w[(size_t)n * K + k] = w_bf16(v);
            }
        g.bw = upload_new(h);
        g.W = Mat{MatKind::BF16, N, K, g.bw + (size_t)G * K * 2, 0};
    }
    return g;
}

// the specification, literally: one fp32 fma chain per output, columns in increasing order, starting from +0
static std::vector<f32> chain(const f32* w /*[N][K]*/, int N, int K, const f32* X, int ldx, const std::vector<int>& ms) {
    std::vector<f32> Y(ms.size() * (size_t)N);
    par_for((int)ms.size(), [&](int i) {
        const f32* x = X + (size_t)ms[i] * ldx;
        for (int n = 0; n < N; n++) {
            const f32* wr = w + (size_t)n * K;
            f32 acc = 0.0f;
            for (int k = 0; k < K; k++) acc = std::fma(x[k], wr[k], acc);
            Y[(size_t)i * N + n] = acc;
        }
    });
    return Y;
}
static std::vector<int> iota(int M) { std::vector<int> v(M); for (int i = 0; i < M; i++) v[i] = i; return v; }

// GPU output against the exact dot product (double), bound of a recursive fp32 summation: no fma, no chain order
static long long vs_exact(const f32* w, int N, int K, const f32* X, int ldx, int M, const f32* Y, int ldy, double* worst) {
    long long bad = 0;
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            double s = 0, sa = 0;
            for (int k = 0; k < K; k++) { const double p = (double)X[(size_t)m * ldx + k] * (double)w[(size_t)n * K + k]; s += p; sa += std::fabs(p); }
            if (!(sa < 1e37)) continue;                                    // overflow / inf / NaN rows: bit-exact check only
            const double err = std::fabs((double)Y[(size_t)m * ldy + n] - s), bound = 1.05 * K * 5.9604645e-8 * sa + K * 1.5e-45;
            if (sa > 0) *worst = std::max(*worst, err / (K * 5.9604645e-8 * sa + K * 1.5e-45));
            if (!(err <= bound)) bad++;
        }
    return bad;
}

static void fuzz(int cases, u64 seed) {
    static const int Ns[] = {1, 2, 3, 4, 5, 7, 8, 31, 63, 64, 65, 67, 96, 127, 128, 129, 131, 191, 200, 257};
    static const int Mset[] = {1, 2, 3, 4, 5, 63, 64, 65, 127, 128, 129, 130, 191, 193, 255, 256, 257, 300, 385};
    static const int gms[] = {1, 2, 3, 8, 50};
    Rng r(seed);
    long long bad_out = 0, bad_guard = 0, bad_tol = 0, bad_act = 0, runs = 0, outputs = 0;
    double worst_tol = 0, worst_act = 0;
    const GemmTune save = gemm_tune;
    for (int cs = 0; cs < cases; cs++) {
        const MatKind kind = (r.next() & 1) ? MatKind::FP8 : MatKind::BF16;
        const int N = Ns[r.range(0, 19)], K = 32 * r.range(1, 10), M = Mset[r.range(0, 18)], flavour = r.range(0, 2);
        const int ldx = K + 4 * r.range(0, 3), ldy = N + r.range(0, 5), yoff = r.range(0, 3), GY = 64;
        const unsigned flags = (unsigned)r.range(0, 3);
        const f32 clamp = 2.5f;
        GMat g = make_gmat(kind, N, K, flavour, r);
        std::vector<f32> X((size_t)(M + 2) * ldx, NAN);                    // NaN guard rows and padding columns
        for (int m = 0; m < M; m++) {
            for (int k = 0; k < K; k++) {
                const int t = r.range(0, 39);
                f32 v = r.sym(2.0f);
                if (t == 0) v = 0.0f;
                else if (t == 1) v = -0.0f;
                else if (t == 2) v = bits_f32((u32)r.range(1, 0x7FFFFF) | ((u32)(r.next() & 1) << 31));   // subnormal
                else if (t == 3) v = r.sym(1e20f);
                X[(size_t)(m + 1) * ldx + k] = v;
            }
            if (r.range(0, 15) == 0) X[(size_t)(m + 1) * ldx + r.range(0, K - 1)] = NAN;   // a NaN activation poisons its row only
        }
        const f32* Xr = X.data() + ldx;
        const std::vector<f32> ref = chain(g.w.data(), N, K, Xr, ldx, iota(M));
        const size_t y0 = (size_t)GY + yoff;
        std::vector<f32> Y0(y0 + (size_t)M * ldy + GY);
        for (auto& v : Y0) v = r.sym(3.0f);
        const dptr dXb = upload_new(X), dYb = alloc(Y0.size() * 4);
        const dptr dX = dXb + (size_t)ldx * 4, dY = dYb + y0 * 4;
        for (int geo = 0; geo < 9; geo++) {
            gemm_tune = save;
            if (geo) { gemm_tune.config = (geo - 1) / 2; gemm_tune.bk = (geo - 1) % 2 ? 16 : 8; }
            gemm_tune.group_m = gms[r.range(0, 4)];
            if (r.next() & 1) gemm_tune.max_launch_flop = 2.0 * N * K * 130;       // launches of 128 rows
            upload(dYb, Y0.data(), Y0.size() * 4);
            gemm_ex(g.W, dX, ldx, dY, ldy, M, flags, clamp);
            const std::vector<f32> Y = download_vec<f32>(dYb, Y0.size());
            runs++;
            for (size_t i = 0; i < y0; i++) bad_guard += f32_bits(Y[i]) != f32_bits(Y0[i]);
            for (size_t i = y0 + (size_t)(M - 1) * ldy + N; i < Y.size(); i++) bad_guard += f32_bits(Y[i]) != f32_bits(Y0[i]);
            for (int m = 0; m < M; m++) {
                if (m + 1 < M) for (int n = N; n < ldy; n++) { const size_t i = y0 + (size_t)m * ldy + n; bad_guard += f32_bits(Y[i]) != f32_bits(Y0[i]); }
                for (int n = 0; n < N; n++) {
                    const size_t i = y0 + (size_t)m * ldy + n;
                    f32 e = ref[(size_t)m * N + n];
                    if (flags & GEMM_ACCUM) e = e + Y0[i];
                    outputs++;
                    if (!(flags & GEMM_ACT)) {
                        if (!same_bits(Y[i], e)) {
                            if (bad_out < 5) printf("  review fuzz case %d (%s N=%d K=%d M=%d flavour %d flags %u geo %d): [%d][%d] got %.9g (0x%08x) want %.9g (0x%08x)\n",
                                                    cs, kind == MatKind::FP8 ? "FP8" : "BF16", N, K, M, flavour, flags, geo, m, n, Y[i], f32_bits(Y[i]), e, f32_bits(e));
                            bad_out++;
                        }
                    } else if (!(e > 0.0f)) {                              // act: +0 for v <= 0 and for NaN
                        bad_act += f32_bits(Y[i]) != 0u;
                    } else {                                               // relu(clamp * tanh(v / clamp))^2, in double
                        const double t = (double)clamp * std::tanh((double)e / (double)clamp), want = t * t;
                        const double d = std::fabs((double)Y[i] - want);
                        if (want > 1e-30) worst_act = std::max(worst_act, d / want);
                        if (!(d <= 3e-6 * want + 1e-37)) bad_act++;
                    }
                }
            }
            if (geo == 0 && flags == 0) bad_tol += vs_exact(g.w.data(), N, K, Xr, ldx, M, Y.data() + y0, ldy, &worst_tol);
        }
        release(dXb); release(dYb);
        g.free();
    }
    gemm_tune = save;
    printf("  review fuzz: %d cases (FP8 / BF16 row-range Mats with poison neighbours, N 1..257, K 32..320, M 1..385, strides, unaligned Y, all flags), "
           "%lld runs over 9 geometries, %lld outputs: %lld differ from the independent chain, %lld guard words touched, "
           "%lld beyond the exact-sum bound (worst %.2f of it), activation %lld wrong (worst rel %.2g)\n",
           cases, runs, outputs, bad_out, bad_guard, bad_tol, worst_tol, bad_act, worst_act);
    if (bad_out || bad_guard || bad_tol || bad_act) { printf("FAIL review fuzz\n"); fails++; }
}

// One product, many launch geometries, each twice: the whole output must be the same bits every time.
static void geometry(const char* name, const HostMat& H, int M) {
    Mat W = mat_upload(H);
    const int N = H.rows, K = H.cols;
    const std::vector<f32> X = rand_vec((size_t)M * K, 9000 + N, 1.5f);
    const dptr dX = upload_new(X), dY = alloc((size_t)M * N * 4);
    const GemmTune save = gemm_tune;
    gemm(W, dX, dY, M);
    const std::vector<f32> base = download_vec<f32>(dY, (size_t)M * N);
    long long bad = 0;
    int runs = 0;
    auto run = [&] {
        for (int rep = 0; rep < 2; rep++) {
            fill8(dY, 0xFF, (size_t)M * N * 4);
            gemm(W, dX, dY, M);
            const std::vector<f32> Y = download_vec<f32>(dY, (size_t)M * N);
            for (size_t i = 0; i < Y.size(); i++) bad += f32_bits(Y[i]) != f32_bits(base[i]);
            runs++;
        }
    };
    for (int c = 0; c < 4; c++)
        for (int bk : {8, 16})
            for (int gm : {1, 5, 64})
                for (int split = 0; split < 2; split++) {
                    gemm_tune = save;
                    gemm_tune.config = c; gemm_tune.bk = bk; gemm_tune.group_m = gm;
                    if (split) gemm_tune.max_launch_flop = 2.0 * N * K * 300;
                    run();
                }
    for (int mb : {2, 4}) {                         // register-capped builds of the same kernel
        gemm_tune = save;
        gemm_tune.config = mb == 2 ? 0 : 1; gemm_tune.min_blocks = mb;
        run();
    }
    gemm_tune = save;
    // and the common value is the specified one (independent decode), on a few rows
    const std::vector<f32> w = decode_host(H);
    std::vector<int> ms = {0, 1, M / 2, M - 1};
    const std::vector<f32> ref = chain(w.data(), N, K, X.data(), K, ms);
    long long badref = 0;
    for (size_t i = 0; i < ms.size(); i++) badref += cmp_exact("review geometry", &base[(size_t)ms[i] * N], &ref[i * N], N);
    printf("  review geometry %-5s %d x %d M=%d: %d runs (4 configs x 2 BK x 3 group sizes x split, register caps; each twice): "
           "%lld words differ from the automatic launch; %lld differ from the independent chain on %zu rows\n",
           name, N, K, M, runs, bad, badref, ms.size());
    if (bad || badref) { printf("FAIL review geometry %s\n", name); fails++; }
    release(dX); release(dY);
    mat_release(W);
}

// M = 65536 on a Nano FP8 shape with the default split. X repeats with period P rows, so Y must repeat too: every
// output is checked (the copies fall on different tiles and different launches), and rows of the first period against
// the independent chain. The time per launch must stay far below the kernel-duration rule.
static void huge_fp8(int M) {
    const int N = 4096, K = 3072, P = 4096;
    const size_t need = (size_t)M * (K + N) * 4 + (size_t)P * K * 4 + (size_t)N * K * 2 + ((size_t)1 << 30);
    if (mem_free() < need) { printf("  review huge M: SKIPPED (%zu MB free, %zu MB needed incl. 1 GB for the desktop)\n", mem_free() >> 20, need >> 20); return; }
    const HostMat H = rand_fp8(N, K, 77);
    Mat W = mat_upload(H);
    const std::vector<f32> Xp = rand_vec((size_t)P * K, 78);
    const dptr dXp = upload_new(Xp), dX = alloc((size_t)M * K * 4), dY = alloc((size_t)M * N * 4);
    for (int b = 0; b < M / P; b++) copy(dX + (size_t)b * P * K * 4, dXp, (size_t)P * K * 4);
    fill8(dY, 0xFF, (size_t)M * N * 4);
    sync();
    const long long l0 = gemm_launch_count();
    Event a = event_create(false, true), b = event_create(false, true);
    record(a);
    gemm(W, dX, dY, M);
    record(b);
    event_wait(b);
    const double ms_total = event_ms(a, b);
    const long long nl = gemm_launch_count() - l0;
    event_destroy(a); event_destroy(b);
    const std::vector<f32> Y0 = download_vec<f32>(dY, (size_t)P * N);
    long long bad = 0, unwritten = 0;
    for (f32 v : Y0) unwritten += f32_bits(v) == 0xFFFFFFFFu;
    {
        std::vector<f32> Yb((size_t)P * N);
        for (int blk = 1; blk < M / P; blk++) {
            download(Yb.data(), dY + (size_t)blk * P * N * 4, Yb.size() * 4);
            for (size_t i = 0; i < Yb.size(); i++) bad += f32_bits(Yb[i]) != f32_bits(Y0[i]);
        }
    }
    const std::vector<f32> w = decode_host(H);
    const std::vector<int> ms = {0, 1, 127, 128, 2047, 4095};
    const std::vector<f32> ref = chain(w.data(), N, K, Xp.data(), K, ms);
    long long badref = 0;
    for (size_t i = 0; i < ms.size(); i++) badref += cmp_exact("review huge", &Y0[(size_t)ms[i] * N], &ref[i * N], N);
    printf("  review huge M FP8 %d x %d M=%d: %lld launches, %.1f ms total = %.1f ms per launch, %.2f TFLOP/s (2*%d*%d*%d flop); "
           "%lld of %zu outputs differ from their periodic copy, %lld unwritten, %lld differ from the independent chain on %zu rows\n",
           N, K, M, nl, ms_total, ms_total / nl, 2.0 * M * N * K / ms_total * 1e-9, M, N, K, bad, (size_t)M * N, unwritten, badref, ms.size());
    if (bad || unwritten || badref || nl < 2 || ms_total / nl > 100.0) { printf("FAIL review huge M\n"); fails++; }
    release(dXp); release(dX); release(dY);
    mat_release(W);
}

// Element-wise kernels at the largest M that fits the test's VRAM budget: every row checked (the inputs repeat with
// period P; the first period against linear.cpp's small-batch kernels), every launch timed.
static double timed_ms(const std::function<void()>& f) {
    Event a = event_create(false, true), b = event_create(false, true);
    record(a); f(); record(b); event_wait(b);
    const double t = event_ms(a, b);
    event_destroy(a); event_destroy(b);
    return t;
}
static long long periodic_diff(dptr d, size_t period_floats, int periods, const std::vector<f32>& first) {
    long long bad = 0;
    std::vector<f32> buf(period_floats);
    for (int p = 0; p < periods; p++) {
        download(buf.data(), d + (size_t)p * period_floats * 4, period_floats * 4);
        for (size_t i = 0; i < period_floats; i++) bad += f32_bits(buf[i]) != f32_bits(first[i]);
    }
    return bad;
}
static void elementwise_big() {
    const int H = 3072, P = 1024;
    int M = 32768;
    auto need = [&](int m) { return (size_t)m * H * 4 * 6 + ((size_t)P * H * 4 * 8) + ((size_t)1 << 30); };
    while (M > 4 * P && mem_free() < need(M)) M /= 2;
    if (mem_free() < need(M)) { printf("  review element-wise big: SKIPPED (%zu MB free)\n", mem_free() >> 20); return; }
    const int NP = M / P;
    const f32 eps = 1e-5f, w[3] = {0.7f, 1.3f, 0.2f}, rho[3] = {0.99f, 0.5f, 1.0f};
    const std::vector<f32> S0 = rand_vec((size_t)P * 3 * H, 601, 3.0f), U = rand_vec((size_t)P * H, 602), G1 = rand_vec(H, 603, 2.0f), G2 = rand_vec(H, 604, 2.0f);
    const dptr dS0 = upload_new(S0), dU0 = upload_new(U), dG1 = upload_new(G1), dG2 = upload_new(G2);
    const dptr dS = alloc((size_t)M * 3 * H * 4), dU = alloc((size_t)M * H * 4), dO1 = alloc((size_t)M * H * 4), dO2 = alloc((size_t)M * H * 4);
    for (int p = 0; p < NP; p++) { copy(dS + (size_t)p * P * 3 * H * 4, dS0, (size_t)P * 3 * H * 4); copy(dU + (size_t)p * P * H * 4, dU0, (size_t)P * H * 4); }
    // small-batch reference of one period
    const dptr rS = upload_new(S0), rO1 = alloc((size_t)P * H * 4), rO2 = alloc((size_t)P * H * 4);
    for (int m = 0; m < P; m += 4) {
        const size_t off = (size_t)m * H * 4;
        Read rr[2] = {{{0.3f, -1.1f, 0.8f}, dG1, rO1 + off}, {{1.0f, 0.25f, -0.5f}, dG2, rO2 + off}};
        residual(rS + 3 * off, 4, H, dU0 + off, 0, w, rho, rr, 2, eps);
    }
    const std::vector<f32> eS = download_vec<f32>(rS, (size_t)P * 3 * H), eO1 = download_vec<f32>(rO1, (size_t)P * H), eO2 = download_vec<f32>(rO2, (size_t)P * H);
    Read rd[2] = {{{0.3f, -1.1f, 0.8f}, dG1, dO1}, {{1.0f, 0.25f, -0.5f}, dG2, dO2}};
    sync();
    residual_batch(dS, M, H, dU, 0, w, rho, rd, 2, eps);              // the checked call (compiles the kernel: not timed)
    long long bad = periodic_diff(dS, (size_t)P * 3 * H, NP, eS) + periodic_diff(dO1, (size_t)P * H, NP, eO1) + periodic_diff(dO2, (size_t)P * H, NP, eO2);
    // rmsnorm (dO1 is the periodic output of that pass)
    for (int m = 0; m < P; m += 4) rmsnorm(rO1 + (size_t)m * H * 4, dG2, rO2 + (size_t)m * H * 4, 4, H, 1e-6f);
    const std::vector<f32> eN = download_vec<f32>(rO2, (size_t)P * H);
    rmsnorm_batch(dO1, dG2, dO2, M, H, 1e-6f);
    sync();
    const double t_norm = timed_ms([&] { rmsnorm_batch(dO1, dG2, dO2, M, H, 1e-6f); });
    bad += periodic_diff(dO2, (size_t)P * H, NP, eN);
    // axpy: dU = dO1 + dO2
    std::vector<f32> eA((size_t)P * H);
    for (size_t i = 0; i < eA.size(); i++) eA[i] = eO1[i] + eN[i];
    axpy_batch(dO1, dO2, dU, (size_t)M * H);
    sync();
    const double t_add = timed_ms([&] { axpy_batch(dO1, dO2, dU, (size_t)M * H); });
    bad += periodic_diff(dU, (size_t)P * H, NP, eA);
    // streams init from dO1
    std::vector<f32> eI((size_t)P * 3 * H);
    for (int m = 0; m < P; m++) for (int s = 0; s < 3; s++) memcpy(&eI[((size_t)m * 3 + s) * H], &eO1[(size_t)m * H], (size_t)H * 4);
    streams_init_batch(dS, dO1, M, H);
    sync();
    const double t_init = timed_ms([&] { streams_init_batch(dS, dO1, M, H); });
    bad += periodic_diff(dS, (size_t)P * 3 * H, NP, eI);
    // residual timing last (the streams move on at every call: timing only), second of two calls
    residual_batch(dS, M, H, dU, 0, w, rho, rd, 2, eps);
    sync();
    const double t_res = timed_ms([&] { residual_batch(dS, M, H, dU, 0, w, rho, rd, 2, eps); });
    const double sc = 65536.0 / M;
    printf("  review element-wise M=%d H=%d (every row checked): %lld differences; one launch: residual write + 2 reads %.2f ms, "
           "rmsnorm %.2f ms, axpy %.2f ms, streams_init %.2f ms; scaled to M=65536: %.1f / %.1f / %.1f / %.1f ms\n",
           M, H, bad, t_res, t_norm, t_add, t_init, t_res * sc, t_norm * sc, t_add * sc, t_init * sc);
    if (bad || std::max(std::max(t_res, t_norm), std::max(t_add, t_init)) * sc > 100.0) { printf("FAIL review element-wise big\n"); fails++; }
    for (dptr p : {dS0, dU0, dG1, dG2, dS, dU, dO1, dO2, rS, rO1, rO2}) release(p);
}

// gather / scatter at an expert-token-list size, strided on both sides, repeated: identical every time, guards intact
static void gather_scatter_big() {
    const int T = 20000, n = 768, k = 7000, ldb = n + 8, ldg = n + 4;
    Rng r(701);
    const std::vector<f32> B = rand_vec((size_t)T * ldb, 702), D0 = rand_vec((size_t)T * ldb, 703), wts = rand_vec(k, 704, 3.0f);
    std::vector<int> perm = iota(T);
    for (int i = T - 1; i > 0; i--) std::swap(perm[i], perm[r.range(0, i)]);
    const std::vector<int> idx(perm.begin(), perm.begin() + k);
    const std::vector<f32> g0((size_t)k * ldg, -7.0f);
    const dptr dB = upload_new(B), dI = upload_new(idx), dW = upload_new(wts), dG = upload_new(g0), dD = alloc((size_t)T * ldb * 4);
    gather_rows(dB, ldb, dI, k, dG, ldg, n);
    const std::vector<f32> g = download_vec<f32>(dG, (size_t)k * ldg);
    long long bad = 0;
    for (int i = 0; i < k; i++)
        for (int c = 0; c < ldg; c++) bad += f32_bits(g[(size_t)i * ldg + c]) != f32_bits(c < n ? B[(size_t)idx[i] * ldb + c] : -7.0f);
    for (int acc = 0; acc <= 1; acc++) {
        std::vector<f32> e = D0;
        for (int i = 0; i < k; i++)
            for (int c = 0; c < n; c++) {
                const size_t j = (size_t)idx[i] * ldb + c;
                e[j] = acc ? std::fma(wts[i], g[(size_t)i * ldg + c], D0[j]) : wts[i] * g[(size_t)i * ldg + c];
            }
        for (int rep = 0; rep < 3; rep++) {
            upload(dD, D0.data(), D0.size() * 4);
            scatter_rows(dG, ldg, dI, dW, k, dD, ldb, n, acc != 0);
            const std::vector<f32> d = download_vec<f32>(dD, D0.size());
            for (size_t i = 0; i < d.size(); i++) bad += f32_bits(d[i]) != f32_bits(e[i]);
        }
    }
    printf("  review gather/scatter T=%d n=%d k=%d (strides %d / %d, 3 repetitions): %lld differences\n", T, n, k, ldb, ldg, bad);
    if (bad) { printf("FAIL review gather/scatter\n"); fails++; }
    for (dptr p : {dB, dI, dW, dG, dD}) release(p);
}

// ---- out-of-bounds reads: every operand placed so that it ends (tail) or starts (head) at the edge of mapped device
// memory, the neighbouring granule being reserved but NOT mapped: a kernel that touches one byte outside an operand
// faults (CUDA error at the next synchronisation -> die -> exit 1). Runs in a child process.
struct Edge { dptr base = 0, cbase = 0, p = 0; size_t reserve = 0, commit = 0; u64 h = 0; };
static std::vector<Edge> g_edges;
static dptr edge_alloc(size_t bytes, bool head) {
    const size_t g = vmm_granularity();
    Edge t;
    t.commit = (bytes + g - 1) / g * g;
    t.reserve = t.commit + g;
    t.base = vmm_reserve(t.reserve);
    t.cbase = head ? t.base + g : t.base;
    t.h = vmm_commit(t.cbase, t.commit);
    if (!t.h) die("oob test: out of device memory");
    t.p = head ? t.cbase : t.cbase + t.commit - bytes;
    g_edges.push_back(t);
    return t.p;
}
template <class T> static dptr edge_upload(const std::vector<T>& v, bool head) {
    const dptr p = edge_alloc(v.size() * sizeof(T), head);
    upload(p, v.data(), v.size() * sizeof(T));
    return p;
}
static void edge_free_all() {
    sync();
    for (Edge& t : g_edges) { vmm_decommit(t.cbase, t.commit, t.h); vmm_unreserve(t.base, t.reserve); }
    g_edges.clear();
}
static int oob_child() {
    init();
    if (!vmm_available()) { printf("  review out-of-bounds: SKIPPED (no CUDA virtual memory management on this driver)\n"); return 77; }
    struct Sh { MatKind kind; int N, K, M; };
    const Sh shapes[] = {{MatKind::FP8, 67, 96, 130}, {MatKind::BF16, 131, 160, 257}, {MatKind::FP8, 1, 32, 1}, {MatKind::BF16, 5, 64, 3},
                         {MatKind::FP8, 200, 224, 65}, {MatKind::BF16, 64, 32, 128}, {MatKind::FP8, 128, 64, 64}};
    Rng r(801);
    long long bad = 0;
    int runs = 0;
    for (const Sh& s : shapes)
        for (int head = 0; head <= 1; head++) {
            const int N = s.N, K = s.K, M = s.M, ldx = K + 4 * head, ldy = N + (N % 4 ? 1 : 0) + 4 * head;
            HostMat H = s.kind == MatKind::FP8 ? rand_fp8(N, K, 810 + N) : rand_bf16(N, K, 810 + N);
            Mat W{s.kind, N, K, edge_upload(H.w, head != 0), s.kind == MatKind::FP8 ? edge_upload(H.s, head != 0) : 0};
            std::vector<f32> X(((size_t)(M - 1) * ldx + K), 0.0f);
            for (auto& v : X) v = r.sym(1.0f);
            const dptr dX = edge_upload(X, head != 0);
            const size_t yn = (size_t)(M - 1) * ldy + N;
            const dptr dY = edge_alloc(yn * 4, head != 0), dF = edge_alloc((size_t)N * K * 4, head != 0);
            const std::vector<f32> w = decode_host(H);
            const std::vector<f32> ref = chain(w.data(), N, K, X.data(), ldx, iota(M));
            const MatF32 F = mat_decode_f32(W, dF);
            for (int geo = 0; geo < 9; geo++)
                for (int f32w = 0; f32w <= 1; f32w++) {
                    gemm_tune = GemmTune();
                    if (geo) { gemm_tune.config = (geo - 1) / 2; gemm_tune.bk = (geo - 1) % 2 ? 16 : 8; }
                    fill8(dY, 0, yn * 4);
                    if (f32w) gemm_f32(F, dX, ldx, dY, ldy, M, GEMM_ACCUM, 0.0f);
                    else gemm_ex(W, dX, ldx, dY, ldy, M, GEMM_ACCUM, 0.0f);
                    const std::vector<f32> Y = download_vec<f32>(dY, yn);       // a fault dies here
                    for (int m = 0; m < M; m++)
                        for (int n = 0; n < N; n++) bad += !same_bits(Y[(size_t)m * ldy + n], ref[(size_t)m * N + n] + 0.0f);
                    runs++;
                }
            gemm_tune = GemmTune();
            edge_free_all();
        }
    // element-wise kernels, every operand at an edge
    for (int head = 0; head <= 1; head++)
        for (int Hh : {33, 96, 1000}) {
            const int M = 37;
            const std::vector<f32> S0 = rand_vec((size_t)M * 3 * Hh, 820 + Hh), U = rand_vec((size_t)M * Hh, 821), U2 = rand_vec((size_t)M * Hh, 822), G = rand_vec(Hh, 823);
            const bool hd = head != 0;
            const dptr dS = edge_upload(S0, hd), dU = edge_upload(U, hd), dU2 = edge_upload(U2, hd), dG1 = edge_upload(G, hd), dG2 = edge_upload(G, hd);
            const dptr o1 = edge_alloc((size_t)M * Hh * 4, hd), o2 = edge_alloc((size_t)M * Hh * 4, hd);
            const f32 w[3] = {0.7f, 1.3f, 0.2f}, rho[3] = {0.99f, 0.5f, 1.0f};
            Read rd[2] = {{{0.3f, -1.1f, 0.8f}, dG1, o1}, {{1.0f, 0.25f, -0.5f}, dG2, o2}};
            residual_batch(dS, M, Hh, dU, dU2, w, rho, rd, 2, 1e-5f);
            residual_batch(dS, M, Hh, dU, 0, w, rho, rd, 1, 1e-5f);
            residual_batch(dS, M, Hh, 0, 0, w, rho, rd, 2, 1e-5f);
            rmsnorm_batch(o1, dG1, o2, M, Hh, 1e-6f);
            rmsnorm_batch(o1, 0, o1, M, Hh, 1e-6f);
            axpy_batch(o1, o2, dU, (size_t)M * Hh);
            streams_init_batch(dS, dU2, M, Hh);
            const int k = 11, ld = Hh + 3;
            std::vector<int> idx(k);
            for (int i = 0; i < k; i++) idx[i] = (i * 7 + 3) % M;               // distinct (7 and 37 coprime)
            const std::vector<f32> wt = rand_vec(k, 824);
            const dptr dI = edge_upload(idx, hd), dWt = edge_upload(wt, hd), dg = edge_alloc(((size_t)(k - 1) * ld + Hh) * 4, hd);
            gather_rows(dU, Hh, dI, k, dg, ld, Hh);
            scatter_rows(dg, ld, dI, dWt, k, o2, Hh, Hh, true);
            scatter_rows(dg, ld, dI, 0, k, o1, Hh, Hh, false);
            sync();                                                              // a fault dies here
            runs += 10;
            edge_free_all();
        }
    printf("  review out-of-bounds: %d launches with every operand against unmapped memory (granule %zu KB): no fault, %lld wrong outputs\n",
           runs, vmm_granularity() >> 10, bad);
    return bad ? 2 : 0;
}
static void check_oob(const char* exe) {
    fflush(stdout);
    const int rc = system(strf("\"\"%s\" --oob-case 2>nul\"", exe).c_str());
    if (rc == 77) return;
    if (rc != 0) { printf("FAIL review out-of-bounds: child exit code %d (1 = a kernel faulted or died, 2 = wrong outputs): run --oob-case for the message\n", rc); fails++; }
}

} // namespace rv

// =====================================================================================================================
// [7] MAT-VEC ORDER (GEMM_MV; gemm.h "ACCUMULATION ORDER"). mvo::row is a HOST EMULATION of linear.cpp's mat-vec
// (kernel C and the packed-12 kernel) for one output, written from the kernel source: per 32-column block 4 fma chains
// (column c -> chain c & 3, increasing column), (p0 + p1) + (p2 + p3), FP8 block scale as two exact factors, the 32
// blocks of a warp reduced as lane 0's xor butterfly (16, 8, 4, 2, 1; absent lanes +0), warp sums added from +0 in warp
// order, packed-12 exceptions fma'd after (first segment), later column segments t + y. The order does not depend on
// R / RU (only on cols and the segment width), which the tests verify by launching gpu::mv under several geometries.
// It is checked BIT FOR BIT against gpu::mv (every geometry the engine uses, B = 1..4) and is then the reference of
// the GEMM_MV kernel. Variants 1 and 2 are NEGATIVE CONTROLS (a chain permutation, a swapped pair in the tree): they
// must disagree with gpu::mv, which shows that the comparisons can fail.
namespace mvo {
static f32 wchain(const HostMat& H, const std::vector<u8>* isx, int r, int c) {
    const size_t i = (size_t)r * H.cols + c;
    if (isx && (*isx)[i]) return 0.0f;                                  // packed-12 exception: +0 in the chain
    if (H.kind == MatKind::BF16) return bf16_to_f32(((const u16*)H.w.data())[i]);
    return e4m3_to_f32(H.w[i]);                                         // FP8: e4m3 value, block scale applied to the block sum
}
struct Exc { std::vector<u8> isx; std::vector<std::vector<std::pair<int, u16>>> rows; };
static Exc exc_of(const HostMat& H) {                                   // exceptions exactly as the packer (p12_pack) chose them
    P12Host p = p12_pack(H);
    Exc e;
    e.isx.assign((size_t)H.rows * H.cols, 0);
    e.rows.resize((size_t)H.rows);
    for (int r = 0; r < H.rows; r++)
        for (u32 k = p.rowptr[r]; k < p.rowptr[r + 1]; k++) {
            e.isx[(size_t)r * H.cols + (p.ent[k] >> 16)] = 1;
            e.rows[(size_t)r].push_back({(int)(p.ent[k] >> 16), (u16)(p.ent[k] & 0xFFFF)});
        }
    return e;
}
// variant 0 = the mat-vec order; 1 = NEGATIVE CONTROL: column c -> chain (c + 1) & 3; 2 = NEGATIVE CONTROL: lanes 1 and
// 16 swapped before the tree; 3 = NEGATIVE CONTROL: the GEMM's sequential chain (the reviewed default)
static f32 row(const HostMat& H, const Exc* ex, int r, const f32* x, int segnb, int variant = 0) {
    const int cols = H.cols, nbt = cols / 32;
    const std::vector<u8>* isx = ex ? &ex->isx : nullptr;
    if (variant == 3) {
        f32 a = 0.0f;
        for (int c = 0; c < cols; c++) {
            f32 w = wchain(H, isx, r, c);
            if (H.kind == MatKind::FP8) { const u32 s = H.s[(size_t)r * nbt + c / 32]; w = (w * sc1(s)) * sc2(s); }
            a = std::fma(w, x[c], a);
        }
        if (ex) for (auto& e : ex->rows[(size_t)r]) a = std::fma(bf16_to_f32(e.second), x[e.first], a);
        return a;
    }
    f32 y = 0.0f;
    for (int j0 = 0, s = 0; j0 < nbt; j0 += segnb, s++) {
        const int nb = std::min(segnb, nbt - j0), nw = (nb + 31) / 32;
        f32 t = 0.0f;
        for (int w = 0; w < nw; w++) {
            f32 v[32];
            for (int l = 0; l < 32; l++) {
                const int b = 32 * w + l;
                if (b >= nb) { v[l] = 0.0f; continue; }
                const int J = j0 + b;
                f32 p[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int k = 0; k < 32; k++) {
                    const int c = 32 * J + k, q = variant == 1 ? (k + 1) & 3 : k & 3;
                    p[q] = std::fma(wchain(H, isx, r, c), x[c], p[q]);
                }
                const f32 s01 = p[0] + p[1], s23 = p[2] + p[3];
                f32 vv = s01 + s23;
                if (H.kind == MatKind::FP8) { const u32 sb = H.s[(size_t)r * nbt + J]; vv = vv * sc1(sb); vv = vv * sc2(sb); }
                v[l] = vv;
            }
            if (variant == 2) std::swap(v[1], v[16]);
            for (int o = 16; o > 0; o >>= 1)
                for (int l = 0; l < o; l++) v[l] = v[l] + v[l + o];     // lane l < o: t + shfl_xor(t, o)
            t = t + v[0];
        }
        if (s == 0 && ex) for (auto& e : ex->rows[(size_t)r]) t = std::fma(bf16_to_f32(e.second), x[e.first], t);
        y = s == 0 ? t : t + y;
    }
    return y;
}
// emulated outputs E[i][j] = row(H, ns[j], X[ms[i]])
static std::vector<f32> emul(const HostMat& H, const Exc* ex, const std::vector<f32>& X, int ldx, const std::vector<int>& ms, const std::vector<int>& ns,
                             int segnb, int variant = 0) {
    std::vector<f32> E(ms.size() * ns.size());
    par_for((int)ms.size(), [&](int i) {
        for (size_t j = 0; j < ns.size(); j++) E[(size_t)i * ns.size() + j] = row(H, ex, ns[j], &X[(size_t)ms[i] * ldx], segnb, variant);
    });
    return E;
}
static std::vector<f32> pick(const std::vector<f32>& Y, int ldy, const std::vector<int>& ms, const std::vector<int>& ns) {
    std::vector<f32> g(ms.size() * ns.size());
    for (size_t i = 0; i < ms.size(); i++)
        for (size_t j = 0; j < ns.size(); j++) g[i * ns.size() + j] = Y[(size_t)ms[i] * ldy + ns[j]];
    return g;
}
static long long ndiff(const std::vector<f32>& a, const std::vector<f32>& b) {
    long long n = 0;
    for (size_t i = 0; i < a.size(); i++) n += !same_bits(a[i], b[i]);
    return n;
}
static Mat upload_as(const HostMat& H, bool p12) {
    if (p12) { linear_set_pack12(true); linear_tune.p12_min_weights = 0; linear_tune.p12_max_exc = 1.0; }
    Mat W = mat_upload(H);
    if (p12) { linear_set_pack12(false); linear_tune.p12_min_weights = -1; linear_tune.p12_max_exc = 1.0 / 64; }
    if (p12 && !mat_is_p12(W)) die("mvo: matrix not packed");
    return W;
}
static const char* kname(const HostMat& H, bool p12) { return p12 ? "P12" : H.kind == MatKind::FP8 ? "FP8" : "BF16"; }

// One matrix: (a) gpu::mv (auto geometry at B = 1..4, and explicit geometries at B = 1 / 2) == emulation; (b) the
// negative-control emulations differ from gpu::mv; (c) GEMM_MV under every tile configuration == emulation;
// (d) GEMM_MV == gpu::mv's outputs directly. max_rows: rows of W checked (sample incl. first / last; every row if fewer).
static void check_case(const char* name, const HostMat& H, bool p12, int M, int max_rows, bool all_cfgs, f32 xamp = 1.0f) {
    Mat W = upload_as(H, p12);
    Exc ex;
    if (p12) ex = exc_of(H);
    const Exc* exp = p12 ? &ex : nullptr;
    const int N = H.rows, K = H.cols;
    const std::vector<f32> X = rand_vec((size_t)M * K, 4321 + N + K, xamp);
    const dptr dX = upload_new(X), dY = alloc((size_t)M * N * 4);
    std::vector<int> ms(M);
    for (int i = 0; i < M; i++) ms[i] = i;
    const std::vector<int> ns = pick_rows(N, max_rows);
    long long bad_mv = 0, bad_g = 0, bad_direct = 0;
    std::vector<f32> ref1;
    std::string notes;
    for (int B = 1; B <= 4; B++) {
        gemm_tune.mv_batch = B;
        const int segnb = gemm_mv_segment(W, false);
        const std::vector<f32> ref = emul(H, exp, X, K, ms, ns, segnb);
        if (B == 1) ref1 = ref;
        if (segnb < K / 32) notes += strf(" B=%d: %d column segments of %d blocks;", B, (K / 32 + segnb - 1) / segnb, segnb);
        std::vector<MvGeom> geoms = {MvGeom{0, 0}};                       // {0,0} = automatic (what the engine uses)
        if (B <= 2) for (int R : {1, 2, 3, 8, 32}) for (int RU : {1, 2}) geoms.push_back(MvGeom{R, RU});
        for (const MvGeom& g : geoms) {
            fill8(dY, 0xFF, (size_t)M * N * 4);
            for (int m = 0; m < M; m += B) {
                const int b = std::min(B, M - m);
                if (g.R == 0) mv(W, dX + (size_t)m * K * 4, dY + (size_t)m * N * 4, b);
                else mv_g(W, dX + (size_t)m * K * 4, dY + (size_t)m * N * 4, b, g);
            }
            const std::vector<f32> got = pick(download_vec<f32>(dY, (size_t)M * N), N, ms, ns);
            const long long d = ndiff(got, ref);
            if (d) { printf("  mv %s B=%d R=%d RU=%d: %lld differ\n", name, B, g.R, g.RU, d); cmp_exact(name, got.data(), ref.data(), got.size(), 2); }
            bad_mv += d;
        }
    }
    gemm_tune.mv_batch = 1;
    // negative controls against gpu::mv (B = 1)
    fill8(dY, 0xFF, (size_t)M * N * 4);
    for (int m = 0; m < M; m++) mv(W, dX + (size_t)m * K * 4, dY + (size_t)m * N * 4, 1);
    const std::vector<f32> Ymv = download_vec<f32>(dY, (size_t)M * N);
    const std::vector<f32> got_mv = pick(Ymv, N, ms, ns);
    const int segnb1 = gemm_mv_segment(W, false);
    long long ctl[4] = {0, 0, 0, 0};
    for (int v = 1; v <= 3; v++) ctl[v] = ndiff(emul(H, exp, X, K, ms, ns, segnb1, v), got_mv);
    // GEMM_MV
    std::vector<int> cfgs = {-1};
    if (all_cfgs) cfgs = {-1, 0, 1, 2, 3, 4, 5, 6, 7};
    for (int c : cfgs) {
        gemm_tune.mv_config = c;
        fill8(dY, 0xFF, (size_t)M * N * 4);
        gemm_ex(W, dX, K, dY, N, M, GEMM_MV);
        const std::vector<f32> Y = download_vec<f32>(dY, (size_t)M * N);
        const std::vector<f32> got = pick(Y, N, ms, ns);
        const long long d = ndiff(got, ref1);
        if (d) { printf("  GEMM_MV %s config %d: %lld differ\n", name, c, d); cmp_exact(name, got.data(), ref1.data(), got.size(), 2); }
        bad_g += d;
        long long dd = 0;                                               // every output (not only the checked rows) vs gpu::mv
        for (size_t i = 0; i < Y.size(); i++) dd += !same_bits(Y[i], Ymv[i]);
        bad_direct += dd;
    }
    gemm_tune.mv_config = -1;
    // (the tree-swap control is vacuous with at most 2 blocks per row: any tree over two values is the same sum)
    const bool ok = !bad_mv && !bad_g && !bad_direct && ctl[1] > 0 && (ctl[2] > 0 || K <= 64) && ctl[3] > 0;
    printf("  %-16s %-4s %5d x %-5d M=%-4d rows checked %5zu: mv==emul %s, GEMM_MV==emul %s, GEMM_MV==mv (all %zu outputs) %s; controls differ from mv on "
           "%lld / %lld / %lld of %zu (chain perm / tree swap / seq chain)%s\n",
           name, kname(H, p12), N, K, M, ns.size(), bad_mv ? "NO" : "yes", bad_g ? "NO" : "yes", (size_t)M * N, bad_direct ? "NO" : "yes", ctl[1], ctl[2], ctl[3],
           got_mv.size(), notes.c_str());
    if (!ok) { printf("FAIL mv order %s\n", name); fails++; }
    release(dX); release(dY);
    mat_release(W);
}

// GEMM_ACCUM / GEMM_ACT / strides / row ranges (gemm_range, also packed-12) / ffn_batch(GEMM_MV) == gpu::ffn
static void check_flags(const HostMat& H, bool p12, int M) {
    Mat W = upload_as(H, p12);
    Exc ex;
    if (p12) ex = exc_of(H);
    const int N = H.rows, K = H.cols, ldx = K + 36, ldy = N + 5;
    const f32 clamp = 3.0f;
    const std::vector<f32> X = rand_vec((size_t)M * ldx, 191, 1.5f), Y0 = rand_vec((size_t)M * ldy, 192, 4.0f);
    std::vector<int> ms(M), ns(N);
    for (int i = 0; i < M; i++) ms[i] = i;
    for (int i = 0; i < N; i++) ns[i] = i;
    const std::vector<f32> P = emul(H, p12 ? &ex : nullptr, X, ldx, ms, ns, gemm_mv_segment(W, false));
    const dptr dX = upload_new(X), dY = upload_new(Y0);
    // ACCUM | ACT
    gemm_ex(W, dX, ldx, dY, ldy, M, GEMM_MV | GEMM_ACCUM | GEMM_ACT, clamp);
    std::vector<f32> E((size_t)M * N);
    for (size_t i = 0; i < E.size(); i++) E[i] = P[i] + Y0[(i / N) * ldy + i % N];
    dptr dE = upload_new(E);
    act(dE, M * N, clamp);
    E = download_vec<f32>(dE, E.size());
    std::vector<f32> Y = download_vec<f32>(dY, (size_t)M * ldy);
    long long b1 = 0, pad = 0;
    for (int m = 0; m < M; m++) {
        b1 += ndiff(std::vector<f32>(&Y[(size_t)m * ldy], &Y[(size_t)m * ldy] + N), std::vector<f32>(&E[(size_t)m * N], &E[(size_t)m * N] + N));
        for (int n = N; n < ldy; n++) pad += !same_bits(Y[(size_t)m * ldy + n], Y0[(size_t)m * ldy + n]);
    }
    // ACCUM alone
    upload(dY, Y0.data(), Y0.size() * 4);
    gemm_ex(W, dX, ldx, dY, ldy, M, GEMM_MV | GEMM_ACCUM);
    Y = download_vec<f32>(dY, (size_t)M * ldy);
    long long b2 = 0;
    for (int m = 0; m < M; m++) for (int n = 0; n < N; n++) b2 += !same_bits(Y[(size_t)m * ldy + n], P[(size_t)m * N + n] + Y0[(size_t)m * ldy + n]);
    // row ranges
    long long b3 = 0;
    const dptr dR = alloc((size_t)M * N * 4);
    for (auto [r0, nr] : std::vector<std::pair<int, int>>{{0, 1}, {1, N - 1}, {N / 3, N / 2 + 1}, {N - 1, 1}}) {
        if (nr < 1 || r0 + nr > N) continue;
        gemm_range(W, r0, nr, dX, ldx, dR, nr, M, GEMM_MV);
        const std::vector<f32> R = download_vec<f32>(dR, (size_t)M * nr);
        for (int m = 0; m < M; m++) for (int n = 0; n < nr; n++) b3 += !same_bits(R[(size_t)m * nr + n], P[(size_t)m * N + r0 + n]);
    }
    printf("  flags %-4s %4d x %-5d M=%d ldx=%d ldy=%d: ACCUM|ACT %lld bad, ACCUM %lld bad, padding touched %lld, row ranges (gemm_range) %lld bad\n",
           kname(H, p12), N, K, M, ldx, ldy, b1, b2, pad, b3);
    if (b1 || b2 || pad || b3) { printf("FAIL mv flags\n"); fails++; }
    for (dptr p : {dX, dY, dE, dR}) release(p);
    mat_release(W);
}
static void check_ffn_mv(const char* name, const HostMat& H1, const HostMat& H2, bool p12, int M, f32 clamp) {
    Mat W1 = upload_as(H1, p12), W2 = upload_as(H2, p12);
    const int D = H1.cols, F = H1.rows, O = H2.rows;
    const std::vector<f32> X = rand_vec((size_t)M * D, 15 + M, 2.0f);
    const dptr dX = upload_new(X), dT = alloc((size_t)M * F * 4), dY = alloc((size_t)M * O * 4), dTm = alloc((size_t)M * F * 4), dYm = alloc((size_t)M * O * 4);
    ffn_batch(W1, W2, dX, dT, dY, M, clamp, GEMM_MV);
    for (int m = 0; m < M; m++) ffn(W1, W2, dX + (size_t)m * D * 4, dTm + (size_t)m * F * 4, dYm + (size_t)m * O * 4, 1, clamp);
    const long long bt = ndiff(download_vec<f32>(dT, (size_t)M * F), download_vec<f32>(dTm, (size_t)M * F));
    const long long by = ndiff(download_vec<f32>(dY, (size_t)M * O), download_vec<f32>(dYm, (size_t)M * O));
    // control: the default (seq) ffn_batch is NOT bit-identical to gpu::ffn
    ffn_batch(W1, W2, dX, dT, dY, M, clamp);
    const long long cy = ndiff(download_vec<f32>(dY, (size_t)M * O), download_vec<f32>(dYm, (size_t)M * O));
    printf("  ffn_batch(GEMM_MV) %-10s %-4s %d -> %d -> %d M=%d vs gpu::ffn (B = 1): hidden %lld / %zu differ, output %lld / %zu differ; control seq: %lld differ\n",
           name, kname(H1, p12), D, F, O, M, bt, (size_t)M * F, by, (size_t)M * O, cy);
    if (bt || by || cy == 0) { printf("FAIL ffn mv %s\n", name); fails++; }
    for (dptr p : {dX, dT, dY, dTm, dYm}) release(p);
    mat_release(W1); mat_release(W2);
}
// column segmentation: gpu::mv at B = 4 splits rows wider than its kernel's launchable block; GEMM_MV with mv_batch = 4
// must reproduce it (also with the activation in the last segment and exceptions in the first)
static void check_segments() {
    for (int kind = 0; kind < 3; kind++) {
        const bool p12 = kind == 2;
        const int K = 32768, N = 32, M = 8;
        HostMat H = kind == 0 ? rand_fp8(N, K, 611) : p12 ? p12_bf16(N, K, 612) : rand_bf16(N, K, 613);
        Mat W = upload_as(H, p12);
        Exc ex;
        if (p12) ex = exc_of(H);
        gemm_tune.mv_batch = 4;
        const int segnb = gemm_mv_segment(W, false), segact = gemm_mv_segment(W, true);
        const std::vector<f32> X = rand_vec((size_t)M * K, 614, 0.5f);
        const dptr dX = upload_new(X), dY = alloc((size_t)M * N * 4), dM = alloc((size_t)M * N * 4);
        std::vector<int> ms(M), ns(N);
        for (int i = 0; i < M; i++) ms[i] = i;
        for (int i = 0; i < N; i++) ns[i] = i;
        const std::vector<f32> ref = emul(H, p12 ? &ex : nullptr, X, K, ms, ns, segnb);
        for (int m = 0; m < M; m += 4) mv(W, dX + (size_t)m * K * 4, dM + (size_t)m * N * 4, 4);
        gemm_ex(W, dX, K, dY, N, M, GEMM_MV);
        const long long a = ndiff(download_vec<f32>(dM, (size_t)M * N), ref), b = ndiff(download_vec<f32>(dY, (size_t)M * N), ref);
        // with the activation (fused into the LAST segment): gpu::ffn(W, W2) writes act(W x) to its tmp (W2: any N-column matrix)
        const dptr dT = alloc((size_t)M * N * 4), dTm = alloc((size_t)M * N * 4);
        gemm_ex(W, dX, K, dT, N, M, GEMM_MV | GEMM_ACT, 2.0f);
        long long c = 0;
        {
            Mat W2 = mat_upload(rand_bf16(32, N, 615));
            const dptr dZ = alloc((size_t)M * 32 * 4);
            for (int m = 0; m < M; m += 4) ffn(W, W2, dX + (size_t)m * K * 4, dTm + (size_t)m * N * 4, dZ + (size_t)m * 32 * 4, 4, 2.0f);
            c = ndiff(download_vec<f32>(dT, (size_t)M * N), download_vec<f32>(dTm, (size_t)M * N));
            release(dZ); mat_release(W2);
        }
        gemm_tune.mv_batch = 1;
        printf("  segments %-4s %d x %d at B = 4: %d segment(s) of %d blocks (with act: %d), mv==emul %s, GEMM_MV==emul %s%s\n", kname(H, p12), N, K,
               (K / 32 + segnb - 1) / segnb, segnb, segact, a ? "NO" : "yes", b ? "NO" : "yes", c ? ", act NO" : ", act yes");
        if (a || b || c) { printf("FAIL mv segments\n"); fails++; }
        if (segnb >= K / 32) printf("  NOTE: no column segmentation at B = 4 for %s (the multi-segment path is not exercised by this case)\n", kname(H, p12));
        for (dptr p : {dX, dY, dM, dT, dTm}) release(p);
        mat_release(W);
    }
}
// FP8 with every code (subnormals included) and every scale byte that keeps |W| < 2^128 (the mat-vec applies the scale
// to the block sum: no overflow of individual weights), BF16 specials, packed-12 with exceptions
static HostMat edge_fp8_mv(int rows, int cols, u64 seed) {
    HostMat m = edge_fp8(rows, cols, seed);
    for (auto& s : m.s) s = (u8)std::min<int>(s, 200);
    return m;
}

// the wide form (gemm_mv_scratch) against the plain mat-vec-order kernel, every output bit for bit: formats, exceptions that
// matter, flags, strides, row ranges, a scratch smaller than the product, the reuse of the rearranged input
static void wide_case(const char* name, const HostMat& H, bool p12, int M, size_t scr_rows) {
    Mat W = upload_as(H, p12);
    const int N = H.rows, K = H.cols, ldx = K + 4, ldy = N + 3, Kt = (K + 1023) / 1024 * 1024;
    const std::vector<f32> X = rand_vec((size_t)M * ldx, 99 + N + K, 1.0f), Y0 = rand_vec((size_t)M * ldy, 7, 1.0f);
    const dptr dX = upload_new(X), dY = alloc((size_t)M * ldy * 4), dS = alloc(scr_rows * Kt * 4);
    long long bad = 0, launches = 0;
    for (unsigned f : {0u, (unsigned)GEMM_ACCUM, (unsigned)GEMM_ACT, (unsigned)(GEMM_ACCUM | GEMM_ACT)}) {
        std::vector<f32> r[2];
        for (int w = 0; w < 2; w++) {
            gemm_mv_scratch(w ? dS : 0, w ? scr_rows * Kt * 4 : 0);
            upload(dY, Y0.data(), Y0.size() * 4);
            const long long l0 = gemm_launch_count();
            gemm_ex(W, dX, ldx, dY, ldy, M, GEMM_MV | f, 4.0f);
            if (w && !f) launches = gemm_launch_count() - l0;
            r[w] = download_vec<f32>(dY, Y0.size());
        }
        bad += ndiff(r[0], r[1]);
    }
    if (N >= 600) {                                          // two row ranges, the second one on the same input
        std::vector<f32> r[2];
        for (int w = 0; w < 2; w++) {
            gemm_mv_scratch(w ? dS : 0, w ? scr_rows * Kt * 4 : 0);
            upload(dY, Y0.data(), Y0.size() * 4);
            gemm_range(W, 0, 288, dX, ldx, dY, ldy, M, GEMM_MV);
            gemm_range(W, 288, N - 288, dX, ldx, dY + 288 * 4, ldy, M, GEMM_MV | GEMM_SAME_X);
            r[w] = download_vec<f32>(dY, Y0.size());
        }
        bad += ndiff(r[0], r[1]);
    }
    gemm_mv_scratch(0, 0);
    printf("  wide %-14s %-4s %5d x %-5d M=%-4d scratch %4zu rows: %lld launches, %lld outputs differ from the plain kernel\n", name, kname(H, p12), N, K, M, scr_rows, launches, bad);
    if (bad || launches < 2) { printf("FAIL wide %s\n", name); fails++; }
    for (dptr p : {dX, dY, dS}) release(p);
    mat_release(W);
}
// the wide form with decoded weights (gemm_mv_weights) against the plain mat-vec-order kernel: formats, passes of a row (whole
// warps, 8, 16 and 24 blocks more), row counts, flags, ranges, a matrix that takes the address of another, a full memory;
// FP8 inputs on both sides of the bounds inside which the block scale may be multiplied into the weights; tiny: with GEMM_TINY,
// which must never need the kernel behind (every scale byte and inputs down to the smallest subnormal numbers are its business)
static void decoded_case(const char* name, const HostMat& H, bool p12, int M, int xmode = 0, bool tiny = false) {
    Mat W = upload_as(H, p12);
    const int N = H.rows, K = H.cols, ldx = K + 4, ldy = N + 3, Kt = (K + 1023) / 1024 * 1024;
    const size_t cap = gemm_mv_weights_bytes(W, tiny), scr = (size_t)M / 256 * 256 + 256;
    const unsigned ft = tiny ? GEMM_TINY : 0u;
    std::vector<f32> X = rand_vec((size_t)M * ldx, 199 + N + K, 1.0f);
    const std::vector<f32> Y0 = rand_vec((size_t)M * ldy, 7, 1.0f);
    Rng r(5);
    if (xmode) for (size_t i = 0; i < X.size(); i++) {
        const int c = r.range(0, 9);
        if (c < 3) X[i] = 0.0f;                                                    // as behind the activation
        else if (xmode == 2 && c == 3) X[i] = std::ldexp(X[i], -r.range(60, 140));  // underflows once multiplied
        else if (xmode == 3 && c == 3) X[i] = std::ldexp(X[i], r.range(90, 118));
        else if (xmode == 4 && c < 8) X[i] = std::ldexp(X[i], -r.range(100, 150));  // 2^-150: half of the smallest number
        else if (xmode == 1) X[i] *= X[i] * 1e-6f;
    }
    const dptr dX = upload_new(X), dY = alloc((size_t)M * ldy * 4), dS = alloc(scr * Kt * 4), dW = alloc(cap);
    long long bad = 0, runs = 0; int up = 0;
    for (unsigned f : {0u, (unsigned)GEMM_ACCUM, (unsigned)GEMM_ACT, (unsigned)(GEMM_ACCUM | GEMM_ACT)}) {
        std::vector<f32> y[2];
        for (int w = 0; w < 2; w++) {
            gemm_mv_scratch(w ? dS : 0, w ? scr * Kt * 4 : 0);
            gemm_mv_weights(w ? dW : 0, w ? cap : 0);
            for (int again = 0; again < 1 + w; again++) {                          // the second time from the decoded copy
                upload(dY, Y0.data(), Y0.size() * 4);
                const long long l0 = gemm_launch_count();
                gemm_ex(W, dX, ldx, dY, ldy, M, GEMM_MV | f | ft, 4.0f);
                if (again) runs = gemm_launch_count() - l0;
            }
            y[w] = download_vec<f32>(dY, Y0.size());
            if (w && W.kind == MatKind::FP8) { int v = 0; download(&v, dW + 8, 4); up |= v; }
        }
        bad += ndiff(y[0], y[1]);
    }
    if (N >= 600) {
        std::vector<f32> y[2];
        for (int w = 0; w < 2; w++) {
            gemm_mv_scratch(w ? dS : 0, w ? scr * Kt * 4 : 0);
            gemm_mv_weights(w ? dW : 0, w ? cap : 0);
            upload(dY, Y0.data(), Y0.size() * 4);
            for (int again = 0; again < 1 + w; again++) {
                gemm_range(W, 0, 288, dX, ldx, dY, ldy, M, GEMM_MV | ft);
                gemm_range(W, 288, N - 288, dX, ldx, dY + 288 * 4, ldy, M, GEMM_MV | GEMM_SAME_X | ft);
            }
            y[w] = download_vec<f32>(dY, Y0.size());
        }
        bad += ndiff(y[0], y[1]);
    }
    gemm_mv_scratch(0, 0);
    gemm_mv_weights(0, 0);
    const bool want_up = xmode >= 2 && !tiny;
    const int per = std::max(256, M / 256 * 256);                                  // rows of a launch; one launch and its input each
    printf("  decoded %-14s %-4s %5d x %-5d M=%-4d: %lld outputs differ from the plain kernel; %s, %lld launches\n", name, kname(H, p12), N, K, M, bad,
           tiny ? "scales apart" : up ? "FP8 inputs outside the bounds" : "FP8 inputs inside the bounds", runs);
    if (bad || (up != 0) != want_up || (tiny && runs != 2 * ((M + per - 1) / per))) { printf("FAIL decoded %s\n", name); fails++; }
    for (dptr p : {dX, dY, dS, dW}) release(p);
    mat_release(W);
}
static HostMat narrow_scales(HostMat m) { for (auto& s : m.s) s = (u8)(100 + s % 40); return m; }
static void decoded_forget() {                                                     // two matrices at one address, one after the other
    const HostMat A = rand_bf16(256, 512, 821), B = rand_bf16(256, 512, 822);
    Mat W = upload_as(A, false), V = upload_as(B, false);
    const std::vector<f32> X = rand_vec((size_t)300 * 512, 823, 1.0f);
    const dptr dX = upload_new(X), dY = alloc((size_t)300 * 256 * 4), dS = alloc((size_t)512 * 1024 * 4), dW = alloc(gemm_mv_weights_bytes(W));
    std::vector<f32> y[3];
    gemm_mv_scratch(dS, (size_t)512 * 1024 * 4);
    gemm_mv_weights(dW, gemm_mv_weights_bytes(W));
    gemm_ex(V, dX, 512, dY, 256, 300, GEMM_MV); y[0] = download_vec<f32>(dY, 300 * 256);
    gemm_ex(W, dX, 512, dY, 256, 300, GEMM_MV); y[1] = download_vec<f32>(dY, 300 * 256);
    copy(W.w, V.w, (size_t)256 * 512 * 2);
    gemm_mv_forget_at(W.w);
    gemm_ex(W, dX, 512, dY, 256, 300, GEMM_MV); y[2] = download_vec<f32>(dY, 300 * 256);
    const long long same = ndiff(y[0], y[1]), after = ndiff(y[0], y[2]);
    printf("  decoded, address reused: %lld outputs of the two matrices differ, %lld after gemm_mv_forget_at\n", same, after);
    if (!same || after) { printf("FAIL decoded address reused\n"); fails++; }
    gemm_mv_scratch(0, 0); gemm_mv_weights(0, 0);
    for (dptr p : {dX, dY, dS, dW}) release(p);
    mat_release(W); mat_release(V);
}
// a matrix stored by columns, decoded as a whole from copies of `part` rows at a time (gemm_mv_parts), against the plain kernel on
// the matrix stored by rows; then again after another matrix took the memory, and without enough of it
static void parts_case(const char* name, const HostMat& H, int M, int part, int xmode) {
    Mat W = mat_upload(H), V = mat_upload_cols(H);
    const int N = H.rows, K = H.cols, ldx = K + 4, ldy = N + 3, Kt = (K + 1023) / 1024 * 1024;
    std::vector<f32> X = rand_vec((size_t)M * ldx, 299 + N, 1.0f);
    const std::vector<f32> Y0 = rand_vec((size_t)M * ldy, 8, 1.0f);
    Rng r(6);
    for (f32& x : X) { const int c = r.range(0, 9); x = c < 3 ? 0.0f : c < 6 && xmode ? std::ldexp(x, -r.range(60, 150)) : x; }
    const size_t cap = gemm_mv_weights_bytes(V, true), scr = (size_t)256 * Kt * 4;
    const dptr dX = upload_new(X), dY = alloc(Y0.size() * 4), dS = alloc(scr), dW = alloc(cap), dR = alloc(mat_cols_rows_bytes(V, part));
    std::vector<f32> want;
    upload(dY, Y0.data(), Y0.size() * 4);
    gemm_ex(W, dX, ldx, dY, ldy, M, GEMM_MV);
    want = download_vec<f32>(dY, Y0.size());
    long long bad = 0; bool states = gemm_mv_parts(V.w, N, K) == MvParts::None;                       // no memory lent
    gemm_mv_scratch(dS, scr);
    gemm_mv_weights(dW, cap - 256);
    states = states && gemm_mv_parts(V.w, N, K) == MvParts::None;
    gemm_mv_weights(dW, cap);
    for (int again = 0; again < 2; again++) {
        states = states && gemm_mv_parts(V.w, N, K) == MvParts::Empty;
        for (int r0 = 0; r0 < N; r0 += part) gemm_mv_part(V.w, N, K, mat_cols_to_rows(V, dR, r0, std::min(part, N - r0)), r0);
        states = states && gemm_mv_parts(V.w, N, K) == MvParts::Ready;
        for (int k = 0; k < 2; k++) {
            upload(dY, Y0.data(), Y0.size() * 4);
            gemm_mv_parts_run(V.w, N, K, dX, ldx, dY, ldy, M);
            bad += ndiff(download_vec<f32>(dY, Y0.size()), want);
        }
        gemm_ex(W, dX, ldx, dY, ldy, M, GEMM_MV | GEMM_TINY);                                        // takes the memory
        bad += ndiff(download_vec<f32>(dY, Y0.size()), want);
    }
    gemm_mv_scratch(0, 0); gemm_mv_weights(0, 0);
    printf("  parts   %-14s FP8  %5d x %-5d M=%-4d, %d rows at a time: %lld outputs differ from the plain kernel%s\n", name, N, K, M, part, bad, states ? "" : "; WRONG STATES");
    if (bad || !states) { printf("FAIL parts %s\n", name); fails++; }
    for (dptr p : {dX, dY, dS, dW, dR}) release(p);
    mat_release(W); mat_release(V);
}
static void decoded(bool quick) {
    printf("[7d] mat-vec order, wide form with decoded weights == plain form\n");
    decoded_case("fp8", narrow_scales(rand_fp8(300, 512, 811)), false, 700);
    decoded_case("fp8 activated", narrow_scales(rand_fp8(700, 1024, 812)), false, 300, 1);
    decoded_case("fp8 tiny x", narrow_scales(rand_fp8(300, 1024, 813)), false, 300, 2);
    decoded_case("fp8 huge x", narrow_scales(rand_fp8(300, 1024, 814)), false, 300, 3);
    decoded_case("bf16 40 blk", rand_bf16(700, 1280, 815), false, 1000);
    decoded_case("p12 24 blk", p12_bf16(1000, 768, 816), true, 300);
    decoded_case("p12 48 blk", p12_bf16_sig(650, 1536, 817), true, 65);
    decoded_case("p12 96 blk", p12_bf16_sig(1280, 3072, 818), true, 130);
    decoded_case("one row", narrow_scales(rand_fp8(256, 256, 819)), false, 1);
    decoded_forget();
    decoded_case("tiny x", narrow_scales(rand_fp8(300, 1024, 825)), false, 300, 2, true);
    decoded_case("huge x", narrow_scales(rand_fp8(300, 1024, 826)), false, 300, 3, true);
    decoded_case("to 2^-150", narrow_scales(rand_fp8(300, 512, 827)), false, 700, 4, true);
    decoded_case("any scale", edge_fp8_mv(700, 1280, 828), false, 300, 4, true);         // 40 blocks: absent ones in the second warp
    decoded_case("any scale, 1 row", edge_fp8_mv(256, 256, 829), false, 1, 4, true);
    parts_case("in parts", edge_fp8_mv(700, 1280, 830), 300, 256, 1);
    parts_case("one part", narrow_scales(rand_fp8(256, 512, 831)), 65, 256, 0);
    if (quick) return;
    decoded_case("shared w2", narrow_scales(rand_fp8(3072, 4096, 832)), false, 512, 4, true);
    parts_case("dense w2", narrow_scales(rand_fp8(3072, 12288, 833)), 600, 1280, 1);
    parts_case("dense, any scale", edge_fp8_mv(3072, 12288, 834), 300, 1280, 1);
    decoded_case("wqkvg", rand_bf16(18432, 3072, 820), true, 300);
    decoded_case("ffn w2", narrow_scales(rand_fp8(3072, 12288, 824)), false, 300, 1);
}

static void wide(bool quick) {
    printf("[7w] mat-vec order, wide form == plain form\n");
    wide_case("fp8", rand_fp8(300, 512, 801), false, 700, 700 / 256 * 256 + 256);
    wide_case("fp8 edge", edge_fp8_mv(256, 1024, 802), false, 129, 256);
    wide_case("bf16", rand_bf16(700, 1280, 803), false, 1000, 512);
    wide_case("p12", p12_bf16(1000, 768, 804), true, 300, 512);
    wide_case("p12 big exc", p12_bf16_sig(650, 1536, 805), true, 65, 256);
    wide_case("one row", rand_fp8(256, 256, 806), false, 1, 256);
    if (quick) return;
    wide_case("wqkvg", rand_bf16(18432, 3072, 807), true, 300, 512);
    wide_case("shared w2", rand_fp8(3072, 4096, 808), false, 2048, 2048);
    wide_case("ffn w2", rand_fp8(3072, 12288, 809), false, 600, 512);
}

static void tests(bool quick) {
    wide(quick);
    decoded(quick);
    printf("[7] mat-vec order (GEMM_MV): host emulation == gpu::mv bit for bit; GEMM_MV == emulation == gpu::mv\n");
    check_case("tiny wqkvg", rand_bf16(384, 96, 701), false, 37, 400, true);
    check_case("tiny wqkv", rand_fp8(128, 96, 702), false, 37, 400, true);
    check_case("one block", rand_fp8(5, 32, 703), false, 9, 400, true);
    check_case("odd 131x160", rand_fp8(131, 160, 704), false, 77, 400, true);
    check_case("1056 cols", rand_bf16(70, 1056, 705), false, 13, 400, true);        // 33 blocks: second warp with one lane
    check_case("fp8 edge", edge_fp8_mv(64, 1024, 706), false, 9, 400, true);
    check_case("bf16 special", special_bf16(100, 512, 707), false, 21, 400, true);
    check_case("p12", p12_bf16(150, 256, 708), true, 33, 400, true);
    check_case("p12 1-row", p12_bf16(1, 64, 709), true, 5, 400, true);
    check_case("p12 768", p12_bf16(96, 768, 710), true, 17, 400, true);
    // exceptions that change the sum (order / position of the exception terms): see p12_bf16_sig
    check_case("p12 big exc", p12_bf16_sig(150, 256, 711), true, 33, 400, true);
    check_case("p12 big exc 3072", p12_bf16_sig(96, 3072, 712), true, 17, 400, true);
    if (!quick) {
        check_case("gdp wqkvg", rand_bf16(18432, 3072, 721), false, 9, 64, false);
        check_case("gdp wdb", rand_bf16(96, 3072, 722), false, 300, 96, true);
        check_case("gdp wo", rand_bf16(3072, 1536, 723), false, 13, 96, true);
        check_case("att wqkv", rand_fp8(4608, 3072, 724), false, 7, 64, false);
        check_case("att wo", rand_fp8(3072, 4096, 725), false, 7, 64, false);
        check_case("att idx_wkw", rand_bf16(132, 3072, 726), false, 129, 132, true);
        check_case("moe gate_down", rand_bf16(1280, 3072, 727), false, 65, 96, true);
        check_case("moe up", rand_bf16(3072, 768, 728), false, 65, 96, true);
        check_case("ffn w1", rand_fp8(12288, 3072, 729), false, 5, 48, false);
        check_case("ffn w2", rand_fp8(3072, 12288, 730), false, 5, 48, false);
        check_case("p12 wqkvg", p12_bf16(18432, 3072, 731), true, 5, 64, false);
    }
    check_flags(rand_bf16(131, 160, 741), false, 77);
    check_flags(rand_fp8(96, 384, 742), false, 300);
    check_flags(p12_bf16(150, 256, 743), true, 129);
    check_flags(p12_bf16_sig(150, 256, 744), true, 129);      // Y_old after the exceptions, exceptions that matter
    check_ffn_mv("tiny", rand_fp8(384, 96, 751), rand_fp8(96, 384, 752), false, 37, 16.0f);
    check_ffn_mv("tiny bf16", rand_bf16(64, 96, 753, 0.3f), rand_bf16(96, 64, 754), false, 130, 4.0f);
    check_ffn_mv("tiny p12", p12_bf16(64, 96, 755), p12_bf16(96, 64, 756), true, 33, 4.0f);
    if (!quick) check_ffn_mv("nano", rand_fp8(12288, 3072, 757), rand_fp8(3072, 12288, 758), false, 5, 16.0f);
    check_segments();
}

// ---- real checkpoint tensors (--mv-real): every dense matrix kind of a GDP+MoE block, an attention block, the dense-FFN
// block and the output head, plain and packed-12; gpu::mv == emulation == GEMM_MV bit for bit on a sample of rows
static void real(const std::vector<int>& blocks, bool head) {
    const char* ck_dir = getenv("NC_CKPT");
    if (!ck_dir) die("--mv-real: NC_CKPT not set (dot-source env.ps1)");
    Checkpoint ck = Checkpoint::open(ck_dir);
    printf("[7r] real tensors of %s\n", ck_dir);
    auto one = [&](const std::string& nm, const HostMat& H) {
        const bool can_pack = H.kind == MatKind::BF16;
        for (int p = 0; p < (can_pack ? 2 : 1); p++) {
            check_case(nm.c_str(), H, p == 1, 5, H.rows > 4096 ? 768 : 512, false, 1.0f);
            if (p == 1) { P12Host ph = p12_pack(H); printf("      (%zu packed-12 exceptions in the matrix)\n", ph.ent.size()); }
        }
    };
    for (int b : blocks) {
        BlockHost hb = load_block(ck, b);
        const std::string pre = strf("b%d.", b);
        printf("  block %d: mixer %c ffn %c\n", b, hb.spec.mixer, hb.spec.ffn ? hb.spec.ffn : ' ');
        if (hb.spec.mixer == 'M') { one(pre + "wqkvg", hb.gdp.wqkvg); one(pre + "wdb", hb.gdp.wdb); one(pre + "gdp wo", hb.gdp.wo); }
        else { one(pre + "wqkv", hb.att.wqkv); one(pre + "idx_wq", hb.att.idx_wq); one(pre + "idx_wkw", hb.att.idx_wkw); one(pre + "att wo", hb.att.wo); }
        if (hb.spec.ffn == '-') { one(pre + "w1", hb.ffn.w1); one(pre + "w2", hb.ffn.w2); }
        if (hb.spec.ffn == 'E') { one(pre + "gate_down", hb.moe.gate_down); one(pre + "up", hb.moe.up); one(pre + "sw1", hb.moe.sw1); one(pre + "sw2", hb.moe.sw2); }
    }
    if (head) { HeadHost hh = load_head(ck); one("head", hh.out); }
}

// ---- benchmark (--bench-mv [reps]): seq (default kernel, automatic config) against GEMM_MV (automatic and every config),
// Nano shapes of the pass, M = 512 / 2048 / 4096; two interleaved rounds
static void bench(int reps) {
    printf("device %s, %zu MB free\n", device_name(), mem_free() >> 20);
    const Shape shapes[] = {
        {"gdp wqkvg", 18432, 3072, MatKind::BF16, 32, false, 0}, {"gdp wdb", 96, 3072, MatKind::BF16, 32, false, 32}, {"gdp wo", 3072, 1536, MatKind::BF16, 32, false, 0},
        {"att wqkv", 4608, 3072, MatKind::FP8, 8, false, 8}, {"att wo", 3072, 4096, MatKind::FP8, 8, false, 8}, {"att idx_wq", 512, 3072, MatKind::FP8, 8, false, 8},
        {"att idx_wkw", 132, 3072, MatKind::BF16, 8, false, 8},
        {"moe gate_down", 1280, 3072, MatKind::BF16, 28, false, 0}, {"moe up", 3072, 768, MatKind::BF16, 28, false, 0},
        {"shared w1", 4096, 3072, MatKind::FP8, 28, false, 28}, {"shared w2", 3072, 4096, MatKind::FP8, 28, false, 28},
        {"ffn w1", 12288, 3072, MatKind::FP8, 4, false, 4}, {"ffn w2", 3072, 12288, MatKind::FP8, 4, false, 4},
    };
    const int Ms[] = {512, 2048, 4096};
    const size_t maxx = (size_t)4096 * 12288, maxy = (size_t)4096 * 18432;
    const size_t need = (maxx + maxy) * 4 + ((size_t)18432 * 3072 * 2) + ((size_t)1 << 30);
    if (mem_free() < need) die("bench-mv: %zu MB of VRAM free, %zu MB needed (incl. 1 GB left for the desktop)", mem_free() >> 20, need >> 20);
    const dptr dX = alloc(maxx * 4), dY = alloc(maxy * 4);
    upload(dX, rand_vec(maxx, 1).data(), maxx * 4);
    const dptr dS = alloc((size_t)2048 * 4096 * 4);          // as the pass lends it for micro-batches of 2,048 rows
    gemm_mv_scratch(dS, (size_t)2048 * 4096 * 4);
    const size_t cap = (size_t)160 << 20;
    const dptr dW = alloc(cap);
    double pass[2][3][2] = {};      // [round][M][seq, mv] ms per pass
    double flop[3] = {0, 0, 0};
    double longest = 0;
    printf("%-14s %5s %5s %4s %5s | %8s %7s | %8s %7s | with decoded weights | /seq | plain mv kernel\n", "matrix", "rows", "cols", "kind", "M", "seq ms", "TFLOP/s", "mv ms", "TFLOP/s");
    for (int round = 0; round < 2; round++) {
        for (const Shape& s : shapes) {
            if (g_only && !strstr(s.name, g_only)) continue;
            HostMat h = s.kind == MatKind::FP8 ? narrow_scales(rand_fp8(s.rows, s.cols, 3)) : p12_bf16(s.rows, s.cols, 3);
            Mat W = upload_as(h, s.kind == MatKind::BF16);
            h = HostMat();
            for (int mi = 0; mi < 3; mi++) {
                const int M = Ms[mi];
                const double fl = 2.0 * M * s.rows * s.cols;
                const double ts = time_ms(reps, [&] { gemm(W, dX, dY, M); });
                const double tm = time_ms(reps, [&] { gemm_ex(W, dX, s.cols, dY, s.rows, M, GEMM_MV); });
                longest = std::max(longest, tm);
                gemm_mv_weights(dW, cap);                        // decoded weights: what the pass runs from 8,192 tokens on
                const double td = time_ms(reps, [&] { gemm_ex(W, dX, s.cols, dY, s.rows, M, GEMM_MV); });
                gemm_mv_weights(0, 0);
                printf("%-14s %5d %5d %4s %5d | %8.3f %7.2f | %8.3f %7.2f | decoded %8.3f %7.2f | %6.3f |", s.name, s.rows, s.cols, s.kind == MatKind::FP8 ? "FP8" : "BF16", M, ts,
                       fl / ts * 1e-9, tm, fl / tm * 1e-9, td, fl / td * 1e-9, td / ts);
                if (round == 0) {
                    for (int c = 0; c < 1; c++) {
                        gemm_tune.mv_config = c;
                        printf(" %5.1f", fl / time_ms(reps, [&] { gemm_ex(W, dX, s.cols, dY, s.rows, M, GEMM_MV); }) * 1e-9);
                    }
                    gemm_tune.mv_config = -1;
                }
                printf("\n");
                pass[round][mi][0] += ts * s.per_pass;
                pass[round][mi][1] += td * s.per_pass;
                if (round == 0) flop[mi] += fl * s.per_pass;
            }
            mat_release(W);
        }
        for (int mi = 0; mi < 3; mi++)
            printf("ROUND %d PROJECTED dense GEMM time of a whole pass (40 blocks, no head), M=%d: seq %.1f us/token (%.2f TFLOP/s), mv %.1f us/token (%.2f TFLOP/s), mv/seq %.3f\n",
                   round + 1, Ms[mi], pass[round][mi][0] * 1e3 / Ms[mi], flop[mi] / pass[round][mi][0] * 1e-9, pass[round][mi][1] * 1e3 / Ms[mi],
                   flop[mi] / pass[round][mi][1] * 1e-9, pass[round][mi][1] / pass[round][mi][0]);
    }
    printf("longest single GEMM_MV call measured: %.2f ms\n", longest);
    gemm_mv_scratch(0, 0);
    release(dX); release(dY); release(dS); release(dW);
}
}  // namespace mvo

// ------------------------------------------------------------------------------------------------ main
int main(int argc, char** argv) {
    bool do_bench = false, quick = false;
    int reps = 10;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--die-case") && i + 1 < argc) return die_case(atoi(argv[i + 1]));
        else if (!strcmp(argv[i], "--oob-case")) return rv::oob_child();
        else if (!strcmp(argv[i], "--bench")) { do_bench = true; if (i + 1 < argc && argv[i + 1][0] != '-') reps = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "--quick")) quick = true;
        else if (!strcmp(argv[i], "--only") && i + 1 < argc) g_only = argv[++i];
        else if (!strcmp(argv[i], "--minb")) { init(); bench_minb(5); return 0; }
        // [7] mat-vec order only: --mv (all), --mv-quick (no Nano-size shapes), --mv-real <blocks, comma-separated | -> none> [head],
        // --bench-mv [reps]
        else if (!strcmp(argv[i], "--mv") || !strcmp(argv[i], "--mv-quick")) {
            init();
            Timer t;
            mvo::tests(!strcmp(argv[i], "--mv-quick"));
            printf("total %.1f s\n", t.sec());
            printf(fails ? "ALL: FAIL (%d)\n" : "ALL: PASS\n", fails);
            return fails ? 1 : 0;
        } else if (!strcmp(argv[i], "--mv-wide")) {
            init();
            mvo::wide(false);
            mvo::decoded(false);
            printf(fails ? "ALL: FAIL (%d)\n" : "ALL: PASS\n", fails);
            return fails ? 1 : 0;
        } else if (!strcmp(argv[i], "--mv-real") && i + 1 < argc) {
            init();
            Timer t;
            std::vector<int> blocks;
            for (const char* p = argv[i + 1]; *p;) { if (*p >= '0' && *p <= '9') { blocks.push_back(atoi(p)); while (*p >= '0' && *p <= '9') p++; } else p++; }
            mvo::real(blocks, i + 2 < argc && !strcmp(argv[i + 2], "head"));
            printf("total %.1f s\n", t.sec());
            printf(fails ? "ALL: FAIL (%d)\n" : "ALL: PASS\n", fails);
            return fails ? 1 : 0;
        } else if (!strcmp(argv[i], "--mv-info")) {         // registers / occupancy of the mat-vec-order kernels
            init();
            for (int kind = 0; kind < 3; kind++) {
                HostMat h = kind == 0 ? rand_fp8(64, 3072, 1) : rand_bf16(64, 3072, 1);
                Mat W = mvo::upload_as(h, kind == 2);
                for (int c = 0; c < 8; c++) {
                    gemm_tune.mv_config = c;
                    const GemmPlan p = gemm_plan_mv(W, 4096);
                    printf("%s config %d: %dx%d tile, %d threads, %d registers, %d blocks per SM\n", kind == 0 ? "FP8" : kind == 1 ? "BF16" : "P12", c, p.bm, p.bn, p.threads, p.regs, p.occupancy);
                }
                gemm_tune.mv_config = -1;
                const GemmPlan s = gemm_plan(W, 4096);
                printf("  seq auto: config %d %dx%d, %d threads, %d registers, %d blocks per SM\n", s.config, s.bm, s.bn, s.threads, s.regs, s.occupancy);
                mat_release(W);
            }
            return 0;
        } else if (!strcmp(argv[i], "--bench-mv")) {
            init();
            int r = 5;
            if (i + 1 < argc && argv[i + 1][0] != '-') r = atoi(argv[++i]);
            if (i + 2 < argc && !strcmp(argv[i + 1], "--only")) g_only = argv[i + 2];
            mvo::bench(r);
            return 0;
        }
        else die("unknown argument %s", argv[i]);
    }
    init();
    if (do_bench) { bench(reps); return 0; }
    printf("device %s, %zu MB free\n", device_name(), mem_free() >> 20);
    Timer t;

    printf("[1] GEMM == host fma chain, bit for bit\n");
    // tiny-model shapes and odd sizes, every configuration and BK
    const std::vector<int> smallM = {1, 3, 5, 64, 127, 129, 300};
    check_gemm("tiny wqkvg", rand_bf16(384, 96, 1), smallM, 400, true);
    check_gemm("tiny wdb", rand_bf16(8, 96, 2), smallM, 400, true);
    check_gemm("tiny wo", rand_bf16(96, 32, 3), smallM, 400, true);
    check_gemm("tiny wqkv", rand_fp8(128, 96, 4), smallM, 400, true);
    check_gemm("tiny att wo", rand_fp8(96, 64, 5), smallM, 400, true);
    check_gemm("tiny ffn w2", rand_fp8(96, 384, 6), smallM, 400, true);
    check_gemm("odd N=1", rand_bf16(1, 64, 7), {1, 2, 200}, 400, true);
    check_gemm("odd N=3", rand_fp8(3, 32, 8), {1, 7, 130}, 400, true);
    check_gemm("odd N=131", rand_bf16(131, 160, 9), {1, 3, 1000}, 1000, true);
    check_gemm("odd N=200", rand_fp8(200, 224, 10), {65, 1000}, 1000, true);
    check_gemm("fp8 edge", edge_fp8(64, 1024, 11), {1, 3, 129}, 400, true);
    check_gemm("fp8 edge2", edge_fp8(130, 288, 12), {1000}, 1000, false);
    check_gemm("bf16 special", special_bf16(100, 512, 13), {1, 3, 1000}, 1000, true);
    check_gemm("p12", p12_bf16(150, 256, 14), {1, 3, 1000}, 1000, true, true);
    check_gemm("p12 1-row", p12_bf16(1, 64, 15), {1, 300}, 400, false, true);
    if (!quick) {
        // Nano shapes, M = 1000 / 4096 (rows checked: a sample incl. first / last)
        check_gemm("gdp wqkvg", rand_bf16(18432, 3072, 21), {512, 4096}, 24, false);
        check_gemm("gdp wdb", rand_bf16(96, 3072, 22), {1, 4096}, 64, true);
        check_gemm("gdp wo", rand_bf16(3072, 1536, 23), {3, 1000}, 48, true);
        check_gemm("att wqkv", rand_fp8(4608, 3072, 24), {2048}, 32, false);
        check_gemm("att wo", rand_fp8(3072, 4096, 25), {1000}, 32, false);
        check_gemm("moe gate_down", rand_bf16(1280, 3072, 26), {1, 4096}, 48, true);
        check_gemm("moe up", rand_bf16(3072, 768, 27), {4096}, 48, false);
        check_gemm("ffn w1", rand_fp8(12288, 3072, 28), {1000}, 16, false);
        check_gemm("ffn w2", rand_fp8(3072, 12288, 29), {1000}, 16, false);
    }

    printf("[2] GEMM vs the token-by-token mat-vec (gpu::mv, 4 rows per call)\n");
    check_vs_mv("tiny wqkvg", rand_bf16(384, 96, 31), 37);
    check_vs_mv("tiny wqkv", rand_fp8(128, 96, 32), 37);
    check_vs_mv("fp8 edge", edge_fp8(64, 512, 33), 9);
    check_vs_mv("odd", rand_fp8(131, 160, 34), 1000);
    if (!quick) {
        check_vs_mv("gdp wo", rand_bf16(3072, 1536, 35), 13);
        check_vs_mv("att wqkv", rand_fp8(4608, 3072, 36), 6);
    }

    printf("[3] flags, strides, decode-once, FFN\n");
    check_flags_strides(rand_bf16(131, 160, 41), 77);
    check_flags_strides(rand_fp8(96, 384, 42), 300);
    check_decode_once("bf16", special_bf16(100, 512, 43), 70, false);
    check_decode_once("fp8 edge", edge_fp8(64, 1024, 44), 33, false);
    check_decode_once("fp8", rand_fp8(200, 224, 45), 130, false);
    check_decode_once("p12", p12_bf16(150, 256, 46), 129, true);
    check_ffn("tiny", rand_fp8(384, 96, 51), rand_fp8(96, 384, 52), 37, 16.0f);
    check_ffn("tiny bf16", rand_bf16(64, 96, 53, 0.3f), rand_bf16(96, 64, 54), 130, 4.0f);
    if (!quick) check_ffn("nano", rand_fp8(12288, 3072, 55), rand_fp8(3072, 12288, 56), 9, 16.0f);
    check_split(rand_bf16(131, 160, 57), 1000);
    check_split(rand_fp8(96, 384, 58), 777);
    if (!quick) check_huge_m(rand_bf16(1280, 3072, 59), 65536);

    printf("[4] element-wise batch kernels vs linear.cpp (bit for bit)\n");
    check_residual(37, 96);
    check_residual(1000, 3072);
    check_residual(5, 1000);
    check_residual(9, 33);
    check_small_elt(37, 96);
    check_small_elt(1000, 3072);
    check_small_elt(3, 33);

    printf("[5] die() paths\n");
    check_die_paths(argv[0]);

    printf("[6] review: independent reference, guards, launch-geometry independence, large M, out-of-bounds\n");
    rv::fuzz(quick ? 24 : 60, 20261218);
    rv::geometry("FP8", rand_fp8(515, 1024, 61), 1500);
    rv::geometry("BF16", rand_bf16(1280, 768, 62), 2100);
    rv::gather_scatter_big();
    rv::check_oob(argv[0]);
    if (!quick) {
        rv::huge_fp8(65536);
        rv::elementwise_big();
    }
    mvo::tests(quick);

    printf("total %.1f s\n", t.sec());
    if (fails) { printf("ALL: FAIL (%d)\n", fails); return 1; }
    printf("ALL: PASS\n");
    return 0;
}
