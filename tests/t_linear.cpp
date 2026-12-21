// t_linear — self-checking test + benchmark of src/gpu/linear (DESIGN.md §5.2).
//   t_linear.exe              correctness tests, then the benchmark on Nano shapes (stream-cold protocol)
//   t_linear.exe --no-bench   correctness only           --quick  smaller benchmark (no 262144-row matrix)
//   t_linear.exe --bench-only benchmark only (still verifies the 262144-row matrix)
//   t_linear.exe --adv-only   only the adversarial tests (namespace adv), no benchmark
//   t_linear.exe --die-case N internal: child process of adv::die_paths (one invalid call that must die())
//   tuning aids, no pass/fail: --sweep (R x RU sweep of mv per shape), --sweep-from N, --fine (R in steps of 2: shows
//   where the grid exceeds the concurrently running blocks), --info (registers / launchable threads per mv kernel)
//   packed-12 BF16 (namespace p12t; also part of the default run): --p12-only [--no-real] (correctness incl. real
//   checkpoint tensors from %NC_CKPT% and the verifier / view die() paths), --p12-bench [reps] (BF16 vs packed,
//   stream-cold, per-token estimate), --p12-sweep (launch geometry), --p12-variants (exception-handling alternatives),
//   --p12-startup (every BF16 matrix of the real model: host pack + verify cost, and mat_upload plain vs packed)
//   review of the packed format (namespace rvb; also part of the default run): --rvb-only [--no-real] (independent
//   decoder, bit-exact fp32 emulation of the kernel order, one-hot, verifier bit flips), --rvb-bench / --rvb-bench-real
//   (plain vs packed, interleaved passes, gaussian / real checkpoint tensors)
//   second review (namespace rv2; also part of the default run): --rv2-only [--no-real] (device readback of packed
//   matrices incl. the whole real unembedding, ffn in column segments, fallback in a later chunk, address reuse, pack OFF)
//   review P3 (namespace p3; also part of the default run): --p3-only [--no-real]: wqkvg|wdb concatenated, one
//   mat-vec, every row bit-identical to the two separate launches (B = 1..4, pack off / on, synthetic and real tensors)
// Every reference below is a plain scalar loop written from docs/spec (01 §5, 02 §2-4) with double accumulation.
#include "../src/gpu/linear.h"
#include "../src/gpu/small.h"
#include <algorithm>
#include <atomic>
#include <thread>
using namespace nc;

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
    double uni() { return (double)(next() >> 11) / 9007199254740992.0; }        // [0, 1)
    f32 sym(f32 a = 1.0f) { return (f32)((uni() * 2.0 - 1.0) * a); }             // (-a, a)
    int range(int lo, int hi) { return lo + (int)(next() % (u64)(hi - lo + 1)); } // inclusive
};

template <class F> static void par_rows(int n, F f) {   // f(begin, end)
    const int nt = n >= 256 ? 6 : 1;
    std::atomic<int> next{0};
    const int grain = std::max(1, n / (nt * 8));
    auto work = [&] { for (;;) { int b = next.fetch_add(grain); if (b >= n) break; f(b, std::min(n, b + grain)); } };
    std::vector<std::thread> th;
    for (int t = 1; t < nt; t++) th.emplace_back(work);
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
static void fill_codes(u8* p, size_t n, Rng& r) {   // uniformly random E4M3 codes, never the NaN codes
    for (size_t i = 0; i < n; i++) { u8 v = (u8)(r.next() >> 24); if ((v & 0x7F) == 0x7F) v ^= 0x10; p[i] = v; }
}
static HostMat rand_fp8(int rows, int cols, u64 seed) {
    HostMat m = new_mat(MatKind::FP8, rows, cols);
    Rng r(seed);
    fill_codes(m.w.data(), m.w.size(), r);
    for (auto& s : m.s) s = (u8)r.range(103, 151);          // block scales 2^-24 .. 2^24
    return m;
}
// rows cycle through: one block with every code and scale 0..230 (x2), one block of subnormal codes only with
// scale 20..255, dense rows; the other blocks are +-0 with arbitrary scale bytes 0..255.
static HostMat edge_fp8(int rows, int cols, u64 seed) {
    HostMat m = new_mat(MatKind::FP8, rows, cols);
    const int nb = cols / 32;
    Rng r(seed);
    for (int row = 0; row < rows; row++) {
        const int cls = row & 3;
        u8* w = &m.w[(size_t)row * cols];
        u8* s = &m.s[(size_t)row * nb];
        if (cls == 3) {
            fill_codes(w, cols, r);
            for (int j = 0; j < nb; j++) s[j] = (u8)r.range(120, 134);
            continue;
        }
        for (int c = 0; c < cols; c++) w[c] = (r.next() & 1) ? 0x80 : 0x00;
        for (int j = 0; j < nb; j++) s[j] = (u8)(r.next() & 255);
        const int jb = (row * 7) % nb;
        if (cls == 2) {
            for (int c = 0; c < 32; c++) w[32 * jb + c] = (u8)((r.next() & 7) | ((r.next() & 1) << 7));
            w[32 * jb + (row % 32)] = (u8)(1 + row % 7);
            s[jb] = (u8)(20 + (row / 4 * 5) % 236);
        } else {
            fill_codes(w + 32 * jb, 32, r);
            s[jb] = (u8)((row / 4 * 13 + cls * 7) % 231);
        }
    }
    return m;
}
// random bf16 bit patterns: sign, exponent field 0x70..0x7F (|w| in 2^-15 .. 2), 7 mantissa bits
static void fill_bf16(u8* p, size_t n_weights, Rng& r) {
    u16* q = (u16*)p;
    size_t i = 0;
    for (; i + 4 <= n_weights; i += 4) {
        u64 v = r.next();
        for (int k = 0; k < 4; k++) { u32 t = (u32)(v >> (16 * k)) & 0xFFFFu; q[i + k] = (u16)((t & 0x807Fu) | ((0x70u + ((t >> 7) & 0xFu)) << 7)); }
    }
    for (; i < n_weights; i++) { u32 t = (u32)r.next() & 0xFFFFu; q[i] = (u16)((t & 0x807Fu) | ((0x70u + ((t >> 7) & 0xFu)) << 7)); }
}
static HostMat rand_bf16(int rows, int cols, u64 seed) {
    HostMat m = new_mat(MatKind::BF16, rows, cols);
    Rng r(seed);
    fill_bf16(m.w.data(), (size_t)rows * cols, r);
    return m;
}
// rows cycle through: one block of bf16 subnormals in a row of +-0, one block of huge values (2^50..2^110),
// dense rows with sprinkled zeros, one block spanning the whole finite exponent range below 2^113.
static HostMat edge_bf16(int rows, int cols, u64 seed) {
    HostMat m = new_mat(MatKind::BF16, rows, cols);
    const int nb = cols / 32;
    Rng r(seed);
    u16* q = (u16*)m.w.data();
    for (int row = 0; row < rows; row++) {
        u16* w = q + (size_t)row * cols;
        const int cls = row & 3, jb = (row * 5) % nb;
        if (cls == 2) {
            fill_bf16((u8*)w, cols, r);
            for (int c = row % 3; c < cols; c += 3) w[c] = (r.next() & 1) ? 0x8000 : 0x0000;
            continue;
        }
        for (int c = 0; c < cols; c++) w[c] = (r.next() & 1) ? 0x8000 : 0x0000;
        for (int c = 0; c < 32; c++) {
            const u32 t = (u32)r.next();
            u32 e;
            if (cls == 0) e = 0;                                   // subnormal (or zero)
            else if (cls == 1) e = 127 + 50 + (t >> 8) % 61;        // 2^50 .. 2^110
            else e = 1 + (t >> 8) % 239;                            // 2^-126 .. 2^112
            w[32 * jb + c] = (u16)((t & 0x8000u) | (e << 7) | (t & 0x7Fu));
        }
        if (cls == 0) w[32 * jb + (row % 32)] = (u16)(1 + row % 127);
    }
    return m;
}

// ------------------------------------------------------------------------------------------------ scalar references
// spec 01 §5.2-5.3: W[r][c] = e4m3(code) * 2^(scale byte - 127) ; BF16: the upper half of an fp32 bit pattern.
// bug = 1: subnormal codes decoded as normals ; bug = 2: scale built as a single float (both used to prove that the
// edge matrices can tell a wrong kernel from a right one).
static double weight_ref(const HostMat& M, size_t r, size_t c, int bug = 0) {
    if (M.kind == MatKind::BF16) {
        const u8* p = &M.w[(r * M.cols + c) * 2];
        return (double)bf16_to_f32((u16)(p[0] | (p[1] << 8)));
    }
    const u8 code = M.w[r * M.cols + c], sb = M.s[r * (M.cols / 32) + c / 32];
    double v = (double)e4m3_to_f32(code);
    if (bug == 1 && (code & 0x78) == 0) { v = std::ldexp(1.0 + (code & 7) / 8.0, -7); if (code & 0x80) v = -v; }
    double sc = std::ldexp(1.0, (int)sb - 127);
    if (bug == 2) sc = (double)bits_f32((u32)sb << 23);
    return v * sc;
}
// y[b*rows + r] = sum_c W[r][c] x[b*cols + c]; l1 = the same with absolute values (error scale)
static void mv_ref(const HostMat& M, const f32* x, int B, std::vector<double>& y, std::vector<double>& l1, int bug = 0) {
    const int rows = M.rows, cols = M.cols;
    y.assign((size_t)B * rows, 0.0);
    l1.assign((size_t)B * rows, 0.0);
    par_rows(rows, [&](int r0, int r1) {
        std::vector<double> w(cols);
        for (int r = r0; r < r1; r++) {
            for (int c = 0; c < cols; c++) w[c] = weight_ref(M, r, c, bug);
            for (int b = 0; b < B; b++) {
                double acc = 0, mag = 0;
                const f32* xb = x + (size_t)b * cols;
                for (int c = 0; c < cols; c++) { const double t = w[c] * (double)xb[c]; acc += t; mag += std::fabs(t); }
                y[(size_t)b * rows + r] = acc;
                l1[(size_t)b * rows + r] = mag;
            }
        }
    });
}
// max over the first B rows of |got - ref| / l1 (an absolute slack of `slack` covers results in the fp32 subnormal range)
static double mv_err(const f32* got, const std::vector<double>& ref, const std::vector<double>& l1, size_t n, double slack) {
    double worst = 0;
    for (size_t i = 0; i < n; i++) {
        const double g = got[i];
        double e;
        if (!(g == g) || std::isinf(g) || !(ref[i] == ref[i]) || !(l1[i] == l1[i])) e = 1e30;
        else if (l1[i] == 0) e = g == 0 ? 0 : 1e30;
        else e = std::max(0.0, std::fabs(g - ref[i]) - slack) / l1[i];
        worst = std::max(worst, e);
    }
    return worst;
}
static const double TOL = 1e-5;

static std::vector<f32> make_x(int n, u64 seed, int mode) {   // mode 0: uniform (-1,1) ; 1: |x| in [0.25,1] ; 2: zeros
    std::vector<f32> x(n);
    Rng r(seed);
    for (auto& v : x) {
        if (mode == 0) v = r.sym();
        else if (mode == 1) { f32 u = (f32)(0.25 + 0.75 * r.uni()); v = (r.next() & 1) ? -u : u; }
        else v = 0.0f;
    }
    return x;
}

static const u32 NANBITS = 0xFFFFFFFFu;
static const int GUARD = 64;
// device buffer of n floats + GUARD floats, everything prefilled with NaN (0xFFFFFFFF)
static gpu::dptr nan_buf(size_t n) {
    gpu::dptr p = gpu::alloc_n<f32>(n + GUARD);
    gpu::fill8(p, 0xFF, (n + GUARD) * 4);
    return p;
}
static bool guard_ok(const std::vector<f32>& v, size_t n) {
    for (size_t i = n; i < v.size(); i++) if (f32_bits(v[i]) != NANBITS) return false;
    return true;
}

// uploads M and checks mv for the given batch sizes (and optionally explicit geometries); returns the worst error
static double test_mv(const char* tag, const HostMat& M, const std::vector<int>& Bs, u64 seed, int xmode,
                      const std::vector<gpu::MvGeom>& geoms = {}) {
    const int rows = M.rows, cols = M.cols;
    gpu::Mat G = gpu::mat_upload(M);
    std::vector<f32> x = make_x(4 * cols, seed, xmode);
    std::vector<double> ref, l1;
    mv_ref(M, x.data(), 4, ref, l1);
    gpu::dptr dx = gpu::upload_new(x);
    double worst = 0;
    bool ok = true;
    const double slack = 3e-45 * cols;
    auto run = [&](int B, const gpu::MvGeom* g) {
        gpu::dptr dy = nan_buf((size_t)B * rows);
        if (g) gpu::mv_g(G, dx, dy, B, *g); else gpu::mv(G, dx, dy, B);
        std::vector<f32> y = gpu::download_vec<f32>(dy, (size_t)B * rows + GUARD);
        gpu::release(dy);
        const double e = mv_err(y.data(), ref, l1, (size_t)B * rows, slack);
        const bool g_ok = guard_ok(y, (size_t)B * rows);
        if (!(e <= TOL) || !g_ok) {
            ok = false;
            printf("  FAIL mv %s B=%d%s err=%.3g guard=%s\n", tag, B, g ? strf(" R=%d RU=%d", g->R, g->RU).c_str() : "", e, g_ok ? "ok" : "OVERWRITTEN");
        }
        worst = std::max(worst, e);
    };
    for (int B : Bs) {
        run(B, nullptr);
        for (const gpu::MvGeom& g : geoms) run(B, &g);
    }
    gpu::release(dx);
    gpu::mat_release(G);
    printf("mv %-4s %6dx%-5d %-22s B=", M.kind == MatKind::FP8 ? "FP8" : "BF16", rows, cols, tag);
    for (size_t i = 0; i < Bs.size(); i++) printf("%s%d", i ? "," : "", Bs[i]);
    printf("%s  max_err=%.2e  %s\n", geoms.empty() ? "" : " +geoms", worst, ok ? "PASS" : "FAIL");
    if (!ok) fails++;
    return worst;
}

// ------------------------------------------------------------------------------------------------ mv tests
static void tests_mv() {
    const std::vector<int> B124 = {1, 2, 4}, B1234 = {1, 2, 3, 4};
    const std::vector<gpu::MvGeom> geoms = {{1, 1}, {3, 1}, {3, 2}, {8, 2}, {16, 1}, {64, 2}, {5000, 2}};
    for (MatKind k : {MatKind::FP8, MatKind::BF16}) {
        printf("mv kernel %-4s registers/thread (launchable threads/block):", k == MatKind::FP8 ? "FP8" : "BF16");
        for (int B = 1; B <= 4; B++)
            for (int ru = 1; ru <= 2; ru++) {
                const gpu::MvInfo a = gpu::mv_info(k, B, ru, false), b = gpu::mv_info(k, B, ru, true);
                printf("  B=%d RU=%d: %d (%d)%s", B, ru, a.regs, a.max_threads, (a.regs == b.regs && a.max_threads == b.max_threads) ? "" : strf(" act %d (%d)", b.regs, b.max_threads).c_str());
            }
        printf("\n");
    }

    // the lab's EDGE problem (546 = 17*32 + 2 rows) with every batch size and odd launch geometries
    {
        HostMat E = edge_fp8(546, 3072, 777);
        test_mv("edge", E, B1234, 11, 1, geoms);
        test_mv("edge, x=0", E, B124, 12, 2);
        // checker self-test: the same GPU result must NOT match references with a wrong decode / a wrong scale
        gpu::Mat G = gpu::mat_upload(E);
        std::vector<f32> x = make_x(4 * 3072, 11, 1);
        gpu::dptr dx = gpu::upload_new(x), dy = nan_buf(546);
        gpu::mv(G, dx, dy, 1);
        std::vector<f32> y = gpu::download_vec<f32>(dy, 546);
        std::vector<double> ref, l1;
        mv_ref(E, x.data(), 1, ref, l1, 1);
        const double e1 = mv_err(y.data(), ref, l1, 546, 0);
        mv_ref(E, x.data(), 1, ref, l1, 2);
        const double e2 = mv_err(y.data(), ref, l1, 546, 0);
        printf("checker self-test: err vs subnormal-as-normal reference %.2e, vs single-factor-scale reference %.2e (both must exceed %.0e)  %s\n",
               e1, e2, TOL, (e1 > TOL && e2 > TOL) ? "PASS" : "FAIL");
        EXPECT(e1 > TOL && e2 > TOL);
        gpu::release(dx); gpu::release(dy); gpu::mat_release(G);
    }
    test_mv("edge", edge_bf16(546, 3072, 778), B1234, 13, 1, geoms);
    test_mv("edge, x=0", edge_bf16(546, 3072, 778), B124, 14, 2);

    // tiny synthetic configuration (dim 96): every dense matrix shape it produces, both kinds, edge and random data
    struct Sh { int rows, cols; };
    const Sh tiny[] = {{384, 96}, {8, 96}, {96, 32}, {128, 96}, {96, 64}, {64, 96}, {34, 96}, {48, 96}, {192, 96}, {96, 192},
                       {96, 384}, {512, 96}, {1, 32}, {1, 96}, {7, 64}, {33, 192}, {257, 384}, {70, 1056},
                       {3, 32768}, {37, 20032}};      // the last two are wider than one thread block: column segments
    u64 seed = 100;
    auto ns = [&] { return seed++; };
    for (const Sh& s : tiny) {
        test_mv("tiny random", rand_fp8(s.rows, s.cols, ns()), B1234, ns(), 0);
        test_mv("tiny edge", edge_fp8(s.rows, s.cols, ns()), B1234, ns(), 1, {{1, 1}, {3, 2}, {64, 2}});
        test_mv("tiny random", rand_bf16(s.rows, s.cols, ns()), B1234, ns(), 0);
        test_mv("tiny edge", edge_bf16(s.rows, s.cols, ns()), B1234, ns(), 1, {{1, 1}, {3, 2}, {64, 2}});
    }
    // Nano shapes (the 262144-row matrix is checked in the benchmark section, built chunk by chunk)
    test_mv("nano shared w1", rand_fp8(4096, 3072, ns()), B124, ns(), 0);
    test_mv("nano shared w2", rand_fp8(3072, 4096, ns()), B124, ns(), 0);
    test_mv("nano ffn w1", rand_fp8(12288, 3072, ns()), B124, ns(), 0);
    test_mv("nano ffn w2", rand_fp8(3072, 12288, ns()), B124, ns(), 0);
    test_mv("nano attn wqkv", rand_fp8(4608, 3072, ns()), B124, ns(), 0);
    test_mv("nano mtp_linear", rand_fp8(3072, 6144, ns()), B124, ns(), 0);
    test_mv("nano gdp wqkvg", rand_bf16(18432, 3072, ns()), B124, ns(), 0);
    test_mv("nano gate|down", rand_bf16(1280, 3072, ns()), B124, ns(), 0);
    test_mv("nano gdp wo", rand_bf16(3072, 1536, ns()), B124, ns(), 0);
    test_mv("nano up_proj", rand_bf16(3072, 768, ns()), B124, ns(), 0);
    test_mv("nano gdp wdb", rand_bf16(96, 3072, ns()), B124, ns(), 0);
}

// ------------------------------------------------------------------------------------------------ act / ffn
static void tests_act_ffn() {
    {   // act: spec 02 §4, act(a) = relu(clamp*tanh(a/clamp))^2
        const int n = 1000 + 37;
        std::vector<f32> v(n);
        Rng r(5);
        for (int i = 0; i < n; i++) {
            const int m = i % 8;
            v[i] = m == 0 ? 0.0f : m == 1 ? -0.0f : m == 2 ? r.sym(1e-3f) : m == 3 ? r.sym(1.0f) : m == 4 ? r.sym(16.0f)
                 : m == 5 ? r.sym(100.0f) : m == 6 ? r.sym(1e4f) : r.sym(1e-10f);
        }
        double worst = 0;
        for (f32 clamp : {16.0f, 3.0f}) {
            gpu::dptr d = nan_buf(n);
            gpu::upload(d, v.data(), (size_t)n * 4);
            gpu::act(d, n, clamp);
            std::vector<f32> y = gpu::download_vec<f32>(d, (size_t)n + GUARD);
            gpu::release(d);
            EXPECT(guard_ok(y, n));
            for (int i = 0; i < n; i++) {
                const double a = v[i];
                const double ref = a > 0 ? std::pow((double)clamp * std::tanh(a / (double)clamp), 2.0) : 0.0;
                const double e = std::fabs((double)y[i] - ref) / std::max(std::fabs(ref), 1e-30);
                if (ref == 0) EXPECT(y[i] == 0.0f); else worst = std::max(worst, e);
                // and against base.h's fp32 function (a few ulp of tanhf)
                EXPECT(std::fabs(y[i] - clamped_relu2(v[i], clamp)) <= 4e-6f * std::fabs(clamped_relu2(v[i], clamp)));
            }
        }
        printf("act n=%d clamp 16 and 3: max_rel_err=%.2e  %s\n", n, worst, worst <= 4e-6 ? "PASS" : "FAIL");
        EXPECT(worst <= 4e-6);
    }
    // ffn: y = W2 act(W1 x), tmp = act(W1 x); also the unfused sequence mv + act + mv must agree
    struct Sh { int in, hid; MatKind k; f32 clamp; const char* tag; };
    const Sh shapes[] = {{96, 384, MatKind::FP8, 16.0f, "tiny dense ffn"}, {96, 192, MatKind::FP8, 16.0f, "tiny shared"},
                         {96, 64, MatKind::BF16, 2.0f, "tiny bf16"}, {3072, 4096, MatKind::FP8, 16.0f, "nano shared"},
                         {3072, 12288, MatKind::FP8, 16.0f, "nano dense ffn"},
                         {32768, 64, MatKind::FP8, 16.0f, "wide W1 (segments)"}, {64, 32768, MatKind::BF16, 16.0f, "wide W2 (segments)"}};
    u64 seed = 900;
    for (const Sh& s : shapes) {
        HostMat W1 = s.k == MatKind::FP8 ? rand_fp8(s.hid, s.in, seed++) : rand_bf16(s.hid, s.in, seed++);
        HostMat W2 = s.k == MatKind::FP8 ? rand_fp8(s.in, s.hid, seed++) : rand_bf16(s.in, s.hid, seed++);
        if (s.k == MatKind::FP8) {   // scales such that W1 x spans both sides of the clamp
            Rng r(seed++);
            for (auto& b : W1.s) b = (u8)r.range(118, 124);
            for (auto& b : W2.s) b = (u8)r.range(110, 122);
        }
        std::vector<f32> x = make_x(4 * s.in, seed++, 0);
        // reference
        std::vector<double> a, al1, yref, yl1;
        mv_ref(W1, x.data(), 4, a, al1);
        std::vector<f32> z(a.size());
        std::vector<double> zref(a.size());
        int n_sat = 0, n_pos = 0;
        for (size_t i = 0; i < a.size(); i++) {
            zref[i] = a[i] > 0 ? std::pow((double)s.clamp * std::tanh(a[i] / (double)s.clamp), 2.0) : 0.0;
            z[i] = (f32)zref[i];
            n_pos += a[i] > 0; n_sat += a[i] > 2 * s.clamp;
        }
        mv_ref(W2, z.data(), 4, yref, yl1);
        gpu::Mat G1 = gpu::mat_upload(W1), G2 = gpu::mat_upload(W2);
        gpu::dptr dx = gpu::upload_new(x);
        double worst = 0, worst_t = 0, worst_u = 0;
        bool ok = true;
        for (int B : {1, 2, 3, 4}) {
            gpu::dptr dt = nan_buf((size_t)B * s.hid), dy = nan_buf((size_t)B * s.in), dt2 = nan_buf((size_t)B * s.hid), dy2 = nan_buf((size_t)B * s.in);
            gpu::ffn(G1, G2, dx, dt, dy, B, s.clamp);
            gpu::mv(G1, dx, dt2, B); gpu::act(dt2, B * s.hid, s.clamp); gpu::mv(G2, dt2, dy2, B);     // unfused
            std::vector<f32> t = gpu::download_vec<f32>(dt, (size_t)B * s.hid + GUARD), y = gpu::download_vec<f32>(dy, (size_t)B * s.in + GUARD);
            std::vector<f32> y2 = gpu::download_vec<f32>(dy2, (size_t)B * s.in);
            gpu::release(dt); gpu::release(dy); gpu::release(dt2); gpu::release(dy2);
            ok = ok && guard_ok(t, (size_t)B * s.hid) && guard_ok(y, (size_t)B * s.in);
            // tmp: the activation amplifies the relative error of a by at most 2 (d act / act = 2 da / a * ...): judge it
            // against the L1 scale of a mapped through the derivative bound |act'(a)| <= 2*clamp
            for (size_t i = 0; i < (size_t)B * s.hid; i++) {
                const double e = std::fabs((double)t[i] - zref[i]) / (2.0 * s.clamp * al1[i] + 1e-30);
                if (!(t[i] == t[i])) ok = false;
                worst_t = std::max(worst_t, e);
            }
            worst = std::max(worst, mv_err(y.data(), yref, yl1, (size_t)B * s.in, 0));
            worst_u = std::max(worst_u, mv_err(y2.data(), yref, yl1, (size_t)B * s.in, 0));
        }
        gpu::release(dx); gpu::mat_release(G1); gpu::mat_release(G2);
        // y: the error of tmp (cancellation inside W1 x, amplified by the activation) propagates, hence the looser bound
        ok = ok && worst <= 1e-4 && worst_t <= TOL && worst_u <= 1e-4;
        printf("ffn %-18s %5d->%5d->%5d B=1,2,3,4 (pos %.0f%%, beyond 2*clamp %.0f%%)  err y=%.2e tmp=%.2e unfused=%.2e  %s\n", s.tag, s.in, s.hid, s.in,
               100.0 * n_pos / a.size(), 100.0 * n_sat / a.size(), worst, worst_t, worst_u, ok ? "PASS" : "FAIL");
        if (!ok) fails++;
    }
}

// ------------------------------------------------------------------------------------------------ residual / norms
// spec 02 §2.3: S[s][c] <- rho[s]*S[s][c] + w[s]*u[c]
static void write_ref(std::vector<double>& S, std::vector<double>* scale, int B, int H, const double* u, const f32* w, const f32* rho) {
    for (int b = 0; b < B; b++)
        for (int s = 0; s < 3; s++)
            for (int c = 0; c < H; c++) {
                const size_t i = ((size_t)b * 3 + s) * H + c;
                const double keep = (double)rho[s] * S[i], add = (double)w[s] * u[(size_t)b * H + c];
                S[i] = keep + add;
                if (scale) (*scale)[i] = std::fabs(keep) + std::fabs(add);
            }
}
// spec 02 §2.2 + §3: m = sum_s r[s] S[s] ; out = m / sqrt(mean(m^2) + eps) * g
// scale = error scale of each output: sum_s |r[s]| * (magnitude of S[s], or Smag if given: the |terms| of the write
// that produced S, so that cancellation inside the write is accounted for) * k * |g|
static void read_ref(const std::vector<double>& S, int B, int H, const f32* r, const f32* g, double eps, std::vector<double>& out, std::vector<double>& scale,
                     const std::vector<double>* Smag = nullptr) {
    out.assign((size_t)B * H, 0.0);
    scale.assign((size_t)B * H, 0.0);
    std::vector<double> m(H), ma(H);
    for (int b = 0; b < B; b++) {
        double ss = 0;
        for (int c = 0; c < H; c++) {
            double acc = 0, mag = 0;
            for (int s = 0; s < 3; s++) {
                const size_t i = ((size_t)b * 3 + s) * H + c;
                acc += (double)r[s] * S[i];
                mag += std::fabs((double)r[s]) * (Smag ? (*Smag)[i] : std::fabs(S[i]));
            }
            m[c] = acc; ma[c] = mag; ss += acc * acc;
        }
        const double k = 1.0 / std::sqrt(ss / H + eps);
        for (int c = 0; c < H; c++) {
            const double gg = g ? (double)g[c] : 1.0;
            out[(size_t)b * H + c] = m[c] * k * gg;
            scale[(size_t)b * H + c] = ma[c] * k * std::fabs(gg);
        }
    }
}
static double rel_err(const f32* got, const std::vector<double>& ref, const std::vector<double>& scale, size_t n) {
    double worst = 0;
    for (size_t i = 0; i < n; i++) {
        const double g = got[i];
        double e;
        if (!(g == g) || std::isinf(g)) e = 1e30;
        else if (scale[i] == 0) e = g == 0 ? 0 : 1e30;
        else e = std::fabs(g - ref[i]) / scale[i];
        worst = std::max(worst, e);
    }
    return worst;
}

static void tests_residual() {
    const int Hs[] = {96, 3072, 100, 1, 4100, 1025};
    int n_cases = 0, n_bad = 0;
    double worst_S = 0, worst_o = 0;
    u64 seed = 4000;
    for (int tune : {0, 256, 32}) {
        gpu::linear_tune.resid_threads = tune;
        for (int H : Hs) {
            if (tune && H != 3072 && H != 100) continue;
            for (int B : {1, 2, 4, 3}) {
                if (tune && B == 3) continue;
                for (int nu = 0; nu <= 2; nu++)
                    for (int nr = 0; nr <= 2; nr++) {
                        if (nu == 0 && nr == 0) continue;
                        // data modes: 0 normal, 1 tiny (eps dominates the norm), 2 zeros, 3 large
                        const int mode = (int)((seed / 7) % 4);
                        Rng r(seed++);
                        const f32 amp = mode == 0 ? 2.0f : mode == 1 ? 1e-4f : mode == 2 ? 0.0f : 1e15f;
                        std::vector<f32> S((size_t)B * 3 * H), u((size_t)B * H), u2((size_t)B * H), g1(H), g2(H);
                        for (auto& v : S) v = r.sym(amp);
                        for (auto& v : u) v = r.sym(amp * 0.5f);
                        for (auto& v : u2) v = r.sym(amp * 0.5f);
                        for (auto& v : g1) v = (f32)(0.5 + r.uni()) * ((r.next() % 5 == 0) ? -1.0f : 1.0f);
                        for (auto& v : g2) v = (f32)(0.5 + r.uni());
                        f32 w[3], rho[3];
                        gpu::Read rd[2];
                        for (int s = 0; s < 3; s++) {
                            w[s] = (f32)(2.0 * r.uni()); rho[s] = (f32)(1.0 - 0.1 * r.uni());
                            rd[0].r[s] = (f32)r.uni(); rd[1].r[s] = (f32)r.uni();
                        }
                        const bool no_gain2 = (seed % 3) == 0;
                        const f32 eps = 1e-5f;
                        gpu::dptr dS = gpu::upload_new(S), du = gpu::upload_new(u), du2 = gpu::upload_new(u2), dg1 = gpu::upload_new(g1), dg2 = gpu::upload_new(g2);
                        gpu::dptr o1 = nan_buf((size_t)B * H), o2 = nan_buf((size_t)B * H);
                        rd[0].gain = dg1; rd[0].out = o1;
                        rd[1].gain = no_gain2 ? 0 : dg2; rd[1].out = o2;
                        gpu::residual(dS, B, H, nu >= 1 ? du : 0, nu == 2 ? du2 : 0, w, rho, rd, nr, eps);
                        std::vector<f32> S_got = gpu::download_vec<f32>(dS, S.size());
                        std::vector<f32> y1 = gpu::download_vec<f32>(o1, (size_t)B * H + GUARD), y2 = gpu::download_vec<f32>(o2, (size_t)B * H + GUARD);
                        std::vector<f32> u_got = gpu::download_vec<f32>(du, u.size()), u2_got = gpu::download_vec<f32>(du2, u2.size());
                        gpu::release(dS); gpu::release(du); gpu::release(du2); gpu::release(dg1); gpu::release(dg2); gpu::release(o1); gpu::release(o2);
                        // reference
                        std::vector<double> Sd(S.begin(), S.end()), Ssc(S.size(), 0.0), ud(u.size());
                        bool ok = true;
                        if (nu) {
                            for (size_t i = 0; i < u.size(); i++) ud[i] = (double)u[i] + (nu == 2 ? (double)u2[i] : 0.0);
                            write_ref(Sd, &Ssc, B, H, ud.data(), w, rho);
                            const double e = rel_err(S_got.data(), Sd, Ssc, S.size());
                            worst_S = std::max(worst_S, e);
                            ok = ok && e <= 2e-6;
                        } else {
                            ok = ok && memcmp(S_got.data(), S.data(), S.size() * 4) == 0;      // untouched, bit for bit
                        }
                        ok = ok && memcmp(u_got.data(), u.data(), u.size() * 4) == 0 && memcmp(u2_got.data(), u2.data(), u2.size() * 4) == 0;
                        ok = ok && guard_ok(y1, (size_t)B * H) && guard_ok(y2, (size_t)B * H);
                        std::vector<double> oref, osc;
                        for (int i = 0; i < 2; i++) {
                            const std::vector<f32>& y = i ? y2 : y1;
                            if (i < nr) {
                                read_ref(Sd, B, H, rd[i].r, i == 0 ? g1.data() : (no_gain2 ? nullptr : g2.data()), eps, oref, osc, nu ? &Ssc : nullptr);
                                const double e = rel_err(y.data(), oref, osc, (size_t)B * H);
                                worst_o = std::max(worst_o, e);
                                ok = ok && e <= 2e-6;
                                if (mode == 2) for (size_t k = 0; k < (size_t)B * H; k++) ok = ok && y[k] == 0.0f;
                            } else {
                                for (size_t k = 0; k < (size_t)B * H; k++) ok = ok && f32_bits(y[k]) == NANBITS;   // an unused output is not written
                            }
                        }
                        n_cases++;
                        if (!ok) { n_bad++; printf("  FAIL residual H=%d B=%d updates=%d reads=%d mode=%d threads=%d\n", H, B, nu, nr, mode, tune); }
                    }
            }
        }
    }
    gpu::linear_tune.resid_threads = 0;
    printf("residual: %d cases (H 96,3072,100,1,4100,1025; B 1..4; 0..2 updates; 0..2 reads; normal/tiny/zero/large data) max_err S=%.2e out=%.2e  %s\n",
           n_cases, worst_S, worst_o, n_bad ? "FAIL" : "PASS");
    if (n_bad) fails++;

    {   // eps sits inside the square root of the mean square: for S -> 0 the output tends to m / sqrt(eps) * g
        const int H = 3072;
        std::vector<f32> S((size_t)3 * H, 1e-9f), g(H, 1.0f);
        gpu::dptr dS = gpu::upload_new(S), dg = gpu::upload_new(g), o = nan_buf(H);
        gpu::Read rd = {{0.5f, 0.25f, 0.25f}, dg, o};
        gpu::residual(dS, 1, H, 0, 0, nullptr, nullptr, &rd, 1, 1e-5f);
        std::vector<f32> y = gpu::download_vec<f32>(o, H);
        const double want = 1e-9 / std::sqrt(1e-18 + 1e-5);
        bool ok = true;
        for (int c = 0; c < H; c++) ok = ok && std::fabs(y[c] - want) <= 1e-5 * want;
        printf("residual eps placement (m = 1e-9 -> %.6e, got %.6e)  %s\n", want, (double)y[0], ok ? "PASS" : "FAIL");
        if (!ok) fails++;
        gpu::release(dS); gpu::release(dg); gpu::release(o);
    }
    {   // streams_init
        bool ok = true;
        for (int H : {96, 3072, 1, 257})
            for (int B : {1, 2, 4}) {
                std::vector<f32> e = make_x(B * H, 60 + H + B, 0);
                gpu::dptr de = gpu::upload_new(e), dS = nan_buf((size_t)B * 3 * H);
                gpu::streams_init(dS, de, B, H);
                std::vector<f32> S = gpu::download_vec<f32>(dS, (size_t)B * 3 * H + GUARD);
                ok = ok && guard_ok(S, (size_t)B * 3 * H);
                for (int b = 0; b < B; b++) for (int s = 0; s < 3; s++) for (int c = 0; c < H; c++)
                    ok = ok && f32_bits(S[((size_t)b * 3 + s) * H + c]) == f32_bits(e[(size_t)b * H + c]);
                gpu::release(de); gpu::release(dS);
            }
        printf("streams_init H 96,3072,1,257 B 1,2,4 (bit exact)  %s\n", ok ? "PASS" : "FAIL");
        if (!ok) fails++;
    }
    {   // rmsnorm (spec 02 §3), out of place, in place, without gain
        double worst = 0;
        bool ok = true;
        u64 sd = 7000;
        for (int n : {768, 32, 1, 100, 3072, 5000})
            for (int B : {1, 2, 4})
                for (int variant = 0; variant < 3; variant++) {    // 0: y != x with gain, 1: in place with gain, 2: no gain
                    Rng r(sd++);
                    const f32 amp = (sd % 4) == 0 ? 1e-4f : (sd % 4) == 1 ? 1e12f : 3.0f;
                    std::vector<f32> x((size_t)B * n), g(n);
                    for (auto& v : x) v = r.sym(amp);
                    for (auto& v : g) v = (f32)(0.5 + r.uni());
                    gpu::dptr dx = nan_buf((size_t)B * n), dg = gpu::upload_new(g), dy = variant == 1 ? dx : nan_buf((size_t)B * n);
                    gpu::upload(dx, x.data(), x.size() * 4);
                    gpu::rmsnorm(dx, variant == 2 ? 0 : dg, dy, B, n, 1e-5f);
                    std::vector<f32> y = gpu::download_vec<f32>(dy, (size_t)B * n + GUARD);
                    ok = ok && guard_ok(y, (size_t)B * n);
                    for (int b = 0; b < B; b++) {
                        double ss = 0;
                        for (int c = 0; c < n; c++) ss += (double)x[(size_t)b * n + c] * x[(size_t)b * n + c];
                        const double k = 1.0 / std::sqrt(ss / n + 1e-5);
                        for (int c = 0; c < n; c++) {
                            const double ref = x[(size_t)b * n + c] * k * (variant == 2 ? 1.0 : (double)g[c]);
                            const double e = std::fabs(y[(size_t)b * n + c] - ref) / std::max(std::fabs(ref), 1e-30);
                            if (ref == 0) ok = ok && y[(size_t)b * n + c] == 0; else worst = std::max(worst, e);
                        }
                    }
                    gpu::release(dx); gpu::release(dg); if (variant != 1) gpu::release(dy);
                }
        ok = ok && worst <= 2e-6;
        printf("rmsnorm n 768,32,1,100,3072,5000 B 1,2,4 (separate / in place / no gain) max_rel_err=%.2e  %s\n", worst, ok ? "PASS" : "FAIL");
        if (!ok) fails++;
    }
    {   // axpy2
        bool ok = true;
        for (int n : {1, 768, 1000, 3 * 3072}) {
            std::vector<f32> a = make_x(n, 80 + n, 0), b = make_x(n, 81 + n, 0);
            gpu::dptr da = gpu::upload_new(a), db = gpu::upload_new(b), dy = nan_buf(n);
            gpu::axpy2(da, db, dy, n);
            gpu::axpy2(da, db, da, n);                         // in place
            std::vector<f32> y = gpu::download_vec<f32>(dy, (size_t)n + GUARD), y2 = gpu::download_vec<f32>(da, n);
            ok = ok && guard_ok(y, n);
            for (int i = 0; i < n; i++) ok = ok && y[i] == a[i] + b[i] && y2[i] == a[i] + b[i];
            gpu::release(da); gpu::release(db); gpu::release(dy);
        }
        printf("axpy2 n 1,768,1000,9216 (separate / in place, exact)  %s\n", ok ? "PASS" : "FAIL");
        if (!ok) fails++;
    }
}

// A miniature trunk (spec 02 §7) queued WITHOUT any synchronisation: embedding -> streams, entry read, then per step
// mixer = BF16 mat-vec, write, FFN read, FFN, write fused with the next reads. Checks ordering and composition.
static void test_chain() {
    const int H = 96, HID = 384, STEPS = 6;
    double worst = 0;
    bool ok = true;
    for (int B : {1, 2, 4}) {
        Rng r(31337 + B);
        std::vector<HostMat> Wm, W1, W2;
        std::vector<gpu::Mat> Gm, G1, G2;
        for (int k = 0; k < STEPS; k++) {
            Wm.push_back(rand_bf16(H, H, 50 + k)); W1.push_back(rand_fp8(HID, H, 60 + k)); W2.push_back(rand_fp8(H, HID, 70 + k));
            for (auto& b : W1.back().s) b = (u8)r.range(119, 123);
            for (auto& b : W2.back().s) b = (u8)r.range(112, 116);
            Gm.push_back(gpu::mat_upload(Wm.back())); G1.push_back(gpu::mat_upload(W1.back())); G2.push_back(gpu::mat_upload(W2.back()));
        }
        std::vector<f32> e = make_x(B * H, 99 + B, 0), gain(H);
        for (auto& v : gain) v = (f32)(0.5 + r.uni());
        f32 w[2 * STEPS][3], rho[2 * STEPS][3], rr[3 * STEPS + 1][3];
        for (auto& a : w) for (f32& v : a) v = (f32)(0.2 + r.uni());
        for (auto& a : rho) for (f32& v : a) v = (f32)(1.0 - 0.1 * r.uni());
        for (auto& a : rr) for (f32& v : a) v = (f32)r.uni();
        gpu::dptr de = gpu::upload_new(e), dg = gpu::upload_new(gain), dS = nan_buf((size_t)B * 3 * H);
        gpu::dptr x = nan_buf(B * H), xs = nan_buf(B * H), yf = nan_buf(B * H), u = nan_buf(B * H), u2 = nan_buf(B * H), tmp = nan_buf(B * HID), z = nan_buf(B * H);
        // ---- GPU, everything queued
        gpu::streams_init(dS, de, B, H);
        gpu::Read rd[2];
        rd[0] = {{rr[0][0], rr[0][1], rr[0][2]}, dg, x};
        gpu::residual(dS, B, H, 0, 0, nullptr, nullptr, rd, 1, 1e-5f);
        for (int k = 0; k < STEPS; k++) {
            gpu::mv(Gm[k], x, u, B);                                              // "mixer"
            rd[0] = {{rr[3 * k + 1][0], rr[3 * k + 1][1], rr[3 * k + 1][2]}, dg, yf};
            gpu::residual(dS, B, H, u, 0, w[2 * k], rho[2 * k], rd, 1, 1e-5f);      // mixer write + FFN read
            gpu::ffn(G1[k], G2[k], yf, tmp, u2, B, 16.0f);
            rd[0] = {{rr[3 * k + 2][0], rr[3 * k + 2][1], rr[3 * k + 2][2]}, dg, x};
            rd[1] = {{rr[3 * k + 3][0], rr[3 * k + 3][1], rr[3 * k + 3][2]}, 0, xs};
            gpu::residual(dS, B, H, u2, u, w[2 * k + 1], rho[2 * k + 1], rd, 2, 1e-5f);    // write (ffn + mixer output) + 2 reads
        }
        gpu::rmsnorm(x, dg, z, B, H, 1e-5f);
        gpu::axpy2(z, xs, z, B * H);
        gpu::act(z, B * H, 16.0f);
        // ---- CPU reference (double)
        std::vector<double> S((size_t)B * 3 * H);
        for (int b = 0; b < B; b++) for (int s = 0; s < 3; s++) for (int c = 0; c < H; c++) S[((size_t)b * 3 + s) * H + c] = e[(size_t)b * H + c];
        std::vector<double> xr, xsr((size_t)B * H, 0.0), yr, sc, ur, tr, u2r, l1;
        auto mvd = [&](const HostMat& M, const std::vector<double>& in, std::vector<double>& out) {
            std::vector<f32> inf(in.begin(), in.end());   // exactly the fp32 rounding is irrelevant at the tolerance used
            mv_ref(M, inf.data(), B, out, l1);
        };
        read_ref(S, B, H, rr[0], gain.data(), 1e-5, xr, sc);
        for (int k = 0; k < STEPS; k++) {
            mvd(Wm[k], xr, ur);
            write_ref(S, nullptr, B, H, ur.data(), w[2 * k], rho[2 * k]);
            read_ref(S, B, H, rr[3 * k + 1], gain.data(), 1e-5, yr, sc);
            mvd(W1[k], yr, tr);
            for (auto& v : tr) v = v > 0 ? std::pow(16.0 * std::tanh(v / 16.0), 2.0) : 0.0;
            mvd(W2[k], tr, u2r);
            for (size_t i = 0; i < u2r.size(); i++) u2r[i] += ur[i];
            write_ref(S, nullptr, B, H, u2r.data(), w[2 * k + 1], rho[2 * k + 1]);
            read_ref(S, B, H, rr[3 * k + 2], gain.data(), 1e-5, xr, sc);
            read_ref(S, B, H, rr[3 * k + 3], nullptr, 1e-5, xsr, sc);
        }
        std::vector<double> zr((size_t)B * H);
        for (int b = 0; b < B; b++) {
            double ss = 0;
            for (int c = 0; c < H; c++) ss += xr[(size_t)b * H + c] * xr[(size_t)b * H + c];
            const double kk = 1.0 / std::sqrt(ss / H + 1e-5);
            for (int c = 0; c < H; c++) {
                const double v = xr[(size_t)b * H + c] * kk * gain[c] + xsr[(size_t)b * H + c];
                zr[(size_t)b * H + c] = v > 0 ? std::pow(16.0 * std::tanh(v / 16.0), 2.0) : 0.0;
            }
        }
        std::vector<f32> Sg = gpu::download_vec<f32>(dS, (size_t)B * 3 * H + GUARD), zg = gpu::download_vec<f32>(z, (size_t)B * H + GUARD);
        std::vector<f32> xg = gpu::download_vec<f32>(x, (size_t)B * H);
        ok = ok && guard_ok(Sg, (size_t)B * 3 * H) && guard_ok(zg, (size_t)B * H);
        auto cmp = [&](const std::vector<f32>& g, const std::vector<double>& ref, size_t n) {
            double mx = 0, d = 0;
            for (size_t i = 0; i < n; i++) { mx = std::max(mx, std::fabs(ref[i])); d = std::max(d, std::fabs(g[i] - ref[i])); if (!(g[i] == g[i])) d = 1e30; }
            return d / std::max(mx, 1e-30);
        };
        worst = std::max({worst, cmp(Sg, S, (size_t)B * 3 * H), cmp(zg, zr, (size_t)B * H), cmp(xg, xr, (size_t)B * H)});
        for (gpu::dptr p : {de, dg, dS, x, xs, yf, u, u2, tmp, z}) gpu::release(p);
        for (int k = 0; k < STEPS; k++) { gpu::mat_release(Gm[k]); gpu::mat_release(G1[k]); gpu::mat_release(G2[k]); }
    }
    ok = ok && worst <= 1e-4;
    printf("chain: %d trunk-like steps queued without sync (streams_init, residual x13, mv, ffn, rmsnorm, axpy2, act), B 1,2,4: max_err/max=%.2e  %s\n",
           STEPS, worst, ok ? "PASS" : "FAIL");
    if (!ok) fails++;
}

// ================================================================================================ adversarial review
// Adversarial tests. Nothing below shares a decoder or a reference with the tests above:
//   * own E4M3 / bf16 value functions written from the format definitions (spec 01 §5.3) as integer x power of two;
//   * one-hot rows whose result is known BIT FOR BIT (any column / lane / block / batch-row / segment mix-up fails);
//   * the wide residual checked against the closed form of spec 02 §2.5 instead of a step-by-step replay;
//   * every device pointer placed at an odd offset inside a larger buffer with guards on BOTH sides;
//   * the contract limits (width 65536, widths around the thread-block boundaries) and the die() paths (child process).
namespace adv {

static double e4m3(u8 code) {
    const int E = (code >> 3) & 15, M = code & 7;
    const double v = E == 0 ? M * std::ldexp(1.0, -9) : (8 + M) * std::ldexp(1.0, E - 10);
    return (code & 0x80) ? -v : v;
}
static double bf16(u16 h) {      // sign | exponent field (bias 127) | 7 mantissa bits ; field 0 = subnormal ; 255 never generated
    const int e = (h >> 7) & 0xFF, m = h & 0x7F;
    const double v = e == 0 ? m * std::ldexp(1.0, -133) : (128 + m) * std::ldexp(1.0, e - 134);
    return (h & 0x8000) ? -v : v;
}
static double act_d(double a, double clamp) { const double t = clamp * std::tanh(a / clamp); return a > 0 ? t * t : 0.0; }

// One device buffer filled with 0xFF bytes; regions are carved out at arbitrary float offsets.
struct Arena {
    gpu::dptr p = 0;
    size_t n = 0, cur = 0;
    std::vector<std::pair<size_t, size_t>> used;      // (offset, count) in floats
    explicit Arena(size_t floats) : n(floats) { p = gpu::alloc_n<f32>(n); gpu::fill8(p, 0xFF, n * 4); }
    ~Arena() { gpu::release(p); }
    Arena(const Arena&) = delete;
    // `count` floats starting at least `gap` floats after the previous region
    gpu::dptr take(size_t count, size_t gap) {
        cur += gap;
        const size_t o = cur;
        cur += count;
        if (cur + 8 > n) die("adv: arena of %zu floats is too small", n);
        used.push_back({o, count});
        return p + o * 4;
    }
    gpu::dptr put(const std::vector<f32>& v, size_t gap) {
        gpu::dptr q = take(v.size(), gap);
        gpu::upload(q, v.data(), v.size() * 4);
        return q;
    }
    std::vector<f32> get() const { return gpu::download_vec<f32>(p, n); }
    size_t off(gpu::dptr q) const { return (size_t)(q - p) / 4; }
    bool gaps_intact(const std::vector<f32>& all) const {
        std::vector<u8> in(n, 0);
        for (auto& u : used) for (size_t i = 0; i < u.second; i++) in[u.first + i] = 1;
        for (size_t i = 0; i < n; i++) if (!in[i] && f32_bits(all[i]) != NANBITS) return false;
        return true;
    }
};
static bool same_bits(const f32* a, const f32* b, size_t n) { return memcmp(a, b, n * 4) == 0; }
static bool all_nan_pattern(const f32* a, size_t n) { for (size_t i = 0; i < n; i++) if (f32_bits(a[i]) != NANBITS) return false; return true; }

// A matrix with exactly one non-zero weight per row, placed by hand in a device image with hostile guard bytes
// around W and S (W only 16-byte aligned, S at an odd address).
struct OneHot {
    MatKind kind; int rows, cols;
    std::vector<int> col, sexp;        // column of the weight, scale exponent (FP8)
    std::vector<double> val;           // weight before the block scale
    gpu::dptr img = 0;
    gpu::Mat G;
    OneHot(MatKind k, int rows_, int cols_, u64 seed, int sb_lo = 27, int sb_hi = 227, bool dense_cols = false) : kind(k), rows(rows_), cols(cols_) {
        const bool fp8 = k == MatKind::FP8;
        const int nbt = cols / 32;
        Rng r(seed);
        const size_t wbytes = (size_t)rows * cols * (fp8 ? 1 : 2), sbytes = fp8 ? (size_t)rows * nbt : 0;
        const size_t w_off = 16, s_off = w_off + wbytes + 5, total = s_off + sbytes + 67;
        std::vector<u8> image(total, 0x7E);        // FP8 +448 ; BF16 0x7E7E = 8.4e37 ; as a scale byte 2^-1
        u8* w = image.data() + w_off;
        u8* s = image.data() + s_off;
        if (fp8) {
            for (size_t i = 0; i < wbytes; i++) w[i] = (r.next() & 1) ? 0x80 : 0x00;
            for (size_t i = 0; i < sbytes; i++) s[i] = (u8)(r.next() & 255);
        } else {
            for (size_t i = 0; i < wbytes; i += 2) { w[i] = 0; w[i + 1] = (r.next() & 1) ? 0x80 : 0x00; }
        }
        col.resize(rows); sexp.assign(rows, 0); val.resize(rows);
        for (int row = 0; row < rows; row++) {
            int c;
            if (dense_cols) c = (int)(((u64)row * 2654435761ull) % (u64)cols);    // spreads the rows over all columns
            else if (row == 0) c = 0;
            else if (row == rows - 1) c = cols - 1;
            else if (row % 4 == 0) c = (row / 4 * 33) % cols;                      // walks blocks and lanes together
            else c = r.range(0, cols - 1);
            col[row] = c;
            if (fp8) {
                u8 code = (u8)r.range(1, 126);
                if (r.next() & 1) code |= 0x80;
                const int sb = r.range(sb_lo, sb_hi);
                w[(size_t)row * cols + c] = code;
                s[(size_t)row * nbt + c / 32] = (u8)sb;
                val[row] = e4m3(code); sexp[row] = sb - 127;
            } else {
                const u16 h = (u16)((u32)((r.next() & 1) << 15) | ((u32)r.range(0x60, 0x9F) << 7) | (u32)(r.next() & 0x7F));
                w[((size_t)row * cols + c) * 2] = (u8)(h & 0xFF);
                w[((size_t)row * cols + c) * 2 + 1] = (u8)(h >> 8);
                val[row] = bf16(h);
            }
        }
        img = gpu::alloc(total);
        gpu::upload(img, image.data(), total);
        G.kind = k; G.rows = rows; G.cols = cols; G.w = img + w_off; G.s = fp8 ? img + s_off : 0;
    }
    ~OneHot() { gpu::release(img); }
    OneHot(const OneHot&) = delete;
    // exact fp32 result of row `row` for input value xv: one correctly rounded product, then an exact power of two
    f32 expect(int row, f32 xv) const {
        const f32 p = (f32)(val[row] * (double)xv);
        return kind == MatKind::FP8 ? (f32)std::ldexp((double)p, sexp[row]) : p;
    }
};

static std::vector<f32> signed_x(size_t n, u64 seed, double lo = 0.25, double hi = 1.0) {
    std::vector<f32> x(n);
    Rng r(seed);
    for (auto& v : x) { const f32 a = (f32)(lo + (hi - lo) * r.uni()); v = (r.next() & 1) ? -a : a; }
    return x;
}

// ---- 1. mat-vec on one-hot rows: bit-exact, hand-placed matrix, x at a 16-byte-aligned offset inside a hostile
//         buffer, y at an offset that is NOT 16-byte aligned with NaN guards before and after.
static void onehot_mv() {
    struct Sh { MatKind k; int rows, cols; };
    const Sh shapes[] = {{MatKind::FP8, 5, 32}, {MatKind::BF16, 5, 32}, {MatKind::FP8, 96, 96}, {MatKind::BF16, 96, 96},
                         {MatKind::FP8, 513, 3072}, {MatKind::BF16, 513, 3072}, {MatKind::FP8, 1000, 12288}, {MatKind::BF16, 301, 8224},
                         {MatKind::FP8, 67, 32768}, {MatKind::BF16, 67, 32768}, {MatKind::FP8, 2500, 384}, {MatKind::BF16, 4100, 1536},
                         {MatKind::FP8, 9000, 64}, {MatKind::BF16, 1, 32768}};
    const std::vector<gpu::MvGeom> geoms = {{1, 1}, {2, 2}, {7, 1}, {32, 2}};
    int n_bad = 0, n_runs = 0;
    u64 seed = 9100;
    for (const Sh& sh : shapes) {
        const int rows = sh.rows, cols = sh.cols;
        OneHot M(sh.k, rows, cols, seed++);
        const size_t xpre = 12;
        std::vector<f32> xa(xpre + (size_t)4 * cols + 20, 3e30f), x = signed_x((size_t)4 * cols, seed++);
        std::copy(x.begin(), x.end(), xa.begin() + xpre);
        gpu::dptr dxa = gpu::upload_new(xa), dx = dxa + xpre * 4;
        auto run = [&](int B, const gpu::MvGeom* g) {
            const size_t ny = (size_t)B * rows, pre = 71;
            gpu::dptr dya = nan_buf(pre + ny), dy = dya + pre * 4;
            if (g) gpu::mv_g(M.G, dx, dy, B, *g); else gpu::mv(M.G, dx, dy, B);
            std::vector<f32> all = gpu::download_vec<f32>(dya, pre + ny + GUARD);
            gpu::release(dya);
            const bool ok = all_nan_pattern(all.data(), pre) && all_nan_pattern(all.data() + pre + ny, GUARD);
            size_t n_diff = 0;
            for (int b = 0; b < B; b++)
                for (int row = 0; row < rows; row++) {
                    const f32 want = M.expect(row, x[(size_t)b * cols + M.col[row]]);
                    n_diff += f32_bits(all[pre + (size_t)b * rows + row]) != f32_bits(want);
                }
            n_runs++;
            if (!ok || n_diff) {
                n_bad++;
                printf("  FAIL adv one-hot mv %s %dx%d B=%d%s: %zu of %zu results differ, guards %s\n", sh.k == MatKind::FP8 ? "FP8" : "BF16", rows, cols, B,
                       g ? strf(" R=%d RU=%d", g->R, g->RU).c_str() : "", n_diff, ny, ok ? "ok" : "OVERWRITTEN");
            }
        };
        for (int B = 1; B <= 4; B++) {
            run(B, nullptr);
            for (const gpu::MvGeom& g : geoms) run(B, &g);
        }
        gpu::release(dxa);
    }
    printf("adv one-hot mv: %d runs (14 shapes x B 1..4 x 5 geometries), bit-exact, hand-placed W/S, offset x, unaligned y, two-sided guards  %s\n",
           n_runs, n_bad ? "FAIL" : "PASS");
    if (n_bad) fails++;
}

// ---- 2. ffn on one-hot matrices: tmp[b][h] = act(a_h x[b][c_h]) and y[b][o] = b_o tmp[b][h_o], known in closed form
static void onehot_ffn() {
    struct Sh { MatKind k; int in, hid; f32 clamp; };
    const Sh shapes[] = {{MatKind::FP8, 96, 384, 16.0f}, {MatKind::BF16, 96, 192, 16.0f}, {MatKind::FP8, 3072, 4096, 16.0f}, {MatKind::FP8, 3072, 12288, 16.0f},
                         {MatKind::FP8, 32768, 64, 16.0f}, {MatKind::BF16, 64, 32768, 5.0f}, {MatKind::BF16, 12288, 224, 16.0f}, {MatKind::FP8, 32, 64, 0.75f}};
    int n_bad = 0, n_runs = 0;
    double worst = 0;
    u64 seed = 9300;
    for (const Sh& sh : shapes) {
        // W1 [hid][in]: scale bytes 121..133 (FP8) so that a = W1 x lands on both sides of the clamp ; W2 [in][hid]
        OneHot W1(sh.k, sh.hid, sh.in, seed++, 121, 133), W2(sh.k, sh.in, sh.hid, seed++, 100, 140, true);
        std::vector<f32> x = signed_x((size_t)4 * sh.in, seed++, 0.05, 4.0);
        if (sh.k == MatKind::BF16) for (auto& v : x) v *= 1e-3f;      // bf16 one-hot weights reach 2^32
        gpu::dptr dx = gpu::upload_new(x);
        for (int B = 1; B <= 4; B++) {
            const size_t nt = (size_t)B * sh.hid, ny = (size_t)B * sh.in, pre = 37;
            gpu::dptr dt = nan_buf(nt), dya = nan_buf(pre + ny), dy = dya + pre * 4;
            gpu::ffn(W1.G, W2.G, dx, dt, dy, B, sh.clamp);
            std::vector<f32> t = gpu::download_vec<f32>(dt, nt + GUARD), ya = gpu::download_vec<f32>(dya, pre + ny + GUARD);
            gpu::release(dt); gpu::release(dya);
            bool ok = guard_ok(t, nt) && all_nan_pattern(ya.data(), pre) && all_nan_pattern(ya.data() + pre + ny, GUARD);
            int n_pos = 0;
            for (int b = 0; b < B && ok; b++) {
                for (int h = 0; h < sh.hid; h++) {
                    const double a = (double)W1.expect(h, x[(size_t)b * sh.in + W1.col[h]]);    // exact fp32 value of (W1 x)[h]
                    const double want = act_d(a, sh.clamp), got = t[(size_t)b * sh.hid + h];
                    n_pos += a > 0;
                    if (want == 0) ok = ok && got == 0;
                    else { const double e = std::fabs(got - want) / want; worst = std::max(worst, e); ok = ok && e <= 3e-6; }
                }
                for (int o = 0; o < sh.in; o++) {
                    const f32 z = t[(size_t)b * sh.hid + W2.col[o]];                              // the device's own tmp: the W2 half is exact
                    const f32 got = ya[pre + (size_t)b * sh.in + o];
                    ok = ok && (z == 0 ? got == 0 : f32_bits(got) == f32_bits(W2.expect(o, z)));   // the sign of a zero result is not specified
                }
            }
            ok = ok && n_pos > 0;
            n_runs++;
            if (!ok) { n_bad++; printf("  FAIL adv one-hot ffn %s %d->%d->%d B=%d clamp=%g\n", sh.k == MatKind::FP8 ? "FP8" : "BF16", sh.in, sh.hid, sh.in, B, (double)sh.clamp); }
        }
        gpu::release(dx);
    }
    printf("adv one-hot ffn: %d runs (8 shapes x B 1..4): tmp = act(W1 x) max_rel_err=%.2e (<= 3e-6), y = W2 tmp bit-exact  %s\n", n_runs, worst, n_bad ? "FAIL" : "PASS");
    if (n_bad) fails++;
}

// ---- 3. wide residual against the closed form of spec 02 §2.5, everything queued without a sync:
//      read at depth d = RMSNorm( c_e e + sum_{k<d} c_k u_k ) with c_e = sum_s r_s prod_{j<d} rho_s(j),
//      c_k = sum_s r_s w_s(k) prod_{k<j<d} rho_s(j) ; constants built from logits as in §2.2 / §2.3 (max_forget 0.1).
static void closed_form_residual() {
    const int L = 9;
    bool all_ok = true;
    double worst = 0, worst_S = 0;
    for (int H : {96, 3072, 1000})
        for (int B : {1, 2, 4}) {
            Rng r(5150 + H * 7 + B);
            const size_t BH = (size_t)B * H;
            f32 ra[L + 1][3], rb[L + 1][3], w[L][3], rho[L][3];
            for (int d = 0; d <= L; d++)
                for (int s = 0; s < 3; s++) {
                    ra[d][s] = (f32)(1.0 / (1.0 + std::exp(-(r.uni() * 6 - 3))));
                    rb[d][s] = (f32)(1.0 / (1.0 + std::exp(-(r.uni() * 6 - 3))));
                    if (d < L) {
                        w[d][s] = (f32)(2.0 / (1.0 + std::exp(-(r.uni() * 6 - 3))));
                        const double rl = r.uni() * 8 - 4;
                        rho[d][s] = (f32)(1.0 - 0.1 * (1.0 / (1.0 + std::exp(rl))));          // 1 - max_forget * sigmoid(-rl)
                    }
                }
            std::vector<f32> e(BH), g(H), ua((size_t)L * BH), ub((size_t)L * BH);
            for (auto& v : e) v = r.sym(1.5f);
            for (auto& v : g) v = (f32)(0.3 + r.uni()) * ((r.next() & 3) ? 1.0f : -1.0f);
            for (auto& v : ua) v = r.sym(0.8f);
            for (auto& v : ub) v = r.sym(0.8f);
            const f32 eps = 1e-5f;
            gpu::dptr de = gpu::upload_new(e), dg = gpu::upload_new(g), dua = gpu::upload_new(ua), dub = gpu::upload_new(ub);
            gpu::dptr dS = nan_buf(3 * BH), oa = nan_buf((size_t)(L + 1) * BH), ob = nan_buf((size_t)(L + 1) * BH);
            auto two_updates = [](int k) { return k % 2 == 1; };
            auto two_reads = [](int d) { return d % 3 != 0; };
            gpu::streams_init(dS, de, B, H);
            gpu::Read rd[2];
            for (int d = 0; d <= L; d++) {
                rd[0] = {{ra[d][0], ra[d][1], ra[d][2]}, dg, oa + (size_t)d * BH * 4};
                rd[1] = {{rb[d][0], rb[d][1], rb[d][2]}, 0, ob + (size_t)d * BH * 4};
                if (d == 0) gpu::residual(dS, B, H, 0, 0, nullptr, nullptr, rd, two_reads(d) ? 2 : 1, eps);
                else {
                    const int k = d - 1;
                    gpu::residual(dS, B, H, dua + (size_t)k * BH * 4, two_updates(k) ? dub + (size_t)k * BH * 4 : 0, w[k], rho[k], rd, two_reads(d) ? 2 : 1, eps);
                }
            }
            std::vector<f32> A = gpu::download_vec<f32>(oa, (size_t)(L + 1) * BH + GUARD), Bv = gpu::download_vec<f32>(ob, (size_t)(L + 1) * BH + GUARD);
            std::vector<f32> Sg = gpu::download_vec<f32>(dS, 3 * BH + GUARD);
            bool ok = guard_ok(A, (size_t)(L + 1) * BH) && guard_ok(Bv, (size_t)(L + 1) * BH) && guard_ok(Sg, 3 * BH);
            std::vector<double> m(H), mag(H);
            auto uk = [&](int k, size_t i) { return (double)ua[(size_t)k * BH + i] + (two_updates(k) ? (double)ub[(size_t)k * BH + i] : 0.0); };
            for (int d = 0; d <= L; d++)
                for (int which = 0; which < 2; which++) {
                    const f32* got = (which ? Bv.data() : A.data()) + (size_t)d * BH;
                    if (which == 1 && !two_reads(d)) { ok = ok && all_nan_pattern(got, BH); continue; }
                    const f32* rr = which ? rb[d] : ra[d];
                    double ce = 0, ck[L];
                    for (int k = 0; k < L; k++) ck[k] = 0;
                    for (int s = 0; s < 3; s++) {
                        double pe = rr[s];
                        for (int j = 0; j < d; j++) pe *= (double)rho[j][s];
                        ce += pe;
                        for (int k = 0; k < d; k++) {
                            double pk = (double)rr[s] * (double)w[k][s];
                            for (int j = k + 1; j < d; j++) pk *= (double)rho[j][s];
                            ck[k] += pk;
                        }
                    }
                    for (int b = 0; b < B; b++) {
                        double ss = 0;
                        for (int c = 0; c < H; c++) {
                            const size_t i = (size_t)b * H + c;
                            double acc = ce * e[i], mg = ce * std::fabs((double)e[i]);
                            for (int k = 0; k < d; k++) { acc += ck[k] * uk(k, i); mg += ck[k] * std::fabs(uk(k, i)); }
                            m[c] = acc; mag[c] = mg; ss += acc * acc;
                        }
                        const double kk = 1.0 / std::sqrt(ss / H + (double)eps);
                        for (int c = 0; c < H; c++) {
                            const double gg = which ? 1.0 : (double)g[c];
                            const double want = m[c] * kk * gg, sc = mag[c] * kk * std::fabs(gg);
                            const double gv = got[(size_t)b * H + c];
                            worst = std::max(worst, gv == gv ? std::fabs(gv - want) / sc : 1e30);
                        }
                    }
                }
            // final streams: S_s = prod_j rho_s(j) e + sum_k w_s(k) prod_{j>k} rho_s(j) u_k
            for (int s = 0; s < 3; s++) {
                double pe = 1, pk[L];
                for (int j = 0; j < L; j++) pe *= (double)rho[j][s];
                for (int k = 0; k < L; k++) { pk[k] = w[k][s]; for (int j = k + 1; j < L; j++) pk[k] *= (double)rho[j][s]; }
                for (int b = 0; b < B; b++)
                    for (int c = 0; c < H; c++) {
                        const size_t i = (size_t)b * H + c;
                        double acc = pe * e[i], mg = pe * std::fabs((double)e[i]);
                        for (int k = 0; k < L; k++) { acc += pk[k] * uk(k, i); mg += pk[k] * std::fabs(uk(k, i)); }
                        const double gv = Sg[((size_t)b * 3 + s) * H + c];
                        worst_S = std::max(worst_S, gv == gv ? std::fabs(gv - acc) / mg : 1e30);
                    }
            }
            if (!ok) printf("  FAIL adv closed-form residual H=%d B=%d: guard overwritten or an unrequested output was written\n", H, B);
            all_ok = all_ok && ok;
            for (gpu::dptr q : {de, dg, dua, dub, dS, oa, ob}) gpu::release(q);
        }
    all_ok = all_ok && worst <= 5e-6 && worst_S <= 5e-6;
    printf("adv closed-form wide residual (spec 02 2.5): %d writes, 10 fused passes queued without sync, H 96,3072,1000 x B 1,2,4: max_err reads=%.2e streams=%.2e (<= 5e-6)  %s\n",
           L, worst, worst_S, all_ok ? "PASS" : "FAIL");
    if (!all_ok) fails++;
}

// ---- 4. residual / rmsnorm / streams_init / axpy2 / act with every pointer at an odd offset inside one arena, at the
//         width limits and around the thread-block boundaries. eps = 1e-2 with data ~0.1: eps misplaced (outside the
//         root, or added to the sum instead of the mean) changes the result by tens of percent.
static void arena_small_kernels() {
    struct C { int H, B; };
    const C cases[] = {{31, 3}, {32, 1}, {33, 4}, {1000, 3}, {1023, 2}, {1024, 1}, {2047, 2}, {2049, 3}, {3072, 4}, {32769, 1}, {65535, 1}, {65536, 2}};
    int n_bad = 0, n_cases = 0;
    double worst = 0;
    u64 seed = 9700;
    const f32 eps = 1e-2f;
    for (const C& cs : cases) {
        const int H = cs.H, B = cs.B;
        const size_t BH = (size_t)B * H;
        for (int nu = 0; nu <= 2; nu++)
            for (int nr = 0; nr <= 2; nr++) {
                if (nu == 0 && nr == 0) continue;
                if (H > 4096 && !((nu == 2 && nr == 2) || (nu == 0 && nr == 1) || (nu == 1 && nr == 0))) continue;   // each combination is one kernel compile
                Rng r(seed++);
                std::vector<f32> S(3 * BH), u(BH), u2(BH), g(H);
                for (auto& v : S) v = r.sym(0.1f);
                for (auto& v : u) v = r.sym(0.1f);
                for (auto& v : u2) v = r.sym(0.1f);
                for (auto& v : g) v = (f32)(0.5 + r.uni()) * ((r.next() & 3) ? 1.0f : -1.0f);
                f32 w[3], rho[3];
                gpu::Read rd[2];
                for (int s = 0; s < 3; s++) { w[s] = (f32)(2 * r.uni()); rho[s] = (f32)(1 - 0.1 * r.uni()); rd[0].r[s] = (f32)r.uni(); rd[1].r[s] = (f32)r.uni(); }
                Arena A(3 * BH + 4 * BH + H + 256);
                gpu::dptr dS = A.put(S, 5), du = A.put(u, 3), du2 = A.put(u2, 1), dg = A.put(g, 7);
                gpu::dptr o1 = A.take(BH, 2), o2 = A.take(BH, 9);
                rd[0].gain = dg; rd[0].out = o1;
                rd[1].gain = 0; rd[1].out = o2;
                gpu::residual(dS, B, H, nu >= 1 ? du : 0, nu == 2 ? du2 : 0, w, rho, rd, nr, eps);
                std::vector<f32> all = A.get();
                bool ok = A.gaps_intact(all);
                ok = ok && same_bits(&all[A.off(du)], u.data(), BH) && same_bits(&all[A.off(du2)], u2.data(), BH) && same_bits(&all[A.off(dg)], g.data(), H);
                std::vector<double> Sn(3 * BH);
                for (int b = 0; b < B; b++)
                    for (int s = 0; s < 3; s++)
                        for (int c = 0; c < H; c++) {
                            const size_t i = ((size_t)b * 3 + s) * H + c, j = (size_t)b * H + c;
                            const double d = nu == 0 ? 0.0 : (double)u[j] + (nu == 2 ? (double)u2[j] : 0.0);
                            Sn[i] = nu ? (double)rho[s] * S[i] + (double)w[s] * d : (double)S[i];
                        }
                const f32* Sg = &all[A.off(dS)];
                if (nu == 0) ok = ok && same_bits(Sg, S.data(), 3 * BH);
                else for (size_t i = 0; i < 3 * BH; i++) ok = ok && std::fabs(Sg[i] - Sn[i]) <= 1e-6 * 0.5;       // |S| <= 0.1 + 2 * 0.2
                for (int i = 0; i < 2; i++) {
                    const f32* got = &all[A.off(i ? o2 : o1)];
                    if (i >= nr) { ok = ok && all_nan_pattern(got, BH); continue; }
                    for (int b = 0; b < B; b++) {
                        std::vector<double> m(H);
                        double ss = 0;
                        for (int c = 0; c < H; c++) {
                            double acc = 0;
                            for (int s = 0; s < 3; s++) acc += (double)rd[i].r[s] * Sn[((size_t)b * 3 + s) * H + c];
                            m[c] = acc; ss += acc * acc;
                        }
                        const double kk = 1.0 / std::sqrt(ss / H + (double)eps);
                        for (int c = 0; c < H; c++) {
                            const double gg = i ? 1.0 : (double)g[c], want = m[c] * kk * gg, gv = got[(size_t)b * H + c];
                            // error scale: the three stream terms are <= 0.5 each in magnitude
                            const double err = gv == gv ? std::fabs(gv - want) / (1.5 * kk * std::fabs(gg)) : 1e30;
                            worst = std::max(worst, err);
                            ok = ok && err <= 2e-6;
                        }
                    }
                }
                n_cases++;
                if (!ok) { n_bad++; printf("  FAIL adv arena residual H=%d B=%d updates=%d reads=%d\n", H, B, nu, nr); }
            }
        // the other small kernels, same arena technique
        {
            Rng r(seed++);
            std::vector<f32> x(BH), g(H), e(BH), a(BH), b2(BH), v(BH);
            for (auto& t : x) t = r.sym(0.1f);
            for (auto& t : g) t = (f32)(0.5 + r.uni());
            for (auto& t : e) t = r.sym(3.0f);
            for (auto& t : a) t = r.sym(3.0f);
            for (auto& t : b2) t = r.sym(3.0f);
            for (auto& t : v) t = r.sym(8.0f);
            Arena A(12 * BH + H + 256);
            gpu::dptr dx = A.put(x, 3), dg = A.put(g, 1), dy = A.take(BH, 5), dxi = A.put(x, 7), de = A.put(e, 1), dS = A.take(3 * BH, 3);
            gpu::dptr da = A.put(a, 1), db = A.put(b2, 2), dsum = A.take(BH, 3), dv = A.put(v, 5);
            gpu::rmsnorm(dx, dg, dy, B, H, eps);
            gpu::rmsnorm(dxi, 0, dxi, B, H, eps);                   // in place, no gain
            gpu::streams_init(dS, de, B, H);
            gpu::axpy2(da, db, dsum, (int)BH);
            gpu::act(dv, (int)BH, 3.5f);
            std::vector<f32> all = A.get();
            bool ok = A.gaps_intact(all);
            ok = ok && same_bits(&all[A.off(dx)], x.data(), BH) && same_bits(&all[A.off(dg)], g.data(), H) && same_bits(&all[A.off(de)], e.data(), BH);
            ok = ok && same_bits(&all[A.off(da)], a.data(), BH) && same_bits(&all[A.off(db)], b2.data(), BH);
            for (int b = 0; b < B; b++) {
                double ss = 0;
                for (int c = 0; c < H; c++) ss += (double)x[(size_t)b * H + c] * x[(size_t)b * H + c];
                const double kk = 1.0 / std::sqrt(ss / H + (double)eps);
                for (int c = 0; c < H; c++) {
                    const size_t i = (size_t)b * H + c;
                    const double w1 = x[i] * kk * g[c], w2 = x[i] * kk;
                    const double e1 = std::fabs(all[A.off(dy) + i] - w1) / (0.1 * kk * g[c]), e2 = std::fabs(all[A.off(dxi) + i] - w2) / (0.1 * kk);
                    worst = std::max({worst, e1, e2});
                    ok = ok && e1 <= 2e-6 && e2 <= 2e-6;
                    for (int s = 0; s < 3; s++) ok = ok && f32_bits(all[A.off(dS) + ((size_t)b * 3 + s) * H + c]) == f32_bits(e[i]);
                    ok = ok && all[A.off(dsum) + i] == a[i] + b2[i];
                    const double wa = act_d(v[i], 3.5), ga = all[A.off(dv) + i];
                    ok = ok && (wa == 0 ? ga == 0 : std::fabs(ga - wa) <= 3e-6 * wa);
                }
            }
            n_cases++;
            if (!ok) { n_bad++; printf("  FAIL adv arena rmsnorm/streams_init/axpy2/act H=%d B=%d\n", H, B); }
        }
    }
    printf("adv arena: %d cases (widths 31..65536, odd pointer offsets, two-sided guards, eps=1e-2): residual, rmsnorm, streams_init, axpy2, act  max_err=%.2e  %s\n",
           n_cases, worst, n_bad ? "FAIL" : "PASS");
    if (n_bad) fails++;
}

// ---- 5. random shapes through the automatic launch geometry, dense random data, own decoders
static void fuzz_mv() {
    Rng r(77001);
    int n_bad = 0;
    double worst = 0;
    const int N = 60;
    for (int it = 0; it < N; it++) {
        const MatKind k = (it & 1) ? MatKind::BF16 : MatKind::FP8;
        const int cls = it % 6;
        int rows, cols;
        if (cls == 5) { cols = 32 * r.range(260, 1024); rows = r.range(1, 40); }            // wider than a thread block for B > 1
        else if (cls == 4) { cols = 32 * r.range(1, 8); rows = r.range(1, 6000); }
        else if (cls == 3) { cols = 32 * r.range(90, 400); rows = r.range(1500, 6000) / (cols / 2048 + 1); }
        else { cols = 32 * r.range(1, 200); rows = r.range(1, 2600); }
        const int B = r.range(1, 4);
        HostMat M = new_mat(k, rows, cols);
        if (k == MatKind::FP8) { fill_codes(M.w.data(), M.w.size(), r); for (auto& s : M.s) s = (u8)r.range(100, 150); }
        else fill_bf16(M.w.data(), (size_t)rows * cols, r);
        const size_t xpre = 4 * (size_t)(it % 5);
        std::vector<f32> xa(xpre + (size_t)B * cols + 8, 7e29f);
        for (size_t i = 0; i < (size_t)B * cols; i++) xa[xpre + i] = r.sym(2.0f);
        const f32* x = xa.data() + xpre;
        std::vector<double> ref((size_t)B * rows), l1((size_t)B * rows);
        par_rows(rows, [&](int r0, int r1) {
            std::vector<double> w(cols);
            for (int row = r0; row < r1; row++) {
                if (k == MatKind::FP8) {
                    const u8* p = &M.w[(size_t)row * cols];
                    const u8* s = &M.s[(size_t)row * (cols / 32)];
                    for (int c = 0; c < cols; c++) w[c] = std::ldexp(e4m3(p[c]), (int)s[c >> 5] - 127);
                } else {
                    const u8* p = &M.w[(size_t)row * cols * 2];
                    for (int c = 0; c < cols; c++) w[c] = bf16((u16)(p[2 * c] | (p[2 * c + 1] << 8)));
                }
                for (int b = 0; b < B; b++) {
                    double acc = 0, mg = 0;
                    for (int c = 0; c < cols; c++) { const double t = w[c] * (double)x[(size_t)b * cols + c]; acc += t; mg += std::fabs(t); }
                    ref[(size_t)b * rows + row] = acc; l1[(size_t)b * rows + row] = mg;
                }
            }
        });
        gpu::Mat G = gpu::mat_upload(M);
        gpu::dptr dxa = gpu::upload_new(xa);
        const size_t ny = (size_t)B * rows, pre = 3;
        gpu::dptr dya = nan_buf(pre + ny);
        gpu::mv(G, dxa + xpre * 4, dya + pre * 4, B);
        std::vector<f32> all = gpu::download_vec<f32>(dya, pre + ny + GUARD);
        gpu::release(dya); gpu::release(dxa); gpu::mat_release(G);
        const double e = mv_err(all.data() + pre, ref, l1, ny, 0);
        const bool ok = e <= TOL && all_nan_pattern(all.data(), pre) && all_nan_pattern(all.data() + pre + ny, GUARD);
        worst = std::max(worst, e);
        if (!ok) { n_bad++; printf("  FAIL adv fuzz mv %s %dx%d B=%d err=%.3g\n", k == MatKind::FP8 ? "FP8" : "BF16", rows, cols, B, e); }
    }
    printf("adv fuzz mv: %d random shapes (rows 1..6000, cols 32..32768, B 1..4, automatic geometry, own decoders)  max_err=%.2e  %s\n", N, worst, n_bad ? "FAIL" : "PASS");
    if (n_bad) fails++;
}

// ---- 6. die() paths. Each case runs in a child process (this executable with --die-case N); the child must print
//         "fatal:" with the expected keyword and exit with code 1. Case 0 is the control: valid calls, exit code 0.
struct DieCase { int id; const char* keyword; const char* what; };
static const DieCase DIE_CASES[] = {
    {0, "", "control: valid calls"},
    {1, "multiple of 32", "mat_upload cols = 48"},
    {2, "NaN", "mat_upload FP8 code 0xFF"},
    {3, "exceeds", "mat_upload cols = 32800"},
    {4, "B = 5", "mv B = 5"},
    {5, "aligned", "mv x not 16-byte aligned"},
    {6, "alias", "mv y == x"},
    {7, "does not match", "ffn W2.cols != W1.rows"},
    {8, "n_reads", "residual n_reads = 3"},
    {9, "H = 65537", "residual H = 65537"},
    {10, "needs", "mat_upload FP8 weight bytes missing"},
    {11, "B = 0", "rmsnorm B = 0"},
    {12, "clamp", "act clamp = 0"},
    {13, "multiple of 32", "mv on a hand-built Mat with cols = 40"},
    {14, "clamp", "ffn clamp = NaN"},
    {15, "without w", "residual write without w / rho"},
    {16, "B = 5", "residual B = 5"},
    {17, "no scales", "mat_upload BF16 with scale bytes"},
    {18, "null", "mv y = 0"},
    {19, "B = 0", "mv B = 0"},
    {20, "bad shape", "mat_upload rows = 0"},
    {21, "no output", "residual read without out"},
    {22, "n = 0", "axpy2 n = 0"},
    {23, "needs", "mat_upload FP8 scale bytes missing"},
    {24, "n = 70000", "rmsnorm n = 70000"},
    {25, "clamp", "act clamp = NaN"},
    {26, "scale", "mv on a hand-built FP8 Mat without scales"},
    {27, "aliases the input", "mv y inside the x range (not equal)"},
    {28, "overlaps an update", "residual output == update vector"},
    {29, "overlaps the streams", "residual output inside the streams"},
    {30, "overlaps x", "rmsnorm y partially overlapping x"},
    {31, "overlaps an input", "axpy2 y partially overlapping a"},
    {32, "overlaps the streams", "streams_init embedding inside the streams"},
    {33, "outputs 0 and 1 overlap", "residual two reads into overlapping buffers"},
    {34, "multiple of 32", "mv B = 2 on a hand-built Mat with cols = 16 (GPU initialised)"},
    {35, "bad matrix shape", "ffn B = 4 on a hand-built W1 with cols = 0 (GPU initialised)"},
    {36, "cols = 16", "mv_geom B = 3 with cols = 16 (GPU initialised)"},
};
static int die_child(int id) {
    // fake but well-formed device pointers: every case except 0 must die before anything touches the GPU
    const gpu::dptr P = 0x10000, Q = 0x20000, T = 0x30000;
    const gpu::Mat G{MatKind::FP8, 8, 64, 0x40000, 0x50000}, G1{MatKind::FP8, 32, 64, 0x40000, 0x50000}, G2{MatKind::FP8, 64, 64, 0x60000, 0x70000};
    f32 w[3] = {1, 1, 1}, rho[3] = {1, 1, 1};
    gpu::Read rd[3] = {{{1, 1, 1}, 0, Q}, {{1, 1, 1}, 0, T}, {{1, 1, 1}, 0, 0x80000}};
    switch (id) {
    case 0: {
        gpu::init();
        HostMat h1 = rand_fp8(32, 64, 1), h2 = rand_fp8(64, 32, 2), h3 = rand_bf16(8, 64, 3);
        gpu::Mat a = gpu::mat_upload(h1), b = gpu::mat_upload(h2), c = gpu::mat_upload(h3);
        gpu::dptr x = gpu::alloc_n<f32>(4 * 64), t = gpu::alloc_n<f32>(4 * 64), y = gpu::alloc_n<f32>(4 * 64 * 3), o = gpu::alloc_n<f32>(4 * 64);
        gpu::fill8(x, 0, 4 * 64 * 4);
        gpu::mv(a, x, y, 4); gpu::mv(c, x, y, 3); gpu::ffn(a, b, x, t, y, 2, 16.0f);
        gpu::streams_init(y, x, 4, 64);
        gpu::Read r1 = {{1, 1, 1}, 0, o};
        gpu::residual(y, 4, 64, x, 0, w, rho, &r1, 1, 1e-5f);
        gpu::rmsnorm(o, 0, o, 4, 64, 1e-5f); gpu::axpy2(o, x, o, 4 * 64); gpu::act(o, 4 * 64, 16.0f);
        gpu::sync();
        return 0;
    }
    case 1: { HostMat h = new_mat(MatKind::FP8, 4, 48); gpu::mat_upload(h); break; }
    case 2: { HostMat h = rand_fp8(4, 64, 1); h.w[77] = 0xFF; gpu::mat_upload(h); break; }
    case 3: { HostMat h = new_mat(MatKind::BF16, 1, 32800); gpu::mat_upload(h); break; }
    case 4: gpu::mv(G, P, Q, 5); break;
    case 5: gpu::mv(G, P + 4, Q, 1); break;
    case 6: gpu::mv(G, P, P, 1); break;
    case 7: gpu::ffn(G1, G2, P, T, Q, 1, 16.0f); break;
    case 8: gpu::residual(P, 1, 64, 0, 0, nullptr, nullptr, rd, 3, 1e-5f); break;
    case 9: gpu::residual(P, 1, 65537, 0, 0, nullptr, nullptr, rd, 1, 1e-5f); break;
    case 10: { HostMat h = rand_fp8(4, 64, 1); h.w.pop_back(); gpu::mat_upload(h); break; }
    case 11: gpu::rmsnorm(P, 0, Q, 0, 64, 1e-5f); break;
    case 12: gpu::act(P, 64, 0.0f); break;
    case 13: { const gpu::Mat g{MatKind::FP8, 8, 40, 0x40000, 0x50000}; gpu::mv(g, P, Q, 1); break; }
    case 14: { const gpu::Mat g{MatKind::FP8, 64, 32, 0x60000, 0x70000}; gpu::ffn(G1, g, P, T, Q, 1, std::nanf("")); break; }
    case 15: gpu::residual(P, 1, 64, Q, 0, nullptr, nullptr, rd, 1, 1e-5f); break;
    case 16: gpu::residual(P, 5, 64, 0, 0, nullptr, nullptr, rd, 1, 1e-5f); break;
    case 17: { HostMat h = rand_bf16(4, 64, 1); h.s.resize(8); gpu::mat_upload(h); break; }
    case 18: gpu::mv(G, P, 0, 1); break;
    case 19: gpu::mv(G, P, Q, 0); break;
    case 20: { HostMat h = new_mat(MatKind::BF16, 0, 64); gpu::mat_upload(h); break; }
    case 21: { gpu::Read r0 = {{1, 1, 1}, 0, 0}; gpu::residual(P, 1, 64, 0, 0, nullptr, nullptr, &r0, 1, 1e-5f); break; }
    case 22: gpu::axpy2(P, Q, T, 0); break;
    case 23: { HostMat h = rand_fp8(4, 64, 1); h.s.pop_back(); gpu::mat_upload(h); break; }
    case 24: gpu::rmsnorm(P, 0, Q, 1, 70000, 1e-5f); break;
    case 25: gpu::act(P, 64, std::nanf("")); break;
    case 26: { const gpu::Mat g{MatKind::FP8, 8, 64, 0x40000, 0}; gpu::mv(g, P, Q, 1); break; }
    case 27: gpu::mv(G, P, P + 64 * 4 - 16, 1); break;                           // x = [P, P + 256), y starts 16 bytes before its end
    case 28: gpu::residual(P, 2, 64, Q, 0, w, rho, rd, 1, 1e-5f); break;          // rd[0].out == Q == u
    case 29: { gpu::Read r0 = {{1, 1, 1}, 0, P + 5 * 64 * 4}; gpu::residual(P, 2, 64, 0, 0, nullptr, nullptr, &r0, 1, 1e-5f); break; }
    case 30: gpu::rmsnorm(P, 0, P + 4, 1, 64, 1e-5f); break;
    case 31: gpu::axpy2(P, Q, P + 4, 64); break;
    case 32: gpu::streams_init(P, P + 64 * 4, 1, 64); break;
    case 33: { gpu::Read r2[2] = {{{1, 1, 1}, 0, Q}, {{1, 1, 1}, 0, Q + 64 * 4 - 4}}; gpu::residual(P, 1, 64, 0, 0, nullptr, nullptr, r2, 2, 1e-5f); break; }
    // the next ones need the GPU: for B > 1 the launch geometry is derived from the compiled kernel
    case 34: { gpu::init(); const gpu::Mat g{MatKind::FP8, 8, 16, 0x40000, 0x50000}; gpu::mv(g, P, Q, 2); break; }
    case 35: { gpu::init(); const gpu::Mat g{MatKind::BF16, 64, 0, 0x40000, 0}; gpu::ffn(g, G2, P, T, Q, 4, 16.0f); break; }
    case 36: { gpu::init(); gpu::mv_geom(MatKind::BF16, 100, 16, 3); break; }
    default: printf("unknown die case %d\n", id); return 3;
    }
    printf("die case %d returned without dying\n", id);
    return 0;
}
static void die_paths() {
    char* exe = nullptr;
    if (_get_pgmptr(&exe) != 0 || !exe || !*exe) { printf("adv die paths: cannot find the path of this executable  FAIL\n"); fails++; return; }
    int n_bad = 0, n = 0;
    for (const DieCase& dc : DIE_CASES) {
        const std::string cmd = strf("\"\"%s\" --die-case %d 2>&1\"", exe, dc.id);
        FILE* f = _popen(cmd.c_str(), "r");
        if (!f) { printf("  FAIL adv die case %d: cannot start the child process\n", dc.id); n_bad++; continue; }
        std::string out;
        char buf[512];
        while (fgets(buf, sizeof buf, f)) out += buf;
        const int rc = _pclose(f);
        const bool ok = dc.id == 0 ? (rc == 0 && out.find("fatal") == std::string::npos)
                                   : (rc == 1 && out.find("fatal:") != std::string::npos && out.find(dc.keyword) != std::string::npos);
        n++;
        if (!ok) {
            n_bad++;
            while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) out.pop_back();
            printf("  FAIL adv die case %d (%s): exit code %d, expected %s; output: \"%s\"\n", dc.id, dc.what, rc,
                   dc.id == 0 ? "0 and no fatal message" : strf("1 and a fatal message containing \"%s\"", dc.keyword).c_str(), out.c_str());
        }
    }
    printf("adv die paths: %d child processes (1 control + %d invalid calls that must die with a precise message, exit code 1)  %s\n", n, n - 1, n_bad ? "FAIL" : "PASS");
    if (n_bad) fails++;
}

static void run_all() {
    // anchors of these tests' own decoders (values from the format definition, spec 01 §5.3)
    EXPECT(e4m3(0x38) == 1.0 && e4m3(0x7E) == 448.0 && e4m3(0x08) == 0.015625 && e4m3(0x01) == 0.001953125 && e4m3(0x07) == 7.0 / 512.0);
    EXPECT(e4m3(0x40) == 2.0 && e4m3(0x3C) == 1.5 && e4m3(0xB8) == -1.0 && e4m3(0x77) == 240.0 && e4m3(0x80) == 0.0 && e4m3(0x0F) == 0.029296875);
    EXPECT(bf16(0x3F80) == 1.0 && bf16(0xC000) == -2.0 && bf16(0x3FC0) == 1.5 && bf16(0x0001) == std::ldexp(1.0, -133) && bf16(0x4049) == 3.140625);
    onehot_mv();
    onehot_ffn();
    closed_form_residual();
    arena_small_kernels();
    fuzz_mv();
    die_paths();
}

} // namespace adv

// ------------------------------------------------------------------------------------------------ benchmark
static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n & 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}
struct Timing { double us, us_min, submit_us; };
// stream protocol of the dense-kernel measurements: n units queued back to back (each on its own copy of the weights), ONE sync;
// per-unit time, median over reps. submit = CPU time spent queueing.
template <class F> static Timing stream_time(int n, int reps, F unit) {
    std::vector<double> ts, tq;
    for (int i = 0; i < reps + 3; i++) {
        Timer t;
        for (int c = 0; c < n; c++) unit(c);
        const double t1 = t.us();
        gpu::sync();
        const double t2 = t.us();
        if (i >= 3) { ts.push_back(t2 / n); tq.push_back(t1 / n); }
    }
    return {median(ts), *std::min_element(ts.begin(), ts.end()), median(tq)};
}
static size_t mat_weight_bytes(const HostMat& m) { return m.w.size(); }
static int n_copies(size_t bytes, size_t budget = (size_t)768 << 20) { return (int)std::max<size_t>(4, std::min<size_t>(256, budget / bytes)); }
static bool vram_ok(size_t need, const char* what) {
    const size_t fr = gpu::mem_free();
    // machine safety rule: a test or benchmark leaves at least 1 GB of VRAM free (the same GPU drives the desktop)
    if (fr < need + ((size_t)1 << 30)) { printf("BENCH %s: SKIPPED, needs %.2f GB of VRAM + 1 GB left free, only %.2f GB free\n", what, need / 1e9, fr / 1e9); return false; }
    return true;
}

static void bench_mv(const char* tag, const HostMat& M, const std::vector<int>& Bs, int reps) {
    const size_t wb = mat_weight_bytes(M);
    const int n = n_copies(wb + M.s.size());
    if (!vram_ok((wb + M.s.size()) * n, tag)) return;
    std::vector<gpu::Mat> G;
    for (int i = 0; i < n; i++) G.push_back(gpu::mat_upload(M));
    std::vector<f32> x = make_x(4 * M.cols, 1, 0);
    gpu::dptr dx = gpu::upload_new(x), dy = gpu::alloc_n<f32>((size_t)4 * M.rows);
    for (int B : Bs) {
        gpu::mv(G[0], dx, dy, B); gpu::sync();
        const Timing t = stream_time(n, reps, [&](int c) { gpu::mv(G[c], dx, dy, B); });
        const gpu::MvGeom g = gpu::mv_geom(M.kind, M.rows, M.cols, B);
        printf("BENCH mv  %-4s %6dx%-5d B=%d %-14s | %8.2f us/launch (min %8.2f, submit %5.2f) | %6.1f GB/s | %3d cold copies, R=%d RU=%d\n",
               M.kind == MatKind::FP8 ? "FP8" : "BF16", M.rows, M.cols, B, tag, t.us, t.us_min, t.submit_us, wb / t.us * 1e-3, n, g.R, g.RU);
    }
    gpu::release(dx); gpu::release(dy);
    for (auto& g : G) gpu::mat_release(g);
}

static void bench_ffn(const char* tag, int in, int hid, const std::vector<int>& Bs, int reps) {
    HostMat W1 = rand_fp8(hid, in, 21), W2 = rand_fp8(in, hid, 22);
    for (auto& b : W1.s) b = 121;
    for (auto& b : W2.s) b = 115;
    const size_t wb = mat_weight_bytes(W1) + mat_weight_bytes(W2), all = wb + W1.s.size() + W2.s.size();
    const int n = n_copies(all);
    if (!vram_ok(all * n, tag)) return;
    std::vector<gpu::Mat> G1, G2;
    for (int i = 0; i < n; i++) { G1.push_back(gpu::mat_upload(W1)); G2.push_back(gpu::mat_upload(W2)); }
    std::vector<f32> x = make_x(4 * in, 2, 0);
    gpu::dptr dx = gpu::upload_new(x), dt = gpu::alloc_n<f32>((size_t)4 * hid), dy = gpu::alloc_n<f32>((size_t)4 * in);
    for (int B : Bs) {
        gpu::ffn(G1[0], G2[0], dx, dt, dy, B, 16.0f);
        gpu::mv(G1[0], dx, dt, B); gpu::act(dt, B * hid, 16.0f); gpu::sync();
        const Timing f = stream_time(n, reps, [&](int c) { gpu::ffn(G1[c], G2[c], dx, dt, dy, B, 16.0f); });
        const Timing u = stream_time(n, reps, [&](int c) { gpu::mv(G1[c], dx, dt, B); gpu::act(dt, B * hid, 16.0f); gpu::mv(G2[c], dt, dy, B); });
        printf("BENCH ffn FP8  %5d->%5d->%5d B=%d %-11s | fused act (2 launches) %8.2f us/ffn (min %8.2f, submit %5.2f) %6.1f GB/s | mv+act+mv (3 launches) %8.2f us/ffn %6.1f GB/s | %3d cold copies\n",
               in, hid, in, B, tag, f.us, f.us_min, f.submit_us, wb / f.us * 1e-3, u.us, wb / u.us * 1e-3, n);
    }
    gpu::release(dx); gpu::release(dt); gpu::release(dy);
    for (int i = 0; i < n; i++) { gpu::mat_release(G1[i]); gpu::mat_release(G2[i]); }
}

// unembedding-sized BF16 matrix, generated and uploaded chunk by chunk (never held whole on the host); verified, then timed
static void bench_unembed(int rows, int cols, int reps) {
    const size_t wb = (size_t)rows * cols * 2;
    if (!vram_ok(wb, "BF16 unembedding")) return;
    gpu::Mat G;
    G.kind = MatKind::BF16; G.rows = rows; G.cols = cols; G.s = 0;
    G.w = gpu::alloc(wb + 64);
    std::vector<f32> x = make_x(4 * cols, 3, 0);
    std::vector<double> ref((size_t)4 * rows), l1((size_t)4 * rows);
    const int CH = 4096;
    for (int r0 = 0; r0 < rows; r0 += CH) {
        const int nr = std::min(CH, rows - r0);
        HostMat part = rand_bf16(nr, cols, 5000 + r0);          // a different seed per chunk: rows are all distinct
        gpu::upload(G.w + (size_t)r0 * cols * 2, part.w.data(), part.w.size());
        std::vector<double> y, l;
        mv_ref(part, x.data(), 4, y, l);
        for (int b = 0; b < 4; b++)
            for (int r = 0; r < nr; r++) { ref[(size_t)b * rows + r0 + r] = y[(size_t)b * nr + r]; l1[(size_t)b * rows + r0 + r] = l[(size_t)b * nr + r]; }
    }
    gpu::dptr dx = gpu::upload_new(x);
    bool ok = true;
    double worst = 0;
    for (int B : {1, 2, 4}) {
        gpu::dptr dy = nan_buf((size_t)B * rows);
        gpu::mv(G, dx, dy, B);
        std::vector<f32> y = gpu::download_vec<f32>(dy, (size_t)B * rows + GUARD);
        gpu::release(dy);
        // rows of batch entry b are stored at b*rows: compare each batch entry against its slice of the reference
        for (int b = 0; b < B; b++) {
            std::vector<double> rs(ref.begin() + (size_t)b * rows, ref.begin() + (size_t)(b + 1) * rows), ls(l1.begin() + (size_t)b * rows, l1.begin() + (size_t)(b + 1) * rows);
            worst = std::max(worst, mv_err(y.data() + (size_t)b * rows, rs, ls, rows, 0));
        }
        ok = ok && guard_ok(y, (size_t)B * rows);
    }
    ok = ok && worst <= TOL;
    printf("mv BF16 %6dx%-5d nano unembedding (chunked upload, every row distinct) B=1,2,4  max_err=%.2e  %s\n", rows, cols, worst, ok ? "PASS" : "FAIL");
    if (!ok) fails++;
    gpu::dptr dy = gpu::alloc_n<f32>((size_t)4 * rows);
    for (int B : {1, 4}) {
        const Timing t = stream_time(4, reps, [&](int) { gpu::mv(G, dx, dy, B); });
        const gpu::MvGeom g = gpu::mv_geom(G.kind, rows, cols, B);
        printf("BENCH mv  BF16 %6dx%-5d B=%d %-14s | %8.2f us/launch (min %8.2f, submit %5.2f) | %6.1f GB/s | 1 copy (always cold), 4 queued launches per sync, R=%d RU=%d\n",
               rows, cols, B, "unembedding", t.us, t.us_min, t.submit_us, wb / t.us * 1e-3, g.R, g.RU);
    }
    gpu::release(dx); gpu::release(dy); gpu::release(G.w);
}

static void bench_small(int reps) {
    const int H = 3072;
    std::vector<f32> S = make_x(4 * 3 * H, 9, 0), u = make_x(4 * H, 10, 0), g(H, 1.0f);
    gpu::dptr dS = gpu::upload_new(S), du = gpu::upload_new(u), du2 = gpu::upload_new(u), dg = gpu::upload_new(g);
    gpu::dptr o1 = gpu::alloc_n<f32>(4 * H), o2 = gpu::alloc_n<f32>(4 * H);
    const f32 w[3] = {0.011f, 0.012f, 0.009f}, rho[3] = {0.999f, 0.998f, 0.997f};
    gpu::Read rd[2] = {{{0.5f, 0.4f, 0.3f}, dg, o1}, {{0.2f, 0.6f, 0.4f}, dg, o2}};
    const int N = 500;
    struct Cfg { int nu, nr; const char* tag; };
    const Cfg cfgs[] = {{0, 1, "entry read"}, {1, 1, "write(u) + 1 read"}, {2, 1, "write(u+u2) + 1 read"}, {2, 2, "write(u+u2) + 2 reads"}};
    for (int threads : {0, 512, 256}) {
        gpu::linear_tune.resid_threads = threads;
        for (int B : {1, 4})
            for (const Cfg& c : cfgs) {
                gpu::residual(dS, B, H, c.nu ? du : 0, c.nu == 2 ? du2 : 0, w, rho, rd, c.nr, 1e-5f); gpu::sync();
                const Timing t = stream_time(N, reps, [&](int) { gpu::residual(dS, B, H, c.nu ? du : 0, c.nu == 2 ? du2 : 0, w, rho, rd, c.nr, 1e-5f); });
                std::vector<double> ls;
                for (int i = 0; i < 200; i++) { Timer tt; gpu::residual(dS, B, H, c.nu ? du : 0, c.nu == 2 ? du2 : 0, w, rho, rd, c.nr, 1e-5f); gpu::sync(); ls.push_back(tt.us()); }
                printf("BENCH residual H=%d B=%d %-22s threads/block=%-4s | queued %6.2f us/launch (min %6.2f, submit %5.2f) | launch+sync %6.1f us\n", H, B, c.tag,
                       threads ? strf("%d", threads).c_str() : "auto", t.us, t.us_min, t.submit_us, median(ls));
            }
    }
    gpu::linear_tune.resid_threads = 0;
    {
        gpu::dptr a = gpu::alloc_n<f32>(4 * 12288);
        gpu::fill8(a, 0, 4 * 12288 * 4);
        gpu::rmsnorm(o1, dg, o2, 1, 768, 1e-5f); gpu::axpy2(o1, o2, o1, 768); gpu::act(a, 12288, 16.0f); gpu::streams_init(dS, du, 1, H); gpu::sync();
        const Timing t1 = stream_time(N, reps, [&](int) { gpu::rmsnorm(o1, dg, o2, 1, 768, 1e-5f); });
        const Timing t2 = stream_time(N, reps, [&](int) { gpu::axpy2(o1, o2, o1, 768); });
        const Timing t3 = stream_time(N, reps, [&](int) { gpu::act(a, 12288, 16.0f); });
        const Timing t4 = stream_time(N, reps, [&](int) { gpu::streams_init(dS, du, 1, H); });
        printf("BENCH queued us/launch (B=1): rmsnorm n=768 %.2f | axpy2 n=768 %.2f | act n=12288 %.2f | streams_init H=3072 %.2f   (submit %.2f %.2f %.2f %.2f)\n",
               t1.us, t2.us, t3.us, t4.us, t1.submit_us, t2.submit_us, t3.submit_us, t4.submit_us);
        gpu::release(a);
    }
    for (gpu::dptr p : {dS, du, du2, dg, o1, o2}) gpu::release(p);
}

static void benchmark(bool quick) {
    const int reps = quick ? 10 : 30;
    printf("\n---- benchmark: stream-cold protocol (distinct copies of the weights, >= 768 MB per shape, launches queued back to back, one sync;\n"
           "     GB/s = weight bytes (scale bytes not counted) / time; other processes share this GPU, numbers are medians of %d repetitions)\n", reps);
    printf("VRAM free before the benchmark: %.2f GB\n", gpu::mem_free() / 1e9);
    bench_mv("gdp wqkvg", rand_bf16(18432, 3072, 31), {1, 2, 4}, reps);
    bench_mv("gate|down_proj", rand_bf16(1280, 3072, 32), {1, 2, 4}, reps);
    bench_mv("gdp wo", rand_bf16(3072, 1536, 33), {1, 2, 4}, reps);
    bench_mv("up_proj", rand_bf16(3072, 768, 34), {1, 2, 4}, reps);
    bench_mv("attn wqkv", rand_fp8(4608, 3072, 35), {1, 2, 4}, reps);
    bench_ffn("shared", 3072, 4096, {1, 2, 4}, reps);
    bench_ffn("dense ffn", 3072, 12288, {1, 2, 4}, reps);
    bench_small(quick ? 5 : 15);
    if (!quick) bench_unembed(262144, 3072, 10);
    printf("VRAM free after the benchmark: %.2f GB\n", gpu::mem_free() / 1e9);
}

// launch-geometry sweep (tuning aid)
static void sweep(int first) {
    struct Sh { MatKind k; int rows, cols; };
    const Sh shapes[] = {{MatKind::BF16, 18432, 3072}, {MatKind::BF16, 1280, 3072}, {MatKind::BF16, 3072, 1536}, {MatKind::BF16, 3072, 768},
                         {MatKind::FP8, 4096, 3072}, {MatKind::FP8, 3072, 4096}, {MatKind::FP8, 12288, 3072}, {MatKind::FP8, 3072, 12288},
                         {MatKind::BF16, 96, 3072}, {MatKind::BF16, 512, 3072}, {MatKind::FP8, 1280, 3072}, {MatKind::FP8, 4608, 3072}, {MatKind::FP8, 3072, 6144}};
    int idx = 0;
    for (const Sh& s : shapes) {
        if (idx++ < first) continue;
        HostMat M = s.k == MatKind::FP8 ? rand_fp8(s.rows, s.cols, 1) : rand_bf16(s.rows, s.cols, 1);
        const int n = n_copies(M.w.size() + M.s.size());
        std::vector<gpu::Mat> G;
        for (int i = 0; i < n; i++) G.push_back(gpu::mat_upload(M));
        std::vector<f32> x = make_x(4 * s.cols, 1, 0);
        gpu::dptr dx = gpu::upload_new(x), dy = gpu::alloc_n<f32>((size_t)4 * s.rows);
        for (int B : {1, 2, 4}) {
            const gpu::MvGeom a = gpu::mv_geom(s.k, s.rows, s.cols, B);
            gpu::mv(G[0], dx, dy, B); gpu::sync();
            const Timing ta = stream_time(n, 15, [&](int c) { gpu::mv(G[c], dx, dy, B); });
            printf("SWEEP %-4s %6dx%-5d B=%d auto R=%d RU=%d: %.1f us |", s.k == MatKind::FP8 ? "FP8" : "BF16", s.rows, s.cols, B, a.R, a.RU, ta.us);
            for (int ru : {1, 2})
                for (int R : {1, 2, 4, 8, 16, 32, 64}) {
                    if (R % ru) continue;
                    if (4 * B * R * ((s.cols / 32 + 31) / 32) > 48 * 1024) continue;
                    gpu::MvGeom g{R, ru};
                    gpu::mv_g(G[0], dx, dy, B, g); gpu::sync();
                    const Timing t = stream_time(n, 15, [&](int c) { gpu::mv_g(G[c], dx, dy, B, g); });
                    printf(" %d/%d:%.1f", R, ru, t.us);
                }
            printf("  (R/RU:us)\n");
        }
        gpu::release(dx); gpu::release(dy);
        for (auto& g : G) gpu::mat_release(g);
    }
}

// fine sweep of R (RU = 2) to see how many blocks run at once: the time jumps when the grid exceeds the slots
static void fine_sweep() {
    struct Sh { MatKind k; int rows, cols; };
    const Sh shapes[] = {{MatKind::BF16, 2048, 3072}, {MatKind::FP8, 2048, 3072}, {MatKind::BF16, 3072, 1536}, {MatKind::BF16, 4096, 768}, {MatKind::FP8, 3072, 6144},
                         {MatKind::BF16, 18432, 3072}};
    for (const Sh& s : shapes) {
        HostMat M = s.k == MatKind::FP8 ? rand_fp8(s.rows, s.cols, 1) : rand_bf16(s.rows, s.cols, 1);
        const int n = n_copies(M.w.size() + M.s.size());
        std::vector<gpu::Mat> G;
        for (int i = 0; i < n; i++) G.push_back(gpu::mat_upload(M));
        std::vector<f32> x = make_x(4 * s.cols, 1, 0);
        gpu::dptr dx = gpu::upload_new(x), dy = gpu::alloc_n<f32>((size_t)4 * s.rows);
        for (int B : {2, 3, 4}) {
            const gpu::MvInfo inf = gpu::mv_info(s.k, B, 2, false);
            const gpu::MvGeom a = gpu::mv_geom(s.k, s.rows, s.cols, B);
            gpu::mv(G[0], dx, dy, B); gpu::sync();
            const Timing ta = stream_time(n, 9, [&](int c) { gpu::mv(G[c], dx, dy, B); });
            printf("FINE %-4s %5dx%-5d B=%d regs(RU=2)=%d T=%d auto R=%d RU=%d: %.1f us\n", s.k == MatKind::FP8 ? "FP8" : "BF16", s.rows, s.cols, B, inf.regs, (s.cols / 32 + 31) / 32 * 32, a.R, a.RU, ta.us_min);
            for (int ru = 1; ru <= 2; ru++) {
                printf("     RU=%d blocks:us", ru);
                for (int R = 2; R <= 40; R += 2) {
                    gpu::MvGeom g{R, ru};
                    gpu::mv_g(G[0], dx, dy, B, g); gpu::sync();
                    const Timing t = stream_time(n, 9, [&](int c) { gpu::mv_g(G[c], dx, dy, B, g); });
                    printf(" %d:%.1f", (s.rows + R - 1) / R, t.us_min);
                }
                printf("\n");
            }
        }
        gpu::release(dx); gpu::release(dy);
        for (auto& g : G) gpu::mat_release(g);
    }
}

// ================================================================================================ packed-12 BF16 (p12)
// References: mv_ref above (double, own bf16 decode via bf16_to_f32) and the plain BF16 kernel: a row WITHOUT
// exceptions must give the bit-identical fp32 result (same decode, same chains, same order), a row with exceptions
// must be within TOL of the double reference. Non-finite rows: the same class (NaN / +inf / -inf) as the reference.
namespace p12t {

static const char* ckpt_dir() { const char* d = getenv("NC_CKPT"); return d && *d ? d : "<NC_CKPT not set>"; }

// bf16 of a gaussian(0, sigma) value (Irwin-Hall approximation, enough for the weight statistics), rows in parallel
static HostMat gauss_bf16(int rows, int cols, u64 seed, double sigma = 0.02) {
    HostMat m = new_mat(MatKind::BF16, rows, cols);
    u16* q = (u16*)m.w.data();
    par_rows(rows, [&](int r0, int r1) {
        for (int r = r0; r < r1; r++) {
            Rng g((seed * 0xD1B54A32D192ED03ull) ^ ((u64)r * 0x8CB92BA72F3D8DD7ull) ^ ((u64)r << 40));   // independent streams per row
            for (int c = 0; c < cols; c++) {
                double s = 0;
                for (int k = 0; k < 4; k++) s += g.uni();
                q[(size_t)r * cols + c] = f32_to_bf16((f32)((s - 2.0) * std::sqrt(3.0) * sigma));
            }
        }
    });
    return m;
}
static u16 mk(u32 sign, u32 e, u32 m) { return (u16)((sign << 15) | (e << 7) | (m & 0x7F)); }

// rows cycle through the cases that stress the format (row % 12):
//  0 gaussian (no exception expected)            1 one block of only exceptions: +-0, subnormals (no inf/NaN here)
//  2 one huge (2^100) and 31 tiny (2^-20) values  3 delta exactly 14 (regular) and exactly 15 (exception) in a block
//  4 sign patterns: alternating, all negative, -0  5 exceptions only in the LAST block of the row
//  6 the whole normal exponent range 1..254 spread over one block   7 zeros sprinkled every 7th column
//  8 E = 254 (max finite) with delta 14; E = 15 with delta 14 (exponent 1, min normal)
//  9 two separate exception blocks + first column  10 every block has exactly one subnormal   11 gaussian
static HostMat stress_bf16(int rows, int cols, u64 seed, bool mild = false) {   // mild: no value above 2^30 (ffn: no fp32 overflow)
    HostMat m = gauss_bf16(rows, cols, seed);
    u16* q = (u16*)m.w.data();
    const int nb = cols / 32;
    Rng r(seed ^ 0xABCDEF);
    for (int row = 0; row < rows; row++) {
        u16* w = q + (size_t)row * cols;
        const int jb = (row * 5 + 3) % nb, c0 = 32 * jb;
        switch (row % 12) {
        case 1: for (int k = 0; k < 32; k++) w[c0 + k] = (k & 1) ? mk(r.next() & 1, 0, (u32)r.next()) : mk(r.next() & 1, 0, 0); break;
        case 2: for (int k = 0; k < 32; k++) w[c0 + k] = mk(r.next() & 1, 127 - 20, (u32)r.next());
                w[c0 + (row % 32)] = mk(0, mild ? 127 + 20 : 127 + 100, 5); break;
        case 3: for (int k = 0; k < 32; k++) { const u32 e = 120 - (u32)(k % 3 == 0 ? 0 : k % 3 == 1 ? 14 : 15); w[c0 + k] = mk(r.next() & 1, e, (u32)r.next()); }
                break;
        case 4: for (int c = 0; c < cols; c++) { const u32 sg = (row / 12) % 3 == 0 ? (u32)(c & 1) : 1u; w[c] = (u16)((w[c] & 0x7FFF) | (sg << 15)); }
                w[c0 + 7] = 0x8000; break;
        case 5: for (int k = 0; k < 32; k += 5) w[cols - 32 + k] = mk(r.next() & 1, 0, (u32)r.next() | 1); break;
        case 6: for (int k = 0; k < 32; k++) w[c0 + k] = mk(r.next() & 1, 1 + (u32)k * (mild ? 150u : 253u) / 31, (u32)r.next()); break;
        case 7: for (int c = row % 7; c < cols; c += 7) w[c] = (r.next() & 1) ? 0x8000 : 0x0000; break;
        case 8: for (int k = 0; k < 32; k++) w[c0 + k] = mk(r.next() & 1, k < 16 ? (mild ? 150u : 250u) - (u32)(k % 15) : 15 - (u32)(k % 15), (u32)r.next());
                break;   // two windows in one block -> one of the halves becomes exceptions; values up to 2^127
        case 9: for (int k = 0; k < 32; k++) w[c0 + k] = 0; w[0] = mk(0, 0, 3);
                for (int k = 0; k < 32; k++) w[32 * ((jb + nb / 2) % nb) + k] = mk(1, 0, (u32)k); break;
        case 10: for (int j = 0; j < nb; j++) w[32 * j + (j * 7 + row) % 32] = mk(r.next() & 1, 0, 1 + (u32)(r.next() % 127)); break;
        default: break;
        }
    }
    return m;
}
// a few blocks with inf / NaN weights (rows % 5 == 1: +inf, 2: -inf, 3: NaN, 4: +inf and -inf in one row)
static HostMat nonfinite_bf16(int rows, int cols, u64 seed) {
    HostMat m = gauss_bf16(rows, cols, seed);
    u16* q = (u16*)m.w.data();
    for (int row = 0; row < rows; row++) {
        u16* w = q + (size_t)row * cols;
        const int c = (row * 37) % cols;
        switch (row % 5) {
            case 1: w[c] = 0x7F80; break;
            case 2: w[c] = 0xFF80; break;
            case 3: w[c] = 0x7FC1; break;
            case 4: w[c] = 0x7F80; w[(c + 33) % cols] = 0xFF80; break;
            default: break;
        }
    }
    return m;
}

struct Up { gpu::Mat plain, pk; };
static Up upload_both(const HostMat& M, bool expect_packed = true) {
    Up u;
    gpu::linear_set_pack12(false);
    u.plain = gpu::mat_upload(M);
    gpu::linear_set_pack12(true);
    u.pk = gpu::mat_upload(M);
    gpu::linear_set_pack12(false);
    if (gpu::mat_is_p12(u.pk) != expect_packed) { printf("  FAIL p12 upload %dx%d: packed = %d, expected %d\n", M.rows, M.cols, (int)gpu::mat_is_p12(u.pk), (int)expect_packed); fails++; }
    if (gpu::mat_is_p12(u.plain)) { printf("  FAIL p12: plain upload came back packed\n"); fails++; }
    return u;
}

// classification of one output against the double reference: finite -> relative error, else the same class
static double out_err(double g, double ref, double l1, double slack) {
    if (std::isnan(ref)) return std::isnan(g) ? 0 : 1e30;
    if (std::isinf(ref)) return g == ref ? 0 : 1e30;
    if (!(g == g) || std::isinf(g)) return 1e30;
    if (l1 == 0) return g == 0 ? 0 : 1e30;
    return std::max(0.0, std::fabs(g - ref) - slack) / l1;
}

static bool b_note_once(int cols, int B) {
    static std::vector<std::pair<int, int>> seen;
    for (auto& p : seen) if (p.first == cols && p.second == B) return false;
    seen.push_back({cols, B});
    return true;
}
struct Res { double worst = 0; long long rows_exact = 0, rows_exc = 0, mismatches = 0; bool ok = true; };

// runs packed and plain mv on the same x; checks packed against the reference (all rows) and against the plain
// kernel bit for bit (rows without exceptions); optional explicit geometries for the packed kernel
static Res check_mv(const char* tag, const HostMat& M, const Up& u, const std::vector<u32>& rowptr, const std::vector<int>& Bs, u64 seed, int xmode,
                    const std::vector<gpu::MvGeom>& geoms = {}, bool quiet = false) {
    const int rows = M.rows, cols = M.cols;
    Res res;
    std::vector<f32> x = make_x(4 * cols, seed, xmode);
    std::vector<double> ref, l1;
    mv_ref(M, x.data(), 4, ref, l1);
    gpu::dptr dx = gpu::upload_new(x);
    const double slack = 3e-45 * cols;
    for (int B : Bs) {
        gpu::dptr dp = nan_buf((size_t)B * rows);
        gpu::mv(u.plain, dx, dp, B);
        std::vector<f32> yp = gpu::download_vec<f32>(dp, (size_t)B * rows);
        gpu::release(dp);
        for (int gi = -1; gi < (int)geoms.size(); gi++) {
            // bit-exactness needs the same column segmentation in both kernels (one segment, or equal segment widths)
            const gpu::MvGeom gk = gi < 0 ? gpu::mv_geom_p12(rows, cols, B) : geoms[(size_t)gi], gl = gpu::mv_geom(MatKind::BF16, rows, cols, B);
            const int tk = gpu::mv_info_p12(B, gk.R % gk.RU ? 1 : gk.RU, false).max_threads, tl = gpu::mv_info(MatKind::BF16, B, gl.R % gl.RU ? 1 : gl.RU, false).max_threads;
            const bool exact_req = (cols / 32 <= tk && cols / 32 <= tl) || tk == tl;
            if (!exact_req && b_note_once(cols, B)) printf("  note: %dx%d B=%d: plain and packed kernels split the row differently (%d / %d threads): bit-exactness not required\n", rows, cols, B, tl, tk);
            gpu::dptr dy = nan_buf((size_t)B * rows);
            if (gi < 0) gpu::mv(u.pk, dx, dy, B); else gpu::mv_g(u.pk, dx, dy, B, geoms[(size_t)gi]);
            std::vector<f32> y = gpu::download_vec<f32>(dy, (size_t)B * rows + GUARD);
            gpu::release(dy);
            if (!guard_ok(y, (size_t)B * rows)) { res.ok = false; printf("  FAIL p12 %s B=%d: guard overwritten\n", tag, B); }
            for (int b = 0; b < B; b++)
                for (int r = 0; r < rows; r++) {
                    const size_t i = (size_t)b * rows + r;
                    const double e = out_err(y[i], ref[i], l1[i], slack);
                    res.worst = std::max(res.worst, e);
                    const bool has_exc = rowptr[(size_t)r + 1] > rowptr[(size_t)r];
                    bool bad = !(e <= TOL);
                    if (!has_exc) {
                        if (gi < 0 && b == 0) res.rows_exact++;
                        if (exact_req && f32_bits(y[i]) != f32_bits(yp[i]) && !(std::isnan(y[i]) && std::isnan(yp[i]))) { bad = true; res.mismatches++; }
                    } else if (gi < 0 && b == 0) res.rows_exc++;
                    if (bad && res.ok) {
                        printf("  FAIL p12 %s B=%d%s row %d b %d: packed %.9g (0x%08x) plain %.9g (0x%08x) ref %.9g err %.3g, row exceptions %u\n", tag, B,
                               gi < 0 ? "" : strf(" R=%d RU=%d", geoms[(size_t)gi].R, geoms[(size_t)gi].RU).c_str(), r, b, y[i], f32_bits(y[i]), yp[i], f32_bits(yp[i]),
                               ref[i], e, rowptr[(size_t)r + 1] - rowptr[(size_t)r]);
                    }
                    if (bad) res.ok = false;
                }
        }
    }
    gpu::release(dx);
    if (!quiet || !res.ok)
        printf("p12 mv %6dx%-5d %-30s B=%s%s  rows: %lld without exceptions (bit-exact vs BF16 kernel), %lld with  max_err=%.2e  %s\n", rows, cols, tag,
               [&] { std::string s; for (size_t i = 0; i < Bs.size(); i++) s += strf("%s%d", i ? "," : "", Bs[i]); return s; }().c_str(),
               geoms.empty() ? "" : " +geoms", res.rows_exact / (long long)Bs.size(), res.rows_exc / (long long)Bs.size(), res.worst, res.ok ? "PASS" : "FAIL");
    if (!res.ok) fails++;
    return res;
}

static void test_one(const char* tag, const HostMat& M, const std::vector<int>& Bs, u64 seed, int xmode, const std::vector<gpu::MvGeom>& geoms = {}) {
    gpu::P12Host h = gpu::p12_pack(M);
    gpu::p12_verify(M, h);           // dies on a difference
    Up u = upload_both(M);
    check_mv(tag, M, u, h.rowptr, Bs, seed, xmode, geoms);
    gpu::mat_release(u.plain);
    gpu::mat_release(u.pk);
}

// format unit checks on the host packer: exact counts for hand-made blocks
static void unit_format() {
    struct Case { const char* what; std::vector<u16> blk; int exc; int E; };
    std::vector<Case> cs;
    auto blk = [](u16 fill) { return std::vector<u16>(32, fill); };
    { auto b = blk(mk(0, 120, 1)); cs.push_back({"all regular, delta 0", b, 0, 120}); }
    { auto b = blk(mk(0, 106, 1)); b[3] = mk(1, 120, 9); cs.push_back({"delta exactly 14", b, 0, 120}); }
    { auto b = blk(mk(0, 105, 1)); b[3] = mk(1, 120, 9); b[4] = mk(0, 106, 0); cs.push_back({"31 at delta 15 -> window moves down, 1 exception", b, 1, 106}); }
    { auto b = blk(mk(0, 120, 1)); b[5] = mk(0, 105, 1); cs.push_back({"one at delta 15", b, 1, 120}); }
    { auto b = blk(0x0000); cs.push_back({"all +0", b, 32, 0}); }
    { auto b = blk(0x8000); b[0] = mk(0, 0, 1); b[1] = 0x7F80; b[2] = 0xFFC0; cs.push_back({"-0, subnormal, inf, NaN", b, 32, 0}); }
    { auto b = blk(mk(0, 107, 2)); b[31] = mk(0, 227, 0); cs.push_back({"one huge, 31 tiny", b, 1, 107}); }
    { auto b = blk(mk(0, 254, 127)); b[0] = mk(1, 240, 0); cs.push_back({"max finite exponent, delta 14", b, 0, 254}); }
    { auto b = blk(mk(0, 1, 0)); b[0] = mk(1, 15, 0); cs.push_back({"min normal, delta 14", b, 0, 15}); }
    bool ok = true;
    for (const Case& c : cs) {
        HostMat M = new_mat(MatKind::BF16, 1, 32);
        memcpy(M.w.data(), c.blk.data(), 64);
        gpu::P12Host h = gpu::p12_pack(M);
        gpu::p12_verify(M, h);
        const int E = h.d[32 + 16];
        const bool good = (int)h.ent.size() == c.exc && E == c.E;
        if (!good) { ok = false; printf("  FAIL p12 unit '%s': %zu exceptions (expected %d), block exponent %d (expected %d)\n", c.what, h.ent.size(), c.exc, E, c.E); }
    }
    printf("p12 format unit cases: %zu hand-made blocks (exception counts and block exponents)  %s\n", cs.size(), ok ? "PASS" : "FAIL");
    if (!ok) fails++;
}

static void tests_ffn_p12() {
    // ffn with packed W1 and W2 (BF16 shapes of the tiny configuration and a Nano-like one): tmp = act(W1 x) checked
    // against act(double reference) (bit-exact vs the plain ffn's tmp for rows without exceptions), y against
    // the double reference of W2 * (the GPU's own tmp).
    struct Sh { int in, hid; };
    bool all_ok = true;
    for (const Sh s : {Sh{96, 384}, Sh{64, 96}, Sh{3072, 4096}}) {
        HostMat W1 = stress_bf16(s.hid, s.in, 41 + s.hid, true), W2 = stress_bf16(s.in, s.hid, 42 + s.in, true);
        gpu::P12Host h1 = gpu::p12_pack(W1), h2 = gpu::p12_pack(W2);
        Up u1 = upload_both(W1), u2 = upload_both(W2);
        for (int B : {1, 2, 4}) {
            std::vector<f32> x = make_x(4 * s.in, 77 + B, 0);
            for (auto& v : x) v *= 40.0f;          // pre-activations of both signs, some in the tanh clamp
            gpu::dptr dx = gpu::upload_new(x), t1 = nan_buf((size_t)B * s.hid), y1 = nan_buf((size_t)B * s.in), t0 = nan_buf((size_t)B * s.hid), y0 = nan_buf((size_t)B * s.in);
            gpu::ffn(u1.pk, u2.pk, dx, t1, y1, B, 16.0f);
            gpu::ffn(u1.plain, u2.plain, dx, t0, y0, B, 16.0f);
            std::vector<f32> tp = gpu::download_vec<f32>(t1, (size_t)B * s.hid), yp = gpu::download_vec<f32>(y1, (size_t)B * s.in + GUARD);
            std::vector<f32> tq = gpu::download_vec<f32>(t0, (size_t)B * s.hid);
            std::vector<double> r1, l1, r2, l2;
            mv_ref(W1, x.data(), B, r1, l1);
            mv_ref(W2, tp.data(), B, r2, l2);
            double worst = 0;
            bool ok = guard_ok(yp, (size_t)B * s.in);
            for (int b = 0; b < B; b++)
                for (int r = 0; r < s.hid; r++) {
                    const size_t i = (size_t)b * s.hid + r;
                    const double pre = r1[i], c = 16.0 * std::tanh(pre / 16.0), a = pre > 0 ? c * c : 0.0;
                    const double dp = TOL * l1[i];
                    const double allow = 2.0 * (std::fabs(c) + dp) * dp + 1e-5 * a + 1e-30;
                    const double e = std::fabs(tp[i] - a) / allow;
                    worst = std::max(worst, e * TOL);
                    if (!(e <= 1.0)) ok = false;
                    if (h1.rowptr[(size_t)r + 1] == h1.rowptr[(size_t)r] && f32_bits(tp[i]) != f32_bits(tq[i])) ok = false;
                }
            for (int b = 0; b < B; b++)
                for (int r = 0; r < s.in; r++) {
                    const size_t i = (size_t)b * s.in + r;
                    const double e = out_err(yp[i], r2[i], l2[i], 3e-45 * s.hid);
                    worst = std::max(worst, e);
                    if (!(e <= TOL)) ok = false;
                }
            printf("p12 ffn %5d->%5d->%5d stress W1, W2 packed B=%d  max_err=%.2e  %s\n", s.in, s.hid, s.in, B, worst, ok ? "PASS" : "FAIL");
            all_ok = all_ok && ok;
            for (gpu::dptr p : {dx, t1, y1, t0, y0}) gpu::release(p);
        }
        for (gpu::Mat* m : {&u1.plain, &u1.pk, &u2.plain, &u2.pk}) gpu::mat_release(*m);
    }
    if (!all_ok) fails++;
}

static void tests_views_policy() {
    // row-prefix view (the engine's lookahead gate view) = the first rows of the full packed result, bit for bit
    HostMat M = stress_bf16(1280, 3072, 91);
    gpu::linear_tune.p12_max_exc = 1.0;
    Up u = upload_both(M);
    gpu::linear_tune.p12_max_exc = 1.0 / 64;
    const gpu::Mat v{u.pk.kind, 512, u.pk.cols, u.pk.w, u.pk.s};
    std::vector<f32> x = make_x(4 * 3072, 5, 0);
    gpu::dptr dx = gpu::upload_new(x), ya = nan_buf(4 * 1280), yb = nan_buf(4 * 512);
    bool ok = gpu::mat_is_p12(v);
    for (int B : {1, 4}) {
        gpu::mv(u.pk, dx, ya, B);
        gpu::mv(v, dx, yb, B);
        std::vector<f32> a = gpu::download_vec<f32>(ya, (size_t)B * 1280), b = gpu::download_vec<f32>(yb, (size_t)B * 512);
        for (int bb = 0; bb < B; bb++) ok = ok && memcmp(&a[(size_t)bb * 1280], &b[(size_t)bb * 512], 512 * 4) == 0;
    }
    printf("p12 row-prefix view 512 of 1280 rows (B=1,4): bit-identical to the full matrix's first rows  %s\n", ok ? "PASS" : "FAIL");
    if (!ok) fails++;
    // VRAM accounting and policy
    const size_t vb = gpu::mat_vram_bytes(u.pk), vp = gpu::mat_vram_bytes(u.plain);
    printf("p12 VRAM 1280x3072: plain %zu bytes, packed %zu bytes (%.4f of plain, %.3f bits per weight incl. exceptions)\n", vp, vb, (double)vb / vp, vb * 8.0 / (1280.0 * 3072));
    gpu::release(dx); gpu::release(ya); gpu::release(yb);
    gpu::mat_release(u.plain); gpu::mat_release(u.pk);
    {   // too many exceptions -> plain BF16 fallback (rand_bf16 spans 16 binades: ~6 % exceptions)
        HostMat R = rand_bf16(64, 256, 3);
        const gpu::P12Stats s0 = gpu::p12_stats();
        gpu::linear_set_pack12(true);
        gpu::Mat g = gpu::mat_upload(R);
        gpu::linear_set_pack12(false);
        const gpu::P12Stats s1 = gpu::p12_stats();
        const bool fb = !gpu::mat_is_p12(g) && s1.fallbacks == s0.fallbacks + 1;
        printf("p12 policy: a matrix with %.1f %% exceptions (limit %.2f %%) is uploaded as plain BF16  %s\n", 100.0 * gpu::p12_pack(R).ent.size() / (64.0 * 256), 100 * gpu::linear_tune.p12_max_exc, fb ? "PASS" : "FAIL");
        if (!fb) fails++;
        gpu::mat_release(g);
        // ...and packs with the limit raised (the same stress through the kernel: ~6 % exceptions, every block slow path)
        gpu::linear_tune.p12_max_exc = 1.0;
        test_one("rand 16 binades (~6% exc)", rand_bf16(300, 256, 4), {1, 2, 3, 4}, 6, 0);
        test_one("rand 16 binades (~6% exc)", rand_bf16(1000, 3072, 5), {1, 4}, 7, 0);
        gpu::linear_tune.p12_max_exc = 1.0 / 64;
    }
    {   // threshold: below p12_min_weights a matrix stays plain
        const long long old_min = gpu::linear_tune.p12_min_weights;
        gpu::linear_tune.p12_min_weights = 1000000;
        gpu::linear_set_pack12(true);
        gpu::Mat g = gpu::mat_upload(gauss_bf16(96, 3072, 8));
        gpu::Mat h = gpu::mat_upload(gauss_bf16(512, 3072, 9));
        gpu::linear_set_pack12(false);
        gpu::linear_tune.p12_min_weights = old_min;
        const bool ok2 = !gpu::mat_is_p12(g) && gpu::mat_is_p12(h);
        printf("p12 policy: threshold 1e6 weights: 96x3072 stays plain, 512x3072 is packed  %s\n", ok2 ? "PASS" : "FAIL");
        if (!ok2) fails++;
        gpu::mat_release(g); gpu::mat_release(h);
    }
}

// real tensors of the checkpoint: one GDP wqkvg + wdb + wo, one MoE gate|down, a slice of the unembedding
static void tests_real(bool full_rows) {
    Timer t;
    Checkpoint ck = Checkpoint::open(ckpt_dir());
    const ModelConfig& c = ck.cfg;
    int bg = -1, bm = -1;
    for (int b = 0; b < c.n_blocks; b++) {
        if (bg < 0 && c.blocks[(size_t)b].mixer == 'M') bg = b;
        if (bm < 0 && c.blocks[(size_t)b].ffn == 'E' && b > 3) bm = b;
    }
    if (bg < 0 || bm < 0) { printf("  FAIL p12 real: no GDP / MoE block found\n"); fails++; return; }
    auto run = [&](const char* tag, const HostMat& M, const std::vector<int>& Bs) {
        if (M.kind != MatKind::BF16) { printf("  FAIL p12 real %s: not BF16\n", tag); fails++; return; }
        gpu::P12Host h = gpu::p12_pack(M);
        gpu::p12_verify(M, h);
        Up u = upload_both(M);
        check_mv(tag, M, u, h.rowptr, Bs, 1234, 0, {}, false);
        int rx = 0;
        for (int i = 0; i < M.rows; i++) rx += h.rowptr[(size_t)i + 1] > h.rowptr[(size_t)i];
        printf("     %s: %zu exceptions = %.4f %% of the weights, %d of %d rows have at least one\n", tag, h.ent.size(), 100.0 * h.ent.size() / ((double)M.rows * M.cols), rx, M.rows);
        gpu::mat_release(u.plain); gpu::mat_release(u.pk);
    };
    {
        BlockHost hb = load_block(ck, bg);
        run(strf("real blk%d gdp wqkvg", bg).c_str(), hb.gdp.wqkvg, {1, 2, 4});
        run(strf("real blk%d gdp wdb", bg).c_str(), hb.gdp.wdb, {1, 4});
        run(strf("real blk%d gdp wo", bg).c_str(), hb.gdp.wo, {1, 2, 4});
    }
    {
        BlockHost hb = load_block(ck, bm);
        run(strf("real blk%d moe gate|down", bm).c_str(), hb.moe.gate_down, {1, 2, 4});
        if (hb.moe.up.kind == MatKind::BF16) run(strf("real blk%d moe up_proj", bm).c_str(), hb.moe.up, {1, 4});
    }
    {
        HeadHost hh = load_head(ck);
        const int n = full_rows ? hh.out.rows : 16384;
        for (int part = 0; part < (full_rows ? 1 : 2); part++) {      // first and last rows of the vocabulary
            const int r0 = full_rows ? 0 : (part == 0 ? 0 : hh.out.rows - n);
            HostMat S = new_mat(MatKind::BF16, n, hh.out.cols);
            memcpy(S.w.data(), hh.out.w.data() + (size_t)r0 * hh.out.cols * 2, S.w.size());
            run(strf("real unembedding rows %d..%d", r0, r0 + n - 1).c_str(), S, {1, 4});
        }
    }
    printf("p12 real-tensor tests: %.1f s\n", t.sec());
}

void run_tests(bool real, bool full_unembed) {
    Timer t;
    gpu::linear_tune.p12_min_weights = 0;     // the kernel tests pack every shape (the default threshold is tested separately)
    printf("\n---- packed-12 BF16 (p12) correctness\n");
    printf("p12 kernel registers/thread (launchable threads/block):");
    for (int B = 1; B <= 4; B++)
        for (int ru = 1; ru <= 2; ru++) {
            const gpu::MvInfo a = gpu::mv_info_p12(B, ru, false), b = gpu::mv_info_p12(B, ru, true);
            printf("  B=%d RU=%d: %d (%d)%s", B, ru, a.regs, a.max_threads, (a.regs == b.regs && a.max_threads == b.max_threads) ? "" : strf(" act %d (%d)", b.regs, b.max_threads).c_str());
        }
    printf("\n");
    unit_format();
    const std::vector<int> B124 = {1, 2, 4}, B1234 = {1, 2, 3, 4};
    const std::vector<gpu::MvGeom> geoms = {{1, 1}, {3, 1}, {3, 2}, {8, 2}, {16, 1}, {64, 2}, {5000, 2}};
    // edge matrix of the BF16 suite (subnormal blocks, huge blocks, the whole exponent range), every geometry
    gpu::linear_tune.p12_max_exc = 1.0;        // these matrices are mostly exceptions: force packing
    test_one("bf16 edge matrix", edge_bf16(546, 3072, 778), B1234, 13, 1, geoms);
    test_one("bf16 edge matrix, x=0", edge_bf16(546, 3072, 778), B124, 14, 2);
    test_one("non-finite weights (inf/NaN)", nonfinite_bf16(300, 3072, 15), B124, 16, 1);
    test_one("stress", stress_bf16(546, 3072, 17), B1234, 18, 0, geoms);
    test_one("stress, |x| >= 0.25", stress_bf16(546, 3072, 19), B124, 20, 1);
    // tiny shapes (cols 96, 32, 64 ...) and the wide rows that need column segments
    struct Sh { int rows, cols; };
    const Sh tiny[] = {{384, 96}, {8, 96}, {96, 32}, {128, 96}, {96, 64}, {64, 96}, {34, 96}, {48, 96}, {192, 96}, {96, 192}, {96, 384},
                       {512, 96}, {1, 32}, {1, 96}, {7, 64}, {33, 192}, {257, 384}, {70, 1056}, {3, 32768}, {37, 20032}, {24, 32768}};
    u64 seed = 500;
    gpu::linear_tune.p12_max_exc = 1.0;
    for (const Sh& s : tiny) {
        test_one("tiny stress", stress_bf16(s.rows, s.cols, seed), B1234, seed + 1, 0, {{1, 1}, {3, 2}, {64, 2}});
        test_one("tiny gauss", gauss_bf16(s.rows, s.cols, seed + 2), B1234, seed + 3, 0);
        seed += 4;
    }
    // Nano shapes, realistic statistics + stress rows (the stress rows hold more exceptions than the 1/64 policy allows)
    test_one("nano gdp wqkvg (gauss)", gauss_bf16(18432, 3072, 601), B124, 602, 0);
    test_one("nano gdp wqkvg (stress)", stress_bf16(18432, 3072, 603), B124, 604, 0);
    test_one("nano gate|down", stress_bf16(1280, 3072, 605), B124, 606, 0);
    test_one("nano gdp wo", stress_bf16(3072, 1536, 607), B124, 608, 0);
    test_one("nano up_proj", stress_bf16(3072, 768, 609), B124, 610, 0);
    test_one("nano gdp wdb", stress_bf16(96, 3072, 611), B124, 612, 0);
    tests_ffn_p12();
    gpu::linear_tune.p12_max_exc = 1.0 / 64;
    tests_views_policy();
    if (real) tests_real(full_unembed);
    gpu::linear_tune.p12_min_weights = -1;
    printf("p12 correctness: %.1f s\n", t.sec());
}

// die() paths of the packed format, run as child processes like adv::die_paths. 100: control (valid packed calls)
struct PDie { int id; const char* keyword; const char* what; };
static const PDie PDIE[] = {
    {100, "", "control: packed upload with every fault switch off"},
    {101, "does not decode", "verifier: flipped sign|mantissa bit"},
    {102, "does not decode", "verifier: changed delta nibble"},
    {103, "does not decode", "verifier: changed block exponent"},
    {104, "does not decode", "verifier: changed exception value"},
    {105, "does not decode", "verifier: changed exception column"},
    {106, "does not decode", "verifier: dropped exception"},
    {107, "does not decode", "verifier: delta 15 on a regular weight"},
    {108, "does not decode", "p12_verify (host API) on a corrupted buffer"},
    {109, "neither a packed", "mv on a view at a row offset of a packed matrix"},
    {113, "inside the packed", "mv on a plain-BF16 Mat (s = 0) pointing into a packed matrix"},
    {110, "neither a packed", "mv on a packed view with a wrong s"},
    {111, "row-prefix", "mv on a packed view with more rows than the matrix"},
    {112, "view of a packed", "mat_release on a row-prefix view"},
};
int die_child(int id) {
    gpu::init();
    HostMat M = stress_bf16(64, 256, 3);           // exceptions in the first chunk
    gpu::dptr x = gpu::alloc_n<f32>(4 * 256), y = gpu::alloc_n<f32>(4 * 128);
    gpu::fill8(x, 0, 4 * 256 * 4);
    gpu::linear_tune.p12_max_exc = 1.0;
    gpu::linear_tune.p12_min_weights = 0;
    gpu::linear_set_pack12(true);
    if (id >= 101 && id <= 107) { gpu::linear_tune.p12_fault = id - 100; gpu::mat_upload(M); printf("p12 die case %d returned without dying\n", id); return 0; }
    gpu::Mat P = gpu::mat_upload(M);
    switch (id) {
    case 100: { gpu::dptr z = gpu::alloc_n<f32>(4 * 256); gpu::mv(P, x, y, 4); gpu::ffn(P, gpu::mat_upload(stress_bf16(256, 64, 4)), x, y, z, 1, 16.0f); gpu::sync(); return 0; }
    case 108: { gpu::P12Host h = gpu::p12_pack(M); h.d[5] ^= 0x40; gpu::p12_verify(M, h); break; }   // row 0 is gaussian: column 5 is regular
    case 109: { const gpu::Mat v{P.kind, 8, P.cols, P.w + 2 * gpu::p12_row_bytes(256), P.s}; gpu::mv(v, x, y, 1); break; }
    case 110: { const gpu::Mat v{P.kind, 8, P.cols, P.w, P.s + 4}; gpu::mv(v, x, y, 1); break; }
    case 111: { const gpu::Mat v{P.kind, 65, P.cols, P.w, P.s}; gpu::mv(v, x, y, 1); break; }
    case 112: { gpu::Mat v{P.kind, 8, P.cols, P.w, P.s}; gpu::mat_release(v); break; }
    case 113: { const gpu::Mat v{MatKind::BF16, 8, P.cols, P.w + 2 * gpu::p12_row_bytes(256), 0}; gpu::mv(v, x, y, 1); break; }
    default: printf("unknown p12 die case %d\n", id); return 3;
    }
    printf("p12 die case %d returned without dying\n", id);
    return 0;
}
void die_paths() {
    char* exe = nullptr;
    if (_get_pgmptr(&exe) != 0 || !exe || !*exe) { printf("p12 die paths: cannot find the path of this executable  FAIL\n"); fails++; return; }
    int n_bad = 0, n = 0;
    for (const PDie& dc : PDIE) {
        const std::string cmd = strf("\"\"%s\" --die-case %d 2>&1\"", exe, dc.id);
        FILE* f = _popen(cmd.c_str(), "r");
        if (!f) { n_bad++; continue; }
        std::string out;
        char buf[512];
        while (fgets(buf, sizeof buf, f)) out += buf;
        const int rc = _pclose(f);
        const bool ok = dc.id == 100 ? (rc == 0 && out.find("fatal") == std::string::npos)
                                     : (rc == 1 && out.find("fatal:") != std::string::npos && out.find(dc.keyword) != std::string::npos);
        n++;
        while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) out.pop_back();
        if (dc.id >= 101 && dc.id <= 108 && ok) printf("  p12 verifier caught case %d (%s): %s\n", dc.id, dc.what, out.substr(out.find("fatal:")).c_str());
        if (!ok) { n_bad++; printf("  FAIL p12 die case %d (%s): exit code %d; output: \"%s\"\n", dc.id, dc.what, rc, out.c_str()); }
    }
    printf("p12 die paths: %d child processes (1 control + %d corruptions / invalid views that must die)  %s\n", n, n - 1, n_bad ? "FAIL" : "PASS");
    if (n_bad) fails++;
}

// ---- start-up cost on the real model: every BF16 matrix of every block and the head, packed + verified on the host
// (the work mat_upload adds), read-only through Checkpoint + load_block / load_head. Load time reported separately.
void startup_real() {
    Checkpoint ck = Checkpoint::open(ckpt_dir());
    const ModelConfig& c = ck.cfg;
    double t_load = 0, t_pack = 0, t_ver = 0;
    long long nw = 0, nexc = 0, nm = 0;
    double worst_frac = 0;
    std::string worst_name;
    double t_up_plain = 0, t_up_pk = 0;
    long long n_pk = 0;
    gpu::init();
    auto one = [&](const std::string& name, const HostMat& M) {
        if (M.kind != MatKind::BF16 || M.rows == 0) return;
        {   // the engine's path: mat_upload plain vs packed (default threshold and policy), synchronous uploads
            Timer tu;
            gpu::Mat a = gpu::mat_upload(M);
            t_up_plain += tu.sec();
            gpu::mat_release(a);
            gpu::linear_set_pack12(true);
            tu.reset();
            gpu::Mat b = gpu::mat_upload(M);
            t_up_pk += tu.sec();
            gpu::linear_set_pack12(false);
            n_pk += gpu::mat_is_p12(b);
            gpu::mat_release(b);
        }
        Timer t;
        gpu::P12Host h = gpu::p12_pack(M);
        t_pack += t.sec();
        t.reset();
        gpu::p12_verify(M, h);
        t_ver += t.sec();
        nw += (long long)M.rows * M.cols;
        nexc += (long long)h.ent.size();
        nm++;
        const double fr = (double)h.ent.size() / ((double)M.rows * M.cols);
        if (fr > worst_frac) { worst_frac = fr; worst_name = name; }
    };
    for (int b = 0; b < c.n_blocks; b++) {
        Timer t;
        BlockHost hb = load_block(ck, b);
        t_load += t.sec();
        one(strf("blk%d wqkvg", b), hb.gdp.wqkvg); one(strf("blk%d wdb", b), hb.gdp.wdb); one(strf("blk%d gdp.wo", b), hb.gdp.wo);
        one(strf("blk%d att.wqkv", b), hb.att.wqkv); one(strf("blk%d att.wo", b), hb.att.wo); one(strf("blk%d idx_wq", b), hb.att.idx_wq); one(strf("blk%d idx_wkw", b), hb.att.idx_wkw);
        one(strf("blk%d ffn.w1", b), hb.ffn.w1); one(strf("blk%d ffn.w2", b), hb.ffn.w2);
        one(strf("blk%d gate_down", b), hb.moe.gate_down); one(strf("blk%d up", b), hb.moe.up); one(strf("blk%d sw1", b), hb.moe.sw1); one(strf("blk%d sw2", b), hb.moe.sw2);
    }
    {
        Timer t;
        HeadHost hh = load_head(ck);
        t_load += t.sec();
        one("output", hh.out);
    }
    printf("P12 STARTUP real model: %lld BF16 matrices, %.3f G weights (%.2f GB BF16), %lld exceptions (%.5f %%; worst matrix %s %.5f %%)\n", nm, nw / 1e9, nw * 2 / 1e9, nexc,
           100.0 * nexc / nw, worst_name.c_str(), 100 * worst_frac);
    printf("P12 STARTUP pack %.2f s (%.2f GB/s of BF16 input), verify %.2f s (%.2f GB/s), total added %.2f s on %d host threads; checkpoint load_block/load_head %.1f s\n",
           t_pack, nw * 2 / 1e9 / t_pack, t_ver, nw * 2 / 1e9 / t_ver, t_pack + t_ver, (int)std::min(16u, std::thread::hardware_concurrency()), t_load);
    const gpu::P12Stats st = gpu::p12_stats();
    printf("P12 STARTUP engine path (mat_upload, default threshold %lld weights): plain %.2f s, packed %.2f s -> added %.2f s; %lld of %lld matrices packed "
           "(inside mat_upload: pack %.2f s, verify %.2f s, %lld fallbacks)\n", (long long)gpu::kP12MinWeights, t_up_plain, t_up_pk, t_up_pk - t_up_plain, n_pk, nm,
           st.pack_s, st.verify_s, st.fallbacks);
}

// ---- benchmark: plain BF16 vs packed on the Nano shapes, stream-cold, GB/s of ORIGINAL (BF16) weight bytes
struct BT { double plain_us, pk_us; };
static BT bench_pair(const char* tag, const HostMat& M, int B, int reps, bool print = true) {
    const size_t wb = M.w.size();
    gpu::linear_set_pack12(true);
    gpu::Mat probe = gpu::mat_upload(M);
    gpu::linear_set_pack12(false);
    const size_t pkb = gpu::mat_vram_bytes(probe);
    const bool is_pk = gpu::mat_is_p12(probe);
    gpu::mat_release(probe);
    BT r{0, 0};
    const int n = n_copies(wb), np = n_copies(pkb);
    if (!vram_ok(wb * n + pkb * np, tag)) return r;
    std::vector<f32> x = make_x(4 * M.cols, 1, 0);
    gpu::dptr dx = gpu::upload_new(x), dy = gpu::alloc_n<f32>((size_t)4 * M.rows);
    {
        std::vector<gpu::Mat> G;
        for (int i = 0; i < n; i++) G.push_back(gpu::mat_upload(M));
        gpu::mv(G[0], dx, dy, B); gpu::sync();
        r.plain_us = stream_time(n, reps, [&](int c) { gpu::mv(G[c], dx, dy, B); }).us;
        for (auto& g : G) gpu::mat_release(g);
    }
    {
        std::vector<gpu::Mat> G;
        gpu::linear_set_pack12(true);
        for (int i = 0; i < np; i++) G.push_back(gpu::mat_upload(M));
        gpu::linear_set_pack12(false);
        gpu::mv(G[0], dx, dy, B); gpu::sync();
        r.pk_us = stream_time(np, reps, [&](int c) { gpu::mv(G[c], dx, dy, B); }).us;
        for (auto& g : G) gpu::mat_release(g);
    }
    if (print) {
        const gpu::MvGeom g = gpu::mv_geom_p12(M.rows, M.cols, B);
        printf("BENCH p12 %6dx%-5d B=%d %-16s | BF16 %8.2f us %6.1f GB/s | packed%s %8.2f us %6.1f GB/s-of-BF16 (%6.1f GB/s read) | %+6.1f %% time | VRAM %7.2f MB -> %7.2f MB | copies %d/%d R=%d RU=%d\n",
               M.rows, M.cols, B, tag, r.plain_us, wb / r.plain_us * 1e-3, is_pk ? "" : "(NOT PACKED)", r.pk_us, wb / r.pk_us * 1e-3, pkb / r.pk_us * 1e-3,
               100.0 * (r.pk_us / r.plain_us - 1), (wb + 64) / 1e6, pkb / 1e6, n, np, g.R, g.RU);
    }
    gpu::release(dx); gpu::release(dy);
    return r;
}
static BT bench_unembed_pair(int B, int reps) {
    BT r{0, 0};
    if (!vram_ok((size_t)262144 * 3072 * 2 + ((size_t)64 << 20), "p12 unembedding pair")) return r;       // plain and packed are never resident together
    HostMat M = gauss_bf16(262144, 3072, 77);
    std::vector<f32> x = make_x(4 * 3072, 3, 0);
    gpu::dptr dx = gpu::upload_new(x), dy = gpu::alloc_n<f32>((size_t)4 * 262144);
    {
        gpu::Mat G = gpu::mat_upload(M);
        gpu::mv(G, dx, dy, B); gpu::sync();
        r.plain_us = stream_time(4, reps, [&](int) { gpu::mv(G, dx, dy, B); }).us;
        gpu::mat_release(G);
    }
    gpu::linear_set_pack12(true);
    gpu::Mat P = gpu::mat_upload(M);
    gpu::linear_set_pack12(false);
    gpu::mv(P, dx, dy, B); gpu::sync();
    r.pk_us = stream_time(4, reps, [&](int) { gpu::mv(P, dx, dy, B); }).us;
    const size_t wb = M.w.size(), pkb = gpu::mat_vram_bytes(P);
    const gpu::MvGeom g = gpu::mv_geom_p12(262144, 3072, B);
    printf("BENCH p12 %6dx%-5d B=%d %-16s | BF16 %8.2f us %6.1f GB/s | packed %8.2f us %6.1f GB/s-of-BF16 (%6.1f GB/s read) | %+6.1f %% time | VRAM %7.2f MB -> %7.2f MB | 1 copy, 4 queued R=%d RU=%d\n",
           262144, 3072, B, "unembedding", r.plain_us, wb / r.plain_us * 1e-3, r.pk_us, wb / r.pk_us * 1e-3, pkb / r.pk_us * 1e-3, 100.0 * (r.pk_us / r.plain_us - 1),
           (wb + 64) / 1e6, pkb / 1e6, g.R, g.RU);
    gpu::mat_release(P);
    gpu::release(dx); gpu::release(dy);
    return r;
}
void benchmark(int reps) {
    gpu::linear_tune.p12_min_weights = 0;     // measure every shape packed; the default policy is applied in the estimate
    printf("\n---- p12 benchmark: stream-cold (distinct copies >= 768 MB, queued, one sync), gaussian bf16 weights (realistic exception rate)\n");
    printf("VRAM free: %.2f GB\n", gpu::mem_free() / 1e9);
    struct Sh { const char* tag; int rows, cols; double per_token; };
    const Sh sh[] = {{"gdp wqkvg", 18432, 3072, 32}, {"gdp wdb", 96, 3072, 32}, {"gdp wo", 3072, 1536, 32}, {"gate|down", 1280, 3072, 28}, {"up_proj", 3072, 768, 28}};
    for (int B : {1, 4}) {
        double tp = 0, tk = 0, best = 0, pol = 0;     // pol: the default threshold kP12MinWeights
        for (const Sh& s : sh) {
            const BT t = bench_pair(s.tag, gauss_bf16(s.rows, s.cols, 31 + s.rows), B, reps);
            tp += s.per_token * t.plain_us;
            tk += s.per_token * std::min(t.plain_us, t.pk_us);       // per-matrix choice
            best += s.per_token * t.pk_us;
            pol += s.per_token * ((long long)s.rows * s.cols >= gpu::kP12MinWeights ? t.pk_us : t.plain_us);
        }
        const BT u = bench_unembed_pair(B, reps / 3 + 3);
        tp += u.plain_us; tk += std::min(u.plain_us, u.pk_us); best += u.pk_us; pol += u.pk_us;
        printf("P12 PER TOKEN B=%d: BF16 mat-vecs %.3f ms -> packed everywhere %.3f ms (%+.1f %%), best per shape %.3f ms (%+.1f %%), saving %.3f ms per %s\n", B, tp / 1e3, best / 1e3,
               100 * (best / tp - 1), tk / 1e3, 100 * (tk / tp - 1), (tp - tk) / 1e3, B == 1 ? "token" : "4-token step");
        printf("P12 PER TOKEN B=%d: default policy (pack rows*cols >= %lld) %.3f ms (%+.1f %%, saving %.3f ms)\n", B, (long long)gpu::kP12MinWeights, pol / 1e3, 100 * (pol / tp - 1), (tp - pol) / 1e3);
    }
}
// exception-handling alternatives (linear_tune.p12_variant), same copies, interleaved passes; 2 and 3 must give the
// bit-identical output of 0
void variants(int reps) {
    struct Sh { int rows, cols; };
    gpu::linear_tune.p12_min_weights = 0;
    printf("\n---- p12 exception-handling alternatives, stream-cold us per launch (gaussian weights); pass 1 | pass 2\n");
    for (const Sh s : {Sh{96, 3072}, Sh{1280, 3072}, Sh{3072, 768}, Sh{3072, 1536}, Sh{18432, 3072}}) {
        HostMat M = gauss_bf16(s.rows, s.cols, 11 + s.rows);
        const int n = n_copies(M.w.size());
        if (!vram_ok((size_t)n * (M.w.size() + (size_t)s.rows * gpu::p12_row_bytes(s.cols)), "p12 variants")) continue;
        std::vector<gpu::Mat> GP, GK;
        for (int i = 0; i < n; i++) GP.push_back(gpu::mat_upload(M));
        gpu::linear_set_pack12(true);
        for (int i = 0; i < n; i++) GK.push_back(gpu::mat_upload(M));
        gpu::linear_set_pack12(false);
        const gpu::P12Host h = gpu::p12_pack(M);
        int rows_exc = 0;
        for (int r = 0; r < s.rows; r++) rows_exc += h.rowptr[(size_t)r + 1] > h.rowptr[(size_t)r];
        std::vector<f32> x = make_x(4 * s.cols, 1, 0);
        gpu::dptr dx = gpu::upload_new(x), dy = gpu::alloc_n<f32>((size_t)4 * s.rows);
        for (int B : {1, 4}) {
            std::vector<f32> y0;
            bool same = true;
            for (int v = 0; v <= 3; v++) {
                gpu::linear_tune.p12_variant = v;
                gpu::fill8(dy, 0xFF, (size_t)4 * s.rows * 4);
                gpu::mv(GK[0], dx, dy, B);
                std::vector<f32> y = gpu::download_vec<f32>(dy, (size_t)B * s.rows);
                if (v == 0) y0 = y; else if (v != 1) same = same && memcmp(y.data(), y0.data(), y.size() * 4) == 0;
            }
            printf("P12 VARIANTS %6dx%-5d B=%d (%zu exceptions in %d rows) variants 2,3 bit-identical to 0: %s |", s.rows, s.cols, B, h.ent.size(), rows_exc, same ? "yes" : "NO");
            if (!same) fails++;
            for (int pass = 0; pass < 2; pass++) {
                gpu::linear_tune.p12_variant = 0;
                const double tp = stream_time(n, reps, [&](int c) { gpu::mv(GP[c], dx, dy, B); }).us;
                double tv[4];
                for (int v = 0; v <= 3; v++) {
                    gpu::linear_tune.p12_variant = v;
                    tv[v] = stream_time(n, reps, [&](int c) { gpu::mv(GK[c], dx, dy, B); }).us;
                }
                printf(" BF16 %.2f  csr %.2f  none %.2f  2nd-launch %.2f  csr+prefetch %.2f %s", tp, tv[0], tv[1], tv[2], tv[3], pass ? "" : "|");
            }
            printf("\n");
        }
        gpu::linear_tune.p12_variant = 0;
        gpu::release(dx); gpu::release(dy);
        for (auto& g : GP) gpu::mat_release(g);
        for (auto& g : GK) gpu::mat_release(g);
    }
}
void sweep(int reps) {
    gpu::linear_tune.p12_min_weights = 0;
    struct Sh { int rows, cols; };
    for (const Sh s : {Sh{18432, 3072}, Sh{1280, 3072}, Sh{3072, 1536}, Sh{3072, 768}, Sh{96, 3072}}) {
        HostMat M = gauss_bf16(s.rows, s.cols, 5);
        gpu::linear_set_pack12(true);
        const size_t pkb = [&] { gpu::Mat t = gpu::mat_upload(M); size_t b = gpu::mat_vram_bytes(t); gpu::mat_release(t); return b; }();
        const int n = n_copies(pkb);
        if (!vram_ok((size_t)n * pkb, "p12 sweep")) { gpu::linear_set_pack12(false); continue; }
        std::vector<gpu::Mat> G;
        for (int i = 0; i < n; i++) G.push_back(gpu::mat_upload(M));
        gpu::linear_set_pack12(false);
        std::vector<f32> x = make_x(4 * s.cols, 1, 0);
        gpu::dptr dx = gpu::upload_new(x), dy = gpu::alloc_n<f32>((size_t)4 * s.rows);
        for (int B : {1, 2, 4}) {
            const gpu::MvGeom a = gpu::mv_geom_p12(s.rows, s.cols, B);
            gpu::mv(G[0], dx, dy, B); gpu::sync();
            const Timing ta = stream_time(n, reps, [&](int c) { gpu::mv(G[c], dx, dy, B); });
            printf("P12 SWEEP %6dx%-5d B=%d auto R=%d RU=%d: %.1f us |", s.rows, s.cols, B, a.R, a.RU, ta.us);
            for (int ru : {1, 2})
                for (int R : {1, 2, 4, 8, 16, 32, 64}) {
                    if (R % ru || 4 * B * R * ((s.cols / 32 + 31) / 32) > 48 * 1024) continue;
                    gpu::MvGeom g{R, ru};
                    gpu::mv_g(G[0], dx, dy, B, g); gpu::sync();
                    printf(" %d/%d:%.1f", R, ru, stream_time(n, reps, [&](int c) { gpu::mv_g(G[c], dx, dy, B, g); }).us);
                }
            printf("  (R/RU:us)\n");
        }
        gpu::release(dx); gpu::release(dy);
        for (auto& g : G) gpu::mat_release(g);
    }
}

} // namespace p12t

// =====================================================================================================================
// REVIEW of the packed-12 work (namespace rvb). Every reference here is written from the FORMAT TEXT of linear.h and
// the kernel's documented summation order only; it shares no code with the packer, the verifier or p12t:
//   decode_host   a decoder of P12Host in bf16 FIELD arithmetic (sign / exponent field / mantissa), not the fp32-bit
//                 formula of the implementation; also checks "exception iff not regular" and that the block exponent
//                 keeps the largest possible number of weights regular (sliding window over the exponent histogram)
//   emu_row       an fp32 emulation of the kernel's exact operation order (4 FMA chains per 32-column block, the
//                 pairwise chain sum, the xor-shuffle tree of the warp, the warp sums in order, then the row's
//                 exceptions by fma in column order): the GPU result must be BIT-IDENTICAL for every row, including
//                 the rows with exceptions (an exception applied twice, not at all, in the wrong row or before / after
//                 the wrong step changes the bits). The same emulation without exceptions is the plain BF16 kernel.
//   one-hot       x = unit vectors: y must be exactly the weight, for every finite bf16 pattern and for exceptions in
//                 every column segment of a wide row (order-independent: catches "counted once per segment")
//   bit flips     random single-bit corruptions of a packed matrix in child processes: p12_verify must die exactly
//                 when the independent decoder says the matrix changed
// =====================================================================================================================
namespace rvb {

static bool same_f(f32 a, f32 b) { return f32_bits(a) == f32_bits(b) || (a != a && b != b); }
static size_t spec_row_bytes(int cols) { return ((size_t)cols + (size_t)cols / 2 + (size_t)cols / 32 + 15) / 16 * 16; }

// independent decoder; exc (optional) receives 1 for every weight stored as an exception
static bool decode_host(const gpu::P12Host& h, std::vector<u16>& out, std::vector<u8>* exc, std::string& err, bool strict_format = true) {
    const int rows = h.rows, cols = h.cols;
    const size_t rb = spec_row_bytes(cols);
    if (rows <= 0 || cols <= 0 || cols % 32) { err = "shape"; return false; }
    if (h.rb != rb || h.d.size() != rb * (size_t)rows || h.rowptr.size() != (size_t)rows + 1) { err = "buffer sizes"; return false; }
    if (h.rowptr[0] != 0 || h.rowptr[(size_t)rows] != h.ent.size()) { err = "rowptr ends"; return false; }
    out.assign((size_t)rows * cols, 0);
    if (exc) exc->assign((size_t)rows * cols, 0);
    for (int r = 0; r < rows; r++) {
        const u8* row = &h.d[(size_t)r * rb];
        size_t p = h.rowptr[(size_t)r];
        const size_t pe = h.rowptr[(size_t)r + 1];
        if (pe < p || pe > h.ent.size()) { err = strf("row %d: rowptr not monotonic", r); return false; }
        for (int j = 0; j < cols / 32; j++) {
            const int E = row[cols + cols / 2 + j];
            int hist[256] = {0}, n_reg = 0, n_normal = 0;
            for (int k = 0; k < 32; k++) {
                const int c = 32 * j + k;
                const int byte = row[c], nb = row[cols + c / 2], d = (c % 2 == 0) ? (nb % 16) : (nb / 16);
                u16 v;
                if (d == 15) {
                    if (p >= pe) { err = strf("row %d col %d: delta 15 without an entry", r, c); return false; }
                    const u32 en = h.ent[p++];
                    if ((int)(en / 65536) != c) { err = strf("row %d col %d: entry has column %u", r, c, en / 65536); return false; }
                    v = (u16)(en % 65536);
                    if (exc) (*exc)[(size_t)r * cols + c] = 1;
                    const int e = (v / 128) % 256;
                    if (strict_format && e >= 1 && e <= 254 && E - e >= 0 && E - e <= 14) { err = strf("row %d col %d: a regular weight (e %d, E %d) stored as an exception", r, c, e, E); return false; }
                } else {
                    const int e = E - d;
                    if (e < 1 || e > 254) { err = strf("row %d col %d: exponent field %d - %d outside 1..254", r, c, E, d); return false; }
                    v = (u16)((byte / 128) * 32768 + e * 128 + byte % 128);
                    n_reg++;
                }
                out[(size_t)r * cols + c] = v;
                const int e = (v / 128) % 256;
                if (e >= 1 && e <= 254) { hist[e]++; n_normal++; }
            }
            if (strict_format && n_normal) {          // the stored exponent must keep as many weights regular as any window could
                int best = 0, win = 0;
                for (int top = 1; top <= 254; top++) { win += hist[top]; if (top - 15 >= 1) win -= hist[top - 15]; best = std::max(best, win); }
                if (n_reg != best) { err = strf("row %d block %d: %d regular weights, a better window keeps %d", r, j, n_reg, best); return false; }
            }
        }
        if (p != pe) { err = strf("row %d: %zu entries left over", r, pe - p); return false; }
    }
    return true;
}

// fp32 emulation of one output of the mat-vec kernels (exc == null: plain BF16 kernel), single column segment
static f32 emu_row(const u16* w, const u8* exc, const f32* x, int cols) {
    const int nbt = cols / 32, nw = (nbt + 31) / 32;
    f32 tot = 0.0f;
    for (int k = 0; k < nw; k++) {
        f32 t[32];
        for (int i = 0; i < 32; i++) {
            const int j = 32 * k + i;
            f32 v = 0.0f;
            if (j < nbt) {
                f32 p[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int c = 0; c < 32; c++) {
                    const int col = 32 * j + c;
                    const f32 wf = (exc && exc[col]) ? 0.0f : bf16_to_f32(w[col]);
                    p[c & 3] = std::fma(wf, x[col], p[c & 3]);
                }
                v = (p[0] + p[1]) + (p[2] + p[3]);
            }
            t[i] = v;
        }
        for (int o = 16; o > 0; o >>= 1) {
            f32 u[32];
            for (int i = 0; i < 32; i++) u[i] = t[i] + t[i ^ o];
            memcpy(t, u, sizeof t);
        }
        tot += t[0];
    }
    if (exc) for (int c = 0; c < cols; c++) if (exc[c]) tot = std::fma(bf16_to_f32(w[c]), x[c], tot);
    return tot;
}

static int g_checks = 0;
static void verdict(bool ok, const std::string& line) {
    printf("rvb %s  %s\n", line.c_str(), ok ? "PASS" : "FAIL");
    g_checks++;
    if (!ok) fails++;
}

// pack -> independent decode == source; upload plain + packed; GPU results bit-identical to the emulation for every
// row, B and geometry (when the row is one column segment); B > 1 row b == the B = 1 result on x[b]
static void kernel_exact(const char* tag, const HostMat& M, const std::vector<int>& Bs, u64 seed, int xmode, const std::vector<gpu::MvGeom>& geoms = {},
                         bool strict_format = true) {
    const int rows = M.rows, cols = M.cols;
    const u16* w = (const u16*)M.w.data();
    gpu::P12Host h = gpu::p12_pack(M);
    std::vector<u16> dec;
    std::vector<u8> exc;
    std::string err;
    bool ok = decode_host(h, dec, &exc, err, strict_format);
    if (!ok) printf("  FAIL rvb %s: independent decode: %s\n", tag, err.c_str());
    else if (memcmp(dec.data(), w, M.w.size()) != 0) {
        ok = false;
        for (size_t i = 0; i < dec.size(); i++) if (dec[i] != w[i]) { printf("  FAIL rvb %s: weight (%zu, %zu) decodes to 0x%04x, source 0x%04x\n", tag, i / cols, i % cols, dec[i], w[i]); break; }
    }
    if (!ok) { verdict(false, strf("exact %6dx%-5d %s", rows, cols, tag)); return; }
    long long n_exc = 0, rows_exc = 0;
    for (int r = 0; r < rows; r++) { long long n = 0; for (int c = 0; c < cols; c++) n += exc[(size_t)r * cols + c]; n_exc += n; rows_exc += n > 0; }
    p12t::Up u = p12t::upload_both(M);
    if (u.plain.s != 0) { ok = false; printf("  FAIL rvb %s: plain upload has s != 0\n", tag); }
    std::vector<f32> x = make_x(4 * cols, seed, xmode);
    std::vector<f32> ep((size_t)4 * rows), ek((size_t)4 * rows);
    par_rows(rows, [&](int a, int b) {
        for (int r = a; r < b; r++)
            for (int bb = 0; bb < 4; bb++) {
                ep[(size_t)bb * rows + r] = emu_row(w + (size_t)r * cols, nullptr, x.data() + (size_t)bb * cols, cols);
                ek[(size_t)bb * rows + r] = emu_row(w + (size_t)r * cols, &exc[(size_t)r * cols], x.data() + (size_t)bb * cols, cols);
            }
    });
    gpu::dptr dx = gpu::upload_new(x);
    long long cmp = 0, bad_plain = 0, bad_pk = 0, bad_b = 0, skipped = 0;
    std::vector<f32> y1pk((size_t)4 * rows);       // B = 1 packed results on each x[b]
    for (int bb = 0; bb < 4; bb++) {
        gpu::dptr dy = nan_buf((size_t)rows);
        gpu::mv(u.pk, dx + (size_t)bb * cols * 4, dy, 1);
        std::vector<f32> y = gpu::download_vec<f32>(dy, (size_t)rows);
        gpu::release(dy);
        memcpy(&y1pk[(size_t)bb * rows], y.data(), (size_t)rows * 4);
    }
    const int nbt = cols / 32;
    for (int B : Bs) {
        const bool seg1_plain = nbt <= std::min(gpu::mv_info(MatKind::BF16, B, 1, false).max_threads, gpu::mv_info(MatKind::BF16, B, 2, false).max_threads);
        const bool seg1_pk = nbt <= std::min(gpu::mv_info_p12(B, 1, false).max_threads, gpu::mv_info_p12(B, 2, false).max_threads);
        const bool seg1_b1 = nbt <= gpu::mv_info_p12(1, 1, false).max_threads;
        for (int gi = -1; gi < (int)geoms.size(); gi++) {
            for (int which = 0; which < 2; which++) {          // 0 plain, 1 packed
                gpu::dptr dy = nan_buf((size_t)B * rows);
                const gpu::Mat& G = which ? u.pk : u.plain;
                if (gi < 0) gpu::mv(G, dx, dy, B); else gpu::mv_g(G, dx, dy, B, geoms[(size_t)gi]);
                std::vector<f32> y = gpu::download_vec<f32>(dy, (size_t)B * rows + GUARD);
                gpu::release(dy);
                if (!guard_ok(y, (size_t)B * rows)) { ok = false; printf("  FAIL rvb %s B=%d: guard overwritten (%s)\n", tag, B, which ? "packed" : "plain"); }
                if (!(which ? seg1_pk : seg1_plain)) { skipped++; continue; }
                const std::vector<f32>& e = which ? ek : ep;
                for (size_t i = 0; i < (size_t)B * rows; i++) {
                    cmp++;
                    if (!same_f(y[i], e[i])) {
                        if ((which ? bad_pk : bad_plain) < 3)
                            printf("  FAIL rvb %s B=%d%s %s row %zu b %zu: gpu %.9g (0x%08x) emulation %.9g (0x%08x)\n", tag, B,
                                   gi < 0 ? "" : strf(" R=%d RU=%d", geoms[(size_t)gi].R, geoms[(size_t)gi].RU).c_str(), which ? "packed" : "plain", i % rows, i / rows,
                                   y[i], f32_bits(y[i]), e[i], f32_bits(e[i]));
                        (which ? bad_pk : bad_plain)++;
                    }
                    if (which && seg1_b1 && !same_f(y[i], y1pk[i])) bad_b++;
                }
            }
        }
    }
    gpu::release(dx);
    gpu::mat_release(u.plain); gpu::mat_release(u.pk);
    ok = ok && !bad_plain && !bad_pk && !bad_b;
    verdict(ok, strf("exact %6dx%-5d %-34s B=%s%s: %lld exceptions in %lld rows; %lld outputs bit-identical to the fp32 emulation (plain mismatches %lld, packed %lld, B>1 vs B=1 %lld%s)",
                     rows, cols, tag, [&] { std::string s; for (size_t i = 0; i < Bs.size(); i++) s += strf("%s%d", i ? "," : "", Bs[i]); return s; }().c_str(),
                     geoms.empty() ? "" : " +geoms", n_exc, rows_exc, cmp - bad_plain - bad_pk, bad_plain, bad_pk, bad_b,
                     skipped ? strf("; %lld runs in several column segments: guard only", skipped).c_str() : ""));
}

// gaussian interior, exceptions exactly where the review brief asks: first / last row, first / last column, last block
static HostMat frame_bf16(int rows, int cols, u64 seed, int variant) {
    HostMat m = p12t::gauss_bf16(rows, cols, seed);
    u16* q = (u16*)m.w.data();
    Rng r(seed + 99);
    auto ex = [&](int k) -> u16 {             // a mix of exception kinds: +0, -0, subnormal, a normal far below the window
        switch (k % 4) { case 0: return 0x0000; case 1: return 0x8000; case 2: return p12t::mk(r.next() & 1, 0, 1 + (u32)(r.next() % 127)); default: return p12t::mk(r.next() & 1, 60, (u32)r.next()); }
    };
    auto at = [&](int rr, int c) -> u16& { return q[(size_t)rr * cols + c]; };
    if (variant == 0) {                       // the whole frame
        for (int c = 0; c < cols; c++) { at(0, c) = ex(c); at(rows - 1, c) = ex(c + 1); }
        for (int rr = 0; rr < rows; rr++) { at(rr, 0) = ex(rr + 2); at(rr, cols - 1) = ex(rr + 3); }
    } else if (variant == 1) at(rows - 1, cols - 1) = ex(3);        // one exception: last row, last column
    else if (variant == 2) at(0, 0) = ex(2);                       // one exception: first row, first column
    else if (variant == 3) { for (int rr = 0; rr < rows; rr++) for (int k = 0; k < 32; k += 1 + rr % 5) at(rr, cols - 32 + k) = ex(rr + k); }   // last block of every row
    else for (int rr = 0; rr < rows; rr++) at(rr, (rr * 37 + 5) % cols) = ex(rr);   // one per row, any column
    return m;
}

// every finite bf16 pattern through the GPU decode: x = unit vectors, y must be exactly the weight
static void onehot_patterns() {
    bool ok = true;
    long long n = 0, n_exc_total = 0;
    for (int arr = 0; arr < 3; arr++) {
        HostMat M = new_mat(MatKind::BF16, 2048, 32);
        u16* q = (u16*)M.w.data();
        for (u32 i = 0; i < 65536; i++) {
            u32 pat = arr == 1 ? (i * 40503u) & 0xFFFFu : i;
            u32 e = (pat >> 7) & 0xFF;
            if (arr == 2 && e >= 1 && e <= 254) e = (u32)std::max(1, (int)e - (int)(i % 32) % 16);     // deltas 0..15 inside one block
            if (e == 255) e = 254;                                                                   // finite only (non-finite: kernel_exact)
            q[i] = (u16)((pat & 0x807Fu) | (e << 7));
        }
        gpu::P12Host h = gpu::p12_pack(M);
        std::vector<u16> dec; std::vector<u8> exc; std::string err;
        if (!decode_host(h, dec, &exc, err) || memcmp(dec.data(), q, M.w.size()) != 0) { ok = false; printf("  FAIL rvb one-hot arrangement %d: independent decode: %s\n", arr, err.c_str()); continue; }
        for (u8 v : exc) n_exc_total += v;
        p12t::Up u = p12t::upload_both(M);
        for (int c0 = 0; c0 < 32; c0 += 4) {
            std::vector<f32> x(4 * 32, 0.0f);
            for (int b = 0; b < 4; b++) x[(size_t)b * 32 + c0 + b] = 1.0f;
            gpu::dptr dx = gpu::upload_new(x);
            for (int which = 0; which < 2; which++) {
                gpu::dptr dy = nan_buf(4 * 2048);
                gpu::mv(which ? u.pk : u.plain, dx, dy, 4);
                std::vector<f32> y = gpu::download_vec<f32>(dy, 4 * 2048);
                gpu::release(dy);
                for (int b = 0; b < 4; b++)
                    for (int r = 0; r < 2048; r++) {
                        const f32 want = bf16_to_f32(q[(size_t)r * 32 + c0 + b]), got = y[(size_t)b * 2048 + r];
                        n++;
                        const bool good = want == 0.0f ? got == 0.0f : f32_bits(got) == f32_bits(want);
                        if (!good) { if (ok) printf("  FAIL rvb one-hot arr %d %s row %d col %d: got 0x%08x, weight 0x%08x\n", arr, which ? "packed" : "plain", r, c0 + b, f32_bits(got), f32_bits(want)); ok = false; }
                    }
            }
            gpu::release(dx);
        }
        gpu::mat_release(u.plain); gpu::mat_release(u.pk);
    }
    verdict(ok, strf("one-hot: every finite bf16 pattern x 3 block contexts (%lld stored as exceptions) through plain and packed mv, B=4: %lld outputs equal the weight exactly", n_exc_total, n));
}

// wide rows (several column segments): exceptions in every segment, unit vectors on them and on their neighbours
static void onehot_wide() {
    const int rows = 5, cols = 32768;
    HostMat M = p12t::gauss_bf16(rows, cols, 4242);
    u16* q = (u16*)M.w.data();
    const int planted[] = {0, 5, 31, 32, 8191, 8192, 12345, 16383, 16384, 20000, 24575, 24576, 32736, 32767};
    int k = 0;
    for (int c : planted) {
        const int r = k % rows;
        q[(size_t)r * cols + c] = k % 3 == 0 ? (u16)0x0001 : k % 3 == 1 ? p12t::mk(1, 40, 77) : p12t::mk(0, 0, 100);   // subnormals and a far-below-window normal
        q[(size_t)((r + 2) % rows) * cols + c] = 0x8000;
        k++;
    }
    q[(size_t)4 * cols + 30000] = p12t::mk(0, 127 + 60, 3);       // one huge value: the window stays on the other 31
    gpu::P12Host h = gpu::p12_pack(M);
    std::vector<u16> dec; std::vector<u8> exc; std::string err;
    bool ok = decode_host(h, dec, &exc, err) && memcmp(dec.data(), q, M.w.size()) == 0;
    if (!ok) printf("  FAIL rvb wide: independent decode: %s\n", err.c_str());
    p12t::Up u = p12t::upload_both(M);
    std::vector<int> colsx(std::begin(planted), std::end(planted));
    for (int c : {1, 33, 8190, 16385, 30000, 29999, 32735}) colsx.push_back(c);
    while (colsx.size() % 4) colsx.push_back(777);
    long long n = 0;
    std::string segs;
    for (int B : {1, 2, 4}) {
        const int mt = gpu::mv_info_p12(B, B == 1 ? 1 : 2, false).max_threads;
        segs += strf("%sB=%d: %d", B == 1 ? "" : ", ", B, (cols / 32 + mt - 1) / mt);
        for (size_t i = 0; i + (size_t)B <= colsx.size(); i += (size_t)B) {
            std::vector<f32> x((size_t)B * cols, 0.0f);
            for (int b = 0; b < B; b++) x[(size_t)b * cols + colsx[i + (size_t)b]] = b % 2 ? -2.0f : 1.0f;       // powers of two: products exact
            gpu::dptr dx = gpu::upload_new(x);
            for (int which = 0; which < 2; which++) {
                gpu::dptr dy = nan_buf((size_t)B * rows);
                gpu::mv(which ? u.pk : u.plain, dx, dy, B);
                std::vector<f32> y = gpu::download_vec<f32>(dy, (size_t)B * rows + GUARD);
                gpu::release(dy);
                if (!guard_ok(y, (size_t)B * rows)) ok = false;
                for (int b = 0; b < B; b++)
                    for (int r = 0; r < rows; r++) {
                        const f32 want = bf16_to_f32(q[(size_t)r * cols + colsx[i + (size_t)b]]) * (b % 2 ? -2.0f : 1.0f), got = y[(size_t)b * rows + r];
                        n++;
                        const bool good = want == 0.0f ? got == 0.0f : f32_bits(got) == f32_bits(want);
                        if (!good) { if (ok) printf("  FAIL rvb wide %s B=%d row %d col %d: got %.9g (0x%08x), want %.9g (0x%08x)\n", which ? "packed" : "plain", B, r, colsx[i + (size_t)b], got, f32_bits(got), want, f32_bits(want)); ok = false; }
                    }
            }
            gpu::release(dx);
        }
    }
    gpu::mat_release(u.plain); gpu::mat_release(u.pk);
    verdict(ok, strf("one-hot wide 5x32768 (packed column segments %s): exceptions in every segment counted exactly once: %lld outputs exact", segs.c_str(), n));
}

// mat_upload packs in row chunks of ~48 MB: a last chunk with fewer rows than host threads (and every other remainder)
static void chunk_remainders() {
    const int cols = 32;
    const int chunk = (int)(((size_t)48 << 20) / gpu::p12_row_bytes(cols));
    const int maxrows = chunk + 40;
    HostMat F = p12t::gauss_bf16(maxrows, cols, 9001);
    u16* q = (u16*)F.w.data();
    for (int r = 0; r < maxrows; r++) { q[(size_t)r * cols + r % 32] = r % 3 ? 0x0000 : p12t::mk(1, 0, 5); if (r % 7 == 0) q[(size_t)r * cols + 31] = 0x8000; }
    std::vector<f32> x = make_x(cols, 31337, 1);
    gpu::dptr dx = gpu::upload_new(x);
    bool ok = true;
    std::string list;
    for (int extra : {1, 3, 15, 16, 17, 40}) {
        const int rows = chunk + extra;
        HostMat M = new_mat(MatKind::BF16, rows, cols);
        memcpy(M.w.data(), F.w.data(), M.w.size());
        gpu::linear_set_pack12(true);
        gpu::Mat P = gpu::mat_upload(M);              // died here before the fix ("internal error: ... exceptions counted")
        gpu::linear_set_pack12(false);
        if (!gpu::mat_is_p12(P)) { ok = false; printf("  FAIL rvb chunk: %d rows not packed\n", rows); }
        gpu::dptr dy = nan_buf((size_t)rows);
        gpu::mv(P, dx, dy, 1);
        std::vector<f32> y = gpu::download_vec<f32>(dy, (size_t)rows + GUARD);
        gpu::release(dy);
        if (!guard_ok(y, (size_t)rows)) ok = false;
        long long bad = 0;
        for (int r = 0; r < rows; r++) {                 // one block per row: any summation order is within 1e-6 of the double sum
            const u16* w = (const u16*)M.w.data() + (size_t)r * cols;
            double ref = 0, l1 = 0;
            for (int c = 0; c < cols; c++) { ref += (double)bf16_to_f32(w[c]) * x[(size_t)c]; l1 += std::fabs((double)bf16_to_f32(w[c]) * x[(size_t)c]); }
            if (!(std::fabs(y[(size_t)r] - ref) <= 1e-6 * l1)) { if (!bad) printf("  FAIL rvb chunk rows %d: row %d gpu %.9g ref %.9g\n", rows, r, y[(size_t)r], ref); bad++; }
        }
        if (bad) ok = false;
        list += strf("%s+%d", list.empty() ? "" : " ", extra);
        gpu::mat_release(P);
    }
    gpu::release(dx);
    verdict(ok, strf("mat_upload row chunks: %d-row chunks of a %d-column matrix with %s rows in the last chunk (fewer rows than host threads): packed, verified, mv correct", chunk, cols, list.c_str()));
}

// row-prefix views of every length class against the full matrix
static void prefix_views() {
    HostMat M = frame_bf16(1281, 3072, 77, 4);
    gpu::linear_set_pack12(true);
    gpu::Mat P = gpu::mat_upload(M);
    gpu::linear_set_pack12(false);
    std::vector<f32> x = make_x(4 * 3072, 9, 0);
    gpu::dptr dx = gpu::upload_new(x);
    bool ok = gpu::mat_is_p12(P);
    for (int B : {1, 2, 4}) {
        gpu::dptr dy = nan_buf((size_t)B * 1281);
        gpu::mv(P, dx, dy, B);
        std::vector<f32> full = gpu::download_vec<f32>(dy, (size_t)B * 1281);
        gpu::release(dy);
        for (int n : {1, 2, 3, 4, 5, 63, 64, 65, 511, 512, 513, 1279, 1280, 1281}) {
            const gpu::Mat v{P.kind, n, P.cols, P.w, P.s};
            gpu::dptr dv = nan_buf((size_t)B * n);
            gpu::mv(v, dx, dv, B);
            std::vector<f32> y = gpu::download_vec<f32>(dv, (size_t)B * n + GUARD);
            gpu::release(dv);
            if (!guard_ok(y, (size_t)B * n)) { ok = false; printf("  FAIL rvb view %d rows B=%d: guard overwritten\n", n, B); }
            for (int b = 0; b < B; b++) for (int r = 0; r < n; r++) if (!same_f(y[(size_t)b * n + r], full[(size_t)b * 1281 + r])) { if (ok) printf("  FAIL rvb view %d rows B=%d row %d\n", n, B, r); ok = false; }
        }
    }
    gpu::release(dx);
    gpu::mat_release(P);
    verdict(ok, "row-prefix views of 1..1281 rows of a packed 1281x3072 matrix (an exception in every row), B=1,2,4: bit-identical to the full result, guard intact");
}

// the fused activation of ffn: tmp must be act() of exactly the packed mv result (exceptions added before the activation)
static void fused_act() {
    bool ok = true;
    long long n = 0, exact = 0;
    double worst = 0;
    for (int B : {1, 4}) {
        HostMat W1 = p12t::stress_bf16(4096, 3072, 123, true), W2 = p12t::stress_bf16(3072, 4096, 124, true);
        gpu::linear_set_pack12(true);
        gpu::Mat P1 = gpu::mat_upload(W1), P2 = gpu::mat_upload(W2);
        gpu::linear_set_pack12(false);
        std::vector<f32> x = make_x(4 * 3072, 55, 0);
        for (auto& v : x) v *= 30.0f;
        gpu::dptr dx = gpu::upload_new(x), t1 = nan_buf((size_t)B * 4096), t2 = nan_buf((size_t)B * 4096), y1 = nan_buf((size_t)B * 3072), y2 = nan_buf((size_t)B * 3072);
        gpu::ffn(P1, P2, dx, t1, y1, B, 16.0f);
        gpu::mv(P1, dx, t2, B);
        std::vector<f32> pre = gpu::download_vec<f32>(t2, (size_t)B * 4096);
        gpu::act(t2, B * 4096, 16.0f);
        gpu::mv(P2, t2, y2, B);
        std::vector<f32> a = gpu::download_vec<f32>(t1, (size_t)B * 4096 + GUARD), b = gpu::download_vec<f32>(t2, (size_t)B * 4096);
        std::vector<f32> ya = gpu::download_vec<f32>(y1, (size_t)B * 3072 + GUARD), yb = gpu::download_vec<f32>(y2, (size_t)B * 3072);
        if (!guard_ok(a, (size_t)B * 4096) || !guard_ok(ya, (size_t)B * 3072)) ok = false;
        for (size_t i = 0; i < (size_t)B * 4096; i++) {
            n++;
            const double c = 16.0 * std::tanh((double)pre[i] / 16.0), want = pre[i] > 0 ? c * c : 0.0;
            const double e = std::fabs(a[i] - want) / std::max(1e-30, std::fabs(want));
            if (want == 0 ? a[i] != 0.0f : e > 2e-6) { if (ok) printf("  FAIL rvb fused act B=%d row %zu: tmp %.9g, act(packed mv %.9g) = %.9g\n", B, i, a[i], pre[i], want); ok = false; }
            if (want != 0) worst = std::max(worst, e);
            exact += same_f(a[i], b[i]);
        }
        if (memcmp(a.data(), b.data(), (size_t)B * 4096 * 4) == 0)                // same tmp bits -> the second mat-vec must agree bit for bit
            for (size_t i = 0; i < (size_t)B * 3072; i++) if (!same_f(ya[i], yb[i])) { if (ok) printf("  FAIL rvb ffn y B=%d row %zu\n", B, i); ok = false; }
        for (gpu::dptr p : {dx, t1, t2, y1, y2}) gpu::release(p);
        gpu::mat_release(P1); gpu::mat_release(P2);
    }
    verdict(ok, strf("ffn packed 3072->4096->3072 (stress), B=1,4: tmp = act(packed mv) (max rel err vs double act of the fp32 pre-activation %.1e; %lld of %lld bit-identical to mv + act())", worst, exact, n));
}

// ---- random single-bit corruptions, one child process each (p12_verify is host-only: no GPU in the child)
static HostMat flip_src() {
    HostMat M = p12t::stress_bf16(24, 96, 7);
    u16* q = (u16*)M.w.data();
    q[5 * 96 + 40] = 0x7F80; q[11 * 96 + 3] = 0xFFC1; q[23 * 96 + 95] = 0x0001;
    return M;
}
static std::string flip_apply(gpu::P12Host& h, u64 seed) {
    Rng r(seed * 7919 + 13);
    const int sel = (int)(seed % 8);
    if (sel <= 4) {                                   // packed row data (sign|mantissa bytes, nibbles, exponents; sometimes padding)
        const size_t used = (size_t)h.cols + h.cols / 2 + h.cols / 32;
        const size_t row = r.next() % (size_t)h.rows, off = sel == 4 ? r.next() % h.rb : (sel == 3 ? (size_t)h.cols + h.cols / 2 + r.next() % (h.cols / 32) : r.next() % used);
        const int bit = (int)(r.next() % 8);
        h.d[row * h.rb + off] ^= (u8)(1u << bit);
        return strf("row %zu byte %zu bit %d", row, off, bit);
    }
    if (sel == 5 || h.ent.empty()) { const size_t i = r.next() % h.rowptr.size(); const int bit = (int)(r.next() % 8); h.rowptr[i] ^= 1u << bit; return strf("rowptr[%zu] bit %d", i, bit); }
    const size_t i = r.next() % h.ent.size();
    const int bit = (int)(r.next() % 23);
    h.ent[i] ^= 1u << bit;
    return strf("entry %zu bit %d", i, bit);
}
int flip_child(int seed) {
    HostMat M = flip_src();
    gpu::P12Host h = gpu::p12_pack(M);
    flip_apply(h, (u64)seed);
    gpu::p12_verify(M, h);
    printf("RETURNED\n");
    return 0;
}
static void verifier_flips(int n_flips) {
    char* exe = nullptr;
    if (_get_pgmptr(&exe) != 0 || !exe || !*exe) { verdict(false, "verifier bit flips: cannot find this executable"); return; }
    HostMat M = flip_src();
    const gpu::P12Host h0 = gpu::p12_pack(M);
    int must_die = 0, benign = 0, wrong = 0;
    for (int s = 0; s < n_flips; s++) {
        gpu::P12Host h = h0;
        const std::string what = flip_apply(h, (u64)s);
        std::vector<u16> dec; std::string err;
        const bool changed = !decode_host(h, dec, nullptr, err, false) || memcmp(dec.data(), M.w.data(), M.w.size()) != 0;
        FILE* f = _popen(strf("\"\"%s\" --rvb-flip %d 2>&1\"", exe, s).c_str(), "r");
        if (!f) { wrong++; continue; }
        std::string out;
        char buf[512];
        while (fgets(buf, sizeof buf, f)) out += buf;
        const int rc = _pclose(f);
        const bool died = rc == 1 && out.find("fatal:") != std::string::npos, returned = rc == 0 && out.find("RETURNED") != std::string::npos;
        (changed ? must_die : benign)++;
        if (changed ? !died : !returned) {
            wrong++;
            while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) out.pop_back();
            printf("  FAIL rvb flip %d (%s): the independent decoder says %s, p12_verify %s (exit %d): %s\n", s, what.c_str(), changed ? "CHANGED" : "unchanged", died ? "died" : "returned", rc, out.c_str());
        }
    }
    verdict(wrong == 0, strf("verifier: %d random single-bit flips of a packed 24x96 matrix (row data, block exponents, rowptr, entries): %d change the decoded matrix and all die, %d are benign (padding / ignored bytes) and all pass",
                             n_flips, must_die, benign));
}

void run_all(bool real) {
    Timer t;
    printf("\n---- review of the packed-12 format and kernel (rvb): independent decoder, bit-exact fp32 emulation, one-hot, bit flips\n");
    gpu::linear_tune.p12_min_weights = 0;
    gpu::linear_tune.p12_max_exc = 1.0;
    const std::vector<int> B1234 = {1, 2, 3, 4}, B14 = {1, 4};
    const std::vector<gpu::MvGeom> geoms = {{1, 1}, {2, 2}, {3, 1}, {3, 2}, {4, 1}, {5, 2}, {8, 2}, {16, 1}, {64, 2}, {1000, 2}};
    onehot_patterns();
    onehot_wide();
    struct Sh { int rows, cols; };
    u64 seed = 9000;
    for (const Sh s : {Sh{1, 32}, Sh{2, 32}, Sh{3, 64}, Sh{5, 96}, Sh{37, 96}, Sh{33, 1024}, Sh{65, 1056}, Sh{259, 3072}, Sh{1281, 3072}, Sh{130, 4128}})
        for (int variant = 0; variant < 5; variant++) {
            static const char* vn[] = {"frame (rows/cols 0 and last)", "single exception at (last, last)", "single exception at (0, 0)", "last block of every row", "one per row"};
            kernel_exact(vn[variant], frame_bf16(s.rows, s.cols, seed, variant), B1234, seed + 1, variant & 1, variant == 0 ? geoms : std::vector<gpu::MvGeom>{{3, 2}, {4, 1}});
            seed += 2;
        }
    kernel_exact("stress", p12t::stress_bf16(546, 3072, 4711), B1234, 4712, 0, geoms);
    kernel_exact("stress cols 96", p12t::stress_bf16(385, 96, 4713), B1234, 4714, 1, geoms);
    kernel_exact("non-finite weights", p12t::nonfinite_bf16(301, 3072, 4715), B1234, 4716, 1, {{3, 2}});
    kernel_exact("bf16 edge matrix", edge_bf16(547, 3072, 4717), B1234, 4718, 1, {{3, 2}});
    kernel_exact("rand 16 binades", rand_bf16(300, 256, 4719), B1234, 4720, 0, {{3, 2}});
    kernel_exact("x = 0", p12t::stress_bf16(100, 3072, 4721), B14, 4722, 2);
    kernel_exact("nano wqkvg (stress)", p12t::stress_bf16(18432, 3072, 4723), B14, 4724, 0);
    kernel_exact("nano gate|down (gauss)", p12t::gauss_bf16(1280, 3072, 4725), B1234, 4726, 0);
    kernel_exact("nano wo (stress)", p12t::stress_bf16(3072, 1536, 4727), B14, 4728, 0);
    kernel_exact("nano up_proj (stress)", p12t::stress_bf16(3072, 768, 4729), B14, 4730, 0);
    kernel_exact("wide: several segments", p12t::stress_bf16(9, 32768, 4731), B1234, 4732, 0, {{3, 2}});
    chunk_remainders();
    prefix_views();
    fused_act();
    verifier_flips(96);
    if (real) {
        Checkpoint ck = Checkpoint::open(p12t::ckpt_dir());
        const ModelConfig& c = ck.cfg;
        int bg = -1, bm = -1;
        for (int b = 0; b < c.n_blocks; b++) {
            if (c.blocks[(size_t)b].mixer == 'M') bg = b;                         // the LAST GDP block (p12t tests the first)
            if (c.blocks[(size_t)b].ffn == 'E') bm = b;                           // the last MoE block
        }
        if (bg >= 0) {
            BlockHost hb = load_block(ck, bg);
            kernel_exact(strf("real blk%d gdp wqkvg", bg).c_str(), hb.gdp.wqkvg, B14, 1, 0);
            kernel_exact(strf("real blk%d gdp wo", bg).c_str(), hb.gdp.wo, B14, 2, 0);
            kernel_exact(strf("real blk%d gdp wdb", bg).c_str(), hb.gdp.wdb, B14, 3, 0);
        }
        if (bm >= 0) {
            BlockHost hb = load_block(ck, bm);
            kernel_exact(strf("real blk%d gate|down", bm).c_str(), hb.moe.gate_down, B14, 4, 0);
            if (hb.moe.up.kind == MatKind::BF16) kernel_exact(strf("real blk%d up_proj", bm).c_str(), hb.moe.up, B14, 5, 0);
        }
        {
            HeadHost hh = load_head(ck);
            const int n = 20000, r0 = 121072;                                     // the middle of the vocabulary (p12t: both ends)
            HostMat S = new_mat(MatKind::BF16, n, hh.out.cols);
            memcpy(S.w.data(), hh.out.w.data() + (size_t)r0 * hh.out.cols * 2, S.w.size());
            kernel_exact(strf("real unembedding rows %d..%d", r0, r0 + n - 1).c_str(), S, B14, 6, 0);
        }
    }
    gpu::linear_tune.p12_min_weights = -1;
    gpu::linear_tune.p12_max_exc = 1.0 / 64;
    printf("rvb: %d checks, %.1f s\n", g_checks, t.sec());
}

// ---- re-measurement: plain and packed copies of the SAME matrix, interleaved passes (A B A B A B), stream-cold
struct AB { double p, k; };
static AB bench_ab(const char* tag, const HostMat& M, int B, int reps, bool big) {
    const size_t wb = M.w.size();
    AB r{0, 0};
    gpu::linear_set_pack12(true);
    gpu::Mat probe = gpu::mat_upload(M);
    const size_t pkb = gpu::mat_vram_bytes(probe);
    const bool is_pk = gpu::mat_is_p12(probe);
    gpu::linear_set_pack12(false);
    const int n = big ? 1 : n_copies(wb), np = big ? 1 : n_copies(pkb);
    if (!vram_ok(wb * n + pkb * np, tag)) { gpu::mat_release(probe); return r; }
    std::vector<gpu::Mat> G, K;
    for (int i = 0; i < n; i++) G.push_back(gpu::mat_upload(M));
    K.push_back(probe);
    gpu::linear_set_pack12(true);
    for (int i = 1; i < np; i++) K.push_back(gpu::mat_upload(M));
    gpu::linear_set_pack12(false);
    std::vector<f32> x = make_x(4 * M.cols, 1, 0);
    gpu::dptr dx = gpu::upload_new(x), dy = gpu::alloc_n<f32>((size_t)4 * M.rows);
    gpu::mv(G[0], dx, dy, B); gpu::mv(K[0], dx, dy, B); gpu::sync();
    double tp[3], tk[3];
    for (int pass = 0; pass < 3; pass++) {
        tp[pass] = stream_time(big ? 4 : n, reps, [&](int c) { gpu::mv(G[big ? 0 : (size_t)c], dx, dy, B); }).us;
        tk[pass] = stream_time(big ? 4 : np, reps, [&](int c) { gpu::mv(K[big ? 0 : (size_t)c], dx, dy, B); }).us;
    }
    r.p = median({tp[0], tp[1], tp[2]}); r.k = median({tk[0], tk[1], tk[2]});
    const gpu::MvGeom gp = gpu::mv_geom(MatKind::BF16, M.rows, M.cols, B), gk = gpu::mv_geom_p12(M.rows, M.cols, B);
    printf("RVB BENCH %6dx%-5d B=%d %-22s | BF16 %8.2f %8.2f %8.2f us (R=%d) | packed%s %8.2f %8.2f %8.2f us (R=%d) | median %+6.1f %% | %6.1f -> %6.1f GB/s of BF16 bytes | VRAM %.2f -> %.2f MB | copies %d/%d\n",
           M.rows, M.cols, B, tag, tp[0], tp[1], tp[2], gp.R, is_pk ? "" : " (NOT PACKED)", tk[0], tk[1], tk[2], gk.R, 100.0 * (r.k / r.p - 1), wb / r.p * 1e-3, wb / r.k * 1e-3,
           gpu::mat_vram_bytes(G[0]) / 1e6, pkb / 1e6, n, np);
    gpu::release(dx); gpu::release(dy);
    for (auto& g : G) gpu::mat_release(g);
    for (auto& g : K) gpu::mat_release(g);
    return r;
}
void bench(int reps, bool real) {
    gpu::linear_tune.p12_min_weights = 0;
    printf("\n---- rvb re-measurement (%s weights), stream-cold, interleaved passes; VRAM free %.2f GB\n", real ? "REAL checkpoint" : "gaussian", gpu::mem_free() / 1e9);
    struct Item { std::string tag; HostMat M; double per_token; bool big; };
    std::vector<Item> items;
    if (real) {
        Checkpoint ck = Checkpoint::open(p12t::ckpt_dir());
        const ModelConfig& c = ck.cfg;
        int bg = -1, bm = -1;
        for (int b = 0; b < c.n_blocks; b++) {
            if (bg < 0 && c.blocks[(size_t)b].mixer == 'M' && b >= c.n_blocks / 2) bg = b;
            if (bm < 0 && c.blocks[(size_t)b].ffn == 'E' && b >= c.n_blocks / 2) bm = b;
        }
        BlockHost hg = load_block(ck, bg), hm = load_block(ck, bm);
        items.push_back({strf("real blk%d wqkvg", bg), std::move(hg.gdp.wqkvg), 32, false});
        items.push_back({strf("real blk%d wdb", bg), std::move(hg.gdp.wdb), 32, false});
        items.push_back({strf("real blk%d wo", bg), std::move(hg.gdp.wo), 32, false});
        items.push_back({strf("real blk%d gate|down", bm), std::move(hm.moe.gate_down), 28, false});
        items.push_back({strf("real blk%d up_proj", bm), std::move(hm.moe.up), 28, false});
        HeadHost hh = load_head(ck);
        items.push_back({"real unembedding", std::move(hh.out), 1, true});
    } else {
        items.push_back({"gdp wqkvg", p12t::gauss_bf16(18432, 3072, 31), 32, false});
        items.push_back({"gdp wdb", p12t::gauss_bf16(96, 3072, 32), 32, false});
        items.push_back({"gdp wo", p12t::gauss_bf16(3072, 1536, 33), 32, false});
        items.push_back({"gate|down", p12t::gauss_bf16(1280, 3072, 34), 28, false});
        items.push_back({"up_proj", p12t::gauss_bf16(3072, 768, 35), 28, false});
        items.push_back({"unembedding", p12t::gauss_bf16(262144, 3072, 36), 1, true});
    }
    for (int B : {1, 4}) {
        double tp = 0, pol = 0, all = 0;
        for (const Item& it : items) {
            const AB t = bench_ab(it.tag.c_str(), it.M, B, it.big ? reps / 3 + 3 : reps, it.big);
            tp += it.per_token * t.p;
            all += it.per_token * t.k;
            pol += it.per_token * ((long long)it.M.rows * it.M.cols >= gpu::kP12MinWeights ? t.k : t.p);
        }
        printf("RVB PER TOKEN B=%d: BF16 %.3f ms -> default policy %.3f ms (%+.1f %%, saving %.3f ms); packed everywhere %.3f ms\n", B, tp / 1e3, pol / 1e3, 100 * (pol / tp - 1), (tp - pol) / 1e3, all / 1e3);
    }
    gpu::linear_tune.p12_min_weights = -1;
}

} // namespace rvb

// =====================================================================================================================
// SECOND REVIEW of the packed-12 work (namespace rv2), after the machine freeze. What rvb does not cover:
//   device readback   what is actually IN THE VRAM after mat_upload (the chunked path, not the host API p12_pack):
//                     the row data and the exception table are downloaded and decoded by a third decoder written
//                     from the format text; every weight must equal the source bits. Then every output row of the
//                     plain and of the packed kernel (B = 1 and 4) must be bit-identical to rvb::emu_row, with the
//                     exception map taken from the DEVICE table. Run on multi-chunk matrices and on the WHOLE real
//                     unembedding (262144 rows, 25 upload chunks, row offsets beyond 2^30 bytes).
//   ffn, wide W1      the fused activation together with column segments (exceptions added by the first segment,
//                     the activation applied by the last one)
//   fallback          the exception limit reached in a LATER upload chunk: plain upload, nothing leaked
//   address reuse     a plain matrix allocated where a packed one was released (stale registry entries would die)
//   pack OFF          device bytes of BF16 / FP8 uploads are the host bytes, s as before; FP8 unaffected by pack ON
// =====================================================================================================================
namespace rv2 {

static int g_checks = 0;
static void verdict(bool ok, const std::string& line) {
    printf("rv2 %s  %s\n", line.c_str(), ok ? "PASS" : "FAIL");
    g_checks++;
    if (!ok) fails++;
}
static bool same_f(f32 a, f32 b) { return f32_bits(a) == f32_bits(b) || (a != a && b != b); }

// Downloads a packed matrix from the device and decodes it against the source. On success rp / ent hold the device
// exception table. Third decoder (bf16 field arithmetic; shares nothing with linear.cpp, p12t or rvb).
static bool readback(const HostMat& M, const gpu::Mat& P, std::vector<u32>& rp, std::vector<u32>& ent, std::string& err) {
    const int rows = M.rows, cols = M.cols, nblk = cols / 32;
    const size_t rb = ((size_t)cols + (size_t)cols / 2 + (size_t)nblk + 15) / 16 * 16;
    if (P.kind != MatKind::BF16 || P.rows != rows || P.cols != cols || !P.s) { err = "not a packed Mat of this shape"; return false; }
    rp = gpu::download_vec<u32>(P.s, (size_t)rows + 1);
    if (rp[0] != 0) { err = strf("rowptr[0] = %u", rp[0]); return false; }
    for (int r = 0; r < rows; r++) if (rp[(size_t)r + 1] < rp[(size_t)r] || rp[(size_t)r + 1] - rp[(size_t)r] > (u32)cols) { err = strf("rowptr not monotonic / too long at row %d", r); return false; }
    const size_t ne = rp[(size_t)rows];
    const size_t want_bytes = (size_t)rows * rb + 64 + 4 * ((size_t)rows + 1 + ne) + 64;
    if (gpu::mat_vram_bytes(P) != want_bytes) { err = strf("mat_vram_bytes %zu, the layout with %zu exceptions needs %zu", gpu::mat_vram_bytes(P), ne, want_bytes); return false; }
    ent = ne ? gpu::download_vec<u32>(P.s + 4 * ((size_t)rows + 1), ne) : std::vector<u32>();
    const u16* w = (const u16*)M.w.data();
    const int step = std::max(1, (int)(((size_t)32 << 20) / rb));
    std::vector<u8> buf((size_t)step * rb);
    std::atomic<int> bad_row{-1};
    std::string msgs[8];
    std::atomic<int> nmsg{0};
    for (int r0 = 0; r0 < rows && bad_row.load() < 0; r0 += step) {
        const int n = std::min(step, rows - r0);
        gpu::download(buf.data(), P.w + (size_t)r0 * rb, (size_t)n * rb);
        par_rows(n, [&](int a, int b) {
            for (int i = a; i < b; i++) {
                const int r = r0 + i;
                const u8* row = &buf[(size_t)i * rb];
                size_t p = rp[(size_t)r];
                const size_t pe = rp[(size_t)r + 1];
                std::string e;
                for (int c = 0; c < cols && e.empty(); c++) {
                    const unsigned m = row[c], nbyte = row[cols + c / 2], d = (c & 1) ? nbyte >> 4 : nbyte & 15u, E = row[cols + cols / 2 + c / 32];
                    unsigned v;
                    if (d == 15) {
                        if (p >= pe) { e = strf("row %d col %d: delta 15, exception list exhausted", r, c); break; }
                        const u32 en = ent[p++];
                        if ((en >> 16) != (u32)c) { e = strf("row %d col %d: entry for column %u", r, c, en >> 16); break; }
                        v = en & 0xFFFFu;
                    } else {
                        if (E < d + 1 || E - d > 254) { e = strf("row %d col %d: exponent field %u - %u outside 1..254", r, c, E, d); break; }
                        v = ((m >> 7) << 15) | ((E - d) << 7) | (m & 127u);
                    }
                    if (v != w[(size_t)r * cols + c]) e = strf("row %d col %d: device decodes to 0x%04x, source 0x%04x", r, c, v, w[(size_t)r * cols + c]);
                }
                if (e.empty() && p != pe) e = strf("row %d: %zu exception entries left over", r, pe - p);
                for (size_t k = (size_t)cols + cols / 2 + nblk; k < rb && e.empty(); k++) if (row[k]) e = strf("row %d: padding byte %zu is 0x%02x", r, k, row[k]);
                if (!e.empty()) { const int k = nmsg.fetch_add(1); if (k < 8) msgs[k] = e; bad_row.store(r); }
            }
        });
    }
    if (bad_row.load() >= 0) { err = msgs[0]; return false; }
    return true;
}

// plain + packed upload through mat_upload, device readback, then all rows of both kernels against the emulation
static void full_exact(const char* tag, const HostMat& M, u64 seed, double max_exc) {
    const int rows = M.rows, cols = M.cols;
    const size_t need = M.w.size() + (size_t)rows * gpu::p12_row_bytes(cols) + ((size_t)64 << 20);
    if (gpu::mem_free() < need + ((size_t)1 << 30)) { printf("rv2 device %6dx%-5d %s: SKIPPED (needs %.2f GB of VRAM + 1 GB left free, %.2f GB free) -- NOT VALIDATED\n", rows, cols, tag, need / 1e9, gpu::mem_free() / 1e9); return; }
    const double old_exc = gpu::linear_tune.p12_max_exc;
    const long long old_min = gpu::linear_tune.p12_min_weights;
    gpu::linear_tune.p12_max_exc = max_exc;
    gpu::linear_tune.p12_min_weights = 0;
    const gpu::P12Stats s0 = gpu::p12_stats();
    Timer tu;
    p12t::Up u = p12t::upload_both(M);
    const double t_up = tu.sec();
    const gpu::P12Stats s1 = gpu::p12_stats();
    gpu::linear_tune.p12_max_exc = old_exc;
    gpu::linear_tune.p12_min_weights = old_min;
    bool ok = gpu::mat_is_p12(u.pk) && !gpu::mat_is_p12(u.plain) && u.plain.s == 0;
    std::vector<u32> rp, ent;
    std::string err;
    Timer tr;
    if (ok && !readback(M, u.pk, rp, ent, err)) { ok = false; printf("  FAIL rv2 %s: device readback: %s\n", tag, err.c_str()); }
    const double t_rb = tr.sec();
    if (ok && (long long)ent.size() != s1.exceptions - s0.exceptions) { ok = false; printf("  FAIL rv2 %s: %zu entries on the device, p12_stats counted %lld\n", tag, ent.size(), s1.exceptions - s0.exceptions); }
    {   // the plain upload must be the host bytes
        const size_t nchk = std::min<size_t>(M.w.size(), (size_t)8 << 20);
        std::vector<u8> a = gpu::download_vec<u8>(u.plain.w, nchk), b = gpu::download_vec<u8>(u.plain.w + (M.w.size() - nchk), nchk);
        if (memcmp(a.data(), M.w.data(), nchk) != 0 || memcmp(b.data(), M.w.data() + (M.w.size() - nchk), nchk) != 0) { ok = false; printf("  FAIL rv2 %s: plain device bytes differ from the host bytes\n", tag); }
    }
    long long cmp = 0, bad_p = 0, bad_k = 0, rows_exc = 0;
    if (ok) {
        const u16* w = (const u16*)M.w.data();
        std::vector<f32> x = make_x(4 * cols, seed, 0);
        std::vector<f32> ep((size_t)4 * rows), ek((size_t)4 * rows);
        std::atomic<long long> nx{0};
        par_rows(rows, [&](int a, int b) {
            std::vector<u8> exc((size_t)cols);
            for (int r = a; r < b; r++) {
                const bool has = rp[(size_t)r + 1] > rp[(size_t)r];
                if (has) { std::fill(exc.begin(), exc.end(), 0); for (u32 p = rp[(size_t)r]; p < rp[(size_t)r + 1]; p++) exc[ent[p] >> 16] = 1; nx++; }
                for (int bb = 0; bb < 4; bb++) {
                    const f32 e0 = rvb::emu_row(w + (size_t)r * cols, nullptr, x.data() + (size_t)bb * cols, cols);
                    ep[(size_t)bb * rows + r] = e0;
                    ek[(size_t)bb * rows + r] = has ? rvb::emu_row(w + (size_t)r * cols, exc.data(), x.data() + (size_t)bb * cols, cols) : e0;
                }
            }
        });
        rows_exc = nx.load();
        gpu::dptr dx = gpu::upload_new(x);
        for (int B : {1, 4})
            for (int which = 0; which < 2; which++) {
                gpu::dptr dy = nan_buf((size_t)B * rows);
                gpu::mv(which ? u.pk : u.plain, dx, dy, B);
                std::vector<f32> y = gpu::download_vec<f32>(dy, (size_t)B * rows + GUARD);
                gpu::release(dy);
                if (!guard_ok(y, (size_t)B * rows)) { ok = false; printf("  FAIL rv2 %s B=%d: guard overwritten\n", tag, B); }
                const std::vector<f32>& e = which ? ek : ep;
                for (size_t i = 0; i < (size_t)B * rows; i++) {
                    cmp++;
                    if (!same_f(y[i], e[i])) {
                        if ((which ? bad_k : bad_p) < 3) printf("  FAIL rv2 %s B=%d %s row %zu b %zu: gpu %.9g (0x%08x) emulation %.9g (0x%08x)\n", tag, B, which ? "packed" : "plain", i % rows, i / rows, y[i], f32_bits(y[i]), e[i], f32_bits(e[i]));
                        (which ? bad_k : bad_p)++;
                    }
                }
            }
        gpu::release(dx);
    }
    const size_t vb = gpu::mat_vram_bytes(u.pk);
    gpu::mat_release(u.plain); gpu::mat_release(u.pk);
    ok = ok && !bad_p && !bad_k;
    verdict(ok, strf("device %6dx%-5d %-28s: all %lld weights read back from the VRAM decode to the source bits (%zu exceptions, %lld rows with one; %.2f MB); "
                     "%lld outputs (plain + packed, B=1,4) bit-identical to the emulation (mismatches plain %lld, packed %lld) [upload both %.2f s, readback %.2f s]",
                     rows, cols, tag, (long long)rows * cols, ent.size(), rows_exc, vb / 1e6, cmp - bad_p - bad_k, bad_p, bad_k, t_up, t_rb));
}

// ffn with a W1 so wide that the row is split in column segments: exceptions by the first segment, activation by the last
static void ffn_wide() {
    const int in = 32768, hid = 64, out = 96;
    HostMat W1 = p12t::stress_bf16(hid, in, 801, true), W2 = p12t::stress_bf16(out, hid, 802, true);
    u16* q = (u16*)W1.w.data();
    const int planted[] = {0, 31, 8191, 8192, 16383, 16384, 24575, 24576, 32736, 32767, 5000, 20000};
    for (size_t k = 0; k < sizeof planted / sizeof planted[0]; k++)
        for (int r = 0; r < hid; r++) q[(size_t)r * in + planted[k]] = p12t::mk((r % 5 == 4) ? 1u : 0u, (u32)(127 - 30 - (r % 3)), (u32)(1 + r));   // far below the block's window
    const gpu::P12Host h1 = gpu::p12_pack(W1);
    long long planted_exc = 0;
    for (u32 en : h1.ent) for (int c : planted) planted_exc += (int)(en >> 16) == c;
    gpu::linear_tune.p12_min_weights = 0;
    gpu::linear_tune.p12_max_exc = 1.0;
    p12t::Up u1 = p12t::upload_both(W1), u2 = p12t::upload_both(W2);
    gpu::linear_tune.p12_max_exc = 1.0 / 64;
    gpu::linear_tune.p12_min_weights = -1;
    bool ok = true;
    double worst = 0, worst_hot = 0;
    long long n_hot = 0;
    std::string segs;
    const u16* w1 = (const u16*)W1.w.data();
    for (int B : {1, 2, 4}) {
        const int tmax = std::min(gpu::mv_info_p12(B, B == 1 ? 1 : 2, false).max_threads, gpu::mv_info_p12(B, B == 1 ? 1 : 2, true).max_threads);
        segs += strf("%sB=%d: %d", B == 1 ? "" : ", ", B, (in / 32 + tmax - 1) / tmax);
        {   // random x: tmp against act(double reference), y against the double reference of W2 * (the GPU's tmp)
            std::vector<f32> x = make_x(4 * in, 900 + B, 0);
            for (auto& v : x) v *= 8.0f;
            gpu::dptr dx = gpu::upload_new(x), t1 = nan_buf((size_t)B * hid), y1 = nan_buf((size_t)B * out);
            gpu::ffn(u1.pk, u2.pk, dx, t1, y1, B, 16.0f);
            std::vector<f32> tp = gpu::download_vec<f32>(t1, (size_t)B * hid + GUARD), yp = gpu::download_vec<f32>(y1, (size_t)B * out + GUARD);
            if (!guard_ok(tp, (size_t)B * hid) || !guard_ok(yp, (size_t)B * out)) { ok = false; printf("  FAIL rv2 ffn wide B=%d: guard overwritten\n", B); }
            std::vector<double> r1, l1, r2, l2;
            mv_ref(W1, x.data(), B, r1, l1);
            mv_ref(W2, tp.data(), B, r2, l2);
            for (size_t i = 0; i < (size_t)B * hid; i++) {
                const double pre = r1[i], c = 16.0 * std::tanh(pre / 16.0), a = pre > 0 ? c * c : 0.0, dp = TOL * l1[i];
                const double allow = 2.0 * (std::fabs(c) + dp) * dp + 1e-5 * a + 1e-30, e = std::fabs(tp[i] - a) / allow;
                worst = std::max(worst, e * TOL);
                if (!(e <= 1.0)) { if (ok) printf("  FAIL rv2 ffn wide B=%d tmp %zu: %.9g, reference %.9g\n", B, i, tp[i], a); ok = false; }
            }
            for (size_t i = 0; i < (size_t)B * out; i++) {
                const double e = p12t::out_err(yp[i], r2[i], l2[i], 3e-45 * hid);
                worst = std::max(worst, e);
                if (!(e <= TOL)) { if (ok) printf("  FAIL rv2 ffn wide B=%d y %zu: %.9g, reference %.9g\n", B, i, yp[i], r2[i]); ok = false; }
            }
            for (gpu::dptr p : {dx, t1, y1}) gpu::release(p);
        }
        // unit vectors on the planted columns (one per batch row): tmp must be act(that weight): an exception applied
        // twice gives act(2w) = 4x, not at all gives 0
        const size_t np = sizeof planted / sizeof planted[0];
        for (size_t i = 0; i + (size_t)B <= np; i += (size_t)B) {
            std::vector<f32> x((size_t)B * in, 0.0f);
            for (int b = 0; b < B; b++) x[(size_t)b * in + planted[i + (size_t)b]] = 1.0f;
            gpu::dptr dx = gpu::upload_new(x), t1 = nan_buf((size_t)B * hid), y1 = nan_buf((size_t)B * out);
            gpu::ffn(u1.pk, u2.pk, dx, t1, y1, B, 16.0f);
            std::vector<f32> tp = gpu::download_vec<f32>(t1, (size_t)B * hid);
            for (int b = 0; b < B; b++)
                for (int r = 0; r < hid; r++) {
                    const double wv = bf16_to_f32(w1[(size_t)r * in + planted[i + (size_t)b]]), c = 16.0 * std::tanh(wv / 16.0), a = wv > 0 ? c * c : 0.0;
                    const f32 got = tp[(size_t)b * hid + r];
                    n_hot++;
                    const double e = a == 0 ? (got == 0.0f ? 0.0 : 1.0) : std::fabs(got - a) / a;
                    worst_hot = std::max(worst_hot, e);
                    if (!(e <= 1e-5)) { if (ok) printf("  FAIL rv2 ffn wide one-hot B=%d row %d col %d: tmp %.9g, act(weight) %.9g\n", B, r, planted[i + (size_t)b], got, a); ok = false; }
                }
            for (gpu::dptr p : {dx, t1, y1}) gpu::release(p);
        }
    }
    for (gpu::Mat* m : {&u1.plain, &u1.pk, &u2.plain, &u2.pk}) gpu::mat_release(*m);
    verdict(ok, strf("ffn packed %d->%d->%d, W1 in column segments (%s), B=1,2,4: tmp and y within tolerance of the double reference (max %.2e); "
                     "%lld one-hot outputs on %lld planted exceptions = act(weight) (max rel %.1e)", in, hid, out, segs.c_str(), worst, n_hot, planted_exc, worst_hot));
}

// the exception limit is reached only in the SECOND upload chunk: the packed allocation must be given back and the
// matrix uploaded plain, with the plain kernel's exact results
static void fallback_midway() {
    const int cols = 3072;
    const int chunk = (int)(((size_t)48 << 20) / gpu::p12_row_bytes(cols));
    const int rows = chunk + 400;
    HostMat M = p12t::gauss_bf16(rows, cols, 811);
    memset(M.w.data() + (size_t)chunk * cols * 2, 0, (size_t)400 * cols * 2);        // 1.2 M zeros (exceptions) > rows*cols/64
    gpu::linear_set_pack12(false);
    gpu::Mat ref = gpu::mat_upload(M);
    gpu::sync();
    const size_t f0 = gpu::mem_free();
    const gpu::P12Stats s0 = gpu::p12_stats();
    gpu::linear_tune.p12_min_weights = 0;
    gpu::linear_set_pack12(true);
    gpu::Mat g = gpu::mat_upload(M);
    gpu::linear_set_pack12(false);
    gpu::linear_tune.p12_min_weights = -1;
    const gpu::P12Stats s1 = gpu::p12_stats();
    bool ok = !gpu::mat_is_p12(g) && g.s == 0 && s1.fallbacks == s0.fallbacks + 1 && s1.mats == s0.mats;
    if (!ok) printf("  FAIL rv2 fallback: packed %d, s 0x%llx, fallbacks %lld -> %lld, mats %lld -> %lld\n", (int)gpu::mat_is_p12(g), g.s, s0.fallbacks, s1.fallbacks, s0.mats, s1.mats);
    std::vector<u8> dev = gpu::download_vec<u8>(g.w, M.w.size());
    if (memcmp(dev.data(), M.w.data(), M.w.size()) != 0) { ok = false; printf("  FAIL rv2 fallback: device bytes differ from the host bytes\n"); }
    std::vector<f32> x = make_x(4 * cols, 812, 0);
    gpu::dptr dx = gpu::upload_new(x), ya = nan_buf((size_t)4 * rows), yb = nan_buf((size_t)4 * rows);
    gpu::mv(ref, dx, ya, 4); gpu::mv(g, dx, yb, 4);
    std::vector<f32> a = gpu::download_vec<f32>(ya, (size_t)4 * rows), b = gpu::download_vec<f32>(yb, (size_t)4 * rows);
    if (memcmp(a.data(), b.data(), a.size() * 4) != 0) { ok = false; printf("  FAIL rv2 fallback: results differ from the plain upload\n"); }
    for (gpu::dptr p : {dx, ya, yb}) gpu::release(p);
    const size_t plain_bytes = gpu::mat_vram_bytes(g);
    gpu::mat_release(g);
    gpu::sync();
    const size_t f1 = gpu::mem_free();
    const long long leak = (long long)f0 - (long long)f1;
    if (leak > (long long)(8 << 20)) { ok = false; printf("  FAIL rv2 fallback: %.1f MB of VRAM not returned\n", leak / 1048576.0); }
    gpu::mat_release(ref);
    verdict(ok, strf("fallback in the 2nd upload chunk (%d + 400 rows x %d, 400 zero rows): uploaded plain (%.1f MB), device bytes = host bytes, results = plain upload, VRAM free before / after release %.1f / %.1f MB",
                     chunk, cols, plain_bytes / 1e6, f0 / 1048576.0, f1 / 1048576.0));
}

// plain matrices allocated right after a packed one of the same allocation size was released
static void reuse_after_release() {
    HostMat A = p12t::stress_bf16(300, 3072, 821);                 // packed: 300 * 4704 + 64 = 1,411,264 bytes
    HostMat Bm = rand_bf16(441, 1600, 822);                        // plain : 441 * 1600 * 2 + 64 = 1,411,264 bytes
    std::vector<f32> x = make_x(4 * 1600, 823, 0);
    gpu::dptr dx = gpu::upload_new(x);
    gpu::linear_set_pack12(false);
    gpu::Mat R = gpu::mat_upload(Bm);
    gpu::dptr yr = nan_buf(4 * 441);
    gpu::mv(R, dx, yr, 4);
    const std::vector<f32> want = gpu::download_vec<f32>(yr, 4 * 441);
    gpu::release(yr);
    bool ok = true;
    int hits = 0;
    gpu::linear_tune.p12_min_weights = 0;
    gpu::linear_tune.p12_max_exc = 1.0;
    for (int it = 0; it < 12; it++) {
        gpu::linear_set_pack12(true);
        gpu::Mat P = gpu::mat_upload(A);
        gpu::linear_set_pack12(false);
        if (!gpu::mat_is_p12(P)) ok = false;
        const gpu::dptr pw = P.w, ps = P.s;
        gpu::mat_release(P);
        gpu::Mat Q = gpu::mat_upload(Bm);                          // plain; often lands on the address just released
        hits += Q.w == pw || Q.w == ps;
        if (gpu::mat_is_p12(Q) || Q.s != 0) ok = false;
        gpu::dptr y = nan_buf(4 * 441), y2 = nan_buf(4 * 433);
        gpu::mv(Q, dx, y, 4);
        const gpu::Mat tail{MatKind::BF16, 433, 1600, Q.w + (size_t)8 * 1600 * 2, 0};    // a row-suffix view of a PLAIN matrix (valid before p12 too)
        gpu::mv(tail, dx, y2, 4);
        std::vector<f32> got = gpu::download_vec<f32>(y, 4 * 441), got2 = gpu::download_vec<f32>(y2, 4 * 433);
        if (memcmp(got.data(), want.data(), got.size() * 4) != 0) { ok = false; printf("  FAIL rv2 reuse: iteration %d: plain result differs\n", it); }
        for (int b = 0; b < 4; b++) if (memcmp(&got2[(size_t)b * 433], &want[(size_t)b * 441 + 8], 433 * 4) != 0) { ok = false; printf("  FAIL rv2 reuse: iteration %d: row-suffix view of the plain matrix differs\n", it); break; }
        gpu::release(y); gpu::release(y2);
        gpu::mat_release(Q);
    }
    gpu::linear_tune.p12_min_weights = -1;
    gpu::linear_tune.p12_max_exc = 1.0 / 64;
    gpu::mat_release(R);
    gpu::release(dx);
    verdict(ok, strf("12 x (packed upload, release, plain upload of the same allocation size): the plain matrix and a row-suffix view of it work, results identical (%d of 12 landed on a just-released packed address)", hits));
}

// pack OFF: device bytes are the host bytes (BF16 and FP8), s as documented; pack ON leaves FP8 and sub-threshold BF16 alone;
// x at an offset of 4 floats inside its buffer gives the identical packed result
static void off_identity() {
    bool ok = true;
    HostMat Bf = p12t::stress_bf16(200, 3072, 831), F8 = rand_fp8(200, 3072, 832), Small = p12t::stress_bf16(96, 3072, 833);
    for (int on = 0; on < 2; on++) {
        gpu::linear_set_pack12(on != 0);                 // default threshold: 200x3072 and 96x3072 are below 2^20 weights
        gpu::Mat a = gpu::mat_upload(Bf), f = gpu::mat_upload(F8), s = gpu::mat_upload(Small);
        gpu::linear_set_pack12(false);
        for (const gpu::Mat* m : {&a, &s}) if (gpu::mat_is_p12(*m) || m->s != 0 || m->kind != MatKind::BF16) { ok = false; printf("  FAIL rv2 off: BF16 upload (pack %d) is packed or has s != 0\n", on); }
        if (f.kind != MatKind::FP8 || !f.s || gpu::mat_is_p12(f)) { ok = false; printf("  FAIL rv2 off: FP8 upload (pack %d)\n", on); }
        std::vector<u8> da = gpu::download_vec<u8>(a.w, Bf.w.size()), df = gpu::download_vec<u8>(f.w, F8.w.size()), dfs = gpu::download_vec<u8>(f.s, F8.s.size()), ds = gpu::download_vec<u8>(s.w, Small.w.size());
        if (da != Bf.w || df != F8.w || dfs != F8.s || ds != Small.w) { ok = false; printf("  FAIL rv2 off: device bytes differ from the host bytes (pack %d)\n", on); }
        if (f.s != f.w + ((F8.w.size() + 63) & ~(size_t)63)) { ok = false; printf("  FAIL rv2 off: FP8 scale pointer moved\n"); }
        gpu::mat_release(a); gpu::mat_release(f); gpu::mat_release(s);
    }
    {
        gpu::linear_tune.p12_min_weights = 0; gpu::linear_tune.p12_max_exc = 1.0;
        gpu::linear_set_pack12(true);
        gpu::Mat P = gpu::mat_upload(Bf);
        gpu::linear_set_pack12(false);
        gpu::linear_tune.p12_min_weights = -1; gpu::linear_tune.p12_max_exc = 1.0 / 64;
        std::vector<f32> x = make_x(4 * 3072, 834, 0), xo(4 + 4 * 3072, 123.0f);
        memcpy(&xo[4], x.data(), x.size() * 4);
        gpu::dptr dx = gpu::upload_new(x), dxo = gpu::upload_new(xo);
        for (int B : {1, 3, 4}) {
            gpu::dptr y1 = nan_buf((size_t)B * 200), y2 = nan_buf((size_t)B * 200);
            gpu::mv(P, dx, y1, B); gpu::mv(P, dxo + 16, y2, B);
            std::vector<f32> a = gpu::download_vec<f32>(y1, (size_t)B * 200), b = gpu::download_vec<f32>(y2, (size_t)B * 200 + GUARD);
            if (memcmp(a.data(), b.data(), a.size() * 4) != 0 || !guard_ok(b, (size_t)B * 200)) { ok = false; printf("  FAIL rv2 off: x at an offset of 4 floats, B=%d\n", B); }
            gpu::release(y1); gpu::release(y2);
        }
        gpu::release(dx); gpu::release(dxo);
        gpu::mat_release(P);
    }
    verdict(ok, "pack OFF: BF16 / FP8 device bytes = host bytes, s = 0 / behind the weights; pack ON: FP8 and BF16 below the threshold unchanged; packed mv with x at a 16-byte offset identical");
}

void run_all(bool real) {
    Timer t;
    printf("\n---- second review of the packed-12 work (rv2): device readback, ffn in column segments, fallback, address reuse, pack OFF; VRAM free %.2f GB\n", gpu::mem_free() / 1e9);
    off_identity();
    reuse_after_release();
    fallback_midway();
    ffn_wide();
    {
        const int chunk = (int)(((size_t)48 << 20) / gpu::p12_row_bytes(3072));
        HostMat M = p12t::stress_bf16(2 * chunk + 602, 3072, 841);              // 3 upload chunks
        u16* q = (u16*)M.w.data();
        for (int r : {chunk - 1, chunk, chunk + 1, 2 * chunk - 1, 2 * chunk, 2 * chunk + 601})      // exceptions on both sides of every chunk boundary
            for (int c : {0, 1, 1535, 3071}) q[(size_t)r * 3072 + c] = (c & 1) ? (u16)0x8000 : p12t::mk(0, 0, 9);
        full_exact("stress, 3 upload chunks", M, 842, 1.0);
    }
    full_exact("gauss 5 x 32 (one tiny chunk)", p12t::gauss_bf16(5, 32, 843), 844, 1.0);
    full_exact("stress 4099 x 96", p12t::stress_bf16(4099, 96, 845), 846, 1.0);
    if (real) {
        Checkpoint ck = Checkpoint::open(p12t::ckpt_dir());
        const ModelConfig& c = ck.cfg;
        int bg = -1, bm = -1;
        for (int b = 0; b < c.n_blocks; b++) {
            if (c.blocks[(size_t)b].mixer == 'M' && (bg < 0 || b <= c.n_blocks / 3)) bg = b;       // a GDP block about a third of the way in
            if (c.blocks[(size_t)b].ffn == 'E' && (bm < 0 || b <= (2 * c.n_blocks) / 3)) bm = b;   // a MoE block about two thirds in
        }
        if (bg >= 0) {
            BlockHost hb = load_block(ck, bg);
            full_exact(strf("real blk%d gdp wqkvg", bg).c_str(), hb.gdp.wqkvg, 851, 1.0 / 64);
            full_exact(strf("real blk%d gdp wo", bg).c_str(), hb.gdp.wo, 852, 1.0 / 64);
        }
        if (bm >= 0) {
            BlockHost hb = load_block(ck, bm);
            full_exact(strf("real blk%d gate|down", bm).c_str(), hb.moe.gate_down, 853, 1.0 / 64);
            if (hb.moe.up.kind == MatKind::BF16) full_exact(strf("real blk%d up_proj", bm).c_str(), hb.moe.up, 854, 1.0 / 64);
        }
        {
            HeadHost hh = load_head(ck);
            full_exact("real unembedding, ALL rows", hh.out, 855, 1.0 / 64);
        }
    }
    printf("rv2: %d checks, %.1f s\n", g_checks, t.sec());
}

} // namespace rv2

// ================================================================================================ review P3
// The engine concatenates wdb's rows behind wqkvg (EngineOptions::fuse_db) and runs ONE mat-vec. Claim: every output
// row of the concatenated launch is bit-identical to the same row of the two separate launches, for B = 1..4 (the
// [B][rows] layout differs: row r of batch b sits at b * rows_total + r). Exceptions with packing: the concatenated
// matrix is packed as a whole, so wdb's rows get packed too (alone they are below the packing threshold); a packed row
// is bit-identical to the plain BF16 row unless it carries a NONZERO exception weight (linear.h: zero exceptions add
// +0 at the end). Checked: pack off -> all rows identical; pack on -> qkvg rows identical to the packed separate
// matrix; db rows identical to the plain wdb launch except rows with nonzero exceptions, which must agree to 1e-6 array-relative.
namespace p3 {

static int n_checks = 0;
static void P3EXPECT(bool c, const char* what) { n_checks++; if (!c) { printf("  FAIL p3: %s\n", what); fails++; } }

// mask[r - r0] = row r of [r0, r1) carries a nonzero exception weight (packed format of linear.h)
static std::vector<char> nonzero_exc_rows(const HostMat& M, int r0, int r1) {
    gpu::P12Host h = gpu::p12_pack(M);
    std::vector<char> mask((size_t)(r1 - r0), 0);
    for (int r = r0; r < r1; r++)
        for (u32 e = h.rowptr[(size_t)r]; e < h.rowptr[(size_t)r + 1]; e++) mask[(size_t)(r - r0)] |= (h.ent[e] & 0x7FFF) != 0;
    return mask;
}

// A = "wqkvg", D = "wdb"; pack: whether the matrices are uploaded with packing on (the concatenated one packed as a
// whole, the separate ones each by the threshold in force)
static void one(const char* tag, const HostMat& A, const HostMat& D, bool pack, u64 seed) {
    HostMat cat = concat_rows({&A, &D});
    gpu::linear_set_pack12(pack);
    gpu::Mat ma = gpu::mat_upload(A), md = gpu::mat_upload(D), mc = gpu::mat_upload(cat);
    gpu::linear_set_pack12(false);
    const int ra = A.rows, rd = D.rows, rc = cat.rows, cols = A.cols;
    const std::vector<char> nzm = pack && gpu::mat_is_p12(mc) && !gpu::mat_is_p12(md) ? nonzero_exc_rows(cat, ra, rc) : std::vector<char>((size_t)rd, 0);
    int nzx = 0;
    for (char v : nzm) nzx += v;
    for (int B = 1; B <= 4; B++) {
        std::vector<f32> x = make_x(B * cols, seed + (u64)B, 0);
        gpu::dptr dx = gpu::upload_new(x);
        gpu::dptr ya = gpu::alloc_n<f32>((size_t)B * ra), yd = gpu::alloc_n<f32>((size_t)B * rd), yc = gpu::alloc_n<f32>((size_t)B * rc);
        gpu::mv(ma, dx, ya, B);
        gpu::mv(md, dx, yd, B);
        gpu::mv(mc, dx, yc, B);
        std::vector<f32> ha = gpu::download_vec<f32>(ya, (size_t)B * ra), hd = gpu::download_vec<f32>(yd, (size_t)B * rd),
                         hc = gpu::download_vec<f32>(yc, (size_t)B * rc);
        long long da = 0, dd = 0, dd_clean = 0;
        double worst = 0;           // array-relative: |difference| / max |db| of the same batch row
        for (int b = 0; b < B; b++) {
            da += memcmp(ha.data() + (size_t)b * ra, hc.data() + (size_t)b * rc, (size_t)ra * 4) != 0;
            double mx = 0;
            for (int r = 0; r < rd; r++) mx = std::max(mx, (double)std::fabs(hd[(size_t)b * rd + r]));
            for (int r = 0; r < rd; r++) {
                const f32 g = hc[(size_t)b * rc + ra + r], w = hd[(size_t)b * rd + r];
                if (memcmp(&g, &w, 4) != 0) {
                    dd++;
                    dd_clean += !nzm[(size_t)r];          // a row WITHOUT a nonzero exception must be bit-identical
                    worst = std::max(worst, (double)std::fabs(g - w) / std::max(1e-30, mx));
                }
            }
        }
        const std::string w1 = strf("%s B=%d: qkvg rows identical to the separate launch", tag, B);
        P3EXPECT(da == 0, w1.c_str());
        if (!pack || nzx == 0) {
            const std::string w2 = strf("%s B=%d: db rows identical (%lld differ)", tag, B, dd);
            P3EXPECT(dd == 0, w2.c_str());
        } else {
            const std::string w2 = strf("%s B=%d: db rows differing (%lld) only where a nonzero exception is (%lld elsewhere), array-relative <= 1e-6 (%.2e)",
                                        tag, B, dd, dd_clean, worst);
            P3EXPECT(dd_clean == 0 && worst <= 1e-6, w2.c_str());
        }
        printf("  p3 %-44s B=%d pack %-3s (cat %s, wdb %s): qkvg rows %s, db rows differing %lld of %d%s\n", tag, B, pack ? "on" : "off",
               gpu::mat_is_p12(mc) ? "packed" : "plain", gpu::mat_is_p12(md) ? "packed" : "plain", da ? "DIFFER" : "identical", dd, rd * B,
               nzx ? strf(" (%d db rows carry a nonzero exception; worst array-relative difference %.2e)", nzx, worst).c_str() : "");
        for (gpu::dptr p : {dx, ya, yd, yc}) gpu::release(p);
    }
    gpu::mat_release(ma); gpu::mat_release(md); gpu::mat_release(mc);
}

static void run_all(bool real) {
    Timer t;
    n_checks = 0;
    printf("\n---- P3: wqkvg|wdb concatenated, one mat-vec\n");
    const long long thr0 = gpu::linear_tune.p12_min_weights;
    const double exc0 = gpu::linear_tune.p12_max_exc;
    gpu::linear_tune.p12_min_weights = -1;           // the default threshold: the 96-row matrix stays plain, the big ones pack
    // synthetic, Nano width: gaussian (no exception), stress rows in wdb (zeros, subnormals, out-of-window values)
    {
        HostMat A = p12t::gauss_bf16(2048, 3072, 31), D = p12t::gauss_bf16(96, 3072, 32);
        for (bool pk : {false, true}) one("gauss 2048+96 x 3072", A, D, pk, 100);
        gpu::linear_tune.p12_max_exc = 1.0;
        HostMat As = p12t::stress_bf16(2048, 3072, 33, true), Ds = p12t::stress_bf16(96, 3072, 34, true);
        for (bool pk : {false, true}) one("stress 2048+96 x 3072", As, Ds, pk, 200);
        gpu::linear_tune.p12_max_exc = exc0;
        // other heights (tail block geometry): 1 + 96, 37 + 5, 18432 + 96 gaussian
        HostMat a1 = p12t::gauss_bf16(1, 3072, 35), d5 = p12t::gauss_bf16(5, 3072, 36), a37 = p12t::gauss_bf16(37, 3072, 37);
        one("gauss 1+96 x 3072", a1, D, false, 300);
        one("gauss 37+5 x 3072", a37, d5, false, 310);
        HostMat Abig = p12t::gauss_bf16(18432, 3072, 38);
        for (bool pk : {false, true}) one("gauss 18432+96 x 3072", Abig, D, pk, 320);
    }
    if (real) {
        Checkpoint ck = Checkpoint::open(p12t::ckpt_dir());
        const ModelConfig& c = ck.cfg;
        int done = 0;
        for (int b = 0; b < c.n_blocks && done < 2; b++) {
            if (c.blocks[(size_t)b].mixer != 'M') continue;
            BlockHost hb = load_block(ck, b);
            if (hb.gdp.wqkvg.kind != hb.gdp.wdb.kind) { printf("  p3 real block %d: wqkvg and wdb differ in kind: no fusion (engine keeps two launches)\n", b); continue; }
            for (bool pk : {false, true}) one(strf("real block %d wqkvg|wdb", b).c_str(), hb.gdp.wqkvg, hb.gdp.wdb, pk, 400 + (u64)b);
            done++;
            b += c.n_blocks / 2;          // one block near the start, one in the second half
        }
    }
    gpu::linear_tune.p12_min_weights = thr0;
    gpu::linear_tune.p12_max_exc = exc0;
    printf("p3: %d checks, %.1f s\n", n_checks, t.sec());
}

} // namespace p3

namespace sh_test {
static HostMat rand_bf16_exc(int rows, int cols, u64 seed, bool add_nonfin) {
    HostMat m = new_mat(MatKind::BF16, rows, cols);
    Rng r(seed);
    u16* q = (u16*)m.w.data();
    for (int row = 0; row < rows; row++) {
        for (int col = 0; col < cols; col++) {
            f32 v = r.sym(0.05f);
            if ((col % 197 == 0) && (row % 7 == 0)) v = r.sym(1e-6f); // force delta-15 exception
            u32 b;
            memcpy(&b, &v, 4);
            q[(size_t)row * cols + col] = (u16)(b >> 16);
        }
    }
    if (add_nonfin && rows > 4) {
        q[(size_t)2 * cols + 5] = 0x7FC0; // NaN
        q[(size_t)3 * cols + 7] = 0x7F80; // +Inf
    }
    return m;
}
static void run_case(int rows, int cols, u64 seed, bool nonfin) {
    HostMat hm = rand_bf16_exc(rows, cols, seed, nonfin);
    gpu::linear_set_pack12(true);
    gpu::Mat wm = gpu::mat_upload(hm);
    gpu::SplitHead* sh = gpu::split_head_upload(hm);
    EXPECT(sh != nullptr);
    if (!sh) { gpu::mat_release(wm); return; }
    Rng rx(seed ^ 0xA5A5A5A5ull);
    std::vector<f32> x((size_t)cols);
    for (int i = 0; i < cols; i++) x[(size_t)i] = rx.sym(1.5f);
    gpu::dptr dx = gpu::upload_new(x);
    gpu::dptr dy0 = gpu::alloc_n<f32>((size_t)rows), dy1 = gpu::alloc_n<f32>((size_t)rows);
    gpu::mv(wm, dx, dy0, 1);
    gpu::split_head_mv(sh, dx, dy1);
    std::vector<f32> y0 = gpu::download_vec<f32>(dy0, (size_t)rows);
    std::vector<f32> y1 = gpu::download_vec<f32>(dy1, (size_t)rows);
    int mv_bad = 0;
    for (int r = 0; r < rows; r++) if (memcmp(&y0[(size_t)r], &y1[(size_t)r], 4) != 0) mv_bad++;
    EXPECT(mv_bad == 0);
    // verify cands vs full reference
    const int cap = 4096;
    gpu::dptr scr = gpu::alloc(gpu::cand_scratch_bytes(rows));
    gpu::dptr out0 = gpu::alloc(gpu::cand_out_bytes(cap));
    gpu::dptr out1 = gpu::alloc(gpu::cand_out_bytes(cap));
    gpu::dptr out2 = gpu::alloc(gpu::cand_out_bytes(cap));
    gpu::dptr dlt_d = 0;
    f32* delta_h = (f32*)gpu::alloc_mapped(64, &dlt_d);
    for (f32 delta : {0.0f, -0.5f, -5.3f}) {
        *delta_h = delta;
        gpu::logits_cand(dy0, rows, delta, scr, out0, cap);
        gpu::split_head_cands(sh, dx, delta, out1, cap);
        gpu::split_head_cands_dyn(sh, dx, dlt_d, out2, cap);
        std::vector<u32> c0 = gpu::download_vec<u32>(out0, gpu::cand_out_bytes(cap) / 4);
        std::vector<u32> c1 = gpu::download_vec<u32>(out1, gpu::cand_out_bytes(cap) / 4);
        std::vector<u32> c2 = gpu::download_vec<u32>(out2, gpu::cand_out_bytes(cap) / 4);
        if (nonfin) {
            // NaN/Inf rows may trigger overflow fallback (c1[0] > cap) OR exact match
            const bool ok1 = (c1[0] > (u32)cap) || (memcmp(c0.data(), c1.data(), (4 + 2 * std::min<size_t>(c0[0], cap)) * 4) == 0);
            const bool ok2 = (c2[0] > (u32)cap) || (memcmp(c0.data(), c2.data(), (4 + 2 * std::min<size_t>(c0[0], cap)) * 4) == 0);
            EXPECT(ok1 && ok2);
            printf("split_head %dx%d nonfin delta=%g: mv_bad=%d ref_n=%u sh_n=%u dyn_n=%u : %s\n", rows, cols, (double)delta, mv_bad, c0[0], c1[0], c2[0], (ok1 && ok2 && mv_bad == 0) ? "PASS" : "FAIL");
        } else {
            const bool eq1 = (c0[0] == c1[0]) && (c0[1] == c1[1]) && (memcmp(c0.data() + 4, c1.data() + 4, 2 * std::min<size_t>(c0[0], cap) * 4) == 0);
            const bool eq2 = (c0[0] == c2[0]) && (c0[1] == c2[1]) && (memcmp(c0.data() + 4, c2.data() + 4, 2 * std::min<size_t>(c0[0], cap) * 4) == 0);
            EXPECT(eq1 && eq2);
            printf("split_head %dx%d delta=%g: mv_bad=%d n=%u (ref=%u dyn=%u) : %s\n", rows, cols, (double)delta, mv_bad, c1[0], c0[0], c2[0], (eq1 && eq2 && mv_bad == 0) ? "PASS" : "FAIL");
        }
    }
    gpu::sync();
    gpu::free_pinned(delta_h);
    gpu::release(scr); gpu::release(out0); gpu::release(out1); gpu::release(out2);
    gpu::release(dx); gpu::release(dy0); gpu::release(dy1);
    gpu::split_head_release(sh);
    gpu::mat_release(wm);
}
static void run_batch_case(int rows, int cols, u64 seed) {
    HostMat m = p12t::gauss_bf16(rows, cols, seed);
    gpu::SplitHead* sh = gpu::split_head_upload(m);
    if (!sh) { printf("split_head_batch %dx%d: upload returned null\n", rows, cols); fails++; return; }
    Rng r(seed ^ 0xB47C4);
    std::vector<f32> x((size_t)4 * cols);
    for (auto& v : x) v = (f32)(r.uni() * 2.0 - 1.0);
    const int cap = 4096;
    gpu::dptr dx = gpu::upload_new(x);
    gpu::dptr dy0 = gpu::alloc_n<f32>((size_t)4 * rows), dy1 = gpu::alloc_n<f32>((size_t)4 * rows);
    gpu::dptr o0[4], o1[4];
    for (int b = 0; b < 4; b++) { o0[b] = gpu::alloc(gpu::cand_out_bytes(cap)); o1[b] = gpu::alloc(gpu::cand_out_bytes(cap)); }
    for (int B : {2, 3, 4}) {
        gpu::split_head_mv_batch(sh, dx, B, dy1);
        for (int b = 0; b < B; b++) gpu::split_head_mv(sh, dx + (gpu::dptr)((size_t)b * cols * 4), dy0 + (gpu::dptr)((size_t)b * rows * 4));
        auto y0 = gpu::download_vec<f32>(dy0, (size_t)B * rows), y1 = gpu::download_vec<f32>(dy1, (size_t)B * rows);
        int mv_bad = 0;
        for (size_t i = 0; i < y0.size(); i++) if (memcmp(&y0[i], &y1[i], 4) != 0) mv_bad++;
        EXPECT(mv_bad == 0);
        const f32 delta = -5.3f;
        gpu::split_head_cands_batch(sh, dx, B, delta, o1, cap);
        int c_bad = 0;
        for (int b = 0; b < B; b++) {
            gpu::split_head_cands(sh, dx + (gpu::dptr)((size_t)b * cols * 4), delta, o0[b], cap);
            auto c0 = gpu::download_vec<u32>(o0[b], gpu::cand_out_bytes(cap) / 4);
            auto c1 = gpu::download_vec<u32>(o1[b], gpu::cand_out_bytes(cap) / 4);
            const bool eq = (c0[0] == c1[0]) && (c0[1] == c1[1]) && (memcmp(c0.data() + 4, c1.data() + 4, 2 * std::min<size_t>(c0[0], cap) * 4) == 0);
            if (!eq) c_bad++;
        }
        EXPECT(c_bad == 0);
        printf("split_head_batch %dx%d B=%d: mv_bad=%d cand_bad=%d : %s\n", rows, cols, B, mv_bad, c_bad, (mv_bad == 0 && c_bad == 0) ? "PASS" : "FAIL");
    }
    gpu::sync();
    for (int b = 0; b < 4; b++) { gpu::release(o0[b]); gpu::release(o1[b]); }
    gpu::release(dx); gpu::release(dy0); gpu::release(dy1);
    gpu::split_head_release(sh);
}
static void run_draft_heads_case(int rows, int cols, u64 seed) {
    HostMat m = p12t::gauss_bf16(rows, cols, seed, 0.05);
    gpu::SplitHead* sh = gpu::split_head_upload(m);
    if (!sh) { printf("draft_heads %dx%d: split_head_upload null\n", rows, cols); fails++; return; }
    gpu::DraftHead4* dh = gpu::draft_head4_upload_bf16((const u16*)m.w.data(), rows, cols);
    gpu::Mat wm = gpu::mat_upload(m);
    Rng r(seed ^ 0xD4AF7);
    gpu::dptr dx = gpu::alloc_n<f32>((size_t)cols);
    gpu::dptr dy_full = gpu::alloc_n<f32>((size_t)rows);
    gpu::dptr dy_dh4 = gpu::alloc_n<f32>((size_t)rows);
    gpu::dptr dout3 = gpu::alloc(16);
    int sp_ok = 0, dh_ok = 0, prob_bad = 0, mv_bad = 0;
    double max_dh_rel = 0.0;
    const int n_trials = 16;
    for (int t = 0; t < n_trials; t++) {
        std::vector<f32> x((size_t)cols);
        for (auto& v : x) v = (f32)(r.uni() * 2.0 - 1.0);
        // Add a realistic token signal so top-1 isn't a near-tie among 8192 i.i.d. Gaussian rows
        const int target_row = (int)(r.next() % (u64)rows);
        const u16* wr = (const u16*)m.w.data() + (size_t)target_row * (size_t)cols;
        for (int c = 0; c < cols; c++) {
            const u32 bits = (u32)wr[c] << 16;
            f32 wv; memcpy(&wv, &bits, 4);
            x[(size_t)c] += 2.0f * wv;
        }
        gpu::upload(dx, x.data(), (size_t)cols * 4);
        gpu::mv(wm, dx, dy_full, 1);
        auto yf = gpu::download_vec<f32>(dy_full, (size_t)rows);
        int ref_idx = 0;
        f32 ref_max = yf[0];
        for (int i = 1; i < rows; i++) if (yf[(size_t)i] > ref_max) { ref_max = yf[(size_t)i]; ref_idx = i; }

        gpu::split_head_draft_argmax(sh, dx, dout3);
        auto s3 = gpu::download_vec<u32>(dout3, 3);
        if ((int)s3[0] == ref_idx) sp_ok++;

        gpu::draft_head4_mv(dh, dx, dy_dh4);
        auto yd = gpu::download_vec<f32>(dy_dh4, (size_t)rows);
        int d_idx = 0;
        f32 d_max = yd[0];
        for (int i = 1; i < rows; i++) if (yd[(size_t)i] > d_max) { d_max = yd[(size_t)i]; d_idx = i; }
        double num = 0, den = 0;
        for (int i = 0; i < rows; i++) {
            double df = (double)yd[(size_t)i] - (double)yf[(size_t)i];
            num += df * df;
            den += (double)yf[(size_t)i] * (double)yf[(size_t)i];
        }
        max_dh_rel = std::max(max_dh_rel, den > 0 ? std::sqrt(num / den) : 0.0);
        double dsum = 0.0;
        for (int i = 0; i < rows; i++) dsum += std::exp((double)yd[(size_t)i] - (double)d_max);
        const f32 ref_prob = (f32)(1.0 / dsum);
        gpu::draft_head4_argmax(dh, dx, dout3);
        auto d3 = gpu::download_vec<u32>(dout3, 3);
        f32 got_max = 0, got_prob = 0;
        memcpy(&got_max, &d3[1], 4);
        memcpy(&got_prob, &d3[2], 4);
        if ((int)d3[0] != d_idx || memcmp(&got_max, &d_max, 4) != 0) mv_bad++;
        if (std::fabs(got_prob - ref_prob) > 1e-4f) prob_bad++;
        if ((int)d3[0] == ref_idx) dh_ok++;
    }
    EXPECT(mv_bad == 0 && prob_bad == 0 && sp_ok == n_trials && dh_ok == n_trials);
    printf("draft_heads %dx%d: split_top1=%d/%d dh4_top1=%d/%d dh4_l2=%.3f dh4_exact_bad=%d prob_bad=%d vram=%.2fMB : %s\n",
           rows, cols, sp_ok, n_trials, dh_ok, n_trials, max_dh_rel, mv_bad, prob_bad, gpu::draft_head4_vram_bytes(dh) / 1048576.0,
           (mv_bad == 0 && prob_bad == 0 && sp_ok == n_trials && dh_ok == n_trials) ? "PASS" : "FAIL");
    gpu::release(dout3); gpu::release(dy_dh4); gpu::release(dy_full); gpu::release(dx);
    gpu::mat_release(wm);
    gpu::draft_head4_release(dh);
    gpu::split_head_release(sh);
}
static void run_all() {
    run_case(12288, 96, 101, false);
    run_case(8192, 3072, 202, false);
    run_case(12288, 96, 303, true);
    run_batch_case(8192, 3072, 404);
    run_draft_heads_case(8192, 3072, 505);
}
} // namespace sh_test

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    for (int i = 1; i < argc; i++) {   // packed-12 modes
        if (!strcmp(argv[i], "--split-only")) { gpu::init(); sh_test::run_all(); printf("ALL: %s\n", fails ? "FAIL" : "PASS"); return fails ? 1 : 0; }
        if (!strcmp(argv[i], "--die-case") && i + 1 < argc && atoi(argv[i + 1]) >= 100) return p12t::die_child(atoi(argv[i + 1]));
        if (!strcmp(argv[i], "--p12-startup")) { p12t::startup_real(); return 0; }
        if (!strcmp(argv[i], "--p12-sweep")) { gpu::init(); p12t::sweep(9); return 0; }
        if (!strcmp(argv[i], "--p12-variants")) { gpu::init(); p12t::variants(15); printf("ALL: %s\n", fails ? "FAIL" : "PASS"); return fails ? 1 : 0; }
        if (!strcmp(argv[i], "--p12-bench")) { gpu::init(); p12t::benchmark(i + 1 < argc ? atoi(argv[i + 1]) : 20); return 0; }
        if (!strcmp(argv[i], "--rvb-flip") && i + 1 < argc) return rvb::flip_child(atoi(argv[i + 1]));   // child of rvb::verifier_flips
        if (!strcmp(argv[i], "--rvb-only")) { gpu::init(); rvb::run_all(!(i + 1 < argc && !strcmp(argv[i + 1], "--no-real"))); printf("ALL: %s\n", fails ? "FAIL" : "PASS"); return fails ? 1 : 0; }
        if (!strcmp(argv[i], "--rv2-only")) { gpu::init(); rv2::run_all(!(i + 1 < argc && !strcmp(argv[i + 1], "--no-real"))); printf("ALL: %s\n", fails ? "FAIL" : "PASS"); return fails ? 1 : 0; }
        if (!strcmp(argv[i], "--p3-only")) { gpu::init(); p3::run_all(!(i + 1 < argc && !strcmp(argv[i + 1], "--no-real"))); printf("ALL: %s\n", fails ? "FAIL" : "PASS"); return fails ? 1 : 0; }
        if (!strcmp(argv[i], "--rvb-bench")) { gpu::init(); rvb::bench(15, false); return 0; }
        if (!strcmp(argv[i], "--rvb-bench-real")) { gpu::init(); rvb::bench(15, true); return 0; }
        if (!strcmp(argv[i], "--p12-only")) {
            gpu::init();
            const bool real = !(i + 1 < argc && !strcmp(argv[i + 1], "--no-real"));
            p12t::run_tests(real, false);
            p12t::die_paths();
            printf("ALL: %s\n", fails ? "FAIL" : "PASS");
            return fails ? 1 : 0;
        }
    }
    bool no_bench = false, quick = false, do_sweep = false, bench_only = false, adv_only = false;
    int sweep_first = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--no-bench")) no_bench = true;
        else if (!strcmp(argv[i], "--die-case") && i + 1 < argc) return adv::die_child(atoi(argv[i + 1]));   // child of adv::die_paths
        else if (!strcmp(argv[i], "--adv-only")) { adv_only = true; no_bench = true; }
        else if (!strcmp(argv[i], "--quick")) quick = true;
        else if (!strcmp(argv[i], "--sweep")) do_sweep = true;
        else if (!strcmp(argv[i], "--sweep-from") && i + 1 < argc) { do_sweep = true; sweep_first = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "--bench-only")) bench_only = true;
        else if (!strcmp(argv[i], "--fine")) { gpu::init(); fine_sweep(); return 0; }
        else if (!strcmp(argv[i], "--info")) {
            gpu::init();
            for (MatKind k : {MatKind::FP8, MatKind::BF16})
                for (int B = 1; B <= 4; B++)
                    for (int ru = 1; ru <= 2; ru++) {
                        Timer t;
                        const gpu::MvInfo a = gpu::mv_info(k, B, ru, false);
                        printf("%s B=%d RU=%d regs=%d max_threads=%d compile %.0f ms\n", k == MatKind::FP8 ? "FP8" : "BF16", B, ru, a.regs, a.max_threads, t.ms());
                    }
            return 0;
        }
        else { printf("unknown option %s\n", argv[i]); return 2; }
    }
    gpu::init();
    printf("gpu: %s, %.2f / %.2f GB free\n", gpu::device_name(), gpu::mem_free() / 1e9, gpu::mem_total() / 1e9);
#ifdef NC_LINEAR_HOSTMAT_FALLBACK
    printf("note: HostMat/MatKind are the fallback declarations of linear.h (src/load/dense.h not used)\n");
#else
    printf("note: HostMat/MatKind come from src/load/dense.h\n");
#endif
    if (do_sweep) { sweep(sweep_first); return 0; }
    if (!bench_only) {
        Timer t;
        if (!adv_only) {
            tests_mv();
            tests_act_ffn();
            tests_residual();
            test_chain();
        }
        adv::run_all();
        if (!adv_only) { p12t::run_tests(true, false); p12t::die_paths(); rvb::run_all(true); rv2::run_all(true); p3::run_all(true); }
        printf("correctness tests: %.1f s, %s\n", t.sec(), fails ? "FAILURES" : "all passed");
    }
    if (!no_bench) { benchmark(quick); p12t::benchmark(quick ? 8 : 20); }
    printf("ALL: %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
