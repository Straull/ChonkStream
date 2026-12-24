// t_ffn1 — the single-launch FFN with a column-stored second matrix (src/gpu/linear.h "SINGLE-LAUNCH FFN") against
// the two-launch ffn() on the row-major matrix: tmp = act(W1 x) and y must be BIT-IDENTICAL (every float compared as
// its 32-bit pattern), for B = 1..4. The same for the form in two launches on the column-stored matrix (linear_tune.ffn_cols), which
// takes B = 1 and 2 and hidden widths that are multiples of 1024 and leaves the rest to the single launch.
//   t_ffn1.exe                          synthetic shapes and adversarial inputs, negative controls (tiny GPU memory)
//   t_ffn1.exe --real <ckpt> [--npz F]  + every dense FFN and shared expert of the checkpoint on the traced FFN inputs
//                                       b<k>.f of F (default build\e2_real.npz) and on adversarial transforms of them;
//                                       prints the share of hidden units read per layer
//   t_ffn1.exe ... --bench [reps]       + timing: the FFNs of one token (all real layers in order, cold weights), old
//                                       two-launch path against the single launch, interleaved
//   t_ffn1.exe --blocks a,b,...         restrict the real part to these blocks
// Prints "ALL: PASS" and returns 0 when every check holds.
#include "../src/gpu/linear.h"
#include "../src/load/ckpt.h"
#include "../src/load/dense.h"
#include "../src/model/npz.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
using namespace nc;

static int fails = 0, checks = 0;
static std::vector<std::string> g_extra_arms;   // --arms mode:fault,...
static std::vector<int> g_bench_b = {1, 2, 4};   // --bench-b 1,4
static bool g_no_synth = false;                  // --no-synth: skip the synthetic part
#define EXPECT(c) do { checks++; if (!(c)) { printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); fails++; } } while (0)

struct Rng {
    u64 s;
    explicit Rng(u64 seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
    u64 next() { s += 0x9E3779B97F4A7C15ull; u64 z = s; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31); }
    double uni() { return (double)(next() >> 11) / 9007199254740992.0; }
    f32 gauss() { double u = uni() + 1e-300, v = uni(); return (f32)(std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * v)); }
};

static HostMat rand_fp8(int rows, int cols, u64 seed, int smin = 110, int smax = 125) {
    HostMat m; m.kind = MatKind::FP8; m.rows = rows; m.cols = cols;
    m.w.resize((size_t)rows * cols); m.s.resize((size_t)rows * (cols / 32));
    Rng r(seed);
    for (auto& v : m.w) { u8 c = (u8)(r.next() >> 24); if ((c & 0x7F) == 0x7F) c ^= 0x10; v = c; }
    for (auto& s : m.s) s = (u8)(smin + (int)(r.next() % (u64)(smax - smin + 1)));
    return m;
}

// one comparison: old path (row-major W2) against the single launch (column-stored W2), same W1
struct Pair {
    gpu::Mat w1{}, w2r{}, w2c{};
    int D = 0, H = 0;
    void up(const HostMat& h1, const HostMat& h2) { w1 = gpu::mat_upload(h1); w2r = gpu::mat_upload(h2); w2c = gpu::mat_upload_cols(h2); D = h1.cols; H = h1.rows; }
    void rel() { gpu::mat_release(w1); gpu::mat_release(w2r); gpu::mat_release(w2c); }
};
// returns the number of differing words (tmp + y); *zr receives the share of hidden values that are +0
static long compare(const Pair& p, const std::vector<f32>& x, int B, f32 clamp, double* zr = nullptr, int stat = -1, bool quiet = false) {
    const size_t nx = (size_t)B * p.D, nh = (size_t)B * p.H;
    gpu::dptr dx = gpu::alloc(nx * 4), t1 = gpu::alloc(nh * 4), t2 = gpu::alloc(nh * 4), y1 = gpu::alloc(nx * 4), y2 = gpu::alloc(nx * 4);
    gpu::upload(dx, x.data(), nx * 4);
    gpu::fill8(t2, 0xA5, nh * 4); gpu::fill8(y2, 0x5A, nx * 4);
    gpu::ffn(p.w1, p.w2r, dx, t1, y1, B, clamp);
    std::vector<u32> a(nh), b(nh), c(nx), d(nx);
    gpu::download(a.data(), t1, nh * 4); gpu::download(c.data(), y1, nx * 4);
    long bad = 0, bady = 0; size_t z = 0;
    for (size_t i = 0; i < nh; i++) z += a[i] == 0;
    const gpu::LinearTune& T = gpu::linear_tune;
    const bool two = !T.ffn1_fault && !T.ffn1_rpl;             // (faults and the geometry are the single launch's)
    for (int form = 0; form < (two ? 2 : 1); form++) {
        gpu::linear_tune.ffn_cols = form == 1;
        if (form) { gpu::fill8(t2, 0xA5, nh * 4); gpu::fill8(y2, 0x5A, nx * 4); }
        gpu::ffn_s(p.w1, p.w2c, dx, t2, y2, B, clamp, stat);
        gpu::linear_tune.ffn_cols = false;
        gpu::download(b.data(), t2, nh * 4); gpu::download(d.data(), y2, nx * 4);
        long bh = 0, by = 0;
        for (size_t i = 0; i < nh; i++) bh += a[i] != b[i];
        for (size_t i = 0; i < nx; i++) by += c[i] != d[i];
        if ((bh || by) && !quiet) {
            for (size_t i = 0; i < nx; i++) if (c[i] != d[i]) { printf("  first y difference at %zu: %08x (old) %08x (new)\n", i, c[i], d[i]); break; }
            printf("  %s: %ld tmp and %ld y words differ (D %d H %d B %d)\n", form ? "two launches" : "single launch", bh, by, p.D, p.H, B);
        }
        bad += bh; bady += by;
    }
    if (zr) *zr = (double)z / (double)nh;
    for (gpu::dptr q : {dx, t1, t2, y1, y2}) gpu::release(q);
    return bad + bady;
}

static std::vector<f32> gauss_x(int n, u64 seed, f32 sc = 1.0f) {
    Rng r(seed); std::vector<f32> v((size_t)n);
    for (auto& e : v) e = r.gauss() * sc;
    return v;
}

// ------------------------------------------------------------------------------------------------ synthetic
static void synthetic() {
    struct Shape { int D, H; } shapes[] = {{32, 32}, {64, 96}, {96, 1024}, {256, 1056}, {1024, 2048}, {1056, 3104}, {3072, 4096}, {3072, 12288}, {2048, 32768}};
    const f32 clamp = 16.0f;
    int si = 0;
    for (const Shape& s : shapes) {
        si++;
        Pair p;
        HostMat h1 = rand_fp8(s.H, s.D, 100 + si), h2 = rand_fp8(s.D, s.H, 200 + si);
        p.up(h1, h2);
        for (int B = 1; B <= 4; B++) {
            if (s.H == 32768 && B > 1) continue;
            const int n = B * s.D;
            long bad = 0;
            bad += compare(p, gauss_x(n, 1000 + si * 10 + B, 0.05f), B, clamp);
            // every phase-2 geometry (rows per lane, blocks per item, loads in flight), not only the per-B default
            for (int rpl : {4, 8})
                for (int lps : {1, 2, 4})
                    for (int cb : {1, 8, 16}) {
                        if (s.D % rpl) continue;
                        gpu::linear_tune.ffn1_rpl = rpl; gpu::linear_tune.ffn1_lps = lps; gpu::linear_tune.ffn1_cb = cb;
                        bad += compare(p, gauss_x(n, 1500 + si * 10 + B, 0.05f), B, clamp);
                        gpu::linear_tune.ffn1_rpl = gpu::linear_tune.ffn1_lps = gpu::linear_tune.ffn1_cb = gpu::linear_tune.ffn1_minb = 0;
                    }
            // adversarial inputs: NaN, +-inf, -0, denormals, huge values, all zero, negated
            std::vector<f32> x = gauss_x(n, 2000 + si * 10 + B, 0.05f);
            x[0] = NAN; x[(size_t)n / 3] = INFINITY; x[(size_t)n / 2] = -INFINITY; x[(size_t)n - 1] = -0.0f;
            bad += compare(p, x, B, clamp);
            std::vector<f32> xd = gauss_x(n, 3000 + si, 1.0f);
            for (auto& e : xd) e = std::ldexp(e, -100);            // pre-activations near the denormal range
            bad += compare(p, xd, B, clamp);
            std::vector<f32> xs = gauss_x(n, 3100 + si, 1.0f);
            for (auto& e : xs) e = std::ldexp(e, -60);              // hidden values denormal or +0 (t*t underflows)
            bad += compare(p, xs, B, clamp);
            std::vector<f32> xh = gauss_x(n, 4000 + si, 1e30f);
            bad += compare(p, xh, B, clamp);
            std::vector<f32> x0((size_t)n, 0.0f), xm((size_t)n, -0.0f);
            bad += compare(p, x0, B, clamp);
            bad += compare(p, xm, B, clamp);
            std::vector<f32> xn = gauss_x(n, 1000 + si * 10 + B, 0.05f);
            for (auto& e : xn) e = -e;
            bad += compare(p, xn, B, clamp);
            EXPECT(bad == 0);
        }
        p.rel();
    }
    EXPECT(gpu::ffn_cols_stats().split >= 7 * 8);              // {1024, 2048}, {3072, 4096}, {3072, 12288} at B = 1, 2 and {2048, 32768}: 8 inputs or more each
    printf("synthetic: %d shapes x B 1..4 x 8 inputs done\n", (int)(sizeof(shapes) / sizeof(shapes[0])));
}

// mostly-zero hidden layers (90 % of the rows of W1 have only negative weights against a positive x) and the zero-sign
// case: chains that become -0 (tiny hidden values times small negative weights underflow to -0) followed by skipped
// columns with positive weights
static void skip_heavy() {
    const f32 clamp = 16.0f;
    for (int D : {96, 3072}) {
        const int H = 4096;
        HostMat h1 = rand_fp8(H, D, 77), h2 = rand_fp8(D, H, 78);
        for (int r = 0; r < H; r++)
            if (r % 10) for (int c = 0; c < D; c++) h1.w[(size_t)r * D + c] |= 0x80;   // negative row: hidden +0
        Pair p; p.up(h1, h2);
        for (int B = 1; B <= 4; B++) {
            std::vector<f32> x((size_t)B * D);
            Rng rr(5 + B);
            for (auto& e : x) e = (f32)(0.01 + 0.05 * rr.uni());
            double zr = 0;
            EXPECT(compare(p, x, B, clamp, &zr) == 0);
            EXPECT(zr > 0.85);
        }
        p.rel();
    }
    // zero-sign case, constructed: W1 row j has one weight 2^-9 (E4M3 code 0x01) at column 0, scale 2^-60; x[0] = 2^-6
    // -> a = 2^-75, hidden = (16 tanh(a / 16))^2 = 2^-150 rounds to +0 or 2^-149; rows with a single larger weight give
    // denormal hidden values 2^-149 .. 2^-127. W2 has weight -2^-9 at the first column of each chain followed by +448
    // weights: products -2^-158 .. round to -0, then the +0 hidden columns are skipped.
    {
        const int D = 128, H = 2048;
        HostMat h1, h2;
        h1.kind = h2.kind = MatKind::FP8; h1.rows = H; h1.cols = D; h2.rows = D; h2.cols = H;
        h1.w.assign((size_t)H * D, 0); h1.s.assign((size_t)H * (D / 32), 127);
        h2.w.assign((size_t)D * H, 0); h2.s.assign((size_t)D * (H / 32), 127);
        for (int j = 0; j < H; j++) {
            const int kind = j % 8;
            if (kind < 4) { h1.w[(size_t)j * D] = (u8)(0x01 + 8 * kind); h1.s[(size_t)j * (D / 32)] = (u8)(127 - 55); }   // tiny positive
            else if (kind == 4) h1.w[(size_t)j * D] = 0x80 | 0x30;                                                          // negative: +0
        }
        for (int r = 0; r < D; r++)
            for (int c = 0; c < H; c++) h2.w[(size_t)r * H + c] = (c % 8 < 4) ? (u8)0x81 : (u8)0x7E;   // -2^-9, then +448
        Pair p; p.up(h1, h2);
        for (int B = 1; B <= 4; B++) {
            std::vector<f32> x((size_t)B * D, 0.0f);
            for (int b = 0; b < B; b++) x[(size_t)b * D] = std::ldexp(1.0f, -6 - 2 * b);
            double zr = 0;
            EXPECT(compare(p, x, B, clamp, &zr) == 0);
            std::vector<f32> x2((size_t)B * D, 0.0f);
            for (int b = 0; b < B; b++) x2[(size_t)b * D] = std::ldexp(1.0f, 10);
            EXPECT(compare(p, x2, B, clamp) == 0);
        }
        p.rel();
    }
    // negative control 1 on data where denormal hidden values carry the output: hidden values 2^-140 x weight 448
    {
        const int D = 64, H = 1024;
        HostMat h1 = rand_fp8(H, D, 5), h2 = rand_fp8(D, H, 6);
        for (auto& v : h1.w) v = 0;
        for (int j = 0; j < H; j++) { h1.w[(size_t)j * D] = 0x38; h1.s[(size_t)j * (D / 32)] = 127; }   // weight 1.0 at column 0
        for (auto& v : h2.w) v = 0x7E;
        Pair p; p.up(h1, h2);
        std::vector<f32> x((size_t)D, 0.0f);
        x[0] = std::ldexp(1.0f, -70);                           // a = 2^-70 -> hidden 2^-140 (denormal)
        EXPECT(compare(p, x, 1, clamp) == 0);
        gpu::linear_tune.ffn1_fault = 1;
        const long d = compare(p, x, 1, clamp, nullptr, -1, true);
        gpu::linear_tune.ffn1_fault = 0;
        printf("negative control (denormal hidden values skipped): %ld words differ\n", d);
        EXPECT(d > 0);
        p.rel();
    }
    // negative control 2: the groups of 1024 hidden units added in reverse order must change some output
    {
        Pair p; HostMat h1 = rand_fp8(12288, 3072, 9), h2 = rand_fp8(3072, 12288, 10);
        p.up(h1, h2);
        const std::vector<f32> x = gauss_x(3072, 11, 0.05f);
        EXPECT(compare(p, x, 1, 16.0f) == 0);
        gpu::linear_tune.ffn1_fault = 2;
        const long d = compare(p, x, 1, 16.0f, nullptr, -1, true);
        gpu::linear_tune.ffn1_fault = 0;
        printf("negative control (groups in reverse order): %ld words differ\n", d);
        EXPECT(d > 0);
        // negative control 3: the comparison itself sees a one-bit difference (old path against a perturbed W2)
        HostMat h2b = h2; h2b.w[12345] ^= 0x01;
        Pair q; q.w1 = p.w1; q.w2r = p.w2r; q.w2c = gpu::mat_upload_cols(h2b); q.D = p.D; q.H = p.H;
        const long d3 = compare(q, x, 1, 16.0f, nullptr, -1, true);
        printf("negative control (one weight changed by one bit): %ld words differ\n", d3);
        EXPECT(d3 > 0);
        gpu::mat_release(q.w2c);
        p.rel();
    }
    // the row-major copy of a column-stored matrix is byte-identical to the plain upload
    {
        HostMat h2 = rand_fp8(3072, 4096, 12);
        gpu::Mat r = gpu::mat_upload(h2), c = gpu::mat_upload_cols(h2);
        gpu::dptr dst = gpu::alloc(gpu::mat_cols_rows_bytes(c));
        gpu::Mat v = gpu::mat_cols_to_rows(c, dst);
        std::vector<u8> a(h2.w.size() + h2.s.size()), b(a.size());
        gpu::download(a.data(), r.w, h2.w.size()); gpu::download(a.data() + h2.w.size(), r.s, h2.s.size());
        gpu::download(b.data(), v.w, h2.w.size()); gpu::download(b.data() + h2.w.size(), v.s, h2.s.size());
        EXPECT(a == b);
        // a row range [r0, r0 + nr): the rows' bytes and scale bytes of the plain upload, at the start of dst
        for (int rr : {0, 1024, 2016}) {
            const int nr = std::min(1056, 3072 - rr);
            const gpu::Mat vr = gpu::mat_cols_to_rows(c, dst, rr, nr);
            const size_t nb = (size_t)nr * 4096, ns = nb / 32;
            std::vector<u8> u(nb + ns);
            gpu::download(u.data(), vr.w, nb); gpu::download(u.data() + nb, vr.s, ns);
            EXPECT(vr.rows == nr && memcmp(u.data(), h2.w.data() + (size_t)rr * 4096, nb) == 0 && memcmp(u.data() + nb, h2.s.data() + (size_t)rr * 128, ns) == 0);
        }
        gpu::release(dst); gpu::mat_release(r); gpu::mat_release(c);
    }
    const gpu::FfnColsStats st = gpu::ffn_cols_stats();
    EXPECT(st.wait_errors == 0);
    printf("skip-heavy, zero-sign and negative controls done (%llu single launches so far)\n", (unsigned long long)st.launches);
}

// ------------------------------------------------------------------------------------------------ real checkpoint
static void real(const char* ckdir, const std::string& npzpath, const std::vector<int>& only, int bench_reps) {
    Checkpoint ck = Checkpoint::open(ckdir);
    const ModelConfig& c = ck.cfg;
    Npz npz(npzpath);
    struct L { int b; char kind; Pair p; };
    std::vector<L> layers;
    size_t tested = 0;
    gpu::ffn_cols_stats_reset();
    for (int b = 0; b < c.n_blocks; b++) {
        const char f = c.blocks[(size_t)b].ffn;
        if (f != '-' && f != 'E') continue;
        if (!only.empty() && std::find(only.begin(), only.end(), b) == only.end()) continue;
        BlockHost hb = load_block(ck, b);
        const HostMat& h1 = f == '-' ? hb.ffn.w1 : hb.moe.sw1;
        const HostMat& h2 = f == '-' ? hb.ffn.w2 : hb.moe.sw2;
        L l{b, f, {}};
        l.p.up(h1, h2);
        const std::string key = "b" + std::to_string(b) + ".f";
        if (!npz.has(key)) { printf("block %d: no %s in the trace\n", b, key.c_str()); EXPECT(false); continue; }
        const std::vector<f32> F = npz.read_f32(key);
        const int T = (int)(F.size() / (size_t)c.dim);
        long bad = 0;
        double zsum = 0;
        for (int t = 0; t < T; t++) {
            std::vector<f32> x(F.begin() + (size_t)t * c.dim, F.begin() + (size_t)(t + 1) * c.dim);
            double zr = 0;
            bad += compare(l.p, x, 1, c.act_clamp, &zr, b);
            zsum += zr;
            if (t % 8 == 0) {
                std::vector<f32> a = x, d = x, n = x;
                a[(size_t)t % c.dim] = NAN; a[(size_t)(t * 7 + 1) % c.dim] = INFINITY; a[(size_t)(t * 13 + 2) % c.dim] = -0.0f;
                for (auto& e : d) e = std::ldexp(e, -64);
                for (auto& e : n) e = -e;
                bad += compare(l.p, a, 1, c.act_clamp) + compare(l.p, d, 1, c.act_clamp) + compare(l.p, n, 1, c.act_clamp);
            }
        }
        for (int B = 2; B <= 4; B++)
            for (int t = 0; t + B <= T; t += 9) {
                std::vector<f32> x(F.begin() + (size_t)t * c.dim, F.begin() + (size_t)(t + B) * c.dim);
                bad += compare(l.p, x, B, c.act_clamp);
            }
        tested++;
        printf("block %2d %s hidden %5d: %d traced inputs, hidden +0 share %.3f, %ld differing words\n", b, f == '-' ? "dense " : "shared", l.p.H, T, zsum / T, bad);
        EXPECT(bad == 0);
        if (bench_reps > 0) layers.push_back(std::move(l));
        else l.p.rel();
        fflush(stdout);
    }
    const gpu::FfnColsStats st = gpu::ffn_cols_stats();
    EXPECT(st.wait_errors == 0);
    u64 rd = 0, tot = 0;
    for (int b = 0; b < 128; b++) { rd += st.slots[(size_t)b * 2]; tot += st.slots[(size_t)b * 2 + 1]; }
    printf("real: %zu FFN layers, kernel counters: %.1f %% of the hidden units read (B = 1 traced inputs)\n", tested, tot ? 100.0 * rd / tot : 0.0);
    if (bench_reps <= 0 || layers.empty()) return;
    // ---- timing: the FFNs of one token in block order (cold: 1.2 GB of weights per pass), old against new
    const int D = c.dim;
    int Hmax = 0;
    for (auto& l : layers) Hmax = std::max(Hmax, l.p.H);
    gpu::dptr dx = gpu::alloc(layers.size() * 4 * (size_t)D * 4), tmp = gpu::alloc((size_t)4 * Hmax * 4), y = gpu::alloc((size_t)4 * D * 4);
    std::vector<std::vector<f32>> xs;
    for (auto& l : layers) {
        const std::vector<f32> F = npz.read_f32("b" + std::to_string(l.b) + ".f");
        xs.emplace_back(F.begin() + (size_t)20 * D, F.begin() + (size_t)24 * D);
        gpu::upload(dx + (xs.size() - 1) * 4 * (size_t)D * 4, xs.back().data(), (size_t)4 * D * 4);
    }
    gpu::Event e0 = gpu::event_create(false, true), e1 = gpu::event_create(false, true);
    // arms: kind 0 = two launches on the row-major W2 (kernel C), 1 = column-stored W2 with linear_tune.ffn1_mode /
    // ffn1_fault (mode 0 single launch, 1 kernel C W1 + column kernel, 2 phase 1 only; fault bits 4/8/16: timing knobs),
    // 2 = kernel C W1 alone (no activation), 3 = column-stored W2 with linear_tune.ffn_cols
    struct Arm { std::string name; int kind, mode, fault, rpl = 0, lps = 0, cb = 0, minb = 0; };
    std::vector<Arm> arms = {{"two launches (kernel C)", 0, 0, 0}, {"single launch", 1, 0, 0}, {"kernel C W1 + column W2", 1, 1, 0},
                             {"single launch, phase 1 only", 1, 2, 0}, {"kernel C W1 only", 2, 0, 0}, {"--ffn-cols on", 3, 0, 0}};
    for (const std::string& e : g_extra_arms) {
        int f[6] = {0, 0, 0, 0, 0, 0}, nf = 0;     // mode:fault[:rows per lane:blocks per item:loads:min blocks]
        for (size_t p = 0; p <= e.size() && nf < 6;) { f[nf++] = atoi(e.c_str() + p); size_t q = e.find(':', p); if (q == std::string::npos) break; p = q + 1; }
        arms.push_back({"column W2, " + e, 1, f[0], f[1], f[2], f[3], f[4], f[5]});
    }
    const int NA = (int)arms.size();
    for (int B : g_bench_b) {
        std::vector<double> tot((size_t)NA, 0.0), best((size_t)NA, 1e30);
        for (int rep = 0; rep < bench_reps; rep++)
            for (int a0 = 0; a0 < NA; a0++) {
                const int ai = (rep & 1) ? NA - 1 - a0 : a0;
                const Arm& A = arms[(size_t)ai];
                gpu::linear_tune.ffn1_mode = A.mode;
                gpu::linear_tune.ffn_cols = A.kind == 3;
                gpu::linear_tune.ffn1_fault = A.fault & 31;
                gpu::linear_tune.ffn1_w2pre = (A.fault & 32) != 0;      // timing arm 0:32: phase 1 prefetches the W2 columns
                gpu::linear_tune.ffn1_rpl = A.rpl; gpu::linear_tune.ffn1_lps = A.lps; gpu::linear_tune.ffn1_cb = A.cb; gpu::linear_tune.ffn1_minb = A.minb;
                gpu::record(e0);
                for (size_t i = 0; i < layers.size(); i++) {
                    const gpu::dptr xi = dx + i * 4 * (size_t)D * 4;
                    if (A.kind == 2) gpu::mv(layers[i].p.w1, xi, tmp, B);
                    else gpu::ffn(layers[i].p.w1, A.kind == 0 ? layers[i].p.w2r : layers[i].p.w2c, xi, tmp, y, B, c.act_clamp);
                }
                gpu::record(e1);
                gpu::event_wait(e1);
                gpu::linear_tune.ffn1_mode = 0;
                gpu::linear_tune.ffn_cols = false;
                gpu::linear_tune.ffn1_fault = 0;
                gpu::linear_tune.ffn1_w2pre = false;
                gpu::linear_tune.ffn1_rpl = gpu::linear_tune.ffn1_lps = gpu::linear_tune.ffn1_cb = gpu::linear_tune.ffn1_minb = 0;
                const double ms = gpu::event_ms(e0, e1);
                if (rep == 0) continue;                       // first pass of each arm: warm-up
                tot[(size_t)ai] += ms;
                best[(size_t)ai] = std::min(best[(size_t)ai], ms);
            }
        const int n = bench_reps - 1;
        for (int a = 0; a < NA; a++) {
            const Arm& A = arms[(size_t)a];
            int regs = 0;
            if (A.kind == 1) {
                gpu::linear_tune.ffn1_rpl = A.rpl; gpu::linear_tune.ffn1_lps = A.lps; gpu::linear_tune.ffn1_cb = A.cb; gpu::linear_tune.ffn1_minb = A.minb;
                const gpu::FfnColsKernel kk = gpu::ffn_cols_kernel(B, layers[0].p.H);
                regs = kk.regs;
                gpu::linear_tune.ffn1_rpl = gpu::linear_tune.ffn1_lps = gpu::linear_tune.ffn1_cb = gpu::linear_tune.ffn1_minb = 0;
            }
            printf("  [%3d regs] ", regs);
            printf("BENCH B=%d, %zu FFN layers per pass, %d passes: %-34s %.3f ms (best %.3f)\n", B, layers.size(), n, arms[(size_t)a].name.c_str(), tot[(size_t)a] / n, best[(size_t)a]);
        }
    }
    gpu::event_destroy(e0); gpu::event_destroy(e1);
    for (gpu::dptr q : {dx, tmp, y}) gpu::release(q);
    for (auto& l : layers) l.p.rel();
}

int main(int argc, char** argv) {
    const char* ck = nullptr;
    std::string npz = "build\\e2_real.npz";
    int bench = 0;
    std::vector<int> only;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--real" && i + 1 < argc) ck = argv[++i];
        else if (a == "--npz" && i + 1 < argc) npz = argv[++i];
        else if (a == "--bench") { bench = 12; if (i + 1 < argc && argv[i + 1][0] != '-') bench = atoi(argv[++i]); }
        else if (a == "--blocks" && i + 1 < argc) { std::string s = argv[++i]; size_t p = 0; while (p < s.size()) { only.push_back(atoi(s.c_str() + p)); p = s.find(',', p); if (p == std::string::npos) break; p++; } }
        else if (a == "--arms" && i + 1 < argc) {
            const std::string v = argv[++i];
            size_t p = 0;
            while (p <= v.size()) { size_t q = v.find(',', p); if (q == std::string::npos) q = v.size(); g_extra_arms.push_back(v.substr(p, q - p)); p = q + 1; }
        }
        else if (a == "--bench-b" && i + 1 < argc) { g_bench_b.clear(); for (const char* q = argv[++i]; *q; q++) if (*q >= '1' && *q <= '4') g_bench_b.push_back(*q - '0'); }
        else if (a == "--no-synth") g_no_synth = true;
        else { printf("unknown argument %s\n", a.c_str()); return 2; }
    }
    gpu::init();
    if (!g_no_synth) { synthetic(); skip_heavy(); }
    if (ck) real(ck, npz, only, bench);
    printf("%d checks, %d failures\n%s\n", checks, fails, fails ? "SOME FAILED" : "ALL: PASS");
    return fails ? 1 : 0;
}
