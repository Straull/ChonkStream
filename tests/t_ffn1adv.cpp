// t_ffn1adv — the single-launch FFN (src/gpu/linear.h "SINGLE-LAUNCH FFN") against a HOST model of the mat-vec
// arithmetic, written from the description of kernel C and sharing no code with either GPU kernel:
//   * pre = W1 x from gpu::mv must equal the host model bit for bit (this validates the host model on the old kernel);
//   * tmp of the single launch must equal tmp of the two-launch ffn() bit for bit; every hidden value must be +0
//     whenever pre is not > 0, must never carry a sign bit, and must be close to (clamp tanh(pre / clamp))^2;
//   * y of BOTH GPU paths must equal the host model applied to the hidden values WITHOUT skipping any column
//     (bit for bit; a NaN must be a NaN in all three).
//   t_ffn1adv.exe                         synthetic fuzz (random shapes, weights over all codes and scale bytes, hidden
//                                         layers that are +0 / denormal / inf / NaN in chosen patterns), negative controls
//   t_ffn1adv.exe --real <ckpt> [--npz F] [--blocks a,b,..]
//                                         + every dense FFN and shared expert of the checkpoint: traced inputs of F
//                                         (default build\e_real.npz), Gaussian inputs, inputs carrying NaN / inf / -0 /
//                                         denormal / huge values, clamps that make the hidden layer denormal, inf or NaN,
//                                         B = 1..4 with unlike rows; the kernel's statistics counters against a host
//                                         count; the row copy (whole and in row ranges) against the host bytes; the
//                                         share of hidden units that are exactly +0
// Prints "ALL: PASS" and returns 0 when every check holds.
#include "../src/gpu/linear.h"
#include "../src/load/ckpt.h"
#include "../src/load/dense.h"
#include "../src/model/npz.h"
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <string>
#include <thread>
#pragma STDC FP_CONTRACT OFF
using namespace nc;

static int fails = 0, checks = 0;
#define EXPECT(c) do { checks++; if (!(c)) { printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); fails++; } } while (0)

struct Rng {
    u64 s;
    explicit Rng(u64 seed) : s(seed ^ 0xD1B54A32D192ED03ull) {}
    u64 next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s * 0x2545F4914F6CDD1Dull; }
    double uni() { return (double)(next() >> 11) / 9007199254740992.0; }
    int below(int n) { return (int)(next() % (u64)n); }
    f32 gauss() { double u = uni() + 1e-300, v = uni(); return (f32)(std::sqrt(-2.0 * std::log(u)) * std::sin(6.283185307179586 * v)); }
};

static u32 bits(f32 v) { u32 u; memcpy(&u, &v, 4); return u; }
static bool is_nan(u32 u) { return (u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu); }

// ------------------------------------------------------------------------------------------------ host model
// E4M3: sign, 4 exponent bits (bias 7), 3 mantissa bits; exponent 0 is subnormal (m / 8 * 2^-6)
static f32 g_e4m3[256];
static void init_tables() {
    for (int b = 0; b < 256; b++) {
        const int e = (b >> 3) & 15, m = b & 7;
        const f32 v = e ? std::ldexp(1.0f + (f32)m / 8.0f, e - 7) : std::ldexp((f32)m / 8.0f, -6);
        g_e4m3[b] = (b & 0x80) ? -v : v;
    }
}
// one output: row r of the FP8 matrix W (row-major host bytes) times x. Per 32-column block four fma chains (column c
// goes to chain c mod 4, increasing c), summed (p0 + p1) + (p2 + p3), times 2^(s - 127) applied as two exact factors;
// the blocks of each group of 32 combined by the xor-butterfly as seen by lane 0; the groups added in order from +0;
// rows wider than segnb blocks are evaluated segment by segment, a later segment adding the earlier result.
static f32 ref_row(const HostMat& W, int r, const f32* x, int segnb) {
    const int nbt = W.cols / 32;
    f32 y = 0.0f;
    for (int c0 = 0; c0 < nbt; c0 += segnb) {
        const int nb = std::min(segnb, nbt - c0), nw = (nb + 31) / 32;
        f32 t = 0.0f;
        for (int k = 0; k < nw; k++) {
            f32 v[32];
            for (int l = 0; l < 32; l++) {
                const int bl = 32 * k + l;
                if (bl >= nb) { v[l] = 0.0f; continue; }
                const int b = c0 + bl;
                const u8* w = W.w.data() + (size_t)r * W.cols + (size_t)32 * b;
                const f32* xx = x + (size_t)32 * b;
                f32 p[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int c = 0; c < 32; c++) p[c & 3] = std::fmaf(g_e4m3[w[c]], xx[c], p[c & 3]);
                const int s = W.s[(size_t)r * nbt + b];
                const f32 f1 = std::ldexp(1.0f, (s >> 1) - 63), f2 = std::ldexp(1.0f, (s - (s >> 1)) - 64);
                f32 q = (p[0] + p[1]) + (p[2] + p[3]);
                q = q * f1;
                v[l] = q * f2;
            }
            for (int o = 16; o > 0; o >>= 1) {
                f32 n[32];
                for (int l = 0; l < 32; l++) n[l] = v[l] + v[l ^ o];
                memcpy(v, n, sizeof(v));
            }
            t = t + v[0];
        }
        y = c0 == 0 ? t : t + y;
    }
    return y;
}
static void ref_mv(const HostMat& W, const f32* x, int segnb, f32* y) {
    const int nt = W.rows * (size_t)W.cols > (1u << 22) ? 4 : 1;
    std::vector<std::thread> th;
    for (int t = 0; t < nt; t++)
        th.emplace_back([&, t] { for (int r = t; r < W.rows; r += nt) y[r] = ref_row(W, r, x, segnb); });
    for (auto& t : th) t.join();
}
// column segmentation of the two-launch mat-vec for this shape at batch B (blocks per segment)
static int seg_blocks(int rows, int cols, int B, bool act) {
    const gpu::MvGeom g = gpu::mv_geom(MatKind::FP8, rows, cols, B);
    int ru = g.RU;
    if (g.R % ru) ru = 1;
    int tmax = gpu::mv_info(MatKind::FP8, B, ru, false).max_threads;
    if (act) tmax = std::min(tmax, gpu::mv_info(MatKind::FP8, B, ru, true).max_threads);
    const int nbt = cols / 32, nseg0 = (nbt + tmax - 1) / tmax;
    return std::min(tmax, ((nbt + nseg0 - 1) / nseg0 + 31) / 32 * 32);
}

// ------------------------------------------------------------------------------------------------ one layer
struct Layer {
    HostMat h1, h2;
    gpu::Mat w1{}, w2r{}, w2c{};
    int D = 0, H = 0;
    void up() { w1 = gpu::mat_upload(h1); w2r = gpu::mat_upload(h2); w2c = gpu::mat_upload_cols(h2); D = h1.cols; H = h1.rows; }
    void rel() { gpu::mat_release(w1); gpu::mat_release(w2r); gpu::mat_release(w2c); }
};
struct Tally {
    long gpu_diff = 0;        // words that differ between the two GPU paths (tmp + y)
    long pre_diff = 0;        // pre: gpu::mv against the host model
    long y_diff = 0;          // y: either GPU path against the host model on the hidden values
    long hid_bad = 0;         // hidden values that break a rule (sign bit, nonzero for pre <= 0, far from the formula)
    long cases = 0, rows = 0;
    u64 hid = 0, hid_zero = 0, hid_neg = 0, hid_nan = 0, hid_inf = 0, hid_den = 0, blk = 0, blk_zero = 0, y_nan = 0;
    void add(const Tally& o) {
        gpu_diff += o.gpu_diff; pre_diff += o.pre_diff; y_diff += o.y_diff; hid_bad += o.hid_bad; cases += o.cases; rows += o.rows;
        hid += o.hid; hid_zero += o.hid_zero; hid_neg += o.hid_neg; hid_nan += o.hid_nan; hid_inf += o.hid_inf; hid_den += o.hid_den;
        blk += o.blk; blk_zero += o.blk_zero; y_nan += o.y_nan;
    }
    bool ok() const { return !gpu_diff && !pre_diff && !y_diff && !hid_bad; }
};
// runs both GPU paths and the host model on x [B][D]; stat >= 0: the single launch counts in that slot.
// fault: linear_tune.ffn1_fault for the single launch (negative controls); host_w2: the matrix the host model uses.
// *nz_row0 receives the number of nonzero hidden values of batch row 0.
static Tally run_case(const Layer& L, const std::vector<f32>& x, int B, f32 clamp, int stat = -1, int fault = 0, const HostMat* host_w2 = nullptr,
                      u64* nz_row0 = nullptr, bool verbose = true) {
    Tally T;
    const int D = L.D, H = L.H;
    const size_t nx = (size_t)B * D, nh = (size_t)B * H;
    gpu::dptr dx = gpu::alloc(nx * 4), t1 = gpu::alloc(nh * 4), t2 = gpu::alloc(nh * 4), y1 = gpu::alloc(nx * 4), y2 = gpu::alloc(nx * 4), pr = gpu::alloc(nh * 4);
    gpu::upload(dx, x.data(), nx * 4);
    gpu::fill8(t2, 0x3C, nh * 4); gpu::fill8(y2, 0xC3, nx * 4);       // stale content must not survive
    gpu::mv(L.w1, dx, pr, B);
    gpu::ffn(L.w1, L.w2r, dx, t1, y1, B, clamp);
    gpu::linear_tune.ffn1_fault = fault;
    gpu::ffn_s(L.w1, L.w2c, dx, t2, y2, B, clamp, stat);
    gpu::linear_tune.ffn1_fault = 0;
    std::vector<f32> pre(nh), ta(nh), tb(nh), ya(nx), yb(nx);
    gpu::download(pre.data(), pr, nh * 4);
    gpu::download(ta.data(), t1, nh * 4); gpu::download(tb.data(), t2, nh * 4);
    gpu::download(ya.data(), y1, nx * 4); gpu::download(yb.data(), y2, nx * 4);
    for (gpu::dptr q : {dx, t1, t2, y1, y2, pr}) gpu::release(q);
    for (size_t i = 0; i < nh; i++) T.gpu_diff += bits(ta[i]) != bits(tb[i]);
    for (size_t i = 0; i < nx; i++) T.gpu_diff += bits(ya[i]) != bits(yb[i]);
    const int seg1 = seg_blocks(H, D, B, false), seg2 = seg_blocks(D, H, B, false);
    std::vector<f32> rp((size_t)H), ry((size_t)D);
    const HostMat& W2 = host_w2 ? *host_w2 : L.h2;
    for (int b = 0; b < B; b++) {
        // pre-activations: host model against gpu::mv
        ref_mv(L.h1, x.data() + (size_t)b * D, seg1, rp.data());
        for (int i = 0; i < H; i++) {
            const u32 g = bits(pre[(size_t)b * H + i]), h = bits(rp[(size_t)i]);
            if (g != h && !(is_nan(g) && is_nan(h))) T.pre_diff++;
        }
        // hidden values (old path; the new one was compared with it above)
        u64 nz = 0;
        for (int i = 0; i < H; i++) {
            const f32 p = pre[(size_t)b * H + i], h = ta[(size_t)b * H + i];
            const u32 u = bits(h);
            T.hid++;
            if (u == 0) T.hid_zero++; else nz++;
            if (u >> 31) T.hid_neg++;
            if (is_nan(u)) T.hid_nan++;
            else if ((u & 0x7FFFFFFFu) == 0x7F800000u) T.hid_inf++;
            else if (u && !(u & 0x7F800000u)) T.hid_den++;
            bool bad = false;
            if (!(p > 0.0f)) bad = u != 0;                                   // pre <= 0 or NaN: exactly +0
            else if (std::isfinite(clamp) && !is_nan(u)) {                   // pre > 0: the formula, in double
                const double c = (double)clamp * std::tanh((double)p / (double)clamp), want = c * c;
                bad = (u >> 31) != 0 || std::fabs((double)h - want) > 1e-5 * want + 1.5e-45;
                if (std::isinf(h)) bad = want < 3.0e38;
            }
            if (bad && verbose && T.hid_bad < 3) printf("  hidden[%d][%d] = %08x for pre %.9g (clamp %g)\n", b, i, u, (double)p, (double)clamp);
            T.hid_bad += bad;
        }
        if (b == 0 && nz_row0) *nz_row0 = nz;
        for (int k = 0; k < H / 32; k++) {
            bool z = true;
            for (int i = 0; i < 32; i++) z = z && bits(ta[(size_t)b * H + 32 * (size_t)k + i]) == 0;
            T.blk++; T.blk_zero += z;
        }
        // outputs: host model on the hidden values, every column included
        ref_mv(W2, ta.data() + (size_t)b * H, seg2, ry.data());
        for (int i = 0; i < D; i++) {
            const u32 h = bits(ry[(size_t)i]);
            for (const std::vector<f32>* y : {&ya, &yb}) {
                const u32 g = bits((*y)[(size_t)b * D + i]);
                if (g != h && !(is_nan(g) && is_nan(h))) {
                    if (verbose && T.y_diff < 3) printf("  y[%d][%d]: %08x (%s) against the host model %08x\n", b, i, g, y == &ya ? "two launches" : "single launch", h);
                    T.y_diff++;
                }
            }
            T.y_nan += is_nan(h);
        }
    }
    T.cases = 1; T.rows = B;
    return T;
}

static HostMat make_fp8(int rows, int cols) {
    HostMat m; m.kind = MatKind::FP8; m.rows = rows; m.cols = cols;
    m.w.assign((size_t)rows * cols, 0); m.s.assign((size_t)rows * (cols / 32), 127);
    return m;
}
static u8 any_code(Rng& r) { u8 c = (u8)r.next(); if ((c & 0x7F) == 0x7F) c ^= 0x08; return c; }

// ------------------------------------------------------------------------------------------------ synthetic fuzz
// W1 = one weight per row on a column of x that selects the row's hidden value class, so the pattern of +0 / positive /
// denormal / inf / NaN hidden values is chosen directly; W2 = every code, scale bytes over the whole range.
static void fuzz() {
    Tally all;
    Rng r(20261221);
    // widths that are and are not multiples of 128 (one phase-2 item covers 128 output rows), hidden widths that are
    // and are not multiples of 1024 (one group), up to the widest supported
    const struct { int D, H; } shapes[] = {{32, 32}, {64, 64}, {96, 96}, {128, 1024}, {160, 1056}, {64, 2048}, {256, 4128}, {96, 12288}, {64, 32768}};
    int sidx = 0;
    for (const auto& sh : shapes) {
        sidx++;
        for (int variant = 0; variant < 6; variant++) {
            Layer L;
            L.h1 = make_fp8(sh.H, sh.D); L.h2 = make_fp8(sh.D, sh.H);
            const int D = sh.D, H = sh.H;
            // hidden pattern: row j of W1 has ONE weight (+1 or -1) on column j mod D; x picks the magnitudes
            for (int j = 0; j < H; j++) {
                bool neg;
                switch (variant) {
                case 0: neg = r.below(100) < 50; break;                       // half +0
                case 1: neg = r.below(100) < 97; break;                       // nearly all +0
                case 2: neg = (j / 32) % 3 != 0; break;                       // whole 32-blocks +0
                case 3: neg = (j / 1024) % 2 == 1 || (j % 32) != (j / 32) % 32; break;   // whole groups +0, else one column per block
                case 4: neg = false; break;                                   // nothing +0
                default: neg = true; break;                                   // everything +0
                }
                L.h1.w[(size_t)j * D + (size_t)(j % D)] = neg ? 0xB8 : 0x38;  // -1.0 / +1.0
            }
            for (auto& v : L.h2.w) v = any_code(r);
            const int smode = variant % 3;
            for (auto& s : L.h2.s) s = smode == 0 ? (u8)(100 + r.below(40)) : smode == 1 ? (u8)r.next() : (u8)(r.below(2) ? r.below(8) : 248 + r.below(8));
            L.up();
            for (int B = 1; B <= 4; B++) {
                // x > 0 everywhere so that the sign of the W1 weight decides; magnitudes and clamps by input class
                const struct { f32 lo, hi, clamp; } in[] = {
                    {0.01f, 4.0f, 16.0f},                                       // ordinary
                    {1e-3f, 1e3f, std::ldexp(1.0f, -73)},                       // hidden = 2^-146 (denormal) wherever pre > 0
                    {1e-3f, 1e3f, std::ldexp(1.0f, -74)},                       // 2^-148
                    {1e-3f, 1e3f, std::ldexp(1.0f, -75)},                       // 2^-150 rounds to +0: everything +0
                    {1e-30f, 1e-18f, 16.0f},                                    // pre tiny: hidden denormal or +0 by underflow
                    {1e19f, 1e30f, 1e30f},                                      // hidden up to inf
                    {0.5f, 2.0f, INFINITY},                                     // hidden NaN wherever pre > 0
                    {1e10f, 1e20f, 3e19f},                                      // hidden ~1e39 overflows or not, inf - inf in y
                };
                for (const auto& ic : in) {
                    std::vector<f32> x((size_t)B * D);
                    for (auto& e : x) e = (f32)std::exp(std::log((double)ic.lo) + r.uni() * (std::log((double)ic.hi) - std::log((double)ic.lo)));
                    if (B > 1 && variant != 5)                                 // unlike rows: one row all zero, one negated
                        for (int c = 0; c < D; c++) { x[(size_t)(B - 1) * D + c] = 0.0f; if (B > 2) x[(size_t)D + c] = -x[(size_t)D + c]; }
                    all.add(run_case(L, x, B, ic.clamp));
                }
            }
            L.rel();
        }
        printf("fuzz shape %d (%d x %d hidden): %ld cases so far, %ld GPU, %ld pre, %ld y, %ld hidden-rule differences\n", sidx, sh.D, sh.H, all.cases,
               all.gpu_diff, all.pre_diff, all.y_diff, all.hid_bad);
        fflush(stdout);
    }
    EXPECT(all.ok());
    EXPECT(all.hid_neg == 0);                       // the activation never returns a negative zero (nor any negative value)
    EXPECT(all.hid_den > 0 && all.hid_inf > 0 && all.hid_nan > 0 && all.y_nan > 0 && all.blk_zero > 0);   // the classes were reached
    printf("fuzz: %ld cases, %ld rows; hidden: %.1f%% +0, %llu denormal, %llu inf, %llu NaN, %llu with a sign bit; %llu NaN outputs; %.1f%% of the 32-blocks all +0\n",
           all.cases, all.rows, 100.0 * (double)all.hid_zero / (double)all.hid, (unsigned long long)all.hid_den, (unsigned long long)all.hid_inf,
           (unsigned long long)all.hid_nan, (unsigned long long)all.hid_neg, (unsigned long long)all.y_nan, 100.0 * (double)all.blk_zero / (double)all.blk);

    // random dense matrices (hidden pattern left to chance), widths that are not multiples of 128
    Tally rnd;
    for (int it = 0; it < 24; it++) {
        const int D = 32 * (1 + r.below(9)), H = 32 * (1 + r.below(80));
        Layer L;
        L.h1 = make_fp8(H, D); L.h2 = make_fp8(D, H);
        for (auto& v : L.h1.w) v = any_code(r);
        for (auto& s : L.h1.s) s = (u8)(118 + r.below(8));
        for (auto& v : L.h2.w) v = any_code(r);
        for (auto& s : L.h2.s) s = (u8)(it % 2 ? r.next() : 110 + r.below(20));
        L.up();
        for (int B = 1; B <= 4; B++) {
            std::vector<f32> x((size_t)B * D);
            for (auto& e : x) e = r.gauss() * 0.1f;
            x[(size_t)r.below(B * D)] = NAN; x[(size_t)r.below(B * D)] = -0.0f; x[(size_t)r.below(B * D)] = INFINITY; x[(size_t)r.below(B * D)] = -INFINITY;
            x[(size_t)r.below(B * D)] = FLT_MAX; x[(size_t)r.below(B * D)] = -FLT_MIN / 8;
            rnd.add(run_case(L, x, B, it % 3 == 0 ? 1e30f : 16.0f));
            std::vector<f32> x2((size_t)B * D);
            for (auto& e : x2) e = r.gauss() * 0.1f;
            rnd.add(run_case(L, x2, B, 16.0f));
        }
        L.rel();
    }
    EXPECT(rnd.ok());
    EXPECT(rnd.hid_neg == 0);
    printf("random matrices: %ld cases, %ld GPU, %ld pre, %ld y, %ld hidden-rule differences\n", rnd.cases, rnd.gpu_diff, rnd.pre_diff, rnd.y_diff, rnd.hid_bad);
}

// ------------------------------------------------------------------------------------------------ negative controls
static void controls() {
    Rng r(77);
    const int D = 128, H = 4096;
    Layer L;
    L.h1 = make_fp8(H, D); L.h2 = make_fp8(D, H);
    for (int j = 0; j < H; j++) L.h1.w[(size_t)j * D + (size_t)(j % D)] = (j % 3) ? 0xB8 : 0x38;
    for (auto& v : L.h2.w) v = any_code(r);
    for (auto& s : L.h2.s) s = (u8)(120 + r.below(8));
    L.up();
    std::vector<f32> x((size_t)D);
    for (auto& e : x) e = 0.5f + (f32)r.uni();
    EXPECT(run_case(L, x, 1, 16.0f).ok());
    // 1: the host model sees ONE weight of W2 changed by one code step, in a column whose hidden value is not zero
    {
        HostMat h2b = L.h2;
        h2b.w[(size_t)5 * H + 0] ^= 0x01;                      // column 0: hidden value > 0 (row 0 of W1 is +1)
        const Tally t = run_case(L, x, 1, 16.0f, -1, 0, &h2b, nullptr, false);
        printf("control 1 (host model with one weight of W2 changed): %ld y words differ, %ld GPU words differ\n", t.y_diff, t.gpu_diff);
        EXPECT(t.y_diff == 2 && t.gpu_diff == 0);              // output 5, both GPU paths
    }
    // 2: the same change in a column whose hidden value is +0 must change nothing (the column does not contribute)
    {
        HostMat h2b = L.h2;
        h2b.w[(size_t)5 * H + 1] ^= 0x01;                      // column 1: hidden +0
        const Tally t = run_case(L, x, 1, 16.0f, -1, 0, &h2b, nullptr, false);
        EXPECT(t.ok());
    }
    // 3: a kernel that also skips denormal hidden values is caught when the hidden layer is denormal
    {
        EXPECT(run_case(L, x, 1, std::ldexp(1.0f, -73)).ok());
        // weights large enough for a denormal hidden value to give nonzero outputs: scale bytes high
        Layer M = L;
        M.h2 = L.h2;
        for (auto& s : M.h2.s) s = 250;
        M.w2r = gpu::mat_upload(M.h2); M.w2c = gpu::mat_upload_cols(M.h2);
        EXPECT(run_case(M, x, 1, std::ldexp(1.0f, -73)).ok());
        const Tally t = run_case(M, x, 1, std::ldexp(1.0f, -73), -1, 1, nullptr, nullptr, false);
        printf("control 3 (denormal hidden values skipped too): %ld GPU words differ, %ld y words differ from the host model\n", t.gpu_diff, t.y_diff);
        EXPECT(t.gpu_diff > 0 && t.y_diff > 0);
        gpu::mat_release(M.w2r); gpu::mat_release(M.w2c);
    }
    // 4: groups added in another order
    {
        const Tally t = run_case(L, x, 1, 16.0f, -1, 2, nullptr, nullptr, false);
        printf("control 4 (groups of 1024 hidden units added in reverse order): %ld GPU words differ\n", t.gpu_diff);
        EXPECT(t.gpu_diff > 0 && t.y_diff > 0);
    }
    L.rel();
}

// ------------------------------------------------------------------------------------------------ real checkpoint
static void real(const char* ckdir, const std::string& npzpath, const std::vector<int>& only) {
    Checkpoint ck = Checkpoint::open(ckdir);
    const ModelConfig& c = ck.cfg;
    Npz npz(npzpath);
    const int D = c.dim;
    const f32 clamp = c.act_clamp;
    Tally all;
    double zsum[2] = {0, 0};
    int zn[2] = {0, 0};
    size_t tested = 0;
    for (int b = 0; b < c.n_blocks; b++) {
        const char f = c.blocks[(size_t)b].ffn;
        if (f != '-' && f != 'E') continue;
        if (!only.empty() && std::find(only.begin(), only.end(), b) == only.end()) continue;
        Layer L;
        {
            BlockHost hb = load_block(ck, b);
            L.h1 = std::move(f == '-' ? hb.ffn.w1 : hb.moe.sw1);
            L.h2 = std::move(f == '-' ? hb.ffn.w2 : hb.moe.sw2);
        }
        if (L.h1.kind != MatKind::FP8 || L.h2.kind != MatKind::FP8) { printf("block %d: FFN matrices are not FP8\n", b); EXPECT(false); continue; }
        L.up();
        const std::string key = "b" + std::to_string(b) + ".f";
        if (!npz.has(key)) { printf("block %d: no %s in %s\n", b, key.c_str(), npzpath.c_str()); EXPECT(false); L.rel(); continue; }
        const std::vector<f32> F = npz.read_f32(key);
        const int T = (int)(F.size() / (size_t)D);
        auto row = [&](int t) { return std::vector<f32>(F.begin() + (size_t)t * D, F.begin() + (size_t)(t + 1) * D); };
        Rng r(1000 + (u64)b);
        Tally lt, traced;
        // 1. traced inputs, statistics slot b: the kernel's counters against the host count
        gpu::ffn_cols_stats_reset();
        u64 nz_host = 0, runs = 0;
        for (int t = 0; t < T; t += 2) {
            u64 nz = 0;
            traced.add(run_case(L, row(t), 1, clamp, b, 0, nullptr, &nz));
            nz_host += nz; runs++;
        }
        {
            const gpu::FfnColsStats st = gpu::ffn_cols_stats();
            EXPECT(st.wait_errors == 0);
            EXPECT(st.slots[(size_t)b * 2] == nz_host && st.slots[(size_t)b * 2 + 1] == runs * (u64)L.H);
            if (st.slots[(size_t)b * 2] != nz_host) printf("  block %d: counter %llu, host count %llu\n", b, (unsigned long long)st.slots[(size_t)b * 2], (unsigned long long)nz_host);
        }
        lt.add(traced);
        double rms = 0;
        for (int i = 0; i < D; i++) rms += (double)F[(size_t)i] * F[(size_t)i];
        rms = std::sqrt(rms / D);
        // 2. Gaussian inputs at three magnitudes
        for (f32 sc : {0.25f, 1.0f, 4.0f}) {
            std::vector<f32> x((size_t)D);
            for (auto& e : x) e = r.gauss() * (f32)rms * sc;
            lt.add(run_case(L, x, 1, clamp));
        }
        // 3. a traced row carrying special values
        const f32 fin[] = {-0.0f, FLT_MIN / 4, -FLT_MIN / 4, std::ldexp(1.0f, -149), FLT_MAX, -FLT_MAX, 1e30f, -1e30f};
        const f32 nonfin[] = {NAN, INFINITY, -INFINITY, -NAN};
        for (int v = 0; v < 4; v++) {
            std::vector<f32> x = row(r.below(T));
            for (int k = 0; k < 24; k++) {
                const int i = r.below(D);
                x[(size_t)i] = v == 0 ? fin[r.below(4)] : v == 1 ? fin[4 + r.below(4)] : v == 2 ? nonfin[r.below(4)] : (r.below(2) ? fin[r.below(8)] : nonfin[r.below(4)]);
            }
            lt.add(run_case(L, x, 1, clamp));
        }
        // 4. degenerate inputs
        {
            std::vector<f32> z((size_t)D, 0.0f), mz((size_t)D, -0.0f), hot((size_t)D, 0.0f), hot2((size_t)D, 0.0f), neg = row(r.below(T));
            hot[(size_t)r.below(D)] = 1000.0f; hot2[(size_t)r.below(D)] = -1000.0f;
            for (auto& e : neg) e = -e;
            for (const auto* x : {&z, &mz, &hot, &hot2, &neg}) lt.add(run_case(L, *x, 1, clamp));
        }
        // 5. clamps that push the hidden layer to denormal values, to +0 by underflow, to inf and to NaN
        {
            const std::vector<f32> x = row(r.below(T));
            std::vector<f32> xb = x;
            for (auto& e : xb) e *= 1e22f;
            lt.add(run_case(L, x, 1, std::ldexp(1.0f, -73)));
            lt.add(run_case(L, x, 1, std::ldexp(1.0f, -74)));
            lt.add(run_case(L, x, 1, std::ldexp(1.0f, -75)));
            lt.add(run_case(L, xb, 1, 1e30f));
            lt.add(run_case(L, xb, 1, 3e19f));
            lt.add(run_case(L, x, 1, INFINITY));
        }
        // 6. B = 2..4, unlike rows (traced, special values, zero, Gaussian)
        for (int B = 2; B <= 4; B++) {
            std::vector<f32> x((size_t)B * D);
            for (int q = 0; q < B; q++) {
                std::vector<f32> v = row(r.below(T));
                if (q == 1) { for (int k = 0; k < 16; k++) v[(size_t)r.below(D)] = r.below(2) ? nonfin[r.below(4)] : fin[r.below(8)]; }
                if (q == 2) std::fill(v.begin(), v.end(), 0.0f);
                if (q == 3) for (auto& e : v) e = r.gauss() * (f32)rms;
                std::copy(v.begin(), v.end(), x.begin() + (size_t)q * D);
            }
            u64 nz = 0;
            gpu::ffn_cols_stats_reset();
            lt.add(run_case(L, x, B, clamp, b, 0, nullptr, &nz));
            const gpu::FfnColsStats st = gpu::ffn_cols_stats();
            EXPECT(st.slots[(size_t)b * 2] == nz && st.slots[(size_t)b * 2 + 1] == (u64)L.H);       // batch row 0 is what is counted
        }
        // 7. the row copy of the column-stored matrix: whole, and the row ranges of a 16 MB cap
        {
            const size_t nb = L.h2.w.size(), ns = L.h2.s.size();
            gpu::dptr dst = gpu::alloc(gpu::mat_cols_rows_bytes(L.w2c));
            const gpu::Mat v = gpu::mat_cols_to_rows(L.w2c, dst);
            std::vector<u8> got(nb + ns);
            gpu::download(got.data(), v.w, nb); gpu::download(got.data() + nb, v.s, ns);
            EXPECT(memcmp(got.data(), L.h2.w.data(), nb) == 0 && memcmp(got.data() + nb, L.h2.s.data(), ns) == 0);
            const int cr = std::max(32, (int)((((size_t)16 << 20) - 256) / ((size_t)L.h2.cols + (size_t)L.h2.cols / 32)) / 32 * 32);
            for (int r0 = 0; r0 < L.h2.rows; r0 += cr) {
                const int nr = std::min(cr, L.h2.rows - r0);
                gpu::fill8(dst, 0xEE, gpu::mat_cols_rows_bytes(L.w2c, nr));
                const gpu::Mat vr = gpu::mat_cols_to_rows(L.w2c, dst, r0, nr);
                const size_t cb = (size_t)nr * L.h2.cols, cs = cb / 32;
                gpu::download(got.data(), vr.w, cb); gpu::download(got.data() + cb, vr.s, cs);
                EXPECT(vr.rows == nr && vr.cols == L.h2.cols && memcmp(got.data(), L.h2.w.data() + (size_t)r0 * L.h2.cols, cb) == 0 &&
                       memcmp(got.data() + cb, L.h2.s.data() + (size_t)r0 * (L.h2.cols / 32), cs) == 0);
            }
            gpu::release(dst);
        }
        const double zf = (double)traced.hid_zero / (double)traced.hid;
        zsum[f == '-' ? 0 : 1] += zf; zn[f == '-' ? 0 : 1]++;
        printf("block %2d %s %5d: %2ld traced rows %.3f of the hidden units +0 (%.4f of the 32-blocks all +0); %3ld cases: %ld GPU, %ld pre, %ld y, %ld hidden-rule "
               "differences; hidden %llu denormal %llu inf %llu NaN %llu signed; %llu NaN outputs\n", b, f == '-' ? "dense " : "shared", L.H, traced.cases, zf,
               (double)traced.blk_zero / (double)traced.blk, lt.cases, lt.gpu_diff, lt.pre_diff, lt.y_diff, lt.hid_bad, (unsigned long long)lt.hid_den,
               (unsigned long long)lt.hid_inf, (unsigned long long)lt.hid_nan, (unsigned long long)lt.hid_neg, (unsigned long long)lt.y_nan);
        fflush(stdout);
        EXPECT(lt.ok());
        EXPECT(lt.hid_neg == 0);
        all.add(lt);
        tested++;
        L.rel();
    }
    const gpu::FfnColsStats st = gpu::ffn_cols_stats();
    EXPECT(st.wait_errors == 0);
    printf("real: %zu layers, %ld cases, %ld rows: %ld GPU, %ld pre, %ld y, %ld hidden-rule differences; traced rows of %s: dense %.1f%% of the hidden units +0 "
           "(%d layers), shared %.1f%% (%d layers)\n", tested, all.cases, all.rows, all.gpu_diff, all.pre_diff, all.y_diff, all.hid_bad, npzpath.c_str(),
           zn[0] ? 100.0 * zsum[0] / zn[0] : 0.0, zn[0], zn[1] ? 100.0 * zsum[1] / zn[1] : 0.0, zn[1]);
}

int main(int argc, char** argv) {
    const char* ck = nullptr;
    std::string npz = "build\\e_real.npz";
    std::vector<int> only;
    bool synth = true;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--real" && i + 1 < argc) ck = argv[++i];
        else if (a == "--npz" && i + 1 < argc) npz = argv[++i];
        else if (a == "--no-synth") synth = false;
        else if (a == "--blocks" && i + 1 < argc) { const std::string s = argv[++i]; size_t p = 0; while (p < s.size()) { only.push_back(atoi(s.c_str() + p)); p = s.find(',', p); if (p == std::string::npos) break; p++; } }
        else { printf("unknown argument %s\n", a.c_str()); return 2; }
    }
    init_tables();
    gpu::init();
    if (synth) { fuzz(); controls(); }
    if (ck) real(ck, npz, only);
    printf("%d checks, %d failures\n%s\n", checks, fails, fails ? "SOME FAILED" : "ALL: PASS");
    return fails ? 1 : 0;
}
