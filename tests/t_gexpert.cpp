// t_gexpert — self-checking test + benchmark of src/gpu/expert (routed MXFP4 experts resident in VRAM).
//   t_gexpert.exe                 functional tests, real-checkpoint test, benchmark (600 Nano experts = 2.0 GB of VRAM)
//   t_gexpert.exe --no-bench      functional tests + real-checkpoint test only
//   t_gexpert.exe --no-real       skip the real-checkpoint test
//   t_gexpert.exe --bench-only    benchmark only
//   t_gexpert.exe --adv-only      the adversarial tests only (plus the real-checkpoint read they need)
//   t_gexpert.exe --sweep         benchmark a grid of launch geometries and kernel variants (development aid; prints,
//                                 does not judge). --sweep1 / --sweep2 / --sweep3 = phase 1 / phase 2 / variants only
// Prints "ALL: PASS" and returns 0 when every check passed.
#include "../src/common/base.h"
#include "../src/gpu/cuda.h"
#include "../src/gpu/expert.h"
#include <algorithm>
#include <filesystem>
#include <process.h>
#include <functional>
using namespace nc;

static int g_fails = 0;
#define EXPECT(c) do { if (!(c)) { printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); g_fails++; } } while (0)

// ------------------------------------------------------------------------------------------- random numbers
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
    u32 below(u32 n) { return (u32)(next() >> 33) % n; }
    f32 uni() { return (f32)((double)(next() >> 11) / 9007199254740992.0 * 2.0 - 1.0); }   // [-1, 1)
};

// ------------------------------------------------------------------------------------------- record layout
struct Dims {
    int latent, hidden;
    size_t w1c() const { return 0; }
    size_t w1s() const { return (size_t)hidden * (latent / 2); }
    size_t w2c() const { return w1s() + (size_t)hidden * (latent / 32); }
    size_t w2s() const { return w2c() + (size_t)latent * (hidden / 2); }
    size_t bytes() const { return w2s() + (size_t)latent * (hidden / 32); }
};

// One packed MXFP4 matrix [rows][cols]: random codes and scale bytes.
//  dense rows (3 of 4): every 8th block (random) has only +-0 codes and ANY scale byte 0..255 (0 and 255 included);
//                       the other blocks have uniformly random codes and scale = row base +- 3
//  sparse rows (1 of 4): +-0 codes with arbitrary scale bytes everywhere except 1..3 random blocks with random codes
//                        and a scale byte anywhere in [wide_lo, wide_hi]
static void fill_matrix(u8* codes, u8* scales, int rows, int cols, Rng& rng, int base_lo, int base_hi, int wide_lo, int wide_hi) {
    const int nb = cols / 32;
    for (int r = 0; r < rows; r++) {
        u8* c = codes + (size_t)r * (cols / 2);
        u8* s = scales + (size_t)r * nb;
        const bool sparse = (r & 3) == 3;
        const int base = base_lo + (int)rng.below((u32)(base_hi - base_lo + 1));
        for (int j = 0; j < nb; j++) {
            const bool zero = sparse || rng.below(8) == 0;
            if (zero) {
                for (int i = 0; i < 16; i++) c[16 * j + i] = (u8)(rng.next() & 0x88);     // +-0 nibbles
                const u32 pick = rng.below(8);
                s[j] = pick == 0 ? 0 : pick == 1 ? 255 : (u8)rng.below(256);
            } else {
                for (int i = 0; i < 16; i++) c[16 * j + i] = (u8)rng.next();
                s[j] = (u8)(base - 3 + (int)rng.below(7));
            }
        }
        if (sparse) {
            const int cnt = 1 + (int)rng.below(3);
            for (int k = 0; k < cnt; k++) {
                const int j = (int)rng.below((u32)nb);
                for (int i = 0; i < 16; i++) c[16 * j + i] = (u8)rng.next();
                c[16 * j + rng.below(16)] |= 0x02;                                       // at least one non-zero code
                s[j] = (u8)(wide_lo + (int)rng.below((u32)(wide_hi - wide_lo + 1)));
            }
        }
    }
}

// style 0: both matrices random. style 1: W1 random, W2 = selector (row i has the single weight 1.0 at column
// (i * 37 + shift) % hidden), which exposes individual activated hidden values in z (isolates phase 1 + activation).
static std::vector<u8> make_record(const Dims& d, u64 seed, int style, int shift = 0) {
    std::vector<u8> rec(d.bytes());
    Rng rng(seed);
    fill_matrix(rec.data() + d.w1c(), rec.data() + d.w1s(), d.hidden, d.latent, rng, 112, 128, 60, 180);
    if (style == 0) {
        fill_matrix(rec.data() + d.w2c(), rec.data() + d.w2s(), d.latent, d.hidden, rng, 100, 140, 0, 200);
    } else {
        u8* c = rec.data() + d.w2c();
        u8* s = rec.data() + d.w2s();
        const int nb = d.hidden / 32;
        for (int i = 0; i < d.latent; i++) {
            for (int k = 0; k < d.hidden / 2; k++) c[(size_t)i * (d.hidden / 2) + k] = (u8)(rng.next() & 0x88);
            for (int j = 0; j < nb; j++) s[(size_t)i * nb + j] = (u8)rng.below(256);
            const int col = (int)(((u64)i * 37 + (u64)shift) % (u64)d.hidden);
            u8& byte = c[(size_t)i * (d.hidden / 2) + (col >> 1)];
            byte = (col & 1) ? (u8)((byte & 0x0F) | 0x20) : (u8)((byte & 0xF0) | 0x02);   // code 2 = +1.0
            s[(size_t)i * nb + (col >> 5)] = 127;
        }
    }
    return rec;
}

// ------------------------------------------------------------------------------------------- scalar reference
// Exact weight as a double, written from spec 05 §3.2 with base.h's decoders. mxfp4_weight() is used directly except for
// scale byte 255, where its fp32 scale 2^128 is +inf (and 0 * inf = NaN for a zero code): there the same formula is
// evaluated in double.
static double ref_weight(const u8* row_codes, const u8* row_scales, size_t c) {
    const u8 sb = row_scales[c >> 5];
    if (sb == 255) return (double)mxfp4_code_to_f32(mxfp4_get_code(row_codes, c)) * std::ldexp(1.0, 128);
    return (double)mxfp4_weight(row_codes, row_scales, c);
}

static const double EPS_H = 5e-7;     // fp32 accumulation error of one W1 row, relative to sum |w x|
static const double EPS_G = 1e-6;     // tanh / square rounding, relative to g
static const double EPS_Z = 1e-6;     // fp32 accumulation error of one W2 row, relative to sum |w| g

struct RefOut {
    std::vector<double> y, tol, l1;   // [B][latent]: W2 act(W1 r[b]) ; error bound ; sum_j |W2| g
    double zero_frac = 0, sat_frac = 0;
};

// y[b] = W2 act(W1 r[b]) for one record and B input rows, in double, straight from spec 05 §4.5.
static RefOut ref_expert(const Dims& d, const u8* rec, const f32* r, int B, f32 clamp) {
    const int L = d.latent, H = d.hidden;
    RefOut o;
    o.y.assign((size_t)B * L, 0.0); o.tol.assign((size_t)B * L, 0.0); o.l1.assign((size_t)B * L, 0.0);
    std::vector<f32> g((size_t)B * H);
    std::vector<double> dg((size_t)B * H), wrow((size_t)std::max(L, H));
    size_t zeros = 0, sat = 0;
    for (int j = 0; j < H; j++) {
        const u8* rc = rec + d.w1c() + (size_t)j * (L / 2);
        const u8* rs = rec + d.w1s() + (size_t)j * (L / 32);
        for (int c = 0; c < L; c++) wrow[c] = ref_weight(rc, rs, (size_t)c);
        for (int b = 0; b < B; b++) {
            double h = 0, l1 = 0;
            for (int c = 0; c < L; c++) { const double t = wrow[c] * (double)r[(size_t)b * L + c]; h += t; l1 += std::fabs(t); }
            const f32 gv = clamped_relu2((f32)h, clamp);
            g[(size_t)b * H + j] = gv;
            // |act'| <= 2 * clamp * max(tanh * sech^2) = 0.77 * clamp
            dg[(size_t)b * H + j] = 0.77 * (double)clamp * (EPS_H * l1 + 1e-44) + EPS_G * (double)gv;
            zeros += gv == 0.0f;
            sat += gv > 0.99f * clamp * clamp;
        }
    }
    for (int i = 0; i < L; i++) {
        const u8* rc = rec + d.w2c() + (size_t)i * (H / 2);
        const u8* rs = rec + d.w2s() + (size_t)i * (H / 32);
        for (int j = 0; j < H; j++) wrow[j] = ref_weight(rc, rs, (size_t)j);
        for (int b = 0; b < B; b++) {
            double y = 0, a = 0, t = 0;
            for (int j = 0; j < H; j++) {
                const double w = wrow[j];
                y += w * (double)g[(size_t)b * H + j];
                a += std::fabs(w) * (double)g[(size_t)b * H + j];
                t += std::fabs(w) * dg[(size_t)b * H + j];
            }
            o.y[(size_t)b * L + i] = y; o.l1[(size_t)b * L + i] = a; o.tol[(size_t)b * L + i] = t + EPS_Z * a;
        }
    }
    o.zero_frac = (double)zeros / ((double)B * H);
    o.sat_frac = (double)sat / ((double)B * H);
    return o;
}

// ------------------------------------------------------------------------------------------- test fixture
struct Fixture {
    Dims d{};
    int top_k = 0, n_slots = 0, B = gpu::EXPERT_MAX_B;
    f32 clamp = 16.0f;
    gpu::ExpertSlab* slab = nullptr;
    std::vector<std::vector<u8>> recs;      // host copy of every slot
    std::vector<f32> r;                     // [B][latent]
    std::vector<RefOut> refs;               // per slot, for all B rows of r
    gpu::dptr dr = 0, dr_off = 0, dz = 0;   // dr_off: the same r at a 4-byte (not 16-byte) aligned address
    static constexpr int GUARD = 64;
};

static void make_inputs(Fixture& f, u64 seed) {
    Rng rng(seed);
    const int L = f.d.latent;
    f.r.resize((size_t)f.B * L);
    for (int b = 0; b < f.B; b++)
        for (int c = 0; c < L; c++) {
            f32 v = rng.uni();
            if (b == 1) v *= 0.02f;                                  // small inputs: quadratic region of the activation
            if (b == 2 && ((c >> 5) & 1)) v = 0.0f;                  // whole zero blocks
            if (b == 3) v *= 6.0f;                                   // large inputs: saturation
            f.r[(size_t)b * L + c] = v;
        }
}

static Fixture make_fixture(int latent, int hidden, int top_k, int n_slots, u64 seed, const gpu::ExpertTune* tune, int n_selector, int chunk_slots = 0) {
    Fixture f;
    f.d = {latent, hidden}; f.top_k = top_k; f.n_slots = n_slots;
    EXPECT(gpu::expert_record_bytes(latent, hidden) == f.d.bytes());
    f.slab = gpu::slab_create_dims(latent, hidden, top_k, n_slots, tune, chunk_slots);
    EXPECT(gpu::slab_slots(f.slab) == n_slots && gpu::slab_record_bytes(f.slab) == f.d.bytes() && gpu::slab_top_k(f.slab) == top_k);
    make_inputs(f, seed ^ 0x5555);
    for (int s = 0; s < n_slots; s++) {
        const int style = s < n_selector ? 1 : 0;
        f.recs.push_back(make_record(f.d, seed * 1000 + (u64)s, style, s * 613));
        EXPECT(!gpu::slab_filled(f.slab, s));
        gpu::slab_upload(f.slab, s, f.recs.back().data());
        EXPECT(gpu::slab_filled(f.slab, s));
        f.refs.push_back(ref_expert(f.d, f.recs.back().data(), f.r.data(), f.B, f.clamp));
    }
    f.dr = gpu::upload_new(f.r);
    const gpu::dptr base = gpu::alloc(f.r.size() * 4 + 16);
    gpu::upload(base + 4, f.r.data(), f.r.size() * 4);
    f.dr_off = base;                                                 // released as base, used as base + 4
    f.dz = gpu::alloc(((size_t)f.B * latent + Fixture::GUARD) * 4);
    return f;
}
static void free_fixture(Fixture& f) {
    gpu::sync();
    gpu::slab_free(f.slab);
    gpu::release(f.dr); gpu::release(f.dr_off); gpu::release(f.dz);
}

struct CaseResult { double ratio = 0, rel = 0; bool ok = true; };

// Runs experts_run on rows [row0, row0 + B) of the fixture's inputs and compares with the reference.
//  ratio = max |z - ref| / bound (must be <= 1) ; rel = max |z - ref| / sum_k |w_k| sum_j |W2| g over the outputs whose
//  bound is below 1e-4 of that L1 norm (the others are dominated by the conditioning of the activation input)
static CaseResult run_case(Fixture& f, int B, int row0, const int* n, const int* slots, const f32* weights, bool unaligned,
                           const std::function<void()>& between = nullptr) {
    const int L = f.d.latent, K = f.top_k;
    const size_t zn = (size_t)B * L;
    gpu::fill8(f.dz, 0xFF, (zn + Fixture::GUARD) * 4);              // NaN prefill, guard included
    const gpu::dptr rp = (unaligned ? f.dr_off + 4 : f.dr) + (size_t)row0 * L * 4;
    gpu::experts_run(f.slab, rp, f.dz, B, n, slots, weights, f.clamp);
    if (between) between();                                          // e.g. slab_shrink while the kernels may still be queued
    std::vector<f32> z = gpu::download_vec<f32>(f.dz, zn + Fixture::GUARD);
    CaseResult cr;
    for (size_t i = zn; i < zn + Fixture::GUARD; i++)
        if (f32_bits(z[i]) != 0xFFFFFFFFu) { cr.ok = false; printf("  guard word %zu overwritten\n", i - zn); break; }
    for (int b = 0; b < B; b++)
        for (int i = 0; i < L; i++) {
            double ref = 0, tol = 1e-40, l1 = 0;
            for (int k = 0; k < n[b]; k++) {
                const RefOut& o = f.refs[slots[(size_t)b * K + k]];
                const double w = (double)weights[(size_t)b * K + k];
                const size_t at = (size_t)(row0 + b) * L + i;
                ref += w * o.y[at]; tol += std::fabs(w) * o.tol[at]; l1 += std::fabs(w) * o.l1[at];
            }
            const double got = (double)z[(size_t)b * L + i];
            double err = std::fabs(got - ref);
            if (!(got == got)) err = 1e300;
            if (n[b] == 0 && f32_bits(z[(size_t)b * L + i]) != 0) err = 1e300;      // must be exactly +0
            cr.ratio = std::max(cr.ratio, err / tol);
            if (l1 > 0 && tol <= 1e-4 * l1) cr.rel = std::max(cr.rel, err / l1);     // informative, well-conditioned outputs only
        }
    cr.ok = cr.ok && cr.ratio <= 1.0;
    return cr;
}

struct SuiteResult { int cases = 0, failed = 0; double ratio = 0, rel = 0; };

// A battery of pair lists: B = 1..4, n[b] from 0 to top_k, repeated slots, negative / zero weights, garbage in the
// unused entries of the [B][top_k] arrays, unaligned r.
static SuiteResult run_suite(Fixture& f, u64 seed, int n_random, bool quiet = false) {
    SuiteResult sr;
    Rng rng(seed);
    const int K = f.top_k, MB = gpu::EXPERT_MAX_B;
    std::vector<int> n(MB), slots((size_t)MB * K);
    std::vector<f32> w((size_t)MB * K);
    auto garbage = [&] {
        for (auto& s : slots) s = -12345;
        for (auto& x : w) x = bits_f32(0x7FC00000u);
    };
    auto go = [&](int B, int row0, bool unaligned) {
        CaseResult cr = run_case(f, B, row0, n.data(), slots.data(), w.data(), unaligned);
        sr.cases++; sr.ratio = std::max(sr.ratio, cr.ratio); sr.rel = std::max(sr.rel, cr.rel);
        if (!cr.ok) sr.failed++;
        if (!cr.ok && !quiet) {
            printf("  case FAILED: B=%d row0=%d n=[", B, row0);
            for (int b = 0; b < B; b++) printf("%d%s", n[b], b + 1 < B ? "," : "");
            printf("] ratio=%.3g rel=%.3g\n", cr.ratio, cr.rel);
        }
    };
    auto rnd_w = [&] { return rng.uni() * 1.5f + 0.5f; };            // [-1, 2): negative weights included
    for (int B = 1; B <= MB; B++) {
        // (a) every row full, distinct slots where possible
        garbage();
        for (int b = 0; b < B; b++) { n[b] = K; for (int k = 0; k < K; k++) { slots[(size_t)b * K + k] = (int)rng.below((u32)f.n_slots); w[(size_t)b * K + k] = rnd_w(); } }
        go(B, 0, false);
        go(B, 0, true);
        // (b) no pair at all
        garbage();
        for (int b = 0; b < B; b++) n[b] = 0;
        go(B, 0, false);
        // (c) one pair per row, all rows the same slot ; weight 0 on one row
        garbage();
        for (int b = 0; b < B; b++) { n[b] = 1; slots[(size_t)b * K] = f.n_slots - 1; w[(size_t)b * K] = b == 1 ? 0.0f : 1.0f; }
        go(B, MB - B, false);
        // (d) the same slot repeated top_k times in a row, empty rows in between
        garbage();
        for (int b = 0; b < B; b++) {
            n[b] = (b & 1) ? 0 : K;
            for (int k = 0; k < n[b]; k++) { slots[(size_t)b * K + k] = b % f.n_slots; w[(size_t)b * K + k] = rnd_w(); }
        }
        go(B, 0, false);
        // (e) first row empty, the others partially filled
        garbage();
        for (int b = 0; b < B; b++) {
            n[b] = b == 0 ? 0 : 1 + (int)rng.below((u32)K);
            for (int k = 0; k < n[b]; k++) { slots[(size_t)b * K + k] = (int)rng.below((u32)f.n_slots); w[(size_t)b * K + k] = rnd_w(); }
        }
        go(B, 0, B > 1);
        // (f) random
        for (int it = 0; it < n_random; it++) {
            garbage();
            for (int b = 0; b < B; b++) {
                n[b] = (int)rng.below((u32)K + 1);
                for (int k = 0; k < n[b]; k++) { slots[(size_t)b * K + k] = (int)rng.below((u32)f.n_slots); w[(size_t)b * K + k] = rnd_w(); }
            }
            go(B, (int)rng.below((u32)(MB - B + 1)), (it & 1) != 0);
        }
    }
    return sr;
}

static bool report_suite(const char* name, const Fixture& f, const SuiteResult& sr) {
    const gpu::ExpertTune& t = gpu::slab_tune(f.slab);
    double zf = 0;
    for (auto& o : f.refs) zf += o.zero_frac;
    const bool ok = sr.failed == 0 && sr.cases > 0;
    printf("%-34s latent %5d hidden %5d top_k %2d | R1 %2d/%d R2 %2d/%d x%d %s dec%d | %3d cases, max err/bound %.3f, max err/L1 %.2e, zero g %.0f%% : %s\n",
           name, f.d.latent, f.d.hidden, f.top_k, t.r1, t.ru1, t.r2, t.ru2, t.pl2, t.pairs_by_value ? "byval " : "upload", t.dec, sr.cases, sr.ratio, sr.rel,
           100.0 * zf / (double)f.refs.size(), ok ? "PASS" : "FAIL");
    if (!ok) g_fails++;
    return ok;
}

// slab_shrink (giving VRAM back to growing attention caches): a slab of 10 Nano-sized slots in chunks of 4
// ([0,4) [4,8) [8,10)). The remaining slots keep their content and results; a run queued just before the shrink still
// reads the released records correctly (slab_shrink synchronises first); the accounting is exact; the released slots
// die (die_tests 16..18).
static void shrink_test() {
    const int L = 768, H = 4096, K = 10, N = 10, CH = 4;
    Fixture f = make_fixture(L, H, K, N, 31337, nullptr, 3, CH);
    const size_t stride = (f.d.bytes() + 255) & ~(size_t)255;
    bool ok = gpu::slab_chunk_slots(f.slab) == CH && gpu::slab_bytes(f.slab) == (size_t)N * stride;
    ok = ok && gpu::slab_shrink_target(f.slab, 0) == N && gpu::slab_shrink_target(f.slab, 1) == 8 &&
         gpu::slab_shrink_target(f.slab, 2 * stride) == 8 && gpu::slab_shrink_target(f.slab, 2 * stride + 1) == 4 &&
         gpu::slab_shrink_target(f.slab, (size_t)N * stride) == 0 && gpu::slab_shrink_target(f.slab, (size_t)N * stride + 1) == 0;
    SuiteResult s0 = run_suite(f, 501, 4, true);
    // a run that uses slots 9 and 8 (released below) and 0..3 (kept), queued right before the shrink
    std::vector<int> n(gpu::EXPERT_MAX_B, 0), slots((size_t)gpu::EXPERT_MAX_B * K, 0);
    std::vector<f32> w((size_t)gpu::EXPERT_MAX_B * K, 0.0f);
    n[0] = 6; n[1] = 2;
    const int sl[8] = {9, 8, 0, 1, 2, 3, 9, 4};
    for (int k = 0; k < 6; k++) { slots[(size_t)k] = sl[k]; w[(size_t)k] = 0.25f + 0.1f * (f32)k; }
    slots[(size_t)K] = sl[6]; slots[(size_t)K + 1] = sl[7]; w[(size_t)K] = 1.0f; w[(size_t)K + 1] = -0.5f;
    size_t freed = 0;
    const size_t free0 = gpu::mem_free();
    CaseResult cq = run_case(f, 2, 0, n.data(), slots.data(), w.data(), false, [&] { freed = gpu::slab_shrink(f.slab, 8); });
    const size_t free1 = gpu::mem_free();
    ok = ok && cq.ok && freed == 2 * stride && gpu::slab_slots(f.slab) == 8 && gpu::slab_bytes(f.slab) == 8 * stride;
    for (int sidx = 0; sidx < 8; sidx++) ok = ok && gpu::slab_filled(f.slab, sidx);
    // the remaining slots: the whole battery again (slot numbers < 8 only)
    f.n_slots = 8;
    SuiteResult s1 = run_suite(f, 502, 4, true);
    // no-op and the next chunk boundary
    const size_t f_noop = gpu::slab_shrink(f.slab, 8) + gpu::slab_shrink(f.slab, 100);
    const size_t f4 = gpu::slab_shrink(f.slab, 4);
    f.n_slots = 4;
    SuiteResult s2 = run_suite(f, 503, 4, true);
    // release everything that is left
    const size_t f0 = gpu::slab_shrink(f.slab, 0);
    ok = ok && s0.failed == 0 && s1.failed == 0 && s2.failed == 0 && f_noop == 0 && f4 == 4 * stride && f0 == 4 * stride &&
         gpu::slab_slots(f.slab) == 0 && gpu::slab_bytes(f.slab) == 0 && gpu::slab_shrink_target(f.slab, 1) == 0;
    printf("slab_shrink (10 Nano slots in chunks of 4): run queued before the shrink err/bound %.3f; released %zu + %zu + %zu bytes (driver free "
           "VRAM +%.1f MB at the first); suites before / after (8 slots) / after (4 slots): %d/%d/%d cases, %d/%d/%d failed : %s\n",
           cq.ratio, freed, f4, f0, ((double)free1 - (double)free0) / 1048576.0, s0.cases, s1.cases, s2.cases, s0.failed, s1.failed, s2.failed,
           ok ? "PASS" : "FAIL");
    if (!ok) g_fails++;
    free_fixture(f);
}

static void functional_tests() {
    struct Cfg { const char* name; int latent, hidden, top_k, n_slots, n_sel, n_random; gpu::ExpertTune tune; };
    auto T = [](int r1, int ru1, int r2, int ru2, int byval, int dec, int pl2 = 0) {
        gpu::ExpertTune t; t.r1 = r1; t.ru1 = ru1; t.r2 = r2; t.ru2 = ru2; t.pairs_by_value = byval; t.dec = dec; t.pl2 = pl2; return t;
    };
    const Cfg cfgs[] = {
        {"tiny (defaults)", 32, 64, 4, 16, 3, 12, T(0, 0, 0, 0, -1, 0)},
        {"tiny (upload path, table decode)", 32, 64, 4, 16, 3, 6, T(8, 2, 32, 4, 0, 1, 3)},
        {"odd sizes, partial row groups", 96, 160, 5, 6, 2, 8, T(64, 4, 64, 8, -1, 0)},
        {"odd sizes, R=1, one pair lane", 96, 160, 5, 6, 2, 4, T(1, 1, 1, 1, -1, 0, 1)},
        {"multi-warp rows (34 / 65 blocks)", 1088, 2080, 3, 4, 1, 4, T(8, 2, 4, 2, -1, 0)},
        {"multi-warp rows, upload path", 1088, 2080, 3, 4, 1, 2, T(16, 1, 2, 1, 0, 1, 2)},
        {"Nano (defaults)", 768, 4096, 10, 12, 6, 8, T(0, 0, 0, 0, -1, 0)},
        {"Nano (upload path)", 768, 4096, 10, 12, 6, 2, T(0, 0, 0, 0, 0, 0)},
        {"Nano (table decode, unrolled)", 768, 4096, 10, 12, 6, 2, T(32, 2, 8, 2, -1, 1, 8)},
        {"Nano (arithmetic decode)", 768, 4096, 10, 12, 6, 2, T(8, 1, 2, 2, -1, 2, 1)},
        {"Nano (3 pair lanes)", 768, 4096, 10, 12, 6, 2, T(4, 4, 16, 4, -1, 0, 3)},
        {"tiny (arithmetic decode)", 32, 64, 4, 16, 3, 4, T(4, 4, 2, 1, -1, 2)},
        {"widest W2 rows (1024 threads)", 32, 32768, 2, 3, 1, 2, T(0, 0, 0, 0, -1, 0)},
        {"widest W1 rows (1024 threads)", 32768, 32, 2, 3, 1, 2, T(0, 0, 0, 0, -1, 0)},
    };
    u64 seed = 1;
    for (const Cfg& c : cfgs) {
        Fixture f = make_fixture(c.latent, c.hidden, c.top_k, c.n_slots, seed++, &c.tune, c.n_sel);
        SuiteResult sr = run_suite(f, seed * 77, c.n_random);
        report_suite(c.name, f, sr);
        free_fixture(f);
    }
    {   // slab_create(cfg, n) through the DESIGN.md signature (any type with latent / exp_hidden / top_k)
        struct FakeCfg { int latent = 32, exp_hidden = 64, top_k = 4; } cfg;
        gpu::ExpertSlab* s = gpu::slab_create(cfg, 3);
        EXPECT(gpu::slab_slots(s) == 3 && gpu::slab_record_bytes(s) == 2176 && gpu::slab_top_k(s) == 4);
        gpu::slab_free(s);
    }
    shrink_test();
    // ---- checker self-test: deliberately broken kernels must be reported as wrong
    for (int bug = 1; bug <= 3; bug++) {
        gpu::ExpertTune t; t.bug = bug;
        Fixture f = make_fixture(96, 160, 5, 6, 99, &t, 2);
        SuiteResult sr = run_suite(f, 4242, 4, true);
        const bool caught = sr.failed > 0;
        printf("checker self-test, kernel bug %d (%s): %d of %d cases flagged, max err/bound %.3g : %s\n", bug,
               bug == 1 ? "wrong magnitude for some codes" : bug == 2 ? "single-factor scale" : "nibble order swapped",
               sr.failed, sr.cases, sr.ratio, caught ? "PASS (caught)" : "FAIL (not caught)");
        if (!caught) g_fails++;
        free_fixture(f);
    }
}

// ------------------------------------------------------------------------------------------- invalid input must die
// Child mode (--die N): performs one invalid call; the module must terminate the process with a non-zero exit code.
static int die_child(int which) {
    gpu::init();
    if (which == 6) { gpu::slab_create_dims(48, 64, 4, 2); return 0; }             // latent not a multiple of 32
    gpu::ExpertSlab* s = gpu::slab_create_dims(32, 64, 4, 3, nullptr, 1);       // chunks of one slot (slab_shrink cases)
    std::vector<u8> rec(gpu::slab_record_bytes(s), 0);
    gpu::slab_upload(s, 0, rec.data());
    gpu::slab_upload(s, 1, rec.data());
    gpu::dptr r = gpu::alloc(4 * 32 * 4), z = gpu::alloc(4 * 32 * 4);
    gpu::fill8(r, 0, 4 * 32 * 4);
    int n[5] = {1, 1, 1, 1, 1}, slots[20] = {0};
    f32 w[20] = {0};
    switch (which) {
        case 1: slots[0] = 3; gpu::experts_run(s, r, z, 1, n, slots, w, 16.0f); break;      // slot out of range
        case 2: slots[0] = 2; gpu::experts_run(s, r, z, 1, n, slots, w, 16.0f); break;      // slot never uploaded
        case 3: n[0] = 5; gpu::experts_run(s, r, z, 1, n, slots, w, 16.0f); break;          // n > top_k
        case 4: gpu::experts_run(s, r, z, 5, n, slots, w, 16.0f); break;                    // B > EXPERT_MAX_B
        case 5: gpu::experts_run(s, r, z, 1, n, slots, w, 0.0f); break;                     // clamp
        case 7: gpu::experts_run(s, r + 2, z, 1, n, slots, w, 16.0f); break;                // misaligned r
        case 8: gpu::slab_upload(s, 3, rec.data()); break;                                  // upload out of range
        case 9: gpu::experts_run(s, r, z, 1, n, slots, w, bits_f32(0x7FC00000u)); break;    // clamp NaN
        case 10: slots[0] = -1; gpu::experts_run(s, r, z, 1, n, slots, w, 16.0f); break;    // negative slot
        case 11: n[1] = -1; gpu::experts_run(s, r, z, 2, n, slots, w, 16.0f); break;        // negative n
        case 12: gpu::experts_run(s, r, z + 1, 1, n, slots, w, 16.0f); break;               // misaligned z
        case 13: gpu::experts_run(s, r, z, 1, n, nullptr, w, 16.0f); break;                 // null slots with n > 0
        case 14: slots[4] = 2; gpu::experts_run(s, r, z, 2, n, slots, w, 16.0f); break;     // row 1 (stride top_k) uses an empty slot
        case 15: gpu::experts_run(s, r, z, 0, n, slots, w, 16.0f); break;                   // B = 0
        case 16: gpu::slab_shrink(s, 1); slots[0] = 1; gpu::experts_run(s, r, z, 1, n, slots, w, 16.0f); break;   // released slot
        case 17: gpu::slab_shrink(s, 1); gpu::slab_upload(s, 1, rec.data()); break;          // upload to a released slot
        case 18: { gpu::ExpertSlab* c = gpu::slab_create_dims(32, 64, 4, 6, nullptr, 2); gpu::slab_shrink(c, 3); break; }   // keep not a chunk boundary
        default: break;
    }
    gpu::sync();
    return 0;                                                                               // reaching this is the failure
}
static void die_tests(const char* self) {
    const int NDIE = 18;
    const char* what[NDIE + 1] = {"", "slot out of range", "slot never uploaded", "n[b] > top_k", "B > 4", "clamp = 0", "latent % 32 != 0", "misaligned r", "upload slot out of range",
                                  "clamp NaN", "negative slot", "negative n", "misaligned z", "null slots", "empty slot in row 1", "B = 0",
                                  "slot released by slab_shrink", "upload to a released slot", "slab_shrink not at a chunk boundary"};
    int ok = 0;
    for (int i = 1; i <= NDIE; i++) {
        const std::string num = std::to_string(i);
        const intptr_t rc = _spawnl(_P_WAIT, self, "t_gexpert", "--die", num.c_str(), (const char*)nullptr);
        if (rc == 1) ok++;
        else { printf("invalid input %d (%s): child exit code %lld, expected 1 : FAIL\n", i, what[i], (long long)rc); g_fails++; }
    }
    printf("invalid inputs die with a message (%d cases, see the 'fatal:' lines above): %d/%d : %s\n", NDIE, ok, NDIE, ok == NDIE ? "PASS" : "FAIL");
}

// ------------------------------------------------------------------------------------------- real checkpoint
// Finds `"name":{... "data_offsets":[a,b] ...}` in a safetensors JSON header (no general JSON parser needed here).
static bool header_offsets(const std::string& hdr, const std::string& name, u64* begin, u64* end) {
    const std::string key = "\"" + name + "\"";
    size_t at = hdr.find(key);
    if (at == std::string::npos) return false;
    const size_t close = hdr.find('}', at);
    size_t off = hdr.find("\"data_offsets\"", at);
    if (off == std::string::npos || close == std::string::npos || off > close) return false;
    off = hdr.find('[', off);
    if (off == std::string::npos) return false;
    char* e = nullptr;
    *begin = strtoull(hdr.c_str() + off + 1, &e, 10);
    while (*e == ' ' || *e == ',') e++;
    *end = strtoull(e, nullptr, 10);
    return true;
}

static std::vector<u8> g_real_blob;      // layers.5.experts.0..3 as read by real_test (empty if the checkpoint is absent)

static void real_test() {
    const char* env = getenv("NC_CKPT");
    const std::string dir = env && *env ? env : "<NC_CKPT not set>";
    const Dims d{768, 4096};
    const int NE = 4;
    std::vector<u8> blob;
    std::string where;
    std::error_code ec;
    if (std::filesystem::is_directory(dir, ec)) {
        for (auto& ent : std::filesystem::directory_iterator(dir, ec)) {
            if (ent.path().extension() != ".safetensors") continue;
            FILE* fp = fopen(ent.path().string().c_str(), "rb");
            if (!fp) continue;
            u64 hl = 0;
            if (fread(&hl, 1, 8, fp) == 8 && hl > 0 && hl < ((u64)1 << 28)) {
                std::string hdr((size_t)hl, '\0');
                if (fread(hdr.data(), 1, (size_t)hl, fp) == (size_t)hl) {
                    u64 b0 = 0, e0 = 0;
                    if (header_offsets(hdr, "layers.5.experts.0.w1.weight", &b0, &e0)) {
                        // Each expert must be one contiguous canonical record (w1 codes, w1 scales, w2 codes, w2 scales).
                        // The experts themselves are NOT adjacent to each other (the file is in name order: 0, 1, 10, ...).
                        const char* leaf[4] = {"w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale"};
                        const u64 len[4] = {d.w1s() - d.w1c(), d.w2c() - d.w1s(), d.w2s() - d.w2c(), d.bytes() - d.w2s()};
                        blob.resize((size_t)NE * d.bytes());
                        where = strf("%s (header %llu bytes), data offsets", ent.path().filename().string().c_str(), (unsigned long long)hl);
                        for (int x = 0; x < NE; x++) {
                            u64 first = 0, pos = 0;
                            bool ok = true;
                            for (int t = 0; t < 4 && ok; t++) {
                                u64 b = 0, e = 0;
                                ok = header_offsets(hdr, strf("layers.5.experts.%d.%s", x, leaf[t]), &b, &e) && e - b == len[t] && (t == 0 || b == pos);
                                if (t == 0) first = b;
                                pos = e;
                            }
                            if (!ok) {
                                printf("real: layers.5.experts.%d is not one contiguous canonical record in %s : FAIL\n", x, ent.path().filename().string().c_str());
                                g_fails++;
                                fclose(fp);
                                return;
                            }
                            const u64 abs = 8 + hl + first;        // absolute file offset = 8 + header length + data offset
                            if (_fseeki64(fp, (long long)abs, SEEK_SET) != 0 || fread(blob.data() + (size_t)x * d.bytes(), 1, d.bytes(), fp) != d.bytes()) {
                                printf("real: cannot read %zu bytes at offset %llu of %s : FAIL\n", d.bytes(), (unsigned long long)abs, ent.path().filename().string().c_str());
                                g_fails++;
                                fclose(fp);
                                return;
                            }
                            where += strf(" %llu", (unsigned long long)first);
                        }
                    }
                }
            }
            fclose(fp);
            if (!blob.empty()) break;
        }
    }
    if (blob.empty()) {
        printf("real: SKIPPED — layers.5.experts.0.w1.weight not found under %s (not counted as a failure)\n", dir.c_str());
        return;
    }
    printf("real: read layers.5.experts.0..3 (4 x %zu bytes) from %s\n", d.bytes(), where.c_str());
    g_real_blob = blob;
    // statistics of the real data
    {
        size_t hist1[256] = {0}, hist2[256] = {0}, codes[16] = {0};
        for (int x = 0; x < NE; x++) {
            const u8* rec = blob.data() + (size_t)x * d.bytes();
            for (size_t i = d.w1s(); i < d.w2c(); i++) hist1[rec[i]]++;
            for (size_t i = d.w2s(); i < d.bytes(); i++) hist2[rec[i]]++;
            for (size_t i = 0; i < d.w1s(); i++) { codes[rec[i] & 15]++; codes[rec[i] >> 4]++; }
            for (size_t i = d.w2c(); i < d.w2s(); i++) { codes[rec[i] & 15]++; codes[rec[i] >> 4]++; }
        }
        auto range = [](const size_t* h, int* lo, int* hi) { *lo = 255; *hi = 0; for (int i = 0; i < 256; i++) if (h[i]) { *lo = std::min(*lo, i); *hi = std::max(*hi, i); } };
        int lo1, hi1, lo2, hi2;
        range(hist1, &lo1, &hi1); range(hist2, &lo2, &hi2);
        size_t tot = 0, zc = 0;
        for (int i = 0; i < 16; i++) { tot += codes[i]; if ((i & 7) == 0) zc += codes[i]; }
        printf("real: scale bytes w1 in [%d, %d], w2 in [%d, %d]; zero codes %.1f%% of the weights\n", lo1, hi1, lo2, hi2, 100.0 * (double)zc / (double)tot);
    }
    Fixture f;
    f.d = d; f.top_k = 10; f.n_slots = NE;
    f.slab = gpu::slab_create_dims(d.latent, d.hidden, f.top_k, NE);
    // inputs: 4 rows of uniform noise with amplitudes 1, 0.25, 4, 16 (the true latent scale is not known here)
    Rng rng(2026);
    f.r.resize((size_t)f.B * d.latent);
    const f32 amp[4] = {1.0f, 0.25f, 4.0f, 16.0f};
    for (int b = 0; b < f.B; b++) for (int c = 0; c < d.latent; c++) f.r[(size_t)b * d.latent + c] = rng.uni() * amp[b];
    for (int x = 0; x < NE; x++) {
        f.recs.emplace_back(blob.begin() + (ptrdiff_t)((size_t)x * d.bytes()), blob.begin() + (ptrdiff_t)((size_t)(x + 1) * d.bytes()));
        gpu::slab_upload(f.slab, x, f.recs.back().data());
    }
    // activation statistics per input amplitude (one row at a time)
    for (int b = 0; b < f.B; b++) {
        double zf = 0, sf = 0;
        for (int x = 0; x < NE; x++) { RefOut o = ref_expert(d, f.recs[x].data(), f.r.data() + (size_t)b * d.latent, 1, f.clamp); zf += o.zero_frac; sf += o.sat_frac; }
        printf("real: input amplitude %5.2f -> %.1f%% of g exactly zero, %.1f%% saturated (> 0.99 * clamp^2)\n", (double)amp[b], 100.0 * zf / NE, 100.0 * sf / NE);
    }
    for (int x = 0; x < NE; x++) f.refs.push_back(ref_expert(d, f.recs[x].data(), f.r.data(), f.B, f.clamp));
    f.dr = gpu::upload_new(f.r);
    const gpu::dptr base = gpu::alloc(f.r.size() * 4 + 16);
    gpu::upload(base + 4, f.r.data(), f.r.size() * 4);
    f.dr_off = base;
    f.dz = gpu::alloc(((size_t)f.B * d.latent + Fixture::GUARD) * 4);
    SuiteResult sr = run_suite(f, 31337, 3);
    report_suite("REAL layers.5.experts.0..3", f, sr);
    free_fixture(f);
}

// ------------------------------------------------------------------------------------------- benchmark
static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n & 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// Slot-specific record: base record (slot % nbase) with the W2 codes of rows 0..3 replaced by a slot-dependent random
// stream (and moderate scales), so that reading the wrong slot is visible in z[0..3].
static void slot_record(const Dims& d, const std::vector<std::vector<u8>>& base, int slot, std::vector<u8>& out) {
    out = base[(size_t)slot % base.size()];
    Rng rng(777000 + (u64)slot);
    u8* c = out.data() + d.w2c();
    u8* s = out.data() + d.w2s();
    for (int i = 0; i < 4 * (d.hidden / 2); i++) c[i] = (u8)rng.next();
    for (int i = 0; i < 4 * (d.hidden / 32); i++) s[i] = (u8)(118 + rng.below(8));
}

struct Bench {
    Dims d{768, 4096};
    int top_k = 10, n_slots = 0;
    gpu::ExpertSlab* slab = nullptr;
    std::vector<std::vector<u8>> base;
    std::vector<int> perm;
    std::vector<f32> r, w;
    gpu::dptr dr = 0, dz = 0;
};

static void bench_setup(Bench& bn, int n_slots, const gpu::ExpertTune* tune) {
    bn.n_slots = n_slots;
    bn.slab = gpu::slab_create_dims(bn.d.latent, bn.d.hidden, bn.top_k, n_slots, tune);
    if (bn.base.empty()) for (int i = 0; i < 4; i++) bn.base.push_back(make_record(bn.d, 5000 + (u64)i, 0));
    std::vector<u8> rec;
    for (int s = 0; s < n_slots; s++) { slot_record(bn.d, bn.base, s, rec); gpu::slab_upload(bn.slab, s, rec.data()); }
    Rng rng(99);
    bn.perm.resize(n_slots);
    for (int i = 0; i < n_slots; i++) bn.perm[i] = i;
    for (int i = n_slots - 1; i > 0; i--) std::swap(bn.perm[i], bn.perm[rng.below((u32)i + 1)]);
    bn.r.resize((size_t)gpu::EXPERT_MAX_B * bn.d.latent);
    for (auto& v : bn.r) v = rng.uni();
    bn.w.resize((size_t)gpu::EXPERT_MAX_B * bn.top_k);
    for (auto& v : bn.w) v = 0.316f * (1.0f + 0.5f * rng.uni());
    if (!bn.dr) { bn.dr = gpu::upload_new(bn.r); bn.dz = gpu::alloc(bn.r.size() * 4); }
}
static void bench_teardown(Bench& bn) { gpu::sync(); gpu::slab_free(bn.slab); bn.slab = nullptr; }

// step -> B * top_k pseudo-random DISTINCT slots (a walk through a random permutation of the whole slab, so an
// expert is touched again only after the rest of the slab was read: the data is cold)
static void bench_picks(const Bench& bn, int step, int B, int* slots) {
    const int per = B * bn.top_k;
    for (int k = 0; k < per; k++) slots[k] = bn.perm[(size_t)((u64)step * (u64)per + (u64)k) % (size_t)bn.n_slots];
}

struct BenchOut { double queued_us, queued_min, submit_us, synced_us, synced_min; };

static BenchOut bench_run(Bench& bn, int B, int steps, int reps) {
    std::vector<int> n(gpu::EXPERT_MAX_B, bn.top_k), slots((size_t)gpu::EXPERT_MAX_B * bn.top_k);
    int step = 0;
    for (int i = 0; i < 30; i++) { bench_picks(bn, step++, B, slots.data()); gpu::experts_run(bn.slab, bn.dr, bn.dz, B, n.data(), slots.data(), bn.w.data(), 16.0f); }
    gpu::sync();
    std::vector<double> tq, ts;
    for (int rep = 0; rep < reps; rep++) {       // queued: `steps` calls back to back, one sync at the end
        Timer t;
        for (int i = 0; i < steps; i++) { bench_picks(bn, step++, B, slots.data()); gpu::experts_run(bn.slab, bn.dr, bn.dz, B, n.data(), slots.data(), bn.w.data(), 16.0f); }
        const double sub = t.us();
        gpu::sync();
        tq.push_back(t.us() / steps);
        ts.push_back(sub / steps);
    }
    std::vector<double> ty;
    for (int i = 0; i < steps; i++) {            // each call followed by a sync
        bench_picks(bn, step++, B, slots.data());
        Timer t;
        gpu::experts_run(bn.slab, bn.dr, bn.dz, B, n.data(), slots.data(), bn.w.data(), 16.0f);
        gpu::sync();
        ty.push_back(t.us());
    }
    BenchOut o;
    o.queued_us = median(tq); o.queued_min = *std::min_element(tq.begin(), tq.end()); o.submit_us = median(ts); o.synced_us = median(ty); o.synced_min = *std::min_element(ty.begin(), ty.end());
    return o;
}

static int bench_slots() {
    const size_t rec = gpu::expert_record_bytes(768, 4096);
    const size_t fr = gpu::mem_free();
    int n = 600;
    const size_t reserve = (size_t)400 << 20;
    if (fr < (size_t)n * rec + reserve) n = fr > reserve ? (int)((fr - reserve) / rec) : 0;
    return n;
}

static void floor_bench() {
    auto* m = gpu::compile("nullk", R"(extern "C" __global__ void nullk(float* y) { })");
    gpu::Fn f = gpu::function(m, "nullk");
    gpu::dptr y = gpu::alloc(64);
    for (int i = 0; i < 50; i++) { gpu::launch1(f, 1, 32, y); gpu::sync(); }
    std::vector<double> ts;
    for (int i = 0; i < 200; i++) { Timer t; gpu::launch1(f, 1, 32, y); gpu::launch1(f, 1, 32, y); gpu::sync(); ts.push_back(t.us()); }
    Timer t;
    for (int i = 0; i < 2000; i++) gpu::launch1(f, 1, 32, y);
    gpu::sync();
    printf("bench: floor = two empty kernels: queued %.2f us, followed by a sync %.1f us (median)\n", t.us() / 1000.0, median(ts));
    gpu::release(y);
}

static void adv_bigslab(Bench& bn);      // tight addressing check of the big slab (defined after namespace adv)

static void benchmark(bool sweep, int mode = 0) {
    const int n_slots = bench_slots();
    if (n_slots < 80) { printf("bench: SKIPPED — only %.2f GB of VRAM free\n", gpu::mem_free() / 1e9); g_fails++; return; }
    const double rec = (double)gpu::expert_record_bytes(768, 4096);
    printf("bench: slab of %d Nano experts = %.2f GB (VRAM free before: %.2f GB)%s\n", n_slots, n_slots * rec / 1e9, gpu::mem_free() / 1e9,
           n_slots < 600 ? "  [REDUCED: not enough free VRAM for 600]" : "");
    floor_bench();
    Bench bn;
    if (sweep) {
        // Each line: one geometry, phases timed separately (min over repetitions: other jobs share this GPU).
        struct S { int r1, ru1, r2, ru2, pl2, byval, dec, phases; };
        std::vector<S> grid;
        if (mode == 0 || mode == 3) for (int dec : {0, 1, 2, 3, 0}) grid.push_back({0, 0, 0, 0, 0, 1, dec, 3});     // dec 3 = read ceiling
        if (mode == 0 || mode == 1) for (int r1 : {4, 8, 16, 32}) for (int ru1 : {1, 2, 4, 8}) if (ru1 <= r1) grid.push_back({r1, ru1, 0, 0, 0, 1, 0, 1});
        if (mode == 0 || mode == 2)
            for (int pl2 : {1, 2}) for (int r2 : {2, 4, 8, 16}) for (int ru2 : {1, 2, 4, 8}) if (ru2 <= r2) grid.push_back({0, 0, r2, ru2, pl2, 1, 0, 2});
        if (mode == 0 || mode == 3) grid.push_back({0, 0, 0, 0, 0, 0, 0, 3});
        for (const S& s : grid) {
            gpu::ExpertTune t; t.r1 = s.r1; t.ru1 = s.ru1; t.r2 = s.r2; t.ru2 = s.ru2; t.pl2 = s.pl2; t.pairs_by_value = s.byval; t.dec = s.dec; t.phases = s.phases;
            bench_setup(bn, n_slots, &t);
            const gpu::ExpertTune& u = gpu::slab_tune(bn.slab);
            BenchOut o1 = bench_run(bn, 1, 120, 9);
            BenchOut o4 = bench_run(bn, 4, 30, 9);
            const double frac = s.phases == 3 ? 1.0 : 0.5;
            printf("sweep phases %d R1 %3d/%d R2 %2d/%d x%d %s dec%d | B=1 queued min %6.1f med %6.1f us (%5.0f GB/s) synced %6.1f us | B=4 queued min %6.1f med %6.1f us (%5.0f GB/s)\n",
                   s.phases, u.r1, u.ru1, u.r2, u.ru2, u.pl2, s.byval ? "byval " : "upload", s.dec, o1.queued_min, o1.queued_us, frac * 10 * rec / o1.queued_min * 1e-3, o1.synced_us,
                   o4.queued_min, o4.queued_us, frac * 40 * rec / o4.queued_min * 1e-3);
            bench_teardown(bn);
        }
        return;
    }
    bench_setup(bn, n_slots, nullptr);
    const gpu::ExpertTune& t = gpu::slab_tune(bn.slab);
    printf("bench: geometry R1 %d/%d, R2 %d/%d x %d pair lanes, pair list %s, decode %s\n", t.r1, t.ru1, t.r2, t.ru2, t.pl2, t.pairs_by_value ? "by value" : "uploaded", t.dec == 0 ? "native" : t.dec == 1 ? "table" : "arithmetic");
    {   // correctness of the slab addressing on the big slab: first / last slot and both sides of every chunk boundary
        const int spc = (int)(((size_t)1 << 30) / (size_t)rec);
        int slots[10] = {0, n_slots - 1, std::min(spc - 1, n_slots - 1), std::min(spc, n_slots - 1), std::min(2 * spc - 1, n_slots - 1),
                         std::min(2 * spc, n_slots - 1), n_slots / 2, n_slots / 3, 1, n_slots - 2};
        int n[1] = {10};
        gpu::fill8(bn.dz, 0xFF, (size_t)bn.d.latent * 4);
        gpu::experts_run(bn.slab, bn.dr, bn.dz, 1, n, slots, bn.w.data(), 16.0f);
        std::vector<f32> z = gpu::download_vec<f32>(bn.dz, (size_t)bn.d.latent);
        std::vector<double> ref(bn.d.latent, 0.0), tol(bn.d.latent, 1e-40), l1(bn.d.latent, 0.0);
        std::vector<u8> recbuf;
        for (int k = 0; k < 10; k++) {
            slot_record(bn.d, bn.base, slots[k], recbuf);
            RefOut o = ref_expert(bn.d, recbuf.data(), bn.r.data(), 1, 16.0f);
            for (int i = 0; i < bn.d.latent; i++) { ref[i] += (double)bn.w[k] * o.y[i]; tol[i] += std::fabs((double)bn.w[k]) * o.tol[i]; l1[i] += std::fabs((double)bn.w[k]) * o.l1[i]; }
        }
        double ratio = 0, rel = 0;
        for (int i = 0; i < bn.d.latent; i++) {
            double err = std::fabs((double)z[i] - ref[i]);
            if (!(z[i] == z[i])) err = 1e300;
            ratio = std::max(ratio, err / tol[i]);
            if (l1[i] > 0) rel = std::max(rel, err / l1[i]);
        }
        const bool ok = ratio <= 1.0;
        printf("bench: slab addressing check (slots 0, %d, chunk boundaries %d|%d, ...): max err/bound %.3f, max err/L1 %.2e : %s\n", n_slots - 1, spc - 1, spc, ratio, rel, ok ? "PASS" : "FAIL");
        if (!ok) g_fails++;
    }
    adv_bigslab(bn);
    for (int B : {1, 4}) {
        const int steps = B == 1 ? 240 : 60;
        BenchOut o = bench_run(bn, B, steps, 7);
        const double bytes = B * 10 * rec;
        printf("RESULT experts_run B=%d (%d cold experts, %.1f MB): queued %.1f us/call median of 7 x %d calls (min %.1f) = %.0f GB/s, submit %.1f us/call | call + sync %.1f us median (min %.1f) = %.0f GB/s\n",
               B, B * 10, bytes / 1e6, o.queued_us, steps, o.queued_min, bytes / o.queued_us * 1e-3, o.submit_us, o.synced_us, o.synced_min, bytes / o.synced_us * 1e-3);
    }
    bench_teardown(bn);
    {   // the same with the pair list uploaded to a device buffer (the literal DESIGN.md wording), for comparison
        gpu::ExpertTune tu; tu.pairs_by_value = 0;
        bench_setup(bn, n_slots, &tu);
        BenchOut o = bench_run(bn, 1, 240, 7);
        printf("bench: pair list UPLOADED instead of passed by value, B=1: queued %.1f us/call (submit %.1f us/call) | call + sync %.1f us median\n", o.queued_us, o.submit_us, o.synced_us);
        bench_teardown(bn);
    }
    gpu::release(bn.dr); gpu::release(bn.dz);
}

// ============================================================================================ adversarial review tests
// Adversarial tests. Nothing here uses ref_expert(), fill_matrix(), make_record() or base.h's MXFP4 helpers: the
// reference below is re-derived from docs/spec/05-moe.md §3.2 / §4.5 (byte-wise decode, double accumulation) and carries
// a per-output error bound that follows the ACTUAL slope of the activation (interval evaluation), so it is much tighter
// than the bound of the original suite where the activation is flat (small h, saturation).
namespace adv {

static const double MAGS[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};     // E2M1 magnitudes, spec 05 §3.2
static const double GAMMA = 4e-7;       // fp32 accumulation error of one row, relative to sum |w x|

// canonical record = checkpoint order (docs/ckpt_inventory.txt: w1.weight, w1.weight_scale, w2.weight, w2.weight_scale)
struct Lay {
    int L, H;
    size_t c1, s1, c2, s2, bytes;
    Lay(int l, int h) : L(l), H(h) {
        c1 = 0; s1 = c1 + (size_t)H * (size_t)(L / 2); c2 = s1 + (size_t)H * (size_t)(L / 32);
        s2 = c2 + (size_t)L * (size_t)(H / 2); bytes = s2 + (size_t)L * (size_t)(H / 32);
    }
};

// y = M x for one packed [rows][cols] matrix. xe = absolute error bounds of x (may be null). Outputs: value, error bound of
// an fp32 evaluation, sum |w x|.
static void matvec(const u8* codes, const u8* scales, int rows, int cols, const double* x, const double* xe, double* y, double* ye, double* yl1) {
    const int nblk = cols / 32;
    for (int r = 0; r < rows; r++) {
        const u8* cb = codes + (size_t)r * (size_t)(cols / 2);
        double sum = 0, l1 = 0, err = 0, flo = 0;
        for (int k = 0; k < nblk; k++) {
            const int sb = scales[(size_t)r * (size_t)nblk + (size_t)k];
            const double sc = std::ldexp(1.0, sb - 127);                    // E8M0
            bool any = false;
            for (int j = 0; j < 16; j++) {
                const unsigned by = cb[16 * k + j];
                for (int hi = 0; hi < 2; hi++) {
                    const unsigned code = hi ? (by >> 4) : (by & 15u);      // even element in the LOW nibble
                    const double m = MAGS[code & 7u];
                    if (m == 0.0) continue;                                 // +-0 code: contributes nothing whatever the scale
                    const double w = (code & 8u) ? -m * sc : m * sc;
                    const int c = 32 * k + 2 * j + hi;
                    sum += w * x[c]; l1 += std::fabs(w * x[c]);
                    if (xe) err += std::fabs(w) * xe[c];
                    any = true;
                }
            }
            // documented limit of the native decode: partial sums below 2^-96 (before the block scale) are subnormal
            if (any) flo += std::ldexp(1.0, sb - 242);
        }
        y[r] = sum; yl1[r] = l1; ye[r] = err + GAMMA * l1 + flo + 3e-45;
    }
}

static double act(double a, double clamp) {                                 // relu(clamp * tanh(a / clamp))^2
    if (!(a > 0)) return 0.0;
    const double c = clamp * std::tanh(a / clamp);
    return c * c;
}

struct Vec { std::vector<double> v, e, l1; };       // [latent]: W2 act(W1 x), error bound, sum |W2| g

static Vec eval(const Lay& y, const u8* rec, const double* x, double clamp) {
    std::vector<double> h(y.H), he(y.H), hl(y.H), g(y.H), ge(y.H);
    matvec(rec + y.c1, rec + y.s1, y.H, y.L, x, nullptr, h.data(), he.data(), hl.data());
    for (int j = 0; j < y.H; j++) {
        g[j] = act(h[j], clamp);
        if (hl[j] > 1e36) { ge[j] = HUGE_VAL; continue; }                   // fp32 would overflow inside the row
        const double lo = act(h[j] - he[j], clamp), hi = act(h[j] + he[j], clamp);
        ge[j] = std::max(hi - g[j], g[j] - lo) + 1e-6 * hi + 3e-45;
    }
    Vec o; o.v.resize(y.L); o.e.resize(y.L); o.l1.resize(y.L);
    matvec(rec + y.c2, rec + y.s2, y.L, y.H, g.data(), ge.data(), o.v.data(), o.e.data(), o.l1.data());
    return o;
}

struct Tally { int calls = 0, bad = 0; long long checked = 0, skipped = 0; double worst = 0; };

// z[B][L] against sum_k w[b][k] * term[b*K + k]. Rows with n[b] == 0 must be exactly +0.
static void check(Tally& t, const f32* z, int B, int L, int K, const int* n, const f32* w, const std::vector<const Vec*>& term) {
    bool bad = false;
    for (int b = 0; b < B; b++)
        for (int i = 0; i < L; i++) {
            const f32 got = z[(size_t)b * L + i];
            if (n[b] == 0) { if (f32_bits(got) != 0) bad = true; t.checked++; continue; }
            double v = 0, e = 3e-45, a = 0;
            bool usable = true;
            for (int k = 0; k < n[b]; k++) {
                const Vec* T = term[(size_t)b * K + k];
                const double wk = (double)w[(size_t)b * K + k];
                v += wk * T->v[i]; a += std::fabs(wk * T->v[i]); e += std::fabs(wk) * T->e[i];
                if (!(T->l1[i] < 1e36) || !std::isfinite(T->e[i])) usable = false;     // fp32 overflow territory
            }
            if (!usable) { t.skipped++; continue; }
            e += 1e-6 * a;
            const double err = got == got ? std::fabs((double)got - v) : HUGE_VAL;
            t.checked++;
            t.worst = std::max(t.worst, err / e);
            if (!(err <= e)) bad = true;
        }
    t.calls++;
    if (bad) t.bad++;
}

static bool report(const char* name, const char* extra, const Tally& t) {
    const bool ok = t.bad == 0 && t.calls > 0 && t.checked > t.skipped;
    printf("adv: %-52s %s| %3d calls, %lld outputs checked, %lld skipped (fp32 overflow), max err/bound %.3f : %s\n",
           name, extra, t.calls, t.checked, t.skipped, t.worst, ok ? "PASS" : "FAIL");
    if (!ok) g_fails++;
    return ok;
}

// ---- record generators (independent of fill_matrix / make_record)
static void put_code(u8* codes, int cols, int r, int c, unsigned code) {
    u8& by = codes[(size_t)r * (size_t)(cols / 2) + (size_t)(c >> 1)];
    by = (c & 1) ? (u8)((by & 0x0Fu) | (code << 4)) : (u8)((by & 0xF0u) | code);
}
// exactly ONE non-zero weight per row (random column, any of the 14 non-zero codes); every other block has +-0 codes and
// an arbitrary scale byte (0 and 255 over-represented). The answer is then analytic: z_i = c2 2^(s2-127) act(c1 2^(s1-127) r_col).
static void make_single(const Lay& y, Rng& rng, std::vector<u8>& rec) {
    rec.assign(y.bytes, 0);
    auto fill = [&](u8* codes, u8* scales, int rows, int cols, bool second) {
        const int nblk = cols / 32;
        for (size_t i = 0; i < (size_t)rows * (size_t)(cols / 2); i++) codes[i] = (u8)(rng.next() & 0x88u);
        for (size_t i = 0; i < (size_t)rows * (size_t)nblk; i++) { const u32 p = rng.below(4); scales[i] = p == 0 ? 0 : p == 1 ? 255 : (u8)rng.below(256); }
        for (int r = 0; r < rows; r++) {
            const int c = (int)rng.below((u32)cols);
            put_code(codes, cols, r, c, (1u + rng.below(7)) | (rng.below(2) << 3));
            const int sb = second ? (int)rng.below(256) : (rng.below(10) < 7 ? 120 + (int)rng.below(12) : 60 + (int)rng.below(141));
            scales[(size_t)r * (size_t)nblk + (size_t)(c >> 5)] = (u8)sb;
        }
    };
    fill(rec.data() + y.c1, rec.data() + y.s1, y.H, y.L, false);
    fill(rec.data() + y.c2, rec.data() + y.s2, y.L, y.H, true);
}
// dense random codes; 1/10 of the blocks are all +-0 with an arbitrary scale byte.
static void make_wild(const Lay& y, Rng& rng, std::vector<u8>& rec) {
    rec.assign(y.bytes, 0);
    auto fill = [&](u8* codes, u8* scales, int rows, int cols, bool second) {
        const int nblk = cols / 32;
        for (int r = 0; r < rows; r++) {
            // W2: the kind of an OUTPUT row depends on the row index only, so that all the experts mixed into one
            // output agree (0: very small scales, 1: very large — finite only for tiny g —, 2: anything, else normal).
            // W1: 2 rows of 10 have scales anywhere in [60, 128] (large W1 scales are covered by make_single).
            const u32 kind = second ? (u32)r % 10u : rng.below(10);
            for (int k = 0; k < nblk; k++) {
                u8* cb = codes + (size_t)r * (size_t)(cols / 2) + (size_t)(16 * k);
                u8& sb = scales[(size_t)r * (size_t)nblk + (size_t)k];
                if (rng.below(10) == 0) {
                    for (int j = 0; j < 16; j++) cb[j] = (u8)(rng.next() & 0x88u);
                    const u32 p = rng.below(3); sb = p == 0 ? 0 : p == 1 ? 255 : (u8)rng.below(256);
                    continue;
                }
                for (int j = 0; j < 16; j++) cb[j] = (u8)rng.next();
                if (!second) sb = (u8)(kind < 2 ? 60 + rng.below(69) : 118 + rng.below(11));
                else sb = (u8)(kind == 0 ? rng.below(61) : kind == 1 ? 200 + rng.below(56) : kind == 2 ? rng.below(256) : 105 + rng.below(31));
            }
        }
    };
    fill(rec.data() + y.c1, rec.data() + y.s1, y.H, y.L, false);
    fill(rec.data() + y.c2, rec.data() + y.s2, y.L, y.H, true);
}
// dense random codes with scales chosen so that h and z stay O(1) for O(1) inputs (outputs can be fed back as inputs)
static void make_tame(const Lay& y, Rng& rng, std::vector<u8>& rec) {
    rec.resize(y.bytes);
    for (auto& b : rec) b = (u8)rng.next();
    const int b1 = (int)std::lround(127.0 - std::log2(std::sqrt((double)y.L) * 1.5)) + 1;
    const int b2 = (int)std::lround(127.0 - std::log2(std::sqrt((double)y.H) * 12.0));
    for (size_t i = y.s1; i < y.c2; i++) rec[i] = (u8)(b1 - 1 + (int)rng.below(3));
    for (size_t i = y.s2; i < y.bytes; i++) rec[i] = (u8)(b2 - 1 + (int)rng.below(3));
}

// ---- battery: one slab, 4 input rows, many pair lists; every output compared with the independent reference
struct Battery {
    const char* name;
    int L, H, K, n_slots;
    int amp_mode;                    // 0: rows x1, x0.02, x2^-25, x6 (with exact zeros) ; 1: x1, x0.25, x4, x16
                                     // 2: x2^30 (contract limit |r| < 2^31), x2^-60, x2^20, x2^-90
    std::vector<f32> clamps;
    int n_random;
    gpu::ExpertTune tune;
};
typedef void (*Maker)(const Lay&, Rng&, std::vector<u8>&);

static void battery(const Battery& bt, Maker maker, const std::vector<u8>* blob, u64 seed) {
    const int L = bt.L, K = bt.K, MB = gpu::EXPERT_MAX_B;
    const Lay y(L, bt.H);
    EXPECT(gpu::expert_record_bytes(L, bt.H) == y.bytes);
    gpu::ExpertSlab* slab = gpu::slab_create_dims(L, bt.H, K, bt.n_slots, &bt.tune);
    Rng rng(seed);
    std::vector<std::vector<u8>> recs((size_t)bt.n_slots);
    for (int s = 0; s < bt.n_slots; s++) {
        if (blob) recs[s].assign(blob->begin() + (ptrdiff_t)((size_t)s * y.bytes), blob->begin() + (ptrdiff_t)((size_t)(s + 1) * y.bytes));
        else maker(y, rng, recs[s]);
        EXPECT(recs[s].size() == y.bytes);
    }
    for (int s = bt.n_slots - 1; s >= 0; s--) gpu::slab_upload(slab, s, recs[s].data());       // reverse order on purpose
    std::vector<f32> x((size_t)MB * L);
    std::vector<double> xd((size_t)MB * L);
    const f32 amp0[4] = {1.0f, 0.02f, 2.9802322e-8f /* 2^-25: g tiny, so rows with huge W2 scales stay finite */, 6.0f}, amp1[4] = {1.0f, 0.25f, 4.0f, 16.0f};
    const f32 amp2[4] = {1073741824.0f, 8.6736174e-19f, 1048576.0f, 8.0779357e-28f};
    for (int b = 0; b < MB; b++)
        for (int c = 0; c < L; c++) {
            f32 v = rng.uni() * (bt.amp_mode == 0 ? amp0[b] : bt.amp_mode == 1 ? amp1[b] : amp2[b]);
            if (bt.amp_mode == 0 && rng.below(16) == 0) v = rng.below(2) ? 0.0f : -0.0f;
            x[(size_t)b * L + c] = v; xd[(size_t)b * L + c] = (double)v;
        }
    // r at 16-byte aligned and at +4 / +8 / +12 addresses ; z at +0 / +4
    gpu::dptr dr[4];
    for (int o = 0; o < 4; o++) { dr[o] = gpu::alloc(x.size() * 4 + 16); gpu::upload(dr[o] + 4 * (size_t)o, x.data(), x.size() * 4); }
    const int GUARD = 32;
    const size_t zwords = (size_t)MB * L + 2 * GUARD + 1;
    const gpu::dptr dz = gpu::alloc(zwords * 4);
    Tally t;
    std::vector<int> n(MB), slots((size_t)MB * K), n0, s0;
    std::vector<f32> w((size_t)MB * K), w0;
    for (f32 clamp : bt.clamps) {
        std::vector<Vec> tab((size_t)bt.n_slots * MB);
        for (int s = 0; s < bt.n_slots; s++)
            for (int b = 0; b < MB; b++) tab[(size_t)s * MB + b] = eval(y, recs[s].data(), xd.data() + (size_t)b * L, (double)clamp);
        int cs = 0;
        for (int B = 1; B <= MB; B++)
            for (int it = 0; it < bt.n_random + 1; it++, cs++) {
                for (auto& v : slots) v = rng.below(2) ? 0x7FFFFFFF : -7;
                for (auto& v : w) v = bits_f32(0x7FC00000u);
                for (int b = 0; b < B; b++) {
                    n[b] = it == 0 ? K : (int)rng.below((u32)K + 1);
                    for (int k = 0; k < n[b]; k++) { slots[(size_t)b * K + k] = (int)rng.below((u32)bt.n_slots); w[(size_t)b * K + k] = rng.uni() * 1.5f + 0.5f; }
                }
                const int row0 = (int)rng.below((u32)(MB - B + 1)), ro = cs & 3, zo = (cs >> 2) & 1;
                gpu::fill8(dz, 0xFF, zwords * 4);
                const gpu::dptr rp = dr[ro] + 4 * (size_t)ro + (size_t)row0 * L * 4, zp = dz + ((size_t)GUARD + (size_t)zo) * 4;
                gpu::experts_run(slab, rp, zp, B, n.data(), slots.data(), w.data(), clamp);
                n0 = n; s0 = slots; w0 = w;
                for (auto& v : n) v = -99;                                  // the caller's arrays die right after the call
                for (auto& v : slots) v = -99;
                for (auto& v : w) v = 1e30f;
                std::vector<f32> z = gpu::download_vec<f32>(dz, zwords);
                bool guard_ok = true;
                for (size_t i = 0; i < zwords; i++) {
                    const bool inside = i >= (size_t)GUARD + (size_t)zo && i < (size_t)GUARD + (size_t)zo + (size_t)B * L;
                    if (!inside && f32_bits(z[i]) != 0xFFFFFFFFu) guard_ok = false;
                }
                if (!guard_ok) { if (!bt.tune.bug) printf("  adv %s: wrote outside z[B][latent] (B=%d)\n", bt.name, B); t.bad++; }
                std::vector<const Vec*> term((size_t)B * K, nullptr);
                for (int b = 0; b < B; b++) for (int k = 0; k < n0[b]; k++) term[(size_t)b * K + k] = &tab[(size_t)s0[(size_t)b * K + k] * MB + (size_t)(row0 + b)];
                const int before = t.bad;
                check(t, z.data() + GUARD + zo, B, L, K, n0.data(), w0.data(), term);
                if (t.bad != before && !bt.tune.bug) printf("  adv %s: case FAILED: clamp %g B=%d row0=%d r+%d z+%d\n", bt.name, (double)clamp, B, row0, 4 * ro, 4 * zo);
            }
    }
    const gpu::ExpertTune& u = gpu::slab_tune(slab);
    const std::string extra = strf("L %5d H %5d K %2d R1 %d/%d R2 %d/%d %s ", L, bt.H, K, u.r1, u.ru1, u.r2, u.ru2, u.pairs_by_value ? "byval " : "upload");
    if (bt.tune.bug) {       // self-test of THIS checker: a deliberately broken kernel must be flagged
        printf("adv: self-test, kernel bug %d on '%s': %d of %d calls flagged : %s\n", bt.tune.bug, bt.name, t.bad, t.calls, t.bad > 0 ? "PASS (caught)" : "FAIL (not caught)");
        if (t.bad == 0) g_fails++;
    } else report(bt.name, extra.c_str(), t);
    gpu::slab_free(slab);        // on purpose WITHOUT a sync first: slab_free must cope with whatever is still queued
    for (int o = 0; o < 4; o++) gpu::release(dr[o]);
    gpu::release(dz);
}

// ---- N calls queued back to back with NO synchronisation in between, on two slabs of different shapes, interleaved.
// Calls read the host inputs or the OUTPUT of an earlier queued call (stream order), some run in place (z == r), the
// caller's n / slots / weights arrays are destroyed right after each call returns, and optionally two slots are
// replaced by slab_upload in the middle of the queue. Everything is downloaded and checked at the very end.
static void queue_test(bool upload_path, bool reupload) {
    const int MB = gpu::EXPERT_MAX_B, N = 40, KA = 5, KB = 4, NSA = 6, NSB = 4;
    const Lay ya(96, 160), yb(32, 64);
    gpu::ExpertTune tu; tu.pairs_by_value = upload_path ? 0 : -1;
    gpu::ExpertSlab* sa = gpu::slab_create_dims(ya.L, ya.H, KA, NSA, &tu);
    gpu::ExpertSlab* sb = gpu::slab_create_dims(yb.L, yb.H, KB, NSB, &tu);
    Rng rng(upload_path ? 808 : 707);
    std::vector<std::vector<u8>> ra((size_t)NSA), ralt(2), rb((size_t)NSB);
    for (auto& r : ra) make_tame(ya, rng, r);
    for (auto& r : ralt) make_tame(ya, rng, r);
    for (auto& r : rb) make_tame(yb, rng, r);
    for (int s = 0; s < NSA; s++) gpu::slab_upload(sa, s, ra[s].data());
    for (int s = 0; s < NSB; s++) gpu::slab_upload(sb, s, rb[s].data());
    const int alt_slot[2] = {0, 3};
    const size_t rowsA = (size_t)MB * ya.L, rowsB = (size_t)MB * yb.L;
    std::vector<f32> xa(rowsA), xb(rowsB);
    for (auto& v : xa) v = rng.uni() * 2.0f;
    for (auto& v : xb) v = rng.uni() * 2.0f;
    // device buffers of slab A: 0 = X0 (never written), 1..2 = P0, P1 (host inputs, each overwritten IN PLACE by one call),
    // 3 + i = output of call i. Slab B: its inputs + one output per call.
    const int NBUF = 3 + N;
    const gpu::dptr da = gpu::alloc((size_t)NBUF * rowsA * 4), db = gpu::alloc((size_t)(1 + N) * rowsB * 4);
    gpu::fill8(da, 0xFF, (size_t)NBUF * rowsA * 4);
    gpu::fill8(db, 0xFF, (size_t)(1 + N) * rowsB * 4);
    for (int k = 0; k < 3; k++) gpu::upload(da + (size_t)k * rowsA * 4, xa.data(), rowsA * 4);
    gpu::upload(db, xb.data(), rowsB * 4);
    struct Call { int B, src, dst; std::vector<int> n, slots; std::vector<f32> w; };
    std::vector<Call> ca((size_t)N), cb((size_t)N);
    const int inplace_at[2] = {5, 17};
    std::vector<int> rows_valid((size_t)NBUF, MB);                        // rows of each buffer that hold finite data
    for (int i = 3; i < NBUF; i++) rows_valid[i] = 0;
    for (int i = 0; i < N; i++) {
        Call& c = ca[i];
        if (i == inplace_at[0] || i == inplace_at[1]) { c.src = c.dst = i == inplace_at[0] ? 1 : 2; c.B = 1 + (int)rng.below(MB); }
        else {
            c.dst = 3 + i;
            const u32 pick = rng.below(8);
            c.src = pick == 0 ? 0 : pick == 1 ? 1 : pick == 2 ? 2 : (i > 0 ? 3 + i - 1 - (int)rng.below((u32)std::min(i, 3)) : 0);
            if (c.src >= 3 && (ca[c.src - 3].dst != c.src)) c.src = 0;     // that call ran in place: its own buffer was never written
            c.B = 1 + (int)rng.below((u32)rows_valid[c.src]);
            rows_valid[c.dst] = c.B;
        }
        auto lists = [&](Call& q, int K, int NS) {
            q.n.assign(MB, 0); q.slots.assign((size_t)MB * K, -1); q.w.assign((size_t)MB * K, 0.0f);
            for (int b = 0; b < q.B; b++) {
                q.n[b] = (int)rng.below((u32)K + 1);
                if (b == 0 && q.n[b] == 0) q.n[b] = 1;
                for (int k = 0; k < q.n[b]; k++) { q.slots[(size_t)b * K + k] = (int)rng.below((u32)NS); q.w[(size_t)b * K + k] = rng.uni() * 0.6f + 0.3f; }
            }
        };
        lists(c, KA, NSA);
        Call& d = cb[i];
        d.B = 1 + (int)rng.below(MB); d.src = 0; d.dst = 1 + i;
        lists(d, KB, NSB);
    }
    // ---- queue everything; nothing below synchronises unless `reupload` (slab_upload is a synchronous copy) or the
    //      pair list is uploaded (upload_path)
    std::vector<int> tn(MB), ts;
    std::vector<f32> tw;
    Timer tm;
    for (int i = 0; i < N; i++) {
        auto issue = [&](gpu::ExpertSlab* s, const Call& c, gpu::dptr base, size_t rows) {
            tn = c.n; ts = c.slots; tw = c.w;
            gpu::experts_run(s, base + (size_t)c.src * rows * 4, base + (size_t)c.dst * rows * 4, c.B, tn.data(), ts.data(), tw.data(), 16.0f);
            for (auto& v : tn) v = 3;                                      // valid-looking but WRONG lists
            for (auto& v : ts) v = 1;
            for (auto& v : tw) v = -5.0f;
        };
        issue(sa, ca[i], da, rowsA);
        issue(sb, cb[i], db, rowsB);
        if (reupload && i == N / 2) for (int k = 0; k < 2; k++) gpu::slab_upload(sa, alt_slot[k], ralt[k].data());
    }
    const double submit_us = tm.us();
    std::vector<f32> ga = gpu::download_vec<f32>(da, (size_t)NBUF * rowsA), gb = gpu::download_vec<f32>(db, (size_t)(1 + N) * rowsB);
    // ---- verify, slab A
    Tally ta, tb;
    bool untouched = true;
    for (int i = 0; i < N; i++) {
        const Call& c = ca[i];
        // content of the source buffer when call i ran: P buffers hold the host inputs up to and including their in-place call
        const bool host_src = c.src == 0 || (c.src <= 2 && i <= inplace_at[c.src - 1]);
        std::vector<double> xin((size_t)c.B * ya.L);
        for (size_t j = 0; j < xin.size(); j++) xin[j] = host_src ? (double)xa[j] : (double)ga[(size_t)c.src * rowsA + j];
        std::vector<Vec> terms; terms.reserve((size_t)MB * KA);
        std::vector<const Vec*> term((size_t)c.B * KA, nullptr);
        for (int b = 0; b < c.B; b++)
            for (int k = 0; k < c.n[b]; k++) {
                const int slot = c.slots[(size_t)b * KA + k];
                const u8* rec = ra[slot].data();
                if (reupload && i > N / 2) for (int a = 0; a < 2; a++) if (slot == alt_slot[a]) rec = ralt[a].data();
                terms.push_back(eval(ya, rec, xin.data() + (size_t)b * ya.L, 16.0));
                term[(size_t)b * KA + k] = &terms.back();
            }
        const int before = ta.bad;
        check(ta, ga.data() + (size_t)c.dst * rowsA, c.B, ya.L, KA, c.n.data(), c.w.data(), term);
        if (ta.bad != before) printf("  adv queue: slab A call %d FAILED (B=%d src buffer %d dst buffer %d)\n", i, c.B, c.src, c.dst);
        for (size_t j = (size_t)c.B * ya.L; j < rowsA; j++) {              // rows >= B of the destination must be untouched
            const u32 bits = f32_bits(ga[(size_t)c.dst * rowsA + j]);
            if (c.dst >= 3 ? bits != 0xFFFFFFFFu : bits != f32_bits(xa[j])) untouched = false;
        }
        const Call& d = cb[i];
        std::vector<double> xin2(rowsB);
        for (size_t j = 0; j < rowsB; j++) xin2[j] = (double)xb[j];
        std::vector<Vec> terms2; terms2.reserve((size_t)MB * KB);
        std::vector<const Vec*> term2((size_t)d.B * KB, nullptr);
        for (int b = 0; b < d.B; b++)
            for (int k = 0; k < d.n[b]; k++) { terms2.push_back(eval(yb, rb[d.slots[(size_t)b * KB + k]].data(), xin2.data() + (size_t)b * yb.L, 16.0)); term2[(size_t)b * KB + k] = &terms2.back(); }
        const int before2 = tb.bad;
        check(tb, gb.data() + (size_t)d.dst * rowsB, d.B, yb.L, KB, d.n.data(), d.w.data(), term2);
        if (tb.bad != before2) printf("  adv queue: slab B call %d FAILED (B=%d)\n", i, d.B);
        for (size_t j = (size_t)d.B * yb.L; j < rowsB; j++) if (f32_bits(gb[(size_t)d.dst * rowsB + j]) != 0xFFFFFFFFu) untouched = false;
    }
    for (size_t j = 0; j < rowsA; j++) if (f32_bits(ga[j]) != f32_bits(xa[j])) untouched = false;       // X0 is read-only
    if (!untouched) { printf("  adv queue: a call wrote outside its z[B][latent]\n"); ta.bad++; }
    const std::string name = strf("%d + %d calls queued%s%s", N, N, reupload ? ", 2 slots replaced mid-queue" : ", no sync", upload_path ? " (uploaded lists)" : "");
    const std::string extra = strf("submit %.0f us ", submit_us);
    Tally t = ta; t.calls += tb.calls; t.bad += tb.bad; t.checked += tb.checked; t.skipped += tb.skipped; t.worst = std::max(ta.worst, tb.worst);
    report(name.c_str(), extra.c_str(), t);
    gpu::sync();
    gpu::slab_free(sa); gpu::slab_free(sb);
    gpu::release(da); gpu::release(db);
}

static void run_all(const std::vector<u8>& real_blob) {
    const gpu::ExpertTune dflt;
    gpu::ExpertTune up; up.pairs_by_value = 0;
    gpu::ExpertTune odd; odd.r1 = 16; odd.ru1 = 8; odd.r2 = 8; odd.ru2 = 8; odd.pl2 = 2;
    // 1. analytic single-weight rows: orientation, nibble order, scale indexing, every scale byte 0..255 on a NON-zero code
    battery({"single-weight rows, tiny", 32, 64, 4, 8, 0, {16.0f, 0.75f, 1024.0f}, 6, dflt}, make_single, nullptr, 11);
    battery({"single-weight rows, odd sizes", 96, 160, 5, 8, 0, {16.0f, 3.0f}, 6, odd}, make_single, nullptr, 12);
    battery({"single-weight rows, multi-warp", 1088, 2080, 3, 4, 0, {16.0f}, 3, up}, make_single, nullptr, 13);
    battery({"single-weight rows, Nano", 768, 4096, 10, 6, 0, {16.0f}, 4, dflt}, make_single, nullptr, 14);
    // 2. dense random records with extreme scale rows, slope-aware bound
    battery({"dense wild scales, tiny", 32, 64, 4, 8, 0, {16.0f, 0.75f, 1024.0f}, 6, dflt}, make_wild, nullptr, 21);
    battery({"dense wild scales, odd sizes", 96, 160, 5, 8, 0, {16.0f}, 6, odd}, make_wild, nullptr, 22);
    battery({"dense wild scales, Nano", 768, 4096, 10, 5, 0, {16.0f}, 3, dflt}, make_wild, nullptr, 23);
    battery({"dense wild scales, Nano, uploaded lists", 768, 4096, 10, 5, 0, {16.0f}, 2, up}, make_wild, nullptr, 24);
    battery({"single-weight rows, extreme inputs, tiny", 32, 64, 4, 8, 2, {16.0f, 1024.0f}, 6, dflt}, make_single, nullptr, 31);
    battery({"single-weight rows, extreme inputs, Nano", 768, 4096, 10, 6, 2, {16.0f}, 3, dflt}, make_single, nullptr, 32);
    battery({"dense wild scales, extreme inputs", 96, 160, 5, 8, 2, {16.0f}, 6, odd}, make_wild, nullptr, 33);
    // pair-list sizes: top_k 1 ; the largest list passed by value (2040 bytes) ; the first one that is uploaded ; 256 pairs
    battery({"smallest slab, top_k 1", 32, 32, 1, 1, 0, {16.0f}, 6, dflt}, make_wild, nullptr, 34);
    battery({"top_k 42 (largest by-value list)", 64, 96, 42, 9, 0, {16.0f}, 3, dflt}, make_wild, nullptr, 35);
    battery({"top_k 43 (first uploaded list)", 64, 96, 43, 9, 0, {16.0f}, 3, dflt}, make_wild, nullptr, 36);
    battery({"top_k 64", 64, 96, 64, 9, 0, {16.0f}, 2, dflt}, make_single, nullptr, 37);
    for (int bug = 1; bug <= 3; bug++) {
        gpu::ExpertTune tb; tb.bug = bug;
        battery({"single-weight rows, odd sizes", 96, 160, 5, 8, 0, {16.0f}, 3, tb}, make_single, nullptr, 12);
        battery({"dense wild scales, odd sizes", 96, 160, 5, 8, 0, {16.0f}, 3, tb}, make_wild, nullptr, 22);
    }
    // 3. queue semantics
    queue_test(false, false);
    queue_test(false, true);
    queue_test(true, false);
    // 4. every row width class with the DEFAULT geometry (threads per block 64 .. 1024, partial last warp): must launch
    //    (register budget) and be right
    for (int nw : {2, 3, 7, 12, 16, 20, 24, 28, 31, 32}) {
        const int wide = nw * 1024 - 96;
        const std::string n1 = strf("W1 rows of %d warps", nw), n2 = strf("W2 rows of %d warps", nw);
        battery({n1.c_str(), wide, 32, 10, 3, 1, {16.0f}, 1, dflt}, make_tame, nullptr, 400 + (u64)nw);
        battery({n2.c_str(), 32, wide, 10, 3, 1, {16.0f}, 1, dflt}, make_tame, nullptr, 500 + (u64)nw);
    }
    // 5. the real experts against the independent reference
    if (!real_blob.empty()) battery({"REAL layers.5.experts.0..3", 768, 4096, 10, 4, 1, {16.0f}, 3, dflt}, nullptr, &real_blob, 55);
    else printf("adv: real experts SKIPPED (real_test did not run or the checkpoint is not available; not counted as a failure)\n");
}

} // namespace adv

// Big slab (several 1 GiB chunks): 4 rows x 10 pairs on the first / last slot of every chunk and random slots, compared with
// the independent reference. Every slot holds a slot-specific record (slot_record: W2 rows 0..3 depend on the slot).
static void adv_bigslab(Bench& bn) {
    const int MB = gpu::EXPERT_MAX_B, K = bn.top_k, L = bn.d.latent;
    const adv::Lay y(L, bn.d.hidden);
    const int spc = (int)(((size_t)1 << 30) / y.bytes);
    std::vector<int> want;
    for (int c = 0; c * spc < bn.n_slots; c++) { want.push_back(c * spc); want.push_back(std::min((c + 1) * spc, bn.n_slots) - 1); }
    Rng rng(4711);
    std::vector<int> n(MB, K), slots((size_t)MB * K);
    for (size_t i = 0; i < slots.size(); i++) slots[i] = i < want.size() ? want[i] : (int)rng.below((u32)bn.n_slots);
    std::vector<double> xd(bn.r.begin(), bn.r.end());
    std::vector<adv::Vec> terms((size_t)MB * K);
    std::vector<const adv::Vec*> term((size_t)MB * K);
    std::vector<u8> rec;
    for (int b = 0; b < MB; b++)
        for (int k = 0; k < K; k++) {
            slot_record(bn.d, bn.base, slots[(size_t)b * K + k], rec);
            terms[(size_t)b * K + k] = adv::eval(y, rec.data(), xd.data() + (size_t)b * L, 16.0);
            term[(size_t)b * K + k] = &terms[(size_t)b * K + k];
        }
    gpu::fill8(bn.dz, 0xFF, (size_t)MB * L * 4);
    gpu::experts_run(bn.slab, bn.dr, bn.dz, MB, n.data(), slots.data(), bn.w.data(), 16.0f);
    std::vector<f32> z = gpu::download_vec<f32>(bn.dz, (size_t)MB * L);
    adv::Tally t;
    adv::check(t, z.data(), MB, L, K, n.data(), bn.w.data(), term);
    const std::string name = strf("big slab, %d slots in %d chunks, chunk edges", bn.n_slots, (bn.n_slots + spc - 1) / spc);
    adv::report(name.c_str(), "", t);
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    bool do_func = true, do_real = true, do_bench = true, sweep = false, do_adv = false;
    int sweep_mode = 0;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--no-bench") do_bench = false;
        else if (a == "--no-real") do_real = false;
        else if (a == "--bench-only") { do_func = false; do_real = false; }
        else if (a == "--adv-only") { do_func = false; do_bench = false; do_adv = true; }
        else if (a == "--sweep" || a == "--sweep1" || a == "--sweep2" || a == "--sweep3") {     // all / phase 1 / phase 2 / variants
            do_func = false; do_real = false; sweep = true; sweep_mode = a.size() > 7 ? a[7] - '0' : 0;
        }
        else if (a == "--die" && i + 1 < argc) return die_child(atoi(argv[i + 1]));
        else { printf("unknown option %s\n", a.c_str()); return 2; }
    }
    gpu::init();
    printf("gpu: %s, %.2f / %.2f GB free\n", gpu::device_name(), gpu::mem_free() / 1e9, gpu::mem_total() / 1e9);
    if (do_func) { functional_tests(); die_tests(argv[0]); }
    if (do_real) real_test();
    if (do_func || do_adv) adv::run_all(g_real_blob);
    if (do_bench) benchmark(sweep, sweep_mode);
    gpu::sync();
    printf("ALL: %s\n", g_fails ? "FAIL" : "PASS");
    return g_fails ? 1 : 0;
}
