// t_pexp.cpp — tests and benchmark of src/gpu/pexp (grouped routed-expert products for the ingestion engine).
//
//   t_pexp.exe                 functional tests + real-checkpoint test (no benchmark)
//   t_pexp.exe --bench         ... + benchmark (Nano dims, T up to 65,536; <= 3.9 GB of VRAM, skips a size that would
//                              leave < 1.2 GB free; a sync after every call, every launch <= 2^35 FMA)
//   t_pexp.exe --bench-only    benchmark only
//   t_pexp.exe --no-real       skip the real-checkpoint test
//   t_pexp.exe --adv-only      only the bit-exact emulation tests (namespace adv, end of this file)
//   t_pexp.exe --big           only the large-size checks: Nano T = 65,536 in one wave, output slots beyond 2^31 bytes,
//                              time of the ordered reduction (up to ~3.3 GB of VRAM; must run under the GPU lock)
// Prints "ALL: PASS" and returns 0 when every check passed.
//
// Checks:
//  * a scalar reference written from spec 05 §3.2 / §4.5 on base.h (mxfp4_weight, clamped_relu2) in double, with a
//    rigorous worst-case fp32 error bound per output element (summation lengths, tanh ulps, subnormal products); the
//    GPU result must lie within 2x the bound. Only exception to base.h: a zero code is 0 for every scale byte
//    (mxfp4_weight gives 0 * inf = NaN for byte 255), as in expert.h.
//  * equality with the per-token kernel gpu::experts_run (src/gpu/expert) on the same records, all tokens;
//  * bitwise determinism: repeated run, records from a foreign device buffer instead of staged slots, groups in another
//    order, other tile thresholds, rows in flight 1 / 37 / 100 (H chunks; tiles cut at chunk boundaries), chunks on two streams -> identical
//    bits (each output is one FMA chain, reduction in rank order);
//  * sub-runs / waves (tiny max_pairs), no ranks, pipelined staging that reuses slots right after the run that reads them
//    (host and device sources), all within the bound;
//  * uneven groups (one expert in ~every token, experts with exactly one token, tokens with < k and 0 pairs),
//    zero-code blocks with every scale byte incl. 0 and 255, an extreme-scale battery (scale bytes 0..200 incl. the
//    two-factor decode path and subnormal weights), N tails (dims not multiples of 128), T = 1, 7, 512, 4096;
//  * contract violations die (duplicate token in a group, unstaged slot, expert twice in a routing list);
//  * checker self-test: the kernel's BUG variants 1-3 must be caught, BUG 4 (reversed reduction) changes bits only.
#include "../src/common/base.h"
#include "../src/gpu/cuda.h"
#include "../src/gpu/expert.h"
#include "../src/gpu/pexp.h"
#include "../src/load/dense.h"
#include <algorithm>
#include <functional>
#include <map>
#include <random>
#include <process.h>
#include <windows.h>

using namespace nc;

static int g_fails = 0;
static bool g_quiet_fail = false;   // checker self-test: count failures without printing them
static int g_self_fails = 0;
#define CHECK(c, ...) do { if (!(c)) { if (g_quiet_fail) g_self_fails++; else { printf("  FAIL: "); printf(__VA_ARGS__); printf("\n"); g_fails++; } } } while (0)

struct Rng {
    u64 s;
    explicit Rng(u64 seed) : s(seed * 0x9E3779B97F4A7C15ull + 12345) {}
    u64 next() { s += 0x9E3779B97F4A7C15ull; u64 z = s; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31); }
    double uni() { return (double)(next() >> 11) * (1.0 / 9007199254740992.0); }
    int below(int n) { return (int)(next() % (u64)n); }
    float normal() { double u1 = uni() + 1e-300, u2 = uni(); return (float)(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2)); }
};

struct Dims { int L, H, E, k; const char* name; };

// ------------------------------------------------------------------------------------------------ records
enum RecKind { REC_NORMAL, REC_EXTREME };
static int ilog2f(double x) { return (int)std::floor(std::log2(x)); }
static void gen_record(Rng& rng, const Dims& d, u8* rec, RecKind kind) {
    const int L = d.L, H = d.H;
    u8* c1 = rec; u8* s1 = c1 + (size_t)H * L / 2; u8* c2 = s1 + (size_t)H * L / 32; u8* s2 = c2 + (size_t)L * H / 2;
    for (size_t i = 0; i < (size_t)H * L / 2; i++) c1[i] = (u8)rng.next();
    for (size_t i = 0; i < (size_t)L * H / 2; i++) c2[i] = (u8)rng.next();
    const int b1 = 127 - ilog2f(std::sqrt((double)L)) - 2, b2 = 127 - ilog2f(std::sqrt((double)H)) - 3;
    auto fill_scales = [&](u8* codes, u8* sc, int rows, int cols, int base, int lo, int hi) {
        for (int r = 0; r < rows; r++)
            for (int b = 0; b < cols / 32; b++) {
                u8& s = sc[(size_t)r * (cols / 32) + b];
                if (rng.below(8) == 0) {         // zero-code block with ANY scale byte (0 and 255 forced often)
                    memset(codes + (size_t)r * (cols / 2) + b * 16, rng.below(2) ? 0x00 : 0x88, 16);   // +0 or -0 codes
                    const int pick = rng.below(4);
                    s = pick == 0 ? 0 : pick == 1 ? 255 : (u8)rng.below(256);
                } else if (kind == REC_EXTREME) {
                    s = (u8)(lo + rng.below(hi - lo + 1));
                } else {
                    s = (u8)(base + rng.below(3) - 1);
                }
            }
    };
    fill_scales(c1, s1, H, L, b1, 0, 200);
    fill_scales(c2, s2, L, H, b2, 0, 150);
}

// reference decode (base.h), zero code -> 0 for every scale byte
static void decode_ref(const Dims& d, const u8* rec, std::vector<float>& W1, std::vector<float>& W2) {
    const int L = d.L, H = d.H;
    const u8* c1 = rec; const u8* s1 = c1 + (size_t)H * L / 2; const u8* c2 = s1 + (size_t)H * L / 32; const u8* s2 = c2 + (size_t)L * H / 2;
    W1.resize((size_t)H * L); W2.resize((size_t)L * H);
    for (int j = 0; j < H; j++)
        for (int c = 0; c < L; c++) {
            const u8* rc = c1 + (size_t)j * (L / 2);
            W1[(size_t)j * L + c] = (mxfp4_get_code(rc, c) & 7) ? mxfp4_weight(rc, s1 + (size_t)j * (L / 32), c) : 0.0f;
        }
    for (int i = 0; i < L; i++)
        for (int c = 0; c < H; c++) {
            const u8* rc = c2 + (size_t)i * (H / 2);
            W2[(size_t)i * H + c] = (mxfp4_get_code(rc, c) & 7) ? mxfp4_weight(rc, s2 + (size_t)i * (H / 32), c) : 0.0f;
        }
}

// ------------------------------------------------------------------------------------------------ cases
struct Case {
    Dims d; int T = 0; float clamp = 16.0f;
    std::vector<u8> recs;            // E records, contiguous
    std::vector<float> R;            // [T][L]
    std::vector<int> n, ids;         // [T], [T][k]
    std::vector<float> w;            // [T][k]
    size_t rb() const { return pexp_record_bytes_host(d); }
    static size_t pexp_record_bytes_host(const Dims& d) { return (size_t)d.L * d.H / 16 * 17; }
    const u8* rec(int e) const { return recs.data() + (size_t)e * rb(); }
};

// Uneven routing: expert 0 in ~every token, experts E-2 and E-1 in exactly one token each, the rest skewed;
// ~10% of the tokens have fewer than k pairs, some none.
static void gen_routing(Rng& rng, Case& c) {
    const int T = c.T, k = c.d.k, E = c.d.E;
    c.n.assign(T, 0); c.ids.assign((size_t)T * k, -1); c.w.assign((size_t)T * k, 0.f);
    const int pool = std::max(1, E - 2);          // experts drawn at random (E-2, E-1 reserved for the singletons)
    std::vector<double> p(pool);
    for (int e = 0; e < pool; e++) p[e] = 1.0 / std::pow(e + 1.0, 0.7);
    for (int t = 0; t < T; t++) {
        int nt = k;
        const int r = rng.below(20);
        if (r == 0) nt = 0; else if (r == 1) nt = 1 + rng.below(k);
        nt = std::min(nt, pool);
        std::vector<int> chosen;
        if (nt > 0 && rng.below(50) != 0) chosen.push_back(0);
        while ((int)chosen.size() < nt) {
            double tot = 0; for (int e = 0; e < pool; e++) tot += p[e];
            double x = rng.uni() * tot; int e = 0;
            for (; e < pool - 1; e++) { x -= p[e]; if (x < 0) break; }
            if (std::find(chosen.begin(), chosen.end(), e) == chosen.end()) chosen.push_back(e);
        }
        for (int i = (int)chosen.size() - 1; i > 0; i--) std::swap(chosen[i], chosen[rng.below(i + 1)]);   // rank order random
        c.n[t] = nt;
        for (int j = 0; j < nt; j++) { c.ids[(size_t)t * k + j] = chosen[j]; c.w[(size_t)t * k + j] = (float)(rng.uni() * 1.5 - 0.25); }
    }
    for (int e = std::max(pool, 0); e < E; e++) {      // singletons: append to (or replace the last pair of) a random token
        if (e == 0) continue;
        const int t = rng.below(T);
        bool has = false;
        for (int j = 0; j < c.n[t]; j++) has |= c.ids[(size_t)t * k + j] == e;
        if (has) continue;
        const int j = c.n[t] < k ? c.n[t]++ : k - 1;
        c.ids[(size_t)t * k + j] = e; c.w[(size_t)t * k + j] = (float)(rng.uni() + 0.1);
    }
}

static Case make_case(const Dims& d, int T, u64 seed, RecKind kind, float ramp = 1.0f, const std::vector<u8>* real = nullptr) {
    Rng rng(seed);
    Case c; c.d = d; c.T = T;
    if (real) c.recs = *real;
    else {
        c.recs.resize((size_t)d.E * c.rb());
        for (int e = 0; e < d.E; e++) gen_record(rng, d, c.recs.data() + (size_t)e * c.rb(), kind);
    }
    c.R.resize((size_t)T * d.L);
    for (auto& x : c.R) x = rng.normal() * ramp;
    gen_routing(rng, c);
    return c;
}

// ------------------------------------------------------------------------------------------------ reference
struct RefOut { std::vector<int> toks; std::vector<double> z, bound; };   // [toks][L]
static RefOut reference(const Case& c, const std::vector<int>& toks) {
    const Dims& d = c.d; const int L = d.L, H = d.H, k = d.k;
    const double u = std::ldexp(1.0, -24), sub = std::ldexp(1.0, -149);
    // per (token idx, rank): Y and its error bound
    std::vector<std::vector<double>> Y((size_t)toks.size() * k), EY((size_t)toks.size() * k);
    std::vector<float> W1, W2;
    std::vector<double> g(H), dg(H);
    for (int e = 0; e < d.E; e++) {
        bool any = false;
        for (size_t ti = 0; ti < toks.size() && !any; ti++)
            for (int j = 0; j < c.n[toks[ti]]; j++) any |= c.ids[(size_t)toks[ti] * k + j] == e;
        if (!any) continue;
        decode_ref(d, c.rec(e), W1, W2);
        for (size_t ti = 0; ti < toks.size(); ti++) {
            const int t = toks[ti];
            for (int j = 0; j < c.n[t]; j++) {
                if (c.ids[(size_t)t * k + j] != e) continue;
                const float* r = c.R.data() + (size_t)t * L;
                for (int h = 0; h < H; h++) {
                    double s = 0, a = 0;
                    const float* wr = W1.data() + (size_t)h * L;
                    for (int q = 0; q < L; q++) { const double v = (double)wr[q] * r[q]; s += v; a += std::fabs(v); }
                    const double eh = (L + 2) * u * a + L * sub;
                    const float hf = (float)s;
                    g[h] = clamped_relu2(hf, c.clamp);
                    // act(a) = (C tanh(a/C))^2 for a > 0: derivative 2 C tanh(a/C) sech^2(a/C), bounded on [s - dl, s + dl]
                    const double dl = eh + u * std::fabs(s), C = c.clamp;
                    const double lo = std::max(0.0, s - dl), hi = s + dl;
                    double d1 = 0;
                    if (hi > 0) {
                        const double tl = std::tanh(lo / C);
                        d1 = std::min(C * C, 2.0 * C * std::tanh(hi / C) * (1.0 - tl * tl) * dl);
                    }
                    dg[h] = d1 + 8 * u * g[h] + 1e-44;
                }
                std::vector<double>& y = Y[ti * k + j]; std::vector<double>& ey = EY[ti * k + j];
                y.assign(L, 0); ey.assign(L, 0);
                for (int i = 0; i < L; i++) {
                    double s = 0, a = 0, pe = 0;
                    const float* wr = W2.data() + (size_t)i * H;
                    for (int q = 0; q < H; q++) { const double v = (double)wr[q] * g[q]; s += v; a += std::fabs(v); pe += std::fabs((double)wr[q]) * dg[q]; }
                    y[i] = s; ey[i] = pe + (H + 2) * u * a + H * sub;
                }
            }
        }
    }
    RefOut o; o.toks = toks; o.z.assign(toks.size() * L, 0); o.bound.assign(toks.size() * L, 0);
    for (size_t ti = 0; ti < toks.size(); ti++) {
        const int t = toks[ti];
        for (int i = 0; i < L; i++) {
            double z = 0, a = 0, e = 0;
            for (int j = 0; j < c.n[t]; j++) {
                const double wj = c.w[(size_t)t * k + j], yv = Y[ti * k + j][i];
                z += wj * yv; a += std::fabs(wj * yv); e += std::fabs(wj) * (EY[ti * k + j][i] + u * std::fabs(yv));
            }
            o.z[ti * L + i] = z;
            o.bound[ti * L + i] = 2.0 * (e + (k + 2) * u * a) + 1e-40;
        }
    }
    return o;
}

// returns max(err / bound); counts violations
static double check_ref(const char* what, const Case& c, const RefOut& ref, const std::vector<float>& Z) {
    const int L = c.d.L;
    double worst = 0; long bad = 0; size_t first = 0;
    for (size_t ti = 0; ti < ref.toks.size(); ti++)
        for (int i = 0; i < L; i++) {
            const double gz = Z[(size_t)ref.toks[ti] * L + i], rz = ref.z[ti * L + i], b = ref.bound[ti * L + i];
            const double err = std::fabs(gz - rz);
            const double q = err / b;
            if (!(q <= 1.0)) { if (!bad) first = ti * L + i; bad++; }
            if (q > worst || q != q) worst = q;
        }
    CHECK(bad == 0, "%s: %ld of %zu outputs outside the error bound (first: token %d col %d gpu %.9g ref %.9g bound %.3g)", what, bad,
          ref.toks.size() * L, ref.toks.empty() ? -1 : ref.toks[first / L], (int)(first % L), (double)Z[(size_t)ref.toks[first / L] * L + first % L],
          ref.z[first], ref.bound[first]);
    return worst;
}

// relative comparison of two GPU results (row-max scaled)
static double cmp_rel(const Case& c, const std::vector<float>& A, const std::vector<float>& B) {
    const int L = c.d.L; double worst = 0;
    for (int t = 0; t < c.T; t++) {
        double mx = 0;
        for (int i = 0; i < L; i++) mx = std::max(mx, (double)std::fabs(B[(size_t)t * L + i]));
        for (int i = 0; i < L; i++) {
            const double e = std::fabs((double)A[(size_t)t * L + i] - B[(size_t)t * L + i]);
            const double q = mx > 0 ? e / mx : (e > 0 ? 1e30 : 0);
            if (q > worst || q != q) worst = q != q ? 1e30 : q;
        }
    }
    return worst;
}
static bool bitwise(const std::vector<float>& a, const std::vector<float>& b) { return a.size() == b.size() && !memcmp(a.data(), b.data(), a.size() * 4); }

// ------------------------------------------------------------------------------------------------ GPU drivers
struct Dev {
    gpu::dptr R = 0, Z = 0;
    Dev(const Case& c) { R = gpu::upload_new(c.R); Z = gpu::alloc((size_t)c.T * c.d.L * 4); gpu::fill8(Z, 0xFF, (size_t)c.T * c.d.L * 4); }
    ~Dev() { gpu::release(R); gpu::release(Z); }
};

// all experts staged in slots e, one call
static std::vector<float> run_pexp(const Case& c, const gpu::PexpTune* tune, int max_pairs, bool ranks = true, bool reverse = false,
                                   gpu::dptr foreign = 0, size_t foreign_stride = 0, bool foreign_cols = false) {
    gpu::PexpBank* b = gpu::pexp_create_dims(c.d.L, c.d.H, foreign ? 0 : c.d.E, max_pairs, tune);
    NC_CHECK(gpu::pexp_device_bytes(b) == gpu::pexp_device_bytes_for(c.d.L, c.d.H, foreign ? 0 : c.d.E, max_pairs, tune), "device bytes");
    if (!foreign) for (int e = 0; e < c.d.E; e++) gpu::pexp_stage(b, e, c.rec(e));
    gpu::PexpRouting rt = gpu::pexp_route(c.d.E, c.d.k, c.T, c.n.data(), c.ids.data(), c.w.data());
    std::vector<gpu::PexpGroup> gs;
    for (int e = 0; e < c.d.E; e++) {
        gpu::PexpGroup g = foreign ? rt.group(e, -1, foreign + (size_t)e * foreign_stride) : rt.group(e, e);
        if (!ranks) g.rank = nullptr;
        g.rec_cols = foreign_cols;
        gs.push_back(g);
    }
    if (reverse) std::reverse(gs.begin(), gs.end());
    Dev dv(c);
    gpu::pexp_run(b, dv.R, dv.Z, c.T, gs.data(), (int)gs.size(), c.clamp, false);
    std::vector<float> Z = gpu::download_vec<float>(dv.Z, (size_t)c.T * c.d.L);
    gpu::pexp_free(b);
    return Z;
}

// the per-token kernel of src/gpu/expert on the same records (batches of up to 4 tokens)
static std::vector<float> run_slab(const Case& c, gpu::ExpertSlab* s) {
    Dev dv(c);
    const int k = c.d.k;
    for (int t0 = 0; t0 < c.T; t0 += gpu::EXPERT_MAX_B) {
        const int B = std::min(gpu::EXPERT_MAX_B, c.T - t0);
        gpu::experts_run(s, dv.R + (size_t)t0 * c.d.L * 4, dv.Z + (size_t)t0 * c.d.L * 4, B, c.n.data() + t0, c.ids.data() + (size_t)t0 * k,
                         c.w.data() + (size_t)t0 * k, c.clamp);
    }
    return gpu::download_vec<float>(dv.Z, (size_t)c.T * c.d.L);
}

// pipelined: `S` slots reused chunk after chunk (staging of chunk i+1 queued right after the run of chunk i: the
// automatic dependency must hold the copy back), alternately from pinned host memory and from a device buffer.
static std::vector<float> run_pipelined(const Case& c, int S, gpu::dptr dev_recs, size_t dev_stride) {
    gpu::PexpBank* b = gpu::pexp_create_dims(c.d.L, c.d.H, S, std::max(1, c.T * c.d.k), nullptr);
    const size_t rb = c.rb();
    u8* pin = (u8*)gpu::alloc_pinned((size_t)c.d.E * rb);
    memcpy(pin, c.recs.data(), (size_t)c.d.E * rb);
    gpu::PexpRouting rt = gpu::pexp_route(c.d.E, c.d.k, c.T, c.n.data(), c.ids.data(), c.w.data());
    Dev dv(c);
    bool first = true;
    for (int e0 = 0, chunk = 0; e0 < c.d.E; e0 += S, chunk++) {
        std::vector<gpu::PexpGroup> gs;
        for (int e = e0; e < std::min(c.d.E, e0 + S); e++) {
            if (chunk & 1) gpu::pexp_stage_dev(b, e - e0, dev_recs + (size_t)e * dev_stride);
            else gpu::pexp_stage(b, e - e0, pin + (size_t)e * rb);
            gs.push_back(rt.group(e, e - e0));
        }
        gpu::pexp_run(b, dv.R, dv.Z, c.T, gs.data(), (int)gs.size(), c.clamp, !first);
        first = false;
    }
    std::vector<float> Z = gpu::download_vec<float>(dv.Z, (size_t)c.T * c.d.L);
    gpu::pexp_free(b);
    gpu::free_pinned(pin);
    return Z;
}

static std::vector<int> sample_tokens(const Case& c, int max_n, u64 seed) {
    std::vector<int> t;
    if (c.T <= max_n) { for (int i = 0; i < c.T; i++) t.push_back(i); return t; }
    Rng rng(seed);
    // always include the tokens of the singleton experts and a token with 0 pairs if any
    for (int i = 0; i < c.T && (int)t.size() < max_n / 2; i++) {
        bool keep = c.n[i] == 0;
        for (int j = 0; j < c.n[i]; j++) keep |= c.ids[(size_t)i * c.d.k + j] >= c.d.E - 2;
        if (keep) t.push_back(i);
    }
    while ((int)t.size() < max_n) { const int i = rng.below(c.T); if (std::find(t.begin(), t.end(), i) == t.end()) t.push_back(i); }
    std::sort(t.begin(), t.end());
    return t;
}

static void group_stats(const Case& c, int* mn, int* mx, int* used) {
    std::vector<int> cnt(c.d.E, 0);
    for (int t = 0; t < c.T; t++) for (int j = 0; j < c.n[t]; j++) cnt[c.ids[(size_t)t * c.d.k + j]]++;
    *mn = 1 << 30; *mx = 0; *used = 0;
    for (int x : cnt) if (x) { *mn = std::min(*mn, x); *mx = std::max(*mx, x); (*used)++; }
}

// the full battery on one case
static void battery(const char* name, const Case& c, int nsample, bool full) {
    int mn, mx, used; group_stats(c, &mn, &mx, &used);
    printf("[%s] L=%d H=%d E=%d k=%d T=%d : %d experts used, group sizes %d..%d\n", name, c.d.L, c.d.H, c.d.E, c.d.k, c.T, used, mn, mx);
    const std::vector<int> toks = sample_tokens(c, nsample, 77);
    const RefOut ref = reference(c, toks);
    const int maxr = std::max(1, c.T * c.d.k);
    std::vector<float> Z0 = run_pexp(c, nullptr, maxr);
    const double q0 = check_ref("one call", c, ref, Z0);
    printf("  reference (%zu tokens): max err / bound = %.3g\n", toks.size(), q0);
    if (!full) return;
    std::vector<float> Z1 = run_pexp(c, nullptr, maxr);
    CHECK(bitwise(Z0, Z1), "%s: repeated run differs bitwise", name);
    // foreign records (the decode engine's slab), reversed group order, other tile thresholds -> same bits
    gpu::ExpertSlab* slab = gpu::slab_create_dims(c.d.L, c.d.H, c.d.k, c.d.E);
    for (int e = 0; e < c.d.E; e++) gpu::slab_upload(slab, e, c.rec(e));
    const size_t stride = c.d.E > 1 ? (size_t)(gpu::slab_slot_ptr(slab, 1) - gpu::slab_slot_ptr(slab, 0)) : 0;
    bool contiguous = true;
    for (int e = 1; e < c.d.E; e++) contiguous &= gpu::slab_slot_ptr(slab, e) == gpu::slab_slot_ptr(slab, 0) + e * stride;
    gpu::PexpTune tt; tt.t64 = 64; tt.t32 = 0;          // only full 64-tiles, then 32, never 16 ... different tiling
    std::vector<float> Z2 = run_pexp(c, &tt, maxr, true, true, contiguous ? gpu::slab_slot_ptr(slab, 0) : 0, stride);
    CHECK(bitwise(Z0, Z2), "%s: other tiling / reversed groups / slab records differ bitwise", name);
    if (contiguous && gpu::slab_can_cols(c.d.L, c.d.H, c.d.k)) {              // the slab's records with W2 by columns, and back
        gpu::slab_set_cols(slab, true);
        CHECK(gpu::slab_turn(slab) == c.d.E && gpu::slab_slot_cols(slab, 0), "%s: slab_turn", name);
        CHECK(bitwise(Z0, run_pexp(c, nullptr, maxr, true, false, gpu::slab_slot_ptr(slab, 0), stride, true)), "%s: slab records by columns differ bitwise", name);
        std::vector<u8> back((size_t)gpu::slab_record_bytes(slab));
        gpu::slab_download(slab, c.d.E - 1, back.data());
        CHECK(!memcmp(back.data(), c.rec(c.d.E - 1), back.size()), "%s: a record does not come back from the columns", name);
        gpu::slab_set_cols(slab, false);
        gpu::download(back.data(), gpu::slab_slot_ptr(slab, 0), back.size());
        CHECK(!memcmp(back.data(), c.rec(0), back.size()) && !gpu::slab_slot_cols(slab, 0), "%s: slab_set_cols(false) does not restore a record", name);
    }
    gpu::PexpTune t16; t16.t64 = 64; t16.t32 = 32;      // 16-row tiles everywhere below 64
    std::vector<float> Z3 = run_pexp(c, &t16, maxr, true, false);
    CHECK(bitwise(Z0, Z3), "%s: 16-row tiling differs bitwise", name);
    // phase 2 on W2 by columns, zero activations skipped, for every expert / from 20 tokens on / for none: same bits
    for (int from : {1, 20, -1}) {
        gpu::PexpTune tf; tf.flip_rows = from;
        CHECK(bitwise(Z0, run_pexp(c, &tf, maxr)), "%s: flip_rows = %d differs bitwise", name, from);
    }
    // rows in flight (chunks of the H buffer, tiles cut at chunk boundaries): same bits
    for (int rows : {1, 37, 100}) {
        gpu::PexpTune tr; tr.rows_inflight = rows;
        std::vector<float> Zr = run_pexp(c, &tr, maxr, true, false);
        CHECK(bitwise(Z0, Zr), "%s: rows_inflight = %d differs bitwise", name, rows);
    }
    // sub-runs, no ranks, pipelined staging: within the bound
    std::vector<float> Z4 = run_pexp(c, nullptr, std::max(1, maxr / 7 + 3));
    const double q4 = check_ref("sub-runs", c, ref, Z4);
    std::vector<float> Z5 = run_pexp(c, nullptr, maxr, false);
    const double q5 = check_ref("no ranks", c, ref, Z5);
    if (contiguous) {
        std::vector<float> Z6 = run_pipelined(c, std::max(1, c.d.E / 3), gpu::slab_slot_ptr(slab, 0), stride);
        const double q6 = check_ref("pipelined", c, ref, Z6);
        printf("  sub-runs %.3g, no ranks %.3g, pipelined %.3g (err / bound)\n", q4, q5, q6);
        printf("  vs one call (rel. to row max): sub-runs %.2g, no ranks %.2g, pipelined %.2g\n", cmp_rel(c, Z4, Z0), cmp_rel(c, Z5, Z0), cmp_rel(c, Z6, Z0));
    }
    // the per-token kernel
    std::vector<float> Ze = run_slab(c, slab);
    const double qe = check_ref("experts_run (sanity of the reference)", c, ref, Ze);
    const double re = cmp_rel(c, Z0, Ze);
    CHECK(re < 2e-5, "%s: pexp vs experts_run: max relative difference %.3g", name, re);
    printf("  experts_run: err / bound %.3g ; pexp vs experts_run, all %d tokens: max |diff| / row max = %.3g\n", qe, c.T, re);
    gpu::slab_free(slab);
}

// ------------------------------------------------------------------------------------------------ death tests
static int die_mode(const char* m) {
    gpu::init();
    const Dims d{32, 64, 4, 2, "tiny"};
    std::vector<u8> rec((size_t)d.L * d.H / 16 * 17, 0);
    gpu::PexpBank* b = gpu::pexp_create_dims(d.L, d.H, 2, 16);
    gpu::dptr R = gpu::alloc(4 * 32 * 4), Z = gpu::alloc(4 * 32 * 4);
    gpu::pexp_stage(b, 0, rec.data());
    i32 tok[3] = {0, 1, 0}; f32 w[3] = {1, 1, 1};
    gpu::PexpGroup g; g.slot = 0; g.n = 3; g.tok = tok; g.w = w;
    if (!strcmp(m, "dup")) gpu::pexp_run(b, R, Z, 4, &g, 1, 16.f, false);
    if (!strcmp(m, "unstaged")) { g.slot = 1; g.n = 2; gpu::pexp_run(b, R, Z, 4, &g, 1, 16.f, false); }
    if (!strcmp(m, "range")) { tok[1] = 4; g.n = 2; gpu::pexp_run(b, R, Z, 4, &g, 1, 16.f, false); }
    if (!strcmp(m, "route")) { int n[1] = {2}; int ids[2] = {3, 3}; f32 ww[2] = {1, 1}; gpu::pexp_route(4, 2, 1, n, ids, ww); }
    if (!strcmp(m, "stream")) {
        g.n = 2;
        gpu::pexp_run(b, R, Z, 4, &g, 1, 16.f, false);
        const gpu::StreamScope other(gpu::stream_create(true));
        gpu::pexp_run(b, R, Z, 4, &g, 1, 16.f, false);
    }
    gpu::sync();
    return 0;     // reaching this point is the failure
}

// ------------------------------------------------------------------------------------------------ real experts
static void real_test() {
    const char* env = getenv("NC_CKPT");
    const std::string dir = env && *env ? env : "<NC_CKPT not set>";
    if (GetFileAttributesA((dir + "\\params.json").c_str()) == INVALID_FILE_ATTRIBUTES) {
        printf("[real] SKIPPED: no checkpoint at %s (not counted as a failure)\n", dir.c_str());
        return;
    }
    Checkpoint ck = Checkpoint::open(dir);
    const ModelConfig& cfg = ck.cfg;
    const int moe_ord = 3, NE = 12;
    std::vector<ExpertLoc> locs = expert_locs(ck, moe_ord);
    const size_t rb = expert_bytes(cfg);
    NC_CHECK(rb == gpu::pexp_record_bytes(cfg.latent, cfg.exp_hidden), "record size");
    std::vector<u8> recs((size_t)NE * rb);
    const int pick[NE] = {0, 1, 7, 33, 100, 128, 255, 256, 300, 411, 500, 511};
    for (int i = 0; i < NE; i++) ck.read_bytes(locs[pick[i]].shard, locs[pick[i]].offset, rb, recs.data() + (size_t)i * rb);
    int lo = 255, hi = 0;
    const u8* s1 = recs.data() + (size_t)cfg.exp_hidden * cfg.latent / 2;
    for (size_t i = 0; i < (size_t)cfg.exp_hidden * cfg.latent / 32; i++) { lo = std::min(lo, (int)s1[i]); hi = std::max(hi, (int)s1[i]); }
    printf("[real] moe block %d, experts {0,1,7,33,100,128,255,256,300,411,500,511}: %zu bytes each, w1 scale bytes of expert 0 in [%d, %d]\n",
           moe_ord, rb, lo, hi);
    const Dims d{cfg.latent, cfg.exp_hidden, NE, cfg.top_k, "real"};
    for (float amp : {1.0f, 4.0f}) {
        Case c = make_case(d, 300, 900 + (u64)amp, REC_NORMAL, amp, &recs);
        c.clamp = cfg.act_clamp;
        battery(amp == 1.0f ? "real, |r| ~ 1" : "real, |r| ~ 4", c, 12, true);
    }
}

// ------------------------------------------------------------------------------------------------ checker self-test
static void self_test() {
    const Dims tiny{32, 64, 16, 4, "tiny"};
    const Dims odd{96, 160, 9, 3, "odd"};
    for (int bug = 1; bug <= 4; bug++) {
        int caught = 0;
        for (const Dims& d : {tiny, odd}) {
            Case c = make_case(d, 100, 31 + bug, REC_NORMAL);
            gpu::PexpTune tb; tb.bug = bug;
            const std::vector<int> toks = sample_tokens(c, 100, 5);
            const RefOut ref = reference(c, toks);
            std::vector<float> Zb = run_pexp(c, &tb, c.T * c.d.k);
            if (bug < 4) {
                g_quiet_fail = true; g_self_fails = 0;
                check_ref("self", c, ref, Zb);
                g_quiet_fail = false;
                caught += g_self_fails > 0;
            } else {
                std::vector<float> Z0 = run_pexp(c, nullptr, c.T * c.d.k);
                const double q = check_ref("bug 4 (reversed reduction) stays within the bound", c, ref, Zb);
                caught += !bitwise(Z0, Zb) && q <= 1.0;
            }
        }
        CHECK(caught == 2, "checker self-test: BUG %d detected in %d of 2 configurations", bug, caught);
        printf("[self-test] BUG %d: %s\n", bug, caught == 2 ? (bug < 4 ? "caught" : "bits change, bound holds") : "NOT CAUGHT");
    }
}

// ------------------------------------------------------------------------------------------------ benchmark
static void bench() {
    const int L = 768, H = 4096, E = 512, K = 10;
    const size_t rb = gpu::pexp_record_bytes(L, H);
    printf("\n[bench] Nano dims, %d experts staged (%.2f GB), VRAM free %.2f GB\n", E, E * rb / 1e9, gpu::mem_free() / 1e9);
    const int NDIST = 16;
    u8* pin = (u8*)gpu::alloc_pinned((size_t)NDIST * rb);
    {
        Rng rng(4242);
        const Dims d{L, H, 1, K, "nano"};
        for (int i = 0; i < NDIST; i++) gen_record(rng, d, pin + (size_t)i * rb, REC_NORMAL);
    }
    double stage_gbs = 25.0; (void)stage_gbs;
    gpu::Event e0 = gpu::event_create(false, true), e1 = gpu::event_create(false, true);
    auto routing = [&](int T, bool skew, u64 seed, std::vector<int>& n, std::vector<int>& ids, std::vector<float>& w) {
        Rng rng(seed);
        n.assign(T, K); ids.resize((size_t)T * K); w.resize((size_t)T * K);
        std::vector<double> cum(E);
        double tot = 0;
        for (int e = 0; e < E; e++) { tot += skew ? 1.0 / std::pow(e + 4.0, 0.9) : 1.0; cum[e] = tot; }
        std::vector<int> perm(E); for (int e = 0; e < E; e++) perm[e] = e;
        for (int e = E - 1; e > 0; e--) std::swap(perm[e], perm[rng.below(e + 1)]);
        for (int t = 0; t < T; t++) {
            int j = 0;
            while (j < K) {
                const double x = rng.uni() * tot;
                const int e = perm[(int)(std::lower_bound(cum.begin(), cum.end(), x) - cum.begin())];
                bool dup = false; for (int i = 0; i < j; i++) dup |= ids[(size_t)t * K + i] == e;
                if (dup) continue;
                ids[(size_t)t * K + j] = e; w[(size_t)t * K + j] = (float)(rng.uni() * 0.5);
                j++;
            }
        }
    };
    // ---- staging bandwidth
    {
        gpu::PexpBank* b = gpu::pexp_create_dims(L, H, E, 1);
        for (int e = 0; e < E; e++) gpu::pexp_stage(b, e, pin + (size_t)(e % NDIST) * rb);   // warm-up
        gpu::sync();
        Timer tm;
        for (int e = 0; e < E; e++) gpu::pexp_stage(b, e, pin + (size_t)(e % NDIST) * rb);
        for (int e = 0; e < E; e++) gpu::pexp_stage_wait(b, e);
        const double s = tm.sec();
        printf("[bench] staging 512 records from pinned RAM: %.1f ms = %.1f GB/s\n", s * 1e3, E * rb / s / 1e9);
        stage_gbs = E * rb / s / 1e9;
        gpu::pexp_free(b);
    }
    // ---- the products. max_pairs = T * K (one wave: exact reference order). Each configuration is timed per call
    // (gpu::sync after every call: never more than one call of work queued; pexp_run itself keeps <= 8 chunks queued).
    struct Cfg { int mode, T, skew, rows; };
    std::vector<Cfg> cfgs;
    for (int T : {512, 1024, 4096, 16384, 65536}) for (int skew = 0; skew <= 1; skew++) cfgs.push_back({0, T, skew, 0});
    for (int rows : {1024, 2048, 4096, 10922}) cfgs.push_back({0, 4096, 1, rows});
    cfgs.push_back({1, 4096, 0, 0}); cfgs.push_back({1, 4096, 1, 0});
    cfgs.push_back({1, 16384, 1, 0});       // the fp32-decode variant amortises its decode over more rows per expert at large T
    for (const Cfg& cf : cfgs) {
        const int T = cf.T, mode = cf.mode, skew = cf.skew;
        const int maxp = T * K;
        gpu::PexpTune tune; tune.mode = mode; tune.rows_inflight = cf.rows; tune.flip_rows = -1;   // random data: half of the units are active, not one in eight
        // all 512 experts in slots when it fits, else 128 slots (expert e read from slot e % 128: same work)
        int nslots = E;
        size_t need = gpu::pexp_device_bytes_for(L, H, nslots, maxp, &tune) + (size_t)T * L * 8;
        if (need > (size_t)3500 << 20) { nslots = 128; need = gpu::pexp_device_bytes_for(L, H, nslots, maxp, &tune) + (size_t)T * L * 8; }
        if (need + ((size_t)1200 << 20) > gpu::mem_free() || need > ((size_t)3900 << 20)) {
            printf("[bench] T=%d: %.2f GB needed, %.2f GB free: skipped (keeps >= 1.2 GB free, <= 3.9 GB used)\n", T, need / 1e9, gpu::mem_free() / 1e9);
            continue;
        }
        gpu::PexpBank* b = gpu::pexp_create_dims(L, H, nslots, maxp, &tune);
        const size_t bank_bytes = gpu::pexp_device_bytes(b);
        for (int e = 0; e < nslots; e++) gpu::pexp_stage(b, e, pin + (size_t)(e % NDIST) * rb);
        std::vector<int> n, ids; std::vector<float> w;
        routing(T, skew != 0, 1000 + T, n, ids, w);
        gpu::PexpRouting rt = gpu::pexp_route(E, K, T, n.data(), ids.data(), w.data());
        std::vector<gpu::PexpGroup> gs;
        int used = 0, mx = 0, mn = 1 << 30;
        for (int e = 0; e < E; e++) if (rt.count(e)) { gs.push_back(rt.group(e, e % nslots)); used++; mx = std::max(mx, rt.count(e)); mn = std::min(mn, rt.count(e)); }
        std::vector<float> R((size_t)T * L);
        Rng rng(5); for (auto& x : R) x = rng.normal();
        gpu::dptr dR = gpu::upload_new(R), dZ = gpu::alloc((size_t)T * L * 4);
        gpu::pexp_run(b, dR, dZ, T, gs.data(), (int)gs.size(), 16.f, false);     // warm-up (+ waits for staging)
        gpu::sync();
        const size_t free_during = gpu::mem_free();
        const int reps = T >= 16384 ? 2 : 4;
        double best = 1e30, host_ms = 0, wall = 1e30;
        for (int r = 0; r < reps; r++) {
            Timer ht;
            gpu::record(e0);
            gpu::pexp_run(b, dR, dZ, T, gs.data(), (int)gs.size(), 16.f, false);
            host_ms += ht.ms() / reps;
            gpu::record(e1);
            gpu::event_wait(e1);
            wall = std::min(wall, ht.ms());       // host clock, call to completion: includes the host-side preparation
            best = std::min(best, (double)gpu::event_ms(e0, e1));
        }
        // the figures are computed from the WALL time (the GPU event time excludes the host preparation of the call)
        const double flop = 4.0 * L * H * (double)T * K;
        printf("[bench] mode %d (%s) T=%5d %s rows %5d (%d experts, groups %d..%d): %8.2f ms wall per block = %6.2f TFLOP/s = %7.0f tokens/s "
               "(GPU events %.2f ms, host in call %.1f ms; bank %.0f MiB, %d slots; VRAM free during run %.2f GB)\n",
               mode, mode ? "decode fp32 first" : "decode in tile  ", T, skew ? "skewed " : "uniform", gpu::pexp_rows_inflight(b), used, mn, mx,
               wall, flop / wall / 1e9, T / wall * 1e3, best, host_ms, bank_bytes / 1048576.0, nslots, free_during / 1e9);
        fflush(stdout);
        gpu::release(dR); gpu::release(dZ);
        gpu::pexp_free(b);
    }
    // ---- streamed block: 512 experts through NB x S slots from pinned RAM, staging overlapped with the products.
    // Variants: staging only, products only (records already in the slots), both (on the legacy stream and on a
    // dedicated non-blocking run stream).
    {
        const int T = 4096, maxr = T * K;
        std::vector<int> n, ids; std::vector<float> w;
        routing(T, true, 99, n, ids, w);
        gpu::PexpRouting rt = gpu::pexp_route(E, K, T, n.data(), ids.data(), w.data());
        std::vector<float> R((size_t)T * L);
        Rng rng(6); for (auto& x : R) x = rng.normal();
        gpu::dptr dR = gpu::upload_new(R), dZ = gpu::alloc((size_t)T * L * 4);
        gpu::Stream rs = gpu::stream_create(true);
        for (int S : {32, 64}) {
            const int NB = 2;
            gpu::PexpTune dense; dense.flip_rows = -1;
            for (int variant = 0; variant < 4; variant++) {
                const bool stage = variant != 1, run = variant != 0, own = variant == 3;
                if (own) gpu::set_stream(rs);
                gpu::PexpBank* b = gpu::pexp_create_dims(L, H, NB * S, maxr, &dense);
                for (int i = 0; i < NB * S; i++) gpu::pexp_stage(b, i, pin + (size_t)(i % NDIST) * rb);
                double best = 1e30;
                for (int pass = 0; pass < 3; pass++) {
                    gpu::sync();
                    Timer tm;
                    for (int p = 0; p < E / S; p++) {
                        const int base = (p % NB) * S;
                        std::vector<gpu::PexpGroup> gs;
                        for (int i = 0; i < S; i++) {
                            const int e = p * S + i;
                            if (stage) gpu::pexp_stage(b, base + i, pin + (size_t)(e % NDIST) * rb);
                            if (rt.count(e)) gs.push_back(rt.group(e, base + i));
                        }
                        if (run) gpu::pexp_run(b, dR, dZ, T, gs.data(), (int)gs.size(), 16.f, p > 0);
                    }
                    gpu::sync();
                    best = std::min(best, tm.sec());
                }
                const char* vn[4] = {"staging only          ", "products only         ", "both, legacy stream   ", "both, own run stream  "};
                printf("[bench] streamed block T=%d, %d x %d slots, %s: %6.1f ms (%.0f tokens/s)\n", T, NB, S, vn[variant], best * 1e3, T / best);
                fflush(stdout);
                gpu::pexp_free(b);
                if (own) gpu::set_stream(nullptr);
            }
        }
        gpu::stream_destroy(rs);
        gpu::release(dR); gpu::release(dZ);
    }
    gpu::free_pinned(pin);
}

// =====================================================================================================================
// ADVERSARIAL TESTS (namespace adv). Written independently of the module; shares NOTHING with the tests above
// nor with pexp.cpp: own generator, own decode (spec 05 §3.2 formula in double, rounded once to fp32), own driver.
//
// The module documents that every output is ONE fp32 FMA chain over the input columns in ascending order, and that the
// weighted sum is z = z + w * y (two roundings) over the token's pairs in (wave, rank, call order). That is a complete
// bit-level specification, so the CPU emulation below predicts the GPU result BIT FOR BIT (not within a tolerance):
//     h[n] = fma chain over k of r[k] * W1[n][k]        g = act(h)        y[i] = fma chain over k of g[k] * W2[i][k]
// The only non-IEEE operation is tanhf inside act. Two ways around it:
//   ACT_IDENT : clamp = 2^90, for which tanhf(h / clamp) == h / clamp (|x| < 2^-40) and act is three IEEE operations
//               computed on the host; nothing but the host is involved in the prediction.
//   ACT_DEVICE: clamp as given (16): the activation of the emulated h is evaluated by a 6-line kernel of this test and
//               each value is checked against the double-precision formula within 8 ulp.
// Any difference in decode (code, nibble order, scale byte), in the gather, in tile / chunk / launch boundaries, in
// the order of the FMA chain or of the reduction, any race and any stale state shows up as a bit mismatch.
namespace adv {

struct X64 {
    u64 s;
    explicit X64(u64 seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) { if (!s) s = 1; for (int i = 0; i < 8; i++) next(); }
    u64 next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s * 0x2545F4914F6CDD1Dull; }
    int below(int n) { return (int)((next() >> 20) % (u64)n); }
    double uni() { return (double)(next() >> 11) / 9007199254740992.0; }
    float gauss() { double a = 0; for (int i = 0; i < 12; i++) a += uni(); return (float)(a - 6.0); }
};

static size_t rec_bytes(int L, int H) { return (size_t)H * (L / 2) + (size_t)H * (L / 32) + (size_t)L * (H / 2) + (size_t)L * (H / 32); }

// One record. Every 32-block: 1/6 all-zero codes (+0 or -0) with scale byte 255 / 0 / random; else a scale around
// `centre` (wide = 0) or anywhere in [0, hi] (wide = 1). wide = 1 also gives 1/8 of the W2 rows scales <= 25 only
// (weights down to 2^-128: subnormal products and subnormal partial sums in the y chains).
static void make_record(X64& g, int L, int H, int wide, u8* rec) {
    const size_t c1 = (size_t)H * (L / 2), s1 = (size_t)H * (L / 32), c2 = (size_t)L * (H / 2), s2 = (size_t)L * (H / 32);
    for (size_t i = 0; i < c1 + s1 + c2 + s2; i++) rec[i] = (u8)(g.next() >> 24);
    auto scales = [&](u8* codes, u8* sc, int rows, int blocks, int centre, int hi, bool tiny_rows) {
        for (int r = 0; r < rows; r++) {
            const bool tiny = tiny_rows && g.below(8) == 0;
            for (int b = 0; b < blocks; b++) {
                const size_t bi = (size_t)r * blocks + b;
                const int pick = g.below(6);
                if (pick == 0) {
                    memset(codes + bi * 16, g.below(2) ? 0x88 : 0x00, 16);
                    const int q = g.below(3);
                    sc[bi] = (u8)(q == 0 ? 255 : q == 1 ? 0 : g.below(256));
                } else if (tiny) sc[bi] = (u8)g.below(26);
                else if (wide) sc[bi] = (u8)g.below(hi + 1);
                else sc[bi] = (u8)(centre - 2 + g.below(5));
            }
        }
    };
    int l2 = 0; while ((1 << (l2 + 1)) <= L) l2++;
    int h2 = 0; while ((1 << (h2 + 1)) <= H) h2++;
    scales(rec, rec + c1, H, L / 32, 127 - 2 - l2 / 2, 150, false);
    scales(rec + c1 + s1, rec + c1 + s1 + c2, L, H / 32, 127 - 3 - h2 / 2, 140, wide != 0);
}

// spec 05 §3.2: W[r][c] = sign * mag * 2^(scale[r][c >> 5] - 127), even column in the low nibble. Computed in double
// (exact), rounded once to fp32 (exact whenever representable, +-inf beyond). Stored K-major: Wt[k * N + n].
static void decode_t(const u8* codes, const u8* scales, int N, int K, std::vector<float>& Wt) {
    static const double E2M1[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    double p2[256];
    for (int s = 0; s < 256; s++) p2[s] = std::ldexp(1.0, s - 127);
    Wt.resize((size_t)N * K);
    for (int n = 0; n < N; n++)
        for (int k = 0; k < K; k++) {
            const u8 byte = codes[(size_t)n * (K / 2) + (k >> 1)];
            const int nib = (k & 1) ? (byte >> 4) : (byte & 15);
            double v = E2M1[nib & 7] * p2[scales[(size_t)n * (K / 32) + (k >> 5)]];
            if (nib & 8) v = -v;
            Wt[(size_t)k * N + n] = (float)v;
        }
}

// out[n] = fma(a[K-1], W[n][K-1], ... fma(a[1], W[n][1], fma(a[0], W[n][0], 0)))
static void chain(const float* a, const std::vector<float>& Wt, int N, int K, float* out) {
    for (int n = 0; n < N; n++) out[n] = 0.0f;
    for (int k = 0; k < K; k++) {
        const float ak = a[k];
        const float* w = Wt.data() + (size_t)k * N;
        for (int n = 0; n < N; n++) out[n] = std::fmaf(ak, w[n], out[n]);
    }
}

struct Grp { int e = 0; std::vector<i32> tok, rank; std::vector<f32> w; };
struct Prob {
    int L = 0, H = 0, E = 0, T = 0;
    float clamp = 16.0f;
    std::vector<u8> recs;
    std::vector<float> R;
    std::vector<Grp> gs;
    size_t rb() const { return rec_bytes(L, H); }
    const u8* rec(int e) const { return recs.data() + (size_t)e * rb(); }
    int pairs() const { size_t n = 0; for (const Grp& g : gs) n += g.tok.size(); return (int)n; }
};

// group gi reads expert gi % E and serves sizes[gi % size] tokens (clamped to T), a random subset in RANDOM order;
// ranks = a random order of each token's pairs (distinct, with gaps), unrelated to the group order
static void make_groups(X64& g, Prob& p, const std::vector<int>& sizes, int n_groups) {
    std::vector<int> idx(p.T);
    for (int t = 0; t < p.T; t++) idx[t] = t;
    p.gs.assign(n_groups, Grp());
    for (int gi = 0; gi < n_groups; gi++) {
        Grp& G = p.gs[gi];
        G.e = gi % p.E;
        const int n = std::min(p.T, sizes[gi % sizes.size()]);
        for (int i = 0; i < n; i++) { std::swap(idx[i], idx[i + g.below(p.T - i)]); G.tok.push_back(idx[i]); }
        for (int i = 0; i < n; i++) {
            const int q = g.below(16);
            G.w.push_back(q == 0 ? 0.0f : q == 1 ? 1.0f : (float)(g.uni() * 2.25 - 0.75));
        }
        G.rank.assign(n, 0);
    }
    std::vector<std::vector<std::pair<int, int>>> per(p.T);
    for (int gi = 0; gi < n_groups; gi++)
        for (size_t i = 0; i < p.gs[gi].tok.size(); i++) per[p.gs[gi].tok[i]].push_back({gi, (int)i});
    for (int t = 0; t < p.T; t++) {
        auto& v = per[t];
        for (int i = (int)v.size() - 1; i > 0; i--) std::swap(v[i], v[g.below(i + 1)]);
        for (size_t i = 0; i < v.size(); i++) p.gs[v[i].first].rank[v[i].second] = (int)i * 2 + g.below(2);
    }
}

static Prob make(int L, int H, int E, int T, const std::vector<int>& sizes, int n_groups, int wide, float amp, float clamp, u64 seed) {
    X64 g(seed);
    Prob p; p.L = L; p.H = H; p.E = E; p.T = T; p.clamp = clamp;
    p.recs.resize((size_t)E * p.rb());
    for (int e = 0; e < E; e++) make_record(g, L, H, wide, p.recs.data() + (size_t)e * p.rb());
    p.R.resize((size_t)T * L);
    for (auto& x : p.R) { const int q = g.below(64); x = q == 0 ? 0.0f : q == 1 ? -0.0f : g.gauss() * amp; }
    make_groups(g, p, sizes, n_groups);
    return p;
}

struct Opt {
    int max_pairs = 0;                       // 0 = all the pairs of the call (one wave)
    gpu::PexpTune tune;
    bool ranks = true, own_stream = false, foreign = false;
    const std::vector<float>* Z0 = nullptr;  // accumulate onto this
};

static std::vector<float> run(const Prob& p, const Opt& o) {
    const gpu::Stream prev = gpu::current_stream();
    gpu::Stream st = nullptr;
    if (o.own_stream) { st = gpu::stream_create(true); gpu::set_stream(st); }
    gpu::PexpBank* b = gpu::pexp_create_dims(p.L, p.H, o.foreign ? 0 : p.E, o.max_pairs > 0 ? o.max_pairs : std::max(1, p.pairs()), &o.tune);
    gpu::dptr frec = 0;
    if (o.foreign) { frec = gpu::alloc(p.recs.size()); gpu::upload(frec, p.recs.data(), p.recs.size()); }
    else for (int e = 0; e < p.E; e++) gpu::pexp_stage(b, e, p.rec(e));          // pageable host memory on purpose
    gpu::dptr dR = gpu::upload_new(p.R), dZ = gpu::alloc((size_t)p.T * p.L * 4);
    if (o.Z0) gpu::upload(dZ, o.Z0->data(), o.Z0->size() * 4);
    else gpu::fill8(dZ, 0xA5, (size_t)p.T * p.L * 4);                            // garbage that must be overwritten
    std::vector<gpu::PexpGroup> gs(p.gs.size());
    for (size_t i = 0; i < p.gs.size(); i++) {
        const Grp& G = p.gs[i];
        gs[i].slot = o.foreign ? -1 : G.e;
        gs[i].rec = o.foreign ? frec + (size_t)G.e * p.rb() : 0;
        gs[i].n = (int)G.tok.size(); gs[i].tok = G.tok.data(); gs[i].w = G.w.data();
        gs[i].rank = o.ranks ? G.rank.data() : nullptr;
    }
    gpu::pexp_run(b, dR, dZ, p.T, gs.data(), (int)gs.size(), p.clamp, o.Z0 != nullptr);
    std::vector<float> Z = gpu::download_vec<float>(dZ, (size_t)p.T * p.L);
    gpu::pexp_free(b);
    gpu::release(dR); gpu::release(dZ); if (frec) gpu::release(frec);
    gpu::set_stream(prev);
    if (st) gpu::stream_destroy(st);
    return Z;
}

enum { ACT_IDENT = 0, ACT_DEVICE = 1 };
static const float CLAMP_IDENT = 0x1p90f;

static const char* ACT_SRC = R"KS(
extern "C" __global__ void adv_act(const float* __restrict__ in, float* __restrict__ out, float clamp, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float a = in[i];
    float r = 0.0f;
    if (a > 0.0f) { const float c = clamp * tanhf(a / clamp); r = c * c; }
    out[i] = r;
}
)KS";

static long g_act_checked = 0;
static void device_act(std::vector<float>& h, float clamp) {
    static gpu::Fn fn = nullptr;
    if (!fn) fn = gpu::function(gpu::compile("adv_act", ACT_SRC), "adv_act");
    if (h.empty()) return;
    gpu::dptr din = gpu::upload_new(h), dout = gpu::alloc(h.size() * 4);
    int n = (int)h.size();
    gpu::launch1(fn, (u32)((n + 255) / 256), 256, din, dout, clamp, n);
    std::vector<float> g = gpu::download_vec<float>(dout, h.size());
    gpu::release(din); gpu::release(dout);
    long bad = 0; size_t first = 0;
    for (size_t i = 0; i < h.size(); i++) {
        const double a = h[i];
        double ref = 0;
        if (a > 0) { const double c = (double)clamp * std::tanh(a / (double)clamp); ref = c * c; }
        const double tol = 8.0 * std::ldexp(1.0, -24) * ref + std::ldexp(1.0, -147);
        if (!(std::fabs((double)g[i] - ref) <= tol)) { if (!bad) first = i; bad++; }
    }
    g_act_checked += (long)h.size();
    CHECK(bad == 0, "adv: device activation: %ld of %zu values off the double-precision formula by more than 8 ulp (first: a = %.9g -> %.9g)",
          bad, h.size(), (double)h[first], (double)g[first]);
    h.swap(g);
}

// The predicted Z rows of the tokens `toks` ([toks][L]). max_pairs = the bank's (0 = one wave); a pair's wave is its
// position in the call (groups in call order, tokens in list order) / max_pairs, as documented in pexp.h.
static std::vector<float> emulate(const Prob& p, const std::vector<int>& toks, int max_pairs, bool ranks, const std::vector<float>* Z0, int actmode) {
#pragma clang fp contract(off)
    struct Pair { int ti, e, t; float w; long long ci; int key; };
    const int L = p.L, H = p.H;
    std::vector<int> sel(p.T, -1);
    for (size_t i = 0; i < toks.size(); i++) sel[toks[i]] = (int)i;
    std::vector<Pair> pr;
    long long ci = 0;
    for (size_t gi = 0; gi < p.gs.size(); gi++) {
        const Grp& G = p.gs[gi];
        for (size_t i = 0; i < G.tok.size(); i++)
            if (sel[G.tok[i]] >= 0) pr.push_back(Pair{sel[G.tok[i]], G.e, G.tok[i], G.w[i], ci + (long long)i, ranks ? G.rank[i] : (int)gi});
        ci += (long long)G.tok.size();
    }
    std::vector<std::vector<int>> by_e(p.E);
    for (size_t i = 0; i < pr.size(); i++) by_e[pr[i].e].push_back((int)i);
    std::vector<float> Hb(pr.size() * (size_t)H), Yb(pr.size() * (size_t)L), Wt;
    const size_t c1 = (size_t)H * (L / 2), s1 = (size_t)H * (L / 32), c2 = (size_t)L * (H / 2);
    for (int e = 0; e < p.E; e++) {
        if (by_e[e].empty()) continue;
        decode_t(p.rec(e), p.rec(e) + c1, H, L, Wt);
        for (int i : by_e[e]) chain(p.R.data() + (size_t)pr[i].t * L, Wt, H, L, Hb.data() + (size_t)i * H);
    }
    if (actmode == ACT_DEVICE) device_act(Hb, p.clamp);
    else {
        long bad = 0;
        for (float& a : Hb) {
            if (!(a > 0.0f)) { a = 0.0f; continue; }
            volatile float q = a / p.clamp;              // tanhf(q) == q for such tiny q
            if (!(q < 0x1p-40f)) bad++;
            volatile float c = p.clamp * q;
            volatile float g = c * c;
            a = g;
        }
        CHECK(bad == 0, "adv: test design: %ld activations too large for the identity-tanh clamp", bad);
    }
    for (int e = 0; e < p.E; e++) {
        if (by_e[e].empty()) continue;
        decode_t(p.rec(e) + c1 + s1, p.rec(e) + c1 + s1 + c2, L, H, Wt);
        for (int i : by_e[e]) chain(Hb.data() + (size_t)i * H, Wt, L, H, Yb.data() + (size_t)i * L);
    }
    std::vector<float> Z(toks.size() * (size_t)L, 0.0f);
    if (Z0) for (size_t i = 0; i < toks.size(); i++) memcpy(Z.data() + i * L, Z0->data() + (size_t)toks[i] * L, (size_t)L * 4);
    std::vector<std::vector<int>> by_t(toks.size());
    for (size_t i = 0; i < pr.size(); i++) by_t[pr[i].ti].push_back((int)i);
    for (size_t ti = 0; ti < toks.size(); ti++) {
        std::vector<int>& v = by_t[ti];
        std::sort(v.begin(), v.end(), [&](int a, int b) {
            const long long wa = max_pairs > 0 ? pr[a].ci / max_pairs : 0, wb = max_pairs > 0 ? pr[b].ci / max_pairs : 0;
            if (wa != wb) return wa < wb;
            if (pr[a].key != pr[b].key) return pr[a].key < pr[b].key;
            return pr[a].ci < pr[b].ci;
        });
        float* z = Z.data() + ti * L;
        for (int i : v) {
            const float w = pr[i].w;
            const float* y = Yb.data() + (size_t)i * L;
            for (int c = 0; c < L; c++) { volatile float prod = w * y[c]; z[c] = z[c] + prod; }
        }
    }
    return Z;
}

static long g_bits_checked = 0, g_nonfinite = 0, g_zero = 0, g_subnormal = 0;   // what the compared GPU outputs were
// bit comparison of the GPU rows of `toks` with the prediction (NaN == NaN whatever the payload)
static bool same_bits(const char* what, const Prob& p, const std::vector<int>& toks, const std::vector<float>& Zg, const std::vector<float>& Ze) {
    long bad = 0; size_t fi = 0; int fc = 0;
    for (size_t i = 0; i < toks.size(); i++)
        for (int c = 0; c < p.L; c++) {
            const float a = Zg[(size_t)toks[i] * p.L + c], b = Ze[i * p.L + c];
            if (!(std::fabs(a) <= 3.4e38f)) g_nonfinite++; else if (a == 0.0f) g_zero++; else if (std::fabs(a) < 1.17549435e-38f) g_subnormal++;
            if (a != a && b != b) continue;
            if (f32_bits(a) != f32_bits(b)) { if (!bad) { fi = i; fc = c; } bad++; }
        }
    g_bits_checked += (long)toks.size() * p.L;
    const bool have = !toks.empty();
    CHECK(bad == 0, "adv %s (L=%d H=%d T=%d): %ld of %zu outputs differ from the bit-exact emulation (first: token %d col %d: gpu %.9g [%08x], emulation %.9g [%08x])",
          what, p.L, p.H, p.T, bad, toks.size() * (size_t)p.L, have ? toks[fi] : -1, fc,
          have ? (double)Zg[(size_t)toks[fi] * p.L + fc] : 0.0, have ? f32_bits(Zg[(size_t)toks[fi] * p.L + fc]) : 0u,
          have ? (double)Ze[fi * p.L + fc] : 0.0, have ? f32_bits(Ze[fi * p.L + fc]) : 0u);
    return bad == 0;
}
static bool same_all(const char* what, const Prob& p, const std::vector<float>& A, const std::vector<float>& B) {
    long bad = A.size() == B.size() ? 0 : 1;
    for (size_t i = 0; i < A.size() && i < B.size(); i++) if (!(A[i] != A[i] && B[i] != B[i]) && f32_bits(A[i]) != f32_bits(B[i])) bad++;
    CHECK(bad == 0, "adv %s (L=%d H=%d T=%d): %ld outputs differ bitwise between two launch geometries", what, p.L, p.H, p.T, bad);
    return bad == 0;
}
static std::vector<int> all_tokens(int T) { std::vector<int> t(T); for (int i = 0; i < T; i++) t[i] = i; return t; }

// every semantic variant of one problem against the emulation; every geometry variant bit-identical to the default
static void variants(const char* name, const Prob& p, const std::vector<int>& toks, int actmode, bool heavy) {
    const int P = p.pairs();
    const std::vector<float> Z0 = run(p, Opt());
    bool ok = same_bits("one wave", p, toks, Z0, emulate(p, toks, 0, true, nullptr, actmode));
    // geometries: results must not move by one bit
    if (!heavy) { Opt o; o.tune.rows_inflight = 1; ok &= same_all("rows_inflight 1", p, Z0, run(p, o)); }
    { Opt o; o.tune.rows_inflight = 13; o.tune.launch_fma = 1; ok &= same_all("rows 13, one tile per launch", p, Z0, run(p, o)); }
    { Opt o; o.tune.t64 = 64; o.tune.t32 = 32; o.foreign = true; ok &= same_all("16-row tiles, foreign records", p, Z0, run(p, o)); }
    { Opt o; o.tune.t64 = 1; o.own_stream = true; ok &= same_all("64-row tiles only, own stream", p, Z0, run(p, o)); }
    { Opt o; o.tune.t64 = 64; o.tune.t32 = 0; o.tune.rows_inflight = 100; o.tune.launch_fma = (long long)3 * 32 * p.L * p.H;
      ok &= same_all("32-row tiles, rows 100, 3 tiles per launch", p, Z0, run(p, o)); }
    // chunks on two streams: many of them (several submissions), a few, waves of several chunks each, from another stream
    { Opt o; o.tune.streams = 2; o.tune.rows_inflight = 13; ok &= same_all("two streams, rows 13", p, Z0, run(p, o)); }
    { Opt o; o.tune.streams = 2; o.tune.rows_inflight = P / 2 + 1; o.tune.flip_rows = 1; ok &= same_all("two streams, two chunks, W2 by columns", p, Z0, run(p, o)); }
    { Opt o; o.tune.streams = 2; o.tune.rows_inflight = 37; o.own_stream = true; o.foreign = true; ok &= same_all("two streams, own stream, foreign records", p, Z0, run(p, o)); }
    { Opt o; o.tune.streams = 2; o.tune.rows_inflight = 13; o.max_pairs = P / 3 + 1;
      ok &= same_bits("two streams, 3 waves", p, toks, run(p, o), emulate(p, toks, o.max_pairs, true, nullptr, actmode)); }
    // zero activations skipped, by tile height, and across waves on slots turned by the first of them
    { Opt o; o.tune.flip_rows = 1; ok &= same_all("W2 by columns", p, Z0, run(p, o)); }
    { Opt o; o.tune.flip_rows = 1; o.tune.t64 = 1; ok &= same_all("W2 by columns, 64-row tiles only", p, Z0, run(p, o)); }
    { Opt o; o.tune.flip_rows = 1; o.tune.t64 = 64; o.tune.t32 = 32; o.tune.rows_inflight = 13; ok &= same_all("W2 by columns, 16-row tiles", p, Z0, run(p, o)); }
    { Opt o; o.tune.flip_rows = 1; o.tune.t64 = 64; o.tune.t32 = 0; ok &= same_all("W2 by columns, 32-row tiles", p, Z0, run(p, o)); }
    { Opt o; o.tune.flip_rows = 4; ok &= same_all("W2 by columns from 4 tokens on", p, Z0, run(p, o)); }
    // the benchmark-only variant (fp32 decode first) computes the same chains: same bits when it runs as one wave
    { Opt o; o.tune.mode = 1; o.tune.dec_max = (int)p.gs.size(); ok &= same_all("mode 1 (fp32 decode first)", p, Z0, run(p, o)); }
    // semantics
    { Opt o; o.max_pairs = P / 3 + 1; ok &= same_bits("3 waves", p, toks, run(p, o), emulate(p, toks, o.max_pairs, true, nullptr, actmode)); }
    if (!heavy) { Opt o; o.max_pairs = 7; o.tune.rows_inflight = 3; ok &= same_bits("waves of 7 pairs", p, toks, run(p, o), emulate(p, toks, 7, true, nullptr, actmode)); }
    { Opt o; o.ranks = false; ok &= same_bits("no ranks", p, toks, run(p, o), emulate(p, toks, 0, false, nullptr, actmode)); }
    {
        X64 g(99);
        std::vector<float> Zi((size_t)p.T * p.L);
        for (auto& x : Zi) x = g.gauss() * 3.0f;
        Opt o; o.Z0 = &Zi; o.max_pairs = P / 2 + 1;
        const std::vector<float> Za = run(p, o);
        ok &= same_bits("accumulate, 2 waves", p, toks, Za, emulate(p, toks, o.max_pairs, true, &Zi, actmode));
        // tokens that are in no group: Z bits untouched when accumulating, +0 otherwise
        std::vector<char> used(p.T, 0);
        for (const Grp& G : p.gs) for (int t : G.tok) used[t] = 1;
        long kept = 0, zero = 0;
        for (int t = 0; t < p.T; t++) {
            if (used[t]) continue;
            kept += memcmp(Za.data() + (size_t)t * p.L, Zi.data() + (size_t)t * p.L, (size_t)p.L * 4) != 0;
            for (int c = 0; c < p.L; c++) zero += f32_bits(Z0[(size_t)t * p.L + c]) != 0;
        }
        CHECK(kept == 0, "adv %s: accumulate changed %ld tokens that have no pair", name, kept);
        CHECK(zero == 0, "adv %s: a token without pairs is not +0 after a non-accumulating call", name);
        ok &= kept == 0 && zero == 0;
    }
    printf("[adv] %-36s L=%4d H=%4d T=%5d groups=%3zu pairs=%5d, %3zu tokens emulated (%s): %s\n", name, p.L, p.H, p.T, p.gs.size(), P, toks.size(),
           actmode == ACT_IDENT ? "host only, clamp 2^90" : "device tanh", ok ? "bit-exact" : "MISMATCH");
    fflush(stdout);
}

static void small_dims() {
    const int dims[][2] = {{32, 32}, {32, 64}, {64, 32}, {96, 160}, {160, 96}, {128, 256}, {256, 128}, {224, 416}};
    const std::vector<int> sizes = {1, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 97, 129, 1 << 30};
    int di = 0;
    for (const auto& d : dims) {
        const int T = 331;
        // 20 groups over 16 experts: 4 experts appear in two groups (allowed: the duplicate rule is per group)
        variants("wide scales", make(d[0], d[1], 16, T, sizes, 20, 1, 2.0f, CLAMP_IDENT, 100 + di), all_tokens(T), ACT_IDENT, false);
        variants("centred scales, clamp 16", make(d[0], d[1], 16, T, sizes, 20, 0, 1.0f, 16.0f, 200 + di), all_tokens(T), ACT_DEVICE, false);
        if (di % 3 == 0) variants("wide scales, clamp 16", make(d[0], d[1], 16, T, sizes, 16, 1, 1.0f, 16.0f, 300 + di), all_tokens(T), ACT_DEVICE, false);
        di++;
    }
    variants("T = 1", make(96, 160, 3, 1, {1}, 3, 0, 1.0f, 16.0f, 7), all_tokens(1), ACT_DEVICE, false);
    {   // a call without any group zeroes Z
        Prob p = make(32, 64, 2, 9, {1}, 0, 0, 1.0f, 16.0f, 8);
        const std::vector<float> Z = run(p, Opt());
        long nz = 0; for (float x : Z) nz += f32_bits(x) != 0;
        CHECK(nz == 0, "adv: a call with no group must zero Z (%ld non-zero)", nz);
    }
}

static void nano_dims() {
    const std::vector<int> sizes = {1, 17, 49, 64, 65, 300, 1 << 30, 1 << 30};
    for (int v = 0; v < 2; v++) {
        Prob p = make(768, 4096, 8, 700, sizes, 8, v, v ? 2.0f : 1.0f, v ? CLAMP_IDENT : 16.0f, 500 + v);
        std::vector<int> toks;
        for (int gi = 0; gi < 3; gi++) for (size_t i = 0; i < p.gs[gi].tok.size() && i < 3; i++) toks.push_back(p.gs[gi].tok[i]);
        X64 g(5);
        while (toks.size() < 20) toks.push_back(g.below(p.T));
        std::sort(toks.begin(), toks.end());
        toks.erase(std::unique(toks.begin(), toks.end()), toks.end());
        variants(v ? "Nano size, wide scales" : "Nano size, centred scales, clamp 16", p, toks, v ? ACT_IDENT : ACT_DEVICE, true);
    }
}

// more than 65,535 tiles in ONE launch class of ONE chunk (the grid-y limit of a launch), and far more groups than
// experts: 70,001 groups of one token each, plus one group with every token and one with 5000
static void many_tiles() {
    X64 g(77);
    Prob p; p.L = 32; p.H = 32; p.E = 3; p.T = 70001; p.clamp = 16.0f;
    p.recs.resize((size_t)p.E * p.rb());
    for (int e = 0; e < p.E; e++) make_record(g, p.L, p.H, 0, p.recs.data() + (size_t)e * p.rb());
    p.R.resize((size_t)p.T * p.L);
    for (auto& x : p.R) x = g.gauss();
    std::vector<int> perm = all_tokens(p.T);
    for (int i = p.T - 1; i > 0; i--) std::swap(perm[i], perm[g.below(i + 1)]);
    for (int i = 0; i < p.T; i++) { Grp G; G.e = i % 3; G.tok = {perm[i]}; G.w = {(float)(g.uni() + 0.25)}; G.rank = {1}; p.gs.push_back(G); }
    for (int e = 0; e < 2; e++) {       // ranks 0 or 2: before / after the one-token pair of the same token
        Grp G; G.e = e;
        const int n = e == 0 ? p.T : 5000;
        for (int i = 0; i < n; i++) { G.tok.push_back(perm[((long long)i * 7 + e) % p.T]); G.w.push_back((float)(g.uni() - 0.3)); G.rank.push_back(g.below(2) * 2); }
        p.gs.push_back(G);
    }
    Opt o; o.tune.rows_inflight = 1 << 20;             // one chunk: 70,001 16-row tiles in one class
    const std::vector<float> Z = run(p, o);
    const std::vector<int> toks = all_tokens(p.T);
    bool ok = same_bits("70,001 tiles in one chunk", p, toks, Z, emulate(p, toks, 0, true, nullptr, ACT_DEVICE));
    ok &= same_all("70,001 one-token groups, default chunks", p, Z, run(p, Opt()));
    printf("[adv] %-36s L=%4d H=%4d T=%5d groups=%zu pairs=%d, all tokens emulated: %s\n", "70,001 one-token groups", p.L, p.H, p.T, p.gs.size(), p.pairs(),
           ok ? "bit-exact" : "MISMATCH");
    fflush(stdout);
}

// ONE bank used for a sequence of unrelated calls (other T, other groups, other records in the same slots, waves):
// host scratch (stamps, counters), the metadata ring, the chunk throttle and the slot events carry over
static void bank_reuse(int streams) {
    const int L = 96, H = 160, E = 6, MAXP = 64;
    gpu::PexpTune tune;
    if (streams == 2) { tune.streams = 2; tune.rows_inflight = 5; }
    gpu::PexpBank* b = gpu::pexp_create_dims(L, H, E, MAXP, &tune);
    const int Ts[] = {40, 500, 3, 500, 1200, 7, 1200, 1};
    bool ok = true; int ci = 0;
    for (int T : Ts) {
        Prob p = make(L, H, E, T, {1, 17, 64, 1 << 30, 33, 5}, 9, ci & 1, 1.0f, 16.0f, 900 + ci);
        for (int e = 0; e < E; e++) gpu::pexp_stage(b, e, p.rec(e));     // replaces the records of the previous call
        const bool acc = (ci % 3) == 1;
        std::vector<float> Zi((size_t)T * L);
        X64 g(ci + 1); for (auto& x : Zi) x = g.gauss();
        gpu::dptr dR = gpu::upload_new(p.R), dZ = gpu::upload_new(Zi);
        std::vector<gpu::PexpGroup> gs(p.gs.size());
        for (size_t i = 0; i < gs.size(); i++) { gs[i].slot = p.gs[i].e; gs[i].n = (int)p.gs[i].tok.size(); gs[i].tok = p.gs[i].tok.data(); gs[i].w = p.gs[i].w.data(); gs[i].rank = p.gs[i].rank.data(); }
        gpu::pexp_run(b, dR, dZ, T, gs.data(), (int)gs.size(), p.clamp, acc);
        const std::vector<float> Z = gpu::download_vec<float>(dZ, (size_t)T * L);
        for (int e = 0; e < E; e++) gpu::pexp_stage_wait(b, e);
        gpu::release(dR); gpu::release(dZ);
        const std::vector<int> toks = all_tokens(T);
        ok &= same_bits("bank reuse", p, toks, Z, emulate(p, toks, MAXP, true, acc ? &Zi : nullptr, ACT_DEVICE));
        ci++;
    }
    gpu::pexp_free(b);
    printf("[adv] %-36s 8 calls on one bank, %d stream(s) (T = 40, 500, 3, 500, 1200, 7, 1200, 1; waves of 64 pairs): %s\n", "bank reuse / carried state", streams, ok ? "bit-exact" : "MISMATCH");
    fflush(stdout);
}

// Staging pipeline at Nano size WITHOUT any synchronisation by the caller: S slots re-staged (pinned host memory, then
// device source) right after queuing the run that reads them, a new run queued right after the staging. Only the
// module's own event dependencies keep a run from reading a slot too early or a copy from overwriting it too soon.
static void staging_race() {
    const int L = 768, H = 4096, E = 8, S = 2, T = 1024;
    X64 g(31);
    Prob p; p.L = L; p.H = H; p.E = E; p.T = T; p.clamp = 16.0f;
    const size_t rb = p.rb();
    p.recs.resize((size_t)E * rb);
    for (int e = 0; e < E; e++) make_record(g, L, H, 0, p.recs.data() + (size_t)e * rb);
    p.R.resize((size_t)T * L);
    for (auto& x : p.R) x = g.gauss();
    for (int e = 0; e < E; e++) {
        Grp G; G.e = e;
        for (int t = 0; t < T; t++) { G.tok.push_back(t); G.w.push_back((float)(g.uni() + 0.1)); G.rank.push_back(e); }
        p.gs.push_back(G);
    }
    u8* pin = (u8*)gpu::alloc_pinned((size_t)E * rb);
    memcpy(pin, p.recs.data(), (size_t)E * rb);
    gpu::dptr drec = gpu::alloc((size_t)E * rb);
    gpu::upload(drec, p.recs.data(), (size_t)E * rb);
    bool ok = true;
    for (int variant = 0; variant < 4; variant++) {
        gpu::PexpTune tune;
        if (variant >= 2) { tune.streams = 2; tune.rows_inflight = 256; }
        gpu::PexpBank* b = gpu::pexp_create_dims(L, H, S, S * T, &tune);
        gpu::dptr dR = gpu::upload_new(p.R), dZ = gpu::alloc((size_t)T * L * 4);
        gpu::sync();
        for (int e0 = 0; e0 < E; e0 += S) {
            std::vector<gpu::PexpGroup> gs(S);
            for (int i = 0; i < S; i++) {
                const int e = e0 + i;
                if (variant % 2 == 0) gpu::pexp_stage(b, i, pin + (size_t)e * rb);
                else gpu::pexp_stage_dev(b, i, drec + (size_t)e * rb);
                gs[i].slot = i; gs[i].n = T; gs[i].tok = p.gs[e].tok.data(); gs[i].w = p.gs[e].w.data(); gs[i].rank = p.gs[e].rank.data();
            }
            gpu::pexp_run(b, dR, dZ, T, gs.data(), S, p.clamp, e0 > 0);
        }
        const std::vector<float> Z = gpu::download_vec<float>(dZ, (size_t)T * L);
        gpu::pexp_free(b);
        gpu::release(dR); gpu::release(dZ);
        const std::vector<int> toks = {0, 1, 511, 777, T - 1};
        // each call holds exactly S * T pairs = one wave: "call by call, rank order inside a call"
        ok &= same_bits(variant % 2 == 0 ? "staging pipeline (pinned host)" : "staging pipeline (device source)", p, toks, Z, emulate(p, toks, S * T, true, nullptr, ACT_DEVICE));
    }
    gpu::free_pinned(pin); gpu::release(drec);
    printf("[adv] %-36s Nano size, 8 experts through 2 slots, 4 runs queued back to back, no sync: %s\n", "staging dependencies", ok ? "bit-exact" : "MISMATCH");
    fflush(stdout);
}

// ---- large sizes (--big; up to ~3.3 GB of VRAM, under the GPU lock)
// (1) Nano, T = 65,536, 655,360 pairs in ONE wave (the production size): every token bit-identical to the same tokens
//     processed 4096 at a time by another bank, sampled tokens bit-identical to the emulation.
// (2) latent 4096 / hidden 32, 140,000 pairs: the output slots Y exceed 2^31 bytes (index arithmetic).
// (3) latent 768 / hidden 32, T = 65,536: little GEMM work, so the time of the whole call is an upper bound of the
//     ordered reduction (ONE launch over 1.92 GiB of slots), for the kernel-duration rule.
static void big_case(const char* name, int L, int H, int E, int T, int K, int sub, bool timing_only) {
    const size_t rb = rec_bytes(L, H);
    const size_t need = (size_t)T * K * L * 4 + (size_t)std::min(8192, T * K) * H * 4 + (size_t)4 * T * K * 36 + (size_t)3 * T * L * 4 + (size_t)E * rb;
    if (need > ((size_t)3800 << 20) || need + ((size_t)1100 << 20) > gpu::mem_free()) {
        printf("[adv-big] %s: needs %.2f GB, %.2f GB free: NOT RUN\n", name, need / 1e9, gpu::mem_free() / 1e9);
        g_fails++;      // --big was asked for explicitly: not running it is not a pass
        return;
    }
    X64 g(4000 + L + H);
    Prob p; p.L = L; p.H = H; p.E = E; p.T = T; p.clamp = 16.0f;
    p.recs.resize((size_t)E * rb);
    for (int e = 0; e < E; e++) make_record(g, L, H, 0, p.recs.data() + (size_t)e * rb);
    p.R.resize((size_t)T * L);
    for (auto& x : p.R) x = (float)((double)(g.next() >> 40) * (3.4 / 16777216.0) - 1.7);
    // skewed routing, K distinct experts per token, expert-major groups with ascending tokens, rank = position
    p.gs.assign(E, Grp());
    for (int e = 0; e < E; e++) p.gs[e].e = e;
    std::vector<double> cum(E); double tot = 0;
    for (int e = 0; e < E; e++) { tot += 1.0 / std::pow(e + 2.0, 0.8); cum[e] = tot; }
    for (int t = 0; t < T; t++) {
        int ch[64]; int j = 0;
        while (j < K) {
            const double x = g.uni() * tot;
            int e = 0; while (e < E - 1 && cum[e] < x) e++;
            bool dup = false; for (int i = 0; i < j; i++) dup |= ch[i] == e;
            if (dup) continue;
            ch[j] = e;
            p.gs[e].tok.push_back(t); p.gs[e].w.push_back((float)(g.uni() * 0.6)); p.gs[e].rank.push_back(j);
            j++;
        }
    }
    const int P = p.pairs();
    gpu::dptr drec = gpu::alloc((size_t)E * rb);
    gpu::upload(drec, p.recs.data(), (size_t)E * rb);
    gpu::dptr dR = gpu::upload_new(p.R), dZa = gpu::alloc((size_t)T * L * 4), dZb = gpu::alloc((size_t)T * L * 4);
    auto groups_of = [&](int t0, int t1, std::vector<Grp>& store, std::vector<gpu::PexpGroup>& gs) {
        store.assign(E, Grp()); gs.assign(E, gpu::PexpGroup());
        for (int e = 0; e < E; e++) {
            const Grp& G = p.gs[e];
            const size_t a = std::lower_bound(G.tok.begin(), G.tok.end(), t0) - G.tok.begin(), z = std::lower_bound(G.tok.begin(), G.tok.end(), t1) - G.tok.begin();
            for (size_t i = a; i < z; i++) { store[e].tok.push_back(G.tok[i] - t0); store[e].w.push_back(G.w[i]); store[e].rank.push_back(G.rank[i]); }
            gs[e].slot = -1; gs[e].rec = drec + (size_t)e * rb; gs[e].n = (int)store[e].tok.size();
            gs[e].tok = store[e].tok.data(); gs[e].w = store[e].w.data(); gs[e].rank = store[e].rank.data();
        }
    };
    std::vector<Grp> store; std::vector<gpu::PexpGroup> gs;
    gpu::PexpBank* A = gpu::pexp_create_dims(L, H, 0, P);
    groups_of(0, T, store, gs);
    gpu::pexp_run(A, dR, dZa, T, gs.data(), E, p.clamp, false);      // warm-up
    gpu::sync();
    double wall = 1e30;
    for (int r = 0; r < 3; r++) {
        Timer tm;
        gpu::pexp_run(A, dR, dZa, T, gs.data(), E, p.clamp, false);
        gpu::sync();
        wall = std::min(wall, tm.ms());
    }
    const size_t bank_bytes = gpu::pexp_device_bytes(A);
    const size_t free_now = gpu::mem_free();
    bool ok = true;
    if (!timing_only) {
        const std::vector<float> Za = gpu::download_vec<float>(dZa, (size_t)T * L);
        gpu::pexp_free(A); A = nullptr;
        gpu::PexpTune ta; ta.streams = 2;                                       // the same call with its chunks on two streams
        A = gpu::pexp_create_dims(L, H, 0, P, &ta);
        groups_of(0, T, store, gs);
        double wall2 = 1e30;
        for (int r = 0; r < 3; r++) {
            Timer tm;
            gpu::pexp_run(A, dR, dZb, T, gs.data(), E, p.clamp, false);
            gpu::sync();
            wall2 = std::min(wall2, tm.ms());
        }
        gpu::pexp_free(A); A = nullptr;
        ok &= same_all("two streams", p, Za, gpu::download_vec<float>(dZb, (size_t)T * L));
        printf("[adv-big] %s: %.1f ms on one stream, %.1f ms on two\n", name, wall, wall2);
        gpu::PexpTune tb; tb.rows_inflight = 3000; tb.t64 = 64;
        gpu::PexpBank* B = gpu::pexp_create_dims(L, H, 0, sub * K, &tb);
        for (int t0 = 0; t0 < T; t0 += sub) {
            const int t1 = std::min(T, t0 + sub);
            groups_of(t0, t1, store, gs);
            gpu::pexp_run(B, dR + (size_t)t0 * L * 4, dZb + (size_t)t0 * L * 4, t1 - t0, gs.data(), E, p.clamp, false);
            gpu::sync();
        }
        gpu::pexp_free(B);
        const std::vector<float> Zb = gpu::download_vec<float>(dZb, (size_t)T * L);
        ok &= same_all(name, p, Za, Zb);
        long nonzero = 0; for (size_t i = 0; i < Za.size(); i += 97) nonzero += Za[i] != 0.0f;
        CHECK(nonzero > (long)(Za.size() / 97 / 2), "adv-big %s: the output is mostly zero", name);
        // emulate the first and last token, the tokens of the first and last rows of the last group, two random ones
        std::vector<int> toks = {0, T - 1, g.below(T), g.below(T)};
        if (!p.gs[E - 1].tok.empty()) { toks.push_back(p.gs[E - 1].tok.front()); toks.push_back(p.gs[E - 1].tok.back()); }
        std::sort(toks.begin(), toks.end()); toks.erase(std::unique(toks.begin(), toks.end()), toks.end());
        ok &= same_bits(name, p, toks, Za, emulate(p, toks, 0, true, nullptr, ACT_DEVICE));
    }
    if (A) gpu::pexp_free(A);
    gpu::release(drec); gpu::release(dR); gpu::release(dZa); gpu::release(dZb);
    const double flop = 4.0 * L * H * (double)P;
    printf("[adv-big] %s: L=%d H=%d T=%d pairs=%d (Y %.2f GiB), bank %.0f MiB, VRAM free during the run %.2f GB: one call %.1f ms wall "
           "(%.2f TFLOP/s, %.0f tokens/s)%s\n", name, L, H, T, P, (double)P * L * 4 / 1073741824.0, bank_bytes / 1048576.0, free_now / 1e9, wall, flop / wall / 1e9,
           T / wall * 1e3, timing_only ? "" : ok ? " ; all tokens bit-identical to small batches, sampled tokens bit-exact" : " ; MISMATCH");
    fflush(stdout);
}

static void big() {
    big_case("Nano T=65536, one wave", 768, 4096, 24, 65536, 10, 4096, false);
    big_case("slots beyond 2^31 bytes", 4096, 32, 12, 14000, 10, 1400, false);
    big_case("reduction upper bound", 768, 32, 24, 65536, 10, 4096, true);
}

static void run_all() {
    small_dims();
    nano_dims();
    many_tiles();
    bank_reuse(1);
    bank_reuse(2);
    staging_race();
    printf("[adv] %ld outputs compared bit for bit with the emulation (%ld zero, %ld subnormal, %ld non-finite), %ld device activations checked against double precision\n",
           g_bits_checked, g_zero, g_subnormal, g_nonfinite, g_act_checked);
    CHECK(g_nonfinite == 0, "adv: test design: %ld non-finite outputs (a NaN compares equal to any NaN)", g_nonfinite);
    CHECK(g_zero * 4 < g_bits_checked, "adv: test design: %ld of %ld compared outputs are zero", g_zero, g_bits_checked);
}

} // namespace adv

// ------------------------------------------------------------------------------------------------ main
// pexp_margins against the same formula on the host, in logit space (exact), and its sign in score space
static void margins_test() {
    gpu::PexpBank* b = gpu::pexp_create_dims(32, 64, 1, 64);
    std::mt19937 g(77);
    std::normal_distribution<float> nd(0.0f, 1.5f);
    for (int k = 0; k < 5; k++) {
        const int E = k == 1 ? 40 : k == 2 ? 1000 : 512, K = k == 1 ? 40 : k == 3 ? 1 : 10, M = k == 4 ? 1 : 700, M1 = std::max(1, M / 3);
        std::vector<float> lg((size_t)M * E), bias((size_t)E);
        for (float& x : lg) x = k == 3 ? std::round(nd(g)) : nd(g);              // (3: many equal keys)
        for (float& x : bias) x = 0.1f * nd(g);
        gpu::dptr dl = gpu::upload_new(lg), db = gpu::upload_new(bias), dout = gpu::alloc((size_t)E * 4);
        for (int score = 0; score < 2; score++) {
            std::vector<int> want((size_t)E, (int)0x80808080);
            std::vector<float> key((size_t)E), so;
            for (int t = 0; t < M; t++) {
                for (int e = 0; e < E; e++) { const float l = lg[(size_t)t * E + e]; key[(size_t)e] = (score ? 1.0f / (1.0f + std::exp(-l)) : l) + bias[(size_t)e]; }
                so = key;
                std::nth_element(so.begin(), so.begin() + (K - 1), so.end(), std::greater<float>());
                for (int e = 0; e < E; e++) want[(size_t)e] = std::max(want[(size_t)e], (int)((key[(size_t)e] - so[(size_t)(K - 1)]) * 1048576.0f));
            }
            gpu::pexp_margins(b, dl, db, M1, E, K, score != 0, dout, true);
            if (M > M1) gpu::pexp_margins(b, dl + (gpu::dptr)((size_t)M1 * E * 4), db, M - M1, E, K, score != 0, dout, false);
            const std::vector<int> got = gpu::download_vec<int>(dout, (size_t)E);
            int bad = 0;
            for (int e = 0; e < E; e++) bad += score ? std::abs(got[(size_t)e] - want[(size_t)e]) > 2 : got[(size_t)e] != want[(size_t)e];
            CHECK(bad == 0, "pexp_margins: %d of %d experts differ (M %d, K %d, %s)", bad, E, M, K, score ? "score space" : "logit space");
        }
        for (gpu::dptr p : {dl, db, dout}) gpu::release(p);
    }
    gpu::pexp_free(b);
    printf("[margins] early router's margins against the host: done\n");
}

int main(int argc, char** argv) {
    bool do_bench = false, bench_only = false, no_real = false, adv_only = false, do_big = false;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--die")) return die_mode(i + 1 < argc ? argv[i + 1] : "");
        if (!strcmp(argv[i], "--bench")) do_bench = true;
        else if (!strcmp(argv[i], "--bench-only")) do_bench = bench_only = true;
        else if (!strcmp(argv[i], "--no-real")) no_real = true;
        else if (!strcmp(argv[i], "--adv-only")) adv_only = true;
        else if (!strcmp(argv[i], "--big")) do_big = true;
        else die("unknown argument %s", argv[i]);
    }
    gpu::init();
    printf("device: %s, VRAM free %.2f GB\n", gpu::device_name(), gpu::mem_free() / 1e9);
    if (adv_only || do_big) {
        if (adv_only) adv::run_all();
        if (do_big) adv::big();
        printf("ALL: %s\n", g_fails ? "FAIL" : "PASS");
        return g_fails ? 1 : 0;
    }
    if (!bench_only) {
        // contract violations
        for (const char* m : {"dup", "unstaged", "range", "route", "stream"}) {
            char self[MAX_PATH]; GetModuleFileNameA(nullptr, self, MAX_PATH); fflush(stdout);
            const int rc = (int)_spawnl(_P_WAIT, self, "t_pexp", "--die", m, (const char*)nullptr);
            CHECK(rc != 0, "contract violation '%s' did not die", m);
            printf("[die] %-8s -> exit code %d %s\n", m, rc, rc ? "(ok)" : "");
        }
        const Dims tiny{32, 64, 16, 4, "tiny"};
        const Dims odd{96, 160, 9, 3, "odd"};
        const Dims nano{768, 4096, 24, 10, "nano"};
        for (int T : {1, 7, 512, 4096}) battery(strf("tiny T=%d", T).c_str(), make_case(tiny, T, 10 + T, REC_NORMAL), 4096, true);
        battery("tiny extreme scales T=300", make_case(tiny, 300, 3, REC_EXTREME), 300, true);
        battery("odd dims T=200", make_case(odd, 200, 4, REC_NORMAL), 200, true);
        battery("odd dims extreme T=64", make_case(odd, 64, 5, REC_EXTREME), 64, true);
        for (int T : {1, 7, 512, 4096}) battery(strf("nano T=%d", T).c_str(), make_case(nano, T, 20 + T, REC_NORMAL), T <= 7 ? T : 16, true);
        battery("nano extreme scales T=64", make_case(nano, 64, 6, REC_EXTREME), 6, true);
        margins_test();
        self_test();
        if (!no_real) real_test();
        adv::run_all();
    }
    if (do_bench) bench();
    printf("ALL: %s\n", g_fails ? "FAIL" : "PASS");
    return g_fails ? 1 : 0;
}
