// t_h2adv — adversarial tests of the two-pass output head (src/gpu/head2.h) against references that do not use it:
// the 12-bit packed mat-vec (gpu::mv on the p12 matrix), the full-row candidate rule (gpu::logits_cand), a host
// evaluation of that rule, exact double-precision logits, and the host sampler on the full row (Sampler::sample).
//   t_h2adv.exe [--real <ckpt dir> [--states FILE...] [--max-states N]]
// What "the same" means here: for a hidden state x the engine without the two-pass head computes the row z = mv(p12, x)
// and samples from it (Sampler::sample on the row, or logits_cand + Sampler::sample_cands). With the two-pass head it
// calls head2_select(delta) and, when the selection is void, over capacity or holds more than cand_cap candidates, runs
// the full pass (head2_full). The test replays exactly that decision tree (engine_token below, a copy of the logic of
// Engine::step_cands + the generation loop of src/main.cpp) and requires the same token and the same random-generator
// state as Sampler::sample on z, for a grid of sampling parameters; and, independently of any sampler, that
//   (1) head2_full gives the bits of z,
//   (2) the upper bound the selection used is not below z in any row (U_r >= z_r),
//   (3) a non-void selection within capacity returns the count, maximum and (row, value) pairs of logits_cand on z,
//       and the count of a host evaluation of the rule.
// Synthetic part (a few MB of VRAM):
//   A1 the candidate threshold R(M, delta) at its rounding boundary: logits exactly one ulp on either side of the two
//      ways R can be evaluated in fp32 (with or without a fused multiply-add); the two-pass kernel must keep exactly the
//      rows logits_cand keeps.
//   A2 rows that share the 8-bit plane and differ only in the dropped 4-bit plane (nibbles all 0, all 8, all 15,
//      sign-aligned), with x aligned so that every quantisation error of one row has the same sign (|z - a| = the bound's
//      main term), exponent deltas 0..14, exponent fields down to 5 and up to 254, exceptions (zeros, subnormals, weights
//      below the window), exact ties between rows, x scaled into the underflow and overflow ranges, three widths (1, 2
//      and 3 warps per row). The row with the largest bound is not the row with the largest logit in these states.
//   A3 capacity edges: exactly cap candidates, cap + 1, exactly cap2 selected rows, cap2 + 1.
//   N  negative controls: with the quantisation term of the bound removed (k1 = 0) the test must see both a bound
//      violation and a wrong candidate set; a candidate removed from a correct list must change a sampled token.
// Real part (--real: the checkpoint's output.weight, about 2.5 GB of VRAM and 3 GB of RAM; run under the GPU lock):
//   the same checks on hidden states read from --states files (raw fp32 rows of `dim` values, e.g. recorded during a
//   generation) and on states constructed from the matrix itself: the directions of the rows of largest and smallest
//   norm, the sign pattern that aligns one row's quantisation errors, one-hot states (thousands of exactly tied logits),
//   two rows brought to within an ulp of each other by bisection, states scaled by 2^-100 .. 2^110, the zero state; and
//   exact logits (double precision from the BF16 weights) of the top rows and of random rows against z and U.
// Prints "ALL: PASS" and returns 0 when every check passes.
// Units: this file, src/gpu/{cuda,linear,head2,small}.cpp, src/load/{json,ckpt,config,dense}.cpp, src/model/sampler.cpp.
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdarg>
#include <cstring>
#include <map>
#include <random>

#include "../src/gpu/head2.h"
#include "../src/gpu/small.h"
#include "../src/load/ckpt.h"
#include "../src/load/dense.h"
#include "../src/model/sampler.h"

using namespace nc;

static int g_pass = 0, g_fail = 0;
static void check(bool ok, const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    printf("  %s ", ok ? "ok  " : "FAIL");
    vprintf(fmt, ap);
    printf("\n");
    va_end(ap);
    fflush(stdout);
    (ok ? g_pass : g_fail)++;
}
static u32 fb(f32 v) { u32 b; memcpy(&b, &v, 4); return b; }
static f32 bf(u32 b) { f32 v; memcpy(&v, &b, 4); return v; }
static f32 w16(u16 w) { return bf((u32)w << 16); }
static bool same(f32 a, f32 b) { return (std::isnan(a) && std::isnan(b)) || fb(a) == fb(b); }

// R(M, delta) of gpu::logits_cand, the two ways a compiler may evaluate it (volatile: no contraction on the host)
static f32 r_plain(f32 M, f32 d) {
    volatile f32 a = M + d, s = 1.0f + std::fabs(M);
    volatile f32 s2 = s + std::fabs(d);
    volatile f32 p = 1e-4f * s2;
    volatile f32 r = a - p;
    return r;
}
static f32 r_fused(f32 M, f32 d) {
    volatile f32 a = M + d, s = 1.0f + std::fabs(M);
    volatile f32 s2 = s + std::fabs(d);
    return std::fmaf(-1e-4f, s2, a);
}
static int g_rule = -1;       // 0 = plain, 1 = fused: what gpu::logits_cand does on this GPU / compiler (found by A1)
static f32 r_host(f32 M, f32 d) { return g_rule == 1 ? r_fused(M, d) : r_plain(M, d); }

struct Ctx {
    HostMat host;
    gpu::Mat p12{};
    gpu::Head2Mat h2;
    int R = 0, C = 0, cap = 4096, cap2 = 0;
    gpu::dptr x = 0, z = 0, z2 = 0, U = 0, scr = 0, out = 0, cscr = 0, cout = 0, ab = 0;
    bool build(HostMat&& h, std::string* why, int cap_ = 4096) {
        host = std::move(h);
        R = host.rows; C = host.cols; cap = cap_; cap2 = std::min(R, 65536);
        gpu::linear_set_pack12(true);
        gpu::linear_tune.p12_min_weights = 0;
        p12 = gpu::mat_upload(host);
        if (!gpu::mat_is_p12(p12)) { *why = "not packed by mat_upload"; gpu::mat_release(p12); return false; }
        if (!gpu::head2_upload(host, h2, why)) { gpu::mat_release(p12); return false; }
        x = gpu::alloc((size_t)C * 4 + 64); z = gpu::alloc((size_t)R * 4); z2 = gpu::alloc((size_t)R * 4); U = gpu::alloc((size_t)R * 4);
        ab = gpu::alloc((size_t)R * 8);
        scr = gpu::alloc(gpu::head2_scratch_bytes(R, cap2)); out = gpu::alloc(gpu::cand_out_bytes(cap));
        cscr = gpu::alloc(gpu::cand_scratch_bytes(R)); cout = gpu::alloc(gpu::cand_out_bytes(cap));
        return true;
    }
    void free() {
        for (gpu::dptr p : {x, z, z2, U, scr, out, cscr, cout, ab}) gpu::release(p);
        gpu::mat_release(p12);
        gpu::head2_release(h2);
    }
};

struct Sel {
    u32 count = 0, maxbits = 0, status = 0, sel = 0;
    std::vector<int> id;            // ascending, when status == 0 and count <= cap
    std::vector<f32> val;
};
struct Eval {                       // one hidden state
    std::vector<f32> z;             // gpu::mv on the packed matrix
    std::map<u32, Sel> sel;         // head2_select per delta
    bool x_finite = true;
};
struct Tot {
    long long states = 0, bits_bad = 0, bound_bad = 0, bound_rows = 0, cand_bad = 0, host_bad = 0, sel = 0, voids = 0, over2 = 0, overcap = 0, tok_bad = 0, tok = 0,
              tok_two_pass = 0, argmax_differs = 0, void_unexpected = 0, void_missing = 0;
    std::string first;
    void note(const std::string& s) { if (first.empty()) first = s; }
};

static void load_x(Ctx& K, const std::vector<f32>& x, Eval& E, Tot& T) {
    E = Eval();
    for (f32 v : x) E.x_finite &= std::isfinite(v);
    gpu::upload(K.x, x.data(), (size_t)K.C * 4);
    gpu::mv(K.p12, K.x, K.z, 1);
    E.z = gpu::download_vec<f32>(K.z, (size_t)K.R);
    gpu::fill8(K.z2, 0x5A, (size_t)K.R * 4);
    gpu::head2_full(K.h2, K.x, K.z2);
    const std::vector<f32> z2 = gpu::download_vec<f32>(K.z2, (size_t)K.R);
    T.states++;
    for (int r = 0; r < K.R; r++)
        if (!same(E.z[(size_t)r], z2[(size_t)r])) {
            T.note(strf("row %d: mv(p12) 0x%08x, head2_full 0x%08x", r, fb(E.z[(size_t)r]), fb(z2[(size_t)r])));
            T.bits_bad++;
        }
}
static const Sel& select(Ctx& K, Eval& E, f32 delta, const gpu::Head2Mat* hm = nullptr) {
    auto it = E.sel.find(fb(delta));
    if (it != E.sel.end() && !hm) return it->second;
    Sel s;
    gpu::fill8(K.out, 0xEE, gpu::cand_out_bytes(K.cap));
    gpu::head2_select(hm ? *hm : K.h2, K.x, delta, K.U, K.scr, K.cap2, K.out, K.cap);
    std::vector<u32> h(gpu::cand_out_bytes(K.cap) / 4);
    gpu::download(h.data(), K.out, h.size() * 4);
    s.count = h[0]; s.maxbits = h[1]; s.status = h[2]; s.sel = h[3];
    if (s.status == 0 && s.count <= (u32)K.cap) {
        std::vector<std::pair<u32, u32>> p(s.count);
        for (u32 i = 0; i < s.count; i++) p[i] = {h[4 + 2 * (size_t)i], h[5 + 2 * (size_t)i]};
        std::sort(p.begin(), p.end());
        for (auto& q : p) { s.id.push_back((int)q.first); s.val.push_back(bf(q.second)); }
    }
    Sel& dst = E.sel[hm ? 0xFFFFFFFFu : fb(delta)];
    dst = std::move(s);
    return dst;
}
// (2): U (left in K.U by the last head2_select) against z
static void check_bound(Ctx& K, Eval& E, Tot& T, const Sel& s) {
    if (s.status == 1) return;                    // void: the engine runs the full pass
    const std::vector<f32> U = gpu::download_vec<f32>(K.U, (size_t)K.R);
    int au = -1, az = -1;
    for (int r = 0; r < K.R; r++) {
        const f32 z = E.z[(size_t)r], u = U[(size_t)r];
        T.bound_rows++;
        if (!(u >= z)) { T.bound_bad++; T.note(strf("row %d: U = %.9g < z = %.9g", r, (double)u, (double)z)); }
        if (au < 0 || u > U[(size_t)au]) au = r;
        if (az < 0 || z > E.z[(size_t)az]) az = r;
    }
    if (au != az) T.argmax_differs++;
}
// (3): head2_select against logits_cand on z and against the host rule
static void check_cands(Ctx& K, Eval& E, Tot& T, f32 delta, bool expect_void = false, const gpu::Head2Mat* hm = nullptr) {
    const Sel s = select(K, E, delta, hm);
    T.sel++;
    if (s.status == 1) {
        T.voids++;
        if (!expect_void && E.x_finite) { T.void_unexpected++; T.note(strf("delta %g: void selection on a finite state", (double)delta)); }
        return;
    }
    if (expect_void || !E.x_finite) { T.void_missing++; T.note(strf("delta %g: no void flag (status %u)", (double)delta, s.status)); return; }
    if (s.status == 2) {
        T.over2++;
        if (s.sel <= (u32)K.cap2) { T.cand_bad++; T.note(strf("delta %g: status 2 with %u selected <= cap2 %d", (double)delta, s.sel, K.cap2)); }
        return;
    }
    if (s.status != 0) { T.cand_bad++; T.note(strf("delta %g: status %u", (double)delta, s.status)); return; }
    std::vector<u32> hc(gpu::cand_out_bytes(K.cap) / 4);
    gpu::logits_cand(K.z, K.R, delta, K.cscr, K.cout, K.cap);          // K.z still holds mv(p12, x)
    gpu::download(hc.data(), K.cout, hc.size() * 4);
    // the host rule on z
    f32 M = -INFINITY;
    for (f32 v : E.z) if (v > M) M = v;
    const f32 Rh = r_host(M, delta);
    u32 nh = 0;
    for (f32 v : E.z) nh += v >= Rh;
    if (g_rule >= 0 && (nh != hc[0] || !(bf(hc[1]) == M))) { T.host_bad++; T.note(strf("delta %g: host rule %u candidates / max %.9g, logits_cand %u / %.9g", (double)delta, nh, (double)M, hc[0], (double)bf(hc[1]))); }
    if (s.count != hc[0] || s.maxbits != hc[1]) {
        T.cand_bad++;
        T.note(strf("delta %g: two-pass %u candidates / max 0x%08x (%u selected), logits_cand %u / 0x%08x", (double)delta, s.count, s.maxbits, s.sel, hc[0], hc[1]));
        return;
    }
    if (s.count > (u32)K.cap) { T.overcap++; return; }
    for (u32 i = 0; i < s.count; i++)
        if ((u32)s.id[i] != hc[4 + 2 * (size_t)i] || fb(s.val[i]) != hc[5 + 2 * (size_t)i]) {
            T.cand_bad++;
            T.note(strf("delta %g: candidate %u is (%d, 0x%08x), logits_cand (%u, 0x%08x)", (double)delta, i, s.id[i], fb(s.val[i]), hc[4 + 2 * (size_t)i], hc[5 + 2 * (size_t)i]));
            return;
        }
}
// the token the engine + generation loop produce with the two-pass head (see the header)
static int engine_token(Ctx& K, Eval& E, Sampler& smp, bool* two_pass) {
    f32 delta;
    *two_pass = false;
    if (!smp.cand_delta(&delta)) return smp.sample(E.z.data(), K.R);          // step(): full pass (bits of z, check (1))
    const Sel& s = select(K, E, delta);
    if (s.status != 0 || s.count > (u32)K.cap) return smp.sample(E.z.data(), K.R);   // full pass, then the old path
    const int tok = smp.sample_cands(s.id.data(), s.val.data(), (int)s.count, bf(s.maxbits));
    if (tok < 0) return smp.sample(E.z.data(), K.R);
    *two_pass = true;
    return tok;
}
static std::vector<SamplerParams> grid(bool full) {
    std::vector<SamplerParams> g;
    SamplerParams p;
    p.temperature = 0.0f;
    g.push_back(p);
    const std::vector<f32> Ts = full ? std::vector<f32>{0.05f, 0.3f, 0.7f, 1.0f, 1.5f, 2.5f} : std::vector<f32>{0.3f, 1.0f, 1.5f};
    const std::vector<f32> mp = full ? std::vector<f32>{0.005f, 0.05f, 0.5f, 1e-4f, 1.0f, 1e-9f, 0.0f} : std::vector<f32>{0.005f, 0.05f};
    struct Tail { f32 top_p; int top_k; };
    const std::vector<Tail> tails = full ? std::vector<Tail>{{1.0f, 0}, {0.9f, 0}, {0.3f, 0}, {1.0f, 1}, {1.0f, 5}, {0.95f, 40}} : std::vector<Tail>{{1.0f, 0}, {0.9f, 0}, {1.0f, 20}};
    for (f32 t : Ts)
        for (f32 m : mp)
            for (const Tail& tl : tails) {
                p.temperature = t; p.min_p = m; p.top_p = tl.top_p; p.top_k = tl.top_k;
                g.push_back(p);
            }
    return g;
}
static void check_sampler(Ctx& K, Eval& E, Tot& T, const std::vector<SamplerParams>& g, u64 seed, int draws) {
    bool finite_max = false;
    for (f32 v : E.z) finite_max |= std::isfinite(v);
    if (!finite_max) return;                      // Sampler::sample dies on a row without a finite logit (as the engine would)
    for (f32 v : E.z) if (v == INFINITY) return;  // +inf logits: both paths go through the full row; nothing to compare
    for (size_t i = 0; i < g.size(); i++) {
        SamplerParams p = g[i];
        p.seed = seed * 1000003ull + i;
        Sampler ref(p), eng(p);
        for (int d = 0; d < draws; d++) {
            const int a = ref.sample(E.z.data(), K.R);
            bool two = false;
            const int b = engine_token(K, E, eng, &two);
            T.tok++;
            T.tok_two_pass += two;
            if (a != b || memcmp(ref.rng().s, eng.rng().s, sizeof(ref.rng().s))) {
                T.tok_bad++;
                T.note(strf("T %g min_p %g top_p %g top_k %d draw %d: full row %d, two-pass %d", (double)p.temperature, (double)p.min_p, (double)p.top_p, p.top_k, d, a, b));
            }
        }
    }
}
static const std::vector<f32>& deltas() {
    static const std::vector<f32> d = {0.0f, -0.0f, -1e-3f, (f32)(0.3 * std::log(0.005)), (f32)std::log(0.005), (f32)(1.5 * std::log(0.005)), -40.0f, -FLT_TRUE_MIN, -1e30f, -FLT_MAX};
    return d;
}
static void run_state(Ctx& K, const std::vector<f32>& x, Tot& T, int sampler /*0 none, 1 small grid, 2 full*/, u64 seed, bool expect_void = false) {
    Eval E;
    load_x(K, x, E, T);
    bool first = true;
    for (f32 d : deltas()) {
        check_cands(K, E, T, d, expect_void);
        if (first) { check_bound(K, E, T, E.sel[fb(d)]); first = false; }
    }
    if (sampler) check_sampler(K, E, T, grid(sampler == 2), seed, 2);
}
static bool clean(const Tot& T) {
    return !T.bits_bad && !T.bound_bad && !T.cand_bad && !T.host_bad && !T.tok_bad && !T.void_unexpected && !T.void_missing;
}
static void report(const char* what, const Tot& T) {
    check(clean(T),
          "%s: %lld states; full pass: %lld rows differ; bound: %lld of %lld rows below z; %lld selections: %lld wrong, %lld host-rule mismatches, %lld void "
          "(%lld unexpected, %lld missing), %lld over cap2, %lld over cap; tokens: %lld of %lld differ (%lld through the two-pass candidates); "
          "argmax U != argmax z in %lld states%s%s",
          what, T.states, T.bits_bad, T.bound_bad, T.bound_rows, T.sel, T.cand_bad, T.host_bad, T.voids, T.void_unexpected, T.void_missing, T.over2, T.overcap, T.tok_bad, T.tok,
          T.tok_two_pass, T.argmax_differs, T.first.empty() ? "" : "; first: ", T.first.c_str());
}

// ---------------------------------------------------------------------------------------------- A1
static void part_a1() {
    printf("A1 the candidate threshold at its rounding boundary:\n");
    HostMat h;
    h.kind = MatKind::BF16; h.rows = 64; h.cols = 32;
    h.w.resize((size_t)64 * 32 * 2);
    u16* w = (u16*)h.w.data();
    for (int r = 0; r < 64; r++)
        for (int c = 0; c < 32; c++) w[r * 32 + c] = c ? 0x3F80 : r == 0 ? 0x4000 /* 2 */ : r < 8 ? 0x3F80 /* 1 */ : 0x3E80 /* 0.25 */;
    Ctx K;
    std::string why;
    if (!K.build(std::move(h), &why, 64)) { check(false, "A1 matrix refused: %s", why.c_str()); return; }
    std::mt19937_64 rng(20261220);
    int cases = 0, plain_ok = 0, fused_ok = 0, h2_same = 0, sane = 0, keep = 0;
    std::string first;
    for (int it = 0; it < 4000 && cases < 300; it++) {
        // x0 in [2^-13, 2^-12): there R has one bit less than the product 1e-4 * (...), the case where a fused and a
        // separate multiply round differently most often
        const f32 x0 = std::ldexp(1.0f + (f32)(rng() >> 40) / 16777216.0f, -13);
        const f32 M = 2.0f * x0;
        const double dc = (-(double)x0 + 1e-4 + 2e-4 * (double)x0) / (1.0 + 1e-4);
        if (!(dc < 0)) continue;
        const u32 b0 = fb((f32)dc);
        f32 found = 0;
        for (int k = -3000; k <= 3000 && found == 0; k++) {
            const f32 d = bf(b0 + (u32)k);
            if (!(d < 0)) continue;
            const f32 a = r_plain(M, d), b = r_fused(M, d);
            if ((x0 >= a) != (x0 >= b)) found = d;
        }
        if (found == 0) continue;
        cases++;
        std::vector<f32> x(32, 0.0f);
        x[0] = x0;
        Eval E;
        Tot T;
        load_x(K, x, E, T);
        sane += E.z[0] == M && E.z[1] == x0 && E.z[8] == 0.25f * x0 && T.bits_bad == 0;
        std::vector<u32> hc(gpu::cand_out_bytes(K.cap) / 4);
        gpu::logits_cand(K.z, K.R, found, K.cscr, K.cout, K.cap);
        gpu::download(hc.data(), K.cout, hc.size() * 4);
        const u32 want_plain = x0 >= r_plain(M, found) ? 8u : 1u, want_fused = x0 >= r_fused(M, found) ? 8u : 1u;
        plain_ok += hc[0] == want_plain;
        fused_ok += hc[0] == want_fused;
        keep += hc[0] == 8u;
        const Sel& s = select(K, E, found);
        const bool eq = s.status == 0 && s.count == hc[0] && s.maxbits == hc[1];
        h2_same += eq;
        if (!eq && first.empty()) first = strf("x0 %.9g delta %.9g: logits_cand %u candidates, two-pass %u (status %u)", (double)x0, (double)found, hc[0], s.count, s.status);
    }
    check(cases >= 100 && sane == cases, "A1: %d (x0, delta) pairs where the two evaluations of R disagree about the rows with logit x0 (%d with the expected exact logits)", cases, sane);
    check((plain_ok == cases) != (fused_ok == cases), "A1: gpu::logits_cand follows one evaluation in every case (plain %d, fused %d of %d; rows kept in %d)", plain_ok, fused_ok, cases, keep);
    g_rule = fused_ok == cases ? 1 : plain_ok == cases ? 0 : -1;
    check(h2_same == cases, "A1: head2_select keeps the same rows as logits_cand in all %d boundary cases%s%s", cases, first.empty() ? "" : "; first: ", first.c_str());
    K.free();
}

// ---------------------------------------------------------------------------------------------- A2
// rows sharing one 8-bit plane. roles: 0 nibbles 8, 1 nibbles 0, 2 nibbles 15, 3 nibble 0 / 15 by sign, 4 "P" (nibbles 8,
// |w| one high-mantissa step smaller in ~7 % of the columns), then random nibbles; the upper half also carries exceptions;
// three rows are exact copies of role 1 (ties). The rows are shuffled.
struct Twin {
    HostMat h;
    std::vector<int> sign;       // of the shared plane, per column
    std::vector<int> role_row;   // row of role 0..4
};
static Twin twin_mat(int rows, int cols, int e_lo, int e_hi, u32 seed) {
    std::mt19937 rng(seed);
    Twin t;
    std::vector<u16> tpl((size_t)cols);
    t.sign.resize((size_t)cols);
    for (int j = 0; j < cols / 32; j++) {
        const int E = e_lo + 14 + (int)(rng() % (u32)(e_hi - e_lo - 14 + 1));
        for (int k = 0; k < 32; k++) {
            const int d = k == 0 ? 0 : k == 1 ? 14 : (int)(rng() % 15u);
            const u32 s = rng() & 1u, hi = rng() & 7u;
            tpl[(size_t)(32 * j + k)] = (u16)((s << 15) | ((u32)(E - d) << 7) | (hi << 4));
            t.sign[(size_t)(32 * j + k)] = s ? -1 : 1;
        }
    }
    std::vector<std::vector<u16>> rw((size_t)rows, std::vector<u16>((size_t)cols));
    for (int r = 0; r < rows; r++) {
        const int role = r < 5 ? r : r >= rows - 3 ? 1 : 5;
        for (int c = 0; c < cols; c++) {
            u16 v = tpl[(size_t)c];
            u32 nib = role == 0 || role == 4 ? 8u : role == 1 ? 0u : role == 2 ? 15u : role == 3 ? (t.sign[(size_t)c] > 0 ? 0u : 15u) : (rng() & 15u);
            if (role == 4 && c % 15 == 3 && ((v >> 4) & 7u) >= 1) v = (u16)(v - 0x10);
            v = (u16)(v | nib);
            if (role == 5 && r >= rows / 2 && rng() % 100u == 0) {      // exceptions: +-0, a subnormal, a weight below the window
                const u32 k = rng() % 4u;
                const int e = (v >> 7) & 0xFF;
                v = k == 0 ? 0x0000 : k == 1 ? 0x8000 : k == 2 ? (u16)(1u + rng() % 100u) : (u16)((v & 0x807Fu) | ((u32)std::max(1, e - 20) << 7));
            }
            rw[(size_t)r][(size_t)c] = v;
        }
    }
    std::vector<int> perm((size_t)rows);
    for (int r = 0; r < rows; r++) perm[(size_t)r] = r;
    std::shuffle(perm.begin(), perm.end(), rng);
    t.h.kind = MatKind::BF16; t.h.rows = rows; t.h.cols = cols;
    t.h.w.resize((size_t)rows * cols * 2);
    t.role_row.assign(5, -1);
    for (int r = 0; r < rows; r++) {
        memcpy(t.h.w.data() + (size_t)perm[(size_t)r] * cols * 2, rw[(size_t)r].data(), (size_t)cols * 2);
        if (r < 5) t.role_row[(size_t)r] = perm[(size_t)r];
    }
    return t;
}
static std::vector<f32> twin_x(const Twin& t, int kind, f32 scale, u32 seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<f32> nd(0.0f, 1.0f);
    const int n = (int)t.sign.size();
    std::vector<f32> x((size_t)n);
    for (int c = 0; c < n; c++) {
        const f32 g = std::fabs(nd(rng)) * scale;
        x[(size_t)c] = kind == 0 ? -(f32)t.sign[(size_t)c] * g : kind == 1 ? (f32)t.sign[(size_t)c] * g : kind == 2 ? ((rng() & 1u) ? g : -g) : (rng() % 10u ? 0.0f : -(f32)t.sign[(size_t)c] * g);
    }
    return x;
}
static void part_a2() {
    printf("A2 rows that differ only in the dropped plane:\n");
    struct Shape { int rows, cols, e_lo, e_hi; const char* name; std::vector<f32> scales; f32 void_scale; };
    const std::vector<Shape> shapes = {
        {300, 3072, 100, 130, "3072 columns, exponent fields 100-130", {1.0f, 1e-6f, 1e6f, 1e-25f, 1e20f}, 0.0f},
        {300, 3072, 5, 24, "3072 columns, exponent fields 5-24 (the lowest accepted)", {1.0f, 1e25f, 1e-7f, 1e-9f, 1e30f}, 0.0f},
        {300, 3072, 235, 254, "3072 columns, exponent fields 235-254 (the highest finite)", {1e-30f, 1e-36f, 1e-25f}, 1.0f},
        {200, 1056, 100, 130, "1056 columns (2 warps, the second partly idle)", {1.0f, 1e-6f}, 0.0f},
        {200, 64, 110, 126, "64 columns (1 warp)", {1.0f, 1e4f}, 0.0f},
    };
    for (size_t si = 0; si < shapes.size(); si++) {
        const Shape& sh = shapes[si];
        Twin t = twin_mat(sh.rows, sh.cols, sh.e_lo, sh.e_hi, 4242u + (u32)si);
        Ctx K;
        std::string why;
        HostMat hm = t.h;
        if (!K.build(std::move(hm), &why)) { check(false, "A2 %s: refused: %s", sh.name, why.c_str()); continue; }
        Tot T;
        double tight = 0;
        for (size_t k = 0; k < sh.scales.size(); k++)
            for (int kind = 0; kind < 4; kind++) {
                const std::vector<f32> x = twin_x(t, kind, sh.scales[k], 900u + (u32)(si * 100 + k * 10 + (size_t)kind));
                run_state(K, x, T, k == 0 ? 2 : 1, 7000 + si * 100 + k * 10 + (u64)kind);
                // tightness of the bound on the aligned rows (reporting only; coarse values from the test hook)
                gpu::head2_coarse_debug(K.h2, K.x, K.ab);
                const std::vector<f32> ab = gpu::download_vec<f32>(K.ab, (size_t)K.R * 2);
                Eval E;
                Tot dummy;
                load_x(K, x, E, dummy);
                for (int r = 0; r < K.R; r++) {
                    const double B = ab[(size_t)K.R + r];
                    if (B > 0 && std::isfinite(B)) tight = std::max(tight, std::fabs((double)E.z[(size_t)r] - (double)ab[(size_t)r]) / B);
                }
            }
        report(strf("A2 %s (%d exceptions, at most %d in a row; worst |z - a| / B = %.5f)", sh.name, (int)K.h2.n_exc, K.h2.max_exc, tight).c_str(), T);
        check(T.argmax_differs > 0 && tight > 0.95 && tight <= 1.0, "A2 %s: the states are adversarial (argmax U != argmax z in %lld states, tightness %.5f)", sh.name, T.argmax_differs, tight);
        if (sh.void_scale > 0) {
            Tot V;
            for (int kind = 0; kind < 3; kind++) {
                Eval E;
                load_x(K, twin_x(t, kind, sh.void_scale, 55u + (u32)kind), E, V);
                for (f32 d : {0.0f, -5.3f}) check_cands(K, E, V, d, true);
            }
            check(V.voids == V.sel && V.bits_bad == 0 && V.void_missing == 0, "A2 %s: products beyond 2^100: every selection void (%lld of %lld), full pass identical (inf / NaN included)", sh.name, V.voids, V.sel);
        }
        if (si == 0) {
            // N: negative controls on the aligned state (kind 0: the nibble-0 rows hold the maximum, role 4 the largest bound)
            const std::vector<f32> x = twin_x(t, 0, 1.0f, 900u);
            gpu::Head2Mat weak = K.h2;
            weak.k1 = 0.0f;
            Eval E;
            Tot N;
            load_x(K, x, E, N);
            check_cands(K, E, N, 0.0f, false, &weak);
            check_bound(K, E, N, E.sel[0xFFFFFFFFu]);
            check(N.cand_bad > 0 && N.bound_bad > 0, "N1: without the quantisation term (k1 = 0) the test sees a wrong candidate set (%lld) and rows above their bound (%lld)", N.cand_bad, N.bound_bad);
            // a correct candidate list with its best row removed must change the greedy token and sampled tokens
            Eval E2;
            Tot N2;
            load_x(K, twin_x(t, 2, 1.0f, 902u), E2, N2);
            SamplerParams p;
            p.temperature = 0.05f; p.min_p = 1e-30f;
            f32 d;
            Sampler(p).cand_delta(&d);
            Sel s = select(K, E2, d);
            long long diff = 0, n = 0;
            bool greedy_differs = false;
            if (s.status == 0 && s.count >= 2 && s.count <= (u32)K.cap) {
                const f32 mx = bf(s.maxbits);
                size_t drop = 0;
                for (size_t i = 0; i < s.id.size(); i++) if (s.val[i] == mx) { drop = i; break; }
                std::vector<int> id = s.id;
                std::vector<f32> val = s.val;
                id.erase(id.begin() + (long long)drop);
                val.erase(val.begin() + (long long)drop);
                f32 m2 = -INFINITY;
                for (f32 v : val) m2 = std::max(m2, v);
                SamplerParams g;
                g.temperature = 0.0f;
                Sampler ga(g), gb(g);
                greedy_differs = ga.sample(E2.z.data(), K.R) != gb.sample_cands(id.data(), val.data(), (int)id.size(), m2);
                for (u64 seed = 0; seed < 200; seed++) {
                    p.seed = seed;
                    Sampler a(p), b(p);
                    n++;
                    diff += a.sample(E2.z.data(), K.R) != b.sample_cands(id.data(), val.data(), (int)id.size(), m2);
                }
            }
            check(greedy_differs && diff > 0, "N2: a candidate list without its best row changes the greedy token and %lld of %lld tokens sampled at T = 0.05 (%u candidates)", diff, n, s.count);
        }
        if (si == 0) {
            // A3 capacity edges on a state where every row is a candidate (delta -1e30): count = rows
            const std::vector<f32> x = twin_x(t, 2, 1.0f, 31u);
            gpu::upload(K.x, x.data(), (size_t)K.C * 4);
            auto run = [&](int cap, int cap2, u32 h[4]) {
                gpu::dptr o = gpu::alloc(gpu::cand_out_bytes(cap));
                gpu::head2_select(K.h2, K.x, -1e30f, K.U, K.scr, cap2, o, cap);
                gpu::download(h, o, 16);
                gpu::release(o);
            };
            u32 a[4], b[4], c[4], d[4];
            run(K.R, K.R, a); run(K.R - 1, K.R, b); run(K.R, K.R - 1, c); run(1, 1, d);
            check(a[0] == (u32)K.R && a[2] == 0 && b[0] == (u32)K.R && b[2] == 0 && c[2] == 2 && c[3] == (u32)K.R && d[2] == 2,
                  "A3: %d candidates with cap = %d and cap - 1 reported (status %u, %u); cap2 = rows - 1 and cap2 = 1: status %u, %u (full pass)", K.R, K.R, a[2], b[2], c[2], d[2]);
        }
        K.free();
    }
}

// ---------------------------------------------------------------------------------------------- real head
static void exact_rows(Ctx& K, const std::vector<f32>& x, Eval& E, const std::vector<int>& rows, long long* bad_z, long long* bad_u, double* worst) {
    const std::vector<f32> U = gpu::download_vec<f32>(K.U, (size_t)K.R);
    const u16* w = (const u16*)K.host.w.data();
    const int nw = ((K.C / 32 + 31) / 32);
    const double u = std::ldexp(1.0, -24), n = 8 + 2 + 5 + nw + K.h2.max_exc, gam = n * u / (1 - n * u);
    for (int r : rows) {
        double Z = 0, S = 0;
        for (int c = 0; c < K.C; c++) {
            const double p = (double)w16(w[(size_t)r * K.C + c]) * (double)x[(size_t)c];
            Z += p;
            S += std::fabs(p);
        }
        const double tol = gam * S + 1e-12 * S + 1e-30, e = std::fabs((double)E.z[(size_t)r] - Z);
        if (!(e <= tol)) (*bad_z)++;
        if (S > 0) *worst = std::max(*worst, e / (gam * S));
        if (std::isfinite(U[(size_t)r]) && !((double)U[(size_t)r] >= Z - 1e-12 * S)) (*bad_u)++;
    }
}
static void part_real(const std::string& ckpt, const std::vector<std::string>& files, int max_states) {
    printf("real head (%s):\n", ckpt.c_str());
    Checkpoint ck = Checkpoint::open(ckpt);
    HeadHost hh = load_head(ck);
    Ctx K;
    std::string why;
    if (!K.build(std::move(hh.out), &why)) { check(false, "real head refused: %s", why.c_str()); return; }
    check(K.h2.bytes == gpu::mat_vram_bytes(K.p12), "real head %d x %d: planes + table %zu bytes, packed copy %zu bytes (%zu exceptions, at most %d in a row)", K.R, K.C, K.h2.bytes,
          gpu::mat_vram_bytes(K.p12), K.h2.n_exc, K.h2.max_exc);
    const u16* w = (const u16*)K.host.w.data();
    const int R = K.R, C = K.C;
    auto row = [&](int r) { std::vector<f32> v((size_t)C); for (int c = 0; c < C; c++) v[(size_t)c] = w16(w[(size_t)r * C + c]); return v; };
    std::mt19937 rng(77);

    // recorded states
    std::vector<std::vector<f32>> hs;
    for (const std::string& f : files) {
        FILE* fp = fopen(f.c_str(), "rb");
        if (!fp) die("t_h2adv: cannot open %s", f.c_str());
        std::vector<f32> v((size_t)C);
        while (fread(v.data(), 4, (size_t)C, fp) == (size_t)C) hs.push_back(v);
        fclose(fp);
    }
    if (max_states > 0 && (int)hs.size() > max_states) {       // an even subsample
        std::vector<std::vector<f32>> s;
        for (int i = 0; i < max_states; i++) s.push_back(hs[(size_t)((long long)i * (long long)hs.size() / max_states)]);
        hs.swap(s);
    }
    double hnorm = 60.0;
    if (!hs.empty()) {
        Tot T;
        long long bad_z = 0, bad_u = 0, nex = 0;
        double worst = 0, ns = 0;
        for (size_t i = 0; i < hs.size(); i++) {
            run_state(K, hs[i], T, i % 8 == 0 ? 2 : 1, 100000 + i);
            double s = 0;
            for (f32 v : hs[i]) s += (double)v * v;
            ns += std::sqrt(s);
            if (i % 16 == 0) {
                Eval E;
                Tot d;
                load_x(K, hs[i], E, d);
                select(K, E, 0.0f);
                std::vector<int> rows;
                std::vector<int> ord((size_t)R);
                for (int r = 0; r < R; r++) ord[(size_t)r] = r;
                std::partial_sort(ord.begin(), ord.begin() + 64, ord.end(), [&](int a, int b) { return E.z[(size_t)a] > E.z[(size_t)b]; });
                rows.assign(ord.begin(), ord.begin() + 64);
                for (int k = 0; k < 600; k++) rows.push_back((int)(rng() % (u32)R));
                exact_rows(K, hs[i], E, rows, &bad_z, &bad_u, &worst);
                nex += (long long)rows.size();
            }
        }
        hnorm = ns / (double)hs.size();
        report(strf("recorded states (mean norm %.1f)", hnorm).c_str(), T);
        check(bad_z == 0 && bad_u == 0, "recorded states: exact logits (double) of %lld rows: |z - Z| within the rounding model in all but %lld (worst %.3f of it), U >= Z in all but %lld", nex, bad_z, worst, bad_u);
    } else printf("  (no --states file: recorded states not tested)\n");

    // constructed states
    Tot T;
    u64 seed = 500000;
    std::vector<double> norm((size_t)R);
    for (int r = 0; r < R; r++) {
        double s = 0;
        for (int c = 0; c < C; c++) { const double v = w16(w[(size_t)r * C + c]); s += v * v; }
        norm[(size_t)r] = std::sqrt(s);
    }
    std::vector<int> ord((size_t)R);
    for (int r = 0; r < R; r++) ord[(size_t)r] = r;
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return norm[(size_t)a] > norm[(size_t)b]; });
    printf("    row norms: largest %.4f (row %d), median %.4f, smallest %.4g (row %d)\n", norm[(size_t)ord[0]], ord[0], norm[(size_t)ord[(size_t)R / 2]], norm[(size_t)ord[(size_t)R - 1]], ord[(size_t)R - 1]);
    std::vector<int> pick = {ord[0], ord[1], ord[2], ord[3], ord[4], ord[5], ord[(size_t)R / 2], ord[(size_t)R - 1], ord[(size_t)R - 2]};
    const std::vector<f32> base = hs.empty() ? std::vector<f32>() : hs[std::min(hs.size() - 1, hs.size() / 2 + 7)];
    for (int r : pick) {
        const std::vector<f32> wr = row(r);
        std::vector<f32> x((size_t)C);
        // the row's direction at the norm of a hidden state
        const double nr = norm[(size_t)r] > 0 ? norm[(size_t)r] : 1.0;
        for (int c = 0; c < C; c++) x[(size_t)c] = (f32)(wr[(size_t)c] / nr * hnorm);
        run_state(K, x, T, 2, seed++);
        // the row's sign pattern
        for (int c = 0; c < C; c++) x[(size_t)c] = (wr[(size_t)c] < 0 ? -1.0f : 1.0f) * (f32)(hnorm / std::sqrt((double)C));
        run_state(K, x, T, 1, seed++);
        // the pattern that aligns the row's quantisation errors (w - w^ has the sign of (nibble - 8) * sign(w)), both ways
        for (int dir = 0; dir < 2; dir++) {
            for (int c = 0; c < C; c++) {
                const u16 v = w[(size_t)r * C + c];
                const f32 sg = ((v & 0x8000u) ? -1.0f : 1.0f) * ((v & 15u) >= 8 ? 1.0f : -1.0f) * (dir ? -1.0f : 1.0f);
                const f32 mag = base.empty() ? (f32)(hnorm / std::sqrt((double)C)) : std::fabs(base[(size_t)c]);
                x[(size_t)c] = sg * mag;
            }
            run_state(K, x, T, 1, seed++);
        }
    }
    // one-hot states: z_r = w[r][c] * s, thousands of exactly tied rows (BF16 has 128 mantissas per binade)
    {
        std::vector<int> cols = {0, 1, 31, 32, 1535, 3071 % C};
        // a column that holds an exception in some row
        if (K.h2.n_exc) cols.push_back((int)(gpu::download_vec<u32>(K.h2.ent, 1)[0] >> 16));
        for (int c : cols)
            for (f32 s : {1.0f, -1.0f, 37.5f, -1e-3f}) {
                std::vector<f32> x((size_t)C, 0.0f);
                x[(size_t)c] = s;
                run_state(K, x, T, 1, seed++);
            }
    }
    // the zero state and scaled states
    run_state(K, std::vector<f32>((size_t)C, 0.0f), T, 1, seed++);
    if (!base.empty()) {
        for (int e : {-140, -125, -100, -60, -30, 20, 60, 85}) {
            std::vector<f32> x = base;
            for (f32& v : x) v = std::ldexp(v, e);
            run_state(K, x, T, 1, seed++);
        }
        // two best rows brought together: x(t) = x + t (w_r2 - w_r1); the gap z_r1 - z_r2 falls linearly in t
        Eval E;
        Tot d;
        load_x(K, base, E, d);
        int r1 = 0;
        for (int r = 1; r < R; r++) if (E.z[(size_t)r] > E.z[(size_t)r1]) r1 = r;
        int r2 = r1 == 0 ? 1 : 0;
        for (int r = 0; r < R; r++) if (r != r1 && E.z[(size_t)r] > E.z[(size_t)r2]) r2 = r;
        const std::vector<f32> a = row(r1), b = row(r2);
        double dd = 0;
        for (int c = 0; c < C; c++) dd += ((double)b[(size_t)c] - a[(size_t)c]) * ((double)b[(size_t)c] - a[(size_t)c]);
        auto at = [&](double t) { std::vector<f32> x = base; for (int c = 0; c < C; c++) x[(size_t)c] = (f32)((double)x[(size_t)c] + t * ((double)b[(size_t)c] - a[(size_t)c])); return x; };
        auto gap = [&](double t) {
            const std::vector<f32> x = at(t);
            gpu::upload(K.x, x.data(), (size_t)C * 4);
            gpu::mv(K.p12, K.x, K.z, 1);
            f32 z1, z2;
            gpu::download(&z1, K.z + 4 * (gpu::dptr)r1, 4);
            gpu::download(&z2, K.z + 4 * (gpu::dptr)r2, 4);
            return (double)z1 - (double)z2;
        };
        double lo = 0, hi = 2.0 * ((double)E.z[(size_t)r1] - (double)E.z[(size_t)r2]) / dd;
        if (gap(hi) < 0) {
            for (int it = 0; it < 60; it++) { const double mid = 0.5 * (lo + hi); if (gap(mid) >= 0) lo = mid; else hi = mid; }
            printf("    near tie of rows %d and %d: gap %.3g at t = %.17g, %.3g just after\n", r1, r2, gap(lo), lo, gap(hi));
            for (double t : {lo, hi, 0.5 * (lo + hi), lo * (1 - 1e-7), hi * (1 + 1e-7)}) run_state(K, at(t), T, 2, seed++);
        } else printf("    (near-tie bisection skipped: the gap did not change sign)\n");
    }
    report("constructed states (row directions, aligned errors, one-hot, zero, scaled, near tie)", T);
    // beyond the certifiable range: void, full pass identical
    if (!base.empty()) {
        Tot V;
        for (int e : {100, 110}) {
            std::vector<f32> x = base;
            for (f32& v : x) v = std::ldexp(v, e);
            Eval E;
            load_x(K, x, E, V);
            for (f32 dl : {0.0f, -5.3f}) check_cands(K, E, V, dl, true);
        }
        std::vector<f32> x = base;
        x[7] = NAN;
        Eval E;
        load_x(K, x, E, V);
        check_cands(K, E, V, 0.0f, true);
        x[7] = -INFINITY;
        load_x(K, x, E, V);
        check_cands(K, E, V, 0.0f, true);
        check(V.voids == V.sel && V.bits_bad == 0 && V.void_missing == 0, "states scaled by 2^100 / 2^110, NaN, -inf: every selection void (%lld of %lld), full pass identical", V.voids, V.sel);
    }
    K.free();
}

int main(int argc, char** argv) {
    std::string ckpt;
    std::vector<std::string> files;
    int max_states = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--real") && i + 1 < argc) ckpt = argv[++i];
        else if (!strcmp(argv[i], "--states")) { while (i + 1 < argc && argv[i + 1][0] != '-') files.push_back(argv[++i]); }
        else if (!strcmp(argv[i], "--max-states") && i + 1 < argc) max_states = atoi(argv[++i]);
        else die("usage: t_h2adv [--real <ckpt dir> [--states FILE...] [--max-states N]]");
    }
    gpu::init();
    part_a1();
    part_a2();
    if (!ckpt.empty()) part_real(ckpt, files, max_states);
    printf("\n%d passed, %d failed\nALL: %s\n", g_pass, g_fail, g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
