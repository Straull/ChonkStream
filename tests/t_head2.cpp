// t_head2 — the two-plane output head and its certified two-pass selection (src/gpu/head2.h) against the 12-bit
// packed mat-vec (gpu::mv on a p12 matrix, linear.h) and the full-row candidate rule (gpu::logits_cand, small.h).
//   t_head2.exe [--real <ckpt dir> <dump.npz>...] [--bench N]
// Synthetic part (small matrices, a few MB of VRAM):
//   S1 head2_full is bit-identical to gpu::mv(p12) for random rows, rows with exceptions (zeros, subnormals, weights
//      outside the 15-binade window, large ones), and x with huge / tiny / denormal / zero / NaN / inf entries
//      (NaN compared as "both NaN").
//   S2 the bound: |z_r - a_r| <= B_r for every row (z = the exact pass, a / B from head2_coarse_debug), including x
//      built to reach the worst case (x_c = sign(w_c - w^_c) * |x_c|: the quantisation errors all add up), huge norms
//      and denormals; the tightest ratio is printed.
//   S3 head2_select returns exactly what gpu::logits_cand returns on the full row (same rows, same maximum, same values
//      bit for bit), for delta 0 (greedy), -1e-3, T ln(min_p) at T = 0.3 / 1 / 1.5 with min_p 0.005, -40, on the
//      random x, the worst-case x and near-tie matrices (rows equal up to their low mantissa nibble); more candidates
//      than cap and more selected rows than cap2 are reported; NaN / inf in x make the selection void.
//   S4 negative controls: a bound with k1 = 0 (no quantisation term) misses kept rows on the worst-case x; one flipped
//      L-plane nibble makes head2_full differ from gpu::mv.
//   S5 the draft head's module (headdraft.h) on 2048 x 3072 matrices with and without exceptions: the certified pass for
//      four states, run in 9 pieces, bounds every exact logit from above (random, worst-case, denormal, huge x) and gives
//      the candidates of head2_select; NaN in one state voids that state only; checkpoints restore the saved bytes.
// Real part (--real: the checkpoint's output.weight, 2.5 GB of VRAM, run under the GPU lock): S1 / S2 / S3 on the
//   hidden states "h" of the dumps, the distribution of the selected-row counts, and with --bench N a timing of
//   gpu::mv(p12), head2_full and head2_select (N launches each, GPU events).
// Prints "ALL: PASS" and returns 0 when every check passes.
#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstring>
#include <random>

#include "../src/gpu/head2.h"
#include "../src/gpu/headdraft.h"
#include "../src/gpu/small.h"
#include "../src/load/ckpt.h"
#include "../src/load/dense.h"
#include "../src/model/npz.h"

using namespace nc;

static int g_pass = 0, g_fail = 0;
static void check(bool ok, const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    printf("  %s ", ok ? "ok  " : "FAIL");
    vprintf(fmt, ap);
    printf("\n");
    va_end(ap);
    (ok ? g_pass : g_fail)++;
}
static u32 fb(f32 v) { u32 b; memcpy(&b, &v, 4); return b; }
static f32 bf(u32 b) { f32 v; memcpy(&v, &b, 4); return v; }
static bool same(f32 a, f32 b) { return (std::isnan(a) && std::isnan(b)) || fb(a) == fb(b); }

struct Pair {
    gpu::Mat p12;
    gpu::Head2Mat h2;
    int rows = 0, cols = 0;
    HostMat host;
};
static bool make(const HostMat& h, Pair& P, std::string* why) {
    P.rows = h.rows; P.cols = h.cols; P.host = h;
    gpu::linear_set_pack12(true);
    gpu::linear_tune.p12_min_weights = 0;
    P.p12 = gpu::mat_upload(h);
    if (!gpu::mat_is_p12(P.p12)) die("t_head2: the test matrix was not packed");
    return gpu::head2_upload(h, P.h2, why);
}
static void release(Pair& P) {
    gpu::mat_release(P.p12);
    gpu::head2_release(P.h2);
}

// random BF16 matrix: gaussian weights of scale s; frac_exc of the weights replaced by special values
static HostMat rand_mat(int rows, int cols, u32 seed, float s, double frac_exc, bool big_exc) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, s);
    std::uniform_real_distribution<double> ud(0, 1);
    HostMat h;
    h.kind = MatKind::BF16; h.rows = rows; h.cols = cols;
    h.w.resize((size_t)rows * cols * 2);
    u16* w = (u16*)h.w.data();
    for (size_t i = 0; i < (size_t)rows * cols; i++) {
        f32 v = nd(rng);
        if (ud(rng) < frac_exc) {
            const int k = (int)(ud(rng) * 5);
            v = k == 0 ? 0.0f : k == 1 ? -0.0f : k == 2 ? bf(0x00010000u * (1 + (u32)(ud(rng) * 100))) /* subnormal */
                : k == 3 ? v * 1e-6f /* below the window */ : (big_exc ? v * 3e3f : v * 1e-9f);
        }
        w[i] = (u16)(fb(v) >> 16);
    }
    return h;
}
static std::vector<f32> rand_x(int n, u32 seed, float s, int kind) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, s);
    std::vector<f32> x((size_t)n);
    for (int i = 0; i < n; i++) x[(size_t)i] = nd(rng);
    if (kind == 1) for (int i = 0; i < n; i += 7) x[(size_t)i] = bf(0x00000100u + (u32)i);   // denormals
    if (kind == 2) for (int i = 0; i < n; i += 3) x[(size_t)i] = 0.0f;
    return x;
}

struct Dev {
    gpu::dptr x = 0, z = 0, ab = 0, U = 0, scr = 0, out = 0, cscr = 0, cout = 0;
    int rows = 0, cols = 0, cap = 0, cap2 = 0;
    void init(int r, int c, int cap_) {
        rows = r; cols = c; cap = cap_; cap2 = std::min(r, 65536);
        x = gpu::alloc((size_t)c * 4 + 64); z = gpu::alloc((size_t)r * 4); ab = gpu::alloc((size_t)r * 8); U = gpu::alloc((size_t)r * 4);
        scr = gpu::alloc(gpu::head2_scratch_bytes(r, cap2)); out = gpu::alloc(gpu::cand_out_bytes(cap));
        cscr = gpu::alloc(gpu::cand_scratch_bytes(r)); cout = gpu::alloc(gpu::cand_out_bytes(cap));
    }
    void free() { for (gpu::dptr p : {x, z, ab, U, scr, out, cscr, cout}) gpu::release(p); }
};

// one hidden state against one pair: S1 (bits), S2 (bound), S3 (selection) for the given deltas. Returns false on a
// failure (details printed by the caller's summary); stats accumulate.
struct Acc {
    long long rows_bits_bad = 0, bound_bad = 0, sel_bad = 0, val_bad = 0, states = 0, steps = 0, flags = 0, over_cap = 0;
    double ratio_max = 0;                 // max |z - a| / B
    std::vector<int> counts;
    std::string first;
};
static void one(Pair& P, Dev& D, const std::vector<f32>& x, const std::vector<f32>& deltas, Acc& A, bool expect_flag = false) {
    const int R = P.rows;
    gpu::upload(D.x, x.data(), x.size() * 4);
    gpu::mv(P.p12, D.x, D.z, 1);
    std::vector<f32> z = gpu::download_vec<f32>(D.z, (size_t)R);
    gpu::fill8(D.z, 0xCD, (size_t)R * 4);
    gpu::head2_full(P.h2, D.x, D.z);
    std::vector<f32> z2 = gpu::download_vec<f32>(D.z, (size_t)R);
    A.states++;
    for (int r = 0; r < R; r++)
        if (!same(z[(size_t)r], z2[(size_t)r])) {
            if (A.first.empty()) A.first = strf("S1 row %d: mv %.9g (0x%08x), head2_full %.9g (0x%08x)", r, z[(size_t)r], fb(z[(size_t)r]), z2[(size_t)r], fb(z2[(size_t)r]));
            A.rows_bits_bad++;
        }
    bool finite = true;
    for (f32 v : x) finite &= std::isfinite(v);
    if (finite) {
        gpu::head2_coarse_debug(P.h2, D.x, D.ab);
        std::vector<f32> ab = gpu::download_vec<f32>(D.ab, (size_t)R * 2);
        for (int r = 0; r < R; r++) {
            const double a = ab[(size_t)r], B = ab[(size_t)R + r], e = fabs((double)z[(size_t)r] - a);
            if (!(B >= 0) || !std::isfinite(B)) continue;          // a void bound is caught by the flag below
            if (!(e <= B)) {
                if (A.first.empty()) A.first = strf("S2 row %d: |z - a| = %.9g > B = %.9g (z %.9g, a %.9g)", r, e, B, z[(size_t)r], a);
                A.bound_bad++;
            }
            if (B > 0) A.ratio_max = std::max(A.ratio_max, e / B);
        }
    }
    std::vector<u32> h(gpu::cand_out_bytes(D.cap) / 4), hc(gpu::cand_out_bytes(D.cap) / 4);
    for (f32 delta : deltas) {
        gpu::fill8(D.out, 0xAB, gpu::cand_out_bytes(D.cap));
        gpu::head2_select(P.h2, D.x, delta, D.U, D.scr, D.cap2, D.out, D.cap);
        gpu::download(h.data(), D.out, h.size() * 4);
        A.steps++;
        const u32 cnt = h[0], status = h[2], sel = h[3];
        if (status == 1) {
            A.flags++;
            if (!expect_flag) { if (A.first.empty()) A.first = strf("S3 unexpected void selection (finite x %d)", (int)finite); A.sel_bad++; }
            continue;
        }
        if (expect_flag) { if (A.first.empty()) A.first = "S3 no void flag on a non-finite x"; A.sel_bad++; continue; }
        if (status == 2) { A.over_cap++; continue; }
        if (status != 0 || sel < 1) { if (A.first.empty()) A.first = strf("S3 status %u, %u selected", status, sel); A.sel_bad++; continue; }
        A.counts.push_back((int)sel);
        // the reference: logits_cand on the full row; the same set, maximum and values
        gpu::upload(D.z, z.data(), (size_t)R * 4);
        gpu::logits_cand(D.z, R, delta, D.cscr, D.cout, D.cap);
        gpu::download(hc.data(), D.cout, hc.size() * 4);
        if (hc[0] != cnt || hc[1] != h[1]) {
            if (A.first.empty()) A.first = strf("S3 delta %g: %u candidates / max 0x%08x, logits_cand %u / 0x%08x (%u selected)", delta, cnt, h[1], hc[0], hc[1], sel);
            A.sel_bad++;
            continue;
        }
        const u32 m = std::min(cnt, (u32)D.cap);
        std::vector<std::pair<u32, u32>> a((size_t)m), b((size_t)m);
        for (u32 i = 0; i < m; i++) { a[i] = {h[4 + 2 * i], h[5 + 2 * i]}; b[i] = {hc[4 + 2 * i], hc[5 + 2 * i]}; }
        std::sort(a.begin(), a.end());
        if (a != b) {
            if (A.first.empty()) A.first = strf("S3 delta %g: candidate pairs differ from logits_cand's", delta);
            A.val_bad++;
        }
    }
}
static void report(const char* what, const Acc& A, bool want_sel = true) {
    check(A.rows_bits_bad == 0, "%s: head2_full bit-identical to gpu::mv(p12) (%lld states, %lld rows differ)", what, A.states, A.rows_bits_bad);
    check(A.bound_bad == 0, "%s: |z - a| <= B on every row (worst |z - a| / B = %.4f)", what, A.ratio_max);
    if (want_sel)
        check(A.sel_bad == 0 && A.val_bad == 0, "%s: candidates = logits_cand's on the full row (rows, maximum, values bit for bit; %lld selections, %lld over cap2, %lld void)%s%s", what,
              A.steps, A.over_cap, A.flags, A.first.empty() ? "" : "; first: ", A.first.c_str());
    else if (!A.first.empty()) printf("        first: %s\n", A.first.c_str());
}
static void dist(const char* what, std::vector<int> c) {
    if (c.empty()) return;
    std::sort(c.begin(), c.end());
    double s = 0;
    for (int v : c) s += v;
    auto q = [&](double p) { return c[std::min(c.size() - 1, (size_t)(p * (double)c.size()))]; };
    printf("    %s: %zu selections, rows re-scored: min %d median %d mean %.1f p90 %d p99 %d max %d\n", what, c.size(), c.front(), q(0.5), s / (double)c.size(), q(0.9),
           q(0.99), c.back());
}

// worst-case x for row r: the quantisation errors of row r all of one sign
static std::vector<f32> worst_x(const HostMat& h, int r, u32 seed) {
    std::vector<f32> x = rand_x(h.cols, seed, 1.0f, 0);
    const u16* w = (const u16*)h.w.data() + (size_t)r * h.cols;
    for (int c = 0; c < h.cols; c++) {
        const u32 lo = w[c] & 15u;          // low mantissa nibble: w - w^ has the sign of (lo - 8) * sign(w)
        const float sg = ((w[c] & 0x8000u) ? -1.0f : 1.0f) * (lo >= 8 ? 1.0f : -1.0f);
        x[(size_t)c] = sg * fabsf(x[(size_t)c]);
    }
    return x;
}

static void draft_module(double frac_exc, bool big) {
    const int V = 2048, C = 3072, cap = 4096;
    Pair P;
    std::string why;
    if (!make(rand_mat(V, C, 77, 0.02f, frac_exc, big), P, &why)) { check(false, "S5 head2_upload: %s", why.c_str()); return; }
    gpu::DraftMat d;
    if (!gpu::draft_upload(P.host, P.h2, d, &why)) { check(false, "S5 draft_upload: %s", why.c_str()); return; }
    Dev D;
    D.init(V, C, cap);
    const int np = gpu::cert_parts(V);
    const gpu::dptr X4 = gpu::alloc(16 * C), hn = gpu::alloc(16), U4 = gpu::alloc(16 * V), part4 = gpu::alloc(32 * (size_t)np);
    const u16* W = (const u16*)P.host.w.data();
    long long low = 0, diff = 0, voids = 0, n = 0;
    double least = 1e30;
    gpu::dptr word_d = 0, what = gpu::alloc(16);
    u64* word = (u64*)gpu::alloc_mapped(64, &word_d);
    word[0] = word[1] = 0;
    u32 asked = 0;
    int late_bad = 0;
    for (int rep = 0; rep < 6; rep++) {
        std::vector<std::vector<f32>> xs;
        for (int v = 0; v < 4; v++) {
            std::vector<f32> x = rand_x(C, 1000u + (u32)(4 * rep + v), rep == 4 ? 1e12f : rep == 5 ? 1e-30f : 2.0f, rep == 3 ? 1 : v == 2 ? 2 : 0);
            if (v == 1)                                     // the quantisation errors of one row all add up
                for (int c = 0; c < C; c++) {
                    const u16 b = W[(size_t)(rep * 100) * C + c];
                    const f32 w = bf((u32)b << 16), q = bf((u32)(u16)((b & 0xFFF0u) | 8u) << 16);
                    x[(size_t)c] = w >= q ? std::fabs(x[(size_t)c]) : -std::fabs(x[(size_t)c]);
                }
            if (rep == 2 && v == 3) x[17] = NAN;
            xs.push_back(x);
            gpu::upload(D.x, x.data(), x.size() * 4);
            gpu::draft_prepare(d, D.x, X4 + 4 * (gpu::dptr)C * v, hn + 4 * (gpu::dptr)v);
        }
        gpu::draft_rank(d, D.U, gpu::head2_part(D.scr));    // must launch; its values carry no promise
        if (rep % 2) for (int i = 8; i >= 0; i--) gpu::cert_piece(P.h2, d, X4, hn, U4, part4, i, 9);
        else {                                              // chosen after the launch: 2, 0, 3 and 1 of them, then one launch without a word, then the rest
            gpu::fill8(U4, 0xC5, 16 * V);
            int from = 0;
            for (int n : {2, 0, 3, 1, -1, 3}) {
                const u32 want = ++asked;
                gpu::cert_pieces_asked(P.h2, d, X4, hn, U4, part4, 9, 3, word_d, want, what, word_d + 8);
                gpu::flush();
                if (n >= 0) { *(volatile u64*)word = (u64)want << 32 | (u64)n << 8 | (u64)from; from += n; }
                gpu::sync();
                late_bad += *(volatile u32*)(word + 1) != (n < 0);
                *(volatile u32*)(word + 1) = 0;
            }
            late_bad += from != 9;
        }
        const std::vector<f32> u = gpu::download_vec<f32>(U4, 4 * (size_t)V);
        for (int v = 0; v < 4; v++) {
            gpu::upload(D.x, xs[(size_t)v].data(), (size_t)C * 4);
            gpu::head2_full(P.h2, D.x, D.z);
            const std::vector<f32> z = gpu::download_vec<f32>(D.z, V);
            const bool nan = rep == 2 && v == 3;
            if (!nan) for (int r = 0; r < V; r++) { low += !(u[(size_t)v * V + r] >= z[(size_t)r]); if (rep < 3) least = std::min(least, (double)u[(size_t)v * V + r] - z[(size_t)r]); }
            for (f32 delta : {0.0f, -0.3f, -5.3f}) {
                std::vector<u32> h[2];
                for (int k = 0; k < 2; k++) {
                    if (k) gpu::head2_select(P.h2, D.x, delta, D.U, D.scr, D.cap2, D.out, cap);
                    else gpu::head2_tail(P.h2, X4 + 4 * (gpu::dptr)C * v, delta, 0, U4 + 4 * (gpu::dptr)V * v, part4 + 8 * (gpu::dptr)np * v, np, D.scr, D.cap2, D.out, cap);
                    h[k] = gpu::download_vec<u32>(D.out, gpu::cand_out_bytes(cap) / 4);
                }
                n++;
                if (nan) { voids += h[0][2] == 1 && h[1][2] == 1; continue; }
                std::vector<std::pair<u32, u32>> q[2];
                for (int k = 0; k < 2; k++) { for (u32 i = 0; i < h[k][0]; i++) q[k].push_back({h[k][4 + 2 * i], h[k][5 + 2 * i]}); std::sort(q[k].begin(), q[k].end()); }
                diff += h[0][2] != 0 || h[1][2] != 0 || h[0][1] != h[1][1] || q[0] != q[1];
            }
        }
    }
    check(low == 0, "S5 exceptions %g: four-state bound >= exact logit on every row (%lld violations, least margin %.4g)", frac_exc, low, least);
    check(diff == 0 && voids == 3, "S5 candidates of the four-state pass = head2_select on %lld cases (%lld differ); NaN state void %lld of 3", n, diff, voids);
    check(late_bad == 0, "S5 pieces chosen by a word after the launch; without a word none runs and the host is told");
    gpu::release(what);
    gpu::free_pinned(word);
    // checkpoints
    std::vector<u8> a(300000), b(48);
    for (size_t i = 0; i < a.size(); i++) a[i] = (u8)(i * 7 + (i >> 9));
    for (size_t i = 0; i < b.size(); i++) b[i] = (u8)(200 - i);
    a.resize(a.size() / 16 * 16);
    const gpu::dptr da = gpu::upload_new(a), db = gpu::upload_new(b);
    gpu::StateCopy sc = gpu::state_copy_create({{da, a.size()}, {db, b.size()}});
    const gpu::dptr blk = gpu::alloc(sc.bytes);
    gpu::state_copy_run(sc, blk, false);
    gpu::fill8(da, 0, a.size());
    gpu::fill8(db, 0, b.size());
    gpu::state_copy_run(sc, blk, true);
    check(gpu::download_vec<u8>(da, a.size()) == a && gpu::download_vec<u8>(db, b.size()) == b, "S5 state copy: saved and restored %zu bytes in %d chunks", sc.bytes, sc.chunks);
    gpu::state_copy_release(sc);
    for (gpu::dptr p : {X4, hn, U4, part4, da, db, blk}) gpu::release(p);
    gpu::draft_release(d);
    D.free();
    release(P);
}

// the rows in groups of similar ones: 256 clusters of 64 rows, shuffled
static void draft_groups() {
    const int V = 16384, C = 3072, G = V / 64, cap = 4096;
    HostMat h = rand_mat(V, C, 5, 0.02f, 0.0005, false);
    const HostMat cen = rand_mat(G, C, 6, 0.02f, 0.0, false);
    std::vector<int> cl((size_t)V);
    for (int r = 0; r < V; r++) cl[(size_t)r] = r % G;
    std::shuffle(cl.begin(), cl.end(), std::mt19937(7));
    u16* w = (u16*)h.w.data();
    for (int r = 0; r < V; r++) for (int c = 0; c < C; c++) {
        u16& b = w[(size_t)r * C + c];
        if (b & 0x7fff) b = (u16)(fb(bf((u32)b << 16) + bf((u32)((const u16*)cen.w.data())[(size_t)cl[(size_t)r] * C + c] << 16)) >> 16);
    }
    Pair P;
    std::string why;
    gpu::DraftMat d;
    if (!make(h, P, &why) || !gpu::draft_upload(P.host, P.h2, d, &why, true)) { check(false, "S6 upload: %s", why.c_str()); return; }
    std::vector<int> seen((size_t)V, 0);
    int pure = 0;
    if (d.groups) {
        const std::vector<u32> perm = gpu::download_vec<u32>(d.perm, (size_t)V);
        for (u32 r : perm) if (r < (u32)V) seen[r]++;
        for (int g = 0; g < G; g++) {                      // rows of the most frequent cluster in the group
            std::vector<int> n((size_t)G, 0);
            for (int i = 0; i < 64; i++) n[(size_t)cl[perm[(size_t)(64 * g + i)] % V]]++;
            pure += *std::max_element(n.begin(), n.end());
        }
    }
    check(d.groups == G && std::count(seen.begin(), seen.end(), 1) == V, "S6 %d groups, every row in one of them; %.1f %% of the rows with their own cluster; %.2f s", d.groups, 100.0 * pure / V, d.sec);
    Dev D;
    D.init(V, C, cap);
    const gpu::dptr xs = gpu::alloc(4 * C), hn = gpu::alloc(4), part = gpu::head2_part(D.scr);
    int n = 0, differ = 0, best = 0, values = 0;
    for (int rep = 0; rep < 40; rep++) {
        std::vector<f32> x = rand_x(C, 900u + (u32)rep, 1.0f, 0);
        const int r0 = (rep * 911) % V;                    // a state that points at one row
        for (int c = 0; c < C; c++) x[(size_t)c] += 20.0f * bf((u32)w[(size_t)r0 * C + c] << 16);
        gpu::upload(D.x, x.data(), x.size() * 4);
        gpu::head2_full(P.h2, D.x, D.z);
        const std::vector<f32> z = gpu::download_vec<f32>(D.z, V);
        gpu::draft_prepare(d, D.x, xs, hn);
        std::vector<std::pair<u32, u32>> q[3];
        for (int k = 0; k < 3; k++) {                      // all rows; all groups by their list; the best quarter
            const int g = k == 1 ? G : G / 4;
            gpu::fill8(D.U, 0x7E, 4 * V);
            if (k) gpu::draft_rank_some(d, g, D.U, part);
            else gpu::draft_rank(d, D.U, part);
            gpu::head2_tail(P.h2, D.x, -3.0f, 6.0f, D.U, part, k ? g / 2 : gpu::draft_parts(V), D.scr, D.cap2, D.out, cap, k ? gpu::draft_order_some(d, g) : gpu::draft_order(d));
            const std::vector<u32> o = gpu::download_vec<u32>(D.out, gpu::cand_out_bytes(cap) / 4);
            for (u32 i = 0; i < std::min(o[0], (u32)cap); i++) q[k].push_back({o[4 + 2 * i], o[5 + 2 * i]});
            std::sort(q[k].begin(), q[k].end());
            for (auto& e : q[k]) values += e.first >= (u32)V || fb(z[e.first]) != e.second;
        }
        const u32 top = (u32)(std::max_element(z.begin(), z.end()) - z.begin());
        n++;
        differ += q[0] != q[1];
        best += std::any_of(q[2].begin(), q[2].end(), [&](auto& e) { return e.first == top; });
    }
    check(!values && !differ, "S6 %d states: every value is the row's exact logit; all groups by their list = all rows (%d differ)", n, differ);
    check(best >= n - 2, "S6 the best quarter of the groups holds the best row for %d of %d states", best, n);
    for (gpu::dptr p : {xs, hn}) gpu::release(p);
    gpu::draft_release(d);
    D.free();
    release(P);
}

int main(int argc, char** argv) {
    std::string ckpt;
    std::vector<std::string> dumps;
    int bench = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--real") && i + 1 < argc) { ckpt = argv[++i]; while (i + 1 < argc && argv[i + 1][0] != '-') dumps.push_back(argv[++i]); }
        else if (!strcmp(argv[i], "--bench") && i + 1 < argc) bench = atoi(argv[++i]);
        else die("usage: t_head2 [--real <ckpt dir> <dump.npz>...] [--bench N]");
    }
    gpu::init();
    const float T[] = {0.3f, 1.0f, 1.5f};
    std::vector<f32> deltas = {0.0f, -1e-3f, -40.0f};
    for (float t : T) deltas.push_back((f32)((double)t * std::log(0.005)));

    printf("S1-S3 synthetic matrices:\n");
    struct Shape { int rows, cols; double exc; bool big; float s; };
    const Shape shapes[] = {{4096, 3072, 0.0, false, 0.02f}, {3000, 3072, 0.002, false, 0.02f}, {2048, 1024, 0.01, true, 0.05f}, {512, 64, 0.01, true, 1.0f}};
    for (const Shape& sh : shapes) {
        Pair P;
        std::string why;
        const HostMat hm = rand_mat(sh.rows, sh.cols, 1234u + (u32)sh.rows, sh.s, sh.exc, sh.big);
        const bool ok = make(hm, P, &why);
        check(ok, "head2_upload %d x %d (exceptions %.3f%%%s): %s (max %d per row, k1 = %.9g, k2 = %.3g)", sh.rows, sh.cols, sh.exc * 100, sh.big ? ", large ones" : "",
              ok ? "accepted" : why.c_str(), P.h2.max_exc, (double)P.h2.k1, (double)P.h2.k2);
        if (!ok) { gpu::mat_release(P.p12); continue; }
        check(P.h2.bytes <= gpu::mat_vram_bytes(P.p12) + 256,
              "VRAM: two planes + table %zu bytes, packed matrix %zu bytes", P.h2.bytes, gpu::mat_vram_bytes(P.p12));
        Dev D;
        D.init(sh.rows, sh.cols, 4096);
        Acc A;
        for (int k = 0; k < 6; k++) one(P, D, rand_x(sh.cols, 77u + (u32)k, k == 4 ? 1e12f : k == 5 ? 1e-30f : 1.0f, k % 3), deltas, A);
        for (int r : {0, sh.rows / 2, sh.rows - 1}) one(P, D, worst_x(hm, r, 9u + (u32)r), deltas, A);
        report(strf("%dx%d", sh.rows, sh.cols).c_str(), A);
        dist(strf("%dx%d", sh.rows, sh.cols).c_str(), A.counts);
        // non-finite x: identical NaN / inf handling in the full pass, flag in the selection
        Acc F;
        for (int k = 0; k < 3; k++) {
            std::vector<f32> x = rand_x(sh.cols, 5u + (u32)k, 1.0f, 0);
            x[(size_t)(k * 7) % (size_t)sh.cols] = k == 0 ? NAN : k == 1 ? INFINITY : -INFINITY;
            one(P, D, x, {0.0f, deltas[4]}, F, true);
        }
        report(strf("%dx%d non-finite x", sh.rows, sh.cols).c_str(), F);
        check(F.flags == F.steps, "%dx%d non-finite x: every selection flagged void (%lld of %lld)", sh.rows, sh.cols, F.flags, F.steps);
        // more candidates than cap: count reported (the caller then needs the full row); more rows than cap2: status 2
        {
            std::vector<u32> h(gpu::cand_out_bytes(4) / 4);
            gpu::dptr o4 = gpu::alloc(gpu::cand_out_bytes(4));
            gpu::upload(D.x, rand_x(sh.cols, 3u, 1.0f, 0).data(), (size_t)sh.cols * 4);
            gpu::head2_select(P.h2, D.x, -1e30f, D.U, D.scr, D.cap2, o4, 4);
            gpu::download(h.data(), o4, h.size() * 4);
            check(h[2] == 0 && h[0] == (u32)sh.rows && h[3] == (u32)sh.rows, "%dx%d: delta -1e30: %u candidates (> cap 4) reported, %u selected, status %u", sh.rows, sh.cols, h[0], h[3], h[2]);
            gpu::head2_select(P.h2, D.x, -1e30f, D.U, D.scr, 16, o4, 4);
            gpu::download(h.data(), o4, h.size() * 4);
            check(h[2] == 2 && h[3] == (u32)sh.rows, "%dx%d: %u selected > cap2 16: status %u (full pass)", sh.rows, sh.cols, h[3], h[2]);
            gpu::release(o4);
        }
        // S4 negative controls
        {
            gpu::Head2Mat weak = P.h2;
            weak.k1 = 0.0f;
            Pair W = P;
            W.h2 = weak;
            Acc N;
            for (int r : {0, 1, 2, 3, 4, 5, 6, 7}) one(W, D, worst_x(hm, r, 21u + (u32)r), {deltas[0]}, N);
            check(N.bound_bad > 0, "S4 %dx%d: the bound without its quantisation term (k1 = 0) is violated on worst-case x (%lld rows)", sh.rows, sh.cols, N.bound_bad);
            // flip one L-plane nibble of row 1
            u8 b;
            gpu::download(&b, P.h2.L + P.h2.lb + 3, 1);
            const u8 nb = (u8)(b ^ 0x10);
            gpu::upload(P.h2.L + P.h2.lb + 3, &nb, 1);
            Acc C;
            one(P, D, rand_x(sh.cols, 1u, 1.0f, 0), {}, C);
            check(C.rows_bits_bad >= 1, "S4 %dx%d: a flipped L-plane nibble makes head2_full differ from gpu::mv (%lld rows)", sh.rows, sh.cols, C.rows_bits_bad);
            gpu::upload(P.h2.L + P.h2.lb + 3, &b, 1);
        }
        D.free();
        release(P);
    }
    // near ties: rows equal up to their low mantissa nibble (many logits within the bound of each other)
    {
        HostMat h = rand_mat(1, 3072, 99u, 0.02f, 0.0, false);
        HostMat m;
        m.kind = MatKind::BF16; m.rows = 2048; m.cols = 3072;
        m.w.resize((size_t)m.rows * m.cols * 2);
        std::mt19937 rng(5);
        for (int r = 0; r < m.rows; r++)
            for (int c = 0; c < m.cols; c++) {
                u16 v = ((const u16*)h.w.data())[c];
                if (r > 0 && (rng() & 3) == 0) v = (u16)((v & ~15u) | (rng() & 15u));
                ((u16*)m.w.data())[(size_t)r * m.cols + c] = v;
            }
        Pair P;
        std::string why;
        check(make(m, P, &why), "near-tie matrix accepted %s", why.c_str());
        Dev D;
        D.init(m.rows, m.cols, 4096);
        Acc A;
        for (int k = 0; k < 4; k++) one(P, D, rand_x(m.cols, 300u + (u32)k, 1.0f, 0), deltas, A);
        report("near ties", A);
        dist("near ties", A.counts);
        D.free();
        release(P);
    }
    // ineligible matrix: a regular weight with exponent field < 5 is refused (the bound needs eta >= 2^-126)
    {
        HostMat h = rand_mat(64, 64, 1u, 1.0f, 0.0, false);
        u16* w = (u16*)h.w.data();
        for (size_t i = 0; i < (size_t)64 * 64; i++) w[i] = (u16)((w[i] & 0x807Fu) | (7u << 7));   // exponent field 7
        w[5] = (u16)((w[5] & 0x807Fu) | (3u << 7));                                             // one at 3 (regular: in the window)
        gpu::Head2Mat m2;
        std::string why;
        const bool ok = gpu::head2_upload(h, m2, &why);
        check(!ok && why.find("below 5") != std::string::npos, "tiny weights refused: %s", ok ? "ACCEPTED" : why.c_str());
        if (ok) gpu::head2_release(m2);
    }

    if (!ckpt.empty()) {
        printf("real head (%s):\n", ckpt.c_str());
        Checkpoint ck = Checkpoint::open(ckpt);
        HeadHost hh = load_head(ck);
        Pair P;
        std::string why;
        const bool ok = make(hh.out, P, &why);
        check(ok, "head2_upload %d x %d: %s (%zu exceptions, at most %d in a row, k1 = %.9g, k2 = %.3g, %.1f s); VRAM %zu bytes, packed copy %zu", P.rows, P.cols,
              ok ? "accepted" : why.c_str(), P.h2.n_exc, P.h2.max_exc, (double)P.h2.k1, (double)P.h2.k2, P.h2.upload_s, P.h2.bytes, gpu::mat_vram_bytes(P.p12));
        hh.out.w.clear();
        hh.out.w.shrink_to_fit();
        if (ok) {
            Dev D;
            D.init(P.rows, P.cols, 4096);
            Acc A;
            std::vector<std::vector<f32>> hs;
            for (const std::string& f : dumps) {
                Npz z(f);
                const i64 n = z.info("h").shape[0];
                for (i64 t = 0; t < n; t++) hs.push_back(z.row_f32("h", t));
            }
            for (const auto& x : hs) one(P, D, x, deltas, A);
            report(strf("real head, %zu states", hs.size()).c_str(), A);
            std::vector<int> per[7], cands[7];
            int over[7] = {};
            {   // per delta distributions (recomputed, cheap)
                std::vector<u32> h(gpu::cand_out_bytes(D.cap) / 4);
                for (const auto& x : hs) {
                    gpu::upload(D.x, x.data(), x.size() * 4);
                    for (size_t k = 0; k < deltas.size(); k++) {
                        gpu::head2_select(P.h2, D.x, deltas[k], D.U, D.scr, D.cap2, D.out, D.cap);
                        gpu::download(h.data(), D.out, 16);
                        per[k].push_back((int)h[3]);
                        if (h[2] == 2) over[k]++;
                        cands[k].push_back((int)h[0]);
                    }
                }
                const char* nm[] = {"greedy", "delta -1e-3", "delta -40", "T 0.3 min_p 0.005", "T 1 min_p 0.005", "T 1.5 min_p 0.005"};
                for (size_t k = 0; k < deltas.size(); k++) {
                    dist(strf("%s, rows selected", nm[k]).c_str(), per[k]);
                    dist(strf("%s, candidates", nm[k]).c_str(), cands[k]);
                    printf("      %s: %d of %zu states over cap2 (full pass)\n", nm[k], over[k], per[k].size());
                }
            }
            if (bench > 0 && !hs.empty()) {
                gpu::Event e0 = gpu::event_create(false, true), e1 = gpu::event_create(false, true);
                auto time = [&](auto f) {
                    for (int i = 0; i < 3; i++) f(i);
                    gpu::sync();
                    gpu::record(e0);
                    for (int i = 0; i < bench; i++) f(i);
                    gpu::record(e1);
                    gpu::event_wait(e1);
                    return gpu::event_ms(e0, e1) * 1e3 / bench;
                };
                gpu::upload(D.x, hs[0].data(), hs[0].size() * 4);
                const double t_mv = time([&](int) { gpu::mv(P.p12, D.x, D.z, 1); });
                const double t_full = time([&](int) { gpu::head2_full(P.h2, D.x, D.z); });
                double t_sel[6];
                for (size_t k = 0; k < deltas.size(); k++) t_sel[k] = time([&](int) { gpu::head2_select(P.h2, D.x, deltas[k], D.U, D.scr, D.cap2, D.out, D.cap); });
                const double t_cand = time([&](int) { gpu::mv(P.p12, D.x, D.z, 1); gpu::logits_cand(D.z, P.rows, deltas[4], D.cscr, D.out, D.cap); });
                printf("    timing (us per call, %d back-to-back calls, state 0): mv(p12) %.1f, head2_full %.1f, mv + logits_cand %.1f; head2_select greedy %.1f, "
                       "T 0.3 %.1f, T 1 %.1f, T 1.5 %.1f, delta -40 %.1f\n",
                       bench, t_mv, t_full, t_cand, t_sel[0], t_sel[3], t_sel[4], t_sel[5], t_sel[2]);
                gpu::event_destroy(e0);
                gpu::event_destroy(e1);
            }
            D.free();
        }
        release(P);
    }
    draft_module(0.0, false);
    draft_module(0.01, true);
    draft_groups();
    printf("\n%d passed, %d failed\nALL: %s\n", g_pass, g_fail, g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
