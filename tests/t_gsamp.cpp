// t_gsamp — sampling from candidates selected on the GPU (gpu::logits_cand in src/gpu/small.h +
// Sampler::filter_cands / sample_cands in src/model/sampler.h) against the host sampler on the whole row
// (Sampler::filter / sample, unchanged code path), which is the reference. The dump: see the header of tests\make_inputs.ps1.
//   t_gsamp.exe [dump.npz]      correctness (real logits rows of the dump's "logits" array + adversarial rows), then a
//                               paired timing of the two paths on a resident row (no pass/fail)
// For every row and every parameter set:
//   * the GPU maximum is bit-identical to the host maximum over the non-NaN values;
//   * the candidates are in strictly ascending id order, each value is the row's value bit for bit, and they contain
//     every id the host filter keeps (superset; when the maximum is finite);
//   * filter_cands gives the SAME ids and bit-identical probabilities as filter(), and 64 draws of sample_cands give the
//     same tokens as 64 draws of sample() from identically seeded samplers (same random stream consumed);
//   * when the candidates cannot decide (non-finite maximum, all NaN, more candidates than the capacity), the fallback
//     is signalled and no random number is consumed.
// GPU use: a few MB (one row, scratch, outputs); run under the GPU lock anyway.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

#include "../src/gpu/small.h"
#include "../src/model/npz.h"
#include "../src/model/sampler.h"

using namespace nc;

static int fails = 0, checks = 0;
#define EXPECT(c, ...) do { checks++; if (!(c)) { fails++; printf("FAIL %s:%d %s: ", __FILE__, __LINE__, #c); printf(__VA_ARGS__); printf("\n"); } } while (0)

struct Gpu {
    int n = 0, cap = 0;
    gpu::dptr x = 0, scr = 0, out = 0;
    std::vector<u32> h;
    void init(int n_, int cap_) {
        n = n_; cap = cap_;
        x = gpu::alloc((size_t)n * 4);
        scr = gpu::alloc(gpu::cand_scratch_bytes(n));
        out = gpu::alloc(gpu::cand_out_bytes(cap));
        h.resize(gpu::cand_out_bytes(cap) / 4);
    }
    void free() { gpu::release(x); gpu::release(scr); gpu::release(out); }
    // returns the total count; fills ids / vals (at most cap) and mx
    u32 run(const std::vector<f32>& row, f32 delta, std::vector<int>& ids, std::vector<f32>& vals, f32* mx) {
        gpu::upload(x, row.data(), (size_t)n * 4);
        gpu::fill8(out, 0xAB, gpu::cand_out_bytes(cap));          // poison: stale values would be caught
        gpu::logits_cand(x, n, delta, scr, out, cap);
        gpu::download(h.data(), out, gpu::cand_out_bytes(cap));
        const u32 total = h[0];
        memcpy(mx, &h[1], 4);
        const u32 m = std::min<u32>(total, (u32)cap);
        ids.resize(m); vals.resize(m);
        for (u32 i = 0; i < m; i++) { ids[i] = (int)h[4 + 2 * i]; memcpy(&vals[i], &h[5 + 2 * i], 4); }
        return total;
    }
};

static f32 host_max(const std::vector<f32>& r) {
    f32 m = -INFINITY;
    for (f32 v : r) if (v > m) m = v;     // NaN never compares greater
    return m;
}

struct Stat { long long rows = 0, decided = 0, fallback = 0, overflow = 0, cands = 0, survivors = 0; };

// one row, one parameter set
static void check_row(Gpu& g, const char* tag, const std::vector<f32>& row, const SamplerParams& sp, Stat& st, bool expect_decide = true) {
    Sampler ref(sp), cs(sp);
    f32 delta = 0;
    const bool ok = cs.cand_delta(&delta);
    st.rows++;
    if (!ok) {     // min_p == 0 with T > 0: the whole row is needed
        EXPECT(sp.temperature > 0 && sp.min_p == 0, "%s: cand_delta refused T %g min_p %g", tag, (double)sp.temperature, (double)sp.min_p);
        st.fallback++;
        return;
    }
    std::vector<int> ids;
    std::vector<f32> vals;
    f32 mx;
    const u32 total = g.run(row, delta, ids, vals, &mx);
    const f32 hm = host_max(row);
    EXPECT(memcmp(&mx, &hm, 4) == 0 || (std::isnan(mx) && std::isnan(hm)), "%s: GPU max %.9g host max %.9g", tag, (double)mx, (double)hm);
    // structure of the candidates
    bool asc = true, same = true;
    for (size_t i = 0; i < ids.size(); i++) {
        if (i && ids[i] <= ids[i - 1]) asc = false;
        if (ids[i] < 0 || ids[i] >= (int)row.size() || memcmp(&vals[i], &row[(size_t)ids[i]], 4) != 0) same = false;
    }
    EXPECT(asc, "%s: candidates not in ascending id order", tag);
    EXPECT(same, "%s: a candidate value differs from the row", tag);
    // the reference
    std::vector<int> rid;
    std::vector<double> rp;
    bool ref_ok = true;
    {
        bool any = false;
        for (f32 v : row) any |= !std::isnan(v);
        if (!any) ref_ok = false;                                   // filter() would die: not called
        else if (sp.temperature != 0 && hm == -INFINITY) ref_ok = false;
    }
    if (ref_ok) ref.filter(row.data(), (int)row.size(), rid, rp);
    if (total > (u32)g.cap) {        // a legitimate fallback (not a failure): the engine downloads the whole row
        st.fallback++;
        st.overflow++;
        // the count itself: every candidate the GPU found is at or above max + delta - slack; at least the survivors
        if (ref_ok) EXPECT(total >= (u32)rid.size(), "%s: %u candidates for %zu survivors", tag, total, rid.size());
        return;
    }
    // superset (only meaningful when the maximum is finite: otherwise R is NaN or -inf by design and the sampler falls back)
    if (ref_ok && std::isfinite(mx)) {
        size_t j = 0;
        bool sup = true;
        for (int id : rid) { while (j < ids.size() && ids[j] < id) j++; if (j == ids.size() || ids[j] != id) { sup = false; break; } }
        EXPECT(sup, "%s: a survivor of the host filter is not among the %zu candidates", tag, ids.size());
    }
    std::vector<int> cid;
    std::vector<double> cp;
    const bool dec = cs.filter_cands(ids.data(), vals.data(), (int)ids.size(), mx, cid, cp);
    if (!dec) {
        st.fallback++;
        EXPECT(!expect_decide, "%s: the candidates could not decide (max %.9g, %zu candidates)", tag, (double)mx, ids.size());
        // no random number consumed: the next draws of cs and ref must coincide
        if (ref_ok) {
            Sampler a(sp), b(sp);
            EXPECT(b.sample_cands(ids.data(), vals.data(), (int)ids.size(), mx) == -1, "%s: sample_cands decided where filter_cands did not", tag);
            int ta = a.sample(row.data(), (int)row.size()), tb = b.sample(row.data(), (int)row.size());
            EXPECT(ta == tb, "%s: sample_cands consumed a random number before falling back", tag);
        }
        return;
    }
    st.decided++;
    st.cands += (long long)ids.size();
    st.survivors += (long long)cid.size();
    EXPECT(ref_ok, "%s: candidates decided on a row the host cannot sample", tag);
    if (!ref_ok) return;
    bool eq = cid == rid && cp.size() == rp.size();
    if (eq) for (size_t i = 0; i < cp.size(); i++) if (memcmp(&cp[i], &rp[i], 8) != 0) eq = false;
    EXPECT(eq, "%s: filter_cands differs from filter (%zu vs %zu survivors)", tag, cid.size(), rid.size());
    int diff = 0;
    for (int d = 0; d < 64; d++) {
        const int a = ref.sample(row.data(), (int)row.size());
        const int b = cs.sample_cands(ids.data(), vals.data(), (int)ids.size(), mx);
        diff += a != b;
    }
    EXPECT(diff == 0, "%s: %d of 64 draws differ", tag, diff);
}

static std::vector<SamplerParams> param_sets() {
    std::vector<SamplerParams> v;
    auto add = [&](f32 T, f32 mp, int k, f32 p, u64 seed) { SamplerParams s; s.temperature = T; s.min_p = mp; s.top_k = k; s.top_p = p; s.seed = seed; v.push_back(s); };
    add(1.0f, 0.005f, 0, 1.0f, 11);      // the default
    add(0.0f, 0.005f, 0, 1.0f, 12);      // greedy
    add(0.7f, 0.05f, 0, 1.0f, 13);
    add(1.3f, 0.005f, 20, 1.0f, 14);
    add(1.0f, 0.01f, 0, 0.9f, 15);
    add(1.0f, 1.0f, 0, 1.0f, 16);        // min_p = 1: only the maxima
    add(2.5f, 1e-4f, 5, 0.5f, 17);
    add(1e-30f, 0.005f, 0, 1.0f, 18);    // M / T overflows: uniform over the maxima
    add(1.0f, 0.0f, 0, 1.0f, 19);        // min_p = 0: cand_delta refuses
    return v;
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    gpu::init();
    printf("device: %s, %.2f GB free\n", gpu::device_name(), gpu::mem_free() / 1e9);
    const char* dump = argc > 1 ? argv[1] : "build/e2_real.npz";
    std::vector<std::vector<f32>> real;
    {
        Npz z(dump);
        if (!z.has("logits")) { printf("FAIL: %s has no \"logits\" array\n", dump); return 1; }
        const NpzArray& a = z.info("logits");
        const i64 rows = a.shape[0];
        for (i64 t = 0; t < rows; t++) real.push_back(z.row_f32("logits", t));
        printf("real rows: %lld rows of %zu logits from %s\n", (long long)rows, real[0].size(), dump);
    }
    const int V = (int)real[0].size();
    Gpu g;
    g.init(V, 4096);
    const std::vector<SamplerParams> ps = param_sets();
    // ---- real rows
    {
        Stat st;
        for (size_t t = 0; t < real.size(); t++)
            for (size_t k = 0; k < ps.size(); k++)
                check_row(g, strf("real row %zu params %zu", t, k).c_str(), real[t], ps[k], st);
        printf("[real rows] %lld (row, params) cases: %lld decided from the candidates, %lld fell back (%lld above the capacity); %.1f candidates and %.1f survivors per decided case\n",
               st.rows, st.decided, st.fallback, st.overflow, st.decided ? (double)st.cands / st.decided : 0.0, st.decided ? (double)st.survivors / st.decided : 0.0);
    }
    // ---- adversarial rows (vocabulary size, built from a real row's scale)
    {
        Stat st;
        u64 rs = 12345;
        auto rnd = [&] { rs = rs * 6364136223846793005ull + 1442695040888963407ull; return (double)(rs >> 11) / 9007199254740992.0; };
        auto base_row = [&](f32 hi) { std::vector<f32> r((size_t)V); for (int i = 0; i < V; i++) r[(size_t)i] = (f32)(hi - 30.0 * rnd()); return r; };
        for (size_t k = 0; k < ps.size(); k++) {
            const SamplerParams& sp = ps[k];
            const f32 T = sp.temperature;
            // ties exactly at the host threshold (and one ulp on each side), several maxima, NaN / -inf sprinkled
            {
                std::vector<f32> r = base_row(5.0f);
                const f32 M = 10.0f;
                r[777] = M; r[90000 % V] = M; r[(size_t)V - 1] = M;        // three maxima
                if (T > 0 && sp.min_p > 0) {
                    const f32 lmax = T != 1.0f ? M / T : M;
                    const f32 thr = lmax + std::log(sp.min_p);
                    // values x with fl(x / T) == thr, and their neighbours
                    f32 x = T != 1.0f ? thr * T : thr;
                    for (int it = 0; it < 64 && (T != 1.0f ? x / T : x) < thr; it++) x = std::nextafter(x, INFINITY);
                    for (int it = 0; it < 64 && (T != 1.0f ? std::nextafter(x, -INFINITY) / T : std::nextafter(x, -INFINITY)) >= thr; it++) x = std::nextafter(x, -INFINITY);
                    for (int j = 0; j < 40; j++) {
                        const int at = 1000 + j * 997;
                        f32 v = x;
                        if (j % 3 == 1) v = std::nextafter(x, -INFINITY);
                        if (j % 3 == 2) v = std::nextafter(x, INFINITY);
                        r[(size_t)at % (size_t)V] = v;
                    }
                }
                for (int j = 0; j < 50; j++) r[(size_t)(j * 4099 + 7) % (size_t)V] = NAN;
                for (int j = 0; j < 50; j++) r[(size_t)(j * 3001 + 11) % (size_t)V] = -INFINITY;
                check_row(g, strf("adv threshold ties, params %zu", k).c_str(), r, sp, st);
            }
            // all equal: every token survives min_p -> more than the capacity -> fallback (greedy: argmax 0 ... also > cap)
            { std::vector<f32> r((size_t)V, 0.25f); check_row(g, strf("adv all equal, params %zu", k).c_str(), r, sp, st, false); }
            // all equal but within the capacity: a short row through the same code is covered by the real width only;
            // here: 3000 equal maxima, the rest far below
            { std::vector<f32> r((size_t)V, -100.0f); for (int j = 0; j < 3000; j++) r[(size_t)(j * 37) % (size_t)V] = 3.0f; check_row(g, strf("adv 3000 equal maxima, params %zu", k).c_str(), r, sp, st); }
            // +inf in the row: the host's uniform-over-inf path; the candidates must fall back
            { std::vector<f32> r = base_row(1.0f); r[5] = INFINITY; r[700] = INFINITY; check_row(g, strf("adv +inf, params %zu", k).c_str(), r, sp, st, false); }
            // every value NaN except one; every value NaN or -inf
            { std::vector<f32> r((size_t)V, NAN); r[4242] = -3.0f; check_row(g, strf("adv one non-NaN, params %zu", k).c_str(), r, sp, st); }
            { std::vector<f32> r((size_t)V, NAN); for (int j = 0; j < V; j += 2) r[(size_t)j] = -INFINITY; check_row(g, strf("adv NaN/-inf only, params %zu", k).c_str(), r, sp, st, false); }
            { std::vector<f32> r((size_t)V, NAN); check_row(g, strf("adv all NaN, params %zu", k).c_str(), r, sp, st, false); }
            // huge magnitudes and subnormals near the maximum
            { std::vector<f32> r = base_row(-1e30f); r[3] = -1e30f; r[4] = std::nextafter(-1e30f, -INFINITY); r[10] = 1e-40f; r[11] = 2e-45f; r[12] = 0.0f; r[13] = -0.0f;
              check_row(g, strf("adv subnormal max, params %zu", k).c_str(), r, sp, st); }
            { std::vector<f32> r = base_row(3e38f); for (int j = 0; j < 20; j++) r[(size_t)(j * 101)] = 3.3e38f - (f32)j * 1e32f; check_row(g, strf("adv near FLT_MAX, params %zu", k).c_str(), r, sp, st); }
            // a flat top: 5000 values within the min_p window -> above the 4096 capacity (fallback); 4000 -> fits
            for (int cnt : {4000, 5000}) {
                std::vector<f32> r((size_t)V, -50.0f);
                for (int j = 0; j < cnt; j++) r[(size_t)(j * 53) % (size_t)V] = (f32)(2.0 - 0.0005 * j);
                check_row(g, strf("adv flat top %d, params %zu", cnt, k).c_str(), r, sp, st, false);
            }
        }
        printf("[adversarial rows] %lld cases: %lld decided from the candidates, %lld fell back\n", st.rows, st.decided, st.fallback);
    }
    // ---- capacity exactly at the count; the first-chunk / rest split the engine uses is a plain prefix of `out`
    {
        Gpu g2;
        g2.init(V, 3000);
        std::vector<f32> r((size_t)V, -100.0f);
        for (int j = 0; j < 3000; j++) r[(size_t)(j * 37) % (size_t)V] = 3.0f;
        std::vector<int> ids; std::vector<f32> vals; f32 mx;
        u32 tot = g2.run(r, 0.0f, ids, vals, &mx);
        EXPECT(tot == 3000 && ids.size() == 3000, "count at capacity: %u", tot);
        r[1] = 3.0f;
        tot = g2.run(r, 0.0f, ids, vals, &mx);
        EXPECT(tot == 3001 && ids.size() == 3000, "count above capacity: %u, %zu kept", tot, ids.size());
        g2.free();
    }
    // ---- paired timing on a resident real row: whole-row download + host sample vs candidates + sample_cands
    {
        SamplerParams sp;
        sp.seed = 7;
        Sampler a(sp), b(sp);
        f32 delta;
        b.cand_delta(&delta);
        std::vector<f32> host((size_t)V);
        std::vector<double> tf, tc;
        for (int it = 0; it < 400; it++) {
            const std::vector<f32>& row = real[(size_t)it % real.size()];
            gpu::upload(g.x, row.data(), (size_t)V * 4);
            gpu::sync();
            auto t0 = std::chrono::steady_clock::now();
            int ta, tb;
            if (it & 1) {
                gpu::download(host.data(), g.x, (size_t)V * 4);
                ta = a.sample(host.data(), V);
                auto t1 = std::chrono::steady_clock::now();
                gpu::logits_cand(g.x, V, delta, g.scr, g.out, g.cap);
                gpu::download(g.h.data(), g.out, gpu::cand_out_bytes(254));
                const u32 tot = g.h[0];
                f32 mx; memcpy(&mx, &g.h[1], 4);
                std::vector<int> ids(tot); std::vector<f32> vals(tot);
                if (tot > 254) gpu::download(g.h.data() + 4 + 2 * 254, g.out + 16 + 8 * 254, 8 * ((size_t)tot - 254));
                for (u32 i = 0; i < tot; i++) { ids[i] = (int)g.h[4 + 2 * i]; memcpy(&vals[i], &g.h[5 + 2 * i], 4); }
                tb = b.sample_cands(ids.data(), vals.data(), (int)tot, mx);
                auto t2 = std::chrono::steady_clock::now();
                tf.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
                tc.push_back(std::chrono::duration<double, std::micro>(t2 - t1).count());
            } else {
                gpu::logits_cand(g.x, V, delta, g.scr, g.out, g.cap);
                gpu::download(g.h.data(), g.out, gpu::cand_out_bytes(254));
                const u32 tot = g.h[0];
                f32 mx; memcpy(&mx, &g.h[1], 4);
                std::vector<int> ids(tot); std::vector<f32> vals(tot);
                if (tot > 254) gpu::download(g.h.data() + 4 + 2 * 254, g.out + 16 + 8 * 254, 8 * ((size_t)tot - 254));
                for (u32 i = 0; i < tot; i++) { ids[i] = (int)g.h[4 + 2 * i]; memcpy(&vals[i], &g.h[5 + 2 * i], 4); }
                tb = b.sample_cands(ids.data(), vals.data(), (int)tot, mx);
                auto t1 = std::chrono::steady_clock::now();
                gpu::download(host.data(), g.x, (size_t)V * 4);
                ta = a.sample(host.data(), V);
                auto t2 = std::chrono::steady_clock::now();
                tc.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
                tf.push_back(std::chrono::duration<double, std::micro>(t2 - t1).count());
            }
            EXPECT(ta == tb, "timing loop %d: tokens differ (%d vs %d)", it, ta, tb);
        }
        std::sort(tf.begin(), tf.end());
        std::sort(tc.begin(), tc.end());
        auto q = [](const std::vector<double>& v, double p) { return v[(size_t)(p * (double)(v.size() - 1))]; };
        printf("[timing] resident row of %d logits, 400 paired samples (alternating order), us: whole-row download + host sample median %.1f "
               "[p10 %.1f, p90 %.1f]; GPU candidates + download + sample_cands median %.1f [p10 %.1f, p90 %.1f]\n",
               V, q(tf, 0.5), q(tf, 0.1), q(tf, 0.9), q(tc, 0.5), q(tc, 0.1), q(tc, 0.9));
    }
    g.free();
    printf("%d checks, %d failed\nALL: %s\n", checks, fails, fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
