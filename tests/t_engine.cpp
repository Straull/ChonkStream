// t_engine.cpp — self-checking tests of src/model: router, sampler, .npz reader, CPU expert kernel, DirectProvider,
// and the engine end to end against ref/ncref.py on tiny synthetic checkpoints (CPU-only, GPU-only and mixed experts,
// saturating FP8 scales, sparse attention), plus negative tests that prove the checker detects and localises errors.
// Prints "ALL: PASS" and returns 0.
//
// The end-to-end part needs the project's Python (environment variable NC_PY, set by env.ps1) to run make_tiny.py and
// ncref.py; without it those tests are reported as SKIPPED and the run FAILS (pass --no-python to accept the skip).
#include <algorithm>
#include <cstdlib>

#include "../src/cpu/canon.h"
#include "../src/model/check.h"
#include "../src/model/direct.h"
#include "../src/model/engine.h"
#include "../src/model/npz.h"
#include "../src/model/replay.h"
#include "../src/model/sampler.h"
#include "../src/model/session.h"
#include <memory>
#include <windows.h>
#include "../src/gpu/attn.h"
#include "../src/gpu/linear.h"

using namespace nc;

static int g_fails = 0, g_checks = 0;
static void check(bool ok, const char* fmt, ...) {
    g_checks++;
    if (!ok) g_fails++;
    va_list ap;
    va_start(ap, fmt);
    printf("  [%s] ", ok ? "ok" : "FAIL");
    vprintf(fmt, ap);
    printf("\n");
    va_end(ap);
}

// ------------------------------------------------------------------------------------------------ router
static void test_route() {
    printf("router (route_topk vs a stable descending sort):\n");
    Rng rng(1);
    int bad = 0, cases = 0;
    for (int it = 0; it < 2000; it++) {
        const int n = it % 3 == 0 ? 512 : 16 + (int)(rng.next() % 100), k = 1 + (int)(rng.next() % std::min(n, 12));
        const bool score = it % 5 != 4;
        std::vector<f32> lg((size_t)n), bias((size_t)n);
        for (int e = 0; e < n; e++) {
            lg[(size_t)e] = (f32)((rng.uniform() - 0.5) * (it % 7 == 0 ? 80.0 : 8.0));       // +-40: sigmoid saturates to exactly 1 / 0
            bias[(size_t)e] = it % 4 == 0 ? 0.0f : (f32)((int)(rng.next() % 5) - 2) * 0.125f;   // few distinct values: many exact ties
        }
        if (it % 11 == 0) lg[(size_t)(rng.next() % (u64)n)] = NAN;
        std::vector<int> ids((size_t)k);
        std::vector<f32> w((size_t)k), keys((size_t)n);
        route_topk(lg.data(), it % 13 == 0 ? nullptr : bias.data(), n, k, 3.16f, score, ids.data(), w.data(), keys.data());
        // brute force
        std::vector<f32> key((size_t)n);
        for (int e = 0; e < n; e++) {
            f32 v = (score ? sigmoidf(lg[(size_t)e]) : lg[(size_t)e]) + (it % 13 == 0 ? 0.0f : bias[(size_t)e]);
            key[(size_t)e] = v != v ? INFINITY : v;
        }
        std::vector<int> idx((size_t)n);
        for (int e = 0; e < n; e++) idx[(size_t)e] = e;
        std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return key[(size_t)a] > key[(size_t)b]; });
        f32 sum = 0;
        for (int i = 0; i < k; i++) sum = sum + sigmoidf(lg[(size_t)idx[(size_t)i]]);
        bool ok = true;
        for (int i = 0; i < k; i++) {
            f32 wi = sigmoidf(lg[(size_t)idx[(size_t)i]]) / sum * 3.16f;
            ok = ok && ids[(size_t)i] == idx[(size_t)i] && (w[(size_t)i] == wi || (wi != wi && w[(size_t)i] != w[(size_t)i]));
        }
        for (int e = 0; e < n; e++) ok = ok && keys[(size_t)e] == key[(size_t)e];
        // the prefiltered search: near-ties (keys a few ulp apart) too
        if (n % 8 == 0) {
            if (it % 2) for (int e = 1; e < n; e += 2) lg[(size_t)e] = std::nextafterf(lg[(size_t)(e - 1)], (f32)(it % 4 == 1 ? 100 : -100));
            const f32* bp = it % 13 == 0 ? nullptr : bias.data();
            std::vector<int> i1((size_t)k), i2((size_t)k);
            std::vector<f32> w1((size_t)k), w2((size_t)k);
            route_topk(lg.data(), bp, n, k, 3.16f, score, i1.data(), w1.data(), nullptr, true);
            route_topk(lg.data(), bp, n, k, 3.16f, score, i2.data(), w2.data(), nullptr, false);
            ok = ok && i1 == i2 && !memcmp(w1.data(), w2.data(), (size_t)k * sizeof(f32));
        }
        cases++;
        if (!ok) bad++;
    }
    check(bad == 0, "%d random cases incl. exact ties, saturated sigmoids, NaN logits, logit-space bias: %d wrong", cases, bad);
    {   // hand-made: saturated sigmoids tie at 1.0 -> lowest index wins; the bias only affects the selection
        f32 lg[6] = {40.0f, 2.0f, 50.0f, 40.0f, -1.0f, 2.0f}, bias[6] = {0, 0.5f, 0, 0, 0, 0.5f};
        int ids[4];
        f32 w[4];
        route_topk(lg, bias, 6, 4, 2.0f, true, ids, w);
        f32 s1 = sigmoidf(2.0f), tot = s1 + s1 + 1.0f + 1.0f;
        check(ids[0] == 1 && ids[1] == 5 && ids[2] == 0 && ids[3] == 2, "tie-break: ids %d %d %d %d (expected 1 5 0 2)", ids[0], ids[1], ids[2], ids[3]);
        check(w[0] == s1 / tot * 2.0f && w[2] == 1.0f / tot * 2.0f, "weights use the un-biased sigmoids / sum * routed_scale");
    }
}

// ------------------------------------------------------------------------------------------------ sampler
static void brute_dist(const f32* lg, int n, const SamplerParams& p, std::vector<double>& prob) {
    prob.assign((size_t)n, 0.0);
    if (p.temperature == 0.0f) {
        int am = 0;
        for (int i = 1; i < n; i++) if (lg[i] > lg[am]) am = i;
        prob[(size_t)am] = 1.0;
        return;
    }
    std::vector<f32> l(lg, lg + n);
    if (p.temperature != 1.0f) for (int i = 0; i < n; i++) l[(size_t)i] = l[(size_t)i] / p.temperature;
    f32 mx = -INFINITY;
    for (int i = 0; i < n; i++) if (l[(size_t)i] > mx) mx = l[(size_t)i];
    if (p.min_p > 0.0f) {
        f32 thr = mx + logf(p.min_p);
        for (int i = 0; i < n; i++) if (l[(size_t)i] < thr) l[(size_t)i] = -INFINITY;
    }
    std::vector<int> idx((size_t)n);
    for (int i = 0; i < n; i++) idx[(size_t)i] = i;
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return l[(size_t)a] > l[(size_t)b]; });
    if (p.top_k > 0) for (int j = p.top_k; j < n; j++) l[(size_t)idx[(size_t)j]] = -INFINITY;
    auto softmax = [&] {
        double tot = 0;
        for (int i = 0; i < n; i++) { prob[(size_t)i] = l[(size_t)i] == -INFINITY ? 0.0 : std::exp((double)l[(size_t)i] - (double)mx); tot += prob[(size_t)i]; }
        for (int i = 0; i < n; i++) prob[(size_t)i] /= tot;
    };
    softmax();
    if (p.top_p < 1.0f) {
        double cum = 0;
        for (int j = 0; j < n; j++) {
            int i = idx[(size_t)j];
            if (j > 0 && !(cum < (double)p.top_p)) l[(size_t)i] = -INFINITY;
            else cum += prob[(size_t)i];
        }
        softmax();
    }
}

static void test_sampler() {
    printf("sampler (vs a brute-force implementation on the full vocabulary):\n");
    Rng rng(2);
    struct P { f32 t, minp; int k; f32 topp; };
    const P combos[] = {{1, 0.005f, 0, 1}, {1, 0, 0, 1}, {0.7f, 0.005f, 0, 1}, {1.3f, 0.05f, 0, 1}, {1, 0, 40, 1}, {1, 0, 0, 0.9f}, {0.8f, 0.01f, 20, 0.95f},
                       {1, 0.5f, 3, 0.5f}, {2.0f, 0, 5, 0.3f}, {1, 1.0f, 0, 1}, {0, 0.005f, 0, 1}, {0, 0, 7, 0.2f}, {1, 0.005f, 1, 1}, {1, 0, 0, 0.01f}};
    int bad = 0, cases = 0;
    double worst = 0;
    for (const P& c : combos) {
        for (int it = 0; it < 60; it++) {
            const int n = it == 0 ? 262144 : 50 + (int)(rng.next() % 3000);
            std::vector<f32> lg((size_t)n);
            const double spread = it % 3 == 0 ? 2.0 : 12.0;
            for (int i = 0; i < n; i++) {
                double v = (rng.uniform() + rng.uniform() + rng.uniform() - 1.5) * spread;
                lg[(size_t)i] = it % 4 == 1 ? (f32)(std::floor(v * 2.0) / 2.0) : (f32)v;      // quantised: many exact ties, also at the maximum
            }
            if (it % 9 == 2) lg[(size_t)(rng.next() % (u64)n)] = -INFINITY;
            SamplerParams sp;
            sp.temperature = c.t; sp.min_p = c.minp; sp.top_k = c.k; sp.top_p = c.topp; sp.seed = 5;
            Sampler s(sp);
            std::vector<int> ids;
            std::vector<double> pr, ref;
            s.filter(lg.data(), n, ids, pr);
            brute_dist(lg.data(), n, sp, ref);
            bool ok = std::is_sorted(ids.begin(), ids.end());
            size_t nref = 0;
            for (int i = 0; i < n; i++) if (ref[(size_t)i] > 0) nref++;
            ok = ok && nref == ids.size();
            for (size_t j = 0; ok && j < ids.size(); j++) {
                double e = std::fabs(pr[j] - ref[(size_t)ids[j]]);
                worst = std::max(worst, e);
                ok = ref[(size_t)ids[j]] > 0 && e <= 1e-12;
            }
            // the draw: same u -> the brute-force inverse CDF over the full vocabulary
            for (int d = 0; ok && d < 5; d++) {
                double u = rng.uniform(), cum = 0;
                int want = -1, last = -1;
                for (int i = 0; i < n && want < 0; i++) {
                    if (ref[(size_t)i] <= 0) continue;
                    last = i;
                    cum += ref[(size_t)i];
                    if (u < cum) want = i;
                }
                if (want < 0) want = last;
                int got = Sampler::pick(ids, pr, u);
                ok = got == want || (std::fabs(cum - u) < 1e-9);
            }
            if (sp.temperature == 0.0f) ok = ok && s.sample(lg.data(), n) == ids[0];
            cases++;
            if (!ok) bad++;
        }
    }
    check(bad == 0, "%d cases over %zu parameter sets (temperature, min_p, top_k, top_p; ties; 262144 logits): %d wrong, max |p - p_ref| %.1e", cases,
          sizeof(combos) / sizeof(combos[0]), bad, worst);
    {   // min_p boundary: a token exactly at the threshold is kept (strict '<' removes)
        f32 thr = 10.0f + logf(0.25f);
        f32 lg[5] = {10.0f, thr, std::nextafter(thr, -INFINITY), 0.0f, std::nextafter(thr, INFINITY)};
        SamplerParams sp;
        sp.min_p = 0.25f;
        Sampler s(sp);
        std::vector<int> ids;
        std::vector<double> pr;
        s.filter(lg, 5, ids, pr);
        check(ids.size() == 3 && ids[0] == 0 && ids[1] == 1 && ids[2] == 4, "min_p boundary: logit == max + ln(min_p) is kept, the next float below is removed");
    }
    {   // greedy: lowest id on ties, NaN never wins
        f32 lg[6] = {1.0f, NAN, 7.0f, 7.0f, -2.0f, 7.0f};
        SamplerParams sp;
        sp.temperature = 0;
        Sampler s(sp);
        check(s.sample(lg, 6) == 2, "greedy: lowest id among equal maxima, NaN ignored");
    }
    {   // a temperature so small that logit / T overflows: the limit distribution (uniform over the raw maxima), never NaN
        f32 lg[6] = {1.0f, 7.0f, -3.0f, 7.0f, 6.999f, -INFINITY};
        SamplerParams sp;
        sp.temperature = 1e-38f;
        Sampler s(sp);
        std::vector<int> ids;
        std::vector<double> pr;
        s.filter(lg, 6, ids, pr);
        bool ok = ids.size() == 2 && ids[0] == 1 && ids[1] == 3 && pr[0] == 0.5 && pr[1] == 0.5;
        int c1 = 0, c3 = 0;
        for (int i = 0; i < 200; i++) { int x = s.sample(lg, 6); c1 += x == 1; c3 += x == 3; }
        check(ok && c1 + c3 == 200 && c1 > 50 && c3 > 50, "temperature 1e-38 (logit / T overflows): uniform over the maxima (%d / %d draws), no NaN", c1, c3);
    }
    {   // seeded draws: reproducible, and distributed as the probabilities say
        SamplerParams sp;
        sp.min_p = 0;
        sp.seed = 1234;
        f32 lg[4] = {0.0f, logf(2.0f), logf(3.0f), logf(4.0f)};         // p = .1 .2 .3 .4
        Sampler a(sp), b(sp);
        bool same = true;
        int cnt[4] = {0, 0, 0, 0};
        const int N = 400000;
        for (int i = 0; i < N; i++) {
            int x = a.sample(lg, 4);
            if (i < 1000) same = same && x == b.sample(lg, 4);
            cnt[x]++;
        }
        double worst_sigma = 0;
        for (int i = 0; i < 4; i++) {
            double p = 0.1 * (i + 1), sd = std::sqrt(N * p * (1 - p));
            worst_sigma = std::max(worst_sigma, std::fabs(cnt[i] - N * p) / sd);
        }
        check(same, "same seed -> same sequence");
        check(worst_sigma < 4.5, "%d draws from p = .1 .2 .3 .4: worst deviation %.2f sigma", N, worst_sigma);
        sp.seed = 99;
        Sampler c2(sp);
        int diff = 0;
        Sampler a2(SamplerParams{1.0f, 0.0f, 0, 1.0f, 1234});
        for (int i = 0; i < 200; i++) diff += a2.sample(lg, 4) != c2.sample(lg, 4);
        check(diff > 50, "different seeds -> different sequences (%d of 200 draws differ)", diff);
    }
    {   // cost on the real vocabulary size with the default parameters
        const int n = 262144;
        std::vector<f32> lg((size_t)n);
        for (int i = 0; i < n; i++) lg[(size_t)i] = (f32)((rng.uniform() - 0.5) * 30.0);
        Sampler s{SamplerParams()};
        Timer t;
        int acc = 0;
        for (int i = 0; i < 200; i++) acc += s.sample(lg.data(), n);
        double us = t.us() / 200;
        check(us < 2000.0, "sample() on 262144 uniform logits in +-15 (about 46000 survivors of min_p), default parameters: %.0f us per call (checksum %d)", us, acc);
    }
}

// ------------------------------------------------------------------------------------------------ npz
static void put16(std::vector<u8>& v, u32 x) { v.push_back((u8)x); v.push_back((u8)(x >> 8)); }
static void put32(std::vector<u8>& v, u32 x) { put16(v, x & 0xFFFF); put16(v, x >> 16); }
static std::vector<u8> npy(int ver, const char* descr, const std::string& shape, const void* data, size_t bytes) {
    std::string h = std::string("{'descr': '") + descr + "', 'fortran_order': False, 'shape': " + shape + ", }";
    size_t pre = ver == 1 ? 10 : 12;
    while ((pre + h.size() + 1) % 64) h += ' ';
    h += '\n';
    std::vector<u8> v = {0x93, 'N', 'U', 'M', 'P', 'Y', (u8)ver, 0};
    if (ver == 1) put16(v, (u32)h.size());
    else put32(v, (u32)h.size());
    v.insert(v.end(), h.begin(), h.end());
    v.insert(v.end(), (const u8*)data, (const u8*)data + bytes);
    return v;
}
static void test_npz(const std::string& root, const std::string& py) {
    printf("npz reader:\n");
    {   // a hand-built ZIP: STORED members, .npy v1 and v2, an ignored non-array member, an archive comment
        f32 a[6] = {1.5f, -2.0f, 3.25f, 4.0f, 5.0f, 6.0f};
        i32 b[3] = {7, -8, 9};
        i64 c[2] = {(i64)1 << 40, -5};
        double d[2] = {0.1, -2.5};
        struct M { std::string name; std::vector<u8> data; };
        std::vector<M> ms = {{"a.npy", npy(1, "<f4", "(2, 3)", a, sizeof a)}, {"sub.b.npy", npy(2, "<i4", "(3,)", b, sizeof b)},
                             {"c.npy", npy(1, "<i8", "(2,)", c, sizeof c)}, {"readme.txt", {'h', 'i'}}, {"d.npy", npy(3, "<f8", "(2, 1)", d, sizeof d)},
                             {"s.npy", npy(1, "<f4", "()", a, 4)}};
        std::vector<u8> z, cd;
        for (const M& m : ms) {
            u32 off = (u32)z.size();
            put32(z, 0x04034b50); put16(z, 20); put16(z, 0); put16(z, 0); put16(z, 0); put16(z, 0); put32(z, 0);
            put32(z, (u32)m.data.size()); put32(z, (u32)m.data.size()); put16(z, (u32)m.name.size()); put16(z, 4);
            z.insert(z.end(), m.name.begin(), m.name.end());
            put16(z, 0x9999); put16(z, 0);                                   // an unknown extra field in the local header
            z.insert(z.end(), m.data.begin(), m.data.end());
            put32(cd, 0x02014b50); put16(cd, 20); put16(cd, 20); put16(cd, 0); put16(cd, 0); put16(cd, 0); put16(cd, 0); put32(cd, 0);
            put32(cd, (u32)m.data.size()); put32(cd, (u32)m.data.size()); put16(cd, (u32)m.name.size()); put16(cd, 0); put16(cd, 0); put16(cd, 0);
            put16(cd, 0); put32(cd, 0); put32(cd, off);
            cd.insert(cd.end(), m.name.begin(), m.name.end());
        }
        u32 cd_off = (u32)z.size();
        z.insert(z.end(), cd.begin(), cd.end());
        put32(z, 0x06054b50); put16(z, 0); put16(z, 0); put16(z, (u32)ms.size()); put16(z, (u32)ms.size()); put32(z, (u32)cd.size()); put32(z, cd_off);
        put16(z, 5);
        for (char ch : std::string("hello")) z.push_back((u8)ch);
        std::string path = root + "\\build\\te_hand.npz";
        FILE* f = fopen(path.c_str(), "wb");
        NC_ASSERT(f);
        fwrite(z.data(), 1, z.size(), f);
        fclose(f);
        Npz n(path);
        bool ok = n.keys().size() == 5 && n.has("a") && n.has("sub.b") && !n.has("readme.txt") && n.info("a").shape == std::vector<i64>{2, 3};
        auto ra = n.read_f32("a"), r1 = n.row_f32("a", 1), rd = n.read_f32("d"), rs = n.read_f32("s");
        auto rb = n.read_int("sub.b"), rc = n.read_int("c");
        ok = ok && ra.size() == 6 && ra[2] == 3.25f && r1.size() == 3 && r1[0] == 4.0f && r1[2] == 6.0f && rb == std::vector<i64>{7, -8, 9} &&
             rc[0] == ((i64)1 << 40) && rc[1] == -5 && rd.size() == 2 && rd[0] == (f32)0.1 && rs.size() == 1 && rs[0] == 1.5f &&
             n.info("s").shape.empty() && n.row_int("sub.b", 2)[0] == 9;
        check(ok, "hand-built archive (v1/v2/v3 headers, f4 f8 i4 i8, 0-d array, extra fields, archive comment)");
    }
    if (py.empty()) { printf("  [skip] numpy-written archive (NC_PY not set)\n"); return; }
    {
        std::string path = root + "\\build\\te_np.npz";
        std::string code = "import numpy as np; r=np.arange(300000,dtype=np.float32).reshape(1000,300); "
                           "np.savez(r'" + path + "', big=r*0.5-7, ids=np.array([3,1,4,1,5],dtype=np.int32), "
                           "i8=np.arange(-3,4), **{'b2.x':np.ones((2,3,4),dtype=np.float32)*np.arange(4,dtype=np.float32)})";
        std::string cmd = "\"\"" + py + "\" -c \"" + code + "\"\"";
        int rc = system(cmd.c_str());
        if (rc != 0) { check(false, "python could not write %s (exit %d)", path.c_str(), rc); return; }
        Npz n(path);
        bool ok = n.info("big").shape == std::vector<i64>{1000, 300} && n.info("b2.x").shape == std::vector<i64>{2, 3, 4};
        auto row = n.row_f32("big", 999);
        for (int i = 0; ok && i < 300; i++) ok = row[(size_t)i] == (f32)(999 * 300 + i) * 0.5f - 7.0f;
        auto all = n.read_f32("big");
        ok = ok && all.size() == 300000 && all[123456] == 123456 * 0.5f - 7.0f;
        ok = ok && n.read_int("ids") == std::vector<i64>{3, 1, 4, 1, 5} && n.read_int("i8") == std::vector<i64>{-3, -2, -1, 0, 1, 2, 3};
        auto x = n.row_f32("b2.x", 1);
        ok = ok && x.size() == 12 && x[7] == 3.0f && x[8] == 0.0f;
        check(ok, "numpy.savez archive (float32 [1000,300], int32, int64, 3-d array, dotted key)");
    }
}

// ------------------------------------------------------------------------------------------------ CPU expert kernel
static std::vector<u8> random_record(Rng& rng, int L, int F, int scale_lo, int scale_span) {
    size_t n1 = (size_t)F * (size_t)(L / 2), s1 = (size_t)F * (size_t)(L / 32), n2 = (size_t)L * (size_t)(F / 2), s2 = (size_t)L * (size_t)(F / 32);
    std::vector<u8> rec(n1 + s1 + n2 + s2);
    for (size_t i = 0; i < rec.size(); i++) rec[i] = (u8)rng.next();
    for (size_t i = 0; i < s1; i++) rec[n1 + i] = (u8)(scale_lo + (int)(rng.next() % (u64)scale_span));
    for (size_t i = 0; i < s2; i++) rec[n1 + s1 + n2 + i] = (u8)(scale_lo - 4 + (int)(rng.next() % (u64)scale_span));
    return rec;
}

static void test_expert_eval() {
    printf("CPU expert kernel (AVX-512 vs the literal scalar definition):\n");
    Rng rng(3);
    struct D { int L, F; };
    for (D d : {D{32, 64}, D{768, 4096}, D{64, 32}}) {
        std::vector<u8> rec = random_record(rng, d.L, d.F, 117, 6);
        std::vector<f32> r((size_t)d.L), h((size_t)d.F), z1((size_t)d.L), z2((size_t)d.L);
        for (f32& v : r) v = (f32)((rng.uniform() - 0.5) * 4.0);
        Timer t;
        expert_eval_scalar(rec.data(), d.L, d.F, 16.0f, r.data(), h.data(), z1.data());
        double t1 = t.ms();
        t.reset();
        expert_eval(rec.data(), d.L, d.F, 16.0f, r.data(), h.data(), z2.data());
        double t2 = t.ms();
        double mx = 0, err = 0;
        for (int j = 0; j < d.L; j++) { mx = std::max(mx, (double)std::fabs(z1[(size_t)j])); err = std::max(err, (double)std::fabs(z1[(size_t)j] - z2[(size_t)j])); }
        check(mx > 0 && err <= 2e-5 * mx, "latent %d hidden %d: max |diff| / max|z| = %.2e (scalar %.2f ms, AVX-512 %.2f ms)", d.L, d.F, err / mx, t1, t2);
    }
    {   // exact case: W1 = +1 everywhere (code 2, scale 127), W2 = -0.5 * 2^-3 (code 9, scale 124); r = 0.25 -> h = 8, act = (16 tanh(.5))^2
        const int L = 32, F = 64;
        std::vector<u8> rec((size_t)F * 16 + (size_t)F + (size_t)L * 32 + (size_t)L * 2);
        size_t p = 0;
        for (int i = 0; i < F * 16; i++) rec[p++] = 0x22;
        for (int i = 0; i < F; i++) rec[p++] = 127;
        for (int i = 0; i < L * 32; i++) rec[p++] = 0x99;
        for (int i = 0; i < L * 2; i++) rec[p++] = 124;
        std::vector<f32> r((size_t)L, 0.25f), h((size_t)F), z((size_t)L), zs((size_t)L);
        expert_eval(rec.data(), L, F, 16.0f, r.data(), h.data(), z.data());
        expert_eval_scalar(rec.data(), L, F, 16.0f, r.data(), h.data(), zs.data());
        f32 g = 16.0f * std::tanh(8.0f / 16.0f);
        f32 want = -0.0625f * (g * g) * 64.0f;
        check(std::fabs(z[0] - want) <= 1e-5f * std::fabs(want) && std::fabs(zs[5] - want) <= 1e-5f * std::fabs(want) && z[0] == z[31],
              "hand-made record: z = %.6f, expected %.6f (nibble order, code table, E8M0 scale, activation)", (double)z[0], (double)want);
        // nibble order: only the ODD columns of W1 are non-zero (high nibble = 2) and r is 1 on even columns only -> h = 0
        p = 0;
        for (int i = 0; i < F * 16; i++) rec[p++] = 0x20;
        for (int i = 0; i < L; i++) r[(size_t)i] = (i & 1) ? 0.0f : 1.0f;
        expert_eval(rec.data(), L, F, 16.0f, r.data(), h.data(), z.data());
        expert_eval_scalar(rec.data(), L, F, 16.0f, r.data(), h.data(), zs.data());
        check(z[0] == 0.0f && zs[0] == 0.0f, "even column = low nibble (both kernels)");
    }
}

// ------------------------------------------------------------------------------------------------ helpers (python)
static int run_py(const std::string& py, const std::string& args) {
    std::string cmd = "\"\"" + py + "\" " + args + "\"";
    return system(cmd.c_str());
}

// Wraps a provider and multiplies the CPU result of one MoE ordinal by a factor: an injected error for the negative test.
struct Perturb : ExpertProvider {
    ExpertProvider* inner;
    int ord, cur = -1;
    f32 factor;
    int latent;
    Perturb(ExpertProvider* p, int ord, f32 factor, int latent) : inner(p), ord(ord), factor(factor), latent(latent) {}
    void begin(int moe_ord, const int* ids, const f32* w, int k, std::vector<int>& gs, std::vector<f32>& gw) override { cur = moe_ord; inner->begin(moe_ord, ids, w, k, gs, gw); }
    void finish(const f32* r, f32* z) override {
        inner->finish(r, z);
        if (cur == ord) for (int i = 0; i < latent; i++) z[i] *= factor;
    }
    bool has_cpu_work() const override { return inner->has_cpu_work(); }
};

static void test_provider(const Checkpoint& ck) {
    printf("DirectProvider (tiny checkpoint):\n");
    const ModelConfig& c = ck.cfg;
    const int K = c.top_k, L = c.latent, F = c.exp_hidden;
    Rng rng(4);
    std::vector<f32> r((size_t)L), z((size_t)L), want((size_t)L), y((size_t)L), h((size_t)F);
    for (f32& v : r) v = (f32)((rng.uniform() - 0.5) * 3.0);
    auto reference = [&](int ord, const std::vector<int>& ids, const std::vector<f32>& w, const std::vector<int>& skip_slots_of) {
        std::fill(want.begin(), want.end(), 0.0f);
        std::vector<ExpertLoc> locs = expert_locs(ck, ord);
        std::vector<u8> rec(expert_bytes(c));
        for (size_t i = 0; i < ids.size(); i++) {
            if (std::find(skip_slots_of.begin(), skip_slots_of.end(), ids[i]) != skip_slots_of.end()) continue;
            ck.read_bytes(locs[(size_t)ids[i]].shard, locs[(size_t)ids[i]].offset, rec.size(), rec.data());
            expert_eval_scalar(rec.data(), L, F, c.act_clamp, r.data(), h.data(), y.data());
            for (int j = 0; j < L; j++) want[(size_t)j] += w[i] * y[(size_t)j];
        }
    };
    auto maxrel = [&] {
        double mx = 0, e = 0;
        for (int j = 0; j < L; j++) { mx = std::max(mx, (double)std::fabs(want[(size_t)j])); e = std::max(e, (double)std::fabs(want[(size_t)j] - z[(size_t)j])); }
        return mx > 0 ? e / mx : e;
    };
    {   // CPU only, LRU of exactly top_k records
        DirectOptions o;
        o.cache_records = K;
        o.threads = 3;
        DirectProvider p(ck, o);
        std::vector<int> gs;
        std::vector<f32> gw;
        double worst = 0;
        bool no_gpu = true;
        for (int it = 0; it < 30; it++) {
            int ord = it % c.n_moe;
            std::vector<int> ids;
            while ((int)ids.size() < K) { int e = (int)(rng.next() % (u64)c.n_experts); if (std::find(ids.begin(), ids.end(), e) == ids.end()) ids.push_back(e); }
            std::vector<f32> w((size_t)K);
            for (f32& v : w) v = (f32)rng.uniform();
            p.begin(ord, ids.data(), w.data(), K, gs, gw);
            no_gpu = no_gpu && gs.empty() && p.has_cpu_work();
            p.finish(r.data(), z.data());
            reference(ord, ids, w, {});
            worst = std::max(worst, maxrel());
        }
        check(no_gpu && worst <= 2e-5, "CPU path vs scalar evaluation of the records read directly: max error %.2e", worst);
        check(p.cpu_pairs() == (u64)(30 * K) && p.disk_reads() <= p.cpu_pairs() && p.disk_reads() >= (u64)K, "LRU of %d records: %llu pairs, %llu disk reads",
              K, (unsigned long long)p.cpu_pairs(), (unsigned long long)p.disk_reads());
        // same block twice: the second time everything is in the LRU
        std::vector<int> ids = {1, 3, 5, 7};
        ids.resize((size_t)K, 0);
        for (int i = 4; i < K; i++) ids[(size_t)i] = 7 + i;
        std::vector<f32> w((size_t)K, 0.5f);
        p.begin(0, ids.data(), w.data(), K, gs, gw);
        p.finish(r.data(), z.data());
        u64 before = p.disk_reads();
        std::vector<f32> z1 = z;
        p.begin(0, ids.data(), w.data(), K, gs, gw);
        p.finish(r.data(), z.data());
        check(p.disk_reads() == before && z1 == z, "repeated block served from the LRU (no disk read), identical result");
        p.begin(0, ids.data(), w.data(), K, gs, gw);
        check(p.has_cpu_work(), "has_cpu_work after begin");
        p.finish(r.data(), z.data());
        check(!p.has_cpu_work(), "no pending work after finish");
    }
    {   // GPU rules: EVEN places even global ids; ALL places everything until the slots run out; the GPU result joins correctly
        gpu::ExpertSlab* slab = gpu::slab_create(c, 6);
        gpu::dptr d_r = gpu::upload_new(r), d_z = gpu::alloc_n<f32>((size_t)L);
        for (GpuRule rule : {GpuRule::EVEN, GpuRule::ALL}) {
            DirectOptions o;
            o.rule = rule;
            DirectProvider p(ck, o, slab);
            std::vector<int> gs;
            std::vector<f32> gw;
            bool ok = true;
            double worst = 0;
            for (int it = 0; it < 12; it++) {
                int ord = it % c.n_moe;
                std::vector<int> ids;
                while ((int)ids.size() < K) { int e = (int)(rng.next() % (u64)c.n_experts); if (std::find(ids.begin(), ids.end(), e) == ids.end()) ids.push_back(e); }
                std::vector<f32> w((size_t)K);
                for (f32& v : w) v = (f32)(0.1 + rng.uniform());
                p.begin(ord, ids.data(), w.data(), K, gs, gw);
                int n = (int)gs.size();
                ok = ok && gs.size() == gw.size() && n <= K && (n == K) == !p.has_cpu_work();
                if (rule == GpuRule::EVEN && it == 0) {      // nothing placed yet: exactly the even global ids are on the GPU, in routing order
                    size_t j = 0;
                    for (int i = 0; i < K; i++)
                        if ((ord * c.n_experts + ids[(size_t)i]) % 2 == 0) { ok = ok && j < gw.size() && gw[j] == w[(size_t)i]; j++; }
                    ok = ok && j == gw.size();
                }
                std::vector<f32> zc((size_t)L), zg((size_t)L, 0.0f);
                p.finish(r.data(), zc.data());
                if (n > 0) {
                    gs.resize((size_t)K, 0);
                    gw.resize((size_t)K, 0.0f);
                    gpu::experts_run(slab, d_r, d_z, 1, &n, gs.data(), gw.data(), c.act_clamp);
                    gpu::download(zg.data(), d_z, (size_t)L * sizeof(f32));
                }
                for (int j = 0; j < L; j++) z[(size_t)j] = zc[(size_t)j] + zg[(size_t)j];
                reference(ord, ids, w, {});
                worst = std::max(worst, maxrel());
            }
            check(ok && worst <= 2e-5 && p.slots_used() <= 6 && p.gpu_pairs() > 0 && p.cpu_pairs() > 0,
                  "rule %s, 6 slots: GPU + CPU parts sum to the scalar reference (max error %.2e; %llu GPU pairs, %llu CPU pairs, %d slots used)",
                  rule == GpuRule::EVEN ? "EVEN" : "ALL", worst, (unsigned long long)p.gpu_pairs(), (unsigned long long)p.cpu_pairs(), p.slots_used());
        }
        gpu::release(d_r);
        gpu::release(d_z);
        gpu::slab_free(slab);
    }
}

// ------------------------------------------------------------------------------------------------ engine end to end
static double max_rel(const std::vector<f32>& a, const std::vector<f32>& b) {
    double mx = 0, e = 0;
    for (size_t i = 0; i < a.size(); i++) { mx = std::max(mx, (double)std::fabs(b[i])); e = std::max(e, (double)std::fabs(a[i] - b[i])); }
    return mx > 0 ? e / mx : e;
}

static void test_engine(const std::string& root, const std::string& py) {
    const std::string ids = "1,17,300,5,511,0,42,42,7,255,128,64,32,16,8,4,2,400,333,222";
    struct V { const char* name; const char* tiny_args; const char* what; };
    const V variants[] = {{"te_a", "--seed 21", "default tiny checkpoint"},
                          {"te_s", "--seed 22 --sat", "saturating FP8 scales (--sat)"},
                          {"te_k", "--seed 23 --topk 8", "sparse attention (--topk 8, 20 tokens)"}};
    for (const V& v : variants) {
        std::string dir = root + "\\build\\" + v.name, npz = dir + ".npz";
        if (run_py(py, "\"" + root + "\\ref\\make_tiny.py\" \"" + dir + "\" " + v.tiny_args + " > NUL") != 0 ||
            run_py(py, "\"" + root + "\\ref\\ncref.py\" \"" + dir + "\" --ids " + ids + " --gen 6 --quiet --out \"" + npz + "\"") != 0) {
            check(false, "%s: make_tiny.py / ncref.py failed", v.name);
            continue;
        }
        printf("engine vs ncref.py, %s:\n", v.what);
        Checkpoint ck = Checkpoint::open(dir);
        const ModelConfig& c = ck.cfg;
        Npz ref(npz);
        if (&v == &variants[0]) test_provider(ck);
        EngineOptions eo;
        eo.trace = true;
        eo.verbose = false;
        eo.vram_slots = c.n_moe * c.n_experts;
        eo.max_ctx = 64;
        Engine eng(ck, eo);
        CheckOptions co;
        co.quiet = true;
        co.tol = 2e-4;
        struct R { GpuRule rule; const char* name; };
        std::vector<f32> logits_cpu;
        for (R r : {R{GpuRule::NONE, "CPU-only experts"}, R{GpuRule::ALL, "GPU-only experts"}, R{GpuRule::EVEN, "mixed experts"}}) {
            DirectOptions d;
            d.rule = r.rule;
            DirectProvider p(ck, d, eng.slab());
            eng.set_provider(&p);
            eng.reset_stats();
            CheckResult res = check_against(eng, ref, co, stdout);
            const EngineStats& st = eng.stats();
            bool mode_ok = r.rule == GpuRule::NONE ? st.gpu_pairs == 0 : r.rule == GpuRule::ALL ? (st.cpu_pairs == 0 && st.cpu_blocks == 0) : (st.gpu_pairs > 0 && st.cpu_pairs > 0);
            double worst = 0;
            for (auto& kv : res.fam) worst = std::max(worst, kv.second.array);
            check(res.pass && mode_ok && res.tokens == (int)ref.info("ids").shape[0] && res.argmax_agree == res.tokens && res.last_top5_same && res.near_ties == 0,
                  "%s: %d tokens x %d blocks, worst array-relative error of any intermediate %.2e, final logits %.2e; pairs GPU %llu / CPU %llu%s%s", r.name,
                  res.tokens, res.blocks, worst, res.fam["final_logits"].array, (unsigned long long)st.gpu_pairs, (unsigned long long)st.cpu_pairs,
                  res.fam.count("sel") ? strf("; %ld sparse selections compared, %d differ", res.fam["sel"].arrays, res.sel_mismatch).c_str() : "",
                  res.first_fail.empty() ? "" : (" — " + res.first_fail).c_str());
            if (r.rule == GpuRule::NONE) logits_cpu = eng.trace().f.at("logits");
            eng.set_provider(nullptr);
        }
        if (&v != &variants[0]) continue;

        // ---- negative tests: the checker must fail, and say where
        {
            DirectOptions d;
            DirectProvider p(ck, d);
            Perturb bad(&p, 1, 1.01f, c.latent);          // +1% on z of the second MoE block
            eng.set_provider(&bad);
            CheckResult res = check_against(eng, ref, co, stdout);
            int blk = -1;
            for (int b = 0; b < c.n_blocks; b++) if (c.blocks[(size_t)b].moe_ord == 1) blk = b;
            std::string want = strf("token 0, block %d", blk), key = strf("\"b%d.z\"", blk);
            check(!res.pass && res.first_fail.find(want) != std::string::npos && res.first_fail.find(key) != std::string::npos,
                  "injected +1%% on z of MoE ordinal 1 is detected at the right place: %s", res.first_fail.substr(0, 110).c_str());
            eng.set_provider(nullptr);
        }
    }
}

static void test_engine_modes(const std::string& root) {
    printf("engine modes (tiny checkpoint te_a):\n");
    Checkpoint ck = Checkpoint::open(root + "\\build\\te_a");
    const ModelConfig& c = ck.cfg;
    Npz ref(root + "\\build\\te_a.npz");
    std::vector<i64> ids = ref.read_int("ids");
    std::vector<i64> gen = ref.read_int("gen_ids");
    const int n_prompt = (int)ids.size() - ((int)gen.size() - 1);
    EngineOptions eo;
    eo.verbose = false;
    eo.vram_slots = 20;
    eo.max_ctx = 40;
    Engine eng(ck, eo);
    DirectOptions d;
    d.rule = GpuRule::EVEN;
    DirectProvider p(ck, d, eng.slab());
    eng.set_provider(&p);
    // (1) no trace, logits only for the last prompt token, then greedy generation: must reproduce ncref --gen
    Sampler greedy(SamplerParams{0.0f, 0.0f, 0, 1.0f, 0});
    const f32* lg = nullptr;
    bool null_ok = true;
    for (int t = 0; t < n_prompt; t++) {
        lg = eng.step((int)ids[(size_t)t], t == n_prompt - 1);
        if (t < n_prompt - 1) null_ok = null_ok && lg == nullptr;
    }
    std::vector<int> out;
    for (size_t i = 0; i < gen.size(); i++) {
        int tok = greedy.sample(lg, c.vocab);
        out.push_back(tok);
        if (i + 1 < gen.size()) lg = eng.step(tok, true);
    }
    bool same = out.size() == gen.size();
    for (size_t i = 0; same && i < gen.size(); i++) same = out[i] == (int)gen[i];
    std::vector<f32> last(lg, lg + c.vocab);
    std::vector<f32> ref_last = ref.row_f32("logits", (i64)ids.size() - 1);
    check(null_ok && same && eng.pos() == (int)ids.size(), "prefill without logits + greedy generation reproduces ncref --gen (%zu tokens), final logits error %.2e",
          gen.size(), max_rel(last, ref_last));
    check(max_rel(last, ref_last) <= 2e-4, "logits after skipping the unembedding during prefill match the reference");
    // (2) reset: the same sequence again gives bit-identical logits (state fully cleared; the slab placement is unchanged)
    eng.reset();
    for (size_t t = 0; t < ids.size(); t++) lg = eng.step((int)ids[t], t + 1 == ids.size());
    bool bit = true;
    for (int i = 0; i < c.vocab; i++) bit = bit && lg[i] == last[(size_t)i];
    check(bit && eng.pos() == (int)ids.size(), "reset() + same tokens: bit-identical logits");
    // (3) statistics: counters consistent, every phase timed
    const EngineStats& st = eng.stats();
    check(st.tokens == 2 * ids.size() && st.moe_blocks == st.tokens * (u64)c.n_moe && st.gpu_pairs + st.cpu_pairs == st.moe_blocks * (u64)c.top_k &&
              st.logit_steps == gen.size() + 1 && st.total() > 0,
          "statistics: %llu tokens, %llu MoE block evaluations, %llu GPU + %llu CPU pairs, %llu logits downloads", (unsigned long long)st.tokens,
          (unsigned long long)st.moe_blocks, (unsigned long long)st.gpu_pairs, (unsigned long long)st.cpu_pairs, (unsigned long long)st.logit_steps);
    print_breakdown(stdout, st, "  tiny model");
    // (4) ReplayProvider: a recorded pass and its replay give bit-identical logits; the replay never reaches the inner provider
    {
        ReplayProvider rp(&p, c.top_k, c.latent);
        eng.set_provider(&rp);
        eng.reset();
        rp.start_record();
        for (size_t t = 0; t < ids.size(); t++) lg = eng.step((int)ids[t], t + 1 == ids.size());
        bool rec_same = true;
        for (int i = 0; i < c.vocab; i++) rec_same = rec_same && lg[i] == last[(size_t)i];
        const u64 inner_pairs = p.cpu_pairs() + p.gpu_pairs();
        const u64 finish_before = eng.stats().cpu_blocks;
        eng.reset();
        rp.start_replay();
        for (size_t t = 0; t < ids.size(); t++) lg = eng.step((int)ids[t], t + 1 == ids.size());
        bool rep_same = true;
        for (int i = 0; i < c.vocab; i++) rep_same = rep_same && lg[i] == last[(size_t)i];
        check(rec_same && rep_same && rp.recorded_calls() == ids.size() * (size_t)c.n_moe && rp.replayed_calls() == rp.recorded_calls() &&
                  p.cpu_pairs() + p.gpu_pairs() == inner_pairs && rp.max_weight_deviation() == 0.0f && eng.stats().cpu_blocks > finish_before,
              "ReplayProvider: recorded pass and replayed pass give bit-identical logits (%zu block evaluations replayed, inner provider untouched)",
              rp.recorded_calls());
        eng.set_provider(&p);
    }
}

// ------------------------------------------------------------------------------------------------ schedules / fusions
// EngineOptions::sched (old / D), fuse (small fused kernels, lookahead read folded into the previous write), fuse_db
// (wqkvg|wdb in one mat-vec) must not change a single bit of the logits: same kernels, same inputs, other order.
// Every combination is run on the same tokens (logits at every step, untraced) and compared bit for bit with the
// earlier configuration (old, no fusion), with lookahead off and on (depth 2: up to 4 reads folded), CPU-only / GPU-only
// / mixed experts and the churning provider below (slots overwritten while the engine runs), dense and sparse
// attention. Also: step_cands gives the candidates of the same row (checked against the host sampler) and
// fetch_logits the same row; and the launch count per token drops with the fusions.
struct Churn;
static void test_schedules(const std::string& root);

// ------------------------------------------------------------------------------------------------ adversarial review tests
// A provider whose VRAM subset CHANGES all the time: every pair goes to the GPU or to the CPU by a seeded coin flip,
// and the few slab slots are recycled (least recently used slot that the current block does not use), so that slots
// are overwritten with other experts while the engine runs. This is what a tier manager does; the engine must give
// the same result whatever the split.
struct Churn : ExpertProvider {
    Checkpoint ck;
    gpu::ExpertSlab* slab;
    DirectProvider cpu;
    Rng rng;
    int n_experts, stamp = 0;
    std::vector<int> slot_gid, slot_stamp;
    std::vector<std::vector<ExpertLoc>> locs;
    std::vector<u8> rec;
    std::vector<int> c_ids;
    std::vector<f32> c_w;
    u64 evictions = 0, uploads = 0, n_gpu = 0, n_cpu = 0;
    Churn(const Checkpoint& ck_, gpu::ExpertSlab* slab_, u64 seed)
        : ck(ck_), slab(slab_), cpu(ck_, DirectOptions()), rng(seed), n_experts(ck_.cfg.n_experts), slot_gid((size_t)gpu::slab_slots(slab_), -1),
          slot_stamp((size_t)gpu::slab_slots(slab_), 0), locs((size_t)ck_.cfg.n_moe + 1), rec(expert_bytes(ck_.cfg)) {}
    void begin(int ord, const int* ids, const f32* w, int k, std::vector<int>& gs, std::vector<f32>& gw) override {
        gs.clear();
        gw.clear();
        c_ids.clear();
        c_w.clear();
        stamp++;
        if (locs[(size_t)ord].empty()) locs[(size_t)ord] = expert_locs(ck, ord);
        for (int i = 0; i < k; i++) {
            const int gid = ord * n_experts + ids[i];
            int slot = -1;
            if (rng.next() & 1) {
                for (size_t j = 0; j < slot_gid.size(); j++) if (slot_gid[j] == gid) slot = (int)j;
                if (slot < 0) {
                    for (size_t j = 0; j < slot_gid.size(); j++)
                        if (slot_stamp[j] != stamp && (slot < 0 || slot_stamp[j] < slot_stamp[(size_t)slot])) slot = (int)j;
                    if (slot >= 0) {
                        const ExpertLoc& l = locs[(size_t)ord][(size_t)ids[i]];
                        ck.read_bytes(l.shard, l.offset, rec.size(), rec.data());
                        gpu::slab_upload(slab, slot, rec.data());
                        if (slot_gid[(size_t)slot] >= 0) evictions++;
                        slot_gid[(size_t)slot] = gid;
                        uploads++;
                    }
                }
            }
            if (slot >= 0) { slot_stamp[(size_t)slot] = stamp; gs.push_back(slot); gw.push_back(w[i]); n_gpu++; }
            else { c_ids.push_back(ids[i]); c_w.push_back(w[i]); n_cpu++; }
        }
        if (!c_ids.empty()) {
            std::vector<int> g2;
            std::vector<f32> w2;
            cpu.begin(ord, c_ids.data(), c_w.data(), (int)c_ids.size(), g2, w2);
        }
    }
    void finish(const f32* r, f32* z) override { cpu.finish(r, z); }
    bool has_cpu_work() const override { return cpu.has_cpu_work(); }
};

static void test_schedules(const std::string& root) {
    printf("schedules and fusions: bit-identical logits in every combination:\n");
    // early: EngineOptions::early_flush (the post-expert kernels submitted as soon as provider.finish returns); probe:
    // EngineOptions::gap_probe (timing events around them): neither may change a bit
    struct Cfg { int sched; bool fuse, fuse_db, early = false, probe = false; };
    const Cfg cfgs[] = {{0, false, false}, {1, false, false}, {0, true, false}, {0, false, true}, {1, true, true}, {1, true, false}, {0, true, true},
                        {1, true, true, true, false}, {1, false, false, true, true}, {1, true, true, false, true}};
    for (const char* model : {"te_a", "te_k"}) {
        Checkpoint ck = Checkpoint::open(root + "\\build\\" + model);
        const ModelConfig& c = ck.cfg;
        Npz ref(root + "\\build\\" + model + ".npz");
        std::vector<i64> ids = ref.read_int("ids");
        for (int la : {0, 4}) {
            for (int pv = 0; pv < 4; pv++) {           // 0 CPU-only, 1 GPU-only, 2 mixed, 3 churn
                std::vector<std::vector<f32>> base;
                double base_launch = 0;
                int n_bad = 0, n_cfg = 0;
                std::string detail;
                for (const Cfg& g : cfgs) {
                    EngineOptions eo;
                    eo.verbose = false;
                    eo.vram_slots = pv == 3 ? 6 : c.n_moe * c.n_experts;
                    eo.max_ctx = 64;
                    eo.sched = g.sched;
                    eo.fuse = g.fuse;
                    eo.fuse_db = g.fuse_db;
                    eo.early_flush = g.early;
                    eo.gap_probe = g.probe;
                    eo.lookahead = la;
                    eo.lookahead_depth = la ? 2 : 1;
                    Engine eng(ck, eo);
                    DirectOptions d;
                    d.rule = pv == 0 ? GpuRule::NONE : pv == 1 ? GpuRule::ALL : GpuRule::EVEN;
                    std::unique_ptr<DirectProvider> p;
                    std::unique_ptr<Churn> ch;
                    if (pv == 3) { ch.reset(new Churn(ck, eng.slab(), 77)); eng.set_provider((ExpertProvider*)ch.get()); }
                    else { p.reset(new DirectProvider(ck, d, eng.slab())); eng.set_provider(p.get()); }
                    std::vector<std::vector<f32>> rows;
                    bool cand_ok = true;
                    for (size_t t = 0; t < ids.size(); t++) {
                        if (t % 3 == 2) {           // every third step through step_cands (default sampler parameters)
                            SamplerParams sp;
                            Sampler s1(sp), s2(sp);
                            f32 delta;
                            s1.cand_delta(&delta);
                            const LogitCands* cd = eng.step_cands((int)ids[t], delta);
                            std::vector<int> ci;
                            std::vector<f32> cv;
                            int n = 0;
                            f32 mx = 0;
                            if (cd) { ci.assign(cd->id, cd->id + cd->n); cv.assign(cd->val, cd->val + cd->n); n = cd->n; mx = cd->max; }
                            const f32* lg = eng.fetch_logits();
                            rows.emplace_back(lg, lg + c.vocab);
                            if (cd) {
                                std::vector<int> a, b;
                                std::vector<double> pa, pb;
                                s1.filter(lg, c.vocab, a, pa);
                                const bool dec = s2.filter_cands(ci.data(), cv.data(), n, mx, b, pb);
                                cand_ok = cand_ok && dec && a == b && pa == pb;
                            }
                        } else {
                            const f32* lg = eng.step((int)ids[t], true);
                            rows.emplace_back(lg, lg + c.vocab);
                        }
                    }
                    const EngineStats& st = eng.stats();
                    const double lpt = (double)st.launches / (double)std::max<u64>(1, st.tokens);
                    if (n_cfg == 0) { base = rows; base_launch = lpt; }
                    else {
                        bool same = rows.size() == base.size();
                        for (size_t t = 0; same && t < rows.size(); t++) same = memcmp(rows[t].data(), base[t].data(), rows[t].size() * 4) == 0;
                        if (!same) n_bad++;
                        detail += strf(" %s%s%s%s%s:%s %.1f", g.sched ? "D" : "old", g.fuse ? "+fuse" : "", g.fuse_db ? "+db" : "", g.early ? "+early" : "",
                                       g.probe ? "+probe" : "", same ? "same" : "DIFF", lpt);
                        // the probe measured something whenever a MoE block had CPU work (CPU-only, mixed and churn providers)
                        if (g.probe && g.sched == 1 && pv != 1 && st.gap.blocks == 0) { n_bad++; detail += " [gap probe: no block measured]"; }
                    }
                    if (!cand_ok) { n_bad++; detail += " [step_cands disagrees with the host sampler]"; }
                    n_cfg++;
                    eng.set_provider(nullptr);
                }
                check(n_bad == 0, "%s, lookahead %d, %s: %d configurations vs old unfused (%.1f launches per token):%s", model, la,
                      pv == 0 ? "CPU-only" : pv == 1 ? "GPU-only" : pv == 2 ? "mixed" : "churn", n_cfg, base_launch, detail.c_str());
                // the same configurations switched between sequences on ONE engine (Engine::set_sched / set_fuse /
                // set_early_flush / set_gap_probe / set_lookahead_p, as `nc abbench` does), fuse_db fixed at construction
                if (pv != 3) {
                    EngineOptions eo;
                    eo.verbose = false;
                    eo.vram_slots = c.n_moe * c.n_experts;
                    eo.max_ctx = 64;
                    eo.fuse_db = false;
                    eo.lookahead = la;
                    eo.lookahead_depth = la ? 2 : 1;
                    Engine eng(ck, eo);
                    DirectOptions d;
                    d.rule = pv == 0 ? GpuRule::NONE : pv == 1 ? GpuRule::ALL : GpuRule::EVEN;
                    DirectProvider p(ck, d, eng.slab());
                    eng.set_provider(&p);
                    int bad = 0, n_sw = 0;
                    for (int rep = 0; rep < 2; rep++)
                        for (const Cfg& g : cfgs) {
                            if (g.fuse_db) continue;
                            eng.reset();
                            eng.set_sched(g.sched);
                            eng.set_fuse(g.fuse);
                            eng.set_early_flush(g.early);
                            eng.set_gap_probe(g.probe);
                            if (la) eng.set_lookahead_p(rep == 0 ? la : 1 + (la - 1) / 2);
                            bool same = true;
                            for (size_t t = 0; t < ids.size(); t++) {
                                const f32* lg = eng.step((int)ids[t], true);
                                same = same && memcmp(lg, base[t].data(), (size_t)c.vocab * 4) == 0;
                            }
                            bad += !same;
                            n_sw++;
                        }
                    eng.set_provider(nullptr);
                    check(bad == 0, "%s, lookahead %d, %s: %d sequences on one engine with the options switched between them: %d differ", model, la,
                          pv == 0 ? "CPU-only" : pv == 1 ? "GPU-only" : "mixed", n_sw, bad);
                }
                // set_lookahead_p leaves no trace of earlier calls: the second prediction's P is the one given at
                // construction (here 1 + (la - 1) / 2, different from la), or follows P when none was given. The sequence
                // P = lookahead2, then P = la again made a derivation from the current pair return lookahead2 = la.
                if (la > 1 && pv == 1) {
                    const int p2 = 1 + (la - 1) / 2;
                    int got[2] = {0, 0};
                    bool mid[2] = {false, false};
                    for (int given = 0; given < 2; given++) {
                        EngineOptions eo;
                        eo.verbose = false;
                        eo.vram_slots = c.n_moe * c.n_experts;
                        eo.max_ctx = 64;
                        eo.lookahead = la;
                        eo.lookahead_depth = 2;
                        eo.lookahead2 = given ? p2 : -1;
                        Engine eng(ck, eo);
                        eng.set_lookahead_p(p2);
                        mid[given] = eng.options().lookahead == p2 && eng.options().lookahead2 == p2;
                        eng.set_lookahead_p(la);
                        got[given] = eng.options().lookahead2;
                    }
                    check(mid[0] && mid[1] && got[0] == la && got[1] == p2 && p2 != la,
                          "%s, lookahead %d: set_lookahead_p(%d) then (%d): lookahead2 follows P when it was not given (%d), stays the given one (%d) "
                          "otherwise", model, la, p2, la, got[0], got[1]);
                }
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------ schedule D, lagging GPU
// What test_schedules does not produce: (a) steps WITHOUT logits (the prompt): their tail stays queued while the host
// already writes the next token's embedding row and z_cpu rows into the host-mapped memory that queued kernels read;
// (b) a GPU that lags behind the host: a provider wrapper queues slow filler kernels inside begin() (in front of
// experts_run and of everything the block queues afterwards) and in end_token() (in front of the next token's first
// kernel), so that every host write into mapped memory happens while earlier kernels are still unfinished;
// (c) one router wait longer than the engine's blocking threshold (engine.cpp wait_flag: 2 s), in launches of
// ~120 ms each (tiny kernels on one thread block: the desktop is not affected).
// Reference: the OLD schedule, unfused, no filler, logits at every token (itself checked against ncref.py by
// test_engine). Every row a lagging run asks for must be bit-identical to the reference row of the same token.
struct Lag : ExpertProvider {
    ExpertProvider* in;
    gpu::Fn fn;
    gpu::dptr buf;
    int it_begin, it_end;          // filler iterations queued in every begin() / end_token()
    // the FIRST begin() of token long_tok queues long_n fillers of long_it iterations (the next router wait, in the
    // same token or at the start of the next one, then lasts long_n launches)
    int long_tok = -1, long_n = 0, long_it = 0, tok = 0, nb_tok = 0;
    u64 fillers = 0;
    Lag(ExpertProvider* in_, gpu::Fn fn_, gpu::dptr buf_, int ib, int ie) : in(in_), fn(fn_), buf(buf_), it_begin(ib), it_end(ie) {}
    void filler(int iters) { if (iters > 0) { gpu::launch1(fn, 1, 32, buf, iters); fillers++; } }
    void begin(int ord, const int* ids, const f32* w, int k, std::vector<int>& gs, std::vector<f32>& gw) override {
        in->begin(ord, ids, w, k, gs, gw);
        if (tok == long_tok && nb_tok == 0) for (int i = 0; i < long_n; i++) filler(long_it);
        else filler(it_begin);
        nb_tok++;
    }
    void finish(const f32* r, f32* z) override { in->finish(r, z); }
    // the rank-order interface is forwarded too (with the same fillers): the CPU experts' rows then live in the
    // host-mapped Y block of the ordinal, rewritten one token later while earlier kernels may still be queued
    bool ranked() const override { return in->ranked(); }
    bool begin_no_wait() const override { return in->begin_no_wait(); }
    void begin_ranked(int ord, const int* ids, int k, std::vector<int>& gs, std::vector<int>& gr) override {
        in->begin_ranked(ord, ids, k, gs, gr);
        if (tok == long_tok && nb_tok == 0) for (int i = 0; i < long_n; i++) filler(long_it);
        else filler(it_begin);
        nb_tok++;
    }
    void finish_y(const f32* r, f32* y) override { in->finish_y(r, y); }
    bool has_cpu_work() const override { return in->has_cpu_work(); }
    void prefetch(int ord, const int* ids, int n) override { in->prefetch(ord, ids, n); }
    bool wants_prefetch() const override { return in->wants_prefetch(); }
    void end_token() override { in->end_token(); filler(it_end); tok++; nb_tok = 0; }
};

static void test_sched_lag(const std::string& root) {
    printf("schedule D with a lagging GPU and steps without logits: bit-identical to the old schedule:\n");
    static const char* SRC = R"KS(
extern "C" __global__ void lagk(float* p, int iters) {
    float a = p[threadIdx.x];
    for (int i = 0; i < iters; ++i) a = a * 0.999999f + 1e-6f;
    p[threadIdx.x] = a;
}
)KS";
    gpu::Fn fn = gpu::function(gpu::compile("t_engine_lag", SRC), "lagk");
    gpu::dptr buf = gpu::alloc(4096);
    gpu::fill8(buf, 0, 4096);
    // calibration: nanoseconds per iteration of one launch (two measurements, the second counts)
    double ns_it = 0;
    for (int r = 0; r < 2; r++) {
        int it = 2000000;
        gpu::sync();
        Timer t;
        gpu::launch1(fn, 1, 32, buf, it);
        gpu::sync();
        ns_it = t.sec() * 1e9 / (double)it;
    }
    auto iters_for = [&](double ms) { return (int)std::min(2.0e9, std::max(1.0, ms * 1e6 / ns_it)); };
    printf("  filler kernel: %.2f ns per iteration (1.5 ms = %d iterations)\n", ns_it, iters_for(1.5));
    if (!(ns_it > 0.05)) { check(false, "the filler kernel was optimised away (%.3f ns per iteration): the test would not lag the GPU", ns_it); return; }
    for (const char* model : {"te_a", "te_k"}) {
        Checkpoint ck = Checkpoint::open(root + "\\build\\" + model);
        const ModelConfig& c = ck.cfg;
        Npz ref(root + "\\build\\" + model + ".npz");
        std::vector<i64> ids = ref.read_int("ids");
        const size_t T = ids.size();
        for (int la : {0, 4}) {
            for (int pv : {0, 2, 3}) {                 // 0 CPU-only, 2 mixed, 3 churn
                auto make = [&](Engine& eng, std::unique_ptr<DirectProvider>& p, std::unique_ptr<Churn>& ch) -> ExpertProvider* {
                    DirectOptions d;
                    d.rule = pv == 0 ? GpuRule::NONE : GpuRule::EVEN;
                    if (pv == 3) { ch.reset(new Churn(ck, eng.slab(), 77)); return ch.get(); }
                    p.reset(new DirectProvider(ck, d, eng.slab()));
                    return p.get();
                };
                auto options = [&](int sched, bool fuse, bool fuse_db, bool early = false) {
                    EngineOptions eo;
                    eo.verbose = false;
                    eo.vram_slots = pv == 3 ? 6 : c.n_moe * c.n_experts;
                    eo.max_ctx = 64;
                    eo.sched = sched;
                    eo.fuse = fuse;
                    eo.fuse_db = fuse_db;
                    eo.early_flush = early;          // variant 3
                    eo.gap_probe = early;
                    eo.lookahead = la;
                    eo.lookahead_depth = la ? 2 : 1;
                    return eo;
                };
                // reference rows
                std::vector<std::vector<f32>> base;
                {
                    Engine eng(ck, options(0, false, false));
                    std::unique_ptr<DirectProvider> p;
                    std::unique_ptr<Churn> ch;
                    eng.set_provider(make(eng, p, ch));
                    for (size_t t = 0; t < T; t++) { const f32* lg = eng.step((int)ids[t], true); base.emplace_back(lg, lg + c.vocab); }
                    eng.set_provider(nullptr);
                }
                // variant 0: defaults (D + fusions), rows every 4th token and the last through step_cands + fetch_logits
                // variant 1: D unfused, only the last token has logits (the whole sequence is one unsynchronised prompt)
                // variant 2 (CPU-only and churn, lookahead 0): defaults, one router wait of more than 2 s
                // variant 3: as variant 0 with the early flush of the post-expert kernels and the gap probe
                int n_bad = 0, n_rows = 0, n_var = 0;
                u64 fillers = 0;
                std::string detail;
                for (int var = 0; var < 4; var++) {
                    if (var == 2 && (la != 0 || pv == 2)) continue;
                    Engine eng(ck, options(1, var != 1, var != 1, var == 3));
                    std::unique_ptr<DirectProvider> p;
                    std::unique_ptr<Churn> ch;
                    Lag lag(make(eng, p, ch), fn, buf, iters_for(1.5), iters_for(3.0));
                    if (var == 2) { lag.long_tok = 1; lag.long_n = 19; lag.long_it = iters_for(120.0); }     // tokens 1 and 2 have no logits
                    eng.set_provider(&lag);
                    int bad = 0, rows = 0;
                    double longest = 0;
                    for (size_t t = 0; t < T; t++) {
                        const bool want = var == 1 ? t + 1 == T : (t % 4 == 3 || t + 1 == T);
                        Timer ts;
                        const f32* lg = nullptr;
                        if (!want) eng.step((int)ids[t], false);
                        else if (var == 0 || var == 3) { eng.step_cands((int)ids[t], -5.3f); lg = eng.fetch_logits(); }
                        else lg = eng.step((int)ids[t], true);
                        longest = std::max(longest, ts.sec());
                        if (want) {
                            rows++;
                            if (!lg || memcmp(lg, base[t].data(), (size_t)c.vocab * 4) != 0) bad++;
                        }
                    }
                    gpu::sync();
                    eng.set_provider(nullptr);
                    if (var == 2 && longest < 2.0) { bad++; detail += strf(" [the long wait lasted only %.2f s: blocking path not reached]", longest); }
                    detail += strf(" %s: %d of %d rows differ%s", var == 0 ? "D+fuse+db/cands" : var == 1 ? "D/last row only" : var == 2 ? "D+fuse+db/2.3 s wait"
                                                                                                                     : "D+fuse+db+early+probe/cands", bad, rows,
                                   var == 2 ? strf(" (longest step %.2f s)", longest).c_str() : "");
                    n_bad += bad;
                    n_rows += rows;
                    n_var++;
                    fillers += lag.fillers;
                }
                check(n_bad == 0 && n_rows > 0, "%s, lookahead %d, %s: %d lagging runs, %llu filler kernels:%s", model, la,
                      pv == 0 ? "CPU-only" : pv == 2 ? "mixed" : "churn", n_var, (unsigned long long)fillers, detail.c_str());
            }
        }
    }
    gpu::sync();
    gpu::release(buf);
}

static std::string worst_of(CheckResult& res) {
    double wa = 0, wl = 0;
    for (auto& kv : res.fam) { wa = std::max(wa, kv.second.array); wl = std::max(wl, kv.second.l2); }
    return strf("worst array error %.2e, worst l2 error %.2e", wa, wl);
}

static void test_adversarial(const std::string& root, const std::string& py) {
    CheckOptions co;
    co.quiet = true;
    co.tol = 2e-4;
    // ---- (1) the checker must FAIL, at the right block and key, for one wrong constant (EngineOptions::fault)
    {
        printf("checker self-test: one wrong constant in one block (tiny te_a: M- M *E ME M *E M-):\n");
        Checkpoint ck = Checkpoint::open(root + "\\build\\te_a");
        Npz ref(root + "\\build\\te_a.npz");
        struct F { int fault, block; const char* key; const char* what; bool token0; };
        const F faults[] = {{1, 1, "x", "mixer read factors swapped", true},          {1, 4, "x", "mixer read factors swapped", true},
                            {2, 2, "ids", "router bias dropped", false},              {2, 5, "ids", "router bias dropped", false},
                            {3, 3, "xs", "shortcut read with the mixer's factors", true}, {4, 0, "S", "FFN write with the mixer's write/retention", true},
                            {4, 3, "S", "FFN write with the mixer's write/retention", true}, {5, 6, "f", "FFN read with the mixer's read factors", true},
                            {5, 2, "f", "FFN read with the mixer's read factors", true}};
        for (const F& f : faults) {
            EngineOptions eo;
            eo.trace = true;
            eo.verbose = false;
            eo.max_ctx = 64;
            eo.fault = f.fault;
            eo.fault_block = f.block;
            Engine eng(ck, eo);
            DirectOptions d;
            DirectProvider p(ck, d);
            eng.set_provider(&p);
            CheckResult res = check_against(eng, ref, co, stdout);
            const std::string blk = strf("block %d", f.block), key = strf("\"b%d.%s\"", f.block, f.key);
            const bool where = res.first_fail.find(blk) != std::string::npos && res.first_fail.find(key) != std::string::npos &&
                               (!f.token0 || res.first_fail.rfind("token 0,", 0) == 0);
            check(!res.pass && where && (f.fault != 2 || (res.route_mismatch > 0 && res.near_ties == 0)), "fault %d in block %d (%s) -> %s", f.fault, f.block,
                  f.what, res.first_fail.empty() ? "NOT DETECTED" : res.first_fail.substr(0, 92).c_str());
            if (f.fault == 2) {
                // the untraced passes follow routing near-ties: a REAL routing difference must still
                // fail there, and --explained-ties (near-tie = gap within 2x the engine's key error) must not turn a wrong
                // router bias into a "near-tie": the key error is capped (CheckOptions::tie_key_cap)
                CheckResult u = check_logits_untraced(eng, ref, co, false, stdout);
                CheckOptions ce = co;
                ce.explained_ties = true;
                CheckResult re = check_against(eng, ref, ce, stdout), ue = check_logits_untraced(eng, ref, ce, false, stdout);
                check(!u.pass && u.route_mismatch > 0 && u.near_ties == 0 && !re.pass && re.route_mismatch > 0 && re.near_ties == 0 && !ue.pass &&
                          ue.route_mismatch > 0 && ue.near_ties == 0,
                      "fault 2 in block %d: the untraced pass fails on the routing (%d mismatches, %d near-ties); with explained ties: traced %d / %d, "
                      "untraced %d / %d", f.block, u.route_mismatch, u.near_ties, re.route_mismatch, re.near_ties, ue.route_mismatch, ue.near_ties);
            }
        }
        // a non-finite value in the REFERENCE must fail too (a NaN difference compares false with everything)
        std::string bad = root + "\\build\\te_nan.npz";
        std::string code = "import numpy as np; d=dict(np.load(r'" + root + "\\build\\te_a.npz')); d['b1.u']=d['b1.u'].copy(); d['b1.u'][3,5]=np.nan; np.savez(r'" + bad + "', **d)";
        if (system(("\"\"" + py + "\" -c \"" + code + "\"\"").c_str()) != 0) check(false, "python could not write te_nan.npz");
        else {
            Npz nref(bad);
            EngineOptions eo;
            eo.trace = true;
            eo.verbose = false;
            eo.max_ctx = 64;
            Engine eng(ck, eo);
            DirectProvider p(ck, DirectOptions());
            eng.set_provider(&p);
            CheckResult res = check_against(eng, nref, co, stdout);
            check(!res.pass && res.first_fail.rfind("token 3,", 0) == 0 && res.first_fail.find("\"b1.u\"") != std::string::npos,
                  "a NaN planted in the reference (b1.u, token 3) fails the check there: %s", res.first_fail.substr(0, 40).c_str());
        }
    }
    // ---- (2) truncated trunks: the final read after a lone 'M' block (2 blocks) and after a MoE block (4 blocks)
    for (int nb : {2, 4}) {
        std::string dir = root + "\\build\\te_a", npz = root + strf("\\build\\te_mb%d.npz", nb);
        if (run_py(py, "\"" + root + "\\ref\\ncref.py\" \"" + dir + "\" --ids 1,17,300,5,511,0,42,42,7,255,128,64 --max-blocks " + std::to_string(nb) + " --quiet --out \"" + npz + "\"") != 0) {
            check(false, "ncref.py --max-blocks %d failed", nb);
            continue;
        }
        Checkpoint ck = Checkpoint::open(dir);
        Npz ref(npz);
        EngineOptions eo;
        eo.trace = true;
        eo.verbose = false;
        eo.max_ctx = 64;
        eo.max_blocks = nb;
        Engine eng(ck, eo);
        DirectProvider p(ck, DirectOptions());
        eng.set_provider(&p);
        CheckResult res = check_against(eng, ref, co, stdout);
        check(res.pass && res.blocks == nb && res.tokens == 12, "--max-blocks %d (last block %c%c feeds the final read): %s%s", nb, ck.cfg.blocks[(size_t)nb - 1].mixer,
              ck.cfg.blocks[(size_t)nb - 1].ffn ? ck.cfg.blocks[(size_t)nb - 1].ffn : ' ', worst_of(res).c_str(), res.first_fail.empty() ? "" : (" - " + res.first_fail).c_str());
    }
    // ---- (3) sparse attention regime (te_k, idx_topk = 8, 25 tokens): reset / want_logits must not change a single bit
    {
        printf("state handling in the sparse-attention regime (tiny te_k, idx_topk 8):\n");
        Checkpoint ck = Checkpoint::open(root + "\\build\\te_k");
        const ModelConfig& c = ck.cfg;
        Npz ref(root + "\\build\\te_k.npz");
        std::vector<i64> ids = ref.read_int("ids");
        const size_t T = ids.size();
        EngineOptions eo;
        eo.verbose = false;
        eo.vram_slots = 20;
        eo.max_ctx = 32;
        Engine eng(ck, eo);
        DirectOptions d;
        d.rule = GpuRule::EVEN;
        DirectProvider p(ck, d, eng.slab());
        eng.set_provider(&p);
        // warm the slab placement first (it is first-use ordered and survives reset): one pass, results dropped
        for (size_t t = 0; t < T; t++) eng.step((int)ids[t], false);
        eng.reset();
        std::vector<std::vector<f32>> all(T);
        for (size_t t = 0; t < T; t++) { const f32* lg = eng.step((int)ids[t], true); all[t].assign(lg, lg + c.vocab); }
        double err = max_rel(all[T - 1], ref.row_f32("logits", (i64)T - 1));
        check(err <= 2e-4 && eng.pos() == (int)T, "all-logits run: last row agrees with ncref (%.2e)", err);
        // another sequence in between (must leave nothing behind), then: logits only at the end
        eng.reset();
        for (size_t t = 0; t < T; t++) eng.step((int)ids[T - 1 - t], t % 3 == 0);
        eng.reset();
        const f32* lg = nullptr;
        bool nulls = true;
        for (size_t t = 0; t < T; t++) { lg = eng.step((int)ids[t], t + 1 == T); nulls = nulls && (t + 1 == T || lg == nullptr); }
        bool bit = lg != nullptr;
        for (int i = 0; bit && i < c.vocab; i++) bit = lg[i] == all[T - 1][(size_t)i];
        check(bit && nulls, "another sequence, reset(), prefix with want_logits = false: the last logits are bit-identical to the all-logits run");
        // logits on odd tokens only: every returned row is bit-identical
        eng.reset();
        bool rows = true;
        int n_rows = 0;
        for (size_t t = 0; t < T; t++) {
            lg = eng.step((int)ids[t], t % 2 == 1);
            if (lg) { n_rows++; for (int i = 0; rows && i < c.vocab; i++) rows = lg[i] == all[t][(size_t)i]; }
        }
        check(rows && n_rows == (int)(T / 2), "logits requested on every other token: all %d returned rows bit-identical to the all-logits run", n_rows);
        // a prefix twice (truncate by reset): the second sequence after reset reproduces the first one bit for bit
        eng.reset();
        bool rep = true;
        for (size_t t = 0; t < T; t++) { lg = eng.step((int)ids[t], true); for (int i = 0; rep && i < c.vocab; i++) rep = lg[i] == all[t][(size_t)i]; }
        check(rep, "second full sequence after reset(): all %zu rows bit-identical", T);
    }
    // ---- (4) the GPU subset changes between runs and inside a run (slots recycled while the engine runs)
    {
        printf("expert split changing all the time (Churn provider, 6 recycled slab slots):\n");
        for (const char* name : {"te_a", "te_k"}) {
            Checkpoint ck = Checkpoint::open(root + "\\build\\" + name);
            Npz ref(root + "\\build\\" + name + ".npz");
            EngineOptions eo;
            eo.trace = true;
            eo.verbose = false;
            eo.vram_slots = 6;
            eo.max_ctx = 64;
            Engine eng(ck, eo);
            std::vector<f32> first;
            for (u64 seed : {1, 2, 3}) {
                Churn ch(ck, eng.slab(), seed);
                eng.set_provider(&ch);
                eng.reset_stats();
                CheckResult res = check_against(eng, ref, co, stdout);
                const std::vector<f32>& lg = eng.trace().f.at("logits");
                double dev = first.empty() ? 0.0 : max_rel(lg, first);
                if (first.empty()) first = lg;
                check(res.pass && res.near_ties == 0 && ch.n_gpu > 0 && ch.n_cpu > 0 && ch.evictions > 0 && eng.stats().gpu_pairs == ch.n_gpu && dev <= 2e-5,
                      "%s seed %llu: %llu GPU / %llu CPU pairs, %llu slot evictions: %s; last logits vs seed 1: %.1e%s", name, (unsigned long long)seed,
                      (unsigned long long)ch.n_gpu, (unsigned long long)ch.n_cpu, (unsigned long long)ch.evictions, worst_of(res).c_str(), dev,
                      res.first_fail.empty() ? "" : (" - " + res.first_fail).c_str());
                eng.set_provider(nullptr);
            }
        }
    }
    // ---- (5) long sequences: 330 tokens + 8 generated against ncref (state drift of the GDP cores, cache growth,
    //          dense -> sparse transition at 64 tokens with saturating FP8 scales; sparse from token 9 on)
    {
        printf("long sequences (330 prompt tokens + 8 generated, every intermediate of every token):\n");
        Rng rng(77);
        std::string ids;
        for (int i = 0; i < 330; i++) ids += strf(i ? ",%d" : "%d", (int)(rng.next() % 512));
        struct V { const char* name; const char* tiny_args; };
        for (const V& v : {V{"te_l1", "--seed 41 --topk 64 --sat"}, V{"te_l2", "--seed 42 --topk 8"}, V{"te_l3", "--seed 43"}}) {
            std::string dir = root + "\\build\\" + v.name, npz = dir + ".npz";
            if (run_py(py, "\"" + root + "\\ref\\make_tiny.py\" \"" + dir + "\" " + v.tiny_args + " > NUL") != 0 ||
                run_py(py, "\"" + root + "\\ref\\ncref.py\" \"" + dir + "\" --ids " + ids + " --gen 8 --quiet --out \"" + npz + "\"") != 0) {
                check(false, "%s: make_tiny.py / ncref.py failed", v.name);
                continue;
            }
            Checkpoint ck = Checkpoint::open(dir);
            Npz ref(npz);
            EngineOptions eo;
            eo.trace = true;
            eo.verbose = false;
            eo.vram_slots = 6;
            eo.max_ctx = 400;
            Engine eng(ck, eo);
            Churn ch(ck, eng.slab(), 9);
            eng.set_provider(&ch);
            CheckResult res = check_against(eng, ref, co, stdout);
            // the same 337 tokens in normal (untraced) mode: every logits row, then prefill without logits + the last row
            CheckResult u1 = check_logits_untraced(eng, ref, co, false, stdout), u2 = check_logits_untraced(eng, ref, co, true, stdout);
            check(u1.pass && u2.pass && u1.argmax_agree == 337 && u2.argmax_agree == 1 && eng.options().trace, "%s: untraced passes agree with ncref too", v.name);
            check(res.pass && res.tokens == 337 && res.near_ties == 0 && res.argmax_agree == res.tokens && res.last_top5_same && res.sel_mismatch == 0,
                  "%s (%s): %d tokens, %s, final logits max |diff| %.1e%s%s", v.name, v.tiny_args, res.tokens, worst_of(res).c_str(), res.logits_abs,
                  res.fam.count("sel") ? strf(", %ld sparse selections (%d differ)", res.fam["sel"].arrays, res.sel_mismatch).c_str() : "",
                  res.first_fail.empty() ? "" : (" - " + res.first_fail).c_str());
            eng.set_provider(nullptr);
        }
    }
}

// ------------------------------------------------------------------------------------------------ routing lookahead
// Wraps a provider and records what the engine predicts (prefetch) and what it then really routes (begin).
struct Spy : ExpertProvider {
    ExpertProvider* in;
    int n_exp, P[2];
    std::map<int, std::vector<std::vector<int>>> pred;      // per MoE ordinal: predictions since its last begin(), in call order
    u64 calls = 0, routed[2] = {0, 0}, hit[2] = {0, 0}, begins = 0;
    bool valid = true;
    bool pause_odd = false;                                 // wants_prefetch() == false in every second token
    u64 token = 0, asked = 0;
    bool wants_prefetch() const override { const_cast<Spy*>(this)->asked++; return !pause_odd || token % 2 == 0; }
    Spy(ExpertProvider* p, int ne, int p1, int p2) : in(p), n_exp(ne) { P[0] = p1; P[1] = p2; }
    void begin(int ord, const int* ids, const f32* w, int k, std::vector<int>& gs, std::vector<f32>& gw) override {
        begins++;
        std::vector<std::vector<int>>& pr = pred[ord];
        // at block b the engine predicts b+1 first, then b+2: for a target, the two-blocks-ahead prediction arrives first
        valid &= pr.size() <= 2;
        for (size_t j = 0; j < pr.size(); j++) {
            const int d = (int)(pr.size() - 1 - j);
            valid &= (int)pr[j].size() == P[d];
            routed[d] += (u64)k;
            for (int i = 0; i < k; i++) hit[d] += std::find(pr[j].begin(), pr[j].end(), ids[i]) != pr[j].end();
        }
        pr.clear();
        in->begin(ord, ids, w, k, gs, gw);
    }
    void finish(const f32* r, f32* z) override { in->finish(r, z); }
    bool has_cpu_work() const override { return in->has_cpu_work(); }
    void end_token() override { in->end_token(); for (auto& kv : pred) valid &= kv.second.empty(); token++; }      // nothing predicted across tokens
    void prefetch(int ord, const int* ids, int n) override {
        calls++;
        valid &= !pause_odd || token % 2 == 0;              // never called in a token the provider declined
        std::vector<int> v(ids, ids + n);
        for (int i = 0; i < n; i++) {
            valid &= ids[i] >= 0 && ids[i] < n_exp;
            for (int j = 0; j < i; j++) valid &= ids[j] != ids[i];
        }
        pred[ord].push_back(v);
    }
};

static void test_lookahead(const std::string& root) {
    printf("routing lookahead (tiny checkpoint te_a: M- M *E ME M *E M-, MoE blocks 2, 3, 5):\n");
    Checkpoint ck = Checkpoint::open(root + "\\build\\te_a");
    const ModelConfig& c = ck.cfg;
    Npz ref(root + "\\build\\te_a.npz");
    std::vector<i64> ids = ref.read_int("ids");
    const size_t T = ids.size();
    DirectOptions d;                                  // CPU only: deterministic to the bit
    bool pause_odd = false;
    auto run = [&](int p1, int depth, int p2, std::vector<std::vector<f32>>& rows, Spy** spy_out, EngineStats* st_out) {
        EngineOptions eo;
        eo.verbose = false;
        eo.max_ctx = 40;
        eo.lookahead = p1;
        eo.lookahead_depth = depth;
        eo.lookahead2 = p2;
        Engine eng(ck, eo);
        DirectProvider p(ck, d);
        Spy* spy = new Spy(&p, c.n_experts, p1, p2 < 0 ? p1 : p2);
        spy->pause_odd = pause_odd;
        eng.set_provider(spy);
        rows.clear();
        for (size_t t = 0; t < T; t++) {
            const f32* lg = eng.step((int)ids[t], true);
            rows.emplace_back(lg, lg + c.vocab);
        }
        *st_out = eng.stats();
        eng.set_provider(nullptr);
        *spy_out = spy;
    };
    std::vector<std::vector<f32>> r0, r1, r2;
    Spy *s0, *s1, *s2;
    EngineStats e0, e1, e2;
    run(0, 1, -1, r0, &s0, &e0);
    run(5, 1, -1, r1, &s1, &e1);
    run(6, 2, 3, r2, &s2, &e2);
    check(s0->calls == 0 && e0.la[0].empty() && e0.la_ids == 0 && e0.sec[PH_LOOKAHEAD] == 0.0, "lookahead off: no prefetch call, no counters, no lookahead time");
    bool bit1 = r1.size() == r0.size(), bit2 = r2.size() == r0.size();
    for (size_t t = 0; t < r0.size(); t++) {
        bit1 = bit1 && memcmp(r1[t].data(), r0[t].data(), r0[t].size() * sizeof(f32)) == 0;
        bit2 = bit2 && memcmp(r2[t].data(), r0[t].data(), r0[t].size() * sizeof(f32)) == 0;
    }
    check(bit1 && bit2, "logits of all %zu tokens bit-identical with lookahead off, P = 5 depth 1, and P = 6 / 3 depth 2", T);
    // call pattern: depth 1: blocks 2 -> 3 and 3 -> 5 (2 calls per token); depth 2 adds 2 -> 5
    auto sum = [](const std::vector<LookStats>& v, u64* n, u64* h) { *n = *h = 0; for (const LookStats& x : v) { *n += x.n; *h += x.hit_p; } };
    u64 n, h;
    sum(e1.la[0], &n, &h);
    check(s1->valid && s1->calls == 2 * T && e1.la_ids == 2 * T * 5 && n == s1->routed[0] && h == s1->hit[0] && n == 2 * T * (u64)c.top_k &&
              e1.la_dist[0][3] == 1 && e1.la_dist[0][5] == 2 && e1.la[0][2].n == 0,
          "depth 1: %llu prefetch calls (2 per token), recall counters equal an independent count: %llu of %llu routed ids were predicted (top-5 of %d)",
          (unsigned long long)s1->calls, (unsigned long long)h, (unsigned long long)n, c.n_experts);
    check(h * (u64)c.n_experts > n * 5, "depth 1: the prediction beats chance: %.0f%% of the routed experts were among the predicted top-5 of %d (chance %.0f%%)",
          n ? 100.0 * (double)h / (double)n : 0.0, c.n_experts, 500.0 / c.n_experts);
    u64 n2, h2;
    sum(e2.la[0], &n, &h);
    sum(e2.la[1], &n2, &h2);
    check(s2->valid && s2->calls == 3 * T && e2.la_ids == T * (6 + 6 + 3) && n == s2->routed[0] && h == s2->hit[0] && n2 == s2->routed[1] && h2 == s2->hit[1] &&
              n2 == T * (u64)c.top_k && e2.la_dist[1][5] == 3,
          "depth 2: %llu prefetch calls (3 per token); counters equal the independent count: 1 ahead %llu / %llu (top-6), 2 ahead %llu / %llu (top-3)",
          (unsigned long long)s2->calls, (unsigned long long)h, (unsigned long long)n, (unsigned long long)h2, (unsigned long long)n2);
    print_lookahead(stdout, e2);
    // the provider pauses the lookahead in every second token (ExpertProvider::wants_prefetch): asked once per token,
    // no prefetch call and no counter in a paused token, and still the same logits
    {
        std::vector<std::vector<f32>> r3;
        Spy* s3;
        EngineStats e3;
        pause_odd = true;
        run(5, 1, -1, r3, &s3, &e3);
        pause_odd = false;
        bool bit3 = r3.size() == r0.size();
        for (size_t t = 0; t < r0.size() && bit3; t++) bit3 = memcmp(r3[t].data(), r0[t].data(), r0[t].size() * sizeof(f32)) == 0;
        const u64 on = (T + 1) / 2;
        sum(e3.la[0], &n, &h);
        check(bit3 && s3->valid && s3->asked == T && s3->calls == 2 * on && e3.la_tokens == on && e3.la_ids == 2 * on * 5 && n == 2 * on * (u64)c.top_k &&
                  n == s3->routed[0] && h == s3->hit[0] && e1.la_tokens == T && e0.la_tokens == 0,
              "lookahead paused by the provider in every second token: asked %llu times, %llu prefetch calls in %llu running tokens, logits bit-identical",
              (unsigned long long)s3->asked, (unsigned long long)s3->calls, (unsigned long long)e3.la_tokens);
        delete s3;
    }
    delete s0; delete s1; delete s2;
    // the full check against ncref with the lookahead on (trace mode, mixed GPU / CPU experts)
    {
        EngineOptions eo;
        eo.trace = true;
        eo.verbose = false;
        eo.vram_slots = 20;
        eo.max_ctx = 40;
        eo.lookahead = 6;
        eo.lookahead_depth = 2;
        Engine eng(ck, eo);
        DirectOptions dm;
        dm.rule = GpuRule::EVEN;
        DirectProvider p(ck, dm, eng.slab());
        eng.set_provider(&p);
        CheckOptions co;
        co.quiet = true;
        CheckResult res = check_against(eng, ref, co, stdout);
        check(res.pass && res.near_ties == 0, "check against ncref with lookahead 6, depth 2 (every intermediate): %s", res.pass ? "pass" : res.first_fail.c_str());
        eng.set_provider(nullptr);
    }
}

// ------------------------------------------------------------------------------------------------ attention caches
// A provider that puts every expert it can into the engine's slab (uploaded on first use, never moved) and evaluates
// the rest on the CPU; vacate(keep) forgets the slots >= keep (what Tiers::shrink_vram does for the tier manager).
struct SlotProv : ExpertProvider {
    Checkpoint ck;
    gpu::ExpertSlab* slab;
    DirectProvider cpu;
    int n_experts, n_slots;
    std::vector<int> owner;                          // slot -> global id (-1 free)
    std::map<int, int> slot_of;                      // global id -> slot
    std::vector<std::vector<ExpertLoc>> locs;
    std::vector<u8> rec;
    std::vector<int> c_ids;
    std::vector<f32> c_w;
    u64 n_gpu = 0, n_cpu = 0, vacated = 0, max_slot_used = 0;
    SlotProv(const Checkpoint& c, gpu::ExpertSlab* s)
        : ck(c), slab(s), cpu(c, DirectOptions()), n_experts(c.cfg.n_experts), n_slots(gpu::slab_slots(s)), owner((size_t)n_slots, -1),
          locs((size_t)c.cfg.n_moe + 1), rec(expert_bytes(c.cfg)) {}
    void begin(int ord, const int* ids, const f32* w, int k, std::vector<int>& gs, std::vector<f32>& gw) override {
        gs.clear(); gw.clear(); c_ids.clear(); c_w.clear();
        if (locs[(size_t)ord].empty()) locs[(size_t)ord] = expert_locs(ck, ord);
        for (int i = 0; i < k; i++) {
            const int g = ord * n_experts + ids[i];
            int slot = -1;
            auto it = slot_of.find(g);
            if (it != slot_of.end()) slot = it->second;
            else for (int s = 0; s < n_slots && slot < 0; s++)
                if (owner[(size_t)s] < 0) {
                    const ExpertLoc& l = locs[(size_t)ord][(size_t)ids[i]];
                    ck.read_bytes(l.shard, l.offset, rec.size(), rec.data());
                    gpu::slab_upload(slab, s, rec.data());
                    owner[(size_t)s] = g;
                    slot_of[g] = s;
                    slot = s;
                }
            if (slot >= 0) { gs.push_back(slot); gw.push_back(w[i]); n_gpu++; max_slot_used = std::max<u64>(max_slot_used, (u64)slot); }
            else { c_ids.push_back(ids[i]); c_w.push_back(w[i]); n_cpu++; }
        }
        if (!c_ids.empty()) { std::vector<int> g2; std::vector<f32> w2; cpu.begin(ord, c_ids.data(), c_w.data(), (int)c_ids.size(), g2, w2); }
    }
    void finish(const f32* r, f32* z) override { cpu.finish(r, z); }
    bool has_cpu_work() const override { return cpu.has_cpu_work(); }
    int vacate(int keep) {
        int n = 0;
        for (int s = keep; s < n_slots; s++)
            if (owner[(size_t)s] >= 0) { slot_of.erase(owner[(size_t)s]); n++; }
        owner.resize((size_t)std::min(keep, n_slots));
        n_slots = std::min(keep, n_slots);
        vacated += (u64)n;
        max_slot_used = 0;
        return n;
    }
};

// simulated VRAM pressure for the attention module's "does the growth step fit" test (gpu::attn_dbg_set_mem_free):
// free = (slab bytes released so far) * SCALE - (cache bytes committed beyond the start)
struct FakeFree { const Engine* eng = nullptr; size_t slab0 = 0, kv0 = 0; double scale = 4096; };
static size_t fake_free(void* u) {
    FakeFree* f = (FakeFree*)u;
    const double rel = (double)(f->slab0 - gpu::slab_bytes(f->eng ? const_cast<Engine*>(f->eng)->slab() : nullptr)) * f->scale;
    const double used = (double)f->eng->kv_bytes_committed() - (double)f->kv0;
    return rel > used ? (size_t)(rel - used) : 0;
}

static void test_kv(const std::string& root, const std::string& py) {
    printf("attention caches: FP8 modes, progressive reservation, VRAM hand-over (tiny checkpoint te_k, --topk 8):\n");
    const std::string dir = root + "\\build\\te_k";
    Checkpoint ck = Checkpoint::open(dir);
    const ModelConfig& c = ck.cfg;
    // (1) every cache mode against ncref.py in the same mode (dumps made here), progressive and allocated in full
    const std::string ids = "1,17,300,5,511,0,42,42,7,255,128,64,32,16,8,4,2,400,333,222,9,99,199,299,399,499,3,33,333,13";
    struct M { const char* kv; const char* iq; };
    for (M m : {M{"fp32", "fp32"}, M{"fp8", "fp32"}, M{"fp8", "fp8"}}) {
        const std::string npz = root + strf("\\build\\te_k_%s_%s.npz", m.kv, m.iq);
        if (run_py(py, "\"" + root + "\\ref\\ncref.py\" \"" + dir + "\" --ids " + ids + " --gen 4 --quiet --kv " + m.kv + " --iq " + m.iq + " --out \"" + npz + "\"") != 0) {
            check(false, "ncref.py --kv %s --iq %s failed", m.kv, m.iq);
            continue;
        }
        Npz ref(npz);
        for (bool grow : {true, false}) {
            EngineOptions eo;
            eo.trace = true;
            eo.verbose = false;
            eo.max_ctx = grow ? 262144 : 64;
            eo.kv_fp8 = !strcmp(m.kv, "fp8");
            eo.iq_fp8 = !strcmp(m.iq, "fp8");
            eo.kv_grow = grow;
            eo.vram_slots = c.n_moe * c.n_experts;
            Engine eng(ck, eo);
            DirectOptions d;
            d.rule = GpuRule::EVEN;
            DirectProvider p(ck, d, eng.slab());
            eng.set_provider(&p);
            CheckOptions co;
            co.quiet = true;
            co.tol = 2e-4;
            CheckResult res = check_against(eng, ref, co, stdout);
            CheckResult u = check_logits_untraced(eng, ref, co, true, stdout);
            check(res.pass && u.pass && res.route_mismatch == 0 && res.near_ties == 0 && res.sel_mismatch == 0 && res.fam.count("sel") &&
                      eng.kv_progressive() == grow && eng.kv_bytes_per_token() == (size_t)(eo.kv_fp8 ? 2 * (2 * 32 + 4 + 36) : 2 * 3 * 32 * 4),
                  "--kv %s --iq %s, %s: %d tokens, %ld sparse selections all identical, final logits %.2e, %zu bytes per token, %.1f MB committed%s", m.kv, m.iq,
                  grow ? "progressive" : "in full", res.tokens, res.fam["sel"].arrays, res.fam["final_logits"].array, eng.kv_bytes_per_token(),
                  eng.kv_bytes_committed() / 1048576.0, res.first_fail.empty() ? "" : (" — " + res.first_fail).c_str());
            eng.set_provider(nullptr);
        }
    }
    // (2) growth across chunk boundaries: progressive caches give the same logits, bit for bit, as caches allocated in
    // full, over a sequence that crosses several 2 MB chunks of every cache array (fp32: K / V / IK rows of 128 bytes =
    // 16,384 tokens per chunk; FP8: K/V rows of 68 bytes = 30,840 tokens per chunk). GPU-only experts (deterministic).
    for (bool fp8 : {false, true}) {
        const int T = fp8 ? 64000 : 50000;
        std::vector<std::vector<f32>> rows[2];
        size_t committed[2] = {0, 0}, chunks0 = 0;
        double sec = 0;
        for (int grow = 0; grow < 2; grow++) {
            EngineOptions eo;
            eo.verbose = false;
            eo.max_ctx = T;
            eo.kv_fp8 = fp8;
            eo.iq_fp8 = fp8;
            eo.kv_grow = grow != 0;
            eo.vram_slots = c.n_moe * c.n_experts;
            Engine eng(ck, eo);
            DirectOptions d;
            d.rule = GpuRule::ALL;
            DirectProvider p(ck, d, eng.slab());
            eng.set_provider(&p);
            if (grow) chunks0 = eng.kv_bytes_committed();
            Rng rng(99);
            Timer tm;
            for (int t = 0; t < T; t++) {
                const bool want = t % 997 == 0 || t == T - 1;
                const f32* lg = eng.step((int)(rng.next() % (u64)c.vocab), want);
                if (want) rows[grow].emplace_back(lg, lg + c.vocab);
            }
            if (grow) sec = tm.sec();
            committed[grow] = eng.kv_bytes_committed();
            eng.set_provider(nullptr);
        }
        bool bit = rows[0].size() == rows[1].size();
        for (size_t i = 0; bit && i < rows[0].size(); i++) bit = memcmp(rows[0][i].data(), rows[1][i].data(), rows[0][i].size() * sizeof(f32)) == 0;
        const size_t per_tok = fp8 ? 2 * (68 + 36) : 2 * 3 * 128;
        check(bit && committed[1] > chunks0 && committed[1] < committed[0] + (size_t)12 * 2097152 && committed[1] >= (size_t)T * per_tok,
              "%s caches, %d tokens: progressive == allocated in full, bit for bit (%zu logit rows); committed %.1f MB (start %.1f MB, in full %.1f MB); %.1f s",
              fp8 ? "FP8" : "fp32", T, rows[0].size(), committed[1] / 1048576.0, chunks0 / 1048576.0, committed[0] / 1048576.0, sec);
    }
    // (3) VRAM hand-over under simulated pressure: every growth step of kv_reserve (applied by reset()) finds no free
    // VRAM until the slab has released enough chunks; the provider vacates them first. The check against ncref.py after
    // the hand-over must still pass, no slot >= the new slab size may be used, and the hand-over must not repeat.
    {
        const std::string npz = root + "\\build\\te_k_fp32_fp32.npz";
        Npz ref(npz);
        EngineOptions eo;
        eo.trace = true;
        eo.verbose = false;
        eo.max_ctx = 262144;
        eo.kv_grow = true;
        eo.kv_reserve = 200000;                      // 2 x 200,000 x 384 bytes = 147 MB of caches to commit
        eo.vram_slots = 24;
        eo.slab_chunk_slots = 4;
        eo.handover_bytes = 1;                       // one chunk per hand-over (only what the simulation asks for)
        eo.vram_headroom = 0;
        Engine eng(ck, eo);
        SlotProv sp(ck, eng.slab());
        eng.set_provider(&sp);
        eng.set_vram_vacate([&](int keep) { return sp.vacate(keep); });
        FakeFree ff;
        ff.eng = &eng;
        ff.slab0 = gpu::slab_bytes(eng.slab());
        ff.kv0 = eng.kv_bytes_committed();
        // a chunk of 4 tiny records (4 x 2304 bytes) counts as 4096 times its size: 37.7 MB of "free VRAM" per chunk
        gpu::attn_dbg_set_mem_free(fake_free, &ff);
        for (int t = 0; t < 12; t++) eng.step(1 + 37 * t % 500, false);      // fill the slab (no growth yet: no hand-over)
        const bool none_yet = eng.kv_stats().handovers == 0 && sp.n_gpu > 0;
        CheckOptions co;
        co.quiet = true;
        co.tol = 2e-4;
        CheckResult r1 = check_against(eng, ref, co, stdout);        // reset() inside: the reservation + hand-overs
        const KvStats k1 = eng.kv_stats();
        const int slots1 = eng.slab_slots();
        const u64 vac1 = sp.vacated;
        CheckResult r2 = check_against(eng, ref, co, stdout);        // again: the caches were released by reset() and re-committed
        const KvStats k2 = eng.kv_stats();
        gpu::attn_dbg_set_mem_free(nullptr, nullptr);
        check(none_yet && r1.pass && r2.pass && k1.handovers >= 3 && k1.refused == 0 && slots1 == 24 - 4 * k1.handovers && (int)sp.max_slot_used < slots1 &&
                  vac1 > 0 && k2.handovers == k1.handovers && eng.kv_capacity() >= 200000 && sp.n_gpu > 0,
              "simulated full VRAM: %d hand-overs (slab 24 -> %d slots, %llu experts vacated, %.1f KB released), then the check passes (%d tokens, final "
              "logits %.2e) and a second reset() needs no hand-over%s", k1.handovers, slots1, (unsigned long long)vac1, k1.bytes / 1024.0, r1.tokens,
              r1.fam["final_logits"].array, r1.first_fail.empty() ? "" : (" — " + r1.first_fail).c_str());
        eng.set_provider(nullptr);
    }
    // (3) other programs hold the VRAM: the experts go, then can_hold says no and nothing has changed; when there is room again the
    // sequence goes on as that of an engine that never met a shortage
    {
        EngineOptions eo;
        eo.verbose = false;
        eo.max_ctx = 262144;
        eo.kv_grow = true;
        eo.vram_slots = 8;
        eo.slab_chunk_slots = 4;
        eo.handover_bytes = 1;
        eo.vram_headroom = 0;
        Engine a(ck, eo), b(ck, eo);
        SlotProv pa(ck, a.slab()), pb(ck, b.slab());
        a.set_provider(&pa);
        b.set_provider(&pb);
        b.set_vram_vacate([&](int keep) { return pb.vacate(keep); });
        std::vector<f32> la, lb;
        double tol = 0, worst = 0;
        auto same = [&](int t) {
            const f32* x = a.step(1 + 37 * t % 500, true);
            la.assign(x, x + c.vocab);
            const f32* y = b.step(1 + 37 * t % 500, true);
            lb.assign(y, y + c.vocab);
            double d = 0;
            for (size_t i = 0; i < la.size(); i++) d = std::max(d, (double)std::fabs(la[i] - lb[i]));
            worst = std::max(worst, d);
            return d <= tol;
        };
        bool ok = true;
        for (int t = 0; t < 12; t++) ok &= same(t);
        tol = 2e-4;                          // b's experts leave the VRAM: this provider rounds differently on the two sides
        gpu::attn_dbg_set_mem_free([](void*) -> size_t { return 0; }, nullptr);      // (b owns the hook: the engine made last)
        std::string why;
        const int cap = b.kv_capacity();
        const size_t kv = b.kv_bytes_committed();
        ok &= b.can_hold(cap, &why) && why.empty();                                   // nothing to commit: no question
        const bool refused = !b.can_hold(cap + 1, &why) && !why.empty() && b.pos() == 12 && b.kv_bytes_committed() == kv && b.kv_stats().handovers > 0;
        gpu::attn_dbg_set_mem_free(nullptr, nullptr);
        const bool again = b.can_hold(cap + 1, &why) && b.kv_capacity() > cap;
        for (int t = 12; t < 20; t++) ok &= same(t);
        check(ok && refused && again, "no VRAM for a longer context: refused without a stop %d (%s), given when there is room %d, same logits throughout %d (%.1e)", (int)refused,
              why.c_str(), (int)again, (int)ok, worst);
        a.set_provider(nullptr);
        b.set_provider(nullptr);
    }
}

static void test_wrong_model(const std::string& root) {
    // The dump of ANOTHER checkpoint must be rejected at the very first array.
    Checkpoint ck = Checkpoint::open(root + "\\build\\te_a");
    Npz other(root + "\\build\\te_s.npz");
    EngineOptions eo;
    eo.trace = true;
    eo.verbose = false;
    Engine eng(ck, eo);
    DirectOptions d;
    DirectProvider p(ck, d);
    eng.set_provider(&p);
    CheckOptions co;
    co.quiet = true;
    CheckResult res = check_against(eng, other, co, stdout);
    check(!res.pass && res.first_fail.find("token 0, block 0") != std::string::npos && res.first_fail.find("\"b0.x\"") != std::string::npos,
          "the dump of a different checkpoint fails at token 0, block 0, b0.x");
}

// ------------------------------------------------------------------------------------------------ rank order
// With EngineOptions::rank_sum (default on) and a provider of the rank-order interface, the logits must be BIT-IDENTICAL
// whatever the placement: every position of every block on the CPU, on the GPU, split by the even rule, or split by a
// seeded coin flip with a small churning slab (slots overwritten while the engine runs, several seeds), in both schedules,
// with the fusions on and off, lookahead off / depth 2. Also against ncref.py (tolerance, the canonical arithmetic is
// another fp32 rounding of the same model) and against the replay of a recorded pass.
struct RankChurn : ExpertProvider {
    Checkpoint ck;
    gpu::ExpertSlab* slab;
    Rng rng;
    int n_experts, L, F, stamp = 0;
    f32 clamp;
    std::vector<int> slot_gid, slot_stamp;
    std::vector<std::vector<ExpertLoc>> locs;
    std::vector<u8> rec;
    struct P { int gid, rank; };
    std::vector<P> pend;
    u64 n_gpu = 0, n_cpu = 0, uploads = 0;
    RankChurn(const Checkpoint& ck_, gpu::ExpertSlab* slab_, u64 seed)
        : ck(ck_), slab(slab_), rng(seed), n_experts(ck_.cfg.n_experts), L(ck_.cfg.latent), F(ck_.cfg.exp_hidden), clamp(ck_.cfg.act_clamp),
          slot_gid((size_t)gpu::slab_slots(slab_), -1), slot_stamp((size_t)gpu::slab_slots(slab_), 0), locs((size_t)ck_.cfg.n_moe + 1),
          rec(expert_bytes(ck_.cfg)) {}
    void read(int gid, std::vector<u8>& dst) {
        const int ord = gid / n_experts;
        if (locs[(size_t)ord].empty()) locs[(size_t)ord] = expert_locs(ck, ord);
        const ExpertLoc& l = locs[(size_t)ord][(size_t)(gid % n_experts)];
        dst.resize(expert_bytes(ck.cfg));
        ck.read_bytes(l.shard, l.offset, dst.size(), dst.data());
    }
    // not true (it uploads in begin_ranked): most lists of EngineOptions::expert_tail then come too late, which is what test_bell wants
    bool begin_no_wait() const override { return true; }
    void begin(int, const int*, const f32*, int, std::vector<int>&, std::vector<f32>&) override { die("RankChurn: ranked only"); }
    void finish(const f32*, f32*) override { die("RankChurn: ranked only"); }
    bool ranked() const override { return true; }
    void begin_ranked(int ord, const int* ids, int k, std::vector<int>& gs, std::vector<int>& gr) override {
        gs.clear();
        gr.clear();
        pend.clear();
        stamp++;
        for (int i = 0; i < k; i++) {
            const int gid = ord * n_experts + ids[i];
            int slot = -1;
            if (rng.next() & 1) {
                for (size_t j = 0; j < slot_gid.size(); j++) if (slot_gid[j] == gid) slot = (int)j;
                if (slot < 0) {
                    for (size_t j = 0; j < slot_gid.size(); j++)
                        if (slot_stamp[j] != stamp && (slot < 0 || slot_stamp[j] < slot_stamp[(size_t)slot])) slot = (int)j;
                    if (slot >= 0) {
                        read(gid, rec);
                        gpu::slab_upload(slab, slot, rec.data());
                        slot_gid[(size_t)slot] = gid;
                        uploads++;
                    }
                }
            }
            if (slot >= 0) { slot_stamp[(size_t)slot] = stamp; gs.push_back(slot); gr.push_back(i); n_gpu++; }
            else { pend.push_back({gid, i}); n_cpu++; }
        }
    }
    void finish_y(const f32* r, f32* y) override {
        std::vector<u8> b;
        for (const P& p : pend) { read(p.gid, b); canon::eval_canonical(b.data(), L, F, clamp, r, y + (size_t)p.rank * L); }
        pend.clear();
    }
    bool has_cpu_work() const override { return !pend.empty(); }
};

static void test_rank_order(const std::string& root) {
    printf("rank-order routed sum: bit-identical logits whatever the placement:\n");
    for (const char* model : {"te_a", "te_k"}) {
        Checkpoint ck = Checkpoint::open(root + "\\build\\" + model);
        const ModelConfig& c = ck.cfg;
        Npz ref(root + "\\build\\" + model + ".npz");
        std::vector<i64> ids = ref.read_int("ids");
        std::vector<std::vector<f32>> base;
        int n_bad = 0, n_cfg = 0;
        std::string detail;
        u64 gpu_tot = 0, cpu_tot = 0;
        double ref_err = 0;
        for (int sched : {1, 0})
            for (int fz : {1, 0})
                for (int la : {0, 4})
                    for (int pv = 0; pv < 6; pv++) {     // 0 CPU, 1 GPU, 2 even, 3..5 churn with seeds
                        if ((sched == 0 || fz == 0 || la) && pv > 3) continue;
                        EngineOptions eo;
                        eo.verbose = false;
                        eo.vram_slots = pv >= 3 ? 5 : c.n_moe * c.n_experts;
                        eo.max_ctx = 64;
                        eo.sched = sched;
                        eo.fuse = fz;
                        eo.fuse_db = fz;
                        eo.lookahead = la;
                        eo.lookahead_depth = la ? 2 : 1;
                        eo.graphs = pv & 1;
                        Engine eng(ck, eo);
                        std::unique_ptr<DirectProvider> p;
                        std::unique_ptr<RankChurn> ch;
                        if (pv >= 3) { ch.reset(new RankChurn(ck, eng.slab(), 100 + pv)); eng.set_provider(ch.get()); }
                        else {
                            DirectOptions d;
                            d.rule = pv == 0 ? GpuRule::NONE : pv == 1 ? GpuRule::ALL : GpuRule::EVEN;
                            d.threads = 1 + pv;
                            p.reset(new DirectProvider(ck, d, eng.slab()));
                            eng.set_provider(p.get());
                        }
                        std::vector<std::vector<f32>> rows;
                        for (size_t t = 0; t < ids.size(); t++) {
                            const f32* lg = eng.step((int)ids[t], true);
                            rows.emplace_back(lg, lg + c.vocab);
                        }
                        const EngineStats& st = eng.stats();
                        gpu_tot += st.gpu_pairs;
                        cpu_tot += st.cpu_pairs;
                        const bool all_ranked = st.ranked_blocks == st.moe_blocks;
                        if (n_cfg == 0) {
                            base = rows;
                            for (size_t t = 0; t < rows.size(); t++) ref_err = std::max(ref_err, max_rel(rows[t], ref.row_f32("logits", (i64)t)));
                        } else {
                            bool same = rows.size() == base.size();
                            for (size_t t = 0; same && t < rows.size(); t++) same = memcmp(rows[t].data(), base[t].data(), rows[t].size() * 4) == 0;
                            if (!same || !all_ranked) { n_bad++; detail += strf(" [%s s%d f%d la%d pv%d]", same ? "not ranked" : "DIFF", sched, fz, la, pv); }
                        }
                        n_cfg++;
                        eng.set_provider(nullptr);
                    }
        check(n_bad == 0 && ref_err <= 2e-4, "%s: %d configurations (schedules x fusions x lookahead x CPU / GPU / even / 3 churning splits): logits of %zu tokens "
              "bit-identical (%llu GPU / %llu CPU pairs in total); logits vs ncref.py %.2e%s", model, n_cfg, ids.size(), (unsigned long long)gpu_tot,
              (unsigned long long)cpu_tot, ref_err, detail.c_str());
        // replay of a recorded ranked pass
        {
            EngineOptions eo;
            eo.verbose = false;
            eo.vram_slots = c.n_moe * c.n_experts;
            eo.max_ctx = 64;
            Engine eng(ck, eo);
            DirectOptions d;                       // a static placement: the replay reuses the recorded slots
            d.rule = GpuRule::EVEN;
            DirectProvider ch(ck, d, eng.slab());
            ReplayProvider rp(&ch, c.top_k, c.latent);
            eng.set_provider(&rp);
            rp.start_record();
            std::vector<std::vector<f32>> a, b;
            for (size_t t = 0; t < ids.size(); t++) { const f32* lg = eng.step((int)ids[t], true); a.emplace_back(lg, lg + c.vocab); }
            eng.reset();
            rp.start_replay();
            for (size_t t = 0; t < ids.size(); t++) { const f32* lg = eng.step((int)ids[t], true); b.emplace_back(lg, lg + c.vocab); }
            bool same = a.size() == base.size() && b.size() == base.size();
            for (size_t t = 0; same && t < a.size(); t++) same = !memcmp(a[t].data(), base[t].data(), a[t].size() * 4) && !memcmp(b[t].data(), base[t].data(), b[t].size() * 4);
            check(same && rp.replayed_calls() == rp.recorded_calls(), "%s: ReplayProvider over a ranked provider (even split): recorded and replayed logits bit-identical to the others",
                  model);
            eng.set_provider(nullptr);
        }
        // the earlier sum for comparison (not a check: it may or may not differ on a tiny model)
        {
            std::vector<std::vector<f32>> r2[2];
            for (int pv = 0; pv < 2; pv++) {
                EngineOptions eo;
                eo.verbose = false;
                eo.vram_slots = c.n_moe * c.n_experts;
                eo.max_ctx = 64;
                eo.rank_sum = false;
                Engine eng(ck, eo);
                DirectOptions d;
                d.rule = pv == 0 ? GpuRule::NONE : GpuRule::ALL;
                DirectProvider p(ck, d, eng.slab());
                eng.set_provider(&p);
                for (size_t t = 0; t < ids.size(); t++) { const f32* lg = eng.step((int)ids[t], true); r2[pv].emplace_back(lg, lg + c.vocab); }
                eng.set_provider(nullptr);
            }
            double d = 0;
            for (size_t t = 0; t < r2[0].size(); t++) d = std::max(d, max_rel(r2[0][t], r2[1][t]));
            printf("  (info) %s with --rank-sum off: CPU-only vs GPU-only logits differ by %.2e array-relative\n", model, d);
        }
    }
}

// session save / restore through the engine's own accessors (gdp_cores / attn_cores / restore_pos): an engine that
// saves after h tokens and goes on, and a FRESH engine (other cache reservation, other placement) that loads the file
// and goes on, must produce bit-identical logits; for both tiny models (te_k crosses its sparse-attention limit), both
// cache modes, several h. Also Sampler::rng / set_rng.
static void test_session(const std::string& root) {
    printf("session save / restore through the engine:\n");
    {
        SamplerParams sp;
        sp.seed = 77;
        Sampler a(sp), b(sp);
        std::vector<f32> lg(1000);
        Rng r(3);
        for (auto& x : lg) x = (f32)(r.uniform() * 4.0);
        for (int i = 0; i < 17; i++) a.sample(lg.data(), 1000);
        b.set_rng(a.rng().s);
        bool same = true;
        for (int i = 0; i < 50; i++) same = same && a.sample(lg.data(), 1000) == b.sample(lg.data(), 1000);
        check(same, "Sampler::set_rng(rng().s): the next 50 draws are identical");
    }
    const std::string tmp = root + "\\build\\c4_t_engine_session.nses";
    for (const char* model : {"te_a", "te_k"}) {
        Checkpoint ck = Checkpoint::open(root + "\\build\\" + model);
        const ModelConfig& c = ck.cfg;
        Npz ref(root + "\\build\\" + model + ".npz");
        std::vector<i64> ids0 = ref.read_int("ids");
        std::vector<int> seq;
        for (int rep = 0; rep < 3; rep++) for (i64 x : ids0) seq.push_back((int)x);
        if (seq.size() > 60) seq.resize(60);
        const u64 ident = session_identity(ck);
        for (int fp8 = 0; fp8 < 2; fp8++)
            for (int h : {1, (int)seq.size() / 3, (int)seq.size() / 2 + 3}) {
                auto make = [&](bool grow, int slots) {
                    EngineOptions eo;
                    eo.verbose = false;
                    eo.max_ctx = 64;
                    eo.kv_fp8 = eo.iq_fp8 = fp8 != 0;
                    eo.kv_grow = grow;
                    eo.vram_slots = slots;
                    return std::make_unique<Engine>(ck, eo);
                };
                auto ea = make(false, c.n_moe * c.n_experts);
                DirectOptions da;
                da.rule = GpuRule::ALL;
                DirectProvider pa(ck, da, ea->slab());
                ea->set_provider(&pa);
                std::vector<std::vector<f32>> ra, rb;
                for (int t = 0; t < h; t++) ea->step(seq[(size_t)t], false);
                SessionMeta m;
                m.pos = ea->pos();
                m.tokens.assign(seq.begin(), seq.begin() + h);
                std::string err;
                const bool saved = session_save(tmp, ident, m, ea->gdp_cores(), ea->attn_cores(), &err);
                for (size_t t = (size_t)h; t < seq.size(); t++) { const f32* lg = ea->step(seq[t], true); ra.emplace_back(lg, lg + c.vocab); }
                ea->set_provider(nullptr);
                // a fresh engine: progressive caches, CPU experts only
                auto eb = make(true, 0);
                DirectOptions db;
                DirectProvider pb(ck, db, eb->slab());
                eb->set_provider(&pb);
                eb->step(seq[0], true);              // dirty state first: the load must replace it
                eb->reset();
                SessionMeta mb;
                const bool loaded = saved && session_load(tmp, ident, eb->gdp_cores(), eb->attn_cores(), &mb, &err);
                if (loaded) eb->restore_pos(mb.pos);
                for (size_t t = (size_t)h; loaded && t < seq.size(); t++) { const f32* lg = eb->step(seq[t], true); rb.emplace_back(lg, lg + c.vocab); }
                bool same = loaded && ra.size() == rb.size() && mb.pos == h && mb.tokens == m.tokens;
                for (size_t t = 0; same && t < ra.size(); t++) same = !memcmp(ra[t].data(), rb[t].data(), ra[t].size() * 4);
                check(same, "%s %s, saved after %d of %zu tokens (attention cores %zu, GDP cores %zu, idx_topk %d): continuation logits bit-identical "
                      "after restore into a fresh engine%s%s", model, fp8 ? "FP8" : "fp32", h, seq.size(), ea->attn_cores().size(), ea->gdp_cores().size(),
                      c.idx_topk, loaded ? "" : ": ", loaded ? "" : err.c_str());
                eb->set_provider(nullptr);
                // the load over a LIVE conversation, without reset() (what chat /load does): a corrupted copy,
                // verified first, must leave the live conversation exactly as it was (its continuation equals a twin
                // engine's that never tried to load), and the good file must then replace it (continuation == ra)
                {
                    auto ed = make(true, 0), ee = make(true, 0);
                    DirectOptions dd;
                    DirectProvider pd(ck, dd, ed->slab()), pe(ck, dd, ee->slab());
                    ed->set_provider(&pd);
                    ee->set_provider(&pe);
                    const int live = std::min((int)seq.size() - 2, h + 9);      // another length than the session's
                    for (int t = 0; t < live; t++) {
                        ed->step(seq[seq.size() - 1 - (size_t)t], false);        // other tokens: the sequence reversed
                        ee->step(seq[seq.size() - 1 - (size_t)t], false);
                    }
                    const std::string tmp2 = tmp + ".bad";
                    std::vector<char> bytes;
                    bool io = read_file(tmp, bytes) && bytes.size() > 4096;
                    if (io) {
                        bytes[bytes.size() - bytes.size() / 5] ^= 0x10;          // inside the payload (the header is 1024 bytes)
                        FILE* f = fopen(tmp2.c_str(), "wb");
                        io = f && fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
                        if (f) fclose(f);
                    }
                    SessionMeta md;
                    std::string e3;
                    SessionLoadOpts lo;
                    lo.verify_first = true;
                    const bool refused = io && !session_load(tmp2, ident, ed->gdp_cores(), ed->attn_cores(), &md, &e3, lo);
                    bool intact = refused && ed->pos() == live;
                    for (gpu::AttCore* a : ed->attn_cores()) intact = intact && gpu::attn_len(a) == live;
                    for (int t = 0; intact && t < 3; t++) {
                        const f32* l1 = ed->step(seq[(size_t)t], true);
                        std::vector<f32> keep(l1, l1 + c.vocab);
                        const f32* l2 = ee->step(seq[(size_t)t], true);
                        intact = !memcmp(keep.data(), l2, keep.size() * 4);
                    }
                    check(intact, "%s %s: a corrupted session file, verified first, leaves a live conversation of %d tokens untouched (%s)", model,
                          fp8 ? "FP8" : "fp32", live, refused ? e3.c_str() : "NOT refused");
                    const bool l2 = saved && session_load(tmp, ident, ed->gdp_cores(), ed->attn_cores(), &md, &e3, lo);
                    if (l2) ed->restore_pos(md.pos);
                    std::vector<std::vector<f32>> rd;
                    for (size_t t = (size_t)h; l2 && t < seq.size(); t++) { const f32* lg = ed->step(seq[t], true); rd.emplace_back(lg, lg + c.vocab); }
                    bool same2 = l2 && rd.size() == ra.size();
                    for (size_t t = 0; same2 && t < ra.size(); t++) same2 = !memcmp(ra[t].data(), rd[t].data(), ra[t].size() * 4);
                    check(same2, "%s %s, saved after %d: loaded over a live conversation of %d tokens without reset(): continuation logits bit-identical%s%s",
                          model, fp8 ? "FP8" : "fp32", h, live + 3, l2 ? "" : ": ", l2 ? "" : e3.c_str());
                    ed->set_provider(nullptr);
                    ee->set_provider(nullptr);
                    DeleteFileA(tmp2.c_str());
                }
                // the other cache mode refuses the file before touching anything
                {
                    EngineOptions eo;
                    eo.verbose = false;
                    eo.max_ctx = 64;
                    eo.kv_fp8 = eo.iq_fp8 = fp8 == 0;
                    Engine ec(ck, eo);
                    SessionMeta mc;
                    std::string e2;
                    check(!session_load(tmp, ident, ec.gdp_cores(), ec.attn_cores(), &mc, &e2) && ec.pos() == 0,
                          "%s: a session of the other cache mode is refused (%s)", model, e2.c_str());
                }
            }
    }
    DeleteFileA(tmp.c_str());
}

// ------------------------------------------------------------------------------------------------ two-pass output head
// EngineOptions::head2 (with 12-bit packing): two engines on the same tokens, one with the packed head and
// gpu::logits_cand, one with the two-plane head. step_cands must return the same candidates (count, maximum, ids, values
// bit for bit, or "do not fit" in both), fetch_logits and step() the same rows: after a two-pass step, after a step
// whose candidates do not fit (cand_cap 8: the full pass runs as well), while the coarse pass is skipped after such a
// step, and when the delta changes. Some candidate steps are not followed by fetch_logits, so that the next step starts
// from a device row that holds the coarse bounds.
static void test_head2(const std::string& root) {
    printf("two-pass output head in the engine (12-bit packing on):\n");
    const bool pack0 = gpu::linear_pack12();
    const long long min0 = gpu::linear_tune.p12_min_weights;
    gpu::linear_set_pack12(true);
    gpu::linear_tune.p12_min_weights = 0;
    for (const char* model : {"te_a", "te_k"}) {
        Checkpoint ck = Checkpoint::open(root + "\\build\\" + model);
        const ModelConfig& c = ck.cfg;
        Npz ref(root + "\\build\\" + model + ".npz");
        const std::vector<i64> ids = ref.read_int("ids");
        for (int cap : {4096, 8}) {
            EngineOptions eo;
            eo.verbose = false;
            eo.vram_slots = c.n_moe * c.n_experts;
            eo.max_ctx = 64;
            eo.cand_cap = cap;
            EngineOptions e2 = eo;
            e2.head2 = true;
            Engine a(ck, eo), b(ck, e2);
            DirectOptions d;
            d.rule = GpuRule::EVEN;
            DirectProvider pa(ck, d, a.slab()), pb(ck, d, b.slab());
            a.set_provider(&pa);
            b.set_provider(&pb);
            const f32 deltas[] = {0.0f, -5.3f, -1e-3f, -5.3f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -0.5f, -40.0f, 0.0f, -2.0f, -2.0f, -2.0f, -2.0f};
            const int nd = (int)(sizeof deltas / sizeof deltas[0]);
            int bad_c = 0, bad_r = 0, n_c = 0, n_fit = 0, n_multi = 0, n_rows = 0, n_distinct = 0;
            std::vector<int> prev_ids;
            for (int t = 0; t < 60; t++) {
                const int tok = (int)ids[(size_t)t % ids.size()];
                if (t % 5 == 4) {
                    const f32* la = a.step(tok, true);
                    const std::vector<f32> ra(la, la + c.vocab);
                    const f32* lb = b.step(tok, true);
                    n_rows++;
                    bad_r += memcmp(ra.data(), lb, (size_t)c.vocab * 4) != 0;
                    continue;
                }
                const f32 delta = deltas[t % nd];
                const LogitCands* ca = a.step_cands(tok, delta);
                const LogitCands* cb = b.step_cands(tok, delta);
                n_c++;
                bool same = (ca == nullptr) == (cb == nullptr);
                if (same && ca) {
                    same = ca->n == cb->n && memcmp(&ca->max, &cb->max, 4) == 0 && memcmp(ca->id, cb->id, (size_t)ca->n * sizeof(int)) == 0 &&
                           memcmp(ca->val, cb->val, (size_t)ca->n * 4) == 0;
                    n_fit++;
                    n_multi += ca->n >= 2;
                    const std::vector<int> now(ca->id, ca->id + ca->n);
                    n_distinct += now != prev_ids;
                    prev_ids = now;
                }
                bad_c += !same;
                if (t % 3 != 1) {           // two of three candidate steps: the whole row as well
                    const f32* la = a.fetch_logits();
                    const std::vector<f32> ra(la, la + c.vocab);
                    const f32* lb = b.fetch_logits();
                    n_rows++;
                    bad_r += memcmp(ra.data(), lb, (size_t)c.vocab * 4) != 0;
                }
            }
            const EngineStats& sa = a.stats();
            const EngineStats& sb = b.stats();
            check(b.head2_active() && !a.head2_active() && bad_c == 0 && bad_r == 0 && sb.h2_steps > 0 && sa.h2_steps == 0 && n_distinct > 3,
                  "%s, cand_cap %d: head \"%s\"; %d candidate steps (%d fit, %d with several candidates, %d candidate lists differ from the step before): %d differ; "
                  "%d full rows: %d differ; two-pass steps %llu, %llu full passes, %llu skipped", model, cap, b.head2_status().c_str(), n_c, n_fit, n_multi, n_distinct, bad_c,
                  n_rows, bad_r, (unsigned long long)sb.h2_steps, (unsigned long long)(sb.h2_full_cap + sb.h2_full_flag), (unsigned long long)sb.h2_skipped);
            if (cap == 8)
                check(sb.h2_skipped > 0 && sb.h2_steps + sb.h2_skipped == (u64)n_c, "%s, cand_cap 8: the coarse pass is skipped after steps whose candidates do not fit (%llu of %d candidate steps)",
                      model, (unsigned long long)sb.h2_skipped, n_c);
            else
                check(sb.h2_skipped == 0 && sb.h2_steps == (u64)n_c, "%s, cand_cap 4096: no step skipped (%llu two-pass steps of %d)", model, (unsigned long long)sb.h2_steps, n_c);
            a.set_provider(nullptr);
            b.set_provider(nullptr);
        }
    }
    gpu::linear_set_pack12(pack0);
    gpu::linear_tune.p12_min_weights = min0;
}

// EngineOptions::ffn1: the second FFN matrices column-stored, every dense FFN / shared expert one launch. Token steps
// and the layer-major ingestion pass (both accumulation orders; the row copy of a column-stored matrix made whole, and
// by row ranges with a small IngestOptions::col_cap) must give the logits of the two-launch engine bit for bit.
static void test_ffn1(const std::string& root) {
    printf("single-launch FFN in the engine (EngineOptions::ffn1):\n");
    for (const char* model : {"te_a", "te_k"}) {
        Checkpoint ck = Checkpoint::open(root + "\\build\\" + model);
        const ModelConfig& c = ck.cfg;
        Npz ref(root + "\\build\\" + model + ".npz");
        const std::vector<i64> ids0 = ref.read_int("ids");
        int n_ffn = 0;
        for (int b = 0; b < c.n_blocks; b++) n_ffn += c.blocks[(size_t)b].ffn != 0;
        u64 copies_whole = 0;
        for (int part = 0; part < 5; part++) {        // 0: token steps only; 1, 2: ingestion pass (order seq, mv) then steps;
                                                      // 3, 4: the same with the row copies made 32 rows at a time
            EngineOptions eo;
            eo.verbose = false;
            eo.max_ctx = 256;
            eo.vram_slots = 0;
            EngineOptions e2 = eo;
            e2.ffn1 = true;
            Engine a(ck, eo), b(ck, e2);
            DirectProvider pa(ck, DirectOptions()), pb(ck, DirectOptions());
            a.set_provider(&pa);
            b.set_provider(&pb);
            std::vector<int> ids;
            for (int t = 0; t < 70; t++) ids.push_back((int)ids0[(size_t)t % ids0.size()]);
            int p0 = 0;
            if (part > 0) {
                IngestOptions io;
                io.gemm_order = (part - 1) % 2;
                if (part >= 3) io.col_cap = 4096;
                IngestStats sa, sb;
                const int ga = a.ingest(ids.data(), 40, io, &sa), gb = b.ingest(ids.data(), 40, io, &sb);
                check(ga == 40 && gb == 40, "%s: ingest of 40 tokens (order %s): %d / %d (%s / %s)", model, io.gemm_order == 0 ? "seq" : "mv", ga, gb, sa.note.c_str(), sb.note.c_str());
                // the two-launch engine makes no row copy; a small cap makes the pass copy by row ranges (more copies)
                if (part < 3) copies_whole = sb.col_copies;
                check(sa.col_copies == 0 && sb.col_copies > 0 && (part < 3 || sb.col_copies > copies_whole),
                      "%s: row copies of column-stored matrices: %llu (two-launch engine %llu%s)", model, (unsigned long long)sb.col_copies,
                      (unsigned long long)sa.col_copies, part >= 3 ? ", by row ranges" : "");
                p0 = 40;
            }
            a.reset_stats();
            b.reset_stats();
            int bad = 0, rows = 0;
            for (int t = p0; t < (int)ids.size(); t++) {
                const f32* la = a.step(ids[(size_t)t], true);
                const std::vector<f32> ra(la, la + c.vocab);
                const f32* lb = b.step(ids[(size_t)t], true);
                bad += memcmp(ra.data(), lb, (size_t)c.vocab * 4) != 0;
                rows++;
            }
            const EngineStats& sa = a.stats();
            const EngineStats& sb = b.stats();
            const double la_t = (double)sa.launches / (double)std::max<u64>(1, sa.tokens), lb_t = (double)sb.launches / (double)std::max<u64>(1, sb.tokens);
            check(bad == 0 && rows > 0 && sb.ffn1 && !sa.ffn1 && std::fabs(la_t - lb_t - n_ffn) < 1e-9,
                  "%s, %s: %d logit rows, %d differ; launches per token %.1f -> %.1f (%d FFN blocks)", model,
                  part == 0 ? "token steps" : part == 1 ? "after the ingestion pass (seq order)" : part == 2 ? "after the ingestion pass (mv order)"
                  : part == 3 ? "after the ingestion pass (seq order, row copies by ranges)" : "after the ingestion pass (mv order, row copies by ranges)",
                  rows, bad, la_t, lb_t, n_ffn);
            if (part == 0) {
                const gpu::FfnColsStats fs = gpu::ffn_cols_stats();
                u64 rd = 0, tot = 0;
                for (size_t i = 0; i + 1 < fs.slots.size(); i += 2) { rd += fs.slots[i]; tot += fs.slots[i + 1]; }
                check(fs.wait_errors == 0 && tot > 0 && rd <= tot, "%s: kernel counters: %llu of %llu hidden units read, %llu expired waits", model,
                      (unsigned long long)rd, (unsigned long long)tot, (unsigned long long)fs.wait_errors);
            }
            a.set_provider(nullptr);
            b.set_provider(nullptr);
        }
    }
}

// ------------------------------------------------------------------------------------------------ doorbell
// EngineOptions::bell: the kernels behind a MoE block's CPU experts are queued before provider.finish_y behind a GPU
// gate released by one host store. Reference: the same engine options with the doorbell off. Checked, for both tiny
// models, lookahead off / depth 2, CPU-only / mixed / two churning rank-order providers:
//   (a) logits of every token bit-identical with the doorbell on (step / step_cands), gates counted, none given up;
//   (b) with a lagging GPU (filler kernels in begin_ranked / end_token, most steps without logits);
//   (c) faults: the doorbell written 1 ms, 10 ms, 100 ms late; never written; 50 ms of host delay before finish_y; a
//       2 ms time limit with the doorbell 10 ms late; every one bit-identical, and every gate that could not be released
//       in time counted as given up (the batch queued again without the gate); more than those only on a busy machine,
//       and then not any more with a longer limit;
//   (d) an exception between the queueing and the release: caught; the queued work completes within the time limit; the
//       same engine after reset() gives the reference rows again; an engine destroyed right after such an exception
//       returns within the time limit;
//   (e) the doorbell switched on and off between sequences on one engine, and with the gap probe;
//   (f) negative controls (must DIFFER): the gate never released with the run-if word not set (the kernels behind it run
//       on stale data); the doorbell written before finish_y; the gate never released with the shared expert's output
//       in one buffer.
static void test_bell(const std::string& root) {
    printf("doorbell with queue-ahead: bit-identical logits, faults, negative controls:\n");
    static const char* SRC = R"KS(
extern "C" __global__ void lagb(float* p, int iters) {
    float a = p[threadIdx.x];
    for (int i = 0; i < iters; ++i) a = a * 0.999999f + 1e-6f;
    p[threadIdx.x] = a;
}
)KS";
    gpu::Fn fn = gpu::function(gpu::compile("t_engine_bell_lag", SRC), "lagb");
    gpu::dptr buf = gpu::alloc(4096);
    gpu::fill8(buf, 0, 4096);
    double ns_it = 0;
    for (int r = 0; r < 2; r++) {
        int it = 2000000;
        gpu::sync();
        Timer t;
        gpu::launch1(fn, 1, 32, buf, it);
        gpu::sync();
        ns_it = t.sec() * 1e9 / (double)it;
    }
    auto iters_for = [&](double ms) { return (int)std::min(2.0e9, std::max(1.0, ms * 1e6 / ns_it)); };
    for (const char* model : {"te_a", "te_k"}) {
        Checkpoint ck = Checkpoint::open(root + "\\build\\" + model);
        const ModelConfig& c = ck.cfg;
        Npz ref(root + "\\build\\" + model + ".npz");
        std::vector<i64> ids = ref.read_int("ids");
        const size_t T = ids.size();
        for (int la : {0, 4}) {
            for (int pv : {0, 2, 3, 4}) {           // 0 CPU-only, 2 even, 3 / 4 rank-order churn (two seeds)
                const char* pname = pv == 0 ? "CPU-only" : pv == 2 ? "mixed" : pv == 3 ? "churn A" : "churn B";
                auto options = [&](bool bell) {
                    EngineOptions eo;
                    eo.verbose = false;
                    eo.vram_slots = pv >= 3 ? 5 : c.n_moe * c.n_experts;
                    eo.max_ctx = 64;
                    eo.lookahead = la;
                    eo.lookahead_depth = la ? 2 : 1;
                    eo.bell = eo.graphs = bell;
                    if (bell && (pv == 2 || pv == 3)) { eo.slab_cols = true; eo.expert_tail = 3; }      // the experts queued ahead beside the mixer
                    return eo;
                };
                auto make = [&](Engine& eng, std::unique_ptr<DirectProvider>& p, std::unique_ptr<RankChurn>& ch) -> ExpertProvider* {
                    if (pv >= 3) { ch.reset(new RankChurn(ck, eng.slab(), 300 + pv)); return ch.get(); }
                    DirectOptions d;
                    d.rule = pv == 0 ? GpuRule::NONE : GpuRule::EVEN;
                    p.reset(new DirectProvider(ck, d, eng.slab()));
                    return p.get();
                };
                // the reference: doorbell off
                std::vector<std::vector<f32>> base;
                {
                    Engine eng(ck, options(false));
                    std::unique_ptr<DirectProvider> p;
                    std::unique_ptr<RankChurn> ch;
                    eng.set_provider(make(eng, p, ch));
                    for (size_t t = 0; t < T; t++) { const f32* lg = eng.step((int)ids[t], true); base.emplace_back(lg, lg + c.vocab); }
                    eng.set_provider(nullptr);
                }
                // one run of the sequence; fault = {mode, ms, every}, limit_us; lag = filler kernels; cands = step_cands rows
                struct Run { bool same = false; u64 gates = 0, given_up = 0, faults = 0, tail = 0; double sec = 0; };
                auto run = [&](int mode, double ms, int every, int limit_us, bool lag, bool cands, bool probe) {
                    Run r;
                    EngineOptions eo = options(true);
                    eo.bell_limit_us = limit_us;
                    eo.gap_probe = probe;
                    Engine eng(ck, eo);
                    eng.set_bell_fault(mode, ms, every);
                    std::unique_ptr<DirectProvider> p;
                    std::unique_ptr<RankChurn> ch;
                    ExpertProvider* inner = make(eng, p, ch);
                    Lag lg(inner, fn, buf, lag ? iters_for(1.5) : 0, lag ? iters_for(3.0) : 0);
                    eng.set_provider(lag ? (ExpertProvider*)&lg : inner);
                    std::vector<std::vector<f32>> rows;
                    Timer t;
                    bool ok = true;
                    for (size_t s = 0; s < T; s++) {
                        const bool want = !lag || s % 4 == 3 || s + 1 == T;
                        if (!want) { eng.step((int)ids[s], false); continue; }
                        const f32* l = nullptr;
                        if (cands && s % 3 == 2) { eng.step_cands((int)ids[s], -5.3f); l = eng.fetch_logits(); }
                        else l = eng.step((int)ids[s], true);
                        if (!l) { ok = false; break; }
                        if (memcmp(l, base[s].data(), (size_t)c.vocab * 4) != 0) ok = false;
                        rows.emplace_back(l, l + c.vocab);
                    }
                    gpu::sync();
                    r.sec = t.sec();
                    r.same = ok && !rows.empty();
                    r.gates = eng.stats().bell.gates;
                    r.given_up = eng.stats().bell.given_up;
                    r.faults = eng.stats().bell.faults;
                    r.tail = eng.stats().tail.blocks;
                    eng.set_provider(nullptr);
                    return r;
                };
                std::string detail;
                int bad = 0;
                const bool more = pv == 3;       // gates also give up because an expert list came too late (RankChurn::begin_no_wait)
                auto note = [&](const char* what, const Run& r, bool cond) {
                    detail += strf(" %s: %s gates %llu gave up %llu faults %llu;", what, r.same ? "same" : "DIFF", (unsigned long long)r.gates,
                                   (unsigned long long)r.given_up, (unsigned long long)r.faults);
                    if (!cond) { bad++; detail += " [FAILED]"; }
                };
                // A count of timed-out gates depends on the machine: with every core busy the host's store comes later than a few
                // milliseconds by itself. A run whose count is too high is therefore repeated with 5 and with 25 times the time
                // limit, and delays that stay above it. What does not depend on time must hold in every one of these runs:
                // identical logits, and no gate released that a fault kept shut.
                auto timed = [&](const char* what, int mode, double ms, int every, int limit_us, bool lag, bool cands, auto holds) {
                    const bool over = mode == 2 || mode == 5 || ms * 1000 > limit_us;       // the fault outlasts the limit
                    for (int k : {1, 5, 25}) {
                        const int limit = limit_us * k;
                        const Run r = run(mode, over ? std::max(ms, limit * 2.5e-3) : ms, every, limit, lag, cands, false);
                        const u64 want = over ? r.faults : 0;
                        const bool held = r.same && r.gates > 0 && (mode == 0 || r.faults > 0) && r.given_up >= want && holds(r), count = more || r.given_up == want;
                        note(k == 1 ? what : strf("%s, limit x %d", what, k).c_str(), r, held && (count || k < 25));
                        if (!held || count) return;
                        detail += " (the machine is busy)";
                    }
                };
                auto any = [](const Run&) { return true; };
                // (a) plain, with step_cands rows
                timed("on", 0, 0, 1, 4000, false, true, [&](const Run& r) {
                    if (detail.empty()) detail = strf(" %llu blocks with their experts beside the mixer;", (unsigned long long)r.tail);
                    return (r.tail > 0) == more; });
                // (b) lagging GPU, steps without logits
                { Run r = run(0, 0, 1, 4000, true, true, false); note("lagging", r, r.same && r.gates > 0); }
                // (e) gap probe
                { Run r = run(0, 0, 1, 4000, false, false, true); note("probe", r, r.same && r.gates > 0); }
                // (c) faults
                timed("late 1 ms", 1, 1, 1, 4000, false, false, any);
                timed("late 10 ms", 1, 10, 2, 4000, false, false, any);
                timed("late 100 ms", 1, 100, 7, 4000, false, false, any);
                timed("never", 2, 0, 3, 4000, false, false, any);
                timed("never, lagging", 2, 0, 1, 1000, true, false, any);
                timed("50 ms before finish", 5, 50, 5, 4000, false, false, any);
                timed("limit 2 ms, late 10 ms", 1, 10, 1, 2000, false, false, [](const Run& r) { return r.faults == r.gates; });
                // (f) negative controls: these must differ (on a model / provider where a gate has CPU rows behind it)
                if (pv == 0 || pv == 3) {
                    Run n6 = run(6, 0, 1, 1000, false, false, false);
                    Run n7 = run(7, 0, 1, 4000, false, false, false);
                    Run n8 = run(8, 0, 1, 1000, false, false, false);
                    detail += strf(" negative controls: no run-if %s, early doorbell %s, one shared buffer %s;", n6.same ? "SAME" : "differs",
                                   n7.same ? "SAME" : "differs", n8.same ? "SAME" : "differs");
                    if (n6.same || n7.same || n8.same) { bad++; detail += " [a negative control did not change the result]"; }
                }
                check(bad == 0, "%s, lookahead %d, %s:%s", model, la, pname, detail.c_str());
                // (d) an exception between the queueing and the release; then the same engine after reset(); then an engine
                // destroyed right after the exception
                if (pv == 0 || pv == 3) {
                    bool caught = false, again = true;
                    double sync_s = 0, dtor_s = 0;
                    {
                        Engine eng(ck, options(true));
                        eng.set_bell_fault(3, 0, 2);
                        std::unique_ptr<DirectProvider> p;
                        std::unique_ptr<RankChurn> ch;
                        eng.set_provider(make(eng, p, ch));
                        try {
                            for (size_t s = 0; s < T; s++) eng.step((int)ids[s], true);
                        } catch (const std::exception&) { caught = true; }
                        Timer ts;
                        gpu::sync();
                        sync_s = ts.sec();
                        eng.set_bell_fault(0, 0, 1);
                        eng.reset();
                        if (pv >= 3) { ch.reset(new RankChurn(ck, eng.slab(), 300 + pv)); eng.set_provider(ch.get()); }
                        for (size_t s = 0; s < T; s++) {
                            const f32* l = eng.step((int)ids[s], true);
                            again = again && memcmp(l, base[s].data(), (size_t)c.vocab * 4) == 0;
                        }
                        eng.set_provider(nullptr);
                    }
                    {
                        std::unique_ptr<Engine> eng(new Engine(ck, options(true)));
                        eng->set_bell_fault(3, 0, 1);
                        std::unique_ptr<DirectProvider> p;
                        std::unique_ptr<RankChurn> ch;
                        eng->set_provider(make(*eng, p, ch));
                        bool c2 = false;
                        try {
                            for (size_t s = 0; s < T; s++) eng->step((int)ids[s], true);
                        } catch (const std::exception&) { c2 = true; }
                        Timer td;
                        eng->set_provider(nullptr);
                        eng.reset();                     // destructor: gpu::sync() with the gate armed (never released)
                        dtor_s = td.sec();
                        caught = caught && c2;
                    }
                    check(caught && again && sync_s < 1.0 && dtor_s < 1.0,
                          "%s, lookahead %d, %s: exception between queueing and release caught (%s); queue drained in %.3f s; same engine after reset() "
                          "bit-identical (%s); engine destroyed with a gate armed in %.3f s", model, la, pname, caught ? "yes" : "NO", sync_s,
                          again ? "yes" : "NO", dtor_s);
                }
            }
            // (e) switched on and off between sequences on one engine
            {
                EngineOptions eo;
                eo.verbose = false;
                eo.vram_slots = c.n_moe * c.n_experts;
                eo.max_ctx = 64;
                eo.lookahead = la;
                eo.lookahead_depth = la ? 2 : 1;
                Engine eng(ck, eo);
                DirectOptions d;
                d.rule = GpuRule::EVEN;
                DirectProvider p(ck, d, eng.slab());
                eng.set_provider(&p);
                std::vector<std::vector<std::vector<f32>>> seqs;
                u64 gates = 0;
                for (int rep = 0; rep < 4; rep++) {
                    eng.reset();
                    eng.set_bell(rep % 2 == 1);
                    const u64 g0 = eng.stats().bell.gates;
                    std::vector<std::vector<f32>> rows;
                    for (size_t s = 0; s < T; s++) { const f32* l = eng.step((int)ids[s], true); rows.emplace_back(l, l + c.vocab); }
                    if (rep % 2 == 1) gates += eng.stats().bell.gates - g0;
                    seqs.push_back(rows);
                }
                bool same = true;
                for (size_t q = 1; q < seqs.size(); q++)
                    for (size_t s = 0; s < T; s++) same = same && memcmp(seqs[q][s].data(), seqs[0][s].data(), (size_t)c.vocab * 4) == 0;
                eng.set_provider(nullptr);
                check(same && gates > 0, "%s, lookahead %d: the doorbell switched off / on / off / on between sequences on one engine: bit-identical (%llu gates)",
                      model, la, (unsigned long long)gates);
            }
        }
    }
    gpu::sync();
    gpu::release(buf);
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    bool no_python = false, sched_only = false, rank_only = false, session_only = false, bell_only = false, kv_only = false;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--no-python")) no_python = true;
        else if (!strcmp(argv[i], "--sched-only")) sched_only = true;
     // only the schedule tests (needs build\te_a, te_k from a full run)
        else if (!strcmp(argv[i], "--rank-only")) rank_only = true;      // only the rank-order test (needs build\te_a, te_k)
        else if (!strcmp(argv[i], "--session-only")) session_only = true;   // only the session test (needs build\te_a, te_k)
        else if (!strcmp(argv[i], "--bell-only")) bell_only = true;         // only the doorbell test (needs build\te_a, te_k)
        else if (!strcmp(argv[i], "--kv-only")) kv_only = true;             // only the attention caches and the VRAM hand-over (needs build\te_k)
        else { printf("unknown option %s\n", argv[i]); return 2; }
    }
    const char* root_e = getenv("NC_ROOT");
    const char* py_e = getenv("NC_PY");
    if (!root_e) die("NC_ROOT is not set (dot-source env.ps1)");
    std::string root = root_e, py = py_e && !no_python ? py_e : "";
    if (session_only) {
        gpu::init();
        test_session(root);
        gpu::sync();
        printf("%d checks, %d failed\n", g_checks, g_fails);
        printf("ALL: %s\n", g_fails ? "FAIL" : "PASS");
        return g_fails ? 1 : 0;
    }
    if (kv_only) {
        gpu::init();
        test_kv(root, py);
        gpu::sync();
        printf("%d checks, %d failed\n", g_checks, g_fails);
        printf("ALL: %s\n", g_fails ? "FAIL" : "PASS");
        return g_fails ? 1 : 0;
    }
    if (bell_only) {
        gpu::init();
        test_bell(root);
        gpu::sync();
        printf("%d checks, %d failed\n", g_checks, g_fails);
        printf("ALL: %s\n", g_fails ? "FAIL" : "PASS");
        return g_fails ? 1 : 0;
    }
    if (rank_only) {
        gpu::init();
        test_rank_order(root);
        gpu::sync();
        printf("%d checks, %d failed\n", g_checks, g_fails);
        printf("ALL: %s\n", g_fails ? "FAIL" : "PASS");
        return g_fails ? 1 : 0;
    }
    if (sched_only) {
        gpu::init();
        test_schedules(root);
        test_sched_lag(root);
        test_head2(root);
        test_ffn1(root);
        test_bell(root);
        gpu::sync();
        printf("%d checks, %d failed\n", g_checks, g_fails);
        printf("ALL: %s\n", g_fails ? "FAIL" : "PASS");
        return g_fails ? 1 : 0;
    }
    test_route();
    test_sampler();
    test_npz(root, py);
    test_expert_eval();
    if (py.empty()) {
        printf("engine end-to-end tests: SKIPPED (NC_PY not set or --no-python)\n");
        if (!no_python) g_fails++;
    } else {
        gpu::init();
        printf("gpu: %s, %.2f GB free\n", gpu::device_name(), (double)gpu::mem_free() / 1e9);
        test_engine(root, py);
        test_engine_modes(root);
        test_schedules(root);
        test_sched_lag(root);
        test_ffn1(root);
        test_head2(root);
        test_rank_order(root);
        test_bell(root);
        test_session(root);
        test_lookahead(root);
        test_wrong_model(root);
        test_adversarial(root, py);
        test_kv(root, py);
        gpu::sync();
    }
    printf("%d checks, %d failed\n", g_checks, g_fails);
    printf("ALL: %s\n", g_fails ? "FAIL" : "PASS");
    return g_fails ? 1 : 0;
}
