// t_npzw.cpp — tests of src/model/npzw.h without GPU.
//   build: & .\build.ps1 npzw      run: build\t_npzw.exe OUTDIR
// Writes OUTDIR\t_small.npz (ordinary ZIP) and OUTDIR\t_z64.npz (every member and the end records in ZIP64 form) with
// known contents, and checks score_row against a plain long-double reference on adversarial rows (ties at the top-K
// cut, -0.0 / 0.0, huge spreads, a non-finite value). tests\t_npzw.py then reads both archives with numpy / zipfile
// (an independent reader) and compares every array with the values it recomputes.
#include <algorithm>
#include <cmath>
#include <functional>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "model/npzw.h"

using namespace nc;

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...) do { g_checks++; if (!(c)) { g_fail++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static void make(const std::string& path, bool z64) {
    NpzWriter w;
    w.force_zip64 = z64;
    std::string err;
    if (!w.open(path, &err)) { printf("FAIL open %s\n", err.c_str()); g_fail++; return; }
    // streamed 2-D float32 [3, 5]: value r * 10 + c + 0.25
    CHECK(w.begin("full_logits", "<f4", {3, 5}), "begin");
    for (int r = 0; r < 3; r++) {
        float row[5];
        for (int c = 0; c < 5; c++) row[c] = (float)(r * 10 + c) + 0.25f;
        CHECK(w.write(row, sizeof row), "write");
    }
    CHECK(w.end(), "end");
    std::vector<int> ids = {1, 7, 262143, 0};
    CHECK(w.add("ids", "<i4", {4}, ids.data(), 16), "add ids");
    std::vector<double> d = {-1.5, 0.0, 3.141592653589793, 1e-300};
    CHECK(w.add("logprob_target", "<f8", {4}, d.data(), 32), "add f8");
    CHECK(w.add("full_pos", "<i4", {0}, nullptr, 0), "add empty");
    CHECK(w.add("empty2d", "<f4", {0, 262144}, nullptr, 0), "add empty 2d");
    CHECK(w.close(), "close: %s", w.error().c_str());
}

static void ref_row(const std::vector<float>& l, int t, int K, std::vector<int>& ids, double* lse, double* ent, double* lpt, double* mn) {
    long double m = -INFINITY, mi = INFINITY;
    for (float x : l) { m = std::max(m, (long double)x); mi = std::min(mi, (long double)x); }
    long double s = 0, s2 = 0;
    for (float x : l) { long double e = expl((long double)x - m); s += e; s2 += e * ((long double)x - m); }
    *lse = (double)(m + logl(s));
    *ent = (double)(logl(s) - s2 / s);
    *lpt = (double)((long double)l[(size_t)t] - (m + logl(s)));
    *mn = (double)(mi - (m + logl(s)));
    std::vector<int> o(l.size());
    for (size_t i = 0; i < l.size(); i++) o[i] = (int)i;
    std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return l[(size_t)a] > l[(size_t)b]; });     // stable: ascending id among equals
    ids.assign(o.begin(), o.begin() + K);
}

int main(int argc, char** argv) {
    if (argc < 2) { printf("usage: t_npzw OUTDIR\n"); return 2; }
    const std::string dir = argv[1];
    CHECK(crc32_ieee(0, "123456789", 9) == 0xCBF43926u, "crc32 check value %08x", crc32_ieee(0, "123456789", 9));
    {   // incremental CRC = one-shot CRC
        std::vector<unsigned char> b(1000);
        for (size_t i = 0; i < b.size(); i++) b[i] = (unsigned char)(i * 37 + 11);
        u32 c = 0;
        for (size_t i = 0; i < b.size(); i += 77) c = crc32_ieee(c, b.data() + i, std::min<size_t>(77, b.size() - i));
        CHECK(c == crc32_ieee(0, b.data(), b.size()), "incremental crc");
    }
    make(dir + "\\t_small.npz", false);
    make(dir + "\\t_z64.npz", true);

    // score_row against the long-double reference
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    const int V = 4096, K = 64;
    int rows = 0;
    double worst = 0;
    for (int trial = 0; trial < 60; trial++) {
        std::vector<float> l((size_t)V);
        for (auto& x : l) x = nd(rng);
        if (trial % 3 == 1) for (int i = 100; i < 200; i++) l[(size_t)i] = 7.5f;       // 100 equal values across the cut
        if (trial % 3 == 2) {                                                          // ties exactly at the cut
            std::vector<float> s = l;
            std::sort(s.begin(), s.end(), std::greater<float>());
            for (int i = 0; i < V; i += 7) l[(size_t)i] = s[(size_t)K - 1];
        }
        if (trial == 5) { l[3] = -0.0f; l[4] = 0.0f; for (auto& x : l) if (x > 0) x = -x; l[3] = -0.0f; l[4] = 0.0f; }
        if (trial == 6) { l[10] = 80.0f; l[11] = -80.0f; }
        const int t = (int)(rng() % (unsigned)V);
        std::vector<int> tk((size_t)K);
        std::vector<float> tv((size_t)K);
        RowStats rs;
        CHECK(score_row(l.data(), V, t, K, tk.data(), tv.data(), &rs), "score_row refused a finite row");
        std::vector<int> rid;
        double lse, ent, lpt, mn;
        ref_row(l, t, K, rid, &lse, &ent, &lpt, &mn);
        bool same = true;
        for (int j = 0; j < K; j++) {
            same = same && tk[(size_t)j] == rid[(size_t)j];
            // the reference order uses ">" on floats: -0.0 and 0.0 are equal there too
            CHECK(tv[(size_t)j] == l[(size_t)tk[(size_t)j]], "topk value");
        }
        CHECK(same, "trial %d: top-K ids differ from the stable-sort reference", trial);
        const double e = std::max({std::fabs(rs.logsumexp - lse), std::fabs(rs.entropy - ent), std::fabs(rs.logprob_target - lpt),
                                   std::fabs(rs.min_logprob - mn)});
        worst = std::max(worst, e);
        CHECK(e < 1e-11, "trial %d: summaries differ from the long-double reference by %.3g", trial, e);
        rows++;
    }
    {
        std::vector<float> l((size_t)V, 1.0f);
        l[77] = NAN;
        std::vector<int> tk((size_t)K);
        std::vector<float> tv((size_t)K);
        RowStats rs;
        CHECK(!score_row(l.data(), V, 0, K, tk.data(), tv.data(), &rs), "NaN row accepted");
        l[77] = INFINITY;
        CHECK(!score_row(l.data(), V, 0, K, tk.data(), tv.data(), &rs), "inf row accepted");
    }
    printf("score_row: %d rows, worst summary difference to the long-double reference %.3g\n", rows, worst);
    printf("%d checks, %d failed\nALL: %s\n", g_checks, g_fail, g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
