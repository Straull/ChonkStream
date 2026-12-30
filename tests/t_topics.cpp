// t_topics - the library of expert routings (src/tier/topics.h, topics_make.h): file, refusals, scoring, worker, prior.
// Then the shipped library, assets\experts-topics.bin beside the folder of this program, and where nc looks for it.
// Needs neither the model nor a GPU. t_topics.exe [scratch folder]. Its use by the tier manager: tests/t_tier.cpp G6.
#define NOMINMAX
#include <windows.h>

#include "../src/tier/program_file.h"
#include "../src/tier/topics_make.h"

#include <algorithm>
#include <random>

using namespace nc;
using namespace nc::topics;

static int g_fails = 0;
static void report(const char* name, bool ok, const std::string& detail = "") {
    printf("%-74s %s %s\n", name, ok ? "PASS" : "FAIL", detail.c_str());
    fflush(stdout);
    if (!ok) g_fails++;
}
static std::vector<u8> read_all(const std::string& p) {
    std::vector<u8> v;
    if (FILE* f = fopen(p.c_str(), "rb")) { u8 b[4096]; size_t n; while ((n = fread(b, 1, sizeof b, f)) > 0) v.insert(v.end(), b, b + n); fclose(f); }
    return v;
}
static void write_all(const std::string& p, const std::vector<u8>& v) {
    FILE* f = fopen(p.c_str(), "wb");
    if (!f || fwrite(v.data(), 1, v.size(), f) != v.size()) die("cannot write %s", p.c_str());
    fclose(f);
}

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : ".", path = dir + "/t_topics.bin", bad = dir + "/t_topics_bad.bin";
    CreateDirectoryA(dir.c_str(), nullptr);
    const int L = 5, E = 64, R = 7;
    const size_t n = (size_t)L * E;
    const u64 id = 0x1234567890ABCDEFull;
    std::mt19937_64 rg(7);
    auto below = [&](u64 k) { return rg() % k; };

    // ---- file
    Library l;
    l.n_ord = L; l.n_exp = E; l.ident = id;
    std::vector<std::vector<u32>> cnt((size_t)R, std::vector<u32>(n, 0));
    for (int r = 0; r < R; r++) {
        for (size_t g = 0; g < n; g++) if (below(3)) cnt[(size_t)r][g] = (u32)(g % R == (size_t)r ? 400 + below(200) : below(60));      // its own experts, and a few of all
        cnt[(size_t)r][below(n)] = 5000;                                // more uses than tokens
        add_row(l, cnt[(size_t)r].data(), 1000);
    }
    std::string why;
    bool ok = l.rows == R && l.q.size() == n * R && save(path, l, &why);
    LibraryPtr m = ok ? load(path, L, E, id, &why) : nullptr;
    ok = ok && m && m->rows == R && m->n_ord == L && m->n_exp == E && m->ident == id && m->q == l.q;
    double worst = 0;
    for (size_t i = 0; ok && i < l.q.size(); i++) {
        const double f = std::min(1.0, cnt[i / n][i % n] / 1000.0), x = l.q[i] / 255.0;
        worst = std::max(worst, std::fabs(std::sqrt(f) - x));
    }
    const std::vector<u8> good = read_all(path);
    report("T1: written and read back; one byte per expert, square root of the rate", ok && worst <= 0.5 / 255 + 1e-12 && good.size() == 48 + n * R, why);
    if (!m) { printf("ALL: FAIL\n"); return 1; }

    int refused = 0, tried = 0;
    auto expect_no = [&](const std::vector<u8>& b, const char* what) {
        write_all(bad, b);
        std::string w;
        tried++;
        if (!load(bad, L, E, id, &w) && !w.empty()) refused++;
        else printf("   accepted: %s\n", what);
    };
    for (size_t i = 0; i < 48; i++) { auto b = good; b[i] ^= (u8)(1u << below(8)); expect_no(b, "a header bit"); }
    for (int i = 0; i < 200; i++) { auto b = good; b[48 + below(b.size() - 48)] ^= (u8)(1u << below(8)); expect_no(b, "a row bit"); }
    for (size_t cut : {(size_t)0, (size_t)1, (size_t)47, (size_t)48, (size_t)49, good.size() - 1}) expect_no(std::vector<u8>(good.begin(), good.begin() + (std::ptrdiff_t)cut), "a cut file");
    { auto b = good; b.push_back(0); expect_no(b, "a longer file"); }
    for (int i = 0; i < 300; i++) { std::vector<u8> b(below(600)); for (u8& x : b) x = (u8)rg(); if (b.size() > 12 && i % 2) memcpy(b.data(), good.data(), 12); expect_no(b, "noise"); }
    report("T2: damaged, cut, longer and random files are refused with a reason", refused == tried, strf("(%d of %d)", refused, tried));

    // headers that lie about their dimensions (the size checks come before the hash)
    refused = tried = 0;
    for (u32 rows : {0u, (u32)MAX_ROWS + 1, 0x7FFFFFFFu, 0xFFFFFFFFu, (u32)R + 1, 1u}) { auto b = good; memcpy(b.data() + 20, &rows, 4); expect_no(b, "rows"); }
    for (u32 d : {0u, 1u, 0x10000u, 0xFFFFFFFFu}) for (int at : {12, 16}) { auto b = good; memcpy(b.data() + at, &d, 4); expect_no(b, "dimensions"); }
    std::string w1, w2, w3, w4;
    const bool foreign = !load(path, L, E, id + 1, &w1) && !load(path, L + 1, E, id, &w2) && !load(path, L, E * 2, id, &w3) && !load(dir + "/does-not-exist.bin", L, E, id, &w4);
    report("T3: other dimensions, another checkpoint, no file", refused == tried && foreign && !w1.empty() && !w2.empty() && !w3.empty() && !w4.empty(), "(" + w1 + "; " + w2 + "; " + w4 + ")");

    // ---- scoring, against the formulas in double precision
    const Model M(m);
    double err = 0;
    int top_ok = 0;
    for (int t = 0; t < 40; t++) {
        std::vector<u32> c(n, 0);
        const int like = t % R;
        for (size_t g = 0; g < n; g++) c[g] = (u32)(cnt[(size_t)like][g] / 20 + below(3));
        std::vector<double> s((size_t)R), w = M.weights(c);
        double sum = 0, top = -1e9, z = 0;
        for (u32 x : c) sum += x;
        for (int r = 0; r < R; r++) {
            double mean = 0;
            for (size_t g = 0; g < n; g++) mean += std::pow(m->q[(size_t)r * n + g] / 255.0, 2) / (double)n;
            for (size_t g = 0; g < n; g++) s[(size_t)r] += c[g] * std::log(0.9 * std::pow(m->q[(size_t)r * n + g] / 255.0, 2) + 0.1 * mean + 1e-4) / sum;
            top = std::max(top, s[(size_t)r]);
        }
        for (double& x : s) z += x = std::exp((x - top) / TEMPERATURE);
        const std::vector<f32> p = M.predict(w);
        for (int r = 0; r < R; r++) err = std::max(err, std::fabs(s[(size_t)r] / z - w[(size_t)r]));
        for (size_t g = 0; g < n; g++) {
            double x = 0;
            for (int r = 0; r < R; r++) x += s[(size_t)r] / z * (1 - std::exp(-500 * std::pow(m->q[(size_t)r * n + g] / 255.0, 2)));
            err = std::max(err, std::fabs(x - p[g]));
        }
        top_ok += std::max_element(w.begin(), w.end()) - w.begin() == like;
    }
    const std::vector<double> flat = M.weights(std::vector<u32>(n, 0));
    ok = true;
    for (double x : flat) ok &= std::fabs(x - 1.0 / R) < 1e-12;
    report("T4: weights and prediction follow the formulas; a similar text weighs most", err < 1e-5 && top_ok == 40 && ok, strf("(largest difference %.1e)", err));

    // ---- prior
    const std::vector<f32> pr = prior_of({1.0f, 3.0f, 3.0f, 2.0f});
    ok = pr == std::vector<f32>{0.125f, 0.5f, 0.375f, 0.25f};
    Prior P;
    P.held.assign(n, 0.0f);
    std::vector<f32> use(n, 0.0f), a(n), b(n);
    for (size_t g = 0; g < n; g++) { a[g] = (f32)(0.5 * (double)below(1000) / 1000); b[g] = (f32)(0.5 * (double)below(1000) / 1000); }
    P.put(use, a);
    ok &= use == a;
    for (size_t g = 0; g < n; g += 3) use[g] += 5.0f;                       // uses of the conversation
    P.scale = 4.0;
    P.put(use, b);
    for (size_t g = 0; g < n; g++) ok &= use[g] >= 0 && std::fabs(use[g] - ((g % 3 ? 0.0f : 5.0f) + 4.0f * b[g])) < 1e-5f && P.held[g] == 4.0f * b[g];
    report("T5: the prior is replaced, the conversation's own uses stay", ok);

    // ---- worker
    {
        Worker W(m);
        std::vector<f32> out, history(n, 0.0f);
        history[7] = 100.0f;
        ok = !W.take(out);
        std::vector<u32> c = cnt[2];
        W.post(c, history);
        Timer t;
        while (!W.take(out) && t.sec() < 10) Sleep(0);
        std::vector<f32> want = M.predict(M.weights(c));
        for (f32& x : want) x *= LIBRARY_WEIGHT;
        want[7] += 100.0f;
        ok &= out == prior_of(want) && out[7] == 0.5f && !W.take(out);
        for (int i = 0; i < 200; i++) { W.post(cnt[(size_t)(i % R)], history); if (i % 5 == 0) W.cancel(); if (i % 7 == 0) W.take(out); }
        W.cancel();
        Sleep(30);
        ok &= !W.take(out);                                             // nothing of a cancelled conversation comes back
        W.post(cnt[3], history);
    }                                                                    // (destroyed with a job under way)
    report("T6: the worker's result is the model's; a cancelled job never comes back", ok);

    // ---- nc topics
    ModelConfig mc;
    mc.n_blocks = 4; mc.n_moe = 2; mc.n_experts = 16; mc.top_k = 3;
    mc.blocks.resize(4);
    mc.blocks[1].moe_ord = 0;
    mc.blocks[3].moe_ord = 1;
    std::vector<i32> rl;
    for (int t = 0; t < 5; t++) for (int o = 0; o < 2; o++) { rl.push_back(o ? 3 : 1); for (int j = 0; j < 3; j++) rl.push_back(t == 0 ? 15 - j : j == 0 ? o : j == 1 ? 4 + t : 10); }
    std::vector<u8> raw(rl.size() * 4);
    memcpy(raw.data(), rl.data(), raw.size());
    write_all(dir + "/t_topics.rlog", raw);
    ok = make_library(mc, 99, {dir + "/t_topics.rlog", dir + "/t_topics.rlog"}, bad) == 0;
    LibraryPtr k = load(bad, 2, 16, 99, &why);
    ok = ok && k && k->rows == 2;
    if (ok) for (int r = 0; r < 2; r++) for (int o = 0; o < 2; o++) for (int e = 0; e < 16; e++)
        ok &= k->q[(size_t)(r * 32 + o * 16 + e)] == (e == o || e == 10 ? 255 : e >= 5 && e <= 8 ? 128 : 0);        // every token; one token of four: sqrt = 0.5
    report("T7: recorded routing becomes a row, without its first token", ok);

    // ---- the shipped library: Mistral 5 Nano, 143 texts; damaged or cut it is refused, and so by another checkpoint
    char me[MAX_PATH] = "";
    GetModuleFileNameA(nullptr, me, MAX_PATH);
    std::string root = me;
    for (int i = 0; i < 2; i++) root = root.substr(0, root.find_last_of("\\/"));
    const std::string shipped = root + "\\assets\\experts-topics.bin";
    const u64 nano = 0x47fbbe6b05bf0f99ull;                              // Tiers::identity() of the official checkpoint
    k = load(shipped, 28, 512, nano, &why);
    ok = k && k->rows == 143;
    if (ok) {
        const std::vector<u8> file = read_all(shipped);
        std::string w[4];
        auto cut = file;
        cut.resize(file.size() / 2);
        write_all(bad, cut);
        ok = !load(bad, 28, 512, nano, &w[0]);
        auto dam = file;
        dam[file.size() / 2] ^= 1;
        write_all(bad, dam);
        ok = ok && !load(bad, 28, 512, nano, &w[1]) && !load(shipped, 28, 512, nano + 1, &w[2]) && !load(shipped + ".none", 28, 512, nano, &w[3]);
        why = w[0] + "; " + w[1] + "; " + w[2] + "; " + w[3];
        // a rate per text: no row is empty, and ten experts per token and block were used
        for (int r = 0; r < k->rows; r++) for (int o = 0; o < 28; o++) {
            double sum = 0;
            for (int e = 0; e < 512; e++) sum += std::pow(k->q[((size_t)r * 28 + (size_t)o) * 512 + (size_t)e] / 255.0, 2);
            ok &= std::fabs(sum - 10) < 0.2;
        }
    }
    report("T8: the shipped library is whole; cut, damaged, foreign or missing it is refused", ok, "(" + why + ")");

    // ---- where nc looks for it: beside nc.exe, assets\, data\ of the project folder, data\ beside nc.exe
    const std::string base = dir + "\\place", exe = base + "\\dist", name = "experts-topics.bin";
    const std::string at[4] = {exe + "\\" + name, base + "\\assets\\" + name, base + "\\data\\" + name, exe + "\\data\\" + name};
    for (const std::string& d : {base, exe, base + "\\assets", base + "\\data", exe + "\\data"}) CreateDirectoryA(d.c_str(), nullptr);
    for (const std::string& f : at) write_all(f, {1});
    ok = program_file(exe, "off", name).empty() && program_file(exe, "D:\\my.bin", name) == "D:\\my.bin";
    for (const std::string& f : at) { ok &= program_file(exe, "auto", name) == f; DeleteFileA(f.c_str()); }
    ok &= program_file(exe, "auto", name).empty();
    for (const std::string& d : {exe + "\\data", base + "\\data", base + "\\assets", exe, base}) RemoveDirectoryA(d.c_str());
    report("T9: found beside nc.exe first, then in assets, then in data; off and a path of one's own", ok);
    for (const std::string& f : {path, bad, dir + "/t_topics.rlog"}) DeleteFileA(f.c_str());
    printf(g_fails ? "ALL: FAIL (%d)\n" : "ALL: PASS\n", g_fails);
    return g_fails ? 1 : 0;
}
