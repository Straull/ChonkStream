// t_guess - the map of nc --warm-guess (src/model/routepred.h): file, refusals, scores against a plain reference. Needs neither the
// model nor a GPU. t_guess.exe [scratch folder]. The reading itself: t_avx2 (Pool::warm), t_tier (Tiers::warm_hint).
#define NOMINMAX
#include <windows.h>

#include "../src/model/routepred.h"

#include <functional>
#include <random>

using namespace nc;
using G = RoutePred;

static int g_fails = 0;
static void report(const char* name, bool ok, const std::string& detail = "") {
    printf("%-74s %s %s\n", name, ok ? "PASS" : "FAIL", detail.c_str());
    fflush(stdout);
    if (!ok) g_fails++;
}
static void write_all(const std::string& p, const std::vector<u8>& v) {
    FILE* f = fopen(p.c_str(), "wb");
    if (!f || fwrite(v.data(), 1, v.size(), f) != v.size()) die("cannot write %s", p.c_str());
    fclose(f);
}

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : ".", path = dir + "/t_guess.bin";
    CreateDirectoryA(dir.c_str(), nullptr);
    std::mt19937_64 rg(11);
    auto unit = [&] { return (f32)((double)(rg() % 2000001) / 1e6 - 1.0); };
    const int R = 32;
    std::vector<u8> file;
    auto put = [&](const void* p, size_t n) { file.insert(file.end(), (const u8*)p, (const u8*)p + n); };
    put("WMP1", 4);
    put(&R, 4);
    std::vector<f32> dense((size_t)G::E + (size_t)(G::H + G::E) * R);
    for (f32& x : dense) x = .1f * unit();
    put(dense.data(), dense.size() * 4);
    for (int o = 0; o < G::O - 1; o++) {
        std::unique_ptr<G::Ord> t(new G::Ord);
        for (f32& x : t->c) x = unit();
        for (f32& x : t->sc) x = .01f * (1.5f + unit());
        for (auto& m : t->w) for (auto& r : m) for (signed char& x : r) x = (signed char)(rg() % 255) - 127;
        put(t.get(), sizeof *t);
    }
    write_all(path, file);

    std::string why;
    {
        std::unique_ptr<G> g(new G);
        report("a whole file is taken", g->load(path, &why), why);
        // one token through every block, twice; the reference is the formula in doubles
        const f32* U = dense.data() + G::E;
        const f32* Pm = U + (size_t)G::H * R;
        std::vector<f32> emb((size_t)G::H), q((size_t)G::E);
        std::vector<std::vector<double>> use((size_t)G::O, std::vector<double>((size_t)G::E, 0.0)), prev = use;
        std::vector<std::array<int, G::K>> ids((size_t)G::O);
        double worst = 0;
        for (int step = 0; step < 2; step++) {
            for (f32& x : emb) x = unit();
            for (int o = 0; o < G::O; o++) {
                std::vector<double> want((size_t)G::E);
                const f32* s;
                if (o == 0) {
                    std::vector<double> z((size_t)R, 0.0);
                    for (int h = 0; h < G::H; h++) for (int r = 0; r < R; r++) z[(size_t)r] += (double)emb[(size_t)h] * U[(size_t)h * R + r];
                    for (int e = 0; e < G::E; e++) {
                        want[(size_t)e] = dense[(size_t)e];
                        for (int r = 0; r < R; r++) want[(size_t)e] += z[(size_t)r] * Pm[(size_t)r * G::E + e];
                        if (step) for (int i : ids[0]) want[(size_t)e] += i == e ? .3 : 0.0;       // the same token again
                    }
                    s = g->first(77, emb.data());
                } else {
                    for (f32& x : q) x = 5.f * unit();
                    const G::Ord& t = g->t[(size_t)o - 1];
                    std::vector<f32> sorted = q;
                    std::sort(sorted.begin(), sorted.end(), std::greater<f32>());
                    for (int e = 0; e < G::E; e++) {
                        double v = t.c[e];
                        for (int i = 0; i < G::E; i++) if (q[(size_t)i] > sorted[G::NV]) v += (double)t.sc[0] * (q[(size_t)i] - sorted[G::NV]) * t.w[0][i][e];
                        for (int d = 1; d <= 2 && o - 1 - d >= 0; d++) for (int i : ids[(size_t)(o - 1 - d)]) v += (double)t.sc[d] * t.w[d][i][e];
                        want[(size_t)e] = v;
                    }
                    s = g->next(o - 1, q.data());
                }
                for (int e = 0; e < G::E; e++) worst = std::max(worst, std::fabs(want[(size_t)e] + .15 * prev[(size_t)o][(size_t)e] + .6 * use[(size_t)o][(size_t)e] - s[e]));
                for (int i = 0; i < G::K; i++) ids[(size_t)o][(size_t)i] = (int)((rg() % 51) + 51 * (u64)i);
                for (int e = 0; e < G::E; e++) { use[(size_t)o][(size_t)e] *= .98; prev[(size_t)o][(size_t)e] = 0; }
                for (int i : ids[(size_t)o]) { use[(size_t)o][(size_t)i] += .02; prev[(size_t)o][(size_t)i] = 1; }
                g->note(o, ids[(size_t)o].data());
            }
        }
        // steps of two tokens: row 1 must score like a token of its own with the history from before the step, and count only when kept
        bool same = true;
        for (int step = 0; step < 4; step++) {
            std::unique_ptr<G> a(new G(*g)), b(new G(*g));
            std::vector<f32> e2((size_t)G::H), q2((size_t)G::E);
            for (f32& x : emb) x = unit();
            for (f32& x : e2) x = unit();
            for (int o = 0; o < G::O; o++) {
                for (f32& x : q) x = 5.f * unit();
                for (f32& x : q2) x = 5.f * unit();
                const f32* sa = o ? a->next(o - 1, q.data()) : a->first(78, emb.data());
                const f32* sb = o ? b->next(o - 1, q2.data()) : b->first(79 + step % 2, e2.data());
                if (o) { g->next(o - 1, q.data()); g->next(o - 1, q2.data(), 1); }
                else { g->first(78, emb.data()); g->first(79 + step % 2, e2.data(), 1); }
                const f32* s = g->either();
                for (int e = 0; e < G::E; e++) same &= s[e] == std::max(sa[e], sb[e]);
                int i0[G::K], i1[G::K];
                for (int i = 0; i < G::K; i++) { i0[i] = (int)(rg() % 51) + 51 * i; i1[i] = (int)(rg() % 51) + 51 * i; }
                a->note(o, i0);
                b->note(o, i1);
                g->note(o, i0);
                g->note(o, i1, 1);
            }
            if (step % 2) {                                     // kept: as if its token had run alone after the first one
                g->keep();
                a->token[0] = 80;
                for (int o = 0; o < G::O; o++) { int id[G::K]; for (int i = 0; i < G::K; i++) id[i] = b->ids[0][o][i]; a->note(o, id); }
            }
            same &= a->ew == g->ew && a->prev == g->prev && a->seen == g->seen;
        }
        report("steps of two tokens, the second one dropped or kept", same);
        report("scores of two tokens, 28 blocks, against the formula in doubles", worst < 1e-4, strf("largest difference %.1e", worst));
    }
    auto refused = [&](const char* name, const std::string& p) { std::unique_ptr<G> g(new G); why.clear(); const bool ok = !g->load(p, &why) && !why.empty(); report(name, ok, "(" + why + ")"); };
    refused("no such file", dir + "/none.bin");
    auto with = [&](const char* name, const std::function<void(std::vector<u8>&)>& f) { std::vector<u8> v = file; f(v); write_all(path, v); refused(name, path); };
    with("an empty file", [](std::vector<u8>& v) { v.clear(); });
    with("cut short", [](std::vector<u8>& v) { v.resize(v.size() / 2); });
    with("one byte too long", [](std::vector<u8>& v) { v.push_back(0); });
    with("another first word", [](std::vector<u8>& v) { v[0] ^= 1; });
    with("a rank that is not possible", [](std::vector<u8>& v) { v[4] = 33; });
    with("not a number among the constants", [](std::vector<u8>& v) { memset(v.data() + 8 + 40, 0xFF, 4); });
    with("infinity among the scales of the last block", [&](std::vector<u8>& v) { const f32 x = INFINITY; memcpy(v.data() + v.size() - sizeof(G::Ord) + offsetof(G::Ord, sc), &x, 4); });
    remove(path.c_str());
    printf("ALL: %s\n", g_fails ? "FAIL" : "PASS");
    return g_fails ? 1 : 0;
}
