// t_graph - launches replayed as CUDA graphs (src/gpu/graph.h) against the same launches one by one. Needs a GPU, a few MB of VRAM.
//   t_graph [--gap]     --gap: also the time of a chain of small kernels both ways (measurement)
#include "../src/gpu/graph.h"
#include "../src/gpu/small.h"

#include <cstdio>
#include <cstring>

using namespace nc;
using gpu::dptr;

static int g_checks = 0, g_fails = 0;
template <class... A> static void check(bool ok, const char* f, A... a) {
    g_checks++;
    if (!ok) g_fails++;
    printf("  %s  %s\n", ok ? "ok  " : "FAIL", strf(f, a...).c_str());
}

static const char* KS = R"KS(
struct Odd { unsigned long long k; unsigned a; unsigned char b, c; };      // 16 bytes, two of them padding
extern "C" __global__ void step1(unsigned* y, int n, unsigned mul, unsigned add) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = y[i] * mul + add + i;
}
extern "C" __global__ void step2(unsigned* y, unsigned char s, Odd o, const unsigned* x, int n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = (y[i] ^ (unsigned)(o.k >> s)) + x[i] * o.a + o.b * 3 + o.c;
}
extern "C" __global__ void hold(const volatile unsigned* bell, unsigned want, unsigned* out) {        // at most a few ms
    unsigned ok = 0;
    for (int i = 0; i < 20000 && !ok; i++) ok = (int)(*bell - want) >= 0;
    *out = ok;
}
)KS";
struct Odd { u64 k; u32 a; u8 b, c; };

struct K { gpu::Fn s1, s2, hold; dptr y, x, z, ok; int n; volatile u32* bell; dptr bell_d; u32 seq = 0; };

// one "block": 12 launches whose result depends on their order; what varies with `it` is arguments, sizes, and at some iterations a
// copy, an event or another stream in the middle
static void block(const K& k, int it) {
    int n = k.n;
    for (int j = 0; j < 6; j++) {
        u32 mul = (u32)(2 * j + 3 + (j == 2 ? 2 * it : 0)), add = (u32)(j == 4 ? it * 77 : j);
        dptr y = k.y, x = k.x;
        const u32 bs = j == 3 && it % 5 == 4 ? 128 : 256;                       // block and grid sizes change
        gpu::launch1(k.s1, (u32)((n + (int)bs - 1) / (int)bs), bs, y, n, mul, add);
        if (it % 7 == 3 && j == 2) gpu::copy(k.x, k.y, 4096);
        if (it % 7 == 5 && j == 3) gpu::fill8(k.x + 1024, (u8)it, 512);
        Odd o;
        memset(&o, it, sizeof o);                                              // the padding differs too
        o.k = 0x9E3779B97F4A7C15ull * (u64)(j + 1 + (j == 1 ? it : 0));
        o.a = (u32)j + 1;
        o.b = (u8)j;
        o.c = (u8)(it & 1);
        u8 s = (u8)(j * 3);
        gpu::launch1(it % 11 == 10 && j == 5 ? k.s1 : k.s2, (u32)((n + 255) / 256), 256u, y, s, o, x, n);
    }
}

static u64 digest(const K& k) {
    std::vector<u32> v((size_t)k.n * 2);
    gpu::sync();
    gpu::download(v.data(), k.y, (size_t)k.n * 4);
    gpu::download(v.data() + k.n, k.x, (size_t)k.n * 4);
    u64 h = 0xCBF29CE484222325ull;
    for (u32 w : v) h = (h ^ w) * 0x100000001B3ull;
    return h;
}
static void start(const K& k) { gpu::fill8(k.y, 1, (size_t)k.n * 4); gpu::fill8(k.x, 2, (size_t)k.n * 4); }

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const bool gap = argc > 1 && !strcmp(argv[1], "--gap");
    gpu::init();
    std::string why;
    if (!gpu::graphs_available(&why)) { printf("no graphs here: %s\n", why.c_str()); return 0; }
    gpu::Module* m = gpu::compile("t_graph", KS);
    K k;
    k.n = 100000;
    k.s1 = gpu::function(m, "step1"); k.s2 = gpu::function(m, "step2"); k.hold = gpu::function(m, "hold");
    k.y = gpu::alloc((size_t)k.n * 4); k.x = gpu::alloc((size_t)k.n * 4); k.z = gpu::alloc((size_t)k.n * 4); k.ok = gpu::alloc(4);
    k.bell = (volatile u32*)gpu::alloc_mapped(64, &k.bell_d);
    *k.bell = 0;
    const int N = 60;

    start(k);
    for (int i = 0; i < N; i++) block(k, i);
    const u64 want = digest(k);
    auto run = [&](const char* name, bool built) {
        const gpu::GraphStats a = gpu::graph_stats();
        start(k);
        for (int i = 0; i < N; i++) { gpu::GraphScope s(true, (u32)(i % 3)); block(k, i); }
        const u64 got = digest(k);
        const gpu::GraphStats b = gpu::graph_stats();
        check(got == want && (b.launched > a.launched) == built, "%s: %llu graphs built, launched %llu times with %llu kernels, %llu updated, %llu alone", name,
              (unsigned long long)(b.built - a.built), (unsigned long long)(b.launched - a.launched), (unsigned long long)(b.nodes - a.nodes),
              (unsigned long long)(b.updated - a.updated), (unsigned long long)(b.single - a.single));
    };
    run("changing arguments, sizes, functions, copies in between", true);
    run("again, with the graphs of the first time", true);
    gpu::graphs_clear();
    run("after graphs_clear", true);
    {
        gpu::Stream s = gpu::stream_create();
        gpu::Event e = gpu::event_create(), f = gpu::event_create();
        start(k);
        gpu::record(e);
        gpu::stream_wait(s, e);
        const gpu::GraphStats a = gpu::graph_stats();
        for (int i = 0; i < N; i++) {                                          // odd blocks on a second stream, ordered by events
            gpu::GraphScope g(true, 9);
            if (i & 1) {
                gpu::record(e);
                gpu::stream_wait(s, e);
                { gpu::StreamScope sc(s); block(k, i); gpu::record(f); }
                gpu::stream_wait(nullptr, f);
            } else block(k, i);
        }
        check(digest(k) == want && gpu::graph_stats().launched > a.launched, "two streams ordered by events, one scope for both");
        gpu::event_destroy(e); gpu::event_destroy(f);
        gpu::stream_destroy(s);
    }
    // a side branch behind a gate that waits for the host, which waits for the main sequence. Reference: no scope, the gate open
    u64 ref[8] = {};
    for (int mode = 0; mode < 3; mode++) {               // 0 the reference, 1 graphs, 2 the first graph refused
        gpu::graphs_clear(true);
        gpu::graph_tune.fail_at = mode == 2;
        int bad = 0;
        for (int i = 0; i < 8; i++) {
            start(k);
            gpu::fill8(k.z, 3, (size_t)k.n * 4);
            gpu::sync();
            u32 want_bell = ++k.seq, mul = 5, add = (u32)i, shut = 0;
            int n = k.n;
            u32 g = (u32)((n + 255) / 256);
            Odd o{0x123456789ull, 7, 1, 2};
            u8 sh = 3;
            dptr x = k.x, y = k.y, z = k.z;
            if (!mode) *k.bell = want_bell;
            {
                gpu::GraphScope s(mode > 0, 20);
                gpu::launch1(k.s1, g, 256u, x, n, mul, add);       // x: read by both sides
                gpu::graph_fork();
                block(k, 21);                                      // (no cut in this one; writes y only)
                {
                    gpu::GraphSide side;
                    gpu::launch1(k.hold, 1, 32u, k.bell_d, want_bell, k.ok);
                    gpu::launch1(k.s1, g, 256u, z, n, add, mul);
                    gpu::launch1(k.s2, g, 256u, z, sh, o, x, n);
                }
                gpu::launch1(k.s1, g, 256u, y, n, mul, add);
                gpu::flush();
                *k.bell = want_bell;
                gpu::launch1(k.s2, g, 256u, y, sh, o, z, n);       // behind both
            }
            gpu::sync();
            gpu::download(&shut, k.ok, 4);
            const u64 h = digest(k);
            if (!mode) ref[i] = h;
            bad += shut != 1 || h != ref[i];
        }
        if (mode) check(!bad && gpu::graphs_available() == (mode == 1), "a side branch whose gate the host opens, %s", mode == 1 ? "in a graph" : "the graph refused: launched one by one");
    }
    // two blocks in one graph: two branches that the next block's first kernel waits for, one that only the end waits for, whose gate and
    // the first branch's gates the host opens in the order of the stream
    for (int mode = 0; mode < 3; mode++) {
        gpu::graphs_clear(true);
        gpu::graph_tune.fail_at = mode == 2;
        dptr oks = gpu::alloc(16);
        int bad = 0;
        for (int i = 0; i < 8; i++) {
            start(k);
            gpu::fill8(k.z, 3, (size_t)k.n * 4);
            gpu::sync();
            const u32 bell0 = k.seq + 1;
            k.seq += 3;
            if (!mode) *k.bell = k.seq;
            int n = k.n, half = n / 2, one = 1;
            const u32 g = (u32)((n + 255) / 256), g2 = (u32)((half + 255) / 256);
            u32 mul = 5, add = (u32)i;
            const Odd o{0x123456789ull, 7, 1, 2};
            const u8 sh = 3;
            const dptr spare = oks + 12;
            dptr x = k.x, y = k.y, z = k.z, z2 = k.z + (dptr)half * 4;
            {
                gpu::GraphScope s(mode > 0, 21);
                gpu::launch1(k.s1, g, 256u, x, n, mul, add);
                for (int b = 0; b < 2; b++) {
                    gpu::graph_fork();
                    gpu::launch1(k.s1, g, 256u, y, n, mul, add);
                    if (gpu::graph_open()) {
                        gpu::GraphAside apart(true);
                        gpu::launch1(k.s1, 1u, 32u, spare, one, mul, add);       // (nobody reads it)
                    }
                    {
                        gpu::GraphSide side;                                      // beside the launch above
                        const u32 w = bell0 + (u32)b;
                        dptr at = oks + (dptr)b * 4;
                        gpu::launch1(k.hold, 1, 32u, k.bell_d, w, at);
                        gpu::launch1(k.s2, g2, 256u, z, sh, o, x, half);
                    }
                    gpu::launch1(k.s2, g, 256u, y, sh, o, x, n);
                    {
                        gpu::GraphSide side(gpu::Side::here);                     // reads y, which nothing changes before the join
                        gpu::launch1(k.s2, g2, 256u, z2, sh, o, y, half);
                    }
                    gpu::launch1(k.s1, 1u, 32u, k.ok, one, mul, add);
                    if (b == 0) {
                        gpu::GraphSide side(gpu::Side::loose);
                        const u32 w = bell0 + 2;
                        dptr at = oks + 8;
                        gpu::launch1(k.hold, 1, 32u, k.bell_d, w, at);
                    }
                    gpu::graph_join();
                    gpu::launch1(k.s2, g, 256u, y, sh, o, z, n);                  // needs both halves of z
                    gpu::launch1(k.s1, g, 256u, x, n, mul, add);
                }
                gpu::flush();
                *k.bell = k.seq;
            }
            gpu::sync();
            u32 shut[3];
            gpu::download(shut, oks, 12);
            const std::vector<u32> zz = gpu::download_vec<u32>(z, (size_t)n);
            u64 h = digest(k);
            for (u32 v : zz) h = (h ^ v) * 0x100000001B3ull;
            if (!mode) ref[i] = h;
            bad += shut[0] != 1 || shut[1] != 1 || shut[2] != 1 || h != ref[i];
        }
        gpu::release(oks);
        if (mode) check(!bad, "two blocks with branches that meet at the next block, %s", mode == 1 ? "in one graph" : "launched one by one");
    }
    // launches that belong to no sequence: only inside a graph, beside it, and the sequence is the same with and without them
    for (int mode = 0; mode < 3; mode++) {               // 0 the reference, 1 graphs, 2 the first graph refused
        gpu::graphs_clear(true);
        gpu::graph_tune.fail_at = mode == 2;
        const gpu::GraphStats a = gpu::graph_stats();
        int bad = 0;
        u32 marks = 0;
        gpu::fill8(k.ok, 0, 4);
        for (int i = 0; i < 8; i++) {
            start(k);
            {
                gpu::GraphScope s(mode > 0, 30);
                const gpu::L2Range r[2] = {{k.y, (size_t)k.n * 4 & ~(size_t)31, 1u << 20, 1u << 20}, {k.z, 128 * 100, 128, 256 * 4}};
                gpu::read_aside(r, 2);
                if (gpu::graph_open()) {
                    gpu::GraphAside apart;
                    int one = 1;
                    u32 mul = 1, add = 1;
                    gpu::launch1(k.s1, 1u, 32u, k.ok, one, mul, add);          // counts itself
                }
                block(k, 21);
            }
            const u64 h = digest(k);
            if (!mode) ref[i] = h;
            bad += h != ref[i];
        }
        gpu::download(&marks, k.ok, 4);
        const u64 aside = gpu::graph_stats().aside - a.aside;
        if (mode) check(!bad && marks == (mode == 1 ? 7u : 0u) && aside == 2 * marks, "kernels aside, %s: %u of 8 batches had them", mode == 1 ? "graphs" : "the graph refused", marks);
        else check(!aside, "read_aside outside a scope does nothing");
    }
    gpu::graphs_clear(true);
    gpu::graph_tune.fail_at = 2;
    run("the second graph refused", true);
    check(!gpu::graphs_available(&why), "then no graphs any more (%s)", why.c_str());
    run("and all goes on without them", false);
    gpu::graphs_clear(true);
    gpu::graph_tune.max_variants = 1;
    run("one graph per key at most", true);
    gpu::graph_tune.max_variants = 24;
    for (int nk : {2, 8, 24, 96}) {   // the memory of many graphs, and the ledger (gpu::device_bytes)
        gpu::graphs_clear(true);
        gpu::sync();
        const u64 held = gpu::device_bytes(), built = gpu::graph_stats().built;
        const size_t f0 = gpu::mem_free();
        const int NG = 160;
        for (int r = 0; r < 3; r++)
            for (int q = 0; q < NG; q++) {
                gpu::GraphScope s(true, (u32)(1000 * nk + q));
                for (int i = 0; i < nk; i++) { int w = 256; u32 a = 3, b = (u32)q; gpu::launch1(k.s1, 1u, 256u, k.y, w, a, b); }
            }
        gpu::sync();
        const size_t f1 = gpu::mem_free();
        const u64 grown = gpu::device_bytes() - held, n = gpu::graph_stats().built - built;
        gpu::graphs_clear();
        printf("  %llu graphs of %d kernels: %.1f MB less by cuMemGetInfo, %.1f MB counted\n", (unsigned long long)n, nk, ((double)f0 - (double)f1) / 1048576.0, grown / 1048576.0);
        check(n == (u64)NG && grown > 0 && gpu::device_bytes() == held, "graphs_clear gives back what was counted");
    }
    {   // more sequences than graph_tune.max_graphs: the oldest make room, the results stay
        gpu::graphs_clear(true);
        gpu::graph_tune.max_graphs = 6;
        gpu::graph_tune.keep_launches = 4;
        const u64 held = gpu::device_bytes(), dropped = gpu::graph_stats().dropped;
        run("at most 6 graphs", true);
        const u64 d = gpu::graph_stats().dropped - dropped, most = gpu::device_bytes() - held;
        gpu::graphs_clear(true);
        gpu::graph_tune.max_graphs = 384;
        gpu::graph_tune.max_bytes = 600 << 10;
        run("at most 600 KB of graphs", true);
        const long long kept = gpu::graph_stats().bytes;
        gpu::graphs_clear(true);
        check(kept > 200 << 10 && kept <= 600 << 10 && gpu::graph_stats().bytes == 0 && gpu::graph_stats().exist == 0, "%lld KB of them at the end", kept >> 10);
        gpu::graph_tune.max_bytes = 64ll << 20;
        const u64 one = gpu::device_bytes();
        { for (int i = 0; i < 2; i++) { gpu::GraphScope s(true, 7); block(k, 0); } }
        check(d > 0 && most <= 6 * (gpu::device_bytes() - one) && one == held, "%llu graphs made room for others", (unsigned long long)d);
        gpu::graph_tune.keep_launches = 10000;
    }
    if (gap)
        for (int n : {4, 12, 24})
            for (int g = 0; g < 2; g++) {
                double best = 1e9;
                for (int r = 0; r < 30; r++) {
                    int w = 256;
                    u32 a = 3, b = 1;
                    gpu::sync();
                    Timer t;
                    for (int q = 0; q < 20; q++) { gpu::GraphScope s(g, 40u + (u32)n); for (int i = 0; i < n; i++) gpu::launch1(k.s1, 1u, 256u, k.y, w, a, b); }
                    gpu::sync();
                    best = std::min(best, t.sec());
                }
                printf("  %d kernels %s: %.2f us per kernel\n", n, g ? "in a graph" : "one by one", 1e6 * best / (20.0 * n));
            }
    gpu::sync();
    printf("%d checks, %d failed\nALL: %s\n", g_checks, g_fails, g_fails ? "FAIL" : "PASS");
    return g_fails ? 1 : 0;
}
