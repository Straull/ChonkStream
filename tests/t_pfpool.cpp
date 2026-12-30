// t_pfpool.cpp - the host routing threads of the ingestion pass (nc::prefill::RoutePool, src/prefill/pf_pool.h): every part runs
// exactly once, a call returns only when all are done, calls with changing numbers of parts, an exception on the calling thread,
// threads only when needed, and the time of a call against starting threads each time. No GPU, no model.
//   build: & .\build.ps1 t_pfpool   ->  build\t_pfpool.exe      prints "ALL: PASS"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <thread>
#include <vector>

#include "prefill/pf_pool.h"

using nc::prefill::RoutePool;

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                                                \
    do {                                                                             \
        g_checks++;                                                                  \
        if (!(c)) { g_fail++; printf("  FAIL line %d: %s | ", __LINE__, #c); printf(__VA_ARGS__); printf("\n"); } \
    } while (0)

// rows split as prefill.cpp splits them; plain ints, so a part that is missing, doubled or late shows
static bool rows_ok(RoutePool& p, int parts, int n, int salt) {
    std::vector<int> out((size_t)n, 0);
    p.run(parts, [&](int t, int step) { for (int i = t; i < n; i += step) out[(size_t)i] += i ^ salt; });
    for (int i = 0; i < n; i++) if (out[(size_t)i] != (i ^ salt)) return false;
    return true;
}

int main() {
    {
        RoutePool p;
        CHECK(p.threads() == 0, "a new pool has %d threads", p.threads());
        const std::thread::id me = std::this_thread::get_id();
        bool here = false;
        p.run(1, [&](int t, int n) { here = t == 0 && n == 1 && std::this_thread::get_id() == me; });
        CHECK(here && p.threads() == 0, "one part runs here and starts no thread");
        p.run(6, [&](int t, int) { if (t == 0) here = std::this_thread::get_id() == me; });
        CHECK(here && p.threads() == 5, "six parts: %d threads", p.threads());
        p.run(3, [](int, int) {});
        CHECK(p.threads() == 5, "fewer parts start nothing: %d", p.threads());
    }
    {
        RoutePool p;
        int bad = 0;
        for (int r = 0; r < 20000; r++) bad += !rows_ok(p, 1 + r * 7 % 9, 64 + r % 65, r);
        CHECK(bad == 0, "%d of 20000 calls with changing parts were wrong", bad);
        bad = 0;
        for (int r = 0; r < 50; r++) bad += !rows_ok(p, 6, 200000, r);
        CHECK(bad == 0, "%d of 50 long calls were wrong", bad);
    }
    {
        RoutePool p;
        for (int r = 0; r < 200; r++) {
            std::atomic<int> done{0};
            bool caught = false;
            try {
                p.run(4, [&](int t, int) {
                    if (t == 0) throw std::runtime_error("part 0");
                    std::this_thread::yield();
                    done++;
                });
            } catch (const std::runtime_error&) { caught = true; }
            if (!caught || done != 3) { CHECK(false, "call %d: caught %d, %d other parts done", r, (int)caught, done.load()); break; }
        }
        CHECK(rows_ok(p, 4, 1000, 1), "the pool works after an exception");
    }
    for (int r = 0; r < 300; r++) { RoutePool p; if (!rows_ok(p, 2 + r % 6, 100, r)) { CHECK(false, "pool %d", r); break; } }     // start, one call, end
    {   // information, not a check: what a call costs with next to no work
        const int N = 2000;
        std::atomic<int> x{0};
        const auto us = [&](auto&& f) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < N; i++) f();
            return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / N;
        };
        RoutePool p;
        const double a = us([&] { std::vector<std::thread> th; for (int t = 0; t < 6; t++) th.emplace_back([&] { x++; }); for (auto& q : th) q.join(); });
        const double b = us([&] { p.run(6, [&](int, int) { x++; }); });
        CHECK(x == 12 * N, "%d parts ran", x.load());
        printf("six parts: %.1f us with threads started each time, %.1f us with the pool\n", a, b);
    }
    printf("%d checks, %d failed\n", g_checks, g_fail);
    printf(g_fail ? "ALL: FAIL\n" : "ALL: PASS\n");
    return g_fail ? 1 : 0;
}
