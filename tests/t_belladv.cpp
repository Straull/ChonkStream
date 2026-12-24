// t_belladv.cpp — adversarial tests of the doorbell with queue-ahead (EngineOptions::bell, gpu::moe_sum_rmsnorm_gated,
// the conditional launches of src/gpu/cuda.h). It shares nothing with tests/t_engine.cpp but the public interfaces and
// takes its references from outside the doorbell path: host arithmetic, the kernels without a gate, ref/ncref.py and
// the engine with the doorbell off. Tiny synthetic checkpoints only (well under 500 MB of VRAM / 1 GB of RAM).
//
//   K   THE GATE KERNEL ALONE. The routed sum z against fp32 host arithmetic (bit for bit) and the normalised row
//       against the kernel without a gate (bit for bit) and a double-precision reference; a doorbell written before the
//       launch; a doorbell written by another thread 0 .. 3 ms after the launch, with CPU rows that are filled only then
//       (the kernel must read the rows written while it was already running); never written, for limits of 1 us to
//       100 ms (nothing written, the outcome words say "given up", the GPU time waited is the limit); a wrong gate
//       number in the doorbell; a release that races with the limit (every outcome must be one of the two complete
//       ones). Conditional launches: with the run-if word at 0 (or any value but 1) the stream writes of residual /
//       residual_n and the readback do nothing at all, with 1 they give the bytes of the unconditional launch, a
//       read-only pass always runs. The gate whose mask and weights come from host memory (moe_sum_rmsnorm_chained): four of them queued
//       at once and released one after the other, given up in the middle by the limit or by a higher number in the bell; the product
//       with 4-bit weights (hint_mv) against host arithmetic.
//   L   OTHER BLOCK LAYOUTS than the one of the default tiny checkpoint (a dense feed-forward block between two MoE
//       blocks, MoE first / last / consecutive, consecutive attention blocks, an attention block without feed-forward
//       and two plain blocks in a row between MoE blocks; dense and sparse attention): checkpoints written with
//       ref/make_tiny.py's generator, golden logits from ref/ncref.py. Doorbell off against ncref (tolerance); then,
//       against the doorbell off, bit for bit: on; every gate never released; every second gate never released; a
//       provider that returns late at random against limits of 150 us and 1 us (gates that give up without any fault
//       injection, the release racing with the limit); steps without logits; the option switched between steps.
//   T   THE TIER MANAGER (ExpertProvider::start_y / pending_misses on a RAM arena with SSD misses and speculative reads)
//       against an engine fed by DirectProvider: bit-identical logits with the doorbell off, on, on with slow demand
//       reads against a short limit, and with each block selection.
//   M   TWO ENGINES IN ONE PROCESS, alive together, stepped alternately; an exception thrown with a gate armed in one
//       while the other goes on; the first one continues after reset().
//   N   negative controls: the same comparisons must fail when the kernels behind a gate that gave up ignore the
//       run-if word, when the doorbell is written before the CPU rows, and when a wrong value is planted in a reference.
// Needs NC_ROOT and NC_PY (env.ps1). Prints "ALL: PASS" and returns 0.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdarg>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <thread>

#include "../src/cpu/cpuexp.h"
#include "../src/gpu/cuda.h"
#include "../src/gpu/linear.h"
#include "../src/gpu/small.h"
#include "../src/load/dense.h"
#include "../src/model/direct.h"
#include "../src/model/engine.h"
#include "../src/model/npz.h"
#include "../src/tier/tier.h"
#include "../src/tier/tprov.h"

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
static double now_us() {
    static LARGE_INTEGER f = [] { LARGE_INTEGER x; QueryPerformanceFrequency(&x); return x; }();
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart * 1e6 / (double)f.QuadPart;
}
static void busy_us(double us) { const double t0 = now_us(); while (now_us() - t0 < us) _mm_pause(); }

// ================================================================================================ K: the gate kernel
struct GateRig {
    int n, k;
    gpu::dptr yg = 0, yc_d = 0, gain = 0, z = 0, y = 0, y_ref = 0, run_d = 0, bell_d = 0, res_d = 0, spin_d = 0;
    f32* yc_h = nullptr;
    volatile u32 *bell_h = nullptr, *res_h = nullptr, *spin_h = nullptr;
    std::vector<f32> h_yg, h_gain, w;
    std::mt19937 rng{12345};
    GateRig(int n_, int k_) : n(n_), k(k_) {
        const size_t rows = (size_t)k * (size_t)n;
        yg = gpu::alloc_n<f32>(rows);
        gain = gpu::alloc_n<f32>((size_t)n);
        z = gpu::alloc_n<f32>((size_t)n);
        y = gpu::alloc_n<f32>((size_t)n);
        y_ref = gpu::alloc_n<f32>((size_t)n);
        run_d = gpu::alloc(16);
        yc_h = (f32*)gpu::alloc_mapped(rows * sizeof(f32), &yc_d);
        bell_h = (volatile u32*)gpu::alloc_mapped(64, &bell_d);
        res_h = (volatile u32*)gpu::alloc_mapped(64, &res_d);
        spin_h = (volatile u32*)gpu::alloc_mapped(64, &spin_d);
        *bell_h = 0; *res_h = 0; *spin_h = 0;
        h_yg.resize(rows);
        h_gain.resize((size_t)n);
        w.resize((size_t)k);
        std::uniform_real_distribution<f32> d(-2.0f, 2.0f);
        for (f32& v : h_yg) v = d(rng);
        for (f32& v : h_gain) v = 0.5f + std::fabs(d(rng));
        for (f32& v : w) v = d(rng);
        gpu::upload_vec(yg, h_yg);
        gpu::upload_vec(gain, h_gain);
    }
    ~GateRig() {
        gpu::sync();
        for (gpu::dptr p : {yg, gain, z, y, y_ref, run_d}) gpu::release(p);
        gpu::free_pinned(yc_h);
        gpu::free_pinned((void*)bell_h);
        gpu::free_pinned((void*)res_h);
        gpu::free_pinned((void*)spin_h);
    }
    void fill_cpu_rows() {
        std::uniform_real_distribution<f32> d(-2.0f, 2.0f);
        for (size_t i = 0; i < (size_t)k * (size_t)n; i++) yc_h[i] = d(rng);
    }
    void sentinel() {
        std::vector<f32> s((size_t)n, -777.0f);
        gpu::upload_vec(z, s);
        gpu::upload_vec(y, s);
        u32 two = 2;
        gpu::upload(run_d, &two, 4);
    }
    gpu::Bell bell(u32 limit_us) const {
        gpu::Bell b;
        b.bell_d = bell_d; b.run_d = run_d; b.res_d = res_d; b.limit_us = limit_us; b.sleep_ns = 0;
        return b;
    }
    // z[c] = fl(... fl(fl(0 + fl(w0 x0)) + fl(w1 x1)) ...): products and sums rounded separately, positions in order
    std::vector<f32> host_z(u32 mask) const {
        std::vector<f32> out((size_t)n);
        for (int c = 0; c < n; c++) {
            f32 t = 0.0f;
            for (int i = 0; i < k; i++) {
                const f32 x = ((mask >> i) & 1u) ? h_yg[(size_t)i * n + c] : yc_h[(size_t)i * n + c];
                volatile f32 p = w[(size_t)i] * x;       // no contraction into a fused multiply-add
                volatile f32 s = t + p;
                t = s;
            }
            out[(size_t)c] = t;
        }
        return out;
    }
    // outcome of the launch queued last: 1 released and complete, 0 given up and nothing written, -1 anything else
    int outcome(u32 mask, u32 want, std::string* why) {
        gpu::sync();
        std::vector<f32> gz = gpu::download_vec<f32>(z, (size_t)n), gy = gpu::download_vec<f32>(y, (size_t)n);
        u32 run = 9;
        gpu::download(&run, run_d, 4);
        const u32 res = *res_h;
        bool untouched = true;
        for (int c = 0; c < n; c++) untouched = untouched && gz[(size_t)c] == -777.0f && gy[(size_t)c] == -777.0f;
        if (run == 0 && res == 2u * want + 1u && untouched) return 0;
        if (run == 1 && res == 2u * want) {
            const std::vector<f32> hz = host_z(mask);
            if (memcmp(hz.data(), gz.data(), (size_t)n * 4) != 0) { *why = "z differs from the host sum"; return -1; }
            gpu::moe_sum_rmsnorm(yg, yc_d, mask, w.data(), k, gain, 0, y_ref, n, 1e-5f);
            std::vector<f32> ry = gpu::download_vec<f32>(y_ref, (size_t)n);
            if (memcmp(ry.data(), gy.data(), (size_t)n * 4) != 0) { *why = "y differs from the kernel without a gate"; return -1; }
            double ss = 0;
            for (int c = 0; c < n; c++) ss += (double)hz[(size_t)c] * (double)hz[(size_t)c];
            const double kk = 1.0 / std::sqrt(ss / n + 1e-5);
            for (int c = 0; c < n; c++) {
                const double r = (double)hz[(size_t)c] * kk * (double)h_gain[(size_t)c];
                if (std::fabs(r - (double)gy[(size_t)c]) > 2e-5 * std::max(1.0, std::fabs(r))) { *why = strf("y[%d] = %g, reference %g", c, gy[(size_t)c], r); return -1; }
            }
            return 1;
        }
        *why = strf("inconsistent outcome: run word %u, result word %u (gate %u), outputs %s", run, res, want, untouched ? "untouched" : "written");
        return -1;
    }
};

static void test_gate() {
    printf("K: the gate kernel alone\n");
    for (int n : {32, 768, 3000}) {
        const int k = n == 32 ? 4 : 10;
        GateRig g(n, k);
        const u32 mask = n == 3000 ? 0u : 0x155u & ((1u << k) - 1u);
        std::string why;
        u32 gate = 40;
        // (1) the doorbell already holds the number
        {
            g.fill_cpu_rows();
            g.sentinel();
            *g.bell_h = ++gate;
            gpu::moe_sum_rmsnorm_gated(g.yg, g.yc_d, mask, g.w.data(), k, g.gain, g.z, g.y, n, 1e-5f, g.bell(4000), gate, g.spin_d);
            const int o = g.outcome(mask, gate, &why);
            check(o == 1 && *g.spin_h < 200, "width %d: doorbell written before the launch: released, z = host sum bit for bit, y = ungated kernel (waited %u us)%s%s",
                  n, (unsigned)*g.spin_h, why.empty() ? "" : " — ", why.c_str());
        }
        // (2) written by another thread after a delay; the CPU rows are filled just before the store, after the launch
        {
            int bad = 0, n_rel = 0;
            u32 max_spin = 0;
            for (double delay : {0.0, 30.0, 100.0, 400.0, 1500.0, 3000.0})
                for (int rep = 0; rep < 4; rep++) {
                    g.sentinel();
                    gpu::sync();
                    ++gate;
                    gpu::moe_sum_rmsnorm_gated(g.yg, g.yc_d, mask, g.w.data(), k, g.gain, g.z, g.y, n, 1e-5f, g.bell(20000), gate, g.spin_d);
                    gpu::flush();
                    std::thread th([&] {
                        busy_us(delay);
                        g.fill_cpu_rows();                              // new values: a row read before the release is wrong
                        std::atomic_thread_fence(std::memory_order_release);
                        *g.bell_h = gate;
                    });
                    th.join();
                    why.clear();
                    const int o = g.outcome(mask, gate, &why);
                    if (o != 1) { bad++; printf("    delay %.0f us: outcome %d %s\n", delay, o, why.c_str()); } else n_rel++;
                    max_spin = std::max(max_spin, (u32)*g.spin_h);
                }
            check(bad == 0, "width %d: released 0 .. 3 ms after the launch by another thread, rows written after the launch: %d of 24 complete and exact "
                  "(longest wait %u us)", n, n_rel, max_spin);
        }
        // (3) never written: the limit holds on the GPU clock and nothing is written
        {
            int bad = 0;
            std::string detail;
            for (u32 limit : {1u, 200u, 4000u, 100000u}) {
                if (limit == 100000u && n != 768) continue;
                g.sentinel();
                gpu::sync();
                ++gate;
                const double t0 = now_us();
                gpu::moe_sum_rmsnorm_gated(g.yg, g.yc_d, mask, g.w.data(), k, g.gain, g.z, g.y, n, 1e-5f, g.bell(limit), gate, g.spin_d);
                gpu::sync();
                const double wall = now_us() - t0;
                why.clear();
                const int o = g.outcome(mask, gate, &why);
                const u32 sp = *g.spin_h;
                const bool ok = o == 0 && sp >= limit && sp <= limit + 300 && wall >= (double)limit && wall <= (double)limit + 20000.0;
                if (!ok) bad++;
                detail += strf(" %u us: waited %u, wall %.0f%s;", limit, sp, wall, ok ? "" : " [FAILED]");
            }
            check(bad == 0, "width %d: never released: gives up at the limit, nothing written —%s", n, detail.c_str());
        }
        // (4) another number in the doorbell is not a release
        {
            int bad = 0;
            ++gate;
            for (u32 v : {gate - 1, gate + 1, 2 * gate, 2 * gate + 1, 0u, 0xFFFFFFFFu}) {
                g.sentinel();
                *g.bell_h = v;
                gpu::moe_sum_rmsnorm_gated(g.yg, g.yc_d, mask, g.w.data(), k, g.gain, g.z, g.y, n, 1e-5f, g.bell(300), gate, g.spin_d);
                why.clear();
                if (g.outcome(mask, gate, &why) != 0) bad++;
            }
            check(bad == 0, "width %d: a doorbell that holds another number (g - 1, g + 1, 2 g, 2 g + 1, 0, ~0) never releases gate g", n);
        }
        // (5) the release races with the limit
        {
            int rel = 0, gave = 0, bad = 0;
            std::mt19937 r2(777u + (u32)n);
            for (int i = 0; i < 150; i++) {
                const double delay = 150.0 + (double)(r2() % 300);          // around a 300 us limit
                g.sentinel();
                gpu::sync();
                ++gate;
                gpu::moe_sum_rmsnorm_gated(g.yg, g.yc_d, mask, g.w.data(), k, g.gain, g.z, g.y, n, 1e-5f, g.bell(300), gate, g.spin_d);
                gpu::flush();
                busy_us(delay);
                g.fill_cpu_rows();
                std::atomic_thread_fence(std::memory_order_release);
                *g.bell_h = gate;
                why.clear();
                const int o = g.outcome(mask, gate, &why);
                if (o == 1) rel++; else if (o == 0) gave++; else { bad++; if (bad < 4) printf("    race %d: %s\n", i, why.c_str()); }
            }
            check(bad == 0 && rel > 0 && gave > 0, "width %d: release racing with a 300 us limit, 150 launches: %d released and exact, %d gave up and wrote nothing, "
                  "%d inconsistent", n, rel, gave, bad);
        }
    }
    // ---- gates queued one behind the other before their masks, weights and rows exist
    for (int n : {32, 768, 3000}) {
        const int k = n == 32 ? 4 : 10, N = 4;
        GateRig g(n, k);
        gpu::dptr arg_d = 0, y = gpu::alloc_n<f32>((size_t)N * n);
        u32* arg = (u32*)gpu::alloc_mapped(256, &arg_d);
        const std::vector<f32> sent((size_t)N * n, -777.0f);
        std::mt19937 r3(31u + (u32)n);
        std::uniform_real_distribution<f32> d(-2.0f, 2.0f);
        u32 gate = 100;
        int bad = 0;
        std::string detail;
        for (int stop = 0; stop <= 2 * N; stop++) {        // the gate that is not released: by the limit (0 .. N - 1), by a higher number (N .. 2 N - 1), none
            const int at = stop < 2 * N ? stop % N : N;
            g.sentinel();
            gpu::upload_vec(y, sent);
            u32 one = 1;
            gpu::upload(g.run_d, &one, 4);
            const u32 first = gate + 1;
            for (int i = 0; i < N; i++) {
                gpu::moe_sum_rmsnorm_chained(g.yg, g.yc_d, arg_d, k, g.gain, y + (gpu::dptr)i * n * 4, n, 1e-5f, g.bell(stop < N ? 3000 : 100000), ++gate, g.spin_d);
                gpu::RunIfScope ri(g.run_d);
                gpu::to_host(g.gain, arg_d + 128, 1, g.res_d + 4, gate);           // its flag: the gate was passed
            }
            gpu::flush();
            struct Rel { u32 mask; std::vector<f32> w, rows; };
            std::vector<Rel> rel;
            for (int i = 0; i < at; i++) {
                const u32 mask = r3() & ((1u << k) - 1u);
                g.fill_cpu_rows();
                for (f32& w : g.w) w = d(r3);
                arg[0] = mask;
                memcpy(arg + 1, g.w.data(), (size_t)k * 4);
                std::atomic_thread_fence(std::memory_order_release);
                *g.bell_h = first + (u32)i;
                gpu::spin_u32(g.res_h + 1, first + (u32)i, 2.0);
                rel.push_back({mask, g.w, std::vector<f32>(g.yc_h, g.yc_h + (size_t)k * n)});
            }
            const double t0 = now_us();
            if (stop >= N && stop < 2 * N) *g.bell_h = ++gate;
            gpu::sync();
            const double wall = now_us() - t0;
            const std::vector<f32> got = gpu::download_vec<f32>(y, (size_t)N * n);
            u32 run = 9;
            gpu::download(&run, g.run_d, 4);
            std::vector<std::vector<f32>> want;
            for (const Rel& r : rel) {
                memcpy(g.yc_h, r.rows.data(), r.rows.size() * 4);
                gpu::moe_sum_rmsnorm(g.yg, g.yc_d, r.mask, r.w.data(), k, g.gain, 0, g.y_ref, n, 1e-5f);
                want.push_back(gpu::download_vec<f32>(g.y_ref, (size_t)n));
            }
            bool ok = *g.res_h == 2 * (first + (u32)std::min(at, N - 1)) + (at < N) && run == (at == N) && (stop < N || wall < 20000.0);
            for (int i = 0; i < N; i++) ok = ok && !memcmp(got.data() + (size_t)i * n, i < at ? want[(size_t)i].data() : sent.data(), (size_t)n * 4);
            if (!ok) { bad++; detail += strf(" stop %d: result word %u, run word %u, %.0f us;", stop, (unsigned)*g.res_h, run, wall); }
        }
        check(bad == 0, "width %d: 4 gates queued ahead: each reads its own mask, weights and rows (= the kernel without a gate); when one is not released, by the limit or "
              "a higher number in the bell, it and those behind it write nothing and only it answers%s", n, detail.c_str());
        gpu::free_pinned(arg);
        gpu::release(y);
    }
    // ---- the product with 4-bit weights
    for (int cols : {1024, 3072}) for (int fp8 : {0, 1}) {
        const int rows = 72, used = 64;
        std::mt19937 r4(5u + (u32)cols);
        std::normal_distribution<f32> d(0.0f, 1.0f);
        std::vector<f32> x(2 * (size_t)cols), ref(2 * (size_t)used), W((size_t)rows * cols);
        for (f32& v : x) v = d(r4);
        HostMat m;
        m.kind = fp8 ? MatKind::FP8 : MatKind::BF16;
        m.rows = rows;
        m.cols = cols;
        if (fp8) { m.w.resize(W.size()); m.s.assign(W.size() / 32, 120); } else m.w.resize(2 * W.size());
        for (size_t i = 0; i < W.size(); i++) {
            if (fp8) { m.w[i] = f32_to_e4m3(d(r4)); W[i] = std::ldexp(e4m3_to_f32(m.w[i]), 120 - 127); }
            else { const u16 b = f32_to_bf16(0.01f * d(r4)); memcpy(&m.w[2 * i], &b, 2); W[i] = bf16_to_f32(b); }
        }
        std::vector<u8> h;
        const bool packed = gpu::hint_pack(m, used, h);
        double num = 0, den = 0, slip = 0;
        if (packed) {
            const gpu::dptr hd = gpu::alloc(h.size()), xd = gpu::upload_new(x), yd = gpu::alloc_n<f32>(2 * (size_t)used);
            gpu::upload(hd, h.data(), h.size());
            gpu::hint_mv(hd, used, cols, xd, yd, 2);
            const std::vector<f32> y = gpu::download_vec<f32>(yd, 2 * (size_t)used);
            for (int b = 0; b < 2; b++) {
                f32 mx = 0;
                for (int c = 0; c < cols; c++) mx = std::max(mx, std::fabs(x[(size_t)b * cols + c]));
                for (int r = 0; r < used; r++) {
                    double e = 0;
                    long long q = 0;
                    f32 st;
                    memcpy(&st, &h[(size_t)used * cols / 2 + 4 * (size_t)r], 4);
                    for (int c = 0; c < cols; c++) {
                        const f32 v = x[(size_t)b * cols + c];
                        e += (double)W[(size_t)r * cols + c] * v;
                        const int code = h[(size_t)r * (cols / 2) + c / 2] >> (c & 1 ? 4 : 0) & 15;
                        q += (long long)(code - 8) * (long long)std::nearbyint(v * (127.f / mx));
                    }
                    const double g = y[(size_t)b * used + r], p = (double)q * st * mx / 127.0;
                    slip = std::max(slip, std::fabs(g - p) / (std::fabs(p) + 1e-3 * st));
                    num += (g - e) * (g - e);
                    den += e * e;
                }
            }
            for (gpu::dptr p : {hd, xd, yd}) gpu::release(p);
        }
        check(packed && slip < 1e-5 && num < 0.03 * den, "hint_mv, %d columns, %s: the whole-number sums of the codes (%.1e), squared error %.3f of the product's square", cols, fp8 ? "FP8" : "BF16", slip,
              den > 0 ? num / den : 1.0);
    }
    // ---- conditional launches
    for (int H : {96, 3072}) {
        std::mt19937 rng(99u + (u32)H);
        std::uniform_real_distribution<f32> d(-1.0f, 1.0f);
        std::vector<f32> hS((size_t)3 * H), hu((size_t)H), hu2((size_t)H);
        for (f32& v : hS) v = d(rng);
        for (f32& v : hu) v = d(rng);
        for (f32& v : hu2) v = d(rng);
        const f32 w[3] = {0.7f, -0.3f, 1.1f}, rho[3] = {0.9f, 1.0f, 0.8f};
        gpu::dptr S = gpu::alloc_n<f32>((size_t)3 * H), u = gpu::upload_new(hu), u2 = gpu::upload_new(hu2), run = gpu::alloc(16);
        gpu::dptr o[4];
        for (gpu::dptr& p : o) p = gpu::alloc_n<f32>((size_t)H);
        gpu::Read rd[4];
        for (int i = 0; i < 4; i++) { rd[i].r[0] = 0.2f * (f32)(i + 1); rd[i].r[1] = -0.4f; rd[i].r[2] = 1.0f; rd[i].gain = 0; rd[i].out = o[i]; }
        const std::vector<f32> sent((size_t)H, -777.0f);
        auto prep = [&](u32 word) {
            gpu::upload_vec(S, hS);
            for (gpu::dptr p : o) gpu::upload_vec(p, sent);
            gpu::upload(run, &word, 4);
        };
        auto grab = [&] {
            std::vector<f32> all = gpu::download_vec<f32>(S, (size_t)3 * H);
            for (gpu::dptr p : o) { std::vector<f32> x = gpu::download_vec<f32>(p, (size_t)H); all.insert(all.end(), x.begin(), x.end()); }
            return all;
        };
        prep(1);
        const std::vector<f32> before = grab();
        int bad = 0;
        std::string detail;
        for (int nreads : {1, 2, 4}) {
            auto call = [&](bool two) {
                if (nreads > 2) gpu::residual_n(S, 1, H, u, two ? u2 : 0, w, rho, rd, nreads, 1e-5f);
                else gpu::residual(S, 1, H, u, two ? u2 : 0, w, rho, rd, nreads, 1e-5f);
            };
            for (bool two : {false, true}) {
                prep(1);
                call(two);                                       // unconditional
                const std::vector<f32> ref = grab();
                if (ref == before) { bad++; detail += " reference did nothing;"; }
                prep(1);
                { gpu::RunIfScope sc(run); call(two); }
                if (grab() != ref) { bad++; detail += strf(" word 1, %d reads: differs from the unconditional launch;", nreads); }
                for (u32 word : {0u, 2u, 0xFFFFFFFFu}) {
                    prep(word);
                    { gpu::RunIfScope sc(run); call(two); }
                    if (grab() != before) { bad++; detail += strf(" word %u, %d reads: something was written;", word, nreads); }
                }
            }
        }
        // a read-only pass always runs
        prep(0);
        { gpu::RunIfScope sc(run); gpu::residual(S, 1, H, 0, 0, nullptr, nullptr, rd, 2, 1e-5f); }
        std::vector<f32> ro = grab();
        prep(0);
        gpu::residual(S, 1, H, 0, 0, nullptr, nullptr, rd, 2, 1e-5f);
        if (ro != grab() || ro == before) { bad++; detail += " read-only pass under a word at 0 did not run as usual;"; }
        check(bad == 0 && gpu::run_if() == 0, "width %d: residual / residual_n under the run-if word: 1 = the unconditional bytes, 0 / 2 / ~0 = nothing written "
              "(streams and reads), read-only pass unaffected, the scope restores the thread's word%s", H, detail.c_str());
        // the readback
        gpu::dptr dst_d = 0, flag_d = 0;
        f32* dst = (f32*)gpu::alloc_mapped((size_t)H * 4, &dst_d);
        volatile u32* flag = (volatile u32*)gpu::alloc_mapped(64, &flag_d);
        for (int i = 0; i < H; i++) dst[i] = -777.0f;
        *flag = 5;
        u32 word = 0;
        gpu::upload(run, &word, 4);
        { gpu::RunIfScope sc(run); gpu::to_host(u, dst_d, H, flag_d, 6); }
        gpu::sync();
        bool skipped = *flag == 5;
        for (int i = 0; i < H; i++) skipped = skipped && dst[i] == -777.0f;
        word = 1;
        gpu::upload(run, &word, 4);
        { gpu::RunIfScope sc(run); gpu::to_host(u, dst_d, H, flag_d, 7); }
        gpu::sync();
        check(skipped && *flag == 7 && memcmp(dst, hu.data(), (size_t)H * 4) == 0, "width %d: readback under the run-if word: 0 = flag and row untouched, 1 = row copied, "
              "flag written", H);
        gpu::free_pinned(dst);
        gpu::free_pinned((void*)flag);
        for (gpu::dptr p : {S, u, u2, run, o[0], o[1], o[2], o[3]}) gpu::release(p);
    }
}

// ================================================================================================ providers of the tests
// forwards to another provider; finish_y returns late (after the rows are written) or starts late, at random
struct Slow : ExpertProvider {
    ExpertProvider* in;
    std::mt19937 rng;
    double max_us;
    bool before;                 // true: the delay comes before the rows are computed
    u64 calls = 0;
    Slow(ExpertProvider* in_, u32 seed, double max_us_, bool before_) : in(in_), rng(seed), max_us(max_us_), before(before_) {}
    void begin(int ord, const int* ids, const f32* w, int k, std::vector<int>& gs, std::vector<f32>& gw) override { in->begin(ord, ids, w, k, gs, gw); }
    void finish(const f32* r, f32* z) override { in->finish(r, z); }
    bool ranked() const override { return in->ranked(); }
    void begin_ranked(int ord, const int* ids, int k, std::vector<int>& gs, std::vector<int>& gr) override { in->begin_ranked(ord, ids, k, gs, gr); }
    void start_y(const f32* r, f32* y) override { in->start_y(r, y); }
    int pending_misses() const override { return in->pending_misses(); }
    void finish_y(const f32* r, f32* y) override {
        calls++;
        const double us = (rng() % 3 == 0) ? 0.0 : max_us * (double)(rng() % 1000) / 1000.0;
        if (before) busy_us(us);
        in->finish_y(r, y);
        if (!before) busy_us(us);
    }
    bool has_cpu_work() const override { return in->has_cpu_work(); }
    void prefetch(int ord, const int* ids, int n) override { in->prefetch(ord, ids, n); }
    bool wants_prefetch() const override { return in->wants_prefetch(); }
    void end_token() override { in->end_token(); }
};

typedef std::vector<std::vector<f32>> Rows;
static bool same_rows(const Rows& a, const Rows& b) {
    if (a.size() != b.size() || a.empty()) return false;
    for (size_t i = 0; i < a.size(); i++)
        if (a[i].size() != b[i].size() || memcmp(a[i].data(), b[i].data(), a[i].size() * 4) != 0) return false;
    return true;
}
static double max_rel(const std::vector<f32>& a, const std::vector<f32>& b) {
    double mx = 0, e = 0;
    for (size_t i = 0; i < a.size(); i++) { mx = std::max(mx, (double)std::fabs(b[i])); e = std::max(e, (double)std::fabs(a[i] - b[i])); }
    return mx > 0 ? e / mx : e;
}

struct Cfg {
    bool bell = false;
    int limit_us = 4000;
    int fault = 0, every = 1;
    double fault_ms = 0;
    int slow = 0;                // 0 none, 1 finish_y returns late, 2 starts late
    double slow_us = 0;
    bool skip_logits = false;    // logits only for every third token and the last
    bool toggle = false;         // the option switched off / on between steps
    bool two_submit = false;
    bool early = false;          // EngineOptions::early_cpu
};

// ================================================================================================ L: other layouts
static int run_py(const std::string& py, const std::string& args) {
    std::string cmd = "\"\"" + py + "\" " + args + "\"";
    return system(cmd.c_str());
}

static void test_layouts(const std::string& root, const std::string& py) {
    printf("L: other block layouts\n");
    struct Lay { const char* name; const char* pattern; int seed, topk; const char* what; };
    const Lay lays[] = {
        {"bl_dense", "MEM-MEM-ME*EM-", 31, 2048, "a dense feed-forward block between MoE blocks"},
        {"bl_moe", "MEMEMEME*E*E", 32, 8, "MoE first, consecutive and last; two attention MoE blocks; sparse attention"},
        {"bl_mix", "M-*EMM*E*M-ME*M-*E", 33, 8, "two plain blocks in a row, attention without feed-forward and dense blocks between MoE blocks"},
        {"bl_std", "M-M*EMEM*EM-", 34, 2048, "the default layout, another seed"},
    };
    const std::string ids_s = "1,17,300,5,511,0,42,42,7,255,128,64,32,16,8,4,2,400,333,222";
    for (const Lay& l : lays) {
        const std::string dir = root + "\\build\\" + l.name, npz = dir + ".npz";
        std::string rr = root, dd = dir;
        for (char& ch : rr) if (ch == '\\') ch = '/';
        for (char& ch : dd) if (ch == '\\') ch = '/';
        const std::string code = "import sys; sys.path.insert(0, '" + rr + "/ref'); import make_tiny; make_tiny.TINY['pattern'] = '" + l.pattern +
                                 "'; make_tiny.make_tiny('" + dd + "', " + std::to_string(l.seed) + ", " + std::to_string(l.topk) + ", False)";
        if (run_py(py, "-I -c \"" + code + "\" > NUL") != 0 ||
            run_py(py, "-I \"" + root + "\\ref\\ncref.py\" \"" + dir + "\" --ids " + ids_s + " --gen 6 --quiet --out \"" + npz + "\"") != 0) {
            check(false, "%s: the generator or ncref.py failed", l.name);
            continue;
        }
        Checkpoint ck = Checkpoint::open(dir);
        const ModelConfig& c = ck.cfg;
        Npz ref(npz);
        const std::vector<i64> ids = ref.read_int("ids");
        const size_t T = ids.size();
        printf(" %s (%s): %s, %d blocks, %d MoE, %zu tokens\n", l.name, l.pattern, l.what, c.n_blocks, c.n_moe, T);
        for (int pv : {0, 1}) {                       // CPU-only experts / every second expert on the GPU
            for (int la : {0, 3}) {
                auto run = [&](const Cfg& cf, EngineStats::BellStats* bs, u64* cpu_blocks) {
                    EngineOptions eo;
                    eo.verbose = false;
                    eo.vram_slots = c.n_moe * c.n_experts;
                    eo.max_ctx = 64;
                    eo.lookahead = la;
                    eo.lookahead_depth = la ? 2 : 1;
                    eo.bell = cf.bell;
                    eo.bell_limit_us = cf.limit_us;
                    eo.bell_one_submit = !cf.two_submit;
                    Engine eng(ck, eo);
                    if (cf.fault) eng.set_bell_fault(cf.fault, cf.fault_ms, cf.every);
                    DirectOptions d;
                    d.rule = pv ? GpuRule::EVEN : GpuRule::NONE;
                    DirectProvider p(ck, d, eng.slab());
                    Slow slow(&p, 4242u + (u32)la, cf.slow_us, cf.slow == 2);
                    eng.set_provider(cf.slow ? (ExpertProvider*)&slow : (ExpertProvider*)&p);
                    Rows rows;
                    for (size_t t = 0; t < T; t++) {
                        if (cf.toggle) eng.set_bell(t % 3 != 1);
                        const bool want = !cf.skip_logits || t % 3 == 2 || t + 1 == T;
                        const f32* lg = eng.step((int)ids[t], want);
                        if (want) rows.emplace_back(lg, lg + c.vocab);
                    }
                    gpu::sync();
                    if (bs) *bs = eng.stats().bell;
                    if (cpu_blocks) *cpu_blocks = eng.stats().cpu_blocks;
                    eng.set_provider(nullptr);
                    return rows;
                };
                Cfg off;
                u64 cpu_blocks = 0;
                const Rows base = run(off, nullptr, &cpu_blocks);
                double worst = 0;
                for (size_t t = 0; t < T; t++) worst = std::max(worst, max_rel(base[t], ref.row_f32("logits", (i64)t)));
                Cfg offskip = off;
                offskip.skip_logits = true;
                const Rows base_skip = run(offskip, nullptr, nullptr);
                std::string detail;
                int bad = 0;
                auto one = [&](const char* what, Cfg cf, bool want_gates, int want_given) {      // want_given: 0 none, 1 some, 2 all, -1 any
                    cf.bell = true;
                    EngineStats::BellStats bs;
                    const Rows r = run(cf, &bs, nullptr);
                    const bool same = same_rows(r, cf.skip_logits ? base_skip : base);
                    const bool ok = same && (!want_gates || bs.gates > 0) &&
                                    (want_given < 0 || (want_given == 0 && bs.given_up == 0) || (want_given == 1 && bs.given_up > 0) ||
                                     (want_given == 2 && bs.given_up == bs.gates));
                    detail += strf(" %s %s %llu/%llu;", what, same ? "same" : "DIFF", (unsigned long long)bs.given_up, (unsigned long long)bs.gates);
                    if (!ok) { bad++; detail += " [FAILED]"; }
                };
                Cfg c1;
                one("on", c1, true, 0);
                Cfg c2; c2.fault = 2;
                one("never", c2, true, 2);
                Cfg c3; c3.fault = 2; c3.every = 2;
                one("never/2", c3, true, 1);
                Cfg c4; c4.slow = 1; c4.slow_us = 400; c4.limit_us = 150;
                one("late return", c4, true, 1);
                Cfg c5; c5.slow = 2; c5.slow_us = 400; c5.limit_us = 150;
                one("late start", c5, true, 1);
                Cfg c6; c6.limit_us = 1;
                one("limit 1 us", c6, true, -1);
                Cfg c7; c7.fault = 2; c7.every = 3; c7.skip_logits = true;
                one("never/3 without logits", c7, true, 1);
                Cfg c8; c8.toggle = true; c8.fault = 2; c8.every = 2;
                one("switched", c8, true, 1);
                Cfg c9; c9.two_submit = true; c9.fault = 2; c9.every = 2;
                one("two submissions", c9, true, 1);
                check(worst <= 2e-4 && bad == 0, "%s, %s, lookahead %d: off vs ncref %.1e (%llu MoE blocks with CPU work); against off, gave up / gates:%s",
                      l.name, pv ? "mixed" : "CPU-only", la, worst, (unsigned long long)cpu_blocks, detail.c_str());
                // negative controls
                if (la == 0) {
                    Cfg n6; n6.bell = true; n6.fault = 6;
                    const Rows r6 = run(n6, nullptr, nullptr);
                    Rows planted = base;
                    planted[T / 2][7] = std::nextafter(planted[T / 2][7], 1e30f);
                    check(!same_rows(r6, base) && !same_rows(planted, base), "%s, %s: negative controls differ (kernels behind a gate that gave up without the run-if "
                          "word; one logit changed by one ulp)", l.name, pv ? "mixed" : "CPU-only");
                }
            }
        }
    }
}

// ================================================================================================ T: the tier manager
struct TierRig {
    Checkpoint ck;
    std::unique_ptr<Engine> eng;
    std::unique_ptr<CpuExperts> cpu;
    std::unique_ptr<Tiers> tiers;
    std::unique_ptr<TierProvider> tp;
    TierRig(const std::string& dir, const Cfg& cf, int miss_delay_ms, int blocks) : ck(Checkpoint::open(dir)) {
        const ModelConfig& c = ck.cfg;
        EngineOptions eo;
        eo.verbose = false;
        eo.max_ctx = 64;
        eo.kv_grow = true;
        eo.slab_chunk_slots = 4;
        eo.vram_slots = 12;
        eo.lookahead = 3;
        eo.bell = cf.bell;
        eo.bell_limit_us = cf.limit_us;
        eo.bell_blocks = blocks;
        eo.early_cpu = cf.early;
        eng.reset(new Engine(ck, eo));
        if (cf.fault) eng->set_bell_fault(cf.fault, cf.fault_ms, cf.every);
        const size_t rec = expert_bytes(c);
        cpu.reset(new CpuExperts(c, 2));
        TierOptions to;
        to.ram_bytes = (size_t)(c.top_k + 6) * ((rec + 63) & ~(size_t)63);
        to.vram_slots = eng->slab_slots();
        to.verbose = false;
        to.half_life_tokens = 6;
        to.debug_miss_delay_ms = miss_delay_ms;
        tiers.reset(new Tiers(ck, eng->slab(), *cpu, to));
        tiers->load_initial();
        TierProviderOptions po;
        po.rebalance_moves = 2;
        po.lookahead_off_loads = 0;
        po.lookahead_on_loads = 0;
        tp.reset(new TierProvider(*tiers, po));
        eng->set_provider(tp.get());
        TierProvider* t = tp.get();
        eng->set_vram_vacate([t](int keep) { return t->vacate_vram(keep); });
        eng->set_vram_grow([t](int n) { return t->grow_vram(n); });
    }
    ~TierRig() { gpu::sync(); eng->set_provider(nullptr); }
};

// negative control of the early start: forwards to the tier provider, but every block's CPU experts are computed from the
// router input of the previous MoE block (what a start before the readback of this block would see)
struct StaleStart : ExpertProvider {
    TierProvider& t;
    std::vector<f32> stale;
    bool started = false;
    StaleStart(TierProvider& tp, int latent) : t(tp), stale((size_t)latent, 0.0f) {}
    void begin(int o, const int* ids, const f32* w, int k, std::vector<int>& gs, std::vector<f32>& gw) override { t.begin(o, ids, w, k, gs, gw); }
    void finish(const f32* r, f32* z) override { t.finish(r, z); }
    bool has_cpu_work() const override { return t.has_cpu_work(); }
    bool ranked() const override { return true; }
    void begin_ranked(int o, const int* ids, int k, std::vector<int>& gs, std::vector<int>& gr) override { t.begin_ranked(o, ids, k, gs, gr); }
    void start_y(const f32* r, f32* y) override { (void)r; started = true; t.start_y(stale.data(), y); }
    void finish_y(const f32* r, f32* y) override {
        t.finish_y(started ? stale.data() : r, y);
        started = false;
        memcpy(stale.data(), r, stale.size() * sizeof(f32));
    }
    int pending_misses() const override { return t.pending_misses(); }
    void prefetch(int o, const int* ids, int n) override { t.prefetch(o, ids, n); }
    bool wants_prefetch() const override { return t.wants_prefetch(); }
    void end_token() override { t.end_token(); }
    void sequence_reset() override { t.sequence_reset(); }
};

static void test_tiers(const std::string& root) {
    printf("T: the tier manager (start_y, demand reads, speculative reads)\n");
    for (const char* name : {"bl_std", "bl_moe"}) {
        const std::string dir = root + "\\build\\" + name;
        Npz ref(dir + ".npz");
        const std::vector<i64> ids = ref.read_int("ids");
        const size_t T = ids.size();
        Rows base;
        {
            Checkpoint ck = Checkpoint::open(dir);
            EngineOptions eo;
            eo.verbose = false;
            eo.max_ctx = 64;
            Engine eng(ck, eo);
            DirectProvider p(ck, DirectOptions());
            eng.set_provider(&p);
            for (int rep = 0; rep < 2; rep++)
                for (size_t t = 0; t < T; t++) { const f32* lg = eng.step((int)ids[t], true); base.emplace_back(lg, lg + ck.cfg.vocab); }
            eng.set_provider(nullptr);
        }
        std::string detail;
        int bad = 0;
        auto one = [&](const char* what, const Cfg& cf, int delay_ms, int blocks, bool want_gates, bool want_given, bool must_differ, bool stale = false) {
            TierRig r(dir, cf, delay_ms, blocks);
            StaleStart st(*r.tp, r.ck.cfg.latent);
            if (stale) r.eng->set_provider(&st);
            Rows rows;
            for (int rep = 0; rep < 2; rep++)
                for (size_t t = 0; t < T; t++) {
                    if (cf.toggle) r.eng->set_early_cpu(t % 3 != 1);
                    const f32* lg = r.eng->step((int)ids[t], true);
                    rows.emplace_back(lg, lg + r.ck.cfg.vocab);
                }
            gpu::sync();
            if (stale) r.eng->set_provider(r.tp.get());
            const EngineStats::BellStats bs = r.eng->stats().bell;
            const u64 early = r.eng->stats().early_cpu;
            const Tiers::Stats ts = r.tiers->stats();
            const bool same = same_rows(rows, base);
            const bool ok = (must_differ ? !same : same) && (!want_gates || bs.gates > 0) && (!want_given || bs.given_up > 0) && (cf.bell || bs.gates == 0) &&
                            (cf.early ? early > 0 : early == 0);
            detail += strf(" %s %s gates %llu gave up %llu early %llu misses %llu;", what, same ? "same" : "DIFF", (unsigned long long)bs.gates,
                           (unsigned long long)bs.given_up, (unsigned long long)early, (unsigned long long)ts.misses);
            if (!ok) { bad++; detail += " [FAILED]"; }
        };
        Cfg off, on;
        on.bell = true;
        one("off", off, 0, 0, false, false, false);
        one("on", on, 0, 0, true, false, false);
        one("on, blocks without a demand read", on, 0, 1, true, false, false);
        one("on, blocks with a demand read", on, 0, 2, false, false, false);
        Cfg slow = on;
        slow.limit_us = 500;
        one("on, demand reads 3 ms slower, limit 500 us", slow, 3, 0, true, true, false);
        Cfg never = on;
        never.fault = 2;
        one("on, never released", never, 0, 0, true, true, false);
        check(bad == 0, "%s: tier manager against DirectProvider, %zu tokens, bit for bit:%s", name, 2 * T, detail.c_str());
        // early start of the CPU experts (EngineOptions::early_cpu), with and without the doorbell: the helpers run while
        // the GPU experts are queued and while the lookahead's speculative reads take RAM slots (arena of top_k + 6)
        detail.clear();
        bad = 0;
        Cfg e_off = off, e_on = on;
        e_off.early = e_on.early = true;
        one("early, doorbell off", e_off, 0, 0, false, false, false);
        one("early, doorbell on", e_on, 0, 0, true, false, false);
        one("early, doorbell off, demand reads 3 ms slower", e_off, 3, 0, false, false, false);
        Cfg e_slow = e_on;
        e_slow.limit_us = 500;
        one("early, doorbell on, demand reads 3 ms slower, limit 500 us", e_slow, 3, 0, true, true, false);
        Cfg e_never = e_on;
        e_never.fault = 2;
        e_never.every = 2;
        one("early, every second gate never released", e_never, 0, 0, true, true, false);
        Cfg e_tog = e_on;
        e_tog.toggle = true;
        one("early switched off / on between steps", e_tog, 0, 0, true, false, false);
        check(bad == 0, "%s: early start against DirectProvider, %zu tokens, bit for bit:%s", name, 2 * T, detail.c_str());
        // negative control: an early start fed with the previous MoE block's router input (a start before the readback)
        detail.clear();
        bad = 0;
        one("early start on a stale input", e_off, 0, 0, false, false, true, true);
        check(bad == 0, "%s: negative control differs:%s", name, detail.c_str());
        // negative control: the doorbell written before finish_y (the rows of the generic CPU path do not exist yet)
        detail.clear();
        bad = 0;
        Cfg early = on;
        early.fault = 7;
        one("doorbell before the rows", early, 1, 0, true, false, true);
        check(bad == 0, "%s: negative control differs:%s", name, detail.c_str());
    }
}

// ================================================================================================ M: two engines
static void test_two_engines(const std::string& root) {
    printf("M: two engines in one process\n");
    const std::string da = root + "\\build\\bl_mix", db = root + "\\build\\bl_moe";
    Checkpoint cka = Checkpoint::open(da), ckb = Checkpoint::open(db);
    Npz ra(da + ".npz"), rb(db + ".npz");
    const std::vector<i64> ia = ra.read_int("ids"), ib = rb.read_int("ids");
    const size_t T = std::min(ia.size(), ib.size());
    auto opts = [](bool bell) {
        EngineOptions eo;
        eo.verbose = false;
        eo.max_ctx = 64;
        eo.bell = bell;
        return eo;
    };
    auto solo = [&](const Checkpoint& ck, const std::vector<i64>& ids) {
        Engine eng(ck, opts(false));
        DirectProvider p(ck, DirectOptions());
        eng.set_provider(&p);
        Rows rows;
        for (size_t t = 0; t < T; t++) { const f32* lg = eng.step((int)ids[t], true); rows.emplace_back(lg, lg + ck.cfg.vocab); }
        eng.set_provider(nullptr);
        return rows;
    };
    const Rows base_a = solo(cka, ia), base_b = solo(ckb, ib);
    {
        Engine A(cka, opts(true)), B(ckb, opts(true));
        DirectProvider pa(cka, DirectOptions()), pb(ckb, DirectOptions());
        A.set_provider(&pa);
        B.set_provider(&pb);
        A.set_bell_fault(2, 0, 2);                       // every second gate of A is never released
        B.set_bell_limit_us(200);
        Rows rows_a, rows_b;
        for (size_t t = 0; t < T; t++) {
            const f32* la = A.step((int)ia[t], true);
            rows_a.emplace_back(la, la + cka.cfg.vocab);
            const f32* lb = B.step((int)ib[t], true);
            rows_b.emplace_back(lb, lb + ckb.cfg.vocab);
        }
        check(same_rows(rows_a, base_a) && same_rows(rows_b, base_b) && A.stats().bell.given_up > 0 && B.stats().bell.gates > 0,
              "two engines stepped alternately (one with gates never released, one with a 200 us limit): both bit-identical to their own doorbell-off run "
              "(gave up / gates: %llu/%llu and %llu/%llu)", (unsigned long long)A.stats().bell.given_up, (unsigned long long)A.stats().bell.gates,
              (unsigned long long)B.stats().bell.given_up, (unsigned long long)B.stats().bell.gates);
        // an exception leaves A in the middle of a step with a gate armed; B goes on at once; A continues after reset()
        A.reset();
        B.reset();
        A.set_bell_fault(3, 0, 5);
        A.set_bell_limit_us(20000);
        bool thrown = false;
        size_t at = 0;
        try {
            for (; at < T; at++) A.step((int)ia[at], true);
        } catch (const std::runtime_error&) { thrown = true; }
        Rows rows_b2;
        const double t0 = now_us();
        for (size_t t = 0; t < T; t++) { const f32* lb = B.step((int)ib[t], true); rows_b2.emplace_back(lb, lb + ckb.cfg.vocab); }
        const double ms_b = (now_us() - t0) / 1e3;
        A.set_bell_fault(0, 0, 1);
        A.set_bell_limit_us(4000);
        A.reset();
        Rows rows_a2;
        for (size_t t = 0; t < T; t++) { const f32* la = A.step((int)ia[t], true); rows_a2.emplace_back(la, la + cka.cfg.vocab); }
        check(thrown && same_rows(rows_b2, base_b) && same_rows(rows_a2, base_a),
              "exception with a gate armed (20 ms limit) in one engine at token %zu: the other engine's %zu tokens are bit-identical (%.0f ms), and so is the "
              "first engine after reset()", at, T, ms_b);
        A.set_provider(nullptr);
        B.set_provider(nullptr);
    }
    // an engine destroyed right after such an exception, a new one created at once on the same checkpoint
    {
        std::unique_ptr<Engine> A(new Engine(cka, opts(true)));
        DirectProvider pa(cka, DirectOptions());
        A->set_provider(&pa);
        A->set_bell_fault(3, 0, 3);
        A->set_bell_limit_us(50000);
        bool thrown = false;
        try {
            for (size_t t = 0; t < T; t++) A->step((int)ia[t], true);
        } catch (const std::runtime_error&) { thrown = true; }
        const double t0 = now_us();
        A->set_provider(nullptr);
        A.reset();
        const double ms_destroy = (now_us() - t0) / 1e3;
        Engine C(cka, opts(true));
        DirectProvider pc(cka, DirectOptions());
        C.set_provider(&pc);
        Rows rows;
        for (size_t t = 0; t < T; t++) { const f32* lg = C.step((int)ia[t], true); rows.emplace_back(lg, lg + cka.cfg.vocab); }
        check(thrown && ms_destroy < 400.0 && same_rows(rows, base_a), "engine destroyed with a gate armed (50 ms limit): destructor returned after %.1f ms; a new "
              "engine created at once is bit-identical", ms_destroy);
        C.set_provider(nullptr);
    }
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    bool kernel_only = false;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--kernel-only")) kernel_only = true;
        else { printf("unknown option %s\n", argv[i]); return 2; }
    }
    const char* root_e = getenv("NC_ROOT");
    const char* py_e = getenv("NC_PY");
    if (!root_e) die("NC_ROOT is not set (dot-source env.ps1)");
    if (!py_e && !kernel_only) die("NC_PY is not set (dot-source env.ps1)");
    const std::string root = root_e;
    gpu::init();
    test_gate();
    if (!kernel_only) {
        test_layouts(root, py_e);
        test_tiers(root);
        test_two_engines(root);
    }
    gpu::sync();
    printf("%d checks, %d failed\n", g_checks, g_fails);
    printf("ALL: %s\n", g_fails ? "FAIL" : "PASS");
    return g_fails ? 1 : 0;
}
