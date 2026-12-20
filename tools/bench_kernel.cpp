// bench_kernel.cpp — measures CPU routed-expert kernel throughput (experts/s, us/expert) on synthetic Nano-shaped
// records (L=768, F=4096, clamp=16, 3.34 MB each), comparing AVX2 vs AVX-512 at 1 and 7 threads (or custom counts).
//
// Uses a 64-record arena (214 MB, larger than L3 cache) cycled sequentially so each call reads DRAM-cold experts,
// matching the engine's RAM-tier workload (pass --warm to measure L3-resident records instead).
//
// usage: bench_kernel.exe [--threads 1,7] [--batch 4] [--iters 200] [--records 64] [--warm] [--eval]
//   build: & .\build.ps1 bench_kernel   ->  build\bench_kernel.exe
#define NOMINMAX
#include <windows.h>

#include "../src/common/base.h"
#include "../src/common/cpudispatch.h"
#include "../src/cpu/canon.h"
#include "../src/cpu/cpuexp_avx2.h"
#include "../src/cpu/expert_kernel.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace nc;

static double now_sec() {
    LARGE_INTEGER c, f;
    QueryPerformanceCounter(&c);
    QueryPerformanceFrequency(&f);
    return (double)c.QuadPart / (double)f.QuadPart;
}

static std::vector<u8> rand_nano_record(std::mt19937_64& rng) {
    const size_t n1 = ek::CANON_W1_NIB, s1 = ek::CANON_W1_SCALE, n2 = ek::CANON_W2_NIB, s2 = ek::CANON_W2_SCALE;
    std::vector<u8> r(n1 + s1 + n2 + s2);
    size_t p = 0;
    for (size_t i = 0; i < n1; i++) r[p++] = (u8)(rng() & 0xFF);
    for (size_t i = 0; i < s1; i++) r[p++] = (u8)(119 + rng() % 6);
    for (size_t i = 0; i < n2; i++) r[p++] = (u8)(rng() & 0xFF);
    for (size_t i = 0; i < s2; i++) r[p++] = (u8)(116 + rng() % 11);
    return r;
}

static std::vector<int> parse_threads(const char* s) {
    std::vector<int> out;
    while (*s) {
        char* e = nullptr;
        long v = std::strtol(s, &e, 10);
        if (e == s) break;
        if (v > 0) out.push_back((int)v);
        s = (*e == ',') ? e + 1 : e;
    }
    return out;
}

static void run_one(ek::Kernel kern, const char* label, int threads, bool eval_sum, bool warm,
                    int batch, int iters, int nrec, const u8* arena, const f32* x, const f32* w) {
    ek::Pool::Options po;
    po.threads = threads;
    po.leave_first_core = true;
    po.kernel = kern;
    ek::Pool pool(po);

    std::vector<f32> Y((size_t)batch * ek::NO);
    std::vector<f32*> outs((size_t)batch);
    for (int i = 0; i < batch; i++) outs[(size_t)i] = Y.data() + (size_t)i * ek::NO;
    std::vector<f32> z(ek::NO);
    std::vector<const u8*> rp((size_t)batch);

    // Warm-up
    const int nwarm = std::min(20, std::max(4, iters / 10));
    for (int it = 0; it < nwarm; it++) {
        for (int i = 0; i < batch; i++) rp[(size_t)i] = arena + (size_t)((warm ? i : (it * batch + i) % nrec)) * ek::RECORD_BYTES;
        if (eval_sum) pool.evaluate(x, rp.data(), w, batch, z.data());
        else pool.evaluate_each(x, rp.data(), batch, outs.data());
    }

    std::vector<double> dt((size_t)iters);
    ek::Stats last_st{};
    const double wall0 = now_sec();
    for (int it = 0; it < iters; it++) {
        for (int i = 0; i < batch; i++) rp[(size_t)i] = arena + (size_t)((warm ? i : (it * batch + i) % nrec)) * ek::RECORD_BYTES;
        const double t0 = now_sec();
        if (eval_sum) pool.evaluate(x, rp.data(), w, batch, z.data(), &last_st);
        else pool.evaluate_each(x, rp.data(), batch, outs.data(), &last_st);
        dt[(size_t)it] = now_sec() - t0;
    }
    const double wall = now_sec() - wall0;
    std::sort(dt.begin(), dt.end());
    const double med_us = dt[dt.size() / 2] * 1e6;
    const double p90_us = dt[dt.size() * 9 / 10] * 1e6;
    const double exp_per_s_med = (double)batch / dt[dt.size() / 2];
    const double exp_per_s_avg = (double)(iters * batch) / wall;
    const double active_pct = 100.0 * (double)last_st.active_columns / ((double)batch * ek::NH);
    printf("  %-7s  %2dT  %s  median %7.1f us/batch (%6.1f us/exp)  p90 %7.1f us  |  %8.1f exp/s (avg %8.1f)  active %.1f%%\n",
           label, pool.threads(), eval_sum ? "eval     " : "eval_each", med_us, med_us / batch, p90_us,
           exp_per_s_med, exp_per_s_avg, active_pct);
    fflush(stdout);
}

int main(int argc, char** argv) {
    std::vector<int> threads = {1, 7};
    int batch = 4, iters = 160, nrec = 64;
    bool warm = false, eval_sum = false;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = parse_threads(argv[++i]);
        else if (!strcmp(argv[i], "--batch") && i + 1 < argc) batch = std::atoi(argv[++i]);
        else if (!strcmp(argv[i], "--iters") && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (!strcmp(argv[i], "--records") && i + 1 < argc) nrec = std::atoi(argv[++i]);
        else if (!strcmp(argv[i], "--warm")) warm = true;
        else if (!strcmp(argv[i], "--eval")) eval_sum = true;
        else {
            fprintf(stderr, "usage: bench_kernel [--threads 1,7] [--batch 4] [--iters 160] [--records 64] [--warm] [--eval]\n");
            return 1;
        }
    }
    if (batch < 1) batch = 1;
    if (nrec < batch) nrec = batch;

    printf("ChonkStream CPU expert kernel benchmark (Nano shape: L=%d, F=%d, %.2f MB/record)\n",
           ek::NI, ek::NH, (double)ek::RECORD_BYTES / 1e6);
    printf("  hardware AVX-512 (F/BW/VL/VBMI/VNNI + XCR0): %s\n", cpu_has_avx512() ? "yes" : "no");
    printf("  arena: %d records (%.1f MB, %s), batch=%d, iters=%d\n",
           nrec, (double)nrec * ek::RECORD_BYTES / 1e6, warm ? "L3-warm" : "DRAM-cold", batch, iters);

    // Allocate and populate synthetic records
    const size_t arena_bytes = (size_t)nrec * ek::RECORD_BYTES;
    u8* arena = (u8*)VirtualAlloc(nullptr, arena_bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!arena) die("bench_kernel: VirtualAlloc(%.1f MB) failed", (double)arena_bytes / 1e6);

    std::mt19937_64 rng(2026);
    std::vector<u8> base_can = rand_nano_record(rng);
    std::vector<u8> base_rec(ek::RECORD_BYTES);
    convert_fast_avx2(base_can.data(), base_rec.data(), false);
    for (int s = 0; s < nrec; s++) {
        u8* dst = arena + (size_t)s * ek::RECORD_BYTES;
        memcpy(dst, base_rec.data(), ek::RECORD_BYTES);
        dst[(size_t)s % 4096] ^= (u8)(s * 37 + 1);
    }

    std::normal_distribution<f32> nd(0.0f, 0.25f);
    std::vector<f32> x(ek::NI);
    for (auto& v : x) v = nd(rng);
    std::vector<f32> w((size_t)batch, 0.25f);

    // Bit-exact sanity check on record 0 before benchmarking
    {
        std::vector<f32> y_ref(ek::NO), y_avx2(ek::NO);
        canon::eval_canonical(base_can.data(), ek::NI, ek::NH, 16.0f, x.data(), y_ref.data());
        ek::Pool::Options po; po.threads = 1; po.pin = false; po.kernel = ek::Kernel::AVX2;
        ek::Pool p2(po);
        const u8* rp = base_rec.data();
        f32* yp = y_avx2.data();
        p2.evaluate_each(x.data(), &rp, 1, &yp);
        const bool ok2 = memcmp(y_ref.data(), y_avx2.data(), sizeof(f32) * ek::NO) == 0;
        printf("  sanity check: AVX2 vs canon::eval_canonical = %s\n", ok2 ? "BIT-IDENTICAL" : "MISMATCH");
        if (!ok2) return 1;
        if (cpu_has_avx512()) {
            std::vector<f32> y_512(ek::NO);
            ek::Pool::Options po5; po5.threads = 1; po5.pin = false; po5.kernel = ek::Kernel::AVX512;
            ek::Pool p5(po5);
            f32* yp5 = y_512.data();
            p5.evaluate_each(x.data(), &rp, 1, &yp5);
            const bool ok5 = memcmp(y_ref.data(), y_512.data(), sizeof(f32) * ek::NO) == 0;
            printf("  sanity check: AVX-512 vs canon::eval_canonical = %s\n", ok5 ? "BIT-IDENTICAL" : "MISMATCH");
            if (!ok5) return 1;
        }
    }

    printf("\n");
    for (int th : threads) {
        if (cpu_has_avx512()) run_one(ek::Kernel::AVX512, "AVX-512", th, eval_sum, warm, batch, iters, nrec, arena, x.data(), w.data());
        run_one(ek::Kernel::AVX2, "AVX2", th, eval_sum, warm, batch, iters, nrec, arena, x.data(), w.data());
    }
    if (!cpu_has_avx512()) printf("\n(AVX-512 measurements skipped: this CPU does not support AVX-512 F/BW/VL/VBMI/VNNI)\n");

    VirtualFree(arena, 0, MEM_RELEASE);
    return 0;
}
