// t_avx2.cpp — bit-exactness and dispatch tests for the x86-64-v3 (AVX2) fallback kernels:
//   1. act_avx2_batch vs canon::act on edge cases (NaN, +-inf, +-0, subnormals, boundary points) and 100k random floats
//   2. AVX2 ek::Pool::evaluate_each vs canon::eval_canonical on Nano-shaped experts (L=768, F=4096, clamp=16) with
//      standard and adversarial inputs (zero blocks, subnormals, +-0, +-inf, NaN, FLT_MAX, scale byte 0 and 254)
//   3. AVX2 vs AVX-512 bit-for-bit on evaluate_each, evaluate (i24 and f32, finite and non-finite weights), and
//      to_record/from_record (run automatically on AVX-512 CPUs; noted and skipped on AVX2-only CPUs)
//   4. AVX2 to_record / from_record vs ek::convert_expert / ek::unconvert_expert (6 alignment/streaming variants)
//   5. Thread-count (1 / 3 / 7) and batch-order independence of AVX2 evaluate_each
//   6. direct.cpp (mv_mxfp4_avx2 vs scalar tolerance + vs mv_mxfp4_avx512 bit-for-bit on AVX-512 CPUs)
//   7. sampler.cpp (argmax + filter + sample: AVX2 vs scalar reference + vs AVX-512 bit-for-bit on AVX-512 CPUs)
//   8. Forcing the AVX2 path via NC_CPU_KERNEL=avx2 (in-process and in a child process from cold startup); the kernel
//      is kept by CpuExperts::reset_pool; the compact records (AVX-512 only) are refused on the AVX2 path
//   9. The pool's start / join split (ek::Pool::evaluate_each_start / _join, used by the doorbell and the early start of
//      the CPU experts): AVX2 and AVX-512, 1 / 3 / 7 threads, other work between start and join, against
//      canon::eval_canonical, against the one-call evaluate_each and across the two kernels, bit for bit; the same
//      through CpuExperts::evaluate_each_start / _join. Around such calls the read-ahead of idle helpers (Pool::warm)
//
// No GPU and no checkpoint files needed. Prints "ALL: PASS" and exits 0 on success.
//   build: & .\build.ps1 t_avx2   ->  build\t_avx2.exe
#define NOMINMAX
#include <windows.h>

#include "../src/common/base.h"
#include "../src/common/cpudispatch.h"
#include "../src/cpu/canon.h"
#include "../src/cpu/cpuexp.h"
#include "../src/cpu/cpuexp_avx2.h"
#include "../src/cpu/cpuexp_avx512.h"
#include "../src/cpu/compact.h"
#include "../src/cpu/expert_kernel.h"
#include "../src/cpu/expert_kernel_avx2.h"
#include "../src/cpu/expert_kernel_avx512.h"
#include "../src/model/direct.h"
#include "../src/model/direct_avx2.h"
#include "../src/model/direct_avx512.h"
#include "../src/model/sampler.h"
#include "../src/model/sampler_avx2.h"
#include "../src/model/sampler_avx512.h"
#include "../src/model/sigmoid_approx.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace nc;

static int g_checks = 0, g_fail = 0;

static void report(const char* name, bool ok, const std::string& detail = "") {
    g_checks++;
    printf("%-64s %s %s\n", name, ok ? "PASS" : "FAIL", detail.c_str());
    fflush(stdout);
    if (!ok) g_fail++;
}

static u32 fbits(f32 f) { u32 u; memcpy(&u, &f, 4); return u; }
static f32 ffrom(u32 u) { f32 f; memcpy(&f, &u, 4); return f; }

static long first_diff(const f32* a, const f32* b, size_t n) {
    for (size_t i = 0; i < n; i++) if (fbits(a[i]) != fbits(b[i])) return (long)i;
    return -1;
}

static ModelConfig nano_cfg() {
    ModelConfig c{};
    c.latent = ek::NI;
    c.exp_hidden = ek::NH;
    c.act_clamp = 16.0f;
    c.top_k = 10;
    c.n_experts = 16;
    return c;
}

static std::vector<u8> rand_record(int L, int F, std::mt19937_64& rng, int lo = 110, int hi = 126) {
    const size_t n1 = (size_t)F * (L / 2), s1 = (size_t)F * (L / 32), n2 = (size_t)L * (F / 2), s2 = (size_t)L * (F / 32);
    std::vector<u8> r(n1 + s1 + n2 + s2);
    size_t p = 0;
    for (size_t i = 0; i < n1; i++) r[p++] = (u8)(rng() & 0xFF);
    for (size_t i = 0; i < s1; i++) r[p++] = (u8)(lo + rng() % (hi - lo + 1));
    for (size_t i = 0; i < n2; i++) r[p++] = (u8)(rng() & 0xFF);
    for (size_t i = 0; i < s2; i++) r[p++] = (u8)(lo + rng() % (hi - lo + 1));
    return r;
}

static std::vector<std::vector<f32>> make_adversarial_inputs(int L, std::mt19937_64& rng) {
    std::normal_distribution<f32> nd(0.0f, 1.0f);
    std::vector<std::vector<f32>> xs;

    auto mk = [&](int kind) {
        std::vector<f32> x((size_t)L);
        for (int i = 0; i < L; i++) x[(size_t)i] = nd(rng);
        switch (kind) {
        case 0: break;                                                                            // N(0,1)
        case 1: for (auto& v : x) v *= 0.05f; break;                                              // real-like latent
        case 2: for (int i = 0; i < L; i++) if ((i / 32) % 3 == 1) x[(size_t)i] = 0.0f; break;    // whole zero blocks
        case 3: for (int i = 0; i < L; i++) x[(size_t)i] *= std::ldexp(1.0f, (int)(rng() % 60) - 30); break; // wild magnitudes
        case 4: for (int i = 0; i < L; i++) x[(size_t)i] *= (i % 32 == 7) ? 1e4f : 1e-3f; break;  // single outlier per block
        case 5: for (auto& v : x) v *= 1e-30f; break;                                             // tiny
        case 6: for (auto& v : x) v *= 3.0f; break;                                               // saturated activations
        case 7: std::fill(x.begin(), x.end(), 0.0f); break;                                       // all +0.0f
        case 8: std::fill(x.begin(), x.end(), -0.0f); break;                                      // all -0.0f
        case 9: for (int i = 0; i < L; i++) x[(size_t)i] = (i & 1) ? -0.0f : +0.0f; break;        // mixed +-0.0f
        case 10:                                                                                  // subnormals
            for (int i = 0; i < L; i++) {
                u32 u = (u32)(1 + (rng() % 0x007FFFFFu));
                if (i & 1) u |= 0x80000000u;
                x[(size_t)i] = ffrom(u);
            }
            break;
        case 11:                                                                                  // infinities mixed with finite and zero
            for (int i = 0; i < L; i++) {
                if (i % 32 == 0) x[(size_t)i] = INFINITY;
                else if (i % 32 == 1) x[(size_t)i] = -INFINITY;
                else if (i % 32 == 2) x[(size_t)i] = -0.0f;
            }
            break;
        case 12:                                                                                  // NaNs (quiet, negative, custom payloads)
            for (int i = 0; i < L; i++) {
                if (i % 32 == 3) x[(size_t)i] = ffrom(0x7FC00000u);
                else if (i % 32 == 4) x[(size_t)i] = ffrom(0xFFC00123u);
                else if (i % 32 == 5) x[(size_t)i] = ffrom(0x7FC00456u);
            }
            break;
        case 13:                                                                                  // FLT_MAX / -FLT_MAX / FLT_TRUE_MIN
            for (int i = 0; i < L; i++) {
                const int m = i % 4;
                x[(size_t)i] = m == 0 ? FLT_MAX : m == 1 ? -FLT_MAX : m == 2 ? FLT_TRUE_MIN : -FLT_TRUE_MIN;
            }
            break;
        }
        return x;
    };
    for (int k = 0; k <= 13; k++) xs.push_back(mk(k));
    return xs;
}

// ------------------------------------------------------------------------------------------------ 1. activation
static void test_activation() {
    std::vector<f32> in = {
        +0.0f, -0.0f, INFINITY, -INFINITY,
        ffrom(0x7FC00000u), ffrom(0xFFC00000u), ffrom(0x7FC01234u), ffrom(0x7F800001u),
        FLT_TRUE_MIN, -FLT_TRUE_MIN, FLT_MIN, -FLT_MIN, FLT_MAX, -FLT_MAX,
        1e-38f, 1e-30f, 1e-10f, 1e-6f, 1e-3f, 0.1f, 1.0f, 8.0f, 16.0f,
        319.9999f, 320.0f, 320.0001f, 321.0f, 1000.0f, -1e-38f, -1.0f, -320.0f,
    };
    std::mt19937_64 rng(12345);
    for (int i = 0; i < 100000; i++) {
        u32 bits = (u32)rng();
        in.push_back(ffrom(bits));
    }
    std::vector<f32> got(in.size()), ref(in.size());
    ek::act_avx2_batch(in.data(), got.data(), (int)in.size());
    for (size_t i = 0; i < in.size(); i++) ref[i] = canon::act(in[i], 0.125f, 16.0f);
    long d = first_diff(ref.data(), got.data(), in.size());
    report("act_ps_avx2 == canon::act (edge cases + 100k random bit patterns)", d < 0,
           d < 0 ? "" : strf("(first diff at %ld: in=0x%08x ref=0x%08x got=0x%08x)", d, fbits(in[(size_t)d]), fbits(ref[(size_t)d]), fbits(got[(size_t)d])));
}

// ------------------------------------------------------------------------------------------------ 2. converter
static void test_converter() {
    const size_t RB = ek::RECORD_BYTES;
    std::vector<u8> canbuf(RB + 128), c2(RB), c3(RB);
    u8* recA = (u8*)aligned_malloc(RB + 64, 64);
    u8* recB = (u8*)aligned_malloc(RB + 64, 64);
    u8* rec512 = cpu_has_avx512() ? (u8*)aligned_malloc(RB + 64, 64) : nullptr;
    bool ok = true, ok_inv = true, ok_cnt = true, ok_512 = true;
    for (int rep = 0; rep < 6; rep++) {
        std::mt19937_64 rng(2000 + (u64)rep);
        u8* can = canbuf.data() + (rep * 13 + 1) % 64;
        for (size_t i = 0; i < RB; i++) can[i] = (u8)rng();
        const ek::Canonical cv{can, can + ek::CANON_W1_NIB, can + ek::CANON_W1_NIB + ek::CANON_W1_SCALE,
                               can + ek::CANON_W1_NIB + ek::CANON_W1_SCALE + ek::CANON_W2_NIB};
        const size_t badA = ek::convert_expert(cv, recA);
        const bool mis = (rep & 2) != 0;
        const bool nt = ((rep & 1) != 0) && !mis;
        u8* dst = recB + (mis ? 1 : 0);
        memset(dst, 0x5A, RB);
        const size_t badB = convert_fast_avx2(can, dst, nt);
        ok &= memcmp(recA, dst, RB) == 0;
        ok_cnt &= badA == badB && badA > 0;
        memset(c2.data(), 0xA5, RB);
        unconvert_fast_avx2(dst, c2.data());
        ok_inv &= memcmp(c2.data(), can, RB) == 0;
        if (rec512) {
            u8* dst512 = rec512 + (mis ? 1 : 0);
            const size_t bad512 = convert_fast_avx512(can, dst512, nt);
            ok_512 &= bad512 == badB && memcmp(dst512, dst, RB) == 0;
            unconvert_fast_avx512(dst512, c3.data());
            ok_512 &= memcmp(c3.data(), c2.data(), RB) == 0;
        }
    }
    report("AVX2 to_record == ek::convert_expert (6 aligned/streaming variants)", ok && ok_cnt);
    report("AVX2 from_record restores original bytes", ok_inv);
    if (rec512) report("AVX2 converter == AVX-512 converter (forward + inverse)", ok_512);
    else printf("%-64s SKIP (no AVX-512 on this CPU)\n", "AVX2 converter == AVX-512 converter (forward + inverse)");
    aligned_free(recA);
    aligned_free(recB);
    if (rec512) aligned_free(rec512);
}

// ------------------------------------------------------------------------------------------------ 3. expert kernel vs canon & AVX-512
static void test_expert_kernel() {
    const int L = ek::NI, F = ek::NH;
    const f32 clamp = 16.0f;
    const int N = 4;
    std::mt19937_64 rng(777);
    std::vector<std::vector<u8>> canon_recs;
    // expert 0: subnormal scale bytes 0..3; expert 1: real-like 61..126; expert 2: high scales 120..135; expert 3: extreme 0..254
    canon_recs.push_back(rand_record(L, F, rng, 0, 3));
    canon_recs.push_back(rand_record(L, F, rng, 61, 126));
    canon_recs.push_back(rand_record(L, F, rng, 120, 135));
    canon_recs.push_back(rand_record(L, F, rng, 0, 254));
    // Ensure expert 3 has no scale 255 (already 0..254) and includes explicit 0 and 254 bytes
    canon_recs[3][ek::CANON_W1_NIB + 0] = 0;
    canon_recs[3][ek::CANON_W1_NIB + 1] = 254;
    canon_recs[3][ek::CANON_W1_NIB + ek::CANON_W1_SCALE + ek::CANON_W2_NIB + 0] = 0;
    canon_recs[3][ek::CANON_W1_NIB + ek::CANON_W1_SCALE + ek::CANON_W2_NIB + 1] = 254;

    std::vector<u8*> recs((size_t)N);
    std::vector<const u8*> rp((size_t)N);
    for (int k = 0; k < N; k++) {
        recs[(size_t)k] = (u8*)aligned_malloc(ek::RECORD_BYTES, 64);
        convert_fast_avx2(canon_recs[(size_t)k].data(), recs[(size_t)k], true);
        rp[(size_t)k] = recs[(size_t)k];
    }

    auto xs = make_adversarial_inputs(L, rng);

    ek::Pool::Options opt2;
    opt2.kernel = ek::Kernel::AVX2;
    opt2.pin = false;
    ek::Pool pool2(opt2);

    ek::Pool* pool512 = nullptr;
    if (cpu_has_avx512()) {
        ek::Pool::Options opt512;
        opt512.kernel = ek::Kernel::AVX512;
        opt512.pin = false;
        pool512 = new ek::Pool(opt512);
    }

    int bad_canon = 0, bad_512 = 0, bad_batch = 0;
    std::string detail_c, detail_5;
    for (size_t xi = 0; xi < xs.size(); xi++) {
        const f32* x = xs[xi].data();
        std::vector<f32> ref((size_t)N * L), y2((size_t)N * L, -7.0f), y2_single((size_t)N * L, -7.0f), y5((size_t)N * L, -7.0f);
        std::vector<f32*> o2((size_t)N), o5((size_t)N);
        for (int k = 0; k < N; k++) {
            canon::eval_canonical(canon_recs[(size_t)k].data(), L, F, clamp, x, ref.data() + (size_t)k * L);
            o2[(size_t)k] = y2.data() + (size_t)k * L;
            o5[(size_t)k] = y5.data() + (size_t)k * L;
        }
        pool2.evaluate_each(x, rp.data(), N, o2.data());
        for (int k = 0; k < N; k++) {
            long d = first_diff(ref.data() + (size_t)k * L, y2.data() + (size_t)k * L, (size_t)L);
            if (d >= 0) {
                if (bad_canon++ == 0)
                    detail_c = strf("(input %zu exp %d idx %ld: ref=0x%08x avx2=0x%08x)", xi, k, d,
                                    fbits(ref[(size_t)k * L + d]), fbits(y2[(size_t)k * L + d]));
            }
        }
        // Reverse single-expert calls (different batch & task distribution)
        for (int k = N - 1; k >= 0; k--) {
            f32* o = y2_single.data() + (size_t)k * L;
            pool2.evaluate_each(x, &rp[(size_t)k], 1, &o);
        }
        if (first_diff(y2.data(), y2_single.data(), y2.size()) >= 0) bad_batch++;

        if (pool512) {
            pool512->evaluate_each(x, rp.data(), N, o5.data());
            for (int k = 0; k < N; k++) {
                long d = first_diff(y5.data() + (size_t)k * L, y2.data() + (size_t)k * L, (size_t)L);
                if (d >= 0) {
                    if (bad_512++ == 0)
                        detail_5 = strf("(input %zu exp %d idx %ld: avx512=0x%08x avx2=0x%08x)", xi, k, d,
                                        fbits(y5[(size_t)k * L + d]), fbits(y2[(size_t)k * L + d]));
                }
            }
        }
    }
    report("AVX2 evaluate_each == canon::eval_canonical (4 Nano exp x 14 adv)", bad_canon == 0, detail_c);
    report("AVX2 evaluate_each is batch-order independent", bad_batch == 0);
    if (pool512) report("AVX2 evaluate_each == AVX-512 evaluate_each (bit-for-bit)", bad_512 == 0, detail_5);
    else printf("%-64s SKIP (no AVX-512 on this CPU)\n", "AVX2 evaluate_each == AVX-512 evaluate_each (bit-for-bit)");

    // Non-canonical evaluate() (both i24 and f32 W1 kernels, including adversarial non-finite weights)
    if (pool512) {
        ek::Pool::Options o2_1; o2_1.threads = 1; o2_1.pin = false; o2_1.kernel = ek::Kernel::AVX2;
        ek::Pool::Options o5_1; o5_1.threads = 1; o5_1.pin = false; o5_1.kernel = ek::Kernel::AVX512;
        ek::Pool p2_1(o2_1), p5_1(o5_1);
        int bad_eval = 0;
        const f32 wsets[3][4] = {
            {0.3f, 0.2f, 0.1f, 0.4f},
            {-0.0f, 0.5f, -1.25f, 0.0f},
            {INFINITY, -INFINITY, ffrom(0x7FC00123u), 0.25f},
        };
        for (int w1k : {1, 0}) {
            p2_1.tuning.w1_kernel = w1k;
            p5_1.tuning.w1_kernel = w1k;
            for (int ws = 0; ws < 3; ws++) {
                std::vector<f32> out2(L), out5(L);
                p2_1.evaluate(xs[1].data(), rp.data(), wsets[ws], N, out2.data());
                p5_1.evaluate(xs[1].data(), rp.data(), wsets[ws], N, out5.data());
                if (first_diff(out5.data(), out2.data(), (size_t)L) >= 0) bad_eval++;
            }
        }
        report("AVX2 evaluate() == AVX-512 evaluate() (1T, i24+f32, finite+NaN/Inf)", bad_eval == 0);
    } else {
        // On AVX2-only CPU, verify non-finite weights in evaluate() do not crash and finite evaluate() matches scalar ref
        ek::Pool::Options o2_1; o2_1.threads = 1; o2_1.pin = false; o2_1.kernel = ek::Kernel::AVX2;
        ek::Pool p2_1(o2_1);
        const f32 w[4] = {0.3f, 0.2f, 0.1f, 0.4f};
        std::vector<f32> out_i24(L), out_f32(L);
        p2_1.tuning.w1_kernel = 1; p2_1.evaluate(xs[1].data(), rp.data(), w, 3, out_i24.data());
        p2_1.tuning.w1_kernel = 0; p2_1.evaluate(xs[1].data(), rp.data(), w, 3, out_f32.data());
        double ma = 0, md = 0;
        for (int i = 0; i < L; i++) { ma = std::max(ma, (double)std::fabs(out_f32[i])); md = std::max(md, (double)std::fabs(out_i24[i] - out_f32[i])); }
        const f32 w_adv[4] = {INFINITY, -INFINITY, ffrom(0x7FC00123u), 0.25f};
        std::vector<f32> out_adv(L);
        p2_1.tuning.w1_kernel = 1; p2_1.evaluate(xs[1].data(), rp.data(), w_adv, 4, out_adv.data());
        report("AVX2 evaluate() i24 vs f32 agreement + non-finite weight path", ma > 0 && md / ma < 1e-4,
               strf("(rel diff %.2e)", ma > 0 ? md / ma : 0.0));
    }

    // Thread-count independence (1 / 3 / 7 threads)
    {
        std::vector<f32> first;
        int bad_th = 0;
        for (int th : {1, 3, 7}) {
            ek::Pool::Options po;
            po.threads = th;
            po.pin = false;
            po.kernel = ek::Kernel::AVX2;
            ek::Pool p(po);
            std::vector<f32> y((size_t)N * L);
            std::vector<f32*> outs((size_t)N);
            for (int k = 0; k < N; k++) outs[(size_t)k] = y.data() + (size_t)k * L;
            for (int rep = 0; rep < 3; rep++) {
                p.evaluate_each(xs[1].data(), rp.data(), N, outs.data());
                if (first.empty()) first = y;
                else if (first_diff(first.data(), y.data(), y.size()) >= 0) bad_th++;
            }
        }
        report("AVX2 evaluate_each thread-count independent (1 / 3 / 7 threads)", bad_th == 0);
    }

    delete pool512;
    for (u8* p : recs) aligned_free(p);
}

// ------------------------------------------------------------------------------------------------ 4. direct.cpp
static void test_direct() {
    std::mt19937_64 rng(909);
    const int L = 64, F = 96;
    std::vector<u8> rec = rand_record(L, F, rng, 118, 126);
    std::vector<f32> r((size_t)L), h_sc((size_t)F), z_sc((size_t)L), h_v((size_t)F), z_v((size_t)L);
    std::normal_distribution<f32> nd(0.0f, 1.0f);
    for (auto& v : r) v = nd(rng);
    expert_eval_scalar(rec.data(), L, F, 16.0f, r.data(), h_sc.data(), z_sc.data());
    expert_eval(rec.data(), L, F, 16.0f, r.data(), h_v.data(), z_v.data());
    double ma = 0, md = 0;
    for (int i = 0; i < L; i++) { ma = std::max(ma, (double)std::fabs(z_sc[(size_t)i])); md = std::max(md, (double)std::fabs(z_v[(size_t)i] - z_sc[(size_t)i])); }
    report("direct.cpp expert_eval vs expert_eval_scalar", ma > 0 && md / ma <= 2e-5, strf("(rel diff %.2e)", ma > 0 ? md / ma : 0.0));

    if (cpu_has_avx512()) {
        std::vector<f32> xe((size_t)L / 2), xo((size_t)L / 2), y2((size_t)F), y5((size_t)F);
        int bad = 0;
        for (int kind = 0; kind < 4; kind++) {
            for (int i = 0; i < L / 2; i++) {
                if (kind == 0) { xe[(size_t)i] = nd(rng); xo[(size_t)i] = nd(rng); }
                else if (kind == 1) { xe[(size_t)i] = (i & 1) ? -0.0f : 0.0f; xo[(size_t)i] = -0.0f; }
                else if (kind == 2) { xe[(size_t)i] = (i % 7 == 0) ? FLT_TRUE_MIN : nd(rng) * 1e-30f; xo[(size_t)i] = -FLT_TRUE_MIN; }
                else { xe[(size_t)i] = (i == 3) ? INFINITY : (i == 5) ? ffrom(0x7FC00111u) : nd(rng); xo[(size_t)i] = (i == 4) ? -INFINITY : nd(rng); }
            }
            const u8* c1 = rec.data();
            const u8* s1 = c1 + (size_t)F * (L / 2);
            mv_mxfp4_avx2(c1, s1, F, L, xe.data(), xo.data(), y2.data());
            mv_mxfp4_avx512(c1, s1, F, L, xe.data(), xo.data(), y5.data());
            if (first_diff(y5.data(), y2.data(), (size_t)F) >= 0) bad++;
        }
        report("direct.cpp mv_mxfp4_avx2 == mv_mxfp4_avx512 (bit-for-bit)", bad == 0);
    } else {
        printf("%-64s SKIP (no AVX-512 on this CPU)\n", "direct.cpp mv_mxfp4_avx2 == mv_mxfp4_avx512 (bit-for-bit)");
    }
}

// ------------------------------------------------------------------------------------------------ 5. sampler.cpp
static int scalar_argmax(const f32* x, int n) {
    f32 mx = -INFINITY;
    for (int i = 0; i < n; i++) if (x[i] > mx) mx = x[i];
    for (int i = 0; i < n; i++) if (x[i] == mx) return i;
    return -1;
}

static void scalar_filter_scan(const f32* logits, int n, f32 T, bool scale, f32 thr, std::vector<int>& ids, std::vector<f32>& out_l) {
    for (int i = 0; i < n; i++) {
        f32 v = scale ? logits[i] / T : logits[i];
        if (!(v >= thr) || !(v > -INFINITY)) continue;
        ids.push_back(i);
        out_l.push_back(v);
    }
}

static void test_sampler() {
    std::mt19937_64 rng(31415);
    std::normal_distribution<f32> nd(0.0f, 3.0f);
    int bad_arg = 0, bad_flt = 0, bad_512 = 0;
    const int sizes[] = {1, 7, 8, 15, 16, 17, 31, 33, 257, 4099};
    for (int n : sizes) {
        std::vector<std::vector<f32>> cases;
        // 0: normal random
        { std::vector<f32> v((size_t)n); for (auto& x : v) x = nd(rng); cases.push_back(std::move(v)); }
        // 1: all NaN
        cases.push_back(std::vector<f32>((size_t)n, ffrom(0x7FC00000u)));
        // 2: mixed NaN, -inf, +-0, ties
        {
            std::vector<f32> v((size_t)n, -INFINITY);
            for (int i = 0; i < n; i++) {
                if (i % 5 == 0) v[(size_t)i] = ffrom(0x7FC00000u);
                else if (i % 5 == 1) v[(size_t)i] = -0.0f;
                else if (i % 5 == 2) v[(size_t)i] = +0.0f;
            }
            cases.push_back(std::move(v));
        }
        // 3: +inf ties + subnormals
        {
            std::vector<f32> v((size_t)n, -FLT_TRUE_MIN);
            if (n > 2) v[(size_t)n - 2] = INFINITY;
            if (n > 1) v[(size_t)n - 1] = INFINITY;
            cases.push_back(std::move(v));
        }
        // 4: all -inf
        cases.push_back(std::vector<f32>((size_t)n, -INFINITY));

        for (const auto& v : cases) {
            const int a_sc = scalar_argmax(v.data(), n);
            const int a_2 = sampler_argmax_avx2(v.data(), n);
            if (a_sc != a_2) bad_arg++;
            if (cpu_has_avx512()) {
                const int a_5 = sampler_argmax_avx512(v.data(), n);
                if (a_5 != a_2) bad_512++;
            }
            for (f32 T : {1.0f, 0.7f, 1e-6f}) {
                const bool scale = T != 1.0f;
                const f32 thr = -2.5f;
                std::vector<int> id_sc, id_2, id_5;
                std::vector<f32> l_sc, l_2, l_5;
                scalar_filter_scan(v.data(), n, T, scale, thr, id_sc, l_sc);
                sampler_filter_scan_avx2(v.data(), n, T, scale, thr, id_2, l_2);
                if (id_sc != id_2 || l_sc.size() != l_2.size() || first_diff(l_sc.data(), l_2.data(), l_sc.size()) >= 0) bad_flt++;
                if (cpu_has_avx512()) {
                    sampler_filter_scan_avx512(v.data(), n, T, scale, thr, id_5, l_5);
                    if (id_5 != id_2 || l_5.size() != l_2.size() || first_diff(l_5.data(), l_2.data(), l_5.size()) >= 0) bad_512++;
                }
            }
        }
    }
    report("sampler AVX2 argmax == scalar (10 lengths x 5 adversarial cases)", bad_arg == 0);
    report("sampler AVX2 filter_scan == scalar (bit-for-bit)", bad_flt == 0);
    if (cpu_has_avx512()) report("sampler AVX2 == sampler AVX-512 (argmax + filter_scan)", bad_512 == 0);
    else printf("%-64s SKIP (no AVX-512 on this CPU)\n", "sampler AVX2 == sampler AVX-512 (argmax + filter_scan)");
}

// ------------------------------------------------------------------------------------------------ 6. NC_CPU_KERNEL=avx2 force test
static int run_child_force_avx2() {
    if (cpu_use_avx512()) {
        fprintf(stderr, "child: cpu_use_avx512() was true despite NC_CPU_KERNEL=avx2\n");
        return 2;
    }
    CpuExperts ce(nano_cfg(), 2);
    if (!ce.fast() || strcmp(ce.kernel_name(), "AVX2") != 0 || ce.avx512()) {
        fprintf(stderr, "child: expected fast AVX2, got fast=%d kernel=%s\n", (int)ce.fast(), ce.kernel_name());
        return 3;
    }
    std::mt19937_64 rng(4242);
    auto can = rand_record(ek::NI, ek::NH, rng, 110, 126);
    std::vector<u8> rec(ce.record_bytes());
    ce.to_record(can.data(), rec.data());
    std::vector<f32> x(ek::NI), y_ref(ek::NI), y_got(ek::NI);
    std::normal_distribution<f32> nd(0.0f, 0.2f);
    for (auto& v : x) v = nd(rng);
    canon::eval_canonical(can.data(), ek::NI, ek::NH, 16.0f, x.data(), y_ref.data());
    const u8* rp = rec.data();
    f32* yp = y_got.data();
    ce.evaluate_each(x.data(), &rp, 1, &yp);
    if (first_diff(y_ref.data(), y_got.data(), ek::NI) >= 0) {
        fprintf(stderr, "child: output differed from canon::eval_canonical\n");
        return 4;
    }
    return 0;
}

static void test_force_avx2_env(const char* argv0) {
    // 1. In-process override
    const char* prev = std::getenv("NC_CPU_KERNEL");
    std::string saved = prev ? prev : "";
    _putenv_s("NC_CPU_KERNEL", "avx2");
    cpu_refresh_dispatch();
    const bool ok_inproc = !cpu_use_avx512() && strcmp(cpu_kernel_name(), "AVX2") == 0 && (!cpu_has_avx512() || cpu_avx2_forced());
    {
        CpuExperts ce(nano_cfg(), 1);
        report("NC_CPU_KERNEL=avx2 forces AVX2 in CpuExperts (in-process)", ok_inproc && ce.fast() && strcmp(ce.kernel_name(), "AVX2") == 0,
               strf("(hw_avx512=%d, forced=%d, kernel=%s)", (int)cpu_has_avx512(), (int)cpu_avx2_forced(), ce.kernel_name()));
        report("forced AVX2: no compact records (CpuExperts::avx512() false)", !ce.avx512());
        report("cx::alt_kernel() exists iff the processor has AVX-512", (nc::cx::alt_kernel() != nullptr) == cpu_has_avx512());
        ce.reset_pool(2, false);
        report("forced AVX2: reset_pool keeps the AVX2 kernel", ce.fast() && strcmp(ce.kernel_name(), "AVX2") == 0 && !ce.avx512());
    }
    _putenv_s("NC_CPU_KERNEL", saved.c_str());
    cpu_refresh_dispatch();

    // 2. Child process cold startup with NC_CPU_KERNEL=avx2
    char self[MAX_PATH];
    DWORD n = GetModuleFileNameA(nullptr, self, MAX_PATH);
    std::string exe = (n > 0 && n < MAX_PATH) ? std::string(self, n) : std::string(argv0);
    std::string cmd = "\"" + exe + "\" --child-force-avx2";
    SetEnvironmentVariableA("NC_CPU_KERNEL", "avx2");
    STARTUPINFOA si{};
    si.cb = sizeof si;
    PROCESS_INFORMATION pi{};
    BOOL started = CreateProcessA(nullptr, cmd.data(), nullptr, nullptr, FALSE, 0, nullptr, nullptr, &si, &pi);
    DWORD code = 99;
    if (started) {
        WaitForSingleObject(pi.hProcess, 60000);
        GetExitCodeProcess(pi.hProcess, &code);
        CloseHandle(pi.hProcess);
        CloseHandle(pi.hThread);
    }
    SetEnvironmentVariableA("NC_CPU_KERNEL", saved.empty() ? nullptr : saved.c_str());
    cpu_refresh_dispatch();
    report("NC_CPU_KERNEL=avx2 child process cold-start dispatch + bit-exact", started && code == 0,
           strf("(exit=%lu)", (unsigned long)code));
}

// ------------------------------------------------------------------------------------------------ 9. pool start / join
static void test_start_join() {
    const int L = ek::NI, F = ek::NH, N = 5;
    std::mt19937_64 rng(9191);
    std::vector<std::vector<u8>> can;
    can.push_back(rand_record(L, F, rng, 0, 3));
    can.push_back(rand_record(L, F, rng, 61, 126));
    can.push_back(rand_record(L, F, rng, 120, 135));
    can.push_back(rand_record(L, F, rng, 0, 254));
    can.push_back(can[1]);                                            // a duplicate in the call
    std::vector<u8*> recs((size_t)N);
    std::vector<const u8*> rp((size_t)N);
    for (int k = 0; k < N; k++) {
        recs[(size_t)k] = (u8*)aligned_malloc(ek::RECORD_BYTES, 64);
        convert_fast_avx2(can[(size_t)k].data(), recs[(size_t)k], true);
        rp[(size_t)k] = recs[(size_t)k];
    }
    auto xs = make_adversarial_inputs(L, rng);
    std::vector<std::vector<f32>> ref(xs.size(), std::vector<f32>((size_t)N * L));
    for (size_t xi = 0; xi < xs.size(); xi++)
        for (int k = 0; k < N; k++) canon::eval_canonical(can[(size_t)k].data(), L, F, 16.0f, xs[xi].data(), ref[xi].data() + (size_t)k * L);
    std::vector<ek::Kernel> kernels = {ek::Kernel::AVX2};
    if (cpu_has_avx512()) kernels.push_back(ek::Kernel::AVX512);
    std::vector<std::vector<f32>> by_kernel;                          // [kernel] all inputs' rows, 3 threads
    for (ek::Kernel kn : kernels) {
        const char* kname = kn == ek::Kernel::AVX2 ? "AVX2" : "AVX-512";
        int bad_ref = 0, bad_one = 0, bad_flag = 0;
        std::string det;
        std::vector<f32> keep;
        for (int th : {1, 3, 7}) {
            ek::Pool::Options po; po.threads = th; po.pin = false; po.kernel = kn;
            ek::Pool p(po);
            for (size_t xi = 0; xi < xs.size(); xi++) {
                std::vector<f32> ys((size_t)N * L, -7.0f), y1((size_t)N * L, -9.0f);
                std::vector<f32*> os((size_t)N), o1((size_t)N);
                for (int k = 0; k < N; k++) { os[(size_t)k] = ys.data() + (size_t)k * L; o1[(size_t)k] = y1.data() + (size_t)k * L; }
                p.evaluate_each_start(xs[xi].data(), rp.data(), nullptr, nullptr, N, os.data());
                bad_flag += !p.started();
                volatile double sink = 0;                             // other work on the caller between start and join
                for (int i = 0; i < 20000 * (int)(xi % 4); i++) sink = sink + std::sqrt((double)i);
                ek::Stats st{};
                p.evaluate_each_join(&st);
                bad_flag += p.started();
                p.evaluate_each(xs[xi].data(), rp.data(), N, o1.data());
                const long d = first_diff(ref[xi].data(), ys.data(), ys.size());
                if (d >= 0 && bad_ref++ == 0) det = strf("(%d threads, input %zu, idx %ld)", th, xi, d);
                bad_one += first_diff(y1.data(), ys.data(), ys.size()) >= 0;
                if (th == 3) keep.insert(keep.end(), ys.begin(), ys.end());
            }
        }
        report(strf("%s start/join == canon::eval_canonical (1/3/7 threads)", kname).c_str(), bad_ref == 0, det);
        report(strf("%s start/join == evaluate_each, started() flag", kname).c_str(), bad_one == 0 && bad_flag == 0);
        by_kernel.push_back(keep);
    }
    if (by_kernel.size() == 2)
        report("start/join AVX2 == AVX-512 (bit-for-bit)", by_kernel[0].size() == by_kernel[1].size() &&
               first_diff(by_kernel[0].data(), by_kernel[1].data(), by_kernel[0].size()) < 0);
    else printf("%-64s SKIP (no AVX-512 on this CPU)\n", "start/join AVX2 == AVX-512 (bit-for-bit)");
    // the read-ahead of idle helpers (Pool::warm) between and inside calls: same rows, and its memory can go after quiesce
    {
        int bad = 0;
        std::vector<int> spin = {0, 200, 3000, 20000};
        ek::Pool::Options po; po.threads = 7; po.pin = false; po.kernel = kernels.back();
        ek::Pool p(po);
        for (int it = 0; it < 200; it++) {
            const size_t xi = (size_t)it % xs.size(), bytes = (size_t)4 << 20;
            u8* mem = (u8*)VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
            ek::WarmRange wr[3] = {{mem + bytes - 100001, 100001}, {recs[0], ek::RECORD_BYTES}, {mem, bytes}};      // the first one ends with the pages
            p.warm(wr, 1 + it % 3);
            volatile double sink = 0;
            for (int i = 0; i < spin[(size_t)it % 4]; i++) sink = sink + 1.0;
            std::vector<f32> ys((size_t)N * L, -7.0f);
            std::vector<f32*> os((size_t)N);
            for (int k = 0; k < N; k++) os[(size_t)k] = ys.data() + (size_t)k * L;
            p.evaluate_each_start(xs[xi].data(), rp.data(), nullptr, nullptr, N, os.data());
            p.evaluate_each_join();
            p.warm_resume();
            for (int i = 0; i < spin[(size_t)(it / 4) % 4]; i++) sink = sink + 1.0;
            if (it % 3 == 1) { p.warm_stop(); p.warm_resume(); p.warm_stop(); }
            p.warm_quiesce();
            VirtualFree(mem, 0, MEM_RELEASE);
            p.warm_resume();                                          // nothing is left to resume
            bad += first_diff(ref[xi].data(), ys.data(), ys.size()) >= 0;
        }
        report("read-ahead of idle helpers around calls: rows unchanged, memory freed after quiesce", bad == 0);
    }
    // CpuExperts::evaluate_each_start / _join on the dispatched kernel (this process's NC_CPU_KERNEL)
    {
        CpuExperts ce(nano_cfg(), 3);
        int bad = 0;
        for (size_t xi = 0; xi < xs.size(); xi++) {
            std::vector<f32> ys((size_t)N * L, -7.0f);
            std::vector<f32*> os((size_t)N);
            for (int k = 0; k < N; k++) os[(size_t)k] = ys.data() + (size_t)k * L;
            ce.evaluate_each_start(xs[xi].data(), rp.data(), nullptr, nullptr, N, os.data());
            ce.evaluate_each_join();
            bad += first_diff(ref[xi].data(), ys.data(), ys.size()) >= 0;
        }
        report(strf("CpuExperts start/join (%s) == canon::eval_canonical", ce.kernel_name()).c_str(), bad == 0);
    }
    for (u8* q : recs) aligned_free(q);
}

// the vectorised input quantisation against canon::quant_block, and the bound of sigmoid8
static void test_quantiser_sigmoid() {
    if (cpu_has_avx512()) {
        const ek::KernelOps& ops = ek::kernel_ops_avx512();
        std::mt19937_64 rng(5);
        int bad = 0, n = 0;
        auto q = std::make_unique<ek::XDigits>();
        alignas(64) f32 x[ek::NI];
        const f32 sp[] = {0.0f, -0.0f, INFINITY, -INFINITY, NAN, FLT_MAX, -FLT_MAX, FLT_MIN, 1e-45f, -1e-45f, 8355711.0f, 8355711.5f, 8388608.0f, 1.0f, 0.5f};
        for (int it = 0; it < 20000; it++) {
            for (int b = 0; b < ek::NB1; b++) {
                const int ex = (int)(rng() % 280) - 150;                   // every exponent, subnormals included
                for (int i = 0; i < 32; i++) {
                    f32 v = (f32)std::ldexp((double)(i64)(rng() % 33554432) - 16777216.0, ex - 24);
                    if (it % 4 == 1) { const u32 u = (u32)rng(); memcpy(&v, &u, 4); }                  // any bit pattern
                    if (it % 4 == 2 && rng() % 8 == 0) v = sp[rng() % (sizeof sp / sizeof *sp)];
                    if (it % 4 == 3) v = (f32)std::ldexp((double)(rng() % 64) * 0.5, (int)(rng() % 3)) * (rng() & 1 ? 1.0f : -1.0f);   // rounding ties
                    x[32 * b + i] = v;
                }
                if (it % 4 == 3) x[32 * b] = (b & 1) ? 4194304.0f : 8355711.0f;
            }
            ops.quantise_p2(x, *q);
            for (int b = 0; b < ek::NB1; b++) {
                int8_t d[3][32];
                f32 hs;
                canon::quant_block(x + 32 * b, d, &hs);
                bool ok = !memcmp(&hs, &q->half_step[b], 4);
                for (int t = 0; t < 3; t++) {
                    int s = 0;
                    for (int i = 0; i < 32; i++) s += d[t][i];
                    ok = ok && !memcmp(d[t], q->d[t] + 32 * b, 32) && q->corr[t][b] == -12 * s;
                }
                bad += !ok;
                n++;
            }
        }
        report("vectorised input quantisation == canon::quant_block", bad == 0, strf("%d blocks, %d wrong", n, bad));
    }
    const u64 step = getenv("NC_EXHAUSTIVE") ? 8 : 8 * 61;                 // NC_EXHAUSTIVE=1: every float
    f32 worst = 0.0f;
    for (u64 u = 0; u < (1ull << 32); u += step) {
        alignas(32) f32 x[8], y[8];
        for (u32 i = 0; i < 8; i++) { const u32 v = (u32)u + i; memcpy(&x[i], &v, 4); }
        _mm256_store_ps(y, sigmoid8(_mm256_load_ps(x)));
        for (int i = 0; i < 8; i++) if (x[i] == x[i]) { const f32 d = std::fabs(y[i] - sigmoidf(x[i])); if (!(d <= worst)) worst = d; }
    }
    report("sigmoid8 within kSigmoidApproxErr / 2 of sigmoidf", worst <= 0.5f * kSigmoidApproxErr, strf("largest difference %.3g", (double)worst));
}

int main(int argc, char** argv) {
    if (argc == 2 && strcmp(argv[1], "--child-force-avx2") == 0) return run_child_force_avx2();
    printf("CPU dispatch: hw_avx512=%d, active=%s, forced_avx2=%d\n",
           (int)cpu_has_avx512(), cpu_kernel_name(), (int)cpu_avx2_forced());
    test_activation();
    test_converter();
    test_expert_kernel();
    test_direct();
    test_sampler();
    test_force_avx2_env(argv[0]);
    test_start_join();
    test_quantiser_sigmoid();
    printf("%d checks, %d failed\n%s\n", g_checks, g_fail, g_fail ? "ALL: FAIL" : "ALL: PASS");
    return g_fail ? 1 : 0;
}
