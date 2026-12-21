// t_canon.cpp — the canonical expert arithmetic of src/cpu/canon.h is computed BIT FOR BIT the same by
//   (1) canon::eval_canonical (scalar reference, generic dimensions),
//   (2) CpuExperts::evaluate_each (Nano: the AVX-512 pool kernel ek::Pool::evaluate_each; other sizes: the scalar path),
//   (3) gpu::experts_run_y (the GPU kernel),
// on synthetic experts (Nano and small generic sizes, odd numbers of hidden blocks, edge-case inputs: zero blocks, tiny,
// huge, mixed magnitudes, NaN-free) and on REAL experts of the checkpoint with real-looking latent inputs; and that the
// result of an expert does not depend on the other experts of the call, their order, or the CPU thread count.
// Also: gpu::moe_sum_rmsnorm against the host's rank-order sum (z bit-identical) and against add_rmsnorm (y), and
// timings of the canonical kernels against the earlier ones (--bench).
//
// usage: t_canon [--ckpt DIR] [--no-real] [--bench] [--bench-only]          prints "ALL: PASS" and returns 0 on success
#define NOMINMAX
#include <windows.h>
#include "../src/common/base.h"
#include "../src/cpu/canon.h"
#include "../src/cpu/cpuexp.h"
#include "../src/cpu/expert_kernel.h"
#include "../src/gpu/cuda.h"
#include "../src/gpu/expert.h"
#include "../src/gpu/small.h"
#include "../src/load/ckpt.h"
#include "../src/load/dense.h"

#include <algorithm>
#include <cstring>
#include <random>
#include <vector>

using namespace nc;
using gpu::dptr;

static int g_fail = 0, g_checks = 0;
#define EXPECT(cond, ...) do { g_checks++; if (!(cond)) { g_fail++; printf("FAIL: "); printf(__VA_ARGS__); printf("\n"); } } while (0)

static u32 fbits(f32 f) { u32 u; memcpy(&u, &f, 4); return u; }
// first differing index of two float arrays bitwise, -1 if identical
static long first_diff(const f32* a, const f32* b, size_t n) {
    for (size_t i = 0; i < n; i++) if (fbits(a[i]) != fbits(b[i])) return (long)i;
    return -1;
}

static ModelConfig dims_cfg(int L, int F, f32 clamp) {
    ModelConfig c{};
    c.latent = L; c.exp_hidden = F; c.act_clamp = clamp; c.top_k = 10; c.n_experts = 16;
    return c;
}

// random canonical record: codes uniform, scale bytes in [lo, hi]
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

// latent inputs of several kinds
static std::vector<f32> rand_x(int L, int kind, std::mt19937_64& rng) {
    std::normal_distribution<f32> nd(0.0f, 1.0f);
    std::vector<f32> x((size_t)L);
    for (int i = 0; i < L; i++) x[(size_t)i] = nd(rng);
    switch (kind) {
        case 0: break;                                                        // N(0,1)
        case 1: for (auto& v : x) v *= 0.05f; break;                         // small, like a real latent
        case 2: for (int i = 0; i < L; i++) if ((i / 32) % 3 == 1) x[(size_t)i] = 0.0f; break;   // whole zero blocks
        case 3: for (int i = 0; i < L; i++) x[(size_t)i] *= std::ldexp(1.0f, (int)(rng() % 60) - 30); break;   // wild magnitudes
        case 4: for (int i = 0; i < L; i++) x[(size_t)i] *= (i % 32 == 7) ? 1e4f : 1e-3f; break;              // one outlier per block
        case 5: for (auto& v : x) v *= 1e-30f; break;                        // tiny (subnormal products in a naive kernel)
        case 6: for (auto& v : x) v *= 3.0f; break;                          // large: many saturated activations
    }
    return x;
}

struct Gpu {
    gpu::ExpertSlab* slab = nullptr;
    dptr r = 0, Y = 0;
    int L = 0, F = 0;
    void make(int L_, int F_, int slots) {
        L = L_; F = F_;
        slab = gpu::slab_create_dims(L, F, 10, slots, nullptr, 8);
        r = gpu::alloc((size_t)L * 4);
        Y = gpu::alloc((size_t)40 * L * 4);
    }
    void free_() { gpu::slab_free(slab); gpu::release(r); gpu::release(Y); slab = nullptr; }
};

// compares the three implementations on a set of records and inputs. GPU: all n records at once, rows permuted.
static void compare_set(const char* what, CpuExperts& cpu, Gpu* g, const std::vector<std::vector<u8>>& canon_recs, int L, int F, f32 clamp,
                        const std::vector<std::vector<f32>>& xs) {
    const int n = (int)canon_recs.size();
    std::vector<std::vector<u8>> recs((size_t)n);
    std::vector<const u8*> rp((size_t)n);
    for (int k = 0; k < n; k++) {
        recs[(size_t)k].resize(cpu.record_bytes());
        cpu.to_record(canon_recs[(size_t)k].data(), recs[(size_t)k].data());
        rp[(size_t)k] = recs[(size_t)k].data();
    }
    if (g) for (int k = 0; k < n; k++) gpu::slab_upload(g->slab, k, canon_recs[(size_t)k].data());
    long worst = -1;
    int bad_cpu = 0, bad_gpu = 0, bad_sub = 0;
    for (size_t xi = 0; xi < xs.size(); xi++) {
        const f32* x = xs[xi].data();
        std::vector<f32> ref((size_t)n * L), yc((size_t)n * L, -7.0f), ys((size_t)n * L, -7.0f), yg((size_t)n * L, -7.0f);
        for (int k = 0; k < n; k++) canon::eval_canonical(canon_recs[(size_t)k].data(), L, F, clamp, x, ref.data() + (size_t)k * L);
        // CPU: all at once
        std::vector<f32*> outs((size_t)n);
        for (int k = 0; k < n; k++) outs[(size_t)k] = yc.data() + (size_t)k * L;
        cpu.evaluate_each(x, rp.data(), n, outs.data());
        for (int k = 0; k < n; k++) {
            const long d = first_diff(ref.data() + (size_t)k * L, yc.data() + (size_t)k * L, (size_t)L);
            if (d >= 0) {
                if (bad_cpu++ < 3) printf("  %s: CPU expert %d input %zu differs at %ld: ref %.9g (0x%08x) cpu %.9g (0x%08x)\n", what, k, xi, d,
                                          ref[(size_t)k * L + d], fbits(ref[(size_t)k * L + d]), yc[(size_t)k * L + d], fbits(yc[(size_t)k * L + d]));
            }
        }
        // CPU: the experts one by one in reverse order (other batch, other task distribution)
        for (int k = n - 1; k >= 0; k--) {
            f32* o = ys.data() + (size_t)k * L;
            cpu.evaluate_each(x, &rp[(size_t)k], 1, &o);
        }
        if (first_diff(yc.data(), ys.data(), yc.size()) >= 0) bad_sub++;
        // GPU: all at once, output rows permuted (row = n-1-k)
        if (g) {
            gpu::upload(g->r, x, (size_t)L * 4);
            std::vector<int> slots((size_t)n), rows((size_t)n);
            for (int k = 0; k < n; k++) { slots[(size_t)k] = k; rows[(size_t)k] = n - 1 - k; }
            gpu::experts_run_y(g->slab, g->r, g->Y, n, slots.data(), rows.data(), clamp);
            std::vector<f32> tmp((size_t)n * L);
            gpu::download(tmp.data(), g->Y, tmp.size() * 4);
            for (int k = 0; k < n; k++) memcpy(yg.data() + (size_t)k * L, tmp.data() + (size_t)(n - 1 - k) * L, (size_t)L * 4);
            for (int k = 0; k < n; k++) {
                const long d = first_diff(ref.data() + (size_t)k * L, yg.data() + (size_t)k * L, (size_t)L);
                if (d >= 0 && bad_gpu++ < 3)
                    printf("  %s: GPU expert %d input %zu differs at %ld: ref %.9g (0x%08x) gpu %.9g (0x%08x)\n", what, k, xi, d, ref[(size_t)k * L + d],
                           fbits(ref[(size_t)k * L + d]), yg[(size_t)k * L + d], fbits(yg[(size_t)k * L + d]));
            }
        }
        // sanity: the canonical output is close to a double-precision reference (it is a correct expert at all)
        std::vector<double> dz((size_t)L);
        for (int k = 0; k < n && k < 2; k++) {
            // double reference: plain decode, tanh-based activation (canon.h's polynomial differs by ~3e-7 relative)
            const u8* rc = canon_recs[(size_t)k].data();
            const u8 *c1 = rc, *s1 = c1 + (size_t)F * (L / 2), *c2 = s1 + (size_t)F * (L / 32), *s2 = c2 + (size_t)L * (F / 2);
            std::vector<double> h((size_t)F);
            for (int j = 0; j < F; j++) {
                double z = 0;
                for (int i = 0; i < L; i++) z += (double)canon::code_f((c1[(size_t)j * (L / 2) + i / 2] >> ((i & 1) * 4)) & 15) * std::ldexp(1.0, (int)s1[(size_t)j * (L / 32) + i / 32] - 127) * x[i];
                const double cc = clamp * std::tanh((z > 0 ? z : 0) / clamp);
                h[(size_t)j] = cc * cc;
            }
            double num = 0, den = 0;
            for (int o = 0; o < L; o++) {
                double y = 0;
                for (int j = 0; j < F; j++) y += (double)canon::code_f((c2[(size_t)o * (F / 2) + j / 2] >> ((j & 1) * 4)) & 15) * std::ldexp(1.0, (int)s2[(size_t)o * (F / 32) + j / 32] - 127) * h[(size_t)j];
                const double d = (double)ref[(size_t)k * L + o] - y;
                num += d * d; den += y * y;
            }
            const double rel = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
            if (rel > (double)worst * 0 + 1e-5 && den > 1e-60) printf("  %s: expert %d input %zu: canonical vs double reference l2 rel %.3g\n", what, k, xi, rel);
            EXPECT(!(rel > 1e-5) || den <= 1e-60, "%s: canonical output far from the double reference (l2 rel %.3g)", what, rel);
        }
    }
    EXPECT(bad_cpu == 0, "%s: CPU evaluate_each differs from canon::eval_canonical in %d expert(s)", what, bad_cpu);
    EXPECT(bad_sub == 0, "%s: CPU result of an expert depends on the batch it is evaluated in (%d inputs)", what, bad_sub);
    if (g) EXPECT(bad_gpu == 0, "%s: GPU experts_run_y differs from canon::eval_canonical in %d expert(s)", what, bad_gpu);
    printf("%s: %d experts x %zu inputs: CPU %s, GPU %s, batch-independent %s\n", what, n, xs.size(), bad_cpu ? "DIFFERS" : "bit-identical",
           g ? (bad_gpu ? "DIFFERS" : "bit-identical") : "not run", bad_sub ? "NO" : "yes");
}

static void synthetic(int L, int F, f32 clamp, int n, u64 seed, bool use_gpu) {
    std::mt19937_64 rng(seed);
    ModelConfig c = dims_cfg(L, F, clamp);
    CpuExperts cpu(c);
    std::vector<std::vector<u8>> recs;
    for (int k = 0; k < n; k++) recs.push_back(rand_record(L, F, rng, k == 0 ? 0 : 100, k == 0 ? 3 : 127));   // expert 0: tiny scales (subnormal)
    std::vector<std::vector<f32>> xs;
    for (int kind = 0; kind < 7; kind++) xs.push_back(rand_x(L, kind, rng));
    Gpu g;
    if (use_gpu) g.make(L, F, n);
    char what[128];
    snprintf(what, sizeof what, "synthetic L=%d F=%d clamp=%g (%s CPU path)", L, F, (double)clamp, cpu.fast() ? "fast" : "generic");
    compare_set(what, cpu, use_gpu ? &g : nullptr, recs, L, F, clamp, xs);
    if (use_gpu) g.free_();
}

// thread-count independence of the fast kernel
static void threads_check(const Checkpoint* ck) {
    ModelConfig c = dims_cfg(768, 4096, 16.0f);
    std::mt19937_64 rng(99);
    std::vector<std::vector<u8>> recs;
    for (int k = 0; k < 10; k++) recs.push_back(rand_record(768, 4096, rng));
    std::vector<f32> x = rand_x(768, 1, rng);
    std::vector<f32> first;
    int bad = 0;
    for (int th : {1, 3, 8, 0}) {
        CpuExperts cpu(c, th);
        if (!cpu.fast()) { printf("threads check skipped (no fast path)\n"); return; }
        std::vector<std::vector<u8>> rr(10, std::vector<u8>(cpu.record_bytes()));
        std::vector<const u8*> rp;
        for (int k = 0; k < 10; k++) { cpu.to_record(recs[(size_t)k].data(), rr[(size_t)k].data()); rp.push_back(rr[(size_t)k].data()); }
        std::vector<f32> y(10 * 768);
        std::vector<f32*> outs;
        for (int k = 0; k < 10; k++) outs.push_back(y.data() + (size_t)k * 768);
        for (int rep = 0; rep < 5; rep++) {
            cpu.evaluate_each(x.data(), rp.data(), 10, outs.data());
            if (first.empty()) first = y;
            else if (first_diff(first.data(), y.data(), y.size()) >= 0) bad++;
        }
    }
    (void)ck;
    EXPECT(bad == 0, "CPU evaluate_each depends on the thread count or the run (%d of 19 repetitions differ)", bad);
    printf("thread count 1 / 3 / 8 / all, 5 repetitions each: %s\n", bad ? "DIFFERENT" : "bit-identical");
}

static void real_experts(const Checkpoint& ck, bool use_gpu) {
    const ModelConfig& c = ck.cfg;
    if (c.latent != 768 || c.exp_hidden != 4096) { printf("real experts: not a Nano checkpoint, skipped\n"); return; }
    CpuExperts cpu(c);
    std::mt19937_64 rng(2024);
    std::vector<std::vector<u8>> recs;
    for (int ord : {0, 9, 27}) {
        std::vector<ExpertLoc> loc = expert_locs(ck, ord);
        for (int e : {1, 100, 255, 400, 511}) {
            std::vector<u8> r(expert_bytes(c));
            ck.read_bytes(loc[(size_t)e].shard, loc[(size_t)e].offset, r.size(), r.data());
            recs.push_back(std::move(r));
        }
    }
    std::vector<std::vector<f32>> xs;
    for (int kind : {0, 1, 1, 2, 4, 6}) xs.push_back(rand_x(c.latent, kind, rng));
    Gpu g;
    if (use_gpu) g.make(c.latent, c.exp_hidden, (int)recs.size());
    compare_set("real experts (3 MoE ordinals x 5)", cpu, use_gpu ? &g : nullptr, recs, c.latent, c.exp_hidden, c.act_clamp, xs);
    if (use_gpu) g.free_();
}

static void gpu_group_check() {
    const int L = 768, F = 4096, ne = 4, r_stride = L + 512;
    std::mt19937_64 rng(777);
    std::vector<std::vector<u8>> recs;
    for (int k = 0; k < ne; k++) recs.push_back(rand_record(L, F, rng));
    Gpu g;
    g.make(L, F, ne);
    for (int k = 0; k < ne; k++) gpu::slab_upload(g.slab, k, recs[(size_t)k].data());
    std::vector<f32> rbuf((size_t)4 * r_stride, 0.0f);
    std::vector<f32> ref[4][4];
    std::vector<f32> h((size_t)F);
    for (int b = 0; b < 4; b++) {
        auto xb = rand_x(L, 1, rng);
        memcpy(rbuf.data() + (size_t)b * r_stride + 512, xb.data(), (size_t)L * 4);
        for (int k = 0; k < ne; k++) {
            ref[b][k].resize((size_t)L);
            canon::eval_canonical(recs[(size_t)k].data(), L, F, 16.0f, xb.data(), ref[b][k].data(), h.data());
        }
    }
    gpu::dptr dr = gpu::upload_new(rbuf);
    gpu::dptr dY = gpu::alloc_n<f32>(16 * (size_t)L);
    int bad = 0;
    for (int B : {2, 3, 4}) {
        gpu::ExpertYGroup grps[4]{};
        grps[0] = {0, B, {0, 1, 2, 3}, {0, 1, 2, 3}};
        grps[1] = {1, 1, {B - 1, 0, 0, 0}, {4, 0, 0, 0}};
        grps[2] = {2, 2, {0, B - 1, 0, 0}, {5, 6, 0, 0}};
        grps[3] = {3, B >= 3 ? 3 : 2, {0, 1, 2, 0}, {7, 8, 9, 0}};
        gpu::experts_run_y_batch(g.slab, dr + 512 * 4, r_stride, dY, 4, grps, 16.0f);
        auto Y = gpu::download_vec<f32>(dY, 16 * (size_t)L);
        for (int gi = 0; gi < 4; gi++)
            for (int j = 0; j < grps[gi].m; j++)
                if (first_diff(Y.data() + (size_t)grps[gi].row[j] * L, ref[grps[gi].tok[j]][grps[gi].slot].data(), (size_t)L) >= 0) bad++;
    }
    gpu::release(dr); gpu::release(dY);
    g.free_();
    EXPECT(bad == 0, "GPU experts_run_y_batch (B=2..4, r_stride) differs from canon::eval_canonical in %d rows", bad);
    printf("GPU experts_run_y_batch (B=2..4, r_stride): %s\n", bad ? "DIFFERS" : "bit-identical");
}

static void sum_check() {
    std::mt19937_64 rng(5);
    std::normal_distribution<f32> nd(0.0f, 1.0f);
    for (int L : {32, 768, 1000}) {
        for (int k : {1, 4, 10}) {
            std::vector<f32> yg((size_t)k * L), yc((size_t)k * L), w((size_t)k), gain((size_t)L);
            for (auto& v : yg) v = nd(rng);
            for (auto& v : yc) v = nd(rng) * 1e-3f;
            for (auto& v : w) v = std::fabs(nd(rng)) * 0.3f;
            for (auto& v : gain) v = 1.0f + 0.1f * nd(rng);
            const u32 mask = (u32)(rng() & ((1u << k) - 1u));
            std::vector<const f32*> rows((size_t)k);
            for (int i = 0; i < k; i++) rows[(size_t)i] = ((mask >> i) & 1u) ? yg.data() + (size_t)i * L : yc.data() + (size_t)i * L;
            std::vector<f32> zref((size_t)L);
            canon::weighted_sum(rows.data(), w.data(), k, L, zref.data());
            dptr dyg = gpu::upload_new(yg), dg = gpu::upload_new(gain), dz = gpu::alloc((size_t)L * 4), dy = gpu::alloc((size_t)L * 4), dy2 = gpu::alloc((size_t)L * 4);
            dptr dycd = 0;
            f32* ych = (f32*)gpu::alloc_mapped(yc.size() * 4, &dycd);
            memcpy(ych, yc.data(), yc.size() * 4);
            gpu::moe_sum_rmsnorm(dyg, dycd, mask, w.data(), k, dg, dz, dy, L, 1e-6f);
            gpu::add_rmsnorm(dz, 0, dg, 0, dy2, 1, L, 1e-6f);
            std::vector<f32> z((size_t)L), y((size_t)L), y2((size_t)L);
            gpu::download(z.data(), dz, (size_t)L * 4);
            gpu::download(y.data(), dy, (size_t)L * 4);
            gpu::download(y2.data(), dy2, (size_t)L * 4);
            EXPECT(first_diff(z.data(), zref.data(), (size_t)L) < 0, "moe_sum_rmsnorm L=%d k=%d: z differs from the host rank-order sum", L, k);
            EXPECT(first_diff(y.data(), y2.data(), (size_t)L) < 0, "moe_sum_rmsnorm L=%d k=%d: y differs from add_rmsnorm(z)", L, k);
            gpu::sync();
            gpu::free_pinned(ych);
            for (dptr p : {dyg, dg, dz, dy, dy2}) gpu::release(p);
        }
    }
    printf("moe_sum_rmsnorm: z bit-identical to the host rank-order sum, y to add_rmsnorm(z) (L 32 / 768 / 1000, k 1 / 4 / 10, random masks)\n");
}

static double now_ms() { LARGE_INTEGER c, f; QueryPerformanceCounter(&c); QueryPerformanceFrequency(&f); return (double)c.QuadPart * 1e3 / (double)f.QuadPart; }

// cost of the canonical kernels against the earlier ones on real-sized random experts (cold: a large slab / arena cycled)
static void bench(const Checkpoint* ck) {
    (void)ck;
    const int L = 768, F = 4096;
    ModelConfig c = dims_cfg(L, F, 16.0f);
    std::mt19937_64 rng(77);
    // GPU: 300 slots (1 GB) cycled 10 at a time, so that every call reads cold experts
    const int NS = 300;
    gpu::ExpertSlab* slab = gpu::slab_create_dims(L, F, 10, NS, nullptr, 32);
    {
        std::vector<u8> r = rand_record(L, F, rng);
        for (int s = 0; s < NS; s++) { r[(size_t)s % 1000] ^= (u8)s; gpu::slab_upload(slab, s, r.data()); }
    }
    dptr dr = gpu::alloc((size_t)L * 4), dz = gpu::alloc((size_t)L * 4), dY = gpu::alloc((size_t)10 * L * 4);
    std::vector<f32> x = rand_x(L, 1, rng);
    gpu::upload(dr, x.data(), (size_t)L * 4);
    std::vector<int> slots(10), rows(10), n1(1, 10);
    std::vector<f32> w(10, 0.3f);
    for (int i = 0; i < 10; i++) rows[(size_t)i] = i;
    auto run = [&](bool y, int it) {
        for (int i = 0; i < 10; i++) slots[(size_t)i] = (it * 10 + i) % NS;
        if (y) gpu::experts_run_y(slab, dr, dY, 10, slots.data(), rows.data(), 16.0f);
        else gpu::experts_run(slab, dr, dz, 1, n1.data(), slots.data(), w.data(), 16.0f);
    };
    for (int it = 0; it < 40; it++) { run(false, it); run(true, it); }
    gpu::sync();
    for (int pass = 0; pass < 3; pass++)
        for (bool y : {false, true}) {
            const int N = 300;
            gpu::sync();
            const double t0 = now_ms();
            for (int it = 0; it < N; it++) run(y, it + pass * 7);
            gpu::sync();
            const double t = (now_ms() - t0) / N;
            printf("RESULT gpu_%s_10cold_us %.1f\n", y ? "experts_run_y" : "experts_run", t * 1e3);
        }
    // the routed sum: moe_sum_rmsnorm (10 rows, 4 of them from host-mapped memory) against add_rmsnorm (z_gpu + mapped z_cpu)
    {
        dptr dg = gpu::alloc((size_t)L * 4), dzn = gpu::alloc((size_t)L * 4), dyc = 0, dzc = 0;
        f32* ych = (f32*)gpu::alloc_mapped((size_t)10 * L * 4, &dyc);
        f32* zch = (f32*)gpu::alloc_mapped((size_t)L * 4, &dzc);
        for (int i = 0; i < 10 * L; i++) ych[i] = 0.01f * (f32)(i % 97);
        for (int i = 0; i < L; i++) zch[i] = 0.02f;
        gpu::upload(dg, x.data(), (size_t)L * 4);
        const u32 mask = 0x3F;                                   // 6 GPU rows, 4 CPU rows
        for (int pass = 0; pass < 3; pass++)
            for (int which = 0; which < 2; which++) {
                const int N = 2000;
                gpu::sync();
                const double t0 = now_ms();
                for (int it = 0; it < N; it++) {
                    if (which) gpu::moe_sum_rmsnorm(dY, dyc, mask, w.data(), 10, dg, 0, dzn, L, 1e-6f);
                    else gpu::add_rmsnorm(dz, dzc, dg, 0, dzn, 1, L, 1e-6f);
                }
                gpu::sync();
                printf("RESULT gpu_%s_us %.2f\n", which ? "moe_sum_rmsnorm_10rows_4mapped" : "add_rmsnorm_1mapped", (now_ms() - t0) / N * 1e3);
            }
        gpu::free_pinned(ych);
        gpu::free_pinned(zch);
        gpu::release(dg);
        gpu::release(dzn);
    }
    gpu::slab_free(slab);
    for (dptr p : {dr, dz, dY}) gpu::release(p);
    // CPU: 10 experts, L3-cold (60 records cycled = 200 MB) and warm (the same 10)
    CpuExperts cpu(c);
    if (!cpu.fast()) return;
    const int NR = 60;
    std::vector<u8> arena((size_t)NR * cpu.record_bytes() + 64);
    u8* base = (u8*)(((uintptr_t)arena.data() + 63) & ~(uintptr_t)63);
    {
        std::vector<u8> r = rand_record(L, F, rng);
        for (int s = 0; s < NR; s++) { r[(size_t)s % 1000] ^= (u8)s; cpu.to_record(r.data(), base + (size_t)s * cpu.record_bytes()); }
    }
    std::vector<f32> z(L), Y(10 * L);
    std::vector<f32*> outs;
    for (int i = 0; i < 10; i++) outs.push_back(Y.data() + (size_t)i * L);
    for (int pass = 0; pass < 2; pass++)
        for (int nn : {1, 2, 4, 10})
            for (bool warm : {false, true})
                for (bool y : {false, true}) {
                    std::vector<double> ts;
                    for (int it = 0; it < 300; it++) {
                        const u8* rp[10];
                        for (int i = 0; i < nn; i++) rp[i] = base + (size_t)((warm ? i : (it * nn + i) % NR)) * cpu.record_bytes();
                        const double t0 = now_ms();
                        if (y) cpu.evaluate_each(x.data(), rp, nn, outs.data());
                        else cpu.evaluate(x.data(), rp, w.data(), nn, z.data());
                        ts.push_back(now_ms() - t0);
                    }
                    std::sort(ts.begin(), ts.end());
                    printf("RESULT cpu_%s_%d_%s_us median %.1f p90 %.1f\n", y ? "evaluate_each" : "evaluate", nn, warm ? "warm" : "cold", ts[ts.size() / 2] * 1e3,
                           ts[ts.size() * 9 / 10] * 1e3);
                }
}

int main(int argc, char** argv) {
    const char* env = getenv("NC_CKPT");
    std::string dir = env && *env ? env : "<NC_CKPT not set>";
    bool real = true, do_bench = false, only_bench = false;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--no-real")) real = false;
        else if (!strcmp(argv[i], "--bench")) do_bench = true;
        else if (!strcmp(argv[i], "--bench-only")) do_bench = only_bench = true;
        else if (!strcmp(argv[i], "--ckpt") && i + 1 < argc) dir = argv[++i];
        else die("unknown argument %s", argv[i]);
    }
    gpu::init();
    if (gpu::mem_free() < ((size_t)2 << 30)) die("t_canon: less than 2 GB of VRAM free (%.2f GB)", gpu::mem_free() / 1e9);
    printf("GPU %s, %.2f GB free\n", gpu::device_name(), gpu::mem_free() / 1e9);
    if (!only_bench) {
        synthetic(32, 64, 4.0f, 3, 1, true);
        synthetic(64, 96, 16.0f, 4, 2, true);           // odd number of hidden blocks (3): a task with one block
        synthetic(96, 160, 7.5f, 3, 3, true);           // clamp not a power of two
        synthetic(768, 4096, 16.0f, 6, 4, true);        // Nano: fast CPU path
        threads_check(nullptr);
        gpu_group_check();
        sum_check();
        if (real) {
            Checkpoint ck = Checkpoint::open(dir);
            real_experts(ck, true);
        }
    }
    if (do_bench) bench(nullptr);
    printf("%d checks, %d failed\n%s\n", g_checks, g_fail, g_fail ? "ALL: FAIL" : "ALL: PASS");
    return g_fail ? 1 : 0;
}
