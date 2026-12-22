// t_chain — the GPU chain of consecutive MoE blocks (GDP mixer) with real weights and no host in the way: routed sum, up
// projection, residual pass, router, readback, mixer, shared expert, in the engine's order. Times it with one pair of
// events around all blocks (the weights are cold: one pass reads far more than the L2 holds) and checks that every
// scheduling variant leaves the same bits in the residual streams and the router outputs.
//   t_chain.exe <checkpoint> [--blocks a,b,...] [--reps N] [--mix-mb 2,8,...] [--no-chain] [--no-experts]
// Variants: the bits of EngineOptions::gpu_ahead (weight run-ahead), 32 = linear_tune.ffn1_w2pre.
// Second part: experts_run_y (random records in a cold slab) for a list of ExpertYTune geometries.
#include "../src/gpu/expert.h"
#include "../src/gpu/gdp.h"
#include "../src/gpu/linear.h"
#include "../src/gpu/small.h"
#include "../src/load/ckpt.h"
#include "../src/load/dense.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <string>
using namespace nc;

static int fails = 0;

struct Blk {
    gpu::Mat wq{}, wo{}, gd{}, up{}, sw1{}, sw2{};
    gpu::GdpCore* gdp = nullptr;
    gpu::dptr g_mix = 0, g_ffn = 0, g_sc = 0, lnorm = 0;
    ConnConst c_mix, c_ffn;
    f32 r_sc[3];
};
static HostMat cat_rows(const HostMat& a, const HostMat& b) {
    HostMat m = a;
    m.rows += b.rows;
    m.w.insert(m.w.end(), b.w.begin(), b.w.end());
    m.s.insert(m.s.end(), b.s.begin(), b.s.end());
    return m;
}
static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

// What an L2-warm matrix is worth: each product cold, after itself (warm), and behind kernels that touch its weights first
static const char* WARM_KSRC = R"KS(
extern "C" __global__ void warm(const unsigned char* p, unsigned lines, int mode, unsigned* sink) {
    unsigned acc = 0;
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < lines; i += gridDim.x * blockDim.x) {
        const unsigned char* q = p + 128ull * i;
        if (mode == 0) asm volatile("prefetch.global.L2 [%0];" :: "l"(q));
        else if (mode == 1) { for (int k = 0; k < 128; k += 32) asm volatile("prefetch.global.L2 [%0];" :: "l"(q + k)); }
        else if (mode == 2) { for (int k = 0; k < 128; k += 32) acc ^= *(const volatile unsigned*)(q + k); }
        else if (mode == 3) acc ^= *(const volatile unsigned*)q;
    }
    if (acc == 0x12345678u) *sink = acc;
}
)KS";
static void warm_probe(const std::vector<Blk>& bl, gpu::dptr x, gpu::dptr y, int reps) {
    gpu::Module* m = gpu::compile("t_warm", WARM_KSRC);
    gpu::Fn f = gpu::function(m, "warm");
    gpu::dptr sink = gpu::alloc(16);
    gpu::Event e0 = gpu::event_create(false, true), e1 = gpu::event_create(false, true), e2 = gpu::event_create(false, true);
    struct M { const char* name; const gpu::Mat Blk::*w; };
    const M ms[] = {{"up", &Blk::up}, {"gate|down", &Blk::gd}, {"wo", &Blk::wo}};
    for (const M& mm : ms)
        for (int mode = -2; mode < 4; mode++) {
            std::vector<double> t, tw;
            for (int r = 0; r < reps; r++) {
                const Blk& k = bl[(size_t)r % bl.size()];
                const gpu::Mat& w = k.*(mm.w);
                gpu::mv(bl[(size_t)(r + 1) % bl.size()].wq, x, y, 1);          // 87 MB of other weights: the L2 is cold
                gpu::record(e0);
                if (mode == -1) gpu::mv(w, x, y, 1);
                if (mode >= 0) {
                    gpu::dptr p = w.w;
                    u32 lines = (u32)((size_t)w.rows * gpu::p12_row_bytes(w.cols) / 128);
                    int md = mode;
                    gpu::launch1(f, 64, 512, p, lines, md, sink);
                }
                gpu::record(e1);
                gpu::mv(w, x, y, 1);
                gpu::record(e2);
                gpu::event_wait(e2);
                t.push_back(1e3 * (double)gpu::event_ms(e1, e2));
                tw.push_back(1e3 * (double)gpu::event_ms(e0, e1));
            }
            static const char* const nm[] = {"cold", "warm (itself before)", "prefetch, 128-byte steps", "prefetch, 32-byte steps", "loads, 32-byte steps", "loads, 128-byte steps"};
            printf("BENCH warm %-9s %-26s product %6.2f us, the kernel before it %6.2f us\n", mm.name, nm[mode + 2], median(t), median(tw));
        }
    gpu::release(sink);
}

static void chain(const char* ckdir, std::vector<int> blocks, int reps, const std::vector<int>& mixmb) {
    Checkpoint ck = Checkpoint::open(ckdir);
    const ModelConfig& c = ck.cfg;
    gpu::linear_set_pack12(true);
    std::vector<Blk> bl;
    for (int b : blocks) {
        BlockHost hb = load_block(ck, b);
        if (hb.spec.mixer != 'M' || hb.spec.ffn != 'E') { printf("block %d is not a GDP + MoE block\n", b); fails++; return; }
        Blk k;
        k.wq = gpu::mat_upload(cat_rows(hb.gdp.wqkvg, hb.gdp.wdb));
        k.wo = gpu::mat_upload(hb.gdp.wo);
        k.gd = gpu::mat_upload(hb.moe.gate_down);
        k.up = gpu::mat_upload(hb.moe.up);
        k.sw1 = gpu::mat_upload(hb.moe.sw1);
        k.sw2 = gpu::mat_upload_cols(hb.moe.sw2);
        k.gdp = gpu::gdp_create(c, hb.gdp.conv, hb.gdp.negA, hb.gdp.dt_bias, hb.gdp.onorm);
        k.g_mix = gpu::upload_new(hb.g_mix); k.g_ffn = gpu::upload_new(hb.g_ffn); k.g_sc = gpu::upload_new(hb.g_sc); k.lnorm = gpu::upload_new(hb.moe.lnorm);
        k.c_mix = hb.c_mix; k.c_ffn = hb.c_ffn;
        memcpy(k.r_sc, hb.r_sc, sizeof k.r_sc);
        bl.push_back(k);
    }
    const size_t H = (size_t)c.dim, L = (size_t)c.latent, E = (size_t)c.n_experts, K = (size_t)c.top_k;
    auto fl = [](size_t n) { return gpu::alloc_n<f32>(n); };
    gpu::dptr S = fl(3 * H), S0 = fl(3 * H), x = fl(H), xs = fl(H), f = fl(H), u = fl(H), u2 = fl(H), gd = fl(E + L), yg = fl(K * L), zn = fl(L), routed = fl(H),
              tmp = fl((size_t)c.shared_hidden), q = fl(65536), y = fl((size_t)c.gdp_odim()), gd_d = 0, flag_d = 0;
    f32* gd_h = (f32*)gpu::alloc_mapped((E + L) * 4 * bl.size(), &gd_d);
    u32* flag_h = (u32*)gpu::alloc_mapped(64, &flag_d);
    (void)flag_h;
    std::vector<f32> r(std::max(3 * H, K * L));
    u64 s = 12345;
    auto rnd = [&] { s = s * 6364136223846793005ull + 1442695040888963407ull; return (f32)((double)(s >> 33) / 2147483648.0 - 0.5); };
    for (auto& v : r) v = rnd();
    gpu::upload(S0, r.data(), 3 * H * 4);
    for (auto& v : r) v = 0.1f * rnd();
    gpu::upload(yg, r.data(), K * L * 4);
    std::vector<f32> w(K, 0.2f);
    gpu::Event e0 = gpu::event_create(false, true), e1 = gpu::event_create(false, true);
    u32 seq = 0;
    auto pass = [&](int mask, int mb) {
        gpu::linear_tune.ffn1_w2pre = (mask & 32) != 0;
        for (Blk& k : bl) gpu::gdp_reset(k.gdp);
        gpu::copy(S, S0, 3 * H * 4);
        gpu::fill8(u2, 0, H * 4);
        gpu::record(e0);
        for (size_t i = 0; i < bl.size(); i++) {
            Blk& k = bl[i];
            Blk& p = bl[(i + bl.size() - 1) % bl.size()];             // the block before: its routed sum, up, FFN write
            if (mask & 1) { gpu::run_ahead_mat(p.up); gpu::run_ahead_mat(k.gd); }
            gpu::moe_sum_rmsnorm(yg, 0, (1u << K) - 1, w.data(), (int)K, p.lnorm, 0, zn, (int)L, c.norm_eps);
            gpu::mv(p.up, zn, routed, 1);
            gpu::Read rd[2];
            memcpy(rd[0].r, k.c_mix.r, 12); rd[0].gain = k.g_mix; rd[0].out = x;
            memcpy(rd[1].r, k.r_sc, 12); rd[1].gain = k.g_sc; rd[1].out = xs;
            if (mask & 2) gpu::run_ahead_mat(k.gd);
            gpu::residual_n(S, 1, (int)H, routed, u2, p.c_ffn.w, p.c_ffn.rho, rd, 2, c.norm_eps);
            gpu::mv(k.gd, xs, gd, 1);
            if (mask & 4) gpu::run_ahead_mat(k.wq, (size_t)mb << 20);
            gpu::to_host(gd, gd_d + i * (E + L) * 4, (int)(E + L), flag_d, ++seq);
            gpu::mv(k.wq, x, q, 1);
            if (mask & 8) gpu::run_ahead_mat(k.wo);
            gpu::gdp_step(k.gdp, q, q + (gpu::dptr)gpu::gdp_dims(k.gdp).qkvg_cols() * 4, y, 1);
            gpu::mv(k.wo, y, u, 1);
            gpu::Read rf;
            memcpy(rf.r, k.c_ffn.r, 12); rf.gain = k.g_ffn; rf.out = f;
            if (mask & 16) gpu::run_ahead_mat(k.sw1);
            gpu::residual_n(S, 1, (int)H, u, 0, k.c_mix.w, k.c_mix.rho, &rf, 1, c.norm_eps);
            gpu::ffn_s(k.sw1, k.sw2, f, tmp, u2, 1, c.act_clamp, -1);
        }
        gpu::record(e1);
        gpu::event_wait(e1);
        gpu::linear_tune.ffn1_w2pre = false;
        return 1e3 * (double)gpu::event_ms(e0, e1) / (double)bl.size();
    };
    warm_probe(bl, S0, q, 64);
    struct V { int mask, mb; };
    std::vector<V> vs = {{0, 0}};
    for (int m : {0, 1, 2, 3, 8, 16, 24, 32}) vs.push_back({m, 0});
    for (int mb : mixmb) { vs.push_back({4, mb}); vs.push_back({63, mb}); vs.push_back({62, mb}); }
    std::vector<u32> ref, got(3 * H), refg;
    for (const V& v : vs) {
        pass(v.mask, v.mb);
        gpu::download(got.data(), S, 3 * H * 4);
        std::vector<u32> g((u32*)gd_h, (u32*)gd_h + (E + L) * bl.size());
        if (ref.empty()) {
            ref = got; refg = g;
            size_t bad = 0;
            for (u32 b : got) bad += (b & 0x7F800000u) == 0x7F800000u;
            printf("chain: %zu blocks, %zu non-finite stream values\n", bl.size(), bad);
        }
        const bool ok = ref == got && refg == g;
        if (!ok) fails++;
        printf("  mask %2d mix %2d MB: %s\n", v.mask, v.mb, ok ? "same bits" : "DIFFERENT");
    }
    // ---- the doorbell gate that reads the next weights while it waits: gate .. mixer product, without the time it waited
    {
        gpu::dptr bell_d = 0, res_d = 0, spin_d = 0;
        volatile u32* bell = (volatile u32*)gpu::alloc_mapped(64, &bell_d);
        gpu::alloc_mapped(64, &res_d);
        volatile u32* spin = (volatile u32*)gpu::alloc_mapped(64, &spin_d);
        gpu::Bell B;
        B.bell_d = bell_d; B.run_d = gpu::alloc(16); B.res_d = res_d; B.limit_us = 20000;
        gpu::fill8(B.run_d, 0, 16);
        *bell = 0;
        u32 g = 0;
        for (int geo : {4002, 4001, 2002, 2004, 1004, 1008, 604, 610})
        for (int delay : {0, 20, 60})
            for (int mb : {-1, 0, 24}) {
                if (mb < 0 && geo != 4002) continue;
                gpu::ahead_tune.blocks = geo / 100; gpu::ahead_tune.loads = geo % 100;
                std::vector<double> tt;
                for (int rep = 0; rep < 48; rep++) {
                    Blk& k = bl[(size_t)rep % bl.size()];
                    Blk& p = bl[((size_t)rep + bl.size() - 1) % bl.size()];
                    gpu::mv(bl[((size_t)rep + 3) % bl.size()].wq, S0, q, 1);
                    ++g;
                    if (delay == 0) *bell = g;
                    gpu::record(e0);
                    if (mb >= 0) { gpu::run_ahead_mat(p.up); gpu::run_ahead_mat(k.gd); gpu::run_ahead_mat(k.wq, (size_t)mb << 20); }
                    gpu::moe_sum_rmsnorm_gated(yg, 0, (1u << K) - 1, w.data(), (int)K, p.lnorm, 0, zn, (int)L, c.norm_eps, B, g, spin_d);
                    gpu::mv(p.up, zn, routed, 1);
                    gpu::Read rd[2];
                    memcpy(rd[0].r, k.c_mix.r, 12); rd[0].gain = k.g_mix; rd[0].out = x;
                    memcpy(rd[1].r, k.r_sc, 12); rd[1].gain = k.g_sc; rd[1].out = xs;
                    gpu::residual_n(S, 1, (int)H, routed, u2, p.c_ffn.w, p.c_ffn.rho, rd, 2, c.norm_eps);
                    gpu::mv(k.gd, xs, gd, 1);
                    gpu::to_host(gd, gd_d, (int)(E + L), flag_d, ++seq);
                    gpu::mv(k.wq, x, q, 1);
                    gpu::record(e1);
                    gpu::flush();
                    if (delay) {
                        while (!gpu::event_done(e0)) {}
                        Timer tm;
                        while (tm.sec() * 1e6 < delay) {}
                        *bell = g;
                    }
                    gpu::event_wait(e1);
                    tt.push_back(1e3 * (double)gpu::event_ms(e0, e1) - (double)*spin);
                }
                printf("BENCH gate, doorbell after %3d us, geometry %d, run-ahead %s mix %2d MB: gate to mixer product %7.2f us without the wait (%u us)\n", delay, geo, mb < 0 ? "off" : "on ", mb < 0 ? 0 : mb,
                       median(tt), *spin);
            }
    }
    std::vector<std::vector<double>> t(vs.size()), d(vs.size());
    for (int rep = 0; rep < reps; rep++) {
        double base = 0;
        for (size_t j = 0; j < vs.size(); j++) {
            const size_t i = j;
            const double us = pass(vs[i].mask, vs[i].mb);
            if (!i) base = us;
            t[i].push_back(us); d[i].push_back(us - base);
        }
    }
    for (size_t i = 0; i < vs.size(); i++)
        printf("BENCH chain mask %2d mix %2d MB: %8.2f us per block (median), against mask 0 %+7.2f us\n", vs[i].mask, vs[i].mb, median(t[i]), median(d[i]));
    gpu::sync();
}

static void experts(const ModelConfig& c, int reps) {
    const int n_slots = 640;
    gpu::ExpertSlab* sl = gpu::slab_create(c, n_slots);
    std::vector<u8> rec(gpu::slab_record_bytes(sl));
    u64 s = 99;
    for (int i = 0; i < n_slots; i++) {
        if (i < 4) {
            for (auto& v : rec) { s = s * 6364136223846793005ull + 1442695040888963407ull; v = (u8)(s >> 40); }
            const size_t w1 = (size_t)c.exp_hidden * c.latent / 2, s1 = (size_t)c.exp_hidden * c.latent / 32, w2 = w1;
            for (size_t k = 0; k < s1; k++) rec[w1 + k] = (u8)(120 + rec[w1 + k] % 6);
            for (size_t k = w1 + s1 + w2; k < rec.size(); k++) rec[k] = (u8)(120 + rec[k] % 6);
        }
        gpu::slab_upload(sl, i, rec.data());
    }
    const int L = c.latent, K = c.top_k;
    gpu::dptr r = gpu::alloc_n<f32>((size_t)L), Y = gpu::alloc_n<f32>((size_t)L * K);
    std::vector<f32> x((size_t)L);
    for (auto& v : x) { s = s * 6364136223846793005ull + 1442695040888963407ull; v = (f32)((double)(s >> 33) / 2147483648.0 - 0.5); }
    gpu::upload(r, x.data(), x.size() * 4);
    std::vector<gpu::ExpertYTune> vs = {{32, 4, 4, 4, 0, 0}, {32, 4, 4, 4, 1, 0}, {32, 4, 4, 4, 0, 1}, {32, 4, 4, 4, 1, 1}, {16, 4, 4, 4, 0, 0}, {16, 4, 4, 4, 1, 0},
                                        {16, 4, 4, 4, 0, 1}, {16, 4, 4, 4, 1, 1}, {8, 4, 4, 4, 0, 0}, {8, 4, 4, 4, 0, 1}, {8, 8, 4, 4, 0, 0}, {8, 8, 4, 4, 0, 1}, {16, 8, 4, 4, 0, 0}, {16, 8, 4, 4, 0, 1},
                                        {32, 4, 2, 2, 0, 0}, {32, 4, 8, 4, 0, 0}, {32, 4, 8, 8, 0, 0}, {16, 4, 8, 4, 0, 1}, {16, 4, 2, 2, 0, 1}};
    gpu::Event e0 = gpu::event_create(false, true), e1 = gpu::event_create(false, true);
    std::vector<int> rows((size_t)K);
    for (int i = 0; i < K; i++) rows[(size_t)i] = i;
    int at = 0;
    auto run = [&](const gpu::ExpertYTune& t, int n, int calls, bool cold) {
        gpu::experty_tune = t;
        std::vector<int> sl_ids((size_t)K);
        gpu::record(e0);
        for (int k = 0; k < calls; k++) {
            for (int i = 0; i < n; i++) sl_ids[(size_t)i] = cold ? (at = (at + 37) % n_slots) : i;
            gpu::experts_run_y(sl, r, Y, n, sl_ids.data(), rows.data(), c.act_clamp);
        }
        gpu::record(e1);
        gpu::event_wait(e1);
        return 1e3 * (double)gpu::event_ms(e0, e1) / calls;
    };
    std::vector<u32> ref, got((size_t)L * 4);
    for (const auto& t : vs) {
        gpu::fill8(Y, 0xA5, (size_t)L * K * 4);
        run(t, 4, 1, false);
        gpu::download(got.data(), Y, got.size() * 4);
        if (ref.empty()) ref = got;
        if (ref != got) { fails++; printf("  experts %d,%d,%d,%d,%d,%d: DIFFERENT\n", t.r1, t.ru1, t.r2, t.ru2, t.pipe, t.w2pre); }
    }
    printf("experts: %zu geometries compared\n", vs.size());
    for (int n : {1, 3, 5, 8}) {
        std::vector<std::vector<double>> t(vs.size());
        for (int rep = 0; rep < reps; rep++)
            for (size_t i = 0; i < vs.size(); i++) t[i].push_back(run(vs[i], n, 40, true));
        for (size_t i = 0; i < vs.size(); i++)
            printf("BENCH experts n=%d %2d,%d,%d,%d,%d,%d: %7.2f us per call (median), against the first %+6.2f\n", n, vs[i].r1, vs[i].ru1, vs[i].r2, vs[i].ru2, vs[i].pipe, vs[i].w2pre,
                   median(t[i]), median(t[i]) - median(t[0]));
    }
    gpu::experty_tune = gpu::ExpertYTune();
    gpu::slab_free(sl);
}

int main(int argc, char** argv) {
    if (argc < 2) { printf("usage: t_chain <checkpoint> [--blocks a,b,...] [--reps N] [--mix-mb a,b] [--no-chain] [--no-experts]\n"); return 2; }
    std::vector<int> blocks = {8, 9, 13, 14, 18, 19, 23, 24}, mb = {4, 8, 16};
    int reps = 40;
    bool do_chain = true, do_exp = true;
    auto list = [](const char* p) { std::vector<int> v; while (*p) { v.push_back(atoi(p)); p = strchr(p, ','); if (!p) break; p++; } return v; };
    for (int i = 2; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--blocks" && i + 1 < argc) blocks = list(argv[++i]);
        else if (a == "--mix-mb" && i + 1 < argc) mb = list(argv[++i]);
        else if (a == "--reps" && i + 1 < argc) reps = atoi(argv[++i]);
        else if (a == "--no-chain") do_chain = false;
        else if (a == "--no-experts") do_exp = false;
        else { printf("unknown argument %s\n", a.c_str()); return 2; }
    }
    gpu::init();
    if (do_chain) chain(argv[1], blocks, reps, mb);
    if (do_exp) { Checkpoint ck = Checkpoint::open(argv[1]); experts(ck.cfg, std::max(3, reps / 4)); }
    printf("%s\n", fails ? "SOME FAILED" : "ALL: PASS");
    return fails ? 1 : 0;
}
