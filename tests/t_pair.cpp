// t_pair.cpp - two consecutive tokens in one step (Engine::step_pair, docs/DESIGN.md): every row bit-identical to a step of its
// own, and a token that is taken back leaves no trace.
//
//   A. the two-row kernels at the real model's dimensions against their one-row forms: mixer step, attention around every length
//      where the split of the context changes, routed sum with its gate, GPU experts, CPU experts (both record layouts);
//   B. the engine on tiny checkpoints with the tier manager (VRAM, RAM and SSD experts, promotions): logits of every position,
//      the final state and the usage counts, for right and wrong second tokens at random and at every split length;
//      and Engine::rewind from the end to the middle.
// Needs NC_ROOT and NC_PY (env.ps1) for B. No option.
#include <algorithm>
#include <cstdio>
#include <memory>
#include <random>

#include "../src/cpu/canon.h"
#include "../src/cpu/compact.h"
#include "../src/cpu/cpuexp.h"
#include "../src/cpu/expert_kernel.h"
#include "../src/gpu/attn.h"
#include "../src/gpu/expert.h"
#include "../src/gpu/gdp.h"
#include "../src/gpu/graph.h"
#include "../src/gpu/small.h"
#include "../src/model/engine.h"
#include "../src/tier/tprov.h"

#define NOMINMAX
#include <windows.h>

using namespace nc;
using gpu::dptr;

static int g_checks = 0, g_fails = 0;
template <class... A>
static void check(bool ok, const char* fmt, A... a) {
    g_checks++;
    g_fails += !ok;
    printf("  %s  ", ok ? "ok  " : "FAIL");
    printf(fmt, a...);
    printf("\n");
}

typedef std::mt19937_64 Rng;
static std::vector<f32> noise(Rng& r, size_t n, f32 s = 1.0f) {
    std::normal_distribution<f32> d(0.0f, s);
    std::vector<f32> v(n);
    for (f32& x : v) x = d(r);
    return v;
}
static std::vector<f32> get(dptr p, size_t n) { std::vector<f32> v(n); gpu::download(v.data(), p, n * 4); return v; }
static bool same(const std::vector<f32>& a, const std::vector<f32>& b) { return a.size() == b.size() && !memcmp(a.data(), b.data(), a.size() * 4); }
static dptr up(const std::vector<f32>& v) { return gpu::upload_new(v); }

// ------------------------------------------------------------------------------------------------ A
static void test_gdp() {
    const gpu::GdpDims d{24, 128, 64, 3, 4, 1e-5f};
    Rng r(1);
    std::vector<f32> negA = noise(r, 24), dtb = noise(r, 24);
    for (f32& x : negA) x = -std::exp(x - 3.0f);
    const std::vector<f32> conv = noise(r, (size_t)d.channels() * 4, 0.5f), on = noise(r, 24 * 64);
    gpu::GdpCore* a = gpu::gdp_create(d, conv, negA, dtb, on);
    gpu::GdpCore* b = gpu::gdp_create(d, conv, negA, dtb, on);
    const size_t Q = (size_t)d.qkvg_cols(), D = (size_t)d.db_cols(), W = Q + D, Y = (size_t)d.out_cols(), ns = 24 * 64 * 128, nh = (size_t)d.channels() * 3;
    dptr S0 = gpu::alloc_n<f32>(ns), H0 = gpu::alloc_n<f32>(nh), ya = gpu::alloc_n<f32>(2 * Y), yb = gpu::alloc_n<f32>(2 * Y);
    int bad = 0, undone = 0;
    for (int t = 0; t < 40; t++) {
        const std::vector<f32> x = noise(r, 2 * W);
        dptr p = up(x);
        gpu::gdp_step(a, p, p + Q * 4, ya, 1);
        const std::vector<f32> s1 = get(gpu::gdp_S(a), ns), h1 = get(gpu::gdp_hist(a), nh);
        gpu::gdp_step_pair(b, p, p + Q * 4, yb, (int)W, (int)W, S0, H0);
        bad += !same(get(S0, ns), s1) || !same(get(H0, nh), h1);
        if (t % 3 == 2) {                                   // the second token is taken back
            bad += !same(get(ya, Y), get(yb, Y));
            gpu::copy(gpu::gdp_S(b), S0, ns * 4);
            gpu::copy(gpu::gdp_hist(b), H0, nh * 4);
            undone++;
        } else {
            gpu::gdp_step(a, p + W * 4, p + (W + Q) * 4, ya + Y * 4, 1);
            bad += !same(get(ya, 2 * Y), get(yb, 2 * Y));
        }
        bad += !same(get(gpu::gdp_S(a), ns), get(gpu::gdp_S(b), ns)) || !same(get(gpu::gdp_hist(a), nh), get(gpu::gdp_hist(b), nh));
        gpu::release(p);
    }
    check(!bad, "mixer step: 40 pairs (%d second tokens taken back), outputs, state after each token: %d differences", undone, bad);
    for (dptr p : {S0, H0, ya, yb}) gpu::release(p);
    gpu::gdp_destroy(a);
    gpu::gdp_destroy(b);
}

static void test_attn() {
    const gpu::AttDims d{3072, 16, 256, 4, 128, 2048, 1e-6f};
    Rng r(2);
    const std::vector<f32> qw = noise(r, 3072), qb = noise(r, 3072), kw = noise(r, 128), kb = noise(r, 128);
    for (int fp8 = 0; fp8 < 2; fp8++) {
        gpu::AttOpts o;
        o.fp8 = o.fp8_query = fp8 != 0;
        const int ctx = 3000;
        gpu::AttCore* c[2];
        for (auto& x : c) x = gpu::attn_create(d, qw, qb, kw, kb, ctx, o);
        const size_t Q = (size_t)d.qkv_cols(), I = (size_t)d.ikw_cols(), IQ = (size_t)d.iq_cols(), O = (size_t)d.out_cols();
        dptr oa = gpu::alloc_n<f32>(2 * O), ob = gpu::alloc_n<f32>(2 * O);
        // the same cached rows in both
        dptr q4 = up(noise(r, 4 * Q)), i4 = up(noise(r, 4 * I)), iq4 = up(noise(r, 4 * IQ));
        int bad = 0, n = 0;
        std::string at;
        for (int p = 0; p < 2600;) {
            bool edge = false;
            for (int L : {512, 1024, 1536, 2048, 2304}) edge |= std::abs(p + 1 - L) <= 3;
            if (!edge) {                                    // fill: four rows at a time, the attention result is not looked at
                int m = 4;
                for (int L : {512, 1024, 1536, 2048, 2304}) if (p + 1 < L - 3) m = std::min(m, L - 3 - (p + 1));
                if (p % 64 == 0) { gpu::release(q4); gpu::release(i4); q4 = up(noise(r, 4 * Q)); i4 = up(noise(r, 4 * I)); }
                for (auto* x : c) gpu::attn_step(x, q4, i4, iq4, oa, m, p);
                p += m;
                continue;
            }
            dptr q = up(noise(r, 2 * Q)), k = up(noise(r, 2 * I)), iq = up(noise(r, 2 * IQ));
            gpu::attn_step(c[0], q, k, iq, oa, 1, p);
            gpu::attn_step(c[0], q + Q * 4, k + I * 4, iq + IQ * 4, oa + O * 4, 1, p + 1);
            gpu::attn_step(c[1], q, k, iq, ob, 2, p);
            const std::vector<f32> A = get(oa, 2 * O), B = get(ob, 2 * O);
            if (!same(A, B)) { bad++; at += strf(" %d", p); }
            n++;
            for (dptr x : {q, k, iq}) gpu::release(x);
            p++;                                            // the next pair overwrites the second row: every length twice, in both rows
            for (auto* x : c) gpu::attn_truncate(x, p);
        }
        check(!bad, "attention, %s caches: %d pairs at the lengths 512, 1024, 1536, 2048, 2304 +- 3: %d differ%s", fp8 ? "FP8" : "fp32", n, bad, at.c_str());
        for (dptr x : {oa, ob, q4, i4, iq4}) gpu::release(x);
        for (auto* x : c) gpu::attn_destroy(x);
    }
}

static std::vector<u8> record(Rng& r) {
    std::vector<u8> v(ek::RECORD_BYTES);
    for (size_t i = 0; i < v.size(); i += 8) { const u64 x = r(); memcpy(&v[i], &x, 8); }
    for (size_t i = ek::CANON_W1_NIB; i < ek::CANON_W1_NIB + ek::CANON_W1_SCALE; i++) v[i] = (u8)(110 + v[i] % 12);
    for (size_t i = ek::RECORD_BYTES - ek::CANON_W2_SCALE; i < ek::RECORD_BYTES; i++) v[i] = (u8)(110 + v[i] % 12);
    return v;
}

static void test_experts() {
    Rng r(3);
    const int N = 6, L = 768, K = 10;
    std::vector<std::vector<u8>> can;
    for (int i = 0; i < N; i++) can.push_back(record(r));
    const std::vector<f32> x = noise(r, 2 * 1280, 2.0f);
    const f32* r0 = x.data();
    const f32* r1 = x.data() + 1280;
    // which input uses which record, and where the rows go
    const int use[N] = {3, 1, 2, 3, 2, 1};
    // ---- CPU, raw and compact records
    ModelConfig mc;
    mc.latent = 768; mc.exp_hidden = 4096; mc.act_clamp = 16.0f;
    CpuExperts cpu(mc, 4, true);
    std::vector<f32> ref((size_t)N * 2 * L), got;
    for (int layout = 0; layout < 2; layout++) {
        if (layout && !cpu.avx512()) { printf("  (compact records: no AVX-512 here)\n"); continue; }
        std::vector<u8*> rec;
        for (auto& c : can) {
            u8* p = (u8*)_aligned_malloc(std::max((size_t)ek::RECORD_BYTES, (size_t)cx::MAX_BYTES) + 4096, 64);
            std::vector<u8> raw(ek::RECORD_BYTES);
            cpu.to_record(c.data(), layout ? raw.data() : p);
            if (layout) cx::encode(raw.data(), p);
            rec.push_back(p);
        }
        for (int in = 0; in < 2; in++) {
            std::vector<f32*> o;
            for (int e = 0; e < N; e++) o.push_back(&ref[(size_t)(2 * e + in) * L]);
            if (layout) cpu.evaluate_each_alt(in ? r1 : r0, rec.data(), nullptr, cx::alt_kernel(), N, o.data());
            else cpu.evaluate_each(in ? r1 : r0, rec.data(), N, o.data());
        }
        int bad = 0;
        for (int rep = 0; rep < 50; rep++) {
            cpu.set_pool_tuning(rep % 2, rep % 3 == 0);
            got.assign(ref.size(), -7.0f);
            std::vector<f32*> o(2 * N, nullptr);
            for (int e = 0; e < 2 * N; e++) if (use[e / 2] >> (e % 2) & 1) o[(size_t)e] = &got[(size_t)e * L];
            cpu.evaluate_pair_start(r0, r1, rec.data(), layout ? cx::alt_kernel() : nullptr, N, o.data());
            cpu.evaluate_each_join();
            for (int e = 0; e < 2 * N; e++)
                if (o[(size_t)e]) bad += memcmp(&got[(size_t)e * L], &ref[(size_t)e * L], L * 4) != 0;
                else bad += got[(size_t)e * L] != -7.0f;
        }
        check(!bad, "CPU experts, %s records: 50 calls with two inputs: %d rows differ", layout ? "compact" : "raw", bad);
        for (u8* p : rec) _aligned_free(p);
    }
    // ---- GPU
    gpu::ExpertSlab* s = gpu::slab_create_dims(L, 4096, K, N, nullptr, 0);
    for (int i = 0; i < N; i++) gpu::slab_upload(s, i, can[(size_t)i].data());
    dptr xd = up(x), Y = gpu::alloc_n<f32>(2 * K * L), Z = gpu::alloc_n<f32>(2 * K * L);
    std::vector<int> slot, in, row;
    for (int i = 0; i < 2; i++)
        for (int e = 0; e < N; e++) if (use[e] >> i & 1) { slot.push_back(e); in.push_back(i); row.push_back(i * K + (e * 7 + i) % K); }
    for (int cols = 0; cols < 2; cols++) {                        // W2 by rows, then by columns
    gpu::slab_set_cols(s, cols != 0);
    gpu::fill8(Y, 0, 2 * K * L * 4);
    gpu::fill8(Z, 0, 2 * K * L * 4);
    gpu::experts_run_y_pair(s, xd, 1280, Y, (int)slot.size(), slot.data(), in.data(), row.data(), 16.0f);
    int bad = 0;
    for (size_t p = 0; p < slot.size(); p++) gpu::experts_run_y(s, xd + (dptr)in[p] * 1280 * 4, Z, 1, &slot[p], &row[p], 16.0f);
    const std::vector<f32> a = get(Y, 2 * K * L), b = get(Z, 2 * K * L);
    for (size_t p = 0; p < slot.size(); p++) {
        bad += memcmp(&a[(size_t)row[p] * L], &b[(size_t)row[p] * L], L * 4) != 0;
        bad += memcmp(&a[(size_t)row[p] * L], &ref[(size_t)(2 * slot[p] + in[p]) * L], L * 4) != 0;      // the CPU's bits too
    }
    check(!bad && same(a, b), "GPU experts, W2 by %s: %zu pairs of %d records for two inputs: %d rows differ from one input at a time or from the CPU", cols ? "columns" : "rows", slot.size(), N, bad);
    }
    // ---- experts queued ahead for two inputs; then the slab gives its memory back, and a ticket that takes the same place in the ring is
    // cancelled without a list, as the engine does when a gate gives up: the card must not read the records of the first one
    {
        gpu::experts_early_prepare(s, true);
        gpu::fill8(Y, 0, 2 * K * L * 4);
        auto ticket = [&](int n) {
            const u32 t = gpu::experts_early_queue(s, xd, Y, 16.0f, 100000, 1280);
            gpu::flush();
            gpu::experts_early_release(s, t, n, n ? slot.data() : nullptr, n ? row.data() : nullptr, n ? in.data() : nullptr);
            gpu::sync();
            return gpu::experts_early_outcome(s, t) == 1;
        };
        bool all = ticket((int)slot.size());
        const std::vector<f32> a = get(Y, 2 * K * L), b = get(Z, 2 * K * L);
        const bool bits = same(a, b);
        gpu::slab_shrink(s, 0);
        for (int i = 0; i < 40; i++) all = ticket(0) && all;       // more than the ring has places
        check(all && bits && same(get(Y, 2 * K * L), a), "GPU experts queued ahead for two inputs: the same bits, and 40 cancelled tickets after the slab was given back%s", "");
    }
    // ---- the routed sum, plain and behind a gate
    const std::vector<f32> w = noise(r, 2 * K), gain = noise(r, L);
    const u32 mask[2] = {0x155, 0x0F3};
    dptr yc = up(noise(r, 2 * K * L)), g = up(gain), o1 = gpu::alloc_n<f32>(2 * L), o2 = gpu::alloc_n<f32>(2 * L), run = gpu::alloc(16);
    dptr bd, rd, sd;
    u32* bell = (u32*)gpu::alloc_mapped(64, &bd);
    u32* res = (u32*)gpu::alloc_mapped(64, &rd);
    u32* spin = (u32*)gpu::alloc_mapped(64, &sd);
    *bell = *res = *spin = 0;
    for (int i = 0; i < 2; i++)
        gpu::moe_sum_rmsnorm(Z + (dptr)i * K * L * 4, yc + (dptr)i * K * L * 4, mask[i], w.data() + i * K, K, g, 0, o1 + (dptr)i * L * 4, L, 1e-5f);
    const std::vector<f32> want = get(o1, 2 * L);
    gpu::moe_sum_rmsnorm_pair(Z, yc, mask, w.data(), K, g, o2, L, 1e-5f);
    bool ok = same(want, get(o2, 2 * L));
    gpu::Bell be;
    be.bell_d = bd; be.run_d = run; be.res_d = rd; be.limit_us = 3000;
    gpu::fill8(o2, 0, 2 * L * 4);
    gpu::moe_sum_rmsnorm_pair(Z, yc, mask, w.data(), K, g, o2, L, 1e-5f, &be, 5, sd);         // never rung: nothing is written
    std::vector<f32> zero(2 * L, 0.0f);
    ok = ok && same(zero, get(o2, 2 * L)) && *(volatile u32*)res == 11;
    *(volatile u32*)bell = 6;
    gpu::moe_sum_rmsnorm_pair(Z, yc, mask, w.data(), K, g, o2, L, 1e-5f, &be, 6, sd);
    ok = ok && same(want, get(o2, 2 * L)) && *(volatile u32*)res == 12;
    check(ok, "routed sum of two rows: plain, behind a gate that gives up, behind a gate that is released%s", "");
    for (dptr p : {xd, Y, Z, yc, g, o1, o2, run}) gpu::release(p);
    for (u32* p : {bell, res, spin}) gpu::free_pinned(p);
    gpu::slab_free(s);
}

// ------------------------------------------------------------------------------------------------ B
static int run_py(const std::string& py, const std::string& args) {
    return system(("\"\"" + py + "\" " + args + "\"").c_str());
}

struct Setup {
    const char* name;
    bool fp8, bell, fuse;
    int lookahead;
    f32 delta;
    int fault = 0;          // every fault-th gate is never released (EngineOptions::bell_fault 2)
    int tail = 0, tail_fault = 0;      // EngineOptions::expert_tail (then three steps in four take one token), _fault
    bool tail_stream = false;          // promotions on their own stream, right behind the last MoE block
    int graphs = 1;                    // EngineOptions::graphs; 2: refused after some of them
    int chain = 0;                     // EngineOptions::chain_gates; 10 / 11: and every third of them fails that way (bell_fault)
};

// everything a sequence leaves: mixer states, attention caches, usage counts
struct Final {
    std::vector<f32> gdp;
    std::vector<std::vector<u8>> att;
    std::vector<u64> total, conv;
    std::vector<f32> heat, use;
};
static Final final_state(Engine& e, Tiers& t) {
    Final f;
    gpu::sync();
    for (gpu::GdpCore* g : e.gdp_cores()) {
        const gpu::GdpDims& d = gpu::gdp_dims(g);
        const size_t ns = (size_t)d.heads * d.dv * d.dk;
        for (const auto& v : {get(gpu::gdp_S(g), ns), get(gpu::gdp_hist(g), gpu::gdp_state_floats(g) - ns)}) f.gdp.insert(f.gdp.end(), v.begin(), v.end());
    }
    for (gpu::AttCore* a : e.attn_cores()) {
        const gpu::AttCacheLayout l = gpu::attn_cache_layout(a);
        const int n = gpu::attn_len(a);
        void* p[3] = {};
        std::vector<std::vector<u8>> v((size_t)l.n_arrays);
        for (int x = 0; x < l.n_arrays; x++) { v[(size_t)x].resize((size_t)n * l.stride[x]); p[x] = v[(size_t)x].data(); }
        gpu::attn_export(a, 0, n, p);
        for (auto& x : v) f.att.push_back(std::move(x));
    }
    for (int g = 0; g < t.n_managed(); g++) { f.total.push_back(t.total_of(g)); f.conv.push_back(t.conv_of(g)); f.heat.push_back(t.heat_of(g)); f.use.push_back(t.use_of(g)); }
    return f;
}

static void test_engine(const std::string& dir, const char* model, int T, const Setup& u) {
    Checkpoint ck = Checkpoint::open(dir);
    const ModelConfig& c = ck.cfg;
    const size_t V = (size_t)c.vocab;
    Rng r(11);
    std::vector<int> ids((size_t)T + 1);
    for (int& i : ids) i = (int)(r() % V);
    std::vector<std::vector<f32>> base;
    Final fin;
    // mode: -1 the reference (one token per step); 0 every second token wrong; 1 right except one in four, and a wrong
    // one at every split length; 2 the same shifted by one position
    for (int mode : {-1, 0, 1, 2}) {
        if ((u.tail && mode == 0 && !u.graphs) || (u.chain && mode == 0)) continue;                                                  // (hardly a step of one token)
        EngineOptions eo;
        eo.verbose = false;
        eo.max_ctx = T + 8;
        eo.kv_fp8 = eo.iq_fp8 = u.fp8;
        eo.vram_slots = 20;
        eo.bell = eo.early_cpu = u.bell;
        eo.fuse = u.fuse;
        eo.lookahead = u.lookahead;
        eo.two_rows = mode >= 0;
        if (mode >= 0) { eo.fuse_db = true; eo.slab_cols = true; eo.mix0_cache = 40; }      // against the reference without them; fewer entries than token ids
        gpu::early_tune.pair_pipe = mode == 0 || mode == 2;
        if (mode >= 0) { eo.expert_tail = u.tail ? u.tail | 4 : 0; eo.expert_tail_fault = u.tail_fault; eo.graphs = u.graphs > 0; eo.gpu_reader_mb = 24; eo.chain_gates = u.chain > 0; }
        gpu::graphs_clear(true);
        gpu::graph_tune.fail_at = mode >= 0 && u.graphs == 2 ? (u.chain ? 12 : 7) : 0;
        const gpu::GraphStats g0 = gpu::graph_stats();
        if (u.chain) eo.bell_limit_us = 100000;          // (kernels are compiled at their first use, while the gate before them waits)
        if (u.chain >= 10) { eo.bell_fault = u.chain; eo.bell_fault_every = 3; eo.bell_limit_us = 1000; }
        if (u.tail_fault) { eo.expert_tail_limit_us = 300; eo.bell_limit_us = 2000; }
        if (u.fault) { eo.bell_fault = 2; eo.bell_fault_every = u.fault; eo.bell_limit_us = 1000; }
        Engine eng(ck, eo);
        CpuExperts cpu(c);
        TierOptions to;
        to.ram_bytes = 24 * ((expert_bytes(c) + 63) & ~(size_t)63);
        to.vram_slots = 20;
        to.lock_memory = false;
        to.verbose = false;
        to.half_life_tokens = 50;
        to.evict_by_use = true;
        to.max_rows = mode >= 0 ? 2 : 1;
        to.promote_stream = u.tail_stream;
        Tiers tiers(ck, eng.slab(), cpu, to);
        tiers.load_initial();
        TierProviderOptions po;
        po.promote_tail = u.tail_stream;
        po.lookahead_off_loads = po.lookahead_on_loads = 0;
        TierProvider prov(tiers, po);
        eng.set_provider(&prov);
        int bad = 0, first = -1, edges = 0;
        Rng q((u64)mode + 5);
        auto row = [&](const LogitCands* cd, int p) {
            const f32* l = eng.fetch_logits();
            if (mode < 0) { base.emplace_back(l, l + V); return; }
            bool ok = !memcmp(l, base[(size_t)p].data(), V * 4);
            if (cd) for (int i = 0; i < cd->n; i++) ok = ok && !memcmp(&cd->val[i], &base[(size_t)p][(size_t)cd->id[i]], 4);
            if (!ok) { bad++; if (first < 0) first = p; }
        };
        std::vector<f32> saved;              // Engine::state_save half way
        int saved_at = -1;
        for (int p = 0; p < T;) {
            std::string why;
            if (saved_at < 0 && mode > 0 && p >= T / 2) { eng.state_save(saved); saved_at = p; }
            if (mode < 0 || p + 1 >= T || (mode == 2 && p == 0) || (mode > 0 && (u.tail ? q() % 4 != 0 : q() % 16 == 0))) { row(eng.step_cands(ids[(size_t)p], u.delta), p); p++; continue; }
            if (!eng.pair_ready(&why)) die("t_pair: %s", why.c_str());
            bool edge = false;
            for (int L : {512, 1024, 1536, 2048, c.idx_topk}) edge |= p + 1 == L;
            edges += edge;
            const bool wrong = mode == 0 || q() % 4 == 0;
            const int next = wrong ? (ids[(size_t)p + 1] + 1 + (int)(q() % (V - 1))) % (int)V : ids[(size_t)p + 1];
            row(eng.step_pair(ids[(size_t)p], next, u.delta), p);
            p++;
            if (wrong) eng.pair_drop();
            else { row(eng.pair_keep(u.delta), p); p++; }
        }
        prov.sequence_reset();
        tiers.promote_drain();
        const Final f = final_state(eng, tiers);
        if (mode < 0) fin = f;
        else {
            const bool st = same(f.gdp, fin.gdp) && f.att == fin.att, cnt = f.total == fin.total && f.conv == fin.conv;
            const bool heat = same(f.heat, fin.heat) && same(f.use, fin.use);      // kept tokens are counted one token early: only mode 0 is bit-exact
            const EngineStats& s = eng.stats();
            check(!bad && st && cnt && (heat || mode > 0) && s.pair.steps > 0 && (!u.bell || s.bell.gates > 0) && (s.bell.given_up > 0) == (u.fault > 0 || u.tail_fault > 0 || u.chain == 11) &&
                      ((s.bell.chained > 0) == (u.chain > 0) || (u.chain && u.graphs == 2)) && (u.chain != 10 || s.bell.cut > 0) &&
                      (s.tail.blocks > 0) == (u.tail > 0) && (s.tail.given_up > 0) == (u.tail_fault > 0) &&
                      s.mix0_miss > 0 && (T < 600 || s.mix0_hits > 0) && (gpu::graph_stats().launched > g0.launched) == (u.graphs > 0) &&
                      gpu::graphs_available() == (u.graphs != 2),
                  "%s, %s, %s: %d positions, %llu pairs, %llu kept, %d at a split length, %llu gates (%llu gave up); block 0 from its table %llu of %llu; SSD reads %llu, promotions %llu: %d rows differ%s; state %s, "
                  "counts %s, heat %s", model, u.name, mode == 0 ? "all wrong" : mode == 1 ? "mostly right" : "mostly right, shifted", T,
                  (unsigned long long)s.pair.steps, (unsigned long long)s.pair.kept, edges, (unsigned long long)s.bell.gates, (unsigned long long)s.bell.given_up,
                  (unsigned long long)s.mix0_hits, (unsigned long long)(s.mix0_hits + s.mix0_miss), (unsigned long long)tiers.stats().misses,
                  (unsigned long long)tiers.stats().promotions, bad, first >= 0 ? strf(" (first at %d)", first).c_str() : "", st ? "same" : "DIFFERS",
                  cnt ? "same" : "DIFFER", heat ? "same" : "differs");
        }
        if (mode >= 0 && u.tail)
            printf("        experts beside the mixer: %llu blocks, %llu experts, %llu queued after the routing, %llu lists too late\n", (unsigned long long)eng.stats().tail.blocks,
                   (unsigned long long)eng.stats().tail.pairs, (unsigned long long)eng.stats().tail.late_pairs, (unsigned long long)eng.stats().tail.given_up);
        if (mode >= 0 && u.chain)
            printf("        gates queued ahead: %llu in %llu batches, given up by the host %llu times, by themselves %llu times\n", (unsigned long long)eng.stats().bell.chained,
                   (unsigned long long)eng.stats().bell.chains, (unsigned long long)eng.stats().bell.cut, (unsigned long long)eng.stats().bell.given_up);
        if (mode >= 0) {
            const gpu::GraphStats g = gpu::graph_stats();
            printf("        graphs: %llu, launched %llu times with %llu kernels, %llu of them with new arguments; %llu kernels alone\n", (unsigned long long)(g.built - g0.built),
                   (unsigned long long)(g.launched - g0.launched), (unsigned long long)(g.nodes - g0.nodes), (unsigned long long)(g.updated - g0.updated), (unsigned long long)(g.single - g0.single));
        }
        if (saved_at >= 0) {                 // back to it from the end: the same rows and the same state again
            bad = 0;
            first = -1;
            eng.rewind(saved, saved_at);
            for (int p = saved_at; p < T; p++) row(eng.step_cands(ids[(size_t)p], u.delta), p);
            const Final f2 = final_state(eng, tiers);
            check(!bad && eng.pos() == T && same(f2.gdp, fin.gdp) && f2.att == fin.att, "back to position %d of %d and on again: %d rows differ", saved_at, T, bad);
        }
        eng.set_provider(nullptr);
    }
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const char* root_e = getenv("NC_ROOT");
    const char* py_e = getenv("NC_PY");
    if (!root_e || !py_e) die("NC_ROOT / NC_PY are not set (dot-source env.ps1)");
    const std::string root = root_e, py = py_e;
    gpu::init();
    printf("two-row kernels:\n");
    test_gdp();
    test_attn();
    test_experts();
    printf("engine:\n");
    for (int topk : {2048, 8}) {
        const std::string dir = root + strf("\\build\\tp_%d", topk);
        if (run_py(py, "\"" + root + "\\ref\\make_tiny.py\" \"" + dir + strf("\" --seed 21 --topk %d > NUL", topk))) die("make_tiny.py failed");
        const char* name = topk == 8 ? "topk 8" : "topk 2048";
        test_engine(dir, name, topk == 8 ? 64 : 2100, {"FP8 caches, doorbell, lookahead", true, true, true, 3, -4.0f});
        test_engine(dir, name, 64, {"FP8 caches, every third gate never released", true, true, true, 3, -4.0f, 3});
        test_engine(dir, name, topk == 8 ? 64 : 600, {"fp32 caches, no doorbell, unfused", false, false, false, 0, 0.0f});
        test_engine(dir, name, topk == 8 ? 64 : 400, {"experts beside the mixer, lookahead", true, true, true, 3, -4.0f, 0, 3});
        test_engine(dir, name, topk == 8 ? 64 : 400, {"experts beside the mixer, promotion stream", true, true, true, 0, -4.0f, 0, 3, 0, true});
        test_engine(dir, name, 64, {"experts beside the GDP mixer, every fifth list and every third gate too late", true, true, true, 0, -4.0f, 3, 1, 5, true});
        test_engine(dir, name, 64, {"the same on a second stream, without graphs", true, true, true, 0, -4.0f, 3, 1, 5, true, 0});
        test_engine(dir, name, 64, {"experts beside the mixer, a graph refused on the way", true, true, true, 3, -4.0f, 3, 3, 0, false, 2});
        test_engine(dir, name, topk == 8 ? 64 : 600, {"gates queued ahead", true, true, true, 0, -4.0f, 0, 3, 0, true, 1, 1});
        test_engine(dir, name, 64, {"gates queued ahead, promotions in the middle of a step", true, true, true, 0, -4.0f, 0, 3, 0, false, 1, 1});
        test_engine(dir, name, 64, {"gates queued ahead, every third dropped by the host", true, true, true, 0, -4.0f, 0, 3, 0, true, 1, 10});
        test_engine(dir, name, 64, {"gates queued ahead, every third never released", true, true, true, 0, -4.0f, 0, 3, 0, true, 1, 11});
        test_engine(dir, name, 64, {"gates queued ahead, a graph refused on the way", true, true, true, 0, -4.0f, 0, 3, 0, true, 2, 1});
        test_engine(dir, name, 64, {"gates queued ahead, every fifth list too late", true, true, true, 0, -4.0f, 0, 3, 5, true, 1, 1});
    }
    gpu::sync();
    printf("%d checks, %d failed\nALL: %s\n", g_checks, g_fails, g_fails ? "FAIL" : "PASS");
    return g_fails ? 1 : 0;
}
