// t_tsnap — the tier manager's state snapshot (Tiers::snapshot / restore / state_equal, src/tier/tier.h "state
// snapshot"), the basis of `nc abbench`, on the real checkpoint and the real expert files (both opened read-only).
//
//   t_tsnap.exe
//
// For three read paths (compact arena from data\experts2.ncx with the version-1 file for the VRAM; raw arena from
// data\experts.ncx; the checkpoint shards only): the manager is loaded, snapshot S0 is taken together with a byte copy
// of every RAM slot and every VRAM slot, then a scripted run R churns the tiers (routing over 4 MoE ordinals with
// misses, duplicates, single-expert steps, prefetch hints, asynchronous promotions, a VRAM hand-over followed by a
// grow and a refill) and its trace is recorded: per step the GPU pairs (slot, rank), the CPU rows (finish_y, bit for
// bit), the statistics' increments; per token what the promotions and the refill did. Then:
//   * restore(S0): the tables equal S0 (state_equal) and every RAM / VRAM slot holds the bytes it held at S0;
//   * R again: the same trace, step by step, and the same final state as after the first R;
//   * negative controls: R run once more WITHOUT a restore gives another trace; a byte flipped in a slot after a
//     restore is seen by the byte check; one routed step after a restore is seen by state_equal.
// The script waits for every speculative read and every promotion between steps (prefetch_wait, promote_drain), so
// that it is deterministic; the engine does not wait, and there the counters of two runs may differ by the few
// reads whose timing differs (docs/DESIGN.md, "Persistent A/B measurement").
// Environment: NC_CKPT (the checkpoint), NC_ROOT (data\experts.ncx, data\experts2.ncx). Uses the GPU (a slab of 24
// slots): run it under the GPU lock. Prints "ALL: PASS" when every check passed.
#define NOMINMAX
#include <windows.h>

#include <algorithm>
#include <memory>
#include <thread>

#include "../src/cpu/compact.h"
#include "../src/tier/tier.h"

using namespace nc;

static int g_fails = 0, g_passes = 0;
static void report(const char* name, bool ok, const std::string& detail = "") {
    printf("%-100s %s %s\n", name, ok ? "PASS" : "FAIL", detail.c_str());
    fflush(stdout);
    if (ok) g_passes++; else g_fails++;
}

struct Rng {
    u64 s;
    explicit Rng(u64 seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) { next(); }
    u64 next() {
        u64 z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    int below(int n) { return (int)(next() % (u64)n); }
    double uni() { return (double)(next() >> 11) * (1.0 / 9007199254740992.0); }
};

// ------------------------------------------------------------------------------------------------ the scripted run
struct Trace {
    std::vector<int> ints;               // per step: GPU pairs (slot, rank), has_cpu_work; per token: promotions, fills
    std::vector<f32> rows;               // CPU rows of every step (finish_y)
    std::vector<u64> stats;              // per step: increments of misses, evictions, hits (VRAM / RAM), prefetch reads, promotions
};
static u64 nbits(const std::vector<f32>& a, const std::vector<f32>& b) {
    if (a.size() != b.size()) return ~0ull;
    return memcmp(a.data(), b.data(), a.size() * 4) == 0 ? 0 : 1;
}
static int first_diff(const Trace& a, const Trace& b) {
    if (a.ints != b.ints) return 1;
    if (nbits(a.rows, b.rows)) return 2;
    if (a.stats != b.stats) return 3;
    return 0;
}

static const int N_ORD = 4, TOKENS = 30;

static Trace run_script(Tiers& T, const ModelConfig& c, u64 seed) {
    const int K = c.top_k, NE = c.n_experts, L = c.latent;
    Trace tr;
    Rng g(seed);
    std::vector<f32> r((size_t)L);
    std::vector<f32> y((size_t)K * L);
    std::vector<int> gs, gr;
    auto pick = [&](int k) {
        std::vector<int> ids;
        while ((int)ids.size() < k) {
            // skewed: mostly the first 40 experts of an ordinal (hits, evictions among them), sometimes any expert
            const int e = g.below(4) ? (int)(40.0 * g.uni() * g.uni()) : g.below(NE);
            if (std::find(ids.begin(), ids.end(), e) == ids.end()) ids.push_back(e);
        }
        return ids;
    };
    auto snap_stats = [&] {
        const Tiers::Stats s = T.stats();
        return std::vector<u64>{s.misses, s.evictions, s.hits_vram, s.hits_ram, s.pf_reads, s.pf_used_ready, s.pf_used_inflight, s.promotions, s.fills};
    };
    for (int t = 0; t < TOKENS; t++) {
        for (int o = 0; o < N_ORD; o++) {
            std::vector<int> ids = pick(K);
            int k = K;
            if ((t * N_ORD + o) % 7 == 3) { ids.resize(1); k = 1; }                // a single-expert step
            if ((t * N_ORD + o) % 5 == 1 && k == K) ids[(size_t)K - 1] = ids[0];  // a duplicate (of a miss, often)
            for (auto& v : r) v = (f32)(g.uni() * 2.0 - 1.0);
            const std::vector<u64> s0 = snap_stats();
            T.begin_ranked(o, ids.data(), k, gs, gr);
            // prefetch hints for the next ordinal, after begin as the engine does
            std::vector<int> pf = pick(6);
            T.prefetch((o + 1) % N_ORD, pf.data(), (int)pf.size());
            std::fill(y.begin(), y.end(), 0.0f);
            const bool cpu = T.has_cpu_work();
            if (cpu || gs.empty()) T.finish_y(r.data(), y.data());
            T.prefetch_wait();
            tr.ints.push_back(1000000 + (int)gs.size());
            for (size_t i = 0; i < gs.size(); i++) { tr.ints.push_back(gs[i]); tr.ints.push_back(gr[i]); }
            tr.ints.push_back(cpu);
            for (int i = 0; i < k; i++) {
                if (std::find(gr.begin(), gr.end(), i) != gr.end()) continue;
                tr.rows.insert(tr.rows.end(), y.begin() + (size_t)i * L, y.begin() + (size_t)(i + 1) * L);
            }
            const std::vector<u64> s1 = snap_stats();
            for (size_t i = 0; i < s0.size(); i++) tr.stats.push_back(s1[i] - s0[i]);
        }
        // end of token: asynchronous promotions, prepared now, issued once their preparation has surely finished
        T.promote_async(2);
        Sleep(30);
        tr.ints.push_back(2000000 + T.promote_async(0));
        T.promote_drain();
        // a VRAM hand-over in the middle, the slab grown back and refilled a little later
        if (t == TOKENS / 3) tr.ints.push_back(3000000 + T.shrink_vram(T.n_vram_slots() - 8));
        if (t == TOKENS / 3 + 3) {
            tr.ints.push_back(4000000 + T.grow_vram(T.n_vram_slots() + 8));
            tr.ints.push_back(5000000 + T.refill_vram(8));
            Sleep(60);
            tr.ints.push_back(6000000 + T.promote_async(0));
            T.promote_drain();
        }
    }
    T.prefetch_wait();
    T.promote_drain();
    return tr;
}

// ------------------------------------------------------------------------------------------------ slot bytes
struct Bytes {
    std::vector<std::vector<u8>> ram, vram;
};
static Bytes copy_bytes(const Tiers& T, gpu::ExpertSlab* slab, size_t rec) {
    Bytes b;
    const u8* base = T.ram_base();
    for (int s = 0; s < T.n_ram_slots(); s++) {
        const u8* p = base + (size_t)s * T.ram_stride();
        size_t len = rec;
        if (T.compact_arena()) {
            cx::Header h;
            memcpy(&h, p, sizeof h);
            len = std::min<size_t>(h.total_bytes, T.ram_stride());
        }
        b.ram.emplace_back(p, p + len);
    }
    for (int v = 0; v < T.n_vram_slots(); v++) {
        std::vector<u8> x(rec);
        gpu::download(x.data(), gpu::slab_slot_ptr(slab, v), rec);
        b.vram.push_back(std::move(x));
    }
    return b;
}
// slots whose owner holds an expert and whose bytes differ from the reference copy
static void compare_bytes(const Tiers& T, gpu::ExpertSlab* slab, size_t rec, const Bytes& ref, int* bad_ram, int* bad_vram) {
    const Bytes now = copy_bytes(T, slab, rec);
    *bad_ram = *bad_vram = 0;
    for (int s = 0; s < T.n_ram_slots(); s++) *bad_ram += now.ram[(size_t)s] != ref.ram[(size_t)s];
    for (int v = 0; v < T.n_vram_slots() && v < (int)ref.vram.size(); v++) *bad_vram += now.vram[(size_t)v] != ref.vram[(size_t)v];
}

static void one_config(const Checkpoint& ck, CpuExperts& cpu, const char* name, const std::string& xf1, const std::string& xf2) {
    const ModelConfig& c = ck.cfg;
    const size_t rec = expert_bytes(c);
    printf("---- %s\n", name);
    const int NSLOT = 24;
    gpu::ExpertSlab* slab = gpu::slab_create_dims(c.latent, c.exp_hidden, c.top_k, NSLOT, nullptr, 8);
    TierOptions o;
    o.ram_bytes = (size_t)48 * 3342336ull;
    o.vram_slots = NSLOT;
    o.n_moe = N_ORD;
    o.verbose = false;
    o.expfile_path = xf1;
    o.expfile2_path = xf2;
    o.expfile_spot_seed = 7;
    o.half_life_tokens = 20;
    {
        Tiers T(ck, slab, cpu, o);
        T.load_initial();
        const std::shared_ptr<const Tiers::State> s0 = T.snapshot();
        const Bytes b0 = copy_bytes(T, slab, rec);
        std::string why;
        report(strf("%s: snapshot of the loaded manager equals its state (%d RAM records%s, %d VRAM slots)", name, T.n_ram_slots(),
                    T.compact_arena() ? ", compact" : ", raw", T.n_vram_slots()).c_str(), T.state_equal(*s0, &why), why);

        Timer t1;
        const Trace r1 = run_script(T, c, 11);
        const Tiers::Stats st1 = T.stats();
        const std::shared_ptr<const Tiers::State> s1 = T.snapshot();
        report(strf("%s: the scripted run changed the state (%llu misses, %llu evictions, %llu promotions, %llu fills, %llu prefetch reads; %.1f s)", name,
                    (unsigned long long)st1.misses, (unsigned long long)st1.evictions, (unsigned long long)st1.promotions,
                    (unsigned long long)st1.fills, (unsigned long long)st1.pf_reads, t1.sec()).c_str(),
               !T.state_equal(*s0) && st1.misses > 100 && st1.evictions > 100 && st1.promotions > 0 && st1.fills + st1.promotions > 0 && st1.pf_reads > 0,
               "");

        const Tiers::RestoreInfo ri = T.restore(*s0);
        const bool eq = T.state_equal(*s0, &why);
        int br = 0, bv = 0;
        compare_bytes(T, slab, rec, b0, &br, &bv);
        report(strf("%s: restore(S0): tables equal S0, every slot holds its S0 bytes (%d RAM and %d VRAM slots read again, %.0f ms)", name, ri.ram_reads,
                    ri.vram_reads, ri.ms).c_str(), eq && br == 0 && bv == 0 && ri.ram_reads > 0 && ri.vram_reads > 0,
               strf("state %s%s; slots differing: %d RAM, %d VRAM", eq ? "equal" : "DIFFERS: ", why.c_str(), br, bv));

        T.reset_stats();
        const Trace r2 = run_script(T, c, 11);
        const int d12 = first_diff(r1, r2);
        report(strf("%s: the same run from the restored state: the same trace (%zu ints, %zu row floats, %zu counters) and the same final state", name,
                    r1.ints.size(), r1.rows.size(), r1.stats.size()).c_str(), d12 == 0 && T.state_equal(*s1, &why),
               d12 ? strf("trace differs (%s)", d12 == 1 ? "classification" : d12 == 2 ? "rows" : "counters") : why);

        // negative control 1: the same script without a restore
        const Trace r3 = run_script(T, c, 11);
        report(strf("%s: negative control: the run repeated WITHOUT a restore gives another trace", name).c_str(), first_diff(r1, r3) != 0,
               strf("first difference: %d", first_diff(r1, r3)));

        // negative control 2: a byte flipped in a RAM slot after a restore is seen by the byte check
        T.restore(*s0);
        u8* base = const_cast<u8*>(T.ram_base());
        const size_t off = (size_t)5 * T.ram_stride() + 1000;
        base[off] ^= 0x40;
        compare_bytes(T, slab, rec, b0, &br, &bv);
        base[off] ^= 0x40;
        int br2 = 0, bv2 = 0;
        compare_bytes(T, slab, rec, b0, &br2, &bv2);
        report(strf("%s: negative control: a byte flipped in a RAM slot is seen by the byte check", name).c_str(), br == 1 && bv == 0 && br2 == 0 && bv2 == 0,
               strf("%d / %d slots", br, br2));

        // negative control 3: one routed step after a restore is seen by state_equal, and a restore undoes it
        std::vector<int> gs, gr, ids;
        for (int i = 0; i < c.top_k; i++) ids.push_back(300 + i);
        std::vector<f32> r((size_t)c.latent, 0.5f), y((size_t)c.top_k * c.latent);
        T.begin_ranked(1, ids.data(), c.top_k, gs, gr);
        if (T.has_cpu_work() || gs.empty()) T.finish_y(r.data(), y.data());
        const bool seen = !T.state_equal(*s0);
        T.restore(*s0);
        report(strf("%s: negative control: one routed step after a restore is seen by state_equal; restore undoes it", name).c_str(),
               seen && T.state_equal(*s0, &why), why);
    }
    gpu::slab_free(slab);
}

int main() {
    const char* env = getenv("NC_CKPT");
    const char* root = getenv("NC_ROOT");
    if (!env || !*env || !root || !*root) die("set NC_CKPT and NC_ROOT");
    Checkpoint ck = Checkpoint::open(env);
    CpuExperts cpu(ck.cfg, 4, true);
    if (!cpu.fast()) die("t_tsnap needs the Nano checkpoint and an AVX-512 processor");
    gpu::init();
    const std::string xf1 = std::string(root) + "\\data\\experts.ncx", xf2 = std::string(root) + "\\data\\experts2.ncx";
    printf("checkpoint %s; CPU %d threads; GPU %s\n", env, cpu.threads(), gpu::device_name());
    Timer t;
    one_config(ck, cpu, "compact arena (both expert files)", xf1, xf2);
    one_config(ck, cpu, "raw arena (version-1 file)", xf1, "");
    one_config(ck, cpu, "shards only", "", "");
    printf("%d checks passed, %d failed (%.1f s)\n", g_passes, g_fails, t.sec());
    printf(g_fails ? "ALL: FAIL (%d)\n" : "ALL: PASS\n", g_fails);
    return g_fails ? 1 : 0;
}
