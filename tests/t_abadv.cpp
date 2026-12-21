// t_abadv — adversarial tests of the tier manager's state snapshot (Tiers::snapshot / restore, src/tier/tier.h "state
// snapshot") with references that do not come from the snapshot code: the real checkpoint and the real expert files
// (opened read-only), a GPU slab of 24 slots.
//
//   t_abadv.exe [compact|raw|shards ...]        (default: all three read paths)
//
// tests/t_tsnap.cpp snapshots a freshly loaded manager (no heat, no prefetch marks, step counter 0). Here the snapshot
// is taken in the MIDDLE of a churned run, and what follows it is the reference:
//   phase 1   tokens 0 .. T1-1 of a script (ranked and weighted steps over 4 MoE ordinals, misses, duplicates, prefetch
//             hints, promotions, add_counts, a conversation boundary, a VRAM hand-over, a grow and a refill);
//   S_m       = snapshot(); copies of every slot's bytes; a fingerprint F_m of the public state (tier, slot, uses, heat,
//             conversation counts of every expert), computed through the accessors, not through state_equal;
//   phase 2   tokens T1 .. T2-1, UNINTERRUPTED: its trace (GPU pairs, the CPU experts' rows of the ranked steps bit for
//             bit, the weighted steps' sums within 1e-4 (finish() adds in completion order), statistics increments, the
//             fingerprint after every token) is the reference R2; nothing of it has seen a restore;
//   damage    the VRAM tier is shrunk and grown back and every slab slot that is free then is overwritten with garbage
//             (a real hand-over releases those chunks; Tiers::shrink_vram alone leaves the old bytes in place);
//   restore(S_m): state_equal, fingerprint == F_m, every occupied slot holds its S_m bytes (RAM always; VRAM in the raw
//             modes, where a slot can only hold checkpoint bytes);
//   phase 2 again: the trace must be R2 and the final fingerprint the uninterrupted run's.
// Negative controls: phase 2 replayed from an EARLIER snapshot gives another trace (the trace depends on the state);
// phase 2 replayed from S_m with another promotion policy gives another trace, and the policy set back gives R2 again
// (set_promotion_policy is live and restore leaves it alone); one routed step changes the fingerprint.
// The usage file named in the options must not exist afterwards (nothing here calls save_usage).
// The script waits for every speculative read between steps and gives promotions 50 ms before they are issued, so that
// it is repeatable. Environment: NC_CKPT, NC_ROOT. Run it under the GPU lock. Prints "ALL: PASS" when every check passed.
#define NOMINMAX
#include <windows.h>

#include <algorithm>
#include <cmath>
#include <memory>

#include "../src/cpu/compact.h"
#include "../src/tier/tier.h"

using namespace nc;

static int g_fails = 0, g_passes = 0;
static void report(const std::string& name, bool ok, const std::string& detail = "") {
    printf("%-112s %s %s\n", name.c_str(), ok ? "PASS" : "FAIL", detail.c_str());
    fflush(stdout);
    if (ok) g_passes++; else g_fails++;
}

struct Rng {
    u64 s;
    explicit Rng(u64 seed) : s(seed * 0xD1342543DE82EF95ull + 0x9876543ull) { next(); next(); }
    u64 next() {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        return s * 0x2545F4914F6CDD1Dull;
    }
    int below(int n) { return (int)((next() >> 16) % (u64)n); }
    double uni() { return (double)(next() >> 11) * (1.0 / 9007199254740992.0); }
};

static u64 fnv1a(u64 h, const void* p, size_t n) {
    const u8* b = (const u8*)p;
    for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 0x100000001B3ull;
    return h;
}
// the public state of the manager, through its accessors
static u64 fingerprint(const Tiers& T) {
    u64 h = 0xCBF29CE484222325ull;
    for (int g = 0; g < T.n_managed(); g++) {
        const int t = (int)T.tier_of(g), s = T.slot_of(g);
        const u64 tot = T.total_of(g), cv = T.conv_of(g);
        const f32 ht = T.heat_of(g);
        h = fnv1a(h, &t, 4); h = fnv1a(h, &s, 4); h = fnv1a(h, &tot, 8); h = fnv1a(h, &cv, 8); h = fnv1a(h, &ht, 4);
    }
    const u64 nc_ = T.conversations();
    const int nv = T.n_vram_slots();
    h = fnv1a(h, &nc_, 8);
    return fnv1a(h, &nv, 4);
}

static const int N_ORD = 4, T1 = 14, T2 = 30;

struct Trace {
    std::vector<int> ints;
    std::vector<f32> vals;               // ranked steps: the CPU experts' rows; weighted steps: the GPU weights. Bit for bit
    // weighted steps: z_cpu. finish() adds the experts in slot / completion order (the path the rank-order sum replaced), so
    // its low bits depend on the order in which the SSD reads complete: compared within 1e-4 of the largest element
    std::vector<f32> zw;
    std::vector<u64> stats, fp;
    double zw_dist(const Trace& o) const {
        if (zw.size() != o.zw.size()) return 1e30;
        double mx = 0, d = 0;
        for (size_t i = 0; i < zw.size(); i++) { mx = std::max(mx, (double)std::fabs(zw[i])); d = std::max(d, (double)std::fabs(zw[i] - o.zw[i])); }
        return mx > 0 ? d / mx : d;
    }
    bool operator==(const Trace& o) const { return diff(o).empty(); }
    std::string diff(const Trace& o) const {
        if (ints != o.ints) return "classification (GPU pairs / promotions)";
        if (vals.size() != o.vals.size() || (!vals.empty() && memcmp(vals.data(), o.vals.data(), vals.size() * 4))) return "CPU rows of the ranked steps";
        if (!(zw_dist(o) <= 1e-4)) return strf("weighted sums (relative distance %.3g)", zw_dist(o));
        if (stats != o.stats) return "statistics";
        if (fp != o.fp) return "fingerprints";
        return "";
    }
};

// tokens [t0, t1) of the script; every token draws from its own generator, so that a part can be replayed alone
static Trace run_tokens(Tiers& T, const ModelConfig& c, int t0, int t1) {
    const int K = c.top_k, NE = c.n_experts, L = c.latent;
    Trace tr;
    std::vector<f32> r((size_t)L), y((size_t)K * L), w((size_t)K), gw;
    std::vector<int> gs, gr;
    auto st = [&] {
        const Tiers::Stats s = T.stats();
        return std::vector<u64>{s.misses, s.evictions, s.hits_vram, s.hits_ram, s.pf_reads, s.pf_used_ready, s.pf_used_inflight, s.pf_used_later,
                                s.pf_wasted, s.promotions, s.fills, s.demote_ram, s.demote_ssd};
    };
    for (int t = t0; t < t1; t++) {
        Rng g((u64)t + 77);
        auto pick = [&](int k, int span) {
            std::vector<int> ids;
            while ((int)ids.size() < k) {
                // three populations: a hot core, a drifting window (new experts every token), anything
                const int m = g.below(10);
                const int e = m < 5 ? g.below(span) : m < 9 ? (60 + 7 * t + g.below(24)) % NE : g.below(NE);
                if (std::find(ids.begin(), ids.end(), e) == ids.end()) ids.push_back(e);
            }
            return ids;
        };
        for (int o = 0; o < N_ORD; o++) {
            std::vector<int> ids = pick(K, 28);
            int k = K;
            if ((t + 2 * o) % 9 == 4) { k = 2; ids.resize(2); }
            if ((t + o) % 6 == 2 && k == K) ids[(size_t)K - 2] = ids[1];          // a duplicate
            for (auto& v : r) v = (f32)(g.uni() * 2.0 - 1.0);
            f32 ws = 0;
            for (int i = 0; i < k; i++) { w[(size_t)i] = (f32)(0.05 + g.uni()); ws += w[(size_t)i]; }
            for (int i = 0; i < k; i++) w[(size_t)i] /= ws;
            const std::vector<u64> s0 = st();
            const bool ranked = (t + o) % 3 != 0;
            std::fill(y.begin(), y.end(), 0.0f);
            if (ranked) {
                T.begin_ranked(o, ids.data(), k, gs, gr);
                std::vector<int> pf = pick(5, 28);
                T.prefetch((o + 1) % N_ORD, pf.data(), (int)pf.size());
                const bool cpu = T.has_cpu_work();
                if (cpu || gs.empty()) T.finish_y(r.data(), y.data());
                tr.ints.push_back(1000 + (int)gs.size());
                for (size_t i = 0; i < gs.size(); i++) { tr.ints.push_back(gs[i]); tr.ints.push_back(gr[i]); }
                tr.ints.push_back(cpu);
                for (int i = 0; i < k; i++)
                    if (std::find(gr.begin(), gr.end(), i) == gr.end()) tr.vals.insert(tr.vals.end(), y.begin() + (size_t)i * L, y.begin() + (size_t)(i + 1) * L);
            } else {
                T.begin(o, ids.data(), w.data(), k, gs, gw);
                const bool cpu = T.has_cpu_work();
                if (cpu) T.finish(r.data(), y.data());
                tr.ints.push_back(2000 + (int)gs.size());
                for (size_t i = 0; i < gs.size(); i++) { tr.ints.push_back(gs[i]); tr.vals.push_back(gw[i]); }
                tr.ints.push_back(cpu);
                if (cpu) tr.zw.insert(tr.zw.end(), y.begin(), y.begin() + L);
            }
            T.prefetch_wait();
            const std::vector<u64> s1 = st();
            for (size_t i = 0; i < s0.size(); i++) tr.stats.push_back(s1[i] - s0[i]);
        }
        T.promote_async(3);
        Sleep(50);
        tr.ints.push_back(3000 + T.promote_async(0));
        T.promote_drain();
        if (t == 2 || t == 19) {                 // an ingested prompt's statistics, in the current conversation
            std::vector<u32> cnt((size_t)T.n_managed(), 0);
            for (int i = 0; i < 300; i++) cnt[(size_t)g.below(T.n_managed())] += 1 + (u32)g.below(3);
            T.add_counts(cnt.data(), 40, true);
        }
        if (t == 5 || t == 22) T.conversation_end();
        if (t == 6 || t == 17) tr.ints.push_back(4000 + T.shrink_vram(T.n_vram_slots() - 8));
        if (t == 8 || t == 20) {
            tr.ints.push_back(5000 + T.grow_vram(T.n_vram_slots() + 8));
            tr.ints.push_back(6000 + T.refill_vram(8));
            Sleep(80);
            tr.ints.push_back(7000 + T.promote_async(0));
            T.promote_drain();
        }
        T.prefetch_wait();
        tr.fp.push_back(fingerprint(T));
    }
    return tr;
}

struct Bytes { std::vector<std::vector<u8>> ram, vram; std::vector<int> ram_owner, vram_owner; };
static Bytes copy_bytes(const Tiers& T, gpu::ExpertSlab* slab, size_t rec) {
    Bytes b;
    b.ram_owner.assign((size_t)T.n_ram_slots(), -1);
    b.vram_owner.assign((size_t)T.n_vram_slots(), -1);
    for (int g = 0; g < T.n_managed(); g++) {
        if (T.tier_of(g) == Tiers::RAM) b.ram_owner[(size_t)T.slot_of(g)] = g;
        if (T.tier_of(g) == Tiers::VRAM) b.vram_owner[(size_t)T.slot_of(g)] = g;
    }
    for (int s = 0; s < T.n_ram_slots(); s++) {
        const u8* p = T.ram_base() + (size_t)s * T.ram_stride();
        size_t len = rec;
        if (T.compact_arena()) {
            cx::Header h;
            memcpy(&h, p, sizeof h);
            len = b.ram_owner[(size_t)s] >= 0 ? std::min<size_t>(h.total_bytes, T.ram_stride()) : 0;
        }
        b.ram.emplace_back(p, p + (b.ram_owner[(size_t)s] >= 0 ? len : 0));
    }
    for (int v = 0; v < T.n_vram_slots(); v++) {
        std::vector<u8> x(b.vram_owner[(size_t)v] >= 0 ? rec : 0);
        if (!x.empty()) gpu::download(x.data(), gpu::slab_slot_ptr(slab, v), rec);
        b.vram.push_back(std::move(x));
    }
    return b;
}

static void one_config(const Checkpoint& ck, CpuExperts& cpu, const std::string& name, const std::string& xf1, const std::string& xf2,
                       const std::string& usage) {
    const ModelConfig& c = ck.cfg;
    const size_t rec = expert_bytes(c);
    printf("---- %s\n", name.c_str());
    const int NSLOT = 24;
    gpu::ExpertSlab* slab = gpu::slab_create_dims(c.latent, c.exp_hidden, c.top_k, NSLOT, nullptr, 8);
    TierOptions o;
    o.ram_bytes = (size_t)56 * 3342336ull;
    o.vram_slots = NSLOT;
    o.n_moe = N_ORD;
    o.verbose = false;
    o.expfile_path = xf1;
    o.expfile2_path = xf2;
    o.expfile_spot_seed = 3;
    o.half_life_tokens = 12;
    o.usage_path = usage;
    DeleteFileA(usage.c_str());
    {
        Tiers T(ck, slab, cpu, o);
        T.load_initial();
        const bool raw_vram = !T.compact_arena();
        std::shared_ptr<const Tiers::State> s_early;
        // ---- phase 1, with an early snapshot for the negative control
        Trace p1a = run_tokens(T, c, 0, 4);
        s_early = T.snapshot();
        Trace p1b = run_tokens(T, c, 4, T1);
        const Tiers::Stats st1 = T.stats();
        const std::shared_ptr<const Tiers::State> s_m = T.snapshot();
        const u64 f_m = fingerprint(T);
        const Bytes b_m = copy_bytes(T, slab, rec);
        int occ_r = 0, occ_v = 0;
        for (int x : b_m.ram_owner) occ_r += x >= 0;
        for (int x : b_m.vram_owner) occ_v += x >= 0;
        report(strf("%s: phase 1 churned the tiers before the snapshot (%llu misses, %llu evictions, %llu promotions, %llu speculative reads; %d RAM "
                    "and %d VRAM slots occupied)", name.c_str(), (unsigned long long)st1.misses, (unsigned long long)st1.evictions,
                    (unsigned long long)st1.promotions, (unsigned long long)st1.pf_reads, occ_r, occ_v),
               st1.misses > 100 && st1.evictions > 50 && st1.promotions > 0 && st1.pf_reads > 0 && T.state_equal(*s_m) && !T.state_equal(*s_early));

        // ---- phase 2, uninterrupted: the reference
        Timer t2;
        const Trace r2 = run_tokens(T, c, T1, T2);
        const u64 f_end = fingerprint(T);
        const Tiers::Stats st2 = T.stats();
        report(strf("%s: phase 2 (reference, uninterrupted): %llu more misses, %llu promotions in all, state changed (%.1f s)", name.c_str(),
                    (unsigned long long)(st2.misses - st1.misses), (unsigned long long)st2.promotions, t2.sec()),
               st2.misses > st1.misses + 100 && f_end != f_m && !T.state_equal(*s_m));

        // ---- damage: hand the VRAM over and back, garbage in every slab slot that is free then
        T.shrink_vram(T.n_vram_slots() - 16);
        T.grow_vram(T.n_vram_slots() + 16);
        {
            std::vector<int> owner((size_t)T.n_vram_slots(), -1);
            for (int g = 0; g < T.n_managed(); g++) if (T.tier_of(g) == Tiers::VRAM) owner[(size_t)T.slot_of(g)] = g;
            std::vector<u8> junk(rec);
            Rng jr(99);
            for (auto& b : junk) b = (u8)jr.next();
            int n = 0;
            for (int v = 0; v < T.n_vram_slots(); v++) if (owner[(size_t)v] < 0) { gpu::slab_upload(slab, v, junk.data()); n++; }
            gpu::sync();
            report(strf("%s: damage: %d free slab slots overwritten with garbage after a hand-over and a grow", name.c_str(), n), n >= 16);
        }

        // ---- restore(S_m)
        std::string why;
        const Tiers::RestoreInfo ri = T.restore(*s_m);
        const bool eq = T.state_equal(*s_m, &why);
        const Bytes b_r = copy_bytes(T, slab, rec);
        int bad_r = 0, bad_v = 0;
        for (size_t s = 0; s < b_m.ram.size(); s++) bad_r += b_r.ram_owner[s] != b_m.ram_owner[s] || b_r.ram[s] != b_m.ram[s];
        for (size_t v = 0; v < b_m.vram.size(); v++) bad_v += b_r.vram_owner[v] != b_m.vram_owner[v] || b_r.vram[v] != b_m.vram[v];
        report(strf("%s: restore(S_m): state_equal, the accessor fingerprint is S_m's, every RAM slot holds its S_m bytes (%d RAM, %d VRAM slots read "
                    "again, %.0f ms)", name.c_str(), ri.ram_reads, ri.vram_reads, ri.ms),
               eq && fingerprint(T) == f_m && bad_r == 0 && ri.ram_reads > 0 && ri.vram_reads >= 16,
               strf("%s%s; fingerprint %s; %d RAM slots differ", eq ? "equal" : "DIFFERS: ", why.c_str(), fingerprint(T) == f_m ? "equal" : "DIFFERS", bad_r));
        if (raw_vram)
            report(strf("%s: restore(S_m): every VRAM slot holds its S_m bytes", name.c_str()), bad_v == 0, strf("%d VRAM slots differ", bad_v));
        else
            printf("%s: VRAM slots whose bytes differ from S_m after the restore: %d of %d (a slot may hold the expansion of a compact record or the "
                   "version-1 file's bytes; the replay below checks the results)\n", name.c_str(), bad_v, occ_v);

        // ---- phase 2 again from the restored state
        const Trace r2b = run_tokens(T, c, T1, T2);
        report(strf("%s: phase 2 replayed from restore(S_m) = the uninterrupted phase 2 (%zu ints, %zu floats bit for bit, %zu weighted floats, "
                    "%zu counters, %zu fingerprints) and the same final state", name.c_str(), r2.ints.size(), r2.vals.size(), r2.zw.size(), r2.stats.size(),
                    r2.fp.size()),
               r2b == r2 && fingerprint(T) == f_end,
               r2b == r2 ? strf("weighted sums: relative distance %.3g", r2.zw_dist(r2b)) : "differs in: " + r2.diff(r2b));

        // ---- twice more, back to back (a restore from the state another restore's replay left)
        T.restore(*s_m);
        const Trace r2c = run_tokens(T, c, T1, T2);
        report(strf("%s: a second restore and replay: the same trace again", name.c_str()), r2c == r2 && fingerprint(T) == f_end, r2.diff(r2c));

        // ---- negative control 1: phase 2 from an earlier state
        T.restore(*s_early);
        const Trace n1 = run_tokens(T, c, T1, T2);
        report(strf("%s: negative control: phase 2 replayed from an EARLIER snapshot gives another trace", name.c_str()), !(n1 == r2), "differs in: " + r2.diff(n1));

        // ---- negative control 2: another promotion policy, then the policy set back
        const f32 pr = T.promote_ratio(), pm = T.promote_margin();
        const bool dk = T.demote_keep();
        T.restore(*s_m);
        T.set_promotion_policy(pr * 50.0f, pm + 1000.0f, !dk);
        const Trace n2 = run_tokens(T, c, T1, T2);
        T.promote_drain();
        T.restore(*s_m);
        const bool kept = T.promote_ratio() == pr * 50.0f && T.demote_keep() == !dk;      // restore does not touch the policy
        T.set_promotion_policy(pr, pm, dk);
        const Trace n3 = run_tokens(T, c, T1, T2);
        report(strf("%s: negative control: another promotion policy gives another trace; restore leaves the policy alone; set back, the trace is "
                    "the reference again", name.c_str()), !(n2 == r2) && kept && n3 == r2, strf("policy trace differs in: %s; back: %s", r2.diff(n2).c_str(), r2.diff(n3).c_str()));

        // ---- negative control 3: the fingerprint sees one routed step
        T.restore(*s_m);
        std::vector<int> gs, gr, ids;
        for (int i = 0; i < c.top_k; i++) ids.push_back(411 + i);
        std::vector<f32> r((size_t)c.latent, 0.25f), y((size_t)c.top_k * c.latent);
        T.begin_ranked(2, ids.data(), c.top_k, gs, gr);
        if (T.has_cpu_work() || gs.empty()) T.finish_y(r.data(), y.data());
        T.prefetch_wait();
        const bool seen = fingerprint(T) != f_m && !T.state_equal(*s_m);
        T.restore(*s_m);
        report(strf("%s: negative control: one routed step changes the fingerprint and state_equal; a restore undoes it", name.c_str()),
               seen && fingerprint(T) == f_m && T.state_equal(*s_m));
    }
    gpu::slab_free(slab);
    const bool exists = GetFileAttributesA(usage.c_str()) != INVALID_FILE_ATTRIBUTES;
    report(strf("%s: the usage file named in the options was never written (snapshot / restore / destruction)", name.c_str()), !exists);
    DeleteFileA(usage.c_str());
}

int main(int argc, char** argv) {
    const char* env = getenv("NC_CKPT");
    const char* root = getenv("NC_ROOT");
    if (!env || !*env || !root || !*root) die("set NC_CKPT and NC_ROOT");
    Checkpoint ck = Checkpoint::open(env);
    CpuExperts cpu(ck.cfg, 4, true);
    if (!cpu.fast()) die("t_abadv needs the Nano checkpoint and an AVX-512 processor");
    gpu::init();
    const std::string xf1 = std::string(root) + "\\data\\experts.ncx", xf2 = std::string(root) + "\\data\\experts2.ncx";
    char tmp[MAX_PATH];
    GetTempPathA(MAX_PATH, tmp);
    const std::string usage = std::string(tmp) + strf("t_abadv_usage_%lu.bin", (unsigned long)GetCurrentProcessId());
    std::vector<std::string> which;
    for (int i = 1; i < argc; i++) which.push_back(argv[i]);
    if (which.empty()) which = {"compact", "raw", "shards"};
    printf("checkpoint %s; CPU %d threads; GPU %s\n", env, cpu.threads(), gpu::device_name());
    Timer t;
    for (const std::string& w : which) {
        if (w == "compact") one_config(ck, cpu, "compact arena (both expert files)", xf1, xf2, usage);
        else if (w == "raw") one_config(ck, cpu, "raw arena (version-1 file)", xf1, "", usage);
        else if (w == "shards") one_config(ck, cpu, "shards only", "", "", usage);
        else die("t_abadv: unknown read path \"%s\" (compact, raw, shards)", w.c_str());
    }
    printf("%d checks passed, %d failed (%.1f s)\n", g_passes, g_fails, t.sec());
    printf(g_fails ? "ALL: FAIL (%d)\n" : "ALL: PASS\n", g_fails);
    return g_fails ? 1 : 0;
}
