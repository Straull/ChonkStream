// t_kvadv — adversarial review tests of the VRAM hand-over (attention caches <- expert slab) with the REAL tier
// manager, on a tiny synthetic checkpoint, against dumps of ref/ncref.py (the independent reference).
//
//   t_kvadv.exe <tiny ckpt dir> <full dump .npz (fp32)> [<long dump .npz of tools/kv_lref.py (fp32)>]   (inputs: & tests\make_inputs.ps1 [-Long])
//
//   A  hand-overs injected BETWEEN TOKENS of a traced check (every intermediate of every block against ncref, expert
//      ids exact): Engine::handover releases one slab chunk at chosen tokens until the slab is empty, while the tier
//      manager runs with an SSD tier (tiny RAM arena), rebalancing and the routing lookahead (speculative reads in
//      flight). After every hand-over the tier tables are audited through the public introspection.
//   B  the real hook path in the MIDDLE of a long sequence: simulated VRAM pressure (attn_dbg_set_mem_free) makes the
//      growth steps of the progressive caches call the allocation hook while tokens are being generated; the logits of
//      every row are compared with the reference (check_long).
//   C  Engine::ensure_free: frees whole chunks until the requested VRAM is free, and no more than that.
// Prints "ALL: PASS" and returns 0.
#define NOMINMAX
#include <windows.h>

#include <algorithm>
#include <set>

#include "../src/cpu/cpuexp.h"
#include "../src/gpu/attn.h"
#include "../src/model/check.h"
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

// Tier tables seen from outside: every expert in exactly one tier, VRAM slots unique and inside the CURRENT slab,
// RAM slots unique and inside the arena.
static bool audit(const Tiers& T, const Engine& eng, std::string* why) {
    std::set<int> vs, rs;
    int nv = 0;
    for (int g = 0; g < T.n_managed(); g++) {
        const Tiers::Tier t = T.tier_of(g);
        const int s = T.slot_of(g);
        if (t == Tiers::VRAM) {
            nv++;
            if (s < 0 || s >= T.n_vram_slots() || s >= eng.slab_slots() || !vs.insert(s).second) { *why = strf("expert %d: VRAM slot %d (managed %d, slab %d)", g, s, T.n_vram_slots(), eng.slab_slots()); return false; }
        } else if (t == Tiers::RAM) {
            if (s < 0 || s >= T.n_ram_slots() || !rs.insert(s).second) { *why = strf("expert %d: RAM slot %d", g, s); return false; }
        } else if (t == Tiers::SSD) {
            if (s != -1) { *why = strf("expert %d: on the SSD with slot %d", g, s); return false; }
        }
    }
    if (T.n_vram_slots() != eng.slab_slots()) { *why = strf("tier manager manages %d VRAM slots, the slab has %d", T.n_vram_slots(), eng.slab_slots()); return false; }
    if (nv > T.n_vram_slots()) { *why = "more VRAM experts than slots"; return false; }
    return true;
}

// The tier provider, plus a hand-over at the END of chosen tokens (between two steps, where the engine's own growth
// step runs it too), and the largest slot begin() handed out since the last hand-over.
struct Injector : ExpertProvider {
    TierProvider& tp;
    Engine* eng = nullptr;
    std::vector<int> at;            // token indices (counted over the whole run) after which one chunk is handed over
    int tok = 0, done = 0, refused = 0, max_slot = -1, bad_slot = 0, audits_bad = 0;
    std::string why;
    explicit Injector(TierProvider& t) : tp(t) {}
    void begin(int ord, const int* ids, const f32* w, int k, std::vector<int>& gs, std::vector<f32>& gw) override {
        tp.begin(ord, ids, w, k, gs, gw);
        for (int s : gs) { max_slot = std::max(max_slot, s); if (s >= eng->slab_slots()) bad_slot++; }
    }
    void finish(const f32* r, f32* z) override { tp.finish(r, z); }
    bool has_cpu_work() const override { return tp.has_cpu_work(); }
    void prefetch(int ord, const int* ids, int n) override { tp.prefetch(ord, ids, n); }
    bool wants_prefetch() const override { return true; }
    void end_token() override {
        tp.end_token();
        if (std::find(at.begin(), at.end(), tok) != at.end()) {
            if (eng->handover(1, 1)) done++; else refused++;
            max_slot = -1;
            std::string w;
            if (!audit(tp.tiers(), *eng, &w)) { audits_bad++; if (why.empty()) why = strf("after token %d: %s", tok, w.c_str()); }
        }
        tok++;
    }
};

struct FakeFree { Engine* eng = nullptr; size_t slab0 = 0, kv0 = 0; double scale = 1; };
static size_t fake_free(void* u) {
    FakeFree* f = (FakeFree*)u;
    const double rel = (double)(f->slab0 - (f->eng->slab() ? gpu::slab_bytes(f->eng->slab()) : 0)) * f->scale;
    const double used = (double)f->eng->kv_bytes_committed() - (double)f->kv0;
    return rel > used ? (size_t)(rel - used) : 0;
}

struct Rig {
    Checkpoint ck;
    std::unique_ptr<Engine> eng;
    std::unique_ptr<CpuExperts> cpu;
    std::unique_ptr<Tiers> tiers;
    std::unique_ptr<TierProvider> tp;
    std::unique_ptr<Injector> inj;
    Rig(const std::string& dir, EngineOptions eo, int ram_records, int lookahead) : ck(Checkpoint::open(dir)) {
        const ModelConfig& c = ck.cfg;
        eo.verbose = false;
        eo.lookahead = lookahead;
        eng.reset(new Engine(ck, eo));
        cpu.reset(new CpuExperts(c, 2));
        TierOptions to;
        to.ram_bytes = (size_t)ram_records * ((expert_bytes(c) + 63) & ~(size_t)63);
        to.vram_slots = eng->slab_slots();
        to.verbose = false;
        to.half_life_tokens = 20;
        tiers.reset(new Tiers(ck, eng->slab(), *cpu, to));
        tiers->load_initial();
        TierProviderOptions po;
        po.rebalance_moves = 2;
        po.lookahead_off_loads = 0;
        po.lookahead_on_loads = 0;
        tp.reset(new TierProvider(*tiers, po));
        inj.reset(new Injector(*tp));
        inj->eng = eng.get();
        eng->set_provider(inj.get());
        TierProvider* t = tp.get();
        eng->set_vram_vacate([t](int keep) { return t->vacate_vram(keep); });
    }
    ~Rig() { eng->set_provider(nullptr); }
};

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 3) { printf("usage: t_kvadv <tiny ckpt> <full fp32 dump.npz> [<long fp32 dump.npz>]\n"); return 2; }
    const std::string dir = argv[1];
    gpu::init();
    printf("gpu: %s, %.2f GB free\n", gpu::device_name(), (double)gpu::mem_free() / 1e9);

    // ---------------------------------------------------------------------------------------------- A
    for (int variant = 0; variant < 2; variant++) {
        Npz ref(argv[2]);
        EngineOptions eo;
        eo.trace = true;
        eo.max_ctx = 262144;
        eo.kv_grow = true;
        eo.vram_slots = 16;
        eo.slab_chunk_slots = 4;
        eo.vram_headroom = 0;
        Rig R(dir, eo, variant == 0 ? 8 : 40, 6);            // 48 experts: 16 VRAM + 8 RAM + 24 SSD, or 16 + 32 + 0
        const int n_ssd0 = R.tiers->n_managed() - 16 - std::min(R.tiers->n_ram_slots(), R.tiers->n_managed() - 16);
        // check_against resets and runs the dump's tokens; hand-overs after tokens 2, 3, 40, 41 (-> 0 slots) and 90 (refused)
        R.inj->at = {2, 3, 40, 41, 90};
        CheckOptions co;
        co.quiet = true;
        co.tol = 2e-4;
        CheckResult r = check_against(*R.eng, ref, co, stdout);
        const Tiers::Stats st = R.tiers->stats();
        const KvStats ks = R.eng->kv_stats();
        std::string w;
        const bool tab = audit(*R.tiers, *R.eng, &w);
        check(r.pass && r.route_mismatch == 0 && r.near_ties == 0 && R.inj->done == 4 && R.inj->refused == 1 && R.eng->slab_slots() == 0 && R.inj->bad_slot == 0 &&
                  R.inj->audits_bad == 0 && tab && ks.handovers == 4 && ks.refused == 1 && ks.slots == 16 && st.vac_slots == 16 &&
                  st.vac_to_ram + st.vac_to_ssd == (u64)ks.experts && R.eng->stats().gpu_pairs > 0,
              "A%d: %d tokens against ncref (every intermediate, ids exact) with 4 hand-overs between tokens (slab 16 -> 0 slots, a 5th refused); %d experts on "
              "SSD at start; vacated experts: %llu to RAM, %llu to SSD; %llu misses, %llu promotions, %llu speculative reads; final logits %.2e; GPU pairs %llu%s%s",
              variant, r.tokens, n_ssd0, (unsigned long long)st.vac_to_ram, (unsigned long long)st.vac_to_ssd, (unsigned long long)st.misses,
              (unsigned long long)st.promotions, (unsigned long long)st.pf_reads, r.fam["final_logits"].array, (unsigned long long)R.eng->stats().gpu_pairs,
              r.first_fail.empty() ? "" : (" — " + r.first_fail).c_str(), R.inj->why.empty() && w.empty() ? "" : (" — audit: " + R.inj->why + " " + w).c_str());
        // the untraced path on the same sequence with the slab gone (CPU only now)
        const u64 gp0 = R.eng->stats().gpu_pairs;
        CheckResult u = check_logits_untraced(*R.eng, ref, co, false, stdout);
        check(u.pass && R.eng->stats().gpu_pairs == gp0, "A%d: untraced pass after the slab is gone: %s, %llu GPU pairs", variant,
              u.pass ? "pass" : u.first_fail.c_str(), (unsigned long long)(R.eng->stats().gpu_pairs - gp0));
    }

    // ---------------------------------------------------------------------------------------------- C
    {
        EngineOptions eo;
        eo.max_ctx = 4096;
        eo.kv_grow = true;
        eo.vram_slots = 24;
        eo.slab_chunk_slots = 4;
        eo.vram_headroom = 0;
        Rig R(dir, eo, 8, 0);
        FakeFree ff;
        ff.eng = R.eng.get();
        ff.slab0 = gpu::slab_bytes(R.eng->slab());
        ff.kv0 = R.eng->kv_bytes_committed();
        ff.scale = 1;
        const size_t chunk = ff.slab0 / 6;
        // real free VRAM is large: ensure_free(bytes) with bytes far below it must do nothing
        const int n0 = R.eng->ensure_free(1 << 20);
        // ask for "all free VRAM + 2.5 chunks": exactly 3 chunks must go (the request is in real bytes)
        const size_t fr = gpu::mem_free();
        const int n1 = R.eng->ensure_free(fr + chunk * 5 / 2);
        std::string w;
        const bool tab = audit(*R.tiers, *R.eng, &w);
        check(n0 == 0 && n1 >= 12 && n1 <= 24 && n1 % 4 == 0 && R.eng->slab_slots() == 24 - n1 && tab,
              "C: ensure_free below the free VRAM releases nothing (%d slots); asking for 2.5 chunks more than is free releases %d slots in whole chunks "
              "(slab %d left)%s", n0, n1, R.eng->slab_slots(), w.empty() ? "" : (" — audit: " + w).c_str());
    }

    // ---------------------------------------------------------------------------------------------- B
    if (argc >= 4) {
        Npz ref(argv[3]);
        if (!is_long_dump(ref)) die("t_kvadv: %s is not a dump of tools/kv_lref.py", argv[3]);
        EngineOptions eo;
        eo.trace = true;
        eo.max_ctx = 262144;
        eo.kv_grow = true;
        eo.vram_slots = 24;
        eo.slab_chunk_slots = 4;
        eo.vram_headroom = 0;
        eo.handover_bytes = 1;
        eo.max_blocks = (int)ref.read_int("nblocks")[0];
        Rig R(dir, eo, 8, 6);
        FakeFree ff;
        ff.eng = R.eng.get();
        ff.slab0 = gpu::slab_bytes(R.eng->slab());
        ff.kv0 = R.eng->kv_bytes_committed();
        // one slab chunk (4 tiny records) pays for 2.5 growth steps of 2 MB: the 12 growth steps of a 40,000-token
        // sequence (2 attention blocks x 3 arrays x 2 more chunks) need 5 hand-overs, all in the middle of the sequence
        ff.scale = 2.5 * 2097152.0 / ((double)ff.slab0 / 6.0);
        gpu::attn_dbg_set_mem_free(fake_free, &ff);
        CheckOptions co;
        co.quiet = true;
        co.tol = 1e-3;
        Timer tm;
        CheckResult r = check_long(*R.eng, ref, co, stdout);
        gpu::attn_dbg_set_mem_free(nullptr, nullptr);
        const KvStats ks = R.eng->kv_stats();
        const Tiers::Stats st = R.tiers->stats();
        std::string w;
        const bool tab = audit(*R.tiers, *R.eng, &w);
        check(r.pass && ks.handovers >= 4 && ks.refused == 0 && R.eng->slab_slots() == 24 - 4 * ks.handovers && tab && R.inj->bad_slot == 0 &&
                  R.eng->stats().gpu_pairs > 0 && st.vac_slots == (u64)(4 * ks.handovers),
              "B: %d tokens, logits of every row against ncref, with %d hand-overs triggered by cache growth in the middle of the sequence (slab 24 -> %d "
              "slots, %d experts moved out: %llu to RAM, %llu to SSD); argmax equal on %d rows; %.1f MB of caches; %.0f s%s%s", r.tokens, ks.handovers,
              R.eng->slab_slots(), ks.experts, (unsigned long long)st.vac_to_ram, (unsigned long long)st.vac_to_ssd, r.argmax_agree,
              R.eng->kv_bytes_committed() / 1048576.0, tm.sec(), r.first_fail.empty() ? "" : (" — " + r.first_fail).c_str(), w.empty() ? "" : (" — audit: " + w).c_str());
    }
    gpu::sync();
    printf("%d checks, %d failed\n", g_checks, g_fails);
    printf("ALL: %s\n", g_fails ? "FAIL" : "PASS");
    return g_fails ? 1 : 0;
}
