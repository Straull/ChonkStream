// t_ingest.cpp — Engine::ingest, the layer-major pass of src/prefill wired into the engine, on the tiny synthetic
// checkpoints of t_prefill (build\pf\tiny\ta: dense attention, idx_topk 2048; build\pf\tiny\tk: sparse, idx_topk 8). Inputs: & tests\make_inputs.ps1.
// Well under 500 MB of VRAM and 1 GB of RAM: no GPU lock needed.
//
//   I1  ingest(n-1) + step(last) + 12 continuation steps vs n + 12 token steps: logits of the last prompt row and of every
//       continuation row within the documented bound (fp32 caches: 1e-4 relative; FP8 caches: 1e-2 and the same argmax),
//       for both accumulation orders (seq, mv), every cache mode (fp32/fp32, fp8/fp32, fp8/fp8), lengths around the
//       sparse-attention threshold (tk: 7..17 tokens around idx_topk = 8) and up to 150 tokens.
//   I2  BIT-EXACT where it must be (state bytes of every GDP core and every attention cache row, and the following
//       logits): one call vs two calls (n1 + n2), segments 1 / 3 / 7 / n, a fresh engine vs one that ingested and was
//       reset; and with the TIER MANAGER as the expert source (slab residents read in place, RAM residents converted
//       back to canonical bytes, the rest from the SSD) against every expert from the SSD (DirectProvider, and the tier
//       rig with --ingest-source ssd). Negative control: a source that hands out the NEIGHBOUR expert's record for RAM
//       residents must change the state.
//   I3  sessions: ingest -> session_save -> session_load in another engine: same state bytes, and the continuation (steps)
//       bit-identical; session_load -> ingest a new turn: identical to the original engine ingesting the same turn.
//   I4  tier bookkeeping: the slab is back to its size after the pass, the tier tables are consistent (every VRAM
//       expert in its own slot of the current slab), the prompt's routed pairs were added to the totals exactly (n x
//       n_moe x top_k), the experts came from all three tiers, and the VRAM reserve held.
//   I5  cancellation: a pass cancelled at its 3rd block returns -1 within one block, the sequence is reset (pos 0, every
//       cache empty) and the engine then ingests and generates exactly as a fresh one.
//   I6  a plan that does not fit (VRAM reserve larger than the free VRAM): nothing is done (0, the state untouched), and
//       the tokens can be fed by steps afterwards with the same logits as a fresh engine.
//   I7  the route hook sees the pass's routing token-major after the pass: equal to the token steps' routing.
// Prints "ALL: PASS" and returns 0.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <algorithm>
#include <memory>
#include <random>
#include <set>

#include "../src/cpu/cpuexp.h"
#include "../src/gpu/attn.h"
#include "../src/gpu/gdp.h"
#include "../src/model/direct.h"
#include "../src/model/engine.h"
#include "../src/model/session.h"
#include "../src/tier/tier.h"
#include "../src/tier/tprov.h"

using namespace nc;

static int g_fail = 0, g_pass = 0;
static void check(bool ok, const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    printf("  [%s] ", ok ? "PASS" : "FAIL");
    vprintf(fmt, ap);
    printf("\n");
    va_end(ap);
    (ok ? g_pass : g_fail)++;
}

static std::vector<int> rand_ids(int n, int vocab, u32 seed) {
    std::mt19937 g(seed);
    std::vector<int> v((size_t)n);
    for (int& x : v) x = (int)(g() % (u32)vocab);
    return v;
}
static double arr_err(const f32* a, const f32* b, size_t n) {
    double md = 0, mb = 0;
    for (size_t i = 0; i < n; i++) { md = std::max(md, std::fabs((double)a[i] - b[i])); mb = std::max(mb, std::fabs((double)b[i])); }
    return mb > 0 ? md / mb : md;
}
static int argmax(const std::vector<f32>& v) { return (int)(std::max_element(v.begin(), v.end()) - v.begin()); }

// every byte of the sequence state: GDP S + conv history of every core, then every attention cache row (all arrays)
static std::vector<u8> state_bytes(const Engine& e) {
    gpu::sync();
    std::vector<u8> out;
    for (gpu::GdpCore* g : e.gdp_cores()) {
        const gpu::GdpDims& d = gpu::gdp_dims(g);
        std::vector<f32> s = gpu::download_vec<f32>(gpu::gdp_S(g), (size_t)d.heads * d.dv * d.dk);
        std::vector<f32> h = gpu::download_vec<f32>(gpu::gdp_hist(g), (size_t)d.channels() * (d.conv - 1));
        out.insert(out.end(), (u8*)s.data(), (u8*)(s.data() + s.size()));
        out.insert(out.end(), (u8*)h.data(), (u8*)(h.data() + h.size()));
    }
    for (gpu::AttCore* a : e.attn_cores()) {
        const gpu::AttCacheLayout lay = gpu::attn_cache_layout(a);
        const int rows = gpu::attn_len(a);
        std::vector<std::vector<u8>> arr((size_t)lay.n_arrays);
        void* dst[3] = {nullptr, nullptr, nullptr};
        for (int x = 0; x < lay.n_arrays; x++) { arr[(size_t)x].resize((size_t)rows * lay.stride[x] + 1); dst[x] = arr[(size_t)x].data(); }
        if (rows) gpu::attn_export(a, 0, rows, dst);
        out.insert(out.end(), (u8*)&rows, (u8*)&rows + 4);
        for (auto& v : arr) out.insert(out.end(), v.begin(), v.end() - 1);
    }
    return out;
}

// ------------------------------------------------------------------------------------------------ rigs
struct Mode { bool kv8, iq8; const char* name; };

static bool g_interleave = false;        // residents of every MoE block in every tier (TierOptions::interleave)
struct Rig {
    Checkpoint ck;
    std::unique_ptr<Engine> eng;
    std::unique_ptr<DirectProvider> dp;
    std::unique_ptr<CpuExperts> cpu;
    std::unique_ptr<Tiers> tiers;
    std::unique_ptr<TierProvider> tp;
    ExpertProvider* wrap = nullptr;      // a provider set in place of tp (negative control)
    // tiers = false: DirectProvider, no slab (every expert from the SSD); true: tier manager with vram / ram experts
    Rig(const std::string& dir, Mode m, bool tiered, int vram = 0, int ram = 0, size_t reserve = (size_t)1024 << 20) : ck(Checkpoint::open(dir)) {
        const ModelConfig& c = ck.cfg;
        EngineOptions eo;
        eo.verbose = false;
        eo.ffn1 = getenv("NC_TEST_FFN1") != nullptr;     // the whole suite on the single-launch FFN (column-stored matrices)
        eo.max_ctx = 512;
        eo.kv_fp8 = m.kv8;
        eo.iq_fp8 = m.iq8;
        eo.kv_grow = true;
        eo.slab_chunk_slots = 4;
        eo.vram_slots = tiered ? vram : 0;
        eo.vram_reserve = reserve;
        eng.reset(new Engine(ck, eo));
        if (!tiered) {
            dp.reset(new DirectProvider(ck, DirectOptions()));
            eng->set_provider(dp.get());
            return;
        }
        cpu.reset(new CpuExperts(c, 2));
        TierOptions to;
        to.ram_bytes = (size_t)ram * ((expert_bytes(c) + 63) & ~(size_t)63);
        to.vram_slots = eng->slab_slots();
        to.verbose = false;
        to.half_life_tokens = 20;
        to.interleave = g_interleave;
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
    ~Rig() { eng->set_provider(nullptr); }
    // feeds ids[0..n) by steps (logits of rows >= from kept)
    std::vector<std::vector<f32>> steps(const std::vector<int>& ids, size_t first, int from) {
        std::vector<std::vector<f32>> out;
        for (size_t i = first; i < ids.size(); i++) {
            const f32* lg = eng->step(ids[i], (int)i >= from);
            if (lg) out.emplace_back(lg, lg + ck.cfg.vocab);
        }
        return out;
    }
};

static bool tiers_ok(const Tiers& T, const Engine& eng, std::string* why) {
    std::set<int> vs, rs;
    for (int g = 0; g < T.n_managed(); g++) {
        const Tiers::Tier t = T.tier_of(g);
        const int s = T.slot_of(g);
        if (t == Tiers::VRAM && (s < 0 || s >= T.n_vram_slots() || s >= eng.slab_slots() || !vs.insert(s).second)) { *why = strf("expert %d VRAM slot %d", g, s); return false; }
        if (t == Tiers::RAM && (s < 0 || s >= T.n_ram_slots() || !rs.insert(s).second)) { *why = strf("expert %d RAM slot %d", g, s); return false; }
    }
    if (T.n_vram_slots() != eng.slab_slots()) { *why = strf("%d managed VRAM slots, slab %d", T.n_vram_slots(), eng.slab_slots()); return false; }
    return true;
}

// a provider that forwards to the tier provider but hands out the record of expert (e + 1) % E for RAM residents
struct WrongHost : ExpertProvider {
    TierProvider& t;
    int E;
    WrongHost(TierProvider& tp, int n_experts) : t(tp), E(n_experts) {}
    void begin(int o, const int* ids, const f32* w, int k, std::vector<int>& gs, std::vector<f32>& gw) override { t.begin(o, ids, w, k, gs, gw); }
    void finish(const f32* r, f32* z) override { t.finish(r, z); }
    bool has_cpu_work() const override { return t.has_cpu_work(); }
    bool ranked() const override { return true; }
    void begin_ranked(int o, const int* ids, int k, std::vector<int>& gs, std::vector<int>& gr) override { t.begin_ranked(o, ids, k, gs, gr); }
    void finish_y(const f32* r, f32* y) override { t.finish_y(r, y); }
    void end_token() override { t.end_token(); }
    void ingest_begin() override { t.ingest_begin(); }
    bool ingest_source() const override { return true; }
    int ingest_slot(int mo, int e) const override { return t.ingest_slot(mo, e); }
    bool ingest_host(int mo, int e) const override { return t.ingest_host(mo, e); }
    void ingest_host_fill(int mo, int e, u8* dst) const override {
        const int f = (e + 1) % E;
        if (t.ingest_host(mo, f)) t.ingest_host_fill(mo, f, dst);
        else t.ingest_host_fill(mo, e, dst);
    }
    int ingest_recent_tokens() const override { return t.ingest_recent_tokens(); }
    void ingest_end(const u32* a, int na, const u32* b, int nb) override { t.ingest_end(a, na, b, nb); }
};

// the tier provider with half of its VRAM slots given up for the pass, as when the slab has to shrink for it
struct Shrinking : WrongHost {
    int keep;
    Shrinking(TierProvider& tp, int n_experts, int k) : WrongHost(tp, n_experts), keep(k) {}
    void ingest_begin() override { t.ingest_begin(); t.vacate_vram(keep); }
    void ingest_host_fill(int mo, int e, u8* dst) const override { t.ingest_host_fill(mo, e, dst); }
    bool ingest_retain_wanted(int mo, int e) const override { return t.ingest_retain_wanted(mo, e); }
    void ingest_retain(int mo, int e, const u8* rec) override { t.ingest_retain(mo, e, rec); }
    void ingest_consumed(int mo) override { t.ingest_consumed(mo); }
};

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const char* root = getenv("NC_ROOT");
    if (!root) die("NC_ROOT not set (dot-source env.ps1)");
    const std::string g_root = root;
    const std::string scratch = argc >= 2 ? argv[1] : g_root + "\\build\\s2";
    if (getenv("NC_TEST_FFN1")) printf("NC_TEST_FFN1 is set: every engine of this run uses the single-launch FFN (EngineOptions::ffn1)\n");
    gpu::init();
    const Mode modes[3] = {{false, false, "fp32/fp32"}, {true, false, "fp8/fp32"}, {true, true, "fp8/fp8"}};
    const Mode F32 = modes[0];

    for (int variant = 0; variant < 2; variant++) {
        const std::string dir = g_root + (variant ? "\\build\\pf\\tiny\\tk" : "\\build\\pf\\tiny\\ta");
        Checkpoint ck0 = Checkpoint::open(dir);
        const ModelConfig& c = ck0.cfg;
        const int V = c.vocab;
        const int n_exp = c.n_moe * c.n_experts;
        printf("\n==== %s (%s, idx_topk %d, %d blocks, %d MoE ordinals, %d experts, top_k %d)\n", dir.c_str(), variant ? "sparse" : "dense", c.idx_topk, c.n_blocks,
               c.n_moe, n_exp, c.top_k);
        const int K_CONT = 12;

        // ---------------------------------------------------------------- I1 ingest + steps vs steps
        printf("I1 ingest(n-1) + steps vs token steps (logits of the last prompt row and %d continuation rows):\n", K_CONT);
        std::vector<int> lens = variant ? std::vector<int>{2, 7, 8, 9, 10, 17, 40, 150} : std::vector<int>{2, 9, 40, 150};
        for (const Mode& md : modes) {
            for (int order = 0; order < 2; order++) {
                double worst = 0;
                int flips = 0, rows = 0;
                std::string where;
                for (int n : lens) {
                    std::vector<int> ids = rand_ids(n + K_CONT, V, 100 + (u32)n);
                    Rig ref(dir, md, false);
                    auto lr = ref.steps(ids, 0, n - 1);
                    Rig r(dir, md, false);
                    IngestOptions io;
                    io.gemm_order = order;
                    IngestStats st;
                    const int got = r.eng->ingest(ids.data(), n - 1, io, &st);
                    if (got != n - 1) { check(false, "%s, %s, n = %d: ingest returned %d (%s)", md.name, order ? "mv" : "seq", n, got, st.note.c_str()); continue; }
                    auto li = r.steps(ids, (size_t)(n - 1), n - 1);
                    for (size_t i = 0; i < lr.size() && i < li.size(); i++) {
                        const double e = arr_err(li[i].data(), lr[i].data(), (size_t)V);
                        if (e > worst) { worst = e; where = strf("n = %d row %zu", n, (size_t)(n - 1) + i); }
                        flips += argmax(li[i]) != argmax(lr[i]);
                        rows++;
                    }
                    if (lr.size() != li.size()) check(false, "row count %zu vs %zu", li.size(), lr.size());
                }
                const bool fp32 = !md.kv8 && !md.iq8;
                const double bound = fp32 ? 1e-4 : 1e-2;
                check(worst <= bound && (fp32 || flips == 0) && rows > 0, "%s caches, %s order, lengths %d..%d: %d rows, worst logits array error %.2e (%s; bound %.0e), argmax differs on %d rows",
                      md.name, order ? "mv" : "seq", lens.front(), lens.back(), rows, worst, where.c_str(), bound, flips);
            }
        }

        {   // negative control of I1: one prompt token changed in the ingested prompt must exceed the bound by far
            const int n = 40;
            std::vector<int> ids = rand_ids(n + K_CONT, V, 140);
            Rig ref(dir, F32, false);
            auto lr = ref.steps(ids, 0, n - 1);
            std::vector<int> bad = ids;
            bad[(size_t)n / 2] = (bad[(size_t)n / 2] + 1) % V;
            Rig r(dir, F32, false);
            IngestOptions io;
            IngestStats st;
            r.eng->ingest(bad.data(), n - 1, io, &st);
            auto li = r.steps(ids, (size_t)(n - 1), n - 1);
            double worst = 0;
            for (size_t i = 0; i < lr.size() && i < li.size(); i++) worst = std::max(worst, arr_err(li[i].data(), lr[i].data(), (size_t)V));
            check(worst > 1e-3, "negative control: prompt token %d changed in the ingested prompt: worst logits array error %.2e (> 1e-3)", n / 2, worst);
        }

        // ---------------------------------------------------------------- I2 bit-exact invariances
        printf("I2 bit-exact where it must be:\n");
        {
            const int n = variant ? 60 : 100;
            std::vector<int> ids = rand_ids(n + K_CONT, V, 2002);
            auto run = [&](Rig& r, const std::vector<std::pair<int, int>>& calls, int segment, std::vector<std::vector<f32>>* cont, IngestStats* last = nullptr) {
                int p = 0;
                for (auto& cl : calls) {
                    IngestOptions io;
                    io.segment = segment;
                    if (cl.second == 1) io.src_ram = false;
                    if (cl.second == 2) { io.src_ram = false; io.src_vram = false; }
                    IngestStats st;
                    const int got = r.eng->ingest(ids.data() + p, cl.first, io, &st);
                    if (got != cl.first) die("t_ingest: ingest returned %d (%s)", got, st.note.c_str());
                    if (last) *last = st;
                    p += cl.first;
                }
                std::vector<u8> s = state_bytes(*r.eng);
                if (cont) *cont = r.steps(ids, (size_t)p, p);
                return s;
            };
            std::vector<std::vector<f32>> c0, c1;
            Rig a(dir, F32, false);
            const std::vector<u8> s_one = run(a, {{n, 0}}, 0, &c0);
            {
                Rig b(dir, F32, false);
                const std::vector<u8> s = run(b, {{n / 3, 0}, {n - n / 3, 0}}, 0, &c1);
                check(s == s_one && c1 == c0, "one call (%d) vs two calls (%d + %d): state bytes (%zu) and continuation logits %s", n, n / 3, n - n / 3, s.size(),
                      s == s_one && c1 == c0 ? "identical" : "DIFFER");
                Rig d(dir, F32, false);
                const std::vector<u8> s3 = run(d, {{5, 0}, {1, 0}, {1, 0}, {n - 7, 0}}, 0, nullptr);
                check(s3 == s_one, "four calls (5 + 1 + 1 + %d): state bytes %s", n - 7, s3 == s_one ? "identical" : "DIFFER");
            }
            for (int seg : {1, 3, 7}) {
                Rig b(dir, F32, false);
                const std::vector<u8> s = run(b, {{n, 0}}, seg, &c1);
                check(s == s_one && c1 == c0, "segments of %d vs one segment: state bytes and continuation %s", seg, s == s_one && c1 == c0 ? "identical" : "DIFFER");
            }
            {   // a reset engine is a fresh one
                Rig b(dir, F32, false);
                run(b, {{n / 2, 0}}, 0, nullptr);
                b.steps(ids, 0, 1 << 30);
                b.eng->reset();
                const std::vector<u8> s = run(b, {{n, 0}}, 0, &c1);
                check(s == s_one && c1 == c0, "after an ingestion, steps and reset(): state bytes and continuation %s", s == s_one && c1 == c0 ? "identical" : "DIFFER");
            }
            // the tier manager as the source: a third of the experts in the slab, a third in the RAM arena, the rest on the SSD
            const int nv = std::max(4, n_exp / 3 / 4 * 4), nr = std::max(c.top_k + 2, n_exp / 3);
            IngestStats st_t;
            {
                Rig t(dir, F32, true, nv, nr);
                const std::vector<u8> s = run(t, {{n, 0}}, 0, &c1, &st_t);
                check(s == s_one && c1 == c0 && st_t.rec_vram > 0 && st_t.rec_ram > 0 && st_t.rec_ssd > 0,
                      "tier source (slab %d slots, arena %d records): experts %llu read in VRAM, %llu converted from RAM, %llu from the SSD; state bytes and continuation vs "
                      "every expert from the SSD: %s", nv, nr, (unsigned long long)st_t.rec_vram, (unsigned long long)st_t.rec_ram, (unsigned long long)st_t.rec_ssd,
                      s == s_one && c1 == c0 ? "identical" : "DIFFER");
            }
            for (int srcmode : {1, 2}) {
                Rig t(dir, F32, true, nv, nr);
                IngestStats st;
                const std::vector<u8> s = run(t, {{n, srcmode}}, 0, &c1, &st);
                check(s == s_one && c1 == c0 && st.rec_ram == 0 && (srcmode == 1 ? st.rec_vram > 0 : st.rec_vram == 0),
                      "tier rig, source %s: %llu in VRAM, %llu from RAM, %llu from the SSD; state and continuation %s", srcmode == 1 ? "vram (no RAM conversion)" : "ssd",
                      (unsigned long long)st.rec_vram, (unsigned long long)st.rec_ram, (unsigned long long)st.rec_ssd, s == s_one && c1 == c0 ? "identical" : "DIFFER");
            }
            {   // negative control: RAM residents served as their neighbour
                Rig t(dir, F32, true, nv, nr);
                WrongHost w(*t.tp, c.n_experts);
                t.eng->set_provider(&w);
                const std::vector<u8> s = run(t, {{n, 0}}, 0, nullptr);
                t.eng->set_provider(t.tp.get());
                check(s != s_one, "negative control: RAM residents handed out as the neighbour expert's record: state %s", s != s_one ? "differs (as it must)" : "IDENTICAL (control failed)");
            }
            // ---- I4 tier bookkeeping
            printf("I4 tier bookkeeping:\n");
            {
                Rig t(dir, F32, true, nv, nr);
                std::vector<u64> tot0((size_t)n_exp);
                for (int g = 0; g < n_exp; g++) tot0[(size_t)g] = t.tiers->total_of(g);
                const u64 conv0 = t.tiers->conversations();
                const int slab0 = t.eng->slab_slots();
                IngestStats st;
                IngestOptions io;
                const int got = t.eng->ingest(ids.data(), n, io, &st);
                u64 added = 0;
                for (int g = 0; g < n_exp; g++) added += t.tiers->total_of(g) - tot0[(size_t)g];
                std::string why;
                const bool tab = tiers_ok(*t.tiers, *t.eng, &why);
                check(got == n && added == (u64)n * c.n_moe * c.top_k && t.tiers->conversations() == conv0 + 1,
                      "routed pairs added to the totals: %llu (n x n_moe x top_k = %llu); conversations %llu -> %llu", (unsigned long long)added,
                      (unsigned long long)n * c.n_moe * c.top_k, (unsigned long long)conv0, (unsigned long long)t.tiers->conversations());
                check(tab && t.eng->slab_slots() == slab0 && st.slab_after == slab0 && t.eng->pos() == n,
                      "slab %d -> %d -> %d slots (back to its size), pos %d, tier tables %s", st.slab_before, st.slab_during, st.slab_after, t.eng->pos(),
                      tab ? "consistent" : why.c_str());
                check(st.vram_min_free >= t.eng->options().vram_reserve, "VRAM reserve held: smallest free %.1f MB >= %.1f MB", st.vram_min_free / 1048576.0,
                      t.eng->options().vram_reserve / 1048576.0);
                // the continuation through the tier manager (begin / finish) after the pass equals the reference
                auto cc = t.steps(ids, (size_t)n, n);
                check(cc == c0, "continuation by the tier provider after the pass: logits %s", cc == c0 ? "identical to the reference" : "DIFFER");
            }
        }

        // ---------------------------------------------------------------- I3 sessions
        printf("I3 sessions:\n");
        {
            const int n1 = variant ? 30 : 60, n2 = variant ? 25 : 50;
            std::vector<int> ids = rand_ids(n1 + n2 + K_CONT, V, 3003);
            const std::string path = scratch + "\\s2_t_ingest_session.bin";
            const u64 ident = session_identity(ck0);
            Rig a(dir, F32, false);
            IngestOptions io;
            IngestStats st;
            a.eng->ingest(ids.data(), n1, io, &st);
            const std::vector<u8> sa = state_bytes(*a.eng);
            SessionMeta meta;
            meta.pos = n1;
            meta.tokens.assign(ids.begin(), ids.begin() + n1);
            std::string err;
            bool ok = session_save(path, ident, meta, a.eng->gdp_cores(), a.eng->attn_cores(), &err);
            Rig b(dir, F32, false);
            SessionMeta got;
            ok = ok && session_load(path, ident, b.eng->gdp_cores(), b.eng->attn_cores(), &got, &err);
            if (ok) b.eng->restore_pos(got.pos);
            const std::vector<u8> sb = ok ? state_bytes(*b.eng) : std::vector<u8>();
            check(ok && sb == sa && got.tokens == meta.tokens, "ingest(%d) -> session_save -> session_load in another engine: state bytes %s%s%s", n1,
                  sb == sa ? "identical" : "DIFFER", err.empty() ? "" : ": ", err.c_str());
            // the loaded engine ingests the next turn exactly as the original
            a.eng->ingest(ids.data() + n1, n2, io, &st);
            b.eng->ingest(ids.data() + n1, n2, io, &st);
            const std::vector<u8> sa2 = state_bytes(*a.eng), sb2 = state_bytes(*b.eng);
            auto ca = a.steps(ids, (size_t)(n1 + n2), n1 + n2), cb = b.steps(ids, (size_t)(n1 + n2), n1 + n2);
            check(sa2 == sb2 && ca == cb, "session_load -> ingest(%d) (a new turn) -> %d steps vs the original engine: state and logits %s", n2, K_CONT,
                  sa2 == sb2 && ca == cb ? "identical" : "DIFFER");
            DeleteFileA(path.c_str());
        }

        // ---------------------------------------------------------------- I5 cancellation
        printf("I5 cancellation:\n");
        {
            const int n = variant ? 60 : 100;
            std::vector<int> ids = rand_ids(n + K_CONT, V, 5005);
            Rig ref(dir, F32, false);
            IngestOptions io;
            IngestStats st;
            ref.eng->ingest(ids.data(), n, io, &st);
            auto cr = ref.steps(ids, (size_t)n, n);
            Rig r(dir, F32, false);
            r.steps(ids, 0, 1 << 30);                     // a conversation in progress
            r.eng->reset();
            r.eng->ingest(ids.data(), 5, io, &st);        // ... and an ingested prefix
            int polls = 0;
            IngestOptions ic;
            ic.cancel = [&polls] { return ++polls >= 3; };
            const int got = r.eng->ingest(ids.data() + 5, n - 5, ic, &st);
            bool empty = r.eng->pos() == 0;
            for (gpu::AttCore* a : r.eng->attn_cores()) empty = empty && gpu::attn_len(a) == 0;
            check(got == -1 && st.status == -1 && empty && polls == 3, "cancelled at the 3rd block: returned %d, %d polls, pos %d, caches empty: %s; %.2f ms from the cancel to the return",
                  got, polls, r.eng->pos(), empty ? "yes" : "NO", st.sec_cancel * 1e3);
            r.eng->ingest(ids.data(), n, io, &st);
            auto cc = r.steps(ids, (size_t)n, n);
            check(cc == cr, "after the cancellation: ingest(%d) + %d steps identical to a fresh engine: %s", n, K_CONT, cc == cr ? "yes" : "NO");
        }

        // ---------------------------------------------------------------- I6 plan that does not fit
        printf("I6 a plan that does not fit:\n");
        {
            const int n = 40;
            std::vector<int> ids = rand_ids(n + K_CONT, V, 6006);
            Rig ref(dir, F32, false);
            auto cr = ref.steps(ids, 0, n);
            Rig r(dir, F32, false, 0, 0, gpu::mem_free() + ((size_t)1 << 30));      // reserve larger than the free VRAM
            r.steps(ids, 0, 1 << 30);
            r.eng->reset();
            const std::vector<u8> s0 = state_bytes(*r.eng);
            IngestOptions io;
            IngestStats st;
            const int got = r.eng->ingest(ids.data(), n, io, &st);
            const bool same = state_bytes(*r.eng) == s0 && r.eng->pos() == 0;
            check(got == 0 && st.status == 0 && same, "returned %d (%s); state untouched: %s", got, st.note.c_str(), same ? "yes" : "NO");
            auto cc = r.steps(ids, 0, n);
            check(cc == cr, "the tokens fed by steps afterwards: logits identical to a fresh engine: %s", cc == cr ? "yes" : "NO");
        }
        {   // another program takes the VRAM between the plan and the pass: not run either, wherever the memory runs out
            const int n = 40;
            std::vector<int> ids = rand_ids(n + K_CONT, V, 6007);
            Rig ref(dir, F32, false);
            auto cr = ref.steps(ids, 0, n);
            int refused = 0, ran = 0;
            bool ok = true;
            for (int k = 0; k <= 12; k++) {
                const size_t fr = gpu::mem_free();
                Rig r(dir, F32, false);
                r.steps(std::vector<int>(ids.begin(), ids.begin() + 5), 0, 1 << 30);
                const std::vector<u8> s0 = state_bytes(*r.eng);
                IngestOptions io;
                IngestStats st;
                io.debug_vram_taken = fr > ((size_t)1 << 30) ? fr - ((size_t)1 << 30) - ((size_t)k << 23) : 0;      // 0 to 96 MB above the reserve of 1 GB
                const int got = r.eng->ingest(ids.data() + 5, n - 5, io, &st);
                if (got == 0) { refused++; ok = ok && st.status == 0 && st.note.rfind("free VRAM", 0) == 0 && r.eng->pos() == 5 && state_bytes(*r.eng) == s0; }
                else ran++;
                if (got == 0) ok = ok && r.steps(ids, 5, n) == cr;
            }
            check(ok && refused > 0, "VRAM taken after the plan: %d passes not run and the state untouched, %d run: %s", refused, ran, ok ? "yes" : "NO");
        }

        // ---------------------------------------------------------------- I7 route hook
        printf("I7 route hook:\n");
        {
            const int n = variant ? 40 : 70;
            std::vector<int> ids = rand_ids(n, V, 7007);
            std::vector<int> rs, ri;
            {
                Rig r(dir, F32, false);
                r.eng->set_route_hook([&rs, &c](int b, const f32*, int* id, f32*) { rs.push_back(b); rs.insert(rs.end(), id, id + c.top_k); });
                r.steps(ids, 0, 1 << 30);
            }
            {
                Rig r(dir, F32, false);
                r.eng->set_route_hook([&ri, &c](int b, const f32*, int* id, f32*) { ri.push_back(b); ri.insert(ri.end(), id, id + c.top_k); });
                IngestOptions io;
                IngestStats st;
                r.eng->ingest(ids.data(), n, io, &st);
            }
            check(!rs.empty() && rs == ri, "%zu routing records (token-major) from the pass %s the token steps'", rs.size() / (size_t)(1 + c.top_k),
                  rs == ri ? "identical to" : "DIFFERENT from");
        }

        // ---------------------------------------------------------------- I9 parked attention caches
        printf("I9 parked attention caches (IngestOptions::park = every '*' block):\n");
        for (const Mode& md : modes) {
            const int n = variant ? 60 : 100, n1 = 17;
            std::vector<int> ids = rand_ids(n + K_CONT, V, 9009);
            const int nv = std::max(4, n_exp / 3 / 4 * 4), nr = std::max(2 * c.top_k + 4, n_exp / 2);
            Rig a(dir, md, false);
            IngestOptions io;
            IngestStats st;
            a.eng->ingest(ids.data(), n, io, &st);
            const std::vector<u8> s0 = state_bytes(*a.eng);
            auto c0 = a.steps(ids, (size_t)n, n);
            for (int tiered = 0; tiered < 2; tiered++) {
                Rig b(dir, md, tiered != 0, nv, nr);
                IngestOptions ip;
                ip.park = 8;                                  // clamped to the number of attention blocks
                ip.segment = 7;
                IngestStats s1, s2;
                const bool ran = b.eng->ingest(ids.data(), n1, ip, &s1) == n1 && b.eng->ingest(ids.data() + n1, n - n1, ip, &s2) == n - n1;
                const std::vector<u8> s = state_bytes(*b.eng);
                std::string why;
                const bool tab = !tiered || tiers_ok(*b.tiers, *b.eng, &why);
                auto cc = b.steps(ids, (size_t)n, n);
                check(ran && s1.parked == 2 && s2.parked == 2 && s2.park_bytes > 0 && s == s0 && cc == c0 && tab,
                      "%s caches, %s: calls of %d + %d tokens in segments of 7 with %d caches parked: state bytes and continuation %s%s", md.name,
                      tiered ? "tier manager (RAM slots lent)" : "no tiers (page-locked memory)", n1, n - n1, s2.parked, s == s0 && cc == c0 ? "identical" : "DIFFER",
                      tab ? "" : (", tier tables: " + why).c_str());
                // cancelled in the middle, then a normal pass
                b.eng->reset();
                int polls = 0;
                ip.cancel = [&polls] { return ++polls >= 9; };
                const int got = b.eng->ingest(ids.data(), n, ip, &s1);
                IngestStats s3;
                b.eng->ingest(ids.data(), n, io, &s3);
                check(got == -1 && s3.parked == 0 && state_bytes(*b.eng) == s0, "   cancelled with parked caches, then a normal pass: state %s",
                      state_bytes(*b.eng) == s0 ? "identical" : "DIFFERS");
            }
        }

        // ---------------------------------------------------------------- I8 graded SSD reader
        printf("I8 graded SSD reader (IngestOptions::io_graded; available RAM given by debug_ram_avail_gb):\n");
        {
            const int n = variant ? 60 : 100;
            std::vector<int> ids = rand_ids(n + K_CONT, V, 8008);
            const int nv = std::max(4, n_exp / 3 / 4 * 4), nr = std::max(c.top_k + 2, n_exp / 3);
            const int lv[4][3] = {{16, 48, 4}, {16, 32, 4}, {8, 12, 4}, {4, 8, 2}};
            const double GiB = 1073741824.0, keep = 1.5;
            // one engine per run: ingest(n) with the options, then the continuation
            u64 retained = 0;
            bool shrink = false;
            auto run = [&](const IngestOptions& io, IngestStats* st, std::vector<std::vector<f32>>* cont, std::vector<u8>* state) {
                Rig t(dir, F32, true, nv, nr);
                const int slab0 = t.eng->slab_slots();
                Shrinking sh(*t.tp, c.n_experts, nv / 2);
                if (shrink) {                      // the VRAM residents are the experts used so far
                    std::vector<u32> used((size_t)t.tiers->n_managed(), 0);
                    for (int g = 0; g < t.tiers->n_managed(); g++) used[(size_t)g] = t.tiers->tier_of(g) == Tiers::VRAM ? 5 : 0;
                    t.tiers->add_counts(used.data(), 1, false);
                    t.eng->set_provider(&sh);
                }
                const int got = t.eng->ingest(ids.data(), n, io, st);
                retained = t.tiers->stats().retained;
                if (state) *state = state_bytes(*t.eng);
                *cont = t.steps(ids, got == n ? (size_t)n : 0, n);
                return got == n ? 1 : (got == 0 && t.eng->slab_slots() == slab0) ? 0 : -1;
            };
            std::vector<std::vector<f32>> c_ref, cc;
            std::vector<u8> s_ref, ss;
            size_t planned[4] = {};
            std::string detail;
            bool all = true;
            for (int l = 0; l < 4; l++) {          // every reader, fixed: the same state and continuation
                IngestOptions io;
                io.io_inflight = lv[l][0]; io.io_buffers = lv[l][1]; io.io_run_records = lv[l][2];
                IngestStats st;
                const int r = run(io, &st, l ? &cc : &c_ref, l ? &ss : &s_ref);
                planned[l] = st.host_planned;
                const bool ok = r == 1 && (l == 0 || (ss == s_ref && cc == c_ref)) && st.io_buffers == lv[l][1] && st.io_level == (l ? -1 : 0);
                all = all && ok;
                detail += strf(" %dx%dx%d %.3f MB%s;", lv[l][0], lv[l][1], lv[l][2], planned[l] / 1048576.0, ok ? "" : " [FAILED]");
            }
            const bool mono = planned[0] > planned[1] && planned[1] > planned[2] && planned[2] > planned[3];
            check(all && mono, "readers fixed by the caller: state bytes and continuation identical, host plan decreasing:%s", detail.c_str());
            detail.clear();
            all = true;
            for (int k = 0; k < 4; k++) {          // reads ahead of the routing: none, whole banks, RAM residents, RAM residents and SSD records
                IngestOptions io;
                io.ahead_share = k == 1 ? 0.0 : 9.0; io.ahead_first = k == 1 ? 1 : 1 << 30; io.ahead_ram = k >= 2 ? 1 : 0; io.ahead_hot = k == 3 ? 5 : 0;
                IngestStats st;
                const bool ok = run(io, &st, &cc, &ss) == 1 && ss == s_ref && cc == c_ref;
                all = all && ok;
                detail += strf(" %llu from RAM, %llu from the SSD%s;", (unsigned long long)st.rec_ram, (unsigned long long)st.rec_ssd, ok ? "" : " [FAILED]");
            }
            check(all, "reads ahead of the routing (none, whole banks, RAM residents, those and 5 SSD records): state bytes and continuation identical:%s", detail.c_str());
            detail.clear();
            all = true;
            u64 kept[3] = {};
            shrink = g_interleave = true;
            for (int k = 0; k < 3; k++) {          // experts dropped for the pass: left on the SSD, or kept in RAM as it reads them
                IngestOptions io;
                io.retain_tokens = k ? 1 : 0;
                io.segment = k == 2 ? 20 : 0;
                IngestStats st;
                const bool ok = run(io, &st, &cc, &ss) == 1 && ss == s_ref && cc == c_ref;
                kept[k] = retained;
                all = all && ok;
                detail += strf(" %llu kept%s;", (unsigned long long)kept[k], ok ? "" : " [FAILED]");
            }
            shrink = g_interleave = false;
            check(all && !kept[0] && kept[1] && kept[2], "dropped experts kept in RAM by the pass (off, on, on with several segments): state bytes and continuation identical:%s", detail.c_str());
            // graded: available RAM just above (+1 KB) / just below (-1 KB) what level l needs beside the keep
            detail.clear();
            all = true;
            for (int l = 0; l < 4; l++)
                for (int side : {1, -1}) {
                    IngestOptions io;
                    io.io_graded = true;
                    io.host_keep_ram_gb = keep;
                    io.debug_ram_avail_gb = keep + ((double)planned[l] + side * 1024.0) / GiB;
                    IngestStats st;
                    const int r = run(io, &st, &cc, &ss);
                    const int want = side > 0 ? l : l + 1;           // the level that must run (4 = refused)
                    bool ok;
                    if (want < 4) ok = r == 1 && st.io_level == want && ss == s_ref && cc == c_ref;
                    else ok = r == 0 && st.status == 0 && st.note.find("smallest") != std::string::npos && st.io_level == 3;
                    all = all && ok;
                    detail += strf(" level %d %s1 KB: %s;%s", l, side > 0 ? "+" : "-", r == 1 ? strf("ran level %d", st.io_level).c_str() : "refused",
                                   ok ? "" : " [FAILED]");
                }
            check(all, "graded selection at the thresholds (ran: state and continuation identical to the default reader; refused: slab back, steps):%s",
                  detail.c_str());
            {   // the fixed budget refuses where graded runs a smaller reader (the earlier behaviour)
                IngestOptions io;
                io.io_graded = false;
                io.host_keep_ram_gb = keep;
                io.debug_ram_avail_gb = keep + ((double)planned[1] + 1024.0) / GiB;
                IngestStats st;
                const int r = run(io, &st, &cc, nullptr);
                std::vector<std::vector<f32>> c_steps;
                {
                    Rig t(dir, F32, true, nv, nr);
                    c_steps = t.steps(ids, 0, n);
                }
                check(r == 0 && st.note.find("the slab was not touched") != std::string::npos && cc == c_steps,
                      "fixed budget with RAM for 16x32x4 only: refused before the slab shrink (%s), the prompt fed by steps: logits %s", st.note.c_str(),
                      cc == c_steps ? "identical to token steps" : "DIFFER");
            }
        }

        // ---------------------------------------------------------------- I9 heat weighting after the pass
        printf("I9 heat weighting after the pass (TierProviderOptions::heat_mode):\n");
        {
            const int n = variant ? 60 : 100;
            std::vector<int> ids = rand_ids(n + K_CONT, V, 9009);
            const int nv = std::max(4, n_exp / 3 / 4 * 4), nr = std::max(c.top_k + 2, n_exp / 3);
            const std::string snap = scratch + "\\s2_t_ingest_heat.txt";
            struct Res { std::vector<f32> heat; std::vector<std::vector<f32>> cont; std::vector<u64> total; bool snap = false; };
            auto run = [&](int mode, double alpha, bool by_steps, bool with_snap) {
                Rig t(dir, F32, true, nv, nr);
                TierProviderOptions o = t.tp->options();
                o.heat_mode = mode == 0 ? IngestHeat::legacy : mode == 1 ? IngestHeat::exact : IngestHeat::mix;
                o.heat_alpha = alpha;
                o.heat_snapshot = with_snap ? snap : "";
                t.tp->set_options(o);
                DeleteFileA(snap.c_str());
                Res r;
                // a short conversation first: the earlier heat that the prompt's weighting must decay
                t.steps(ids, (size_t)n, 1 << 30);
                t.eng->reset();
                if (by_steps) t.steps(std::vector<int>(ids.begin(), ids.begin() + n), 0, 1 << 30);
                else {
                    IngestOptions io;
                    IngestStats st;
                    if (t.eng->ingest(ids.data(), n, io, &st) != n) die("t_ingest: I9: ingest refused (%s)", st.note.c_str());
                }
                for (int g = 0; g < t.tiers->n_managed(); g++) { r.heat.push_back(t.tiers->heat_of(g)); r.total.push_back(t.tiers->total_of(g)); }
                r.snap = GetFileAttributesA(snap.c_str()) != INVALID_FILE_ATTRIBUTES;
                DeleteFileA(snap.c_str());
                r.cont = t.steps(ids, (size_t)n, n);
                return r;
            };
            const Res steps = run(0, 0, true, false), legacy = run(0, 0, false, false), exact = run(1, 0, false, true);
            const Res mix0 = run(2, 0.0, false, false), mix1 = run(2, 1.0, false, false), mix75 = run(2, 0.75, false, false);
            auto err = [&](const Res& a) {      // largest difference to the heat token steps leave, relative to the largest heat
                double e = 0, top = 0;
                for (size_t g = 0; g < a.heat.size(); g++) { e = std::max(e, (double)std::fabs(a.heat[g] - steps.heat[g])); top = std::max(top, (double)steps.heat[g]); }
                return e / std::max(top, 1e-30);
            };
            const double e_exact = err(exact), e_legacy = err(legacy);
            check(e_exact < 1e-5 && e_legacy > 100 * e_exact, "exact: the heat token steps leave, within %.1e of the largest (legacy: %.1e)", e_exact, e_legacy);
            const bool same_cont = legacy.cont == exact.cont && exact.cont == mix75.cont && mix0.cont == mix1.cont && legacy.cont == mix0.cont;
            const bool same_tot = legacy.total == exact.total && exact.total == mix75.total && legacy.total == steps.total;
            check(same_cont && same_tot, "continuation logits identical for legacy / exact / mix 0, 0.75, 1: %s; totals of uses identical (and to token steps): %s",
                  same_cont ? "yes" : "NO", same_tot ? "yes" : "NO");
            bool mass = true;
            const int E = c.n_experts;
            for (int o = 0; o < c.n_moe && mass; o++) {
                double a = 0, b = 0;
                for (int e = 0; e < E; e++) { a += mix1.heat[(size_t)o * E + e]; b += exact.heat[(size_t)o * E + e]; }
                mass = std::fabs(a - b) <= 1e-5 * b;
            }
            check(mix0.heat == exact.heat && mass && mix1.heat != exact.heat,
                  "mix with alpha 0 = exact bit for bit; alpha 1 keeps the total heat of every ordinal (%s) and differs from exact", mass ? "yes" : "NO");
            check(exact.snap && !legacy.snap, "heat snapshot written only when a file is given");
        }
    }
    printf("\n%d passed, %d failed\nALL: %s\n", g_pass, g_fail, g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
