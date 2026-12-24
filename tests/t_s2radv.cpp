// t_s2radv.cpp — adversarial tests of Engine::ingest (the layer-major pass wired into the engine) on the tiny
// synthetic checkpoints build\pf\tiny\ta (dense attention) and build\pf\tiny\tk (sparse from 8 cached tokens). Written by
// the review, sharing nothing with tests/t_ingest.cpp but the public interfaces. Well under 500 MB of VRAM / 1 GB of RAM. Inputs: & tests\make_inputs.ps1.
//
//   T1  TWINS, bit for bit. Engine A: DirectProvider, no slab (the pass reads every expert from the shards, default
//       options). Engine B: the real tier manager under churn (12 slab slots in chunks of 4, a RAM arena of top_k + 6
//       records, routing lookahead with speculative reads, 2 asynchronous promotions per token with the victim kept or
//       dropped, refill of free slots, half-life 6 tokens). Both get the same random script of operations: ingest(k) with
//       random segment / bank sets / reader geometry / worker threads on B, token steps, reset, a session saved, the
//       engine reused for another conversation, the session loaded back, a pass CANCELLED at a random poll (then both
//       restart). After every operation: pos, the state bytes of every core and the logits of every step must be
//       IDENTICAL. Every ingestion of B is entered with whatever the steps left outstanding (promotions, fills,
//       speculative reads: counted), and a probe that runs inside the pass (the cancel poll, before every block) checks
//       that the tier manager is quiescent, that no expert changed tier or slot since the first poll, that every slab
//       slot holds the checkpoint bytes of its expert and that every RAM resident converts back to them.
//       Bookkeeping after every ingestion: routed pairs added = k x n_moe x top_k, tables consistent, slab back to its
//       size, VRAM reserve held; at the end the conversations counted = the conversations fed.
//   T2  A CHAT OF SEVERAL TURNS against token steps (the independent reference), every cache mode, both orders: path P
//       ingests every turn by the pass (+ 1 step), path S feeds the same ids by steps; logits of the last prompt row and
//       of the forced continuation of every turn within the documented bounds, state compared numerically at the end
//       (GDP states, attention caches, lengths, position), tier totals / conversation counts / slab size equal. In the
//       middle both are saved; the sessions are loaded into fresh engines that continue the chat: P's reload is
//       bit-identical to P, S's reload to S. Turn boundaries are placed around the sparse threshold of tk (ingestions
//       that start below 8 cached tokens and end above, start at 7, 8, 9).
//   T3  negative controls: a changed prompt token, a wrong slab slot handed to the pass, the prompt's routing withheld
//       from the tier manager: each must be seen by the checks above.
//   T4  a VRAM hand-over forced by the cache growth of the ingestion itself (simulated pressure): the slab shrinks inside
//       Engine::ingest before the pass plans; the state equals the twin's.
//   T7  the --ingest-keep-gb option of nc (child processes of build\nc.exe on tk; skipped when nc.exe is not built,
//       --no-t7; --nc PATH runs another nc.exe): default 1.5 in the run report and the pass runs; 0.5 accepted;
//       0.4 and nan rejected at start; a value larger than the RAM refuses the pass (token steps) with the warning that names the remedy; nc help lists it.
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
#include "../src/gpu/expert.h"
#include "../src/gpu/gdp.h"
#include "../src/load/dense.h"
#include "../src/load/json.h"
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

struct Mode { bool kv8, iq8; const char* name; };
static const Mode kModes[3] = {{false, false, "fp32/fp32"}, {true, false, "fp8/fp32"}, {true, true, "fp8/fp8"}};

// ---------------------------------------------------------------------------------------------- sequence state
struct State {
    int pos = 0;
    std::vector<std::vector<f32>> gdp;        // per core: S | hist
    std::vector<int> att_len;
    std::vector<std::vector<u8>> att;         // per core and array: rows * stride bytes
    bool fp8 = false;
    bool operator==(const State& o) const { return pos == o.pos && gdp == o.gdp && att_len == o.att_len && att == o.att; }
};
static State state_of(const Engine& e) {
    gpu::sync();
    State s;
    s.pos = e.pos();
    for (gpu::GdpCore* g : e.gdp_cores()) {
        const gpu::GdpDims& d = gpu::gdp_dims(g);
        std::vector<f32> v = gpu::download_vec<f32>(gpu::gdp_S(g), (size_t)d.heads * d.dv * d.dk);
        std::vector<f32> h = gpu::download_vec<f32>(gpu::gdp_hist(g), (size_t)d.channels() * (d.conv - 1));
        v.insert(v.end(), h.begin(), h.end());
        s.gdp.push_back(std::move(v));
    }
    for (gpu::AttCore* a : e.attn_cores()) {
        const gpu::AttCacheLayout lay = gpu::attn_cache_layout(a);
        const int rows = gpu::attn_len(a);
        s.fp8 = lay.fp8;
        s.att_len.push_back(rows);
        std::vector<std::vector<u8>> arr((size_t)lay.n_arrays);
        void* dst[3] = {nullptr, nullptr, nullptr};
        for (int x = 0; x < lay.n_arrays; x++) { arr[(size_t)x].resize((size_t)rows * lay.stride[x] + 8); dst[x] = arr[(size_t)x].data(); }
        if (rows) gpu::attn_export(a, 0, rows, dst);
        for (auto& v : arr) { v.resize(v.size() - 8); s.att.push_back(std::move(v)); }
    }
    return s;
}
static double arr_err(const f32* a, const f32* b, size_t n) {
    double md = 0, mb = 0;
    for (size_t i = 0; i < n; i++) { md = std::max(md, std::fabs((double)a[i] - b[i])); mb = std::max(mb, std::fabs((double)b[i])); }
    return mb > 0 ? md / mb : md;
}
// numerical distance of two states: worst array-relative error of the GDP states and of the fp32 caches; for FP8 caches
// the share of differing bytes; lengths / position must be equal (else -1)
struct StateDiff { bool shape = true; double gdp = 0, att = 0, bytes = 0; };
static StateDiff state_diff(const State& a, const State& b) {
    StateDiff d;
    if (a.pos != b.pos || a.att_len != b.att_len || a.gdp.size() != b.gdp.size() || a.att.size() != b.att.size()) { d.shape = false; return d; }
    for (size_t i = 0; i < a.gdp.size(); i++) {
        if (a.gdp[i].size() != b.gdp[i].size()) { d.shape = false; return d; }
        d.gdp = std::max(d.gdp, arr_err(a.gdp[i].data(), b.gdp[i].data(), a.gdp[i].size()));
    }
    size_t nb = 0, nd = 0;
    for (size_t i = 0; i < a.att.size(); i++) {
        if (a.att[i].size() != b.att[i].size()) { d.shape = false; return d; }
        if (!a.fp8) d.att = std::max(d.att, arr_err((const f32*)a.att[i].data(), (const f32*)b.att[i].data(), a.att[i].size() / 4));
        else for (size_t k = 0; k < a.att[i].size(); k++) { nb++; nd += a.att[i][k] != b.att[i][k]; }
    }
    d.bytes = nb ? (double)nd / (double)nb : 0;
    return d;
}
static int argmax(const std::vector<f32>& v) { return (int)(std::max_element(v.begin(), v.end()) - v.begin()); }

// ---------------------------------------------------------------------------------------------- rigs
struct RigOpt {
    bool tiered = false;
    int vram = 12, ram_extra = 6, lookahead = 3, ctx = 512;
    bool keep = false;                     // promotions keep their victim in RAM (T_DEMOTING on the way)
    bool pressure = false;                 // T4: hand-over granularity of one chunk, no headroom
};
// the tier provider, noting the MoE blocks whose RAM residents the pass has released (ingest_consumed): from then on
// their slots may take experts that the shrinking slab dropped, although the tables change only at the end of the pass
struct Watched : TierProvider {
    using TierProvider::TierProvider;
    std::vector<u8> released;
    void ingest_begin() override { released.clear(); TierProvider::ingest_begin(); }
    void ingest_consumed(int mo) override {
        if ((size_t)mo >= released.size()) released.resize((size_t)mo + 1);
        released[(size_t)mo] = 1;
        TierProvider::ingest_consumed(mo);
    }
    bool is_released(int mo) const { return (size_t)mo < released.size() && released[(size_t)mo]; }
};
struct Rig {
    Checkpoint ck;
    std::unique_ptr<Engine> eng;
    std::unique_ptr<DirectProvider> dp;
    std::unique_ptr<CpuExperts> cpu;
    std::unique_ptr<Tiers> tiers;
    std::unique_ptr<Watched> tp;
    std::vector<std::vector<u8>> canon;    // checkpoint bytes of every managed expert (read by the test itself)
    size_t rec = 0;
    Rig(const std::string& dir, Mode m, const RigOpt& ro) : ck(Checkpoint::open(dir)) {
        const ModelConfig& c = ck.cfg;
        EngineOptions eo;
        eo.verbose = false;
        eo.ffn1 = getenv("NC_TEST_FFN1") != nullptr;     // the whole suite on the single-launch FFN (column-stored matrices)
        eo.max_ctx = ro.ctx;
        eo.kv_fp8 = m.kv8;
        eo.iq_fp8 = m.iq8;
        eo.kv_grow = true;
        eo.slab_chunk_slots = 4;
        eo.vram_slots = ro.tiered ? ro.vram : 0;
        eo.lookahead = ro.tiered ? ro.lookahead : 0;
        if (ro.pressure) { eo.vram_headroom = 0; eo.handover_bytes = 1; }
        eng.reset(new Engine(ck, eo));
        rec = expert_bytes(c);
        if (!ro.tiered) {
            dp.reset(new DirectProvider(ck, DirectOptions()));
            eng->set_provider(dp.get());
            return;
        }
        cpu.reset(new CpuExperts(c, 2));
        TierOptions to;
        to.ram_bytes = (size_t)(c.top_k + ro.ram_extra) * ((rec + 63) & ~(size_t)63);
        to.vram_slots = eng->slab_slots();
        to.verbose = false;
        to.half_life_tokens = 6;
        to.demote_keep = ro.keep;
        tiers.reset(new Tiers(ck, eng->slab(), *cpu, to));
        tiers->load_initial();
        TierProviderOptions po;
        po.rebalance_moves = 2;
        po.lookahead_off_loads = 0;
        po.lookahead_on_loads = 0;
        tp.reset(new Watched(*tiers, po));
        eng->set_provider(tp.get());
        TierProvider* t = tp.get();
        eng->set_vram_vacate([t](int keep) { return t->vacate_vram(keep); });
        eng->set_vram_grow([t](int n) { return t->grow_vram(n); });
        canon.resize((size_t)tiers->n_managed());
        for (int g = 0; g < tiers->n_managed(); g++) {
            const ExpertLoc& l = tiers->loc_of(g);
            canon[(size_t)g].resize(rec);
            ck.read_bytes(l.shard, l.offset, rec, canon[(size_t)g].data());
        }
    }
    ~Rig() { eng->set_provider(nullptr); }
    std::vector<std::vector<f32>> steps(const int* ids, int n, bool logits = true) {
        std::vector<std::vector<f32>> out;
        for (int i = 0; i < n; i++) {
            const f32* lg = eng->step(ids[i], logits);
            if (lg) out.emplace_back(lg, lg + ck.cfg.vocab);
        }
        return out;
    }
    u64 total() const { u64 s = 0; for (int g = 0; g < tiers->n_managed(); g++) s += tiers->total_of(g); return s; }
    u64 conv_sum() const { u64 s = 0; for (int g = 0; g < tiers->n_managed(); g++) s += tiers->conv_of(g); return s; }
};

static bool audit(const Tiers& T, const Engine& eng, std::string* why) {
    std::set<int> vs, rs;
    for (int g = 0; g < T.n_managed(); g++) {
        const Tiers::Tier t = T.tier_of(g);
        const int s = T.slot_of(g);
        if (t == Tiers::VRAM && (s < 0 || s >= T.n_vram_slots() || s >= eng.slab_slots() || !vs.insert(s).second)) { *why = strf("expert %d: VRAM slot %d", g, s); return false; }
        if (t == Tiers::RAM && (s < 0 || s >= T.n_ram_slots() || !rs.insert(s).second)) { *why = strf("expert %d: RAM slot %d", g, s); return false; }
        if (t == Tiers::SSD && s != -1) { *why = strf("expert %d: on the SSD with slot %d", g, s); return false; }
    }
    if (T.n_vram_slots() != eng.slab_slots()) { *why = strf("%d managed VRAM slots, slab of %d", T.n_vram_slots(), eng.slab_slots()); return false; }
    return true;
}

// The probe that runs INSIDE the pass (IngestOptions::cancel is polled before every block, on the engine thread).
struct Probe {
    Rig* r = nullptr;
    int polls = 0, cancel_at = -1;
    bool skip_released = false;                  // T4: RAM slots that the pass may already have given to dropped experts
    int bad_quiet = 0, bad_table = 0, bad_slab = 0, bad_ram = 0;
    u64 slab_checked = 0, ram_checked = 0;
    std::vector<std::pair<int, int>> first;      // (tier, slot) of every expert at the first poll
    std::vector<u8> buf;
    bool operator()() {
        polls++;
        Tiers& T = *r->tiers;
        if (!T.quiescent()) bad_quiet++;
        std::vector<std::pair<int, int>> now((size_t)T.n_managed());
        for (int g = 0; g < T.n_managed(); g++) now[(size_t)g] = {(int)T.tier_of(g), T.slot_of(g)};
        if (first.empty()) first = now;
        else if (now != first) bad_table++;
        buf.resize(r->rec);
        for (int g = 0; g < T.n_managed(); g++) {
            if (T.tier_of(g) == Tiers::VRAM) {
                gpu::download(buf.data(), gpu::slab_slot_ptr(r->eng->slab(), T.slot_of(g)), r->rec);
                slab_checked++;
                if (memcmp(buf.data(), r->canon[(size_t)g].data(), r->rec)) bad_slab++;
            } else if (T.ram_resident(g) && !(skip_released && r->tp->is_released(g / T.experts_per_ordinal()))) {
                T.ram_canonical(g, buf.data());
                ram_checked++;
                if (memcmp(buf.data(), r->canon[(size_t)g].data(), r->rec)) bad_ram++;
            }
        }
        return cancel_at >= 0 && polls >= cancel_at;
    }
    bool clean() const { return !bad_quiet && !bad_table && !bad_slab && !bad_ram; }
};

// a provider that forwards to the tier provider, with one deliberate fault (negative controls)
struct Faulty : ExpertProvider {
    TierProvider& t;
    int E, fault;                    // 1 = the slab slot of the NEXT expert for VRAM residents; 2 = the prompt's routing withheld
    Faulty(TierProvider& tp, int n_experts, int f) : t(tp), E(n_experts), fault(f) {}
    void begin(int o, const int* ids, const f32* w, int k, std::vector<int>& gs, std::vector<f32>& gw) override { t.begin(o, ids, w, k, gs, gw); }
    void finish(const f32* r, f32* z) override { t.finish(r, z); }
    bool has_cpu_work() const override { return t.has_cpu_work(); }
    void prefetch(int o, const int* ids, int n) override { t.prefetch(o, ids, n); }
    bool wants_prefetch() const override { return t.wants_prefetch(); }
    bool ranked() const override { return true; }
    void begin_ranked(int o, const int* ids, int k, std::vector<int>& gs, std::vector<int>& gr) override { t.begin_ranked(o, ids, k, gs, gr); }
    void finish_y(const f32* r, f32* y) override { t.finish_y(r, y); }
    void end_token() override { t.end_token(); }
    void sequence_reset() override { t.sequence_reset(); }
    void ingest_begin() override { t.ingest_begin(); }
    bool ingest_source() const override { return true; }
    int ingest_slot(int mo, int e) const override {
        const int s = t.ingest_slot(mo, e);
        if (fault != 1 || s < 0) return s;
        const int s2 = t.ingest_slot(mo, (e + 1) % E);
        return s2 >= 0 ? s2 : s;
    }
    bool ingest_host(int mo, int e) const override { return t.ingest_host(mo, e); }
    void ingest_host_fill(int mo, int e, u8* dst) const override { t.ingest_host_fill(mo, e, dst); }
    int ingest_recent_tokens() const override { return t.ingest_recent_tokens(); }
    void ingest_end(const u32* a, int na, const u32* b, int nb) override {
        if (fault == 2) t.ingest_end(nullptr, 0, nullptr, 0);
        else t.ingest_end(a, na, b, nb);
    }
};

static std::vector<int> rand_ids(int n, int vocab, u32 seed) {
    std::mt19937 g(seed);
    std::vector<int> v((size_t)n);
    for (int& x : v) x = (int)(g() % (u32)vocab);
    return v;
}

struct FakeFree { Engine* eng = nullptr; size_t slab0 = 0, kv0 = 0; double scale = 1; };
static size_t fake_free(void* u) {
    FakeFree* f = (FakeFree*)u;
    const double rel = (double)(f->slab0 - (f->eng->slab() ? gpu::slab_bytes(f->eng->slab()) : 0)) * f->scale;
    const double used = (double)f->eng->kv_bytes_committed() - (double)f->kv0;
    return rel > used ? (size_t)(rel - used) : 0;
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const char* root = getenv("NC_ROOT");
    if (!root) die("NC_ROOT not set (dot-source env.ps1)");
    const std::string g_root = root;
    const std::string scratch = argc >= 2 ? argv[1] : g_root + "\\build\\s2r";
    if (getenv("NC_TEST_FFN1") && !(argc >= 2 && !strcmp(argv[1], "--child-fit")))
        printf("NC_TEST_FFN1 is set: every engine of this run uses the single-launch FFN (EngineOptions::ffn1)\n");
    int n_seeds = 3;
    bool skip_t4 = false, only_t5 = false, skip_t5 = false, skip_t7 = false;
    std::string nc_arg;          // --nc <path>: the nc.exe T7 runs (default build\\nc.exe)
    // T5 child: an engine whose VRAM reserve leaves exactly (the pass's planned VRAM + slack) free; the ingestion must
    // either run or be refused (token steps), never die.   --child-fit <ckpt dir> <tokens> <slack KB> [<tier>]
    if (argc >= 5 && !strcmp(argv[1], "--child-fit")) {
        gpu::init();
        const std::string dir = argv[2];
        const int n = atoi(argv[3]);
        const long long slack = (long long)atoll(argv[4]) * 1024;
        const bool tier = argc >= 6 && atoi(argv[5]) != 0;
        std::vector<int> ids;
        size_t planned = 0;
        {   // what the pass plans for this prompt with this engine (reported even when it runs)
            RigOpt o;
            o.tiered = tier;
            Rig r(dir, kModes[0], o);
            ids = rand_ids(n, r.ck.cfg.vocab, 55);
            IngestOptions io;
            IngestStats st;
            if (r.eng->ingest(ids.data(), n, io, &st) != n) die("t_s2radv child: the probe ingestion was refused (%s)", st.note.c_str());
            planned = st.vram_needed - r.eng->options().vram_reserve;
        }
        gpu::sync();
        Checkpoint ck = Checkpoint::open(dir);
        EngineOptions eo;
        eo.verbose = false;
        eo.ffn1 = getenv("NC_TEST_FFN1") != nullptr;
        eo.max_ctx = 512;
        eo.kv_grow = true;
        eo.slab_chunk_slots = 4;
        eo.vram_slots = 0;
        size_t fr0 = gpu::mem_free();
        {   // the engine's own footprint
            Engine probe(ck, eo);
            gpu::sync();
            const size_t fr1 = gpu::mem_free();
            const size_t foot = fr0 > fr1 ? fr0 - fr1 : 0;
            fr0 = fr0 - foot;          // free once the engine exists
        }
        gpu::sync();
        const long long reserve = (long long)fr0 - (long long)planned - slack;
        if (reserve < 0) die("t_s2radv child: not enough free VRAM for the experiment");
        eo.vram_reserve = (size_t)reserve;
        eo.vram_headroom = 0;
        Engine eng(ck, eo);
        DirectProvider dp(ck, DirectOptions());
        eng.set_provider(&dp);
        IngestOptions io;
        IngestStats st;
        const int got = eng.ingest(ids.data(), n, io, &st);
        if (got != n) for (int i = 0; i < n; i++) eng.step(ids[(size_t)i], false);        // the caller's fallback
        gpu::sync();
        printf("    child: slack %+lld KB over the plan (%.1f MB planned): %s%s; smallest free VRAM during the pass - reserve = %+.0f KB\n", slack / 1024, planned / 1048576.0,
               got == n ? "INGESTED" : "refused -> token steps", got == n ? "" : (" (" + st.note + ")").c_str(),
               got == n ? ((double)st.vram_min_free - (double)reserve) / 1024.0 : 0.0);
        eng.set_provider(nullptr);
        return got == n ? 0 : 3;
    }
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--seeds") && i + 1 < argc) n_seeds = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--no-t4")) skip_t4 = true;
        else if (!strcmp(argv[i], "--only-t5")) only_t5 = true;
        else if (!strcmp(argv[i], "--no-t5")) skip_t5 = true;
        else if (!strcmp(argv[i], "--no-t7")) skip_t7 = true;
        else if (!strcmp(argv[i], "--nc") && i + 1 < argc) nc_arg = argv[++i];
    }
    gpu::init();
    // ---------------------------------------------------------------------------------------------- T5 plan vs allocation
    // The engine frees slab chunks until the PLANNED VRAM of the pass is free; what the pass then allocates must fit above
    // the reserve whatever is left over by the chunk granularity. Children with a reserve that leaves the plan + a slack
    // of -2 MB .. +300 MB: each must ingest or refuse (exit 0 / 3), none may die inside the pass.
    if (!skip_t5) {
        printf("T5 the pass's plan against what it allocates (children; a fatal error inside the pass is a failure):\n");
        char exe[MAX_PATH];
        GetModuleFileNameA(nullptr, exe, MAX_PATH);
        const std::string dir = g_root + "\\build\\pf\\tiny\\tk";
        const int slacks[] = {-2048, 0, 64, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 120000, 140000, 307200};
        int died = 0, ingested = 0, refused = 0;
        std::string died_at;
        for (int s : slacks) {
            const std::string cmd = strf("\"\"%s\" --child-fit \"%s\" 300 %d 0\"", exe, dir.c_str(), s);
            const int rc = system(cmd.c_str());
            if (rc == 0) ingested++;
            else if (rc == 3) refused++;
            else { died++; died_at += strf(" %+d KB (exit %d)", s, rc); }
        }
        check(died == 0 && ingested > 0 && refused > 0, "%d children: %d ingested, %d refused cleanly (token steps), %d DIED%s%s", (int)(sizeof slacks / sizeof slacks[0]), ingested, refused, died,
              died ? " at slack" : "", died_at.c_str());
    }
    if (only_t5) {
        printf("\n%d passed, %d failed\nALL: %s\n", g_pass, g_fail, g_fail ? "FAIL" : "PASS");
        return g_fail ? 1 : 0;
    }

    for (int variant = 0; variant < 2; variant++) {
        const std::string dir = g_root + (variant ? "\\build\\pf\\tiny\\tk" : "\\build\\pf\\tiny\\ta");
        Checkpoint ck0 = Checkpoint::open(dir);
        const ModelConfig& c = ck0.cfg;
        const int V = c.vocab;
        const u64 ident = session_identity(ck0);
        const u64 pairs_per_token = (u64)c.n_moe * (u64)c.top_k;
        printf("\n==== %s (%s attention, idx_topk %d; %d blocks, %d MoE ordinals x %d experts, top_k %d)\n", dir.c_str(), variant ? "sparse" : "dense", c.idx_topk,
               c.n_blocks, c.n_moe, c.n_experts, c.top_k);

        // ------------------------------------------------------------------------------------------ T1 twins
        printf("T1 twins (DirectProvider, every expert from the shards  vs  the tier manager under churn), bit for bit:\n");
        for (const Mode& md : kModes) {
            for (int order = 0; order < 2; order++) {
                int ops = 0, n_ing = 0, n_busy = 0, n_cancel = 0, n_sess = 0, n_reset = 0, bad_state = 0, bad_logits = 0, bad_pairs = 0, bad_audit = 0, bad_slab = 0, bad_reserve = 0,
                    bad_conv = 0, bad_cancel = 0, probe_bad = 0, tok_ing = 0, tok_step = 0, src_v = 0, src_r = 0, src_s = 0;
                u64 polls = 0, slab_checked = 0, ram_checked = 0;
                std::string first_bad;
                auto bad = [&](int& counter, const std::string& what) { counter++; if (first_bad.empty()) first_bad = what; };
                for (int seed = 0; seed < n_seeds; seed++) {
                    std::mt19937 rng(1000u * (u32)variant + 100u * (u32)(&md - kModes) + 10u * (u32)order + (u32)seed + 7u);
                    auto rnd = [&](int lo, int hi) { return lo + (int)(rng() % (u32)(hi - lo + 1)); };
                    RigOpt oa, ob;
                    ob.tiered = true;
                    ob.keep = seed & 1;
                    Rig A(dir, md, oa), B(dir, md, ob);
                    const int slab0 = B.eng->slab_slots();
                    std::vector<int> ids = rand_ids(500, V, 31u * (u32)seed + (u32)variant + 5u);
                    int p = 0;
                    bool conv_open = false, last_steps = false;
                    u64 conv_expect = B.tiers->conversations();
                    auto fed = [&] { if (!conv_open) { conv_open = true; conv_expect++; } };
                    const std::string path = scratch + "\\s2r_t_adv_session.bin";
                    for (int op = 0; op < 16; op++) {
                        ops++;
                        const int room = 470 - p;
                        int what = rnd(0, 99);
                        if (last_steps && what >= 45 && what < 75) what = 10;       // most ingestions follow token steps (async work outstanding)
                        if (room < 20) what = 95;                                   // reset
                        last_steps = false;
                        const std::string tag = strf("%s %s seed %d op %d pos %d", md.name, order ? "mv" : "seq", seed, op, p);
                        if (what < 45 || (what >= 85 && what < 93)) {                // ---- ingest (the second range: a cancelled one)
                            const bool cancel = what >= 85;
                            int k = op == 0 ? rnd(1, 12) : rnd(1, std::min(70, room));
                            IngestOptions ia, ib;
                            ia.gemm_order = ib.gemm_order = order;
                            const int segs[5] = {0, 0, 1, 4, 9};
                            ib.segment = segs[rnd(0, 4)];
                            ib.bank_sets = rnd(1, 2);
                            const int geo[3][3] = {{8, 24, 8}, {1, 2, 1}, {2, 3, 2}};
                            const int gi = rnd(0, 2);
                            ib.io_inflight = geo[gi][0]; ib.io_buffers = geo[gi][1]; ib.io_run_records = geo[gi][2];
                            ib.host_threads = rnd(1, 4);
                            Probe pr;
                            pr.r = &B;
                            if (cancel) pr.cancel_at = rnd(1, 2 * c.n_blocks);
                            ib.cancel = [&pr] { return pr(); };
                            n_busy += B.tiers->promote_outstanding() > 0 || B.tiers->prefetch_outstanding() > 0;
                            const u64 tot0 = B.total();
                            IngestStats sb, sa;
                            const int gb = B.eng->ingest(ids.data() + p, k, ib, &sb);
                            polls += (u64)pr.polls; slab_checked += pr.slab_checked; ram_checked += pr.ram_checked;
                            if (!pr.clean()) bad(probe_bad, tag + strf(": probe: %d not quiescent, %d table changes, %d slab slots, %d RAM records wrong", pr.bad_quiet, pr.bad_table, pr.bad_slab, pr.bad_ram));
                            std::string why;
                            if (!audit(*B.tiers, *B.eng, &why)) bad(bad_audit, tag + ": " + why);
                            if (B.eng->slab_slots() != slab0) bad(bad_slab, tag + strf(": slab %d slots after the pass, %d before", B.eng->slab_slots(), slab0));
                            if (gb == -1) {
                                n_cancel++;
                                bool empty = B.eng->pos() == 0 && B.total() == tot0;
                                for (gpu::AttCore* a : B.eng->attn_cores()) empty = empty && gpu::attn_len(a) == 0;
                                if (!empty || sb.status != -1) bad(bad_cancel, tag + ": cancelled pass left a state or counts");
                                A.eng->reset();
                                p = 0;
                                conv_open = false;
                            } else {
                                if (gb != k) { bad(bad_state, tag + strf(": ingest returned %d (%s)", gb, sb.note.c_str())); break; }
                                n_ing++;
                                tok_ing += k;
                                src_v += (int)sb.rec_vram; src_r += (int)sb.rec_ram; src_s += (int)sb.rec_ssd;
                                fed();
                                if (B.total() - tot0 != (u64)k * pairs_per_token) bad(bad_pairs, tag + strf(": %llu pairs added, %llu expected", (unsigned long long)(B.total() - tot0), (unsigned long long)k * pairs_per_token));
                                if (sb.vram_min_free < B.eng->options().vram_reserve) bad(bad_reserve, tag + ": VRAM reserve not held");
                                if (A.eng->ingest(ids.data() + p, k, ia, &sa) != k) die("t_s2radv: twin A: ingest refused (%s)", sa.note.c_str());
                                p += k;
                            }
                        } else if (what < 80) {                                     // ---- token steps
                            const int k = rnd(1, std::min(10, room));
                            auto la = A.steps(ids.data() + p, k), lb = B.steps(ids.data() + p, k);
                            if (la != lb) bad(bad_logits, tag + ": logits of the steps differ");
                            p += k;
                            tok_step += k;
                            fed();
                            last_steps = true;
                        } else if (what < 85) {                                     // ---- session: save B, reuse it, load it back
                            if (p == 0) continue;
                            n_sess++;
                            SessionMeta meta;
                            meta.pos = p;
                            meta.tokens.assign(ids.begin(), ids.begin() + p);
                            std::string err;
                            if (!session_save(path, ident, meta, B.eng->gdp_cores(), B.eng->attn_cores(), &err)) die("t_s2radv: session_save: %s", err.c_str());
                            B.eng->reset();
                            conv_open = false;
                            std::vector<int> other = rand_ids(3, V, 999u + (u32)op);
                            B.steps(other.data(), 3, false);                        // another conversation in between
                            fed();
                            SessionMeta got;
                            if (!session_load(path, ident, B.eng->gdp_cores(), B.eng->attn_cores(), &got, &err)) die("t_s2radv: session_load: %s", err.c_str());
                            B.eng->restore_pos(got.pos);
                            B.eng->regrow_slab();
                            conv_open = false;
                            DeleteFileA(path.c_str());
                        } else {                                                    // ---- reset
                            n_reset++;
                            A.eng->reset();
                            B.eng->reset();
                            p = 0;
                            conv_open = false;
                        }
                        if (A.eng->pos() != p || B.eng->pos() != p) bad(bad_state, tag + strf(": pos %d / %d, expected %d", A.eng->pos(), B.eng->pos(), p));
                        else if (!(state_of(*A.eng) == state_of(*B.eng))) bad(bad_state, tag + ": state bytes differ after the operation");
                    }
                    if (B.tiers->conversations() != conv_expect) bad(bad_conv, strf("%s seed %d: %llu conversations counted, %llu fed", md.name, seed, (unsigned long long)B.tiers->conversations(), (unsigned long long)conv_expect));
                }
                const bool ok = !bad_state && !bad_logits && !bad_pairs && !bad_audit && !bad_slab && !bad_reserve && !bad_conv && !bad_cancel && !probe_bad && n_ing > 0;
                check(ok, "%s caches, %s: %d operations (%d ingestions = %d tokens, %d of them entered with promotions / fills / speculative reads outstanding; %d tokens by steps; "
                          "%d resets, %d sessions, %d cancelled passes); experts %d in place, %d from RAM, %d from the SSD; probe: %llu polls, %llu slab slots and %llu RAM records "
                          "compared with the checkpoint; state %d, logits %d, pairs %d, audit %d, slab %d, reserve %d, conversations %d, cancel %d, probe %d bad%s%s",
                      md.name, order ? "mv" : "seq", ops, n_ing, tok_ing, n_busy, tok_step, n_reset, n_sess, n_cancel, src_v, src_r, src_s, (unsigned long long)polls,
                      (unsigned long long)slab_checked, (unsigned long long)ram_checked, bad_state, bad_logits, bad_pairs, bad_audit, bad_slab, bad_reserve, bad_conv, bad_cancel,
                      probe_bad, first_bad.empty() ? "" : " — first: ", first_bad.c_str());
            }
        }

        // ------------------------------------------------------------------------------------------ T2 chat vs steps
        printf("T2 a chat of several turns, every turn through the pass, against the same chat on token steps (saved and reloaded in the middle):\n");
        for (const Mode& md : kModes) {
            for (int order = 0; order < 2; order++) {
                const bool fp32 = !md.kv8 && !md.iq8;
                double worst = 0, w_gdp = 0, w_att = 0, w_bytes = 0;
                int flips = 0, rows = 0, bad_reload = 0, bad_shape = 0, bad_tot = 0, exp_diff = 0, bad_conv = 0, bad_slab = 0, n_chat = 0, n_pass_calls = 0, cross = 0;
                std::string where;
                for (int seed = 0; seed < n_seeds + 1; seed++) {
                    std::mt19937 rng(5000u + 100u * (u32)(&md - kModes) + 10u * (u32)order + (u32)seed);
                    auto rnd = [&](int lo, int hi) { return lo + (int)(rng() % (u32)(hi - lo + 1)); };
                    RigOpt ot;
                    ot.tiered = true;
                    n_chat++;
                    // turns: (prompt tokens, forced continuation tokens); the first turns sit around the sparse threshold
                    std::vector<std::pair<int, int>> turns;
                    const int first_len[4] = {5, 6, 7, 3};
                    turns.push_back({first_len[seed % 4], 2});
                    turns.push_back({rnd(2, 6), 1});
                    for (int t = 0; t < 4; t++) turns.push_back({rnd(3, 70), rnd(2, 8)});
                    int total = 0;
                    for (auto& t : turns) total += t.first + t.second;
                    std::vector<int> ids = rand_ids(total, V, 77u + (u32)seed * 13u + (u32)variant);
                    std::unique_ptr<Rig> P(new Rig(dir, md, ot)), S(new Rig(dir, md, ot)), Q, S2;
                    const int mid = 2;                                      // sessions saved after this turn
                    int p = 0;
                    for (size_t t = 0; t < turns.size(); t++) {
                        const int L = turns[t].first, G = turns[t].second;
                        std::vector<std::vector<f32>> lp, ls, lq, ls2;
                        auto turn_pass = [&](Rig& r, std::vector<std::vector<f32>>& out) {
                            if (L >= 2) {
                                IngestOptions io;
                                io.gemm_order = order;
                                IngestStats st;
                                if (r.eng->ingest(ids.data() + p, L - 1, io, &st) != L - 1) die("t_s2radv: T2: ingest refused (%s)", st.note.c_str());
                                out = r.steps(ids.data() + p + L - 1, 1 + G);
                            } else out = r.steps(ids.data() + p, L + G);
                        };
                        auto turn_steps = [&](Rig& r, std::vector<std::vector<f32>>& out) {
                            r.steps(ids.data() + p, L - 1, false);
                            out = r.steps(ids.data() + p + L - 1, 1 + G);
                        };
                        if (L >= 2) { n_pass_calls++; cross += c.idx_topk < 2048 && p < c.idx_topk && p + L - 1 > c.idx_topk; }
                        turn_pass(*P, lp);
                        turn_steps(*S, ls);
                        if (Q) { turn_pass(*Q, lq); if (lq != lp) bad_reload++; }
                        if (S2) { turn_steps(*S2, ls2); if (ls2 != ls) bad_reload++; }
                        for (size_t i = 0; i < lp.size() && i < ls.size(); i++) {
                            const double e = arr_err(lp[i].data(), ls[i].data(), (size_t)V);
                            if (e > worst) { worst = e; where = strf("chat %d turn %zu row %zu", seed, t, i); }
                            flips += argmax(lp[i]) != argmax(ls[i]);
                            rows++;
                        }
                        p += L + G;
                        if ((int)t == mid) {
                            auto reload = [&](Rig& from, std::unique_ptr<Rig>& to, const char* name) {
                                const std::string path = scratch + "\\s2r_t_adv_" + name + ".bin";
                                SessionMeta meta, got;
                                meta.pos = p;
                                meta.tokens.assign(ids.begin(), ids.begin() + p);
                                std::string err;
                                if (!session_save(path, ident, meta, from.eng->gdp_cores(), from.eng->attn_cores(), &err)) die("t_s2radv: session_save: %s", err.c_str());
                                to.reset(new Rig(dir, md, ot));
                                if (!session_load(path, ident, to->eng->gdp_cores(), to->eng->attn_cores(), &got, &err)) die("t_s2radv: session_load: %s", err.c_str());
                                to->eng->restore_pos(got.pos);
                                DeleteFileA(path.c_str());
                                if (!(state_of(*from.eng) == state_of(*to->eng))) bad_reload++;
                            };
                            reload(*P, Q, "p");
                            reload(*S, S2, "s");
                        }
                    }
                    const State sp = state_of(*P->eng), ss = state_of(*S->eng);
                    if (!(sp == state_of(*Q->eng)) || !(ss == state_of(*S2->eng))) bad_reload++;
                    const StateDiff d = state_diff(sp, ss);
                    if (!d.shape || sp.pos != p) bad_shape++;
                    w_gdp = std::max(w_gdp, d.gdp); w_att = std::max(w_att, d.att); w_bytes = std::max(w_bytes, d.bytes);
                    if (P->total() != S->total() || P->total() != (u64)p * pairs_per_token) bad_tot++;
                    for (int g = 0; g < P->tiers->n_managed(); g++) exp_diff += P->tiers->total_of(g) != S->tiers->total_of(g);
                    if (P->tiers->conversations() != S->tiers->conversations() || P->tiers->conversations() != 1 || (exp_diff == 0 && P->conv_sum() != S->conv_sum())) bad_conv++;
                    if (P->eng->slab_slots() != S->eng->slab_slots()) bad_slab++;
                }
                const double b_log = fp32 ? 1e-4 : 1e-2, b_state = fp32 ? 1e-4 : 1e-2;
                const bool ok = rows > 0 && worst <= b_log && (!fp32 || flips == 0) && !bad_reload && !bad_shape && !bad_tot && !bad_conv && !bad_slab && w_gdp <= b_state &&
                                (fp32 ? w_att <= b_state : w_bytes <= 0.02);
                check(ok, "%s caches, %s: %d chats, %d turns through the pass (%d cross the sparse threshold), %d logit rows: worst array error %.2e (%s; bound %.0e), argmax differs on "
                          "%d; final state vs steps: GDP %.2e, %s %.2e; reloads not bit-identical %d; shape / position %d, pair totals %d, experts with another count %d, "
                          "conversations %d, slab %d bad",
                      md.name, order ? "mv" : "seq", n_chat, n_pass_calls, cross, rows, worst, where.c_str(), b_log, flips, w_gdp, fp32 ? "caches" : "cache bytes differing",
                      fp32 ? w_att : w_bytes, bad_reload, bad_shape, bad_tot, exp_diff, bad_conv, bad_slab);
            }
        }

        // ------------------------------------------------------------------------------------------ T3 negative controls
        printf("T3 negative controls:\n");
        {
            const int n = 60, G = 6;
            std::vector<int> ids = rand_ids(n + G, V, 4242u + (u32)variant);
            RigOpt ot;
            ot.tiered = true;
            IngestOptions io;
            IngestStats st;
            Rig ref(dir, kModes[0], RigOpt());
            ref.eng->ingest(ids.data(), n, io, &st);
            const State s_ref = state_of(*ref.eng);
            Rig sref(dir, kModes[0], ot);
            sref.steps(ids.data(), n - 1, false);
            auto l_steps = sref.steps(ids.data() + n - 1, 1 + G);
            {   // a changed prompt token: T2's bounds must be exceeded by far
                std::vector<int> badids = ids;
                badids[20] = (badids[20] + 1) % V;
                Rig r(dir, kModes[0], ot);
                r.eng->ingest(badids.data(), n - 1, io, &st);
                auto l = r.steps(ids.data() + n - 1, 1 + G);
                double worst = 0;
                for (size_t i = 0; i < l.size(); i++) worst = std::max(worst, arr_err(l[i].data(), l_steps[i].data(), (size_t)V));
                const StateDiff d = state_diff(state_of(*r.eng), state_of(*sref.eng));
                check(worst > 1e-3 && (d.gdp > 1e-3 || d.att > 1e-3), "prompt token 20 changed in the ingested prompt: logits error %.2e, GDP state %.2e, caches %.2e (bounds of T2: 1e-4)", worst,
                      d.gdp, d.att);
            }
            {   // the twin test must see a wrong slab slot
                Rig r(dir, kModes[0], ot);
                Faulty f(*r.tp, c.n_experts, 1);
                r.eng->set_provider(&f);
                r.eng->ingest(ids.data(), n, io, &st);
                r.eng->set_provider(r.tp.get());
                const bool differs = !(state_of(*r.eng) == s_ref);
                check(differs && st.rec_vram > 0, "slab residents read in place from the NEXT expert's slot (%llu in place): state %s the twin's", (unsigned long long)st.rec_vram,
                      differs ? "differs from" : "EQUALS");
                Rig r2(dir, kModes[0], ot);
                r2.eng->ingest(ids.data(), n, io, &st);
                check(state_of(*r2.eng) == s_ref, "the same rig without the fault: state identical to the twin's");
            }
            {   // the pair count must see a withheld routing
                Rig r(dir, kModes[0], ot);
                Faulty f(*r.tp, c.n_experts, 2);
                r.eng->set_provider(&f);
                const u64 t0 = r.total();
                r.eng->ingest(ids.data(), n, io, &st);
                r.eng->set_provider(r.tp.get());
                check(r.total() - t0 != (u64)n * pairs_per_token, "the prompt's routing withheld from the tier manager: %llu pairs added instead of %llu", (unsigned long long)(r.total() - t0),
                      (unsigned long long)n * pairs_per_token);
            }
        }

        // ------------------------------------------------------------------------------------------ T6 refusals leave everything as it was
        printf("T6 an ingestion refused for host memory (limit raised) or for VRAM (margin raised): nothing moves:\n");
        for (int which = 0; which < 2; which++) {
            const int n = 50, G = 5;
            std::vector<int> ids = rand_ids(n + G, V, 6100u + (u32)variant);
            RigOpt ot;
            ot.tiered = true;
            Rig ref(dir, kModes[0], ot), r(dir, kModes[0], ot);
            ref.steps(ids.data(), 8, false);
            r.steps(ids.data(), 8, false);
            const State s0 = state_of(*r.eng);
            const Tiers::Stats t0 = r.tiers->stats();
            const int slab0 = r.eng->slab_slots(), h0 = r.eng->kv_stats().handovers;
            const u64 tot0 = r.total();
            IngestOptions io;
            if (which == 0) io.host_keep_ram_gb = 1e6; else io.vram_margin = (size_t)1 << 40;
            IngestStats st;
            const int got = r.eng->ingest(ids.data() + 8, n - 8, io, &st);
            const Tiers::Stats t1 = r.tiers->stats();
            std::string why;
            const bool untouched = got == 0 && st.status == 0 && state_of(*r.eng) == s0 && r.eng->slab_slots() == slab0 && r.total() == tot0 && audit(*r.tiers, *r.eng, &why) &&
                                   (which == 1 || (t1.vac_calls == t0.vac_calls && r.eng->kv_stats().handovers == h0));
            auto la = ref.steps(ids.data() + 8, n - 8 + G), lb = r.steps(ids.data() + 8, n - 8 + G);
            check(untouched && la == lb, "%s: returned %d (%s); state, slab (%d slots), totals%s untouched: %s; the tokens fed by steps afterwards give the twin's logits: %s",
                  which == 0 ? "host memory" : "VRAM margin", got, st.note.c_str(), r.eng->slab_slots(), which == 0 ? ", no vacate call" : "", untouched ? "yes" : "NO", la == lb ? "yes" : "NO");
        }

        // ------------------------------------------------------------------------------------------ T4 hand-over inside ingest
        if (variant == 1 && !skip_t4) {
            printf("T4 a VRAM hand-over forced by the cache growth of the ingestion (simulated pressure):\n");
            const int n0 = 40, n = 18000, G = 6;
            std::vector<int> ids = rand_ids(n0 + n + G, V, 9001);
            RigOpt oa, ob;
            oa.ctx = ob.ctx = 32768;
            ob.tiered = true;
            ob.vram = 24;
            ob.pressure = true;
            Rig A(dir, kModes[0], oa), B(dir, kModes[0], ob);
            A.steps(ids.data(), n0, false);
            B.steps(ids.data(), n0, false);
            IngestOptions io;
            IngestStats sa, sb;
            Timer t;
            if (A.eng->ingest(ids.data() + n0, n, io, &sa) != n) die("t_s2radv: T4: twin A refused (%s)", sa.note.c_str());
            const double sec_a = t.sec();
            FakeFree ff;
            ff.eng = B.eng.get();
            ff.slab0 = gpu::slab_bytes(B.eng->slab());
            ff.kv0 = B.eng->kv_bytes_committed();
            ff.scale = 2.5 * 2097152.0 / ((double)ff.slab0 / 6.0);         // one chunk of 4 slots pays for 2.5 growth steps
            const int h0 = B.eng->kv_stats().handovers;
            Probe pr;
            pr.r = &B;
            pr.skip_released = true;
            io.cancel = [&pr] { return pr(); };
            gpu::attn_dbg_set_mem_free(fake_free, &ff);
            const int gb = B.eng->ingest(ids.data() + n0, n, io, &sb);
            gpu::attn_dbg_set_mem_free(nullptr, nullptr);
            const int hand = B.eng->kv_stats().handovers - h0;
            std::string why;
            const bool tab = audit(*B.tiers, *B.eng, &why);
            const bool same = gb == n && state_of(*A.eng) == state_of(*B.eng);
            auto la = A.steps(ids.data() + n0 + n, G), lb = B.steps(ids.data() + n0 + n, G);
            B.tiers->promote_drain();
            B.tiers->prefetch_wait();
            Probe after;                                               // every slot, the kept experts included
            after.r = &B;
            after();
            check(after.clean() && after.ram_checked > 0, "after the pass and %d steps: %llu slab slots and %llu RAM records, wrong: %d and %d", G,
                  (unsigned long long)after.slab_checked, (unsigned long long)after.ram_checked, after.bad_slab, after.bad_ram);
            check(gb == n && hand >= 1 && sb.slab_during < sb.slab_before && same && la == lb && tab && pr.clean() && pr.slab_checked > 0,
                  "%d tokens ingested at position %d: %d hand-over(s) inside ingest (slab %d -> %d -> %d slots), probe %d polls (%d not quiescent, %d table changes, %d slots and %d RAM records wrong); state and %d continuation rows %s the "
                  "twin's; tables %s (twin %.1f s, %.0f tokens/s)", n, n0, hand, sb.slab_before, sb.slab_during, sb.slab_after, pr.polls, pr.bad_quiet, pr.bad_table, pr.bad_slab, pr.bad_ram, G,
                  same && la == lb ? "identical to" : "DIFFER from", tab ? "consistent" : why.c_str(), sec_a, n / std::max(1e-9, sec_a));
        }
    }
    gpu::sync();

    // ---------------------------------------------------------------------------------------------- T7 --ingest-keep-gb
    const std::string nc_exe = nc_arg.empty() ? g_root + "\\build\\nc.exe" : nc_arg;
    if (skip_t7) {
        printf("T7 skipped (--no-t7)\n");
    } else if (GetFileAttributesA(nc_exe.c_str()) == INVALID_FILE_ATTRIBUTES) {
        printf("T7 skipped: build\\nc.exe is not built (& .\\build.ps1 nc)\n");
    } else {
        printf("T7 the --ingest-keep-gb option of nc (child processes of build\\nc.exe on tk, 200-token prompt):\n");
        check(IngestOptions().host_keep_ram_gb == 1.5, "IngestOptions::host_keep_ram_gb defaults to 1.5 (%.2f)", IngestOptions().host_keep_ram_gb);
        const std::string dir = g_root + "\\build\\pf\\tiny\\tk";
        const std::vector<int> ids = rand_ids(200, Checkpoint::open(dir).cfg.vocab, 7007);
        std::string ids_arg;
        for (size_t i = 0; i < ids.size(); i++) ids_arg += (i ? "," : "") + std::to_string(ids[i]);
        const std::string json = scratch + "\\t7.run.json", log = scratch + "\\t7.log", usage = scratch + "\\t7.usage.bin";
        struct Out { int rc; std::string log; bool report; double keep; std::string result, note; };
        auto run = [&](const std::string& extra) {
            DeleteFileA(json.c_str());
            DeleteFileA(usage.c_str());
            const std::string cmd = strf("\"\"%s\" bench --ckpt \"%s\" --ids %s --tokens 2 --json \"%s\" --usage \"%s\" --expfile off --topics off --route-map off --gpu-experts 8 --quiet %s > \"%s\" 2>&1\"",
                                         nc_exe.c_str(), dir.c_str(), ids_arg.c_str(), json.c_str(), usage.c_str(), extra.c_str(), log.c_str());
            Out o{system(cmd.c_str()), "", false, NAN, "", ""};
            if (FILE* f = fopen(log.c_str(), "rb")) { char b[4096]; size_t k; while ((k = fread(b, 1, sizeof b, f)) > 0) o.log.append(b, k); fclose(f); }
            if (o.rc == 0 && GetFileAttributesA(json.c_str()) != INVALID_FILE_ATTRIBUTES) {
                const Json j = Json::parse_file(json);
                o.report = true;
                o.keep = j.at("config").at("ingest_keep_gb").as_double();
                o.result = j.at("ingest").at("result").as_string();
                o.note = j.at("ingest").at("note").as_string();
            }
            return o;
        };
        {
            const Out o = run("");
            check(o.rc == 0 && o.report && o.keep == 1.5 && o.result == "pass" && o.log.find("warning:") == std::string::npos,
                  "default: exit %d, run report config.ingest_keep_gb = %.2f, ingest.result \"%s\", no warning", o.rc, o.keep, o.result.c_str());
        }
        {
            const Out o = run("--ingest-keep-gb 0.5");
            check(o.rc == 0 && o.report && o.keep == 0.5 && o.result == "pass", "--ingest-keep-gb 0.5 accepted: exit %d, ingest_keep_gb = %.2f, ingest.result \"%s\"", o.rc, o.keep,
                  o.result.c_str());
        }
        for (const char* bad : {"0.4", "nan", "-1"}) {
            const Out o = run(std::string("--ingest-keep-gb ") + bad);
            check(o.rc != 0 && !o.report && o.log.find("--ingest-keep-gb must be") != std::string::npos, "--ingest-keep-gb %s rejected at start: exit %d, message: %s", bad, o.rc,
                  o.log.substr(o.log.find("fatal") == std::string::npos ? 0 : o.log.find("fatal"), 120).c_str());
        }
        {
            const Out o = run("--ingest-keep-gb 1000000");
            const size_t w = o.log.find("warning:");
            check(o.rc == 0 && o.report && o.keep == 1e6 && o.result == "not_run" && o.note.rfind("host memory", 0) == 0 && w != std::string::npos &&
                      o.log.find("--ingest-keep-gb", w) != std::string::npos && o.log.find("--ram-gb", w) != std::string::npos,
                  "--ingest-keep-gb 1000000: exit %d, ingest.result \"%s\" (%s); warning with the remedy: %s", o.rc, o.result.c_str(), o.note.c_str(),
                  w == std::string::npos ? "NONE" : o.log.substr(w, o.log.find('\n', w) - w).c_str());
        }
        {
            const std::string hl = scratch + "\\t7.help.txt";
            const int rc = system(strf("\"\"%s\" help > \"%s\" 2>&1\"", nc_exe.c_str(), hl.c_str()).c_str());
            std::string txt;
            if (FILE* f = fopen(hl.c_str(), "rb")) { char b[4096]; size_t k; while ((k = fread(b, 1, sizeof b, f)) > 0) txt.append(b, k); fclose(f); }
            check(rc == 0 && txt.find("--ingest-keep-gb X") != std::string::npos, "nc help lists --ingest-keep-gb (exit %d)", rc);
        }
        DeleteFileA(json.c_str());
        DeleteFileA(usage.c_str());
    }
    printf("\n%d passed, %d failed\nALL: %s\n", g_pass, g_fail, g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
