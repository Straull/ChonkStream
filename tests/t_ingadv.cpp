// t_ingadv.cpp — adversarial tests of the heat weighting after an ingestion pass (TierProviderOptions::heat_mode) and of
// the graded SSD reader of the pass (IngestOptions::io_graded), on the tiny synthetic checkpoints of t_prefill
// (build\pf\tiny\ta, tk). It shares nothing with t_ingest but the public interfaces, and takes the heat from a closed form
// evaluated here in double precision on the routing that the route hook reports, not from token steps.
// Well under 500 MB of VRAM and 1 GB of RAM.
//
//   H1  exact: heat_of(g) after the pass = prior(g) 2^(-n/h) + sum over the uses of g at (token t, ordinal o) of
//       2^(-((n - 1 - t) + (L - 1 - o) / L) / h), for prompts shorter than, equal to and longer than the recent part of
//       the legacy counting (1, 37, 79, 80, 81, 150 tokens with h = 20), in one segment and in segments of 7 and 64
//       tokens, one and two bank sets. Controls: the same closed form without the ordinal factor, and the legacy heat,
//       are far outside the tolerance.
//   H2  two passes in a row (the second starts at position n1 > 0) = the closed form applied twice = one pass of n1 + n2.
//   H3  a cancelled pass leaves the heat untouched, and the next pass (the same engine) gives the closed form: nothing
//       of the cancelled pass's routing is left in the provider.
//   H4  a refused pass (host memory) leaves the heat untouched; the next pass gives the closed form.
//   H5  mix with alpha 0.3 and 1: (1 - alpha) exact + alpha (sum of the token weights) count / n, with the ordinal factor.
//   H6  the mode changed between two passes (legacy, then exact): the second pass decays the legacy heat of the first.
//   H7  whatever the mode: totals of uses, conversations, slab size, consistent tier tables, state bytes and continuation
//       logits identical to legacy.
//   G1  graded with a reader other than the default: never changed (refused like the fixed budget when RAM is short).
//   G2  graded, refused below the smallest reader: state bytes, position, slab and tier tables untouched; the same
//       engine then ingests with enough RAM and continues exactly like a fresh one.
//   G3  the commit margin short (host_keep_commit_gb above anything the machine has): graded and fixed both refuse after
//       planning, the slab is back to its size, the tier tables are consistent, token steps afterwards give the token
//       steps' logits. The graded refusal names the smallest reader.
//   G4  the reader reported: level 0 by default, the level that ran when RAM is short, -1 for a caller's reader; the
//       pass's SSD reads happen with every reader (records read from the SSD > 0) and the results do not change.
// Prints "ALL: PASS" and returns 0.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <memory>
#include <random>
#include <set>

#include "../src/cpu/cpuexp.h"
#include "../src/gpu/attn.h"
#include "../src/gpu/gdp.h"
#include "../src/model/direct.h"
#include "../src/model/engine.h"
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

// every byte of the sequence state: every GDP core, every attention cache row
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

static const double kHalf = 20.0;

struct Rig {
    Checkpoint ck;
    std::unique_ptr<Engine> eng;
    std::unique_ptr<CpuExperts> cpu;
    std::unique_ptr<Tiers> tiers;
    std::unique_ptr<TierProvider> tp;
    Rig(const std::string& dir, int vram, int ram) : ck(Checkpoint::open(dir)) {
        const ModelConfig& c = ck.cfg;
        EngineOptions eo;
        eo.verbose = false;
        eo.max_ctx = 512;
        eo.kv_grow = true;
        eo.slab_chunk_slots = 4;
        eo.vram_slots = vram;
        eo.vram_reserve = (size_t)1024 << 20;
        eng.reset(new Engine(ck, eo));
        cpu.reset(new CpuExperts(c, 2));
        TierOptions to;
        to.ram_bytes = (size_t)ram * ((expert_bytes(c) + 63) & ~(size_t)63);
        to.vram_slots = eng->slab_slots();
        to.verbose = false;
        to.half_life_tokens = kHalf;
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
    void mode(IngestHeat m, double alpha = 0.75) {
        TierProviderOptions o = tp->options();
        o.heat_mode = m;
        o.heat_alpha = alpha;
        tp->set_options(o);
    }
    std::vector<std::vector<f32>> steps(const std::vector<int>& ids, size_t first, size_t last, int from) {
        std::vector<std::vector<f32>> out;
        for (size_t i = first; i < last; i++) {
            const f32* lg = eng->step(ids[i], (int)i >= from);
            if (lg) out.emplace_back(lg, lg + ck.cfg.vocab);
        }
        return out;
    }
    std::vector<f32> heat() const {
        std::vector<f32> h((size_t)tiers->n_managed());
        for (int g = 0; g < tiers->n_managed(); g++) h[(size_t)g] = tiers->heat_of(g);
        return h;
    }
    std::vector<u64> totals() const {
        std::vector<u64> h((size_t)tiers->n_managed());
        for (int g = 0; g < tiers->n_managed(); g++) h[(size_t)g] = tiers->total_of(g);
        return h;
    }
    bool tables_ok() const {
        std::set<int> vs, rs;
        for (int g = 0; g < tiers->n_managed(); g++) {
            const Tiers::Tier t = tiers->tier_of(g);
            const int s = tiers->slot_of(g);
            if (t == Tiers::VRAM && (s < 0 || s >= tiers->n_vram_slots() || s >= eng->slab_slots() || !vs.insert(s).second)) return false;
            if (t == Tiers::RAM && (s < 0 || s >= tiers->n_ram_slots() || !rs.insert(s).second)) return false;
        }
        return tiers->n_vram_slots() == eng->slab_slots();
    }
};

// the routing of one pass as the route hook reports it after the pass: token-major, the MoE ordinals in order
struct Routes {
    int n_moe, top_k, E;
    std::vector<int> ids;                         // [token][ordinal][top_k]
    int tokens() const { return (int)(ids.size() / ((size_t)n_moe * (size_t)top_k)); }
};
static int ingest_logged(Rig& r, const int* ids, int n, const IngestOptions& io, Routes* rt, IngestStats* st_out = nullptr) {
    const ModelConfig& c = r.ck.cfg;
    rt->n_moe = c.n_moe;
    rt->top_k = c.top_k;
    rt->E = c.n_experts;
    rt->ids.clear();
    r.eng->set_route_hook([rt, &c](int, const f32*, int* id, f32*) { rt->ids.insert(rt->ids.end(), id, id + c.top_k); });
    IngestStats st;
    const int got = r.eng->ingest(ids, n, io, &st);
    r.eng->set_route_hook(nullptr);
    if (st_out) *st_out = st;
    return got;
}
// the closed form: mode 0 = exact, 1 = mix with alpha, 2 = exact without the ordinal factor (control)
static std::vector<double> closed_form(const std::vector<f32>& prior, const Routes& rt, int mode, double alpha) {
    const int n = rt.tokens(), L = rt.n_moe, K = rt.top_k, E = rt.E;
    std::vector<double> hits((size_t)L * E, 0.0), cnt((size_t)L * E, 0.0), out((size_t)L * E);
    double mass = 0;
    for (int t = 0; t < n; t++) {
        const double w = std::pow(2.0, -(double)(n - 1 - t) / kHalf);
        mass += w;
        for (int o = 0; o < L; o++)
            for (int j = 0; j < K; j++) {
                const size_t g = (size_t)o * E + (size_t)rt.ids[((size_t)t * L + (size_t)o) * K + (size_t)j];
                hits[g] += w;
                cnt[g] += 1.0;
            }
    }
    for (int g = 0; g < L * E; g++) {
        const int o = g / E;
        const double tail = mode == 2 ? 1.0 : std::pow(2.0, -((double)(L - 1 - o) / (double)L) / kHalf);
        const double a = mode == 1 ? alpha : 0.0;
        out[(size_t)g] = (double)prior[(size_t)g] * std::pow(2.0, -(double)n / kHalf) + tail * ((1.0 - a) * hits[(size_t)g] + a * mass * cnt[(size_t)g] / (double)n);
    }
    return out;
}
// largest |a - b| relative to the largest b
static double rel_err(const std::vector<f32>& a, const std::vector<double>& b) {
    double e = 0, top = 0;
    for (size_t g = 0; g < a.size(); g++) { e = std::max(e, std::fabs((double)a[g] - b[g])); top = std::max(top, std::fabs(b[g])); }
    return e / std::max(top, 1e-30);
}
static std::vector<f32> to_f32(const std::vector<double>& v) { return std::vector<f32>(v.begin(), v.end()); }

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const char* root = getenv("NC_ROOT");
    if (!root) die("NC_ROOT not set (dot-source env.ps1)");
    const std::string g_root = root;
    gpu::init();
    const double TOL = 1e-6;

    for (int variant = 0; variant < 2; variant++) {
        const std::string dir = g_root + (variant ? "\\build\\pf\\tiny\\tk" : "\\build\\pf\\tiny\\ta");
        Checkpoint ck0 = Checkpoint::open(dir);
        const ModelConfig& c = ck0.cfg;
        const int V = c.vocab, n_exp = c.n_moe * c.n_experts;
        const int nv = std::max(4, n_exp / 3 / 4 * 4), nr = std::max(c.top_k + 2, n_exp / 3);
        const int K_CONT = 10, WARM = 30;
        printf("\n==== %s (%d blocks, %d MoE ordinals, %d experts each, top_k %d; slab %d, arena %d records, half-life %g tokens)\n", dir.c_str(), c.n_blocks, c.n_moe,
               c.n_experts, c.top_k, nv, nr, kHalf);

        // ---------------------------------------------------------------- H1 closed form
        printf("H1 exact against the closed form:\n");
        {
            struct Case { int n, segment, sets; };
            const Case cases[] = {{1, 0, 1}, {37, 0, 1}, {79, 0, 1}, {80, 0, 1}, {81, 0, 1}, {150, 0, 1}, {150, 7, 1}, {150, 64, 2}, {81, 7, 2}};
            std::string detail;
            bool all = true;
            double worst = 0, ctl_tail = 1e30, ctl_legacy = 1e30;
            for (const Case& cs : cases) {
                std::vector<int> ids = rand_ids(cs.n + WARM, V, 1100u + (u32)cs.n + (u32)cs.segment);
                IngestOptions io;
                io.segment = cs.segment;
                io.bank_sets = cs.sets;
                double e_exact = 0, e_tail = 0, e_legacy = 0;
                int segs = 0;
                for (int legacy = 0; legacy < 2; legacy++) {
                    Rig r(dir, nv, nr);
                    r.mode(legacy ? IngestHeat::legacy : IngestHeat::exact);
                    r.steps(ids, (size_t)cs.n, ids.size(), 1 << 30);          // an earlier conversation: the prior heat
                    r.eng->reset();
                    const std::vector<f32> prior = r.heat();
                    Routes rt;
                    IngestStats st;
                    if (ingest_logged(r, ids.data(), cs.n, io, &rt, &st) != cs.n || rt.tokens() != cs.n) die("t_ingadv: H1: ingest refused (%s)", st.note.c_str());
                    const std::vector<f32> h = r.heat();
                    if (legacy) e_legacy = rel_err(h, closed_form(prior, rt, 0, 0));
                    else {
                        e_exact = rel_err(h, closed_form(prior, rt, 0, 0));
                        e_tail = rel_err(h, closed_form(prior, rt, 2, 0));
                        segs = st.segments;
                    }
                }
                worst = std::max(worst, e_exact);
                ctl_tail = std::min(ctl_tail, e_tail);
                if (cs.n > 1) ctl_legacy = std::min(ctl_legacy, e_legacy);
                const bool ok = e_exact < TOL && (cs.segment == 0 || segs > 1);
                all = all && ok;
                detail += strf(" n %d seg %d x%d (%d segment(s)): %.1e (no ordinal factor %.1e, legacy %.1e)%s;", cs.n, cs.segment, cs.sets, segs, e_exact, e_tail, e_legacy,
                               ok ? "" : " [FAILED]");
            }
            check(all, "largest difference to the closed form relative to the largest heat, at most %.0e:%s", TOL, detail.c_str());
            check(ctl_tail > 100 * TOL && ctl_legacy > 1e-2, "controls: without the ordinal factor at least %.1e, legacy at least %.1e (prompts of 2 tokens and more)", ctl_tail,
                  ctl_legacy);
        }

        // ---------------------------------------------------------------- H2 two passes
        printf("H2 two passes in a row:\n");
        {
            const int n1 = 53, n2 = 90;
            std::vector<int> ids = rand_ids(n1 + n2 + WARM, V, 2200);
            IngestOptions io;
            Rig a(dir, nv, nr);
            a.mode(IngestHeat::exact);
            a.steps(ids, (size_t)(n1 + n2), ids.size(), 1 << 30);
            a.eng->reset();
            const std::vector<f32> prior = a.heat();
            Routes r1, r2;
            if (ingest_logged(a, ids.data(), n1, io, &r1) != n1 || ingest_logged(a, ids.data() + n1, n2, io, &r2) != n2) die("t_ingadv: H2: ingest refused");
            const std::vector<f32> h_two = a.heat();
            const double e_two = rel_err(h_two, closed_form(to_f32(closed_form(prior, r1, 0, 0)), r2, 0, 0));
            Rig b(dir, nv, nr);
            b.mode(IngestHeat::exact);
            b.steps(ids, (size_t)(n1 + n2), ids.size(), 1 << 30);
            b.eng->reset();
            Routes rb;
            if (ingest_logged(b, ids.data(), n1 + n2, io, &rb) != n1 + n2) die("t_ingadv: H2: ingest refused");
            const std::vector<f32> h_one = b.heat();
            const double e_one = rel_err(h_two, std::vector<double>(h_one.begin(), h_one.end()));
            Routes cat = r1;
            cat.ids.insert(cat.ids.end(), r2.ids.begin(), r2.ids.end());
            check(e_two < TOL && e_one < 2 * TOL && cat.ids == rb.ids && a.eng->pos() == n1 + n2,
                  "%d then %d tokens: closed form applied twice %.1e; against one pass of %d tokens %.1e; the routing of the two passes is the one pass's: %s", n1, n2, e_two,
                  n1 + n2, e_one, cat.ids == rb.ids ? "yes" : "NO");
        }

        // ---------------------------------------------------------------- H3 cancelled pass, H4 refused pass
        printf("H3 / H4 a cancelled and a refused pass, then a pass:\n");
        for (int refused = 0; refused < 2; refused++) {
            const int n = 120;
            std::vector<int> ids = rand_ids(n + WARM, V, 3300u + (u32)refused), other = rand_ids(n, V, 3399);
            Rig r(dir, nv, nr);
            r.mode(IngestHeat::exact);
            r.steps(ids, (size_t)n, ids.size(), 1 << 30);
            r.eng->reset();
            const std::vector<f32> prior = r.heat();
            const std::vector<u64> tot0 = r.totals();
            IngestOptions bad;
            int polls = 0;
            if (refused) { bad.io_graded = true; bad.debug_ram_avail_gb = 0.001; }
            else bad.cancel = [&polls] { return ++polls >= 4; };       // after three blocks: part of the routing was reported
            Routes junk;
            IngestStats st;
            const int got = ingest_logged(r, other.data(), n, bad, &junk, &st);
            const bool untouched = r.heat() == prior && r.totals() == tot0 && r.eng->pos() == 0 && r.tables_ok();
            IngestOptions io;
            Routes rt;
            if (ingest_logged(r, ids.data(), n, io, &rt) != n) die("t_ingadv: H3: ingest refused");
            const double e = rel_err(r.heat(), closed_form(prior, rt, 0, 0));
            check(got == (refused ? 0 : -1) && untouched && e < TOL, "%s pass (returned %d%s): heat, totals and tier tables untouched: %s; the next pass against the closed form: %.1e",
                  refused ? "refused" : "cancelled", got, refused ? "" : strf(", %d polls", polls).c_str(), untouched ? "yes" : "NO", e);
        }

        // ---------------------------------------------------------------- H5 mix, H6 mode changed, H7 everything else unchanged
        printf("H5 / H6 / H7 mix, a mode change between passes, what must not depend on the mode:\n");
        {
            const int n = 110;
            std::vector<int> ids = rand_ids(n + WARM + K_CONT, V, 5500);
            struct Res { std::vector<f32> heat, prior; std::vector<u64> tot; u64 conv = 0; std::vector<u8> state; std::vector<std::vector<f32>> cont; Routes rt; int slab = 0; bool tab = false; };
            auto run = [&](IngestHeat m, double alpha) {
                Rig r(dir, nv, nr);
                r.mode(m, alpha);
                r.steps(ids, (size_t)(n + K_CONT), ids.size(), 1 << 30);
                r.eng->reset();
                Res o;
                o.prior = r.heat();
                IngestOptions io;
                if (ingest_logged(r, ids.data(), n, io, &o.rt) != n) die("t_ingadv: H5: ingest refused");
                o.heat = r.heat();
                o.tot = r.totals();
                o.conv = r.tiers->conversations();
                o.state = state_bytes(*r.eng);
                o.slab = r.eng->slab_slots();
                o.cont = r.steps(ids, (size_t)n, (size_t)(n + K_CONT), n);
                o.tab = r.tables_ok();
                return o;
            };
            const Res leg = run(IngestHeat::legacy, 0.75), ex = run(IngestHeat::exact, 0.75), m3 = run(IngestHeat::mix, 0.3), m1 = run(IngestHeat::mix, 1.0);
            const double e3 = rel_err(m3.heat, closed_form(m3.prior, m3.rt, 1, 0.3)), e1 = rel_err(m1.heat, closed_form(m1.prior, m1.rt, 1, 1.0));
            const double x3 = rel_err(m3.heat, closed_form(m3.prior, m3.rt, 0, 0));
            check(e3 < TOL && e1 < TOL && x3 > 100 * TOL, "mix against its closed form: alpha 0.3 %.1e, alpha 1 %.1e (alpha 0.3 against the exact form: %.1e, the control)", e3, e1, x3);
            bool same = true;
            for (const Res* q : {&ex, &m3, &m1})
                same = same && q->tot == leg.tot && q->conv == leg.conv && q->state == leg.state && q->cont == leg.cont && q->slab == leg.slab && q->tab && q->rt.ids == leg.rt.ids &&
                       q->prior == leg.prior;
            check(same && leg.tab && ex.heat != leg.heat, "legacy / exact / mix 0.3 / mix 1: totals, conversations, slab size, state bytes (%zu), %d continuation rows and the "
                  "pass's routing identical, tier tables consistent: %s; the heat differs between legacy and exact", leg.state.size(), K_CONT, same ? "yes" : "NO");
            // the mode changed between two passes of one engine
            Rig r(dir, nv, nr);
            r.mode(IngestHeat::legacy);
            IngestOptions io;
            Routes ra, rb;
            if (ingest_logged(r, ids.data(), 60, io, &ra) != 60) die("t_ingadv: H6: ingest refused");
            const std::vector<f32> mid = r.heat();
            r.mode(IngestHeat::exact);
            if (ingest_logged(r, ids.data() + 60, 50, io, &rb) != 50) die("t_ingadv: H6: ingest refused");
            const double e6 = rel_err(r.heat(), closed_form(mid, rb, 0, 0));
            check(e6 < TOL, "legacy pass of 60 tokens, then an exact pass of 50: the second against the closed form on the first one's heat: %.1e", e6);
        }

        // ---------------------------------------------------------------- G graded reader
        printf("G1-G4 graded SSD reader:\n");
        {
            const int n = variant ? 60 : 100;
            std::vector<int> ids = rand_ids(n + K_CONT, V, 8800);
            const double GiB = 1073741824.0, keep = 1.5;
            const int lv[4][3] = {{16, 48, 4}, {16, 32, 4}, {8, 12, 4}, {4, 8, 2}};
            // reference: a fresh engine, the default reader
            std::vector<u8> s_ref;
            std::vector<std::vector<f32>> c_ref, c_steps;
            IngestStats st_ref;
            {
                Rig t(dir, nv, nr);
                IngestOptions io;
                if (t.eng->ingest(ids.data(), n, io, &st_ref) != n) die("t_ingadv: G: ingest refused (%s)", st_ref.note.c_str());
                s_ref = state_bytes(*t.eng);
                c_ref = t.steps(ids, (size_t)n, ids.size(), n);
                Rig u(dir, nv, nr);
                c_steps = u.steps(ids, 0, ids.size(), n);
            }
            size_t planned[4] = {};
            for (int l = 0; l < 4; l++) {
                Rig t(dir, nv, nr);
                IngestOptions io;
                io.io_inflight = lv[l][0]; io.io_buffers = lv[l][1]; io.io_run_records = lv[l][2];
                IngestStats st;
                t.eng->ingest(ids.data(), n, io, &st);
                planned[l] = st.host_planned;
            }
            {   // G1: graded asked for, but the reader is the caller's (16 x 32 x 4): refused like the fixed budget, never stepped down
                Rig t(dir, nv, nr);
                IngestOptions io;
                io.io_graded = true;
                io.io_inflight = lv[1][0]; io.io_buffers = lv[1][1]; io.io_run_records = lv[1][2];
                io.host_keep_ram_gb = keep;
                io.debug_ram_avail_gb = keep + ((double)planned[1] - 1024.0) / GiB;       // enough for 8 x 12 x 4 and 4 x 8 x 2
                IngestStats st;
                const int got = t.eng->ingest(ids.data(), n, io, &st);
                io.debug_ram_avail_gb = keep + ((double)planned[1] + 1024.0) / GiB;
                IngestStats st2;
                const int got2 = t.eng->ingest(ids.data(), n, io, &st2);
                check(got == 0 && st.io_level == -1 && st.io_buffers == lv[1][1] && st.note.find("smallest") == std::string::npos &&
                      st.note.find("the slab was not touched") != std::string::npos && got2 == n && st2.io_level == -1 && st2.io_buffers == lv[1][1] && state_bytes(*t.eng) == s_ref,
                      "a caller's reader with io_graded set: 1 KB short: refused, not stepped down (%s); 1 KB above: runs that reader, state identical", st.note.c_str());
            }
            {   // G2: refused below the smallest reader, then the same engine with enough RAM
                Rig t(dir, nv, nr);
                t.steps(ids, 0, 20, 1 << 30);
                t.eng->reset();
                const std::vector<u8> s0 = state_bytes(*t.eng);
                const int slab0 = t.eng->slab_slots();
                const std::vector<f32> h0 = t.heat();
                IngestOptions io;
                io.io_graded = true;
                io.host_keep_ram_gb = keep;
                io.debug_ram_avail_gb = keep + ((double)planned[3] - 1024.0) / GiB;
                IngestStats st;
                const int got = t.eng->ingest(ids.data(), n, io, &st);
                const bool untouched = state_bytes(*t.eng) == s0 && t.eng->pos() == 0 && t.eng->slab_slots() == slab0 && st.slab_after == slab0 && t.tables_ok() && t.heat() == h0;
                io.debug_ram_avail_gb = keep + ((double)planned[2] + 1024.0) / GiB;         // room for 8 x 12 x 4
                IngestStats st2;
                const int got2 = t.eng->ingest(ids.data(), n, io, &st2);
                const bool same = state_bytes(*t.eng) == s_ref;
                auto cc = t.steps(ids, (size_t)n, ids.size(), n);
                check(got == 0 && st.io_level == 3 && st.note.find("smallest") != std::string::npos && untouched && got2 == n && st2.io_level == 2 && st2.io_buffers == 12 &&
                      st2.io_records == 4 && st2.io_inflight == 8 && same && cc == c_ref,
                      "1 KB below the smallest reader: refused (%s), everything untouched: %s; then with room for 8x12x4: level %d ran, state and continuation %s",
                      st.note.c_str(), untouched ? "yes" : "NO", st2.io_level, same && cc == c_ref ? "identical to a fresh engine's default reader" : "DIFFER");
            }
            for (int graded = 0; graded < 2; graded++) {   // G3: commit short
                Rig t(dir, nv, nr);
                const int slab0 = t.eng->slab_slots();
                IngestOptions io;
                io.io_graded = graded != 0;
                io.host_keep_commit_gb = 1e9;
                IngestStats st;
                const int got = t.eng->ingest(ids.data(), n, io, &st);
                const bool back = t.eng->slab_slots() == slab0 && st.slab_after == slab0 && t.tables_ok() && t.eng->pos() == 0;
                auto cc = t.steps(ids, 0, ids.size(), n);
                const bool msg = st.note.find("commit") != std::string::npos && (st.note.find("smallest") != std::string::npos) == (graded != 0);
                check(got == 0 && back && msg && cc == c_steps && (!graded || st.io_level == 3),
                      "%s, commit margin short: refused (%s); slab %d -> %d -> %d, tables consistent: %s; token steps afterwards: %s", graded ? "graded" : "fixed",
                      st.note.c_str(), st.slab_before, st.slab_during, st.slab_after, back ? "yes" : "NO", cc == c_steps ? "the token steps' logits" : "DIFFER");
            }
            {   // G4: the reader reported, and SSD reads with every reader
                std::string detail;
                bool all = st_ref.io_level == 0 && st_ref.io_inflight == 16 && st_ref.io_buffers == 48 && st_ref.io_records == 4 && st_ref.rec_ssd > 0;
                for (int l = 0; l < 4; l++) {
                    Rig t(dir, nv, nr);
                    IngestOptions io;
                    io.io_graded = true;
                    io.host_keep_ram_gb = keep;
                    io.debug_ram_avail_gb = keep + ((double)planned[l] + 512.0) / GiB;
                    IngestStats st;
                    const int got = t.eng->ingest(ids.data(), n, io, &st);
                    const bool ok = got == n && st.io_level == l && st.io_inflight == lv[l][0] && st.io_buffers == lv[l][1] && st.io_records == lv[l][2] &&
                                    st.host_planned == planned[l] && st.rec_ssd == st_ref.rec_ssd && st.rec_ram == st_ref.rec_ram && st.rec_vram == st_ref.rec_vram &&
                                    state_bytes(*t.eng) == s_ref && t.steps(ids, (size_t)n, ids.size(), n) == c_ref;
                    all = all && ok;
                    detail += strf(" level %d: %dx%dx%d, %.3f MB planned, %llu records from the SSD%s;", st.io_level, st.io_inflight, st.io_buffers, st.io_records,
                                   st.host_planned / 1048576.0, (unsigned long long)st.rec_ssd, ok ? "" : " [FAILED]");
                }
                {   // control: with the room of the smallest reader the fixed budget refuses (the emulated limit is what selects)
                    Rig t(dir, nv, nr);
                    IngestOptions io;
                    io.host_keep_ram_gb = keep;
                    io.debug_ram_avail_gb = keep + ((double)planned[3] + 512.0) / GiB;
                    IngestStats st;
                    const bool ok = t.eng->ingest(ids.data(), n, io, &st) == 0 && st.io_level == 0 && st.io_buffers == 48;
                    all = all && ok;
                    detail += strf(" control, fixed budget with the room of level 3: %s", ok ? "refused" : "RAN [FAILED]");
                }
                check(all, "graded with room for exactly each level: the level, its reader and its plan reported, the same records from each tier, state and continuation "
                      "identical:%s", detail.c_str());
            }
        }
    }
    printf("\n%d passed, %d failed\nALL: %s\n", g_pass, g_fail, g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
