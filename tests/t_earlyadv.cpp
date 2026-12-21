// t_earlyadv.cpp — adversarial tests of the early start of the CPU experts (EngineOptions::early_cpu: the engine calls
// ExpertProvider::start_y right after the routing, before the GPU experts are queued) and of the start / join protocol
// in general. It shares nothing with the other suites but the public interfaces. References from outside the path under
// test: ref/ncref.py (tolerance) and the engine with DirectProvider, early start off, doorbell off (bit for bit).
// Tiny synthetic checkpoints only (well under 500 MB of VRAM / 1 GB of RAM).
//
//   A   A PROVIDER THAT REALLY COMPUTES BETWEEN start_y AND finish_y. AsyncRows wraps DirectProvider: start_y fills every
//       row of the block's mapped row buffer with NaN and hands the computation to another thread, which writes the rows
//       after a random delay (0 .. 600 us) from the pointer r the engine gave (not a copy); finish_y joins it. Any
//       kernel that reads the rows before the join, any row the join does not rewrite, any change of r between the two
//       calls shows as a different logit. Run with the early start on and off, the doorbell off and on, gates that give
//       up (a 150 us limit against the delays; every second gate never released), steps without logits (the GPU lags
//       behind the host), both options switched at random between steps. Protocol counters: start_y at most once per
//       block, only with CPU work, r unchanged and the same pointers at finish_y; the number of starts is the number of
//       blocks with CPU work (early on), the number of gates (early off, doorbell on) or zero (both off), and equals
//       EngineStats::early_cpu when the early start is on.
//   T   THE TIER MANAGER with an arena of top_k + 2 records, lookahead 3 and demand reads: PoisonTier forwards to
//       TierProvider, fills the rows with NaN before start_y, and checks at every prefetch() between start_y and
//       finish_y, and at finish_y, that every RAM resident routed by the open block still sits in the slot it had at
//       begin_ranked (the speculative reads must not take the slots of the experts being evaluated).
//   N   negative controls: a provider whose finish_y returns before its rows are written, and one that computes from a
//       copy of r taken one block earlier, must give different logits; a logit changed by one ulp is seen.
// Needs NC_ROOT and NC_PY (env.ps1). Prints "ALL: PASS" and returns 0.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdarg>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <thread>

#include "../src/cpu/cpuexp.h"
#include "../src/gpu/cuda.h"
#include "../src/load/dense.h"
#include "../src/model/direct.h"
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
static double now_us() {
    static LARGE_INTEGER f = [] { LARGE_INTEGER x; QueryPerformanceFrequency(&x); return x; }();
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart * 1e6 / (double)f.QuadPart;
}
static void busy_us(double us) { const double t0 = now_us(); while (now_us() - t0 < us) _mm_pause(); }

typedef std::vector<std::vector<f32>> Rows;
static bool same_rows(const Rows& a, const Rows& b) {
    if (a.size() != b.size() || a.empty()) return false;
    for (size_t i = 0; i < a.size(); i++)
        if (a[i].size() != b[i].size() || memcmp(a[i].data(), b[i].data(), a[i].size() * 4) != 0) return false;
    return true;
}
static double max_rel(const std::vector<f32>& a, const std::vector<f32>& b) {
    double mx = 0, e = 0;
    for (size_t i = 0; i < a.size(); i++) { mx = std::max(mx, (double)std::fabs(b[i])); e = std::max(e, (double)std::fabs(a[i] - b[i])); }
    return mx > 0 ? e / mx : e;
}
static void poison(f32* y, size_t n) {
    const f32 q = std::numeric_limits<f32>::quiet_NaN();
    for (size_t i = 0; i < n; i++) y[i] = q;
}

// what the engine did with the start / join protocol
struct Proto {
    u64 begins = 0, starts = 0, finishes = 0;
    u64 start_twice = 0, start_no_work = 0, start_closed = 0, ptr_changed = 0, r_changed = 0, prefetch_between = 0, moved = 0;
    bool clean() const { return !start_twice && !start_no_work && !start_closed && !ptr_changed && !r_changed && !moved; }
};

// ================================================================================================ A: asynchronous rows
struct AsyncRows : ExpertProvider {
    DirectProvider& in;
    int K, L;
    std::mt19937 rng;
    double max_us;
    int mode;                    // 0 = joined in finish_y; 1 = control: finish_y returns first, the rows come 3 ms later;
                                 // 2 = control: the rows are computed from the r of the previous block
    Proto p;
    std::thread th;
    bool open = false, started = false, work = false;
    const f32* r0 = nullptr;
    f32* y0 = nullptr;
    std::vector<f32> r_copy, r_prev;
    AsyncRows(DirectProvider& d, int k, int latent, u32 seed, double max_us_, int mode_)
        : in(d), K(k), L(latent), rng(seed), max_us(max_us_), mode(mode_), r_prev((size_t)latent, 0.25f) {}
    ~AsyncRows() override { settle(); }
    void settle() { if (th.joinable()) th.join(); }
    void begin(int o, const int* ids, const f32* w, int k, std::vector<int>& gs, std::vector<f32>& gw) override { settle(); in.begin(o, ids, w, k, gs, gw); }
    void finish(const f32* r, f32* z) override { in.finish(r, z); }
    bool ranked() const override { return true; }
    bool has_cpu_work() const override { return work; }
    void begin_ranked(int o, const int* ids, int k, std::vector<int>& gs, std::vector<int>& gr) override {
        settle();
        in.begin_ranked(o, ids, k, gs, gr);
        work = in.has_cpu_work();
        open = true;
        started = false;
        if (work) p.begins++;                 // a block without CPU work gets no finish_y
    }
    void start_y(const f32* r, f32* y) override {
        if (!open) p.start_closed++;
        if (started) p.start_twice++;
        if (!work) p.start_no_work++;
        p.starts++;
        started = true;
        r0 = r;
        y0 = y;
        r_copy.assign(r, r + L);
        poison(y, (size_t)K * (size_t)L);
        const double d = mode == 1 ? 3000.0 : (rng() % 4 == 0) ? 0.0 : max_us * (double)(rng() % 1000) / 1000.0;
        const f32* src = mode == 2 ? r_prev.data() : r;
        th = std::thread([this, src, y, d] { busy_us(d); in.finish_y(src, y); });
    }
    void finish_y(const f32* r, f32* y) override {
        p.finishes++;
        if (started) {
            if (r != r0 || y != y0) p.ptr_changed++;
            if (mode != 1) th.join();
            if (memcmp(r, r_copy.data(), (size_t)L * 4) != 0) p.r_changed++;
        } else in.finish_y(r, y);
        if (mode == 2) { settle(); r_prev.assign(r, r + L); }
        open = false;
        started = false;
        work = false;
    }
    void end_token() override { settle(); in.end_token(); }
    void sequence_reset() override { settle(); in.sequence_reset(); }
};

struct Cfg {
    bool early = false, bell = false;
    int limit_us = 4000;
    int fault = 0, every = 1;
    bool skip_logits = false;    // logits only for every third token and the last
    bool toggle = false;         // early start and doorbell switched at random between steps
    int mode = 0;                // AsyncRows::mode
    double max_us = 600;
};

static int run_py(const std::string& py, const std::string& args) {
    std::string cmd = "\"\"" + py + "\" " + args + "\"";
    return system(cmd.c_str());
}

struct Lay { const char* name; const char* pattern; int seed, topk; const char* what; };
static const Lay kLays[] = {
    {"ea_last", "ME*EMEM-*EME", 71, 8, "MoE first and last, consecutive MoE blocks, sparse attention"},
    {"ea_dense", "M-MEM-ME*EM-*E", 72, 2048, "dense feed-forward blocks between MoE blocks (those take no doorbell), dense attention"},
    {"ea_std", "M-M*EMEM*EM-", 73, 2048, "the default layout"},
};

static bool make_layout(const std::string& root, const std::string& py, const Lay& l, std::string* dir, std::string* npz) {
    *dir = root + "\\build\\" + l.name;
    *npz = *dir + ".npz";
    const std::string ids_s = "3,19,301,6,510,1,43,43,8,254,127,65,33,17,9,5,2,401,332,221,77,12";
    std::string rr = root, dd = *dir;
    for (char& ch : rr) if (ch == '\\') ch = '/';
    for (char& ch : dd) if (ch == '\\') ch = '/';
    const std::string code = "import sys; sys.path.insert(0, '" + rr + "/ref'); import make_tiny; make_tiny.TINY['pattern'] = '" + l.pattern +
                             "'; make_tiny.make_tiny('" + dd + "', " + std::to_string(l.seed) + ", " + std::to_string(l.topk) + ", False)";
    return run_py(py, "-I -c \"" + code + "\" > NUL") == 0 &&
           run_py(py, "-I \"" + root + "\\ref\\ncref.py\" \"" + *dir + "\" --ids " + ids_s + " --gen 6 --quiet --out \"" + *npz + "\"") == 0;
}

static void test_async(const std::string& root, const std::string& py) {
    printf("A: a provider that computes between start_y and finish_y on another thread\n");
    for (const Lay& l : kLays) {
        std::string dir, npz;
        if (!make_layout(root, py, l, &dir, &npz)) { check(false, "%s: the generator or ncref.py failed", l.name); continue; }
        Checkpoint ck = Checkpoint::open(dir);
        const ModelConfig& c = ck.cfg;
        Npz ref(npz);
        const std::vector<i64> ids = ref.read_int("ids");
        const size_t T = ids.size();
        printf(" %s (%s): %s, %d blocks, %d MoE, %zu tokens\n", l.name, l.pattern, l.what, c.n_blocks, c.n_moe, T);
        for (int pv : {0, 1}) {                       // CPU-only experts / every second expert on the GPU
            struct Out { Rows rows; Proto p; EngineStats st; };
            auto run = [&](const Cfg& cf, bool async) {
                EngineOptions eo;
                eo.verbose = false;
                eo.vram_slots = c.n_moe * c.n_experts;
                eo.max_ctx = 64;
                eo.bell = cf.bell;
                eo.bell_limit_us = cf.limit_us;
                eo.early_cpu = cf.early;
                Engine eng(ck, eo);
                if (cf.fault) eng.set_bell_fault(cf.fault, 0.0, cf.every);
                DirectOptions d;
                d.rule = pv ? GpuRule::EVEN : GpuRule::NONE;
                DirectProvider dp(ck, d, eng.slab());
                AsyncRows ar(dp, c.top_k, c.latent, 977u + (u32)pv, cf.max_us, cf.mode);
                eng.set_provider(async ? (ExpertProvider*)&ar : (ExpertProvider*)&dp);
                std::mt19937 tg(4711);
                Out o;
                for (size_t t = 0; t < T; t++) {
                    if (cf.toggle) { eng.set_early_cpu(tg() % 2 == 0); eng.set_bell(tg() % 3 != 0); }
                    const bool want = !cf.skip_logits || t % 3 == 2 || t + 1 == T;
                    const f32* lg = eng.step((int)ids[t], want);
                    if (want) o.rows.emplace_back(lg, lg + c.vocab);
                }
                gpu::sync();
                ar.settle();
                o.p = ar.p;
                o.st = eng.stats();
                eng.set_provider(nullptr);
                return o;
            };
            Cfg off;
            const Out base = run(off, false);
            double worst = 0;
            for (size_t t = 0; t < T; t++) worst = std::max(worst, max_rel(base.rows[t], ref.row_f32("logits", (i64)t)));
            Cfg offskip = off;
            offskip.skip_logits = true;
            const Out base_skip = run(offskip, false);
            std::string detail;
            int bad = 0;
            // want_starts: 0 = none, 1 = one per block with CPU work, 2 = one per gate, -1 = not checked (options switched)
            auto one = [&](const char* what, const Cfg& cf, int want_starts, int want_given) {
                const Out o = run(cf, true);
                const bool same = same_rows(o.rows, cf.skip_logits ? base_skip.rows : base.rows);
                const u64 cpu_blocks = o.st.cpu_blocks, gates = o.st.bell.gates, given = o.st.bell.given_up;
                bool ok = same && o.p.clean() && o.p.begins == o.p.finishes;
                if (want_starts == 0) ok = ok && o.p.starts == 0 && o.st.early_cpu == 0;
                if (want_starts == 1) ok = ok && o.p.starts == cpu_blocks && o.st.early_cpu == cpu_blocks && cpu_blocks > 0;
                if (want_starts == 2) ok = ok && o.p.starts == gates && o.st.early_cpu == 0 && gates > 0;
                if (want_starts < 0) ok = ok && o.p.starts > 0 && o.p.starts < cpu_blocks && o.st.early_cpu > 0 && o.st.early_cpu <= o.p.starts;
                if (cf.bell && !cf.toggle) ok = ok && gates > 0;
                if (!cf.bell && !cf.toggle) ok = ok && gates == 0;
                if (want_given == 1) ok = ok && given > 0;
                if (want_given == 0) ok = ok && given == 0;
                detail += strf(" %s: %s, %llu starts / %llu CPU blocks / %llu early / %llu gates (%llu gave up);", what, same ? "same" : "DIFF",
                               (unsigned long long)o.p.starts, (unsigned long long)cpu_blocks, (unsigned long long)o.st.early_cpu, (unsigned long long)gates,
                               (unsigned long long)given);
                if (!ok) {
                    bad++;
                    detail += strf(" [FAILED: twice %llu, no work %llu, closed %llu, pointers %llu, r changed %llu, begins %llu finishes %llu]",
                                   (unsigned long long)o.p.start_twice, (unsigned long long)o.p.start_no_work, (unsigned long long)o.p.start_closed,
                                   (unsigned long long)o.p.ptr_changed, (unsigned long long)o.p.r_changed, (unsigned long long)o.p.begins, (unsigned long long)o.p.finishes);
                }
            };
            Cfg a0;                                   // both off: start_y is never called
            one("off / off", a0, 0, 0);
            Cfg a1; a1.early = true;
            one("early, doorbell off", a1, 1, 0);
            Cfg a2; a2.bell = true;
            one("doorbell only", a2, 2, -1);
            Cfg a3; a3.early = true; a3.bell = true;
            one("early + doorbell", a3, 1, -1);
            Cfg a4 = a3; a4.limit_us = 150;
            one("early + doorbell, limit 150 us", a4, 1, 1);
            Cfg a5 = a3; a5.fault = 2; a5.every = 2;
            one("early + doorbell, every second gate never released", a5, 1, 1);
            Cfg a6 = a1; a6.skip_logits = true;
            one("early, steps without logits", a6, 1, 0);
            Cfg a7 = a4; a7.skip_logits = true;
            one("early + doorbell, limit 150 us, steps without logits", a7, 1, 1);
            Cfg a8; a8.toggle = true; a8.limit_us = 300;
            one("both switched at random", a8, -1, -1);
            Cfg a9 = a8; a9.skip_logits = true;
            one("both switched at random, steps without logits", a9, -1, -1);
            check(worst <= 2e-4 && bad == 0, "%s, %s: reference vs ncref %.1e; asynchronous rows against it, bit for bit:%s", l.name, pv ? "mixed" : "CPU-only", worst,
                  detail.c_str());
            // negative controls
            detail.clear();
            bad = 0;
            auto must_differ = [&](const char* what, const Cfg& cf) {
                const Out o = run(cf, true);
                const bool same = same_rows(o.rows, base.rows);
                detail += strf(" %s: %s;", what, same ? "SAME" : "differs");
                if (same) bad++;
            };
            Cfg n1 = a1; n1.mode = 1;
            must_differ("rows written after finish_y returned, doorbell off", n1);
            Cfg n2 = a3; n2.mode = 1;
            must_differ("rows written after finish_y returned, doorbell on", n2);
            Cfg n3 = a1; n3.mode = 2;
            must_differ("rows computed from the previous block's r", n3);
            Rows planted = base.rows;
            planted[T / 2][5] = std::nextafter(planted[T / 2][5], 1e30f);
            check(bad == 0 && !same_rows(planted, base.rows), "%s, %s: negative controls differ:%s one logit changed by one ulp: differs", l.name, pv ? "mixed" : "CPU-only",
                  detail.c_str());
        }
    }
}

// ================================================================================================ T: the tier manager
struct PoisonTier : ExpertProvider {
    TierProvider& t;
    const Tiers& tiers;
    int K, L, E;
    Proto p;
    bool open = false, started = false;
    const f32* r0 = nullptr;
    f32* y0 = nullptr;
    std::vector<f32> r_copy;
    std::vector<std::pair<int, int>> pinned;      // (expert, RAM slot) of the open block's RAM residents
    PoisonTier(TierProvider& tp, const Tiers& ti, int k, int latent, int n_experts) : t(tp), tiers(ti), K(k), L(latent), E(n_experts) {}
    void still_there() {
        for (auto& q : pinned)
            if (tiers.tier_of(q.first) != Tiers::RAM || tiers.slot_of(q.first) != q.second) p.moved++;
    }
    void begin(int o, const int* ids, const f32* w, int k, std::vector<int>& gs, std::vector<f32>& gw) override { t.begin(o, ids, w, k, gs, gw); }
    void finish(const f32* r, f32* z) override { t.finish(r, z); }
    bool ranked() const override { return true; }
    bool has_cpu_work() const override { return t.has_cpu_work(); }
    int pending_misses() const override { return t.pending_misses(); }
    void begin_ranked(int o, const int* ids, int k, std::vector<int>& gs, std::vector<int>& gr) override {
        t.begin_ranked(o, ids, k, gs, gr);
        pinned.clear();
        for (int i = 0; i < k; i++) {
            const int g = o * E + ids[i];
            if (tiers.tier_of(g) == Tiers::RAM) pinned.push_back({g, tiers.slot_of(g)});
        }
        open = true;
        started = false;
        if (t.has_cpu_work()) p.begins++;
    }
    void start_y(const f32* r, f32* y) override {
        if (!open) p.start_closed++;
        if (started) p.start_twice++;
        if (!t.has_cpu_work()) p.start_no_work++;
        p.starts++;
        started = true;
        r0 = r;
        y0 = y;
        r_copy.assign(r, r + L);
        poison(y, (size_t)K * (size_t)L);
        t.start_y(r, y);
    }
    void prefetch(int o, const int* ids, int n) override {
        t.prefetch(o, ids, n);
        if (open && started) { p.prefetch_between++; still_there(); }
    }
    void finish_y(const f32* r, f32* y) override {
        p.finishes++;
        if (started) {
            if (r != r0 || y != y0) p.ptr_changed++;
            if (memcmp(r, r_copy.data(), (size_t)L * 4) != 0) p.r_changed++;
            still_there();
        }
        t.finish_y(r, y);
        open = false;
        started = false;
    }
    bool wants_prefetch() const override { return t.wants_prefetch(); }
    void end_token() override { t.end_token(); }
    void sequence_reset() override { t.sequence_reset(); }
};

static void test_tiers(const std::string& root) {
    printf("T: the tier manager, arena of top_k + 2 records, lookahead 3\n");
    for (const Lay& l : kLays) {
        const std::string dir = root + "\\build\\" + l.name;
        Checkpoint ck = Checkpoint::open(dir);
        const ModelConfig& c = ck.cfg;
        Npz ref(dir + ".npz");
        const std::vector<i64> ids = ref.read_int("ids");
        const size_t T = ids.size();
        auto base_run = [&](bool skip) {
            EngineOptions eo;
            eo.verbose = false;
            eo.vram_slots = 0;
            eo.max_ctx = 64;
            Engine eng(ck, eo);
            DirectProvider dp(ck, DirectOptions());
            eng.set_provider(&dp);
            Rows rows;
            for (int rep = 0; rep < 2; rep++)
                for (size_t t = 0; t < T; t++) {
                    const bool want = !skip || t % 3 == 2 || t + 1 == T;
                    const f32* lg = eng.step((int)ids[t], want);
                    if (want) rows.emplace_back(lg, lg + c.vocab);
                }
            eng.set_provider(nullptr);
            return rows;
        };
        const Rows base = base_run(false), base_skip = base_run(true);
        std::string detail;
        int bad = 0;
        auto one = [&](const char* what, const Cfg& cf, int delay_ms) {
            EngineOptions eo;
            eo.verbose = false;
            eo.max_ctx = 64;
            eo.kv_grow = true;
            eo.slab_chunk_slots = 4;
            eo.vram_slots = 8;
            eo.lookahead = 3;
            eo.bell = cf.bell;
            eo.bell_limit_us = cf.limit_us;
            eo.early_cpu = cf.early;
            Engine eng(ck, eo);
            if (cf.fault) eng.set_bell_fault(cf.fault, 0.0, cf.every);
            CpuExperts cpu(c, 2);
            TierOptions to;
            to.ram_bytes = (size_t)(c.top_k + 2) * ((expert_bytes(c) + 63) & ~(size_t)63);
            to.vram_slots = eng.slab_slots();
            to.verbose = false;
            to.half_life_tokens = 6;
            to.debug_miss_delay_ms = delay_ms;
            Tiers tiers(ck, eng.slab(), cpu, to);
            tiers.load_initial();
            TierProviderOptions po;
            po.rebalance_moves = 2;
            po.lookahead_off_loads = 0;
            po.lookahead_on_loads = 0;
            TierProvider tp(tiers, po);
            PoisonTier pt(tp, tiers, c.top_k, c.latent, c.n_experts);
            eng.set_provider(&pt);
            eng.set_vram_vacate([&tp](int keep) { return tp.vacate_vram(keep); });
            eng.set_vram_grow([&tp](int n) { return tp.grow_vram(n); });
            std::mt19937 tg(1234);
            Rows rows;
            for (int rep = 0; rep < 2; rep++)
                for (size_t t = 0; t < T; t++) {
                    if (cf.toggle) { eng.set_early_cpu(tg() % 2 == 0); eng.set_bell(tg() % 3 != 0); }
                    const bool want = !cf.skip_logits || t % 3 == 2 || t + 1 == T;
                    const f32* lg = eng.step((int)ids[t], want);
                    if (want) rows.emplace_back(lg, lg + c.vocab);
                }
            gpu::sync();
            const EngineStats st = eng.stats();
            const Tiers::Stats ts = tiers.stats();
            eng.set_provider(nullptr);
            const bool same = same_rows(rows, cf.skip_logits ? base_skip : base);
            bool ok = same && pt.p.clean() && pt.p.begins == pt.p.finishes && ts.misses > 0 && pt.p.prefetch_between > 0;
            if (cf.early && !cf.toggle) ok = ok && pt.p.starts == st.cpu_blocks && st.early_cpu == st.cpu_blocks;
            if (!cf.early && !cf.toggle) ok = ok && st.early_cpu == 0 && pt.p.starts == st.bell.gates;
            detail += strf(" %s: %s, %llu starts / %llu CPU blocks, %llu gates (%llu gave up), %llu misses, %llu prefetch calls inside;", what, same ? "same" : "DIFF",
                           (unsigned long long)pt.p.starts, (unsigned long long)st.cpu_blocks, (unsigned long long)st.bell.gates, (unsigned long long)st.bell.given_up,
                           (unsigned long long)ts.misses, (unsigned long long)pt.p.prefetch_between);
            if (!ok) {
                bad++;
                detail += strf(" [FAILED: twice %llu, no work %llu, pointers %llu, r changed %llu, residents moved %llu]", (unsigned long long)pt.p.start_twice,
                               (unsigned long long)pt.p.start_no_work, (unsigned long long)pt.p.ptr_changed, (unsigned long long)pt.p.r_changed, (unsigned long long)pt.p.moved);
            }
        };
        Cfg t1; t1.early = true;
        one("early, doorbell off", t1, 0);
        one("early, doorbell off, demand reads 2 ms slower", t1, 2);
        Cfg t2 = t1; t2.bell = true;
        one("early + doorbell", t2, 0);
        Cfg t3 = t2; t3.limit_us = 300;
        one("early + doorbell, demand reads 2 ms slower, limit 300 us", t3, 2);
        Cfg t4 = t2; t4.fault = 2; t4.every = 3; t4.skip_logits = true;
        one("early + doorbell, every third gate never released, steps without logits", t4, 0);
        Cfg t5; t5.toggle = true; t5.limit_us = 300;
        one("both switched at random, demand reads 1 ms slower", t5, 1);
        Cfg t6; t6.bell = true;
        one("doorbell only", t6, 0);
        check(bad == 0, "%s: tier manager under the poisoning provider against DirectProvider, %zu tokens, bit for bit:%s", l.name, 2 * T, detail.c_str());
    }
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const char* root_e = getenv("NC_ROOT");
    const char* py_e = getenv("NC_PY");
    if (!root_e) die("NC_ROOT is not set (dot-source env.ps1)");
    if (!py_e) die("NC_PY is not set (dot-source env.ps1)");
    const std::string root = root_e;
    gpu::init();
    test_async(root, py_e);
    test_tiers(root);
    gpu::sync();
    printf("%d checks, %d failed\n", g_checks, g_fails);
    printf("ALL: %s\n", g_fails ? "FAIL" : "PASS");
    return g_fails ? 1 : 0;
}
