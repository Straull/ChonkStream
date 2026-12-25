// t_tier — self-checking test + measurements of src/tier (expert tier manager) on a real checkpoint.
//   t_tier.exe                  correctness (VRAM + RAM + SSD tiers) and performance on $NC_CKPT
//                               (no default: set NC_CKPT). Measured peak: working set 2.4 GB,
//                               commit 3.2 GB (2.2 GB arena + CUDA runtime + references); VRAM slab 0.62 GB.
//   t_tier.exe --ckpt <dir>     another checkpoint directory (the tiny synthetic one runs the generic CPU path)
//   t_tier.exe --no-gpu         no CUDA: the VRAM tier is NOT tested (slab = null everywhere)
//   t_tier.exe --no-perf        correctness only
//   t_tier.exe --slab-rows      the VRAM slabs keep W2 in the checkpoint's order (default: by columns where the kernels are canonical)
//   t_tier.exe --perf-only      measurements only
//   t_tier.exe --adv-only       only the adversarial review tests X1..X7 (namespace adv, independent reference)
//   t_tier.exe --no-adv         everything except them
//   t_tier.exe --pf-only        only the prefetch tests F1..F9 (speculative reads, src/tier/tier.h "prefetch")
//   t_tier.exe --x8-only        only the adversarial prefetch tests X8 / X9 (tiny arenas, storms, record audit)
//   t_tier.exe --vac-only       only the VRAM hand-over test V (Tiers::shrink_vram + gpu::slab_shrink)
//   t_tier.exe --promo-only     only the asynchronous promotion tests X10 (Tiers::promote_async)
//   t_tier.exe --scan-only      only G0: the choices of src/tier/scan.h against loops over every slot (no GPU, no expert is read)
//   t_tier.exe --xf-only        only the expert-file tests S1-0..S1-10 (namespace s1)
//   t_tier.exe --xf-perf        only the expert-file measurements (shards vs file, split pieces, verification)
//   t_tier.exe --xf PATH|off    the expert file to test; default: a scratch file written by expfile::write_full into
//                               build\s1\ for a small checkpoint, data\experts.ncx (READ-ONLY) for the real one
//   t_tier.exe --scan-all       ONLY this: reads every routed expert of the checkpoint once (Nano: 14,848 experts,
//                               49.6 GB, unbuffered, 16 reads in flight, ~110 MB of host memory), checks that no MXFP4
//                               scale byte is 255 (the one value the AVX-512 kernel cannot represent) and reports the
//                               sustained read throughput
// Prints "ALL: PASS" and returns 0 when every check passed.
//
// build: Invoke-NcBuild t_tier.exe tests\t_tier.cpp src\tier\tier.cpp src\expfile\expfile.cpp src\cpu\cpuexp.cpp src\cpu\expert_kernel.cpp
//                       src\gpu\expert.cpp src\gpu\cuda.cpp src\load\ckpt.cpp src\load\config.cpp src\load\json.cpp src\load\dense.cpp
// (also compiles the header-only adapter src\tier\tprov.h, which includes src\model\provider.h)
//
// The reference of every step is a scalar evaluation (base.h: mxfp4_get_code, mxfp4_code_to_f32, e8m0_to_f32,
// clamped_relu2; double accumulation) of the canonical bytes that the TEST reads itself: expert_locs() + its own
// synchronous unbuffered handle, cross-checked against Checkpoint::read_bytes. Nothing of the tier manager is reused.
#define NOMINMAX
#include <windows.h>

#include "../src/tier/tier.h"
#include "../src/tier/tprov.h"
#include "../src/tier/scan.h"
#include "../src/cpu/canon.h"
#include "../src/expfile/expfile.h"
#include <memory>

#include <algorithm>
#include <atomic>
#include <functional>
#include <thread>
#include <unordered_map>

using namespace nc;

static int g_fails = 0;
static bool g_slab_cols = true;          // the slabs of the canonical sections keep W2 by columns, as in the engine (--slab-rows: not)
static void report(const char* name, bool ok, const std::string& detail = "") {
    printf("%-66s %s %s\n", name, ok ? "PASS" : "FAIL", detail.c_str());
    fflush(stdout);
    if (!ok) g_fails++;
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
    f32 normal() {
        double u1 = uni(), u2 = uni();
        if (u1 < 1e-300) u1 = 1e-300;
        return (f32)(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
    }
};

static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0 : v[v.size() / 2]; }
static double pct(std::vector<double> v, double p) { std::sort(v.begin(), v.end()); return v.empty() ? 0 : v[std::min(v.size() - 1, (size_t)(p * (double)v.size()))]; }

static std::wstring widen(const std::string& s) {
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
    std::wstring w((size_t)n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), w.data(), n);
    return w;
}
static std::string exe_dir() {
    wchar_t buf[2048];
    DWORD n = GetModuleFileNameW(nullptr, buf, 2048);
    int m = WideCharToMultiByte(CP_UTF8, 0, buf, (int)n, nullptr, 0, nullptr, nullptr);
    std::string s((size_t)m, '\0');
    WideCharToMultiByte(CP_UTF8, 0, buf, (int)n, s.data(), m, nullptr, nullptr);
    size_t k = s.find_last_of("/\\");
    return k == std::string::npos ? "." : s.substr(0, k);
}

// ------------------------------------------------------------------------------------------------ reference
struct Dims {
    int L, F;
    size_t w1s() const { return (size_t)F * (L / 2); }
    size_t w2c() const { return w1s() + (size_t)F * (L / 32); }
    size_t w2s() const { return w2c() + (size_t)L * (F / 2); }
    size_t bytes() const { return w2s() + (size_t)L * (F / 32); }
};

// y[L] = W2 act(W1 r) for one canonical record; the block scale (an exact power of two) is applied to the 32-term sum
static void ref_expert(Dims d, f32 clamp, const u8* c, const f32* r, double* y) {
    std::vector<f32> h((size_t)d.F);
    for (int j = 0; j < d.F; j++) {
        const u8* rc = c + (size_t)j * (d.L / 2);
        const u8* rs = c + d.w1s() + (size_t)j * (d.L / 32);
        double a = 0;
        for (int b = 0; b < d.L / 32; b++) {
            double s = 0;
            for (int i = 0; i < 32; i++) s += (double)mxfp4_code_to_f32(mxfp4_get_code(rc, (size_t)(32 * b + i))) * (double)r[32 * b + i];
            a += s * (double)e8m0_to_f32(rs[b]);
        }
        h[(size_t)j] = clamped_relu2((f32)a, clamp);
    }
    for (int o = 0; o < d.L; o++) {
        const u8* rc = c + d.w2c() + (size_t)o * (d.F / 2);
        const u8* rs = c + d.w2s() + (size_t)o * (d.F / 32);
        double a = 0;
        for (int b = 0; b < d.F / 32; b++) {
            double s = 0;
            for (int i = 0; i < 32; i++) s += (double)mxfp4_code_to_f32(mxfp4_get_code(rc, (size_t)(32 * b + i))) * (double)h[(size_t)(32 * b + i)];
            a += s * (double)e8m0_to_f32(rs[b]);
        }
        y[o] = a;
    }
}
// the same with base.h's mxfp4_weight, weight by weight (slow; validates ref_expert)
static void ref_expert_literal(Dims d, f32 clamp, const u8* c, const f32* r, double* y) {
    std::vector<f32> h((size_t)d.F);
    for (int j = 0; j < d.F; j++) {
        double a = 0;
        for (int i = 0; i < d.L; i++) a += (double)mxfp4_weight(c + (size_t)j * (d.L / 2), c + d.w1s() + (size_t)j * (d.L / 32), (size_t)i) * (double)r[i];
        h[(size_t)j] = clamped_relu2((f32)a, clamp);
    }
    for (int o = 0; o < d.L; o++) {
        double a = 0;
        for (int j = 0; j < d.F; j++)
            a += (double)mxfp4_weight(c + d.w2c() + (size_t)o * (d.F / 2), c + d.w2s() + (size_t)o * (d.F / 32), (size_t)j) * (double)h[(size_t)j];
        y[o] = a;
    }
}

struct Harness {
    Checkpoint ck;
    ModelConfig cfg;
    Dims d;
    size_t rec;
    CpuExperts* cpu = nullptr;
    gpu::ExpertSlab* slab = nullptr;      // null with --no-gpu
    gpu::dptr r_dev = 0, z_dev = 0;
    std::vector<std::vector<ExpertLoc>> locs;       // the test's own expert_locs() per ordinal
    std::vector<HANDLE> raw;                         // the test's own synchronous unbuffered handles
    u8* rawbuf = nullptr;
    std::vector<std::vector<f32>> rs;                // a few input vectors
    std::unordered_map<u64, std::vector<double>> memo;   // (g, r index) -> y
    u64 ref_reads = 0;

    explicit Harness(const Checkpoint& c) : ck(c), cfg(c.cfg), d{c.cfg.latent, c.cfg.exp_hidden}, rec(expert_bytes(c.cfg)) {
        if (rec != d.bytes()) die("test: expert_bytes disagrees with the record layout");
        for (int s = 0; s < ck.n_shards(); s++) {
            HANDLE h = CreateFileW(widen(ck.shard_path(s)).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, nullptr);
            if (h == INVALID_HANDLE_VALUE) die("test: cannot open %s", ck.shard_path(s).c_str());
            raw.push_back(h);
        }
        rawbuf = (u8*)VirtualAlloc(nullptr, rec + 8192, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        Rng g(555);
        for (int i = 0; i < 3; i++) {
            std::vector<f32> r((size_t)d.L);
            const f32 sigma = i == 0 ? 1.0f : i == 1 ? 0.3f : 2.0f;
            for (auto& v : r) v = g.normal() * sigma;
            rs.push_back(r);
        }
    }
    const ExpertLoc& loc(int g) {
        const int o = g / cfg.n_experts;
        if ((int)locs.size() <= o) locs.resize((size_t)o + 1);
        if (locs[(size_t)o].empty()) locs[(size_t)o] = expert_locs(ck, o);
        return locs[(size_t)o][(size_t)(g % cfg.n_experts)];
    }
    void read_canonical(int g, u8* dst) {
        const ExpertLoc& l = loc(g);
        const u64 a0 = l.offset & ~4095ull, a1 = (l.offset + rec + 4095) & ~4095ull;
        LARGE_INTEGER pos;
        pos.QuadPart = (LONGLONG)a0;
        DWORD got = 0;
        if (!SetFilePointerEx(raw[(size_t)l.shard], pos, nullptr, FILE_BEGIN) || !ReadFile(raw[(size_t)l.shard], rawbuf, (DWORD)(a1 - a0), &got, nullptr) ||
            got < (l.offset - a0) + rec)
            die("test: reference read of expert %d failed (error %lu)", g, GetLastError());
        memcpy(dst, rawbuf + (l.offset - a0), rec);
        ref_reads++;
    }
    // make sure memo holds y(g, ri) for every listed expert
    void ensure(const std::vector<int>& gs, int ri) {
        std::vector<int> todo;
        for (int g : gs) {
            const u64 key = (u64)g * 16 + (u64)ri;
            if (!memo.count(key) && std::find(todo.begin(), todo.end(), g) == todo.end()) todo.push_back(g);
        }
        if (todo.empty()) return;
        std::vector<std::vector<u8>> can(todo.size(), std::vector<u8>(rec));
        std::vector<std::vector<double>> y(todo.size(), std::vector<double>((size_t)d.L));
        for (size_t i = 0; i < todo.size(); i++) read_canonical(todo[i], can[i].data());
        std::vector<std::thread> th;
        for (size_t i = 0; i < todo.size(); i++) th.emplace_back([&, i] { ref_expert(d, cfg.act_clamp, can[i].data(), rs[(size_t)ri].data(), y[i].data()); });
        for (auto& t : th) t.join();
        for (size_t i = 0; i < todo.size(); i++) memo[(u64)todo[i] * 16 + (u64)ri] = std::move(y[i]);
    }

    struct Out { double err = 0; int n_gpu = 0, n_cpu = 0; double us_begin = 0, us_finish = 0; bool resident = true; };
    std::vector<int> gs;
    std::vector<f32> gw, zc, zg;
    u64 step_no = 0, finish_skipped = 0;
    bool api_ok = true;                   // has_cpu_work() agreed with pending_cpu() in every step
    std::function<void()> between;        // called between begin() and finish() when set (prefetch tests: the engine's pattern)
    // one MoE step through the tier manager (+ the GPU kernel for the VRAM part) against the reference
    Out step(Tiers& T, int ord, const std::vector<int>& ids, const std::vector<f32>& w, int ri, bool check = true) {
        Out o;
        const f32* r = rs[(size_t)ri].data();
        zc.assign((size_t)d.L, 99.0f);
        zg.assign((size_t)d.L, 0.0f);
        Timer t;
        T.begin(ord, ids.data(), w.data(), (int)ids.size(), gs, gw);
        o.us_begin = t.us();
        o.n_gpu = (int)gs.size();
        o.n_cpu = T.pending_cpu();
        api_ok &= T.has_cpu_work() == (o.n_cpu > 0) && gw.size() == gs.size();
        if (o.n_gpu > 0) {
            if (!slab) die("test: the tier manager returned VRAM slots without a slab");
            gpu::upload(r_dev, r, (size_t)d.L * sizeof(f32));
            int n = o.n_gpu;
            gpu::experts_run(slab, r_dev, z_dev, 1, &n, gs.data(), gw.data(), cfg.act_clamp);     // queued, like step 5
        }
        if (between) between();
        t.reset();
        // The engine (src/model/engine.cpp) calls finish() only if has_cpu_work() or no GPU pair came back. Every other
        // step without CPU work follows that pattern (finish skipped); the remaining ones call the optional finish().
        if (T.has_cpu_work() || o.n_gpu == 0 || (step_no++ & 1)) T.finish(r, zc.data());
        else { zc.assign((size_t)d.L, 0.0f); finish_skipped++; }
        o.us_finish = t.us();
        if (o.n_gpu > 0) gpu::download(zg.data(), z_dev, (size_t)d.L * sizeof(f32));
        if (T.pending_cpu() != 0) o.resident = false;
        for (int e : ids) if (T.tier_of(ord * cfg.n_experts + e) == Tiers::SSD) o.resident = false;
        if (!check) return o;
        std::vector<int> g;
        for (int e : ids) g.push_back(ord * cfg.n_experts + e);
        ensure(g, ri);
        std::vector<double> ref((size_t)d.L, 0.0);
        for (size_t i = 0; i < g.size(); i++) {
            const std::vector<double>& y = memo[(u64)g[i] * 16 + (u64)ri];
            for (int q = 0; q < d.L; q++) ref[(size_t)q] += (double)w[i] * y[(size_t)q];
        }
        double ma = 0, md = 0;
        for (int q = 0; q < d.L; q++) {
            const double dl = (double)zc[(size_t)q] + (double)zg[(size_t)q] - ref[(size_t)q];
            if (!(dl == dl)) { md = 1e30; break; }
            ma = std::max(ma, std::fabs(ref[(size_t)q]));
            md = std::max(md, std::fabs(dl));
        }
        o.err = ma == 0 ? (md == 0 ? 0.0 : 1e30) : md / ma;
        return o;
    }
};

// every expert in exactly one tier, slots unique and within range
static bool tables_ok(const Tiers& T, int* n_ram = nullptr, int* n_vram = nullptr) {
    std::vector<char> ru((size_t)T.n_ram_slots(), 0), vu((size_t)std::max(1, T.n_vram_slots()), 0);
    int nr = 0, nv = 0;
    bool ok = true;
    for (int g = 0; g < T.n_managed(); g++) {
        const Tiers::Tier t = T.tier_of(g);
        const int s = T.slot_of(g);
        if (t == Tiers::SSD) ok &= s == -1;
        else if (t == Tiers::RAM) { ok &= s >= 0 && s < T.n_ram_slots() && !ru[(size_t)s]; if (ok) ru[(size_t)s] = 1; nr++; }
        else { ok &= s >= 0 && s < T.n_vram_slots() && !vu[(size_t)s]; if (ok) vu[(size_t)s] = 1; nv++; }
    }
    if (n_ram) *n_ram = nr;
    if (n_vram) *n_vram = nv;
    return ok;
}

static std::vector<int> pick_distinct(Rng& g, int n_from, int k) {
    std::vector<int> v;
    while ((int)v.size() < k) {
        const int e = g.below(n_from);
        if (std::find(v.begin(), v.end(), e) == v.end()) v.push_back(e);
    }
    return v;
}
static std::vector<f32> rand_weights(Rng& g, int k) {
    std::vector<f32> w;
    double s = 0;
    for (int i = 0; i < k; i++) { w.push_back((f32)(0.02 + g.uni())); s += w.back(); }
    for (auto& x : w) x = (f32)(x / s * 3.16);
    return w;
}
static std::vector<int> experts_in(const Tiers& T, int ord, int n_exp, Tiers::Tier t) {
    std::vector<int> v;
    for (int e = 0; e < n_exp; e++) if (T.tier_of(ord * n_exp + e) == t) v.push_back(e);
    return v;
}

// ------------------------------------------------------------------------------------------------ reference self-test
static void test_reference(Harness& H) {
    Rng g(77);
    const int n_ord = std::min(2, H.cfg.n_moe);
    bool same = true, lit = true;
    double worst = 0;
    std::vector<u8> a(H.rec), b(H.rec);
    for (int i = 0; i < 4; i++) {
        const int gid = g.below(n_ord * H.cfg.n_experts);
        H.read_canonical(gid, a.data());
        const ExpertLoc& l = H.loc(gid);
        H.ck.read_bytes(l.shard, l.offset, H.rec, b.data());
        same &= a == b;
        if (i < 2) {
            std::vector<double> y1((size_t)H.d.L), y2((size_t)H.d.L);
            ref_expert(H.d, H.cfg.act_clamp, a.data(), H.rs[0].data(), y1.data());
            ref_expert_literal(H.d, H.cfg.act_clamp, a.data(), H.rs[0].data(), y2.data());
            double ma = 0, md = 0;
            for (int q = 0; q < H.d.L; q++) { ma = std::max(ma, std::fabs(y2[(size_t)q])); md = std::max(md, std::fabs(y1[(size_t)q] - y2[(size_t)q])); }
            worst = std::max(worst, md / std::max(ma, 1e-300));
            lit &= md <= 1e-9 * ma;
        }
    }
    report("reference reader: unbuffered bytes == Checkpoint::read_bytes", same);
    report("reference: block-scaled form == base.h mxfp4_weight form", lit, strf("(max rel diff %.1e)", worst));
}

// ------------------------------------------------------------------------------------------------ A: all tiers
struct Sizes { int n_ord, vramA, ramA, vramB, ramB; };

static bool do_perf_in_A = true;
static std::vector<u64> test_all_tiers(Harness& H, const Sizes& S, const std::string& usage_path) {
    const ModelConfig& c = H.cfg;
    const int K = c.top_k, NE = c.n_experts;
    DeleteFileW(widen(usage_path).c_str());
    TierOptions o;
    o.ram_bytes = (size_t)S.ramA * ((H.rec + 63) & ~(size_t)63);
    o.vram_slots = H.slab ? S.vramA : 0;
    o.usage_path = usage_path;
    o.n_moe = S.n_ord;
    Timer tc;
    Tiers T(H.ck, H.slab, *H.cpu, o);
    const double ms_ctor = tc.ms();
    const int NV = T.n_vram_slots(), NR = T.n_ram_slots(), N = T.n_managed();
    printf("config A: %d MoE ordinals = %d experts; VRAM %d slots, RAM %d records (%.2f GB, %s), constructor %.0f ms\n", S.n_ord, N, NV, NR,
           (double)o.ram_bytes / 1073741824.0, T.memory_locked() ? "pinned" : "NOT pinned", ms_ctor);
    printf("RESULT arena_commit_pin gb=%.2f ms=%.0f gb_per_s=%.1f pinned=%d est_20gb_s=%.1f\n", (double)o.ram_bytes / 1073741824.0, ms_ctor,
           (double)o.ram_bytes / 1073741824.0 / (ms_ctor * 1e-3), (int)T.memory_locked(), 20.0 / ((double)o.ram_bytes / 1073741824.0 / (ms_ctor * 1e-3)));
    report("A: no usage file -> usage_loaded() is false", !T.usage_loaded());
    T.load_initial();
    Tiers::Stats st = T.stats();
    const double mbps = (double)st.load_bytes / 1048576.0 / (st.ms_load * 1e-3);
    printf("RESULT load_initial experts=%llu gb=%.2f s=%.2f mb_per_s=%.0f (VRAM %d + RAM %d; reads %d in flight, %d I/O threads) est_24gb_s=%.1f\n",
           (unsigned long long)st.load_experts, (double)st.load_bytes / 1073741824.0, st.ms_load * 1e-3, mbps, NV, NR, o.load_inflight, o.io_threads,
           24.0 * 1024.0 / mbps);
    {   // placement without usage data: ascending id (the default; TierOptions::interleave: test_interleave)
        bool ok = true;
        for (int g = 0; g < N; g++) {
            const Tiers::Tier want = g < NV ? Tiers::VRAM : g < NV + NR ? Tiers::RAM : Tiers::SSD;
            ok &= T.tier_of(g) == want;
        }
        int nr, nv;
        ok &= tables_ok(T, &nr, &nv) && nr == std::min(NR, N - NV) && nv == std::min(NV, N);
        report("A: initial placement by ascending id, tables consistent", ok, strf("(%d VRAM, %d RAM, %d SSD)", nv, nr, N - nv - nr));
    }
    Rng g(1);
    double worst = 0;
    bool resident = true;
    auto run = [&](int ord, const std::vector<int>& ids, const std::vector<f32>& w, int ri) {
        Harness::Out r = H.step(T, ord, ids, w, ri);
        worst = std::max(worst, r.err);
        resident &= r.resident;
        return r;
    };
    auto take = [&](std::vector<int> v, int k, int skip = 0) {
        std::vector<int> o2;
        for (int i = 0; i < k && skip + i < (int)v.size(); i++) o2.push_back(v[(size_t)(skip + i)]);
        return o2;
    };
    // ---- pure-tier steps
    for (int ord = 0; ord < S.n_ord; ord++) {
        std::vector<int> ev = experts_in(T, ord, NE, Tiers::VRAM), er = experts_in(T, ord, NE, Tiers::RAM), es = experts_in(T, ord, NE, Tiers::SSD);
        if ((int)ev.size() >= K) {
            T.reset_stats();
            Harness::Out r = run(ord, take(ev, K, 3 % std::max(1, (int)ev.size() - K + 1)), rand_weights(g, K), 0);
            st = T.stats();
            report(strf("A: ordinal %d: step with all %d experts in VRAM", ord, K).c_str(), r.err <= 1e-4 && r.n_gpu == K && r.n_cpu == 0 && st.hits_vram == (u64)K && st.misses == 0,
                   strf("(rel err %.2e)", r.err));
        }
        if ((int)er.size() >= K) {
            T.reset_stats();
            Harness::Out r = run(ord, take(er, K, 5 % std::max(1, (int)er.size() - K + 1)), rand_weights(g, K), 1);
            st = T.stats();
            report(strf("A: ordinal %d: step with all %d experts in RAM", ord, K).c_str(), r.err <= 1e-4 && r.n_gpu == 0 && r.n_cpu == K && st.hits_ram == (u64)K && st.misses == 0,
                   strf("(rel err %.2e, finish %.0f us)", r.err, r.us_finish));
        }
        if ((int)es.size() >= K) {
            T.reset_stats();
            const std::vector<int> ids = take(es, K);
            const std::vector<f32> w = rand_weights(g, K);
            Harness::Out r = run(ord, ids, w, 2);
            st = T.stats();
            const bool ok1 = r.err <= 1e-4 && r.n_gpu == 0 && r.n_cpu == K && st.misses == (u64)K && st.hits_ram == 0 && st.bytes_read >= (u64)K * H.rec;
            report(strf("A: ordinal %d: step with all %d experts on SSD (misses)", ord, K).c_str(), ok1,
                   strf("(rel err %.2e, finish %.0f us, %llu evictions)", r.err, r.us_finish, (unsigned long long)st.evictions));
            T.reset_stats();
            r = run(ord, ids, w, 0);
            st = T.stats();
            report(strf("A: ordinal %d: the same step again is served from RAM", ord).c_str(), r.err <= 1e-4 && st.misses == 0 && st.hits_ram == (u64)K,
                   strf("(rel err %.2e, finish %.0f us)", r.err, r.us_finish));
        }
    }
    // ---- hit cost with a DRAM-cold arena: random residents of a multi-GB arena, steps back to back
    if (H.cpu->fast() && do_perf_in_A) {
        const int ord = S.n_ord - 1;
        std::vector<int> er = experts_in(T, ord, NE, Tiers::RAM);
        if ((int)er.size() >= 8 * K) {
            T.reset_stats();
            std::vector<double> fin, beg;
            for (int i = 0; i < 300; i++) {
                std::vector<int> ids;
                while ((int)ids.size() < K) { const int e = er[(size_t)g.below((int)er.size())]; if (std::find(ids.begin(), ids.end(), e) == ids.end()) ids.push_back(e); }
                Harness::Out r = H.step(T, ord, ids, rand_weights(g, K), i % 3, false);
                if (i >= 20) { fin.push_back(r.us_finish); beg.push_back(r.us_begin); }
            }
            st = T.stats();
            printf("RESULT hit_cost_%d RAM residents, DRAM-cold (%zu candidates = %.2f GB): finish median=%.0f us p90=%.0f us | begin median=%.2f us | misses=%llu\n", K, er.size(),
                   (double)er.size() * (double)H.rec / 1073741824.0, median(fin), pct(fin, 0.9), median(beg), (unsigned long long)st.misses);
        }
    }
    // ---- mixed random steps over everything (some skew so that hits and misses both occur)
    {
        T.reset_stats();
        const double w0 = worst;
        worst = 0;
        const int steps = H.cpu->fast() ? 60 : 200;
        bool tabs = true;
        for (int s = 0; s < steps; s++) {
            const int ord = g.below(S.n_ord);
            const int k = (s % 7 == 6) ? 1 + g.below(K) : K;
            run(ord, pick_distinct(g, NE, k), rand_weights(g, k), s % 3);
            if (s % 10 == 9) tabs &= tables_ok(T);
        }
        st = T.stats();
        report("A: mixed random steps across VRAM / RAM / SSD", worst <= 1e-4 && tabs && st.hits_ram > 0 && st.misses > 0 && (st.hits_vram > 0 || !H.slab),
               strf("(%d steps, max rel err %.2e; %llu VRAM hits, %llu RAM hits, %llu misses, %llu evictions)", steps, worst, (unsigned long long)st.hits_vram,
                    (unsigned long long)st.hits_ram, (unsigned long long)st.misses, (unsigned long long)st.evictions));
        worst = std::max(worst, w0);
    }
    // ---- degenerate steps: k = 0, duplicated ids (in VRAM, in RAM, missing)
    {
        std::vector<int> none;
        std::vector<f32> wn;
        Harness::Out r0 = run(0, none, wn, 0);
        bool z0 = true;
        for (f32 v : H.zc) z0 &= v == 0.0f;
        report("A: k = 0 gives z_cpu = 0 and no GPU pair", r0.err == 0 && r0.n_gpu == 0 && r0.n_cpu == 0 && z0);
        const int ord = S.n_ord - 1;
        std::vector<int> ev = experts_in(T, 0, NE, Tiers::VRAM), er = experts_in(T, ord, NE, Tiers::RAM), es = experts_in(T, ord, NE, Tiers::SSD);
        if (!ev.empty()) {
            std::vector<int> ids;
            for (int i = 0; i < K; i++) ids.push_back(ev[(size_t)(i % 2)]);
            Harness::Out r = run(0, ids, rand_weights(g, K), 1);
            report("A: duplicated ids, all in VRAM", r.err <= 1e-4 && r.n_gpu == K, strf("(rel err %.2e)", r.err));
        }
        if (er.size() >= 2 && es.size() >= 2) {
            std::vector<int> ids = {es[0], er[0], es[0], er[1], er[0], es[1], es[0], es[1]};
            ids.resize((size_t)std::min(K, (int)ids.size()));
            T.reset_stats();
            Harness::Out r = run(ord, ids, rand_weights(g, (int)ids.size()), 2);
            st = T.stats();
            report("A: duplicated ids across RAM and SSD (a duplicated miss is read once)", r.err <= 1e-4 && st.misses <= 2 && st.misses >= 1,
                   strf("(rel err %.2e, %llu misses for %d ids)", r.err, (unsigned long long)st.misses, (int)ids.size()));
        }
    }
    // ---- rebalance: make RAM experts clearly hot, they must move to VRAM and the displaced ones must stay available
    if (H.slab && NV > 0) {
        const int ord = S.n_ord - 1;
        std::vector<int> er = experts_in(T, ord, NE, Tiers::RAM);
        const int nh = std::min(K, (int)er.size());
        std::vector<int> hot = take(er, nh);
        const std::vector<f32> w = rand_weights(g, nh);
        for (int i = 0; i < 5000; i++) {                 // until every hot expert is far above every other expert
            run(ord, hot, w, i % 3);
            f32 minhot = 1e30f, maxo = 0;
            for (int e : hot) minhot = std::min(minhot, T.heat_of(ord * NE + e));
            for (int gg = 0; gg < N; gg++)
                if (gg / NE != ord || std::find(hot.begin(), hot.end(), gg % NE) == hot.end()) maxo = std::max(maxo, T.heat_of(gg));
            if (i >= 11 && minhot > 2.0f * maxo + 8.0f) break;
        }
        report("A: rebalance(0) does nothing", T.rebalance(0) == 0);
        std::vector<int> vr_before;
        for (int gg = 0; gg < N; gg++) if (T.tier_of(gg) == Tiers::VRAM) vr_before.push_back(gg);
        T.reset_stats();
        const int want = std::min(nh, 4);
        const int m1 = T.rebalance(want);
        st = T.stats();
        int promoted = 0, displaced_ram = 0, displaced = 0;
        for (int e : hot) promoted += T.tier_of(ord * NE + e) == Tiers::VRAM;
        for (int gg : vr_before) if (T.tier_of(gg) != Tiers::VRAM) { displaced++; displaced_ram += T.tier_of(gg) == Tiers::RAM; }
        int nr, nv;
        const bool tabs = tables_ok(T, &nr, &nv);
        report("A: rebalance promotes the hot RAM experts, displaced ones stay in RAM", m1 == want && promoted == want && displaced == want && displaced_ram == want && tabs && nv == NV,
               strf("(%d moves, %.2f ms per move)", m1, st.ms_rebalance / std::max(1, m1)));
        printf("RESULT rebalance_move_ms=%.2f (from_record + 3.3 MB download + 3.3 MB upload + to_record)\n", st.ms_rebalance / std::max(1, m1));
        const double w0 = worst;
        worst = 0;
        Harness::Out r1 = run(ord, hot, w, 0);                               // promoted + not yet promoted
        std::vector<int> disp;
        for (int gg : vr_before) if (T.tier_of(gg) == Tiers::RAM) disp.push_back(gg);
        // displaced experts (now RAM records produced from VRAM downloads), ordinal by ordinal
        for (int o2 = 0; o2 < S.n_ord; o2++) {
            std::vector<int> ids;
            for (int gg : disp) if (gg / NE == o2 && (int)ids.size() < K) ids.push_back(gg % NE);
            if (!ids.empty()) run(o2, ids, rand_weights(g, (int)ids.size()), 1);
        }
        int m2 = 0;                                                          // until the hysteresis stops it
        for (int guard = 0; guard < 4 * NV + 8; guard++) { const int m = T.rebalance(16); m2 += m; if (m == 0) break; }
        f32 maxram = 0, minvram = 1e30f;                                     // fixed point: nothing left that is "clearly hotter"
        for (int gg = 0; gg < N; gg++) {
            if (T.tier_of(gg) == Tiers::RAM) maxram = std::max(maxram, T.heat_of(gg));
            if (T.tier_of(gg) == Tiers::VRAM) minvram = std::min(minvram, T.heat_of(gg));
        }
        const bool fixed = maxram <= o.promote_ratio * minvram + o.promote_margin * 1.001f;
        Harness::Out r2 = run(ord, hot, w, 2);
        const int m3 = T.rebalance(64);
        {
            std::vector<double> t;
            int mv = 0;
            for (int i = 0; i < 50; i++) { Timer tm; mv += T.rebalance(1); t.push_back(tm.us()); }
            printf("RESULT rebalance_noop_us median=%.1f (a rebalance(1) call that finds nothing to move; %d RAM + %d VRAM slots scanned; %d moves)\n",
                   median(t), NR, NV, mv);
        }
        report("A: rebalance converges; steps on promoted and displaced experts", worst <= 1e-4 && r1.n_gpu == want && r2.n_gpu == nh && fixed && m3 == 0 && tables_ok(T),
               strf("(max rel err %.2e; %d further moves until hottest RAM %.1f <= %.1f * coldest VRAM %.1f + %.0f)", worst, m2, (double)maxram,
                    (double)o.promote_ratio, (double)minvram, (double)o.promote_margin));
        worst = std::max(worst, w0);
    } else printf("A: rebalance NOT TESTED (no VRAM tier in this run)\n");

    report("A: every routed expert is resident after finish()", resident);
    report("A: has_cpu_work() consistent; finish() skipped after VRAM-only steps", H.api_ok && (H.finish_skipped > 0 || !H.slab),
           strf("(%llu steps without finish())", (unsigned long long)H.finish_skipped));
    report("A: all steps within 1e-4 of the scalar reference", worst <= 1e-4, strf("(max rel err %.2e)", worst));
    // ---- usage persistence: save, then the totals must come back
    T.save_usage();
    std::vector<u64> totals((size_t)N);
    u64 sum = 0;
    for (int gg = 0; gg < N; gg++) { totals[(size_t)gg] = T.total_of(gg); sum += totals[(size_t)gg]; }
    report("A: usage totals count every routed id", sum > 0, strf("(%llu uses recorded)", (unsigned long long)sum));
    return totals;
}

// ------------------------------------------------------------------------------------------------ B: usage file + eviction churn
static void test_usage_and_churn(Harness& H, const Sizes& S, const std::string& usage_path, const std::vector<u64>& totals) {
    const ModelConfig& c = H.cfg;
    const int K = c.top_k, NE = c.n_experts;
    const size_t stride = (H.rec + 63) & ~(size_t)63;
    TierOptions o;
    o.ram_bytes = (size_t)S.ramB * stride;
    o.vram_slots = H.slab ? S.vramB : 0;
    o.usage_path = usage_path;
    o.n_moe = S.n_ord;
    {
        Tiers T(H.ck, H.slab, *H.cpu, o);
        const int N = T.n_managed(), NV = T.n_vram_slots(), NR = T.n_ram_slots();
        printf("config B: %d experts; VRAM %d slots, RAM %d records (arena much smaller than the working set)\n", N, NV, NR);
        bool same = T.usage_loaded();
        for (int g = 0; g < N; g++) same &= T.total_of(g) == totals[(size_t)g];
        bool prior = true;
        for (int g = 0; g < N; g++) prior &= (T.heat_of(g) > 0) == (totals[(size_t)g] > 0);
        report("B: usage file loaded, totals identical, heat prior follows them", same && prior);
        T.load_initial();
        // expected placement: descending total, ties by ascending id
        std::vector<int> order((size_t)N);
        for (int g = 0; g < N; g++) order[(size_t)g] = g;
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return totals[(size_t)a] > totals[(size_t)b]; });
        bool ok = true;
        for (int i = 0; i < N; i++) {
            const Tiers::Tier want = i < NV ? Tiers::VRAM : i < NV + NR ? Tiers::RAM : Tiers::SSD;
            ok &= T.tier_of(order[(size_t)i]) == want;
        }
        report("B: initial placement by descending usage (hottest in VRAM, next in RAM)", ok && tables_ok(T),
               strf("(hottest expert %d with %llu uses)", order[0], (unsigned long long)totals[(size_t)order[0]]));

        // ---- churn: uniform routing over all experts with an arena of NR records
        Rng g(9);
        T.reset_stats();
        double worst = 0;
        bool resident = true, tabs = true;
        const int steps = H.cpu->fast() ? 70 : 300;
        for (int s = 0; s < steps; s++) {
            const int ord = g.below(S.n_ord);
            std::vector<int> ids = pick_distinct(g, NE, K);
            if (s % 5 == 4 && s > 0) {                      // half of the step repeats experts that were just used
                std::vector<int> er = experts_in(T, ord, NE, Tiers::RAM);
                for (int i = 0; i < K / 2 && i < (int)er.size(); i++)
                    if (std::find(ids.begin(), ids.end(), er[(size_t)i]) == ids.end()) ids[(size_t)i] = er[(size_t)i];
            }
            Harness::Out r = H.step(T, ord, ids, rand_weights(g, K), s % 3);
            worst = std::max(worst, r.err);
            resident &= r.resident;
            int nr = 0;
            if (s % 8 == 7) { tabs &= tables_ok(T, &nr) && nr <= NR; if (H.slab) T.rebalance(1); }
        }
        Tiers::Stats st = T.stats();
        report("B: eviction churn (arena << working set) stays correct", worst <= 1e-4 && resident && tabs && st.evictions > (u64)NR && st.misses > (u64)NR,
               strf("(%d steps, max rel err %.2e; %llu misses, %llu evictions, %llu RAM hits, %llu VRAM hits, %llu promotions)", steps, worst,
                    (unsigned long long)st.misses, (unsigned long long)st.evictions, (unsigned long long)st.hits_ram, (unsigned long long)st.hits_vram,
                    (unsigned long long)st.promotions));
        printf("B: churn stats: per miss io %.2f ms, convert %.3f ms; eval total %.1f ms; engine waited %.1f ms; begin %.1f us/step\n",
               st.ms_io / std::max<u64>(1, st.misses), st.ms_convert / std::max<u64>(1, st.misses), st.ms_eval, st.ms_wait, st.ms_begin * 1e3 / std::max<u64>(1, st.steps));
        T.save_usage();
        u64 s0 = 0, s1 = 0;
        for (int g2 = 0; g2 < N; g2++) { s0 += totals[(size_t)g2]; s1 += T.total_of(g2); }
        report("B: totals keep counting on top of the loaded file", s1 == s0 + st.hits_ram + st.hits_vram + st.misses);
    }
    // ---- a damaged / foreign usage file is ignored
    {
        HANDLE h = CreateFileW(widen(usage_path).c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) die("test: cannot reopen the usage file");
        LARGE_INTEGER sz;
        GetFileSizeEx(h, &sz);
        std::vector<u8> buf((size_t)sz.QuadPart);
        DWORD got = 0;
        ReadFile(h, buf.data(), (DWORD)buf.size(), &got, nullptr);
        CloseHandle(h);
        auto write = [&](const std::string& p, const std::vector<u8>& b) {
            HANDLE w = CreateFileW(widen(p).c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
            DWORD put = 0;
            WriteFile(w, b.data(), (DWORD)b.size(), &put, nullptr);
            CloseHandle(w);
        };
        TierOptions o2 = o;
        o2.vram_slots = 0;
        o2.ram_bytes = (size_t)K * stride;
        o2.lock_memory = false;
        o2.verbose = false;
        std::vector<u8> bad = buf;
        bad[24] ^= 0x01;                                   // checkpoint identity
        o2.usage_path = usage_path + ".bad1";
        write(o2.usage_path, bad);
        bool ok;
        { Tiers T(H.ck, nullptr, *H.cpu, o2); ok = !T.usage_loaded() && T.total_of(0) == 0; }
        DeleteFileW(widen(o2.usage_path).c_str());
        bad = buf;
        bad.resize(bad.size() - 8);                        // truncated
        o2.usage_path = usage_path + ".bad2";
        write(o2.usage_path, bad);
        { Tiers T(H.ck, nullptr, *H.cpu, o2); ok &= !T.usage_loaded(); }
        DeleteFileW(widen(o2.usage_path).c_str());
        // the intact file serves a different number of managed ordinals as well (it stores every ordinal)
        o2.usage_path = usage_path;
        o2.n_moe = 1;
        {
            Tiers T(H.ck, nullptr, *H.cpu, o2);
            ok &= T.usage_loaded();
            T.save_usage();                                // must not lose the counts of the ordinals it does not manage
        }
        o2.n_moe = S.n_ord;
        u64 sum = 0, sum_file = 0;
        { Tiers T(H.ck, nullptr, *H.cpu, o2); ok &= T.usage_loaded(); for (int g2 = 0; g2 < T.n_managed(); g2++) sum += T.total_of(g2); }
        for (size_t i = 32; i + 8 <= buf.size() && i < 32 + (size_t)S.n_ord * NE * 8; i += 8) { u64 v; memcpy(&v, buf.data() + i, 8); sum_file += v; }
        report("B: foreign / truncated usage files are ignored; a valid one survives a partial manager", ok && sum == sum_file);
    }
}

// ------------------------------------------------------------------------------------------------ P10: interleaved first placement
// TierOptions::interleave: without a usage file, rank of g = o * NE + e is e * n_ord + o, so every ordinal gets the same
// share (+-1) of VRAM and RAM. With a usage file, the ties of the totals follow the same order.
static void test_interleave(Harness& H, const Sizes& S) {
    const ModelConfig& c = H.cfg;
    TierOptions o;
    o.ram_bytes = (size_t)S.ramB * ((H.rec + 63) & ~(size_t)63);
    o.vram_slots = H.slab ? S.vramB : 0;
    o.n_moe = S.n_ord;
    o.verbose = false;
    o.lock_memory = false;
    o.interleave = true;
    Tiers T(H.ck, H.slab, *H.cpu, o);
    T.load_initial();
    const int N = T.n_managed(), NV = T.n_vram_slots(), NR = T.n_ram_slots();
    bool ok = true;
    std::vector<int> per_v((size_t)S.n_ord, 0), per_r((size_t)S.n_ord, 0);
    for (int g = 0; g < N; g++) {
        const int rank = (g % c.n_experts) * S.n_ord + g / c.n_experts;
        const Tiers::Tier want = rank < NV ? Tiers::VRAM : rank < NV + NR ? Tiers::RAM : Tiers::SSD;
        ok &= T.tier_of(g) == want;
        per_v[(size_t)(g / c.n_experts)] += T.tier_of(g) == Tiers::VRAM;
        per_r[(size_t)(g / c.n_experts)] += T.tier_of(g) == Tiers::RAM;
    }
    for (int i = 0; i < S.n_ord; i++) ok &= std::abs(per_v[(size_t)i] - per_v[0]) <= 1 && std::abs(per_r[(size_t)i] - per_r[0]) <= 1;
    ok &= tables_ok(T);
    Rng g(99);
    double worst = 0;
    for (int s = 0; s < 6; s++) {
        const int ord = s % S.n_ord;
        const std::vector<int> ids = pick_distinct(g, c.n_experts, c.top_k);
        worst = std::max(worst, H.step(T, ord, ids, rand_weights(g, c.top_k), s % 3).err);
    }
    report("P10: interleaved first placement (TierOptions::interleave), steps exact", ok && worst <= 1e-4,
           strf("(%d VRAM + %d RAM of %d; VRAM per ordinal %d / %d, RAM per ordinal %d / %d; max rel err %.2e)", NV, NR, N, per_v[0],
                per_v[(size_t)S.n_ord - 1], per_r[0], per_r[(size_t)S.n_ord - 1], worst));
}

// ------------------------------------------------------------------------------------------------ C: minimal arena, no VRAM tier
static void test_min_arena(Harness& H) {
    const ModelConfig& c = H.cfg;
    const int K = c.top_k, NE = c.n_experts;
    TierOptions o;
    o.ram_bytes = (size_t)K * ((H.rec + 63) & ~(size_t)63) + 100;       // exactly top_k records
    o.n_moe = 1;
    o.lock_memory = false;
    o.verbose = false;
    o.miss_streaming = true;
    Tiers T(H.ck, nullptr, *H.cpu, o);
    Rng g(31);
    double worst = 0;
    bool ok = T.n_ram_slots() == K && T.n_vram_slots() == 0 && !T.memory_locked();
    std::vector<int> prev;
    for (int s = 0; s < 12; s++) {
        std::vector<int> ids = pick_distinct(g, NE, K);
        if (s % 3 == 2) for (int i = 0; i < K / 2; i++) if (std::find(ids.begin(), ids.end(), prev[(size_t)i]) == ids.end()) ids[(size_t)i] = prev[(size_t)i];
        Harness::Out r = H.step(T, 0, ids, rand_weights(g, K), s % 3);
        worst = std::max(worst, r.err);
        ok &= r.resident && r.n_gpu == 0 && tables_ok(T);
        prev = ids;
    }
    ok &= T.rebalance(4) == 0;
    Tiers::RefillPlan none = T.refill_plan(-1);                    // the refill after an ingestion pass runs without a slab too
    ok &= T.refill_step(none) == 0;
    T.refill_done();
    Tiers::Stats st = T.stats();
    report("C: arena of exactly top_k records, no VRAM tier, pageable, streaming conversion", ok && worst <= 1e-4 && st.misses >= (u64)K,
           strf("(max rel err %.2e; %llu misses, %llu evictions)", worst, (unsigned long long)st.misses, (unsigned long long)st.evictions));
}

// ------------------------------------------------------------------------------------------------ D: pinning refused by the OS
static void test_lock_failure(Harness& H) {
    const ModelConfig& c = H.cfg;
    const int K = c.top_k, NE = c.n_experts;
    TierOptions o;
    // big enough that the default working-set quota (a few hundred KB) cannot cover it, also for the tiny model
    o.ram_bytes = std::max((size_t)K * ((H.rec + 63) & ~(size_t)63), (size_t)48 << 20);
    o.n_moe = 1;
    o.lock_memory = true;
    o.debug_no_ws_grow = true;         // the quota is not raised -> VirtualLock fails for real
    o.lock_fallback_shrink = false;    // this test exercises the old pageable fallback (opt-in)
    o.verbose = false;
    Tiers T(H.ck, nullptr, *H.cpu, o);
    Rng g(77);
    double worst = 0;
    bool ok = true;
    for (int s = 0; s < 3; s++) {
        Harness::Out r = H.step(T, 0, pick_distinct(g, NE, K), rand_weights(g, K), s);
        worst = std::max(worst, r.err);
        ok &= r.resident && tables_ok(T);
    }
    // a tiny model's arena (a few KB) fits the default quota and is locked anyway; the refusal needs a real arena
    const bool must_fail = (size_t)T.n_ram_slots() * H.rec >= ((size_t)16 << 20);
    report("D: VirtualLock refused -> arena stays pageable, results unchanged", (!T.memory_locked() || !must_fail) && ok && worst <= 1e-4,
           strf("(locked = %d%s, max rel err %.2e)", (int)T.memory_locked(), must_fail ? "" : "; arena too small to make the OS refuse", worst));
}

// ------------------------------------------------------------------------------------------------ arena pinning, ranked rows, VRAM shrink / grow, usage file v2
// VirtualLock refuses part of the arena: the pinned prefix becomes a smaller arena (no page touching)
static void test_lock_shrink(Harness& H) {
    const ModelConfig& c = H.cfg;
    const int K = c.top_k, NE = c.n_experts;
    const size_t stride = (H.rec + 63) & ~(size_t)63;
    TierOptions o;
    o.ram_bytes = std::max((size_t)(3 * K) * stride, (size_t)96 << 20);
    o.n_moe = 1;
    o.verbose = false;
    o.debug_lock_limit = std::max((size_t)(K + 2) * stride, (size_t)32 << 20);    // VirtualLock "fails" beyond this
    o.debug_lock_limit = (o.debug_lock_limit + ((size_t)32 << 20) - 1) / ((size_t)32 << 20) * ((size_t)32 << 20);
    const int want = (int)std::min<size_t>(o.ram_bytes / stride, (size_t)NE);
    Tiers T(H.ck, nullptr, *H.cpu, o);
    Rng g(78);
    double worst = 0;
    bool ok = true;
    for (int s = 0; s < 6; s++) {
        Harness::Out r = H.step(T, 0, pick_distinct(g, NE, K), rand_weights(g, K), s % 3);
        worst = std::max(worst, r.err);
        ok &= tables_ok(T);
    }
    const bool reduced = (size_t)T.n_ram_slots() * stride <= o.debug_lock_limit && T.n_ram_slots() >= K && T.memory_locked();
    report("D2: part of the arena cannot be pinned -> smaller pinned arena", (reduced || want * stride <= o.debug_lock_limit) && ok && worst <= 1e-4,
           strf("(%d of %d records kept, locked %d, %llu reduced, max rel err %.2e)", T.n_ram_slots(), want, (int)T.memory_locked(),
                (unsigned long long)T.stats().arena_reduced, worst));
}

// D5: Windows refuses the arena itself (no page file, or a small one: error 1455): a smaller arena, same results.
static void test_commit_limit(Harness& H) {
    const ModelConfig& c = H.cfg;
    const int K = c.top_k, NE = c.n_experts;
    const size_t stride = (H.rec + 63) & ~(size_t)63;
    TierOptions o;
    o.ram_bytes = (size_t)NE * stride;
    o.n_moe = 1;
    o.verbose = false;
    o.lock_memory = false;
    o.debug_commit_limit = std::max((size_t)(K + 2) * stride, o.ram_bytes * 6 / 10);
    Tiers T(H.ck, nullptr, *H.cpu, o);
    Rng g(80);
    double worst = 0;
    bool ok = true;
    for (int s = 0; s < 6; s++) {
        Harness::Out r = H.step(T, 0, pick_distinct(g, NE, K), rand_weights(g, K), s % 3);
        worst = std::max(worst, r.err);
        ok &= tables_ok(T);
    }
    const int n = T.n_ram_slots();
    report("D5: the arena is refused (no page file) -> smaller arena", ok && worst <= 1e-4 && n >= K && (size_t)n * stride <= o.debug_commit_limit && n < NE,
           strf("(%d of %d records, max rel err %.2e)", n, NE, worst));
}

// The failure that comes FIRST when physical memory is short is a refused working-set quota, not a
// VirtualLock inside the arena (what D2 emulates). D3: the quota is "refused" above a limit -> the request is stepped down,
// VirtualLock really stops at the granted quota, and the pinned prefix is the arena (no pageable arena, no page touching).
static void test_lock_quota(Harness& H) {
    const ModelConfig& c = H.cfg;
    const int K = c.top_k, NE = c.n_experts;
    const size_t stride = (H.rec + 63) & ~(size_t)63;
    TierOptions o;
    o.ram_bytes = std::max((size_t)(4 * K) * stride, (size_t)384 << 20);
    o.n_moe = 1;
    o.verbose = false;
    o.debug_ws_limit = std::max((size_t)(K + 2) * stride, (size_t)128 << 20);
    const int want = (int)std::min<size_t>(o.ram_bytes / stride, (size_t)NE);
    Tiers T(H.ck, nullptr, *H.cpu, o);
    Rng g(79);
    double worst = 0;
    bool ok = true;
    for (int s = 0; s < 6; s++) {
        Harness::Out r = H.step(T, 0, pick_distinct(g, NE, K), rand_weights(g, K), s % 3);
        worst = std::max(worst, r.err);
        ok &= tables_ok(T);
    }
    // real arenas: reduced and pinned; a tiny model's arena fits the granted quota whole (nothing to reduce)
    const bool small = (size_t)want * stride <= o.debug_ws_limit;
    const bool reduced = T.n_ram_slots() < want && T.n_ram_slots() >= K && T.stats().arena_reduced == (u64)(want - T.n_ram_slots());
    report("D3: working-set quota refused -> stepped down, smaller pinned arena", T.memory_locked() && (reduced || small) && ok && worst <= 1e-4,
           strf("(%d of %d records kept, locked %d, %llu reduced, max rel err %.2e)", T.n_ram_slots(), want, (int)T.memory_locked(),
                (unsigned long long)T.stats().arena_reduced, worst));
}

// D4: nothing can be pinned (the quota is not raised at all, as when the system refuses every request): with the DEFAULT
// options the manager must stop with a message and must NOT fall back to the pageable arena whose pages are touched.
// die() ends the process, so the case runs in a child: this executable with --lock-die-child.
static int lock_die_child(const Checkpoint& ck, CpuExperts& cpu) {
    const ModelConfig& c = ck.cfg;
    TierOptions o;
    o.ram_bytes = std::max((size_t)c.top_k * ((expert_bytes(c) + 63) & ~(size_t)63), (size_t)48 << 20);
    o.n_moe = 1;
    o.lock_memory = true;
    o.debug_no_ws_grow = true;         // VirtualLock fails for real, from the staging buffers on
    o.verbose = true;
    Tiers T(ck, nullptr, cpu, o);      // must not return
    printf("CHILD-ALIVE locked=%d slots=%d\n", (int)T.memory_locked(), T.n_ram_slots());
    return 0;
}
static void test_lock_die(const std::string& dir) {
    wchar_t self[2048];
    const DWORD n = GetModuleFileNameW(nullptr, self, 2048);
    const std::string errp = exe_dir() + "/c3_rev_t_tier_d4.err", outp = exe_dir() + "/c3_rev_t_tier_d4.out";
    SECURITY_ATTRIBUTES sa = {sizeof sa, nullptr, TRUE};
    HANDLE he = CreateFileW(widen(errp).c_str(), GENERIC_WRITE, FILE_SHARE_READ, &sa, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    HANDLE ho = CreateFileW(widen(outp).c_str(), GENERIC_WRITE, FILE_SHARE_READ, &sa, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    std::wstring cmd = L"\"" + std::wstring(self, n) + L"\" --lock-die-child --no-gpu --ckpt \"" + widen(dir) + L"\"";
    STARTUPINFOW si;
    memset(&si, 0, sizeof si);
    si.cb = sizeof si;
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdError = he; si.hStdOutput = ho; si.hStdInput = INVALID_HANDLE_VALUE;
    PROCESS_INFORMATION pi;
    DWORD code = 0;
    bool ran = false;
    if (he != INVALID_HANDLE_VALUE && ho != INVALID_HANDLE_VALUE && CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi)) {
        ran = WaitForSingleObject(pi.hProcess, 120000) == WAIT_OBJECT_0 && GetExitCodeProcess(pi.hProcess, &code);
        if (!ran) TerminateProcess(pi.hProcess, 99);
        CloseHandle(pi.hProcess);
        CloseHandle(pi.hThread);
    }
    if (he != INVALID_HANDLE_VALUE) CloseHandle(he);
    if (ho != INVALID_HANDLE_VALUE) CloseHandle(ho);
    auto slurp = [](const std::string& p) {
        std::string s;
        FILE* f = _wfopen(widen(p).c_str(), L"rb");
        if (f) { char buf[4096]; size_t k; while ((k = fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, k); fclose(f); }
        return s;
    };
    const std::string e = slurp(errp), ou = slurp(outp);
    const bool msg = e.find("cannot pin the RAM arena") != std::string::npos;
    const bool pageable = e.find("stays pageable") != std::string::npos || ou.find("CHILD-ALIVE") != std::string::npos;
    report("D4: nothing can be pinned, default options -> stops with a message, no pageable arena", ran && code != 0 && msg && !pageable,
           strf("(child ran %d, exit code %lu, message %d, pageable fallback %d)", (int)ran, code, (int)msg, (int)pageable));
    DeleteFileW(widen(errp).c_str());
    DeleteFileW(widen(outp).c_str());
}

// conversation counts: add_counts(conversation) joins the CURRENT conversation (a prompt fed by a batched
// ingestion and continued through begin() is ONE conversation, an expert used by both counts once), conversation_abort()
// takes a conversation back, and a periodic save that cannot write its file is not fatal.
static void test_conv_counts(Harness& H, const std::string& path) {
    const ModelConfig& c = H.cfg;
    const int K = c.top_k, NE = c.n_experts;
    TierOptions o;
    o.ram_bytes = (size_t)(K + 4) * ((H.rec + 63) & ~(size_t)63);
    o.n_moe = 1;
    o.usage_path = path;
    o.verbose = false;
    o.lock_memory = false;
    DeleteFileW(widen(path).c_str());
    Tiers T(H.ck, nullptr, *H.cpu, o);
    T.load_initial();
    Rng g(41);
    bool ok = true;
    // conversation 1: a "prompt" through add_counts, then two routed steps that reuse some of its experts
    std::vector<int> a = pick_distinct(g, NE, K), b = a;
    b[0] = (a[0] + 1) % NE;
    while (std::find(a.begin(), a.end(), b[0]) != a.end()) b[0] = (b[0] + 1) % NE;      // b = a with one other expert
    std::vector<u32> counts((size_t)T.n_managed(), 0);
    for (int e : a) counts[(size_t)e] = 3;
    T.add_counts(counts.data(), 3, true);
    H.step(T, 0, b, rand_weights(g, K), 0, false);
    H.step(T, 0, a, rand_weights(g, K), 1, false);
    ok &= T.conversations() == 1;
    for (int e : a) ok &= T.conv_of(e) == 1 && T.total_of(e) == (u64)(3 + (e == a[0] ? 1 : 2));
    ok &= T.conv_of(b[0]) == 1 && T.total_of(b[0]) == 1;
    T.conversation_end();
    // conversation 2, aborted: uses stay, conversation counts are taken back
    std::vector<int> d = pick_distinct(g, NE, K);
    std::vector<u64> cv0, tot0;
    for (int e : d) { cv0.push_back(T.conv_of(e)); tot0.push_back(T.total_of(e)); }
    H.step(T, 0, d, rand_weights(g, K), 2, false);
    ok &= T.conversations() == 2;
    T.conversation_abort();
    ok &= T.conversations() == 1;
    for (size_t i = 0; i < d.size(); i++) ok &= T.conv_of(d[i]) == cv0[i] && T.total_of(d[i]) == tot0[i] + 1;
    // conversation 2 again, counted; add_counts without `conversation` adds uses only
    H.step(T, 0, d, rand_weights(g, K), 2, false);
    std::fill(counts.begin(), counts.end(), 0u);
    const int lone = b[0];
    counts[(size_t)lone] = 5;
    T.add_counts(counts.data(), 1, false);
    ok &= T.conversations() == 2 && T.conv_of(lone) == 1 + (std::find(d.begin(), d.end(), lone) != d.end() ? 1 : 0);
    for (size_t i = 0; i < d.size(); i++) ok &= T.conv_of(d[i]) == cv0[i] + 1;
    T.conversation_end();
    // a save that cannot write (the temporary file is held open without sharing): not fatal, the next one works
    const std::string tmp = path + ".tmp";
    HANDLE hold = CreateFileW(widen(tmp).c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    const bool refused = hold != INVALID_HANDLE_VALUE && !T.save_usage(false);
    if (hold != INVALID_HANDLE_VALUE) CloseHandle(hold);
    const bool saved = T.save_usage(false);
    bool reread = false;
    {
        Tiers T2(H.ck, nullptr, *H.cpu, o);
        reread = T2.usage_loaded() && T2.conversations() == 2;
        for (int e : a) reread &= T2.conv_of(e) == T.conv_of(e) && T2.total_of(e) == T.total_of(e);
    }
    // U3: two processes at work on one file: whoever saves last keeps what the other has added. A file that somebody holds at the start
    // is waited for; held for longer, the run starts without it and leaves it alone
    {
        bool both = true, waited = false, left = false;
        std::vector<u64> t0;
        {
            Tiers A(H.ck, nullptr, *H.cpu, o), B(H.ck, nullptr, *H.cpu, o);
            for (int e = 0; e < NE; e++) t0.push_back(A.total_of(e));
            std::vector<u32> x((size_t)A.n_managed(), 0);
            x[0] = 7; x[1] = 1;
            A.add_counts(x.data(), 1, true);
            x[0] = 2; x[1] = 0;
            B.add_counts(x.data(), 1, true);
            both = A.save_usage(false) && B.save_usage(false) && B.save_usage(false);
            A.add_counts(x.data(), 1, false);
            both &= A.save_usage(false);
        }
        HANDLE h = CreateFileW(widen(path).c_str(), GENERIC_READ, 0, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        std::thread go([&] { Sleep(200); CloseHandle(h); });
        {
            Tiers C(H.ck, nullptr, *H.cpu, o);
            waited = C.usage_loaded();
            both &= C.conversations() == 4 && C.total_of(0) == t0[0] + 11 && C.total_of(1) == t0[1] + 1 && C.total_of(2) == t0[2];
        }
        go.join();
        h = CreateFileW(widen(path).c_str(), GENERIC_READ, 0, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        {
            Tiers C(H.ck, nullptr, *H.cpu, o);
            CloseHandle(h);
            left = !C.usage_loaded() && C.save_usage(false);
        }
        Tiers E(H.ck, nullptr, *H.cpu, o);
        left &= E.usage_loaded() && E.conversations() == 4;
        report("U3: the usage file of two processes; one that is held at the start", both && waited && left,
               strf("(both kept %d, waited for %d, left alone %d)", (int)both, (int)waited, (int)left));
    }
    report("U2: add_counts joins the current conversation; conversation_abort; non-fatal save", ok && refused && saved && reread,
           strf("(counts %d, blocked save refused %d, next save %d, file re-read %d)", (int)ok, (int)refused, (int)saved, (int)reread));
    DeleteFileW(widen(path).c_str());
    DeleteFileW(widen(tmp).c_str());
}

// begin_ranked / finish_y: every non-VRAM row of every step is BIT-IDENTICAL to canon::eval_canonical of
// the canonical record, every VRAM row (gpu::experts_run_y) too, whatever the tier (RAM hit, SSD miss, prefetched read
// taken over in flight, duplicate of a miss), and the rank-order sum of the rows matches the double reference.
static void test_ranked(Harness& H, const Sizes& S) {
    const ModelConfig& c = H.cfg;
    const int K = c.top_k, NE = c.n_experts, L = c.latent;
    TierOptions o;
    o.ram_bytes = (size_t)S.ramB * ((H.rec + 63) & ~(size_t)63);
    o.vram_slots = H.slab ? S.vramB : 0;
    o.n_moe = S.n_ord;
    o.verbose = false;
    o.warm = true;
    Tiers T(H.ck, H.slab, *H.cpu, o);
    T.load_initial();
    Rng g(4242);
    std::vector<int> gs, gr;
    std::vector<f32> y((size_t)K * L), tmp((size_t)K * L);
    std::vector<u8> can(H.rec);
    gpu::dptr Yd = H.slab ? gpu::alloc((size_t)K * L * sizeof(f32)) : 0;
    int bad_rows = 0, rows = 0, gpu_rows = 0, dup_steps = 0;
    double worst = 0;
    for (int s = 0; s < 40; s++) {
        const int ord = g.below(S.n_ord), ri = s % 3;
        std::vector<int> ids = pick_distinct(g, NE, K);
        if (s % 7 == 3) { ids[(size_t)K - 1] = ids[0]; dup_steps++; }          // a duplicated id
        std::vector<f32> w = rand_weights(g, K);
        if (s % 5 == 1) {                                                         // prefetch some of the next step's experts
            std::vector<int> pf(ids.begin(), ids.begin() + std::min(K, 4));
            T.prefetch(ord, pf.data(), (int)pf.size());
        }
        if (s % 3 == 0) {                                                         // scores for the CPU helpers, NaN among them
            std::vector<f32> score((size_t)NE, 0.f);
            for (int id : ids) score[(size_t)id] = 1.f + (f32)g.below(100);
            score[(size_t)g.below(NE)] = NAN;
            T.warm_hint(ord, score.data(), s % 2 ? 6 : 1000);
            if (s % 4 == 0) T.warm_stop();
        }
        const f32* r = H.rs[(size_t)ri].data();
        T.begin_ranked(ord, ids.data(), K, gs, gr);
        if (!gs.empty()) {
            gpu::upload(H.r_dev, r, (size_t)L * sizeof(f32));
            gpu::experts_run_y(H.slab, H.r_dev, Yd, (int)gs.size(), gs.data(), gr.data(), c.act_clamp);
        }
        std::fill(y.begin(), y.end(), 12345.0f);
        if (T.has_cpu_work()) T.finish_y(r, y.data());
        if (!gs.empty()) {
            gpu::download(tmp.data(), Yd, tmp.size() * sizeof(f32));
            for (int q : gr) { memcpy(y.data() + (size_t)q * L, tmp.data() + (size_t)q * L, (size_t)L * sizeof(f32)); gpu_rows++; }
        }
        std::vector<const f32*> yp;
        for (int i = 0; i < K; i++) {
            H.read_canonical(ord * NE + ids[(size_t)i], can.data());
            std::vector<f32> ref((size_t)L);
            canon::eval_canonical(can.data(), L, c.exp_hidden, c.act_clamp, r, ref.data());
            if (memcmp(ref.data(), y.data() + (size_t)i * L, (size_t)L * sizeof(f32))) bad_rows++;
            rows++;
            yp.push_back(y.data() + (size_t)i * L);
        }
        std::vector<f32> z((size_t)L);
        canon::weighted_sum(yp.data(), w.data(), K, L, z.data());
        std::vector<int> gg;
        for (int e : ids) gg.push_back(ord * NE + e);
        H.ensure(gg, ri);
        double ma = 0, md = 0;
        for (int q = 0; q < L; q++) {
            double rf = 0;
            for (int i = 0; i < K; i++) rf += (double)w[(size_t)i] * H.memo[(u64)gg[(size_t)i] * 16 + (u64)ri][(size_t)q];
            ma = std::max(ma, std::fabs(rf));
            md = std::max(md, std::fabs((double)z[(size_t)q] - rf));
        }
        worst = std::max(worst, ma > 0 ? md / ma : md);
    }
    if (Yd) gpu::release(Yd);
    const Tiers::Stats st = T.stats();
    report("R: begin_ranked + finish_y + experts_run_y rows == canon::eval_canonical, bit for bit", bad_rows == 0 && worst <= 1e-4 && tables_ok(T),
           strf("(%d rows, %d from VRAM, %d differ; %llu misses, %llu prefetch reads taken over; %d steps with a duplicate; sum vs reference %.2e)", rows,
                gpu_rows, bad_rows, (unsigned long long)st.misses, (unsigned long long)st.pf_used_inflight, dup_steps, worst));
}

// the VRAM tier shrinks and grows back; refill_vram fills the free slots from RAM and from the SSD
// (add_counts makes chosen SSD experts the hottest); an expert routed while its fill is in flight is an ordinary miss
static void test_grow(Harness& H) {
    if (!H.slab) { report("G: grow_vram / refill_vram", true, "(skipped: no GPU)"); return; }
    const ModelConfig& c = H.cfg;
    const int K = c.top_k, NE = c.n_experts;
    const int n_ord = std::min(2, c.n_moe);
    const int NS = H.cpu->fast() ? 64 : 8, CH = NS / 4;
    gpu::ExpertSlab* slab = gpu::slab_create_dims(c.latent, c.exp_hidden, c.top_k, NS, nullptr, CH);
    gpu::ExpertSlab* saved = H.slab;
    H.slab = slab;                                         // H.step runs the VRAM pairs on this slab
    TierOptions o;
    o.ram_bytes = (size_t)(H.cpu->fast() ? 60 : K + 4) * ((H.rec + 63) & ~(size_t)63);
    o.vram_slots = NS;
    o.n_moe = n_ord;
    o.verbose = false;
    Tiers T(H.ck, slab, *H.cpu, o);
    T.load_initial();
    Rng g(9);
    double worst = 0;
    bool ok = true;
    auto run = [&](int steps, bool tokens_end) {
        for (int s = 0; s < steps; s++) {
            const int ord = g.below(n_ord);
            Harness::Out r = H.step(T, ord, pick_distinct(g, NE, K), rand_weights(g, K), s % 3);
            worst = std::max(worst, r.err);
            ok &= tables_ok(T);
            if (tokens_end) { T.promote_async(0); T.refill_vram(6); }
        }
    };
    run(10, false);
    // shrink to half (as a hand-over does), then grow back
    const int moved = T.shrink_vram(NS / 2);
    gpu::slab_shrink(slab, NS / 2);
    run(6, false);
    const size_t free1 = gpu::mem_free();
    const int added = gpu::slab_grow(slab, NS, 0);
    const int managed = T.grow_vram(gpu::slab_slots(slab));
    // make 3 SSD experts the hottest by far (counts outside begin())
    std::vector<u32> counts((size_t)T.n_managed(), 0);
    std::vector<int> hot;
    for (int gid = 0; gid < T.n_managed() && (int)hot.size() < 3; gid++) if (T.tier_of(gid) == Tiers::SSD) { hot.push_back(gid); counts[(size_t)gid] = 1000; }
    T.add_counts(counts.data(), 4, true);
    const int started = T.refill_vram(6);
    // route the hottest one at once (its fill may still be in flight): an ordinary miss
    {
        std::vector<int> ids = pick_distinct(g, NE, K);
        if (std::find(ids.begin(), ids.end(), hot[0] % NE) == ids.end()) ids[0] = hot[0] % NE;
        Harness::Out r = H.step(T, hot[0] / NE, ids, rand_weights(g, K), 0);
        worst = std::max(worst, r.err);
        ok &= tables_ok(T);
    }
    for (int i = 0; i < 40; i++) { T.promote_async(0); T.refill_vram(6); run(1, false); }
    T.promote_drain();
    gpu::sync();
    int nv = 0;
    tables_ok(T, nullptr, &nv);
    const Tiers::Stats st = T.stats();
    bool hot_in = true;
    for (size_t i = 1; i < hot.size(); i++) hot_in &= T.tier_of(hot[i]) == Tiers::VRAM;
    report("G: shrink_vram + slab_shrink, then slab_grow + grow_vram + refill_vram", ok && worst <= 1e-4 && added == NS / 2 && managed == NS / 2 &&
               nv == NS && hot_in && st.fills > 0 && started > 0,
           strf("(%d moved out; %d slots added back; %d of %d VRAM slots filled; %llu fills from the SSD, %llu dropped, %llu promotions; free VRAM "
                "before the grow %.2f GB; max rel err %.2e)", moved, added, nv, NS, (unsigned long long)st.fills, (unsigned long long)st.fill_cancelled,
                (unsigned long long)st.promotions, (double)free1 / 1e9, worst));
    // 20 shrink / grow cycles of the slab alone: free VRAM returns to the same value
    std::vector<double> fr;
    for (int cyc = 0; cyc < 20; cyc++) {
        T.shrink_vram(CH);
        gpu::slab_shrink(slab, CH);
        gpu::dptr other = gpu::alloc((size_t)7 << 20);      // an unrelated allocation in between (like a cache chunk)
        gpu::slab_grow(slab, NS, 0);
        T.grow_vram(NS);
        gpu::release(other);
        gpu::sync();
        fr.push_back((double)gpu::mem_free() / 1048576.0);
    }
    double lo = fr[0], hi = fr[0];
    for (double v : fr) { lo = std::min(lo, v); hi = std::max(hi, v); }
    report("G: 20 shrink / grow cycles of the slab: free VRAM after each grow", hi - lo <= 2.5,
           strf("(%.1f .. %.1f MB free; spread %.1f MB)", lo, hi, hi - lo));
    T.promote_drain();
    H.slab = saved;
    gpu::slab_free(slab);
}

// The refill from the SSD under load. test_grow uploads two SSD fills and never routes them afterwards, and on
// the real engine the path does not run at all (the vacated experts are in RAM, hotter than anything on the SSD): the
// record that an I/O thread copies into a promotion's page-locked buffer was uploaded but never checked. Here the RAM
// arena is tiny, so nearly every refill is an SSD read, and EVERY filled slot is then evaluated by gpu::experts_run_y and
// compared bit for bit with canon::eval_canonical of the record read by the test's own reader. Also: experts routed
// while their fill is in flight (ordinary misses, the fill is dropped), a hand-over (shrink_vram + slab_shrink) with
// fills in flight, and the destructor with fills in flight.
static void test_fill_storm(Harness& H) {
    if (!H.slab) { report("G2: SSD refill storm", true, "(skipped: no GPU)"); return; }
    const ModelConfig& c = H.cfg;
    const int K = c.top_k, NE = c.n_experts, L = c.latent;
    const int n_ord = std::min(2, c.n_moe);
    const bool fast = H.cpu->fast();
    const int NS = fast ? 64 : 8, CH = NS / 4;
    gpu::ExpertSlab* slab = gpu::slab_create_dims(c.latent, c.exp_hidden, c.top_k, NS, nullptr, CH);
    gpu::slab_set_cols(slab, g_slab_cols && gpu::slab_can_cols(c.latent, c.exp_hidden, c.top_k));
    TierOptions o;
    o.ram_bytes = (size_t)(K + 6) * ((H.rec + 63) & ~(size_t)63);
    o.vram_slots = NS;
    o.n_moe = n_ord;
    o.verbose = false;
    Tiers* T = new Tiers(H.ck, slab, *H.cpu, o);
    T->load_initial();
    Rng g(1717);
    std::vector<int> gs, gr;
    std::vector<f32> y((size_t)K * L), tmp((size_t)K * L), ref((size_t)L);
    std::vector<u8> can(H.rec);
    gpu::dptr Yd = gpu::alloc((size_t)K * L * sizeof(f32));
    int bad_rows = 0, rows = 0, gpu_rows = 0;
    bool ok = true;
    // one ranked step; every row against the canonical reference of the test's own read of the record
    auto ranked_step = [&](int ord, const std::vector<int>& ids, int ri, int* n_gpu_first) {
        const f32* r = H.rs[(size_t)ri].data();
        T->begin_ranked(ord, ids.data(), K, gs, gr);
        if (n_gpu_first) *n_gpu_first = std::find(gr.begin(), gr.end(), 0) != gr.end();
        if (!gs.empty()) {
            gpu::upload(H.r_dev, r, (size_t)L * sizeof(f32));
            gpu::experts_run_y(slab, H.r_dev, Yd, (int)gs.size(), gs.data(), gr.data(), c.act_clamp);
        }
        std::fill(y.begin(), y.end(), 12345.0f);
        if (T->has_cpu_work()) T->finish_y(r, y.data());
        if (!gs.empty()) {
            gpu::download(tmp.data(), Yd, tmp.size() * sizeof(f32));
            for (int q : gr) { memcpy(y.data() + (size_t)q * L, tmp.data() + (size_t)q * L, (size_t)L * sizeof(f32)); gpu_rows++; }
        }
        for (int i = 0; i < K; i++) {
            H.read_canonical(ord * NE + ids[(size_t)i], can.data());
            canon::eval_canonical(can.data(), L, c.exp_hidden, c.act_clamp, r, ref.data());
            if (memcmp(ref.data(), y.data() + (size_t)i * L, (size_t)L * sizeof(f32))) bad_rows++;
            rows++;
        }
        ok &= tables_ok(*T);
    };
    auto with_first = [&](int gid) {                            // K distinct ids of gid's ordinal, gid first
        std::vector<int> ids = pick_distinct(g, NE, K);
        const int e = gid % NE;
        auto it = std::find(ids.begin(), ids.end(), e);
        if (it != ids.end()) std::swap(*it, ids[0]); else ids[0] = e;
        return ids;
    };
    auto hot_ssd = [&](int want, u32 base) {                    // makes `want` SSD experts the hottest (routing outside begin())
        std::vector<u32> counts((size_t)T->n_managed(), 0);
        std::vector<int> hot;
        for (int gid = 0; gid < T->n_managed() && (int)hot.size() < want; gid++)
            if (T->tier_of(gid) == Tiers::SSD) { hot.push_back(gid); counts[(size_t)gid] = base - (u32)hot.size(); }
        T->add_counts(counts.data(), 1, false);
        return hot;
    };
    auto regrow = [&] {
        T->shrink_vram(CH);
        gpu::slab_shrink(slab, CH);
        gpu::slab_grow(slab, NS, 0);
        return T->grow_vram(gpu::slab_slots(slab));
    };
    // ---- phase 1: NS - CH free slots, the hottest experts are on the SSD
    const int freed = regrow();
    const std::vector<int> hot = hot_ssd(fast ? 40 : NS - CH - 2, 4000);
    int routed_inflight = 0, started_total = 0;
    for (int it = 0; it < 4000; it++) {
        T->promote_async(0);
        const int started = T->refill_vram(12);
        started_total += started;
        if (started > 0 && routed_inflight < 6 && it % 2 == 0) {
            // an expert whose fill was (very probably) just started, routed at once: the lowest-numbered hot expert still on the SSD
            for (int gid : hot)
                if (T->tier_of(gid) == Tiers::SSD) { ranked_step(gid / NE, with_first(gid), it % 3, nullptr); routed_inflight++; break; }
        }
        if (started == 0 && T->promote_outstanding() == 0) break;
        if (started == 0) Sleep(1);
    }
    T->promote_drain();
    gpu::sync();
    const Tiers::Stats s1 = T->stats();
    int hot_vram = 0, hot_gpu_rows = 0;
    for (int gid : hot) {
        hot_vram += T->tier_of(gid) == Tiers::VRAM;
        int first_gpu = 0;
        ranked_step(gid / NE, with_first(gid), gid % 3, &first_gpu);       // every filled slot is evaluated and checked
        hot_gpu_rows += first_gpu;
    }
    // ---- phase 2: a hand-over while fills are in flight
    regrow();
    const std::vector<int> hot2 = hot_ssd(fast ? 12 : 2, 9000);
    const int started2 = T->refill_vram(12);
    T->shrink_vram(CH);
    gpu::slab_shrink(slab, CH);
    for (int it = 0; it < 4000 && T->promote_outstanding() > 0; it++) { T->promote_async(0); Sleep(1); }
    ok &= T->promote_outstanding() == 0 && T->n_vram_slots() == CH && tables_ok(*T);
    const Tiers::Stats s2 = T->stats();
    for (int gid : hot2) ranked_step(gid / NE, with_first(gid), gid % 3, nullptr);
    // ---- phase 3: the destructor with fills in flight
    gpu::slab_grow(slab, NS, 0);
    T->grow_vram(gpu::slab_slots(slab));
    hot_ssd(fast ? 12 : 2, 20000);
    const int started3 = T->refill_vram(12);
    delete T;
    gpu::sync();
    gpu::release(Yd);
    gpu::slab_free(slab);
    const u64 need_fills = fast ? 20 : 1;
    report("G2: SSD refill storm: every filled slot == canon::eval_canonical, bit for bit", ok && bad_rows == 0 && s1.fills >= need_fills &&
               (u64)hot_gpu_rows >= need_fills && (started2 == 0 || s2.fill_cancelled > s1.fill_cancelled) && started3 >= 0,
           strf("(%d slots freed; %d fills started, %llu uploaded, %llu dropped in phase 1 (%d routed during the refill); %d of %zu hot experts in VRAM, "
                "%d of their rows from the GPU; %d rows checked, %d from VRAM, %d differ; hand-over with %d fills in flight: %llu dropped; destructor "
                "with %d in flight)", freed, started_total, (unsigned long long)s1.fills, (unsigned long long)s1.fill_cancelled, routed_inflight, hot_vram,
                hot.size(), hot_gpu_rows, rows, gpu_rows, bad_rows, started2, (unsigned long long)(s2.fill_cancelled - s1.fill_cancelled), started3));
}

// A step of several rows (TierOptions::max_rows) that consists of misses only, while refill_vram is at work: it must find a
// read request and a RAM slot for each of them, whatever the refill took. The hottest experts are on the SSD (fills hold
// requests), then in the RAM arena, which is hardly larger than the step (prepared promotions hold slots).
static void test_rows_refill(Harness& H, int B) {
    const ModelConfig& c = H.cfg;
    const int K = c.top_k, NE = c.n_experts, L = c.latent, W = K * B;
    if (!H.slab || !H.cpu->fast() || 4 * W > NE) { report("G3: a step of several rows during a refill", true, "(skipped)"); return; }
    const int NS = 64, CH = 16;
    gpu::ExpertSlab* slab = gpu::slab_create_dims(c.latent, c.exp_hidden, c.top_k, NS, nullptr, CH);
    gpu::slab_set_cols(slab, g_slab_cols && gpu::slab_can_cols(c.latent, c.exp_hidden, c.top_k));
    int started[2] = {}, bad = 0, misses = 0;
    bool ok = true;
    for (int ram = 0; ram < 2; ram++) {
        TierOptions o;
        o.max_rows = B;
        o.ram_bytes = (size_t)(W + 4) * ((H.rec + 63) & ~(size_t)63);
        o.vram_slots = NS;
        o.n_moe = 1;
        o.verbose = false;
        Tiers T(H.ck, slab, *H.cpu, o);
        T.load_initial();
        T.shrink_vram(CH);
        T.grow_vram(NS);
        std::vector<u32> counts((size_t)T.n_managed(), 0);
        int hot = 0;
        for (int g = 0; g < T.n_managed() && hot < 12; g++)
            if (T.tier_of(g) == (ram ? Tiers::RAM : Tiers::SSD)) { counts[(size_t)g] = 1000; hot++; }
        T.add_counts(counts.data(), 1, false);
        std::vector<int> ids;                                       // W distinct experts on the SSD that no fill is reading
        for (int g = 0; g < T.n_managed() && (int)ids.size() < W; g++) if (T.tier_of(g) == Tiers::SSD && !counts[(size_t)g]) ids.push_back(g);
        started[ram] = T.refill_vram(12);
        std::vector<int> gs, gr;
        T.begin_rows(0, ids.data(), K, B, gs, gr);
        misses += T.pending_misses();
        std::vector<f32> y((size_t)W * (size_t)L);
        const f32* rin[8];
        for (int b = 0; b < B; b++) rin[b] = H.rs[(size_t)(b % 3)].data();
        T.start_rows(rin, B, y.data());
        T.finish_rows(rin, B, y.data());
        std::vector<u8> can(H.rec);
        std::vector<f32> ref((size_t)L);
        for (int i = 0; i < W; i++) {
            H.read_canonical(ids[(size_t)i], can.data());
            canon::eval_canonical(can.data(), L, c.exp_hidden, c.act_clamp, rin[i / K], ref.data());
            bad += memcmp(ref.data(), y.data() + (size_t)i * (size_t)L, (size_t)L * sizeof(f32)) != 0;
        }
        ok &= gs.empty() && tables_ok(T);
        T.promote_drain();
        gpu::sync();
    }
    gpu::slab_free(slab);
    report(strf("G3: a step of %d rows, all misses, during a refill", B).c_str(), ok && bad == 0 && misses == 2 * W && started[0] > 0 && started[1] > 0,
           strf("(%d misses; %d fills from the SSD, then %d promotions from the RAM under way; %d of %d rows differ)", misses, started[0], started[1], bad, 2 * W));
}

// refill_plan / refill_step: the refill of all free slots in one go. The hottest experts, at most max_ssd of them from the SSD.
static void test_refill_plan(Harness& H) {
    const ModelConfig& c = H.cfg;
    const int NE = c.n_experts, NS = 64, CH = 16;
    if (!H.slab || std::min(2, c.n_moe) * NE < 3 * NS) { report("G4: refill in one go", true, "(skipped)"); return; }
    gpu::ExpertSlab* slab = gpu::slab_create_dims(c.latent, c.exp_hidden, c.top_k, NS, nullptr, CH);
    gpu::slab_set_cols(slab, g_slab_cols && gpu::slab_can_cols(c.latent, c.exp_hidden, c.top_k));
    bool ok = true;
    int bad = 0, ssd_n[3] = {};
    const int caps[3] = {-1, 10, 0};
    for (int k = 0; k < 3; k++) {
        TierOptions o;
        o.ram_bytes = (size_t)NS * ((H.rec + 63) & ~(size_t)63);
        o.vram_slots = NS;
        o.n_moe = std::min(2, c.n_moe);
        o.verbose = false;
        Tiers T(H.ck, slab, *H.cpu, o);
        T.load_initial();
        T.shrink_vram(CH, true);
        T.grow_vram(NS);
        // heat: every second one of the 96 hottest is on the SSD
        std::vector<u32> counts((size_t)T.n_managed(), 0);
        int a = 0, b = 0;
        for (int g = 0; g < T.n_managed(); g++) {
            if (T.tier_of(g) == Tiers::SSD && a < 48) counts[(size_t)g] = (u32)(1000 - 2 * a++);
            else if (T.tier_of(g) == Tiers::RAM && b < 48) counts[(size_t)g] = (u32)(999 - 2 * b++);
        }
        T.add_counts(counts.data(), 1, false);
        std::vector<Tiers::Tier> was;
        for (int g = 0; g < T.n_managed(); g++) was.push_back(T.tier_of(g));
        Tiers::RefillPlan p = T.refill_plan(caps[k]);
        const int want = NS - CH, want_ssd = caps[k] < 0 ? want / 2 : caps[k];
        ok &= (int)(p.ssd.size() + p.ram.size()) == want && (int)p.ssd.size() == want_ssd;
        for (int g : p.ssd) ok &= was[(size_t)g] == Tiers::SSD && counts[(size_t)g] > (u32)(1000 - 2 * want_ssd - 1);
        for (int g : p.ram) ok &= was[(size_t)g] == Tiers::RAM && counts[(size_t)g] > (u32)(999 - 2 * (want - want_ssd) - 1);
        for (int it = 0; it < 1000000; it++) {
            T.promote_async(0);
            if (T.refill_step(p) == 0 && T.promote_outstanding() == 0) break;
            std::this_thread::yield();
        }
        gpu::sync();
        ssd_n[k] = (int)T.stats().fills;
        int nv = 0;
        ok &= tables_ok(T, nullptr, &nv) && nv == NS && ssd_n[k] == want_ssd && T.quiescent();
        std::vector<u8> can(H.rec), dev(H.rec);
        for (const std::vector<int>* v : {&p.ssd, &p.ram})
            for (int g : *v) {
                if (T.tier_of(g) != Tiers::VRAM) { ok = false; continue; }
                H.read_canonical(g, can.data());
                gpu::slab_download(slab, T.slot_of(g), dev.data());
                bad += memcmp(can.data(), dev.data(), H.rec) != 0;
            }
    }
    gpu::slab_free(slab);
    report("G4: refill in one go, the experts from the SSD capped: the hottest ones, their bytes in the VRAM", ok && bad == 0,
           strf("(48 slots; %d, %d, %d from the SSD; %d records differ)", ssd_n[0], ssd_n[1], ssd_n[2], bad));
}

// G0: src/tier/scan.h against the loops over the slots that made these choices before it (kept here as the reference): the same
// expert every time, with equal keys, several slot sizes, pinned slots, few experts left in a tier, and after changes.
static void test_scan() {
    Rng rg(77);
    int bad[4] = {0, 0, 0, 0}, asked = 0, none = 0;
    for (int it = 0; it < 4000; it++) {
        const int NO = 1 + rg.below(28), NE = it % 3 ? 512 : 1 + rg.below(300), N = NO * NE;
        const int NV = rg.below(N / 2 + 1), NR = rg.below(N - NV + 1), NC = 1 + rg.below(16);
        const int kinds = it % 4 == 0 ? 3 : it % 4 == 1 ? 40 : 1 << 24;                 // few different uses: many ties
        std::vector<f32> v((size_t)N), w((size_t)NO, 1.0f);
        for (f32& x : v) x = (f32)rg.below(kinds) * 0.37f;
        const bool weighted = it % 2;
        if (weighted) for (f32& x : w) x = 0.4f + (f32)rg.below(100) * 0.021f;
        std::vector<int> perm((size_t)N);
        for (int g = 0; g < N; g++) perm[(size_t)g] = g;
        for (int g = N - 1; g > 0; g--) std::swap(perm[(size_t)g], perm[(size_t)rg.below(g + 1)]);
        std::vector<u8> tier((size_t)N, 0), scls((size_t)NR), gcls((size_t)N), pin((size_t)NR);      // 0 SSD, 1 RAM, 2 VRAM, 4 a read in flight
        std::vector<i32> slot((size_t)N, -1), vown((size_t)NV, -1), rown((size_t)NR, -1);
        for (int s = 0; s < NV; s++) if (rg.below(20)) { const int g = perm[(size_t)s]; vown[(size_t)s] = g; tier[(size_t)g] = 2; slot[(size_t)g] = s; }
        for (int s = 0; s < NR; s++) {
            scls[(size_t)s] = (u8)((i64)s * NC / NR);
            pin[(size_t)s] = rg.below(it % 5 ? 30 : 2) == 0;
            if (rg.below(20)) { const int g = perm[(size_t)(NV + s)]; rown[(size_t)s] = g; tier[(size_t)g] = rg.below(50) ? 1 : 4; slot[(size_t)g] = s; }
        }
        for (u8& c : gcls) c = (u8)rg.below(NC);
        const auto key = [&](int g) { return weighted ? v[(size_t)g] * w[(size_t)(g / NE)] : v[(size_t)g]; };
        // the loops
        const auto old_most = [&](int t) { f32 best = 0.0f; int g = -1; for (int x = 0; x < N; x++) if (key(x) > best && tier[(size_t)x] == t) { best = key(x); g = x; } return g; };
        const auto old_ram = [&](int k) {
            int b = -1; f32 bh = 0;
            for (int s = 0; s < NR; s++) {
                const i32 g = rown[(size_t)s];
                if (g < 0 || scls[(size_t)s] > k || pin[(size_t)s] || tier[(size_t)g] != 1) continue;
                if (b < 0 || key(g) < bh) { b = s; bh = key(g); }
            }
            return b;
        };
        const auto old_vram = [&] {
            int vs = -1; f32 vh = 0;
            for (int s = 0; s < NV; s++) { const i32 g = vown[(size_t)s]; if (g >= 0 && (vs < 0 || key(g) < vh)) { vh = key(g); vs = s; } }
            return vs;
        };
        const auto old_best = [&](int n, f32 thr) {
            std::vector<std::pair<f32, int>> best;
            for (int s = 0; s < NR; s++) {
                const i32 g = rown[(size_t)s];
                if (g < 0 || tier[(size_t)g] != 1 || pin[(size_t)s]) continue;
                const f32 h = key(g);
                if (!(h > thr)) continue;
                if ((int)best.size() == n && !(h > best.back().first)) continue;
                auto at = std::upper_bound(best.begin(), best.end(), std::make_pair(h, s), [](const std::pair<f32, int>& a, const std::pair<f32, int>& b) { return a.first > b.first; });
                best.insert(at, std::make_pair(h, s));
                if ((int)best.size() > n) best.pop_back();
            }
            return best;
        };
        const f32* wp = weighted ? w.data() : nullptr;
        const auto free_slot = [&](int, int s) { return !pin[(size_t)s]; };
        tierscan::Scan a, b;
        a.run(v.data(), wp, tier.data(), slot.data(), NO, NE, 0, 1);
        b.run(v.data(), wp, tier.data(), slot.data(), NO, NE, 1, 2);
        for (int round = 0; round < 6; round++) {
            asked++;
            const int g = a.largest(0.0f), k = g >= 0 ? gcls[(size_t)g] : rg.below(NC);
            bad[0] += g != old_most(0);
            const int end = (int)(std::upper_bound(scls.begin(), scls.end(), (u8)k) - scls.begin());
            const int r = a.smallest(end, free_slot), s = r < 0 ? -1 : slot[(size_t)r];
            bad[1] += s != old_ram(k);
            none += s < 0;
            const int x = b.smallest(NV, [](int, int) { return true; }), vs = x < 0 ? -1 : slot[(size_t)x];
            bad[2] += vs != old_vram();
            const int n = 1 + rg.below(6);
            const f32 thr = round % 2 ? 0.0f : (f32)rg.below(kinds) * 0.3f;
            std::vector<std::pair<f32, int>> l;
            b.best(n, thr, l, free_slot);
            bad[3] += l != old_best(n, thr);
            // as read_back: g takes the slot of r; as promote_async: the hottest one goes into the slot of the coldest
            if (g >= 0 && r >= 0) {
                tier[(size_t)r] = 0; slot[(size_t)r] = -1; tier[(size_t)g] = 4; slot[(size_t)g] = s; rown[(size_t)s] = g;
                for (int c : {r, g}) { a.changed(c); b.changed(c); }
            }
            if (vs >= 0 && !l.empty()) {
                const int p = rown[(size_t)l[0].second];
                if (p >= 0 && tier[(size_t)p] == 1) {
                    tier[(size_t)x] = 0; slot[(size_t)x] = -1; rown[(size_t)l[0].second] = -1;
                    tier[(size_t)p] = 2; slot[(size_t)p] = vs; vown[(size_t)vs] = p;
                    for (int c : {x, p}) { a.changed(c); b.changed(c); }
                }
            }
        }
    }
    report("G0: scan.h chooses what the loops over the slots chose", !(bad[0] | bad[1] | bad[2] | bad[3]),
           strf("(%d questions of each kind; wrong: %d most used, %d least used, %d coldest in VRAM, %d lists; %d without an answer)", asked, bad[0], bad[1], bad[2], bad[3], none));
}

// read_back: experts that promotions threw out of the VRAM come back into the RAM while the conversation drifts; steps that name
// them at once (their read is in flight) are exact, and the bytes of every resident are those of a read.
static void test_read_back(Harness& H) {
    const ModelConfig& c = H.cfg;
    const int NE = c.n_experts, K = c.top_k, NV = 24, NR = 60;
    if (!H.slab || c.n_moe < 2 || NE < 100) { report("G5: read_back", true, "(skipped)"); return; }
    gpu::ExpertSlab* slab = gpu::slab_create(c, NV, 8);
    gpu::ExpertSlab* saved = H.slab;
    H.slab = slab;
    TierOptions o;
    o.ram_bytes = (size_t)NR * ((H.rec + 63) & ~(size_t)63);
    o.vram_slots = NV;
    o.n_moe = 2;
    o.verbose = false;
    o.half_life_tokens = 6;
    o.evict_by_use = true;
    o.promote_stream = true;
    o.promote_ratio = 1.0f;
    o.promote_margin = 0.2f;
    std::unique_ptr<Tiers> tp(new Tiers(H.ck, slab, *H.cpu, o));
    Tiers& T = *tp;
    T.load_initial();
    Rng rg(41);
    bool ok = true;
    double worst = 0;
    int started = 0, at_once = 0;
    std::vector<int> prev(2 * (size_t)NE, 0);
    for (int t = 0; t < 160; t++) {
        const int base = (t / 8 * 7) % (NE - 40);                     // the topic: a window of 40 experts that moves
        for (int g = 0; g < 2 * NE; g++) prev[(size_t)g] = T.tier_of(g) == Tiers::VRAM;
        for (int ord = 0; ord < 2; ord++) {
            std::vector<int> ids;
            while ((int)ids.size() < K) { const int e = base + rg.below(rg.below(3) ? 16 : 40); if (std::find(ids.begin(), ids.end(), e) == ids.end()) ids.push_back(e); }
            worst = std::max(worst, H.step(T, ord, ids, rand_weights(rg, K), t % 3).err);
        }
        T.promote_async(2);
        const int n = T.read_back(2);
        started += n;
        if (n > 0 && t % 3 == 0)                                      // a victim of this token, wanted at once
            for (int g = 0; g < 2 * NE; g++) {
                if (!prev[(size_t)g] || T.tier_of(g) == Tiers::VRAM) continue;
                std::vector<int> ids = {g % NE};
                for (int e = 0; (int)ids.size() < K; e++) if (e != g % NE) ids.push_back(e);
                worst = std::max(worst, H.step(T, g / NE, ids, rand_weights(rg, K), t % 3).err);
                at_once++;
                break;
            }
        ok &= tables_ok(T);
    }
    T.promote_drain();
    T.prefetch_wait();
    gpu::sync();
    const Tiers::Stats st = T.stats();
    ok &= T.quiescent() && started > 20 && st.back_reads == (u64)started && st.back_inflight > 0;
    int bad = 0, nr = 0;
    std::vector<u8> can(H.rec), rec(H.rec);
    for (int g = 0; g < T.n_managed(); g++) {
        if (T.tier_of(g) != Tiers::RAM) continue;
        H.read_canonical(g, can.data());
        H.cpu->to_record(can.data(), rec.data(), false);
        bad += memcmp(rec.data(), T.ram_base() + (size_t)T.slot_of(g) * T.ram_stride(), H.rec) != 0;
        nr++;
    }
    const auto snap = T.snapshot();                                  // the list of victims belongs to the state
    T.restore(*snap);
    ok &= T.state_equal(*snap);
    tp.reset();
    H.slab = saved;
    gpu::slab_free(slab);
    report("G5: read_back: experts thrown out by promotions come back into the RAM", ok && bad == 0 && worst <= 1e-4,
           strf("(%d read back, %llu routed during the read, %d wanted at once; %d residents, %d differ; max rel err %.2e)", started,
                (unsigned long long)st.back_inflight, at_once, nr, bad, worst));
}

// G6: promotions by heat x benefit of the block. Two blocks are used alike; the card waits at the gate of the second one only:
// its experts get the VRAM. The factors, the steps that say nothing, and the averages as part of the state.
static void test_gate_wait(Harness& H) {
    const ModelConfig& c = H.cfg;
    const int NE = c.n_experts, K = c.top_k, NV = 24, NR = 90;
    if (!H.slab || c.n_moe < 2 || NE < 100) { report("G6: gate_wait", true, "(skipped)"); return; }
    gpu::ExpertSlab* slab = gpu::slab_create(c, NV, 8);
    gpu::ExpertSlab* saved = H.slab;
    H.slab = slab;
    bool ok = true, tables = true, state = true, missed = false;
    double worst = 0;
    int in[3][2] = {};
    f32 f0 = 0, f1 = 0;
    for (int mode = 0; mode < 3; mode++) {                              // 0: no reports, 1: reports, 2: reports, switched off
        TierOptions o;
        o.ram_bytes = (size_t)NR * ((H.rec + 63) & ~(size_t)63);
        o.vram_slots = NV;
        o.n_moe = 2;
        o.verbose = false;
        o.half_life_tokens = 20;
        o.promote_stream = true;
        o.promote_ratio = 1.1f;
        o.promote_margin = 0.2f;
        o.promote_benefit = mode != 2;
        std::unique_ptr<Tiers> tp(new Tiers(H.ck, slab, *H.cpu, o));
        Tiers& T = *tp;
        T.load_initial();
        ok &= T.block_benefit(0) == 1.0f && T.block_benefit(1) == 1.0f;
        Rng rg(5);
        for (int t = 0; t < 150; t++) {
            std::vector<int> ids;
            while ((int)ids.size() < K) { const int e = rg.below(30); if (std::find(ids.begin(), ids.end(), e) == ids.end()) ids.push_back(e); }
            for (int ord = 0; ord < 2; ord++) {
                worst = std::max(worst, H.step(T, ord, ids, rand_weights(rg, K), t % 3).err);
                if (mode) { T.gate_wait(ord, 4, ord ? 60.0f : 0.0f); T.gate_wait(1 - ord, 4, 1e6f); }      // (not the step opened last: ignored)
            }
            T.promote_async(2);
            tables &= tables_ok(T);
        }
        T.promote_drain();
        T.prefetch_wait();
        gpu::sync();
        for (int g = 0; g < 2 * NE; g++) in[mode][g / NE] += T.tier_of(g) == Tiers::VRAM;
        const Tiers::Stats st = T.stats();
        if (mode == 1) {
            f0 = T.block_benefit(0);
            f1 = T.block_benefit(1);
            ok &= f0 >= 0.4f && f0 < 0.5f && f1 > 1.5f && f1 <= 2.5f && st.us_gate_cpu > 0 && st.us_gate_cpu < 150 * 60.5;
            const auto snap = T.snapshot();
            T.gate_wait(1, 0, 1.0f);                                    // (counted as a wait for the SSD when the last step had a miss)
            missed = T.stats().us_gate_ssd > st.us_gate_ssd;
            state &= missed == T.state_equal(*snap);
            T.restore(*snap);
            state &= T.state_equal(*snap) && T.block_benefit(1) == f1;
        } else ok &= T.block_benefit(1) == 1.0f;
        tp.reset();
    }
    H.slab = saved;
    gpu::slab_free(slab);
    ok &= in[1][1] >= in[1][0] + 8 && in[0][0] + in[0][1] == NV && in[0][0] == in[2][0] && std::abs(in[0][0] - in[0][1]) <= 8;
    report("G6: promotions follow heat x benefit of the block (gate_wait)", ok && tables && state && worst <= 1e-4,
           strf("(experts in VRAM of block 0 / 1: no reports %d / %d, waits at block 1 %d / %d, switched off %d / %d; factors %.2f, %.2f; tables %s, snapshot %s, last step with a miss: %s; max rel err %.2e)", in[0][0],
                in[0][1], in[1][0], in[1][1], in[2][0], in[2][1], (double)f0, (double)f1, tables ? "right" : "WRONG",
                state ? "right" : "WRONG", missed ? "yes" : "no", worst));
}

#include "t_tier_topics.inl"

// usage file version 2 (conversation counts) is written and read back; a version-1 file still loads
static void test_usage_v2(Harness& H, const std::string& path) {
    const ModelConfig& c = H.cfg;
    const int K = c.top_k, NE = c.n_experts;
    TierOptions o;
    o.ram_bytes = (size_t)(K + 4) * ((H.rec + 63) & ~(size_t)63);
    o.n_moe = 1;
    o.usage_path = path;
    o.verbose = false;
    DeleteFileW(widen(path).c_str());
    std::vector<u64> tot, cv;
    u64 nconv = 0;
    {
        Tiers T(H.ck, nullptr, *H.cpu, o);
        T.load_initial();
        Rng g(31);
        for (int conv = 0; conv < 3; conv++) {
            for (int s = 0; s < 4; s++) H.step(T, 0, pick_distinct(g, NE, K), rand_weights(g, K), 0, false);
            T.conversation_end();
        }
        T.save_usage();
        for (int gid = 0; gid < T.n_managed(); gid++) { tot.push_back(T.total_of(gid)); cv.push_back(T.conv_of(gid)); }
        nconv = T.conversations();
    }
    bool same2 = true;
    {
        Tiers T(H.ck, nullptr, *H.cpu, o);
        same2 = T.usage_loaded() && T.conversations() == nconv;
        for (int gid = 0; gid < T.n_managed(); gid++) same2 &= T.total_of(gid) == tot[(size_t)gid] && T.conv_of(gid) == cv[(size_t)gid];
    }
    // turn it into a version-1 file: header with version 1, totals only
    bool same1 = false;
    {
        FILE* f = _wfopen(widen(path).c_str(), L"rb");
        std::vector<u8> b;
        if (f) { u8 buf[65536]; size_t n; while ((n = fread(buf, 1, sizeof buf, f)) > 0) b.insert(b.end(), buf, buf + n); fclose(f); }
        const size_t nt = (size_t)(c.n_moe + (c.has_mtp ? 1 : 0)) * (size_t)NE * 8;
        if (b.size() == 32 + 2 * nt + 8) {
            b.resize(32 + nt);
            const u32 v1 = 1;
            memcpy(b.data() + 8, &v1, 4);
            f = _wfopen(widen(path).c_str(), L"wb");
            if (f) { fwrite(b.data(), 1, b.size(), f); fclose(f); }
            Tiers T(H.ck, nullptr, *H.cpu, o);
            same1 = T.usage_loaded() && T.conversations() == 0;
            for (int gid = 0; gid < T.n_managed(); gid++) same1 &= T.total_of(gid) == tot[(size_t)gid] && T.conv_of(gid) == 0;
        }
    }
    u64 used = 0;
    for (u64 x : cv) used += x > 0;
    report("U: usage file v2 (uses + conversations) round trip; a v1 file still loads", same2 && same1 && nconv == 3,
           strf("(%llu conversations, %llu experts used by at least one)", (unsigned long long)nconv, (unsigned long long)used));
    DeleteFileW(widen(path).c_str());
}

// ------------------------------------------------------------------------------------------------ E: the ExpertProvider adapter
// Drives Tiers only through nc::ExpertProvider, with the calling pattern of src/model/engine.cpp, for a few "tokens"
// of n_ord MoE blocks each. A small hot set per block is routed again and again: it must end up in VRAM through
// end_token() -> rebalance when a slab is present.
// starved: the adaptive rate of TierProviderOptions (second series): 1 promotion per token, 4 while the load average
// exceeds 0.5 loads per token (every token of this test loads experts). The hot set can then only be promoted within
// the test's tokens thanks to the starved rate (checked: tokens - 4 < hot experts, and tokens_starved() counts).
static void test_provider(Harness& H, const Sizes& S, bool async = true, bool starved = false) {
    const ModelConfig& c = H.cfg;
    const int K = c.top_k, NE = c.n_experts;
    TierOptions o;
    o.ram_bytes = (size_t)S.ramB * ((H.rec + 63) & ~(size_t)63);
    o.vram_slots = H.slab ? S.vramB : 0;
    o.n_moe = S.n_ord;
    o.verbose = false;
    Tiers T(H.ck, H.slab, *H.cpu, o);
    T.load_initial();
    TierProviderOptions po;
    po.rebalance_moves = starved ? 1 : 2;
    po.rebalance_moves_starved = starved ? 4 : 0;
    po.rebalance_starved_loads = 0.5;
    po.rebalance_async = async;
    TierProvider tp(T, po);
    ExpertProvider* P = &tp;
    Rng g(2718);
    // hot set: experts that start on SSD
    std::vector<std::vector<int>> hot((size_t)S.n_ord);
    for (int ord = 0; ord < S.n_ord; ord++) {
        std::vector<int> es = experts_in(T, ord, NE, Tiers::SSD);
        // as many as VRAM can take (all of them must be promoted), at least one
        const int nh = H.slab ? std::max(1, std::min(K / 2 + 1, T.n_vram_slots() / S.n_ord)) : K / 2 + 1;
        for (int i = 0; i < nh && i < (int)es.size(); i++) hot[(size_t)ord].push_back(es[es.size() - 1 - (size_t)i]);
    }
    const int tokens = H.cpu->fast() ? 14 : 40;
    double worst = 0;
    bool ok = true;
    std::vector<int> gs;
    std::vector<f32> gw, zc((size_t)H.d.L), zg((size_t)H.d.L);
    u64 fin = 0, nofin = 0;
    for (int t = 0; t < tokens; t++) {
        for (int ord = 0; ord < S.n_ord; ord++) {
            std::vector<int> ids = hot[(size_t)ord];
            const bool only_hot = t % 4 == 3;                 // some steps route the hot set alone (VRAM-only once promoted)
            while (!only_hot && (int)ids.size() < K) { const int e = g.below(NE); if (std::find(ids.begin(), ids.end(), e) == ids.end()) ids.push_back(e); }
            const std::vector<f32> w = rand_weights(g, (int)ids.size());
            const int ri = (t + ord) % 3;
            const f32* r = H.rs[(size_t)ri].data();
            P->begin(ord, ids.data(), w.data(), (int)ids.size(), gs, gw);
            const int n_gpu = (int)gs.size();
            std::fill(zg.begin(), zg.end(), 0.0f);
            std::fill(zc.begin(), zc.end(), 0.0f);
            if (n_gpu > 0) {
                gpu::upload(H.r_dev, r, (size_t)H.d.L * sizeof(f32));
                int n = n_gpu;
                gpu::experts_run(H.slab, H.r_dev, H.z_dev, 1, &n, gs.data(), gw.data(), c.act_clamp);
            }
            if (P->has_cpu_work() || n_gpu == 0) { P->finish(r, zc.data()); fin++; } else nofin++;
            if (n_gpu > 0) gpu::download(zg.data(), H.z_dev, (size_t)H.d.L * sizeof(f32));
            std::vector<int> gl;
            for (int e : ids) gl.push_back(ord * NE + e);
            H.ensure(gl, ri);
            double ma = 0, md = 0;
            for (int q = 0; q < H.d.L; q++) {
                double ref = 0;
                for (size_t i = 0; i < gl.size(); i++) ref += (double)w[i] * H.memo[(u64)gl[i] * 16 + (u64)ri][(size_t)q];
                const double dl = (double)zc[(size_t)q] + (double)zg[(size_t)q] - ref;
                if (!(dl == dl)) md = 1e30;
                ma = std::max(ma, std::fabs(ref));
                md = std::max(md, std::fabs(dl));
            }
            worst = std::max(worst, ma == 0 ? (md == 0 ? 0.0 : 1e30) : md / ma);
        }
        P->end_token();
        ok &= tables_ok(T);
    }
    int hot_vram = 0, hot_n = 0;
    for (int ord = 0; ord < S.n_ord; ord++)
        for (int e : hot[(size_t)ord]) { hot_n++; hot_vram += T.tier_of(ord * NE + e) == Tiers::VRAM; }
    const Tiers::Stats st = T.stats();
    const std::string line = P->stats_line();
    bool promo_ok = !H.slab || (hot_vram == hot_n && st.promotions >= (u64)hot_n && nofin > 0);
    if (starved) promo_ok &= tp.tokens_starved() >= (u64)(tokens - 2) && (!H.slab || !H.cpu->fast() || tokens - 4 < hot_n);      // real checkpoint: rate 1 alone could not have done it
    else promo_ok &= tp.tokens_starved() == 0;
    report(starved ? "E: TierProvider (engine calling pattern), adaptive promotion rate (1, starved 4)" :
           async ? "E: TierProvider (engine calling pattern), asynchronous promotions" : "E: TierProvider (engine calling pattern), synchronous promotions", ok && worst <= 1e-4 && promo_ok && tp.tokens() == (u64)tokens && !line.empty(),
           strf("(%d tokens, max rel err %.2e; %d/%d hot experts promoted to VRAM, %llu steps with finish, %llu without)", tokens, worst, hot_vram, hot_n,
                (unsigned long long)fin, (unsigned long long)nofin));
    printf("E: %s\n", line.c_str());
}

// shrink_vram(drop) followed by retain(): what the ingestion pass does with the experts it dropped and reads again from the SSD.
// They go into free RAM slots, then over colder residents of the ordinals released by retain_free, never over the others;
// their records are those of a read; nothing moves before retain_commit().
static void test_retain(Harness& H) {
    const ModelConfig& c = H.cfg;
    const int NE = c.n_experts, NV = 48, KEEP = 16, NR = 40;
    if (!H.slab || c.n_moe < 2 || 2 * NE < NV + NR + 16 || NE < 60) { report("V6: dropped experts kept (retain)", true, "(skipped)"); return; }
    gpu::ExpertSlab* slab = gpu::slab_create(c, NV, 8);
    gpu::ExpertSlab* saved = H.slab;
    H.slab = slab;
    bool ok = true;
    int kept[2] = {}, bytes_bad = 0, taken_b = 0;
    for (int part = 0; part < 2; part++) {
        TierOptions o;
        o.ram_bytes = (size_t)NR * ((H.rec + 63) & ~(size_t)63);
        o.vram_slots = NV;
        o.n_moe = 2;
        o.verbose = false;
        o.interleave = true;                                // residents of both ordinals in both tiers
        Tiers T(H.ck, slab, *H.cpu, o);
        T.load_initial();
        // heat: the 32 experts to be dropped 100 + slot, the RAM residents 1 .. 40, except 4 of ordinal 0 at 1000
        std::vector<u32> counts((size_t)T.n_managed(), 0);
        std::vector<int> drop, ram;
        int hot = 0;
        for (int g = 0; g < T.n_managed(); g++) {
            const int s = T.slot_of(g);
            if (T.tier_of(g) == Tiers::VRAM && s >= KEEP) { drop.push_back(g); counts[(size_t)g] = (u32)(100 + s); }
            else if (T.tier_of(g) == Tiers::RAM) { ram.push_back(g); counts[(size_t)g] = g < NE && hot < 4 ? (hot++, 1000u) : (u32)(1 + s); }
        }
        T.add_counts(counts.data(), 1, false);
        T.retain_open();
        ok &= T.shrink_vram(KEEP, true) == NV - KEEP;
        for (int g : drop) ok &= T.tier_of(g) == Tiers::SSD && T.retain_wanted(g);
        for (int g : ram) ok &= !T.retain_wanted(g);
        T.retain_free(0);                                   // ordinal 1 is still being read
        if (part) for (int i = 0; i < 6; i++) ok &= !T.retain(ram[(size_t)i], nullptr);     // (not dropped: refused before the record is read)
        std::vector<std::vector<u8>> can(drop.size(), std::vector<u8>(H.rec));
        for (size_t i = 0; i < drop.size(); i++) H.read_canonical(drop[i], can[i].data());
        std::vector<std::thread> th;
        std::atomic<int> next{0}, n_kept{0};
        for (int t = 0; t < 4; t++) th.emplace_back([&] { for (int i; (i = next.fetch_add(1)) < (int)drop.size();) n_kept += T.retain(drop[(size_t)i], can[(size_t)i].data()); });
        for (auto& t : th) t.join();
        int cold0 = 0;
        for (int g : ram) { cold0 += g < NE && counts[(size_t)g] < 1000; ok &= T.tier_of(g) == Tiers::RAM; }
        for (int g : drop) ok &= T.tier_of(g) == Tiers::SSD;                                 // the tables have not moved
        kept[part] = T.retain_commit();
        ok &= kept[part] == n_kept.load() && kept[part] == std::min((int)drop.size(), cold0) && T.stats().retained == (u64)kept[part] && tables_ok(T);
        int in_ram = 0;
        std::vector<u8> rec(H.rec);
        for (int g : ram) taken_b += T.tier_of(g) != Tiers::RAM && (g >= NE || counts[(size_t)g] >= 1000);
        for (size_t i = 0; i < drop.size(); i++) {
            if (T.tier_of(drop[i]) != Tiers::RAM) continue;
            in_ram++;
            H.cpu->to_record(can[i].data(), rec.data(), false);
            bytes_bad += memcmp(rec.data(), T.ram_base() + (size_t)T.slot_of(drop[i]) * T.ram_stride(), H.rec) != 0;
        }
        ok &= in_ram == kept[part] && !T.retain_wanted(drop[0]) && T.quiescent();
        T.grow_vram(NV);
        // the manager works on: steps over the kept experts
        Rng rg(5);
        double worst = 0;
        for (int t = 0; t < 4; t++) {
            std::vector<int> ids;
            for (int g : drop) if (g / NE == (t & 1) && (int)ids.size() < c.top_k && T.tier_of(g) == Tiers::RAM) ids.push_back(g % NE);
            for (int e = 0; (int)ids.size() < c.top_k; e++) if (std::find(ids.begin(), ids.end(), e) == ids.end()) ids.push_back(e);
            worst = std::max(worst, H.step(T, t & 1, ids, rand_weights(rg, c.top_k), t % 3).err);
        }
        ok &= worst <= 1e-4;
        gpu::sync();
    }
    H.slab = saved;
    gpu::slab_free(slab);
    report("V6: dropped experts written into RAM by 4 threads over colder residents of a released ordinal", ok && bytes_bad == 0 && taken_b == 0 && kept[0] > 0,
           strf("(%d and %d of 32 kept; %d records differ; %d protected residents lost)", kept[0], kept[1], bytes_bad, taken_b));
}

// ------------------------------------------------------------------------------------------------ V: VRAM hand-over
// Tiers::shrink_vram + gpu::slab_shrink, as the engine does it when its attention caches grow (src/model/engine.cpp,
// Engine::handover). A slab of 48 slots in chunks of 8; the RAM arena is full; some experts of the vacated slots are hot
// (they must displace cold RAM residents), the others were never routed (they must become SSD experts). The first
// shrink happens BETWEEN begin() and finish() of a step that has GPU pairs in the vacated slots (kernel queued) and
// pinned RAM hits: the step's result must still be exact. Then steps + rebalance continue on the smaller slab, and a
// final shrink to 0 removes the VRAM tier altogether.
// set_heat after a step whose experts were all in VRAM: no finish() follows it (has_cpu_work() is false), and nothing is pending.
// This is what the ingestion of a second message meets (TierProvider::ingest_end).
static void test_set_heat(Harness& H) {
    const ModelConfig& c = H.cfg;
    const int NE = c.n_experts, K = c.top_k, NV = 48;
    if (!H.slab || c.n_moe < 2 || 2 * NE < NV + 56) { report("V7: set_heat after a step without CPU work", true, "(skipped)"); return; }
    gpu::ExpertSlab* slab = gpu::slab_create(c, NV, 8);
    {
        TierOptions o;
        o.ram_bytes = 40 * ((H.rec + 63) & ~(size_t)63);
        o.vram_slots = NV;
        o.n_moe = 2;
        o.verbose = false;
        Tiers T(H.ck, slab, *H.cpu, o);
        T.load_initial();
        int ord = 0;
        std::vector<int> ids = experts_in(T, 0, NE, Tiers::VRAM), slots, ranks;
        if ((int)ids.size() < K) ids = experts_in(T, ord = 1, NE, Tiers::VRAM);
        bool ok = (int)ids.size() >= K;
        if (ok) {
            ids.resize((size_t)K);
            T.begin_ranked(ord, ids.data(), K, slots, ranks);
            ok = !T.has_cpu_work() && (int)slots.size() == K;
            std::vector<f32> h((size_t)T.n_managed());
            for (size_t g = 0; g < h.size(); g++) h[g] = (f32)(g % 7);
            T.set_heat(h.data());
            for (size_t g = 0; g < h.size(); g++) ok &= std::fabs(T.heat_of((int)g) - h[g]) <= 1e-5f * h[g];
        }
        report("V7: set_heat after a step without CPU work", ok);
    }
    gpu::slab_free(slab);
}

static void test_vacate(Harness& H) {
    if (!H.slab) { printf("V: skipped (no GPU)\n"); return; }
    const ModelConfig& c = H.cfg;
    const int K = c.top_k, NE = c.n_experts;
    const int n_ord = std::min(2, c.n_moe);
    const int NV = 48, CH = 8, NR = 40;
    // V1..V4 are laid out for a real model (48 VRAM + 40 RAM experts, 56 experts of one MoE block): on a tiny
    // synthetic checkpoint they failed / died and took the rest of `t_tier --ckpt <tiny>` (X6 only runs there) with them.
    if (n_ord * NE < NV + NR + 16 || NE < 56) {
        printf("V1-V4: skipped on this checkpoint (%d managed experts, %d per MoE block: the scenario needs %d and 56); V5 covers the hand-over here\n",
               n_ord * NE, NE, NV + NR + 16);
        return;
    }
    gpu::ExpertSlab* slab = gpu::slab_create(c, NV, CH);
    gpu::ExpertSlab* saved = H.slab;
    H.slab = slab;
    const size_t stride = (H.rec + 255) & ~(size_t)255;
    bool ok_bytes = gpu::slab_chunk_slots(slab) == CH && gpu::slab_bytes(slab) == (size_t)NV * stride && gpu::slab_shrink_target(slab, 1) == NV - CH &&
                    gpu::slab_shrink_target(slab, (size_t)CH * stride + 1) == NV - 2 * CH && gpu::slab_shrink_target(slab, (size_t)1 << 40) == 0;
    TierOptions o;
    o.ram_bytes = (size_t)NR * ((H.rec + 63) & ~(size_t)63);
    o.vram_slots = NV;
    o.n_moe = n_ord;
    o.verbose = false;
    o.half_life_tokens = 1e9;          // no decay: heat = number of uses (the policy decisions below are then predictable)
    Tiers T(H.ck, slab, *H.cpu, o);
    T.load_initial();                  // no usage file: VRAM = ids 0..47, RAM = ids 48..87 (ascending global id)
    int nr0 = 0, nv0 = 0;
    bool ok = tables_ok(T, &nr0, &nv0) && nv0 == NV && nr0 == NR;
    // hot: the experts of VRAM slots 36..43; cold: the other experts of the slots 32..47 that will be released (never routed)
    std::vector<int> hot, cold;
    for (int g = 0; g < T.n_managed(); g++) {
        if (T.tier_of(g) != Tiers::VRAM) continue;
        const int s = T.slot_of(g);
        if (s >= 36 && s < 44) hot.push_back(g);
        if (s >= 32 && (s < 36 || s >= 44)) cold.push_back(g);
    }
    Rng rg(77);
    double worst = 0;
    auto step_of = [&](const std::vector<int>& gl, int ri) {       // one step of ordinal gl[0] / NE with these globals
        const int ord = gl[0] / NE;
        std::vector<int> ids;
        for (int g : gl) ids.push_back(g % NE);
        return H.step(T, ord, ids, rand_weights(rg, (int)ids.size()), ri);
    };
    // warm-up: route each hot expert 3 times (with RAM residents of its ordinal, so that RAM hits are pinned too)
    for (int rep = 0; rep < 3; rep++)
        for (int g : hot) {
            std::vector<int> gl = {g};
            const int ord = g / NE;
            for (int e = 0; (int)gl.size() < K && e < NE; e++) {
                const int x = ord * NE + e;
                if (T.tier_of(x) == Tiers::RAM && (rg.below(3) == 0) && std::find(gl.begin(), gl.end(), x) == gl.end()) gl.push_back(x);
            }
            worst = std::max(worst, step_of(gl, rep % 3).err);
        }
    ok &= tables_ok(T);
    // ---- shrink to 32 slots in the middle of a step: GPU pairs in slots >= 32 queued, RAM hits pinned
    std::vector<int> gl;
    for (int g : hot) if (T.slot_of(g) >= 32 && (int)gl.size() < K / 2 && (gl.empty() || gl[0] / NE == g / NE)) gl.push_back(g);
    const int ord = gl.empty() ? 0 : gl[0] / NE;
    for (int e = 0; (int)gl.size() < K && e < NE; e++) {
        const int x = ord * NE + e;
        if (T.tier_of(x) == Tiers::RAM && std::find(gl.begin(), gl.end(), x) == gl.end()) gl.push_back(x);
    }
    bool mid_ok = (int)gl.size() == K;
    const Tiers::Stats s0 = T.stats();
    size_t freed = 0;
    int vac_n = -1;
    H.between = [&] {
        mid_ok &= T.has_cpu_work();
        vac_n = T.shrink_vram(32);
        freed = gpu::slab_shrink(slab, 32);
    };
    std::vector<int> ids;
    for (int g : gl) ids.push_back(g % NE);
    const Harness::Out mo = H.step(T, ord, ids, rand_weights(rg, K), 1);
    H.between = nullptr;
    mid_ok &= mo.n_gpu > 0 && mo.err <= 1e-4;
    const Tiers::Stats s1 = T.stats();
    int nr1 = 0, nv1 = 0;
    bool post = tables_ok(T, &nr1, &nv1) && T.n_vram_slots() == 32 && gpu::slab_slots(slab) == 32 && freed == (size_t)16 * stride && vac_n == 16;
    int hot_ram = 0, hot_out = 0, cold_ssd = 0;
    for (int g : hot) if (T.tier_of(g) != Tiers::VRAM) { hot_out++; hot_ram += T.tier_of(g) == Tiers::RAM; }
    for (int g : cold) cold_ssd += T.tier_of(g) == Tiers::SSD;
    // the 8 hot experts have heat >= 3 > 0 = heat of the never-routed RAM residents (there are more than 8): all to RAM,
    // each evicting one of those; the 8 never-routed ones (heat 0, not hotter than anything) become SSD experts
    post &= hot_ram == hot_out && hot_out == 8 && cold_ssd == 8 && (int)cold.size() == 8 && nr1 == NR && nv1 == 32 &&
            s1.vac_to_ram == (u64)hot_out && s1.vac_to_ssd == (u64)(16 - hot_out) && s1.vac_evictions == (u64)hot_out && s1.vac_slots == 16 &&
            s1.vac_calls == s0.vac_calls + 1;
    report("V1: shrink_vram(32) + slab_shrink between begin() and finish(): the pending step is exact, tables consistent", ok && ok_bytes && mid_ok && post,
           strf("(step error %.2e, %d GPU pairs; %zu bytes released; vacated 16 slots: %d hot experts to RAM, %d cold to SSD, %llu RAM residents evicted)",
                mo.err, mo.n_gpu, freed, hot_ram, cold_ssd, (unsigned long long)s1.vac_evictions));
    // ---- continue: random steps over everything (vacated experts included) + rebalance; no slot >= 32 may come back
    bool cont = true;
    int max_slot = -1;
    for (int t = 0; t < 12; t++) {
        for (int o2 = 0; o2 < n_ord; o2++) {
            std::vector<int> g2;
            for (int g : hot) if (g / NE == o2 && (int)g2.size() < 2) g2.push_back(g);
            while ((int)g2.size() < K) { const int x = o2 * NE + rg.below(NE); if (std::find(g2.begin(), g2.end(), x) == g2.end()) g2.push_back(x); }
            std::vector<int> id2;
            for (int g : g2) id2.push_back(g % NE);
            const Harness::Out so = H.step(T, o2, id2, rand_weights(rg, K), (t + o2) % 3);
            worst = std::max(worst, so.err);
            for (int s : H.gs) max_slot = std::max(max_slot, s);
        }
        T.rebalance(2);
        cont &= tables_ok(T) && T.n_vram_slots() == 32;
    }
    const int promos = (int)(T.stats().promotions - s1.promotions);
    report("V2: steps + rebalance after the shrink use only the remaining slots", cont && max_slot < 32 && worst <= 1e-4,
           strf("(max slot %d, %d promotions, max rel err %.2e)", max_slot, promos, worst));
    // ---- shrink to 0: no VRAM tier left
    const int n0 = T.shrink_vram(0);
    const size_t f0 = gpu::slab_shrink(slab, 0);
    int nr2 = 0, nv2 = 0;
    bool zero = tables_ok(T, &nr2, &nv2) && nv2 == 0 && T.n_vram_slots() == 0 && gpu::slab_slots(slab) == 0 && f0 == (size_t)32 * stride && n0 == 32 &&
                T.rebalance(4) == 0;
    double w0 = 0;
    for (int t = 0; t < 6; t++) {
        std::vector<int> g2;
        while ((int)g2.size() < K) { const int x = rg.below(NE); if (std::find(g2.begin(), g2.end(), x) == g2.end()) g2.push_back(x); }
        const Harness::Out so = step_of(g2, t % 3);
        w0 = std::max(w0, so.err);
        zero &= so.n_gpu == 0;
    }
    report("V3: shrink to 0 slots: every expert in RAM / SSD, steps exact without a VRAM tier, rebalance is a no-op", zero && w0 <= 1e-4,
           strf("(%d experts vacated, %zu bytes released, %d in RAM, max rel err %.2e)", n0, f0, nr2, w0));
    printf("V: %s\n", TierProvider(T).stats_line().c_str());
    H.slab = saved;
    gpu::slab_free(slab);

    // ---- V4: shrink BEFORE the first begin() (what the engine does when a long context is reserved at start), with
    // the heat prior of a usage file: the vacated experts are the least used of the VRAM tier but still hotter than the
    // never-used RAM residents, so they must move into RAM (no slot may count as pinned before any step).
    const std::string up = exe_dir() + "/t_tier_vac_usage.bin";
    DeleteFileW(widen(up).c_str());
    {
        gpu::ExpertSlab* s1 = gpu::slab_create(c, NV, CH);
        TierOptions o1 = o;
        o1.usage_path = up;
        Tiers A(H.ck, s1, *H.cpu, o1);
        A.load_initial();
        std::vector<int> gs1;
        std::vector<f32> gw1, z1((size_t)H.d.L);
        // experts 0..55 of ordinal 0: expert e routed 60 - e times (descending totals), K at a time
        std::vector<int> pool;
        for (int r = 0; r < 60; r++) for (int e = 0; e < 56; e++) if (r < 60 - e) pool.push_back(e);
        for (size_t i = 0; i + (size_t)K <= pool.size(); i += (size_t)K) {
            std::vector<int> idk;
            for (size_t j = i; j < i + (size_t)K && j < pool.size(); j++) if (std::find(idk.begin(), idk.end(), pool[j]) == idk.end()) idk.push_back(pool[j]);
            const std::vector<f32> wk = rand_weights(rg, (int)idk.size());
            A.begin(0, idk.data(), wk.data(), (int)idk.size(), gs1, gw1);
            A.finish(H.rs[0].data(), z1.data());
        }
        A.save_usage();
        gpu::slab_free(s1);
    }
    {
        gpu::ExpertSlab* s2 = gpu::slab_create(c, NV, CH);
        TierOptions o2 = o;
        o2.usage_path = up;
        Tiers B(H.ck, s2, *H.cpu, o2);
        B.load_initial();
        std::vector<int> tail;
        for (int g = 0; g < B.n_managed(); g++) if (B.tier_of(g) == Tiers::VRAM && B.slot_of(g) >= NV - CH) tail.push_back(g);
        const int nv = B.shrink_vram(NV - CH);
        gpu::slab_shrink(s2, NV - CH);
        int in_ram = 0;
        for (int g : tail) in_ram += B.tier_of(g) == Tiers::RAM;
        int nr = 0, nvv = 0;
        const bool tab = tables_ok(B, &nr, &nvv);
        // and the moved experts are still exact (evaluated from their new RAM records)
        double we = 0;
        if (!tail.empty()) {
            H.slab = s2;
            std::vector<int> gl2(tail.begin(), tail.begin() + std::min((int)tail.size(), K));
            std::vector<int> id2;
            for (int g : gl2) id2.push_back(g % NE);
            we = H.step(B, gl2[0] / NE, id2, rand_weights(rg, (int)id2.size()), 2).err;
            H.slab = saved;
        }
        report("V4: shrink before the first begin(), heat from a usage file: the vacated experts move to RAM", B.usage_loaded() && tab && nv == CH &&
               (int)tail.size() == CH && in_ram == CH && nr == NR && nvv == NV - CH && B.stats().vac_evictions == (u64)CH && we <= 1e-4,
               strf("(%d of %zu vacated experts in RAM, %llu cold residents evicted, step error %.2e)", in_ram, tail.size(),
                    (unsigned long long)B.stats().vac_evictions, we));
        gpu::slab_free(s2);
    }
    // ---- V4d: the same with drop (what the ingestion pass uses): SSD experts at once, the RAM tier untouched
    {
        gpu::ExpertSlab* s2 = gpu::slab_create(c, NV, CH);
        TierOptions o2 = o;
        o2.usage_path = up;
        Tiers B(H.ck, s2, *H.cpu, o2);
        B.load_initial();
        std::vector<int> tail, ram0, ram1;
        for (int g = 0; g < B.n_managed(); g++) {
            if (B.tier_of(g) == Tiers::VRAM && B.slot_of(g) >= NV - CH) tail.push_back(g);
            ram0.push_back(B.tier_of(g) == Tiers::RAM ? B.slot_of(g) : -1);
        }
        const int nv = B.shrink_vram(NV - CH, true);
        gpu::slab_shrink(s2, NV - CH);
        int on_ssd = 0;
        for (int g : tail) on_ssd += B.tier_of(g) == Tiers::SSD;
        for (int g = 0; g < B.n_managed(); g++) ram1.push_back(B.tier_of(g) == Tiers::RAM ? B.slot_of(g) : -1);
        const bool tab = tables_ok(B);
        double we = 0;
        if (!tail.empty()) {
            H.slab = s2;
            std::vector<int> id2;
            for (size_t i = 0; i < tail.size() && (int)i < K; i++) id2.push_back(tail[i] % NE);
            we = H.step(B, tail[0] / NE, id2, rand_weights(rg, (int)id2.size()), 2).err;
            H.slab = saved;
        }
        report("V4d: shrink with drop: the vacated experts go to the SSD, no RAM resident moves, steps exact", tab && nv == CH && on_ssd == CH &&
               ram0 == ram1 && B.stats().vac_evictions == 0 && B.stats().vac_to_ssd == (u64)CH && we <= 1e-4, strf("(%d on the SSD, step error %.2e)", on_ssd, we));
        gpu::slab_free(s2);
    }
    DeleteFileW(widen(up).c_str());
}

// A hand-over while promotions are held back (hold_promoted, as the engine runs them: a copy that is complete changes over only
// between two steps). Their slots are among those released, since a promotion takes the slot of the coldest expert and those lie at
// the end of the slab: no expert may be left in a slot that is gone, now or when the promotions are drained later.
static void test_vacate_held(Harness& H) {
    const ModelConfig& c = H.cfg;
    const int NE = c.n_experts, K = c.top_k, NV = 24, KEEP = 8, NR = 60;
    if (!H.slab || c.n_moe < 2 || NE < 100) { report("V0: hand-over with promotions held back", true, "(skipped)"); return; }
    gpu::ExpertSlab* slab = gpu::slab_create(c, NV, 8);
    gpu::ExpertSlab* saved = H.slab;
    H.slab = slab;
    TierOptions o;
    o.ram_bytes = (size_t)NR * ((H.rec + 63) & ~(size_t)63);
    o.vram_slots = NV;
    o.n_moe = 2;
    o.verbose = false;
    o.half_life_tokens = 6;
    o.promote_stream = true;
    o.promote_ratio = 1.0f;
    o.promote_margin = 0.2f;
    std::unique_ptr<Tiers> tp(new Tiers(H.ck, slab, *H.cpu, o));
    Tiers& T = *tp;
    T.load_initial();
    T.hold_promoted(true);
    Rng rg(43);
    int rounds = 0, held = 0, wrong = 0;
    double worst = 0;
    for (int t = 0; t < 200; t++) {
        const int base = (t / 8 * 7) % (NE - 40);
        for (int ord = 0; ord < 2; ord++) {
            std::vector<int> ids;
            while ((int)ids.size() < K) { const int e = base + rg.below(rg.below(3) ? 16 : 40); if (std::find(ids.begin(), ids.end(), e) == ids.end()) ids.push_back(e); }
            worst = std::max(worst, H.step(T, ord, ids, rand_weights(rg, K), t % 3).err);
        }
        T.promote_async(2);
        if (t % 8 == 7) {                                             // promotions issued just now: the engine shrinks the slab here
            held += T.promote_outstanding();
            T.shrink_vram(KEEP);
            gpu::slab_shrink(slab, KEEP);
            const bool now = tables_ok(T);
            T.promote_drain();
            wrong += !now || !tables_ok(T);
            rounds++;
            if (wrong) break;                                         // (a further step would end the test: a slot that does not exist)
            gpu::slab_grow(slab, NV, 0);
            T.grow_vram(gpu::slab_slots(slab));
        } else T.swap_promoted();
    }
    T.promote_drain();
    gpu::sync();
    tp.reset();
    H.slab = saved;
    gpu::slab_free(slab);
    report("V0: hand-over with promotions held back: no expert stays in a slot that is gone", wrong == 0 && rounds == 25 && held > 10 && worst <= 1e-4,
           strf("(%d hand-overs, %d promotions outstanding, %d with a wrong table; max rel err %.2e)", rounds, held, wrong, worst));
}

// ------------------------------------------------------------------------------------------------ V5: hand-over storm
// Random steps over a pool of experts with a TIGHT arena (top_k + 6 records: evictions and misses all the
// time), speculative reads (prefetch between begin() and finish(), the engine's pattern), rebalance between steps, and
// the slab shrinking one chunk at a time at random moments — between steps AND between begin() and finish() of a step
// whose GPU pairs are queued — until no VRAM tier is left; then more steps. Every step is compared with the scalar
// reference; after every step the tables are audited, no slot at or beyond the current slab size may be handed out,
// and every routed id must be counted in exactly one of hits_vram / hits_ram / misses / pf_used_inflight.
static void test_vacate_storm(Harness& H, u64 seed) {
    if (!H.slab) { printf("V5: skipped (no GPU)\n"); return; }
    const ModelConfig& c = H.cfg;
    const int K = c.top_k, NE = c.n_experts;
    const int n_ord = std::min(2, c.n_moe);
    const int CH = 4, NV = std::min(48, std::max(CH, (n_ord * NE / 3) / CH * CH)), NR = K + 6;
    gpu::ExpertSlab* slab = gpu::slab_create(c, NV, CH);
    gpu::ExpertSlab* saved = H.slab;
    H.slab = slab;
    TierOptions o;
    o.ram_bytes = (size_t)NR * ((H.rec + 63) & ~(size_t)63);
    o.vram_slots = NV;
    o.n_moe = n_ord;
    o.verbose = false;
    o.half_life_tokens = 15;
    Tiers T(H.ck, slab, *H.cpu, o);
    T.load_initial();
    // pool per ordinal: the first experts of each (ordinal 0 holds the initial VRAM + RAM residents), small enough for
    // the scalar reference (one evaluation per (expert, input vector): the input vector is tied to the expert set)
    std::vector<std::vector<int>> pool((size_t)n_ord);
    for (int od = 0; od < n_ord; od++)
        for (int e = 0; e < std::min(NE, od == 0 ? NV + NR + 8 : 24); e++) pool[(size_t)od].push_back(e);
    Rng g(seed);
    auto pick = [&](int od, int n) {
        std::vector<int> v;
        const std::vector<int>& p = pool[(size_t)od];
        n = std::min(n, (int)p.size());
        while ((int)v.size() < n) {
            const double u = g.uni();
            const int e = p[(size_t)std::min((int)p.size() - 1, (int)(u * u * (double)p.size()))];      // skewed: a hot head
            if (std::find(v.begin(), v.end(), e) == v.end()) v.push_back(e);
        }
        return v;
    };
    const int STEPS = 220;
    double worst = 0;
    bool ok = true, slots_ok = true;
    int shrinks_mid = 0, shrinks_between = 0, steps_after_zero = 0, n_bad = 0;
    u64 routed = 0;
    auto shrink_one = [&] {
        const int keep = T.n_vram_slots() - CH;
        if (keep < 0) return false;
        T.shrink_vram(keep);
        gpu::slab_shrink(slab, keep);
        return true;
    };
    for (int s = 0; s < STEPS; s++) {
        const int od = g.below(n_ord);
        const std::vector<int> ids = pick(od, K);
        const std::vector<f32> w = rand_weights(g, (int)ids.size());
        const int mode = g.below(16);
        bool mid = false;
        H.between = [&] {
            if (mode < 10) {                                      // the engine's lookahead: a prediction for another step
                const int o2 = g.below(n_ord);
                const std::vector<int> pf = pick(o2, std::min(6, K + 2));
                T.prefetch(o2, pf.data(), (int)pf.size());
            }
            if (mode == 10) mid = shrink_one();                   // the slab shrinks while this step is pending
        };
        const Harness::Out so = H.step(T, od, ids, w, (od * 7 + ids[0]) % 3);
        H.between = nullptr;
        shrinks_mid += mid;
        routed += (u64)ids.size();
        worst = std::max(worst, so.err);
        if (!(so.err <= 1e-4)) n_bad++;
        if (!mid) for (int sl : H.gs) slots_ok &= sl >= 0 && sl < T.n_vram_slots();      // (after a mid-step shrink gs is stale by design)
        ok &= tables_ok(T) && T.n_vram_slots() == gpu::slab_slots(slab);
        if (T.n_vram_slots() == 0) steps_after_zero++;
        if (g.below(3) == 0) T.rebalance(1 + g.below(2));
        if (g.below(20) == 0) shrinks_between += shrink_one();
        ok &= tables_ok(T) && T.n_vram_slots() == gpu::slab_slots(slab);
    }
    T.prefetch_wait();
    int nr = 0, nv = 0;
    ok &= tables_ok(T, &nr, &nv) && nv <= T.n_vram_slots() && nr <= NR;
    const Tiers::Stats st = T.stats();
    const bool counted = st.hits_vram + st.hits_ram + st.misses + st.pf_used_inflight == routed;
    const bool vac = st.vac_slots == (u64)(NV - T.n_vram_slots()) && st.vac_calls == (u64)(shrinks_mid + shrinks_between);
    report(strf("V5: hand-over storm (seed %llu)", (unsigned long long)seed).c_str(),
           ok && slots_ok && n_bad == 0 && counted && vac && shrinks_mid + shrinks_between == NV / CH && T.n_vram_slots() == 0 &&
               (NV / CH < 6 || (shrinks_mid > 0 && shrinks_between > 0)) && H.api_ok,      // (a tiny slab has too few chunks for both kinds)
           strf("(%d steps, max rel err %.2e, %d steps wrong; slab %d -> %d slots in %d shrinks between steps + %d in the middle of a step; %d steps without "
                "a VRAM tier; vacated: %llu to RAM, %llu to SSD, %llu evictions for them; %llu misses, %llu promotions, %llu speculative reads; counters %s)",
                STEPS, worst, n_bad, NV, T.n_vram_slots(), shrinks_between, shrinks_mid, steps_after_zero, (unsigned long long)st.vac_to_ram,
                (unsigned long long)st.vac_to_ssd, (unsigned long long)st.vac_evictions, (unsigned long long)st.misses, (unsigned long long)st.promotions,
                (unsigned long long)st.pf_reads, counted && vac ? "consistent" : "INCONSISTENT"));
    H.slab = saved;
    gpu::slab_free(slab);
}

// ------------------------------------------------------------------------------------------------ F: prefetch
// Speculative reads (tier.h "prefetch"): every step is still compared with the scalar reference, whatever was
// prefetched, routed at once, never routed, evicted, duplicated or offered far beyond the arena.
static u64 aligned_len(Harness& H, int g) {
    const ExpertLoc& l = H.loc(g);
    return ((l.offset + H.rec + 4095) & ~4095ull) - (l.offset & ~4095ull);
}
// n distinct experts of `ord` that are on the SSD and not in `avoid`
static std::vector<int> ssd_pick(const Tiers& T, int ord, int NE, Rng& g, int n, const std::vector<int>& avoid = {}) {
    std::vector<int> v;
    for (int e : experts_in(T, ord, NE, Tiers::SSD)) if (std::find(avoid.begin(), avoid.end(), e) == avoid.end()) v.push_back(e);
    for (size_t i = v.size(); i > 1; i--) std::swap(v[i - 1], v[(size_t)g.below((int)i)]);
    if ((int)v.size() < n) die("test: ordinal %d has only %zu usable experts on SSD, %d needed", ord, v.size(), n);
    v.resize((size_t)n);
    return v;
}
static std::vector<int> cat(std::vector<int> a, const std::vector<int>& b) { a.insert(a.end(), b.begin(), b.end()); return a; }

static void test_prefetch_scenarios(Harness& H, const Sizes& S) {
    const ModelConfig& c = H.cfg;
    const int K = c.top_k, NE = c.n_experts;
    const size_t stride = (H.rec + 63) & ~(size_t)63;
    const int n_ord = S.n_ord, o0 = 0, o1 = n_ord - 1;
    const int extra = 4;
    TierOptions o;
    o.ram_bytes = (size_t)(K + extra) * stride;
    o.n_moe = n_ord;
    o.lock_memory = false;
    o.verbose = false;
    Tiers T(H.ck, nullptr, *H.cpu, o);
    Rng g(9001);
    int ri = 0;
    double worst = 0;
    auto step = [&](int ord, const std::vector<int>& ids) {
        Harness::Out r = H.step(T, ord, ids, rand_weights(g, (int)ids.size()), ri++ % 3);
        worst = std::max(worst, r.err);
        return r.err <= 1e-4 && r.resident && tables_ok(T);
    };
    auto sum_len = [&](int ord, const std::vector<int>& es) { u64 s = 0; for (int e : es) s += aligned_len(H, ord * NE + e); return s; };
    auto all_in = [&](int ord, const std::vector<int>& es, Tiers::Tier t) { bool ok = true; for (int e : es) ok &= T.tier_of(ord * NE + e) == t; return ok; };

    // F1: prefetched, read complete -> plain RAM hits; a duplicate in the list is ignored; exactly one read per expert
    {
        const int na = std::min(3, K);
        const std::vector<int> A = ssd_pick(T, o0, NE, g, na);
        std::vector<int> list = A;
        list.push_back(A[0]);
        T.prefetch(o0, list.data(), (int)list.size());
        T.prefetch_wait();
        Tiers::Stats st = T.stats();
        bool ok = all_in(o0, A, Tiers::RAM) && st.pf_reads == (u64)na && st.pf_queued == (u64)na && st.pf_resident == 1 && st.misses == 0 &&
                  st.pf_bytes == sum_len(o0, A) && T.prefetch_outstanding() == 0 && tables_ok(T);
        const std::vector<int> fill = ssd_pick(T, o0, NE, g, K - na, A);
        ok &= step(o0, cat(A, fill));
        st = T.stats();
        ok &= st.hits_ram == (u64)na && st.misses == (u64)(K - na) && st.pf_used_ready == (u64)na && st.pf_used_inflight == 0 && st.pf_wasted == 0 &&
              st.bytes_read == sum_len(o0, fill) && st.pf_bytes == sum_len(o0, A);
        report("F1: prefetch, read complete -> RAM hits at the predicted step, one read per expert", ok,
               strf("(%d prefetched, %llu ready at begin, %llu misses)", na, (unsigned long long)st.pf_used_ready, (unsigned long long)st.misses));
        // F2: ids that are already resident are ignored
        const Tiers::Stats b = T.stats();
        const std::vector<int> res = cat(A, fill);
        T.prefetch(o0, res.data(), (int)res.size());
        T.prefetch_wait();
        st = T.stats();
        report("F2: prefetch of experts that are already in RAM does nothing", st.pf_resident == b.pf_resident + (u64)K && st.pf_reads == b.pf_reads &&
               st.pf_queued == b.pf_queued && st.evictions == b.evictions && tables_ok(T));
    }
    // F3: prefetched and routed at once: in flight -> the step waits for the SAME read; still queued -> an ordinary miss
    {
        T.reset_stats();
        const int nb = std::min(4, K);
        const std::vector<int> B = ssd_pick(T, o0, NE, g, nb);
        const std::vector<int> fill = ssd_pick(T, o0, NE, g, K - nb, B);
        T.prefetch(o0, B.data(), nb);
        bool ok = step(o0, cat(B, fill));
        const Tiers::Stats st = T.stats();
        ok &= st.pf_used_inflight + st.pf_used_ready + st.pf_late == (u64)nb && st.misses == st.pf_late + (u64)(K - nb) &&
              st.hits_ram == st.pf_used_ready && st.bytes_read + st.pf_bytes == sum_len(o0, B) + sum_len(o0, fill) && st.pf_wasted == 0 &&
              T.prefetch_outstanding() == 0 && all_in(o0, B, Tiers::RAM);
        report("F3: prefetch routed immediately: taken over in flight or read as a miss, never read twice", ok,
               strf("(%d ids: %llu in flight, %llu ready, %llu still queued -> miss)", nb, (unsigned long long)st.pf_used_inflight,
                    (unsigned long long)st.pf_used_ready, (unsigned long long)st.pf_late));
    }
    // F4: prefetched, never routed: evictable after the predicted step, evicted (wasted), then routed as an ordinary miss
    {
        T.reset_stats();
        const int nc = std::min(3, K);
        const std::vector<int> C = ssd_pick(T, o0, NE, g, nc);
        T.prefetch(o0, C.data(), nc);
        T.prefetch_wait();
        bool ok = all_in(o0, C, Tiers::RAM);
        for (int s = 0; s < 2; s++) ok &= step(o0, ssd_pick(T, o0, NE, g, K, C));       // all-miss steps: C has no heat, it goes first
        Tiers::Stats st = T.stats();
        ok &= all_in(o0, C, Tiers::SSD) && st.pf_wasted == (u64)nc && st.pf_used_ready + st.pf_used_inflight + st.pf_used_later == 0;
        ok &= step(o0, cat(C, ssd_pick(T, o0, NE, g, K - nc, C)));
        st = T.stats();
        ok &= st.misses == (u64)(3 * K) && all_in(o0, C, Tiers::RAM);
        report("F4: prefetch never used: evicted after its step (wasted), later routed as an ordinary miss", ok,
               strf("(%llu wasted reads, %llu evictions)", (unsigned long long)st.pf_wasted, (unsigned long long)st.evictions));
    }
    // F4b: prefetched, not routed at its step, not evicted either (steps of hits only), then routed: a late use
    {
        T.reset_stats();
        const int nc = std::min(2, K);
        const std::vector<int> res = experts_in(T, o0, NE, Tiers::RAM);
        bool ok = (int)res.size() >= K;
        const std::vector<int> C = ssd_pick(T, o0, NE, g, nc);
        T.prefetch(o0, C.data(), nc);
        T.prefetch_wait();
        std::vector<int> hits(res.begin(), res.begin() + std::min((size_t)K, res.size()));
        hits.erase(std::remove_if(hits.begin(), hits.end(), [&](int e) { return T.tier_of(o0 * NE + e) != Tiers::RAM; }), hits.end());
        ok &= (int)hits.size() + nc >= K && step(o0, hits);                              // the prediction does not come true; nothing is evicted
        Tiers::Stats st = T.stats();
        ok &= st.misses == 0 && st.pf_used_ready == 0 && all_in(o0, C, Tiers::RAM);
        std::vector<int> ids = C;
        for (int e : hits) if ((int)ids.size() < K && T.tier_of(o0 * NE + e) == Tiers::RAM) ids.push_back(e);
        ok &= step(o0, ids);
        st = T.stats();
        ok &= st.pf_used_later == (u64)nc && st.misses == 0 && st.pf_wasted == 0 && st.pf_reads == (u64)nc;
        report("F4b: stale prefetch (not routed at its step, not evicted) used by a later step: a RAM hit", ok,
               strf("(%llu used later, %llu misses)", (unsigned long long)st.pf_used_later, (unsigned long long)st.misses));
    }
    // F5: protection until the predicted ordinal is routed; safety net after one begin() per managed ordinal
    if (n_ord >= 2) {
        T.reset_stats();
        const std::vector<int> D = ssd_pick(T, o1, NE, g, 2);
        T.prefetch(o1, D.data(), 2);
        T.prefetch_wait();
        bool ok = all_in(o1, D, Tiers::RAM);
        ok &= step(o0, ssd_pick(T, o0, NE, g, K));                 // K misses with K + 4 slots: everything else is evicted
        ok &= all_in(o1, D, Tiers::RAM) && T.stats().pf_wasted == 0;
        ok &= step(o1, cat(D, ssd_pick(T, o1, NE, g, K - 2, D)));
        Tiers::Stats st = T.stats();
        ok &= st.pf_used_ready == 2;
        const std::vector<int> E = ssd_pick(T, o1, NE, g, 2);
        T.prefetch(o1, E.data(), 2);
        T.prefetch_wait();
        for (int s = 0; s < n_ord - 1; s++) {                      // fewer begin() calls than managed ordinals: still protected
            ok &= step(o0, ssd_pick(T, o0, NE, g, K));
            ok &= all_in(o1, E, Tiers::RAM);
        }
        ok &= step(o0, ssd_pick(T, o0, NE, g, K));                 // the n_ord-th begin() without ordinal o1: protection over
        st = T.stats();
        ok &= all_in(o1, E, Tiers::SSD) && st.pf_wasted == 2;
        report("F5: prefetched experts are not evictable until their ordinal is routed (safety net: one token)", ok,
               strf("(%llu used, %llu wasted after the safety net)", (unsigned long long)st.pf_used_ready, (unsigned long long)st.pf_wasted));
    } else printf("F5 skipped (one MoE ordinal)\n");
    // F6: storms far larger than the arena, never routed, interleaved with all-miss steps: bounded, nothing breaks
    {
        T.reset_stats();
        bool ok = true;
        int max_out = 0;
        u64 offered = 0;
        for (int round = 0; round < 12; round++) {
            for (int rep = 0; rep < 3; rep++) {
                const int ord = (round + rep) % n_ord;
                const std::vector<int> big = pick_distinct(g, NE, std::min(NE, 3 * (K + extra)));
                T.prefetch(ord, big.data(), (int)big.size());
                offered += big.size();
                max_out = std::max(max_out, T.prefetch_outstanding());
            }
            if (round % 3 == 1) T.prefetch_wait();
            ok &= step(o0, ssd_pick(T, o0, NE, g, K));              // a step of K misses must always find K slots
            if (n_ord >= 2 && round % 4 == 3) ok &= step(o1, ssd_pick(T, o1, NE, g, K));
        }
        T.prefetch_wait();
        int n_ram = 0;
        ok &= tables_ok(T, &n_ram) && n_ram <= T.n_ram_slots() && max_out <= o.prefetch_queue + o.prefetch_inflight;
        const Tiers::Stats st = T.stats();
        ok &= st.pf_ids == offered && st.pf_queued == st.pf_reads + st.pf_cancelled + st.pf_late + st.pf_dropped &&
              st.pf_reads >= st.pf_used_ready + st.pf_used_inflight + st.pf_used_later + st.pf_wasted;
        report("F6: prefetch storms larger than the arena: bounded queue, steps of top_k misses still served", ok,
               strf("(%llu ids offered, %llu queued, %llu dropped, %llu cancelled, %llu reads, %llu wasted; at most %d outstanding)",
                    (unsigned long long)offered, (unsigned long long)st.pf_queued, (unsigned long long)st.pf_dropped, (unsigned long long)st.pf_cancelled,
                    (unsigned long long)st.pf_reads, (unsigned long long)st.pf_wasted, max_out));
    }
    // F7: the engine's pattern: prefetch for the NEXT step between begin() and finish() of the current one
    {
        T.reset_stats();
        bool ok = true;
        u64 routed = 0;
        std::vector<int> next_ids = ssd_pick(T, o0, NE, g, K);
        for (int s = 0; s < 10; s++) {
            const int ord = s % n_ord, nord = (s + 1) % n_ord;
            const std::vector<int> ids = next_ids;
            next_ids = ssd_pick(T, nord, NE, g, K, nord == ord ? ids : std::vector<int>());
            // the "prediction": half of what will really be routed, two experts that will not, and two of the pending step
            std::vector<int> pred(next_ids.begin(), next_ids.begin() + (K + 1) / 2);
            for (int e : ssd_pick(T, nord, NE, g, 2, cat(next_ids, ids))) pred.push_back(e);
            H.between = [&] {
                T.prefetch(nord, pred.data(), (int)pred.size());
                T.prefetch(ord, ids.data(), std::min(2, K));           // experts of the pending step: loading or resident, ignored
            };
            ok &= step(ord, ids);
            H.between = nullptr;
            routed += (u64)K;
        }
        T.prefetch_wait();
        const Tiers::Stats st = T.stats();
        ok &= st.hits_vram + st.hits_ram + st.misses + st.pf_used_inflight == routed && st.pf_queued == st.pf_reads + st.pf_cancelled + st.pf_late + st.pf_dropped &&
              st.pf_used_ready + st.pf_used_inflight + st.pf_late > 0 && tables_ok(T);
        report("F7: prefetch between begin() and finish() (the engine's calling pattern)", ok,
               strf("(%llu routed: %llu misses, %llu taken over in flight, %llu ready, %llu late; %llu reads, %llu wasted)", (unsigned long long)routed,
                    (unsigned long long)st.misses, (unsigned long long)st.pf_used_inflight, (unsigned long long)st.pf_used_ready, (unsigned long long)st.pf_late,
                    (unsigned long long)st.pf_reads, (unsigned long long)st.pf_wasted));
    }
    // F10: the lookahead gate of TierProvider (tprov.h): running at the start, paused when nothing is loaded for a
    // while, running again when tokens load experts; counters reset in between do not confuse it; 0 / 0 never pauses
    {
        T.reset_stats();
        TierProviderOptions po;
        po.rebalance_moves = 0;
        po.lookahead_off_loads = 0.3 * K;                            // thresholds relative to the K loads of an all-miss token
        po.lookahead_on_loads = 0.5 * K;
        TierProvider tp(T, po);
        TierProviderOptions pn = po;
        pn.lookahead_off_loads = pn.lookahead_on_loads = 0.0;
        TierProvider never(T, pn);
        bool ok = tp.wants_prefetch() && never.wants_prefetch();
        const std::vector<int> same = ssd_pick(T, o0, NE, g, K);
        int n_off = -1, n_on = -1;
        for (int t = 0; t < 60; t++) {                               // the first token loads K experts, the others none
            ok &= step(o0, same);
            tp.end_token();
            never.end_token();
            if (!tp.wants_prefetch() && n_off < 0) n_off = t;
        }
        ok &= !tp.wants_prefetch() && never.wants_prefetch();
        const double avg_idle = tp.load_average();
        for (int t = 0; t < 40; t++) {                               // every token loads K experts
            if (t == 20) T.reset_stats();                            // the counters go backwards once
            ok &= step(o0, ssd_pick(T, o0, NE, g, K));
            tp.end_token();
            never.end_token();
            if (tp.wants_prefetch() && n_on < 0) n_on = t;
        }
        ok &= tp.wants_prefetch() && never.wants_prefetch() && tp.load_average() > 0.8 * K && avg_idle < 1.0;
        // average = 2 * on = K at the start, x = K then 0: below 0.3 K after 19 tokens; from ~0 with x = K: above 0.5 K after 11
        ok &= n_off >= 17 && n_off <= 21 && n_on >= 9 && n_on <= 13;
        report("F10: lookahead gate of TierProvider: pauses when nothing is loaded, resumes with the demand", ok,
               strf("(paused after %d tokens without loads, average %.2f; resumed after %d tokens of %d loads, average %.1f)", n_off + 1, avg_idle, n_on + 1, K,
                    tp.load_average()));
    }
    report("F1-F10: every step equals the scalar reference", worst <= 1e-4, strf("(max rel err %.2e)", worst));
}

// F8: random routing over a sliding hot window with random prefetch calls, VRAM tier and rebalance, through the
// ExpertProvider interface. Returns the z of every step (for the with/without comparison F9).
static std::vector<f32> prefetch_random(Harness& H, const Sizes& S, const TierOptions& base, bool do_prefetch, const char* what, bool do_report) {
    const ModelConfig& c = H.cfg;
    const int K = c.top_k, NE = c.n_experts;
    const size_t stride = (H.rec + 63) & ~(size_t)63;
    const int n_ord = S.n_ord;
    TierOptions o = base;
    o.ram_bytes = (size_t)(K + 8) * stride;
    o.vram_slots = H.slab ? std::min(6, S.vramB) : 0;
    o.n_moe = n_ord;
    o.lock_memory = false;
    o.verbose = false;
    o.half_life_tokens = 6;
    Tiers T(H.ck, H.slab, *H.cpu, o);
    T.load_initial();
    TierProviderOptions po;
    po.rebalance_moves = 1;
    TierProvider tp(T, po);
    ExpertProvider* P = &tp;
    Rng g(424242), gp(777);              // gp drives everything that only exists with prefetch: the routing is the same without it
    const int W = std::min(NE, 3 * K + 6), tokens = H.cpu->fast() ? 40 : 120;
    auto draw = [&](int t, int ord) {
        std::vector<int> ids;
        while ((int)ids.size() < K) {
            const int e = (t / 2 + ord * 7 + g.below(W)) % NE;
            if (std::find(ids.begin(), ids.end(), e) == ids.end()) ids.push_back(e);
        }
        if (g.below(5) == 0) ids[(size_t)K - 1] = ids[0];               // a duplicated id now and then
        return ids;
    };
    std::vector<f32> all_z;
    std::vector<int> gs;
    std::vector<f32> gw, zc((size_t)H.d.L), zg((size_t)H.d.L);
    double worst = 0;
    bool ok = true;
    u64 routed = 0;
    std::vector<int> ids = draw(0, 0);
    for (int t = 0; t < tokens; t++) {
        for (int ord = 0; ord < n_ord; ord++) {
            const bool last = ord == n_ord - 1;
            const std::vector<int> next_ids = draw(last ? t + 1 : t, last ? 0 : ord + 1);
            const std::vector<f32> w = rand_weights(g, K);
            const int ri = (t + ord) % 2;
            const f32* r = H.rs[(size_t)ri].data();
            if (do_prefetch && gp.below(6) == 0) {                          // a stray prediction before begin(): any ordinal, any ids
                const std::vector<int> stray = pick_distinct(gp, NE, 1 + gp.below(2 * K));
                P->prefetch(gp.below(n_ord), stray.data(), (int)stray.size());
            }
            P->begin(ord, ids.data(), w.data(), K, gs, gw);
            const int n_gpu = (int)gs.size();
            std::fill(zg.begin(), zg.end(), 0.0f);
            std::fill(zc.begin(), zc.end(), 0.0f);
            if (n_gpu > 0) {
                gpu::upload(H.r_dev, r, (size_t)H.d.L * sizeof(f32));
                int n = n_gpu;
                gpu::experts_run(H.slab, H.r_dev, H.z_dev, 1, &n, gs.data(), gw.data(), c.act_clamp);
            }
            if (do_prefetch) {                                              // the lookahead: a noisy version of the next step's routing
                std::vector<int> pred;
                for (int e : next_ids) if (gp.below(4) != 0) pred.push_back(e);
                for (int i = gp.below(8); i > 0; i--) pred.push_back((t / 2 + gp.below(2 * W)) % NE);
                for (size_t i = pred.size(); i > 1; i--) std::swap(pred[i - 1], pred[(size_t)gp.below((int)i)]);
                P->prefetch(last ? 0 : ord + 1, pred.data(), (int)pred.size());
                if (gp.below(7) == 0) P->prefetch(ord, ids.data(), K);       // the pending step itself
            }
            if (P->has_cpu_work() || n_gpu == 0) P->finish(r, zc.data());
            if (n_gpu > 0) gpu::download(zg.data(), H.z_dev, (size_t)H.d.L * sizeof(f32));
            if (do_prefetch && gp.below(5) == 0) T.prefetch_wait();          // sometimes the reads complete before the next step
            std::vector<int> gl;
            for (int e : ids) gl.push_back(ord * NE + e);
            H.ensure(gl, ri);
            double ma = 0, md = 0;
            for (int q = 0; q < H.d.L; q++) {
                double ref = 0;
                for (size_t i = 0; i < gl.size(); i++) ref += (double)w[i] * H.memo[(u64)gl[i] * 16 + (u64)ri][(size_t)q];
                const double dl = (double)zc[(size_t)q] + (double)zg[(size_t)q] - ref;
                if (!(dl == dl)) md = 1e30;
                ma = std::max(ma, std::fabs(ref));
                md = std::max(md, std::fabs(dl));
                all_z.push_back(zc[(size_t)q] + zg[(size_t)q]);
            }
            worst = std::max(worst, ma == 0 ? (md == 0 ? 0.0 : 1e30) : md / ma);
            routed += (u64)K;
            ids = next_ids;
        }
        P->end_token();
        ok &= tables_ok(T);
    }
    T.prefetch_wait();
    const Tiers::Stats st = T.stats();
    ok &= tables_ok(T) && T.prefetch_outstanding() == 0;
    ok &= st.hits_vram + st.hits_ram + st.misses + st.pf_used_inflight == routed;
    ok &= st.pf_queued == st.pf_reads + st.pf_cancelled + st.pf_late + st.pf_dropped;
    ok &= st.pf_reads >= st.pf_used_ready + st.pf_used_inflight + st.pf_used_later + st.pf_wasted;
    if (!do_prefetch) ok &= st.pf_calls == 0 && st.pf_reads == 0;
    else ok &= st.pf_reads > 0 && st.pf_used_ready + st.pf_used_inflight > 0 && st.pf_wasted > 0;
    if (do_report) {
        report(strf("F8: random routing + random prefetch, VRAM + rebalance (%s)", what).c_str(), ok && worst <= 1e-4,
               strf("(%d tokens, max rel err %.2e; %llu misses, %llu promotions; prefetch: %llu reads, used %llu ready + %llu in flight + %llu later, %llu late, "
                    "%llu wasted, %llu cancelled, %llu dropped)", tokens, worst, (unsigned long long)st.misses, (unsigned long long)st.promotions,
                    (unsigned long long)st.pf_reads, (unsigned long long)st.pf_used_ready, (unsigned long long)st.pf_used_inflight,
                    (unsigned long long)st.pf_used_later, (unsigned long long)st.pf_late, (unsigned long long)st.pf_wasted,
                    (unsigned long long)st.pf_cancelled, (unsigned long long)st.pf_dropped));
        if (do_prefetch && !strcmp(what, "defaults")) printf("F8: %s\n", P->stats_line().c_str());
    } else if (!(ok && worst <= 1e-4)) report(strf("F8: random routing without prefetch (%s)", what).c_str(), false, strf("(max rel err %.2e)", worst));
    return all_z;
}

static void test_prefetch(Harness& H, const Sizes& S) {
    printf("---- prefetch (speculative reads)\n");
    test_prefetch_scenarios(H, S);
    TierOptions d;
    const std::vector<f32> z0 = prefetch_random(H, S, d, false, "no prefetch", false);
    const std::vector<f32> z1 = prefetch_random(H, S, d, true, "defaults", true);
    TierOptions a = d;
    a.prefetch_inflight = 3;
    a.prefetch_queue = 4;
    prefetch_random(H, S, a, true, "3 in flight, queue of 4", true);
    TierOptions b = d;
    b.prefetch_yield = true;
    prefetch_random(H, S, b, true, "yield to real reads, armed start", true);
    TierOptions b2 = d;
    b2.prefetch_yield = true;
    b2.prefetch_inflight = 2;
    prefetch_random(H, S, b2, true, "yield to real reads, 2 in flight", true);
    TierOptions e = d;
    e.prefetch_yield = true;
    e.prefetch_offload = false;
    e.prefetch_arm = false;
    e.io_threads = 1;
    prefetch_random(H, S, e, true, "yield, no offload, no arming, 1 I/O thread", true);
    // F9: the same routing with and without prefetch. The sums are not bit-reproducible (tier.h: misses are added in
    // completion order, and which experts sit in VRAM / RAM differs), so the comparison is relative to the largest |z|.
    double ma = 0, md = 0;
    for (size_t i = 0; i < z0.size() && i < z1.size(); i++) { ma = std::max(ma, (double)std::fabs(z0[i])); md = std::max(md, (double)std::fabs(z0[i] - z1[i])); }
    report("F9: z with prefetch == z without prefetch on the same routing", z0.size() == z1.size() && !z0.empty() && md <= 2e-5 * ma,
           strf("(%zu values, max |diff| / max |z| = %.2e)", z0.size(), ma > 0 ? md / ma : 0.0));
}

// ------------------------------------------------------------------------------------------------ full-checkpoint scan (opt-in)
static void scan_all(Harness& H) {
    const ModelConfig& c = H.cfg;
    const int K = c.top_k, NE = c.n_experts;
    const Dims d = H.d;
    TierOptions o;
    o.ram_bytes = (size_t)K * ((H.rec + 63) & ~(size_t)63);
    o.n_moe = c.n_moe + (c.has_mtp ? 1 : 0);
    o.lock_memory = false;
    o.verbose = false;
    Tiers T(H.ck, nullptr, *H.cpu, o);            // the constructor resolves and range-checks expert_locs of every ordinal
    const int N = T.n_managed();
    const int batch = 16;
    u8* buf = (u8*)VirtualAlloc(nullptr, (size_t)batch * H.rec, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!buf) die("test: VirtualAlloc failed");
    u64 bytes = 0, n255 = 0, hist[256] = {0};
    int bad_experts = 0;
    double sec = 0;
    Timer wall;
    double last = 0;
    for (int g0 = 0; g0 < N; g0 += batch) {
        std::vector<int> gs;
        for (int g = g0; g < std::min(N, g0 + batch); g++) gs.push_back(g);
        u64 nb = 0;
        sec += T.read_bench(gs, 16, nullptr, &nb, buf);
        bytes += nb;
        for (size_t i = 0; i < gs.size(); i++) {
            const u8* p = buf + i * H.rec;
            u64 local[256] = {0};
            for (size_t k = d.w1s(); k < d.w2c(); k++) local[p[k]]++;
            for (size_t k = d.w2s(); k < d.bytes(); k++) local[p[k]]++;
            for (int v = 0; v < 256; v++) hist[v] += local[v];
            if (local[255]) { bad_experts++; n255 += local[255]; if (bad_experts <= 5) printf("scan: expert %d (ordinal %d, expert %d) has %llu scale bytes 255\n", gs[i], gs[i] / NE, gs[i] % NE, (unsigned long long)local[255]); }
        }
        if (wall.sec() - last > 1.0) { last = wall.sec(); fprintf(stderr, "\rscan: %d/%d experts, %.1f GB, %.0f MB/s   ", g0 + (int)gs.size(), N, (double)bytes / 1073741824.0, (double)bytes / 1048576.0 / sec); fflush(stderr); }
    }
    fprintf(stderr, "\n");
    VirtualFree(buf, 0, MEM_RELEASE);
    int lo = 255, hi = 0;
    for (int v = 0; v < 256; v++) if (hist[v]) { lo = std::min(lo, v); hi = std::max(hi, v); }
    printf("RESULT scan_all experts=%d ordinals=%d gb=%.2f read_s=%.1f mb_per_s=%.0f wall_s=%.1f | scale bytes: min=%d max=%d (2^%d .. 2^%d), bytes equal to 255: %llu in %d experts\n",
           N, o.n_moe, (double)bytes / 1073741824.0, sec, (double)bytes / 1048576.0 / sec, wall.sec(), lo, hi, lo - 127, hi - 127, (unsigned long long)n255, bad_experts);
    report("scan: no MXFP4 scale byte 255 in any routed expert of the checkpoint", n255 == 0, strf("(%d experts)", N));
}

// ------------------------------------------------------------------------------------------------ performance
static void perf(Harness& H) {
    const ModelConfig& c = H.cfg;
    const int K = c.top_k, NE = c.n_experts;
    const size_t stride = (H.rec + 63) & ~(size_t)63;
    const int n_ord = std::min(8, c.n_moe);
    const double MB = 1048576.0;
    printf("---- performance (real SSD, unbuffered; every read below targets an expert that this process has not read before)\n");
    std::vector<int> fresh;                       // experts of ordinals 2.. in random order; consumed front to back
    {
        Rng g(4242);
        for (int gg = 2 * NE; gg < n_ord * NE; gg++) fresh.push_back(gg);
        for (size_t i = fresh.size(); i > 1; i--) std::swap(fresh[i - 1], fresh[(size_t)g.below((int)i)]);
    }
    size_t fp = 0;
    auto next_fresh = [&](int n) { std::vector<int> v(fresh.begin() + (long long)fp, fresh.begin() + (long long)(fp + (size_t)n)); fp += (size_t)n; return v; };
    auto fresh_same_ord = [&](int n) {            // n unread experts of one ordinal (a step routes inside one MoE block)
        std::vector<int> v;
        const int ord = fresh[fp] / NE;
        for (size_t i = fp; i < fresh.size() && (int)v.size() < n; i++)
            if (fresh[i] / NE == ord) { v.push_back(fresh[i]); std::swap(fresh[i], fresh[fp]); fp++; }
        return v;
    };
    Rng g(808);
    for (int variant = 0; variant < 2; variant++) {
        TierOptions o;
        o.ram_bytes = (size_t)96 * stride;
        o.n_moe = n_ord;
        o.miss_streaming = variant == 1;
        o.verbose = false;
        Tiers T(H.ck, nullptr, *H.cpu, o);
        if (variant == 0) {
            // ---- raw reads
            std::vector<double> lat, all;
            for (int i = 0; i < 48; i++) {
                T.read_bench(next_fresh(1), 1, &lat);
                if (i >= 4) all.push_back(lat[0]);
            }
            printf("RESULT cold_read_ms one 3.34 MB expert, nothing else in flight: median=%.2f p10=%.2f p90=%.2f max=%.2f (44 reads)  -> %.0f MB/s\n",
                   median(all), pct(all, 0.1), pct(all, 0.9), *std::max_element(all.begin(), all.end()), (double)H.rec / MB / (median(all) * 1e-3));
            for (int qd : {1, 2, 4, 8, 16}) {
                u64 bytes = 0;
                const int n = qd == 1 ? 32 : 64;
                const double sec = T.read_bench(next_fresh(n), qd, &lat, &bytes);
                printf("RESULT read_throughput inflight=%-2d mb_per_s=%.0f experts_per_s=%.0f mean_latency_ms=%.2f (%d reads, %.0f MB)\n", qd, (double)bytes / MB / sec,
                       n / sec, [&] { double s = 0; for (double v : lat) s += v; return s / (double)lat.size(); }(), n, (double)bytes / MB);
            }
        }
        // ---- full miss cost: one miss per step
        {
            T.reset_stats();
            std::vector<double> wall;
            for (int i = 0; i < 40; i++) {
                const int gg = next_fresh(1)[0];
                std::vector<int> ids = {gg % NE};
                std::vector<f32> w = {1.0f};
                Timer t;
                Harness::Out r = H.step(T, gg / NE, ids, w, i % 3, false);
                (void)r;
                wall.push_back(t.ms());
            }
            Tiers::Stats st = T.stats();
            printf("RESULT miss_cost_1 %s: begin+finish median=%.2f ms p90=%.2f | per miss: read %.2f ms, convert %.3f ms, evaluate %.3f ms, begin %.3f ms\n",
                   variant ? "streaming-store conversion" : "cached-store conversion   ", median(wall), pct(wall, 0.9), st.ms_io / (double)st.misses,
                   st.ms_convert / (double)st.misses, st.ms_eval / (double)st.misses, st.ms_begin / (double)st.steps);
        }
        // ---- a step made of top_k misses
        {
            T.reset_stats();
            std::vector<double> wall;
            int steps = 0;
            for (int i = 0; i < 14; i++) {
                std::vector<int> gs = fresh_same_ord(K);
                if ((int)gs.size() < K) break;
                std::vector<int> ids;
                for (int gg : gs) ids.push_back(gg % NE);
                Timer t;
                H.step(T, gs[0] / NE, ids, rand_weights(g, K), i % 3, false);
                wall.push_back(t.ms());
                steps++;
            }
            Tiers::Stats st = T.stats();
            printf("RESULT miss_cost_%d %s: begin+finish median=%.2f ms p90=%.2f | per step: io sum %.2f ms, convert sum %.2f ms, evaluate %.3f ms, waited %.2f ms, begin %.3f ms\n",
                   K, variant ? "streaming-store conversion" : "cached-store conversion   ", median(wall), pct(wall, 0.9), st.ms_io / steps, st.ms_convert / steps,
                   st.ms_eval / steps, st.ms_wait / steps, st.ms_begin / steps);
        }
        if (variant == 0) {
            // ---- hits on a small set of residents (stays in L3): the floor of a RAM step
            std::vector<int> res;
            int ord = -1;
            for (int o2 = 0; o2 < n_ord && (int)res.size() < 2 * K; o2++) { res = experts_in(T, o2, NE, Tiers::RAM); ord = o2; }
            if ((int)res.size() >= 2 * K) {
                T.reset_stats();
                std::vector<double> wall, fin;
                for (int i = 0; i < 200; i++) {
                    std::vector<int> ids;
                    while ((int)ids.size() < K) { const int e = res[(size_t)g.below((int)res.size())]; if (std::find(ids.begin(), ids.end(), e) == ids.end()) ids.push_back(e); }
                    Timer t;
                    Harness::Out r = H.step(T, ord, ids, rand_weights(g, K), i % 3, false);
                    wall.push_back(t.us());
                    fin.push_back(r.us_finish);
                }
                Tiers::Stats st = T.stats();
                printf("RESULT hit_cost_%d RAM residents, L3-resident (%zu candidates): begin+finish median=%.0f us p90=%.0f | finish median=%.0f us, begin mean=%.2f us, misses=%llu\n",
                       K, res.size(), median(wall), pct(wall, 0.9), median(fin), st.ms_begin * 1e3 / (double)st.steps, (unsigned long long)st.misses);
            }
        }
    }
    printf("perf: %zu distinct experts read from the SSD (%.2f GB)\n", fp, (double)fp * (double)H.rec / 1073741824.0);
}

// ================================================================================================ S1: the expert-record file
// (docs/EXPFILE.md, src/tier/tier.h "expert file"). The checkpoint under test gets a file: the tiny synthetic checkpoint a
// SCRATCH file written by expfile::write_full into build\s1\ (copies of it are mutated for the refusal tests); the real
// checkpoint data\experts.ncx, READ-ONLY (never copied, never written, never mutated: only the tests that need no copy run).
// Reference of every row: canon::eval_canonical of the canonical bytes the TEST reads itself (Harness::read_canonical);
// every other run must produce the same rows bit for bit (no source, placement, piece count or failure may change
// a bit). Byte checks: every RAM resident == to_record(canonical), every VRAM slot == canonical.
namespace s1 {

static std::string g_xf;              // the file of the checkpoint under test ("" = no S1 tests)
static bool g_scratch = false;        // g_xf is our scratch file: copies may be made and mutated
static std::string g_dir;             // scratch directory (build\s1)

static size_t stride_of(const Harness& H, bool xf) { return xf ? ((H.rec + 4095) & ~(size_t)4095) : ((H.rec + 63) & ~(size_t)63); }

struct SeqOut {
    std::vector<f32> rows;            // every row of every step, in order
    int rows_n = 0, bad_ref = 0, gpu_rows = 0;
    int ram_checked = 0, ram_bad = 0, vram_checked = 0, vram_bad = 0;
    bool tables = true, active_end = false;
    Tiers::Stats st;
    std::string status;
};

struct SeqCfg {
    int ram_records = 0;              // arena size in records
    int nslots = 0;                   // own slab (0: no VRAM tier)
    int steps = 30;
    u64 seed = 77;
    bool check_ref = false;           // compare every row with canon::eval_canonical (slow on the real model)
    bool refill = true;               // shrink + regrow the slab half way, heat SSD experts, refill from the SSD
};

static std::unordered_map<u64, std::vector<f32>> g_canon_memo;     // (g, ri) -> canonical row

static const std::vector<f32>& canon_row(Harness& H, int g, int ri) {
    const u64 key = (u64)g * 16 + (u64)ri;
    auto it = g_canon_memo.find(key);
    if (it != g_canon_memo.end()) return it->second;
    std::vector<u8> can(H.rec);
    H.read_canonical(g, can.data());
    std::vector<f32> y((size_t)H.cfg.latent);
    canon::eval_canonical(can.data(), H.cfg.latent, H.cfg.exp_hidden, H.cfg.act_clamp, H.rs[(size_t)ri].data(), y.data());
    return g_canon_memo[key] = std::move(y);
}

// byte checks of the tiers: RAM records == to_record(canonical), VRAM slots == canonical (max_each per tier, 0 = all)
static void check_bytes(Harness& H, Tiers& T, gpu::ExpertSlab* slab, SeqOut& o, int max_each) {
    std::vector<u8> can(H.rec), rec(H.rec), dev(H.rec);
    int nr = 0, nv = 0;
    for (int g = 0; g < T.n_managed(); g++) {
        const Tiers::Tier t = T.tier_of(g);
        if (t == Tiers::RAM && (max_each == 0 || nr < max_each)) {
            H.read_canonical(g, can.data());
            H.cpu->to_record(can.data(), rec.data(), false);
            o.ram_bad += memcmp(rec.data(), T.ram_base() + (size_t)T.slot_of(g) * T.ram_stride(), H.rec) != 0;
            o.ram_checked++;
            nr++;
        } else if (t == Tiers::VRAM && slab && (max_each == 0 || nv < max_each)) {
            H.read_canonical(g, can.data());
            gpu::slab_download(slab, T.slot_of(g), dev.data());
            o.vram_bad += memcmp(dev.data(), can.data(), H.rec) != 0;
            o.vram_checked++;
            nv++;
        }
    }
}

// A deterministic sequence of ranked steps through every read path: the start-up fill (RAM and VRAM), misses (alone and
// in groups, with duplicates), speculative prefetch reads taken over in flight or complete, asynchronous promotions, and
// (with a slab) a shrink / regrow of the slab followed by refill_vram reads of hot SSD experts.
static SeqOut run_seq(Harness& H, TierOptions o, const SeqCfg& sc) {
    const ModelConfig& c = H.cfg;
    const int K = c.top_k, NE = c.n_experts, L = c.latent;
    const int n_ord = std::min(2, c.n_moe);
    const bool xf = !o.expfile_path.empty();
    gpu::ExpertSlab* slab = nullptr;
    const int CH = std::max(1, sc.nslots / 4);
    if (sc.nslots > 0 && H.slab) slab = gpu::slab_create_dims(c.latent, c.exp_hidden, c.top_k, sc.nslots, nullptr, CH);
    if (slab) gpu::slab_set_cols(slab, g_slab_cols && gpu::slab_can_cols(c.latent, c.exp_hidden, c.top_k));
    o.ram_bytes = (size_t)sc.ram_records * stride_of(H, xf);
    o.vram_slots = slab ? sc.nslots : 0;
    o.n_moe = n_ord;
    o.verbose = false;
    SeqOut out;
    {
        Tiers T(H.ck, slab, *H.cpu, o);
        out.status = T.expfile_status();
        T.load_initial();
        check_bytes(H, T, slab, out, H.cpu->fast() ? 24 : 0);       // what the start-up fill put in RAM / VRAM
        Rng g(sc.seed);
        std::vector<int> gs, gr;
        std::vector<f32> y((size_t)K * L), tmp((size_t)K * L);
        gpu::dptr Yd = slab ? gpu::alloc((size_t)K * L * sizeof(f32)) : 0;
        gpu::dptr rd = slab ? gpu::alloc((size_t)L * sizeof(f32)) : 0;
        for (int s = 0; s < sc.steps; s++) {
            const int ord = g.below(n_ord), ri = s % 3;
            // mostly full steps; every 5th step routes ONE expert (when it is on the SSD: a lone miss, miss_split applies).
            // The ids never depend on the placement (asynchronous promotions make it differ from run to run).
            std::vector<int> ids = pick_distinct(g, NE, K);
            int k = K;
            if (s % 5 == 2) { ids.resize(1); k = 1; }
            if (s % 7 == 3 && k == K) ids[(size_t)K - 1] = ids[0];             // a duplicated id
            if (s % 3 == 1) {                                                   // hints: some experts of the next step(s)
                std::vector<int> pf = pick_distinct(g, NE, std::min(NE, 6));
                T.prefetch(g.below(n_ord), pf.data(), (int)pf.size());
            }
            const f32* r = H.rs[(size_t)ri].data();
            T.begin_ranked(ord, ids.data(), k, gs, gr);
            if (!gs.empty()) {
                gpu::upload(rd, r, (size_t)L * sizeof(f32));
                gpu::experts_run_y(slab, rd, Yd, (int)gs.size(), gs.data(), gr.data(), c.act_clamp);
            }
            std::fill(y.begin(), y.end(), 12345.0f);
            if (T.has_cpu_work()) T.finish_y(r, y.data());
            if (!gs.empty()) {
                gpu::download(tmp.data(), Yd, tmp.size() * sizeof(f32));
                for (int q : gr) { memcpy(y.data() + (size_t)q * L, tmp.data() + (size_t)q * L, (size_t)L * sizeof(f32)); out.gpu_rows++; }
            }
            for (int i = 0; i < k; i++) {
                out.rows.insert(out.rows.end(), y.begin() + (size_t)i * L, y.begin() + (size_t)(i + 1) * L);
                out.rows_n++;
                if (sc.check_ref) {
                    const std::vector<f32>& ref = canon_row(H, ord * NE + ids[(size_t)i], ri);
                    out.bad_ref += memcmp(ref.data(), y.data() + (size_t)i * L, (size_t)L * sizeof(f32)) != 0;
                }
            }
            out.tables &= tables_ok(T);
            if (s % 2 == 1 && slab) T.promote_async(2);
            if (slab && sc.refill && s == sc.steps / 2) {
                // the slab gives half its slots back and grows again; hot SSD experts fill the free slots from the SSD
                T.promote_drain();
                T.shrink_vram(CH);
                gpu::slab_shrink(slab, CH);
                gpu::slab_grow(slab, sc.nslots, 0);
                T.grow_vram(gpu::slab_slots(slab));
                std::vector<u32> counts((size_t)T.n_managed(), 0);
                int hot = 0;
                for (int gid = T.n_managed() - 1; gid >= 0 && hot < sc.nslots / 2; gid--)
                    if (T.tier_of(gid) == Tiers::SSD) { counts[(size_t)gid] = 5000 - (u32)hot; hot++; }
                T.add_counts(counts.data(), 1, false);
                for (int it = 0; it < 2000; it++) {
                    T.promote_async(0);
                    const int started = T.refill_vram(12);
                    if (started == 0 && T.promote_outstanding() == 0) break;
                    if (started == 0) Sleep(1);
                }
            }
        }
        T.prefetch_wait();
        T.promote_drain();
        if (slab) gpu::sync();
        check_bytes(H, T, slab, out, H.cpu->fast() ? 48 : 0);       // what misses, prefetches, promotions and fills left behind
        out.tables &= tables_ok(T);
        out.st = T.stats();
        out.active_end = T.expfile_active();
        if (out.status.empty()) out.status = T.expfile_status();
        else if (T.expfile_status() != out.status) out.status += " | " + T.expfile_status();
        if (Yd) gpu::release(Yd);
        if (rd) gpu::release(rd);
    }
    if (slab) { gpu::sync(); gpu::slab_free(slab); }
    return out;
}

static bool same_rows(const SeqOut& a, const SeqOut& b) { return a.rows.size() == b.rows.size() && !memcmp(a.rows.data(), b.rows.data(), a.rows.size() * sizeof(f32)); }

static std::string brief(const SeqOut& o) {
    return strf("%d rows (%d GPU); bytes: %d/%d RAM records bad, %d/%d VRAM slots bad; misses %llu (alone %llu, split %llu), file reads %llu, "
                "start-up %llu from the file, fills %llu, prefetch reads %llu, fallbacks %llu, verified %llu",
                o.rows_n, o.gpu_rows, o.ram_bad, o.ram_checked, o.vram_bad, o.vram_checked, (unsigned long long)o.st.misses,
                (unsigned long long)o.st.misses_alone, (unsigned long long)o.st.split_reads, (unsigned long long)o.st.xf_reads,
                (unsigned long long)o.st.load_xf, (unsigned long long)o.st.fills, (unsigned long long)o.st.pf_reads,
                (unsigned long long)o.st.xf_fallbacks, (unsigned long long)o.st.xf_verified);
}

static bool bytes_ok(const SeqOut& o) { return o.ram_bad == 0 && o.vram_bad == 0 && o.tables; }

// ---- file mutation helpers (scratch copies only)
static bool copy_file(const std::string& a, const std::string& b) { return CopyFileW(widen(a).c_str(), widen(b).c_str(), FALSE) != 0; }
static void patch_bytes(const std::string& path, u64 off, const void* p, size_t n) {
    HANDLE h = CreateFileW(widen(path).c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) die("s1 test: cannot open %s for writing", path.c_str());
    LARGE_INTEGER li;
    li.QuadPart = (LONGLONG)off;
    DWORD put = 0;
    if (!SetFilePointerEx(h, li, nullptr, FILE_BEGIN) || !WriteFile(h, p, (DWORD)n, &put, nullptr) || put != n) die("s1 test: write failed");
    FlushFileBuffers(h);
    CloseHandle(h);
}
static expfile::Header read_header(const std::string& path) {
    expfile::Header hd{};
    HANDLE h = CreateFileW(widen(path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    DWORD got = 0;
    if (h == INVALID_HANDLE_VALUE || !ReadFile(h, &hd, sizeof hd, &got, nullptr) || got != sizeof hd) die("s1 test: cannot read the header of %s", path.c_str());
    CloseHandle(h);
    return hd;
}
static void write_header(const std::string& path, expfile::Header hd, bool rehash) {
    if (rehash) hd.header_hash = expfile::header_hash(hd);
    patch_bytes(path, 0, &hd, sizeof hd);
}
static void truncate_to(const std::string& path, u64 n) {
    HANDLE h = CreateFileW(widen(path).c_str(), GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    LARGE_INTEGER li;
    li.QuadPart = (LONGLONG)n;
    if (h == INVALID_HANDLE_VALUE || !SetFilePointerEx(h, li, nullptr, FILE_BEGIN) || !SetEndOfFile(h)) die("s1 test: cannot truncate %s", path.c_str());
    CloseHandle(h);
}

static void test_expfile(Harness& H) {
    if (g_xf.empty()) { report("S1: expert file", true, "(skipped: no file for this checkpoint)"); return; }
    printf("---- S1: expert file %s (%s)\n", g_xf.c_str(), g_scratch ? "scratch file written by expfile::write_full" : "READ-ONLY");
    const bool fast = H.cpu->fast();
    const ModelConfig& c = H.cfg;
    SeqCfg sc;
    sc.ram_records = fast ? 40 : c.top_k + 6;
    sc.nslots = fast ? 32 : 8;
    sc.steps = fast ? 36 : 60;
    TierOptions off;                                   // the shards only (the reference run)
    TierOptions on = off;
    on.expfile_path = g_xf;
    on.expfile_spot_seed = 5;

    // ---- the reference run (shards), every row against canon::eval_canonical
    SeqCfg sc_ref = sc;
    sc_ref.check_ref = true;
    const SeqOut base = run_seq(H, off, sc_ref);
    report("S1-0: reference run from the shards: rows == canon::eval_canonical, bytes == to_record / canonical",
           base.bad_ref == 0 && bytes_ok(base) && base.st.xf_reads == 0 && base.st.misses > 0, strf("(%s; %d rows differ)", brief(base).c_str(), base.bad_ref));

    // ---- the file on: every read path, rows bit-identical
    SeqCfg sc_chk = sc;
    sc_chk.check_ref = !fast;                          // the tiny model: against the reference too
    const SeqOut A = run_seq(H, on, sc_chk);
    report("S1-1: file on (misses, prefetches, fills, start-up RAM + VRAM): rows bit-identical to the shards run", same_rows(A, base) &&
               A.bad_ref == 0 && bytes_ok(A) && A.active_end && A.st.xf_reads > 0 && A.st.load_xf > 0 && (!H.slab || A.st.fills > 0) &&
               A.st.pf_reads > 0 && A.st.xf_fallbacks == 0,
           strf("(%s) [%s]", brief(A).c_str(), A.status.c_str()));
    {
        TierOptions o = on;
        o.expfile_vram = false;
        const SeqOut B = run_seq(H, o, sc);
        report("S1-2: file on, start-up VRAM fill from the shards (expfile_vram off): rows bit-identical", same_rows(B, base) && bytes_ok(B) &&
                   B.st.load_xf > 0 && B.st.load_xf < A.st.load_xf + (H.slab ? 0u : 1u), strf("(%s)", brief(B).c_str()));
    }
    const bool multi = H.rec > 4096;                   // a record of one sector cannot be split, nor be read short
    for (int split : {2, 4, 16}) {
        TierOptions o = on;
        o.miss_split = split;
        const SeqOut S = run_seq(H, o, sc);
        report(strf("S1-3: file on, lone misses read in %d pieces: rows bit-identical", split).c_str(),
               same_rows(S, base) && bytes_ok(S) && (S.st.split_reads > 0 || !multi) && S.active_end,
               strf("(%s)%s", brief(S).c_str(), multi ? "" : " (records of one sector: never split)"));
    }
    {
        TierOptions o = off;
        o.miss_split = 4;
        o.miss_split_shards = true;                    // shard reads are split only on request
        const SeqOut S = run_seq(H, o, sc);
        report("S1-3b: shards, lone misses read in 4 pieces (miss_split_shards): rows bit-identical", same_rows(S, base) && bytes_ok(S) && S.st.split_reads > 0,
               strf("(%s)", brief(S).c_str()));
        // without the flag a shard read is never split, whatever miss_split says: with nc's default of 12
        // pieces a run without the file was 20 % slower than without splitting
        o.miss_split_shards = false;
        o.miss_split = 12;
        const SeqOut S2 = run_seq(H, o, sc);
        report("S1-3c: shards, miss_split 12 without miss_split_shards: no read is split, rows bit-identical",
               same_rows(S2, base) && bytes_ok(S2) && S2.st.split_reads == 0 && S2.st.misses_alone > 0, strf("(%s)", brief(S2).c_str()));
    }
    {
        TierOptions o = on;
        o.expfile_verify = true;
        const SeqOut V = run_seq(H, o, sc);
        report("S1-4: file on + expfile_verify: every file record checked, rows bit-identical", same_rows(V, base) && bytes_ok(V) &&
                   V.st.xf_verified >= V.st.xf_reads && V.st.xf_fallbacks == 0 && V.active_end,
               strf("(%s; %.3f ms per check)", brief(V).c_str(), V.st.xf_verified ? V.st.ms_xf_verify / (double)V.st.xf_verified : 0.0));
    }
    // ---- a read of the file fails: the expert is re-read from its shard, the file is dropped, nothing changes a bit
    const u64 n_load = A.st.load_xf;
    struct Fail { const char* what; u64 at; int mode; bool verify; int split; };
    const Fail fails[] = {
        {"error (read past the end) during the start-up fill", 2, 1, false, 1},
        {"short read during the start-up fill", 5, 2, false, 1},
        {"error mid-run", n_load + 4, 1, false, 1},
        {"short read mid-run", n_load + 2, 2, false, 1},
        {"error mid-run, 4 pieces", n_load + 3, 1, false, 4},
        {"corrupt record mid-run, expfile_verify on", n_load + 1, 3, true, 1},
        {"corrupt record in the start-up fill, expfile_verify on", 3, 3, true, 1},
    };
    for (const Fail& f : fails) {
        if (f.mode == 2 && !multi) { report(strf("S1-5: %s", f.what).c_str(), true, "(skipped: a record of one sector cannot be read short)"); continue; }
        TierOptions o = on;
        o.debug_xf_fail_at = f.at;
        o.debug_xf_fail_mode = f.mode;
        o.expfile_verify = f.verify;
        o.miss_split = f.split;
        const SeqOut F = run_seq(H, o, sc);
        report(strf("S1-5: %s: re-read from the shards, file dropped, rows bit-identical", f.what).c_str(),
               same_rows(F, base) && bytes_ok(F) && F.st.xf_fallbacks == 1 && !F.active_end && F.status.find("no longer used") != std::string::npos,
               strf("(%s)", brief(F).c_str()));
    }
    {   // negative control: the same corruption WITHOUT expfile_verify is used as is (what the engine does not detect)
        TierOptions o = on;
        o.debug_xf_fail_at = n_load + 1;                // the first read after the start-up fill: a miss of the first step
        o.debug_xf_fail_mode = 3;
        const SeqOut N = run_seq(H, o, sc);
        report("S1-5n: negative control: a corrupt record without expfile_verify is NOT detected (rows differ)", !same_rows(N, base) && N.active_end &&
                   N.st.xf_fallbacks == 0, strf("(%s)", brief(N).c_str()));
    }
    // ---- the checkpoint identity is the same with and without the file (the usage file is shared by both)
    {
        const std::string u1 = g_dir + "\\s1_t_usage_off.bin", u2 = g_dir + "\\s1_t_usage_on.bin";
        for (int v = 0; v < 2; v++) {
            TierOptions o = v ? on : off;
            o.ram_bytes = (size_t)(c.top_k + 2) * stride_of(H, v == 1);
            o.n_moe = 1;
            o.verbose = false;
            o.usage_path = v ? u2 : u1;
            Tiers T(H.ck, nullptr, *H.cpu, o);
            T.save_usage();
        }
        u64 i1 = 1, i2 = 2;
        for (int v = 0; v < 2; v++) {
            HANDLE h = CreateFileW(widen(v ? u2 : u1).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
            DWORD got = 0;
            LARGE_INTEGER li;
            li.QuadPart = 24;
            if (h != INVALID_HANDLE_VALUE) { SetFilePointerEx(h, li, nullptr, FILE_BEGIN); ReadFile(h, v ? &i2 : &i1, 8, &got, nullptr); CloseHandle(h); }
        }
        DeleteFileW(widen(u1).c_str());
        DeleteFileW(widen(u2).c_str());
        report("S1-6: checkpoint identity with the file (expfile.cpp replica) == the tier manager's own", i1 == i2, strf("(%016llx / %016llx)", (unsigned long long)i1, (unsigned long long)i2));
    }
    // ---- read_bench_file: records == to_record(the shards' canonical bytes)
    {
        TierOptions o = on;
        o.ram_bytes = (size_t)(c.top_k + 2) * stride_of(H, true);
        o.n_moe = std::min(2, c.n_moe);
        o.verbose = false;
        Tiers T(H.ck, nullptr, *H.cpu, o);
        std::vector<int> gs;
        for (int i = 0; i < 8; i++) gs.push_back((i * 37) % T.n_managed());
        std::vector<u8> a(gs.size() * H.rec), b(gs.size() * H.rec), r(H.rec);
        T.read_bench(gs, 4, nullptr, nullptr, a.data());
        T.read_bench_file(gs, 4, nullptr, nullptr, b.data());
        int bad = 0;
        for (size_t i = 0; i < gs.size(); i++) {
            H.cpu->to_record(a.data() + i * H.rec, r.data(), false);
            bad += memcmp(r.data(), b.data() + i * H.rec, H.rec) != 0;
        }
        report("S1-7: read_bench_file records == to_record(read_bench canonical)", bad == 0, strf("(%zu experts, %d differ)", gs.size(), bad));
    }
    // ---- refusals: one line, the shards are read, results unchanged
    auto refused = [&](const char* name, const std::string& path, const char* expect, int spot = 6) {
        TierOptions o = on;
        o.expfile_path = path;
        o.expfile_spot = spot;
        SeqCfg s2 = sc;
        s2.steps = 12;
        s2.refill = false;
        SeqCfg b2 = s2;
        const SeqOut R = run_seq(H, o, s2);
        const SeqOut B2 = run_seq(H, off, b2);
        const bool ok = !R.active_end && R.st.xf_reads == 0 && R.st.load_xf == 0 && same_rows(R, B2) && R.status.find("not used") != std::string::npos &&
                        R.status.find(expect) != std::string::npos;
        report(strf("S1-8: refused: %s", name).c_str(), ok, strf("[%s]", R.status.c_str()));
    };
    refused("missing file", g_dir + "\\s1_no_such_file.ncx", "cannot open");
    if (!g_scratch) {
        report("S1-8..10: refusal / share-mode tests on mutated copies", true, "(skipped: the real file is never copied or modified)");
        return;
    }
    const expfile::Header h0 = read_header(g_xf);
    const std::string cp = g_dir + "\\s1_t_copy.ncx";
    auto fresh = [&] { if (!copy_file(g_xf, cp)) die("s1 test: cannot copy %s", g_xf.c_str()); };
    fresh();
    {   // negative control: the untouched copy is accepted
        TierOptions o = on;
        o.expfile_path = cp;
        SeqCfg s2 = sc;
        s2.steps = 12;
        s2.refill = false;
        const SeqOut R = run_seq(H, o, s2);
        report("S1-8n: negative control: the unmodified copy is used", R.active_end && R.st.load_xf > 0, strf("[%s]", R.status.c_str()));
    }
    { fresh(); expfile::Header h = h0; h.kind = expfile::KIND_PARTIAL; write_header(cp, h, true); refused("PARTIAL file", cp, "partial"); }
    { fresh(); expfile::Header h = h0; h.ident_full ^= 1; write_header(cp, h, true); refused("another checkpoint's identity", cp, "different checkpoint"); }
    { fresh(); expfile::Header h = h0; h.layout_version += 1; write_header(cp, h, true); refused("another record layout version", cp, "layout version"); }
    { fresh(); expfile::Header h = h0; h.layout_probe ^= 0x100; write_header(cp, h, true); refused("another converter (layout probe)", cp, "layout probe"); }
    { fresh(); expfile::Header h = h0; h.state = expfile::STATE_BUILDING; write_header(cp, h, true); refused("incomplete build", cp, "incomplete"); }
    { fresh(); expfile::Header h = h0; h.n_experts += 1; write_header(cp, h, false); refused("header checksum", cp, "header checksum"); }
    { fresh(); truncate_to(cp, h0.file_bytes - 4096); refused("truncated by one sector", cp, "truncated"); }
    { fresh(); const u8 x = 0x5A; patch_bytes(cp, h0.table_offset + 40, &x, 1); refused("damaged record table", cp, "table"); }
    { fresh(); u8 z[4096] = {}; patch_bytes(cp, h0.data_offset, z, sizeof z); refused("damaged first record (spot check)", cp, "spot check"); }
    {   // a file of ANOTHER checkpoint of the same architecture (the tk8 tiny model, when present)
        const std::string other_ck = g_dir + "\\..\\e2_tk8";
        if (GetFileAttributesW(widen(other_ck + "\\params.json").c_str()) != INVALID_FILE_ATTRIBUTES && H.ck.cfg.n_experts < 64) {
            Checkpoint ck2 = Checkpoint::open(other_ck);
            std::string why;
            const std::string p2 = g_dir + "\\s1_t_other.ncx";
            if (ck2.cfg.latent == c.latent && ck2.cfg.exp_hidden == c.exp_hidden) {
                CpuExperts cpu2(ck2.cfg, 1);
                if (!expfile::write_full(ck2, cpu2, p2, &why)) die("s1 test: write_full(tk8): %s", why.c_str());
                refused("file written for another checkpoint (e2_tk8)", p2, "different checkpoint");
            } else report("S1-8: refused: file of another checkpoint", true, "(skipped: e2_tk8 has other dimensions)");
            DeleteFileW(widen(p2).c_str());
        }
    }
    // ---- record data damaged where the spot check does not look: opens; only expfile_verify catches it
    {
        fresh();
        const u64 n = h0.n_records;
        std::vector<u8> rb((size_t)h0.record_stride);
        // every record of ordinal 0 except record 0 (the spot check reads the first, the last, and none else with spot = 0)
        for (u64 g = 1; g < (u64)c.n_experts && g + 1 < n; g++) {
            HANDLE h = CreateFileW(widen(cp).c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, 0, nullptr);
            LARGE_INTEGER li;
            li.QuadPart = (LONGLONG)(h0.data_offset + g * h0.record_stride);
            DWORD io = 0;
            SetFilePointerEx(h, li, nullptr, FILE_BEGIN);
            ReadFile(h, rb.data(), (DWORD)rb.size(), &io, nullptr);
            for (int i = 0; i < 16; i++) rb[((size_t)i * (size_t)h0.record_bytes / 16 + (size_t)g * 131) % (size_t)h0.record_bytes] ^= 0x22;
            SetFilePointerEx(h, li, nullptr, FILE_BEGIN);
            WriteFile(h, rb.data(), (DWORD)rb.size(), &io, nullptr);
            CloseHandle(h);
        }
        TierOptions o = on;
        o.expfile_path = cp;
        o.expfile_spot = 0;
        SeqCfg s2 = sc;
        s2.steps = 24;
        s2.refill = false;
        SeqOut b2 = run_seq(H, off, s2);
        o.expfile_verify = true;
        const SeqOut V = run_seq(H, o, s2);
        o.expfile_verify = false;
        const SeqOut N = run_seq(H, o, s2);
        report("S1-9: damaged records the spot check does not read: opened; expfile_verify re-reads from the shards, rows bit-identical",
               same_rows(V, b2) && bytes_ok(V) && V.st.xf_fallbacks >= 1 && !V.active_end, strf("(%s)", brief(V).c_str()));
        report("S1-9n: ... and without expfile_verify the damage reaches the results (what the default does not guarantee)", !same_rows(N, b2),
               strf("(%s)", brief(N).c_str()));
    }
    // ---- while the tier manager holds the file it cannot be deleted, renamed, truncated or written
    {
        fresh();
        TierOptions o = on;
        o.expfile_path = cp;
        o.ram_bytes = (size_t)(c.top_k + 2) * stride_of(H, true);
        o.n_moe = 1;
        o.verbose = false;
        bool del = true, ren = true, wr = true, act = false;
        {
            Tiers T(H.ck, nullptr, *H.cpu, o);
            act = T.expfile_active();
            del = DeleteFileW(widen(cp).c_str()) != 0;
            ren = MoveFileW(widen(cp).c_str(), widen(cp + ".moved").c_str()) != 0;
            HANDLE h = CreateFileW(widen(cp).c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, 0, nullptr);
            wr = h != INVALID_HANDLE_VALUE;
            if (wr) CloseHandle(h);
        }
        HANDLE h = CreateFileW(widen(cp).c_str(), GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, 0, nullptr);      // control: free again
        const bool after = h != INVALID_HANDLE_VALUE;
        if (after) CloseHandle(h);
        report("S1-10: while in use the file cannot be deleted, renamed or opened for writing (share mode); free again afterwards",
               act && !del && !ren && !wr && after, strf("(active %d, delete %d, rename %d, write-open %d; write-open after %d)", act, del, ren, wr, after));
    }
    DeleteFileW(widen(cp).c_str());
    DeleteFileW(widen(cp + ".moved").c_str());
}

// ---- performance with the real file: one-miss and top_k-miss steps, file vs shards, interleaved, fresh experts each
static void perf_expfile(Harness& H) {
    if (g_xf.empty() || !H.cpu->fast()) return;
    const ModelConfig& c = H.cfg;
    const int K = c.top_k, NE = c.n_experts;
    const int n_ord = std::min(28, c.n_moe);
    printf("---- S1 performance: shards vs expert file, interleaved, every read targets an expert not read before by this test\n");
    std::vector<int> fresh;
    {
        Rng g(9191);
        for (int gg = 8 * NE; gg < n_ord * NE; gg++) fresh.push_back(gg);
        for (size_t i = fresh.size(); i > 1; i--) std::swap(fresh[i - 1], fresh[(size_t)g.below((int)i)]);
    }
    size_t fp = 0;
    struct V { const char* name; bool xf; int split; bool verify; };
    // "shards, 12 pieces": what nc's default did without the file before the review (miss_split_shards)
    const V vs[] = {{"shards", false, 1, false}, {"file", true, 1, false}, {"file, 4 pieces", true, 4, false}, {"file, 12 pieces", true, 12, false},
                    {"file + verify", true, 1, true}, {"shards, 12 pieces", false, 12, false}};
    const int NV = (int)(sizeof vs / sizeof vs[0]);
    std::vector<std::unique_ptr<Tiers>> T;
    for (const V& v : vs) {
        TierOptions o;
        o.n_moe = n_ord;
        o.verbose = false;
        o.ram_bytes = (size_t)64 * stride_of(H, v.xf);
        if (v.xf) { o.expfile_path = g_xf; o.expfile_spot = 0; }
        o.miss_split = v.split;
        o.miss_split_shards = !v.xf;
        o.expfile_verify = v.verify;
        T.emplace_back(new Tiers(H.ck, nullptr, *H.cpu, o));
        if (v.xf && !T.back()->expfile_active()) { report("S1-P: performance", false, T.back()->expfile_status()); return; }
    }
    // cold raw reads: shards (read_bench) vs file (read_bench_file), interleaved
    {
        std::vector<double> a, b, lat;
        for (int i = 0; i < 60; i++) {
            T[0]->read_bench({fresh[fp++]}, 1, &lat); if (i >= 4) a.push_back(lat[0]);
            T[1]->read_bench_file({fresh[fp++]}, 1, &lat); if (i >= 4) b.push_back(lat[0]);
        }
        printf("RESULT s1_cold_read_ms one expert, nothing else in flight: shards median=%.3f p90=%.3f | file median=%.3f p90=%.3f (56 each)\n", median(a),
               pct(a, 0.9), median(b), pct(b, 0.9));
    }
    Rng g(31);
    for (int k : {1, K}) {
        std::vector<std::vector<double>> wall((size_t)NV);
        for (auto& t : T) t->reset_stats();
        const int reps = k == 1 ? 48 : 14;
        for (int i = 0; i < reps; i++) {
            for (int j = 0; j < NV; j++) {
                const int vi = (i + j) % NV;                   // rotate the order
                std::vector<int> ids;
                int ord = -1;
                if (k == 1) { const int gg = fresh[fp++]; ord = gg / NE; ids.push_back(gg % NE); }
                else {
                    ord = fresh[fp] / NE;
                    for (size_t q = fp; q < fresh.size() && (int)ids.size() < k; q++)
                        if (fresh[q] / NE == ord) { ids.push_back(fresh[q] % NE); std::swap(fresh[q], fresh[fp]); fp++; }
                }
                Timer t;
                H.step(*T[(size_t)vi], ord, ids, rand_weights(g, (int)ids.size()), i % 3, false);
                wall[(size_t)vi].push_back(t.ms());
            }
        }
        for (int j = 0; j < NV; j++) {
            const Tiers::Stats st = T[(size_t)j]->stats();
            printf("RESULT s1_miss_cost_%d %-16s begin+finish median=%.3f ms p90=%.3f | per miss: read %.3f ms, convert %.3f ms, evaluate %.3f ms; split %llu, verified %llu\n",
                   k, vs[j].name, median(wall[(size_t)j]), pct(wall[(size_t)j], 0.9), st.ms_io / (double)std::max<u64>(1, st.misses),
                   st.ms_convert / (double)std::max<u64>(1, st.misses), st.ms_eval / (double)std::max<u64>(1, st.misses), (unsigned long long)st.split_reads,
                   (unsigned long long)st.xf_verified);
        }
    }
    printf("S1 perf: %zu distinct experts read (%.2f GB)\n", fp, (double)fp * (double)H.rec / 1073741824.0);
}

} // namespace s1

// ================================================================================================ X: adversarial tests 
// Written against the implementation, with a second, independently written reference:
//   * the location of an expert comes from its four tensor NAMES (slot table + Checkpoint::get), not from expert_locs();
//   * the bytes come from the test's own synchronous unbuffered handle (positional reads), cross-checked against
//     Checkpoint::read tensor by tensor;
//   * the math is a dense double-precision evaluation, weight by weight (own nibble decode, 2^(s-127) from a table),
//     including a double-precision activation.
// Nothing of Harness::ensure / ref_expert / expert_locs is used below.
namespace adv {

extern "C" BOOL WINAPI K32QueryWorkingSetEx(HANDLE, PVOID, DWORD);
extern "C" BOOL WINAPI K32EmptyWorkingSet(HANDLE);
extern "C" BOOL WINAPI K32GetProcessMemoryInfo(HANDLE, void*, DWORD);
struct WsEx { PVOID va; ULONG_PTR flags; };          // PSAPI_WORKING_SET_EX_INFORMATION: bit 0 = Valid, bit 22 = Locked

static const char* const LEAF[4] = {"w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale"};

struct Ref2 {
    Checkpoint ck;
    ModelConfig c;
    int L, F;
    size_t rec;
    size_t part[4];
    std::vector<HANDLE> fh;
    u8* buf = nullptr;
    std::vector<std::string> pfx;
    std::unordered_map<u64, std::vector<double>> memo;      // (g, r index) -> y[L]
    double pow2[256];
    u64 evals = 0;

    explicit Ref2(const Checkpoint& k) : ck(k), c(k.cfg), L(k.cfg.latent), F(k.cfg.exp_hidden) {
        part[0] = (size_t)F * (size_t)(L / 2);
        part[1] = (size_t)F * (size_t)(L / 32);
        part[2] = (size_t)L * (size_t)(F / 2);
        part[3] = (size_t)L * (size_t)(F / 32);
        rec = part[0] + part[1] + part[2] + part[3];
        for (int b = 0; b < 256; b++) pow2[b] = std::ldexp(1.0, b - 127);
        for (int s = 0; s < ck.n_shards(); s++) {
            HANDLE h = CreateFileW(widen(ck.shard_path(s)).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, nullptr);
            if (h == INVALID_HANDLE_VALUE) die("adv: cannot open %s", ck.shard_path(s).c_str());
            fh.push_back(h);
        }
        buf = (u8*)VirtualAlloc(nullptr, rec + 2 * 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (!buf) die("adv: VirtualAlloc failed");
    }
    ~Ref2() {
        for (HANDLE h : fh) CloseHandle(h);
        VirtualFree(buf, 0, MEM_RELEASE);
    }
    const std::string& prefix(int ord) {
        if ((int)pfx.size() <= ord) pfx.resize((size_t)ord + 1);
        std::string& p = pfx[(size_t)ord];
        if (p.empty()) {
            if (ord == c.n_moe) p = "mtp_layers.0.";
            else
                for (const BlockSpec& b : c.blocks) {
                    if (b.moe_ord != ord) continue;
                    for (int slot : {b.mixer_slot, b.ffn_slot}) {
                        if (slot < 0) continue;
                        const std::string q = "layers." + std::to_string(slot) + ".";
                        if (ck.has(q + "experts.0.w1.weight")) p = q;
                    }
                }
            if (p.empty()) die("adv: no expert tensors found for MoE ordinal %d", ord);
        }
        return p;
    }
    std::string tname(int g, int q) { return prefix(g / c.n_experts) + "experts." + std::to_string(g % c.n_experts) + "." + LEAF[q]; }
    // where the record starts, from the tensor names (dies unless the four tensors are U8, of the expected size and contiguous)
    void where(int g, int* shard, u64* off) {
        u64 o0 = 0, pos = 0;
        int s0 = -1;
        for (int q = 0; q < 4; q++) {
            const TensorInfo& t = ck.get(tname(g, q));
            if (t.dtype != DType::U8 || t.nbytes != part[q]) die("adv: unexpected tensor %s", t.name.c_str());
            if (q == 0) { s0 = t.shard; o0 = t.offset; }
            else if (t.shard != s0 || t.offset != o0 + pos) die("adv: %s is not contiguous with its expert", t.name.c_str());
            pos += t.nbytes;
        }
        *shard = s0;
        *off = o0;
    }
    u64 aligned_len(int g) {
        int s; u64 off;
        where(g, &s, &off);
        return ((off + rec + 4095) & ~4095ull) - (off & ~4095ull);
    }
    void read(int g, u8* dst) {
        int s; u64 off;
        where(g, &s, &off);
        const u64 a0 = off & ~4095ull, a1 = (off + rec + 4095) & ~4095ull;
        OVERLAPPED ov;
        memset(&ov, 0, sizeof ov);
        ov.Offset = (DWORD)a0;
        ov.OffsetHigh = (DWORD)(a0 >> 32);
        DWORD got = 0;
        if (!ReadFile(fh[(size_t)s], buf, (DWORD)(a1 - a0), &got, &ov) || got < (off - a0) + rec) die("adv: read of expert %d failed (error %lu)", g, GetLastError());
        memcpy(dst, buf + (off - a0), rec);
    }
    static double dec(unsigned code) {
        const unsigned i = code & 7;
        const double m = i < 4 ? 0.5 * i : i == 4 ? 2.0 : i == 5 ? 3.0 : i == 6 ? 4.0 : 6.0;
        return (code & 8) ? -m : m;
    }
    void eval(const u8* cb, const f32* r, double* y) const {
        const u8* w1 = cb;
        const u8* s1 = w1 + part[0];
        const u8* w2 = s1 + part[1];
        const u8* s2 = w2 + part[2];
        const double cl = (double)c.act_clamp;
        double tab[16];
        for (unsigned k = 0; k < 16; k++) tab[k] = dec(k);
        std::vector<double> h((size_t)F);
        for (int j = 0; j < F; j++) {
            double a = 0;
            for (int i = 0; i < L; i++) {
                const unsigned nib = (w1[(size_t)j * (L / 2) + (size_t)(i / 2)] >> (4 * (i & 1))) & 15u;
                a += tab[nib] * pow2[s1[(size_t)j * (L / 32) + (size_t)(i / 32)]] * (double)r[i];
            }
            double v = 0;
            if (a > 0) { v = cl * std::tanh(a / cl); v *= v; }
            h[(size_t)j] = v;
        }
        for (int o = 0; o < L; o++) {
            double a = 0;
            for (int j = 0; j < F; j++) {
                const unsigned nib = (w2[(size_t)o * (F / 2) + (size_t)(j / 2)] >> (4 * (j & 1))) & 15u;
                a += tab[nib] * pow2[s2[(size_t)o * (F / 32) + (size_t)(j / 32)]] * h[(size_t)j];
            }
            y[o] = a;
        }
    }
    void need(const std::vector<int>& gl, int ri, const f32* r) {
        std::vector<int> todo;
        for (int g : gl)
            if (!memo.count((u64)g * 16 + (u64)ri) && std::find(todo.begin(), todo.end(), g) == todo.end()) todo.push_back(g);
        for (size_t i0 = 0; i0 < todo.size(); i0 += 8) {
            const size_t n = std::min<size_t>(8, todo.size() - i0);
            std::vector<std::vector<u8>> can(n, std::vector<u8>(rec));
            std::vector<std::vector<double>> y(n, std::vector<double>((size_t)L));
            for (size_t i = 0; i < n; i++) read(todo[i0 + i], can[i].data());
            std::vector<std::thread> th;
            for (size_t i = 0; i < n; i++) th.emplace_back([&, i] { eval(can[i].data(), r, y[i].data()); });
            for (auto& t : th) t.join();
            for (size_t i = 0; i < n; i++) memo[(u64)todo[i0 + i] * 16 + (u64)ri] = std::move(y[i]);
            evals += n;
        }
    }
};

struct Adv {
    Harness& H;
    Ref2 R;
    std::vector<int> gs;
    std::vector<f32> gw, zc, zg;
    int n_gpu = 0;
    explicit Adv(Harness& h) : H(h), R(h.ck) {}

    // error of the last step's z_cpu + z_gpu against the reference of (ord, ids, w)
    double err_against(int ord, const std::vector<int>& ids, const std::vector<f32>& w, int ri) {
        std::vector<int> gl;
        for (int e : ids) gl.push_back(ord * R.c.n_experts + e);
        R.need(gl, ri, H.rs[(size_t)ri].data());
        std::vector<const double*> y;
        for (int g : gl) y.push_back(R.memo[(u64)g * 16 + (u64)ri].data());
        double ma = 0, md = 0;
        for (int q = 0; q < R.L; q++) {
            double ref = 0;
            for (size_t i = 0; i < gl.size(); i++) ref += (double)w[i] * y[i][q];
            const double dl = (double)zc[(size_t)q] + (double)zg[(size_t)q] - ref;
            if (!(dl == dl)) return 1e30;
            ma = std::max(ma, std::fabs(ref));
            md = std::max(md, std::fabs(dl));
        }
        return ma == 0 ? (md == 0 ? 0.0 : 1e30) : md / ma;
    }
    // one MoE step with the engine's calling pattern (finish only if has_cpu_work() or no GPU pair)
    double step(Tiers& T, int ord, const std::vector<int>& ids, const std::vector<f32>& w, int ri) {
        const f32* r = H.rs[(size_t)ri].data();
        zc.assign((size_t)R.L, 77.0f);
        zg.assign((size_t)R.L, 0.0f);
        T.begin(ord, ids.data(), w.data(), (int)ids.size(), gs, gw);
        n_gpu = (int)gs.size();
        if (n_gpu > 0) {
            if (!H.slab) die("adv: VRAM slots returned without a slab");
            gpu::upload(H.r_dev, r, (size_t)R.L * sizeof(f32));
            int n = n_gpu;
            gpu::experts_run(H.slab, H.r_dev, H.z_dev, 1, &n, gs.data(), gw.data(), R.c.act_clamp);
        }
        if (T.has_cpu_work() || n_gpu == 0) T.finish(r, zc.data());
        else zc.assign((size_t)R.L, 0.0f);
        if (n_gpu > 0) gpu::download(zg.data(), H.z_dev, (size_t)R.L * sizeof(f32));
        return err_against(ord, ids, w, ri);
    }
};

static std::vector<int> ssd_experts(const Tiers& T, int ord, int NE, Rng& g, int n) {
    std::vector<int> v = experts_in(T, ord, NE, Tiers::SSD);
    for (size_t i = v.size(); i > 1; i--) std::swap(v[i - 1], v[(size_t)g.below((int)i)]);
    if ((int)v.size() < n) die("adv: ordinal %d has only %zu experts on SSD, %d needed", ord, v.size(), n);
    v.resize((size_t)n);
    return v;
}

// ---------------------------------------------------------------------------------------------- X1: identity
static void x_identity(Adv& A) {
    const ModelConfig& c = A.R.c;
    const int K = c.top_k, NE = c.n_experts;
    const size_t rec = A.R.rec, stride = (rec + 63) & ~(size_t)63;
    const int n_all = c.n_moe + (c.has_mtp ? 1 : 0);
    TierOptions o;
    o.ram_bytes = (size_t)K * stride;
    o.n_moe = n_all;
    o.lock_memory = false;
    o.verbose = false;
    Tiers T(A.H.ck, nullptr, *A.H.cpu, o);
    bool loc_ok = T.n_managed() == n_all * NE;
    u64 max_off = 0;
    std::vector<int> eofs;
    for (int g = 0; g < T.n_managed(); g++) {
        int sh; u64 off;
        A.R.where(g, &sh, &off);
        const ExpertLoc& l = T.loc_of(g);
        loc_ok &= l.shard == sh && l.offset == off;
        max_off = std::max(max_off, off);
        if (((off + rec + 4095) & ~4095ull) > A.R.ck.shard_size(sh)) eofs.push_back(g);
    }
    report("X1: loc_of(g) == location of the expert's tensors found by NAME, all ordinals", loc_ok,
           strf("(%d experts in %d ordinals%s, highest offset %.2f GB, %zu with a sector superset past the end of the shard)", T.n_managed(), n_all,
                c.has_mtp ? " incl. MTP" : "", (double)max_off / 1073741824.0, eofs.size()));
    Rng g(4711);
    std::vector<int> ords = {0, c.n_moe / 2, c.n_moe - 1};
    if (c.has_mtp) ords.push_back(c.n_moe);
    std::vector<int> sample;
    auto add = [&](int x) { if (std::find(sample.begin(), sample.end(), x) == sample.end()) sample.push_back(x); };
    for (int x : eofs) if (sample.size() < 8) add(x);                     // the short-read case first: these are routed below
    const size_t n_eof = sample.size();
    for (int ord : ords) { add(ord * NE); add(ord * NE + NE - 1); add(ord * NE + g.below(NE)); }
    std::vector<u8> viaT(sample.size() * rec), byname(rec), own(rec);
    T.read_bench(sample, 4, nullptr, nullptr, viaT.data());
    bool bytes_ok = true;
    for (size_t i = 0; i < sample.size(); i++) {
        size_t pos = 0;
        for (int q = 0; q < 4; q++) {
            const TensorInfo& t = A.R.ck.get(A.R.tname(sample[i], q));
            A.R.ck.read(t, byname.data() + pos);
            pos += (size_t)t.nbytes;
        }
        A.R.read(sample[i], own.data());
        bytes_ok &= pos == rec && memcmp(viaT.data() + i * rec, byname.data(), rec) == 0 && own == byname;
    }
    report("X1: bytes read by Tiers == the four tensors read by name (Checkpoint::read)", bytes_ok, strf("(%zu experts)", sample.size()));
    double worst = 0, neg_id = 0, neg_w = 0;
    bool ok = true;
    int steps = 0;
    size_t eof_routed = 0;
    for (int ord = 0; ord < n_all; ord++) {
        std::vector<int> ids;
        for (size_t i = 0; i < sample.size(); i++)
            if (sample[i] / NE == ord && (int)ids.size() < K) { ids.push_back(sample[i] % NE); eof_routed += i < n_eof; }
        if (ids.empty()) continue;
        const std::vector<f32> w = rand_weights(g, (int)ids.size());
        const double e = A.step(T, ord, ids, w, steps % 3);
        worst = std::max(worst, e);
        for (int x : ids) ok &= T.tier_of(ord * NE + x) == Tiers::RAM;
        // negative controls: the comparison must notice one wrong expert and a 0.1% weight error
        std::vector<int> ids2 = ids;
        do { ids2[0] = (ids2[0] + 1) % NE; } while (std::find(ids.begin(), ids.end(), ids2[0]) != ids.end());
        neg_id = A.err_against(ord, ids2, w, steps % 3);
        std::vector<f32> w2 = w;
        for (auto& x : w2) x *= 1.001f;
        neg_w = A.err_against(ord, ids, w2, steps % 3);
        ok &= neg_id > 1e-2 && neg_w > 5e-4;
        steps++;
    }
    report("X1: steps on first / last / MTP ordinals vs the independent reference", ok && worst <= 1e-4 && steps >= 1 && eof_routed == n_eof,
           strf("(%d steps, max rel err %.2e, %zu experts whose read is cut short by the end of the shard; negative controls: wrong expert %.1e, weights * 1.001 %.1e)",
                steps, worst, eof_routed, neg_id, neg_w));
}

// ---------------------------------------------------------------------------------------------- X2: arena of exactly top_k records
static void x_exact_arena(Adv& A, int io_threads, bool streaming) {
    const ModelConfig& c = A.R.c;
    const int K = c.top_k, NE = c.n_experts;
    const size_t stride = (A.R.rec + 63) & ~(size_t)63;
    const int n_ord = std::min(2, c.n_moe);
    TierOptions o;
    o.ram_bytes = (size_t)K * stride;
    o.n_moe = n_ord;
    o.lock_memory = false;
    o.verbose = false;
    o.io_threads = io_threads;
    o.miss_streaming = streaming;
    Tiers T(A.H.ck, nullptr, *A.H.cpu, o);
    const int N = T.n_managed();
    Rng g(100 + (u64)io_threads);
    bool all = T.n_ram_slots() == K;
    double worst = 0;
    int stepno = 0;
    u64 tot_miss = 0;
    auto run = [&](const char* what, int ord, const std::vector<int>& ids) {
        std::vector<u8> before((size_t)N);
        int res_before = 0;
        for (int x = 0; x < N; x++) { before[(size_t)x] = (u8)T.tier_of(x); res_before += before[(size_t)x] == Tiers::RAM; }
        std::vector<int> distinct_miss;
        u64 exp_hits = 0, exp_bytes = 0;
        for (int e : ids) {
            const int x = ord * NE + e;
            if (before[(size_t)x] == Tiers::SSD && std::find(distinct_miss.begin(), distinct_miss.end(), x) == distinct_miss.end()) distinct_miss.push_back(x);
            else exp_hits++;
        }
        for (int x : distinct_miss) exp_bytes += A.R.aligned_len(x);
        const u64 exp_miss = distinct_miss.size();
        const u64 exp_evict = (u64)std::max(0, res_before + (int)exp_miss - K);
        T.reset_stats();
        const double e = A.step(T, ord, ids, rand_weights(g, (int)ids.size()), stepno++ % 3);
        const Tiers::Stats st = T.stats();
        bool ok = e <= 1e-4 && st.misses == exp_miss && st.evictions == exp_evict && st.hits_ram == exp_hits && st.hits_vram == 0 && st.bytes_read == exp_bytes &&
                  A.n_gpu == 0 && !T.has_cpu_work() && T.pending_cpu() == 0 && tables_ok(T);
        int res_after = 0;
        for (int x = 0; x < N; x++) res_after += T.tier_of(x) == Tiers::RAM;
        ok &= res_after == std::min(K, res_before + (int)exp_miss);
        for (int e2 : ids) ok &= T.tier_of(ord * NE + e2) == Tiers::RAM;
        if (!ok)
            printf("X2 [%s] FAILED: rel err %.2e; misses %llu (expected %llu), evictions %llu (%llu), RAM hits %llu (%llu), bytes %llu (%llu), residents %d\n", what, e,
                   (unsigned long long)st.misses, (unsigned long long)exp_miss, (unsigned long long)st.evictions, (unsigned long long)exp_evict,
                   (unsigned long long)st.hits_ram, (unsigned long long)exp_hits, (unsigned long long)st.bytes_read, (unsigned long long)exp_bytes, res_after);
        all &= ok;
        worst = std::max(worst, e);
        tot_miss += st.misses;
    };
    const std::vector<int> a = ssd_experts(T, 0, NE, g, K);
    run("first step: K misses into free slots", 0, a);
    const std::vector<int> b = ssd_experts(T, n_ord - 1, NE, g, K);
    run("K misses evict all K residents", n_ord - 1, b);
    for (int e : a) if (n_ord > 1 || std::find(b.begin(), b.end(), e) == b.end()) all &= T.tier_of(e) == Tiers::SSD;
    run("the same step again: K hits", n_ord - 1, b);
    {
        const int x = ssd_experts(T, 0, NE, g, 1)[0];
        run("K copies of one missing expert", 0, std::vector<int>((size_t)K, x));
        std::vector<int> p = ssd_experts(T, 0, NE, g, std::max(1, K / 2)), ids;
        for (int i = 0; i < K; i++) ids.push_back(p[(size_t)(i / 2) % p.size()]);
        run("pairs of duplicated misses", 0, ids);
        std::vector<int> res = experts_in(T, 0, NE, Tiers::RAM), mix;
        for (int i = 0; i < K / 2 && i < (int)res.size(); i++) mix.push_back(res[(size_t)i]);
        const int nh = (int)mix.size();
        for (int e : ssd_experts(T, 0, NE, g, K - nh)) mix.push_back(e);
        for (int i = 0; i + 1 < nh; i += 2) std::swap(mix[(size_t)i], mix[(size_t)(K - 1 - i)]);     // interleave hits and misses
        run("hits that must survive the evictions of the same step", 0, mix);
        run("k = 0", 0, std::vector<int>());
        run("k = 1, a miss", n_ord - 1, ssd_experts(T, n_ord - 1, NE, g, 1));
    }
    std::vector<int> prev;
    int prev_ord = -1;
    for (int s = 0; s < 24; s++) {
        const int ord = s % n_ord;
        const std::vector<int> ids = ssd_experts(T, ord, NE, g, K);
        run("all-miss step", ord, ids);
        // exactly K records: everything that was resident before is gone
        for (int e : prev) all &= T.tier_of(prev_ord * NE + e) == Tiers::SSD;
        prev = ids;
        prev_ord = ord;
    }
    report(strf("X2: arena of exactly top_k records, every step all-miss, duplicates (%d I/O thread%s, %s stores)", io_threads, io_threads == 1 ? "" : "s",
                streaming ? "streaming" : "cached").c_str(),
           all && worst <= 1e-4, strf("(%d steps, %llu misses, max rel err %.2e)", stepno, (unsigned long long)tot_miss, worst));
}

// ---------------------------------------------------------------------------------------------- X3: rebalance interleaved with steps
// Tokens of n_ord MoE steps with a sliding hot window, rebalance after every step or every token, against
//   * the independent reference (every step, plus a full audit of every VRAM and RAM resident);
//   * an independent model of the decayed counter (double): heat <- heat * 2^(-1/(half_life * n_ord)) per begin(), +1 per id;
//   * the documented policies, judged with the model's heats: free RAM slots first, then the coldest residents not in
//     the step; promotions take the hottest RAM experts and displace the coldest VRAM experts, which stay in RAM.
static void x_rebalance(Adv& A, bool preload, double half_life, f32 ratio, f32 margin, int tokens) {
    const ModelConfig& c = A.R.c;
    const int K = c.top_k, NE = c.n_experts;
    const size_t stride = (A.R.rec + 63) & ~(size_t)63;
    const int n_ord = std::min(2, c.n_moe);
    const int NV = A.H.slab ? std::min(12, std::max(1, n_ord * NE / 8)) : 0;
    TierOptions o;
    o.ram_bytes = (size_t)(K + 6) * stride;
    o.vram_slots = NV;
    o.n_moe = n_ord;
    o.lock_memory = false;
    o.verbose = false;
    o.half_life_tokens = half_life;
    o.promote_ratio = ratio;
    o.promote_margin = margin;
    o.io_threads = preload ? 4 : 2;
    Tiers T(A.H.ck, A.H.slab, *A.H.cpu, o);
    if (preload) T.load_initial();
    const int N = T.n_managed(), NR = T.n_ram_slots();
    const double decay = std::pow(2.0, -1.0 / (half_life * (double)n_ord));
    std::vector<double> sim((size_t)N, 0.0);
    Rng g(preload ? 31 : 32);
    bool ok_step = true, ok_evict = true, ok_heat = true, ok_reb = true, ok_fix = true, ok_tab = true;
    double worst = 0, worst_heat = 0;
    u64 n_steps = 0, n_evict = 0, n_miss = 0, n_promo = 0, n_vram_only = 0, n_free_fill = 0;
    auto snapshot = [&] { std::vector<u8> v((size_t)N); for (int x = 0; x < N; x++) v[(size_t)x] = (u8)T.tier_of(x); return v; };
    auto do_step = [&](int ord, const std::vector<int>& ids) {
        const std::vector<u8> before = snapshot();
        const std::vector<double> sim0 = sim;
        int want_gpu = 0, res_before = 0;
        std::vector<int> dm;
        for (int x = 0; x < N; x++) res_before += before[(size_t)x] == Tiers::RAM;
        for (int e : ids) {
            const int x = ord * NE + e;
            want_gpu += before[(size_t)x] == Tiers::VRAM;
            if (before[(size_t)x] == Tiers::SSD && std::find(dm.begin(), dm.end(), x) == dm.end()) dm.push_back(x);
        }
        const double e = A.step(T, ord, ids, rand_weights(g, (int)ids.size()), 0);
        for (auto& s : sim) s *= decay;
        for (int e2 : ids) sim[(size_t)(ord * NE + e2)] += 1.0;
        worst = std::max(worst, e);
        bool ok = e <= 1e-4 && A.n_gpu == want_gpu && !T.has_cpu_work();
        if (want_gpu == (int)ids.size() && !ids.empty()) n_vram_only++;
        for (int e2 : ids) {
            const int x = ord * NE + e2;
            ok &= T.tier_of(x) == (before[(size_t)x] == Tiers::VRAM ? Tiers::VRAM : Tiers::RAM);
        }
        double max_ev = -1, min_surv = 1e300;
        int res_after = 0;
        for (int x = 0; x < N; x++) {
            const Tiers::Tier t = T.tier_of(x);
            res_after += t == Tiers::RAM;
            if (before[(size_t)x] == Tiers::VRAM) ok &= t == Tiers::VRAM;                  // a step never touches the VRAM tier
            if (before[(size_t)x] != Tiers::RAM) continue;
            const bool in_step = x / NE == ord && std::find(ids.begin(), ids.end(), x % NE) != ids.end();
            if (t == Tiers::SSD) { max_ev = std::max(max_ev, sim0[(size_t)x]); n_evict++; ok &= !in_step; }
            else if (!in_step) min_surv = std::min(min_surv, sim0[(size_t)x]);
        }
        ok &= res_after == std::min(NR, res_before + (int)dm.size());                      // free slots are used before anything is evicted
        if (max_ev >= 0 && min_surv < 1e300) ok_evict &= max_ev <= min_surv * (1 + 1e-4) + 1e-6;   // the coldest go first
        for (int x = 0; x < N; x++) {
            const double h = (double)T.heat_of(x), d = std::fabs(h - sim[(size_t)x]) / std::max(1.0, sim[(size_t)x]);
            if (!(h == h) || !(d <= 1e-3)) ok_heat = false;
            else worst_heat = std::max(worst_heat, d);
        }
        ok_step &= ok;
        n_miss += dm.size();
        n_steps++;
    };
    auto do_reb = [&](int mx) {
        const std::vector<u8> before = snapshot();
        int nv_before = 0;
        for (int x = 0; x < N; x++) nv_before += before[(size_t)x] == Tiers::VRAM;
        const int mv = T.rebalance(mx);
        int promoted = 0, displaced = 0, nv = 0;
        double min_prom = 1e300, max_disp = -1, max_stay = -1, max_ram = -1, min_vram = 1e300;
        bool ok = mv >= 0 && mv <= mx;
        for (int x = 0; x < N; x++) {
            const Tiers::Tier t = T.tier_of(x);
            const u8 b = before[(size_t)x];
            nv += t == Tiers::VRAM;
            if (b == Tiers::SSD) ok &= t == Tiers::SSD;
            if (b == Tiers::RAM) {
                ok &= t != Tiers::SSD;                                                     // rebalance never drops a RAM expert
                if (t == Tiers::VRAM) { promoted++; min_prom = std::min(min_prom, sim[(size_t)x]); }
                else max_stay = std::max(max_stay, sim[(size_t)x]);
            }
            if (b == Tiers::VRAM && t != Tiers::VRAM) { displaced++; max_disp = std::max(max_disp, sim[(size_t)x]); ok &= t == Tiers::RAM; }
            if (t == Tiers::RAM) max_ram = std::max(max_ram, sim[(size_t)x]);
            if (t == Tiers::VRAM) min_vram = std::min(min_vram, sim[(size_t)x]);
        }
        const int filled = std::min(mv, NV - nv_before);                                   // free VRAM slots are filled first
        ok &= promoted == mv && displaced == mv - filled && nv == nv_before + filled;
        if (promoted && max_stay >= 0) ok &= min_prom >= max_stay * (1 - 1e-4) - 1e-6;      // the hottest RAM experts were taken
        if (displaced) ok &= min_prom > (double)ratio * max_disp + (double)margin - 1e-3 * (1 + max_disp);
        if (mv < mx && max_ram >= 0) {                                                     // stopped by the policy: nothing clearly hotter is left
            if (nv < NV) ok_fix &= max_ram <= 1e-6;
            else ok_fix &= max_ram <= (double)ratio * min_vram + (double)margin + 1e-3 * (1 + min_vram);
        }
        ok_reb &= ok;
        n_promo += (u64)mv;
        n_free_fill += (u64)filled;
        ok_tab &= tables_ok(T);
    };
    const int W = std::min(NE, K + 4);
    for (int t = 0; t < tokens; t++) {
        for (int ord = 0; ord < n_ord; ord++) {
            const int start = (t / 10 * 3 + 37 * ord) % NE;
            std::vector<int> ids;
            if (NV > 0 && t % 7 == 5) {                                                    // VRAM residents only: finish() is skipped
                std::vector<int> ev = experts_in(T, ord, NE, Tiers::VRAM);
                for (int i = 0; i < K && i < (int)ev.size(); i++) ids.push_back(ev[(size_t)((i * 5 + t) % (int)ev.size())]);
            }
            if (ids.empty()) {
                while ((int)ids.size() < K) {
                    const int e = g.uni() < 0.75 ? (start + g.below(W)) % NE : g.below(NE);
                    if (std::find(ids.begin(), ids.end(), e) == ids.end()) ids.push_back(e);
                }
                if (t % 9 == 4) { ids[1] = ids[0]; ids[(size_t)K - 1] = ids[(size_t)K - 2]; }   // duplicates
            }
            do_step(ord, ids);
            if (NV > 0 && t % 3 != 2) do_reb(t % 3 == 0 ? 1 : 3);                           // between the MoE steps of one token
        }
        if (NV > 0) do_reb(t % 5 == 0 ? 64 : 2);                                           // end of token
    }
    // full audit: every resident expert alone, VRAM residents through the GPU kernel
    {
        const std::vector<u8> tiers = snapshot();
        for (int x = 0; x < N; x++) {
            if (tiers[(size_t)x] == Tiers::SSD) continue;
            do_step(x / NE, std::vector<int>(1, x % NE));
            ok_step &= A.n_gpu == (tiers[(size_t)x] == Tiers::VRAM ? 1 : 0);
        }
    }
    const Tiers::Stats st = T.stats();
    const bool counted = st.promotions == n_promo && st.evictions == n_evict && (NV == 0 || n_promo > 0) && n_evict > 0 && n_miss > 0;
    report(strf("X3: rebalance interleaved with steps (%s, half-life %.3g tokens, ratio %.1f, margin %.1f)", preload ? "after load_initial" : "empty tiers", half_life,
                (double)ratio, (double)margin).c_str(),
           ok_step && ok_evict && ok_heat && ok_reb && ok_fix && ok_tab && counted && worst <= 1e-4,
           strf("(%llu steps, max rel err %.2e; %llu misses, %llu evictions, %llu promotions of which %llu into free slots, %llu VRAM-only steps; heat vs model %.1e)%s%s%s%s%s%s",
                (unsigned long long)n_steps, worst, (unsigned long long)n_miss, (unsigned long long)n_evict, (unsigned long long)n_promo,
                (unsigned long long)n_free_fill, (unsigned long long)n_vram_only, worst_heat, ok_step ? "" : " [step]", ok_evict ? "" : " [eviction order]",
                ok_heat ? "" : " [heat]", ok_reb ? "" : " [rebalance]", ok_fix ? "" : " [fixed point]", counted ? "" : " [counters]"));
    if (!A.H.slab) printf("X3: NOTE: no slab in this run: the VRAM tier and rebalance are NOT tested here\n");
}

// ---------------------------------------------------------------------------------------------- X4: is the arena really pinned, within budget
static void x_pinned(Adv& A) {
    const ModelConfig& c = A.R.c;
    const int K = c.top_k;
    const size_t stride = (A.R.rec + 63) & ~(size_t)63;
    for (int variant = 0; variant < 2; variant++) {
        TierOptions o;
        o.ram_bytes = std::max((size_t)K, (size_t)48) * stride + stride / 2;        // not a whole number of records
        o.n_moe = std::min(2, c.n_moe);
        o.lock_memory = variant == 0;
        o.verbose = false;
        Tiers T(A.H.ck, nullptr, *A.H.cpu, o);
        const u8* base = T.ram_base();
        const size_t bytes = (size_t)T.n_ram_slots() * T.ram_stride();
        bool ok = base && ((uintptr_t)base & 63) == 0 && T.ram_stride() % 64 == 0 && T.ram_stride() >= A.R.rec && bytes <= o.ram_bytes &&
                  T.n_ram_slots() == (int)std::min<size_t>(o.ram_bytes / stride, (size_t)T.n_managed());
        MEMORY_BASIC_INFORMATION mbi;
        ok &= VirtualQuery(base, &mbi, sizeof mbi) == sizeof mbi && mbi.Type == MEM_PRIVATE && mbi.State == MEM_COMMIT && mbi.AllocationBase == (PVOID)base;
        std::vector<WsEx> q;
        for (size_t p = 0; p < bytes; p += 4096) if (p % (16 * 4096) == 0 || p + 4096 >= bytes) q.push_back({(PVOID)(base + p), 0});
        auto count = [&](int bit) {
            if (!K32QueryWorkingSetEx(GetCurrentProcess(), q.data(), (DWORD)(q.size() * sizeof(WsEx)))) die("adv: QueryWorkingSetEx failed (error %lu)", GetLastError());
            size_t n = 0;
            for (const WsEx& w : q) n += (size_t)((w.flags >> bit) & 1);
            return n;
        };
        const size_t valid0 = count(0), locked0 = count(22);
        size_t valid1 = 0;
        if (variant == 0) {
            // trimming the working set must not be able to take a pinned page away
            K32EmptyWorkingSet(GetCurrentProcess());
            valid1 = count(0);
            ok &= T.memory_locked() && valid0 == q.size() && locked0 == q.size() && valid1 == q.size();
        } else ok &= !T.memory_locked() && valid0 == q.size() && locked0 == 0;       // resident (pre-touched) but not pinned
        report(variant == 0 ? "X4: lock_memory: every sampled arena page is valid and locked, also after a working-set trim"
                            : "X4: lock_memory = false: arena resident, not locked; never larger than ram_bytes",
               ok, strf("(%d records, %.1f MB, %zu pages sampled: %zu valid, %zu locked%s)", T.n_ram_slots(), (double)bytes / 1048576.0, q.size(), valid0, locked0,
                        variant == 0 ? strf(", %zu valid after EmptyWorkingSet", valid1).c_str() : ""));
    }
}

// ---------------------------------------------------------------------------------------------- X5: abandoned steps, extreme half-lives
static void x_abandon_decay(Adv& A) {
    const ModelConfig& c = A.R.c;
    const int K = c.top_k, NE = c.n_experts;
    const size_t stride = (A.R.rec + 63) & ~(size_t)63;
    Rng g(606);
    {   // a Tiers object destroyed with reads in flight must drain them (no hang, no crash), with 1 and 4 I/O threads
        Timer tm;
        for (int rep = 0; rep < 8; rep++) {
            TierOptions o;
            o.ram_bytes = (size_t)K * stride;
            o.n_moe = 1;
            o.lock_memory = false;
            o.verbose = false;
            o.io_threads = rep % 2 ? 4 : 1;
            Tiers T(A.H.ck, nullptr, *A.H.cpu, o);
            std::vector<int> gs;
            std::vector<f32> gw;
            const std::vector<int> ids = pick_distinct(g, NE, K);
            const std::vector<f32> w = rand_weights(g, K);
            T.begin(0, ids.data(), w.data(), K, gs, gw);
            if (rep % 4 >= 2) Sleep(3);                                               // completions already queued
        }
        report("X5: destructor with K reads in flight (step never finished)", true, strf("(8 objects, %.0f ms)", tm.ms()));
    }
    // half-lives that make the internal increment overflow its renormalisation threshold at once / every other step
    for (double hl : {1e-4, 0.05, 0.6}) {
        TierOptions o;
        o.ram_bytes = (size_t)K * stride;
        o.n_moe = 1;
        o.lock_memory = false;
        o.verbose = false;
        o.half_life_tokens = hl;
        Tiers T(A.H.ck, nullptr, *A.H.cpu, o);
        const double decay = std::pow(2.0, -1.0 / hl);
        std::vector<double> sim((size_t)NE, 0.0);
        bool ok_heat = true, ok_ev = true;
        double worst = 0;
        std::vector<int> pool = pick_distinct(g, NE, std::min(NE, K + 3));            // a few experts, used again and again
        for (int s = 0; s < 150; s++) {
            std::vector<int> ids;
            const int k = 1 + g.below(K);
            for (int i = 0; i < k; i++) ids.push_back(pool[(size_t)g.below((int)pool.size())]);     // with duplicates
            const std::vector<u8> before = [&] { std::vector<u8> v((size_t)NE); for (int x = 0; x < NE; x++) v[(size_t)x] = (u8)T.tier_of(x); return v; }();
            const std::vector<double> sim0 = sim;
            const double e = A.step(T, 0, ids, rand_weights(g, k), 1);
            worst = std::max(worst, e);
            for (auto& x : sim) x *= decay;
            for (int e2 : ids) sim[(size_t)e2] += 1.0;
            double max_ev = -1, min_surv = 1e300;
            for (int x = 0; x < NE; x++) {
                const double h = (double)T.heat_of(x);
                ok_heat &= h == h && std::fabs(h - sim[(size_t)x]) <= 1e-3 * std::max(1.0, sim[(size_t)x]);
                if (before[(size_t)x] != Tiers::RAM) continue;
                const bool in_step = std::find(ids.begin(), ids.end(), x) != ids.end();
                // the counters as the eviction saw them: decayed by this step (an fp32 counter that decayed below
                // ~1e-38 is exactly 0, and the model then has no order to check either)
                const double hd = sim0[(size_t)x] * decay;
                if (T.tier_of(x) == Tiers::SSD) max_ev = std::max(max_ev, hd);
                else if (!in_step) min_surv = std::min(min_surv, hd);
            }
            if (max_ev > 1e-30 && min_surv < 1e300) ok_ev &= max_ev <= min_surv * (1 + 1e-3);
        }
        report(strf("X5: decayed counter with half-life %.4g tokens (renormalisation path)", hl).c_str(), ok_heat && ok_ev && worst <= 1e-4,
               strf("(150 steps, max rel err %.2e)%s%s", worst, ok_heat ? "" : " [heat != model]", ok_ev ? "" : " [eviction order]"));
    }
}

// ---------------------------------------------------------------------------------------------- X6: usage file of another checkpoint
// Needs a checkpoint small enough to copy: the copy has the same file sizes, tensor names and offsets but other
// expert weights (a different seed / fine-tune of the same architecture). Its usage statistics are meaningless here.
static void x_foreign_usage(Adv& A, const std::string& tmp_dir) {
    const ModelConfig& c = A.R.c;
    const Checkpoint& ck = A.R.ck;
    const int K = c.top_k, NE = c.n_experts;
    const size_t rec = A.R.rec, stride = (rec + 63) & ~(size_t)63;
    u64 total = 0;
    for (int s = 0; s < ck.n_shards(); s++) total += ck.shard_size(s);
    if (total > ((u64)64 << 20)) {
        printf("X6: usage file of a same-layout checkpoint with other weights: NOT RUN on this checkpoint (%.1f GB is too large to copy); run t_tier --ckpt <tiny checkpoint>\n",
               (double)total / 1073741824.0);
        return;
    }
    auto base = [](const std::string& p) { const size_t k = p.find_last_of("/\\"); return k == std::string::npos ? p : p.substr(k + 1); };
    CreateDirectoryW(widen(tmp_dir).c_str(), nullptr);
    std::vector<std::string> copied;
    auto copy = [&](const std::string& src) {
        const std::string dst = tmp_dir + "/" + base(src);
        if (CopyFileW(widen(src).c_str(), widen(dst).c_str(), FALSE)) { copied.push_back(dst); return true; }
        return false;
    };
    for (int s = 0; s < ck.n_shards(); s++) if (!copy(ck.shard_path(s))) die("adv: cannot copy %s (error %lu)", ck.shard_path(s).c_str(), GetLastError());
    if (!copy(ck.dir() + "/params.json")) die("adv: cannot copy params.json");
    copy(ck.dir() + "/consolidated.safetensors.index.json");
    // other weights: every code byte of every routed expert of the trunk is changed (scales stay valid)
    for (int g = 0; g < c.n_moe * NE; g++) {
        int sh; u64 off;
        A.R.where(g, &sh, &off);
        const std::string dst = tmp_dir + "/" + base(ck.shard_path(sh));
        HANDLE h = CreateFileW(widen(dst).c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) die("adv: cannot reopen %s", dst.c_str());
        std::vector<u8> b(A.R.part[0]);
        LARGE_INTEGER pos;
        pos.QuadPart = (LONGLONG)off;
        DWORD n = 0;
        SetFilePointerEx(h, pos, nullptr, FILE_BEGIN);
        if (!ReadFile(h, b.data(), (DWORD)b.size(), &n, nullptr) || n != b.size()) die("adv: copy read failed");
        for (auto& v : b) v ^= 0x35;
        SetFilePointerEx(h, pos, nullptr, FILE_BEGIN);
        if (!WriteFile(h, b.data(), (DWORD)b.size(), &n, nullptr) || n != b.size()) die("adv: copy write failed");
        CloseHandle(h);
    }
    const std::string usage = tmp_dir + "/usage.bin";
    DeleteFileW(widen(usage).c_str());
    TierOptions o;
    o.ram_bytes = (size_t)(K + 2) * stride;
    o.n_moe = std::min(2, c.n_moe);
    o.lock_memory = false;
    o.verbose = false;
    o.usage_path = usage;
    Rng g(99);
    {
        Tiers T(ck, nullptr, *A.H.cpu, o);
        for (int s = 0; s < 6; s++) A.step(T, s % o.n_moe, pick_distinct(g, NE, K), rand_weights(g, K), 0);
        T.save_usage();
    }
    bool same_ok, other_ok, same_layout = true;
    { Tiers T(ck, nullptr, *A.H.cpu, o); same_ok = T.usage_loaded(); }
    {
        Checkpoint ck2 = Checkpoint::open(tmp_dir);
        same_layout &= ck2.n_shards() == ck.n_shards();
        for (int s = 0; s < ck.n_shards() && same_layout; s++) same_layout &= ck2.shard_size(s) == ck.shard_size(s);
        Tiers T(ck2, nullptr, *A.H.cpu, o);
        for (int x = 0; x < T.n_managed() && same_layout; x++) same_layout &= T.loc_of(x).shard == A.H.loc(x).shard && T.loc_of(x).offset == A.H.loc(x).offset;
        other_ok = !T.usage_loaded();
        u64 sum = 0;
        for (int x = 0; x < T.n_managed(); x++) sum += T.total_of(x);
        other_ok &= sum == 0;
    }
    DeleteFileW(widen(usage).c_str());
    for (const std::string& f : copied) DeleteFileW(widen(f).c_str());
    RemoveDirectoryW(widen(tmp_dir).c_str());
    report("X6: usage file refused for a checkpoint with the same layout but other weights", same_ok && other_ok && same_layout,
           strf("(same checkpoint: %s; same-layout copy with other weights: %s)", same_ok ? "loaded" : "REFUSED", other_ok ? "refused" : "ACCEPTED"));
}

// ---------------------------------------------------------------------------------------------- X7: rebalance behind queued GPU work
// The engine queues experts_run and returns; end_token() -> rebalance() may then overwrite exactly the slots that the
// queued kernels still have to read. The queued kernels must see the old experts, later steps the new ones.
static void x_rebalance_queued(Adv& A) {
    if (!A.H.slab) { printf("X7: rebalance behind queued GPU kernels: NOT TESTED (no slab in this run)\n"); return; }
    const ModelConfig& c = A.R.c;
    const int K = c.top_k, NE = c.n_experts;
    const size_t stride = (A.R.rec + 63) & ~(size_t)63;
    const int NV = std::min(std::min(4, K), gpu::slab_slots(A.H.slab));
    TierOptions o;
    o.ram_bytes = (size_t)(K + 6) * stride;
    o.vram_slots = NV;
    o.n_moe = 1;
    o.lock_memory = false;
    o.verbose = false;
    Tiers T(A.H.ck, A.H.slab, *A.H.cpu, o);
    T.load_initial();
    Rng g(1234);
    const std::vector<int> ev = experts_in(T, 0, NE, Tiers::VRAM);
    std::vector<int> hot = experts_in(T, 0, NE, Tiers::RAM);
    hot.resize((size_t)NV);
    double worst = 0;
    for (int i = 0; i < 14; i++) worst = std::max(worst, A.step(T, 0, hot, rand_weights(g, NV), 0));     // clearly hotter than VRAM
    const std::vector<f32> w = rand_weights(g, NV);
    const f32* r = A.H.rs[1].data();
    T.begin(0, ev.data(), w.data(), NV, A.gs, A.gw);
    bool ok = (int)A.gs.size() == NV && !T.has_cpu_work();
    gpu::upload(A.H.r_dev, r, (size_t)A.R.L * sizeof(f32));
    int n = NV;
    const int queued = 400;
    for (int i = 0; i < queued; i++) gpu::experts_run(A.H.slab, A.H.r_dev, A.H.z_dev, 1, &n, A.gs.data(), A.gw.data(), c.act_clamp);
    Timer tm;
    const int mv = T.rebalance(NV);                      // no finish(): the step had no CPU work (engine pattern)
    const double ms_reb = tm.ms();
    A.zc.assign((size_t)A.R.L, 0.0f);
    A.zg.assign((size_t)A.R.L, 0.0f);
    gpu::download(A.zg.data(), A.H.z_dev, (size_t)A.R.L * sizeof(f32));
    const double e_queued = A.err_against(0, ev, w, 1);
    ok &= mv == NV;
    for (int e : ev) ok &= T.tier_of(e) == Tiers::RAM;
    for (int e : hot) ok &= T.tier_of(e) == Tiers::VRAM;
    const double e_new = A.step(T, 0, hot, rand_weights(g, NV), 2);
    ok &= A.n_gpu == NV;
    const double e_old = A.step(T, 0, ev, rand_weights(g, NV), 2);
    ok &= A.n_gpu == 0;
    report("X7: rebalance overwrites slots that queued GPU kernels still read", ok && worst <= 1e-4 && e_queued <= 1e-4 && e_new <= 1e-4 && e_old <= 1e-4 && tables_ok(T),
           strf("(%d kernels queued, %d swaps in %.1f ms; rel err queued step %.2e, promoted %.2e, displaced %.2e)", queued, mv, ms_reb, e_queued, e_new, e_old));
}

// ---------------------------------------------------------------------------------------------- X10: asynchronous promotions
// Tiers::promote_async prepares a promotion on an I/O thread during one call interval and queues
// download(victim) + upload(promoted) on the current stream at the next call. Checked against the independent reference:
//   a) behind 400 queued experts_run kernels that read exactly the victims' slots: the queued kernels see the OLD experts,
//      later steps the new ones; the victims are routed right after the issue, once before the copies completed (begin()
//      must wait for the copy and convert on the engine thread: Stats::promo_settled) and once after;
//   b) a random stress like X3 (sliding hot window, duplicates, VRAM-only steps) with promote_async(1..4) at every token end,
//      prefetch calls between begin() and finish(), a shrink_vram while promotions are outstanding, small arenas (the
//      busy bound: a step of top_k misses must always find its slots), demote ram and ssd; every step against the
//      reference, tables after every token, and at the end promote_drain() + an audit of every resident expert.
static void x_promote_queued(Adv& A, bool settle_before_copy) {
    if (!A.H.slab) { printf("X10a: promote_async behind queued GPU kernels: NOT TESTED (no slab in this run)\n"); return; }
    const ModelConfig& c = A.R.c;
    const int K = c.top_k, NE = c.n_experts;
    const size_t stride = (A.R.rec + 63) & ~(size_t)63;
    const int NV = std::min(std::min(4, K), gpu::slab_slots(A.H.slab));
    TierOptions o;
    o.ram_bytes = (size_t)(K + 6) * stride;
    o.vram_slots = NV;
    o.n_moe = 1;
    o.lock_memory = false;
    o.verbose = false;
    o.demote_keep = true;                                // the download path (the default drops the victim: X10b)
    Tiers T(A.H.ck, A.H.slab, *A.H.cpu, o);
    T.load_initial();
    Rng g(4321);
    const std::vector<int> ev = experts_in(T, 0, NE, Tiers::VRAM);
    std::vector<int> hot = experts_in(T, 0, NE, Tiers::RAM);
    hot.resize((size_t)NV);
    double worst = 0;
    for (int i = 0; i < 14; i++) worst = std::max(worst, A.step(T, 0, hot, rand_weights(g, NV), 0));     // clearly hotter than VRAM
    bool ok = T.promote_async(NV) == 0 && T.promote_outstanding() == NV;     // prepared, nothing issued yet
    for (int e : hot) ok &= T.tier_of(e) == Tiers::RAM;
    Sleep(30);                                                                // the preparations complete
    const std::vector<f32> w = rand_weights(g, NV);
    const f32* r = A.H.rs[1].data();
    T.begin(0, ev.data(), w.data(), NV, A.gs, A.gw);
    ok &= (int)A.gs.size() == NV && !T.has_cpu_work();
    gpu::upload(A.H.r_dev, r, (size_t)A.R.L * sizeof(f32));
    int n = NV;
    const int queued = 400;
    for (int i = 0; i < queued; i++) gpu::experts_run(A.H.slab, A.H.r_dev, A.H.z_dev, 1, &n, A.gs.data(), A.gw.data(), c.act_clamp);
    Timer tm;
    const int mv = T.promote_async(0);                   // no finish(): the step had no CPU work (engine pattern)
    const double ms_issue = tm.ms();
    ok &= mv == NV;
    for (int e : ev) ok &= T.tier_of(e) == Tiers::RAM;   // demoting: their RAM slots are held
    for (int e : hot) ok &= T.tier_of(e) == Tiers::VRAM;
    double e_old = 0, e_queued = 0;
    std::vector<f32> zq;
    if (settle_before_copy) {
        // route the victims NOW, while the 400 kernels and the copies behind them are still running
        e_old = A.step(T, 0, ev, rand_weights(g, NV), 2);
        ok &= A.n_gpu == 0;
        A.zc.assign((size_t)A.R.L, 0.0f);
        A.zg.assign((size_t)A.R.L, 0.0f);
        // z_dev was overwritten by no kernel since (the step was all CPU): it holds the queued kernels' result
        gpu::download(A.zg.data(), A.H.z_dev, (size_t)A.R.L * sizeof(f32));
        e_queued = A.err_against(0, ev, w, 1);
    } else {
        A.zc.assign((size_t)A.R.L, 0.0f);
        A.zg.assign((size_t)A.R.L, 0.0f);
        gpu::download(A.zg.data(), A.H.z_dev, (size_t)A.R.L * sizeof(f32));
        e_queued = A.err_against(0, ev, w, 1);
        T.promote_async(0);                              // next token end: the copies are complete, conversions posted
        Sleep(30);
        T.promote_async(0);                              // and collected: the victims are ordinary RAM residents
        ok &= T.promote_outstanding() == 0;
        e_old = A.step(T, 0, ev, rand_weights(g, NV), 2);
        ok &= A.n_gpu == 0;
    }
    const double e_new = A.step(T, 0, hot, rand_weights(g, NV), 2);
    ok &= A.n_gpu == NV;
    T.promote_drain();
    ok &= T.promote_outstanding() == 0;
    const Tiers::Stats st = T.stats();
    ok &= st.promotions == (u64)NV && st.demote_ram == (u64)NV && st.promo_prepared == (u64)NV;
    ok &= st.promo_settled == (settle_before_copy ? (u64)NV : 0);
    report(strf("X10a: promote_async behind queued GPU kernels (victims routed %s the copies completed)", settle_before_copy ? "before" : "after").c_str(),
           ok && worst <= 1e-4 && e_queued <= 1e-4 && e_new <= 1e-4 && e_old <= 1e-4 && tables_ok(T),
           strf("(%d kernels queued, %d promotions issued in %.3f ms; rel err queued step %.2e, promoted %.2e, displaced %.2e; settled %llu)", queued, mv,
                ms_issue, e_queued, e_new, e_old, (unsigned long long)st.promo_settled));
}

static void x_promote_stress(Adv& A, int extra, bool keep, int tokens, u64 seed, bool preload = true) {
    if (!A.H.slab) { printf("X10b: promote_async stress: NOT TESTED (no slab in this run)\n"); return; }
    const ModelConfig& c = A.R.c;
    const int K = c.top_k, NE = c.n_experts;
    const size_t stride = (A.R.rec + 63) & ~(size_t)63;
    const int n_ord = std::min(2, c.n_moe);
    const int NV = std::min(12, std::max(1, n_ord * NE / 8));
    TierOptions o;
    o.ram_bytes = (size_t)(K + extra) * stride;
    o.vram_slots = NV;
    o.n_moe = n_ord;
    o.lock_memory = false;
    o.verbose = false;
    o.half_life_tokens = 4.0;
    o.promote_ratio = 1.2f;
    o.promote_margin = 0.5f;
    o.demote_keep = keep;
    o.promote_jobs = 6;
    Tiers T(A.H.ck, A.H.slab, *A.H.cpu, o);
    if (preload) T.load_initial();
    const int N = T.n_managed();
    Rng g(seed);
    bool ok_step = true, ok_tab = true, ok_prom = true, ok_res = true;
    double worst = 0;
    u64 issued = 0, steps = 0, shrinks = 0;
    int nv_now = NV;
    const int W = std::min(NE, K + 6);
    for (int t = 0; t < tokens; t++) {
        for (int ord = 0; ord < n_ord; ord++) {
            const int start = (t / 6 * 5 + 41 * ord) % NE;
            std::vector<int> ids;
            if (t % 7 == 5) {                                                                // VRAM residents only
                std::vector<int> ev = experts_in(T, ord, NE, Tiers::VRAM);
                for (int i = 0; i < K && i < (int)ev.size(); i++) ids.push_back(ev[(size_t)((i * 3 + t) % (int)ev.size())]);
            }
            if (ids.empty()) {
                while ((int)ids.size() < K) {
                    const int e = g.uni() < 0.8 ? (start + g.below(W)) % NE : g.below(NE);
                    if (std::find(ids.begin(), ids.end(), e) == ids.end()) ids.push_back(e);
                }
                if (t % 9 == 4) { ids[1] = ids[0]; ids[(size_t)K - 1] = ids[(size_t)K - 2]; }      // duplicates
            }
            if (g.below(3) == 0) {                                                           // a prediction for the next ordinal
                std::vector<int> pr;
                for (int i = 0; i < 6; i++) pr.push_back((start + g.below(2 * W)) % NE);
                const int to = (ord + 1) % n_ord;
                T.prefetch(to, pr.data(), (int)pr.size());
            }
            const double e = A.step(T, ord, ids, rand_weights(g, (int)ids.size()), g.below(3));
            worst = std::max(worst, e);
            ok_step &= e <= 1e-4 && !T.has_cpu_work();
            for (int e2 : ids) ok_res &= T.tier_of(ord * NE + e2) != Tiers::SSD;             // every routed expert is resident after its step
            steps++;
        }
        // end of token: the engine's provider pattern
        std::vector<u8> before((size_t)N);
        for (int x = 0; x < N; x++) before[(size_t)x] = (u8)T.tier_of(x);
        const int mv = T.promote_async(1 + g.below(4));
        issued += (u64)mv;
        int now_v = 0, newly = 0;
        for (int x = 0; x < N; x++) {
            const Tiers::Tier tt = T.tier_of(x);
            now_v += tt == Tiers::VRAM;
            if (tt == Tiers::VRAM && before[(size_t)x] != Tiers::VRAM) { newly++; ok_prom &= before[(size_t)x] == Tiers::RAM; }   // only RAM experts are promoted
            if (before[(size_t)x] == Tiers::RAM && tt == Tiers::SSD) ok_prom &= false;   // promote_async never drops a RAM expert
            if (before[(size_t)x] == Tiers::VRAM && tt != Tiers::VRAM) ok_prom &= keep ? tt == Tiers::RAM : tt == Tiers::SSD;
        }
        ok_prom &= newly == mv && now_v <= nv_now;
        ok_tab &= tables_ok(T);
        if (preload && t == tokens / 2 && nv_now > 2) {                                      // hand-over with promotions outstanding (needs load_initial)
            nv_now = nv_now / 2;
            T.shrink_vram(nv_now);
            shrinks++;
            int maxs = -1;
            for (int x = 0; x < N; x++) if (T.tier_of(x) == Tiers::VRAM) maxs = std::max(maxs, T.slot_of(x));
            ok_tab &= maxs < nv_now && tables_ok(T);
        }
    }
    T.promote_drain();
    ok_tab &= T.promote_outstanding() == 0 && tables_ok(T);
    // audit: every resident expert alone (VRAM residents through the GPU kernel)
    for (int x = 0; x < N; x++) {
        const Tiers::Tier tt = T.tier_of(x);
        if (tt == Tiers::SSD) continue;
        const double e = A.step(T, x / NE, std::vector<int>(1, x % NE), std::vector<f32>(1, 1.0f), 0);
        worst = std::max(worst, e);
        ok_step &= e <= 1e-4 && A.n_gpu == (tt == Tiers::VRAM ? 1 : 0);
    }
    const Tiers::Stats st = T.stats();
    const bool counted = st.promotions == issued && issued > 0 && (keep ? st.demote_ssd == 0 : st.demote_ram == 0) && (preload || st.promo_free > 0);
    report(strf("X10b: promote_async stress (%s, arena top_k + %d, demote %s, %d tokens)", preload ? "after load_initial" : "empty tiers", extra, keep ? "ram" : "ssd", tokens).c_str(),
           ok_step && ok_tab && ok_prom && ok_res && counted && worst <= 1e-4,
           strf("(%llu steps, max rel err %.2e; %llu prepared, %llu issued (%llu free slots), %llu cancelled, %llu late, victims %llu RAM / %llu SSD, %llu settled; "
                "%llu misses, %llu evictions, %llu shrink)%s%s%s%s%s",
                (unsigned long long)steps, worst, (unsigned long long)st.promo_prepared, (unsigned long long)st.promotions, (unsigned long long)st.promo_free,
                (unsigned long long)st.promo_cancelled, (unsigned long long)st.promo_late, (unsigned long long)st.demote_ram, (unsigned long long)st.demote_ssd,
                (unsigned long long)st.promo_settled, (unsigned long long)st.misses, (unsigned long long)st.evictions, (unsigned long long)shrinks,
                ok_step ? "" : " [step]", ok_tab ? "" : " [tables]", ok_prom ? "" : " [promotion]", ok_res ? "" : " [resident]", counted ? "" : " [counters]"));
}

// ---------------------------------------------------------------------------------------------- X11: promotions, GPU never drained
// X10b synchronises with the GPU after every step (it downloads z), so its promotions are always issued
// on an idle GPU; X10a covers one burst, with the victims kept. Here the engine's worst case for the ordering rule: for
// `tokens` tokens NOTHING synchronises. Every step's kernel writes its z into its own device buffer and is queued behind
// `filler` more launches that read the same slots; the GPU steps route the COLDEST VRAM residents (the next victims), the
// CPU steps a sliding hot window (the next promoted experts, then routed in VRAM as soon as the tables say so);
// promote_async(1..4) after every token, issued while the kernels of this and of earlier tokens are still queued
// (counted with an event). Only at the end is everything downloaded and every step compared with the independent
// reference: a queued kernel that read a slot after its overwrite, a later kernel that read it before, or a page-locked
// buffer refilled before its copy ran, shows as a wrong step or a wrong resident in the final audit. Both victim policies.
// Last, the destructor is run with promotions prepared and issued behind 300 queued kernels (it must drain, not hang).
static void x_promote_deferred(Adv& A, bool keep, u64 seed) {
    if (!A.H.slab) { printf("X11: promote_async with the GPU never drained: NOT TESTED (no slab in this run)\n"); return; }
    const ModelConfig& c = A.R.c;
    const int K = c.top_k, NE = c.n_experts, L = A.R.L;
    const size_t stride = (A.R.rec + 63) & ~(size_t)63;
    const int NV = std::min(8, gpu::slab_slots(A.H.slab));
    const int tokens = 40, filler = 24, ri = 1;
    const f32* r = A.H.rs[(size_t)ri].data();
    struct Rec { std::vector<int> ids; std::vector<f32> w, zc; int n_gpu; };
    std::vector<Rec> recs;
    const gpu::dptr zbuf = gpu::alloc((size_t)(2 * tokens) * (size_t)L * sizeof(f32));
    gpu::fill8(zbuf, 0, (size_t)(2 * tokens) * (size_t)L * sizeof(f32));
    gpu::upload(A.H.r_dev, r, (size_t)L * sizeof(f32));
    gpu::Event ev = gpu::event_create(false, false);
    bool ok = true, ok_tab = true;
    u64 issued = 0, issued_busy = 0, kernels = 0;
    double worst = 0;
    Tiers::Stats st;
    {
        TierOptions o;
        o.ram_bytes = (size_t)(K + 12) * stride;
        o.vram_slots = NV;
        o.n_moe = 1;
        o.lock_memory = false;
        o.verbose = false;
        o.half_life_tokens = 8.0;
        o.promote_ratio = 1.2f;
        o.promote_margin = 0.3f;
        o.demote_keep = keep;
        o.promote_jobs = 6;
        Tiers T(A.H.ck, A.H.slab, *A.H.cpu, o);
        T.load_initial();
        Rng g(seed);
        auto queued_step = [&](const std::vector<int>& ids) {
            Rec q;
            q.ids = ids;
            q.w = rand_weights(g, (int)ids.size());
            q.zc.assign((size_t)L, 0.0f);
            T.begin(0, q.ids.data(), q.w.data(), (int)q.ids.size(), A.gs, A.gw);
            q.n_gpu = (int)A.gs.size();
            if (q.n_gpu > 0) {
                int n = q.n_gpu;
                for (int i = 0; i < filler; i++) gpu::experts_run(A.H.slab, A.H.r_dev, A.H.z_dev, 1, &n, A.gs.data(), A.gw.data(), c.act_clamp);
                gpu::experts_run(A.H.slab, A.H.r_dev, zbuf + recs.size() * (size_t)L * sizeof(f32), 1, &n, A.gs.data(), A.gw.data(), c.act_clamp);
                kernels += (u64)filler + 1;
            }
            if (T.has_cpu_work() || q.n_gpu == 0) T.finish(r, q.zc.data());
            recs.push_back(std::move(q));
        };
        const int W = std::min(NE, K + 4);
        for (int t = 0; t < tokens; t++) {
            // CPU side: K of a sliding window of K + 4 experts (they get hot; promoted ones are then routed in VRAM)
            std::vector<int> ids;
            const int start = (t / 5 * 4 + 17) % NE;
            while ((int)ids.size() < K) {
                const int e = (start + g.below(W)) % NE;
                if (std::find(ids.begin(), ids.end(), e) == ids.end()) ids.push_back(e);
            }
            queued_step(ids);
            // GPU side: the two coldest VRAM residents (the next victims) and a random one
            std::vector<int> ev_ids = experts_in(T, 0, NE, Tiers::VRAM);
            std::sort(ev_ids.begin(), ev_ids.end(), [&](int a, int b) { return T.heat_of(a) < T.heat_of(b); });
            ids.clear();
            for (int i = 0; i < 2 && i < (int)ev_ids.size(); i++) ids.push_back(ev_ids[(size_t)i]);
            if (ev_ids.size() > 2) ids.push_back(ev_ids[(size_t)(2 + g.below((int)ev_ids.size() - 2))]);
            if (!ids.empty()) queued_step(ids);
            gpu::record(ev);                                 // everything queued so far
            const int mv = T.promote_async(1 + g.below(4));  // no synchronisation anywhere in this loop
            issued += (u64)mv;
            if (mv > 0 && !gpu::event_done(ev)) issued_busy += (u64)mv;
            ok_tab &= tables_ok(T);
        }
        // now, and only now, the GPU is drained: every step against the reference
        std::vector<f32> zall((size_t)(2 * tokens) * (size_t)L, 0.0f);
        gpu::download(zall.data(), zbuf, zall.size() * sizeof(f32));
        for (size_t i = 0; i < recs.size(); i++) {
            const Rec& q = recs[i];
            A.zc = q.zc;
            A.zg.assign((size_t)L, 0.0f);
            if (q.n_gpu > 0) A.zg.assign(zall.begin() + (std::ptrdiff_t)(i * (size_t)L), zall.begin() + (std::ptrdiff_t)((i + 1) * (size_t)L));
            const double e = A.err_against(0, q.ids, q.w, ri);
            worst = std::max(worst, e);
            ok &= e <= 1e-4;
        }
        T.promote_drain();
        ok_tab &= T.promote_outstanding() == 0 && tables_ok(T);
        st = T.stats();
        for (int x = 0; x < T.n_managed(); x++) {             // audit: every resident alone
            const Tiers::Tier tt = T.tier_of(x);
            if (tt == Tiers::SSD) continue;
            const double e = A.step(T, 0, std::vector<int>(1, x), std::vector<f32>(1, 1.0f), ri);
            worst = std::max(worst, e);
            ok &= e <= 1e-4 && A.n_gpu == (tt == Tiers::VRAM ? 1 : 0);
        }
        // destructor with promotions prepared AND issued behind queued kernels
        std::vector<int> hot = experts_in(T, 0, NE, Tiers::RAM);
        hot.resize(std::min(hot.size(), (size_t)4));
        for (int i = 0; i < 12 && !hot.empty(); i++) A.step(T, 0, hot, rand_weights(g, (int)hot.size()), ri);
        T.promote_async(4);
        Sleep(20);
        const std::vector<int> ev_ids = experts_in(T, 0, NE, Tiers::VRAM);
        const std::vector<f32> w = rand_weights(g, (int)ev_ids.size());
        T.begin(0, ev_ids.data(), w.data(), (int)ev_ids.size(), A.gs, A.gw);
        int n = (int)A.gs.size();
        ok &= n == (int)ev_ids.size() && !T.has_cpu_work();
        for (int i = 0; i < 300 && n > 0; i++) gpu::experts_run(A.H.slab, A.H.r_dev, A.H.z_dev, 1, &n, A.gs.data(), A.gw.data(), c.act_clamp);
        const int mv = T.promote_async(4);                    // issues behind the 300 kernels, prepares more
        ok &= mv > 0 && T.promote_outstanding() > 0;
    }                                                         // ~Tiers
    gpu::sync();
    gpu::event_destroy(ev);
    gpu::release(zbuf);
    const bool counted = st.promotions == issued && issued >= 12 && issued_busy > 0 && (keep ? st.demote_ssd == 0 && st.demote_ram > 0 : st.demote_ram == 0 && st.demote_ssd > 0);
    report(strf("X11: promote_async, %d tokens without any GPU synchronisation (demote %s)", tokens, keep ? "ram" : "ssd").c_str(),
           ok && ok_tab && counted && worst <= 1e-4,
           strf("(%zu steps, %llu kernels queued, max rel err %.2e; %llu prepared, %llu issued, of which %llu while earlier kernels were unfinished; %llu cancelled, "
                "%llu late, victims %llu RAM / %llu SSD, %llu settled; destructor drained)%s%s%s",
                recs.size(), (unsigned long long)kernels, worst, (unsigned long long)st.promo_prepared, (unsigned long long)issued, (unsigned long long)issued_busy,
                (unsigned long long)st.promo_cancelled, (unsigned long long)st.promo_late, (unsigned long long)st.demote_ram, (unsigned long long)st.demote_ssd,
                (unsigned long long)st.promo_settled, ok ? "" : " [step]", ok_tab ? "" : " [tables]", counted ? "" : " [counters]"));
}

// ---------------------------------------------------------------------------------------------- X12: nothing on the SSD
// With VRAM slots + RAM records >= experts no expert ever has to live on the SSD, and the synchronous
// rebalance() never put one there (it swaps). The default asynchronous policy drops the victim to the SSD: in this
// configuration that CREATED misses (and `nc` has switched the lookahead off because nothing was on the SSD). The
// manager must keep the victim here whatever demote_keep says: zero misses, every step exact.
static void x_promote_all_resident(Adv& A) {
    if (!A.H.slab) { printf("X12: promote_async with every expert resident: NOT TESTED (no slab in this run)\n"); return; }
    const ModelConfig& c = A.R.c;
    const int K = c.top_k, NE = c.n_experts;
    const size_t stride = (A.R.rec + 63) & ~(size_t)63;
    const int NV = std::min(8, gpu::slab_slots(A.H.slab));
    TierOptions o;
    o.ram_bytes = (size_t)(NE - NV) * stride;            // exactly what is not in VRAM
    o.vram_slots = NV;
    o.n_moe = 1;
    o.lock_memory = false;
    o.verbose = false;
    o.half_life_tokens = 6.0;
    o.promote_ratio = 1.2f;
    o.promote_margin = 0.3f;
    o.demote_keep = false;                               // the default
    Tiers T(A.H.ck, A.H.slab, *A.H.cpu, o);
    T.load_initial();
    bool ok = T.n_ram_slots() + T.n_vram_slots() >= T.n_managed() && experts_in(T, 0, NE, Tiers::SSD).empty();
    Rng g(733);
    double worst = 0;
    u64 issued = 0;
    const int W = std::min(NE, K + 4), tokens = 60;
    for (int t = 0; t < tokens; t++) {
        std::vector<int> ids;
        const int start = (NV + t / 6 * 5) % NE;
        while ((int)ids.size() < K) {
            const int e = (start + g.below(W)) % NE;
            if (std::find(ids.begin(), ids.end(), e) == ids.end()) ids.push_back(e);
        }
        worst = std::max(worst, A.step(T, 0, ids, rand_weights(g, K), 1 + (t & 1)));
        issued += (u64)T.promote_async(1 + g.below(4));
        ok &= tables_ok(T);
    }
    T.promote_drain();
    const Tiers::Stats st = T.stats();
    ok &= tables_ok(T) && experts_in(T, 0, NE, Tiers::SSD).empty();
    const bool counted = st.misses == 0 && st.evictions == 0 && st.demote_ssd == 0 && issued >= 8 && st.promotions == issued && st.demote_ram + st.promo_free == issued;
    report("X12: promote_async with every expert resident keeps the victims (no SSD miss is created)", ok && counted && worst <= 1e-4,
           strf("(%d tokens, max rel err %.2e; %llu issued, victims %llu RAM / %llu SSD, %llu settled; %llu misses, %llu evictions)%s", tokens, worst,
                (unsigned long long)issued, (unsigned long long)st.demote_ram, (unsigned long long)st.demote_ssd, (unsigned long long)st.promo_settled,
                (unsigned long long)st.misses, (unsigned long long)st.evictions, counted ? "" : " [counters]"));
}

static void run_promote(Adv& A) {
    x_promote_queued(A, false);
    x_promote_queued(A, true);
    x_promote_deferred(A, false, 611);
    x_promote_deferred(A, true, 612);
    x_promote_all_resident(A);
    const int tokens = A.H.cpu->fast() ? 90 : 600;
    x_promote_stress(A, 2, true, tokens, 501);
    x_promote_stress(A, 6, true, tokens, 502);
    x_promote_stress(A, 16, true, tokens, 503);
    x_promote_stress(A, 6, false, tokens, 504);
    x_promote_stress(A, 6, true, tokens, 505, false);
}

// ---------------------------------------------------------------------------------------------- X8: prefetch under pressure
// (review of the routing lookahead.) Arena of top_k + extra records (extra = 0, 1, 3), three ordinals and a universe of
// 2 * top_k + 4 experts per ordinal, so that everything is evicted, prefetched, routed and evicted again all the time.
// Around every step, at random: storms of ALL n_experts ids of one or of every ordinal, the exact routing of the step
// offered right before begin() (after a random delay of 0..1.5 ms, so that the reads are met queued, in flight,
// converting and complete), noisy predictions with duplicates, predictions for the pending ordinal between begin()
// and finish(); steps with duplicated ids, k < top_k and k = 0.
// After every step: z against the independent reference; every routed id resident; the tables; every routed id
// counted exactly once and never read when it was resident; outstanding work bounded.
// Every few steps: the RECORD of every RAM resident, converted back, equals the checkpoint bytes read by the test — a
// speculative read that landed in a reassigned slot or a half-written record shows here even if nobody evaluates it.
static void spin_us(int us) {
    LARGE_INTEGER f, a, b;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&a);
    do { QueryPerformanceCounter(&b); } while ((b.QuadPart - a.QuadPart) * 1000000 / f.QuadPart < us);
}

static void x_prefetch_pressure(Adv& A, int extra, const TierOptions& tune, const char* what, int steps, u64 seed) {
    const ModelConfig& c = A.R.c;
    const int K = c.top_k, NE = c.n_experts;
    const size_t rec = A.R.rec, stride = (rec + 63) & ~(size_t)63;
    const int n_ord = std::min(3, c.n_moe);
    TierOptions o = tune;
    o.ram_bytes = (size_t)(K + extra) * stride;
    o.n_moe = n_ord;
    o.lock_memory = false;
    o.verbose = false;
    o.half_life_tokens = 4;
    Tiers T(A.H.ck, nullptr, *A.H.cpu, o);
    const int N = T.n_managed();
    const int W = std::min(NE, 2 * K + 4);
    static std::unordered_map<int, std::vector<u8>> canon;          // checkpoint bytes of the universe, read by the test
    for (int ord = 0; ord < n_ord; ord++)
        for (int e = 0; e < W; e++) {
            const int x = ord * NE + e;
            if (!canon.count(x)) { canon[x].resize(rec); A.R.read(x, canon[x].data()); }
        }
    Rng g(seed);
    bool ok = T.n_ram_slots() == K + extra;
    double worst = 0;
    u64 routed = 0, audited = 0, n_count = 0, n_res = 0, n_bound = 0, n_audit = 0;
    int max_out = 0;
    std::vector<u8> back(rec), tmp(rec);
    auto audit = [&] {
        bool good = true;
        for (int x = 0; x < N; x++) {
            if (T.tier_of(x) != Tiers::RAM) continue;
            A.H.cpu->from_record(T.ram_base() + (size_t)T.slot_of(x) * T.ram_stride(), back.data());
            const u8* want;
            auto it = canon.find(x);
            if (it != canon.end()) want = it->second.data();
            else { A.R.read(x, tmp.data()); want = tmp.data(); }
            good &= memcmp(back.data(), want, rec) == 0;
            audited++;
        }
        return good;
    };
    auto shuffle = [&](std::vector<int>& v) { for (size_t i = v.size(); i > 1; i--) std::swap(v[i - 1], v[(size_t)g.below((int)i)]); };
    auto draw = [&] {
        std::vector<int> ids;
        const int mode = g.below(12);
        if (mode == 0) return ids;                                                   // k = 0
        if (mode == 1) { ids.assign((size_t)K, g.below(W)); return ids; }            // top_k copies of one expert
        const int k = mode == 2 ? 1 + g.below(K) : K;
        while ((int)ids.size() < k) {
            const int e = g.below(W);
            if (std::find(ids.begin(), ids.end(), e) == ids.end()) ids.push_back(e);
        }
        if (mode == 3 && k >= 2) ids[(size_t)k - 1] = ids[0];
        if (mode == 4 && k >= 4) { ids[1] = ids[0]; ids[3] = ids[2]; }
        return ids;
    };
    auto storm = [&](int ord) {
        std::vector<int> all((size_t)NE);
        for (int e = 0; e < NE; e++) all[(size_t)e] = e;
        shuffle(all);
        T.prefetch(ord, all.data(), NE);
    };
    auto exact = [&](int ord, const std::vector<int>& ids) { if (!ids.empty()) T.prefetch(ord, ids.data(), (int)ids.size()); };
    auto noisy = [&](int ord, const std::vector<int>& truth) {
        std::vector<int> p;
        for (int e : truth) if (g.below(3) != 0) p.push_back(e);
        for (int i = g.below(6); i > 0; i--) p.push_back(g.below(W));
        if (!p.empty()) for (int i = g.below(4); i > 0; i--) p.push_back(p[(size_t)g.below((int)p.size())]);
        shuffle(p);
        if (!p.empty()) T.prefetch(ord, p.data(), (int)p.size());
    };
    int ord = 0;
    std::vector<int> ids = draw();
    for (int s = 0; s < steps; s++) {
        const int nord = g.below(4) == 0 ? ord : (ord + 1 + (g.below(5) == 0 ? 1 : 0)) % n_ord;
        const std::vector<int> nids = draw();
        const int k = (int)ids.size();
        const std::vector<f32> w = rand_weights(g, k);
        const int ri = s % 2;
        const f32* r = A.H.rs[(size_t)ri].data();
        switch (g.below(9)) {
            case 0: storm(g.below(n_ord)); break;
            case 1: exact(ord, ids); break;
            case 2: exact(ord, ids); T.prefetch_wait(); break;
            case 3: noisy(ord, ids); break;
            case 4: for (int q = 0; q < n_ord; q++) storm(q); break;
            case 5: exact(ord, ids); spin_us(g.below(1500)); break;
            default: break;
        }
        max_out = std::max(max_out, T.prefetch_outstanding());
        std::vector<int> ssd;                                           // distinct routed ids that are not resident now
        for (int e : ids)
            if (T.tier_of(ord * NE + e) == Tiers::SSD && std::find(ssd.begin(), ssd.end(), e) == ssd.end()) ssd.push_back(e);
        const bool nothing_out = T.prefetch_outstanding() == 0;
        const Tiers::Stats s0 = T.stats();
        A.zc.assign((size_t)A.R.L, 77.0f);
        A.zg.assign((size_t)A.R.L, 0.0f);
        T.begin(ord, ids.data(), w.data(), k, A.gs, A.gw);
        bool step_ok = A.gs.empty() && T.has_cpu_work() == (k > 0);
        switch (g.below(7)) {
            case 0: storm(g.below(n_ord)); break;
            case 1: exact(nord, nids); break;
            case 2: exact(ord, ids); noisy(nord, nids); break;
            case 3: noisy(nord, nids); break;
            default: break;
        }
        max_out = std::max(max_out, T.prefetch_outstanding());
        T.finish(r, A.zc.data());
        const Tiers::Stats s1 = T.stats();
        const u64 d_miss = s1.misses - s0.misses, d_infl = s1.pf_used_inflight - s0.pf_used_inflight, d_hit = s1.hits_ram - s0.hits_ram;
        // every routed id counted once; a resident is never read; with nothing outstanding every non-resident is a plain miss
        const bool count_ok = d_miss + d_infl + d_hit == (u64)k && s1.hits_vram == 0 && d_miss + d_infl <= (u64)ssd.size() &&
                              (!nothing_out || (d_miss == (u64)ssd.size() && d_infl == 0));
        bool res_ok = !T.has_cpu_work() && T.pending_cpu() == 0 && tables_ok(T);
        for (int e : ids) res_ok &= T.tier_of(ord * NE + e) == Tiers::RAM;
        const bool bound_ok = T.prefetch_outstanding() <= o.prefetch_queue + o.prefetch_inflight;
        n_count += !count_ok; n_res += !res_ok; n_bound += !bound_ok;
        const double e = A.err_against(ord, ids, w, ri);
        worst = std::max(worst, e);
        routed += (u64)k;
        step_ok &= count_ok && res_ok && bound_ok && e <= 1e-4;
        if (s % 7 == 3) {
            if (g.below(2)) T.prefetch_wait();
            const bool a_ok = audit();
            n_audit += !a_ok;
            step_ok &= a_ok;
        }
        if (!step_ok && ok)
            printf("X8 [%s, +%d] first failure at step %d (ordinal %d, k = %d): rel err %.2e; misses +%llu, in flight +%llu, RAM hits +%llu, %zu not resident before\n",
                   what, extra, s, ord, k, e, (unsigned long long)d_miss, (unsigned long long)d_infl, (unsigned long long)d_hit, ssd.size());
        ok &= step_ok;
        ord = nord;
        ids = nids;
    }
    T.prefetch_wait();
    const bool a_ok = audit();
    n_audit += !a_ok;
    ok &= a_ok && tables_ok(T) && T.prefetch_outstanding() == 0;
    const Tiers::Stats st = T.stats();
    const u64 used = st.pf_used_ready + st.pf_used_inflight + st.pf_used_later;
    ok &= st.hits_vram + st.hits_ram + st.misses + st.pf_used_inflight == routed;
    ok &= st.pf_queued == st.pf_reads + st.pf_cancelled + st.pf_late + st.pf_dropped;
    ok &= st.pf_reads >= used + st.pf_wasted && st.pf_reads - used - st.pf_wasted <= (u64)T.n_ram_slots();
    if (extra == 0) ok &= st.pf_reads == 0 && st.pf_used_inflight == 0;      // a step may need every slot: nothing may be read ahead
    else ok &= st.pf_reads > 0;
    ok &= max_out <= o.prefetch_queue + o.prefetch_inflight;
    report(strf("X8: prefetch under pressure, arena of top_k + %d (%s)", extra, what).c_str(), ok && worst <= 1e-4,
           strf("(%d steps, max rel err %.2e, %llu records audited; %llu misses; prefetch: %llu ids offered, %llu reads, used %llu ready + %llu in flight + %llu later, "
                "%llu late, %llu wasted; failures: %llu counters, %llu residency, %llu bounds, %llu audits)", steps, worst, (unsigned long long)audited,
                (unsigned long long)st.misses, (unsigned long long)st.pf_ids, (unsigned long long)st.pf_reads, (unsigned long long)st.pf_used_ready,
                (unsigned long long)st.pf_used_inflight, (unsigned long long)st.pf_used_later, (unsigned long long)st.pf_late, (unsigned long long)st.pf_wasted,
                (unsigned long long)n_count, (unsigned long long)n_res, (unsigned long long)n_bound, (unsigned long long)n_audit));
}

// ---------------------------------------------------------------------------------------------- X9: destruction with speculative work outstanding
static void x_prefetch_abandon(Adv& A) {
    const ModelConfig& c = A.R.c;
    const int K = c.top_k, NE = c.n_experts;
    const size_t stride = (A.R.rec + 63) & ~(size_t)63;
    const int n_ord = std::min(2, c.n_moe);
    Rng g(31337);
    Timer tm;
    int n = 0;
    for (int v = 0; v < 24; v++, n++) {
        TierOptions o;
        o.ram_bytes = (size_t)(K + 4) * stride;
        o.n_moe = n_ord;
        o.lock_memory = false;
        o.verbose = false;
        o.prefetch_inflight = 1 + v % 3;
        o.prefetch_yield = (v & 1) != 0;
        o.prefetch_offload = (v & 2) == 0;
        o.io_threads = 1 + (v % 4);
        Tiers* T = new Tiers(A.H.ck, nullptr, *A.H.cpu, o);
        const std::vector<int> a = ssd_experts(*T, 0, NE, g, K), b = ssd_experts(*T, n_ord - 1, NE, g, std::min(NE, 3 * K));
        T->prefetch(n_ord - 1, b.data(), (int)b.size());                 // queued + in flight
        if (v % 3 == 1) {                                                // a step that is never finished, with a prediction armed behind it
            std::vector<int> gs;
            std::vector<f32> gw;
            const std::vector<f32> w = rand_weights(g, K);
            T->begin(0, a.data(), w.data(), K, gs, gw);
            T->prefetch(n_ord - 1, b.data(), (int)b.size());
        }
        if (v % 3 == 2) spin_us(g.below(1200));                          // some reads complete, none is collected
        delete T;                                                        // must drain and return
    }
    report("X9: destructor with speculative reads queued, armed, in flight and complete", true, strf("(%d objects, %.0f ms)", n, tm.ms()));
}

static void run_prefetch(Adv& A) {
    int steps = A.H.cpu->fast() ? 160 : 600;
    if (const char* e = getenv("NC_X8_STEPS")) steps = std::max(1, atoi(e));          // longer stress runs: set NC_X8_STEPS
    TierOptions d;
    TierOptions wide = d;
    wide.prefetch_inflight = 8;
    wide.prefetch_queue = 256;
    TierOptions yield = d;
    yield.prefetch_yield = true;
    TierOptions bare = d;
    bare.prefetch_yield = true;
    bare.prefetch_offload = false;
    bare.prefetch_arm = false;
    bare.io_threads = 1;
    TierOptions many = d;
    many.prefetch_inflight = 3;
    many.io_threads = 8;
    many.miss_streaming = false;
    u64 seed = 9100;
    for (int extra : {0, 1, 3}) {
        x_prefetch_pressure(A, extra, d, "defaults", steps, seed++);
        x_prefetch_pressure(A, extra, wide, "8 in flight, queue of 256", steps, seed++);
        x_prefetch_pressure(A, extra, yield, "yield, armed start", steps, seed++);
        x_prefetch_pressure(A, extra, bare, "yield, no offload, no arming, 1 I/O thread", steps, seed++);
        x_prefetch_pressure(A, extra, many, "3 in flight, 8 I/O threads, cached stores", steps, seed++);
    }
    x_prefetch_abandon(A);
}

static void run_all(Harness& H, const std::string& tmp_dir, bool only_prefetch = false, bool only_promote = false) {
    printf("---- adversarial tests (review): independent reference, see the comment above namespace adv\n");
    Adv A(H);
    if (only_promote) {
        run_promote(A);
        printf("adversarial: %llu experts evaluated by the independent reference\n", (unsigned long long)A.R.evals);
        return;
    }
    if (only_prefetch) {
        run_prefetch(A);
        printf("adversarial: %llu experts evaluated by the independent reference\n", (unsigned long long)A.R.evals);
        return;
    }
    run_prefetch(A);
    x_identity(A);
    x_exact_arena(A, 1, false);
    x_exact_arena(A, 8, true);
    x_rebalance(A, false, 8.0, 1.5f, 3.0f, H.cpu->fast() ? 120 : 1500);
    x_rebalance(A, true, 2.0, 1.2f, 1.0f, H.cpu->fast() ? 120 : 1500);
    x_rebalance_queued(A);
    run_promote(A);
    x_abandon_decay(A);
    x_foreign_usage(A, tmp_dir);
    x_pinned(A);
    printf("adversarial: %llu experts evaluated by the independent reference\n", (unsigned long long)A.R.evals);
}

} // namespace adv

int main(int argc, char** argv) {
    bool use_gpu = true, do_perf = true, do_corr = true, do_scan = false, do_adv = true, do_pf = true, x8_only = false, vac_only = false, promo_only = false;
    bool c3_only = false, rows_only = false, die_child = false, xf_only = false, xf_given = false;
    std::string xf_arg;
    if (argc == 2 && !strcmp(argv[1], "--scan-only")) { test_scan(); return g_fails ? 1 : 0; }
    const char* env = getenv("NC_CKPT");
    std::string dir = env && *env ? env : "<NC_CKPT not set>";
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--no-gpu")) use_gpu = false;
        else if (!strcmp(argv[i], "--slab-rows")) g_slab_cols = false;
        else if (!strcmp(argv[i], "--no-perf")) do_perf = do_perf_in_A = false;
        else if (!strcmp(argv[i], "--perf-only")) do_corr = do_adv = false;
        else if (!strcmp(argv[i], "--no-adv")) do_adv = false;
        else if (!strcmp(argv[i], "--adv-only")) do_corr = do_perf = do_perf_in_A = do_pf = false;
        else if (!strcmp(argv[i], "--pf-only")) do_corr = do_perf = do_perf_in_A = do_adv = false;
        else if (!strcmp(argv[i], "--x8-only")) { do_corr = do_perf = do_perf_in_A = do_pf = false; x8_only = true; }
        else if (!strcmp(argv[i], "--scan-all")) { do_scan = true; do_corr = do_perf = do_adv = use_gpu = do_pf = false; }
        else if (!strcmp(argv[i], "--vac-only")) { vac_only = true; do_corr = do_perf = do_perf_in_A = do_adv = do_pf = false; }
        else if (!strcmp(argv[i], "--promo-only")) { promo_only = true; do_corr = do_perf = do_perf_in_A = do_pf = false; }
        else if (!strcmp(argv[i], "--c3-only")) { c3_only = true; do_corr = do_perf = do_perf_in_A = do_adv = do_pf = false; }
        else if (!strcmp(argv[i], "--rows-only")) { rows_only = true; do_corr = do_perf = do_perf_in_A = do_adv = do_pf = false; }
        else if (!strcmp(argv[i], "--lock-die-child")) die_child = true;      // the child of test D4
        else if (!strcmp(argv[i], "--xf-only")) { xf_only = true; do_corr = do_perf = do_perf_in_A = do_adv = do_pf = false; }
        else if (!strcmp(argv[i], "--xf") && i + 1 < argc) { xf_arg = argv[++i]; xf_given = true; }       // a file, or "off"
        else if (!strcmp(argv[i], "--xf-perf")) { xf_only = true; do_corr = do_adv = do_pf = do_perf_in_A = false; do_perf = true; }
        else if (!strcmp(argv[i], "--ckpt") && i + 1 < argc) dir = argv[++i];
        else die("unknown argument %s", argv[i]);
    }
    Checkpoint ck = Checkpoint::open(dir);
    const ModelConfig& c = ck.cfg;
    Harness H(ck);
    CpuExperts cpu(c);
    H.cpu = &cpu;
    if (die_child) return lock_die_child(ck, cpu);
    printf("checkpoint %s: %d MoE blocks x %d experts, top_k %d, latent %d, hidden %d, record %zu bytes; CPU path: %s (%d threads)\n", dir.c_str(), c.n_moe,
           c.n_experts, c.top_k, c.latent, c.exp_hidden, H.rec, cpu.fast() ? "AVX-512 kernel" : "generic", cpu.threads());

    Sizes S;
    S.n_ord = std::min(2, c.n_moe);
    const int N = S.n_ord * c.n_experts;
    if (cpu.fast()) {
        S.vramA = 200; S.ramA = 700; S.vramB = 30; S.ramB = 40;
        MEMORYSTATUSEX ms;
        ms.dwLength = sizeof ms;
        GlobalMemoryStatusEx(&ms);
        const double avail = (double)ms.ullAvailPhys / 1073741824.0;
        if (avail < 4.5) {
            S.ramA = 400;
            printf("WARNING: only %.1f GB of physical memory available: config A reduced to %d RAM records\n", avail, S.ramA);
        }
    } else {
        S.vramA = std::max(1, N / 5); S.ramA = std::max(c.top_k, N / 2); S.vramB = 3; S.ramB = c.top_k + 2;
    }
    if (use_gpu) {
        gpu::init();
        H.slab = gpu::slab_create(c, S.vramA);
        H.r_dev = gpu::alloc((size_t)c.latent * sizeof(f32));
        H.z_dev = gpu::alloc((size_t)c.latent * sizeof(f32));
        printf("GPU: %s, slab of %d slots (%.2f GB)\n", gpu::device_name(), S.vramA, (double)S.vramA * (double)H.rec / 1073741824.0);
    } else if (!do_scan) printf("NOTE: --no-gpu: the VRAM tier and rebalance are NOT tested in this run\n");

    // the expert file of this checkpoint: --xf PATH | off; default: a scratch file written by expfile::write_full for
    // a small checkpoint (build\s1\), the project's data\experts.ncx (read-only) for the real one when it exists
    {
        s1::g_dir = exe_dir() + "\\s1";
        CreateDirectoryW(widen(s1::g_dir).c_str(), nullptr);
        const u64 nrec = (u64)(c.n_moe + (c.has_mtp ? 1 : 0)) * (u64)c.n_experts;
        const u64 bytes = nrec * (u64)((H.rec + 4095) & ~(size_t)4095);
        if (xf_given) s1::g_xf = xf_arg == "off" ? "" : xf_arg;
        else if (bytes <= ((u64)256 << 20)) {
            s1::g_xf = s1::g_dir + "\\s1_t_tier_scratch.ncx";
            std::string why;
            Timer t;
            if (!expfile::write_full(ck, cpu, s1::g_xf, &why)) die("S1: expfile::write_full: %s", why.c_str());
            s1::g_scratch = true;
            printf("S1: scratch expert file %s written (%llu records, %.1f ms)\n", s1::g_xf.c_str(), (unsigned long long)nrec, t.ms());
        } else {
            const std::string d = exe_dir();
            const std::string p = d.substr(0, d.find_last_of("/\\")) + "\\data\\experts.ncx";
            if (GetFileAttributesW(widen(p).c_str()) != INVALID_FILE_ATTRIBUTES) s1::g_xf = p;
        }
    }
    const std::string usage = exe_dir() + "/t_tier_usage.bin";
    if (do_corr || rows_only) test_scan();
    if (do_corr) {
        test_reference(H);
        std::vector<u64> totals = test_all_tiers(H, S, usage);
        test_usage_and_churn(H, S, usage, totals);
        test_min_arena(H);
        test_interleave(H, S);
        test_lock_failure(H);
        test_lock_shrink(H);
        test_commit_limit(H);
        test_lock_quota(H);
        test_lock_die(dir);
        if (use_gpu) test_ranked(H, S);
        test_usage_v2(H, exe_dir() + "/c3_t_tier_usage_v2.bin");
        test_conv_counts(H, exe_dir() + "/c3_rev_t_tier_usage_u2.bin");
        if (use_gpu) test_grow(H);
        if (use_gpu) test_fill_storm(H);
        if (use_gpu) { for (int B : {1, 2, 4}) test_rows_refill(H, B); test_refill_plan(H); test_read_back(H); test_gate_wait(H); test_topics(H); }
        test_provider(H, S, true);
        test_provider(H, S, false);
        test_provider(H, S, true, true);
        if (use_gpu) test_vacate_held(H);
        test_vacate(H);
        test_retain(H);
        test_set_heat(H);
        for (u64 sd : {11ull, 12ull, 13ull}) test_vacate_storm(H, sd);
        s1::test_expfile(H);
        DeleteFileW(widen(usage).c_str());
        printf("reference: %llu experts read and evaluated by the scalar reference\n", (unsigned long long)H.ref_reads);
    }
    if (rows_only && use_gpu) { for (int B : {1, 2, 4}) test_rows_refill(H, B); test_refill_plan(H); test_read_back(H); test_gate_wait(H); test_topics(H); }
    if (vac_only) { test_vacate_held(H); test_vacate(H); test_retain(H); test_set_heat(H); for (u64 sd : {11ull, 12ull, 13ull}) test_vacate_storm(H, sd); }
    if (c3_only) {
        test_lock_shrink(H);
        test_commit_limit(H);
        test_lock_quota(H);
        test_lock_die(dir);
        if (use_gpu) test_ranked(H, S);
        test_usage_v2(H, exe_dir() + "/c3_t_tier_usage_v2.bin");
        test_conv_counts(H, exe_dir() + "/c3_rev_t_tier_usage_u2.bin");
        if (use_gpu) test_grow(H);
        if (use_gpu) test_fill_storm(H);
        if (use_gpu) { for (int B : {1, 2, 4}) test_rows_refill(H, B); test_refill_plan(H); test_read_back(H); test_gate_wait(H); test_topics(H); }
    }
    if (xf_only && !do_perf) s1::test_expfile(H);
    if (do_pf) {
        test_prefetch(H, S);
        printf("reference: %llu experts read and evaluated by the scalar reference so far\n", (unsigned long long)H.ref_reads);
    }
    if (do_adv) adv::run_all(H, exe_dir() + "/t_tier_ckx", x8_only, promo_only);
    if (do_scan) scan_all(H);
    if (do_perf) {
        if (cpu.fast()) { if (!xf_only) perf(H); s1::perf_expfile(H); }
        else printf("performance part skipped (not the Nano fast path)\n");
    }
    if (s1::g_scratch) DeleteFileW(widen(s1::g_xf).c_str());
    if (H.slab) {
        gpu::sync();
        gpu::slab_free(H.slab);
    }
    {
        struct { DWORD cb, faults; SIZE_T peak_ws, ws, qpp, qp, qnpp, qnp, pagefile, peak_pagefile; } pm;
        memset(&pm, 0, sizeof pm);
        pm.cb = sizeof pm;
        if (adv::K32GetProcessMemoryInfo(GetCurrentProcess(), &pm, sizeof pm))
            printf("process memory: peak working set %.2f GB, peak commit %.2f GB\n", (double)pm.peak_ws / 1073741824.0, (double)pm.peak_pagefile / 1073741824.0);
    }
    printf(g_fails ? "ALL: FAIL (%d)\n" : "ALL: PASS\n", g_fails);
    return g_fails ? 1 : 0;
}
