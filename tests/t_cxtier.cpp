// t_cxtier — the tier manager with COMPACT records in its RAM arena (src/tier/tier.h "COMPACT ARENA"), on the real
// checkpoint and the real expert files (both opened read-only; mutated copies are SPARSE copies of their heads in the
// scratch directory given on the command line).
//
//   t_cxtier.exe <scratch dir> [--part all|seq|sizes|fail|open|misc|perf]
//
// The reference of every row is canon::eval_canonical of the expert's checkpoint bytes, read by the test itself through
// its own unbuffered handles (expert_locs); the reference of every compact arena slot is the record read by the test
// from the compact file through its own handle. Environment: NC_CKPT (the checkpoint), NC_ROOT (data\experts.ncx,
// data\experts2.ncx). Uses the GPU (a slab of 32 slots): run it under the GPU lock. Prints "ALL: PASS" when every check
// passed.
#define NOMINMAX
#include <windows.h>
#include <winioctl.h>

#include <algorithm>
#include <memory>
#include <thread>
#include <unordered_map>

#include "../src/cpu/canon.h"
#include "../src/cpu/compact.h"
#include "../src/expfile/expfile.h"
#include "../src/expfile/expfile2.h"
#include "../src/tier/tier.h"

using namespace nc;

static int g_fails = 0, g_passes = 0;
static void report(const char* name, bool ok, const std::string& detail = "") {
    printf("%-96s %s %s\n", name, ok ? "PASS" : "FAIL", detail.c_str());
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
    f32 normal() {
        double u1 = uni(), u2 = uni();
        if (u1 < 1e-300) u1 = 1e-300;
        return (f32)(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
    }
};

static std::wstring widen(const std::string& s) {
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
    std::wstring w((size_t)n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), w.data(), n);
    return w;
}
static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0 : v[v.size() / 2]; }

// ------------------------------------------------------------------------------------------------ harness
struct H_ {
    Checkpoint ck;
    ModelConfig cfg;
    size_t rec = 0;
    CpuExperts* cpu = nullptr;
    std::vector<std::vector<ExpertLoc>> locs;
    std::vector<HANDLE> shard;               // the test's own unbuffered handles
    HANDLE f2 = INVALID_HANDLE_VALUE;        // the compact file, the test's own unbuffered handle
    expfile2::Header h2{};
    std::vector<expfile2::Entry> t2;
    u8* buf = nullptr;
    std::vector<std::vector<f32>> rs;
    std::unordered_map<u64, std::vector<f32>> memo;
    std::string xf1, xf2, dir;
    explicit H_(const Checkpoint& c) : ck(c), cfg(c.cfg), rec(expert_bytes(c.cfg)) {
        for (int s = 0; s < ck.n_shards(); s++) {
            HANDLE h = CreateFileW(widen(ck.shard_path(s)).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, nullptr);
            if (h == INVALID_HANDLE_VALUE) die("test: cannot open %s", ck.shard_path(s).c_str());
            shard.push_back(h);
        }
        buf = (u8*)VirtualAlloc(nullptr, rec + 8192, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        Rng g(555);
        for (int i = 0; i < 3; i++) {
            std::vector<f32> r((size_t)cfg.latent);
            const f32 sigma = i == 0 ? 1.0f : i == 1 ? 0.3f : 2.0f;
            for (auto& v : r) v = g.normal() * sigma;
            rs.push_back(r);
        }
    }
    void open_f2() {
        f2 = CreateFileW(widen(xf2).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, nullptr);
        if (f2 == INVALID_HANDLE_VALUE) die("test: cannot open %s", xf2.c_str());
        u8* p = (u8*)VirtualAlloc(nullptr, 1 << 20, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        u32 got = 0;
        if (!expfile::read_at(f2, 0, p, 1 << 20, &got) || got != (1u << 20)) die("test: cannot read the head of %s", xf2.c_str());
        memcpy(&h2, p, sizeof h2);
        t2.resize((size_t)h2.n_records);
        memcpy(t2.data(), p + h2.table_offset, t2.size() * sizeof(expfile2::Entry));
        VirtualFree(p, 0, MEM_RELEASE);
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
        u32 got = 0;
        if (!expfile::read_at(shard[(size_t)l.shard], a0, buf, (u32)(a1 - a0), &got) || got < (l.offset - a0) + rec) die("test: read of expert %d failed", g);
        memcpy(dst, buf + (l.offset - a0), rec);
    }
    // the compact record of expert g, read by the test from the compact file
    std::vector<u8> read_compact(int g) {
        const expfile2::Entry& e = t2[(size_t)g];
        const u32 n = (u32)expfile2::round_sector(e.length);
        u8* p = (u8*)VirtualAlloc(nullptr, n, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        u32 got = 0;
        if (!expfile::read_at(f2, e.offset, p, n, &got) || got != n) die("test: read of compact record %d failed", g);
        std::vector<u8> v(p, p + e.length);
        VirtualFree(p, 0, MEM_RELEASE);
        return v;
    }
    const std::vector<f32>& canon_row(int g, int ri) {
        const u64 key = (u64)g * 16 + (u64)ri;
        auto it = memo.find(key);
        if (it != memo.end()) return it->second;
        std::vector<u8> can(rec);
        read_canonical(g, can.data());
        std::vector<f32> y((size_t)cfg.latent);
        canon::eval_canonical(can.data(), cfg.latent, cfg.exp_hidden, cfg.act_clamp, rs[(size_t)ri].data(), y.data());
        return memo[key] = std::move(y);
    }
};
static H_* G = nullptr;

static bool tables_ok(const Tiers& T) {
    std::vector<char> ru((size_t)T.n_ram_slots(), 0), vu((size_t)std::max(1, T.n_vram_slots()), 0);
    bool ok = true;
    for (int g = 0; g < T.n_managed(); g++) {
        const Tiers::Tier t = T.tier_of(g);
        const int s = T.slot_of(g);
        if (t == Tiers::SSD) ok &= s == -1;
        else if (t == Tiers::RAM) { ok &= s >= 0 && s < T.n_ram_slots() && !ru[(size_t)s]; if (ok) ru[(size_t)s] = 1; }
        else { ok &= s >= 0 && s < T.n_vram_slots() && !vu[(size_t)s]; if (ok) vu[(size_t)s] = 1; }
    }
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

// ------------------------------------------------------------------------------------------------ one sequence
struct SeqOut {
    std::vector<f32> rows;
    int rows_n = 0, bad_ref = 0, gpu_rows = 0;
    int ram_checked = 0, ram_bad = 0, vram_checked = 0, vram_bad = 0, vram_expanded = 0;
    int n_ram = 0;
    size_t stride = 0;
    bool tables = true, compact = false, x2_end = false, x1_end = false;
    bool sizes = false;                      // slots of several sizes: compared through ram_canonical
    Tiers::Stats st;
    std::string status;
};
struct SeqCfg {
    size_t arena_bytes = 40 * 3342336ull;    // the same BYTES for every configuration: a compact arena holds more records
    int nslots = 32;
    int steps = 36;
    u64 seed = 77;
    bool refill = true;                      // shrink + regrow of the slab half way, then refill_vram from the SSD
    bool sync_rebalance = false;             // Tiers::rebalance(1) instead of promote_async
    bool weighted = false;                   // begin() / finish() (the weighted path) instead of the ranked one
    int n_ord = 2;
};

// the bytes of the tiers: a compact arena slot == the compact file's record (the test's own read); a raw slot ==
// to_record(shard bytes); a VRAM slot == the shard bytes, or (a record promoted from a compact slot) the canonical bytes
// of its expansion
static void check_bytes(Tiers& T, gpu::ExpertSlab* slab, SeqOut& o, int max_each) {
    std::vector<u8> can(G->rec), rr(G->rec), dev(G->rec), ex(G->rec), exc(G->rec);
    int nr = 0, nv = 0;
    for (int g = 0; g < T.n_managed(); g++) {
        const Tiers::Tier t = T.tier_of(g);
        if (t == Tiers::RAM && (max_each == 0 || nr < max_each)) {
            const u8* slot = T.ram_base() + (size_t)T.slot_of(g) * T.ram_stride();
            if (o.sizes) {
                T.ram_canonical(g, dev.data());
                cx::to_canonical(G->read_compact(g).data(), can.data());
                o.ram_bad += memcmp(dev.data(), can.data(), G->rec) != 0;
            } else if (T.compact_arena()) {
                const std::vector<u8> c = G->read_compact(g);
                o.ram_bad += memcmp(c.data(), slot, c.size()) != 0;
            } else {
                G->read_canonical(g, can.data());
                G->cpu->to_record(can.data(), rr.data(), false);
                o.ram_bad += memcmp(rr.data(), slot, G->rec) != 0;
            }
            o.ram_checked++;
            nr++;
        } else if (t == Tiers::VRAM && slab && (max_each == 0 || nv < max_each)) {
            G->read_canonical(g, can.data());
            gpu::slab_download(slab, T.slot_of(g), dev.data());
            if (memcmp(dev.data(), can.data(), G->rec) != 0) {
                bool expanded = false;
                if (T.compact_arena()) {
                    const std::vector<u8> c = G->read_compact(g);
                    cx::expand(c.data(), ex.data());
                    G->cpu->from_record(ex.data(), exc.data());
                    expanded = memcmp(dev.data(), exc.data(), G->rec) == 0;
                }
                if (expanded) o.vram_expanded++; else o.vram_bad++;
            }
            o.vram_checked++;
            nv++;
        }
    }
}

static SeqOut run_seq(TierOptions o, const SeqCfg& sc) {
    const ModelConfig& c = G->cfg;
    const int K = c.top_k, NE = c.n_experts, L = c.latent;
    const int n_ord = sc.n_ord;
    gpu::ExpertSlab* slab = nullptr;
    const int CH = std::max(1, sc.nslots / 4);
    if (sc.nslots > 0) slab = gpu::slab_create_dims(c.latent, c.exp_hidden, c.top_k, sc.nslots, nullptr, CH);
    if (slab) gpu::slab_set_cols(slab, gpu::slab_can_cols(c.latent, c.exp_hidden, c.top_k));
    o.ram_bytes = sc.arena_bytes;
    o.vram_slots = slab ? sc.nslots : 0;
    o.n_moe = n_ord;
    o.verbose = false;
    SeqOut out;
    {
        Tiers T(G->ck, slab, *G->cpu, o);
        out.status = T.expfile2_status();
        out.compact = T.compact_arena();
        out.n_ram = T.n_ram_slots();
        out.stride = T.ram_stride();
        out.sizes = o.ram_classes > 1;
        T.load_initial();
        check_bytes(T, slab, out, 24);
        Rng g(sc.seed);
        std::vector<int> gs, gr;
        std::vector<f32> gw, w(K), z(L), zt(L);
        std::vector<f32> y((size_t)K * L), tmp((size_t)K * L);
        gpu::dptr Yd = slab ? gpu::alloc((size_t)K * L * sizeof(f32)) : 0;
        gpu::dptr rd = slab ? gpu::alloc((size_t)L * sizeof(f32)) : 0;
        for (int s = 0; s < sc.steps; s++) {
            const int ord = g.below(n_ord), ri = s % 3;
            std::vector<int> ids = pick_distinct(g, NE, K);
            int k = K;
            if (s % 5 == 2) { ids.resize(1); k = 1; }
            if (s % 7 == 3 && k == K) ids[(size_t)K - 1] = ids[0];
            if (s % 3 == 1) {
                std::vector<int> pf = pick_distinct(g, NE, std::min(NE, 6));
                T.prefetch(g.below(n_ord), pf.data(), (int)pf.size());
            }
            const f32* r = G->rs[(size_t)ri].data();
            if (sc.weighted) {
                // the weighted path: z = sum over the CPU experts of w_i y_i (one weight per position: 1, 0.5, 0.25, ...)
                for (int i = 0; i < k; i++) w[(size_t)i] = 1.0f / (f32)(1 << (i % 4));
                T.begin(ord, ids.data(), w.data(), k, gs, gw);
                std::fill(z.begin(), z.end(), 0.0f);
                if (T.has_cpu_work() || gs.empty()) T.finish(r, z.data());
                // record z (the GPU part is not added: the check compares z_cpu with the reference over the CPU experts)
                out.rows.insert(out.rows.end(), z.begin(), z.end());
                out.rows_n++;
                // reference: the CPU experts of this step = the ids that are not VRAM pairs
                std::vector<char> on_gpu((size_t)k, 0);
                for (int slot : gs) { for (int i = 0; i < k; i++) if (!on_gpu[(size_t)i] && T.slot_of(ord * NE + ids[(size_t)i]) == slot && T.tier_of(ord * NE + ids[(size_t)i]) == Tiers::VRAM) { on_gpu[(size_t)i] = 1; break; } }
                double ma = 0, md = 0;
                std::fill(zt.begin(), zt.end(), 0.0f);
                std::vector<double> ref((size_t)L, 0.0);
                for (int i = 0; i < k; i++) {
                    if (on_gpu[(size_t)i]) continue;
                    const std::vector<f32>& yr = G->canon_row(ord * NE + ids[(size_t)i], ri);
                    for (int q = 0; q < L; q++) ref[(size_t)q] += (double)w[(size_t)i] * (double)yr[(size_t)q];
                }
                for (int q = 0; q < L; q++) { ma = std::max(ma, std::fabs(ref[(size_t)q])); md = std::max(md, std::fabs((double)z[(size_t)q] - ref[(size_t)q])); }
                out.bad_ref += !(md <= 2e-6 * std::max(ma, 1e-30) || (ma == 0 && md == 0));
            } else {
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
                    const std::vector<f32>& ref = G->canon_row(ord * NE + ids[(size_t)i], ri);
                    out.bad_ref += memcmp(ref.data(), y.data() + (size_t)i * L, (size_t)L * sizeof(f32)) != 0;
                }
            }
            out.tables &= tables_ok(T);
            if (s % 2 == 1 && slab) {
                if (sc.sync_rebalance) T.rebalance(1);
                else T.promote_async(2);
            }
            if (slab && sc.refill && s == sc.steps / 2) {
                T.promote_drain();
                T.shrink_vram(CH);                   // VRAM -> RAM (compact: download + to_record + encode)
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
        check_bytes(T, slab, out, 48);
        out.tables &= tables_ok(T);
        out.st = T.stats();
        out.x2_end = T.expfile2_active();
        out.x1_end = T.expfile_active();
        const std::string s2 = T.expfile2_status();
        if (s2 != out.status) out.status += " | " + s2;
        if (Yd) gpu::release(Yd);
        if (rd) gpu::release(rd);
    }
    if (slab) { gpu::sync(); gpu::slab_free(slab); }
    return out;
}

static bool same_rows(const SeqOut& a, const SeqOut& b) { return a.rows.size() == b.rows.size() && !memcmp(a.rows.data(), b.rows.data(), a.rows.size() * sizeof(f32)); }
static bool bytes_ok(const SeqOut& o) { return o.ram_bad == 0 && o.vram_bad == 0 && o.tables; }
static std::string brief(const SeqOut& o) {
    return strf("%d rows (%d GPU, %d differ from the reference); arena %d records of %zu B%s; bytes bad: RAM %d/%d, VRAM %d/%d (%d expanded); misses %llu "
                "(alone %llu, split %llu); compact reads %llu + %llu at start, v1 reads %llu + %llu at start; fills %llu, prefetch %llu, promotions %llu; "
                "fallbacks %llu (v1 %llu); checked %llu (%.3f ms each); encoded %llu (%.3f ms), expanded %llu (%.3f ms)",
                o.rows_n, o.gpu_rows, o.bad_ref, o.n_ram, o.stride, o.compact ? " compact" : " raw", o.ram_bad, o.ram_checked, o.vram_bad, o.vram_checked,
                o.vram_expanded, (unsigned long long)o.st.misses, (unsigned long long)o.st.misses_alone, (unsigned long long)o.st.split_reads,
                (unsigned long long)o.st.xf2_reads, (unsigned long long)o.st.load_xf2, (unsigned long long)o.st.xf_reads, (unsigned long long)o.st.load_xf,
                (unsigned long long)o.st.fills, (unsigned long long)o.st.pf_reads, (unsigned long long)o.st.promotions, (unsigned long long)o.st.xf2_fallbacks,
                (unsigned long long)o.st.xf_fallbacks, (unsigned long long)o.st.xf2_checked, o.st.xf2_checked ? o.st.ms_xf2_check / (double)o.st.xf2_checked : 0.0,
                (unsigned long long)o.st.cx_encodes, o.st.cx_encodes ? o.st.ms_cx_encode / (double)o.st.cx_encodes : 0.0, (unsigned long long)o.st.cx_expands,
                o.st.cx_expands ? o.st.ms_cx_expand / (double)o.st.cx_expands : 0.0);
}

static TierOptions opts(bool v1, bool v2) {
    TierOptions o;
    if (v1) o.expfile_path = G->xf1;
    if (v2) o.expfile2_path = G->xf2;
    o.expfile_spot_seed = 5;
    return o;
}

// ------------------------------------------------------------------------------------------------ parts
static SeqOut g_base;                        // raw arena, version-1 file (the earlier engine)

static void part_seq() {
    printf("---- sequences: every read path, compact arena against the raw one\n");
    SeqCfg sc;
    g_base = run_seq(opts(true, false), sc);
    report("CX-0: raw arena + version-1 file (the earlier engine): rows == canon::eval_canonical, bytes as before",
           g_base.bad_ref == 0 && bytes_ok(g_base) && !g_base.compact && g_base.st.misses > 0 && g_base.st.xf_reads > 0, brief(g_base));
    const SeqOut A = run_seq(opts(true, true), sc);
    report("CX-1: compact arena: rows bit-identical (to CX-0 and to the reference), slots == compact file records",
           same_rows(A, g_base) && A.bad_ref == 0 && bytes_ok(A) && A.compact && A.x2_end && A.st.xf2_reads > 0 && A.st.load_xf2 > 0 && A.st.fills > 0 &&
               A.st.pf_reads > 0 && A.st.promotions > 0 && A.st.cx_expands > 0 && A.st.xf2_fallbacks == 0 && A.st.cx_encodes > 0,
           brief(A) + " [" + A.status + "]");
    report("CX-1a: the compact arena holds more records in the same bytes, slot = the largest managed record rounded to a sector",
           A.n_ram > g_base.n_ram && A.stride < G->rec && A.stride % 4096 == 0, strf("(%d against %d records; slot %zu B)", A.n_ram, g_base.n_ram, A.stride));
    {   // no version-1 file: the VRAM fill and the refill read the compact file (expand + from_record)
        const SeqOut B = run_seq(opts(false, true), sc);
        report("CX-1b: compact file without the version-1 file: VRAM fill / refill expanded from compact records, rows bit-identical",
               same_rows(B, g_base) && bytes_ok(B) && B.compact && B.st.xf_reads == 0 && B.st.load_xf == 0 && B.st.fills > 0 && B.vram_expanded > 0, brief(B));
    }
    for (int split : {4, 16}) {
        TierOptions o = opts(true, true);
        o.miss_split = split;
        o.miss_split_all = split > 1;
        const SeqOut S = run_seq(o, sc);
        report(strf("CX-2: compact arena, lone misses read in %d pieces: rows bit-identical", split).c_str(),
               same_rows(S, g_base) && bytes_ok(S) && S.st.split_reads > 0, brief(S));
    }
    {
        TierOptions o = opts(true, true);
        o.expfile2_verify = true;
        const SeqOut V = run_seq(o, sc);
        report("CX-3: compact arena + expfile2_verify: every compact record checksummed, rows bit-identical",
               same_rows(V, g_base) && bytes_ok(V) && V.st.xf2_checked >= V.st.xf2_reads + V.st.load_xf2 && V.st.xf2_fallbacks == 0, brief(V));
    }
    {   // victims kept in RAM (download + to_record + encode on an I/O thread)
        TierOptions o = opts(true, true);
        o.demote_keep = true;
        SeqCfg s2 = sc;
        s2.nslots = 8;                         // a full slab: promotions have victims
        s2.steps = 60;
        const SeqOut Db = run_seq(opts(true, false), s2);
        const SeqOut D = run_seq(o, s2);
        report("CX-4: compact arena, victims kept in RAM (to_record + cx::encode): rows bit-identical",
               same_rows(D, Db) && D.bad_ref == 0 && bytes_ok(D) && D.st.demote_ram > 0 && D.st.cx_encodes > 0, brief(D));
    }
    {   // synchronous rebalance (expand on the engine thread; the victim encoded into the slot)
        SeqCfg s2 = sc;
        s2.sync_rebalance = true;
        const SeqOut Rb = run_seq(opts(true, false), s2);
        const SeqOut Rc = run_seq(opts(true, true), s2);
        report("CX-5: synchronous rebalance(): compact rows bit-identical to the raw arena's",
               same_rows(Rb, Rc) && Rc.bad_ref == 0 && bytes_ok(Rc) && Rc.st.promotions > 0, brief(Rc));
    }
    {   // the weighted path (begin / finish, rank-order sum off): another summation order, within 2e-6 of the reference
        SeqCfg s2 = sc;
        s2.weighted = true;
        s2.nslots = 0;                         // every expert on the CPU: the reference is the whole step
        s2.refill = false;
        const SeqOut Wr = run_seq(opts(true, false), s2);
        const SeqOut Wc = run_seq(opts(true, true), s2);
        report("CX-6: weighted finish() (rank-order sum off): raw and compact within 2e-6 of the reference (not bit-identical by design)",
               Wr.bad_ref == 0 && Wc.bad_ref == 0 && Wc.compact && bytes_ok(Wc), strf("(raw %d / compact %d steps outside)", Wr.bad_ref, Wc.bad_ref));
    }
    {   // the ingestion pass's RAM source: ram_canonical(g) of a compact resident gives the canonical arithmetic's bits
        TierOptions o = opts(true, true);
        o.ram_bytes = 64 * 3342336ull;
        o.n_moe = 28;
        o.interleave = true;                   // residents of every ordinal (the late ones have no dead unit)
        o.verbose = false;
        Tiers T(G->ck, nullptr, *G->cpu, o);
        T.load_initial();
        int n = 0, bad = 0, same_bytes = 0, with_dead = 0;
        std::vector<u8> can(G->rec), ref(G->rec);
        std::vector<f32> y((size_t)G->cfg.latent);
        for (int g = 0; g < T.n_managed() && n < 200; g++) {
            if (!T.ram_resident(g)) continue;
            T.ram_canonical(g, can.data());
            G->read_canonical(g, ref.data());
            const bool eq = memcmp(can.data(), ref.data(), G->rec) == 0;
            same_bytes += eq;
            with_dead += G->t2[(size_t)g].n_live < 4096;
            for (int ri = 0; ri < 3; ri++) {
                canon::eval_canonical(can.data(), G->cfg.latent, G->cfg.exp_hidden, G->cfg.act_clamp, G->rs[(size_t)ri].data(), y.data());
                bad += memcmp(y.data(), G->canon_row(g, ri).data(), y.size() * sizeof(f32)) != 0;
            }
            // without dead units the expansion is the checkpoint's bytes exactly
            if (G->t2[(size_t)g].n_live == 4096 && !eq) bad++;
            n++;
        }
        report("CX-7: ram_canonical of compact residents: canonical rows bit-identical; records without dead units byte-identical",
               n >= 40 && bad == 0 && with_dead > 0 && with_dead < n && same_bytes >= n - with_dead, strf("(%d residents, %d with dead units, %d byte-identical, %d bad)", n, with_dead, same_bytes, bad));
    }
    {   // pinned memory: an arena that cannot be pinned whole keeps the pinned prefix, in compact slots
        TierOptions o = opts(true, true);
        o.ram_bytes = 120 * 3342336ull;
        o.n_moe = 2;
        o.verbose = false;
        o.debug_lock_limit = (size_t)50 * 3342336ull;
        Tiers T(G->ck, nullptr, *G->cpu, o);
        const Tiers::Stats st = T.stats();
        const int want = (int)(((size_t)50 * 3342336ull / ((size_t)32 << 20) * ((size_t)32 << 20)) / T.ram_stride());
        report("CX-8: compact arena that cannot be pinned whole: reduced to the pinned prefix in compact slots",
               T.compact_arena() && T.memory_locked() && T.n_ram_slots() == want && st.arena_reduced > 0,
               strf("(%d slots of %zu B, %llu given up, expected %d)", T.n_ram_slots(), T.ram_stride(), (unsigned long long)st.arena_reduced, want));
    }
}

static void part_fail() {
    printf("---- failures of the compact file at run time: re-read from the version-1 file (or the shards), compact file dropped\n");
    SeqCfg sc;
    if (g_base.rows.empty()) g_base = run_seq(opts(true, false), sc);
    const SeqOut A = run_seq(opts(true, true), sc);
    const u64 n_load = A.st.load_xf2;
    struct Fail { const char* what; u64 at; int mode; bool verify; int split; bool v1; };
    const Fail fails[] = {
        {"error (past the end) in the start-up fill", 2, 1, false, 1, true},
        {"short read in the start-up fill", 5, 2, false, 1, true},
        {"error mid-run", n_load + 4, 1, false, 1, true},
        {"short read mid-run", n_load + 2, 2, false, 1, true},
        {"error mid-run, 4 pieces", n_load + 3, 1, false, 4, true},
        {"corrupt record mid-run, expfile2_verify on", n_load + 1, 3, true, 1, true},
        {"corrupt record in the start-up fill, expfile2_verify on", 3, 3, true, 1, true},
        {"damaged record header mid-run (structural check, no verify)", n_load + 1, 4, false, 1, true},
        {"error mid-run, no version-1 file (the shards)", n_load + 32 + 6, 1, false, 1, false},   // + the 32 VRAM targets of the start-up fill
        {"damaged record header in the start-up fill, no version-1 file", 2, 4, false, 1, false},
    };
    for (const Fail& f : fails) {
        TierOptions o = opts(f.v1, true);
        o.debug_xf2_fail_at = f.at;
        o.debug_xf2_fail_mode = f.mode;
        o.expfile2_verify = f.verify;
        o.miss_split = f.split;
        o.miss_split_all = f.split > 1;
        const SeqOut F = run_seq(o, sc);
        report(strf("CX-9: %s: rows bit-identical, compact file dropped, records encoded", f.what).c_str(),
               same_rows(F, g_base) && F.bad_ref == 0 && F.ram_bad == 0 && F.vram_bad == 0 && F.tables && F.compact && F.st.xf2_fallbacks == 1 &&
                   !F.x2_end && F.status.find("no longer used") != std::string::npos && F.st.cx_encodes > 0 && (f.v1 ? F.st.xf_reads > 0 : true),
               brief(F));
    }
    {   // negative control: code bytes corrupted WITHOUT expfile2_verify pass the structural check and reach the results
        TierOptions o = opts(true, true);
        o.debug_xf2_fail_at = n_load + 1;
        o.debug_xf2_fail_mode = 3;
        const SeqOut N = run_seq(o, sc);
        report("CX-9n: negative control: corrupted codes without expfile2_verify are NOT detected (rows differ; what the default does not guarantee)",
               !same_rows(N, g_base) && N.x2_end && N.st.xf2_fallbacks == 0, brief(N));
    }
    {   // the version-1 file fails too after the compact one: the shards
        TierOptions o = opts(true, true);
        o.debug_xf2_fail_at = n_load + 1;
        o.debug_xf2_fail_mode = 1;
        o.debug_xf_fail_at = 3;                // the version-1 file's third read (a fallback read or a VRAM fill)
        o.debug_xf_fail_mode = 1;
        const SeqOut F = run_seq(o, sc);
        report("CX-9b: the compact file fails, then the version-1 file fails: the shards; rows bit-identical",
               same_rows(F, g_base) && bytes_ok(F) && F.st.xf2_fallbacks == 1 && F.st.xf_fallbacks == 1 && !F.x2_end && !F.x1_end, brief(F));
    }
}

// ---- sparse copies of the compact file's head (the real file is opened read-only, never written)
static bool make_sparse_copy(const std::string& dst, bool first_last) {
    HANDLE s = CreateFileW(widen(G->xf2).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, nullptr);
    if (s == INVALID_HANDLE_VALUE) return false;
    HANDLE d = CreateFileW(widen(dst).c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (d == INVALID_HANDLE_VALUE) { CloseHandle(s); return false; }
    DWORD br = 0;
    bool ok = DeviceIoControl(d, FSCTL_SET_SPARSE, nullptr, 0, nullptr, 0, &br, nullptr) != 0;
    u8* p = (u8*)VirtualAlloc(nullptr, 4 << 20, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    auto copy = [&](u64 off, u32 n) {
        u32 got = 0;
        if (!expfile::read_at(s, off, p, n, &got) || got != n) return false;
        LARGE_INTEGER li;
        li.QuadPart = (LONGLONG)off;
        DWORD put = 0;
        return SetFilePointerEx(d, li, nullptr, FILE_BEGIN) && WriteFile(d, p, n, &put, nullptr) && put == n;
    };
    ok = ok && copy(0, (u32)G->h2.data_offset);
    if (first_last) {
        ok = ok && copy(G->t2.front().offset, (u32)expfile2::round_sector(G->t2.front().length));
        ok = ok && copy(G->t2.back().offset, (u32)expfile2::round_sector(G->t2.back().length));
    }
    LARGE_INTEGER li;
    li.QuadPart = (LONGLONG)G->h2.file_bytes;
    ok = ok && SetFilePointerEx(d, li, nullptr, FILE_BEGIN) && SetEndOfFile(d);
    VirtualFree(p, 0, MEM_RELEASE);
    CloseHandle(d);
    CloseHandle(s);
    return ok;
}
static void patch(const std::string& path, u64 off, const void* q, size_t n) {
    HANDLE h = CreateFileW(widen(path).c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) die("test: cannot open %s for writing", path.c_str());
    LARGE_INTEGER li;
    li.QuadPart = (LONGLONG)off;
    DWORD put = 0;
    if (!SetFilePointerEx(h, li, nullptr, FILE_BEGIN) || !WriteFile(h, q, (DWORD)n, &put, nullptr) || put != n) die("test: write failed");
    CloseHandle(h);
}
static void put_header(const std::string& path, expfile2::Header h, bool rehash) {
    if (rehash) h.header_hash = expfile2::header_hash(h);
    patch(path, 0, &h, sizeof h);
}

static void part_open() {
    printf("---- the compact file refused at open: one line, the arena stays raw, rows bit-identical to the earlier engine\n");
    SeqCfg sc;
    sc.steps = 12;
    sc.refill = false;
    const SeqOut B = run_seq(opts(true, false), sc);
    auto refused = [&](const char* name, const std::string& path, const char* expect, int spot = 6) {
        TierOptions o = opts(true, true);
        o.expfile2_path = path;
        o.expfile2_spot = spot;
        const SeqOut R = run_seq(o, sc);
        report(strf("CX-10: refused: %s", name).c_str(),
               !R.compact && R.st.xf2_reads == 0 && R.st.load_xf2 == 0 && same_rows(R, B) && bytes_ok(R) && R.n_ram == B.n_ram &&
                   R.status.find("not used") != std::string::npos && R.status.find(expect) != std::string::npos,
               "[" + R.status + "]");
    };
    refused("missing file", G->dir + "\\no_such_file.ncx", "cannot open");
    const std::string cp = G->dir + "\\cx_sparse.ncx";
    auto fresh = [&](bool fl) { if (!make_sparse_copy(cp, fl)) die("test: cannot make the sparse copy %s", cp.c_str()); };
    const expfile2::Header h0 = G->h2;
    { fresh(true); expfile2::Header h = h0; h.kind = expfile2::KIND_PARTIAL; put_header(cp, h, true); refused("PARTIAL (test) file", cp, "partial"); }
    { fresh(true); expfile2::Header h = h0; h.ident_full ^= 1; put_header(cp, h, true); refused("another checkpoint's identity", cp, "different checkpoint"); }
    { fresh(true); expfile2::Header h = h0; h.layout_version += 1; put_header(cp, h, true); refused("another compact layout version", cp, "layout version"); }
    { fresh(true); expfile2::Header h = h0; h.layout_probe ^= 0x100; put_header(cp, h, true); refused("another encoder (probe)", cp, "encoder probe"); }
    { fresh(true); expfile2::Header h = h0; h.state = expfile2::STATE_BUILDING; put_header(cp, h, true); refused("incomplete build", cp, "incomplete"); }
    { fresh(true); expfile2::Header h = h0; h.n_experts += 1; put_header(cp, h, false); refused("header checksum", cp, "header checksum"); }
    {   // truncated by one sector
        fresh(true);
        HANDLE h = CreateFileW(widen(cp).c_str(), GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        LARGE_INTEGER li;
        li.QuadPart = (LONGLONG)(h0.file_bytes - 4096);
        SetFilePointerEx(h, li, nullptr, FILE_BEGIN);
        SetEndOfFile(h);
        CloseHandle(h);
        refused("truncated by one sector", cp, "truncated");
    }
    { fresh(true); const u8 x = 0x5A; patch(cp, h0.table_offset + 40, &x, 1); refused("damaged record table", cp, "table"); }
    { fresh(true); u8 z[4096] = {}; patch(cp, h0.data_offset, z, sizeof z); refused("damaged first record (spot check)", cp, "spot check", 0); }
    { fresh(false); refused("record data missing (default spot check)", cp, "spot check"); }
    {   // negative control + run-time structural check: the head and the first / last records intact, everything else
        // zeros, opened with no random spot check: it is used, and the first zero record read fails the structural check
        fresh(true);
        TierOptions o = opts(true, true);
        o.expfile2_path = cp;
        o.expfile2_spot = 0;
        const SeqOut R = run_seq(o, sc);
        report("CX-10n: a sparse copy that passes the head checks is opened; its missing records fail the structural check at the first read",
               R.compact && same_rows(R, B) && bytes_ok(R) && R.st.xf2_fallbacks >= 1 && !R.x2_end, brief(R) + " [" + R.status + "]");   // reads in flight together fail together
    }
    {   // while the manager holds the compact file nobody can delete or write it
        fresh(true);
        TierOptions o = opts(true, true);
        o.expfile2_path = cp;
        o.expfile2_spot = 0;
        o.ram_bytes = 16 * 3342336ull;
        o.n_moe = 1;
        o.verbose = false;
        bool act = false, del = true, wr = true;
        {
            Tiers T(G->ck, nullptr, *G->cpu, o);
            act = T.expfile2_active();
            del = DeleteFileW(widen(cp).c_str()) != 0;
            HANDLE h = CreateFileW(widen(cp).c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, 0, nullptr);
            wr = h != INVALID_HANDLE_VALUE;
            if (wr) CloseHandle(h);
        }
        report("CX-11: while in use the compact file cannot be deleted or opened for writing", act && !del && !wr, strf("(active %d, delete %d, write %d)", act, del, wr));
    }
    DeleteFileW(widen(cp).c_str());
}

// TierOptions::ram_classes: slots of 16 sizes
static void part_sizes() {
    printf("---- slots of several sizes\n");
    SeqCfg sc;
    sc.n_ord = 4;
    sc.steps = 60;
    sc.arena_bytes = 420 * 3203072ull;
    const int NG = sc.n_ord * G->cfg.n_experts;
    const std::string usage = G->dir + "\\cx_sizes_usage.bin";
    std::vector<int> by;                     // the shortest records first
    for (int g = 0; g < NG; g++) by.push_back(g);
    std::stable_sort(by.begin(), by.end(), [](int a, int b) { return G->t2[(size_t)a].length < G->t2[(size_t)b].length; });
    // a history of `used` experts: every fourth of the order above first, or the shortest records first
    auto history = [&](int used, bool shortest) {
        DeleteFileW(widen(usage).c_str());
        std::vector<u32> cnt((size_t)NG, 0);
        for (int i = 0; i < used; i++) cnt[(size_t)by[(size_t)(shortest ? i : i * 4 % NG + i * 4 / NG)]] = (u32)(NG + 1 - i);
        TierOptions q = opts(true, true);
        q.usage_path = usage;
        q.n_moe = sc.n_ord;
        q.ram_bytes = 40 * 3203072ull;
        q.verbose = false;
        Tiers T(G->ck, nullptr, *G->cpu, q);
        T.add_counts(cnt.data(), 1, true);
        T.save_usage(true);
    };
    TierOptions o = opts(true, true);
    o.ram_classes = 16;
    o.usage_path = usage;
    auto good = [](const SeqOut& s, const SeqOut& raw) { return same_rows(s, raw) && s.bad_ref == 0 && bytes_ok(s) && s.st.promotions > 0 && s.st.fills > 0; };
    const SeqOut R = run_seq(opts(true, false), sc);
    const SeqOut One = run_seq(o, sc);
    report("CX-13: 16 slot sizes asked for, no usage file: one size", good(One, R) && One.stride % 4096 == 0 && One.n_ram == (int)(sc.arena_bytes / One.stride), brief(One));
    history(300, false);
    const SeqOut T = run_seq(o, sc);
    report("CX-13a: the same with a history of fewer experts than the arena holds: one size", good(T, R) && T.n_ram == One.n_ram && T.stride == One.stride, brief(T));
    history(NG, false);
    const SeqOut S = run_seq(o, sc);
    report("CX-13b: 16 slot sizes after a usage history: more records in the same bytes, rows bit-identical to the raw arena's, slots hold the file's records",
           good(S, R) && S.n_ram > One.n_ram && S.stride < One.stride, strf("(one size: %d) ", One.n_ram) + brief(S));
    {   // Windows refuses the arena: the sizes are chosen again for the smaller one
        TierOptions o2 = o;
        o2.debug_commit_limit = sc.arena_bytes * 6 / 10;
        const SeqOut L = run_seq(o2, sc);
        const int one = (int)(L.stride * (size_t)L.n_ram / One.stride);
        report("CX-14: 16 slot sizes, the arena is refused at first: a smaller one in several sizes, rows bit-identical",
               good(L, R) && L.n_ram * L.stride <= o2.debug_commit_limit && L.n_ram > one && L.stride < One.stride, strf("(one size: %d) ", one) + brief(L));
    }
    {   // it cannot be pinned whole: the small slots at its end go first
        TierOptions o2 = o;
        o2.debug_lock_limit = sc.arena_bytes * 7 / 10;
        const SeqOut L = run_seq(o2, sc);
        report("CX-14a: 16 slot sizes, the arena cannot be pinned whole: the prefix, rows bit-identical",
               good(L, R) && L.st.arena_reduced > 0 && L.n_ram * L.stride <= o2.debug_lock_limit, brief(L));
    }
    history(NG, true);
    const SeqOut U = run_seq(o, sc);
    report("CX-15: 16 slot sizes after a history of short records: the sizes follow it (more records still), rows bit-identical", good(U, R) && U.n_ram > S.n_ram,
           strf("(records of every length: %d) ", S.n_ram) + brief(U));
    DeleteFileW(widen(usage).c_str());
}

static void part_misc() {
    printf("---- the generic CPU path and an arena of a few records\n");
    {   // the smallest arena: top_k compact records; every step of top_k misses must find its slots
        SeqCfg sc;
        sc.arena_bytes = (size_t)(G->cfg.top_k + 1) * 3203072ull;
        sc.nslots = 8;
        sc.steps = 30;
        const SeqOut Rr = run_seq(opts(true, false), [&] { SeqCfg s = sc; s.arena_bytes = (size_t)(G->cfg.top_k + 1) * 3342336ull; return s; }());
        const SeqOut Rc = run_seq(opts(true, true), sc);
        report("CX-12: a compact arena of top_k + 1 records (heavy eviction): rows bit-identical to a raw arena of top_k + 1",
               same_rows(Rr, Rc) && Rc.bad_ref == 0 && bytes_ok(Rc) && Rc.n_ram == G->cfg.top_k + 1, brief(Rc));
    }
}

// ---- measurements: one miss / top_k misses per step, compact arena against raw, interleaved; conversions
static void part_perf() {
    printf("---- performance: raw arena (version-1 file) against compact arena, interleaved, every read targets an expert not read before\n");
    const ModelConfig& c = G->cfg;
    const int K = c.top_k, NE = c.n_experts, n_ord = std::min(28, c.n_moe);
    std::vector<int> fresh;
    {
        Rng g(9191);
        for (int gg = 8 * NE; gg < n_ord * NE; gg++) fresh.push_back(gg);
        for (size_t i = fresh.size(); i > 1; i--) std::swap(fresh[i - 1], fresh[(size_t)g.below((int)i)]);
    }
    size_t fp = 0;
    struct V { const char* name; bool v2; int split; };
    const V vs[] = {{"raw, 1 piece", false, 1}, {"compact, 1 piece", true, 1}, {"raw, 12 pieces", false, 12}, {"compact, 12 pieces", true, 12}};
    const int NV = 4;
    std::vector<std::unique_ptr<Tiers>> T;
    for (const V& v : vs) {
        TierOptions o = opts(true, v.v2);
        o.n_moe = n_ord;
        o.verbose = false;
        o.ram_bytes = (size_t)64 * 3342336ull;
        o.miss_split = v.split;
        o.miss_split_all = v.split > 1;
        T.emplace_back(new Tiers(G->ck, nullptr, *G->cpu, o));
    }
    std::vector<int> gs, gr;
    std::vector<f32> y((size_t)K * c.latent);
    Rng g(31);
    for (int k : {1, K}) {
        std::vector<std::vector<double>> wall((size_t)NV);
        for (auto& t : T) t->reset_stats();
        const int reps = k == 1 ? 48 : 14;
        for (int i = 0; i < reps; i++)
            for (int j = 0; j < NV; j++) {
                const int vi = (i + j) % NV;
                std::vector<int> ids;
                int ord = -1;
                if (k == 1) { const int gg = fresh[fp++]; ord = gg / NE; ids.push_back(gg % NE); }
                else {
                    ord = fresh[fp] / NE;
                    for (size_t q = fp; q < fresh.size() && (int)ids.size() < k; q++)
                        if (fresh[q] / NE == ord) { ids.push_back(fresh[q] % NE); std::swap(fresh[q], fresh[fp]); fp++; }
                }
                Timer t;
                T[(size_t)vi]->begin_ranked(ord, ids.data(), (int)ids.size(), gs, gr);
                if (T[(size_t)vi]->has_cpu_work()) T[(size_t)vi]->finish_y(G->rs[(size_t)(i % 3)].data(), y.data());
                wall[(size_t)vi].push_back(t.ms());
            }
        for (int j = 0; j < NV; j++) {
            const Tiers::Stats st = T[(size_t)j]->stats();
            printf("RESULT cx_miss_cost_%d %-20s begin+finish median=%.3f ms | per miss: read %.3f ms (%.0f KB), check %.4f ms, evaluate %.3f ms\n", k, vs[j].name,
                   median(wall[(size_t)j]), st.ms_io / (double)std::max<u64>(1, st.misses), (double)st.bytes_read / 1024.0 / (double)std::max<u64>(1, st.misses),
                   st.ms_convert / (double)std::max<u64>(1, st.misses), st.ms_eval / (double)std::max<u64>(1, st.misses));
        }
    }
    // conversions (one thread, cold records): expand + from_record (promotion), to_record + encode (demotion)
    {
        std::vector<double> te, tenc, tfr;
        std::vector<u8> can(G->rec), raw(G->rec), out(G->rec), enc(cx::MAX_BYTES);
        for (int i = 0; i < 24; i++) {
            const int gg = fresh[fp++];
            const std::vector<u8> crec = G->read_compact(gg);
            G->read_canonical(gg, can.data());
            Timer t;
            cx::expand(crec.data(), raw.data());
            G->cpu->from_record(raw.data(), out.data());
            te.push_back(t.ms());
            t.reset();
            G->cpu->to_record(can.data(), raw.data(), false);
            tfr.push_back(t.ms());
            t.reset();
            cx::encode(raw.data(), enc.data());
            tenc.push_back(t.ms());
        }
        printf("RESULT cx_convert expand+from_record median=%.3f ms | to_record median=%.3f ms, encode median=%.3f ms (24 records, one thread)\n",
               median(te), median(tfr), median(tenc));
    }
    printf("perf: %zu distinct experts read\n", fp);
}

int main(int argc, char** argv) {
    if (argc < 2) die("usage: t_cxtier <scratch dir> [--part all|seq|sizes|fail|open|misc|perf]");
    std::string part = "all";
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--part") && i + 1 < argc) part = argv[++i];
        else die("unknown argument %s", argv[i]);
    }
    const char* env = getenv("NC_CKPT");
    const char* root = getenv("NC_ROOT");
    if (!env || !*env || !root || !*root) die("set NC_CKPT and NC_ROOT");
    Checkpoint ck = Checkpoint::open(env);
    H_ h(ck);
    G = &h;
    CpuExperts cpu(ck.cfg, 0, true);
    if (!cpu.fast()) die("t_cxtier needs the Nano checkpoint and an AVX-512 processor");
    h.cpu = &cpu;
    h.dir = argv[1];
    CreateDirectoryW(widen(h.dir).c_str(), nullptr);
    h.xf1 = std::string(root) + "\\data\\experts.ncx";
    h.xf2 = std::string(root) + "\\data\\experts2.ncx";
    h.open_f2();
    gpu::init();
    printf("checkpoint %s; files %s, %s; CPU %d threads; GPU %s\n", env, h.xf1.c_str(), h.xf2.c_str(), cpu.threads(), gpu::device_name());
    Timer t;
    if (part == "all" || part == "seq") part_seq();
    if (part == "all" || part == "sizes") part_sizes();
    if (part == "all" || part == "fail") part_fail();
    if (part == "all" || part == "open") part_open();
    if (part == "all" || part == "misc") part_misc();
    if (part == "perf") part_perf();
    printf("%d checks passed, %d failed (%.1f s)\n", g_passes, g_fails, t.sec());
    printf(g_fails ? "ALL: FAIL (%d)\n" : "ALL: PASS\n", g_fails);
    return g_fails ? 1 : 0;
}
