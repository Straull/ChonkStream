// t_xfadv — adversarial tests of the expert file in the tier manager (the expert-record file data\experts.ncx wired into the tier manager,
// split reads). Written independently; shares nothing with tests/t_tier.cpp's S1 tests and nothing with
// src/expfile (the file geometry is hard-coded here from docs/EXPFILE.md section 2: records at 1 MiB + g * 3,342,336).
//
//   t_xfadv.exe <scratch dir> [--xf PATH] [--sweep] [--probe] [--no-tiers]
//   t_xfadv.exe <scratch dir> --make-copies     ONLY this: leaves two damaged copies in <scratch dir> for engine-level runs
//                                               (nc --expfile <copy>): xfadv_keep_sparse.ncx (head, 24 records, the last
//                                               record, the real size, everything else zeros: 85 MB allocated) and
//                                               xfadv_keep_trunc.ncx (head + 24 records). Delete them afterwards.
//
// Real checkpoint ($NC_CKPT), real file ($NC_ROOT\data\experts.ncx or --xf), opened here READ-ONLY and UNBUFFERED only
// (GENERIC_READ, FILE_SHARE_READ, FILE_FLAG_NO_BUFFERING: a buffered handle on it would slow the engine's reads).
// Scratch files (sparse copies of the head of the file, at most a few hundred MB allocated) are created in
// <scratch dir> only, never under a directory named data, and deleted at the end.
// No GPU: the tier manager runs without a slab, so every routed expert goes through the RAM arena and the SSD.
//
// The reference of EVERY row is canon::eval_canonical of the canonical bytes this test reads itself from the shards
// (its own synchronous unbuffered handles). Every row is that value bit for bit whatever the source of the
// record, so each configuration is judged on its own, not against another run of the manager.
//
//   A  (--sweep, 99 GB of reads, ~40 s) every one of the 14,848 experts: to_record(shard bytes) == file record, and
//      from_record(file record) == shard bytes (the conversion the VRAM fill and the refill rely on).
//   B  a starved arena (top_k + 4 records), 28 ordinals, lone and grouped misses, duplicates, true prefetch hints, the
//      two trunk experts whose shard read is cut short by the end of their shard (g = 6302, 10851) as LONE misses:
//      shards 1 piece / shards 16 pieces / file 1 / file 12 / file 16 + verify. Negative control: the same rows against
//      the reference of the neighbouring expert must differ.
//   C  damaged COPIES (never the real file): truncated; full-size sparse copy whose record data is missing; one flipped
//      byte in the header, in the table, in the first record, in the last record, in a record the spot check does not
//      read. Refusal = one status line + shards + correct rows; a damaged record that is opened: caught by
//      expfile_verify (rows correct, file dropped), and NOT caught without it (negative control: rows differ).
//   D  alignment: arena base and stride are multiples of 4096 with the file; sector sizes of the file's volume.
//   P  (--probe) raw read times: file record in 1 read, in 12 concurrent pieces, shard span in 1 read.
// Prints "ALL: PASS" and returns 0.
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00      // FILE_STORAGE_INFO, FILE_ALIGNMENT_INFO
#endif
#define NOMINMAX
#include <windows.h>
#include <winioctl.h>

#include "../src/cpu/canon.h"
#include "../src/tier/tier.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace nc;

static int g_checks = 0, g_fails = 0;
static void report(const std::string& name, bool ok, const std::string& detail = "") {
    g_checks++;
    if (!ok) g_fails++;
    printf("%-96s %s %s\n", name.c_str(), ok ? "PASS" : "FAIL", detail.c_str());
    fflush(stdout);
}

static std::wstring W(const std::string& s) {
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
    std::wstring w((size_t)n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), w.data(), n);
    for (auto& c : w) if (c == L'/') c = L'\\';
    return w;
}
static i64 now_ticks() { LARGE_INTEGER c; QueryPerformanceCounter(&c); return c.QuadPart; }
static double ms_of(i64 dt) { LARGE_INTEGER f; QueryPerformanceFrequency(&f); return (double)dt * 1e3 / (double)f.QuadPart; }

struct Rnd {
    u64 s;
    explicit Rnd(u64 seed) : s(seed * 0x9E3779B97F4A7C15ull + 1) {}
    u64 next() { u64 z = (s += 0x9E3779B97F4A7C15ull); z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31); }
    int below(int n) { return (int)(next() % (u64)n); }
    f32 normal() {
        double a = 0;
        for (int i = 0; i < 12; i++) a += (double)(next() >> 11) / 9007199254740992.0;
        return (f32)(a - 6.0);
    }
};

// ---- the file geometry, from the document (independent of src/expfile)
static const u64 XF_DATA0 = 1ull << 20;

// A read-only unbuffered synchronous handle; positional reads (thread-safe: the offset travels in the OVERLAPPED).
struct RawFile {
    HANDLE h = INVALID_HANDLE_VALUE;
    explicit RawFile(const std::string& path, DWORD extra = 0) {
        h = CreateFileW(W(path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | extra, nullptr);
        if (h == INVALID_HANDLE_VALUE) die("t_xfadv: cannot open %s (error %lu)", path.c_str(), GetLastError());
    }
    ~RawFile() { if (h != INVALID_HANDLE_VALUE) CloseHandle(h); }
    RawFile(const RawFile&) = delete;
    u32 read(u64 off, void* dst, u32 n) const {
        OVERLAPPED ov{};
        ov.Offset = (DWORD)(off & 0xFFFFFFFFull);
        ov.OffsetHigh = (DWORD)(off >> 32);
        DWORD got = 0;
        if (!ReadFile(h, dst, n, &got, &ov) && GetLastError() != ERROR_HANDLE_EOF) die("t_xfadv: read at %llu failed (error %lu)", (unsigned long long)off, GetLastError());
        return got;
    }
    u64 size() const { LARGE_INTEGER s; if (!GetFileSizeEx(h, &s)) die("t_xfadv: GetFileSizeEx"); return (u64)s.QuadPart; }
};

struct Ctx {
    Checkpoint ck;
    ModelConfig cfg;
    size_t rec;
    std::string xf_real, dir;
    std::vector<std::vector<ExpertLoc>> locs;      // [ordinal][expert], the test's own table
    std::vector<std::unique_ptr<RawFile>> shards;
    u8* buf = nullptr;                              // rec + 2 sectors
    std::vector<f32> r;
    std::map<int, std::vector<f32>> memo;          // g -> canonical row for input r
    explicit Ctx(const Checkpoint& c) : ck(c), cfg(c.cfg), rec(expert_bytes(c.cfg)) {
        const int n_all = cfg.n_moe + (cfg.has_mtp ? 1 : 0);
        for (int o = 0; o < n_all; o++) locs.push_back(expert_locs(ck, o));
        for (int s = 0; s < ck.n_shards(); s++) shards.emplace_back(new RawFile(ck.shard_path(s)));
        buf = (u8*)VirtualAlloc(nullptr, rec + 8192, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        Rnd g(20261219);
        r.resize((size_t)cfg.latent);
        for (auto& v : r) v = g.normal();
    }
    const ExpertLoc& loc(int g) const { return locs[(size_t)(g / cfg.n_experts)][(size_t)(g % cfg.n_experts)]; }
    // canonical bytes of expert g through the test's own handle; `tmp` = rec + 8192 bytes, page-aligned
    const u8* canonical(int g, u8* tmp) const {
        const ExpertLoc& l = loc(g);
        const u64 a0 = l.offset & ~4095ull, a1 = (l.offset + rec + 4095) & ~4095ull;
        const u32 got = shards[(size_t)l.shard]->read(a0, tmp, (u32)(a1 - a0));
        if (got < (l.offset - a0) + rec) die("t_xfadv: reference read of expert %d is short", g);
        return tmp + (l.offset - a0);
    }
    const std::vector<f32>& ref(int g) {
        auto it = memo.find(g);
        if (it != memo.end()) return it->second;
        std::vector<f32> y((size_t)cfg.latent);
        canon::eval_canonical(canonical(g, buf), cfg.latent, cfg.exp_hidden, cfg.act_clamp, r.data(), y.data());
        return memo[g] = std::move(y);
    }
};

// ------------------------------------------------------------------------------------------------ sequences
struct Step { int ord; std::vector<int> ids; int pf_ord = -1; std::vector<int> pf; };

static std::vector<int> distinct(Rnd& g, int lo, int hi, int k) {
    std::vector<int> v;
    while ((int)v.size() < k) {
        const int e = lo + g.below(hi - lo);
        if (std::find(v.begin(), v.end(), e) == v.end()) v.push_back(e);
    }
    return v;
}

// B: all trunk ordinals, lone / small / full steps, duplicates, hints that are TRUE for the next step
static std::vector<Step> seq_b(const ModelConfig& c, int steps, u64 seed) {
    Rnd g(seed);
    std::vector<Step> s((size_t)steps);
    for (int i = 0; i < steps; i++) {
        Step& st = s[(size_t)i];
        st.ord = g.below(c.n_moe);
        const int k = i % 4 == 0 ? 1 : i % 4 == 2 ? 3 : c.top_k;
        st.ids = distinct(g, 0, c.n_experts, k);
        if (i % 8 == 3) st.ids.back() = st.ids[0];                       // a duplicated id
    }
    // the two trunk experts that end exactly at the end of their shard (docs/EXPFILE.md section 10): lone, then grouped
    auto force = [&](int i, int gid, bool lone) {
        Step& st = s[(size_t)i];
        st.ord = gid / c.n_experts;
        if (lone) st.ids = {gid % c.n_experts};
        else { st.ids = distinct(g, 0, c.n_experts, c.top_k); if (std::find(st.ids.begin(), st.ids.end(), gid % c.n_experts) == st.ids.end()) st.ids[2] = gid % c.n_experts; }
    };
    if (c.n_moe * c.n_experts > 10851 && steps > 64) { force(8, 6302, true); force(12, 10851, true); force(41, 6302, false); force(57, 10851, false); }
    for (int i = 0; i + 1 < steps; i++)
        if (i % 4 == 1 || i % 4 == 2) {                                  // hint: the first ids of the next step + two wrong ones;
                                                                         // never for a lone step (those must miss alone)
            Step& st = s[(size_t)i];
            st.pf_ord = s[(size_t)i + 1].ord;
            st.pf = s[(size_t)i + 1].ids;
            if (st.pf.size() > 6) st.pf.resize(6);
            st.pf.push_back(g.below(c.n_experts));
            st.pf.push_back(g.below(c.n_experts));
        }
    return s;
}
// C: ordinal 0 only, ids in [0, hi)
static std::vector<Step> seq_c(const ModelConfig& c, int steps, int hi, u64 seed) {
    Rnd g(seed);
    std::vector<Step> s((size_t)steps);
    for (int i = 0; i < steps; i++) {
        s[(size_t)i].ord = 0;
        s[(size_t)i].ids = distinct(g, 0, hi, i % 3 == 0 ? 1 : std::min(c.top_k, hi));
    }
    return s;
}

struct Out {
    int rows = 0, bad = 0, bad_neighbour = 0;
    int end_alone = 0, end_split = 0;      // the lone steps of the shard-end experts: missed alone / read in pieces
    std::vector<int> bad_g;
    bool active_start = false, active_end = false, aligned = false;
    std::string status0, status1;
    Tiers::Stats st;
    double sec = 0;
};

static Out run(Ctx& X, TierOptions o, const std::vector<Step>& seq, int arena_records, bool load, bool neighbour_control = false) {
    const ModelConfig& c = X.cfg;
    const int L = c.latent, K = c.top_k;
    o.ram_bytes = (size_t)arena_records * ((X.rec + 4095) & ~(size_t)4095);
    o.vram_slots = 0;
    o.verbose = false;
    Out out;
    CpuExperts cpu(c, 0);
    {
        Tiers T(X.ck, nullptr, cpu, o);
        out.status0 = T.expfile_status();
        out.active_start = T.expfile_active();
        out.aligned = ((uintptr_t)T.ram_base() % 4096 == 0) && (T.ram_stride() % 4096 == 0);
        if (load) T.load_initial();
        std::vector<int> gs, gr;
        std::vector<f32> y((size_t)K * L);
        const i64 t0 = now_ticks();
        for (const Step& st : seq) {
            const int k = (int)st.ids.size();
            const int g0 = st.ord * c.n_experts + st.ids[0];
            const bool watch = k == 1 && (g0 == 6302 || g0 == 10851);
            Tiers::Stats s0;
            if (watch) { T.prefetch_wait(); s0 = T.stats(); }             // nothing in flight: the miss is alone
            T.begin_ranked(st.ord, st.ids.data(), k, gs, gr);
            if (!gs.empty()) die("t_xfadv: a VRAM pair without a slab");
            if (st.pf_ord >= 0) T.prefetch(st.pf_ord, st.pf.data(), (int)st.pf.size());      // legal between begin and finish
            std::fill(y.begin(), y.end(), 777.0f);
            if (T.has_cpu_work()) T.finish_y(X.r.data(), y.data());
            if (watch) {
                const Tiers::Stats s1 = T.stats();
                out.end_alone += (int)(s1.misses_alone - s0.misses_alone);
                out.end_split += (int)(s1.split_reads - s0.split_reads);
            }
            for (int i = 0; i < k; i++) {
                const int g = st.ord * c.n_experts + st.ids[(size_t)i];
                const bool same = !memcmp(X.ref(g).data(), y.data() + (size_t)i * L, (size_t)L * sizeof(f32));
                out.rows++;
                if (!same) { out.bad++; if (std::find(out.bad_g.begin(), out.bad_g.end(), g) == out.bad_g.end()) out.bad_g.push_back(g); }
                if (neighbour_control) {
                    const int gn = st.ord * c.n_experts + (st.ids[(size_t)i] + 1) % c.n_experts;
                    out.bad_neighbour += memcmp(X.ref(gn).data(), y.data() + (size_t)i * L, (size_t)L * sizeof(f32)) != 0;
                }
            }
        }
        out.sec = ms_of(now_ticks() - t0) / 1e3;
        T.prefetch_wait();
        out.st = T.stats();
        out.active_end = T.expfile_active();
        out.status1 = T.expfile_status();
    }
    return out;
}

static std::string brief(const Out& o) {
    return strf("(%d rows, %d wrong; misses %llu, alone %llu, in pieces %llu, file reads %llu, prefetch reads %llu (%llu taken over in flight), "
                "fallbacks %llu, verified %llu; %.2f s)", o.rows, o.bad, (unsigned long long)o.st.misses, (unsigned long long)o.st.misses_alone,
                (unsigned long long)o.st.split_reads, (unsigned long long)o.st.xf_reads, (unsigned long long)o.st.pf_reads,
                (unsigned long long)o.st.pf_used_inflight, (unsigned long long)o.st.xf_fallbacks, (unsigned long long)o.st.xf_verified, o.sec);
}

// ------------------------------------------------------------------------------------------------ scratch copies
static std::string lower(std::string s) { for (auto& ch : s) ch = (char)tolower((unsigned char)ch); for (auto& ch : s) if (ch == '/') ch = '\\'; return s; }
static void guard_scratch(const Ctx& X, const std::string& path) {
    const std::string p = lower(path);
    if (p == lower(X.xf_real) || p.find("\\data\\") != std::string::npos || p.find(lower(X.dir)) != 0)
        die("t_xfadv: refusing to write %s (not inside the scratch directory)", path.c_str());
}
// head = the first 1 MiB + n_head records of the real file; full: the copy gets the real file's size as a SPARSE file
// (nothing allocated beyond the head) and, with tail, the real last record.
static void make_copy(const Ctx& X, const RawFile& real, const std::string& dst, int n_head, bool full, bool tail) {
    guard_scratch(X, dst);
    HANDLE h = CreateFileW(W(dst).c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) die("t_xfadv: cannot create %s (error %lu)", dst.c_str(), GetLastError());
    DWORD ret = 0;
    if (full && !DeviceIoControl(h, FSCTL_SET_SPARSE, nullptr, 0, nullptr, 0, &ret, nullptr)) die("t_xfadv: cannot make %s sparse (error %lu)", dst.c_str(), GetLastError());
    const u32 chunk = 1u << 20;
    u8* b = (u8*)VirtualAlloc(nullptr, std::max<size_t>(chunk, X.rec), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    const u64 head = XF_DATA0 + (u64)n_head * X.rec;
    auto put = [&](u64 off, const u8* p, u32 n) {
        LARGE_INTEGER li;
        li.QuadPart = (LONGLONG)off;
        DWORD w = 0;
        if (!SetFilePointerEx(h, li, nullptr, FILE_BEGIN) || !WriteFile(h, p, n, &w, nullptr) || w != n) die("t_xfadv: write to %s failed (error %lu)", dst.c_str(), GetLastError());
    };
    for (u64 off = 0; off < head; off += chunk) {
        const u32 n = (u32)std::min<u64>(chunk, head - off);
        if (real.read(off, b, n) != n) die("t_xfadv: short read of the real file at %llu", (unsigned long long)off);
        put(off, b, n);
    }
    if (full) {
        const u64 size = real.size();
        LARGE_INTEGER li;
        li.QuadPart = (LONGLONG)size;
        if (!SetFilePointerEx(h, li, nullptr, FILE_BEGIN) || !SetEndOfFile(h)) die("t_xfadv: cannot size %s (error %lu)", dst.c_str(), GetLastError());
        if (tail) {
            if (real.read(size - X.rec, b, (u32)X.rec) != X.rec) die("t_xfadv: short read of the last record");
            put(size - X.rec, b, (u32)X.rec);
        }
    }
    FlushFileBuffers(h);
    CloseHandle(h);
    VirtualFree(b, 0, MEM_RELEASE);
}
static void flip(const Ctx& X, const std::string& path, u64 off) {
    guard_scratch(X, path);
    HANDLE h = CreateFileW(W(path).c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) die("t_xfadv: cannot open %s for writing", path.c_str());
    LARGE_INTEGER li;
    li.QuadPart = (LONGLONG)off;
    u8 v = 0;
    DWORD n = 0;
    if (!SetFilePointerEx(h, li, nullptr, FILE_BEGIN) || !ReadFile(h, &v, 1, &n, nullptr) || n != 1) die("t_xfadv: flip: read");
    v ^= 0x04;
    if (!SetFilePointerEx(h, li, nullptr, FILE_BEGIN) || !WriteFile(h, &v, 1, &n, nullptr) || n != 1) die("t_xfadv: flip: write");
    FlushFileBuffers(h);
    CloseHandle(h);
}
static bool has(const std::string& s, const char* what) { return s.find(what) != std::string::npos; }

// ------------------------------------------------------------------------------------------------ tests
static void test_b(Ctx& X) {
    const ModelConfig& c = X.cfg;
    const std::vector<Step> seq = seq_b(c, 220, 4242);
    const int arena = c.top_k + 4;
    struct Cfg { const char* name; bool xf; int split; bool verify; };
    const Cfg cfgs[] = {{"B0 shards, 1 piece", false, 1, false}, {"B1 shards, lone misses in 16 pieces (miss_split_shards)", false, 16, false},
                        {"B2 file, 1 piece", true, 1, false}, {"B3 file, lone misses in 12 pieces (nc default)", true, 12, false},
                        {"B4 file, 16 pieces + expfile_verify", true, 16, true}, {"B5 file, 7 pieces, start-up fill", true, 7, false}};
    int ci = 0;
    for (const Cfg& f : cfgs) {
        TierOptions o;
        if (f.xf) o.expfile_path = X.xf_real;
        o.miss_split = f.split;
        o.miss_split_shards = !f.xf;                                    // a shard read is split only on request
        o.expfile_verify = f.verify;
        const bool load = ci == 5;
        const Out r = run(X, o, seq, arena, load, ci == 2);
        bool ok = r.bad == 0 && r.st.misses > 1000 && r.st.misses_alone >= 10 && r.st.pf_used_inflight + r.st.pf_used_ready > 0 && r.st.xf_fallbacks == 0;
        if (f.split > 1) ok = ok && r.st.split_reads >= 10 && (load || r.end_split == 2);
        else ok = ok && r.st.split_reads == 0;
        ok = ok && (load || r.end_alone == 2);                         // experts 6302 and 10851 were lone misses
        if (f.xf) ok = ok && r.active_start && r.active_end && r.st.xf_reads >= r.st.misses && r.aligned;
        else ok = ok && !r.active_start && r.st.xf_reads == 0;
        if (f.verify) ok = ok && r.st.xf_verified >= r.st.misses;
        if (load) ok = ok && r.st.load_xf == (u64)arena;
        report(strf("%s: every row == canon::eval_canonical(shard bytes)", f.name), ok,
               brief(r) + strf(" shard-end experts: %d alone, %d in pieces", r.end_alone, r.end_split) + (f.xf && !r.active_start ? " [" + r.status0 + "]" : ""));
        if (ci == 2)
            report("B2n negative control: the same rows against the neighbouring expert's reference differ", r.bad_neighbour == r.rows,
                   strf("(%d of %d rows differ)", r.bad_neighbour, r.rows));
        ci++;
    }
    {
        // nc's default (12 pieces) must not split shard reads: without the file that was 20 % slower than without splitting
        TierOptions o;
        o.miss_split = 12;
        const Out r = run(X, o, seq, arena, false);
        report("B6 shards, miss_split 12 without miss_split_shards: NO read is split, rows correct",
               r.bad == 0 && r.st.split_reads == 0 && r.st.misses_alone >= 10 && r.end_alone == 2 && r.end_split == 0, brief(r));
    }
}

static void test_c(Ctx& X) {
    const ModelConfig& c = X.cfg;
    const RawFile real(X.xf_real);
    const u64 real_size = real.size();
    const int NH = 24;                                   // head records present in the sparse copies
    const int arena = c.top_k + 4;
    const std::vector<Step> valid = seq_c(c, 40, NH, 9001);       // experts whose record is in the copy
    const std::vector<Step> wide = seq_c(c, 40, 60, 9002);        // ... and experts whose record is missing (zeros)
    auto P = [&](const char* n) { return X.dir + "\\" + n; };
    std::vector<std::string> made;
    auto opt = [&](const std::string& path, int spot, bool verify) {
        TierOptions o;
        o.expfile_path = path;
        o.expfile_spot = spot;
        o.expfile_verify = verify;
        o.miss_split = 12;
        return o;
    };
    // ---- the base copy: head + NH records + the last record, the real size (sparse)
    const std::string base = P("xfadv_base.ncx");
    make_copy(X, real, base, NH, true, true);
    made.push_back(base);
    {
        const Out r = run(X, opt(base, 0, false), valid, arena, false);
        report("C1 control: sparse copy (head, 24 records, last record), spot 0, only present records routed: used, rows correct",
               r.bad == 0 && r.active_start && r.active_end && r.st.xf_reads > 0 && r.st.xf_fallbacks == 0, brief(r));
    }
    {
        const Out r = run(X, opt(base, 0, false), wide, arena, false);
        report("C2 negative control: records missing from the copy (zeros), no verification: the damage REACHES the rows",
               r.bad > 0 && r.active_end && r.st.xf_fallbacks == 0, brief(r));
    }
    {
        const Out r = run(X, opt(base, 0, true), wide, arena, false);
        report("C3 the same copy with expfile_verify: first bad record re-read from the shards, file dropped, rows correct",
               r.bad == 0 && r.active_start && !r.active_end && r.st.xf_fallbacks >= 1 && has(r.status1, "no longer used"), brief(r) + " [" + r.status1 + "]");
    }
    {
        const Out r = run(X, opt(base, 0, true), wide, arena, true);
        report("C3b ... and when the bad records are met by the start-up fill (load_initial): rows correct",
               r.bad == 0 && !r.active_end && r.st.xf_fallbacks >= 1, brief(r));
    }
    {
        const Out r = run(X, opt(base, 6, false), wide, arena, false);
        report("C4 the same copy with the default spot check (6 random records): refused, shards, rows correct",
               r.bad == 0 && !r.active_start && r.st.xf_reads == 0 && has(r.status0, "not used") && has(r.status0, "spot check"), "[" + r.status0 + "]");
    }
    // ---- truncated copy (the first 81 MB of the real file, nothing else)
    {
        const std::string p = P("xfadv_trunc.ncx");
        make_copy(X, real, p, NH, false, false);
        made.push_back(p);
        const Out r = run(X, opt(p, 6, false), wide, arena, false);
        report("C5 truncated copy (head + 24 records): refused, shards, rows correct",
               r.bad == 0 && !r.active_start && r.st.xf_reads == 0 && has(r.status0, "not used") && has(r.status0, "size"), "[" + r.status0 + "]");
    }
    struct Mut { const char* name; u64 off; const char* expect; };
    const u64 rec = X.rec;
    const Mut muts[] = {
        {"C6 one flipped bit in the header (byte 100)", 100, "header checksum"},
        {"C6b one flipped bit in the header's reserved area (byte 3000)", 3000, "header checksum"},
        {"C7 one flipped bit in the table (entry 5000, hash)", 4096 + 5000ull * 32 + 3, "table"},
        {"C7b one flipped bit in the table's last entry (check field)", 4096 + 14847ull * 32 + 30, "table"},
        {"C10 one flipped bit in the FIRST record", XF_DATA0 + 123457, "spot check"},
        {"C11 one flipped bit in the LAST record", real_size - 99, "spot check"},
    };
    int mi = 0;
    for (const Mut& m : muts) {
        const std::string p = P(strf("xfadv_mut%d.ncx", mi++).c_str());
        make_copy(X, real, p, NH, true, true);
        made.push_back(p);
        flip(X, p, m.off);
        const Out r = run(X, opt(p, 0, false), valid, arena, false);
        report(strf("%s: refused, shards, rows correct", m.name), r.bad == 0 && !r.active_start && r.st.xf_reads == 0 && has(r.status0, "not used") && has(r.status0, m.expect),
               "[" + r.status0 + "]");
    }
    // ---- one flipped bit in a record the spot check does not read (record 3, spot 0)
    {
        const std::string p = P("xfadv_rec3.ncx");
        make_copy(X, real, p, NH, true, true);
        made.push_back(p);
        // a W2 scale byte (expfile.h: W1 = 1,671,168 bytes, then 128 column blocks of 768 scale bytes + 32 x 384): it scales
        // 32 hidden units of one output row, so the row changes unless all 32 are inactive
        flip(X, p, XF_DATA0 + 3 * rec + 1671168 + 5 * 13056 + 100);
        const Out n = run(X, opt(p, 0, false), valid, arena, false);
        // one flipped bit of one weight (or scale) byte does not have to move every output of the expert, but it moves the row
        report("C8 negative control: one flipped bit in record 3, no verification: opened, and expert 3's rows are WRONG (only those)",
               n.active_start && n.bad > 0 && n.bad_g.size() == 1 && n.bad_g[0] == 3, brief(n));
        const Out v = run(X, opt(p, 0, true), valid, arena, false);
        report("C9 the same file with expfile_verify (miss path): expert 3 re-read from the shards, file dropped, rows correct",
               v.bad == 0 && v.active_start && !v.active_end && v.st.xf_fallbacks == 1 && has(v.status1, "expert 3 "), brief(v) + " [" + v.status1 + "]");
        const Out l = run(X, opt(p, 0, true), valid, arena, true);
        report("C9b the same with the start-up fill (record 3 is among the first 14 loaded): rows correct, one fallback",
               l.bad == 0 && !l.active_end && l.st.xf_fallbacks == 1, brief(l));
        const Out ln = run(X, opt(p, 0, false), valid, arena, true);
        report("C9n negative control: start-up fill without verification: expert 3's rows are wrong", ln.bad > 0 && ln.bad_g.size() == 1 && ln.bad_g[0] == 3, brief(ln));
    }
    // ---- the share mode: a file in use cannot be deleted or opened for writing; it is free again afterwards
    {
        const std::string p = P("xfadv_share.ncx");
        make_copy(X, real, p, NH, true, true);
        bool del_in_use = true, wr_in_use = true;
        {
            CpuExperts cpu(c, 0);
            TierOptions o = opt(p, 0, false);
            o.ram_bytes = (size_t)arena * rec;
            o.verbose = false;
            Tiers T(X.ck, nullptr, cpu, o);
            if (T.expfile_active()) {
                del_in_use = DeleteFileW(W(p).c_str()) != 0;
                HANDLE h = CreateFileW(W(p).c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
                wr_in_use = h != INVALID_HANDLE_VALUE;
                if (wr_in_use) CloseHandle(h);
            }
        }
        const bool del_after = DeleteFileW(W(p).c_str()) != 0;
        report("C12 a file in use cannot be deleted or opened for writing; free after the manager is destroyed", !del_in_use && !wr_in_use && del_after);
    }
    for (const std::string& p : made) { guard_scratch(X, p); DeleteFileW(W(p).c_str()); }
    // the real file was only read
    report("C13 the real file still has its size", RawFile(X.xf_real).size() == real_size, strf("(%llu bytes)", (unsigned long long)real_size));
}

static void test_d(Ctx& X) {
    const RawFile real(X.xf_real);
    FILE_STORAGE_INFO si{};
    const bool q = GetFileInformationByHandleEx(real.h, FileStorageInfo, &si, sizeof si) != 0;
    FILE_ALIGNMENT_INFO ai{};
    const bool qa = GetFileInformationByHandleEx(real.h, FileAlignmentInfo, &ai, sizeof ai) != 0;
    report("D1 the file's volume: 4096 is a multiple of the logical sector; reads of whole 4096-byte units into 4096-aligned memory are legal",
           q && si.LogicalBytesPerSector > 0 && 4096 % si.LogicalBytesPerSector == 0,
           strf("(logical %lu, physical for atomicity %lu, physical for performance %lu, device alignment mask %lu%s)", si.LogicalBytesPerSector,
                si.PhysicalBytesPerSectorForAtomicity, si.PhysicalBytesPerSectorForPerformance, qa ? ai.AlignmentRequirement : 0xFFFFFFFFul, qa ? "" : " [not queried]"));
    // every record offset and the record size are multiples of 4096 (so of any sector size that divides 4096)
    report("D2 record offsets and size are multiples of 4096", XF_DATA0 % 4096 == 0 && X.rec % 4096 == 0 && real.size() == XF_DATA0 + (u64)X.locs.size() * X.cfg.n_experts * X.rec,
           strf("(%zu ordinals x %d records of %zu bytes)", X.locs.size(), X.cfg.n_experts, X.rec));
}

// A: all experts, both conversions
static void test_sweep(Ctx& X) {
    const int n_all = (int)X.locs.size() * X.cfg.n_experts;
    const int NT = 4;
    std::atomic<int> next{0};
    std::atomic<u64> bad_to{0}, bad_from{0}, n255{0}, done{0};
    CpuExperts cpu(X.cfg, 1);
    const i64 t0 = now_ticks();
    auto job = [&] {
        const RawFile real(X.xf_real);
        std::vector<std::unique_ptr<RawFile>> sh;
        for (int s = 0; s < X.ck.n_shards(); s++) sh.emplace_back(new RawFile(X.ck.shard_path(s)));
        const size_t rec = X.rec;
        u8* a = (u8*)VirtualAlloc(nullptr, 4 * (rec + 8192), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        u8 *span = a, *file = a + (rec + 8192), *conv = a + 2 * (rec + 8192), *back = a + 3 * (rec + 8192);
        for (;;) {
            const int g = next.fetch_add(1);
            if (g >= n_all) break;
            const ExpertLoc& l = X.loc(g);
            const u64 a0 = l.offset & ~4095ull, a1 = (l.offset + rec + 4095) & ~4095ull;
            if (sh[(size_t)l.shard]->read(a0, span, (u32)(a1 - a0)) < (l.offset - a0) + rec) die("t_xfadv: sweep: short shard read of expert %d", g);
            const u8* can = span + (l.offset - a0);
            if (real.read(XF_DATA0 + (u64)g * rec, file, (u32)rec) != rec) die("t_xfadv: sweep: short file read of record %d", g);
            n255 += cpu.to_record(can, conv, false);
            if (memcmp(conv, file, rec) != 0) bad_to++;
            cpu.from_record(file, back);
            if (memcmp(back, can, rec) != 0) bad_from++;
            done++;
        }
        VirtualFree(a, 0, MEM_RELEASE);
    };
    std::vector<std::thread> th;
    for (int t = 0; t < NT; t++) th.emplace_back(job);
    for (auto& t : th) t.join();
    const double sec = ms_of(now_ticks() - t0) / 1e3;
    report("A1 every expert: to_record(shard bytes) == file record", bad_to.load() == 0 && done.load() == (u64)n_all,
           strf("(%llu experts, %llu differ, %llu scale bytes 255; %.1f GB in %.1f s)", (unsigned long long)done.load(), (unsigned long long)bad_to.load(),
                (unsigned long long)n255.load(), (double)n_all * (double)X.rec * 2 / 1e9, sec));
    report("A2 every expert: from_record(file record) == shard bytes (what the VRAM fill and the refill upload)", bad_from.load() == 0,
           strf("(%llu differ)", (unsigned long long)bad_from.load()));
}

// P: raw read times, interleaved, experts never read twice
static void test_probe(Ctx& X) {
    const size_t rec = X.rec;
    const RawFile real(X.xf_real);
    const RawFile realov(X.xf_real, FILE_FLAG_OVERLAPPED);
    u8* b = (u8*)VirtualAlloc(nullptr, rec + 8192, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    VirtualLock(b, rec + 8192);
    const int n_all = X.cfg.n_moe * X.cfg.n_experts, N = 150;
    Rnd g(31337);
    std::vector<int> ids = distinct(g, 0, n_all, 4 * N);
    std::vector<double> t_f1, t_f12, t_s1, t_f4;
    HANDLE evs[12];
    for (auto& e : evs) e = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    auto pieces = [&](int gid, int np) {
        OVERLAPPED ov[12];
        const u32 sectors = (u32)(rec / 4096), per = (sectors + (u32)np - 1) / (u32)np * 4096;
        int n = 0;
        const u64 off = XF_DATA0 + (u64)gid * rec;
        const i64 t0 = now_ticks();
        for (u32 o = 0; o < rec; o += per, n++) {
            memset(&ov[n], 0, sizeof(OVERLAPPED));
            ov[n].Offset = (DWORD)((off + o) & 0xFFFFFFFFull);
            ov[n].OffsetHigh = (DWORD)((off + o) >> 32);
            ResetEvent(evs[n]);
            ov[n].hEvent = evs[n];
            if (!ReadFile(realov.h, b + o, std::min<u32>(per, (u32)rec - o), nullptr, &ov[n]) && GetLastError() != ERROR_IO_PENDING) die("t_xfadv: probe read");
        }
        for (int i = 0; i < n; i++) { DWORD got = 0; if (!GetOverlappedResult(realov.h, &ov[i], &got, TRUE)) die("t_xfadv: probe wait"); }
        return ms_of(now_ticks() - t0);
    };
    for (int i = 0; i < N; i++) {
        { const i64 t0 = now_ticks(); real.read(XF_DATA0 + (u64)ids[(size_t)4 * i] * rec, b, (u32)rec); t_f1.push_back(ms_of(now_ticks() - t0)); }
        { const ExpertLoc& l = X.loc(ids[(size_t)4 * i + 1]); const u64 a0 = l.offset & ~4095ull, a1 = (l.offset + rec + 4095) & ~4095ull;
          const i64 t0 = now_ticks(); X.shards[(size_t)l.shard]->read(a0, b, (u32)(a1 - a0)); t_s1.push_back(ms_of(now_ticks() - t0)); }
        t_f12.push_back(pieces(ids[(size_t)4 * i + 2], 12));
        t_f4.push_back(pieces(ids[(size_t)4 * i + 3], 4));
    }
    auto med = [](std::vector<double> v, double q) { std::sort(v.begin(), v.end()); return v[(size_t)((double)(v.size() - 1) * q)]; };
    printf("PROBE (n = %d each, interleaved, cold, one at a time; ms median / p10 / p90):\n", N);
    printf("  file record, 1 synchronous read   %.3f / %.3f / %.3f\n", med(t_f1, 0.5), med(t_f1, 0.1), med(t_f1, 0.9));
    printf("  shard span (817 sectors), 1 read  %.3f / %.3f / %.3f\n", med(t_s1, 0.5), med(t_s1, 0.1), med(t_s1, 0.9));
    printf("  file record, 4 concurrent pieces  %.3f / %.3f / %.3f\n", med(t_f4, 0.5), med(t_f4, 0.1), med(t_f4, 0.9));
    printf("  file record, 12 concurrent pieces %.3f / %.3f / %.3f\n", med(t_f12, 0.5), med(t_f12, 0.1), med(t_f12, 0.9));
    printf("  (3,342,336 bytes at the drive's 4.5-6 GB/s sequential rate would be 0.56-0.74 ms)\n");
    for (auto& e : evs) CloseHandle(e);
    VirtualFree(b, 0, MEM_RELEASE);
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 2) { fprintf(stderr, "usage: t_xfadv <scratch dir> [--xf PATH] [--sweep] [--probe] [--no-tiers]\n"); return 2; }
    const char* ckd = getenv("NC_CKPT");
    const char* root = getenv("NC_ROOT");
    std::string xf = root ? std::string(root) + "\\data\\experts.ncx" : std::string();
    bool sweep = false, probe = false, tiers = true, copies = false;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--xf") && i + 1 < argc) xf = argv[++i];
        else if (!strcmp(argv[i], "--sweep")) sweep = true;
        else if (!strcmp(argv[i], "--probe")) probe = true;
        else if (!strcmp(argv[i], "--no-tiers")) tiers = false;
        else if (!strcmp(argv[i], "--make-copies")) copies = true;
        else die("t_xfadv: unknown argument %s", argv[i]);
    }
    if (xf.empty()) die("t_xfadv: no expert file (set NC_ROOT or pass --xf)");
    Ctx X(Checkpoint::open(ckd && *ckd ? ckd : "<NC_CKPT not set>"));
    X.xf_real = xf;
    X.dir = argv[1];
    for (auto& ch : X.dir) if (ch == '/') ch = '\\';
    CreateDirectoryW(W(X.dir).c_str(), nullptr);
    printf("t_xfadv: checkpoint %d shards, %d + %d ordinals x %d experts of %zu bytes; file %s; scratch %s\n", X.ck.n_shards(), X.cfg.n_moe,
           X.cfg.has_mtp ? 1 : 0, X.cfg.n_experts, X.rec, X.xf_real.c_str(), X.dir.c_str());
    if (X.rec != 3342336) die("t_xfadv: written for the Nano record size");
    if (copies) {
        const RawFile real(X.xf_real);
        make_copy(X, real, X.dir + "\\xfadv_keep_sparse.ncx", 24, true, true);
        make_copy(X, real, X.dir + "\\xfadv_keep_trunc.ncx", 24, false, false);
        printf("copies written: xfadv_keep_sparse.ncx, xfadv_keep_trunc.ncx\n");
        return 0;
    }
    test_d(X);
    if (tiers) { test_b(X); test_c(X); }
    if (sweep) test_sweep(X);
    if (probe) test_probe(X);
    printf("%d checks, %d failed\n%s\n", g_checks, g_fails, g_fails ? "ALL: FAIL" : "ALL: PASS");
    return g_fails ? 1 : 0;
}
