// xf_expfile.cpp — builds, verifies, describes and benchmarks the derived expert-record file (docs/EXPFILE.md).
//
//   xf_expfile build  [--out F] [--subset lab300] [--budget-s S] [--batch B] [--throttle-ms T] [--die-after N]
//   xf_expfile verify --against-shards [--file F] [--ords a-b] [--ref-every N]
//   xf_expfile verify --checksums      [--file F]
//   xf_expfile info   [--file F] [--no-ckpt] [--dump-header OUT]
//   xf_expfile bench  [--file F] [--n N] [--seed S]
//   xf_expfile poke   --file F --offset O            (test only: flips one bit; refuses any file outside build\xf\)
//   xf_expfile selftest                              (XXH64 vectors, probe agreement of to_record and ek::convert_expert)
//
// Converts with CpuExperts::to_record compiled from src/ (the engine's own code), never with a
// re-implementation. The file is only ever opened unbuffered (FILE_FLAG_NO_BUFFERING; writes also WRITE_THROUGH).
// Exit codes: 0 ok, 1 error, 3 the file is not complete (build: budget reached, run again; verify: only the records
// marked done were checked), 4 verification found a difference.
//
// Build: & .\build.ps1 xf_expfile -> build\xf_expfile.exe (or tools\expfile\build.ps1 -> build\xf\, with t_expfile)
#define NOMINMAX
#include <windows.h>
#include <bcrypt.h>

#include "cpu/cpuexp.h"
#include "cpu/expert_kernel.h"
#include "load/ckpt.h"
#include "load/dense.h"
#include "../../src/expfile/expfile.h"

#include <algorithm>
#include <cstdarg>
#include <ctime>

using namespace nc;
namespace xf = nc::expfile;
using xf::Entry;
using xf::Header;
using xf::SECTOR;

static const char* TOOL_ID = "xf_expfile 1";

// ------------------------------------------------------------------------------------------------ small utilities
static i64 qpc() { LARGE_INTEGER t; QueryPerformanceCounter(&t); return t.QuadPart; }
static double qfreq() { static double f = [] { LARGE_INTEGER x; QueryPerformanceFrequency(&x); return (double)x.QuadPart; }(); return f; }
static double sec_of(i64 d) { return (double)d / qfreq(); }

static std::wstring widen(const std::string& s) {
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
    std::wstring w((size_t)n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), w.data(), n);
    for (auto& c : w) if (c == L'/') c = L'\\';
    if (w.size() >= 240 && w[1] == L':') w = L"\\\\?\\" + w;
    return w;
}
static std::wstring full_path(const std::string& p) {
    std::wstring w = widen(p);
    wchar_t buf[2048];
    DWORD n = GetFullPathNameW(w.c_str(), 2048, buf, nullptr);
    if (!n || n >= 2048) die("GetFullPathName(%s) failed", p.c_str());
    std::wstring r(buf, n);
    for (auto& c : r) c = (wchar_t)towlower(c);
    return r;
}

static u8* valloc(size_t n) {
    u8* p = (u8*)VirtualAlloc(nullptr, n ? n : 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!p) die("VirtualAlloc(%zu) failed: %lu", n, GetLastError());
    return p;
}
static void vfree(void* p) { if (p) VirtualFree(p, 0, MEM_RELEASE); }

static std::string root_dir() {
    const char* r = getenv("NC_ROOT");
    return r ? r : "<NC_ROOT not set>";
}
static std::string default_file() { return root_dir() + "/data/experts.ncx"; }

struct Args {
    std::vector<std::string> v;
    bool has(const char* k) const { return std::find(v.begin(), v.end(), k) != v.end(); }
    std::string get(const char* k, const std::string& d = "") const {
        for (size_t i = 0; i + 1 < v.size(); i++) if (v[i] == k) return v[i + 1];
        return d;
    }
    double num(const char* k, double d) const { std::string s = get(k); return s.empty() ? d : atof(s.c_str()); }
};

static std::string sha256_hex(const void* p, size_t n) {
    BCRYPT_ALG_HANDLE alg = nullptr;
    BCRYPT_HASH_HANDLE hh = nullptr;
    u8 out[32];
    if (BCryptOpenAlgorithmProvider(&alg, BCRYPT_SHA256_ALGORITHM, nullptr, 0) != 0) die("BCrypt SHA-256 unavailable");
    if (BCryptCreateHash(alg, &hh, nullptr, 0, nullptr, 0, 0) != 0) die("BCryptCreateHash failed");
    BCryptHashData(hh, (PUCHAR)p, (ULONG)n, 0);
    BCryptFinishHash(hh, out, 32, 0);
    BCryptDestroyHash(hh);
    BCryptCloseAlgorithmProvider(alg, 0);
    std::string s;
    for (u8 b : out) s += strf("%02x", b);
    return s;
}

// ------------------------------------------------------------------------------------------------ checkpoint context
struct Rng {                                                 // a small fixed-seed generator (test subsets)
    u64 s;
    explicit Rng(u64 seed) : s(seed * 0x9E3779B97F4A7C15ull + 1) {}
    u64 next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    int below(int n) { return (int)(next() % (u64)n); }
};

struct Ctx {
    Checkpoint ck;
    ModelConfig cfg;
    int n_ord = 0, n_trunk = 0, n_exp = 0;
    size_t rec = 0, stride = 0;
    std::vector<ExpertLoc> loc;                              // by global id
    std::vector<HANDLE> sh;                                  // unbuffered overlapped shard handles
    CpuExperts* cpu = nullptr;
    xf::Identity id;
    u64 probe = 0;

    explicit Ctx(bool need_cpu = true) : ck(Checkpoint::open(getenv("NC_CKPT") ? getenv("NC_CKPT") : "<NC_CKPT not set>")) {
        cfg = ck.cfg;
        n_trunk = cfg.n_moe;
        n_ord = cfg.n_moe + (cfg.has_mtp ? 1 : 0);
        n_exp = cfg.n_experts;
        rec = expert_bytes(cfg);
        stride = (size_t)xf::round_sector(rec);
        for (int o = 0; o < n_ord; o++) {
            std::vector<ExpertLoc> l = expert_locs(ck, o);
            if ((int)l.size() != n_exp) die("expert_locs(%d): %zu entries", o, l.size());
            for (auto& x : l) {
                if (x.offset + rec > ck.shard_size(x.shard)) die("expert range outside its shard");
                loc.push_back(x);
            }
        }
        for (int s = 0; s < ck.n_shards(); s++) {
            HANDLE h = CreateFileW(widen(ck.shard_path(s)).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                   FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
            if (h == INVALID_HANDLE_VALUE) die("cannot open shard %d unbuffered (error %lu)", s, GetLastError());
            sh.push_back(h);
        }
        id = xf::checkpoint_identity(ck);
        if (need_cpu) {
            cpu = new CpuExperts(cfg, 1);                    // one thread: the converter needs no pool
            if (!cpu->fast()) die("the CPU kernel's fast path is not selected: records would be canonical copies");
            if (cpu->record_bytes() != rec || rec != ek::RECORD_BYTES) die("record size mismatch");
            probe = xf::layout_probe(*cpu);
        }
    }
    ~Ctx() {
        for (HANDLE h : sh) CloseHandle(h);
        delete cpu;
    }
    std::vector<u32> records(bool partial) const {           // global id of record i
        std::vector<u32> g;
        if (!partial) {
            for (int i = 0; i < n_ord * n_exp; i++) g.push_back((u32)i);
            return g;
        }
        // lab300: a fixed set of 300 experts (ordinals 2,7,12,17,22,26 x 50, Rng(1801))
        const int ords[6] = {2, 7, 12, 17, 22, 26};
        Rng r(1801);
        for (int o : ords) {
            std::vector<int> perm(n_exp);
            for (int i = 0; i < n_exp; i++) perm[i] = i;
            for (int i = n_exp - 1; i > 0; i--) std::swap(perm[i], perm[r.below(i + 1)]);
            std::vector<int> pick(perm.begin(), perm.begin() + 50);
            std::sort(pick.begin(), pick.end());
            for (int e : pick) g.push_back((u32)(o * n_exp + e));
        }
        return g;
    }
    Header make_header(bool partial, u64 n_records) const {
        Header h{};
        memcpy(h.magic, xf::MAGIC, 8);
        h.format_version = xf::FORMAT_VERSION;
        h.endian = xf::ENDIAN_MARK;
        h.header_bytes = xf::HEADER_BYTES;
        h.kind = partial ? xf::KIND_PARTIAL : xf::KIND_FULL;
        h.state = xf::STATE_BUILDING;
        h.layout_version = xf::RECORD_LAYOUT_VERSION;
        h.layout_probe = probe;
        h.ident_full = id.full;
        h.ident_layout = id.layout;
        h.n_ord = (u32)n_ord;
        h.n_trunk_ord = (u32)n_trunk;
        h.n_experts = (u32)n_exp;
        h.latent = (u32)cfg.latent;
        h.hidden = (u32)cfg.exp_hidden;
        h.hash_algo = xf::HASH_XXH64;
        h.record_bytes = rec;
        h.record_stride = stride;
        h.n_records = n_records;
        h.table_offset = xf::HEADER_BYTES;
        h.entry_bytes = xf::ENTRY_BYTES;
        h.data_offset = xf::data_offset_for(n_records);
        h.file_bytes = h.data_offset + n_records * stride;
        snprintf(h.tool, sizeof h.tool, "%s", TOOL_ID);
        h.header_hash = xf::header_hash(h);
        return h;
    }
};

// One shard read of a whole expert into a staging buffer.
struct SReq {
    OVERLAPPED ov{};
    HANDLE ev = nullptr;
    u8* stage = nullptr;
    u32 skew = 0, len = 0;
    int g = -1;
};
static void sreq_start(const Ctx& c, SReq& q, int g) {
    const ExpertLoc& L = c.loc[(size_t)g];
    const u64 a0 = L.offset & ~(SECTOR - 1), a1 = xf::round_sector(L.offset + c.rec);
    q.g = g;
    q.skew = (u32)(L.offset - a0);
    q.len = (u32)(a1 - a0);
    memset(&q.ov, 0, sizeof q.ov);
    q.ov.Offset = (DWORD)(a0 & 0xFFFFFFFF);
    q.ov.OffsetHigh = (DWORD)(a0 >> 32);
    ResetEvent(q.ev);
    q.ov.hEvent = q.ev;
    if (!ReadFile(c.sh[(size_t)L.shard], q.stage, q.len, nullptr, &q.ov) && GetLastError() != ERROR_IO_PENDING)
        die("ReadFile shard %d offset %llu failed: %lu", L.shard, (unsigned long long)a0, GetLastError());
}
static void sreq_wait(const Ctx& c, SReq& q) {
    DWORD got = 0;
    const ExpertLoc& L = c.loc[(size_t)q.g];
    if (!GetOverlappedResult(c.sh[(size_t)L.shard], &q.ov, &got, TRUE)) die("shard read of expert %d failed: %lu", q.g, GetLastError());
    if ((u64)got < (u64)q.skew + c.rec) die("short shard read of expert %d: %lu bytes", q.g, got);
}

// Async file I/O on one handle (event-based)
struct FReq {
    OVERLAPPED ov{};
    HANDLE ev = nullptr;
    bool busy = false;
    u32 len = 0;
    i64 t0 = 0;
};
static void freq_start(HANDLE h, FReq& q, bool write, u64 off, void* buf, u32 len) {
    memset(&q.ov, 0, sizeof q.ov);
    q.ov.Offset = (DWORD)(off & 0xFFFFFFFF);
    q.ov.OffsetHigh = (DWORD)(off >> 32);
    ResetEvent(q.ev);
    q.ov.hEvent = q.ev;
    q.len = len;
    q.t0 = qpc();
    const BOOL ok = write ? WriteFile(h, buf, len, nullptr, &q.ov) : ReadFile(h, buf, len, nullptr, &q.ov);
    if (!ok && GetLastError() != ERROR_IO_PENDING) die("%s at %llu (%u bytes) failed: %lu", write ? "WriteFile" : "ReadFile", (unsigned long long)off, len, GetLastError());
    q.busy = true;
}
static void freq_wait(HANDLE h, FReq& q, const char* what) {
    if (!q.busy) return;
    DWORD got = 0;
    if (!GetOverlappedResult(h, &q.ov, &got, TRUE)) die("%s failed: %lu", what, GetLastError());
    if (got != q.len) die("%s: %lu of %u bytes", what, got, q.len);
    q.busy = false;
}

static HANDLE open_file(const std::string& path, bool write, bool create) {
    const DWORD acc = GENERIC_READ | (write ? GENERIC_WRITE : 0);
    const DWORD flags = FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | (write ? FILE_FLAG_WRITE_THROUGH : 0);
    return CreateFileW(widen(path).c_str(), acc, write ? 0 : FILE_SHARE_READ, nullptr, create ? CREATE_NEW : OPEN_EXISTING, flags, nullptr);
}

// The head (header sector + table, data_offset bytes) of a file, read unbuffered into an aligned buffer.
struct Head {
    u8* buf = nullptr;
    size_t bytes = 0;
    Header& h() { return *(Header*)buf; }
    Entry* table() { return (Entry*)(buf + xf::HEADER_BYTES); }
    ~Head() { vfree(buf); }
};
static bool read_head(HANDLE f, Head& hd, std::string* why) {
    u8* s = valloc(SECTOR);
    u32 got = 0;
    if (!xf::read_at(f, 0, s, (u32)SECTOR, &got) || got != SECTOR) { vfree(s); *why = "cannot read the header sector"; return false; }
    Header h0 = *(Header*)s;
    vfree(s);
    if (memcmp(h0.magic, xf::MAGIC, 8) || h0.header_hash != xf::header_hash(h0)) { *why = "bad magic or header checksum"; return false; }
    if (h0.data_offset != xf::data_offset_for(h0.n_records) || h0.data_offset > (64ull << 20)) { *why = "bad data offset"; return false; }
    hd.bytes = (size_t)h0.data_offset;
    hd.buf = valloc(hd.bytes);
    if (!xf::read_at(f, 0, hd.buf, (u32)hd.bytes, &got) || got != hd.bytes) { *why = "cannot read the record table"; return false; }
    return true;
}
static u64 table_bytes(const Header& h) { return h.n_records * xf::ENTRY_BYTES; }

// ------------------------------------------------------------------------------------------------ selftest
static int cmd_selftest() {
    struct V { const char* s; u64 h; };
    // reference values of XXH64 with seed 0 (xxHash documentation / python-xxhash examples)
    const V vec[] = {{"", 0xEF46DB3751D8E999ull}, {"a", 0xD24EC4F1A98C6E5Bull}, {"abc", 0x44BC2CF5AD770999ull},
                     {"Nobody inspects the spammish repetition", 0xFBCEA83C8A378BF1ull}};
    int bad = 0;
    for (const V& v : vec) {
        const u64 h = xf::xxh64(v.s, strlen(v.s));
        printf("xxh64(\"%s\") = %016llx expected %016llx %s\n", v.s, (unsigned long long)h, (unsigned long long)v.h, h == v.h ? "ok" : "MISMATCH");
        bad += h != v.h;
    }
    Checkpoint ck = Checkpoint::open(getenv("NC_CKPT") ? getenv("NC_CKPT") : "<NC_CKPT not set>");
    CpuExperts cpu(ck.cfg, 1);
    const size_t n = cpu.record_bytes();
    u8* can = valloc(n); u8* r1 = valloc(n); u8* r2 = valloc(n); u8* r3 = valloc(n);
    xf::make_probe_canonical(can, n);
    const size_t b1 = cpu.to_record(can, r1, false);
    cpu.to_record(can, r2, true);
    ek::Canonical cc{can, can + ek::CANON_W1_NIB, can + ek::CANON_W1_NIB + ek::CANON_W1_SCALE,
                     can + ek::CANON_W1_NIB + ek::CANON_W1_SCALE + ek::CANON_W2_NIB};
    const size_t b3 = ek::convert_expert(cc, r3);
    const bool same12 = memcmp(r1, r2, n) == 0, same13 = memcmp(r1, r3, n) == 0;
    printf("probe: to_record cached == streaming: %s ; to_record == ek::convert_expert (scalar reference): %s ; 255-bytes %zu / %zu\n",
           same12 ? "yes" : "NO", same13 ? "yes" : "NO", b1, b3);
    printf("layout probe hash %016llx (layout version %u)\n", (unsigned long long)xf::xxh64(r1, n), xf::RECORD_LAYOUT_VERSION);
    bad += !same12 + !same13;
    vfree(can); vfree(r1); vfree(r2); vfree(r3);
    printf("selftest: %s\n", bad ? "FAILED" : "ok");
    return bad ? 4 : 0;
}

// ------------------------------------------------------------------------------------------------ build
static int cmd_build(const Args& a) {
    const std::string path = a.get("--out", default_file());
    const bool partial = a.get("--subset") == "lab300";
    if (!a.get("--subset").empty() && !partial) die("--subset: only 'lab300' is known");
    const double budget = a.num("--budget-s", 1e9);
    const int B = (int)a.num("--batch", 32);
    const int throttle = (int)a.num("--throttle-ms", 0);
    const long long die_after = (long long)a.num("--die-after", -1);
    if (B < 1 || B > 64) die("--batch out of range");
    Timer wall;
    Ctx c;
    const std::vector<u32> gs = c.records(partial);
    const u64 N = gs.size();
    Header want = c.make_header(partial, N);
    printf("build %s: %s file, %llu records of %zu bytes, data at %llu, file %llu bytes (%.2f GB)\n", path.c_str(), partial ? "PARTIAL (lab300)" : "FULL",
           (unsigned long long)N, c.rec, (unsigned long long)want.data_offset, (unsigned long long)want.file_bytes, want.file_bytes / 1e9);
    printf("identity full %016llx layout %016llx ; layout version %u probe %016llx\n", (unsigned long long)c.id.full, (unsigned long long)c.id.layout,
           xf::RECORD_LAYOUT_VERSION, (unsigned long long)c.probe);

    // ---- open or create
    HANDLE f = open_file(path, true, false);
    Head hd;
    bool fresh = false;
    if (f == INVALID_HANDLE_VALUE) {
        if (GetLastError() != ERROR_FILE_NOT_FOUND) die("cannot open %s (error %lu)", path.c_str(), GetLastError());
        // free space: the file plus 60 GB must fit
        std::wstring fp = full_path(path);
        std::wstring dir = fp.substr(0, fp.find_last_of(L'\\') + 1);
        ULARGE_INTEGER avail{}, tot{}, fr{};
        if (!GetDiskFreeSpaceExW(dir.c_str(), &avail, &tot, &fr)) die("GetDiskFreeSpaceEx failed (%lu); does the folder exist?", GetLastError());
        const u64 need = want.file_bytes + 60ull * 1000 * 1000 * 1000;
        printf("free space %.1f GB, need %.1f GB (file + 60 GB)\n", avail.QuadPart / 1e9, need / 1e9);
        if (avail.QuadPart < need) die("refusing to start: not enough free space");
        f = open_file(path, true, true);
        if (f == INVALID_HANDLE_VALUE) die("cannot create %s (error %lu)", path.c_str(), GetLastError());
        FILE_END_OF_FILE_INFO eof;
        eof.EndOfFile.QuadPart = (LONGLONG)want.file_bytes;
        if (!SetFileInformationByHandle(f, FileEndOfFileInfo, &eof, sizeof eof)) die("cannot size the file (error %lu)", GetLastError());
        hd.bytes = (size_t)want.data_offset;
        hd.buf = valloc(hd.bytes);
        memset(hd.buf, 0, hd.bytes);
        hd.h() = want;
        if (!xf::write_at(f, 0, hd.buf, (u32)hd.bytes)) die("cannot write the head (error %lu)", GetLastError());
        fresh = true;
    } else {
        std::string why;
        if (!read_head(f, hd, &why)) die("%s exists but is not a readable expert file (%s): delete it to rebuild", path.c_str(), why.c_str());
        // (review) a file that lost or gained bytes is never resumed nor reported "already complete"
        LARGE_INTEGER sz0;
        if (!GetFileSizeEx(f, &sz0) || (u64)sz0.QuadPart != hd.h().file_bytes)
            die("%s is %lld bytes on disk but its header says %llu (truncated or extended): delete it to rebuild", path.c_str(), sz0.QuadPart,
                (unsigned long long)hd.h().file_bytes);
        Header h = hd.h();
        Header w2 = want;
        // everything but state / table hash / completion / counts / hash must be equal
        h.state = w2.state; h.table_hash = w2.table_hash; h.complete_time = w2.complete_time; h.n_scale255 = w2.n_scale255;
        h.header_hash = w2.header_hash;
        if (memcmp(&h, &w2, sizeof h) != 0)
            die("%s was created for another checkpoint, converter or geometry (identity %016llx, probe %016llx, %llu records): delete it to rebuild",
                path.c_str(), (unsigned long long)hd.h().ident_full, (unsigned long long)hd.h().layout_probe, (unsigned long long)hd.h().n_records);
        if (hd.h().state == xf::STATE_COMPLETE) {
            printf("already complete: nothing to do\n");
            CloseHandle(f);
            return 0;
        }
        if (hd.h().state != xf::STATE_BUILDING) die("unknown state %08x", hd.h().state);
    }
    Entry* T = hd.table();
    // entries that claim DONE must be well-formed and describe the right expert
    u64 done0 = 0;
    for (u64 i = 0; i < N; i++) {
        Entry& e = T[i];
        if (e.state == xf::ENTRY_DONE) {
            if (e.check != xf::entry_check(e) || e.g != gs[i]) die("table entry %llu is corrupt: delete the file to rebuild", (unsigned long long)i);
            done0++;
        } else if (e.state != 0) die("table entry %llu has an unknown state", (unsigned long long)i);
    }
    printf("%s: %llu of %llu records already written and checksummed (skipped)\n", fresh ? "created" : "resumed", (unsigned long long)done0,
           (unsigned long long)N);

    // ---- buffers
    std::vector<SReq> rq((size_t)B);
    const size_t stage_one = c.stride + SECTOR;
    u8* stage = valloc(stage_one * B);
    for (int j = 0; j < B; j++) { rq[j].stage = stage + stage_one * j; rq[j].ev = CreateEventW(nullptr, TRUE, FALSE, nullptr); }
    u8* rb[2] = {valloc(c.stride * B), valloc(c.stride * B)};
    FReq wq[2];
    wq[0].ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    wq[1].ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    struct Pend { u64 i0 = 0; int n = 0; u64 hash[64]; u32 n255[64]; } pend[2];
    bool has_pend[2] = {false, false};

    auto commit = [&](int b) {                              // the write of buffer b is complete: its entries become DONE
        if (!has_pend[b]) return;
        Pend& p = pend[b];
        for (int j = 0; j < p.n; j++) {
            Entry& e = T[p.i0 + j];
            e = Entry{};
            e.hash = p.hash[j];
            e.g = gs[p.i0 + j];
            e.n255 = p.n255[j];
            e.state = xf::ENTRY_DONE;
            e.check = xf::entry_check(e);
        }
        const u64 b0 = xf::HEADER_BYTES + p.i0 * xf::ENTRY_BYTES, b1 = b0 + (u64)p.n * xf::ENTRY_BYTES;
        const u64 s0 = b0 & ~(SECTOR - 1), s1 = xf::round_sector(b1);
        if (!xf::write_at(f, s0, hd.buf + s0, (u32)(s1 - s0))) die("cannot write the record table (error %lu)", GetLastError());
        has_pend[b] = false;
    };

    // ---- the loop: read a run of consecutive pending records, convert, write; commit the previous write's entries
    u64 i = 0, written = 0, n255_total = 0;
    double t_read = 0, t_conv = 0, t_wwait = 0, t_wissue = 0;
    u64 bytes_read = 0;
    int cur = 0;
    bool stopped = false;
    const i64 t_loop = qpc();
    i64 t_ord = qpc();
    u64 w_ord = 0;
    int last_ord = -1;
    while (i < N) {
        while (i < N && T[i].state == xf::ENTRY_DONE) i++;
        if (i >= N) break;
        int n = 0;
        while (n < B && i + n < N && T[i + n].state != xf::ENTRY_DONE) n++;
        // read
        i64 t0 = qpc();
        for (int j = 0; j < n; j++) sreq_start(c, rq[j], (int)gs[i + j]);
        for (int j = 0; j < n; j++) { sreq_wait(c, rq[j]); bytes_read += rq[j].len; }
        i64 t1 = qpc();
        t_read += sec_of(t1 - t0);
        // the buffer `cur` was last written two batches ago and that write was waited for before the previous one started
        Pend& p = pend[cur];
        p.i0 = i;
        p.n = n;
        for (int j = 0; j < n; j++) {
            u8* dst = rb[cur] + c.stride * j;
            p.n255[j] = (u32)c.cpu->to_record(rq[j].stage + rq[j].skew, dst, true);    // the engine's miss path (streaming stores)
            if (c.stride > c.rec) memset(dst + c.rec, 0, c.stride - c.rec);
            p.hash[j] = xf::xxh64(dst, c.rec);
            if (p.n255[j]) {
                const int g = (int)gs[i + j];
                printf("WARNING: expert %d (ordinal %d, expert %d) has %u scale byte(s) equal to 255 (2^128): the engine refuses it; recorded in its table entry\n",
                       g, g / c.n_exp, g % c.n_exp, p.n255[j]);
            }
            n255_total += p.n255[j];
        }
        i64 t2 = qpc();
        t_conv += sec_of(t2 - t1);
        // one write in flight at a time (sequential extension of the valid data length): wait for the previous one
        const int prev = cur ^ 1;
        freq_wait(f, wq[prev], "record write");
        commit(prev);
        i64 t3 = qpc();
        t_wwait += sec_of(t3 - t2);
        // NTFS performs a non-cached write that extends the valid data length synchronously: WriteFile returns when the
        // data is on the device, so this is where the write time shows up
        freq_start(f, wq[cur], true, want.data_offset + i * c.stride, rb[cur], (u32)(c.stride * n));
        t_wissue += sec_of(qpc() - t3);
        has_pend[cur] = true;
        written += n;
        w_ord += n;
        if (die_after >= 0 && (long long)written >= die_after) {
            printf("--die-after %lld: terminating the process with a write in flight and its table entries not committed\n", die_after);
            fflush(stdout);
            TerminateProcess(GetCurrentProcess(), 99);
        }
        const int ord = (int)(gs[i + n - 1] / (u32)c.n_exp);
        i += n;
        cur ^= 1;
        if (ord != last_ord && last_ord >= 0) {
            const double s = sec_of(qpc() - t_ord);
            printf("  ordinal %2d done: %llu records in %.1f s (%.2f GB/s through the pipeline), elapsed %.1f s\n", last_ord, (unsigned long long)w_ord,
                   s, w_ord * (double)c.stride / s / 1e9, wall.sec());
            fflush(stdout);
            t_ord = qpc();
            w_ord = 0;
        }
        last_ord = ord;
        if (throttle > 0) Sleep((DWORD)throttle);
        if (wall.sec() > budget) { stopped = true; break; }
    }
    for (int b : {cur ^ 1, cur}) { freq_wait(f, wq[b], "record write"); commit(b); }
    const double loop_s = sec_of(qpc() - t_loop);
    if (!FlushFileBuffers(f)) die("FlushFileBuffers failed (%lu)", GetLastError());
    printf("this run: %llu records written (%.2f GB) in %.1f s: %.2f GB/s sustained through the pipeline ; shard reads %.2f GB in %.1f s busy, "
           "conversion+hash %.1f s, inside WriteFile %.1f s (write rate %.2f GB/s), waiting for writes + table commits %.1f s\n",
           (unsigned long long)written, written * (double)c.stride / 1e9, loop_s, loop_s > 0 ? written * (double)c.stride / loop_s / 1e9 : 0.0,
           bytes_read / 1e9, t_read, t_conv, t_wissue, t_wissue > 0 ? written * (double)c.stride / t_wissue / 1e9 : 0.0, t_wwait);
    printf("scale bytes equal to 255 in this run: %llu\n", (unsigned long long)n255_total);

    u64 done = 0, n255_all = 0;
    for (u64 k = 0; k < N; k++) if (T[k].state == xf::ENTRY_DONE) { done++; n255_all += T[k].n255; }
    if (done < N) {
        printf("INCOMPLETE: %llu of %llu records done%s: run build again to resume\n", (unsigned long long)done, (unsigned long long)N,
               stopped ? " (time budget reached)" : "");
        CloseHandle(f);
        return 3;
    }
    // ---- completion: table hash, then the header with the COMPLETE state, written last
    Header& h = hd.h();
    h.table_hash = xf::xxh64(T, table_bytes(h));
    h.complete_time = (u64)time(nullptr);
    h.n_scale255 = n255_all;
    h.state = xf::STATE_COMPLETE;
    h.header_hash = xf::header_hash(h);
    if (!xf::write_at(f, 0, hd.buf, (u32)SECTOR)) die("cannot write the final header (error %lu)", GetLastError());
    if (!FlushFileBuffers(f)) die("FlushFileBuffers failed (%lu)", GetLastError());
    CloseHandle(f);
    printf("COMPLETE: %llu records, scale bytes 255: %llu ; header sector SHA-256 %s ; total %.1f s\n", (unsigned long long)N,
           (unsigned long long)n255_all, sha256_hex(hd.buf, SECTOR).c_str(), wall.sec());
    return 0;
}

// ------------------------------------------------------------------------------------------------ verify
static bool parse_range(const std::string& s, int& a, int& b) {
    if (s.empty()) return false;
    size_t d = s.find('-');
    a = atoi(s.c_str());
    b = d == std::string::npos ? a : atoi(s.c_str() + d + 1);
    return true;
}

static int cmd_verify_shards(const Args& a) {
    const std::string path = a.get("--file", default_file());
    const int ref_every = (int)a.num("--ref-every", 16);
    const int B = 16;
    Timer wall;
    Ctx c;
    HANDLE f = open_file(path, false, false);
    if (f == INVALID_HANDLE_VALUE) die("cannot open %s (error %lu)", path.c_str(), GetLastError());
    Head hd;
    std::string why;
    if (!read_head(f, hd, &why)) die("%s: %s", path.c_str(), why.c_str());
    const Header& H = hd.h();
    const bool partial = H.kind == xf::KIND_PARTIAL;
    const std::vector<u32> gs = c.records(partial);
    int bad_hdr = 0;
    auto chk = [&](bool ok, const char* what) { if (!ok) { printf("HEADER MISMATCH: %s\n", what); bad_hdr++; } };
    chk(H.n_records == gs.size(), "record count");
    chk(H.ident_full == c.id.full && H.ident_layout == c.id.layout, "checkpoint identity");
    chk(H.layout_version == xf::RECORD_LAYOUT_VERSION && H.layout_probe == c.probe, "record layout version / probe");
    chk(H.record_bytes == c.rec && H.record_stride == c.stride && H.n_experts == (u32)c.n_exp && H.n_ord == (u32)c.n_ord, "geometry");
    LARGE_INTEGER sz;
    GetFileSizeEx(f, &sz);
    chk((u64)sz.QuadPart == H.file_bytes, "file size");
    if (H.state == xf::STATE_COMPLETE) chk(H.table_hash == xf::xxh64(hd.table(), table_bytes(H)), "table hash");
    else printf("note: the file is NOT complete (state %08x); only records marked done are compared\n", H.state);
    int o0 = 0, o1 = c.n_ord - 1;
    parse_range(a.get("--ords"), o0, o1);
    printf("verify --against-shards %s: ordinals %d-%d, %s file, reference converter every %d records\n", path.c_str(), o0, o1,
           partial ? "partial" : "full", ref_every);

    std::vector<SReq> rq((size_t)B);
    const size_t stage_one = c.stride + SECTOR;
    u8* stage = valloc(stage_one * B);
    for (int j = 0; j < B; j++) { rq[j].stage = stage + stage_one * j; rq[j].ev = CreateEventW(nullptr, TRUE, FALSE, nullptr); }
    u8* fb = valloc(c.stride * B);
    u8* conv = valloc(c.stride);
    u8* ref = valloc(c.stride);
    FReq fr;
    fr.ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    u64 compared = 0, identical = 0, hash_ok = 0, not_done = 0, ref_n = 0, ref_ok = 0, n255 = 0;
    u64 bytes = 0;
    std::vector<std::string> errs;
    const Entry* T = hd.table();
    u64 i = 0;
    const u64 N = gs.size();
    while (i < N) {
        const int o = (int)(gs[i] / (u32)c.n_exp);
        if (o < o0 || o > o1) { i++; continue; }
        int n = 0;
        while (n < B && i + n < N && (int)(gs[i + n] / (u32)c.n_exp) == o) n++;
        freq_start(f, fr, false, H.data_offset + i * c.stride, fb, (u32)(c.stride * n));
        for (int j = 0; j < n; j++) sreq_start(c, rq[j], (int)gs[i + j]);
        freq_wait(f, fr, "file read");
        for (int j = 0; j < n; j++) sreq_wait(c, rq[j]);
        bytes += 2ull * c.stride * n;
        for (int j = 0; j < n; j++) {
            const u64 k = i + j;
            const Entry& e = T[k];
            const u8* fr_rec = fb + c.stride * j;
            if (e.state != xf::ENTRY_DONE) { not_done++; continue; }
            compared++;
            // the normal path: shard bytes -> to_record (cached stores here; the build used streaming stores)
            const u32 nb = (u32)c.cpu->to_record(rq[j].stage + rq[j].skew, conv, false);
            const bool same = memcmp(conv, fr_rec, c.rec) == 0;
            const bool pad0 = c.stride == c.rec || std::all_of(fr_rec + c.rec, fr_rec + c.stride, [](u8 x) { return x == 0; });
            identical += same && pad0;
            const bool hok = xf::xxh64(fr_rec, c.rec) == e.hash && e.check == xf::entry_check(e) && e.g == gs[k] && e.n255 == nb;
            hash_ok += hok;
            n255 += nb;
            if (!same || !pad0 || !hok) {
                size_t first = 0;
                while (first < c.rec && conv[first] == fr_rec[first]) first++;
                errs.push_back(strf("record %llu (expert %u): bytes %s (first difference at %zu), checksum/entry %s", (unsigned long long)k, gs[k],
                                    same ? "equal" : "DIFFER", first, hok ? "ok" : "MISMATCH"));
            }
            if (ref_every > 0 && k % (u64)ref_every == 0) {      // independent converter: the scalar ek::convert_expert
                const u8* s = rq[j].stage + rq[j].skew;
                ek::Canonical cc{s, s + ek::CANON_W1_NIB, s + ek::CANON_W1_NIB + ek::CANON_W1_SCALE,
                                 s + ek::CANON_W1_NIB + ek::CANON_W1_SCALE + ek::CANON_W2_NIB};
                ek::convert_expert(cc, ref);
                ref_n++;
                ref_ok += memcmp(ref, fr_rec, c.rec) == 0;
            }
        }
        i += n;
        if (o != (int)(gs[i < N ? i : N - 1] / (u32)c.n_exp) || i >= N) {
            printf("  ordinal %2d: compared %llu so far, identical %llu, elapsed %.1f s\n", o, (unsigned long long)compared, (unsigned long long)identical,
                   wall.sec());
            fflush(stdout);
        }
    }
    CloseHandle(f);
    const double s = wall.sec();
    for (size_t k = 0; k < errs.size() && k < 20; k++) printf("DIFF %s\n", errs[k].c_str());
    printf("RESULT verify --against-shards ordinals %d-%d: %llu records compared, %llu byte-identical to shard+to_record, %llu checksums/entries ok, "
           "%llu not done ; reference converter ek::convert_expert %llu/%llu identical ; scale bytes 255: %llu ; header checks failed: %d ; "
           "%.1f GB read in %.1f s (%.2f GB/s)\n",
           o0, o1, (unsigned long long)compared, (unsigned long long)identical, (unsigned long long)hash_ok, (unsigned long long)not_done,
           (unsigned long long)ref_ok, (unsigned long long)ref_n, (unsigned long long)n255, bad_hdr, bytes / 1e9, s, bytes / 1e9 / s);
    // (review) an incomplete file is never reported as "VERIFY OK" with exit 0; a complete file with an entry that is not done fails
    const bool complete = H.state == xf::STATE_COMPLETE;
    const bool ok = bad_hdr == 0 && identical == compared && hash_ok == compared && ref_ok == ref_n && (!complete || not_done == 0);
    printf("%s\n", !ok ? "VERIFY FAILED" : complete ? "VERIFY OK" : "INCOMPLETE FILE (the records marked done are identical): not usable, run build again");
    return !ok ? 4 : complete ? 0 : 3;
}

static int cmd_verify_checksums(const Args& a) {
    const std::string path = a.get("--file", default_file());
    Timer wall;
    HANDLE f = open_file(path, false, false);
    if (f == INVALID_HANDLE_VALUE) die("cannot open %s (error %lu)", path.c_str(), GetLastError());
    Head hd;
    std::string why;
    if (!read_head(f, hd, &why)) { printf("VERIFY FAILED: %s\n", why.c_str()); return 4; }
    const Header& H = hd.h();
    const Entry* T = hd.table();
    int bad = 0;
    LARGE_INTEGER sz;
    GetFileSizeEx(f, &sz);
    if ((u64)sz.QuadPart != H.file_bytes) { printf("file size %lld, header says %llu\n", sz.QuadPart, (unsigned long long)H.file_bytes); bad++; }
    if (H.state == xf::STATE_COMPLETE && H.table_hash != xf::xxh64(T, table_bytes(H))) { printf("table hash mismatch\n"); bad++; }
    if (H.state != xf::STATE_COMPLETE) printf("note: file not complete; only records marked done are checked\n");
    const int B = 32;
    const size_t st = (size_t)H.record_stride;
    u8* buf[2] = {valloc(st * B), valloc(st * B)};
    FReq fr[2];
    fr[0].ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    fr[1].ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    u64 checked = 0, ok = 0, skipped = 0, bytes = 0;
    std::vector<u64> badrec;
    const u64 N = H.n_records;
    u64 next = 0;
    int nb[2] = {0, 0};
    u64 base[2] = {0, 0};
    auto issue = [&](int b) {
        if (next >= N) { nb[b] = 0; return; }
        nb[b] = (int)std::min<u64>(B, N - next);
        base[b] = next;
        freq_start(f, fr[b], false, H.data_offset + next * st, buf[b], (u32)(st * nb[b]));
        next += nb[b];
    };
    issue(0);
    issue(1);
    for (int b = 0;; b ^= 1) {
        if (!nb[b]) break;
        freq_wait(f, fr[b], "file read");
        bytes += st * nb[b];
        for (int j = 0; j < nb[b]; j++) {
            const Entry& e = T[base[b] + j];
            if (e.state != xf::ENTRY_DONE) { skipped++; continue; }
            checked++;
            const bool good = e.check == xf::entry_check(e) && xf::xxh64(buf[b] + st * j, (size_t)H.record_bytes) == e.hash &&
                              (H.kind != xf::KIND_FULL || e.g == (u32)(base[b] + j));      // (review) full file: entry i describes expert i
            ok += good;
            if (!good) badrec.push_back(base[b] + j);
        }
        issue(b);
    }
    CloseHandle(f);
    for (size_t k = 0; k < badrec.size() && k < 20; k++) printf("BAD record %llu\n", (unsigned long long)badrec[k]);
    const double s = wall.sec();
    printf("RESULT verify --checksums: %llu records checked, %llu ok, %llu not done ; header/table problems %d ; %.1f GB in %.1f s (%.2f GB/s)\n",
           (unsigned long long)checked, (unsigned long long)ok, (unsigned long long)skipped, bad, bytes / 1e9, s, bytes / 1e9 / s);
    // (review) an incomplete file is never reported as "VERIFY OK" with exit 0; a complete file with an entry that is not done fails
    const bool complete = H.state == xf::STATE_COMPLETE;
    const bool good = bad == 0 && ok == checked && (!complete || skipped == 0);
    printf("%s\n", !good ? "VERIFY FAILED" : complete ? "VERIFY OK" : "INCOMPLETE FILE (the records marked done match their checksums): not usable, run build again");
    return !good ? 4 : complete ? 0 : 3;
}

// ------------------------------------------------------------------------------------------------ info
static int cmd_info(const Args& a) {
    const std::string path = a.get("--file", default_file());
    HANDLE f = open_file(path, false, false);
    if (f == INVALID_HANDLE_VALUE) die("cannot open %s (error %lu)", path.c_str(), GetLastError());
    Head hd;
    std::string why;
    if (!read_head(f, hd, &why)) die("%s: %s", path.c_str(), why.c_str());
    const Header& H = hd.h();
    LARGE_INTEGER sz;
    GetFileSizeEx(f, &sz);
    u64 done = 0;
    for (u64 i = 0; i < H.n_records; i++) done += hd.table()[i].state == xf::ENTRY_DONE;
    const bool tab_ok = xf::xxh64(hd.table(), table_bytes(H)) == H.table_hash;
    printf("file            %s (%lld bytes on disk, header says %llu)\n", path.c_str(), sz.QuadPart, (unsigned long long)H.file_bytes);
    printf("format          version %u, %s, header hash ok, tool \"%s\"\n", H.format_version, H.kind == xf::KIND_FULL ? "FULL" : "PARTIAL (test)", H.tool);
    printf("state           %s ; %llu of %llu records done ; table hash %s\n", H.state == xf::STATE_COMPLETE ? "COMPLETE" : "BUILDING (incomplete)",
           (unsigned long long)done, (unsigned long long)H.n_records, H.state == xf::STATE_COMPLETE ? (tab_ok ? "ok" : "MISMATCH") : "(not set yet)");
    printf("record layout   version %u, probe %016llx\n", H.layout_version, (unsigned long long)H.layout_probe);
    printf("identity        full %016llx, layout %016llx\n", (unsigned long long)H.ident_full, (unsigned long long)H.ident_layout);
    printf("geometry        %u ordinals (%u trunk + %u MTP) x %u experts, latent %u, hidden %u, record %llu B, stride %llu B\n", H.n_ord, H.n_trunk_ord,
           H.n_ord - H.n_trunk_ord, H.n_experts, H.latent, H.hidden, (unsigned long long)H.record_bytes, (unsigned long long)H.record_stride);
    printf("offsets         table %llu (%u B entries), data %llu, record i at data + i * stride\n", (unsigned long long)H.table_offset, H.entry_bytes,
           (unsigned long long)H.data_offset);
    printf("scale bytes 255 %llu ; completed at unix %llu\n", (unsigned long long)H.n_scale255, (unsigned long long)H.complete_time);
    printf("header SHA-256  %s\n", sha256_hex(hd.buf, SECTOR).c_str());
    if (!a.get("--dump-header").empty()) {
        HANDLE o = CreateFileW(widen(a.get("--dump-header")).c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
        if (o == INVALID_HANDLE_VALUE || !xf::write_at(o, 0, hd.buf, (u32)SECTOR)) die("cannot write %s", a.get("--dump-header").c_str());
        CloseHandle(o);
        printf("header sector written to %s\n", a.get("--dump-header").c_str());
    }
    CloseHandle(f);
    if (!a.has("--no-ckpt")) {
        Ctx c(true);
        printf("this checkpoint identity full %016llx layout %016llx -> %s ; this converter probe %016llx -> %s\n", (unsigned long long)c.id.full,
               (unsigned long long)c.id.layout, c.id.full == H.ident_full && c.id.layout == H.ident_layout ? "MATCH" : "DIFFERENT",
               (unsigned long long)c.probe, c.probe == H.layout_probe ? "MATCH" : "DIFFERENT");
    }
    return 0;
}

// ------------------------------------------------------------------------------------------------ bench
static int cmd_bench(const Args& a) {
    const std::string path = a.get("--file", default_file());
    const int NR = (int)a.num("--n", 60);
    const u64 seed = (u64)a.num("--seed", 1);
    HANDLE f = open_file(path, false, false);
    if (f == INVALID_HANDLE_VALUE) die("cannot open %s (error %lu)", path.c_str(), GetLastError());
    Head hd;
    std::string why;
    if (!read_head(f, hd, &why)) die("%s: %s", path.c_str(), why.c_str());
    const Header H = hd.h();
    if (H.state != xf::STATE_COMPLETE) die("bench needs a complete file");
    if ((u64)NR * 17 > H.n_records) die("--n %d needs %d distinct records, the file has %llu", NR, NR * 17, (unsigned long long)H.n_records);
    HANDLE port = CreateIoCompletionPort(f, nullptr, 1, 0);
    if (!port) die("CreateIoCompletionPort failed (%lu)", GetLastError());
    const size_t st = (size_t)H.record_stride;
    u8* buf = valloc(st * 10);                              // 10 page-aligned slots, stride = 816 pages, like the arena
    if ((uintptr_t)buf & 4095) die("buffer not page aligned");
    struct R { OVERLAPPED ov; int slot; i64 t1; };
    std::vector<R> rs(10);
    Rng g(seed);
    std::vector<u8> used((size_t)H.n_records, 0);
    auto pick = [&] { for (;;) { u64 k = g.next() % H.n_records; if (!used[(size_t)k]) { used[(size_t)k] = 1; return k; } } };
    const int BS[4] = {1, 2, 4, 10};
    std::vector<double> lat[4], tot[4];
    u64 verified = 0, vok = 0;
    printf("bench %s: cold unbuffered reads of random records (never the same record twice) into page-aligned slots, completion port\n", path.c_str());
    for (int r = 0; r < NR; r++)
        for (int bi = 0; bi < 4; bi++) {
            const int Bn = BS[bi];
            std::vector<u64> ks;
            for (int j = 0; j < Bn; j++) ks.push_back(pick());
            const i64 t0 = qpc();
            for (int j = 0; j < Bn; j++) {
                memset(&rs[j].ov, 0, sizeof(OVERLAPPED));
                const u64 off = H.data_offset + ks[j] * st;
                rs[j].ov.Offset = (DWORD)(off & 0xFFFFFFFF);
                rs[j].ov.OffsetHigh = (DWORD)(off >> 32);
                rs[j].slot = j;
                if (!ReadFile(f, buf + st * j, (DWORD)st, nullptr, &rs[j].ov) && GetLastError() != ERROR_IO_PENDING) die("ReadFile failed %lu", GetLastError());
            }
            for (int j = 0; j < Bn; j++) {
                DWORD n = 0; ULONG_PTR key = 0; OVERLAPPED* ov = nullptr;
                if (!GetQueuedCompletionStatus(port, &n, &key, &ov, INFINITE) || n != st) die("bench read failed %lu", GetLastError());
                ((R*)ov)->t1 = qpc();
            }
            const i64 t2 = qpc();
            for (int j = 0; j < Bn; j++) lat[bi].push_back(sec_of(rs[j].t1 - t0) * 1e3);
            tot[bi].push_back(sec_of(t2 - t0) * 1e3);
            if (r % 10 == 0)                                // correctness of what landed in the slots (outside the timing)
                for (int j = 0; j < Bn; j++) { verified++; vok += xf::xxh64(buf + st * j, (size_t)H.record_bytes) == hd.table()[ks[j]].hash; }
            Sleep(2);
        }
    auto q = [](std::vector<double> v, double p) { std::sort(v.begin(), v.end()); return v[(size_t)std::min<double>(v.size() - 1, p * v.size())]; };
    for (int bi = 0; bi < 4; bi++)
        printf("RESULT burst %2d: per-record completion median %.3f ms p90 %.3f ms ; whole burst median %.3f ms p90 %.3f ms (%.3f ms per record) ; %zu bursts\n",
               BS[bi], q(lat[bi], 0.5), q(lat[bi], 0.9), q(tot[bi], 0.5), q(tot[bi], 0.9), q(tot[bi], 0.5) / BS[bi], tot[bi].size());
    printf("records checked against their checksum after the bench reads: %llu / %llu ok\n", (unsigned long long)vok, (unsigned long long)verified);
    CloseHandle(f);
    CloseHandle(port);
    return vok == verified ? 0 : 4;
}

// ------------------------------------------------------------------------------------------------ poke (tests only)
static int cmd_poke(const Args& a) {
    const std::string path = a.get("--file");
    const u64 off = (u64)atoll(a.get("--offset", "-1").c_str());
    if (path.empty() || a.get("--offset").empty()) die("poke --file F --offset O");
    const std::wstring fp = full_path(path), allowed = full_path(root_dir() + "/build/xf") + L"\\";
    if (fp.compare(0, allowed.size(), allowed) != 0) die("poke only modifies files under build\\xf\\ (refusing %s)", path.c_str());
    HANDLE f = CreateFileW(widen(path).c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING,
                           FILE_FLAG_NO_BUFFERING | FILE_FLAG_WRITE_THROUGH | FILE_FLAG_OVERLAPPED, nullptr);
    if (f == INVALID_HANDLE_VALUE) die("cannot open %s", path.c_str());
    u8* s = valloc(SECTOR);
    const u64 s0 = off & ~(SECTOR - 1);
    if (!xf::read_at(f, s0, s, (u32)SECTOR)) die("read failed");
    s[off - s0] ^= 0x01;
    if (!xf::write_at(f, s0, s, (u32)SECTOR)) die("write failed");
    CloseHandle(f);
    printf("flipped bit 0 of byte %llu of %s\n", (unsigned long long)off, path.c_str());
    return 0;
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 1 << 16);
    Args a;
    for (int i = 2; i < argc; i++) a.v.push_back(argv[i]);
    const std::string cmd = argc >= 2 ? argv[1] : "";
    if (cmd == "build") return cmd_build(a);
    if (cmd == "verify" && a.has("--against-shards")) return cmd_verify_shards(a);
    if (cmd == "verify" && a.has("--checksums")) return cmd_verify_checksums(a);
    if (cmd == "info") return cmd_info(a);
    if (cmd == "bench") return cmd_bench(a);
    if (cmd == "poke") return cmd_poke(a);
    if (cmd == "selftest") return cmd_selftest();
    fprintf(stderr, "usage: xf_expfile build|verify --against-shards|verify --checksums|info|bench|poke|selftest [options] (see the source header)\n");
    return 2;
}
