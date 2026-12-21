// xf_expfile2.cpp — builds, verifies, describes and benchmarks the second expert file data/experts2.ncx (compact
// records, docs/EXPFILE.md "Version 2 file"), encoded from the first expert file data/experts.ncx (read-only).
// Build: & .\build.ps1 xf_expfile2 -> build\xf_expfile2.exe. The model folder comes from NC_CKPT (build, verify, open,
// bench: the first file is checked against the checkpoint); NC_ROOT gives the default file paths (default: the current
// folder); selftest needs neither.
//
//   xf_expfile2 build   [--out F] [--src F] [--budget-s S] [--classes K] [--subset N]   resumable; exit 3 = run again
//   xf_expfile2 verify  [--file F] [--src F] [--from G] [--to G] [--inputs K] [--threads T] [--real FILE]
//   xf_expfile2 info    [--file F]
//   xf_expfile2 bench   --real FILE [--src F] [--ords a,b,..] [--tokens N] [--passes P] [--threads T] [--cx-spf 0|1] [--cx-touch 0|1] [--cx-pf B]
//   xf_expfile2 open    [--file F] [--allow-partial] [--spot N] [--seed S]       the reader's checks + spot check
//   xf_expfile2 sizes   --out F [--file F]                                       u32 length, n_live, class per record
//   xf_expfile2 poke    --file F --offset O [--xor X]                            tests: flips bits of one byte (files under build\ only)
//   xf_expfile2 selftest
// --real FILE (optional for verify, required for bench): real MoE inputs and their routed experts, int32 n_ord, n_tok,
// 768, k, then n_ord x n_tok x 768 f32 inputs and n_ord x n_tok x k int32 expert ids.
//
// The compact-record kernel exists for AVX-512 only (src/cpu/compact_avx512.h). On a processor without it, or with
// NC_CPU_KERNEL=avx2, verify runs every check but the comparison of the two fast kernels (it says so in one line, and the
// exit code is that of the other checks); bench refuses to run.
//
// Every file is opened unbuffered (FILE_FLAG_NO_BUFFERING; writes also WRITE_THROUGH). The source file is opened with
// the version-1 reader (all its checks) and never written. Exit codes: 0 ok, 1 error (or unknown command), 3 build not
// complete (budget reached: run again), 4 verification found a difference, or verify / open refused the file (a build
// that did not finish, a partial test file without --allow-partial, built from another source file, a failed spot check).
#define NOMINMAX
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <thread>
#include <vector>

#include "common/cpudispatch.h"
#include "cpu/canon.h"
#include "cpu/compact.h"
#include "cpu/expert_kernel.h"
#include "expfile/expfile.h"
#include "expfile/expfile2.h"
#include "load/ckpt.h"
#include "load/dense.h"

using namespace nc;
namespace xf = nc::expfile;
namespace x2 = nc::expfile2;
using u8 = uint8_t;
using u32 = uint32_t;
using u64 = uint64_t;

static const char* TOOL_ID = "xf_expfile2 1 / compact layout 1";

static double now_s() { static LARGE_INTEGER f = [] { LARGE_INTEGER x; QueryPerformanceFrequency(&x); return x; }(); LARGE_INTEGER t; QueryPerformanceCounter(&t); return (double)t.QuadPart / (double)f.QuadPart; }
static u8* valloc(size_t n) { u8* p = (u8*)VirtualAlloc(nullptr, n ? n : 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE); if (!p) die("VirtualAlloc(%zu) failed: %lu", n, GetLastError()); return p; }
static void vfree(void* p) { if (p) VirtualFree(p, 0, MEM_RELEASE); }
static std::string root_dir() { const char* r = getenv("NC_ROOT"); return r ? r : "."; }
static std::wstring widen(const std::string& s) {
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
    std::wstring w((size_t)n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), w.data(), n);
    for (auto& c : w) if (c == L'/') c = L'\\';
    return w;
}

struct Args {
    std::vector<std::string> v;
    bool has(const char* k) const { return std::find(v.begin(), v.end(), k) != v.end(); }
    std::string get(const char* k, const std::string& d = "") const { for (size_t i = 0; i + 1 < v.size(); i++) if (v[i] == k) return v[i + 1]; return d; }
    double num(const char* k, double d) const { std::string s = get(k); return s.empty() ? d : atof(s.c_str()); }
};

// ------------------------------------------------------------------------------------------------ source (version 1)
struct Source {
    Checkpoint ck;
    xf::File f1;
    xf::Identity id;
    int n_ord = 0, n_trunk = 0, n_exp = 0;
    explicit Source(const std::string& path) : ck(Checkpoint::open(getenv("NC_CKPT") ? getenv("NC_CKPT") : die_ckpt())) {
        const ModelConfig& c = ck.cfg;
        n_trunk = c.n_moe;
        n_ord = c.n_moe + (c.has_mtp ? 1 : 0);
        n_exp = c.n_experts;
        if (c.latent != cx::NI || c.exp_hidden != cx::NH || expert_bytes(c) != cx::RAW_BYTES) die("not the Nano geometry: compact records are Nano-only");
        id = xf::checkpoint_identity(ck);
        // the version-1 layout probe: XXH64 of the converter's output on the probe record (ek::convert_expert is the
        // converter's scalar twin, proven byte-identical by xf_expfile selftest and t_cpuexp)
        std::vector<u8> can(cx::RAW_BYTES), rec(cx::RAW_BYTES);
        xf::make_probe_canonical(can.data(), can.size());
        ek::convert_expert({can.data(), can.data() + ek::CANON_W1_NIB, can.data() + ek::CANON_W1_NIB + ek::CANON_W1_SCALE,
                            can.data() + ek::CANON_W1_NIB + ek::CANON_W1_SCALE + ek::CANON_W2_NIB}, rec.data());
        xf::Expect w{id.full, true, (u32)n_ord, (u32)n_exp, (u32)c.latent, (u32)c.exp_hidden, cx::RAW_BYTES, xf::RECORD_LAYOUT_VERSION, xf::xxh64(rec.data(), rec.size())};
        std::string why;
        if (!f1.open(path, w, &why)) die("source file %s refused: %s", path.c_str(), why.c_str());
        if (!f1.spot_check(6, (u64)time(nullptr), &why)) die("source file %s: spot check failed: %s", path.c_str(), why.c_str());
    }
    static const char* die_ckpt() { die("set NC_CKPT (the model folder)"); }
    x2::Expect expect2() const {
        x2::Expect e;
        e.ident = id.full; e.n_ord = (u32)n_ord; e.n_experts = (u32)n_exp; e.latent = cx::NI; e.hidden = cx::NH; e.raw_record_bytes = cx::RAW_BYTES;
        e.layout_version = cx::LAYOUT_VERSION; e.layout_probe = x2::compact_probe();
        return e;
    }
};

// async unbuffered read of one version-1 record
struct RReq {
    OVERLAPPED ov{};
    HANDLE ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    u8* buf = nullptr;
    u32 len = 0;
    bool busy = false;
    ~RReq() { CloseHandle(ev); }
};
static void rstart(HANDLE h, RReq& q, u64 off, u32 len) {
    memset(&q.ov, 0, sizeof q.ov);
    q.ov.Offset = (DWORD)off; q.ov.OffsetHigh = (DWORD)(off >> 32);
    ResetEvent(q.ev); q.ov.hEvent = q.ev; q.len = len;
    if (!ReadFile(h, q.buf, len, nullptr, &q.ov) && GetLastError() != ERROR_IO_PENDING) die("ReadFile at %llu failed: %lu", (unsigned long long)off, GetLastError());
    q.busy = true;
}
static void rwait(HANDLE h, RReq& q) {
    DWORD got = 0;
    if (!GetOverlappedResult(h, &q.ov, &got, TRUE) || got != q.len) die("read failed (%lu of %u bytes, error %lu)", got, q.len, GetLastError());
    q.busy = false;
}

// ------------------------------------------------------------------------------------------------ build
static int cmd_build(const Args& a) {
    const std::string out = a.get("--out", root_dir() + "/data/experts2.ncx");
    const std::string src = a.get("--src", root_dir() + "/data/experts.ncx");
    const double budget = a.num("--budget-s", 170);
    const int k_classes = (int)a.num("--classes", 4);
    const int subset = (int)a.num("--subset", 0);                 // test: only the first N records, PARTIAL file
    if (k_classes < 1 || k_classes > x2::MAX_CLASSES) die("--classes must be 1..8");
    const double t0 = now_s();
    Source S(src);
    const u64 n_rec = subset > 0 ? (u64)subset : (u64)S.n_ord * S.n_exp;
    const u64 dofs = x2::data_offset_for(n_rec), slot_max = x2::round_sector(cx::MAX_BYTES), bound = dofs + n_rec * slot_max;
    const u64 probe = x2::compact_probe();
    if (!probe) die("encoder probe failed");
    HANDLE f = CreateFileW(widen(out).c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING,
                           FILE_FLAG_NO_BUFFERING | FILE_FLAG_WRITE_THROUGH | FILE_FLAG_OVERLAPPED, nullptr);
    u8* head = valloc(dofs);
    x2::Header& H = *(x2::Header*)head;
    x2::Entry* T = (x2::Entry*)(head + x2::HEADER_BYTES);
    if (f == INVALID_HANDLE_VALUE) {
        if (GetLastError() != ERROR_FILE_NOT_FOUND) die("cannot open %s (error %lu)", out.c_str(), GetLastError());
        ULARGE_INTEGER freeb;
        std::string dir = out.substr(0, out.find_last_of("/\\") + 1);
        if (!GetDiskFreeSpaceExW(widen(dir).c_str(), &freeb, nullptr, nullptr)) die("cannot query the free disk space");
        if (freeb.QuadPart < bound + 60ull * 1000000000ull) die("not enough free disk space: %.1f GB free, %.1f GB needed + 60 GB margin", freeb.QuadPart / 1e9, bound / 1e9);
        f = CreateFileW(widen(out).c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_FLAG_NO_BUFFERING | FILE_FLAG_WRITE_THROUGH | FILE_FLAG_OVERLAPPED, nullptr);
        if (f == INVALID_HANDLE_VALUE) die("cannot create %s (error %lu)", out.c_str(), GetLastError());
        FILE_END_OF_FILE_INFO eof; eof.EndOfFile.QuadPart = (LONGLONG)bound;
        if (!SetFileInformationByHandle(f, FileEndOfFileInfo, &eof, sizeof eof)) die("cannot reserve %llu bytes (error %lu)", (unsigned long long)bound, GetLastError());
        memset(head, 0, dofs);
        memcpy(H.magic, x2::MAGIC, 8);
        H.format_version = x2::FORMAT_VERSION; H.endian = x2::ENDIAN_MARK; H.header_bytes = x2::HEADER_BYTES;
        H.kind = subset > 0 ? x2::KIND_PARTIAL : x2::KIND_FULL; H.state = x2::STATE_BUILDING; H.layout_version = cx::LAYOUT_VERSION;
        H.layout_probe = probe; H.ident_full = S.id.full; H.ident_layout = S.id.layout;
        H.n_ord = (u32)S.n_ord; H.n_trunk_ord = (u32)S.n_trunk; H.n_experts = (u32)S.n_exp; H.latent = cx::NI; H.hidden = cx::NH;
        H.hash_algo = x2::HASH_XXH64; H.raw_record_bytes = cx::RAW_BYTES; H.n_records = n_rec; H.table_offset = x2::HEADER_BYTES;
        H.entry_bytes = x2::ENTRY_BYTES; H.data_offset = dofs;
        H.source_header_hash = S.f1.header().header_hash; H.source_table_hash = S.f1.header().table_hash;
        snprintf(H.tool, sizeof H.tool, "%s", TOOL_ID);
        H.header_hash = x2::header_hash(H);
        if (!xf::write_at(f, 0, head, (u32)dofs)) die("cannot write the head (error %lu)", GetLastError());
        printf("created %s: %llu records, %.2f GB reserved (the exact size is set at completion)\n", out.c_str(), (unsigned long long)n_rec, bound / 1e9);
    } else {
        u32 got = 0;
        if (!xf::read_at(f, 0, head, (u32)dofs, &got) || got != dofs) die("cannot read the head of %s", out.c_str());
        if (memcmp(H.magic, x2::MAGIC, 8) || H.header_hash != x2::header_hash(H)) die("%s: bad magic or header checksum: not resumable", out.c_str());
        if (H.state == x2::STATE_COMPLETE) { printf("%s is already complete\n", out.c_str()); CloseHandle(f); vfree(head); return 0; }
        if (H.state != x2::STATE_BUILDING || H.layout_probe != probe || H.ident_full != S.id.full || H.n_records != n_rec ||
            H.source_header_hash != S.f1.header().header_hash || H.source_table_hash != S.f1.header().table_hash || H.data_offset != dofs)
            die("%s was started by another encoder, for another source or with other parameters: not resumable", out.c_str());
        LARGE_INTEGER sz;
        if (!GetFileSizeEx(f, &sz) || (u64)sz.QuadPart != bound) die("%s: size %lld differs from the reservation: not resumable", out.c_str(), (long long)sz.QuadPart);
    }
    // first record not done; every entry before it must be done and contiguous
    u64 g0 = 0, off = dofs;
    while (g0 < n_rec && T[g0].state == x2::ENTRY_DONE) {
        const x2::Entry& e = T[g0];
        if (e.check != x2::entry_check(e) || e.g != (u32)g0 || e.offset != off) die("entry %llu is inconsistent: not resumable", (unsigned long long)g0);
        off += x2::round_sector(e.length);
        g0++;
    }
    for (u64 g = g0; g < n_rec; g++) if (T[g].state) die("entry %llu is set after the first missing one: not resumable", (unsigned long long)g);
    printf("resuming at record %llu (offset %llu)\n", (unsigned long long)g0, (unsigned long long)off);
    HANDLE h1 = (HANDLE)S.f1.handle();
    RReq rq[2];
    for (auto& q : rq) q.buf = valloc(cx::RAW_BYTES);
    u8* outb[2] = {valloc(slot_max), valloc(slot_max)};
    OVERLAPPED wov[2]{};
    HANDLE wev[2] = {CreateEventW(nullptr, TRUE, FALSE, nullptr), CreateEventW(nullptr, TRUE, FALSE, nullptr)};
    bool wbusy[2] = {false, false};
    u32 wlen[2] = {0, 0};
    u64 wg[2] = {0, 0};
    auto commit = [&](int s) {                                     // wait for write s, then its table sector
        if (!wbusy[s]) return;
        DWORD got = 0;
        if (!GetOverlappedResult(f, &wov[s], &got, TRUE) || got != wlen[s]) die("write of record %llu failed (error %lu)", (unsigned long long)wg[s], GetLastError());
        wbusy[s] = false;
        T[wg[s]].state = x2::ENTRY_DONE;
        T[wg[s]].check = x2::entry_check(T[wg[s]]);
        const u64 eo = x2::HEADER_BYTES + wg[s] * x2::ENTRY_BYTES, s0 = eo & ~(x2::SECTOR - 1), s1 = x2::round_sector(eo + x2::ENTRY_BYTES);
        if (!xf::write_at(f, s0, head + s0, (u32)(s1 - s0))) die("cannot write the table (error %lu)", GetLastError());
    };
    double t_read = 0, t_enc = 0, t_wwait = 0;
    u64 bytes = 0, done = 0, raw_total = 0;
    if (g0 < n_rec) rstart(h1, rq[0], S.f1.offset_g((int)g0), cx::RAW_BYTES);
    int rs = 0, ws = 0;
    bool stopped = false;
    for (u64 g = g0; g < n_rec; g++) {
        double t = now_s();
        rwait(h1, rq[rs]);
        t_read += now_s() - t;
        if (g + 1 < n_rec) rstart(h1, rq[rs ^ 1], S.f1.offset_g((int)(g + 1)), cx::RAW_BYTES);
        t = now_s();
        if (xf::xxh64(rq[rs].buf, cx::RAW_BYTES) != S.f1.stored_hash((int)g)) die("source record %llu does not match its checksum", (unsigned long long)g);
        t = now_s();
        commit(ws);                                                // the buffer we are about to reuse
        t_wwait += now_s() - t;
        t = now_s();
        cx::Info info;
        const size_t len = cx::encode(rq[rs].buf, outb[ws], &info);
        if (!len) die("record %llu has %d scale byte(s) equal to 255", (unsigned long long)g, info.n255);
        const u32 wl = (u32)x2::round_sector(len);
        memset(outb[ws] + len, 0, wl - len);
        x2::Entry& e = T[g];
        memset(&e, 0, sizeof e);
        e.offset = off; e.length = (u32)len; e.g = (u32)g; e.hash = xf::xxh64(outb[ws], len); e.n_live = (u32)info.n_live; e.rec_kind = x2::REC_COMPACT;
        t_enc += now_s() - t;
        memset(&wov[ws], 0, sizeof(OVERLAPPED));
        wov[ws].Offset = (DWORD)off; wov[ws].OffsetHigh = (DWORD)(off >> 32);
        ResetEvent(wev[ws]); wov[ws].hEvent = wev[ws];
        if (!WriteFile(f, outb[ws], wl, nullptr, &wov[ws]) && GetLastError() != ERROR_IO_PENDING) die("WriteFile failed (error %lu)", GetLastError());
        wbusy[ws] = true; wlen[ws] = wl; wg[ws] = g;
        ws ^= 1;
        off += wl; bytes += wl; raw_total += cx::RAW_BYTES; done++;
        rs ^= 1;
        if (now_s() - t0 > budget && g + 1 < n_rec) {
            if (g + 1 < n_rec) rwait(h1, rq[rs]);                  // drain the prefetch read
            stopped = true;
            break;
        }
    }
    commit(ws); commit(ws ^ 1);                                    // the older record first: entries become DONE in index order
    const double el = now_s() - t0;
    printf("encoded %llu records in %.1f s: %.2f GB written (%.2f %% of the source bytes), read wait %.1f s, encode + hash %.1f s, write wait %.1f s, %.3f GB/s\n",
           (unsigned long long)done, el, bytes / 1e9, raw_total ? 100.0 * bytes / raw_total : 0.0, t_read, t_enc, t_wwait, bytes / 1e9 / std::max(1e-9, el));
    int code = 0;
    if (stopped) { printf("budget reached: run again to continue\n"); code = 3; }
    else {
        // completion: size classes, exact size, table, header COMPLETE last
        std::vector<u64> sizes;
        for (u64 g = 0; g < n_rec; g++) sizes.push_back(T[g].length);
        std::vector<u64> cls = x2::best_classes(sizes, k_classes);
        H.n_classes = (u32)cls.size();
        for (size_t c = 0; c < cls.size(); c++) H.class_bytes[c] = cls[c];
        u64 total = 0;
        for (u64 g = 0; g < n_rec; g++) {
            x2::Entry& e = T[g];
            const u64 rs4 = x2::round_sector(e.length);
            int c = 0;
            while (H.class_bytes[c] < rs4) c++;
            e.size_class = (u16)c;
            e.check = x2::entry_check(e);
            H.class_count[c]++;
            total += e.length;
        }
        H.total_record_bytes = total;
        H.file_bytes = off;
        if (!FlushFileBuffers(f)) die("flush failed (error %lu)", GetLastError());
        FILE_END_OF_FILE_INFO eof; eof.EndOfFile.QuadPart = (LONGLONG)off;
        if (!SetFileInformationByHandle(f, FileEndOfFileInfo, &eof, sizeof eof)) die("cannot set the final size (error %lu)", GetLastError());
        if (!xf::write_at(f, x2::HEADER_BYTES, head + x2::HEADER_BYTES, (u32)(dofs - x2::HEADER_BYTES))) die("cannot write the table (error %lu)", GetLastError());
        if (!FlushFileBuffers(f)) die("flush failed (error %lu)", GetLastError());
        H.table_hash = xf::xxh64(T, n_rec * x2::ENTRY_BYTES);
        H.complete_time = (u64)time(nullptr);
        H.state = x2::STATE_COMPLETE;
        H.header_hash = x2::header_hash(H);
        if (!xf::write_at(f, 0, head, x2::HEADER_BYTES)) die("cannot write the final header (error %lu)", GetLastError());
        if (!FlushFileBuffers(f)) die("flush failed (error %lu)", GetLastError());
        printf("COMPLETE: %llu records, %llu bytes of records, file %llu bytes (%.3f GB); classes:", (unsigned long long)n_rec, (unsigned long long)total,
               (unsigned long long)off, off / 1e9);
        for (u32 c = 0; c < H.n_classes; c++) printf(" %llu (%llu)", (unsigned long long)H.class_bytes[c], (unsigned long long)H.class_count[c]);
        printf("\n");
    }
    CloseHandle(f);
    CloseHandle(wev[0]); CloseHandle(wev[1]);
    for (auto& q : rq) vfree(q.buf);
    vfree(outb[0]); vfree(outb[1]); vfree(head);
    return code;
}

// ------------------------------------------------------------------------------------------------ inputs
struct Rng {
    u64 s;
    explicit Rng(u64 seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
    u64 next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    int below(int n) { return (int)(next() % (u64)n); }
    float unif() { return (float)((next() >> 40) * (1.0 / 16777216.0)) * 2.0f - 1.0f; }
};
// adversarial input `kind` (0 random, 1 large, 2 tiny, 3 per-block 2^-140..2^120, 4 specials, 5 all NaN, 6 +-inf, 7 signed
// zeros, 8 positive large, 9 denormal)
static void make_input(int kind, u64 seed, float* x) {
    Rng r(seed);
    for (int i = 0; i < cx::NI; i++) x[i] = r.unif();
    switch (kind) {
    case 1: for (int i = 0; i < cx::NI; i++) x[i] = std::ldexp(x[i], 60); break;
    case 2: for (int i = 0; i < cx::NI; i++) x[i] = std::ldexp(x[i], -100); break;
    case 3: for (int b = 0; b < cx::NB1; b++) { const int e = -140 + r.below(261); for (int i = 0; i < 32; i++) x[32 * b + i] = std::ldexp(x[32 * b + i], e); } break;
    case 4: { const float sp[] = {NAN, INFINITY, -INFINITY, FLT_MAX, -FLT_MAX, 1e-40f, -1e-40f, 0.0f, -0.0f, 1e-45f}; for (int k = 0; k < 40; k++) x[r.below(cx::NI)] = sp[r.below(10)]; break; }
    case 5: for (int i = 0; i < cx::NI; i++) x[i] = NAN; break;
    case 6: for (int i = 0; i < cx::NI; i++) x[i] = ((i >> 5) & 1) ? INFINITY : -INFINITY; break;
    case 7: for (int i = 0; i < cx::NI; i++) x[i] = (i & 1) ? -0.0f : 0.0f; break;
    case 8: for (int i = 0; i < cx::NI; i++) x[i] = std::ldexp(std::fabs(x[i]), 20); break;
    case 9: for (int i = 0; i < cx::NI; i++) x[i] = std::ldexp(x[i], -130); break;
    default: break;
    }
}
struct RealInputs {
    int n_ord = 0, n_tok = 0, k = 0;
    std::vector<float> r;
    std::vector<int> ids;
    bool load(const std::string& p) {
        FILE* f = fopen(p.c_str(), "rb");
        if (!f) return false;
        int hd[4];
        if (fread(hd, 4, 4, f) != 4 || hd[2] != cx::NI) { fclose(f); return false; }
        n_ord = hd[0]; n_tok = hd[1]; k = hd[3];
        r.resize((size_t)n_ord * n_tok * cx::NI); ids.resize((size_t)n_ord * n_tok * k);
        const bool ok = fread(r.data(), 4, r.size(), f) == r.size() && fread(ids.data(), 4, ids.size(), f) == ids.size();
        fclose(f);
        return ok;
    }
    const float* at(int o, int t) const { return r.data() + ((size_t)o * n_tok + t) * cx::NI; }
};

// ------------------------------------------------------------------------------------------------ verify
static int cmd_verify(const Args& a) {
    const std::string file = a.get("--file", root_dir() + "/data/experts2.ncx");
    const std::string src = a.get("--src", root_dir() + "/data/experts.ncx");
    const std::string realp = a.get("--real");
    const int K = (int)a.num("--inputs", 8);
    const int threads = (int)a.num("--threads", 6);
    const double t0 = now_s();
    Source S(src);
    x2::File F;
    std::string why;
    x2::Expect e2 = S.expect2();
    e2.allow_partial = a.has("--allow-partial");
    if (!F.open(file, e2, &why)) { printf("REFUSED: %s\n", why.c_str()); return 4; }
    const x2::Header& H = F.header();
    if (H.source_header_hash != S.f1.header().header_hash || H.source_table_hash != S.f1.header().table_hash) { printf("REFUSED: built from another source file\n"); return 4; }
    const int from = (int)a.num("--from", 0), to = (int)a.num("--to", (double)H.n_records);
    RealInputs R;
    const bool have_real = !realp.empty() && R.load(realp);
    if (!realp.empty() && !have_real) die("cannot read the real inputs %s", realp.c_str());
    // the comparison of the two fast kernels needs the compact-record kernel, which exists for AVX-512 only
    const bool kernels = nc::cpu_use_avx512();
    printf("verify %s records %d..%d against %s (%d inputs per record%s, %d threads)\n", file.c_str(), from, to, src.c_str(), K, have_real ? " incl. 2 real MoE inputs" : "", threads);
    if (!kernels)
        printf("kernel comparison skipped: the compact-record kernel needs AVX-512 (%s); every other check runs\n",
               nc::cpu_has_avx512() ? "NC_CPU_KERNEL=avx2 is set" : "this processor has none");
    ek::Pool::Options eo; eo.leave_first_core = true; eo.spin_us = 2000;
    ek::Pool ekp(eo);
    cx::Pool::Options co; for (int t = 0; t < ekp.threads(); t++) co.masks.push_back(ekp.thread_mask(t)); co.spin_us = 2000;
    cx::Pool cxp(co);
    constexpr int BATCH = 16;
    std::vector<u8*> raw(BATCH), cmp(BATCH);
    for (int i = 0; i < BATCH; i++) { raw[i] = valloc(cx::RAW_BYTES); cmp[i] = valloc(x2::round_sector(cx::MAX_BYTES)); }
    HANDLE h1 = (HANDLE)S.f1.handle(), h2 = (HANDLE)F.handle();
    u64 n_ok = 0, n_full = 0, n_dead_rec = 0, bad = 0, evals = 0, nontrivial = 0, kevals = 0, cevals = 0;
    double t_io = 0, t_canon = 0, t_kern = 0;
    std::vector<int> bad_list;
    for (int g0 = from; g0 < to; g0 += BATCH) {
        const int nb = std::min(BATCH, to - g0);
        double t = now_s();
        {   // read the batch: all requests in flight at once on both files
            std::vector<RReq> q1(nb), q2(nb);
            for (int i = 0; i < nb; i++) { q1[i].buf = raw[i]; q2[i].buf = cmp[i]; rstart(h1, q1[i], S.f1.offset_g(g0 + i), cx::RAW_BYTES); rstart(h2, q2[i], F.offset(g0 + i), F.read_bytes(g0 + i)); }
            for (int i = 0; i < nb; i++) { rwait(h1, q1[i]); rwait(h2, q2[i]); }
        }
        t_io += now_s() - t;
        // checks that need no kernel, and the canonical evaluations, on `threads` threads
        std::vector<int> rec_bad(nb, 0), rec_dead(nb, 0), rec_full(nb, 0), rec_nt(nb, 0);
        std::vector<std::string> rec_why(nb);
        std::atomic<int> next{0};
        t = now_s();
        auto worker = [&]() {
            std::vector<u8> can(cx::RAW_BYTES);
            std::vector<float> x(cx::NI), y0(cx::NO), y1(cx::NO), hh(cx::NH);
            for (int i = next++; i < nb; i = next++) {
                const int g = g0 + i;
                std::string w;
                if (xf::xxh64(raw[i], cx::RAW_BYTES) != S.f1.stored_hash(g)) { rec_bad[i] = 1; rec_why[i] = "source record checksum"; continue; }
                if (!F.check(g, cmp[i], &w)) { rec_bad[i] = 1; rec_why[i] = "record: " + w; continue; }
                cx::RawCheck rc;
                if (!cx::check_against_raw(cmp[i], raw[i], &w, &rc)) { rec_bad[i] = 1; rec_why[i] = "expansion: " + w; continue; }
                rec_dead[i] = rc.n_dead > 0;
                rec_full[i] = rc.full_identity;
                // canonical arithmetic on both forms, every record
                ek::unconvert_expert(raw[i], {can.data(), can.data() + ek::CANON_W1_NIB, can.data() + ek::CANON_W1_NIB + ek::CANON_W1_SCALE,
                                              can.data() + ek::CANON_W1_NIB + ek::CANON_W1_SCALE + ek::CANON_W2_NIB});
                u8 dead[cx::NH];
                cx::dead_units(raw[i], dead);
                const int kinds[6] = {1, 3, 4, 8, 9, 5 + g % 3};
                for (int k = 0; k < 6; k++) {
                    if (k == 0 && have_real && g / 512 < R.n_ord) memcpy(x.data(), R.at(g / 512, g % R.n_tok), sizeof(float) * cx::NI);
                    else make_input(kinds[k], (u64)g * 131 + k, x.data());
                    canon::eval_canonical(can.data(), cx::NI, cx::NH, 16.0f, x.data(), y0.data(), hh.data());
                    cx::eval_canonical(cmp[i], x.data(), y1.data());
                    if (memcmp(y0.data(), y1.data(), sizeof(float) * cx::NO)) { rec_bad[i] = 1; rec_why[i] = "canonical outputs differ"; break; }
                    bool nt = false;
                    for (int j = 0; j < cx::NH; j++) nt |= dead[j] && hh[j] != 0.0f;
                    rec_nt[i] += nt;
                }
            }
        };
        std::vector<std::thread> th;
        for (int i = 0; i < threads; i++) th.emplace_back(worker);
        for (auto& x : th) x.join();
        t_canon += now_s() - t;
        cevals += (u64)nb * 6 * 2;
        // the two fast kernels: the whole batch in one call per input, compact rows against raw rows
        t = now_s();
        std::vector<float> x(cx::NI), ya((size_t)nb * cx::NO), yb((size_t)nb * cx::NO);
        std::vector<float*> oa(nb), ob(nb);
        for (int i = 0; i < nb; i++) { oa[i] = ya.data() + (size_t)i * cx::NO; ob[i] = yb.data() + (size_t)i * cx::NO; }
        for (int k = 0; kernels && k < K; k++) {
            if (k < 2 && have_real) { const int o = (g0 / 512) % R.n_ord; memcpy(x.data(), R.at(o, (g0 / BATCH * 3 + k * 17) % R.n_tok), sizeof(float) * cx::NI); }
            else { static const int kk[8] = {0, 2, 1, 3, 4, 8, 9, 5}; make_input(k == 7 ? 5 + (g0 / BATCH) % 3 : kk[k], (u64)g0 * 977 + k, x.data()); }
            ekp.evaluate_each(x.data(), (const u8* const*)raw.data(), nb, oa.data());
            cxp.evaluate_each(x.data(), (const u8* const*)cmp.data(), nb, ob.data());
            for (int i = 0; i < nb; i++) if (memcmp(oa[i], ob[i], sizeof(float) * cx::NO)) { if (!rec_bad[i]) rec_why[i] = "kernel outputs differ"; rec_bad[i] = 1; }
            kevals += (u64)nb * 2;
        }
        t_kern += now_s() - t;
        for (int i = 0; i < nb; i++) {
            evals += 6;
            nontrivial += (u64)rec_nt[i];
            if (rec_bad[i]) { bad++; bad_list.push_back(g0 + i); if (bad <= 20) printf("DIFFERENCE record %d: %s\n", g0 + i, rec_why[i].c_str()); }
            else { n_ok++; n_full += rec_full[i]; n_dead_rec += rec_dead[i]; }
        }
    }
    const double el = now_s() - t0;
    printf("records %d..%d: %llu ok, %llu different; %llu without dead units (expanded byte for byte to the source record), %llu with dead units "
           "(live bytes identical, dropped columns all zero codes); canonical evaluations %llu (%llu of %llu inputs with a dead unit active), kernel "
           "evaluations %llu%s; %.1f s (I/O %.1f, canonical %.1f, kernels %.1f)\n",
           from, to, (unsigned long long)n_ok, (unsigned long long)bad, (unsigned long long)n_full, (unsigned long long)n_dead_rec, (unsigned long long)cevals,
           (unsigned long long)nontrivial, (unsigned long long)evals, (unsigned long long)kevals, kernels ? "" : " (skipped: no AVX-512 kernel)", el, t_io,
           t_canon, t_kern);
    for (int i = 0; i < BATCH; i++) { vfree(raw[i]); vfree(cmp[i]); }
    if (bad) { printf("VERIFY FAILED\n"); return 4; }
    printf("VERIFY OK\n");
    return 0;
}

// ------------------------------------------------------------------------------------------------ info
static int cmd_info(const Args& a) {
    const std::string file = a.get("--file", root_dir() + "/data/experts2.ncx");
    HANDLE f = CreateFileW(widen(file).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
    if (f == INVALID_HANDLE_VALUE) die("cannot open %s", file.c_str());
    u8* s = valloc(x2::HEADER_BYTES);
    u32 got = 0;
    if (!xf::read_at(f, 0, s, x2::HEADER_BYTES, &got)) die("cannot read the header");
    const x2::Header& H = *(const x2::Header*)s;
    printf("magic %.8s format %u state %s kind %u layout %u probe %016llx (encoder now %016llx)\n", H.magic, H.format_version,
           H.state == x2::STATE_COMPLETE ? "COMPLETE" : H.state == x2::STATE_BUILDING ? "BUILDING" : "?", H.kind, H.layout_version,
           (unsigned long long)H.layout_probe, (unsigned long long)x2::compact_probe());
    printf("identity full %016llx layout %016llx; source header %016llx table %016llx; header hash %s\n", (unsigned long long)H.ident_full,
           (unsigned long long)H.ident_layout, (unsigned long long)H.source_header_hash, (unsigned long long)H.source_table_hash, H.header_hash == x2::header_hash(H) ? "ok" : "BAD");
    printf("records %llu, data at %llu, file %llu bytes, records %llu bytes (%.3f %% of %llu raw bytes)\n", (unsigned long long)H.n_records,
           (unsigned long long)H.data_offset, (unsigned long long)H.file_bytes, (unsigned long long)H.total_record_bytes,
           100.0 * H.total_record_bytes / (double)(H.n_records * H.raw_record_bytes), (unsigned long long)(H.n_records * H.raw_record_bytes));
    for (u32 c = 0; c < H.n_classes; c++) printf("  class %u: %llu bytes, %llu records\n", c, (unsigned long long)H.class_bytes[c], (unsigned long long)H.class_count[c]);
    vfree(s);
    CloseHandle(f);
    return 0;
}

// ------------------------------------------------------------------------------------------------ bench
// Per-expert kernel time, raw records (ek::Pool::evaluate_each) against compact records (cx::Pool::evaluate_each), on the
// REAL routing of the reference dump: for each chosen ordinal, the experts routed to its first N tokens (10 per token)
// with that token's real MoE input. Modes: cold (every token's 10 experts in one call; the set of all tokens' experts is
// larger than the L3 cache, as in a generation), single (one expert per call, every distinct expert once), warm (8
// experts, each called 40 times in a row: L2/L3-resident). Arms: raw (ek on raw records), cx (compact records), cxnp
// (compact, the two-group W1 loop off), cx8 (compact records with every scale unit stored raw: the cost of the decoding).
// Schedules: --interleave 0 (default): one arm after the other in every pass, the order rotating, 30 ms pause between
// arms (the pools spin as in a generation); --interleave 1: arms interleaved finely (per token, per 10 experts, per warm
// expert; the order rotates; 25 ms pause before
// each arm so that the other pool's workers have parked). Reported: per arm, the median over passes (pass 0 dropped)
// of the mean time per expert, and the bits check of every compact row against the raw row (pass 0).
static int cmd_bench(const Args& a) {
    const std::string src = a.get("--src", root_dir() + "/data/experts.ncx");
    const std::string realp = a.get("--real");
    const int ntok = (int)a.num("--tokens", 20), passes = (int)a.num("--passes", 5), nthreads = (int)a.num("--threads", 0);
    const bool interleave = a.num("--interleave", 0) != 0;
    std::vector<int> ords;
    {
        std::string s = a.get("--ords", "0,1,3,10,20,27");
        for (size_t p = 0; p < s.size();) { size_t q = s.find(',', p); if (q == std::string::npos) q = s.size(); ords.push_back(atoi(s.substr(p, q - p).c_str())); p = q + 1; }
    }
    RealInputs R;
    if (!nc::cpu_use_avx512()) die("bench compares the compact-record kernel, which needs AVX-512 (none here, or NC_CPU_KERNEL=avx2)");
    if (realp.empty() || !R.load(realp)) die("bench needs --real FILE (real MoE inputs and routed experts, see the header of this file)");
    Source S(src);
    ek::Pool::Options eo; eo.leave_first_core = true; eo.threads = nthreads;
    ek::Pool ekp(eo);
    cx::Pool::Options co; for (int t = 0; t < ekp.threads(); t++) co.masks.push_back(ekp.thread_mask(t));
    cx::Pool cxp(co);
    cxp.prefetch_scales = a.num("--cx-spf", 1) != 0; cxp.touch_w2 = a.num("--cx-touch", 1) != 0; cxp.next_w1_prefetch = (int)a.num("--cx-pf", 8192);
    constexpr int NA = 4;
    const char* an[NA] = {"raw", "cx", "cxnp", "cx8"};
    printf("bench: %d threads, %d tokens per ordinal, %d passes; microseconds per expert, arms raw / cx / cxnp / cx8\n", ekp.threads(), ntok, passes);
    printf("%4s %5s %8s %7s | %-34s | %-34s | %-34s | %s\n", "ord", "exp", "dead/exp", "cx/raw%", "cold, 10 per call", "single, 1 per call", "warm, 1 per call", "bits");
    (void)an;
    for (int o : ords) {
        std::vector<int> ex;
        for (int t = 0; t < ntok; t++) for (int k = 0; k < R.k; k++) { const int e = R.ids[((size_t)o * R.n_tok + t) * R.k + k]; if (std::find(ex.begin(), ex.end(), e) == ex.end()) ex.push_back(e); }
        const int ne = (int)ex.size();
        std::vector<u8*> rec[NA];
        for (auto& v : rec) v.resize(ne);
        u64 dead = 0, cbytes = 0;
        for (int i = 0; i < ne; i++) {
            rec[0][i] = valloc(cx::RAW_BYTES);
            u32 got = 0;
            const int g = o * 512 + ex[i];
            if (!xf::read_at(S.f1.handle(), S.f1.offset_g(g), rec[0][i], cx::RAW_BYTES, &got) || got != cx::RAW_BYTES) die("read of record %d failed", g);
            cx::Info info;
            const size_t len = cx::encoded_size(rec[0][i], &info);
            rec[1][i] = valloc(len);
            cx::encode(rec[0][i], rec[1][i]);
            rec[2][i] = valloc(len);
            cx::encode(rec[0][i], rec[2][i]);
            rec[3][i] = valloc(cx::MAX_BYTES);
            cx::encode(rec[0][i], rec[3][i], nullptr, nullptr, 8);
            dead += (u64)info.n_dead; cbytes += len;
        }
        auto idx = [&](int t, int k) { const int e = R.ids[((size_t)o * R.n_tok + t) * R.k + k]; return (int)(std::find(ex.begin(), ex.end(), e) - ex.begin()); };
        std::vector<float> ya(10 * cx::NO), yb(10 * cx::NO);
        float* oa[10]; float* ob[10];
        for (int i = 0; i < 10; i++) { oa[i] = ya.data() + i * cx::NO; ob[i] = yb.data() + i * cx::NO; }
        bool same = true;
        auto run = [&](int arm, const float* x, const u8* const* r, int n) {
            if (arm == 0) { ekp.evaluate_each(x, r, n, oa); return; }
            cxp.pair_w1 = arm != 2;
            cxp.evaluate_each(x, r, n, ob);
        };
        std::vector<double> cold[NA], single[NA], warm[NA];
        for (int p = 0; p < passes; p++) {
            double tc[NA] = {}, ts[NA] = {}, tw[NA] = {};
            auto do_cold = [&](int arm, int tk) {
                const u8* r10[10];
                for (int k = 0; k < 10; k++) r10[k] = rec[arm][(size_t)idx(tk, k)];
                const double t = now_s();
                run(arm, R.at(o, tk), r10, 10);
                tc[arm] += now_s() - t;
                if (arm && p == 0) {                               // bits: compact rows == raw rows on the real routing
                    const u8* q10[10];
                    for (int k = 0; k < 10; k++) q10[k] = rec[0][(size_t)idx(tk, k)];
                    ekp.evaluate_each(R.at(o, tk), q10, 10, oa);
                    same &= memcmp(ya.data(), yb.data(), sizeof(float) * 10 * cx::NO) == 0;
                }
            };
            auto do_single = [&](int arm, int i0) {
                const double t = now_s();
                for (int i = i0; i < ne && i < i0 + 10; i++) { const u8* r1[1] = {rec[arm][(size_t)i]}; run(arm, R.at(o, i % ntok), r1, 1); }
                ts[arm] += now_s() - t;
            };
            auto do_warm = [&](int arm, int e8) {
                const u8* r1[1] = {rec[arm][(size_t)((e8 * 37) % ne)]};
                for (int i = 0; i < 5; i++) run(arm, R.at(o, 0), r1, 1);
                const double t = now_s();
                for (int i = 0; i < 40; i++) run(arm, R.at(o, i % ntok), r1, 1);
                tw[arm] += now_s() - t;
            };
            if (interleave) {
                for (int tk = 0; tk < ntok; tk++) for (int s0 = 0; s0 < NA; s0++) { Sleep(25); do_cold((s0 + tk + p) % NA, tk); }
                for (int i0 = 0; i0 < ne; i0 += 10) for (int s0 = 0; s0 < NA; s0++) { Sleep(25); do_single((s0 + i0 / 10 + p) % NA, i0); }
                for (int e8 = 0; e8 < 8; e8++) for (int s0 = 0; s0 < NA; s0++) { Sleep(25); do_warm((s0 + e8 + p) % NA, e8); }
            } else
                for (int s0 = 0; s0 < NA; s0++) {                  // one arm after the other, the order rotating with the pass
                    const int arm = (s0 + p) % NA;
                    Sleep(30);
                    for (int tk = 0; tk < ntok; tk++) do_cold(arm, tk);
                    for (int i0 = 0; i0 < ne; i0 += 10) do_single(arm, i0);
                    for (int e8 = 0; e8 < 8; e8++) do_warm(arm, e8);
                }
            for (int arm = 0; arm < NA; arm++) {
                cold[arm].push_back(tc[arm] / (10.0 * ntok) * 1e6);
                single[arm].push_back(ts[arm] / ne * 1e6);
                warm[arm].push_back(tw[arm] / 320 * 1e6);
            }
        }
        auto med = [](std::vector<double> v) { if (v.size() > 1) v.erase(v.begin()); std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
        printf("%4d %5d %8.0f %7.2f | %7.2f %7.2f %7.2f %7.2f | %7.2f %7.2f %7.2f %7.2f | %7.2f %7.2f %7.2f %7.2f | %s\n", o, ne, (double)dead / ne,
               100.0 * cbytes / ((double)ne * cx::RAW_BYTES), med(cold[0]), med(cold[1]), med(cold[2]), med(cold[3]), med(single[0]), med(single[1]),
               med(single[2]), med(single[3]), med(warm[0]), med(warm[1]), med(warm[2]), med(warm[3]), same ? "identical" : "DIFFERENT");
        fflush(stdout);
        for (auto& v : rec) for (u8* q : v) vfree(q);
        if (!same) return 4;
    }
    return 0;
}

// ------------------------------------------------------------------------------------------------ open / poke (tests)
// open: the reader's checks (File::open) and a spot check of n records; prints OPEN OK or REFUSED: reason (exit 4).
static int cmd_open(const Args& a) {
    const std::string file = a.get("--file", root_dir() + "/data/experts2.ncx");
    const std::string src = a.get("--src", root_dir() + "/data/experts.ncx");
    Source S(src);
    x2::Expect e2 = S.expect2();
    e2.allow_partial = a.has("--allow-partial");
    x2::File F;
    std::string why;
    if (!F.open(file, e2, &why)) { printf("REFUSED: %s\n", why.c_str()); return 4; }
    if (!F.spot_check((int)a.num("--spot", 6), (u64)a.num("--seed", 1), &why)) { printf("REFUSED (spot check): %s\n", why.c_str()); return 4; }
    printf("OPEN OK: %llu records\n", (unsigned long long)F.header().n_records);
    return 0;
}
// poke: flips bits of one byte of a file under build\ (refuses any other place): --file F --offset O [--xor X]
static int cmd_poke(const Args& a) {
    const std::string file = a.get("--file");
    std::string low = file;
    for (auto& c : low) c = (char)tolower(c == '\\' ? '/' : c);
    std::string b = root_dir() + "/build/";
    for (auto& c : b) c = (char)tolower(c == '\\' ? '/' : c);
    if (file.empty() || low.compare(0, b.size(), b) != 0 || low.find("..") != std::string::npos) die("poke: only files under %s", b.c_str());
    const u64 off = (u64)a.num("--offset", 0);
    const int x = (int)a.num("--xor", 1);
    HANDLE f = CreateFileW(widen(file).c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_WRITE_THROUGH | FILE_FLAG_OVERLAPPED, nullptr);
    if (f == INVALID_HANDLE_VALUE) die("cannot open %s", file.c_str());
    u8* s = valloc(4096);
    const u64 so = off & ~4095ull;
    u32 got = 0;
    if (!xf::read_at(f, so, s, 4096, &got) || got != 4096) die("cannot read the sector");
    s[off - so] ^= (u8)x;
    if (!xf::write_at(f, so, s, 4096)) die("cannot write the sector");
    CloseHandle(f);
    vfree(s);
    printf("flipped 0x%02x at %llu\n", x, (unsigned long long)off);
    return 0;
}


// sizes: the table of a complete file as a binary dump for analyses: per record u32 length, u32 n_live, u32 size class
static int cmd_sizes(const Args& a) {
    const std::string file = a.get("--file", root_dir() + "/data/experts2.ncx");
    const std::string out = a.get("--out");
    if (out.empty()) die("sizes: --out FILE");
    HANDLE f = CreateFileW(widen(file).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
    if (f == INVALID_HANDLE_VALUE) die("cannot open %s", file.c_str());
    u8* s = valloc(x2::HEADER_BYTES);
    u32 got = 0;
    if (!xf::read_at(f, 0, s, x2::HEADER_BYTES, &got)) die("cannot read the header");
    const x2::Header H = *(const x2::Header*)s;
    if (H.header_hash != x2::header_hash(H) || H.state != x2::STATE_COMPLETE) die("not a complete version-2 file");
    u8* t = valloc(H.data_offset);
    if (!xf::read_at(f, 0, t, (u32)H.data_offset, &got) || xf::xxh64(t + x2::HEADER_BYTES, H.n_records * x2::ENTRY_BYTES) != H.table_hash) die("table unreadable or damaged");
    FILE* o = fopen(out.c_str(), "wb");
    if (!o) die("cannot create %s", out.c_str());
    for (u64 g = 0; g < H.n_records; g++) {
        const x2::Entry& e = ((const x2::Entry*)(t + x2::HEADER_BYTES))[g];
        const u32 v[3] = {e.length, e.n_live, e.size_class};
        fwrite(v, 4, 3, o);
    }
    fclose(o);
    vfree(s); vfree(t); CloseHandle(f);
    printf("%llu records written to %s\n", (unsigned long long)H.n_records, out.c_str());
    return 0;
}

// ------------------------------------------------------------------------------------------------ selftest
static int cmd_selftest() {
    int bad = 0;
    const u64 p1 = x2::compact_probe(), p2 = x2::compact_probe();
    printf("encoder probe %016llx (%s)\n", (unsigned long long)p1, p1 && p1 == p2 ? "stable" : "UNSTABLE");
    bad += !(p1 && p1 == p2);
    // size classes: brute force against the dynamic programme on small random populations
    Rng r(7);
    for (int trial = 0; trial < 200; trial++) {
        std::vector<u64> s;
        const int n = 1 + r.below(12);
        for (int i = 0; i < n; i++) s.push_back(4096ull * (1 + r.below(9)));
        const int k = 1 + r.below(4);
        std::vector<u64> c = x2::best_classes(s, k);
        auto cost = [&](const std::vector<u64>& cl) { u64 t = 0; for (u64 v : s) { u64 b = ~0ull; for (u64 x : cl) if (x >= v && x < b) b = x; if (b == ~0ull) return ~0ull; t += b; } return t; };
        std::vector<u64> u(s); std::sort(u.begin(), u.end()); u.erase(std::unique(u.begin(), u.end()), u.end());
        u64 best = ~0ull;
        for (u32 m = 0; m < (1u << u.size()); m++) {
            if (__builtin_popcount(m) > k || !(m >> (u.size() - 1) & 1)) continue;
            std::vector<u64> cl;
            for (size_t i = 0; i < u.size(); i++) if (m >> i & 1) cl.push_back(u[i]);
            best = std::min(best, cost(cl));
        }
        if (cost(c) != best || (int)c.size() > k) { bad++; if (bad < 5) printf("best_classes mismatch: %llu vs brute force %llu\n", (unsigned long long)cost(c), (unsigned long long)best); }
    }
    printf("best_classes: 200 random populations against brute force: %s\n", bad ? "MISMATCH" : "ok");
    puts(bad ? "SELFTEST FAILED" : "SELFTEST OK");
    return bad ? 1 : 0;
}

int main(int argc, char** argv) {
    Args a;
    for (int i = 2; i < argc; i++) a.v.push_back(argv[i]);
    const std::string cmd = argc >= 2 ? argv[1] : "";
    if (cmd == "build") return cmd_build(a);
    if (cmd == "verify") return cmd_verify(a);
    if (cmd == "info") return cmd_info(a);
    if (cmd == "bench") return cmd_bench(a);
    if (cmd == "selftest") return cmd_selftest();
    if (cmd == "open") return cmd_open(a);
    if (cmd == "poke") return cmd_poke(a);
    if (cmd == "sizes") return cmd_sizes(a);
    fprintf(stderr, "usage: xf_expfile2 build|verify|info|open|selftest|bench|sizes|poke [options] (see tools/expfile2/xf_expfile2.cpp)\n");
    return 1;
}
