// t_expfile.cpp — tests of the expert-record file reader (src/expfile) against the real data/experts.ncx.
//
//   1. open: the real file is accepted with the identity / probe / geometry computed here (both identity kinds).
//   2. bit identity: records read through the reader (handle bound to a completion port, overlapped unbuffered read of
//      read_bytes() at offset(ord, e) into a page-aligned slot, as the tier manager will do) == the engine's normal path
//      (unbuffered shard read of 817 sectors + CpuExperts::to_record with streaming stores) for 10 random experts of
//      every one of the 29 MoE ordinals (290) plus experts 0 and 511 of ordinals 0 and 28; File::check on each.
//   3. refusals: wrong identity, wrong layout version (expected and in the file), wrong probe, truncated file,
//      incomplete flag, corrupt header, corrupt table, corrupt entry, scale byte 255 flagged, partial kind; each on a
//      crafted copy of the head in build\xf\ (a SPARSE file of the full logical size: about 1 MiB allocated), with a
//      positive control (the unmodified copy opens).
//   4. a flipped byte in a record is caught by File::check.
// Mutations that must make the test FAIL (shows the checks can fail): XF_T_MUTATE=1 compares each record with the
// normal path of a different expert; XF_T_MUTATE=2 does not apply the mutations to the crafted copies.
// Build: tools/expfile/build.ps1 -> build\xf\xf_t_expfile.exe. Run inside the GPU lock (about 2 GB of SSD reads).
#define NOMINMAX
#include <windows.h>
#include <winioctl.h>

#include "cpu/cpuexp.h"
#include "load/ckpt.h"
#include "load/dense.h"
#include "../src/expfile/expfile.h"

#include <algorithm>
#include <functional>

using namespace nc;
namespace xf = nc::expfile;

static int g_fail = 0, g_pass = 0;
static void expect(bool ok, const std::string& what) {
    printf("%s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
    (ok ? g_pass : g_fail)++;
}
static std::wstring widen(const std::string& s) {
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
    std::wstring w((size_t)n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), w.data(), n);
    for (auto& c : w) if (c == L'/') c = L'\\';
    return w;
}
static u8* valloc(size_t n) {
    u8* p = (u8*)VirtualAlloc(nullptr, n, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!p) die("VirtualAlloc failed");
    return p;
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 1 << 16);
    const std::string root = getenv("NC_ROOT") ? getenv("NC_ROOT") : "<NC_ROOT not set>";
    const std::string path = argc > 1 ? argv[1] : root + "/data/experts.ncx";
    const int mutate = getenv("XF_T_MUTATE") ? atoi(getenv("XF_T_MUTATE")) : 0;
    if (mutate) printf("MUTATION %d active: this run must FAIL\n", mutate);
    Checkpoint ck = Checkpoint::open(getenv("NC_CKPT") ? getenv("NC_CKPT") : "<NC_CKPT not set>");
    const ModelConfig& cfg = ck.cfg;
    CpuExperts cpu(cfg, 1);
    const xf::Identity id = xf::checkpoint_identity(ck);
    xf::Expect want;
    want.ident = id.full;
    want.ident_has_content = true;
    want.n_ord = (u32)(cfg.n_moe + (cfg.has_mtp ? 1 : 0));
    want.n_experts = (u32)cfg.n_experts;
    want.latent = (u32)cfg.latent;
    want.hidden = (u32)cfg.exp_hidden;
    want.record_bytes = expert_bytes(cfg);
    want.layout_probe = xf::layout_probe(cpu);
    const size_t rec = (size_t)want.record_bytes;
    printf("identity full %016llx layout %016llx probe %016llx\n", (unsigned long long)id.full, (unsigned long long)id.layout,
           (unsigned long long)want.layout_probe);

    // ---------------------------------------------------------------- 1. open
    xf::File F;
    std::string why;
    {
        xf::Expect w2 = want;
        w2.ident = id.layout;
        w2.ident_has_content = false;
        xf::File G;
        const bool ok2 = G.open(path, w2, &why);
        expect(ok2, "open with the layout identity" + (ok2 ? std::string() : ": " + why));
    }
    const bool ok = F.open(path, want, &why);
    expect(ok, "open the real file with the full identity" + (ok ? std::string() : ": " + why));
    if (!ok) { printf("cannot continue\n"); return 1; }
    const xf::Header H = F.header();

    // ---------------------------------------------------------------- 2. bit identity through a completion port
    HANDLE port = CreateIoCompletionPort((HANDLE)F.handle(), nullptr, 7, 0);
    expect(port != nullptr, "reader handle binds to a completion port");
    std::vector<HANDLE> sh;
    for (int s = 0; s < ck.n_shards(); s++) {
        HANDLE h = CreateFileW(widen(ck.shard_path(s)).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                               FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
        if (h == INVALID_HANDLE_VALUE) die("cannot open shard %d", s);
        sh.push_back(h);
    }
    u8* slot = valloc(F.read_bytes());
    u8* stage = valloc(xf::round_sector(rec) + xf::SECTOR);
    u8* norm = valloc(rec);
    std::vector<std::pair<int, int>> pick;
    u64 rs = 20261219;
    auto rnd = [&](int n) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (int)(rs % (u64)n); };
    for (int o = 0; o < (int)want.n_ord; o++) {
        std::vector<int> es;
        while (es.size() < 10) { int e = rnd(cfg.n_experts); if (std::find(es.begin(), es.end(), e) == es.end()) es.push_back(e); }
        for (int e : es) pick.push_back({o, e});
    }
    for (auto oe : {std::make_pair(0, 0), std::make_pair(0, 511), std::make_pair((int)want.n_ord - 1, 0), std::make_pair((int)want.n_ord - 1, 511)})
        pick.push_back(oe);
    int same = 0, chk = 0, offs = 0;
    std::vector<std::vector<ExpertLoc>> locs(want.n_ord);
    for (auto [o, e] : pick) {
        if (locs[(size_t)o].empty()) locs[(size_t)o] = expert_locs(ck, o);
        const int g = o * cfg.n_experts + e;
        offs += F.offset(o, e) == 1048576ull + (u64)g * 3342336ull && F.offset_g(g) == F.offset(o, e);
        // the reader's path: one overlapped read straight into the slot, completion from the port
        OVERLAPPED ov{};
        const u64 off = F.offset(o, e);
        ov.Offset = (DWORD)(off & 0xFFFFFFFF);
        ov.OffsetHigh = (DWORD)(off >> 32);
        if (!ReadFile((HANDLE)F.handle(), slot, F.read_bytes(), nullptr, &ov) && GetLastError() != ERROR_IO_PENDING) die("ReadFile %lu", GetLastError());
        DWORD n = 0; ULONG_PTR key = 0; OVERLAPPED* pov = nullptr;
        if (!GetQueuedCompletionStatus(port, &n, &key, &pov, INFINITE) || pov != &ov || n != F.read_bytes() || key != 7) die("completion failed");
        // the engine's normal path (tier.cpp alloc_req/start_read/worker): 817 sectors from the shard, to_record streaming
        const int eN = mutate == 1 ? (e ^ 1) : e;
        const ExpertLoc& L = locs[(size_t)o][(size_t)eN];
        const u64 a0 = L.offset & ~(xf::SECTOR - 1), a1 = xf::round_sector(L.offset + rec);
        u32 got = 0;
        if (!xf::read_at(sh[(size_t)L.shard], a0, stage, (u32)(a1 - a0), &got) || got < (L.offset - a0) + rec) die("shard read failed");
        cpu.to_record(stage + (L.offset - a0), norm, true);
        same += memcmp(slot, norm, rec) == 0;
        chk += F.check(g, slot);
    }
    const int NP = (int)pick.size();
    expect(same == NP, strf("bit identity reader vs shard + to_record: %d / %d experts (29 ordinals incl. MTP)", same, NP));
    expect(chk == NP, strf("File::check after the read: %d / %d", chk, NP));
    expect(offs == NP, strf("offset rule data_offset + g * 3,342,336: %d / %d", offs, NP));
    {   // spot_check, through the handle that is bound to the completion port
        std::string r;
        const bool sp = F.spot_check(6, 1, &r);
        expect(sp, "spot_check (first, last and 6 random records) passes on the real file" + (sp ? std::string() : ": " + r));
    }

    // ---------------------------------------------------------------- 4. flipped byte
    {
        const int g = pick.back().first * cfg.n_experts + pick.back().second;
        const bool before = F.check(g, slot);
        if (mutate != 2) slot[1234567] ^= 0x10;
        const bool after = F.check(g, slot);
        if (mutate != 2) slot[1234567] ^= 0x10;
        expect(before && !after, "a flipped byte in a record is caught by File::check");
    }
    for (HANDLE h : sh) CloseHandle(h);

    // ---------------------------------------------------------------- 3. refusals
    auto refused = [&](const std::string& p, const xf::Expect& w, const char* needle, const std::string& what) {
        xf::File G;
        std::string r;
        const bool o = G.open(p, w, &r);
        expect(!o && r.find(needle) != std::string::npos, what + (o ? " -> ACCEPTED" : " -> refused: " + r));
    };
    {
        xf::Expect w = want; if (mutate != 2) w.ident ^= 1;
        refused(path, w, "different checkpoint", "wrong identity");
    }
    {
        xf::Expect w = want; if (mutate != 2) w.layout_version += 1;
        refused(path, w, "layout version", "engine with another record layout version");
    }
    {
        xf::Expect w = want; if (mutate != 2) w.layout_probe ^= 1;
        refused(path, w, "probe", "engine whose converter output differs (probe)");
    }
    {
        xf::Expect w = want; if (mutate != 2) w.latent = 1024;
        refused(path, w, "geometry", "another geometry");
    }
    // the head of the real file (header + table), read unbuffered through a second read-only handle
    const size_t HB = (size_t)H.data_offset;
    u8* head = valloc(HB);
    {
        HANDLE h = CreateFileW(widen(path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
        if (h == INVALID_HANDLE_VALUE || !xf::read_at(h, 0, head, (u32)HB)) die("cannot read the head");
        CloseHandle(h);
    }
    u8* work = valloc(HB);
    const std::string cp = root + "/build/xf/xf_t_copy.ncx";
    // copy = head (possibly modified) + sparse zeros up to `size`
    auto make_copy = [&](u64 size, const std::function<void(xf::Header&, xf::Entry*)>& mod, bool rehash_table, bool rehash_header) {
        memcpy(work, head, HB);
        xf::Header& h = *(xf::Header*)work;
        xf::Entry* T = (xf::Entry*)(work + xf::HEADER_BYTES);
        if (mutate != 2) mod(h, T);
        if (rehash_table) h.table_hash = xf::xxh64(T, h.n_records * xf::ENTRY_BYTES);
        if (rehash_header) h.header_hash = xf::header_hash(h);
        DeleteFileW(widen(cp).c_str());
        HANDLE f = CreateFileW(widen(cp).c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                               FILE_FLAG_NO_BUFFERING | FILE_FLAG_WRITE_THROUGH | FILE_FLAG_OVERLAPPED, nullptr);
        if (f == INVALID_HANDLE_VALUE) die("cannot create %s", cp.c_str());
        DWORD br = 0;
        OVERLAPPED ov{};
        ov.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (!DeviceIoControl(f, FSCTL_SET_SPARSE, nullptr, 0, nullptr, 0, &br, &ov) && GetLastError() == ERROR_IO_PENDING)
            GetOverlappedResult(f, &ov, &br, TRUE);
        CloseHandle(ov.hEvent);
        FILE_END_OF_FILE_INFO eof;
        eof.EndOfFile.QuadPart = (LONGLONG)size;
        if (!SetFileInformationByHandle(f, FileEndOfFileInfo, &eof, sizeof eof)) die("cannot size the copy (%lu)", GetLastError());
        if (!xf::write_at(f, 0, work, (u32)HB)) die("cannot write the copy");
        CloseHandle(f);
    };
    const u64 full = H.file_bytes;
    auto none = [](xf::Header&, xf::Entry*) {};
    {
        make_copy(full, none, false, false);
        xf::File G;
        std::string r;
        const bool o = G.open(cp, want, &r);
        expect(o, "positive control: the unmodified sparse copy of the head opens" + (o ? std::string() : ": " + r));
        // ... and that is exactly the hole spot_check closes: the copy's records are zeros
        std::string r2;
        const bool sp = o && G.spot_check(2, 1, &r2);
        expect(o && !sp, "spot_check refuses the sparse copy, whose head is valid and whose records are zeros" + (sp ? std::string(" -> ACCEPTED") : ": " + r2));
        DWORD hi = 0;
        const DWORD lo = GetCompressedFileSizeW(widen(cp).c_str(), &hi);
        printf("      (copy: logical %llu bytes, allocated %llu bytes)\n", (unsigned long long)full, ((unsigned long long)hi << 32) | lo);
    }
    make_copy(full, [](xf::Header& h, xf::Entry*) { h.layout_version = 2; }, false, true);
    refused(cp, want, "layout version", "file written with another record layout version");
    make_copy(full, [](xf::Header& h, xf::Entry*) { h.state = xf::STATE_BUILDING; }, false, true);
    refused(cp, want, "incomplete", "incomplete flag (state BUILDING)");
    make_copy(full - 4096, none, false, false);
    if (mutate == 2) make_copy(full, none, false, false);
    refused(cp, want, "truncated", "truncated file (one sector short)");
    make_copy(full + 4096, none, false, false);
    if (mutate == 2) make_copy(full, none, false, false);
    refused(cp, want, "file size", "extended file (one sector long)");
    make_copy(full, [](xf::Header& h, xf::Entry*) { h.ident_full ^= 0x100; }, false, false);
    refused(cp, want, "header checksum", "corrupt header byte (no rehash)");
    make_copy(full, [](xf::Header&, xf::Entry* T) { T[7000].hash ^= 1; }, false, false);
    refused(cp, want, "table checksum", "corrupt table byte (table hash not updated)");
    make_copy(full, [](xf::Header&, xf::Entry* T) { T[7000].hash ^= 1; }, true, true);
    refused(cp, want, "entry 7000", "corrupt entry with a consistent table hash (entry check)");
    make_copy(full, [](xf::Header&, xf::Entry* T) { T[9].state = 0; T[9].check = xf::entry_check(T[9]); }, true, true);
    refused(cp, want, "entry 9", "entry not DONE in a file marked complete");
    make_copy(full, [](xf::Header&, xf::Entry* T) { T[123].n255 = 1; T[123].check = xf::entry_check(T[123]); }, true, true);
    refused(cp, want, "255", "record flagged with a scale byte 255");
    make_copy(full, [](xf::Header& h, xf::Entry*) { h.n_scale255 = 3; }, false, true);
    refused(cp, want, "header counts", "header counts scale bytes 255 that no entry has");
    make_copy(full, [](xf::Header& h, xf::Entry*) { h.kind = xf::KIND_PARTIAL; }, false, true);
    refused(cp, want, "partial", "partial (test) file");
    make_copy(full, [](xf::Header& h, xf::Entry*) { h.magic[0] = 'X'; }, false, true);
    refused(cp, want, "magic", "bad magic");
    DeleteFileW(widen(cp).c_str());

    CloseHandle(port);
    printf("t_expfile: %d passed, %d failed%s\n", g_pass, g_fail, mutate ? " (mutation run: failures expected)" : "");
    return g_fail ? 1 : 0;
}
