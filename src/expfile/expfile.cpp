// expfile.cpp — see expfile.h and docs/EXPFILE.md.
#define NOMINMAX
#include "expfile.h"

#include <windows.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <ctime>

#include "cpu/cpuexp.h"
#include "load/ckpt.h"
#include "load/dense.h"

namespace nc::expfile {

// ------------------------------------------------------------------------------------------------ XXH64 (seed 0 used)
namespace {
constexpr u64 P1 = 0x9E3779B185EBCA87ull, P2 = 0xC2B2AE3D27D4EB4Full, P3 = 0x165667B19E3779F9ull, P4 = 0x85EBCA77C2B2AE63ull,
              P5 = 0x27D4EB2F165667C5ull;
inline u64 rotl(u64 x, int r) { return (x << r) | (x >> (64 - r)); }
inline u64 rd64(const u8* p) { u64 v; memcpy(&v, p, 8); return v; }
inline u32 rd32(const u8* p) { u32 v; memcpy(&v, p, 4); return v; }
inline u64 xround(u64 acc, u64 in) { acc += in * P2; acc = rotl(acc, 31); return acc * P1; }
inline u64 xmerge(u64 acc, u64 v) { acc ^= xround(0, v); return acc * P1 + P4; }
} // namespace

u64 xxh64(const void* data, size_t n, u64 seed) {
    const u8* p = (const u8*)data;
    const u8* const end = p + n;
    u64 h;
    if (n >= 32) {
        u64 v1 = seed + P1 + P2, v2 = seed + P2, v3 = seed, v4 = seed - P1;
        const u8* const lim = end - 32;
        do {
            v1 = xround(v1, rd64(p));
            v2 = xround(v2, rd64(p + 8));
            v3 = xround(v3, rd64(p + 16));
            v4 = xround(v4, rd64(p + 24));
            p += 32;
        } while (p <= lim);
        h = rotl(v1, 1) + rotl(v2, 7) + rotl(v3, 12) + rotl(v4, 18);
        h = xmerge(h, v1);
        h = xmerge(h, v2);
        h = xmerge(h, v3);
        h = xmerge(h, v4);
    } else
        h = seed + P5;
    h += (u64)n;
    while (p + 8 <= end) {
        h ^= xround(0, rd64(p));
        h = rotl(h, 27) * P1 + P4;
        p += 8;
    }
    if (p + 4 <= end) {
        h ^= (u64)rd32(p) * P1;
        h = rotl(h, 23) * P2 + P3;
        p += 4;
    }
    while (p < end) {
        h ^= (u64)(*p) * P5;
        h = rotl(h, 11) * P1;
        p++;
    }
    h ^= h >> 33;
    h *= P2;
    h ^= h >> 29;
    h *= P3;
    h ^= h >> 32;
    return h;
}

u64 header_hash(const Header& h) { return xxh64(&h, offsetof(Header, header_hash)); }
u64 entry_check(const Entry& e) { return xxh64(&e, offsetof(Entry, check)); }
u64 round_sector(u64 n) { return (n + SECTOR - 1) & ~(SECTOR - 1); }
u64 data_offset_for(u64 n_records) {
    const u64 MiB = 1ull << 20;
    return (HEADER_BYTES + ENTRY_BYTES * n_records + MiB - 1) / MiB * MiB;
}

// ------------------------------------------------------------------------------------------------ layout probe
void make_probe_canonical(u8* dst, size_t n) {
    u64 s = 0x45424F525058434Eull;                         // "NCXPROBE"
    for (size_t i = 0; i < n; i += 8) {
        u64 z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z ^= z >> 31;
        memcpy(dst + i, &z, std::min<size_t>(8, n - i));
    }
}

u64 layout_probe(const CpuExperts& cpu) {
    const size_t n = cpu.record_bytes();
    u8* can = (u8*)VirtualAlloc(nullptr, n, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    u8* rec = (u8*)VirtualAlloc(nullptr, n, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!can || !rec) die("expfile: cannot allocate the layout probe buffers");
    make_probe_canonical(can, n);
    cpu.to_record(can, rec, false);
    const u64 h = xxh64(rec, n);
    VirtualFree(can, 0, MEM_RELEASE);
    VirtualFree(rec, 0, MEM_RELEASE);
    return h;
}

// ------------------------------------------------------------------------------------------------ low-level I/O
namespace {
std::wstring widen(const std::string& s) {
    if (s.empty()) return std::wstring();
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
    std::wstring w((size_t)n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), w.data(), n);
    for (auto& c : w) if (c == L'/') c = L'\\';
    if (w.size() >= 240 && w.size() > 2 && w[1] == L':' && w.compare(0, 4, L"\\\\?\\") != 0) w = L"\\\\?\\" + w;
    return w;
}
} // namespace

bool read_at(void* h, u64 off, void* dst, u32 n, u32* got) {
    OVERLAPPED ov{};
    ov.Offset = (DWORD)(off & 0xFFFFFFFFull);
    ov.OffsetHigh = (DWORD)(off >> 32);
    HANDLE ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!ev) return false;
    ov.hEvent = (HANDLE)((uintptr_t)ev | 1);              // low bit: no completion packet if the handle is on a port
    DWORD g = 0;
    bool ok = ReadFile((HANDLE)h, dst, n, nullptr, &ov) || GetLastError() == ERROR_IO_PENDING;
    if (ok) ok = GetOverlappedResult((HANDLE)h, &ov, &g, TRUE) != 0;
    CloseHandle(ev);
    if (got) *got = g;
    return ok && (got || g == n);
}

bool write_at(void* h, u64 off, const void* src, u32 n) {
    OVERLAPPED ov{};
    ov.Offset = (DWORD)(off & 0xFFFFFFFFull);
    ov.OffsetHigh = (DWORD)(off >> 32);
    HANDLE ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!ev) return false;
    ov.hEvent = (HANDLE)((uintptr_t)ev | 1);
    DWORD g = 0;
    bool ok = WriteFile((HANDLE)h, src, n, nullptr, &ov) || GetLastError() == ERROR_IO_PENDING;
    if (ok) ok = GetOverlappedResult((HANDLE)h, &ov, &g, TRUE) != 0;
    CloseHandle(ev);
    return ok && g == n;
}

// ------------------------------------------------------------------------------------------------ checkpoint identity
namespace {
u64 fnv(u64 h, u64 v) {                                     // tier.cpp:66-69
    for (int i = 0; i < 8; i++) { h = (h ^ ((v >> (8 * i)) & 0xFF)) * 0x100000001B3ull; }
    return h;
}
} // namespace

Identity checkpoint_identity(const Checkpoint& ck) {
    const ModelConfig& c = ck.cfg;
    const int n_ord_all = c.n_moe + (c.has_mtp ? 1 : 0);
    const size_t rec = expert_bytes(c);
    u64 id = 0xCBF29CE484222325ull;
    id = fnv(id, (u64)ck.n_shards());
    for (int s = 0; s < ck.n_shards(); s++) id = fnv(id, ck.shard_size(s));
    id = fnv(id, (u64)c.n_experts); id = fnv(id, (u64)c.latent); id = fnv(id, (u64)c.exp_hidden); id = fnv(id, (u64)n_ord_all);
    const std::vector<ExpertLoc> l0 = expert_locs(ck, 0);   // only ordinal 0 enters the identity (tier.cpp:608)
    for (const ExpertLoc& x : l0) { id = fnv(id, (u64)x.shard); id = fnv(id, x.offset); }
    Identity r;
    r.layout = id;
    // content part (tier.cpp:399-414): experts 0, n/2, n-1 of ordinal 0, canonical bytes read unbuffered
    const int n_exp = c.n_experts;
    const int pick[3] = {0, n_exp / 2, n_exp - 1};
    const size_t span = (size_t)round_sector(rec) + SECTOR;
    u8* buf = (u8*)VirtualAlloc(nullptr, span, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!buf) die("expfile: cannot allocate %zu bytes", span);
    for (int e : pick) {
        const ExpertLoc& L = l0[(size_t)e];
        HANDLE h = CreateFileW(widen(ck.shard_path(L.shard)).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                               FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
        if (h == INVALID_HANDLE_VALUE) die("expfile: cannot open shard %d (error %lu)", L.shard, GetLastError());
        const u64 a0 = L.offset & ~(SECTOR - 1), a1 = round_sector(L.offset + rec);
        u32 got = 0;
        if (!read_at(h, a0, buf, (u32)(a1 - a0), &got) || got < (L.offset - a0) + rec) die("expfile: identity read of expert %d failed", e);
        CloseHandle(h);
        const u8* p = buf + (L.offset - a0);
        u64 hh = id;
        size_t i = 0;
        for (; i + 8 <= rec; i += 8) { u64 v; memcpy(&v, p + i, 8); hh = (hh ^ v) * 0x100000001B3ull; hh ^= hh >> 29; }
        for (; i < rec; i++) hh = (hh ^ p[i]) * 0x100000001B3ull;
        id = fnv(hh, (u64)e);
    }
    VirtualFree(buf, 0, MEM_RELEASE);
    r.full = id;
    return r;
}

// ------------------------------------------------------------------------------------------------ reader
File::~File() { close(); }

void File::close() {
    if (h_) CloseHandle((HANDLE)h_);
    h_ = nullptr;
    table_.clear();
    hd_ = Header{};
}

bool File::open(const std::string& path, const Expect& want, std::string* why) {
    close();
    std::string tmp;
    std::string& w = why ? *why : tmp;
    auto fail = [&](std::string s) { w = std::move(s); close(); return false; };
    HANDLE h = CreateFileW(widen(path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
    if (h == INVALID_HANDLE_VALUE) return fail(strf("cannot open %s (error %lu)", path.c_str(), GetLastError()));
    h_ = h;
    Header* hp = (Header*)VirtualAlloc(nullptr, HEADER_BYTES, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!hp) return fail("out of memory");
    u32 got = 0;
    const bool rd = read_at(h, 0, hp, HEADER_BYTES, &got) && got == HEADER_BYTES;
    hd_ = *hp;
    VirtualFree(hp, 0, MEM_RELEASE);
    const Header& d = hd_;
    if (!rd) return fail("cannot read the header sector (file shorter than 4096 bytes?)");
    if (memcmp(d.magic, MAGIC, 8) != 0) return fail("not an expert-record file (bad magic)");
    if (d.endian != ENDIAN_MARK) return fail("wrong byte order");
    if (d.format_version != FORMAT_VERSION) return fail(strf("format version %u, this reader knows %u", d.format_version, FORMAT_VERSION));
    if (d.header_bytes != HEADER_BYTES) return fail("unexpected header size");
    if (d.header_hash != header_hash(d)) return fail("header checksum mismatch (corrupt header)");
    if (d.kind != KIND_FULL) return fail("partial (test) file: not usable by the engine");
    if (d.layout_version != want.layout_version)
        return fail(strf("record layout version %u, the engine's converter is version %u", d.layout_version, want.layout_version));
    if (d.layout_probe != want.layout_probe)
        return fail(strf("record layout probe %016llx differs from the engine's converter (%016llx)", (unsigned long long)d.layout_probe,
                         (unsigned long long)want.layout_probe));
    const u64 fid = want.ident_has_content ? d.ident_full : d.ident_layout;
    if (fid != want.ident)
        return fail(strf("written for a different checkpoint (identity %016llx, expected %016llx)", (unsigned long long)fid,
                         (unsigned long long)want.ident));
    if (d.n_ord < want.n_ord || d.n_experts != want.n_experts || d.latent != want.latent || d.hidden != want.hidden ||
        d.record_bytes != want.record_bytes)
        return fail(strf("geometry differs (file: %u ordinals x %u experts, latent %u, hidden %u, %llu-byte records)", d.n_ord, d.n_experts,
                         d.latent, d.hidden, (unsigned long long)d.record_bytes));
    if (d.record_stride != round_sector(d.record_bytes) || d.n_records != (u64)d.n_ord * d.n_experts || d.table_offset != HEADER_BYTES ||
        d.entry_bytes != ENTRY_BYTES || d.data_offset != data_offset_for(d.n_records) ||
        d.file_bytes != d.data_offset + d.n_records * d.record_stride || d.hash_algo != HASH_XXH64)
        return fail("inconsistent offsets in the header");
    if (d.state != STATE_COMPLETE) return fail("incomplete file (the build did not finish)");
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(h, &sz)) return fail("cannot query the file size");
    if ((u64)sz.QuadPart != d.file_bytes)
        return fail(strf("file size %llu, expected %llu (truncated or extended)", (unsigned long long)sz.QuadPart, (unsigned long long)d.file_bytes));
    const u64 tbytes = d.n_records * ENTRY_BYTES, tread = round_sector(tbytes);
    u8* tb = (u8*)VirtualAlloc(nullptr, tread, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!tb) return fail("out of memory");
    const bool trd = read_at(h, d.table_offset, tb, (u32)tread, &got) && got == tread;
    if (trd) {
        table_.resize((size_t)d.n_records);
        memcpy(table_.data(), tb, tbytes);
    }
    const u64 th = trd ? xxh64(tb, tbytes) : 0;
    VirtualFree(tb, 0, MEM_RELEASE);
    if (!trd) return fail("cannot read the record table");
    if (th != d.table_hash) return fail("record table checksum mismatch");
    for (size_t i = 0; i < table_.size(); i++) {
        const Entry& e = table_[i];
        if (e.state != ENTRY_DONE || e.g != (u32)i || e.check != entry_check(e)) return fail(strf("record table entry %zu is invalid", i));
        if (e.n255) return fail(strf("record %zu has %u scale byte(s) equal to 255, which the CPU kernel cannot represent", i, e.n255));
    }
    // the header's total must agree with the entries: no entry has one, so the total must be 0
    if (d.n_scale255 != 0)
        return fail(strf("the header counts %llu scale byte(s) equal to 255 but no table entry has one (inconsistent file)", (unsigned long long)d.n_scale255));
    return true;
}

// open() never reads a record: a file with an intact head and damaged record data opens. See expfile.h.
bool File::spot_check(int n_random, u64 seed, std::string* why) const {
    std::string tmp;
    std::string& w = why ? *why : tmp;
    if (!h_) { w = "the file is not open"; return false; }
    const u32 nb = read_bytes();
    u8* buf = (u8*)VirtualAlloc(nullptr, nb, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!buf) { w = "out of memory"; return false; }
    const u64 n = hd_.n_records;
    u64 s = seed * 0x9E3779B97F4A7C15ull + 0x632BE59BD9B4E019ull;
    if (!s) s = 1;
    bool ok = true;
    for (int k = 0; k < n_random + 2 && ok; k++) {
        u64 g = 0;                                              // k == 0: the first record
        if (k == 1) g = n - 1;                                  // the last one (the tail is what an interrupted copy loses)
        else if (k > 1) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; g = s % n; }
        u32 got = 0;
        if (!read_at(h_, offset_g((int)g), buf, nb, &got) || got != nb) {
            w = strf("record %llu cannot be read", (unsigned long long)g);
            ok = false;
        } else if (!check((int)g, buf)) {
            w = strf("record %llu does not match its checksum (damaged record data)", (unsigned long long)g);
            ok = false;
        }
    }
    VirtualFree(buf, 0, MEM_RELEASE);
    return ok;
}

// ------------------------------------------------------------------------------------------------ writer
bool write_full(const Checkpoint& ck, const CpuExperts& cpu, const std::string& path, std::string* why) {
    std::string tmp;
    std::string& w = why ? *why : tmp;
    const ModelConfig& c = ck.cfg;
    const int n_trunk = c.n_moe, n_ord = c.n_moe + (c.has_mtp ? 1 : 0), n_exp = c.n_experts;
    const size_t rec = expert_bytes(c);
    if (n_ord < 1 || n_exp < 1) { w = "the checkpoint has no routed experts"; return false; }
    if (cpu.record_bytes() != rec) { w = "the converter was built for another record size"; return false; }
    const u64 stride = round_sector(rec), n_records = (u64)n_ord * (u64)n_exp;
    Header h{};
    memcpy(h.magic, MAGIC, 8);
    h.format_version = FORMAT_VERSION;
    h.endian = ENDIAN_MARK;
    h.header_bytes = HEADER_BYTES;
    h.kind = KIND_FULL;
    h.state = STATE_BUILDING;
    h.layout_version = RECORD_LAYOUT_VERSION;
    h.layout_probe = layout_probe(cpu);
    const Identity id = checkpoint_identity(ck);
    h.ident_full = id.full;
    h.ident_layout = id.layout;
    h.n_ord = (u32)n_ord;
    h.n_trunk_ord = (u32)n_trunk;
    h.n_experts = (u32)n_exp;
    h.latent = (u32)c.latent;
    h.hidden = (u32)c.exp_hidden;
    h.hash_algo = HASH_XXH64;
    h.record_bytes = rec;
    h.record_stride = stride;
    h.n_records = n_records;
    h.table_offset = HEADER_BYTES;
    h.entry_bytes = ENTRY_BYTES;
    h.data_offset = data_offset_for(n_records);
    h.file_bytes = h.data_offset + n_records * stride;
    snprintf(h.tool, sizeof h.tool, "%s", "nc write_full (src/expfile)");
    HANDLE f = CreateFileW(widen(path).c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
                           FILE_FLAG_NO_BUFFERING | FILE_FLAG_WRITE_THROUGH | FILE_FLAG_OVERLAPPED, nullptr);
    if (f == INVALID_HANDLE_VALUE) { w = strf("cannot create %s (error %lu)", path.c_str(), GetLastError()); return false; }
    const size_t head = (size_t)h.data_offset;
    u8* hb = (u8*)VirtualAlloc(nullptr, head, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    u8* can = (u8*)VirtualAlloc(nullptr, rec, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    u8* rb = (u8*)VirtualAlloc(nullptr, (size_t)stride, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    bool ok = hb && can && rb;
    if (!ok) w = "out of memory";
    if (ok) {                                              // the head first, state BUILDING (a crash leaves an incomplete file)
        h.header_hash = header_hash(h);
        memcpy(hb, &h, HEADER_BYTES);
        ok = write_at(f, 0, hb, (u32)head);
        if (!ok) w = strf("cannot write the head (error %lu)", GetLastError());
    }
    Entry* T = (Entry*)(hb + HEADER_BYTES);
    u64 n255_all = 0;
    for (int o = 0; ok && o < n_ord; o++) {
        const std::vector<ExpertLoc> L = expert_locs(ck, o);
        for (int e = 0; ok && e < n_exp; e++) {
            const u64 g = (u64)o * n_exp + e;
            ck.read_bytes(L[(size_t)e].shard, L[(size_t)e].offset, rec, can);
            memset(rb, 0, (size_t)stride);
            const size_t bad = cpu.to_record(can, rb, false);
            Entry& en = T[g];
            en.hash = xxh64(rb, rec);
            en.g = (u32)g;
            en.n255 = (u32)bad;
            en.state = ENTRY_DONE;
            en.reserved = 0;
            en.check = entry_check(en);
            n255_all += bad;
            ok = write_at(f, h.data_offset + g * stride, rb, (u32)stride);
            if (!ok) w = strf("cannot write record %llu (error %lu)", (unsigned long long)g, GetLastError());
        }
    }
    if (ok) {                                              // every record is on the disk: the head, COMPLETE, last
        h.table_hash = xxh64(T, n_records * ENTRY_BYTES);
        h.complete_time = (u64)time(nullptr);
        h.n_scale255 = n255_all;
        h.state = STATE_COMPLETE;
        h.header_hash = header_hash(h);
        memcpy(hb, &h, HEADER_BYTES);
        ok = write_at(f, 0, hb, (u32)head);
        if (!ok) w = strf("cannot write the final head (error %lu)", GetLastError());
    }
    if (ok && !FlushFileBuffers(f)) { ok = false; w = strf("cannot flush (error %lu)", GetLastError()); }
    CloseHandle(f);
    if (hb) VirtualFree(hb, 0, MEM_RELEASE);
    if (can) VirtualFree(can, 0, MEM_RELEASE);
    if (rb) VirtualFree(rb, 0, MEM_RELEASE);
    return ok;
}

bool File::check(int g, const u8* record) const {
    if (g < 0 || (size_t)g >= table_.size()) return false;
    return xxh64(record, (size_t)hd_.record_bytes) == table_[(size_t)g].hash;
}

} // namespace nc::expfile
