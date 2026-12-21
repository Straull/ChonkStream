// expfile2.cpp — see expfile2.h and docs/EXPFILE.md ("Version 2 file").
#define NOMINMAX
#include "expfile2.h"
#include "expfile.h"

#include <windows.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>

#include "cpu/compact.h"
#include "cpu/expert_kernel.h"

namespace nc::expfile2 {

namespace xf = nc::expfile;

u64 header_hash(const Header& h) { return xf::xxh64(&h, offsetof(Header, header_hash)); }
u64 entry_check(const Entry& e) { return xf::xxh64(&e, offsetof(Entry, check)); }
u64 data_offset_for(u64 n_records) {
    const u64 MiB = 1ull << 20;
    return (HEADER_BYTES + (u64)ENTRY_BYTES * n_records + MiB - 1) / MiB * MiB;
}

u64 compact_probe() {
    std::vector<u8> can(ek::RECORD_BYTES), raw(ek::RECORD_BYTES), out(2 * cx::MAX_BYTES);
    size_t used = 0;
    for (int variant = 0; variant < 2; variant++) {
        xf::make_probe_canonical(can.data(), can.size());
        u8* w1s = can.data() + ek::CANON_W1_NIB;
        u8* w2n = w1s + ek::CANON_W1_SCALE;
        u8* w2s = w2n + ek::CANON_W2_NIB;
        auto map = [&](u8 s) { return variant == 0 ? (u8)(112 + s % 12) : (u8)(120 + (s & 1)); };
        for (size_t i = 0; i < ek::CANON_W1_SCALE; i++) w1s[i] = map(w1s[i]);
        for (size_t i = 0; i < ek::CANON_W2_SCALE; i++) w2s[i] = map(w2s[i]);
        // dead units: every unit j with j % 7 == 3 (variant 0) or j % 5 == 1 (variant 1): zero codes, sign = parity
        for (int o = 0; o < ek::NO; o++)
            for (int j = 0; j < ek::NH; j++) {
                if (!(variant == 0 ? j % 7 == 3 : j % 5 == 1)) continue;
                const size_t k = (size_t)o * ek::NH + j;
                const unsigned c = ((o + j) & 1) ? 8u : 0u;
                w2n[k >> 1] = (u8)((w2n[k >> 1] & ~(15u << ((k & 1) * 4))) | (c << ((k & 1) * 4)));
            }
        ek::convert_expert({can.data(), w1s, w2n, w2s}, raw.data());
        const size_t n = cx::encode(raw.data(), out.data() + used);
        if (!n) return 0;
        used += n;
    }
    return xf::xxh64(out.data(), used);
}

std::vector<u64> best_classes(const std::vector<u64>& sizes, int k) {
    std::vector<u64> v(sizes);
    for (auto& s : v) s = round_sector(s);
    std::sort(v.begin(), v.end());
    std::vector<u64> u;
    std::vector<u64> cnt;
    for (u64 s : v) { if (u.empty() || u.back() != s) { u.push_back(s); cnt.push_back(0); } cnt.back()++; }
    const int n = (int)u.size();
    if (n == 0) return {};
    if (k > n) k = n;
    std::vector<u64> cum(n + 1, 0);
    for (int i = 0; i < n; i++) cum[i + 1] = cum[i] + cnt[i];
    const double INF = std::numeric_limits<double>::infinity();
    // best[c][j]: minimal cost of covering u[0..j] with c classes, the last one = u[j]
    std::vector<std::vector<double>> best(k + 1, std::vector<double>(n, INF));
    std::vector<std::vector<int>> arg(k + 1, std::vector<int>(n, -1));
    for (int j = 0; j < n; j++) best[1][j] = (double)cum[j + 1] * (double)u[j];
    for (int c = 2; c <= k; c++)
        for (int j = 0; j < n; j++)
            for (int i = c - 1; i <= j; i++) {           // classes 1..c-1 cover u[0..i-1], class c covers u[i..j]
                const double cost = best[c - 1][i - 1] + (double)(cum[j + 1] - cum[i]) * (double)u[j];
                if (cost < best[c][j]) { best[c][j] = cost; arg[c][j] = i; }
            }
    int c = k;
    while (c > 1 && arg[c][n - 1] < 0) c--;
    std::vector<u64> cls;
    int j = n - 1;
    for (; c >= 1; c--) {
        cls.push_back(u[j]);
        if (c == 1) break;
        j = arg[c][j] - 1;
    }
    std::sort(cls.begin(), cls.end());
    return cls;
}

// ------------------------------------------------------------------------------------------------ reader
File::~File() { close(); }
void File::close() {
    if (h_) CloseHandle((HANDLE)h_);
    h_ = nullptr;
    table_.clear();
    hd_ = Header{};
}

static std::wstring widen(const std::string& s) {
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
    std::wstring w((size_t)n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), w.data(), n);
    for (auto& c : w) if (c == L'/') c = L'\\';
    if (w.size() >= 240 && w.size() > 2 && w[1] == L':') w = L"\\\\?\\" + w;
    return w;
}

bool File::open(const std::string& path, const Expect& want, std::string* why) {
    close();
    std::string tmp;
    std::string& w = why ? *why : tmp;
    char m[256];
    auto fail = [&](const char* s) { w = s; close(); return false; };
    HANDLE h = CreateFileW(widen(path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
    if (h == INVALID_HANDLE_VALUE) { snprintf(m, sizeof m, "cannot open %s (error %lu)", path.c_str(), GetLastError()); return fail(m); }
    h_ = h;
    u8* sec = (u8*)VirtualAlloc(nullptr, HEADER_BYTES, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!sec) return fail("out of memory");
    u32 got = 0;
    const bool rd = xf::read_at(h, 0, sec, HEADER_BYTES, &got) && got == HEADER_BYTES;
    memcpy(&hd_, sec, HEADER_BYTES);
    VirtualFree(sec, 0, MEM_RELEASE);
    const Header& d = hd_;
    if (!rd) return fail("cannot read the header sector");
    if (memcmp(d.magic, MAGIC, 8)) return fail("not a version-2 expert file (bad magic)");
    if (d.endian != ENDIAN_MARK) return fail("wrong byte order");
    if (d.format_version != FORMAT_VERSION) return fail("unknown format version");
    if (d.header_bytes != HEADER_BYTES) return fail("unexpected header size");
    if (d.header_hash != header_hash(d)) return fail("header checksum mismatch (corrupt header)");
    if (d.kind != KIND_FULL && !(want.allow_partial && d.kind == KIND_PARTIAL)) return fail("partial (test) file: not usable");
    if (d.layout_version != want.layout_version) return fail("compact record layout version differs from the reader's");
    if (d.layout_probe != want.layout_probe) return fail("encoder probe differs from the reader's encoder");
    if ((want.ident_has_content ? d.ident_full : d.ident_layout) != want.ident) return fail("written for a different checkpoint (identity)");
    if (d.n_ord < want.n_ord || d.n_experts != want.n_experts || d.latent != want.latent || d.hidden != want.hidden || d.raw_record_bytes != want.raw_record_bytes)
        return fail("geometry differs");
    if ((d.kind == KIND_FULL ? d.n_records != (u64)d.n_ord * d.n_experts : (d.n_records == 0 || d.n_records > (u64)d.n_ord * d.n_experts)) || d.table_offset != HEADER_BYTES || d.entry_bytes != ENTRY_BYTES ||
        d.data_offset != data_offset_for(d.n_records) || d.hash_algo != HASH_XXH64 || d.n_classes < 1 || d.n_classes > MAX_CLASSES)
        return fail("inconsistent header fields");
    if (d.state != STATE_COMPLETE) return fail("incomplete file (the build did not finish)");
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(h, &sz)) return fail("cannot query the file size");
    if ((u64)sz.QuadPart != d.file_bytes) return fail("file size differs from the header (truncated or extended)");
    if (d.n_scale255) return fail("the source records have scale bytes equal to 255");
    for (u32 c = 0; c < d.n_classes; c++)
        if (d.class_bytes[c] % SECTOR || (c && d.class_bytes[c] <= d.class_bytes[c - 1])) return fail("bad size-class table");
    const u64 tbytes = d.n_records * ENTRY_BYTES, tread = round_sector(tbytes);
    u8* tb = (u8*)VirtualAlloc(nullptr, tread, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!tb) return fail("out of memory");
    const bool trd = xf::read_at(h, d.table_offset, tb, (u32)tread, &got) && got == tread;
    if (trd) { table_.resize((size_t)d.n_records); memcpy(table_.data(), tb, tbytes); }
    const u64 th = trd ? xf::xxh64(tb, tbytes) : 0;
    VirtualFree(tb, 0, MEM_RELEASE);
    if (!trd) return fail("cannot read the record table");
    if (th != d.table_hash) return fail("record table checksum mismatch");
    u64 off = d.data_offset, total = 0, cc[MAX_CLASSES] = {};
    for (size_t i = 0; i < table_.size(); i++) {
        const Entry& e = table_[i];
        if (e.state != ENTRY_DONE || e.g != (u32)i || e.check != entry_check(e) || e.rec_kind != REC_COMPACT || e.reserved)
            { snprintf(m, sizeof m, "record table entry %zu is invalid", i); return fail(m); }
        if (e.offset != off || e.length % 64 || e.length < cx::CODES_OFF + 64 || e.length > cx::MAX_BYTES || e.size_class >= d.n_classes ||
            round_sector(e.length) > d.class_bytes[e.size_class] || (e.size_class && round_sector(e.length) <= d.class_bytes[e.size_class - 1]))
            { snprintf(m, sizeof m, "record table entry %zu: inconsistent offset, length or size class", i); return fail(m); }
        off += round_sector(e.length);
        total += e.length;
        cc[e.size_class]++;
    }
    if (off != d.file_bytes || total != d.total_record_bytes) return fail("record extents disagree with the header");
    for (u32 c = 0; c < d.n_classes; c++) if (cc[c] != d.class_count[c]) return fail("class counts disagree with the table");
    return true;
}

bool File::check(int g, const u8* record, std::string* why) const {
    if (g < 0 || (size_t)g >= table_.size()) { if (why) *why = "no such record"; return false; }
    const Entry& e = table_[(size_t)g];
    if (xf::xxh64(record, e.length) != e.hash) { if (why) *why = "checksum mismatch"; return false; }
    if (!cx::validate(record, e.length, why)) return false;
    // the record must be the one its table entry describes: validate() accepts a record shorter than the buffer
    cx::Header h;
    memcpy(&h, record, sizeof h);
    if (h.total_bytes != e.length || h.n_live != e.n_live) { if (why) *why = "the record's header disagrees with its table entry (length or live units)"; return false; }
    return true;
}

bool File::spot_check(int n_random, u64 seed, std::string* why) const {
    std::string tmp;
    std::string& w = why ? *why : tmp;
    if (!h_) { w = "the file is not open"; return false; }
    u8* buf = (u8*)VirtualAlloc(nullptr, round_sector(cx::MAX_BYTES), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!buf) { w = "out of memory"; return false; }
    const u64 n = hd_.n_records;
    u64 s = seed * 0x9E3779B97F4A7C15ull + 0x632BE59BD9B4E019ull;
    if (!s) s = 1;
    bool ok = true;
    char m[160];
    for (int k = 0; k < n_random + 2 && ok; k++) {
        u64 g = 0;
        if (k == 1) g = n - 1;
        else if (k > 1) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; g = s % n; }
        u32 got = 0;
        const u32 nb = read_bytes((int)g);
        std::string r;
        if (!xf::read_at(h_, offset((int)g), buf, nb, &got) || got != nb) { snprintf(m, sizeof m, "record %llu cannot be read", (unsigned long long)g); w = m; ok = false; }
        else if (!check((int)g, buf, &r)) { snprintf(m, sizeof m, "record %llu: %s", (unsigned long long)g, r.c_str()); w = m; ok = false; }
    }
    VirtualFree(buf, 0, MEM_RELEASE);
    return ok;
}

} // namespace nc::expfile2
