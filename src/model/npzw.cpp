// npzw.cpp — see npzw.h.
#include "npzw.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include "../load/json.h"

namespace nc {

// ------------------------------------------------------------------------------------------------ CRC-32 (IEEE)
static u32 g_crc_tab[8][256];
static bool g_crc_init = [] {
    for (u32 i = 0; i < 256; i++) {
        u32 c = i;
        for (int k = 0; k < 8; k++) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
        g_crc_tab[0][i] = c;
    }
    for (u32 i = 0; i < 256; i++)
        for (int t = 1; t < 8; t++) g_crc_tab[t][i] = (g_crc_tab[t - 1][i] >> 8) ^ g_crc_tab[0][g_crc_tab[t - 1][i] & 0xFF];
    return true;
}();

u32 crc32_ieee(u32 crc, const void* data, size_t n) {
    (void)g_crc_init;
    const u8* p = (const u8*)data;
    u32 c = ~crc;
    while (n >= 8) {          // slicing-by-8
        u32 a, b;
        memcpy(&a, p, 4);
        memcpy(&b, p + 4, 4);
        a ^= c;
        c = g_crc_tab[7][a & 0xFF] ^ g_crc_tab[6][(a >> 8) & 0xFF] ^ g_crc_tab[5][(a >> 16) & 0xFF] ^ g_crc_tab[4][a >> 24] ^
            g_crc_tab[3][b & 0xFF] ^ g_crc_tab[2][(b >> 8) & 0xFF] ^ g_crc_tab[1][(b >> 16) & 0xFF] ^ g_crc_tab[0][b >> 24];
        p += 8;
        n -= 8;
    }
    while (n--) c = g_crc_tab[0][(c ^ *p++) & 0xFF] ^ (c >> 8);
    return ~c;
}

// ------------------------------------------------------------------------------------------------ writer
static void le16(std::string& s, u32 v) { s.push_back((char)(v & 0xFF)); s.push_back((char)((v >> 8) & 0xFF)); }
static void le32(std::string& s, u32 v) { for (int i = 0; i < 4; i++) s.push_back((char)((v >> (8 * i)) & 0xFF)); }
static void le64(std::string& s, u64 v) { for (int i = 0; i < 8; i++) s.push_back((char)((v >> (8 * i)) & 0xFF)); }

static const u32 kDosTime = 0, kDosDate = (u32)((2026 - 1980) << 9 | 12 << 5 | 19);     // fixed: reproducible files

NpzWriter::~NpzWriter() {
    if (f_) {
        fclose(f_);
        f_ = nullptr;
        DeleteFileW(widen_path(tmp_).c_str());
    }
}

bool NpzWriter::fail(const std::string& e) {
    if (err_.empty()) err_ = e;
    if (f_) {
        fclose(f_);
        f_ = nullptr;
        DeleteFileW(widen_path(tmp_).c_str());
    }
    return false;
}

bool NpzWriter::put(const void* p, size_t n) {
    if (!f_) return false;
    if (n && fwrite(p, 1, n, f_) != n) return fail("write error on " + tmp_ + " (disk full?)");
    pos_ += n;
    return true;
}

size_t NpzWriter::itemsize(const char* d) {
    if (!strcmp(d, "<f4") || !strcmp(d, "<i4") || !strcmp(d, "<u4")) return 4;
    if (!strcmp(d, "<f8") || !strcmp(d, "<i8") || !strcmp(d, "<u8")) return 8;
    if (!strcmp(d, "|u1") || !strcmp(d, "|i1")) return 1;
    die("npzw: unsupported dtype %s", d);
}

bool NpzWriter::open(const std::string& path, std::string* err) {
    path_ = path;
    tmp_ = path + ".tmp";
    err_.clear();
    entries_.clear();
    pos_ = 0;
    f_ = _wfopen(widen_path(tmp_).c_str(), L"wb");
    if (!f_) { if (err) *err = "cannot write " + tmp_; return false; }
    setvbuf(f_, nullptr, _IOFBF, (size_t)1 << 20);
    return true;
}

bool NpzWriter::begin(const std::string& name, const char* descr, const std::vector<u64>& shape) {
    if (!f_) return false;
    if (open_member_) die("npzw: begin(%s) inside another member", name.c_str());
    // NPY v1.0 header
    std::string sh = "(";
    for (size_t i = 0; i < shape.size(); i++) sh += strf(i ? ", %llu" : "%llu", (unsigned long long)shape[i]);
    if (shape.size() == 1) sh += ",";
    sh += ")";
    std::string dict = strf("{'descr': '%s', 'fortran_order': False, 'shape': %s, }", descr, sh.c_str());
    size_t total = 10 + dict.size() + 1;
    const size_t pad = (64 - total % 64) % 64;
    dict.append(pad, ' ');
    dict.push_back('\n');
    if (dict.size() > 65535) die("npzw: NPY header too long");
    std::string npy("\x93NUMPY\x01\x00", 8);
    le16(npy, (u32)dict.size());
    npy += dict;
    u64 items = 1;
    for (u64 d : shape) items *= d;
    const u64 data_bytes = items * itemsize(descr);
    Entry e;
    e.name = name + ".npy";
    e.size = (u64)npy.size() + data_bytes;
    e.offset = pos_;
    e.z64 = force_zip64 || e.size >= 0xFFFFFFFFull || e.offset >= 0xFFFFFFFFull;
    std::string lh;
    le32(lh, 0x04034b50);
    le16(lh, e.z64 ? 45 : 20);
    le16(lh, 0);                 // flags
    le16(lh, 0);                 // stored
    le16(lh, kDosTime);
    le16(lh, kDosDate);
    le32(lh, 0);                 // CRC: patched by end()
    le32(lh, e.z64 ? 0xFFFFFFFFu : (u32)e.size);
    le32(lh, e.z64 ? 0xFFFFFFFFu : (u32)e.size);
    le16(lh, (u32)e.name.size());
    le16(lh, e.z64 ? 20 : 0);
    lh += e.name;
    if (e.z64) {
        le16(lh, 0x0001);
        le16(lh, 16);
        le64(lh, e.size);
        le64(lh, e.size);
    }
    entries_.push_back(e);
    if (!put(lh.data(), lh.size())) return false;
    member_crc_ = crc32_ieee(0, npy.data(), npy.size());
    if (!put(npy.data(), npy.size())) return false;
    member_left_ = data_bytes;
    open_member_ = true;
    return true;
}

bool NpzWriter::write(const void* data, size_t bytes) {
    if (!f_) return false;
    if (!open_member_ || bytes > member_left_) die("npzw: write of %zu bytes beyond the member's size", bytes);
    member_crc_ = crc32_ieee(member_crc_, data, bytes);
    member_left_ -= bytes;
    return put(data, bytes);
}

bool NpzWriter::end() {
    if (!f_) return false;
    if (!open_member_ || member_left_ != 0) die("npzw: end() with %llu bytes of the member missing", (unsigned long long)member_left_);
    open_member_ = false;
    Entry& e = entries_.back();
    e.crc = member_crc_;
    u8 c[4] = {(u8)(e.crc & 0xFF), (u8)((e.crc >> 8) & 0xFF), (u8)((e.crc >> 16) & 0xFF), (u8)(e.crc >> 24)};
    if (fflush(f_) != 0 || _fseeki64(f_, (long long)e.offset + 14, SEEK_SET) != 0 || fwrite(c, 1, 4, f_) != 4 || fflush(f_) != 0 ||
        _fseeki64(f_, (long long)pos_, SEEK_SET) != 0)
        return fail("seek / write error on " + tmp_);
    return true;
}

bool NpzWriter::add(const std::string& name, const char* descr, const std::vector<u64>& shape, const void* data, size_t bytes) {
    if (!begin(name, descr, shape)) return false;
    if (bytes != member_left_) die("npzw: add(%s): %zu bytes for a shape of %llu bytes", name.c_str(), bytes, (unsigned long long)member_left_);
    return write(data, bytes) && end();
}

bool NpzWriter::close() {
    if (!f_) return false;
    if (open_member_) die("npzw: close() inside a member");
    const u64 cd_off = pos_;
    std::string cd;
    for (const Entry& e : entries_) {
        const bool z = e.z64;
        le32(cd, 0x02014b50);
        le16(cd, 45);            // made by: 4.5, MS-DOS attributes
        le16(cd, z ? 45 : 20);
        le16(cd, 0);
        le16(cd, 0);
        le16(cd, kDosTime);
        le16(cd, kDosDate);
        le32(cd, e.crc);
        le32(cd, z ? 0xFFFFFFFFu : (u32)e.size);
        le32(cd, z ? 0xFFFFFFFFu : (u32)e.size);
        le16(cd, (u32)e.name.size());
        le16(cd, z ? 28 : 0);
        le16(cd, 0);             // comment
        le16(cd, 0);             // disk
        le16(cd, 0);             // internal attributes
        le32(cd, 0);             // external attributes
        le32(cd, z ? 0xFFFFFFFFu : (u32)e.offset);
        cd += e.name;
        if (z) {
            le16(cd, 0x0001);
            le16(cd, 24);
            le64(cd, e.size);
            le64(cd, e.size);
            le64(cd, e.offset);
        }
    }
    if (!put(cd.data(), cd.size())) return false;
    const u64 cd_size = cd.size(), n = entries_.size();
    const bool z64 = force_zip64 || cd_off >= 0xFFFFFFFFull || cd_size >= 0xFFFFFFFFull || n >= 0xFFFF;
    std::string tail;
    if (z64) {
        const u64 rec = pos_;
        le32(tail, 0x06064b50);
        le64(tail, 44);
        le16(tail, 45);
        le16(tail, 45);
        le32(tail, 0);
        le32(tail, 0);
        le64(tail, n);
        le64(tail, n);
        le64(tail, cd_size);
        le64(tail, cd_off);
        le32(tail, 0x07064b50);
        le32(tail, 0);
        le64(tail, rec);
        le32(tail, 1);
    }
    le32(tail, 0x06054b50);
    le16(tail, 0);
    le16(tail, 0);
    le16(tail, z64 ? 0xFFFF : (u32)n);
    le16(tail, z64 ? 0xFFFF : (u32)n);
    le32(tail, z64 ? 0xFFFFFFFFu : (u32)cd_size);
    le32(tail, z64 ? 0xFFFFFFFFu : (u32)cd_off);
    le16(tail, 0);
    if (!put(tail.data(), tail.size())) return false;
    if (fflush(f_) != 0) return fail("write error on " + tmp_);
    fclose(f_);
    f_ = nullptr;
    if (!MoveFileExW(widen_path(tmp_).c_str(), widen_path(path_).c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        DeleteFileW(widen_path(tmp_).c_str());
        err_ = strf("cannot rename %s to %s (error %lu)", tmp_.c_str(), path_.c_str(), GetLastError());
        return false;
    }
    return true;
}

// ------------------------------------------------------------------------------------------------ row statistics
bool score_row(const f32* l, int V, int target, int K, i32* tk_ids, f32* tk_val, RowStats* out) {
    if (V <= 0 || target < 0 || target >= V || K < 0 || K > V) die("score_row: V %d, target %d, K %d", V, target, K);
    f32 mx = l[0], mn = l[0];
    for (int i = 0; i < V; i++) {
        const f32 x = l[i];
        if (!std::isfinite(x)) return false;
        mx = std::max(mx, x);
        mn = std::min(mn, x);
    }
    const double m = (double)mx;
    double s = 0, s2 = 0;
    for (int i = 0; i < V; i++) {
        const double d = (double)l[i] - m;
        const double e = std::exp(d);
        s += e;
        s2 += e * d;
    }
    const double ls = std::log(s);
    out->logsumexp = m + ls;
    out->entropy = ls - s2 / s;
    out->logprob_target = (double)l[target] - out->logsumexp;
    out->min_logprob = (double)mn - out->logsumexp;
    if (K > 0) {
        // the K-th largest value, then every id strictly above it and the lowest ids equal to it
        static thread_local std::vector<f32> tmp;
        tmp.assign(l, l + V);
        std::nth_element(tmp.begin(), tmp.begin() + (V - K), tmp.end());
        const f32 thr = tmp[(size_t)(V - K)];
        int n = 0;
        static thread_local std::vector<int> eq;
        eq.clear();
        for (int i = 0; i < V; i++) {
            if (l[i] > thr) tk_ids[n++] = i;
            else if (l[i] == thr) eq.push_back(i);
        }
        for (size_t j = 0; n < K && j < eq.size(); j++) tk_ids[n++] = eq[j];
        if (n != K) die("score_row: top-%d selection found %d ids", K, n);
        std::sort(tk_ids, tk_ids + K, [&](int a, int b) { return l[a] != l[b] ? l[a] > l[b] : a < b; });
        for (int j = 0; j < K; j++) tk_val[j] = l[tk_ids[j]];
    }
    return true;
}

} // namespace nc
