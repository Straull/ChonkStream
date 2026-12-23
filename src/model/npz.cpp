// npz.cpp — see npz.h. ZIP layout: local headers + data ..., central directory, [ZIP64 EOCD + locator], EOCD.
#include "npz.h"
#include "../load/json.h"      // widen_path

#include <algorithm>

namespace nc {

namespace {
u16 rd16(const u8* p) { return (u16)(p[0] | (p[1] << 8)); }
u32 rd32(const u8* p) { return (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24); }
u64 rd64(const u8* p) { return (u64)rd32(p) | ((u64)rd32(p + 4) << 32); }

void read_at(FILE* f, const std::string& path, u64 off, void* dst, size_t n) {
    if (_fseeki64(f, (long long)off, SEEK_SET) != 0) die("npz %s: seek to %llu failed", path.c_str(), (unsigned long long)off);
    if (n && fread(dst, 1, n, f) != n) die("npz %s: short read of %zu bytes at offset %llu", path.c_str(), n, (unsigned long long)off);
}

// Parses the python dict literal of a .npy header: {'descr': '<f4', 'fortran_order': False, 'shape': (3, 4), }
void parse_npy_header(const std::string& h, const std::string& what, NpzArray& a) {
    auto value_of = [&](const char* key) -> size_t {
        std::string k = std::string("'") + key + "'";
        size_t p = h.find(k);
        if (p == std::string::npos) die("%s: .npy header has no %s: %s", what.c_str(), k.c_str(), h.c_str());
        p = h.find(':', p + k.size());
        if (p == std::string::npos) die("%s: malformed .npy header: %s", what.c_str(), h.c_str());
        p++;
        while (p < h.size() && h[p] == ' ') p++;
        return p;
    };
    size_t p = value_of("descr");
    if (p >= h.size() || (h[p] != '\'' && h[p] != '"')) die("%s: structured dtypes are not supported: %s", what.c_str(), h.c_str());
    size_t q = h.find(h[p], p + 1);
    if (q == std::string::npos) die("%s: malformed descr: %s", what.c_str(), h.c_str());
    a.descr = h.substr(p + 1, q - p - 1);
    if (a.descr == "<f4") a.item = 4;
    else if (a.descr == "<f8") a.item = 8;
    else if (a.descr == "<i4") a.item = 4;
    else if (a.descr == "<i8") a.item = 8;
    else if (a.descr == "|u1") a.item = 1;
    else die("%s: unsupported dtype '%s' (supported: <f4 <f8 <i4 <i8 |u1)", what.c_str(), a.descr.c_str());
    p = value_of("fortran_order");
    if (h.compare(p, 5, "False") != 0) die("%s: Fortran-order arrays are not supported", what.c_str());
    p = value_of("shape");
    if (p >= h.size() || h[p] != '(') die("%s: malformed shape: %s", what.c_str(), h.c_str());
    q = h.find(')', p);
    if (q == std::string::npos) die("%s: malformed shape: %s", what.c_str(), h.c_str());
    a.shape.clear();
    size_t i = p + 1;
    while (i < q) {
        while (i < q && (h[i] == ' ' || h[i] == ',')) i++;
        if (i >= q) break;
        if (h[i] < '0' || h[i] > '9') die("%s: malformed shape: %s", what.c_str(), h.c_str());
        i64 v = 0;
        while (i < q && h[i] >= '0' && h[i] <= '9') v = v * 10 + (h[i++] - '0');
        a.shape.push_back(v);
    }
}
} // namespace

Npz::Npz(const std::string& path) : path_(path) {
    f_ = _wfopen(widen_path(path).c_str(), L"rb");
    if (!f_) die("npz: cannot open %s", path.c_str());
    if (_fseeki64(f_, 0, SEEK_END) != 0) die("npz %s: seek failed", path.c_str());
    const u64 size = (u64)_ftelli64(f_);
    if (size < 22) die("npz %s: too small to be a ZIP archive (%llu bytes)", path.c_str(), (unsigned long long)size);
    // end of central directory record: search the last 64 KiB + 22 bytes backwards for PK\5\6
    const size_t tail_n = (size_t)std::min<u64>(size, 65557);
    std::vector<u8> tail(tail_n);
    read_at(f_, path, size - tail_n, tail.data(), tail_n);
    i64 e = -1;
    for (i64 i = (i64)tail_n - 22; i >= 0; i--)
        if (rd32(&tail[(size_t)i]) == 0x06054b50u) { e = i; break; }
    if (e < 0) die("npz %s: no ZIP end-of-central-directory record (not a .npz file?)", path.c_str());
    u64 n_ent = rd16(&tail[(size_t)e + 10]), cd_size = rd32(&tail[(size_t)e + 12]), cd_off = rd32(&tail[(size_t)e + 16]);
    if (n_ent == 0xFFFF || cd_size == 0xFFFFFFFFu || cd_off == 0xFFFFFFFFu) {       // ZIP64
        const u64 eocd_abs = size - tail_n + (u64)e;
        if (eocd_abs < 20) die("npz %s: ZIP64 locator missing", path.c_str());
        u8 loc[20];
        read_at(f_, path, eocd_abs - 20, loc, 20);
        if (rd32(loc) != 0x07064b50u) die("npz %s: ZIP64 locator missing", path.c_str());
        u8 z[56];
        read_at(f_, path, rd64(loc + 8), z, 56);
        if (rd32(z) != 0x06064b50u) die("npz %s: bad ZIP64 end-of-central-directory record", path.c_str());
        n_ent = rd64(z + 32);
        cd_size = rd64(z + 40);
        cd_off = rd64(z + 48);
    }
    if (cd_off + cd_size > size) die("npz %s: central directory outside the file", path.c_str());
    std::vector<u8> cd((size_t)cd_size);
    read_at(f_, path, cd_off, cd.data(), cd.size());
    size_t p = 0;
    for (u64 i = 0; i < n_ent; i++) {
        if (p + 46 > cd.size() || rd32(&cd[p]) != 0x02014b50u) die("npz %s: malformed central directory entry %llu", path.c_str(), (unsigned long long)i);
        const u16 method = rd16(&cd[p + 10]);
        u64 csize = rd32(&cd[p + 20]), usize = rd32(&cd[p + 24]);
        const u16 nlen = rd16(&cd[p + 28]), xlen = rd16(&cd[p + 30]), clen = rd16(&cd[p + 32]);
        u64 lho = rd32(&cd[p + 42]);
        if (p + 46 + (size_t)nlen + xlen + clen > cd.size()) die("npz %s: truncated central directory", path.c_str());
        std::string name((const char*)&cd[p + 46], nlen);
        // ZIP64 extra field (id 1): the 64-bit values of the fields that are 0xFFFFFFFF, in the order usize, csize, offset
        const u8* x = &cd[p + 46 + nlen];
        for (size_t j = 0; j + 4 <= xlen;) {
            const u16 id = rd16(x + j), len = rd16(x + j + 2);
            if (j + 4 + (size_t)len > xlen) break;
            if (id == 1) {
                size_t q = j + 4;
                if (usize == 0xFFFFFFFFu && q + 8 <= j + 4 + (size_t)len) { usize = rd64(x + q); q += 8; }
                if (csize == 0xFFFFFFFFu && q + 8 <= j + 4 + (size_t)len) { csize = rd64(x + q); q += 8; }
                if (lho == 0xFFFFFFFFu && q + 8 <= j + 4 + (size_t)len) { lho = rd64(x + q); q += 8; }
            }
            j += 4 + (size_t)len;
        }
        p += 46 + (size_t)nlen + xlen + clen;
        if (name.size() < 4 || name.compare(name.size() - 4, 4, ".npy") != 0) continue;       // not an array member
        const std::string key = name.substr(0, name.size() - 4);
        const std::string what = "npz " + path + ": " + key;
        if (method != 0) die("%s: compressed member (method %d); write the file with numpy.savez, not savez_compressed", what.c_str(), method);
        if (csize != usize) die("%s: stored member with different sizes", what.c_str());
        u8 lh[30];
        read_at(f_, path, lho, lh, 30);
        if (rd32(lh) != 0x04034b50u) die("%s: bad local header", what.c_str());
        const u64 data = lho + 30 + rd16(lh + 26) + rd16(lh + 28);
        if (data + usize > size) die("%s: member data outside the file", what.c_str());
        // .npy header
        u8 mh[12];
        if (usize < 10) die("%s: member too small for a .npy header", what.c_str());
        read_at(f_, path, data, mh, (size_t)std::min<u64>(12, usize));
        if (memcmp(mh, "\x93NUMPY", 6) != 0) die("%s: not a .npy member", what.c_str());
        u64 hlen, hstart;
        if (mh[6] == 1) { hlen = rd16(mh + 8); hstart = 10; }
        else if (mh[6] == 2 || mh[6] == 3) { if (usize < 12) die("%s: truncated .npy header", what.c_str()); hlen = rd32(mh + 8); hstart = 12; }
        else die("%s: unsupported .npy version %d.%d", what.c_str(), mh[6], mh[7]);
        if (hstart + hlen > usize) die("%s: .npy header larger than the member", what.c_str());
        std::string h((size_t)hlen, '\0');
        read_at(f_, path, data + hstart, h.data(), h.size());
        NpzArray a;
        parse_npy_header(h, what, a);
        a.data_offset = data + hstart + hlen;
        const u64 payload = usize - hstart - hlen;
        if ((u64)a.numel() * (u64)a.item != payload)
            die("%s: shape gives %lld elements of %d bytes but the member holds %llu data bytes", what.c_str(), (long long)a.numel(), a.item,
                (unsigned long long)payload);
        if (arrays_.count(key)) die("%s: duplicate member", what.c_str());
        arrays_[key] = a;
    }
}

Npz::~Npz() {
    if (f_) fclose(f_);
}

const NpzArray& Npz::info(const std::string& key) const {
    auto it = arrays_.find(key);
    if (it == arrays_.end()) die("npz %s: no array \"%s\"", path_.c_str(), key.c_str());
    return it->second;
}

std::vector<std::string> Npz::keys() const {
    std::vector<std::string> k;
    for (const auto& kv : arrays_) k.push_back(kv.first);
    return k;
}

void Npz::read_raw(const NpzArray& a, const std::string& key, i64 first, i64 count, std::vector<u8>& buf) const {
    const i64 n = a.numel();
    if (first < 0 || count < 0 || first + count > n)
        die("npz %s: \"%s\": elements [%lld, %lld) outside the array (%lld elements)", path_.c_str(), key.c_str(), (long long)first,
            (long long)(first + count), (long long)n);
    buf.resize((size_t)count * (size_t)a.item);
    read_at(f_, path_, a.data_offset + (u64)first * (u64)a.item, buf.data(), buf.size());
}

std::vector<f32> Npz::read_f32(const std::string& key, i64 first, i64 count) const {
    const NpzArray& a = info(key);
    if (!a.is_float()) die("npz %s: \"%s\" has dtype %s, expected a float array", path_.c_str(), key.c_str(), a.descr.c_str());
    if (count < 0) count = a.numel() - first;
    std::vector<u8> buf;
    read_raw(a, key, first, count, buf);
    std::vector<f32> out((size_t)count);
    if (a.item == 4) memcpy(out.data(), buf.data(), buf.size());
    else for (i64 i = 0; i < count; i++) { double d; memcpy(&d, &buf[(size_t)i * 8], 8); out[(size_t)i] = (f32)d; }
    return out;
}

std::vector<i64> Npz::read_int(const std::string& key, i64 first, i64 count) const {
    const NpzArray& a = info(key);
    if (a.is_float()) die("npz %s: \"%s\" has dtype %s, expected an integer array", path_.c_str(), key.c_str(), a.descr.c_str());
    if (count < 0) count = a.numel() - first;
    std::vector<u8> buf;
    read_raw(a, key, first, count, buf);
    std::vector<i64> out((size_t)count);
    for (i64 i = 0; i < count; i++) {
        const u8* p = &buf[(size_t)i * (size_t)a.item];
        if (a.item == 1) out[(size_t)i] = p[0];
        else if (a.item == 4) out[(size_t)i] = (i32)rd32(p);
        else out[(size_t)i] = (i64)rd64(p);
    }
    return out;
}

std::vector<f32> Npz::row_f32(const std::string& key, i64 t) const {
    const NpzArray& a = info(key);
    if (a.shape.empty() || t < 0 || t >= a.shape[0]) die("npz %s: \"%s\" has no row %lld", path_.c_str(), key.c_str(), (long long)t);
    return read_f32(key, t * a.row_elems(), a.row_elems());
}

std::vector<i64> Npz::row_int(const std::string& key, i64 t) const {
    const NpzArray& a = info(key);
    if (a.shape.empty() || t < 0 || t >= a.shape[0]) die("npz %s: \"%s\" has no row %lld", path_.c_str(), key.c_str(), (long long)t);
    return read_int(key, t * a.row_elems(), a.row_elems());
}

} // namespace nc
