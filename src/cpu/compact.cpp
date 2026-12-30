// compact.cpp — see compact.h. Encoder, expander, validator, scalar canonical evaluator and the thread pool of the
// compact expert record. The kernels are in compact_avx512.cpp and compact_avx2.cpp (their own translation units);
// alt_kernel() selects one, as cpu_use_avx512() says for every other kernel of the program.
#define NOMINMAX
#include "compact.h"
#include "canon.h"
#include "expert_kernel.h"
#include "compact_avx512.h"
#include "compact_avx2.h"
#include "cpuexp_avx2.h"
#include "expert_kernel_avx2.h"
#include "../common/cpudispatch.h"

#include <windows.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <thread>

namespace nc::cx {

static_assert(RAW_BYTES == ek::RECORD_BYTES, "raw record size");
static_assert(NI == ek::NI && NH == ek::NH && NO == ek::NO, "dimensions");

namespace {

inline u64 rd64(const u8* p) { u64 v; memcpy(&v, p, 8); return v; }
inline u16 rd16(const u8* p) { u16 v; memcpy(&v, p, 2); return v; }
inline u32 rd32(const u8* p) { u32 v; memcpy(&v, p, 4); return v; }
inline void wr16(u8* p, u16 v) { memcpy(p, &v, 2); }
inline void wr32(u8* p, u32 v) { memcpy(p, &v, 4); }

int pal_width(int distinct) { return distinct <= 1 ? 0 : distinct <= 2 ? 1 : distinct <= 4 ? 2 : distinct <= 8 ? 3 : distinct <= 16 ? 4 : 8; }
size_t pal_bytes(int w) { return w == 0 ? 1 : w == 8 ? 0 : ((size_t)1 << w); }
size_t unit_bytes(int w, int V) { return 1 + pal_bytes(w) + (w == 8 ? (size_t)16 * V : (size_t)2 * w * V); }

// raw record accessors (ek layout)
inline const u8* raw_col(const u8* raw, int j) { return raw + ek::W1_BYTES + (size_t)(j >> 5) * ek::W2_BLOCK_BYTES + ek::NO + (size_t)(j & 31) * ek::W2_COL_BYTES; }
inline u8* raw_col(u8* raw, int j) { return raw + ek::W1_BYTES + (size_t)(j >> 5) * ek::W2_BLOCK_BYTES + ek::NO + (size_t)(j & 31) * ek::W2_COL_BYTES; }
// the 4 code bytes of row R for input block b, line q (raw)
inline size_t raw_w1_lane(int R, int b, int q) { return (size_t)(R >> 4) * ek::W1_GROUP_BYTES + ek::w1_tile_off(b) + 64 * (size_t)q + 4 * (size_t)(R & 15); }
// the same in a compact record: group gi (0..3) of a task with n live units, packed row (lane) L, relative to the task's W1
// codes. Full groups come first, in pairs (0, 1) and (2, 3) whose tiles are interleaved (tile b of the first group, then
// tile b of the second: one sequential stream for the two-group loop); an unpaired full group and the short group
// (r = n mod 16 rows, lines of 4r bytes) follow with their own tiles.
inline size_t cx_w1_pos(int n, int gi, int L, int b, int q) {
    const int full = n >> 4, pairs = full >> 1;
    if (gi < 2 * pairs) return (size_t)12288 * (gi >> 1) + 256 * (size_t)(gi & 1) + 512 * (size_t)b + 64 * (size_t)q + 4 * (size_t)L;
    const int r = gi < full ? 16 : n - 16 * full;
    return (size_t)6144 * gi + (size_t)16 * r * b + (size_t)4 * r * q + 4 * (size_t)L;
}

// Writes one scale unit for V vectors of 16 slots: vals[V*16], valid[V*16] (invalid slots: index 0 / byte 127).
size_t put_unit(u8* dst, const u8* vals, const u8* valid, int V, int* w_out, int min_width) {
    bool seen[256] = {};
    for (int i = 0; i < V * 16; i++) if (valid[i]) seen[vals[i]] = true;
    u8 pal[256]; int d = 0;
    u8 index_of[256] = {};
    for (int v = 0; v < 256; v++) if (seen[v]) { index_of[v] = (u8)d; pal[d++] = (u8)v; }
    int w = pal_width(d);
    if (w < min_width) w = min_width > 4 ? 8 : min_width;
    *w_out = w;
    size_t p = 0;
    dst[p++] = (u8)w;
    if (w == 0) { dst[p++] = pal[0]; return p; }
    if (w == 8) {
        for (int i = 0; i < V * 16; i++) dst[p++] = valid[i] ? vals[i] : (u8)127;
        return p;
    }
    const int np = 1 << w;
    for (int k = 0; k < np; k++) dst[p++] = k < d ? pal[k] : pal[d - 1];   // unused palette entries repeat the last
    for (int v = 0; v < V; v++) {
        u64 acc = 0;
        for (int L = 0; L < 16; L++) {
            const int i = v * 16 + L;
            const u64 ix = valid[i] ? index_of[vals[i]] : 0;
            acc |= ix << (w * L);
        }
        for (int k = 0; k < 2 * w; k++) dst[p++] = (u8)(acc >> (8 * k));
    }
    return p;
}

// Reads the scale byte of slot `i` (vector i / 16, lane i % 16) of a unit; returns the unit size.
struct UnitView {
    int w = 0;
    const u8* pal = nullptr;
    const u8* idx = nullptr;
    size_t size = 0;
    u8 at(int i) const {
        if (w == 0) return pal[0];
        if (w == 8) return idx[i];
        const int v = i >> 4, L = i & 15;
        const u64 bits = rd64(idx + (size_t)2 * w * v);
        return pal[(bits >> (w * L)) & ((1u << w) - 1)];
    }
};
inline UnitView view_unit(const u8* p, int V) {
    UnitView u;
    u.w = p[0];
    u.pal = p + 1;
    u.idx = p + 1 + pal_bytes(u.w);
    u.size = unit_bytes(u.w, V);
    return u;
}

thread_local std::vector<u8> tl_buf;

} // namespace

// ================================================================================================ encoder / expander
void dead_units(const u8* raw, u8* dead) {
    for (int j = 0; j < NH; j++) {
        const u8* c = raw_col(raw, j);
        u8 o = 0;
        for (size_t i = 0; i < ek::W2_COL_BYTES; i++) o |= c[i] & 0x77;   // both nibbles: magnitude bits only
        dead[j] = o == 0;
    }
}

size_t encode(const u8* raw, u8* out, Info* info, const u8* drop_override, int min_width) {
    if (!drop_override && min_width == 0 && cpu_use_avx512()) return avx512::encode(raw, out, info);
    Info I;
    u8 dead[NH];
    if (drop_override) memcpy(dead, drop_override, NH); else dead_units(raw, dead);
    // a scale byte 255 anywhere refuses the record (the raw loaders refuse such an expert too)
    for (int r = 0; r < NH; r++) for (int b = 0; b < NB1; b++) I.n255 += raw[ek::w1_scale_pos(r, b)] == 255;
    for (int B = 0; B < NB2; B++) for (int o = 0; o < NO; o++) I.n255 += raw[ek::w2_scale_pos(o, B)] == 255;
    if (I.n255) { if (info) *info = I; return 0; }
    u64 mask[NTASK] = {};
    u16 prefix[NTASK + 1] = {};
    int n_live = 0;
    for (int u = 0; u < NTASK; u++) {
        prefix[u] = (u16)n_live;
        for (int k = 0; k < 64; k++) if (!dead[64 * u + k]) { mask[u] |= 1ull << k; n_live++; }
    }
    prefix[NTASK] = (u16)n_live;
    I.n_live = n_live; I.n_dead = NH - n_live;
    memset(out, 0, CODES_OFF);
    const u32 scales_off = CODES_OFF + 768u * (u32)n_live;
    u8* codes = out + CODES_OFF;
    u8* sc = out + scales_off;
    size_t sp = 0;
    u32 soff[NTASK + 1] = {};
    u8 vals[48 * 16], valid[48 * 16];
    for (int u = 0; u < NTASK; u++) {
        soff[u] = (u32)sp;
        int live[64], n = 0;
        for (int k = 0; k < 64; k++) if (mask[u] >> k & 1) live[n++] = 64 * u + k;
        u8* tc = codes + 384ull * prefix[u];
        // W1 codes and scale units, groups of 16 packed rows
        for (int g0 = 0; g0 < n; g0 += 16) {
            const int r = n - g0 < 16 ? n - g0 : 16;
            for (int L = 0; L < r; L++)
                for (int b = 0; b < NB1; b++)
                    for (int q = 0; q < 4; q++) memcpy(tc + cx_w1_pos(n, g0 >> 4, L, b, q), raw + raw_w1_lane(live[g0 + L], b, q), 4);
            for (int b = 0; b < NB1; b++)
                for (int L = 0; L < 16; L++) {
                    const bool ok = L < r;
                    vals[16 * b + L] = ok ? raw[ek::w1_scale_pos(live[g0 + L], b)] : 0;
                    valid[16 * b + L] = ok;
                }
            int w;
            sp += put_unit(sc + sp, vals, valid, NB1, &w, min_width);
            I.w1_w[w]++; I.w1_units++;
        }
        // W2 live columns and scale units of blocks 2u, 2u+1
        u8* c2 = out + CODES_OFF + 384ull * (size_t)n_live + 384ull * prefix[u];
        for (int k = 0; k < n; k++) memcpy(c2 + 384ull * k, raw_col(raw, live[k]), 384);
        for (int B = 2 * u; B < 2 * u + 2; B++) {
            bool any = false;
            for (int k = 0; k < n; k++) any |= (live[k] >> 5) == B;
            if (!any) continue;
            for (int o = 0; o < NO; o++) { vals[o] = raw[ek::w2_scale_pos(o, B)]; valid[o] = 1; }
            int w;
            sp += put_unit(sc + sp, vals, valid, 48, &w, min_width);
            I.w2_w[w]++; I.w2_units++;
        }
    }
    soff[NTASK] = (u32)sp;
    const size_t total = ((size_t)scales_off + sp + TAIL_PAD + 63) & ~(size_t)63;
    memset(sc + sp, 0, total - scales_off - sp);
    Header h{};
    h.magic = MAGIC; h.layout_version = LAYOUT_VERSION; h.header_bytes = 64; h.total_bytes = (u32)total;
    h.n_live = (u16)n_live; h.n_dead = (u16)(NH - n_live); h.codes_off = CODES_OFF; h.scales_off = scales_off; h.scale_bytes = (u32)sp;
    h.w1_units = (u32)I.w1_units; h.w2_units = (u32)I.w2_units; h.w2_off = CODES_OFF + 384u * (u32)n_live;
    memcpy(out, &h, 64);
    memcpy(out + MASK_OFF, mask, sizeof mask);
    memcpy(out + PREFIX_OFF, prefix, sizeof prefix);
    memcpy(out + SOFF_OFF, soff, sizeof soff);
    I.scale_bytes = sp; I.total = total;
    if (info) *info = I;
    return total;
}

size_t encoded_size(const u8* raw, Info* info) {
    if (tl_buf.size() < MAX_BYTES) tl_buf.resize(MAX_BYTES);
    return encode(raw, tl_buf.data(), info);
}

void expand(const u8* cxr, u8* raw, u8* dead_out) {
    Header h; memcpy(&h, cxr, 64);
    memset(raw, 0, RAW_BYTES);
    u8 dead[NH];
    for (int j = 0; j < NH; j++) dead[j] = !(rd64(cxr + MASK_OFF + 8 * (j >> 6)) >> (j & 63) & 1);
    for (int r = 0; r < NH; r++) for (int b = 0; b < NB1; b++) raw[ek::w1_scale_pos(r, b)] = 127;
    const u8* sc = cxr + h.scales_off;
    for (int u = 0; u < NTASK; u++) {
        const int p0 = rd16(cxr + PREFIX_OFF + 2 * u), n = rd16(cxr + PREFIX_OFF + 2 * (u + 1)) - p0;
        int live[64], m = 0;
        for (int k = 0; k < 64; k++) if (!dead[64 * u + k]) live[m++] = 64 * u + k;
        const u8* tc = cxr + CODES_OFF + 384ull * p0;
        const u8* sp = sc + rd32(cxr + SOFF_OFF + 4 * u);
        for (int g0 = 0; g0 < n; g0 += 16) {
            const int r = n - g0 < 16 ? n - g0 : 16;
            const UnitView U = view_unit(sp, NB1);
            for (int L = 0; L < r; L++)
                for (int b = 0; b < NB1; b++) {
                    for (int q = 0; q < 4; q++) memcpy(raw + raw_w1_lane(live[g0 + L], b, q), tc + cx_w1_pos(n, g0 >> 4, L, b, q), 4);
                    raw[ek::w1_scale_pos(live[g0 + L], b)] = U.at(16 * b + L);
                }
            sp += U.size;
        }
        const u8* c2 = cxr + h.w2_off + 384ull * p0;
        for (int k = 0; k < n; k++) memcpy(raw_col(raw, live[k]), c2 + 384ull * k, 384);
        for (int B = 2 * u; B < 2 * u + 2; B++) {
            bool any = false;
            for (int k = 0; k < n; k++) any |= (live[k] >> 5) == B;
            if (!any) continue;
            const UnitView U = view_unit(sp, 48);
            for (int o = 0; o < NO; o++) raw[ek::w2_scale_pos(o, B)] = U.at(o);
            sp += U.size;
        }
    }
    if (dead_out) memcpy(dead_out, dead, NH);
}

void to_canonical(const u8* cxr, u8* canonical) {
    if (cpu_use_avx512()) { avx512::to_canonical(cxr, canonical, 2); return; }
    if (tl_buf.size() < RAW_BYTES) tl_buf.resize(RAW_BYTES);
    expand(cxr, tl_buf.data());
    unconvert_fast_avx2(tl_buf.data(), canonical);
}

bool check_against_raw(const u8* cxr, const u8* raw, std::string* why, RawCheck* st) {
    std::string tmp;
    std::string& w = why ? *why : tmp;
    thread_local std::vector<u8> ex;
    if (ex.size() < RAW_BYTES) ex.resize(RAW_BYTES);
    u8 dead[NH];
    expand(cxr, ex.data(), dead);
    RawCheck s;
    char m[160];
    for (int j = 0; j < NH; j++) {
        const u8* rc = raw_col(raw, j);
        if (dead[j]) {
            s.n_dead++;
            u8 o = 0;
            for (int i = 0; i < 384; i++) o |= rc[i] & 0x77;
            if (o) { snprintf(m, sizeof m, "unit %d is not stored but its W2 column has a non-zero code", j); w = m; return false; }
            continue;
        }
        if (memcmp(rc, raw_col(ex.data(), j), 384)) { snprintf(m, sizeof m, "W2 column of unit %d differs", j); w = m; return false; }
        s.bytes_compared += 384;
        for (int b = 0; b < NB1; b++) {
            for (int q = 0; q < 4; q++)
                if (memcmp(raw + raw_w1_lane(j, b, q), ex.data() + raw_w1_lane(j, b, q), 4)) { snprintf(m, sizeof m, "W1 codes of unit %d differ", j); w = m; return false; }
            if (raw[ek::w1_scale_pos(j, b)] != ex[ek::w1_scale_pos(j, b)]) { snprintf(m, sizeof m, "W1 scale (unit %d, block %d) differs", j, b); w = m; return false; }
        }
        s.bytes_compared += 384 + 24;
    }
    for (int B = 0; B < NB2; B++) {
        bool any = false;
        for (int j = 32 * B; j < 32 * B + 32; j++) any |= !dead[j];
        if (!any) continue;
        for (int o = 0; o < NO; o++)
            if (raw[ek::w2_scale_pos(o, B)] != ex[ek::w2_scale_pos(o, B)]) { snprintf(m, sizeof m, "W2 scale (output %d, block %d) differs", o, B); w = m; return false; }
        s.bytes_compared += NO;
    }
    if (s.n_dead == 0) {
        if (memcmp(raw, ex.data(), RAW_BYTES)) { w = "a record without dead units does not expand to the raw record"; return false; }
        s.full_identity = true;
    }
    if (st) *st = s;
    return true;
}

bool validate(const u8* cxr, size_t len, std::string* why) {
    std::string tmp;
    std::string& w = why ? *why : tmp;
    auto fail = [&](const char* m) { w = m; return false; };
    if (len < CODES_OFF + 64) return fail("shorter than the fixed part");
    Header h; memcpy(&h, cxr, 64);
    if (h.magic != MAGIC) return fail("bad magic");
    if (h.layout_version != LAYOUT_VERSION) return fail("unknown layout version");
    if (h.header_bytes != 64) return fail("bad header size");
    if (h.total_bytes % 64 || h.total_bytes > len || h.total_bytes > MAX_BYTES) return fail("bad total size");
    for (u32 v : h.reserved) if (v) return fail("reserved header bytes not zero");
    if (h.n_live + h.n_dead != NH) return fail("live + dead != 4096");
    if (h.codes_off != CODES_OFF || h.w2_off != CODES_OFF + 384u * h.n_live || h.scales_off != CODES_OFF + 768u * h.n_live) return fail("bad section offsets");
    // every section must lie inside the record BEFORE anything behind the fixed part is read: the offsets above follow
    // from n_live alone, so a header that claims more live units than the record holds would otherwise send the walk
    // over the scale units (below) past the end of the buffer
    if ((u64)h.scales_off + h.scale_bytes + TAIL_PAD > h.total_bytes) return fail("the sections exceed the record");
    int cnt = 0;
    for (int u = 0; u < NTASK; u++) {
        if (rd16(cxr + PREFIX_OFF + 2 * u) != cnt) return fail("prefix table disagrees with the mask");
        cnt += __builtin_popcountll(rd64(cxr + MASK_OFF + 8 * u));
    }
    if (cnt != h.n_live || rd16(cxr + PREFIX_OFF + 2 * NTASK) != cnt) return fail("mask population != n_live");
    for (u32 p = PREFIX_OFF + 2 * (NTASK + 1); p < SOFF_OFF; p++) if (cxr[p]) return fail("prefix padding not zero");
    for (u32 p = SOFF_OFF + 4 * (NTASK + 1); p < CODES_OFF; p++) if (cxr[p]) return fail("offset-table padding not zero");
    const u8* sc = cxr + h.scales_off;
    size_t sp = 0;
    u32 w1u = 0, w2u = 0;
    auto check_unit = [&](const u8* p, int V, int valid_lanes, size_t* sz) -> bool {
        const int ww = p[0];
        if (ww != 0 && ww != 1 && ww != 2 && ww != 3 && ww != 4 && ww != 8) return false;
        if ((size_t)(p - sc) + unit_bytes(ww, V) > h.scale_bytes) return false;
        const u8* pal = p + 1;
        if (ww == 0 && pal[0] == 255) return false;
        if (ww >= 1 && ww <= 4) {
            for (int k = 0; k < (1 << ww); k++) if (pal[k] == 255) return false;
            for (int k = 1; k < (1 << ww); k++) if (pal[k] < pal[k - 1]) return false;   // ascending (repeats allowed only at the end)
            const u8* ix = pal + (1 << ww);
            for (int v = 0; v < V; v++) {
                const u64 bits = rd64(ix + (size_t)2 * ww * v) & (ww == 4 ? ~0ull : ((1ull << (16 * ww)) - 1));
                for (int L = valid_lanes; L < 16; L++) if ((bits >> (ww * L)) & ((1u << ww) - 1)) return false;   // padding lanes: index 0
            }
        }
        if (ww == 8) {
            const u8* ix = pal;
            for (int v = 0; v < V; v++)
                for (int L = 0; L < 16; L++) {
                    const u8 s = ix[16 * v + L];
                    if (L < valid_lanes ? s == 255 : s != 127) return false;
                }
        }
        *sz = unit_bytes(ww, V);
        return true;
    };
    for (int u = 0; u < NTASK; u++) {
        if (rd32(cxr + SOFF_OFF + 4 * u) != sp) return fail("scale offset table disagrees with the units");
        const u64 m = rd64(cxr + MASK_OFF + 8 * u);
        const int n = __builtin_popcountll(m);
        for (int g0 = 0; g0 < n; g0 += 16) {
            size_t sz;
            if (!check_unit(sc + sp, NB1, n - g0 < 16 ? n - g0 : 16, &sz)) return fail("bad W1 scale unit");
            sp += sz; w1u++;
        }
        for (int hb = 0; hb < 2; hb++) {
            if (!((m >> (32 * hb)) & 0xFFFFFFFFull)) continue;
            size_t sz;
            if (!check_unit(sc + sp, 48, 16, &sz)) return fail("bad W2 scale unit");
            sp += sz; w2u++;
        }
    }
    if (rd32(cxr + SOFF_OFF + 4 * NTASK) != sp || sp != h.scale_bytes) return fail("scale byte count mismatch");
    if (w1u != h.w1_units || w2u != h.w2_units) return fail("unit counts mismatch");
    if (((size_t)h.scales_off + sp + TAIL_PAD + 63 & ~(size_t)63) != h.total_bytes) return fail("total size mismatch");
    for (size_t p = h.scales_off + sp; p < h.total_bytes; p++) if (cxr[p]) return fail("tail padding not zero");
    return true;
}

// ================================================================================================ scalar canonical
void eval_canonical(const u8* cxr, const float* x, float* y, float* hout) {
#pragma clang fp contract(off)
    Header h; memcpy(&h, cxr, 64);
    static thread_local int8_t dg[3][NI];
    static thread_local float hs[NB1];
    for (int b = 0; b < NB1; b++) {
        int8_t d[3][32];
        canon::quant_block(x + 32 * b, d, &hs[b]);
        for (int t = 0; t < 3; t++) for (int i = 0; i < 32; i++) dg[t][32 * b + i] = d[t][i];
    }
    if (hout) for (int j = 0; j < NH; j++) hout[j] = 0.0f;
    const float clamp = 16.0f, tc = 2.0f / clamp;
    for (int o = 0; o < NO; o++) y[o] = 0.0f;
    const u8* sc = cxr + h.scales_off;
    for (int u = 0; u < NTASK; u++) {
        const u64 m = rd64(cxr + MASK_OFF + 8 * u);
        const int p0 = rd16(cxr + PREFIX_OFF + 2 * u), n = __builtin_popcountll(m);
        int live[64], nn = 0;
        for (int k = 0; k < 64; k++) if (m >> k & 1) live[nn++] = 64 * u + k;
        const u8* tcd = cxr + CODES_OFF + 384ull * p0;
        const u8* sp = sc + rd32(cxr + SOFF_OFF + 4 * u);
        float hv[64];
        for (int g0 = 0; g0 < n; g0 += 16) {
            const int r = n - g0 < 16 ? n - g0 : 16;
            const UnitView U = view_unit(sp, NB1);
            for (int L = 0; L < r; L++) {
                float z = 0.0f;
                for (int b = 0; b < NB1; b++) {
                    int D[3] = {0, 0, 0};
                    for (int i = 0; i < 32; i++) {
                        const int k = i, q = k >> 3, t = k & 3, sh = ((k >> 2) & 1) * 4;
                        const unsigned code = (tcd[cx_w1_pos(n, g0 >> 4, L, b, q) + t] >> sh) & 15u;
                        const int w2 = canon::code2(code);
                        for (int tt = 0; tt < 3; tt++) D[tt] += w2 * dg[tt][32 * b + i];
                    }
                    const float f = std::fma((float)D[2], 65536.0f, (float)(256 * D[1] + D[0]));
                    const float a = f * hs[b];
                    z = std::fma(a, canon::scale_f(U.at(16 * b + L)), z);
                }
                hv[g0 + L] = canon::act(z, tc, clamp);
                if (hout) hout[live[g0 + L]] = hv[g0 + L];
            }
            sp += U.size;
        }
        if (!n) continue;
        const u8* c2 = cxr + h.w2_off + 384ull * p0;
        float P[NO];
        for (int o = 0; o < NO; o++) P[o] = 0.0f;
        int k0 = 0;
        for (int B = 2 * u; B < 2 * u + 2; B++) {
            int k1 = k0;
            while (k1 < n && (live[k1] >> 5) == B) k1++;
            if (k1 == k0) continue;
            const UnitView U = view_unit(sp, 48);
            sp += U.size;
            bool active = false;
            for (int k = k0; k < k1; k++) active |= hv[k] != 0.0f;
            if (active) {
                for (int o = 0; o < NO; o++) {
                    float lo = 0.0f;
                    for (int k = k0; k < k1; k++) {
                        if (!(hv[k] != 0.0f)) continue;
                        const u8 byte = c2[384ull * k + 16 * (o >> 5) + (o & 15)];
                        const float pr = canon::code_f((byte >> (((o >> 4) & 1) * 4)) & 15u) * hv[k];
                        lo = lo + pr;
                    }
                    P[o] = std::fma(lo, canon::scale_f(U.at(o)), P[o]);
                }
            }
            k0 = k1;
        }
        for (int o = 0; o < NO; o++) y[o] = y[o] + P[o];
    }
}

// ================================================================================================ thread pool (cx::Pool)
// The arithmetic of a task and of the reduction is in the kernels' units; this part is compiled for the baseline.
namespace {
struct alignas(64) PadAtomicI32 { std::atomic<int32_t> v{0}; char pad[60]; };
struct alignas(64) PadAtomicU64 { std::atomic<uint64_t> v{0}; char pad[56]; };
int64_t qpc_now() { LARGE_INTEGER c; QueryPerformanceCounter(&c); return c.QuadPart; }

using XDigits = ek::XDigits;
void quantise_x_p2(const float* x, XDigits& q) {
    for (int b = 0; b < NB1; b++) {
        int8_t d[3][32];
        canon::quant_block(x + 32 * b, d, &q.half_step[b]);
        for (int t = 0; t < 3; t++) {
            int s = 0;
            for (int i = 0; i < 32; i++) { q.d[t][32 * b + i] = d[t][i]; s += d[t][i]; }
            q.corr[t][b] = -12 * s;
        }
    }
}

struct alignas(64) Worker {
    void* ts;                                             // the task's scratch (AltKernel::scratch_bytes; the kernel's TaskState)
    float* lpart;
    int lcap, lused;
    bool dirty;
    char pad[64];
};

} // namespace

// the scalar helpers of the AltKernel (also used by cx::Pool)
const u8* alt_w1_stream(const u8* rec, int u) { return rec + CODES_OFF + 384ull * rd16(rec + PREFIX_OFF + 2 * u); }
void alt_hint_next(const u8* rec, int u) {                    // the first lines of the next task's scale units (as cx::Pool)
    const u8* s0 = rec + rd32(rec + 20) + rd32(rec + SOFF_OFF + 4 * u);
    _mm_prefetch((const char*)s0, _MM_HINT_T1);
    _mm_prefetch((const char*)s0 + 64, _MM_HINT_T1);
    _mm_prefetch((const char*)s0 + 128, _MM_HINT_T1);
}

const ek::AltKernel* alt_kernel() { return cpu_use_avx512() ? avx512::alt_kernel() : avx2::alt_kernel(); }

void copy_nt(u8* dst, const u8* src, size_t n) { cpu_use_avx512() ? avx512::copy_nt(dst, src, n) : avx2::copy_nt(dst, src, n); }

struct Pool::Impl {
    const float* x = nullptr;
    const u8* const* recs = nullptr;
    float* const* outs = nullptr;
    int n = 0, total = 0, total2 = 0, next_pf = 8192;
    bool touch = true, spf = true, pair = true;
    std::vector<float*> pptr;
    size_t part_cap = 0;
    XDigits xq;
    PadAtomicU64 gen;
    PadAtomicI32 next, done, next2, joined, closed, sleepers;
    std::atomic<bool> quit{false};
    std::atomic_flag in_call = ATOMIC_FLAG_INIT;
    int nthreads = 1;
    const bool use512 = cpu_use_avx512();                 // the kernel of this pool, chosen once
    const ek::AltKernel* ak = alt_kernel();
    Worker* workers = nullptr;
    std::vector<std::thread> threads;
    std::vector<u64> masks;
    HANDLE sem = nullptr;
    int64_t spin_ticks = 0;
    DWORD_PTR caller_old = 0;
    DWORD caller_tid = 0;

    void run(Worker& w);
    void worker_main(int t);
    void park(uint64_t last);
};


void Pool::Impl::run(Worker& w) {
    int k = next.v.fetch_add(1, std::memory_order_relaxed);
    while (k < total) {
        float* out = w.lpart + (size_t)(w.lused++) * NO;
        pptr[(size_t)k] = out;
        w.dirty = true;
        const int e = k / NTASK, u = k % NTASK;
        const int kn = next.v.fetch_add(1, std::memory_order_relaxed);
        const u8* pf = nullptr;
        const u8* pfe = nullptr;
        if (kn < total && next_pf > 0) {
            const u8* r = recs[kn / NTASK];
            pf = alt_w1_stream(r, kn % NTASK);
            pfe = pf + next_pf;
            if (spf) alt_hint_next(r, kn % NTASK);           // and the first lines of its scale units
        }
        if (use512) avx512::run_task(w.ts, xq, recs[e], u, out, pf, pfe, touch, spf, pair);
        else ak->task(xq, recs[e], u, out, w.ts, pf, pfe, touch);
        done.v.fetch_add(1, std::memory_order_release);
        k = kn;
    }
    while (done.v.load(std::memory_order_acquire) < total) _mm_pause();
    for (int k2 = next2.v.fetch_add(1, std::memory_order_relaxed); k2 < total2; k2 = next2.v.fetch_add(1, std::memory_order_relaxed)) {
        const int e = k2 / (NO / 64), sl = (k2 % (NO / 64)) * 64;
        if (use512) avx512::reduce_slice(pptr.data() + (size_t)e * NTASK, sl, outs[e] + sl);
        else ek::kernel_ops_avx2().reduce_each(pptr.data() + (size_t)e * NTASK, NTASK, sl, outs[e] + sl);
    }
}

void Pool::Impl::park(uint64_t last) {
    sleepers.v.fetch_add(1);
    if (gen.v.load() != last || quit.load()) {
        int32_t s = sleepers.v.load();
        while (s > 0) { if (sleepers.v.compare_exchange_weak(s, s - 1)) return; }
    }
    WaitForSingleObject(sem, INFINITE);
}

void Pool::Impl::worker_main(int t) {
    if (!masks.empty()) SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)masks[(size_t)t]);
    Worker& w = workers[t];
    uint64_t last = 0;
    for (;;) {
        int64_t t0 = 0;
        unsigned spins = 0;
        uint64_t g;
        for (;;) {
            g = gen.v.load(std::memory_order_acquire);
            if (g != last) break;
            if (quit.load(std::memory_order_relaxed)) return;
            _mm_pause();
            if ((++spins & 255) == 0) {
                const int64_t now = qpc_now();
                if (!t0) t0 = now;
                if (now - t0 >= spin_ticks) { park(last); t0 = 0; }
            }
        }
        last = g;
        if (quit.load(std::memory_order_relaxed)) return;
        joined.v.fetch_add(1);
        if (!closed.v.load()) run(w);
        joined.v.fetch_sub(1);
    }
}

Pool::Pool(const Options& opt) : impl_(new Impl) {
    Impl& I = *impl_;
    I.masks = opt.masks;
    I.nthreads = !opt.masks.empty() ? (int)opt.masks.size() : (opt.threads > 0 ? opt.threads : 1);
    if (I.nthreads > 64) I.nthreads = 64;
    LARGE_INTEGER f; QueryPerformanceFrequency(&f);
    I.spin_ticks = (int64_t)((double)opt.spin_us * (double)f.QuadPart / 1e6);
    I.sem = CreateSemaphoreW(nullptr, 0, 1 << 20, nullptr);
    I.workers = (Worker*)_aligned_malloc(sizeof(Worker) * (size_t)I.nthreads, 64);
    std::memset((void*)I.workers, 0, sizeof(Worker) * (size_t)I.nthreads);
    for (int t = 0; t < I.nthreads; t++) {
        I.workers[t].ts = _aligned_malloc(I.ak->scratch_bytes, 64);
        if (!I.workers[t].ts) { fputs("cx::Pool: out of memory\n", stderr); abort(); }
        std::memset(I.workers[t].ts, 0, I.ak->scratch_bytes);
    }
    I.closed.v.store(1);
    if (!I.masks.empty()) { I.caller_old = SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)I.masks[0]); I.caller_tid = GetCurrentThreadId(); }
    for (int t = 1; t < I.nthreads; t++) I.threads.emplace_back([this, t] { impl_->worker_main(t); });
}

Pool::~Pool() {
    Impl& I = *impl_;
    I.quit.store(true);
    I.gen.v.fetch_add(1);
    ReleaseSemaphore(I.sem, (LONG)I.nthreads, nullptr);
    for (auto& t : I.threads) t.join();
    if (I.caller_old && GetCurrentThreadId() == I.caller_tid) SetThreadAffinityMask(GetCurrentThread(), I.caller_old);
    CloseHandle(I.sem);
    for (int t = 0; t < I.nthreads; t++) {
        if (I.workers[t].lpart) _aligned_free(I.workers[t].lpart);
        _aligned_free(I.workers[t].ts);
    }
    _aligned_free(I.workers);
    delete impl_;
}

int Pool::threads() const { return impl_->nthreads; }

void Pool::evaluate_each(const float* x, const u8* const* records, int n, float* const* outs) {
    Impl& I = *impl_;
    if (n <= 0) return;
    if (I.in_call.test_and_set(std::memory_order_acquire)) { fputs("cx::Pool::evaluate_each: concurrent calls on one pool are not allowed\n", stderr); abort(); }
    I.x = x; I.recs = records; I.n = n; I.outs = outs;
    I.total = n * NTASK; I.total2 = n * (NO / 64);
    I.touch = touch_w2; I.spf = prefetch_scales; I.pair = pair_w1; I.next_pf = next_w1_prefetch < 0 ? 0 : next_w1_prefetch;
    if ((size_t)I.total > I.part_cap) {
        I.part_cap = (size_t)I.total;
        I.pptr.assign(I.part_cap, nullptr);
        for (int t = 0; t < I.nthreads; t++) {
            Worker& w = I.workers[t];
            if (w.lpart) _aligned_free(w.lpart);
            w.lpart = (float*)_aligned_malloc(I.part_cap * NO * sizeof(float), 64);
            if (!w.lpart) { fputs("cx::Pool::evaluate_each: out of memory\n", stderr); abort(); }
            w.lcap = (int)I.part_cap;
        }
    }
    for (int t = 0; t < I.nthreads; t++) I.workers[t].lused = 0;
    quantise_x_p2(x, I.xq);
    I.next.v.store(0, std::memory_order_relaxed);
    I.next2.v.store(0, std::memory_order_relaxed);
    I.done.v.store(0, std::memory_order_relaxed);
    I.closed.v.store(0);
    I.gen.v.fetch_add(1);
    if (I.sleepers.v.load() > 0) { const int32_t s = I.sleepers.v.exchange(0); if (s > 0) ReleaseSemaphore(I.sem, s, nullptr); }
    I.run(I.workers[0]);
    I.closed.v.store(1);
    while (I.joined.v.load() != 0) _mm_pause();
    for (int t = 0; t < I.nthreads; t++) I.workers[t].dirty = false;
    I.in_call.clear(std::memory_order_release);
}

} // namespace nc::cx
