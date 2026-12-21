// compact_avx512.cpp - the AVX-512 kernel of the compact expert record (see compact.h and compact_avx512.h).
// Its own translation unit, compiled with the AVX-512 sets (build.ps1: *_avx512.cpp), so that no other code of the
// program is compiled for AVX-512. Only the arithmetic lives here: the thread pool (cx::Pool), the encoder, the
// expander and the scalar evaluator are in compact.cpp, compiled for the program's baseline.
#define NOMINMAX
#include "compact_avx512.h"

#include <cstdint>
#include <cstring>
#include <immintrin.h>

#pragma clang fp contract(off)

namespace nc::cx {

namespace {
inline u64 rd64(const u8* p) { u64 v; memcpy(&v, p, 8); return v; }
inline u16 rd16(const u8* p) { u16 v; memcpy(&v, p, 2); return v; }
inline u32 rd32(const u8* p) { u32 v; memcpy(&v, p, 4); return v; }
} // namespace

// ================================================================================================ AVX-512 kernel
namespace {

#define CX_INLINE inline __attribute__((always_inline))

alignas(64) const float TBLF[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
struct Tbl1 { alignas(64) uint8_t v[64]; constexpr Tbl1() : v() { const int m2[8] = {0, 1, 2, 3, 4, 6, 8, 12}; for (int k = 0; k < 64; k++) { const int c = k & 15; v[k] = (uint8_t)((c & 8) ? 12 - m2[c & 7] : 12 + m2[c & 7]); } } };
constexpr Tbl1 TBL1{};

CX_INLINE __m512 bytes_to_scale(__m128i b16) {     // 16 scale bytes -> 2^(s-127) (s == 0: the denormal 2^-127), as ek::scale16
    const __m512i v = _mm512_slli_epi32(_mm512_cvtepu8_epi32(b16), 23);
    return _mm512_castsi512_ps(_mm512_max_epu32(v, _mm512_set1_epi32(0x00400000)));
}
CX_INLINE __m512 scale16(const u8* p) { return bytes_to_scale(_mm_loadu_si128((const __m128i*)p)); }

// per width w = 1..4: lane i of the replicated palette takes entry i mod 2^w (so the bits of an index above its w low
// bits never matter: vpermps reads 4 bits). w = 1, 2 (the 16 fields fit in one dword: ~96 % of the W1 units and
// > 99 % of the W2 units of Nano): dword broadcast, vpsrlvd by w*i in lane i, vpermps -- one shuffle per 16 scales,
// like the raw path's vpmovzxbd. w = 3, 4: vpmultishiftqb puts the bits w*i .. w*i+7 of the broadcast qword into the
// low byte of dword i (the other bytes are ignored by vpermps), then vpermps.
struct RepTables { alignas(16) u8 v[5][16]; };
struct CtlTables { alignas(64) u8 v[5][64]; };
struct ShfTables { alignas(64) u32 v[5][16]; };
constexpr RepTables make_rep() { RepTables t{}; for (int w = 1; w <= 4; w++) for (int i = 0; i < 16; i++) t.v[w][i] = (u8)(i & ((1 << w) - 1)); return t; }
constexpr CtlTables make_ctl() { CtlTables t{}; for (int w = 1; w <= 4; w++) for (int i = 0; i < 16; i++) t.v[w][4 * i] = (u8)(w * i); return t; }
constexpr ShfTables make_shf() { ShfTables t{}; for (int w = 1; w <= 2; w++) for (int i = 0; i < 16; i++) t.v[w][i] = (u32)(w * i); return t; }
constexpr RepTables PAL_REP = make_rep();
constexpr CtlTables PAL_CTL = make_ctl();
constexpr ShfTables PAL_SHF = make_shf();

// a decoded scale unit: w, its index (or raw byte) stream, the palette as 16 replicated fp32 lanes, multishift control
struct Unit {
    int w;
    const u8* idx;
    __m512 pal;
    __m512i ctrl;
    size_t size;
};
CX_INLINE void open_unit(const u8* p, int V, Unit& U) {
    const int w = p[0];
    U.w = w;
    if (w == 0) {
        const u32 v = (u32)p[1] << 23;
        U.pal = _mm512_castsi512_ps(_mm512_set1_epi32((int)(v > 0x00400000u ? v : 0x00400000u)));
        U.idx = p + 2;
        U.size = 2;
        return;
    }
    if (w == 8) { U.idx = p + 1; U.size = 1 + (size_t)16 * V; return; }
    const int np = 1 << w;
    const __m128i pb = _mm_permutexvar_epi8(_mm_load_si128((const __m128i*)PAL_REP.v[w]), _mm_loadu_si128((const __m128i*)(p + 1)));
    U.pal = bytes_to_scale(pb);
    U.ctrl = w <= 2 ? _mm512_load_si512((const void*)PAL_SHF.v[w]) : _mm512_load_si512((const void*)PAL_CTL.v[w]);
    U.idx = p + 1 + np;
    U.size = 1 + (size_t)np + (size_t)2 * w * V;
}
// scale vector v of a unit; MODE 0 = one value, 2 = palette with w = 1, 2, 4 = palette with w = 3, 4, 8 = raw bytes
template <int MODE>
CX_INLINE __m512 unit_vec(const Unit& U, int v) {
    if (MODE == 0) return U.pal;
    if (MODE == 8) return scale16(U.idx + 16 * (size_t)v);
    if (MODE == 2) {
        const __m512i s = _mm512_set1_epi32((int)rd32(U.idx + (size_t)2 * U.w * v));
        return _mm512_permutexvar_ps(_mm512_srlv_epi32(s, U.ctrl), U.pal);
    }
    const __m512i s = _mm512_set1_epi64((long long)rd64(U.idx + (size_t)2 * U.w * v));
    return _mm512_permutexvar_ps(_mm512_multishift_epi64_epi8(U.ctrl, s), U.pal);
}

using XDigits = ek::XDigits;          // the layout of ek::Pool's digits (an AltKernel task receives them as they are)
CX_INLINE __m512i bcast4(const int8_t* p) { int v; memcpy(&v, p, 4); return _mm512_set1_epi32(v); }

// W1 of one group of r packed rows (FULL: r == 16, tiles `ts` bytes apart: 256 alone, 512 inside an interleaved pair)
// -> 16 pre-activations (lanes >= r: 0)
template <int MODE, bool FULL>
CX_INLINE __m512 w1_group(const u8* gp, int r, size_t ts_full, const Unit& U, const XDigits& xq) {
    const __m512i T1 = _mm512_load_si512(TBL1.v);
    const size_t ls = FULL ? 64 : (size_t)4 * r, ts = FULL ? ts_full : (size_t)16 * r;
    const __mmask64 lm = FULL ? ~0ull : ((1ull << (4 * r)) - 1);
    __m512 z = _mm512_setzero_ps();
    for (int b = 0; b < NB1; b++) {
        const u8* t = gp + ts * b;
        __m512i l0 = _mm512_set1_epi32(xq.corr[0][b]), l1 = _mm512_set1_epi32(xq.corr[1][b]), l2 = _mm512_set1_epi32(xq.corr[2][b]);
        __m512i h0 = _mm512_setzero_si512(), h1 = h0, h2 = h0;
        for (int q = 0; q < 4; q++) {
            // short group: a plain 64-byte load (the record always continues past the W1 codes: W2 codes, scales,
            // padding) whose bytes beyond the 4r of the line are zeroed
            const __m512i v = FULL ? _mm512_loadu_si512(t + 64 * q) : _mm512_maskz_mov_epi8(lm, _mm512_loadu_si512(t + ls * q));
            const __m512i wl = _mm512_permutexvar_epi8(v, T1);
            const __m512i wh = _mm512_permutexvar_epi8(_mm512_srli_epi16(v, 4), T1);
            const int o = 32 * b + 8 * q;
            l0 = _mm512_dpbusd_epi32(l0, wl, bcast4(xq.d[0] + o)); h0 = _mm512_dpbusd_epi32(h0, wh, bcast4(xq.d[0] + o + 4));
            l1 = _mm512_dpbusd_epi32(l1, wl, bcast4(xq.d[1] + o)); h1 = _mm512_dpbusd_epi32(h1, wh, bcast4(xq.d[1] + o + 4));
            l2 = _mm512_dpbusd_epi32(l2, wl, bcast4(xq.d[2] + o)); h2 = _mm512_dpbusd_epi32(h2, wh, bcast4(xq.d[2] + o + 4));
        }
        const __m512i D0 = _mm512_add_epi32(l0, h0), D1 = _mm512_add_epi32(l1, h1), D2 = _mm512_add_epi32(l2, h2);
        const __m512 f = _mm512_fmadd_ps(_mm512_cvtepi32_ps(D2), _mm512_set1_ps(65536.0f), _mm512_cvtepi32_ps(_mm512_add_epi32(_mm512_slli_epi32(D1, 8), D0)));
        z = _mm512_fmadd_ps(_mm512_mul_ps(f, _mm512_set1_ps(xq.half_step[b])), unit_vec<MODE>(U, b), z);
    }
    return z;
}
// an interleaved pair of full groups (tile b of the first at gp + 512 b, of the second 256 bytes further: one
// sequential stream), both in one loop: each group's operations and their order are those of w1_group
template <int M0, int M1>
CX_INLINE void w1_pair(const u8* gp, const Unit& U0, const Unit& U1, const XDigits& xq, __m512& z0, __m512& z1) {
    const __m512i T1 = _mm512_load_si512(TBL1.v);
    __m512 a0 = _mm512_setzero_ps(), a1 = a0;
    for (int b = 0; b < NB1; b++) {
        const u8* t0 = gp + 512 * (size_t)b;
        const u8* t1 = t0 + 256;
        const __m512i c0 = _mm512_set1_epi32(xq.corr[0][b]), c1 = _mm512_set1_epi32(xq.corr[1][b]), c2 = _mm512_set1_epi32(xq.corr[2][b]);
        __m512i l0 = c0, l1 = c1, l2 = c2, h0 = _mm512_setzero_si512(), h1 = h0, h2 = h0;
        __m512i m0 = c0, m1 = c1, m2 = c2, k0 = h0, k1 = h0, k2 = h0;
        for (int q = 0; q < 4; q++) {
            const __m512i v = _mm512_loadu_si512(t0 + 64 * q), u = _mm512_loadu_si512(t1 + 64 * q);
            const __m512i wl = _mm512_permutexvar_epi8(v, T1), wh = _mm512_permutexvar_epi8(_mm512_srli_epi16(v, 4), T1);
            const __m512i ul = _mm512_permutexvar_epi8(u, T1), uh = _mm512_permutexvar_epi8(_mm512_srli_epi16(u, 4), T1);
            const int o = 32 * b + 8 * q;
            const __m512i x0 = bcast4(xq.d[0] + o), y0 = bcast4(xq.d[0] + o + 4), x1 = bcast4(xq.d[1] + o), y1 = bcast4(xq.d[1] + o + 4);
            const __m512i x2 = bcast4(xq.d[2] + o), y2 = bcast4(xq.d[2] + o + 4);
            l0 = _mm512_dpbusd_epi32(l0, wl, x0); h0 = _mm512_dpbusd_epi32(h0, wh, y0);
            l1 = _mm512_dpbusd_epi32(l1, wl, x1); h1 = _mm512_dpbusd_epi32(h1, wh, y1);
            l2 = _mm512_dpbusd_epi32(l2, wl, x2); h2 = _mm512_dpbusd_epi32(h2, wh, y2);
            m0 = _mm512_dpbusd_epi32(m0, ul, x0); k0 = _mm512_dpbusd_epi32(k0, uh, y0);
            m1 = _mm512_dpbusd_epi32(m1, ul, x1); k1 = _mm512_dpbusd_epi32(k1, uh, y1);
            m2 = _mm512_dpbusd_epi32(m2, ul, x2); k2 = _mm512_dpbusd_epi32(k2, uh, y2);
        }
        const __m512 hsv = _mm512_set1_ps(xq.half_step[b]), M16 = _mm512_set1_ps(65536.0f);
        {
            const __m512i D0 = _mm512_add_epi32(l0, h0), D1 = _mm512_add_epi32(l1, h1), D2 = _mm512_add_epi32(l2, h2);
            const __m512 f = _mm512_fmadd_ps(_mm512_cvtepi32_ps(D2), M16, _mm512_cvtepi32_ps(_mm512_add_epi32(_mm512_slli_epi32(D1, 8), D0)));
            a0 = _mm512_fmadd_ps(_mm512_mul_ps(f, hsv), unit_vec<M0>(U0, b), a0);
        }
        {
            const __m512i D0 = _mm512_add_epi32(m0, k0), D1 = _mm512_add_epi32(m1, k1), D2 = _mm512_add_epi32(m2, k2);
            const __m512 f = _mm512_fmadd_ps(_mm512_cvtepi32_ps(D2), M16, _mm512_cvtepi32_ps(_mm512_add_epi32(_mm512_slli_epi32(D1, 8), D0)));
            a1 = _mm512_fmadd_ps(_mm512_mul_ps(f, hsv), unit_vec<M1>(U1, b), a1);
        }
    }
    z0 = a0; z1 = a1;
}
CX_INLINE int mode_of(int w) { return w == 0 ? 0 : w == 8 ? 8 : w <= 2 ? 2 : 4; }
template <bool FULL>
CX_INLINE __m512 w1_group_any(const u8* gp, int r, size_t ts, const Unit& U, const XDigits& xq) {
    if (U.w == 0) return w1_group<0, FULL>(gp, r, ts, U, xq);
    if (U.w == 8) return w1_group<8, FULL>(gp, r, ts, U, xq);
    if (U.w <= 2) return w1_group<2, FULL>(gp, r, ts, U, xq);
    return w1_group<4, FULL>(gp, r, ts, U, xq);
}
// an interleaved pair: the two-group loop when both units decode with a palette (w 1..4, every Nano pair in
// practice), else the two groups one after the other
CX_INLINE void w1_pair_any(const u8* gp, const Unit& U0, const Unit& U1, const XDigits& xq, bool pair, __m512& z0, __m512& z1) {
    const int m0 = mode_of(U0.w), m1 = mode_of(U1.w);
    if (pair && (m0 == 2 || m0 == 4) && (m1 == 2 || m1 == 4)) {
        if (m0 == 2) { if (m1 == 2) w1_pair<2, 2>(gp, U0, U1, xq, z0, z1); else w1_pair<2, 4>(gp, U0, U1, xq, z0, z1); }
        else         { if (m1 == 2) w1_pair<4, 2>(gp, U0, U1, xq, z0, z1); else w1_pair<4, 4>(gp, U0, U1, xq, z0, z1); }
        return;
    }
    z0 = w1_group_any<true>(gp, 16, 512, U0, xq);
    z1 = w1_group_any<true>(gp + 256, 16, 512, U1, xq);
}

// W2: one pass over N active columns of a block (as ek's w2_pass; LAST applies the unit's scales)
template <int N, bool FIRST, bool LAST, int MODE>
CX_INLINE void w2_pass(float* acc, float* out, const Unit& U, const u8* const* cols, const float* hv) {
    const __m512 T = _mm512_load_ps(TBLF);
    __m512 Th[N];
    for (int n = 0; n < N; n++) Th[n] = _mm512_mul_ps(T, _mm512_set1_ps(hv[n]));
    for (int c = 0; c < NO / 32; c++) {
        __m512 lo, hi;
        if (FIRST) { lo = _mm512_setzero_ps(); hi = lo; }
        else { lo = _mm512_load_ps(acc + 32 * c); hi = _mm512_load_ps(acc + 32 * c + 16); }
        for (int n = 0; n < N; n++) {
            const __m512i ix = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(cols[n] + 16 * c)));
            lo = _mm512_add_ps(lo, _mm512_permutexvar_ps(ix, Th[n]));
            hi = _mm512_add_ps(hi, _mm512_permutexvar_ps(_mm512_srli_epi32(ix, 4), Th[n]));
        }
        if (LAST) {
            _mm512_store_ps(out + 32 * c, _mm512_fmadd_ps(lo, unit_vec<MODE>(U, 2 * c), _mm512_load_ps(out + 32 * c)));
            _mm512_store_ps(out + 32 * c + 16, _mm512_fmadd_ps(hi, unit_vec<MODE>(U, 2 * c + 1), _mm512_load_ps(out + 32 * c + 16)));
        } else {
            _mm512_store_ps(acc + 32 * c, lo);
            _mm512_store_ps(acc + 32 * c + 16, hi);
        }
    }
}
template <int N, int MODE>
CX_INLINE void w2_pass_n(bool first, bool last, float* acc, float* out, const Unit& U, const u8* const* cols, const float* hv) {
    if (first) { if (last) w2_pass<N, true, true, MODE>(acc, out, U, cols, hv); else w2_pass<N, true, false, MODE>(acc, out, U, cols, hv); }
    else       { if (last) w2_pass<N, false, true, MODE>(acc, out, U, cols, hv); else w2_pass<N, false, false, MODE>(acc, out, U, cols, hv); }
}

// what one canonical task needs besides its record (the scratch of an AltKernel task)
struct alignas(64) TaskState {
    float acc[NO];
    float hg[64];
    const u8* pf_cur;
    const u8* pf_end;
    u32 sink;
};

CX_INLINE void prefetch_step(TaskState& w, int lines) {
    const u8* p = w.pf_cur;
    const u8* e = w.pf_end;
    for (; lines > 0 && p < e; lines--, p += 64) _mm_prefetch((const char*)p, _MM_HINT_T0);
    w.pf_cur = p;
}

template <int MODE>
void w2_block_m(TaskState& w, float* out, const u8* base, const float* hv, u32 mask, const Unit& U) {
    const u8* cols[32];
    float h[32];
    int n = 0;
    while (mask) { const int j = (int)_tzcnt_u32(mask); mask &= mask - 1; cols[n] = base + 384 * (size_t)j; h[n] = hv[j]; n++; }
    bool first = true;
    for (int k = 0; k < n;) {
        const int rem = n - k;
        const int nc = rem >= 8 ? 8 : rem >= 4 ? 4 : rem >= 2 ? 2 : 1;
        const bool last = nc == rem;
        prefetch_step(w, 4 * nc);
        switch (nc) {
        case 8:  w2_pass_n<8, MODE>(first, last, w.acc, out, U, cols + k, h + k); break;
        case 4:  w2_pass_n<4, MODE>(first, last, w.acc, out, U, cols + k, h + k); break;
        case 2:  w2_pass_n<2, MODE>(first, last, w.acc, out, U, cols + k, h + k); break;
        default: w2_pass_n<1, MODE>(first, last, w.acc, out, U, cols + k, h + k); break;
        }
        k += nc;
        first = false;
    }
}
inline void w2_block(TaskState& w, float* out, const u8* base, const float* hv, u32 mask, const Unit& U) {
    if (!mask) return;
    if (U.w == 0) w2_block_m<0>(w, out, base, hv, mask, U);
    else if (U.w == 8) w2_block_m<8>(w, out, base, hv, mask, U);
    else if (U.w <= 2) w2_block_m<2>(w, out, base, hv, mask, U);
    else w2_block_m<4>(w, out, base, hv, mask, U);
}


// one canonical task: units 64u .. 64u+63 of one expert -> its partial out[768] (from +0)
void run_task(TaskState& w, const XDigits& xq, const u8* rec, int u, float* out, bool touch, bool spf, bool pair) {
    std::memset(out, 0, sizeof(float) * NO);
    const u64 m = rd64(rec + MASK_OFF + 8 * u);
    const int p0 = rd16(rec + PREFIX_OFF + 2 * u);
    const int n = __builtin_popcountll(m);
    if (!n) return;
    const u8* tc = rec + CODES_OFF + 384ull * p0;
    const u8* sp = rec + rd32(rec + 20) + rd32(rec + SOFF_OFF + 4 * u);   // Header::scales_off at byte 20
    if (spf) {   // the task's scale units are read through a chain of dependent loads (a unit's size depends on its first byte):
        // request all their lines at once
        const u8* se = rec + rd32(rec + 20) + rd32(rec + SOFF_OFF + 4 * (u + 1)) + 16;
        for (const u8* p = (const u8*)((uintptr_t)sp & ~(uintptr_t)63); p < se; p += 64) _mm_prefetch((const char*)p, _MM_HINT_T0);
    }
    u64 hm = 0;
    Unit U;
    const int full = n >> 4, pairs = full >> 1;                           // layout: cx_w1_pos
    for (int p = 0; p < pairs; p++) {
        Unit U2;
        open_unit(sp, NB1, U);
        open_unit(sp + U.size, NB1, U2);
        sp += U.size + U2.size;
        __m512 z0, z1;
        w1_pair_any(tc + 12288ull * p, U, U2, xq, pair, z0, z1);
        const __m512 h0 = ek::act_ps(z0), h1 = ek::act_ps(z1);
        _mm512_store_ps(w.hg + 32 * p, h0);
        _mm512_store_ps(w.hg + 32 * p + 16, h1);
        hm |= ((u64)_mm512_cmp_ps_mask(h0, _mm512_setzero_ps(), _CMP_NEQ_UQ) | ((u64)_mm512_cmp_ps_mask(h1, _mm512_setzero_ps(), _CMP_NEQ_UQ) << 16)) << (32 * p);
    }
    for (int gi = 2 * pairs; 16 * gi < n; gi++) {                         // an unpaired full group, then the short group
        const int r = n - 16 * gi < 16 ? n - 16 * gi : 16;
        open_unit(sp, NB1, U);
        sp += U.size;
        const u8* gp = tc + 6144ull * gi;
        const __m512 z = r == 16 ? w1_group_any<true>(gp, 16, 256, U, xq) : w1_group_any<false>(gp, r, 0, U, xq);
        const __m512 h = ek::act_ps(z);
        _mm512_store_ps(w.hg + 16 * gi, h);
        hm |= (u64)_mm512_cmp_ps_mask(h, _mm512_setzero_ps(), _CMP_NEQ_UQ) << (16 * gi);
    }
    if (n < 64) hm &= (1ull << n) - 1;
    const int na = __builtin_popcount((u32)m), nb = n - na;
    const u8* c2 = rec + rd32(rec + 36) + 384ull * p0;                        // Header::w2_off at byte 36
    Unit UA, UB;
    if (na) { open_unit(sp, 48, UA); sp += UA.size; }
    if (nb) { open_unit(sp, 48, UB); sp += UB.size; }
    const u32 ma = na ? (u32)(hm & ((1ull << na) - 1)) : 0u;
    const u32 mb = nb ? (u32)((hm >> na) & ((1ull << nb) - 1)) : 0u;
    if (touch) {
        __m512i a = _mm512_setzero_si512();
        u64 t = hm;
        while (t) {
            const int k = (int)_tzcnt_u64(t); t &= t - 1;
            const u8* c = c2 + 384ull * k;
            a = _mm512_xor_si512(a, _mm512_loadu_si512(c + 192));
            a = _mm512_xor_si512(a, _mm512_loadu_si512(c));
            a = _mm512_xor_si512(a, _mm512_loadu_si512(c + 256));
            a = _mm512_xor_si512(a, _mm512_loadu_si512(c + 64));
            a = _mm512_xor_si512(a, _mm512_loadu_si512(c + 320));
            a = _mm512_xor_si512(a, _mm512_loadu_si512(c + 128));
        }
        w.sink ^= (u32)_mm512_cvtsi512_si32(a);
    }
    w2_block(w, out, c2, w.hg, ma, UA);
    w2_block(w, out, c2 + 384ull * na, w.hg + na, mb, UB);
}

// ---- the AltKernel of ek::Pool (avx512::alt_kernel() below)
static_assert(sizeof(TaskState) <= 4096, "task scratch");
void alt_task(const XDigits& xq, const u8* rec, int u, float* out, void* scratch, const u8* pf, const u8* pf_end, bool touch_w2) {
    TaskState& w = *(TaskState*)scratch;
    w.pf_cur = pf;
    w.pf_end = pf_end;
    run_task(w, xq, rec, u, out, touch_w2, true, true);       // prefetch_scales and pair_w1: cx::Pool's defaults
}
} // namespace
const u8* alt_w1_stream(const u8* rec, int u);
void alt_hint_next(const u8* rec, int u);
namespace {
const ek::AltKernel ALT_KERNEL = {alt_task, alt_w1_stream, alt_hint_next, sizeof(TaskState)};

} // namespace

namespace avx512 {
static_assert(sizeof(TaskState) <= TASK_SCRATCH, "task scratch");
void run_task(void* scratch, const ek::XDigits& xq, const u8* rec, int u, float* out, const u8* pf, const u8* pf_end, bool touch_w2,
              bool prefetch_scales, bool pair_w1) {
    TaskState& w = *(TaskState*)scratch;
    w.pf_cur = pf;
    w.pf_end = pf_end;
    nc::cx::run_task(w, xq, rec, u, out, touch_w2, prefetch_scales, pair_w1);
}
void reduce_slice(float* const* pp, int sl, float* o) {
    for (int t = 0; t < 4; t++) for (int c = 0; c < 4; c++) _mm_prefetch((const char*)(pp[t] + sl + 16 * c), _MM_HINT_T0);
    __m512 a[4];
    for (int c = 0; c < 4; c++) a[c] = _mm512_setzero_ps();
    for (int t = 0; t < NTASK; t++) {
        if (t + 4 < NTASK) for (int c = 0; c < 4; c++) _mm_prefetch((const char*)(pp[t + 4] + sl + 16 * c), _MM_HINT_T0);
        const float* p = pp[t] + sl;
        for (int c = 0; c < 4; c++) a[c] = _mm512_add_ps(a[c], _mm512_load_ps(p + 16 * c));
    }
    for (int c = 0; c < 4; c++) _mm512_storeu_ps(o + 16 * c, a[c]);
}
const ek::AltKernel* alt_kernel() { return &ALT_KERNEL; }
} // namespace avx512

} // namespace nc::cx
