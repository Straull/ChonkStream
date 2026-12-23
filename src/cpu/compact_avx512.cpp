// compact_avx512.cpp - the AVX-512 kernel of the compact expert record (see compact.h and compact_avx512.h).
// Its own translation unit, compiled with the AVX-512 sets (build.ps1: *_avx512.cpp), so that no other code of the
// program is compiled for AVX-512. Only the arithmetic lives here: the thread pool (cx::Pool), the encoder, the
// expander and the scalar evaluator are in compact.cpp, compiled for the program's baseline.
#define NOMINMAX
#include "compact_avx512.h"
#include "conv_avx512.h"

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

// ================================================================================================ compact -> canonical bytes
namespace {
using namespace conv512;

// scale units: 4 index vectors (16 fields of w bits each) -> 64 bytes, vector v in 128-bit lane v
struct UnpackTables {
    alignas(64) u8 qw[5][64];       // vpermb: the 8 bytes from the start of vector v into both qwords of lane v
    alignas(64) u8 sh[5][64];       // vpmultishiftqb: bit offset of field L
    constexpr UnpackTables() : qw(), sh() {
        for (int w = 1; w <= 4; w++)
            for (int v = 0; v < 4; v++)
                for (int L = 0; L < 16; L++) {
                    const int src = 2 * w * v + (L & 7);
                    qw[w][16 * v + L] = (u8)(src < 8 * w ? src : 63);      // (byte 63 of the load is zero: at most 32 are read)
                    sh[w][16 * v + L] = (u8)(w * L);
                }
    }
};
constexpr UnpackTables UNP{};
struct ByteUnit {
    int w;
    const u8* idx;
    __m512i pal, qw, sh, mask;
    size_t size;
};
CX_INLINE void open_bytes(const u8* p, int V, ByteUnit& U) {
    const int w = p[0];
    U.w = w;
    if (w == 0) { U.pal = _mm512_set1_epi8((char)p[1]); U.idx = p + 2; U.size = 2; return; }
    if (w == 8) { U.idx = p + 1; U.size = 1 + (size_t)16 * V; return; }
    const int np = 1 << w;
    U.pal = _mm512_broadcast_i32x4(_mm_maskz_loadu_epi8((__mmask16)((1u << np) - 1), p + 1));
    U.qw = _mm512_load_si512((const void*)UNP.qw[w]);
    U.sh = _mm512_load_si512((const void*)UNP.sh[w]);
    U.mask = _mm512_set1_epi8((char)(np - 1));
    U.idx = p + 1 + np;
    U.size = 1 + (size_t)np + (size_t)2 * w * V;
}
CX_INLINE __m512i bytes4(const ByteUnit& U, int v) {        // the scale bytes of vectors v .. v + 3 (v a multiple of 4)
    if (U.w == 0) return U.pal;
    if (U.w == 8) return _mm512_loadu_si512((const void*)(U.idx + (size_t)16 * v));
    const __m512i raw = _mm512_maskz_loadu_epi64((__mmask8)((1u << U.w) - 1), U.idx + (size_t)2 * U.w * v);
    const __m512i f = _mm512_and_si512(_mm512_multishift_epi64_epi8(U.sh, _mm512_permutexvar_epi8(U.qw, raw)), U.mask);
    return _mm512_shuffle_epi8(U.pal, f);
}
alignas(64) const u8 ZERO_COL[384] = {};
struct TileMem {                                             // 512 bytes of every W2 row, on the heap of the threads that convert
    u8* p = nullptr;
    ~TileMem() { if (p) _mm_free(p); }
    u8* get() { if (!p) p = (u8*)_mm_malloc((size_t)NO * 512, 64); if (!p) die("out of memory for a conversion buffer"); return p; }
};
} // namespace

namespace avx512 {

void to_canonical(const u8* rec, u8* can, int mode) {
    Header h;
    memcpy(&h, rec, 64);
    u8* const w1n = can;
    u8* const w1s = w1n + ek::CANON_W1_NIB;
    u8* const w2n = w1s + ek::CANON_W1_SCALE;
    u8* const w2s = w2n + ek::CANON_W2_NIB;
    const bool nt = mode != 0 && ((uintptr_t)can & 63) == 0;
    alignas(64) u8 s2[NB2][NO];                              // W2 scale bytes by block, then transposed
    const u8* col[NH];                                       // W2 column of every unit
    memset(w1s, 127, ek::CANON_W1_SCALE);
    memset(s2, 0, sizeof s2);
    const u8* const sc = rec + h.scales_off;
    const __m512i sperm = _mm512_load_si512(TB.sc_inv), zero = _mm512_setzero_si512();
    // ---- W1 codes and scales, and the W2 scales
    for (int u = 0; u < NTASK; u++) {
        const int p0 = rd16(rec + PREFIX_OFF + 2 * u);
        const u64 mask = rd64(rec + MASK_OFF + 8 * u);
        int live[64], n = 0;
        const u8* c2 = rec + h.w2_off + 384ull * p0;
        for (int k = 0; k < 64; k++) {
            const int j = 64 * u + k;
            if (mask >> k & 1) { live[n] = j; col[j] = c2 + 384ull * n; n++; continue; }
            col[j] = ZERO_COL;
            for (int i = 0; i < 6; i++) put(w1n + (size_t)j * 384 + 64 * i, zero, nt);
        }
        const u8* tc = rec + CODES_OFF + 384ull * p0;
        const u8* sp = sc + rd32(rec + SOFF_OFF + 4 * u);
        const int full = n >> 4, pairs = full >> 1;
        for (int gi = 0; 16 * gi < n; gi++) {
            const int r = gi < full ? 16 : n - 16 * full;
            const bool paired = gi < 2 * pairs;
            const u8* g = tc + (paired ? (size_t)12288 * (gi >> 1) + 256 * (size_t)(gi & 1) : (size_t)6144 * gi);
            const size_t ts = paired ? 512 : (size_t)16 * r, ls = (size_t)4 * r;
            const __mmask16 lm = (__mmask16)((1u << r) - 1);
            ByteUnit U;
            open_bytes(sp, NB1, U);
            sp += U.size;
            for (int k = 0; k < NB1 / 4; k++) {
                __m512i o[16], x[16];
                for (int j = 0; j < 16; j++) o[j] = w1_nib_inv(_mm512_maskz_loadu_epi32(lm, g + ts * (size_t)(4 * k + (j >> 2)) + ls * (size_t)(j & 3)));
                tr16_dwords(o, x);
                alignas(64) u32 s4[16];
                _mm512_store_si512((void*)s4, _mm512_permutexvar_epi8(sperm, bytes4(U, 4 * k)));
                for (int L = 0; L < r; L++) {
                    const size_t row = (size_t)live[16 * gi + L];
                    put(w1n + row * 384 + 64 * k, x[L], nt);
                    memcpy(w1s + row * NB1 + 4 * k, &s4[L], 4);
                }
            }
        }
        for (int B = 2 * u; B < 2 * u + 2; B++) {
            if (!((B & 1 ? mask >> 32 : mask) & 0xFFFFFFFFull)) continue;
            ByteUnit U;
            open_bytes(sp, 48, U);
            sp += U.size;
            for (int v = 0; v < 48; v += 4) _mm512_store_si512((void*)(s2[B] + 16 * v), bytes4(U, v));
        }
    }
    // ---- W2 codes, 128 columns (64 bytes of every row) at a time: the columns are read in the order of the record
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    const size_t row2 = NH / 2;
    static thread_local TileMem tl;
    u8* const tile = mode == 2 ? tl.get() : nullptr;
    for (int s = 0; s < (int)(row2 / 64); s++) {
        const u8* const* cc = col + 128 * s;
        for (int c = 0; c < 128; c++)                        // (all six lines of the columns of this step and, ahead, of the next)
            for (int i = 0; i < 6; i++) _mm_prefetch((const char*)(cc[c] + 64 * i + (cc[c] == ZERO_COL ? 0 : 49152)), _MM_HINT_T0);
        for (int ml = 0; ml < NO / 128; ml++) {
            __m512i e[64], od[64], te[64], to[64];
            for (int c = 0; c < 64; c++) { te[c] = ld(cc[2 * c] + 64 * ml); to[c] = ld(cc[2 * c + 1] + 64 * ml); }
            tr64_bytes(te, e);
            tr64_bytes(to, od);
            u8* base = mode == 2 ? tile + (size_t)128 * ml * 512 + 64 * (s & 7) : w2n + (size_t)128 * ml * row2 + 64 * s;
            const size_t step = mode == 2 ? 512 : row2;
            const bool st = nt && mode != 2;
            for (int mm = 0; mm < 4; mm++)
                for (int n = 0; n < 16; n++) {
                    const __m512i ev = e[16 * mm + n], ov = od[16 * mm + n];
                    put(base + (size_t)(32 * mm + n) * step, sel(m0f, ev, _mm512_slli_epi16(ov, 4)), st);
                    put(base + (size_t)(32 * mm + 16 + n) * step, sel(m0f, _mm512_srli_epi16(ev, 4), ov), st);
                }
        }
        if (mode == 2 && (s & 7) == 7)
            for (int o = 0; o < NO; o++)
                for (int i = 0; i < 8; i++) put(w2n + (size_t)o * row2 + 64 * (size_t)(s - 7 + i), ld(tile + (size_t)o * 512 + 64 * i), nt);
    }
    // ---- W2 scales
    for (int u = 0; u < NO / 64; u++)
        for (int s = 0; s < NB2 / 64; s++) {
            __m512i in[64], out[64];
            for (int c = 0; c < 64; c++) in[c] = ld(s2[64 * s + c] + 64 * u);
            tr64_bytes(in, out);
            for (int n = 0; n < 64; n++) put(w2s + (size_t)(64 * u + n) * NB2 + 64 * s, out[n], nt);
        }
    if (nt) _mm_sfence();
}

} // namespace avx512

// ================================================================================================ raw -> compact
namespace {
// put_unit of compact.cpp: one scale unit of V vectors of 16 bytes (V a multiple of 4), the lanes L >= r of every vector
// not valid. Writes at most 8 bytes past the unit.
size_t pack_unit(u8* dst, const u8* vals, int r, int V, int* w_out) {
    const int nz = V / 4;
    const u64 ok = r == 16 ? ~0ull : (u64)((1u << r) - 1) * 0x0001000100010001ull;
    __m512i v[12];
    u64 left[12];
    for (int i = 0; i < nz; i++) { v[i] = ld(vals + 64 * i); left[i] = ok; }
    u8 val[16];
    int d = 0;
    bool raw = false;
    for (int i = 0; i < nz && !raw; i++)
        while (left[i]) {                                    // the distinct values, in the order they appear
            if (d == 16) { raw = true; break; }
            const u8 x = vals[64 * i + (int)_tzcnt_u64(left[i])];
            val[d++] = x;
            const __m512i xx = _mm512_set1_epi8((char)x);
            for (int k = i; k < nz; k++) left[k] &= ~_mm512_cmpeq_epi8_mask(v[k], xx);
        }
    size_t p = 0;
    if (raw) {
        *w_out = 8;
        dst[p++] = 8;
        for (int i = 0; i < nz; i++, p += 64) _mm512_storeu_si512((void*)(dst + p), _mm512_mask_mov_epi8(_mm512_set1_epi8(127), ok, v[i]));
        return p;
    }
    for (int i = 1; i < d; i++) {                            // ascending
        const u8 x = val[i];
        int k = i;
        for (; k > 0 && val[k - 1] > x; k--) val[k] = val[k - 1];
        val[k] = x;
    }
    const int w = d <= 1 ? 0 : d <= 2 ? 1 : d <= 4 ? 2 : d <= 8 ? 3 : 4;
    *w_out = w;
    dst[p++] = (u8)w;
    if (w == 0) { dst[p++] = val[0]; return p; }
    const int np = 1 << w;
    for (int k = 0; k < np; k++) dst[p++] = k < d ? val[k] : val[d - 1];
    const u64 field = 0x0101010101010101ull * (u64)(np - 1);
    for (int i = 0; i < nz; i++) {
        __m512i ix = _mm512_setzero_si512();
        for (int k = 1; k < d; k++) ix = _mm512_mask_mov_epi8(ix, _mm512_cmpeq_epi8_mask(v[i], _mm512_set1_epi8((char)val[k])), _mm512_set1_epi8((char)k));
        alignas(64) u64 q[8];
        _mm512_store_si512((void*)q, _mm512_maskz_mov_epi8(ok, ix));
        for (int k = 0; k < 4; k++, p += 2 * (size_t)w) {
            const u64 acc = _pext_u64(q[2 * k], field) | _pext_u64(q[2 * k + 1], field) << (8 * w);
            memcpy(dst + p, &acc, 8);
        }
    }
    return p;
}
} // namespace

namespace avx512 {

size_t encode(const u8* raw, u8* out, Info* info) {
    Info I;
    const __m512i ff = _mm512_set1_epi8((char)0xFF), mag = _mm512_set1_epi8(0x77);
    for (int G = 0; G < NH / 16; G++)
        for (int k = 0; k < NB1 / 4; k++) I.n255 += (int)_mm_popcnt_u64(_mm512_cmpeq_epi8_mask(ld(raw + (size_t)G * ek::W1_GROUP_BYTES + (size_t)k * ek::W1_QUAD_BYTES), ff));
    u64 mask[NTASK] = {};
    for (int B = 0; B < NB2; B++) {
        const u8* bp = raw + ek::W1_BYTES + (size_t)B * ek::W2_BLOCK_BYTES;
        for (int i = 0; i < NO / 64; i++) I.n255 += (int)_mm_popcnt_u64(_mm512_cmpeq_epi8_mask(ld(bp + 64 * i), ff));
        u64 live = 0;                                        // a unit with a code that is not +0 / -0
        for (int c = 0; c < 32; c++) {
            const u8* col = bp + NO + (size_t)c * ek::W2_COL_BYTES;
            __m512i o = _mm512_ternarylogic_epi64(ld(col), ld(col + 64), ld(col + 128), 0xFE);
            o = _mm512_or_si512(o, _mm512_ternarylogic_epi64(ld(col + 192), ld(col + 256), ld(col + 320), 0xFE));
            live |= (u64)(_mm512_test_epi8_mask(o, mag) != 0) << c;
        }
        mask[B >> 1] |= live << (32 * (B & 1));
    }
    if (I.n255) { if (info) *info = I; return 0; }
    u16 prefix[NTASK + 1] = {};
    int n_live = 0;
    for (int u = 0; u < NTASK; u++) { prefix[u] = (u16)n_live; n_live += (int)_mm_popcnt_u64(mask[u]); }
    prefix[NTASK] = (u16)n_live;
    I.n_live = n_live;
    I.n_dead = NH - n_live;
    memset(out, 0, CODES_OFF);
    const u32 scales_off = CODES_OFF + 768u * (u32)n_live;
    u8* const sc = out + scales_off;
    size_t sp = 0;
    u32 soff[NTASK + 1] = {};
    alignas(64) u32 row[NB1 * 4][80];                        // tile line by tile line: the live rows of the task, close together
    alignas(64) u8 rs[NB1][80], vals[NB1 * 16];
    for (int u = 0; u < NTASK; u++) {
        soff[u] = (u32)sp;
        const u64 m = mask[u];
        const int n = prefix[u + 1] - prefix[u], full = n >> 4, pairs = full >> 1, r_last = n - 16 * full;
        const u8* const g0 = raw + (size_t)(4 * u) * ek::W1_GROUP_BYTES;
        u8* const tc = out + CODES_OFF + 384ull * prefix[u];
        int at[4];
        for (int g = 0, a = 0; g < 4; g++) { at[g] = a; a += (int)_mm_popcnt_u32((u32)(m >> (16 * g)) & 0xFFFF); }
        for (int b = 0; b < NB1; b++) {
            const size_t t = ek::w1_tile_off(b), s = ek::w1_scale_off(b);
            for (int q = 0; q < 4; q++)
                for (int g = 0; g < 4; g++)
                    _mm512_storeu_si512((void*)(row[4 * b + q] + at[g]),
                                        _mm512_maskz_compress_epi32((__mmask16)(m >> (16 * g)), ld(g0 + (size_t)g * ek::W1_GROUP_BYTES + t + 64 * (size_t)q)));
            for (int g = 0; g < 4; g++) {
                const __m512i x = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(g0 + (size_t)g * ek::W1_GROUP_BYTES + s)));
                _mm_storeu_si128((__m128i*)(rs[b] + at[g]), _mm512_cvtepi32_epi8(_mm512_maskz_compress_epi32((__mmask16)(m >> (16 * g)), x)));
            }
        }
        for (int gi = 0; 16 * gi < n; gi++) {
            const int r = gi < full ? 16 : r_last;
            const bool paired = gi < 2 * pairs;
            u8* const g = tc + (paired ? (size_t)12288 * (gi >> 1) + 256 * (size_t)(gi & 1) : (size_t)6144 * gi);
            const size_t ts = paired ? 512 : (size_t)16 * r, ls = (size_t)4 * r;
            const __mmask16 lm = (__mmask16)((1u << r) - 1);
            for (int b = 0; b < NB1; b++) {
                for (int q = 0; q < 4; q++) _mm512_mask_storeu_epi32(g + ts * (size_t)b + ls * (size_t)q, lm, ld((const u8*)(row[4 * b + q] + 16 * gi)));
                memcpy(vals + 16 * b, rs[b] + 16 * gi, 16);
            }
            int w;
            sp += pack_unit(sc + sp, vals, r, NB1, &w);
            I.w1_w[w]++;
            I.w1_units++;
        }
        u8* c2 = out + CODES_OFF + 384ull * (size_t)n_live + 384ull * prefix[u];
        for (int B = 2 * u; B < 2 * u + 2; B++) {
            const u8* bp = raw + ek::W1_BYTES + (size_t)B * ek::W2_BLOCK_BYTES;
            u32 lv = (u32)(m >> (32 * (B & 1)));
            if (!lv) continue;
            for (; lv; lv &= lv - 1, c2 += 384) {
                const u8* col = bp + NO + (size_t)_tzcnt_u32(lv) * ek::W2_COL_BYTES;
                for (int i = 0; i < 6; i++) put(c2 + 64 * i, ld(col + 64 * i), false);
            }
            int w;
            sp += pack_unit(sc + sp, bp, 16, 48, &w);
            I.w2_w[w]++;
            I.w2_units++;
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
    I.scale_bytes = sp;
    I.total = total;
    if (info) *info = I;
    return total;
}

void copy_nt(u8* dst, const u8* src, size_t n) {
    if ((uintptr_t)dst & 63) { memcpy(dst, src, n); return; }
    size_t i = 0;
    for (; i + 64 <= n; i += 64) put(dst + i, ld(src + i), true);
    _mm_sfence();
    memcpy(dst + i, src + i, n - i);
}

} // namespace avx512

} // namespace nc::cx
