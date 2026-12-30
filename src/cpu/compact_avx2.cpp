// compact_avx2.cpp - see compact_avx2.h. W1 and W2 are the integer and table arithmetic of the raw record's AVX2 kernel
// (expert_kernel_avx2.cpp, where the exactness of each step is explained) on the layout of the compact record (compact.h).
//
// What differs from compact_avx512.cpp: a scale unit is decoded to fp32 as a whole before its codes are read. One byte shuffle
// then serves every palette width, and the loops over the codes need no variant per width.
#define NOMINMAX
#include "compact_avx2.h"
#include "expert_kernel_avx2.h"

#include <cstdint>
#include <cstring>
#include <immintrin.h>

#pragma clang fp contract(off)

namespace nc::cx {

const u8* alt_w1_stream(const u8* rec, int u);     // compact.cpp
void alt_hint_next(const u8* rec, int u);

namespace {

#define CX_INLINE inline __attribute__((always_inline))

CX_INLINE u64 rd64(const u8* p) { u64 v; memcpy(&v, p, 8); return v; }
CX_INLINE u32 rd32(const u8* p) { u32 v; memcpy(&v, p, 4); return v; }
CX_INLINE u16 rd16(const u8* p) { u16 v; memcpy(&v, p, 2); return v; }
CX_INLINE __m256i ld(const u8* p) { return _mm256_loadu_si256((const __m256i*)p); }
CX_INLINE __m256i bcast4(const int8_t* p) { int v; memcpy(&v, p, 4); return _mm256_set1_epi32(v); }

using ek::XDigits;

// what one canonical task needs besides its record (the scratch of an AltKernel task)
struct alignas(64) TaskState {
    float acc[NO];              // partial sums of the W2 block being decoded
    float hg[64];               // activations of the task's live units
    float s1[NB1 * 16];         // scales of the W1 group being read
    float s2[2][NO];            // scales of the task's two W2 blocks
    const u8* pf_cur;           // prefetch cursor in the next task's W1 codes
    const u8* pf_end;
    u32 sink;
};

// ---- scales
CX_INLINE __m256 to_scale(__m256i s) {              // 8 dwords 0..254 -> 2^(s-127) (0: the denormal 2^-127), as scale8 of the raw kernel
    return _mm256_castsi256_ps(_mm256_max_epu32(_mm256_slli_epi32(s, 23), _mm256_set1_epi32(0x00400000)));
}
CX_INLINE __m256i bytes8(const u8* p) { return _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)p)); }

// The scale unit at p (V vectors of 16 scales) -> out[16 V]. Returns the unit's size in bytes. Eight fields of w bits are w
// bytes, so the fields 8i .. 8i+7 start at byte w i of the indices (4 bytes are read there: at most 3 past the unit, TAIL_PAD).
size_t unit_scales(const u8* p, int V, float* out) {
    const int w = p[0], n = 2 * V;
    if (w == 0) {
        const __m256 s = to_scale(_mm256_set1_epi32(p[1]));
        for (int i = 0; i < n; i++) _mm256_store_ps(out + 8 * i, s);
        return 2;
    }
    if (w == 8) {
        for (int i = 0; i < n; i++) _mm256_store_ps(out + 8 * i, to_scale(bytes8(p + 1 + 8 * i)));
        return 1 + (size_t)16 * V;
    }
    const int np = 1 << w;
    const u8* idx = p + 1 + np;
    // vpshufb: the low byte of a dword takes a palette entry, the other three (bit 7 set) become 0. Entries past the palette
    // are index bytes that no field reaches.
    const __m256i pal = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(p + 1)));
    const __m256i sh = _mm256_mullo_epi32(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), _mm256_set1_epi32(w));
    const __m256i field = _mm256_set1_epi32(np - 1), rest = _mm256_set1_epi32((int)0x80808000u);
    for (int i = 0; i < n; i++) {
        const __m256i f = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)rd32(idx + (size_t)w * i)), sh), field);
        _mm256_store_ps(out + 8 * i, to_scale(_mm256_shuffle_epi8(pal, _mm256_or_si256(f, rest))));
    }
    return 1 + (size_t)np + (size_t)2 * w * V;
}

// ---- W1: 8 packed rows -> 8 pre-activations (w1_half_i24 of the raw kernel). t: the rows' bytes in line 0 of tile 0; tiles
// are `ts` bytes apart, the 4 lines of a tile `ls`. sc: the scales of the 8 rows for block 0, those of block b 16 b further.
// Rows past the end of a short group read bytes that follow it in the record: any codes give a finite sum with their scale,
// and the caller drops those lanes.
__m256 w1_half(const u8* t, size_t ts, size_t ls, const float* sc, const XDigits& xq) {
    alignas(16) static const u8 CODES[16] = {12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0};      // 12 + 2 * value
    const __m256i tbl = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i*)CODES));
    const __m256i m0f = _mm256_set1_epi8(0x0F), one = _mm256_set1_epi16(1);
    __m256 z = _mm256_setzero_ps();
    for (int b = 0; b < NB1; b++, t += ts) {
        __m256i l0 = _mm256_setzero_si256(), l1 = l0, l2 = l0, h0 = l0, h1 = l0, h2 = l0;
#pragma GCC unroll 4
        for (int q = 0; q < 4; q++) {                      // i16 sums: at most 4 * 2 * 24 * 128 = 24576, never saturated
            const __m256i v = ld(t + ls * (size_t)q);
            const __m256i wl = _mm256_shuffle_epi8(tbl, _mm256_and_si256(v, m0f));
            const __m256i wh = _mm256_shuffle_epi8(tbl, _mm256_and_si256(_mm256_srli_epi16(v, 4), m0f));
            const int o = 32 * b + 8 * q;
            l0 = _mm256_add_epi16(l0, _mm256_maddubs_epi16(wl, bcast4(xq.d[0] + o)));
            h0 = _mm256_add_epi16(h0, _mm256_maddubs_epi16(wh, bcast4(xq.d[0] + o + 4)));
            l1 = _mm256_add_epi16(l1, _mm256_maddubs_epi16(wl, bcast4(xq.d[1] + o)));
            h1 = _mm256_add_epi16(h1, _mm256_maddubs_epi16(wh, bcast4(xq.d[1] + o + 4)));
            l2 = _mm256_add_epi16(l2, _mm256_maddubs_epi16(wl, bcast4(xq.d[2] + o)));
            h2 = _mm256_add_epi16(h2, _mm256_maddubs_epi16(wh, bcast4(xq.d[2] + o + 4)));
        }
        const auto sum = [&](__m256i l, __m256i h, int d) {
            return _mm256_add_epi32(_mm256_add_epi32(_mm256_madd_epi16(l, one), _mm256_madd_epi16(h, one)), _mm256_set1_epi32(xq.corr[d][b]));
        };
        const __m256i D0 = sum(l0, h0, 0), D1 = sum(l1, h1, 1), D2 = sum(l2, h2, 2);
        const __m256 f = _mm256_fmadd_ps(_mm256_cvtepi32_ps(D2), _mm256_set1_ps(65536.0f), _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_slli_epi32(D1, 8), D0)));
        z = _mm256_fmadd_ps(_mm256_mul_ps(f, _mm256_set1_ps(xq.half_step[b])), _mm256_load_ps(sc + 16 * b), z);
    }
    return z;
}

// ---- W2: one pass over N active columns of a block; the last pass applies the block's scales (w2_pass_finite of the raw
// kernel: an activation is finite and >= +0, so 8 table entries and the sign bit of the code give the 16-entry table's bits)
template <int N, bool FIRST, bool LAST>
void w2_pass(float* acc, float* out, const float* sc, const u8* const* cols, const float* hv) {
    alignas(32) static const float MAG[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    const __m256 sign = _mm256_set1_ps(-0.0f);
    __m256 T[N];
    for (int n = 0; n < N; n++) T[n] = _mm256_mul_ps(_mm256_load_ps(MAG), _mm256_set1_ps(hv[n]));
    for (int c = 0; c < NO / 16; c++) {                    // 8 bytes of a column: rows o .. o+7 (low nibbles) and o+16 .. o+23
        const int o = 32 * (c >> 1) + 8 * (c & 1);
        __m256 lo = FIRST ? _mm256_setzero_ps() : _mm256_load_ps(acc + o);
        __m256 hi = FIRST ? _mm256_setzero_ps() : _mm256_load_ps(acc + o + 16);
#pragma GCC unroll 4
        for (int n = 0; n < N; n++) {
            const __m256i ix = bytes8(cols[n] + 8 * c);
            const __m256 sl = _mm256_and_ps(_mm256_castsi256_ps(_mm256_slli_epi32(ix, 28)), sign);
            const __m256 sh = _mm256_and_ps(_mm256_castsi256_ps(_mm256_slli_epi32(ix, 24)), sign);
            lo = _mm256_add_ps(lo, _mm256_xor_ps(_mm256_permutevar8x32_ps(T[n], ix), sl));
            hi = _mm256_add_ps(hi, _mm256_xor_ps(_mm256_permutevar8x32_ps(T[n], _mm256_srli_epi32(ix, 4)), sh));
        }
        if (LAST) {
            _mm256_store_ps(out + o, _mm256_fmadd_ps(lo, _mm256_load_ps(sc + o), _mm256_load_ps(out + o)));
            _mm256_store_ps(out + o + 16, _mm256_fmadd_ps(hi, _mm256_load_ps(sc + o + 16), _mm256_load_ps(out + o + 16)));
        } else {
            _mm256_store_ps(acc + o, lo);
            _mm256_store_ps(acc + o + 16, hi);
        }
    }
}
template <int N>
CX_INLINE void w2_pass_n(bool first, bool last, float* acc, float* out, const float* sc, const u8* const* cols, const float* hv) {
    if (first) { if (last) w2_pass<N, true, true>(acc, out, sc, cols, hv); else w2_pass<N, true, false>(acc, out, sc, cols, hv); }
    else       { if (last) w2_pass<N, false, true>(acc, out, sc, cols, hv); else w2_pass<N, false, false>(acc, out, sc, cols, hv); }
}
void w2_block(TaskState& w, float* out, const u8* base, const float* h, u32 mask, const float* sc) {
    const u8* cols[32];
    float hv[32];
    int n = 0;
    for (; mask; mask &= mask - 1, n++) {
        const int j = (int)_tzcnt_u32(mask);
        cols[n] = base + 384 * (size_t)j;
        hv[n] = h[j];
    }
    for (int k = 0, nc; k < n; k += nc) {
        const int rem = n - k;
        nc = rem >= 4 ? 4 : rem >= 2 ? 2 : 1;              // 4 tables, lo, hi, sign and scratch fit in the 16 registers
        const bool first = k == 0, last = nc == rem;
        for (int l = 0; l < 4 * nc && w.pf_cur < w.pf_end; l++, w.pf_cur += 64) _mm_prefetch((const char*)w.pf_cur, _MM_HINT_T0);
        if (nc == 4) w2_pass_n<4>(first, last, w.acc, out, sc, cols + k, hv + k);
        else if (nc == 2) w2_pass_n<2>(first, last, w.acc, out, sc, cols + k, hv + k);
        else w2_pass_n<1>(first, last, w.acc, out, sc, cols + k, hv + k);
    }
}

// one canonical task: units 64u .. 64u+63 of one expert -> its partial out[768] (from +0)
void alt_task(const XDigits& xq, const u8* rec, int u, float* out, void* scratch, const u8* pf, const u8* pf_end, bool touch_w2) {
    TaskState& w = *(TaskState*)scratch;
    w.pf_cur = pf;
    w.pf_end = pf_end;
    memset(out, 0, sizeof(float) * NO);
    const u64 m = rd64(rec + MASK_OFF + 8 * u);
    const int n = (int)_mm_popcnt_u64(m);
    if (!n) return;
    Header hd;
    memcpy(&hd, rec, sizeof hd);
    const int p0 = rd16(rec + PREFIX_OFF + 2 * u);
    const u8* tc = rec + CODES_OFF + 384ull * p0;
    const u8* sp = rec + hd.scales_off + rd32(rec + SOFF_OFF + 4 * u);
    // the position of a unit depends on the size of the one before it: request all their lines at once
    const u8* se = rec + hd.scales_off + rd32(rec + SOFF_OFF + 4 * (u + 1)) + TAIL_PAD;
    for (const u8* p = (const u8*)((uintptr_t)sp & ~(uintptr_t)63); p < se; p += 64) _mm_prefetch((const char*)p, _MM_HINT_T0);

    u64 hm = 0;                                            // units whose activation is not 0
    const int paired = n >> 5 << 1;                        // groups that belong to an interleaved pair (compact.h, W1 CODES)
    for (int gi = 0; 16 * gi < n; gi++) {
        const int r = n - 16 * gi < 16 ? n - 16 * gi : 16;
        const u8* gp = gi < paired ? tc + 12288ull * (gi >> 1) + 256 * (gi & 1) : tc + 6144ull * gi;
        const size_t ts = gi < paired ? 512 : (size_t)16 * r, ls = (size_t)4 * r;
        sp += unit_scales(sp, NB1, w.s1);
        for (int k = 0; k < r; k += 8) {
            const __m256 h = ek::act_ps_avx2(w1_half(gp + 4 * k, ts, ls, w.s1 + k, xq));
            _mm256_store_ps(w.hg + 16 * gi + k, h);
            hm |= (u64)(u32)_mm256_movemask_ps(_mm256_cmp_ps(h, _mm256_setzero_ps(), _CMP_NEQ_UQ)) << (16 * gi + k);
        }
    }
    if (n < 64) hm &= (1ull << n) - 1;

    const int na = (int)_mm_popcnt_u32((u32)m);            // live units of block 2u; the others are block 2u+1's
    const u8* c2 = rec + hd.w2_off + 384ull * p0;
    if (na) sp += unit_scales(sp, 48, w.s2[0]);
    if (na < n) unit_scales(sp, 48, w.s2[1]);
    if (touch_w2) {                                        // the lines of the active columns, from both halves (task_w2_avx2)
        u32 a = 0;
        for (u64 t = hm; t; t &= t - 1) {
            const u8* c = c2 + 384ull * _tzcnt_u64(t);
            for (int l = 0; l < 192; l += 64) a ^= rd32(c + 192 + l) ^ rd32(c + l);
        }
        w.sink ^= a;
        *(volatile u32*)&w.sink = w.sink;
    }
    w2_block(w, out, c2, w.hg, (u32)(hm & ((1ull << na) - 1)), w.s2[0]);
    if (na < n) w2_block(w, out, c2 + 384ull * na, w.hg + na, (u32)(hm >> na), w.s2[1]);
}

const ek::AltKernel ALT_KERNEL = {alt_task, alt_w1_stream, alt_hint_next, sizeof(TaskState)};

} // namespace

namespace avx2 {

const ek::AltKernel* alt_kernel() { return &ALT_KERNEL; }

void copy_nt(u8* dst, const u8* src, size_t n) {
    if ((uintptr_t)dst & 31) { memcpy(dst, src, n); return; }
    size_t i = 0;
    for (; i + 32 <= n; i += 32) _mm256_stream_si256((__m256i*)(dst + i), ld(src + i));
    _mm_sfence();
    memcpy(dst + i, src + i, n - i);
}

} // namespace avx2
} // namespace nc::cx
