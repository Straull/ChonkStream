// expert_kernel_avx2.cpp — x86-64-v3 (AVX2 + FMA + BMI2) routed-expert kernel.
//
// Produces BIT-FOR-BIT identical outputs to canon::eval_canonical (src/cpu/canon.h) and to the AVX-512 kernel:
//   * W1 i24: 4-bit nibble decode via vpshufb into u8 = 12 + 2w in [0, 24], exact dot products with vpmaddubsw
//     accumulated across the 4 quarters in i16 (|sum| <= 4 * 2 * 24 * 128 = 24576 < 32767: never saturates),
//     widened once per block via vpmaddwd, then exact canon.h fp32 scaling and FMA in block order.
//   * act_ps_avx2: exact same polynomial, FMA placements, non-contracted multiplies, and exact 2^n via integer
//     exponent shift (n is guaranteed an integer in [-58, 0], so n + 127 is always a normal exponent in [69, 127]).
//   * W2: exact same block/column order, strict sequential fp32 adds with no reassociation, FMA only for the block
//     scale multiply-add. For finite column activations (always true in evaluate_each), 8-entry vpermps + bit-3
//     sign XOR is mathematically bit-identical to the 16-entry table; non-finite weights in evaluate() use a
//     two-table vblendvps path to preserve exact IEEE NaN/Inf sign bits too.
//
// Compiled with -march=x86-64-v3 (no AVX-512 instructions) and `#pragma clang fp contract(off)`.
#include "expert_kernel_avx2.h"

#include <cmath>
#include <cstring>

#pragma clang fp contract(off)

namespace ek {

namespace {

#define EK_INLINE inline __attribute__((always_inline))

alignas(32) const float TBLF_POS[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
alignas(32) const float TBLF_NEG[8] = {-0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

// u8 table for vpshufb (replicated across both 128-bit lanes): entry k -> 12 + 2*value(k & 15) in [0, 24].
struct Tbl1Avx2 {
    alignas(32) uint8_t v[32];
    constexpr Tbl1Avx2() : v() {
        const int m2[8] = {0, 1, 2, 3, 4, 6, 8, 12};
        for (int k = 0; k < 16; k++) {
            const uint8_t val = (uint8_t)((k & 8) ? 12 - m2[k & 7] : 12 + m2[k & 7]);
            v[k] = val;
            v[16 + k] = val;
        }
    }
};
constexpr Tbl1Avx2 TBL1_256{};

// 8 scale bytes -> 2^(s-127) as fp32 (s == 0 -> exact subnormal 2^-127; unsigned max handles s >= 128).
EK_INLINE __m256 scale8(const uint8_t* p) {
    const __m256i v = _mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)p)), 23);
    return _mm256_castsi256_ps(_mm256_max_epu32(v, _mm256_set1_epi32(0x00400000)));
}

// 8-lane canonical activation, bit-for-bit identical to canon::act(z, 0.125f, 16.0f) and AVX-512 act_ps.
EK_INLINE __m256 act_ps_avx2(__m256 z) {
    const __m256 zero = _mm256_setzero_ps();
    // MAXPS returns its second operand when the first is NaN or (-0, +0): max(NaN, 0) = +0, max(-0, +0) = +0.
    const __m256 zz = _mm256_max_ps(z, zero);
    const __m256 a = _mm256_min_ps(_mm256_mul_ps(zz, _mm256_set1_ps(0.125f)), _mm256_set1_ps(40.0f));
    const __m256 na = _mm256_sub_ps(zero, a);
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(na, _mm256_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693145751953125f), na);
    r = _mm256_fnmadd_ps(n, _mm256_set1_ps(1.428606765330187e-06f), r);
    __m256 q = _mm256_set1_ps(1.0f / 5040);
    q = _mm256_fmadd_ps(q, r, _mm256_set1_ps(1.0f / 720));
    q = _mm256_fmadd_ps(q, r, _mm256_set1_ps(1.0f / 120));
    q = _mm256_fmadd_ps(q, r, _mm256_set1_ps(1.0f / 24));
    q = _mm256_fmadd_ps(q, r, _mm256_set1_ps(1.0f / 6));
    q = _mm256_fmadd_ps(q, r, _mm256_set1_ps(0.5f));
    const __m256 rr = _mm256_mul_ps(r, r);
    const __m256 p = _mm256_fmadd_ps(rr, q, r);
    // n is an exact integer in [-58, 0], so n + 127 is in [69, 127] (always a normal fp32 exponent).
    const __m256 s = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23));
    const __m256 sm1 = _mm256_sub_ps(s, _mm256_set1_ps(1.0f));
    const __m256 em1 = _mm256_fmadd_ps(s, p, sm1);
    const __m256 num = _mm256_sub_ps(zero, em1);
    const __m256 den = _mm256_add_ps(_mm256_set1_ps(2.0f), em1);
    const __m256 t = _mm256_div_ps(num, den);
    const __m256 c = _mm256_mul_ps(t, _mm256_set1_ps(16.0f));
    return _mm256_mul_ps(c, c);
}

// Decode 8 MXFP4 codes (low 4 bits of each i32 lane) to exact IEEE floats (including -0.0f for code 8).
EK_INLINE __m256 decode_mxfp4(const __m256i idx, const __m256 tpos, const __m256 sign_mask) {
    const __m256 mag = _mm256_permutevar8x32_ps(tpos, idx);
    const __m256 sgn = _mm256_and_ps(_mm256_castsi256_ps(_mm256_slli_epi32(idx, 28)), sign_mask);
    return _mm256_xor_ps(mag, sgn);
}

// ---- W1, fp32: one half (8 rows: row_off = 0 or 8) -> 8 pre-activations (bit-identical to AVX-512 w1_group_f32)
EK_INLINE __m256 w1_half_f32(const uint8_t* gp, const float* x, int row_off) {
    const __m256 tpos = _mm256_load_ps(TBLF_POS);
    const __m256 sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32((int)0x80000000u));
    const size_t byte_off = (size_t)row_off * 4;
    __m256 z = _mm256_setzero_ps();
    for (int b = 0; b < NB1; b++) {
        const uint8_t* t = gp + w1_tile_off(b) + byte_off;
        const float* xb = x + 32 * b;
        __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        for (int q = 0; q < 4; q++) {
            const __m256i v = _mm256_loadu_si256((const __m256i*)(t + 64 * q));
            const float* xq = xb + 8 * q;
            a0 = _mm256_fmadd_ps(decode_mxfp4(v, tpos, sign_mask), _mm256_set1_ps(xq[0]), a0);
            a1 = _mm256_fmadd_ps(decode_mxfp4(_mm256_srli_epi32(v, 8), tpos, sign_mask), _mm256_set1_ps(xq[1]), a1);
            a2 = _mm256_fmadd_ps(decode_mxfp4(_mm256_srli_epi32(v, 16), tpos, sign_mask), _mm256_set1_ps(xq[2]), a2);
            a3 = _mm256_fmadd_ps(decode_mxfp4(_mm256_srli_epi32(v, 24), tpos, sign_mask), _mm256_set1_ps(xq[3]), a3);
            a0 = _mm256_fmadd_ps(decode_mxfp4(_mm256_srli_epi32(v, 4), tpos, sign_mask), _mm256_set1_ps(xq[4]), a0);
            a1 = _mm256_fmadd_ps(decode_mxfp4(_mm256_srli_epi32(v, 12), tpos, sign_mask), _mm256_set1_ps(xq[5]), a1);
            a2 = _mm256_fmadd_ps(decode_mxfp4(_mm256_srli_epi32(v, 20), tpos, sign_mask), _mm256_set1_ps(xq[6]), a2);
            a3 = _mm256_fmadd_ps(decode_mxfp4(_mm256_srli_epi32(v, 28), tpos, sign_mask), _mm256_set1_ps(xq[7]), a3);
        }
        z = _mm256_fmadd_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)), scale8(gp + w1_scale_off(b) + row_off), z);
    }
    return z;
}

EK_INLINE __m256i bcast4(const int8_t* p) { int v; std::memcpy(&v, p, 4); return _mm256_set1_epi32(v); }

// ---- W1, integer i24: one half (8 rows: row_off = 0 or 8) -> 8 pre-activations (bit-identical to canon.h)
EK_INLINE __m256 w1_half_i24(const uint8_t* gp, const XDigits& xq, int row_off) {
    const __m256i T1 = _mm256_load_si256((const __m256i*)TBL1_256.v);
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256 c65536 = _mm256_set1_ps(65536.0f);
    const size_t byte_off = (size_t)row_off * 4;
    __m256 z = _mm256_setzero_ps();
    for (int b = 0; b < NB1; b++) {
        const uint8_t* t = gp + w1_tile_off(b) + byte_off;
        __m256i l0 = _mm256_setzero_si256(), l1 = l0, l2 = l0;
        __m256i h0 = l0, h1 = l0, h2 = l0;
        for (int q = 0; q < 4; q++) {
            const __m256i v = _mm256_loadu_si256((const __m256i*)(t + 64 * q));
            const __m256i wl = _mm256_shuffle_epi8(T1, _mm256_and_si256(v, m0f));
            const __m256i wh = _mm256_shuffle_epi8(T1, _mm256_and_si256(_mm256_srli_epi16(v, 4), m0f));
            const int o = 32 * b + 8 * q;
            const __m256i d0l = bcast4(xq.d[0] + o), d0h = bcast4(xq.d[0] + o + 4);
            const __m256i d1l = bcast4(xq.d[1] + o), d1h = bcast4(xq.d[1] + o + 4);
            const __m256i d2l = bcast4(xq.d[2] + o), d2h = bcast4(xq.d[2] + o + 4);
            const __m256i pl0 = _mm256_maddubs_epi16(wl, d0l), ph0 = _mm256_maddubs_epi16(wh, d0h);
            const __m256i pl1 = _mm256_maddubs_epi16(wl, d1l), ph1 = _mm256_maddubs_epi16(wh, d1h);
            const __m256i pl2 = _mm256_maddubs_epi16(wl, d2l), ph2 = _mm256_maddubs_epi16(wh, d2h);
            if (q == 0) {
                l0 = pl0; h0 = ph0;
                l1 = pl1; h1 = ph1;
                l2 = pl2; h2 = ph2;
            } else {
                l0 = _mm256_add_epi16(l0, pl0); h0 = _mm256_add_epi16(h0, ph0);
                l1 = _mm256_add_epi16(l1, pl1); h1 = _mm256_add_epi16(h1, ph1);
                l2 = _mm256_add_epi16(l2, pl2); h2 = _mm256_add_epi16(h2, ph2);
            }
        }
        const __m256i D0 = _mm256_add_epi32(_mm256_add_epi32(_mm256_madd_epi16(l0, ones16), _mm256_madd_epi16(h0, ones16)), _mm256_set1_epi32(xq.corr[0][b]));
        const __m256i D1 = _mm256_add_epi32(_mm256_add_epi32(_mm256_madd_epi16(l1, ones16), _mm256_madd_epi16(h1, ones16)), _mm256_set1_epi32(xq.corr[1][b]));
        const __m256i D2 = _mm256_add_epi32(_mm256_add_epi32(_mm256_madd_epi16(l2, ones16), _mm256_madd_epi16(h2, ones16)), _mm256_set1_epi32(xq.corr[2][b]));
        const __m256 f = _mm256_fmadd_ps(_mm256_cvtepi32_ps(D2), c65536, _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_slli_epi32(D1, 8), D0)));
        const __m256 a = _mm256_mul_ps(f, _mm256_set1_ps(xq.half_step[b]));
        z = _mm256_fmadd_ps(a, scale8(gp + w1_scale_off(b) + row_off), z);
    }
    return z;
}

// ---- W2: finite hv[n] path (all evaluate_each calls and all normal evaluate calls)
// Uses 1 YMM per column (Tpos * hv[n]) + sign XOR from nibble bit 3 (proven bit-identical for all finite hv[n]).
template <int N, bool FIRST, bool LAST>
EK_INLINE void w2_pass_finite(float* acc, float* out, const uint8_t* sc, const uint8_t* const* cols, const float* hv) {
    const __m256 T = _mm256_load_ps(TBLF_POS);
    const __m256 sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32((int)0x80000000u));
    __m256 Th[N];
    for (int n = 0; n < N; n++) Th[n] = _mm256_mul_ps(T, _mm256_set1_ps(hv[n]));
    for (int c = 0; c < W2_CHUNKS; c++) {
        for (int h = 0; h < 2; h++) {
            const int o_lo = 32 * c + 8 * h;
            const int o_hi = o_lo + 16;
            __m256 lo, hi;
            if (FIRST) { lo = _mm256_setzero_ps(); hi = lo; }
            else { lo = _mm256_load_ps(acc + o_lo); hi = _mm256_load_ps(acc + o_hi); }
            for (int n = 0; n < N; n++) {
                const __m256i ix = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(cols[n] + 16 * c + 8 * h)));
                const __m256 slo = _mm256_and_ps(_mm256_castsi256_ps(_mm256_slli_epi32(ix, 28)), sign_mask);
                const __m256 shi = _mm256_and_ps(_mm256_castsi256_ps(_mm256_slli_epi32(ix, 24)), sign_mask);
                lo = _mm256_add_ps(lo, _mm256_xor_ps(_mm256_permutevar8x32_ps(Th[n], ix), slo));
                hi = _mm256_add_ps(hi, _mm256_xor_ps(_mm256_permutevar8x32_ps(Th[n], _mm256_srli_epi32(ix, 4)), shi));
            }
            if (LAST) {
                _mm256_store_ps(out + o_lo, _mm256_fmadd_ps(lo, scale8(sc + o_lo), _mm256_load_ps(out + o_lo)));
                _mm256_store_ps(out + o_hi, _mm256_fmadd_ps(hi, scale8(sc + o_hi), _mm256_load_ps(out + o_hi)));
            } else {
                _mm256_store_ps(acc + o_lo, lo);
                _mm256_store_ps(acc + o_hi, hi);
            }
        }
    }
}

template <int N>
EK_INLINE void w2_pass_finite_n(bool first, bool last, float* acc, float* out, const uint8_t* sc, const uint8_t* const* cols, const float* hv) {
    if (first) { if (last) w2_pass_finite<N, true, true>(acc, out, sc, cols, hv); else w2_pass_finite<N, true, false>(acc, out, sc, cols, hv); }
    else       { if (last) w2_pass_finite<N, false, true>(acc, out, sc, cols, hv); else w2_pass_finite<N, false, false>(acc, out, sc, cols, hv); }
}

// Fallback for non-finite hv[n] (e.g. adversarial NaN/Inf router weight in evaluate()): preserves exact NaN sign bits.
static void w2_pass_nonfinite(bool first, bool last, float* acc, float* out, const uint8_t* sc, const uint8_t* col, float hv) {
    const __m256 hv_v = _mm256_set1_ps(hv);
    const __m256 Th_pos = _mm256_mul_ps(_mm256_load_ps(TBLF_POS), hv_v);
    const __m256 Th_neg = _mm256_mul_ps(_mm256_load_ps(TBLF_NEG), hv_v);
    for (int c = 0; c < W2_CHUNKS; c++) {
        for (int h = 0; h < 2; h++) {
            const int o_lo = 32 * c + 8 * h;
            const int o_hi = o_lo + 16;
            __m256 lo = first ? _mm256_setzero_ps() : _mm256_load_ps(acc + o_lo);
            __m256 hi = first ? _mm256_setzero_ps() : _mm256_load_ps(acc + o_hi);
            const __m256i ix = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(col + 16 * c + 8 * h)));
            const __m256i ix_hi = _mm256_srli_epi32(ix, 4);
            const __m256 mlo = _mm256_castsi256_ps(_mm256_slli_epi32(ix, 28));
            const __m256 mhi = _mm256_castsi256_ps(_mm256_slli_epi32(ix, 24));
            lo = _mm256_add_ps(lo, _mm256_blendv_ps(_mm256_permutevar8x32_ps(Th_pos, ix), _mm256_permutevar8x32_ps(Th_neg, ix), mlo));
            hi = _mm256_add_ps(hi, _mm256_blendv_ps(_mm256_permutevar8x32_ps(Th_pos, ix_hi), _mm256_permutevar8x32_ps(Th_neg, ix_hi), mhi));
            if (last) {
                _mm256_store_ps(out + o_lo, _mm256_fmadd_ps(lo, scale8(sc + o_lo), _mm256_load_ps(out + o_lo)));
                _mm256_store_ps(out + o_hi, _mm256_fmadd_ps(hi, scale8(sc + o_hi), _mm256_load_ps(out + o_hi)));
            } else {
                _mm256_store_ps(acc + o_lo, lo);
                _mm256_store_ps(acc + o_hi, hi);
            }
        }
    }
}

EK_INLINE __m256i touch_range(const uint8_t* p, size_t n, __m256i a) {
    for (size_t k = 0; k < n; k += 64) a = _mm256_xor_si256(a, _mm256_loadu_si256((const __m256i*)(p + k)));
    return a;
}

EK_INLINE void prefetch_step(Worker& w, int lines) {
    const uint8_t* p = w.pf_cur;
    const uint8_t* e = w.pf_end;
    for (; lines > 0 && p < e; lines--, p += 64) _mm_prefetch((const char*)p, _MM_HINT_T0);
    w.pf_cur = p;
}

EK_INLINE void w2_block(Worker& w, float* out, const uint8_t* blk, const float* hg, uint32_t mask) {
    if (!mask) return;
    const uint8_t* cols[32];
    float hv[32];
    int n = 0;
    bool all_finite = true;
    while (mask) {
        const int j = (int)_tzcnt_u32(mask);
        mask &= mask - 1;
        cols[n] = blk + NO + W2_COL_BYTES * j;
        hv[n] = hg[j];
        all_finite &= std::isfinite(hv[n]);
        n++;
    }
    if (!all_finite) {
        for (int k = 0; k < n; k++) {
            prefetch_step(w, 4);
            w2_pass_nonfinite(k == 0, k == n - 1, w.acc, out, blk, cols[k], hv[k]);
        }
        return;
    }
    bool first = true;
    for (int k = 0; k < n;) {
        const int rem = n - k;
        // 4 columns per pass fits cleanly inside 16 YMM registers with zero spills (4 Th + lo + hi + sign + scratch).
        const int nc = rem >= 4 ? 4 : rem >= 2 ? 2 : 1;
        const bool last = (nc == rem);
        prefetch_step(w, 4 * nc);
        switch (nc) {
        case 4:  w2_pass_finite_n<4>(first, last, w.acc, out, blk, cols + k, hv + k); break;
        case 2:  w2_pass_finite_n<2>(first, last, w.acc, out, blk, cols + k, hv + k); break;
        default: w2_pass_finite_n<1>(first, last, w.acc, out, blk, cols + k, hv + k); break;
        }
        k += nc;
        first = false;
    }
}

void task_w1_avx2(Worker& w, const XDigits& xq, const float* x, const uint8_t* ex, float g, int b0, int b1, int w1_kernel, bool each) {
    const __m256 gv = _mm256_set1_ps(g), zero = _mm256_setzero_ps();
    const bool i24 = w1_kernel == 1;
    for (int B = b0; B < b1; B++) {
        const uint8_t* gp0 = ex + (size_t)(2 * B) * W1_GROUP_BYTES;
        const uint8_t* gp1 = gp0 + W1_GROUP_BYTES;
        __m256 z0, z1, z2, z3;
        if (i24) {
            z0 = w1_half_i24(gp0, xq, 0); z1 = w1_half_i24(gp0, xq, 8);
            z2 = w1_half_i24(gp1, xq, 0); z3 = w1_half_i24(gp1, xq, 8);
        } else {
            z0 = w1_half_f32(gp0, x, 0); z1 = w1_half_f32(gp0, x, 8);
            z2 = w1_half_f32(gp1, x, 0); z3 = w1_half_f32(gp1, x, 8);
        }
        __m256 h0 = act_ps_avx2(z0), h1 = act_ps_avx2(z1), h2 = act_ps_avx2(z2), h3 = act_ps_avx2(z3);
        if (!each) {
            h0 = _mm256_mul_ps(h0, gv); h1 = _mm256_mul_ps(h1, gv);
            h2 = _mm256_mul_ps(h2, gv); h3 = _mm256_mul_ps(h3, gv);
        }
        float* hg = w.hg + (B - b0) * 32;
        _mm256_store_ps(hg, h0);
        _mm256_store_ps(hg + 8, h1);
        _mm256_store_ps(hg + 16, h2);
        _mm256_store_ps(hg + 24, h3);
        const uint32_t m =
            (uint32_t)_mm256_movemask_ps(_mm256_cmp_ps(h0, zero, _CMP_NEQ_UQ)) |
            ((uint32_t)_mm256_movemask_ps(_mm256_cmp_ps(h1, zero, _CMP_NEQ_UQ)) << 8) |
            ((uint32_t)_mm256_movemask_ps(_mm256_cmp_ps(h2, zero, _CMP_NEQ_UQ)) << 16) |
            ((uint32_t)_mm256_movemask_ps(_mm256_cmp_ps(h3, zero, _CMP_NEQ_UQ)) << 24);
        w.mask[B - b0] = m;
        const uint32_t pc = (uint32_t)_mm_popcnt_u32(m);
        w.cols += pc;
        w.blocks += (m != 0);
        w.bytes += 2 * W1_GROUP_BYTES + (m ? NO + W2_COL_BYTES * pc : 0);
    }
}

void task_w2_avx2(Worker& w, const uint8_t* ex, int b0, int b1, float* out, bool touch_w2) {
    const uint8_t* w2 = ex + W1_BYTES;
    if (touch_w2) {
        __m256i a = _mm256_setzero_si256();
        for (int B = b0; B < b1; B++) {
            uint32_t m = w.mask[B - b0];
            if (!m) continue;
            const uint8_t* blk = w2 + (size_t)B * W2_BLOCK_BYTES;
            a = touch_range(blk, NO, a);
            while (m) {
                const int j = (int)_tzcnt_u32(m); m &= m - 1;
                const uint8_t* c = blk + NO + W2_COL_BYTES * j;
                for (int l = 0; l < W2_COL_LINES / 2; l++) {
                    a = _mm256_xor_si256(a, _mm256_loadu_si256((const __m256i*)(c + 64 * (W2_COL_LINES / 2 + l))));
                    a = _mm256_xor_si256(a, _mm256_loadu_si256((const __m256i*)(c + 64 * l)));
                }
                if (W2_COL_LINES & 1) a = _mm256_xor_si256(a, _mm256_loadu_si256((const __m256i*)(c + 64 * (W2_COL_LINES - 1))));
            }
        }
        w.sink ^= (uint32_t)_mm_cvtsi128_si32(_mm256_castsi256_si128(a));
    }
    for (int B = b0; B < b1; B++) w2_block(w, out, w2 + (size_t)B * W2_BLOCK_BYTES, w.hg + (B - b0) * 32, w.mask[B - b0]);
}

void reduce_each_avx2(float* const* pp, int tpe, int sl, float* out) {
    for (int t = 0; t < 4 && t < tpe; t++)
        for (int c = 0; c < 4; c++) _mm_prefetch((const char*)(pp[t] + sl + 16 * c), _MM_HINT_T0);
    __m256 a[8];
    for (int c = 0; c < 8; c++) a[c] = _mm256_setzero_ps();
    for (int t = 0; t < tpe; t++) {
        if (t + 4 < tpe)
            for (int c = 0; c < 4; c++) _mm_prefetch((const char*)(pp[t + 4] + sl + 16 * c), _MM_HINT_T0);
        const float* p = pp[t] + sl;
        for (int c = 0; c < 8; c++) a[c] = _mm256_add_ps(a[c], _mm256_load_ps(p + 8 * c));
    }
    for (int c = 0; c < 8; c++) _mm256_storeu_ps(out + 8 * c, a[c]);
}

void reduce_eval_avx2(Worker* workers, int nthreads, float* out, Stats& st) {
    __m256 acc[NO / 8];
    for (int c = 0; c < NO / 8; c++) acc[c] = _mm256_setzero_ps();
    for (int t = 0; t < nthreads; t++) {
        Worker& w = workers[t];
        if (!w.dirty) continue;
        for (int c = 0; c < NO / 8; c++) acc[c] = _mm256_add_ps(acc[c], _mm256_load_ps(w.out + 8 * c));
        st.weight_bytes += w.bytes; st.active_columns += w.cols; st.active_blocks += w.blocks; st.threads_used++;
        w.bytes = 0; w.cols = 0; w.blocks = 0; w.dirty = false;
    }
    for (int c = 0; c < NO / 8; c++) _mm256_storeu_ps(out + 8 * c, acc[c]);
}

const KernelOps kOpsAvx2 = {task_w1_avx2, task_w2_avx2, reduce_each_avx2, reduce_eval_avx2, nullptr};

} // namespace

const KernelOps& kernel_ops_avx2() { return kOpsAvx2; }

void act_avx2_batch(const float* in, float* out, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(out + i, act_ps_avx2(_mm256_loadu_ps(in + i)));
    if (i < n) {
        alignas(32) float buf[8] = {}, res[8] = {};
        for (int k = 0; i + k < n; k++) buf[k] = in[i + k];
        _mm256_store_ps(res, act_ps_avx2(_mm256_load_ps(buf)));
        for (int k = 0; i + k < n; k++) out[i + k] = res[k];
    }
}

} // namespace ek
