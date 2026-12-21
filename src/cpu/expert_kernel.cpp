// expert_kernel.cpp - see expert_kernel.h for the layout and the API.
//
// Kernel summary
//   task  = (expert, `blocks_per_task` consecutive 32-hidden-unit blocks), claimed with one fetch_add.
//           A task streams its W1 row groups (13 KB per block), applies act, multiplies by g_e, builds a
//           32-bit "active" mask per block, then evaluates W2 for exactly those columns into a private
//           768-float accumulator. No thread ever waits for another one; the caller sums the accumulators.
//   W1    i24 (default): x is split once per call into 3 balanced base-256 digits per 32-block; per cache line
//               1 load, 2 vpermb, 6 vpdpbusd; the integer dot products are exact, the only rounding is the
//               24-bit quantisation of x per block (same order as fp32 rounding).
//         fp32: per cache line 1 load, 7 shifts, 8 vpermps (16-entry table), 8 FMA with broadcast x.
//   W2    touch pass (one plain 64-byte load per needed line), then per column and 32 outputs:
//         vpmovzxbd, vpsrld, 2 vpermps with the table pre-multiplied by h_j*g_e, 2 adds; up to 8 columns per
//         pass with the accumulators in registers; the last pass applies the block scales and adds into out.
#define NOMINMAX
#include "expert_kernel.h"
#include "canon.h"

#include <windows.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace ek {

// ====================================================================================================
// converter, inverse converter, scalar reference
// ====================================================================================================
static inline unsigned canon_get(const uint8_t* nib, size_t k) { return (nib[k >> 1] >> ((k & 1) * 4)) & 15u; }
static inline void canon_or(uint8_t* nib, size_t k, unsigned v) { nib[k >> 1] = (uint8_t)(nib[k >> 1] | (v << ((k & 1) * 4))); }

size_t convert_expert(const Canonical& src, uint8_t* rec) {
    std::memset(rec, 0, RECORD_BYTES);
    size_t bad = 0;
    for (int r = 0; r < NH; r++) {
        for (int b = 0; b < NB1; b++) { const uint8_t s = src.w1_scale[(size_t)r * NB1 + b]; bad += (s == 255); rec[w1_scale_pos(r, b)] = s; }
        for (int i = 0; i < NI; i++) {
            size_t p; int sh; w1_code_pos(r, i, p, sh);
            rec[p] = (uint8_t)(rec[p] | (canon_get(src.w1_nib, (size_t)r * NI + i) << sh));
        }
    }
    for (int o = 0; o < NO; o++) {
        for (int B = 0; B < NB2; B++) { const uint8_t s = src.w2_scale[(size_t)o * NB2 + B]; bad += (s == 255); rec[w2_scale_pos(o, B)] = s; }
        for (int j = 0; j < NH; j++) {
            size_t p; int sh; w2_code_pos(o, j, p, sh);
            rec[p] = (uint8_t)(rec[p] | (canon_get(src.w2_nib, (size_t)o * NH + j) << sh));
        }
    }
    return bad;
}

void unconvert_expert(const uint8_t* rec, const CanonicalMut& dst) {
    std::memset(dst.w1_nib, 0, CANON_W1_NIB);
    std::memset(dst.w2_nib, 0, CANON_W2_NIB);
    for (int r = 0; r < NH; r++) {
        for (int b = 0; b < NB1; b++) dst.w1_scale[(size_t)r * NB1 + b] = rec[w1_scale_pos(r, b)];
        for (int i = 0; i < NI; i++) { size_t p; int sh; w1_code_pos(r, i, p, sh); canon_or(dst.w1_nib, (size_t)r * NI + i, (rec[p] >> sh) & 15u); }
    }
    for (int o = 0; o < NO; o++) {
        for (int B = 0; B < NB2; B++) dst.w2_scale[(size_t)o * NB2 + B] = rec[w2_scale_pos(o, B)];
        for (int j = 0; j < NH; j++) { size_t p; int sh; w2_code_pos(o, j, p, sh); canon_or(dst.w2_nib, (size_t)o * NH + j, (rec[p] >> sh) & 15u); }
    }
}

static const double MAG[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
static inline double code_value(unsigned c) { const double m = MAG[c & 7]; return (c & 8) ? -m : m; }

void reference_evaluate(const float* x, const Canonical* experts, const float* weights, int n, double* out, uint64_t* zero_count) {
    std::vector<double> h(NH);
    uint64_t zc = 0;
    for (int o = 0; o < NO; o++) out[o] = 0.0;
    for (int e = 0; e < n; e++) {
        const Canonical& c = experts[e];
        for (int r = 0; r < NH; r++) {
            double z = 0;
            for (int b = 0; b < NB1; b++) {
                double s = 0;
                for (int i = 0; i < 32; i++) s += code_value(canon_get(c.w1_nib, (size_t)r * NI + 32 * b + i)) * (double)x[32 * b + i];
                z += std::ldexp(s, (int)c.w1_scale[(size_t)r * NB1 + b] - 127);
            }
            h[r] = act_ref(z);
            zc += (h[r] == 0.0);
        }
        const double g = (double)weights[e];
        for (int o = 0; o < NO; o++) {
            double y = 0;
            for (int B = 0; B < NB2; B++) {
                double s = 0;
                for (int j = 0; j < 32; j++) s += code_value(canon_get(c.w2_nib, (size_t)o * NH + 32 * B + j)) * h[32 * B + j];
                y += std::ldexp(s, (int)c.w2_scale[(size_t)o * NB2 + B] - 127);
            }
            out[o] += g * y;
        }
    }
    if (zero_count) *zero_count = zc;
}

// ====================================================================================================
// SIMD kernels
// ====================================================================================================
namespace {

constexpr int MAX_BPT = 8;                  // max blocks per task
#define EK_INLINE inline __attribute__((always_inline))

alignas(64) const float TBLF[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
// u8 table for vpermb: entry k -> 12 + 2*value(k & 15); replicated 4x so that the two garbage index bits are harmless
struct Tbl1 { alignas(64) uint8_t v[64]; constexpr Tbl1() : v() { const int m2[8] = {0, 1, 2, 3, 4, 6, 8, 12}; for (int k = 0; k < 64; k++) { const int c = k & 15; v[k] = (uint8_t)((c & 8) ? 12 - m2[c & 7] : 12 + m2[c & 7]); } } };
constexpr Tbl1 TBL1{};

// 16 scale bytes -> 2^(s-127) as fp32 (s == 0 -> the exact denormal 2^-127; s == 255 is not representable)
EK_INLINE __m512 scale16(const uint8_t* p) {
    const __m512i v = _mm512_slli_epi32(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)p)), 23);
    return _mm512_castsi512_ps(_mm512_max_epu32(v, _mm512_set1_epi32(0x00400000)));
}

// ---- W1, fp32: one row group (16 rows x NI inputs) -> 16 pre-activations ------------------------------
EK_INLINE __m512 w1_group_f32(const uint8_t* gp, const float* x) {
    const __m512 T = _mm512_load_ps(TBLF);
    __m512 z = _mm512_setzero_ps();
    for (int b = 0; b < NB1; b++) {
        const uint8_t* t = gp + w1_tile_off(b);
        const float* xb = x + 32 * b;
        __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        for (int q = 0; q < 4; q++) {
            const __m512i v = _mm512_loadu_si512(t + 64 * q);
            const float* xq = xb + 8 * q;
            a0 = _mm512_fmadd_ps(_mm512_permutexvar_ps(v, T), _mm512_set1_ps(xq[0]), a0);
            a1 = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(v, 8), T), _mm512_set1_ps(xq[1]), a1);
            a2 = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(v, 16), T), _mm512_set1_ps(xq[2]), a2);
            a3 = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(v, 24), T), _mm512_set1_ps(xq[3]), a3);
            a0 = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(v, 4), T), _mm512_set1_ps(xq[4]), a0);
            a1 = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(v, 12), T), _mm512_set1_ps(xq[5]), a1);
            a2 = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(v, 20), T), _mm512_set1_ps(xq[6]), a2);
            a3 = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(v, 28), T), _mm512_set1_ps(xq[7]), a3);
        }
        // the block scale is a power of two: applying it to the 32-term partial sum is exact
        z = _mm512_fmadd_ps(_mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3)), scale16(gp + w1_scale_off(b)), z);
    }
    return z;
}

// ---- W1, integer: x as 3 balanced base-256 digits per 32-block ----------------------------------------
struct XDigits {
    alignas(64) int8_t d[3][NI + 64];
    alignas(64) int32_t corr[3][NB1];     // -12 * sum of the digits of the block (cancels the +12 table offset)
    alignas(64) float half_step[NB1];     // 0.5 * quantisation step of the block
};
static void quantise_x(const float* x, XDigits& q) {
    const int M = 8355711;                // 127 * (1 + 256 + 65536)
    for (int b = 0; b < NB1; b++) {
        float mx = 0;
        for (int i = 0; i < 32; i++) { const float a = std::fabs(x[32 * b + i]); if (a > mx) mx = a; }
        const double step = (mx > 0 && mx <= 3.0e38f) ? (double)mx / M : 1.0;
        int sum[3] = {0, 0, 0};
        for (int i = 0; i < 32; i++) {
            double v = (double)x[32 * b + i] / step;
            if (!(v > -(double)M)) v = -(double)M;        // also maps NaN to -M (garbage in, garbage out, no UB)
            if (v > (double)M) v = (double)M;
            int X = (int)std::lrint(v);
            for (int d = 0; d < 3; d++) { const int dg = ((X + 128) & 255) - 128; q.d[d][32 * b + i] = (int8_t)dg; sum[d] += dg; X = (X - dg) >> 8; }
        }
        for (int d = 0; d < 3; d++) q.corr[d][b] = -12 * sum[d];
        q.half_step[b] = (float)(step * 0.5);
    }
}
// the canonical quantisation of src/cpu/canon.h (power-of-two step per block), AVX-512 bit-identical
static void quantise_x_p2(const float* x, XDigits& q) {
    const __m512 zero = _mm512_setzero_ps();
    const __m512 absmask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    const __m512 neg_qmax = _mm512_set1_ps(-(float)canon::QMAX);
    const __m512 pos_qmax = _mm512_set1_ps((float)canon::QMAX);
    const __m512i c128 = _mm512_set1_epi32(128);
    const __m512i c255 = _mm512_set1_epi32(255);
    for (int b = 0; b < NB1; b++) {
        const float* xb = x + 32 * b;
        const __m512 v0 = _mm512_loadu_ps(xb);
        const __m512 v1 = _mm512_loadu_ps(xb + 16);
        const __m512 a0 = _mm512_and_ps(v0, absmask);
        const __m512 a1 = _mm512_and_ps(v1, absmask);
        // _CMP_GT_OQ ignores NaN and -0 identically to `if (a > m) m = a` in canon::quant_block
        const __m512 p0 = _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(a0, zero, _CMP_GT_OQ), a0);
        const __m512 p1 = _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(a1, zero, _CMP_GT_OQ), a1);
        const float m = _mm512_reduce_max_ps(_mm512_max_ps(p0, p1));
        int k = 0;
        if (m > 0.0f && m <= 3.4028234663852886e38f) {
            k = 22 - std::ilogb(m);
            if (std::ldexp(m, k) > (float)canon::QMAX) k--;
        }
        const __m512 kv = _mm512_set1_ps((float)k);
        auto qhalf = [&](__m512 v, int off, int& s0, int& s1, int& s2) {
            __m512 r = _mm512_roundscale_ps(_mm512_scalef_ps(v, kv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            r = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(r, neg_qmax, _CMP_GT_OQ), neg_qmax, r);
            r = _mm512_min_ps(r, pos_qmax);
            __m512i X = _mm512_cvttps_epi32(r);
            const __m512i d0 = _mm512_sub_epi32(_mm512_and_si512(_mm512_add_epi32(X, c128), c255), c128);
            X = _mm512_srai_epi32(_mm512_sub_epi32(X, d0), 8);
            const __m512i d1 = _mm512_sub_epi32(_mm512_and_si512(_mm512_add_epi32(X, c128), c255), c128);
            X = _mm512_srai_epi32(_mm512_sub_epi32(X, d1), 8);
            const __m512i d2 = _mm512_sub_epi32(_mm512_and_si512(_mm512_add_epi32(X, c128), c255), c128);
            _mm_storeu_si128((__m128i*)(q.d[0] + off), _mm512_cvtepi32_epi8(d0));
            _mm_storeu_si128((__m128i*)(q.d[1] + off), _mm512_cvtepi32_epi8(d1));
            _mm_storeu_si128((__m128i*)(q.d[2] + off), _mm512_cvtepi32_epi8(d2));
            s0 += _mm512_reduce_add_epi32(d0);
            s1 += _mm512_reduce_add_epi32(d1);
            s2 += _mm512_reduce_add_epi32(d2);
        };
        int s0 = 0, s1 = 0, s2 = 0;
        qhalf(v0, 32 * b, s0, s1, s2);
        qhalf(v1, 32 * b + 16, s0, s1, s2);
        q.corr[0][b] = -12 * s0;
        q.corr[1][b] = -12 * s1;
        q.corr[2][b] = -12 * s2;
        q.half_step[b] = std::ldexp(1.0f, -k - 1);
    }
}
EK_INLINE __m512i bcast4(const int8_t* p) { int v; std::memcpy(&v, p, 4); return _mm512_set1_epi32(v); }
EK_INLINE __m512 w1_group_i24(const uint8_t* gp, const XDigits& xq) {
    const __m512i T1 = _mm512_load_si512(TBL1.v);
    __m512 z = _mm512_setzero_ps();
    for (int b = 0; b < NB1; b++) {
        const uint8_t* t = gp + w1_tile_off(b);
        __m512i l0 = _mm512_set1_epi32(xq.corr[0][b]), l1 = _mm512_set1_epi32(xq.corr[1][b]), l2 = _mm512_set1_epi32(xq.corr[2][b]);
        __m512i h0 = _mm512_setzero_si512(), h1 = h0, h2 = h0;
        for (int q = 0; q < 4; q++) {
            const __m512i v = _mm512_loadu_si512(t + 64 * q);
            const __m512i wl = _mm512_permutexvar_epi8(v, T1);                          // u8 = 12 + 2w, inputs 8q+0..3
            const __m512i wh = _mm512_permutexvar_epi8(_mm512_srli_epi16(v, 4), T1);    //               inputs 8q+4..7
            const int o = 32 * b + 8 * q;
            l0 = _mm512_dpbusd_epi32(l0, wl, bcast4(xq.d[0] + o)); h0 = _mm512_dpbusd_epi32(h0, wh, bcast4(xq.d[0] + o + 4));
            l1 = _mm512_dpbusd_epi32(l1, wl, bcast4(xq.d[1] + o)); h1 = _mm512_dpbusd_epi32(h1, wh, bcast4(xq.d[1] + o + 4));
            l2 = _mm512_dpbusd_epi32(l2, wl, bcast4(xq.d[2] + o)); h2 = _mm512_dpbusd_epi32(h2, wh, bcast4(xq.d[2] + o + 4));
        }
        const __m512i D0 = _mm512_add_epi32(l0, h0), D1 = _mm512_add_epi32(l1, h1), D2 = _mm512_add_epi32(l2, h2);
        const __m512 f = _mm512_fmadd_ps(_mm512_cvtepi32_ps(D2), _mm512_set1_ps(65536.0f), _mm512_cvtepi32_ps(_mm512_add_epi32(_mm512_slli_epi32(D1, 8), D0)));
        z = _mm512_fmadd_ps(_mm512_mul_ps(f, _mm512_set1_ps(xq.half_step[b])), scale16(gp + w1_scale_off(b)), z);
    }
    return z;
}

template <int M>
EK_INLINE void w1_group_i24_m(const uint8_t* gp, const XDigits* xqs, const int* toks, __m512* z_out) {
    const __m512i T1 = _mm512_load_si512(TBL1.v);
    for (int j = 0; j < M; j++) z_out[j] = _mm512_setzero_ps();
    for (int b = 0; b < NB1; b++) {
        const uint8_t* t = gp + w1_tile_off(b);
        __m512i a0[M], a1[M], a2[M];
        for (int j = 0; j < M; j++) {
            const XDigits& xq = xqs[toks[j]];
            a0[j] = _mm512_set1_epi32(xq.corr[0][b]);
            a1[j] = _mm512_set1_epi32(xq.corr[1][b]);
            a2[j] = _mm512_set1_epi32(xq.corr[2][b]);
        }
        for (int q = 0; q < 4; q++) {
            const __m512i v = _mm512_loadu_si512(t + 64 * q);
            const __m512i wl = _mm512_permutexvar_epi8(v, T1);
            const __m512i wh = _mm512_permutexvar_epi8(_mm512_srli_epi16(v, 4), T1);
            const int o = 32 * b + 8 * q;
            for (int j = 0; j < M; j++) {
                const XDigits& xq = xqs[toks[j]];
                const __m512i d0l = bcast4(xq.d[0] + o), d0h = bcast4(xq.d[0] + o + 4);
                const __m512i d1l = bcast4(xq.d[1] + o), d1h = bcast4(xq.d[1] + o + 4);
                const __m512i d2l = bcast4(xq.d[2] + o), d2h = bcast4(xq.d[2] + o + 4);
                a0[j] = _mm512_dpbusd_epi32(a0[j], wl, d0l); a0[j] = _mm512_dpbusd_epi32(a0[j], wh, d0h);
                a1[j] = _mm512_dpbusd_epi32(a1[j], wl, d1l); a1[j] = _mm512_dpbusd_epi32(a1[j], wh, d1h);
                a2[j] = _mm512_dpbusd_epi32(a2[j], wl, d2l); a2[j] = _mm512_dpbusd_epi32(a2[j], wh, d2h);
            }
        }
        const __m512 sc = scale16(gp + w1_scale_off(b));
        const __m512 c65k = _mm512_set1_ps(65536.0f);
        for (int j = 0; j < M; j++) {
            const XDigits& xq = xqs[toks[j]];
            const __m512 f = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a2[j]), c65k,
                                             _mm512_cvtepi32_ps(_mm512_add_epi32(_mm512_slli_epi32(a1[j], 8), a0[j])));
            z_out[j] = _mm512_fmadd_ps(_mm512_mul_ps(f, _mm512_set1_ps(xq.half_step[b])), sc, z_out[j]);
        }
    }
}

// ---- W2: one pass over N active columns of a block, all NO outputs --------------------------------------
//   FIRST   : the block accumulator starts at 0 (otherwise it is loaded from acc[])
//   LAST    : apply the block scales and add into out[] (otherwise store the partial sums to acc[])
//   OUT_ZERO: when LAST, treat out[] as +0 (skip loading out[])
template <int N, bool FIRST, bool LAST, bool OUT_ZERO = false>
EK_INLINE void w2_pass(float* acc, float* out, const uint8_t* sc, const uint8_t* const* cols, const float* hv) {
    const __m512 T = _mm512_load_ps(TBLF);
    const __m512 z0 = _mm512_setzero_ps();
    __m512 Th[N];
    for (int n = 0; n < N; n++) Th[n] = _mm512_mul_ps(T, _mm512_set1_ps(hv[n]));       // table of code * h_j * g_e
    for (int c = 0; c < W2_CHUNKS; c++) {
        __m512 lo, hi;
        if (FIRST) { lo = z0; hi = z0; }
        else { lo = _mm512_load_ps(acc + 32 * c); hi = _mm512_load_ps(acc + 32 * c + 16); }
        for (int n = 0; n < N; n++) {
            const __m512i ix = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(cols[n] + 16 * c)));
            lo = _mm512_add_ps(lo, _mm512_permutexvar_ps(ix, Th[n]));                         // outputs 32c .. 32c+15
            hi = _mm512_add_ps(hi, _mm512_permutexvar_ps(_mm512_srli_epi32(ix, 4), Th[n]));   // outputs 32c+16 .. 32c+31
        }
        if (LAST) {
            if (OUT_ZERO) {
                _mm512_store_ps(out + 32 * c, _mm512_fmadd_ps(lo, scale16(sc + 32 * c), z0));
                _mm512_store_ps(out + 32 * c + 16, _mm512_fmadd_ps(hi, scale16(sc + 32 * c + 16), z0));
            } else {
                _mm512_store_ps(out + 32 * c, _mm512_fmadd_ps(lo, scale16(sc + 32 * c), _mm512_load_ps(out + 32 * c)));
                _mm512_store_ps(out + 32 * c + 16, _mm512_fmadd_ps(hi, scale16(sc + 32 * c + 16), _mm512_load_ps(out + 32 * c + 16)));
            }
        } else {
            _mm512_store_ps(acc + 32 * c, lo);
            _mm512_store_ps(acc + 32 * c + 16, hi);
        }
    }
}
template <int N>
EK_INLINE void w2_pass_n(bool first, bool last, bool out_zero, float* acc, float* out, const uint8_t* sc, const uint8_t* const* cols, const float* hv) {
    if (first) {
        if (last) {
            if (out_zero) w2_pass<N, true, true, true>(acc, out, sc, cols, hv);
            else w2_pass<N, true, true, false>(acc, out, sc, cols, hv);
        } else w2_pass<N, true, false, false>(acc, out, sc, cols, hv);
    } else {
        if (last) {
            if (out_zero) w2_pass<N, false, true, true>(acc, out, sc, cols, hv);
            else w2_pass<N, false, true, false>(acc, out, sc, cols, hv);
        } else w2_pass<N, false, false, false>(acc, out, sc, cols, hv);
    }
}

// dense read of [p, p+n): pulls the bytes into L1/L2 with maximal memory-level parallelism
EK_INLINE __m512i touch_range(const uint8_t* p, size_t n, __m512i a) {
    for (size_t k = 0; k < n; k += 64) a = _mm512_xor_si512(a, _mm512_loadu_si512(p + k));
    return a;
}

struct alignas(64) Worker {
    float out[NO];                 // private output accumulator of this thread
    float acc[NO];                 // partial sums of the W2 block being decoded
    float hg[MAX_BPT * 32];        // g_e * act(z) of the current task
    uint32_t mask[MAX_BPT];        // active columns of each block of the current task
    alignas(64) float hg_g[4][MAX_BPT * 32];   // grouped tasks (m <= 4)
    uint32_t mask_g[4][MAX_BPT];
    const uint8_t* pf_cur;         // software prefetch cursor into the next task's W1 stream
    const uint8_t* pf_end;
    uint64_t bytes;
    uint32_t cols, blocks, sink;
    bool dirty;                    // out[] holds contributions of the current call
    // evaluate_each: this worker's task partials (its own memory: written here, read once by the reduce tasks)
    float* lpart;
    int lcap, lused;
    char pad[64];
};

EK_INLINE void prefetch_step(Worker& w, int lines) {
    const uint8_t* p = w.pf_cur;
    const uint8_t* e = w.pf_end;
    for (; lines > 0 && p < e; lines--, p += 64) _mm_prefetch((const char*)p, _MM_HINT_T1);
    w.pf_cur = p;
}

EK_INLINE bool w2_block(Worker& w, float* out, bool out_zero, const uint8_t* blk, const float* hg, uint32_t mask) {
    if (!mask) return false;                             // nothing active: not even the scales are read
    const uint8_t* cols[32];
    float hv[32];
    int n = 0;
    while (mask) { const int j = (int)_tzcnt_u32(mask); mask &= mask - 1; cols[n] = blk + NO + W2_COL_BYTES * j; hv[n] = hg[j]; n++; }
    bool first = true;
    for (int k = 0; k < n;) {
        const int rem = n - k;
        const int nc = rem >= 16 ? 16 : rem >= 8 ? 8 : rem >= 4 ? 4 : rem >= 2 ? 2 : 1;
        const bool last = (nc == rem);
        prefetch_step(w, 8 * nc);
        switch (nc) {
        case 16: w2_pass_n<16>(first, last, out_zero, w.acc, out, blk, cols + k, hv + k); break;
        case 8:  w2_pass_n<8>(first, last, out_zero, w.acc, out, blk, cols + k, hv + k); break;
        case 4:  w2_pass_n<4>(first, last, out_zero, w.acc, out, blk, cols + k, hv + k); break;
        case 2:  w2_pass_n<2>(first, last, out_zero, w.acc, out, blk, cols + k, hv + k); break;
        default: w2_pass_n<1>(first, last, out_zero, w.acc, out, blk, cols + k, hv + k); break;
        }
        k += nc;
        first = false;
    }
    return true;
}

struct alignas(64) PadAtomicI32 { std::atomic<int32_t> v{0}; char pad[60]; };
struct alignas(64) PadAtomicU64 { std::atomic<uint64_t> v{0}; char pad[56]; };

int64_t qpc_now() { LARGE_INTEGER c; QueryPerformanceCounter(&c); return c.QuadPart; }

// first logical CPU of every physical core, then the SMT siblings (processor group 0 only)
std::vector<DWORD_PTR> core_masks(int& physical_cores) {
    std::vector<DWORD_PTR> first, second;
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    std::vector<char> buf(len ? len : 1);
    if (len && GetLogicalProcessorInformationEx(RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf.data(), &len)) {
        for (DWORD off = 0; off < len;) {
            auto* p = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(buf.data() + off);
            if (p->Relationship == RelationProcessorCore && p->Processor.GroupMask[0].Group == 0) {
                const DWORD_PTR m = p->Processor.GroupMask[0].Mask;
                const DWORD_PTR lo = m & (~m + 1);
                if (lo) first.push_back(lo);
                const DWORD_PTR rest = m & ~lo;
                if (rest) second.push_back(rest & (~rest + 1));
            }
            off += p->Size;
        }
    }
    if (first.empty()) first.push_back(1);
    physical_cores = (int)first.size();
    first.insert(first.end(), second.begin(), second.end());
    return first;
}

// ---- placement from the process affinity mask (Pool::Options::leave_first_core)
struct UsableCore {
    DWORD_PTR first = 0;    // the lowest logical CPU of the core that the process may use
    DWORD_PTR rest = 0;     // its other allowed logical CPUs (SMT siblings)
    int eff = 0;            // EfficiencyClass (higher = more performant; 0 everywhere on a homogeneous processor)
};
static inline DWORD_PTR low_bit(DWORD_PTR m) { return m & (~m + 1); }
static int bit_index(DWORD_PTR m) { int i = 0; while (m > 1) { m >>= 1; i++; } return i; }

// Physical cores of processor group 0 that have at least one logical CPU in `allowed`, in the system's order.
static std::vector<UsableCore> usable_cores(DWORD_PTR allowed) {
    std::vector<UsableCore> cores;
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    std::vector<char> buf(len ? len : 1);
    if (len && GetLogicalProcessorInformationEx(RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf.data(), &len)) {
        for (DWORD off = 0; off < len;) {
            auto* p = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(buf.data() + off);
            if (p->Relationship == RelationProcessorCore && p->Processor.GroupMask[0].Group == 0) {
                const DWORD_PTR m = p->Processor.GroupMask[0].Mask & allowed;
                if (m) {
                    UsableCore c;
                    c.first = low_bit(m);
                    c.rest = m & ~c.first;
                    c.eff = (int)p->Processor.EfficiencyClass;
                    cores.push_back(c);
                }
            }
            off += p->Size;
        }
    }
    if (cores.empty())                       // topology unavailable: every allowed logical CPU counts as a core
        for (DWORD_PTR m = allowed; m; m &= m - 1) { UsableCore c; c.first = low_bit(m); cores.push_back(c); }
    return cores;
}

static std::string cpu_list(const std::vector<DWORD_PTR>& v) {
    std::string s;
    for (size_t i = 0; i < v.size(); i++) { if (i) s += ","; s += std::to_string(bit_index(v[i])); }
    return s;
}

} // namespace

// ====================================================================================================
// pool
// ====================================================================================================
struct Pool::Impl {
    // ---- shared, written by the caller only while no worker is inside a call (closed == true and joined == 0)
    struct Job {
        const float* x = nullptr;
        const uint8_t* const* experts = nullptr;
        const float* weights = nullptr;
        int n = 0, bpt = 2, tasks_per_expert = 0, total = 0, active = 0, next_pf = 0, w1_kernel = 0;
        bool touch_w2 = true;
        // evaluate_each: per-task partials part[task][NO], then reduce tasks (expert, 128-output slice)
        bool each = false;
        bool group = false;
        const CpuGroup* groups = nullptr;
        int ng = 0;
        float* part = nullptr;         // unused since the partials live with their workers (kept for the layout comment)
        float** pptr = nullptr;        // [total] the partial of every task
        float* const* outs = nullptr;
        int total2 = 0;
        int slice_w = 64;
    } job;
    XDigits xq[4];
    size_t part_cap = 0;           // tasks the per-worker partial buffers hold
    std::vector<float*> pptr_mem;  // [part_cap] partial of every task of the current call

    PadAtomicU64 gen;          // bumped once per evaluate(): "there is work"
    PadAtomicI32 next;         // next unclaimed task
    PadAtomicI32 done;         // tasks completed (evaluate_each)
    PadAtomicI32 next2;        // next unclaimed reduce task
    PadAtomicI32 joined;       // workers currently inside the call
    PadAtomicI32 closed;       // 1 = no worker may enter (Dekker pair with `joined`)
    PadAtomicI32 sleepers;     // workers blocked (or about to block) on `sem`
    std::atomic<bool> quit{false};
    std::atomic_flag in_call = ATOMIC_FLAG_INIT;   // guards against concurrent evaluate() on one pool

    int nthreads = 1;
    Worker* workers = nullptr;
    std::vector<std::thread> threads;
    std::vector<DWORD_PTR> masks;
    std::vector<DWORD_PTR> tmask;  // [nthreads] the logical CPU of every worker (tmask[0] = the caller's)
    std::string where;             // Pool::placement()
    HANDLE sem = nullptr;
    int64_t spin_ticks = 0;
    bool pin = true;
    DWORD caller_tid = 0;
    DWORD_PTR caller_old_mask = 0;
    // Phase 2.3: L3 pre-warming state (helper threads only)
    static constexpr int MAX_WARM = 16;
    const uint8_t* warm_ptrs[MAX_WARM] = {};
    int warm_n = 0;
    bool warm_w2 = true;
    bool warm_active = false;
    bool is_warm_job = false;
    PadAtomicI32 warm_abort;
    PadAtomicI32 warm_next;

    void task_w1(Worker& w, const uint8_t* ex, float g, int b0, int b1);
    bool task_w2(Worker& w, const uint8_t* ex, int b0, int b1, float* out, bool out_zero);
    void run_tasks(Worker& w);
    void run_group_tasks(Worker& w);
    void run_warm(Worker& w);
    void worker_main(int tid);
    void park(uint64_t last);
};

// W1 for blocks [b0, b1) of one expert -> w.hg (already multiplied by g) and w.mask
void Pool::Impl::task_w1(Worker& w, const uint8_t* ex, float g, int b0, int b1) {
    const __m512 gv = _mm512_set1_ps(g), zero = _mm512_setzero_ps();
    const float* x = job.x;
    const bool i24 = job.w1_kernel == 1;
    const bool each = job.each;
    for (int B = b0; B < b1; B++) {
        const uint8_t* gp = ex + (size_t)(2 * B) * W1_GROUP_BYTES;       // row groups 2B and 2B+1 = hidden units 32B .. 32B+31
        __m512 z0, z1;
        if (i24) { z0 = w1_group_i24(gp, xq[0]); z1 = w1_group_i24(gp + W1_GROUP_BYTES, xq[0]); }
        else     { z0 = w1_group_f32(gp, x);  z1 = w1_group_f32(gp + W1_GROUP_BYTES, x); }
        __m512 h0 = act_ps(z0), h1 = act_ps(z1);
        if (!each) { h0 = _mm512_mul_ps(h0, gv); h1 = _mm512_mul_ps(h1, gv); }      // unweighted in evaluate_each
        float* hg = w.hg + (B - b0) * 32;
        _mm512_store_ps(hg, h0);
        _mm512_store_ps(hg + 16, h1);
        // "active" = contributes something: h*g != 0 (NaN counts as active so that it propagates)
        const uint32_t m = (uint32_t)_mm512_cmp_ps_mask(h0, zero, _CMP_NEQ_UQ) | ((uint32_t)_mm512_cmp_ps_mask(h1, zero, _CMP_NEQ_UQ) << 16);
        w.mask[B - b0] = m;
        const uint32_t pc = (uint32_t)_mm_popcnt_u32(m);
        w.cols += pc;
        w.blocks += (m != 0);
        w.bytes += 2 * W1_GROUP_BYTES + (m ? NO + W2_COL_BYTES * pc : 0);
    }
}

// W2 for the active columns of blocks [b0, b1) -> out (returns true iff at least one block had an active column)
bool Pool::Impl::task_w2(Worker& w, const uint8_t* ex, int b0, int b1, float* out, bool out_zero) {
    const uint8_t* w2 = ex + W1_BYTES;
    if (job.touch_w2) {
        // Touch pass: one plain load per needed cache line, nothing else in the loop. This fetches the task's
        // W2 bytes at full memory-level parallelism; the decode below then runs out of L1/L2. Lines of a column
        // are visited in the order 3,0,4,1,5,2 so that no two consecutive accesses are adjacent lines.
        __m512i a = _mm512_setzero_si512();
        for (int B = b0; B < b1; B++) {
            uint32_t m = w.mask[B - b0];
            if (!m) continue;
            const uint8_t* blk = w2 + (size_t)B * W2_BLOCK_BYTES;
            a = touch_range(blk, NO, a);
            while (m) {
                const int j = (int)_tzcnt_u32(m); m &= m - 1;
                const uint8_t* c = blk + NO + W2_COL_BYTES * j;
                for (int l = 0; l < W2_COL_LINES / 2; l++) {
                    a = _mm512_xor_si512(a, _mm512_loadu_si512(c + 64 * (W2_COL_LINES / 2 + l)));
                    a = _mm512_xor_si512(a, _mm512_loadu_si512(c + 64 * l));
                }
                if (W2_COL_LINES & 1) a = _mm512_xor_si512(a, _mm512_loadu_si512(c + 64 * (W2_COL_LINES - 1)));
            }
        }
        w.sink ^= (uint32_t)_mm512_cvtsi512_si32(a);
    }
    bool wrote = false;
    for (int B = b0; B < b1; B++) {
        const bool oz = out_zero && !wrote;
        wrote |= w2_block(w, out, oz, w2 + (size_t)B * W2_BLOCK_BYTES, w.hg + (B - b0) * 32, w.mask[B - b0]);
    }
    if (w.pf_cur < w.pf_end) prefetch_step(w, 64);
    return wrote;
}

void Pool::Impl::run_tasks(Worker& w) {
    const int bpt = job.bpt, tpe = job.tasks_per_expert, total = job.total;
    const bool each = job.each;
    int k = next.v.fetch_add(1, std::memory_order_relaxed);
    while (k < total) {
        float* out = w.out;
        if (each) {                                          // the task's own partial, from +0, in this worker's memory
            out = w.lpart + (size_t)(w.lused++) * NO;
            w.dirty = true;
        } else if (!w.dirty) { std::memset(w.out, 0, sizeof(w.out)); w.dirty = true; }
        const int e = k / tpe, b0 = (k % tpe) * bpt, b1 = (b0 + bpt < NB2) ? b0 + bpt : NB2;
        const uint8_t* ex = job.experts[e];
        task_w1(w, ex, each ? 1.0f : job.weights[e], b0, b1);
        // claim the next task now: its W1 stream is prefetched while this task's W2 is decoded
        const int kn = next.v.fetch_add(1, std::memory_order_relaxed);
        if (kn < total && job.next_pf > 0) {
            w.pf_cur = job.experts[kn / tpe] + (size_t)(2 * ((kn % tpe) * bpt)) * W1_GROUP_BYTES;
            w.pf_end = w.pf_cur + job.next_pf;
        } else w.pf_cur = w.pf_end = nullptr;
        const bool wrote = task_w2(w, ex, b0, b1, out, each);
        if (each) {
            if (wrote) job.pptr[k] = out;
            else { job.pptr[k] = nullptr; w.lused--; }
            done.v.fetch_add(1, std::memory_order_release);
        }
        k = kn;
    }
    if (!each) return;
    // phase 2: once every task is complete, outs[e][slice] = +0 + part[e][0] + part[e][1] + ... (task order)
    while (done.v.load(std::memory_order_acquire) < total) _mm_pause();
    const int total2 = job.total2;
    const int sw = job.slice_w;
    const int nsl = NO / sw;
    if (sw == 32) {
        for (int k2 = next2.v.fetch_add(1, std::memory_order_relaxed); k2 < total2; k2 = next2.v.fetch_add(1, std::memory_order_relaxed)) {
            const int e = k2 / nsl, sl = (k2 % nsl) * 32;
            float* const* pp = job.pptr + (size_t)e * tpe;
            __m512 a0 = _mm512_setzero_ps(), a1 = a0;
            for (int t = 0; t < tpe; t++) {
                const float* p = pp[t];
                if (!p) continue;
                a0 = _mm512_add_ps(a0, _mm512_load_ps(p + sl));
                a1 = _mm512_add_ps(a1, _mm512_load_ps(p + sl + 16));
            }
            float* o = job.outs[e] + sl;
            _mm512_storeu_ps(o, a0);
            _mm512_storeu_ps(o + 16, a1);
        }
    } else {
        // slices of 64 outputs (4 vectors); the partials of a slice sit 3 KB apart in other cores' caches: prefetch 4 ahead
        for (int k2 = next2.v.fetch_add(1, std::memory_order_relaxed); k2 < total2; k2 = next2.v.fetch_add(1, std::memory_order_relaxed)) {
            const int e = k2 / nsl, sl = (k2 % nsl) * 64;
            float* const* pp = job.pptr + (size_t)e * tpe;
            for (int t = 0, pf = 0; t < tpe && pf < 4; t++) {
                if (!pp[t]) continue;
                for (int c = 0; c < 4; c++) _mm_prefetch((const char*)(pp[t] + sl + 16 * c), _MM_HINT_T0);
                pf++;
            }
            __m512 a[4];
            for (int c = 0; c < 4; c++) a[c] = _mm512_setzero_ps();
            for (int t = 0; t < tpe; t++) {
                const float* p = pp[t];
                if (!p) continue;
                if (t + 4 < tpe && pp[t + 4])
                    for (int c = 0; c < 4; c++) _mm_prefetch((const char*)(pp[t + 4] + sl + 16 * c), _MM_HINT_T0);
                for (int c = 0; c < 4; c++) a[c] = _mm512_add_ps(a[c], _mm512_load_ps(p + sl + 16 * c));
            }
            float* o = job.outs[e] + sl;
            for (int c = 0; c < 4; c++) _mm512_storeu_ps(o + 16 * c, a[c]);
        }
    }
}

// Block until the caller releases the semaphore. Lost wake-ups are impossible: the worker announces itself
// in `sleepers` and then re-reads `gen`; the caller bumps `gen` and then reads `sleepers` (both seq_cst).
void Pool::Impl::park(uint64_t last) {
    sleepers.v.fetch_add(1);
    if (gen.v.load() != last || quit.load()) {
        // work arrived meanwhile: withdraw the announcement if it is still there; if the caller already
        // took it, a semaphore count is on its way and must be consumed below.
        int32_t s = sleepers.v.load();
        while (s > 0) { if (sleepers.v.compare_exchange_weak(s, s - 1)) return; }
    }
    WaitForSingleObject(sem, INFINITE);
}

void Pool::Impl::worker_main(int tid) {
    if (pin) SetThreadAffinityMask(GetCurrentThread(), tmask[(size_t)tid]);
    Worker& w = workers[tid];
    uint64_t last = 0;
    for (;;) {
        int64_t t0 = 0;
        unsigned spins = 0;
        uint64_t g;
        for (;;) {                                           // wait for the next call: spin, then block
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
        joined.v.fetch_add(1);                               // seq_cst: Dekker pair with the caller's closed=1 / read joined
        if (!closed.v.load() && tid < job.active) {
            if (is_warm_job) run_warm(w);
            else if (job.group) run_group_tasks(w);
            else run_tasks(w);
        }
        joined.v.fetch_sub(1);
    }
}

Pool::Pool() : Pool(Options{}) {}

Pool::Pool(const Options& opt) : impl_(new Impl) {
    Impl& I = *impl_;
    int phys = 1;
    I.masks = core_masks(phys);
    I.pin = opt.pin;
    std::string left;                                        // cores left to the system (placement on)
    if (!opt.leave_first_core) {
        // fixed logical CPUs: worker k on masks[k] (first logical CPU of core k, then the second ones)
        I.nthreads = opt.threads > 0 ? opt.threads : phys;
        if (I.nthreads > 64) I.nthreads = 64;
        I.tmask.resize((size_t)I.nthreads);
        for (int t = 0; t < I.nthreads; t++) I.tmask[(size_t)t] = I.masks[(size_t)t % I.masks.size()];
    } else {
        DWORD_PTR proc = 0, sysm = 0;
        if (!GetProcessAffinityMask(GetCurrentProcess(), &proc, &sysm) || !proc) proc = ~(DWORD_PTR)0;
        const std::vector<UsableCore> cores = usable_cores(proc);
        const int C = (int)cores.size();
        int e = 0;                                           // engine core: the last of the most performant class
        for (int i = 0; i < C; i++) if (cores[(size_t)i].eff >= cores[(size_t)e].eff) e = i;
        const int s = C >= 3 ? (e == 0 ? 1 : 0) : -1;        // the core left to the system
        std::vector<DWORD_PTR> order;                        // helper t (1..) -> order[(t - 1) % size]
        for (int i = 0; i < C; i++) if (i != e && i != s) order.push_back(cores[(size_t)i].first);
        if (s >= 0) order.push_back(cores[(size_t)s].first);
        auto siblings = [&](int i) { for (DWORD_PTR m = cores[(size_t)i].rest; m; m &= m - 1) order.push_back(low_bit(m)); };
        for (int i = 0; i < C; i++) if (i != e && i != s) siblings(i);
        if (s >= 0) siblings(s);
        siblings(e);
        if (order.empty()) order.push_back(cores[(size_t)e].first);     // one usable logical CPU
        I.nthreads = opt.threads > 0 ? opt.threads : (C >= 3 ? C - 1 : C);
        if (I.nthreads > 64) I.nthreads = 64;
        I.tmask.resize((size_t)I.nthreads);
        I.tmask[0] = cores[(size_t)e].first;
        for (int t = 1; t < I.nthreads; t++) I.tmask[(size_t)t] = order[(size_t)(t - 1) % order.size()];
        bool uses_s = false;
        for (int t = 1; t < I.nthreads; t++)
            if (s >= 0 && (I.tmask[(size_t)t] & (cores[(size_t)s].first | cores[(size_t)s].rest))) uses_s = true;
        const std::string used = " (" + std::to_string(C) + " usable physical cores)";
        left = s < 0 ? "; no core left to the system" + used
             : uses_s ? "; the first core is used too (more threads than the cores between)" + used
                      : "; the core of logical CPU " + cpu_list({cores[(size_t)s].first}) + " is left to the system" + used;
    }
    if (!opt.pin) I.where = std::to_string(I.nthreads) + " threads, not pinned";
    else {
        std::vector<DWORD_PTR> helpers(I.tmask.begin() + 1, I.tmask.end());
        I.where = std::to_string(I.nthreads) + (I.nthreads == 1 ? " thread" : " threads") + ", " +
                  (opt.leave_first_core ? "placed from the process affinity mask" : "fixed logical CPUs") + ": engine thread on logical CPU " +
                  (opt.pin_caller ? cpu_list({I.tmask[0]}) : std::string("(not pinned)")) +
                  (helpers.empty() ? std::string(", no helper") : ", helpers on " + cpu_list(helpers)) + left;
    }
    LARGE_INTEGER f; QueryPerformanceFrequency(&f);
    I.spin_ticks = (int64_t)((double)opt.spin_us * (double)f.QuadPart / 1e6);
    I.sem = CreateSemaphoreW(nullptr, 0, 1 << 20, nullptr);
    I.workers = (Worker*)_aligned_malloc(sizeof(Worker) * (size_t)I.nthreads, 64);
    std::memset((void*)I.workers, 0, sizeof(Worker) * (size_t)I.nthreads);
    I.closed.v.store(1);
    if (opt.pin && opt.pin_caller) {
        I.caller_old_mask = SetThreadAffinityMask(GetCurrentThread(), I.tmask[0]);
        I.caller_tid = GetCurrentThreadId();
        if (!I.caller_old_mask) I.where += " (pinning the engine thread failed: it is not pinned)";
    }
    for (int t = 1; t < I.nthreads; t++) I.threads.emplace_back([this, t] { impl_->worker_main(t); });
}

const char* Pool::placement() const { return impl_->where.c_str(); }
uint64_t Pool::thread_mask(int t) const { return t >= 0 && t < impl_->nthreads ? (uint64_t)impl_->tmask[(size_t)t] : 0; }

Pool::~Pool() {
    warm_l3_abort();
    Impl& I = *impl_;
    I.quit.store(true);
    I.gen.v.fetch_add(1);
    ReleaseSemaphore(I.sem, (LONG)I.nthreads, nullptr);
    for (auto& t : I.threads) t.join();
    if (I.caller_old_mask && GetCurrentThreadId() == I.caller_tid) SetThreadAffinityMask(GetCurrentThread(), I.caller_old_mask);
    CloseHandle(I.sem);
    for (int t = 0; t < I.nthreads; t++) if (I.workers[t].lpart) _aligned_free(I.workers[t].lpart);
    _aligned_free(I.workers);
    delete impl_;
}

int Pool::threads() const { return impl_->nthreads; }

void Pool::evaluate(const float* x, const uint8_t* const* experts, const float* weights, int n, float* out, Stats* stats) {
    Impl& I = *impl_;
    if (n <= 0) {
        std::memset(out, 0, sizeof(float) * NO);
        if (stats) *stats = Stats{0, 0, 0, 0};
        return;
    }
    if (I.in_call.test_and_set(std::memory_order_acquire)) { std::fputs("ek::Pool::evaluate: concurrent calls on one pool are not allowed\n", stderr); std::abort(); }
    // ---- publish the job (no worker can be inside: closed == 1 and joined == 0 since the previous call returned)
    Impl::Job& J = I.job;
    J.x = x; J.experts = experts; J.weights = weights; J.n = n;
    J.bpt = tuning.blocks_per_task < 1 ? 1 : tuning.blocks_per_task > MAX_BPT ? MAX_BPT : tuning.blocks_per_task;
    J.tasks_per_expert = (NB2 + J.bpt - 1) / J.bpt;
    J.total = n * J.tasks_per_expert;
    J.active = (tuning.active_threads > 0 && tuning.active_threads < I.nthreads) ? tuning.active_threads : I.nthreads;
    J.next_pf = tuning.next_w1_prefetch < 0 ? 0 : tuning.next_w1_prefetch;
    J.w1_kernel = tuning.w1_kernel; J.touch_w2 = tuning.touch_w2;
    if (J.w1_kernel == 1) quantise_x(x, I.xq[0]);
    I.next.v.store(0, std::memory_order_relaxed);
    I.closed.v.store(0);                                     // open the call ...
    I.gen.v.fetch_add(1);                                    // ... and announce it
    if (I.sleepers.v.load() > 0) { const int32_t s = I.sleepers.v.exchange(0); if (s > 0) ReleaseSemaphore(I.sem, s, nullptr); }

    I.run_tasks(I.workers[0]);                               // the caller is worker 0; returns when every task is claimed

    // ---- close the call and wait only for workers that are still inside it (never for an idle or descheduled one)
    I.closed.v.store(1);
    while (I.joined.v.load() != 0) _mm_pause();

    // ---- reduce the private accumulators
    __m512 acc[NO / 16];
    for (int c = 0; c < NO / 16; c++) acc[c] = _mm512_setzero_ps();
    Stats st{0, 0, 0, 0};
    for (int t = 0; t < I.nthreads; t++) {
        Worker& w = I.workers[t];
        if (!w.dirty) continue;
        for (int c = 0; c < NO / 16; c++) acc[c] = _mm512_add_ps(acc[c], _mm512_load_ps(w.out + 16 * c));
        st.weight_bytes += w.bytes; st.active_columns += w.cols; st.active_blocks += w.blocks; st.threads_used++;
        w.bytes = 0; w.cols = 0; w.blocks = 0; w.dirty = false;
    }
    for (int c = 0; c < NO / 16; c++) _mm512_storeu_ps(out + 16 * c, acc[c]);
    if (stats) *stats = st;
    I.in_call.clear(std::memory_order_release);
}

void Pool::evaluate_each_start(const float* x, const uint8_t* const* experts, int n, float* const* outs, bool reuse_xq) {
    Impl& I = *impl_;
    if (n <= 0) return;
    if (I.in_call.test_and_set(std::memory_order_acquire)) { std::fputs("ek::Pool::evaluate_each: concurrent calls on one pool are not allowed\n", stderr); std::abort(); }
    Impl::Job& J = I.job;
    J.x = x; J.experts = experts; J.weights = nullptr; J.n = n;
    J.bpt = 2;                                               // the canonical task (canon.h step 4)
    J.tasks_per_expert = (NB2 + J.bpt - 1) / J.bpt;
    J.total = n * J.tasks_per_expert;
    J.active = (tuning.active_threads > 0 && tuning.active_threads < I.nthreads) ? tuning.active_threads : I.nthreads;
    J.next_pf = tuning.next_w1_prefetch < 0 ? 0 : tuning.next_w1_prefetch;
    J.w1_kernel = 1; J.touch_w2 = tuning.touch_w2;
    J.each = true;
    J.group = false;
    J.outs = outs;
    J.slice_w = (n <= 2) ? 32 : 64;
    J.total2 = n * (NO / J.slice_w);
    if ((size_t)J.total > I.part_cap) {                      // per worker room for every task (a worker may run them all)
        I.part_cap = (size_t)J.total;
        I.pptr_mem.assign(I.part_cap, nullptr);
        for (int t = 0; t < I.nthreads; t++) {
            Worker& w = I.workers[t];
            if (w.lpart) _aligned_free(w.lpart);
            w.lpart = (float*)_aligned_malloc(I.part_cap * NO * sizeof(float), 64);
            if (!w.lpart) { std::fputs("ek::Pool::evaluate_each: out of memory\n", stderr); std::abort(); }
            w.lcap = (int)I.part_cap;
        }
    }
    for (int t = 0; t < I.nthreads; t++) I.workers[t].lused = 0;
    J.pptr = I.pptr_mem.data();
    if (!reuse_xq) quantise_x_p2(x, I.xq[0]);
    I.next.v.store(0, std::memory_order_relaxed);
    I.next2.v.store(0, std::memory_order_relaxed);
    I.done.v.store(0, std::memory_order_relaxed);
    I.closed.v.store(0);
    I.gen.v.fetch_add(1);
    if (I.sleepers.v.load() > 0) { const int32_t s = I.sleepers.v.exchange(0); if (s > 0) ReleaseSemaphore(I.sem, s, nullptr); }
}

void Pool::evaluate_each_join(Stats* stats) {
    Impl& I = *impl_;
    Impl::Job& J = I.job;
    I.run_tasks(I.workers[0]);                               // phase 1 + phase 2; returns when every reduce task is claimed
    I.closed.v.store(1);
    while (I.joined.v.load() != 0) _mm_pause();
    J.each = false;
    Stats st{0, 0, 0, 0};
    for (int t = 0; t < I.nthreads; t++) {
        Worker& w = I.workers[t];
        if (!w.dirty) continue;
        st.weight_bytes += w.bytes; st.active_columns += w.cols; st.active_blocks += w.blocks; st.threads_used++;
        w.bytes = 0; w.cols = 0; w.blocks = 0; w.dirty = false;
    }
    if (stats) *stats = st;
    I.in_call.clear(std::memory_order_release);
}

void Pool::evaluate_each(const float* x, const uint8_t* const* experts, int n, float* const* outs, Stats* stats, bool reuse_xq) {
    if (n <= 0) {
        if (stats) *stats = Stats{0, 0, 0, 0};
        return;
    }
    evaluate_each_start(x, experts, n, outs, reuse_xq);
    evaluate_each_join(stats);
}

void Pool::Impl::run_group_tasks(Worker& w) {
    const int bpt = job.bpt, tpe = job.tasks_per_expert, total = job.total;
    const __m512 zero = _mm512_setzero_ps();
    int k = next.v.fetch_add(1, std::memory_order_relaxed);
    while (k < total) {
        const int g = k / tpe, task = k % tpe, b0 = task * bpt, b1 = (b0 + bpt < NB2) ? b0 + bpt : NB2;
        const CpuGroup& grp = job.groups[g];
        const int m = grp.m;
        const uint8_t* ex = grp.rec;
        for (int B = b0; B < b1; B++) {
            const uint8_t* gp = ex + (size_t)(2 * B) * W1_GROUP_BYTES;
            __m512 z0[4], z1[4];
            switch (m) {
            case 1: w1_group_i24_m<1>(gp, xq, grp.tok, z0); w1_group_i24_m<1>(gp + W1_GROUP_BYTES, xq, grp.tok, z1); break;
            case 2: w1_group_i24_m<2>(gp, xq, grp.tok, z0); w1_group_i24_m<2>(gp + W1_GROUP_BYTES, xq, grp.tok, z1); break;
            case 3: w1_group_i24_m<3>(gp, xq, grp.tok, z0); w1_group_i24_m<3>(gp + W1_GROUP_BYTES, xq, grp.tok, z1); break;
            default: w1_group_i24_m<4>(gp, xq, grp.tok, z0); w1_group_i24_m<4>(gp + W1_GROUP_BYTES, xq, grp.tok, z1); break;
            }
            uint32_t m_union = 0;
            for (int j = 0; j < m; j++) {
                const __m512 h0 = act_ps(z0[j]), h1 = act_ps(z1[j]);
                float* hg = w.hg_g[j] + (B - b0) * 32;
                _mm512_store_ps(hg, h0);
                _mm512_store_ps(hg + 16, h1);
                const uint32_t mk = (uint32_t)_mm512_cmp_ps_mask(h0, zero, _CMP_NEQ_UQ) | ((uint32_t)_mm512_cmp_ps_mask(h1, zero, _CMP_NEQ_UQ) << 16);
                w.mask_g[j][B - b0] = mk;
                m_union |= mk;
                w.cols += (uint32_t)_mm_popcnt_u32(mk);
            }
            w.blocks += (m_union != 0);
            w.bytes += 2 * W1_GROUP_BYTES + (m_union ? NO + W2_COL_BYTES * (uint32_t)_mm_popcnt_u32(m_union) : 0);
        }
        const int kn = next.v.fetch_add(1, std::memory_order_relaxed);
        if (kn < total && job.next_pf > 0) {
            w.pf_cur = job.groups[kn / tpe].rec + (size_t)(2 * ((kn % tpe) * bpt)) * W1_GROUP_BYTES;
            w.pf_end = w.pf_cur + job.next_pf;
        } else w.pf_cur = w.pf_end = nullptr;
        const uint8_t* w2 = ex + W1_BYTES;
        if (job.touch_w2) {
            __m512i a = _mm512_setzero_si512();
            for (int B = b0; B < b1; B++) {
                uint32_t mu = 0;
                for (int j = 0; j < m; j++) mu |= w.mask_g[j][B - b0];
                if (!mu) continue;
                const uint8_t* blk = w2 + (size_t)B * W2_BLOCK_BYTES;
                a = touch_range(blk, NO, a);
                while (mu) {
                    const int jj = (int)_tzcnt_u32(mu); mu &= mu - 1;
                    const uint8_t* c = blk + NO + W2_COL_BYTES * jj;
                    for (int l = 0; l < W2_COL_LINES / 2; l++) {
                        a = _mm512_xor_si512(a, _mm512_loadu_si512(c + 64 * (W2_COL_LINES / 2 + l)));
                        a = _mm512_xor_si512(a, _mm512_loadu_si512(c + 64 * l));
                    }
                    if (W2_COL_LINES & 1) a = _mm512_xor_si512(a, _mm512_loadu_si512(c + 64 * (W2_COL_LINES - 1)));
                }
            }
            w.sink ^= (uint32_t)_mm512_cvtsi512_si32(a);
        }
        for (int j = 0; j < m; j++) {
            float* out = w.lpart + (size_t)(w.lused++) * NO;
            w.dirty = true;
            bool wrote = false;
            for (int B = b0; B < b1; B++)
                wrote |= w2_block(w, out, !wrote, w2 + (size_t)B * W2_BLOCK_BYTES, w.hg_g[j] + (B - b0) * 32, w.mask_g[j][B - b0]);
            if (wrote) job.pptr[(size_t)(g * 4 + j) * tpe + task] = out;
            else { job.pptr[(size_t)(g * 4 + j) * tpe + task] = nullptr; w.lused--; }
        }
        if (w.pf_cur < w.pf_end) prefetch_step(w, 64);
        done.v.fetch_add(1, std::memory_order_release);
        k = kn;
    }
    while (done.v.load(std::memory_order_acquire) < total) _mm_pause();
    const int total2 = job.total2, sw = job.slice_w, nsl = NO / sw;
    for (int k2 = next2.v.fetch_add(1, std::memory_order_relaxed); k2 < total2; k2 = next2.v.fetch_add(1, std::memory_order_relaxed)) {
        const int gj = k2 / nsl, g = gj >> 2, j = gj & 3;
        const CpuGroup& grp = job.groups[g];
        if (j >= grp.m) continue;
        const int sl = (k2 % nsl) * sw;
        float* const* pp = job.pptr + (size_t)gj * tpe;
        const int nvec = sw / 16;
        __m512 a[4];
        for (int c = 0; c < nvec; c++) a[c] = _mm512_setzero_ps();
        for (int t = 0; t < tpe; t++) {
            const float* p = pp[t];
            if (!p) continue;
            for (int c = 0; c < nvec; c++) a[c] = _mm512_add_ps(a[c], _mm512_load_ps(p + sl + 16 * c));
        }
        float* o = grp.out[j] + sl;
        for (int c = 0; c < nvec; c++) _mm512_storeu_ps(o + 16 * c, a[c]);
    }
}

void Pool::evaluate_groups_start(const float* const* xs, int B, const CpuGroup* groups, int ng, bool reuse_xq) {
    Impl& I = *impl_;
    if (ng <= 0) return;
    if (B < 1 || B > 4 || !groups || (!reuse_xq && !xs)) { std::fputs("ek::Pool::evaluate_groups: invalid arguments\n", stderr); std::abort(); }
    if (I.in_call.test_and_set(std::memory_order_acquire)) { std::fputs("ek::Pool::evaluate_groups: concurrent calls on one pool are not allowed\n", stderr); std::abort(); }
    Impl::Job& J = I.job;
    J.x = nullptr; J.experts = nullptr; J.weights = nullptr; J.n = ng;
    J.bpt = 2;
    J.tasks_per_expert = (NB2 + J.bpt - 1) / J.bpt;
    J.total = ng * J.tasks_per_expert;
    J.active = (tuning.active_threads > 0 && tuning.active_threads < I.nthreads) ? tuning.active_threads : I.nthreads;
    J.next_pf = tuning.next_w1_prefetch < 0 ? 0 : tuning.next_w1_prefetch;
    J.w1_kernel = 1; J.touch_w2 = tuning.touch_w2;
    J.each = true;
    J.group = true;
    J.groups = groups;
    J.ng = ng;
    J.outs = nullptr;
    J.slice_w = (ng <= 2) ? 32 : 64;
    J.total2 = ng * 4 * (NO / J.slice_w);
    const size_t need = (size_t)ng * 4 * (size_t)J.tasks_per_expert;
    if (need > I.part_cap) {
        I.part_cap = need;
        I.pptr_mem.assign(I.part_cap, nullptr);
        for (int t = 0; t < I.nthreads; t++) {
            Worker& w = I.workers[t];
            if (w.lpart) _aligned_free(w.lpart);
            w.lpart = (float*)_aligned_malloc(I.part_cap * NO * sizeof(float), 64);
            if (!w.lpart) { std::fputs("ek::Pool::evaluate_groups: out of memory\n", stderr); std::abort(); }
            w.lcap = (int)I.part_cap;
        }
    }
    for (int t = 0; t < I.nthreads; t++) I.workers[t].lused = 0;
    J.pptr = I.pptr_mem.data();
    if (!reuse_xq) {
        for (int b = 0; b < B; b++) quantise_x_p2(xs[b], I.xq[b]);
    }
    I.next.v.store(0, std::memory_order_relaxed);
    I.next2.v.store(0, std::memory_order_relaxed);
    I.done.v.store(0, std::memory_order_relaxed);
    I.closed.v.store(0);
    I.gen.v.fetch_add(1);
    if (I.sleepers.v.load() > 0) { const int32_t s = I.sleepers.v.exchange(0); if (s > 0) ReleaseSemaphore(I.sem, s, nullptr); }
}

void Pool::evaluate_groups_join(Stats* stats) {
    Impl& I = *impl_;
    Impl::Job& J = I.job;
    I.run_group_tasks(I.workers[0]);
    I.closed.v.store(1);
    while (I.joined.v.load() != 0) _mm_pause();
    J.each = false;
    J.group = false;
    J.groups = nullptr;
    Stats st{0, 0, 0, 0};
    for (int t = 0; t < I.nthreads; t++) {
        Worker& w = I.workers[t];
        if (!w.dirty) continue;
        st.weight_bytes += w.bytes; st.active_columns += w.cols; st.active_blocks += w.blocks; st.threads_used++;
        w.bytes = 0; w.cols = 0; w.blocks = 0; w.dirty = false;
    }
    if (stats) *stats = st;
    I.in_call.clear(std::memory_order_release);
}

void Pool::evaluate_groups(const float* const* xs, int B, const CpuGroup* groups, int ng, Stats* stats, bool reuse_xq) {
    if (ng <= 0) {
        if (stats) *stats = Stats{0, 0, 0, 0};
        return;
    }
    evaluate_groups_start(xs, B, groups, ng, reuse_xq);
    evaluate_groups_join(stats);
}

void Pool::Impl::run_warm(Worker& w) {
    constexpr size_t kChunk = 4096;
    const int w1_chunks = (int)((W1_BYTES + kChunk - 1) / kChunk);
    const int w2_chunks = warm_w2 ? (int)((W2_BYTES + kChunk - 1) / kChunk) : 0;
    const int total_w1 = warm_n * w1_chunks;
    const int total = total_w1 + warm_n * w2_chunks;
    __m512i acc = _mm512_setzero_si512();
    for (;;) {
        if (warm_abort.v.load(std::memory_order_relaxed)) break;
        const int k = warm_next.v.fetch_add(1, std::memory_order_relaxed);
        if (k >= total) break;
        const uint8_t* p = nullptr;
        size_t len = 0;
        if (k < total_w1) {
            const int e = k / w1_chunks;
            const size_t off = (size_t)(k - e * w1_chunks) * kChunk;
            p = warm_ptrs[e] + off;
            len = (W1_BYTES - off < kChunk) ? (W1_BYTES - off) : kChunk;
        } else {
            const int kk = k - total_w1;
            const int e = kk / w2_chunks;
            const size_t off = (size_t)(kk - e * w2_chunks) * kChunk;
            p = warm_ptrs[e] + W1_BYTES + off;
            len = (W2_BYTES - off < kChunk) ? (W2_BYTES - off) : kChunk;
        }
        size_t i = 0;
        for (; i + 256 <= len; i += 256) {
            acc = _mm512_xor_si512(acc, _mm512_loadu_si512(p + i));
            acc = _mm512_xor_si512(acc, _mm512_loadu_si512(p + i + 64));
            acc = _mm512_xor_si512(acc, _mm512_loadu_si512(p + i + 128));
            acc = _mm512_xor_si512(acc, _mm512_loadu_si512(p + i + 192));
        }
        for (; i + 64 <= len; i += 64)
            acc = _mm512_xor_si512(acc, _mm512_loadu_si512(p + i));
    }
    w.sink ^= (uint32_t)_mm512_cvtsi512_si32(acc);
}

void Pool::warm_l3_begin(const uint8_t* const* experts, int n, bool include_w2) {
    Impl& I = *impl_;
    if (n <= 0 || I.nthreads <= 1 || !experts) return;
    if (I.warm_active) warm_l3_abort();
    if (I.in_call.test_and_set(std::memory_order_acquire)) return;
    const int cnt = n > Impl::MAX_WARM ? Impl::MAX_WARM : n;
    for (int i = 0; i < cnt; i++) I.warm_ptrs[i] = experts[i];
    I.warm_n = cnt;
    I.warm_w2 = include_w2;
    I.warm_active = true;
    I.is_warm_job = true;
    I.job.active = I.nthreads;
    I.warm_abort.v.store(0, std::memory_order_relaxed);
    I.warm_next.v.store(0, std::memory_order_relaxed);
    I.closed.v.store(0);
    I.gen.v.fetch_add(1);
    if (I.sleepers.v.load() > 0) { const int32_t s = I.sleepers.v.exchange(0); if (s > 0) ReleaseSemaphore(I.sem, s, nullptr); }
}

void Pool::warm_l3_abort() {
    Impl& I = *impl_;
    if (!I.warm_active) return;
    I.warm_abort.v.store(1, std::memory_order_release);
    I.closed.v.store(1);
    while (I.joined.v.load() != 0) _mm_pause();
    I.is_warm_job = false;
    I.warm_active = false;
    I.in_call.clear(std::memory_order_release);
}

} // namespace ek
