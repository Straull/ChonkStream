// expert_kernel_avx512.cpp — AVX-512 (F/BW/VL/VBMI/VNNI) routed-expert kernel.
// Compiled in a separate translation unit so general x86-64-v3 code never emits AVX-512 instructions;
// under NC_MARCH=znver5 it compiles with the exact same -march=znver5 flags as v1.0.1.
#include "expert_kernel_avx512.h"

#include <cstring>

#pragma clang fp contract(off)

namespace ek {

namespace {

#define EK_INLINE inline __attribute__((always_inline))

alignas(64) const float TBLF[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
// u8 table for vpermb: entry k -> 12 + 2*value(k & 15); replicated 4x so that the two garbage index bits are harmless
struct Tbl1 {
    alignas(64) uint8_t v[64];
    constexpr Tbl1() : v() {
        const int m2[8] = {0, 1, 2, 3, 4, 6, 8, 12};
        for (int k = 0; k < 64; k++) {
            const int c = k & 15;
            v[k] = (uint8_t)((c & 8) ? 12 - m2[c & 7] : 12 + m2[c & 7]);
        }
    }
};
constexpr Tbl1 TBL1{};

// 16 scale bytes -> 2^(s-127) as fp32 (s == 0 -> the exact denormal 2^-127; s == 255 is not representable)
EK_INLINE __m512 scale16(const uint8_t* p) {
    const __m512i v = _mm512_slli_epi32(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)p)), 23);
    return _mm512_castsi512_ps(_mm512_max_epu32(v, _mm512_set1_epi32(0x00400000)));
}

// ---- W1, fp32: one row group (16 rows x NI inputs) -> 16 pre-activations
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
        z = _mm512_fmadd_ps(_mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3)), scale16(gp + w1_scale_off(b)), z);
    }
    return z;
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

template <int N, bool FIRST, bool LAST>
EK_INLINE void w2_pass(float* acc, float* out, const uint8_t* sc, const uint8_t* const* cols, const float* hv) {
    const __m512 T = _mm512_load_ps(TBLF);
    __m512 Th[N];
    for (int n = 0; n < N; n++) Th[n] = _mm512_mul_ps(T, _mm512_set1_ps(hv[n]));
    for (int c = 0; c < W2_CHUNKS; c++) {
        __m512 lo, hi;
        if (FIRST) { lo = _mm512_setzero_ps(); hi = lo; }
        else { lo = _mm512_load_ps(acc + 32 * c); hi = _mm512_load_ps(acc + 32 * c + 16); }
        for (int n = 0; n < N; n++) {
            const __m512i ix = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(cols[n] + 16 * c)));
            lo = _mm512_add_ps(lo, _mm512_permutexvar_ps(ix, Th[n]));
            hi = _mm512_add_ps(hi, _mm512_permutexvar_ps(_mm512_srli_epi32(ix, 4), Th[n]));
        }
        if (LAST) {
            _mm512_store_ps(out + 32 * c, _mm512_fmadd_ps(lo, scale16(sc + 32 * c), _mm512_load_ps(out + 32 * c)));
            _mm512_store_ps(out + 32 * c + 16, _mm512_fmadd_ps(hi, scale16(sc + 32 * c + 16), _mm512_load_ps(out + 32 * c + 16)));
        } else {
            _mm512_store_ps(acc + 32 * c, lo);
            _mm512_store_ps(acc + 32 * c + 16, hi);
        }
    }
}

template <int N>
EK_INLINE void w2_pass_n(bool first, bool last, float* acc, float* out, const uint8_t* sc, const uint8_t* const* cols, const float* hv) {
    if (first) { if (last) w2_pass<N, true, true>(acc, out, sc, cols, hv); else w2_pass<N, true, false>(acc, out, sc, cols, hv); }
    else       { if (last) w2_pass<N, false, true>(acc, out, sc, cols, hv); else w2_pass<N, false, false>(acc, out, sc, cols, hv); }
}

EK_INLINE __m512i touch_range(const uint8_t* p, size_t n, __m512i a) {
    for (size_t k = 0; k < n; k += 64) a = _mm512_xor_si512(a, _mm512_loadu_si512(p + k));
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
    while (mask) { const int j = (int)_tzcnt_u32(mask); mask &= mask - 1; cols[n] = blk + NO + W2_COL_BYTES * j; hv[n] = hg[j]; n++; }
    bool first = true;
    for (int k = 0; k < n;) {
        const int rem = n - k;
        const int nc = rem >= 8 ? 8 : rem >= 4 ? 4 : rem >= 2 ? 2 : 1;
        const bool last = (nc == rem);
        prefetch_step(w, 4 * nc);
        switch (nc) {
        case 8:  w2_pass_n<8>(first, last, w.acc, out, blk, cols + k, hv + k); break;
        case 4:  w2_pass_n<4>(first, last, w.acc, out, blk, cols + k, hv + k); break;
        case 2:  w2_pass_n<2>(first, last, w.acc, out, blk, cols + k, hv + k); break;
        default: w2_pass_n<1>(first, last, w.acc, out, blk, cols + k, hv + k); break;
        }
        k += nc;
        first = false;
    }
}

void task_w1_avx512(Worker& w, const XDigits& xq, const float* x, const uint8_t* ex, float g, int b0, int b1, int w1_kernel, bool each) {
    const __m512 gv = _mm512_set1_ps(g), zero = _mm512_setzero_ps();
    const bool i24 = w1_kernel == 1;
    for (int B = b0; B < b1; B++) {
        const uint8_t* gp = ex + (size_t)(2 * B) * W1_GROUP_BYTES;
        __m512 z0, z1;
        if (i24) { z0 = w1_group_i24(gp, xq); z1 = w1_group_i24(gp + W1_GROUP_BYTES, xq); }
        else     { z0 = w1_group_f32(gp, x);  z1 = w1_group_f32(gp + W1_GROUP_BYTES, x); }
        __m512 h0 = act_ps(z0), h1 = act_ps(z1);
        if (!each) { h0 = _mm512_mul_ps(h0, gv); h1 = _mm512_mul_ps(h1, gv); }
        float* hg = w.hg + (B - b0) * 32;
        _mm512_store_ps(hg, h0);
        _mm512_store_ps(hg + 16, h1);
        const uint32_t m = (uint32_t)_mm512_cmp_ps_mask(h0, zero, _CMP_NEQ_UQ) | ((uint32_t)_mm512_cmp_ps_mask(h1, zero, _CMP_NEQ_UQ) << 16);
        w.mask[B - b0] = m;
        const uint32_t pc = (uint32_t)_mm_popcnt_u32(m);
        w.cols += pc;
        w.blocks += (m != 0);
        w.bytes += 2 * W1_GROUP_BYTES + (m ? NO + W2_COL_BYTES * pc : 0);
    }
}

void task_w2_avx512(Worker& w, const uint8_t* ex, int b0, int b1, float* out, bool touch_w2) {
    const uint8_t* w2 = ex + W1_BYTES;
    if (touch_w2) {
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
    for (int B = b0; B < b1; B++) w2_block(w, out, w2 + (size_t)B * W2_BLOCK_BYTES, w.hg + (B - b0) * 32, w.mask[B - b0]);
}

void reduce_each_avx512(float* const* pp, int tpe, int sl, float* out) {
    for (int t = 0; t < 4 && t < tpe; t++)
        for (int c = 0; c < 4; c++) _mm_prefetch((const char*)(pp[t] + sl + 16 * c), _MM_HINT_T0);
    __m512 a[4];
    for (int c = 0; c < 4; c++) a[c] = _mm512_setzero_ps();
    for (int t = 0; t < tpe; t++) {
        if (t + 4 < tpe)
            for (int c = 0; c < 4; c++) _mm_prefetch((const char*)(pp[t + 4] + sl + 16 * c), _MM_HINT_T0);
        const float* p = pp[t] + sl;
        for (int c = 0; c < 4; c++) a[c] = _mm512_add_ps(a[c], _mm512_load_ps(p + 16 * c));
    }
    for (int c = 0; c < 4; c++) _mm512_storeu_ps(out + 16 * c, a[c]);
}

void reduce_eval_avx512(Worker* workers, int nthreads, float* out, Stats& st) {
    __m512 acc[NO / 16];
    for (int c = 0; c < NO / 16; c++) acc[c] = _mm512_setzero_ps();
    for (int t = 0; t < nthreads; t++) {
        Worker& w = workers[t];
        if (!w.dirty) continue;
        for (int c = 0; c < NO / 16; c++) acc[c] = _mm512_add_ps(acc[c], _mm512_load_ps(w.out + 16 * c));
        st.weight_bytes += w.bytes; st.active_columns += w.cols; st.active_blocks += w.blocks; st.threads_used++;
        w.bytes = 0; w.cols = 0; w.blocks = 0; w.dirty = false;
    }
    for (int c = 0; c < NO / 16; c++) _mm512_storeu_ps(out + 16 * c, acc[c]);
}

// canon::quant_block for the 24 blocks of an input, bit-identical for every input (tests/t_avx2): the maximum over
// |x| > 0 drops NaN; k and the half step are exact powers of two (getexp / scalef); scalef + round to nearest even is
// ldexp + rint; NaN goes to -QMAX through the ordered compare, +-inf to +-QMAX; digit t of X is the signed low byte, and
// (X - digit) >> 8 == (X + 128) >> 8.
void quantise_p2_avx512(const float* x, XDigits& q) {
    const __m512 Q = _mm512_set1_ps(8355711.0f), nQ = _mm512_set1_ps(-8355711.0f);
    const __m512i c128 = _mm512_set1_epi32(128);
    for (int b = 0; b < NB1; b++) {
        const __m512 xa = _mm512_loadu_ps(x + 32 * b), xb = _mm512_loadu_ps(x + 32 * b + 16);
        // MAXPS returns its second operand when the first is NaN
        const float m = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(xb), _mm512_max_ps(_mm512_abs_ps(xa), _mm512_setzero_ps())));
        float k = 0.0f;
        if (m > 0.0f && m <= 3.4028234663852886e38f) {
            const __m128 ms = _mm_set_ss(m);
            k = 22.0f - _mm_cvtss_f32(_mm_getexp_ss(ms, ms));
            if (_mm_cvtss_f32(_mm_scalef_ss(ms, _mm_set_ss(k))) > 8355711.0f) k -= 1.0f;
        }
        const __m512 kv = _mm512_set1_ps(k);
        auto digits = [&](__m512 v0) {
            __m512 v = _mm512_roundscale_ps(_mm512_scalef_ps(v0, kv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            v = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(v, nQ, _CMP_GT_OQ), nQ, v);
            return _mm512_cvtps_epi32(_mm512_min_ps(v, Q));
        };
        __m512i Xa = digits(xa), Xb = digits(xb);
        for (int t = 0; t < 3; t++) {
            _mm_storeu_si128((__m128i*)(q.d[t] + 32 * b), _mm512_cvtepi32_epi8(Xa));
            _mm_storeu_si128((__m128i*)(q.d[t] + 32 * b + 16), _mm512_cvtepi32_epi8(Xb));
            const __m512i Ya = _mm512_srai_epi32(_mm512_add_epi32(Xa, c128), 8), Yb = _mm512_srai_epi32(_mm512_add_epi32(Xb, c128), 8);
            // sum of the digits = sum X - 256 sum Y
            const __m512i s = _mm512_sub_epi32(_mm512_add_epi32(Xa, Xb), _mm512_slli_epi32(_mm512_add_epi32(Ya, Yb), 8));
            q.corr[t][b] = -12 * _mm512_reduce_add_epi32(s);
            Xa = Ya; Xb = Yb;
        }
        q.half_step[b] = _mm_cvtss_f32(_mm_scalef_ss(_mm_set_ss(1.0f), _mm_set_ss(-k - 1.0f)));
    }
}

const KernelOps kOpsAvx512 = {task_w1_avx512, task_w2_avx512, reduce_each_avx512, reduce_eval_avx512, quantise_p2_avx512};

} // namespace

const KernelOps& kernel_ops_avx512() { return kOpsAvx512; }

} // namespace ek
