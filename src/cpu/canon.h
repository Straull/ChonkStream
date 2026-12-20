// canon.h — the CANONICAL arithmetic of one routed expert ("results that do not depend on where an expert lives"). Header-only, no dependency beyond <cmath>.
//
//   y = W2 act(W1 x)          one expert, UNWEIGHTED, fp32; x[L], W1 [F][L], W2 [L][F] MXFP4 (canonical record), y[L]
//
// The CPU kernel (src/cpu/expert_kernel.cpp, ek::Pool::evaluate_each), the GPU kernel (src/gpu/expert.cpp,
// experts_run_y) and the scalar reference below (eval_canonical, also the CPU path for models that are not Nano) compute
// EXACTLY this, operation for operation, so that an expert gives the same bits wherever it is evaluated; the engine then
// forms z = sum_k w_k * y_k ONCE, in the order of the router's list (src/gpu/small.h moe_sum_rmsnorm). Every rounding
// step is listed; "fma" = one rounding, every other operation rounds its result to fp32 (round to nearest even).
// Requirements on the implementations: no flush-to-zero, no contraction of a separate multiply and add into an fma
// (this file is compiled with `#pragma clang fp contract(off)`; the CUDA kernels use __fmul_rn / __fadd_rn / __fmaf_rn).
//
// 1. Input quantisation, per block b of 32 consecutive inputs (L/32 blocks):
//      m = max |x_i| (fp32, exact);  k = 0 if m == 0 or m is not finite, else the LARGEST integer with m * 2^k <= QMAX
//      (QMAX = 8,355,711 = 127 * (1 + 256 + 65536); found from ilogb(m): k = 22 - ilogb(m), minus 1 if m * 2^k > QMAX).
//      X_i = rint(x_i * 2^k) (the product is exact; NaN -> -QMAX; clamped to [-QMAX, QMAX]); balanced base-256 digits
//      X = d0 + 256 d1 + 65536 d2, d in [-128, 127]  (d = ((X + 128) & 255) - 128, X = (X - d) >> 8, three times);
//      hs_b = 2^(-k-1) as fp32 (ldexpf: 0 when it underflows).
//      (The step is a power of two: quantisation error <= 2^-23 .. 2^-22 of the block maximum, about one fp32 rounding.)
// 2. Hidden unit j:  z = +0;  for b = 0 .. L/32-1 in order:
//      D_d = sum_i (2 w_ji) d_{d,i}  over the 32 inputs of block b   (exact integers, any order; 2w in {0,±1,±2,±3,±4,±6,±8,±12})
//      f   = fma(float(D2), 65536, float(256 D1 + D0))
//      a   = f * hs_b
//      z   = fma(a, S1(j, b), z)          S(byte) = 2^(byte-127) as ONE fp32: bits max(byte << 23, 0x00400000)
//                                         (byte 0 -> the subnormal 2^-127, byte 255 -> +inf: refused by the loaders)
// 3. h_j = act(z), the polynomial of ek::act_ps (expert_kernel.h), with tc = 2 / clamp (fp32) and the clamp c:
//      a  = min(max(z, 0) * tc, 40)                  (max(NaN, 0) = 0; tc = 0.125 for Nano, exact)
//      na = 0 - a ;  n = rint(na * 1.44269504088896341f)
//      r  = fma(-n, 0.693145751953125f, na) ;  r = fma(-n, 1.428606765330187e-06f, r)
//      q  = 1/5040 ; q = fma(q, r, 1/720) ; fma(q, r, 1/120) ; fma(q, r, 1/24) ; fma(q, r, 1/6) ; fma(q, r, 0.5)
//      p  = fma(r * r, q, r) ;  s = 2^n (exact) ;  em1 = fma(s, p, s - 1)
//      t  = (0 - em1) / (2 + em1) ;  cc = t * c ;  h = cc * cc
// 4. Output o:  y = +0;  for every TASK u = 0 .. ceil(F/64)-1 in order (task u = hidden blocks 2u and 2u+1 of 32 units):
//      P = +0;  for B in {2u, 2u+1} (B < F/32), only if some h_j of block B is != 0 (or NaN):
//          lo = +0;  for j = 32B .. 32B+31 in order with h_j != 0 (or NaN):  lo = lo + T(code_oj) * h_j     (product rounded)
//          P  = fma(lo, S2(o, B), P)
//      y = y + P
//    (T(code) = {0, .5, 1, 1.5, 2, 3, 4, 6} with bit 3 = sign. Columns with h_j = 0 contribute +-0 and may be visited:
//    lo starts at +0 and never becomes -0. The task partials are what lets the CPU pool claim tasks dynamically and
//    still produce one fixed order: each task writes its own partial, the partials are added in task order.)
// 5. (engine, not here) z = +0; for k = 0 .. K-1 in the router's order: z = z + w_k * y_k (product rounded) — the order
//    and the rounding of ref/ncref.py's moe_routed.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace canon {

#pragma clang fp contract(off)

constexpr int QMAX = 8355711;

inline float bits_f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
inline float scale_f(uint8_t byte) { const uint32_t v = (uint32_t)byte << 23; return bits_f(v > 0x00400000u ? v : 0x00400000u); }
inline float code_f(unsigned c) {
    static const float T[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    return T[c & 15];
}
inline int code2(unsigned c) { static const int M2[8] = {0, 1, 2, 3, 4, 6, 8, 12}; return (c & 8) ? -M2[c & 7] : M2[c & 7]; }

// step 1 for one block of 32 inputs: digits d[3][32] and hs
inline void quant_block(const float* x, int8_t d[3][32], float* hs) {
    float m = 0.0f;
    for (int i = 0; i < 32; i++) { const float a = std::fabs(x[i]); if (a > m) m = a; }
    int k = 0;
    if (m > 0.0f && m <= 3.4028234663852886e38f) {
        k = 22 - std::ilogb(m);
        if (std::ldexp(m, k) > (float)QMAX) k--;
    }
    for (int i = 0; i < 32; i++) {
        float v = std::rint(std::ldexp(x[i], k));
        if (!(v > -(float)QMAX)) v = -(float)QMAX;
        if (v > (float)QMAX) v = (float)QMAX;
        int X = (int)v;
        for (int t = 0; t < 3; t++) { const int dg = ((X + 128) & 255) - 128; d[t][i] = (int8_t)dg; X = (X - dg) >> 8; }
    }
    *hs = std::ldexp(1.0f, -k - 1);
}

// step 3
inline float act(float z, float tc, float clamp) {
    const float zz = z > 0.0f ? z : 0.0f;
    float a = zz * tc;
    a = a < 40.0f ? a : 40.0f;
    const float na = 0.0f - a;
    const float n = std::nearbyint(na * 1.44269504088896341f);
    float r = std::fma(-n, 0.693145751953125f, na);
    r = std::fma(-n, 1.428606765330187e-06f, r);
    float q = 1.0f / 5040;
    q = std::fma(q, r, 1.0f / 720);
    q = std::fma(q, r, 1.0f / 120);
    q = std::fma(q, r, 1.0f / 24);
    q = std::fma(q, r, 1.0f / 6);
    q = std::fma(q, r, 0.5f);
    const float rr = r * r;
    const float p = std::fma(rr, q, r);
    const float s = std::ldexp(1.0f, (int)n);
    const float sm1 = s - 1.0f;
    const float em1 = std::fma(s, p, sm1);
    const float num = 0.0f - em1;
    const float den = 2.0f + em1;
    const float t = num / den;
    const float cc = t * clamp;
    return cc * cc;
}

// The whole expert on a CANONICAL record (w1 codes [F][L/2] | w1 scales [F][L/32] | w2 codes [L][F/2] | w2 scales
// [L][F/32]). h: scratch of F floats (optional: allocated if null). Generic dimensions (multiples of 32).
inline void eval_canonical(const uint8_t* rec, int L, int F, float clamp, const float* x, float* y, float* h = nullptr) {
    const uint8_t* c1 = rec;
    const uint8_t* s1 = c1 + (size_t)F * (L / 2);
    const uint8_t* c2 = s1 + (size_t)F * (L / 32);
    const uint8_t* s2 = c2 + (size_t)L * (F / 2);
    const int nb1 = L / 32, nb2 = F / 32;
    std::vector<int8_t> dg((size_t)3 * L);
    std::vector<float> hs((size_t)nb1);
    for (int b = 0; b < nb1; b++) {
        int8_t d[3][32];
        quant_block(x + 32 * b, d, &hs[(size_t)b]);
        for (int t = 0; t < 3; t++) for (int i = 0; i < 32; i++) dg[(size_t)t * L + 32 * b + i] = d[t][i];
    }
    std::vector<float> hv;
    if (!h) { hv.resize((size_t)F); h = hv.data(); }
    const float tc = 2.0f / clamp;
    for (int j = 0; j < F; j++) {
        const uint8_t* cr = c1 + (size_t)j * (L / 2);
        float z = 0.0f;
        for (int b = 0; b < nb1; b++) {
            int D[3] = {0, 0, 0};
            for (int i = 0; i < 32; i++) {
                const int col = 32 * b + i;
                const int w2 = code2((cr[col >> 1] >> ((col & 1) * 4)) & 15u);
                for (int t = 0; t < 3; t++) D[t] += w2 * dg[(size_t)t * L + col];
            }
            const float f = std::fma((float)D[2], 65536.0f, (float)(256 * D[1] + D[0]));
            const float a = f * hs[(size_t)b];
            z = std::fma(a, scale_f(s1[(size_t)j * nb1 + b]), z);
        }
        h[j] = act(z, tc, clamp);
    }
    std::vector<uint8_t> active((size_t)nb2);
    for (int B = 0; B < nb2; B++) {
        bool any = false;
        for (int j = 0; j < 32; j++) any |= h[32 * B + j] != 0.0f;     // NaN != 0 is true
        active[(size_t)B] = any;
    }
    for (int o = 0; o < L; o++) {
        const uint8_t* cr = c2 + (size_t)o * (F / 2);
        float yo = 0.0f;
        for (int u = 0; 2 * u < nb2; u++) {
            float P = 0.0f;
            for (int B = 2 * u; B < 2 * u + 2 && B < nb2; B++) {
                if (!active[(size_t)B]) continue;
                float lo = 0.0f;
                for (int j = 32 * B; j < 32 * B + 32; j++) {
                    if (!(h[j] != 0.0f)) continue;
                    const float pr = code_f((cr[j >> 1] >> ((j & 1) * 4)) & 15u) * h[j];
                    lo = lo + pr;
                }
                P = std::fma(lo, scale_f(s2[(size_t)o * nb2 + B]), P);
            }
            yo = yo + P;
        }
        y[o] = yo;
    }
}

// step 5 on the host (tests): z = sum_k w_k y_k in order, products rounded
inline void weighted_sum(const float* const* y, const float* w, int k, int L, float* z) {
    for (int o = 0; o < L; o++) {
        float s = 0.0f;
        for (int i = 0; i < k; i++) { const float p = w[i] * y[i][o]; s = s + p; }
        z[o] = s;
    }
}

#pragma clang fp contract(on)

} // namespace canon
