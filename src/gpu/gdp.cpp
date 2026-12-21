// gdp.cpp — GDP linear-attention step: one CUDA kernel, one thread block per head (docs/spec/03 §4.2-4.6).
//
// Per block (head h), for each of the B tokens in order:
//   1. depthwise causal conv + SiLU of the head's q | k | v channels (history frames come from `hist` or, inside a
//      batch, from the previous rows of qkvg) -> shared memory ; gates alpha, beta[u]
//   2. the (R+1)(R+2)/2 dot products among G = [k_0 .. k_{R-1}, q] (un-normalised): squared norms and cross terms.
//      The L2 normalisation (eps 1e-6 inside the sqrt) is applied as scalar factors rn[g] = 1/sqrt(|G_g|^2 + 1e-6):
//      kn_u = rn[u] k_u, qn = rn[R] q, kn_u . kn_g = rn[u] rn[g] (k_u . k_g).
//   3. state update in the low-pass-count form of spec 03 §5, generalised to R updates: every thread owns CPT
//      columns (stride TPR) of one row of S, reads them ONCE into registers, forms its part of P = S_prev . G,
//      the TPR threads of a row reduce P with warp shuffles, then
//          e_u = beta_u * (v_u - alpha*P_u - sum_{m<u} (kn_m . kn_u) e_m)     (u = 0..R-1, in order)
//          o   = (alpha*P_q + sum_u (kn_u . qn) e_u) * dk^-0.5                (read after the writes)
//          S   = alpha*S_prev + sum_u e_u (x) kn_u                             (one write pass)
//      which is algebraically the literal "decay, R delta-rule updates, read" loop (tests/t_gdp.cpp checks it
//      against that literal loop).
//   4. z = o * silu(gate) ; per-head RMS norm (eps = norm_eps) ; * onorm  -> y
// After the last token every thread shifts the raw frames of its channels into `hist`.
//
// Latency: everything that does not depend on the token (the thread's columns of S when they fit in registers, the
// norm gains) is fetched at kernel entry and the output-gate logits together with the conv inputs, so the DRAM
// round trips overlap; S is then kept in registers across the B tokens and stored once. With B > 1 the tokens are
// processed in order inside the block (heads in parallel, tokens sequential).
//
// All sizes are compile-time defines of the NVRTC module (one module per distinct dimension set, cached), so the same
// source serves Nano and the tiny synthetic configuration; nothing is specialised to Nano.
#include "gdp.h"
#include <map>
#include <algorithm>

namespace nc::gpu {

static const char* GDP_SRC = R"CUDA(
#define NG   (GR + 1)                        /* columns of G: the R keys, then q */
#define NCH  (GDK + GR * GDK + GR * GDV)     /* conv channels of one head */
#define CTOT (GH * NCH)                      /* all conv channels */
#define QSTR (CTOT + GH * GDV)               /* row width of qkvg */
#define DSTR (GH + GH * GR)                  /* row width of db */
#define NWARP (GT / 32)
#define RPP  (GT / GTPR)                     /* rows of S handled per pass */
#define NPASS ((GDV + RPP - 1) / RPP)
#define NZ   ((GDV + 31) / 32)               /* outputs per lane of warp 0 */
/* SREG: the columns a thread owns over all passes fit in registers. They are then loaded once at kernel entry
   (the load overlaps the conv), kept across the B tokens and stored once at the end. Otherwise: load/store per pass. */
#if (NPASS * GCPT <= 32)
#define SREG 1
#else
#define SREG 0
#endif
/* GPRE: the lead thread of a row fetches its output-gate logits together with the conv inputs (few passes only) */
#if (NPASS <= 8)
#define GPRE 1
#else
#define GPRE 0
#endif
#if (GTPR * GCPT == GDK)
#define INB(j) (true)
#else
#define INB(j) ((j) < GDK)
#endif

__device__ __forceinline__ float wsum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float silu(float a) { return a / (1.0f + expf(-a)); }

extern "C" __global__ void gdp_step(const float* __restrict__ qkvg, int qstr, const float* __restrict__ db, int dstr, float* __restrict__ y,
                                    float* __restrict__ S, float* __restrict__ hist, const float* __restrict__ conv,
                                    const float* __restrict__ negA, const float* __restrict__ dtb,
                                    const float* __restrict__ onorm, int B, float eps)
{
    const int h = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = t % GTPR;           // this thread owns the columns c0 + TPR*jj (jj < CPT) of its rows of S
    const int r0 = t / GTPR;           // its row inside a pass: row = pass*RPP + r0
    __shared__ float sM[NCH];          // [k: R*DK | q: DK | v: R*DV], activated conv output (NOT normalised)
    __shared__ float sGate[NG];        // beta[0..R-1], alpha
    __shared__ float sN[NG];           // sN[g] = G_g . G_g
    __shared__ float sC[NG * NG];      // sC[u*NG + g] = G_u . G_g  for u < g  (raw vectors)
    __shared__ float sZ[GDV];          // gated read of this head
    float* const sG = sM;              // G[g][j] = sG[g*DK + j] : g < R key g, g == R the query
    float* const sV = sM + NG * GDK;   // v[u][i] = sV[u*DV + i]
    float* const Sh = S + (size_t)h * GDV * GDK;

    // ---- 0. fetch everything that does not depend on the token first, so that the loads overlap
#if SREG
    float sr[NPASS * GCPT];
    for (int pass = 0; pass < NPASS; pass++)
        for (int jj = 0; jj < GCPT; jj++) {
            const int i = pass * RPP + r0, j = c0 + GTPR * jj;
            sr[pass * GCPT + jj] = (i < GDV && INB(j)) ? Sh[(size_t)i * GDK + j] : 0.0f;
        }
#endif
    float on[NZ];
    for (int k = 0; k < NZ; k++) on[k] = (warp == 0 && lane + 32 * k < GDV) ? onorm[h * GDV + lane + 32 * k] : 0.0f;

    for (int b = 0; b < B; b++) {
        const float* xin = qkvg + (size_t)b * (size_t)qstr;
        const float* din = db + (size_t)b * (size_t)dstr;

        // ---- 1. conv + SiLU (taps 0..W-2 = history, oldest first; tap W-1 = current token), fp32 in tap order
        for (int lc = t; lc < NCH; lc += GT) {
            int c, si;
            if (lc < GDK)                 { c = h * GDK + lc;                                        si = GR * GDK + lc; }
            else if (lc < GDK + GR * GDK) { c = GH * GDK + h * GR * GDK + (lc - GDK);                si = lc - GDK; }
            else                          { c = GH * GDK + GH * GR * GDK + h * GR * GDV + (lc - GDK - GR * GDK); si = lc; }
            const float* w = conv + (size_t)c * GW;
            float a = 0.0f;
            for (int tap = 0; tap < GW; tap++) {
                const int fb = b - (GW - 1) + tap;            // frame index relative to the first token of this call
                const float f = fb >= 0 ? qkvg[(size_t)fb * (size_t)qstr + c] : hist[(size_t)c * (GW - 1) + (GW - 1) + fb];
                a = tap == 0 ? f * w[0] : a + f * w[tap];
            }
            sM[si] = silu(a);
        }
        // ---- gates: beta[u] = sigmoid, alpha = exp(negA * softplus(d + dt_bias))
        // alpha multiplies the WHOLE state at every token, so a systematic error in it compounds over the memory
        // length of a head (1/(1-alpha) tokens: 1e4..1e6 for the long-memory heads of the real model). The GPU's
        // single-precision expf is not correctly rounded and is BIASED near 0 (measured on this device: mean error
        // +0.23 ulp for arguments in [-3e-3, -3e-5], i.e. +1.4e-8 relative on alpha per token); with it the state of
        // those heads drifted linearly away from the fp32 reference (2e-5 after 1500 real tokens, against 4e-6 for
        // the scalar fp32 loops, and growing). Therefore: for a log-decay |g| < 1/32 (alpha > 0.969, memory > 32
        // tokens) exp(g) is evaluated by its Taylor series in double precision (truncation < 1e-14: the result is
        // the correctly rounded fp32 value, mean error 0.000 ulp); a few FP64 multiply-adds on one thread per head.
        // For larger |g| the memory is at most ~32 tokens, a bias of a fraction of an ulp cannot build up, and expf
        // is kept. (A full double-precision exp/log1p here costs 1.9 us per step; this form costs nothing measurable.)
        for (int i = t; i < NG; i += GT) {
            if (i < GR) {
                sGate[i] = 1.0f / (1.0f + expf(-din[GH + h * GR + i]));
            } else {
                const float z = din[h] + dtb[h];
                const float sp = z > 20.0f ? z : log1pf(expf(z));
                const float g = negA[h] * sp;
                float a;
                if (fabsf(g) < 0.03125f) {
                    const double x = (double)g;
                    a = (float)(1.0 + x * (1.0 + x * (0.5 + x * (1.0 / 6.0 + x * (1.0 / 24.0 + x * (1.0 / 120.0 + x * (1.0 / 720.0)))))));
                } else {
                    a = expf(g);
                }
                sGate[GR] = a;
            }
        }
#if GPRE
        float sg[NPASS];               // silu(output gate) of this thread's rows (lead threads only)
        for (int pass = 0; pass < NPASS; pass++) {
            const int i = pass * RPP + r0;
            sg[pass] = (c0 == 0 && i < GDV) ? silu(xin[CTOT + h * GDV + i]) : 0.0f;
        }
#endif
        __syncthreads();

        // ---- 2. dot products on the un-normalised vectors, one warp per product:
        //         sN[g] = G_g . G_g (NG of them) and sC[u*NG+g] = G_u . G_g for u < g
        {
            int cnt = 0;
            for (int u = 0; u < NG; u++)
                for (int g = u; g < NG; g++, cnt++)
                    if (cnt % NWARP == warp) {
                        float s = 0.0f;
                        for (int j = lane; j < GDK; j += 32) s += sG[u * GDK + j] * sG[g * GDK + j];
                        s = wsum(s);
                        if (lane == 0) { if (u == g) sN[u] = s; else sC[u * NG + g] = s; }
                    }
        }
        __syncthreads();

        // ---- 3. L2 normalisation folded into the state pass: kn_u = rn[u] * k_u, qn = rn[R] * q with
        //         rn[g] = 1 / sqrt(G_g . G_g + 1e-6). Each thread forms its part of P = S_prev . G from the columns
        //         it owns, the TPR threads of a row reduce it with shuffles, then the rank-R update is applied.
        const float alpha = sGate[GR];
        float rn[NG];
        for (int g = 0; g < NG; g++) rn[g] = 1.0f / sqrtf(sN[g] + 1e-6f);
        for (int pass = 0; pass < NPASS; pass++) {
            const int i = pass * RPP + r0;                     // row of S (value dim)
            const bool act = i < GDV;
#if SREG
            float* const s = sr + pass * GCPT;
#else
            float s[GCPT];
            for (int jj = 0; jj < GCPT; jj++) {
                const int j = c0 + GTPR * jj;
                s[jj] = (act && INB(j)) ? Sh[(size_t)i * GDK + j] : 0.0f;
            }
#endif
            float P[NG];
            for (int g = 0; g < NG; g++) P[g] = 0.0f;
            for (int jj = 0; jj < GCPT; jj++) {
                const int j = c0 + GTPR * jj;
                if (INB(j))
                    for (int g = 0; g < NG; g++) P[g] += s[jj] * sG[g * GDK + j];
            }
            for (int g = 0; g < NG; g++)
                for (int o = 1; o < GTPR; o <<= 1) P[g] += __shfl_xor_sync(0xffffffffu, P[g], o);
            if (act) {
                float e[GR];                                   // e[u] = e_u[i] * rn[u]  (so that S += e[u] * k_u raw)
                for (int u = 0; u < GR; u++) {
                    float acc = sV[u * GDV + i] - alpha * (rn[u] * P[u]);
                    for (int m = 0; m < u; m++) acc -= (sC[m * NG + u] * rn[u]) * e[m];      // (kn_m . kn_u) e_m
                    e[u] = sGate[u] * acc * rn[u];
                }
                if (c0 == 0) {
                    float o = alpha * P[GR];
                    for (int u = 0; u < GR; u++) o += sC[u * NG + GR] * e[u];                // (kn_u . q) e_u
                    o *= rn[GR] * (1.0f / sqrtf((float)GDK));
#if GPRE
                    sZ[i] = o * sg[pass];
#else
                    sZ[i] = o * silu(xin[CTOT + h * GDV + i]);
#endif
                }
                for (int jj = 0; jj < GCPT; jj++) {
                    const int j = c0 + GTPR * jj;
                    if (INB(j)) {
                        float v = alpha * s[jj];
                        for (int u = 0; u < GR; u++) v += e[u] * sG[u * GDK + j];
#if SREG
                        s[jj] = v;
#else
                        Sh[(size_t)i * GDK + j] = v;
#endif
                    }
                }
            }
        }
        __syncthreads();

        // ---- 4. per-head RMS norm of the gated read (the gate was applied above)
        if (warp == 0) {
            float s = 0.0f;
            for (int i = lane; i < GDV; i += 32) s += sZ[i] * sZ[i];
            s = wsum(s);
            const float r = 1.0f / sqrtf(s / (float)GDV + eps);
            float* yo = y + (size_t)b * (GH * GDV) + h * GDV;
            for (int k = 0; k < NZ; k++)
                if (lane + 32 * k < GDV) yo[lane + 32 * k] = sZ[lane + 32 * k] * r * on[k];
        }
        // no barrier needed here: phase 1 of the next token writes sM/sGate only, sZ is rewritten after two barriers
    }

#if SREG
    for (int pass = 0; pass < NPASS; pass++)
        for (int jj = 0; jj < GCPT; jj++) {
            const int i = pass * RPP + r0, j = c0 + GTPR * jj;
            if (i < GDV && INB(j)) Sh[(size_t)i * GDK + j] = sr[pass * GCPT + jj];
        }
#endif
    // ---- conv history: the last W-1 raw frames, oldest first (ascending j reads only indices >= j: in place is safe)
    for (int lc = t; lc < NCH; lc += GT) {
        int c;
        if (lc < GDK)                 c = h * GDK + lc;
        else if (lc < GDK + GR * GDK) c = GH * GDK + h * GR * GDK + (lc - GDK);
        else                          c = GH * GDK + GH * GR * GDK + h * GR * GDV + (lc - GDK - GR * GDK);
        for (int j = 0; j < GW - 1; j++) {
            const int fb = B - (GW - 1) + j;
            const float f = fb >= 0 ? qkvg[(size_t)fb * (size_t)qstr + c] : hist[(size_t)c * (GW - 1) + (GW - 1) + fb];
            hist[(size_t)c * (GW - 1) + j] = f;
        }
    }
}

__device__ __forceinline__ void gdp_step_verify_body(const float* __restrict__ qkvg, int qstr, const float* __restrict__ db, int dstr, float* __restrict__ y,
                                                     float* __restrict__ S_ring, size_t nS, int cur_s, float* __restrict__ hist_ring, int h_head,
                                                     const float* __restrict__ conv, const float* __restrict__ negA, const float* __restrict__ dtb,
                                                     const float* __restrict__ onorm, int B, float eps)
{
    const int h = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = t % GTPR;
    const int r0 = t / GTPR;
    __shared__ float sM[NCH];
    __shared__ float sGate[NG];
    __shared__ float sN[NG];
    __shared__ float sC[NG * NG];
    __shared__ float sZ[GDV];
    float* const sG = sM;
    float* const sV = sM + NG * GDK;
    const float* const Sh_in = S_ring + (size_t)cur_s * nS + (size_t)h * GDV * GDK;

#if SREG
    float sr[NPASS * GCPT];
    for (int pass = 0; pass < NPASS; pass++)
        for (int jj = 0; jj < GCPT; jj++) {
            const int i = pass * RPP + r0, j = c0 + GTPR * jj;
            sr[pass * GCPT + jj] = (i < GDV && INB(j)) ? Sh_in[(size_t)i * GDK + j] : 0.0f;
        }
#endif
    float on[NZ];
    for (int k = 0; k < NZ; k++) on[k] = (warp == 0 && lane + 32 * k < GDV) ? onorm[h * GDV + lane + 32 * k] : 0.0f;

    for (int b = 0; b < B; b++) {
        const float* xin = qkvg + (size_t)b * (size_t)qstr;
        const float* din = db + (size_t)b * (size_t)dstr;
        const int dst_slot = (cur_s + 1 + b) % 5;
        float* const Sh_out = S_ring + (size_t)dst_slot * nS + (size_t)h * GDV * GDK;
        const float* const Sh_prev = (b == 0) ? Sh_in : (S_ring + (size_t)((cur_s + b) % 5) * nS + (size_t)h * GDV * GDK);

        for (int lc = t; lc < NCH; lc += GT) {
            int c, si;
            if (lc < GDK)                 { c = h * GDK + lc;                                        si = GR * GDK + lc; }
            else if (lc < GDK + GR * GDK) { c = GH * GDK + h * GR * GDK + (lc - GDK);                si = lc - GDK; }
            else                          { c = GH * GDK + GH * GR * GDK + h * GR * GDV + (lc - GDK - GR * GDK); si = lc; }
            const float* w = conv + (size_t)c * GW;
            float a = 0.0f;
            for (int tap = 0; tap < GW; tap++) {
                const int fb = b - (GW - 1) + tap;
                const float f = fb >= 0 ? qkvg[(size_t)fb * (size_t)qstr + c]
                                        : hist_ring[(size_t)((h_head + fb + 16) & 7) * CTOT + c];
                a = tap == 0 ? f * w[0] : a + f * w[tap];
            }
            sM[si] = silu(a);
        }
        for (int i = t; i < NG; i += GT) {
            if (i < GR) {
                sGate[i] = 1.0f / (1.0f + expf(-din[GH + h * GR + i]));
            } else {
                const float z = din[h] + dtb[h];
                const float sp = z > 20.0f ? z : log1pf(expf(z));
                const float g = negA[h] * sp;
                float a;
                if (fabsf(g) < 0.03125f) {
                    const double x = (double)g;
                    a = (float)(1.0 + x * (1.0 + x * (0.5 + x * (1.0 / 6.0 + x * (1.0 / 24.0 + x * (1.0 / 120.0 + x * (1.0 / 720.0)))))));
                } else {
                    a = expf(g);
                }
                sGate[GR] = a;
            }
        }
#if GPRE
        float sg[NPASS];
        for (int pass = 0; pass < NPASS; pass++) {
            const int i = pass * RPP + r0;
            sg[pass] = (c0 == 0 && i < GDV) ? silu(xin[CTOT + h * GDV + i]) : 0.0f;
        }
#endif
        __syncthreads();

        {
            int cnt = 0;
            for (int u = 0; u < NG; u++)
                for (int g = u; g < NG; g++, cnt++)
                    if (cnt % NWARP == warp) {
                        float s = 0.0f;
                        for (int j = lane; j < GDK; j += 32) s += sG[u * GDK + j] * sG[g * GDK + j];
                        s = wsum(s);
                        if (lane == 0) { if (u == g) sN[u] = s; else sC[u * NG + g] = s; }
                    }
        }
        __syncthreads();

        const float alpha = sGate[GR];
        float rn[NG];
        for (int g = 0; g < NG; g++) rn[g] = 1.0f / sqrtf(sN[g] + 1e-6f);
        for (int pass = 0; pass < NPASS; pass++) {
            const int i = pass * RPP + r0;
            const bool act = i < GDV;
#if SREG
            float* const s = sr + pass * GCPT;
#else
            float s[GCPT];
            for (int jj = 0; jj < GCPT; jj++) {
                const int j = c0 + GTPR * jj;
                s[jj] = (act && INB(j)) ? Sh_prev[(size_t)i * GDK + j] : 0.0f;
            }
#endif
            float P[NG];
            for (int g = 0; g < NG; g++) P[g] = 0.0f;
            for (int jj = 0; jj < GCPT; jj++) {
                const int j = c0 + GTPR * jj;
                if (INB(j))
                    for (int g = 0; g < NG; g++) P[g] += s[jj] * sG[g * GDK + j];
            }
            for (int g = 0; g < NG; g++)
                for (int o = 1; o < GTPR; o <<= 1) P[g] += __shfl_xor_sync(0xffffffffu, P[g], o);
            if (act) {
                float e[GR];
                for (int u = 0; u < GR; u++) {
                    float acc = sV[u * GDV + i] - alpha * (rn[u] * P[u]);
                    for (int m = 0; m < u; m++) acc -= (sC[m * NG + u] * rn[u]) * e[m];
                    e[u] = sGate[u] * acc * rn[u];
                }
                if (c0 == 0) {
                    float o = alpha * P[GR];
                    for (int u = 0; u < GR; u++) o += sC[u * NG + GR] * e[u];
                    o *= rn[GR] * (1.0f / sqrtf((float)GDK));
#if GPRE
                    sZ[i] = o * sg[pass];
#else
                    sZ[i] = o * silu(xin[CTOT + h * GDV + i]);
#endif
                }
                for (int jj = 0; jj < GCPT; jj++) {
                    const int j = c0 + GTPR * jj;
                    if (INB(j)) {
                        float v = alpha * s[jj];
                        for (int u = 0; u < GR; u++) v += e[u] * sG[u * GDK + j];
#if SREG
                        s[jj] = v;
#endif
                        Sh_out[(size_t)i * GDK + j] = v;
                    }
                }
            }
        }
        __syncthreads();

        if (warp == 0) {
            float s = 0.0f;
            for (int i = lane; i < GDV; i += 32) s += sZ[i] * sZ[i];
            s = wsum(s);
            const float r = 1.0f / sqrtf(s / (float)GDV + eps);
            float* yo = y + (size_t)b * (GH * GDV) + h * GDV;
            for (int k = 0; k < NZ; k++)
                if (lane + 32 * k < GDV) yo[lane + 32 * k] = sZ[lane + 32 * k] * r * on[k];
        }
    }
    for (int lc = t; lc < NCH; lc += GT) {
        int c;
        if (lc < GDK)                 c = h * GDK + lc;
        else if (lc < GDK + GR * GDK) c = GH * GDK + h * GR * GDK + (lc - GDK);
        else                          c = GH * GDK + GH * GR * GDK + h * GR * GDV + (lc - GDK - GR * GDK);
        for (int b = 0; b < B; b++)
            hist_ring[(size_t)((h_head + b) & 7) * CTOT + c] = qkvg[(size_t)b * (size_t)qstr + c];
    }
}
extern "C" __global__ void gdp_step_verify(const float* __restrict__ qkvg, int qstr, const float* __restrict__ db, int dstr, float* __restrict__ y,
                                           float* __restrict__ S_ring, size_t nS, int cur_s, float* __restrict__ hist_ring, int h_head,
                                           const float* __restrict__ conv, const float* __restrict__ negA, const float* __restrict__ dtb,
                                           const float* __restrict__ onorm, int B, float eps) {
    gdp_step_verify_body(qkvg, qstr, db, dstr, y, S_ring, nS, cur_s, hist_ring, h_head, conv, negA, dtb, onorm, B, eps);
}
extern "C" __global__ void gdp_step_verify_dyn(const float* __restrict__ qkvg, int qstr, const float* __restrict__ db, int dstr, float* __restrict__ y,
                                               float* __restrict__ S_ring, size_t nS, const int* __restrict__ ring_idx, float* __restrict__ hist_ring,
                                               const float* __restrict__ conv, const float* __restrict__ negA, const float* __restrict__ dtb,
                                               const float* __restrict__ onorm, int B, float eps) {
    gdp_step_verify_body(qkvg, qstr, db, dstr, y, S_ring, nS, ring_idx[0], hist_ring, ring_idx[1], conv, negA, dtb, onorm, B, eps);
}

extern "C" __global__ void gdp_hist_unpack(const float* __restrict__ hist, float* __restrict__ hist_ring, int C, int wm1, int h_head) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    for (int tap = 0; tap < wm1; tap++)
        hist_ring[(size_t)((h_head - wm1 + tap + 16) & 7) * C + c] = hist[(size_t)c * wm1 + tap];
}
extern "C" __global__ void gdp_hist_pack(const float* __restrict__ hist_ring, float* __restrict__ hist, int C, int wm1, int h_head) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    for (int tap = 0; tap < wm1; tap++)
        hist[(size_t)c * wm1 + tap] = hist_ring[(size_t)((h_head - wm1 + tap + 16) & 7) * C + c];
}
)CUDA";

struct GdpCore {
    GdpDims d;
    Fn fn = nullptr, fn_verify = nullptr, fn_verify_dyn = nullptr, fn_hunpack = nullptr, fn_hpack = nullptr;
    int threads = 0;
    int tpr = 0, cpt = 0;                    // row split of gdp_step (prefill reuses it: same summation order)
    Fn pf_prep = nullptr, pf_scan = nullptr, pf_norm = nullptr, pf_hist = nullptr;   // compiled on first prefill
    int pf_st = 0;                           // threads per block of the scan kernel
    int pf_variant = 0, pf_tb = 0;           // 1 = L2 scan, 2 = shared-memory staged scan (tokens per batch pf_tb)
    u32 pf_smem = 0;                         // dynamic shared memory of the staged scan
    dptr S = 0, hist = 0, conv = 0, negA = 0, dtb = 0, onorm = 0;
    dptr S_ring = 0, hist_ring = 0;
    bool rb_on = false;
    int cur_s = 0, h_head = 0;
    size_t nS = 0, nHist = 0;
};

static int pow2ceil(int x) { int p = 1; while (p < x) p <<= 1; return p; }

static Module* gdp_module(const GdpDims& d, int T, int tpr, int cpt) {
    static std::map<std::string, Module*> cache;
    std::vector<std::string> defs = {
        strf("GH=%d", d.heads), strf("GDK=%d", d.dk), strf("GDV=%d", d.dv), strf("GR=%d", d.r), strf("GW=%d", d.conv),
        strf("GT=%d", T), strf("GTPR=%d", tpr), strf("GCPT=%d", cpt)};
    std::string key;
    for (auto& s : defs) key += s + ";";
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;
    Module* m = compile("gdp", GDP_SRC, defs);
    cache[key] = m;
    return m;
}

GdpCore* gdp_create(const GdpDims& d, const std::vector<f32>& conv, const std::vector<f32>& negA,
                    const std::vector<f32>& dt_bias, const std::vector<f32>& onorm) {
    return gdp_create_geo(d, conv, negA, dt_bias, onorm, 0, 0);
}

GdpCore* gdp_create_geo(const GdpDims& d, const std::vector<f32>& conv, const std::vector<f32>& negA,
                        const std::vector<f32>& dt_bias, const std::vector<f32>& onorm, int threads, int tpr) {
    NC_CHECK(is_init(), "gpu::init() must be called before gdp_create");
    if (d.heads < 1 || d.dk < 1 || d.dv < 1 || d.r < 1 || d.conv < 1)
        die("gdp_create: invalid dimensions heads=%d dk=%d dv=%d r=%d conv=%d", d.heads, d.dk, d.dv, d.r, d.conv);
    if (!(d.norm_eps > 0.0f)) die("gdp_create: norm_eps must be > 0 (got %g)", (double)d.norm_eps);
    const size_t C = (size_t)d.channels();
    const size_t nch = (size_t)d.dk + (size_t)d.r * d.dk + (size_t)d.r * d.dv;
    if (nch > 10000) die("gdp_create: %zu conv channels per head exceed the kernel's shared-memory budget (10000)", nch);
    if (d.dv > 1024) die("gdp_create: dv=%d exceeds the kernel's shared-memory budget (1024)", d.dv);
    if (d.r > 30) die("gdp_create: num_householder=%d not supported (max 30)", d.r);
    if (conv.size() != C * (size_t)d.conv) die("gdp_create: conv has %zu values, expected [C=%zu][W=%d]", conv.size(), C, d.conv);
    if (negA.size() != (size_t)d.heads) die("gdp_create: negA has %zu values, expected %d", negA.size(), d.heads);
    if (dt_bias.size() != (size_t)d.heads) die("gdp_create: dt_bias has %zu values, expected %d", dt_bias.size(), d.heads);
    if (onorm.size() != (size_t)d.heads * d.dv) die("gdp_create: onorm has %zu values, expected %d", onorm.size(), d.heads * d.dv);

    // Thread geometry. TPR threads (a power of two <= 32, so that they sit in one warp) share one row of S, each owning
    // CPT = ceil(dk/TPR) columns. A block may use 65536 registers in total, so 256 threads launch whatever the kernel's
    // register count is (at most 255 per thread); more threads need fewer registers per thread (512 threads: <= 128),
    // and gpu::launch cannot be probed (it dies with CUDA error 701 "too many resources requested for launch").
    // More than 256 threads are therefore used ONLY for kernels that are no bigger than Nano's on every axis that
    // costs registers (updates R <= 3, taps W <= 4, dv <= 64, state columns held per thread NPASS*CPT <= 16); the Nano
    // kernel itself launches with up to 640 threads on this NVRTC (not with 768), i.e. it has >= 25% headroom at 512.
    // Every other shape takes the always-launchable 256-thread geometry. (The earlier, wider rule "R <= 4, CPT <= 16,
    // dv <= 128, W <= 8" admitted shapes that do NOT launch with 512 threads, e.g. dk 128 / dv 128 / R 4: the first
    // gdp_step died with error 701. tests/t_gdp.cpp runs shapes on both sides of the rule.)
    // Should a different NVRTC ever need more registers for Nano, use gdp_create_geo(..., 256, 8) (about 2.5 us slower).
    // Measured on the RTX 5070 Ti, Nano shape, B = 1, queued: 512x8 7.8 us, 256x8 10.5 us, 256x4 10.0 us per step.
    int T = threads;
    if (threads == 0) {
        tpr = pow2ceil((d.dk + 15) / 16);
        if (tpr > 32) tpr = 32;
        const int cpt0 = (d.dk + tpr - 1) / tpr;
        const long long want = (long long)d.dv * tpr;
        auto pick = [&](int tmax) { return ((int)(want > tmax ? tmax : want) + 31) / 32 * 32; };
        T = pick(512);
        if (T > 256) {
            const int rpp = T / tpr, npass = (d.dv + rpp - 1) / rpp;
            if (d.r > 3 || d.conv > 4 || d.dv > 64 || npass * cpt0 > 16) T = pick(256);
        }
    } else {
        if (tpr < 1 || tpr > 32 || (tpr & (tpr - 1)) || T < 32 || T > 1024 || T % 32)
            die("gdp_create_geo: invalid geometry threads=%d tpr=%d", T, tpr);
    }
    const int cpt = (d.dk + tpr - 1) / tpr;

    GdpCore* g = new GdpCore;
    g->d = d;
    g->threads = T;
    g->tpr = tpr;
    g->cpt = cpt;
    Module* mod = gdp_module(d, T, tpr, cpt);
    g->fn = function(mod, "gdp_step");
    g->fn_verify = function(mod, "gdp_step_verify");
    g->fn_verify_dyn = function(mod, "gdp_step_verify_dyn");
    g->fn_hunpack = function(mod, "gdp_hist_unpack");
    g->fn_hpack = function(mod, "gdp_hist_pack");
    g->nS = (size_t)d.heads * d.dv * d.dk;
    g->nHist = C * (size_t)(d.conv - 1);
    g->S = alloc_n<f32>(g->nS);
    g->hist = alloc_n<f32>(g->nHist);           // alloc() returns a valid pointer even for 0 bytes (W == 1)
    g->conv = upload_new(conv);
    g->negA = upload_new(negA);
    g->dtb = upload_new(dt_bias);
    g->onorm = upload_new(onorm);
    gdp_reset(g);
    return g;
}

static void rb_pack(GdpCore* g) {
    if (!g->rb_on) return;
    copy(g->S, g->S_ring + (dptr)((size_t)g->cur_s * g->nS * sizeof(f32)), g->nS * sizeof(f32));
    if (g->d.conv > 1) {
        const int C = g->d.channels(), wm1 = g->d.conv - 1;
        launch1(g->fn_hpack, (u32)((C + 255) / 256), 256, g->hist_ring, g->hist, C, wm1, g->h_head);
    }
}
static void rb_unpack(GdpCore* g) {
    if (!g->rb_on) return;
    copy(g->S_ring + (dptr)((size_t)g->cur_s * g->nS * sizeof(f32)), g->S, g->nS * sizeof(f32));
    if (g->d.conv > 1) {
        const int C = g->d.channels(), wm1 = g->d.conv - 1;
        launch1(g->fn_hunpack, (u32)((C + 255) / 256), 256, g->hist, g->hist_ring, C, wm1, g->h_head);
    }
}

void gdp_enable_rollback(GdpCore* g) {
    if (g->rb_on) return;
    if (g->d.conv > 5) die("gdp_enable_rollback: conv=%d > 5 unsupported by 8-frame history ring", g->d.conv);
    g->S_ring = alloc_n<f32>(5 * g->nS);
    g->hist_ring = alloc_n<f32>(8 * (size_t)g->d.channels());
    fill8(g->S_ring, 0, 5 * g->nS * sizeof(f32));
    fill8(g->hist_ring, 0, 8 * (size_t)g->d.channels() * sizeof(f32));
    g->cur_s = 0;
    g->h_head = 0;
    g->rb_on = true;
    rb_unpack(g);
}
bool gdp_rollback_enabled(const GdpCore* g) { return g->rb_on; }

void gdp_step_verify(GdpCore* g, dptr qkvg, int qstr, dptr db, int dstr, dptr y, int B) {
    if (!g->rb_on) die("gdp_step_verify: rollback ring not enabled");
    if (B < 1 || B > NC_MAX_B) die("gdp_step_verify: B=%d outside 1..%d", B, NC_MAX_B);
    if (!qkvg || !db || !y) die("gdp_step_verify: null device pointer");
    if (qstr < g->d.qkvg_cols() || dstr < g->d.db_cols())
        die("gdp_step_verify: invalid strides qstr=%d dstr=%d", qstr, dstr);
    f32 eps = g->d.norm_eps;
    launch1(g->fn_verify, (u32)g->d.heads, (u32)g->threads, qkvg, qstr, db, dstr, y, g->S_ring, g->nS, g->cur_s,
            g->hist_ring, g->h_head, g->conv, g->negA, g->dtb, g->onorm, B, eps);
    g->cur_s = (g->cur_s + B) % 5;
    g->h_head = (g->h_head + B) & 7;
}

void gdp_step_verify_strided_dyn(GdpCore* g, dptr qkvg, int qstr, dptr db, int dstr, dptr y, int B, dptr ring_idx_dev) {
    if (!g->rb_on) die("gdp_step_verify_strided_dyn: rollback ring not enabled");
    if (B < 1 || B > NC_MAX_B) die("gdp_step_verify_strided_dyn: B=%d outside 1..%d", B, NC_MAX_B);
    if (!qkvg || !db || !y || !ring_idx_dev) die("gdp_step_verify_strided_dyn: null device pointer");
    if (qstr < g->d.qkvg_cols() || dstr < g->d.db_cols())
        die("gdp_step_verify_strided_dyn: invalid strides qstr=%d dstr=%d", qstr, dstr);
    f32 eps = g->d.norm_eps;
    launch1(g->fn_verify_dyn, (u32)g->d.heads, (u32)g->threads, qkvg, qstr, db, dstr, y, g->S_ring, g->nS, ring_idx_dev,
            g->hist_ring, g->conv, g->negA, g->dtb, g->onorm, B, eps);
}

void gdp_ring_state(const GdpCore* g, int* cur_s, int* h_head) {
    if (!g->rb_on) die("gdp_ring_state: rollback ring not enabled");
    if (cur_s) *cur_s = g->cur_s;
    if (h_head) *h_head = g->h_head;
}

void gdp_advance_ring(GdpCore* g, int B) {
    if (!g->rb_on) die("gdp_advance_ring: rollback ring not enabled");
    if (B < 0 || B > NC_MAX_B) die("gdp_advance_ring: B=%d outside 0..%d", B, NC_MAX_B);
    g->cur_s = (g->cur_s + B) % 5;
    g->h_head = (g->h_head + B) & 7;
}

void gdp_rollback(GdpCore* g, int drop) {
    if (!g->rb_on) die("gdp_rollback: rollback ring not enabled");
    if (drop < 0 || drop > 4) die("gdp_rollback: drop=%d outside 0..4", drop);
    g->cur_s = (g->cur_s + 5 - drop) % 5;
    g->h_head = (g->h_head + 8 - drop) & 7;
}

void gdp_step_strided(GdpCore* g, dptr qkvg, int qstr, dptr db, int dstr, dptr y, int B) {
    if (g->rb_on) { gdp_step_verify(g, qkvg, qstr, db, dstr, y, B); return; }
    if (B < 1 || B > NC_MAX_B) die("gdp_step_strided: B=%d outside 1..%d", B, NC_MAX_B);
    if (!qkvg || !db || !y) die("gdp_step_strided: null device pointer");
    if (qstr < g->d.qkvg_cols() || dstr < g->d.db_cols())
        die("gdp_step_strided: invalid strides qstr=%d (min %d) dstr=%d (min %d)", qstr, g->d.qkvg_cols(), dstr, g->d.db_cols());
    f32 eps = g->d.norm_eps;
    launch1(g->fn, (u32)g->d.heads, (u32)g->threads, qkvg, qstr, db, dstr, y, g->S, g->hist, g->conv, g->negA, g->dtb, g->onorm, B, eps);
}

void gdp_step(GdpCore* g, dptr qkvg, dptr db, dptr y, int B) {
    gdp_step_strided(g, qkvg, g->d.qkvg_cols(), db, g->d.db_cols(), y, B);
}

void gdp_reset(GdpCore* g) {
    fill8(g->S, 0, g->nS * sizeof(f32));
    fill8(g->hist, 0, g->nHist * sizeof(f32));
    if (g->rb_on) {
        fill8(g->S_ring, 0, 5 * g->nS * sizeof(f32));
        fill8(g->hist_ring, 0, 8 * (size_t)g->d.channels() * sizeof(f32));
        g->cur_s = 0;
        g->h_head = 0;
    }
}

void gdp_destroy(GdpCore* g) {
    if (!g) return;
    sync();
    if (g->S_ring) release(g->S_ring);
    if (g->hist_ring) release(g->hist_ring);
    release(g->S); release(g->hist); release(g->conv); release(g->negA); release(g->dtb); release(g->onorm);
    delete g;
}

const GdpDims& gdp_dims(const GdpCore* g) { return g->d; }
dptr gdp_S(GdpCore* g) { return g->rb_on ? (g->S_ring + (dptr)((size_t)g->cur_s * g->nS * sizeof(f32))) : g->S; }
dptr gdp_hist(GdpCore* g) { return g->hist; }
size_t gdp_state_floats(const GdpCore* g) { return g->nS + g->nHist; }
void gdp_save(GdpCore* g, dptr dst) {
    rb_pack(g);
    copy(dst, g->S, g->nS * sizeof(f32));
    copy(dst + g->nS * sizeof(f32), g->hist, g->nHist * sizeof(f32));
}
void gdp_load(GdpCore* g, dptr src) {
    copy(g->S, src, g->nS * sizeof(f32));
    copy(g->hist, src + g->nS * sizeof(f32), g->nHist * sizeof(f32));
    rb_unpack(g);
}

// =====================================================================================================================
// PREFILL: the per-token work of gdp_step split into a parallel part (prep), the sequential state recurrence (scan,
// parallel over heads AND rows of S: in spec 03 §5 the row i of S only needs P[i] = S[i,:].G, v[u][i] and per-token
// scalars, so the H*dv rows are independent recurrences) and a parallel output norm.
// BIT-EXACTNESS with gdp_step: every value is computed by the same fp32 expression as in GDP_SRC (copied verbatim,
// same operand order so that NVRTC contracts the same multiply-adds), the warp reductions use the same lane order, and
// the scan uses the core's own row split (TPR threads per row, column c0 + TPR*jj, P reduced by xor shuffles over the
// same lanes). Any change to GDP_SRC's arithmetic must be mirrored here; tests/t_gdp.cpp checks equality to the bit.
//
// Record per (token, head) in the scratch, PK floats (all offsets multiples of 4 for vector loads / 16-byte copies):
//   [0, NSCP)            alpha, beta[R], rn[NG], C[NG][NG] (raw Gram products G_u . G_g, u < g; others 0), padding
//   [OFF_G, +NG*GCOLS)   G = [k_0 .. k_{R-1}, q] activated, NOT normalised, permuted [g][c0][jj] = G[g][c0 + TPR*jj]
//                        with a padded stride GCS >= CPT per c0 (GCS/4 odd: the float4 reads of the TPR threads of a
//                        row hit distinct shared-memory banks); zero where jj >= CPT or c0 + TPR*jj >= dk
//   [OFF_V, +GDV*NVSP)   per row i: v[0][i] .. v[R-1][i], silu(gate[i]), padding to a multiple of 4
// =====================================================================================================================
static const char* GDP_PF_SRC = R"CUDA(
#define NG   (GR + 1)
#define NCH  (GDK + GR * GDK + GR * GDV)
#define CTOT (GH * NCH)
#define QSTR (CTOT + GH * GDV)
#define DSTR (GH + GH * GR)
#define R4(x) (((x) + 3) / 4 * 4)
#define NSC  (1 + GR + NG + NG * NG)
#define NSCP R4(NSC)
#define GC4  ((GCPT + 3) / 4)
#define GCS  (4 * (GC4 + (GC4 % 2 == 0 ? 1 : 0)))
#define GCOLS (GTPR * GCS)
#define OFF_G NSCP
#define OFF_V (OFF_G + NG * GCOLS)
#define NVS  (GR + 1)
#define NVSP R4(NVS)
#define PK   (OFF_V + GDV * NVSP)
#define PNW  (GPT / 32)
#if (GTPR * GCPT == GDK)
#define INB(j) (true)
#else
#define INB(j) ((j) < GDK)
#endif
#if (GCPT % 4 == 0)
#define GV4 1
#else
#define GV4 0
#endif
#if (NVS % 4 == 0)
#define VV4 1
#else
#define VV4 0
#endif

__device__ __forceinline__ float wsum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float silu(float a) { return a / (1.0f + expf(-a)); }

// ---- 1. prep: one block per (token, head). Same conv / gates / products as gdp_step phases 1-2.
extern "C" __global__ void __launch_bounds__(GPT) gdp_pf_prep(const float* __restrict__ qkvg, const float* __restrict__ db,
        const float* __restrict__ hist, const float* __restrict__ conv, const float* __restrict__ negA,
        const float* __restrict__ dtb, float* __restrict__ pack, int t0)
{
    const int tt = blockIdx.x, h = blockIdx.y, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int b = t0 + tt;                                  // token index relative to the first token of the call
    __shared__ float sM[NCH];                               // [k: R*DK | q: DK | v: R*DV] as in gdp_step
    __shared__ float sN[NG];
    __shared__ float sC[NG * NG];
    float* const pk = pack + ((size_t)tt * GH + h) * PK;
    const float* xin = qkvg + (size_t)b * QSTR;
    const float* din = db + (size_t)b * DSTR;

    for (int lc = t; lc < NCH; lc += GPT) {
        int c, si;
        if (lc < GDK)                 { c = h * GDK + lc;                                        si = GR * GDK + lc; }
        else if (lc < GDK + GR * GDK) { c = GH * GDK + h * GR * GDK + (lc - GDK);                si = lc - GDK; }
        else                          { c = GH * GDK + GH * GR * GDK + h * GR * GDV + (lc - GDK - GR * GDK); si = lc; }
        const float* w = conv + (size_t)c * GW;
        float a = 0.0f;
        for (int tap = 0; tap < GW; tap++) {
            const int fb = b - (GW - 1) + tap;
            const float f = fb >= 0 ? qkvg[(size_t)fb * QSTR + c] : hist[(size_t)c * (GW - 1) + (GW - 1) + fb];
            // The rounding sequence is PINNED with intrinsics to the one NVRTC generates for gdp_step's
            // `a = tap == 0 ? f * w[0] : a + f * w[tap]` (measured, tests/t_gdp.cpp fuzz): for W >= 3 the chain
            // fma(f_tap, w_tap, a) starting from round(f_0 w_0); for W == 2 the compiler contracts the other product,
            // fma(f_0, w_0, round(f_1 w_1)). Left to the compiler, this kernel contracted W == 2 the other way
            // (differences of 1e-7..4e-6 on y). If a future NVRTC changes gdp_step's choice the fuzz test fails.
            if (GW == 1)        a = __fmul_rn(f, w[0]);
            else if (GW == 2)   { if (tap == 0) a = f; else a = __fmaf_rn(a, w[0], __fmul_rn(f, w[1])); }
            else                a = tap == 0 ? __fmul_rn(f, w[0]) : __fmaf_rn(f, w[tap], a);
        }
        sM[si] = silu(a);
    }
    for (int i = t; i < NG; i += GPT) {
        if (i < GR) {
            pk[1 + i] = 1.0f / (1.0f + expf(-din[GH + h * GR + i]));
        } else {
            const float z = din[h] + dtb[h];
            const float sp = z > 20.0f ? z : log1pf(expf(z));
            const float g = negA[h] * sp;
            float a;
            if (fabsf(g) < 0.03125f) {
                const double x = (double)g;
                a = (float)(1.0 + x * (1.0 + x * (0.5 + x * (1.0 / 6.0 + x * (1.0 / 24.0 + x * (1.0 / 120.0 + x * (1.0 / 720.0)))))));
            } else {
                a = expf(g);
            }
            pk[0] = a;
        }
    }
    for (int i = t; i < GDV; i += GPT) pk[OFF_V + i * NVSP + GR] = silu(xin[CTOT + h * GDV + i]);
    __syncthreads();
    {
        int cnt = 0;
        for (int u = 0; u < NG; u++)
            for (int g = u; g < NG; g++, cnt++)
                if (cnt % PNW == warp) {
                    float s = 0.0f;
                    for (int j = lane; j < GDK; j += 32) s += sM[u * GDK + j] * sM[g * GDK + j];
                    s = wsum(s);
                    if (lane == 0) { if (u == g) sN[u] = s; else sC[u * NG + g] = s; }
                }
    }
    for (int idx = t; idx < NG * GCOLS; idx += GPT) {
        const int g = idx / GCOLS, r = idx - g * GCOLS, c0 = r / GCS, jj = r - c0 * GCS, j = c0 + GTPR * jj;
        pk[OFF_G + idx] = (jj < GCPT && j < GDK) ? sM[g * GDK + j] : 0.0f;
    }
    for (int idx = t; idx < GR * GDV; idx += GPT) {
        const int u = idx / GDV, i = idx - u * GDV;
        pk[OFF_V + i * NVSP + u] = sM[NG * GDK + u * GDV + i];
    }
    for (int idx = t; idx < GDV * (NVSP - NVS); idx += GPT) {           // padding (never used; keeps the scratch defined)
        const int i = idx / (NVSP - NVS), u = NVS + idx - i * (NVSP - NVS);
        pk[OFF_V + i * NVSP + u] = 0.0f;
    }
    __syncthreads();
    for (int g = t; g < NG; g += GPT) pk[1 + GR + g] = 1.0f / sqrtf(sN[g] + 1e-6f);
    for (int idx = t; idx < NG * NG; idx += GPT) {
        const int u = idx / NG, g = idx - u * NG;
        pk[1 + GR + NG + idx] = u < g ? sC[idx] : 0.0f;
    }
}

// ---- 2. scan: block (row group, head); thread = (row i, column phase c0) exactly as in gdp_step. Tokens in order;
//         the next token's record is fetched into registers while the current one is computed.
struct PfTok {
    float sc[NSCP];
    float gk[NG * GCPT];
    float vs[NVS];
};
__device__ __forceinline__ void pf_load(PfTok& T, const float* __restrict__ pk, int c0, int ii) {
#pragma unroll
    for (int k = 0; k < NSCP; k += 4) {
        const float4 q = *(const float4*)(pk + k);
        T.sc[k] = q.x; T.sc[k + 1] = q.y; T.sc[k + 2] = q.z; T.sc[k + 3] = q.w;
    }
#pragma unroll
    for (int g = 0; g < NG; g++) {
        const float* src = pk + OFF_G + g * GCOLS + c0 * GCS;
#if GV4
#pragma unroll
        for (int jj = 0; jj < GCPT; jj += 4) {
            const float4 q = *(const float4*)(src + jj);
            T.gk[g * GCPT + jj] = q.x; T.gk[g * GCPT + jj + 1] = q.y; T.gk[g * GCPT + jj + 2] = q.z; T.gk[g * GCPT + jj + 3] = q.w;
        }
#else
#pragma unroll
        for (int jj = 0; jj < GCPT; jj++) T.gk[g * GCPT + jj] = src[jj];
#endif
    }
    const float* vsrc = pk + OFF_V + ii * NVSP;
#if VV4
#pragma unroll
    for (int k = 0; k < NVS; k += 4) {
        const float4 q = *(const float4*)(vsrc + k);
        T.vs[k] = q.x; T.vs[k + 1] = q.y; T.vs[k + 2] = q.z; T.vs[k + 3] = q.w;
    }
#else
#pragma unroll
    for (int k = 0; k < NVS; k++) T.vs[k] = vsrc[k];
#endif
}

extern "C" __global__ void __launch_bounds__(GST) gdp_pf_scan(const float* __restrict__ pack, float* __restrict__ y,
                                                             float* __restrict__ S, int Mc)
{
    const int h = blockIdx.y, t = threadIdx.x;
    const int c0 = t % GTPR;
    const int i = blockIdx.x * (GST / GTPR) + t / GTPR;     // row of S (value dim)
    const bool act = i < GDV;
    const int ii = act ? i : 0;
    float* const Sh = S + (size_t)h * GDV * GDK;
    float s[GCPT];
#pragma unroll
    for (int jj = 0; jj < GCPT; jj++) {
        const int j = c0 + GTPR * jj;
        s[jj] = (act && INB(j)) ? Sh[(size_t)i * GDK + j] : 0.0f;
    }
    PfTok cur, nxt;
    pf_load(cur, pack + (size_t)h * PK, c0, ii);
    for (int tt = 0; tt < Mc; tt++) {
        const int tn = tt + 1 < Mc ? tt + 1 : tt;
        pf_load(nxt, pack + ((size_t)tn * GH + h) * PK, c0, ii);

        float P[NG];
#pragma unroll
        for (int g = 0; g < NG; g++) P[g] = 0.0f;
#pragma unroll
        for (int jj = 0; jj < GCPT; jj++) {
            const int j = c0 + GTPR * jj;
            if (INB(j))
#pragma unroll
                for (int g = 0; g < NG; g++) P[g] += s[jj] * cur.gk[g * GCPT + jj];
        }
#pragma unroll
        for (int g = 0; g < NG; g++)
            for (int o = 1; o < GTPR; o <<= 1) P[g] += __shfl_xor_sync(0xffffffffu, P[g], o);
        if (act) {
            const float alpha = cur.sc[0];
            const float* const beta = cur.sc + 1;
            const float* const rn = cur.sc + 1 + GR;
            const float* const sC = cur.sc + 1 + GR + NG;
            float e[GR];
#pragma unroll
            for (int u = 0; u < GR; u++) {
                float acc = cur.vs[u] - alpha * (rn[u] * P[u]);
#pragma unroll
                for (int m = 0; m < u; m++) acc -= (sC[m * NG + u] * rn[u]) * e[m];
                e[u] = beta[u] * acc * rn[u];
            }
            if (c0 == 0) {
                float o = alpha * P[GR];
#pragma unroll
                for (int u = 0; u < GR; u++) o += sC[u * NG + GR] * e[u];
                o *= rn[GR] * (1.0f / sqrtf((float)GDK));
                y[(size_t)tt * (GH * GDV) + h * GDV + i] = o * cur.vs[GR];
            }
#pragma unroll
            for (int jj = 0; jj < GCPT; jj++) {
                const int j = c0 + GTPR * jj;
                if (INB(j)) {
                    float v = alpha * s[jj];
#pragma unroll
                    for (int u = 0; u < GR; u++) v += e[u] * cur.gk[u * GCPT + jj];
                    s[jj] = v;
                }
            }
        }
        cur = nxt;
    }
#pragma unroll
    for (int jj = 0; jj < GCPT; jj++) {
        const int j = c0 + GTPR * jj;
        if (act && INB(j)) Sh[(size_t)i * GDK + j] = s[jj];
    }
}

// ---- 2b. scan, shared-memory staged (the default when the batch fits): same threads, same arithmetic, same order
//          as gdp_pf_scan, but the block's part of the records (scalars, G, its rows' v) for GTB tokens at a time is
//          copied ONCE per block into shared memory with cp.async (double-buffered: the next batch streams in while
//          the current one is computed), instead of every thread re-reading the head's whole record from L2 at every
//          token. Dynamic shared memory: 2 * GTB * TOKF floats.
#define RPB2  (GST2 / GTPR)
#define TOKF  (NSCP + NG * GCOLS + RPB2 * NVSP)
#define NQ_SC (NSCP / 4)
#define NQ_G  (NG * GCOLS / 4)
#define NQ_V  (RPB2 * NVSP / 4)
#define NQ    (NQ_SC + NQ_G + NQ_V)
__device__ __forceinline__ void cpa16(float* sdst, const float* gsrc) {
    const unsigned sa = (unsigned)__cvta_generic_to_shared(sdst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sa), "l"(gsrc) : "memory");
}
__device__ __forceinline__ void cpa_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void cpa_wait1() { asm volatile("cp.async.wait_group 1;\n" ::: "memory"); }

__device__ __forceinline__ void pf2_issue(float* buf, const float* __restrict__ pack, int h, int i0, int tb0, int n, int t) {
    for (int q = t; q < n * NQ; q += GST2) {
        const int k = q / NQ, r = q - k * NQ;
        const float* pk = pack + ((size_t)(tb0 + k) * GH + h) * PK;
        float* dst = buf + k * TOKF;
        if (r < NQ_SC) cpa16(dst + 4 * r, pk + 4 * r);
        else if (r < NQ_SC + NQ_G) cpa16(dst + 4 * r, pk + OFF_G + 4 * (r - NQ_SC));
        else {
            const int vr = r - NQ_SC - NQ_G;                       // float4 index inside the block's rows of v
            if (i0 * NVSP + 4 * vr < GDV * NVSP) cpa16(dst + 4 * r, pk + OFF_V + i0 * NVSP + 4 * vr);
        }
    }
}

extern "C" __global__ void __launch_bounds__(GST2) gdp_pf_scan2(const float* __restrict__ pack, float* __restrict__ y,
                                                               float* __restrict__ S, int Mc)
{
    extern __shared__ float4 smem4[];
    float* const smem = (float*)smem4;
    const int h = blockIdx.y, t = threadIdx.x;
    const int c0 = t % GTPR, r0 = t / GTPR;
    const int i0 = blockIdx.x * RPB2;
    const int i = i0 + r0;                                     // row of S (value dim)
    const bool act = i < GDV;
    float* const Sh = S + (size_t)h * GDV * GDK;
    float s[GCPT];
#pragma unroll
    for (int jj = 0; jj < GCPT; jj++) {
        const int j = c0 + GTPR * jj;
        s[jj] = (act && INB(j)) ? Sh[(size_t)i * GDK + j] : 0.0f;
    }
    const int nb = (Mc + GTB - 1) / GTB;
    pf2_issue(smem, pack, h, i0, 0, Mc < GTB ? Mc : GTB, t);
    cpa_commit();
    for (int bt = 0; bt < nb; bt++) {
        if (bt + 1 < nb) {
            const int tb = (bt + 1) * GTB, n = Mc - tb < GTB ? Mc - tb : GTB;
            pf2_issue(smem + ((bt + 1) & 1) * (GTB * TOKF), pack, h, i0, tb, n, t);
        }
        cpa_commit();
        cpa_wait1();
        __syncthreads();
        const float* const buf = smem + (bt & 1) * (GTB * TOKF);
        const int n = Mc - bt * GTB < GTB ? Mc - bt * GTB : GTB;
        for (int k = 0; k < n; k++) {
            const float* const rec = buf + k * TOKF;
            const int tt = bt * GTB + k;
            float gk[NG * GCPT];
#pragma unroll
            for (int g = 0; g < NG; g++) {
                const float* src = rec + NSCP + g * GCOLS + c0 * GCS;
#if GV4
#pragma unroll
                for (int jj = 0; jj < GCPT; jj += 4) {
                    const float4 q = *(const float4*)(src + jj);
                    gk[g * GCPT + jj] = q.x; gk[g * GCPT + jj + 1] = q.y; gk[g * GCPT + jj + 2] = q.z; gk[g * GCPT + jj + 3] = q.w;
                }
#else
#pragma unroll
                for (int jj = 0; jj < GCPT; jj++) gk[g * GCPT + jj] = src[jj];
#endif
            }
            float P[NG];
#pragma unroll
            for (int g = 0; g < NG; g++) P[g] = 0.0f;
#pragma unroll
            for (int jj = 0; jj < GCPT; jj++) {
                const int j = c0 + GTPR * jj;
                if (INB(j))
#pragma unroll
                    for (int g = 0; g < NG; g++) P[g] += s[jj] * gk[g * GCPT + jj];
            }
#pragma unroll
            for (int g = 0; g < NG; g++)
                for (int o = 1; o < GTPR; o <<= 1) P[g] += __shfl_xor_sync(0xffffffffu, P[g], o);
            if (act) {
                const float* const vs = rec + NSCP + NG * GCOLS + r0 * NVSP;
                const float alpha = rec[0];
                const float* const beta = rec + 1;
                const float* const rn = rec + 1 + GR;
                const float* const sC = rec + 1 + GR + NG;
                float e[GR];
#pragma unroll
                for (int u = 0; u < GR; u++) {
                    float acc = vs[u] - alpha * (rn[u] * P[u]);
#pragma unroll
                    for (int m = 0; m < u; m++) acc -= (sC[m * NG + u] * rn[u]) * e[m];
                    e[u] = beta[u] * acc * rn[u];
                }
                if (c0 == 0) {
                    float o = alpha * P[GR];
#pragma unroll
                    for (int u = 0; u < GR; u++) o += sC[u * NG + GR] * e[u];
                    o *= rn[GR] * (1.0f / sqrtf((float)GDK));
                    y[(size_t)tt * (GH * GDV) + h * GDV + i] = o * vs[GR];
                }
#pragma unroll
                for (int jj = 0; jj < GCPT; jj++) {
                    const int j = c0 + GTPR * jj;
                    if (INB(j)) {
                        float v = alpha * s[jj];
#pragma unroll
                        for (int u = 0; u < GR; u++) v += e[u] * gk[u * GCPT + jj];
                        s[jj] = v;
                    }
                }
            }
        }
        __syncthreads();                                       // the buffer is refilled at the next iteration
    }
#pragma unroll
    for (int jj = 0; jj < GCPT; jj++) {
        const int j = c0 + GTPR * jj;
        if (act && INB(j)) Sh[(size_t)i * GDK + j] = s[jj];
    }
}

// ---- 3. per-head RMS norm of the gated read, in place: one warp per (token, head), as gdp_step phase 4
extern "C" __global__ void gdp_pf_norm(float* __restrict__ y, const float* __restrict__ onorm, int n, float eps)
{
    const int w = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (w >= n) return;
    const int h = w % GH;
    float* yo = y + (size_t)w * GDV;
    float s = 0.0f;
    for (int i = lane; i < GDV; i += 32) s += yo[i] * yo[i];
    s = wsum(s);
    const float r = 1.0f / sqrtf(s / (float)GDV + eps);
    for (int i = lane; i < GDV; i += 32) yo[i] = yo[i] * r * onorm[h * GDV + i];
}

// ---- 4. conv history: the last W-1 raw frames of the call, oldest first (in place: reads only indices >= j)
extern "C" __global__ void gdp_pf_hist(const float* __restrict__ qkvg, float* __restrict__ hist, int M)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= CTOT) return;
    for (int j = 0; j < GW - 1; j++) {
        const int fb = M - (GW - 1) + j;
        const float f = fb >= 0 ? qkvg[(size_t)fb * QSTR + c] : hist[(size_t)c * (GW - 1) + (GW - 1) + fb];
        hist[(size_t)c * (GW - 1) + j] = f;
    }
}
)CUDA";

static const int PF_PT = 128;            // threads of the prep kernel
static const int PF_MAX_CHUNK = 4096;    // tokens per launch, at most (kernel-duration bound, see gdp_prefill)
// Kernel-duration bound for shapes larger than Nano : 4096 tokens per launch is ~2 ms at Nano size but the
// module accepts much larger heads (dk, dv up to ~1000, any number of heads), where a 4096-token scan launch would run
// for hundreds of ms and stall the display. The tokens per launch are therefore also bounded by a work budget:
// "units" per token = multiply-adds of the scan (H * dv * dk * (R+1)) + of the prep (H * channels * (W + R + 2)).
// Nano: 9.4e5 units per token, 0.72 us measured (1.3e12 units/s); the budget below is 8 x (4096 Nano tokens), so
// every shape up to 8 x Nano's work per token keeps 4096 tokens per launch and larger ones get proportionally fewer
// (measured with the budget active, RTX 5070 Ti: see gdp.h). Results do not depend on the chunk length (bit-identical).
static const double PF_UNITS_PER_LAUNCH = 3.0e10;
static size_t pf_launch_cap(const GdpDims& d) {
    const double nch = (double)d.dk + (double)d.r * d.dk + (double)d.r * d.dv;
    const double units = (double)d.heads * ((double)d.dv * d.dk * (d.r + 1) + nch * (d.conv + d.r + 2));
    const double cap = PF_UNITS_PER_LAUNCH / units;
    return cap >= (double)PF_MAX_CHUNK ? (size_t)PF_MAX_CHUNK : cap < 1.0 ? (size_t)1 : (size_t)cap;
}
static size_t r4(size_t x) { return (x + 3) / 4 * 4; }
// layout constants of GDP_PF_SRC, mirrored on the host
struct PfLayout { size_t nscp, gcs, gcols, nvsp, pk; };
static PfLayout pf_layout(const GdpDims& d, int tpr, int cpt) {
    PfLayout L;
    const size_t NG = (size_t)d.r + 1, c4 = ((size_t)cpt + 3) / 4;
    L.nscp = r4(1 + d.r + NG + NG * NG);
    L.gcs = 4 * (c4 + (c4 % 2 == 0 ? 1 : 0));
    L.gcols = (size_t)tpr * L.gcs;
    L.nvsp = r4((size_t)d.r + 1);
    L.pk = L.nscp + NG * L.gcols + (size_t)d.dv * L.nvsp;
    return L;
}
static size_t pf_floats_per_head(const GdpDims& d, int tpr, int cpt) { return pf_layout(d, tpr, cpt).pk; }   // = PK

// Tuning / diagnostics (see gdp.h): scan variant (-1 auto, 1 = L2 scan, 2 = shared-memory staged), threads per scan
// block (0 auto), tokens per staged batch (0 auto). Read when a core compiles its prefill kernels.
static int g_pf_variant = -1, g_pf_threads = 0, g_pf_tb = 0;
void gdp_prefill_tune(int variant, int threads, int tokens_per_batch) {
    // The scan relies on whole warps and on the TPR threads of a row sitting in one warp (xor shuffles), and on every
    // block owning whole rows: a thread count that is not a multiple of 32 would reduce P over missing lanes and make two
    // blocks write the same row of S (100 threads used to be accepted silently). Refuse it here.
    if (!(variant == -1 || variant == 1 || variant == 2)) die("gdp_prefill_tune: variant=%d (must be -1, 1 or 2)", variant);
    if (threads != 0 && (threads < 32 || threads > 1024 || threads % 32))
        die("gdp_prefill_tune: threads=%d (must be 0 or a multiple of 32 in 32..1024)", threads);
    if (tokens_per_batch < 0) die("gdp_prefill_tune: tokens_per_batch=%d < 0", tokens_per_batch);
    g_pf_variant = variant; g_pf_threads = threads; g_pf_tb = tokens_per_batch;
}
static const size_t PF_SMEM_MAX = 48 * 1024;   // dynamic shared memory without an opt-in attribute

static void pf_compile(GdpCore* g) {
    if (g->pf_scan) return;
    const GdpDims& d = g->d;
    auto threads_for = [&](int cap) {
        int st = d.dv * g->tpr;
        st = (st + 31) / 32 * 32;
        if (st > cap) st = cap;
        if (st < 32) st = 32;
        return st;
    };
    // L2 scan (variant 1): 64 threads per block (its best setting).
    int st = threads_for(64);
    // staged scan (variant 2): 256 threads per block by default. Measured, Nano, M = 8192, chunk 4096 (scan phase /
    // whole prefill, us per token): 64 thr 0.51 / 0.77 (batch 4), 128 thr 0.50 / 0.75, 256 thr 0.48 / 0.72,
    // 512 thr 0.77 / 1.01; L2 scan 0.58 / 0.81.
    int st2 = threads_for(g_pf_threads > 0 ? g_pf_threads : 256);
    const PfLayout L = pf_layout(d, g->tpr, g->cpt);
    const size_t NG = (size_t)d.r + 1;
    const size_t tokf = L.nscp + NG * L.gcols + (size_t)(st2 / g->tpr) * L.nvsp;
    int tb = (int)(PF_SMEM_MAX / (2 * tokf * sizeof(f32)));
    if (tb > 16) tb = 16;
    if (g_pf_tb > 0 && g_pf_tb < tb) tb = g_pf_tb;
    int variant = g_pf_variant > 0 ? g_pf_variant : 2;
    if (tb < 1) variant = 1;                                   // records too large for the staged batch
    if (variant == 2) st = st2;
    g->pf_st = st;
    g->pf_variant = variant;
    g->pf_tb = variant == 2 ? tb : 0;
    g->pf_smem = variant == 2 ? (u32)(2 * (size_t)tb * tokf * sizeof(f32)) : 0;
    static std::map<std::string, Module*> cache;
    std::vector<std::string> defs = {
        strf("GH=%d", d.heads), strf("GDK=%d", d.dk), strf("GDV=%d", d.dv), strf("GR=%d", d.r), strf("GW=%d", d.conv),
        strf("GTPR=%d", g->tpr), strf("GCPT=%d", g->cpt), strf("GPT=%d", PF_PT), strf("GST=%d", st),
        strf("GST2=%d", st), strf("GTB=%d", tb < 1 ? 1 : tb)};
    std::string key;
    for (auto& s : defs) key += s + ";";
    Module* m;
    auto it = cache.find(key);
    if (it != cache.end()) m = it->second;
    else { m = compile("gdp_prefill", GDP_PF_SRC, defs); cache[key] = m; }
    g->pf_prep = function(m, "gdp_pf_prep");
    g->pf_scan = function(m, variant == 2 ? "gdp_pf_scan2" : "gdp_pf_scan");
    g->pf_norm = function(m, "gdp_pf_norm");
    g->pf_hist = function(m, "gdp_pf_hist");
}

// Diagnostics: per-phase GPU time with timing events (synchronises after every chunk: not for production).
static struct { bool on = false; Event ev[4] = {}; GdpPrefillProfile acc; } g_prof;
static void prof_mark(int k) { record(g_prof.ev[k]); }
static void prof_collect() {
    event_wait(g_prof.ev[3]);
    const double a = event_ms(g_prof.ev[0], g_prof.ev[1]), b = event_ms(g_prof.ev[1], g_prof.ev[2]), c = event_ms(g_prof.ev[2], g_prof.ev[3]);
    g_prof.acc.prep_ms += a; g_prof.acc.scan_ms += b; g_prof.acc.norm_ms += c;
    g_prof.acc.max_launch_ms = std::max(g_prof.acc.max_launch_ms, std::max(a, std::max(b, c)));
    g_prof.acc.chunks++;
}
void gdp_prefill_profile(bool on) {
    if (on && !g_prof.ev[0]) for (auto& e : g_prof.ev) e = event_create(false, true);
    g_prof.on = on;
    g_prof.acc = GdpPrefillProfile{};
}
GdpPrefillProfile gdp_prefill_profile_read() { return g_prof.acc; }
int gdp_prefill_variant(GdpCore* g) { pf_compile(g); return g->pf_variant; }

size_t gdp_prefill_bytes_per_token(const GdpCore* g) {
    return pf_floats_per_head(g->d, g->tpr, g->cpt) * (size_t)g->d.heads * sizeof(f32);
}

void gdp_prefill(GdpCore* g, dptr qkvg, dptr db, dptr y, int M, dptr scratch, size_t scratch_bytes) {
    if (M < 1) die("gdp_prefill: M=%d < 1", M);
    if (!qkvg || !db || !y || !scratch) die("gdp_prefill: null device pointer");
    if (scratch & 15) die("gdp_prefill: scratch must be 16-byte aligned");
    const size_t per = gdp_prefill_bytes_per_token(g);
    if (scratch_bytes < per) die("gdp_prefill: scratch of %zu bytes < %zu bytes per token", scratch_bytes, per);
    rb_pack(g);
    pf_compile(g);
    const GdpDims& d = g->d;
    // Kernel-duration bound (the GPU also drives the display: no launch may run for long). The scan launch iterates
    // over the chunk's tokens; at Nano size it costs ~0.5 us per token (4096 tokens: ~2 ms measured), so 4096 tokens per launch
    // keep every launch of every realistic shape far below the ~200 ms budget whatever scratch the caller passes.
    size_t chunk = scratch_bytes / per;
    chunk = std::min(chunk, pf_launch_cap(d));                 // <= PF_MAX_CHUNK, fewer for shapes much larger than Nano
    const size_t oc = (size_t)d.out_cols();
    f32 eps = d.norm_eps;
    const bool prof = g_prof.on;
    for (int t0 = 0; t0 < M;) {
        int mc = (int)std::min<size_t>(chunk, (size_t)(M - t0));
        if (prof) prof_mark(0);
        {
            void* a[] = {&qkvg, &db, &g->hist, &g->conv, &g->negA, &g->dtb, &scratch, &t0};
            launch(g->pf_prep, (u32)mc, (u32)d.heads, 1, PF_PT, 1, 1, 0, a);
        }
        if (prof) prof_mark(1);
        dptr yc = y + (size_t)t0 * oc * sizeof(f32);
        {
            const int rpb = g->pf_st / g->tpr;
            void* a[] = {&scratch, &yc, &g->S, &mc};
            launch(g->pf_scan, (u32)((d.dv + rpb - 1) / rpb), (u32)d.heads, 1, (u32)g->pf_st, 1, 1, g->pf_smem, a);
        }
        if (prof) prof_mark(2);
        {
            int n = mc * d.heads;
            void* a[] = {&yc, &g->onorm, &n, &eps};
            launch(g->pf_norm, (u32)((n + 3) / 4), 1, 1, 128, 1, 1, 0, a);
        }
        if (prof) { prof_mark(3); prof_collect(); }
        t0 += mc;
    }
    if (d.conv > 1) {
        void* a[] = {&qkvg, &g->hist, &M};
        const u32 C = (u32)d.channels();
        launch(g->pf_hist, (C + 255) / 256, 1, 1, 256, 1, 1, 0, a);
    }
    rb_unpack(g);
}

static dptr g_pf_scratch = 0;
static size_t g_pf_scratch_bytes = 0;
static const int PF_DEFAULT_CHUNK = 1024;      // 90 MB at Nano size; 512: ~6% slower, 4096: ~2% faster

void gdp_prefill(GdpCore* g, dptr qkvg, dptr db, dptr y, int M) {
    // 1024 tokens, but never more than 256 MB of module-owned scratch (a large shape, e.g. 64 heads of
    // dk = dv = 1024, needs 2 MB of scratch per token and would otherwise allocate 2 GB behind the caller's back)
    const size_t per = gdp_prefill_bytes_per_token(g);
    const size_t ntok = std::clamp<size_t>(((size_t)256 << 20) / per, 1, PF_DEFAULT_CHUNK);
    const size_t want = per * ntok;
    if (g_pf_scratch_bytes < want) {
        if (g_pf_scratch) { sync(); release(g_pf_scratch); }
        g_pf_scratch = alloc(want);
        g_pf_scratch_bytes = want;
    }
    gdp_prefill(g, qkvg, db, y, M, g_pf_scratch, g_pf_scratch_bytes);
}

void gdp_prefill_release_scratch() {
    if (!g_pf_scratch) return;
    sync();
    release(g_pf_scratch);
    g_pf_scratch = 0;
    g_pf_scratch_bytes = 0;
}

} // namespace nc::gpu
