// expert.cpp — routed MXFP4 experts resident in VRAM. See expert.h for the contract.
//
// Two launches per experts_run, both shaped like the dense mat-vec kernel C of linear.cpp (the weights are cold, the kernels
// must be memory-bound): a thread owns one 32-column block of the matrix = ONE 128-bit load (32 nibbles) + one scale
// byte per row, keeps its 32 inputs in registers, turns each nibble into a float with 3 integer operations (see "nibble
// decode" below), applies the block scale to the 32-term partial sum as two exact power-of-two factors, and the row is
// reduced with warp shuffles. The loads of RU rows are issued before any of them is consumed.
//   phase 1  grid = pairs x ceil(hidden / R1) : g[pair][j] = act(W1[j,:] . r[b])
//   phase 2  grid = B x ceil(latent / R2)     : z[b][i] = sum over the pairs of row b of weight * (W2[i,:] . g[pair])
//            (a block may hold PL2 groups of threads that work on different pairs at the same time; default 1)
// The pair list (record address, weight, row ranges) is a by-value kernel argument.
//
// With 4 bits per weight the kernels need 2-3 times more instructions per byte read than the FP8 mat-vec, so the decode
// cost decides whether they are memory-bound: with the fix-up decode (DEC 2) or the table decode (DEC 1) a call on ten
// cold Nano experts takes 64-68 us, with the native decode (DEC 0) 52 us, i.e. ~770 GB/s net of the launch overhead.
//
// REQUIREMENT: the module must be compiled with IEEE subnormal support (NVRTC default). --use_fast_math / --ftz would
// turn the code 0.5 into 0 in the native decode; tests/t_gexpert.cpp would report it.
#include "expert.h"
#include <algorithm>

namespace nc::gpu {

static const char* EXPERT_KSRC = R"KS(
typedef unsigned int u32;
typedef unsigned long long u64;

struct PairList {
    u64   rec[MAXP];          // device address of the record of pair p
    float w[MAXP];            // mixing weight of pair p
    int   start[MAXB + 1];    // the pairs of batch row b are start[b] .. start[b+1]-1 ; start[b > B] = total
    int   total;
};
#if PL_BYVAL
#define PLPARAM PairList plarg
#define PLREF plarg
#else
#define PLPARAM const PairList* plarg
#define PLREF (*plarg)
#endif

// ---- nibble decode. Three variants, selected with -DDEC (0 is the default, the others exist for comparison):
//  DEC 0  "native": an E2M1 code IS the top of an fp32 pattern. With the 3 magnitude bits m placed at bits 24..22
//         (exponent field = m >> 1, top mantissa bit = m & 1) the float is exactly mag * 2^-126 for all 8 codes:
//         exponent field 0 is fp32's own subnormal range (0 and 0.5 * 2^-126), fields 1..3 give 1, 1.5, 2, 3, 4, 6.
//         So decoding is: shift the nibble to the top, arithmetic shift right by 6 (sign stays at bit 31, m lands at
//         24..22), mask. 3 integer operations, no table, no fix-up. To keep the products in the normal range the
//         inputs are pre-multiplied by 2^96 (XSCALE) when they are loaded into registers (phase 1) or stored (phase 1
//         output = phase 2 input), and the block scale becomes 2^(s - 127 + 126 - 96) = 2^(s - 97).
//         Consequence: |r| must be < 2^31 (the scaled input overflows at 2^32); a 32-term partial sum whose true
//         magnitude is below 2^-96 is subnormal in the scaled domain and keeps an absolute accuracy of
//         2^-120 * block scale instead of 24 relative bits. Everything else is ordinary fp32 arithmetic on exact weights.
//  DEC 1  table: 2 * magnitude from a 16-entry table held in a 32-bit constant, then int -> float.
//  DEC 2  arithmetic: for m >= 2 the value is (1 + (m&1)/2) * 2^((m>>1)-1), i.e. bits (m << 22) + (126 << 23);
//         for m = 0, 1 that gives 0.5, 0.75 and the true value is exactly 2*f - 1.
// The block scale 2^(s + const) is applied as the product of two normal floats, exact for every byte 0..255:
// factor exponent fields (s >> 1) + SC1BIAS and (s - (s >> 1)) + SC2BIAS.
#if DEC == 0
#define XSCALE 7.9228162514264337593543950336e28f      /* 2^96 */
#define SC1BIAS 78u
#define SC2BIAS 79u
#elif DEC == 1
#define XSCALE 1.0f
#define SC1BIAS 64u
#define SC2BIAS 62u                                     /* extra 1/2: the table holds doubled magnitudes */
#else                                                   /* DEC 2, and DEC 3 = no decode at all (benchmark only) */
#define XSCALE 1.0f
#define SC1BIAS 64u
#define SC2BIAS 63u
#endif
#if BUG == 2      // checker self-test: one saturating factor (infinite for large scale bytes: 0 * inf = NaN)
__device__ __forceinline__ float sc1(u32 s) { return __uint_as_float(min(s + SC1BIAS + SC2BIAS - 127u, 255u) << 23); }
__device__ __forceinline__ float sc2(u32 s) { return 1.0f; }
#else
__device__ __forceinline__ float sc1(u32 s) { return __uint_as_float(((s >> 1) + SC1BIAS) << 23); }
__device__ __forceinline__ float sc2(u32 s) { return __uint_as_float(((s - (s >> 1)) + SC2BIAS) << 23); }
#endif

// E2M1 nibble k of word w -> float (times 2^-126 for DEC 0, times 2 for DEC 1). Bit 3 = sign.
__device__ __forceinline__ float dec(u32 w, int k) {
#if BUG == 3      // checker self-test: nibble order inside a byte swapped
    k ^= 1;
#endif
#if DEC == 0
    const u32 v = w << (28 - 4 * k);
#if BUG == 1      // checker self-test: mantissa bit dropped (0.5 -> 0, 1.5 -> 1, 3 -> 2, 6 -> 4)
    return __uint_as_float((u32)((int)v >> 6) & 0x81800000u);
#else
    return __uint_as_float((u32)((int)v >> 6) & 0x81C00000u);
#endif
#else
    const u32 n = w >> (4 * k);
#if DEC == 1
    const float f = (float)((0xC8643210u >> ((n & 7u) << 2)) & 15u);
#else
    float f = __uint_as_float(((n & 7u) << 22) + 0x3F000000u);
#if BUG != 1      // checker self-test: codes 0 and 1 decoded as normals
    f = (n & 6u) ? f : fmaf(f, 2.0f, -1.0f);
#endif
#endif
    return __uint_as_float(__float_as_uint(f) | ((n & 8u) << 28));
#endif
}

// 8 columns: nibble k of the little-endian word is column c + k (byte j holds columns 2j (low) and 2j+1 (high))
#define WORD(w, c) { p0 = fmaf(dec(w, 0), xr[(c)    ], p0); p1 = fmaf(dec(w, 1), xr[(c) + 1], p1); \
                     p2 = fmaf(dec(w, 2), xr[(c) + 2], p2); p3 = fmaf(dec(w, 3), xr[(c) + 3], p3); \
                     p0 = fmaf(dec(w, 4), xr[(c) + 4], p0); p1 = fmaf(dec(w, 5), xr[(c) + 5], p1); \
                     p2 = fmaf(dec(w, 6), xr[(c) + 6], p2); p3 = fmaf(dec(w, 7), xr[(c) + 7], p3); }
__device__ __forceinline__ float dot32(const uint4 a, const float* xr) {
#if DEC == 3      // benchmark only: same loads, no decode, no dot product (read-bandwidth ceiling; the output is garbage)
    return (float)(a.x ^ a.y ^ a.z ^ a.w) + xr[0];
#endif
    float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
    WORD(a.x, 0) WORD(a.y, 8) WORD(a.z, 16) WORD(a.w, 24)
    return (p0 + p1) + (p2 + p3);
}

// Activation, stored pre-scaled by XSCALE for phase 2 (g < clamp^2, so the scaled value cannot overflow for any sane clamp).
__device__ __forceinline__ float act(float a, float clamp) {
    const float c = fmaxf(clamp * tanhf(a / clamp), 0.0f);      // NaN -> 0, like base.h's clamped_relu2
    return (c * c) * XSCALE;
}

// ---------------------------------------------------------------- phase 1: g[p][j] = act(W1[j,:] . r[b(p)])
__device__ __forceinline__ void p1_body(const PairList& pl, const float* __restrict__ r, float* __restrict__ g,
                                        const float clamp, const bool aligned, float* red) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int p = blockIdx.x / NBLK1, rg = blockIdx.x - p * NBLK1;
    int b = 0;
    for (int i = 1; i < MAXB; ++i) b += (p >= pl.start[i]) ? 1 : 0;
    const unsigned char* W = (const unsigned char*)pl.rec[p];
    const unsigned char* S = W + W1S_OFF;
    const bool active = tid < NB1;
    float xr[32];
    if (active) {
        const float* xp = r + (size_t)b * LATENT + 32 * tid;
        if (aligned) {
            for (int i = 0; i < 8; ++i) { const float4 v = ((const float4*)xp)[i]; xr[4 * i] = v.x; xr[4 * i + 1] = v.y; xr[4 * i + 2] = v.z; xr[4 * i + 3] = v.w; }
        } else {
            for (int i = 0; i < 32; ++i) xr[i] = xp[i];
        }
        for (int i = 0; i < 32; ++i) xr[i] *= XSCALE;
    } else {
        for (int i = 0; i < 32; ++i) xr[i] = 0.f;
    }
    const int r0 = rg * R1, rn = min(R1, HIDDEN - r0);
    for (int rl = 0; rl < rn; rl += RU1) {
        uint4 wa[RU1]; u32 ws[RU1];
        if (active) {
            for (int u = 0; u < RU1; ++u) {            // issue the loads of RU1 rows before consuming any of them
                const size_t row = (size_t)(r0 + min(rl + u, rn - 1));
                wa[u] = *(const uint4*)(W + row * (LATENT / 2) + 16 * tid);
                ws[u] = S[row * NB1 + tid];
            }
        }
        for (int u = 0; u < RU1; ++u) {
            float t = 0.f;
            if (active) t = dot32(wa[u], xr) * sc1(ws[u]) * sc2(ws[u]);
            for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
#if NW1 == 1
            if (lane == 0 && rl + u < rn) g[(size_t)p * HIDDEN + r0 + rl + u] = act(t, clamp);
#else
            if (lane == 0 && rl + u < rn) red[(rl + u) * NW1 + warp] = t;
#endif
        }
    }
#if NW1 > 1
    __syncthreads();
    for (int i = tid; i < rn; i += NW1 * 32) {       // R1 may exceed the number of threads
        float t = 0.f;
        for (int k = 0; k < NW1; ++k) t += red[i * NW1 + k];
        g[(size_t)p * HIDDEN + r0 + i] = act(t, clamp);
    }
#endif
}
extern "C" __global__ void ex_p1a(PLPARAM, const float* __restrict__ r, float* __restrict__ g, float clamp) {
    __shared__ float red[R1 * NW1];
    p1_body(PLREF, r, g, clamp, true, red);
}
extern "C" __global__ void ex_p1u(PLPARAM, const float* __restrict__ r, float* __restrict__ g, float clamp) {
    __shared__ float red[R1 * NW1];
    p1_body(PLREF, r, g, clamp, false, red);
}

// ---------------------------------------------------------------- phase 2: z[b][i] = sum_p w[p] * (W2_p[i,:] . g[p])
// One thread block = R2 output rows of one batch row, with PL2 "pair lanes" of NW2 warps each: lane q evaluates the
// pairs p0 + q, p0 + q + PL2, ... of that batch row (so the pairs of a row are read concurrently, not one after the
// other), every warp accumulates weight * row sum in its own column of `red`, and one final pass adds the columns.
extern "C" __global__ void ex_p2(PLPARAM, const float* __restrict__ g, float* __restrict__ z) {
    __shared__ float red[R2 * PL2 * NW2];
    const PairList& pl = PLREF;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int q = tid / (NW2 * 32), t = tid - q * (NW2 * 32);
    const int b = blockIdx.x / NBLK2, rg = blockIdx.x - b * NBLK2;
    const int p0 = pl.start[b], p1 = pl.start[b + 1];
    const bool active = t < NB2;
    const int r0 = rg * R2, rn = min(R2, LATENT - r0);
    if (lane == 0) for (int i = 0; i < R2; ++i) red[i * (PL2 * NW2) + warp] = 0.f;     // each warp owns its column of red
    for (int p = p0 + q; p < p1; p += PL2) {
        const unsigned char* W = (const unsigned char*)pl.rec[p] + W2_OFF;
        const unsigned char* S = (const unsigned char*)pl.rec[p] + W2S_OFF;
        const float wgt = pl.w[p];
        float xr[32];
        if (active) {
            const float4* xp = (const float4*)(g + (size_t)p * HIDDEN + 32 * t);
            for (int i = 0; i < 8; ++i) { const float4 v = xp[i]; xr[4 * i] = v.x; xr[4 * i + 1] = v.y; xr[4 * i + 2] = v.z; xr[4 * i + 3] = v.w; }
        } else {
            for (int i = 0; i < 32; ++i) xr[i] = 0.f;
        }
        for (int rl = 0; rl < rn; rl += RU2) {
            uint4 wa[RU2]; u32 ws[RU2];
            if (active) {
                for (int u = 0; u < RU2; ++u) {
                    const size_t row = (size_t)(r0 + min(rl + u, rn - 1));
                    wa[u] = *(const uint4*)(W + row * (HIDDEN / 2) + 16 * t);
                    ws[u] = S[row * NB2 + t];
                }
            }
            for (int u = 0; u < RU2; ++u) {
                float v = 0.f;
                if (active) v = dot32(wa[u], xr) * sc1(ws[u]) * sc2(ws[u]);
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (lane == 0 && rl + u < rn) red[(rl + u) * (PL2 * NW2) + warp] += wgt * v;
            }
        }
    }
    __syncthreads();
    for (int i = tid; i < rn; i += PL2 * NW2 * 32) {       // R2 may exceed the number of threads
        float v = 0.f;
        for (int k = 0; k < PL2 * NW2; ++k) v += red[i * (PL2 * NW2) + k];
        z[(size_t)b * LATENT + r0 + i] = v;
    }
}
)KS";

// --------------------------------------------------------------------------------------------- canonical kernels
// experts_run_y: Y[row[p]][o] = W2_p act(W1_p r) in the canonical arithmetic of src/cpu/canon.h (see there for every
// rounding step; the CPU kernel computes the same bits). B = 1. Explicit __fmul_rn / __fadd_rn / __fmaf_rn everywhere:
// NVRTC contracts a * b + c into an fma by default, which canon.h forbids.
//   phase 1  grid = pairs x ceil(hidden / R1), one warp: lane t < NB1 owns input block t, quantises it once (canon.h
//            step 1: power-of-two step, 3 signed base-256 digits packed for dp4a), then per row: the 32 nibbles -> signed
//            bytes 2w (two byte permutes + a select), 24 dp4a, f, a = f * hs; the per-row sum over the blocks is the
//            SEQUENTIAL fma chain of canon.h step 2, done by one lane per row from shared memory; act = canon.h step 3.
//   phase 2  grid = pairs x ceil(latent / R2), NW2 warps: thread t owns hidden block t (32 activations); per output row
//            lo = sequential sum of T(code) * h over the 32 columns (products rounded), lanes 2u / 2u+1 form task u:
//            P = fma(lo, S, ...) for the active blocks, the task partials go to shared memory and one thread per row adds
//            them in task order (canon.h step 4). A block whose 32 activations are all 0 skips its W2 reads.
static const char* EXPERTY_KSRC = R"KS(
typedef unsigned int u32;
typedef unsigned long long u64;
#define FULL 0xffffffffu
#define QMAX 8355711
struct PairListY {
    u64 rec[MAXP];
    int row[MAXP];
    int total;
};
__device__ __forceinline__ float scale_f(u32 s) { const u32 v = s << 23; return __uint_as_float(v > 0x00400000u ? v : 0x00400000u); }
// the 4 nibbles in the low half of the bytes of n -> 4 signed bytes 2 * value
__device__ __forceinline__ u32 w2bytes(u32 n) {
    const u32 x = n & 0x07070707u;
    const u32 y = x | (x >> 4);
    const u32 sel = (y & 0xFFu) | ((y >> 8) & 0xFF00u);
    const u32 pos = __byte_perm(0x03020100u, 0x0C080604u, sel);
    const u32 neg = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, sel);
    const u32 m = ((n >> 3) & 0x01010101u) * 0xFFu;
    return (pos & ~m) | (neg & m);
}
// exact E2M1 value of nibble k of w
__device__ __forceinline__ float dec_exact(u32 w, int k) {
    const u32 n = (w >> (4 * k)) & 15u;
    float f = __uint_as_float(((n & 7u) << 22) + 0x3F000000u);
    f = (n & 6u) ? f : __fmaf_rn(f, 2.0f, -1.0f);
    return __uint_as_float(__float_as_uint(f) | ((n & 8u) << 28));
}
// 2^e as an fp32 (exact: normal, subnormal, or 0 below 2^-149), = ldexpf(1, e) for every int e <= 127
__device__ __forceinline__ float pow2f(int e) {
    return e >= -126 ? __int_as_float((e + 127) << 23) : (e >= -149 ? __int_as_float(1 << (e + 149)) : 0.0f);
}
// x * 2^k for |x| * 2^k <= 2^23 (the quantisation step of canon.h): = ldexpf(x, k) bit for bit; k <= 171
__device__ __forceinline__ float scale2(float x, int k) {
    return k <= 127 ? __fmul_rn(x, pow2f(k)) : __fmul_rn(__fmul_rn(x, pow2f(k - 127)), pow2f(127));
}
__device__ __forceinline__ float act_c(float z, float tc, float clamp) {
    const float zz = z > 0.0f ? z : 0.0f;
    float a = __fmul_rn(zz, tc);
    a = a < 40.0f ? a : 40.0f;
    const float na = __fsub_rn(0.0f, a);
    const float n = rintf(__fmul_rn(na, 1.44269504088896341f));
    float r = __fmaf_rn(-n, 0.693145751953125f, na);
    r = __fmaf_rn(-n, 1.428606765330187e-06f, r);
    float q = 1.0f / 5040;
    q = __fmaf_rn(q, r, 1.0f / 720);
    q = __fmaf_rn(q, r, 1.0f / 120);
    q = __fmaf_rn(q, r, 1.0f / 24);
    q = __fmaf_rn(q, r, 1.0f / 6);
    q = __fmaf_rn(q, r, 0.5f);
    const float p = __fmaf_rn(__fmul_rn(r, r), q, r);
    const float s = pow2f((int)n);
    const float em1 = __fmaf_rn(s, p, __fsub_rn(s, 1.0f));
    const float t = __fdiv_rn(__fsub_rn(0.0f, em1), __fadd_rn(2.0f, em1));
    const float cc = __fmul_rn(t, clamp);
    return __fmul_rn(cc, cc);
}

extern "C" __global__ void __launch_bounds__(32) ey_p1(PairListY pl, const float* __restrict__ r, float* __restrict__ g, float tc, float clamp) {
    __shared__ float2 red[RU1][32];
    const int lane = threadIdx.x;
    const int p = blockIdx.x / NBLK1, rg = blockIdx.x - p * NBLK1;
    const unsigned char* W = (const unsigned char*)pl.rec[p];
    const unsigned char* S = W + W1S_OFF;
    const bool active = lane < NB1;
    int dE[3][4], dO[3][4];
    float hs = 0.0f;
    if (active) {
        float xr[32];
        for (int i = 0; i < 32; ++i) xr[i] = r[32 * lane + i];
        float m = 0.0f;
        for (int i = 0; i < 32; ++i) { const float a = fabsf(xr[i]); if (a > m) m = a; }
        int k = 0;
        if (m > 0.0f && m <= 3.4028234663852886e38f) {
            k = 22 - ilogbf(m);
            if (scale2(m, k) > (float)QMAX) k--;
        }
        int d[3][32];
        for (int i = 0; i < 32; ++i) {
            float v = rintf(scale2(xr[i], k));
            if (!(v > -(float)QMAX)) v = -(float)QMAX;
            if (v > (float)QMAX) v = (float)QMAX;
            int X = (int)v;
            for (int t = 0; t < 3; ++t) { const int dg = ((X + 128) & 255) - 128; d[t][i] = dg; X = (X - dg) >> 8; }
        }
        for (int t = 0; t < 3; ++t)
            for (int q = 0; q < 4; ++q) {
                dE[t][q] = (int)((u32)(d[t][8 * q] & 255) | ((u32)(d[t][8 * q + 2] & 255) << 8) | ((u32)(d[t][8 * q + 4] & 255) << 16) | ((u32)(d[t][8 * q + 6] & 255) << 24));
                dO[t][q] = (int)((u32)(d[t][8 * q + 1] & 255) | ((u32)(d[t][8 * q + 3] & 255) << 8) | ((u32)(d[t][8 * q + 5] & 255) << 16) | ((u32)(d[t][8 * q + 7] & 255) << 24));
            }
        hs = pow2f(-k - 1);
    } else {
        for (int t = 0; t < 3; ++t) for (int q = 0; q < 4; ++q) { dE[t][q] = 0; dO[t][q] = 0; }
    }
    const int r0 = rg * R1, rn = min(R1, HIDDEN - r0);
    for (int rl = 0; rl < rn; rl += RU1) {
        uint4 wa[RU1]; u32 ws[RU1];
        if (active) {
            for (int u = 0; u < RU1; ++u) {
                const size_t row = (size_t)(r0 + min(rl + u, rn - 1));
                wa[u] = *(const uint4*)(W + row * (LATENT / 2) + 16 * lane);
                ws[u] = S[row * NB1 + lane];
            }
        }
        for (int u = 0; u < RU1; ++u) {
            float a = 0.0f, s = 0.0f;
            if (active) {
                const u32 wq[4] = {wa[u].x, wa[u].y, wa[u].z, wa[u].w};
                int D0 = 0, D1 = 0, D2 = 0;
                for (int q = 0; q < 4; ++q) {
                    const int e = (int)w2bytes(wq[q] & 0x0F0F0F0Fu), o = (int)w2bytes((wq[q] >> 4) & 0x0F0F0F0Fu);
                    D0 = __dp4a(e, dE[0][q], D0); D0 = __dp4a(o, dO[0][q], D0);
                    D1 = __dp4a(e, dE[1][q], D1); D1 = __dp4a(o, dO[1][q], D1);
                    D2 = __dp4a(e, dE[2][q], D2); D2 = __dp4a(o, dO[2][q], D2);
                }
                const float f = __fmaf_rn(__int2float_rn(D2), 65536.0f, __int2float_rn(256 * D1 + D0));
                a = __fmul_rn(f, hs);
                s = scale_f(ws[u]);
            }
            red[u][lane] = make_float2(a, s);
        }
        __syncwarp();
        if (lane < RU1 && rl + lane < rn) {
            float z = 0.0f;
            for (int b = 0; b < NB1; ++b) { const float2 v = red[lane][b]; z = __fmaf_rn(v.x, v.y, z); }
            g[(size_t)p * HIDDEN + r0 + rl + lane] = act_c(z, tc, clamp);
        }
        __syncwarp();
    }
}

extern "C" __global__ void __launch_bounds__(NW2 * 32) ey_p2(PairListY pl, const float* __restrict__ g, float* __restrict__ Y) {
    __shared__ float red[R2][NT2];
    const int tid = threadIdx.x, lane = tid & 31;
    const int p = blockIdx.x / NBLK2, rg = blockIdx.x - p * NBLK2;
    const unsigned char* W = (const unsigned char*)pl.rec[p] + W2_OFF;
    const unsigned char* S = (const unsigned char*)pl.rec[p] + W2S_OFF;
    const bool inb = tid < NB2;
    float hr[32];
    bool act = false;
    if (inb) {
        const float4* hp = (const float4*)(g + (size_t)p * HIDDEN + 32 * tid);
        for (int i = 0; i < 8; ++i) { const float4 v = hp[i]; hr[4 * i] = v.x; hr[4 * i + 1] = v.y; hr[4 * i + 2] = v.z; hr[4 * i + 3] = v.w; }
        for (int i = 0; i < 32; ++i) act |= hr[i] != 0.0f;        // NaN counts as active
    } else {
        for (int i = 0; i < 32; ++i) hr[i] = 0.0f;
    }
    const bool live = inb && act;
    const int r0 = rg * R2, rn = min(R2, LATENT - r0);
    for (int rl = 0; rl < rn; rl += RU2) {
        uint4 wa[RU2]; u32 ws[RU2];
        if (live) {
            for (int u = 0; u < RU2; ++u) {
                const size_t row = (size_t)(r0 + min(rl + u, rn - 1));
                wa[u] = *(const uint4*)(W + row * (HIDDEN / 2) + 16 * tid);
                ws[u] = S[row * NB2 + tid];
            }
        }
        for (int u = 0; u < RU2; ++u) {
            float lo = 0.0f, sl = 0.0f;
            if (live) {
                const u32 wq[4] = {wa[u].x, wa[u].y, wa[u].z, wa[u].w};
                for (int q = 0; q < 4; ++q)
                    for (int k = 0; k < 8; ++k) lo = __fadd_rn(lo, __fmul_rn(dec_exact(wq[q], k), hr[8 * q + k]));
                sl = scale_f(ws[u]);
            }
            const float lo_o = __shfl_down_sync(FULL, lo, 1);
            const float sl_o = __shfl_down_sync(FULL, sl, 1);
            const int live_o = __shfl_down_sync(FULL, live ? 1 : 0, 1);
            if ((lane & 1) == 0 && inb && rl + u < rn) {
                float P = 0.0f;
                if (live) P = __fmaf_rn(lo, sl, P);
                if (live_o && tid + 1 < NB2) P = __fmaf_rn(lo_o, sl_o, P);
                red[rl + u][tid >> 1] = P;
            }
        }
    }
    __syncthreads();
    for (int i = tid; i < rn; i += NW2 * 32) {
        float y = 0.0f;
        for (int v = 0; v < NT2; ++v) y = __fadd_rn(y, red[i][v]);
        Y[(size_t)pl.row[p] * LATENT + r0 + i] = y;
    }
}

struct PairListYG {
    u64 rec[MAXP];
    unsigned short g_off[MAXP];
    unsigned short row[MAXP][4];
    unsigned char m[MAXP];
    unsigned char tok[MAXP][4];
};

template <int MAXM>
__device__ __forceinline__ void ey_p1_grp_impl(PairListYG pl, const float* __restrict__ r, int r_stride,
                                               float* __restrict__ g, float tc, float clamp) {
    __shared__ float2 red[MAXM][RU1][32];
    const int lane = threadIdx.x;
    const int p = blockIdx.x / NBLK1, rg = blockIdx.x - p * NBLK1;
    const int m = (int)pl.m[p];
    const int goff = (int)pl.g_off[p];
    const unsigned char* W = (const unsigned char*)pl.rec[p];
    const unsigned char* S = W + W1S_OFF;
    const bool active = lane < NB1;
    int dE[MAXM][3][4], dO[MAXM][3][4];
    float hs[MAXM];
    for (int j = 0; j < m; ++j) {
        if (active) {
            const float* rj = r + (size_t)pl.tok[p][j] * (size_t)r_stride + 32 * lane;
            float xr[32];
            for (int i = 0; i < 32; ++i) xr[i] = rj[i];
            float mx = 0.0f;
            for (int i = 0; i < 32; ++i) { const float a = fabsf(xr[i]); if (a > mx) mx = a; }
            int k = 0;
            if (mx > 0.0f && mx <= 3.4028234663852886e38f) {
                k = 22 - ilogbf(mx);
                if (scale2(mx, k) > (float)QMAX) k--;
            }
            int d[3][32];
            for (int i = 0; i < 32; ++i) {
                float v = rintf(scale2(xr[i], k));
                if (!(v > -(float)QMAX)) v = -(float)QMAX;
                if (v > (float)QMAX) v = (float)QMAX;
                int X = (int)v;
                for (int t = 0; t < 3; ++t) { const int dg = ((X + 128) & 255) - 128; d[t][i] = dg; X = (X - dg) >> 8; }
            }
            for (int t = 0; t < 3; ++t)
                for (int q = 0; q < 4; ++q) {
                    dE[j][t][q] = (int)((u32)(d[t][8 * q] & 255) | ((u32)(d[t][8 * q + 2] & 255) << 8) | ((u32)(d[t][8 * q + 4] & 255) << 16) | ((u32)(d[t][8 * q + 6] & 255) << 24));
                    dO[j][t][q] = (int)((u32)(d[t][8 * q + 1] & 255) | ((u32)(d[t][8 * q + 3] & 255) << 8) | ((u32)(d[t][8 * q + 5] & 255) << 16) | ((u32)(d[t][8 * q + 7] & 255) << 24));
                }
            hs[j] = pow2f(-k - 1);
        } else {
            for (int t = 0; t < 3; ++t) for (int q = 0; q < 4; ++q) { dE[j][t][q] = 0; dO[j][t][q] = 0; }
            hs[j] = 0.0f;
        }
    }
    const int r0 = rg * R1, rn = min(R1, HIDDEN - r0);
    for (int rl = 0; rl < rn; rl += RU1) {
        uint4 wa[RU1]; u32 ws[RU1];
        if (active) {
            for (int u = 0; u < RU1; ++u) {
                const size_t row = (size_t)(r0 + min(rl + u, rn - 1));
                wa[u] = *(const uint4*)(W + row * (LATENT / 2) + 16 * lane);
                ws[u] = S[row * NB1 + lane];
            }
        }
        for (int u = 0; u < RU1; ++u) {
            const float s = active ? scale_f(ws[u]) : 0.0f;
            int eq[4], oq[4];
            if (active) {
                const u32 wq[4] = {wa[u].x, wa[u].y, wa[u].z, wa[u].w};
                for (int q = 0; q < 4; ++q) {
                    eq[q] = (int)w2bytes(wq[q] & 0x0F0F0F0Fu);
                    oq[q] = (int)w2bytes((wq[q] >> 4) & 0x0F0F0F0Fu);
                }
            }
            for (int j = 0; j < m; ++j) {
                float a = 0.0f;
                if (active) {
                    int D0 = 0, D1 = 0, D2 = 0;
                    for (int q = 0; q < 4; ++q) {
                        D0 = __dp4a(eq[q], dE[j][0][q], D0); D0 = __dp4a(oq[q], dO[j][0][q], D0);
                        D1 = __dp4a(eq[q], dE[j][1][q], D1); D1 = __dp4a(oq[q], dO[j][1][q], D1);
                        D2 = __dp4a(eq[q], dE[j][2][q], D2); D2 = __dp4a(oq[q], dO[j][2][q], D2);
                    }
                    const float f = __fmaf_rn(__int2float_rn(D2), 65536.0f, __int2float_rn(256 * D1 + D0));
                    a = __fmul_rn(f, hs[j]);
                }
                red[j][u][lane] = make_float2(a, s);
            }
        }
        __syncwarp();
        if (lane < RU1 && rl + lane < rn) {
            for (int j = 0; j < m; ++j) {
                float z = 0.0f;
                for (int b = 0; b < NB1; ++b) { const float2 v = red[j][lane][b]; z = __fmaf_rn(v.x, v.y, z); }
                g[(size_t)(goff + j) * HIDDEN + r0 + rl + lane] = act_c(z, tc, clamp);
            }
        }
        __syncwarp();
    }
}
extern "C" __global__ void __launch_bounds__(32) ey_p1_grp2(PairListYG pl, const float* __restrict__ r, int r_stride,
                                                            float* __restrict__ g, float tc, float clamp) {
    ey_p1_grp_impl<2>(pl, r, r_stride, g, tc, clamp);
}
extern "C" __global__ void __launch_bounds__(32) ey_p1_grp4(PairListYG pl, const float* __restrict__ r, int r_stride,
                                                            float* __restrict__ g, float tc, float clamp) {
    ey_p1_grp_impl<4>(pl, r, r_stride, g, tc, clamp);
}

template <int MAXM>
__device__ __forceinline__ void ey_p2_grp_impl(PairListYG pl, const float* __restrict__ g, float* __restrict__ Y) {
    __shared__ float red[MAXM][R2][NT2];
    const int tid = threadIdx.x, lane = tid & 31;
    const int p = blockIdx.x / NBLK2, rg = blockIdx.x - p * NBLK2;
    const int m = (int)pl.m[p];
    const int goff = (int)pl.g_off[p];
    const unsigned char* W = (const unsigned char*)pl.rec[p] + W2_OFF;
    const unsigned char* S = (const unsigned char*)pl.rec[p] + W2S_OFF;
    const bool inb = tid < NB2;
    float hr[MAXM][32];
    unsigned act_mask = 0u;
    if (inb) {
        for (int j = 0; j < m; ++j) {
            const float4* hp = (const float4*)(g + (size_t)(goff + j) * HIDDEN + 32 * tid);
            bool aj = false;
            for (int i = 0; i < 8; ++i) {
                const float4 v = hp[i];
                hr[j][4 * i] = v.x; hr[j][4 * i + 1] = v.y; hr[j][4 * i + 2] = v.z; hr[j][4 * i + 3] = v.w;
                aj |= (v.x != 0.0f) | (v.y != 0.0f) | (v.z != 0.0f) | (v.w != 0.0f);
            }
            if (aj) act_mask |= (1u << j);
        }
    }
    const bool live = inb && (act_mask != 0u);
    const int r0 = rg * R2, rn = min(R2, LATENT - r0);
    for (int rl = 0; rl < rn; rl += RU2) {
        uint4 wa[RU2]; u32 ws[RU2];
        if (live) {
            for (int u = 0; u < RU2; ++u) {
                const size_t row = (size_t)(r0 + min(rl + u, rn - 1));
                wa[u] = *(const uint4*)(W + row * (HIDDEN / 2) + 16 * tid);
                ws[u] = S[row * NB2 + tid];
            }
        }
        for (int u = 0; u < RU2; ++u) {
            const float sl = live ? scale_f(ws[u]) : 0.0f;
            for (int j = 0; j < m; ++j) {
                const bool lj = inb && ((act_mask >> j) & 1u);
                float lo = 0.0f;
                if (lj) {
                    const u32 wq[4] = {wa[u].x, wa[u].y, wa[u].z, wa[u].w};
                    for (int q = 0; q < 4; ++q)
                        for (int k = 0; k < 8; ++k) lo = __fadd_rn(lo, __fmul_rn(dec_exact(wq[q], k), hr[j][8 * q + k]));
                }
                const float lo_o = __shfl_down_sync(FULL, lo, 1);
                const float sl_o = __shfl_down_sync(FULL, sl, 1);
                const int live_o = __shfl_down_sync(FULL, lj ? 1 : 0, 1);
                if ((lane & 1) == 0 && inb && rl + u < rn) {
                    float P = 0.0f;
                    if (lj) P = __fmaf_rn(lo, sl, P);
                    if (live_o && tid + 1 < NB2) P = __fmaf_rn(lo_o, sl_o, P);
                    red[j][rl + u][tid >> 1] = P;
                }
            }
        }
    }
    __syncthreads();
    for (int i = tid; i < rn; i += NW2 * 32) {
        for (int j = 0; j < m; ++j) {
            float y = 0.0f;
            for (int v = 0; v < NT2; ++v) y = __fadd_rn(y, red[j][i][v]);
            Y[(size_t)pl.row[p][j] * LATENT + r0 + i] = y;
        }
    }
}
extern "C" __global__ void __launch_bounds__(NW2 * 32) ey_p2_grp2(PairListYG pl, const float* __restrict__ g, float* __restrict__ Y) {
    ey_p2_grp_impl<2>(pl, g, Y);
}
extern "C" __global__ void __launch_bounds__(NW2 * 32) ey_p2_grp4(PairListYG pl, const float* __restrict__ g, float* __restrict__ Y) {
    ey_p2_grp_impl<4>(pl, g, Y);
}
)KS";

// --------------------------------------------------------------------------------------------- host side
struct ExpertSlab {
    int latent = 0, hidden = 0, top_k = 0, n_slots = 0;
    size_t rec_bytes = 0, stride = 0;
    int slots_per_chunk = 0;
    std::vector<dptr> chunks;
    std::vector<size_t> chunk_bytes;  // size of each chunk's allocation
    std::vector<u8> filled;
    int maxp = 0;                 // capacity of the pair list (even, >= EXPERT_MAX_B * top_k)
    size_t pl_bytes = 0;          // sizeof(PairList) in the kernel
    bool byval = true;
    dptr g = 0;                   // scratch: [maxp][hidden] activated hidden vectors
    dptr pl_dev = 0;              // device copy of the pair list (upload path only)
    std::vector<u64> plbuf;       // host image of PairList (u64 storage keeps it 8-byte aligned)
    Fn p1a = nullptr, p1u = nullptr, p2 = nullptr;
    u32 nblk1 = 0, nblk2 = 0, t1 = 0, t2 = 0;
    ExpertTune tune;
    // canonical kernels, compiled on first use
    Fn y1 = nullptr, y2 = nullptr, yg1_m2 = nullptr, yg2_m2 = nullptr, yg1_m4 = nullptr, yg2_m4 = nullptr;
    u32 ynblk1 = 0, ynblk2 = 0, yt2 = 0;
    size_t ypl_bytes = 0, ygpl_bytes = 0;
    std::vector<u64> yplbuf, ygplbuf;
    // slab_grow: chunk c holds slots [chunk_first[c], chunk_first[c] + chunk_n[c]); a chunk may be shorter than
    // slots_per_chunk (the last one at creation), so slot addresses come from a per-slot table
    std::vector<int> chunk_first, chunk_n;
    std::vector<dptr> slot_addr;
};

static const size_t SLAB_CHUNK_BYTES = (size_t)1 << 30;
static const size_t PL_BYVAL_MAX_BYTES = 2048;     // kernel arguments are limited to 4 KB in total

size_t expert_record_bytes(int latent, int hidden) {
    return (size_t)latent * hidden / 16 * 17;
}

static int pow2floor(int v) { int p = 1; while (p * 2 <= v) p *= 2; return p; }

ExpertSlab* slab_create_dims(int latent, int hidden, int top_k, int n_slots, const ExpertTune* tune, int chunk_slots) {
    NC_CHECK(is_init(), "gpu::init() must be called before slab_create");
    if (latent < 32 || latent % 32 || latent > 32768) die("slab_create: latent = %d must be a multiple of 32 in [32, 32768]", latent);
    if (hidden < 32 || hidden % 32 || hidden > 32768) die("slab_create: hidden = %d must be a multiple of 32 in [32, 32768]", hidden);
    if (top_k < 1 || top_k > 4096) die("slab_create: top_k = %d out of range", top_k);
    if (n_slots < 1) die("slab_create: n_slots = %d", n_slots);
    ExpertSlab* s = new ExpertSlab;
    s->latent = latent; s->hidden = hidden; s->top_k = top_k; s->n_slots = n_slots;
    s->rec_bytes = expert_record_bytes(latent, hidden);
    s->stride = (s->rec_bytes + 255) & ~(size_t)255;
    s->slots_per_chunk = chunk_slots > 0 ? chunk_slots : (int)std::max<size_t>(1, SLAB_CHUNK_BYTES / s->stride);
    for (int first = 0; first < n_slots; first += s->slots_per_chunk) {
        const int cnt = std::min(s->slots_per_chunk, n_slots - first);
        const dptr c = alloc((size_t)cnt * s->stride);
        if (c & 15) die("slab_create: device allocation is not 16-byte aligned");
        s->chunks.push_back(c);
        s->chunk_bytes.push_back((size_t)cnt * s->stride);
        s->chunk_first.push_back(first);
        s->chunk_n.push_back(cnt);
        for (int i = 0; i < cnt; i++) s->slot_addr.push_back(c + (size_t)i * s->stride);
    }
    s->filled.assign(n_slots, 0);

    s->maxp = (EXPERT_MAX_B * top_k + 1) & ~1;
    s->pl_bytes = (size_t)s->maxp * 12 + (EXPERT_MAX_B + 2) * 4;
    NC_ASSERT(s->pl_bytes % 8 == 0);
    s->plbuf.assign(s->pl_bytes / 8, 0);
    s->g = alloc((size_t)s->maxp * hidden * sizeof(f32));

    // ---- geometry. nb = 32-column blocks per row = active threads; a thread block spans whole rows.
    const int nb1 = latent / 32, nb2 = hidden / 32;
    const int nw1 = (nb1 + 31) / 32, nw2 = (nb2 + 31) / 32;
    ExpertTune t = tune ? *tune : ExpertTune();
    // Defaults measured on the RTX 5070 Ti with a cold 2 GB slab of Nano experts (tests/t_gexpert.cpp --sweep1 /
    // --sweep2): phase 1 is flat for R1 = 4..16 with 4 rows of loads in flight; phase 2 wants small blocks (each block
    // reloads its 32 inputs per thread for every pair) and all 4 rows in flight; more pair lanes do not help.
    if (t.r1 <= 0) t.r1 = 8;
    if (t.ru1 <= 0) t.ru1 = 4;
    if (t.r2 <= 0) t.r2 = 4;
    if (t.ru2 <= 0) t.ru2 = 4;
    t.r1 = std::min(pow2floor(t.r1), pow2floor(hidden));
    t.r2 = std::min(pow2floor(t.r2), pow2floor(latent));
    t.ru1 = std::min(pow2floor(t.ru1), t.r1);
    t.ru2 = std::min(pow2floor(t.ru2), t.r2);
    if (t.ru1 > 8 || t.ru2 > 8) die("slab_create: ru1/ru2 must be <= 8");
    if (t.pl2 <= 0) t.pl2 = 1;
    t.pl2 = std::max(1, std::min({t.pl2, top_k, std::max(1, 512 / (nw2 * 32))}));
    // A thread needs about 48 + 6 * RU registers and an SM has 65536: wide rows (many threads per block) get less unrolling.
    auto ru_cap = [](int ru, int threads) { while (ru > 1 && threads * (48 + 6 * ru) > 60000) ru >>= 1; return ru; };
    t.ru1 = ru_cap(t.ru1, nw1 * 32);
    t.ru2 = ru_cap(t.ru2, nw2 * 32 * t.pl2);
    if (t.dec < 0 || t.dec > 3) die("slab_create: dec = %d", t.dec);
    if (t.phases < 1 || t.phases > 3) die("slab_create: phases = %d", t.phases);
    if (t.pairs_by_value < 0) t.pairs_by_value = s->pl_bytes <= PL_BYVAL_MAX_BYTES ? 1 : 0;
    if (t.pairs_by_value && s->pl_bytes > 3584) die("slab_create: pair list of %zu bytes is too large for a kernel argument", s->pl_bytes);
    s->byval = t.pairs_by_value != 0;
    s->tune = t;
    s->nblk1 = (u32)((hidden + t.r1 - 1) / t.r1);
    s->nblk2 = (u32)((latent + t.r2 - 1) / t.r2);
    s->t1 = (u32)nw1 * 32; s->t2 = (u32)(nw2 * 32 * t.pl2);
    if (!s->byval) s->pl_dev = alloc(s->pl_bytes);

    const size_t w1s_off = (size_t)hidden * (latent / 2);
    const size_t w2_off = w1s_off + (size_t)hidden * nb1;
    const size_t w2s_off = w2_off + (size_t)latent * (hidden / 2);
    NC_ASSERT(w2s_off + (size_t)latent * nb2 == s->rec_bytes);
    std::vector<std::string> defs = {
        strf("LATENT=%d", latent), strf("HIDDEN=%d", hidden), strf("NB1=%d", nb1), strf("NB2=%d", nb2),
        strf("NW1=%d", nw1), strf("NW2=%d", nw2), strf("R1=%d", t.r1), strf("RU1=%d", t.ru1), strf("R2=%d", t.r2),
        strf("RU2=%d", t.ru2), strf("PL2=%d", t.pl2), strf("NBLK1=%u", s->nblk1), strf("NBLK2=%u", s->nblk2), strf("MAXP=%d", s->maxp),
        strf("MAXB=%d", EXPERT_MAX_B), strf("W1S_OFF=%zuull", w1s_off), strf("W2_OFF=%zuull", w2_off),
        strf("W2S_OFF=%zuull", w2s_off), strf("PL_BYVAL=%d", s->byval ? 1 : 0), strf("DEC=%d", t.dec), strf("BUG=%d", t.bug)};
    Module* m = compile("expert", EXPERT_KSRC, defs);
    s->p1a = function(m, "ex_p1a");
    s->p1u = function(m, "ex_p1u");
    s->p2 = function(m, "ex_p2");
    return s;
}

void slab_free(ExpertSlab* s) {
    if (!s) return;
    sync();         // experts_run only queues: kernels that still read the records / the scratch must finish before the memory goes
    for (dptr c : s->chunks) release(c);
    release(s->g);
    release(s->pl_dev);
    delete s;       // the compiled module stays loaded for the life of the context (cuda.h has no unload)
}

int slab_slots(const ExpertSlab* s) { return s->n_slots; }
int slab_chunk_slots(const ExpertSlab* s) { return s->slots_per_chunk; }
size_t slab_bytes(const ExpertSlab* s) {
    size_t n = 0;
    for (size_t b : s->chunk_bytes) n += b;
    return n;
}

int slab_shrink_target(const ExpertSlab* s, size_t bytes) {
    if (bytes == 0) return s->n_slots;
    size_t got = 0;
    for (size_t c = s->chunks.size(); c-- > 0;) {       // release from the tail until `bytes` are covered
        got += s->chunk_bytes[c];
        if (got >= bytes) return s->chunk_first[c];
    }
    return 0;
}

size_t slab_shrink(ExpertSlab* s, int keep) {
    if (keep < 0) die("slab_shrink: keep = %d", keep);
    if (keep >= s->n_slots) return 0;
    size_t first = s->chunks.size();
    for (size_t c = 0; c < s->chunks.size(); c++) if (s->chunk_first[c] == keep) first = c;
    if (first == s->chunks.size()) die("slab_shrink: keep = %d is not a chunk boundary (chunks of %d slots)", keep, s->slots_per_chunk);
    sync();         // kernels queued earlier may still read the records that are released
    size_t freed = 0;
    while (s->chunks.size() > first) {
        release(s->chunks.back());
        freed += s->chunk_bytes.back();
        s->chunks.pop_back();
        s->chunk_bytes.pop_back();
        s->chunk_first.pop_back();
        s->chunk_n.pop_back();
    }
    s->n_slots = keep;
    s->filled.resize((size_t)keep);
    s->slot_addr.resize((size_t)keep);
    return freed;
}

int slab_grow(ExpertSlab* s, int n_slots, size_t min_free) {
    int added = 0;
    while (s->n_slots < n_slots) {
        const int cnt = std::min(s->slots_per_chunk, n_slots - s->n_slots);
        const size_t bytes = (size_t)cnt * s->stride;
        if (mem_free() < bytes + min_free) break;
        const dptr c = alloc(bytes);
        if (c & 15) die("slab_grow: device allocation is not 16-byte aligned");
        s->chunks.push_back(c);
        s->chunk_bytes.push_back(bytes);
        s->chunk_first.push_back(s->n_slots);
        s->chunk_n.push_back(cnt);
        for (int i = 0; i < cnt; i++) s->slot_addr.push_back(c + (size_t)i * s->stride);
        s->n_slots += cnt;
        s->filled.resize((size_t)s->n_slots, 0);
        added += cnt;
    }
    return added;
}
int slab_top_k(const ExpertSlab* s) { return s->top_k; }
size_t slab_record_bytes(const ExpertSlab* s) { return s->rec_bytes; }
const ExpertTune& slab_tune(const ExpertSlab* s) { return s->tune; }
bool slab_filled(const ExpertSlab* s, int slot) {
    if (slot < 0 || slot >= s->n_slots) die("slab_filled: slot %d out of range [0, %d)", slot, s->n_slots);
    return s->filled[slot] != 0;
}
dptr slab_slot_ptr(const ExpertSlab* s, int slot) {
    if (slot < 0 || slot >= s->n_slots) die("expert slab: slot %d out of range [0, %d)", slot, s->n_slots);
    return s->slot_addr[(size_t)slot];
}

void slab_upload(ExpertSlab* s, int slot, const u8* canonical_record) {
    if (!canonical_record) die("slab_upload: null record");
    upload(slab_slot_ptr(s, slot), canonical_record, s->rec_bytes);
    s->filled[slot] = 1;
}
void slab_upload_async(ExpertSlab* s, int slot, const u8* pinned_canonical_record) {
    if (!pinned_canonical_record) die("slab_upload_async: null record");
    upload_async(slab_slot_ptr(s, slot), pinned_canonical_record, s->rec_bytes);
    s->filled[slot] = 1;
}
void slab_download_async(ExpertSlab* s, int slot, u8* pinned_dst) {
    if (!pinned_dst) die("slab_download_async: null destination");
    const dptr p = slab_slot_ptr(s, slot);              // range check first
    if (!s->filled[slot]) die("slab_download_async: slot %d was never uploaded", slot);
    download_async(pinned_dst, p, s->rec_bytes);
}

void experts_run(ExpertSlab* s, dptr r, dptr z, int B, const int* n, const int* slots, const f32* weights, f32 clamp) {
    if (B < 1 || B > EXPERT_MAX_B) die("experts_run: B = %d out of range [1, %d]", B, EXPERT_MAX_B);
    if (!r || !z || (r & 3) || (z & 3)) die("experts_run: r / z must be non-null 4-byte aligned device pointers");
    if (!(clamp > 0.0f) || !(clamp <= 1024.0f)) die("experts_run: clamp = %g must be in (0, 1024]", (double)clamp);
    if (!n) die("experts_run: null n");
    // PairList image: u64 rec[maxp] ; f32 w[maxp] ; i32 start[EXPERT_MAX_B + 1] ; i32 total
    u64* rec = s->plbuf.data();
    f32* w = (f32*)(rec + s->maxp);
    i32* start = (i32*)(w + s->maxp);
    int total = 0;
    for (int b = 0; b < B; b++) {
        if (n[b] < 0 || n[b] > s->top_k) die("experts_run: n[%d] = %d out of range [0, %d]", b, n[b], s->top_k);
        if (n[b] > 0 && (!slots || !weights)) die("experts_run: null slots / weights");
        start[b] = total;
        for (int k = 0; k < n[b]; k++) {
            const int slot = slots[(size_t)b * s->top_k + k];
            if (slot < 0 || slot >= s->n_slots) die("experts_run: row %d pair %d: slot %d out of range [0, %d)", b, k, slot, s->n_slots);
            if (!s->filled[slot]) die("experts_run: row %d pair %d: slot %d was never uploaded", b, k, slot);
            rec[total] = slab_slot_ptr(s, slot);
            w[total] = weights[(size_t)b * s->top_k + k];
            total++;
        }
    }
    for (int b = B; b <= EXPERT_MAX_B; b++) start[b] = total;
    start[EXPERT_MAX_B + 1] = total;
    for (int p = total; p < s->maxp; p++) { rec[p] = 0; w[p] = 0.0f; }

    void* plarg = rec;                 // by value: the argument IS the struct image
    if (!s->byval) {
        upload(s->pl_dev, rec, s->pl_bytes);       // synchronous: also waits for the kernels still reading the old list
        plarg = &s->pl_dev;
    }
    if (total > 0 && (s->tune.phases & 1)) {
        void* a1[] = {plarg, &r, &s->g, &clamp};
        launch((r & 15) ? s->p1u : s->p1a, (u32)total * s->nblk1, 1, 1, s->t1, 1, 1, 0, a1);
    }
    if (!(s->tune.phases & 2)) return;
    void* a2[] = {plarg, &s->g, &z};
    launch(s->p2, (u32)B * s->nblk2, 1, 1, s->t2, 1, 1, 0, a2);
}

// ---- canonical per-expert outputs
static const int YR1 = 32, YRU1 = 4, YR2 = 4, YRU2 = 4;
static void y_init(ExpertSlab* s) {
    if (s->y1) return;
    if (s->latent > 1024) die("experts_run_y: latent = %d > 1024 is not supported (one warp per row in phase 1)", s->latent);
    const int nb1 = s->latent / 32, nb2 = s->hidden / 32;
    const int nw2 = (nb2 + 31) / 32, nt2 = (nb2 + 1) / 2;
    s->ynblk1 = (u32)((s->hidden + YR1 - 1) / YR1);
    s->ynblk2 = (u32)((s->latent + YR2 - 1) / YR2);
    s->yt2 = (u32)nw2 * 32;
    s->ypl_bytes = ((size_t)s->maxp * 12 + 4 + 7) & ~(size_t)7;
    // the pair list is always passed by value here (experts_run falls back to an upload beyond the limit)
    if (s->ypl_bytes > PL_BYVAL_MAX_BYTES)
        die("experts_run_y: top_k = %d needs a pair list of %zu bytes, more than a kernel argument may hold (%zu)", s->top_k, s->ypl_bytes, PL_BYVAL_MAX_BYTES);
    s->yplbuf.assign(s->ypl_bytes / 8, 0);
    const size_t w1s_off = (size_t)s->hidden * (s->latent / 2);
    const size_t w2_off = w1s_off + (size_t)s->hidden * nb1;
    const size_t w2s_off = w2_off + (size_t)s->latent * (s->hidden / 2);
    std::vector<std::string> defs = {
        strf("LATENT=%d", s->latent), strf("HIDDEN=%d", s->hidden), strf("NB1=%d", nb1), strf("NB2=%d", nb2), strf("NW2=%d", nw2),
        strf("NT2=%d", nt2), strf("R1=%d", YR1), strf("RU1=%d", YRU1), strf("R2=%d", YR2), strf("RU2=%d", YRU2),
        strf("NBLK1=%u", s->ynblk1), strf("NBLK2=%u", s->ynblk2), strf("MAXP=%d", s->maxp), strf("W1S_OFF=%zuull", w1s_off),
        strf("W2_OFF=%zuull", w2_off), strf("W2S_OFF=%zuull", w2s_off)};
    Module* m = compile("experty", EXPERTY_KSRC, defs);
    s->y1 = function(m, "ey_p1");
    s->y2 = function(m, "ey_p2");
    s->yg1_m2 = function(m, "ey_p1_grp2");
    s->yg2_m2 = function(m, "ey_p2_grp2");
    s->yg1_m4 = function(m, "ey_p1_grp4");
    s->yg2_m4 = function(m, "ey_p2_grp4");
    // PairListYG: u64 rec[maxp], u16 g_off[maxp], u16 row[maxp][4], u8 m[maxp], u8 tok[maxp][4]
    s->ygpl_bytes = ((size_t)s->maxp * (8 + 2 + 8 + 1 + 4) + 7) & ~(size_t)7;
    s->ygplbuf.assign(s->ygpl_bytes / 8, 0);
}

void experts_run_y(ExpertSlab* s, dptr r, dptr Y, int n, const int* slots, const int* rows, f32 clamp) {
    if (!r || !Y || (r & 3) || (Y & 15)) die("experts_run_y: r must be a 4-byte aligned and Y a 16-byte aligned non-null device pointer");
    if (!(clamp > 0.0f) || !(clamp <= 1024.0f)) die("experts_run_y: clamp = %g must be in (0, 1024]", (double)clamp);
    if (n < 0 || n > s->maxp) die("experts_run_y: n = %d out of range [0, %d]", n, s->maxp);
    if (n == 0) return;
    if (!slots || !rows) die("experts_run_y: null slots / rows");
    y_init(s);
    u64* rec = s->yplbuf.data();
    i32* row = (i32*)(rec + s->maxp);
    for (int p = 0; p < n; p++) {
        const int slot = slots[p];
        if (slot < 0 || slot >= s->n_slots) die("experts_run_y: pair %d: slot %d out of range [0, %d)", p, slot, s->n_slots);
        if (!s->filled[slot]) die("experts_run_y: pair %d: slot %d was never uploaded", p, slot);
        if (rows[p] < 0) die("experts_run_y: pair %d: output row %d", p, rows[p]);
        rec[p] = slab_slot_ptr(s, slot);
        row[p] = rows[p];
    }
    for (int p = n; p < s->maxp; p++) { rec[p] = 0; row[p] = 0; }
    row[s->maxp] = n;                                        // total
    f32 tc = 2.0f / clamp;
    void* plarg = rec;
    void* a1[] = {plarg, &r, &s->g, &tc, &clamp};
    launch(s->y1, (u32)n * s->ynblk1, 1, 1, 32, 1, 1, 0, a1);
    void* a2[] = {plarg, &s->g, &Y};
    launch(s->y2, (u32)n * s->ynblk2, 1, 1, s->yt2, 1, 1, 0, a2);
}

void experts_run_y_batch(ExpertSlab* s, dptr r, int r_stride_floats, dptr Y, int n_groups, const ExpertYGroup* groups, f32 clamp) {
    if (!r || !Y || (r & 3) || (Y & 15)) die("experts_run_y_batch: r must be 4-byte aligned and Y 16-byte aligned");
    if (!(clamp > 0.0f) || !(clamp <= 1024.0f)) die("experts_run_y_batch: clamp = %g", (double)clamp);
    if (n_groups < 0 || n_groups > s->maxp) die("experts_run_y_batch: n_groups = %d out of range [0, %d]", n_groups, s->maxp);
    if (n_groups == 0) return;
    if (!groups) die("experts_run_y_batch: null groups");
    y_init(s);
    if (s->ygpl_bytes > PL_BYVAL_MAX_BYTES)
        die("experts_run_y_batch: PairListYG (%zu bytes) exceeds kernel argument limit (%zu)", s->ygpl_bytes, PL_BYVAL_MAX_BYTES);
    u8* raw = (u8*)s->ygplbuf.data();
    memset(raw, 0, s->ygpl_bytes);
    u64* rec = (u64*)raw;
    u16* g_off = (u16*)(rec + s->maxp);
    u16* row = g_off + s->maxp;
    u8* mm = (u8*)(row + (size_t)s->maxp * 4);
    u8* tok = mm + s->maxp;
    int off = 0, max_m = 1;
    for (int p = 0; p < n_groups; p++) {
        const ExpertYGroup& g = groups[p];
        if (g.slot < 0 || g.slot >= s->n_slots) die("experts_run_y_batch: group %d slot %d out of range", p, g.slot);
        if (!s->filled[g.slot]) die("experts_run_y_batch: group %d slot %d not filled", p, g.slot);
        if (g.m < 1 || g.m > 4) die("experts_run_y_batch: group %d m=%d out of range 1..4", p, g.m);
        if (off + g.m > s->maxp) die("experts_run_y_batch: total pairs exceed maxp (%d)", s->maxp);
        if (g.m > max_m) max_m = g.m;
        rec[p] = slab_slot_ptr(s, g.slot);
        g_off[p] = (u16)off;
        mm[p] = (u8)g.m;
        for (int j = 0; j < g.m; j++) {
            row[(size_t)p * 4 + j] = (u16)g.row[j];
            tok[(size_t)p * 4 + j] = (u8)g.tok[j];
        }
        off += g.m;
    }
    f32 tc = 2.0f / clamp;
    void* plarg = raw;
    void* a1[] = {plarg, &r, &r_stride_floats, &s->g, &tc, &clamp};
    launch(max_m <= 2 ? s->yg1_m2 : s->yg1_m4, (u32)n_groups * s->ynblk1, 1, 1, 32, 1, 1, 0, a1);
    void* a2[] = {plarg, &s->g, &Y};
    launch(max_m <= 2 ? s->yg2_m2 : s->yg2_m4, (u32)n_groups * s->ynblk2, 1, 1, s->yt2, 1, 1, 0, a2);
}

} // namespace nc::gpu
