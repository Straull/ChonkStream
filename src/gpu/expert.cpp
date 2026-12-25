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
#include "vram.h"
#include <algorithm>
#include <atomic>
#include <cstring>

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
#if !PL_BYVAL
    if (p >= pl.total) return;                      // experts_run_listed launches top_k pairs
#endif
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
#define NC_EXPERTY_HELPERS R"KS(
typedef unsigned int u32;
typedef unsigned long long u64;
#define FULL 0xffffffffu
#define QMAX 8355711
struct PairListY {
    u64 rec[MAXP];
    int row[MAXP];
    int total;
};
struct PairListC {
    u64 rec[MAXP];
    int in[MAXP];             // row of g that holds the activations of pair p
    int out[MAXP];            // row of Y it writes, -1: none
};
// LISTED (experts_early_queue): the list is in device memory, where ey_gate put it, and holds any number of pairs
#if LISTED
#define PLARG(T) const PairListC* plp
#define PLTAKE(p) const PairListC& pl = *plp; if (pl.out[p] < 0 || !pl.rec[p]) return;
#else
#define PLARG(T) T pl
#define PLTAKE(p)
#endif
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

)KS"
static const char* EXPERTY_KSRC = NC_EXPERTY_HELPERS R"KS(extern "C" __global__ void __launch_bounds__(32) ey_p1(PLARG(PairListY), const float* __restrict__ r, float* __restrict__ g, float tc, float clamp) {
    __shared__ float2 red[RU1][32];
    const int lane = threadIdx.x;
    const int p = blockIdx.x / NBLK1, rg = blockIdx.x - p * NBLK1;
    PLTAKE(p)
    const unsigned char* W = (const unsigned char*)pl.rec[p];
    const unsigned char* S = W + W1S_OFF;
    const bool active = lane < NB1;
#if W2PRE
    {   // the pair's W2 and its scales, which phase 2 reads next: this block's share of the 32-byte sectors, into the L2
        const u32 nl = (u32)((REC_BYTES - W2_OFF) / 32);
        for (u32 i = (u32)rg * 32u + lane; i < nl; i += NBLK1 * 32u) asm volatile("prefetch.global.L2 [%0];" :: "l"(W + W2_OFF + 32ull * i));
    }
#endif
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
#if PIPE
    // the loads of the next RU1 rows are issued before the current ones are consumed
    uint4 wn[RU1]; u32 wsn[RU1];
    if (active) {
        for (int u = 0; u < RU1; ++u) {
            const size_t row = (size_t)(r0 + min(u, rn - 1));
            wn[u] = *(const uint4*)(W + row * (LATENT / 2) + 16 * lane);
            wsn[u] = S[row * NB1 + lane];
        }
    }
#endif
    for (int rl = 0; rl < rn; rl += RU1) {
        uint4 wa[RU1]; u32 ws[RU1];
        if (active) {
            for (int u = 0; u < RU1; ++u) {
#if PIPE
                wa[u] = wn[u]; ws[u] = wsn[u];
                const size_t row = (size_t)(r0 + min(rl + RU1 + u, rn - 1));
                if (rl + RU1 < rn) {
                    wn[u] = *(const uint4*)(W + row * (LATENT / 2) + 16 * lane);
                    wsn[u] = S[row * NB1 + lane];
                }
#else
                const size_t row = (size_t)(r0 + min(rl + u, rn - 1));
                wa[u] = *(const uint4*)(W + row * (LATENT / 2) + 16 * lane);
                ws[u] = S[row * NB1 + lane];
#endif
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

extern "C" __global__ void __launch_bounds__(NW2 * 32) ey_p2(PLARG(PairListY), const float* __restrict__ g, float* __restrict__ Y) {
    __shared__ float red[R2][NT2];
    const int tid = threadIdx.x, lane = tid & 31;
    const int p = blockIdx.x / NBLK2, rg = blockIdx.x - p * NBLK2;
#if LISTED
    return;                                                  // (needs PairListY; experts_early_queue uses ey_c2)
#else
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
#endif
}
)KS";

// experts_run_y_pair: the canonical outputs of a list of experts for up to two inputs each. A record that both inputs use is
// read and decoded once. Every value goes through the expressions of ey_p1 / ey_p2 in the same order (compiled behind that
// source, whose helpers it uses); g is [2 * record][hidden], input m of record p at 2 p + m.
static const char* EXPERTY2_KSRC = R"KS(
struct PairListG {
    u64 rec[MAXP];
    int out[2][MAXP];         // output row for input 0 / 1, -1: this input does not use the record
};
#if LISTED
#define PLARGG const PairListG* plp
#else
#define PLARGG PairListG pl
#endif
extern "C" __global__ void __launch_bounds__(32) ey_g1(PLARGG, const float* __restrict__ r, int rstride, float* __restrict__ g, float tc, float clamp) {
    __shared__ float2 red[2][RU1][32];
    const int lane = threadIdx.x;
    const int p = blockIdx.x / NBLK1, rg = blockIdx.x - p * NBLK1;
#if LISTED
    const PairListG& pl = *plp;
    if (!pl.rec[p]) return;
#endif
    const unsigned char* W = (const unsigned char*)pl.rec[p];
    const unsigned char* S = W + W1S_OFF;
    const bool active = lane < NB1;
    const bool use[2] = {pl.out[0][p] >= 0, pl.out[1][p] >= 0};
    int dE[2][3][4], dO[2][3][4];
    float hs[2] = {0.0f, 0.0f};
    for (int m = 0; m < 2; ++m) {
        for (int t = 0; t < 3; ++t) for (int q = 0; q < 4; ++q) { dE[m][t][q] = 0; dO[m][t][q] = 0; }
        if (!active || !use[m]) continue;
        const float* rm = r + (size_t)m * rstride;
        float xr[32];
        for (int i = 0; i < 32; ++i) xr[i] = rm[32 * lane + i];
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
                dE[m][t][q] = (int)((u32)(d[t][8 * q] & 255) | ((u32)(d[t][8 * q + 2] & 255) << 8) | ((u32)(d[t][8 * q + 4] & 255) << 16) | ((u32)(d[t][8 * q + 6] & 255) << 24));
                dO[m][t][q] = (int)((u32)(d[t][8 * q + 1] & 255) | ((u32)(d[t][8 * q + 3] & 255) << 8) | ((u32)(d[t][8 * q + 5] & 255) << 16) | ((u32)(d[t][8 * q + 7] & 255) << 24));
            }
        hs[m] = pow2f(-k - 1);
    }
    const int r0 = rg * R1, rn = min(R1, HIDDEN - r0);
#if PIPE
    uint4 wn[RU1]; u32 wsn[RU1];                             // as ey_p1: the loads of the next RU1 rows go out before the current ones are used
    if (active)
        for (int u = 0; u < RU1; ++u) {
            const size_t row = (size_t)(r0 + min(u, rn - 1));
            wn[u] = *(const uint4*)(W + row * (LATENT / 2) + 16 * lane);
            wsn[u] = S[row * NB1 + lane];
        }
#endif
    for (int rl = 0; rl < rn; rl += RU1) {
        uint4 wa[RU1]; u32 ws[RU1];
        if (active) {
            for (int u = 0; u < RU1; ++u) {
#if PIPE
                wa[u] = wn[u]; ws[u] = wsn[u];
                const size_t row = (size_t)(r0 + min(rl + RU1 + u, rn - 1));
                if (rl + RU1 < rn) {
                    wn[u] = *(const uint4*)(W + row * (LATENT / 2) + 16 * lane);
                    wsn[u] = S[row * NB1 + lane];
                }
#else
                const size_t row = (size_t)(r0 + min(rl + u, rn - 1));
                wa[u] = *(const uint4*)(W + row * (LATENT / 2) + 16 * lane);
                ws[u] = S[row * NB1 + lane];
#endif
            }
        }
        for (int u = 0; u < RU1; ++u) {
            float a[2] = {0.0f, 0.0f}, s = 0.0f;
            if (active) {
                const u32 wq[4] = {wa[u].x, wa[u].y, wa[u].z, wa[u].w};
                u32 e[4], o[4];
                for (int q = 0; q < 4; ++q) { e[q] = w2bytes(wq[q] & 0x0F0F0F0Fu); o[q] = w2bytes((wq[q] >> 4) & 0x0F0F0F0Fu); }
                s = scale_f(ws[u]);
                for (int m = 0; m < 2; ++m) {
                    if (!use[m]) continue;
                    int D0 = 0, D1 = 0, D2 = 0;
                    for (int q = 0; q < 4; ++q) {
                        D0 = __dp4a((int)e[q], dE[m][0][q], D0); D0 = __dp4a((int)o[q], dO[m][0][q], D0);
                        D1 = __dp4a((int)e[q], dE[m][1][q], D1); D1 = __dp4a((int)o[q], dO[m][1][q], D1);
                        D2 = __dp4a((int)e[q], dE[m][2][q], D2); D2 = __dp4a((int)o[q], dO[m][2][q], D2);
                    }
                    const float f = __fmaf_rn(__int2float_rn(D2), 65536.0f, __int2float_rn(256 * D1 + D0));
                    a[m] = __fmul_rn(f, hs[m]);
                }
            }
            red[0][u][lane] = make_float2(a[0], s);
            red[1][u][lane] = make_float2(a[1], s);
        }
        __syncwarp();
        {   // lanes 0 .. RU1 - 1: the rows of input 0, the next RU1 lanes: those of input 1
            const int m = lane / RU1, u = lane - m * RU1;
            if (m < 2 && use[m & 1] && rl + u < rn) {
                float z = 0.0f;
                for (int b = 0; b < NB1; ++b) { const float2 v = red[m][u][b]; z = __fmaf_rn(v.x, v.y, z); }
                g[(size_t)(2 * p + m) * HIDDEN + r0 + rl + u] = act_c(z, tc, clamp);
            }
        }
        __syncwarp();
    }
}

#if !LISTED
extern "C" __global__ void __launch_bounds__(NW2 * 32) ey_g2(PairListG pl, const float* __restrict__ g, float* __restrict__ Y) {
    __shared__ float red[2][R2][NT2];
    const int tid = threadIdx.x, lane = tid & 31;
    const int p = blockIdx.x / NBLK2, rg = blockIdx.x - p * NBLK2;
    const unsigned char* W = (const unsigned char*)pl.rec[p] + W2_OFF;
    const unsigned char* S = (const unsigned char*)pl.rec[p] + W2S_OFF;
    const bool inb = tid < NB2;
    float hr[2][32];
    bool live[2];
    for (int m = 0; m < 2; ++m) {
        bool act = false;
        if (inb && pl.out[m][p] >= 0) {
            const float4* hp = (const float4*)(g + (size_t)(2 * p + m) * HIDDEN + 32 * tid);
            for (int i = 0; i < 8; ++i) { const float4 v = hp[i]; hr[m][4 * i] = v.x; hr[m][4 * i + 1] = v.y; hr[m][4 * i + 2] = v.z; hr[m][4 * i + 3] = v.w; }
            for (int i = 0; i < 32; ++i) act |= hr[m][i] != 0.0f;
        } else for (int i = 0; i < 32; ++i) hr[m][i] = 0.0f;
        live[m] = act;
    }
    const bool any = live[0] || live[1];
    const int r0 = rg * R2, rn = min(R2, LATENT - r0);
    for (int rl = 0; rl < rn; rl += RU2) {
        uint4 wa[RU2]; u32 ws[RU2];
        if (any) {
            for (int u = 0; u < RU2; ++u) {
                const size_t row = (size_t)(r0 + min(rl + u, rn - 1));
                wa[u] = *(const uint4*)(W + row * (HIDDEN / 2) + 16 * tid);
                ws[u] = S[row * NB2 + tid];
            }
        }
        for (int u = 0; u < RU2; ++u) {
            float lo[2] = {0.0f, 0.0f}, sl = 0.0f;
            if (any) {
                const u32 wq[4] = {wa[u].x, wa[u].y, wa[u].z, wa[u].w};
                for (int q = 0; q < 4; ++q)
                    for (int k = 0; k < 8; ++k) {
                        const float d = dec_exact(wq[q], k);
                        if (live[0]) lo[0] = __fadd_rn(lo[0], __fmul_rn(d, hr[0][8 * q + k]));
                        if (live[1]) lo[1] = __fadd_rn(lo[1], __fmul_rn(d, hr[1][8 * q + k]));
                    }
                sl = scale_f(ws[u]);
            }
            const float sl_o = __shfl_down_sync(FULL, sl, 1);
            for (int m = 0; m < 2; ++m) {
                const float lo_o = __shfl_down_sync(FULL, lo[m], 1);
                const int live_o = __shfl_down_sync(FULL, live[m] ? 1 : 0, 1);
                if ((lane & 1) == 0 && inb && rl + u < rn) {
                    float P = 0.0f;
                    if (live[m]) P = __fmaf_rn(lo[m], sl, P);
                    if (live_o && tid + 1 < NB2) P = __fmaf_rn(lo_o, sl_o, P);
                    red[m][rl + u][tid >> 1] = P;
                }
            }
        }
    }
    __syncthreads();
    for (int m = 0; m < 2; ++m)
        if (pl.out[m][p] >= 0)
            for (int i = tid; i < rn; i += NW2 * 32) {
                float y = 0.0f;
                for (int v = 0; v < NT2; ++v) y = __fadd_rn(y, red[m][i][v]);
                Y[(size_t)pl.out[m][p] * LATENT + r0 + i] = y;
            }
}
#endif
)KS";

// ---- W2 stored by columns (slab_set_cols): codes [hidden][latent / 2] | scales [hidden / 32][latent] in the place of the
// checkpoint's codes [latent][hidden / 2] | scales [latent][hidden / 32]. Phase 2 then reads only the columns whose activation
// is not 0 (about one in eight on real inputs) and the scales of the blocks of 32 that hold one.
//   grid = pairs x ceil(latent / RBC); a lane holds RL output rows (RBC = 32 RL), a warp the tasks (pairs of hidden blocks, canon.h
//   step 4) w, w + NWC, ... The active columns of a task are first listed in shared memory, each lane finding its place with a
//   population count: walking over the bits of a mask is one long chain of dependent instructions and took longer than the
//   reads. The list lies where the task's partials go afterwards. Then the reads of all the tasks of a warp are issued (CB
//   columns each) before the first is used.
//   What limits it is the latency, about 6 us over an empty launch whatever the number of pairs (up to 10).
// Same bits as ey_p2: per block of 32 columns lo = the sequential sum over its columns in ascending order from +0, where a
// column left out would have added T * (+0) = +-0 (no change: such a sum is never -0); then P = fma(lo, scale, P) block after
// block for the blocks with a non-zero activation, and the chain of the tasks over all of them.
static const char* EXPERTC_KSRC = NC_EXPERTY_HELPERS R"KS(
// dec_exact(w, k) in fewer instructions: the nibble as the fp32 pattern of its value * 2^-126 (exact, see expert.cpp DEC 0), times 2^126
__device__ __forceinline__ float dec_mul(u32 w, int k) { return __fmul_rn(__uint_as_float((u32)((int)(w << (28 - 4 * k)) >> 6) & 0x81C00000u), 8.507059173023461586584365185794e+37f); }
#define RBC (32 * RL)
#define TPW ((NT2 + NWC - 1) / NWC)
#if RL == 4
typedef unsigned short RowsW;                                // RL codes of a column
typedef u32 RowsS;                                           // RL scale bytes
#define CLIST(v, i) ((unsigned char*)&red[v][64])[i]
#else
typedef unsigned char RowsW;
typedef unsigned short RowsS;
#define CLIST(v, i) clist[v][i]
#endif
extern "C" __global__ void __launch_bounds__(NWC * 32) ey_c2(PLARG(PairListC), const float* __restrict__ g, float* __restrict__ Y) {
    __shared__ __align__(16) float red[NT2][RBC];            // first the activations of the task's active columns, then its partials
#if RL != 4
    __shared__ unsigned char clist[NT2][64];                 // their numbers within the task
#endif
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int p = blockIdx.x / NBLKC, r0 = (blockIdx.x - p * NBLKC) * RBC, r = r0 + RL * lane;
    PLTAKE(p)
    if (pl.out[p] < 0) return;
    const bool rok = LATENT % RBC == 0 || r < LATENT;
    const unsigned char* W = (const unsigned char*)pl.rec[p] + W2_OFF + (rok ? r / 2 : 0);
    const unsigned char* S = (const unsigned char*)pl.rec[p] + W2S_OFF + (rok ? r : 0);
    const float* gp = g + (size_t)pl.in[p] * HIDDEN + lane;
    float h[TPW][2]; u32 sc[TPW][2], w[TPW][CB]; int n0[TPW], nn[TPW];   // nn: active columns of the task, n0 of them in its first block
#pragma unroll
    for (int j = 0; j < TPW; ++j) {
        const int v = warp + j * NWC;
        h[j][0] = NT2 % NWC == 0 || v < NT2 ? gp[64 * v] : 0.0f;
        h[j][1] = NB2 % (2 * NWC) == 0 || 2 * v + 1 < NB2 ? gp[64 * v + 32] : 0.0f;
    }
    const u32 below = (1u << lane) - 1u;
#pragma unroll
    for (int j = 0; j < TPW; ++j) {
        const int v = warp + j * NWC;
        const bool a0 = !(h[j][0] == 0.0f), a1 = !(h[j][1] == 0.0f);      // NaN counts as active
        const u32 m0 = __ballot_sync(FULL, a0), m1 = __ballot_sync(FULL, a1);
        const int k0 = __popc(m0 & below), k1 = __popc(m0) + __popc(m1 & below);
        n0[j] = __popc(m0); nn[j] = n0[j] + __popc(m1);
        if (a0) { red[v][k0] = h[j][0]; CLIST(v, k0) = (unsigned char)lane; }
        if (a1) { red[v][k1] = h[j][1]; CLIST(v, k1) = (unsigned char)(32 + lane); }
        const unsigned char* q = S + (size_t)(2 * v) * LATENT;
        sc[j][0] = m0 ? *(const RowsS*)q : 0u;
        sc[j][1] = m1 ? *(const RowsS*)(q + LATENT) : 0u;
    }
    __syncwarp();
    auto issue = [&](int j, int from) {
        const int v = warp + j * NWC;
        const unsigned char* wc = W + (size_t)(64 * v) * (LATENT / 2);
#pragma unroll
        for (int i = 0; i < CB; ++i) { w[j][i] = 0u; if (from + i < nn[j]) w[j][i] = *(const RowsW*)(wc + (size_t)CLIST(v, from + i) * (LATENT / 2)); }
    };
#pragma unroll
    for (int j = 0; j < TPW; ++j) issue(j, 0);
#pragma unroll
    for (int j = 0; j < TPW; ++j) {
        const int v = warp + j * NWC;
        if (NT2 % NWC && v >= NT2) break;
        float lo[RL], P[RL];
#pragma unroll
        for (int e = 0; e < RL; ++e) lo[e] = P[e] = 0.0f;
        for (int from = 0; from < nn[j]; from += CB) {
            if (from) issue(j, from);
#pragma unroll
            for (int i = 0; i < CB; ++i) if (from + i < nn[j]) {
                if (from + i == n0[j] && n0[j])               // the first block is complete
#pragma unroll
                    for (int e = 0; e < RL; ++e) { P[e] = __fmaf_rn(lo[e], scale_f((sc[j][0] >> (8 * e)) & 255u), P[e]); lo[e] = 0.0f; }
                const float x = red[v][from + i];
#pragma unroll
                for (int e = 0; e < RL; ++e) lo[e] = __fadd_rn(lo[e], __fmul_rn(dec_mul(w[j][i], e), x));
            }
        }
        const u32 last = nn[j] > n0[j] ? sc[j][1] : sc[j][0];
        if (nn[j])
#pragma unroll
            for (int e = 0; e < RL; ++e) P[e] = __fmaf_rn(lo[e], scale_f((last >> (8 * e)) & 255u), P[e]);
        __syncwarp();                                         // the list has been read by every lane
#pragma unroll
        for (int e = 0; e < RL; ++e) red[v][RL * lane + e] = P[e];
    }
    __syncthreads();
    for (int i = tid; i < RBC; i += NWC * 32) {
        if (LATENT % RBC && r0 + i >= LATENT) break;
        float y = 0.0f;
        int v = 0;
        for (; v + 16 <= NT2; v += 16) {
            float a[16];
#pragma unroll
            for (int q = 0; q < 16; ++q) a[q] = red[v + q][i];
#pragma unroll
            for (int q = 0; q < 16; ++q) y = __fadd_rn(y, a[q]);
        }
        for (; v < NT2; ++v) y = __fadd_rn(y, red[v][i]);
        Y[(size_t)pl.out[p] * LATENT + r0 + i] = y;
    }
}

// W2 turned from the checkpoint's order (src) to columns (dst), and back. A thread turns 8 rows x 32 columns of the source.
__device__ __forceinline__ void turn_codes(const unsigned char* __restrict__ src, unsigned char* __restrict__ dst, int n8, int kb, size_t sp, size_t dp) {
    u32 a[4][8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const uint4 v = *(const uint4*)(src + (size_t)(8 * n8 + r) * sp + 16 * kb);
        a[0][r] = v.x; a[1][r] = v.y; a[2][r] = v.z; a[3][r] = v.w;
    }
#pragma unroll
    for (int w = 0; w < 4; ++w) {                        // transpose 8 x 8 nibbles
        u32* q = a[w];
#pragma unroll
        for (int r = 0; r < 4; ++r) { const u32 s = q[r], t = q[r + 4]; q[r] = (s & 0xFFFFu) | (t << 16); q[r + 4] = (s >> 16) | (t & 0xFFFF0000u); }
#pragma unroll
        for (int r = 0; r < 8; ++r) if (!(r & 2)) { const u32 s = q[r], t = q[r + 2]; q[r] = (s & 0x00FF00FFu) | ((t & 0x00FF00FFu) << 8); q[r + 2] = ((s >> 8) & 0x00FF00FFu) | (t & 0xFF00FF00u); }
#pragma unroll
        for (int r = 0; r < 8; r += 2) { const u32 s = q[r], t = q[r + 1]; q[r] = (s & 0x0F0F0F0Fu) | ((t & 0x0F0F0F0Fu) << 4); q[r + 1] = ((s >> 4) & 0x0F0F0F0Fu) | (t & 0xF0F0F0F0u); }
#pragma unroll
        for (int i = 0; i < 8; ++i) *(u32*)(dst + (size_t)(32 * kb + 8 * w + i) * dp + 4 * n8) = q[i];
    }
}
#define CODES ((size_t)LATENT * (HIDDEN / 2))
#define W2B (CODES + CODES / 16)
struct Recs { u64 rec[TURNN]; };                             // the records of one launch (grid y): ey_tocols writes their W2 to a scratch, ey_back copies it into place
extern "C" __global__ void ey_back(Recs rs, const uint4* __restrict__ tmp) {
    const size_t x = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (x < W2B / 16) ((uint4*)(rs.rec[blockIdx.y] + (u64)W2_OFF))[x] = tmp[blockIdx.y * (W2B / 16) + x];
}
extern "C" __global__ void ey_tocols(Recs rs, unsigned char* __restrict__ tmp) {
    const unsigned char* src = (const unsigned char*)rs.rec[blockIdx.y] + (u64)W2_OFF;
    unsigned char* dst = tmp + blockIdx.y * W2B;
    const int x = blockIdx.x * blockDim.x + threadIdx.x, n8 = x % (LATENT / 8), kb = x / (LATENT / 8);
    if (kb >= HIDDEN / 32) return;
    turn_codes(src, dst, n8, kb, HIDDEN / 2, LATENT / 2);
    const unsigned char* ss = src + CODES + kb;
    u32 s0 = 0u, s1 = 0u;
#pragma unroll
    for (int r = 0; r < 4; ++r) { s0 |= (u32)ss[(size_t)(8 * n8 + r) * (HIDDEN / 32)] << (8 * r); s1 |= (u32)ss[(size_t)(8 * n8 + 4 + r) * (HIDDEN / 32)] << (8 * r); }
    *(uint2*)(dst + CODES + (size_t)kb * LATENT + 8 * n8) = make_uint2(s0, s1);
}
extern "C" __global__ void ey_torows(const unsigned char* __restrict__ src, unsigned char* __restrict__ dst) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, n8 = x % (HIDDEN / 8), kb = x / (HIDDEN / 8);
    if (kb >= LATENT / 32) return;
    turn_codes(src, dst, n8, kb, LATENT / 2, HIDDEN / 2);
    if (n8 & 3) return;
    const int hb = n8 >> 2;                              // the scales of hidden block hb for 32 output rows
    for (int l = 32 * kb; l < 32 * kb + 32; ++l) dst[CODES + (size_t)l * (HIDDEN / 32) + hb] = src[CODES + (size_t)hb * LATENT + l];
}
)KS";

// experts_early_queue: the gate in front of kernels that take their list from memory. One thread polls the host's word; then the
// list is copied to device memory, or an empty one when the time is up; *res tells the host which. PAIR: two inputs, the
// PairListC of the second kernel and behind it the PairListG of the first.
static const char* EXPERTG_KSRC = R"KS(
typedef unsigned int u32;
typedef unsigned long long u64;
extern "C" __global__ void ey_gate(const u32* bell, u32 want, u32 limit_us, const u32* src, u32* dst, u32* res) {
    __shared__ u32 ok;
    if (threadIdx.x == 0) {
        u64 a, b; u32 v;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(a));
        ok = 1u;
        for (;;) {
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(bell) : "memory");
            if ((int)(v - want) >= 0) break;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(b));
            if (b - a > 1000ull * limit_us) { ok = 0u; break; }
            __nanosleep(64);
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < (PAIR ? 8 : 4) * MAXP; i += blockDim.x) {
        u32 v = i < 3 * MAXP || (i >= 4 * MAXP && i < 6 * MAXP) ? 0u : 0xFFFFFFFFu;      // PairListC with every out = -1, PairListG too
        if (ok) asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(src + i) : "memory");
        dst[i] = v;
    }
    __syncthreads();
    if (threadIdx.x == 0) asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(res), "r"(2u * want + (ok ? 0u : 1u)) : "memory");
}
)KS";

// --------------------------------------------------------------------------------------------- host side
struct ExpertSlab {
    int latent = 0, hidden = 0, top_k = 0, n_slots = 0;
    size_t rec_bytes = 0, stride = 0;
    int slots_per_chunk = 0;
    int limit = -1;               // slab_set_limit: slab_grow never goes past this many slots (-1 = no limit)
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
    Fn y1 = nullptr, y2 = nullptr;
    struct YKern { ExpertYTune t; Fn y1, y2; };
    std::vector<YKern> ykern;     // compiled variants (experty_tune may change between calls)
    ExpertYTune ytune;
    u32 ynblk1 = 0, ynblk2 = 0, yt2 = 0;
    u32 gnblk1 = 0, gnblk2 = 0;   // thread blocks per record of g1 / g2
    size_t ypl_bytes = 0;
    std::vector<u64> yplbuf;
    Fn g1 = nullptr, g2 = nullptr;     // experts_run_y_pair
    // slab_grow: chunk c holds slots [chunk_first[c], chunk_first[c] + chunk_n[c]); a chunk may be shorter than
    // slots_per_chunk (the last one at creation), so slot addresses come from a per-slot table
    std::vector<int> chunk_first, chunk_n;
    std::vector<dptr> slot_addr;
    // slab_set_cols
    bool cols = false;
    size_t w2_off = 0;
    dptr turn = 0;                // TURNN W2 on their way
    std::vector<u8> turned;       // [slot] 1: W2 is by columns; 0: canonical; 2: canonical, written on the default stream (slab_turn may turn it)
    Fn c2[2] = {}, tocols = nullptr, back = nullptr, torows = nullptr;      // c2: 64 and 128 rows per thread block
    u32 cthreads = 0;
    // experts_early_*
    struct Early {
        Fn gate = nullptr, y1 = nullptr, c2[2] = {};
        Fn gate2 = nullptr, g1[2] = {};               // two inputs; g1: without and with EarlyTune::pair_pipe
        u32 nblk1 = 0, seq = 0;
        u8* host = nullptr;       // host-mapped: the word of the gates | the outcomes | the lists
        dptr dev = 0, list = 0;   // its device address; the list the kernels read
    } early;
};
constexpr int EARLY_RING = 32;    // tickets whose list and outcome are kept (more than the engine queues ahead)
constexpr int TURNN = 4;          // records turned by one launch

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
    s->turned.assign(n_slots, 0);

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
    if (s->turn) release(s->turn);
    if (s->early.host) { free_pinned(s->early.host); release(s->early.list); }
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
    s->turned.resize((size_t)keep);
    s->slot_addr.resize((size_t)keep);
    return freed;
}

void slab_set_limit(ExpertSlab* s, int max_slots) { s->limit = max_slots < 0 ? -1 : max_slots; }
int slab_limit(const ExpertSlab* s) { return s->limit; }
size_t slab_stride(const ExpertSlab* s) { return s->stride; }

int slab_grow(ExpertSlab* s, int n_slots, size_t min_free) {
    if (s->limit >= 0 && n_slots > s->limit) n_slots = s->limit;
    int added = 0;
    while (s->n_slots < n_slots) {
        const int cnt = std::min(s->slots_per_chunk, n_slots - s->n_slots);
        const size_t bytes = (size_t)cnt * s->stride;
        if (vram_free() < bytes + min_free) break;
        const dptr c = try_alloc(bytes);
        if (!c) break;
        if (c & 15) die("slab_grow: device allocation is not 16-byte aligned");
        s->chunks.push_back(c);
        s->chunk_bytes.push_back(bytes);
        s->chunk_first.push_back(s->n_slots);
        s->chunk_n.push_back(cnt);
        for (int i = 0; i < cnt; i++) s->slot_addr.push_back(c + (size_t)i * s->stride);
        s->n_slots += cnt;
        s->filled.resize((size_t)s->n_slots, 0);
        s->turned.resize((size_t)s->n_slots, 0);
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

// ---- W2 by columns
bool slab_can_cols(int latent, int hidden, int top_k) {      // ey_c2: at most 48 KB of shared memory, the pair list as an argument
    return latent <= 1024 && (hidden / 32 + 1) / 2 <= 96 && ((EXPERT_MAX_B * top_k + 1) & ~1) * 16 <= 3584;
}
bool slab_cols(const ExpertSlab* s) { return s->cols; }
bool slab_slot_cols(const ExpertSlab* s, int slot) { slab_slot_ptr(s, slot); return s->turned[(size_t)slot] == 1; }
static u32 turn_blocks(const ExpertSlab* s) { return (u32)(((size_t)s->latent / 8 * (s->hidden / 32) + 255) / 256); }
// The scratch belongs to the default stream.
static void turn_slots(ExpertSlab* s, const int* slots, int n) {
    if (current_stream()) die("expert slab: W2 is turned on the default stream only");
    struct { u64 rec[TURNN]; } rs = {};
    int k = 0;
    auto run = [&] {
        void* args[] = {&rs, &s->turn};
        launch(s->tocols, turn_blocks(s), (u32)k, 1, 256, 1, 1, 0, args);
        launch(s->back, (u32)(((s->rec_bytes - s->w2_off) / 16 + 255) / 256), (u32)k, 1, 256, 1, 1, 0, args);
        k = 0;
    };
    for (int i = 0; i < n; i++) {
        const dptr rec = slab_slot_ptr(s, slots[i]);         // (range check)
        if (s->turned[(size_t)slots[i]] == 1) continue;
        s->turned[(size_t)slots[i]] = 1;
        rs.rec[k++] = rec;
        if (k == TURNN) run();
    }
    if (k) run();
}
void slab_turn(ExpertSlab* s, const int* slots, int n) { if (s->cols && n > 0) turn_slots(s, slots, n); }
int slab_turn(ExpertSlab* s, int least) {
    if (!s->cols) return 0;
    std::vector<int> v;
    for (int i = 0; i < s->n_slots; i++) if (s->turned[(size_t)i] == 2) v.push_back(i);
    if (v.empty() || (int)v.size() < least) return 0;
    turn_slots(s, v.data(), (int)v.size());
    return (int)v.size();
}
static void slab_written(ExpertSlab* s, int slot) {           // the canonical record is on its way into the slot
    s->filled[(size_t)slot] = 1;
    s->turned[(size_t)slot] = current_stream() ? 0 : 2;
}

void slab_upload(ExpertSlab* s, int slot, const u8* canonical_record) {
    if (!canonical_record) die("slab_upload: null record");
    upload(slab_slot_ptr(s, slot), canonical_record, s->rec_bytes);
    slab_written(s, slot);
}
void slab_upload_async(ExpertSlab* s, int slot, const u8* pinned_canonical_record) {
    if (!pinned_canonical_record) die("slab_upload_async: null record");
    upload_async(slab_slot_ptr(s, slot), pinned_canonical_record, s->rec_bytes);
    slab_written(s, slot);
}
static dptr w2_to_rows(ExpertSlab* s, int slot) {             // queues the W2 of a turned slot in the canonical order; its address
    if (current_stream()) die("expert slab: W2 is turned on the default stream only");
    const dptr src = s->slot_addr[(size_t)slot] + s->w2_off;
    launch1(s->torows, turn_blocks(s), 256, src, s->turn);
    return s->turn;
}
void slab_set_cols(ExpertSlab* s, bool on) {
    if (on == s->cols) return;
    if (on && !slab_can_cols(s->latent, s->hidden, s->top_k)) die("slab_set_cols: latent = %d, hidden = %d, top_k = %d are not supported", s->latent, s->hidden, s->top_k);
    if (on && !s->turn) {
        const int nb2 = s->hidden / 32, nt2 = (nb2 + 1) / 2, warps = std::min(32, nt2);
        const size_t w2_off = (size_t)s->hidden * (s->latent / 2) + (size_t)s->hidden * (s->latent / 32), w2s_off = w2_off + (size_t)s->latent * (s->hidden / 2);
        s->w2_off = w2_off;
        s->cthreads = (u32)warps * 32;
        for (int k = 0; k < 2; k++) {
            const int rl = k ? 4 : 2;
            Module* m = compile("expertc", EXPERTC_KSRC, {
                strf("LATENT=%d", s->latent), strf("HIDDEN=%d", s->hidden), strf("NB2=%d", nb2), strf("NT2=%d", nt2), strf("RL=%d", rl),
                strf("NBLKC=%d", (s->latent + 32 * rl - 1) / (32 * rl)), strf("NWC=%d", warps), "CB=12", strf("TURNN=%d", TURNN), strf("MAXP=%d", s->maxp),
                strf("W2_OFF=%zuull", w2_off), strf("W2S_OFF=%zuull", w2s_off)});
            s->c2[k] = function(m, "ey_c2");
            if (k) continue;
            s->tocols = function(m, "ey_tocols");
            s->back = function(m, "ey_back");
            s->torows = function(m, "ey_torows");
        }
        s->turn = alloc(TURNN * (s->rec_bytes - s->w2_off));
    }
    if (!on)
        for (int i = 0; i < s->n_slots; i++) if (s->turned[(size_t)i] == 1) {
            const dptr t = w2_to_rows(s, i);
            copy(s->slot_addr[(size_t)i] + s->w2_off, t, s->rec_bytes - s->w2_off);
            s->turned[(size_t)i] = 2;
        }
    s->cols = on;
}
void slab_download_async(ExpertSlab* s, int slot, u8* pinned_dst) {
    if (!pinned_dst) die("slab_download_async: null destination");
    const dptr p = slab_slot_ptr(s, slot);              // range check first
    if (!s->filled[slot]) die("slab_download_async: slot %d was never uploaded", slot);
    if (s->turned[(size_t)slot] != 1) { download_async(pinned_dst, p, s->rec_bytes); return; }
    const dptr t = w2_to_rows(s, slot);
    download_async(pinned_dst, p, s->w2_off);
    download_async(pinned_dst + s->w2_off, t, s->rec_bytes - s->w2_off);
}
void slab_download(ExpertSlab* s, int slot, u8* dst) {
    if (!dst) die("slab_download: null destination");
    const dptr p = slab_slot_ptr(s, slot);
    if (!s->filled[slot]) die("slab_download: slot %d was never uploaded", slot);
    if (s->turned[(size_t)slot] != 1) { download(dst, p, s->rec_bytes); return; }
    const dptr t = w2_to_rows(s, slot);
    download(dst, p, s->w2_off);
    download(dst + s->w2_off, t, s->rec_bytes - s->w2_off);
}
// phase 2 of experts_run_y / experts_run_y_pair on such a slab: pair p reads row in[p] of the activations (null: row p)
static void c_phase2(ExpertSlab* s, dptr Y, int n, const u64* rec, const int* in, const int* out) {
    std::vector<u64> img((size_t)s->maxp * 2, 0);        // PairListC: u64 rec[maxp] ; i32 in[maxp] ; i32 out[maxp]
    i32* a = (i32*)(img.data() + s->maxp);
    for (int p = 0; p < s->maxp; p++) a[s->maxp + p] = -1;
    for (int p = 0; p < n; p++) { img[(size_t)p] = rec[p]; a[p] = in ? in[p] : p; a[s->maxp + p] = out[p]; }
    void* args[] = {img.data(), &s->g, &Y};
    kprobe_bytes((u64)n * (u64)(s->rec_bytes - s->w2_off) / 5);     // kernel probe only: about the share that is read
    // measured on real records and activations (tests/t_chain --acts) with 70 SMs: 64 rows per thread block while every block finds an SM of its own
    const int k = n * ((s->latent + 63) / 64) > 70;
    launch(s->c2[k], (u32)(n * ((s->latent + (k ? 127 : 63)) / (k ? 128 : 64))), 1, 1, s->cthreads, 1, 1, 0, args);
}

void experts_run(ExpertSlab* s, dptr r, dptr z, int B, const int* n, const int* slots, const f32* weights, f32 clamp) {
    if (B < 1 || B > EXPERT_MAX_B) die("experts_run: B = %d out of range [1, %d]", B, EXPERT_MAX_B);
    if (!r || !z || (r & 3) || (z & 3)) die("experts_run: r / z must be non-null 4-byte aligned device pointers");
    if (!(clamp > 0.0f) || !(clamp <= 1024.0f)) die("experts_run: clamp = %g must be in (0, 1024]", (double)clamp);
    if (!n) die("experts_run: null n");
    if (s->cols) die("experts_run: the slab stores W2 by columns (slab_set_cols): only the canonical kernels read it");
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

SlabPairs slab_pairs(const ExpertSlab* s) { return {s->pl_dev, s->maxp}; }

void experts_run_listed(ExpertSlab* s, dptr r, dptr z, f32 clamp) {
    if (s->cols) die("experts_run_listed: the slab stores W2 by columns");
    if (s->byval) die("experts_run_listed: the slab passes its pair list by value (ExpertTune::pairs_by_value = 0 is needed)");
    if (!r || !z || (r & 15) || (z & 3) || !(clamp > 0.0f) || !(clamp <= 1024.0f)) die("experts_run_listed: r (16-byte aligned), z, clamp = %g", (double)clamp);
    void* a1[] = {&s->pl_dev, &r, &s->g, &clamp};
    launch(s->p1a, (u32)s->top_k * s->nblk1, 1, 1, s->t1, 1, 1, 0, a1);
    void* a2[] = {&s->pl_dev, &s->g, &z};
    launch(s->p2, s->nblk2, 1, 1, s->t2, 1, 1, 0, a2);
}

// ---- canonical per-expert outputs
ExpertYTune experty_tune;
// pair: the two kernels of experts_run_y_pair, one geometry (the default of ExpertYTune) of their own
static void y_init(ExpertSlab* s, int n, bool pair = false) {
    if (pair && s->g1) return;
    ExpertYTune t = pair ? ExpertYTune() : experty_tune;
    // measured on cold records (tests/t_chain): against 32 rows per block without the read-ahead, 16 rows are 2 to 5 us
    // faster for 1 to 3 pairs and slower from 6; the read-ahead with 32 rows is 1.4 us faster for 5 and equal for 8
    if (t.r1 == 0) {
        if (s->ykern.empty()) {                              // both variants compiled at the first call, not in the middle of a text
            experty_tune = ExpertYTune(); experty_tune.r1 = 16; y_init(s, n);
            experty_tune = ExpertYTune(); experty_tune.pipe = 1; y_init(s, n);
            experty_tune = t;
        }
        t = ExpertYTune();
        if (n <= 3) t.r1 = 16; else t.pipe = 1;
    }
    if (!pair) {
        if (s->y1 && !memcmp(&t, &s->ytune, sizeof t)) return;
        s->ytune = t;
    }
    const int YR1 = t.r1, YRU1 = t.ru1, YR2 = t.r2, YRU2 = t.ru2;
    if (YR1 < 1 || YRU1 < 1 || YR1 % YRU1 || YRU1 > 32 || YR2 < 1 || YRU2 < 1 || YR2 % YRU2) die("experts_run_y: bad geometry %d/%d, %d/%d", YR1, YRU1, YR2, YRU2);
    if (s->latent > 1024) die("experts_run_y: latent = %d > 1024 is not supported (one warp per row in phase 1)", s->latent);
    const int nb1 = s->latent / 32, nb2 = s->hidden / 32;
    const int nw2 = (nb2 + 31) / 32, nt2 = (nb2 + 1) / 2;
    const u32 nblk1 = (u32)((s->hidden + YR1 - 1) / YR1), nblk2 = (u32)((s->latent + YR2 - 1) / YR2);
    (pair ? s->gnblk1 : s->ynblk1) = nblk1;
    (pair ? s->gnblk2 : s->ynblk2) = nblk2;
    s->yt2 = (u32)nw2 * 32;
    s->ypl_bytes = ((size_t)s->maxp * 12 + 4 + 7) & ~(size_t)7;
    if (!pair) for (const ExpertSlab::YKern& k : s->ykern) if (!memcmp(&k.t, &t, sizeof t)) { s->y1 = k.y1; s->y2 = k.y2; return; }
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
        strf("NBLK1=%u", nblk1), strf("NBLK2=%u", nblk2), strf("MAXP=%d", s->maxp), strf("W1S_OFF=%zuull", w1s_off),
        strf("W2_OFF=%zuull", w2_off), strf("W2S_OFF=%zuull", w2s_off), strf("REC_BYTES=%zuull", s->rec_bytes), strf("PIPE=%d", t.pipe), strf("W2PRE=%d", t.w2pre)};
    if (pair) {
        const std::string src = std::string(EXPERTY_KSRC) + EXPERTY2_KSRC;
        Module* m = compile("experty2", src.c_str(), defs);
        s->g1 = function(m, "ey_g1");
        s->g2 = function(m, "ey_g2");
        return;
    }
    Module* m = compile("experty", EXPERTY_KSRC, defs);
    s->y1 = function(m, "ey_p1");
    s->y2 = function(m, "ey_p2");
    s->ykern.push_back({t, s->y1, s->y2});
}

void experts_run_y(ExpertSlab* s, dptr r, dptr Y, int n, const int* slots, const int* rows, f32 clamp) {
    if (!r || !Y || (r & 3) || (Y & 15)) die("experts_run_y: r must be a 4-byte aligned and Y a 16-byte aligned non-null device pointer");
    if (!(clamp > 0.0f) || !(clamp <= 1024.0f)) die("experts_run_y: clamp = %g must be in (0, 1024]", (double)clamp);
    if (n < 0 || n > s->maxp) die("experts_run_y: n = %d out of range [0, %d]", n, s->maxp);
    if (n == 0) return;
    if (!slots || !rows) die("experts_run_y: null slots / rows");
    y_init(s, n);
    if (s->cols) turn_slots(s, slots, n);                    // (slots checked below: nothing runs before that)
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
    kprobe_bytes((u64)n * (u64)s->hidden * (u64)(s->latent / 2 + s->latent / 32));   // kernel probe only: W1 + its scales of n experts
    launch(s->y1, (u32)n * s->ynblk1, 1, 1, 32, 1, 1, 0, a1);
    if (s->cols) {
        c_phase2(s, Y, n, rec, nullptr, rows);
        return;
    }
    void* a2[] = {plarg, &s->g, &Y};
    kprobe_bytes((u64)n * (u64)(s->rec_bytes - (size_t)s->hidden * (size_t)(s->latent / 2 + s->latent / 32)));   // kernel probe only: W2 + scales
    launch(s->y2, (u32)n * s->ynblk2, 1, 1, s->yt2, 1, 1, 0, a2);
}

// ---- experts queued before their list is known
EarlyTune early_tune;
bool slab_ready(const ExpertSlab* s, int slot) { slab_slot_ptr(s, slot); return s->cols && s->filled[(size_t)slot] && s->turned[(size_t)slot] == 1; }
static volatile u32* early_res(const ExpertSlab* s, u32 t) { return (volatile u32*)(s->early.host + 64 + 64 * (t % EARLY_RING)); }
static size_t early_list_off(const ExpertSlab* s, u32 t) { return 64 + 64 * EARLY_RING + (size_t)(t % EARLY_RING) * 32 * (size_t)s->maxp; }
static void early_init(ExpertSlab* s) {
    ExpertSlab::Early& e = s->early;
    if (e.gate) return;
    if (!s->cols) die("experts_early_queue: the slab must store W2 by columns (slab_set_cols)");
    const int nb1 = s->latent / 32, nb2 = s->hidden / 32, nt2 = (nb2 + 1) / 2, r1 = 32;
    e.nblk1 = (u32)((s->hidden + r1 - 1) / r1);
    const size_t w1s_off = (size_t)s->hidden * (s->latent / 2), w2s_off = s->w2_off + (size_t)s->latent * (s->hidden / 2);
    Module* m = compile("expertg", EXPERTG_KSRC, {strf("MAXP=%d", s->maxp), "PAIR=0"});
    const Fn gate = function(m, "ey_gate");
    const std::vector<std::string> defs = {
        "LISTED=1", strf("LATENT=%d", s->latent), strf("HIDDEN=%d", s->hidden), strf("NB1=%d", nb1), strf("NB2=%d", nb2), strf("NW2=%d", (nb2 + 31) / 32),
        strf("NT2=%d", nt2), strf("R1=%d", r1), "RU1=4", "R2=4", "RU2=4", strf("NBLK1=%u", e.nblk1), strf("NBLK2=%d", (s->latent + 3) / 4), strf("MAXP=%d", s->maxp),
        strf("W1S_OFF=%zuull", w1s_off), strf("W2_OFF=%zuull", s->w2_off), strf("W2S_OFF=%zuull", w2s_off), strf("REC_BYTES=%zuull", s->rec_bytes), "PIPE=1", "W2PRE=0"};
    m = compile("expertye", EXPERTY_KSRC, defs);
    e.y1 = function(m, "ey_p1");
    for (int k = 0; k < 2; k++) {
        const int rl = k ? 4 : 2;
        m = compile("expertce", EXPERTC_KSRC, {
            "LISTED=1", strf("LATENT=%d", s->latent), strf("HIDDEN=%d", s->hidden), strf("NB2=%d", nb2), strf("NT2=%d", nt2), strf("RL=%d", rl),
            strf("NBLKC=%d", (s->latent + 32 * rl - 1) / (32 * rl)), strf("NWC=%u", s->cthreads / 32), "CB=12", strf("TURNN=%d", TURNN), strf("MAXP=%d", s->maxp),
            strf("W2_OFF=%zuull", s->w2_off), strf("W2S_OFF=%zuull", w2s_off)});
        e.c2[k] = function(m, "ey_c2");
    }
    const size_t bytes = 64 + 64 * EARLY_RING + (size_t)EARLY_RING * 32 * (size_t)s->maxp;
    e.host = (u8*)alloc_mapped(bytes, &e.dev);
    memset(e.host, 0, bytes);
    e.list = alloc(32 * (size_t)s->maxp);
    fill8(e.list, 0xFF, 32 * (size_t)s->maxp);
    sync();
    e.gate = gate;
}
static void early_init_pair(ExpertSlab* s) {
    early_init(s);
    ExpertSlab::Early& e = s->early;
    Fn& g1 = e.g1[early_tune.pair_pipe ? 1 : 0];
    if (g1) return;
    e.gate2 = function(compile("expertg2", EXPERTG_KSRC, {strf("MAXP=%d", s->maxp), "PAIR=1"}), "ey_gate");
    const std::string src = std::string(EXPERTY_KSRC) + EXPERTY2_KSRC;
    const int nb1 = s->latent / 32, nb2 = s->hidden / 32;
    g1 = function(compile("expertye2", src.c_str(), {
        "LISTED=1", strf("LATENT=%d", s->latent), strf("HIDDEN=%d", s->hidden), strf("NB1=%d", nb1), strf("NB2=%d", nb2), strf("NW2=%d", (nb2 + 31) / 32),
        strf("NT2=%d", (nb2 + 1) / 2), "R1=32", "RU1=4", "R2=4", "RU2=4", strf("NBLK1=%u", e.nblk1), strf("NBLK2=%d", (s->latent + 3) / 4), strf("MAXP=%d", s->maxp),
        strf("W1S_OFF=%zuull", (size_t)s->hidden * (s->latent / 2)), strf("W2_OFF=%zuull", s->w2_off),
        strf("W2S_OFF=%zuull", s->w2_off + (size_t)s->latent * (s->hidden / 2)), strf("REC_BYTES=%zuull", s->rec_bytes), strf("PIPE=%d", early_tune.pair_pipe ? 1 : 0), "W2PRE=0"}), "ey_g1");
}
void experts_early_prepare(ExpertSlab* s, bool pair) {
    if (pair) { early_init_pair(s); return; }
    early_init(s);
    if (!s->y1) y_init(s, 1);                               // for the first expert that comes too late for a list
}
u32 experts_early_queue(ExpertSlab* s, dptr r, dptr Y, f32 clamp, u32 limit_us, int r_stride) {
    if (!r || !Y || (r & 3) || (Y & 15)) die("experts_early_queue: r must be a 4-byte aligned and Y a 16-byte aligned non-null device pointer");
    if (!(clamp > 0.0f) || !(clamp <= 1024.0f)) die("experts_early_queue: clamp = %g must be in (0, 1024]", (double)clamp);
    if (limit_us < 1 || limit_us > 100000) die("experts_early_queue: limit_us = %u outside 1 .. 100000", limit_us);
    const bool pair = r_stride > 0;
    if (pair && r_stride < s->latent) die("experts_early_queue: r_stride = %d", r_stride);
    if (pair) early_init_pair(s); else early_init(s);
    if (!s->cols) die("experts_early_queue: the slab must store W2 by columns (slab_set_cols)");
    ExpertSlab::Early& e = s->early;
    if (++e.seq > 0x3FFFFFFFu) die("experts_early_queue: too many tickets");      // (2 t + 1 and the comparison stay in range: 2^30 blocks)
    u32 t = e.seq;
    *early_res(s, t) = 0;
    dptr bell = e.dev, src = e.dev + early_list_off(s, t), res = e.dev + 64 + 64 * (t % EARLY_RING);
    if (!bell || !e.list || !s->g) die("experts_early_queue: null buffer");
    launch1(pair ? e.gate2 : e.gate, 1, 128, bell, t, limit_us, src, e.list, res);
    f32 tc = 2.0f / clamp;
    const int np = pair ? 2 * s->top_k : s->top_k;           // the most there can be; a block without a pair ends at once
    if (pair) {
        dptr lg = e.list + 16 * (dptr)s->maxp;
        void* a1[] = {&lg, &r, &r_stride, &s->g, &tc, &clamp};
        launch(e.g1[early_tune.pair_pipe ? 1 : 0], (u32)np * e.nblk1, 1, 1, 32, 1, 1, 0, a1);
    } else {
        void* a1[] = {&e.list, &r, &s->g, &tc, &clamp};
        launch(e.y1, (u32)np * e.nblk1, 1, 1, 32, 1, 1, 0, a1);
    }
    void* a2[] = {&e.list, &s->g, &Y};
    const int k = early_tune.rows == 64 ? 0 : 1;
    launch(e.c2[k], (u32)(np * ((s->latent + (k ? 127 : 63)) / (k ? 128 : 64))), 1, 1, s->cthreads, 1, 1, 0, a2);
    return t;
}
void experts_early_release(ExpertSlab* s, u32 t, int n, const int* slots, const int* rows, const int* inputs) {
    ExpertSlab::Early& e = s->early;
    if (t == 0 || t > e.seq || e.seq - t >= (u32)EARLY_RING) die("experts_early_release: ticket %u (last %u)", t, e.seq);
    if (n < 0 || n > (inputs ? 2 : 1) * s->top_k || (n && (!slots || !rows))) die("experts_early_release: n = %d outside [0, %d]", n, (inputs ? 2 : 1) * s->top_k);
    u64* rec = (u64*)(e.host + early_list_off(s, t));
    i32* in = (i32*)(rec + s->maxp);
    for (int p = 0; p < s->maxp; p++) {
        if (p >= n) { rec[p] = 0; in[p] = 0; in[s->maxp + p] = -1; continue; }
        if (!slab_ready(s, slots[p])) die("experts_early_release: pair %d: slot %d is empty or its W2 is not by columns yet", p, slots[p]);
        if (rows[p] < 0) die("experts_early_release: pair %d: output row %d", p, rows[p]);
        rec[p] = slab_slot_ptr(s, slots[p]);
        in[p] = p;
        in[s->maxp + p] = rows[p];
    }
    // The list of ey_g1. Emptied for a release without inputs too: a ticket of two inputs can be cancelled that way, and its place in
    // the ring still holds the records of an earlier ticket, whose memory may have been given back since.
    u64* gr = (u64*)(in + 2 * s->maxp);
    i32* go = (i32*)(gr + s->maxp);
    for (int q = 0; q < s->maxp; q++) { gr[q] = 0; go[q] = go[s->maxp + q] = -1; }
    if (inputs) {                                            // every record once, as experts_run_y_pair
        int ng = 0;
        for (int p = 0; p < n; p++) {
            const int k = inputs[p];
            if (k < 0 || k > 1) die("experts_early_release: pair %d: input %d", p, k);
            int q = 0;
            while (q < ng && !(gr[q] == rec[p] && go[k * s->maxp + q] < 0)) q++;
            if (q == ng) gr[ng++] = rec[p];
            go[k * s->maxp + q] = rows[p];
            in[p] = 2 * q + k;                               // where ey_g1 leaves the activations
        }
    }
    std::atomic_thread_fence(std::memory_order_release);
    *(volatile u32*)e.host = t;
}
int experts_early_outcome(const ExpertSlab* s, u32 t) {
    if (t == 0 || t > s->early.seq || s->early.seq - t >= (u32)EARLY_RING) die("experts_early_outcome: ticket %u (last %u)", t, s->early.seq);
    const u32 v = *early_res(s, t);
    if (v >> 1 != t) return -1;
    std::atomic_thread_fence(std::memory_order_acquire);
    return (v & 1u) ? 0 : 1;
}

void experts_run_y_pair(ExpertSlab* s, dptr r, int r_stride, dptr Y, int n, const int* slots, const int* inputs, const int* rows, f32 clamp) {
    if (!r || !Y || (r & 3) || (Y & 15)) die("experts_run_y_pair: r must be a 4-byte aligned and Y a 16-byte aligned non-null device pointer");
    if (!(clamp > 0.0f) || !(clamp <= 1024.0f)) die("experts_run_y_pair: clamp = %g must be in (0, 1024]", (double)clamp);
    if (n < 0 || 2 * n > s->maxp) die("experts_run_y_pair: n = %d out of range [0, %d]", n, s->maxp / 2);
    if (n == 0) return;
    if (!slots || !inputs || !rows || r_stride < s->latent) die("experts_run_y_pair: null list, or r_stride = %d", r_stride);
    y_init(s, n, true);
    if (s->cols) turn_slots(s, slots, n);
    // PairListG image: u64 rec[maxp] ; i32 out[2][maxp]
    std::vector<u64> img((size_t)s->maxp * 2, 0);
    u64* rec = img.data();
    i32* out = (i32*)(rec + s->maxp);
    for (int i = 0; i < 2 * s->maxp; i++) out[i] = -1;
    std::vector<int> gslot;
    for (int p = 0; p < n; p++) {
        const int slot = slots[p], in = inputs[p];
        if (slot < 0 || slot >= s->n_slots) die("experts_run_y_pair: pair %d: slot %d out of range [0, %d)", p, slot, s->n_slots);
        if (!s->filled[slot]) die("experts_run_y_pair: pair %d: slot %d was never uploaded", p, slot);
        if (rows[p] < 0 || in < 0 || in > 1) die("experts_run_y_pair: pair %d: input %d, output row %d", p, in, rows[p]);
        size_t q = 0;
        while (q < gslot.size() && !(gslot[q] == slot && out[in * s->maxp + (int)q] < 0)) q++;
        if (q == gslot.size()) { gslot.push_back(slot); rec[q] = slab_slot_ptr(s, slot); }
        out[in * s->maxp + (int)q] = rows[p];
    }
    const u32 ng = (u32)gslot.size();
    f32 tc = 2.0f / clamp;
    const u64 b1 = (u64)s->hidden * (u64)(s->latent / 2 + s->latent / 32);
    void* a1[] = {rec, &r, &r_stride, &s->g, &tc, &clamp};
    kprobe_bytes(ng * b1);
    launch(s->g1, ng * s->gnblk1, 1, 1, 32, 1, 1, 0, a1);
    if (s->cols) {                                           // one entry per (record, input)
        std::vector<u64> cr;
        std::vector<int> ci, co;
        for (u32 q = 0; q < ng; q++)
            for (int k = 0; k < 2; k++) if (out[k * s->maxp + (int)q] >= 0) { cr.push_back(rec[q]); ci.push_back(2 * (int)q + k); co.push_back(out[k * s->maxp + (int)q]); }
        c_phase2(s, Y, (int)cr.size(), cr.data(), ci.data(), co.data());
        return;
    }
    void* a2[] = {rec, &s->g, &Y};
    kprobe_bytes(ng * ((u64)s->rec_bytes - b1));
    launch(s->g2, ng * s->gnblk2, 1, 1, s->yt2, 1, 1, 0, a2);
}

} // namespace nc::gpu
