// linear.cpp — see linear.h. The mat-vec is kernel "C" (the third design measured for it; rationale below).
#include "linear.h"
#include <algorithm>
#include <map>
#include <thread>
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

namespace nc::gpu {

LinearTune linear_tune;

namespace {

const int kMaxB = 4;          // NC_MAX_B of DESIGN.md
const int kMaxCols = 32768;   // one thread per 32 columns, at most 1024 threads per block
const int kMaxNormWidth = 65536;

// ------------------------------------------------------------------------------------------------ mat-vec
// One thread owns one 32-column block of the matrix for R consecutive rows:
//   * its 32*B x values are loaded once and stay in registers;
//   * per row it loads its 32 weights (FP8: 2 x 128 bit + 1 scale byte ; BF16: 4 x 128 bit), so a warp reads one
//     contiguous run of the row (fully coalesced, plain row-major layout);
//   * the 32-term partial dot product (4 independent FMA chains per batch entry) is multiplied by the block scale
//     and reduced inside the warp with shuffles; lane 0 parks the warp sum in shared memory;
//   * after one barrier thread i < R adds the warp sums of row i and writes y (optionally through the activation).
// A launch covers `nb` consecutive 32-column blocks of a matrix that has `nbt` of them per row (W, S and x arrive
// already advanced to the first block of the segment). Normally nb == nbt; rows too wide for one thread block
// (threads x registers exceeds what an SM can hold) are split in column segments, one launch each, and the later
// segments add to y (`accum`). Launches of one stream run in order, so this is deterministic.
// Compile-time: KIND (0 = FP8, 1 = BF16), NBATCH, RU (rows whose loads are issued together), ACT (fused activation).
const char* MV_SRC = R"KS(
typedef unsigned int u32;

// 2^(s-127) as the product of two NORMAL floats: exact for every byte 0..255 (2^-127 and 2^128 are not normal floats)
__device__ __forceinline__ float sc1(u32 s) { return __uint_as_float(((s >> 1) + 64u) << 23); }
__device__ __forceinline__ float sc2(u32 s) { return __uint_as_float(((s - (s >> 1)) + 63u) << 23); }

// E4M3 byte k of word w -> float. Normal codes: bits = sign | (e+120)<<23 | m<<20. For e == 0 the same formula gives
// (1+m/8)*2^-7 and the true value m/8*2^-6 equals 2*f - 2^-6 exactly.
__device__ __forceinline__ float dec(u32 w, int k) {
    u32 b = w >> (8 * k);
    float f = __uint_as_float(((b & 0x7Fu) << 20) + 0x3C000000u);
    f = (b & 0x78u) ? f : fmaf(f, 2.0f, -0.015625f);
    return __uint_as_float(__float_as_uint(f) | ((b & 0x80u) << 24));
}

#define FMA1(f, c, q) for (int bb = 0; bb < NBATCH; ++bb) p[bb][q] = fmaf(f, xr[bb][c], p[bb][q]);
#if KIND == 0
#define NLD 2      // 128-bit loads per thread per row
#define BPT 32     // weight bytes per thread per row
#define WORD(w, c) { float f0 = dec(w, 0), f1 = dec(w, 1), f2 = dec(w, 2), f3 = dec(w, 3); \
                     FMA1(f0, (c), 0) FMA1(f1, (c) + 1, 1) FMA1(f2, (c) + 2, 2) FMA1(f3, (c) + 3, 3) }
#define BLK(q) { WORD(q[0].x, 0) WORD(q[0].y, 4) WORD(q[0].z, 8) WORD(q[0].w, 12) \
                 WORD(q[1].x, 16) WORD(q[1].y, 20) WORD(q[1].z, 24) WORD(q[1].w, 28) }
#else
#define NLD 4
#define BPT 64
// one 32-bit word = two bf16 weights (little endian): float bits = u16 << 16
#define PAIR(w, c, q) { float f0 = __uint_as_float((w) << 16), f1 = __uint_as_float((w) & 0xFFFF0000u); \
                        FMA1(f0, (c), (q)) FMA1(f1, (c) + 1, (q) + 1) }
#define QUAD(v, c) { PAIR(v.x, (c), 0) PAIR(v.y, (c) + 2, 2) PAIR(v.z, (c) + 4, 0) PAIR(v.w, (c) + 6, 2) }
#define BLK(q) { QUAD(q[0], 0) QUAD(q[1], 8) QUAD(q[2], 16) QUAD(q[3], 24) }
#endif
#define PSUM(bb) ((p[bb][0] + p[bb][1]) + (p[bb][2] + p[bb][3]))

extern "C" __global__ void mv(const unsigned char* __restrict__ W, const unsigned char* __restrict__ S,
                              const float* __restrict__ x, float* __restrict__ y, int rows, int nb, int nbt, int R,
                              int accum, float clampv) {
    extern __shared__ float red[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    const size_t cols = (size_t)nbt * 32;
    const bool active = tid < nb;
    float xr[NBATCH][32];
    for (int bb = 0; bb < NBATCH; ++bb) {
        if (active) {
            const float4* xp = (const float4*)(x + (size_t)bb * cols + 32 * (size_t)tid);
            for (int i = 0; i < 8; ++i) { float4 v = xp[i]; xr[bb][4 * i] = v.x; xr[bb][4 * i + 1] = v.y; xr[bb][4 * i + 2] = v.z; xr[bb][4 * i + 3] = v.w; }
        } else {
            for (int i = 0; i < 32; ++i) xr[bb][i] = 0.f;
        }
    }
    const int r0 = blockIdx.x * R;
    const int rn = min(R, rows - r0);
    const size_t rowbytes = (size_t)nbt * BPT;
    for (int rl = 0; rl < rn; rl += RU) {
        // issue the loads of RU rows before consuming any of them (more bytes in flight per warp)
        uint4 wq[RU][NLD]; u32 ws[RU];
        if (active) {
            for (int u = 0; u < RU; ++u) {
                const size_t row = (size_t)(r0 + min(rl + u, rn - 1));
                const uint4* q = (const uint4*)(W + row * rowbytes + (size_t)BPT * tid);
                for (int i = 0; i < NLD; ++i) wq[u][i] = q[i];
#if KIND == 0
                ws[u] = S[row * nbt + tid];
#else
                ws[u] = 0u;
#endif
            }
        }
        for (int u = 0; u < RU; ++u) {
            float v[NBATCH];
            for (int bb = 0; bb < NBATCH; ++bb) v[bb] = 0.f;
            if (active) {
                float p[NBATCH][4];
                for (int bb = 0; bb < NBATCH; ++bb) p[bb][0] = p[bb][1] = p[bb][2] = p[bb][3] = 0.f;
                BLK(wq[u])
#if KIND == 0
                const float f1 = sc1(ws[u]), f2 = sc2(ws[u]);
                for (int bb = 0; bb < NBATCH; ++bb) v[bb] = PSUM(bb) * f1 * f2;
#else
                for (int bb = 0; bb < NBATCH; ++bb) v[bb] = PSUM(bb);
#endif
            }
            for (int bb = 0; bb < NBATCH; ++bb) {
                float t = v[bb];
                for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
                if (lane == 0 && rl + u < rn) red[(bb * R + rl + u) * nw + warp] = t;
            }
        }
    }
    __syncthreads();
    if (tid < rn) {
        for (int bb = 0; bb < NBATCH; ++bb) {
            float t = 0.f;
            for (int k = 0; k < nw; ++k) t += red[(bb * R + tid) * nw + k];
            const size_t yi = (size_t)bb * rows + r0 + tid;
            if (accum) t += y[yi];
#if ACT
            const float c = clampv * tanhf(t / clampv);
            t = t > 0.f ? c * c : 0.f;
#endif
            y[yi] = t;
        }
    }
}
)KS";

// ------------------------------------------------------------------------------------------------ packed-12 mat-vec
// Kernel C on the p12 layout (linear.h). Thread tid owns block tb = tb0 + tid of every row of its thread block; per
// row it loads 2 x 128 bit of sign|mantissa bytes, 1 x 128 bit of delta nibbles and the exponent byte (three
// contiguous warp-wide runs). Column c of the block is decoded with a byte permute, an AND, a shift/AND and a 3-input
// add, and goes to FMA chain c & 3 in increasing column order: the same chains, order and warp tree as the BF16
// kernel, so a row without exceptions gives the identical fp32 result. A block holding a delta-15 nibble (detected
// on the 128-bit nibble word) takes the variant that decodes those weights as +0. The thread that writes y[row]
// adds the row's exception entries (fp32 fma, increasing column) after the warp sums; only the launch that covers
// the first column segment does that (FIRST), so a row split in segments counts them once.
const char* MVP_SRC = R"KS(
typedef unsigned int u32;
template <int I> __device__ __forceinline__ u32 smb(u32 mw) { return __byte_perm(mw, 0u, 0x44u | (I << 8) | (I << 12)) & 0x807F0000u; }
template <int P> __device__ __forceinline__ u32 dsh(u32 nw) {
    if constexpr (P <= 5) return (nw << (23 - 4 * P)) & 0x07800000u;
    else return (nw >> (4 * P - 23)) & 0x07800000u;
}
template <int P> __device__ __forceinline__ bool isx(u32 nw) { return ((nw >> (4 * P)) & 15u) == 15u; }
__device__ __forceinline__ u32 nib15(u32 v) { v &= v >> 1; v &= v >> 2; return v; }   // bit 4k set iff nibble k == 15

#define FMA1(f, c, q) for (int bb = 0; bb < NBATCH; ++bb) p[bb][q] = fmaf(f, xr[bb][c], p[bb][q]);
#define DF(mw, nw, c) __uint_as_float(smb<(c) & 3>(mw) + Eb - dsh<(c) & 7>(nw))
#define DS(mw, nw, c) __uint_as_float(isx<(c) & 7>(nw) ? 0u : smb<(c) & 3>(mw) + Eb - dsh<(c) & 7>(nw))
#define W4(D, mw, nw, c) { const float f0 = D(mw, nw, (c)), f1 = D(mw, nw, (c) + 1), f2 = D(mw, nw, (c) + 2), f3 = D(mw, nw, (c) + 3); \
                           FMA1(f0, (c), 0) FMA1(f1, (c) + 1, 1) FMA1(f2, (c) + 2, 2) FMA1(f3, (c) + 3, 3) }
#define BLKP(D, a, b, n) { W4(D, a.x, n.x, 0) W4(D, a.y, n.x, 4) W4(D, a.z, n.y, 8) W4(D, a.w, n.y, 12) \
                           W4(D, b.x, n.z, 16) W4(D, b.y, n.z, 20) W4(D, b.z, n.w, 24) W4(D, b.w, n.w, 28) }
#define PSUM(bb) ((p[bb][0] + p[bb][1]) + (p[bb][2] + p[bb][3]))

extern "C" __global__ void mvp(const unsigned char* __restrict__ W, const u32* __restrict__ XP, const u32* __restrict__ XE,
                               const float* __restrict__ x, float* __restrict__ y, int rows, int nb, int nbt, int tb0,
                               int rb, int R, int accum, float clampv) {
    extern __shared__ float red[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    const size_t cols = (size_t)nbt * 32;
    const bool active = tid < nb;
    const size_t tb = (size_t)tb0 + tid;
    float xr[NBATCH][32];
    for (int bb = 0; bb < NBATCH; ++bb) {
        if (active) {
            const float4* xp = (const float4*)(x + (size_t)bb * cols + 32 * tb);
            for (int i = 0; i < 8; ++i) { float4 v = xp[i]; xr[bb][4 * i] = v.x; xr[bb][4 * i + 1] = v.y; xr[bb][4 * i + 2] = v.z; xr[bb][4 * i + 3] = v.w; }
        } else {
            for (int i = 0; i < 32; ++i) xr[bb][i] = 0.f;
        }
    }
    const int r0 = blockIdx.x * R;
    const int rn = min(R, rows - r0);
    u32 e0 = 0, e1 = 0;
    if (XP && tid < rn) { e0 = XP[r0 + tid]; e1 = XP[r0 + tid + 1]; }     // consumed at the end: latency hidden
#if XPRE
    u32 en0 = 0; float xp0[NBATCH];
    if (e1 > e0) { en0 = XE[e0]; for (int bb = 0; bb < NBATCH; ++bb) xp0[bb] = x[(size_t)bb * cols + (en0 >> 16)]; }
#endif
    const unsigned char* Wm = W + 32 * tb;
    const unsigned char* Wn = W + cols + 16 * tb;
    const unsigned char* We = W + cols + cols / 2 + tb;
    for (int rl = 0; rl < rn; rl += RU) {
        uint4 wa[RU], wb[RU], wn[RU]; u32 we[RU];
        if (active) {
            for (int u = 0; u < RU; ++u) {
                const size_t off = (size_t)(r0 + min(rl + u, rn - 1)) * (size_t)rb;
                wa[u] = *(const uint4*)(Wm + off);
                wb[u] = *(const uint4*)(Wm + off + 16);
                wn[u] = *(const uint4*)(Wn + off);
                we[u] = We[off];
            }
        }
        for (int u = 0; u < RU; ++u) {
            float v[NBATCH];
            for (int bb = 0; bb < NBATCH; ++bb) v[bb] = 0.f;
            if (active) {
                float p[NBATCH][4];
                for (int bb = 0; bb < NBATCH; ++bb) p[bb][0] = p[bb][1] = p[bb][2] = p[bb][3] = 0.f;
                const u32 Eb = we[u] << 23;
                const u32 hx = (nib15(wn[u].x) | nib15(wn[u].y) | nib15(wn[u].z) | nib15(wn[u].w)) & 0x11111111u;
                if (hx) BLKP(DS, wa[u], wb[u], wn[u])
                else BLKP(DF, wa[u], wb[u], wn[u])
                for (int bb = 0; bb < NBATCH; ++bb) v[bb] = PSUM(bb);
            }
            for (int bb = 0; bb < NBATCH; ++bb) {
                float t = v[bb];
                for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
                if (lane == 0 && rl + u < rn) red[(bb * R + rl + u) * nw + warp] = t;
            }
        }
    }
    __syncthreads();
    if (tid < rn) {
        float t[NBATCH];
        for (int bb = 0; bb < NBATCH; ++bb) {
            t[bb] = 0.f;
            for (int k = 0; k < nw; ++k) t[bb] += red[(bb * R + tid) * nw + k];
        }
#if XPRE
        if (e1 > e0) { const float w = __uint_as_float(en0 << 16); for (int bb = 0; bb < NBATCH; ++bb) t[bb] = fmaf(w, xp0[bb], t[bb]); ++e0; }
#endif
        for (u32 e = e0; e < e1; ++e) {
            const u32 en = XE[e];
            const float w = __uint_as_float(en << 16);
            const size_t c = en >> 16;
            for (int bb = 0; bb < NBATCH; ++bb) t[bb] = fmaf(w, x[(size_t)bb * cols + c], t[bb]);
        }
        for (int bb = 0; bb < NBATCH; ++bb) {
            const size_t yi = (size_t)bb * rows + r0 + tid;
            float s = t[bb];
            if (accum) s += y[yi];
#if ACT
            const float c = clampv * tanhf(s / clampv);
            s = s > 0.f ? c * c : 0.f;
#endif
            y[yi] = s;
        }
    }
}
// benchmark-only alternative (linear_tune.p12_variant = 2): the exceptions added by a second launch, one thread per row
extern "C" __global__ void mvx(const u32* __restrict__ XP, const u32* __restrict__ XE, const float* __restrict__ x, float* __restrict__ y,
                               int rows, int cols) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    for (u32 e = XP[r]; e < XP[r + 1]; ++e) {
        const u32 en = XE[e];
        const float w = __uint_as_float(en << 16);
        for (int bb = 0; bb < NBATCH; ++bb) y[(size_t)bb * rows + r] = fmaf(w, x[(size_t)bb * cols + (en >> 16)], y[(size_t)bb * rows + r]);
    }
}
)KS";

// ------------------------------------------------------------------------------------------------ residual pass
// One thread block per batch row; thread t owns channels t, t+T, t+2T, ... (PER of them, compile-time).
// All loads are issued first, then the write, the read mixes (kept in registers), the sum of squares (warp shuffle
// tree, then a second tree over the warp sums in warp 0), and finally the normalised outputs.
// Compile-time: NU = number of update vectors (0 = no write), NR = number of reads, PER = channels per thread.
const char* RES_SRC = R"KS(
#define WARPSUM(t) for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
extern "C" __global__ void resid(float* __restrict__ S, const float* __restrict__ u, const float* __restrict__ u2,
                                 float* __restrict__ o1, const float* g1, float* __restrict__ o2, const float* g2,
                                 int H, float eps,
                                 float w0, float w1, float w2, float h0, float h1, float h2,
                                 float a0, float a1, float a2, float b0, float b1, float b2) {
    const int tid = threadIdx.x, T = blockDim.x;
    const size_t offH = (size_t)blockIdx.x * H;
    float* Sb = S + 3 * offH;
    float s0[PER], s1[PER], s2[PER];
#if NU >= 1
    float d[PER];
#endif
#if NR >= 1
    float m1[PER], q1[PER];
#endif
#if NR >= 2
    float m2[PER], q2[PER];
#endif
    for (int k = 0; k < PER; ++k) {
        const int c = tid + k * T;
        if (c < H) {
            s0[k] = Sb[c]; s1[k] = Sb[(size_t)H + c]; s2[k] = Sb[2 * (size_t)H + c];
#if NU >= 1
            d[k] = u[offH + c];
#endif
#if NU >= 2
            d[k] += u2[offH + c];
#endif
#if NR >= 1
            q1[k] = g1 ? g1[c] : 1.0f;
#endif
#if NR >= 2
            q2[k] = g2 ? g2[c] : 1.0f;
#endif
        } else {
            s0[k] = s1[k] = s2[k] = 0.f;
#if NU >= 1
            d[k] = 0.f;
#endif
#if NR >= 1
            q1[k] = 0.f;
#endif
#if NR >= 2
            q2[k] = 0.f;
#endif
        }
    }
#if NR >= 1
    float ss1 = 0.f;
#endif
#if NR >= 2
    float ss2 = 0.f;
#endif
    for (int k = 0; k < PER; ++k) {
        const int c = tid + k * T;
#if NU >= 1
        s0[k] = fmaf(d[k], w0, s0[k] * h0);
        s1[k] = fmaf(d[k], w1, s1[k] * h1);
        s2[k] = fmaf(d[k], w2, s2[k] * h2);
        if (c < H) { Sb[c] = s0[k]; Sb[(size_t)H + c] = s1[k]; Sb[2 * (size_t)H + c] = s2[k]; }
#endif
#if NR >= 1
        m1[k] = fmaf(a2, s2[k], fmaf(a1, s1[k], a0 * s0[k]));
        ss1 = fmaf(m1[k], m1[k], ss1);
#endif
#if NR >= 2
        m2[k] = fmaf(b2, s2[k], fmaf(b1, s1[k], b0 * s0[k]));
        ss2 = fmaf(m2[k], m2[k], ss2);
#endif
    }
#if NR >= 1
    __shared__ float red[2][32];
    __shared__ float tot[2];
    const int lane = tid & 31, warp = tid >> 5, nw = T >> 5;
    WARPSUM(ss1)
#if NR >= 2
    WARPSUM(ss2)
#endif
    if (lane == 0) {
        red[0][warp] = ss1;
#if NR >= 2
        red[1][warp] = ss2;
#endif
    }
    __syncthreads();
    if (warp == 0) {
        float t1 = lane < nw ? red[0][lane] : 0.f;
        WARPSUM(t1)
#if NR >= 2
        float t2 = lane < nw ? red[1][lane] : 0.f;
        WARPSUM(t2)
#endif
        if (lane == 0) {
            tot[0] = t1;
#if NR >= 2
            tot[1] = t2;
#endif
        }
    }
    __syncthreads();
    const float k1 = 1.0f / sqrtf(tot[0] / (float)H + eps);
#if NR >= 2
    const float k2 = 1.0f / sqrtf(tot[1] / (float)H + eps);
#endif
    for (int k = 0; k < PER; ++k) {
        const int c = tid + k * T;
        if (c < H) {
            o1[offH + c] = m1[k] * k1 * q1[k];
#if NR >= 2
            o2[offH + c] = m2[k] * k2 * q2[k];
#endif
        }
    }
#endif
}
)KS";

// RMSNorm of B rows of width n: one block per row, same reduction as the residual kernel. x and y may alias.
const char* NORM_SRC = R"KS(
#define WARPSUM(t) for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
extern "C" __global__ void rmsn(const float* x, const float* g, float* y, int n, float eps) {
    __shared__ float red[32];
    __shared__ float tot;
    const int tid = threadIdx.x, T = blockDim.x, lane = tid & 31, warp = tid >> 5, nw = T >> 5;
    const size_t off = (size_t)blockIdx.x * n;
    float v[PER], q[PER];
    for (int k = 0; k < PER; ++k) {
        const int c = tid + k * T;
        if (c < n) { v[k] = x[off + c]; q[k] = g ? g[c] : 1.0f; }
        else { v[k] = 0.f; q[k] = 0.f; }
    }
    float ss = 0.f;
    for (int k = 0; k < PER; ++k) ss = fmaf(v[k], v[k], ss);
    WARPSUM(ss)
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float t = lane < nw ? red[lane] : 0.f;
        WARPSUM(t)
        if (lane == 0) tot = t;
    }
    __syncthreads();
    const float kk = 1.0f / sqrtf(tot / (float)n + eps);
    for (int k = 0; k < PER; ++k) {
        const int c = tid + k * T;
        if (c < n) y[off + c] = v[k] * kk * q[k];
    }
}
)KS";

const char* ELT_SRC = R"KS(
extern "C" __global__ void act(float* v, int n, float c) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { const float a = v[i]; const float t = c * tanhf(a / c); v[i] = a > 0.f ? t * t : 0.f; }
}
extern "C" __global__ void sinit(float* S, const float* e, int H) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < H) { const size_t bs = blockIdx.y; S[bs * H + c] = e[(bs / 3) * H + c]; }
}
extern "C" __global__ void add2(const float* a, const float* b, float* y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a[i] + b[i];
}
)KS";

// ------------------------------------------------------------------------------------------------ kernel caches
// cuda.h has no accessor for function attributes; the driver is already loaded by gpu::init(), so ask it directly.
// Attribute 0 = CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK ("beyond which a launch of the function would fail": it
// accounts for the registers the compiled kernel uses), 4 = CU_FUNC_ATTRIBUTE_NUM_REGS.
int func_attr(Fn f, int attr) {
    typedef int(__stdcall* GetAttr)(int*, int, void*);
    static GetAttr get = nullptr;
    if (!get) {
        HMODULE h = GetModuleHandleA("nvcuda.dll");
        if (!h) die("linear: nvcuda.dll is not loaded (gpu::init() not called?)");
        get = (GetAttr)(void*)GetProcAddress(h, "cuFuncGetAttribute");
        if (!get) die("linear: cuFuncGetAttribute not found in nvcuda.dll");
    }
    int v = 0;
    const int r = get(&v, attr, f);
    if (r) die("linear: cuFuncGetAttribute(%d) failed with CUDA error %d", attr, r);
    return v;
}
struct KFn { Fn f = nullptr; int max_threads = 0, regs = 0; };
KFn make_kfn(Module* m, const char* entry) {
    KFn k;
    k.f = function(m, entry);
    k.max_threads = std::min(1024, func_attr(k.f, 0)) / 32 * 32;
    k.regs = func_attr(k.f, 4);
    if (k.max_threads < 32) die("linear: kernel %s cannot be launched with a full warp (%d registers)", entry, k.regs);
    return k;
}

// What bounds the number of thread blocks that run at the same time (used by mv_geom).
struct DevInfo { int n_sm = 70, regs_per_sm = 65536, threads_per_sm = 1536; };
const DevInfo& dev_info() {
    static DevInfo d;
    static bool done = false;
    if (!done) {
        done = true;
        typedef int(__stdcall* DevGet)(int*, int);
        typedef int(__stdcall* DevAttr)(int*, int, int);
        HMODULE h = GetModuleHandleA("nvcuda.dll");
        DevGet dg = h ? (DevGet)(void*)GetProcAddress(h, "cuDeviceGet") : nullptr;
        DevAttr da = h ? (DevAttr)(void*)GetProcAddress(h, "cuDeviceGetAttribute") : nullptr;
        int dev = 0, v = 0;
        if (dg && da && dg(&dev, 0) == 0) {      // device 0, as gpu::init()
            if (da(&v, 16 /*CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT*/, dev) == 0 && v >= 1 && v <= 4096) d.n_sm = v;
            if (da(&v, 12 /*CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK*/, dev) == 0 && v >= 8192) d.regs_per_sm = v;
        }
    }
    return d;
}

KFn g_mv[2][kMaxB + 1][3][2];                // [kind][B][RU][act]
const KFn& mv_fn(MatKind kind, int B, int ru, bool act) {
    const int k = kind == MatKind::FP8 ? 0 : 1;
    KFn& f = g_mv[k][B][ru][act ? 1 : 0];
    if (!f.f) {
        Module* m = compile(strf("mv_%s_b%d_u%d%s", k ? "bf16" : "fp8", B, ru, act ? "_act" : "").c_str(), MV_SRC,
                            {strf("KIND=%d", k), strf("NBATCH=%d", B), strf("RU=%d", ru), strf("ACT=%d", act ? 1 : 0)});
        f = make_kfn(m, "mv");
    }
    return f;
}

KFn g_mvp[kMaxB + 1][3][2][2];               // packed-12 kernel: [B][RU][act][prefetch variant]
Fn g_mvx[kMaxB + 1];                         // benchmark-only separate exception kernel
const KFn& mvp_fn(int B, int ru, bool act, bool xpre = false) {
    KFn& f = g_mvp[B][ru][act ? 1 : 0][xpre ? 1 : 0];
    if (!f.f) {
        Module* m = compile(strf("mvp12_b%d_u%d%s%s", B, ru, act ? "_act" : "", xpre ? "_xpre" : "").c_str(), MVP_SRC,
                            {strf("NBATCH=%d", B), strf("RU=%d", ru), strf("ACT=%d", act ? 1 : 0), strf("XPRE=%d", xpre ? 1 : 0)});
        f = make_kfn(m, "mvp");
        if (!g_mvx[B]) g_mvx[B] = function(m, "mvx");
    }
    return f;
}

const char* kind_name(MatKind k);

// ---- packed-12 registry: everything about a packed matrix that does not fit in Mat, keyed by its row-data pointer
struct P12Info { int rows, cols; size_t rb; dptr w, tab, ent; size_t n_exc, wbytes, tbytes; };
std::map<dptr, P12Info> g_p12;
// initial value: environment variable NC_PACK12=1 (lets the unchanged engine binary be validated with packing on)
bool g_pack12 = [] { const char* e = getenv("NC_PACK12"); return e && !strcmp(e, "1"); }();
P12Stats g_p12_stats;

// Returns the registry entry of a packed matrix (or a row-prefix view of one), null for a plain matrix; dies on a Mat
// that points INTO a packed allocation without being such a view (it would be read with the wrong layout).
const P12Info* p12_find(const Mat& W, const char* who) {
    if (g_p12.empty()) {
        if (W.kind == MatKind::BF16 && W.s) die("%s: BF16 matrix %d x %d with s != 0 but no packed matrix exists (hand-built Mat?)", who, W.rows, W.cols);
        return nullptr;
    }
    auto it = g_p12.upper_bound(W.w);
    const P12Info* in = nullptr;
    if (it != g_p12.begin()) {
        --it;
        if (W.w >= it->first && W.w < it->first + it->second.wbytes) in = &it->second;
    }
    if (W.kind == MatKind::BF16 && W.s) {
        if (!in || W.w != in->w || W.s != in->tab)
            die("%s: BF16 matrix %d x %d with s != 0 is neither a packed matrix nor a row-prefix view of one (w = 0x%llx, s = 0x%llx)", who, W.rows, W.cols, W.w, W.s);
        if (W.cols != in->cols || W.rows > in->rows)
            die("%s: view %d x %d of a packed %d x %d matrix: only row-prefix views with the same cols are supported", who, W.rows, W.cols, in->rows, in->cols);
        return in;
    }
    if (in) die("%s: %s matrix %d x %d at w = 0x%llx lies inside the packed matrix at 0x%llx without being a row-prefix view of it (s must be copied too)",
                who, kind_name(W.kind), W.rows, W.cols, W.w, in->w);
    return nullptr;
}

// ---- host packing / verification (independent code paths; see linear.h for the format)
template <class F> void par_ranges(int n, int nt, F f) {    // f(thread, begin, end): nt contiguous ranges
    nt = std::max(1, std::min(nt, n));
    if (nt == 1) { f(0, 0, n); return; }
    std::vector<std::thread> th;
    for (int t = 1; t < nt; t++) th.emplace_back([&, t] { f(t, (int)((long long)n * t / nt), (int)((long long)n * (t + 1) / nt)); });
    f(0, 0, (int)((long long)n / nt));
    for (auto& t : th) t.join();
}
int host_threads() { static int n = std::max(1, std::min(16, (int)std::thread::hardware_concurrency())); return n; }

// one 32-column block: q = 32 bf16 words; writes 32 sign|mantissa bytes, 16 nibble bytes, the exponent byte;
// appends the exceptions (column c0 + k) to ent. Returns the number of exceptions.
inline u32 pack_block(const u16* q, int c0, u8* dm, u8* dn, u8* de, std::vector<u32>& ent) {
    int e[32];
    int emax = 0;
    for (int k = 0; k < 32; k++) { e[k] = (q[k] >> 7) & 0xFF; if (e[k] == 255) e[k] = 0; emax = std::max(emax, e[k]); }   // 0 = not normal
    int E = emax;
    if (emax > 0) {
        bool narrow = true;
        for (int k = 0; k < 32; k++) narrow &= !(e[k] != 0 && e[k] < emax - 14);
        if (!narrow) {                       // rare: the 15-binade window that keeps the most weights regular
            int best = -1;
            for (int i = 0; i < 32; i++) {
                if (!e[i]) continue;
                int n = 0;
                for (int k = 0; k < 32; k++) n += e[k] != 0 && e[k] <= e[i] && e[k] >= e[i] - 14;
                if (n > best || (n == best && e[i] > E)) { best = n; E = e[i]; }
            }
        }
    }
    u8 nib[32];
    u32 nx = 0;
    for (int k = 0; k < 32; k++) {
        const int d = E - e[k];
        if (e[k] != 0 && d >= 0 && d <= 14) { dm[k] = (u8)(((q[k] >> 8) & 0x80) | (q[k] & 0x7F)); nib[k] = (u8)d; }
        else { dm[k] = 0; nib[k] = 15; ent.push_back(((u32)(c0 + k) << 16) | q[k]); nx++; }
    }
    for (int k = 0; k < 16; k++) dn[k] = (u8)(nib[2 * k] | (nib[2 * k + 1] << 4));
    *de = (u8)E;
    return nx;
}
// rows [0, n) of w (stride cols) into d (stride rb); cnt[r] = exceptions of row r; entries appended to ent
void pack_rows(const u16* w, int cols, size_t rb, int n, u8* d, u32* cnt, std::vector<u32>& ent) {
    const int nb = cols / 32;
    for (int r = 0; r < n; r++) {
        const u16* q = w + (size_t)r * cols;
        u8* dr = d + (size_t)r * rb;
        u32 c = 0;
        for (int j = 0; j < nb; j++) c += pack_block(q + 32 * j, 32 * j, dr + 32 * j, dr + cols + 16 * j, dr + cols + cols / 2 + j, ent);
        const size_t used = (size_t)cols + cols / 2 + nb;
        memset(dr + used, 0, rb - used);
        cnt[r] = c;
    }
}
// Independent decoder: rows [r0, r1) of a packed buffer (row r at d + (r - dr0) * rb), exceptions rowptr[r] (absolute
// row index r) into ent. Decodes every weight exactly as the GPU kernel does and compares the fp32 bit pattern with
// the source; for delta 15 the next entry of the row must be (this column, the source bits). Returns false and
// fills the message on the first difference.
bool verify_rows(const u16* w, int cols, size_t rb, int r0, int r1, int dr0, const u8* d, const u32* rowptr, const u32* ent,
                 size_t n_ent, std::string* msg) {
    const int nb = cols / 32;
    for (int r = r0; r < r1; r++) {
        const u16* q = w + (size_t)(r - dr0) * cols;
        const u8* dm = d + (size_t)(r - dr0) * rb;
        const u8* dn = dm + cols;
        const u8* de = dm + cols + cols / 2;
        u32 p = rowptr[r];
        const u32 pe = rowptr[r + 1];
        if (pe < p || pe > n_ent) { *msg = strf("row %d: exception range [%u, %u) invalid (%zu entries)", r, p, pe, n_ent); return false; }
        for (int j = 0; j < nb; j++) {
            const u32 Eb = (u32)de[j] << 23;
            const u8* qn = dn + 16 * j;
            bool any15 = false;
            for (int k = 0; k < 16; k++) any15 |= (qn[k] & 0x0F) == 0x0F || (qn[k] & 0xF0) == 0xF0;
            const u8* qm = dm + 32 * j;
            const u16* qq = q + 32 * j;
            if (!any15) {
                u32 acc = 0;
                for (int k = 0; k < 32; k++) {
                    const u32 b = qm[k], n = (qn[k >> 1] >> ((k & 1) * 4)) & 15u;
                    const u32 bits = (((b & 0x80u) << 24) | ((b & 0x7Fu) << 16)) + Eb - (n << 23);
                    acc |= bits ^ ((u32)qq[k] << 16);
                }
                if (!acc) continue;
            }
            for (int k = 0; k < 32; k++) {
                const int c = 32 * j + k;
                const u32 b = qm[k], n = (qn[k >> 1] >> ((k & 1) * 4)) & 15u;
                if (n == 15) {
                    if (p >= pe) { *msg = strf("row %d col %d: delta 15 but the row's exception list is exhausted (source 0x%04x)", r, c, qq[k]); return false; }
                    const u32 en = ent[p];
                    if ((int)(en >> 16) != c || (u16)en != qq[k]) {
                        *msg = strf("row %d col %d: exception entry %u is (col %u, 0x%04x), expected (col %d, 0x%04x)", r, c, p, en >> 16, en & 0xFFFF, c, qq[k]);
                        return false;
                    }
                    p++;
                } else {
                    const u32 bits = (((b & 0x80u) << 24) | ((b & 0x7Fu) << 16)) + Eb - (n << 23);
                    if (bits != ((u32)qq[k] << 16)) {
                        *msg = strf("row %d col %d: decodes to fp32 bits 0x%08x, source bf16 0x%04x (byte 0x%02x, delta %u, block exponent %u)", r, c, bits, qq[k], b, n, Eb >> 23);
                        return false;
                    }
                }
            }
        }
        if (p != pe) { *msg = strf("row %d: %u exception entries left over (first: col %u)", r, pe - p, ent[p] >> 16); return false; }
    }
    return true;
}

// TEST ONLY (linear_tune.p12_fault): corrupt the packed chunk in the way selected by `fault` (before the verification)
void inject_fault(int fault, int cols, size_t rb, int n, u8* d, std::vector<u32>& rowptr, int r0, std::vector<u32>& ent) {
    auto nib = [&](int r, int c) -> u32 { return (d[(size_t)r * rb + cols + c / 2] >> ((c & 1) * 4)) & 15u; };
    auto set_nib = [&](int r, int c, u32 v) { u8& b = d[(size_t)r * rb + cols + c / 2]; b = (u8)((b & ~(15u << ((c & 1) * 4))) | (v << ((c & 1) * 4))); };
    int rr = -1, cc = -1;          // first regular weight of the chunk
    for (int r = 0; r < n && rr < 0; r++) for (int c = 0; c < cols; c++) if (nib(r, c) != 15) { rr = r; cc = c; break; }
    const size_t ne = rowptr[r0 + n] - rowptr[r0];
    switch (fault) {
        case 1: if (rr < 0) die("p12 fault 1: no regular weight"); d[(size_t)rr * rb + cc] ^= 0x01; break;
        case 2: if (rr < 0) die("p12 fault 2: no regular weight"); set_nib(rr, cc, (nib(rr, cc) + 1) % 15); break;
        case 3: if (rr < 0) die("p12 fault 3: no regular weight"); d[(size_t)rr * rb + cols + cols / 2 + cc / 32] += 1; break;
        case 4: if (!ne) die("p12 fault 4 needs an exception in the first chunk"); ent[rowptr[r0]] ^= 0x0001; break;
        case 5: if (!ne) die("p12 fault 5 needs an exception in the first chunk"); ent[rowptr[r0]] += 1u << 16; break;
        case 6: {
            if (!ne) die("p12 fault 6 needs an exception in the first chunk");
            const u32 k = rowptr[r0];
            int row = r0;
            while (rowptr[row + 1] <= k) row++;
            ent.erase(ent.begin() + k);
            for (int i = row + 1; i <= r0 + n; i++) rowptr[(size_t)i]--;
            break;
        }
        case 7: if (rr < 0) die("p12 fault 7: no regular weight"); set_nib(rr, cc, 15); break;
        default: die("linear_tune.p12_fault = %d unknown", fault);
    }
}

// Packs + verifies + uploads a BF16 matrix in row chunks. Returns false (nothing allocated) if the exception fraction
// exceeds linear_tune.p12_max_exc.
bool p12_upload(const HostMat& h, Mat& m) {
    Timer t_all;
    const int rows = h.rows, cols = h.cols, nt = host_threads();
    const size_t rb = p12_row_bytes(cols);
    const u16* w = (const u16*)h.w.data();
    const double max_exc = linear_tune.p12_max_exc * (double)rows * (double)cols;
    const int chunk = std::max(1, std::min(rows, (int)(((size_t)48 << 20) / rb)));
    std::vector<u8> buf((size_t)chunk * rb);
    std::vector<u32> rowptr((size_t)rows + 1, 0), ent, cnt((size_t)chunk);
    std::vector<std::vector<u32>> tent((size_t)nt);
    std::vector<std::string> msg((size_t)nt);
    std::vector<char> bad((size_t)nt);
    const dptr dw = alloc((size_t)rows * rb + 64);
    double tp = 0, tv = 0;
    for (int r0 = 0; r0 < rows; r0 += chunk) {
        const int n = std::min(chunk, rows - r0);
        Timer t;
        // every list, not only those of the threads that run: par_ranges uses min(nt, n) threads, so a last chunk with
        // fewer rows than threads would otherwise append the previous chunk's entries of the idle threads again
        for (auto& v : tent) v.clear();
        par_ranges(n, nt, [&](int ti, int a, int b) {
            pack_rows(w + (size_t)(r0 + a) * cols, cols, rb, b - a, buf.data() + (size_t)a * rb, cnt.data() + a, tent[(size_t)ti]);
        });
        for (int i = 0; i < n; i++) rowptr[(size_t)r0 + i + 1] = rowptr[(size_t)r0 + i] + cnt[(size_t)i];
        for (auto& v : tent) ent.insert(ent.end(), v.begin(), v.end());
        if (rowptr[(size_t)r0 + n] != ent.size()) die("mat_upload(p12): internal error: %u exceptions counted, %zu stored", rowptr[(size_t)r0 + n], ent.size());
        tp += t.sec();
        if ((double)ent.size() > max_exc) { release(dw); g_p12_stats.pack_s += tp; return false; }
        if (linear_tune.p12_fault && r0 == 0) inject_fault(linear_tune.p12_fault, cols, rb, n, buf.data(), rowptr, r0, ent);
        t.reset();
        std::fill(bad.begin(), bad.end(), 0);
        par_ranges(n, nt, [&](int ti, int a, int b) {
            bad[(size_t)ti] = !verify_rows(w + (size_t)r0 * cols, cols, rb, r0 + a, r0 + b, r0, buf.data(), rowptr.data(), ent.data(), ent.size(), &msg[(size_t)ti]);
        });
        tv += t.sec();
        for (int i = 0; i < nt; i++)
            if (bad[(size_t)i]) die("mat_upload(p12): packed %d x %d BF16 matrix does not decode to its source: %s", rows, cols, msg[(size_t)i].c_str());
        upload(dw + (size_t)r0 * rb, buf.data(), (size_t)n * rb);
    }
    if (ent.size() >= ((size_t)1 << 32)) die("mat_upload(p12): %zu exceptions", ent.size());
    const size_t tbytes = 4 * ((size_t)rows + 1 + ent.size());
    const dptr tab = alloc(tbytes + 64);
    upload(tab, rowptr.data(), 4 * ((size_t)rows + 1));
    if (!ent.empty()) upload(tab + 4 * ((size_t)rows + 1), ent.data(), 4 * ent.size());
    m.kind = MatKind::BF16; m.rows = rows; m.cols = cols; m.w = dw; m.s = tab;
    g_p12[dw] = P12Info{rows, cols, rb, dw, tab, tab + 4 * ((size_t)rows + 1), ent.size(), (size_t)rows * rb + 64, tbytes + 64};
    g_p12_stats.mats++;
    g_p12_stats.weights += (long long)rows * cols;
    g_p12_stats.exceptions += (long long)ent.size();
    g_p12_stats.pack_s += tp;
    g_p12_stats.verify_s += tv;
    g_p12_stats.wall_s += t_all.sec();
    return true;
}

struct ResKey { int nu, nr, per; KFn f; };
std::vector<ResKey> g_res;
KFn res_fn(int nu, int nr, int per) {
    for (const ResKey& k : g_res) if (k.nu == nu && k.nr == nr && k.per == per) return k.f;
    Module* m = compile(strf("resid_u%d_r%d_p%d", nu, nr, per).c_str(), RES_SRC, {strf("NU=%d", nu), strf("NR=%d", nr), strf("PER=%d", per)});
    KFn f = make_kfn(m, "resid");
    g_res.push_back({nu, nr, per, f});
    return f;
}

struct NormKey { int per; KFn f; };
std::vector<NormKey> g_norm;
KFn norm_fn(int per) {
    for (const NormKey& k : g_norm) if (k.per == per) return k.f;
    Module* m = compile(strf("rmsnorm_p%d", per).c_str(), NORM_SRC, {strf("PER=%d", per)});
    KFn f = make_kfn(m, "rmsn");
    g_norm.push_back({per, f});
    return f;
}

Fn g_act, g_sinit, g_add2;
void elt_init() {
    if (g_act) return;
    Module* m = compile("linear_elt", ELT_SRC);
    g_act = function(m, "act");
    g_sinit = function(m, "sinit");
    g_add2 = function(m, "add2");
}

int pow2floor(int v) { int p = 1; while (p * 2 <= v) p *= 2; return p; }
// do the device ranges [a, a + na) and [b, b + nb) (bytes) share a byte?
bool overlaps(dptr a, size_t na, dptr b, size_t nb) { return a && b && a < b + nb && b < a + na; }
const char* kind_name(MatKind k) { return k == MatKind::FP8 ? "FP8" : "BF16"; }

// Threads per block for the one-block-per-row kernels (residual, rmsnorm): thread t owns channels t, t+T, ... so the
// kernel is compiled for PER = ceil(width / T) channels per thread. Start from 1024 threads (or the tuning knob) and
// halve while the compiled kernel needs too many registers to be launched with that many threads.
template <class GetFn> KFn norm_geometry(int width, GetFn get, int* T) {
    int t = linear_tune.resid_threads > 0 ? linear_tune.resid_threads : 1024;
    if (t % 32 != 0 || t < 32 || t > 1024) die("linear_tune.resid_threads = %d must be a multiple of 32 in [32, 1024]", t);
    t = std::min(t, (width + 31) / 32 * 32);
    for (;;) {
        const KFn k = get((width + t - 1) / t);
        if (t <= k.max_threads) { *T = t; return k; }
        if (t == 32) die("linear: no launchable geometry for a norm of width %d", width);
        t = std::max(32, (t / 2 + 31) / 32 * 32);
    }
}

void check_mat(const Mat& W, const char* who) {
    if (W.kind != MatKind::FP8 && W.kind != MatKind::BF16) die("%s: unknown matrix kind %d", who, (int)W.kind);
    if (W.rows <= 0 || W.cols <= 0) die("%s: bad matrix shape %d x %d", who, W.rows, W.cols);
    if (W.cols % 32 != 0) die("%s: cols = %d is not a multiple of 32 (%s %d x %d)", who, W.cols, kind_name(W.kind), W.rows, W.cols);
    if (W.cols > kMaxCols) die("%s: cols = %d exceeds the limit of %d", who, W.cols, kMaxCols);
    if (!W.w || (W.w & 15)) die("%s: weight pointer 0x%llx is null or not 16-byte aligned", who, W.w);
    if (W.kind == MatKind::FP8 && !W.s) die("%s: FP8 matrix without scale bytes", who);
}

void mv_impl_pk(const Mat& W, const P12Info* pk, dptr x, dptr y, int B, MvGeom g, bool act, f32 clamp, const char* who) {
    if (B < 1 || B > kMaxB) die("%s: B = %d outside 1..%d", who, B, kMaxB);
    if (!x || !y) die("%s: null device pointer (x = 0x%llx, y = 0x%llx)", who, x, y);
    if (x & 15) die("%s: x = 0x%llx is not 16-byte aligned", who, x);
    if (overlaps(x, (size_t)B * W.cols * sizeof(f32), y, (size_t)B * W.rows * sizeof(f32)))
        die("%s: output [0x%llx, +%zu floats) aliases the input [0x%llx, +%zu floats)", who, y, (size_t)B * W.rows, x, (size_t)B * W.cols);
    if (g.R < 1 || (g.RU != 1 && g.RU != 2)) die("%s: bad launch geometry R = %d, RU = %d", who, g.R, g.RU);
    int nbt = W.cols / 32, rows = W.rows, ru = g.RU;
    if (g.R % ru) ru = 1;
    if (pk) {   // packed-12: same segment / geometry logic, other kernel and arguments
        const int variant = act ? 0 : linear_tune.p12_variant;     // benchmark-only alternatives (linear.h)
        if (variant < 0 || variant > 3) die("%s: linear_tune.p12_variant = %d", who, variant);
        const KFn& plain = mvp_fn(B, ru, false, variant == 3);
        const KFn* last = act ? &mvp_fn(B, ru, true) : &plain;
        const int tmax = std::min(plain.max_threads, last->max_threads);
        const int nseg0 = (nbt + tmax - 1) / tmax;
        const int segnb = std::min(tmax, ((nbt + nseg0 - 1) / nseg0 + 31) / 32 * 32);
        const int nseg = (nbt + segnb - 1) / segnb;
        int rb = (int)pk->rb;
        dptr w = W.w, xe = pk->ent;
        for (int j = 0; j < nseg; j++) {
            int tb0 = j * segnb, nb = std::min(segnb, nbt - tb0), accum = j > 0 ? 1 : 0;
            const u32 T = (u32)((nb + 31) / 32 * 32);
            int R = std::min(g.R, (int)T);
            if (R % ru) R -= R % ru;
            const u32 grid = (u32)((rows + R - 1) / R);
            const u32 shmem = 4u * (u32)B * (u32)R * (T / 32);
            if (shmem > 48u * 1024u) die("%s: launch geometry R = %d needs %u bytes of shared memory", who, R, shmem);
            dptr xp = (j == 0 && pk->n_exc && variant != 1 && variant != 2) ? pk->tab : 0;   // added once, by the first segment
            void* args[] = {&w, &xp, &xe, &x, &y, &rows, &nb, &nbt, &tb0, &rb, &R, &accum, &clamp};
            launch(j == nseg - 1 ? last->f : plain.f, grid, 1, 1, T, 1, 1, shmem, args);
        }
        if (variant == 2 && pk->n_exc) {
            dptr tab = pk->tab;
            int cols = W.cols;
            void* a2[] = {&tab, &xe, &x, &y, &rows, &cols};
            launch(g_mvx[B], (u32)((rows + 127) / 128), 1, 1, 128, 1, 1, 0, a2);
        }
        return;
    }
    const KFn& plain = mv_fn(W.kind, B, ru, false);
    const KFn* last = act ? &mv_fn(W.kind, B, ru, true) : &plain;
    // column segments: one launch when the whole row fits in a thread block (always the case for Nano)
    const int tmax = std::min(plain.max_threads, last->max_threads);
    const int nseg0 = (nbt + tmax - 1) / tmax;
    const int segnb = std::min(tmax, ((nbt + nseg0 - 1) / nseg0 + 31) / 32 * 32);
    const int nseg = (nbt + segnb - 1) / segnb;
    const size_t bpt = W.kind == MatKind::FP8 ? 32 : 64;
    for (int j = 0; j < nseg; j++) {
        const int c0 = j * segnb;
        int nb = std::min(segnb, nbt - c0), accum = j > 0 ? 1 : 0;
        const u32 T = (u32)((nb + 31) / 32 * 32);
        int R = std::min(g.R, (int)T);             // thread i < R writes row i of the block
        if (R % ru) R -= R % ru;                   // only when g.R was clipped to T (a multiple of 32): stays >= ru
        const u32 grid = (u32)((rows + R - 1) / R);
        const u32 shmem = 4u * (u32)B * (u32)R * (T / 32);
        if (shmem > 48u * 1024u) die("%s: launch geometry R = %d needs %u bytes of shared memory", who, R, shmem);
        dptr w = W.w + (size_t)c0 * bpt, s = W.s ? W.s + (size_t)c0 : 0, xs = x + (size_t)c0 * 32 * sizeof(f32);
        void* args[] = {&w, &s, &xs, &y, &rows, &nb, &nbt, &R, &accum, &clamp};
        launch(j == nseg - 1 ? last->f : plain.f, grid, 1, 1, T, 1, 1, shmem, args);
    }
}

void mv_impl(const Mat& W, dptr x, dptr y, int B, MvGeom g, bool act, f32 clamp, const char* who) {
    check_mat(W, who);
    mv_impl_pk(W, p12_find(W, who), x, y, B, g, act, clamp, who);
}

} // namespace

// ------------------------------------------------------------------------------------------------ public API
Mat mat_upload(const HostMat& h) {
    if (h.kind != MatKind::FP8 && h.kind != MatKind::BF16) die("mat_upload: unknown matrix kind %d", (int)h.kind);
    if (h.rows <= 0 || h.cols <= 0) die("mat_upload: bad shape %d x %d", h.rows, h.cols);
    if (h.cols % 32 != 0) die("mat_upload: cols = %d is not a multiple of 32 (%s %d x %d)", h.cols, kind_name(h.kind), h.rows, h.cols);
    if (h.cols > kMaxCols) die("mat_upload: cols = %d exceeds the limit of %d", h.cols, kMaxCols);
    const size_t n = (size_t)h.rows * (size_t)h.cols;
    size_t wb, sb;
    if (h.kind == MatKind::FP8) {
        wb = n; sb = n / 32;
        if (h.w.size() != wb || h.s.size() != sb)
            die("mat_upload: FP8 %d x %d needs %zu weight and %zu scale bytes, got %zu and %zu", h.rows, h.cols, wb, sb, h.w.size(), h.s.size());
        size_t bad = 0;
        const u8* p = h.w.data();
        for (size_t i = 0; i < wb; i++) bad += (p[i] & 0x7F) == 0x7F;
        if (bad) die("mat_upload: FP8 %d x %d contains %zu NaN codes (0x7F / 0xFF)", h.rows, h.cols, bad);
    } else {
        wb = n * 2; sb = 0;
        if (h.w.size() != wb || !h.s.empty())
            die("mat_upload: BF16 %d x %d needs %zu weight bytes and no scales, got %zu and %zu", h.rows, h.cols, wb, h.w.size(), h.s.size());
    }
    Mat m;
    if (h.kind == MatKind::BF16 && g_pack12) {
        const long long thr = linear_tune.p12_min_weights >= 0 ? linear_tune.p12_min_weights : kP12MinWeights;
        if ((long long)h.rows * h.cols >= thr) {
            if (p12_upload(h, m)) return m;
            g_p12_stats.fallbacks++;
        }
    }
    const size_t wpad = (wb + 63) & ~(size_t)63;
    m.kind = h.kind; m.rows = h.rows; m.cols = h.cols;
    m.w = alloc(wpad + sb + 64);
    m.s = sb ? m.w + wpad : 0;
    upload(m.w, h.w.data(), wb);
    if (sb) upload(m.s, h.s.data(), sb);
    return m;
}

void mat_release(Mat& m) {
    auto it = g_p12.find(m.w);
    if (it != g_p12.end()) {
        if (m.s != it->second.tab || m.rows != it->second.rows) die("mat_release: called on a view of a packed matrix (rows %d of %d)", m.rows, it->second.rows);
        release(it->second.tab);
        g_p12.erase(it);
    }
    release(m.w);
    m.w = m.s = 0;
    m.rows = m.cols = 0;
}

// Launch geometry of kernel C, a function of the shape, B and the compiled kernel's register count.
//  B = 1: small blocks (reloading x costs 32 registers per thread) and at least ~256 blocks
//    so that every SM has work; the timing is flat for R in 2..16. BF16 rows carry twice the bytes: at most 4 rows.
//  B > 1: each block reloads B*cols floats of x and a thread holds 32*B of them in registers, so only a few blocks
//    fit on an SM at a time: an SM runs floor(65536 / registers per thread) threads rounded down to a multiple of 128
//    (the rule behind CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: 128 registers -> 512 threads, 168 -> 384, 196 -> 256;
//    confirmed by `t_linear --fine`: the time jumps exactly where the grid exceeds SMs x floor(threads / T)).
//    Measured with `t_linear --sweep` (stream-cold): the best time is reached when all blocks start at once, i.e.
//    grid <= slots, with the smallest such R (more threads in flight); a grid slightly larger than the slots is the
//    worst case (the surplus blocks run alone at the end: 4608x3072 FP8 B=4 took 37 us with R=16 = 288 blocks for 280
//    slots). When that would need more than 64 rows per block: R = 16 (many short blocks, short tail), or 64 for
//    matrices with at least 8 waves of 64-row blocks (the unembedding), where the tail no longer matters.
//    The loads of 2 rows are issued together (RU = 2).
static MvGeom geom_impl(const KFn* (*get2)(MatKind, int), MatKind kind, int r1max, int rows, int cols, int B, const char* who) {
    MvGeom g;
    // validated here too: cols < 32 would make T = 0 below (integer division by zero instead of a message)
    if (rows < 1 || cols < 32 || cols % 32 != 0 || cols > kMaxCols)
        die("%s: bad shape: rows = %d, cols = %d (cols must be a multiple of 32 in 32..%d)", who, rows, cols, kMaxCols);
    if (B < 1 || B > kMaxB) die("%s: B = %d outside 1..%d", who, B, kMaxB);
    if (B == 1) {
        g.R = std::min(r1max, pow2floor(std::max(1, rows / 256)));
        g.RU = 1;
        return g;
    }
    const KFn& k = *get2(kind, B);
    const DevInfo& d = dev_info();
    const int T = std::min((cols / 32 + 31) / 32 * 32, k.max_threads);
    const int sm_threads = std::min(d.threads_per_sm, d.regs_per_sm / std::max(1, k.regs) / 128 * 128);
    const int per_sm = std::max(1, std::min(sm_threads / T, 32));
    const int slots = d.n_sm * per_sm;
    const int rcap = std::min(64, T);
    int R = (rows + slots - 1) / slots;
    R += R & 1;
    if (R > rcap) R = (rows + 63) / 64 >= 8 * slots ? 64 : 16;
    g.R = std::max(2, std::min(R, rcap));
    g.RU = 2;
    return g;
}
MvGeom mv_geom(MatKind kind, int rows, int cols, int B) {
    return geom_impl([](MatKind k, int b) { return &mv_fn(k, b, 2, false); }, kind, kind == MatKind::BF16 ? 4 : 8, rows, cols, B, "mv_geom");
}
// packed-12: the same rules with the packed kernel's register count; at B = 1 at most kP12R1 rows per block
// (t_linear --p12-sweep: see the measurements quoted in the report / linear.h)
static const int kP12R1 = 4;
MvGeom mv_geom_p12(int rows, int cols, int B) {
    return geom_impl([](MatKind, int b) { return &mvp_fn(b, 2, false); }, MatKind::BF16, kP12R1, rows, cols, B, "mv_geom_p12");
}
static MvGeom auto_geom(const Mat& W, int B, const char* who) {
    return p12_find(W, who) ? mv_geom_p12(W.rows, W.cols, B) : mv_geom(W.kind, W.rows, W.cols, B);
}

void mv_g(const Mat& W, dptr x, dptr y, int B, MvGeom g) { mv_impl(W, x, y, B, g, false, 0.0f, "mv_g"); }

MvInfo mv_info(MatKind kind, int B, int RU, bool fused_act) {
    if (B < 1 || B > kMaxB || (RU != 1 && RU != 2)) die("mv_info: bad B = %d or RU = %d", B, RU);
    const KFn& k = mv_fn(kind, B, RU, fused_act);
    return {k.regs, k.max_threads};
}

void mv(const Mat& W, dptr x, dptr y, int B) {
    check_mat(W, "mv");                      // before mv_geom, which needs a valid shape
    const P12Info* pk = p12_find(W, "mv");
    const MvGeom g = pk ? mv_geom_p12(W.rows, W.cols, B) : mv_geom(W.kind, W.rows, W.cols, B);
    mv_impl_pk(W, pk, x, y, B, g, false, 0.0f, "mv");
}

// ---- packed-12 public API
void linear_set_pack12(bool on) { g_pack12 = on; }
bool linear_pack12() { return g_pack12; }
P12Stats p12_stats() { return g_p12_stats; }
size_t p12_row_bytes(int cols) {
    if (cols < 32 || cols % 32 || cols > kMaxCols) die("p12_row_bytes: cols = %d (multiple of 32 in 32..%d)", cols, kMaxCols);
    return ((size_t)cols + (size_t)cols / 2 + (size_t)cols / 32 + 15) & ~(size_t)15;
}
bool mat_is_p12(const Mat& W) { return p12_find(W, "mat_is_p12") != nullptr; }
size_t mat_vram_bytes(const Mat& W) {
    if (const P12Info* in = p12_find(W, "mat_vram_bytes")) return in->wbytes + in->tbytes;
    const size_t n = (size_t)W.rows * W.cols;
    if (W.kind == MatKind::FP8) return ((n + 63) & ~(size_t)63) + n / 32 + 64;
    return ((2 * n + 63) & ~(size_t)63) + 64;
}
P12Host p12_pack(const HostMat& h) {
    if (h.kind != MatKind::BF16 || h.rows <= 0 || h.w.size() != (size_t)h.rows * h.cols * 2) die("p12_pack: needs a BF16 matrix with rows*cols*2 bytes");
    P12Host p;
    p.rows = h.rows; p.cols = h.cols; p.rb = p12_row_bytes(h.cols);
    p.d.resize((size_t)p.rows * p.rb);
    std::vector<u32> cnt((size_t)p.rows);
    const int nt = host_threads();
    std::vector<std::vector<u32>> tent((size_t)nt);
    par_ranges(p.rows, nt, [&](int ti, int a, int b) {
        pack_rows((const u16*)h.w.data() + (size_t)a * h.cols, h.cols, p.rb, b - a, p.d.data() + (size_t)a * p.rb, cnt.data() + a, tent[(size_t)ti]);
    });
    p.rowptr.assign((size_t)p.rows + 1, 0);
    for (int r = 0; r < p.rows; r++) p.rowptr[(size_t)r + 1] = p.rowptr[(size_t)r] + cnt[(size_t)r];
    for (auto& v : tent) p.ent.insert(p.ent.end(), v.begin(), v.end());
    return p;
}
void p12_verify(const HostMat& h, const P12Host& p) {
    if (h.kind != MatKind::BF16 || h.rows != p.rows || h.cols != p.cols || p.rb != p12_row_bytes(h.cols) || p.d.size() != (size_t)p.rows * p.rb ||
        p.rowptr.size() != (size_t)p.rows + 1 || h.w.size() != (size_t)h.rows * h.cols * 2)
        die("p12_verify: packed matrix does not match the source shape / sizes");
    if (p.rowptr[0] != 0 || p.rowptr[(size_t)p.rows] != p.ent.size()) die("p12_verify: exception table: rowptr[0] = %u, rowptr[rows] = %u, %zu entries", p.rowptr[0], p.rowptr[(size_t)p.rows], p.ent.size());
    const int nt = host_threads();
    std::vector<std::string> msg((size_t)nt);
    std::vector<char> bad((size_t)nt, 0);
    par_ranges(p.rows, nt, [&](int ti, int a, int b) {
        bad[(size_t)ti] = !verify_rows((const u16*)h.w.data(), h.cols, p.rb, a, b, 0, p.d.data(), p.rowptr.data(), p.ent.data(), p.ent.size(), &msg[(size_t)ti]);
    });
    for (int i = 0; i < nt; i++) if (bad[(size_t)i]) die("p12_verify: packed %d x %d BF16 matrix does not decode to its source: %s", h.rows, h.cols, msg[(size_t)i].c_str());
}
MvInfo mv_info_p12(int B, int RU, bool fused_act) {
    if (B < 1 || B > kMaxB || (RU != 1 && RU != 2)) die("mv_info_p12: bad B = %d or RU = %d", B, RU);
    const KFn& k = mvp_fn(B, RU, fused_act);
    return {k.regs, k.max_threads};
}

void act(dptr v, int n, f32 clamp) {
    if (n <= 0) die("act: n = %d", n);
    if (!v) die("act: null device pointer");
    if (!(clamp > 0.0f)) die("act: clamp = %g must be positive", (double)clamp);    // 0 would silently zero the vector
    elt_init();
    launch1(g_act, (u32)((n + 255) / 256), 256, v, n, clamp);
}

void ffn(const Mat& W1, const Mat& W2, dptr x, dptr tmp, dptr y, int B, f32 clamp) {
    if (W2.cols != W1.rows) die("ffn: W2.cols = %d does not match W1.rows = %d", W2.cols, W1.rows);
    if (!(clamp > 0.0f)) die("ffn: clamp = %g must be positive", (double)clamp);
    check_mat(W1, "ffn(W1)");                // before mv_geom, which needs a valid shape
    check_mat(W2, "ffn(W2)");
    const P12Info* pk1 = p12_find(W1, "ffn(W1)");
    const P12Info* pk2 = p12_find(W2, "ffn(W2)");
    const MvGeom g1 = pk1 ? mv_geom_p12(W1.rows, W1.cols, B) : mv_geom(W1.kind, W1.rows, W1.cols, B);
    const MvGeom g2 = pk2 ? mv_geom_p12(W2.rows, W2.cols, B) : mv_geom(W2.kind, W2.rows, W2.cols, B);
    mv_impl_pk(W1, pk1, x, tmp, B, g1, true, clamp, "ffn(W1)");
    mv_impl_pk(W2, pk2, tmp, y, B, g2, false, 0.0f, "ffn(W2)");
}

void residual(dptr S, int B, int H, dptr u, dptr u2, const f32* w, const f32* rho, const Read* reads, int n_reads, f32 eps) {
    if (B < 1 || B > kMaxB) die("residual: B = %d outside 1..%d", B, kMaxB);
    if (H < 1 || H > kMaxNormWidth) die("residual: H = %d outside 1..%d", H, kMaxNormWidth);
    if (n_reads < 0 || n_reads > 2) die("residual: n_reads = %d outside 0..2", n_reads);
    if (!S) die("residual: null stream pointer");
    if (!u && u2) { u = u2; u2 = 0; }
    const int nu = u ? (u2 ? 2 : 1) : 0;
    if (nu == 0 && n_reads == 0) return;
    if (nu && (!w || !rho)) die("residual: write requested without w / rho");
    if (n_reads && !reads) die("residual: n_reads = %d without reads", n_reads);
    for (int i = 0; i < n_reads; i++) if (!reads[i].out) die("residual: read %d has no output buffer", i);
    {   // the kernel's pointers are __restrict__ and every block reads and writes concurrently: no output may share
        // memory with the streams, an update, a gain vector or the other output
        const size_t row = (size_t)B * H * sizeof(f32);
        for (int i = 0; i < n_reads; i++) {
            const dptr o = reads[i].out;
            if (overlaps(o, row, S, 3 * row)) die("residual: output %d overlaps the streams", i);
            if (overlaps(o, row, u, row) || overlaps(o, row, u2, row)) die("residual: output %d overlaps an update vector", i);
            for (int j = 0; j < n_reads; j++) {
                if (overlaps(o, row, reads[j].gain, (size_t)H * sizeof(f32))) die("residual: output %d overlaps the gain of read %d", i, j);
                if (j < i && overlaps(o, row, reads[j].out, row)) die("residual: outputs %d and %d overlap (both reads write to the same buffer)", j, i);
            }
        }
        if (overlaps(S, 3 * row, u, row) || overlaps(S, 3 * row, u2, row)) die("residual: an update vector overlaps the streams");
    }
    int T;
    const KFn f = norm_geometry(H, [&](int per) { return res_fn(nu, n_reads, per); }, &T);
    f32 wv[3] = {0, 0, 0}, hv[3] = {1, 1, 1}, a[3] = {0, 0, 0}, b[3] = {0, 0, 0};
    if (nu) for (int s = 0; s < 3; s++) { wv[s] = w[s]; hv[s] = rho[s]; }
    dptr o1 = 0, g1 = 0, o2 = 0, g2 = 0;
    if (n_reads >= 1) { o1 = reads[0].out; g1 = reads[0].gain; for (int s = 0; s < 3; s++) a[s] = reads[0].r[s]; }
    if (n_reads >= 2) { o2 = reads[1].out; g2 = reads[1].gain; for (int s = 0; s < 3; s++) b[s] = reads[1].r[s]; }
    void* args[] = {&S, &u, &u2, &o1, &g1, &o2, &g2, &H, &eps,
                    &wv[0], &wv[1], &wv[2], &hv[0], &hv[1], &hv[2], &a[0], &a[1], &a[2], &b[0], &b[1], &b[2]};
    launch(f.f, (u32)B, 1, 1, (u32)T, 1, 1, 0, args);
}

void streams_init(dptr S, dptr e, int B, int H) {
    if (B < 1 || B > kMaxB) die("streams_init: B = %d outside 1..%d", B, kMaxB);
    if (H < 1) die("streams_init: H = %d", H);
    if (!S || !e) die("streams_init: null device pointer");
    if (overlaps(S, (size_t)3 * B * H * sizeof(f32), e, (size_t)B * H * sizeof(f32))) die("streams_init: the embedding overlaps the streams");
    elt_init();
    void* args[] = {&S, &e, &H};
    launch(g_sinit, (u32)((H + 255) / 256), (u32)(3 * B), 1, 256, 1, 1, 0, args);
}

void rmsnorm(dptr x, dptr gain, dptr y, int B, int n, f32 eps) {
    if (B < 1 || B > kMaxB) die("rmsnorm: B = %d outside 1..%d", B, kMaxB);
    if (n < 1 || n > kMaxNormWidth) die("rmsnorm: n = %d outside 1..%d", n, kMaxNormWidth);
    if (!x || !y) die("rmsnorm: null device pointer");
    if (x != y && overlaps(x, (size_t)B * n * sizeof(f32), y, (size_t)B * n * sizeof(f32))) die("rmsnorm: y overlaps x without being equal to it");
    if (overlaps(y, (size_t)B * n * sizeof(f32), gain, (size_t)n * sizeof(f32))) die("rmsnorm: y overlaps the gain");
    int T;
    const KFn f = norm_geometry(n, [&](int per) { return norm_fn(per); }, &T);
    void* args[] = {&x, &gain, &y, &n, &eps};
    launch(f.f, (u32)B, 1, 1, (u32)T, 1, 1, 0, args);
}

void axpy2(dptr a, dptr b, dptr y, int n) {
    if (n <= 0) die("axpy2: n = %d", n);
    if (!a || !b || !y) die("axpy2: null device pointer");
    if ((y != a && overlaps(y, (size_t)n * sizeof(f32), a, (size_t)n * sizeof(f32))) || (y != b && overlaps(y, (size_t)n * sizeof(f32), b, (size_t)n * sizeof(f32))))
        die("axpy2: y overlaps an input without being equal to it");
    elt_init();
    launch1(g_add2, (u32)((n + 255) / 256), 256, a, b, y, n);
}

} // namespace nc::gpu
