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

// ================================================================================================= Split-p12 output head
static const char* SPLIT_HEAD_SRC = R"KS(
typedef unsigned int u32;
#define FULL 0xffffffffu
#define SH_CH 2048
#define SH_MAX_SURV 16384u

__device__ __forceinline__ bool has_ex4(u32 w) {
    const u32 t = w & (w << 1);
    return ((t & (t << 2)) & 0x40404040u) != 0u;
}
__device__ __forceinline__ u32 byte_at(u32 w, int i) { return (w >> (8 * i)) & 0xFFu; }
__device__ __forceinline__ float dec_c_fast(u32 c, u32 Eb) {
    return __uint_as_float(((c & 0x80u) << 24) + Eb - ((c & 0x78u) << 20) + (((c & 0x07u) << 20) | 0x00080000u));
}
__device__ __forceinline__ float dec_c_safe(u32 c, u32 Eb) {
    return (c & 0x78u) == 0x78u ? 0.0f : dec_c_fast(c, Eb);
}
__device__ __forceinline__ float dec_f_fast(u32 c, u32 fn, u32 Eb) {
    return __uint_as_float(((c & 0x80u) << 24) + Eb - ((c & 0x78u) << 20) + ((c & 0x07u) << 20) + (fn << 16));
}
__device__ __forceinline__ float dec_f_safe(u32 c, u32 fn, u32 Eb) {
    return (c & 0x78u) == 0x78u ? 0.0f : dec_f_fast(c, fn, Eb);
}
__device__ __forceinline__ float wsum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(FULL, v, o);
    return v;
}
__device__ __forceinline__ float wmax(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(FULL, v, o));
    return v;
}
__device__ __forceinline__ unsigned wsumu(unsigned v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(FULL, v, o);
    return v;
}

#define SH_W4C(D, cw, col) { \
    const float f0 = D(byte_at(cw, 0), Eb), f1 = D(byte_at(cw, 1), Eb), f2 = D(byte_at(cw, 2), Eb), f3 = D(byte_at(cw, 3), Eb); \
    p0 = fmaf(f0, xr[(col)], p0); p1 = fmaf(f1, xr[(col)+1], p1); p2 = fmaf(f2, xr[(col)+2], p2); p3 = fmaf(f3, xr[(col)+3], p3); }
#define SH_BLKC(D, a, b) { \
    SH_W4C(D, a.x, 0) SH_W4C(D, a.y, 4) SH_W4C(D, a.z, 8) SH_W4C(D, a.w, 12) \
    SH_W4C(D, b.x, 16) SH_W4C(D, b.y, 20) SH_W4C(D, b.z, 24) SH_W4C(D, b.w, 28) }

#define SH_W4F(D, cw, nw, sft, col) { \
    const float f0 = D(byte_at(cw, 0), ((nw) >> ((sft)     )) & 15u, Eb); \
    const float f1 = D(byte_at(cw, 1), ((nw) >> ((sft) +  4)) & 15u, Eb); \
    const float f2 = D(byte_at(cw, 2), ((nw) >> ((sft) +  8)) & 15u, Eb); \
    const float f3 = D(byte_at(cw, 3), ((nw) >> ((sft) + 12)) & 15u, Eb); \
    p0 = fmaf(f0, xr[(col)], p0); p1 = fmaf(f1, xr[(col)+1], p1); p2 = fmaf(f2, xr[(col)+2], p2); p3 = fmaf(f3, xr[(col)+3], p3); }
#define SH_BLKF(D, a, b, n) { \
    SH_W4F(D, a.x, n.x,  0, 0)  SH_W4F(D, a.y, n.x, 16, 4) \
    SH_W4F(D, a.z, n.y,  0, 8)  SH_W4F(D, a.w, n.y, 16, 12) \
    SH_W4F(D, b.x, n.z,  0, 16) SH_W4F(D, b.y, n.z, 16, 20) \
    SH_W4F(D, b.z, n.w,  0, 24) SH_W4F(D, b.w, n.w, 16, 28) }

extern "C" __global__ void sh_pass1(const unsigned char* __restrict__ A, const float* __restrict__ eps_row,
                                    const float* __restrict__ x, float* __restrict__ hi_out, float* __restrict__ pmax,
                                    int rows, int nb, int cols, int rb_a) {
    extern __shared__ float smem[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    float* red = smem;            // [R * nw]
    float* xred = smem + R1 * nw; // [nw]
    const bool active = tid < nb;
    float xr[32];
    float ss = 0.0f;
    if (active) {
        const float4* xp = (const float4*)(x + 32 * tid);
        for (int i = 0; i < 8; ++i) {
            const float4 v = xp[i];
            xr[4 * i] = v.x; xr[4 * i + 1] = v.y; xr[4 * i + 2] = v.z; xr[4 * i + 3] = v.w;
            ss = fmaf(v.x, v.x, ss); ss = fmaf(v.y, v.y, ss); ss = fmaf(v.z, v.z, ss); ss = fmaf(v.w, v.w, ss);
        }
    } else {
        for (int i = 0; i < 32; ++i) xr[i] = 0.0f;
    }
    ss = wsum(ss);
    if (lane == 0) xred[warp] = ss;
    __syncthreads();
    float h2 = 0.0f;
    for (int w = 0; w < nw; ++w) h2 += xred[w];
    const float h_norm = sqrtf(h2);
    const int r0 = blockIdx.x * R1;
    const int rn = min(R1, rows - r0);
    const unsigned char* Wa = A + 32 * tid;
    const unsigned char* We = A + cols + tid;
    for (int rl = 0; rl < rn; rl += RU1) {
        uint4 wa[RU1], wb[RU1]; u32 we[RU1];
        if (active) {
            for (int u = 0; u < RU1; ++u) {
                const size_t off = (size_t)(r0 + min(rl + u, rn - 1)) * (size_t)rb_a;
                wa[u] = *(const uint4*)(Wa + off);
                wb[u] = *(const uint4*)(Wa + off + 16);
                we[u] = We[off];
            }
        }
        for (int u = 0; u < RU1; ++u) {
            float v = 0.0f;
            if (active) {
                float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
                const u32 Eb = we[u] << 23;
                const bool hx = has_ex4(wa[u].x) || has_ex4(wa[u].y) || has_ex4(wa[u].z) || has_ex4(wa[u].w) ||
                                has_ex4(wb[u].x) || has_ex4(wb[u].y) || has_ex4(wb[u].z) || has_ex4(wb[u].w);
                if (hx) SH_BLKC(dec_c_safe, wa[u], wb[u])
                else SH_BLKC(dec_c_fast, wa[u], wb[u])
                v = (p0 + p1) + (p2 + p3);
            }
            v = wsum(v);
            if (lane == 0 && rl + u < rn) red[(rl + u) * nw + warp] = v;
        }
    }
    __syncthreads();
    float mlo = -3.4028234663852886e38f;
    if (tid < rn) {
        float t = 0.0f;
        for (int k = 0; k < nw; ++k) t += red[tid * nw + k];
        const float eps = eps_row[r0 + tid];
        const float err = eps * h_norm;
        if (isfinite(h_norm) && isfinite(t) && isfinite(err)) {
            hi_out[r0 + tid] = t + err;
            mlo = t - err;
        } else {
            hi_out[r0 + tid] = __int_as_float(0x7f800000);
            mlo = __int_as_float(0xff800000);
        }
    }
    mlo = wmax(mlo);
    if (lane == 0) xred[warp] = mlo;
    __syncthreads();
    if (tid == 0) {
        float m = xred[0];
        for (int w = 1; w < nw; ++w) m = fmaxf(m, xred[w]);
        pmax[blockIdx.x] = m;
    }
}

__device__ __forceinline__ void sh_filter_body(const float* __restrict__ hi, int rows, const float* __restrict__ pmax, int G1,
                                               float delta, unsigned* __restrict__ cnt, unsigned* __restrict__ stage) {
    __shared__ float red[8];
    __shared__ unsigned wc[8];
    __shared__ float sThr;
    __shared__ unsigned run;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float m = __int_as_float(0xff800000);
    for (int j = tid; j < G1; j += 256) m = fmaxf(m, pmax[j]);
    m = wmax(m);
    if (lane == 0) red[warp] = m;
    __syncthreads();
    if (tid == 0) {
        float M = red[0];
        for (int w = 1; w < 8; ++w) M = fmaxf(M, red[w]);
        sThr = isfinite(M) ? ((M + delta) - 1e-4f * (1.0f + fabsf(M) + fabsf(delta))) : __int_as_float(0xff800000);
        run = 0;
    }
    __syncthreads();
    const float thr = sThr;
    const int base = blockIdx.x * SH_CH;
    for (int k = 0; k < SH_CH / 256; ++k) {
        const int i = base + k * 256 + tid;
        bool p = false;
        if (i < rows) p = !(hi[i] < thr);
        const unsigned b = __ballot_sync(FULL, p);
        if (lane == 0) wc[warp] = __popc(b);
        __syncthreads();
        unsigned off = run;
        for (int w = 0; w < warp; ++w) off += wc[w];
        if (p) stage[base + off + __popc(b & ((1u << lane) - 1u))] = (unsigned)i;
        __syncthreads();
        if (tid == 0) { unsigned t = 0; for (int w = 0; w < 8; ++w) t += wc[w]; run += t; }
        __syncthreads();
    }
    if (tid == 0) cnt[blockIdx.x] = run;
}
extern "C" __global__ void __launch_bounds__(256) sh_filter(const float* __restrict__ hi, int rows, const float* __restrict__ pmax, int G1,
                                                            float delta, unsigned* __restrict__ cnt, unsigned* __restrict__ stage) {
    sh_filter_body(hi, rows, pmax, G1, delta, cnt, stage);
}
extern "C" __global__ void __launch_bounds__(256) sh_filter_dyn(const float* __restrict__ hi, int rows, const float* __restrict__ pmax, int G1,
                                                                const float* __restrict__ delta_ptr, unsigned* __restrict__ cnt, unsigned* __restrict__ stage) {
    sh_filter_body(hi, rows, pmax, G1, *delta_ptr, cnt, stage);
}

extern "C" __global__ void __launch_bounds__(256) sh_gather(const unsigned* __restrict__ cnt, int G, const unsigned* __restrict__ stage,
                                                            unsigned* __restrict__ surv_ids, unsigned* __restrict__ surv_n) {
    __shared__ unsigned s1[8], s2[8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, me = blockIdx.x;
    unsigned before = 0, all = 0;
    for (int j = tid; j < G; j += 256) { const unsigned c = cnt[j]; all += c; if (j < me) before += c; }
    before = wsumu(before); all = wsumu(all);
    if (lane == 0) { s1[warp] = before; s2[warp] = all; }
    __syncthreads();
    unsigned off = 0, tot = 0;
    for (int w = 0; w < 8; ++w) { off += s1[w]; tot += s2[w]; }
    if (me == 0 && tid == 0) surv_n[0] = tot;
    if (tot > SH_MAX_SURV) return;
    const unsigned my = cnt[me];
    for (unsigned j = tid; j < my; j += 256) surv_ids[off + j] = stage[(size_t)me * SH_CH + j];
}

__device__ __forceinline__ float exact_row(const unsigned char* __restrict__ A, const unsigned char* __restrict__ B,
                                           const u32* __restrict__ XP, const u32* __restrict__ XE,
                                           const float* __restrict__ x, const float* xr,
                                           int r, int nb, int cols, int rb_a, int rb_b, float* red) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    const bool active = tid < nb;
    float v = 0.0f;
    if (active) {
        const size_t oa = (size_t)r * (size_t)rb_a;
        const size_t ob = (size_t)r * (size_t)rb_b;
        const uint4 wa = *(const uint4*)(A + oa + 32 * tid);
        const uint4 wb = *(const uint4*)(A + oa + 32 * tid + 16);
        const uint4 wn = *(const uint4*)(B + ob + 16 * tid);
        const u32 Eb = (u32)A[oa + cols + tid] << 23;
        const bool hx = has_ex4(wa.x) || has_ex4(wa.y) || has_ex4(wa.z) || has_ex4(wa.w) ||
                        has_ex4(wb.x) || has_ex4(wb.y) || has_ex4(wb.z) || has_ex4(wb.w);
        float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
        if (hx) SH_BLKF(dec_f_safe, wa, wb, wn)
        else SH_BLKF(dec_f_fast, wa, wb, wn)
        v = (p0 + p1) + (p2 + p3);
    }
    v = wsum(v);
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float t = 0.0f;
    if (tid == 0) {
        for (int k = 0; k < nw; ++k) t += red[k];
        if (XP) {
            for (u32 e = XP[r]; e < XP[r + 1]; ++e) {
                const u32 en = XE[e];
                t = fmaf(__uint_as_float(en << 16), x[en >> 16], t);
            }
        }
    }
    __syncthreads();
    return t;
}

extern "C" __global__ void sh_pass2(const unsigned char* __restrict__ A, const unsigned char* __restrict__ B,
                                    const u32* __restrict__ XP, const u32* __restrict__ XE,
                                    const float* __restrict__ x, const unsigned* __restrict__ surv_ids,
                                    const unsigned* __restrict__ surv_n, float* __restrict__ surv_val,
                                    int nb, int cols, int rb_a, int rb_b) {
    extern __shared__ float red[];
    const unsigned tot = surv_n[0];
    if (tot == 0u || tot > SH_MAX_SURV) return;
    const int tid = threadIdx.x;
    float xr[32];
    if (tid < nb) {
        const float4* xp = (const float4*)(x + 32 * tid);
        for (int i = 0; i < 8; ++i) {
            const float4 v = xp[i];
            xr[4 * i] = v.x; xr[4 * i + 1] = v.y; xr[4 * i + 2] = v.z; xr[4 * i + 3] = v.w;
        }
    } else {
        for (int i = 0; i < 32; ++i) xr[i] = 0.0f;
    }
    for (unsigned idx = blockIdx.x; idx < tot; idx += gridDim.x) {
        const int r = (int)surv_ids[idx];
        const float t = exact_row(A, B, XP, XE, x, xr, r, nb, cols, rb_a, rb_b, red);
        if (tid == 0) surv_val[idx] = t;
    }
}

extern "C" __global__ void sh_mv(const unsigned char* __restrict__ A, const unsigned char* __restrict__ B,
                                 const u32* __restrict__ XP, const u32* __restrict__ XE,
                                 const float* __restrict__ x, float* __restrict__ y,
                                 int rows, int nb, int cols, int rb_a, int rb_b) {
    extern __shared__ float red[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    const bool active = tid < nb;
    float xr[32];
    if (active) {
        const float4* xp = (const float4*)(x + 32 * tid);
        for (int i = 0; i < 8; ++i) {
            const float4 v = xp[i];
            xr[4 * i] = v.x; xr[4 * i + 1] = v.y; xr[4 * i + 2] = v.z; xr[4 * i + 3] = v.w;
        }
    } else {
        for (int i = 0; i < 32; ++i) xr[i] = 0.0f;
    }
    const int r0 = blockIdx.x * R1;
    const int rn = min(R1, rows - r0);
    for (int rl = 0; rl < rn; rl += RU1) {
        uint4 wa[RU1], wb[RU1], wn[RU1]; u32 we[RU1];
        if (active) {
            for (int u = 0; u < RU1; ++u) {
                const size_t rr = (size_t)(r0 + min(rl + u, rn - 1));
                const size_t oa = rr * (size_t)rb_a, ob = rr * (size_t)rb_b;
                wa[u] = *(const uint4*)(A + oa + 32 * tid);
                wb[u] = *(const uint4*)(A + oa + 32 * tid + 16);
                wn[u] = *(const uint4*)(B + ob + 16 * tid);
                we[u] = A[oa + cols + tid];
            }
        }
        for (int u = 0; u < RU1; ++u) {
            float v = 0.0f;
            if (active) {
                float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
                const u32 Eb = we[u] << 23;
                const bool hx = has_ex4(wa[u].x) || has_ex4(wa[u].y) || has_ex4(wa[u].z) || has_ex4(wa[u].w) ||
                                has_ex4(wb[u].x) || has_ex4(wb[u].y) || has_ex4(wb[u].z) || has_ex4(wb[u].w);
                if (hx) SH_BLKF(dec_f_safe, wa[u], wb[u], wn[u])
                else SH_BLKF(dec_f_fast, wa[u], wb[u], wn[u])
                v = (p0 + p1) + (p2 + p3);
            }
            v = wsum(v);
            if (lane == 0 && rl + u < rn) red[(rl + u) * nw + warp] = v;
        }
    }
    __syncthreads();
    if (tid < rn) {
        float t = 0.0f;
        for (int k = 0; k < nw; ++k) t += red[tid * nw + k];
        if (XP) {
            for (u32 e = XP[r0 + tid]; e < XP[r0 + tid + 1]; ++e) {
                const u32 en = XE[e];
                t = fmaf(__uint_as_float(en << 16), x[en >> 16], t);
            }
        }
        y[r0 + tid] = t;
    }
}

__device__ __forceinline__ void sh_finalize_body(const unsigned* __restrict__ surv_ids, const float* __restrict__ surv_val,
                                                 const unsigned* __restrict__ surv_n, float delta, unsigned* __restrict__ out, int cap) {
    __shared__ float red[8];
    __shared__ unsigned wc[8];
    __shared__ float sR;
    __shared__ unsigned run;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const unsigned tot = surv_n[0];
    if (tot == 0u || tot > SH_MAX_SURV) {
        if (tid == 0) { out[0] = (unsigned)cap + 1u; out[1] = 0xff800000u; out[2] = 0u; out[3] = 0u; }
        return;
    }
    float m = __int_as_float(0xff800000);
    for (unsigned idx = (unsigned)tid; idx < tot; idx += 256u) m = fmaxf(m, surv_val[idx]);
    m = wmax(m);
    if (lane == 0) red[warp] = m;
    __syncthreads();
    if (tid == 0) {
        float M = red[0];
        for (int w = 1; w < 8; ++w) M = fmaxf(M, red[w]);
        sR = (M + delta) - 1e-4f * (1.0f + fabsf(M) + fabsf(delta));
        out[1] = __float_as_uint(M);
        out[2] = 0u;
        out[3] = 0u;
        run = 0u;
    }
    __syncthreads();
    const float R = sR;
    uint2* pairs = (uint2*)(out + 4);
    for (unsigned base = 0u; base < tot; base += 256u) {
        const unsigned idx = base + (unsigned)tid;
        bool p = false;
        float v = 0.0f;
        unsigned id = 0u;
        if (idx < tot) { v = surv_val[idx]; id = surv_ids[idx]; p = v >= R; }
        const unsigned b = __ballot_sync(FULL, p);
        if (lane == 0) wc[warp] = __popc(b);
        __syncthreads();
        unsigned off = run;
        for (int w = 0; w < warp; ++w) off += wc[w];
        if (p) {
            const unsigned pos = off + (unsigned)__popc(b & ((1u << lane) - 1u));
            if (pos < (unsigned)cap) pairs[pos] = make_uint2(id, __float_as_uint(v));
        }
        __syncthreads();
        if (tid == 0) { unsigned t = 0u; for (int w = 0; w < 8; ++w) t += wc[w]; run += t; }
        __syncthreads();
    }
    if (tid == 0) out[0] = run;
}
extern "C" __global__ void __launch_bounds__(256) sh_finalize(const unsigned* __restrict__ surv_ids, const float* __restrict__ surv_val,
                                                              const unsigned* __restrict__ surv_n, float delta, unsigned* __restrict__ out, int cap) {
    sh_finalize_body(surv_ids, surv_val, surv_n, delta, out, cap);
}
extern "C" __global__ void __launch_bounds__(256) sh_finalize_dyn(const unsigned* __restrict__ surv_ids, const float* __restrict__ surv_val,
                                                                  const unsigned* __restrict__ surv_n, const float* __restrict__ delta_ptr,
                                                                  unsigned* __restrict__ out, int cap) {
    sh_finalize_body(surv_ids, surv_val, surv_n, *delta_ptr, out, cap);
}

#define SH_W4C_B(D, cw, col) { \
    const float f0 = D(byte_at(cw, 0), Eb), f1 = D(byte_at(cw, 1), Eb), f2 = D(byte_at(cw, 2), Eb), f3 = D(byte_at(cw, 3), Eb); \
    for (int b = 0; b < BX; ++b) { \
        p[b][0] = fmaf(f0, xr[b][(col)],     p[b][0]); p[b][1] = fmaf(f1, xr[b][(col) + 1], p[b][1]); \
        p[b][2] = fmaf(f2, xr[b][(col) + 2], p[b][2]); p[b][3] = fmaf(f3, xr[b][(col) + 3], p[b][3]); \
    } }
#define SH_BLKC_B(D, a, b) { \
    SH_W4C_B(D, a.x, 0) SH_W4C_B(D, a.y, 4) SH_W4C_B(D, a.z, 8) SH_W4C_B(D, a.w, 12) \
    SH_W4C_B(D, b.x, 16) SH_W4C_B(D, b.y, 20) SH_W4C_B(D, b.z, 24) SH_W4C_B(D, b.w, 28) }

#define SH_W4F_B(D, cw, nw, sft, col) { \
    const float f0 = D(byte_at(cw, 0), ((nw) >> ((sft)     )) & 15u, Eb); \
    const float f1 = D(byte_at(cw, 1), ((nw) >> ((sft) +  4)) & 15u, Eb); \
    const float f2 = D(byte_at(cw, 2), ((nw) >> ((sft) +  8)) & 15u, Eb); \
    const float f3 = D(byte_at(cw, 3), ((nw) >> ((sft) + 12)) & 15u, Eb); \
    for (int b = 0; b < BX; ++b) { \
        p[b][0] = fmaf(f0, xr[b][(col)],     p[b][0]); p[b][1] = fmaf(f1, xr[b][(col) + 1], p[b][1]); \
        p[b][2] = fmaf(f2, xr[b][(col) + 2], p[b][2]); p[b][3] = fmaf(f3, xr[b][(col) + 3], p[b][3]); \
    } }
#define SH_BLKF_B(D, a, b, n) { \
    SH_W4F_B(D, a.x, n.x,  0, 0)  SH_W4F_B(D, a.y, n.x, 16, 4) \
    SH_W4F_B(D, a.z, n.y,  0, 8)  SH_W4F_B(D, a.w, n.y, 16, 12) \
    SH_W4F_B(D, b.x, n.z,  0, 16) SH_W4F_B(D, b.y, n.z, 16, 20) \
    SH_W4F_B(D, b.z, n.w,  0, 24) SH_W4F_B(D, b.w, n.w, 16, 28) }

template <int BX>
__device__ __forceinline__ void sh_pass1_b_impl(const unsigned char* __restrict__ A, const float* __restrict__ eps_row,
                                                const float* __restrict__ x, float* __restrict__ hi_out, float* __restrict__ pmax,
                                                int rows, int nb, int cols, int rb_a) {
    extern __shared__ float smem[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    float* red = smem;                     // [BX * R1 * nw]
    float* xred = smem + BX * R1 * nw;     // [nw]
    const bool active = tid < nb;
    float xr[BX][32];
    float h_norm[BX];
    for (int b = 0; b < BX; ++b) {
        float ss = 0.0f;
        if (active) {
            const float4* xp = (const float4*)(x + (size_t)b * cols + 32 * tid);
            for (int i = 0; i < 8; ++i) {
                const float4 v = xp[i];
                xr[b][4 * i] = v.x; xr[b][4 * i + 1] = v.y; xr[b][4 * i + 2] = v.z; xr[b][4 * i + 3] = v.w;
                ss = fmaf(v.x, v.x, ss); ss = fmaf(v.y, v.y, ss); ss = fmaf(v.z, v.z, ss); ss = fmaf(v.w, v.w, ss);
            }
        } else {
            for (int i = 0; i < 32; ++i) xr[b][i] = 0.0f;
        }
        ss = wsum(ss);
        if (lane == 0) xred[warp] = ss;
        __syncthreads();
        float h2 = 0.0f;
        for (int w = 0; w < nw; ++w) h2 += xred[w];
        h_norm[b] = sqrtf(h2);
        __syncthreads();
    }
    const int r0 = blockIdx.x * R1;
    const int rn = min(R1, rows - r0);
    const unsigned char* Wa = A + 32 * tid;
    const unsigned char* We = A + cols + tid;
    for (int rl = 0; rl < rn; rl += RU1) {
        uint4 wa[RU1], wb[RU1]; u32 we[RU1];
        if (active) {
            for (int u = 0; u < RU1; ++u) {
                const size_t off = (size_t)(r0 + min(rl + u, rn - 1)) * (size_t)rb_a;
                wa[u] = *(const uint4*)(Wa + off);
                wb[u] = *(const uint4*)(Wa + off + 16);
                we[u] = We[off];
            }
        }
        for (int u = 0; u < RU1; ++u) {
            float p[BX][4];
            for (int b = 0; b < BX; ++b) { p[b][0] = 0.f; p[b][1] = 0.f; p[b][2] = 0.f; p[b][3] = 0.f; }
            if (active) {
                const u32 Eb = we[u] << 23;
                const bool hx = has_ex4(wa[u].x) || has_ex4(wa[u].y) || has_ex4(wa[u].z) || has_ex4(wa[u].w) ||
                                has_ex4(wb[u].x) || has_ex4(wb[u].y) || has_ex4(wb[u].z) || has_ex4(wb[u].w);
                if (hx) SH_BLKC_B(dec_c_safe, wa[u], wb[u])
                else SH_BLKC_B(dec_c_fast, wa[u], wb[u])
            }
            for (int b = 0; b < BX; ++b) {
                float v = active ? ((p[b][0] + p[b][1]) + (p[b][2] + p[b][3])) : 0.0f;
                v = wsum(v);
                if (lane == 0 && rl + u < rn) red[(b * R1 + rl + u) * nw + warp] = v;
            }
        }
    }
    __syncthreads();
    const float eps = (tid < rn) ? eps_row[r0 + tid] : 0.0f;
    for (int b = 0; b < BX; ++b) {
        float mlo = -3.4028234663852886e38f;
        if (tid < rn) {
            float t = 0.0f;
            for (int k = 0; k < nw; ++k) t += red[(b * R1 + tid) * nw + k];
            const float err = eps * h_norm[b];
            if (isfinite(h_norm[b]) && isfinite(t) && isfinite(err)) {
                hi_out[(size_t)b * rows + r0 + tid] = t + err;
                mlo = t - err;
            } else {
                hi_out[(size_t)b * rows + r0 + tid] = __int_as_float(0x7f800000);
                mlo = __int_as_float(0xff800000);
            }
        }
        mlo = wmax(mlo);
        if (lane == 0) xred[warp] = mlo;
        __syncthreads();
        if (tid == 0) {
            float m = xred[0];
            for (int w = 1; w < nw; ++w) m = fmaxf(m, xred[w]);
            pmax[(size_t)b * gridDim.x + blockIdx.x] = m;
        }
        __syncthreads();
    }
}
extern "C" __global__ void sh_pass1_b2(const unsigned char* __restrict__ A, const float* __restrict__ eps_row,
                                       const float* __restrict__ x, float* __restrict__ hi_out, float* __restrict__ pmax,
                                       int rows, int nb, int cols, int rb_a) { sh_pass1_b_impl<2>(A, eps_row, x, hi_out, pmax, rows, nb, cols, rb_a); }
extern "C" __global__ void sh_pass1_b3(const unsigned char* __restrict__ A, const float* __restrict__ eps_row,
                                       const float* __restrict__ x, float* __restrict__ hi_out, float* __restrict__ pmax,
                                       int rows, int nb, int cols, int rb_a) { sh_pass1_b_impl<3>(A, eps_row, x, hi_out, pmax, rows, nb, cols, rb_a); }
extern "C" __global__ void sh_pass1_b4(const unsigned char* __restrict__ A, const float* __restrict__ eps_row,
                                       const float* __restrict__ x, float* __restrict__ hi_out, float* __restrict__ pmax,
                                       int rows, int nb, int cols, int rb_a) { sh_pass1_b_impl<4>(A, eps_row, x, hi_out, pmax, rows, nb, cols, rb_a); }

template <int BX>
__device__ __forceinline__ void sh_mv_b_impl(const unsigned char* __restrict__ A, const unsigned char* __restrict__ B,
                                             const u32* __restrict__ XP, const u32* __restrict__ XE,
                                             const float* __restrict__ x, float* __restrict__ y,
                                             int rows, int nb, int cols, int rb_a, int rb_b) {
    extern __shared__ float red[];         // [BX * R1 * nw]
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    const bool active = tid < nb;
    float xr[BX][32];
    for (int b = 0; b < BX; ++b) {
        if (active) {
            const float4* xp = (const float4*)(x + (size_t)b * cols + 32 * tid);
            for (int i = 0; i < 8; ++i) {
                const float4 v = xp[i];
                xr[b][4 * i] = v.x; xr[b][4 * i + 1] = v.y; xr[b][4 * i + 2] = v.z; xr[b][4 * i + 3] = v.w;
            }
        } else {
            for (int i = 0; i < 32; ++i) xr[b][i] = 0.0f;
        }
    }
    const int r0 = blockIdx.x * R1;
    const int rn = min(R1, rows - r0);
    for (int rl = 0; rl < rn; rl += RU1) {
        uint4 wa[RU1], wb[RU1], wn[RU1]; u32 we[RU1];
        if (active) {
            for (int u = 0; u < RU1; ++u) {
                const size_t rr = (size_t)(r0 + min(rl + u, rn - 1));
                const size_t oa = rr * (size_t)rb_a, ob = rr * (size_t)rb_b;
                wa[u] = *(const uint4*)(A + oa + 32 * tid);
                wb[u] = *(const uint4*)(A + oa + 32 * tid + 16);
                wn[u] = *(const uint4*)(B + ob + 16 * tid);
                we[u] = A[oa + cols + tid];
            }
        }
        for (int u = 0; u < RU1; ++u) {
            float p[BX][4];
            for (int b = 0; b < BX; ++b) { p[b][0] = 0.f; p[b][1] = 0.f; p[b][2] = 0.f; p[b][3] = 0.f; }
            if (active) {
                const u32 Eb = we[u] << 23;
                const bool hx = has_ex4(wa[u].x) || has_ex4(wa[u].y) || has_ex4(wa[u].z) || has_ex4(wa[u].w) ||
                                has_ex4(wb[u].x) || has_ex4(wb[u].y) || has_ex4(wb[u].z) || has_ex4(wb[u].w);
                if (hx) SH_BLKF_B(dec_f_safe, wa[u], wb[u], wn[u])
                else SH_BLKF_B(dec_f_fast, wa[u], wb[u], wn[u])
            }
            for (int b = 0; b < BX; ++b) {
                float v = active ? ((p[b][0] + p[b][1]) + (p[b][2] + p[b][3])) : 0.0f;
                v = wsum(v);
                if (lane == 0 && rl + u < rn) red[(b * R1 + rl + u) * nw + warp] = v;
            }
        }
    }
    __syncthreads();
    if (tid < rn) {
        for (int b = 0; b < BX; ++b) {
            float t = 0.0f;
            for (int k = 0; k < nw; ++k) t += red[(b * R1 + tid) * nw + k];
            if (XP) {
                const float* xb = x + (size_t)b * cols;
                for (u32 e = XP[r0 + tid]; e < XP[r0 + tid + 1]; ++e) {
                    const u32 en = XE[e];
                    t = fmaf(__uint_as_float(en << 16), xb[en >> 16], t);
                }
            }
            y[(size_t)b * rows + r0 + tid] = t;
        }
    }
}
extern "C" __global__ void sh_mv_b2(const unsigned char* __restrict__ A, const unsigned char* __restrict__ B,
                                    const u32* __restrict__ XP, const u32* __restrict__ XE,
                                    const float* __restrict__ x, float* __restrict__ y,
                                    int rows, int nb, int cols, int rb_a, int rb_b) { sh_mv_b_impl<2>(A, B, XP, XE, x, y, rows, nb, cols, rb_a, rb_b); }
extern "C" __global__ void sh_mv_b3(const unsigned char* __restrict__ A, const unsigned char* __restrict__ B,
                                    const u32* __restrict__ XP, const u32* __restrict__ XE,
                                    const float* __restrict__ x, float* __restrict__ y,
                                    int rows, int nb, int cols, int rb_a, int rb_b) { sh_mv_b_impl<3>(A, B, XP, XE, x, y, rows, nb, cols, rb_a, rb_b); }
extern "C" __global__ void sh_mv_b4(const unsigned char* __restrict__ A, const unsigned char* __restrict__ B,
                                    const u32* __restrict__ XP, const u32* __restrict__ XE,
                                    const float* __restrict__ x, float* __restrict__ y,
                                    int rows, int nb, int cols, int rb_a, int rb_b) { sh_mv_b_impl<4>(A, B, XP, XE, x, y, rows, nb, cols, rb_a, rb_b); }

// ---- Fast draft argmax (Pass 1 only + online softmax max probability)
__device__ __forceinline__ bool sh_better(float v1, int i1, float v2, int i2) {
    if (i2 < 0) return i1 >= 0;
    if (i1 < 0) return false;
    bool n1 = v1 != v1, n2 = v2 != v2;
    if (n1 != n2) return n1;
    if (!n1 && v1 != v2) return v1 > v2;
    return i1 < i2;
}
extern "C" __global__ void sh_pass1_argmax(const unsigned char* __restrict__ A, const float* __restrict__ x,
                                           float* __restrict__ pv, int* __restrict__ pi, float* __restrict__ ps,
                                           int rows, int nb, int cols, int rb_a) {
    extern __shared__ float red[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    const bool active = tid < nb;
    float xr[32];
    if (active) {
        const float4* xp = (const float4*)(x + 32 * tid);
        for (int i = 0; i < 8; ++i) {
            const float4 v = xp[i];
            xr[4 * i] = v.x; xr[4 * i + 1] = v.y; xr[4 * i + 2] = v.z; xr[4 * i + 3] = v.w;
        }
    } else {
        for (int i = 0; i < 32; ++i) xr[i] = 0.0f;
    }
    const int r0 = blockIdx.x * R1;
    const int rn = min(R1, rows - r0);
    const unsigned char* Wa = A + 32 * tid;
    const unsigned char* We = A + cols + tid;
    for (int rl = 0; rl < rn; rl += RU1) {
        uint4 wa[RU1], wb[RU1]; u32 we[RU1];
        if (active) {
            for (int u = 0; u < RU1; ++u) {
                const size_t off = (size_t)(r0 + min(rl + u, rn - 1)) * (size_t)rb_a;
                wa[u] = *(const uint4*)(Wa + off);
                wb[u] = *(const uint4*)(Wa + off + 16);
                we[u] = We[off];
            }
        }
        for (int u = 0; u < RU1; ++u) {
            float v = 0.0f;
            if (active) {
                float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
                const u32 Eb = we[u] << 23;
                const bool hx = has_ex4(wa[u].x) || has_ex4(wa[u].y) || has_ex4(wa[u].z) || has_ex4(wa[u].w) ||
                                has_ex4(wb[u].x) || has_ex4(wb[u].y) || has_ex4(wb[u].z) || has_ex4(wb[u].w);
                if (hx) SH_BLKC(dec_c_safe, wa[u], wb[u])
                else SH_BLKC(dec_c_fast, wa[u], wb[u])
                v = (p0 + p1) + (p2 + p3);
            }
            v = wsum(v);
            if (lane == 0 && rl + u < rn) red[(rl + u) * nw + warp] = v;
        }
    }
    __syncthreads();
    if (tid == 0) {
        float bv = 0.0f;
        int bi = -1;
        float vals[R1];
        for (int r = 0; r < rn; ++r) {
            float t = 0.0f;
            for (int k = 0; k < nw; ++k) t += red[r * nw + k];
            vals[r] = t;
            if (sh_better(t, r0 + r, bv, bi)) { bv = t; bi = r0 + r; }
        }
        float bs = 0.0f;
        if (isfinite(bv)) {
            for (int r = 0; r < rn; ++r) bs += expf(vals[r] - bv);
        }
        pv[blockIdx.x] = bv;
        pi[blockIdx.x] = bi;
        ps[blockIdx.x] = bs;
    }
}

extern "C" __global__ void __launch_bounds__(256) sh_amax_reduce(const float* __restrict__ pv, const int* __restrict__ pi,
                                                                 const float* __restrict__ ps, int m, int* __restrict__ out3) {
    __shared__ float sv[256];
    __shared__ int si[256];
    __shared__ float ss[256];
    __shared__ float sM;
    const int t = threadIdx.x;
    float bv = 0.0f; int bi = -1;
    for (int i = t; i < m; i += 256)
        if (sh_better(pv[i], pi[i], bv, bi)) { bv = pv[i]; bi = pi[i]; }
    sv[t] = bv; si[t] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (t < s && sh_better(sv[t + s], si[t + s], sv[t], si[t])) { sv[t] = sv[t + s]; si[t] = si[t + s]; }
        __syncthreads();
    }
    if (t == 0) { sM = sv[0]; out3[0] = si[0]; out3[1] = __float_as_int(sv[0]); }
    __syncthreads();
    const float M = sM;
    float acc = 0.0f;
    if (isfinite(M)) {
        for (int i = t; i < m; i += 256) {
            const float vi = pv[i];
            if (isfinite(vi)) acc += ps[i] * expf(vi - M);
        }
    }
    ss[t] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (t < s) ss[t] += ss[t + s];
        __syncthreads();
    }
    if (t == 0) {
        const float prob = (isfinite(M) && ss[0] > 0.0f) ? (1.0f / ss[0]) : 0.0f;
        out3[2] = __float_as_int(prob);
    }
}

// ---- 4-bit symmetric draft head kernels
__device__ __forceinline__ float dh4_bf16(unsigned short h) {
    return __uint_as_float((unsigned int)h << 16);
}
__device__ __forceinline__ float dh4_dot32(uint4 wq, float s, const float* xr) {
    float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
    const unsigned ws[4] = {wq.x, wq.y, wq.z, wq.w};
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const unsigned w = ws[g];
        const int o = g * 8;
        p0 = fmaf((float)((int)((w      ) & 15u) - 8), xr[o + 0], p0);
        p1 = fmaf((float)((int)((w >>  4) & 15u) - 8), xr[o + 1], p1);
        p2 = fmaf((float)((int)((w >>  8) & 15u) - 8), xr[o + 2], p2);
        p3 = fmaf((float)((int)((w >> 12) & 15u) - 8), xr[o + 3], p3);
        p0 = fmaf((float)((int)((w >> 16) & 15u) - 8), xr[o + 4], p0);
        p1 = fmaf((float)((int)((w >> 20) & 15u) - 8), xr[o + 5], p1);
        p2 = fmaf((float)((int)((w >> 24) & 15u) - 8), xr[o + 6], p2);
        p3 = fmaf((float)((int)((w >> 28) & 15u) - 8), xr[o + 7], p3);
    }
    return ((p0 + p1) + (p2 + p3)) * s;
}
extern "C" __global__ void dh4_argmax(const unsigned char* __restrict__ Q, const unsigned short* __restrict__ S,
                                      const float* __restrict__ x, float* __restrict__ pv, int* __restrict__ pi,
                                      float* __restrict__ ps, int rows, int nb, int q_rb) {
    extern __shared__ float red[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    const bool active = tid < nb;
    float xr[32];
    if (active) {
        const float4* xp = (const float4*)(x + 32 * tid);
        for (int i = 0; i < 8; ++i) {
            const float4 v = xp[i];
            xr[4 * i] = v.x; xr[4 * i + 1] = v.y; xr[4 * i + 2] = v.z; xr[4 * i + 3] = v.w;
        }
    } else {
        for (int i = 0; i < 32; ++i) xr[i] = 0.0f;
    }
    const int r0 = blockIdx.x * R1;
    const int rn = min(R1, rows - r0);
    for (int rl = 0; rl < rn; rl += RU1) {
        uint4 wq[RU1]; unsigned short sb[RU1];
        if (active) {
            for (int u = 0; u < RU1; ++u) {
                const size_t rr = (size_t)(r0 + min(rl + u, rn - 1));
                wq[u] = *(const uint4*)(Q + rr * (size_t)q_rb + 16 * tid);
                sb[u] = S[rr * (size_t)nb + tid];
            }
        }
        for (int u = 0; u < RU1; ++u) {
            float v = active ? dh4_dot32(wq[u], dh4_bf16(sb[u]), xr) : 0.0f;
            v = wsum(v);
            if (lane == 0 && rl + u < rn) red[(rl + u) * nw + warp] = v;
        }
    }
    __syncthreads();
    if (tid == 0) {
        float bv = 0.0f;
        int bi = -1;
        float vals[R1];
        for (int r = 0; r < rn; ++r) {
            float t = 0.0f;
            for (int k = 0; k < nw; ++k) t += red[r * nw + k];
            vals[r] = t;
            if (sh_better(t, r0 + r, bv, bi)) { bv = t; bi = r0 + r; }
        }
        float bs = 0.0f;
        if (isfinite(bv)) {
            for (int r = 0; r < rn; ++r) bs += expf(vals[r] - bv);
        }
        pv[blockIdx.x] = bv;
        pi[blockIdx.x] = bi;
        ps[blockIdx.x] = bs;
    }
}
extern "C" __global__ void dh4_mv(const unsigned char* __restrict__ Q, const unsigned short* __restrict__ S,
                                  const float* __restrict__ x, float* __restrict__ y,
                                  int rows, int nb, int q_rb) {
    extern __shared__ float red[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    const bool active = tid < nb;
    float xr[32];
    if (active) {
        const float4* xp = (const float4*)(x + 32 * tid);
        for (int i = 0; i < 8; ++i) {
            const float4 v = xp[i];
            xr[4 * i] = v.x; xr[4 * i + 1] = v.y; xr[4 * i + 2] = v.z; xr[4 * i + 3] = v.w;
        }
    } else {
        for (int i = 0; i < 32; ++i) xr[i] = 0.0f;
    }
    const int r0 = blockIdx.x * R1;
    const int rn = min(R1, rows - r0);
    for (int rl = 0; rl < rn; rl += RU1) {
        uint4 wq[RU1]; unsigned short sb[RU1];
        if (active) {
            for (int u = 0; u < RU1; ++u) {
                const size_t rr = (size_t)(r0 + min(rl + u, rn - 1));
                wq[u] = *(const uint4*)(Q + rr * (size_t)q_rb + 16 * tid);
                sb[u] = S[rr * (size_t)nb + tid];
            }
        }
        for (int u = 0; u < RU1; ++u) {
            float v = active ? dh4_dot32(wq[u], dh4_bf16(sb[u]), xr) : 0.0f;
            v = wsum(v);
            if (lane == 0 && rl + u < rn) red[(rl + u) * nw + warp] = v;
        }
    }
    __syncthreads();
    if (tid < rn) {
        float t = 0.0f;
        for (int k = 0; k < nw; ++k) t += red[tid * nw + k];
        y[r0 + tid] = t;
    }
}
)KS";

static constexpr u32 kShMaxSurv = 16384u;
static constexpr int kShChunk = 2048;
static constexpr int kShR1 = 8, kShRU1 = 2;

struct SplitHead {
    int rows = 0, cols = 0, nb = 0, rb_a = 0, rb_b = 0;
    u32 T = 0, grid1 = 0, gridf = 0;
    size_t n_exc = 0;
    dptr dA = 0, dB = 0, dTab = 0, dEnt = 0, dEps = 0;
    dptr dHi = 0, dPmax = 0, dCnt = 0, dStage = 0, dSurvIds = 0, dSurvVal = 0, dSurvN = 0;
    mutable dptr dHiB = 0, dPmaxB = 0;
    mutable dptr dDraftV = 0, dDraftI = 0, dDraftS = 0;
    Fn f_p1 = nullptr, f_flt = nullptr, f_fltd = nullptr, f_gat = nullptr, f_p2 = nullptr, f_mv = nullptr, f_fin = nullptr, f_find = nullptr;
    Fn f_p1b[3] = {}, f_mvb[3] = {};
    Fn f_p1am = nullptr, f_amred = nullptr;
};

static SplitHead* g_sh_fns_holder = nullptr;
static Fn g_sh_p1 = nullptr, g_sh_flt = nullptr, g_sh_fltd = nullptr, g_sh_gat = nullptr, g_sh_p2 = nullptr, g_sh_mv = nullptr, g_sh_fin = nullptr, g_sh_find = nullptr;
static Fn g_sh_p1b[3] = {}, g_sh_mvb[3] = {};
static Fn g_sh_p1am = nullptr, g_sh_amred = nullptr, g_dh4_am = nullptr, g_dh4_mv = nullptr;
static void sh_compile() {
    if (g_sh_p1) return;
    Module* m = compile("split_head", SPLIT_HEAD_SRC, {strf("R1=%d", kShR1), strf("RU1=%d", kShRU1)});
    g_sh_p1 = function(m, "sh_pass1");
    g_sh_flt = function(m, "sh_filter");
    g_sh_fltd = function(m, "sh_filter_dyn");
    g_sh_gat = function(m, "sh_gather");
    g_sh_p2 = function(m, "sh_pass2");
    g_sh_mv = function(m, "sh_mv");
    g_sh_fin = function(m, "sh_finalize");
    g_sh_find = function(m, "sh_finalize_dyn");
    g_sh_p1b[0] = function(m, "sh_pass1_b2"); g_sh_p1b[1] = function(m, "sh_pass1_b3"); g_sh_p1b[2] = function(m, "sh_pass1_b4");
    g_sh_mvb[0] = function(m, "sh_mv_b2");    g_sh_mvb[1] = function(m, "sh_mv_b3");    g_sh_mvb[2] = function(m, "sh_mv_b4");
    g_sh_p1am = function(m, "sh_pass1_argmax");
    g_sh_amred = function(m, "sh_amax_reduce");
    g_dh4_am = function(m, "dh4_argmax");
    g_dh4_mv = function(m, "dh4_mv");
    (void)g_sh_fns_holder;
}

SplitHead* split_head_upload(const HostMat& h) {
    if (h.kind != MatKind::BF16 || h.rows < 1 || h.cols < 32 || (h.cols % 32) != 0) return nullptr;
    const int rows = h.rows, cols = h.cols, nb = cols / 32;
    if (nb > 1024) return nullptr;
    const int rb_a = ((cols + nb) + 15) & ~15;
    const int rb_b = ((cols / 2) + 15) & ~15;
    const u16* w = (const u16*)h.w.data();
    const double max_exc = linear_tune.p12_max_exc * (double)rows * (double)cols;
    const int nt = host_threads();
    std::vector<u8> A((size_t)rows * rb_a, 0), B((size_t)rows * rb_b, 0);
    std::vector<f32> eps_row((size_t)rows, 0.0f);
    std::vector<u32> cnt((size_t)rows, 0), rowptr((size_t)rows + 1, 0);
    std::vector<std::vector<u32>> tent((size_t)nt);
    std::vector<char> over((size_t)nt, 0);
    par_ranges(rows, nt, [&](int ti, int r0, int r1) {
        auto& ent_t = tent[(size_t)ti];
        for (int r = r0; r < r1; r++) {
            const u16* q = w + (size_t)r * cols;
            u8* ra = A.data() + (size_t)r * rb_a;
            u8* rb = B.data() + (size_t)r * rb_b;
            u8* re = ra + cols;
            u32 nx = 0;
            double err2 = 0.0, w2 = 0.0;
            bool nonfin = false;
            for (int j = 0; j < nb; j++) {
                int e[32], emax = 0;
                for (int k = 0; k < 32; k++) {
                    const u16 qk = q[32 * j + k];
                    e[k] = (qk >> 7) & 0xFF;
                    if (e[k] == 255) { e[k] = 0; nonfin = true; }
                    if (e[k] > emax) emax = e[k];
                }
                int E = emax;
                if (emax > 0) {
                    bool narrow = true;
                    for (int k = 0; k < 32; k++) narrow &= !(e[k] != 0 && e[k] < emax - 14);
                    if (!narrow) {
                        int best = -1;
                        for (int i = 0; i < 32; i++) {
                            if (!e[i]) continue;
                            int n = 0;
                            for (int k = 0; k < 32; k++) n += e[k] != 0 && e[k] <= e[i] && e[k] >= e[i] - 14;
                            if (n > best || (n == best && e[i] > E)) { best = n; E = e[i]; }
                        }
                    }
                }
                re[j] = (u8)E;
                const u32 Eb = (u32)E << 23;
                for (int k = 0; k < 32; k++) {
                    const int col = 32 * j + k;
                    const u16 qk = q[col];
                    const u32 tb = (u32)qk << 16;
                    f32 wt;
                    memcpy(&wt, &tb, 4);
                    if (!std::isfinite(wt)) nonfin = true;
                    else w2 += (double)wt * (double)wt;
                    const int d = E - e[k];
                    u8 cbyte = 0x78, fn = 0;
                    f32 wc = 0.0f;
                    if (e[k] != 0 && d >= 0 && d <= 14) {
                        cbyte = (u8)(((qk >> 8) & 0x80) | ((d & 15) << 3) | ((qk >> 4) & 7));
                        fn = (u8)(qk & 0x0F);
                        const u32 cb = (((u32)cbyte & 0x80u) << 24) + Eb - (((u32)cbyte & 0x78u) << 20) + ((((u32)cbyte & 0x07u) << 20) | 0x00080000u);
                        memcpy(&wc, &cb, 4);
                    } else {
                        ent_t.push_back(((u32)col << 16) | qk);
                        nx++;
                    }
                    ra[col] = cbyte;
                    if ((k & 1) == 0) rb[col >> 1] = fn;
                    else rb[col >> 1] |= (u8)(fn << 4);
                    if (!nonfin) {
                        const double df = (double)wt - (double)wc;
                        err2 += df * df;
                    }
                }
            }
            cnt[(size_t)r] = nx;
            eps_row[(size_t)r] = nonfin ? INFINITY : (f32)(std::sqrt(err2) * 1.001 + 5e-4 * std::sqrt(w2) + 1e-6);
        }
        (void)over;
    });
    std::vector<u32> ent;
    size_t total_exc = 0;
    for (int r = 0; r < rows; r++) { rowptr[(size_t)r + 1] = rowptr[(size_t)r] + cnt[(size_t)r]; total_exc += cnt[(size_t)r]; }
    if ((double)total_exc > max_exc || total_exc >= ((size_t)1 << 32)) return nullptr;
    ent.reserve(total_exc);
    for (auto& v : tent) ent.insert(ent.end(), v.begin(), v.end());
    if (rowptr[(size_t)rows] != ent.size()) die("split_head_upload: exception count mismatch");
    // Host bit-exact verification
    std::vector<char> bad((size_t)nt, 0);
    std::vector<std::string> msg((size_t)nt);
    par_ranges(rows, nt, [&](int ti, int r0, int r1) {
        for (int r = r0; r < r1; r++) {
            const u16* q = w + (size_t)r * cols;
            const u8* ra = A.data() + (size_t)r * rb_a;
            const u8* rb = B.data() + (size_t)r * rb_b;
            const u8* re = ra + cols;
            u32 p = rowptr[(size_t)r], pe = rowptr[(size_t)r + 1];
            for (int col = 0; col < cols; col++) {
                const u32 cbyte = ra[col];
                const u32 Eb = (u32)re[col >> 5] << 23;
                if ((cbyte & 0x78u) == 0x78u) {
                    if (p >= pe || (int)(ent[p] >> 16) != col || (u16)ent[p] != q[col]) {
                        msg[(size_t)ti] = strf("row %d col %d exception mismatch", r, col);
                        bad[(size_t)ti] = 1;
                        return;
                    }
                    p++;
                } else {
                    const u32 fn = (rb[col >> 1] >> ((col & 1) * 4)) & 15u;
                    const u32 bits = ((cbyte & 0x80u) << 24) + Eb - ((cbyte & 0x78u) << 20) + ((cbyte & 0x07u) << 20) + (fn << 16);
                    if (bits != ((u32)q[col] << 16)) {
                        msg[(size_t)ti] = strf("row %d col %d decode mismatch: 0x%08x vs 0x%04x", r, col, bits, q[col]);
                        bad[(size_t)ti] = 1;
                        return;
                    }
                }
            }
            if (p != pe) { msg[(size_t)ti] = strf("row %d leftover exceptions", r); bad[(size_t)ti] = 1; return; }
        }
    });
    for (int ti = 0; ti < nt; ti++) if (bad[(size_t)ti]) die("split_head_upload: %s", msg[(size_t)ti].c_str());

    sh_compile();
    SplitHead* sh = new SplitHead;
    sh->rows = rows; sh->cols = cols; sh->nb = nb; sh->rb_a = rb_a; sh->rb_b = rb_b;
    sh->T = (u32)((nb + 31) / 32 * 32);
    sh->grid1 = (u32)((rows + kShR1 - 1) / kShR1);
    sh->gridf = (u32)((rows + kShChunk - 1) / kShChunk);
    sh->n_exc = total_exc;
    sh->dA = alloc(A.size() + 64);
    sh->dB = alloc(B.size() + 64);
    upload(sh->dA, A.data(), A.size());
    upload(sh->dB, B.data(), B.size());
    const size_t tbytes = 4 * ((size_t)rows + 1 + total_exc);
    sh->dTab = alloc(tbytes + 64);
    upload(sh->dTab, rowptr.data(), 4 * ((size_t)rows + 1));
    if (!ent.empty()) {
        sh->dEnt = sh->dTab + 4 * ((size_t)rows + 1);
        upload(sh->dEnt, ent.data(), 4 * ent.size());
    }
    sh->dEps = alloc((size_t)rows * 4);
    upload(sh->dEps, eps_row.data(), (size_t)rows * 4);
    sh->dHi = alloc((size_t)rows * 4);
    sh->dPmax = alloc((size_t)sh->grid1 * 4);
    sh->dCnt = alloc((size_t)sh->gridf * 4);
    sh->dStage = alloc((size_t)sh->gridf * kShChunk * 4);
    sh->dSurvIds = alloc((size_t)kShMaxSurv * 4);
    sh->dSurvVal = alloc((size_t)kShMaxSurv * 4);
    sh->dSurvN = alloc(16);
    sh->f_p1 = g_sh_p1; sh->f_flt = g_sh_flt; sh->f_fltd = g_sh_fltd; sh->f_gat = g_sh_gat;
    sh->f_p2 = g_sh_p2; sh->f_mv = g_sh_mv; sh->f_fin = g_sh_fin; sh->f_find = g_sh_find;
    sh->f_p1am = g_sh_p1am; sh->f_amred = g_sh_amred;
    for (int i = 0; i < 3; i++) { sh->f_p1b[i] = g_sh_p1b[i]; sh->f_mvb[i] = g_sh_mvb[i]; }
    return sh;
}

void split_head_release(SplitHead* sh) {
    if (!sh) return;
    for (dptr p : {sh->dA, sh->dB, sh->dTab, sh->dEps, sh->dHi, sh->dPmax, sh->dHiB, sh->dPmaxB, sh->dDraftV, sh->dDraftI, sh->dDraftS,
                   sh->dCnt, sh->dStage, sh->dSurvIds, sh->dSurvVal, sh->dSurvN})
        if (p) release(p);
    delete sh;
}
int split_head_rows(const SplitHead* sh) { return sh->rows; }
int split_head_cols(const SplitHead* sh) { return sh->cols; }

void split_head_mv(const SplitHead* sh, dptr x, dptr y) {
    if (!sh || !x || !y) die("split_head_mv: null pointer");
    if (x & 15) die("split_head_mv: x not 16-byte aligned");
    dptr xp = sh->n_exc ? sh->dTab : 0;
    const u32 nw = sh->T / 32;
    const u32 shmem = 4u * (u32)kShR1 * nw;
    void* args[] = {(void*)&sh->dA, (void*)&sh->dB, &xp, (void*)&sh->dEnt, &x, &y,
                    (void*)&sh->rows, (void*)&sh->nb, (void*)&sh->cols, (void*)&sh->rb_a, (void*)&sh->rb_b};
    launch(sh->f_mv, sh->grid1, 1, 1, sh->T, 1, 1, shmem, args);
}

void split_head_cands(const SplitHead* sh, dptr x, f32 delta, dptr out, int cap) {
    if (!sh || !x || !out) die("split_head_cands: null pointer");
    if (x & 15) die("split_head_cands: x not 16-byte aligned");
    const u32 nw = sh->T / 32;
    const u32 shmem1 = 4u * ((u32)kShR1 + 1u) * nw;
    const u32 shmem2 = 4u * nw;
    int g1 = (int)sh->grid1, gf = (int)sh->gridf;
    dptr xp = sh->n_exc ? sh->dTab : 0;
    void* a1[] = {(void*)&sh->dA, (void*)&sh->dEps, &x, (void*)&sh->dHi, (void*)&sh->dPmax,
                  (void*)&sh->rows, (void*)&sh->nb, (void*)&sh->cols, (void*)&sh->rb_a};
    launch(sh->f_p1, sh->grid1, 1, 1, sh->T, 1, 1, shmem1, a1);
    void* af[] = {(void*)&sh->dHi, (void*)&sh->rows, (void*)&sh->dPmax, &g1, &delta, (void*)&sh->dCnt, (void*)&sh->dStage};
    launch(sh->f_flt, sh->gridf, 1, 1, 256u, 1, 1, 0, af);
    void* ag[] = {(void*)&sh->dCnt, &gf, (void*)&sh->dStage, (void*)&sh->dSurvIds, (void*)&sh->dSurvN};
    launch(sh->f_gat, sh->gridf, 1, 1, 256u, 1, 1, 0, ag);
    void* a2[] = {(void*)&sh->dA, (void*)&sh->dB, &xp, (void*)&sh->dEnt, &x, (void*)&sh->dSurvIds, (void*)&sh->dSurvN, (void*)&sh->dSurvVal,
                  (void*)&sh->nb, (void*)&sh->cols, (void*)&sh->rb_a, (void*)&sh->rb_b};
    launch(sh->f_p2, 256u, 1, 1, sh->T, 1, 1, shmem2, a2);
    void* a3[] = {(void*)&sh->dSurvIds, (void*)&sh->dSurvVal, (void*)&sh->dSurvN, &delta, &out, &cap};
    launch(sh->f_fin, 1u, 1, 1, 256u, 1, 1, 0, a3);
}

void split_head_cands_dyn(const SplitHead* sh, dptr x, dptr delta_dev, dptr out, int cap) {
    if (!sh || !x || !delta_dev || !out) die("split_head_cands_dyn: null pointer");
    if (x & 15) die("split_head_cands_dyn: x not 16-byte aligned");
    const u32 nw = sh->T / 32;
    const u32 shmem1 = 4u * ((u32)kShR1 + 1u) * nw;
    const u32 shmem2 = 4u * nw;
    int g1 = (int)sh->grid1, gf = (int)sh->gridf;
    dptr xp = sh->n_exc ? sh->dTab : 0;
    void* a1[] = {(void*)&sh->dA, (void*)&sh->dEps, &x, (void*)&sh->dHi, (void*)&sh->dPmax,
                  (void*)&sh->rows, (void*)&sh->nb, (void*)&sh->cols, (void*)&sh->rb_a};
    launch(sh->f_p1, sh->grid1, 1, 1, sh->T, 1, 1, shmem1, a1);
    void* af[] = {(void*)&sh->dHi, (void*)&sh->rows, (void*)&sh->dPmax, &g1, &delta_dev, (void*)&sh->dCnt, (void*)&sh->dStage};
    launch(sh->f_fltd, sh->gridf, 1, 1, 256u, 1, 1, 0, af);
    void* ag[] = {(void*)&sh->dCnt, &gf, (void*)&sh->dStage, (void*)&sh->dSurvIds, (void*)&sh->dSurvN};
    launch(sh->f_gat, sh->gridf, 1, 1, 256u, 1, 1, 0, ag);
    void* a2[] = {(void*)&sh->dA, (void*)&sh->dB, &xp, (void*)&sh->dEnt, &x, (void*)&sh->dSurvIds, (void*)&sh->dSurvN, (void*)&sh->dSurvVal,
                  (void*)&sh->nb, (void*)&sh->cols, (void*)&sh->rb_a, (void*)&sh->rb_b};
    launch(sh->f_p2, 256u, 1, 1, sh->T, 1, 1, shmem2, a2);
    void* a3[] = {(void*)&sh->dSurvIds, (void*)&sh->dSurvVal, (void*)&sh->dSurvN, &delta_dev, &out, &cap};
    launch(sh->f_find, 1u, 1, 1, 256u, 1, 1, 0, a3);
}

void split_head_mv_batch(const SplitHead* sh, dptr x, int B, dptr y) {
    if (!sh || !x || !y) die("split_head_mv_batch: null pointer");
    if (B < 1 || B > 4) die("split_head_mv_batch: B = %d outside 1..4", B);
    if (x & 15) die("split_head_mv_batch: x not 16-byte aligned");
    if (B == 1) { split_head_mv(sh, x, y); return; }
    dptr xp = sh->n_exc ? sh->dTab : 0;
    const u32 nw = sh->T / 32;
    const u32 shmem = 4u * (u32)B * (u32)kShR1 * nw;
    void* args[] = {(void*)&sh->dA, (void*)&sh->dB, &xp, (void*)&sh->dEnt, &x, &y,
                    (void*)&sh->rows, (void*)&sh->nb, (void*)&sh->cols, (void*)&sh->rb_a, (void*)&sh->rb_b};
    launch(sh->f_mvb[B - 2], sh->grid1, 1, 1, sh->T, 1, 1, shmem, args);
}

void split_head_cands_batch(const SplitHead* sh, dptr x, int B, f32 delta, const dptr* outs, int cap) {
    if (!sh || !x || !outs) die("split_head_cands_batch: null pointer");
    if (B < 1 || B > 4) die("split_head_cands_batch: B = %d outside 1..4", B);
    if (x & 15) die("split_head_cands_batch: x not 16-byte aligned");
    if (B == 1) { split_head_cands(sh, x, delta, outs[0], cap); return; }
    if (!sh->dHiB) {
        sh->dHiB = alloc((size_t)4 * (size_t)sh->rows * 4);
        sh->dPmaxB = alloc((size_t)4 * (size_t)sh->grid1 * 4);
    }
    const u32 nw = sh->T / 32;
    const u32 shmem1 = 4u * ((u32)B * (u32)kShR1 + 1u) * nw;
    const u32 shmem2 = 4u * nw;
    int g1 = (int)sh->grid1, gf = (int)sh->gridf;
    dptr xp = sh->n_exc ? sh->dTab : 0;
    void* a1[] = {(void*)&sh->dA, (void*)&sh->dEps, &x, (void*)&sh->dHiB, (void*)&sh->dPmaxB,
                  (void*)&sh->rows, (void*)&sh->nb, (void*)&sh->cols, (void*)&sh->rb_a};
    launch(sh->f_p1b[B - 2], sh->grid1, 1, 1, sh->T, 1, 1, shmem1, a1);
    for (int b = 0; b < B; b++) {
        if (!outs[b]) die("split_head_cands_batch: null outs[%d]", b);
        dptr hi_b = sh->dHiB + (dptr)((size_t)b * (size_t)sh->rows * 4);
        dptr pm_b = sh->dPmaxB + (dptr)((size_t)b * (size_t)sh->grid1 * 4);
        dptr x_b = x + (dptr)((size_t)b * (size_t)sh->cols * 4);
        dptr out_b = outs[b];
        void* af[] = {&hi_b, (void*)&sh->rows, &pm_b, &g1, &delta, (void*)&sh->dCnt, (void*)&sh->dStage};
        launch(sh->f_flt, sh->gridf, 1, 1, 256u, 1, 1, 0, af);
        void* ag[] = {(void*)&sh->dCnt, &gf, (void*)&sh->dStage, (void*)&sh->dSurvIds, (void*)&sh->dSurvN};
        launch(sh->f_gat, sh->gridf, 1, 1, 256u, 1, 1, 0, ag);
        void* a2[] = {(void*)&sh->dA, (void*)&sh->dB, &xp, (void*)&sh->dEnt, &x_b, (void*)&sh->dSurvIds, (void*)&sh->dSurvN, (void*)&sh->dSurvVal,
                      (void*)&sh->nb, (void*)&sh->cols, (void*)&sh->rb_a, (void*)&sh->rb_b};
        launch(sh->f_p2, 256u, 1, 1, sh->T, 1, 1, shmem2, a2);
        void* a3[] = {(void*)&sh->dSurvIds, (void*)&sh->dSurvVal, (void*)&sh->dSurvN, &delta, &out_b, &cap};
        launch(sh->f_fin, 1u, 1, 1, 256u, 1, 1, 0, a3);
    }
}

void split_head_cands_batch_dyn(const SplitHead* sh, dptr x, int B, dptr delta_dev, const dptr* outs, int cap) {
    if (!sh || !x || !delta_dev || !outs) die("split_head_cands_batch_dyn: null pointer");
    if (B < 1 || B > 4) die("split_head_cands_batch_dyn: B = %d outside 1..4", B);
    if (x & 15) die("split_head_cands_batch_dyn: x not 16-byte aligned");
    if (B == 1) { split_head_cands_dyn(sh, x, delta_dev, outs[0], cap); return; }
    if (!sh->dHiB) {
        sh->dHiB = alloc((size_t)4 * (size_t)sh->rows * 4);
        sh->dPmaxB = alloc((size_t)4 * (size_t)sh->grid1 * 4);
    }
    const u32 nw = sh->T / 32;
    const u32 shmem1 = 4u * ((u32)B * (u32)kShR1 + 1u) * nw;
    const u32 shmem2 = 4u * nw;
    int g1 = (int)sh->grid1, gf = (int)sh->gridf;
    dptr xp = sh->n_exc ? sh->dTab : 0;
    void* a1[] = {(void*)&sh->dA, (void*)&sh->dEps, &x, (void*)&sh->dHiB, (void*)&sh->dPmaxB,
                  (void*)&sh->rows, (void*)&sh->nb, (void*)&sh->cols, (void*)&sh->rb_a};
    launch(sh->f_p1b[B - 2], sh->grid1, 1, 1, sh->T, 1, 1, shmem1, a1);
    for (int b = 0; b < B; b++) {
        if (!outs[b]) die("split_head_cands_batch_dyn: null outs[%d]", b);
        dptr hi_b = sh->dHiB + (dptr)((size_t)b * (size_t)sh->rows * 4);
        dptr pm_b = sh->dPmaxB + (dptr)((size_t)b * (size_t)sh->grid1 * 4);
        dptr x_b = x + (dptr)((size_t)b * (size_t)sh->cols * 4);
        dptr out_b = outs[b];
        void* af[] = {&hi_b, (void*)&sh->rows, &pm_b, &g1, &delta_dev, (void*)&sh->dCnt, (void*)&sh->dStage};
        launch(sh->f_fltd, sh->gridf, 1, 1, 256u, 1, 1, 0, af);
        void* ag[] = {(void*)&sh->dCnt, &gf, (void*)&sh->dStage, (void*)&sh->dSurvIds, (void*)&sh->dSurvN};
        launch(sh->f_gat, sh->gridf, 1, 1, 256u, 1, 1, 0, ag);
        void* a2[] = {(void*)&sh->dA, (void*)&sh->dB, &xp, (void*)&sh->dEnt, &x_b, (void*)&sh->dSurvIds, (void*)&sh->dSurvN, (void*)&sh->dSurvVal,
                      (void*)&sh->nb, (void*)&sh->cols, (void*)&sh->rb_a, (void*)&sh->rb_b};
        launch(sh->f_p2, 256u, 1, 1, sh->T, 1, 1, shmem2, a2);
        void* a3[] = {(void*)&sh->dSurvIds, (void*)&sh->dSurvVal, (void*)&sh->dSurvN, &delta_dev, &out_b, &cap};
        launch(sh->f_find, 1u, 1, 1, 256u, 1, 1, 0, a3);
    }
}

void split_head_draft_argmax(const SplitHead* sh, dptr x, dptr out3) {
    if (!sh || !x || !out3) die("split_head_draft_argmax: null pointer");
    if (x & 15) die("split_head_draft_argmax: x not 16-byte aligned");
    if (!sh->dDraftV) {
        sh->dDraftV = alloc((size_t)sh->grid1 * 4);
        sh->dDraftI = alloc((size_t)sh->grid1 * 4);
        sh->dDraftS = alloc((size_t)sh->grid1 * 4);
    }
    const u32 nw = sh->T / 32;
    const u32 shmem = 4u * (u32)kShR1 * nw;
    int m = (int)sh->grid1;
    void* a1[] = {(void*)&sh->dA, &x, (void*)&sh->dDraftV, (void*)&sh->dDraftI, (void*)&sh->dDraftS,
                  (void*)&sh->rows, (void*)&sh->nb, (void*)&sh->cols, (void*)&sh->rb_a};
    launch(sh->f_p1am, sh->grid1, 1, 1, sh->T, 1, 1, shmem, a1);
    void* a2[] = {(void*)&sh->dDraftV, (void*)&sh->dDraftI, (void*)&sh->dDraftS, &m, &out3};
    launch(sh->f_amred, 1u, 1, 1, 256u, 1, 1, 0, a2);
}

// ---- 4-bit symmetric draft head
struct DraftHead4 {
    int rows = 0, cols = 0, nb = 0, q_rb = 0;
    u32 T = 0, grid = 0;
    size_t vram = 0;
    dptr dQ = 0, dS = 0, dPv = 0, dPi = 0, dPs = 0;
    Fn f_am = nullptr, f_mv = nullptr, f_red = nullptr;
};

DraftHead4* draft_head4_create(int rows, int cols) {
    if (rows < 1 || cols < 32 || (cols % 32) != 0 || cols > 32768)
        die("draft_head4_create: invalid shape %dx%d", rows, cols);
    sh_compile();
    DraftHead4* dh = new DraftHead4;
    dh->rows = rows;
    dh->cols = cols;
    dh->nb = cols / 32;
    dh->q_rb = cols / 2; // multiple of 16 bytes since cols % 32 == 0
    dh->T = (u32)((dh->nb + 31) / 32 * 32);
    dh->grid = (u32)((rows + kShR1 - 1) / kShR1);
    const size_t q_bytes = (size_t)rows * (size_t)dh->q_rb;
    const size_t s_bytes = (size_t)rows * (size_t)dh->nb * 2;
    const size_t p_bytes = (size_t)dh->grid * 4;
    dh->dQ = alloc(q_bytes);
    dh->dS = alloc(s_bytes);
    dh->dPv = alloc(p_bytes);
    dh->dPi = alloc(p_bytes);
    dh->dPs = alloc(p_bytes);
    dh->vram = q_bytes + s_bytes + 3 * p_bytes;
    dh->f_am = g_dh4_am;
    dh->f_mv = g_dh4_mv;
    dh->f_red = g_sh_amred;
    return dh;
}

void draft_head4_upload_chunk(DraftHead4* dh, int row0, int nrows, const u16* w_bf16) {
    if (!dh || !w_bf16) die("draft_head4_upload_chunk: null pointer");
    if (row0 < 0 || nrows < 0 || row0 + nrows > dh->rows) die("draft_head4_upload_chunk: range [%d,+%d) out of %d", row0, nrows, dh->rows);
    if (nrows == 0) return;
    const int nb = dh->nb, cols = dh->cols, q_rb = dh->q_rb;
    std::vector<u8> qbuf((size_t)nrows * (size_t)q_rb);
    std::vector<u16> sbuf((size_t)nrows * (size_t)nb);
    const int nt = host_threads();
    par_ranges(nrows, nt, [&](int, int r0, int r1) {
        for (int r = r0; r < r1; r++) {
            const u16* src = w_bf16 + (size_t)r * (size_t)cols;
            u8* qd = qbuf.data() + (size_t)r * (size_t)q_rb;
            u16* sd = sbuf.data() + (size_t)r * (size_t)nb;
            for (int j = 0; j < nb; j++) {
                float vals[32];
                float amax = 0.0f;
                for (int k = 0; k < 32; k++) {
                    const u32 bits = (u32)src[32 * j + k] << 16;
                    float v;
                    memcpy(&v, &bits, 4);
                    if (!std::isfinite(v)) v = 0.0f;
                    vals[k] = v;
                    const float av = std::fabs(v);
                    if (av > amax) amax = av;
                }
                const float s_raw = amax > 0.0f ? amax / 7.0f : 0.0f;
                u32 sb;
                memcpy(&sb, &s_raw, 4);
                sb = (sb + 0x7FFFu + ((sb >> 16) & 1u)) & 0xFFFF0000u; // round-to-nearest-even BF16
                float s;
                memcpy(&s, &sb, 4);
                sd[j] = (u16)(sb >> 16);
                const float inv_s = s > 0.0f ? (1.0f / s) : 0.0f;
                u8* qout = qd + 16 * j;
                for (int k = 0; k < 32; k += 2) {
                    auto q4 = [&](float v) -> u8 {
                        if (inv_s == 0.0f) return 8u;
                        int q = (int)std::lrintf(v * inv_s);
                        if (q < -7) q = -7;
                        if (q > 7) q = 7;
                        return (u8)(q + 8);
                    };
                    qout[k >> 1] = (u8)(q4(vals[k]) | (q4(vals[k + 1]) << 4));
                }
            }
        }
    });
    upload(dh->dQ + (dptr)((size_t)row0 * (size_t)q_rb), qbuf.data(), qbuf.size());
    upload(dh->dS + (dptr)((size_t)row0 * (size_t)nb * 2), sbuf.data(), sbuf.size() * 2);
}

DraftHead4* draft_head4_upload_bf16(const u16* w_bf16, int rows, int cols) {
    DraftHead4* dh = draft_head4_create(rows, cols);
    draft_head4_upload_chunk(dh, 0, rows, w_bf16);
    return dh;
}

void draft_head4_release(DraftHead4* dh) {
    if (!dh) return;
    for (dptr p : {dh->dQ, dh->dS, dh->dPv, dh->dPi, dh->dPs})
        if (p) release(p);
    delete dh;
}

size_t draft_head4_vram_bytes(const DraftHead4* dh) { return dh ? dh->vram : 0; }
int draft_head4_rows(const DraftHead4* dh) { return dh ? dh->rows : 0; }

void draft_head4_argmax(const DraftHead4* dh, dptr x, dptr out3) {
    if (!dh || !x || !out3) die("draft_head4_argmax: null pointer");
    if (x & 15) die("draft_head4_argmax: x not 16-byte aligned");
    const u32 nw = dh->T / 32;
    const u32 shmem = 4u * (u32)kShR1 * nw;
    int m = (int)dh->grid;
    void* a1[] = {(void*)&dh->dQ, (void*)&dh->dS, &x, (void*)&dh->dPv, (void*)&dh->dPi, (void*)&dh->dPs,
                  (void*)&dh->rows, (void*)&dh->nb, (void*)&dh->q_rb};
    launch(dh->f_am, dh->grid, 1, 1, dh->T, 1, 1, shmem, a1);
    void* a2[] = {(void*)&dh->dPv, (void*)&dh->dPi, (void*)&dh->dPs, &m, &out3};
    launch(dh->f_red, 1u, 1, 1, 256u, 1, 1, 0, a2);
}

void draft_head4_mv(const DraftHead4* dh, dptr x, dptr y) {
    if (!dh || !x || !y) die("draft_head4_mv: null pointer");
    if (x & 15) die("draft_head4_mv: x not 16-byte aligned");
    const u32 nw = dh->T / 32;
    const u32 shmem = 4u * (u32)kShR1 * nw;
    void* a1[] = {(void*)&dh->dQ, (void*)&dh->dS, &x, &y, (void*)&dh->rows, (void*)&dh->nb, (void*)&dh->q_rb};
    launch(dh->f_mv, dh->grid, 1, 1, dh->T, 1, 1, shmem, a1);
}

} // namespace nc::gpu
