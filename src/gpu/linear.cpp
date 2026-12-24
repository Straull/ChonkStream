// linear.cpp — see linear.h. The mat-vec is kernel "C" (the third design measured for it; rationale below).
#include "linear.h"
#include "mix11.h"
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

// E4M3 byte k of w: the fp32 pattern of its value * 2^-120 (exact, subnormal codes too), times 2^120
__device__ __forceinline__ float dec(u32 w, int k) { return __fmul_rn(__uint_as_float((u32)((int)(w << (24 - 8 * k)) >> 4) & 0x87F00000u), 1.329227995784915872903807060280344576e36f); }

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
#if L2PRE
    if (active) {                                      // the first row of this thread block; loads only
        const size_t off = (size_t)(blockIdx.x * R) * (size_t)rb;
        asm volatile("prefetch.global.L2 [%0];" :: "l"(W + 32 * tb + off));
        asm volatile("prefetch.global.L2 [%0];" :: "l"(W + cols + 16 * tb + off));
    }
#endif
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
                                 float a0, float a1, float a2, float b0, float b1, float b2, const unsigned* run_if) {
    // cuda.h "CONDITIONAL LAUNCHES": the word is read first and tested before the first store (the load overlaps the
    // loads of the streams)
    const unsigned run = run_if ? *(const volatile unsigned*)run_if : 1u;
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
    if (run != 1u) return;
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

// ------------------------------------------------------------------------------------------------ single-launch FFN
// y = W2 act(W1 x) in ONE launch on FP8 W1 (row-major, as mat_upload) and a COLUMN-STORED FP8 W2 (mat_upload_cols:
// WT[c][r] = byte of W2[r][c], ST[b][r] = scale byte of W2's row r, column block b). Every output is the value kernel C
// (MV_SRC) gives in ffn(): same products, same 4 fma chains per 32-column block in increasing column order, same
// scaling, the same warp xor-butterfly tree and warp order, starting from +0 (see linear.h "SINGLE-LAUNCH FFN").
// Work items are taken in increasing order from a counter by single warps (dynamic, so a warp that waits only waits
// for items already taken by running warps: no deadlock whatever the number of resident warps):
//   items [0, n1)       phase 1: R1 rows of W1 -> tmp = act(W1 x) for those hidden units; counts done[block of 32]
//   items [n1, n1 + n2) phase 2: (LPS adjacent tree positions of group g, chunk of 32 RPL output rows): waits for the
//                       blocks' phase-1 items, builds each block's nonzero mask from its 32 hidden values, evaluates its
//                       chains over the columns whose hidden value is not +0 and its scale -> P; the last item of a
//                       (group, chunk) forms the group's tree -> G[g]; the last group of a chunk adds them in order -> y.
// A column whose hidden value is +0 contributes fma(w, +0, p) = p unless p is -0 (then +0 when w >= +0): skipping it
// can only change the SIGN OF A ZERO chain, and that sign never reaches y (linear.h "Why skipping is exact").
// Counters (layout below): the last warp to exit resets them, so every launch starts from zeros; ctr[CTR_ERR] counts
// waits that hit the bound (never reset).
const char* FFN1_SRC = R"KS(
typedef unsigned int u32;
typedef unsigned long long u64;
__device__ __forceinline__ float sc1(u32 s) { return __uint_as_float(((s >> 1) + 64u) << 23); }
__device__ __forceinline__ float sc2(u32 s) { return __uint_as_float(((s - (s >> 1)) + 63u) << 23); }
__device__ __forceinline__ float dec(u32 w, int k) {
    u32 b = w >> (8 * k);
    float f = __uint_as_float(((b & 0x7Fu) << 20) + 0x3C000000u);
    f = (b & 0x78u) ? f : fmaf(f, 2.0f, -0.015625f);
    return __uint_as_float(__float_as_uint(f) | ((b & 0x80u) << 24));
}
// counters: [0] items, [1] exiting warps, [CTR_D + b] phase-1 items done for block b, [CTR_TG + g * nrc + rc] subtrees
// done for (group, row chunk), [CTR_TR + rc] groups done for a row chunk, [CTR_ERR] expired waits (never reset)
#define CTR_D 64
#define CTR_TG 1088
#define CTR_TR 9280
#define CTR_ERR 16383
#define PSUM4(p) __fadd_rn(__fadd_rn((p)[0], (p)[1]), __fadd_rn((p)[2], (p)[3]))
#define FULL 0xffffffffu
// R1: W1 rows per phase-1 item. Phase 2: RPL output rows per lane (4: u32 loads, 8: uint2), LPS blocks (adjacent tree
// positions) per item, CB column loads issued together. NQ = 32 / LPS subtrees per group of 32 blocks.
#define NQ (32 / LPS)
#if RPL == 8
typedef uint2 RowW;
#define WGET(w, i) ((i) < 4 ? (w).x >> (8 * (i)) : (w).y >> (8 * ((i) - 4)))
#else
typedef u32 RowW;
#define WGET(w, i) ((w) >> (8 * (i)))
#endif
__device__ __forceinline__ float decb(u32 b) {     // dec() on the low byte
    float f = __uint_as_float(((b & 0x7Fu) << 20) + 0x3C000000u);
    f = (b & 0x78u) ? f : fmaf(f, 2.0f, -0.015625f);
    return __uint_as_float(__float_as_uint(f) | ((b & 0x80u) << 24));
}

extern "C" __global__ void __launch_bounds__(256, MINB) ffn1(
        const unsigned char* __restrict__ W1, const unsigned char* __restrict__ S1, const float* __restrict__ x,
        float* tmp, const unsigned char* __restrict__ WT, const unsigned char* __restrict__ ST, float* P, float* G,
        float* y, u32* ctr, u64* stat, int D, int H, int nw1, int n1, int n2, int nrc, int nw2, int segg, float clampv, int fault) {
    const int lane = threadIdx.x & 31;
    const int nb1 = D >> 5, nb2 = H >> 5;
    for (;;) {
        int it = 0;
        if (lane == 0) it = (int)atomicAdd(&ctr[0], 1u);
        it = __shfl_sync(FULL, it, 0);
        if (it >= n1 + n2) break;
        if (it < n1) {
            // ------------------------------------------------ phase 1: rows [R1*it, R1*it + R1) of W1, one warp
            const int row0 = R1 * it;
            float t[R1][NBATCH];
#pragma unroll
            for (int rl = 0; rl < R1; ++rl)
#pragma unroll
                for (int bb = 0; bb < NBATCH; ++bb) t[rl][bb] = 0.f;
            for (int k = 0; k < nw1; ++k) {
                const int b = 32 * k + lane;
                const bool act = b < nb1;
                uint4 q0[R1], q1[R1]; u32 ws[R1];
#pragma unroll
                for (int rl = 0; rl < R1; ++rl) {
                    const int row = min(row0 + rl, H - 1);
                    if (act) {
                        const uint4* q = (const uint4*)(W1 + (size_t)row * D + 32 * (size_t)b);
                        q0[rl] = q[0]; q1[rl] = q[1];
                        ws[rl] = S1[(size_t)row * nb1 + b];
                    }
                }
#pragma unroll
                for (int bb = 0; bb < NBATCH; ++bb) {
                    float xr[32];
                    if (act) {
                        const float4* xp = (const float4*)(x + (size_t)bb * D + 32 * (size_t)b);
#pragma unroll
                        for (int i = 0; i < 8; ++i) { float4 v = xp[i]; xr[4 * i] = v.x; xr[4 * i + 1] = v.y; xr[4 * i + 2] = v.z; xr[4 * i + 3] = v.w; }
                    } else {
#pragma unroll
                        for (int i = 0; i < 32; ++i) xr[i] = 0.f;
                    }
#pragma unroll
                    for (int rl = 0; rl < R1; ++rl) {
                        float v = 0.f;
                        if (act) {
                            float p[4] = {0.f, 0.f, 0.f, 0.f};
                            const u32 wd[8] = {q0[rl].x, q0[rl].y, q0[rl].z, q0[rl].w, q1[rl].x, q1[rl].y, q1[rl].z, q1[rl].w};
#pragma unroll
                            for (int wi = 0; wi < 8; ++wi)
#pragma unroll
                                for (int kk = 0; kk < 4; ++kk) p[kk] = fmaf(dec(wd[wi], kk), xr[4 * wi + kk], p[kk]);
                            v = __fmul_rn(__fmul_rn(PSUM4(p), sc1(ws[rl])), sc2(ws[rl]));
                        }
#pragma unroll
                        for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(FULL, v, o));
                        t[rl][bb] = __fadd_rn(t[rl][bb], v);      // warp sums in warp order, from +0
                    }
                }
            }
#pragma unroll
            for (int rl = 0; rl < R1; ++rl)
#pragma unroll
                for (int bb = 0; bb < NBATCH; ++bb)
                    if (lane == rl + R1 * bb && row0 + rl < H) {
                        float u = t[rl][bb];
                        const float c = clampv * tanhf(u / clampv);
                        u = u > 0.f ? c * c : 0.f;
                        tmp[(size_t)bb * H + row0 + rl] = u;
                    }
            __threadfence();
            __syncwarp();
#if W2PRE
            // the warp that completes a block of 32 hidden units prefetches the columns of W2 that phase 2 will read
            // (hidden value not +0) and the block's scale bytes
            {
                int done = 0;
                if (lane == 0) done = atomicAdd(&ctr[CTR_D + row0 / 32], 1u) == 32 / R1 - 1;
                if (__shfl_sync(FULL, done, 0)) {
                    __threadfence();
                    const int b = row0 / 32;
                    const bool nz = __float_as_uint(__ldcg(tmp + 32 * (size_t)b + lane)) != 0u;
                    for (int o = 32 * lane; o < D; o += 1024) asm volatile("prefetch.global.L2 [%0];" :: "l"(ST + (size_t)b * D + o));
                    if (nz) for (int o = 0; o < D; o += 32) asm volatile("prefetch.global.L2 [%0];" :: "l"(WT + (size_t)(32 * b + lane) * D + o));
                }
            }
#else
            if (lane == 0) atomicAdd(&ctr[CTR_D + row0 / 32], 1u);
#endif
        } else {
            // ------------------------------------------------ phase 2: subtree q (positions LPS q ..) of group g,
            // output rows [32 RPL rc, +32 RPL)
            const int j = it - n1, g = j / (NQ * nrc), rem = j % (NQ * nrc), q = rem / nrc, rc = rem % nrc;
            const int r = 32 * RPL * rc + RPL * lane;
            const bool rok = r < D;
            if (lane == 0) {
                const u32 need = n1 ? (u32)(32 / R1) : 0u;
#pragma unroll
                for (int i = 0; i < LPS; ++i) {
                    const int b = 32 * g + (int)(__brev((unsigned)(LPS * q + i)) >> 27);
                    if (b >= nb2) continue;
                    volatile u32* dp = &ctr[CTR_D + b];
                    for (u32 n = 0; *dp < need; ++n) {
                        if (n > (1u << 20)) { atomicAdd(&ctr[CTR_ERR], 1u); break; }
                        __nanosleep(32);
                    }
                }
                __threadfence();
            }
            __syncwarp();
            // one batch row at a time (its own nonzero columns; the bytes of the other rows come from L1)
            for (int bb = 0; bb < NBATCH; ++bb) {
                float hv[LPS];
                u32 m[LPS];
#pragma unroll
                for (int i = 0; i < LPS; ++i) {
                    const int b = 32 * g + (int)(__brev((unsigned)(LPS * q + i)) >> 27);
                    hv[i] = b < nb2 ? __ldcg(tmp + (size_t)bb * H + 32 * (size_t)b + lane) : 0.f;
                    const u32 hb = __float_as_uint(hv[i]);
                    const bool nz = (fault & 3) == 1 ? (hb & 0x7F800000u) != 0u : hb != 0u;   // fault 1 (tests): denormals skipped too
                    m[i] = (fault & 16) && b < nb2 ? FULL : __ballot_sync(FULL, nz);           // fault 16 (timing only): every column
                }
                u64 cnt = 0, tot = 0;
                float s0[RPL], s1[RPL], val[RPL];
#pragma unroll
                for (int i = 0; i < LPS; ++i) {
                    const int b = 32 * g + (int)(__brev((unsigned)(LPS * q + i)) >> 27);
#pragma unroll
                    for (int e4 = 0; e4 < RPL; ++e4) val[e4] = 0.f;
                    cnt += __popc(m[i]);
                    tot += b < nb2 ? 32u : 0u;
                    if (m[i]) {
                        const RowW sw = rok ? *(const RowW*)(ST + (size_t)b * D + r) : RowW{};
                        float p[RPL][4];
#pragma unroll
                        for (int e = 0; e < RPL; ++e) p[e][0] = p[e][1] = p[e][2] = p[e][3] = 0.f;
                        const unsigned char* wc = WT + (size_t)(32 * b) * D + r;
                        // the nonzero columns in chain-major order (chain qc = columns qc, qc + 4, ...), CB at a
                        // time: loads first, then the fmas; every chain sees its columns in increasing order
                        u32 mm = __reduce_or_sync(FULL, ((m[i] >> lane) & 1u) << (((lane & 3) << 3) | (lane >> 2)));
                        while (mm) {
                            int cc[CB]; RowW ww[CB];
#pragma unroll
                            for (int e = 0; e < CB; ++e) {
                                if (mm) {
                                    const int kk = __ffs(mm) - 1;
                                    mm &= mm - 1;
                                    cc[e] = ((kk & 7) << 2) | (kk >> 3);
                                    ww[e] = rok ? *(const RowW*)(wc + (size_t)cc[e] * D) : RowW{};
                                } else cc[e] = -1;
                            }
#pragma unroll
                            for (int e = 0; e < CB; ++e) {
                                if (cc[e] >= 0) {
                                    const int qc = cc[e] & 3;
                                    const float h = __shfl_sync(FULL, hv[i], cc[e]);
#pragma unroll
                                    for (int e4 = 0; e4 < RPL; ++e4) {
                                        const float f = decb(WGET(ww[e], e4));
                                        if (qc == 0) p[e4][0] = fmaf(f, h, p[e4][0]);
                                        else if (qc == 1) p[e4][1] = fmaf(f, h, p[e4][1]);
                                        else if (qc == 2) p[e4][2] = fmaf(f, h, p[e4][2]);
                                        else p[e4][3] = fmaf(f, h, p[e4][3]);
                                    }
                                }
                            }
                        }
#pragma unroll
                        for (int e4 = 0; e4 < RPL; ++e4) {
                            const u32 s = WGET(sw, e4) & 0xFFu;
                            val[e4] = __fmul_rn(__fmul_rn(PSUM4(p[e4]), sc1(s)), sc2(s));
                        }
                    }
                    // adjacent positions combine first (lane 0's butterfly in bit-reversed order): a binary counter
                    if (LPS > 1) {
                        if (!(i & 1)) { for (int e4 = 0; e4 < RPL; ++e4) s0[e4] = val[e4]; }
                        else {
                            for (int e4 = 0; e4 < RPL; ++e4) val[e4] = __fadd_rn(s0[e4], val[e4]);
                            if (LPS > 2 && !(i & 2)) { for (int e4 = 0; e4 < RPL; ++e4) s1[e4] = val[e4]; }
                            else if (LPS > 2) { for (int e4 = 0; e4 < RPL; ++e4) val[e4] = __fadd_rn(s1[e4], val[e4]); }
                        }
                    }
                }
                if (stat && bb == 0 && rc == 0 && lane == 0) { atomicAdd(&stat[0], cnt); atomicAdd(&stat[1], tot); }
                if (rok && !(fault & 4)) {
#pragma unroll
                    for (int e4 = 0; e4 < RPL; e4 += 4)
                        *(float4*)(P + (((size_t)g * NQ + q) * NBATCH + bb) * D + r + e4) = make_float4(val[e4], val[e4 + 1], val[e4 + 2], val[e4 + 3]);
                }
            }
            if (fault & 4) continue;                                        // fault 4 (timing only): no reduction
            if (!(fault & 8)) __threadfence();                              // fault 8 (timing only): no fence
            __syncwarp();
            int last = 0;
            if (lane == 0) last = atomicAdd(&ctr[CTR_TG + g * nrc + rc], 1u) == (u32)(NQ - 1);
            last = __shfl_sync(FULL, last, 0);
            if (!last) continue;
            // the group's NQ subtree values for these rows, combined in tree order (adjacent pairs)
            __threadfence();
            if (rok) {
#pragma unroll
                for (int bb = 0; bb < NBATCH; ++bb)
                    for (int e4 = 0; e4 < RPL; ++e4) {       // one output row at a time: NQ registers
                        float a[NQ];
#pragma unroll
                        for (int l = 0; l < NQ; ++l) a[l] = __ldcg(P + (((size_t)g * NQ + l) * NBATCH + bb) * D + r + e4);
#pragma unroll
                        for (int w = 1; w < NQ; w <<= 1)
#pragma unroll
                            for (int l = 0; l + w < NQ; l += 2 * w) a[l] = __fadd_rn(a[l], a[l + w]);
                        G[((size_t)g * NBATCH + bb) * D + r + e4] = a[0];
                    }
            }
            __threadfence();
            __syncwarp();
            int fin = 0;
            if (lane == 0) fin = atomicAdd(&ctr[CTR_TR + rc], 1u) == (u32)(nw2 - 1);
            fin = __shfl_sync(FULL, fin, 0);
            if (!fin || !rok) continue;
            __threadfence();
            // groups in order from +0 per column segment of kernel C; a later segment adds the earlier result
#pragma unroll
            for (int bb = 0; bb < NBATCH; ++bb)
#pragma unroll
                for (int e4 = 0; e4 < RPL; e4 += 4) {
                    float acc[4] = {0.f, 0.f, 0.f, 0.f};
                    for (int g0 = 0; g0 < nw2; g0 += segg) {
                        float tt[4] = {0.f, 0.f, 0.f, 0.f};
                        const int g1 = min(nw2, g0 + segg);
                        for (int gg = g0; gg < g1; ++gg) {
                            const int ga = (fault & 3) == 2 ? g1 - 1 - (gg - g0) : gg;      // fault 2 (tests): reversed
                            const float4 v = __ldcg((const float4*)(G + ((size_t)ga * NBATCH + bb) * D + r + e4));
                            tt[0] = __fadd_rn(tt[0], v.x); tt[1] = __fadd_rn(tt[1], v.y); tt[2] = __fadd_rn(tt[2], v.z); tt[3] = __fadd_rn(tt[3], v.w);
                        }
#pragma unroll
                        for (int u = 0; u < 4; ++u) acc[u] = g0 == 0 ? tt[u] : __fadd_rn(tt[u], acc[u]);
                    }
                    *(float4*)(y + (size_t)bb * D + r + e4) = make_float4(acc[0], acc[1], acc[2], acc[3]);
                }
        }
    }
    __syncwarp();
    if (lane == 0) {
        __threadfence();
        if (atomicAdd(&ctr[1], 1u) == gridDim.x * (blockDim.x >> 5) - 1) {
            ctr[0] = 0u;
            for (int i = 0; i < nb2; ++i) ctr[CTR_D + i] = 0u;
            for (int i = 0; i < nw2 * nrc; ++i) ctr[CTR_TG + i] = 0u;
            for (int i = 0; i < nrc; ++i) ctr[CTR_TR + i] = 0u;
            __threadfence();
            ctr[1] = 0u;
        }
    }
}


// column storage <-> row-major copy (byte transposes in 32 x 32 tiles)
// src: rows_src rows of cols_src bytes, lds bytes apart; dst: cols_src rows of rows_src bytes (dense)
extern "C" __global__ void colrows(const unsigned char* __restrict__ src, unsigned char* __restrict__ dst, int rows_src, int cols_src, int lds) {
    __shared__ unsigned char t[32][33];
    const int c0 = blockIdx.x * 32, r0 = blockIdx.y * 32, tx = threadIdx.x, ty = threadIdx.y;
    for (int i = ty; i < 32; i += 8) {
        const int r = r0 + i, c = c0 + tx;
        if (r < rows_src && c < cols_src) t[i][tx] = src[(size_t)r * lds + c];
    }
    __syncthreads();
    for (int i = ty; i < 32; i += 8) {
        const int c = c0 + i, r = r0 + tx;
        if (c < cols_src && r < rows_src) dst[(size_t)c * rows_src + r] = t[tx][i];
    }
}
)KS";

// ------------------------------------------------------------------------------------------------ second matrix by columns, own launch
// y = W2 h for a column-stored W2: a thread block computes 32 RL output rows from the columns whose hidden value is not +0 in some
// batch row, each read once for all rows. The values and their order are kernel C's (4 fma chains per 32 columns, scale, butterfly,
// groups from +0). A row whose own hidden value is +0 in a column that another row needs gets fma(w, +0, p): that changes at most
// the sign of a chain that is zero, and the sum of the groups, which starts from +0, does not see it.
//   A warp holds 4 neighbouring positions of a group's tree. It lists the active columns of its 128 in chain order in shared memory
//   (a lane finds its place by a population count), then reads CB of them at a time and evaluates them; the subtree sums meet in
//   shared memory. SPLIT = 0: a thread block takes all the groups, 4 at a time. SPLIT = 1: a thread block per group of 1024 columns;
//   the groups meet in global memory, and the last block of a row chunk adds them.
const char* FCOL_SRC = R"KS(
typedef unsigned int u32;
#define FULL 0xffffffffu
#define NW (SPLIT ? 8 : 32)
#define RBC (32 * RL)
#if RL == 2
typedef unsigned short RowW;
#else
typedef u32 RowW;
#endif
__device__ __forceinline__ float sc1(u32 s) { return __uint_as_float(((s >> 1) + 64u) << 23); }
__device__ __forceinline__ float sc2(u32 s) { return __uint_as_float(((s - (s >> 1)) + 63u) << 23); }
// E4M3 byte k of w: the fp32 pattern of its value * 2^-120 (exact, subnormal codes too), times 2^120
__device__ __forceinline__ float dec(u32 w, int k) { return __fmul_rn(__uint_as_float((u32)((int)(w << (24 - 8 * k)) >> 4) & 0x87F00000u), 1.329227995784915872903807060280344576e36f); }
__device__ __forceinline__ int brev5(int v) { return (int)(__brev((unsigned)v) >> 27); }
__device__ __forceinline__ float tree8(const float* a) {
    return __fadd_rn(__fadd_rn(__fadd_rn(a[0], a[1]), __fadd_rn(a[2], a[3])), __fadd_rn(__fadd_rn(a[4], a[5]), __fadd_rn(a[6], a[7])));
}
#define ALL(X) _Pragma("unroll") for (int bb = 0; bb < NBATCH; ++bb) _Pragma("unroll") for (int e = 0; e < RL; ++e) { X; }

// the 128 columns of positions 4 q .. 4 q + 3 of group g -> hl[RL * lane + e][bb]
__device__ __forceinline__ void subtree(const unsigned char* __restrict__ WT, const unsigned char* __restrict__ ST, const float* __restrict__ tmp,
        unsigned long long* stat, int D, int H, int g, int q, int r, int lane, float (*hl)[NBATCH], unsigned short* cl) {
    const int pos = ((lane & 3) << 3) | (lane >> 2);        // chain order
    const u32 below = (1u << pos) - 1u;
    float hv[4][NBATCH]; u32 sw[4], mm[4]; int nn = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int bb = 0; bb < NBATCH; ++bb) hv[i][bb] = tmp[(size_t)bb * H + 32 * (32 * g + brev5(4 * q + i)) + lane];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int b = 32 * g + brev5(4 * q + i);
        bool a = false;
#pragma unroll
        for (int bb = 0; bb < NBATCH; ++bb) a |= __float_as_uint(hv[i][bb]) != 0u;
        mm[i] = __reduce_or_sync(FULL, a ? 1u << pos : 0u);
        if (a) {
            const int k = nn + __popc(mm[i] & below);
#pragma unroll
            for (int bb = 0; bb < NBATCH; ++bb) hl[k][bb] = hv[i][bb];
            cl[k] = (unsigned short)(32 * b + lane);
        }
        nn += __popc(mm[i]);
        sw[i] = mm[i] ? *(const RowW*)(ST + (size_t)b * D + r) : 0u;
    }
    __syncwarp();
    if (stat && lane == 0) { atomicAdd(&stat[0], (unsigned long long)nn); atomicAdd(&stat[1], 128ull); }
    float lo[NBATCH][RL], c0[NBATCH][RL], c2[NBATCH][RL], s0[NBATCH][RL], s1[NBATCH][RL], val[NBATCH][RL];
    ALL(lo[bb][e] = c0[bb][e] = c2[bb][e] = s0[bb][e] = s1[bb][e] = val[bb][e] = 0.f)
    int sg = 0, end = __popc(mm[0] & 0xFFu);                // the current chain (4 per block of 32) and where it ends in the list
    auto close = [&] {                                      // the chain is complete
        const int k = sg & 3, i = sg >> 2;
        if (k == 0) { ALL(c0[bb][e] = lo[bb][e]; lo[bb][e] = 0.f) }
        else if (k == 1) { ALL(c0[bb][e] = __fadd_rn(c0[bb][e], lo[bb][e]); lo[bb][e] = 0.f) }
        else if (k == 2) { ALL(c2[bb][e] = lo[bb][e]; lo[bb][e] = 0.f) }
        else {
            const u32 w = i == 0 ? sw[0] : i == 1 ? sw[1] : i == 2 ? sw[2] : sw[3];
            ALL(const u32 s = (w >> (8 * e)) & 255u;
                const float v = __fmul_rn(__fmul_rn(__fadd_rn(c0[bb][e], __fadd_rn(c2[bb][e], lo[bb][e])), sc1(s)), sc2(s));
                lo[bb][e] = 0.f;
                if (i == 0) s0[bb][e] = v;
                else if (i == 1) s1[bb][e] = __fadd_rn(s0[bb][e], v);
                else if (i == 2) s0[bb][e] = v;
                else val[bb][e] = __fadd_rn(s1[bb][e], __fadd_rn(s0[bb][e], v)))
        }
        ++sg;
        if (sg < 16) end += __popc((sg < 4 ? mm[0] : sg < 8 ? mm[1] : sg < 12 ? mm[2] : mm[3]) >> (8 * (sg & 3)) & 0xFFu);
    };
    for (int from = 0; from < nn; from += CB) {
        u32 ww[CB];
#pragma unroll
        for (int i = 0; i < CB; ++i) if (from + i < nn) ww[i] = *(const RowW*)(WT + (size_t)cl[from + i] * D + r);
#pragma unroll
        for (int i = 0; i < CB; ++i) if (from + i < nn) {
            while (from + i == end) close();
            float h[NBATCH];
#pragma unroll
            for (int bb = 0; bb < NBATCH; ++bb) h[bb] = hl[from + i][bb];
#pragma unroll
            for (int e = 0; e < RL; ++e) {
                const float f = dec(ww[i], e);
#pragma unroll
                for (int bb = 0; bb < NBATCH; ++bb) lo[bb][e] = fmaf(f, h[bb], lo[bb][e]);
            }
        }
    }
    while (sg < 16) close();
    __syncwarp();                                           // every lane has read the list, whose place the sums take
    ALL(hl[RL * lane + e][bb] = val[bb][e])
}

extern "C" __global__ void __launch_bounds__(NW * 32) fcol(const unsigned char* __restrict__ WT, const unsigned char* __restrict__ ST,
        const float* __restrict__ tmp, float* __restrict__ y, unsigned long long* stat, int D, int H, int segg, float* G, u32* ticket) {
    __shared__ __align__(16) float hl[NW][128][NBATCH];     // the hidden values of a warp's active columns, then its subtree sums
    __shared__ unsigned short cl[NW][128];                  // their numbers
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
#if SPLIT
    __shared__ int last;
    const int chunk = blockIdx.x / NG, g = blockIdx.x - chunk * NG, r0 = chunk * RBC;
    subtree(WT, ST, tmp, chunk == 0 ? stat : nullptr, D, H, g, warp, r0 + RL * lane, lane, hl[warp], cl[warp]);
    __syncthreads();
#pragma unroll 1
    for (int t = tid; t < NBATCH * RBC; t += NW * 32) {
        const int i = t % RBC, bb = t / RBC;
        float a[8];
#pragma unroll
        for (int l = 0; l < 8; ++l) a[l] = hl[l][i][bb];
        G[((size_t)g * NBATCH + bb) * D + r0 + i] = tree8(a);
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        last = atomicAdd(&ticket[chunk], 1u) == (u32)(NG - 1);
        if (last) { ticket[chunk] = 0u; __threadfence(); }
    }
    __syncthreads();
    if (!last) return;
#pragma unroll 1
    for (int t = tid; t < NBATCH * RBC; t += NW * 32) {
        const int i = t % RBC, bb = t / RBC;
#define GROUP(gg) __ldcg(G + ((size_t)(gg) * NBATCH + bb) * D + r0 + i)
#else
    __shared__ float gs[NBATCH][NG][RBC];                   // the groups
    const int chunk = blockIdx.x, r0 = chunk * RBC;
    for (int ro = 0; ro < NG; ro += 4) {
        const int g = ro + (warp >> 3);
        if (g < NG) subtree(WT, ST, tmp, chunk == 0 ? stat : nullptr, D, H, g, warp & 7, r0 + RL * lane, lane, hl[warp], cl[warp]);
        __syncthreads();
        for (int t = tid; t < 4 * NBATCH * RBC; t += NW * 32) {
            const int i = t % RBC, u = t / RBC, k = u & 3, bb = u >> 2;
            if (ro + k >= NG) continue;
            float a[8];
#pragma unroll
            for (int l = 0; l < 8; ++l) a[l] = hl[8 * k + l][i][bb];
            gs[bb][ro + k][i] = tree8(a);
        }
        __syncthreads();
    }
    if (tid < NBATCH * RBC) {
        const int i = tid % RBC, bb = tid / RBC;
#define GROUP(gg) gs[bb][gg][i]
#endif
        // as kernel C: groups in order from +0 per column segment; a later segment adds the earlier result
        float acc = 0.f;
        for (int g0 = 0; g0 < NG; g0 += segg) {
            float v = 0.f;
            const int g1 = min(NG, g0 + segg);
            for (int gg = g0; gg < g1; ++gg) v = __fadd_rn(v, GROUP(gg));
            acc = g0 == 0 ? v : __fadd_rn(v, acc);
        }
        y[(size_t)bb * D + r0 + i] = acc;
    }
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

KFn g_mvp[kMaxB + 1][3][2][2][2];            // packed-12 kernel: [B][RU][act][prefetch variant][L2 prefetch at entry]
Fn g_mvx[kMaxB + 1];                         // benchmark-only separate exception kernel
const KFn& mvp_fn(int B, int ru, bool act, bool xpre = false) {
    const bool l2 = linear_tune.p12_l2pre;
    KFn& f = g_mvp[B][ru][act ? 1 : 0][xpre ? 1 : 0][l2 ? 1 : 0];
    if (!f.f) {
        Module* m = compile(strf("mvp12_b%d_u%d%s%s%s", B, ru, act ? "_act" : "", xpre ? "_xpre" : "", l2 ? "_l2" : "").c_str(), MVP_SRC,
                            {strf("NBATCH=%d", B), strf("RU=%d", ru), strf("ACT=%d", act ? 1 : 0), strf("XPRE=%d", xpre ? 1 : 0), strf("L2PRE=%d", l2 ? 1 : 0)});
        f = make_kfn(m, "mvp");
        if (!g_mvx[B]) g_mvx[B] = function(m, "mvx");
    }
    return f;
}

const char* kind_name(MatKind k);

// ---- packed-12 registry: everything about a packed matrix that does not fit in Mat, keyed by its row-data pointer
using P12Info = PackInfo;                    // mix11.h (pw > 0: the 11-bit form of a mixer matrix)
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

// ---- single-launch FFN state: column-stored matrices (registry keyed by w), compiled kernels, counters, partials
struct ColsInfo { int rows, cols; size_t wpad; };
std::map<dptr, ColsInfo> g_cols;
const ColsInfo* cols_find(const Mat& W) {
    if (g_cols.empty() || !W.w) return nullptr;
    auto it = g_cols.find(W.w);
    if (it != g_cols.end()) {
        if (W.kind != MatKind::FP8 || W.rows != it->second.rows || W.cols != it->second.cols || W.s != W.w + it->second.wpad)
            die("column-stored matrix: Mat %d x %d (s = 0x%llx) does not describe the uploaded %d x %d matrix", W.rows, W.cols, W.s, it->second.rows, it->second.cols);
        return &it->second;
    }
    auto up = g_cols.upper_bound(W.w);
    if (up != g_cols.begin()) {
        --up;
        const size_t total = up->second.wpad + (size_t)up->second.rows * up->second.cols / 32;
        if (W.w > up->first && W.w < up->first + total) die("column-stored matrix: a Mat points inside a column-stored %d x %d matrix (views are not supported)", up->second.rows, up->second.cols);
    }
    return nullptr;
}
const int kFfn1R1 = 4;            // W1 rows per phase-1 item (one warp; divides 32)
const int kFfn1StatSlots = 128;   // statistics slots (callers pass their layer index)
Fn g_colrows = nullptr;
dptr g_ffn1_ctr = 0, g_ffn1_part = 0, g_ffn1_stat = 0;
size_t g_ffn1_part_bytes = 0;
FfnColsStats g_ffn1_host;         // launches / items queued (host-side counts)
// phase-2 geometry per batch size: output rows per lane, blocks per item, column loads issued together
struct Ffn1Geo { int rpl, lps, cb, minb; };
// Defaults from t_ffn1 --bench on the Nano FFNs at B = 1 (stream order, cold weights): hidden width >= 8192 (dense
// FFN, 12288) 8 loads in flight and at most 80 registers (3 blocks of 256 threads per SM); narrower (shared expert,
// 4096) 16 loads in flight and at most 128 registers.
Ffn1Geo ffn1_geo(int B, int H) {
    Ffn1Geo g = H >= 8192 ? Ffn1Geo{4, 1, 8, 3} : Ffn1Geo{4, 1, 16, 2};
    (void)B;
    if (linear_tune.ffn1_rpl > 0) g.rpl = linear_tune.ffn1_rpl;
    if (linear_tune.ffn1_lps > 0) g.lps = linear_tune.ffn1_lps;
    if (linear_tune.ffn1_cb > 0) g.cb = linear_tune.ffn1_cb;
    if (linear_tune.ffn1_minb > 0) g.minb = linear_tune.ffn1_minb;
    if ((g.rpl != 4 && g.rpl != 8) || (g.lps != 1 && g.lps != 2 && g.lps != 4) || g.cb < 1 || g.cb > 32)
        die("ffn: phase-2 geometry rows per lane %d (4 or 8), blocks per item %d (1, 2 or 4), loads %d (1..32)", g.rpl, g.lps, g.cb);
    return g;
}
struct Ffn1Key { int B, rpl, lps, cb, minb, pre; KFn f; };
std::vector<Ffn1Key> g_ffn1;
KFn ffn1_fn(int B, int H) {
    const Ffn1Geo g = ffn1_geo(B, H);
    const int pre = linear_tune.ffn1_w2pre && B == 1 ? 1 : 0;
    for (const Ffn1Key& k : g_ffn1) if (k.pre == pre && k.B == B && k.rpl == g.rpl && k.lps == g.lps && k.cb == g.cb && k.minb == g.minb) return k.f;
    Module* m = compile(strf("ffn1_b%d_r%d_l%d_c%d_m%d%s", B, g.rpl, g.lps, g.cb, g.minb, pre ? "_pre" : "").c_str(), FFN1_SRC,
                        {strf("NBATCH=%d", B), strf("R1=%d", kFfn1R1), strf("RPL=%d", g.rpl), strf("LPS=%d", g.lps), strf("CB=%d", g.cb), strf("MINB=%d", g.minb), strf("W2PRE=%d", pre)});
    g_ffn1.push_back({B, g.rpl, g.lps, g.cb, g.minb, pre, make_kfn(m, "ffn1")});
    if (!g_colrows) g_colrows = function(m, "colrows");
    return g_ffn1.back().f;
}
// the column kernel of ffn() in two launches: output rows per lane, loads issued together, a thread block per group or not.
// The best of t_ffn1 --bench on the Nano FFNs per width and batch size
struct FcolKern { int B, ng, rl, cb, split; KFn f; };
std::vector<FcolKern> g_fcol;
const int kFcolTickets = 56;     // words 8 .. 63 of g_ffn1_ctr, which the single launch does not use: one per chunk of output rows
const FcolKern* fcol_fn(int B, int D, int H) {              // null: not a shape of this kernel
    if (B < 1 || B > 2 || H % 1024) return nullptr;
    const int ng = H / 1024;
    const FcolKern* k = nullptr;
    for (const FcolKern& e : g_fcol) if (e.B == B && e.ng == ng) k = &e;
    if (!k) {
        FcolKern n = B == 2 ? FcolKern{B, ng, 2, 16, 1, {}} : H >= 8192 ? FcolKern{B, ng, 4, 12, 1, {}} : D / 64 <= kFcolTickets ? FcolKern{B, ng, 2, 12, 1, {}} : FcolKern{B, ng, 2, 8, 0, {}};
        Module* m = compile(strf("fcol_b%d_g%d", B, ng).c_str(), FCOL_SRC,
                            {strf("NBATCH=%d", B), strf("NG=%d", ng), strf("RL=%d", n.rl), strf("CB=%d", n.cb), strf("SPLIT=%d", n.split)});
        n.f = make_kfn(m, "fcol");
        g_fcol.push_back(n);
        k = &g_fcol.back();
    }
    const int rows = 32 * k->rl;
    return D % rows || (k->split && D / rows > kFcolTickets) || k->f.max_threads < (k->split ? 256 : 1024) ? nullptr : k;
}
void ffn1_state() {
    if (!g_ffn1_ctr) {
        g_ffn1_ctr = alloc(16384 * 4);
        fill8(g_ffn1_ctr, 0, 16384 * 4);
        g_ffn1_stat = alloc((size_t)kFfn1StatSlots * 2 * 8);
        fill8(g_ffn1_stat, 0, (size_t)kFfn1StatSlots * 2 * 8);
    }
}

void ffn1_part(size_t bytes) {                             // room for the partial sums; grows at most a few times (first FFN of each shape)
    if (bytes <= g_ffn1_part_bytes) return;
    if (g_ffn1_part) { sync(); release(g_ffn1_part); }
    g_ffn1_part = alloc(bytes);
    g_ffn1_part_bytes = bytes;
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
    if (cols_find(W)) die("%s: the %d x %d matrix is column-stored (mat_upload_cols): only ffn() reads it", who, W.rows, W.cols);
    if (W.rows <= 0 || W.cols <= 0) die("%s: bad matrix shape %d x %d", who, W.rows, W.cols);
    if (W.cols % 32 != 0) die("%s: cols = %d is not a multiple of 32 (%s %d x %d)", who, W.cols, kind_name(W.kind), W.rows, W.cols);
    if (W.cols > kMaxCols) die("%s: cols = %d exceeds the limit of %d", who, W.cols, kMaxCols);
    if (!W.w || (W.w & 15)) die("%s: weight pointer 0x%llx is null or not 16-byte aligned", who, W.w);
    if (W.kind == MatKind::FP8 && !W.s) die("%s: FP8 matrix without scale bytes", who);
}

void mv_impl(const Mat& W, dptr x, dptr y, int B, MvGeom g, bool act, f32 clamp, const char* who) {
    check_mat(W, who);
    if (B < 1 || B > kMaxB) die("%s: B = %d outside 1..%d", who, B, kMaxB);
    if (!x || !y) die("%s: null device pointer (x = 0x%llx, y = 0x%llx)", who, x, y);
    if (x & 15) die("%s: x = 0x%llx is not 16-byte aligned", who, x);
    if (overlaps(x, (size_t)B * W.cols * sizeof(f32), y, (size_t)B * W.rows * sizeof(f32)))
        die("%s: output [0x%llx, +%zu floats) aliases the input [0x%llx, +%zu floats)", who, y, (size_t)B * W.rows, x, (size_t)B * W.cols);
    if (g.R < 1 || (g.RU != 1 && g.RU != 2)) die("%s: bad launch geometry R = %d, RU = %d", who, g.R, g.RU);
    int nbt = W.cols / 32, rows = W.rows, ru = g.RU;
    if (g.R % ru) ru = 1;
    const P12Info* pk = p12_find(W, who);
    if (pk && pk->pw) {   // the 11-bit form: its own kernel, same values
        if (act) die("%s: the fused activation does not read the 11-bit form of a packed matrix", who);
        mix11_mv(*pk, rows, x, y, B);
        return;
    }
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
            kprobe_bytes((u64)rows * (u64)nb * 48u);         // kernel probe only: 12-bit codes of this segment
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
        kprobe_bytes((u64)rows * (u64)nb * (W.kind == MatKind::FP8 ? 33u : 64u));   // kernel probe only: weights (+ scales)
        launch(j == nseg - 1 ? last->f : plain.f, grid, 1, 1, T, 1, 1, shmem, args);
    }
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
    if (m.w && g_cols.count(m.w)) {
        g_cols.erase(m.w);
        release(m.w);
        m.w = m.s = 0;
        m.rows = m.cols = 0;
        return;
    }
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
    const P12Info* pk = p12_find(W, who);
    if (pk && pk->pw) return {4, 1};             // mix11.cpp has its own geometry
    return pk ? mv_geom_p12(W.rows, W.cols, B) : mv_geom(W.kind, W.rows, W.cols, B);
}

void mv_g(const Mat& W, dptr x, dptr y, int B, MvGeom g) { mv_impl(W, x, y, B, g, false, 0.0f, "mv_g"); }

MvInfo mv_info(MatKind kind, int B, int RU, bool fused_act) {
    if (B < 1 || B > kMaxB || (RU != 1 && RU != 2)) die("mv_info: bad B = %d or RU = %d", B, RU);
    const KFn& k = mv_fn(kind, B, RU, fused_act);
    return {k.regs, k.max_threads};
}

void mv(const Mat& W, dptr x, dptr y, int B) {
    check_mat(W, "mv");                      // before mv_geom, which needs a valid shape
    mv_impl(W, x, y, B, auto_geom(W, B, "mv"), false, 0.0f, "mv");
}

// ---- packed-12 public API
void p12_pack_chunk(const HostMat& h, int r0, int n, std::vector<u8>& d, std::vector<u32>& rowptr, std::vector<u32>& ent) {
    if (h.kind != MatKind::BF16 || h.rows <= 0 || h.cols < 32 || h.cols % 32 || h.cols > kMaxCols || h.w.size() != (size_t)h.rows * h.cols * 2)
        die("p12_pack_chunk: needs a BF16 matrix with rows*cols*2 bytes");
    if (r0 < 0 || n < 1 || r0 + n > h.rows || rowptr.size() != (size_t)h.rows + 1 || rowptr[(size_t)r0] != ent.size())
        die("p12_pack_chunk: rows [%d, %d) of %d, rowptr %zu entries, rowptr[r0] = %u, %zu exceptions so far", r0, r0 + n, h.rows, rowptr.size(),
            rowptr.empty() || r0 < 0 || (size_t)r0 >= rowptr.size() ? 0u : rowptr[(size_t)r0], ent.size());
    const int cols = h.cols, nt = host_threads();
    const size_t rb = p12_row_bytes(cols);
    const u16* w = (const u16*)h.w.data();
    d.resize((size_t)n * rb);
    std::vector<u32> cnt((size_t)n);
    std::vector<std::vector<u32>> tent((size_t)nt);
    par_ranges(n, nt, [&](int ti, int a, int b) {
        pack_rows(w + (size_t)(r0 + a) * cols, cols, rb, b - a, d.data() + (size_t)a * rb, cnt.data() + a, tent[(size_t)ti]);
    });
    for (int i = 0; i < n; i++) rowptr[(size_t)r0 + i + 1] = rowptr[(size_t)r0 + i] + cnt[(size_t)i];
    for (auto& v : tent) ent.insert(ent.end(), v.begin(), v.end());
    if (rowptr[(size_t)r0 + n] != ent.size()) die("p12_pack_chunk: internal error: %u exceptions counted, %zu stored", rowptr[(size_t)r0 + n], ent.size());
    std::vector<std::string> msg((size_t)nt);
    std::vector<char> bad((size_t)nt, 0);
    par_ranges(n, nt, [&](int ti, int a, int b) {
        bad[(size_t)ti] = !verify_rows(w + (size_t)r0 * cols, cols, rb, r0 + a, r0 + b, r0, d.data(), rowptr.data(), ent.data(), ent.size(), &msg[(size_t)ti]);
    });
    for (int i = 0; i < nt; i++)
        if (bad[(size_t)i]) die("p12_pack_chunk: packed %d x %d BF16 matrix does not decode to its source: %s", h.rows, cols, msg[(size_t)i].c_str());
}
void linear_set_pack12(bool on) { g_pack12 = on; }
bool linear_pack12() { return g_pack12; }
P12Stats p12_stats() { return g_p12_stats; }
size_t p12_row_bytes(int cols) {
    if (cols < 32 || cols % 32 || cols > kMaxCols) die("p12_row_bytes: cols = %d (multiple of 32 in 32..%d)", cols, kMaxCols);
    return ((size_t)cols + (size_t)cols / 2 + (size_t)cols / 32 + 15) & ~(size_t)15;
}
const PackInfo* pack_find(const Mat& W, const char* who) { return p12_find(W, who); }
void pack_set(const PackInfo& i) { g_p12[i.w] = i; }
void pack_drop(dptr w) { g_p12.erase(w); }
int  kernel_attr(Fn f, int attr) { return func_attr(f, attr); }
bool mat_is_p12(const Mat& W) { return p12_find(W, "mat_is_p12") != nullptr; }
size_t mat_row_bytes(const Mat& W) {
    const P12Info* in = p12_find(W, "mat_row_bytes");
    return in ? in->rb : (size_t)W.cols * (W.kind == MatKind::FP8 ? 1 : 2);
}
void run_ahead_mat(const Mat& W, size_t max_bytes) {
    if (W.w) run_ahead(W.w, std::min(max_bytes, (size_t)W.rows * mat_row_bytes(W)));
}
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

void ffn(const Mat& W1, const Mat& W2, dptr x, dptr tmp, dptr y, int B, f32 clamp) { ffn_s(W1, W2, x, tmp, y, B, clamp, -1); }

// Column segmentation of kernel C (mv_impl) on a plain matrix of this kind and shape at batch B: 32-column blocks
// per segment (== cols / 32 when the row is one launch).
static int mv_segnb(MatKind kind, int rows, int cols, int B, bool act) {
    const MvGeom g = mv_geom(kind, rows, cols, B);
    int ru = g.RU;
    if (g.R % ru) ru = 1;
    const KFn& plain = mv_fn(kind, B, ru, false);
    const KFn* last = act ? &mv_fn(kind, B, ru, true) : &plain;
    const int nbt = cols / 32, tmax = std::min(plain.max_threads, last->max_threads);
    const int nseg0 = (nbt + tmax - 1) / tmax;
    return std::min(tmax, ((nbt + nseg0 - 1) / nseg0 + 31) / 32 * 32);
}

void ffn_s(const Mat& W1, const Mat& W2, dptr x, dptr tmp, dptr y, int B, f32 clamp, int stat_slot) {
    if (W2.cols != W1.rows) die("ffn: W2.cols = %d does not match W1.rows = %d", W2.cols, W1.rows);
    if (!(clamp > 0.0f)) die("ffn: clamp = %g must be positive", (double)clamp);
    check_mat(W1, "ffn(W1)");                // before mv_geom, which needs a valid shape; dies on a column-stored W1
    if (!cols_find(W2)) {
        check_mat(W2, "ffn(W2)");
        mv_impl(W1, x, tmp, B, auto_geom(W1, B, "ffn(W1)"), true, clamp, "ffn(W1)");
        mv_impl(W2, tmp, y, B, auto_geom(W2, B, "ffn(W2)"), false, 0.0f, "ffn(W2)");
        return;
    }
    // ---- single launch (column-stored W2)
    const int D = W1.cols, H = W1.rows;
    if (W1.kind != MatKind::FP8 || p12_find(W1, "ffn(W1)")) die("ffn: a column-stored W2 needs an FP8 W1 (got %s)", kind_name(W1.kind));
    if (W2.rows != D) die("ffn: W2 is %d x %d, W1 is %d x %d", W2.rows, W2.cols, W1.rows, W1.cols);
    if (B < 1 || B > kMaxB) die("ffn: B = %d outside 1..%d", B, kMaxB);
    if (H % 32 || H > 32768 || D > 32768) die("ffn: single-launch FFN needs hidden %% 32 == 0, hidden <= 32768 and width <= 32768 (%d, %d)", H, D);
    if (!x || !tmp || !y) die("ffn: null device pointer");
    if (x & 15) die("ffn: x = 0x%llx is not 16-byte aligned", x);
    const size_t xb = (size_t)B * D * 4, hb = (size_t)B * H * 4;
    if (overlaps(x, xb, tmp, hb) || overlaps(x, xb, y, xb) || overlaps(tmp, hb, y, xb)) die("ffn: x, tmp and y must not overlap");
    if (stat_slot >= kFfn1StatSlots) die("ffn: statistics slot %d >= %d", stat_slot, kFfn1StatSlots);
    const int nb1 = D / 32, nw1 = (nb1 + 31) / 32;
    if (mv_segnb(MatKind::FP8, H, D, B, true) < nb1)
        die("ffn: W1 (%d x %d) needs several column segments at B = %d: not supported by the single-launch FFN", H, D, B);
    const int segg = mv_segnb(MatKind::FP8, D, H, B, false) / 32;   // groups of 1024 hidden units per segment of W2
    if (y & 15) die("ffn: y = 0x%llx is not 16-byte aligned (single-launch FFN)", y);
    ffn1_state();
    dptr stat = stat_slot >= 0 ? g_ffn1_stat + (dptr)stat_slot * 16 : 0;
    if (linear_tune.ffn_cols && !linear_tune.ffn1_mode && !linear_tune.ffn1_fault)
        if (const FcolKern* f = fcol_fn(B, D, H)) {
            mv_impl(W1, x, tmp, B, auto_geom(W1, B, "ffn(W1)"), true, clamp, "ffn(W1)");
            const int ng = H / 1024;
            if (f->split) ffn1_part((size_t)ng * 2 * D * 4);      // (the size for two rows: it does not grow when a pair follows)
            kprobe_bytes((u64)D * (u64)H * 33u / 32u);
            dptr ticket = g_ffn1_ctr + 8 * 4;
            void* args[] = {(void*)&W2.w, (void*)&W2.s, &tmp, &y, &stat, (void*)&D, (void*)&H, (void*)&segg, &g_ffn1_part, &ticket};
            launch(f->f.f, (u32)(D / (32 * f->rl) * (f->split ? ng : 1)), 1, 1, f->split ? 256 : 1024, 1, 1, 0, args);
            g_ffn1_host.launches++;
            g_ffn1_host.split++;
            return;
        }
    const KFn& k = ffn1_fn(B, H);
    const int NT = linear_tune.ffn1_threads > 0 ? linear_tune.ffn1_threads : 256;
    if (NT % 32 || NT < 32 || NT > k.max_threads) die("ffn: %d threads per block (the kernel allows %d)", NT, k.max_threads);
    const int mode = linear_tune.ffn1_mode;
    if (mode < 0 || mode > 2) die("linear_tune.ffn1_mode = %d (0, 1 or 2)", mode);
    if (mode == 1) mv_impl(W1, x, tmp, B, auto_geom(W1, B, "ffn(W1)"), true, clamp, "ffn(W1)");   // W1 by kernel C
    const Ffn1Geo geo = ffn1_geo(B, H);
    const int nq = 32 / geo.lps, nb2 = H / 32, nw2 = (nb2 + 31) / 32, nrc = (D + 32 * geo.rpl - 1) / (32 * geo.rpl);
    if (D % geo.rpl) die("ffn: width %d is not a multiple of %d", D, geo.rpl);
    const int n1 = mode == 1 ? 0 : (H + kFfn1R1 - 1) / kFfn1R1, n2 = mode == 2 ? 0 : nw2 * nq * nrc;
    if (nw2 * nrc > 9280 - 1088 || nrc > 16383 - 9280) die("ffn: %d x %d: too many counters", D, H);
    // partials: one per (subtree of a group, batch row, output row), then one per (group, batch row, output row)
    const size_t pfl = (size_t)nw2 * nq * B * D, gfl = (size_t)nw2 * B * D, pbytes = (pfl + gfl) * 4;
    ffn1_part(pbytes);
    const DevInfo& dv = dev_info();
    int bps = linear_tune.ffn1_blocks_per_sm;
    if (bps <= 0) bps = std::max(1, std::min(1536 / NT, 65536 / std::max(1, (k.regs + 7) / 8 * 8 * NT)));
    const int warps = NT / 32;
    const int G = std::max(1, std::min((n1 + n2 + warps - 1) / warps, dv.n_sm * bps));
    dptr w1 = W1.w, s1 = W1.s, wt = W2.w, st = W2.s, P = g_ffn1_part, Gp = g_ffn1_part + (dptr)(pfl * 4), ctr = g_ffn1_ctr;
    int fault = linear_tune.ffn1_fault;
    void* args[] = {&w1, &s1, &x, &tmp, &wt, &st, &P, &Gp, &y, &ctr, &stat, (void*)&D, (void*)&H, (void*)&nw1,
                    (void*)&n1, (void*)&n2, (void*)&nrc, (void*)&nw2, (void*)&segg, &clamp, &fault};
    kprobe_bytes((u64)D * (u64)H * (mode == 1 ? 33u : 66u) / 32u);   // kernel probe only: FP8 weights + scales read
    launch(k.f, (u32)G, 1, 1, (u32)NT, 1, 1, 0, args);
    g_ffn1_host.launches++;
}

Mat mat_upload_cols(const HostMat& h) {
    if (h.kind != MatKind::FP8) die("mat_upload_cols: needs an FP8 matrix (got %s)", kind_name(h.kind));
    if (h.rows <= 0 || h.cols <= 0 || h.cols % 32 || h.cols > kMaxCols || h.rows > kMaxCols || h.rows % 4)
        die("mat_upload_cols: bad shape %d x %d (cols %% 32 == 0, rows %% 4 == 0, both <= %d)", h.rows, h.cols, kMaxCols);
    const size_t n = (size_t)h.rows * h.cols, sb = n / 32;
    if (h.w.size() != n || h.s.size() != sb) die("mat_upload_cols: FP8 %d x %d needs %zu weight and %zu scale bytes, got %zu and %zu", h.rows, h.cols, n, sb, h.w.size(), h.s.size());
    size_t bad = 0;
    for (size_t i = 0; i < n; i++) bad += (h.w[i] & 0x7F) == 0x7F;
    if (bad) die("mat_upload_cols: FP8 %d x %d contains %zu NaN codes (0x7F / 0xFF)", h.rows, h.cols, bad);
    const int R = h.rows, C = h.cols, nb = C / 32;
    std::vector<u8> t(n + sb);
    par_ranges(C, host_threads(), [&](int, int a, int b) {
        for (int c = a; c < b; c++) {
            u8* d = t.data() + (size_t)c * R;
            for (int r = 0; r < R; r++) d[r] = h.w[(size_t)r * C + c];
        }
    });
    for (int b = 0; b < nb; b++)
        for (int r = 0; r < R; r++) t[n + (size_t)b * R + r] = h.s[(size_t)r * nb + b];
    const size_t wpad = (n + 63) & ~(size_t)63;
    Mat m;
    m.kind = MatKind::FP8; m.rows = R; m.cols = C;
    m.w = alloc(wpad + sb + 64);
    m.s = m.w + wpad;
    upload(m.w, t.data(), n);
    upload(m.s, t.data() + n, sb);
    g_cols[m.w] = {R, C, wpad};
    return m;
}
bool mat_is_cols(const Mat& W) { return cols_find(W) != nullptr; }
size_t mat_cols_rows_bytes(const Mat& W, int nr) {
    if (!cols_find(W)) die("mat_cols_rows_bytes: not a column-stored matrix");
    if (nr < 0) nr = W.rows;
    const size_t n = (size_t)nr * W.cols;
    return ((n + 63) & ~(size_t)63) + n / 32 + 64;
}
Mat mat_cols_to_rows(const Mat& W, dptr dst, int r0, int nr) {
    if (!cols_find(W)) die("mat_cols_to_rows: not a column-stored matrix");
    if (nr < 0) nr = W.rows - r0;
    if (r0 < 0 || nr < 1 || r0 + nr > W.rows) die("mat_cols_to_rows: rows [%d, %d) of a %d-row matrix", r0, r0 + nr, W.rows);
    if (!dst || (dst & 15)) die("mat_cols_to_rows: destination 0x%llx is null or not 16-byte aligned", dst);
    const size_t n = (size_t)nr * W.cols, wpad = (n + 63) & ~(size_t)63;
    const size_t nw = (size_t)W.rows * W.cols, wpw = (nw + 63) & ~(size_t)63;
    if (overlaps(dst, wpad + n / 32, W.w, wpw + nw / 32)) die("mat_cols_to_rows: destination overlaps the matrix");
    ffn1_fn(1, 4096);
    Mat r{MatKind::FP8, nr, W.cols, dst, dst + wpad};
    // the stored arrays are [cols][rows] and [cols / 32][rows]: rows r0 .. r0 + nr of every column
    dptr sw = W.w + (dptr)r0, dw = r.w, ss = W.s + (dptr)r0, ds = r.s;
    int hr = W.cols, hc = nr, br = W.cols / 32, ld = W.rows;
    void* a1[] = {&sw, &dw, &hr, &hc, &ld};
    launch(g_colrows, (u32)((hc + 31) / 32), (u32)((hr + 31) / 32), 1, 32, 8, 1, 0, a1);
    void* a2[] = {&ss, &ds, &br, &hc, &ld};
    launch(g_colrows, (u32)((hc + 31) / 32), (u32)((br + 31) / 32), 1, 32, 8, 1, 0, a2);
    return r;
}
FfnColsKernel ffn_cols_kernel(int B, int H) {
    if (B < 1 || B > kMaxB) die("ffn_cols_kernel: B = %d", B);
    const KFn k = ffn1_fn(B, H);
    const Ffn1Geo g = ffn1_geo(B, H);
    return {k.regs, k.max_threads, g.rpl, g.lps, g.cb};
}
FfnColsStats ffn_cols_stats() {
    FfnColsStats s = g_ffn1_host;
    if (g_ffn1_ctr) {
        u32 err = 0;
        download(&err, g_ffn1_ctr + 16383 * 4, 4);
        s.wait_errors = err;
        s.slots.resize((size_t)kFfn1StatSlots * 2);
        download(s.slots.data(), g_ffn1_stat, s.slots.size() * 8);
    }
    return s;
}
void ffn_cols_stats_reset() {
    g_ffn1_host = FfnColsStats{};
    if (g_ffn1_stat) fill8(g_ffn1_stat, 0, (size_t)kFfn1StatSlots * 2 * 8);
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
    dptr ri = nu ? run_if() : 0;          // a read-only pass changes no state: it always runs (cuda.h "CONDITIONAL LAUNCHES")
    void* args[] = {&S, &u, &u2, &o1, &g1, &o2, &g2, &H, &eps,
                    &wv[0], &wv[1], &wv[2], &hv[0], &hv[1], &hv[2], &a[0], &a[1], &a[2], &b[0], &b[1], &b[2], &ri};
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
