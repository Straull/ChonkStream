// small.cpp — see small.h. The kernels are written from the unfused kernels of linear.cpp (RES_SRC, NORM_SRC,
// ELT_SRC add2 / sinit): same per-thread channel ownership (thread t owns c = t + k*T), same fmaf expressions, same
// two-level warp-shuffle reduction, same final expressions, so the outputs are bit-identical.
#include "small.h"
#include "graph.h"
#include <cmath>
#include <cstring>
#include <vector>
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

namespace nc::gpu {
namespace {

const int kMaxB = 4;
const int kMaxWidth = 65536;
const int kMaxReads = 4;
const int kMaxToHost = 1 << 20;    // floats per to_host launch (one thread block copies them: keep the launch short)

// NR reads (0..4), NU updates (0..2) or INIT (streams = e), PER channels per thread. Launch bounds 1024 so that the
// kernel always launches with the NOMINAL thread count of linear.cpp's norm_geometry. linear.cpp itself halves T when
// its kernel needs too many registers (very wide rows only, see small.h): there the reads differ from the unfused
// ones by fp32 summation order; everywhere else (all tiny / Nano sizes) they are bit-identical.
const char* RESN_SRC = R"KS(
#define WARPSUM(t) for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
struct Rd { float a[4][3]; float* o[4]; const float* g[4]; };
extern "C" __global__ void __launch_bounds__(1024) resn(float* __restrict__ S, const float* __restrict__ u, const float* __restrict__ u2,
                                                        const float* __restrict__ e, Rd rd, int H, float eps,
                                                        float w0, float w1, float w2, float h0, float h1, float h2,
                                                        const unsigned* run_if
#if AHEAD
                                                        , AheadArg ah
#endif
                                                        ) {
#if AHEAD
    if (ahead_block(ah)) return;
#endif
    // cuda.h "CONDITIONAL LAUNCHES": the word is read first and tested before the first store
    const unsigned run = run_if ? *(const volatile unsigned*)run_if : 1u;
    const int tid = threadIdx.x, T = blockDim.x;
    const size_t offH = (size_t)blockIdx.x * H;
    float* Sb = S + 3 * offH;
    float s0[PER], s1[PER], s2[PER];
#if NU >= 1
    float d[PER];
#endif
#if NR >= 1
    float m[NR][PER], q[NR][PER];
#endif
    for (int k = 0; k < PER; ++k) {
        const int c = tid + k * T;
        if (c < H) {
#if INIT
            s0[k] = s1[k] = s2[k] = e[offH + c];
#else
            s0[k] = Sb[c]; s1[k] = Sb[(size_t)H + c]; s2[k] = Sb[2 * (size_t)H + c];
#endif
#if NU >= 1
            d[k] = u[offH + c];
#endif
#if NU >= 2
            d[k] += u2[offH + c];
#endif
#if NR >= 1
            for (int r = 0; r < NR; ++r) q[r][k] = rd.g[r] ? rd.g[r][c] : 1.0f;
#endif
        } else {
            s0[k] = s1[k] = s2[k] = 0.f;
#if NU >= 1
            d[k] = 0.f;
#endif
#if NR >= 1
            for (int r = 0; r < NR; ++r) q[r][k] = 0.f;
#endif
        }
    }
    if (run != 1u) return;
#if NR >= 1
    float ss[NR];
    for (int r = 0; r < NR; ++r) ss[r] = 0.f;
#endif
    for (int k = 0; k < PER; ++k) {
        const int c = tid + k * T;
#if NU >= 1
        s0[k] = fmaf(d[k], w0, s0[k] * h0);
        s1[k] = fmaf(d[k], w1, s1[k] * h1);
        s2[k] = fmaf(d[k], w2, s2[k] * h2);
#endif
#if NU >= 1 || INIT
        if (c < H) { Sb[c] = s0[k]; Sb[(size_t)H + c] = s1[k]; Sb[2 * (size_t)H + c] = s2[k]; }
#endif
#if NR >= 1
        for (int r = 0; r < NR; ++r) {
            m[r][k] = fmaf(rd.a[r][2], s2[k], fmaf(rd.a[r][1], s1[k], rd.a[r][0] * s0[k]));
            ss[r] = fmaf(m[r][k], m[r][k], ss[r]);
        }
#endif
    }
#if NR >= 1
    __shared__ float red[NR][32];
    __shared__ float tot[NR];
    const int lane = tid & 31, warp = tid >> 5, nw = T >> 5;
    for (int r = 0; r < NR; ++r) { WARPSUM(ss[r]) }
    if (lane == 0) for (int r = 0; r < NR; ++r) red[r][warp] = ss[r];
    __syncthreads();
    if (warp == 0) {
        for (int r = 0; r < NR; ++r) {
            float t = lane < nw ? red[r][lane] : 0.f;
            WARPSUM(t)
            if (lane == 0) tot[r] = t;
        }
    }
    __syncthreads();
    for (int r = 0; r < NR; ++r) {
        const float kk = 1.0f / sqrtf(tot[r] / (float)H + eps);
        for (int k = 0; k < PER; ++k) {
            const int c = tid + k * T;
            if (c < H) rd.o[r][offH + c] = m[r][k] * kk * q[r][k];
        }
    }
#endif
}
)KS";

// z = a + b (or the one that is given), optional store of z, then the rmsn kernel of linear.cpp
const char* ADDN_SRC = R"KS(
#define WARPSUM(t) for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
extern "C" __global__ void __launch_bounds__(1024) addn(const float* a, const float* b, const float* g, float* z, float* y, int n, float eps) {
    __shared__ float red[32];
    __shared__ float tot;
    const int tid = threadIdx.x, T = blockDim.x, lane = tid & 31, warp = tid >> 5, nw = T >> 5;
    const size_t off = (size_t)blockIdx.x * n;
    float v[PER], q[PER];
    for (int k = 0; k < PER; ++k) {
        const int c = tid + k * T;
        if (c < n) {
            float t;
            if (a && b) t = a[off + c] + b[off + c];
            else t = a ? a[off + c] : b[off + c];
            v[k] = t;
            if (z) z[off + c] = t;
            q[k] = g ? g[c] : 1.0f;
        } else { v[k] = 0.f; q[k] = 0.f; }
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

// z = +0 + w_0 y_0 + w_1 y_1 + ... in rank order (products rounded, no contraction: canon.h step 5), each
// row from yg (bit i of mask) or yc, then the rmsn of addn above
const char* MOES_SRC = R"KS(
#define WARPSUM(t) for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
struct Wts { float w[32]; };
extern "C" __global__ void __launch_bounds__(1024) moes(const float* yg, const float* yc, unsigned mask, Wts wt, int k, const float* g, float* z,
                                                        float* y, int n, float eps
#if AHEAD
                                                        , AheadArg ah
#endif
                                                        ) {
#if AHEAD
    if (ahead_block(ah)) return;
#endif
    __shared__ float red[32];
    __shared__ float tot;
    const int tid = threadIdx.x, T = blockDim.x, lane = tid & 31, warp = tid >> 5, nw = T >> 5;
    float v[PER], q[PER];
    for (int kk = 0; kk < PER; ++kk) {
        const int c = tid + kk * T;
        if (c < n) {
            float t = 0.0f;
            for (int i = 0; i < k; ++i) {
                const float* src = ((mask >> i) & 1u) ? yg : yc;
                t = __fadd_rn(t, __fmul_rn(wt.w[i], src[(size_t)i * n + c]));
            }
            v[kk] = t;
            if (z) z[c] = t;
            q[kk] = g ? g[c] : 1.0f;
        } else { v[kk] = 0.f; q[kk] = 0.f; }
    }
    float ss = 0.f;
    for (int kk = 0; kk < PER; ++kk) ss = fmaf(v[kk], v[kk], ss);
    WARPSUM(ss)
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float t = lane < nw ? red[lane] : 0.f;
        WARPSUM(t)
        if (lane == 0) tot = t;
    }
    __syncthreads();
    const float kk2 = 1.0f / sqrtf(tot / (float)n + eps);
    for (int kk = 0; kk < PER; ++kk) {
        const int c = tid + kk * T;
        if (c < n) y[c] = v[kk] * kk2 * q[kk];
    }
}
)KS";

// moes behind a doorbell (small.h moe_sum_rmsnorm_gated): thread 0 polls the host-mapped doorbell (ld.acquire.sys, a
// __nanosleep between polls) until it holds `want` or `limit_ns` have passed on the GPU clock, then publishes the outcome
// (run-if word, host-mapped result word, spin time). Released: the sum and the norm of moes, the same expressions in
// the same order; the CPU rows are read with system-scope loads (ordered after the acquire by the barrier). Given up:
// nothing else is written.
const char* MOEG_SRC = R"KS(
#define WARPSUM(t) for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
typedef unsigned long long u64;
struct Wts { float w[32]; };
__device__ __forceinline__ u64 gtime() { u64 t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ unsigned ld_acq_sys(const unsigned* p) { unsigned v; asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ float ld_sys(const float* p) { float v; asm volatile("ld.relaxed.sys.global.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void st_rlx_sys(unsigned* p, unsigned v) { asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
extern "C" __global__ void __launch_bounds__(1024) moeg(const float* yg, const float* yc, unsigned mask, Wts wt, int k, const float* g, float* z,
                                                        float* y, int n, float eps, const unsigned* bell, unsigned want, u64 limit_ns, int sleep_ns,
                                                        unsigned* run, unsigned* res, unsigned* spin
#if AHEAD
                                                        , AheadArg ah
#endif
                                                        ) {
#if AHEAD
    // The other thread blocks read the next weights into the L2 while block 0 waits for the doorbell, loads x 32 bytes per
    // thread at a time, and stop when it has rung (run[1] = want); with the doorbell already rung they read one round.
    if ((int)blockIdx.x >= ah.first) {
        __shared__ unsigned go;
        const unsigned step = ah.blocks * blockDim.x;
        unsigned i = (blockIdx.x - ah.first) * blockDim.x + threadIdx.x, acc = 0;
        int r = 0;
        for (;;) {
            for (int j = 0; j < ah.loads; ++j) {
                while (r < 4 && i >= ah.n[r]) { i -= ah.n[r]; ++r; }
                if (r < 4) { unsigned v; asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(ah.p[r] + 32ull * i)); acc ^= v; i += step; }
            }
            __syncthreads();
            if (threadIdx.x == 0) { unsigned s; asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(s) : "l"(run + 1) : "memory"); go = s != want && r < 4; }   // thread 0 has the block's lowest i
            if (acc == 0x9E3779B9u) *(volatile unsigned*)(run + 2) = acc;          // (a scratch word) the loads are waited for: they pace the loop
            __syncthreads();
            if (!go) return;
        }
    }
#endif
    __shared__ float red[32];
    __shared__ float tot;
    __shared__ unsigned ok;
    const int tid = threadIdx.x, T = blockDim.x, lane = tid & 31, warp = tid >> 5, nw = T >> 5;
    if (tid == 0) {
        const u64 t0 = gtime();
        u64 t = t0;
        unsigned r = 0;
        for (;;) {
            if (ld_acq_sys(bell) == want) { r = 1; break; }
            t = gtime();
            if (t - t0 >= limit_ns) break;
            if (sleep_ns > 0) __nanosleep((unsigned)sleep_ns);
        }
        t = gtime();
#if AHEAD
        asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(run + 1), "r"(want) : "memory");
#endif
        *(volatile unsigned*)run = r;
        // the outcome words need no ordering with other writes (a gate that gave up writes nothing else): relaxed stores,
        // no system-scope fence on the path to the routed sum
        const u64 us = (t - t0) / 1000;
        if (spin) st_rlx_sys(spin, us > 0xFFFFFFFEull ? 0xFFFFFFFEu : (unsigned)us);
        st_rlx_sys(res, 2u * want + (r ? 0u : 1u));
        ok = r;
    }
    __syncthreads();
    if (!ok) return;
    float v[PER], q[PER];
    for (int kk = 0; kk < PER; ++kk) {
        const int c = tid + kk * T;
        if (c < n) {
            float t = 0.0f;
            for (int i = 0; i < k; ++i) {
                const float x = ((mask >> i) & 1u) ? yg[(size_t)i * n + c] : ld_sys(yc + (size_t)i * n + c);
                t = __fadd_rn(t, __fmul_rn(wt.w[i], x));
            }
            v[kk] = t;
            if (z) z[c] = t;
            q[kk] = g ? g[c] : 1.0f;
        } else { v[kk] = 0.f; q[kk] = 0.f; }
    }
    float ss = 0.f;
    for (int kk = 0; kk < PER; ++kk) ss = fmaf(v[kk], v[kk], ss);
    WARPSUM(ss)
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float t = lane < nw ? red[lane] : 0.f;
        WARPSUM(t)
        if (lane == 0) tot = t;
    }
    __syncthreads();
    const float kk2 = 1.0f / sqrtf(tot / (float)n + eps);
    for (int kk = 0; kk < PER; ++kk) {
        const int c = tid + kk * T;
        if (c < n) y[c] = v[kk] * kk2 * q[kk];
    }
}
)KS";

// moeg for a gate that is queued before its block is routed (small.h moe_sum_rmsnorm_chained): the mask and the weights come from host
// memory, read behind the acquire of the bell together with all the CPU rows, so that the bus is crossed once.
const char* MOEC_SRC = R"KS(
#define WARPSUM(t) for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
typedef unsigned long long u64;
__device__ __forceinline__ u64 gtime() { u64 t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ unsigned ld_acq_sys(const unsigned* p) { unsigned v; asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ unsigned ldu_sys(const unsigned* p) { unsigned v; asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ float ld_sys(const float* p) { float v; asm volatile("ld.relaxed.sys.global.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void st_rlx_sys(unsigned* p, unsigned v) { asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
extern "C" __global__ void __launch_bounds__(1024) moec(const float* yg, const float* yc, const unsigned* args, const float* g, float* y, int n, float eps,
                                                        const unsigned* bell, unsigned want, u64 limit_ns, int sleep_ns, unsigned* run, unsigned* res, unsigned* spin) {
    __shared__ float red[32];
    __shared__ float tot;
    __shared__ unsigned ok, ma[1 + K];                     // mask, weights
    const int tid = threadIdx.x, T = blockDim.x, lane = tid & 31, warp = tid >> 5, nw = T >> 5;
    if (tid == 0) {
        unsigned r = 0;
        if (*(volatile unsigned*)run == 1u) {              // else the gate before gave up, and the host has heard it from that one
            const u64 t0 = gtime();
            u64 t = t0;
            for (;;) {
                const unsigned v = ld_acq_sys(bell);
                if (v == want) { r = 1; break; }
                if ((int)(v - want) > 0) break;            // the host went on without this gate
                t = gtime();
                if (t - t0 >= limit_ns) break;
                if (sleep_ns > 0) __nanosleep((unsigned)sleep_ns);
            }
            t = gtime();
            *(volatile unsigned*)run = r;
            const u64 us = (t - t0) / 1000;                // (relaxed stores: see moeg)
            if (spin) st_rlx_sys(spin, us > 0xFFFFFFFEull ? 0xFFFFFFFEu : (unsigned)us);
            st_rlx_sys(res, 2u * want + (r ? 0u : 1u));
        }
        ok = r;
    }
    __syncthreads();
    if (!ok) return;
    if (tid <= K) ma[tid] = ldu_sys(args + tid);
    float h[PER][K];
    for (int kk = 0; kk < PER; ++kk) { const int c = tid + kk * T; for (int i = 0; i < K; ++i) h[kk][i] = c < n ? ld_sys(yc + (size_t)i * n + c) : 0.0f; }
    __syncthreads();
    const unsigned mask = ma[0];
    float v[PER], q[PER];
    for (int kk = 0; kk < PER; ++kk) {
        const int c = tid + kk * T;
        if (c < n) {
            float t = 0.0f;
            for (int i = 0; i < K; ++i) {
                const float x = ((mask >> i) & 1u) ? yg[(size_t)i * n + c] : h[kk][i];
                t = __fadd_rn(t, __fmul_rn(__uint_as_float(ma[1 + i]), x));
            }
            v[kk] = t;
            q[kk] = g ? g[c] : 1.0f;
        } else { v[kk] = 0.f; q[kk] = 0.f; }
    }
    float ss = 0.f;
    for (int kk = 0; kk < PER; ++kk) ss = fmaf(v[kk], v[kk], ss);
    WARPSUM(ss)
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float t = lane < nw ? red[lane] : 0.f;
        WARPSUM(t)
        if (lane == 0) tot = t;
    }
    __syncthreads();
    const float kk2 = 1.0f / sqrtf(tot / (float)n + eps);
    for (int kk = 0; kk < PER; ++kk) {
        const int c = tid + kk * T;
        if (c < n) y[c] = v[kk] * kk2 * q[kk];
    }
}
)KS";

// a product with weights of 4 bits (small.h hint_mv): codes [rows][cols / 2], low nibble = even column, value = code - 8, then one
// float per row. x goes to 8 bits of its largest element, the sums are whole numbers.
const char* HINT_SRC = R"KS(
typedef unsigned int u32;
#define RB 8
#define NW (COLS / 1024)
extern "C" __global__ void __launch_bounds__(COLS / 32) hint4(const unsigned char* __restrict__ W, const float* __restrict__ sc, const float* __restrict__ x,
                                                             float* __restrict__ y, int B, int rows) {
    __shared__ float mx[NW];
    __shared__ int red[RB][NW];
    const int t = threadIdx.x, w = t >> 5, lane = t & 31, r0 = blockIdx.x * RB;
    uint4 a[RB];
#pragma unroll
    for (int r = 0; r < RB; ++r) a[r] = *(const uint4*)(W + (size_t)(r0 + r) * (COLS / 2) + 16 * t);
    for (int b = 0; b < B; ++b) {
        float v[32], m = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) { const float4 q = *(const float4*)(x + (size_t)b * COLS + 32 * t + 4 * i); v[4 * i] = q.x; v[4 * i + 1] = q.y; v[4 * i + 2] = q.z; v[4 * i + 3] = q.w; }
#pragma unroll
        for (int i = 0; i < 32; ++i) m = fmaxf(m, fabsf(v[i]));
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (lane == 0) mx[w] = m;
        __syncthreads();
        m = 0.f;
        for (int i = 0; i < NW; ++i) m = fmaxf(m, mx[i]);
        const float s = m > 0.f ? 127.f / m : 0.f;
        u32 even[4], odd[4]; int all = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            even[k] = odd[k] = 0u;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int p = (int)rintf(v[8 * k + 2 * i] * s), q = (int)rintf(v[8 * k + 2 * i + 1] * s);
                even[k] |= (u32)(p & 255) << (8 * i); odd[k] |= (u32)(q & 255) << (8 * i); all += p + q;
            }
        }
#pragma unroll
        for (int r = 0; r < RB; ++r) {
            const u32 c[4] = {a[r].x, a[r].y, a[r].z, a[r].w};
            int d = -8 * all;
#pragma unroll
            for (int k = 0; k < 4; ++k) { d = __dp4a((int)(c[k] & 0x0F0F0F0Fu), (int)even[k], d); d = __dp4a((int)((c[k] >> 4) & 0x0F0F0F0Fu), (int)odd[k], d); }
            for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
            if (lane == 0) red[r][w] = d;
        }
        __syncthreads();
        if (t < RB) { int d = 0; for (int i = 0; i < NW; ++i) d += red[t][i]; y[(size_t)b * rows + r0 + t] = (float)d * sc[r0 + t] / (s > 0.f ? s : 1.f); }
        __syncthreads();
    }
}
)KS";

const char* HOST_SRC = R"KS(
extern "C" __global__ void tohost(const float* __restrict__ src, float* dst, unsigned* flag, int n, unsigned seq, const unsigned* run_if, AheadArg ah) {
    if (ahead_block(ah)) return;
    if (run_if && *(const volatile unsigned*)run_if != 1u) return;      // cuda.h "CONDITIONAL LAUNCHES"
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *(volatile unsigned*)flag = seq;
}
extern "C" __global__ void copyf(const float* __restrict__ src, float* __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}
extern "C" __global__ void nop() {}
struct L2Arg { unsigned long long p[4]; unsigned n[4], piece[4], step[4]; };        // n and piece in sectors of 32 bytes, step in bytes
__device__ unsigned l2_sink;
extern "C" __global__ void readl2(L2Arg a, int loads) {
    const unsigned stride = gridDim.x * blockDim.x;
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x, acc = 0;
    int r = 0;
    while (r < 4) {
        for (int j = 0; j < loads; ++j) {
            while (r < 4 && i >= a.n[r]) { i -= a.n[r]; ++r; }
            if (r >= 4) break;
            const unsigned k = i / a.piece[r];
            unsigned v;
            asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(a.p[r] + (unsigned long long)k * a.step[r] + 32ull * (i - k * a.piece[r])));
            acc ^= v;
            i += stride;
        }
        if (acc == 0x9E3779B9u) *(volatile unsigned*)&l2_sink = acc;      // makes a thread wait for its loads, a few at a time
    }
}
extern "C" __global__ void sighost(unsigned* flag, unsigned seq) {
    __threadfence_system();
    *(volatile unsigned*)flag = seq;
}
)KS";

// candidate selection for GPU sampling (small.h logits_cand): 2048 values per thread block of 256 threads,
// 8 rounds of 256 consecutive values; the order of the survivors inside a round is the lane / warp order (ballot +
// popcount prefix), rounds in increasing order, blocks in increasing order: ascending index overall.
const char* CAND_SRC = R"KS(
#define CH 2048
#define FULL 0xffffffffu
__device__ __forceinline__ float wmax(float m) { for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(FULL, m, o)); return m; }
__device__ __forceinline__ unsigned wsum(unsigned v) { for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(FULL, v, o); return v; }
extern "C" __global__ void __launch_bounds__(256) cmax(const float* __restrict__ x, int n, float* __restrict__ pmax) {
    __shared__ float red[8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int base = blockIdx.x * CH;
    float m = __int_as_float(0xff800000);
    for (int k = 0; k < CH / 256; ++k) { const int i = base + k * 256 + tid; if (i < n) m = fmaxf(m, x[i]); }
    m = wmax(m);
    if (lane == 0) red[warp] = m;
    __syncthreads();
    if (tid == 0) { float t = red[0]; for (int w = 1; w < 8; ++w) t = fmaxf(t, red[w]); pmax[blockIdx.x] = t; }
}
extern "C" __global__ void __launch_bounds__(256) ccomp(const float* __restrict__ x, int n, const float* __restrict__ pmax, int G, float delta,
                                                        unsigned* __restrict__ cnt, uint2* __restrict__ stage, unsigned* __restrict__ out) {
    __shared__ float red[8];
    __shared__ unsigned wc[8];
    __shared__ float sR;
    __shared__ unsigned run;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float m = __int_as_float(0xff800000);
    for (int j = tid; j < G; j += 256) m = fmaxf(m, pmax[j]);
    m = wmax(m);
    if (lane == 0) red[warp] = m;
    __syncthreads();
    if (tid == 0) {
        float M = red[0];
        for (int w = 1; w < 8; ++w) M = fmaxf(M, red[w]);
        sR = (M + delta) - 1e-4f * (1.0f + fabsf(M) + fabsf(delta));
        run = 0;
        if (blockIdx.x == 0) out[1] = __float_as_uint(M);
    }
    __syncthreads();
    const float R = sR;
    const int base = blockIdx.x * CH;
    for (int k = 0; k < CH / 256; ++k) {
        const int i = base + k * 256 + tid;
        float v = 0.f;
        bool p = false;
        if (i < n) { v = x[i]; p = v >= R; }
        const unsigned b = __ballot_sync(FULL, p);
        if (lane == 0) wc[warp] = __popc(b);
        __syncthreads();
        unsigned off = run;
        for (int w = 0; w < warp; ++w) off += wc[w];
        if (p) stage[base + off + __popc(b & ((1u << lane) - 1u))] = make_uint2((unsigned)i, __float_as_uint(v));
        __syncthreads();
        if (tid == 0) { unsigned t = 0; for (int w = 0; w < 8; ++w) t += wc[w]; run += t; }
        __syncthreads();
    }
    if (tid == 0) cnt[blockIdx.x] = run;
}
extern "C" __global__ void __launch_bounds__(256) cgather(const unsigned* __restrict__ cnt, int G, const uint2* __restrict__ stage,
                                                          unsigned* __restrict__ out, int cap) {
    __shared__ unsigned s1[8], s2[8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, me = blockIdx.x;
    unsigned before = 0, all = 0;
    for (int j = tid; j < G; j += 256) { const unsigned c = cnt[j]; all += c; if (j < me) before += c; }
    before = wsum(before); all = wsum(all);
    if (lane == 0) { s1[warp] = before; s2[warp] = all; }
    __syncthreads();
    unsigned off = 0, tot = 0;
    for (int w = 0; w < 8; ++w) { off += s1[w]; tot += s2[w]; }
    if (me == 0 && tid == 0) { out[0] = tot; out[2] = 0; out[3] = 0; }
    const unsigned my = cnt[me];
    uint2* pairs = (uint2*)(out + 4);
    for (unsigned j = tid; j < my; j += 256) {
        const unsigned pos = off + j;
        if (pos < (unsigned)cap) pairs[pos] = stage[(size_t)me * CH + j];
    }
}
)KS";

int func_max_threads(Fn f) {
    typedef int(__stdcall* GetAttr)(int*, int, void*);
    static GetAttr get = nullptr;
    if (!get) {
        HMODULE h = GetModuleHandleA("nvcuda.dll");
        get = h ? (GetAttr)(void*)GetProcAddress(h, "cuFuncGetAttribute") : nullptr;
        if (!get) die("small: cuFuncGetAttribute not found (gpu::init() not called?)");
    }
    int v = 0;
    if (get(&v, 0 /*MAX_THREADS_PER_BLOCK*/, f)) die("small: cuFuncGetAttribute failed");
    return v;
}

struct KeyFn { int a, b, c, d; Fn f; int maxt; };
std::vector<KeyFn> g_resn, g_addn;
Fn g_tohost = nullptr, g_sighost = nullptr, g_nop = nullptr, g_copyf = nullptr, g_readl2 = nullptr;

const int kAheadKey = 1 << 20;     // added to the key's d: the variant whose extra thread blocks prefetch weights (cuda.h "WEIGHT RUN-AHEAD")
// defs() and name() build the strings of a kernel that is not compiled yet: called once per key, not once per launch
template <class D, class N>
const KeyFn& get_fn(std::vector<KeyFn>& cache, const char* src, const char* entry, int a, int b, int c, int d, D make_defs, N make_name) {
    for (const KeyFn& k : cache) if (k.a == a && k.b == b && k.c == c && k.d == d) return k;
    std::vector<std::string> defs = make_defs();
    std::string name = make_name();
    const bool ahead = d >= kAheadKey;
    defs.push_back(ahead ? "AHEAD=1" : "AHEAD=0");
    if (ahead) name += "_ah";
    Module* m = compile(name.c_str(), (std::string(AHEAD_KSRC) + src).c_str(), defs);
    Fn f = function(m, entry);
    cache.push_back({a, b, c, d, f, func_max_threads(f)});
    return cache.back();
}

// linear.cpp norm_geometry's nominal thread count (linear_tune.resid_threads or 1024, at most round32(width))
int nominal_threads(int width) {
    int t = linear_tune.resid_threads > 0 ? linear_tune.resid_threads : 1024;
    if (t % 32 != 0 || t < 32 || t > 1024) die("linear_tune.resid_threads = %d must be a multiple of 32 in [32, 1024]", t);
    return std::min(t, (width + 31) / 32 * 32);
}

bool overlaps(dptr a, size_t na, dptr b, size_t nb) { return a && b && a < b + nb && b < a + na; }

void resn_impl(const char* who, bool init, dptr S, dptr e, int B, int H, dptr u, dptr u2, const f32* w, const f32* rho, const Read* reads,
               int n_reads, f32 eps) {
    if (B < 1 || B > kMaxB) die("%s: B = %d outside 1..%d", who, B, kMaxB);
    if (H < 1 || H > kMaxWidth) die("%s: H = %d outside 1..%d", who, H, kMaxWidth);
    if (n_reads < 0 || n_reads > kMaxReads) die("%s: n_reads = %d outside 0..%d", who, n_reads, kMaxReads);
    if (!S) die("%s: null stream pointer", who);
    if (init && !e) die("%s: null embedding pointer", who);
    if (!u && u2) { u = u2; u2 = 0; }
    const int nu = u ? (u2 ? 2 : 1) : 0;
    if (!init && nu == 0 && n_reads == 0) return;
    if (nu && (!w || !rho)) die("%s: write requested without w / rho", who);
    if (n_reads && !reads) die("%s: n_reads = %d without reads", who, n_reads);
    const size_t row = (size_t)B * H * sizeof(f32);
    if (init && overlaps(S, 3 * row, e, row)) die("%s: the embedding overlaps the streams", who);
    for (int i = 0; i < n_reads; i++) {
        const dptr o = reads[i].out;
        if (!o) die("%s: read %d has no output buffer", who, i);
        if (overlaps(o, row, S, 3 * row)) die("%s: output %d overlaps the streams", who, i);
        if (overlaps(o, row, u, row) || overlaps(o, row, u2, row) || overlaps(o, row, e, row)) die("%s: output %d overlaps an input vector", who, i);
        for (int j = 0; j < n_reads; j++) {
            if (overlaps(o, row, reads[j].gain, (size_t)H * sizeof(f32))) die("%s: output %d overlaps the gain of read %d", who, i, j);
            if (j < i && overlaps(o, row, reads[j].out, row)) die("%s: outputs %d and %d overlap", who, j, i);
        }
    }
    if (overlaps(S, 3 * row, u, row) || overlaps(S, 3 * row, u2, row)) die("%s: an update vector overlaps the streams", who);
    const int T = nominal_threads(H);
    const int per = (H + T - 1) / T;
    AheadArg ah;
    const int extra = ahead_take(&ah, B, T);
    const KeyFn& k = get_fn(g_resn, RESN_SRC, "resn", init ? 1 : 0, nu, n_reads, per + (extra ? kAheadKey : 0),
                            [&] { return std::vector<std::string>{strf("INIT=%d", init ? 1 : 0), strf("NU=%d", nu), strf("NR=%d", n_reads), strf("PER=%d", per)}; },
                            [&] { return strf("small_resn_i%d_u%d_r%d_p%d", init ? 1 : 0, nu, n_reads, per); });
    if (k.maxt < T) die("%s: the fused kernel cannot launch %d threads (limit %d) for width %d", who, T, k.maxt, H);
    struct Rd { f32 a[4][3]; dptr o[4]; dptr g[4]; } rd;
    memset(&rd, 0, sizeof rd);
    for (int i = 0; i < n_reads; i++) {
        for (int s = 0; s < 3; s++) rd.a[i][s] = reads[i].r[s];
        rd.o[i] = reads[i].out;
        rd.g[i] = reads[i].gain;
    }
    f32 wv[3] = {0, 0, 0}, hv[3] = {1, 1, 1};
    if (nu) for (int s = 0; s < 3; s++) { wv[s] = w[s]; hv[s] = rho[s]; }
    // the run-if word only for a stream write (a read-only pass changes no state: it always runs)
    dptr ri = (nu || init) ? run_if() : 0;
    void* args[] = {&S, &u, &u2, &e, &rd, &H, &eps, &wv[0], &wv[1], &wv[2], &hv[0], &hv[1], &hv[2], &ri, &ah};
    launch(k.f, (u32)(B + extra), 1, 1, (u32)T, 1, 1, 0, args);
}

} // namespace

void add_rmsnorm(dptr a, dptr b, dptr gain, dptr z_out, dptr y, int B, int n, f32 eps) {
    if (B < 1 || B > kMaxB) die("add_rmsnorm: B = %d outside 1..%d", B, kMaxB);
    if (n < 1 || n > kMaxWidth) die("add_rmsnorm: n = %d outside 1..%d", n, kMaxWidth);
    if (!y || (!a && !b)) die("add_rmsnorm: null device pointer (y, or both a and b)");
    const size_t row = (size_t)B * n * sizeof(f32), gb = (size_t)n * sizeof(f32);
    for (dptr o : {y, z_out})
        if (overlaps(o, row, a, row) || overlaps(o, row, b, row) || overlaps(o, row, gain, gb)) die("add_rmsnorm: an output overlaps an input");
    if (overlaps(y, row, z_out, row)) die("add_rmsnorm: y overlaps z_out");
    const int T = nominal_threads(n);
    const int per = (n + T - 1) / T;
    const KeyFn& k = get_fn(g_addn, ADDN_SRC, "addn", per, 0, 0, 0, [&] { return std::vector<std::string>{strf("PER=%d", per)}; }, [&] { return strf("small_addn_p%d", per); });
    if (k.maxt < T) die("add_rmsnorm: the fused kernel cannot launch %d threads (limit %d) for width %d", T, k.maxt, n);
    void* args[] = {&a, &b, &gain, &z_out, &y, &n, &eps};
    launch(k.f, (u32)B, 1, 1, (u32)T, 1, 1, 0, args);
}

static std::vector<KeyFn> g_moes;
void moe_sum_rmsnorm(dptr yg, dptr yc, u32 gpu_mask, const f32* w, int k, dptr gain, dptr z_out, dptr y, int n, f32 eps) {
    if (n < 1 || n > kMaxWidth) die("moe_sum_rmsnorm: n = %d outside 1..%d", n, kMaxWidth);
    if (k < 0 || k > 32) die("moe_sum_rmsnorm: k = %d outside 0..32", k);
    if (k > 0 && !w) die("moe_sum_rmsnorm: null weights");
    if (!y) die("moe_sum_rmsnorm: null output");
    const u32 used = k == 32 ? 0xFFFFFFFFu : ((1u << k) - 1u);
    if ((gpu_mask & used) && !yg) die("moe_sum_rmsnorm: GPU rows requested without yg");
    if ((~gpu_mask & used) && !yc) die("moe_sum_rmsnorm: CPU rows requested without yc");
    const size_t rows = (size_t)k * n * sizeof(f32), row = (size_t)n * sizeof(f32);
    for (dptr o : {y, z_out})
        if (overlaps(o, row, yg, rows) || overlaps(o, row, yc, rows) || overlaps(o, row, gain, row)) die("moe_sum_rmsnorm: an output overlaps an input");
    if (overlaps(y, row, z_out, row)) die("moe_sum_rmsnorm: y overlaps z_out");
    const int T = nominal_threads(n);
    const int per = (n + T - 1) / T;
    AheadArg ah;
    const int extra = ahead_take(&ah, 1, T);
    const KeyFn& kf = get_fn(g_moes, MOES_SRC, "moes", per, 0, 0, extra ? kAheadKey : 0, [&] { return std::vector<std::string>{strf("PER=%d", per)}; }, [&] { return strf("small_moes_p%d", per); });
    if (kf.maxt < T) die("moe_sum_rmsnorm: the kernel cannot launch %d threads (limit %d) for width %d", T, kf.maxt, n);
    struct Wts { f32 w[32]; } wt;
    memset(&wt, 0, sizeof wt);
    for (int i = 0; i < k; i++) wt.w[i] = w[i];
    void* args[] = {&yg, &yc, &gpu_mask, &wt, &k, &gain, &z_out, &y, &n, &eps, &ah};
    launch(kf.f, (u32)(1 + extra), 1, 1, (u32)T, 1, 1, 0, args);
}

static std::vector<KeyFn> g_moeg;
void moe_sum_rmsnorm_gated(dptr yg, dptr yc, u32 gpu_mask, const f32* w, int k, dptr gain, dptr z_out, dptr y, int n, f32 eps, const Bell& bell,
                           u32 want, dptr spin) {
    if (n < 1 || n > kMaxWidth) die("moe_sum_rmsnorm_gated: n = %d outside 1..%d", n, kMaxWidth);
    if (k < 0 || k > 32) die("moe_sum_rmsnorm_gated: k = %d outside 0..32", k);
    if (k > 0 && !w) die("moe_sum_rmsnorm_gated: null weights");
    if (!y) die("moe_sum_rmsnorm_gated: null output");
    if (!bell.bell_d || !bell.run_d || !bell.res_d) die("moe_sum_rmsnorm_gated: the doorbell words are not set");
    if (bell.limit_us < 1 || bell.limit_us > 100000) die("moe_sum_rmsnorm_gated: limit %u us outside 1..100000", bell.limit_us);
    const u32 used = k == 32 ? 0xFFFFFFFFu : ((1u << k) - 1u);
    if ((gpu_mask & used) && !yg) die("moe_sum_rmsnorm_gated: GPU rows requested without yg");
    if ((~gpu_mask & used) && !yc) die("moe_sum_rmsnorm_gated: CPU rows requested without yc");
    const size_t rows = (size_t)k * n * sizeof(f32), row = (size_t)n * sizeof(f32);
    for (dptr o : {y, z_out})
        if (overlaps(o, row, yg, rows) || overlaps(o, row, yc, rows) || overlaps(o, row, gain, row)) die("moe_sum_rmsnorm_gated: an output overlaps an input");
    if (overlaps(y, row, z_out, row)) die("moe_sum_rmsnorm_gated: y overlaps z_out");
    const int T = nominal_threads(n);
    const int per = (n + T - 1) / T;
    AheadArg ah;
    const int extra = ahead_take(&ah, 1, T);
    const KeyFn& kf = get_fn(g_moeg, MOEG_SRC, "moeg", per, 0, 0, extra ? kAheadKey : 0, [&] { return std::vector<std::string>{strf("PER=%d", per)}; }, [&] { return strf("small_moeg_p%d", per); });
    if (kf.maxt < T) die("moe_sum_rmsnorm_gated: the kernel cannot launch %d threads (limit %d) for width %d", T, kf.maxt, n);
    struct Wts { f32 w[32]; } wt;
    memset(&wt, 0, sizeof wt);
    for (int i = 0; i < k; i++) wt.w[i] = w[i];
    unsigned long long limit_ns = (unsigned long long)bell.limit_us * 1000ull;
    int sleep_ns = bell.sleep_ns;
    dptr bd = bell.bell_d, rd = bell.run_d, sd = bell.res_d;
    void* args[] = {&yg, &yc, &gpu_mask, &wt, &k, &gain, &z_out, &y, &n, &eps, &bd, &want, &limit_ns, &sleep_ns, &rd, &sd, &spin, &ah};
    launch(kf.f, (u32)(1 + extra), 1, 1, (u32)T, 1, 1, 0, args);
}

void streams_init_read(dptr S, dptr e, int B, int H, const Read* reads, int n_reads, f32 eps) {
    resn_impl("streams_init_read", true, S, e, B, H, 0, 0, nullptr, nullptr, reads, n_reads, eps);
}

void residual_n(dptr S, int B, int H, dptr u, dptr u2, const f32* w, const f32* rho, const Read* reads, int n_reads, f32 eps) {
    resn_impl("residual_n", false, S, 0, B, H, u, u2, w, rho, reads, n_reads, eps);
}

static void host_init() {
    if (g_tohost) return;
    Module* m = compile("small_host", (std::string(AHEAD_KSRC) + HOST_SRC).c_str());
    g_nop = function(m, "nop");
    g_copyf = function(m, "copyf");
    g_readl2 = function(m, "readl2");
    g_tohost = function(m, "tohost");
    g_sighost = function(m, "sighost");
}

void to_host(dptr src, dptr dst_dev, int n, dptr flag_dev, u32 seq) {
    if (n < 1 || n > kMaxToHost) die("to_host: n = %d outside 1..%d", n, kMaxToHost);
    if (!src || !dst_dev || !flag_dev) die("to_host: null pointer");
    host_init();
    dptr ri = run_if();
    AheadArg ah;
    const int extra = ahead_take(&ah, 1, 1024);
    if (!extra) ah.first = 1;
    launch1(g_tohost, (u32)(1 + extra), 1024, src, dst_dev, flag_dev, n, seq, ri, ah);
}

void read_aside(const L2Range* r, int n, bool behind, int blocks, int loads) {
    if (n < 0 || n > 4) die("read_aside: %d ranges (0..4)", n);
    if (blocks < 1 || loads < 1) die("read_aside: %d blocks, %d loads", blocks, loads);
    struct { u64 p[4]; u32 n[4], piece[4], step[4]; } a{};
    size_t all = 0;
    for (int i = 0; i < n; i++) {
        const L2Range& q = r[i];
        if (!q.p || !q.piece || (q.p | q.n | q.piece | q.step) & 31 || q.n > (size_t)1 << 30) die("read_aside: range %d: address, bytes, piece and step must be multiples of 32", i);
        a.p[i] = q.p;
        a.n[i] = (u32)(q.n / 32);
        a.piece[i] = q.piece / 32;
        a.step[i] = q.step;
        all += q.n;
    }
    if (!all || !graph_open()) return;
    host_init();
    GraphAside apart(behind);
    launch1(g_readl2, (u32)blocks, 1024, a, loads);
}

static void host_row(const HostMat& W, int r, f32* v) {
    const size_t C = (size_t)W.cols;
    if (W.kind == MatKind::FP8) {
        static const std::vector<f32> code = [] { std::vector<f32> t(256); for (int b = 0; b < 256; b++) t[(size_t)b] = e4m3_to_f32((u8)b); return t; }();
        const u8 *w = W.w.data() + (size_t)r * C, *s = W.s.data() + (size_t)r * (C / 32);
        for (size_t g = 0; g < C / 32; g++) {
            const f32 k = std::ldexp(1.0f, (int)s[g] - 127);
            for (size_t c = 32 * g; c < 32 * g + 32; c++) v[c] = code[w[c]] * k;
        }
        return;
    }
    const u16* w = (const u16*)W.w.data() + (size_t)r * C;
    for (size_t c = 0; c < C; c++) v[c] = bf16_to_f32(w[c]);
}
size_t hint_bytes(int rows, int cols) { return ((size_t)rows * (size_t)cols / 2 + (size_t)rows * 4 + 15) & ~(size_t)15; }
bool hint_pack(const HostMat& W, int rows, std::vector<u8>& out) {
    const int C = W.cols;
    if (C < 1024 || C % 1024 || C > 32768 || rows < 8 || rows % 8 || rows > W.rows) return false;
    const size_t at = out.size();
    out.resize(at + hint_bytes(rows, C), 0);
    u8* codes = out.data() + at;
    u8* steps = codes + (size_t)rows * C / 2;
    std::vector<f32> v((size_t)C);
    for (int r = 0; r < rows; r++) {
        double e = 0;
        host_row(W, r, v.data());
        for (int c = 0; c < C; c++) e += (double)v[(size_t)c] * v[(size_t)c];
        const f32 st = (f32)(std::sqrt(e / C) * 0.35), k = st > 0 ? 1.0f / st : 0.0f;     // steps of 0.35 standard deviations, 2.6 of them each side
        for (int c = 0; c < C; c++) {
            const int q = std::max(0, std::min(15, (int)std::floor(v[(size_t)c] * k + 8.5f)));
            codes[(size_t)r * (C / 2) + c / 2] |= (u8)(c & 1 ? q << 4 : q);
        }
        memcpy(steps + 4 * (size_t)r, &st, 4);
    }
    return true;
}
static std::vector<std::pair<int, Fn>> g_hint;                // by columns
static Fn hint_fn(int cols) {
    for (auto& p : g_hint) if (p.first == cols) return p.second;
    g_hint.push_back({cols, function(compile("small_hint", HINT_SRC, {strf("COLS=%d", cols)}), "hint4")});
    return g_hint.back().second;
}
void hint_prepare(int cols) { hint_fn(cols); }
void hint_mv(dptr h, int rows, int cols, dptr x, dptr y, int B) {
    if (!h || !x || !y || (h & 15) || (x & 15) || B < 1 || rows % 8 || cols % 1024) die("hint_mv: bad argument");
    const Fn f = hint_fn(cols);
    const dptr sc = h + (dptr)((size_t)rows * cols / 2);
    launch1(f, (u32)(rows / 8), (u32)(cols / 32), h, sc, x, y, B, rows);
}

void copy_floats(dptr src, dptr dst, int n) {
    if (n < 1 || !src || !dst) die("copy_floats: n = %d or a null pointer", n);
    host_init();
    launch1(g_copyf, (u32)((n + 511) / 512), 512, src, dst, n);
}

void nop_kernels(int n) {
    host_init();
    for (int i = 0; i < n; i++) launch(g_nop, 1, 1, 1, 32, 1, 1, 0, nullptr);
}

void signal_host(dptr flag_dev, u32 seq) {
    if (!flag_dev) die("signal_host: null pointer");
    host_init();
    launch1(g_sighost, 1, 1, flag_dev, seq);
}

// ---- GPU candidate selection for sampling
static const int kCandChunk = 2048;
static const int kCandMaxN = 1 << 24;
static Fn g_cmax = nullptr, g_ccomp = nullptr, g_cgather = nullptr;
static int cand_blocks(int n) { return (n + kCandChunk - 1) / kCandChunk; }
size_t cand_scratch_bytes(int n) {
    const size_t G = (size_t)cand_blocks(n);
    return ((G * 8 + 15) & ~(size_t)15) + G * (size_t)kCandChunk * 8;
}
size_t cand_out_bytes(int cap) { return 16 + (size_t)(cap > 0 ? cap : 0) * 8; }
void logits_cand(dptr x, int n, f32 delta, dptr scratch, dptr out, int cap) {
    if (n < 1 || n > kCandMaxN) die("logits_cand: n = %d outside 1..%d", n, kCandMaxN);
    if (!x || !scratch || !out) die("logits_cand: null pointer");
    if (cap < 0) die("logits_cand: cap = %d", cap);
    if (!(delta <= 0.0f)) die("logits_cand: delta = %g must be <= 0", (double)delta);
    if (!g_cmax) {
        Module* m = compile("small_cand", CAND_SRC);
        g_cmax = function(m, "cmax");
        g_ccomp = function(m, "ccomp");
        g_cgather = function(m, "cgather");
    }
    int G = cand_blocks(n);
    dptr pmax = scratch, cnt = scratch + (dptr)G * 4, stage = scratch + (dptr)(((size_t)G * 8 + 15) & ~(size_t)15);
    launch1(g_cmax, (u32)G, 256, x, n, pmax);
    launch1(g_ccomp, (u32)G, 256, x, n, pmax, G, delta, cnt, stage, out);
    launch1(g_cgather, (u32)G, 256, cnt, G, stage, out, cap);
}

// ---- two rows (small.h moe_sum_rmsnorm_pair): the arithmetic of moes / moeg for each row, both in one thread block, so that one
// gate decides for both
static const char* MOE2_SRC = R"KS(
#define WARPSUM(t) for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
typedef unsigned long long u64;
struct Wts { float w[2][32]; unsigned mask[2]; };
__device__ __forceinline__ u64 gtime() { u64 t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ unsigned ld_acq_sys(const unsigned* p) { unsigned v; asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ float ld_sys(const float* p) { float v; asm volatile("ld.relaxed.sys.global.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void st_rlx_sys(unsigned* p, unsigned v) { asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
extern "C" __global__ void __launch_bounds__(1024) moe2(const float* yg, const float* yc, Wts wt, int k, const float* g, float* y, int n, float eps,
                                                        const unsigned* bell, unsigned want, u64 limit_ns, int sleep_ns, unsigned* run, unsigned* res,
                                                        unsigned* spin
#if AHEAD
                                                        , AheadArg ah
#endif
                                                        ) {
#if AHEAD
    if (!bell && ahead_block(ah)) return;
    if ((int)blockIdx.x >= ah.first) {                     // as moeg: weights into the L2 until the doorbell has rung
        __shared__ unsigned go;
        const unsigned step = ah.blocks * blockDim.x;
        unsigned i = (blockIdx.x - ah.first) * blockDim.x + threadIdx.x, acc = 0;
        int r = 0;
        for (;;) {
            for (int j = 0; j < ah.loads; ++j) {
                while (r < 4 && i >= ah.n[r]) { i -= ah.n[r]; ++r; }
                if (r < 4) { unsigned v; asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(ah.p[r] + 32ull * i)); acc ^= v; i += step; }
            }
            __syncthreads();
            if (threadIdx.x == 0) { unsigned s; asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(s) : "l"(run + 1) : "memory"); go = s != want && r < 4; }
            if (acc == 0x9E3779B9u) *(volatile unsigned*)(run + 2) = acc;
            __syncthreads();
            if (!go) return;
        }
    }
#endif
    __shared__ float red[2][32];
    __shared__ float tot[2];
    __shared__ unsigned ok;
    const int tid = threadIdx.x, T = blockDim.x, lane = tid & 31, warp = tid >> 5, nw = T >> 5;
    if (bell) {
        if (tid == 0) {
            const u64 t0 = gtime();
            u64 t = t0;
            unsigned r = 0;
            for (;;) {
                if (ld_acq_sys(bell) == want) { r = 1; break; }
                t = gtime();
                if (t - t0 >= limit_ns) break;
                if (sleep_ns > 0) __nanosleep((unsigned)sleep_ns);
            }
            t = gtime();
#if AHEAD
            asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(run + 1), "r"(want) : "memory");
#endif
            *(volatile unsigned*)run = r;
            const u64 us = (t - t0) / 1000;
            if (spin) st_rlx_sys(spin, us > 0xFFFFFFFEull ? 0xFFFFFFFEu : (unsigned)us);
            st_rlx_sys(res, 2u * want + (r ? 0u : 1u));
            ok = r;
        }
        __syncthreads();
        if (!ok) return;
    }
    float v[2][PER], q[PER];
    for (int kk = 0; kk < PER; ++kk) { const int c = tid + kk * T; q[kk] = c < n ? (g ? g[c] : 1.0f) : 0.f; }
    for (int b = 0; b < 2; ++b) {
        const float* ygb = yg + (size_t)b * k * n;
        const float* ycb = yc + (size_t)b * k * n;
        for (int kk = 0; kk < PER; ++kk) {
            const int c = tid + kk * T;
            float t = 0.0f;
            if (c < n)
                for (int i = 0; i < k; ++i) {
                    const float x = ((wt.mask[b] >> i) & 1u) ? ygb[(size_t)i * n + c] : ld_sys(ycb + (size_t)i * n + c);
                    t = __fadd_rn(t, __fmul_rn(wt.w[b][i], x));
                }
            v[b][kk] = t;
        }
        float ss = 0.f;
        for (int kk = 0; kk < PER; ++kk) ss = fmaf(v[b][kk], v[b][kk], ss);
        WARPSUM(ss)
        if (lane == 0) red[b][warp] = ss;
    }
    __syncthreads();
    if (warp == 0) {
        for (int b = 0; b < 2; ++b) {
            float t = lane < nw ? red[b][lane] : 0.f;
            WARPSUM(t)
            if (lane == 0) tot[b] = t;
        }
    }
    __syncthreads();
    for (int b = 0; b < 2; ++b) {
        const float kk2 = 1.0f / sqrtf(tot[b] / (float)n + eps);
        for (int kk = 0; kk < PER; ++kk) {
            const int c = tid + kk * T;
            if (c < n) y[(size_t)b * n + c] = v[b][kk] * kk2 * q[kk];
        }
    }
}
)KS";

static std::vector<KeyFn> g_moec;
static const KeyFn& moec_fn(int k, int n) {
    const int T = nominal_threads(n), per = (n + T - 1) / T;
    return get_fn(g_moec, MOEC_SRC, "moec", per, k, 0, 0, [&] { return std::vector<std::string>{strf("PER=%d", per), strf("K=%d", k)}; }, [&] { return strf("small_moec_p%d_k%d", per, k); });
}
void moe_sum_rmsnorm_chained_prepare(int k, int n) { moec_fn(k, n); }
void moe_sum_rmsnorm_chained(dptr yg, dptr yc, dptr args_d, int k, dptr gain, dptr y, int n, f32 eps, const Bell& bell, u32 want, dptr spin) {
    if (n < 1 || n > kMaxWidth) die("moe_sum_rmsnorm_chained: n = %d outside 1..%d", n, kMaxWidth);
    if (k < 1 || k > 16) die("moe_sum_rmsnorm_chained: k = %d outside 1..16", k);
    if (!yg || !yc || !args_d || !y || !bell.bell_d || !bell.run_d || !bell.res_d) die("moe_sum_rmsnorm_chained: null argument");
    if (bell.limit_us < 1 || bell.limit_us > 100000) die("moe_sum_rmsnorm_chained: limit %u us outside 1..100000", bell.limit_us);
    const size_t rows = (size_t)k * n * sizeof(f32), row = (size_t)n * sizeof(f32);
    if (overlaps(y, row, yg, rows) || overlaps(y, row, yc, rows) || overlaps(y, row, gain, row)) die("moe_sum_rmsnorm_chained: the output overlaps an input");
    const int T = nominal_threads(n);
    const KeyFn& kf = moec_fn(k, n);
    if (kf.maxt < T || T <= k) die("moe_sum_rmsnorm_chained: the kernel cannot launch %d threads (limit %d) for width %d", T, kf.maxt, n);
    unsigned long long limit_ns = (unsigned long long)bell.limit_us * 1000ull;
    int sleep_ns = bell.sleep_ns;
    dptr bd = bell.bell_d, rd = bell.run_d, sd = bell.res_d;
    void* args[] = {&yg, &yc, &args_d, &gain, &y, &n, &eps, &bd, &want, &limit_ns, &sleep_ns, &rd, &sd, &spin};
    launch(kf.f, 1, 1, 1, (u32)T, 1, 1, 0, args);
}

static std::vector<KeyFn> g_moe2;
void moe_sum_rmsnorm_pair(dptr yg, dptr yc, const u32* gpu_mask, const f32* w, int k, dptr gain, dptr y, int n, f32 eps, const Bell* bell, u32 want, dptr spin) {
    if (n < 1 || n > kMaxWidth) die("moe_sum_rmsnorm_pair: n = %d outside 1..%d", n, kMaxWidth);
    if (k < 1 || k > 32) die("moe_sum_rmsnorm_pair: k = %d outside 1..32", k);
    if (!w || !gpu_mask || !yg || !yc || !y) die("moe_sum_rmsnorm_pair: null argument");
    const size_t rows = 2 * (size_t)k * n * sizeof(f32), row = (size_t)n * sizeof(f32);
    if (overlaps(y, 2 * row, yg, rows) || overlaps(y, 2 * row, yc, rows) || overlaps(y, 2 * row, gain, row)) die("moe_sum_rmsnorm_pair: the output overlaps an input");
    const int T = nominal_threads(n);
    const int per = (n + T - 1) / T;
    AheadArg ah;
    const int extra = ahead_take(&ah, 1, T);
    const KeyFn& kf = get_fn(g_moe2, MOE2_SRC, "moe2", per, 0, 0, extra ? kAheadKey : 0, [&] { return std::vector<std::string>{strf("PER=%d", per)}; }, [&] { return strf("small_moe2_p%d", per); });
    if (kf.maxt < T) die("moe_sum_rmsnorm_pair: the kernel cannot launch %d threads (limit %d) for width %d", T, kf.maxt, n);
    struct Wts { f32 w[2][32]; u32 mask[2]; } wt;
    memset(&wt, 0, sizeof wt);
    for (int b = 0; b < 2; b++) { wt.mask[b] = gpu_mask[b]; for (int i = 0; i < k; i++) wt.w[b][i] = w[b * k + i]; }
    dptr bd = 0, rd = 0, sd = 0;
    unsigned long long limit_ns = 0;
    int sleep_ns = 0;
    if (bell) {
        if (!bell->bell_d || !bell->run_d || !bell->res_d) die("moe_sum_rmsnorm_pair: the doorbell words are not set");
        if (bell->limit_us < 1 || bell->limit_us > 100000) die("moe_sum_rmsnorm_pair: limit %u us outside 1..100000", bell->limit_us);
        bd = bell->bell_d; rd = bell->run_d; sd = bell->res_d;
        limit_ns = (unsigned long long)bell->limit_us * 1000ull;
        sleep_ns = bell->sleep_ns;
    }
    void* args[] = {&yg, &yc, &wt, &k, &gain, &y, &n, &eps, &bd, &want, &limit_ns, &sleep_ns, &rd, &sd, &spin, &ah};
    launch(kf.f, (u32)(1 + extra), 1, 1, (u32)T, 1, 1, 0, args);
}

} // namespace nc::gpu
