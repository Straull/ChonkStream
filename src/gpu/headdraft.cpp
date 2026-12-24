// headdraft.cpp — see headdraft.h
#include "headdraft.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>

#include "headcalib.h"

namespace nc::gpu {
namespace {

const char* HD_SRC = R"KS(
typedef unsigned int u32;
typedef unsigned long long u64;
#define NP 8
#define J 4
#define NV 4
__device__ __forceinline__ u32 okey(float f) { const u32 b = __float_as_uint(f); return (b & 0x80000000u) ? ~b : (b | 0x80000000u); }
__device__ __forceinline__ u64 lanemax(u64 key) {
    for (int o = 16; o > 0; o >>= 1) { const u64 k = __shfl_xor_sync(0xffffffffu, key, o); key = k > key ? k : key; }
    return key;
}

// x' = crms x in 8-bit offset binary, as bit planes: planes[k * NP + p] = the uint4 of plane p for columns [128 k, 128 k + 128)
// meta = {step, u1 . x}. xs = a copy of x; hn = ||x dinv|| with every operation rounded up. One block of 1024 threads.
extern "C" __global__ void dq(const float* __restrict__ x, const float* __restrict__ crms, const float* __restrict__ u1, const float* __restrict__ dinv,
                              u32* __restrict__ planes, float* __restrict__ meta, float* __restrict__ xs, float* __restrict__ hn) {
    __shared__ float sm[32], s1[32], s2[32], s3[32];
    __shared__ float step;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    float v[3], m = 0.f, a = 0.f, b = 0.f, e = 0.f;
    for (int i = 0; i < 3; ++i) {
        const int c = i * 1024 + t;
        const float xc = x[c];
        xs[c] = xc;
        v[i] = xc * crms[c];
        m = fmaxf(m, fabsf(v[i]));
        a += xc * u1[c];
        e += v[i] * v[i];
        const float q = __fmul_ru(fabsf(xc), dinv[c]);
        b = __fmaf_ru(q, q, b);
    }
    for (int o = 16; o > 0; o >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        a += __shfl_xor_sync(0xffffffffu, a, o);
        e += __shfl_xor_sync(0xffffffffu, e, o);
        b = __fadd_ru(b, __shfl_xor_sync(0xffffffffu, b, o));
    }
    if (lane == 0) { sm[warp] = m; s1[warp] = a; s2[warp] = b; s3[warp] = e; }
    __syncthreads();
    if (t == 0) {
        for (int i = 1; i < 32; ++i) { sm[0] = fmaxf(sm[0], sm[i]); s1[0] += s1[i]; s2[0] = __fadd_ru(s2[0], s2[i]); s3[0] += s3[i]; }
        step = fmaxf(sm[0], 1e-30f) / ((float)(1 << (NP - 1)) - 0.5f);
        meta[0] = step; meta[1] = s1[0]; meta[2] = sqrtf(s3[0] / 3072.f);        // meta[2]: rms of x'
        hn[0] = __fsqrt_ru(s2[0]);
    }
    __syncthreads();
    const float is = 1.f / step;
    for (int i = 0; i < 3; ++i) {
        const int w = (i * 1024 + t) >> 5;                  // word of 32 columns
        const int q = min(max((int)floorf(v[i] * is) + (1 << (NP - 1)), 0), (1 << NP) - 1);
        for (int p = 0; p < NP; ++p) {
            const u32 bits = __ballot_sync(0xffffffffu, (q >> p) & 1);
            if (lane == 0) planes[((w >> 2) * NP + p) * 4 + (w & 3)] = bits;
        }
    }
}

// ---- groups of similar rows (draft_rank_some)
// The score of a group: its centre c in 2 bits per weight, c . x ~ scale (2 s1 . x' + s0 . x'), and twice what its rows scatter around that
extern "C" __global__ void gc(const uint4* __restrict__ S, const float2* __restrict__ cc, const uint4* __restrict__ planes, const float* __restrict__ meta, float* __restrict__ q) {
    const int lane = threadIdx.x & 31, g = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int acc[2][NP];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int p = 0; p < NP; ++p) acc[j][p] = 0;
#pragma unroll 4
    for (int k = 0; k < 24; ++k) {
        uint4 s[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) s[j] = S[((size_t)(g * 2 + j) * 24 + k) * 32 + lane];
#pragma unroll
        for (int p = 0; p < NP; ++p) {
            const uint4 b = planes[k * NP + p];
#pragma unroll
            for (int j = 0; j < 2; ++j) acc[j][p] += __popc(s[j].x ^ b.x) + __popc(s[j].y ^ b.y) + __popc(s[j].z ^ b.z) + __popc(s[j].w ^ b.w);
        }
    }
    int t = 0;
#pragma unroll
    for (int p = 0; p < NP; ++p) t += (2 * acc[0][p] + acc[1][p]) << p;
    const float2 c = cc[g * 32 + lane];
    q[g * 32 + lane] = c.x * (meta[0] * (3.f * 1536.f * (float)((1 << NP) - 1) - (float)t)) + 2.f * c.y * meta[2];
}
// The k best of n <= 4096 groups, in no particular order: a histogram of the distance to the best score, then the groups of the bins before
// the one that holds the k-th and as many of that one as fit. One block of 1024 threads, four groups per thread
#define NB 512
__device__ __forceinline__ u32 before(u32 v, u32* wt, int lane, int warp) {      // exclusive sum over the threads; __syncthreads inside
    u32 r = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const u32 z = __shfl_up_sync(0xffffffffu, r, o); if (lane >= o) r += z; }
    if (lane == 31) wt[warp] = r;
    __syncthreads();
    r -= v;
    for (int i = 0; i < warp; ++i) r += wt[i];
    __syncthreads();
    return r;
}
extern "C" __global__ void gs(const float* __restrict__ q, int n, int k, u32* __restrict__ best) {
    __shared__ u32 h[NB], wt[32], at[2];                   // at: the bin of the k-th, the groups in the bins before it
    __shared__ float mw[32];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    float v[4], m = -1e30f;
#pragma unroll
    for (int i = 0; i < 4; ++i) { const int e = t + 1024 * i; v[i] = e < n ? q[e] : -1e30f; m = fmaxf(m, v[i]); }
    if (t < NB) h[t] = 0;
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) mw[warp] = m;
    __syncthreads();
    m = mw[0];
    for (int i = 1; i < 32; ++i) m = fmaxf(m, mw[i]);
    int b[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {                          // (NB: no such group; never counted, never taken)
        const float d = (m - v[i]) * 24.f;
        b[i] = t + 1024 * i >= n ? NB : d < (float)(NB - 1) ? (int)fmaxf(d, 0.f) : NB - 1;
        if (b[i] < NB) atomicAdd(&h[b[i]], 1u);
    }
    __syncthreads();
    const u32 own = t < NB ? h[t] : 0u, c = before(own, wt, lane, warp);
    if (t < NB && c < (u32)k && c + own >= (u32)k) { at[0] = (u32)t; at[1] = c; }
    __syncthreads();
#pragma unroll 1
    for (int last = 0; last < 2; ++last) {
        u32 f = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) f |= (u32)(last ? b[i] == (int)at[0] : b[i] < (int)at[0]) << i;
        u32 r = before(__popc(f), wt, lane, warp) + (last ? at[1] : 0u);
#pragma unroll
        for (int i = 0; i < 4; ++i) if (f >> i & 1u) { if (r < (u32)k) best[r] = (u32)(t + 1024 * i); ++r; }
    }
}

// draft: rows in groups of 32 (one warp), J groups per warp in parallel.
// Z_r = scale_r step (cols (2^NP - 1) / 2 - sum_p 2^p popc(S_r ^ X_p)) + corr_r (u1 . x)
// best: only the groups of 64 rows in this list, Z in its order (0: all rows)
extern "C" __global__ void dr(const uint4* __restrict__ S, const float2* __restrict__ rc, const uint4* __restrict__ planes, const float* __restrict__ meta,
                              float* __restrict__ Z, u64* __restrict__ part, const u32* __restrict__ best) {
    const int lane = threadIdx.x & 31, w = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int acc[J][NP];
    size_t g[J];
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int i = w * J + j;
        g[j] = best ? 2 * (size_t)best[i >> 1] + (size_t)(i & 1) : (size_t)i;
#pragma unroll
        for (int p = 0; p < NP; ++p) acc[j][p] = 0;
    }
#pragma unroll 4
    for (int k = 0; k < 24; ++k) {
        uint4 s[J];
#pragma unroll
        for (int j = 0; j < J; ++j) s[j] = S[(g[j] * 24 + k) * 32 + lane];
#pragma unroll
        for (int p = 0; p < NP; ++p) {
            const uint4 b = planes[k * NP + p];
#pragma unroll
            for (int j = 0; j < J; ++j) acc[j][p] += __popc(s[j].x ^ b.x) + __popc(s[j].y ^ b.y) + __popc(s[j].z ^ b.z) + __popc(s[j].w ^ b.w);
        }
    }
    const float st = meta[0], ux = meta[1];
    u64 key = 0;
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int r = (w * J + j) * 32 + lane;
        int t = 0;
#pragma unroll
        for (int p = 0; p < NP; ++p) t += acc[j][p] << p;
        const float2 c = rc[g[j] * 32 + lane];
        const float z = c.x * (st * (1536.f * (float)((1 << NP) - 1) - (float)t)) + c.y * ux;
        Z[r] = z;
        const u64 kk = ((u64)okey(z) << 32) | (u64)(~(u32)r);
        key = kk > key ? kk : key;
    }
    key = lanemax(key);
    if (lane == 0) part[w] = key;
}

// four states over plane H, thread blocks from b0. X4: [4][cols]; en[r]: the bound's number; hn: 4 state norms. U4: [4][rows],
// part4: [4][np]. Each weight's term goes through one chain of 32, five warp steps, two warp sums and the row's exceptions.
__device__ __forceinline__ void cert_block(int blk, const unsigned char* __restrict__ HP, const u32* __restrict__ XP, const u32* __restrict__ XE, const float* __restrict__ X4,
                              const float* __restrict__ en, const float* __restrict__ hn, float* __restrict__ U4, u64* __restrict__ part4, int rows, int np, int R, float kabs) {
    extern __shared__ float red[];     // [NV][R][3]
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float xr[NV][32];
#pragma unroll
    for (int v = 0; v < NV; ++v) {
        const float4* xp = (const float4*)(X4 + 3072 * v + 32 * tid);
#pragma unroll
        for (int i = 0; i < 8; ++i) { const float4 q = xp[i]; xr[v][4 * i] = q.x; xr[v][4 * i + 1] = q.y; xr[v][4 * i + 2] = q.z; xr[v][4 * i + 3] = q.w; }
    }
    const int r0 = blk * R, rn = min(R, rows - r0);
    for (int rl = 0; rl < rn; ++rl) {
        const unsigned char* h = HP + (size_t)(r0 + rl) * 3168;
        const uint4 a = *(const uint4*)(h + 32 * tid), b = *(const uint4*)(h + 32 * tid + 16);
        const u32 Eb = (u32)h[3072 + tid] << 23;
        const u32 hw[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        float s[NV];
#pragma unroll
        for (int v = 0; v < NV; ++v) s[v] = 0.f;
#pragma unroll
        for (int c = 0; c < 32; ++c) {
            const u32 hb = (hw[c >> 2] >> (8 * (c & 3))) & 0xFFu, d = hb & 15u;
            const u32 wb = (((hb & 0x80u) << 24) | ((hb & 0x70u) << 16) | 0x00080000u) + Eb - (d << 23);
            const float f = __uint_as_float(d == 15u ? 0u : wb);
#pragma unroll
            for (int v = 0; v < NV; ++v) s[v] = fmaf(f, xr[v][c], s[v]);
        }
        {   // butterfly: lanes 0..3 end with the warp sums of states 0..3 (6 shuffles instead of 20)
            const int l1 = lane & 1, l2 = (lane >> 1) & 1;
            float a0 = (l1 ? s[1] : s[0]) + __shfl_xor_sync(0xffffffffu, l1 ? s[0] : s[1], 1);
            float a1 = (l1 ? s[3] : s[2]) + __shfl_xor_sync(0xffffffffu, l1 ? s[2] : s[3], 1);
            float q = (l2 ? a1 : a0) + __shfl_xor_sync(0xffffffffu, l2 ? a0 : a1, 2);
            q += __shfl_xor_sync(0xffffffffu, q, 4);
            q += __shfl_xor_sync(0xffffffffu, q, 8);
            q += __shfl_xor_sync(0xffffffffu, q, 16);
            if (lane < 4) red[(lane * R + rl) * 3 + warp] = q;
        }
    }
    __syncthreads();
    __shared__ u64 kk[3];
    const float hv[4] = {hn[0], hn[1], hn[2], hn[3]};
    u32 e0 = 0, e1 = 0;
    float ev = 0.f;
    if (tid < rn) { ev = en[r0 + tid]; if (XP) { e0 = XP[r0 + tid]; e1 = XP[r0 + tid + 1]; } }
#pragma unroll
    for (int v = 0; v < NV; ++v) {
        u64 key = 0;
        if (tid < rn) {
            const int i = (v * R + tid) * 3;
            float t = (red[i] + red[i + 1]) + red[i + 2];
            for (u32 e = e0; e < e1; ++e) t = fmaf(__uint_as_float(XE[e] << 16), X4[3072 * v + (XE[e] >> 16)], t);
            float u = __fadd_ru(__fmaf_ru(ev, hv[v], t), kabs);
            if (!(fabsf(u) <= 3.0e38f)) u = __int_as_float(0x7f800000);
            U4[(size_t)v * rows + r0 + tid] = u;
            key = ((u64)okey(u) << 32) | (u64)(~(u32)(r0 + tid));
        }
        key = lanemax(key);
        if (lane == 0) kk[warp] = key;
        __syncthreads();
        if (tid == 0) { key = kk[0] > kk[1] ? kk[0] : kk[1]; part4[v * np + blk] = key > kk[2] ? key : kk[2]; }
        __syncthreads();
    }
}
extern "C" __global__ void h4(const unsigned char* __restrict__ HP, const u32* __restrict__ XP, const u32* __restrict__ XE, const float* __restrict__ X4,
                              const float* __restrict__ en, const float* __restrict__ hn, float* __restrict__ U4, u64* __restrict__ part4, int rows, int np, int R,
                              int b0, float kabs) {
    cert_block((int)blockIdx.x + b0, HP, XP, XE, X4, en, hn, U4, part4, rows, np, R, kabs);
}
// the pieces of cert_pieces_asked: one thread waits for the host's word, then h4 for the thread blocks of these pieces
extern "C" __global__ void h4w(const u64* word, u32 want, u32* what, u64 limit_ns, u32* late) {
    u64 a, b, v;
    u32 r = 0u;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(a));
    for (;;) {
        asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(word) : "memory");
        if ((u32)(v >> 32) == want) { r = (u32)v; break; }
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(b));
        if (b - a > limit_ns) { asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(late), "r"(1u) : "memory"); break; }
        __nanosleep(200);
    }
    *(volatile u32*)what = r;
}
extern "C" __global__ void h4a(const unsigned char* __restrict__ HP, const u32* __restrict__ XP, const u32* __restrict__ XE, const float* __restrict__ X4,
                               const float* __restrict__ en, const float* __restrict__ hn, float* __restrict__ U4, u64* __restrict__ part4, int rows, int np, int R,
                               int pieces, int most, const u32* __restrict__ what, float kabs) {
    const u32 w = *what;
    const int per = gridDim.x / most, j = blockIdx.x / per;
    if (j >= (int)(w >> 8)) return;
    const int i = (int)(w & 255u) + j, b0 = (int)((long long)np * i / pieces), b1 = (int)((long long)np * (i + 1) / pieces), blk = b0 + (int)(blockIdx.x % per);
    if (blk < b1) cert_block(blk, HP, XP, XE, X4, en, hn, U4, part4, rows, np, R, kabs);
}

// one chunk per thread block: tab = {address, offset in the block, count} in units of 16 bytes
struct Chunk { u64 ptr; u32 off, n; };
extern "C" __global__ void ck(const Chunk* __restrict__ tab, uint4* __restrict__ block, int restore) {
    const Chunk c = tab[blockIdx.x];
    uint4* p = (uint4*)c.ptr;
    uint4* q = block + c.off;
    if (restore) for (u32 i = threadIdx.x; i < c.n; i += blockDim.x) p[i] = q[i];
    else for (u32 i = threadIdx.x; i < c.n; i += blockDim.x) q[i] = p[i];
}
)KS";

Fn g_gc, g_gs, g_dq, g_dr, g_h4, g_h4w, g_h4a, g_ck;
void hd_init() {
    if (g_dq) return;
    Module* m = compile("headdraft", HD_SRC);
    g_dr = function(m, "dr");
    g_gc = function(m, "gc");
    g_gs = function(m, "gs");
    g_h4 = function(m, "h4");
    g_h4w = function(m, "h4w");
    g_h4a = function(m, "h4a");
    g_ck = function(m, "ck");
    g_dq = function(m, "dq");
}
f32 up(double v) { f32 f = (f32)v; while ((double)f < v) f = std::nextafter(f, INFINITY); return f; }
f32 bf16(u16 b) { const u32 v = (u32)b << 16; f32 f; memcpy(&f, &v, 4); return f; }

// ---- which rows are similar: halves again and again, each split into two equal parts by the distance to two centres (balanced 2-means).
// The rows are compared by kProj projections on random directions, scaled by the size of a hidden state's columns: distances survive
// that, and the card computes one projection of all rows in half a millisecond. The order only steers what a guess looks at.
const int kGroupRows = 64, kProj = 256, kSplitRounds = 8;
u64 mix64(u64 v) { v += 0x9E3779B97F4A7C15ull; v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ull; v = (v ^ (v >> 27)) * 0x94D049BB133111EBull; return v ^ (v >> 31); }

void split_rows(const f32* Y, u32* id, int n, u64 seed) {
    std::vector<f32> c[2], sum((size_t)kProj);
    const u64 r = mix64(seed);
    const int i0 = (int)(r % (u64)n), i1 = (int)((r % (u64)n + 1 + mix64(r) % (u64)(n - 1)) % (u64)n);
    c[0].assign(Y + (size_t)id[i0] * kProj, Y + ((size_t)id[i0] + 1) * kProj);
    c[1].assign(Y + (size_t)id[i1] * kProj, Y + ((size_t)id[i1] + 1) * kProj);
    std::vector<std::pair<f32, u32>> s((size_t)n);
    for (int round = 0; round < kSplitRounds; round++) {
        f32 dir[kProj];
        for (int p = 0; p < kProj; p++) dir[p] = c[1][(size_t)p] - c[0][(size_t)p];
        for (int i = 0; i < n; i++) {
            const f32* y = Y + (size_t)id[i] * kProj;
            f32 a[8] = {};
            for (int p = 0; p < kProj; p += 8) for (int l = 0; l < 8; l++) a[l] += y[p + l] * dir[p + l];
            s[(size_t)i] = {((a[0] + a[4]) + (a[1] + a[5])) + ((a[2] + a[6]) + (a[3] + a[7])), id[i]};
        }
        std::nth_element(s.begin(), s.begin() + n / 2, s.end());
        for (int i = 0; i < n; i++) id[i] = s[(size_t)i].second;
        for (int h = 0; h < 2; h++) {
            std::fill(sum.begin(), sum.end(), 0.0f);
            for (int i = h * (n / 2); i < (h + 1) * (n / 2); i++) { const f32* y = Y + (size_t)id[i] * kProj; for (int p = 0; p < kProj; p++) sum[(size_t)p] += y[p]; }
            for (int p = 0; p < kProj; p++) c[h][(size_t)p] = sum[(size_t)p] / (f32)(n / 2);
        }
    }
}
template <class Par> std::vector<u32> group_rows(const Head2Mat& m, const Par& par) {
    const int V = m.rows, D = m.cols, kAtOnce = 16;
    std::vector<f32> Y((size_t)V * kProj), z((size_t)V * kAtOnce), x((size_t)D);
    const dptr xd = alloc(4 * (size_t)D), zd = alloc(4 * (size_t)V);
    for (int p0 = 0; p0 < kProj; p0 += kAtOnce) {
        for (int k = 0; k < kAtOnce; k++) {
            for (int c = 0; c < D; c++) { const f32 s = (f32)std::exp2(kHeadRms[c] / 50.0); x[(size_t)c] = mix64((u64)(p0 + k) * (u64)D + (u64)c) & 1 ? s : -s; }
            upload(xd, x.data(), 4 * (size_t)D);
            head2_full(m, xd, zd);
            download(z.data() + (size_t)k * V, zd, 4 * (size_t)V);
        }
        par(V / kGroupRows, [&](int b) { for (int r = b * kGroupRows; r < (b + 1) * kGroupRows; r++) for (int k = 0; k < kAtOnce; k++) Y[(size_t)r * kProj + (size_t)(p0 + k)] = z[(size_t)k * V + (size_t)r]; });
    }
    release(xd);
    release(zd);
    std::vector<u32> id((size_t)V);
    for (int i = 0; i < V; i++) id[(size_t)i] = (u32)i;
    for (int n = V; n > kGroupRows; n /= 2) par(V / n, [&](int k) { split_rows(Y.data(), id.data() + (size_t)k * n, n, ((u64)n << 32) + (u64)k); });
    return id;
}

} // namespace

bool draft_upload(const HostMat& h, const Head2Mat& m, DraftMat& d, std::string* why, bool groups) {
    Timer t0;
    d = DraftMat();
    const int D = kHeadCalibCols, V = h.rows;
    if (!m.H || m.rows != V || m.cols != h.cols || h.kind != MatKind::BF16) { if (why) *why = "the two-pass head is not in use"; return false; }
    if (h.cols != D || m.hb != 3168 || V % 256) { if (why) *why = strf("matrix of %d x %d (needs a multiple of 256 rows, %d columns)", V, h.cols, D); return false; }
    const u16* W = (const u16*)h.w.data();
    const int nt = std::max(1, std::min(16, (int)std::thread::hardware_concurrency()));
    auto par = [&](int n, auto f) {
        std::vector<std::thread> t;
        for (int k = 0; k < nt; k++) t.emplace_back([=] { for (int i = (int)((i64)n * k / nt); i < (int)((i64)n * (k + 1) / nt); i++) f(i); });
        for (auto& x : t) x.join();
    };
    std::vector<double> cs((size_t)D, 0.0);
    for (int r = 0; r < V; r += 8) for (int c = 0; c < D; c++) { const double w = bf16(W[(size_t)r * D + c]); cs[(size_t)c] += w * w; }
    // D of the bound: sqrt(typical |x_c| / typical |w_c|); any positive values are valid. dinv = 1 / D rounded up
    std::vector<f32> crms((size_t)D), u1((size_t)D), dd((size_t)D), dinv((size_t)D), rms2((size_t)D);
    double lg = 0, un = 0;
    for (int c = 0; c < D; c++) {
        crms[(size_t)c] = (f32)std::max(1e-12, std::sqrt(cs[(size_t)c] / ((V + 7) / 8)));
        if (!std::isfinite(crms[(size_t)c])) { if (why) *why = "a non-finite weight"; return false; }
        const double rms = std::exp2(kHeadRms[c] / 50.0);
        dd[(size_t)c] = (f32)std::sqrt(rms / crms[(size_t)c]);
        lg += std::log((double)dd[(size_t)c]) / D;
        u1[(size_t)c] = (f32)(kHeadDir[c] / 80000.0);
        un += (double)u1[(size_t)c] * u1[(size_t)c];
    }
    for (int c = 0; c < D; c++) {
        dd[(size_t)c] = (f32)(dd[(size_t)c] / std::exp(lg));
        dinv[(size_t)c] = up((1.0 / (double)dd[(size_t)c]) * (1 + 1e-12));
        u1[(size_t)c] = (f32)(u1[(size_t)c] / std::sqrt(un));
    }
    const int G = V / kGroupRows;
    std::vector<u32> perm;
    std::vector<int> place((size_t)V);
    for (int r = 0; r < V; r++) place[(size_t)r] = r;
    if (groups && G >= 64 && G <= 4096 && !(G & (G - 1))) {
        perm = group_rows(m, par);
        for (int i = 0; i < V; i++) place[perm[(size_t)i]] = i;
    }
    std::vector<u32> S((size_t)V * 96, 0);
    std::vector<f32> rc((size_t)V * 2), en((size_t)V);
    // docs/CORRECTNESS.md: e_r = up(||D (w - w^)|| + g(39 + k) ||D w^|| + g(18 + k) ||D w||), and ||D w^|| <= ||D w|| + ||D (w - w^)||
    const double u = std::ldexp(1.0, -24);
    auto gam = [&](int n) { return n * u / (1.0 - n * u); };
    const double g1 = gam(39 + m.max_exc), g2 = gam(18 + m.max_exc);
    par(V, [&](int r) {
        const u16* w = W + (size_t)r * D;
        f32 v[kHeadCalibCols];
        double l1 = 0, wn = 0, eH = 0, eu = 0;
        for (int c = 0; c < D; c++) {
            v[c] = bf16(w[c]);
            l1 += std::fabs((double)v[c] / crms[(size_t)c]);
            const double q = (double)v[c] * dd[(size_t)c];
            wn += q * q;
            // plane H keeps the 3 high mantissa bits and reads 1000b below them; an exception is exact there: counting it as
            // a regular weight only adds to the bound
            const double e = ((double)v[c] - (double)bf16((u16)((w[c] & 0xFFF0u) | 8u))) * dd[(size_t)c];
            eH += e * e;
        }
        const double al = l1 / D;
        const int at = place[(size_t)r], g = at / 32, lane = at % 32;
        for (int c = 0; c < D; c++) {
            const bool pos = v[c] >= 0;
            eu += (v[c] - (pos ? al : -al) * crms[(size_t)c]) * u1[(size_t)c];
            if (pos) S[(((size_t)g * 24 + (size_t)c / 128) * 32 + (size_t)lane) * 4 + (size_t)(c % 128) / 32] |= 1u << (c & 31);
        }
        rc[(size_t)at * 2] = (f32)al;
        rc[(size_t)at * 2 + 1] = (f32)eu;
        const double a = std::sqrt(eH), b = std::sqrt(wn);
        en[(size_t)r] = up((a * (1 + g1) + (g1 + g2) * b) * (1 + 1e-9));       // 1e-9: the roundings of this computation
    });
    d.rows = V;
    d.S = upload_new(S); d.rc = upload_new(rc); d.en = upload_new(en);
    d.crms = upload_new(crms); d.u1 = upload_new(u1); d.dinv = upload_new(dinv);
    d.planes = alloc(24 * 8 * 16); d.meta = alloc(64);
    d.bytes = S.size() * 4 + rc.size() * 4 + en.size() * 4 + 3 * (size_t)D * 4 + 24 * 8 * 16 + 64;
    if (!perm.empty()) {
        // the centres, less the mean of all rows (the same for every group): two sign planes, values (2 q + 1) scale for q = -2 .. 1
        std::vector<f32> cen((size_t)G * D), cc((size_t)G * 2), mean((size_t)D, 0.0f);
        std::vector<u32> cs2((size_t)G * 192, 0);
        par(G, [&](int g) {
            f32* c = &cen[(size_t)g * D];
            for (int i = 0; i < kGroupRows; i++) { const u16* w = W + (size_t)perm[(size_t)(g * kGroupRows + i)] * D; for (int k = 0; k < D; k++) c[k] += bf16(w[k]) / kGroupRows; }
            double q = 0;
            for (int i = 0; i < kGroupRows; i++) {
                const u16* w = W + (size_t)perm[(size_t)(g * kGroupRows + i)] * D;
                for (int k = 0; k < D; k++) { const double e = (bf16(w[k]) - c[k]) / crms[(size_t)k]; q += e * e; }
            }
            cc[(size_t)g * 2 + 1] = (f32)std::sqrt(q / kGroupRows);
        });
        for (int g = 0; g < G; g++) for (int k = 0; k < D; k++) mean[(size_t)k] += cen[(size_t)g * D + k] / (f32)G;
        par(G, [&](int g) {
            const f32* c = &cen[(size_t)g * D];
            double s = 0, a = 0, b = 0;
            for (int k = 0; k < D; k++) { const double y = (c[k] - mean[(size_t)k]) / crms[(size_t)k]; s += y * y; }
            s = std::max(1e-30, 0.996 * std::sqrt(s / D));          // (the step of four levels that fits a normal distribution best)
            for (int k = 0; k < D; k++) {
                const double y = (c[k] - mean[(size_t)k]) / crms[(size_t)k];
                const int q = std::max(-2, std::min(1, (int)std::floor(y / s))), v = 2 * q + 1, lane = g % 32;
                a += y * v;
                b += v * v;
                for (int j = 0; j < 2; j++)
                    if (j ? q & 1 : q >= 0) cs2[(((size_t)(2 * (g / 32) + j) * 24 + (size_t)k / 128) * 32 + (size_t)lane) * 4 + (size_t)(k % 128) / 32] |= 1u << (k & 31);
            }
            cc[(size_t)g * 2] = (f32)(a / b);
        });
        d.groups = G;
        d.perm = upload_new(perm); d.cs = upload_new(cs2); d.cc = upload_new(cc);
        d.cq = alloc(4 * (size_t)G); d.best = alloc(4 * (size_t)G);
        d.bytes += perm.size() * 4 + cs2.size() * 4 + cc.size() * 4 + 8 * (size_t)G;
    }
    d.sec = t0.sec();
    return true;
}

void draft_release(DraftMat& d) {
    for (dptr p : {d.S, d.rc, d.en, d.crms, d.u1, d.dinv, d.planes, d.meta, d.perm, d.cs, d.cc, d.cq, d.best}) if (p) release(p);
    d = DraftMat();
}

void draft_prepare(const DraftMat& d, dptr x, dptr xs, dptr hn) {
    hd_init();
    dptr a = d.crms, b = d.u1, c = d.dinv, p = d.planes, q = d.meta;
    launch1(g_dq, 1, 1024, x, a, b, c, p, q, xs, hn);
}

void draft_rank(const DraftMat& d, dptr Z, dptr part) {
    hd_init();
    dptr S = d.S, rc = d.rc, p = d.planes, q = d.meta, best = 0;
    launch1(g_dr, (u32)(d.rows / 256), 64, S, rc, p, q, Z, part, best);
}

void draft_rank_some(const DraftMat& d, int k, dptr Z, dptr part) {
    if (!d.groups || k < 4 || k % 4 || k > d.groups) die("draft_rank_some: %d of %d groups", k, d.groups);
    hd_init();
    dptr S = d.S, rc = d.rc, p = d.planes, q = d.meta, cs = d.cs, cc = d.cc, cq = d.cq, best = d.best;
    int n = d.groups;
    launch1(g_gc, (u32)std::max(1, n / 128), 128, cs, cc, p, q, cq);
    launch1(g_gs, 1, 1024, cq, n, k, best);
    launch1(g_dr, (u32)(k / 4), 64, S, rc, p, q, Z, part, best);
}

void cert_piece(const Head2Mat& m, const DraftMat& d, dptr X4, dptr hn4, dptr U4, dptr part4, int i, int n) {
    hd_init();
    if (n < 1 || i < 0 || i >= n) die("cert_piece: piece %d of %d", i, n);
    int rows = m.rows, np = cert_parts(rows), R = kCertBlockRows;
    int b0 = (int)((i64)np * i / n);
    const int b1 = (int)((i64)np * (i + 1) / n);
    if (b1 <= b0) return;
    dptr H = m.H, XP = m.n_exc ? m.tab : 0, XE = m.ent, en = d.en;
    float kabs = m.kabs;
    void* a[] = {&H, &XP, &XE, &X4, &en, &hn4, &U4, &part4, &rows, &np, &R, &b0, &kabs};
    launch(g_h4, (u32)(b1 - b0), 1, 1, 96, 1, 1, 4u * 4 * (u32)R * 3, a);
}

void cert_pieces_asked(const Head2Mat& m, const DraftMat& d, dptr X4, dptr hn4, dptr U4, dptr part4, int n, int most, dptr word, u32 want, dptr what, dptr late) {
    hd_init();
    if (n < 1 || n > 255 || most < 1 || !word || !what || !late) die("cert_pieces_asked: %d of %d pieces, or a null pointer", most, n);
    int rows = m.rows, np = cert_parts(rows), R = kCertBlockRows;
    dptr H = m.H, XP = m.n_exc ? m.tab : 0, XE = m.ent, en = d.en;
    float kabs = m.kabs;
    unsigned long long limit_ns = 10000000ull;
    launch1(g_h4w, 1u, 1u, word, want, what, limit_ns, late);
    void* a[] = {&H, &XP, &XE, &X4, &en, &hn4, &U4, &part4, &rows, &np, &R, &n, &most, &what, &kabs};
    launch(g_h4a, (u32)((np / n + 1) * most), 1, 1, 96, 1, 1, 4u * 4 * (u32)R * 3, a);
}

StateCopy state_copy_create(const std::vector<std::pair<dptr, size_t>>& bufs) {
    struct Chunk { u64 ptr; u32 off, n; };
    std::vector<Chunk> t;
    StateCopy s;
    for (auto& b : bufs) {
        if ((b.first | b.second) & 15) die("state_copy: a buffer of %zu bytes is not in units of 16 bytes", b.second);
        for (size_t o = 0; o < b.second; o += 65536)
            t.push_back({b.first + o, (u32)((s.bytes + o) / 16), (u32)(std::min<size_t>(65536, b.second - o) / 16)});
        s.bytes += b.second;
    }
    s.chunks = (int)t.size();
    if (s.chunks) s.tab = upload_new(t);
    return s;
}
void state_copy_release(StateCopy& s) { if (s.tab) release(s.tab); s = StateCopy(); }
void state_copy_run(const StateCopy& s, dptr block, bool restore) {
    if (!s.chunks) return;
    hd_init();
    dptr tab = s.tab;
    int r = restore;
    launch1(g_ck, (u32)s.chunks, 256, tab, block, r);
}

} // namespace nc::gpu
