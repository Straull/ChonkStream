// head2.cpp — see head2.h. The exact arithmetic (h2_pdot + the warp tree + the warp sum + the exceptions) is the p12
// kernel's (linear.cpp MVP_SRC, B = 1): same decoded fp32 weights, same 4 FMA chains (column c -> chain c & 3, in
// increasing column order), same shuffle tree, same sum over the warps starting from 0.f, exceptions added after it
// with fmaf in increasing column order. A row's result does not depend on how many rows a thread block handles, so
// the full pass, the exact logit of r* and the re-scoring of the selected rows all give the bits of gpu::mv.
#include "head2.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace nc::gpu {
namespace {

const char* H2_SRC = R"KS(
typedef unsigned int u32;
typedef unsigned long long u64;
#define WS(t) for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);

// exact weight of column (byte k of H word hw, nibble j of L word nw): the p12 decode of b = (h & 0xF0) | l, delta h & 15
__device__ __forceinline__ float h2_w(u32 hw, u32 nw, int k, int j, u32 Eb) {
    const u32 h = (hw >> (8 * k)) & 0xFFu, l = (nw >> (4 * j)) & 15u, d = h & 15u;
    const u32 bits = (((h & 0x80u) << 24) | (((h & 0x70u) | l) << 16)) + Eb - (d << 23);
    return __uint_as_float(d == 15u ? 0u : bits);
}
// one thread's 32-column partial dot product, exact weights (p12 kernel order)
__device__ __forceinline__ float h2_pdot(const uint4 a, const uint4 b, const uint4 n, u32 E, const float* xr) {
    const u32 Eb = E << 23;
    const u32 hw[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    const u32 nv[4] = {n.x, n.y, n.z, n.w};
    float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
#pragma unroll
    for (int c = 0; c < 32; c += 4) {
        const float f0 = h2_w(hw[c >> 2], nv[c >> 3], 0, c & 7, Eb), f1 = h2_w(hw[c >> 2], nv[c >> 3], 1, (c + 1) & 7, Eb),
                    f2 = h2_w(hw[c >> 2], nv[c >> 3], 2, (c + 2) & 7, Eb), f3 = h2_w(hw[c >> 2], nv[c >> 3], 3, (c + 3) & 7, Eb);
        p0 = fmaf(f0, xr[c], p0);
        p1 = fmaf(f1, xr[c + 1], p1);
        p2 = fmaf(f2, xr[c + 2], p2);
        p3 = fmaf(f3, xr[c + 3], p3);
    }
    return (p0 + p1) + (p2 + p3);
}
// one thread's coarse partial: v = sum w^ x (4 chains, same order), l = sum eta |x| (one chain)
__device__ __forceinline__ void h2_cdot(const uint4 a, const uint4 b, u32 E, const float* xr, float& v, float& l) {
    const u32 Eb = E << 23;
    const u32 hw[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    float p[4] = {0.f, 0.f, 0.f, 0.f};
    float q = 0.f;
#pragma unroll
    for (int c = 0; c < 32; ++c) {
        const u32 h = (hw[c >> 2] >> (8 * (c & 3))) & 0xFFu, d = h & 15u;
        const u32 ed = Eb - (d << 23);                                         // exponent field e = E - d, in place
        const u32 wb = (((h & 0x80u) << 24) | ((h & 0x70u) << 16) | 0x00080000u) + ed;
        const float f = __uint_as_float(d == 15u ? 0u : wb);
        const float eta = __uint_as_float(d == 15u ? 0u : ed - (4u << 23));    // 2^(e - 131), e >= 5 (head2_upload)
        p[c & 3] = fmaf(f, xr[c], p[c & 3]);
        q = fmaf(eta, fabsf(xr[c]), q);
    }
    v = (p[0] + p[1]) + (p[2] + p[3]);
    l = q;
}
__device__ __forceinline__ void h2_loadx(const float* __restrict__ x, int tid, bool active, float* xr) {
    if (active) {
        const float4* xp = (const float4*)(x + 32 * (size_t)tid);
        for (int i = 0; i < 8; ++i) { float4 v = xp[i]; xr[4 * i] = v.x; xr[4 * i + 1] = v.y; xr[4 * i + 2] = v.z; xr[4 * i + 3] = v.w; }
    } else {
        for (int i = 0; i < 32; ++i) xr[i] = 0.f;
    }
}
__device__ __forceinline__ u32 okey(float f) { const u32 b = __float_as_uint(f); return (b & 0x80000000u) ? ~b : (b | 0x80000000u); }
__device__ __forceinline__ float ukey(u32 k) { return __uint_as_float((k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k); }

// The exact logit of one row, for the whole thread block (blockDim = 32 * nw >= nb); valid in thread 0. red: nw floats.
__device__ float h2_exact(const unsigned char* __restrict__ HP, const unsigned char* __restrict__ LP, const u32* __restrict__ XP,
                          const u32* __restrict__ XE, const float* __restrict__ x, const float* xr, float* red, size_t row, int nb, int hb, int lb) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    const size_t cols = (size_t)nb * 32;
    float v = 0.f;
    if (tid < nb) {
        const unsigned char* h = HP + row * (size_t)hb;
        const uint4 a = *(const uint4*)(h + 32 * (size_t)tid), b = *(const uint4*)(h + 32 * (size_t)tid + 16);
        const uint4 n = *(const uint4*)(LP + row * (size_t)lb + 16 * (size_t)tid);
        v = h2_pdot(a, b, n, h[cols + tid], xr);
    }
    WS(v);
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float t = 0.f;
    if (tid == 0) {
        for (int k = 0; k < nw; ++k) t += red[k];
        if (XP) {
            for (u32 e = XP[row], e1 = XP[row + 1]; e < e1; ++e) {
                const u32 en = XE[e];
                t = fmaf(__uint_as_float(en << 16), x[en >> 16], t);
            }
        }
    }
    __syncthreads();
    return t;
}

// full pass: R rows per thread block (the p12 kernel, B = 1)
extern "C" __global__ void h2f(const unsigned char* __restrict__ HP, const unsigned char* __restrict__ LP, const u32* __restrict__ XP,
                               const u32* __restrict__ XE, const float* __restrict__ x, float* __restrict__ y, int rows, int nb, int hb, int lb, int R) {
    extern __shared__ float red[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    const size_t cols = (size_t)nb * 32;
    const bool active = tid < nb;
    float xr[32];
    h2_loadx(x, tid, active, xr);
    const int r0 = blockIdx.x * R;
    const int rn = min(R, rows - r0);
    u32 e0 = 0, e1 = 0;
    if (XP && tid < rn) { e0 = XP[r0 + tid]; e1 = XP[r0 + tid + 1]; }
    for (int rl = 0; rl < rn; ++rl) {
        float v = 0.f;
        if (active) {
            const size_t row = (size_t)(r0 + rl);
            const unsigned char* h = HP + row * (size_t)hb;
            const uint4 a = *(const uint4*)(h + 32 * (size_t)tid), b = *(const uint4*)(h + 32 * (size_t)tid + 16);
            const uint4 n = *(const uint4*)(LP + row * (size_t)lb + 16 * (size_t)tid);
            v = h2_pdot(a, b, n, h[cols + tid], xr);
        }
        WS(v);
        if (lane == 0) red[rl * nw + warp] = v;
    }
    __syncthreads();
    if (tid < rn) {
        float t = 0.f;
        for (int k = 0; k < nw; ++k) t += red[tid * nw + k];
        for (u32 e = e0; e < e1; ++e) {
            const u32 en = XE[e];
            t = fmaf(__uint_as_float(en << 16), x[en >> 16], t);
        }
        y[r0 + tid] = t;
    }
}

// coarse pass over plane H: U[r] (upper bound of the exact logit), part[block] = max key (U, lowest row);
// ab != 0 (tests): a[r] at ab[r], B[r] at ab[rows + r]
extern "C" __global__ void h2c(const unsigned char* __restrict__ HP, const u32* __restrict__ XP, const u32* __restrict__ XE,
                               const float* __restrict__ x, float* __restrict__ U, u64* __restrict__ part, float* __restrict__ ab,
                               int rows, int nb, int hb, int R, float k1, float k2, float kabs, float bmax) {
    extern __shared__ float red[];      // [2][R][nw]
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    const size_t cols = (size_t)nb * 32;
    const bool active = tid < nb;
    float xr[32];
    h2_loadx(x, tid, active, xr);
    const int r0 = blockIdx.x * R;
    const int rn = min(R, rows - r0);
    u32 e0 = 0, e1 = 0;
    if (XP && tid < rn) { e0 = XP[r0 + tid]; e1 = XP[r0 + tid + 1]; }
    for (int rl = 0; rl < rn; ++rl) {
        float v = 0.f, l = 0.f;
        if (active) {
            const unsigned char* h = HP + (size_t)(r0 + rl) * (size_t)hb;
            const uint4 a = *(const uint4*)(h + 32 * (size_t)tid), b = *(const uint4*)(h + 32 * (size_t)tid + 16);
            h2_cdot(a, b, h[cols + tid], xr, v, l);
        }
        WS(v);
        WS(l);
        if (lane == 0) { red[rl * nw + warp] = v; red[(R + rl) * nw + warp] = l; }
    }
    __syncthreads();
    u64 key = 0;
    if (tid < rn) {
        float t = 0.f, L = 0.f, X = 0.f;
        for (int k = 0; k < nw; ++k) { t += red[tid * nw + k]; L += red[(R + tid) * nw + k]; }
        for (u32 e = e0; e < e1; ++e) {
            const u32 en = XE[e];
            const float w = __uint_as_float(en << 16), xv = x[en >> 16];
            t = fmaf(w, xv, t);
            X = fmaf(fabsf(w), fabsf(xv), X);
        }
        const float Bv = __fmaf_ru(L, k1, __fmaf_ru(X, k2, kabs));
        float u = __fadd_ru(t, Bv);
        if (!(Bv <= bmax) || !(fabsf(u) <= 3.0e38f)) u = __int_as_float(0x7f800000);     // not certifiable: +inf (flag)
        U[r0 + tid] = u;
        if (ab) { ab[r0 + tid] = t; ab[(size_t)rows + r0 + tid] = Bv; }
        key = ((u64)okey(u) << 32) | (u64)(~(u32)(r0 + tid));
    }
    if (warp == 0) {         // R <= 32: every row's thread is in warp 0
        for (int o = 16; o > 0; o >>= 1) { const u64 k = __shfl_xor_sync(0xffffffffu, key, o); key = k > key ? k : key; }
        if (lane == 0) part[blockIdx.x] = key;
    }
}

__device__ u64 blockmax64(u64 key, u64* sh) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    for (int o = 16; o > 0; o >>= 1) { const u64 k = __shfl_xor_sync(0xffffffffu, key, o); key = k > key ? k : key; }
    if (lane == 0) sh[warp] = key;
    __syncthreads();
    if (threadIdx.x == 0) { u64 m = 0; for (int i = 0; i < nw; ++i) m = sh[i] > m ? sh[i] : m; sh[32] = m; }
    __syncthreads();
    const u64 r = sh[32];
    __syncthreads();
    return r;
}

// partial maxima: block b reduces part[b * per, (b + 1) * per) into part2[b]
extern "C" __global__ void h2r(const u64* __restrict__ part, int n, int per, u64* __restrict__ part2) {
    __shared__ u64 sh[33];
    u64 key = 0;
    const int a = blockIdx.x * per, b = min(n, a + per);
    for (int i = a + threadIdx.x; i < b; i += blockDim.x) key = part[i] > key ? part[i] : key;
    key = blockmax64(key, sh);
    if (threadIdx.x == 0) part2[blockIdx.x] = key;
}

struct Scal { double thr; u32 count, flag; };

// one thread block: r* = the row of the largest key, its exact logit e*, the threshold; resets the count
extern "C" __global__ void h2t(const unsigned char* __restrict__ HP, const unsigned char* __restrict__ LP, const u32* __restrict__ XP,
                               const u32* __restrict__ XE, const float* __restrict__ x, const u64* __restrict__ part2, int n2,
                               int nb, int hb, int lb, float delta, Scal* __restrict__ sc) {
    __shared__ u64 sh[33];
    __shared__ float red[32];
    u64 key = 0;
    for (int i = threadIdx.x; i < n2; i += blockDim.x) key = part2[i] > key ? part2[i] : key;
    key = blockmax64(key, sh);
    const float um = ukey((u32)(key >> 32));
    const u32 rs = ~(u32)key;
    if (!(fabsf(um) <= 3.0e38f)) {
        if (threadIdx.x == 0) { sc->flag = 1u; sc->count = 0u; sc->thr = 0.0; }
        return;
    }
    float xr[32];
    h2_loadx(x, threadIdx.x, threadIdx.x < nb, xr);
    const float es = h2_exact(HP, LP, XP, XE, x, xr, red, (size_t)rs, nb, hb, lb);
    if (threadIdx.x == 0) {
        const double e = (double)es, d = (double)delta;
        sc->thr = e + d - 2e-4 * (1.0 + fabs(e) + fabs(d));
        sc->count = 0u;
        sc->flag = 0u;
    }
}

// threshold for an uncertified ranking (head2_tail with window > 0): the largest key minus the window
extern "C" __global__ void h2w(const u64* __restrict__ part2, int n2, float window, Scal* __restrict__ sc) {
    __shared__ u64 sh[33];
    u64 key = 0;
    for (int i = threadIdx.x; i < n2; i += blockDim.x) key = part2[i] > key ? part2[i] : key;
    key = blockmax64(key, sh);
    if (threadIdx.x == 0) {
        const float um = ukey((u32)(key >> 32));
        sc->flag = fabsf(um) <= 3.0e38f ? 0u : 1u;
        sc->count = 0u;
        sc->thr = (double)um - (double)window;
    }
}

// selection: every row with U >= thr appends its index to the pair list (order of the atomics)
extern "C" __global__ void h2s(const float* __restrict__ U, int rows, Scal* __restrict__ sc, u32* __restrict__ pairs, int cap) {
    if (sc->flag) return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x & 31;
    const bool sel = i < rows && (double)U[i] >= sc->thr;
    const u32 m = __ballot_sync(0xffffffffu, sel);
    if (!m) return;
    u32 base = 0;
    if (lane == __ffs(m) - 1) base = atomicAdd(&sc->count, (u32)__popc(m));
    base = __shfl_sync(0xffffffffu, base, __ffs(m) - 1);
    if (sel) {
        const u32 idx = base + (u32)__popc(m & ((1u << lane) - 1u));
        if (idx < (u32)cap) pairs[2 * (size_t)idx] = (u32)i;
    }
}

// exact re-scoring of the selected rows (persistent blocks); nothing when the selection is void or over capacity
extern "C" __global__ void h2g(const unsigned char* __restrict__ HP, const unsigned char* __restrict__ LP, const u32* __restrict__ XP,
                               const u32* __restrict__ XE, const float* __restrict__ x, int nb, int hb, int lb, const Scal* __restrict__ sc,
                               u32* __restrict__ pairs, int cap) {
    __shared__ float red[32];
    const u32 cnt = sc->count;
    const int n = sc->flag || cnt > (u32)cap ? 0 : (int)cnt;
    if ((int)blockIdx.x >= n) return;
    float xr[32];
    h2_loadx(x, threadIdx.x, threadIdx.x < nb, xr);
    for (int j = blockIdx.x; j < n; j += gridDim.x) {
        const u32 row = pairs[2 * (size_t)j];
        const float t = h2_exact(HP, LP, XP, XE, x, xr, red, (size_t)row, nb, hb, lb);
        if (threadIdx.x == 0) pairs[2 * (size_t)j + 1] = __float_as_uint(t);
    }
}

// the candidates: gpu::logits_cand's rule (small.cpp CAND_SRC, same expressions) applied to the re-scored rows, whose
// maximum is the row's maximum. One thread block. out: {count, bits of M, status, selected}, then the first min(count,
// cap) pairs in the order of the atomics (the host sorts them). status: 0 = valid, 1 = void (flag), 2 = over capacity.
extern "C" __global__ void h2k(const Scal* __restrict__ sc, const u32* __restrict__ pairs, int cap2, float delta, u32* __restrict__ out, int cap) {
    __shared__ float red[32];
    __shared__ float sR;
    __shared__ u32 run;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    const u32 sel = sc->count, flag = sc->flag;
    if (flag || sel > (u32)cap2) {
        if (tid == 0) { out[0] = 0u; out[1] = 0u; out[2] = flag ? 1u : 2u; out[3] = sel; }
        return;
    }
    float m = __int_as_float(0xff800000);
    for (u32 i = tid; i < sel; i += blockDim.x) m = fmaxf(m, __uint_as_float(pairs[2 * (size_t)i + 1]));
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) red[warp] = m;
    __syncthreads();
    if (tid == 0) {
        float M = red[0];
        for (int w = 1; w < nw; ++w) M = fmaxf(M, red[w]);
        sR = (M + delta) - 1e-4f * (1.0f + fabsf(M) + fabsf(delta));
        run = 0u;
        out[1] = __float_as_uint(M);
    }
    __syncthreads();
    const float R = sR;
    for (u32 i = tid; i < sel; i += blockDim.x) {
        const float v = __uint_as_float(pairs[2 * (size_t)i + 1]);
        if (v >= R) {
            const u32 k = atomicAdd(&run, 1u);
            if (k < (u32)cap) { out[4 + 2 * (size_t)k] = pairs[2 * (size_t)i]; out[5 + 2 * (size_t)k] = __float_as_uint(v); }
        }
    }
    __syncthreads();
    if (tid == 0) { out[0] = run; out[2] = 0u; out[3] = sel; }
}
)KS";

Fn g_h2f, g_h2c, g_h2r, g_h2t, g_h2s, g_h2g, g_h2k, g_h2w;
void h2_init() {
    if (g_h2f) return;
    Module* m = compile("head2", H2_SRC);
    g_h2f = function(m, "h2f");
    g_h2c = function(m, "h2c");
    g_h2r = function(m, "h2r");
    g_h2t = function(m, "h2t");
    g_h2s = function(m, "h2s");
    g_h2g = function(m, "h2g");
    g_h2k = function(m, "h2k");
    g_h2w = function(m, "h2w");
}
const int kRedBlocks = 64;     // partial-maximum blocks of h2r
const int kGatherBlocks = 1024; // persistent blocks of the re-scoring
int coarse_rows() {            // rows per thread block of the coarse pass (NC_HEAD2_R for measurements; 1..32)
    static int r = [] {
        const char* e = getenv("NC_HEAD2_R");
        const int v = e ? atoi(e) : 4;
        return v >= 1 && v <= 32 ? v : 4;
    }();
    return r;
}
int threads_for(int cols) { return (cols / 32 + 31) / 32 * 32; }
size_t part_count(int rows) { return (size_t)((rows + coarse_rows() - 1) / coarse_rows()); }
float round_up_f(double v) {
    float f = (float)v;
    if ((double)f < v) f = std::nextafter(f, INFINITY);
    return f;
}
void check_x(const Head2Mat& m, dptr x, const char* who) {
    if (!m.H || !m.rows) die("%s: no head2 matrix", who);
    if (!x || (x & 15)) die("%s: x = 0x%llx is null or not 16-byte aligned", who, x);
}

} // namespace

void head2_constants(int cols, int max_exc, float* k1, float* k2, float* kabs, float* bmax) {
    const int nw = threads_for(cols) / 32;
    const double u = std::ldexp(1.0, -24);
    auto gam = [&](int n) { return n * u / (1.0 - n * u); };
    const int Da = 8 + 2 + 5 + nw + max_exc;     // roundings a term of the exact / coarse logit goes through
    const int DL = 32 + 5 + nw;                  // ... of the eta |x| sum (one chain of 32 per thread)
    const double slack = 1.0 + std::ldexp(1.0, -20);
    *k1 = round_up_f((1.0 + 64.0 * gam(Da)) / (1.0 - gam(DL)) * slack);
    *k2 = round_up_f(2.0 * gam(Da) / (1.0 - gam(std::max(max_exc, 1))) * slack);
    *kabs = std::ldexp(1.0f, -100);
    *bmax = std::ldexp(1.0f, 100);
}

bool head2_upload(const HostMat& h, Head2Mat& m, std::string* why) {
    Timer t_all;
    m = Head2Mat();
    auto no = [&](const std::string& s) { if (why) *why = s; return false; };
    if (h.kind != MatKind::BF16) return no("not a BF16 matrix");
    if (h.rows < 1 || h.cols < 32 || h.cols % 32 || h.cols / 32 > 1024 || h.w.size() != (size_t)h.rows * h.cols * 2) return no("shape");
    const int rows = h.rows, cols = h.cols;
    const size_t rb = p12_row_bytes(cols);
    const size_t hb = ((size_t)cols + (size_t)cols / 32 + 15) & ~(size_t)15, lb = (size_t)cols / 2;
    const size_t hbytes = ((size_t)rows * hb + 255) & ~(size_t)255;
    const double max_exc_total = linear_tune.p12_max_exc * (double)rows * (double)cols;
    const int chunk = std::max(1, std::min(rows, (int)(((size_t)48 << 20) / rb)));
    std::vector<u8> d, hp((size_t)chunk * hb), lp((size_t)chunk * lb);
    std::vector<u32> rowptr((size_t)rows + 1, 0), ent;
    const dptr dw = alloc(hbytes + (size_t)rows * lb + 64);
    const dptr dl = dw + hbytes;
    std::string bad;
    int max_exc = 0;
    for (int r0 = 0; r0 < rows && bad.empty(); r0 += chunk) {
        const int n = std::min(chunk, rows - r0);
        p12_pack_chunk(h, r0, n, d, rowptr, ent);        // packed and verified against the BF16 source
        if ((double)ent.size() > max_exc_total) { bad = "too many exceptions for 12-bit packing"; break; }
        // the split and its checks, rows [a, b) of the chunk per thread (the rows are independent; the first refusal in
        // row order is the one reported)
        const int nt = std::min(n, std::max(1, std::min(16, (int)std::thread::hardware_concurrency())));
        std::vector<std::string> tbad((size_t)nt);
        std::vector<int> tmax((size_t)nt, 0);
        auto split = [&](int ti, int a, int b) {
            std::string& tb = tbad[(size_t)ti];
            for (int i = a; i < b && tb.empty(); i++) {
                const u8* pr = d.data() + (size_t)i * rb;
                u8* H = hp.data() + (size_t)i * hb;
                u8* L = lp.data() + (size_t)i * lb;
                memset(H, 0, hb);
                for (int c = 0; c < cols; c++) {
                    const u8 b8 = pr[c];
                    const u8 dn = (u8)((pr[cols + c / 2] >> ((c & 1) * 4)) & 15);
                    H[c] = (u8)((b8 & 0xF0) | dn);
                    if (c & 1) L[c / 2] = (u8)(L[c / 2] | ((b8 & 0x0F) << 4));
                    else L[c / 2] = (u8)(b8 & 0x0F);
                    if (dn != 15) {
                        const int E = pr[cols + cols / 2 + c / 32];
                        if (E - dn < 5) { tb = strf("row %d col %d: exponent field %d below 5 (bound not certifiable)", r0 + i, c, E - dn); break; }
                    }
                }
                if (!tb.empty()) break;
                memcpy(H + cols, pr + cols + cols / 2, (size_t)cols / 32);
                // independent check: the planes give back the packed bytes
                for (int c = 0; c < cols; c++) {
                    const u8 b2 = (u8)((H[c] & 0xF0) | ((L[c / 2] >> ((c & 1) * 4)) & 15));
                    const u8 d2 = (u8)(H[c] & 15);
                    if (b2 != pr[c] || d2 != ((pr[cols + c / 2] >> ((c & 1) * 4)) & 15)) die("head2_upload: internal error: row %d col %d does not split back", r0 + i, c);
                }
                if (memcmp(H + cols, pr + cols + cols / 2, (size_t)cols / 32)) die("head2_upload: internal error: exponents of row %d", r0 + i);
                const u32 ne = rowptr[(size_t)r0 + i + 1] - rowptr[(size_t)r0 + i];
                tmax[(size_t)ti] = std::max(tmax[(size_t)ti], (int)ne);
                for (u32 e = rowptr[(size_t)r0 + i]; e < rowptr[(size_t)r0 + i + 1]; e++)
                    if (((ent[e] >> 7) & 0xFF) == 0xFF) { tb = strf("row %d: a non-finite weight (bound not certifiable)", r0 + i); break; }
            }
        };
        {
            std::vector<std::thread> th;
            for (int t = 1; t < nt; t++) th.emplace_back(split, t, (int)((long long)n * t / nt), (int)((long long)n * (t + 1) / nt));
            split(0, 0, (int)((long long)n / nt));
            for (auto& t : th) t.join();
        }
        for (int t = 0; t < nt; t++) {
            max_exc = std::max(max_exc, tmax[(size_t)t]);
            if (bad.empty() && !tbad[(size_t)t].empty()) bad = tbad[(size_t)t];
        }
        if (!bad.empty()) break;
        upload(dw + (size_t)r0 * hb, hp.data(), (size_t)n * hb);
        upload(dl + (size_t)r0 * lb, lp.data(), (size_t)n * lb);
    }
    if (!bad.empty()) { release(dw); return no(bad); }
    if (ent.size() >= ((size_t)1 << 32)) die("head2_upload: %zu exceptions", ent.size());
    const size_t tbytes = 4 * ((size_t)rows + 1 + ent.size());
    const dptr tab = alloc(tbytes + 64);
    upload(tab, rowptr.data(), 4 * ((size_t)rows + 1));
    if (!ent.empty()) upload(tab + 4 * ((size_t)rows + 1), ent.data(), 4 * ent.size());
    m.rows = rows; m.cols = cols; m.hb = hb; m.lb = lb; m.H = dw; m.L = dl; m.tab = tab; m.ent = tab + 4 * ((size_t)rows + 1);
    m.n_exc = ent.size(); m.max_exc = max_exc;
    head2_constants(cols, max_exc, &m.k1, &m.k2, &m.kabs, &m.bmax);
    m.bytes = hbytes + (size_t)rows * lb + 64 + tbytes + 64;
    m.upload_s = t_all.sec();
    return true;
}

void head2_release(Head2Mat& m) {
    if (m.H) release(m.H);
    if (m.tab) release(m.tab);
    m = Head2Mat();
}

size_t head2_scratch_bytes(int rows, int cap2) { return 64 + 8 * (size_t)kRedBlocks + 8 * part_count(rows) + 8 * (size_t)std::max(cap2, 1) + 64; }

void head2_full(const Head2Mat& m, dptr x, dptr y) {
    check_x(m, x, "head2_full");
    if (!y) die("head2_full: null output");
    h2_init();
    const u32 T = (u32)threads_for(m.cols);
    int R = mv_geom_p12(m.rows, m.cols, 1).R;        // the p12 kernel's rows per block (results do not depend on it)
    R = std::max(1, std::min(R, (int)T));
    dptr H = m.H, L = m.L, XP = m.n_exc ? m.tab : 0, XE = m.ent;
    int rows = m.rows, nb = m.cols / 32, hb = (int)m.hb, lb = (int)m.lb;
    void* args[] = {&H, &L, &XP, &XE, &x, &y, &rows, &nb, &hb, &lb, &R};
    launch(g_h2f, (u32)((rows + R - 1) / R), 1, 1, T, 1, 1, 4u * (u32)R * (T / 32), args);
}

static void coarse(const Head2Mat& m, dptr x, dptr U, dptr part, dptr ab) {
    const u32 T = (u32)threads_for(m.cols);
    int R = coarse_rows();
    dptr H = m.H, XP = m.n_exc ? m.tab : 0, XE = m.ent;
    int rows = m.rows, nb = m.cols / 32, hb = (int)m.hb;
    float k1 = m.k1, k2 = m.k2, kabs = m.kabs, bmax = m.bmax;
    void* args[] = {&H, &XP, &XE, &x, &U, &part, &ab, &rows, &nb, &hb, &R, &k1, &k2, &kabs, &bmax};
    launch(g_h2c, (u32)part_count(rows), 1, 1, T, 1, 1, 8u * (u32)R * (T / 32), args);
}

void head2_coarse_debug(const Head2Mat& m, dptr x, dptr ab) {
    check_x(m, x, "head2_coarse_debug");
    h2_init();
    const dptr scr = alloc(4 * (size_t)m.rows + 8 * part_count(m.rows) + 64);
    coarse(m, x, scr, scr + 4 * (size_t)m.rows, ab);
    sync();
    release(scr);
}

void head2_coarse_piece(const Head2Mat& m, dptr x, dptr U, dptr part, int i, int n) {
    check_x(m, x, "head2_coarse_piece");
    if (n < 1 || i < 0 || i >= n) die("head2_coarse_piece: piece %d of %d", i, n);
    h2_init();
    const size_t R = (size_t)coarse_rows(), nb = part_count(m.rows);
    const size_t b0 = nb * (size_t)i / (size_t)n, b1 = nb * (size_t)(i + 1) / (size_t)n, r0 = b0 * R, r1 = std::min((size_t)m.rows, b1 * R);
    if (r1 <= r0) return;
    Head2Mat p = m;                         // a view of the rows [r0, r1): the exception offsets are absolute
    p.rows = (int)(r1 - r0);
    p.H = m.H + r0 * m.hb;
    p.tab = m.tab + 4 * (dptr)r0;
    coarse(p, x, U + 4 * (dptr)r0, part + 8 * (dptr)b0, 0);
}

void head2_select(const Head2Mat& m, dptr x, f32 delta, dptr U, dptr scratch, int cap2, dptr out, int cap) {
    check_x(m, x, "head2_select");
    if (!U || !scratch || !out) die("head2_select: null pointer");
    if (cap < 1 || cap2 < 1) die("head2_select: cap = %d, cap2 = %d", cap, cap2);
    if (!(delta <= 0.0f) || !std::isfinite(delta)) die("head2_select: delta = %g must be finite and <= 0", (double)delta);
    h2_init();
    const dptr part = scratch + 64 + 8 * (dptr)kRedBlocks;
    coarse(m, x, U, part, 0);
    head2_tail(m, x, delta, 0.0f, U, part, (int)part_count(m.rows), scratch, cap2, out, cap);
}

void head2_tail(const Head2Mat& m, dptr x, f32 delta, f32 window, dptr U, dptr part, int np, dptr scratch, int cap2, dptr out, int cap) {
    h2_init();
    dptr sc = scratch, part2 = scratch + 64, list = part2 + 8 * (dptr)kRedBlocks + 8 * (dptr)part_count(m.rows);
    int per = (np + kRedBlocks - 1) / kRedBlocks;
    launch1(g_h2r, (u32)kRedBlocks, 256, part, np, per, part2);
    dptr H = m.H, L = m.L, XP = m.n_exc ? m.tab : 0, XE = m.ent;
    int nb = m.cols / 32, hb = (int)m.hb, lb = (int)m.lb, n2 = kRedBlocks, rows = m.rows;
    const u32 T = (u32)threads_for(m.cols);
    if (window > 0.0f) launch1(g_h2w, 1, 64, part2, n2, window, sc);
    else {
        void* args[] = {&H, &L, &XP, &XE, &x, &part2, &n2, &nb, &hb, &lb, &delta, &sc};
        launch(g_h2t, 1, 1, 1, T, 1, 1, 0, args);
    }
    launch1(g_h2s, (u32)((rows + 255) / 256), 256, U, rows, sc, list, cap2);
    {
        void* args[] = {&H, &L, &XP, &XE, &x, &nb, &hb, &lb, &sc, &list, &cap2};
        launch(g_h2g, (u32)std::min(cap2, kGatherBlocks), 1, 1, T, 1, 1, 0, args);
    }
    launch1(g_h2k, 1, 1024, sc, list, cap2, delta, out, cap);
}

} // namespace nc::gpu
