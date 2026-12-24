// attn.cpp — MQA softmax attention with the DSA indexer on the GPU (docs/spec/04 §2, §3, §5, §6).
//
// Dense regime (every context of the call <= idx_topk), fp32 caches, 2 launches:
//   attn_part  grid (nblk + 1) x B. Block (c, i) with c < nblk handles rows j in [c*J, c*J+J) of the context of batch
//              row i: logits (q_h . K_j)/sqrt(hd) for all heads (one warp per row, lanes own the dims d = lane mod 32,
//              q in shared memory), the block-local softmax pieces m_h = max_j logit, w_hj = exp(logit - m_h),
//              s_h = sum_j w_hj, and acc_h[d] = sum_j w_hj V_j[d] (one thread per d). It writes (m, s, acc) to a scratch
//              buffer. Rows >= pos0 (the rows being appended by this very call) are read from qkv, not from the cache.
//              The extra block (nblk, i) appends row i: K, V copy and IK = LayerNorm_k(ikw[0:idx_dim]).
//   attn_comb  grid heads x B: M = max_c m_c ; o_h = sum_c exp(m_c - M) acc_c / sum_c exp(m_c - M) s_c.
//              (exactly the softmax over the whole context, evaluated block-wise)
// Sparse regime (some context > idx_topk): attn_append ; attn_score (indexer scores of every candidate) ; selection
//   (exact top-k, ties -> lower index, output ascending; rows whose context is <= idx_topk get the identity list) ;
//   attn_part through the index list ; attn_comb. Two selections, same result:
//     * default (context >= big_select_from = 1): every block of the grid that scored the candidates takes part.
//       attn_score also builds a histogram of the top 11 key bits; attn_sel_hist refines it twice (11 + 10 bits, each
//       block re-derives the bucket of the idx_topk-th key from the previous histogram); attn_sel_count counts, per
//       block, the keys above and equal to the threshold key; attn_sel_write turns the per-block counts into output
//       offsets (8 launches in total). No sort, no pass over the scores by a single block: each of the four selection
//       kernels costs one launch overhead (~6 us) at any context length.
//     * context < big_select_from: attn_select, ONE block per batch row, MSB-first radix select (4 x 8 bits) on the
//       float bits (5 launches in total). 28 us at 2,049 candidates, 700 us at 262,144: kept for cross-checks only.
//   The scan of the indexer keys (attn_score) is the only part that grows with the context. fp32 keys: one warp per
//   key, 4 coalesced loads (memory-bound: 134 MB at 262,144 tokens). FP8 keys of Nano's shape: 8 lanes per key, 4 keys
//   per warp iteration, codes decoded through a 256-entry table, the next iteration's words loaded ahead (SCAN8).
//
// FP8 cache mode (AttOpts::fp8, spec 04 §3.4 / §5): the caches hold E4M3 codes and power-of-two scales,
//     KV row  [ K codes HD4 | V codes HD4 | K scale bytes NG | V scale bytes NG | pad to 4 ]   NG = ceil(hd/128)
//     IK row  [ indexer key codes ID4 | scale byte | 3 pad ]                                    X4 = X rounded up to 4
// a scale byte is the biased exponent field of the fp32 power-of-two scale (0 = scale 0, an all-zero group).
// attn_append quantises (one more launch in the dense regime: 3), every reader decodes on the fly to exactly the fp32
// value code * scale, so the attention, the scores and a token attending to itself all see the dequantised values.
//
// Progressive reservation (AttOpts::grow): each cache array is one reserved device address range, backed chunk by
// chunk through gpu::vmm_commit as the context grows; the kernels see ordinary contiguous arrays.
//
// All sizes are compile-time defines of the NVRTC module (cached per shape); nothing is specialised to Nano.
#include "attn.h"
#include "vram.h"
#include <algorithm>
#include <climits>
#include <map>

namespace nc::gpu {

// ---------------------------------------------------------------------------------------------- kernel sources
static const char* COMMON_SRC = R"CUDA(
__device__ __forceinline__ float wsum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float wmax(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// Sum over all threads of the block (every thread must call it). red: shared scratch of blockDim.x/32 floats.
__device__ __forceinline__ float bsum(float v, float* red) {
    v = wsum(v);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = 0.0f;
    for (int w = 0; w < (int)(blockDim.x >> 5); w++) s += red[w];
    __syncthreads();
    return s;
}
// True LayerNorm of one row by the whole block: mean, biased variance of the centred values, eps inside the sqrt.
__device__ __forceinline__ void ln_row(const float* x, const float* w, const float* b, float* y, int n, float eps, float* red) {
    const int t = threadIdx.x, T = blockDim.x;
    float s = 0.0f;
    for (int i = t; i < n; i += T) s += x[i];
    const float mean = bsum(s, red) / (float)n;
    float q = 0.0f;
    for (int i = t; i < n; i += T) { const float d = x[i] - mean; q += d * d; }
    const float var = bsum(q, red) / (float)n;
    const float r = 1.0f / sqrtf(var + eps);
    for (int i = t; i < n; i += T) y[i] = (x[i] - mean) * r * w[i] + b[i];
}
)CUDA";

static const char* LN_SRC = R"CUDA(
extern "C" __global__ void layernorm(const float* x, const float* w, const float* b, float* y, int n, float eps) {
    __shared__ float red[32];
    const size_t off = (size_t)blockIdx.x * n;
    ln_row(x + off, w, b, y + off, n, eps, red);
}
)CUDA";

static const char* ATT_SRC = R"CUDA(
typedef unsigned char u8;
#define QSTR  (NH * HD + 2 * HD)             /* row width of qkv */
#define IKSTR (ID + IH)                      /* row width of ikw */
#define PSTR  (2 * NH + NH * HD)             /* one partial record: m[NH] | s[NH] | acc[NH][HD] */
#define NWARP (AT / 32)
#define NB    2048                           /* histogram bins of the large-context selection: key digits 11 | 11 | 10 bits */
#if (NB % AT) != 0
#error "AT must divide NB"
#endif

#if FP8
#define NG    ((HD + 127) / 128)             /* scale groups of a K (or V) row: 128 values each, the last may be shorter */
#define HD4   ((HD + 3) / 4 * 4)
#define ID4   ((ID + 3) / 4 * 4)
#define KVSTR (2 * HD4 + (2 * NG + 3) / 4 * 4)   /* KV cache row in bytes */
#define IK8STR (ID4 + 4)                     /* indexer cache row in bytes */
#define DPL   (4 * ((HD4 / 4 + 31) / 32))    /* values of a K row per lane: the 4 codes of each u32 word it loads */
#define IDPL  (4 * ((ID4 / 4 + 31) / 32))
#define KDIM(lane, e) (4 * ((lane) + 32 * ((e) >> 2)) + ((e) & 3))   /* dim of the e-th value of a lane */
typedef u8 cache_t;
/* Fast scan of the indexer keys: when a key is a whole number of 32-byte runs and the queries fit in registers,
   8 lanes share one key and a warp scores 4 keys per iteration (3 shuffle levels per head instead of 5). */
#if (ID % 32) == 0 && IH * ID <= 512
#define SCAN8 1
#define IDW   (ID / 32)                      /* u32 words of a key per lane */
#else
#define SCAN8 0
#endif
#else
#define SCAN8 0
#define DPL   ((HD + 31) / 32)               /* dims of a K row per lane */
#define IDPL  ((ID + 31) / 32)               /* dims of an indexer key per lane */
#define KDIM(lane, e) ((lane) + 32 * (e))
typedef float cache_t;
#endif

// ---- small block-wide helpers (every thread of the block must call them)
__device__ __forceinline__ float bmax(float v, float* red) {
    v = wmax(v);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = red[0];
    for (int w = 1; w < NWARP; w++) s = fmaxf(s, red[w]);
    __syncthreads();
    return s;
}
__device__ __forceinline__ int bsumi(int v, int* red) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    int s = 0;
    for (int w = 0; w < NWARP; w++) s += red[w];
    __syncthreads();
    return s;
}
// Exclusive prefix sum of v over the threads of the block in thread order (rev: in reverse thread order, i.e. the sum
// over the threads ABOVE this one). s0, s1: shared scratch of AT ints each. log2(AT) doubling steps.
__device__ __forceinline__ int bscan(int v, int* s0, int* s1, bool rev) {
    const int t = rev ? AT - 1 - (int)threadIdx.x : (int)threadIdx.x;
    s0[t] = v;
    __syncthreads();
    int* a = s0;
    int* b = s1;
    for (int off = 1; off < AT; off <<= 1) {
        b[t] = a[t] + (t >= off ? a[t - off] : 0);
        __syncthreads();
        int* x = a; a = b; b = x;
    }
    const int incl = a[t];
    __syncthreads();
    return incl - v;
}

// ---- FP8 number formats (spec 04 §3.4, §5)
// E4M3 byte (low 8 bits of b) -> float. Normal codes: bits = sign | (E+120)<<23 | m<<20. For E == 0 the same formula
// gives (1+m/8)*2^-7 and the true value m*2^-9 equals 2*f - 2^-6 exactly.
__device__ __forceinline__ float dec8(unsigned b) {
    float f = __uint_as_float(((b & 0x7Fu) << 20) + 0x3C000000u);
    f = (b & 0x78u) ? f : fmaf(f, 2.0f, -0.015625f);
    return __uint_as_float(__float_as_uint(f) | ((b & 0x80u) << 24));
}
// float with |y| <= 448 -> E4M3 byte, round to nearest, ties to the even code. Below 2^-6 the grid is m * 2^-9
// (rint(8) = code 8 is the first normal); above, the code is the exponent / top-3-mantissa field of the float, rounded
// on the 20 dropped mantissa bits with the carry propagating into the exponent by plain integer addition.
__device__ __forceinline__ unsigned enc8(float y) {
    const unsigned u = __float_as_uint(y), ab = u & 0x7FFFFFFFu;
    unsigned code;
    if (ab < 0x3C800000u) code = (unsigned)rintf(__uint_as_float(ab) * 512.0f);
    else {
        const unsigned t = ab >> 20, rem = ab & 0xFFFFFu;
        code = t - 960u + ((rem > 0x80000u || (rem == 0x80000u && (t & 1u))) ? 1u : 0u);
    }
    return code | ((u >> 24) & 0x80u);
}
// Scale of a group from its absolute maximum: amax / 448 rounded UP to a power of two ((bits + 0x7FFFFF) & 0x7F800000,
// exact powers unchanged), returned as its biased exponent field (0 = scale 0).
__device__ __forceinline__ unsigned scale_byte(float amax) {
    const float s = amax / 448.0f;
    return ((__float_as_uint(s) + 0x007FFFFFu) & 0x7F800000u) >> 23;
}
__device__ __forceinline__ float scale_of(unsigned sb) { return __uint_as_float(sb << 23); }                 // 2^(sb-127), 0 for 0
__device__ __forceinline__ float scale_inv(unsigned sb) { return sb ? __uint_as_float((254u - sb) << 23) : 0.0f; }
__device__ __forceinline__ unsigned fq8(float x, float inv) { return enc8(fminf(fmaxf(x * inv, -448.0f), 448.0f)); }

// Quantises src[0..n) as ONE group: codes to dst[0..n), the scale byte to *sdst. Whole block.
__device__ __forceinline__ void q_group(const float* __restrict__ src, u8* __restrict__ dst, u8* __restrict__ sdst, int n, float* red) {
    const int t = threadIdx.x;
    float m = 0.0f;
    for (int x = t; x < n; x += AT) m = fmaxf(m, fabsf(src[x]));
    m = bmax(m, red);
    const unsigned sb = scale_byte(m);
    const float inv = scale_inv(sb);
    for (int x = t; x < n; x += AT) dst[x] = (u8)fq8(src[x], inv);
    if (t == 0) *sdst = (u8)sb;
}
__device__ __forceinline__ float ln_val(float x, float mean, float r, float w, float b) { return (x - mean) * r * w + b; }

__device__ __forceinline__ void append_row(const float* __restrict__ qkv, const float* __restrict__ ikw,
                                           cache_t* __restrict__ K, cache_t* __restrict__ V, cache_t* __restrict__ IK,
                                           const float* __restrict__ knw, const float* __restrict__ knb,
                                           int pos0, int i, float eps, float* red) {
    const int t = threadIdx.x;
    const float* src = qkv + (size_t)i * QSTR + NH * HD;
    const size_t row = (size_t)pos0 + i;
#if FP8
    u8* kv = K + row * KVSTR;                            // V is the same array
    for (int g = 0; g < NG; g++) {
        const int n = (HD - 128 * g < 128) ? HD - 128 * g : 128;
        q_group(src + 128 * g, kv + 128 * g, kv + 2 * HD4 + g, n, red);
        q_group(src + HD + 128 * g, kv + HD4 + 128 * g, kv + 2 * HD4 + NG + g, n, red);
    }
    for (int d = HD + t; d < HD4; d += AT) { kv[d] = 0; kv[HD4 + d] = 0; }
    for (int x = 2 * HD4 + 2 * NG + t; x < KVSTR; x += AT) kv[x] = 0;
    // indexer key: LayerNorm (as ln_row), then one group for the whole key
    const float* x = ikw + (size_t)i * IKSTR;
    u8* ik = IK + row * IK8STR;
    float s = 0.0f;
    for (int e = t; e < ID; e += AT) s += x[e];
    const float mean = bsum(s, red) / (float)ID;
    float q = 0.0f;
    for (int e = t; e < ID; e += AT) { const float d = x[e] - mean; q += d * d; }
    const float var = bsum(q, red) / (float)ID;
    const float r = 1.0f / sqrtf(var + eps);
    float m = 0.0f;
    for (int e = t; e < ID; e += AT) m = fmaxf(m, fabsf(ln_val(x[e], mean, r, knw[e], knb[e])));
    m = bmax(m, red);
    const unsigned sb = scale_byte(m);
    const float inv = scale_inv(sb);
    for (int e = t; e < ID; e += AT) ik[e] = (u8)fq8(ln_val(x[e], mean, r, knw[e], knb[e]), inv);
    for (int e = ID + t; e < ID4; e += AT) ik[e] = 0;
    if (t < 4) ik[ID4 + t] = t == 0 ? (u8)sb : (u8)0;
#else
    for (int d = t; d < HD; d += AT) {
        K[row * HD + d] = src[d];
        V[row * HD + d] = src[HD + d];
    }
    ln_row(ikw + (size_t)i * IKSTR, knw, knb, IK + row * ID, ID, eps, red);
#endif
}

// Block i appends row i. hist != 0: it also clears the three selection histograms of batch row i.
extern "C" __global__ void attn_append(const float* __restrict__ qkv, const float* __restrict__ ikw,
                                       cache_t* __restrict__ K, cache_t* __restrict__ V, cache_t* __restrict__ IK,
                                       const float* __restrict__ knw, const float* __restrict__ knb,
                                       unsigned* __restrict__ hist, int pos0, float eps) {
    __shared__ float red[NWARP];
    if (hist) for (int x = threadIdx.x; x < 3 * NB; x += AT) hist[(size_t)blockIdx.x * 3 * NB + x] = 0u;
    append_row(qkv, ikw, K, V, IK, knw, knb, pos0, blockIdx.x, eps, red);
}

// Block (c, i): c < nblk -> partial attention of batch row i over the rows [c*J, c*J+J) of its context (through the
// index list `sel` if given). c == nblk -> append row i to the caches (fp32 caches only).
// A context row r is read from the cache if r < pos_cache, else from qkv row (r - pos_cache) (fp32 caches only: FP8
// rows always come from the cache, which attn_append has filled before).
extern "C" __global__ void attn_part(const float* __restrict__ qkv, const float* __restrict__ ikw,
                                     cache_t* __restrict__ K, cache_t* __restrict__ V, cache_t* __restrict__ IK,
                                     const float* __restrict__ knw, const float* __restrict__ knb,
                                     const int* __restrict__ sel, float* __restrict__ part,
                                     int pos0, int pos_cache, int J, int nblk, float eps)
{
    const int i = blockIdx.y, c = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    __shared__ float sRed[NWARP];
#if FP8
    if (c >= nblk) return;
#else
    if (c >= nblk) { append_row(qkv, ikw, K, V, IK, knw, knb, pos0, i, eps, sRed); return; }
#endif
    const int L = pos0 + i + 1;                          // context length of this row (itself included)
    const int n = sel ? (L < TOPK ? L : TOPK) : L;       // attended rows
    const int j0 = c * J;
    if (j0 >= n) return;                                 // attn_comb only reads ceil(n/J) records
    const int cnt = (n - j0 < J) ? n - j0 : J;
    __shared__ float sLg[NH * JMAX];                     // logits, then softmax weights, [h][jj]
    __shared__ int sRow[JMAX];                           // context row of slot jj
    const float* qrow = qkv + (size_t)i * QSTR;
#if QSH
    __shared__ float sQ[NH * HD];
    for (int x = t; x < NH * HD; x += AT) sQ[x] = qrow[x];
#define QV(h, d) sQ[(h) * HD + (d)]
#else
#define QV(h, d) qrow[(h) * HD + (d)]
#endif
    for (int jj = t; jj < cnt; jj += AT) sRow[jj] = sel ? sel[(size_t)i * TOPK + j0 + jj] : j0 + jj;
    __syncthreads();

    // ---- logits: one warp per context row, lane owns the dims KDIM(lane, e)
    const float scale = 1.0f / sqrtf((float)HD);
    for (int jj = warp; jj < cnt; jj += NWARP) {
        const int r = sRow[jj];
        float kv[DPL];
#if FP8
        const u8* rp = K + (size_t)r * KVSTR;            // one coalesced u32 load per lane and 128 values, + the scale byte
        for (int w = 0; w < DPL / 4; w++) {
            const int x = lane + 32 * w;
            unsigned cw = 0u;
            float sc = 0.0f;
            if (4 * x < HD4) { cw = *(const unsigned*)(rp + 4 * x); sc = scale_of(rp[2 * HD4 + w]); }
            for (int b = 0; b < 4; b++) kv[4 * w + b] = dec8(cw >> (8 * b)) * sc;
        }
#else
        const float* kr = r < pos_cache ? K + (size_t)r * HD : qkv + (size_t)(r - pos_cache) * QSTR + NH * HD;
        for (int e = 0; e < DPL; e++) { const int d = lane + 32 * e; kv[e] = d < HD ? kr[d] : 0.0f; }
#endif
        for (int h = 0; h < NH; h++) {
            float s = 0.0f;
            for (int e = 0; e < DPL; e++) { const int d = KDIM(lane, e); if (d < HD) s += kv[e] * QV(h, d); }
            s = wsum(s);
            if (lane == 0) sLg[h * JMAX + jj] = s * scale;
        }
    }
    __syncthreads();

    // ---- block-local softmax pieces: one warp per head
    float* P = part + ((size_t)i * NBLKMAX + c) * PSTR;
    for (int h = warp; h < NH; h += NWARP) {
        float m = -3.0e38f;
        for (int jj = lane; jj < cnt; jj += 32) m = fmaxf(m, sLg[h * JMAX + jj]);
        m = wmax(m);
        float s = 0.0f;
        for (int jj = lane; jj < cnt; jj += 32) {
            const float w = expf(sLg[h * JMAX + jj] - m);
            sLg[h * JMAX + jj] = w;
            s += w;
        }
        s = wsum(s);
        if (lane == 0) { P[h] = m; P[NH + h] = s; }
    }
    __syncthreads();

    // ---- acc_h[d] = sum_jj w[h][jj] * V[row jj][d] : one thread per d
    for (int d = t; d < HD; d += AT) {
        float acc[NH];
        for (int h = 0; h < NH; h++) acc[h] = 0.0f;
        for (int jj = 0; jj < cnt; jj++) {
            const int r = sRow[jj];
#if FP8
            const u8* rp = K + (size_t)r * KVSTR;
            const float v = dec8(rp[HD4 + d]) * scale_of(rp[2 * HD4 + NG + (d >> 7)]);
#else
            const float* vr = r < pos_cache ? V + (size_t)r * HD : qkv + (size_t)(r - pos_cache) * QSTR + NH * HD + HD;
            const float v = vr[d];
#endif
            for (int h = 0; h < NH; h++) acc[h] += sLg[h * JMAX + jj] * v;
        }
        for (int h = 0; h < NH; h++) P[2 * NH + h * HD + d] = acc[h];
    }
}

#if WIDE
// attn_part with 1024 threads and all loads of the block in flight at once: warp jj reads the K and V codes of context row jj together
// and leaves the V codes in shared memory; the heads of the last phase are split over the four groups of 256 threads. The sums and their
// order are attn_part's.
#define VH ((NH + 3) / 4)
extern "C" __global__ void __launch_bounds__(1024) attn_part_wide(const float* __restrict__ qkv, cache_t* __restrict__ K, const int* __restrict__ sel, float* __restrict__ part,
                                          int pos0, int J)
{
    const int i = blockIdx.y, c = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int L = pos0 + i + 1;
    const int n = sel ? (L < TOPK ? L : TOPK) : L;
    const int j0 = c * J;
    if (j0 >= n) return;
    const int cnt = (n - j0 < J) ? n - j0 : J;
    __shared__ float sLg[NH * JMAX];                     // logits, then softmax weights, [h][jj]
    __shared__ float sQ[NH * HD];
    __shared__ unsigned sV[JMAX][HD4 / 4];               // V codes
    __shared__ float sS[JMAX][NG];                       // V scales
    const float* qrow = qkv + (size_t)i * QSTR;
    unsigned kw[DPL / 4];
    float ks[DPL / 4];
#pragma unroll
    for (int w = 0; w < DPL / 4; w++) { kw[w] = 0u; ks[w] = 0.0f; }
    if (warp < cnt) {
        const int r = sel ? sel[(size_t)i * TOPK + j0 + warp] : j0 + warp;
        const u8* rp = K + (size_t)r * KVSTR;
#pragma unroll
        for (int w = 0; w < DPL / 4; w++) {
            const int x = lane + 32 * w;
            if (4 * x < HD4) { kw[w] = *(const unsigned*)(rp + 4 * x); ks[w] = scale_of(rp[2 * HD4 + w]); sV[warp][x] = *(const unsigned*)(rp + HD4 + 4 * x); }
        }
        if (lane < NG) sS[warp][lane] = scale_of(rp[2 * HD4 + NG + lane]);
    }
#pragma unroll
    for (int x = t; x < NH * HD; x += 1024) sQ[x] = qrow[x];
    __syncthreads();

    // ---- logits: one warp per context row, all heads
    if (warp < cnt) {
        const float scale = 1.0f / sqrtf((float)HD);
        float kv[DPL];
        for (int w = 0; w < DPL / 4; w++) for (int b = 0; b < 4; b++) kv[4 * w + b] = dec8(kw[w] >> (8 * b)) * ks[w];
        float s[NH];
#pragma unroll
        for (int h = 0; h < NH; h++) {
            s[h] = 0.0f;
#pragma unroll
            for (int e = 0; e < DPL; e++) { const int d = KDIM(lane, e); if (d < HD) s[h] += kv[e] * sQ[h * HD + d]; }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
#pragma unroll
            for (int h = 0; h < NH; h++) s[h] += __shfl_xor_sync(0xffffffffu, s[h], o);
        if (lane == 0)
#pragma unroll
            for (int h = 0; h < NH; h++) sLg[h * JMAX + warp] = s[h] * scale;
    }
    __syncthreads();

    // ---- block-local softmax pieces: one warp per head
    float* P = part + ((size_t)i * NBLKMAX + c) * PSTR;
    for (int h = warp; h < NH; h += 32) {
        float m = -3.0e38f;
        for (int jj = lane; jj < cnt; jj += 32) m = fmaxf(m, sLg[h * JMAX + jj]);
        m = wmax(m);
        float s = 0.0f;
        for (int jj = lane; jj < cnt; jj += 32) {
            const float w = expf(sLg[h * JMAX + jj] - m);
            sLg[h * JMAX + jj] = w;
            s += w;
        }
        s = wsum(s);
        if (lane == 0) { P[h] = m; P[NH + h] = s; }
    }
    __syncthreads();

    // ---- acc_h[d] = sum_jj w[h][jj] * V[row jj][d]
    const int d = t & 255, h0 = (t >> 8) * VH;
    if (d < HD) {
        float acc[VH];
#pragma unroll
        for (int h = 0; h < VH; h++) acc[h] = 0.0f;
        for (int jj = 0; jj < cnt; jj++) {
            const float v = dec8(sV[jj][d >> 2] >> (8 * (d & 3))) * sS[jj][d >> 7];
#pragma unroll
            for (int h = 0; h < VH; h++) if (h0 + h < NH) acc[h] += sLg[(h0 + h) * JMAX + jj] * v;
        }
#pragma unroll
        for (int h = 0; h < VH; h++) if (h0 + h < NH) P[2 * NH + (h0 + h) * HD + d] = acc[h];
    }
}
#endif

// Block (h, i): combine the ceil(n/J) partial records of head h of batch row i into the softmax-weighted sum.
extern "C" __global__ void attn_comb(const float* __restrict__ part, float* __restrict__ o, int pos0, int J, int use_topk)
{
    const int h = blockIdx.x, i = blockIdx.y, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int L = pos0 + i + 1;
    const int n = use_topk ? (L < TOPK ? L : TOPK) : L;
    const int nb = (n + J - 1) / J;
    const float* P0 = part + (size_t)i * NBLKMAX * PSTR;
    __shared__ float sF[NBLKMAX];
    __shared__ float sRedA[NWARP], sRedB[NWARP];
    float m = -3.0e38f;
    for (int b = t; b < nb; b += AT) m = fmaxf(m, P0[(size_t)b * PSTR + h]);
    m = wmax(m);
    if (lane == 0) sRedA[warp] = m;
    __syncthreads();
    float M = -3.0e38f;
    for (int w = 0; w < NWARP; w++) M = fmaxf(M, sRedA[w]);
    float den = 0.0f;
    for (int b = t; b < nb; b += AT) {
        const float f = expf(P0[(size_t)b * PSTR + h] - M);
        sF[b] = f;
        den += f * P0[(size_t)b * PSTR + NH + h];
    }
    den = wsum(den);
    if (lane == 0) sRedB[warp] = den;
    __syncthreads();
    den = 0.0f;
    for (int w = 0; w < NWARP; w++) den += sRedB[w];
    const float inv = 1.0f / den;
    for (int d = t; d < HD; d += AT) {
        float acc = 0.0f;
        for (int b = 0; b < nb; b++) acc += sF[b] * P0[(size_t)b * PSTR + 2 * NH + h * HD + d];
        o[(size_t)i * NH * HD + h * HD + d] = acc * inv;
    }
}

// order-preserving map float bits -> unsigned (larger float = larger key); -0 is mapped like +0 and a NaN (either
// sign) like -inf: a NaN score ranks last, ties with -inf resolved toward the lower position, exactly as ref/ncref.py
// does (key = where(isnan(score), -inf, score)). Without this a positive NaN - what 0 * inf gives on the GPU - would be
// the HIGHEST key and the position would always be selected.
__device__ __forceinline__ unsigned fkey(unsigned u) {
    if ((u << 1) == 0u) u = 0u;
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) u = 0xFF800000u;
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Indexer scores of batch row i (only if its context exceeds TOPK) for the candidates [c*SJ, c*SJ+SJ) < L:
//   score[j] = sum_g (w_g / sqrt(ID*IH)) * relu(iq_g . IK_j)
// hist != 0: the block also adds its candidates to the level-1 histogram of row i (top 11 bits of the key).
extern "C" __global__ void attn_score(const float* __restrict__ iq, const float* __restrict__ ikw,
                                      const cache_t* __restrict__ IK, float* __restrict__ score,
                                      unsigned* __restrict__ hist, int pos0, int maxctx, int SJ)
{
    const int i = blockIdx.y, c = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int L = pos0 + i + 1;
    if (L <= TOPK) return;
    const int j0 = c * SJ;
    if (j0 >= L) return;
    const int cnt = (L - j0 < SJ) ? L - j0 : SJ;
    __shared__ float sIQ[IH * ID];
    __shared__ float sW[IH];
    __shared__ unsigned sHist[NB];
#if FP8
    __shared__ float sLut[256];                          // value of every E4M3 code
    for (int x = t; x < 256; x += AT) sLut[x] = dec8((unsigned)x);
#endif
    for (int x = t; x < IH * ID; x += AT) sIQ[x] = iq[(size_t)i * IH * ID + x];
    for (int g = t; g < IH; g += AT) sW[g] = ikw[(size_t)i * IKSTR + ID + g] * (1.0f / sqrtf((float)(ID * IH)));
    if (hist) for (int b = t; b < NB; b += AT) sHist[b] = 0u;
    __syncthreads();
#if FP8Q
    {   // FP8 indexer query (spec 04 §3.4): each head's query is replaced by its dequantised FP8 value
        __shared__ float sRedQ[NWARP];
        for (int g = 0; g < IH; g++) {
            float m = 0.0f;
            for (int d = t; d < ID; d += AT) m = fmaxf(m, fabsf(sIQ[g * ID + d]));
            m = bmax(m, sRedQ);
            const unsigned sb = scale_byte(m);
            const float inv = scale_inv(sb), sc = scale_of(sb);
            for (int d = t; d < ID; d += AT) sIQ[g * ID + d] = dec8(fq8(sIQ[g * ID + d], inv)) * sc;
        }
        __syncthreads();
    }
#endif
#if SCAN8
    // Lane l8 = lane & 7 of the group kg = lane >> 3 owns the words l8 + 8w (w < IDW) of its group's key, i.e. the dims
    // 4 * (l8 + 8w) + b: every load instruction reads one run of 32 consecutive bytes per key.
    const int l8 = lane & 7, kg = lane >> 3;
    float q8[IH * IDW * 4], w8[IH];
    for (int g = 0; g < IH; g++) {
        w8[g] = sW[g];
        for (int w = 0; w < IDW; w++)
            for (int b = 0; b < 4; b++) q8[(g * IDW + w) * 4 + b] = sIQ[g * ID + 4 * (l8 + 8 * w) + b];
    }
    // The words of the NEXT iteration's keys are loaded before the current ones are processed, so that the memory
    // latency is hidden behind the arithmetic (the scan is memory-bound when the cache is not in the GPU's L2).
    unsigned nx[IDW];
    {
        const int jl = 4 * warp + kg;
        const u8* kr = IK + (size_t)(j0 + (jl < cnt ? jl : (4 * warp < cnt ? 4 * warp : 0))) * IK8STR;
        for (int w = 0; w < IDW; w++) nx[w] = *(const unsigned*)(kr + 4 * (l8 + 8 * w));
    }
    for (int jj = 4 * warp; jj < cnt; jj += 4 * NWARP) {
        const int jl = jj + kg;                              // this group's key within the block
        const bool live = jl < cnt;                          // a dead group re-reads key jj and discards the result
        const u8* kr = IK + (size_t)(j0 + (live ? jl : jj)) * IK8STR;
        unsigned cur[IDW];
        for (int w = 0; w < IDW; w++) cur[w] = nx[w];
        const int jn = jj + 4 * NWARP;
        if (jn < cnt) {
            const u8* kn = IK + (size_t)(j0 + (jn + kg < cnt ? jn + kg : jn)) * IK8STR;
            for (int w = 0; w < IDW; w++) nx[w] = *(const unsigned*)(kn + 4 * (l8 + 8 * w));
        }
        float p[IH];
        for (int g = 0; g < IH; g++) p[g] = 0.0f;
        for (int w = 0; w < IDW; w++) {
            const unsigned cw = cur[w];
            for (int b = 0; b < 4; b++) {
                const float v = sLut[(cw >> (8 * b)) & 255u];          // code value, without the key's scale
                for (int g = 0; g < IH; g++) p[g] += v * q8[(g * IDW + w) * 4 + b];
            }
        }
        float sc = 0.0f;
        for (int g = 0; g < IH; g++) {
            float s = p[g];
            s += __shfl_xor_sync(0xffffffffu, s, 4);
            s += __shfl_xor_sync(0xffffffffu, s, 2);
            s += __shfl_xor_sync(0xffffffffu, s, 1);
            sc += w8[g] * fmaxf(s, 0.0f);
        }
        if (l8 == 0 && live) {
            sc *= scale_of(kr[ID4]);                         // the key's power-of-two scale: same value as scoring the dequantised key
            sc = sc + 0.0f;                                  // -0 -> +0
            score[(size_t)i * maxctx + j0 + jl] = sc;
            if (hist) atomicAdd(&sHist[fkey(__float_as_uint(sc)) >> 21], 1u);
        }
    }
#else
    for (int jj = warp; jj < cnt; jj += NWARP) {
        const int j = j0 + jj;
        float kv[IDPL];
#if FP8
        // One coalesced u32 load per lane and 128 values; the codes are decoded WITHOUT the key's scale, which
        // multiplies the finished score instead (a power of two: the same value as scoring the dequantised key).
        const u8* kr = IK + (size_t)j * IK8STR;
        for (int w = 0; w < IDPL / 4; w++) {
            const int x = lane + 32 * w;
            const unsigned cw = 4 * x < ID4 ? *(const unsigned*)(kr + 4 * x) : 0u;
            for (int b = 0; b < 4; b++) kv[4 * w + b] = sLut[(cw >> (8 * b)) & 255u];
        }
#else
        const float* kr = IK + (size_t)j * ID;
        for (int e = 0; e < IDPL; e++) { const int d = lane + 32 * e; kv[e] = d < ID ? kr[d] : 0.0f; }
#endif
        float sc = 0.0f;
        for (int g = 0; g < IH; g++) {
            float s = 0.0f;
            for (int e = 0; e < IDPL; e++) { const int d = KDIM(lane, e); if (d < ID) s += kv[e] * sIQ[g * ID + d]; }
            s = wsum(s);
            sc += sW[g] * fmaxf(s, 0.0f);
        }
        if (lane == 0) {
#if FP8
            sc *= scale_of(kr[ID4]);
#endif
            sc = sc + 0.0f;                                                // -0 -> +0
            score[(size_t)i * maxctx + j] = sc;
            if (hist) atomicAdd(&sHist[fkey(__float_as_uint(sc)) >> 21], 1u);
        }
    }
#endif
    if (hist) {
        __syncthreads();
        unsigned* H = hist + (size_t)i * 3 * NB;
        for (int b = t; b < NB; b += AT) { const unsigned v = sHist[b]; if (v) atomicAdd(&H[b], v); }
    }
}

// Block i: the TOPK candidates of [0, L) with the highest score, ties -> lower index, written in ascending order.
// Rows whose context is <= TOPK get the identity list. MSB-first radix select (4 passes of 8 bits) for the key of the
// TOPK-th largest score, then two counting passes + prefix sums for a deterministic, ordered compaction.
extern "C" __global__ void attn_select(const float* __restrict__ score, int* __restrict__ sel, int pos0, int maxctx)
{
    const int i = blockIdx.x, t = threadIdx.x;
    const int L = pos0 + i + 1;
    int* out = sel + (size_t)i * TOPK;
    if (L <= TOPK) {
        for (int j = t; j < L; j += ST) out[j] = j;
        return;
    }
    const unsigned* sc = (const unsigned*)(score + (size_t)i * maxctx);
    __shared__ unsigned sHist[256];
    __shared__ unsigned sPrefix, sRem;
    __shared__ int sCnt[ST];
    const int chunk = (L + ST - 1) / ST;                 // thread t owns the candidates [a, b), contiguous and ordered
    const int a = (t * chunk < L) ? t * chunk : L;
    const int b = (a + chunk < L) ? a + chunk : L;
    if (t == 0) { sPrefix = 0u; sRem = (unsigned)TOPK; }
    for (int pass = 0; pass < 4; pass++) {
        if (t < 256) sHist[t] = 0u;
        __syncthreads();
        const unsigned prefix = sPrefix;
        const int shift = 24 - 8 * pass;
        for (int j = a; j < b; j++) {
            const unsigned k = fkey(sc[j]);
            if (pass == 0 || (k >> (shift + 8)) == prefix) atomicAdd(&sHist[(k >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (t == 0) {                                    // bucket holding the sRem-th largest of the remaining keys
            unsigned rem = sRem;
            int bk = 255;
            while (bk > 0 && sHist[bk] < rem) { rem -= sHist[bk]; bk--; }
            sPrefix = (prefix << 8) | (unsigned)bk;
            sRem = rem;
        }
        __syncthreads();
    }
    const unsigned Tk = sPrefix;                         // key of the TOPK-th largest score
    const int rem = (int)sRem;                           // how many candidates with key == Tk are taken (lowest indices)
    int nt = 0;
    for (int j = a; j < b; j++) nt += (fkey(sc[j]) == Tk) ? 1 : 0;
    sCnt[t] = nt;
    __syncthreads();
    if (t == 0) { int acc = 0; for (int x = 0; x < ST; x++) { const int v = sCnt[x]; sCnt[x] = acc; acc += v; } }
    __syncthreads();
    const int tb = sCnt[t];                              // ties before this thread's range
    int ns = 0, tr = tb;
    for (int j = a; j < b; j++) {
        const unsigned k = fkey(sc[j]);
        if (k > Tk) ns++;
        else if (k == Tk) { if (tr < rem) ns++; tr++; }
    }
    __syncthreads();
    sCnt[t] = ns;
    __syncthreads();
    if (t == 0) { int acc = 0; for (int x = 0; x < ST; x++) { const int v = sCnt[x]; sCnt[x] = acc; acc += v; } }
    __syncthreads();
    int w = sCnt[t];
    tr = tb;
    for (int j = a; j < b; j++) {
        const unsigned k = fkey(sc[j]);
        bool take = k > Tk;
        if (k == Tk) { take = tr < rem; tr++; }
        if (take) out[w++] = j;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Large-context selection: the same result as attn_select, computed by the whole grid (c, i) that scored the
// candidates (block (c, i) owns the candidates [c*SJ, c*SJ+SJ) of batch row i).
//   hist[i][3][NB] : level-1 histogram (key >> 21, filled by attn_score), level 2 ((key >> 10) & 2047 of the keys in
//                    the level-1 bucket of the TOPK-th key), level 3 (key & 1023 of the keys in its level-2 bucket)
//   st[i][8]       : [0] level-1 bucket b1, [1] keys still wanted from it, [2] (b1 << 11) | b2, [3] wanted from it,
//                    [4] Tk = key of the TOPK-th largest score, [5] number of keys == Tk that are selected
//                    (every block of a kernel writes the same values; the next kernel reads them)
//   cnt[i][SBMAX][2] : per block, the number of its keys > Tk and == Tk

// Bucket of H[NB] that holds the rem-th key counted from the top bucket down, and how many keys of that bucket are
// wanted: out[0], out[1] (shared). Whole block; needs sum(H) >= rem >= 1.
__device__ __forceinline__ void hfind(const unsigned* __restrict__ H, unsigned rem, int* s0, int* s1, unsigned* out) {
    const int t = threadIdx.x, per = NB / AT;
    unsigned p = 0u;
    for (int b = 0; b < per; b++) p += H[t * per + b];
    const unsigned above = (unsigned)bscan((int)p, s0, s1, true);        // keys in the buckets of the threads above
    if (above < rem && rem <= above + p) {
        unsigned r = rem - above;
        int b = per - 1;
        while (H[t * per + b] < r) { r -= H[t * per + b]; b--; }
        out[0] = (unsigned)(t * per + b);
        out[1] = r;
    }
    __syncthreads();
}

// level 2 or 3 of the histogram refinement
extern "C" __global__ void attn_sel_hist(const float* __restrict__ score, unsigned* __restrict__ hist, unsigned* __restrict__ st,
                                         int pos0, int maxctx, int SJ, int level)
{
    const int i = blockIdx.y, c = blockIdx.x, t = threadIdx.x;
    const int L = pos0 + i + 1;
    if (L <= TOPK) return;
    const int j0 = c * SJ;
    if (j0 >= L) return;
    const int cnt = (L - j0 < SJ) ? L - j0 : SJ;
    const unsigned* sc = (const unsigned*)(score + (size_t)i * maxctx) + j0;
    __shared__ unsigned sH[NB];
    __shared__ int s0[AT], s1[AT];
    __shared__ unsigned sOut[2];
    unsigned* H = hist + (size_t)i * 3 * NB;
    unsigned* S = st + (size_t)i * 8;
    for (int b = t; b < NB; b += AT) sH[b] = 0u;
    if (level == 2) {
        hfind(H, (unsigned)TOPK, s0, s1, sOut);
        const unsigned b1 = sOut[0];
        if (t == 0) { S[0] = b1; S[1] = sOut[1]; }
        for (int jj = t; jj < cnt; jj += AT) {
            const unsigned k = fkey(sc[jj]);
            if ((k >> 21) == b1) atomicAdd(&sH[(k >> 10) & 2047u], 1u);
        }
    } else {
        const unsigned b1 = S[0];
        hfind(H + NB, S[1], s0, s1, sOut);
        const unsigned p2 = (b1 << 11) | sOut[0];
        if (t == 0) { S[2] = p2; S[3] = sOut[1]; }
        for (int jj = t; jj < cnt; jj += AT) {
            const unsigned k = fkey(sc[jj]);
            if ((k >> 10) == p2) atomicAdd(&sH[k & 1023u], 1u);
        }
    }
    __syncthreads();
    unsigned* Ho = H + (size_t)(level - 1) * NB;
    for (int b = t; b < NB; b += AT) { const unsigned v = sH[b]; if (v) atomicAdd(&Ho[b], v); }
}

extern "C" __global__ void attn_sel_count(const float* __restrict__ score, const unsigned* __restrict__ hist, unsigned* __restrict__ st,
                                          int* __restrict__ cntbuf, int pos0, int maxctx, int SJ)
{
    const int i = blockIdx.y, c = blockIdx.x, t = threadIdx.x;
    const int L = pos0 + i + 1;
    if (L <= TOPK) return;
    const int j0 = c * SJ;
    if (j0 >= L) return;
    const int cnt = (L - j0 < SJ) ? L - j0 : SJ;
    const unsigned* sc = (const unsigned*)(score + (size_t)i * maxctx) + j0;
    __shared__ int s0[AT], s1[AT];
    __shared__ unsigned sOut[2];
    __shared__ int sRed[NWARP];
    unsigned* S = st + (size_t)i * 8;
    const unsigned p2 = S[2];
    hfind(hist + (size_t)i * 3 * NB + 2 * NB, S[3], s0, s1, sOut);
    const unsigned Tk = (p2 << 10) | sOut[0];
    if (t == 0) { S[4] = Tk; S[5] = sOut[1]; }
    int gt = 0, eq = 0;
    for (int jj = t; jj < cnt; jj += AT) {
        const unsigned k = fkey(sc[jj]);
        gt += k > Tk ? 1 : 0;
        eq += k == Tk ? 1 : 0;
    }
    gt = bsumi(gt, sRed);
    eq = bsumi(eq, sRed);
    if (t == 0) {
        cntbuf[((size_t)i * SBMAX + c) * 2] = gt;
        cntbuf[((size_t)i * SBMAX + c) * 2 + 1] = eq;
    }
}

extern "C" __global__ void attn_sel_write(const float* __restrict__ score, const unsigned* __restrict__ st,
                                          const int* __restrict__ cntbuf, int* __restrict__ sel, int pos0, int maxctx, int SJ)
{
    const int i = blockIdx.y, c = blockIdx.x, t = threadIdx.x;
    const int L = pos0 + i + 1;
    const int j0 = c * SJ;
    if (j0 >= L) return;
    const int cnt = (L - j0 < SJ) ? L - j0 : SJ;
    int* out = sel + (size_t)i * TOPK;
    if (L <= TOPK) {                                     // dense row of a mixed batch: identity list
        for (int jj = t; jj < cnt; jj += AT) out[j0 + jj] = j0 + jj;
        return;
    }
    const unsigned* sc = (const unsigned*)(score + (size_t)i * maxctx) + j0;
    __shared__ int s0[AT], s1[AT];
    __shared__ int sRed[NWARP];
    const unsigned Tk = st[(size_t)i * 8 + 4];
    const int rem = (int)st[(size_t)i * 8 + 5];
    const int* C = cntbuf + (size_t)i * SBMAX * 2;
    int g0 = 0, e0 = 0;                                  // keys > Tk and == Tk in the blocks before this one
    for (int x = t; x < c; x += AT) { g0 += C[2 * x]; e0 += C[2 * x + 1]; }
    g0 = bsumi(g0, sRed);
    e0 = bsumi(e0, sRed);
    const int per = (cnt + AT - 1) / AT;                 // thread t owns the slice [a, b) of the block, contiguous and ordered
    const int a = (t * per < cnt) ? t * per : cnt;
    const int b = (a + per < cnt) ? a + per : cnt;
    int ne = 0;
    for (int jj = a; jj < b; jj++) ne += (fkey(sc[jj]) == Tk) ? 1 : 0;
    const int eb = e0 + bscan(ne, s0, s1, false);        // keys == Tk before this thread's slice, in the whole context
    int ns = 0, er = eb;
    for (int jj = a; jj < b; jj++) {
        const unsigned k = fkey(sc[jj]);
        if (k > Tk) ns++;
        else if (k == Tk) { if (er < rem) ns++; er++; }
    }
    int w = g0 + (e0 < rem ? e0 : rem) + bscan(ns, s0, s1, false);
    er = eb;
    for (int jj = a; jj < b; jj++) {
        const unsigned k = fkey(sc[jj]);
        bool take = k > Tk;
        if (k == Tk) { take = er < rem; er++; }
        if (take) out[w++] = j0 + jj;
    }
}
)CUDA";

// ---------------------------------------------------------------------------------------------- host side
static const int ATT_THREADS = 256;      // threads per block of every kernel but attn_select
static const int SEL_THREADS = 1024;     // threads of the single block per batch row of attn_select
static const int NBLK_TARGET = 64;       // attention blocks per batch row aimed at (about one per SM)
static const int SCORE_BLOCKS = 256;     // scoring / selection blocks per batch row aimed at
static const int SBMAX = SCORE_BLOCKS;   // most blocks per batch row of the scoring grid
static const int HIST_BINS = 2048;       // NB of the kernels
static const int BIG_SELECT_FROM = 1;    // default AttOpts::big_select_from: the multi-block selection is the faster one at every length
static const size_t CHUNK_DEFAULT = 2u << 20;   // default growth step of one cache array

// compiled module + scratch buffers, shared by all cores of the same shape (kernels run in launch order on one stream)
struct AttShared {
    Fn wide = nullptr;                                          // attn_part_wide, where the shape allows it
    Fn part = nullptr, comb = nullptr, append = nullptr, score = nullptr, select = nullptr;
    Fn sel_hist = nullptr, sel_count = nullptr, sel_write = nullptr;
    int jmax = 0, nblkmax = 0;
    dptr dpart = 0, dscore = 0, dsel = 0, dhist = 0, dst = 0, dcnt = 0;
    int refs = 0;
    std::string key;
    std::vector<std::string> defs;   // the -D list of the module (attn_kernel_defines)
};

// one cache array: a plain allocation, or a reserved address range committed chunk by chunk
struct CacheArr {
    const char* name = "";
    dptr p = 0;
    size_t stride = 0;          // bytes per token
    size_t total = 0;           // bytes of max_ctx tokens
    size_t reserved = 0;        // bytes of the address range (0: plain allocation of `total` bytes)
    size_t committed = 0;       // bytes backed by device memory
    struct Chunk { size_t off, bytes; u64 handle; };
    std::vector<Chunk> chunks;
};

struct AttCore {
    AttDims d;
    AttOpts o;
    int max_ctx = 0;
    int len = 0;
    int big_from = 0;           // contexts >= this use the multi-block selection
    bool progressive = false;
    size_t chunk = 0;           // growth step in bytes
    AttShared* sh = nullptr;
    CacheArr arr[3];
    int narr = 0;
    dptr K = 0, V = 0, IK = 0, qnw = 0, qnb = 0, knw = 0, knb = 0;   // FP8: K == V == the KV rows, IK == the IK rows
    const AttCore* lent = nullptr;   // attn_lend: the core whose cache memory K / V / IK point to
};

static bool (*g_hook)(size_t, void*) = nullptr;
static void* g_hook_user = nullptr;
static size_t g_headroom = 0;
static size_t (*g_free_fn)(void*) = nullptr;
static void* g_free_user = nullptr;

void attn_set_alloc_hook(bool (*hook)(size_t bytes_needed, void* user), void* user) { g_hook = hook; g_hook_user = user; }
void attn_set_alloc_headroom(size_t bytes) { g_headroom = bytes; }
void attn_dbg_set_mem_free(size_t (*fn)(void* user), void* user) { g_free_fn = fn; g_free_user = user; }
static size_t free_now() { return g_free_fn ? g_free_fn(g_free_user) : vram_free(); }

// The free VRAM without the headroom: what is physically free when that is known.
static size_t free_tight() { return g_free_fn ? g_free_fn(g_free_user) : vram_phys_on() ? vram_phys_free() : mem_free(); }
static constexpr size_t kTight = (size_t)128 << 20;

// Commits `bytes` at address p of a reservation. The allocation hook is called (repeatedly while it returns true)
// as long as the growth does not fit in the free VRAM. When it can free nothing, the step (a few MB) goes into the headroom
// as long as 128 MB stay free. 0 = no memory: *err says why (err null: the process ends with that message).
static u64 commit_checked(dptr p, size_t bytes, const char* what, int rows_now, int rows_wanted, std::string* err) {
    const size_t want = bytes + g_headroom;
    auto fail = [&](const std::string& why) {
        const size_t fr = free_tight();
        if (g_headroom > kTight && fr >= bytes + kTight)
            if (const u64 h = vmm_commit(p, bytes)) {
                static bool said = false;
                if (!said) fprintf(stderr, "warning: other programs use the VRAM and no expert is left to move out: the context grows into the reserve (%.0f MB of VRAM free)\n", fr / 1048576.0);
                said = true;
                return h;
            }
        if (!err) die("%s", why.c_str());
        *err = why;
        return (u64)0;
    };
    for (int calls = 0;; calls++) {
        const size_t fr = free_now();
        bool refused = false;
        if (fr >= want) {
            const u64 h = vmm_commit(p, bytes);
            if (h) return h;
            refused = true;                          // the driver had no memory although it reported enough
        }
        const std::string why = strf("attn: cannot grow the %s cache by %.1f MB (context %d -> %d tokens): %.1f MB of VRAM free, %.1f MB needed%s",
                                     what, bytes / 1048576.0, rows_now, rows_wanted, fr / 1048576.0, want / 1048576.0,
                                     refused ? " (the driver refused the allocation)" : "");
        if (!g_hook) return fail(why + "; no allocation hook is installed (attn_set_alloc_hook)");
        if (calls >= 64) return fail(strf("%s; the allocation hook returned true %d times without making room", why.c_str(), calls));
        if (!g_hook(want, g_hook_user)) return fail(why + "; the allocation hook could not free memory");
    }
}

// false: no memory, *err says why (never with err null: commit_checked ends the process)
static bool arr_grow(AttCore* a, CacheArr& r, int rows, std::string* err = nullptr) {
    const size_t need = (size_t)rows * r.stride;
    if (need <= r.committed) return true;
    const size_t gran = vmm_granularity();
    while (r.committed < need) {
        // growth step: the chunk size, or 1/8 of what is committed once that is larger (keeps the number of mappings
        // logarithmic for very long contexts and the unused tail below max(chunk, 12.5 %))
        size_t step = a->chunk;
        const size_t geo = r.committed / 8 / gran * gran;
        if (geo > step) step = geo;
        if (step > r.reserved - r.committed) step = r.reserved - r.committed;
        NC_ASSERT(step > 0);
        const u64 h = commit_checked(r.p + r.committed, step, r.name, a->len, rows, err);
        if (!h) return false;
        r.chunks.push_back({r.committed, step, h});
        r.committed += step;
    }
    return true;
}

// what arr_grow(r, rows) would commit (same steps)
static size_t arr_grow_bytes(const AttCore* a, const CacheArr& r, int rows) {
    const size_t need = (size_t)rows * r.stride, gran = vmm_granularity();
    size_t c = r.committed;
    while (c < need) {
        const size_t step = std::min(std::max(a->chunk, c / 8 / gran * gran), r.reserved - c);
        NC_ASSERT(step > 0);
        c += step;
    }
    return c - r.committed;
}

static void arr_release_from(CacheArr& r, size_t keep_chunks) {
    while (r.chunks.size() > keep_chunks) {
        const CacheArr::Chunk c = r.chunks.back();
        vmm_decommit(r.p + c.off, c.bytes, c.handle);
        r.committed -= c.bytes;
        r.chunks.pop_back();
    }
}

static std::map<std::string, AttShared*>& shared_map() {
    static std::map<std::string, AttShared*> m;
    return m;
}

static AttShared* get_shared(const AttDims& d, int max_ctx, const AttOpts& o) {
    const int ncap = d.idx_topk < max_ctx ? d.idx_topk : max_ctx;            // most rows one query can attend
    int jcap = (4096 / d.heads) / 8 * 8;                                      // heads * JMAX floats of shared memory <= 16 KB
    if (jcap > 256) jcap = 256;
    if (jcap < 8) die("attn_create: %d heads exceed the kernel's shared-memory budget", d.heads);
    int jmax = ((ncap + NBLK_TARGET - 1) / NBLK_TARGET + 7) / 8 * 8;
    if (jmax < 8) jmax = 8;
    if (jmax > jcap) jmax = jcap;
    int nblkmax = (ncap + jmax - 1) / jmax;
    if (nblkmax < NBLK_TARGET) nblkmax = NBLK_TARGET;
    if (nblkmax > 4096) die("attn_create: idx_topk=%d needs %d partial blocks (max 4096)", d.idx_topk, nblkmax);
    // q of one row is kept in shared memory when everything attn_part declares fits the 48 KB a block may use:
    // sRed (ATT_THREADS/32 floats) + sLg (heads * JMAX floats) + sRow (JMAX ints) + sQ (heads * head_dim floats).
    // Otherwise q is read from global memory. (Testing heads*head_dim <= 8192 alone is not enough: e.g. 32 heads x 256
    // with idx_topk 8192 has JMAX 128, and 32 KB of q + 16 KB of logits + sRow overflow the limit -> ptxas error.)
    const long long sh_bytes = 4ll * (ATT_THREADS / 32 + (long long)d.heads * jmax + jmax + (long long)d.heads * d.head_dim);
    const int qsh = sh_bytes <= 47 * 1024 ? 1 : 0;
    std::vector<std::string> defs = {
        strf("NH=%d", d.heads), strf("HD=%d", d.head_dim), strf("ID=%d", d.idx_dim), strf("IH=%d", d.idx_heads),
        strf("TOPK=%d", d.idx_topk), strf("AT=%d", ATT_THREADS), strf("ST=%d", SEL_THREADS),
        strf("JMAX=%d", jmax), strf("NBLKMAX=%d", nblkmax), strf("QSH=%d", qsh),
        strf("FP8=%d", o.fp8 ? 1 : 0), strf("FP8Q=%d", o.fp8_query ? 1 : 0), strf("SBMAX=%d", SBMAX)};
    std::string key = strf("ctx=%d;", max_ctx);
    for (auto& s : defs) key += s + ";";
    auto& map = shared_map();
    auto it = map.find(key);
    if (it != map.end()) { it->second->refs++; return it->second; }
    AttShared* s = new AttShared;
    s->key = key;
    std::string src = std::string(COMMON_SRC) + ATT_SRC;
    const bool wide = o.fp8 && jmax <= 32 && d.head_dim % 4 == 0 && d.head_dim <= 256 && d.heads * d.head_dim <= 4096;
    std::vector<std::string> mdefs = defs;
    mdefs.push_back(strf("WIDE=%d", wide ? 1 : 0));
    Module* m = compile("attn", src.c_str(), mdefs);
    s->part = function(m, "attn_part");
    if (wide) s->wide = function(m, "attn_part_wide");
    s->comb = function(m, "attn_comb");
    s->append = function(m, "attn_append");
    s->score = function(m, "attn_score");
    s->select = function(m, "attn_select");
    s->sel_hist = function(m, "attn_sel_hist");
    s->sel_count = function(m, "attn_sel_count");
    s->sel_write = function(m, "attn_sel_write");
    s->jmax = jmax;
    s->nblkmax = nblkmax;
    s->defs = defs;
    const size_t pstr = 2 * (size_t)d.heads + (size_t)d.heads * d.head_dim;
    s->dpart = alloc_n<f32>((size_t)NC_MAX_B * nblkmax * pstr);
    s->dscore = alloc_n<f32>((size_t)NC_MAX_B * max_ctx);
    s->dsel = alloc_n<i32>((size_t)NC_MAX_B * d.idx_topk);
    s->dhist = alloc_n<u32>((size_t)NC_MAX_B * 3 * HIST_BINS);
    s->dst = alloc_n<u32>((size_t)NC_MAX_B * 8);
    s->dcnt = alloc_n<i32>((size_t)NC_MAX_B * SBMAX * 2);
    s->refs = 1;
    map[key] = s;
    return s;
}

AttCore* attn_create(const AttDims& d, const std::vector<f32>& qn_w, const std::vector<f32>& qn_b,
                     const std::vector<f32>& kn_w, const std::vector<f32>& kn_b, int max_ctx, const AttOpts& o) {
    NC_CHECK(is_init(), "gpu::init() must be called before attn_create");
    if (d.dim < 1 || d.heads < 1 || d.head_dim < 1 || d.idx_heads < 1 || d.idx_dim < 1 || d.idx_topk < 1)
        die("attn_create: invalid dimensions dim=%d heads=%d head_dim=%d idx_heads=%d idx_dim=%d idx_topk=%d",
            d.dim, d.heads, d.head_dim, d.idx_heads, d.idx_dim, d.idx_topk);
    if (!(d.idx_eps > 0.0f)) die("attn_create: idx_eps must be > 0 (got %g)", (double)d.idx_eps);
    if (max_ctx < 1) die("attn_create: max_ctx=%d", max_ctx);
    if ((long long)d.idx_heads * d.idx_dim > 8192)
        die("attn_create: indexer query of %d x %d exceeds the kernel's shared-memory budget (8192 values)", d.idx_heads, d.idx_dim);
    if (d.heads > 64) die("attn_create: %d heads not supported (max 64: one register per head)", d.heads);
    if (qn_w.size() != (size_t)d.dim || qn_b.size() != (size_t)d.dim)
        die("attn_create: q_input_norm has %zu / %zu values, expected %d", qn_w.size(), qn_b.size(), d.dim);
    if (kn_w.size() != (size_t)d.idx_dim || kn_b.size() != (size_t)d.idx_dim)
        die("attn_create: k_norm has %zu / %zu values, expected %d", kn_w.size(), kn_b.size(), d.idx_dim);
    if (o.big_select_from < 0) die("attn_create: big_select_from=%d", o.big_select_from);
    AttCore* a = new AttCore;
    a->d = d;
    a->o = o;
    a->max_ctx = max_ctx;
    a->big_from = o.big_select_from > 0 ? o.big_select_from : BIG_SELECT_FROM;
    a->sh = get_shared(d, max_ctx, o);
    // cache arrays
    if (o.fp8) {
        const size_t hd4 = ((size_t)d.head_dim + 3) / 4 * 4, id4 = ((size_t)d.idx_dim + 3) / 4 * 4, ng = ((size_t)d.head_dim + 127) / 128;
        a->narr = 2;
        a->arr[0].name = "FP8 K/V";
        a->arr[0].stride = 2 * hd4 + (2 * ng + 3) / 4 * 4;
        a->arr[1].name = "FP8 indexer-key";
        a->arr[1].stride = id4 + 4;
    } else {
        a->narr = 3;
        a->arr[0].name = "K";
        a->arr[0].stride = (size_t)d.head_dim * 4;
        a->arr[1].name = "V";
        a->arr[1].stride = (size_t)d.head_dim * 4;
        a->arr[2].name = "indexer-key";
        a->arr[2].stride = (size_t)d.idx_dim * 4;
    }
    a->progressive = o.grow && vmm_available();
    if (a->progressive) {
        const size_t gran = vmm_granularity();
        a->chunk = ((o.chunk_bytes ? o.chunk_bytes : CHUNK_DEFAULT) + gran - 1) / gran * gran;
    }
    for (int x = 0; x < a->narr; x++) {
        CacheArr& r = a->arr[x];
        r.total = (size_t)max_ctx * r.stride;
        if (a->progressive) {
            const size_t gran = vmm_granularity();
            r.reserved = (r.total + gran - 1) / gran * gran;
            r.p = vmm_reserve(r.reserved);
            arr_grow(a, r, 1);                       // the first chunk
        } else {
            r.p = alloc(r.total);                    // allocated in full (today's behaviour; also when VMM is unavailable)
            r.committed = r.total;
        }
    }
    if (o.fp8) { a->K = a->V = a->arr[0].p; a->IK = a->arr[1].p; }
    else { a->K = a->arr[0].p; a->V = a->arr[1].p; a->IK = a->arr[2].p; }
    a->qnw = upload_new(qn_w);
    a->qnb = upload_new(qn_b);
    a->knw = upload_new(kn_w);
    a->knb = upload_new(kn_b);
    return a;
}

void attn_destroy(AttCore* a) {
    if (!a) return;
    sync();
    for (int x = 0; x < a->narr; x++) {
        CacheArr& r = a->arr[x];
        if (r.reserved) { arr_release_from(r, 0); vmm_unreserve(r.p, r.reserved); }
        else release(r.p);
    }
    release(a->qnw); release(a->qnb); release(a->knw); release(a->knb);
    if (--a->sh->refs == 0) {
        release(a->sh->dpart); release(a->sh->dscore); release(a->sh->dsel);
        release(a->sh->dhist); release(a->sh->dst); release(a->sh->dcnt);
        shared_map().erase(a->sh->key);          // the compiled module stays loaded (no unload API in gpu::)
        delete a->sh;
    }
    delete a;
}

static Fn ln_fn() {
    side_wait();
    static Fn fn = function(compile("layernorm", (std::string(COMMON_SRC) + LN_SRC).c_str()), "layernorm");
    return fn;
}
void layernorm_load() { ln_fn(); }
void layernorm(dptr x, dptr w, dptr b, dptr y, int B, int n, f32 eps) {
    const Fn fn = ln_fn();
    if (B < 1 || n < 1) die("layernorm: B=%d n=%d", B, n);
    if (!x || !w || !b || !y) die("layernorm: null device pointer");
    if (!(eps > 0.0f)) die("layernorm: eps must be > 0 (got %g)", (double)eps);
    launch1(fn, (u32)B, 256u, x, w, b, y, n, eps);
}

dptr attn_qn_w(AttCore* a) { return a->qnw; }
dptr attn_qn_b(AttCore* a) { return a->qnb; }

void attn_reserve(AttCore* a, int tokens) {
    if (a->lent) die("attn_reserve: the core uses lent cache memory (attn_lend)");
    if (tokens < 0 || tokens > a->max_ctx) die("attn_reserve: %d tokens outside 0..max_ctx=%d", tokens, a->max_ctx);
    if (!a->progressive) return;
    for (int x = 0; x < a->narr; x++) arr_grow(a, a->arr[x], tokens);
}

bool attn_try_reserve(AttCore* a, int tokens, std::string* err) {
    if (a->lent || tokens < 0 || tokens > a->max_ctx || !err) die("attn_try_reserve: %d tokens (max_ctx=%d%s)", tokens, a->max_ctx, a->lent ? ", lent memory" : "");
    if (a->progressive) for (int x = 0; x < a->narr; x++) if (!arr_grow(a, a->arr[x], tokens, err)) return false;
    return true;
}

void attn_trim(AttCore* a, int tokens) {
    if (a->lent || !a->progressive || tokens < a->len) return;
    bool synced = false;
    for (int x = 0; x < a->narr; x++) {
        CacheArr& r = a->arr[x];
        size_t keep = r.chunks.size();
        while (keep > 1 && r.chunks[keep - 1].off >= (size_t)tokens * r.stride) keep--;
        if (keep == r.chunks.size()) continue;
        if (!synced) sync();
        synced = true;
        arr_release_from(r, keep);
    }
}

void attn_dbg_set_len(AttCore* a, int len) {
    attn_reserve(a, len);
    a->len = len;
}

// The split of a context of L rows into partial blocks (J rows each): what a step of one row at that length uses.
static int att_split(const AttCore* a, int L) {
    const int nmax = std::min(L, a->d.idx_topk);
    const int J = ((nmax + NBLK_TARGET - 1) / NBLK_TARGET + 7) / 8 * 8;
    return std::min(std::max(J, 8), a->sh->jmax);
}

// the partial attentions of rows that all lie in the cache (FP8 caches, sparse steps)
static void part_cached(AttCore* a, dptr qkv, dptr ikw, dptr sel, int nblk, int B, int pos0, int J) {
    AttShared* s = a->sh;
    if (s->wide) {
        void* args[] = {&qkv, &a->K, &sel, &s->dpart, &pos0, &J};
        launch(s->wide, (u32)nblk, (u32)B, 1, 1024, 1, 1, 0, args);
        return;
    }
    int pos_cache = INT_MAX;
    f32 eps = a->d.idx_eps;
    void* args[] = {&qkv, &ikw, &a->K, &a->V, &a->IK, &a->knw, &a->knb, &sel, &s->dpart, &pos0, &pos_cache, &J, &nblk, &eps};
    launch(s->part, (u32)nblk, (u32)B, 1, ATT_THREADS, 1, 1, 0, args);
}

void attn_step(AttCore* a, dptr qkv, dptr ikw, dptr iq, dptr o, int B, int pos0) {
    if (a->lent) die("attn_step: the core uses lent cache memory (attn_lend)");
    const AttDims& d = a->d;
    AttShared* s = a->sh;
    if (B < 1 || B > NC_MAX_B) die("attn_step: B=%d outside 1..%d", B, NC_MAX_B);
    if (!qkv || !ikw || !o) die("attn_step: null device pointer");
    if (pos0 < 0 || pos0 > a->len) die("attn_step: pos0=%d but the cache holds %d rows (rows must be appended without a gap)", pos0, a->len);
    if (pos0 + B > a->max_ctx) die("attn_step: context %d exceeds max_ctx=%d", pos0 + B, a->max_ctx);
    // the split decides the order of the sums, so every row must get the one of its own length: a batch whose rows differ in
    // it (at most a few positions of a conversation) runs row by row. A batch that crosses into the sparse regime does not
    // need that: a row of at most idx_topk tokens takes the sparse path with the list of all its rows, in order, and the same
    // split, which are the operations of the dense path
    if (B > 1 && att_split(a, pos0 + 1) != att_split(a, pos0 + B)) {
        for (int i = 0; i < B; i++)
            attn_step(a, qkv + (dptr)i * (dptr)d.qkv_cols() * 4, ikw + (dptr)i * (dptr)d.ikw_cols() * 4, iq ? iq + (dptr)i * (dptr)d.iq_cols() * 4 : 0,
                      o + (dptr)i * (dptr)d.out_cols() * 4, 1, pos0 + i);
        return;
    }
    const int Llast = pos0 + B;                         // context length of the last row of the batch
    if (a->progressive) for (int x = 0; x < a->narr; x++) arr_grow(a, a->arr[x], Llast);   // before anything is queued
    const bool sparse = Llast > d.idx_topk;
    const int nmax = sparse ? d.idx_topk : Llast;       // most rows attended by a row of this batch
    int J = att_split(a, Llast);
    const int nblk = (nmax + J - 1) / J;
    NC_ASSERT(nblk <= s->nblkmax);
    f32 eps = d.idx_eps;
    dptr nohist = 0;
    if (!sparse) {
        dptr sel = 0;
        if (a->o.fp8) {                                 // FP8: quantise first, then every row is read from the cache
            launch1(s->append, (u32)B, (u32)ATT_THREADS, qkv, ikw, a->K, a->V, a->IK, a->knw, a->knb, nohist, pos0, eps);
            part_cached(a, qkv, ikw, 0, nblk, B, pos0, J);
        } else {                                        // the extra block of each row appends it
            int pos_cache = pos0;
            void* args[] = {&qkv, &ikw, &a->K, &a->V, &a->IK, &a->knw, &a->knb, &sel, &s->dpart, &pos0, &pos_cache, &J, (void*)&nblk, &eps};
            launch(s->part, (u32)nblk + 1, (u32)B, 1, ATT_THREADS, 1, 1, 0, args);
        }
        int use_topk = 0;
        void* cargs[] = {&s->dpart, &o, &pos0, &J, &use_topk};
        launch(s->comb, (u32)d.heads, (u32)B, 1, ATT_THREADS, 1, 1, 0, cargs);
    } else {
        if (!iq) die("attn_step: context %d > idx_topk=%d needs the indexer queries (iq == 0)", Llast, d.idx_topk);
        const bool big = Llast >= a->big_from;
        dptr hist = big ? s->dhist : 0;
        launch1(s->append, (u32)B, (u32)ATT_THREADS, qkv, ikw, a->K, a->V, a->IK, a->knw, a->knb, hist, pos0, eps);
        int SJ = ((Llast + SCORE_BLOCKS - 1) / SCORE_BLOCKS + 7) / 8 * 8;     // candidates per scoring block: about 256 blocks per row
        if (SJ < 8) SJ = 8;
        const u32 nsb = (u32)((Llast + SJ - 1) / SJ);
        NC_ASSERT(nsb <= (u32)SBMAX);
        int maxctx = a->max_ctx;
        void* sargs[] = {&iq, &ikw, &a->IK, &s->dscore, &hist, &pos0, &maxctx, &SJ};
        launch(s->score, nsb, (u32)B, 1, ATT_THREADS, 1, 1, 0, sargs);
        if (!big) {
            launch1(s->select, (u32)B, (u32)SEL_THREADS, s->dscore, s->dsel, pos0, maxctx);
        } else {
            for (int level = 2; level <= 3; level++) {
                void* hargs[] = {&s->dscore, &s->dhist, &s->dst, &pos0, &maxctx, &SJ, &level};
                launch(s->sel_hist, nsb, (u32)B, 1, ATT_THREADS, 1, 1, 0, hargs);
            }
            void* kargs[] = {&s->dscore, &s->dhist, &s->dst, &s->dcnt, &pos0, &maxctx, &SJ};
            launch(s->sel_count, nsb, (u32)B, 1, ATT_THREADS, 1, 1, 0, kargs);
            void* wargs[] = {&s->dscore, &s->dst, &s->dcnt, &s->dsel, &pos0, &maxctx, &SJ};
            launch(s->sel_write, nsb, (u32)B, 1, ATT_THREADS, 1, 1, 0, wargs);
        }
        part_cached(a, qkv, ikw, s->dsel, nblk, B, pos0, J);
        int use_topk = 1;
        void* cargs[] = {&s->dpart, &o, &pos0, &J, &use_topk};
        launch(s->comb, (u32)d.heads, (u32)B, 1, ATT_THREADS, 1, 1, 0, cargs);
    }
    a->len = pos0 + B;
}

void attn_append_rows(AttCore* a, dptr qkv, dptr ikw, int M, int pos0) {
    if (!qkv || !ikw) die("attn_append_rows: null device pointer");
    attn_begin_append(a, pos0, M);
    f32 eps = a->d.idx_eps;
    dptr nohist = 0;
    launch1(a->sh->append, (u32)M, (u32)ATT_THREADS, qkv, ikw, a->K, a->V, a->IK, a->knw, a->knb, nohist, pos0, eps);
}

void attn_reset(AttCore* a) {
    if (a->lent) die("attn_reset: the core uses lent cache memory (attn_lend)");
    a->len = 0;
    if (!a->progressive) return;
    bool extra = false;
    for (int x = 0; x < a->narr; x++) extra = extra || a->arr[x].chunks.size() > 1;
    if (!extra) return;
    sync();                                              // queued kernels may still read the chunks being released
    for (int x = 0; x < a->narr; x++) arr_release_from(a->arr[x], 1);
}
int attn_len(AttCore* a) { return a->len; }
void attn_truncate(AttCore* a, int len) {
    if (len < 0 || len > a->len) die("attn_truncate: len=%d but the cache holds %d rows", len, a->len);
    a->len = len;
}

const AttDims& attn_dims(const AttCore* a) { return a->d; }
const AttOpts& attn_opts(const AttCore* a) { return a->o; }
int attn_max_ctx(const AttCore* a) { return a->max_ctx; }
bool attn_progressive(const AttCore* a) { return a->progressive; }
size_t attn_bytes_per_token(const AttCore* a) {
    size_t n = 0;
    for (int x = 0; x < a->narr; x++) n += a->arr[x].stride;
    return n;
}
size_t attn_bytes_committed(const AttCore* a) {
    size_t n = 0;
    for (int x = 0; x < a->narr; x++) n += a->arr[x].committed;
    return n;
}
int attn_capacity(const AttCore* a) {
    size_t rows = (size_t)a->max_ctx;
    for (int x = 0; x < a->narr; x++) rows = std::min(rows, a->arr[x].committed / a->arr[x].stride);
    return (int)rows;
}
dptr attn_K(AttCore* a) { return a->o.fp8 ? 0 : a->K; }
dptr attn_V(AttCore* a) { return a->o.fp8 ? 0 : a->V; }
dptr attn_IK(AttCore* a) { return a->o.fp8 ? 0 : a->IK; }
dptr attn_KV8(AttCore* a) { return a->o.fp8 ? a->K : 0; }
dptr attn_IK8(AttCore* a) { return a->o.fp8 ? a->IK : 0; }
int attn_kv8_stride(const AttCore* a) { return a->o.fp8 ? (int)a->arr[0].stride : 0; }
int attn_ik8_stride(const AttCore* a) { return a->o.fp8 ? (int)a->arr[1].stride : 0; }
AttCacheLayout attn_cache_layout(const AttCore* a) {
    AttCacheLayout l;
    l.fp8 = a->o.fp8;
    l.n_arrays = a->narr;
    for (int x = 0; x < a->narr; x++) { l.stride[x] = a->arr[x].stride; l.bytes_per_token += a->arr[x].stride; }
    return l;
}
void attn_export(AttCore* a, int row0, int n, void* const* dst) {
    if (row0 < 0 || n < 0 || (long long)row0 + n > a->len)
        die("attn_export: rows [%d, %lld) outside the %d cached rows", row0, (long long)row0 + n, a->len);
    if (a->lent) die("attn_export: the core uses lent cache memory (attn_lend)");
    if (n == 0) return;
    if (!dst) die("attn_export: null destination list");
    for (int x = 0; x < a->narr; x++) {
        if (!dst[x]) die("attn_export: null destination for array %d", x);
        const CacheArr& r = a->arr[x];
        download(dst[x], r.p + (size_t)row0 * r.stride, (size_t)n * r.stride);
    }
}
void attn_import(AttCore* a, int row0, int n, const void* const* src) {
    if (row0 < 0 || n < 0 || row0 > a->len)
        die("attn_import: row0=%d but the cache holds %d rows (rows must be imported without a gap)", row0, a->len);
    if ((long long)row0 + n > a->max_ctx) die("attn_import: context %lld exceeds max_ctx=%d", (long long)row0 + n, a->max_ctx);
    if (a->lent) die("attn_import: the core uses lent cache memory (attn_lend)");
    if (n > 0 && !src) die("attn_import: null source list");
    for (int x = 0; x < a->narr && n > 0; x++)
        if (!src[x]) die("attn_import: null source for array %d", x);
    a->len = row0;                                      // implicit truncate (rows >= row0 are replaced)
    if (n == 0) return;
    if (a->progressive) for (int x = 0; x < a->narr; x++) arr_grow(a, a->arr[x], row0 + n);
    for (int x = 0; x < a->narr; x++) {
        const CacheArr& r = a->arr[x];
        upload(r.p + (size_t)row0 * r.stride, src[x], (size_t)n * r.stride);
    }
    a->len = row0 + n;
}
dptr attn_dbg_scores(AttCore* a) { return a->sh->dscore; }
dptr attn_dbg_sel(AttCore* a) { return a->sh->dsel; }

// ---- access for the batched path (src/gpu/attnb), additive
std::string attn_kernel_source() { return std::string(COMMON_SRC) + ATT_SRC; }
std::vector<std::string> attn_kernel_defines(const AttCore* a) { return a->sh->defs; }
void attn_part_geometry(const AttCore* a, int* jmax, int* nblkmax, int* nblk_target) {
    if (jmax) *jmax = a->sh->jmax;
    if (nblkmax) *nblkmax = a->sh->nblkmax;
    if (nblk_target) *nblk_target = NBLK_TARGET;
}
dptr attn_kn_w(AttCore* a) { return a->knw; }
dptr attn_kn_b(AttCore* a) { return a->knb; }
void attn_cache_ptrs(AttCore* a, dptr* K, dptr* V, dptr* IK) { *K = a->K; *V = a->V; *IK = a->IK; }
size_t attn_reserve_bytes(const AttCore* a, int tokens) {
    size_t n = 0;
    if (a->progressive) for (int x = 0; x < a->narr; x++) n += arr_grow_bytes(a, a->arr[x], tokens);
    return n;
}
void attn_release_memory(AttCore* a) {
    if (!a->progressive) die("attn_release_memory: the caches of this core do not grow on demand");
    sync();
    for (int x = 0; x < a->narr; x++) arr_release_from(a->arr[x], 0);
}
void attn_lend(AttCore* a, const AttCore* w) {
    const AttCore* o = w ? w : a;
    if (w && (w->narr != a->narr || w->o.fp8 != a->o.fp8 || w->max_ctx != a->max_ctx)) die("attn_lend: cores of different shapes");
    for (int x = 0; x < a->narr; x++) if (w && w->arr[x].stride != a->arr[x].stride) die("attn_lend: cores of different shapes");
    a->lent = w;
    if (a->o.fp8) { a->K = a->V = o->arr[0].p; a->IK = o->arr[1].p; }
    else { a->K = o->arr[0].p; a->V = o->arr[1].p; a->IK = o->arr[2].p; }
}
dptr attn_array_ptr(const AttCore* a, int x) { return (a->lent ? a->lent : a)->arr[x].p; }
void attn_begin_append(AttCore* a, int pos0, int n) {
    if (n < 1) die("attn_begin_append: n=%d", n);
    if (pos0 < 0 || pos0 > a->len) die("attn_begin_append: pos0=%d but the cache holds %d rows (rows must be appended without a gap)", pos0, a->len);
    if ((long long)pos0 + n > a->max_ctx) die("attn_begin_append: context %lld exceeds max_ctx=%d", (long long)pos0 + n, a->max_ctx);
    a->len = pos0;                                       // rows >= pos0 are replaced (as attn_step)
    if (a->lent) {
        if (attn_capacity(a->lent) < pos0 + n) die("attn_begin_append: %d + %d rows do not fit the lent caches (%d rows)", pos0, n, attn_capacity(a->lent));
    } else if (a->progressive) for (int x = 0; x < a->narr; x++) arr_grow(a, a->arr[x], pos0 + n);
    a->len = pos0 + n;
}

} // namespace nc::gpu
