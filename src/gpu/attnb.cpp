// attnb.cpp — batched '*' attention (see attnb.h for the contract and the schedule).
//
// The module compiled here is attn.cpp's kernel source (attn_kernel_source) with the core's own defines
// (attn_kernel_defines), followed by the kernels below. So attn_append (cache rows, FP8 quantisation) and the
// selection kernels (attn_sel_hist / attn_sel_count / attn_sel_write) are literally attn_step's kernels, and the new
// kernels reuse its device helpers (dec8, scale_of, fkey, wsum, ...).
//
// ab_score — indexer scores of a tile of SQ queries x SK keys, every head, BIT-IDENTICAL to attn_score:
//   attn_score computes, per (query, key, head g), NL lane partials (NL = 32, or 8 with the SCAN8 path of FP8 keys),
//   lane l accumulating s += k[d] * q[d] over its dims d = ADIM(l, e) for e = 0, 1, ... in order (fp32, contracted to
//   fma exactly as the same source line here), then a butterfly sum over the lanes (xor NL/2, ..., 1), then
//   sc += w_g * relu(s) over g in order, sc *= key scale (FP8), sc = sc + 0. Here a thread owns 4 queries x 4 keys and
//   evaluates the same tree depth-first: R(l, NL/2) = P(l) + P(l + NL/2), R(l, o) = R(l, 2o) + R(l + o, 2o), result
//   R(0, 1) (fp32 addition is commutative, so the lane that holds the sum in the butterfly does not matter).
//   Tiles in shared memory hold the keys / queries permuted so that the dims of one lane partial are contiguous
//   (float4 loads), with an XOR swizzle of the 16-byte chunks by (row & 7) against bank conflicts.
//   With FP8 keys of the SCAN8 shape a key word (4 codes) is one float4 chunk, so the tiles are filled word by word.
// ab_sample / ab_thr / ab_emit / ab_pick — the fused search: the same scores, but instead of storing a row's L scores and
//   scanning them five times, a threshold T0 is read off a sample of the keys (every 16th), the score tiles emit only the
//   (position, key) pairs with key >= T0 (about 1.45 x idx_topk of them), and one block per row selects from that list.
//   Exact because a list of at least idx_topk candidates contains every candidate with key >= Tk (ab_pick); T0 is a
//   guess that only decides how long the list is. A list too short or too long is detected and its row searched again
//   the plain way (thousands of equal scores, for instance).
// ab_part / ab_comb — attn_part / attn_comb with J chosen per row by attn_step's rule for B = 1, and the rows read from
//   the cache (attn_append has written them before). Same arithmetic, line for line. ab_part8, ab_part16 — the same values by tiles.
// ab_hist1 — the level-1 histogram that attn_score builds on the fly in attn_step (top 11 bits of the score keys).
// ab_q8    — FP8 indexer query (AttOpts::fp8_query), exactly as attn_score quantises its shared copy.
#include "attnb.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <map>
#include <mutex>

namespace nc::gpu {

static const char* ATTB_SRC = R"CUDA(
// ================================================================================================ attnb kernels
#if FP8 && SCAN8
#define ANL 8
#define ANE (IDW * 4)
#define ADIM(l, e) (4 * ((l) + 8 * ((e) >> 2)) + ((e) & 3))
#elif FP8
#define ANL 32
#define ANE IDPL
#define ADIM(l, e) (4 * ((l) + 32 * ((e) >> 2)) + ((e) & 3))
#else
#define ANL 32
#define ANE IDPL
#define ADIM(l, e) ((l) + 32 * (e))
#endif
#define ANEP ((ANE + 3) / 4 * 4)      /* values of a lane partial, padded to whole float4 */
#define ARL  (ANL * ANEP)             /* floats of a permuted row */
#define ARC  (ARL / 4)                /* float4 chunks of a permuted row */
#define TQT  (SQ / 4)
#define TKT  (SK / 4)
#define ATHR (TQT * TKT)
#if (ARC % 8) != 0
#error "attnb: permuted row must be a multiple of 8 chunks"
#endif
#define SWZ(r, c) ((r) * ARC + ((c) ^ ((r) & 7)))

// value of dim d of key j (without the FP8 key scale, which multiplies the finished score)
__device__ __forceinline__ float ab_key(const cache_t* __restrict__ IK, size_t j, int d) {
#if FP8
    return dec8((unsigned)IK[j * IK8STR + d]);
#else
    return IK[j * ID + d];
#endif
}

// lane partial P(L) for the thread's 4 queries x 4 keys
template <int L>
__device__ __forceinline__ void ab_lane(const float4* __restrict__ sQ, const float4* __restrict__ sK, int tq, int tk, float (&p)[4][4]) {
#pragma unroll
    for (int a = 0; a < 4; a++)
#pragma unroll
        for (int b = 0; b < 4; b++) p[a][b] = 0.0f;
#pragma unroll
    for (int cc = 0; cc < ANEP / 4; cc++) {
        const int c = L * (ANEP / 4) + cc;
        float4 q[4], k[4];
#pragma unroll
        for (int a = 0; a < 4; a++) { const int r = 4 * tq + a; q[a] = sQ[SWZ(r, c)]; }
#pragma unroll
        for (int b = 0; b < 4; b++) { const int r = tk + TKT * b; k[b] = sK[SWZ(r, c)]; }
#define AB_STEP(E, comp)                                                                           \
        if (4 * cc + E < ANE && ADIM(L, 4 * cc + E) < ID) {                                        \
            _Pragma("unroll") for (int a = 0; a < 4; a++)                                           \
                _Pragma("unroll") for (int b = 0; b < 4; b++) p[a][b] += k[b].comp * q[a].comp;     \
        }
        AB_STEP(0, x) AB_STEP(1, y) AB_STEP(2, z) AB_STEP(3, w)
#undef AB_STEP
    }
}

// R(L0, O) of the butterfly tree
template <int L0, int O>
__device__ __forceinline__ void ab_node(const float4* __restrict__ sQ, const float4* __restrict__ sK, int tq, int tk, float (&out)[4][4]) {
    float x[4][4], y[4][4];
    if constexpr (2 * O == ANL) {
        ab_lane<L0>(sQ, sK, tq, tk, x);
        ab_lane<L0 + O>(sQ, sK, tq, tk, y);
    } else {
        ab_node<L0, 2 * O>(sQ, sK, tq, tk, x);
        ab_node<L0 + O, 2 * O>(sQ, sK, tq, tk, y);
    }
#pragma unroll
    for (int a = 0; a < 4; a++)
#pragma unroll
        for (int b = 0; b < 4; b++) out[a][b] = x[a][b] + y[a][b];
}

// Scores of the queries [q0, q0+SQ) x keys [k0, k0+SK) of one pass. Query qi of the pass: iq row qi, ikw row qi,
// context L = Lfirst + qi, score row qi of `score` (row stride ld). Only keys j < L are written.
// MODE 0: ab_score as described. MODE 1 (ab_sample): the "keys" are the sample j = STRIDE * x, x in [0, Lfirst), of the
// cache rows, the same for every row; score[qi * ld + x]. MODE 2 (ab_emit): nothing is stored but the pairs whose key is
// >= T0[qi]: (j, key) goes to list[qi * CAP + n] with n from an atomic counter (entries beyond CAP are only counted).
__device__ __forceinline__ void ab_push(int qi, int j, unsigned key, const unsigned* __restrict__ T0, unsigned* __restrict__ cnt, uint2* __restrict__ list) {
    if (key < T0[qi]) return;
    const unsigned n = atomicAdd(&cnt[qi], 1u);
    if (n < CAP) list[(size_t)qi * CAP + n] = make_uint2((unsigned)j, key);
}
template <int MODE>
__device__ __forceinline__ void ab_tile(const float* __restrict__ iq, const float* __restrict__ ikw,
                                        const cache_t* __restrict__ IK, float* __restrict__ score,
                                        const unsigned* __restrict__ T0, unsigned* __restrict__ cnt, uint2* __restrict__ list,
                                        int nq, int Lfirst, int ld, int stride)
{
    // grid (key tiles of a chunk, query tiles, chunks): every query of the pass reads a chunk of keys before the next one,
    // so its rows come from the L2 cache for all but the first (the keys of a million tokens do not fit in it)
    const int k0 = (blockIdx.z * gridDim.x + blockIdx.x) * SK, q0 = blockIdx.y * SQ, t = threadIdx.x;
    const int qlast = (q0 + SQ < nq ? q0 + SQ : nq) - 1;
    const int Lmax = MODE == 1 ? Lfirst : Lfirst + qlast;    // largest context in the tile
    if (k0 >= Lmax) return;
    __shared__ float4 sQ[SQ * ARC];
    __shared__ float4 sK[SK * ARC];
    float* fK = (float*)sK;
    float* fQ = (float*)sQ;
    // keys, permuted: element (l, e) of row r holds dim ADIM(l, e) (0 for the padding)
#if SCAN8
    for (int x = t; x < SK * ARC; x += ATHR) {           // a key word of 4 codes is one float4 chunk
        const int r = x / ARC, c = x - r * ARC, l = c / IDW, w = c - l * IDW;
        const int j = k0 + r;
        const unsigned u = j < Lmax ? *(const unsigned*)(IK + (size_t)j * (MODE == 1 ? stride : 1) * IK8STR + 4 * (l + 8 * w)) : 0u;
        sK[SWZ(r, c)] = make_float4(dec8(u), dec8(u >> 8), dec8(u >> 16), dec8(u >> 24));
    }
#else
    for (int x = t; x < SK * ARL; x += ATHR) {
        const int r = x / ARL, idx = x - r * ARL, l = idx / ANEP, e = idx - l * ANEP;
        const int d = ADIM(l, e);
        const int j = k0 + r;
        float v = 0.0f;
        if (e < ANE && d < ID && j < Lmax) v = ab_key(IK, (size_t)j * (MODE == 1 ? stride : 1), d);
        const int c = idx >> 2;
        fK[4 * SWZ(r, c) + (idx & 3)] = v;
    }
#endif
    const int tq = t / TKT, tk = t - tq * TKT;
    float sc[4][4];
#pragma unroll
    for (int a = 0; a < 4; a++)
#pragma unroll
        for (int b = 0; b < 4; b++) sc[a][b] = 0.0f;
    for (int g = 0; g < IH; g++) {
        __syncthreads();                                 // previous head done with sQ
#if SCAN8
        for (int x = t; x < SQ * ARC; x += ATHR) {
            const int r = x / ARC, c = x - r * ARC, l = c / IDW, w = c - l * IDW;
            const float* p = iq + (size_t)(q0 + r) * IH * ID + g * ID + 4 * (l + 8 * w);
            sQ[SWZ(r, c)] = q0 + r < nq ? make_float4(p[0], p[1], p[2], p[3]) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
#else
        for (int x = t; x < SQ * ARL; x += ATHR) {
            const int r = x / ARL, idx = x - r * ARL, l = idx / ANEP, e = idx - l * ANEP;
            const int d = ADIM(l, e);
            float v = 0.0f;
            if (e < ANE && d < ID && q0 + r < nq) v = iq[(size_t)(q0 + r) * IH * ID + g * ID + d];
            const int c = idx >> 2;
            fQ[4 * SWZ(r, c) + (idx & 3)] = v;
        }
#endif
        __syncthreads();
        float s[4][4];
        ab_node<0, 1>(sQ, sK, tq, tk, s);
        float w[4];
#pragma unroll
        for (int a = 0; a < 4; a++) {
            const int qi = q0 + 4 * tq + a;
            w[a] = qi < nq ? ikw[(size_t)qi * IKSTR + ID + g] * (1.0f / sqrtf((float)(ID * IH))) : 0.0f;
        }
#pragma unroll
        for (int a = 0; a < 4; a++)
#pragma unroll
            for (int b = 0; b < 4; b++) sc[a][b] += w[a] * fmaxf(s[a][b], 0.0f);
    }
#pragma unroll
    for (int b = 0; b < 4; b++) {
        const int j = k0 + tk + TKT * b;
        if (j >= Lmax) continue;
#if FP8
        const float ks = scale_of(IK[(size_t)j * (MODE == 1 ? stride : 1) * IK8STR + ID4]);
#endif
#pragma unroll
        for (int a = 0; a < 4; a++) {
            const int qi = q0 + 4 * tq + a;
            if (qi >= nq || j >= (MODE == 1 ? Lfirst : Lfirst + qi)) continue;
            float v = sc[a][b];
#if FP8
            v *= ks;
#endif
            v = v + 0.0f;                                // -0 -> +0
            if (MODE == 2) ab_push(qi, j, fkey(__float_as_uint(v)), T0, cnt, list);
            else score[(size_t)qi * ld + j] = v;
        }
    }
}
extern "C" __global__ void __launch_bounds__(ATHR) ab_score(const float* __restrict__ iq, const float* __restrict__ ikw,
                                                          const cache_t* __restrict__ IK, float* __restrict__ score,
                                                          int nq, int Lfirst, int ld)
{ ab_tile<0>(iq, ikw, IK, score, 0, 0, 0, nq, Lfirst, ld, 1); }
extern "C" __global__ void __launch_bounds__(ATHR) ab_sample(const float* __restrict__ iq, const float* __restrict__ ikw,
                                                           const cache_t* __restrict__ IK, float* __restrict__ score,
                                                           int nq, int ns, int ld, int stride)
{ ab_tile<1>(iq, ikw, IK, score, 0, 0, 0, nq, ns, ld, stride); }
extern "C" __global__ void __launch_bounds__(ATHR) ab_emit(const float* __restrict__ iq, const float* __restrict__ ikw,
                                                         const cache_t* __restrict__ IK, const unsigned* __restrict__ T0,
                                                         unsigned* __restrict__ cnt, uint2* __restrict__ list, int nq, int Lfirst)
{ ab_tile<2>(iq, ikw, IK, 0, T0, cnt, list, nq, Lfirst, 0, 1); }

// ---- integer pre-filter of the fused search (FP8 keys): ab_cq / ab_coarse / ab_refine replace ab_emit.
// Per (row, head g), with k the decoded key (without its power-of-two scale ks) and q the query, both split into an 8-bit
// integer part and a remainder:  k = 4 (kI + e),  q = u (qI + f),  |kI|, |qI| <= 127 per dim. In exact arithmetic
//     k.q / 4 = u (kI.qI) + e.q + kI.(u f)      so      |k.q / 4 - u (kI.qI)| <= |e| |q| + |kI| |u f|      (Cauchy-Schwarz).
// kI.qI is an integer sum below 2^21, computed exactly with 4-way byte dot products. A head adds w relu(k.q), increasing in
// k.q for w > 0 and decreasing for w < 0; so with a = w u, b = |w| |q|, c = |w| |u f|
//     t = a (kI.qI) + b |e| + c |kI|,    clamped to >= 0 (w > 0) or <= 0 (w < 0),
// summed over the heads is an upper bound of score / (4 ks). Rounding: the fp32 score differs from the exact value by at
// most (16 + 3 + 6) half-ulps of |w| |k| |q| per head (chains of 16, 3 levels of sums, weight, head sum), the evaluation of
// the bound by less than as much again, the norms by a relative 130 x 2^-24: b and c are widened by 1e-4 relative and
// 2e-5 |w| |q|, several times all of it. The multiplications by ks (a power of two) and 4 are exact.
// Only positions whose bound reaches the threshold T0 are kept (list1), and ab_refine computes their scores with ab_score's
// operations, in its order, and keeps those at or above T0: the final list is ab_emit's, as a set, and ab_pick sorts it.
// NaN or infinite queries give a bound that is not below T0: everything is kept, list1 overflows, the row is redone the plain way.
#if FP8 && SCAN8 && ID <= 256 && (ID % 16) == 0 && (IH * ID * CSQ + ID * CSK) <= 45056
#define COARSE 1
#define CQC (ID / 16)                                    /* uint4 chunks of 16 codes per head or key */
#define CQB (IH * CQC)                                   /* chunks of a packed query row */
#define CQSTR (CQB + IH)                                 /* row of the prepared queries in 16-byte units: codes, then (a, b, c, w) per head */
#define CMAGIC 12582912.0f                               /* 1.5 x 2^23: adding it rounds to an integer kept in the low bits */
#define CSWZ(r, c, n) ((r) * (n) + ((c) ^ ((n) % 8 == 0 ? (r) & 7 : 0)))    /* the xor stays in the row only if n is a multiple of 8 */
__device__ __forceinline__ int dp4(unsigned a, unsigned b, int c) { int d; asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d; }

// one row of queries per block of 128 threads
extern "C" __global__ void ab_cq(const float* __restrict__ iq, const float* __restrict__ ikw, uint4* __restrict__ out)
{
    __shared__ float red[4];
    const int t = threadIdx.x;
    const float* src = iq + (size_t)blockIdx.x * IH * ID;
    unsigned* dst = (unsigned*)(out + (size_t)blockIdx.x * CQSTR);
    auto sum = [&](float v) {
        v = wsum(v);
        if ((t & 31) == 0) red[t >> 5] = v;
        __syncthreads();
        const float r = red[0] + red[1] + red[2] + red[3];
        __syncthreads();
        return r;
    };
    for (int g = 0; g < IH; g++) {
        float m = 0.0f;
        for (int d = t; d < ID; d += 128) m = fmaxf(m, fabsf(src[g * ID + d]));
        m = wmax(m);
        if ((t & 31) == 0) red[t >> 5] = m;
        __syncthreads();
        m = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
        __syncthreads();
        // unit: the smallest power of two with m / unit <= 126 (any unit gives a valid bound)
        const unsigned sb = scale_byte(m * (448.0f / 126.0f));
        const float u = scale_of(sb), inv = scale_inv(sb);
        float q2 = 0.0f, f2 = 0.0f;
        for (int x = t; x < ID / 4; x += 128) {
            unsigned w = 0u;
            for (int b = 0; b < 4; b++) {
                const float v = src[g * ID + 4 * x + b];
                const float r = fminf(fmaxf(rintf(v * inv), -127.0f), 127.0f), f = v - r * u;
                q2 += v * v; f2 += f * f;
                w |= ((unsigned)(int)r & 255u) << (8 * b);
            }
            dst[g * (ID / 4) + x] = w;
        }
        q2 = sum(q2); f2 = sum(f2);
        if (t == 0) {
            const float w = ikw[(size_t)blockIdx.x * IKSTR + ID + g] * (1.0f / sqrtf((float)(ID * IH))), aw = fabsf(w);
            const float nq = sqrtf(q2), nf = sqrtf(f2);
            float* c = (float*)(dst + 4 * (CQB + g));
            c[0] = w * u;
            c[1] = aw * nq * 1.0001f;
            c[2] = aw * (nf * 1.0001f + nq * 2e-5f) + 1e-30f;
            c[3] = w;
        }
    }
}

#define CTHR ((CSQ / CQX) * (CSK / CKX))
#if (ID / 4) % (4 * (CTHR / CSK)) == 0
#define CKP  (CTHR / CSK)                                 /* threads that prepare one key */
#else
#define CKP  1
#endif
#define CKW  (ID / 4 / CKP)
#if CTHR < CSK || CKP > 8 || (CSK * CKP) % 32 != 0
#error "attnb: tile of the pre-filter"
#endif
// SAMPLE: the "keys" are the positions stride * x, x < Lfirst, and score[qi * ld + x] takes the integer estimate itself (no
// margin): good enough for the threshold, which is a guess anyway
template <bool SAMPLE>
__device__ __forceinline__ void ab_ctile(const uint4* __restrict__ cq, const cache_t* __restrict__ IK, const unsigned* __restrict__ T0,
                                         unsigned* __restrict__ cnt1, unsigned* __restrict__ list1, float* __restrict__ score, int nq, int Lfirst, int ld, int stride)
{
    const int k0 = (blockIdx.z * gridDim.x + blockIdx.x) * CSK, q0 = blockIdx.y * CSQ, t = threadIdx.x;
    const int Lmax = SAMPLE ? Lfirst : Lfirst + (q0 + CSQ < nq ? q0 + CSQ : nq) - 1;
    if (k0 >= Lmax) return;
    __shared__ uint4 sQ[CSQ * CQB], sK[CSK * CQC];
    __shared__ float sE[CSK], sN[CSK], sS[CSK];
    if (t < CSK * CKP) {                                 // CKP threads per key, CKW of its words each
        const int r = t / CKP, part = t - r * CKP, j = k0 + r < Lmax ? k0 + r : k0;
        const u8* kr = IK + (size_t)j * (SAMPLE ? stride : 1) * IK8STR;
        unsigned kw[CKW];
#pragma unroll
        for (int x = 0; x < CKW; x++) kw[x] = *(const unsigned*)(kr + 4 * (part * CKW + x));
        const float ks = scale_of(kr[ID4]);
        float e2 = 0.0f, n2 = 0.0f;
#pragma unroll
        for (int x = 0; x < CKW; x++) {
            unsigned w = 0u;
#pragma unroll
            for (int b = 0; b < 4; b++) {
                const float v = dec8(kw[x] >> (8 * b)) * 0.25f, z = v + CMAGIC, ri = z - CMAGIC, e = v - ri;
                e2 += e * e; n2 += ri * ri;
                w |= (__float_as_uint(z) & 255u) << (8 * b);
            }
            kw[x] = w;
        }
#pragma unroll
        for (int c = 0; c < CKW / 4; c++) sK[CSWZ(r, part * (CKW / 4) + c, CQC)] = make_uint4(kw[4 * c], kw[4 * c + 1], kw[4 * c + 2], kw[4 * c + 3]);
        for (int o = CKP / 2; o > 0; o >>= 1) { e2 += __shfl_xor_sync(0xffffffffu, e2, o); n2 += __shfl_xor_sync(0xffffffffu, n2, o); }
        if (part == 0) { sE[r] = sqrtf(e2); sN[r] = sqrtf(n2); sS[r] = 4.0f * ks; }
    }
    for (int x = t; x < CSQ * CQB; x += CTHR) {
        const int r = x / CQB, c = x - r * CQB;
        if (q0 + r < nq) sQ[CSWZ(r, c, CQB)] = cq[(size_t)(q0 + r) * CQSTR + c];
    }
    __syncthreads();
    const int tq = t / (CSK / CKX), tk = t - tq * (CSK / CKX);
    float ub[CQX][CKX], eE[CKX], eN[CKX];
#pragma unroll
    for (int b = 0; b < CKX; b++) {
        const int r = tk + (CSK / CKX) * b;
        eE[b] = sE[r]; eN[b] = sN[r];
#pragma unroll
        for (int a = 0; a < CQX; a++) ub[a][b] = 0.0f;
    }
    for (int g = 0; g < IH; g++) {
        int s[CQX][CKX];
#pragma unroll
        for (int a = 0; a < CQX; a++)
#pragma unroll
            for (int b = 0; b < CKX; b++) s[a][b] = 0x4B400000;       // the bits of CMAGIC
#pragma unroll CUNR
        for (int c = 0; c < CQC; c++) {
            uint4 q[CQX], k[CKX];
#pragma unroll
            for (int a = 0; a < CQX; a++) q[a] = sQ[CSWZ(CQX * tq + a, g * CQC + c, CQB)];
#pragma unroll
            for (int b = 0; b < CKX; b++) k[b] = sK[CSWZ(tk + (CSK / CKX) * b, c, CQC)];
#pragma unroll
            for (int a = 0; a < CQX; a++)
#pragma unroll
                for (int b = 0; b < CKX; b++)
                    s[a][b] = dp4(q[a].w, k[b].w, dp4(q[a].z, k[b].z, dp4(q[a].y, k[b].y, dp4(q[a].x, k[b].x, s[a][b]))));
        }
#pragma unroll
        for (int a = 0; a < CQX; a++) {
            const int qi = q0 + CQX * tq + a;
            const float4 cf = *(const float4*)(cq + (size_t)(qi < nq ? qi : 0) * CQSTR + CQB + g);
            const float lo = cf.w > 0.0f ? 0.0f : -3.4e38f, hi = cf.w > 0.0f ? 3.4e38f : 0.0f;
#pragma unroll
            for (int b = 0; b < CKX; b++) {
                const float x = cf.x * (__int_as_float(s[a][b]) - CMAGIC) + (SAMPLE ? 0.0f : cf.y * eE[b] + cf.z * eN[b]);
                ub[a][b] += x < lo ? lo : x > hi ? hi : x;            // a NaN stays
            }
        }
    }
#pragma unroll
    for (int a = 0; a < CQX; a++) {
        const int qi = q0 + CQX * tq + a;
        if (qi >= nq) continue;
        if (SAMPLE) {
#pragma unroll
            for (int b = 0; b < CKX; b++) {
                const int r = tk + (CSK / CKX) * b;
                if (k0 + r < Lmax) score[(size_t)qi * ld + k0 + r] = ub[a][b] * sS[r];
            }
            continue;
        }
        const unsigned k = T0[qi];
        const float th = __uint_as_float((k & 0x80000000u) ? k & 0x7FFFFFFFu : ~k);                // inverse of fkey
#pragma unroll
        for (int b = 0; b < CKX; b++) {
            const int r = tk + (CSK / CKX) * b, j = k0 + r;
            if (ub[a][b] * sS[r] < th) continue;
            if (j >= Lfirst + qi) continue;
            const unsigned n = atomicAdd(&cnt1[qi], 1u);
            if (n < CAP1) list1[(size_t)qi * CAP1 + n] = (unsigned)j;
        }
    }
}
// The same pre-filter on the tensor cores (keys of 128 dims, sm_80 or newer): only the integer sum kI.qI changes hands. One
// mma m16n8k32 adds the byte products of 16 rows x 8 keys x 32 dims to 32-bit integers, exactly (the sums stay below 2^21),
// so estimate, bound and kept positions are bit for bit those of ab_ctile. A warp owns 8 MKG keys, prepared once and held in
// registers, and walks the MSQ rows of the tile 16 at a time (their codes come through the L1 cache).
//   Fragments: lane l holds rows l / 4 and l / 4 + 8 of the 16, keys 2 (l % 4) and 2 (l % 4) + 1 of the 8 (results), and of
//   every row / key it feeds the 8 code words 8 (l % 4) .. + 7: the instruction only needs both sides to agree on the dims.
#if ID == 128 && __CUDA_ARCH__ >= 800
#define CMMA 1
#define MKEYS (8 * MKG)
__device__ __forceinline__ void mma8(int (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
template <bool SAMPLE>
__device__ __forceinline__ void ab_mtile(const uint4* __restrict__ cq, const cache_t* __restrict__ IK, const unsigned* __restrict__ T0,
                                         unsigned* __restrict__ cnt1, unsigned* __restrict__ list1, float* __restrict__ score, int nq, int Lfirst, int ld, int stride)
{
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, part = lane & 3, col = lane >> 2;
    const int kt = (blockIdx.z * gridDim.x + blockIdx.x) * (int)(blockDim.x / 32) * MKEYS, k0 = kt + warp * MKEYS, q0 = blockIdx.y * MSQ;
    const int qe = q0 + MSQ < nq ? q0 + MSQ : nq, Lmax = SAMPLE ? Lfirst : Lfirst + qe - 1;
    if (k0 >= Lmax) return;
    unsigned kw[MKG][8];
    float eE[MKG][2], eN[MKG][2], sS[MKG][2];
#pragma unroll
    for (int G = 0; G < MKG; G++) {
        const int j = k0 + 8 * G + col;
        const u8* kr = IK + (size_t)(j < Lmax ? j : k0) * (SAMPLE ? stride : 1) * IK8STR;
#pragma unroll
        for (int x = 0; x < 8; x++) kw[G][x] = *(const unsigned*)(kr + 32 * part + 4 * x);
        sS[G][0] = 4.0f * scale_of(kr[ID4]);
    }
#pragma unroll
    for (int G = 0; G < MKG; G++) {
        float e2 = 0.0f, n2 = 0.0f;
#pragma unroll
        for (int x = 0; x < 8; x++) {
            unsigned w = 0u;
#pragma unroll
            for (int b = 0; b < 4; b++) {
                const float v = dec8(kw[G][x] >> (8 * b)) * 0.25f, z = v + CMAGIC, ri = z - CMAGIC, e = v - ri;
                e2 += e * e; n2 += ri * ri;
                w |= (__float_as_uint(z) & 255u) << (8 * b);
            }
            kw[G][x] = w;
        }
        e2 += __shfl_xor_sync(0xffffffffu, e2, 2); n2 += __shfl_xor_sync(0xffffffffu, n2, 2);
        e2 += __shfl_xor_sync(0xffffffffu, e2, 1); n2 += __shfl_xor_sync(0xffffffffu, n2, 1);
        e2 = sqrtf(e2); n2 = sqrtf(n2);
        const float ks = sS[G][0];
#pragma unroll
        for (int b = 0; b < 2; b++) {
            const int from = 4 * (2 * part + b);
            eE[G][b] = __shfl_sync(0xffffffffu, e2, from); eN[G][b] = __shfl_sync(0xffffffffu, n2, from); sS[G][b] = __shfl_sync(0xffffffffu, ks, from);
        }
    }
    for (int r0 = q0; r0 < qe; r0 += 16) {
        const int qi[2] = {r0 + col, r0 + col + 8};
        const uint4* qp[2] = {cq + (size_t)(qi[0] < nq ? qi[0] : r0) * CQSTR, cq + (size_t)(qi[1] < nq ? qi[1] : r0) * CQSTR};
        float ub[2][MKG][2], bad[2] = {0.0f, 0.0f};         // bad: NaN if a bound of the row could be infinite or NaN (then everything is kept), else 0
#pragma unroll
        for (int a = 0; a < 2; a++)
#pragma unroll
            for (int G = 0; G < MKG; G++) ub[a][G][0] = ub[a][G][1] = 0.0f;
        for (int g = 0; g < IH; g++) {
            const uint4 u0 = qp[0][g * CQC + 2 * part], u1 = qp[0][g * CQC + 2 * part + 1], v0 = qp[1][g * CQC + 2 * part], v1 = qp[1][g * CQC + 2 * part + 1];
            const float4 cf[2] = {*(const float4*)&qp[0][CQB + g], *(const float4*)&qp[1][CQB + g]};
            int s[MKG][4];
#pragma unroll
            for (int G = 0; G < MKG; G++) {
#pragma unroll
                for (int i = 0; i < 4; i++) s[G][i] = 0x4B400000;
                mma8(s[G], u0.x, v0.x, u1.x, v1.x, kw[G][0], kw[G][4]);
                mma8(s[G], u0.y, v0.y, u1.y, v1.y, kw[G][1], kw[G][5]);
                mma8(s[G], u0.z, v0.z, u1.z, v1.z, kw[G][2], kw[G][6]);
                mma8(s[G], u0.w, v0.w, u1.w, v1.w, kw[G][3], kw[G][7]);
            }
#pragma unroll
            for (int a = 0; a < 2; a++) {
                const float4 c = cf[a];
                const float lo = c.w > 0.0f ? 0.0f : -3.4e38f, hi = c.w > 0.0f ? 3.4e38f : 0.0f;
                bad[a] += (fabsf(c.x) * 4194304.0f + (c.y + c.z) * 4096.0f) * 0.0f;
#pragma unroll
                for (int G = 0; G < MKG; G++)
#pragma unroll
                    for (int b = 0; b < 2; b++) {
                        const float x = c.x * (__int_as_float(s[G][2 * a + b]) - CMAGIC) + (SAMPLE ? 0.0f : c.y * eE[G][b] + c.z * eN[G][b]);
                        ub[a][G][b] += fminf(fmaxf(x, lo), hi);
                    }
            }
        }
#pragma unroll
        for (int a = 0; a < 2; a++) {
            if (qi[a] >= nq) continue;
            const unsigned k = SAMPLE ? 0u : T0[qi[a]];
            const float th = __uint_as_float((k & 0x80000000u) ? k & 0x7FFFFFFFu : ~k);
#pragma unroll
            for (int G = 0; G < MKG; G++)
#pragma unroll
                for (int b = 0; b < 2; b++) {
                    const int j = k0 + 8 * G + 2 * part + b;
                    const float v = (ub[a][G][b] + bad[a]) * sS[G][b];
                    if (SAMPLE) { if (j < Lmax) score[(size_t)qi[a] * ld + j] = v; continue; }
                    if (v < th) continue;
                    if (j >= Lfirst + qi[a]) continue;
                    const unsigned n = atomicAdd(&cnt1[qi[a]], 1u);
                    if (n < CAP1) list1[(size_t)qi[a] * CAP1 + n] = (unsigned)j;
                }
        }
    }
}
#endif
#if CMMA
#define CTILE ab_mtile
#define CBT   MTHR
#else
#define CTILE ab_ctile
#define CBT   CTHR
#endif
extern "C" __global__ void __launch_bounds__(CBT) ab_coarse(const uint4* __restrict__ cq, const cache_t* __restrict__ IK, const unsigned* __restrict__ T0,
                                                            unsigned* __restrict__ cnt1, unsigned* __restrict__ list1, int nq, int Lfirst)
{ CTILE<false>(cq, IK, T0, cnt1, list1, 0, nq, Lfirst, 0, 1); }
extern "C" __global__ void __launch_bounds__(CBT) ab_csample(const uint4* __restrict__ cq, const cache_t* __restrict__ IK, float* __restrict__ score, int nq, int ns, int ld, int stride)
{ CTILE<true>(cq, IK, 0, 0, 0, score, nq, ns, ld, stride); }

template <int L0, int O>
__device__ __forceinline__ float ab_node1(const float4* __restrict__ q, const unsigned* __restrict__ kw) {
    if constexpr (O == 8) {
        float p = 0.0f;
#pragma unroll
        for (int w = 0; w < IDW; w++) {
            const float4 v = q[L0 + 8 * w];
            const unsigned u = kw[L0 + 8 * w];
            p += dec8(u) * v.x; p += dec8(u >> 8) * v.y; p += dec8(u >> 16) * v.z; p += dec8(u >> 24) * v.w;
        }
        return p;
    } else {
        const float x = ab_node1<L0, 2 * O>(q, kw), y = ab_node1<L0 + O, 2 * O>(q, kw);
        return x + y;
    }
}
// block (c, i): entries [c AT, c AT + AT) of row i's list1
extern "C" __global__ void ab_refine(const float* __restrict__ iq, const float* __restrict__ ikw, const cache_t* __restrict__ IK, const unsigned* __restrict__ T0,
                                     const unsigned* __restrict__ cnt1, const unsigned* __restrict__ list1, unsigned* __restrict__ cnt, uint2* __restrict__ list)
{
    const int i = blockIdx.y, t = threadIdx.x, x = blockIdx.x * AT + t;
    const unsigned n1 = cnt1[i];
    if (n1 > CAP1) { if (x == 0) cnt[i] = 0xFFFFFFFFu; return; }
    if (blockIdx.x * AT >= n1) return;
    __shared__ float4 sQ[IH * ID / 4];
    for (int e = t; e < IH * ID; e += AT) ((float*)sQ)[e] = iq[(size_t)i * IH * ID + e];
    const int j = x < (int)n1 ? (int)list1[(size_t)i * CAP1 + x] : 0;
    const unsigned* kp = (const unsigned*)(IK + (size_t)j * IK8STR);
    unsigned kw[ID / 4];
#pragma unroll
    for (int w = 0; w < ID / 4; w++) kw[w] = kp[w];
    const float ks = scale_of(IK[(size_t)j * IK8STR + ID4]);
    __syncthreads();
    if (x >= (int)n1) return;
    float sc = 0.0f;
    for (int g = 0; g < IH; g++) {
        const float s = ab_node1<0, 1>(sQ + g * (ID / 4), kw);
        const float w = ikw[(size_t)i * IKSTR + ID + g] * (1.0f / sqrtf((float)(ID * IH)));
        sc += w * fmaxf(s, 0.0f);
    }
    float v = sc;
    v *= ks;
    v = v + 0.0f;
    ab_push(i, j, fkey(__float_as_uint(v)), T0, cnt, list);
}
#endif

// T0[row] = key of the R-th largest of the row's ns sample scores (R <= ns): MSB-first radix select, 4 x 8 bits.
extern "C" __global__ void ab_thr(const unsigned* __restrict__ score, unsigned* __restrict__ T0, int ns, int ld, int R)
{
    const int t = threadIdx.x;
    const unsigned* sc = score + (size_t)blockIdx.x * ld;
    __shared__ unsigned sHist[256];
    __shared__ unsigned sPrefix, sRem;
    if (t == 0) { sPrefix = 0u; sRem = (unsigned)R; }
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (t < 256) sHist[t] = 0u;
        __syncthreads();
        const unsigned prefix = sPrefix;
        for (int j = t; j < ns; j += AT) {
            const unsigned k = fkey(sc[j]);
            if (shift == 24 || (k >> (shift + 8)) == prefix) atomicAdd(&sHist[(k >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (t == 0) {
            unsigned rem = sRem;
            int b = 255;
            while (b > 0 && sHist[b] < rem) { rem -= sHist[b]; b--; }
            sPrefix = (prefix << 8) | (unsigned)b;
            sRem = rem;
        }
        __syncthreads();
    }
    if (t == 0) T0[blockIdx.x] = sPrefix;
}

// The exact top-TOPK of a row from its list (every candidate with key >= T0): positions ascending, ties to the lower
// position. If the list holds at least TOPK candidates, the TOPK-th largest key Tk of the whole context is >= T0, so every
// candidate with key >= Tk, ties included, is in the list and the selection from the list is the selection from the
// context. Fewer than TOPK, or more than CAP (some were dropped): flag = 1 and a placeholder list; the caller redoes the row.
extern "C" __global__ void ab_pick(const unsigned* __restrict__ cntp, const uint2* __restrict__ list, int* __restrict__ sel, int* __restrict__ flag)
{
    const int t = threadIdx.x, i = blockIdx.x;
    const int n = (int)(cntp[i] < 0x7fffffffu ? cntp[i] : 0x7fffffffu);
    int* out = sel + (size_t)i * TOPK;
    const bool bad = n < TOPK || n > CAP;
    if (t == 0) flag[i] = !bad ? 0 : cntp[i] == 0xFFFFFFFFu ? 2 : 1;        // 2: the pre-filter's list was too long
    if (bad) { for (int x = t; x < TOPK; x += AT) out[x] = x; return; }
    const uint2* in = list + (size_t)i * CAP;
    __shared__ unsigned sP[CAP], sK[CAP];
    __shared__ unsigned sHist[256];
    __shared__ unsigned sPrefix, sRem;
    __shared__ int s0[AT], s1[AT];
    // sort the list by position (bitonic): position << LCAP | place in the list
    int N = 2;
    while (N < n) N <<= 1;
    for (int x = t; x < N; x += AT) sP[x] = x < n ? (in[x].x << LCAP) | (unsigned)x : 0xffffffffu;
    __syncthreads();
    for (int k = 2; k <= N; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1) {
            const bool first = j == (k >> 1);
            for (int x = t; x < N / 2; x += AT) {
                const int lo = ((x & ~(j - 1)) << 1) | (x & (j - 1));
                const int hi = first ? (lo ^ (k - 1)) : lo + j;
                const unsigned a = sP[lo], b = sP[hi];
                if (a > b) { sP[lo] = b; sP[hi] = a; }
            }
            __syncthreads();
        }
    for (int x = t; x < n; x += AT) sK[x] = in[sP[x] & (CAP - 1)].y;
    // key Tk of the TOPK-th largest and how many candidates with that key are taken
    if (t == 0) { sPrefix = 0u; sRem = (unsigned)TOPK; }
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (t < 256) sHist[t] = 0u;
        __syncthreads();
        const unsigned prefix = sPrefix;
        for (int x = t; x < n; x += AT) {
            const unsigned k = sK[x];
            if (shift == 24 || (k >> (shift + 8)) == prefix) atomicAdd(&sHist[(k >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (t == 0) {
            unsigned rem = sRem;
            int b = 255;
            while (b > 0 && sHist[b] < rem) { rem -= sHist[b]; b--; }
            sPrefix = (prefix << 8) | (unsigned)b;
            sRem = rem;
        }
        __syncthreads();
    }
    const unsigned Tk = sPrefix;
    const int rem = (int)sRem;
    const int per = (n + AT - 1) / AT;
    const int a = (t * per < n) ? t * per : n, b = (a + per < n) ? a + per : n;
    int ne = 0;
    for (int x = a; x < b; x++) ne += sK[x] == Tk ? 1 : 0;
    const int eb = bscan(ne, s0, s1, false);
    int ns = 0, er = eb;
    for (int x = a; x < b; x++) {
        if (sK[x] > Tk) ns++;
        else if (sK[x] == Tk) { if (er < rem) ns++; er++; }
    }
    int w = bscan(ns, s0, s1, false);
    er = eb;
    for (int x = a; x < b; x++) {
        bool take = sK[x] > Tk;
        if (sK[x] == Tk) { take = er < rem; er++; }
        if (take) out[w++] = (int)(sP[x] >> LCAP);
    }
}

// Level-1 histogram (key >> 21) of the scores of pass row i over the candidates [c*SJ, c*SJ+SJ) < L = Lfirst + i.
extern "C" __global__ void ab_hist1(const float* __restrict__ score, unsigned* __restrict__ hist, int Lfirst, int ld, int SJ)
{
    const int i = blockIdx.y, c = blockIdx.x, t = threadIdx.x;
    const int L = Lfirst + i;
    const int j0 = c * SJ;
    if (j0 >= L) return;
    const int cnt = (L - j0 < SJ) ? L - j0 : SJ;
    __shared__ unsigned sHist[NB];
    for (int b = t; b < NB; b += AT) sHist[b] = 0u;
    __syncthreads();
    const unsigned* sc = (const unsigned*)(score + (size_t)i * ld) + j0;
    for (int jj = t; jj < cnt; jj += AT) atomicAdd(&sHist[fkey(sc[jj]) >> 21], 1u);
    __syncthreads();
    unsigned* H = hist + (size_t)i * 3 * NB;
    for (int b = t; b < NB; b += AT) { const unsigned v = sHist[b]; if (v) atomicAdd(&H[b], v); }
}

// FP8 indexer query of one row (block = AT threads): exactly attn_score's in-place quantisation of its shared copy.
extern "C" __global__ void ab_q8(const float* __restrict__ iq, float* __restrict__ out)
{
    __shared__ float sRedQ[NWARP];
    const int t = threadIdx.x;
    const float* src = iq + (size_t)blockIdx.x * IH * ID;
    float* dst = out + (size_t)blockIdx.x * IH * ID;
    for (int g = 0; g < IH; g++) {
        float m = 0.0f;
        for (int d = t; d < ID; d += AT) m = fmaxf(m, fabsf(src[g * ID + d]));
        m = bmax(m, sRedQ);
        const unsigned sb = scale_byte(m);
        const float inv = scale_inv(sb), sc = scale_of(sb);
        for (int d = t; d < ID; d += AT) dst[g * ID + d] = dec8(fq8(src[g * ID + d], inv)) * sc;
    }
}

// attn_step's J for a row attending n rows with B = 1
__device__ __forceinline__ int ab_J(int n, int ntarget) {
    int J = ((n + ntarget - 1) / ntarget + 7) / 8 * 8;
    if (J < 8) J = 8;
    if (J > JMAX) J = JMAX;
    return J;
}

// Block (c, i): batch row r = row0 + i (position pos0 + r), its c-th block of J context rows; through its index list
// sel + (r - sel_row0) * TOPK when its context exceeds TOPK. Body = attn_part (cache rows only).
extern "C" __global__ void ab_part(const float* __restrict__ qkv, const cache_t* __restrict__ K, const cache_t* __restrict__ V,
                                   const int* __restrict__ sel, float* __restrict__ part,
                                   int pos0, int row0, int sel_row0, int ntarget)
{
    const int i = blockIdx.y, c = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rb = row0 + i;
    const int L = pos0 + rb + 1;
    const int n = L < TOPK ? L : TOPK;
    const int J = ab_J(n, ntarget);
    const int nblk = (n + J - 1) / J;
    if (c >= nblk) return;
    const int* srow = L > TOPK ? sel + (size_t)(rb - sel_row0) * TOPK : 0;
    const int j0 = c * J;
    const int cnt = (n - j0 < J) ? n - j0 : J;
    __shared__ float sLg[NH * JMAX];
    __shared__ int sRow[JMAX];
    const float* qrow = qkv + (size_t)rb * QSTR;
#undef QV
#if QSH
    __shared__ float sQ[NH * HD];
    for (int x = t; x < NH * HD; x += AT) sQ[x] = qrow[x];
#define QV(h, d) sQ[(h) * HD + (d)]
#else
#define QV(h, d) qrow[(h) * HD + (d)]
#endif
    for (int jj = t; jj < cnt; jj += AT) sRow[jj] = srow ? srow[j0 + jj] : j0 + jj;
    __syncthreads();

    const float scale = 1.0f / sqrtf((float)HD);
    for (int jj = warp; jj < cnt; jj += NWARP) {
        const int r = sRow[jj];
        float kv[DPL];
#if FP8
        const u8* rp = K + (size_t)r * KVSTR;
        for (int w = 0; w < DPL / 4; w++) {
            const int x = lane + 32 * w;
            unsigned cw = 0u;
            float sc = 0.0f;
            if (4 * x < HD4) { cw = *(const unsigned*)(rp + 4 * x); sc = scale_of(rp[2 * HD4 + w]); }
            for (int b = 0; b < 4; b++) kv[4 * w + b] = dec8(cw >> (8 * b)) * sc;
        }
#else
        const float* kr = K + (size_t)r * HD;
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

    for (int d = t; d < HD; d += AT) {
        float acc[NH];
        for (int h = 0; h < NH; h++) acc[h] = 0.0f;
        for (int jj = 0; jj < cnt; jj++) {
            const int r = sRow[jj];
#if FP8
            const u8* rp = K + (size_t)r * KVSTR;
            const float v = dec8(rp[HD4 + d]) * scale_of(rp[2 * HD4 + NG + (d >> 7)]);
#else
            const float v = V[(size_t)r * HD + d];
#endif
            for (int h = 0; h < NH; h++) acc[h] += sLg[h * JMAX + jj] * v;
        }
        for (int h = 0; h < NH; h++) P[2 * NH + h * HD + d] = acc[h];
    }
}

// ---- ab_part by tiles (FP8 caches, head_dim a multiple of 128, heads a multiple of 8): the same values, bit for bit.
//   logits : attn_part's lane l sums its dims KDIM(l, e) in order, then wsum adds the 32 partials as a butterfly
//            (xor 16, 8, 4, 2, 1). Here 4 threads share a tile of 4 heads x 4 context rows; thread `sid` evaluates
//            R(sid, 4) = the subtree of the lanes sid + 4k depth-first (R(l, 16) = P(l) + P(l + 16), R(l, o) = R(l, 2o) +
//            R(l + o, 2o)), and two shuffles (xor 2, xor 1) finish the tree. fp32 addition is commutative: same sums.
//   softmax: attn_part's code (one warp per head, lane = jj mod 32).
//   acc    : one chain per (head, dim) over the block's rows in order, as attn_part; a thread owns 8 heads x 4 dims.
//   K, then V, of the block's rows are decoded once into shared memory; the query is read through the L1 cache.
#if FP8 && (HD % 128) == 0 && (NH % 8) == 0 && (JMAX % 4) == 0 && JMAX * HD <= 8192
#define PART8 1
#define P8T  (NH * JMAX / 4)                             /* threads: NH/4 head groups x JMAX/4 row groups x 4 */
#define P8N  ((JMAX * (HD / 4) + P8T - 1) / P8T)         /* float4 chunks a thread decodes */
#define HDC  (HD / 4)                                    /* float4 chunks of a row */
#define P8SW(r, c) ((r) * HDC + ((c) ^ ((r) & 7)))
#if HD == 256 && NH == 16 && JMAX == 32
#define PART16 1                                         /* ab_part16 below takes its place */
#else
template <int O>
__device__ __forceinline__ void p8_node(const float4* __restrict__ q, const float4* __restrict__ sX, int rg, int l, float (&p)[4][4]) {
    if constexpr (O == 32) {
#pragma unroll
        for (int a = 0; a < 4; a++)
#pragma unroll
            for (int b = 0; b < 4; b++) p[a][b] = 0.0f;
#pragma unroll
        for (int w = 0; w < HD / 128; w++) {
            const int c = l + 32 * w;
            float4 qv[4];
#pragma unroll
            for (int a = 0; a < 4; a++) qv[a] = q[a * HDC + c];
#pragma unroll
            for (int b = 0; b < 4; b++) {
                const float4 k = sX[P8SW(rg + (JMAX / 4) * b, c)];
#pragma unroll
                for (int a = 0; a < 4; a++) { p[a][b] += k.x * qv[a].x; p[a][b] += k.y * qv[a].y; p[a][b] += k.z * qv[a].z; p[a][b] += k.w * qv[a].w; }
            }
        }
    } else {
        float y[4][4];
        p8_node<2 * O>(q, sX, rg, l, p);
        p8_node<2 * O>(q, sX, rg, l + O, y);
#pragma unroll
        for (int a = 0; a < 4; a++)
#pragma unroll
            for (int b = 0; b < 4; b++) p[a][b] += y[a][b];
    }
}
extern "C" __global__ void __launch_bounds__(P8T) ab_part8(const float* __restrict__ qkv, const cache_t* __restrict__ K, const cache_t* __restrict__ V,
                                    const int* __restrict__ sel, float* __restrict__ part,
                                    int pos0, int row0, int sel_row0, int ntarget)
{
    const int i = blockIdx.y, c = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rb = row0 + i;
    const int L = pos0 + rb + 1;
    const int n = L < TOPK ? L : TOPK;
    const int J = ab_J(n, ntarget);
    const int nblk = (n + J - 1) / J;
    if (c >= nblk) return;
    const int* srow = L > TOPK ? sel + (size_t)(rb - sel_row0) * TOPK : 0;
    const int j0 = c * J;
    const int cnt = (n - j0 < J) ? n - j0 : J;
    __shared__ float4 sX[JMAX * HDC];
    __shared__ float4 sLg4[JMAX * NH / 4];               // [jj][h] logits, then weights
    float* sLg = (float*)sLg4;
    // every word and scale byte of K and V this thread decodes is requested at once: the rows lie anywhere in the cache,
    // so the block waits for the memory latency once
    unsigned kw[P8N], vw[P8N], ks[P8N], vs[P8N];
#pragma unroll
    for (int e = 0; e < P8N; e++) {
        const int x = t + P8T * e, jj = x / HDC, ch = x - jj * HDC;
        const int jr = jj < cnt ? jj : 0, cr = jj < JMAX ? ch : 0;
        const u8* rp = K + (size_t)(srow ? srow[j0 + jr] : j0 + jr) * KVSTR;
        kw[e] = *(const unsigned*)(rp + 4 * cr);
        vw[e] = *(const unsigned*)(rp + HD4 + 4 * cr);
#if NG == 2
        const unsigned sw = *(const unsigned*)(rp + 2 * HD4);    // K, K, V, V
        ks[e] = sw >> (8 * (cr >> 5));
        vs[e] = 0u;
#else
        ks[e] = rp[2 * HD4 + (cr >> 5)];
        vs[e] = rp[2 * HD4 + NG + (cr >> 5)];
#endif
    }
#define P8_FILL(W, S) \
    _Pragma("unroll") for (int e = 0; e < P8N; e++) { \
        const int x = t + P8T * e, jj = x / HDC, ch = x - jj * HDC; \
        if (jj < JMAX) { \
            const float sc = jj < cnt ? scale_of((S) & 255u) : 0.0f; \
            sX[P8SW(jj, ch)] = make_float4(dec8(W[e]) * sc, dec8(W[e] >> 8) * sc, dec8(W[e] >> 16) * sc, dec8(W[e] >> 24) * sc); \
        } \
    }
    P8_FILL(kw, ks[e])
    __syncthreads();
    {
        const float scale = 1.0f / sqrtf((float)HD);
        const int sid = t & 3, g = t >> 2, hg = g / (JMAX / 4), rg = g - hg * (JMAX / 4);
        float s[4][4];
        p8_node<4>((const float4*)(qkv + (size_t)rb * QSTR) + 4 * hg * HDC, sX, rg, sid, s);
#pragma unroll
        for (int a = 0; a < 4; a++)
#pragma unroll
            for (int b = 0; b < 4; b++) {
                float v = s[a][b];
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                if (sid == a) sLg[(rg + (JMAX / 4) * b) * NH + 4 * hg + a] = v * scale;
            }
    }
    __syncthreads();
#if NG == 2
    P8_FILL(vw, ks[e] >> 16)
#else
    P8_FILL(vw, vs[e])
#endif
    float* P = part + ((size_t)i * NBLKMAX + c) * PSTR;
    for (int h = warp; h < NH; h += P8T / 32) {
        float m = -3.0e38f;
        for (int jj = lane; jj < cnt; jj += 32) m = fmaxf(m, sLg[jj * NH + h]);
        m = wmax(m);
        float s = 0.0f;
        for (int jj = lane; jj < cnt; jj += 32) {
            const float w = expf(sLg[jj * NH + h] - m);
            sLg[jj * NH + h] = w;
            s += w;
        }
        s = wsum(s);
        if (lane == 0) { P[h] = m; P[NH + h] = s; }
    }
    __syncthreads();
    for (int x = t; x < (NH / 8) * HDC; x += P8T) {
        const int hg = x / HDC, ch = x - hg * HDC;
        float4 acc[8];
#pragma unroll
        for (int h = 0; h < 8; h++) acc[h] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int jj = 0; jj < cnt; jj++) {
            const float4 v = sX[P8SW(jj, ch)];
            const float4 w0 = *(sLg4 + jj * (NH / 4) + 2 * hg), w1 = sLg4[jj * (NH / 4) + 2 * hg + 1];
#define P8_ACC(h, wt) acc[h].x += wt * v.x; acc[h].y += wt * v.y; acc[h].z += wt * v.z; acc[h].w += wt * v.w;
            P8_ACC(0, w0.x) P8_ACC(1, w0.y) P8_ACC(2, w0.z) P8_ACC(3, w0.w)
            P8_ACC(4, w1.x) P8_ACC(5, w1.y) P8_ACC(6, w1.z) P8_ACC(7, w1.w)
#undef P8_ACC
        }
#pragma unroll
        for (int h = 0; h < 8; h++) *(float4*)(P + 2 * NH + (8 * hg + h) * HD + 4 * ch) = acc[h];
    }
}
#endif
#endif

// ---- ab_part8 for the model's shape (16 heads x 256 dims, blocks of 32 rows): same values, bit for bit, 1.8 times faster.
//   A thread block is 256 threads = 4 groups of 8 context rows x 4 groups of 4 heads x 16; two blocks fit an SM (shared memory),
//   so at most 128 registers per thread (more = one block per SM).
//   logits : thread `sid` keeps the 4 x 32 query values of the lanes sid and sid + 16 in registers and reads only keys. Its
//            R(sid, 16) = P(sid) + P(sid + 16) of 16 (row, head) pairs go through the rest of attn_part's butterfly (xor 8, 4, 2, 1)
//            by halves: each step sends the pairs the partner will own, so 15 shuffles do the work of 64. Commuted sums only.
//   acc    : 4 heads x 4 dims per thread, one chain over the rows.
//   prefetch: the rows that the block two batch rows further will read are requested from the L2 cache in advance.
#if PART16
// four E4M3 bytes -> fp32 x (sc256 / 256). The fields of the byte moved to the fields of a half give the value / 256, subnormal
// codes included, and the conversion is exact. (sc256 = 256 x scale is finite for every row whose largest value is below 2.9e38.)
__device__ __forceinline__ float half_of(unsigned x) { const unsigned short u = (unsigned short)x; float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(u)); return f; }
__device__ __forceinline__ float4 dec8x4(unsigned w, float sc256) {
    const unsigned a = ((w << 7) & 0x3F803F80u) | ((w << 8) & 0x80008000u), b = ((w >> 1) & 0x3F803F80u) | (w & 0x80008000u);
    return make_float4(half_of(a) * sc256, half_of(b) * sc256, half_of(a >> 16) * sc256, half_of(b >> 16) * sc256);
}
#define P16_FILL(W, SH) \
    _Pragma("unroll") for (int e = 0; e < 8; e++) { \
        const int jj = 4 * e + rq; \
        sX[jj * HDC + ch] = dec8x4(W[e], jj < cnt ? scale_of((sw[e] >> (SH)) & 255u) * 256.0f : 0.0f); \
    }
extern "C" __global__ void __launch_bounds__(256, 2) ab_part16(const float* __restrict__ qkv, const cache_t* __restrict__ K, const cache_t* __restrict__ V,
                                    const int* __restrict__ sel, float* __restrict__ part,
                                    int pos0, int row0, int sel_row0, int ntarget)
{
    const int i = blockIdx.y, c = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rb = row0 + i;
    const int L = pos0 + rb + 1;
    const int n = L < TOPK ? L : TOPK;
    const int J = ab_J(n, ntarget);
    const int nblk = (n + J - 1) / J;
    if (c >= nblk) return;
    const int* srow = L > TOPK ? sel + (size_t)(rb - sel_row0) * TOPK : 0;
    const int j0 = c * J;
    const int cnt = (n - j0 < J) ? n - j0 : J;
    __shared__ float4 sX[JMAX * HDC];
    __shared__ float4 sLg4[JMAX * NH / 4];               // [jj][h] logits, then weights
    float* sLg = (float*)sLg4;
    const int ch = t & 63, rq = t >> 6, sid = t & 15, hg = (t >> 4) & 3;
    unsigned kw[8], vw[8], sw[8];                        // words of K and V, their scale bytes in bits 0..7 and 16..23
#pragma unroll
    for (int e = 0; e < 8; e++) {
        const int jj = 4 * e + rq, jr = j0 + (jj < cnt ? jj : 0);
        const u8* rp = K + (size_t)(srow ? srow[jr] : jr) * KVSTR;
        kw[e] = *(const unsigned*)(rp + 4 * ch);
        vw[e] = *(const unsigned*)(rp + HD4 + 4 * ch);
        sw[e] = *(const unsigned*)(rp + 2 * HD4) >> (8 * (ch >> 5));
    }
    if (srow && i + 2 < (int)gridDim.y && t < 160) {     // a row = 516 bytes = 5 lines
        const u8* rp = K + (size_t)srow[2 * TOPK + j0 + lane] * KVSTR + (warp < 4 ? warp * 128 : KVSTR - 4);
        asm volatile("prefetch.global.L2 [%0];" :: "l"(rp));
    }
    float4 q[4][4];                                      // [head][chunk sid + 16 x]
    const float4* qp = (const float4*)(qkv + (size_t)rb * QSTR) + 4 * hg * HDC + sid;
#pragma unroll
    for (int a = 0; a < 4; a++)
#pragma unroll
        for (int x = 0; x < 4; x++) q[a][x] = qp[a * HDC + 16 * x];
    P16_FILL(kw, 0)
    __syncthreads();
    const float scale = 1.0f / sqrtf((float)HD);
    float lg[2];
#pragma unroll
    for (int y = 0; y < 2; y++) {
        float z[16];
#pragma unroll
        for (int b = 0; b < 4; b++) {
            const float4* kp = sX + (8 * rq + 4 * y + b) * HDC + sid;
#pragma unroll
            for (int a = 0; a < 4; a++) z[4 * b + a] = 0.0f;
            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#define P16_LANE(S, X) \
    _Pragma("unroll") for (int w = 0; w < 2; w++) { \
        const float4 k = kp[16 * (X) + 32 * w]; \
        _Pragma("unroll") for (int a = 0; a < 4; a++) { const float4 u = q[a][(X) + 2 * w]; S += k.x * u.x; S += k.y * u.y; S += k.z * u.z; S += k.w * u.w; } \
    }
            P16_LANE(z[4 * b + a], 0)
            P16_LANE(s[a], 1)
#pragma unroll
            for (int a = 0; a < 4; a++) z[4 * b + a] = z[4 * b + a] + s[a];
        }
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            const bool up = (sid & o) != 0;
#pragma unroll
            for (int x = 0; x < o; x++) {
                const float s = up ? z[x] : z[x + o], k = up ? z[x + o] : z[x];
                z[x] = k + __shfl_xor_sync(0xffffffffu, s, o);
            }
        }
        lg[y] = z[0] * scale;
    }
#pragma unroll
    for (int y = 0; y < 2; y++) sLg[(8 * rq + 4 * y + (sid >> 2)) * NH + 4 * hg + (sid & 3)] = lg[y];
    __syncthreads();
    P16_FILL(vw, 16)
    float* P = part + ((size_t)i * NBLKMAX + c) * PSTR;
    {                                                    // softmax as attn_part, two heads per warp
        float x[2], s[2];
#pragma unroll
        for (int y = 0; y < 2; y++) x[y] = s[y] = lane < cnt ? sLg[lane * NH + warp + 8 * y] : -3.0e38f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
#pragma unroll
            for (int y = 0; y < 2; y++) s[y] = fmaxf(s[y], __shfl_xor_sync(0xffffffffu, s[y], o));
#pragma unroll
        for (int y = 0; y < 2; y++) {
            if (lane == 0) P[warp + 8 * y] = s[y];
            x[y] = lane < cnt ? expf(x[y] - s[y]) : 0.0f;
            if (lane < cnt) sLg[lane * NH + warp + 8 * y] = x[y];
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
#pragma unroll
            for (int y = 0; y < 2; y++) x[y] += __shfl_xor_sync(0xffffffffu, x[y], o);
#pragma unroll
        for (int y = 0; y < 2; y++) if (lane == 0) P[NH + warp + 8 * y] = x[y];
    }
    __syncthreads();
    float4 acc[4];
#pragma unroll
    for (int h = 0; h < 4; h++) acc[h] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll 4
    for (int jj = 0; jj < cnt; jj++) {
        const float4 v = sX[jj * HDC + ch], w = sLg4[jj * (NH / 4) + rq];
#define P16_ACC(h, wt) acc[h].x += wt * v.x; acc[h].y += wt * v.y; acc[h].z += wt * v.z; acc[h].w += wt * v.w;
        P16_ACC(0, w.x) P16_ACC(1, w.y) P16_ACC(2, w.z) P16_ACC(3, w.w)
    }
#pragma unroll
    for (int h = 0; h < 4; h++) *(float4*)(P + 2 * NH + (4 * rq + h) * HD + 4 * ch) = acc[h];
}
#endif

// Block (h, i): attn_comb for batch row row0 + i with its own J.
extern "C" __global__ void ab_comb(const float* __restrict__ part, float* __restrict__ o, int pos0, int row0, int ntarget)
{
    const int h = blockIdx.x, i = blockIdx.y, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rb = row0 + i;
    const int L = pos0 + rb + 1;
    const int n = L < TOPK ? L : TOPK;
    const int J = ab_J(n, ntarget);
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
        o[(size_t)rb * NH * HD + h * HD + d] = acc * inv;
    }
}
)CUDA";

// ---------------------------------------------------------------------------------------------- host side
static const int AT_THREADS = 256;      // AT of attn.cpp (every kernel but the score tiles)
static const int HIST_BINS = 2048;      // NB of attn.cpp
static const int SBMAX_ = 256;          // SBMAX of attn.cpp (scoring / selection blocks per row)

static int lcap_of(int cap) { int l = 0; while ((1 << l) < cap) l++; return l; }
static const int KEY_CHUNK_ = 131072;   // keys of one chunk of the score tiles (17 MB of FP8 keys)
// default AttbOpts::fused_from. Measured, scores + selection, us per token and layer, plain / fused: 1.4 / 2.0 at 16,384,
// 6.2 / 5.1 at 65,536, 109 / 68 at 1,048,576.
static const int FUSED_FROM_ = 32768;
// integer pre-filter: tile of CSQ_ rows x CSK_ keys, a thread owns CQX_ x CKX_ pairs; positions kept per row (CAP1), in CAP
static const int CSQ_ = 64, CSK_ = 64, CQX_ = 4, CKX_ = 4, CUNR_ = 1, CAP1_X_ = 4;
// its tile on the tensor cores (ab_mtile): MWARPS_ warps x 8 MKG_ keys by MSQ_ rows. Bench at 1,000,000 keys, us per row: 6.2, against
// 18.9 with ab_ctile; 6.4 with 32 keys per warp, 7.6 with 8 warps, 7.1 with 64 rows, 6.5 with 256
static const int MKG_ = 2, MWARPS_ = 4, MSQ_ = 128;
static const int COARSE_FROM_ = 40960;  // default AttbOpts::coarse_from (measured: 4.3 against 3.0 us per token and layer at 65,536, about equal at 40,000)

struct AbMod {
    Fn append = nullptr, sel_hist = nullptr, sel_count = nullptr, sel_write = nullptr;
    Fn score = nullptr, hist1 = nullptr, q8 = nullptr, part = nullptr, comb = nullptr;
    Fn sample = nullptr, thr = nullptr, emit = nullptr, pick = nullptr;
    Fn cq = nullptr, csample = nullptr, coarse = nullptr, refine = nullptr;   // integer pre-filter (null: this shape has none)
    std::map<const AttCore*, int> skip1; // calls left without the pre-filter after one where it kept too much (speed only)
    std::map<const AttCore*, int> skip; // calls left on the plain search after one with many redone rows (speed only)
    int csq = CSQ_, csk = CSK_, cthr = (CSQ_ / CQX_) * (CSK_ / CKX_);         // rows, keys and threads of its tile
    int cap = 0;                        // CAP of the fused search (0: this shape has none)
    int part_thr = 256;                 // threads per block of `part` (ab_part, or ab_part8 / ab_part16 where the shape allows it)
    int sq = 0, sk = 0, athr = 0;
    int jmax = 0, nblkmax = 0, ntarget = 0;
    // scratch
    dptr dscore = 0, dsel = 0, dhist = 0, dst = 0, dcnt = 0, dq8 = 0, dpart = 0, dflag = 0;
    size_t score_bytes = 0;
    int qmax = 0, prows = 0, nflag = 0;
};

static std::map<std::string, AbMod*>& mods() { static std::map<std::string, AbMod*> m; return m; }
static AttbProfile* g_prof = nullptr;
static dptr g_cap = 0;
static dptr g_cap_sc = 0;
static int g_cap_stride = 0;

void attnb_set_profile(AttbProfile* p) { g_prof = p; }
void attnb_dbg_capture_sel(dptr dst) { g_cap = dst; }
void attnb_dbg_capture_scores(dptr dst, int stride) { g_cap_sc = dst; g_cap_stride = stride; }

static int def_int(const std::vector<std::string>& defs, const char* name) {
    const std::string pre = std::string(name) + "=";
    for (auto& s : defs) if (s.compare(0, pre.size(), pre) == 0) return atoi(s.c_str() + pre.size());
    die("attnb: define %s missing from attn_kernel_defines", name);
}

// permuted row length (floats) of the score tiles, as the kernel computes it
static int perm_row(const AttDims& d, bool fp8) {
    int nl, ne;
    const int id4 = (d.idx_dim + 3) / 4 * 4;
    if (fp8 && d.idx_dim % 32 == 0 && d.idx_heads * d.idx_dim <= 512) { nl = 8; ne = d.idx_dim / 32 * 4; }
    else if (fp8) { nl = 32; ne = 4 * ((id4 / 4 + 31) / 32); }
    else { nl = 32; ne = (d.idx_dim + 31) / 32; }
    return nl * ((ne + 3) / 4 * 4);
}

static AbMod* get_mod(AttCore* a) {
    side_wait();
    const AttDims& d = attn_dims(a);
    std::vector<std::string> defs = attn_kernel_defines(a);
    // score tile: SQ queries x SK keys, (SQ + SK) * RL * 4 bytes of shared memory <= 48 KB
    const int rl = perm_row(d, attn_opts(a).fp8);
    int sq = 32, sk = 64;
    while (sq > 4 && (size_t)(sq + sk) * rl * 4 > 49152) { sq /= 2; sk /= 2; }
    if ((size_t)(sq + sk) * rl * 4 > 49152) die("attnb: indexer key of %d values (permuted %d) too large for the score tiles", d.idx_dim, rl);
    defs.push_back(strf("SQ=%d", sq));
    defs.push_back(strf("SK=%d", sk));
    // lists of the fused search: 2 x idx_topk entries, a power of two; position << LCAP must fit 32 bits for every position
    int lcap = 1;
    while ((1 << lcap) < 2 * d.idx_topk) lcap++;
    const bool fused = lcap <= 12;
    if (!fused) lcap = 12;
    defs.push_back(strf("LCAP=%d", lcap));
    defs.push_back(strf("CAP=%d", 1 << lcap));
    defs.push_back(strf("CAP1=%d", CAP1_X_ << lcap));
    defs.push_back(strf("CSQ=%d", CSQ_)); defs.push_back(strf("CSK=%d", CSK_));
    defs.push_back(strf("CQX=%d", CQX_)); defs.push_back(strf("CKX=%d", CKX_)); defs.push_back(strf("CUNR=%d", CUNR_));
    defs.push_back(strf("MKG=%d", MKG_)); defs.push_back(strf("MSQ=%d", MSQ_)); defs.push_back(strf("MTHR=%d", 32 * MWARPS_));
    std::string key;
    for (auto& s : defs) key += s + ";";
    static std::mutex mu;                        // attnb_load may run on another thread
    std::lock_guard<std::mutex> lk(mu);
    auto& m = mods();
    auto it = m.find(key);
    if (it != m.end()) return it->second;
    AbMod* s = new AbMod;
    const std::string src = attn_kernel_source() + ATTB_SRC;
    Module* mod = compile("attnb", src.c_str(), defs);
    s->append = function(mod, "attn_append");
    s->sel_hist = function(mod, "attn_sel_hist");
    s->sel_count = function(mod, "attn_sel_count");
    s->sel_write = function(mod, "attn_sel_write");
    s->score = function(mod, "ab_score");
    s->hist1 = function(mod, "ab_hist1");
    s->q8 = function(mod, "ab_q8");
    s->sample = function(mod, "ab_sample");
    s->thr = function(mod, "ab_thr");
    s->emit = function(mod, "ab_emit");
    s->pick = function(mod, "ab_pick");
    s->cap = fused ? 1 << lcap : 0;
    // the condition of COARSE in the source above
    if (fused && attn_opts(a).fp8 && d.idx_dim % 32 == 0 && d.idx_heads * d.idx_dim <= 512 && d.idx_dim <= 256 &&
        d.idx_heads * d.idx_dim * CSQ_ + d.idx_dim * CSK_ <= 45056) {
        s->cq = function(mod, "ab_cq");
        s->csample = function(mod, "ab_csample");
        s->coarse = function(mod, "ab_coarse");
        s->refine = function(mod, "ab_refine");
        if (d.idx_dim == 128 && arch() >= 80) { s->csq = MSQ_; s->csk = 8 * MKG_ * MWARPS_; s->cthr = 32 * MWARPS_; }     // the condition of CMMA
    }
    s->part = function(mod, "ab_part");
    s->comb = function(mod, "ab_comb");
    s->sq = sq; s->sk = sk; s->athr = (sq / 4) * (sk / 4);
    attn_part_geometry(a, &s->jmax, &s->nblkmax, &s->ntarget);
    // the condition of PART8 in the source above
    if (attn_opts(a).fp8 && d.head_dim % 128 == 0 && d.heads % 8 == 0 && s->jmax % 4 == 0 && s->jmax * d.head_dim <= 8192) {
        const bool p16 = d.head_dim == 256 && d.heads == 16 && s->jmax == 32;             // PART16
        s->part = function(mod, p16 ? "ab_part16" : "ab_part8");
        s->part_thr = p16 ? 256 : d.heads * s->jmax / 4;
    }
    if (def_int(defs, "AT") != AT_THREADS || def_int(defs, "SBMAX") != SBMAX_) die("attnb: attn.cpp's AT / SBMAX changed");
    m[key] = s;
    return s;
}

void attnb_load(AttCore* a) { get_mod(a); }

static size_t pstr_floats(const AttDims& d) { return 2 * (size_t)d.heads + (size_t)d.heads * d.head_dim; }

// automatic score budget (AttbOpts::score_bytes == 0): one tile of 32 query rows over the whole window, at least the
// 32 MB of the fixed default it replaced (so every window up to 262,144 tokens keeps exactly the old pass sizes)
static const size_t SCORE_MIN_ = (size_t)32 << 20;
size_t attnb_score_budget(const AttCore* a, const AttbOpts& o) {
    if (o.score_bytes) return o.score_bytes;
    return std::max(SCORE_MIN_, (size_t)128 * (size_t)attn_max_ctx(a));
}

static size_t scratch_bytes(const AttDims& d, int nblkmax, const AttbOpts& o, size_t score_bytes) {
    const size_t q = (size_t)o.max_pass_rows;
    return score_bytes + q * d.idx_topk * 4 + q * 3 * HIST_BINS * 4 + q * 8 * 4 + q * SBMAX_ * 2 * 4 +
           q * d.iq_cols() * 4 + (size_t)o.part_rows * nblkmax * pstr_floats(d) * 4;
}

size_t attnb_scratch_bytes(const AttCore* a, const AttbOpts& o) {
    int jmax, nblkmax, nt;
    attn_part_geometry(a, &jmax, &nblkmax, &nt);
    return scratch_bytes(attn_dims(a), nblkmax, o, attnb_score_budget(a, o));
}

static void free_scratch(AbMod* s) {
    if (s->dpart) sync();     // kernels of an earlier attn_prefill may still be queued on the scratch (the header promises the wait)
    for (dptr* p : {&s->dscore, &s->dsel, &s->dhist, &s->dst, &s->dcnt, &s->dq8, &s->dpart, &s->dflag})
        if (*p) { release(*p); *p = 0; }
    s->score_bytes = 0; s->qmax = 0; s->prows = 0; s->nflag = 0;
}

void attnb_release_scratch() {
    for (auto& kv : mods()) free_scratch(kv.second);
}

static void ensure_scratch(AbMod* s, const AttDims& d, const AttbOpts& o, size_t score_bytes) {
    if (s->dpart && s->score_bytes >= score_bytes && s->qmax >= o.max_pass_rows && s->prows >= o.part_rows) return;
    const size_t sb = std::max(s->score_bytes, score_bytes);
    const int qm = std::max(s->qmax, o.max_pass_rows), pr = std::max(s->prows, o.part_rows);
    free_scratch(s);
    const size_t q = (size_t)qm;
    s->dscore = alloc(sb);
    s->dsel = alloc_n<i32>(q * d.idx_topk);
    s->dhist = alloc_n<u32>(q * 3 * HIST_BINS);
    s->dst = alloc_n<u32>(q * 8);
    s->dcnt = alloc_n<i32>(q * SBMAX_ * 2);
    s->dq8 = alloc_n<f32>(q * d.iq_cols());
    s->dpart = alloc_n<f32>((size_t)pr * s->nblkmax * pstr_floats(d));
    s->score_bytes = sb; s->qmax = qm; s->prows = pr;
}

// ---- profiling
struct Prof {
    std::vector<Event> pool;
    std::vector<std::pair<int, std::pair<Event, Event>>> marks;
    size_t used = 0;
    Event get() {
        if (used == pool.size()) pool.push_back(event_create(false, true));
        return pool[used++];
    }
};
static Prof g_p;
struct Phase {
    int ph;
    Event e1 = nullptr;
    explicit Phase(int p) : ph(p) {
        if (!g_prof) return;
        Event e0 = g_p.get();
        e1 = g_p.get();
        record(e0);
        g_p.marks.push_back({ph, {e0, e1}});
    }
    ~Phase() { if (g_prof) record(e1); }
};

static void lnch(Fn f, u32 gx, u32 gy, u32 bx, void** args) {
    launch(f, gx, gy, 1, bx, 1, 1, 0, args);
    if (g_prof) g_prof->launches++;
}

// score tiles: gx key tiles x gy query tiles, the key tiles in chunks (ab_tile)
static void lnch_tiles(AbMod* s, Fn f, u32 gx, u32 gy, void** args) {
    const u32 cx = std::min(gx, (u32)(KEY_CHUNK_ / s->sk));
    launch(f, cx, gy, (gx + cx - 1) / cx, (u32)s->athr, 1, 1, 0, args);
    if (g_prof) g_prof->launches++;
}

// the tiles of the integer pre-filter: nk keys x nq rows, in the same chunks
static void lnch_ctiles(const AbMod* s, Fn f, int nk, int nq, void** args) {
    const u32 gx = (u32)((nk + s->csk - 1) / s->csk), cx = std::min(gx, (u32)(KEY_CHUNK_ / s->csk));
    launch(f, cx, (u32)((nq + s->csq - 1) / s->csq), (gx + cx - 1) / cx, (u32)s->cthr, 1, 1, 0, args);
    if (g_prof) g_prof->launches++;
}

// attention of the batch rows [r0, r1) (positions pos0 + r) through sel rows (row - sel_row0) when sparse
static void attend_rows(AbMod* s, AttCore* a, dptr qkv, dptr o, int pos0, int r0, int r1, dptr sel, int sel_row0, dptr K, dptr V) {
    const AttDims& d = attn_dims(a);
    for (int c0 = r0; c0 < r1; c0 += s->prows) {
        const int n = std::min(s->prows, r1 - c0);
        int row0 = c0, nt = s->ntarget;
        void* pargs[] = {&qkv, &K, &V, &sel, &s->dpart, &pos0, &row0, &sel_row0, &nt};
        lnch(s->part, (u32)s->nblkmax, (u32)n, (u32)s->part_thr, pargs);
        void* cargs[] = {&s->dpart, &o, &pos0, &row0, &nt};
        lnch(s->comb, (u32)d.heads, (u32)n, (u32)AT_THREADS, cargs);
    }
}

void attn_prefill(AttCore* a, dptr qkv, dptr ikw, dptr iq, dptr o, int M, int pos0, const AttbOpts& opts) {
    const AttDims& d = attn_dims(a);
    if (M < 1) die("attn_prefill: M=%d", M);
    if (!qkv || !ikw || !o) die("attn_prefill: null device pointer");
    const size_t budget = attnb_score_budget(a, opts);
    if (budget < (size_t)(d.idx_topk + 1) * 4 * 1 || opts.part_rows < 1 || opts.max_pass_rows < 1)
        die("attn_prefill: invalid AttbOpts (score_bytes %zu, part_rows %d, max_pass_rows %d)", opts.score_bytes, opts.part_rows, opts.max_pass_rows);
    const long long Llast = (long long)pos0 + M;
    if (Llast > d.idx_topk && !iq) die("attn_prefill: context %lld > idx_topk=%d needs the indexer queries (iq == 0)", Llast, d.idx_topk);
    AbMod* s = get_mod(a);
    attn_begin_append(a, pos0, M);                       // validates, grows the caches (may call the hook), len = pos0 + M
    ensure_scratch(s, d, opts, budget);
    dptr K, V, IK;
    attn_cache_ptrs(a, &K, &V, &IK);
    dptr knw = attn_kn_w(a), knb = attn_kn_b(a);
    f32 eps = d.idx_eps;
    if (g_prof) { g_p.used = 0; g_p.marks.clear(); g_prof->calls++; }
    {   // 1. append the M rows (attn_append, no histogram)
        Phase ph(0);
        dptr nohist = 0;
        void* args[] = {&qkv, &ikw, &K, &V, &IK, &knw, &knb, &nohist, &pos0, &eps};
        lnch(s->append, (u32)M, 1, (u32)AT_THREADS, args);
    }
    // 2. dense rows: positions p with p + 1 <= idx_topk
    const int ndense = (int)std::clamp<long long>((long long)d.idx_topk - pos0, 0, M);
    if (ndense > 0) {
        Phase ph(3);
        attend_rows(s, a, qkv, o, pos0, 0, ndense, 0, 0, K, V);
    }
    // 3. sparse rows in passes
    const size_t iqb = (size_t)d.iq_cols() * 4, ikb = (size_t)d.ikw_cols() * 4;
    const bool nq8 = attn_opts(a).fp8_query;
    auto scan_rows = [&](int from, int to) {
    for (int r0 = from; r0 < to;) {
        const int Lfirst = pos0 + r0 + 1;
        // nq rows such that nq * ld floats fit the budget, ld = L of the last row rounded up to 4
        int nq = std::min(to - r0, s->qmax);
        auto ld_of = [&](int n) { return (int)(((long long)Lfirst + n - 1 + 3) / 4 * 4); };
        while (nq > 1 && (size_t)nq * ld_of(nq) * 4 > s->score_bytes) nq = std::max(1, std::min(nq - 1, (int)(s->score_bytes / 4 / ld_of(nq))));
        if ((size_t)nq * ld_of(nq) * 4 > s->score_bytes)
            die("attn_prefill: the score budget (%zu bytes) cannot hold one row of %d scores", s->score_bytes, ld_of(1));
        int ld = ld_of(nq);
        const int Lmax = Lfirst + nq - 1;
        dptr iqp = iq + (size_t)r0 * iqb, ikwp = ikw + (size_t)r0 * ikb;
        if (g_prof) g_prof->passes++;
        {
            Phase ph(1);
            if (attn_opts(a).fp8_query) {
                void* qargs[] = {&iqp, &s->dq8};
                lnch(s->q8, (u32)nq, 1, (u32)AT_THREADS, qargs);
                iqp = s->dq8;
            }
            const u32 gx = (u32)((Lmax + s->sk - 1) / s->sk), gy = (u32)((nq + s->sq - 1) / s->sq);
            void* sargs[] = {&iqp, &ikwp, &IK, &s->dscore, &nq, (void*)&Lfirst, &ld};
            lnch_tiles(s, s->score, gx, gy, sargs);
        }
        {
            Phase ph(2);
            // candidates per selection block: at most SBMAX blocks per row (attn.cpp's per-row counters), and about
            // AttbOpts::sel_blocks blocks in all (each block re-derives its row's histogram buckets: few, fat blocks are
            // cheaper once the rows themselves give the parallelism). The selection is exact for any split.
            const long long tot = (long long)Lmax * nq;
            const int sblk = opts.sel_blocks > 0 ? opts.sel_blocks : Lmax < 40960 ? 1024 : Lmax < 163840 ? 4096 : 8192;
            int SJ = (int)std::max<long long>((Lmax + SBMAX_ - 1) / SBMAX_, (tot + sblk - 1) / sblk);
            SJ = std::max(8, (SJ + 7) / 8 * 8);
            const u32 nsb = (u32)((Lmax + SJ - 1) / SJ);
            NC_ASSERT(nsb <= (u32)SBMAX_);
            fill8(s->dhist, 0, (size_t)nq * 3 * HIST_BINS * 4);
            int Lf = Lfirst;
            void* hargs1[] = {&s->dscore, &s->dhist, &Lf, &ld, &SJ};
            lnch(s->hist1, nsb, (u32)nq, (u32)AT_THREADS, hargs1);
            int p0 = Lfirst - 1;                          // the selection kernels use L = pos0 + i + 1
            for (int level = 2; level <= 3; level++) {
                void* hargs[] = {&s->dscore, &s->dhist, &s->dst, &p0, &ld, &SJ, &level};
                lnch(s->sel_hist, nsb, (u32)nq, (u32)AT_THREADS, hargs);
            }
            void* kargs[] = {&s->dscore, &s->dhist, &s->dst, &s->dcnt, &p0, &ld, &SJ};
            lnch(s->sel_count, nsb, (u32)nq, (u32)AT_THREADS, kargs);
            void* wargs[] = {&s->dscore, &s->dst, &s->dcnt, &s->dsel, &p0, &ld, &SJ};
            lnch(s->sel_write, nsb, (u32)nq, (u32)AT_THREADS, wargs);
            if (g_cap) copy(g_cap + (size_t)r0 * d.idx_topk * 4, s->dsel, (size_t)nq * d.idx_topk * 4);
            if (g_cap_sc) {
                if (g_cap_stride < Lmax) die("attnb_dbg_capture_scores: stride %d < context %d", g_cap_stride, Lmax);
                for (int qi = 0; qi < nq; qi++)
                    copy(g_cap_sc + (size_t)(r0 + qi) * g_cap_stride * 4, s->dscore + (size_t)qi * ld * 4, (size_t)(Lfirst + qi) * 4);
            }
        }
        {
            Phase ph(3);
            attend_rows(s, a, qkv, o, pos0, r0, r0 + nq, s->dsel, r0, K, V);
        }
        r0 += nq;
    }
    };

    // 3a. fused search: a threshold per row from a sample of the keys, one pass over the keys that keeps the candidates at
    //     or above it, the exact top idx_topk of those lists; rows whose list is too short or too long go to scan_rows.
    const int from = opts.fused_from < 0 ? INT_MAX : opts.fused_from ? opts.fused_from : FUSED_FROM_;
    int &skip = s->skip[a], &skip1 = s->skip1[a];
    const bool coarse_ok = s->coarse && opts.coarse_from >= 0 && (skip1 == 0 || opts.coarse_from > 0);
    if (skip1 > 0 && ndense < M) skip1--;
    const int cfrom = opts.coarse_from > 0 ? opts.coarse_from : COARSE_FROM_;
    const bool fused = s->cap && ndense < M && pos0 + ndense + 1 >= from && !g_cap_sc && (attn_max_ctx(a) - 1) >> (32 - lcap_of(s->cap)) == 0 &&
                       (skip == 0 || opts.fused_from > 0);
    if (!fused) {
        if (skip > 0 && ndense < M) skip--;
        scan_rows(ndense, M);
    } else {
        if (s->nflag < M) { if (s->dflag) release(s->dflag); s->dflag = alloc_n<i32>(M); s->nflag = M; }
        if (g_prof) g_prof->fused_rows += M - ndense;
        for (int r0 = ndense; r0 < M;) {
            const int Lfirst = pos0 + r0 + 1;
            // sample: every stride-th position below Lfirst, idx_topk * 1.45 of the whole context expected at or above T0
            int stride = Lfirst >= 32768 ? 16 : Lfirst >= 8192 ? 8 : 1;
            if (opts.fused_stride > 0) stride = opts.fused_stride;
            int ns = (Lfirst + stride - 1) / stride;
            const int R = std::clamp((int)std::ceil(d.idx_topk * 1.45 / stride), 1, ns);
            const size_t rowb = std::max((size_t)(ns + 3) / 4 * 16, (size_t)s->cap * (8 + 4 * CAP1_X_));
            const int nq = (int)std::min<size_t>({(size_t)(M - r0), (size_t)s->qmax, s->score_bytes / rowb});
            if (nq < 1) { scan_rows(r0, M); fill8(s->dflag + (size_t)r0 * 4, 0, (size_t)(M - r0) * 4); break; }
            int ld = (ns + 3) / 4 * 4, rank = R, rows = nq;
            const int Lmax = Lfirst + nq - 1;
            dptr iqp = iq + (size_t)r0 * iqb, ikwp = ikw + (size_t)r0 * ikb, flag = s->dflag + (size_t)r0 * 4, cnt = s->dcnt, T0 = s->dst;
            if (g_prof) g_prof->passes++;
            const u32 gy = (u32)((nq + s->sq - 1) / s->sq);
            const bool coarse = coarse_ok && Lfirst >= cfrom;
            // pre-filter: its lists after the final ones; the prepared queries and its counters use scratch of the plain search
            dptr list1 = s->dscore + (size_t)nq * s->cap * 8, cq = s->dcnt + (size_t)s->qmax * 16, cnt1 = s->dst + (size_t)s->qmax * 4;
            {
                Phase ph(2);
                if (nq8) {
                    void* qargs[] = {&iqp, &s->dq8};
                    lnch(s->q8, (u32)nq, 1, (u32)AT_THREADS, qargs);
                    iqp = s->dq8;
                }
                if (coarse) {
                    void* cargs[] = {&iqp, &ikwp, &cq};
                    lnch(s->cq, (u32)nq, 1, 128, cargs);
                    void* sargs[] = {&cq, &IK, &s->dscore, &rows, &ns, &ld, &stride};
                    lnch_ctiles(s, s->csample, ns, nq, sargs);
                } else {
                    void* sargs[] = {&iqp, &ikwp, &IK, &s->dscore, &rows, &ns, &ld, &stride};
                    lnch_tiles(s, s->sample, (u32)((ns + s->sk - 1) / s->sk), gy, sargs);
                }
                void* targs[] = {&s->dscore, &T0, &ns, &ld, &rank};
                lnch(s->thr, (u32)nq, 1, (u32)AT_THREADS, targs);
                fill8(cnt, 0, (size_t)nq * 4);
            }
            {
                Phase ph(1);                                 // dscore now holds the lists
                if (coarse) {
                    if (g_prof) g_prof->coarse_rows += nq;
                    fill8(cnt1, 0, (size_t)nq * 4);
                    void* fargs[] = {&cq, &IK, &T0, &cnt1, &list1, &rows, (void*)&Lfirst};
                    lnch_ctiles(s, s->coarse, Lmax, nq, fargs);
                    void* rargs[] = {&iqp, &ikwp, &IK, &T0, &cnt1, &list1, &cnt, &s->dscore};
                    lnch(s->refine, (u32)((s->cap * CAP1_X_ + AT_THREADS - 1) / AT_THREADS), (u32)nq, (u32)AT_THREADS, rargs);
                } else {
                    void* eargs[] = {&iqp, &ikwp, &IK, &T0, &cnt, &s->dscore, &rows, (void*)&Lfirst};
                    lnch_tiles(s, s->emit, (u32)((Lmax + s->sk - 1) / s->sk), gy, eargs);
                }
            }
            {
                Phase ph(2);
                void* pargs[] = {&cnt, &s->dscore, &s->dsel, &flag};
                lnch(s->pick, (u32)nq, 1, (u32)AT_THREADS, pargs);
                if (g_cap) copy(g_cap + (size_t)r0 * d.idx_topk * 4, s->dsel, (size_t)nq * d.idx_topk * 4);
            }
            {
                Phase ph(3);
                attend_rows(s, a, qkv, o, pos0, r0, r0 + nq, s->dsel, r0, K, V);
            }
            r0 += nq;
        }
        // the rows to redo (rare): the only synchronisation of the call
        std::vector<i32> bad((size_t)M);
        download(bad.data() + ndense, s->dflag + (size_t)ndense * 4, (size_t)(M - ndense) * 4);
        long long nbad = 0, nlong = 0;
        for (int r = ndense; r < M; r++) nlong += bad[r] == 2;
        for (int r = ndense; r < M;) {
            if (!bad[r]) { r++; continue; }
            int e = r + 1, last = r + 1;                     // runs less than a score tile apart are redone together
            while (e < M && e < last + s->sq) { if (bad[e]) last = e + 1; e++; }
            scan_rows(r, last);
            for (int x = r; x < last; x++) nbad += bad[x] != 0;
            r = last;
        }
        if (g_prof) { g_prof->redone_rows += nbad; g_prof->long_rows += nlong; }
        if (nlong * 4 > M - ndense) skip1 = 15;              // the bound is too loose for these rows: ab_emit for a while
        else if (nbad * 4 > M - ndense) skip = 15;                // e.g. thousands of equal scores: the plain search for a while
    }
    if (g_prof) {
        sync();
        for (auto& m : g_p.marks) g_prof->ms[m.first] += event_ms(m.second.first, m.second.second);
        g_p.marks.clear();
    }
}

} // namespace nc::gpu
