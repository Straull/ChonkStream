// gemm.cpp — see gemm.h.
#include "gemm.h"
#include "mix11.h"
#include <algorithm>
#include <map>
#include <mutex>
#include <tuple>
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

namespace nc::gpu {

GemmTune gemm_tune;
static long long g_launches = 0;
long long gemm_launch_count() { return g_launches; }

namespace {

// Weight formats of the kernel (compile-time KIND)
enum { K_FP8 = 0, K_BF16 = 1, K_F32 = 2, K_P12 = 3 };

// ------------------------------------------------------------------------------------------------ weight decode
// Shared by the GEMM and the decode-once kernel. A "unit" = 4 consecutive columns c..c+3 (c % 4 == 0) of one row.
// Wr = start of the row (row stride in bytes is a kernel argument), Sr = the row's FP8 scale bytes.
const char* DEC_SRC = R"KS(
typedef unsigned int u32;
// 2^(s-127) as the product of two NORMAL floats (as linear.cpp): exact for every byte 0..255
__device__ __forceinline__ float sc1(u32 s) { return __uint_as_float(((s >> 1) + 64u) << 23); }
__device__ __forceinline__ float sc2(u32 s) { return __uint_as_float(((s - (s >> 1)) + 63u) << 23); }
// E4M3 byte -> float (linear.cpp's decode): normal codes by bit placement, e == 0 via 2f - 2^-6 (exact)
__device__ __forceinline__ float dec8(u32 b) {
    float f = __uint_as_float(((b & 0x7Fu) << 20) + 0x3C000000u);
    f = (b & 0x78u) ? f : fmaf(f, 2.0f, -0.015625f);
    return __uint_as_float(__float_as_uint(f) | ((b & 0x80u) << 24));
}
#if KIND == 0
typedef uint2 Raw;   // x: 4 E4M3 codes, y: the E8M0 scale byte of the 32-column block
__device__ __forceinline__ Raw ldraw(const unsigned char* Wr, const unsigned char* Sr, int K, int c) {
    Raw r; r.x = *(const u32*)(Wr + c); r.y = Sr[c >> 5]; return r;
}
__device__ __forceinline__ void decode(const Raw& r, float* v) {
    const float a = sc1(r.y), b = sc2(r.y);
    v[0] = (dec8(r.x & 0xFFu) * a) * b;
    v[1] = (dec8((r.x >> 8) & 0xFFu) * a) * b;
    v[2] = (dec8((r.x >> 16) & 0xFFu) * a) * b;
    v[3] = (dec8(r.x >> 24) * a) * b;
}
#elif KIND == 1
typedef uint2 Raw;   // 4 little-endian bf16 words
__device__ __forceinline__ Raw ldraw(const unsigned char* Wr, const unsigned char* Sr, int K, int c) { return *(const uint2*)(Wr + 2 * (size_t)c); }
__device__ __forceinline__ void decode(const Raw& r, float* v) {
    v[0] = __uint_as_float(r.x << 16); v[1] = __uint_as_float(r.x & 0xFFFF0000u);
    v[2] = __uint_as_float(r.y << 16); v[3] = __uint_as_float(r.y & 0xFFFF0000u);
}
#elif KIND == 2
typedef float4 Raw;
__device__ __forceinline__ Raw ldraw(const unsigned char* Wr, const unsigned char* Sr, int K, int c) { return *(const float4*)(Wr + 4 * (size_t)c); }
__device__ __forceinline__ void decode(const Raw& r, float* v) { v[0] = r.x; v[1] = r.y; v[2] = r.z; v[3] = r.w; }
#else
// packed-12 row layout (linear.h): [0,K) sign|mantissa bytes, [K, K+K/2) delta nibbles (low nibble = even column),
// [3K/2, 3K/2 + K/32) block exponent bytes. Delta 15 = exception -> +0 here, added separately.
typedef uint3 Raw;
__device__ __forceinline__ Raw ldraw(const unsigned char* Wr, const unsigned char* Sr, int K, int c) {
    Raw r;
    r.x = *(const u32*)(Wr + c);
    r.y = *(const unsigned short*)(Wr + K + (c >> 1));
    r.z = Wr[K + (K >> 1) + (c >> 5)];
    return r;
}
__device__ __forceinline__ void decode(const Raw& r, float* v) {
    const u32 Eb = r.z << 23;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const u32 b = (r.x >> (8 * i)) & 0xFFu, d = (r.y >> (4 * i)) & 15u;
        const u32 bits = ((((b & 0x80u) << 24) | ((b & 0x7Fu) << 16)) + Eb) - (d << 23);
        v[i] = d == 15u ? 0.0f : __uint_as_float(bits);
    }
}
#endif
)KS";

// ------------------------------------------------------------------------------------------------ the GEMM kernel
// Y[m][n] = sum_k W[n][k] X[m][k]. Block tile BM x BN = 8*NTM x 8*NTN, NTM*NTN threads; thread (ty, tx) owns rows
// {ty*4 + i, BM/2 + ty*4 + i} and columns {tx*4 + j, BN/2 + tx*4 + j} (four 4x4 quadrants: the float4 shared-memory
// reads of a warp are broadcast / conflict-free). Shared tiles are k-major (As[k][m], Bs[k][n]) padded by 4 floats
// (the transposing stores are conflict-free); two buffers: tile k+1 is loaded from global memory into registers
// while tile k is computed, then decoded into the other buffer; one barrier per k-tile.
// Each output is ONE fmaf chain over k = 0..K-1 in order (see gemm.h): never split, never reordered.
const char* GEMM_SRC = R"KS(
#define BM (8 * NTM)
#define BN (8 * NTN)
#define NT (NTM * NTN)
#define SA (BM + 4)
#define SB (BN + 4)
#define KQ (BK / 4)
#define LA (BM * KQ / NT)
#define LB (BN * KQ / NT)

__device__ __forceinline__ float epi(float v, float old, int flags, float c) {
    if (flags & 1) v += old;
    if (flags & 2) { const float t = c * tanhf(v / c); v = v > 0.f ? t * t : 0.f; }
    return v;
}

#if MINB > 0
#define LB_ARGS NT, MINB
#else
#define LB_ARGS NT
#endif
extern "C" __global__ void __launch_bounds__(LB_ARGS) gemm(
        const float* __restrict__ X, long long ldx, const unsigned char* __restrict__ W, long long rbw,
        const unsigned char* __restrict__ S, const u32* __restrict__ XP, const u32* __restrict__ XE,
        float* __restrict__ Y, long long ldy, int M, int N, int K, int tiles_m, int tiles_n, int group_m,
        int flags, float clampv, int vec) {
    __shared__ __align__(16) float As[2][BK][SA];
    __shared__ __align__(16) float Bs[2][BK][SB];
    const int tid = threadIdx.x, tx = tid % NTN, ty = tid / NTN;
    // grouped block order: group_m consecutive M-tiles per group, M fastest inside a group (W tiles reused in L2)
    const int bid = blockIdx.x, per_group = group_m * tiles_n;
    const int g = bid / per_group, first_m = g * group_m;
    const int gs = min(tiles_m - first_m, group_m);
    const int rem = bid - g * per_group;
    const int m0 = (first_m + rem % gs) * BM, n0 = (rem / gs) * BN;

    // load coordinates: unit u = tid + l*NT -> tile row u / KQ, column (u % KQ) * 4 (rows past the end are clamped:
    // valid memory, results never stored)
    const float* xa[LA]; int ra[LA], ca[LA];
#pragma unroll
    for (int l = 0; l < LA; ++l) {
        const int u = tid + l * NT;
        ra[l] = u / KQ; ca[l] = (u % KQ) * 4;
        xa[l] = X + (size_t)min(m0 + ra[l], M - 1) * ldx + ca[l];
    }
    const unsigned char* wr[LB]; const unsigned char* sr[LB]; int rb[LB], cb[LB];
#pragma unroll
    for (int l = 0; l < LB; ++l) {
        const int u = tid + l * NT;
        rb[l] = u / KQ; cb[l] = (u % KQ) * 4;
        const size_t n = (size_t)min(n0 + rb[l], N - 1);
        wr[l] = W + n * rbw;
        sr[l] = S + n * (size_t)(K >> 5);
    }
    float4 pa[LA]; Raw pb[LB];
#define LOAD(k0) { _Pragma("unroll") for (int l = 0; l < LA; ++l) pa[l] = *(const float4*)(xa[l] + (k0)); \
                   _Pragma("unroll") for (int l = 0; l < LB; ++l) pb[l] = ldraw(wr[l], sr[l], K, (k0) + cb[l]); }
#define STORE(buf) { _Pragma("unroll") for (int l = 0; l < LA; ++l) { As[buf][ca[l]][ra[l]] = pa[l].x; As[buf][ca[l] + 1][ra[l]] = pa[l].y; \
                                                                     As[buf][ca[l] + 2][ra[l]] = pa[l].z; As[buf][ca[l] + 3][ra[l]] = pa[l].w; } \
                     _Pragma("unroll") for (int l = 0; l < LB; ++l) { float v[4]; decode(pb[l], v); \
                                                                     Bs[buf][cb[l]][rb[l]] = v[0]; Bs[buf][cb[l] + 1][rb[l]] = v[1]; \
                                                                     Bs[buf][cb[l] + 2][rb[l]] = v[2]; Bs[buf][cb[l] + 3][rb[l]] = v[3]; } }
    float acc[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.f;

    LOAD(0)
    STORE(0)
    __syncthreads();
    const int nkt = K / BK;
    for (int kt = 0; kt < nkt; ++kt) {
        const int buf = kt & 1;
        if (kt + 1 < nkt) LOAD((kt + 1) * BK)
#pragma unroll
        for (int k = 0; k < BK; ++k) {
            const float4 a0 = *(const float4*)&As[buf][k][ty * 4], a1 = *(const float4*)&As[buf][k][BM / 2 + ty * 4];
            const float4 b0 = *(const float4*)&Bs[buf][k][tx * 4], b1 = *(const float4*)&Bs[buf][k][BN / 2 + tx * 4];
            const float a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const float b[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        if (kt + 1 < nkt) STORE(buf ^ 1)
        __syncthreads();
    }

#if KIND == 3
    // packed-12 exceptions of the thread's 8 weight rows, in increasing column order, after the chain
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int n = n0 + (j < 4 ? tx * 4 + j : BN / 2 + tx * 4 + j - 4);
        if (n < N) {
            const u32 e1 = XP[n + 1];
            for (u32 e = XP[n]; e < e1; ++e) {
                const u32 en = XE[e];
                const float w = __uint_as_float(en << 16);
                const size_t col = en >> 16;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m = min(m0 + (i < 4 ? ty * 4 + i : BM / 2 + ty * 4 + i - 4), M - 1);
                    acc[i][j] = fmaf(w, X[(size_t)m * ldx + col], acc[i][j]);
                }
            }
        }
    }
#endif

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m = m0 + (i < 4 ? ty * 4 + i : BM / 2 + ty * 4 + i - 4);
        if (m >= M) continue;
        float* yr = Y + (size_t)m * ldy;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int n = n0 + h * (BN / 2) + tx * 4;
            if (vec && n + 3 < N) {
                float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
                if (flags & 1) o = *(const float4*)(yr + n);
                float4 v;
                v.x = epi(acc[i][4 * h], o.x, flags, clampv);
                v.y = epi(acc[i][4 * h + 1], o.y, flags, clampv);
                v.z = epi(acc[i][4 * h + 2], o.z, flags, clampv);
                v.w = epi(acc[i][4 * h + 3], o.w, flags, clampv);
                *(float4*)(yr + n) = v;
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    if (n + j < N) yr[n + j] = epi(acc[i][4 * h + j], (flags & 1) ? yr[n + j] : 0.f, flags, clampv);
            }
        }
    }
}
)KS";

// ------------------------------------------------------------------------------------------------ mat-vec-order kernel
// GEMM_MV (gemm.h): every output in the order of linear.cpp's mat-vec. Block tile BM x BN = 4*NTM x 4*NTN, NTM*NTN
// threads, thread (ty, tx) owns the 4 x 4 outputs rows m0 + ty*4 + i, columns n0 + tx*4 + j. One k-tile = ONE 32-column
// block of the mat-vec (a thread of kernel C): it is staged in shared memory (X transposed, weights decoded UNSCALED),
// then each thread forms its 4 chains in chain-major order (chain q = columns q, q+4, ..., q+28: 8 fmas each, in
// increasing column order, as kernel C's FMA1 macros) and v = (p0 + p1) + (p2 + p3) (FP8: times the two exact scale
// factors, as kernel C). The 32 blocks of one mat-vec warp are visited in BIT-REVERSED lane order, so that lane 0's
// xor-butterfly (pairs l, l+16; then +8, +4, +2, +1) becomes a binary tree over consecutive visits: a 5-level stack of
// partial sums per output (s0..s4, registers) reproduces it; absent lanes (past the row's last block) enter as +0
// without being loaded. The warp sums are added to t in warp order starting from +0. All additions / scalings are
// __fadd_rn / __fmul_rn: NVRTC contracts a*b + c into fma by default, kernel C cannot (the operands cross a shuffle).
// Epilogue: packed-12 exceptions (flags & 4: the first column segment), Y_old (flags & 1: GEMM_ACCUM or a later
// segment), activation (flags & 2), exactly as kernel C / the packed kernel. One launch covers ONE column segment.
const char* GEMV_SRC = R"KS(
#define BM (4 * NTM)
#define BN (TN * NTN)
#define NT (NTM * NTN)
#define SA (BM + 4)
#define SB (BN + 4)
#define LA (BM * 8 / NT)
#define LB (BN * 8 / NT)
#if KIND == 0
typedef u32 RawV;
__device__ __forceinline__ RawV ldv(const unsigned char* Wr, int K, int c) { return *(const u32*)(Wr + c); }
__device__ __forceinline__ void decv(const RawV r, float* v) {      // e4m3 values, NO block scale (kernel C's dec)
    v[0] = dec8(r & 0xFFu); v[1] = dec8((r >> 8) & 0xFFu); v[2] = dec8((r >> 16) & 0xFFu); v[3] = dec8(r >> 24);
}
#else
typedef Raw RawV;
__device__ __forceinline__ RawV ldv(const unsigned char* Wr, int K, int c) { return ldraw(Wr, nullptr, K, c); }
__device__ __forceinline__ void decv(const RawV& r, float* v) { decode(r, v); }
#endif
#define F44(a) float a[4][TN]
#define FOR44 _Pragma("unroll") for (int i = 0; i < 4; ++i) _Pragma("unroll") for (int j = 0; j < TN; ++j)

extern "C" __global__ void __launch_bounds__(NT) gemv(
        const float* __restrict__ X, long long ldx, const unsigned char* __restrict__ W, long long rbw,
        const unsigned char* __restrict__ S, const u32* __restrict__ XP, const u32* __restrict__ XE,
        float* __restrict__ Y, long long ldy, int M, int N, int K, int jb0, int nbs, int tiles_m, int tiles_n, int group_m,
        int flags, float clampv) {
    __shared__ __align__(16) float As[2][32][SA];
    __shared__ __align__(16) float Bs[2][32][SB];
#if KIND == 0
    __shared__ float Sf[2][2][BN];
#endif
    const int tid = threadIdx.x, tx = tid % NTN, ty = tid / NTN;
    const int bid = blockIdx.x, per_group = group_m * tiles_n;
    const int g = bid / per_group, first_m = g * group_m;
    const int gs = min(tiles_m - first_m, group_m);
    const int rem = bid - g * per_group;
    const int m0 = (first_m + rem % gs) * BM, n0 = (rem / gs) * BN;

    const float* xa[LA]; int ra[LA], ca[LA];
#pragma unroll
    for (int l = 0; l < LA; ++l) {
        const int u = tid + l * NT;
        ra[l] = u >> 3; ca[l] = (u & 7) * 4;
        xa[l] = X + (size_t)min(m0 + ra[l], M - 1) * ldx + ca[l];
    }
    const unsigned char* wr[LB]; int rb[LB], cb[LB];
#pragma unroll
    for (int l = 0; l < LB; ++l) {
        const int u = tid + l * NT;
        rb[l] = u >> 3; cb[l] = (u & 7) * 4;
        wr[l] = W + (size_t)min(n0 + rb[l], N - 1) * rbw;
    }
#if KIND == 0
    const unsigned char* sp = S + (size_t)min(n0 + (tid < BN ? tid : 0), N - 1) * (size_t)(K >> 5);
    u32 ps = 0;
#endif
    float4 pa[LA]; RawV pb[LB];
#if KIND == 0
#define LOADS(J) if (tid < BN) ps = sp[(J)];
#define STORES(buf) if (tid < BN) { Sf[buf][0][tid] = sc1(ps); Sf[buf][1][tid] = sc2(ps); }
#else
#define LOADS(J)
#define STORES(buf)
#endif
#define LOADV(J) { const int c0_ = 32 * (J); \
                   _Pragma("unroll") for (int l = 0; l < LA; ++l) pa[l] = *(const float4*)(xa[l] + c0_); \
                   _Pragma("unroll") for (int l = 0; l < LB; ++l) pb[l] = ldv(wr[l], K, c0_ + cb[l]); LOADS(J) }
#define STOREV(buf) { _Pragma("unroll") for (int l = 0; l < LA; ++l) { As[buf][ca[l]][ra[l]] = pa[l].x; As[buf][ca[l] + 1][ra[l]] = pa[l].y; \
                                                                      As[buf][ca[l] + 2][ra[l]] = pa[l].z; As[buf][ca[l] + 3][ra[l]] = pa[l].w; } \
                      _Pragma("unroll") for (int l = 0; l < LB; ++l) { float v_[4]; decv(pb[l], v_); \
                                                                      Bs[buf][cb[l]][rb[l]] = v_[0]; Bs[buf][cb[l] + 1][rb[l]] = v_[1]; \
                                                                      Bs[buf][cb[l] + 2][rb[l]] = v_[2]; Bs[buf][cb[l] + 3][rb[l]] = v_[3]; } STORES(buf) }
    // slot q of the segment: mat-vec warp q >> 5, visit i = q & 31, lane brev5(i), block (q & ~31) + lane
#define BLK(q) (((q) & ~31) + (int)(__brev((unsigned)((q) & 31)) >> 27))
    const int Q = (nbs + 31) & ~31;
    F44(t); F44(s0); F44(s1); F44(s2); F44(s3); F44(s4);
    FOR44 { t[i][j] = 0.f; s0[i][j] = s1[i][j] = s2[i][j] = s3[i][j] = s4[i][j] = 0.f; }
    int buf = 0;
    LOADV(jb0)
    STOREV(0)
    __syncthreads();
    for (int q = 0; q < Q; ++q) {
        F44(val);
        if (BLK(q) < nbs) {
            int qn = q + 1;
            while (qn < Q && BLK(qn) >= nbs) ++qn;
            if (qn < Q) LOADV(jb0 + BLK(qn))
            F44(p2);
#pragma unroll
            for (int ch = 0; ch < 4; ++ch) {
                F44(c);
                FOR44 c[i][j] = 0.f;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int k = ch + 4 * e;
                    const float4 a4 = *(const float4*)&As[buf][k][ty * 4];
                    const float a[4] = {a4.x, a4.y, a4.z, a4.w};
#if TN == 4
                    const float4 b4 = *(const float4*)&Bs[buf][k][tx * 4];
                    const float b[4] = {b4.x, b4.y, b4.z, b4.w};
#else
                    const float2 b2 = *(const float2*)&Bs[buf][k][tx * 2];
                    const float b[2] = {b2.x, b2.y};
#endif
                    FOR44 c[i][j] = fmaf(b[j], a[i], c[i][j]);
                }
                if (ch == 0) { FOR44 val[i][j] = c[i][j]; }
                else if (ch == 1) { FOR44 val[i][j] = __fadd_rn(val[i][j], c[i][j]); }
                else if (ch == 2) { FOR44 p2[i][j] = c[i][j]; }
                else { FOR44 val[i][j] = __fadd_rn(val[i][j], __fadd_rn(p2[i][j], c[i][j])); }
            }
#if KIND == 0
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                const float f1 = Sf[buf][0][tx * TN + j], f2 = Sf[buf][1][tx * TN + j];
#pragma unroll
                for (int i = 0; i < 4; ++i) val[i][j] = __fmul_rn(__fmul_rn(val[i][j], f1), f2);
            }
#endif
            if (qn < Q) STOREV(buf ^ 1)
            __syncthreads();
            buf ^= 1;
        } else {
            FOR44 val[i][j] = 0.f;
        }
        // lane 0's butterfly as a binary counter over the bit-reversed visits (uniform branches)
        const int i5 = q & 31;
#define PUT(s) { FOR44 s[i][j] = val[i][j]; }
#define CMB(s) { FOR44 val[i][j] = __fadd_rn(s[i][j], val[i][j]); }
        if (!(i5 & 1)) PUT(s0)
        else { CMB(s0)
            if (!(i5 & 2)) PUT(s1)
            else { CMB(s1)
                if (!(i5 & 4)) PUT(s2)
                else { CMB(s2)
                    if (!(i5 & 8)) PUT(s3)
                    else { CMB(s3)
                        if (!(i5 & 16)) PUT(s4)
                        else { CMB(s4) FOR44 t[i][j] = __fadd_rn(t[i][j], val[i][j]); }
                    }
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int m = m0 + ty * 4 + i;
        if (m >= M) continue;
        float* yr = Y + (size_t)m * ldy;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int n = n0 + tx * TN + j;
            if (n >= N) continue;
            float r = t[i][j];
#if KIND == 3
            if (flags & 4) {
                const u32 e1 = XP[n + 1];
                for (u32 e = XP[n]; e < e1; ++e) {
                    const u32 en = XE[e];
                    r = fmaf(__uint_as_float(en << 16), X[(size_t)m * ldx + (en >> 16)], r);
                }
            }
#endif
            if (flags & 1) r = __fadd_rn(r, yr[n]);
            if (flags & 2) { const float c = clampv * tanhf(r / clampv); r = r > 0.f ? c * c : 0.f; }
            yr[n] = r;
        }
    }
}
)KS";

// ------------------------------------------------------------------------------------------------ mat-vec order, wide form
// Same function as gemv above (same chains, same tree, same warp order: bit-identical), arranged so that few operand
// loads are needed per product. A thread is HALF of a thread of the mat-vec: two of the four chains (columns c with
// c & 3 = 2s, 2s + 1) of one 32-column block, for RR = 8 rows of X that stay in registers; the weights of BN = 32 rows
// are staged in shared memory as bf16 pairs (exact for the three formats) and read by all the warps. The 32 threads of a
// warp hold the 32 halves of 16 blocks (lanes of one parity of the mat-vec's warp); the tree is then: halves (p0 + p1) +
// (p2 + p3), FP8 scale, lanes 16, 8, 4, 2 apart by shuffles, lanes 1 apart between two successive passes (P holds the
// even one), warp sums added to T in order from +0. Each shuffle step halves the outputs a lane holds: every addition of
// the tree is made once. A thread numbers its outputs relative to its lane (output i ^ lane), so no step selects.
// (a + b == b + a bit for bit.) Absent blocks past the row's end enter as +0, as in the mat-vec.
// X is read through a copy in the order the threads want it (gemh_prep): Xt[row][1024-column segment][parity][4][lane].
const char* WIDE_SRC = R"KS(
#define NT (32 * NW)
#define RR 8
#define CC 4
#define CG (BN / CC)
// half s (chains 2s, 2s + 1) of block J of a row as bf16 pairs; FP8: unscaled values, *sc = the two scale factors
#if KIND == 0
__device__ __forceinline__ void leafw(const unsigned char* Wr, const unsigned char* Sr, int K, int J, int s, uint4* o, u32* sc) {
    const uint4* q = (const uint4*)(Wr + 32 * J);
    const uint4 a = q[0], b = q[1];
    const u32 r[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    const u32 sb = Sr[J];
    u32 h[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const u32 w = r[e] >> (16 * s);
        h[e] = (__float_as_uint(dec8(w & 0xFFu)) >> 16) | __float_as_uint(dec8((w >> 8) & 0xFFu));
    }
    o[0] = make_uint4(h[0], h[1], h[2], h[3]); o[1] = make_uint4(h[4], h[5], h[6], h[7]);
    *sc = (__float_as_uint(sc1(sb)) >> 16) | __float_as_uint(sc2(sb));
}
#elif KIND == 1
__device__ __forceinline__ void leafw(const unsigned char* Wr, const unsigned char* Sr, int K, int J, int s, uint4* o, u32* sc) {
    const uint4* q = (const uint4*)(Wr + 64 * J);
    const uint4 a = q[0], b = q[1], c = q[2], d = q[3];
    o[0] = s ? make_uint4(a.y, a.w, b.y, b.w) : make_uint4(a.x, a.z, b.x, b.z);
    o[1] = s ? make_uint4(c.y, c.w, d.y, d.w) : make_uint4(c.x, c.z, d.x, d.z);
}
#else
__device__ __forceinline__ void leafw(const unsigned char* Wr, const unsigned char* Sr, int K, int J, int s, uint4* o, u32* sc) {
    // (rows of 768 columns are 8-byte aligned)
    const uint2 a = *(const uint2*)(Wr + 32 * J), a1 = *(const uint2*)(Wr + 32 * J + 8), b = *(const uint2*)(Wr + 32 * J + 16), b1 = *(const uint2*)(Wr + 32 * J + 24),
                n = *(const uint2*)(Wr + K + 16 * J), n1 = *(const uint2*)(Wr + K + 16 * J + 8);
    const u32 E = (u32)Wr[K + (K >> 1) + J] << 7;
    const u32 r[8] = {a.x, a.y, a1.x, a1.y, b.x, b.y, b1.x, b1.y}, d[4] = {n.x, n.y, n1.x, n1.y};
    u32 h[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const u32 w = r[e] >> (16 * s), nb = d[e >> 1] >> (16 * (e & 1) + 8 * s);
        const u32 d0 = nb & 15u, d1 = (nb >> 4) & 15u;
        const u32 v0 = d0 == 15u ? 0u : ((((w & 0x80u) << 8) | (w & 0x7Fu)) + E) - (d0 << 7);
        const u32 v1 = d1 == 15u ? 0u : (((w & 0x8000u) | ((w >> 8) & 0x7Fu)) + E) - (d1 << 7);
        h[e] = (v0 & 0xFFFFu) | (v1 << 16);
    }
    o[0] = make_uint4(h[0], h[1], h[2], h[3]); o[1] = make_uint4(h[4], h[5], h[6], h[7]);
}
#endif
// The end of the outputs of one row of X that a thread holds: v[32 c] = the chain sum of output c < CG (weight row 4 c), y
// and xp the thread's first output and row pointer, last = weight rows left after the first one. Packed-12 exceptions (in
// column order), Y_old, activation. The exceptions of 8 outputs are taken together, one of each per turn: their entries are
// loaded at once, then their inputs, so that a turn waits twice and not 16 times.
__device__ __forceinline__ void finish(const float* v, const float* __restrict__ xr, float* __restrict__ y, const u32* __restrict__ xp,
                                       const u32* __restrict__ XE, int last, int flags, float clampv) {
    for (int c0 = 0; c0 < CG; c0 += 8) {
        float r[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) r[c] = v[(c0 + c) * 32];
#if KIND == 3
        if (flags & 4) {
            u32 e0[8], e1[8];
#pragma unroll
            for (int c = 0; c < 8; ++c) { const int d = 4 * (c0 + c); const u32* q = xp + (d <= last ? d : 0); e0[c] = q[0]; e1[c] = d <= last ? q[1] : e0[c]; }
            for (;;) {
                bool any = false;
#pragma unroll
                for (int c = 0; c < 8; ++c) any |= e0[c] < e1[c];
                if (!any) break;
                u32 en[8]; float x[8];
#pragma unroll
                for (int c = 0; c < 8; ++c) en[c] = e0[c] < e1[c] ? XE[e0[c]] : 0u;
#pragma unroll
                for (int c = 0; c < 8; ++c) x[c] = e0[c] < e1[c] ? xr[en[c] >> 16] : 0.f;
#pragma unroll
                for (int c = 0; c < 8; ++c) if (e0[c] < e1[c]) { r[c] = fmaf(__uint_as_float(en[c] << 16), x[c], r[c]); ++e0[c]; }
            }
        }
#endif
        if (flags & 1) {
            float o[8];
#pragma unroll
            for (int c = 0; c < 8; ++c) o[c] = 4 * (c0 + c) <= last ? y[4 * (c0 + c)] : 0.f;
#pragma unroll
            for (int c = 0; c < 8; ++c) r[c] = __fadd_rn(r[c], o[c]);
        }
#pragma unroll
        for (int c = 0; c < 8; ++c)
            if (4 * (c0 + c) <= last) {
                if (flags & 2) { const float t = clampv * tanhf(r[c] / clampv); r[c] = r[c] > 0.f ? t * t : 0.f; }
                y[4 * (c0 + c)] = r[c];
            }
    }
}
)KS";

const char* GEMH_SRC = R"KS(
extern "C" __global__ void __launch_bounds__(NT) gemh(
        const float* __restrict__ X, long long ldx, const unsigned char* __restrict__ W, long long rbw,
        const unsigned char* __restrict__ S, const u32* __restrict__ XP, const u32* __restrict__ XE,
        float* __restrict__ Y, long long ldy, int M, int N, int K, int jb0, int nbs, int tiles_m, int tiles_n, int group_m,
        int flags, float clampv, const float* __restrict__ Xt, long long ldt, const int* runif) {
    if (runif && !*runif) return;                                        // the other form of this product has run (gemx)
    extern __shared__ __align__(16) uint4 SH[];                          // [BN][2][32 lanes]
    float* T = (float*)(SH + BN * 2 * 32);                               // [MG][NW][CG][32]
    float* P = T + MG * NW * CG * 32;
    u32* SC = (u32*)(P + MG * NW * CG * 32);                             // [BN][16]
    const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, side = lane >> 4;
    const int bid = blockIdx.x, per_group = group_m * tiles_n;
    const int g = bid / per_group, first_m = g * group_m;
    const int gs = min(tiles_m - first_m, group_m);
    const int rem = bid - g * per_group;
    const int m0 = (first_m + rem % gs) * (RR * NW * MG) + wp * RR, n0 = (rem / gs) * BN;
#pragma unroll 4
    for (int i = 0; i < MG * CG; ++i) T[((i / CG) * NW * CG + wp * CG + i % CG) * 32 + lane] = 0.f;
    const int nw = (nbs + 31) >> 5;
    for (int w = 0; w < 2 * nw; ++w) {                                   // w = 2 * warp of the mat-vec + parity of its lane
        const int J = jb0 + (w >> 1) * 32 + (lane & 15) * 2 + (w & 1);
        const bool present = J - jb0 < nbs;
        __syncthreads();
        if (present) {
            for (int n = wp; n < BN; n += NW) {
                const size_t row = (size_t)min(n0 + n, N - 1);
                uint4 o[2]; u32 sc = 0;
                leafw(W + row * rbw, S + row * (size_t)(K >> 5), K, J, side, o, &sc);
                SH[(n * 2) * 32 + lane] = o[0]; SH[(n * 2 + 1) * 32 + lane] = o[1];
#if KIND == 0
                if (!side) SC[((n >> 2) * 16 + lane) * 4 + ((n ^ lane) & 3)] = sc;      // component j = column j ^ (lane & 3)
#endif
            }
        }
        __syncthreads();
        for (int mg = 0; mg < MG; ++mg) {
            const int mb = m0 + mg * RR * NW;
            if (mb >= M) break;
            float x[RR][16];
            if (present) {
#pragma unroll
                for (int i = 0; i < RR; ++i) {
                    const float4* xp = (const float4*)(Xt + (size_t)min(mb + (i ^ (lane >> 2)), M - 1) * ldt + (size_t)w * 512) + lane;
#pragma unroll
                    for (int a = 0; a < 4; ++a) { const float4 f = xp[a * 32]; x[i][4 * a] = f.x; x[i][4 * a + 1] = f.y; x[i][4 * a + 2] = f.z; x[i][4 * a + 3] = f.w; }
                }
            }
            for (int cg = 0; cg < CG; cg += VV) {
                float v[VV][RR * CC];
                if (present) {
#pragma unroll
                    for (int j = 0; j < VV * CC; ++j) {
                        const int n = cg * CC + (j ^ (lane & 3));
                        const uint4 a = SH[(n * 2) * 32 + lane], b = SH[(n * 2 + 1) * 32 + lane];
                        const u32 z[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
                        float p[RR][2];
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const float f0 = __uint_as_float(z[e] << 16), f1 = __uint_as_float(z[e] & 0xFFFF0000u);
#pragma unroll
                            for (int i = 0; i < RR; ++i) p[i][0] = fmaf(f0, x[i][2 * e], e ? p[i][0] : 0.f);
#pragma unroll
                            for (int i = 0; i < RR; ++i) p[i][1] = fmaf(f1, x[i][2 * e + 1], e ? p[i][1] : 0.f);
                        }
#pragma unroll
                        for (int i = 0; i < RR; ++i) v[j / CC][i * CC + j % CC] = __fadd_rn(p[i][0], p[i][1]);
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < VV * RR * CC; ++i) v[i / 32][i & 31] = 0.f;
                }
#define RS(O) { _Pragma("unroll") for (int i = 0; i < O; ++i) _Pragma("unroll") for (int h = 0; h < VV; ++h) \
                    v[h][i] = __fadd_rn(v[h][i], __shfl_xor_sync(0xffffffffu, v[h][i + O], O)); }
                RS(16)                                                    // the leaf: (p0 + p1) + (p2 + p3)
#if KIND == 0
                if (present) {
#pragma unroll
                    for (int h = 0; h < VV; ++h) {
                        const uint4 q = *(const uint4*)&SC[((cg + h) * 16 + (lane & 15)) * 4];
                        const u32 s[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
                        for (int j = 0; j < CC; ++j) {
                            const float f1 = __uint_as_float(s[j] << 16), f2 = __uint_as_float(s[j] & 0xFFFF0000u);
#pragma unroll
                            for (int i = 0; i < RR / 2; ++i) v[h][i * CC + j] = __fmul_rn(__fmul_rn(v[h][i * CC + j], f1), f2);
                        }
                    }
                }
#endif
                RS(8) RS(4) RS(2) RS(1)                                   // lanes 16, 8, 4, 2 apart in the mat-vec's warp
#pragma unroll
                for (int h = 0; h < VV; ++h) {
                    const int ti = ((mg * NW + wp) * CG + cg + h) * 32 + lane;
                    if (w & 1) T[ti] = __fadd_rn(T[ti], __fadd_rn(P[ti], v[h][0]));   // lanes 1 apart, then the warps in order
                    else P[ti] = v[h][0];
                }
            }
        }
    }
    for (int mg = 0; mg < MG; ++mg) {
        const int m = m0 + mg * RR * NW + (lane >> 2), n = n0 + (lane & 3);
        if (m >= M) break;
        if (n < N) finish(T + ((mg * NW + wp) * CG) * 32 + lane, X + (size_t)m * ldx, Y + (size_t)m * ldy + n, XP + n, XE, N - 1 - n, flags, clampv);
    }
}

// Xt[m][seg][h][a][lane] (float4) <- X, seg = 1024 columns: what thread `lane` of pass (seg, h) of gemh reads for row m
extern "C" __global__ void gemh_prep(const float* __restrict__ X, long long ldx, float* __restrict__ Xt, long long ldt, int K) {
    const int tid = threadIdx.x, lane = tid & 31, a = (tid >> 5) & 3, h = tid >> 7;
    const int c = blockIdx.x * 1024 + ((lane & 15) * 2 + h) * 32 + 8 * a + 2 * (lane >> 4);
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (c < K) {
        const float* x = X + blockIdx.y * ldx + c;
        const float2 p = *(const float2*)x, q = *(const float2*)(x + 4);
        v = make_float4(p.x, p.y, q.x, q.y);
    }
    *(float4*)(Xt + blockIdx.y * ldt + blockIdx.x * 1024 + tid * 4) = v;
}
)KS";

// ------------------------------------------------------------------------------------------------ wide form, weights decoded once
// The function of gemh (same chains, same tree, same order: bit-identical) from weights decoded beforehand to bf16 pairs in
// the order the threads read them (gemx_dec), which reach the products through the L1 cache: nothing is staged in shared
// memory and no thread waits at a barrier. A block computes 64 rows x 128 outputs, so an input is loaded for 128 outputs
// instead of 32. What makes it fast:
//   * each warp asks for its eighth of the weights read one step later (prefetch.global.L1); without it the kernel is slower
//     than gemh;
//   * the additions of the tree of an output run among the products of the next one (E16 .. E1 = the group of 8 products they
//     start at): shuffles take 2 clocks per SM and about 25 to complete, in a burst nothing hides them;
//   * UJ = 32 outputs per turn of the loop: the ends of a turn cannot be overlapped.
// Absent blocks (past the row's end) are zero weights times zero inputs: +0, as in the mat-vec. When the last warp of the
// mat-vec has 16 blocks or fewer (HP), one pass holds them all, its lanes 16 apart in the tree being absent (+0 added).
// FP8: gemx_dec multiplies the block scale 2^(s - 127) into the weights. That gives the bits of "sum, then scale" as long as
// no value leaves the range where a scaling by a power of two is exact: every partial sum is a multiple of g = (smallest
// weight step, 2^-9) x (unit in the last place of the smallest non-zero |x|), so nothing is rounded differently when
// g x 2^(s - 127) >= 2^-149 and g >= 2^-149 (a smaller sum than 2^-126 is then exact), and nothing overflows when the largest
// |x| is below 2^(112 - max(0, s - 127)). gemx_dec leaves the two bounds of a matrix in lim, gemx_prep compares every input
// with them and raises the matrix's flag (up until the matrix is decoded again): gemx then does nothing and gemh, queued
// behind it, does the product. The real model raises it in most of its FFNs, for the second matrix only: hidden units whose
// weights are all about 2^-70 give activations below 2^-117. Those matrices take the second form of the kernel (SCL, asked for
// with GEMM_TINY): the weights stay unscaled and the two factors of a block's scale multiply its sum, as in the mat-vec. It is
// a little slower, right for every input, and needs neither the bounds nor gemh.
const char* GEMX_SRC = R"KS(
// block of the row that lane `lane` of pass w holds (two lanes 16 apart share a block)
__device__ __forceinline__ int blk(int w, int nwf, int lane) {
#if HP
    if (w == 2 * nwf) return nwf * 32 + (lane & 15);
#endif
    return (w >> 1) * 32 + (lane & 15) * 2 + (w & 1);
}
// WB[tile of BN rows][pass][row][2][lane] (uint4 = 8 weights)
// SB[tile][pass][row / 4][lane & 15] (SCL only; uint4: component j = the two factors, as bf16, of the scale of row j ^ (lane & 3))
extern "C" __global__ void gemx_dec(const unsigned char* __restrict__ W, long long rbw, const unsigned char* __restrict__ S, uint4* __restrict__ WB, int* lim,
                                    int N, int K, int np, u32* __restrict__ SB) {
    const int lane = threadIdx.x & 31, nwf = K >> 10, nbs = K >> 5, r0 = blockIdx.x * BN;
    int l0 = 0, l1 = 0;
    for (int i = threadIdx.x >> 5; i < BN; i += blockDim.x >> 5)
        for (int w = 0; w < np; ++w) {
            const int J = blk(w, nwf, lane);
            uint4 o[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
            u32 sc = 0;
            if (J < nbs && r0 + i < N) {
                leafw(W + (size_t)(r0 + i) * rbw, S + (size_t)(r0 + i) * (size_t)(K >> 5), K, J, lane >> 4, o, &sc);
#if KIND == 0 && !SCL
                const int s = S[(size_t)(r0 + i) * (size_t)(K >> 5) + J];
                u32 h[8] = {o[0].x, o[0].y, o[0].z, o[0].w, o[1].x, o[1].y, o[1].z, o[1].w};
#pragma unroll
                for (int e = 0; e < 16; ++e) {
                    const u32 v = (h[e >> 1] >> (16 * (e & 1))) & 0xFFFFu;
                    if (!(v & 0x7FFFu)) continue;
                    const int x = (int)((v >> 7) & 255u) + s - 127;       // the exponent once scaled
                    l0 = max(l0, x < 1 || x > 254 ? 1000 : 137 - s); l1 = max(l1, s - 127);
                    h[e >> 1] += (u32)((s - 127) * 128 * (e & 1 ? 65536 : 1));
                }
                o[0] = make_uint4(h[0], h[1], h[2], h[3]); o[1] = make_uint4(h[4], h[5], h[6], h[7]);
#endif
            }
            const size_t b = ((size_t)r0 * np + (size_t)w * BN + i) * 64 + lane;
            WB[b] = o[0]; WB[b + 32] = o[1];
#if SCL
            if (lane < 16) SB[(((size_t)r0 * np + (size_t)w * BN + (i & ~3)) * 4 + lane) * 4 + ((i ^ lane) & 3)] = sc;
#endif
        }
#if KIND == 0 && !SCL
    l0 = max(l0, 10);                                                    // g >= 2^-149
    if (l0 > *(volatile int*)lim) atomicMax(lim, l0);
    if (l1 > *(volatile int*)(lim + 1)) atomicMax(lim + 1, l1);
#endif
}
#define SFL(a, o) __shfl_xor_sync(0xffffffffu, a, o)
extern "C" __global__ void __launch_bounds__(NT) gemx(
        const float* __restrict__ X, long long ldx, const uint4* __restrict__ WB, const u32* __restrict__ XP, const u32* __restrict__ XE,
        float* __restrict__ Y, long long ldy, int M, int N, int np, int nwf, int tiles_m, int tiles_n, int group_m,
        int flags, float clampv, const float* __restrict__ Xt, long long ldt, const int* unless, const uint4* __restrict__ SB) {
    if (unless && *unless) return;
    extern __shared__ __align__(16) float T[];                           // [NW][CG][32] sums of the warps; then P, the even pass
    float* P = T + NW * CG * 32;
    const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    const int bid = blockIdx.x, per_group = group_m * tiles_n;
    const int g = bid / per_group, first_m = g * group_m;
    const int gs = min(tiles_m - first_m, group_m);
    const int rem = bid - g * per_group;
    const int m0 = (first_m + rem % gs) * (RR * NW) + wp * RR, n0 = (rem / gs) * BN;
#pragma unroll 4
    for (int i = 0; i < CG; ++i) T[(wp * CG + i) * 32 + lane] = 0.f;
    if (m0 < M) for (int w = 0; w < np; ++w) {
        float x[RR][16];
#pragma unroll
        for (int i = 0; i < RR; ++i) {
            const float4* xp = (const float4*)(Xt + (size_t)min(m0 + (i ^ (lane >> 2)), M - 1) * ldt + (size_t)w * 512) + lane;
#pragma unroll
            for (int a = 0; a < 4; ++a) { const float4 f = xp[a * 32]; x[i][4 * a] = f.x; x[i][4 * a + 1] = f.y; x[i][4 * a + 2] = f.z; x[i][4 * a + 3] = f.w; }
        }
        const uint4* wt = WB + ((size_t)n0 * np + (size_t)w * BN) * 64 + lane;
        // the tree of an output: q = its 8 rows (one chain pair), q4 = blocks (4 rows), q2, then g4 = 4 outputs of one row
        float q[RR], q4[4], q2[2], g4[4];
#if SCL
        const uint4* st = SB + ((size_t)n0 * np + (size_t)w * BN) * 4 + (lane & 15);
        u32 s4[4] = {0u, 0u, 0u, 0u}, sq = 0u;                           // scales of four outputs, of the output in q
#endif
#pragma unroll
        for (int i = 0; i < RR; ++i) q[i] = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) g4[i] = 0.f;
#define TREE16 { _Pragma("unroll") for (int i = 0; i < 4; ++i) q4[i] = __fadd_rn(q[i], SFL(q[i + 4], 16)); }
#if HP
#define ABSENT { if (w == 2 * nwf) { _Pragma("unroll") for (int i = 0; i < 4; ++i) q4[i] = __fadd_rn(q4[i], 0.f); } }
#else
#define ABSENT {}
#endif
#if SCL
#define SCALE { const float f1 = __uint_as_float(sq << 16), f2 = __uint_as_float(sq & 0xFFFF0000u); \
                _Pragma("unroll") for (int i = 0; i < 4; ++i) q4[i] = __fmul_rn(__fmul_rn(q4[i], f1), f2); }
#else
#define SCALE {}
#endif
#define TREE8 { _Pragma("unroll") for (int i = 0; i < 2; ++i) q2[i] = __fadd_rn(q4[i], SFL(q4[i + 2], 8)); }
#define TREE4(k) g4[k] = __fadd_rn(q2[0], SFL(q2[1], 4));
#define TREE2 { g4[0] = __fadd_rn(g4[0], SFL(g4[2], 2)); g4[1] = __fadd_rn(g4[1], SFL(g4[3], 2)); }
#define TREE1 g4[0] = __fadd_rn(g4[0], SFL(g4[1], 1));
        auto store = [&](int cg) {                                       // lanes 1 apart in the mat-vec, then its warps in order
            const int ti = (wp * CG + cg) * 32 + lane;
#if HP
            if (w == 2 * nwf) T[ti] = __fadd_rn(T[ti], g4[0]);
            else
#endif
            if (w & 1) T[ti] = __fadd_rn(T[ti], __fadd_rn(P[ti], g4[0]));
            else P[ti] = g4[0];
        };
        for (int jb = 0; jb < BN; jb += UJ) {
#pragma unroll
            for (int u = 0; u < UJ / 8; ++u) {                           // (past the pass: the first weights of the next one)
                const uint4* z = wt + ((jb + (1 + u) * 8) * 2 + wp * 2) * 32;
                asm volatile("prefetch.global.L1 [%0];" :: "l"(z)); asm volatile("prefetch.global.L1 [%0];" :: "l"(z + 32));
            }
#if SCL
            asm volatile("prefetch.global.L1 [%0];" :: "l"(st + ((jb >> 2) + UJ / 4 + wp) * 16));
#endif
#pragma unroll
            for (int j = 0; j < UJ; ++j) {
                const int n = (jb + (j & ~3)) + ((j ^ lane) & 3), k = (j + 3) & 3;      // k: place of the output before in its four
                const uint4 a = wt[(n * 2) * 32], b = wt[(n * 2 + 1) * 32];
                const u32 z[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
                float p[RR][2];
#pragma unroll
                for (int h = 0; h < 16; ++h) {
                    const int c = h >> 3, e = h & 7;
                    if (h == 0) TREE16
                    if (h == 1) { ABSENT if (j || jb) SCALE }
                    if (h == 4) TREE8
                    if (h == 8) TREE4(k)
                    if (h == 11 && k == 3) TREE2
                    if (h == 14 && k == 3) { TREE1 }
                    const float f = __uint_as_float(c ? z[e] & 0xFFFF0000u : z[e] << 16);
#pragma unroll
                    for (int i = 0; i < RR; ++i) p[i][c] = fmaf(f, x[i][2 * e + c], e ? p[i][c] : 0.f);
                }
                if (k == 3 && (j || jb)) store(((jb + j) >> 2) - 1);
#if SCL
                if ((j & 3) == 0) { const uint4 v = st[((jb + j) >> 2) * 16]; s4[0] = v.x; s4[1] = v.y; s4[2] = v.z; s4[3] = v.w; }
                sq = s4[j & 3];
#endif
#pragma unroll
                for (int i = 0; i < RR; ++i) q[i] = __fadd_rn(p[i][0], p[i][1]);
            }
        }
        TREE16 ABSENT SCALE TREE8 TREE4(3) TREE2 TREE1
        store(CG - 1);
    }
    const int m = m0 + (lane >> 2), n = n0 + (lane & 3);
    if (m < M && n < N) finish(T + (wp * CG) * 32 + lane, X + (size_t)m * ldx, Y + (size_t)m * ldy + n, XP + n, XE, N - 1 - n, flags, clampv);
}

// Xt[m][pass][a][lane] (float4) <- X: what thread `lane` of pass w reads for row m (without HP: the layout of gemh_prep)
extern "C" __global__ void gemx_prep(const float* __restrict__ X, long long ldx, float* __restrict__ Xt, long long ldt, int K, const int* lim, int* flag) {
    const int tid = threadIdx.x, lane = tid & 31, a = tid >> 5, J = blk(blockIdx.x, K >> 10, lane);
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (J < (K >> 5)) {
        const float* x = X + blockIdx.y * ldx + J * 32 + 8 * a + 2 * (lane >> 4);
        const float2 p = *(const float2*)x, q = *(const float2*)(x + 4);
        v = make_float4(p.x, p.y, q.x, q.y);
    }
    *(float4*)(Xt + blockIdx.y * ldt + blockIdx.x * 512 + tid * 4) = v;
#if KIND == 0 && !SCL
    const float f[4] = {v.x, v.y, v.z, v.w}; bool bad = false;
#pragma unroll
    for (int i = 0; i < 4; ++i) { const u32 b = __float_as_uint(f[i]) & 0x7FFFFFFFu; const int e = (int)(b >> 23); bad |= b && (e < lim[0] || e > 238 - lim[1]); }
    if (bad) *flag = 1;
#endif
}
)KS";

// decode-once: one thread per unit of 4 columns; then (packed-12) one thread per row writes the exception values
const char* DECK_SRC = R"KS(
extern "C" __global__ void decf(const unsigned char* __restrict__ W, long long rbw, const unsigned char* __restrict__ S,
                                float* __restrict__ D, int rows, int K) {
    const size_t units = (size_t)rows * (K >> 2);
    for (size_t u = (size_t)blockIdx.x * blockDim.x + threadIdx.x; u < units; u += (size_t)gridDim.x * blockDim.x) {
        const size_t r = u / (K >> 2);
        const int c = (int)(u - r * (K >> 2)) * 4;
        float v[4];
        decode(ldraw(W + r * rbw, S + r * (size_t)(K >> 5), K, c), v);
        *(float4*)(D + r * K + c) = make_float4(v[0], v[1], v[2], v[3]);
    }
}
extern "C" __global__ void decx(const u32* __restrict__ XP, const u32* __restrict__ XE, float* __restrict__ D, int rows, int K) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    for (u32 e = XP[r]; e < XP[r + 1]; ++e) D[(size_t)r * K + (XE[e] >> 16)] = __uint_as_float(XE[e] << 16);
}
)KS";

// ------------------------------------------------------------------------------------------------ element-wise
// RES_SRC and NORM_SRC are VERBATIM copies of linear.cpp's residual / RMSNorm kernels (same source, same defines,
// same block-size rule => the same machine code and the same reduction order, hence bit-identical rows), except that
// linear.cpp's residual kernel also takes the run-if word of cuda.h "CONDITIONAL LAUNCHES" (no arithmetic change).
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
extern "C" __global__ void sinitb(float* __restrict__ S, const float* __restrict__ e, int H, size_t total) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
        const size_t row = i / H, c = i - row * H;      // row = t*3 + s
        S[i] = e[(row / 3) * H + c];
    }
}
extern "C" __global__ void add2b(const float* a, const float* b, float* y, size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) y[i] = a[i] + b[i];
}
extern "C" __global__ void gath(const float* __restrict__ src, long long lds, const int* __restrict__ idx,
                                float* __restrict__ dst, long long ldd, int n) {
    const size_t i = blockIdx.x;
    const float* s = src + (size_t)idx[i] * lds;
    float* d = dst + i * ldd;
    for (int c = threadIdx.x; c < n; c += blockDim.x) d[c] = s[c];
}
extern "C" __global__ void scat(const float* __restrict__ src, long long lds, const int* __restrict__ idx,
                                const float* __restrict__ wts, float* __restrict__ dst, long long ldd, int n, int accum) {
    const size_t i = blockIdx.x;
    const float* s = src + i * lds;
    float* d = dst + (size_t)idx[i] * ldd;
    const float w = wts ? wts[i] : 1.0f;
    if (accum) { for (int c = threadIdx.x; c < n; c += blockDim.x) d[c] = fmaf(w, s[c], d[c]); }
    else { for (int c = threadIdx.x; c < n; c += blockDim.x) d[c] = w * s[c]; }
}
)KS";

// ------------------------------------------------------------------------------------------------ driver attributes
// cuda.h has no accessor for function attributes / occupancy; the driver is loaded by gpu::init(): ask it directly
// (same approach as linear.cpp).
FARPROC drv(const char* name) {
    HMODULE h = GetModuleHandleA("nvcuda.dll");
    if (!h) die("gemm: nvcuda.dll is not loaded (gpu::init() not called?)");
    FARPROC p = GetProcAddress(h, name);
    if (!p) die("gemm: %s not found in nvcuda.dll", name);
    return p;
}
int func_attr(Fn f, int attr) {
    typedef int(__stdcall * F)(int*, int, void*);
    static F get = (F)(void*)drv("cuFuncGetAttribute");
    int v = 0;
    if (int r = get(&v, attr, f)) die("gemm: cuFuncGetAttribute(%d) failed with CUDA error %d", attr, r);
    return v;
}
int occupancy(Fn f, int threads) {
    typedef int(__stdcall * F)(int*, void*, int, size_t);
    static F get = (F)(void*)drv("cuOccupancyMaxActiveBlocksPerMultiprocessor");
    int v = 0;
    if (int r = get(&v, f, threads, 0)) die("gemm: cuOccupancyMaxActiveBlocksPerMultiprocessor failed with CUDA error %d", r);
    return v;
}
int n_sm() {
    static int n = 0;
    if (!n) {
        typedef int(__stdcall * DevGet)(int*, int);
        typedef int(__stdcall * DevAttr)(int*, int, int);
        int dev = 0, v = 0;
        if (((DevGet)(void*)drv("cuDeviceGet"))(&dev, 0) == 0 && ((DevAttr)(void*)drv("cuDeviceGetAttribute"))(&v, 16, dev) == 0 && v >= 1) n = v;
        else n = 70;
    }
    return n;
}

struct KFn { Fn f = nullptr; int max_threads = 0, regs = 0, occ = 0; };

// ---- GEMM kernels: [kind][config][bk == 16]
const int CFG_NTM[4] = {16, 16, 8, 8}, CFG_NTN[4] = {16, 8, 16, 8};
// Launch-time model used to choose the configuration (fitted on t_gemm --bench, RTX 5070 Ti, 18 Dec):
//   per SM: n = ceil(tiles / SMs) tiles, run in rounds of at most occ resident blocks; a round with r resident blocks
//   takes tile_flops * max(r, CFG_RSAT) / CFG_RATE  (CFG_RATE = flop rate of one SM when saturated, in TFLOP/s per
//   SM; CFG_RSAT = resident blocks needed to saturate it: fewer blocks run latency-bound at CFG_RATE / CFG_RSAT each).
// Measured: 128x128 (one 256-thread block per SM, register-limited) 24 TFLOP/s on the big shapes; 128x64 (3 blocks
// per SM) 27-30; 64x128 26-29; 64x64 24-27. Single-block rates from the 96-row shapes (4-16 blocks on 70 SMs).
const double CFG_RATE[4] = {0.343, 0.414, 0.407, 0.379};
const double CFG_RSAT[4] = {1.0, 2.0, 2.0, 3.2};
// minimum resident blocks per SM requested from the compiler (__launch_bounds__ second argument), 0 = none
const int CFG_MINB[4] = {0, 0, 0, 0};
std::map<std::tuple<int, int, int, int>, KFn> g_gemm;
const KFn& gemm_fn(int kind, int cfg, int bk) {
    const int minb = gemm_tune.min_blocks >= 0 ? gemm_tune.min_blocks : CFG_MINB[cfg];
    KFn& k = g_gemm[std::make_tuple(kind, cfg, bk, minb)];
    if (!k.f) {
        const std::string src = std::string(DEC_SRC) + GEMM_SRC;
        Module* m = compile(strf("gemm_k%d_c%d_bk%d_mb%d", kind, cfg, bk, minb).c_str(), src.c_str(),
                            {strf("KIND=%d", kind), strf("NTM=%d", CFG_NTM[cfg]), strf("NTN=%d", CFG_NTN[cfg]), strf("BK=%d", bk), strf("MINB=%d", minb)});
        k.f = function(m, "gemm");
        k.max_threads = func_attr(k.f, 0);
        k.regs = func_attr(k.f, 4);
        const int nt = CFG_NTM[cfg] * CFG_NTN[cfg];
        if (k.max_threads < nt) die("gemm: kernel kind %d config %d bk %d cannot run %d threads (%d registers)", kind, cfg, bk, nt, k.regs);
        k.occ = occupancy(k.f, nt);
        if (k.occ < 1) die("gemm: kernel kind %d config %d bk %d: occupancy 0", kind, cfg, bk);
    }
    return k;
}
// ---- mat-vec-order kernels: [kind][mv config]
// configs 0-4: 4 x 4 outputs per thread; 5-7: 4 x 2 (half the per-thread state: no register spill)
const int NMV = 8;
const int MV_NTM[NMV] = {16, 16, 8, 32, 8, 16, 8, 16}, MV_NTN[NMV] = {16, 8, 16, 8, 32, 16, 16, 8}, MV_TN[NMV] = {4, 4, 4, 4, 4, 2, 2, 2};
std::mutex g_fn_mu;                      // the kernels that gemm_mv_load / batch_load may compile on another thread
std::map<std::pair<int, int>, KFn> g_gemv;
const KFn& gemv_fn(int kind, int cfg) {
    side_wait();
    std::lock_guard<std::mutex> lk(g_fn_mu);
    KFn& k = g_gemv[std::make_pair(kind, cfg)];
    if (!k.f) {
        const std::string src = std::string(DEC_SRC) + GEMV_SRC;
        Module* m = compile(strf("gemv_k%d_c%d", kind, cfg).c_str(), src.c_str(),
                            {strf("KIND=%d", kind), strf("NTM=%d", MV_NTM[cfg]), strf("NTN=%d", MV_NTN[cfg]), strf("TN=%d", MV_TN[cfg])});
        k.f = function(m, "gemv");
        k.max_threads = func_attr(k.f, 0);
        k.regs = func_attr(k.f, 4);
        const int nt = MV_NTM[cfg] * MV_NTN[cfg];
        if (k.max_threads < nt) die("gemm(mv): kernel kind %d config %d cannot run %d threads (%d registers)", kind, cfg, nt, k.regs);
        k.occ = occupancy(k.f, nt);
        if (k.occ < 1) die("gemm(mv): kernel kind %d config %d: occupancy 0", kind, cfg);
    }
    return k;
}
// ---- wide mat-vec-order kernels: [kind][MG]; block tile (64 * MG) x 32, 256 threads
const int MH_NW = 8, MH_BN = 32;
std::map<std::pair<int, int>, KFn> g_gemh;
Fn g_gemh_prep = nullptr;
dptr g_mh_scr = 0;                       // gemm_mv_scratch
size_t g_mh_bytes = 0;
struct MhX { dptr X = 0; int ldx = 0, K = 0; long long m0 = 0, lt = 0; int M = 0; dptr lim = 0; } g_mh_x;      // what the scratch holds
u32 gemh_shared(int kind, int mg) { return (u32)(MH_BN * 1024 + 2 * mg * MH_NW * (MH_BN / 4) * 128 + (kind == K_FP8 ? MH_BN * 64 : 0)); }
// more than 48 KB of shared memory per block needs the function attribute MAX_DYNAMIC_SHARED_SIZE_BYTES
void set_shared(KFn& k, int sh) {
    typedef int(__stdcall * SetA)(void*, int, int);
    typedef int(__stdcall * Occ)(int*, void*, int, size_t);
    int v = 0;
    if (((SetA)(void*)drv("cuFuncSetAttribute"))(k.f, 8, sh) ||
        ((Occ)(void*)drv("cuOccupancyMaxActiveBlocksPerMultiprocessor"))(&v, k.f, 32 * MH_NW, (size_t)sh)) v = 0;
    k.occ = k.max_threads >= 32 * MH_NW ? v : 0;
}
const KFn& gemh_fn(int kind, int mg) {
    side_wait();
    std::lock_guard<std::mutex> lk(g_fn_mu);
    KFn& k = g_gemh[std::make_pair(kind, mg)];
    if (!k.f) {
        const std::string src = std::string(DEC_SRC) + WIDE_SRC + GEMH_SRC;
        Module* m = compile(strf("gemh_k%d_m%d", kind, mg).c_str(), src.c_str(),
                            {strf("KIND=%d", kind), strf("NW=%d", MH_NW), strf("BN=%d", MH_BN), strf("MG=%d", mg), "VV=2"});
        k.f = function(m, "gemh");
        if (!g_gemh_prep) g_gemh_prep = function(m, "gemh_prep");
        k.max_threads = func_attr(k.f, 0);
        k.regs = func_attr(k.f, 4);
        set_shared(k, (int)gemh_shared(kind, mg));
    }
    return k;
}
// ---- the wide form with decoded weights: [kind][HP][SCL]; block tile 64 x 128, 256 threads
const int MX_BN = 128;
const u32 MX_SHARED = 2 * MH_NW * (MX_BN / 4) * 128;
const size_t MX_PAD = 65536;             // behind a decoded matrix: the last pass prefetches past its end
struct MxFn { KFn k; Fn dec = nullptr, prep = nullptr; };
std::map<std::tuple<int, int, bool>, MxFn> g_gemx;
const MxFn& gemx_fn(int kind, int hp, bool scl) {
    side_wait();
    std::lock_guard<std::mutex> lk(g_fn_mu);
    MxFn& m = g_gemx[std::make_tuple(kind, hp, scl)];
    if (!m.k.f) {
        const std::string src = std::string(DEC_SRC) + WIDE_SRC + GEMX_SRC;
        Module* mod = compile(strf("gemx_k%d_h%d%s", kind, hp, scl ? "_s" : "").c_str(), src.c_str(),
                              {strf("KIND=%d", kind), strf("HP=%d", hp), strf("NW=%d", MH_NW), strf("BN=%d", MX_BN), "UJ=32", strf("SCL=%d", scl ? 1 : 0)});
        m.k.f = function(mod, "gemx"); m.dec = function(mod, "gemx_dec"); m.prep = function(mod, "gemx_prep");
        m.k.max_threads = func_attr(m.k.f, 0);
        m.k.regs = func_attr(m.k.f, 4);
        set_shared(m.k, (int)MX_SHARED);
    }
    return m;
}
// passes of a row; hp = its last warp has 1 to 16 blocks, which one pass holds (not for FP8: gemh may have to read the copy of X)
int mx_passes(int kind, int cols, int* hp) {
    const int nb = cols / 32, r = nb % 32;
    *hp = kind != K_FP8 && r > 0 && r <= 16;
    return 2 * (nb / 32) + (r == 0 ? 0 : *hp ? 1 : 2);
}
size_t mx_weight_bytes(int kind, int rows, int cols) {
    int hp;
    return (size_t)((rows + MX_BN - 1) / MX_BN) * MX_BN * mx_passes(kind, cols, &hp) * 1024;
}
size_t mx_scales_at(int kind, int rows, int cols) { return mx_weight_bytes(kind, rows, cols) + MX_PAD; }      // from the weights
size_t mx_bytes(int kind, int rows, int cols, bool scl) {                // 256 bytes (bounds, flag) + weights + pad (+ block scales + pad)
    return 256 + mx_scales_at(kind, rows, cols) + (scl ? mx_weight_bytes(kind, rows, cols) / 16 + 4096 : 0);
}
// gemm_mv_weights: the matrices decoded since the last gemm_mv_forget, each behind 256 bytes: the two bounds of gemx_dec and
// the flag of gemx_prep
dptr g_mx_buf = 0;
size_t g_mx_cap = 0, g_mx_used = 0;
struct MxW { dptr w; int rows, cols, kind; bool scl; dptr at; size_t off; };
std::vector<MxW> g_mx;
Fn g_decf[4], g_decx;
Fn dec_fn(int kind) {
    if (!g_decf[kind]) {
        const std::string src = std::string(DEC_SRC) + DECK_SRC;
        Module* m = compile(strf("gemm_dec_k%d", kind).c_str(), src.c_str(), {strf("KIND=%d", kind)});
        g_decf[kind] = function(m, "decf");
        if (!g_decx) g_decx = function(m, "decx");
    }
    return g_decf[kind];
}

// ---- element-wise kernels (same block-size rule as linear.cpp's norm_geometry)
KFn make_kfn(Module* m, const char* entry) {
    KFn k;
    k.f = function(m, entry);
    k.max_threads = std::min(1024, func_attr(k.f, 0)) / 32 * 32;
    k.regs = func_attr(k.f, 4);
    if (k.max_threads < 32) die("gemm: kernel %s cannot be launched with a full warp (%d registers)", entry, k.regs);
    return k;
}
std::map<std::tuple<int, int, int>, KFn> g_res;
KFn res_fn(int nu, int nr, int per) {
    side_wait();
    std::lock_guard<std::mutex> lk(g_fn_mu);
    auto key = std::make_tuple(nu, nr, per);
    auto it = g_res.find(key);
    if (it != g_res.end()) return it->second;
    Module* m = compile(strf("gemm_resid_u%d_r%d_p%d", nu, nr, per).c_str(), RES_SRC, {strf("NU=%d", nu), strf("NR=%d", nr), strf("PER=%d", per)});
    return g_res[key] = make_kfn(m, "resid");
}
std::map<int, KFn> g_norm;
KFn norm_fn(int per) {
    side_wait();
    std::lock_guard<std::mutex> lk(g_fn_mu);
    auto it = g_norm.find(per);
    if (it != g_norm.end()) return it->second;
    Module* m = compile(strf("gemm_rmsnorm_p%d", per).c_str(), NORM_SRC, {strf("PER=%d", per)});
    return g_norm[per] = make_kfn(m, "rmsn");
}
template <class GetFn> KFn norm_geometry(int width, GetFn get, int* T) {
    int t = linear_tune.resid_threads > 0 ? linear_tune.resid_threads : 1024;
    if (t % 32 != 0 || t < 32 || t > 1024) die("linear_tune.resid_threads = %d must be a multiple of 32 in [32, 1024]", t);
    t = std::min(t, (width + 31) / 32 * 32);
    for (;;) {
        const KFn k = get((width + t - 1) / t);
        if (t <= k.max_threads) { *T = t; return k; }
        if (t == 32) die("gemm: no launchable geometry for a norm of width %d", width);
        t = std::max(32, (t / 2 + 31) / 32 * 32);
    }
}
Fn g_sinit, g_add2, g_gath, g_scat;
void elt_init() {
    side_wait();
    std::lock_guard<std::mutex> lk(g_fn_mu);
    if (g_sinit) return;
    Module* m = compile("gemm_elt", ELT_SRC);
    g_sinit = function(m, "sinitb");
    g_add2 = function(m, "add2b");
    g_gath = function(m, "gath");
    g_scat = function(m, "scat");
}
u32 grid_for(size_t n, u32 block) { return (u32)std::min<size_t>((n + block - 1) / block, (size_t)n_sm() * 32); }

bool overlaps(dptr a, size_t na, dptr b, size_t nb) { return a && b && na && nb && a < b + nb && b < a + na; }
const char* kname(int k) { static const char* n[4] = {"FP8", "BF16", "F32", "P12"}; return n[k]; }

// ---- operand description shared by gemm / gemm_f32 / decode
struct WOp { int kind, rows, cols; dptr w, s, xp, xe; long long rbw; };

// Packed-12: the exception entries follow rowptr[rows + 1] in the table at Mat::s (linear.cpp). That holds only for
// a WHOLE matrix; a row-prefix view (rows < the packed rows) would put them elsewhere. Whole-ness is verified once
// per (w, s, rows, cols): mat_vram_bytes() (whole allocation) must equal the size of a whole matrix of this shape
// with rowptr[rows] exceptions (4-byte download). A view or an unknown layout dies.
// The cache remembers the allocation size it verified and compares it on EVERY call (a host-side registry lookup, no
// download): a matrix released and another one uploaded at the same addresses (the cached verdict of
// the old matrix would otherwise let a row-prefix view of the new one through, reading its exceptions at the wrong
// address) has a different size and is verified again.
std::map<std::tuple<dptr, dptr, int, int>, size_t> g_p12_ok;
WOp make_op(const Mat& W, const char* who) {
    if (W.kind != MatKind::FP8 && W.kind != MatKind::BF16) die("%s: unknown matrix kind %d", who, (int)W.kind);
    if (W.rows <= 0 || W.cols <= 0 || W.cols % 32) die("%s: bad matrix shape %d x %d (cols must be a positive multiple of 32)", who, W.rows, W.cols);
    if (!W.w || (W.w & 15)) die("%s: weight pointer 0x%llx is null or not 16-byte aligned", who, W.w);
    if (mat_is_cols(W)) die("%s: the %d x %d matrix is column-stored (linear.h mat_upload_cols): use mat_cols_to_rows first", who, W.rows, W.cols);
    WOp o{};
    o.rows = W.rows; o.cols = W.cols; o.w = W.w;
    if (W.kind == MatKind::FP8) {
        if (!W.s) die("%s: FP8 matrix without scale bytes", who);
        o.kind = K_FP8; o.s = W.s; o.rbw = W.cols;
        return o;
    }
    if (!mat_is_p12(W)) { o.kind = K_BF16; o.rbw = 2LL * W.cols; return o; }   // (mat_is_p12 dies on a bad pointer)
    o.kind = K_P12;
    o.rbw = (long long)p12_row_bytes(W.cols);
    o.xp = W.s;
    o.xe = W.s + 4 * ((size_t)W.rows + 1);
    auto key = std::make_tuple(W.w, W.s, W.rows, W.cols);
    const size_t have = mat_vram_bytes(W);
    auto it = g_p12_ok.find(key);
    if (it == g_p12_ok.end() || it->second != have) {
        u32 nx = 0, r0 = 1;
        download(&r0, W.s, 4);
        download(&nx, W.s + 4 * (size_t)W.rows, 4);
        const size_t whole = (size_t)W.rows * (size_t)o.rbw + 64 + 4 * ((size_t)W.rows + 1 + nx) + 64;
        if (r0 != 0 || have != whole)
            die("%s: packed-12 matrix %d x %d is not a whole packed matrix (row-prefix view, or a packed layout this module "
                "does not know: %zu device bytes, expected %zu): use the whole matrix or mat_decode_f32", who, W.rows, W.cols,
                have, whole);
        g_p12_ok[key] = have;
    }
    return o;
}

GemmPlan plan_impl(int kind, int N, int K, int M) {
    if (gemm_tune.config < -1 || gemm_tune.config > 3) die("gemm_tune.config = %d (must be -1..3)", gemm_tune.config);
    if (gemm_tune.bk != 0 && gemm_tune.bk != 8 && gemm_tune.bk != 16) die("gemm_tune.bk = %d (must be 0, 8 or 16)", gemm_tune.bk);
    if (gemm_tune.group_m < 1) die("gemm_tune.group_m = %d", gemm_tune.group_m);
    const int bk = gemm_tune.bk ? gemm_tune.bk : 16;
    const int sms = n_sm();
    int best = -1;
    double best_cost = 0;
    for (int c = 0; c < 4; c++) {
        if (gemm_tune.config >= 0 && c != gemm_tune.config) continue;
        const KFn& k = gemm_fn(kind, c, bk);
        const long long bm = 8 * CFG_NTM[c], bn = 8 * CFG_NTN[c];
        const long long tiles = ((M + bm - 1) / bm) * ((N + bn - 1) / bn);
        const long long per_sm = (tiles + sms - 1) / sms;
        const long long full = per_sm / k.occ, rest = per_sm % k.occ;
        const double tile = (double)(bm * bn);
        double cost = (double)full * tile * std::max((double)k.occ, CFG_RSAT[c]) / CFG_RATE[c];
        if (rest) cost += tile * std::max((double)rest, CFG_RSAT[c]) / CFG_RATE[c];
        if (best < 0 || cost < best_cost * 0.999) { best = c; best_cost = cost; }
    }
    const KFn& k = gemm_fn(kind, best, bk);
    GemmPlan p;
    p.config = best; p.bk = bk; p.bm = 8 * CFG_NTM[best]; p.bn = 8 * CFG_NTN[best];
    p.threads = CFG_NTM[best] * CFG_NTN[best];
    const long long blocks = (long long)((M + p.bm - 1) / p.bm) * ((N + p.bn - 1) / p.bn);
    if (blocks > 0x7FFFFFFFLL) die("gemm: %lld thread blocks (M = %d, N = %d)", blocks, M, N);
    p.blocks = (int)blocks; p.occupancy = k.occ; p.regs = k.regs;
    return p;
}

// ---- GEMM_MV: the column segmentation of gpu::mv (linear.cpp mv_impl) on a matrix of this kind / width, with or without
// the fused activation, at batch gemm_tune.mv_batch: 32-column blocks per segment.
std::map<std::tuple<int, int, int, int>, int> g_segnb;
int mv_segnb(int kind, int cols, bool act) {
    const int B = gemm_tune.mv_batch;
    if (B < 1 || B > 4) die("gemm_tune.mv_batch = %d (must be 1..4)", B);
    auto key = std::make_tuple(kind, cols, act ? 1 : 0, B);
    auto it = g_segnb.find(key);
    if (it != g_segnb.end()) return it->second;
    const int ru = B == 1 ? 1 : 2;          // mv_geom: RU = 1 at B = 1, else 2 with an even R (mv_impl keeps it)
    int plain, last;
    if (kind == K_P12) { plain = mv_info_p12(B, ru, false).max_threads; last = act ? mv_info_p12(B, ru, true).max_threads : plain; }
    else {
        const MatKind mk = kind == K_FP8 ? MatKind::FP8 : MatKind::BF16;   // decoded fp32 matrices: the plain BF16 kernel's geometry
        plain = mv_info(mk, B, ru, false).max_threads; last = act ? mv_info(mk, B, ru, true).max_threads : plain;
    }
    // linear.cpp mv_impl, verbatim
    const int nbt = cols / 32;
    const int tmax = std::min(plain, last);
    const int nseg0 = (nbt + tmax - 1) / tmax;
    const int segnb = std::min(tmax, ((nbt + nseg0 - 1) / nseg0 + 31) / 32 * 32);
    return g_segnb[key] = segnb;
}
// tile configuration of the mat-vec-order kernel. Measured (t_gemm --bench-mv): every
// configuration runs at 12-16 TFLOP/s on the Nano shapes; config 0 (64x64) is the best or within 3 % of it on every
// shape with >= 256 rows, config 6 (32x32, 3 blocks per SM) on the 96- and 132-row shapes (more blocks in flight).
int mv_plan(int kind, int N, int M) {
    (void)kind; (void)M;
    if (gemm_tune.mv_config < -1 || gemm_tune.mv_config >= NMV) die("gemm_tune.mv_config = %d (must be -1..7)", gemm_tune.mv_config);
    if (gemm_tune.mv_config >= 0) return gemm_tune.mv_config;
    return N < 256 ? 6 : 0;
}

dptr mx_find(dptr w, int rows, int cols, int kind, bool scl) {
    for (const MxW& d : g_mx) if (d.w == w && d.rows == rows && d.cols == cols && d.kind == kind && d.scl == scl) return d.at;
    return 0;
}
// Room for a decoded matrix in g_mx (all the others make room when it is full); 0 = no memory lent, or too little for it.
dptr mx_room(dptr w, int rows, int cols, int kind, int hp, bool scl) {
    const size_t need = mx_bytes(kind, rows, cols, scl);
    if (!g_mx_buf || need > g_mx_cap || gemx_fn(kind, hp, scl).k.occ < 1) return 0;
    if (g_mx_used + need > g_mx_cap) { g_mx.clear(); g_mx_used = 0; g_mh_x = MhX(); }
    const dptr lim = g_mx_buf + g_mx_used;
    if (kind == K_FP8) fill8(lim, 0, 12);
    g_mx.push_back({w, rows, cols, kind, scl, lim + 256, g_mx_used});
    g_mx_used += (need + 255) / 256 * 256;
    return lim + 256;
}
// Decodes the rows of v into those from r0 (a multiple of MX_BN) on of a matrix of `rows` rows that has its room at `at`.
void mx_decode(const WOp& v, int r0, int rows, dptr at, int hp, bool scl) {
    int N = v.rows, K = v.cols, h, np = mx_passes(v.kind, K, &h);
    dptr W = v.w, S = v.s, lim = at - 256, WB = at + (dptr)((size_t)r0 * np * 1024), SB = at + mx_scales_at(v.kind, rows, K) + (dptr)((size_t)r0 * np * 64);
    long long rbw = v.rbw;
    void* a[] = {&W, &rbw, &S, &WB, &lim, &N, &K, &np, &SB};
    launch(gemx_fn(v.kind, hp, scl).dec, (u32)((N + MX_BN - 1) / MX_BN), 1, 1, 256, 1, 1, 0, a);
    g_launches++;
}
// The weights of w decoded for gemx, from g_mx or added to it; 0 = no room.
dptr mx_weights(const WOp& w, int hp, bool scl) {
    dptr at = mx_find(w.w, w.rows, w.cols, w.kind, scl);
    if (at) return at;
    at = mx_room(w.w, w.rows, w.cols, w.kind, hp, scl);
    if (at) mx_decode(w, 0, w.rows, at, hp, scl);
    return at;
}

// Whether products of this matrix can take the wide form: the scratch, whole 256-column groups, >= 256 outputs (smaller
// products do not fill the GPU with its large tiles), one column segment; and the rows of X that go through the scratch at once
bool wide_ok(int kind, int rows, int cols, bool act) {
    return g_mh_scr && kind != K_F32 && cols % 256 == 0 && rows >= 256 && gemm_tune.mv_config < 0 && mv_segnb(kind, cols, act) >= cols / 32;
}
long long wide_fit(int cols) { return (long long)(g_mh_bytes / ((size_t)((cols + 1023) / 1024 * 1024) * 4)) / 256 * 256; }
// Kernel-duration rule: one launch performs at most gemm_tune.max_launch_flop flops (rounded up to whole 128-row
// tiles), so that no launch keeps the GPU (which also drives the display) busy for long. Each output is computed by
// exactly one launch with the same chain, so the split never changes a result.
long long launch_rows(int rows, int cols, int M) {
    if (!(gemm_tune.max_launch_flop > 0)) die("gemm_tune.max_launch_flop = %g must be positive", gemm_tune.max_launch_flop);
    const double rows_fit = std::min(gemm_tune.max_launch_flop / (2.0 * (double)rows * (double)cols), (double)M);
    return std::max<long long>(rows_fit >= (double)M ? (long long)M : (long long)rows_fit / 128 * 128, 128);
}

// The wide form of GEMM_MV: true = done; false: the plain mat-vec-order kernel runs.
bool mv_wide(const WOp& w, dptr X, int ldx, dptr Y, int ldy, int M, unsigned flags, f32 clamp, long long chunk, bool same_x, bool tiny) {
    const bool act = (flags & GEMM_ACT) != 0, acc = (flags & GEMM_ACCUM) != 0;
    if (!wide_ok(w.kind, w.rows, w.cols, act)) return false;
    const int nbt = w.cols / 32, Kt = (w.cols + 1023) / 1024 * 1024;
    const long long fit = wide_fit(w.cols);
    if (fit < 256) return false;
    chunk = std::min(fit, std::max(256LL, chunk / 256 * 256));
    for (int mg : {4, 2}) if (gemh_fn(w.kind, mg).occ < 1) return false;
    int hp = 0, np = mx_passes(w.kind, w.cols, &hp);
    const bool scl = tiny && w.kind == K_FP8;
    dptr WB = mx_weights(w, hp, scl);                                    // the decoded weights, 0 = none (gemh)
    for (long long m0 = 0; m0 < M; m0 += chunk) {
        int Mc = (int)std::min<long long>(chunk, M - m0), K = w.cols, N = w.rows;
        long long lx = ldx, lt = Kt, ly = ldy, rbw = w.rbw;
        dptr Xc = X + (size_t)m0 * ldx * 4, Yc = Y + (size_t)m0 * ldy * 4, Xt = g_mh_scr, W = w.w, S = w.s, XP = w.xp, XE = w.xe, flag = 0;
        int gm = gemm_tune.group_m, kf = (acc ? 1 : 0) | (act ? 2 : 0) | (w.kind == K_P12 ? 4 : 0);
        float cl = clamp;
        if (WB) {
            const MxFn& x = gemx_fn(w.kind, hp, scl);
            dptr lim = WB - 256, SB = WB + mx_scales_at(w.kind, w.rows, w.cols);
            flag = lim + 8;
            lt = (long long)np * 512;
            if (!(same_x && g_mh_x.X == X && g_mh_x.ldx == ldx && g_mh_x.K == K && g_mh_x.m0 == m0 && g_mh_x.M == Mc && g_mh_x.lt == lt && (w.kind != K_FP8 || g_mh_x.lim == lim))) {
                void* a[] = {&Xc, &lx, &Xt, &lt, &K, &lim, &flag};
                launch(x.prep, (u32)np, (u32)Mc, 1, 128, 1, 1, 0, a);
                g_mh_x.X = X; g_mh_x.ldx = ldx; g_mh_x.K = K; g_mh_x.m0 = m0; g_mh_x.M = Mc; g_mh_x.lt = lt; g_mh_x.lim = lim;
            }
            if (w.kind != K_FP8 || scl) flag = 0;
            int nwf = nbt / 32, tiles_m = (Mc + 63) / 64, tiles_n = (N + MX_BN - 1) / MX_BN;
            void* args[] = {&Xc, &lx, &WB, &XP, &XE, &Yc, &ly, &Mc, &N, &np, &nwf, &tiles_m, &tiles_n, &gm, &kf, &cl, &Xt, &lt, &flag, &SB};
            launch(x.k.f, (u32)tiles_m * (u32)tiles_n, 1, 1, 32 * MH_NW, 1, 1, MX_SHARED, args);
            g_launches += 2;
            if (!flag) continue;                                         // FP8: gemh behind it runs only if the flag is up
        } else if (!(same_x && g_mh_x.lt == lt && g_mh_x.X == X && g_mh_x.ldx == ldx && g_mh_x.K == K && g_mh_x.m0 == m0 && g_mh_x.M == Mc)) {
            void* a[] = {&Xc, &lx, &Xt, &lt, &K};
            launch(g_gemh_prep, (u32)(Kt / 1024), (u32)Mc, 1, 256, 1, 1, 0, a);
            g_mh_x.X = X; g_mh_x.ldx = ldx; g_mh_x.K = K; g_mh_x.m0 = m0; g_mh_x.M = Mc; g_mh_x.lt = lt; g_mh_x.lim = 0;
        }
        // tile height: rounds of one block per SM; a block costs its row groups plus about 1/3 of one for the weights
        int mg = 4;
        double best = 0;
        for (int c : {4, 2}) {
            const long long b = (long long)((Mc + 64 * c - 1) / (64 * c)) * ((N + MH_BN - 1) / MH_BN);
            const double t = (double)((b + n_sm() - 1) / n_sm()) * (std::min((double)c, Mc / 64.0) + 0.33);
            if (best == 0 || t < best) { best = t; mg = c; }
        }
        const KFn& k = gemh_fn(w.kind, mg);
        int jb0 = 0, nbs = nbt, tiles_m = (Mc + 64 * mg - 1) / (64 * mg), tiles_n = (N + MH_BN - 1) / MH_BN;
        const long long blocks = (long long)tiles_m * tiles_n;
        if (blocks > 0x7FFFFFFFLL) die("gemm(mv): %lld thread blocks (M = %d, N = %d)", blocks, Mc, N);
        void* args[] = {&Xc, &lx, &W, &rbw, &S, &XP, &XE, &Yc, &ly, &Mc, &N, &K, &jb0, &nbs, &tiles_m, &tiles_n, &gm, &kf, &cl, &Xt, &lt, &flag};
        launch(k.f, (u32)blocks, 1, 1, 32 * MH_NW, 1, 1, gemh_shared(w.kind, mg), args);
        g_launches += 2;
    }
    return true;
}

void gemm_run(const WOp& w, dptr X, int ldx, dptr Y, int ldy, int M, unsigned flags, f32 clamp, const char* who) {
    if (M < 1) die("%s: M = %d", who, M);
    if (!X || !Y) die("%s: null device pointer (X = 0x%llx, Y = 0x%llx)", who, X, Y);
    if ((X & 15) || ldx % 4 || ldx < w.cols) die("%s: X = 0x%llx must be 16-byte aligned with ldx (%d) %% 4 == 0 and ldx >= cols (%d)", who, X, ldx, w.cols);
    if ((Y & 3) || ldy < w.rows) die("%s: Y = 0x%llx must be 4-byte aligned with ldy (%d) >= rows (%d)", who, Y, ldy, w.rows);
    if (flags & ~(GEMM_ACCUM | GEMM_ACT | GEMM_MV | GEMM_SAME_X | GEMM_TINY)) die("%s: unknown flags 0x%x", who, flags);
    if ((flags & GEMM_ACT) && !(clamp > 0.0f)) die("%s: GEMM_ACT needs clamp > 0 (got %g)", who, (double)clamp);
    const size_t xb = ((size_t)(M - 1) * ldx + w.cols) * 4, yb = ((size_t)(M - 1) * ldy + w.rows) * 4;
    if (overlaps(X, xb, Y, yb)) die("%s: Y [0x%llx, +%zu bytes) overlaps X [0x%llx, +%zu bytes)", who, Y, yb, X, xb);
    // the weights are read while Y is written (every format; the kernel's pointers are __restrict__)
    if (overlaps(w.w, (size_t)w.rows * (size_t)w.rbw, Y, yb) || (w.kind == K_FP8 && overlaps(w.s, (size_t)w.rows * (size_t)(w.cols / 32), Y, yb)))
        die("%s: Y [0x%llx, +%zu bytes) overlaps the weights", who, Y, yb);
    const long long chunk = launch_rows(w.rows, w.cols, M);
    const bool same_x = (flags & GEMM_SAME_X) != 0, tiny = (flags & GEMM_TINY) != 0;
    flags &= ~(GEMM_SAME_X | GEMM_TINY);
    if ((flags & GEMM_MV) && mv_wide(w, X, ldx, Y, ldy, M, flags, clamp, chunk, same_x, tiny)) return;
    if (flags & GEMM_MV) {
        // mat-vec order: one launch per column segment of gpu::mv (one for every Nano shape) and per M chunk
        const bool act = (flags & GEMM_ACT) != 0, acc = (flags & GEMM_ACCUM) != 0;
        const int nbt = w.cols / 32, segnb = mv_segnb(w.kind, w.cols, act), nseg = (nbt + segnb - 1) / segnb;
        if (nseg > 1 && acc) die("%s: GEMM_MV with GEMM_ACCUM on a row that gpu::mv splits in %d column segments is not supported", who, nseg);
        for (long long m0 = 0; m0 < M; m0 += chunk) {
            int Mc = (int)std::min<long long>(chunk, M - m0);
            dptr Xc = X + (size_t)m0 * ldx * 4, Yc = Y + (size_t)m0 * ldy * 4;
            const int cfg = mv_plan(w.kind, w.rows, Mc);
            const KFn& k = gemv_fn(w.kind, cfg);
            const int bm = 4 * MV_NTM[cfg], bn = MV_TN[cfg] * MV_NTN[cfg], nt = MV_NTM[cfg] * MV_NTN[cfg];
            long long lx = ldx, ly = ldy, rbw = w.rbw;
            dptr W = w.w, S = w.s, XP = w.xp, XE = w.xe;
            int N = w.rows, K = w.cols;
            int tiles_m = (Mc + bm - 1) / bm, tiles_n = (N + bn - 1) / bn, gm = gemm_tune.group_m;
            const long long blocks = (long long)tiles_m * tiles_n;
            if (blocks > 0x7FFFFFFFLL) die("%s: %lld thread blocks (M = %d, N = %d)", who, blocks, Mc, N);
            float cl = clamp;
            for (int s = 0; s < nseg; s++) {
                int jb0 = s * segnb, nbs = std::min(segnb, nbt - jb0);
                int kf = (s == 0 ? (acc ? 1 : 0) : 1) | (s == nseg - 1 && act ? 2 : 0) | (s == 0 && w.kind == K_P12 ? 4 : 0);
                void* args[] = {&Xc, &lx, &W, &rbw, &S, &XP, &XE, &Yc, &ly, &Mc, &N, &K, &jb0, &nbs, &tiles_m, &tiles_n, &gm, &kf, &cl};
                launch(k.f, (u32)blocks, 1, 1, (u32)nt, 1, 1, 0, args);
                g_launches++;
            }
        }
        return;
    }
    for (long long m0 = 0; m0 < M; m0 += chunk) {
        int Mc = (int)std::min<long long>(chunk, M - m0);
        dptr Xc = X + (size_t)m0 * ldx * 4, Yc = Y + (size_t)m0 * ldy * 4;
        const GemmPlan p = plan_impl(w.kind, w.rows, w.cols, Mc);
        const KFn& k = gemm_fn(w.kind, p.config, p.bk);
        long long lx = ldx, ly = ldy, rbw = w.rbw;
        dptr W = w.w, S = w.s, XP = w.xp, XE = w.xe;
        int N = w.rows, K = w.cols;
        int tiles_m = (Mc + p.bm - 1) / p.bm, tiles_n = (N + p.bn - 1) / p.bn, gm = gemm_tune.group_m;
        int fl = (int)flags, vec = (ldy % 4 == 0 && (Yc & 15) == 0) ? 1 : 0;
        float cl = clamp;
        void* args[] = {&Xc, &lx, &W, &rbw, &S, &XP, &XE, &Yc, &ly, &Mc, &N, &K, &tiles_m, &tiles_n, &gm, &fl, &cl, &vec};
        launch(k.f, (u32)p.blocks, 1, 1, (u32)p.threads, 1, 1, 0, args);
        g_launches++;
    }
}

} // namespace

// ------------------------------------------------------------------------------------------------ public API
GemmPlan gemm_plan(MatKind kind, bool f32_weights, int rows, int cols, int M) {
    if (rows < 1 || cols < 32 || cols % 32 || M < 1) die("gemm_plan: bad shape rows %d cols %d M %d", rows, cols, M);
    const int k = f32_weights ? K_F32 : kind == MatKind::FP8 ? K_FP8 : K_BF16;
    return plan_impl(k, rows, cols, M);
}

GemmPlan gemm_plan(const Mat& W, int M) {
    if (M < 1) die("gemm_plan: M = %d", M);
    const WOp o = make_op(W, "gemm_plan");
    return plan_impl(o.kind, o.rows, o.cols, M);
}

GemmPlan gemm_plan_mv(const Mat& W, int M) {
    if (M < 1) die("gemm_plan_mv: M = %d", M);
    const WOp o = make_op(W, "gemm_plan_mv");
    const int c = mv_plan(o.kind, o.rows, M);
    const KFn& k = gemv_fn(o.kind, c);
    GemmPlan p;
    p.config = c; p.bk = 32; p.bm = 4 * MV_NTM[c]; p.bn = MV_TN[c] * MV_NTN[c]; p.threads = MV_NTM[c] * MV_NTN[c];
    p.blocks = (int)(((long long)(M + p.bm - 1) / p.bm) * ((o.rows + p.bn - 1) / p.bn));
    p.occupancy = k.occ; p.regs = k.regs;
    return p;
}

void gemm_ex(const Mat& W, dptr X, int ldx, dptr Y, int ldy, int M, unsigned flags, f32 clamp) {
    gemm_run(make_op(W, "gemm"), X, ldx, Y, ldy, M, flags, clamp, "gemm");
}
void gemm(const Mat& W, dptr X, dptr Y, int M) { gemm_ex(W, X, W.cols, Y, W.rows, M, 0, 0.0f); }

void gemm_range(const Mat& W, int r0, int nr, dptr X, int ldx, dptr Y, int ldy, int M, unsigned flags, f32 clamp) {
    if (r0 < 0 || nr < 1 || r0 > W.rows - nr) die("gemm_range: rows [%d, %d + %d) of a %d-row matrix", r0, r0, nr, W.rows);
    WOp o = make_op(W, "gemm_range");          // a packed-12 matrix is verified WHOLE here
    if (o.kind == K_P12) {
        o.xp += 4 * (size_t)r0;                 // rowptr of the range (entries are absolute indices into the table)
    } else if (o.kind == K_FP8) {
        o.s += (size_t)r0 * (size_t)(W.cols / 32);
    }
    o.w += (size_t)r0 * (size_t)o.rbw;
    if (o.w & 15) die("gemm_range: rows from %d of a %d x %d matrix are not 16-byte aligned", r0, W.rows, W.cols);
    o.rows = nr;
    gemm_run(o, X, ldx, Y, ldy, M, flags, clamp, "gemm_range");
}

void gemm_mv_scratch(dptr p, size_t bytes) {
    if (p & 15) die("gemm_mv_scratch: 0x%llx is not 16-byte aligned", p);
    g_mh_scr = p;
    g_mh_bytes = p ? bytes : 0;
    g_mh_x = MhX();
}

size_t gemm_mv_weights_bytes(const Mat& W, bool tiny) {
    if (W.cols % 256 || W.rows < 256 || W.cols <= 0) return 0;
    const int kind = W.kind == MatKind::FP8 ? K_FP8 : K_BF16;
    return (mx_bytes(kind, W.rows, W.cols, tiny && kind == K_FP8) + 255) / 256 * 256;
}

void gemm_mv_weights(dptr p, size_t bytes) {
    if (p & 255) die("gemm_mv_weights: 0x%llx is not 256-byte aligned", p);
    g_mx_buf = p;
    g_mx_cap = p ? bytes : 0;
    gemm_mv_forget();
}

void gemm_mv_forget() {
    g_mx.clear();
    g_mx_used = 0;
    g_mh_x = MhX();
}

void gemm_mv_forget_at(dptr w) {
    for (MxW& d : g_mx) if (d.w == w) d.w = 0;
    while (!g_mx.empty() && !g_mx.back().w) { g_mx_used = g_mx.back().off; g_mx.pop_back(); }      // (one with others behind it keeps its place until the memory is full)
    g_mh_x = MhX();
}

MvParts gemm_mv_parts(dptr key, int rows, int cols) {
    if (!key || rows < 1 || cols < 32 || cols % 32) die("gemm_mv_parts: a %d x %d matrix at 0x%llx", rows, cols, key);
    if (!g_mx_buf || !wide_ok(K_FP8, rows, cols, false) || wide_fit(cols) < 256) return MvParts::None;
    for (int mg : {4, 2}) if (gemh_fn(K_FP8, mg).occ < 1) return MvParts::None;       // (mv_wide asks for it)
    if (mx_find(key, rows, cols, K_FP8, true)) return MvParts::Ready;
    int hp = 0;
    mx_passes(K_FP8, cols, &hp);
    return mx_room(key, rows, cols, K_FP8, hp, true) ? MvParts::Empty : MvParts::None;
}
void gemm_mv_part(dptr key, int rows, int cols, const Mat& part, int r0) {
    const WOp v = make_op(part, "gemm_mv_part");
    if (r0 < 0 || r0 % MX_BN || v.kind != K_FP8 || v.cols != cols || v.rows > rows - r0) die("gemm_mv_part: %d rows from %d on of a %d x %d matrix", v.rows, r0, rows, cols);
    const dptr at = mx_find(key, rows, cols, K_FP8, true);
    if (!at) die("gemm_mv_part: no room was taken for this matrix");
    int hp = 0;
    mx_passes(K_FP8, cols, &hp);
    mx_decode(v, r0, rows, at, hp, true);
}
void gemm_mv_parts_run(dptr key, int rows, int cols, dptr X, int ldx, dptr Y, int ldy, int M) {
    if (M < 1 || !X || !Y || (X & 15) || ldx % 4 || ldx < cols || (Y & 3) || ldy < rows) die("gemm_mv_parts_run: M = %d, ldx = %d, ldy = %d for a %d x %d matrix", M, ldx, ldy, rows, cols);
    if (overlaps(X, ((size_t)(M - 1) * ldx + cols) * 4, Y, ((size_t)(M - 1) * ldy + rows) * 4)) die("gemm_mv_parts_run: Y overlaps X");
    if (!mx_find(key, rows, cols, K_FP8, true)) die("gemm_mv_parts_run: this matrix is not decoded");
    WOp w{};
    w.kind = K_FP8; w.rows = rows; w.cols = cols; w.w = key;
    if (!mv_wide(w, X, ldx, Y, ldy, M, 0, 0.0f, launch_rows(rows, cols, M), false, true)) die("gemm_mv_parts_run: the wide form does not run");
}

MvForm gemm_mv_form(const Mat& W) {
    if (W.kind == MatKind::FP8) return {K_FP8, W.cols};
    if (mat_is_mix11(W)) return {K_P12, W.cols};   // (the pass opens it to 12-bit rows, mix11.h)
    // make_op checks a packed matrix once, with two copies from the device: done here, before anything is queued. Inside the
    // first pass each of them waits for the GPU (0.3 s for 4,000 tokens)
    return {mat_is_p12(W) ? make_op(W, "gemm_mv_form").kind : K_BF16, W.cols};
}
void gemm_mv_load(MvForm W, int nr, bool decoded, bool tiny) {
    const int kind = W.kind;
    gemv_fn(kind, mv_plan(kind, nr, 1));           // (matrices that the wide form takes too: requests of fewer than 256 tokens)
    if (W.cols % 256 || nr < 256) return;
    for (int mg : {4, 2}) gemh_fn(kind, mg);
    if (!decoded) return;
    int hp = 0;
    mx_passes(kind, W.cols, &hp);
    gemx_fn(kind, hp, tiny && kind == K_FP8);
}

void batch_load(int H, int L) {
    elt_init();
    int T;
    for (int k : {1, 10, 11, 20}) norm_geometry(H, [&](int per) { return res_fn(k / 10, k % 10, per); }, &T);   // updates written, rows read
    norm_geometry(L, [&](int per) { return norm_fn(per); }, &T);
}

int gemm_mv_segment(const Mat& W, bool act) {
    const WOp o = make_op(W, "gemm_mv_segment");
    return mv_segnb(o.kind, o.cols, act);
}

void gemm_f32(const MatF32& W, dptr X, int ldx, dptr Y, int ldy, int M, unsigned flags, f32 clamp) {
    if (W.rows <= 0 || W.cols <= 0 || W.cols % 32) die("gemm_f32: bad matrix shape %d x %d", W.rows, W.cols);
    if (!W.w || (W.w & 15)) die("gemm_f32: weight pointer 0x%llx is null or not 16-byte aligned", W.w);
    WOp o{};
    o.kind = K_F32; o.rows = W.rows; o.cols = W.cols; o.w = W.w; o.rbw = 4LL * W.cols;
    gemm_run(o, X, ldx, Y, ldy, M, flags, clamp, "gemm_f32");
}

void ffn_batch(const Mat& W1, const Mat& W2, dptr X, dptr tmp, dptr Y, int M, f32 clamp, unsigned order) {
    if (order & ~GEMM_MV) die("ffn_batch: order 0x%x (0 or GEMM_MV)", order);
    if (W2.cols != W1.rows) die("ffn_batch: W2.cols = %d does not match W1.rows = %d", W2.cols, W1.rows);
    if (!(clamp > 0.0f)) die("ffn_batch: clamp = %g must be positive", (double)clamp);
    if (M < 1) die("ffn_batch: M = %d", M);
    const size_t tb = (size_t)M * W1.rows * 4;
    if (overlaps(tmp, tb, X, (size_t)M * W1.cols * 4) || overlaps(tmp, tb, Y, (size_t)M * W2.rows * 4))
        die("ffn_batch: tmp overlaps X or Y");
    gemm_ex(W1, X, W1.cols, tmp, W1.rows, M, GEMM_ACT | order, clamp);
    gemm_ex(W2, tmp, W2.cols, Y, W2.rows, M, order, 0.0f);
}

size_t mat_f32_bytes(const Mat& W) { return (size_t)W.rows * (size_t)W.cols * 4; }

MatF32 mat_decode_f32(const Mat& W, dptr dst) {
    const WOp o = make_op(W, "mat_decode_f32");
    if (!dst || (dst & 15)) die("mat_decode_f32: destination 0x%llx is null or not 16-byte aligned", dst);
    const size_t nb = mat_f32_bytes(W);
    if (overlaps(dst, nb, W.w, (size_t)W.rows * (size_t)o.rbw)) die("mat_decode_f32: destination overlaps the matrix");
    Fn f = dec_fn(o.kind);
    dptr w = o.w, s = o.s, d = dst;
    long long rbw = o.rbw;
    int rows = o.rows, K = o.cols;
    const size_t units = (size_t)rows * (K / 4);
    void* args[] = {&w, &rbw, &s, &d, &rows, &K};
    launch(f, grid_for(units, 256), 1, 1, 256, 1, 1, 0, args);
    if (o.kind == K_P12) {
        dptr xp = o.xp, xe = o.xe;
        void* a2[] = {&xp, &xe, &d, &rows, &K};
        launch(g_decx, (u32)((rows + 127) / 128), 1, 1, 128, 1, 1, 0, a2);
    }
    MatF32 m;
    m.rows = W.rows; m.cols = W.cols; m.w = dst;
    return m;
}

// ---- element-wise
void streams_init_batch(dptr S, dptr e, int M, int H) {
    if (M < 1 || H < 1) die("streams_init_batch: M = %d, H = %d", M, H);
    if (!S || !e) die("streams_init_batch: null device pointer");
    const size_t total = (size_t)3 * M * H;
    if (overlaps(S, total * 4, e, (size_t)M * H * 4)) die("streams_init_batch: the embedding overlaps the streams");
    elt_init();
    void* args[] = {&S, &e, &H, (void*)&total};
    launch(g_sinit, grid_for(total, 256), 1, 1, 256, 1, 1, 0, args);
}

void residual_batch(dptr S, int M, int H, dptr u, dptr u2, const f32* w, const f32* rho, const Read* reads, int n_reads, f32 eps) {
    if (M < 1) die("residual_batch: M = %d", M);
    if (H < 1 || H > 65536) die("residual_batch: H = %d outside 1..65536", H);
    if (n_reads < 0 || n_reads > 2) die("residual_batch: n_reads = %d outside 0..2", n_reads);
    if (!S) die("residual_batch: null stream pointer");
    if (!u && u2) { u = u2; u2 = 0; }
    const int nu = u ? (u2 ? 2 : 1) : 0;
    if (nu == 0 && n_reads == 0) return;
    if (nu && (!w || !rho)) die("residual_batch: write requested without w / rho");
    if (n_reads && !reads) die("residual_batch: n_reads = %d without reads", n_reads);
    for (int i = 0; i < n_reads; i++) if (!reads[i].out) die("residual_batch: read %d has no output buffer", i);
    {
        const size_t row = (size_t)M * H * sizeof(f32);
        for (int i = 0; i < n_reads; i++) {
            const dptr o = reads[i].out;
            if (overlaps(o, row, S, 3 * row)) die("residual_batch: output %d overlaps the streams", i);
            if (overlaps(o, row, u, row) || overlaps(o, row, u2, row)) die("residual_batch: output %d overlaps an update vector", i);
            for (int j = 0; j < n_reads; j++) {
                if (overlaps(o, row, reads[j].gain, (size_t)H * sizeof(f32))) die("residual_batch: output %d overlaps the gain of read %d", i, j);
                if (j < i && overlaps(o, row, reads[j].out, row)) die("residual_batch: outputs %d and %d overlap", j, i);
            }
        }
        if (overlaps(S, 3 * row, u, row) || overlaps(S, 3 * row, u2, row)) die("residual_batch: an update vector overlaps the streams");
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
    launch(f.f, (u32)M, 1, 1, (u32)T, 1, 1, 0, args);
}

void rmsnorm_batch(dptr x, dptr gain, dptr y, int M, int n, f32 eps) {
    if (M < 1) die("rmsnorm_batch: M = %d", M);
    if (n < 1 || n > 65536) die("rmsnorm_batch: n = %d outside 1..65536", n);
    if (!x || !y) die("rmsnorm_batch: null device pointer");
    const size_t nb = (size_t)M * n * sizeof(f32);
    if (x != y && overlaps(x, nb, y, nb)) die("rmsnorm_batch: y overlaps x without being equal to it");
    if (overlaps(y, nb, gain, (size_t)n * sizeof(f32))) die("rmsnorm_batch: y overlaps the gain");
    int T;
    const KFn f = norm_geometry(n, [&](int per) { return norm_fn(per); }, &T);
    void* args[] = {&x, &gain, &y, &n, &eps};
    launch(f.f, (u32)M, 1, 1, (u32)T, 1, 1, 0, args);
}

void axpy_batch(dptr a, dptr b, dptr y, size_t n) {
    if (n == 0) die("axpy_batch: n = 0");
    if (!a || !b || !y) die("axpy_batch: null device pointer");
    const size_t nb = n * sizeof(f32);
    if ((y != a && overlaps(y, nb, a, nb)) || (y != b && overlaps(y, nb, b, nb))) die("axpy_batch: y overlaps an input without being equal to it");
    elt_init();
    void* args[] = {&a, &b, &y, &n};
    launch(g_add2, grid_for(n, 256), 1, 1, 256, 1, 1, 0, args);
}

void gather_rows(dptr src, int ld_src, dptr idx, int k, dptr dst, int ld_dst, int n) {
    if (k < 1 || n < 1 || ld_src < n || ld_dst < n) die("gather_rows: k = %d, n = %d, ld_src = %d, ld_dst = %d", k, n, ld_src, ld_dst);
    if (!src || !idx || !dst) die("gather_rows: null device pointer");
    if (overlaps(dst, ((size_t)(k - 1) * ld_dst + n) * 4, idx, (size_t)k * 4)) die("gather_rows: dst overlaps idx");
    if (dst == src) die("gather_rows: dst == src");
    elt_init();
    long long ls = ld_src, ld = ld_dst;
    void* args[] = {&src, &ls, &idx, &dst, &ld, &n};
    launch(g_gath, (u32)k, 1, 1, (u32)std::min(256, (n + 31) / 32 * 32), 1, 1, 0, args);
}

void scatter_rows(dptr src, int ld_src, dptr idx, dptr wts, int k, dptr dst, int ld_dst, int n, bool accumulate) {
    if (k < 1 || n < 1 || ld_src < n || ld_dst < n) die("scatter_rows: k = %d, n = %d, ld_src = %d, ld_dst = %d", k, n, ld_src, ld_dst);
    if (!src || !idx || !dst) die("scatter_rows: null device pointer");
    const size_t sb = ((size_t)(k - 1) * ld_src + n) * 4;
    // the destination rows are only known on the device: reject the cases detectable on the host
    if (overlaps(dst, 4, src, sb) || overlaps(src, 4, dst, (size_t)ld_dst * 4)) die("scatter_rows: dst overlaps src");
    elt_init();
    long long ls = ld_src, ld = ld_dst;
    int acc = accumulate ? 1 : 0;
    void* args[] = {&src, &ls, &idx, &wts, &dst, &ld, &n, &acc};
    launch(g_scat, (u32)k, 1, 1, (u32)std::min(256, (n + 31) / 32 * 32), 1, 1, 0, args);
}

} // namespace nc::gpu
