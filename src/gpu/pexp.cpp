// pexp.cpp — grouped routed-expert products for the ingestion engine. See pexp.h for the contract.
//
// Per wave (a set of (expert, token-list) pieces whose pairs fit in the max_pairs output slots Y):
//   1. host: rows are laid out piece by piece (row = one (expert, token) pair = one output slot of Y); the rows are
//      processed in chunks of `rows` consecutive rows (H rows in flight); each piece's part inside a chunk is cut into
//      64/32/16-row tiles; the reduction lists (per touched token: its rows in rank order) are built; everything goes
//      into one pinned metadata buffer, copied asynchronously to the device (ring of 4 buffers guarded by events).
//   2. per chunk, phase 1, one launch per tile height: H[row] = act(R[tok(row)] . W1^T)   grid = (hidden / 128, tiles)
//      then phase 2, same kernels:                    Y[row] = H[row] . W2^T             grid = (latent / 128, tiles)
//      (or px_s2 for the slots whose W2 was turned to columns: it skips the zero activations; tiles of its own)
//   3. once per wave, ordered reduction:  Z[t] = Z[t] + w * Y[row] for the rows of t in rank order
//   (per-pair output slots + one ordered reduction per token, no atomics, activations bounded by the rows in flight.)
//
// GEMM kernel (SIMT fp32; tensor cores are not used because fp32 activations would need a 3-way BF16 split, see the
// report in the module notes below): block tile BM x 128 outputs, k-step 32 = exactly one MXFP4 scale block, 128
// threads, each thread a (BM/8) x 8 register tile. Per k-step a thread loads ONE row of the weight tile (one 16-byte
// load of 32 nibbles + one scale byte), decodes it into shared memory (Bs[k][n]), and BM/16 float4 of the activation
// tile (As[k][m], transposed). Global loads of step k+1 are issued before the FMAs of step k (register prefetch).
// Each output is a single FMA chain over k = 0..K-1: the result does not depend on BM, on the tiling or on timing.
//
// Weight decode (exact): an E2M1 nibble shifted to the top of a word and arithmetically shifted right by 6 IS the
// fp32 pattern of sign * mag * 2^-126 (exponent field 0 = fp32's subnormals; see expert.cpp). One multiplication by
// 2^(s-1) (s <= 128) or two by 2^(s>>1) and 2^(s-(s>>1)-1) (s > 128) gives sign * mag * 2^(s-127), exact for every
// representable result (subnormals included, NVRTC default = no flush-to-zero), +-inf beyond fp32, 0 for a zero code.
#include "pexp.h"
#include <algorithm>
#include <map>
#include <mutex>

namespace nc::gpu {

static const char* PEXP_KSRC = R"KS(
typedef unsigned int u32;
typedef unsigned long long u64;
struct Tile { u64 rec; int row0; int nrows; };

#define BN 128
#define BK 32

__device__ __forceinline__ float actf(float a, float clamp) {
    if (!(a > 0.0f)) return 0.0f;                    // NaN -> 0, like base.h clamped_relu2
    const float c = clamp * tanhf(a / clamp);
    return c * c;
}

// E2M1 nibble k (0..7) of the little-endian word w as the fp32 value sign * mag * 2^-126
__device__ __forceinline__ float nib(u32 w, int k) {
#if BUG == 3
    k ^= 1;
#endif
#if BUG == 1
    return __uint_as_float((u32)((int)(w << (28 - 4 * k)) >> 6) & 0x81800000u);
#else
    return __uint_as_float((u32)((int)(w << (28 - 4 * k)) >> 6) & 0x81C00000u);
#endif
}

template <int BM, int PH>
__device__ __forceinline__ void gemm(const Tile* __restrict__ tiles, const int* __restrict__ trow,
                                     const float* __restrict__ A, float* __restrict__ out, const float clamp, const int hoff) {
    // rows are numbered in the wave's pair space; H (output of phase 1, input of phase 2) holds rows hoff.. only
    constexpr int N = PH == 1 ? HIDDEN : LATENT;
    constexpr int K = PH == 1 ? LATENT : HIDDEN;
    constexpr int TM = BM / 8;
    constexpr int BMP = BM + 4;
    constexpr int AQ = BM / 16;
    __shared__ __align__(16) float As[BK * BMP];
    __shared__ __align__(16) float Bs[BK * BN];
    const Tile tl = tiles[blockIdx.y];
    const int n0 = blockIdx.x * BN;
    const int tid = threadIdx.x;
    const int tn = tid & 15, tm = tid >> 4;

    const float* ap[AQ];
#pragma unroll
    for (int i = 0; i < AQ; ++i) {
        const int q = tid + 128 * i, m = q >> 3, kq = q & 7;
        if (m < tl.nrows) {
            const size_t arow = PH == 1 ? (size_t)trow[tl.row0 + m] : (size_t)(tl.row0 + m - hoff);
            ap[i] = A + arow * K + 4 * kq;
        } else {
            ap[i] = nullptr;
        }
    }
    const int nb = n0 + tid;
    const bool bok = nb < N;
#if DECODED
    const float* bp = (const float*)tl.rec + (PH == 1 ? (size_t)0 : (size_t)HIDDEN * LATENT) + (size_t)(bok ? nb : 0) * K;
    float4 rb[8];
#else
    const unsigned char* bc = (const unsigned char*)tl.rec + (PH == 1 ? (u64)0 : (u64)W2_OFF) + (size_t)(bok ? nb : 0) * (K / 2);
    const unsigned char* bs = (const unsigned char*)tl.rec + (PH == 1 ? (u64)W1S_OFF : (u64)W2S_OFF) + (size_t)(bok ? nb : 0) * (K / 32);
    uint4 rb; u32 rs;
#endif
    float4 ra[AQ];

    auto gload = [&](int k0) {
#pragma unroll
        for (int i = 0; i < AQ; ++i) ra[i] = ap[i] ? *(const float4*)(ap[i] + k0) : make_float4(0.f, 0.f, 0.f, 0.f);
#if DECODED
#pragma unroll
        for (int j = 0; j < 8; ++j) rb[j] = bok ? *(const float4*)(bp + k0 + 4 * j) : make_float4(0.f, 0.f, 0.f, 0.f);
#else
        if (bok) { rb = *(const uint4*)(bc + k0 / 2); rs = bs[k0 / 32]; }
        else { rb = make_uint4(0u, 0u, 0u, 0u); rs = 127u; }
#endif
    };
    auto sstore = [&]() {
#pragma unroll
        for (int i = 0; i < AQ; ++i) {
            const int q = tid + 128 * i, m = q >> 3, kq = q & 7;
            As[(4 * kq + 0) * BMP + m] = ra[i].x;
            As[(4 * kq + 1) * BMP + m] = ra[i].y;
            As[(4 * kq + 2) * BMP + m] = ra[i].z;
            As[(4 * kq + 3) * BMP + m] = ra[i].w;
        }
#if DECODED
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            Bs[(4 * j + 0) * BN + tid] = rb[j].x; Bs[(4 * j + 1) * BN + tid] = rb[j].y;
            Bs[(4 * j + 2) * BN + tid] = rb[j].z; Bs[(4 * j + 3) * BN + tid] = rb[j].w;
        }
#else
        const u32 s = rs;
        float fa, fb;
#if BUG == 2
        fa = __uint_as_float(min(s + 127u, 254u) << 23); fb = 1.0f;
#else
        if (s <= 128u) { fa = __uint_as_float((s + 126u) << 23); fb = 1.0f; }
        else { fa = __uint_as_float(((s >> 1) + 127u) << 23); fb = __uint_as_float((s - (s >> 1) + 126u) << 23); }
#endif
        const u32 wv[4] = {rb.x, rb.y, rb.z, rb.w};
        if (fb == 1.0f) {
#pragma unroll
            for (int c = 0; c < 32; ++c) Bs[c * BN + tid] = nib(wv[c >> 3], c & 7) * fa;
        } else {
#pragma unroll
            for (int c = 0; c < 32; ++c) Bs[c * BN + tid] = (nib(wv[c >> 3], c & 7) * fa) * fb;
        }
#endif
    };

    float acc[TM][8];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;

    gload(0);
    for (int k0 = 0; k0 < K; k0 += BK) {
        __syncthreads();
        sstore();
        __syncthreads();
        if (k0 + BK < K) gload(k0 + BK);
#pragma unroll
        for (int k = 0; k < BK; ++k) {
            const float4 b0 = *(const float4*)&Bs[k * BN + tn * 4];
            const float4 b1 = *(const float4*)&Bs[k * BN + 64 + tn * 4];
            const float b[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
            float a[TM];
            if constexpr (TM == 8) {
                const float4 a0 = *(const float4*)&As[k * BMP + tm * 4];
                const float4 a1 = *(const float4*)&As[k * BMP + 32 + tm * 4];
                a[0] = a0.x; a[1] = a0.y; a[2] = a0.z; a[3] = a0.w; a[4] = a1.x; a[5] = a1.y; a[6] = a1.z; a[7] = a1.w;
            } else if constexpr (TM == 4) {
                const float4 a0 = *(const float4*)&As[k * BMP + tm * 4];
                a[0] = a0.x; a[1] = a0.y; a[2] = a0.z; a[3] = a0.w;
            } else {
                const float2 a0 = *(const float2*)&As[k * BMP + tm * 2];
                a[0] = a0.x; a[1] = a0.y;
            }
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
    }

#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int m = TM == 8 ? (i < 4 ? tm * 4 + i : 32 + tm * 4 + i - 4) : (TM == 4 ? tm * 4 + i : tm * 2 + i);
        if (m >= tl.nrows) continue;
        float* orow = out + (size_t)(tl.row0 + m - (PH == 1 ? hoff : 0)) * N;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int n = n0 + h * 64 + tn * 4;
            if (n < N) {
                float4 v = make_float4(acc[i][4 * h], acc[i][4 * h + 1], acc[i][4 * h + 2], acc[i][4 * h + 3]);
                if (PH == 1) { v.x = actf(v.x, clamp); v.y = actf(v.y, clamp); v.z = actf(v.z, clamp); v.w = actf(v.w, clamp); }
                *(float4*)(orow + n) = v;
            }
        }
    }
}

#define KDEF(BMV) \
extern "C" __global__ void __launch_bounds__(128) px_p1_##BMV(const Tile* t, const int* trow, const float* R, float* H, float clamp, int hoff) { gemm<BMV, 1>(t, trow, R, H, clamp, hoff); } \
extern "C" __global__ void __launch_bounds__(128) px_p2_##BMV(const Tile* t, const int* trow, const float* H, float* Y, float clamp, int hoff) { gemm<BMV, 2>(t, trow, H, Y, clamp, hoff); }
KDEF(64)
KDEF(32)
KDEF(16)

// ---- phase 2 on a record whose W2 is stored by columns (px_flip), reading only the hidden units that are not zero.
// About one activation in eight is not zero (actf is +0 for every unit that is not positive). A block computes 64 rows x 256
// outputs with 8 warps; a warp owns 4 groups of 2 rows, 16 rows apart, a lane 8 outputs of each. Rows a tile does not have cost
// almost nothing (measured: a tile of 16 rows takes 4 us, one of 64 rows 7.6 us), so there is one tile height only. Per step of 32 units the weights are
// decoded into shared memory as BF16 pairs (exact: at most 2 significant bits), one step ahead of the products; every group
// has a mask of the units at least one of its 2 rows needs, and walks its set bits in ascending order.
// Same bits as gemm<., 2>: a chain starts at +0, and the steps left out add (+0) x (finite weight), which changes no value.
// The one possible difference is a chain that ends on an underflow to -0 (kept here, turned into +0 there by the next zero
// unit); px_comb multiplies by the weight and adds to a sum that starts at +0, where both give the same Z.
// Scale bytes that can decode to an infinite weight (0 x inf is a NaN) switch the masks off for the rest of the block.
__device__ __forceinline__ u32 bfpair(float lo, float hi) { return (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xFFFF0000u); }
__device__ __forceinline__ void sgemm(const Tile* __restrict__ tiles, const float* __restrict__ H, float* __restrict__ Y, const int hoff) {
    constexpr int RG = 4, KPW = 4;                       // groups of 2 rows per warp; units of a step a warp decodes
    __shared__ __align__(16) u32 Bs[2][32][128];
    __shared__ __align__(16) float As[8 * RG][32][2];
    __shared__ int sFull;
    const Tile tl = tiles[blockIdx.y];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, n0 = blockIdx.x * 256 + lane * 8, row = warp * 2;      // group g: rows row + 16 g, + 1
    const bool bok = n0 < LATENT;
    const unsigned char* bc = (const unsigned char*)tl.rec + (u64)W2_OFF + (bok ? n0 / 2 : 0);       // codes  [HIDDEN][LATENT / 2]
    const unsigned char* bs = (const unsigned char*)tl.rec + (u64)W2S_OFF + (bok ? n0 : 0);          // scales [HIDDEN / 32][LATENT]
    const float* ap = H + (size_t)(tl.row0 - hoff + (row < tl.nrows ? row : 0)) * HIDDEN + lane;
    if (tid == 0) sFull = 0;
    u32 rb[KPW]; uint2 rs; float ra[RG][2], av[RG][2]; u32 mask[RG];
    auto gload = [&](int k0) {
#pragma unroll
        for (int i = 0; i < KPW; ++i) rb[i] = *(const u32*)(bc + (size_t)(k0 + warp * KPW + i) * (LATENT / 2));
        rs = *(const uint2*)(bs + (size_t)(k0 / 32) * LATENT);
#pragma unroll
        for (int g = 0; g < RG; ++g)
#pragma unroll
            for (int r = 0; r < 2; ++r) ra[g][r] = row + 16 * g + r < tl.nrows ? ap[(size_t)(16 * g + r) * HIDDEN + k0] : 0.0f;
    };
    auto stage = [&](int b) {                            // decodes the step loaded last into buffer b
        float fa[8], fb[8]; bool big = false;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const u32 s = bok ? ((j < 4 ? rs.x : rs.y) >> (8 * (j & 3))) & 255u : 127u;
            fa[j] = __uint_as_float((s + 126u) << 23); fb[j] = 1.0f;
#if BUG == 2
            fa[j] = __uint_as_float(min(s + 127u, 254u) << 23);
#else
            if (s > 128u) { big = true; fa[j] = __uint_as_float(((s >> 1) + 127u) << 23); fb[j] = __uint_as_float((s - (s >> 1) + 126u) << 23); if (s > 250u) sFull = 1; }
#endif
        }
#pragma unroll
        for (int i = 0; i < KPW; ++i) {
            float v[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = nib(rb[i], j) * fa[j];
            if (big) {
#pragma unroll
                for (int j = 0; j < 8; ++j) v[j] *= fb[j];
            }
            *(uint4*)&Bs[b][warp * KPW + i][lane * 4] = make_uint4(bfpair(v[0], v[1]), bfpair(v[2], v[3]), bfpair(v[4], v[5]), bfpair(v[6], v[7]));
        }
#pragma unroll
        for (int g = 0; g < RG; ++g) {
            bool nz = false;
#pragma unroll
            for (int r = 0; r < 2; ++r) { av[g][r] = ra[g][r]; nz |= !(ra[g][r] == 0.0f); }
            mask[g] = __ballot_sync(0xffffffffu, nz);
        }
    };
    float acc[RG][2][8];
#pragma unroll
    for (int g = 0; g < RG; ++g)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[g][0][j] = acc[g][1][j] = 0.0f;
    gload(0);
    __syncthreads();
    stage(0);
    if (32 < HIDDEN) gload(32);
    for (int k0 = 0; k0 < HIDDEN; k0 += 32) {
        __syncthreads();                                 // step k0 is in its buffer, and nobody reads the other one any more
        const int b = (k0 >> 5) & 1;
        const bool full = sFull != 0;
        u32 m[RG];
#pragma unroll
        for (int g = 0; g < RG; ++g) { m[g] = full ? 0xffffffffu : mask[g]; *(float2*)&As[warp * RG + g][lane][0] = make_float2(av[g][0], av[g][1]); }
        if (k0 + 32 < HIDDEN) {
            stage(b ^ 1);
            if (k0 + 64 < HIDDEN) gload(k0 + 64);
        }
#pragma unroll
        for (int g = 0; g < RG; ++g) {
            u32 mm = m[g];
            while (mm) {
                const int k = __ffs(mm) - 1;
                mm &= mm - 1;
                const float2 x = *(const float2*)&As[warp * RG + g][k][0];
                const uint4 w = *(const uint4*)&Bs[b][k][lane * 4];
                const u32 wv[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float bw = __uint_as_float(j & 1 ? wv[j >> 1] & 0xFFFF0000u : wv[j >> 1] << 16);
                    acc[g][0][j] = fmaf(x.x, bw, acc[g][0][j]);
                    acc[g][1][j] = fmaf(x.y, bw, acc[g][1][j]);
                }
            }
        }
    }
    if (!bok) return;
#pragma unroll
    for (int g = 0; g < RG; ++g)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int m = row + 16 * g + r;
            if (m >= tl.nrows) continue;
            float4* o = (float4*)(Y + (size_t)(tl.row0 + m) * LATENT + n0);
            const float* a = acc[g][r];
            o[0] = make_float4(a[0], a[1], a[2], a[3]); o[1] = make_float4(a[4], a[5], a[6], a[7]);
        }
}
// two blocks per SM at least, i.e. 128 registers: with 157 and one block it ran 1.5 times slower
extern "C" __global__ void __launch_bounds__(256, 2) px_s2(const Tile* t, const int* trow, const float* H, float* Y, float clamp, int hoff) { sgemm(t, H, Y, hoff); }

// W2 of a record from the checkpoint's order, codes [LATENT][HIDDEN / 2] | scales [LATENT][HIDDEN / 32], to columns,
// codes [HIDDEN][LATENT / 2] | scales [HIDDEN / 32][LATENT], for the FLIPN or fewer records of a launch (grid y): px_flip
// writes them to a scratch, px_back copies them back. A thread turns 8 rows x 32 columns.
struct Recs { u64 rec[FLIPN]; };
#define W2B ((size_t)LATENT * (HIDDEN / 32) * 17)
// How far each expert is from being routed, over the rows of a micro-batch: out[e] = max over the rows of (key of e - the
// row's K-th largest key), in steps of 2^-20 (pexp_margins). One block per row, one thread per expert; the K-th key is found
// bit by bit on the keys taken as ordered integers.
extern "C" __global__ void px_marg(const float* __restrict__ lg, const float* __restrict__ bias, int* __restrict__ out, int E, int K, int score) {
    const int e = threadIdx.x;
    float k = 0.0f;
    unsigned u = 0;
    if (e < E) {
        const float l = lg[(size_t)blockIdx.x * E + e];
        k = (score ? 1.0f / (1.0f + expf(-l)) : l) + bias[e];
        const int b = __float_as_int(k);
        u = b < 0 ? ~(unsigned)b : (unsigned)b | 0x80000000u;
    }
    unsigned t = 0;
    for (unsigned bit = 0x80000000u; bit; bit >>= 1) {
        const unsigned c = t | bit;
        if (__syncthreads_count(u >= c) >= K) t = c;
    }
    if (e >= E) return;
    const float kth = __int_as_float((t & 0x80000000u) ? (int)(t & 0x7FFFFFFFu) : (int)~t);
    const float d = fminf(fmaxf((k - kth) * 1048576.0f, -1e9f), 1e9f);     // (NaN: -1e9)
    atomicMax(out + e, (int)d);
}
extern "C" __global__ void px_back(Recs rs, const uint4* __restrict__ tmp) {
    const size_t x = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (x < W2B / 16) ((uint4*)(rs.rec[blockIdx.y] + (u64)W2_OFF))[x] = tmp[blockIdx.y * (W2B / 16) + x];
}
extern "C" __global__ void px_flip(Recs rs, unsigned char* __restrict__ tmp) {
    const unsigned char* src = (const unsigned char*)rs.rec[blockIdx.y] + (u64)W2_OFF;
    unsigned char* dst = tmp + blockIdx.y * W2B;
    const int x = blockIdx.x * blockDim.x + threadIdx.x, n8 = x % (LATENT / 8), kb = x / (LATENT / 8);
    if (kb >= HIDDEN / 32) return;
    u32 a[4][8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const uint4 v = *(const uint4*)(src + (size_t)(8 * n8 + r) * (HIDDEN / 2) + 16 * kb);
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
        for (int i = 0; i < 8; ++i) *(u32*)(dst + (size_t)(32 * kb + 8 * w + i) * (LATENT / 2) + 4 * n8) = q[i];
    }
    const unsigned char* ss = src + (size_t)LATENT * (HIDDEN / 2) + kb;
    u32 s0 = 0u, s1 = 0u;
#pragma unroll
    for (int r = 0; r < 4; ++r) { s0 |= (u32)ss[(size_t)(8 * n8 + r) * (HIDDEN / 32)] << (8 * r); s1 |= (u32)ss[(size_t)(8 * n8 + 4 + r) * (HIDDEN / 32)] << (8 * r); }
    *(uint2*)(dst + (size_t)LATENT * (HIDDEN / 2) + (size_t)kb * LATENT + 8 * n8) = make_uint2(s0, s1);
}

// ordered reduction: Z[t] = Z[t] + w * Y[row], rows of t in the given order (rank order); product and sum rounded
// separately (no FMA), exactly like z = z + w * y in numpy fp32
extern "C" __global__ void px_comb(const int* __restrict__ ctok, const int* __restrict__ coff, const int* __restrict__ crow,
                                   const float* __restrict__ cw, const float* __restrict__ Y, float* __restrict__ Z, int i0) {
    const int i = i0 + blockIdx.x;                   // one launch = the touched tokens i0 .. i0 + gridDim.x - 1
    const int c = blockIdx.y * blockDim.x + threadIdx.x;
    if (c >= LATENT) return;
    const size_t zi = (size_t)ctok[i] * LATENT + c;
    float z = Z[zi];
    const int p0 = coff[i], p1 = coff[i + 1];
#if BUG == 4
    for (int p = p1 - 1; p >= p0; --p)
#else
    for (int p = p0; p < p1; ++p)
#endif
        z = __fadd_rn(z, __fmul_rn(cw[p], Y[(size_t)crow[p] * LATENT + c]));
    Z[zi] = z;
}

// mode 1 (benchmark): decode one record into fp32 W1 [HIDDEN][LATENT] followed by W2 [LATENT][HIDDEN]
extern "C" __global__ void px_dec(const unsigned char* __restrict__ rec, float* __restrict__ out) {
    const size_t b = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    const size_t nb1 = (size_t)HIDDEN * (LATENT / 32), nb2 = (size_t)LATENT * (HIDDEN / 32);
    if (b >= nb1 + nb2) return;
    const unsigned char *cp, *sp; float* o;
    if (b < nb1) { cp = rec + b * 16; sp = rec + W1S_OFF + b; o = out + b * 32; }
    else { const size_t b2 = b - nb1; cp = rec + W2_OFF + b2 * 16; sp = rec + W2S_OFF + b2; o = out + (size_t)HIDDEN * LATENT + b2 * 32; }
    const uint4 q = *(const uint4*)cp;
    const u32 s = *sp;
    float fa, fb;
    if (s <= 128u) { fa = __uint_as_float((s + 126u) << 23); fb = 1.0f; }
    else { fa = __uint_as_float(((s >> 1) + 127u) << 23); fb = __uint_as_float((s - (s >> 1) + 126u) << 23); }
    const u32 wv[4] = {q.x, q.y, q.z, q.w};
    for (int c = 0; c < 32; c += 4) {
        float4 v;
        v.x = (nib(wv[c >> 3], (c & 7) + 0) * fa) * fb; v.y = (nib(wv[c >> 3], (c & 7) + 1) * fa) * fb;
        v.z = (nib(wv[c >> 3], (c & 7) + 2) * fa) * fb; v.w = (nib(wv[c >> 3], (c & 7) + 3) * fa) * fb;
        *(float4*)(o + c) = v;
    }
}
)KS";

// --------------------------------------------------------------------------------------------- host side
namespace {
struct TileH { u64 rec; i32 row0; i32 nrows; };
static_assert(sizeof(TileH) == 16, "tile layout");
constexpr int RING = 4;
constexpr int CHUNK_RING = 8;   // chunks queued ahead (Nano: 8192 rows = 206 GFLOP ~ 14 ms each -> ~0.1 s of queued work)
constexpr int PAIR_CHUNKS = 8;  // two streams: chunks per submission, two submissions queued ahead
constexpr int BMS[3] = {64, 32, 16};
constexpr int FLIPN = 8;        // records turned by one px_flip launch
// tile ranges of a chunk: tiles of 64, 32 and 16 rows for phase 1, each split into the records whose W2 is by columns and
// the others, which use the same tiles in phase 2; then the tiles of phase 2 for the former, 64 rows or fewer
constexpr int NCLS = 7;
constexpr long long PEXP_LAUNCH_FMA = 1LL << 35;   // max multiply-adds of one GEMM launch (34 G: ~5 ms at 14 TFLOP/s)
constexpr int PEXP_FLIP_ROWS = 128;                  // default PexpTune::flip_rows
constexpr int PEXP_DEFAULT_ROWS = 8192;              // default H rows in flight
constexpr long long PEXP_COMB_BYTES = 1LL << 30;     // max bytes of output slots read by one reduction launch
size_t pexp_meta_bytes(int max_pairs) { return ((size_t)max_pairs * 52 + 64 + 255) & ~(size_t)255; }
}

static bool by_columns(const PexpTune& t) { return t.mode == 0 && t.flip_rows >= 0; }                 // slots may hold W2 by columns
static size_t w2_bytes(int latent, int hidden) { return (size_t)latent * hidden / 32 * 17; }         // codes + scales of W2
// rows of a chunk; rows of H: one chunk per stream
static int chunk_rows(const PexpTune& t, int latent, int hidden, int max_pairs) {
    return std::min({t.rows_inflight > 0 ? t.rows_inflight : PEXP_DEFAULT_ROWS, pexp_rows_cap(latent, hidden), max_pairs});
}
static int h_rows(const PexpTune& t, int rows, int max_pairs) { return (int)std::min((long long)t.streams * rows, (long long)max_pairs); }

size_t pexp_device_bytes_for(int latent, int hidden, int n_slots, int max_pairs, const PexpTune* tune) {
    const PexpTune t = tune ? *tune : PexpTune();
    const int rows = h_rows(t, chunk_rows(t, latent, hidden, max_pairs), max_pairs);
    const size_t stride = (pexp_record_bytes(latent, hidden) + 255) & ~(size_t)255;
    return (size_t)n_slots * stride + (size_t)rows * hidden * 4 + (size_t)max_pairs * latent * 4 + RING * pexp_meta_bytes(max_pairs) +
           (by_columns(t) && n_slots > 0 ? FLIPN * w2_bytes(latent, hidden) : 0) + (t.mode == 1 ? (size_t)t.dec_max * 2 * latent * hidden * 4 : 0);
}

struct PexpBank {
    int latent = 0, hidden = 0, n_slots = 0, max_pairs = 0, rows = 0;   // rows = rows of one chunk
    long long launch_fma = 0;                                            // max padded multiply-adds of one GEMM launch
    size_t rec_bytes = 0, stride = 0;
    dptr slots = 0;
    std::vector<u8> filled;
    std::vector<Event> staged_ev, used_ev;
    Stream copy = nullptr;
    dptr H = 0, Y = 0, dec = 0;
    bool cols = false;               // runs may store the W2 of a slot by columns (px_flip): phase 2 is then px_s2
    std::vector<u8> turned;          // [n_slots] W2 is by columns
    size_t w2_off = 0;
    dptr w2tmp = 0;                  // scratch of px_flip / px_back, FLIPN W2
    size_t meta_bytes = 0;
    void* hmeta[RING] = {};
    dptr dmeta[RING] = {};
    Event meta_ev[RING] = {};
    Event chunk_ev[CHUNK_RING] = {};   // throttle: at most CHUNK_RING chunks queued ahead of the GPU
    long long chunk_seq = 0;
    // PexpTune::streams = 2: the odd chunks of a run go to `second`, with the second half of H
    Stream second = nullptr;
    Event to_second = nullptr, from_second = nullptr;
    Event pair_ev[2][2] = {};          // throttle: the last two submissions, on each stream
    long long pair_seq = 0;
    int ring = 0;
    Fn p1[3] = {}, p2[3] = {}, s2 = nullptr, flip = nullptr, back = nullptr, comb = nullptr, decf = nullptr, marg = nullptr;
    PexpTune tune;
    bool have_stream = false;
    Stream run_stream = nullptr;
    size_t dev_bytes = 0;
    // host scratch
    std::vector<u32> stamp;  u32 gen = 0;
    std::vector<i32> tcnt;
    std::vector<i32> slot_mark;
    std::vector<int> chunk_nt;
};

size_t pexp_record_bytes(int latent, int hidden) { return (size_t)latent * hidden / 16 * 17; }

int pexp_rows_cap(int latent, int hidden) {
    const long long c = PEXP_LAUNCH_FMA / ((long long)latent * hidden);
    return (int)std::max(64LL, std::min(c, (long long)(1 << 26)));
}

static Module* pexp_module(int latent, int hidden, int mode, int bug) {
    side_wait();
    const size_t w1s_off = (size_t)hidden * (latent / 2);
    const size_t w2_off = w1s_off + (size_t)hidden * (latent / 32);
    const size_t w2s_off = w2_off + (size_t)latent * (hidden / 2);
    std::vector<std::string> defs = {strf("LATENT=%d", latent), strf("HIDDEN=%d", hidden), strf("W1S_OFF=%zuull", w1s_off),
                                     strf("W2_OFF=%zuull", w2_off), strf("W2S_OFF=%zuull", w2s_off),
                                     strf("DECODED=%d", mode == 1 ? 1 : 0), strf("BUG=%d", bug), strf("FLIPN=%d", FLIPN)};
    // One compiled module per (dimensions, variant), kept for the life of the process: cuda.h has no way to unload a
    // module, so compiling at every pexp_create would leak one module (and cost an NVRTC compilation) per bank, e.g.
    // per prompt when the ingestion engine sizes its bank to the prompt.
    static std::mutex mod_mu;
    static std::map<std::string, Module*> mod_cache;
    std::string key;
    for (const std::string& d : defs) { key += d; key += ';'; }
    std::lock_guard<std::mutex> lk(mod_mu);
    Module*& slot = mod_cache[key];
    if (!slot) slot = compile("pexp", PEXP_KSRC, defs);
    return slot;
}
void pexp_load(int latent, int hidden) { pexp_module(latent, hidden, PexpTune().mode, PexpTune().bug); }

PexpBank* pexp_create_dims(int latent, int hidden, int n_slots, int max_pairs, const PexpTune* tune) {
    NC_CHECK(is_init(), "gpu::init() must be called before pexp_create");
    if (latent < 32 || latent % 32 || latent > 65536) die("pexp_create: latent = %d must be a multiple of 32 in [32, 65536]", latent);
    if (hidden < 32 || hidden % 32 || hidden > 65536) die("pexp_create: hidden = %d must be a multiple of 32 in [32, 65536]", hidden);
    if (n_slots < 0) die("pexp_create: n_slots = %d", n_slots);
    if (max_pairs < 1 || max_pairs > (1 << 26)) die("pexp_create: max_pairs = %d out of range", max_pairs);
    PexpBank* b = new PexpBank;
    b->latent = latent; b->hidden = hidden; b->n_slots = n_slots; b->max_pairs = max_pairs;
    b->tune = tune ? *tune : PexpTune();
    if (b->tune.mode < 0 || b->tune.mode > 1) die("pexp_create: mode = %d", b->tune.mode);
    if (b->tune.dec_max < 1) die("pexp_create: dec_max = %d", b->tune.dec_max);
    if (b->tune.t64 < 1 || b->tune.t64 > 64 || b->tune.t32 < 0 || b->tune.t32 > 32) die("pexp_create: t64 / t32 out of range");
    if (b->tune.rows_inflight < 0) die("pexp_create: rows_inflight = %d", b->tune.rows_inflight);
    if (b->tune.launch_fma < 0) die("pexp_create: launch_fma = %lld", b->tune.launch_fma);
    if (b->tune.streams < 1 || b->tune.streams > 2) die("pexp_create: streams = %d", b->tune.streams);
    b->launch_fma = b->tune.launch_fma > 0 ? b->tune.launch_fma : PEXP_LAUNCH_FMA;
    b->rows = chunk_rows(b->tune, latent, hidden, max_pairs);
    b->rec_bytes = pexp_record_bytes(latent, hidden);
    b->stride = (b->rec_bytes + 255) & ~(size_t)255;
    if (n_slots > 0) b->slots = alloc((size_t)n_slots * b->stride);
    b->filled.assign(n_slots, 0);
    b->turned.assign(n_slots, 0);
    b->slot_mark.assign(n_slots, -1);
    b->staged_ev.resize(n_slots);
    b->used_ev.resize(n_slots);
    for (int i = 0; i < n_slots; i++) { b->staged_ev[i] = event_create(); b->used_ev[i] = event_create(); }
    b->copy = stream_create(true);
    if (b->tune.streams == 2) {
        b->second = stream_create(true);
        b->to_second = event_create();
        b->from_second = event_create();
        for (auto& g : b->pair_ev) for (Event& e : g) e = event_create();
    }
    b->cols = by_columns(b->tune);
    if (b->cols && n_slots > 0) b->w2tmp = alloc(FLIPN * w2_bytes(latent, hidden));
    b->H = alloc((size_t)h_rows(b->tune, b->rows, max_pairs) * hidden * 4);
    b->Y = alloc((size_t)max_pairs * latent * 4);
    if (b->tune.mode == 1) b->dec = alloc((size_t)b->tune.dec_max * 2 * latent * hidden * 4);
    b->meta_bytes = pexp_meta_bytes(max_pairs);
    for (int i = 0; i < RING; i++) {
        b->hmeta[i] = alloc_pinned(b->meta_bytes);
        b->dmeta[i] = alloc(b->meta_bytes);
        b->meta_ev[i] = event_create();
    }
    for (int i = 0; i < CHUNK_RING; i++) b->chunk_ev[i] = event_create(true);
    b->dev_bytes = pexp_device_bytes_for(latent, hidden, n_slots, max_pairs, &b->tune);

    const size_t w2_off = (size_t)hidden * (latent / 2) + (size_t)hidden * (latent / 32);
    NC_ASSERT(w2_off + (size_t)latent * (hidden / 2) + (size_t)latent * (hidden / 32) == b->rec_bytes);
    NC_ASSERT(w2_off % 16 == 0);
    b->w2_off = w2_off;
    Module* m = pexp_module(latent, hidden, b->tune.mode, b->tune.bug);
    for (int i = 0; i < 3; i++) {
        b->p1[i] = function(m, strf("px_p1_%d", BMS[i]).c_str());
        b->p2[i] = function(m, strf("px_p2_%d", BMS[i]).c_str());
    }
    b->comb = function(m, "px_comb");
    b->decf = function(m, "px_dec");
    b->s2 = function(m, "px_s2");
    b->flip = function(m, "px_flip");
    b->back = function(m, "px_back");
    b->marg = function(m, "px_marg");
    return b;
}

void pexp_free(PexpBank* b) {
    if (!b) return;
    sync();
    release(b->slots); release(b->H); release(b->Y); release(b->dec); if (b->w2tmp) release(b->w2tmp);
    for (int i = 0; i < RING; i++) { free_pinned(b->hmeta[i]); release(b->dmeta[i]); event_destroy(b->meta_ev[i]); }
    for (int i = 0; i < CHUNK_RING; i++) event_destroy(b->chunk_ev[i]);
    for (int i = 0; i < b->n_slots; i++) { event_destroy(b->staged_ev[i]); event_destroy(b->used_ev[i]); }
    stream_destroy(b->copy);
    if (b->second) {
        stream_destroy(b->second);
        event_destroy(b->to_second);
        event_destroy(b->from_second);
        for (auto& g : b->pair_ev) for (Event& e : g) event_destroy(e);
    }
    delete b;
}

size_t pexp_device_bytes(const PexpBank* b) { return b->dev_bytes; }
int pexp_slots(const PexpBank* b) { return b->n_slots; }
int pexp_max_pairs(const PexpBank* b) { return b->max_pairs; }
int pexp_rows_inflight(const PexpBank* b) { return b->rows; }
Stream pexp_copy_stream(const PexpBank* b) { return b->copy; }
dptr pexp_slot_ptr(const PexpBank* b, int slot) {
    if (slot < 0 || slot >= b->n_slots) die("pexp: slot %d out of range [0, %d)", slot, b->n_slots);
    return b->slots + (size_t)slot * b->stride;
}

void pexp_stage(PexpBank* b, int slot, const void* host_record) {
    const dptr d = pexp_slot_ptr(b, slot);
    if (!host_record) die("pexp_stage: null record");
    stream_wait(b->copy, b->used_ev[slot]);          // the runs that read the old content come first
    upload_async(d, host_record, b->rec_bytes, b->copy);
    record(b->staged_ev[slot], b->copy);
    flush(b->copy);
    b->filled[slot] = 1; b->turned[slot] = 0;
}
void pexp_stage_dev(PexpBank* b, int slot, dptr src) {
    const dptr d = pexp_slot_ptr(b, slot);
    if (!src) die("pexp_stage_dev: null source");
    stream_wait(b->copy, b->used_ev[slot]);
    {
        StreamScope sc(b->copy);
        copy(d, src, b->rec_bytes);
    }
    record(b->staged_ev[slot], b->copy);
    flush(b->copy);
    b->filled[slot] = 1; b->turned[slot] = 0;
}
bool pexp_stage_done(PexpBank* b, int slot) { pexp_slot_ptr(b, slot); return event_done(b->staged_ev[slot]); }
void pexp_stage_wait(PexpBank* b, int slot) { pexp_slot_ptr(b, slot); event_wait(b->staged_ev[slot]); }

// ---------------------------------------------------------------------------------------------------------- run
namespace {
struct Piece { int g; int off; int cnt; dptr rec; bool cols; };
struct CEnt { i32 key; i32 row; f32 w; };
}

static void run_sub(PexpBank* b, dptr R, dptr Z, const PexpGroup* groups, const std::vector<Piece>& pcs, f32 clamp) {
    int P = 0;
    for (const Piece& p : pcs) P += p.cnt;
    if (P == 0) return;
    NC_ASSERT(P <= b->max_pairs);
    const int slot_i = b->ring;
    b->ring = (b->ring + 1) % RING;
    event_wait(b->meta_ev[slot_i]);                  // the kernels that read this metadata buffer are done
    u8* hm = (u8*)b->hmeta[slot_i];

    // ---- tiles. The wave's rows (one per pair, piece after piece) are processed in CHUNKS of b->rows consecutive
    // rows (the H buffer); a tile never crosses a chunk boundary. Tiles are stored chunk by chunk, and inside a chunk
    // by class (NCLS), so that every (chunk, class) is one contiguous range.
    auto cut = [&](int cnt, auto&& emit) {
        int rem = cnt, row = 0;
        while (rem > 0 && rem >= b->tune.t64) { const int t = std::min(64, rem); emit(0, row, t); row += t; rem -= t; }
        while (rem > 0 && rem > b->tune.t32) { const int t = std::min(32, rem); emit(1, row, t); row += t; rem -= t; }
        while (rem > 0) { const int t = std::min(16, rem); emit(2, row, t); row += t; rem -= t; }
    };
    const int nchunk = (P + b->rows - 1) / b->rows;
    // segments of pieces inside chunk c: walk pieces with their global row range, intersect with the chunk
    auto for_segments = [&](int c, auto&& fn) {      // fn(piece index, global first row, count)
        const int c0 = c * b->rows, c1 = std::min(P, c0 + b->rows);
        int base = 0;
        for (int pi = 0; pi < (int)pcs.size() && base < c1; pi++) {
            const int s0 = std::max(base, c0), s1 = std::min(base + pcs[pi].cnt, c1);
            if (s0 < s1) fn(pi, s0, s1 - s0);
            base += pcs[pi].cnt;
        }
    };
    std::vector<int>& cnt3 = b->chunk_nt;            // [nchunk][NCLS] tile counts
    cnt3.assign((size_t)nchunk * NCLS, 0);
    int ntt = 0;
    for (int c = 0; c < nchunk; c++)
        for_segments(c, [&](int pi, int, int n) {
            const int raw = pcs[pi].cols ? 0 : 1;
            cut(n, [&](int k, int, int) { cnt3[(size_t)c * NCLS + 2 * k + raw]++; ntt++; });
            if (!raw) { cnt3[(size_t)c * NCLS + 6] += (n + 63) / 64; ntt += (n + 63) / 64; }
        });
    NC_ASSERT(ntt <= 2 * P);
    TileH* tiles = (TileH*)hm;
    i32* trow = (i32*)(tiles + ntt);
    {
        int pos = 0;
        for (int c = 0; c < nchunk; c++) {
            int tpos[NCLS];
            for (int k = 0; k < NCLS; k++) { tpos[k] = pos; pos += cnt3[(size_t)c * NCLS + k]; }
            for_segments(c, [&](int pi, int r0, int n) {
                const u64 rec = b->tune.mode == 1 ? (u64)(b->dec + (size_t)pi * 2 * b->latent * b->hidden * 4) : (u64)pcs[pi].rec;
                const int raw = pcs[pi].cols ? 0 : 1;
                cut(n, [&](int k, int row, int t) { tiles[tpos[2 * k + raw]++] = TileH{rec, r0 + row, t}; });
                if (!raw) for (int row = 0; row < n; row += 64) tiles[tpos[6]++] = TileH{rec, r0 + row, std::min(64, n - row)};
            });
        }
        NC_ASSERT(pos == ntt);
        int base = 0;
        for (const Piece& p : pcs) {
            const PexpGroup& g = groups[p.g];
            for (int i = 0; i < p.cnt; i++) trow[base + i] = g.tok[p.off + i];
            base += p.cnt;
        }
    }
    // ---- reduction lists: touched tokens ascending, each with its rows ordered by (key, row)
    std::vector<i32> touched;
    touched.reserve(P);
    for (int r = 0; r < P; r++) {
        const int t = trow[r];
        if (b->tcnt[t]++ == 0) touched.push_back(t);
    }
    std::sort(touched.begin(), touched.end());
    const int nc = (int)touched.size();
    i32* ctok = trow + P;
    i32* coff = ctok + nc;
    i32* crow = coff + nc + 1;
    f32* cw = (f32*)(crow + P);
    NC_ASSERT((size_t)((u8*)(cw + P) - hm) <= b->meta_bytes);
    {
        int o = 0;
        for (int i = 0; i < nc; i++) {
            const int t = touched[i];
            ctok[i] = t; coff[i] = o;
            const int c = b->tcnt[t];
            b->tcnt[t] = o;                          // becomes the fill cursor
            o += c;
        }
        coff[nc] = o;
    }
    std::vector<i32> ckey(P);
    {
        int base = 0;
        for (const Piece& p : pcs) {
            const PexpGroup& g = groups[p.g];
            for (int i = 0; i < p.cnt; i++) {
                const int t = g.tok[p.off + i];
                const int pos = b->tcnt[t]++;
                crow[pos] = base + i;
                cw[pos] = g.w[p.off + i];
                ckey[pos] = g.rank ? g.rank[p.off + i] : p.g;
            }
            base += p.cnt;
        }
    }
    for (int i = 0; i < nc; i++) {
        b->tcnt[touched[i]] = 0;                     // reset for the next sub-run
        for (int a = coff[i] + 1; a < coff[i + 1]; a++) {   // stable insertion sort by key (rows already ascending)
            const i32 k = ckey[a], r = crow[a]; const f32 w = cw[a];
            int c = a;
            while (c > coff[i] && ckey[c - 1] > k) { ckey[c] = ckey[c - 1]; crow[c] = crow[c - 1]; cw[c] = cw[c - 1]; c--; }
            ckey[c] = k; crow[c] = r; cw[c] = w;
        }
    }
    const size_t used = (size_t)((u8*)(cw + P) - hm);
    const dptr dm = b->dmeta[slot_i];
    upload_async(dm, hm, used);
    const dptr d_tiles = dm, d_trow = dm + (size_t)ntt * 16, d_ctok = d_trow + (size_t)P * 4, d_coff = d_ctok + (size_t)nc * 4,
               d_crow = d_coff + (size_t)(nc + 1) * 4, d_cw = d_crow + (size_t)P * 4;

    if (b->tune.mode == 1) {
        int li = 0;
        for (const Piece& p : pcs) {
            dptr src = p.rec, dst = b->dec + (size_t)li * 2 * b->latent * b->hidden * 4;
            const size_t nblk = (size_t)b->latent * b->hidden / 16;
            launch1(b->decf, (u32)((nblk + 255) / 256), 256, src, dst);
            li++;
        }
    }
    // per chunk: phase 1 (R -> H), then phase 2 (H -> Y slots); each launch covers at most b->rows rows of one chunk
    // (<= PEXP_LAUNCH_FMA multiply-adds), which bounds the duration of every kernel whatever T is.
    // Two streams: the last thread blocks of a launch leave much of the GPU empty, which the next chunk on the other stream
    // fills. They overlap only when both are in one submission: nothing may submit (wait, query, flush) between the chunks of a
    // group, and an event that yields the CPU, recorded between them, was seen to do so.
    auto gemm_launch = [&](Fn fn, int bm, u32 gx, u32 thr, dptr tp, int left, dptr A, dptr out, int hoff) {
        // a launch = cnt tiles of bm (padded) rows: cnt * bm * latent * hidden multiply-adds <= launch_fma
        const int cap = (int)std::clamp(b->launch_fma / ((long long)bm * b->latent * b->hidden), 1LL, 65535LL);
        while (left > 0) {
            const int cnt = std::min(left, cap);
            void* args[] = {&tp, (void*)&d_trow, &A, &out, &clamp, &hoff};
            launch(fn, gx, (u32)cnt, 1, thr, 1, 1, 0, args);
            tp += (size_t)cnt * 16;
            left -= cnt;
        }
    };
    const Stream first = current_stream();
    const bool two = b->second && nchunk > 1;
    if (two) { record(b->to_second, first); stream_wait(b->second, b->to_second); }       // R, the tiles, the slots and their W2
    {
        dptr tp = d_tiles;
        for (int c = 0; c < nchunk; c++) {
            const int* nt = cnt3.data() + (size_t)c * NCLS;
            const int hoff = two ? (c - (c & 1)) * b->rows : c * b->rows;                 // H row = output row - hoff
            const StreamScope on(two && (c & 1) ? b->second : first);
            // throttle: never more than CHUNK_RING chunks queued ahead of the GPU (keeps the queued work ~0.1 s, so
            // the display stays responsive even for one call over 65,536 tokens); two streams: two groups of PAIR_CHUNKS
            Event& ce = b->chunk_ev[b->chunk_seq % CHUNK_RING];
            if (two) {
                if (c % PAIR_CHUNKS == 0) {
                    flush(first); flush(b->second);
                    for (Event e : b->pair_ev[b->pair_seq & 1]) event_wait(e);
                }
            } else if (b->chunk_seq >= CHUNK_RING) { flush(); event_wait(ce); }
            const u32 g1 = (u32)((b->hidden + 127) / 128), g2 = (u32)((b->latent + 127) / 128), gs = (u32)((b->latent + 255) / 256);
            dptr t1 = tp;
            for (int k = 0; k < 3; k++) { const int n = nt[2 * k] + nt[2 * k + 1]; gemm_launch(b->p1[k], BMS[k], g1, 128, t1, n, R, b->H, hoff); t1 += (size_t)n * 16; }
            gemm_launch(b->s2, 64, gs, 256, t1, nt[6], b->H, b->Y, hoff);
            t1 = tp;
            for (int k = 0; k < 3; k++) {
                t1 += (size_t)nt[2 * k] * 16;
                gemm_launch(b->p2[k], BMS[k], g2, 128, t1, nt[2 * k + 1], b->H, b->Y, hoff);
                t1 += (size_t)nt[2 * k + 1] * 16;
            }
            if (!two) { record(ce); b->chunk_seq++; }
            else if (c % PAIR_CHUNKS == PAIR_CHUNKS - 1 || c == nchunk - 1) {
                Event* e = b->pair_ev[b->pair_seq++ & 1];
                record(e[0], first); record(e[1], b->second);
            }
            for (int k = 0; k < NCLS; k++) tp += (size_t)nt[k] * 16;
        }
    }
    if (two) { record(b->from_second, b->second); stream_wait(first, b->from_second); }   // before the reduction, and all that follows
    const u32 cb = (u32)std::min(256, b->latent);
    {
        // Launches over ranges of touched tokens holding at most comb_pairs pairs each: one launch reads at most
        // PEXP_COMB_BYTES (1 GiB) of output slots (measured: < 15 ms per GiB on the RTX 5070 Ti), so the reduction
        // obeys the kernel-duration rule whatever max_pairs is. (launch_fma also bounds it, for the tests.)
        const long long comb_pairs = std::max(1LL, std::min(PEXP_COMB_BYTES / ((long long)b->latent * 4), b->launch_fma / b->latent));
        dptr Yp = b->Y;
        for (int i0 = 0; i0 < nc;) {
            int i1 = i0 + 1;                         // at least one token per launch
            while (i1 < nc && i1 - i0 < (1 << 30) && (long long)(coff[i1 + 1] - coff[i0]) <= comb_pairs) i1++;
            void* args[] = {(void*)&d_ctok, (void*)&d_coff, (void*)&d_crow, (void*)&d_cw, &Yp, &Z, &i0};
            launch(b->comb, (u32)(i1 - i0), (u32)((b->latent + cb - 1) / cb), 1, cb, 1, 1, 0, args);
            i0 = i1;
        }
    }
    record(b->meta_ev[slot_i]);
}

void pexp_run(PexpBank* b, dptr R, dptr Z, int T, const PexpGroup* groups, int n_groups, f32 clamp, bool accumulate) {
    if (T < 1) die("pexp_run: T = %d", T);
    if (!R || (R & 15)) die("pexp_run: R must be a non-null 16-byte aligned device pointer");
    if (!Z || (Z & 3)) die("pexp_run: Z must be a non-null 4-byte aligned device pointer");
    if (!(clamp > 0.0f) || !(clamp <= 1e30f)) die("pexp_run: clamp = %g out of range", (double)clamp);
    if (n_groups < 0 || (n_groups > 0 && !groups)) die("pexp_run: bad group list");
    const Stream cur = current_stream();
    if (!b->have_stream) { b->have_stream = true; b->run_stream = cur; }
    else if (cur != b->run_stream) die("pexp_run: every run of a bank must be queued on the same stream");

    // ---- validation (tokens, duplicates, records) and staging dependencies
    if (b->stamp.size() < (size_t)T) { b->stamp.assign(T, 0); b->gen = 0; }
    if (b->tcnt.size() < (size_t)T) b->tcnt.assign(T, 0);
    std::vector<int> used_slots;
    for (int gi = 0; gi < n_groups; gi++) {
        const PexpGroup& g = groups[gi];
        if (g.n < 0) die("pexp_run: group %d: n = %d", gi, g.n);
        if (g.n == 0) continue;
        if (!g.tok || !g.w) die("pexp_run: group %d: null tok / w", gi);
        if (g.slot >= 0) {
            if (g.rec) die("pexp_run: group %d: both slot and rec given", gi);
            if (g.slot >= b->n_slots) die("pexp_run: group %d: slot %d out of range [0, %d)", gi, g.slot, b->n_slots);
            if (!b->filled[g.slot]) die("pexp_run: group %d: slot %d was never staged", gi, g.slot);
            if (b->slot_mark[g.slot] < 0) { b->slot_mark[g.slot] = 1; used_slots.push_back(g.slot); }
        } else {
            if (g.rec_cols && b->tune.mode) die("pexp_run: group %d: mode %d reads W2 by rows only", gi, b->tune.mode);
            if (g.slot != -1) die("pexp_run: group %d: slot = %d", gi, g.slot);
            if (!g.rec || (g.rec & 15)) die("pexp_run: group %d: rec must be a non-null 16-byte aligned device address", gi);
        }
        if (++b->gen == 0) { std::fill(b->stamp.begin(), b->stamp.end(), 0); b->gen = 1; }
        for (int i = 0; i < g.n; i++) {
            const int t = g.tok[i];
            if (t < 0 || t >= T) die("pexp_run: group %d entry %d: token %d out of range [0, %d)", gi, i, t, T);
            if (b->stamp[t] == b->gen) die("pexp_run: group %d: token %d appears twice in one group (forbidden)", gi, t);
            b->stamp[t] = b->gen;
            if (g.rank && g.rank[i] < 0) die("pexp_run: group %d entry %d: rank %d < 0", gi, i, g.rank[i]);
        }
    }
    for (int s : used_slots) { stream_wait(cur, b->staged_ev[s]); b->slot_mark[s] = -1; }
    // the W2 of an expert that serves many tokens is turned to columns once, by the first run that needs it so
    if (b->cols) {
        const int from = b->tune.flip_rows > 0 ? b->tune.flip_rows : PEXP_FLIP_ROWS;
        struct { u64 rec[FLIPN]; } rs = {};
        int k = 0;
        auto turn = [&] {
            const u32 tb = (u32)(((size_t)b->latent / 8 * (b->hidden / 32) + 255) / 256), bb = (u32)((w2_bytes(b->latent, b->hidden) / 16 + 255) / 256);
            void* args[] = {&rs, &b->w2tmp};
            launch(b->flip, tb, (u32)k, 1, 256, 1, 1, 0, args);
            launch(b->back, bb, (u32)k, 1, 256, 1, 1, 0, args);
            k = 0;
        };
        for (int gi = 0; gi < n_groups; gi++) {
            const PexpGroup& g = groups[gi];
            if (g.slot < 0 || g.n < from || b->turned[g.slot]) continue;
            b->turned[g.slot] = 1;
            rs.rec[k++] = pexp_slot_ptr(b, g.slot);
            if (k == FLIPN) turn();
        }
        if (k) turn();
    }

    if (!accumulate) fill8(Z, 0, (size_t)T * b->latent * 4);

    // ---- sub-runs
    std::vector<Piece> pcs;
    int rows = 0;
    for (int gi = 0; gi < n_groups; gi++) {
        const PexpGroup& g = groups[gi];
        if (g.n == 0) continue;
        const dptr rec = g.slot >= 0 ? pexp_slot_ptr(b, g.slot) : g.rec;
        int off = 0;
        while (off < g.n) {
            if (rows == b->max_pairs || (b->tune.mode == 1 && (int)pcs.size() == b->tune.dec_max)) {
                run_sub(b, R, Z, groups, pcs, clamp);
                pcs.clear(); rows = 0;
            }
            const int take = std::min(g.n - off, b->max_pairs - rows);
            pcs.push_back(Piece{gi, off, take, rec, g.slot >= 0 ? b->turned[g.slot] != 0 : g.rec_cols});
            rows += take; off += take;
        }
    }
    if (!pcs.empty()) run_sub(b, R, Z, groups, pcs, clamp);
    for (int s : used_slots) record(b->used_ev[s]);
    flush();
}

void pexp_margins(PexpBank* b, dptr logits, dptr bias, int M, int E, int K, bool score_space, dptr out, bool first) {
    if (E < 1 || E > 1024 || K < 1 || K > E || M < 1) die("pexp_margins: %d rows, %d experts, top %d", M, E, K);
    if (first) fill8(out, 0x80, (size_t)E * 4);
    int ss = score_space ? 1 : 0;
    launch1(b->marg, (u32)M, (u32)((E + 31) / 32 * 32), logits, bias, out, E, K, ss);
}

PexpRouting pexp_route(int n_experts, int top_k, int T, const int* n, const int* ids, const f32* w) {
    if (n_experts < 1 || top_k < 1 || T < 0) die("pexp_route: n_experts = %d, top_k = %d, T = %d", n_experts, top_k, T);
    PexpRouting r;
    r.n_experts = n_experts; r.top_k = top_k; r.T = T;
    r.start.assign(n_experts + 1, 0);
    for (int t = 0; t < T; t++) {
        if (n[t] < 0 || n[t] > top_k) die("pexp_route: n[%d] = %d out of range [0, %d]", t, n[t], top_k);
        for (int j = 0; j < n[t]; j++) {
            const int e = ids[(size_t)t * top_k + j];
            if (e < 0 || e >= n_experts) die("pexp_route: token %d pair %d: expert %d out of range", t, j, e);
            for (int i = 0; i < j; i++)
                if (ids[(size_t)t * top_k + i] == e) die("pexp_route: token %d lists expert %d twice", t, e);
            r.start[e + 1]++;
        }
    }
    for (int e = 0; e < n_experts; e++) r.start[e + 1] += r.start[e];
    const int tot = r.start[n_experts];
    r.tok.resize(tot); r.rank.resize(tot); r.w.resize(tot);
    std::vector<i32> cur(r.start.begin(), r.start.end() - 1);
    for (int t = 0; t < T; t++)
        for (int j = 0; j < n[t]; j++) {
            const int e = ids[(size_t)t * top_k + j];
            const int p = cur[e]++;
            r.tok[p] = t; r.rank[p] = j; r.w[p] = w[(size_t)t * top_k + j];
        }
    return r;
}

} // namespace nc::gpu
