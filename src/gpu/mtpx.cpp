// mtpx.cpp - see mtpx.h
#include "mtpx.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace nc::gpu {
namespace {
const u32 kScaleBase = (127 - 23) << 3;        // scale byte 0 = 2^-23, 255 = 1.875 x 2^8
const char* MX_SRC = R"KS(
typedef unsigned int u32;
typedef unsigned long long u64;
struct List { u64 rec[MAXP]; float w[MAXP]; int start[MAXB + 1]; int total; };        // mtpg.cpp
__device__ __forceinline__ float scale(u32 q) { return __uint_as_float((q + SBASE) << 20); }
// the bits of 1.0f and 3.0f differ in 30..22: the magnitude bit, spread over them, turns one into the other
__device__ __forceinline__ float dot32(const uint2 a, const float* x) {
    float p[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < 32; ++k) {
        const u32 s = a.x << (31 - k), m = (u32)((int)(a.y << (31 - k)) >> 9);
        p[k & 3] = fmaf(__uint_as_float(((m & 0x7FC00000u) ^ 0x3F800000u) ^ (s & 0x80000000u)), x[k], p[k & 3]);
    }
    return (p[0] + p[1]) + (p[2] + p[3]);
}
__device__ __forceinline__ bool load32(const float* p, float* x) {
    bool any = false;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float4 v = ((const float4*)p)[i];
        x[4 * i] = v.x; x[4 * i + 1] = v.y; x[4 * i + 2] = v.z; x[4 * i + 3] = v.w;
        any |= v.x != 0.f || v.y != 0.f || v.z != 0.f || v.w != 0.f;
    }
    return any;
}
#define WARPSUM(t) for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
#define NW1 ((L / 32 + 31) / 32)
#define NW2 ((H / 32 + 31) / 32)
#define W1_CODES ((size_t)H * (L / 32) * 8)
#define W2_OFF ((size_t)H * (L / 32) * 9)
#define W2_CODES ((size_t)L * (H / 32) * 8)
// block: pair p, R1 rows of W1; thread t: input columns 32 t .. 32 t + 31
extern "C" __global__ void mx_1(const List* __restrict__ pl, const float* __restrict__ r, float* __restrict__ g, float clamp) {
    __shared__ float red[R1][NW1];
    const int nb = (H + R1 - 1) / R1, p = blockIdx.x / nb, r0 = (blockIdx.x - p * nb) * R1, t = threadIdx.x;
    if (p >= pl->total) return;
    const unsigned char* W = (const unsigned char*)pl->rec[p];
    const bool in = t < L / 32;
    float x[32];
    if (in) load32(r + 32 * t, x);
    else for (int i = 0; i < 32; ++i) x[i] = 0.f;
#pragma unroll 1
    for (int u = 0; u < R1; u += RU) {
        uint2 a[RU]; u32 s[RU];
#pragma unroll
        for (int i = 0; i < RU; ++i) {
            const size_t row = min(r0 + u + i, H - 1);
            a[i] = in ? ((const uint2*)W)[row * (L / 32) + t] : make_uint2(0u, 0u);
            s[i] = in ? W[W1_CODES + row * (L / 32) + t] : 0u;
        }
#pragma unroll
        for (int i = 0; i < RU; ++i) {
            float v = dot32(a[i], x) * scale(s[i]);
            WARPSUM(v)
            if ((t & 31) == 0) red[u + i][t >> 5] = v;
        }
    }
    __syncthreads();
    if (t < R1 && r0 + t < H) {
        float v = 0.f;
        for (int k = 0; k < NW1; ++k) v += red[t][k];
        const float c = fmaxf(clamp * tanhf(v / clamp), 0.f);
        g[(size_t)p * H + r0 + t] = c * c;
    }
}
// block: R2 rows of the output, the pairs one after the other; thread t: hidden units 32 t .. 32 t + 31
extern "C" __global__ void mx_2(const List* __restrict__ pl, const float* __restrict__ g, float* __restrict__ z) {
    __shared__ float red[R2][NW2];
    const int r0 = blockIdx.x * R2, t = threadIdx.x, n = pl->total;
    const bool in = t < H / 32;
    float acc[R2];
    for (int i = 0; i < R2; ++i) acc[i] = 0.f;
#pragma unroll 1
    for (int p = 0; p < n; ++p) {
        float x[32];
        if (!in || !load32(g + (size_t)p * H + 32 * t, x)) continue;
        const unsigned char* W = (const unsigned char*)pl->rec[p] + W2_OFF;
        const float w = pl->w[p];
        uint2 a[R2]; u32 s[R2];
#pragma unroll
        for (int i = 0; i < R2; ++i) {
            const size_t row = min(r0 + i, L - 1);
            a[i] = ((const uint2*)W)[row * (H / 32) + t];
            s[i] = W[W2_CODES + row * (H / 32) + t];
        }
#pragma unroll
        for (int i = 0; i < R2; ++i) acc[i] += w * (dot32(a[i], x) * scale(s[i]));
    }
#pragma unroll
    for (int i = 0; i < R2; ++i) {
        float v = acc[i];
        WARPSUM(v)
        if ((t & 31) == 0) red[i][t >> 5] = v;
    }
    __syncthreads();
    if (t < R2 && r0 + t < L) {
        float v = 0.f;
        for (int k = 0; k < NW2; ++k) v += red[t][k];
        z[r0 + t] = v;
    }
}
)KS";
const int kR1 = 16, kRU = 8, kR2 = 4;
} // namespace

void q2_encode(const f32* w, int rows, int cols, u8* out) {
    if (cols < 32 || cols % 32) die("q2_encode: %d columns", cols);
    const size_t nb = (size_t)rows * (size_t)(cols / 32);
    u8* sc = out + 8 * nb;
    for (size_t b = 0; b < nb; b++, w += 32) {
        f32 a[32], ss = 0;
        for (int i = 0; i < 32; i++) { a[i] = std::fabs(w[i]); ss += a[i] * a[i]; }
        u32 code[2] = {0, 0};
        u8 q = 0;
        if (ss > 0) {
            // (the sign of a zero counts: the checkpoint keeps it, and it is that of the weight before it was rounded)
            // the best unit lies between a quarter and about 0.7 of the root mean square: twelve steps of an eighth of an octave
            const f32 lo = 0.27f * std::sqrt(ss / 32);
            u32 v;
            memcpy(&v, &lo, 4);
            const int q0 = (int)(v >> 20) - (int)kScaleBase;
            f32 best = INFINITY, unit = 0;
            for (int k = 0; k < 12; k++) {
                const int c = std::max(0, std::min(255, q0 + k));
                const u32 bits = ((u32)c + kScaleBase) << 20;
                f32 d, e = 0;
                memcpy(&d, &bits, 4);
                for (int i = 0; i < 32; i++) { const f32 x = a[i] - d, y = a[i] - 3 * d, m = std::min(x * x, y * y); e += m; }
                if (e < best) { best = e; unit = d; q = (u8)c; }
            }
            for (int i = 0; i < 32; i++) { code[0] |= (u32)std::signbit(w[i]) << i; code[1] |= (u32)(a[i] > 2 * unit) << i; }
        }
        memcpy(out + 8 * b, code, 8);
        sc[b] = q;
    }
}

DraftExperts dx_create(int L, int H, int n, int K, int maxp, int max_b) {
    if (L < 32 || H < 32 || L % 32 || H % 32 || L > 32768 || H > 32768 || n < 1 || K < 1 || maxp < K) die("dx_create: latent %d, hidden %d, %d records, %d routed of %d", L, H, n, K, maxp);
    DraftExperts d;
    d.L = L; d.H = H; d.n = n; d.K = K;
    d.rec = (q2_bytes(H, L) + q2_bytes(L, H) + 255) & ~(size_t)255;
    d.mem = alloc(d.rec * (size_t)n);
    d.g = alloc_n<f32>((size_t)K * (size_t)H);
    Module* m = compile("mtpx", MX_SRC, {strf("L=%d", L), strf("H=%d", H), strf("MAXP=%d", maxp), strf("MAXB=%d", max_b), strf("R1=%d", kR1), strf("RU=%d", kRU), strf("R2=%d", kR2), strf("SBASE=%uu", kScaleBase)});
    d.p1 = function(m, "mx_1");
    d.p2 = function(m, "mx_2");
    return d;
}
void dx_free(DraftExperts& d) {
    if (d.mem) release(d.mem);
    if (d.g) release(d.g);
    d = DraftExperts();
}
void dx_run(const DraftExperts& d, dptr list, dptr r, dptr z, f32 clamp) {
    dptr g = d.g;
    launch1(d.p1, (u32)(d.K * ((d.H + kR1 - 1) / kR1)), (u32)((d.L / 32 + 31) / 32 * 32), list, r, g, clamp);
    launch1(d.p2, (u32)((d.L + kR2 - 1) / kR2), (u32)((d.H / 32 + 31) / 32 * 32), list, g, z);
}

} // namespace nc::gpu
