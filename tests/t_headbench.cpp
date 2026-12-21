// t_headbench — measurement program for cheaper first passes of the output head (src/gpu/head2.h), on the real matrix:
//   draft  1 bit per weight (sign), one scale and one correction per row: ranks the rows WITHOUT a proof, the best ones
//          are scored exactly (head2_tail);
//   cert4  today's plane H for four hidden states in one pass, bound = one stored norm per row times a weighted norm of
//          the state (Cauchy-Schwarz) instead of the second accumulation chain;
//   five   a 5-bit fixed-point plane with the same kind of bound.
//   t_headbench.exe <ckpt dir> <states.bin> <calib.bin> [--bench N] [--stride N]
// states.bin: records {i32 position, i32 token, f32 h[3072]}; calib.bin: f32 rms[3072] (typical |h_c|), f32 u1[3072] (unit
// vector, the main direction of h), both from other texts. Any values keep the bounds valid.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>

#include "../src/gpu/head2.h"
#include "../src/gpu/small.h"
#include "../src/load/ckpt.h"
#include "../src/load/dense.h"

using namespace nc;
using gpu::dptr;

static const char* SRC = R"KS(
typedef unsigned int u32;
typedef unsigned long long u64;
#ifndef NP
#define NP 8
#endif
__device__ __forceinline__ u32 okey(float f) { const u32 b = __float_as_uint(f); return (b & 0x80000000u) ? ~b : (b | 0x80000000u); }
__device__ __forceinline__ u64 lanemax(u64 key) {
    for (int o = 16; o > 0; o >>= 1) { const u64 k = __shfl_xor_sync(0xffffffffu, key, o); key = k > key ? k : key; }
    return key;
}

// x' = crms x in NP-bit offset binary, as bit planes: planes[k * NP + p] = the uint4 of plane p for columns [128 k, 128 k + 128)
// meta = {step, u1 . x, |x / rms| / sqrt(cols), 0}. One block of 1024 threads (cols = 3072).
extern "C" __global__ void dq(const float* __restrict__ x, const float* __restrict__ crms, const float* __restrict__ u1, const float* __restrict__ rms,
                              u32* __restrict__ planes, float* __restrict__ meta) {
    __shared__ float sm[32], s1[32], s2[32];
    __shared__ float step;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    float v[3], m = 0.f, a = 0.f, b = 0.f;
    for (int i = 0; i < 3; ++i) {
        const int c = i * 1024 + t;
        v[i] = x[c] * crms[c];
        m = fmaxf(m, fabsf(v[i]));
        a += x[c] * u1[c];
        const float q = x[c] / rms[c];
        b += q * q;
    }
    for (int o = 16; o > 0; o >>= 1) { m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o)); a += __shfl_xor_sync(0xffffffffu, a, o); b += __shfl_xor_sync(0xffffffffu, b, o); }
    if (lane == 0) { sm[warp] = m; s1[warp] = a; s2[warp] = b; }
    __syncthreads();
    if (t == 0) {
        for (int i = 1; i < 32; ++i) { sm[0] = fmaxf(sm[0], sm[i]); s1[0] += s1[i]; s2[0] += s2[i]; }
        step = fmaxf(sm[0], 1e-30f) / ((float)(1 << (NP - 1)) - 0.5f);
        meta[0] = step; meta[1] = s1[0]; meta[2] = sqrtf(s2[0] / 3072.f); meta[3] = 0.f;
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

// draft: rows in groups of 32 (one warp), group layout [24 steps][32 rows] uint4; J groups per warp in parallel.
// z_r = al_r step (cols (2^NP - 1) / 2 - sum_p 2^p popc(S_r ^ X_p)) + eu_r (u1 . x);  Z = z + kap sg_r |x|
#define J 4
extern "C" __global__ void dr(const uint4* __restrict__ S, const float4* __restrict__ rc, const uint4* __restrict__ planes, const float* __restrict__ meta,
                              float kap, float* __restrict__ Z, u64* __restrict__ part) {
    const int lane = threadIdx.x & 31, w = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int acc[J][NP];
#pragma unroll
    for (int j = 0; j < J; ++j)
#pragma unroll
        for (int p = 0; p < NP; ++p) acc[j][p] = 0;
#pragma unroll 4
    for (int k = 0; k < 24; ++k) {
        uint4 s[J];
#pragma unroll
        for (int j = 0; j < J; ++j) s[j] = S[((size_t)(w * J + j) * 24 + k) * 32 + lane];
#pragma unroll
        for (int p = 0; p < NP; ++p) {
            const uint4 b = planes[k * NP + p];
#pragma unroll
            for (int j = 0; j < J; ++j) acc[j][p] += __popc(s[j].x ^ b.x) + __popc(s[j].y ^ b.y) + __popc(s[j].z ^ b.z) + __popc(s[j].w ^ b.w);
        }
    }
    const float st = meta[0], ux = meta[1], xn = meta[2] * kap;
    u64 key = 0;
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int r = (w * J + j) * 32 + lane;
        int t = 0;
#pragma unroll
        for (int p = 0; p < NP; ++p) t += acc[j][p] << p;
        const float4 c = rc[r];
        const float z = c.x * (st * (1536.f * (float)((1 << NP) - 1) - (float)t)) + c.y * ux;
        Z[r] = z + c.z * xn;
        const u64 kk = ((u64)okey(z) << 32) | (u64)(~(u32)r);
        key = kk > key ? kk : key;
    }
    key = lanemax(key);
    if (lane == 0) part[w] = key;
}

#define WS(t) for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
// four states over plane H. X4: [4][cols]; en[r]: certified error norm; hn: 4 state norms (rounded up). U4: [4][rows], part4: [4][blocks]
#ifndef NV
#define NV 4
#endif
extern "C" __global__ void h4(const unsigned char* __restrict__ HP, const u32* __restrict__ XP, const u32* __restrict__ XE, const float* __restrict__ X4,
                              const float* __restrict__ en, float4 hn, float* __restrict__ U4, u64* __restrict__ part4, int rows, int np, int R) {
    extern __shared__ float red[];     // [NV][R][3]
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float xr[NV][32];
#pragma unroll
    for (int v = 0; v < NV; ++v) {
        const float4* xp = (const float4*)(X4 + 3072 * v + 32 * tid);
#pragma unroll
        for (int i = 0; i < 8; ++i) { const float4 q = xp[i]; xr[v][4 * i] = q.x; xr[v][4 * i + 1] = q.y; xr[v][4 * i + 2] = q.z; xr[v][4 * i + 3] = q.w; }
    }
    const int r0 = blockIdx.x * R, rn = min(R, rows - r0);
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
#pragma unroll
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
    const float hv[4] = {hn.x, hn.y, hn.z, hn.w};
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
            float u = __fmaf_ru(ev, hv[v], t);
            if (!(fabsf(u) <= 3.0e38f)) u = __int_as_float(0x7f800000);
            U4[(size_t)v * rows + r0 + tid] = u;
            key = ((u64)okey(u) << 32) | (u64)(~(u32)(r0 + tid));
        }
        key = lanemax(key);
        if (lane == 0) kk[warp] = key;
        __syncthreads();
        if (tid == 0) { key = kk[0] > kk[1] ? kk[0] : kk[1]; part4[v * np + blockIdx.x] = key > kk[2] ? key : kk[2]; }
        __syncthreads();
    }
}

// 5-bit fixed point: row = [96] uint4 (codes 0..25 of the block) [96] u32 (the last 32 bits) [96] scale bytes = 2016 bytes
// weight ~ st (code - 15.5), st = as_float((scale byte << 20) + base)
extern "C" __global__ void h5(const unsigned char* __restrict__ P5, u32 base, const float* __restrict__ x, const float* __restrict__ en, float hn,
                              float* __restrict__ U, u64* __restrict__ part, int rows, int R) {
    extern __shared__ float red[];     // [R][3]
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float xr[32], sx = 0.f;
    const float4* xp = (const float4*)(x + 32 * tid);
#pragma unroll
    for (int i = 0; i < 8; ++i) { const float4 q = xp[i]; xr[4 * i] = q.x; xr[4 * i + 1] = q.y; xr[4 * i + 2] = q.z; xr[4 * i + 3] = q.w; sx += (q.x + q.y) + (q.z + q.w); }
    sx *= 1.484375f;                   // 1 + 15.5 / 32
    const int r0 = blockIdx.x * R, rn = min(R, rows - r0);
    for (int rl = 0; rl < rn; ++rl) {
        const unsigned char* h = P5 + (size_t)(r0 + rl) * 2016;
        const uint4 a = *(const uint4*)(h + 16 * tid);
        const u32 e = *(const u32*)(h + 1536 + 4 * tid);
        const float st = __uint_as_float(((u32)h[1920 + tid] << 20) + base);          // 32 st
        const u32 q[6] = {a.x, a.y, a.z, a.w, e, 0u};
        float p[2] = {0.f, 0.f};
#pragma unroll
        for (int c = 0; c < 32; ++c) {
            const int bit = 5 * c, w = bit >> 5, o = bit & 31;
            u32 v;                                            // code at bits 18..22
            if (o > 27) v = __funnelshift_r(q[w], q[w + 1], o) << 18;
            else v = o >= 18 ? q[w] >> (o - 18) : q[w] << (18 - o);
            p[c & 1] = fmaf(__uint_as_float((v & 0x007C0000u) | 0x3F800000u), xr[c], p[c & 1]);
        }
        float t = ((p[0] + p[1]) - sx) * st;
        WS(t);
        if (lane == 0) red[rl * 3 + warp] = t;
    }
    __syncthreads();
    u64 key = 0;
    if (tid < rn) {
        const float t = (red[tid * 3] + red[tid * 3 + 1]) + red[tid * 3 + 2];
        float u = __fmaf_ru(en[r0 + tid], hn, t);
        if (!(fabsf(u) <= 3.0e38f)) u = __int_as_float(0x7f800000);
        U[r0 + tid] = u;
        key = ((u64)okey(u) << 32) | (u64)(~(u32)(r0 + tid));
    }
    if (warp == 0) { key = lanemax(key); if (lane == 0) part[blockIdx.x] = key; }
}
)KS";

static f32 up(double v) { f32 f = (f32)v; while ((double)f < v) f = std::nextafter(f, INFINITY); return f; }
static f32 bf16(u16 b) { const u32 v = (u32)b << 16; f32 f; memcpy(&f, &v, 4); return f; }
template <class F> static void par(int n, F f) {
    const int nt = 8;
    std::vector<std::thread> t;
    for (int k = 0; k < nt; k++) t.emplace_back([=] { for (int i = (int)((i64)n * k / nt); i < (int)((i64)n * (k + 1) / nt); i++) f(i); });
    for (auto& x : t) x.join();
}

int main(int argc, char** argv) {
    if (argc < 4) die("usage: t_headbench <ckpt dir> <states.bin> <calib.bin> [--bench N] [--stride N]");
    int bench = 200, stride = 1;
    for (int i = 4; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--bench")) bench = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--stride")) stride = atoi(argv[i + 1]);
    }
    const int D = 3072;
    struct Rec { int pos, tok; f32 h[3072]; };
    std::vector<Rec> st;
    { FILE* f = fopen(argv[2], "rb"); if (!f) die("cannot open %s", argv[2]); auto r = std::make_unique<Rec>(); int k = 0; while (fread(r.get(), sizeof(Rec), 1, f) == 1) if (k++ % stride == 0) st.push_back(*r); fclose(f); }
    std::vector<f32> rms(D), u1(D);
    { FILE* f = fopen(argv[3], "rb"); if (!f || fread(rms.data(), 4, D, f) != D || fread(u1.data(), 4, D, f) != D) die("calib"); fclose(f); }
    gpu::init();
    gpu::linear_set_pack12(true);
    Checkpoint ck = Checkpoint::open(argv[1]);
    HeadHost hh = load_head(ck);
    const int V = hh.out.rows;
    if (hh.out.cols != D || V % 1024) die("shape");
    const u16* W = (const u16*)hh.out.w.data();
    gpu::Head2Mat m;
    std::string why;
    if (!gpu::head2_upload(hh.out, m, &why)) die("%s", why.c_str());
    // ---- host side of the three formats
    std::vector<double> cs(D, 0.0);
    for (int r = 0; r < V; r += 4) for (int c = 0; c < D; c++) { const double w = bf16(W[(size_t)r * D + c]); cs[c] += w * w; }
    std::vector<f32> crms(D), dd(D);
    double lg = 0;
    for (int c = 0; c < D; c++) { crms[c] = (f32)std::sqrt(cs[c] / (V / 4)); dd[c] = (f32)std::sqrt(rms[c] / crms[c]); lg += std::log(dd[c]) / D; }
    for (int c = 0; c < D; c++) dd[c] = (f32)(dd[c] / std::exp(lg));
    std::vector<u32> S((size_t)V * 96, 0);
    std::vector<f32> rc((size_t)V * 4), enH(V), en5(V);
    std::vector<u8> p5((size_t)V * 2016);
    const u32 base = (u32)(127 - 24) << 23;                         // scale byte 0 = 2^-24 (of 32 st)
    // roundings on a term: 32 (chain) + 5 (warp tree) + 2 (warps) + the exceptions of the row, first order, rounded up
    const double gam = (40 + m.max_exc) * std::ldexp(1.0, -24);
    par(V, [&](int r) {
        const u16* w = W + (size_t)r * D;
        double l1 = 0, wn = 0, eH = 0, e5 = 0;
        f32 v[3072];
        for (int c = 0; c < D; c++) { v[c] = bf16(w[c]); l1 += std::fabs(v[c] / crms[c]); wn += (double)v[c] * v[c] * dd[c] * dd[c]; }
        const double al = l1 / D;
        double eu = 0, sg = 0;
        const int g = r / 32, lane = r % 32;
        for (int c = 0; c < D; c++) {
            const bool pos = v[c] >= 0;
            const double e = v[c] - (pos ? al : -al) * crms[c];
            eu += e * u1[c];
            sg += e * e * rms[c] * rms[c];
            if (pos) S[(((size_t)g * 24 + c / 128) * 32 + lane) * 4 + (c % 128) / 32] |= 1u << (c & 31);
        }
        rc[(size_t)r * 4] = (f32)al; rc[(size_t)r * 4 + 1] = (f32)eu; rc[(size_t)r * 4 + 2] = (f32)std::sqrt(sg); rc[(size_t)r * 4 + 3] = 0;
        u8* q = p5.data() + (size_t)r * 2016;
        memset(q, 0, 2016);
        for (int b = 0; b < 96; b++) {
            f32 mx = 0;
            for (int c = 0; c < 32; c++) mx = std::max(mx, std::fabs(v[b * 32 + c]));
            // smallest representable 32 st >= 2 mx (st = mx / 16)
            u32 fb; const f32 want = std::max(2.0f * mx, std::ldexp(1.0f, -24)); memcpy(&fb, &want, 4);
            u32 k = (fb - base + 0xFFFFFu) >> 20;
            if (k > 255) die("scale range");
            q[1920 + b] = (u8)k;
            const u32 sb = (k << 20) + base; f32 s32; memcpy(&s32, &sb, 4);
            const double stp = s32 / 32.0;
            for (int c = 0; c < 32; c++) {
                const int code = std::min(31, std::max(0, (int)std::floor(v[b * 32 + c] / stp) + 16));
                const int bit = 5 * c;
                u8* dst = bit < 128 ? q + 16 * b : q + 1536 + 4 * b;
                for (int i = 0; i < 5; i++) if ((code >> i) & 1) {
                    const int bi = bit + i;
                    u8* t = bi < 128 ? q + 16 * b + bi / 8 : q + 1536 + 4 * b + (bi - 128) / 8;
                    *t |= (u8)(1u << (bi % 8));
                }
                (void)dst;
                const double e = (v[b * 32 + c] - stp * (code - 15.5)) * dd[b * 32 + c];
                e5 += e * e;
            }
        }
        // plane H: w^ = the weight with its 4 low mantissa bits replaced by 1000b (every weight is treated as regular here:
        // an exception has error 0, so this is an over-estimate)
        for (int c = 0; c < D; c++) { const double e = ((double)v[c] - (double)bf16((u16)((w[c] & 0xFFF0u) | 8u))) * dd[c]; eH += e * e; }
        // rounding: |computed - exact| of both sums <= gam (|w^| + |w|) |x| ; for the 5-bit form the terms are up to 2 * 32 st |x|
        enH[r] = up((std::sqrt(eH) + 2.2 * gam * std::sqrt(wn)) * (1 + 1e-6));
        en5[r] = up((std::sqrt(e5) + 40 * gam * std::sqrt(wn)) * (1 + 1e-6));
    });
    printf("bound norms: plane H median-ish %.4f, 5 bits %.4f (row 1000)\n", enH[1000], en5[1000]);
    std::vector<f32> irm(rms);
    const dptr dS = gpu::upload_new(S), dR = gpu::upload_new(rc), dH = gpu::upload_new(enH), d5 = gpu::upload_new(en5), dP5 = gpu::upload_new(p5), dC = gpu::upload_new(crms), dU1 = gpu::upload_new(u1), dRms = gpu::upload_new(rms);
    const int cap = 4096, cap2 = 65536, capd = 16384;
    const dptr x = gpu::alloc(4 * 4 * D), U = gpu::alloc((size_t)V * 16), scr = gpu::alloc(gpu::head2_scratch_bytes(V, cap2)), out = gpu::alloc(gpu::cand_out_bytes(cap)), pl = gpu::alloc(24 * 10 * 16), meta = gpu::alloc(64),
               part = gpu::alloc(8 * (size_t)V * 4), z = gpu::alloc((size_t)V * 4);
    const char* npd[] = {"NP=8", "NP=10"};
    gpu::Fn Fdq[2], Fdr[2], F4, F5;
    for (int k = 0; k < 2; k++) { gpu::Module* mm = gpu::compile("headbench", SRC, {npd[k]}); Fdq[k] = gpu::function(mm, "dq"); Fdr[k] = gpu::function(mm, "dr"); if (!k) { F4 = gpu::function(mm, "h4"); F5 = gpu::function(mm, "h5"); } }
    const f32 delta = (f32)std::log(0.005);
    int blk = 64;
    auto draft_rank = [&](int k, f32 kap) {
        gpu::launch1(Fdq[k], 1, 1024, x, dC, dU1, dRms, pl, meta);
        gpu::launch1(Fdr[k], (u32)(V / 128 / (blk / 32)), (u32)blk, dS, dR, pl, meta, kap, U, part);
    };
    auto draft = [&](int k, f32 win, f32 kap) { draft_rank(k, kap); gpu::head2_tail(m, x, delta, win, U, part, V / 128, scr, capd, out, cap); };
    int R4 = 4, R5 = 4;
    struct F4v { f32 v[4]; };
    alignas(16) F4v hn;
    auto snorm = [&](const f32* h) { double s = 0; for (int c = 0; c < D; c++) { const double q = (double)h[c] / dd[c]; s += q * q; } return up(std::sqrt(s) * (1 + 1e-6)); };
    auto cert4 = [&]() {
        dptr H = m.H, XP = m.n_exc ? m.tab : 0, XE = m.ent;
        int rows = V, np = (V + R4 - 1) / R4;
        void* a[] = {&H, &XP, &XE, (void*)&x, (void*)&dH, &hn, (void*)&U, (void*)&part, &rows, &np, &R4};
        gpu::launch(F4, (u32)np, 1, 1, 96, 1, 1, 4u * 4 * R4 * 3, a);
    };
    auto five = [&]() {
        u32 b = base; int rows = V;
        void* a[] = {(void*)&dP5, &b, (void*)&x, (void*)&d5, &hn, (void*)&U, (void*)&part, &rows, &R5};
        gpu::launch(F5, (u32)((V + R5 - 1) / R5), 1, 1, 96, 1, 1, 4u * R5 * 3, a);
    };
    // ---- results on the states: reference candidates = head2_select
    struct Cand { std::vector<std::pair<u32, u32>> p; u32 mx = 0, status = 0, sel = 0; };
    std::vector<u32> hb(gpu::cand_out_bytes(cap) / 4);
    auto fetch = [&]() {
        Cand c;
        gpu::download(hb.data(), out, hb.size() * 4);
        c.mx = hb[1]; c.status = hb[2]; c.sel = hb[3];
        if (c.status == 0) for (u32 i = 0; i < std::min<u32>(hb[0], (u32)cap); i++) c.p.push_back({hb[4 + 2 * i], hb[5 + 2 * i]});
        std::sort(c.p.begin(), c.p.end());
        return c;
    };
    auto cdf = [&](const Cand& c, std::vector<int>& id, std::vector<double>& p) {   // default sampler: T = 1, min_p
        id.clear(); p.clear();
        f32 M; memcpy(&M, &c.mx, 4);
        double s = 0;
        for (auto& q : c.p) { f32 v; memcpy(&v, &q.second, 4); if (v >= M + delta) { id.push_back((int)q.first); p.push_back(std::exp((double)v - M)); s += p.back(); } }
        for (double& v : p) v /= s;
    };
    auto agree = [&](const Cand& a, const Cand& b) {          // probability that the same u gives the same token
        std::vector<int> ia, ib; std::vector<double> pa, pb; cdf(a, ia, pa); cdf(b, ib, pb);
        double t = 0, cb = 0; size_t i = 0; double ca = 0;
        for (size_t j = 0; j < ib.size(); j++) {
            while (i < ia.size() && ia[i] < ib[j]) ca += pa[i++];
            if (i < ia.size() && ia[i] == ib[j]) t += std::max(0.0, std::min(ca + pa[i], cb + pb[j]) - std::max(ca, cb));
            cb += pb[j];
        }
        return t;
    };
    struct Cfg { const char* n; int k; f32 w, kap; };
    const Cfg cfg[] = {{"8 planes, window 10", 0, 10, 0}, {"8 planes, window 11", 0, 11, 0}, {"8 planes, window 12", 0, 12, 0}, {"8 planes, window 13", 0, 13, 0}, {"10 planes, window 11", 1, 11, 0}, {"10 planes, window 12", 1, 12, 0}};
    const int NC = 6;
    std::vector<double> badc[NC], fbc[NC];
    std::vector<int> nc;
    double bad[NC] = {}, rowsum[NC] = {}; int fb[NC] = {}, n5bad = 0, n4bad = 0; std::vector<u32> s5, s4, sref;
    std::vector<f32> zr(V), ur(V);
    double least5 = 1e9, least4 = 1e9;
    const int N = (int)st.size();
    for (int i = 0; i < N; i++) {
        gpu::upload(x, st[i].h, 4 * D);
        const bool newc = i == 0 || st[i].pos != st[i - 1].pos + stride;
        if (newc) nc.push_back(0);
        nc.back()++;
        gpu::head2_select(m, x, delta, U, scr, cap2, out, cap);
        const Cand ref = fetch();
        sref.push_back(ref.sel);
        for (int k = 0; k < NC; k++) {
            if (newc) { badc[k].push_back(0); fbc[k].push_back(0); }
            draft(cfg[k].k, cfg[k].w, cfg[k].kap);
            const Cand c = fetch();
            if (c.status) { fb[k]++; fbc[k].back()++; }
            else { badc[k].back() += 1 - agree(ref, c); bad[k] += 1 - agree(ref, c); rowsum[k] += c.sel; }
        }
        hn.v[0] = snorm(st[i].h);
        five();
        gpu::head2_tail(m, x, delta, 0, U, part, (V + R5 - 1) / R5, scr, cap2, out, cap);
        { const Cand c = fetch(); s5.push_back(c.status == 2 ? c.sel : c.sel); if (c.status == 0 && ref.status == 0 && (c.p != ref.p || c.mx != ref.mx)) n5bad++; }
        const bool chk = i % 97 == 0;
        if (chk) { gpu::download(ur.data(), U, 4 * (size_t)V); gpu::head2_full(m, x, z); gpu::download(zr.data(), z, 4 * (size_t)V); for (int r = 0; r < V; r++) least5 = std::min(least5, (double)ur[r] - zr[r]); }
        // four states: this one and three others
        for (int v = 1; v < 4; v++) { const Rec& o = st[(size_t)((i + 1000 * v) % N)]; gpu::upload(x + 4 * D * v, o.h, 4 * D); hn.v[v] = snorm(o.h); }
        cert4();
        gpu::head2_tail(m, x, delta, 0, U, part, (V + R4 - 1) / R4, scr, cap2, out, cap);
        { const Cand c = fetch(); s4.push_back(c.sel); if (c.status == 0 && ref.status == 0 && (c.p != ref.p || c.mx != ref.mx)) n4bad++; }
        if (chk) { gpu::download(ur.data(), U, 4 * (size_t)V); for (int r = 0; r < V; r++) least4 = std::min(least4, (double)ur[r] - zr[r]); }
    }
    auto q = [](std::vector<u32> v, double p) { std::sort(v.begin(), v.end()); return v[(size_t)(p * (v.size() - 1))]; };
    auto mean = [](const std::vector<u32>& v) { double s = 0; for (u32 a : v) s += a; return s / v.size(); };
    printf("%d states\n", N);
    for (int k = 0; k < NC; k++) printf("draft %-26s wrong tokens %.4f %%, more than %d rows %.2f %%, mean rows %.0f\n", cfg[k].n, 100 * bad[k] / std::max(1, N - fb[k]), capd, 100.0 * fb[k] / N, rowsum[k] / std::max(1, N - fb[k]));
    for (int k = 0; k < NC; k++) {
        printf("  %-22s per conversation (states: wrong %% / fallback %%):", cfg[k].n);
        for (size_t c = 0; c < nc.size(); c++) if (nc[c] > 20) printf(" %d: %.3f/%.1f", nc[c], 100 * badc[k][c] / nc[c], 100 * fbc[k][c] / nc[c]);
        printf("\n");
    }
    printf("rows selected (median / mean / p99 / max): today %u / %.0f / %u / %u; plane H, norm bound %u / %.0f / %u / %u; 5 bits %u / %.0f / %u / %u\n", q(sref, .5), mean(sref), q(sref, .99), q(sref, 1), q(s4, .5), mean(s4), q(s4, .99), q(s4, 1),
           q(s5, .5), mean(s5), q(s5, .99), q(s5, 1));
    printf("candidate sets that differ from head2_select: plane H 4 states %d, 5 bits %d; least (bound - exact): %.4f, %.4f\n", n4bad, n5bad, least4, least5);
    // ---- timing: median of 5 series of `bench` back-to-back calls, over 4 states
    gpu::Event e0 = gpu::event_create(false, true), e1 = gpu::event_create(false, true);
    auto time = [&](auto f) {
        std::vector<double> t;
        for (int s = 0; s < 5; s++) {
            f();
            gpu::sync();
            gpu::record(e0);
            for (int i = 0; i < bench; i++) f();
            gpu::record(e1);
            gpu::event_wait(e1);
            t.push_back(gpu::event_ms(e0, e1) * 1e3 / bench);
        }
        std::sort(t.begin(), t.end());
        return t[2];
    };
    for (int s = 0; s < 6; s++) {
        const Rec& o = st[(size_t)N * (2 * s + 1) / 12];
        for (int v = 0; v < 4; v++) { gpu::upload(x + 4 * D * v, o.h, 4 * D); hn.v[v] = snorm(o.h); }
        printf("state %d: select today %.1f us", s, time([&] { gpu::head2_select(m, x, delta, U, scr, cap2, out, cap); }));
        for (int k = 0; k < 2; k++) for (f32 w : {10.f, 12.f, 13.f}) printf(" | %s rank %.1f, total window %g %.1f", npd[k], time([&] { draft_rank(k, 0); }), w, time([&] { draft(k, w, 0); }));
        printf("\n");
        for (int R : {8, 16, 24, 32, 48, 64}) { R4 = R; printf("   cert4 R %d: pass %.1f us, with 4 selections %.1f\n", R, time([&] { cert4(); }), time([&] { cert4(); for (int v = 0; v < 4; v++) gpu::head2_tail(m, x + 4 * D * v, delta, 0, U + 4 * (dptr)V * v, part + 8 * (dptr)((V + R4 - 1) / R4) * v, (V + R4 - 1) / R4, scr, cap2, out, cap); })); }
        for (int R : {8, 16, 32}) { R5 = R; printf("   five R %d: pass %.1f us, with selection %.1f\n", R, time([&] { five(); }), time([&] { five(); gpu::head2_tail(m, x, delta, 0, U, part, (V + R5 - 1) / R5, scr, cap2, out, cap); })); }
        fflush(stdout);
    }
    return 0;
}
