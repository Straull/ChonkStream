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
    __shared__ float sm[32], s1[32], s2[32];
    __shared__ float step;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    float v[3], m = 0.f, a = 0.f, b = 0.f;
    for (int i = 0; i < 3; ++i) {
        const int c = i * 1024 + t;
        const float xc = x[c];
        xs[c] = xc;
        v[i] = xc * crms[c];
        m = fmaxf(m, fabsf(v[i]));
        a += xc * u1[c];
        const float q = __fmul_ru(fabsf(xc), dinv[c]);
        b = __fmaf_ru(q, q, b);
    }
    for (int o = 16; o > 0; o >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        a += __shfl_xor_sync(0xffffffffu, a, o);
        b = __fadd_ru(b, __shfl_xor_sync(0xffffffffu, b, o));
    }
    if (lane == 0) { sm[warp] = m; s1[warp] = a; s2[warp] = b; }
    __syncthreads();
    if (t == 0) {
        for (int i = 1; i < 32; ++i) { sm[0] = fmaxf(sm[0], sm[i]); s1[0] += s1[i]; s2[0] = __fadd_ru(s2[0], s2[i]); }
        step = fmaxf(sm[0], 1e-30f) / ((float)(1 << (NP - 1)) - 0.5f);
        meta[0] = step; meta[1] = s1[0];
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

// draft: rows in groups of 32 (one warp), J groups per warp in parallel.
// Z_r = scale_r step (cols (2^NP - 1) / 2 - sum_p 2^p popc(S_r ^ X_p)) + corr_r (u1 . x)
extern "C" __global__ void dr(const uint4* __restrict__ S, const float2* __restrict__ rc, const uint4* __restrict__ planes, const float* __restrict__ meta,
                              float* __restrict__ Z, u64* __restrict__ part) {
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
    const float st = meta[0], ux = meta[1];
    u64 key = 0;
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int r = (w * J + j) * 32 + lane;
        int t = 0;
#pragma unroll
        for (int p = 0; p < NP; ++p) t += acc[j][p] << p;
        const float2 c = rc[r];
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
extern "C" __global__ void h4(const unsigned char* __restrict__ HP, const u32* __restrict__ XP, const u32* __restrict__ XE, const float* __restrict__ X4,
                              const float* __restrict__ en, const float* __restrict__ hn, float* __restrict__ U4, u64* __restrict__ part4, int rows, int np, int R,
                              int b0, float kabs) {
    extern __shared__ float red[];     // [NV][R][3]
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float xr[NV][32];
#pragma unroll
    for (int v = 0; v < NV; ++v) {
        const float4* xp = (const float4*)(X4 + 3072 * v + 32 * tid);
#pragma unroll
        for (int i = 0; i < 8; ++i) { const float4 q = xp[i]; xr[v][4 * i] = q.x; xr[v][4 * i + 1] = q.y; xr[v][4 * i + 2] = q.z; xr[v][4 * i + 3] = q.w; }
    }
    const int blk = blockIdx.x + b0, r0 = blk * R, rn = min(R, rows - r0);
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

Fn g_dq, g_dr, g_h4, g_ck;
void hd_init() {
    if (g_dq) return;
    Module* m = compile("headdraft", HD_SRC);
    g_dr = function(m, "dr");
    g_h4 = function(m, "h4");
    g_ck = function(m, "ck");
    g_dq = function(m, "dq");
}
f32 up(double v) { f32 f = (f32)v; while ((double)f < v) f = std::nextafter(f, INFINITY); return f; }
f32 bf16(u16 b) { const u32 v = (u32)b << 16; f32 f; memcpy(&f, &v, 4); return f; }

} // namespace

bool draft_upload(const HostMat& h, const Head2Mat& m, DraftMat& d, std::string* why) {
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
        const int g = r / 32, lane = r % 32;
        for (int c = 0; c < D; c++) {
            const bool pos = v[c] >= 0;
            eu += (v[c] - (pos ? al : -al) * crms[(size_t)c]) * u1[(size_t)c];
            if (pos) S[(((size_t)g * 24 + (size_t)c / 128) * 32 + (size_t)lane) * 4 + (size_t)(c % 128) / 32] |= 1u << (c & 31);
        }
        rc[(size_t)r * 2] = (f32)al;
        rc[(size_t)r * 2 + 1] = (f32)eu;
        const double a = std::sqrt(eH), b = std::sqrt(wn);
        en[(size_t)r] = up((a * (1 + g1) + (g1 + g2) * b) * (1 + 1e-9));       // 1e-9: the roundings of this computation
    });
    d.rows = V;
    d.S = upload_new(S); d.rc = upload_new(rc); d.en = upload_new(en);
    d.crms = upload_new(crms); d.u1 = upload_new(u1); d.dinv = upload_new(dinv);
    d.planes = alloc(24 * 8 * 16); d.meta = alloc(64);
    d.bytes = S.size() * 4 + rc.size() * 4 + en.size() * 4 + 3 * (size_t)D * 4 + 24 * 8 * 16 + 64;
    d.sec = t0.sec();
    return true;
}

void draft_release(DraftMat& d) {
    for (dptr p : {d.S, d.rc, d.en, d.crms, d.u1, d.dinv, d.planes, d.meta}) if (p) release(p);
    d = DraftMat();
}

void draft_prepare(const DraftMat& d, dptr x, dptr xs, dptr hn) {
    hd_init();
    dptr a = d.crms, b = d.u1, c = d.dinv, p = d.planes, q = d.meta;
    launch1(g_dq, 1, 1024, x, a, b, c, p, q, xs, hn);
}

void draft_rank(const DraftMat& d, dptr Z, dptr part) {
    hd_init();
    dptr S = d.S, rc = d.rc, p = d.planes, q = d.meta;
    launch1(g_dr, (u32)(d.rows / 256), 64, S, rc, p, q, Z, part);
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
