// small.cpp — see small.h. The kernels are written from the unfused kernels of linear.cpp (RES_SRC, NORM_SRC,
// ELT_SRC add2 / sinit): same per-thread channel ownership (thread t owns c = t + k*T), same fmaf expressions, same
// two-level warp-shuffle reduction, same final expressions, so the outputs are bit-identical.
#include "small.h"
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
                                                        float w0, float w1, float w2, float h0, float h1, float h2) {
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
struct DynMoe { unsigned mask; float w[32]; };
__device__ __forceinline__ void moes_body(const float* yg, const float* yc, unsigned mask, const float* w, int k, const float* g, float* z,
                                          float* y, int n, float eps) {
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
                t = __fadd_rn(t, __fmul_rn(w[i], src[(size_t)i * n + c]));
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
extern "C" __global__ void __launch_bounds__(1024) moes(const float* yg, const float* yc, unsigned mask, Wts wt, int k, const float* g, float* z,
                                                        float* y, int n, float eps) {
    moes_body(yg, yc, mask, wt.w, k, g, z, y, n, eps);
}
extern "C" __global__ void __launch_bounds__(1024) moes_dyn(const float* yg, const float* yc, const DynMoe* dm, int k, const float* g, float* z,
                                                            float* y, int n, float eps) {
    moes_body(yg, yc, dm->mask, dm->w, k, g, z, y, n, eps);
}
struct BatchMoe { unsigned mask[4]; float w[4][32]; };
extern "C" __global__ void __launch_bounds__(1024) moes_batch(const float* yg, const float* yc, BatchMoe bm, int k, const float* g, float* z,
                                                              float* y, int n, float eps) {
    const int b = blockIdx.x;
    const size_t yoff = (size_t)b * (size_t)k * (size_t)n;
    const size_t ooff = (size_t)b * (size_t)n;
    moes_body(yg ? yg + yoff : 0, yc ? yc + yoff : 0, bm.mask[b], bm.w[b], k, g, z ? z + ooff : 0, y + ooff, n, eps);
}
extern "C" __global__ void __launch_bounds__(1024) moes_batch_dyn(const float* yg, const float* yc, const BatchMoe* bm, int k, const float* g, float* z,
                                                                  float* y, int n, float eps) {
    const int b = blockIdx.x;
    const size_t yoff = (size_t)b * (size_t)k * (size_t)n;
    const size_t ooff = (size_t)b * (size_t)n;
    moes_body(yg ? yg + yoff : 0, yc ? yc + yoff : 0, bm->mask[b], bm->w[b], k, g, z ? z + ooff : 0, y + ooff, n, eps);
}
)KS";

const char* HOST_SRC = R"KS(
extern "C" __global__ void tohost(const float* __restrict__ src, float* dst, unsigned* flag, int n, unsigned seq) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *(volatile unsigned*)flag = seq;
}
extern "C" __global__ void tohost4(const float* __restrict__ src, float* dst, unsigned* flag, int n, unsigned seq) {
    const int n4 = n >> 2;
    const float4* s4 = (const float4*)src;
    float4* d4 = (float4*)dst;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) d4[i] = s4[i];
    for (int i = (n4 << 2) + threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *(volatile unsigned*)flag = seq;
}
extern "C" __global__ void tohost_dyn(const float* __restrict__ src, float* dst, unsigned* flag, int n, const unsigned* seq_ptr) {
    const unsigned seq = *(const volatile unsigned*)seq_ptr;
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *(volatile unsigned*)flag = seq;
}
extern "C" __global__ void tohost4_dyn(const float* __restrict__ src, float* dst, unsigned* flag, int n, const unsigned* seq_ptr) {
    const unsigned seq = *(const volatile unsigned*)seq_ptr;
    const int n4 = n >> 2;
    const float4* s4 = (const float4*)src;
    float4* d4 = (float4*)dst;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) d4[i] = s4[i];
    for (int i = (n4 << 2) + threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *(volatile unsigned*)flag = seq;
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
__device__ __forceinline__ void ccomp_body(const float* __restrict__ x, int n, const float* __restrict__ pmax, int G, float delta,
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
extern "C" __global__ void __launch_bounds__(256) ccomp(const float* __restrict__ x, int n, const float* __restrict__ pmax, int G, float delta,
                                                        unsigned* __restrict__ cnt, uint2* __restrict__ stage, unsigned* __restrict__ out) {
    ccomp_body(x, n, pmax, G, delta, cnt, stage, out);
}
extern "C" __global__ void __launch_bounds__(256) ccomp_dyn(const float* __restrict__ x, int n, const float* __restrict__ pmax, int G,
                                                            const float* __restrict__ delta_ptr,
                                                            unsigned* __restrict__ cnt, uint2* __restrict__ stage, unsigned* __restrict__ out) {
    ccomp_body(x, n, pmax, G, *delta_ptr, cnt, stage, out);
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
Fn g_tohost = nullptr, g_tohost4 = nullptr, g_tohost_dyn = nullptr, g_tohost4_dyn = nullptr, g_sighost = nullptr;

static inline const KeyFn* find_fn(const std::vector<KeyFn>& cache, int a, int b, int c, int d) {
    for (const KeyFn& k : cache) if (k.a == a && k.b == b && k.c == c && k.d == d) return &k;
    return nullptr;
}

const KeyFn& get_fn(std::vector<KeyFn>& cache, const char* src, const char* entry, int a, int b, int c, int d, std::vector<std::string> defs, const std::string& name) {
    if (const KeyFn* hit = find_fn(cache, a, b, c, d)) return *hit;
    Module* m = compile(name.c_str(), src, defs);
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
    const int init_i = init ? 1 : 0;
    const KeyFn* kp = find_fn(g_resn, init_i, nu, n_reads, per);
    if (!kp) kp = &get_fn(g_resn, RESN_SRC, "resn", init_i, nu, n_reads, per,
                          {strf("INIT=%d", init_i), strf("NU=%d", nu), strf("NR=%d", n_reads), strf("PER=%d", per)},
                          strf("small_resn_i%d_u%d_r%d_p%d", init_i, nu, n_reads, per));
    const KeyFn& k = *kp;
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
    void* args[] = {&S, &u, &u2, &e, &rd, &H, &eps, &wv[0], &wv[1], &wv[2], &hv[0], &hv[1], &hv[2]};
    launch(k.f, (u32)B, 1, 1, (u32)T, 1, 1, 0, args);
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
    const KeyFn* kp = find_fn(g_addn, per, 0, 0, 0);
    if (!kp) kp = &get_fn(g_addn, ADDN_SRC, "addn", per, 0, 0, 0, {strf("PER=%d", per)}, strf("small_addn_p%d", per));
    const KeyFn& k = *kp;
    if (k.maxt < T) die("add_rmsnorm: the fused kernel cannot launch %d threads (limit %d) for width %d", T, k.maxt, n);
    void* args[] = {&a, &b, &gain, &z_out, &y, &n, &eps};
    launch(k.f, (u32)B, 1, 1, (u32)T, 1, 1, 0, args);
}

static std::vector<KeyFn> g_moes, g_moes_dyn, g_moes_batch, g_moes_batch_dyn;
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
    const KeyFn* kfp = find_fn(g_moes, per, 0, 0, 0);
    if (!kfp) kfp = &get_fn(g_moes, MOES_SRC, "moes", per, 0, 0, 0, {strf("PER=%d", per)}, strf("small_moes_p%d", per));
    const KeyFn& kf = *kfp;
    if (kf.maxt < T) die("moe_sum_rmsnorm: the kernel cannot launch %d threads (limit %d) for width %d", T, kf.maxt, n);
    struct Wts { f32 w[32]; } wt;
    memset(&wt, 0, sizeof wt);
    for (int i = 0; i < k; i++) wt.w[i] = w[i];
    void* args[] = {&yg, &yc, &gpu_mask, &wt, &k, &gain, &z_out, &y, &n, &eps};
    launch(kf.f, 1, 1, 1, (u32)T, 1, 1, 0, args);
}

void moe_sum_rmsnorm_dyn(dptr yg, dptr yc, dptr dyn_moe_dev, int k, dptr gain, dptr z_out, dptr y, int n, f32 eps) {
    if (n < 1 || n > kMaxWidth) die("moe_sum_rmsnorm_dyn: n = %d outside 1..%d", n, kMaxWidth);
    if (k < 0 || k > 32) die("moe_sum_rmsnorm_dyn: k = %d outside 0..32", k);
    if (!dyn_moe_dev || !y) die("moe_sum_rmsnorm_dyn: null pointer");
    const int T = nominal_threads(n);
    const int per = (n + T - 1) / T;
    const KeyFn* kfp = find_fn(g_moes_dyn, per, 0, 0, 0);
    if (!kfp) kfp = &get_fn(g_moes_dyn, MOES_SRC, "moes_dyn", per, 0, 0, 0, {strf("PER=%d", per)}, strf("small_moes_dyn_p%d", per));
    const KeyFn& kf = *kfp;
    if (kf.maxt < T) die("moe_sum_rmsnorm_dyn: the kernel cannot launch %d threads (limit %d) for width %d", T, kf.maxt, n);
    void* args[] = {&yg, &yc, &dyn_moe_dev, &k, &gain, &z_out, &y, &n, &eps};
    launch(kf.f, 1, 1, 1, (u32)T, 1, 1, 0, args);
}

void moe_sum_rmsnorm_batch(dptr yg, dptr yc, const u32* gpu_masks, const f32* w_all, int B, int k, dptr gain, dptr z_out, dptr y, int n, f32 eps) {
    if (B < 1 || B > kMaxB) die("moe_sum_rmsnorm_batch: B = %d outside 1..%d", B, kMaxB);
    if (n < 1 || n > kMaxWidth) die("moe_sum_rmsnorm_batch: n = %d outside 1..%d", n, kMaxWidth);
    if (k < 0 || k > 32) die("moe_sum_rmsnorm_batch: k = %d outside 0..32", k);
    if (!gpu_masks || (k > 0 && !w_all) || !y) die("moe_sum_rmsnorm_batch: null pointer");
    const u32 used = k == 32 ? 0xFFFFFFFFu : ((1u << k) - 1u);
    for (int b = 0; b < B; b++) {
        if ((gpu_masks[b] & used) && !yg) die("moe_sum_rmsnorm_batch: GPU rows requested without yg");
        if ((~gpu_masks[b] & used) && !yc) die("moe_sum_rmsnorm_batch: CPU rows requested without yc");
    }
    const int T = nominal_threads(n);
    const int per = (n + T - 1) / T;
    const KeyFn* kfp = find_fn(g_moes_batch, per, 0, 0, 0);
    if (!kfp) kfp = &get_fn(g_moes_batch, MOES_SRC, "moes_batch", per, 0, 0, 0, {strf("PER=%d", per)}, strf("small_moes_b_p%d", per));
    const KeyFn& kf = *kfp;
    if (kf.maxt < T) die("moe_sum_rmsnorm_batch: the kernel cannot launch %d threads (limit %d) for width %d", T, kf.maxt, n);
    struct BatchMoe { u32 mask[4]; f32 w[4][32]; } bm;
    memset(&bm, 0, sizeof bm);
    for (int b = 0; b < B; b++) {
        bm.mask[b] = gpu_masks[b];
        for (int i = 0; i < k; i++) bm.w[b][i] = w_all[(size_t)b * (size_t)k + i];
    }
    void* args[] = {&yg, &yc, &bm, &k, &gain, &z_out, &y, &n, &eps};
    launch(kf.f, (u32)B, 1, 1, (u32)T, 1, 1, 0, args);
}

void moe_sum_rmsnorm_batch_dyn(dptr yg, dptr yc, dptr dyn_ptr, int B, int k, dptr gain, dptr z_out, dptr y, int n, f32 eps) {
    if (B < 1 || B > kMaxB) die("moe_sum_rmsnorm_batch_dyn: B = %d outside 1..%d", B, kMaxB);
    if (n < 1 || n > kMaxWidth) die("moe_sum_rmsnorm_batch_dyn: n = %d outside 1..%d", n, kMaxWidth);
    if (k < 0 || k > 32) die("moe_sum_rmsnorm_batch_dyn: k = %d outside 0..32", k);
    if (!dyn_ptr || !y) die("moe_sum_rmsnorm_batch_dyn: null pointer");
    const int T = nominal_threads(n);
    const int per = (n + T - 1) / T;
    const KeyFn* kfp = find_fn(g_moes_batch_dyn, per, 0, 0, 0);
    if (!kfp) kfp = &get_fn(g_moes_batch_dyn, MOES_SRC, "moes_batch_dyn", per, 0, 0, 0, {strf("PER=%d", per)}, strf("small_moes_bd_p%d", per));
    const KeyFn& kf = *kfp;
    if (kf.maxt < T) die("moe_sum_rmsnorm_batch_dyn: the kernel cannot launch %d threads (limit %d) for width %d", T, kf.maxt, n);
    void* args[] = {&yg, &yc, &dyn_ptr, &k, &gain, &z_out, &y, &n, &eps};
    launch(kf.f, (u32)B, 1, 1, (u32)T, 1, 1, 0, args);
}

void streams_init_read(dptr S, dptr e, int B, int H, const Read* reads, int n_reads, f32 eps) {
    resn_impl("streams_init_read", true, S, e, B, H, 0, 0, nullptr, nullptr, reads, n_reads, eps);
}

void residual_n(dptr S, int B, int H, dptr u, dptr u2, const f32* w, const f32* rho, const Read* reads, int n_reads, f32 eps) {
    resn_impl("residual_n", false, S, 0, B, H, u, u2, w, rho, reads, n_reads, eps);
}

static void host_init() {
    if (g_tohost) return;
    Module* m = compile("small_host", HOST_SRC);
    g_tohost = function(m, "tohost");
    g_tohost4 = function(m, "tohost4");
    g_tohost_dyn = function(m, "tohost_dyn");
    g_tohost4_dyn = function(m, "tohost4_dyn");
    g_sighost = function(m, "sighost");
}

void to_host(dptr src, dptr dst_dev, int n, dptr flag_dev, u32 seq) {
    if (n < 1 || n > kMaxToHost) die("to_host: n = %d outside 1..%d", n, kMaxToHost);
    if (!src || !dst_dev || !flag_dev) die("to_host: null pointer");
    host_init();
    const bool aligned = ((src | dst_dev) & 15) == 0 && n >= 4;
    launch1(aligned ? g_tohost4 : g_tohost, 1, 1024, src, dst_dev, flag_dev, n, seq);
}

void to_host_dyn(dptr src, dptr dst_dev, int n, dptr flag_dev, dptr seq_dev) {
    if (n < 1 || n > kMaxToHost) die("to_host_dyn: n = %d outside 1..%d", n, kMaxToHost);
    if (!src || !dst_dev || !flag_dev || !seq_dev) die("to_host_dyn: null pointer");
    host_init();
    const bool aligned = ((src | dst_dev) & 15) == 0 && n >= 4;
    launch1(aligned ? g_tohost4_dyn : g_tohost_dyn, 1, 1024, src, dst_dev, flag_dev, n, seq_dev);
}

void signal_host(dptr flag_dev, u32 seq) {
    if (!flag_dev) die("signal_host: null pointer");
    host_init();
    launch1(g_sighost, 1, 1, flag_dev, seq);
}

// ---- GPU candidate selection for sampling
static const int kCandChunk = 2048;
static const int kCandMaxN = 1 << 24;
static Fn g_cmax = nullptr, g_ccomp = nullptr, g_ccomp_dyn = nullptr, g_cgather = nullptr;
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
        g_ccomp_dyn = function(m, "ccomp_dyn");
        g_cgather = function(m, "cgather");
    }
    int G = cand_blocks(n);
    dptr pmax = scratch, cnt = scratch + (dptr)G * 4, stage = scratch + (dptr)(((size_t)G * 8 + 15) & ~(size_t)15);
    launch1(g_cmax, (u32)G, 256, x, n, pmax);
    launch1(g_ccomp, (u32)G, 256, x, n, pmax, G, delta, cnt, stage, out);
    launch1(g_cgather, (u32)G, 256, cnt, G, stage, out, cap);
}

void logits_cand_dyn(dptr x, int n, dptr delta_dev, dptr scratch, dptr out, int cap) {
    if (n < 1 || n > kCandMaxN) die("logits_cand_dyn: n = %d outside 1..%d", n, kCandMaxN);
    if (!x || !delta_dev || !scratch || !out) die("logits_cand_dyn: null pointer");
    if (cap < 0) die("logits_cand_dyn: cap = %d", cap);
    if (!g_cmax) {
        Module* m = compile("small_cand", CAND_SRC);
        g_cmax = function(m, "cmax");
        g_ccomp = function(m, "ccomp");
        g_ccomp_dyn = function(m, "ccomp_dyn");
        g_cgather = function(m, "cgather");
    }
    int G = cand_blocks(n);
    dptr pmax = scratch, cnt = scratch + (dptr)G * 4, stage = scratch + (dptr)(((size_t)G * 8 + 15) & ~(size_t)15);
    launch1(g_cmax, (u32)G, 256, x, n, pmax);
    launch1(g_ccomp_dyn, (u32)G, 256, x, n, pmax, G, delta_dev, cnt, stage, out);
    launch1(g_cgather, (u32)G, 256, cnt, G, stage, out, cap);
}

} // namespace nc::gpu
