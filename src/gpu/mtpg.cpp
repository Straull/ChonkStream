// mtpg.cpp - see mtpg.h
#include "mtpg.h"

namespace nc::gpu {
namespace {
const char* MG_SRC = R"KS(
typedef unsigned int u32;
typedef unsigned long long u64;
// sum over the block, in every thread
__device__ __forceinline__ float bsum(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    v = (int)threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (threadIdx.x == 0) red[0] = v;
    __syncthreads();
    return red[0];
}
#define NV ((H + BT - 1) / BT)       /* values of a row per thread */
#define EACH for (int i = 0, c = threadIdx.x; i < NV; i++, c += BT) if (c < H)
__device__ __forceinline__ float inv_rms(const float* v, float* red) {
    float q = 0.f;
    EACH q += v[i] * v[i];
    return 1.f / sqrtf(bsum(q, red) / (float)H + EPS);
}

// block 2 b + s: s = 0 the embedding of row b, 1 its hidden state
__device__ __forceinline__ void norm_to(const float* x, const float* g, float* y, float* red) {
    float v[NV];
    EACH v[i] = x[c];
    const float r = inv_rms(v, red);
    EACH y[c] = v[i] * r * g[c];
}
extern "C" __global__ void mg_in(const float* e, const float* h, const float* ge, const float* gh, float* zn) {
    __shared__ float red[32];
    const int b = blockIdx.x >> 1, s = blockIdx.x & 1;
    norm_to((s ? h : e) + (size_t)b * H, s ? gh : ge, zn + (size_t)(2 * b + s) * H, red);
}
extern "C" __global__ void mg_split(const float* x, const float* ga, const float* gs, float* a, float* sn) {
    __shared__ float red[32];
    const int b = blockIdx.x;
    const bool two = sn && b + 1 == gridDim.x;
    float v[NV];
    EACH v[i] = x[(size_t)b * H + c];
    const float r = inv_rms(v, red);
    EACH { a[(size_t)b * H + c] = v[i] * r * ga[c]; if (two) sn[c] = v[i] * r * gs[c]; }
}
extern "C" __global__ void mg_addn(const float* x, const float* a, const float* g, float* rr, float* f) {
    __shared__ float red[32];
    float v[NV];
    EACH rr[c] = v[i] = x[c] + a[c];
    const float r = inv_rms(v, red);
    EACH f[c] = v[i] * r * g[c];
}
extern "C" __global__ void mg_out(const float* routed, const float* shared, const float* rr, const float* g, float* m) {
    __shared__ float red[32];
    float v[NV];
    EACH v[i] = (routed[c] + shared[c]) + rr[c];
    const float r = inv_rms(v, red);
    EACH m[c] = v[i] * r * g[c];
}
// The embedding of a token that is not known yet when the draft is queued: thread 0 polls the host-mapped doorbell until it holds
// `want` or limit_ns have passed (the loop of small.cpp's moeg), publishes the outcome (res = 2 want, + 1: given up); then the
// embedding is read with system-scope loads, ordered after the acquire by the barrier.
__device__ __forceinline__ u64 gtime() { u64 t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
extern "C" __global__ void mg_gate(const float* src, float* dst, const u32* bell, u32 want, u64 limit_ns, int sleep_ns, u32* res) {
    __shared__ u32 ok;
    if (threadIdx.x == 0) {
        const u64 t0 = gtime();
        u32 r = 0;
        for (;;) {
            u32 v;
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(bell) : "memory");
            if (v == want) { r = 1; break; }
            if (gtime() - t0 >= limit_ns) break;
            if (sleep_ns > 0) __nanosleep((u32)sleep_ns);
        }
        asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(res), "r"(2u * want + (r ? 0u : 1u)) : "memory");
        ok = r;
    }
    __syncthreads();
    if (!ok) return;                 // dst keeps an older embedding: the host drops the draft
    EACH { float v; asm volatile("ld.relaxed.sys.global.f32 %0, [%1];" : "=f"(v) : "l"(src + c) : "memory"); dst[c] = v; }
}
// one block of round32(E) threads: every thread counts the experts before its own
struct List { u64 rec[MAXP]; float w[MAXP]; int start[MAXB + 1]; int total; };
extern "C" __global__ void mg_route(const float* lg, const float* rbias, const u64* rec, List* out) {
    __shared__ float key[E];
    __shared__ float ks[K];
    __shared__ int ki[K];
    const int t = threadIdx.x;
    float sg = 0.f, k = 0.f;
    if (t < E) {
        sg = 1.f / (1.f + expf(-lg[t]));
        k = (SCORE ? sg : lg[t]) + (rbias ? rbias[t] : 0.f);
        if (k != k) k = __int_as_float(0x7f800000);
        key[t] = k;
    }
    __syncthreads();
    if (t < E) {
        int rank = 0;
        for (int j = 0; j < E; j++) rank += (key[j] > k || (key[j] == k && j < t)) ? 1 : 0;
        if (rank < K) { ks[rank] = sg; ki[rank] = t; }
    }
    __syncthreads();
    if (t == 0) {
        float sum = 0.f;
        for (int i = 0; i < K; i++) sum += ks[i];
        int n = 0;
        for (int i = 0; i < K; i++) {
            const u64 p = rec[ki[i]];
            if (!p) continue;
            out->rec[n] = p;
            out->w[n++] = ks[i] / sum * RSCALE;
        }
        for (int i = n; i < MAXP; i++) { out->rec[i] = 0; out->w[i] = 0.f; }
        out->start[0] = 0;
        for (int i = 1; i <= MAXB; i++) out->start[i] = n;
        out->total = n;
    }
}
)KS";
u32 threads(int n) { return (u32)std::min(1024, (n + 31) / 32 * 32); }
} // namespace

MtpKernels mtp_kernels(int H, int E, int K, int L, int maxp, int max_b, bool score_space, f32 routed_scale, f32 eps) {
    if (H < 1 || E < K || E > 1024 || K < 1 || maxp < K) die("mtp_kernels: dim %d, %d experts, %d routed, lists of %d", H, E, K, maxp);
    MtpKernels k;
    k.H = H; k.E = E; k.K = K; k.L = L; k.maxp = maxp; k.max_b = max_b; k.eps = eps;
    Module* m = compile("mtpg", MG_SRC, {strf("H=%d", H), strf("E=%d", E), strf("K=%d", K), strf("BT=%u", threads(H)), strf("MAXP=%d", maxp), strf("MAXB=%d", max_b),
                                         strf("SCORE=%d", score_space ? 1 : 0), strf("RSCALE=%.9ef", (double)routed_scale), strf("EPS=%.9ef", (double)eps)});
    k.in = function(m, "mg_in");
    k.split = function(m, "mg_split");
    k.route = function(m, "mg_route");
    k.addn = function(m, "mg_addn");
    k.out = function(m, "mg_out");
    k.gate = function(m, "mg_gate");
    return k;
}
void mtp_in(const MtpKernels& k, dptr e, dptr h, dptr ge, dptr gh, dptr zn, int B) { launch1(k.in, (u32)(2 * B), threads(k.H), e, h, ge, gh, zn); }
void mtp_in2(const MtpKernels& k, dptr e0, dptr h0, dptr e1, dptr h1, dptr ge, dptr gh, dptr zn) {
    dptr zn1 = zn + (dptr)2 * (dptr)k.H * 4;
    launch1(k.in, 2, threads(k.H), e0, h0, ge, gh, zn);
    launch1(k.in, 2, threads(k.H), e1, h1, ge, gh, zn1);
}
void mtp_split(const MtpKernels& k, dptr x, dptr ga, dptr gs, dptr a, dptr s, int B) { launch1(k.split, (u32)B, threads(k.H), x, ga, gs, a, s); }
void mtp_route(const MtpKernels& k, dptr logits, dptr rbias, dptr rec, dptr list) { launch1(k.route, 1, threads(k.E), logits, rbias, rec, list); }
void mtp_add_norm(const MtpKernels& k, dptr x, dptr a, dptr g, dptr r, dptr f) { launch1(k.addn, 1, threads(k.H), x, a, g, r, f); }
void mtp_out(const MtpKernels& k, dptr routed, dptr shared, dptr r, dptr g, dptr m) { launch1(k.out, 1, threads(k.H), routed, shared, r, g, m); }

void mtp_gate(const MtpKernels& k, dptr src, dptr dst, const MtpGate& g) {
    dptr bell = g.bell_d, res = g.res_d;
    u32 want = g.seq;
    unsigned long long limit_ns = (unsigned long long)g.limit_us * 1000ull;
    int sleep_ns = g.sleep_ns;
    launch1(k.gate, 1, threads(k.H), src, dst, bell, want, limit_ns, sleep_ns, res);
}

} // namespace nc::gpu
