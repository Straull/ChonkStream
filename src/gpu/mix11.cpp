// mix11.cpp — see mix11.h.
#include "mix11.h"
#include <algorithm>

namespace nc::gpu {

Mix11Tune mix11_tune;

namespace {

// ---- the decoder of one block's deltas, shared by the mat-vec and by the opening kernel (every lane of the warp takes part)
const char* DEC_SRC = R"KS(
typedef unsigned int u32;
#define ALL 0xffffffffu
struct Row { uint4 a, b; uint2 g; u32 g2, t; };
// The rows are read once per product, so their lines leave the L2 first: what was read ahead for the kernels behind the product stays.
typedef unsigned long long Policy;
__device__ __forceinline__ Policy evict_first() { Policy p; asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
__device__ __forceinline__ uint4 ld4(const void* q, Policy p) { uint4 v; asm("ld.global.L2::cache_hint.v4.b32 {%0,%1,%2,%3}, [%4], %5;" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(q), "l"(p)); return v; }
__device__ __forceinline__ uint2 ld2(const void* q, Policy p) { uint2 v; asm("ld.global.L2::cache_hint.v2.b32 {%0,%1}, [%2], %3;" : "=r"(v.x), "=r"(v.y) : "l"(q), "l"(p)); return v; }
__device__ __forceinline__ u32 ld1(const void* q, Policy p) { u32 v; asm("ld.global.L2::cache_hint.b32 %0, [%1], %2;" : "=r"(v) : "l"(q), "l"(p)); return v; }
__device__ __forceinline__ u32 nib15(u32 v) { v &= v >> 1; v &= v >> 2; return v; }    // bit 4k set iff nibble k == 15
__device__ __forceinline__ int scan(int v, int lane) {                                 // exclusive prefix sum over the warp
    int s = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int t = __shfl_up_sync(ALL, s, o); if (lane >= o) s += t; }
    return s - v;
}
__device__ __forceinline__ Row load11(const unsigned char* w, int cols, int nb, int nw, int pw, int tid, int lane, int warp, Policy p) {
    Row q;
    q.a = ld4(w + 32 * tid, p); q.b = ld4(w + 32 * tid + 16, p);
    q.g = ld2(w + cols + 8 * tid, p); q.g2 = ld1(w + cols + 8 * nb + 4 * tid, p);
    q.t = 0;
    if (lane < 4 + pw) q.t = ld1(w + cols + 12 * nb + 4 * ((4 + pw) * warp + lane), p);
    else if (lane == 31) q.t = ld1(w + cols + 12 * nb + 4 * (4 + pw) * nw, p);
    return q;
}
// the 32 deltas of the block as nibbles, and its exponent
__device__ __forceinline__ uint4 deltas(const Row& q, int lane, int warp, u32& E) {
    const u32 v[4] = {q.g.x & 0xffffffu, (q.g.x >> 24) | ((q.g.y & 0xffffu) << 8), (q.g.y >> 16) | ((q.g2 & 0xffu) << 16), q.g2 >> 8};
    u32 t[4], e[4]; int c = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {                               // eight 3-bit fields -> eight nibbles
        u32 a = (v[i] & 0xfffu) | ((v[i] & 0xfff000u) << 4); a = (a & 0x003f003fu) | ((a & 0x0fc00fc0u) << 2); a = (a & 0x07070707u) | ((a & 0x38383838u) << 1);
        t[i] = a; e[i] = a & (a >> 1) & (a >> 2) & 0x11111111u; c += __popc(e[i]);
    }
    // the block's escapes start at the number of escapes of the blocks before it: at most 16 nibbles, in 3 words of the pool
    const int st = scan(c, lane), k = 4 + (st >> 3), sh = 4 * (st & 7);
    const u32 l0 = __shfl_sync(ALL, q.t, k), l1 = __shfl_sync(ALL, q.t, k + 1), l2 = __shfl_sync(ALL, q.t, k + 2);
    u32 q0 = __funnelshift_r(l0, l1, sh), q1 = __funnelshift_r(l1, l2, sh);
    const u32 off = (__shfl_sync(ALL, q.t, lane >> 3) >> (4 * (lane & 7))) & 15u, base = (__shfl_sync(ALL, q.t, 31) >> (8 * warp)) & 255u;
    E = base - off;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        while (e[i]) { const u32 b = __ffs(e[i]) - 1; t[i] ^= (7u ^ (q0 & 15u)) << b; q0 = __funnelshift_r(q0, q1, 4); q1 >>= 4; e[i] &= e[i] - 1; }
    return make_uint4(t[0], t[1], t[2], t[3]);
}
)KS";

// ---- the mat-vec: the chains, the warp tree, the order of the warp sums and the exceptions of the packed kernel (linear.cpp MVP_SRC)
const char* MV11_SRC = R"KS(
template <int I> __device__ __forceinline__ u32 smb(u32 mw) { return __byte_perm(mw, 0u, 0x44u | (I << 8) | (I << 12)) & 0x807F0000u; }
template <int P> __device__ __forceinline__ u32 dsh(u32 nw) { if constexpr (P <= 5) return (nw << (23 - 4 * P)) & 0x07800000u; else return (nw >> (4 * P - 23)) & 0x07800000u; }
template <int P> __device__ __forceinline__ bool isx(u32 nw) { return ((nw >> (4 * P)) & 15u) == 15u; }
#define F1(f, c, q) for (int bb = 0; bb < NBATCH; ++bb) p[bb][q] = fmaf(f, xr[bb][c], p[bb][q]);
#define DF(mw, nw, c) __uint_as_float(smb<(c) & 3>(mw) + Eb - dsh<(c) & 7>(nw))
#define DS(mw, nw, c) __uint_as_float(isx<(c) & 7>(nw) ? 0u : smb<(c) & 3>(mw) + Eb - dsh<(c) & 7>(nw))
#define W4(D, mw, nw, c) { const float f0 = D(mw, nw, (c)), f1 = D(mw, nw, (c) + 1), f2 = D(mw, nw, (c) + 2), f3 = D(mw, nw, (c) + 3); F1(f0, (c), 0) F1(f1, (c) + 1, 1) F1(f2, (c) + 2, 2) F1(f3, (c) + 3, 3) }
#define BLKP(D, a, b, n) { W4(D, a.x, n.x, 0) W4(D, a.y, n.x, 4) W4(D, a.z, n.y, 8) W4(D, a.w, n.y, 12) W4(D, b.x, n.z, 16) W4(D, b.y, n.z, 20) W4(D, b.z, n.w, 24) W4(D, b.w, n.w, 28) }
extern "C" __global__ void mv11(const unsigned char* __restrict__ W, const u32* __restrict__ XP, const u32* __restrict__ XE,
                                const float* __restrict__ x, float* __restrict__ y, int rows, int nb, int rb, int pw) {
    __shared__ float red[NBATCH * RR][4];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5, cols = nb * 32;
    float xr[NBATCH][32];
#pragma unroll
    for (int bb = 0; bb < NBATCH; ++bb) {
        const float4* xp = (const float4*)(x + bb * cols + 32 * tid);
#pragma unroll
        for (int i = 0; i < 8; ++i) { const float4 v = xp[i]; xr[bb][4 * i] = v.x; xr[bb][4 * i + 1] = v.y; xr[bb][4 * i + 2] = v.z; xr[bb][4 * i + 3] = v.w; }
    }
    const int r0 = blockIdx.x * RR, rn = min(RR, rows - r0);
    u32 e0 = 0, e1 = 0;
    if (XP && tid < rn) { e0 = XP[r0 + tid]; e1 = XP[r0 + tid + 1]; }
    const unsigned char* w0 = W + (size_t)r0 * rb;
    const Policy pol = evict_first();
    Row cur = load11(w0, cols, nb, nw, pw, tid, lane, warp, pol);
    for (int rl = 0; rl < rn; ++rl) {
        u32 Eb;
        const uint4 n = deltas(cur, lane, warp, Eb);
        Eb <<= 23;
        float p[NBATCH][4];
#pragma unroll
        for (int bb = 0; bb < NBATCH; ++bb) p[bb][0] = p[bb][1] = p[bb][2] = p[bb][3] = 0.f;
        const u32 hx = (nib15(n.x) | nib15(n.y) | nib15(n.z) | nib15(n.w)) & 0x11111111u;
        if (hx) BLKP(DS, cur.a, cur.b, n) else BLKP(DF, cur.a, cur.b, n)
#pragma unroll
        for (int bb = 0; bb < NBATCH; ++bb) {
            float t = (p[bb][0] + p[bb][1]) + (p[bb][2] + p[bb][3]);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(ALL, t, o);
            if (lane == 0) red[bb * RR + rl][warp] = t;
        }
        if (rl + 1 < rn) cur = load11(w0 + (size_t)(rl + 1) * rb, cols, nb, nw, pw, tid, lane, warp, pol);
    }
    __syncthreads();
    if (tid < rn) {
        float t[NBATCH];
        for (int bb = 0; bb < NBATCH; ++bb) { t[bb] = 0.f; for (int k = 0; k < nw; ++k) t[bb] += red[bb * RR + tid][k]; }
        for (u32 e = e0; e < e1; ++e) { const u32 en = XE[e]; for (int bb = 0; bb < NBATCH; ++bb) t[bb] = fmaf(__uint_as_float(en << 16), x[bb * cols + (en >> 16)], t[bb]); }
        for (int bb = 0; bb < NBATCH; ++bb) y[bb * rows + r0 + tid] = t[bb];
    }
}
)KS";

// ---- packing, opening, comparing (not on the token path). One thread per 32-column block, RP rows per thread block.
const char* PACK_SRC = R"KS(
#define RP 8
struct Row12 { uint4 a, b, n; u32 e; };
__device__ __forceinline__ Row12 load12(const unsigned char* w, int cols, int tid) {
    Row12 q; q.a = *(const uint4*)(w + 32 * tid); q.b = *(const uint4*)(w + 32 * tid + 16); q.n = *(const uint4*)(w + cols + 16 * tid); q.e = w[cols + cols / 2 + tid];
    return q;
}
__device__ __forceinline__ u32 warpmax(u32 v) { for (int o = 16; o > 0; o >>= 1) v = max(v, __shfl_xor_sync(ALL, v, o)); return v; }
__device__ __forceinline__ u32 escapes(const u32* n, u32* e) {               // e: bit 4k set iff nibble k >= 7
    u32 c = 0;
    for (int i = 0; i < 4; ++i) { const u32 v = n[i]; e[i] = ((v >> 3) | ((v >> 2) & (v >> 1) & v)) & 0x11111111u; c += __popc(e[i]); }
    return c;
}
// out[0]: most escapes in a group, out[1]: in a block, out[2]: largest exponent offset
extern "C" __global__ void m11_stat(const unsigned char* __restrict__ W, int rows, int nb, int rb, u32* __restrict__ out) {
    const int tid = threadIdx.x, lane = tid & 31, cols = nb * 32;
    u32 mp = 0, mb = 0, mo = 0;
    for (int r = blockIdx.x * RP; r < min((int)(blockIdx.x + 1) * RP, rows); ++r) {
        const Row12 q = load12(W + (size_t)r * rb, cols, tid);
        const u32 n[4] = {q.n.x, q.n.y, q.n.z, q.n.w}; u32 e[4];
        const u32 c = escapes(n, e), base = warpmax(q.e);
        mb = max(mb, c); mp = max(mp, (u32)(__shfl_sync(ALL, scan((int)c, lane) + (int)c, 31)));
        mo = max(mo, base - q.e);
    }
    mp = warpmax(mp); mb = warpmax(mb); mo = warpmax(mo);
    if (lane == 0) { atomicMax(&out[0], mp); atomicMax(&out[1], mb); atomicMax(&out[2], mo); }
}
// D is zeroed by the caller
extern "C" __global__ void m11_pack(const unsigned char* __restrict__ W, unsigned char* __restrict__ D, int rows, int nb, int rb12, int rb11, int pw) {
    __shared__ u32 pool[4][36];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5, cols = nb * 32;
    for (int r = blockIdx.x * RP; r < min((int)(blockIdx.x + 1) * RP, rows); ++r) {
        const Row12 q = load12(W + (size_t)r * rb12, cols, tid);
        unsigned char* d = D + (size_t)r * rb11;
        const u32 n[4] = {q.n.x, q.n.y, q.n.z, q.n.w}; u32 e[4], v[4];
        const int c = (int)escapes(n, e);
        int st = scan(c, lane);
        pool[warp][lane] = 0; if (lane < 4) pool[warp][32 + lane] = 0;
        __syncwarp();
        for (int i = 0; i < 4; ++i) {
            v[i] = 0;
            for (int k = 0; k < 8; ++k) {
                const u32 x = (n[i] >> (4 * k)) & 15u;
                v[i] |= min(x, 7u) << (3 * k);
                if (x >= 7u) { atomicOr(&pool[warp][min(st >> 3, 35)], x << (4 * (st & 7))); ++st; }
            }
        }
        __syncwarp();
        *(uint4*)(d + 32 * tid) = q.a; *(uint4*)(d + 32 * tid + 16) = q.b;
        *(uint2*)(d + cols + 8 * tid) = make_uint2(v[0] | (v[1] << 24), (v[1] >> 8) | (v[2] << 16));
        *(u32*)(d + cols + 8 * nb + 4 * tid) = (v[2] >> 16) | (v[3] << 8);
        const u32 base = warpmax(q.e), off = base - q.e;
        u32 ow = (off & 15u) << (4 * (lane & 7));                         // the 8 offsets of lanes 8 j .. 8 j + 7, gathered in lane 8 j
        for (int o = 1; o < 8; o <<= 1) ow |= __shfl_xor_sync(ALL, ow, o);
        u32* t = (u32*)(d + cols + 12 * nb) + (4 + pw) * warp;
        if ((lane & 7) == 0) t[lane >> 3] = ow;
        if (lane < pw) t[4 + lane] = pool[warp][lane];
        if (lane == 0) d[cols + 12 * nb + 4 * (4 + pw) * nw + warp] = (unsigned char)base;
        __syncwarp();
    }
}
// 11-bit rows -> 12-bit rows, the padding too
extern "C" __global__ void m11_open(const unsigned char* __restrict__ W, unsigned char* __restrict__ D, int rows, int nb, int rb12, int rb11, int pw) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5, cols = nb * 32, used = cols + cols / 2 + nb;
    for (int r = blockIdx.x * RP; r < min((int)(blockIdx.x + 1) * RP, rows); ++r) {
        const Row q = load11(W + (size_t)r * rb11, cols, nb, nw, pw, tid, lane, warp, evict_first());
        u32 E; const uint4 n = deltas(q, lane, warp, E);
        unsigned char* d = D + (size_t)r * rb12;
        *(uint4*)(d + 32 * tid) = q.a; *(uint4*)(d + 32 * tid + 16) = q.b; *(uint4*)(d + cols + 16 * tid) = n;
        d[cols + cols / 2 + tid] = (unsigned char)E;
        if (used + tid < rb12) d[used + tid] = 0;
    }
}
extern "C" __global__ void m11_cmp(const u32* __restrict__ A, const u32* __restrict__ B, unsigned long long words, u32* __restrict__ out) {
    u32 bad = 0;
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < words; i += (unsigned long long)gridDim.x * blockDim.x) bad += A[i] != B[i];
    if (bad) atomicAdd(out, bad);
}
)KS";

struct KMv { Fn f = nullptr; int regs = 0, maxt = 0; };
std::vector<std::pair<int, KMv>> g_kmv;        // key: B + 8 * rows
Fn g_stat, g_pack, g_open, g_cmp;
dptr g_out;                                    // u32[4] of the statistics and the comparison
Mix11Stats g_st;

int rows_of(int B) { return std::max(1, std::min(64, mix11_tune.rows[B])); }
KMv& kmv(int B) {
    const int rr = rows_of(B), key = B + 8 * rr;
    for (auto& k : g_kmv) if (k.first == key) return k.second;
    Module* m = compile(strf("mv11_b%d_r%d", B, rr).c_str(), (std::string(DEC_SRC) + MV11_SRC).c_str(),
                        {strf("NBATCH=%d", B), strf("RR=%d", rr)});
    KMv k;
    k.f = function(m, "mv11");
    k.maxt = kernel_attr(k.f, 0);
    k.regs = kernel_attr(k.f, 4);
    g_kmv.push_back({key, k});
    return g_kmv.back().second;
}
void init_pack() {
    if (g_open) return;
    Module* m = compile("mix11_pack", (std::string(DEC_SRC) + PACK_SRC).c_str());
    g_stat = function(m, "m11_stat"); g_pack = function(m, "m11_pack"); g_cmp = function(m, "m11_cmp"); g_open = function(m, "m11_open");
    g_out = alloc(64);
}
size_t row_bytes11(int cols, int pw) {
    const int nb = cols / 32, nw = nb / 32;
    return ((size_t)(cols + 12 * nb + 4 * ((4 + pw) * nw + 1)) + 15) & ~(size_t)15;
}
void queue_rows(Fn f, dptr src, dptr dst, const PackInfo& i, int rb12, int rb11, int pw) {
    int rows = i.rows, nb = i.cols / 32;
    void* a[] = {&src, &dst, &rows, &nb, &rb12, &rb11, &pw};
    launch(f, (u32)((rows + 7) / 8), 1, 1, (u32)nb, 1, 1, 0, a);
}

} // namespace

Mix11Stats mix11_stats() { return g_st; }
bool mat_is_mix11(const Mat& m) { const PackInfo* i = pack_find(m, "mat_is_mix11"); return i && i->pw > 0; }
Mix11Kernel mix11_kernel(int B) { const KMv& k = kmv(B); return {k.regs, k.maxt}; }

bool mix11_close(Mat& m, std::string* why) {
    Timer t;
    const PackInfo* f = pack_find(m, "mix11_close");
    auto keep = [&](const std::string& s) { if (why) *why = s; g_st.kept++; g_st.sec += t.sec(); return false; };
    if (!f) return keep("not packed to 12 bits");
    PackInfo i = *f;
    if (i.pw) return true;
    if (m.rows != i.rows) die("mix11_close: called on a view of a packed matrix");
    if (i.cols % 1024 || i.cols > 4096) return keep(strf("%d columns (1024, 2048, 3072 or 4096)", i.cols));
    init_pack();
    int rows = i.rows, nb = i.cols / 32, rb12 = (int)i.rb;
    dptr w = i.w;
    fill8(g_out, 0, 16);
    void* a[] = {&w, &rows, &nb, &rb12, &g_out};
    launch(g_stat, (u32)((rows + 7) / 8), 1, 1, (u32)nb, 1, 1, 0, a);
    u32 s[4];
    download(s, g_out, 16);
    const int pw = std::max(1, (int)(s[0] + 7) / 8), rb11 = (int)row_bytes11(i.cols, pw);
    g_st.max_pool = std::max(g_st.max_pool, (int)s[0]); g_st.max_block = std::max(g_st.max_block, (int)s[1]); g_st.max_off = std::max(g_st.max_off, (int)s[2]);
    if (s[1] > 16 || s[2] > 15 || pw > 24 || rb11 >= rb12)
        return keep(strf("%u escapes in a block (16), exponent offset %u (15), pool of %u entries", s[1], s[2], s[0]));
    const size_t b12 = (size_t)rows * rb12, b11 = (size_t)rows * rb11;
    dptr d = alloc(b11 + 64), chk = alloc(b12 + 64);
    fill8(d, 0, b11 + 64);
    queue_rows(g_pack, w, d, i, rb12, rb11, pw);
    if (mix11_tune.fault) {                                             // TEST ONLY: one bit of the last row
        const size_t c = (size_t)i.cols, g3 = c + 12 * (size_t)nb;
        const size_t at[] = {0, c + 5, c + 8 * (size_t)nb + 1, g3 + 16, g3 + 1, g3 + 4 * (size_t)(4 + pw) * (nb / 32)};
        if (mix11_tune.fault < 1 || mix11_tune.fault > 5) die("mix11_tune.fault = %d", mix11_tune.fault);
        const dptr p = d + (size_t)(rows - 1) * rb11 + at[mix11_tune.fault];
        u8 b; download(&b, p, 1); b ^= 1; upload(p, &b, 1);
    }
    queue_rows(g_open, d, chk, i, rb12, rb11, pw);
    unsigned long long words = b12 / 4;
    dptr bad_d = g_out + 12;
    void* c[] = {&w, &chk, &words, &bad_d};
    launch(g_cmp, 1024, 1, 1, 256, 1, 1, 0, c);
    u32 bad = 1;
    download(&bad, bad_d, 4);
    release(chk);
    if (bad) {
        release(d);
        fprintf(stderr, "mix11: a %d x %d matrix does not open to its 12-bit form (%u words differ): it stays at 12 bits\n", rows, i.cols, bad);
        return keep("the check failed");
    }
    pack_drop(w);
    release(w);
    m.w = d;
    i.w = d; i.rb = (size_t)rb11; i.pw = pw; i.wbytes = b11 + 64;
    pack_set(i);
    g_st.mats++; g_st.bytes12 += (long long)b12; g_st.bytes11 += (long long)b11; g_st.sec += t.sec();
    return true;
}

size_t mix11_open_bytes(const Mat& m) {
    const PackInfo* i = pack_find(m, "mix11_open_bytes");
    return i && i->pw ? (size_t)i->rows * p12_row_bytes(i->cols) + 64 : 0;
}
Mat mix11_open(const Mat& m, dptr dst) {
    const PackInfo* f = pack_find(m, "mix11_open");
    if (!f || !f->pw || m.rows != f->rows) die("mix11_open: needs a whole matrix in the 11-bit form");
    if (!dst || (dst & 15)) die("mix11_open: destination 0x%llx is null or not 16-byte aligned", dst);
    init_pack();
    PackInfo i = *f;
    const int rb12 = (int)p12_row_bytes(i.cols);
    queue_rows(g_open, i.w, dst, i, rb12, (int)i.rb, i.pw);
    i.w = dst; i.rb = (size_t)rb12; i.pw = 0; i.wbytes = (size_t)i.rows * rb12 + 64;
    pack_set(i);
    return Mat{m.kind, m.rows, m.cols, dst, m.s};
}
void mix11_forget(dptr dst) { if (dst) pack_drop(dst); }
void mix11_reopen(Mat& m) {
    const size_t b = mix11_open_bytes(m);
    if (!b) return;
    const dptr d = alloc(b), old = m.w;
    const Mat o = mix11_open(m, d);
    sync();
    pack_drop(old);
    release(old);
    m = o;
}

void mix11_mv(const PackInfo& i, int rows, dptr x, dptr y, int B) {
    const KMv& k = kmv(B);
    const int rr = rows_of(B);
    int nb = i.cols / 32, rb = (int)i.rb, pw = i.pw;
    if (nb > k.maxt) die("mix11: %d threads per block, the kernel allows %d", nb, k.maxt);
    dptr w = i.w, xp = i.n_exc ? i.tab : 0, xe = i.ent;
    void* a[] = {&w, &xp, &xe, &x, &y, &rows, &nb, &rb, &pw};
    kprobe_bytes((u64)rows * (u64)rb);
    launch(k.f, (u32)((rows + rr - 1) / rr), 1, 1, (u32)nb, 1, 1, 0, a);
}

} // namespace nc::gpu
