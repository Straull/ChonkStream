// pexp.cpp — grouped routed-expert products for the ingestion engine. See pexp.h for the contract.
//
// Per wave (a set of (expert, token-list) pieces whose pairs fit in the max_pairs output slots Y):
//   1. host: rows are laid out piece by piece (row = one (expert, token) pair = one output slot of Y); the rows are
//      processed in chunks of `rows` consecutive rows (H rows in flight); each piece's part inside a chunk is cut into
//      64/32/16-row tiles; the reduction lists (per touched token: its rows in rank order) are built; everything goes
//      into one pinned metadata buffer, copied asynchronously to the device (ring of 4 buffers guarded by events).
//   2. per chunk, phase 1, one launch per tile height: H[row] = act(R[tok(row)] . W1^T)   grid = (hidden / 128, tiles)
//      then phase 2, same kernels:                    Y[row] = H[row] . W2^T             grid = (latent / 128, tiles)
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
constexpr int BMS[3] = {64, 32, 16};
constexpr long long PEXP_LAUNCH_FMA = 1LL << 35;   // max multiply-adds of one GEMM launch (34 G: ~5 ms at 14 TFLOP/s)
constexpr int PEXP_DEFAULT_ROWS = 8192;              // default H rows in flight
constexpr long long PEXP_COMB_BYTES = 1LL << 30;     // max bytes of output slots read by one reduction launch
size_t pexp_meta_bytes(int max_pairs) { return ((size_t)max_pairs * 36 + 64 + 255) & ~(size_t)255; }
}

size_t pexp_device_bytes_for(int latent, int hidden, int n_slots, int max_pairs, const PexpTune* tune) {
    const PexpTune t = tune ? *tune : PexpTune();
    int rows = t.rows_inflight > 0 ? t.rows_inflight : PEXP_DEFAULT_ROWS;
    rows = std::min({rows, pexp_rows_cap(latent, hidden), max_pairs});
    const size_t stride = (pexp_record_bytes(latent, hidden) + 255) & ~(size_t)255;
    return (size_t)n_slots * stride + (size_t)rows * hidden * 4 + (size_t)max_pairs * latent * 4 + RING * pexp_meta_bytes(max_pairs) +
           (t.mode == 1 ? (size_t)t.dec_max * 2 * latent * hidden * 4 : 0);
}

struct PexpBank {
    int latent = 0, hidden = 0, n_slots = 0, max_pairs = 0, rows = 0;   // rows = H rows in flight (one chunk)
    long long launch_fma = 0;                                            // max padded multiply-adds of one GEMM launch
    size_t rec_bytes = 0, stride = 0;
    dptr slots = 0;
    std::vector<u8> filled;
    std::vector<Event> staged_ev, used_ev;
    Stream copy = nullptr;
    dptr H = 0, Y = 0, dec = 0;
    size_t meta_bytes = 0;
    void* hmeta[RING] = {};
    dptr dmeta[RING] = {};
    Event meta_ev[RING] = {};
    Event chunk_ev[CHUNK_RING] = {};   // throttle: at most CHUNK_RING chunks queued ahead of the GPU
    long long chunk_seq = 0;
    int ring = 0;
    Fn p1[3] = {}, p2[3] = {}, comb = nullptr, decf = nullptr;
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
    b->launch_fma = b->tune.launch_fma > 0 ? b->tune.launch_fma : PEXP_LAUNCH_FMA;
    b->rows = b->tune.rows_inflight > 0 ? b->tune.rows_inflight : PEXP_DEFAULT_ROWS;
    b->rows = std::min({b->rows, pexp_rows_cap(latent, hidden), max_pairs});
    b->rec_bytes = pexp_record_bytes(latent, hidden);
    b->stride = (b->rec_bytes + 255) & ~(size_t)255;
    if (n_slots > 0) b->slots = alloc((size_t)n_slots * b->stride);
    b->filled.assign(n_slots, 0);
    b->slot_mark.assign(n_slots, -1);
    b->staged_ev.resize(n_slots);
    b->used_ev.resize(n_slots);
    for (int i = 0; i < n_slots; i++) { b->staged_ev[i] = event_create(); b->used_ev[i] = event_create(); }
    b->copy = stream_create(true);
    b->H = alloc((size_t)b->rows * hidden * 4);
    b->Y = alloc((size_t)max_pairs * latent * 4);
    if (b->tune.mode == 1) b->dec = alloc((size_t)b->tune.dec_max * 2 * latent * hidden * 4);
    b->meta_bytes = pexp_meta_bytes(max_pairs);
    for (int i = 0; i < RING; i++) {
        b->hmeta[i] = alloc_pinned(b->meta_bytes);
        b->dmeta[i] = alloc(b->meta_bytes);
        b->meta_ev[i] = event_create();
    }
    for (int i = 0; i < CHUNK_RING; i++) b->chunk_ev[i] = event_create(true);
    b->dev_bytes = (size_t)n_slots * b->stride + (size_t)b->rows * hidden * 4 + (size_t)max_pairs * latent * 4 + RING * b->meta_bytes +
                   (b->tune.mode == 1 ? (size_t)b->tune.dec_max * 2 * latent * hidden * 4 : 0);

    const size_t w1s_off = (size_t)hidden * (latent / 2);
    const size_t w2_off = w1s_off + (size_t)hidden * (latent / 32);
    const size_t w2s_off = w2_off + (size_t)latent * (hidden / 2);
    NC_ASSERT(w2s_off + (size_t)latent * (hidden / 32) == b->rec_bytes);
    NC_ASSERT(w2_off % 16 == 0);
    std::vector<std::string> defs = {strf("LATENT=%d", latent), strf("HIDDEN=%d", hidden), strf("W1S_OFF=%zuull", w1s_off),
                                     strf("W2_OFF=%zuull", w2_off), strf("W2S_OFF=%zuull", w2s_off),
                                     strf("DECODED=%d", b->tune.mode == 1 ? 1 : 0), strf("BUG=%d", b->tune.bug)};
    // One compiled module per (dimensions, variant), kept for the life of the process: cuda.h has no way to unload a
    // module, so compiling at every pexp_create would leak one module (and cost an NVRTC compilation) per bank, e.g.
    // per prompt when the ingestion engine sizes its bank to the prompt.
    static std::mutex mod_mu;
    static std::map<std::string, Module*> mod_cache;
    std::string key;
    for (const std::string& d : defs) { key += d; key += ';'; }
    Module* m = nullptr;
    {
        std::lock_guard<std::mutex> lk(mod_mu);
        Module*& slot = mod_cache[key];
        if (!slot) slot = compile("pexp", PEXP_KSRC, defs);
        m = slot;
    }
    for (int i = 0; i < 3; i++) {
        b->p1[i] = function(m, strf("px_p1_%d", BMS[i]).c_str());
        b->p2[i] = function(m, strf("px_p2_%d", BMS[i]).c_str());
    }
    b->comb = function(m, "px_comb");
    b->decf = function(m, "px_dec");
    return b;
}

void pexp_free(PexpBank* b) {
    if (!b) return;
    sync();
    release(b->slots); release(b->H); release(b->Y); release(b->dec);
    for (int i = 0; i < RING; i++) { free_pinned(b->hmeta[i]); release(b->dmeta[i]); event_destroy(b->meta_ev[i]); }
    for (int i = 0; i < CHUNK_RING; i++) event_destroy(b->chunk_ev[i]);
    for (int i = 0; i < b->n_slots; i++) { event_destroy(b->staged_ev[i]); event_destroy(b->used_ev[i]); }
    stream_destroy(b->copy);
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
    b->filled[slot] = 1;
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
    b->filled[slot] = 1;
}
bool pexp_stage_done(PexpBank* b, int slot) { pexp_slot_ptr(b, slot); return event_done(b->staged_ev[slot]); }
void pexp_stage_wait(PexpBank* b, int slot) { pexp_slot_ptr(b, slot); event_wait(b->staged_ev[slot]); }

// ---------------------------------------------------------------------------------------------------------- run
namespace {
struct Piece { int g; int off; int cnt; dptr rec; };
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
    // by height class (64, 32, 16), so that every (chunk, class) is one contiguous range = one launch.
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
    std::vector<int>& cnt3 = b->chunk_nt;            // [nchunk][3] tile counts
    cnt3.assign((size_t)nchunk * 3, 0);
    int ntt = 0;
    for (int c = 0; c < nchunk; c++)
        for_segments(c, [&](int, int, int n) { cut(n, [&](int k, int, int) { cnt3[(size_t)c * 3 + k]++; ntt++; }); });
    NC_ASSERT(ntt <= P);
    TileH* tiles = (TileH*)hm;
    i32* trow = (i32*)(tiles + ntt);
    {
        int pos = 0;
        for (int c = 0; c < nchunk; c++) {
            int tpos[3] = {pos, pos + cnt3[(size_t)c * 3], pos + cnt3[(size_t)c * 3] + cnt3[(size_t)c * 3 + 1]};
            for_segments(c, [&](int pi, int r0, int n) {
                const u64 rec = b->tune.mode == 1 ? (u64)(b->dec + (size_t)pi * 2 * b->latent * b->hidden * 4) : (u64)pcs[pi].rec;
                cut(n, [&](int k, int row, int t) { tiles[tpos[k]++] = TileH{rec, r0 + row, t}; });
            });
            pos += cnt3[(size_t)c * 3] + cnt3[(size_t)c * 3 + 1] + cnt3[(size_t)c * 3 + 2];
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
    // (<= PEXP_LAUNCH_FMA multiply-adds), which bounds the duration of every kernel whatever T is
    auto gemm_launch = [&](Fn* fns, u32 gx, dptr tp, const int* nt, dptr A, dptr out, int hoff) {
        for (int k = 0; k < 3; k++) {
            // a launch = cnt tiles of BMS[k] (padded) rows: cnt * BMS[k] * latent * hidden multiply-adds <= launch_fma
            const int cap = (int)std::clamp(b->launch_fma / ((long long)BMS[k] * b->latent * b->hidden), 1LL, 65535LL);
            int left = nt[k];
            while (left > 0) {
                const int cnt = std::min(left, cap);
                void* args[] = {&tp, (void*)&d_trow, &A, &out, &clamp, &hoff};
                launch(fns[k], gx, (u32)cnt, 1, 128, 1, 1, 0, args);
                tp += (size_t)cnt * 16;
                left -= cnt;
            }
        }
    };
    {
        dptr tp = d_tiles;
        for (int c = 0; c < nchunk; c++) {
            const int* nt = cnt3.data() + (size_t)c * 3;
            const int hoff = c * b->rows;
            // throttle: never more than CHUNK_RING chunks queued ahead of the GPU (keeps the queued work ~0.1 s, so
            // the display stays responsive even for one call over 65,536 tokens)
            Event& ce = b->chunk_ev[b->chunk_seq % CHUNK_RING];
            if (b->chunk_seq >= CHUNK_RING) { flush(); event_wait(ce); }
            gemm_launch(b->p1, (u32)((b->hidden + 127) / 128), tp, nt, R, b->H, hoff);
            gemm_launch(b->p2, (u32)((b->latent + 127) / 128), tp, nt, b->H, b->Y, hoff);
            record(ce);
            b->chunk_seq++;
            tp += (size_t)(nt[0] + nt[1] + nt[2]) * 16;
        }
    }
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
            pcs.push_back(Piece{gi, off, take, rec});
            rows += take; off += take;
        }
    }
    if (!pcs.empty()) run_sub(b, R, Z, groups, pcs, clamp);
    for (int s : used_slots) record(b->used_ev[s]);
    flush();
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
