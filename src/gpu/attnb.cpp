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
// ab_part / ab_comb — attn_part / attn_comb with J chosen per row by attn_step's rule for B = 1, and the rows read from
//   the cache (attn_append has written them before). Same arithmetic, line for line.
// ab_hist1 — the level-1 histogram that attn_score builds on the fly in attn_step (top 11 bits of the score keys).
// ab_q8    — FP8 indexer query (AttOpts::fp8_query), exactly as attn_score quantises its shared copy.
#include "attnb.h"
#include <algorithm>
#include <climits>
#include <map>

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
extern "C" __global__ void __launch_bounds__(ATHR) ab_score(const float* __restrict__ iq, const float* __restrict__ ikw,
                                                          const cache_t* __restrict__ IK, float* __restrict__ score,
                                                          int nq, int Lfirst, int ld)
{
    const int k0 = blockIdx.x * SK, q0 = blockIdx.y * SQ, t = threadIdx.x;
    const int qlast = (q0 + SQ < nq ? q0 + SQ : nq) - 1;
    const int Lmax = Lfirst + qlast;                     // largest context in the tile
    if (k0 >= Lmax) return;
    __shared__ float4 sQ[SQ * ARC];
    __shared__ float4 sK[SK * ARC];
    float* fK = (float*)sK;
    float* fQ = (float*)sQ;
    // keys, permuted: element (l, e) of row r holds dim ADIM(l, e) (0 for the padding)
    for (int x = t; x < SK * ARL; x += ATHR) {
        const int r = x / ARL, idx = x - r * ARL, l = idx / ANEP, e = idx - l * ANEP;
        const int d = ADIM(l, e);
        const int j = k0 + r;
        float v = 0.0f;
        if (e < ANE && d < ID && j < Lmax) v = ab_key(IK, (size_t)j, d);
        const int c = idx >> 2;
        fK[4 * SWZ(r, c) + (idx & 3)] = v;
    }
    const int tq = t / TKT, tk = t - tq * TKT;
    float sc[4][4];
#pragma unroll
    for (int a = 0; a < 4; a++)
#pragma unroll
        for (int b = 0; b < 4; b++) sc[a][b] = 0.0f;
    for (int g = 0; g < IH; g++) {
        __syncthreads();                                 // previous head done with sQ
        for (int x = t; x < SQ * ARL; x += ATHR) {
            const int r = x / ARL, idx = x - r * ARL, l = idx / ANEP, e = idx - l * ANEP;
            const int d = ADIM(l, e);
            float v = 0.0f;
            if (e < ANE && d < ID && q0 + r < nq) v = iq[(size_t)(q0 + r) * IH * ID + g * ID + d];
            const int c = idx >> 2;
            fQ[4 * SWZ(r, c) + (idx & 3)] = v;
        }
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
        const float ks = scale_of(IK[(size_t)j * IK8STR + ID4]);
#endif
#pragma unroll
        for (int a = 0; a < 4; a++) {
            const int qi = q0 + 4 * tq + a;
            if (qi >= nq || j >= Lfirst + qi) continue;
            float v = sc[a][b];
#if FP8
            v *= ks;
#endif
            v = v + 0.0f;                                // -0 -> +0
            score[(size_t)qi * ld + j] = v;
        }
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

struct AbMod {
    Fn append = nullptr, sel_hist = nullptr, sel_count = nullptr, sel_write = nullptr;
    Fn score = nullptr, hist1 = nullptr, q8 = nullptr, part = nullptr, comb = nullptr;
    int sq = 0, sk = 0, athr = 0;
    int jmax = 0, nblkmax = 0, ntarget = 0;
    // scratch
    dptr dscore = 0, dsel = 0, dhist = 0, dst = 0, dcnt = 0, dq8 = 0, dpart = 0;
    size_t score_bytes = 0;
    int qmax = 0, prows = 0;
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
    const AttDims& d = attn_dims(a);
    std::vector<std::string> defs = attn_kernel_defines(a);
    // score tile: SQ queries x SK keys, (SQ + SK) * RL * 4 bytes of shared memory <= 48 KB
    const int rl = perm_row(d, attn_opts(a).fp8);
    int sq = 32, sk = 64;
    while (sq > 4 && (size_t)(sq + sk) * rl * 4 > 49152) { sq /= 2; sk /= 2; }
    if ((size_t)(sq + sk) * rl * 4 > 49152) die("attnb: indexer key of %d values (permuted %d) too large for the score tiles", d.idx_dim, rl);
    defs.push_back(strf("SQ=%d", sq));
    defs.push_back(strf("SK=%d", sk));
    std::string key;
    for (auto& s : defs) key += s + ";";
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
    s->part = function(mod, "ab_part");
    s->comb = function(mod, "ab_comb");
    s->sq = sq; s->sk = sk; s->athr = (sq / 4) * (sk / 4);
    attn_part_geometry(a, &s->jmax, &s->nblkmax, &s->ntarget);
    if (def_int(defs, "AT") != AT_THREADS || def_int(defs, "SBMAX") != SBMAX_) die("attnb: attn.cpp's AT / SBMAX changed");
    m[key] = s;
    return s;
}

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
    for (dptr* p : {&s->dscore, &s->dsel, &s->dhist, &s->dst, &s->dcnt, &s->dq8, &s->dpart})
        if (*p) { release(*p); *p = 0; }
    s->score_bytes = 0; s->qmax = 0; s->prows = 0;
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

// attention of the batch rows [r0, r1) (positions pos0 + r) through sel rows (row - sel_row0) when sparse
static void attend_rows(AbMod* s, AttCore* a, dptr qkv, dptr o, int pos0, int r0, int r1, dptr sel, int sel_row0, dptr K, dptr V) {
    const AttDims& d = attn_dims(a);
    for (int c0 = r0; c0 < r1; c0 += s->prows) {
        const int n = std::min(s->prows, r1 - c0);
        int row0 = c0, nt = s->ntarget;
        void* pargs[] = {&qkv, &K, &V, &sel, &s->dpart, &pos0, &row0, &sel_row0, &nt};
        lnch(s->part, (u32)s->nblkmax, (u32)n, (u32)AT_THREADS, pargs);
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
    for (int r0 = ndense; r0 < M;) {
        const int Lfirst = pos0 + r0 + 1;
        // nq rows such that nq * ld floats fit the budget, ld = L of the last row rounded up to 4
        int nq = std::min({M - r0, s->qmax});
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
            lnch(s->score, gx, gy, (u32)s->athr, sargs);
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
    if (g_prof) {
        sync();
        for (auto& m : g_p.marks) g_prof->ms[m.first] += event_ms(m.second.first, m.second.second);
        g_p.marks.clear();
    }
}

} // namespace nc::gpu
