// mtp.cpp — the MTP draft head on the GPU (see mtp.h). Schedule of one step, the same as a trunk MoE block
// (DESIGN.md §2):
//   host : embedding row -> upload (with the hidden vector when it comes from the host)
//   GPU  : rmsnorm(e) | rmsnorm(g) -> mtp_linear -> x ; a_in = rmsnorm(x, g_mix) ; s_in = rmsnorm(x, g_sc) ;
//          gd = gate_down . s_in                                  -> logits[E] | r[L]
//   host : download gd (sync A) ; route_topk ; provider.begin ; queue experts_run on the GPU pairs
//   GPU  : attention (projections, attn_step, wo) ; r = x + a ; f = rmsnorm(r, g_ffn) ; shared = ffn(f)  (queued)
//   host : flush ; provider.finish (CPU experts overlap the queued GPU work) ; upload z_cpu (sync B)
//   GPU  : z = zg + zc ; up_proj(rmsnorm(z, lnorm)) ; y = (routed + shared) + r ; m = rmsnorm(y, g_out) ;
//          [logits = out . m ; argmax]
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <immintrin.h>

#include "mtp.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>

#include "../gpu/small.h"
#include "engine.h"   // route_topk (read-only use)

namespace nc {

using gpu::dptr;
using gpu::Mat;

// Under WDDM the driver batches launches until the next blocking call; flush so that the queued attention and shared
// expert run while the host evaluates CPU experts (same trick as engine.cpp gpu_flush). The query goes to the calling
// thread's CURRENT stream (cuda.h: the head's kernels are queued there; 0 = the default stream, as before).
static void mtp_flush() {
    typedef int(__stdcall * StreamQuery)(void*);
    static StreamQuery q = (StreamQuery)(void*)GetProcAddress(GetModuleHandleA("nvcuda.dll"), "cuStreamQuery");
    if (q) q(gpu::current_stream());
}

static void mtp_wait_flag(volatile u32* flag, u32 want) {
    for (u64 i = 0;; i++) {
        if (*flag == want) {
            std::atomic_thread_fence(std::memory_order_acquire);
            return;
        }
        if (i < 4096) _mm_pause();
        else if ((i & 255) == 0) Sleep(0);
        else _mm_pause();
    }
}

// ------------------------------------------------------------------------------------------------ GPU argmax
static const char* kArgmaxSrc = R"(
__device__ __forceinline__ bool better(float v1, int i1, float v2, int i2) {
    // is (v1, i1) before (v2, i2)? NaN ranks above everything (numpy argmax), ties -> lower index; i < 0 = empty
    if (i2 < 0) return i1 >= 0;
    if (i1 < 0) return false;
    bool n1 = v1 != v1, n2 = v2 != v2;
    if (n1 != n2) return n1;
    if (!n1 && v1 != v2) return v1 > v2;
    return i1 < i2;
}
__device__ void block_reduce(float& bv, int& bi) {
    __shared__ float sv[256];
    __shared__ int si[256];
    int t = threadIdx.x;
    sv[t] = bv; si[t] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (t < s && better(sv[t + s], si[t + s], sv[t], si[t])) { sv[t] = sv[t + s]; si[t] = si[t + s]; }
        __syncthreads();
    }
    bv = sv[0]; bi = si[0];
}
extern "C" __global__ void amax1(const float* x, int n, float* pv, int* pi) {
    float bv = 0.0f; int bi = -1;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
        float v = x[i];
        if (better(v, i, bv, bi)) { bv = v; bi = i; }
    }
    block_reduce(bv, bi);
    if (threadIdx.x == 0) { pv[blockIdx.x] = bv; pi[blockIdx.x] = bi; }
}
extern "C" __global__ void amax2(const float* pv, const int* pi, int m, int* out) {
    float bv = 0.0f; int bi = -1;
    for (int i = threadIdx.x; i < m; i += 256)
        if (better(pv[i], pi[i], bv, bi)) { bv = pv[i]; bi = pi[i]; }
    block_reduce(bv, bi);
    if (threadIdx.x == 0) { out[0] = bi; out[1] = __float_as_int(bv); }
}
extern "C" __global__ void amax_p1(const float* x, int n, float* pv, int* pi, float* ps) {
    __shared__ float sv[256];
    __shared__ int si[256];
    __shared__ float ss[256];
    __shared__ float sM;
    const int t = threadIdx.x;
    float bv = 0.0f; int bi = -1;
    for (int i = blockIdx.x * 256 + t; i < n; i += gridDim.x * 256) {
        float v = x[i];
        if (better(v, i, bv, bi)) { bv = v; bi = i; }
    }
    sv[t] = bv; si[t] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (t < s && better(sv[t + s], si[t + s], sv[t], si[t])) { sv[t] = sv[t + s]; si[t] = si[t + s]; }
        __syncthreads();
    }
    if (t == 0) { sM = sv[0]; pv[blockIdx.x] = sv[0]; pi[blockIdx.x] = si[0]; }
    __syncthreads();
    const float M = sM;
    float acc = 0.0f;
    if (isfinite(M)) {
        for (int i = blockIdx.x * 256 + t; i < n; i += gridDim.x * 256) {
            float v = x[i];
            if (isfinite(v)) acc += expf(v - M);
        }
    }
    ss[t] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (t < s) ss[t] += ss[t + s];
        __syncthreads();
    }
    if (t == 0) ps[blockIdx.x] = ss[0];
}
extern "C" __global__ void amax_p2(const float* pv, const int* pi, const float* ps, int m, int* out3) {
    __shared__ float sv[256];
    __shared__ int si[256];
    __shared__ float ss[256];
    __shared__ float sM;
    const int t = threadIdx.x;
    float bv = 0.0f; int bi = -1;
    for (int i = t; i < m; i += 256)
        if (better(pv[i], pi[i], bv, bi)) { bv = pv[i]; bi = pi[i]; }
    sv[t] = bv; si[t] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (t < s && better(sv[t + s], si[t + s], sv[t], si[t])) { sv[t] = sv[t + s]; si[t] = si[t + s]; }
        __syncthreads();
    }
    if (t == 0) { sM = sv[0]; out3[0] = si[0]; out3[1] = __float_as_int(sv[0]); }
    __syncthreads();
    const float M = sM;
    float acc = 0.0f;
    if (isfinite(M)) {
        for (int i = t; i < m; i += 256) {
            float vi = pv[i];
            if (isfinite(vi)) acc += ps[i] * expf(vi - M);
        }
    }
    ss[t] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (t < s) ss[t] += ss[t + s];
        __syncthreads();
    }
    if (t == 0) out3[2] = __float_as_int((isfinite(M) && ss[0] > 0.0f) ? (1.0f / ss[0]) : 0.0f);
}
)";

static const u32 kAmaxBlocks = 160;
static gpu::Fn g_amax1 = nullptr, g_amax2 = nullptr, g_amax_p1 = nullptr, g_amax_p2 = nullptr;
static dptr g_amax_scratch = 0;     // kAmaxBlocks floats | kAmaxBlocks ints | kAmaxBlocks floats

// Compiles the kernels once per process (NVRTC: some 0.1 s). The head's constructor calls it so that the first
// draft of a generation does not pay for it.
static void amax_init() {
    if (g_amax1) return;
    gpu::Module* mod = gpu::compile("mtp_argmax", kArgmaxSrc);
    g_amax1 = gpu::function(mod, "amax1");
    g_amax2 = gpu::function(mod, "amax2");
    g_amax_p1 = gpu::function(mod, "amax_p1");
    g_amax_p2 = gpu::function(mod, "amax_p2");
    g_amax_scratch = gpu::alloc((size_t)kAmaxBlocks * 12);
}

void mtp_argmax(dptr x, int n, dptr out2) {
    if (n < 1) die("mtp_argmax: n = %d", n);
    amax_init();
    dptr pv = g_amax_scratch, pi = g_amax_scratch + (dptr)kAmaxBlocks * 4;
    u32 blocks = (u32)std::min<long long>(kAmaxBlocks, ((long long)n + 255) / 256);
    int m = (int)blocks;
    gpu::launch1(g_amax1, blocks, 256, x, n, pv, pi);
    gpu::launch1(g_amax2, 1, 256, pv, pi, m, out2);
}

void mtp_argmax_prob(dptr x, int n, dptr out3) {
    if (n < 1) die("mtp_argmax_prob: n = %d", n);
    amax_init();
    dptr pv = g_amax_scratch, pi = g_amax_scratch + (dptr)kAmaxBlocks * 4, ps = g_amax_scratch + (dptr)kAmaxBlocks * 8;
    u32 blocks = (u32)std::min<long long>(kAmaxBlocks, ((long long)n + 255) / 256);
    int m = (int)blocks;
    gpu::launch1(g_amax_p1, blocks, 256, x, n, pv, pi, ps);
    gpu::launch1(g_amax_p2, 1, 256, pv, pi, ps, m, out3);
}

const char* mtp_phase_name(int ph) {
    static const char* n[MP_COUNT] = {"embed+upload", "queue", "sync A (router)", "route+begin", "provider.finish", "sync B (z_cpu)",
                                      "argmax/logits download"};
    return ph >= 0 && ph < MP_COUNT ? n[ph] : "?";
}

// ------------------------------------------------------------------------------------------------ state
struct MtpHead::Impl {
    Mat lin{}, wqkv{}, idx_wq{}, idx_wkw{}, wo{}, gate_down{}, up{}, sw1{}, sw2{};
    dptr g_e = 0, g_h = 0, g_out = 0, g_mix = 0, g_ffn = 0, g_sc = 0, lnorm = 0;
    std::vector<f32> rbias;
    // device scratch
    dptr zin = 0, zn = 0, x = 0, ain = 0, sin = 0, gd = 0, rlat = 0, qkv = 0, ikw = 0, xn = 0, iq = 0, o = 0, a = 0, r = 0, f = 0,
         ftmp = 0, shared = 0, zg = 0, zc = 0, z = 0, zl = 0, routed = 0, y = 0, m = 0, logits = 0, amax = 0, yg = 0;
    // Schedule D host-mapped buffers
    f32* emb_h = nullptr; dptr emb_d = 0;
    f32* gd_h = nullptr;  dptr gd_d = 0;
    u32* flag_h = nullptr; dptr flag_d = 0;
    u32 seq = 0;
    f32* yc_h = nullptr;  dptr yc_d = 0;
    // Fast 4-bit draft head (INT4 / SHORT64K)
    gpu::DraftHead4* dh4 = nullptr;
    // host
    std::vector<f32> h_emb, h_gd, h_zc, h_w, h_logits, h_m;
    std::vector<int> h_ids, g_slots, g_ranks;
    std::vector<f32> g_weights;
    int amax_host[3] = {-1, 0, 0};
    bool have_logits = false, have_full_logits = false, amax_valid = false, logits_valid = false, m_valid = false;
    std::vector<dptr> allocs;
    dptr al(size_t floats) {
        dptr p = gpu::alloc(floats * sizeof(f32));
        allocs.push_back(p);
        return p;
    }
};

static gpu::DraftHead4* load_draft_head4(const Checkpoint& ck, int rows) {
    const ModelConfig& c = ck.cfg;
    const TensorInfo& t = ck.get("output.weight");
    if (t.dtype != DType::BF16 || t.shape.size() != 2 || t.shape[0] != c.vocab || t.shape[1] != c.dim)
        die("mtp: output.weight unexpected dtype/shape");
    const int n_rows = std::min(rows, c.vocab);
    gpu::DraftHead4* dh = gpu::draft_head4_create(n_rows, c.dim);
    const size_t row_bytes = (size_t)c.dim * 2;
    const int chunk_rows = (int)std::max<size_t>(1, ((size_t)64 << 20) / row_bytes);
    std::vector<u16> buf((size_t)chunk_rows * (size_t)c.dim);
    for (int r0 = 0; r0 < n_rows; r0 += chunk_rows) {
        const int nr = std::min(chunk_rows, n_rows - r0);
        ck.read_bytes(t.shard, t.offset + (size_t)r0 * row_bytes, (size_t)nr * row_bytes, buf.data());
        gpu::draft_head4_upload_chunk(dh, r0, nr, buf.data());
    }
    return dh;
}

static dptr up_vec(const std::vector<f32>& v, size_t expect, const char* what, std::vector<dptr>& allocs) {
    if (v.size() != expect) die("mtp: %s has %zu values, expected %zu", what, v.size(), expect);
    dptr p = gpu::upload_new(v);
    allocs.push_back(p);
    return p;
}

MtpHead::MtpHead(const Checkpoint& ck, const gpu::Mat& out, ExpertProvider* prov, gpu::ExpertSlab* slab, const MtpOptions& opt,
                 const gpu::SplitHead* out_split)
    : ck_(ck), cfg_(ck.cfg), opt_(opt), out_(out), out_split_(out_split), prov_(prov), slab_(slab) {
    const ModelConfig& c = cfg_;
    if (!c.has_mtp) die("mtp: the checkpoint's params describe no MTP head");
    if (!gpu::is_init()) die("mtp: gpu::init() first");
    const bool mat_ok = (out.w != 0 && out.rows == c.vocab && out.cols == c.dim);
    const bool spl_ok = (out_split != nullptr && gpu::split_head_rows(out_split) == c.vocab && gpu::split_head_cols(out_split) == c.dim);
    if (!mat_ok && !spl_ok)
        die("mtp: neither output matrix nor split head matches %dx%d", c.vocab, c.dim);
    if (opt_.max_ctx < 1) die("mtp: max_ctx = %d", opt_.max_ctx);
    const size_t free0 = gpu::mem_free();
    Timer t;
    MtpHost h = load_mtp(ck);
    m_ = new Impl();
    Impl& m = *m_;
    const BlockHost& b = h.blk;
    if (h.lin.rows != c.dim || h.lin.cols != 2 * c.dim) die("mtp: mtp_linear is %dx%d, expected %dx%d", h.lin.rows, h.lin.cols, c.dim, 2 * c.dim);
    m.lin = gpu::mat_upload(h.lin);
    m.wqkv = gpu::mat_upload(b.att.wqkv);
    m.idx_wq = gpu::mat_upload(b.att.idx_wq);
    m.idx_wkw = gpu::mat_upload(b.att.idx_wkw);
    m.wo = gpu::mat_upload(b.att.wo);
    m.gate_down = gpu::mat_upload(b.moe.gate_down);
    m.up = gpu::mat_upload(b.moe.up);
    m.sw1 = gpu::mat_upload(b.moe.sw1);
    m.sw2 = gpu::mat_upload(b.moe.sw2);
    m.g_e = up_vec(h.g_e, (size_t)c.dim, "mtp_norm_e", m.allocs);
    m.g_h = up_vec(h.g_h, (size_t)c.dim, "mtp_norm_h", m.allocs);
    m.g_out = up_vec(h.g_out, (size_t)c.dim, "mtp_norm", m.allocs);
    m.g_mix = up_vec(b.g_mix, (size_t)c.dim, "attention_norm", m.allocs);
    m.g_ffn = up_vec(b.g_ffn, (size_t)c.dim, "ffn_norm", m.allocs);
    m.g_sc = up_vec(b.g_sc, (size_t)c.dim, "shortcut_moe_pre_norm", m.allocs);
    m.lnorm = up_vec(b.moe.lnorm, (size_t)c.latent, "routed_expert_norm", m.allocs);
    m.rbias = b.moe.rbias;
    if (!m.rbias.empty() && m.rbias.size() != (size_t)c.n_experts) die("mtp: router_biases has %zu values", m.rbias.size());
    gpu::AttOpts ao;
    ao.fp8 = opt_.kv_fp8;
    ao.fp8_query = opt_.iq_fp8;
    ao.grow = opt_.kv_grow;
    ao.chunk_bytes = opt_.kv_chunk;
    att_ = gpu::attn_create(c, b.att.qn_w, b.att.qn_b, b.att.kn_w, b.att.kn_b, opt_.max_ctx, ao);
    const gpu::AttDims& d = gpu::attn_dims(att_);
    if (m.wqkv.rows != d.qkv_cols() || m.idx_wkw.rows != d.ikw_cols() || m.idx_wq.rows != d.iq_cols() || m.wo.cols != d.out_cols() ||
        m.wo.rows != c.dim || m.wqkv.cols != c.dim || m.idx_wkw.cols != c.dim || m.idx_wq.cols != c.dim)
        die("mtp: attention projection shapes do not match the configuration");
    if (m.gate_down.rows != c.n_experts + c.latent || m.gate_down.cols != c.dim || m.up.rows != c.dim || m.up.cols != c.latent ||
        m.sw1.cols != c.dim || m.sw2.rows != c.dim || m.sw2.cols != m.sw1.rows)
        die("mtp: MoE projection shapes do not match the configuration");
    // scratch
    const size_t H = (size_t)c.dim, E = (size_t)c.n_experts, L = (size_t)c.latent;
    m.zin = m.al(2 * H);
    m.zn = m.al(2 * H);
    m.x = m.al(H);
    m.ain = m.al(H);
    m.sin = m.al(H);
    m.gd = m.al(E + L);
    m.rlat = (E % 4 == 0) ? m.gd + (dptr)E * sizeof(f32) : m.al(L);      // 16-byte aligned latent input of the experts
    m.qkv = m.al((size_t)d.qkv_cols());
    m.ikw = m.al((size_t)d.ikw_cols());
    m.xn = m.al(H);
    m.iq = m.al((size_t)d.iq_cols());
    m.o = m.al((size_t)d.out_cols());
    m.a = m.al(H);
    m.r = m.al(H);
    m.f = m.al(H);
    m.ftmp = m.al((size_t)m.sw1.rows);
    m.shared = m.al(H);
    m.zg = m.al(L);
    m.zc = m.al(L);
    m.z = m.al(L);
    m.zl = m.al(L);
    m.routed = m.al(H);
    m.y = m.al(H);
    m.m = m.al(H);
    m.logits = m.al((size_t)c.vocab);
    m.amax = m.al(4);
    m.yg = m.al((size_t)std::max(c.top_k, 1) * L);
    m.emb_h = (f32*)gpu::alloc_mapped(H * sizeof(f32), &m.emb_d);
    m.gd_h = (f32*)gpu::alloc_mapped((E + L) * sizeof(f32), &m.gd_d);
    m.flag_h = (u32*)gpu::alloc_mapped(64, &m.flag_d);
    *(volatile u32*)m.flag_h = 0;
    m.seq = 0;
    m.yc_h = (f32*)gpu::alloc_mapped((size_t)std::max(c.top_k, 1) * L * sizeof(f32), &m.yc_d);
    memset(m.yc_h, 0, (size_t)std::max(c.top_k, 1) * L * sizeof(f32));
    if (opt_.head_kind == MtpHeadKind::INT4) m.dh4 = load_draft_head4(ck, c.vocab);
    else if (opt_.head_kind == MtpHeadKind::SHORT64K) m.dh4 = load_draft_head4(ck, std::min(65536, c.vocab));
    m.h_emb.resize(H);
    m.h_gd.resize(E + L);
    m.h_zc.resize(L);
    m.h_w.resize((size_t)c.top_k);
    m.h_ids.resize((size_t)c.top_k);
    m.h_logits.resize((size_t)c.vocab);
    m.h_m.resize(H);
    amax_init();
    gpu::sync();
    const size_t free1 = gpu::mem_free();
    vram_ = free0 > free1 ? free0 - free1 : 0;
    if (opt_.verbose) {
        const char* hk = opt_.head_kind == MtpHeadKind::SHORT64K ? "short64k" : opt_.head_kind == MtpHeadKind::INT4 ? "int4" :
                         opt_.head_kind == MtpHeadKind::SPLIT ? "split" : "full";
        fprintf(stderr, "mtp: head loaded in %.2f s, %.1f MB of VRAM (weights %s, draft head %s%s, cache %d slots %s)\n", t.sec(), vram_ / 1048576.0,
                m.lin.kind == MatKind::FP8 ? "FP8/BF16" : "BF16", hk,
                m.dh4 ? strf(" %.1f MB", gpu::draft_head4_vram_bytes(m.dh4) / 1048576.0).c_str() : "", opt_.max_ctx, opt_.kv_fp8 ? "FP8" : "fp32");
    }
}

MtpHead::~MtpHead() {
    if (!m_) return;
    gpu::sync();
    if (m_->dh4) gpu::draft_head4_release(m_->dh4);
    if (m_->emb_h) gpu::free_pinned(m_->emb_h);
    if (m_->gd_h) gpu::free_pinned(m_->gd_h);
    if (m_->flag_h) gpu::free_pinned(m_->flag_h);
    if (m_->yc_h) gpu::free_pinned(m_->yc_h);
    for (Mat* w : {&m_->lin, &m_->wqkv, &m_->idx_wq, &m_->idx_wkw, &m_->wo, &m_->gate_down, &m_->up, &m_->sw1, &m_->sw2})
        if (w->w) gpu::mat_release(*w);
    for (dptr p : m_->allocs) gpu::release(p);
    if (att_) gpu::attn_destroy(att_);
    delete m_;
}

void MtpHead::reset() {
    gpu::attn_reset(att_);
    m_->have_logits = m_->have_full_logits = m_->amax_valid = m_->logits_valid = m_->m_valid = false;
}
int MtpHead::len() const { return gpu::attn_len(att_); }
void MtpHead::truncate(int slots) {
    if (slots < 0 || slots > len()) die("mtp: truncate(%d) with %d slots cached", slots, len());
    gpu::attn_truncate(att_, slots);
}

void MtpHead::trv(const char* key, dptr src, size_t n) {
    std::vector<f32>& v = tr_.f[key];
    v.resize(n);
    gpu::download(v.data(), src, n * sizeof(f32));
}

// ------------------------------------------------------------------------------------------------ one step
void MtpHead::step(int tok, const f32* g_host, int slot, bool want_logits) {
    if (!g_host) die("mtp: step with a null hidden vector");
    Timer t;
    gpu::upload(m_->zin + (dptr)cfg_.dim * sizeof(f32), g_host, (size_t)cfg_.dim * sizeof(f32));
    st_.sec[MP_EMBED] += t.sec();
    run(tok, slot, want_logits);
}

void MtpHead::step_dev(int tok, dptr g_dev, int slot, bool want_logits) {
    if (!g_dev) die("mtp: step_dev with a null hidden vector");
    gpu::copy(m_->zin + (dptr)cfg_.dim * sizeof(f32), g_dev, (size_t)cfg_.dim * sizeof(f32));     // ordered; g_dev may be m
    run(tok, slot, want_logits);
}

void MtpHead::run(int tok, int slot, bool want_logits) {
    const ModelConfig& c = cfg_;
    Impl& m = *m_;
    const int B = 1, H = c.dim, E = c.n_experts, K = c.top_k, L = c.latent;
    const f32 eps = c.norm_eps;
    if (tok < 0 || tok >= c.vocab) die("mtp: token id %d out of range (vocabulary %d)", tok, c.vocab);
    if (slot < 0 || slot > len()) die("mtp: slot %d but %d slots are cached (a step may only append or overwrite)", slot, len());
    if (slot >= opt_.max_ctx) die("mtp: slot %d beyond the cache capacity (max_ctx = %d)", slot, opt_.max_ctx);
    if (!prov_) die("mtp: no expert provider set");
    // Progressive cache: commit the row this step writes NOW, before anything is routed. attn_step would otherwise grow
    // the cache after ExpertProvider::begin() (and after the expert kernels were queued), and a growth step may call the
    // process-wide allocation hook = the engine's VRAM hand-over, which moves experts out of the slab and must never run
    // between begin() and finish() (Engine::handover; the engine itself commits at the start of its step()).
    if (gpu::attn_progressive(att_) && gpu::attn_capacity(att_) < slot + B) gpu::attn_reserve(att_, slot + B);
    const bool trace = opt_.trace;
    if (trace) { tr_.f.clear(); tr_.i.clear(); }
    m.have_logits = m.have_full_logits = m.amax_valid = m.logits_valid = m.m_valid = false;
    Timer t;
    auto lap = [&](int ph) { st_.sec[ph] += t.sec(); t.reset(); };

    auto queue_draft_unembed = [&]() {
        if (!trace && m.dh4 && (opt_.head_kind == MtpHeadKind::INT4 || opt_.head_kind == MtpHeadKind::SHORT64K)) {
            gpu::draft_head4_argmax(m.dh4, m.m, m.amax);
            m.have_full_logits = false;
        } else if (!trace && out_split_ && opt_.head_kind == MtpHeadKind::SPLIT) {
            gpu::split_head_draft_argmax(out_split_, m.m, m.amax);
            m.have_full_logits = false;
        } else {
            if (out_split_ && !out_.w) gpu::split_head_mv(out_split_, m.m, m.logits);
            else gpu::mv(out_, m.m, m.logits, B);
            mtp_argmax_prob(m.logits, c.vocab, m.amax);
            m.have_full_logits = true;
        }
        m.have_logits = true;
        st_.logit_steps++;
    };

    const bool use_sched_d = !trace && opt_.sched == 1 && opt_.rank_sum && prov_->ranked();
    if (use_sched_d) {
        read_embedding(ck_, tok, m.emb_h);
        lap(MP_EMBED);
        const dptr zin_h = m.zin + (dptr)H * sizeof(f32), zn_h = m.zn + (dptr)H * sizeof(f32);
        gpu::rmsnorm(m.emb_d, m.g_e, m.zn, B, H, eps);
        gpu::rmsnorm(zin_h, m.g_h, zn_h, B, H, eps);
        gpu::mv(m.lin, m.zn, m.x, B);
        gpu::rmsnorm(m.x, m.g_mix, m.ain, B, H, eps);
        gpu::rmsnorm(m.x, m.g_sc, m.sin, B, H, eps);
        gpu::mv(m.gate_down, m.sin, m.gd, B);
        const u32 seq = ++m.seq;
        gpu::to_host(m.gd, m.gd_d, E + L, m.flag_d, seq);
        // Attention + shared expert queued BEFORE waiting for router readback (Schedule D)
        gpu::mv(m.wqkv, m.ain, m.qkv, B);
        gpu::mv(m.idx_wkw, m.ain, m.ikw, B);
        const bool sparse = slot + B > c.idx_topk;
        if (sparse) {
            gpu::layernorm(m.ain, gpu::attn_qn_w(att_), gpu::attn_qn_b(att_), m.xn, B, H, c.idx_eps);
            gpu::mv(m.idx_wq, m.xn, m.iq, B);
        }
        gpu::attn_step(att_, m.qkv, m.ikw, sparse ? m.iq : 0, m.o, B, slot);
        gpu::mv(m.wo, m.o, m.a, B);
        gpu::axpy2(m.x, m.a, m.r, H);
        gpu::rmsnorm(m.r, m.g_ffn, m.f, B, H, eps);
        gpu::ffn(m.sw1, m.sw2, m.f, m.ftmp, m.shared, B, c.act_clamp);
        lap(MP_QUEUE);
        if (opt_.flush) mtp_flush();
        mtp_wait_flag(m.flag_h, seq);
        lap(MP_SYNC_A);
        route_topk(m.gd_h, m.rbias.empty() ? nullptr : m.rbias.data(), E, K, c.routed_scale, c.bias_in_score_space, m.h_ids.data(), m.h_w.data());
        if (hook_) hook_(m.gd_h, m.h_ids.data(), m.h_w.data());
        prov_->begin_ranked(c.n_moe, m.h_ids.data(), K, m.g_slots, m.g_ranks);
        const int n_gpu = (int)m.g_slots.size();
        if (n_gpu > K || m.g_ranks.size() != m.g_slots.size()) die("mtp: the provider returned %d GPU pairs for top_k = %d", n_gpu, K);
        if (n_gpu > 0 && !slab_) die("mtp: the provider returned GPU pairs but the head has no slab");
        u32 gmask = 0;
        for (int q : m.g_ranks) gmask |= 1u << q;
        const bool cpu = prov_->has_cpu_work() || n_gpu == 0;
        st_.steps++;
        st_.gpu_pairs += (u64)n_gpu;
        st_.cpu_pairs += (u64)(K - n_gpu);
        if (cpu) st_.cpu_steps++;
        lap(MP_ROUTE);
        if (cpu) prov_->start_cpu(m.gd_h + E, m.yc_h);
        if (E % 4) gpu::copy(m.rlat, m.gd + (dptr)E * sizeof(f32), (size_t)L * sizeof(f32));
        if (n_gpu > 0) gpu::experts_run_y(slab_, m.rlat, m.yg, n_gpu, m.g_slots.data(), m.g_ranks.data(), c.act_clamp);
        if (cpu) {
            if (opt_.flush) mtp_flush();
            lap(MP_QUEUE);
            prov_->finish_y(m.gd_h + E, m.yc_h);
            lap(MP_FINISH);
        }
        gpu::moe_sum_rmsnorm(m.yg, m.yc_d, gmask, m.h_w.data(), K, m.lnorm, 0, m.zl, L, eps);
        gpu::mv(m.up, m.zl, m.routed, B);
        gpu::axpy2(m.routed, m.shared, m.y, H);
        gpu::axpy2(m.y, m.r, m.y, H);
        gpu::rmsnorm(m.y, m.g_out, m.m, B, H, eps);
        if (want_logits) queue_draft_unembed();
        if (opt_.flush) mtp_flush();
        lap(MP_QUEUE);
        return;
    }

    // ---- input: embedding row (host) | hidden (already in zin + H)
    read_embedding(ck_, tok, m.h_emb.data());
    gpu::upload(m.zin, m.h_emb.data(), (size_t)H * sizeof(f32));
    lap(MP_EMBED);
    const dptr zin_h = m.zin + (dptr)H * sizeof(f32), zn_h = m.zn + (dptr)H * sizeof(f32);
    gpu::rmsnorm(m.zin, m.g_e, m.zn, B, H, eps);
    gpu::rmsnorm(zin_h, m.g_h, zn_h, B, H, eps);
    gpu::mv(m.lin, m.zn, m.x, B);                       // x = mtp_linear [e_n ; g_n]
    gpu::rmsnorm(m.x, m.g_mix, m.ain, B, H, eps);       // attention input
    gpu::rmsnorm(m.x, m.g_sc, m.sin, B, H, eps);        // shortcut: router + latent input (block INPUT x)
    gpu::mv(m.gate_down, m.sin, m.gd, B);               // logits[E] | r[L]
    lap(MP_QUEUE);
    gpu::download(m.h_gd.data(), m.gd, (size_t)(E + L) * sizeof(f32));
    lap(MP_SYNC_A);
    route_topk(m.h_gd.data(), m.rbias.empty() ? nullptr : m.rbias.data(), E, K, c.routed_scale, c.bias_in_score_space, m.h_ids.data(), m.h_w.data());
    if (trace) tr_.f["rlogits"].assign(m.h_gd.begin(), m.h_gd.begin() + E);
    if (hook_) hook_(m.h_gd.data(), m.h_ids.data(), m.h_w.data());
    prov_->begin(c.n_moe, m.h_ids.data(), m.h_w.data(), K, m.g_slots, m.g_weights);
    int n_gpu = (int)m.g_slots.size();
    if (n_gpu > K || m.g_weights.size() != m.g_slots.size()) die("mtp: the provider returned %d GPU pairs for top_k = %d", n_gpu, K);
    if (n_gpu > 0 && !slab_) die("mtp: the provider returned GPU pairs but the head has no slab");
    const bool cpu = prov_->has_cpu_work() || n_gpu == 0;
    st_.steps++;
    st_.gpu_pairs += (u64)n_gpu;
    st_.cpu_pairs += (u64)(K - n_gpu);
    if (cpu) st_.cpu_steps++;
    lap(MP_ROUTE);
    if (E % 4) gpu::copy(m.rlat, m.gd + (dptr)E * sizeof(f32), (size_t)L * sizeof(f32));
    if (n_gpu > 0) gpu::experts_run(slab_, m.rlat, m.zg, B, &n_gpu, m.g_slots.data(), m.g_weights.data(), c.act_clamp);
    if (trace) {
        tr_.i["ids"].assign(m.h_ids.begin(), m.h_ids.begin() + K);
        tr_.f["w"].assign(m.h_w.begin(), m.h_w.begin() + K);
        trv("x", m.x, (size_t)H);
    }
    // ---- attention (single stream), then r = x + a, shared expert on rmsnorm(r)
    gpu::mv(m.wqkv, m.ain, m.qkv, B);
    gpu::mv(m.idx_wkw, m.ain, m.ikw, B);
    const bool sparse = slot + B > c.idx_topk;
    if (sparse) {
        gpu::layernorm(m.ain, gpu::attn_qn_w(att_), gpu::attn_qn_b(att_), m.xn, B, H, c.idx_eps);
        gpu::mv(m.idx_wq, m.xn, m.iq, B);
    }
    gpu::attn_step(att_, m.qkv, m.ikw, sparse ? m.iq : 0, m.o, B, slot);
    gpu::mv(m.wo, m.o, m.a, B);
    gpu::axpy2(m.x, m.a, m.r, H);
    gpu::rmsnorm(m.r, m.g_ffn, m.f, B, H, eps);
    gpu::ffn(m.sw1, m.sw2, m.f, m.ftmp, m.shared, B, c.act_clamp);
    if (trace) trv("a", m.a, (size_t)H);
    dptr z = m.zg;
    if (cpu) {
        if (opt_.flush) mtp_flush();
        lap(MP_QUEUE);
        prov_->finish(m.h_gd.data() + E, m.h_zc.data());
        lap(MP_FINISH);
        gpu::upload(m.zc, m.h_zc.data(), (size_t)L * sizeof(f32));
        lap(MP_SYNC_B);
        if (n_gpu > 0) { gpu::axpy2(m.zg, m.zc, m.z, L); z = m.z; }
        else z = m.zc;
    }
    gpu::rmsnorm(z, m.lnorm, m.zl, B, L, eps);
    gpu::mv(m.up, m.zl, m.routed, B);
    gpu::axpy2(m.routed, m.shared, m.y, H);             // (routed + shared) + r, the reference's order
    gpu::axpy2(m.y, m.r, m.y, H);
    gpu::rmsnorm(m.y, m.g_out, m.m, B, H, eps);
    if (want_logits) queue_draft_unembed();
    if (trace) {
        trv("z", z, (size_t)L);
        trv("routed", m.routed, (size_t)H);
        trv("shared", m.shared, (size_t)H);
        trv("m", m.m, (size_t)H);
        if (want_logits) trv("logits", m.logits, (size_t)c.vocab);
    }
    if (!want_logits && opt_.flush) mtp_flush();       // let the tail run while the host does something else
    lap(MP_QUEUE);
}

int MtpHead::argmax() {
    Impl& m = *m_;
    if (!m.have_logits) die("mtp: argmax() but the last step had no logits");
    if (!m.amax_valid) {
        Timer t;
        gpu::download(m.amax_host, m.amax, 3 * sizeof(int));
        st_.sec[MP_ARGMAX] += t.sec();
        m.amax_valid = true;
        if (m.amax_host[0] < 0 || m.amax_host[0] >= cfg_.vocab) die("mtp: GPU argmax returned %d", m.amax_host[0]);
    }
    return m.amax_host[0];
}

f32 MtpHead::max_logit() {
    argmax();
    f32 v;
    memcpy(&v, &m_->amax_host[1], 4);
    return v;
}

f32 MtpHead::max_prob() {
    argmax();
    f32 v;
    memcpy(&v, &m_->amax_host[2], 4);
    return v;
}

const f32* MtpHead::logits() {
    Impl& m = *m_;
    if (!m.have_logits) die("mtp: logits() but the last step had no logits");
    if (!m.have_full_logits) die("mtp: logits() is unavailable with fast argmax-only draft head");
    if (!m.logits_valid) {
        Timer t;
        gpu::download(m.h_logits.data(), m.logits, (size_t)cfg_.vocab * sizeof(f32));
        st_.sec[MP_ARGMAX] += t.sec();
        m.logits_valid = true;
    }
    return m.h_logits.data();
}

const std::vector<f32>& MtpHead::hidden() {
    if (!m_->m_valid) {
        gpu::download(m_->h_m.data(), m_->m, (size_t)cfg_.dim * sizeof(f32));
        m_->m_valid = true;
    }
    return m_->h_m;
}
dptr MtpHead::hidden_dev() const { return m_->m; }
dptr MtpHead::logits_dev() const { return m_->logits; }

// ------------------------------------------------------------------------------------------------ drafting
void MtpHead::draft(int s, const f32* h_P_host, int P, int K, int* drafts, f32* logits_out) {
    if (K < 1) die("mtp: draft with K = %d", K);
    step(s, h_P_host, P, true);
    for (int k = 0;; k++) {
        drafts[k] = argmax();
        if (logits_out) memcpy(logits_out + (size_t)k * (size_t)cfg_.vocab, logits(), (size_t)cfg_.vocab * sizeof(f32));
        if (k + 1 == K) break;
        step_dev(drafts[k], m_->m, P + k + 1, true);
    }
}

void MtpHead::draft_dev(int s, dptr h_P_dev, int P, int K, int* drafts, f32* logits_out) {
    if (K < 1) die("mtp: draft with K = %d", K);
    step_dev(s, h_P_dev, P, true);
    for (int k = 0;; k++) {
        drafts[k] = argmax();
        if (logits_out) memcpy(logits_out + (size_t)k * (size_t)cfg_.vocab, logits(), (size_t)cfg_.vocab * sizeof(f32));
        if (k + 1 == K) break;
        step_dev(drafts[k], m_->m, P + k + 1, true);
    }
}

} // namespace nc
