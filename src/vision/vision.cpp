// vision.cpp — native Pixtral vision encoder on CUDA (see vision.h).
#include "vision.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "../gpu/cuda.h"
#include "../gpu/gemm.h"

namespace nc::vision {

using gpu::dptr;
using gpu::Mat;

// ================================================================================================ CUDA kernels (NVRTC)
static const char kVisionCudaSrc[] = R"CUDA(
typedef unsigned short u16;
typedef unsigned int   u32;

__device__ __forceinline__ float bf16_to_f32(u16 h) {
    return __uint_as_float(((u32)h) << 16);
}

// Patch embedding: img [3, H, W] fp32, weight [D, 3, P, P] BF16 -> out [gh * gw, D] fp32.
// Grid: (N, (D + 7) / 8), Block: 256 (8 warps, 1 warp per output channel d).
// Shared memory: 3 * P * P floats (loaded once per block for patch p).
extern "C" __global__ void patch_conv_bf16(
    const float* __restrict__ img,
    const u16*   __restrict__ weight,
    float*       __restrict__ out,
    int gh, int gw, int H, int W, int P, int D)
{
    extern __shared__ float spatch[];
    const int p = (int)blockIdx.x;
    const int py0 = (p / gw) * P;
    const int px0 = (p % gw) * P;
    const int K = 3 * P * P;
    const int hw = H * W;

    for (int idx = (int)threadIdx.x; idx < K; idx += (int)blockDim.x) {
        const int c  = idx / (P * P);
        const int rem = idx - c * (P * P);
        const int dy = rem / P;
        const int dx = rem - dy * P;
        spatch[idx] = img[(size_t)c * (size_t)hw + (size_t)(py0 + dy) * (size_t)W + (size_t)(px0 + dx)];
    }
    __syncthreads();

    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int d = (int)blockIdx.y * 8 + warp;
    if (d >= D) return;

    const u16* wrow = weight + (size_t)d * (size_t)K;
    float sum = 0.0f;
    for (int k = lane; k < K; k += 32) {
        sum = fmaf(bf16_to_f32(wrow[k]), spatch[k], sum);
    }
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    }
    if (lane == 0) {
        out[(size_t)p * (size_t)D + (size_t)d] = sum;
    }
}

// In-place 2D RoPE on Q and K ([N, n_heads * head_dim] fp32), Mistral native interleaved complex pairs (2*j, 2*j+1).
// cos_tab, sin_tab: [N, head_dim / 2] fp32.
extern "C" __global__ void rope_2d_inplace(
    float*       __restrict__ q,
    float*       __restrict__ k,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    int N, int n_heads, int head_dim)
{
    const int half = head_dim >> 1;
    const size_t total = (size_t)N * (size_t)n_heads * (size_t)half;
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (idx >= total) return;

    const int j = (int)(idx % (size_t)half);
    const size_t ph = idx / (size_t)half;
    const int p = (int)(ph / (size_t)n_heads);
    const float c = cos_tab[(size_t)p * (size_t)half + (size_t)j];
    const float s = sin_tab[(size_t)p * (size_t)half + (size_t)j];

    const size_t base = idx * 2;
    const float q0 = q[base], q1 = q[base + 1];
    q[base]     = q0 * c - q1 * s;
    q[base + 1] = q0 * s + q1 * c;

    const float k0 = k[base], k1 = k[base + 1];
    k[base]     = k0 * c - k1 * s;
    k[base + 1] = k0 * s + k1 * c;
}

// Bidirectional multi-head self-attention (Flash-style tiled online softmax, O(1) extra VRAM).
// Q, K, V, O: [N, n_heads * head_dim] fp32. head_dim <= 256, BC = 32 (or 16 when head_dim > 128).
// Grid: ((q_count + 3) / 4, n_heads), Block: 128 (4 warps, 1 warp per query row).
// Shared memory: 2 * BC * stride floats where stride = head_dim + 4 (avoids bank conflicts).
extern "C" __global__ void flash_attn_bidir(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float*       __restrict__ O,
    int N, int q_start, int q_count, int n_heads, int head_dim, int BC, float scale)
{
    extern __shared__ float smem[];
    const int stride = head_dim + 4;
    float* sK = smem;
    float* sV = smem + (size_t)BC * (size_t)stride;

    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int h = (int)blockIdx.y;
    const int D = n_heads * head_dim;
    const int qi = q_start + (int)blockIdx.x * 4 + warp;
    const bool valid_q = qi < (q_start + q_count);

    float qf[8];
    float acc[8];
    #pragma unroll
    for (int e = 0; e < 8; e++) { qf[e] = 0.0f; acc[e] = 0.0f; }

    if (valid_q) {
        const float* qrow = Q + (size_t)qi * (size_t)D + (size_t)h * (size_t)head_dim;
        for (int e = 0; e < 8; e++) {
            const int c = lane + e * 32;
            if (c < head_dim) qf[e] = qrow[c];
        }
    }

    float m_cur = -1e38f;
    float l_cur = 0.0f;

    for (int j0 = 0; j0 < N; j0 += BC) {
        const int tile = (j0 + BC <= N) ? BC : (N - j0);
        // Cooperative coalesced load of tile x head_dim into sK and sV
        const int total_elems = tile * head_dim;
        for (int idx = (int)threadIdx.x; idx < total_elems; idx += 128) {
            const int bj = idx / head_dim;
            const int c  = idx - bj * head_dim;
            const size_t off = (size_t)(j0 + bj) * (size_t)D + (size_t)h * (size_t)head_dim + (size_t)c;
            sK[bj * stride + c] = K[off];
            sV[bj * stride + c] = V[off];
        }
        __syncthreads();

        if (valid_q) {
            for (int bj = 0; bj < tile; bj++) {
                const float* krow = sK + bj * stride;
                const float* vrow = sV + bj * stride;
                float dot = 0.0f;
                for (int e = 0; e < 8; e++) {
                    const int c = lane + e * 32;
                    if (c < head_dim) dot = fmaf(qf[e], krow[c], dot);
                }
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                }
                const float sc = dot * scale;
                const float m_new = fmaxf(m_cur, sc);
                const float alpha = (l_cur == 0.0f) ? 0.0f : expf(m_cur - m_new);
                const float p = expf(sc - m_new);
                l_cur = l_cur * alpha + p;
                for (int e = 0; e < 8; e++) {
                    const int c = lane + e * 32;
                    if (c < head_dim) acc[e] = fmaf(p, vrow[c], acc[e] * alpha);
                }
                m_cur = m_new;
            }
        }
        __syncthreads();
    }

    if (valid_q) {
        const float inv_l = l_cur > 0.0f ? (1.0f / l_cur) : 0.0f;
        float* orow = O + (size_t)qi * (size_t)D + (size_t)h * (size_t)head_dim;
        for (int e = 0; e < 8; e++) {
            const int c = lane + e * 32;
            if (c < head_dim) orow[c] = acc[e] * inv_l;
        }
    }
}

// SwiGLU in-place: gate[i] = silu(gate[i]) * up[i].
extern "C" __global__ void swiglu_inplace(float* __restrict__ gate, const float* __restrict__ up, size_t n) {
    const size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    const float s = g / (1.0f + expf(-g));
    gate[i] = s * up[i];
}

// PatchMerger spatial unfold matching PyTorch F.unfold(x.view(gh, gw, D).permute(2, 0, 1).unsqueeze(0), S, stride=S).
// Output layout: out[my * mw + mx, (c * S + kh) * S + kw] = in[(my*S + kh)*gw + (mx*S + kw), c].
extern "C" __global__ void patch_merge_unfold(
    const float* __restrict__ in,
    float*       __restrict__ out,
    int gh, int gw, int D, int S)
{
    const int mh = gh / S;
    const int mw = gw / S;
    const int S2 = S * S;
    const int out_cols = D * S2;
    const size_t total = (size_t)mh * (size_t)mw * (size_t)out_cols;
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (idx >= total) return;

    const int col = (int)(idx % (size_t)out_cols);
    const int mp  = (int)(idx / (size_t)out_cols);
    const int my  = mp / mw;
    const int mx  = mp - my * mw;

    const int c   = col / S2;
    const int rem = col - c * S2;
    const int kh  = rem / S;
    const int kw  = rem - kh * S;

    const int iy = my * S + kh;
    const int ix = mx * S + kw;
    out[idx] = in[(size_t)(iy * gw + ix) * (size_t)D + (size_t)c];
}

// GELU in-place (approximate='tanh' or exact erf).
extern "C" __global__ void gelu_inplace(float* __restrict__ x, size_t n, int use_tanh) {
    const size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (i >= n) return;
    const float v = x[i];
    if (use_tanh) {
        const float k = 0.7978845608028654f; // sqrt(2 / pi)
        x[i] = 0.5f * v * (1.0f + tanhf(k * (v + 0.044715f * v * v * v)));
    } else {
        x[i] = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
    }
}
)CUDA";

struct VisionEncoder::Kernels {
    gpu::Module* mod = nullptr;
    gpu::Fn patch_conv = nullptr;
    gpu::Fn rope_2d = nullptr;
    gpu::Fn flash_attn = nullptr;
    gpu::Fn swiglu = nullptr;
    gpu::Fn patch_unfold = nullptr;
    gpu::Fn gelu = nullptr;
};

namespace {
inline size_t align256(size_t n) { return (n + 255) & ~(size_t)255; }

void build_rope_2d_tables(int gh, int gw, int head_dim, f32 theta, std::vector<f32>& cos_out, std::vector<f32>& sin_out) {
    const int half = head_dim / 2;
    const int quarter = head_dim / 4;
    const int N = gh * gw;
    std::vector<double> inv_freq((size_t)half);
    for (int i = 0; i < half; i++) {
        inv_freq[(size_t)i] = 1.0 / std::pow((double)theta, (2.0 * (double)i) / (double)head_dim);
    }
    cos_out.resize((size_t)N * (size_t)half);
    sin_out.resize((size_t)N * (size_t)half);
    for (int y = 0; y < gh; y++) {
        for (int x = 0; x < gw; x++) {
            const size_t base = (size_t)(y * gw + x) * (size_t)half;
            for (int j = 0; j < quarter; j++) {
                const double ah = (double)y * inv_freq[(size_t)(2 * j)];
                cos_out[base + (size_t)j] = (f32)std::cos(ah);
                sin_out[base + (size_t)j] = (f32)std::sin(ah);
                const double aw = (double)x * inv_freq[(size_t)(2 * j + 1)];
                cos_out[base + (size_t)(quarter + j)] = (f32)std::cos(aw);
                sin_out[base + (size_t)(quarter + j)] = (f32)std::sin(aw);
            }
        }
    }
}

void read_bf16_matrix(const Checkpoint& ck, const std::string& name, int expect_rows, int expect_cols, std::vector<u8>& dst) {
    const TensorInfo& t = ck.get(name);
    if (t.dtype != DType::BF16) die("vision: \"%s\" has dtype %s, expected BF16", name.c_str(), dtype_name(t.dtype));
    const i64 expect = (i64)expect_rows * (i64)expect_cols;
    if (t.numel() != expect)
        die("vision: \"%s\" has %lld elements, expected %d x %d (%lld)", name.c_str(), (long long)t.numel(), expect_rows, expect_cols, (long long)expect);
    dst.resize((size_t)t.nbytes);
    ck.read(t, dst.data());
}
} // namespace

// ================================================================================================ VisionEncoder
bool VisionEncoder::available(const Checkpoint& ck) {
    return ck.has("vision_encoder.patch_conv.weight") &&
           ck.has("vision_encoder.ln_pre.weight") &&
           ck.has("vision_encoder.transformer.layers.0.attention.wq.weight") &&
           ck.has("patch_merger.merging_layer.weight") &&
           ck.has("vision_language_adapter.w_in.weight") &&
           ck.has("vision_language_adapter.w_out.weight");
}

VisionConfig VisionEncoder::effective_config(const Checkpoint& ck) {
    VisionConfig vc = ck.cfg.vision;
    if (ck.cfg.has_vision) return vc;
    // Fallback inference when params.json omitted the vision_encoder section (e.g. older stand-in params.nano.json).
    if (const TensorInfo* pc = ck.find("vision_encoder.patch_conv.weight"); pc && pc->shape.size() == 4) {
        vc.hidden_size = (int)pc->shape[0];
        vc.num_channels = (int)pc->shape[1];
        vc.patch_size = (int)pc->shape[2];
    }
    if (const TensorInfo* w1 = ck.find("vision_encoder.transformer.layers.0.feed_forward.w1.weight"); w1 && w1->shape.size() == 2) {
        vc.intermediate_size = (int)w1->shape[0];
    }
    if (const TensorInfo* pm = ck.find("patch_merger.merging_layer.weight"); pm && pm->shape.size() == 2 && vc.hidden_size > 0) {
        const int ratio = (int)(pm->shape[1] / vc.hidden_size);
        const int s = (int)std::lround(std::sqrt((double)ratio));
        if (s * s == ratio && s > 0) vc.spatial_merge_size = s;
    }
    int layers = 0;
    while (ck.has(strf("vision_encoder.transformer.layers.%d.attention.wq.weight", layers))) layers++;
    if (layers > 0) vc.num_layers = layers;
    if (vc.hidden_size % 128 == 0) {
        vc.head_dim = 128;
        vc.num_heads = vc.hidden_size / 128;
    } else if (vc.num_heads > 0) {
        vc.head_dim = vc.hidden_size / vc.num_heads;
    }
    vc.pre_mm_projector_norm = ck.has("pre_mm_projector_norm.weight");
    return vc;
}

VisionEncoder::VisionEncoder(const Checkpoint& ck) : ck_(ck), cfg_(effective_config(ck)) {
    if (!available(ck_)) die("vision: checkpoint does not contain vision_encoder tensors");
    if (cfg_.hidden_size % 32 != 0 || cfg_.intermediate_size % 32 != 0 || ck_.cfg.dim % 32 != 0)
        die("vision: dimensions (%d, %d, %d) must be multiples of 32", cfg_.hidden_size, cfg_.intermediate_size, ck_.cfg.dim);
    if (cfg_.head_dim <= 0 || cfg_.head_dim > 256 || (cfg_.head_dim % 4) != 0)
        die("vision: unsupported head_dim = %d", cfg_.head_dim);
}

VisionEncoder::~VisionEncoder() {
    delete k_;
}

void VisionEncoder::ensure_kernels() {
    if (k_) return;
    gpu::init();
    k_ = new Kernels();
    k_->mod = gpu::compile("vision", kVisionCudaSrc);
    k_->patch_conv = gpu::function(k_->mod, "patch_conv_bf16");
    k_->rope_2d = gpu::function(k_->mod, "rope_2d_inplace");
    k_->flash_attn = gpu::function(k_->mod, "flash_attn_bidir");
    k_->swiglu = gpu::function(k_->mod, "swiglu_inplace");
    k_->patch_unfold = gpu::function(k_->mod, "patch_merge_unfold");
    k_->gelu = gpu::function(k_->mod, "gelu_inplace");
}

size_t VisionEncoder::vram_needed(const PreprocessedImage& img) const {
    const size_t N = (size_t)img.num_patches();
    const size_t M = (size_t)img.num_merged_tokens();
    const size_t D = (size_t)cfg_.hidden_size;
    const size_t F = (size_t)cfg_.intermediate_size;
    const size_t TD = (size_t)ck_.cfg.dim;
    const size_t S2 = (size_t)cfg_.spatial_merge_size * (size_t)cfg_.spatial_merge_size;

    // Reusable single-layer BF16 weight staging (largest matrix is F*D or D*(D*S2))
    const size_t max_w_bytes = std::max<size_t>({
        D * D * 2,
        F * D * 2,
        D * (D * S2) * 2,
        TD * D * 2,
        TD * TD * 2,
        D * 3 * (size_t)cfg_.patch_size * (size_t)cfg_.patch_size * 2
    });
    // Activations:
    //   x [N, D] + xn [N, D] + pool = max(4 * N * D, 2 * N * F, M * D * S2 + M * TD * 2)
    //   + input image [3, H, W] + rope tables [2, N, head_dim/2] + norm vec [D]
    const size_t act_x = align256(N * D * 4) * 2;
    const size_t pool_attn = align256(N * D * 4) * 4;
    const size_t pool_ffn = align256(N * F * 4) * 2;
    const size_t pool_proj = align256(M * D * S2 * 4) + align256(M * std::max(D, TD) * 4) * 2;
    const size_t pool = std::max({pool_attn, pool_ffn, pool_proj});
    const size_t img_bytes = align256(img.chw.size() * 4);
    const size_t rope_bytes = align256(N * (size_t)(cfg_.head_dim / 2) * 4) * 2;
    const size_t norm_bytes = align256(D * 4);

    // + 64 MiB alignment / driver rounding slack
    return align256(max_w_bytes) + act_x + pool + img_bytes + rope_bytes + norm_bytes + ((size_t)64 << 20);
}

EncodedImage VisionEncoder::encode(const PreprocessedImage& img, const std::function<bool()>& cancel) {
    Timer t_enc;
    ensure_kernels();
    const int gh = img.grid_h, gw = img.grid_w;
    const int mh = img.merged_h, mw = img.merged_w;
    const int N = img.num_patches();
    const int M = img.num_merged_tokens();
    const int D = cfg_.hidden_size;
    const int F = cfg_.intermediate_size;
    const int TD = ck_.cfg.dim;
    const int P = cfg_.patch_size;
    const int S = cfg_.spatial_merge_size;
    const int S2 = S * S;

    if (N < 1 || M < 1 || img.chw.size() != (size_t)3 * (size_t)img.height * (size_t)img.width)
        die("vision: invalid PreprocessedImage (%dx%d, grid %dx%d)", img.width, img.height, gh, gw);

    // Track all temporary device allocations so they are always released on exit (normal or cancelled).
    struct DevGuard {
        std::vector<dptr> ptrs;
        dptr alloc(size_t bytes) {
            dptr p = gpu::alloc(align256(std::max<size_t>(bytes, 256)));
            ptrs.push_back(p);
            return p;
        }
        ~DevGuard() {
            gpu::sync();
            for (dptr p : ptrs) gpu::release(p);
        }
    } dev;

    const size_t max_w_bytes = std::max<size_t>({
        (size_t)D * (size_t)D * 2,
        (size_t)F * (size_t)D * 2,
        (size_t)D * (size_t)(D * S2) * 2,
        (size_t)TD * (size_t)D * 2,
        (size_t)TD * (size_t)TD * 2,
        (size_t)D * 3 * (size_t)P * (size_t)P * 2
    });
    const dptr d_w    = dev.alloc(max_w_bytes);
    const dptr d_norm = dev.alloc((size_t)D * 4);
    const dptr d_x    = dev.alloc((size_t)N * (size_t)D * 4);
    const dptr d_xn   = dev.alloc((size_t)N * (size_t)D * 4);

    const size_t sz_nd = align256((size_t)N * (size_t)D * 4);
    const size_t sz_nf = align256((size_t)N * (size_t)F * 4);
    const size_t sz_unfold = align256((size_t)M * (size_t)(D * S2) * 4);
    const size_t sz_mmax = align256((size_t)M * (size_t)std::max(D, TD) * 4);
    const size_t pool_bytes = std::max({sz_nd * 4, sz_nf * 2, sz_unfold + sz_mmax * 2});
    const dptr d_pool = dev.alloc(pool_bytes);

    // Sub-views inside d_pool
    const dptr d_Q = d_pool;
    const dptr d_K = d_pool + sz_nd;
    const dptr d_V = d_pool + sz_nd * 2;
    const dptr d_O = d_pool + sz_nd * 3;
    const dptr d_gate = d_pool;
    const dptr d_up   = d_pool + sz_nf;

    // Reusable host staging buffer for BF16 weights
    std::vector<u8> h_w;
    h_w.reserve(max_w_bytes);

    auto load_mat = [&](const std::string& name, int rows, int cols) -> Mat {
        read_bf16_matrix(ck_, name, rows, cols, h_w);
        gpu::upload(d_w, h_w.data(), h_w.size());
        return Mat{MatKind::BF16, rows, cols, d_w, 0};
    };
    auto upload_norm = [&](const std::string& name) {
        std::vector<f32> g = ck_.read_f32(name);
        if ((int)g.size() != D) die("vision: \"%s\" has %zu elements, expected %d", name.c_str(), g.size(), D);
        gpu::upload(d_norm, g.data(), (size_t)D * 4);
    };

    // ---- 1. patch_conv + ln_pre
    {
        const dptr d_img = dev.alloc(img.chw.size() * 4);
        gpu::upload(d_img, img.chw.data(), img.chw.size() * 4);
        read_bf16_matrix(ck_, "vision_encoder.patch_conv.weight", D, 3 * P * P, h_w);
        gpu::upload(d_w, h_w.data(), h_w.size());
        int H = img.height, W = img.width;
        dptr a_img = d_img, a_w = d_w, a_out = d_x;
        int a_gh = gh, a_gw = gw, a_H = H, a_W = W, a_P = P, a_D = D;
        void* args[] = {&a_img, &a_w, &a_out, &a_gh, &a_gw, &a_H, &a_W, &a_P, &a_D};
        const u32 gy = (u32)((D + 7) / 8);
        const u32 smem = (u32)(3 * P * P * sizeof(f32));
        gpu::launch(k_->patch_conv, (u32)N, gy, 1, 256, 1, 1, smem, args);
    }
    upload_norm("vision_encoder.ln_pre.weight");
    gpu::rmsnorm_batch(d_x, d_norm, d_x, N, D, cfg_.norm_eps);

    // ---- 2. Precompute 2D RoPE cos/sin tables
    const size_t rope_n = (size_t)N * (size_t)(cfg_.head_dim / 2);
    const dptr d_cos = dev.alloc(rope_n * 4);
    const dptr d_sin = dev.alloc(rope_n * 4);
    {
        std::vector<f32> h_cos, h_sin;
        build_rope_2d_tables(gh, gw, cfg_.head_dim, cfg_.rope_theta, h_cos, h_sin);
        gpu::upload(d_cos, h_cos.data(), h_cos.size() * 4);
        gpu::upload(d_sin, h_sin.data(), h_sin.size() * 4);
    }

    // ---- 3. ViT transformer layers (streamed one matrix at a time via d_w)
    const int n_heads = cfg_.num_heads;
    const int head_dim = cfg_.head_dim;
    const int BC = head_dim <= 128 ? 32 : 16;
    const u32 attn_smem = (u32)(2 * BC * (head_dim + 4) * sizeof(f32));
    const f32 attn_scale = 1.0f / std::sqrt((f32)head_dim);

    for (int l = 0; l < cfg_.num_layers; l++) {
        if (cancel && cancel()) return EncodedImage();
        const std::string pfx = strf("vision_encoder.transformer.layers.%d.", l);   // the checkpoint's names (safetensors index)

        // Attention block
        upload_norm(pfx + "attention_norm.weight");
        gpu::rmsnorm_batch(d_x, d_norm, d_xn, N, D, cfg_.norm_eps);

        gpu::gemm(load_mat(pfx + "attention.wq.weight", D, D), d_xn, d_Q, N);
        gpu::gemm(load_mat(pfx + "attention.wk.weight", D, D), d_xn, d_K, N);
        gpu::gemm(load_mat(pfx + "attention.wv.weight", D, D), d_xn, d_V, N);

        // 2D RoPE in-place on Q, K
        {
            dptr aq = d_Q, ak = d_K, ac = d_cos, as = d_sin;
            int aN = N, ah = n_heads, ad = head_dim;
            const size_t total = (size_t)N * (size_t)n_heads * (size_t)(head_dim / 2);
            const u32 gx = (u32)((total + 255) / 256);
            gpu::launch1(k_->rope_2d, gx, 256, aq, ak, ac, as, aN, ah, ad);
        }

        // Bidirectional Flash-style attention, chunked over Q for WDDM watchdog safety
        {
            // a launch costs q_chunk * N (query, key) pairs per head: 2048 rows of a 1540 x 1540 image (N = 12100) are
            // 6 times the pairs of a 1024 x 768 one. At most 2^23 pairs per head and launch (the GPU drives the display).
            const int q_chunk = std::max(128, std::min(2048, (int)((((size_t)1 << 23) / (size_t)N) & ~(size_t)3)));
            for (int qs = 0; qs < N; qs += q_chunk) {
                int qc = std::min(q_chunk, N - qs);
                dptr aq = d_Q, ak = d_K, av = d_V, ao = d_O;
                int aN = N, aqs = qs, aqc = qc, ah = n_heads, ad = head_dim, aBC = BC;
                f32 asc = attn_scale;
                void* args[] = {&aq, &ak, &av, &ao, &aN, &aqs, &aqc, &ah, &ad, &aBC, &asc};
                gpu::launch(k_->flash_attn, (u32)((qc + 3) / 4), (u32)n_heads, 1, 128, 1, 1, attn_smem, args);
            }
        }

        // wo + residual (fused via GEMM_ACCUM)
        gpu::gemm_ex(load_mat(pfx + "attention.wo.weight", D, D), d_O, D, d_x, D, N, gpu::GEMM_ACCUM);

        // SwiGLU FFN block
        upload_norm(pfx + "ffn_norm.weight");
        gpu::rmsnorm_batch(d_x, d_norm, d_xn, N, D, cfg_.norm_eps);

        gpu::gemm(load_mat(pfx + "feed_forward.w1.weight", F, D), d_xn, d_gate, N);
        gpu::gemm(load_mat(pfx + "feed_forward.w3.weight", F, D), d_xn, d_up, N);
        {
            dptr ag = d_gate, au = d_up;
            size_t total = (size_t)N * (size_t)F;
            const u32 gx = (u32)((total + 255) / 256);
            gpu::launch1(k_->swiglu, gx, 256, ag, au, total);
        }
        gpu::gemm_ex(load_mat(pfx + "feed_forward.w2.weight", D, F), d_gate, F, d_x, D, N, gpu::GEMM_ACCUM);
    }

    if (cancel && cancel()) return EncodedImage();

    // ---- 4. pre_mm_projector_norm
    if (cfg_.pre_mm_projector_norm && ck_.has("pre_mm_projector_norm.weight")) {
        upload_norm("pre_mm_projector_norm.weight");
        gpu::rmsnorm_batch(d_x, d_norm, d_x, N, D, ck_.cfg.norm_eps > 0 ? ck_.cfg.norm_eps : cfg_.norm_eps);
    }

    // ---- 5. PatchMerger (2x2 spatial unfold -> merging_layer)
    const dptr d_unfold = d_pool;
    const dptr d_merged = d_pool + sz_unfold;
    const dptr d_proj   = d_pool + sz_unfold + sz_mmax;
    {
        dptr ain = d_x, aout = d_unfold;
        int agh = gh, agw = gw, aD = D, aS = S;
        const size_t total = (size_t)M * (size_t)(D * S2);
        const u32 gx = (u32)((total + 255) / 256);
        gpu::launch1(k_->patch_unfold, gx, 256, ain, aout, agh, agw, aD, aS);
    }
    gpu::gemm(load_mat("patch_merger.merging_layer.weight", D, D * S2), d_unfold, d_merged, M);

    // ---- 6. VisionLanguageAdapter (w_in -> GELU -> w_out)
    gpu::gemm(load_mat("vision_language_adapter.w_in.weight", TD, D), d_merged, d_proj, M);
    {
        dptr ax = d_proj;
        size_t total = (size_t)M * (size_t)TD;
        int ut = cfg_.gelu_tanh ? 1 : 0;
        const u32 gx = (u32)((total + 255) / 256);
        gpu::launch1(k_->gelu, gx, 256, ax, total, ut);
    }
    // Reuse d_merged (allocated with size sz_mmax >= M * TD * 4) for final output
    gpu::gemm(load_mat("vision_language_adapter.w_out.weight", TD, TD), d_proj, d_merged, M);

    EncodedImage out;
    out.merged_h = mh;
    out.merged_w = mw;
    out.dim = TD;
    out.embeds.resize((size_t)M * (size_t)TD);
    gpu::download(out.embeds.data(), d_merged, out.embeds.size() * sizeof(f32));
    out.encode_ms = t_enc.ms();
    return out;
}

bool VisionEncoder::encode_bytes(const u8* data, size_t len, EncodedImage& out, std::string* err,
                                 const std::function<bool()>& cancel) {
    Timer t_dec;
    RgbImage rgb;
    if (!decode_image_bytes(data, len, rgb, err)) return false;
    const double dec_ms = t_dec.ms();

    Timer t_pre;
    PreprocessedImage pre = preprocess_pixtral(rgb, cfg_);
    const double pre_ms = t_pre.ms();

    out = encode(pre, cancel);
    out.decode_ms = dec_ms;
    out.preprocess_ms = pre_ms;
    return true;
}

} // namespace nc::vision
