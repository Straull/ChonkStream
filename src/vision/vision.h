// vision.h — native Pixtral vision encoder (CUDA via NVRTC + existing gpu::gemm / gpu::rmsnorm_batch).
//
// Architecture (Mistral 5 Nano / Pixtral + PatchMerger + VisionLanguageAdapter):
//   1. patch_conv  : Conv2d(3, D, kernel=P, stride=P, bias=False)
//   2. ln_pre      : RMSNorm(D, eps=1e-5)
//   3. L ViT blocks: RMSNorm -> Q/K/V -> 2D complex RoPE -> bidirectional Flash-style self-attention -> wo + residual
//                    -> RMSNorm -> SwiGLU (silu(w1*x) * (w3*x)) -> w2 + residual
//   4. pre_mm_projector_norm : RMSNorm(D, eps=1e-5)
//   5. patch_merger          : 2x2 spatial unfold ([gh, gw, D] -> [mh*mw, D*S*S]) -> merging_layer
//   6. vision_language_adapter : w_in -> GELU(tanh) -> w_out -> [mh*mw, text_dim] fp32 embeddings
//
// VRAM policy: streams one ViT layer at a time (~104 MiB BF16 weights) over a single reusable device buffer and
// allocates temporary activations only for the duration of encode(). The caller borrows VRAM from the expert slab
// before encode() (Engine::borrow_vram_begin) and returns it afterwards (Engine::borrow_vram_end) so text-only
// inference pays zero permanent VRAM or RAM overhead.
#pragma once
#include <functional>
#include <string>
#include <vector>

#include "../load/ckpt.h"
#include "img_decode.h"

namespace nc::vision {

struct EncodedImage {
    int merged_h = 0;            // rows of [IMG] tokens
    int merged_w = 0;            // columns of [IMG] tokens per row
    int dim = 0;                 // text model hidden dimension (3072 for Nano)
    std::vector<f32> embeds;     // [merged_h * merged_w][dim] fp32
    double decode_ms = 0;
    double preprocess_ms = 0;
    double encode_ms = 0;

    int num_tokens() const { return merged_h * merged_w; }
};

class VisionEncoder {
  public:
    // True iff the checkpoint contains the vision_encoder + adapter tensors.
    static bool available(const Checkpoint& ck);
    // Returns ck.cfg.vision when present, or infers the VisionConfig from the checkpoint's tensor shapes.
    static VisionConfig effective_config(const Checkpoint& ck);

    explicit VisionEncoder(const Checkpoint& ck);
    ~VisionEncoder();
    VisionEncoder(const VisionEncoder&) = delete;
    VisionEncoder& operator=(const VisionEncoder&) = delete;

    const VisionConfig& config() const { return cfg_; }
    int text_dim() const { return ck_.cfg.dim; }

    // Peak temporary device VRAM (bytes) needed to encode `img` (weights staging + activations + safety margin).
    size_t vram_needed(const PreprocessedImage& img) const;

    // Runs the full vision tower + projector on the GPU and returns [merged_h * merged_w][text_dim] fp32 embeddings.
    // All temporary device allocations are released before returning (even if cancelled).
    // Optional `cancel` callback is polled between ViT layers; if it returns true, returns an empty EncodedImage.
    EncodedImage encode(const PreprocessedImage& img, const std::function<bool()>& cancel = nullptr);

    // Convenience: decode raw image bytes (PNG/JPEG/BMP/WebP/...) -> preprocess -> encode.
    // Returns false with error message on decode/validation failure.
    bool encode_bytes(const u8* data, size_t len, EncodedImage& out, std::string* err = nullptr,
                      const std::function<bool()>& cancel = nullptr);

  private:
    Checkpoint ck_;
    VisionConfig cfg_;
    struct Kernels;
    Kernels* k_ = nullptr;
    void ensure_kernels();
};

} // namespace nc::vision
