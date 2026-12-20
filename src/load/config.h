// config.h — ModelConfig: everything the engine derives from params.json (docs/spec/01 §1, docs/spec/02 §1.2).
//
// Additions to DESIGN.md §5.1 (nothing removed or renamed): pattern, block_of_slot, the per-kind block counts,
// max_ctx, mtp_depth, and the derived-size helpers at the bottom.
#pragma once
#include "json.h"

namespace nc {

struct BlockSpec {
    char mixer = 0;        // 'M' (GDP) or '*' (attention + indexer)
    char ffn = 0;          // 0 (none), '-' (dense) or 'E' (latent MoE)
    int mixer_slot = -1;   // index of the mixer symbol in hybrid_layer_pattern = N of "layers.N.*"
    int ffn_slot = -1;     // index of the FFN symbol, -1 if the block has none
    int gdp_ord = -1;      // ordinal among GDP blocks, -1 for attention blocks
    int att_ord = -1;      // ordinal among attention blocks, -1 for GDP blocks
    int moe_ord = -1;      // ordinal among MoE blocks, -1 if the block has no MoE
};

struct VisionConfig {
    int hidden_size = 2048;
    int intermediate_size = 6144;
    int num_layers = 30;
    int num_heads = 16;
    int head_dim = 128;
    int num_channels = 3;
    int patch_size = 14;
    int spatial_merge_size = 2;
    int max_image_size = 1540;
    f32 rope_theta = 10000.0f;
    f32 norm_eps = 1e-5f;
    bool pre_mm_projector_norm = true;
    bool gelu_tanh = true;
    int image_token_id = 10;
    int image_break_token_id = 12;
    int image_end_token_id = 13;
};

struct ModelConfig {
    int dim = 0, vocab = 0, n_slots = 0, n_blocks = 0, n_streams = 0;
    f32 norm_eps = 0, max_forget = 0, act_clamp = 0;
    std::vector<BlockSpec> blocks;
    int ffn_hidden = 0;                                               // dense FFN width (12288)
    int gdp_heads = 0, gdp_dk = 0, gdp_dv = 0, gdp_r = 0, gdp_conv = 0;   // 24, 128, 64, 3, 4
    int att_heads = 0, att_head_dim = 0;                              // 16, 256 (one shared K/V head of att_head_dim)
    int idx_heads = 0, idx_dim = 0, idx_topk = 0;                     // 4, 128, 2048
    f32 idx_eps = 0;                                                  // 1e-6
    int n_experts = 0, top_k = 0, latent = 0, exp_hidden = 0, shared_hidden = 0;
    f32 routed_scale = 0;
    bool bias_in_score_space = true;
    bool has_mtp = false;
    bool has_vision = false;
    VisionConfig vision;

    // ---- additions
    std::string pattern;               // hybrid_layer_pattern
    std::vector<int> block_of_slot;    // [n_slots] slot -> block
    int n_gdp = 0, n_att = 0, n_moe = 0, n_dense = 0;   // block counts: 32, 8, 28, 4
    i64 max_ctx = 0;                   // max(max_position_embeddings, max_seq_len or 128000)
    int mtp_depth = 0;                 // mtp.depth (0 without MTP)

    int gdp_qdim() const { return gdp_heads * gdp_dk; }                    // 3072
    int gdp_kdim() const { return gdp_heads * gdp_r * gdp_dk; }            // 9216
    int gdp_vdim() const { return gdp_heads * gdp_r * gdp_dv; }            // 4608
    int gdp_odim() const { return gdp_heads * gdp_dv; }                    // 1536
    int gdp_channels() const { return gdp_qdim() + gdp_kdim() + gdp_vdim(); }   // 16896
    int att_qdim() const { return att_heads * att_head_dim; }              // 4096
    int idx_qdim() const { return idx_heads * idx_dim; }                   // 512

    // Parses and validates params.json. Dies with a "params: ..." message on anything the engine does not support.
    static ModelConfig from_params(const Json& params);
};

} // namespace nc
