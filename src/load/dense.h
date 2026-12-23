// dense.h — engine-ready host tensors built from the checkpoint (DESIGN.md §5.1).
//
// Deviations from / additions to DESIGN.md §5.1:
//   * GdpHost::conv is [C][gdp_conv] (gdp_conv = 4 for Nano and for the tiny configuration), not hard-coded to 4 taps.
//   * FP8-or-BF16 decision inside load_block / load_mtp follows the reference loader (spec 01 §5.2, §8) rather than
//     "a scale exists":
//       - MXFP8 targets (attention wq/wk/wv/wo, indexer.wq_b, ffn.ffn.w1/w2, shared_experts.w1/w2, mtp_linear): FP8 iff
//         "<base>.qscale_weight" exists; a missing scale is fatal when the trunk has scales at all;
//       - GDP wq/wk/wv/wo_gate/wo: FP8 iff Checkpoint::gdp_fp8 (the wo_gate/w_beta/w_decay family rule);
//       - routed_expert_down_proj / up_proj: FP8 iff Checkpoint::latent_fp8 (mtp_latent_fp8 for the MTP block);
//       - gate, w_decay, w_beta, indexer.wk, indexer.weights_proj, conv kernels, output: always raw BF16; a stray
//         scale tensor is ignored with a one-line note on stderr (what the reference does).
//     For the released Nano checkpoint all rules coincide with "FP8 iff the scale exists". load_linear() itself
//     keeps the plain DESIGN semantics (FP8 iff "<base>.qscale_weight" exists).
//     MoeHost::gate_down must be BF16: a checkpoint whose routed_expert_down_proj carries FP8 scales is rejected.
//   * additions: make_linear() (HostMat from memory, used by load_linear and by tests), fp8_encode(),
//     host_mat_get() (decode one weight), load_mtp() / MtpHost, unknown_tensors().
//
// Memory: every loader reads straight into its destination; BF16 data that becomes FP8 is streamed through small
// per-thread buffers, so the peak is the size of the returned object plus a few MB.
#pragma once
#include "ckpt.h"

namespace nc {

enum class MatKind { BF16, FP8 };
struct HostMat {
    MatKind kind = MatKind::BF16;
    int rows = 0, cols = 0;
    std::vector<u8> w;   // BF16: rows*cols*2 bytes little-endian ; FP8: rows*cols E4M3 bytes
    std::vector<u8> s;   // FP8 only: rows*(cols/32) E8M0 bytes ; W_eff[r][c] = e4m3(w[r*cols+c]) * 2^(s[r*(cols/32) + c/32] - 127)
};

// FP8 iff "<base>.qscale_weight" exists (weight_name = "<base>.weight"). Verifies: weight BF16 [rows, cols]; scale F32
// [rows, cols/32] with cols % 32 == 0, every scale an exact positive power of two; no NaN weight. Dies otherwise.
HostMat load_linear(const Checkpoint&, const std::string& weight_name);
// Same conversion from memory. qscale == nullptr -> BF16 copy; else FP8 with qscale[rows * (cols/32)].
HostMat make_linear(const u16* w_bf16, const f32* qscale, int rows, int cols, const char* name = "matrix");
// W byte = f32_to_e4m3(bf16_to_f32(w) / 2^(e8m0 - 127)) for rows x cols weights with one scale byte per 32 columns
// of a row. Returns the number of NaN codes produced (0 unless the input contains NaN).
size_t fp8_encode(const u16* w_bf16, const u8* e8m0, size_t rows, int cols, u8* out);
HostMat concat_rows(const std::vector<const HostMat*>&);                 // same kind and cols; rows in the given order
f32 host_mat_get(const HostMat&, int r, int c);                          // effective fp32 weight (exact)

struct ConnConst { f32 r[3], w[3], rho[3]; };   // sigmoid(read), 2*sigmoid(write), 1 - max_forget*sigmoid(-retention)

struct GdpHost {
    HostMat wqkvg;               // rows q | k | v | gate   (checkpoint row order kept inside each part)
    HostMat wdb;                 // rows decay(H) | beta(H*R), BF16
    HostMat wo;
    std::vector<f32> conv;       // [C][gdp_conv], channels q | k | v, last tap multiplies the current token
    std::vector<f32> negA, dt_bias, onorm;   // negA = -exp(A_log)
};
struct AttHost {
    HostMat wqkv;                // rows q (heads*head_dim) | k | v
    HostMat wo, idx_wq;          // idx_wq = indexer.wq_b
    HostMat idx_wkw;             // rows indexer.wk (idx_dim) | indexer.weights_proj (idx_heads), BF16
    std::vector<f32> qn_w, qn_b, kn_w, kn_b;   // indexer.q_input_norm / indexer.k_norm (LayerNorm weight, bias)
};
struct FfnHost { HostMat w1, w2; };
struct MoeHost {
    HostMat gate_down;           // rows gate (n_experts) | routed_expert_down_proj (latent), BF16
    HostMat up, sw1, sw2;
    std::vector<f32> rbias, lnorm;   // router_biases, routed_expert_norm.weight
};
struct ExpertLoc { int shard; u64 offset; };     // start of the 4 contiguous tensors of one expert (verified, else die)

struct BlockHost {
    BlockSpec spec;
    ConnConst c_mix, c_ffn;      // attention_connection / ffn_connection (c_ffn zero if the block has no FFN)
    f32 r_sc[3];                 // sigmoid(shortcut_moe_reader.read_logit) (zero unless MoE)
    std::vector<f32> g_mix, g_ffn, g_sc;   // RMSNorm gains: attention_norm, ffn_norm, shortcut_moe_pre_norm
    GdpHost gdp;
    AttHost att;
    FfnHost ffn;
    MoeHost moe;                 // only the parts the block has are filled
};
BlockHost load_block(const Checkpoint&, int block);   // one block at a time: keep peak host memory low

struct HeadHost { f32 r_out[3]; std::vector<f32> g_out; HostMat out; };   // wide_residual_readout, norm.weight, output.weight (BF16)
HeadHost load_head(const Checkpoint&);

// 512 entries; moe_ord == cfg.n_moe selects the MTP block. Verifies for every expert that w1.weight, w1.weight_scale,
// w2.weight, w2.weight_scale are U8 with shapes [F, L/2], [F, L/32], [L, F/2], [L, F/32], live in one shard and are
// contiguous in that order; dies otherwise.
std::vector<ExpertLoc> expert_locs(const Checkpoint&, int moe_ord);
size_t expert_bytes(const ModelConfig&);                            // 3,342,336 for Nano
void read_embedding(const Checkpoint&, int token, f32* dst);        // one row of tok_embeddings, BF16 -> fp32
void read_embedding_rows(const Checkpoint&, int first, int n, u16* dst);      // n rows of tok_embeddings from `first` on, as stored (BF16)
// Rows of tok_embeddings kept in host memory for a caller that needs the same few thousand tokens again and again (the
// ingestion pass: 65,536 tokens of text hold 3,000 to 5,000 distinct ids): each row is read from the disk once, several
// requests at a time, neighbouring rows together. Holds at most MAX_ROWS rows: when more would be needed, it starts again
// from an empty set. Not thread-safe.
class EmbeddingRows {
  public:
    static constexpr int MAX_ROWS = 16384;
    void need(const Checkpoint& ck, const int* ids, int n);      // makes row() valid for these ids (n <= MAX_ROWS) until the next need()
    const u16* row(int id) const;                                // [dim] as stored (BF16); dies if not held
    size_t reads() const { return reads_; }                      // requests made so far
  private:
    int dim_ = 0;
    std::vector<int> at_;                                        // [vocab] index of the row, -1 = not held
    std::vector<int> held_;                                      // ids held, in index order
    std::vector<std::vector<u16>> mem_;                          // blocks of BLOCK rows
    static constexpr int BLOCK = 256;
    size_t reads_ = 0;
    u16* mem(int i) { return mem_[(size_t)(i / BLOCK)].data() + (size_t)(i % BLOCK) * (size_t)dim_; }
};

// MTP head (spec 06 §2-3). blk is the single '*E' block of mtp_layers.0 with spec = {'*', 'E', -1, -1, -1, n_att, n_moe}.
// The head has ONE residual stream and no connection tensors; blk.c_mix, blk.c_ffn and blk.r_sc are set to
// r = {1,0,0}, w = {1,0,0}, rho = {1,0,0}, so the 3-stream block code reproduces the plain residual when stream 0
// holds x and streams 1, 2 are zero.
struct MtpHost {
    HostMat lin;                         // mtp_linear [dim, 2*dim]: columns 0..dim-1 embedding, dim..2*dim-1 hidden
    std::vector<f32> g_e, g_h, g_out;    // mtp_norm_e, mtp_norm_h, mtp_norm gains
    BlockHost blk;
};
MtpHost load_mtp(const Checkpoint&);      // dies if cfg.has_mtp is false

// Names of checkpoint tensors the engine neither uses nor knowingly ignores (vision tower, *.qscale_act and FP8
// scale companions are known). Empty for a checkpoint that matches the specification.
std::vector<std::string> unknown_tensors(const Checkpoint&);

} // namespace nc
