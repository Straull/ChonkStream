// ckpt.h — read access to a Mistral-native checkpoint directory (params.json + *.safetensors shards).
//
// Deviations from / additions to DESIGN.md §5.1 (semantics of the listed members unchanged):
//   * open() takes an optional second argument `params_override`: path of a params.json to use when the directory
//     has none (the real checkpoint currently ships without it). dir/params.json wins when it exists.
//   * extra members: find(), tensors(), n_shards(), shard_size(), dir(), block_name()/find_block_name(),
//     the scale-family flags (gdp_fp8, latent_fp8, mtp_latent_fp8, any_qscale) and TensorInfo::numel().
//   * a Checkpoint is a cheap handle (shared state): copies refer to the same open files.
//
// Reads are positional and unbuffered (FILE_FLAG_NO_BUFFERING, sector-aligned supersets, ckpt.cpp) and may be issued from
// any number of threads at once. No shard may be read through the system file cache, here or anywhere else in the process:
// Windows then serialises the expert reads of the same file. A read costs a request to the disk, however small and however
// often it is repeated: callers keep what they read again (EmbeddingRows, dense.h). Nothing is ever written to the
// checkpoint directory.
#pragma once
#include <memory>

#include "config.h"

namespace nc {

enum class DType { BF16, F32, U8, OTHER };
const char* dtype_name(DType d);

struct TensorInfo {
    std::string name;
    DType dtype = DType::OTHER;
    std::vector<i64> shape;
    int shard = -1;
    u64 offset = 0;      // absolute file offset of the first data byte ( = 8 + header_len + data_offsets[0] )
    u64 nbytes = 0;
    i64 numel() const { i64 n = 1; for (i64 d : shape) n *= d; return n; }
};

struct Checkpoint {
    // Opens every *.safetensors of `dir` (sorted by name = shard index), parses their headers and the params.
    // Dies with a clear message if there is no shard, no params file, a malformed header, a duplicate tensor name,
    // a tensor whose byte range leaves its file, or (when consolidated.safetensors.index.json exists) a mismatch
    // between the index and the shard headers.
    static Checkpoint open(const std::string& dir, const std::string& params_override = "");

    ModelConfig cfg;
    Json params;

    bool has(const std::string& name) const;
    const TensorInfo& get(const std::string& name) const;       // dies if missing
    const TensorInfo* find(const std::string& name) const;      // nullptr if missing
    const std::vector<TensorInfo>& tensors() const;             // all tensors, shard by shard in header order

    int n_shards() const;
    const std::string& shard_path(int shard) const;
    u64 shard_size(int shard) const;
    const std::string& dir() const;

    void read(const TensorInfo& t, void* dst) const;                          // whole tensor
    void read_bytes(int shard, u64 offset, u64 n, void* dst) const;          // any byte range; chunked internally
    std::vector<f32> read_f32(const std::string& name) const;                // BF16 or F32 -> fp32, flattened

    std::string slot_name(int slot, const char* leaf) const;                 // "layers.<slot>.<leaf>"
    // Name of a block tensor: the leaf is looked up under the block's mixer slot and under its FFN slot (both
    // loaders of the reference collapse the slot index to the block, spec 01 §2.2). Dies if the leaf exists under
    // both; find_block_name returns "" when it exists under neither, block_name dies.
    std::string find_block_name(int block, const char* leaf) const;
    std::string block_name(int block, const char* leaf) const;

    // Which optional tensor families carry FP8 scales (spec 01 §1.3, the reference's fp8_scales.py rule; a family
    // that is only partly scaled is fatal in open()):
    bool gdp_fp8 = false;          // attention.{wo_gate,w_beta,w_decay} of the trunk have scales -> GDP linears are MXFP8
    bool latent_fp8 = false;       // trunk routed_expert_{down,up}_proj have scales
    bool mtp_latent_fp8 = false;   // same for the mtp_ names
    bool any_qscale = false;       // some tensor name ends in "qscale_weight" (else every linear is served in BF16)

  private:
    struct Impl;
    std::shared_ptr<Impl> impl;
};

} // namespace nc
