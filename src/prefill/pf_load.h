// pf_load.h — standalone weights for the ingestion engine: loads the dense blocks of a checkpoint to the GPU exactly
// like Engine::Engine (engine.cpp 307-392: load_block one block at a time, mat_upload, the same shape checks, the same
// core constructors) and exposes them as a prefill::ModelRef. Also creates extra sets of cores (tests: a token-by-token
// path on separate cores) and loads the output head on demand (after the pass, to keep the pass's VRAM peak low).
#pragma once
#include <memory>

#include "prefill.h"

namespace nc::prefill {

struct LoadOptions {
    int max_ctx = 4096;
    bool kv_fp8 = false, iq_fp8 = false;
    bool kv_grow = true;           // progressive reservation (as nc's default)
    int max_blocks = -1;           // -1 = all
    bool verbose = true;
    // negative controls applied at load (the engine's EngineOptions::fault 1-5, same meaning)
    int fault = 0, fault_block = -1;
    // the live engine's EngineOptions::fuse_db layout: wdb's rows concatenated behind wqkvg's (one matrix,
    // BlockRef::wdb left empty) when both are of the same kind; results are bit-identical (tests/t_prefill T16)
    bool fuse_db = false;
};

struct CoreSet {                    // one set of mixer cores (block order; null where the block has no such core)
    std::vector<gpu::GdpCore*> gdp; // [n_blocks]
    std::vector<gpu::AttCore*> att; // [n_blocks]
};

class Model {
  public:
    Model(const Checkpoint& ck, const LoadOptions& o);
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;
    const ModelRef& ref() const { return ref_; }
    ModelRef ref_with(const CoreSet& cs) const;           // the same weights with another set of cores
    CoreSet new_cores() const;                            // fresh cores (same options); destroy with free_cores
    void free_cores(CoreSet& cs) const;
    CoreSet cores() const;                                // the model's own cores
    void reset_cores(const CoreSet& cs) const;            // gdp_reset / attn_reset of every core
    // ordered lists for session_save (block order)
    std::vector<gpu::GdpCore*> gdp_list(const CoreSet& cs) const;
    std::vector<gpu::AttCore*> att_list(const CoreSet& cs) const;
    // the raw state of a core set, for byte comparisons between runs / paths: per GDP core S | conv history
    // (fp32), then per attention core its row count and every cached row of every cache array (attn_export: fp32 K, V,
    // indexer keys, or the FP8 rows with their scales). Synchronises first.
    std::vector<u8> state_bytes(const CoreSet& cs) const;
    // head
    void load_head();                                     // uploads output.weight (plain BF16 unless linear_pack12())
    void free_head();
    const gpu::Mat& head() const { return out_; }
    size_t vram_bytes() const { return vram_; }
    const LoadOptions& options() const { return o_; }

  private:
    Checkpoint ck_;
    LoadOptions o_;
    ModelRef ref_;
    std::vector<std::vector<f32>> rbias_;
    struct HostCore { std::vector<f32> conv, negA, dt_bias, onorm, qn_w, qn_b, kn_w, kn_b; };
    std::vector<HostCore> hc_;
    gpu::Mat out_{};
    size_t vram_ = 0;
    std::vector<f32> empty_;
};

} // namespace nc::prefill
