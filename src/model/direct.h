// direct.h — DirectProvider: the simple, obviously-correct expert provider used to validate the engine.
//
// It reads the canonical record of an expert from the checkpoint on demand (Checkpoint::read_bytes at expert_locs),
// keeps the most recently used records in a small host LRU cache and evaluates them on the CPU with a plain
// row-major kernel (expert_eval). It is NOT the production path: no tiering, no asynchronous I/O, no pinning.
//
// Optional VRAM subset: when given a gpu::ExpertSlab, experts selected by `rule` are placed in VRAM in first-use
// order until the slots run out (never evicted) and reported to the engine as GPU pairs, so that the GPU path, the CPU
// path and mixed steps are all exercised:
//     GPU_NONE : nothing in VRAM (the slab is ignored)
//     GPU_EVEN : experts whose global id (moe_ord * n_experts + e) is even
//     GPU_ALL  : every expert (GPU-only as long as the slab has a slot for every expert that gets used)
// Deviation from the ExpertProvider contract: begin() BLOCKS on the first use of a VRAM expert (one positional read
// of the record + slab_upload). CPU records are read in finish().
#pragma once
#include <list>
#include <memory>
#include <mutex>
#include <unordered_map>

#include "../gpu/expert.h"
#include "../load/dense.h"
#include "provider.h"

namespace nc {

// z[latent] = W2 act(W1 r) for one canonical expert record (layout: expert.h / spec 05 §3.2), fp32.
// expert_eval_scalar is the literal definition on base.h (mxfp4 code table, e8m0 scale, clamped_relu2), sequential
// sums in column order. expert_eval is the AVX-512 version used by DirectProvider (same decode, per-row sums in 16
// lanes; latent/hidden multiples of 32); tests/t_engine.cpp compares the two. h is scratch [hidden].
// Both die on the scale byte 255 (= NaN in the reference's E8M0 decode).
void expert_eval_scalar(const u8* rec, int latent, int hidden, f32 clamp, const f32* r, f32* h, f32* z);
void expert_eval(const u8* rec, int latent, int hidden, f32 clamp, const f32* r, f32* h, f32* z);

enum class GpuRule { NONE, EVEN, ALL };

struct DirectOptions {
    int cache_records = 320;        // host LRU capacity in expert records (Nano: 3.34 MB each)
    int threads = 4;                // CPU threads used by finish() (one expert per thread at a time)
    GpuRule rule = GpuRule::NONE;   // which experts go to the slab (needs slab != nullptr)
    bool scalar = false;            // evaluate with expert_eval_scalar (slow; cross-check)
};

class DirectProvider : public ExpertProvider {
  public:
    DirectProvider(const Checkpoint& ck, const DirectOptions& opt, gpu::ExpertSlab* slab = nullptr);
    ~DirectProvider() override;

    void begin(int moe_ord, const int* ids, const f32* weights, int k, std::vector<int>& gpu_slots,
               std::vector<f32>& gpu_weights) override;
    void finish(const f32* r, f32* z_cpu) override;
    bool has_cpu_work() const override { return !pend_.empty(); }
    // rank-order interface: finish_y evaluates the pending experts with the canonical scalar kernel
    // (canon::eval_canonical on the canonical record, ~1.3 ms per expert and thread for Nano): bit-identical to the GPU's
    // experts_run_y and to the tier manager's CPU kernel, so the result does not depend on the GPU rule
    bool ranked() const override { return true; }
    void begin_ranked(int moe_ord, const int* ids, int k, std::vector<int>& gpu_slots, std::vector<int>& gpu_ranks) override;
    void finish_y(const f32* r, f32* y) override;
    bool batched_ranked() const override { return true; }
    void begin_batch_ranked(int moe_ord, const int* ids, int B, int k, std::vector<GpuBatchGroup>& gpu_groups, u32 gpu_masks[4]) override;
    void finish_batch_y(const f32* const* rs, int B, f32* y_all) override;
    void end_token() override { tokens_++; }
    std::string stats_line() const override;

    // statistics
    u64 cpu_pairs() const { return n_cpu_; }
    u64 gpu_pairs() const { return n_gpu_; }
    u64 disk_reads() const { return n_read_; }
    int slots_used() const { return next_slot_; }
    void reset_stats();

  private:
    typedef std::shared_ptr<std::vector<u8>> Rec;
    Rec fetch(int gid);                       // LRU lookup or disk read; thread-safe
    void begin_impl(int moe_ord, const int* ids, const f32* weights, int k, std::vector<int>& gpu_slots, std::vector<f32>& gpu_weights,
                    std::vector<int>* gpu_ranks);
    bool ranked_ = false;
    Rec read_record(int gid);

    Checkpoint ck_;
    DirectOptions opt_;
    gpu::ExpertSlab* slab_;
    int n_experts_, latent_, hidden_;
    f32 clamp_;
    size_t rec_bytes_;
    std::vector<std::vector<ExpertLoc>> locs_;         // [moe_ord] filled on first use
    // host LRU
    std::mutex mu_;
    std::list<int> lru_;                               // most recent first
    struct Ent { Rec rec; std::list<int>::iterator it; };
    std::unordered_map<int, Ent> cache_;
    // VRAM placement
    std::unordered_map<int, int> slot_of_;             // gid -> slot
    int next_slot_ = 0;
    // pending CPU work of the current block
    struct Pend { int gid; f32 w; int rank; int tok = 0; };
    std::vector<Pend> pend_;
    int batch_k_ = 0;
    std::vector<std::vector<f32>> y_, h_;              // per pending pair: output [latent]; per thread: scratch [hidden]
    // statistics
    u64 n_cpu_ = 0, n_gpu_ = 0, n_read_ = 0, n_hit_ = 0, n_upload_ = 0, tokens_ = 0;
    double t_read_ = 0, t_eval_ = 0, t_upload_ = 0;    // seconds (t_read_ summed over threads)
};

} // namespace nc
