// replay.h — ReplayProvider: a measurement tool, not a production provider.
//
// It wraps another ExpertProvider. In RECORD mode every call is forwarded and what the inner provider answered is kept
// (the GPU pairs returned by begin(), the z_cpu returned by finish()). In REPLAY mode, over the SAME token sequence
// from a reset engine, the calls are answered from the recording: begin() costs a copy of at most top_k pairs and
// finish() a copy of latent floats, so the engine runs exactly its normal schedule (same GPU pairs, same sync B
// uploads) with a CPU expert time of ~0. The time per token of a replayed pass is therefore the floor the engine
// itself imposes on any provider: everything except the CPU experts.
// (With a slow provider "total - provider.finish" is NOT that floor: the queued mixer and shared expert run on the GPU
// while finish() computes, so their cost hides inside the finish time.)
//
// Replay dies if the sequence of calls differs from the recording (other MoE ordinal or expert ids); the largest
// deviation of the routing weights from the recorded ones is kept as a statistic (0 for a deterministic engine).
#pragma once
#include <algorithm>

#include "provider.h"

namespace nc {

class ReplayProvider : public ExpertProvider {
  public:
    ReplayProvider(ExpertProvider* inner, int top_k, int latent) : inner_(inner), k_(top_k), latent_(latent) {
        if (!inner || top_k < 1 || latent < 1) die("ReplayProvider: bad arguments");
    }
    void start_record() { calls_.clear(); cur_ = 0; replay_ = false; pending_ = false; max_dw_ = 0; replayed_ = 0; }
    void start_replay() { cur_ = 0; replay_ = true; pending_ = false; }
    bool replaying() const { return replay_; }
    size_t recorded_calls() const { return calls_.size(); }
    u64 replayed_calls() const { return replayed_; }
    f32 max_weight_deviation() const { return max_dw_; }

    void begin(int moe_ord, const int* ids, const f32* weights, int k, std::vector<int>& gpu_slots, std::vector<f32>& gpu_weights) override {
        if (k != k_) die("ReplayProvider::begin: k = %d, expected %d", k, k_);
        if (pending_) die("ReplayProvider::begin: finish() was not called for the previous block");
        if (!replay_) {
            inner_->begin(moe_ord, ids, weights, k, gpu_slots, gpu_weights);
            Call c;
            c.ord = moe_ord;
            c.ids.assign(ids, ids + k);
            c.w.assign(weights, weights + k);
            c.gpu_slots = gpu_slots;
            c.gpu_weights = gpu_weights;
            c.cpu = inner_->has_cpu_work();
            calls_.push_back(std::move(c));
            cur_ = calls_.size();
            pending_ = calls_.back().cpu;
            return;
        }
        if (cur_ >= calls_.size()) die("ReplayProvider: the replayed pass is longer than the recording (%zu block evaluations)", calls_.size());
        const Call& c = calls_[cur_++];
        if (c.ord != moe_ord) die("ReplayProvider: call %zu is for MoE ordinal %d, the recording has %d", cur_ - 1, moe_ord, c.ord);
        for (int i = 0; i < k; i++) {
            if (c.ids[(size_t)i] != ids[i])
                die("ReplayProvider: call %zu (MoE ordinal %d): expert ids differ from the recording (rank %d: %d vs %d) — not the same token sequence",
                    cur_ - 1, moe_ord, i, ids[i], c.ids[(size_t)i]);
            max_dw_ = std::max(max_dw_, std::fabs(weights[i] - c.w[(size_t)i]));
        }
        gpu_slots = c.gpu_slots;
        gpu_weights = c.gpu_weights;
        pending_ = c.cpu;
        replayed_++;
    }
    // rank-order interface: recorded and replayed like begin / finish (the CPU rows of y are kept)
    bool ranked() const override { return inner_->ranked(); }
    void begin_ranked(int moe_ord, const int* ids, int k, std::vector<int>& gpu_slots, std::vector<int>& gpu_ranks) override {
        if (k != k_) die("ReplayProvider::begin_ranked: k = %d, expected %d", k, k_);
        if (pending_) die("ReplayProvider::begin_ranked: finish_y() was not called for the previous block");
        if (!replay_) {
            inner_->begin_ranked(moe_ord, ids, k, gpu_slots, gpu_ranks);
            Call c;
            c.ord = moe_ord;
            c.ids.assign(ids, ids + k);
            c.gpu_slots = gpu_slots;
            c.gpu_ranks = gpu_ranks;
            c.cpu = inner_->has_cpu_work();
            calls_.push_back(std::move(c));
            cur_ = calls_.size();
            pending_ = calls_.back().cpu;
            return;
        }
        if (cur_ >= calls_.size()) die("ReplayProvider: the replayed pass is longer than the recording (%zu block evaluations)", calls_.size());
        const Call& c = calls_[cur_++];
        if (c.ord != moe_ord) die("ReplayProvider: call %zu is for MoE ordinal %d, the recording has %d", cur_ - 1, moe_ord, c.ord);
        for (int i = 0; i < k; i++)
            if (c.ids[(size_t)i] != ids[i])
                die("ReplayProvider: call %zu (MoE ordinal %d): expert ids differ from the recording (rank %d: %d vs %d) — not the same token sequence",
                    cur_ - 1, moe_ord, i, ids[i], c.ids[(size_t)i]);
        gpu_slots = c.gpu_slots;
        gpu_ranks = c.gpu_ranks;
        pending_ = c.cpu;
        replayed_++;
    }
    void finish_y(const f32* r, f32* y) override {
        if (cur_ == 0) die("ReplayProvider::finish_y before begin_ranked");
        Call& c = calls_[cur_ - 1];
        const size_t n = (size_t)k_ * (size_t)latent_;
        if (!replay_) {
            inner_->finish_y(r, y);
            c.z.assign(y, y + n);          // the GPU rows are garbage here and are never read back
        } else {
            if (c.z.size() != n) die("ReplayProvider: finish_y() was not called at this point of the recording");
            std::vector<u8> gpu((size_t)k_, 0);
            for (int q : c.gpu_ranks) gpu[(size_t)q] = 1;
            for (int i = 0; i < k_; i++)
                if (!gpu[(size_t)i]) memcpy(y + (size_t)i * latent_, c.z.data() + (size_t)i * latent_, (size_t)latent_ * sizeof(f32));
        }
        pending_ = false;
    }
    void finish(const f32* r, f32* z_cpu) override {
        if (cur_ == 0) die("ReplayProvider::finish before begin");
        Call& c = calls_[cur_ - 1];
        if (!replay_) {
            inner_->finish(r, z_cpu);
            c.z.assign(z_cpu, z_cpu + latent_);
        } else {
            if (c.z.empty()) die("ReplayProvider: finish() was not called at this point of the recording");
            memcpy(z_cpu, c.z.data(), (size_t)latent_ * sizeof(f32));
        }
        pending_ = false;
    }
    bool begin_no_wait() const override { return inner_->begin_no_wait(); }
    bool has_cpu_work() const override { return pending_; }
    void prefetch(int moe_ord, const int* ids, int n) override { if (!replay_) inner_->prefetch(moe_ord, ids, n); }   // a replayed pass has nothing to load
    // a replayed pass keeps the lookahead of the engine running, so that the floor it measures includes that cost
    bool wants_prefetch() const override { return replay_ || inner_->wants_prefetch(); }
    void end_token() override { if (!replay_) inner_->end_token(); }
    // Engine::reset() reaches the provider through this wrapper: forward it (not forwarding it means that under
    // bench --replay the tier manager never closed a conversation and never looked at the slots a regrow had freed)
    void sequence_reset() override { inner_->sequence_reset(); }
    std::string stats_line() const override {
        return std::string(replay_ ? "[figures of the recorded pass] " : "") + inner_->stats_line() +
               strf("\nreplay provider: %zu block evaluations recorded, %llu replayed, max |weight - recorded weight| %.3g", calls_.size(),
                    (unsigned long long)replayed_, (double)max_dw_);
    }

  private:
    struct Call {
        int ord = -1;
        bool cpu = false;
        std::vector<int> ids, gpu_slots, gpu_ranks;
        std::vector<f32> w, gpu_weights, z;
    };
    ExpertProvider* inner_;
    int k_, latent_;
    std::vector<Call> calls_;
    size_t cur_ = 0;
    bool replay_ = false, pending_ = false;
    f32 max_dw_ = 0;
    u64 replayed_ = 0;
};

} // namespace nc
