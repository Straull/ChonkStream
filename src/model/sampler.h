// sampler.h — token sampling (spec 06 §7.2): temperature -> min_p -> top_k -> top_p -> categorical draw.
//
//   temperature == 0 : greedy argmax, the LOWEST id among equal maxima; every other parameter is inert.
//   otherwise        : l_i = logit_i / T (fp32; untouched when T == 1)
//                      min_p > 0 : remove token i iff l_i < max(l) + ln(min_p)   (strict '<', fp32 threshold)
//                      top_k > 0 : keep the top_k largest l_i of the survivors (ties: lower id first)
//                      top_p < 1 : in descending order (ties: lower id first) keep a token iff the probability mass
//                                  of the tokens before it is < top_p (softmax over the survivors of the previous
//                                  stages; the first token is always kept)
//                      draw from the softmax of what is left (inverse CDF in ascending id order, double precision).
// NaN logits never win and never survive a filter. One max pass over the vocabulary, one filter pass, then all work
// is on the survivors only.
#pragma once
#include <utility>
#include <vector>

#include "../common/base.h"

namespace nc {

struct SamplerParams {
    f32 temperature = 1.0f;
    f32 min_p = 0.005f;      // 0 disables
    int top_k = 0;           // 0 disables
    f32 top_p = 1.0f;        // 1 disables
    u64 seed = 0;
};

// Opt-in logit adjustments of the server (presence / frequency penalties, logit_bias). Applied by Sampler::adjust to a
// COPY of the raw logits before the chain above: l_i += bias_i - presence * [c_i > 0] - frequency * c_i, where c_i is the
// number of times id i was generated in this request. A bias of -100 or less bans the token (-inf). With neutral values
// (active() false) nothing is applied and the caller keeps the unadjusted 1.1.0 path (GPU candidates allowed).
struct LogitAdjust {
    float presence = 0, frequency = 0;
    std::vector<std::pair<int, float>> bias;      // (token id, bias); ids outside [0, n) are ignored by adjust()
    bool active() const {
        if (presence != 0.0f || frequency != 0.0f) return true;
        for (const auto& b : bias) if (b.second != 0.0f) return true;
        return false;
    }
};

struct Rng {                 // xoshiro256** seeded through splitmix64
    u64 s[4];
    explicit Rng(u64 seed = 0) { reseed(seed); }
    void reseed(u64 seed);
    u64 next();
    double uniform() { return (double)(next() >> 11) * (1.0 / 9007199254740992.0); }   // [0, 1), 53 bits
};

class Sampler {
  public:
    explicit Sampler(const SamplerParams& p);
    const SamplerParams& params() const { return p_; }
    void reseed(u64 seed) { rng_.reseed(seed); }
    // the generator state, for session save / restore (src/model/session.h SessionMeta::rng): a sampler whose state
    // was set from another's continues its random draws exactly.
    const Rng& rng() const { return rng_; }
    void set_rng(const u64 s[4]) { for (int i = 0; i < 4; i++) rng_.s[i] = s[i]; }

    // The surviving tokens in ascending id order with their normalised probabilities (sum = 1).
    // Greedy (temperature == 0): one entry, the argmax, with probability 1.
    void filter(const f32* logits, int n, std::vector<int>& ids, std::vector<double>& probs);
    // filter() + one draw. Greedy consumes no random number.
    int sample(const f32* logits, int n);
    // The token selected by filter()'s distribution for a given u in [0, 1): the first id (ascending) whose cumulative
    // probability exceeds u.
    static int pick(const std::vector<int>& ids, const std::vector<double>& probs, double u);

    static int argmax(const f32* logits, int n);      // lowest id among equal maxima; NaN never wins; -1 if all NaN

    // LogitAdjust (see above) on row[0, n) in place. counts: [n] or empty (no penalties). Does not draw.
    void adjust(f32* row, int n, const LogitAdjust& a, const std::vector<int>& counts) const;

    // ---- sampling from GPU candidates (gpu::logits_cand in src/gpu/small.h, Engine::step_cands).
    // cand_delta: the delta (<= 0) to pass to gpu::logits_cand so that its candidates contain every token filter() can
    // keep (temperature 0: 0; else temperature * ln(min_p), the GPU adds a relative slack); false when this parameter
    // set needs the whole row (min_p == 0 with temperature > 0).
    bool cand_delta(f32* delta) const;
    // The same survivors / probabilities as filter() (bit for bit), and sample_cands the same token AND the same random
    // draw as sample(), given every candidate (ascending ids, RAW logit values) of a row whose maximum over the non-NaN
    // values is maxv, provided the candidate set contains every id filter() would keep. Return false / -1 WITHOUT
    // drawing (nothing consumed) when the candidates cannot decide (maxv not finite, maxv not among them, min_p == 0):
    // the caller must then use the full row with filter() / sample().
    bool filter_cands(const int* ids, const f32* vals, int m, f32 maxv, std::vector<int>& out_ids, std::vector<double>& probs);
    int sample_cands(const int* ids, const f32* vals, int m, f32 maxv);

  private:
    void tail_(f32 lmax, std::vector<int>& ids, std::vector<double>& probs);   // top_k / top_p / softmax on the survivors (l_)
    SamplerParams p_;
    Rng rng_;
    std::vector<int> ids_, order_, out_ids_;      // ids_ / order_ / l_: scratch of filter()
    std::vector<f32> l_;
    std::vector<double> probs_;
};

} // namespace nc
