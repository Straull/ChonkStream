// scan.h - choosing experts by their use without looking at each one (tier.cpp: read_back, promote_async, take_ram_slots).
//
// The policy asks for "the most used expert on the SSD" and "the least used one in the RAM that may leave". The tables are indexed by
// expert, a use is at v[g], and one pass in that order reads memory front to back. It leaves, for every block of 64 experts, the
// largest key of the experts in tier `a` and the smallest of those in tier `b`; a question then opens only the blocks that can hold
// the answer. A key is v[g], or v[g] * w[ordinal of g].
//
// Ties are part of the policy (they decide which expert moves): the largest key of a tier: the lowest expert id; the smallest key and
// the best few: the lowest SLOT, as loops over the slots chose. tests/t_tier.cpp compares every answer with those loops.
#pragma once
#include "../common/base.h"

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

#include <immintrin.h>

namespace nc::tierscan {

class Scan {
  public:
    // the pass. v, w (null: 1), tier and slot must stay where they are while questions are asked
    void run(const f32* v, const f32* w, const u8* tier, const i32* slot, int n_ord, int n_exp, u8 a, u8 b) {
        v_ = v; w_ = w; tier_ = tier; slot_ = slot; n_exp_ = n_exp; a_ = a; b_ = b;
        per_ = (n_exp + BLOCK - 1) / BLOCK;
        hi_.resize((size_t)n_ord * (size_t)per_);
        lo_.resize(hi_.size());
        for (int k = 0; k < (int)hi_.size(); k++) bound(k);
    }
    // the tier of g has changed
    void changed(int g) { bound(g / n_exp_ * per_ + g % n_exp_ / BLOCK); }

    f32 key(int g) const { return w_ ? v_[g] * w_[g / n_exp_] : v_[g]; }

    // tier a: the largest key above `above`, the lowest id among equals; -1: none
    int largest(f32 above) const {
        int at = -1;
        for (int k = 0; k < (int)hi_.size(); k++) if (hi_[(size_t)k] > above) { above = hi_[(size_t)k]; at = k; }
        if (at < 0) return -1;
        int g = first(at);
        while (tier_[g] != a_ || key(g) != above) g++;
        return g;
    }
    // tier b: the smallest key among the experts in slots under `end` for which ok(g, slot), the lowest slot among equals; -1: none
    template <class F> int smallest(int end, F ok) const {
        int best = -1, bs = 0;
        f32 bk = INFINITY;
        for (int k = 0; k < (int)lo_.size(); k++) {
            if (!(lo_[(size_t)k] <= bk) || lo_[(size_t)k] == INFINITY) continue;
            each(k, b_, end, bk, false, [&](int g) {
                const f32 x = key(g);
                const int s = slot_[g];
                if (best >= 0 && !(x < bk || (x == bk && s < bs))) return;
                if (!ok(g, s)) return;
                best = g; bs = s; bk = x;
            });
        }
        return best;
    }
    // tier a: the n largest keys above `above` for which ok(g, slot), as (key, slot), largest first, the lowest slot among equals
    template <class F> void best(int n, f32 above, std::vector<std::pair<f32, int>>& out, F ok) const {
        out.clear();
        if (n <= 0) return;
        const auto before = [](const std::pair<f32, int>& x, const std::pair<f32, int>& y) { return x.first > y.first || (x.first == y.first && x.second < y.second); };
        for (int k = 0; k < (int)hi_.size(); k++) {
            const bool full = (int)out.size() == n;
            if (!(hi_[(size_t)k] > above) || (full && hi_[(size_t)k] < out.back().first)) continue;
            each(k, a_, 0x7FFFFFFF, full ? out.back().first : above, true, [&](int g) {
                const std::pair<f32, int> x(key(g), slot_[g]);
                if (!(x.first > above) || ((int)out.size() == n && !before(x, out.back())) || !ok(g, x.second)) return;
                out.insert(std::upper_bound(out.begin(), out.end(), x, before), x);
                if ((int)out.size() > n) out.pop_back();
            });
        }
    }

  private:
    static constexpr int BLOCK = 64;
    int first(int k) const { return k / per_ * n_exp_ + k % per_ * BLOCK; }
    int count(int k) const { return std::min(BLOCK, n_exp_ - k % per_ * BLOCK); }
    // 8 tiers as 8 masks: tier == t
    static __m256i in(const u8* tier, __m256i t) { return _mm256_cmpeq_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)tier)), t); }
    void bound(int k) {
        const int g0 = first(k), n = count(k);
        const f32 w = w_ ? w_[k / per_] : 1.0f;
        const __m256 wv = _mm256_set1_ps(w), inf = _mm256_set1_ps(INFINITY), ninf = _mm256_set1_ps(-INFINITY);
        const __m256i ta = _mm256_set1_epi32(a_), tb = _mm256_set1_epi32(b_);
        __m256 h = ninf, l = inf;
        int e = 0;
        for (; e + 8 <= n; e += 8) {
            const __m256 x = _mm256_mul_ps(_mm256_loadu_ps(v_ + g0 + e), wv);          // (times 1: the same bits)
            const u8* t = tier_ + g0 + e;
            h = _mm256_max_ps(h, _mm256_blendv_ps(ninf, x, _mm256_castsi256_ps(in(t, ta))));
            l = _mm256_min_ps(l, _mm256_blendv_ps(inf, x, _mm256_castsi256_ps(in(t, tb))));
        }
        alignas(32) f32 hs[8], ls[8];
        _mm256_store_ps(hs, h);
        _mm256_store_ps(ls, l);
        f32 hh = *std::max_element(hs, hs + 8), ll = *std::min_element(ls, ls + 8);
        for (; e < n; e++) {
            const f32 x = v_[g0 + e] * w;
            if (tier_[g0 + e] == a_) hh = std::max(hh, x);
            if (tier_[g0 + e] == b_) ll = std::min(ll, x);
        }
        hi_[(size_t)k] = hh;
        lo_[(size_t)k] = ll;
    }
    // f(g) for the experts of block k in tier t, in a slot under `end`, with a key >= cut (above) or <= cut
    template <class F> void each(int k, u8 t, int end, f32 cut, bool above, F f) const {
        const int g0 = first(k), n = count(k);
        const __m256 wv = _mm256_set1_ps(w_ ? w_[k / per_] : 1.0f), c = _mm256_set1_ps(cut);
        const __m256i tt = _mm256_set1_epi32(t), se = _mm256_set1_epi32(end);
        int e = 0;
        for (; e + 8 <= n; e += 8) {
            const __m256 x = _mm256_mul_ps(_mm256_loadu_ps(v_ + g0 + e), wv);
            const __m256 q = above ? _mm256_cmp_ps(x, c, _CMP_GE_OQ) : _mm256_cmp_ps(x, c, _CMP_LE_OQ);
            const __m256i s = _mm256_cmpgt_epi32(se, _mm256_loadu_si256((const __m256i*)(slot_ + g0 + e)));
            unsigned m = (unsigned)_mm256_movemask_ps(_mm256_and_ps(q, _mm256_castsi256_ps(_mm256_and_si256(s, in(tier_ + g0 + e, tt)))));
            for (; m; m &= m - 1) f(g0 + e + (int)_tzcnt_u32(m));
        }
        for (; e < n; e++)
            if (tier_[g0 + e] == t && slot_[g0 + e] < end) f(g0 + e);
    }
    const f32 *v_ = nullptr, *w_ = nullptr;
    const u8* tier_ = nullptr;
    const i32* slot_ = nullptr;
    int n_exp_ = 0, per_ = 0;
    u8 a_ = 0, b_ = 0;
    std::vector<f32> hi_, lo_;
};

} // namespace nc::tierscan
