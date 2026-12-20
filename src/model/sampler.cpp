// sampler.cpp — see sampler.h.
#include "sampler.h"

#include <immintrin.h>

#include <algorithm>

namespace nc {

static u64 splitmix64(u64& x) {
    u64 z = (x += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
void Rng::reseed(u64 seed) {
    u64 x = seed;
    for (int i = 0; i < 4; i++) s[i] = splitmix64(x);
}
static inline u64 rotl(u64 x, int k) { return (x << k) | (x >> (64 - k)); }
u64 Rng::next() {
    const u64 result = rotl(s[1] * 5, 7) * 9;
    const u64 t = s[1] << 17;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = rotl(s[3], 45);
    return result;
}

Sampler::Sampler(const SamplerParams& p) : p_(p), rng_(p.seed) {
    if (!(p.temperature >= 0.0f)) die("sampler: temperature %g must be >= 0", (double)p.temperature);
    if (!(p.min_p >= 0.0f && p.min_p <= 1.0f)) die("sampler: min_p %g outside [0, 1]", (double)p.min_p);
    if (!(p.top_p > 0.0f && p.top_p <= 1.0f)) die("sampler: top_p %g outside (0, 1]", (double)p.top_p);
    if (p.top_k < 0) die("sampler: top_k %d must be >= 0", p.top_k);
}

int Sampler::argmax(const f32* x, int n) {
    // pass 1: the maximum (MAXPS returns its second operand when the first is NaN, so NaN never enters)
    __m512 m = _mm512_set1_ps(-INFINITY);
    int i = 0;
    for (; i + 16 <= n; i += 16) m = _mm512_max_ps(_mm512_loadu_ps(x + i), m);
    f32 mx = _mm512_reduce_max_ps(m);
    for (; i < n; i++) if (x[i] > mx) mx = x[i];
    // the first index that holds it
    const __m512 vm = _mm512_set1_ps(mx);
    for (i = 0; i + 16 <= n; i += 16) {
        __mmask16 k = _mm512_cmp_ps_mask(_mm512_loadu_ps(x + i), vm, _CMP_EQ_OQ);
        if (k) return i + (int)__builtin_ctz((unsigned)k);
    }
    for (; i < n; i++) if (x[i] == mx) return i;
    return -1;      // every logit is NaN
}

void Sampler::filter(const f32* logits, int n, std::vector<int>& ids, std::vector<double>& probs) {
    ids.clear();
    probs.clear();
    if (n < 1) die("sampler: empty logits");
    const int am = argmax(logits, n);
    if (am < 0) die("sampler: all %d logits are NaN", n);
    const f32 T = p_.temperature;
    if (T == 0.0f) {
        ids.push_back(am);
        probs.push_back(1.0);
        return;
    }
    if (logits[am] == -INFINITY) die("sampler: no finite logit");
    if (logits[am] == INFINITY) {       // +inf logits: the distribution is uniform over them
        for (int i = 0; i < n; i++) if (logits[i] == INFINITY) ids.push_back(i);
        probs.assign(ids.size(), 1.0 / (double)ids.size());
        return;
    }
    // temperature + min_p in one pass. Division by T > 0 is monotonic, so max(l / T) = max(l) / T exactly.
    const bool scale = T != 1.0f;
    const f32 lmax = scale ? logits[am] / T : logits[am];
    if (!std::isfinite(lmax) || lmax - lmax != 0.0f) {
        // logit / T overflowed (a tiny temperature): the limit distribution is uniform over the maxima of the raw logits
        for (int i = 0; i < n; i++) if (logits[i] == logits[am]) ids.push_back(i);
        probs.assign(ids.size(), 1.0 / (double)ids.size());
        return;
    }
    const bool use_minp = p_.min_p > 0.0f;
    const f32 thr = use_minp ? lmax + std::log(p_.min_p) : -INFINITY;
    l_.clear();
    // keep iff v >= thr (false for NaN; thr = -inf without min_p) and v > -inf (probability 0 otherwise)
    {
        const __m512 vT = _mm512_set1_ps(T), vthr = _mm512_set1_ps(thr), vninf = _mm512_set1_ps(-INFINITY);
        alignas(64) f32 tmp[16];
        int i = 0;
        for (; i + 16 <= n; i += 16) {
            __m512 v = _mm512_loadu_ps(logits + i);
            if (scale) v = _mm512_div_ps(v, vT);
            __mmask16 k = _mm512_cmp_ps_mask(v, vthr, _CMP_GE_OQ) & _mm512_cmp_ps_mask(v, vninf, _CMP_GT_OQ);
            if (!k) continue;
            _mm512_store_ps(tmp, v);
            for (unsigned kk = k; kk; kk &= kk - 1) {
                int j = __builtin_ctz(kk);
                ids.push_back(i + j);
                l_.push_back(tmp[j]);
            }
        }
        for (; i < n; i++) {
            f32 v = scale ? logits[i] / T : logits[i];
            if (!(v >= thr) || !(v > -INFINITY)) continue;
            ids.push_back(i);
            l_.push_back(v);
        }
    }
    tail_(lmax, ids, probs);
}

// top_k / top_p on the survivors (ids ascending, l_ = their scaled logits), then the normalised probabilities.
void Sampler::tail_(f32 lmax, std::vector<int>& ids, std::vector<double>& probs) {
    int m = (int)ids.size();
    // top_k / top_p work on the survivors in descending order (ties: lower id first)
    const bool use_k = p_.top_k > 0 && p_.top_k < m;
    const bool use_p = p_.top_p < 1.0f;
    if (use_k || use_p) {
        order_.resize((size_t)m);
        for (int i = 0; i < m; i++) order_[(size_t)i] = i;
        auto before = [&](int a, int b) { return l_[(size_t)a] > l_[(size_t)b] || (l_[(size_t)a] == l_[(size_t)b] && ids[(size_t)a] < ids[(size_t)b]); };
        int keep = m;
        if (use_k) {
            keep = p_.top_k;
            std::partial_sort(order_.begin(), order_.begin() + keep, order_.end(), before);
        } else {
            std::sort(order_.begin(), order_.end(), before);
        }
        if (use_p) {
            double tot = 0.0;
            for (int i = 0; i < keep; i++) tot += std::exp((double)l_[(size_t)order_[(size_t)i]] - (double)lmax);
            double cum = 0.0;
            int j = 0;
            for (; j < keep; j++) {
                if (j > 0 && !(cum / tot < (double)p_.top_p)) break;
                cum += std::exp((double)l_[(size_t)order_[(size_t)j]] - (double)lmax);
            }
            keep = j;
        }
        order_.resize((size_t)keep);
        std::sort(order_.begin(), order_.end());      // back to ascending id order (ids is ascending in the survivor index)
        ids_.clear();
        for (int i = 0; i < keep; i++) {
            ids_.push_back(ids[(size_t)order_[(size_t)i]]);
            l_[(size_t)i] = l_[(size_t)order_[(size_t)i]];    // order_[i] >= i: in-place compaction is safe
        }
        ids.assign(ids_.begin(), ids_.end());
        m = keep;
    }
    probs.resize((size_t)m);
    double tot = 0.0;
    for (int i = 0; i < m; i++) { probs[(size_t)i] = std::exp((double)l_[(size_t)i] - (double)lmax); tot += probs[(size_t)i]; }
    for (int i = 0; i < m; i++) probs[(size_t)i] /= tot;
}

bool Sampler::cand_delta(f32* delta) const {
    if (p_.temperature == 0.0f) { *delta = 0.0f; return true; }
    if (!(p_.min_p > 0.0f)) return false;              // every finite logit survives min_p: the whole row is needed
    *delta = (f32)((double)p_.temperature * std::log((double)p_.min_p));
    return *delta <= 0.0f && std::isfinite(*delta);
}

// Exactly filter() on a row whose every logit that filter() could keep is in the candidate list (ascending ids, raw
// values) and whose maximum over the non-NaN values is maxv. Returns false (nothing changed) when the candidates
// cannot decide: then the caller must use the full row.
bool Sampler::filter_cands(const int* cid, const f32* cval, int m, f32 maxv, std::vector<int>& ids, std::vector<double>& probs) {
    if (m < 1 || !std::isfinite(maxv)) return false;              // +-inf maximum or all NaN: the full path decides
    int am = -1;
    for (int i = 0; i < m; i++) if (cval[i] == maxv) { am = cid[i]; break; }   // argmax: the lowest id holding the maximum
    if (am < 0) return false;                                     // inconsistent candidates: never trust them
    ids.clear();
    probs.clear();
    const f32 T = p_.temperature;
    if (T == 0.0f) {
        ids.push_back(am);
        probs.push_back(1.0);
        return true;
    }
    const bool scale = T != 1.0f;
    const f32 lmax = scale ? maxv / T : maxv;
    if (!std::isfinite(lmax) || lmax - lmax != 0.0f) {          // as filter(): uniform over the maxima of the raw logits
        for (int i = 0; i < m; i++) if (cval[i] == maxv) ids.push_back(cid[i]);
        probs.assign(ids.size(), 1.0 / (double)ids.size());
        return true;
    }
    if (!(p_.min_p > 0.0f)) return false;
    const f32 thr = lmax + std::log(p_.min_p);
    l_.clear();
    for (int i = 0; i < m; i++) {
        const f32 v = scale ? cval[i] / T : cval[i];
        if (!(v >= thr) || !(v > -INFINITY)) continue;
        ids.push_back(cid[i]);
        l_.push_back(v);
    }
    tail_(lmax, ids, probs);
    return true;
}

int Sampler::sample_cands(const int* cid, const f32* cval, int m, f32 maxv) {
    if (!filter_cands(cid, cval, m, maxv, out_ids_, probs_)) return -1;
    if (p_.temperature == 0.0f) return out_ids_[0];               // greedy consumes no random number (as sample())
    return pick(out_ids_, probs_, rng_.uniform());
}

int Sampler::pick(const std::vector<int>& ids, const std::vector<double>& probs, double u) {
    double cum = 0.0;
    for (size_t i = 0; i < ids.size(); i++) {
        cum += probs[i];
        if (u < cum) return ids[i];
    }
    return ids.back();          // rounding: u is above the accumulated total (< 1 by a few ulps)
}

int Sampler::sample(const f32* logits, int n) {
    if (p_.temperature == 0.0f) {
        int am = argmax(logits, n);
        if (am < 0) die("sampler: all %d logits are NaN", n);
        return am;
    }
    filter(logits, n, out_ids_, probs_);
    return pick(out_ids_, probs_, rng_.uniform());
}

} // namespace nc
