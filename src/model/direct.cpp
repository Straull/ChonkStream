// direct.cpp — DirectProvider and the plain CPU expert kernel (see direct.h).
#include "direct.h"
#include "../cpu/canon.h"

#include <immintrin.h>

#include <atomic>
#include <thread>

namespace nc {

namespace {
struct RecView {
    const u8 *c1, *s1, *c2, *s2;      // w1 codes [F][L/2], w1 scales [F][L/32], w2 codes [L][F/2], w2 scales [L][F/32]
    RecView(const u8* rec, int L, int F) {
        c1 = rec;
        s1 = c1 + (size_t)F * (size_t)(L / 2);
        c2 = s1 + (size_t)F * (size_t)(L / 32);
        s2 = c2 + (size_t)L * (size_t)(F / 2);
    }
};

void check_dims(int L, int F, f32 clamp) {
    if (L <= 0 || F <= 0 || L % 32 || F % 32) die("expert_eval: latent %d / hidden %d must be positive multiples of 32", L, F);
    if (!(clamp > 0)) die("expert_eval: clamp must be > 0");
}

void check_scales(const u8* s, size_t n) {
    for (size_t i = 0; i < n; i++)
        if (s[i] == 255) die("expert record: E8M0 scale byte 255 (NaN in the reference decode)");
}

// y[r] = sum_c W[r][c] x[c], W packed MXFP4 [rows][cols]; xe / xo = the even / odd columns of x (cols/2 each).
void mv_mxfp4_avx512(const u8* codes, const u8* scales, int rows, int cols, const f32* xe, const f32* xo, f32* y) {
    static f32 scale_tab[256];
    static std::once_flag once;
    std::call_once(once, [] { for (int b = 0; b < 256; b++) scale_tab[b] = e8m0_to_f32((u8)b); });
    const __m512 tab = _mm512_setr_ps(0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f);
    const __m512i m15 = _mm512_set1_epi32(15);
    const int nb = cols / 32;
    for (int r = 0; r < rows; r++) {
        const u8* c = codes + (size_t)r * (size_t)(cols / 2);
        const u8* s = scales + (size_t)r * (size_t)nb;
        __m512 tot = _mm512_setzero_ps();
        for (int b = 0; b < nb; b++) {
            __m512i v = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(c + (size_t)b * 16)));
            __m512 lo = _mm512_permutexvar_ps(_mm512_and_si512(v, m15), tab);       // even columns (low nibbles)
            __m512 hi = _mm512_permutexvar_ps(_mm512_srli_epi32(v, 4), tab);        // odd columns (high nibbles)
            __m512 a = _mm512_mul_ps(lo, _mm512_loadu_ps(xe + (size_t)b * 16));
            a = _mm512_fmadd_ps(hi, _mm512_loadu_ps(xo + (size_t)b * 16), a);
            tot = _mm512_fmadd_ps(a, _mm512_set1_ps(scale_tab[s[b]]), tot);
        }
        y[r] = _mm512_reduce_add_ps(tot);
    }
}

void split_even_odd(const f32* x, int n, std::vector<f32>& xe, std::vector<f32>& xo) {
    xe.resize((size_t)n / 2);
    xo.resize((size_t)n / 2);
    for (int i = 0; i < n / 2; i++) { xe[(size_t)i] = x[2 * i]; xo[(size_t)i] = x[2 * i + 1]; }
}
} // namespace

void expert_eval_scalar(const u8* rec, int L, int F, f32 clamp, const f32* r, f32* h, f32* z) {
    check_dims(L, F, clamp);
    RecView v(rec, L, F);
    check_scales(v.s1, (size_t)F * (size_t)(L / 32));
    check_scales(v.s2, (size_t)L * (size_t)(F / 32));
    for (int i = 0; i < F; i++) {
        const u8* codes = v.c1 + (size_t)i * (size_t)(L / 2);
        const u8* scales = v.s1 + (size_t)i * (size_t)(L / 32);
        f32 acc = 0.0f;
        for (int c = 0; c < L; c++) acc += mxfp4_weight(codes, scales, (size_t)c) * r[c];
        h[i] = clamped_relu2(acc, clamp);
    }
    for (int j = 0; j < L; j++) {
        const u8* codes = v.c2 + (size_t)j * (size_t)(F / 2);
        const u8* scales = v.s2 + (size_t)j * (size_t)(F / 32);
        f32 acc = 0.0f;
        for (int i = 0; i < F; i++) acc += mxfp4_weight(codes, scales, (size_t)i) * h[i];
        z[j] = acc;
    }
}

void expert_eval(const u8* rec, int L, int F, f32 clamp, const f32* r, f32* h, f32* z) {
    check_dims(L, F, clamp);
    RecView v(rec, L, F);
    check_scales(v.s1, (size_t)F * (size_t)(L / 32));
    check_scales(v.s2, (size_t)L * (size_t)(F / 32));
    thread_local std::vector<f32> xe, xo;
    split_even_odd(r, L, xe, xo);
    mv_mxfp4_avx512(v.c1, v.s1, F, L, xe.data(), xo.data(), h);
    for (int i = 0; i < F; i++) h[i] = clamped_relu2(h[i], clamp);
    split_even_odd(h, F, xe, xo);
    mv_mxfp4_avx512(v.c2, v.s2, L, F, xe.data(), xo.data(), z);
}

// ------------------------------------------------------------------------------------------------ DirectProvider
DirectProvider::DirectProvider(const Checkpoint& ck, const DirectOptions& opt, gpu::ExpertSlab* slab)
    : ck_(ck), opt_(opt), slab_(opt.rule == GpuRule::NONE ? nullptr : slab) {
    const ModelConfig& c = ck.cfg;
    if (c.n_moe <= 0) die("DirectProvider: the model has no MoE block");
    n_experts_ = c.n_experts;
    latent_ = c.latent;
    hidden_ = c.exp_hidden;
    clamp_ = c.act_clamp;
    rec_bytes_ = expert_bytes(c);
    check_dims(latent_, hidden_, clamp_);
    if (opt_.cache_records < c.top_k) die("DirectProvider: the LRU must hold at least top_k = %d records (got %d)", c.top_k, opt_.cache_records);
    if (opt_.threads < 1) opt_.threads = 1;
    if (opt.rule != GpuRule::NONE && !slab) die("DirectProvider: a GPU rule needs an expert slab (EngineOptions::vram_slots > 0)");
    if (slab_) {
        if (gpu::slab_record_bytes(slab_) != rec_bytes_)
            die("DirectProvider: slab record size %zu does not match the checkpoint's expert size %zu", gpu::slab_record_bytes(slab_), rec_bytes_);
        if (gpu::slab_top_k(slab_) < c.top_k) die("DirectProvider: slab top_k %d < model top_k %d", gpu::slab_top_k(slab_), c.top_k);
    }
    locs_.resize((size_t)c.n_moe + 1);
    h_.resize((size_t)opt_.threads);
    for (auto& h : h_) h.resize((size_t)hidden_);
}

DirectProvider::~DirectProvider() {}

DirectProvider::Rec DirectProvider::read_record(int gid) {
    int ord = gid / n_experts_, e = gid % n_experts_;
    const ExpertLoc& loc = locs_[(size_t)ord][(size_t)e];
    Rec rec = std::make_shared<std::vector<u8>>(rec_bytes_);
    ck_.read_bytes(loc.shard, loc.offset, rec_bytes_, rec->data());
    return rec;
}

DirectProvider::Rec DirectProvider::fetch(int gid) {
    {
        std::lock_guard<std::mutex> g(mu_);
        auto it = cache_.find(gid);
        if (it != cache_.end()) {
            lru_.splice(lru_.begin(), lru_, it->second.it);
            n_hit_++;
            return it->second.rec;
        }
    }
    Timer t;
    Rec rec = read_record(gid);
    double dt = t.sec();
    std::lock_guard<std::mutex> g(mu_);
    n_read_++;
    t_read_ += dt;
    auto it = cache_.find(gid);
    if (it != cache_.end()) return it->second.rec;      // another thread was faster
    lru_.push_front(gid);
    cache_[gid] = Ent{rec, lru_.begin()};
    while ((int)cache_.size() > opt_.cache_records) {
        cache_.erase(lru_.back());
        lru_.pop_back();
    }
    return rec;
}

void DirectProvider::begin(int moe_ord, const int* ids, const f32* weights, int k, std::vector<int>& gpu_slots, std::vector<f32>& gpu_weights) {
    begin_impl(moe_ord, ids, weights, k, gpu_slots, gpu_weights, nullptr);
}

void DirectProvider::begin_ranked(int moe_ord, const int* ids, int k, std::vector<int>& gpu_slots, std::vector<int>& gpu_ranks) {
    std::vector<f32> ones((size_t)std::max(k, 1), 1.0f), gw;
    gpu_ranks.clear();
    begin_impl(moe_ord, ids, ones.data(), k, gpu_slots, gw, &gpu_ranks);
}

void DirectProvider::begin_impl(int moe_ord, const int* ids, const f32* weights, int k, std::vector<int>& gpu_slots, std::vector<f32>& gpu_weights,
                                std::vector<int>* gpu_ranks) {
    ranked_ = gpu_ranks != nullptr;
    gpu_slots.clear();
    gpu_weights.clear();
    if (!pend_.empty()) die("DirectProvider::begin: finish() was not called for the previous block");
    if (moe_ord < 0 || moe_ord >= (int)locs_.size()) die("DirectProvider::begin: MoE ordinal %d out of range", moe_ord);
    if (locs_[(size_t)moe_ord].empty()) locs_[(size_t)moe_ord] = expert_locs(ck_, moe_ord);
    for (int i = 0; i < k; i++) {
        if (ids[i] < 0 || ids[i] >= n_experts_) die("DirectProvider::begin: expert id %d out of range", ids[i]);
        int gid = moe_ord * n_experts_ + ids[i];
        bool want_gpu = slab_ && (opt_.rule == GpuRule::ALL || (opt_.rule == GpuRule::EVEN && gid % 2 == 0));
        if (want_gpu) {
            int slot = -1;
            auto it = slot_of_.find(gid);
            if (it != slot_of_.end()) slot = it->second;
            else if (next_slot_ < gpu::slab_slots(slab_)) {
                Timer t;
                Rec rec = read_record(gid);
                RecView v(rec->data(), latent_, hidden_);
                check_scales(v.s1, (size_t)hidden_ * (size_t)(latent_ / 32));
                check_scales(v.s2, (size_t)latent_ * (size_t)(hidden_ / 32));
                gpu::slab_upload(slab_, next_slot_, rec->data());
                slot = next_slot_++;
                slot_of_[gid] = slot;
                n_upload_++;
                t_upload_ += t.sec();
            }
            if (slot >= 0) {
                gpu_slots.push_back(slot);
                gpu_weights.push_back(weights[i]);
                if (gpu_ranks) gpu_ranks->push_back(i);
                n_gpu_++;
                continue;
            }
        }
        pend_.push_back(Pend{gid, weights[i], i});
        n_cpu_++;
    }
}

void DirectProvider::finish(const f32* r, f32* z_cpu) {
    if (ranked_) die("DirectProvider::finish: the pending step was opened by begin_ranked(): call finish_y()");
    const int n = (int)pend_.size();
    for (int j = 0; j < latent_; j++) z_cpu[j] = 0.0f;
    if (n == 0) return;
    Timer t;
    if ((int)y_.size() < n) y_.resize((size_t)n);
    for (int i = 0; i < n; i++) y_[(size_t)i].resize((size_t)latent_);
    std::atomic<int> next{0};
    auto work = [&](int th) {
        for (;;) {
            int i = next.fetch_add(1);
            if (i >= n) break;
            Rec rec = fetch(pend_[(size_t)i].gid);
            if (opt_.scalar) expert_eval_scalar(rec->data(), latent_, hidden_, clamp_, r, h_[(size_t)th].data(), y_[(size_t)i].data());
            else expert_eval(rec->data(), latent_, hidden_, clamp_, r, h_[(size_t)th].data(), y_[(size_t)i].data());
        }
    };
    int nt = std::min(opt_.threads, n);
    std::vector<std::thread> pool;
    for (int th = 1; th < nt; th++) pool.emplace_back(work, th);
    work(0);
    for (auto& th : pool) th.join();
    for (int i = 0; i < n; i++) {                       // weighted sum in routing (descending key) order
        const f32 w = pend_[(size_t)i].w;
        const f32* y = y_[(size_t)i].data();
        for (int j = 0; j < latent_; j++) z_cpu[j] += w * y[j];
    }
    pend_.clear();
    t_eval_ += t.sec();
}

void DirectProvider::finish_y(const f32* r, f32* y) {
    if (!ranked_) die("DirectProvider::finish_y: the pending step was opened by begin()");
    const int n = (int)pend_.size();
    if (n == 0) return;
    Timer t;
    std::atomic<int> next{0};
    auto work = [&](int th) {
        for (;;) {
            int i = next.fetch_add(1);
            if (i >= n) break;
            Rec rec = fetch(pend_[(size_t)i].gid);
            canon::eval_canonical(rec->data(), latent_, hidden_, clamp_, r, y + (size_t)pend_[(size_t)i].rank * (size_t)latent_,
                                  h_[(size_t)th].data());
        }
    };
    int nt = std::min(opt_.threads, n);
    std::vector<std::thread> pool;
    for (int th = 1; th < nt; th++) pool.emplace_back(work, th);
    work(0);
    for (auto& th : pool) th.join();
    pend_.clear();
    t_eval_ += t.sec();
}

void DirectProvider::begin_batch_ranked(int moe_ord, const int* ids, int B, int k, std::vector<GpuBatchGroup>& gpu_groups, u32 gpu_masks[4]) {
    if (!pend_.empty()) die("DirectProvider::begin_batch_ranked: finish() was not called for the previous block");
    if (moe_ord < 0 || moe_ord >= (int)locs_.size()) die("DirectProvider::begin_batch_ranked: MoE ordinal %d out of range", moe_ord);
    if (B < 1 || B > 4) die("DirectProvider::begin_batch_ranked: B=%d out of range", B);
    if (locs_[(size_t)moe_ord].empty()) locs_[(size_t)moe_ord] = expert_locs(ck_, moe_ord);
    gpu_groups.clear();
    for (int b = 0; b < 4; b++) gpu_masks[b] = 0;
    ranked_ = true;
    batch_k_ = k;
    for (int b = 0; b < B; b++) {
        for (int i = 0; i < k; i++) {
            const int e = ids[(size_t)b * k + i];
            if (e < 0 || e >= n_experts_) die("DirectProvider::begin_batch_ranked: expert id %d out of range", e);
            const int gid = moe_ord * n_experts_ + e;
            const bool want_gpu = slab_ && (opt_.rule == GpuRule::ALL || (opt_.rule == GpuRule::EVEN && gid % 2 == 0));
            if (want_gpu) {
                int slot = -1;
                auto it = slot_of_.find(gid);
                if (it != slot_of_.end()) slot = it->second;
                else if (next_slot_ < gpu::slab_slots(slab_)) {
                    Timer t;
                    Rec rec = read_record(gid);
                    RecView v(rec->data(), latent_, hidden_);
                    check_scales(v.s1, (size_t)hidden_ * (size_t)(latent_ / 32));
                    check_scales(v.s2, (size_t)latent_ * (size_t)(hidden_ / 32));
                    gpu::slab_upload(slab_, next_slot_, rec->data());
                    slot = next_slot_++;
                    slot_of_[gid] = slot;
                    n_upload_++;
                    t_upload_ += t.sec();
                }
                if (slot >= 0) {
                    bool added = false;
                    for (auto& g : gpu_groups)
                        if (g.slot == slot && g.m < 4) { g.tok[g.m] = b; g.rank[g.m] = i; g.m++; added = true; break; }
                    if (!added) {
                        GpuBatchGroup g{};
                        g.slot = slot; g.m = 1; g.tok[0] = b; g.rank[0] = i;
                        gpu_groups.push_back(g);
                    }
                    gpu_masks[b] |= 1u << i;
                    n_gpu_++;
                    continue;
                }
            }
            pend_.push_back(Pend{gid, 1.0f, i, b});
            n_cpu_++;
        }
    }
}

void DirectProvider::finish_batch_y(const f32* const* rs, int B, f32* y_all) {
    (void)B;
    if (!ranked_) die("DirectProvider::finish_batch_y: not opened by begin_batch_ranked()");
    const int n = (int)pend_.size();
    if (n == 0) return;
    Timer t;
    std::atomic<int> next{0};
    auto work = [&](int th) {
        for (;;) {
            int i = next.fetch_add(1);
            if (i >= n) break;
            const Pend& p = pend_[(size_t)i];
            Rec rec = fetch(p.gid);
            canon::eval_canonical(rec->data(), latent_, hidden_, clamp_, rs[p.tok],
                                  y_all + (size_t)(p.tok * batch_k_ + p.rank) * (size_t)latent_,
                                  h_[(size_t)th].data());
        }
    };
    int nt = std::min(opt_.threads, n);
    std::vector<std::thread> pool;
    for (int th = 1; th < nt; th++) pool.emplace_back(work, th);
    work(0);
    for (auto& th : pool) th.join();
    pend_.clear();
    t_eval_ += t.sec();
}

void DirectProvider::reset_stats() {
    n_cpu_ = n_gpu_ = n_read_ = n_hit_ = n_upload_ = tokens_ = 0;
    t_read_ = t_eval_ = t_upload_ = 0;
}

std::string DirectProvider::stats_line() const {
    double tok = tokens_ ? (double)tokens_ : 1.0;
    return strf("direct provider: %llu CPU pairs, %llu GPU pairs (%.1f / %.1f per token); LRU %zu/%d records, %llu hits, %llu disk reads "
                "(%.2f GB, %.2f s summed over threads); CPU finish %.2f s; VRAM slots %d%s, %llu uploads (%.2f s)",
                (unsigned long long)n_cpu_, (unsigned long long)n_gpu_, (double)n_cpu_ / tok, (double)n_gpu_ / tok, cache_.size(),
                opt_.cache_records, (unsigned long long)n_hit_, (unsigned long long)n_read_, (double)n_read_ * (double)rec_bytes_ / 1e9, t_read_,
                t_eval_, next_slot_, slab_ ? strf("/%d", gpu::slab_slots(slab_)).c_str() : "", (unsigned long long)n_upload_, t_upload_);
}

} // namespace nc
