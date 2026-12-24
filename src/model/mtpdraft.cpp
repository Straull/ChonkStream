// mtpdraft.cpp - see mtpdraft.h
#include "mtpdraft.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <thread>

#include "../gpu/gemm.h"
#include "../gpu/graph.h"
#include "engine.h"
#include "mtpset.h"

namespace nc {

using gpu::dptr;
using gpu::Mat;
static const dptr F = sizeof(f32);

// a checkpoint record (MXFP4: codes and scales of W1 [hidden][latent], then of W2 [latent][hidden]; gpu/expert.h) in 2 bits per weight
static void to_q2(const u8* rec, int L, int H, u8* out, std::vector<f32>& w) {
    static const f32 mag[8] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
    const int dims[2][2] = {{H, L}, {L, H}};
    for (const int* d : dims) {
        const size_t rows = (size_t)d[0], cols = (size_t)d[1];
        const u8* sc = rec + rows * cols / 2;
        w.resize(rows * cols);
        for (size_t b = 0; b < rows * cols / 32; b++) {
            const f32 s = std::ldexp(1.0f, (int)sc[b] - 127);
            f32 v[16];
            for (int i = 0; i < 8; i++) { v[i] = mag[i] * s; v[i + 8] = -v[i]; }
            for (int i = 0; i < 16; i++) { const u8 c = rec[16 * b + (size_t)i]; w[32 * b + 2 * (size_t)i] = v[c & 15]; w[32 * b + 2 * (size_t)i + 1] = v[c >> 4]; }
        }
        gpu::q2_encode(w.data(), d[0], d[1], out);
        rec = sc + rows * cols / 32;
        out += gpu::q2_bytes(d[0], d[1]);
    }
}

MtpDraft::MtpDraft(const Checkpoint& ck, const MtpDraftOptions& o) : ck_(ck), cfg_(ck.cfg), opt_(o) {
    const ModelConfig& c = cfg_;
    if (!c.has_mtp) die("mtp draft: the checkpoint has no MTP block");
    if (opt_.experts < 0 || opt_.experts > c.n_experts) die("mtp draft: %d experts outside 0 .. %d", opt_.experts, c.n_experts);
    if (opt_.bits != 2 && opt_.bits != 4) die("mtp draft: %d bits per expert weight (2 or 4)", opt_.bits);
    if (opt_.window < 8) die("mtp draft: a window of %d pairs", opt_.window);
    if (c.n_experts % 4) die("mtp draft: n_experts = %d must be a multiple of 4", c.n_experts);
    for (int i = 0; i < kRing; i++) { hpos_[i] = -1; hp_[i] = 0; }
    gpu::sync();
    const size_t free0 = gpu::mem_free();
    {
        MtpHost h = load_mtp(ck);
        const BlockHost& b = h.blk;
        lin_ = gpu::mat_upload(h.lin);
        wqkv_ = gpu::mat_upload(b.att.wqkv);
        idx_wq_ = gpu::mat_upload(b.att.idx_wq);
        idx_wkw_ = gpu::mat_upload(b.att.idx_wkw);
        wo_ = gpu::mat_upload(b.att.wo);
        gate_down_ = gpu::mat_upload(b.moe.gate_down);
        up_ = gpu::mat_upload(b.moe.up);
        sw1_ = gpu::mat_upload(b.moe.sw1);
        sw2_ = opt_.ffn1 && b.moe.sw1.kind == MatKind::FP8 && b.moe.sw2.kind == MatKind::FP8 ? gpu::mat_upload_cols(b.moe.sw2) : gpu::mat_upload(b.moe.sw2);
        auto vec = [&](const std::vector<f32>& v, int n) {
            if (v.size() != (size_t)n) die("mtp draft: a vector of %zu values, expected %d", v.size(), n);
            own_.push_back(gpu::upload_new(v));
            return own_.back();
        };
        g_e_ = vec(h.g_e, c.dim); g_h_ = vec(h.g_h, c.dim); g_out_ = vec(h.g_out, c.dim);
        g_mix_ = vec(b.g_mix, c.dim); g_ffn_ = vec(b.g_ffn, c.dim); g_sc_ = vec(b.g_sc, c.dim);
        lnorm_ = vec(b.moe.lnorm, c.latent);
        if (!b.moe.rbias.empty()) rbias_ = vec(b.moe.rbias, c.n_experts);
        gpu::AttOpts ao;
        ao.fp8 = opt_.kv_fp8;
        ao.fp8_query = opt_.iq_fp8;
        att_ = gpu::attn_create(c, b.att.qn_w, b.att.qn_b, b.att.kn_w, b.att.kn_b, opt_.window, ao);
    }
    const gpu::AttDims& d = gpu::attn_dims(att_);
    if (lin_.rows != c.dim || lin_.cols != 2 * c.dim || wqkv_.rows != d.qkv_cols() || idx_wkw_.rows != d.ikw_cols() || idx_wq_.rows != d.iq_cols() || wo_.cols != d.out_cols() ||
        gate_down_.rows != c.n_experts + c.latent || up_.cols != c.latent || sw2_.cols != sw1_.rows)
        die("mtp draft: the shapes of the MTP block do not match the configuration");
    // the K and V rows of wqkv alone, for pairs that are only stored
    const int r0 = d.heads * d.head_dim;
    if (!gpu::mat_is_p12(wqkv_)) {
        wkv_ = wqkv_;
        wkv_.rows = 2 * d.head_dim;
        wkv_.w += (dptr)r0 * (dptr)wqkv_.cols * (wqkv_.kind == MatKind::FP8 ? 1 : 2);
        if (wqkv_.kind == MatKind::FP8) wkv_.s += (dptr)r0 * (dptr)(wqkv_.cols / 32);
        if ((wkv_.w & 15) || wkv_.rows % 4) wkv_ = Mat{};
    }
    auto al = [&](size_t n) { own_.push_back(gpu::alloc_n<f32>(n)); return own_.back(); };
    const size_t H = (size_t)c.dim, L = (size_t)c.latent;
    ring_ = al((kRing + 1) * H);
    zn_ = al(4 * H); x_ = al(2 * H); ain_ = al(2 * H); sin_ = al(H);
    gd_ = al((size_t)c.n_experts + L);
    qkv_ = al(2 * (size_t)d.qkv_cols()); ikw_ = al(2 * (size_t)d.ikw_cols() + 4);
    xn_ = al(H); iq_ = al((size_t)d.iq_cols()); o_ = al((size_t)d.out_cols());
    a_ = al(H); r_ = al(H); f_ = al(H); ftmp_ = al((size_t)sw1_.rows); shared_ = al(H);
    z_ = al(L); zl_ = al(L); routed_ = al(H); m_ = al(H); eg_ = al(H);
    emb_h_ = (f32*)gpu::alloc_mapped(kEmb * H * sizeof(f32), &emb_d_);
    // the experts
    auto id = [&](int i) { return c.n_experts == kMtpSetSize ? (int)kMtpSet[i] : i; };
    if (opt_.experts > 0 && opt_.bits == 2) {
        dx_ = gpu::dx_create(c.latent, c.exp_hidden, opt_.experts, c.top_k, c.top_k, 1);
        k_ = gpu::mtp_kernels(c.dim, c.n_experts, c.top_k, c.latent, c.top_k, 1, c.bias_in_score_space, c.routed_scale, c.norm_eps);
        const std::vector<ExpertLoc> loc = expert_locs(ck, c.n_moe);
        std::vector<u64> rec((size_t)c.n_experts, 0);
        const int nt = std::max(1, std::min(8, (int)std::thread::hardware_concurrency() / 2)), batch = 4 * nt;
        std::vector<u8> in((size_t)batch * expert_bytes(c)), out((size_t)batch * dx_.rec);
        for (int a = 0; a < opt_.experts; a += batch) {
            const int n = std::min(batch, opt_.experts - a);
            for (int i = 0; i < n; i++) {
                const ExpertLoc& l = loc[(size_t)id(a + i)];
                ck.read_bytes(l.shard, l.offset, expert_bytes(c), in.data() + (size_t)i * expert_bytes(c));
                rec[(size_t)id(a + i)] = dx_.at(a + i);
            }
            std::vector<std::thread> th;
            for (int k = 0; k < nt; k++) th.emplace_back([&, k] {
                std::vector<f32> w;
                for (int i = k; i < n; i += nt) to_q2(in.data() + (size_t)i * expert_bytes(c), c.latent, c.exp_hidden, out.data() + (size_t)i * dx_.rec, w);
            });
            for (std::thread& t : th) t.join();
            gpu::upload(dx_.at(a), out.data(), (size_t)n * dx_.rec);
        }
        rec_ = gpu::upload_new(rec);
        own_.push_back(rec_);
        list_ = al(3 * (size_t)c.top_k + 8);        // u64 rec[K]; f32 w[K]; int start[2], total
    } else if (opt_.experts > 0) {
        gpu::ExpertTune t;
        t.pairs_by_value = 0;
        slab_ = gpu::slab_create_dims(c.latent, c.exp_hidden, c.top_k, opt_.experts, &t);
        const gpu::SlabPairs pl = gpu::slab_pairs(slab_);
        list_ = pl.list;
        k_ = gpu::mtp_kernels(c.dim, c.n_experts, c.top_k, c.latent, pl.maxp, gpu::EXPERT_MAX_B, c.bias_in_score_space, c.routed_scale, c.norm_eps);
        const std::vector<ExpertLoc> loc = expert_locs(ck, c.n_moe);
        std::vector<u8> buf(expert_bytes(c));
        std::vector<u64> rec((size_t)c.n_experts, 0);
        for (int i = 0; i < opt_.experts; i++) {
            const int e = id(i);
            ck.read_bytes(loc[(size_t)e].shard, loc[(size_t)e].offset, buf.size(), buf.data());
            gpu::slab_upload(slab_, i, buf.data());
            rec[(size_t)e] = gpu::slab_slot_ptr(slab_, i);
        }
        rec_ = gpu::upload_new(rec);
        own_.push_back(rec_);
    } else {
        k_ = gpu::mtp_kernels(c.dim, c.n_experts, c.top_k, c.latent, c.top_k, 1, c.bias_in_score_space, c.routed_scale, c.norm_eps);
        gpu::fill8(z_, 0, L * F);
    }
    gpu::sync();
    const size_t free1 = gpu::mem_free();
    vram_ = free0 > free1 ? free0 - free1 : 0;
}

MtpDraft::~MtpDraft() {
    gpu::sync();
    for (Mat* w : {&lin_, &wqkv_, &idx_wq_, &idx_wkw_, &wo_, &gate_down_, &up_, &sw1_, &sw2_}) if (w->w) gpu::mat_release(*w);
    for (dptr p : own_) gpu::release(p);
    if (slab_) gpu::slab_free(slab_);
    gpu::dx_free(dx_);
    if (att_) gpu::attn_destroy(att_);
    if (emb_h_) gpu::free_pinned(emb_h_);
}

dptr MtpDraft::dbg(int what) const { const dptr p[5] = {x_, a_, z_, routed_, shared_}; return p[what]; }

// ------------------------------------------------------------------------------------------------ positions
dptr MtpDraft::hidden_at(int pos, int) const { return ring_ + (dptr)(pos % kRing) * (dptr)cfg_.dim * F; }      // a second row behind the last place: the ring has one more
void MtpDraft::hidden_set(int pos, int B) {
    const dptr at = hidden_at(pos, B);
    for (int b = 0; b < B; b++) { hpos_[(pos + b) % kRing] = pos + b; hp_[(pos + b) % kRing] = at + (dptr)b * (dptr)cfg_.dim * F; }
}

void MtpDraft::append_(int p, int n) {
    if (!runs_.empty() && last_() == p - 1) runs_.back().n += n;
    else runs_.push_back({p, rows_, n});
    rows_ += n;
}

void MtpDraft::drop_from_(int p) {
    while (!pend_.empty() && pend_.back().p >= p) pend_.pop_back();
    while (!runs_.empty() && last_() >= p) {
        Run& r = runs_.back();
        const int keep = std::max(0, p - r.pos);
        rows_ = r.row + keep;
        if (keep) { r.n = keep; break; }
        runs_.pop_back();
    }
    gpu::attn_truncate(att_, rows_);
}

void MtpDraft::forget(int pos) {
    drop_from_(pos - 1);                            // the pair pos - 1 needs the token at pos
    for (int& h : hpos_) if (h >= pos) h = -1;
}

// room for `need` more rows: the oldest half goes (or more, when that is not enough)
void MtpDraft::slide_(int need) {
    if (rows_ + need <= opt_.window) return;
    const int k = std::min(rows_, std::max(rows_ + need - opt_.window, opt_.window / 2));
    const gpu::AttCacheLayout l = gpu::attn_cache_layout(att_);
    for (int r = k; r < rows_; r += k) {            // pieces of k rows: source and destination never overlap
        const int n = std::min(k, rows_ - r);
        for (int x = 0; x < l.n_arrays; x++) {
            const dptr p = gpu::attn_array_ptr(att_, x), s = l.stride[x];
            gpu::copy(p + (dptr)(r - k) * s, p + (dptr)r * s, (size_t)n * l.stride[x]);
        }
    }
    std::vector<Run> v;
    for (Run r : runs_) {
        const int cut = std::max(0, std::min(r.n, k - r.row));
        r.pos += cut; r.row += cut - k; r.n -= cut;
        if (r.n > 0) v.push_back(r);
    }
    runs_ = v;
    rows_ -= k;
    gpu::attn_truncate(att_, rows_);
    st.slides++;
}

int MtpDraft::emb_put_(const f32* emb) {
    const int s = (int)(emb_n_++ % kEmb);
    memcpy(emb_h_ + (size_t)s * (size_t)cfg_.dim, emb, (size_t)cfg_.dim * F);
    return s;
}

void MtpDraft::feed(int pos, int key, const f32* emb) {
    const int p = pos - 1;
    if (p < 0) return;
    if (pend_.empty() && last_() == p && key >= 0 && key == last_key_) return;      // the draft's row
    drop_from_(p);
    if (!known_(p)) return;
    if (pend_.size() == 2) run_(false);
    pend_.push_back({p, key, emb_put_(emb)});
}

dptr MtpDraft::draft(int pos, int key, const f32* emb) {
    const int p = pos - 1;
    if (p < 0 || !known_(p)) return 0;
    drop_from_(p);
    if (pend_.size() == 2) run_(false);
    pend_.push_back({p, key, emb_put_(emb)});
    run_(true);
    return m_;
}

dptr MtpDraft::draft_ahead(int pos, const gpu::MtpGate& gate) {
    const int p = pos - 1;
    if (p < 0 || !known_(p)) return 0;
    drop_from_(p);
    if (pend_.size() == 2) run_(false);
    ahead_slot_ = (int)(emb_n_++ % kEmb);
    pend_.push_back({p, -2, ahead_slot_});
    run_(true, &gate);
    return m_;
}
void MtpDraft::ahead_token(int key, const f32* emb) {
    memcpy(emb_h_ + (size_t)ahead_slot_ * (size_t)cfg_.dim, emb, (size_t)cfg_.dim * F);
    last_key_ = key;
}

// ------------------------------------------------------------------------------------------------ the block
void MtpDraft::run_(bool full, const gpu::MtpGate* gate) {
    const int B = (int)pend_.size();
    if (B == 0) return;
    const ModelConfig& c = cfg_;
    const gpu::AttDims& d = gpu::attn_dims(att_);
    const dptr H = (dptr)c.dim, Q = (dptr)d.qkv_cols(), I = (dptr)d.ikw_cols();
    slide_(B);
    dptr e[2] = {}, h[2] = {};
    for (int b = 0; b < B; b++) { e[b] = emb_d_ + (dptr)pend_[(size_t)b].slot * H * F; h[b] = hp_[pend_[(size_t)b].p % kRing]; }
    if (gate) { gpu::mtp_gate(k_, e[B - 1], eg_, *gate); e[B - 1] = eg_; }
    if (B == 1) gpu::mtp_in(k_, e[0], h[0], g_e_, g_h_, zn_, 1);
    else gpu::mtp_in2(k_, e[0], h[0], e[1], h[1], g_e_, g_h_, zn_);
    gpu::mv(lin_, zn_, x_, B);
    gpu::mtp_split(k_, x_, g_mix_, g_sc_, ain_, full ? sin_ : 0, B);
    if (full) {                                     // the routed experts: beside the attention and the shared expert when the launches go out as a graph
        gpu::graph_fork();
        gpu::GraphSide side;
        gpu::mv(gate_down_, sin_, gd_, 1);
        if (list_) gpu::mtp_route(k_, gd_, rbias_, rec_, list_);
        if (slab_) gpu::experts_run_listed(slab_, gd_ + (dptr)c.n_experts * F, z_, c.act_clamp);
        else if (list_) gpu::dx_run(dx_, list_, gd_ + (dptr)c.n_experts * F, z_, c.act_clamp);
        gpu::rmsnorm(z_, lnorm_, zl_, 1, c.latent, c.norm_eps);
        gpu::mv(up_, zl_, routed_, 1);
    }
    // K, V and indexer key of every pair
    const int store = full ? B - 1 : B;             // rows that are only stored
    gpu::mv(idx_wkw_, ain_, ikw_, B);
    if (!full && wkv_.w) {
        gpu::mv(wkv_, ain_, qkv_, B);
        for (int b = 0; b < B; b++)                 // rows of 2 head_dim values; the append reads them behind the q of a whole row
            gpu::attn_append_rows(att_, qkv_ + (dptr)b * (dptr)(2 * d.head_dim) * F - (dptr)d.out_cols() * F, ikw_ + (dptr)b * I * F, 1, rows_ + b);
    } else {
        gpu::mv(wqkv_, ain_, qkv_, B);
        if (store) gpu::attn_append_rows(att_, qkv_, ikw_, store, rows_);
    }
    for (int b = 0; b < B; b++) append_(pend_[(size_t)b].p, 1);
    last_key_ = pend_.back().key;
    pend_.clear();
    st.pairs += (u64)B;
    if (!full) { st.flushes++; return; }
    st.drafts++;
    const dptr last = (dptr)(B - 1);
    const dptr x = x_ + last * H * F, in = ain_ + last * H * F;
    dptr iq = 0;
    if (rows_ > c.idx_topk) {
        gpu::layernorm(in, gpu::attn_qn_w(att_), gpu::attn_qn_b(att_), xn_, 1, c.dim, c.idx_eps);
        gpu::mv(idx_wq_, xn_, iq_, 1);
        iq = iq_;
    }
    gpu::attn_step(att_, qkv_ + last * Q * F, ikw_ + last * I * F, iq, o_, 1, rows_ - 1);
    gpu::mv(wo_, o_, a_, 1);
    gpu::mtp_add_norm(k_, x, a_, g_ffn_, r_, f_);
    gpu::ffn(sw1_, sw2_, f_, ftmp_, shared_, 1, c.act_clamp);
    gpu::graph_join();
    gpu::mtp_out(k_, routed_, shared_, r_, g_out_, m_);
}

// ------------------------------------------------------------------------------------------------ ingestion
void MtpDraft::ingest_begin(int pos, int n) {
    drop_from_(pos);
    run_(false);
    ing_pos_ = pos;
    ing_last_ = pos + n - 1;                        // its pair waits for the next token
    // a text that does not fit: its last pairs, with a quarter of the window left for what follows
    const int want = rows_ + n - 1 <= opt_.window ? n - 1 : std::min(n - 1, opt_.window - opt_.window / 4);
    ing_from_ = n - 1 - want;                       // relative to pos
    if (want > 0) slide_(want);
}

void MtpDraft::ingest_rows(const prefill::Request::Hidden& q, const std::function<void(int, f32*)>& emb) {
    const ModelConfig& c = cfg_;
    const gpu::AttDims& d = gpu::attn_dims(att_);
    const size_t H = (size_t)c.dim, Q = (size_t)d.qkv_cols(), I = (size_t)d.ikw_cols();
    const int p0 = ing_pos_ + q.t0, end = std::min(p0 + q.n, ing_last_);
    int M = std::min<size_t>((size_t)q.rows, q.big_floats / (2 * H + Q));
    if (I > H) M = (int)((size_t)M * H / I);
    for (int p = std::max(p0, ing_pos_ + ing_from_); p < end;) {
        if (M < 1) { drop_from_(ing_pos_); break; }                              // no room in the pass's buffers: start after the prompt
        const int m = std::min(M, end - p);
        for (int i = 0; i < m; i++) emb(p + i + 1, q.pin + (size_t)i * H);
        gpu::upload(q.a[0], q.pin, (size_t)m * H * F);
        const dptr zn = q.big, qkv = q.big + (dptr)m * 2 * H * F;
        gpu::mtp_in(k_, q.a[0], q.h + (dptr)(p - p0) * H * F, g_e_, g_h_, zn, m);
        // the mat-vec order: the kernels the pass itself uses, nothing more to compile
        gpu::gemm_ex(lin_, zn, lin_.cols, q.a[1], lin_.rows, m, gpu::GEMM_MV);
        gpu::mtp_split(k_, q.a[1], g_mix_, g_sc_, q.a[2], 0, m);
        gpu::gemm_range(wqkv_, d.out_cols(), 2 * d.head_dim, q.a[2], c.dim, qkv + (dptr)d.out_cols() * F, (int)Q, m, gpu::GEMM_MV);
        gpu::gemm_ex(idx_wkw_, q.a[2], idx_wkw_.cols, q.a[3], idx_wkw_.rows, m, gpu::GEMM_MV);
        gpu::attn_append_rows(att_, qkv, q.a[3], m, rows_);
        append_(p, m);
        last_key_ = -1;
        st.pairs += (u64)m;
        p += m;
    }
    if (p0 + q.n > ing_last_) {                     // the last row's hidden state: for the token that follows
        gpu::copy(hidden_at(ing_last_, 1), q.h + (dptr)(ing_last_ - p0) * H * F, H * F);
        hidden_set(ing_last_, 1);
    }
}

// ------------------------------------------------------------------------------------------------ sessions
gpu::AttCore* MtpDraft::core_for_save(int pos) {
    drop_from_(pos - 1);
    run_(false);
    return att_;
}
void MtpDraft::restored(int pos) {
    for (int& h : hpos_) h = -1;
    pend_.clear();
    runs_.clear();
    last_key_ = -1;
    rows_ = std::min(gpu::attn_len(att_), std::max(0, pos - 1));
    gpu::attn_truncate(att_, rows_);
    if (rows_) runs_.push_back({pos - 1 - rows_, 0, rows_});
}

// ------------------------------------------------------------------------------------------------ the proposal
MtpPick MtpPicker::pick(const LogitCands* c, const Sampler& now, f32 sigma) {
    MtpPick r;
    if (!c || c->n < 1) return r;
    s_.set_rng(now.rng().s);
    r.tok = s_.sample_cands(c->id, c->val, c->n, c->max);
    const int kVotes = 32, kWide = 256;
    if (r.tok < 0 || c->n > kWide) return r;        // very open text: no confidence
    static const std::vector<f32> noise = [] {
        std::mt19937 g(20251222);
        std::normal_distribution<f32> d(0.0f, 1.0f);
        std::vector<f32> v(kVotes * kWide);
        for (f32& x : v) x = d(g);
        return v;
    }();
    int id[kVotes], cnt[kVotes], n = 0;
    v_.resize((size_t)c->n);
    for (int k = 0; k < kVotes; k++) {
        f32 mx = -INFINITY;
        for (int i = 0; i < c->n; i++) { v_[(size_t)i] = c->val[i] + sigma * noise[(size_t)(k * kWide + i)]; mx = std::max(mx, v_[(size_t)i]); }
        s_.set_rng(now.rng().s);
        const int t = s_.sample_cands(c->id, v_.data(), c->n, mx);
        int j = 0;
        while (j < n && id[j] != t) j++;
        if (j == n) { id[n] = t; cnt[n++] = 0; }
        cnt[j]++;
    }
    int b = 0;
    for (int j = 1; j < n; j++) if (cnt[j] > cnt[b]) b = j;
    if (id[b] < 0) return r;
    r.tok = id[b];
    r.conf = (f32)cnt[b] / kVotes;
    return r;
}

} // namespace nc
