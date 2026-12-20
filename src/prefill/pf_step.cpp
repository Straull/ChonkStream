// pf_step.cpp — see pf_step.h.
#include "pf_step.h"

#include <algorithm>

#include "../gpu/expert.h"       // gpu::experts_run (TokenPathOptions::engine_experts)
#include "../gpu/small.h"        // gpu::moe_sum_rmsnorm
#include "../model/engine.h"     // nc::route_topk

namespace nc::prefill {

using gpu::dptr;
using gpu::Mat;

struct TokenPath::Impl {
    Checkpoint ck;
    const ModelConfig& c;
    ModelRef M;
    TokenPathOptions o;
    gpu::PexpBank* bank = nullptr;
    gpu::ExpertSlab* slab = nullptr;     // engine_experts: the token engine's slab instead of the pexp bank
    int n_slots = 0;
    dptr emb = 0, S = 0, x = 0, xs = 0, f = 0, u = 0, u2 = 0, h = 0, gd = 0, z = 0, zn = 0, routed = 0, ftmp = 0, qkvg = 0, db = 0, y = 0, qkv = 0, ikw = 0, iq = 0,
         xn = 0, oo = 0;
    // engine_experts: the live engine's rank-order canonical path : unweighted rows by experts_run_y, then
    // z = sum w_k y_k + latent norm in one kernel (moe_sum_rmsnorm), as Engine::step with every pair on the GPU
    dptr yg = 0, yc = 0;
    f32 wsave[64] = {};
    std::vector<dptr> bufs;
    std::vector<f32> h_emb, h_gd, h_h;
    // expert LRU: slot -> key (moe * E + e) or -1; key -> slot
    std::vector<long long> slot_key;
    std::vector<int> key_slot;
    std::vector<unsigned long long> slot_used;
    unsigned long long clock = 0;
    std::vector<std::vector<ExpertLoc>> locs;
    std::vector<u8> rec;

    Impl(const Checkpoint& ck_, const ModelRef& m, const TokenPathOptions& o_) : ck(ck_), c(*m.cfg), M(m), o(o_) {}
    dptr fl(size_t n) {
        dptr p = gpu::alloc_n<f32>(std::max<size_t>(n, 64));
        bufs.push_back(p);
        return p;
    }
    void prod(const Mat& W, dptr in, dptr out) {
        if (o.gemm) {
            if (gpu::mat_is_p12(W)) die("TokenPath: GEMM products on a packed-12 matrix are not bit-identical to the pass (decode-once); load plain BF16");
            gpu::gemm(W, in, out, 1);
        } else gpu::mv(W, in, out, 1);
    }
    void ffn(const Mat& W1, const Mat& W2, dptr in, dptr out) {
        if (o.gemm) {
            if (gpu::mat_is_p12(W1) || gpu::mat_is_p12(W2)) die("TokenPath: GEMM products on a packed-12 matrix");
            gpu::ffn_batch(W1, W2, in, ftmp, out, 1, c.act_clamp);
        } else gpu::ffn(W1, W2, in, ftmp, out, 1, c.act_clamp);
    }
    // the reads that follow the last write of block b (engine.cpp next_reads); always the final read after the last block
    int next_reads(int b, gpu::Read* rd) {
        const int nb = (int)M.blk.size();
        if (b + 1 < nb) {
            const BlockRef& n = M.blk[(size_t)b + 1];
            memcpy(rd[0].r, n.c_mix.r, sizeof rd[0].r); rd[0].gain = n.g_mix; rd[0].out = x;
            if (n.spec.ffn != 'E') return 1;
            memcpy(rd[1].r, n.r_sc, sizeof rd[1].r); rd[1].gain = n.g_sc; rd[1].out = xs;
            return 2;
        }
        memcpy(rd[0].r, M.r_out, sizeof rd[0].r); rd[0].gain = M.g_out; rd[0].out = h;
        return 1;
    }
    // write (u [+ u2]) then the reads, in the engine's arity (one launch) or the pass's (write alone, then one read-only
    // launch per read)
    void write_then_reads(dptr a, dptr b2, const f32* w, const f32* rho, const gpu::Read* rd, int nr) {
        const f32 eps = c.norm_eps;
        if (o.fused_reads) { gpu::residual(S, 1, c.dim, a, b2, w, rho, rd, nr, eps); return; }
        if (a) gpu::residual(S, 1, c.dim, a, b2, w, rho, nullptr, 0, eps);
        for (int i = 0; i < nr; i++) gpu::residual(S, 1, c.dim, 0, 0, nullptr, nullptr, rd + i, 1, eps);
    }
    int slot_of(int moe, int e, const int* keep, int n_keep) {
        const long long key = (long long)moe * c.n_experts + e;
        int s = key_slot[(size_t)key];
        if (s < 0) {
            // least recently used slot that is not one of this call's other experts
            unsigned long long best = ~0ull;
            for (int q = 0; q < n_slots; q++) {
                bool kept = false;
                for (int j = 0; j < n_keep; j++) kept = kept || keep[j] == q;
                if (!kept && slot_used[(size_t)q] < best) { best = slot_used[(size_t)q]; s = q; }
            }
            if (s < 0) die("TokenPath: no free expert slot (%d slots)", n_slots);
            if (slot_key[(size_t)s] >= 0) key_slot[(size_t)slot_key[(size_t)s]] = -1;
            const ExpertLoc& l = locs[(size_t)moe][(size_t)e];
            ck.read_bytes(l.shard, l.offset, rec.size(), rec.data());
            if (slab) {
                gpu::sync();                          // a kernel queued earlier may still read the slot's old record
                gpu::slab_upload(slab, s, rec.data());
            } else {
                gpu::pexp_stage(bank, s, rec.data());
                gpu::pexp_stage_wait(bank, s);        // rec is reused by the next miss
            }
            slot_key[(size_t)s] = key;
            key_slot[(size_t)key] = s;
        }
        slot_used[(size_t)s] = ++clock;
        return s;
    }
};

TokenPath::TokenPath(const Checkpoint& ck, const ModelRef& m, const TokenPathOptions& o) : m_(new Impl(ck, m, o)) {
    Impl& I = *m_;
    const ModelConfig& c = I.c;
    if (c.n_streams != 3) die("TokenPath: %d residual streams", c.n_streams);
    const int H = c.dim;
    I.emb = I.fl(H); I.S = I.fl(3 * (size_t)H); I.x = I.fl(H); I.xs = I.fl(H); I.f = I.fl(H); I.u = I.fl(H); I.u2 = I.fl(H); I.h = I.fl(H);
    I.gd = I.fl((size_t)c.n_experts + c.latent); I.z = I.fl(c.latent); I.zn = I.fl(c.latent); I.routed = I.fl(H);
    I.ftmp = I.fl((size_t)std::max(c.ffn_hidden, c.shared_hidden));
    I.qkvg = I.fl((size_t)c.gdp_channels() + c.gdp_odim()); I.db = I.fl((size_t)c.gdp_heads * (1 + c.gdp_r)); I.y = I.fl(c.gdp_odim());
    I.qkv = I.fl((size_t)c.att_qdim() + 2 * c.att_head_dim); I.ikw = I.fl((size_t)c.idx_dim + c.idx_heads); I.iq = I.fl(c.idx_qdim()); I.xn = I.fl(H);
    I.oo = I.fl(c.att_qdim());
    I.h_emb.resize((size_t)H); I.h_h.resize((size_t)H); I.h_gd.resize((size_t)c.n_experts + c.latent);
    const bool has_moe = std::any_of(m.blk.begin(), m.blk.end(), [](const BlockRef& k) { return k.spec.ffn == 'E'; });
    if (has_moe) {
        if (c.top_k > 64) die("TokenPath: top_k = %d", c.top_k);
        const long long all = (long long)c.n_moe * c.n_experts;
        I.n_slots = o.slots > 0 ? (int)std::min<long long>(o.slots, all) : (int)all;
        if (I.n_slots < c.top_k) die("TokenPath: %d slots for top_k = %d", I.n_slots, c.top_k);
        const size_t need = o.engine_experts ? (size_t)I.n_slots * gpu::expert_record_bytes(c.latent, c.exp_hidden) + ((size_t)64 << 20)
                                             : gpu::pexp_device_bytes_for(c.latent, c.exp_hidden, I.n_slots, c.top_k);
        if (gpu::mem_free() < need + o.vram_reserve)
            die("TokenPath: the expert bank (%d slots) needs %.1f MB, %.1f MB free, reserve %.0f MB", I.n_slots, need / 1048576.0, gpu::mem_free() / 1048576.0,
                o.vram_reserve / 1048576.0);
        if (o.engine_experts) {
            I.slab = gpu::slab_create(c, I.n_slots);
            I.yg = I.fl((size_t)c.top_k * c.latent);
            I.yc = I.fl((size_t)c.top_k * c.latent);
            gpu::fill8(I.yc, 0, (size_t)c.top_k * c.latent * 4);
        }
        else I.bank = gpu::pexp_create_dims(c.latent, c.exp_hidden, I.n_slots, c.top_k);
        I.slot_key.assign((size_t)I.n_slots, -1);
        I.slot_used.assign((size_t)I.n_slots, 0);
        I.key_slot.assign((size_t)all, -1);
        I.locs.resize((size_t)c.n_moe);
        for (int mo = 0; mo < c.n_moe; mo++) I.locs[(size_t)mo] = expert_locs(ck, mo);
        I.rec.resize(expert_bytes(c));
    }
}

TokenPath::~TokenPath() {
    gpu::sync();
    if (m_->bank) gpu::pexp_free(m_->bank);
    if (m_->slab) gpu::slab_free(m_->slab);
    for (dptr p : m_->bufs) gpu::release(p);
    delete m_;
}

const f32* TokenPath::step(int token) {
    Impl& I = *m_;
    const ModelConfig& c = I.c;
    const int H = c.dim, E = c.n_experts, K = c.top_k, L = c.latent;
    const f32 eps = c.norm_eps;
    if (token < 0 || token >= c.vocab) die("TokenPath: token id %d out of range", token);
    read_embedding(I.ck, token, I.h_emb.data());
    gpu::upload(I.emb, I.h_emb.data(), (size_t)H * 4);
    gpu::streams_init(I.S, I.emb, 1, H);
    gpu::Read rd[2];
    int nr = I.next_reads(-1, rd);
    I.write_then_reads(0, 0, nullptr, nullptr, rd, nr);
    for (size_t b = 0; b < I.M.blk.size(); b++) {
        const BlockRef& k = I.M.blk[b];
        const bool moe = k.spec.ffn == 'E';
        if (moe) {
            I.prod(k.gate_down, I.xs, I.gd);
            gpu::download(I.h_gd.data(), I.gd, I.h_gd.size() * 4);
            int ids[64];
            f32 w[64];
            route_topk(I.h_gd.data(), k.rbias && !k.rbias->empty() ? k.rbias->data() : nullptr, E, K, c.routed_scale, c.bias_in_score_space, ids, w);
            if (route_hook) route_hook((int)b, pos_, I.h_gd.data(), ids, w);
            if (on_route) on_route((int)b, pos_, ids);
            gpu::PexpGroup g[64];
            static const i32 zero = 0;
            i32 rank[64];
            int slots[64];
            for (int j = 0; j < K; j++) {
                // experts already resident first, so that a miss never evicts another expert of this token
                slots[j] = I.key_slot[(size_t)((long long)k.spec.moe_ord * E + ids[j])];
                if (slots[j] >= 0) I.slot_used[(size_t)slots[j]] = ++I.clock;
            }
            for (int j = 0; j < K; j++)
                if (slots[j] < 0) { slots[j] = I.slot_of(k.spec.moe_ord, ids[j], slots, K); misses++; }
            for (int j = 0; j < K; j++) {
                rank[j] = j;
                g[j].slot = slots[j]; g[j].n = 1; g[j].tok = &zero; g[j].w = &w[j]; g[j].rank = &rank[j];
            }
            pairs += (unsigned long long)K;
            if (I.slab) {       // Engine::step (rank_sum) with every pair on the GPU: unweighted rows, summed with the latent norm below
                int rows[64];
                for (int j = 0; j < K; j++) rows[j] = j;
                gpu::experts_run_y(I.slab, I.gd + (dptr)E * 4, I.yg, K, slots, rows, c.act_clamp);
                memcpy(I.wsave, w, (size_t)K * sizeof(f32));
            } else gpu::pexp_run(I.bank, I.gd + (dptr)E * 4, I.z, 1, g, K, c.act_clamp, false);
        }
        if (k.spec.mixer == 'M') {
            if (!k.wdb.w) die("TokenPath: block %d has the fuse_db layout (wdb absent): not supported by this validation path", b);
            I.prod(k.wqkvg, I.x, I.qkvg);
            I.prod(k.wdb, I.x, I.db);
            gpu::gdp_step(k.gdp, I.qkvg, I.db, I.y, 1);
            I.prod(k.wo, I.y, I.u);
        } else {
            I.prod(k.wqkv, I.x, I.qkv);
            I.prod(k.idx_wkw, I.x, I.ikw);
            const bool sparse = pos_ + 1 > c.idx_topk;
            if (sparse) {
                gpu::layernorm(I.x, gpu::attn_qn_w(k.att), gpu::attn_qn_b(k.att), I.xn, 1, H, c.idx_eps);
                I.prod(k.idx_wq, I.xn, I.iq);
            }
            gpu::attn_step(k.att, I.qkv, I.ikw, sparse ? I.iq : 0, I.oo, 1, pos_);
            I.prod(k.wo, I.oo, I.u);
        }
        if (k.spec.ffn == 0) {
            nr = I.next_reads((int)b, rd);
            I.write_then_reads(I.u, 0, k.c_mix.w, k.c_mix.rho, rd, nr);
        } else {
            gpu::Read rf;
            memcpy(rf.r, k.c_ffn.r, sizeof rf.r); rf.gain = k.g_ffn; rf.out = I.f;
            if (I.o.fused_reads || !moe) gpu::residual(I.S, 1, H, I.u, 0, k.c_mix.w, k.c_mix.rho, &rf, 1, eps);     // (the pass fuses this read in '-' blocks)
            else { gpu::residual(I.S, 1, H, I.u, 0, k.c_mix.w, k.c_mix.rho, nullptr, 0, eps); gpu::residual(I.S, 1, H, 0, 0, nullptr, nullptr, &rf, 1, eps); }
            nr = I.next_reads((int)b, rd);
            if (!moe) {
                I.ffn(k.w1, k.w2, I.f, I.u2);
                I.write_then_reads(I.u2, 0, k.c_ffn.w, k.c_ffn.rho, rd, nr);
            } else {
                I.ffn(k.sw1, k.sw2, I.f, I.u2);
                if (I.slab) gpu::moe_sum_rmsnorm(I.yg, I.yc, (u32)((1ull << K) - 1), I.wsave, K, k.lnorm, 0, I.zn, L, eps);
                else gpu::rmsnorm(I.z, k.lnorm, I.zn, 1, L, eps);
                I.prod(k.up, I.zn, I.routed);
                I.write_then_reads(I.routed, I.u2, k.c_ffn.w, k.c_ffn.rho, rd, nr);
            }
        }
    }
    pos_++;
    gpu::download(I.h_h.data(), I.h, (size_t)H * 4);
    return I.h_h.data();
}

} // namespace nc::prefill
