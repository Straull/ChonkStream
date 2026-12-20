// pf_load.cpp — see pf_load.h. The loading code mirrors Engine::Engine (engine.cpp 307-392) on purpose: the same
// loader calls, uploads, core constructors and shape checks (they are the contract).
#include "pf_load.h"

namespace nc::prefill {

using gpu::dptr;

static dptr upload_f32(const std::vector<f32>& v, size_t expect, const char* what) {
    if (v.size() != expect) die("pf_load: %s has %zu values, expected %zu", what, v.size(), expect);
    return gpu::upload_new(v);
}

Model::Model(const Checkpoint& ck, const LoadOptions& o) : ck_(ck), o_(o) {
    const ModelConfig& c = ck_.cfg;
    gpu::init();
    if (c.n_streams != 3) die("pf_load: %d residual streams", c.n_streams);
    const int nb = o.max_blocks < 0 ? c.n_blocks : std::min(o.max_blocks, c.n_blocks);
    if (o.fault && (o.fault_block < 0 || o.fault_block >= nb)) die("pf_load: fault %d needs fault_block in 0..%d", o.fault, nb - 1);
    const size_t free0 = gpu::mem_free();
    const size_t H = (size_t)c.dim;
    ref_.cfg = &ck_.cfg;
    ref_.blk.resize((size_t)nb);
    rbias_.resize((size_t)nb);
    hc_.resize((size_t)nb);
    Timer t_all;
    for (int b = 0; b < nb; b++) {
        BlockHost hb = load_block(ck_, b);
        BlockRef& k = ref_.blk[(size_t)b];
        k.spec = hb.spec;
        k.c_mix = hb.c_mix;
        k.c_ffn = hb.c_ffn;
        memcpy(k.r_sc, hb.r_sc, sizeof(k.r_sc));
        k.g_mix = upload_f32(hb.g_mix, H, "attention_norm");
        HostCore& h = hc_[(size_t)b];
        if (k.spec.mixer == 'M') {
            bool fused = false;
            if (o.fuse_db && hb.gdp.wqkvg.kind == hb.gdp.wdb.kind && hb.gdp.wqkvg.cols == hb.gdp.wdb.cols) {
                // as engine.cpp (fuse_db): wdb's rows behind wqkvg's, one upload, wdb left empty
                HostMat cat = hb.gdp.wqkvg;
                cat.rows += hb.gdp.wdb.rows;
                cat.w.insert(cat.w.end(), hb.gdp.wdb.w.begin(), hb.gdp.wdb.w.end());
                cat.s.insert(cat.s.end(), hb.gdp.wdb.s.begin(), hb.gdp.wdb.s.end());
                k.wqkvg = gpu::mat_upload(cat);
                fused = true;
            } else {
                k.wqkvg = gpu::mat_upload(hb.gdp.wqkvg);
                k.wdb = gpu::mat_upload(hb.gdp.wdb);
            }
            k.wo = gpu::mat_upload(hb.gdp.wo);
            h.conv = hb.gdp.conv; h.negA = hb.gdp.negA; h.dt_bias = hb.gdp.dt_bias; h.onorm = hb.gdp.onorm;
            k.gdp = gpu::gdp_create(c, h.conv, h.negA, h.dt_bias, h.onorm);
            const gpu::GdpDims& d = gpu::gdp_dims(k.gdp);
            const bool shp = fused ? k.wqkvg.rows == d.qkvg_cols() + d.db_cols() : k.wqkvg.rows == d.qkvg_cols() && k.wdb.rows == d.db_cols() && k.wdb.cols == c.dim;
            if (!shp || k.wo.cols != d.out_cols() || k.wo.rows != c.dim || k.wqkvg.cols != c.dim)
                die("pf_load: block %d: GDP projection shapes do not match the configuration", b);
        } else if (k.spec.mixer == '*') {
            k.wqkv = gpu::mat_upload(hb.att.wqkv);
            k.idx_wq = gpu::mat_upload(hb.att.idx_wq);
            k.idx_wkw = gpu::mat_upload(hb.att.idx_wkw);
            k.wo = gpu::mat_upload(hb.att.wo);
            h.qn_w = hb.att.qn_w; h.qn_b = hb.att.qn_b; h.kn_w = hb.att.kn_w; h.kn_b = hb.att.kn_b;
            gpu::AttOpts ao;
            ao.fp8 = o.kv_fp8;
            ao.fp8_query = o.iq_fp8;
            ao.grow = o.kv_grow;
            k.att = gpu::attn_create(c, h.qn_w, h.qn_b, h.kn_w, h.kn_b, o.max_ctx, ao);
            const gpu::AttDims& d = gpu::attn_dims(k.att);
            if (k.wqkv.rows != d.qkv_cols() || k.idx_wkw.rows != d.ikw_cols() || k.idx_wq.rows != d.iq_cols() || k.wo.cols != d.out_cols() ||
                k.wo.rows != c.dim || k.wqkv.cols != c.dim || k.idx_wkw.cols != c.dim || k.idx_wq.cols != c.dim)
                die("pf_load: block %d: attention projection shapes do not match the configuration", b);
        } else die("pf_load: block %d has unknown mixer '%c'", b, k.spec.mixer);
        if (k.spec.ffn == '-') {
            k.g_ffn = upload_f32(hb.g_ffn, H, "ffn_norm");
            k.w1 = gpu::mat_upload(hb.ffn.w1);
            k.w2 = gpu::mat_upload(hb.ffn.w2);
            if (k.w1.cols != c.dim || k.w1.rows != c.ffn_hidden || k.w2.cols != c.ffn_hidden || k.w2.rows != c.dim)
                die("pf_load: block %d: dense FFN shapes do not match the configuration", b);
        } else if (k.spec.ffn == 'E') {
            k.g_ffn = upload_f32(hb.g_ffn, H, "ffn_norm");
            k.g_sc = upload_f32(hb.g_sc, H, "shortcut_moe_pre_norm");
            k.gate_down = gpu::mat_upload(hb.moe.gate_down);
            k.up = gpu::mat_upload(hb.moe.up);
            k.sw1 = gpu::mat_upload(hb.moe.sw1);
            k.sw2 = gpu::mat_upload(hb.moe.sw2);
            k.lnorm = upload_f32(hb.moe.lnorm, (size_t)c.latent, "routed_expert_norm");
            rbias_[(size_t)b] = hb.moe.rbias;
            if (!rbias_[(size_t)b].empty() && (int)rbias_[(size_t)b].size() != c.n_experts) die("pf_load: block %d: router_biases has %zu entries", b, rbias_[(size_t)b].size());
            if (k.gate_down.rows != c.n_experts + c.latent || k.gate_down.cols != c.dim || k.up.rows != c.dim || k.up.cols != c.latent ||
                k.sw1.cols != c.dim || k.sw1.rows != c.shared_hidden || k.sw2.cols != c.shared_hidden || k.sw2.rows != c.dim)
                die("pf_load: block %d: MoE shapes do not match the configuration", b);
            if (c.n_experts % 4) die("pf_load: n_experts = %d must be a multiple of 4", c.n_experts);
        } else if (k.spec.ffn != 0) die("pf_load: block %d has unknown FFN '%c'", b, k.spec.ffn);
        k.rbias = &rbias_[(size_t)b];
        if (o.fault && b == o.fault_block) {
            const bool moe = k.spec.ffn == 'E';
            switch (o.fault) {
                case 1: std::swap(k.c_mix.r[0], k.c_mix.r[2]); break;
                case 2: if (!moe || rbias_[(size_t)b].empty()) die("pf_load: fault 2 needs a MoE block with router biases"); k.rbias = &empty_; break;
                case 3: if (!moe) die("pf_load: fault 3 needs a MoE block"); memcpy(k.r_sc, k.c_mix.r, sizeof(k.r_sc)); break;
                case 4: if (!k.spec.ffn) die("pf_load: fault 4 needs a block with an FFN");
                        memcpy(k.c_ffn.w, k.c_mix.w, sizeof(k.c_ffn.w)); memcpy(k.c_ffn.rho, k.c_mix.rho, sizeof(k.c_ffn.rho)); break;
                case 5: if (!k.spec.ffn) die("pf_load: fault 5 needs a block with an FFN"); memcpy(k.c_ffn.r, k.c_mix.r, sizeof(k.c_ffn.r)); break;
                default: die("pf_load: unknown load fault %d", o.fault);
            }
            fprintf(stderr, "pf_load: FAULT %d injected in block %d\n", o.fault, b);
        }
        if (o.verbose && (b % 8 == 7 || b == nb - 1))
            fprintf(stderr, "  blocks 0..%d loaded, VRAM used %.3f GB, %.1f s\n", b, (double)(free0 - gpu::mem_free()) / 1e9, t_all.sec());
    }
    {
        // the final read only (dense.cpp load_head: r_out = sigmoid(read_logit), g_out = norm.weight); output.weight is
        // uploaded by load_head() after the pass (reading it here would cost 1.6 GB of host memory for nothing)
        std::vector<f32> rl = ck_.read_f32("wide_residual_readout.read_logit");
        if (rl.size() != 3) die("pf_load: wide_residual_readout.read_logit has %zu values", rl.size());
        for (int s = 0; s < 3; s++) ref_.r_out[s] = sigmoidf(rl[(size_t)s]);
        ref_.g_out = upload_f32(ck_.read_f32("norm.weight"), H, "norm.weight");
    }
    gpu::sync();
    vram_ = free0 - gpu::mem_free();
}

Model::~Model() {
    gpu::sync();
    free_head();
    for (BlockRef& k : ref_.blk) {
        for (dptr p : {k.g_mix, k.g_ffn, k.g_sc, k.lnorm}) if (p) gpu::release(p);
        for (gpu::Mat* w : {&k.wqkvg, &k.wdb, &k.wo, &k.wqkv, &k.idx_wq, &k.idx_wkw, &k.w1, &k.w2, &k.gate_down, &k.up, &k.sw1, &k.sw2})
            if (w->w) gpu::mat_release(*w);
        if (k.gdp) gpu::gdp_destroy(k.gdp);
        if (k.att) gpu::attn_destroy(k.att);
    }
    if (ref_.g_out) gpu::release(ref_.g_out);
}

void Model::load_head() {
    if (out_.w) return;
    HeadHost hh = ::nc::load_head(ck_);
    out_ = gpu::mat_upload(hh.out);
    if (out_.rows != ck_.cfg.vocab || out_.cols != ck_.cfg.dim) die("pf_load: output.weight shape does not match the configuration");
}
void Model::free_head() {
    if (out_.w) { gpu::sync(); gpu::mat_release(out_); out_ = gpu::Mat{}; }
}

CoreSet Model::cores() const {
    CoreSet cs;
    for (const BlockRef& k : ref_.blk) { cs.gdp.push_back(k.gdp); cs.att.push_back(k.att); }
    return cs;
}
CoreSet Model::new_cores() const {
    const ModelConfig& c = ck_.cfg;
    CoreSet cs;
    for (size_t b = 0; b < ref_.blk.size(); b++) {
        const BlockRef& k = ref_.blk[b];
        const HostCore& h = hc_[b];
        cs.gdp.push_back(k.gdp ? gpu::gdp_create(c, h.conv, h.negA, h.dt_bias, h.onorm) : nullptr);
        gpu::AttOpts ao;
        ao.fp8 = o_.kv_fp8;
        ao.fp8_query = o_.iq_fp8;
        ao.grow = o_.kv_grow;
        cs.att.push_back(k.att ? gpu::attn_create(c, h.qn_w, h.qn_b, h.kn_w, h.kn_b, o_.max_ctx, ao) : nullptr);
    }
    return cs;
}
void Model::free_cores(CoreSet& cs) const {
    gpu::sync();
    for (auto* g : cs.gdp) if (g) gpu::gdp_destroy(g);
    for (auto* a : cs.att) if (a) gpu::attn_destroy(a);
    cs = CoreSet();
}
ModelRef Model::ref_with(const CoreSet& cs) const {
    ModelRef r = ref_;
    for (size_t b = 0; b < r.blk.size(); b++) { r.blk[b].gdp = cs.gdp[b]; r.blk[b].att = cs.att[b]; }
    return r;
}
void Model::reset_cores(const CoreSet& cs) const {
    for (auto* g : cs.gdp) if (g) gpu::gdp_reset(g);
    for (auto* a : cs.att) if (a) gpu::attn_reset(a);
}
std::vector<gpu::GdpCore*> Model::gdp_list(const CoreSet& cs) const {
    std::vector<gpu::GdpCore*> v;
    for (auto* g : cs.gdp) if (g) v.push_back(g);
    return v;
}
std::vector<gpu::AttCore*> Model::att_list(const CoreSet& cs) const {
    std::vector<gpu::AttCore*> v;
    for (auto* a : cs.att) if (a) v.push_back(a);
    return v;
}
std::vector<u8> Model::state_bytes(const CoreSet& cs) const {
    gpu::sync();
    std::vector<u8> out;
    for (gpu::GdpCore* g : gdp_list(cs)) {
        const gpu::GdpDims& d = gpu::gdp_dims(g);
        std::vector<f32> s = gpu::download_vec<f32>(gpu::gdp_S(g), (size_t)d.heads * d.dv * d.dk);
        std::vector<f32> h = gpu::download_vec<f32>(gpu::gdp_hist(g), (size_t)d.channels() * (d.conv - 1));
        out.insert(out.end(), (u8*)s.data(), (u8*)(s.data() + s.size()));
        out.insert(out.end(), (u8*)h.data(), (u8*)(h.data() + h.size()));
    }
    for (gpu::AttCore* a : att_list(cs)) {
        const gpu::AttCacheLayout lay = gpu::attn_cache_layout(a);
        const int rows = gpu::attn_len(a);
        out.insert(out.end(), (u8*)&rows, (u8*)&rows + 4);
        if (!rows) continue;
        std::vector<std::vector<u8>> arr((size_t)lay.n_arrays);
        void* dst[3] = {nullptr, nullptr, nullptr};
        for (int x = 0; x < lay.n_arrays; x++) { arr[(size_t)x].resize((size_t)rows * lay.stride[x]); dst[x] = arr[(size_t)x].data(); }
        gpu::attn_export(a, 0, rows, dst);
        for (auto& v : arr) out.insert(out.end(), v.begin(), v.end());
    }
    return out;
}

} // namespace nc::prefill
