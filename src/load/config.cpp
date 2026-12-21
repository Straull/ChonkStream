// config.cpp — params.json -> ModelConfig (docs/spec/01 §1.1-1.3, docs/spec/02 §1.2).
// The remap follows the reference's _remap_mistral_large5_args; every variant the engine does not implement is fatal.
#include "config.h"

namespace nc {

namespace {

const Json& obj(const Json& parent, const char* key, const char* where) {
    const Json* j = parent.find(key);
    if (!j || !j->is_object()) die("params: %s\"%s\" must be an object", where, key);
    return *j;
}

i64 req_int(const Json& parent, const char* key, const char* where, i64 lo, i64 hi) {
    const Json* j = parent.find(key);
    if (!j || !j->is_number()) die("params: %s\"%s\" is missing or not a number", where, key);
    if (!j->is_int() && j->as_double() != std::floor(j->as_double())) die("params: %s\"%s\" must be an integer", where, key);
    i64 v = j->as_i64();
    if (v < lo || v > hi) die("params: %s\"%s\" = %lld is outside the supported range [%lld, %lld]", where, key, (long long)v, (long long)lo, (long long)hi);
    return v;
}

double req_num(const Json& parent, const char* key, const char* where) {
    const Json* j = parent.find(key);
    if (!j || !j->is_number()) die("params: %s\"%s\" is missing or not a number", where, key);
    return j->as_double();
}

// value of an optional member rendered for error messages
std::string show(const Json* j) {
    if (!j) return "<absent>";
    switch (j->type()) {
    case Json::NUL: return "null";
    case Json::BOOL: return j->as_bool() ? "true" : "false";
    case Json::NUM: return strf("%g", j->as_double());
    case Json::STR: return "\"" + j->as_string() + "\"";
    case Json::ARR: return "[...]";
    case Json::OBJ: return "{...}";
    }
    return "?";
}

void require_string(const Json& parent, const char* key, const char* where, const char* want) {
    const Json* j = parent.find(key);
    if (!j || !j->is_string() || j->as_string() != want)
        die("params: unsupported %s%s = %s (the engine implements only \"%s\")", where, key, show(j).c_str(), want);
}

void require_true(const Json& parent, const char* key, const char* where) {
    const Json* j = parent.find(key);
    if (!j || !j->is_bool() || !j->as_bool())
        die("params: unsupported %s%s = %s (the engine implements only true)", where, key, show(j).c_str());
}

std::vector<std::string> split_commas(const std::string& s) {
    std::vector<std::string> out;
    size_t a = 0;
    while (true) {
        size_t c = s.find(',', a);
        std::string part = s.substr(a, c == std::string::npos ? std::string::npos : c - a);
        size_t b0 = part.find_first_not_of(" \t\r\n");
        size_t b1 = part.find_last_not_of(" \t\r\n");
        out.push_back(b0 == std::string::npos ? std::string() : part.substr(b0, b1 - b0 + 1));
        if (c == std::string::npos) break;
        a = c + 1;
    }
    return out;
}

} // namespace

ModelConfig ModelConfig::from_params(const Json& P) {
    if (!P.is_object()) die("params: the top-level value must be an object");
    ModelConfig c;

    // ---- hard requirements of the reference remap (spec 01 §1.2) and of this engine
    require_string(P, "layer_naming_convention", "", "megatron");
    require_string(P, "ffn_type", "", "squared_relu");
    require_string(P, "nope", "", "nope");
    if (P.bool_or("tied_embeddings", false)) die("params: unsupported tied_embeddings = true (output.weight must be a separate tensor)");
    if (const Json* g = P.find("softmax_tanh_gating"); g && !g->is_null())
        die("params: unsupported softmax_tanh_gating = %s (logit soft cap is not implemented)", show(g).c_str());

    // ---- generic fields (spec 01 §1.1)
    c.dim = (int)req_int(P, "dim", "", 32, 1 << 20);
    c.vocab = (int)req_int(P, "vocab_size", "", 1, 1 << 28);
    c.n_slots = (int)req_int(P, "n_layers", "", 1, 4096);
    c.ffn_hidden = (int)req_int(P, "hidden_dim", "", 1, 1 << 24);
    c.att_heads = (int)req_int(P, "n_heads", "", 1, 4096);
    c.att_head_dim = (int)req_int(P, "head_dim", "", 1, 1 << 16);
    if (req_int(P, "n_kv_heads", "", 1, 4096) != 1)
        die("params: unsupported n_kv_heads = %s (the engine implements multi-query attention with one K/V head)", show(P.find("n_kv_heads")).c_str());
    c.norm_eps = (f32)req_num(P, "norm_eps", "");
    if (!(c.norm_eps > 0.0f)) die("params: norm_eps must be > 0");
    c.act_clamp = (f32)req_num(P, "squared_relu_tanh_clamp_scale", "");
    if (!(c.act_clamp > 0.0f)) die("params: squared_relu_tanh_clamp_scale must be > 0");
    c.max_ctx = std::max<i64>(P.i64_or("max_position_embeddings", 0), P.i64_or("max_seq_len", 0) > 0 ? P.i64_or("max_seq_len", 0) : 128000);

    // ---- pattern -> blocks (spec 02 §1.2: a block is [M*][-E]?)
    {
        const Json* jp = P.find("hybrid_layer_pattern");
        if (!jp || !jp->is_string()) die("params: hybrid_layer_pattern is missing or not a string");
        c.pattern = jp->as_string();
        if ((int)c.pattern.size() != c.n_slots)
            die("params: hybrid_layer_pattern has %zu symbols but n_layers = %d", c.pattern.size(), c.n_slots);
        c.block_of_slot.resize(c.pattern.size());
        for (int i = 0; i < (int)c.pattern.size(); i++) {
            char ch = c.pattern[i];
            if (ch == 'M' || ch == '*') {
                BlockSpec b;
                b.mixer = ch;
                b.mixer_slot = i;
                if (ch == 'M') b.gdp_ord = c.n_gdp++;
                else b.att_ord = c.n_att++;
                c.blocks.push_back(b);
            } else if ((ch == '-' || ch == 'E') && !c.blocks.empty() && c.blocks.back().ffn == 0) {
                BlockSpec& b = c.blocks.back();
                b.ffn = ch;
                b.ffn_slot = i;
                if (ch == 'E') b.moe_ord = c.n_moe++;
                else c.n_dense++;
            } else {
                die("params: unexpected '%c' at position %d of hybrid_layer_pattern \"%s\": a block is a mixer (M or *) followed by at most one feed-forward (- or E)",
                    ch, i, c.pattern.c_str());
            }
            c.block_of_slot[i] = (int)c.blocks.size() - 1;
        }
        c.n_blocks = (int)c.blocks.size();
    }

    // ---- wide residual
    {
        const Json& wr = obj(obj(P, "residual", ""), "wide_residual", "residual.");
        c.n_streams = (int)req_int(wr, "num_residuals", "residual.wide_residual.", 1, 64);
        if (c.n_streams != 3) die("params: unsupported residual.wide_residual.num_residuals = %d (the engine implements exactly 3 streams)", c.n_streams);
        c.max_forget = (f32)req_num(obj(wr, "retention", "residual.wide_residual."), "max_forget", "residual.wide_residual.retention.");
        if (!(c.max_forget >= 0.0f && c.max_forget <= 1.0f)) die("params: residual.wide_residual.retention.max_forget = %g is outside [0, 1]", c.max_forget);
    }

    // ---- GDP
    {
        const Json& g = obj(P, "gdp", "");
        c.gdp_heads = (int)req_int(g, "n_qk_heads", "gdp.", 1, 4096);
        if (req_int(g, "n_v_heads", "gdp.", 1, 4096) != c.gdp_heads) die("params: unsupported gdp.n_v_heads != gdp.n_qk_heads");
        c.gdp_dk = (int)req_int(g, "qk_head_dim", "gdp.", 1, 1 << 16);
        c.gdp_dv = (int)req_int(g, "v_head_dim", "gdp.", 1, 1 << 16);
        c.gdp_r = (int)req_int(g, "num_householder", "gdp.", 1, 64);
        c.gdp_conv = (int)req_int(g, "conv_kernel_size", "gdp.", 1, 64);
        require_string(g, "output_gate", "gdp.", "mamba2");
        const Json* dec = g.find("decay");
        const Json* lower = nullptr;
        if (dec && dec->is_object()) {
            require_string(*dec, "activation", "gdp.decay.", "softplus");
            lower = dec->find("lower_bound");
        } else if (dec && !dec->is_null()) {
            die("params: gdp.decay must be an object or null");
        } else {
            lower = g.find("decay_lower_bound");      // reference default when "decay" is absent: softplus + this bound
        }
        if (lower && !lower->is_null()) die("params: unsupported gdp decay lower_bound = %s (only null is implemented)", show(lower).c_str());
    }

    // ---- latent shortcut MoE
    {
        const Json& m = obj(P, "moe", "");
        require_true(m, "shortcut_moe_pos1", "moe.");
        require_true(m, "expert_latent_rms_norm", "moe.");
        c.n_experts = (int)req_int(m, "num_experts", "moe.", 1, 1 << 20);
        c.top_k = (int)req_int(m, "num_experts_per_tok", "moe.", 1, 1 << 20);
        if (c.top_k > c.n_experts) die("params: moe.num_experts_per_tok = %d exceeds moe.num_experts = %d", c.top_k, c.n_experts);
        c.exp_hidden = (int)req_int(m, "expert_hidden_dim", "moe.", 32, 1 << 24);
        c.latent = (int)req_int(m, "expert_latent_dim", "moe.", 32, 1 << 24);
        if (c.exp_hidden % 32 || c.latent % 32)
            die("params: moe.expert_hidden_dim = %d and moe.expert_latent_dim = %d must be multiples of 32 (MXFP4 scale blocks)", c.exp_hidden, c.latent);
        i64 n_shared = m.i64_or("num_shared_experts", 1);
        if (n_shared < 1 || n_shared > 1024) die("params: unsupported moe.num_shared_experts = %lld", (long long)n_shared);
        c.shared_hidden = c.exp_hidden * (int)n_shared;
        c.routed_scale = (f32)m.double_or("routed_scale", 1.0);
        if (m.i64_or("num_expert_groups", 1) != 1 || m.i64_or("num_expert_groups_per_tok", 1) != 1)
            die("params: unsupported moe.num_expert_groups / num_expert_groups_per_tok (only 1 / 1 is implemented)");
        if (!m.bool_or("use_load_balancing_bias", true)) die("params: unsupported moe.use_load_balancing_bias = false");
        std::string renorm = m.string_or("renorm_strategy", "NORMALIZED_SIGMOID");
        if (renorm != "NORMALIZED_SIGMOID") die("params: unsupported moe.renorm_strategy = \"%s\" (only NORMALIZED_SIGMOID is implemented)", renorm.c_str());
        std::string space = m.string_or("router_bias_space", "score");
        if (space == "score") c.bias_in_score_space = true;
        else if (space == "logit") c.bias_in_score_space = false;
        else die("params: unsupported moe.router_bias_space = \"%s\" (score or logit)", space.c_str());
    }

    // ---- DSA / indexer
    {
        const Json* d = P.find("dsa");
        if (!d || !d->is_object() || d->i64_or("topk", 0) <= 0)
            die("params: dsa with a positive topk is required (dense attention without an indexer is not implemented)");
        c.idx_topk = (int)req_int(*d, "topk", "dsa.", 1, 1 << 30);
        c.idx_heads = (int)req_int(*d, "n_heads", "dsa.", 1, 4096);
        c.idx_dim = (int)req_int(*d, "head_dim", "dsa.", 1, 1 << 16);
        c.idx_eps = (f32)d->double_or("norm_eps", 1e-6);
        if (d->bool_or("ssmax_scaling", false)) die("params: unsupported dsa.ssmax_scaling = true");

        // sharing: one entry per pattern SYMBOL; a comma-separated string or a list; null = "full" at every '*'
        const Json* sh = d->find("sharing");
        if (sh && !sh->is_null()) {
            std::vector<std::string> modes;
            if (sh->is_string()) {
                modes = split_commas(sh->as_string());
            } else if (sh->is_array()) {
                for (size_t k = 0; k < sh->size(); k++) {
                    if (!sh->at(k).is_string()) die("params: dsa.sharing[%zu] is not a string", k);
                    modes.push_back(sh->at(k).as_string());
                }
            } else {
                die("params: dsa.sharing must be a comma-separated string, a list of strings or null");
            }
            size_t n = modes.size();
            if (n == 0 || (size_t)c.n_slots % n != 0)
                die("params: dsa.sharing has %zu entries, which cannot be expanded to the %d pattern symbols", n, c.n_slots);
            for (int i = 0; i < c.n_slots; i++) {
                const std::string& mode = modes[(size_t)i % n];
                char ch = c.pattern[i];
                if (ch != 'M' && ch != '*') continue;          // entries at FFN positions are discarded
                if (mode != "full" && mode != "shared" && mode != "off")
                    die("params: dsa.sharing entry %d is \"%s\" (expected full, shared or off)", i, mode.c_str());
                if (ch == '*' && mode != "full")
                    die("params: unsupported dsa.sharing: slot %d ('*') is \"%s\"; the engine requires \"full\" (own indexer) at every '*' slot", i, mode.c_str());
            }
        }
    }

    // ---- weight quantisation scheme: only OCP MXFP8 (E4M3, 1x32 blocks, power-of-two scales) is implemented
    if (const Json* q = P.find("quantization"); q && !q->is_null()) {
        if (!q->is_object()) die("params: quantization must be an object");
        bool ok = q->string_or("qformat_weight", "") == "fp8_e4m3" && q->string_or("qscheme_weight", "") == "BLOCK" &&
                  q->i64_or("block_size_out", 0) == 1 && q->i64_or("block_size_in", 0) == 32 && q->bool_or("use_ue8m0_for_qscales", false);
        if (!ok)
            die("params: unsupported quantization block (the engine implements only qformat_weight=fp8_e4m3, qscheme_weight=BLOCK, "
                "block_size_out=1, block_size_in=32, use_ue8m0_for_qscales=true)");
    }
    if (const Json* cv = P.find("converted"); cv && cv->is_object()) {
        const Json* pk = cv->find("PackMxfp4RoutedExperts");
        if (pk && !(pk->is_bool() && pk->as_bool()))
            die("params: unsupported converted.PackMxfp4RoutedExperts = %s (routed experts must be packed MXFP4)", show(pk).c_str());
    }

    // ---- MTP head (optional): one '*E' block on a single stream, same attention / indexer / MoE geometry as the trunk
    if (const Json* m = P.find("mtp"); m && m->is_object() && m->size() > 0) {
        if (const Json* ds = m->find("dspark"); ds && !ds->is_null()) die("params: unsupported mtp.dspark");
        if (m->bool_or("index_share_for_mtp_iteration", false)) die("params: unsupported mtp.index_share_for_mtp_iteration = true");
        if (req_int(*m, "n_layers", "mtp.", 0, 1 << 20) != 1) die("params: unsupported mtp.n_layers = %s (exactly 1 is implemented)", show(m->find("n_layers")).c_str());
        c.mtp_depth = (int)req_int(*m, "depth", "mtp.", 1, 1024);
        if (!m->bool_or("is_moe", false)) die("params: unsupported mtp.is_moe = false");
        if (!m->bool_or("shortcut_moe", false)) die("params: unsupported mtp.shortcut_moe = false");
        if (m->string_or("norm_strategy", "eagle") != "megatron")
            die("params: unsupported mtp.norm_strategy = %s (only \"megatron\" is implemented)", show(m->find("norm_strategy")).c_str());
        if (m->string_or("nope", "nope") != "nope") die("params: unsupported mtp.nope = %s", show(m->find("nope")).c_str());
        const Json* d = m->find("dsa");
        if (!d || !d->is_object() || d->i64_or("topk", 0) <= 0) die("params: mtp.dsa with a positive topk is required");
        if (const Json* sh = d->find("sharing"); sh && !sh->is_null()) die("params: unsupported mtp.dsa.sharing (must be null)");
        if (d->bool_or("ssmax_scaling", false)) die("params: unsupported mtp.dsa.ssmax_scaling = true");
        if (req_int(*d, "topk", "mtp.dsa.", 1, 1 << 30) != c.idx_topk || req_int(*d, "n_heads", "mtp.dsa.", 1, 4096) != c.idx_heads ||
            req_int(*d, "head_dim", "mtp.dsa.", 1, 1 << 16) != c.idx_dim || (f32)d->double_or("norm_eps", 1e-6) != c.idx_eps)
            die("params: unsupported mtp.dsa: topk / n_heads / head_dim / norm_eps must equal the trunk's dsa values");
        c.has_mtp = true;
    }

    // ---- vision encoder (optional Pixtral ViT + patch merger + multimodal adapter)
    if (const Json* v = P.find("vision_encoder"); v && v->is_object() && v->size() > 0) {
        VisionConfig& vc = c.vision;
        vc.hidden_size = (int)v->i64_or("hidden_size", 2048);
        vc.intermediate_size = (int)v->i64_or("intermediate_size", 6144);
        vc.num_layers = (int)v->i64_or("num_hidden_layers", 30);
        vc.num_heads = (int)v->i64_or("num_attention_heads", 16);
        vc.head_dim = vc.num_heads > 0 ? vc.hidden_size / vc.num_heads : 0;
        vc.num_channels = (int)v->i64_or("num_channels", 3);
        vc.patch_size = (int)v->i64_or("patch_size", 14);
        vc.spatial_merge_size = (int)v->i64_or("spatial_merge_size", 2);
        vc.max_image_size = (int)v->i64_or("max_image_size", v->i64_or("image_size", 1540));
        vc.rope_theta = (f32)v->double_or("rope_theta", 10000.0);
        vc.norm_eps = (f32)v->double_or("norm_eps", 1e-5);
        vc.pre_mm_projector_norm = v->bool_or("add_pre_mm_projector_layer_norm", true);
        vc.gelu_tanh = v->bool_or("projector_gelu_tanh_approximate", true);
        vc.image_token_id = (int)v->i64_or("image_token_id", 10);
        vc.image_break_token_id = (int)v->i64_or("image_break_token_id", 12);
        vc.image_end_token_id = (int)v->i64_or("image_end_token_id", 13);
        if (vc.hidden_size > 0 && vc.num_heads > 0 && vc.hidden_size % vc.num_heads == 0 && vc.patch_size > 0 &&
            vc.spatial_merge_size > 0 && vc.num_layers > 0 && vc.num_channels == 3)
            c.has_vision = true;
    }

    // ---- cross-field sanity
    if (c.dim % 32) die("params: dim = %d must be a multiple of 32 (FP8 scale blocks)", c.dim);
    return c;
}

} // namespace nc
