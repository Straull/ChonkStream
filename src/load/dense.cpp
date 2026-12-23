// dense.cpp — host-side dense tensors: BF16 / MXFP8 linears, block assembly, constant folding, expert locations.
// Model facts: docs/spec/01 §3-5 (names, shapes, FP8 grid), docs/spec/02 §2 (connection constants), DESIGN.md §5.1 (layouts).
#include "dense.h"

#include <algorithm>
#include <atomic>
#include <string_view>
#include <thread>

namespace nc {

namespace {

// ------------------------------------------------------------------------------------------------ small helpers
bool ends_with(std::string_view s, std::string_view suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}
bool starts_with(std::string_view s, std::string_view prefix) { return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0; }

std::string shape_str(const std::vector<i64>& shape) {
    std::string s = "[";
    for (size_t k = 0; k < shape.size(); k++) s += strf(k ? ", %lld" : "%lld", (long long)shape[k]);
    return s + "]";
}

int load_threads() {
    static const int n = [] {
        if (const char* e = getenv("NC_LOAD_THREADS")) {
            int v = atoi(e);
            if (v >= 1 && v <= 64) return v;
        }
        int hw = (int)std::thread::hardware_concurrency();
        return std::max(1, std::min(6, hw / 2));
    }();
    return n;
}

// bf16 bit pattern -> E4M3 code of the same value (scale 1). 64 kB, built once.
const u8* e4m3_lut() {
    static const std::vector<u8> lut = [] {
        std::vector<u8> t(65536);
        for (u32 h = 0; h < 65536; h++) t[h] = f32_to_e4m3(bf16_to_f32((u16)h));
        return t;
    }();
    return lut.data();
}

// "<base>.weight" -> "<base>"
std::string weight_base(const std::string& wname) {
    if (!ends_with(wname, ".weight")) die("dense: \"%s\" is not a \"<base>.weight\" name", wname.c_str());
    return wname.substr(0, wname.size() - 7);
}

// 1-D parameter of exactly n elements (BF16 or F32) as fp32
std::vector<f32> vec(const Checkpoint& ck, const std::string& name, int n) {
    const TensorInfo& t = ck.get(name);
    if (t.shape.size() != 1 || t.shape[0] != n)
        die("dense: \"%s\" has shape %s, expected [%d]", name.c_str(), shape_str(t.shape).c_str(), n);
    return ck.read_f32(name);
}

// ------------------------------------------------------------------------------------------------ jobs
struct Job {
    const TensorInfo* t = nullptr;   // source weight tensor (BF16)
    u64 src_off = 0;                 // byte offset inside the tensor
    u64 src_bytes = 0;
    u8* dst = nullptr;               // RAW: src_bytes bytes ; FP8: src_bytes / 2 codes
    const u8* e8m0 = nullptr;        // FP8: scale bytes of the first row of this chunk (nullptr = RAW)
    size_t rows = 0;
    int cols = 0;
};

void run_job(const Checkpoint& ck, const Job& j, std::vector<u16>& buf) {
    if (!j.e8m0) {
        ck.read_bytes(j.t->shard, j.t->offset + j.src_off, j.src_bytes, j.dst);
        return;
    }
    size_t n = (size_t)(j.src_bytes / 2);
    if (buf.size() < n) buf.resize(n);
    ck.read_bytes(j.t->shard, j.t->offset + j.src_off, j.src_bytes, buf.data());
    size_t nan = fp8_encode(buf.data(), j.e8m0, j.rows, j.cols, j.dst);
    if (nan) die("dense: \"%s\" contains %zu NaN weight(s)", j.t->name.c_str(), nan);
}

enum class Rule {
    AUTO,         // FP8 iff the scale tensor exists (plain load_linear)
    TARGET,       // MXFP8 target of the reference: FP8 iff scale; missing scale is fatal when the checkpoint has scales
    PLAIN,        // always BF16; a stray scale is ignored with a note
    GDP,          // FP8 iff Checkpoint::gdp_fp8
    LATENT,       // FP8 iff Checkpoint::latent_fp8
    MTP_LATENT    // FP8 iff Checkpoint::mtp_latent_fp8
};

struct Part {
    std::string name;   // "<base>.weight"
    int rows;           // expected rows, -1 = take from the tensor
    Rule rule;
};

struct Loader {
    const Checkpoint& ck;
    std::vector<Job> jobs;
    explicit Loader(const Checkpoint& c) : ck(c) {}

    bool want_fp8(const std::string& wname, Rule rule) const {
        std::string sname = weight_base(wname) + ".qscale_weight";
        bool has_scale = ck.has(sname);
        bool family = false;
        switch (rule) {
        case Rule::AUTO:
            return has_scale;
        case Rule::TARGET:
            if (!has_scale && ck.any_qscale)
                die("dense: \"%s\" is an MXFP8 linear but \"%s\" is missing (other linears of this checkpoint carry FP8 scales)", wname.c_str(), sname.c_str());
            return has_scale;
        case Rule::PLAIN:
            if (has_scale) fprintf(stderr, "note: ignoring \"%s\": the reference serves this tensor in raw BF16\n", sname.c_str());
            return false;
        case Rule::GDP: family = ck.gdp_fp8; break;
        case Rule::LATENT: family = ck.latent_fp8; break;
        case Rule::MTP_LATENT: family = ck.mtp_latent_fp8; break;
        }
        if (family && !has_scale) die("dense: \"%s\" belongs to an FP8-scaled family but \"%s\" is missing", wname.c_str(), sname.c_str());
        if (!family && has_scale)
            fprintf(stderr, "note: ignoring \"%s\": its family is served in raw BF16 (the deciding tensors carry no scales)\n", sname.c_str());
        return family;
    }

    // dst = the parts stacked along the rows, in order. cols < 0 = take from the first tensor.
    void build(HostMat& dst, const std::vector<Part>& parts, int cols, const char* what) {
        NC_ASSERT(!parts.empty());
        std::vector<const TensorInfo*> ts;
        i64 rows = 0;
        bool fp8 = false;
        for (size_t k = 0; k < parts.size(); k++) {
            const Part& p = parts[k];
            const TensorInfo& t = ck.get(p.name);
            if (t.dtype != DType::BF16) die("dense: \"%s\" has dtype %s, expected BF16", p.name.c_str(), dtype_name(t.dtype));
            if (t.shape.size() != 2) die("dense: \"%s\" has shape %s, expected a 2-D [out, in] matrix", p.name.c_str(), shape_str(t.shape).c_str());
            if (cols < 0) cols = (int)t.shape[1];
            if (t.shape[1] != cols || (p.rows >= 0 && t.shape[0] != p.rows) || t.shape[0] < 1 || t.shape[0] > (1 << 30) || cols < 1)
                die("dense: \"%s\" has shape %s, expected [%s, %d]", p.name.c_str(), shape_str(t.shape).c_str(),
                    p.rows >= 0 ? strf("%d", p.rows).c_str() : "*", cols);
            bool f = want_fp8(p.name, p.rule);
            if (k == 0) fp8 = f;
            else if (f != fp8)
                die("dense: %s cannot be assembled: \"%s\" is %s but \"%s\" is %s (the engine keeps them in one matrix of a single kind)", what,
                    parts[0].name.c_str(), fp8 ? "FP8-scaled" : "raw BF16", p.name.c_str(), f ? "FP8-scaled" : "raw BF16");
            ts.push_back(&t);
            rows += t.shape[0];
        }
        if (rows > (i64)1 << 30) die("dense: %s has too many rows", what);
        if (fp8 && cols % 32) die("dense: %s is FP8-scaled but its column count %d is not a multiple of 32", what, cols);
        dst.kind = fp8 ? MatKind::FP8 : MatKind::BF16;
        dst.rows = (int)rows;
        dst.cols = cols;
        size_t elems = (size_t)rows * (size_t)cols;
        dst.w.resize(fp8 ? elems : elems * 2);
        dst.s.clear();
        int nb = cols / 32;
        if (fp8) dst.s.resize((size_t)rows * (size_t)nb);

        size_t row0 = 0;
        for (size_t k = 0; k < parts.size(); k++) {
            const TensorInfo& t = *ts[k];
            size_t prow = (size_t)t.shape[0];
            if (!fp8) {
                const u64 chunk = (u64)8 << 20;
                u8* base = dst.w.data() + row0 * (size_t)cols * 2;
                for (u64 off = 0; off < t.nbytes; off += chunk) {
                    Job j;
                    j.t = &t;
                    j.src_off = off;
                    j.src_bytes = std::min<u64>(chunk, t.nbytes - off);
                    j.dst = base + off;
                    jobs.push_back(j);
                }
            } else {
                // scales: F32 [rows, cols/32], exact positive powers of two -> E8M0 bytes
                std::string sname = weight_base(parts[k].name) + ".qscale_weight";
                const TensorInfo& st = ck.get(sname);
                if (st.dtype != DType::F32) die("dense: \"%s\" has dtype %s, expected F32", sname.c_str(), dtype_name(st.dtype));
                if (st.shape.size() != 2 || st.shape[0] != (i64)prow || st.shape[1] != nb)
                    die("dense: \"%s\" has shape %s, expected [%zu, %d] (one scale per 32 input columns of a row)", sname.c_str(),
                        shape_str(st.shape).c_str(), prow, nb);
                std::vector<f32> sc(prow * (size_t)nb);
                ck.read(st, sc.data());
                u8* sdst = dst.s.data() + row0 * (size_t)nb;
                for (size_t q = 0; q < sc.size(); q++)
                    if (!f32_pow2_to_e8m0(sc[q], &sdst[q]))
                        die("dense: \"%s\"[%zu, %zu] = %.9g is not a positive power of two", sname.c_str(), q / (size_t)nb, q % (size_t)nb, (double)sc[q]);
                size_t chunk_rows = std::max<size_t>(1, ((size_t)1 << 20) / (size_t)cols);
                for (size_t r = 0; r < prow; r += chunk_rows) {
                    size_t nr = std::min(chunk_rows, prow - r);
                    Job j;
                    j.t = &t;
                    j.src_off = (u64)r * (u64)cols * 2;
                    j.src_bytes = (u64)nr * (u64)cols * 2;
                    j.dst = dst.w.data() + (row0 + r) * (size_t)cols;
                    j.e8m0 = sdst + r * (size_t)nb;
                    j.rows = nr;
                    j.cols = cols;
                    jobs.push_back(j);
                }
            }
            row0 += prow;
        }
    }

    void run() {
        if (jobs.empty()) return;
        u64 total = 0;
        for (const Job& j : jobs) total += j.src_bytes;
        int nt = (int)std::min<size_t>((size_t)load_threads(), jobs.size());
        if (total < ((u64)1 << 20)) nt = 1;
        std::atomic<size_t> next{0};
        auto worker = [&] {
            std::vector<u16> buf;
            for (;;) {
                size_t k = next.fetch_add(1, std::memory_order_relaxed);
                if (k >= jobs.size()) break;
                run_job(ck, jobs[k], buf);
            }
        };
        std::vector<std::thread> th;
        for (int k = 1; k < nt; k++) th.emplace_back(worker);
        worker();
        for (auto& x : th) x.join();
        jobs.clear();
    }
};

// ------------------------------------------------------------------------------------------------ block parts
// Tensor names of one block: a trunk block (leaf under either of its two slots) or the MTP block (block < 0).
struct Scope {
    const Checkpoint& ck;
    int block;
    std::string name(const char* leaf) const {
        if (block >= 0) return ck.block_name(block, leaf);
        std::string n = std::string("mtp_layers.0.") + leaf;
        ck.get(n);
        return n;
    }
};

ConnConst load_conn(const Scope& sc, const char* branch) {
    const ModelConfig& c = sc.ck.cfg;
    NC_ASSERT(c.n_streams == 3);
    std::string b = branch;
    std::vector<f32> rl = vec(sc.ck, sc.name((b + "_connection.reader.read_logit").c_str()), 3);
    std::vector<f32> wl = vec(sc.ck, sc.name((b + "_connection.writer.write_logit").c_str()), 3);
    std::vector<f32> tl = vec(sc.ck, sc.name((b + "_connection.writer.discount.retention_logit").c_str()), 3);
    ConnConst k;
    for (int s = 0; s < 3; s++) {
        k.r[s] = sigmoidf(rl[s]);
        k.w[s] = 2.0f * sigmoidf(wl[s]);
        k.rho[s] = 1.0f - c.max_forget * sigmoidf(-tl[s]);
    }
    return k;
}

void append_conv(const Checkpoint& ck, const std::string& name, int channels, int taps, std::vector<f32>& out) {
    const TensorInfo& t = ck.get(name);
    bool ok2 = t.shape.size() == 2 && t.shape[0] == channels && t.shape[1] == taps;
    bool ok3 = t.shape.size() == 3 && t.shape[0] == channels && t.shape[1] == 1 && t.shape[2] == taps;   // spec 01 §3.3: squeeze
    if (!ok2 && !ok3) die("dense: \"%s\" has shape %s, expected [%d, %d]", name.c_str(), shape_str(t.shape).c_str(), channels, taps);
    if (ck.has(weight_base(name) + ".qscale_weight"))
        fprintf(stderr, "note: ignoring \"%s.qscale_weight\": the reference serves this tensor in raw BF16\n", weight_base(name).c_str());
    std::vector<f32> v = ck.read_f32(name);
    out.insert(out.end(), v.begin(), v.end());
}

void load_gdp(Loader& L, const Scope& sc, GdpHost& g) {
    const Checkpoint& ck = sc.ck;
    const ModelConfig& c = ck.cfg;
    int H = c.gdp_heads;
    L.build(g.wqkvg,
            {{sc.name("attention.wq.weight"), c.gdp_qdim(), Rule::GDP},
             {sc.name("attention.wk.weight"), c.gdp_kdim(), Rule::GDP},
             {sc.name("attention.wv.weight"), c.gdp_vdim(), Rule::GDP},
             {sc.name("attention.wo_gate.weight"), c.gdp_odim(), Rule::GDP}},
            c.dim, "the GDP wq|wk|wv|wo_gate matrix");
    L.build(g.wdb,
            {{sc.name("attention.w_decay.weight"), H, Rule::PLAIN}, {sc.name("attention.w_beta.weight"), H * c.gdp_r, Rule::PLAIN}},
            c.dim, "the GDP w_decay|w_beta matrix");
    L.build(g.wo, {{sc.name("attention.wo.weight"), c.dim, Rule::GDP}}, c.gdp_odim(), "GDP wo");
    g.conv.clear();
    g.conv.reserve((size_t)c.gdp_channels() * (size_t)c.gdp_conv);
    append_conv(ck, sc.name("attention.q_conv1d.weight"), c.gdp_qdim(), c.gdp_conv, g.conv);
    append_conv(ck, sc.name("attention.k_conv1d.weight"), c.gdp_kdim(), c.gdp_conv, g.conv);
    append_conv(ck, sc.name("attention.v_conv1d.weight"), c.gdp_vdim(), c.gdp_conv, g.conv);
    std::vector<f32> a_log = vec(ck, sc.name("attention.decay.A_log"), H);
    g.negA.resize((size_t)H);
    for (int h = 0; h < H; h++) g.negA[(size_t)h] = -std::exp(a_log[(size_t)h]);
    g.dt_bias = vec(ck, sc.name("attention.decay.dt_bias"), H);
    g.onorm = vec(ck, sc.name("attention.o_norm.weight"), c.gdp_odim());
}

void load_att(Loader& L, const Scope& sc, AttHost& a) {
    const Checkpoint& ck = sc.ck;
    const ModelConfig& c = ck.cfg;
    L.build(a.wqkv,
            {{sc.name("attention.wq.weight"), c.att_qdim(), Rule::TARGET},
             {sc.name("attention.wk.weight"), c.att_head_dim, Rule::TARGET},
             {sc.name("attention.wv.weight"), c.att_head_dim, Rule::TARGET}},
            c.dim, "the attention wq|wk|wv matrix");
    L.build(a.wo, {{sc.name("attention.wo.weight"), c.dim, Rule::TARGET}}, c.att_qdim(), "attention wo");
    L.build(a.idx_wq, {{sc.name("attention.indexer.wq_b.weight"), c.idx_qdim(), Rule::TARGET}}, c.dim, "indexer wq_b");
    L.build(a.idx_wkw,
            {{sc.name("attention.indexer.wk.weight"), c.idx_dim, Rule::PLAIN},
             {sc.name("attention.indexer.weights_proj.weight"), c.idx_heads, Rule::PLAIN}},
            c.dim, "the indexer wk|weights_proj matrix");
    a.qn_w = vec(ck, sc.name("attention.indexer.q_input_norm.weight"), c.dim);
    a.qn_b = vec(ck, sc.name("attention.indexer.q_input_norm.bias"), c.dim);
    a.kn_w = vec(ck, sc.name("attention.indexer.k_norm.weight"), c.idx_dim);
    a.kn_b = vec(ck, sc.name("attention.indexer.k_norm.bias"), c.idx_dim);
}

void load_ffn(Loader& L, const Scope& sc, FfnHost& f) {
    const ModelConfig& c = sc.ck.cfg;
    L.build(f.w1, {{sc.name("ffn.ffn.w1.weight"), c.ffn_hidden, Rule::TARGET}}, c.dim, "dense FFN w1");
    L.build(f.w2, {{sc.name("ffn.ffn.w2.weight"), c.dim, Rule::TARGET}}, c.ffn_hidden, "dense FFN w2");
}

void load_moe(Loader& L, const Scope& sc, MoeHost& m) {
    const Checkpoint& ck = sc.ck;
    const ModelConfig& c = ck.cfg;
    Rule latent = sc.block >= 0 ? Rule::LATENT : Rule::MTP_LATENT;
    L.build(m.gate_down,
            {{sc.name("gate.weight"), c.n_experts, Rule::PLAIN}, {sc.name("routed_expert_down_proj.weight"), c.latent, latent}},
            c.dim, "the router gate|routed_expert_down_proj matrix");
    L.build(m.up, {{sc.name("routed_expert_up_proj.weight"), c.dim, latent}}, c.latent, "routed_expert_up_proj");
    L.build(m.sw1, {{sc.name("shared_experts.w1.weight"), c.shared_hidden, Rule::TARGET}}, c.dim, "shared expert w1");
    L.build(m.sw2, {{sc.name("shared_experts.w2.weight"), c.dim, Rule::TARGET}}, c.shared_hidden, "shared expert w2");
    m.rbias = vec(ck, sc.name("router_biases"), c.n_experts);
    m.lnorm = vec(ck, sc.name("routed_expert_norm.weight"), c.latent);
}

std::string embedding_name(const Checkpoint& ck) {
    if (ck.has("tok_embeddings.weight")) return "tok_embeddings.weight";
    if (ck.has("mm_embeddings.tok_embeddings.weight")) return "mm_embeddings.tok_embeddings.weight";
    die("checkpoint: no tok_embeddings.weight");
}

} // namespace

// ------------------------------------------------------------------------------------------------ FP8 conversion
size_t fp8_encode(const u16* w, const u8* e8m0, size_t rows, int cols, u8* out) {
    if (cols <= 0 || cols % 32) die("fp8_encode: cols = %d is not a positive multiple of 32", cols);
    const u8* lut = e4m3_lut();
    size_t nb = (size_t)cols / 32;
    size_t nan = 0;
    for (size_t r = 0; r < rows; r++) {
        for (size_t b = 0; b < nb; b++) {
            u8 sb = e8m0[r * nb + b];
            if (sb == 255) die("fp8_encode: E8M0 scale byte 255 (NaN) at row %zu, block %zu", r, b);
            int k = (int)sb - 127;                       // scale = 2^k
            const u16* src = w + r * (size_t)cols + b * 32;
            u8* dst = out + r * (size_t)cols + b * 32;
            // Fast path: w / 2^k is the bf16 number with exponent field e - k, as long as both e and e - k are
            // normal (1..254); its E4M3 code is then a table lookup. Everything else (zeros, subnormals, inf/NaN,
            // exponent under/overflow) goes through the scalar formula.
            int lo = std::max(1, k + 1), hi = std::min(254, k + 254);
            u32 span = (u32)(hi - lo);
            int sub = k * 128;
            f32 scale = e8m0_to_f32(sb);
            for (int j = 0; j < 32; j++) {
                u32 h = src[j];
                u32 e = (h >> 7) & 0xFFu;
                if ((u32)(e - (u32)lo) <= span) {
                    dst[j] = lut[(u32)((int)h - sub) & 0xFFFFu];
                } else {
                    u8 code = f32_to_e4m3(bf16_to_f32((u16)h) / scale);
                    nan += (code & 0x7F) == 0x7F;
                    dst[j] = code;
                }
            }
        }
    }
    return nan;
}

HostMat make_linear(const u16* w, const f32* qscale, int rows, int cols, const char* name) {
    if (rows < 1 || cols < 1) die("dense: %s has an empty shape [%d, %d]", name, rows, cols);
    HostMat m;
    m.rows = rows;
    m.cols = cols;
    size_t elems = (size_t)rows * (size_t)cols;
    if (!qscale) {
        m.kind = MatKind::BF16;
        m.w.resize(elems * 2);
        memcpy(m.w.data(), w, elems * 2);
        return m;
    }
    if (cols % 32) die("dense: %s is FP8-scaled but its column count %d is not a multiple of 32", name, cols);
    m.kind = MatKind::FP8;
    size_t ns = (size_t)rows * (size_t)(cols / 32);
    m.s.resize(ns);
    for (size_t q = 0; q < ns; q++)
        if (!f32_pow2_to_e8m0(qscale[q], &m.s[q])) die("dense: scale %zu of %s = %.9g is not a positive power of two", q, name, (double)qscale[q]);
    m.w.resize(elems);
    size_t nan = fp8_encode(w, m.s.data(), (size_t)rows, cols, m.w.data());
    if (nan) die("dense: %s contains %zu NaN weight(s)", name, nan);
    return m;
}

HostMat load_linear(const Checkpoint& ck, const std::string& weight_name) {
    Loader L(ck);
    HostMat m;
    L.build(m, {{weight_name, -1, Rule::AUTO}}, -1, weight_name.c_str());
    L.run();
    return m;
}

HostMat concat_rows(const std::vector<const HostMat*>& parts) {
    if (parts.empty()) die("concat_rows: no parts");
    HostMat m;
    m.kind = parts[0]->kind;
    m.cols = parts[0]->cols;
    size_t wbytes = 0, sbytes = 0;
    i64 rows = 0;
    for (const HostMat* p : parts) {
        if (p->kind != m.kind || p->cols != m.cols)
            die("concat_rows: parts differ in kind or column count (%d vs %d columns)", p->cols, m.cols);
        size_t per = (size_t)p->rows * (size_t)p->cols;
        if (p->w.size() != (m.kind == MatKind::FP8 ? per : per * 2) ||
            p->s.size() != (m.kind == MatKind::FP8 ? (size_t)p->rows * (size_t)(p->cols / 32) : 0))
            die("concat_rows: inconsistent part (%d x %d)", p->rows, p->cols);
        rows += p->rows;
        wbytes += p->w.size();
        sbytes += p->s.size();
    }
    if (rows > (i64)1 << 30) die("concat_rows: too many rows");
    m.rows = (int)rows;
    m.w.reserve(wbytes);
    m.s.reserve(sbytes);
    for (const HostMat* p : parts) {
        m.w.insert(m.w.end(), p->w.begin(), p->w.end());
        m.s.insert(m.s.end(), p->s.begin(), p->s.end());
    }
    return m;
}

f32 host_mat_get(const HostMat& m, int r, int c) {
    if (r < 0 || r >= m.rows || c < 0 || c >= m.cols) die("host_mat_get: (%d, %d) outside %d x %d", r, c, m.rows, m.cols);
    size_t k = (size_t)r * (size_t)m.cols + (size_t)c;
    if (m.kind == MatKind::BF16) {
        u16 h;
        memcpy(&h, &m.w[k * 2], 2);
        return bf16_to_f32(h);
    }
    return e4m3_to_f32(m.w[k]) * e8m0_to_f32(m.s[(size_t)r * (size_t)(m.cols / 32) + (size_t)(c >> 5)]);
}

// ------------------------------------------------------------------------------------------------ blocks
BlockHost load_block(const Checkpoint& ck, int block) {
    const ModelConfig& c = ck.cfg;
    if (block < 0 || block >= c.n_blocks) die("load_block: block %d out of range (0..%d)", block, c.n_blocks - 1);
    BlockHost b{};
    b.spec = c.blocks[(size_t)block];
    Scope sc{ck, block};
    Loader L(ck);
    b.g_mix = vec(ck, sc.name("attention_norm.weight"), c.dim);
    b.c_mix = load_conn(sc, "attention");
    if (b.spec.mixer == 'M') load_gdp(L, sc, b.gdp);
    else load_att(L, sc, b.att);
    if (b.spec.ffn) {
        b.g_ffn = vec(ck, sc.name("ffn_norm.weight"), c.dim);
        b.c_ffn = load_conn(sc, "ffn");
    }
    if (b.spec.ffn == '-') {
        load_ffn(L, sc, b.ffn);
    } else if (b.spec.ffn == 'E') {
        b.g_sc = vec(ck, sc.name("shortcut_moe_pre_norm.weight"), c.dim);
        std::vector<f32> rl = vec(ck, sc.name("shortcut_moe_reader.read_logit"), 3);
        for (int s = 0; s < 3; s++) b.r_sc[s] = sigmoidf(rl[(size_t)s]);
        load_moe(L, sc, b.moe);
    }
    L.run();
    return b;
}

MtpHost load_mtp(const Checkpoint& ck) {
    const ModelConfig& c = ck.cfg;
    if (!c.has_mtp) die("load_mtp: the params describe no MTP head");
    MtpHost m{};
    Scope sc{ck, -1};
    Loader L(ck);
    L.build(m.lin, {{"mtp_linear.weight", c.dim, Rule::TARGET}}, 2 * c.dim, "mtp_linear");
    m.g_e = vec(ck, "mtp_norm_e.weight", c.dim);
    m.g_h = vec(ck, "mtp_norm_h.weight", c.dim);
    m.g_out = vec(ck, "mtp_norm.weight", c.dim);
    BlockHost& b = m.blk;
    b.spec.mixer = '*';
    b.spec.ffn = 'E';
    b.spec.att_ord = c.n_att;
    b.spec.moe_ord = c.n_moe;
    ConnConst one{};
    one.r[0] = one.w[0] = one.rho[0] = 1.0f;
    b.c_mix = one;
    b.c_ffn = one;
    b.r_sc[0] = 1.0f;
    b.g_mix = vec(ck, sc.name("attention_norm.weight"), c.dim);
    b.g_ffn = vec(ck, sc.name("ffn_norm.weight"), c.dim);
    b.g_sc = vec(ck, sc.name("shortcut_moe_pre_norm.weight"), c.dim);
    load_att(L, sc, b.att);
    load_moe(L, sc, b.moe);
    L.run();
    return m;
}

HeadHost load_head(const Checkpoint& ck) {
    const ModelConfig& c = ck.cfg;
    HeadHost h{};
    std::vector<f32> rl = vec(ck, "wide_residual_readout.read_logit", 3);
    for (int s = 0; s < 3; s++) h.r_out[s] = sigmoidf(rl[(size_t)s]);
    h.g_out = vec(ck, "norm.weight", c.dim);
    if (ck.has("output.qscale_weight") || ck.has("output.weight_scale"))
        die("load_head: output.weight has a scale companion; the reference never quantises the unembedding and its behaviour for this case is undefined");
    Loader L(ck);
    L.build(h.out, {{"output.weight", c.vocab, Rule::PLAIN}}, c.dim, "output.weight");
    L.run();
    return h;
}

// ------------------------------------------------------------------------------------------------ experts
size_t expert_bytes(const ModelConfig& c) {
    size_t F = (size_t)c.exp_hidden, Lt = (size_t)c.latent;
    return F * (Lt / 2) + F * (Lt / 32) + Lt * (F / 2) + Lt * (F / 32);
}

std::vector<ExpertLoc> expert_locs(const Checkpoint& ck, int moe_ord) {
    const ModelConfig& c = ck.cfg;
    if (moe_ord < 0 || moe_ord > c.n_moe) die("expert_locs: MoE ordinal %d out of range (0..%d)", moe_ord, c.n_moe);
    std::string prefix;
    if (moe_ord == c.n_moe) {
        if (!c.has_mtp) die("expert_locs: MoE ordinal %d selects the MTP block but the params describe no MTP head", moe_ord);
        prefix = "mtp_layers.0.";
    } else {
        int block = -1;
        for (int b = 0; b < c.n_blocks; b++)
            if (c.blocks[(size_t)b].moe_ord == moe_ord) block = b;
        NC_ASSERT(block >= 0);
        std::string n0 = ck.block_name(block, "experts.0.w1.weight");
        prefix = n0.substr(0, n0.size() - strlen("experts.0.w1.weight"));
    }
    const i64 F = c.exp_hidden, Lt = c.latent;
    static const char* const leaf[4] = {"w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale"};
    const i64 want[4][2] = {{F, Lt / 2}, {F, Lt / 32}, {Lt, F / 2}, {Lt, F / 32}};
    std::vector<ExpertLoc> locs((size_t)c.n_experts);
    std::string name;
    for (int e = 0; e < c.n_experts; e++) {
        const TensorInfo* t[4];
        for (int q = 0; q < 4; q++) {
            name = prefix;
            name += "experts.";
            name += std::to_string(e);
            name += '.';
            name += leaf[q];
            t[q] = &ck.get(name);
            if (t[q]->dtype != DType::U8)
                die("expert_locs: \"%s\" has dtype %s, expected U8 (packed MXFP4 routed experts)", name.c_str(), dtype_name(t[q]->dtype));
            if (t[q]->shape.size() != 2 || t[q]->shape[0] != want[q][0] || t[q]->shape[1] != want[q][1])
                die("expert_locs: \"%s\" has shape %s, expected [%lld, %lld]", name.c_str(), shape_str(t[q]->shape).c_str(), (long long)want[q][0],
                    (long long)want[q][1]);
            if (q > 0 && (t[q]->shard != t[q - 1]->shard || t[q]->offset != t[q - 1]->offset + t[q - 1]->nbytes))
                die("expert_locs: \"%s\" (shard %d, offset %llu) does not directly follow \"%s\" (shard %d, offset %llu, %llu bytes): the four "
                    "tensors of an expert must be contiguous in the order w1.weight, w1.weight_scale, w2.weight, w2.weight_scale",
                    name.c_str(), t[q]->shard, (unsigned long long)t[q]->offset, t[q - 1]->name.c_str(), t[q - 1]->shard,
                    (unsigned long long)t[q - 1]->offset, (unsigned long long)t[q - 1]->nbytes);
        }
        locs[(size_t)e].shard = t[0]->shard;
        locs[(size_t)e].offset = t[0]->offset;
    }
    name = prefix + "experts." + std::to_string(c.n_experts) + ".w1.weight";
    if (ck.has(name)) die("expert_locs: \"%s\" exists but the params declare only %d experts", name.c_str(), c.n_experts);
    return locs;
}

void read_embedding_rows(const Checkpoint& ck, int first, int n, u16* dst) {
    const ModelConfig& c = ck.cfg;
    const TensorInfo& t = ck.get(embedding_name(ck));
    if (t.dtype != DType::BF16 || t.shape.size() != 2 || t.shape[0] != c.vocab || t.shape[1] != c.dim)
        die("read_embedding: \"%s\" is %s %s, expected BF16 [%d, %d]", t.name.c_str(), dtype_name(t.dtype), shape_str(t.shape).c_str(), c.vocab, c.dim);
    if (first < 0 || n < 0 || first >= c.vocab || n > c.vocab - first)
        die("read_embedding: token id %d (%d rows) out of range (vocabulary %d)", first, n, c.vocab);
    ck.read_bytes(t.shard, t.offset + (u64)first * (u64)c.dim * 2, (u64)n * (u64)c.dim * 2, dst);
}

void read_embedding(const Checkpoint& ck, int token, f32* dst) {
    const ModelConfig& c = ck.cfg;
    thread_local std::vector<u16> row;
    row.resize((size_t)c.dim);
    read_embedding_rows(ck, token, 1, row.data());
    for (int k = 0; k < c.dim; k++) dst[k] = bf16_to_f32(row[(size_t)k]);
}

void EmbeddingRows::need(const Checkpoint& ck, const int* ids, int n) {
    const ModelConfig& c = ck.cfg;
    if (n > MAX_ROWS) die("EmbeddingRows: %d ids at once (at most %d)", n, MAX_ROWS);
    if (at_.empty()) { dim_ = c.dim; at_.assign((size_t)c.vocab, -1); }
    std::vector<int> add;
    auto missing = [&] {
        add.clear();
        for (int i = 0; i < n; i++) {
            if (ids[i] < 0 || ids[i] >= c.vocab) die("EmbeddingRows: token id %d out of range (vocabulary %d)", ids[i], c.vocab);
            if (at_[(size_t)ids[i]] < 0) { at_[(size_t)ids[i]] = 0; add.push_back(ids[i]); }      // (0: listed; the index follows)
        }
        std::sort(add.begin(), add.end());
    };
    missing();
    if (add.empty()) return;
    if (held_.size() + add.size() > (size_t)MAX_ROWS) {
        std::fill(at_.begin(), at_.end(), -1);
        held_.clear();
        missing();
    }
    const int i0 = (int)held_.size();
    for (int e : add) { at_[(size_t)e] = (int)held_.size(); held_.push_back(e); }
    while (mem_.size() * BLOCK < held_.size()) mem_.emplace_back((size_t)BLOCK * (size_t)dim_);
    // requests: ids at most GAP apart are read together (a request costs more than the few rows between them)
    constexpr int GAP = 6, SPAN = 64;
    struct Run { int first, last, i; };               // add[i ..] : the ids of the run
    std::vector<Run> runs;
    for (size_t i = 0; i < add.size(); i++) {
        if (!runs.empty() && add[i] - runs.back().last <= GAP && add[i] - runs.back().first < SPAN) runs.back().last = add[i];
        else runs.push_back({add[i], add[i], (int)i});
    }
    reads_ += runs.size();
    std::atomic<size_t> next{0};
    auto work = [&] {
        std::vector<u16> tmp;
        for (size_t k; (k = next.fetch_add(1, std::memory_order_relaxed)) < runs.size();) {
            const Run& r = runs[k];
            const int rows = r.last - r.first + 1;
            if (rows == 1) { read_embedding_rows(ck, r.first, 1, mem(i0 + r.i)); continue; }
            tmp.resize((size_t)rows * (size_t)dim_);
            read_embedding_rows(ck, r.first, rows, tmp.data());
            for (size_t i = (size_t)r.i; i < add.size() && add[i] <= r.last; i++)
                memcpy(mem(i0 + (int)i), tmp.data() + (size_t)(add[i] - r.first) * (size_t)dim_, (size_t)dim_ * 2);
        }
    };
    const int nt = (int)std::min<size_t>(12, (runs.size() + 7) / 8);       // the threads only wait for the disk
    std::vector<std::thread> th;
    for (int t = 1; t < nt; t++) th.emplace_back(work);
    work();
    for (auto& t : th) t.join();
}

const u16* EmbeddingRows::row(int id) const {
    const int i = id >= 0 && id < (int)at_.size() ? at_[(size_t)id] : -1;
    if (i < 0) die("EmbeddingRows: the row of token %d is not held", id);
    return mem_[(size_t)(i / BLOCK)].data() + (size_t)(i % BLOCK) * (size_t)dim_;
}

// ------------------------------------------------------------------------------------------------ name audit
namespace {

bool in_list(std::string_view s, std::initializer_list<const char*> list) {
    for (const char* x : list)
        if (s == x) return true;
    return false;
}

// leaf (name without the "layers.N." / "mtp_layers.0." prefix) of a block with the given mixer / ffn kind
bool known_leaf(const ModelConfig& c, char mixer, char ffn, bool trunk, std::string_view leaf) {
    // FP8 scale companion of a linear: judge the weight name instead
    std::string tmp;
    if (ends_with(leaf, ".qscale_weight") && !starts_with(leaf, "experts.")) {
        tmp = std::string(leaf.substr(0, leaf.size() - 14)) + ".weight";
        leaf = tmp;
        bool linear = in_list(leaf, {"attention.wq.weight", "attention.wk.weight", "attention.wv.weight", "attention.wo.weight",
                                     "attention.wo_gate.weight", "attention.w_decay.weight", "attention.w_beta.weight",
                                     "attention.indexer.wq_b.weight", "attention.indexer.wk.weight", "attention.indexer.weights_proj.weight",
                                     "ffn.ffn.w1.weight", "ffn.ffn.w2.weight", "gate.weight", "routed_expert_down_proj.weight",
                                     "routed_expert_up_proj.weight", "shared_experts.w1.weight", "shared_experts.w2.weight"});
        if (!linear) return false;
    }
    if (leaf == "attention_norm.weight") return true;
    if (trunk && in_list(leaf, {"attention_connection.reader.read_logit", "attention_connection.writer.write_logit",
                                "attention_connection.writer.discount.retention_logit"}))
        return true;
    if (mixer == 'M' &&
        in_list(leaf, {"attention.wq.weight", "attention.wk.weight", "attention.wv.weight", "attention.wo_gate.weight", "attention.wo.weight",
                       "attention.w_decay.weight", "attention.w_beta.weight", "attention.q_conv1d.weight", "attention.k_conv1d.weight",
                       "attention.v_conv1d.weight", "attention.o_norm.weight", "attention.decay.A_log", "attention.decay.dt_bias"}))
        return true;
    if (mixer == '*' &&
        in_list(leaf, {"attention.wq.weight", "attention.wk.weight", "attention.wv.weight", "attention.wo.weight", "attention.indexer.wq_b.weight",
                       "attention.indexer.wk.weight", "attention.indexer.weights_proj.weight", "attention.indexer.q_input_norm.weight",
                       "attention.indexer.q_input_norm.bias", "attention.indexer.k_norm.weight", "attention.indexer.k_norm.bias"}))
        return true;
    if (ffn && leaf == "ffn_norm.weight") return true;
    if (ffn && trunk &&
        in_list(leaf, {"ffn_connection.reader.read_logit", "ffn_connection.writer.write_logit", "ffn_connection.writer.discount.retention_logit"}))
        return true;
    if (ffn == '-' && in_list(leaf, {"ffn.ffn.w1.weight", "ffn.ffn.w2.weight"})) return true;
    if (ffn == 'E') {
        if (in_list(leaf, {"shortcut_moe_pre_norm.weight", "gate.weight", "router_biases", "routed_expert_down_proj.weight",
                           "routed_expert_up_proj.weight", "routed_expert_norm.weight", "shared_experts.w1.weight", "shared_experts.w2.weight"}))
            return true;
        if (trunk && leaf == "shortcut_moe_reader.read_logit") return true;
        if (starts_with(leaf, "experts.")) {
            std::string_view r = leaf.substr(8);
            size_t dot = r.find('.');
            if (dot == std::string_view::npos || dot == 0 || dot > 9) return false;
            i64 e = 0;
            for (size_t k = 0; k < dot; k++) {
                if (r[k] < '0' || r[k] > '9') return false;
                e = e * 10 + (r[k] - '0');
            }
            if (e >= c.n_experts) return false;
            return in_list(r.substr(dot + 1), {"w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale"});
        }
    }
    return false;
}

} // namespace

std::vector<std::string> unknown_tensors(const Checkpoint& ck) {
    const ModelConfig& c = ck.cfg;
    std::vector<std::string> out;
    for (const TensorInfo& t : ck.tensors()) {
        std::string_view n = t.name;
        if (ends_with(n, ".qscale_act") || n.find(".image_tokens_fake_quantizer") != std::string_view::npos) continue;
        bool vision = false;
        for (const char* p : {"vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter.", "mm_embeddings.vision_encoder.",
                              "mm_embeddings.patch_merger.", "mm_embeddings.pre_mm_projector_norm.", "mm_embeddings.vision_language_projection.",
                              "mm_embeddings.vision_language_adapter."})
            if (starts_with(n, p)) vision = true;
        if (vision) continue;
        if (in_list(n, {"tok_embeddings.weight", "mm_embeddings.tok_embeddings.weight", "output.weight", "norm.weight", "wide_residual_readout.read_logit"}))
            continue;
        bool ok = false;
        if (starts_with(n, "mtp_")) {
            if (!c.has_mtp) continue;      // head not described by the params: its tensors are simply unused
            if (in_list(n, {"mtp_linear.weight", "mtp_linear.qscale_weight", "mtp_norm.weight", "mtp_norm_e.weight", "mtp_norm_h.weight"})) ok = true;
            else if (starts_with(n, "mtp_layers.0.")) ok = known_leaf(c, '*', 'E', false, n.substr(13));
        } else if (starts_with(n, "layers.")) {
            std::string_view r = n.substr(7);
            size_t dot = r.find('.');
            i64 slot = 0;
            bool num = dot != std::string_view::npos && dot > 0 && dot <= 9;
            for (size_t k = 0; num && k < dot; k++) {
                if (r[k] < '0' || r[k] > '9') num = false;
                else slot = slot * 10 + (r[k] - '0');
            }
            if (num && slot < c.n_slots) {
                const BlockSpec& b = c.blocks[(size_t)c.block_of_slot[(size_t)slot]];
                ok = known_leaf(c, b.mixer, b.ffn, true, r.substr(dot + 1));
            }
        }
        if (!ok) out.push_back(t.name);
    }
    return out;
}

} // namespace nc
