// pf_check.cpp — see pf_check.h. The gate is the one of src/model/check.cpp (compare / cmp_f).
#include "pf_check.h"

#include <algorithm>

namespace nc::prefill {

Checker::Checker(const ModelRef& m, GetF getf, GetI geti, const CheckConfig& cc, FILE* out)
    : m_(m), getf_(std::move(getf)), geti_(std::move(geti)), cc_(cc), out_(out) {}

void Checker::cmp_row(const std::string& fam, int block, int t, const std::string& key, const f32* a, size_t n) {
    std::vector<f32> b;
    if (!getf_(key, t, b)) return;
    if (b.size() != n) die("check: \"%s\" row %d: %zu values here, %zu in the reference", key.c_str(), t, n, b.size());
    double maxb = 0, sd = 0, sb = 0, md = 0;
    size_t wi = 0;
    bool fin = true;
    for (size_t i = 0; i < n; i++) maxb = std::max(maxb, std::fabs((double)b[i]));
    for (size_t i = 0; i < n; i++) {
        double d = std::fabs((double)a[i] - (double)b[i]);
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) { fin = false; d = INFINITY; }
        sd += d * d;
        sb += (double)b[i] * (double)b[i];
        if (d > md) { md = d; wi = i; }
    }
    const double arr = md == 0 ? 0 : (maxb > 0 ? md / maxb : INFINITY);
    const double l2 = sd == 0 ? 0 : (sb > 0 ? std::sqrt(sd / sb) : INFINITY);
    Fam& f = fam_[fam];
    f.n++;
    compared_++;
    if (arr >= f.array) { f.array = arr; f.block = block; f.t = t; }
    f.l2 = std::max(f.l2, l2);
    if ((!(arr <= cc_.tol) || !(l2 <= cc_.tol) || !fin) && first_fail_.empty()) {
        first_fail_ = strf("token %d, %s, key \"%s\": array-relative error %.3e, l2 error %.3e > tolerance %.1e; worst index %zu: here %.9g, reference %.9g "
                           "(max|reference| %.6g)%s",
                           t, block >= 0 ? strf("block %d (%c%c)", block, m_.blk[(size_t)block].spec.mixer, m_.blk[(size_t)block].spec.ffn ? m_.blk[(size_t)block].spec.ffn : ' ').c_str() : "head",
                           key.c_str(), arr, l2, cc_.tol, wi, (double)a[wi], (double)b[wi], maxb, fin ? "" : " [non-finite values]");
        if (!cc_.quiet) fprintf(out_, "  FIRST DIVERGENCE: %s\n", first_fail_.c_str());
    }
}

void Checker::capture(const char* key, int block, int t0, int nt, gpu::dptr src, int cols, int ld) {
    std::vector<f32> h((size_t)nt * ld);
    gpu::download(h.data(), src, h.size() * 4);
    const std::string k = block >= 0 ? strf("b%d.%s", block, key) : std::string(key);
    const bool moe = block >= 0 && m_.blk[(size_t)block].spec.ffn == 'E';
    for (int i = 0; i < nt; i++) {
        const f32* row = h.data() + (size_t)i * ld;
        const int t = t0 + i;
        cmp_row(key, block, t, k, row, (size_t)cols);
        if (moe && !strcmp(key, "routed")) routed_[{block, t}].assign(row, row + cols);
        if (moe && !strcmp(key, "shared")) {
            auto it = routed_.find({block, t});
            if (it != routed_.end()) {
                std::vector<f32> u2((size_t)cols);
                for (int c = 0; c < cols; c++) u2[(size_t)c] = it->second[(size_t)c] + row[c];      // as the engine's trace
                cmp_row("u2", block, t, strf("b%d.u2", block), u2.data(), u2.size());
                routed_.erase(it);
            }
        }
    }
}

void Checker::route_hook(int block, int t, const f32* logits, int* ids, f32* w) {
    const ModelConfig& c = *m_.cfg;
    const int K = c.top_k;
    std::vector<int> rid;
    if (!geti_(strf("b%d.ids", block), t, rid)) return;
    if ((int)rid.size() != K) die("check: b%d.ids has %zu ids per token", block, rid.size());
    const BlockRef& k = m_.blk[(size_t)block];
    const f32* bias = k.rbias && !k.rbias->empty() ? k.rbias->data() : nullptr;
    std::vector<int> before(ids, ids + K);
    double gap = 0;
    int r = cc_.follow ? route_follow(logits, bias, c.n_experts, K, c.routed_scale, c.bias_in_score_space, rid.data(), ids, w, cc_.follow_tol, &gap)
                       : (memcmp(rid.data(), ids, (size_t)K * 4) ? 3 : 0);
    if (r == 1) followed_++;
    if (r == 2) order_only_++;
    if (r == 3) {
        mismatch_++;
        if (first_fail_.empty())
            first_fail_ = cc_.follow ? strf("token %d, block %d, key \"b%d.ids\": expert ids differ (key gap %.3e > follow tolerance %.1e)", t, block, block, gap, (double)cc_.follow_tol)
                                    : strf("token %d, block %d, key \"b%d.ids\": expert ids differ (follow mode off)", t, block, block);
    }
    if (r && !cc_.quiet && notes_ < cc_.max_notes) {
        notes_++;
        std::string a, b;
        for (int j = 0; j < K; j++) { a += strf(" %d", rid[(size_t)j]); b += strf(" %d", before[(size_t)j]); }
        fprintf(out_, "  note: token %d block %d: expert ids differ (%s, key gap %.3e): reference [%s ] here [%s ]\n", t, block,
                r == 1 ? "near-tie, set differs: followed" : r == 2 ? "order only: followed" : "NOT a near-tie", gap, a.c_str() + 0, b.c_str());
    }
    fam_["ids"].n++;
    cmp_row("w", block, t, strf("b%d.w", block), w, (size_t)K);
}

void Checker::final_logits(int t, const f32* logits, int vocab) { cmp_row("final_logits", -1, t, "logits", logits, (size_t)vocab); }

void Checker::gdp_state(int block, gpu::GdpCore* core) {
    const gpu::GdpDims& d = gpu::gdp_dims(core);
    std::vector<f32> s = gpu::download_vec<f32>(gpu::gdp_S(core), (size_t)d.heads * d.dv * d.dk);
    std::vector<f32> h = gpu::download_vec<f32>(gpu::gdp_hist(core), (size_t)d.channels() * (d.conv - 1));
    cmp_row("gdpS", block, -1, strf("b%d.gdpS", block), s.data(), s.size());
    cmp_row("gdpH", block, -1, strf("b%d.gdpH", block), h.data(), h.size());
}

void Checker::report(FILE* f) const {
    static const char* const order[] = {"x", "xs", "logits", "ids", "w", "r", "y", "o", "u", "f", "z", "routed", "shared", "u2", "S", "h", "final_logits", "gdpS", "gdpH"};
    fprintf(f, "  %-13s %8s  %-30s %s\n", "family", "rows", "max array error (block, token)", "max l2 error");
    for (const char* fam : order) {
        auto it = fam_.find(fam);
        if (it == fam_.end()) continue;
        if (!strcmp(fam, "ids")) { fprintf(f, "  %-13s %8ld  exact, or followed near-tie\n", fam, it->second.n); continue; }
        fprintf(f, "  %-13s %8ld  %.3e (%3d, %5d)           %.3e\n", fam, it->second.n, it->second.array, it->second.block, it->second.t, it->second.l2);
    }
    fprintf(f, "  routing: %d followed near-tie(s) with a different SET, %d order-only difference(s), %d mismatch(es) (follow tolerance %.1e)\n", followed_,
            order_only_, mismatch_, (double)cc_.follow_tol);
    fprintf(f, "  check: %s (gate: array-relative and l2 error <= %.1e)%s%s\n", pass() ? "PASS" : "FAIL", cc_.tol, first_fail_.empty() ? "" : "\n  FIRST DIVERGENCE: ",
            first_fail_.c_str());
}

} // namespace nc::prefill
