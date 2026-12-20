// check.cpp — see check.h.
#include "check.h"

#include <algorithm>

namespace nc {

namespace {

struct Cmp {
    double elem = 0, array = 0, l2 = 0, maxb = 0, maxabs = 0;
    i64 elem_idx = 0, array_idx = 0;
    bool finite = true, ref_finite = true;
};

Cmp compare(const f32* a, const f32* b, size_t n, double floor) {
    Cmp r;
    for (size_t i = 0; i < n; i++) r.maxb = std::max(r.maxb, std::fabs((double)b[i]));
    double sd = 0, sb = 0;
    for (size_t i = 0; i < n; i++) {
        double d = std::fabs((double)a[i] - (double)b[i]);
        if (!std::isfinite(a[i])) { r.finite = false; d = INFINITY; }
        if (!std::isfinite(b[i])) { r.ref_finite = false; d = INFINITY; }      // a NaN difference would compare false everywhere
        sd += d * d;
        sb += (double)b[i] * (double)b[i];
        r.maxabs = std::max(r.maxabs, d);
        double den = std::fabs((double)b[i]) + floor * r.maxb;
        double ee = d == 0 ? 0 : (den > 0 ? d / den : INFINITY);
        double ea = d == 0 ? 0 : (r.maxb > 0 ? d / r.maxb : INFINITY);
        if (ee > r.elem) { r.elem = ee; r.elem_idx = (i64)i; }
        if (ea > r.array) { r.array = ea; r.array_idx = (i64)i; }
    }
    r.l2 = sd == 0 ? 0 : (sb > 0 ? std::sqrt(sd / sb) : INFINITY);
    return r;
}

std::string list_str(const std::vector<i64>& v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); i++) s += strf(i ? " %lld" : "%lld", (long long)v[i]);
    return s + "]";
}

void top5(const std::vector<f32>& lg, int out[5]) {
    std::vector<int> idx(lg.size());
    for (size_t i = 0; i < lg.size(); i++) idx[i] = (int)i;
    size_t k = std::min<size_t>(5, lg.size());
    std::partial_sort(idx.begin(), idx.begin() + (long long)k, idx.end(), [&](int x, int y) { return lg[(size_t)x] > lg[(size_t)y] || (lg[(size_t)x] == lg[(size_t)y] && x < y); });
    for (size_t i = 0; i < 5; i++) out[i] = i < k ? idx[i] : -1;
}

// The route hook of the checks (Engine::set_route_hook): called after the engine routed MoE block b of token *cur_t,
// before ExpertProvider::begin. When the engine's expert ids differ from the reference's, the difference is classified
// (near-tie or not, see check.h), counted in *res, reported, and at a near-tie the engine continues with the
// reference's selection (CheckOptions::follow_near_ties). The hook is host code only: it adds no synchronisation, so
// it is also used by the untraced passes (the engine's normal schedule).
Engine::RouteHook follow_hook(Engine& eng, const Npz& ref, const CheckOptions& o, const int* cur_t, CheckResult* res, FILE* out, const char* what) {
    const ModelConfig& c = eng.cfg();
    const std::string tag = what;
    return [&eng, &ref, &o, &c, cur_t, res, out, tag](int b, const f32* logits_e, int* ids_e, f32* w_e) {
        const std::string key = strf("b%d.ids", b);
        if (!ref.has(key)) return;
        std::vector<i64> rid = ref.row_int(key, *cur_t);
        if ((int)rid.size() != c.top_k) die("check: %s has %zu entries per token, expected top_k = %d", key.c_str(), rid.size(), c.top_k);
        bool same = true;
        std::vector<i64> eid((size_t)c.top_k);
        for (int j = 0; j < c.top_k; j++) { eid[(size_t)j] = ids_e[j]; same = same && rid[(size_t)j] == ids_e[j]; }
        if (same) return;
        std::vector<f32> rl = ref.row_f32(strf("b%d.logits", b), *cur_t);
        const std::vector<f32>& bias = eng.router_bias(b);
        auto keyv = [&](const f32* l, i64 e) {
            f32 v = (c.bias_in_score_space ? sigmoidf(l[(size_t)e]) : l[(size_t)e]) + (bias.empty() ? 0.0f : bias[(size_t)e]);
            return (double)(v != v ? INFINITY : v);
        };
        auto keyf = [&](i64 e) { return keyv(rl.data(), e); };
        double gap = 0, kerr = 0;
        for (int j = 0; j < c.top_k; j++) {
            double ka = keyf(rid[(size_t)j]), kb = keyf(eid[(size_t)j]);
            gap = std::max(gap, ka == kb ? 0.0 : std::fabs(ka - kb));
            // the engine's own key error on the experts involved: a selection can flip at a gap up to ~2x this
            if (logits_e)
                for (i64 e : {rid[(size_t)j], eid[(size_t)j]}) {
                    const double d = std::fabs(keyv(logits_e, e) - keyf(e));
                    kerr = std::max(kerr, d == d ? d : INFINITY);
                }
        }
        // near-tie: the gap is below 1e-6 (an fp32 rounding difference), or (CheckOptions::explained_ties) below twice the
        // engine's measured key error on these experts, that error itself being small (tie_key_cap): a key error of any
        // size would "explain" any routing difference
        const bool near = gap < 1e-6 || (o.explained_ties && gap <= 2.0 * kerr && kerr <= o.tie_key_cap);
        if (near) res->near_ties++;
        else res->route_mismatch++;
        if (!o.quiet)
            fprintf(out, "  note: %stoken %d block %d: expert ids differ (%s, largest reference-key gap at a differing rank %.3e, engine key error %.3e): "
                    "reference %s engine %s%s\n",
                    tag.c_str(), *cur_t, b, near ? "NEAR-TIE" : "NOT a near-tie", gap, kerr, list_str(rid).c_str(), list_str(eid).c_str(),
                    near && o.follow_near_ties ? " -> following the reference" : "");
        if (near && o.follow_near_ties) {
            std::vector<f32> rw = ref.row_f32(strf("b%d.w", b), *cur_t);
            for (int j = 0; j < c.top_k; j++) { ids_e[j] = (int)rid[(size_t)j]; w_e[j] = rw[(size_t)j]; }
        }
    };
}

} // namespace

int dump_blocks(const Npz& ref) {
    int n = 0;
    while (ref.has(strf("b%d.S", n))) n++;
    return n;
}

CheckResult check_against(Engine& eng, const Npz& ref, const CheckOptions& o, FILE* out) {
    CheckResult res;
    const ModelConfig& c = eng.cfg();
    if (!eng.options().trace) die("check: the engine must be created with EngineOptions::trace");
    const int nb = eng.n_run();
    if (dump_blocks(ref) != nb) die("check: the reference dump covers %d blocks but the engine runs %d (EngineOptions::max_blocks)", dump_blocks(ref), nb);
    std::vector<i64> ids = ref.read_int("ids");
    int T = (int)ids.size();
    if (o.max_tokens >= 0) T = std::min(T, o.max_tokens);
    if (T < 1) die("check: the reference dump has no tokens");
    {
        const NpzArray& lg = ref.info("logits");
        if (lg.shape.size() != 2 || lg.shape[0] < T || lg.shape[1] != c.vocab)
            die("check: reference logits have the wrong shape (a --lite dump cannot be used: it has no per-token rows)");
    }
    res.blocks = nb;
    eng.reset();

    int cur_t = 0;
    eng.set_route_hook(follow_hook(eng, ref, o, &cur_t, &res, out, ""));

    std::vector<double> s_elem((size_t)nb, 0.0), s_arr((size_t)nb, 0.0);
    std::vector<double> lg_elem, lg_arr, lg_l2, lg_abs;
    bool failed = false;
    const Trace& tr = eng.trace();

    auto cmp_f = [&](const char* fam, int b, int t, const std::string& key) -> bool {
        auto it = tr.f.find(key);
        if (it == tr.f.end()) die("check: the engine trace has no \"%s\"", key.c_str());
        if (!ref.has(key)) die("check: the reference dump has no \"%s\"", key.c_str());
        const std::vector<f32>& a = it->second;
        std::vector<f32> rb = ref.row_f32(key, t);
        if (rb.size() != a.size()) die("check: \"%s\": the engine has %zu values per token, the reference %zu", key.c_str(), a.size(), rb.size());
        Cmp r = compare(a.data(), rb.data(), a.size(), o.floor);
        FamilyStat& fs = res.fam[fam];
        fs.arrays++;
        if (r.elem >= fs.elem) { fs.elem = r.elem; fs.elem_block = b; fs.elem_token = t; }
        if (r.array >= fs.array) { fs.array = r.array; fs.array_block = b; fs.array_token = t; }
        fs.l2 = std::max(fs.l2, r.l2);
        if (!strcmp(fam, "S")) { s_elem[(size_t)b] = std::max(s_elem[(size_t)b], r.elem); s_arr[(size_t)b] = std::max(s_arr[(size_t)b], r.array); }
        if (!strcmp(fam, "final_logits")) { lg_elem.push_back(r.elem); lg_arr.push_back(r.array); lg_l2.push_back(r.l2); lg_abs.push_back(r.maxabs); }
        // gate: the selected measure AND (array gate) the l2 error of the array as a vector, so that an error spread over
        // many small elements cannot hide behind one large element
        const double g = o.gate_elem ? r.elem : r.array;
        const double tol = !strcmp(fam, "final_logits") ? o.logits_tol() : o.tol;
        const bool l2_bad = !o.gate_elem && !(r.l2 <= tol);
        if (!(g <= tol) || l2_bad || !r.finite || !r.ref_finite) {
            const i64 wi = o.gate_elem ? r.elem_idx : r.array_idx;
            res.first_fail = strf("token %d, %s, key \"%s\": %s error %.3e > tolerance %.1e; worst index %lld: engine %.9g, reference %.9g "
                                  "(max|reference| of the array %.6g; %s error %.3e; l2 error %.3e)%s%s",
                                  t, b >= 0 ? strf("block %d (%c%c)", b, c.blocks[(size_t)b].mixer, c.blocks[(size_t)b].ffn ? c.blocks[(size_t)b].ffn : ' ').c_str() : "head",
                                  key.c_str(), o.gate_elem ? "element-wise" : "array-relative", g, tol, (long long)wi, (double)a[(size_t)wi],
                                  (double)rb[(size_t)wi], r.maxb, o.gate_elem ? "array-relative" : "element-wise", o.gate_elem ? r.array : r.elem, r.l2,
                                  r.finite ? "" : " [non-finite engine values]", r.ref_finite ? "" : " [non-finite REFERENCE values]");
            return false;
        }
        return true;
    };

    for (int t = 0; t < T && !failed; t++) {
        cur_t = t;
        eng.step((int)ids[(size_t)t], true);
        res.tokens = t + 1;
        for (int b = 0; b < nb && !failed; b++) {
            const BlockSpec& sp = c.blocks[(size_t)b];
            auto key = [&](const char* leaf) { return strf("b%d.%s", b, leaf); };
            auto chk = [&](const char* leaf) { if (!failed && !cmp_f(leaf, b, t, key(leaf))) failed = true; };
            chk("x");
            if (sp.ffn == 'E') {
                chk("xs");
                chk("logits");
                if (!failed) {
                    std::vector<i64> rid = ref.row_int(key("ids"), t);
                    const std::vector<int>& eid = tr.i.at(key("ids"));
                    bool same = rid.size() == eid.size();
                    for (size_t j = 0; same && j < rid.size(); j++) same = rid[j] == eid[j];
                    res.fam["ids"].arrays++;
                    if (!same) {
                        std::vector<i64> e64(eid.begin(), eid.end());
                        res.first_fail = strf("token %d, block %d, key \"%s\": expert ids differ: reference %s engine %s (see the note above for the key gap)",
                                              t, b, key("ids").c_str(), list_str(rid).c_str(), list_str(e64).c_str());
                        failed = true;
                    }
                }
                chk("w");
                chk("r");
            }
            if (sp.mixer == 'M') chk("y");
            else {
                auto it = tr.i.find(key("sel"));
                if (!failed && it != tr.i.end() && ref.has(key("sel"))) {
                    std::vector<i64> rs = ref.row_int(key("sel"), t);
                    bool same = rs.size() >= it->second.size();
                    for (size_t j = 0; same && j < it->second.size(); j++) same = rs[j] == it->second[j];
                    res.fam["sel"].arrays++;
                    if (!same) {
                        res.sel_mismatch++;
                        if (!o.quiet) fprintf(out, "  note: token %d block %d: sparse-attention selection differs from the reference\n", t, b);
                    }
                }
                chk("o");
            }
            chk("u");
            if (sp.ffn) chk("f");
            if (sp.ffn == 'E') { chk("z"); chk("routed"); chk("shared"); }
            if (sp.ffn) chk("u2");
            chk("S");
        }
        if (!failed && !cmp_f("h", -1, t, "h")) failed = true;
        if (!failed) {
            // final logits: compared under the family name "final_logits" (the router logits use "logits")
            if (!cmp_f("final_logits", -1, t, "logits")) failed = true;
            const std::vector<f32>& a = tr.f.at("logits");
            std::vector<f32> rb = ref.row_f32("logits", t);
            int ta[5], tb[5];
            top5(a, ta);
            top5(rb, tb);
            if (ta[0] == tb[0]) res.argmax_agree++;
            else if (!o.quiet) fprintf(out, "  note: token %d: argmax differs: engine %d (%.4f), reference %d (%.4f)\n", t, ta[0], (double)a[(size_t)ta[0]], tb[0], (double)rb[(size_t)tb[0]]);
            if (t == T - 1) {
                res.last_top5_same = true;
                for (int i = 0; i < 5; i++) res.last_top5_same = res.last_top5_same && ta[i] == tb[i];
                res.last_logits_elem = lg_elem.back();
                res.last_logits_array = lg_arr.back();
                res.last_logits_l2 = lg_l2.back();
                res.last_logits_abs = lg_abs.back();
                if (!o.quiet) {
                    fprintf(out, "  last token (row %d) top-5:  engine   ", t);
                    for (int i = 0; i < 5 && ta[i] >= 0; i++) fprintf(out, " %d (%.4f)", ta[i], (double)a[(size_t)ta[i]]);
                    fprintf(out, "\n                              reference");
                    for (int i = 0; i < 5 && tb[i] >= 0; i++) fprintf(out, " %d (%.4f)", tb[i], (double)rb[(size_t)tb[i]]);
                    fprintf(out, "\n");
                }
            }
        }
    }
    eng.set_route_hook(nullptr);
    for (double v : lg_abs) res.logits_abs = std::max(res.logits_abs, v);
    res.pass = !failed && res.route_mismatch == 0;

    if (!o.quiet) {
        fprintf(out, "  compared %d of %lld tokens x %d blocks; error = max over arrays; elem = max|a-b|/(|b|+%.0e*max|b|), array = max|a-b|/max|b|, l2 = |a-b|_2/|b|_2\n",
                res.tokens, (long long)ids.size(), nb, o.floor);
        fprintf(out, "  %-13s %7s  %-28s %-29s %s\n", "family", "arrays", "max elem error (block,token)", "max array error (block,token)", "max l2 error");
        static const char* const order[] = {"x", "xs", "logits", "ids", "w", "r", "y", "sel", "o", "u", "f", "z", "routed", "shared", "u2", "S", "h", "final_logits"};
        for (const char* fam : order) {
            auto it = res.fam.find(fam);
            if (it == res.fam.end()) continue;
            const FamilyStat& fs = it->second;
            if (!strcmp(fam, "ids") || !strcmp(fam, "sel"))
                fprintf(out, "  %-13s %7ld  exact match required%s\n", fam, fs.arrays, !strcmp(fam, "sel") ? strf(" (%d differ)", res.sel_mismatch).c_str() : "");
            else
                fprintf(out, "  %-13s %7ld  %.3e (%2d,%3d)           %.3e (%2d,%3d)            %.3e\n", fam, fs.arrays, fs.elem, fs.elem_block, fs.elem_token,
                        fs.array, fs.array_block, fs.array_token, fs.l2);
        }
        if (o.per_block) {
            fprintf(out, "  streams after each block, max over tokens (array error | elem error):\n");
            for (int b = 0; b < nb; b++)
                fprintf(out, "    b%-2d %c%c %.2e | %.2e%s", b, c.blocks[(size_t)b].mixer, c.blocks[(size_t)b].ffn ? c.blocks[(size_t)b].ffn : ' ', s_arr[(size_t)b],
                        s_elem[(size_t)b], (b % 4 == 3 || b == nb - 1) ? "\n" : "  ");
            if (!lg_arr.empty()) {
                fprintf(out, "  final logits, array error per token:");
                for (size_t i = 0; i < lg_arr.size(); i++) fprintf(out, " %.1e", lg_arr[i]);
                fprintf(out, "\n");
            }
        }
        if (!lg_abs.empty() && (int)lg_abs.size() == res.tokens) {
            fprintf(out, "  final logits: max |engine - reference| over all rows %.3e (logit units); last row: abs %.3e, array %.3e, l2 %.3e, elem %.3e\n",
                    res.logits_abs, res.last_logits_abs, res.last_logits_array, res.last_logits_l2, res.last_logits_elem);
        }
        fprintf(out, "  routing: %d near-tie%s (%s), %d other mismatch%s; argmax of the final logits equal on %d of %d rows; last-row top-5 %s\n", res.near_ties,
                res.near_ties == 1 ? "" : "s", o.follow_near_ties ? "reference selection followed" : "not followed", res.route_mismatch,
                res.route_mismatch == 1 ? "" : "es", res.argmax_agree, res.tokens, res.last_top5_same ? "identical" : "DIFFERENT");
        if (!res.first_fail.empty()) fprintf(out, "  FIRST DIVERGENCE: %s\n", res.first_fail.c_str());
    }
    if (!o.quiet) fprintf(out, "  check: %s (gate: %s error <= %.1e, final logits <= %.1e%s)\n", res.pass ? "PASS" : "FAIL", o.gate_elem ? "element-wise" : "array-relative and l2", o.tol, o.logits_tol(), o.explained_ties ? "; routing differences within 2x the engine key error count as near-ties" : "");
    return res;
}

CheckResult check_logits_untraced(Engine& eng, const Npz& ref, const CheckOptions& o, bool last_only, FILE* out) {
    CheckResult res;
    const ModelConfig& c = eng.cfg();
    if (dump_blocks(ref) != eng.n_run()) die("check: the reference dump covers %d blocks but the engine runs %d", dump_blocks(ref), eng.n_run());
    std::vector<i64> ids = ref.read_int("ids");
    int T = (int)ids.size();
    if (o.max_tokens >= 0) T = std::min(T, o.max_tokens);
    if (T < 1) die("check: the reference dump has no tokens");
    const NpzArray& lg = ref.info("logits");
    if (lg.shape.size() != 2 || lg.shape[0] < T || lg.shape[1] != c.vocab) die("check: reference logits have the wrong shape");
    const bool was_trace = eng.options().trace;
    eng.set_trace(false);
    // Routing near-ties are followed here exactly as in the traced pass (the hook is host code: the schedule is the
    // normal one). Without it one near-tie at the rank-top_k boundary puts another expert into the set and the logits
    // of that token differ by ~1e-2 (seen with FP8 caches on the real model: 0.19 logit units at a key gap of 2e-5).
    int cur_t = 0;
    if (o.follow_near_ties) eng.set_route_hook(follow_hook(eng, ref, o, &cur_t, &res, out, last_only ? "untraced (prefill) " : "untraced "));
    else eng.set_route_hook(nullptr);
    eng.reset();
    res.blocks = eng.n_run();
    bool failed = false;
    int rows = 0;
    double worst_arr = 0, worst_l2 = 0;
    for (int t = 0; t < T; t++) {
        const bool want = !last_only || t == T - 1;
        cur_t = t;
        const f32* a = eng.step((int)ids[(size_t)t], want);
        res.tokens = t + 1;
        if (!want) {
            if (a) die("check: step(want_logits = false) returned logits");
            continue;
        }
        if (!a) die("check: step(want_logits = true) returned no logits");
        std::vector<f32> av(a, a + c.vocab), rb = ref.row_f32("logits", t);
        Cmp r = compare(av.data(), rb.data(), av.size(), o.floor);
        rows++;
        worst_arr = std::max(worst_arr, r.array);
        worst_l2 = std::max(worst_l2, r.l2);
        res.logits_abs = std::max(res.logits_abs, r.maxabs);
        int ta[5], tb[5];
        top5(av, ta);
        top5(rb, tb);
        if (ta[0] == tb[0]) res.argmax_agree++;
        if (t == T - 1) {
            res.last_top5_same = true;
            for (int i = 0; i < 5; i++) res.last_top5_same = res.last_top5_same && ta[i] == tb[i];
            res.last_logits_elem = r.elem;
            res.last_logits_array = r.array;
            res.last_logits_l2 = r.l2;
            res.last_logits_abs = r.maxabs;
            res.last_row = av;
        }
        if ((!(r.array <= o.logits_tol()) || !(r.l2 <= o.logits_tol()) || !r.finite || !r.ref_finite) && !failed) {
            failed = true;
            res.first_fail = strf("token %d, final logits (untraced): array-relative error %.3e, l2 error %.3e > tolerance %.1e; worst index %lld: engine %.9g, "
                                  "reference %.9g", t, r.array, r.l2, o.logits_tol(), (long long)r.array_idx, (double)av[(size_t)r.array_idx], (double)rb[(size_t)r.array_idx]);
        }
    }
    eng.set_trace(was_trace);
    eng.set_route_hook(nullptr);
    res.pass = !failed && rows > 0 && res.route_mismatch == 0;
    FamilyStat& fs = res.fam["final_logits"];
    fs.arrays = rows;
    fs.array = worst_arr;
    fs.l2 = worst_l2;
    fprintf(out, "  untraced (%s): %d tokens, %d logit row%s compared: max array error %.3e, max l2 error %.3e, max |diff| %.3e logit units; argmax equal on %d of %d; "
                 "routing: %d near-tie%s followed, %d other mismatch%s; last-row top-5 %s: %s%s%s\n",
            last_only ? "prefill without logits, logits at the last token" : "logits at every token", res.tokens, rows, rows == 1 ? "" : "s", worst_arr, worst_l2,
            res.logits_abs, res.argmax_agree, rows, res.near_ties, res.near_ties == 1 ? "" : "s", res.route_mismatch, res.route_mismatch == 1 ? "" : "es",
            res.last_top5_same ? "identical" : "DIFFERENT", res.pass ? "PASS" : "FAIL", res.first_fail.empty() ? "" : " - ", res.first_fail.c_str());
    return res;
}

bool is_long_dump(const Npz& ref) { return ref.has("nblocks") && ref.has("logit_rows") && ref.has("sparse_rows"); }

CheckResult check_long(Engine& eng, const Npz& ref, const CheckOptions& o, FILE* out) {
    CheckResult res;
    const ModelConfig& c = eng.cfg();
    if (!is_long_dump(ref)) die("check_long: not a dump of tools/kv_lref.py (needs nblocks, logit_rows, sparse_rows)");
    const int nb = (int)ref.read_int("nblocks")[0];
    if (nb != eng.n_run()) die("check_long: the dump covers %d blocks but the engine runs %d (EngineOptions::max_blocks)", nb, eng.n_run());
    std::vector<i64> ids = ref.read_int("ids");
    const int T = (int)ids.size();
    std::vector<i64> lrows = ref.read_int("logit_rows"), srows = ref.read_int("sparse_rows");
    const NpzArray& lg = ref.info("logits");
    if (lg.shape.size() != 2 || lg.shape[0] != (i64)lrows.size() || lg.shape[1] != c.vocab) die("check_long: logits / logit_rows shapes do not match");
    std::vector<int> lrow_of((size_t)T, -1), srow_of((size_t)T, -1);
    for (size_t i = 0; i < lrows.size(); i++) { if (lrows[i] < 0 || lrows[i] >= T) die("check_long: logit row %lld", (long long)lrows[i]); lrow_of[(size_t)lrows[i]] = (int)i; }
    for (size_t i = 0; i < srows.size(); i++) { if (srows[i] < 0 || srows[i] >= T) die("check_long: sparse row %lld", (long long)srows[i]); srow_of[(size_t)srows[i]] = (int)i; }
    // every sparse row's selection + boundary margin (optional): b{b}.asel / b{b}.amargin of all_sparse_rows
    std::vector<int> arow_of((size_t)T, -1);
    const bool have_all = ref.has("all_sparse_rows");
    if (have_all) {
        std::vector<i64> ar = ref.read_int("all_sparse_rows");
        for (size_t i = 0; i < ar.size(); i++) { if (ar[i] < 0 || ar[i] >= T) die("check_long: sparse row %lld", (long long)ar[i]); arow_of[(size_t)ar[i]] = (int)i; }
    }
    std::vector<u8> row_seldiff((size_t)T, 0);      // some attention block selected differently at this row
    std::map<int, std::vector<f32>> amargin;
    int over_tol = 0, over_explained = 0, argmax_explained = 0, last_diff = -1000000000, over_first = -1, over_last = -1;
    // A flip changes the attention output of its row; the recurrent GDP state carries that change into the following
    // rows, where it decays. Rows within FLIP_WINDOW rows after a differing selection count as explained.
    const int FLIP_WINDOW = 256;
    double margin_max = 0;                          // max reference boundary margin over the rows whose selection differs
    std::vector<int> att;
    for (int b = 0; b < nb; b++)
        if (c.blocks[(size_t)b].mixer == '*') {
            if (!srows.empty() && !ref.has(strf("b%d.lsel", b))) die("check_long: the dump has no b%d.lsel", b);
            if (have_all) amargin[b] = ref.read_f32(strf("b%d.amargin", b));
            att.push_back(b);
        }
    const bool was_trace = eng.options().trace;
    eng.set_route_hook(nullptr);
    eng.reset();
    res.blocks = nb;
    bool failed = false;
    double worst_arr = 0, worst_l2 = 0;
    int rows = 0, sel_lines = 0;
    Timer tm;
    for (int t = 0; t < T; t++) {
        const int li = lrow_of[(size_t)t], si = srow_of[(size_t)t], ai = arow_of[(size_t)t];
        eng.set_trace(si >= 0 || ai >= 0);
        eng.set_trace_scores(si >= 0);
        const f32* a = eng.step((int)ids[(size_t)t], li >= 0);
        res.tokens = t + 1;
        if (ai >= 0 && si < 0) {          // selection only (no scores recorded for this row): compare, take the margin
            const int L = t + 1;
            for (int b : att) {
                auto is = eng.trace().i.find(strf("b%d.sel", b));
                if (is == eng.trace().i.end()) die("check_long: no sparse trace of block %d at row %d", b, t);
                std::vector<i64> sr = ref.row_int(strf("b%d.asel", b), ai);
                std::vector<int> se = is->second;
                std::sort(se.begin(), se.end());
                if (se.size() != sr.size()) die("check_long: selection sizes at row %d block %d", t, b);
                long sw = 0;
                for (size_t j = 0; j < se.size(); j++) if (std::find(sr.begin(), sr.end(), (i64)se[j]) == sr.end()) sw++;
                (void)L;
                res.sel_rows++;
                if (sw == 0) { res.sel_identical++; continue; }
                res.sel_swapped += sw;
                res.sel_mismatch++;
                row_seldiff[(size_t)t] = 1;
                const double mg = amargin[b][(size_t)ai];
                margin_max = std::max(margin_max, mg);
                if (mg == 0) res.exact_tie_rows++;
                if (!o.quiet && sel_lines++ < 20)
                    fprintf(out, "  note: row %d block %d: %ld position%s selected differently; reference boundary margin (k-th - (k+1)-th score) "
                                 "%.3e of max|score|\n", t, b, sw, sw == 1 ? "" : "s", mg);
            }
        }
        if (si >= 0) {
            const int L = t + 1;
            for (int b : att) {
                const Trace& tr = eng.trace();
                auto is = tr.i.find(strf("b%d.sel", b));
                auto fs = tr.f.find(strf("b%d.score", b));
                if (is == tr.i.end() || fs == tr.f.end()) die("check_long: no sparse trace of block %d at row %d (context %d, idx_topk %d)", b, t, L, c.idx_topk);
                const std::vector<int>& se = is->second;
                const std::vector<f32>& sc = fs->second;
                std::vector<i64> sr = ref.row_int(strf("b%d.lsel", b), si);
                std::vector<f32> rs = ref.row_f32(strf("b%d.lscore", b), si);
                if ((int)sc.size() != L || (int)rs.size() < L || se.size() != sr.size()) die("check_long: score / selection sizes at row %d block %d", t, b);
                Cmp r = compare(sc.data(), rs.data(), (size_t)L, o.floor);
                res.score_err = std::max(res.score_err, r.array);
                res.score_abs = std::max(res.score_abs, r.maxabs);
                res.fam["score"].arrays++;
                if (!r.finite || !r.ref_finite) {        // reported, not gated (see check.h); non-finite scores fail
                    if (!failed) res.first_fail = strf("row %d, block %d: non-finite indexer scores", t, b);
                    failed = true;
                }
                res.sel_rows++;
                std::vector<u8> in_e((size_t)L, 0), in_r((size_t)L, 0);
                for (int p : se) { if (p < 0 || p >= L) die("check_long: engine selected position %d at context %d", p, L); in_e[(size_t)p] = 1; }
                for (i64 p : sr) { if (p < 0 || p >= L) die("check_long: reference selected position %lld at context %d", (long long)p, L); in_r[(size_t)p] = 1; }
                long sw = 0;
                double hi_out = -INFINITY, lo_in = INFINITY;     // reference scores: best one the engine left out, worst one it took instead
                for (int p = 0; p < L; p++) {
                    if (in_e[(size_t)p] && !in_r[(size_t)p]) { sw++; lo_in = std::min(lo_in, (double)rs[(size_t)p]); }
                    if (in_r[(size_t)p] && !in_e[(size_t)p]) hi_out = std::max(hi_out, (double)rs[(size_t)p]);
                }
                if (sw == 0) { res.sel_identical++; continue; }
                res.sel_swapped += sw;
                res.sel_mismatch++;
                row_seldiff[(size_t)t] = 1;
                const double gap = (hi_out - lo_in) / (r.maxb > 0 ? r.maxb : 1.0);
                margin_max = std::max(margin_max, gap);
                res.swap_gap = std::max(res.swap_gap, gap);
                if (hi_out == lo_in) res.exact_tie_rows++;
                if (!o.quiet && sel_lines++ < 20)
                    fprintf(out, "  note: row %d block %d: %ld position%s selected differently; reference-score gap %.3e (relative %.3e); engine score error of the "
                                 "row %.3e (relative %.3e)\n", t, b, sw, sw == 1 ? "" : "s", hi_out - lo_in, gap, r.maxabs, r.array);
            }
        }
        if (li >= 0) {
            if (!a) die("check_long: step(want_logits = true) returned no logits");
            std::vector<f32> av(a, a + c.vocab), rb = ref.row_f32("logits", li);
            Cmp r = compare(av.data(), rb.data(), av.size(), o.floor);
            rows++;
            worst_arr = std::max(worst_arr, r.array);
            worst_l2 = std::max(worst_l2, r.l2);
            res.logits_abs = std::max(res.logits_abs, r.maxabs);
            int ta[5], tb[5];
            top5(av, ta);
            top5(rb, tb);
            const bool over = !(r.array <= o.tol) || !(r.l2 <= o.tol) || !r.finite || !r.ref_finite;
            for (int u = std::max(0, t - FLIP_WINDOW); u <= t; u++) if (row_seldiff[(size_t)u]) last_diff = u;
            const bool expl = t - last_diff <= FLIP_WINDOW;
            if (ta[0] == tb[0]) res.argmax_agree++;
            else if (expl && r.finite) argmax_explained++;
            else if (!failed) { failed = true; res.first_fail = strf("row %d: argmax differs: engine %d, reference %d", t, ta[0], tb[0]); }
            if (over) {
                over_tol++;
                if (over_first < 0) over_first = t;
                over_last = t;
                if (expl && r.finite && r.ref_finite) over_explained++;
                else if (!failed) {
                    failed = true;
                    res.first_fail = strf("row %d: final logits array-relative error %.3e, l2 error %.3e > tolerance %.1e (no selection difference in this row "
                                          "or the %d rows before)", t, r.array, r.l2, o.tol, FLIP_WINDOW);
                }
            }
            if (t == T - 1) {
                res.last_top5_same = true;
                for (int i = 0; i < 5; i++) res.last_top5_same = res.last_top5_same && ta[i] == tb[i];
                res.last_logits_array = r.array;
                res.last_logits_l2 = r.l2;
                res.last_logits_abs = r.maxabs;
                res.last_row = av;
                if (!o.quiet) {
                    fprintf(out, "  last row %d top-5: engine   ", t);
                    for (int i = 0; i < 5; i++) fprintf(out, " %d (%.4f)", ta[i], (double)av[(size_t)ta[i]]);
                    fprintf(out, "\n                     reference");
                    for (int i = 0; i < 5; i++) fprintf(out, " %d (%.4f)", tb[i], (double)rb[(size_t)tb[i]]);
                    fprintf(out, "\n");
                }
            }
        }
        if (!o.quiet && T >= 1000 && (t + 1) % 1000 == 0) { fprintf(out, "  ... %d of %d tokens (%.1f s)\n", t + 1, T, tm.sec()); fflush(out); }
    }
    eng.set_trace(was_trace);
    eng.set_trace_scores(true);
    // a differing selection must be a near-tie: its reference boundary margin below 1e-3 of max|score|
    const bool near_ok = margin_max <= 1e-3;
    if (!near_ok && !failed) {
        failed = true;
        res.first_fail = strf("a sparse selection differs at a reference margin of %.3e of max|score| (not a near-tie)", margin_max);
    }
    res.swap_gap = margin_max;
    res.pass = !failed && rows == (int)lrows.size() && rows > 0;
    FamilyStat& fs = res.fam["final_logits"];
    fs.arrays = rows;
    fs.array = worst_arr;
    fs.l2 = worst_l2;
    fprintf(out, "  long sequence: %d tokens (idx_topk %d), %d blocks; logits of %d rows: max array error %.3e, max l2 error %.3e, max |diff| %.3e logit units, "
                 "argmax equal on %d of %d, last-row top-5 %s\n", T, c.idx_topk, nb, rows, worst_arr, worst_l2, res.logits_abs, res.argmax_agree, rows,
            res.last_top5_same ? "identical" : "DIFFERENT");
    fprintf(out, "  logits rows beyond the tolerance: %d (rows %d..%d; %d of them within %d rows after a differing selection); argmax differences in "
                 "such rows: %d\n", over_tol, over_first, over_last, over_explained, FLIP_WINDOW, argmax_explained);
    fprintf(out, "  sparse selections: %d (row, attention block) pairs compared, %d identical, %d differ (%ld positions in total, %d of them at an exact "
                 "reference tie); max reference margin / gap of a difference %.3e of max|score| (near-tie limit 1e-3); indexer scores (rows with "
                 "scores): max array error %.3e, max |diff| %.3e\n", res.sel_rows, res.sel_identical, res.sel_mismatch, res.sel_swapped, res.exact_tie_rows,
            res.swap_gap, res.score_err, res.score_abs);
    fprintf(out, "  check (long): %s%s%s (gate: logits array/l2 error <= %.1e and argmax equal on every compared row, except rows whose selection differs at "
                 "a near-tie; %.1f s)\n", res.pass ? "PASS" : "FAIL",
            res.first_fail.empty() ? "" : " - FIRST FAILURE: ", res.first_fail.c_str(), o.tol, tm.sec());
    return res;
}

} // namespace nc
