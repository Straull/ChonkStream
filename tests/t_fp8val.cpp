// t_fp8val - kernel-level validation of the FP8 attention caches on the REAL model with IDENTICAL inputs.
// The end-to-end comparison with ref/ncref.py cannot validate the FP8 path
// beyond 2,048 tokens (one E4M3 rounding flip, amplified over 40 blocks, separates the two runs); this tool instead
// captures what the engine's attention module produces and lets tools/fp8val.py recompute it independently from the
// very same inputs and bytes.
//
//   t_fp8val --ids-file F --n N --out P [--ram-gb X] [--usage U] [--every S] [--dense-samples a,b,c] [--ckpt DIR]
//            [--params FILE] [--threads T] [--kv fp8|fp32] [--mutate M]
//
// What it does
//   1. Builds the engine exactly as `nc run/logits` does (tier provider, progressive caches of 262,144 tokens,
//      FP8 K / V / indexer-key caches and FP8 indexer query unless --kv fp32), with trace mode on.
//   2. Creates, for each of the 8 attention blocks, two MIRROR cores with the engine's own attention module
//      (src/gpu/attn): F = the engine's options (same max_ctx, same FP8 flags, same module and scratch) and
//      R = fp32 caches + fp32 indexer query. The projections are uploaded from the checkpoint by load_block() and run
//      with the engine's own mat-vec (gpu::mv) and LayerNorm (gpu::layernorm).
//   3. Feeds the first N ids one at a time. After every engine step, for every attention block b: x = the engine's
//      traced mixer input "b{b}.x"; qkv = wqkv x, ikw = idx_wkw x, iq = idx_wq LN(x); attn_step on F and on R.
//      The output of F must be BIT-IDENTICAL to the engine's traced "b{b}.o" at every row, and in the sparse regime
//      its selection == "b{b}.sel" and its scores == "b{b}.score" bit for bit: that proves F holds exactly the engine's
//      cache bytes (the engine exposes no accessor to its AttCore; see the report).
//   4. Writes P.kv8 / P.ik8 (F's cache rows, raw bytes as attn_export gives them, layer-major), P.f32 (R's fp32 rows
//      K | V | IK, layer-major: the exact unquantised rows), P.samp (sampled rows: q, ikw, iq before quantisation,
//      F's output / selection / scores, R's output), P.meta (sizes), and prints the mirror statistics.
//   5. At EVERY sparse row of every block, the engine's traced selection is compared with an exact
//      top-k computed on the CPU from the engine's own traced fp32 scores (ties -> lower position, NaN as -inf, -0 == +0):
//      the selection kernel is checked on all rows, not only on the sampled ones that fp8val.py recomputes.
// Exit code 0 iff the mirror is exact (every o, sel and score identical) and every selection is the exact top-k.
//
// Negative control (--mutate M, a bit mask): the MIRROR is made deliberately wrong and the run MUST end with
// "MIRROR: DIFFERS" and exit code 1; a run that still says EXACT means the comparison cannot fail.
//   1 = the mirror of the first attention block gets x with its largest element moved by one fp32 ulp at token 7 only
//       (the smallest possible input difference; with element 0 instead, a small one, no output bit changed)
//   2 = the mirror F is created without the FP8 indexer query (keys FP8, query fp32): scores must differ once sparse
//   4 = ONE cache row differs: in the mirror of the first attention block the largest |K| value of token 7 is
//       multiplied by 1.5 before the row is appended; every later row that attends row 7 must differ
#define NOMINMAX
#include <windows.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <set>

#include "cpu/cpuexp.h"
#include "gpu/attn.h"
#include "gpu/linear.h"
#include "load/dense.h"
#include "model/engine.h"
#include "tier/tier.h"
#include "tier/tprov.h"

using namespace nc;

static std::map<std::string, std::string> g_args;
static bool has(const char* k) { return g_args.count(k) != 0; }
static std::string str(const char* k, const std::string& d = "") { auto it = g_args.find(k); return it == g_args.end() ? d : it->second; }
static double num(const char* k, double d) { auto it = g_args.find(k); return it == g_args.end() ? d : atof(it->second.c_str()); }

static std::vector<int> read_ids(const std::string& path) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) die("cannot read %s", path.c_str());
    std::string t;
    char buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) t.append(buf, n);
    fclose(f);
    std::vector<int> ids;
    const char* p = t.c_str();
    while (*p) {
        while (*p && !(*p >= '0' && *p <= '9')) p++;
        if (!*p) break;
        ids.push_back((int)strtol(p, (char**)&p, 10));
    }
    return ids;
}

static void wfile(FILE* f, const void* p, size_t n, const std::string& name) {
    if (n && fwrite(p, 1, n, f) != n) die("write error on %s", name.c_str());
}

struct Mirror {
    int block = -1;
    gpu::Mat wqkv{}, idx_wq{}, idx_wkw{};
    gpu::dptr qn_w = 0, qn_b = 0;
    gpu::AttCore* F = nullptr;
    gpu::AttCore* R = nullptr;
};

int main(int argc, char** argv) {
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a.rfind("--", 0) != 0) die("unexpected argument %s", a.c_str());
        a = a.substr(2);
        if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) g_args[a] = argv[++i];
        else g_args[a] = "1";
    }
    if (!has("ids-file") || !has("out") || !has("n")) die("usage: t_fp8val --ids-file F --n N --out PREFIX [--ram-gb X] [--usage U] [--every S]");
    const std::string out = str("out");
    std::string ck_dir = str("ckpt");
    if (ck_dir.empty()) { const char* e = getenv("NC_CKPT"); if (e) ck_dir = e; }
    if (ck_dir.empty()) die("no checkpoint (--ckpt or NC_CKPT)");
    std::vector<int> ids = read_ids(str("ids-file"));
    const int N = (int)num("n", 0);
    if (N < 1 || N > (int)ids.size()) die("--n %d outside 1..%zu", N, ids.size());
    ids.resize((size_t)N);
    const int every = (int)num("every", 97);
    const bool fp8 = str("kv", "fp8") == "fp8";
    const int mutate = (int)num("mutate", 0);

    Checkpoint ck = Checkpoint::open(ck_dir, str("params"));
    const ModelConfig& c = ck.cfg;
    const int topk = c.idx_topk, H = c.dim;
    for (int id : ids) if (id < 0 || id >= c.vocab) die("token id %d out of range", id);

    // ---- sampled rows: a few dense ones, then from L = topk + 1 every `every` tokens (and the last row)
    std::set<int> samp;
    {
        std::string ds = str("dense-samples", "0,100,1000,2047");
        for (const char* p = ds.c_str(); *p;) {
            while (*p == ',') p++;
            if (!*p) break;
            int v = (int)strtol(p, (char**)&p, 10);
            if (v < N) samp.insert(v);
        }
        for (int t = topk; t < N; t += every) samp.insert(t);
        if (N - 1 >= topk) samp.insert(N - 1);
    }

    // ---- engine, exactly as open_session() of src/main.cpp for run / logits with the tier provider
    const size_t rec = expert_bytes(c);
    const size_t n_exp = (size_t)c.n_moe * (size_t)c.n_experts;
    EngineOptions eo;
    eo.max_ctx = 262144;
    eo.kv_fp8 = fp8;
    eo.iq_fp8 = fp8;
    eo.kv_grow = true;
    eo.vram_headroom = (size_t)1024 << 20;
    eo.vram_reserve = (size_t)1024 << 20;
    eo.vram_slots = -1;
    eo.trace = true;
    eo.verbose = true;
    eo.lookahead = 0;          // as `nc logits` (lookahead only for run / bench); never changes a result
    Engine eng(ck, eo);
    eng.set_trace_scores(true);
    eo.vram_slots = eng.slab_slots();
    CpuExperts cpu(c, (int)num("threads", 0));
    TierOptions to;
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof ms;
    GlobalMemoryStatusEx(&ms);
    const double gib = 1024.0 * 1024.0 * 1024.0;
    const double rest = (double)(n_exp - (size_t)eo.vram_slots) * (double)rec;
    double ram = has("ram-gb") ? num("ram-gb", 0) * gib : (double)ms.ullAvailPhys - 3.0 * gib;
    ram = std::max(ram, 64.0 * (double)rec);
    to.ram_bytes = (size_t)std::min(rest, ram);
    to.vram_slots = eo.vram_slots;
    to.usage_path = str("usage", "fv_usage.bin");
    to.n_moe = 0;
    to.lock_memory = true;
    to.half_life_tokens = 50.0;
    to.verbose = true;
    Tiers tiers(ck, eng.slab(), cpu, to);
    tiers.load_initial();
    TierProviderOptions tpo;
    tpo.rebalance_moves = 1;
    tpo.lookahead_off_loads = 5.0;
    tpo.lookahead_on_loads = 7.0;
    TierProvider tprov(tiers, tpo);
    eng.set_provider(&tprov);
    eng.set_vram_vacate([&](int keep) { return tprov.vacate_vram(keep); });

    // ---- mirror cores
    std::vector<Mirror> mir;
    for (int b = 0; b < c.n_blocks; b++) {
        if (c.blocks[(size_t)b].mixer != '*') continue;
        BlockHost hb = load_block(ck, b);
        Mirror m;
        m.block = b;
        m.wqkv = gpu::mat_upload(hb.att.wqkv);
        m.idx_wq = gpu::mat_upload(hb.att.idx_wq);
        m.idx_wkw = gpu::mat_upload(hb.att.idx_wkw);
        gpu::AttOpts of;
        of.fp8 = fp8;
        of.fp8_query = fp8 && !(mutate & 2);
        of.grow = true;
        m.F = gpu::attn_create(c, hb.att.qn_w, hb.att.qn_b, hb.att.kn_w, hb.att.kn_b, eo.max_ctx, of);
        gpu::AttOpts orr;
        orr.grow = true;
        m.R = gpu::attn_create(c, hb.att.qn_w, hb.att.qn_b, hb.att.kn_w, hb.att.kn_b, eo.max_ctx, orr);
        gpu::attn_reserve(m.F, N);      // commit the mirrors' caches now, so that the slab is trimmed once, below
        gpu::attn_reserve(m.R, N);
        m.qn_w = gpu::attn_qn_w(m.F);
        m.qn_b = gpu::attn_qn_b(m.F);
        mir.push_back(m);
    }
    const int NA = (int)mir.size();
    const gpu::AttDims d = gpu::attn_dims(mir[0].F);
    const int QC = d.qkv_cols(), KC = d.ikw_cols(), IQC = d.iq_cols(), OC = d.out_cols();
    gpu::dptr dx = gpu::alloc((size_t)H * 4), dxn = gpu::alloc((size_t)H * 4), dqkv = gpu::alloc((size_t)QC * 4),
         dikw = gpu::alloc((size_t)KC * 4), diq = gpu::alloc((size_t)IQC * 4), doF = gpu::alloc((size_t)OC * 4),
         doR = gpu::alloc((size_t)OC * 4);
    eng.ensure_free();      // the mirrors took VRAM out of the reserve: give it back from the slab
    // warm-up as warm_up() of main.cpp
    eng.step(ids[0], true);
    eng.reset();
    eng.ensure_free();
    eng.reset_stats();
    tiers.reset_stats();
    fprintf(stderr, "t_fp8val: %d attention blocks mirrored, %d tokens, %zu sampled rows per block, kv %s; %.2f GB VRAM free\n", NA, N,
            samp.size(), fp8 ? "fp8" : "fp32", (double)gpu::mem_free() / 1e9);

    FILE* fs = fopen((out + ".samp").c_str(), "wb");
    if (!fs) die("cannot write %s.samp", out.c_str());
    std::vector<f32> x((size_t)H), qkv((size_t)QC), ikw((size_t)KC), iq((size_t)IQC), oF((size_t)OC), oR((size_t)OC), sc;
    std::vector<int> sel((size_t)topk);
    long long o_rows = 0, o_bad = 0, sel_rows = 0, sel_bad = 0, sc_rows = 0, sc_bad = 0, tk_rows = 0, tk_bad = 0;
    std::vector<int> ord, want_sel((size_t)topk);
    double o_maxdiff = 0;
    Timer tt;
    for (int t = 0; t < N; t++) {
        eng.step(ids[(size_t)t], false);
        const Trace& tr = eng.trace();
        const bool sparse = t + 1 > topk;
        for (int a = 0; a < NA; a++) {
            Mirror& m = mir[(size_t)a];
            const std::string pre = "b" + std::to_string(m.block) + ".";
            auto fx = tr.f.find(pre + "x");
            auto fo = tr.f.find(pre + "o");
            if (fx == tr.f.end() || fo == tr.f.end() || (int)fx->second.size() != H) die("trace has no %sx / %so", pre.c_str(), pre.c_str());
            if ((mutate & 1) && a == 0 && t == 7) {         // negative control: one ulp on one element of the mirror's input
                std::vector<f32> xm = fx->second;
                size_t im = 0;
                for (size_t i = 1; i < xm.size(); i++) if (std::fabs(xm[i]) > std::fabs(xm[im])) im = i;
                xm[im] = std::nextafter(xm[im], xm[im] > 0 ? 3.0e38f : -3.0e38f);
                gpu::upload(dx, xm.data(), (size_t)H * 4);
            } else
                gpu::upload(dx, fx->second.data(), (size_t)H * 4);
            gpu::mv(m.wqkv, dx, dqkv, 1);
            if ((mutate & 4) && a == 0 && t == 7) {         // negative control: one ulp on one K value of the mirror's row 7
                gpu::download(qkv.data(), dqkv, (size_t)QC * 4);
                f32* kr = qkv.data() + (size_t)d.heads * (size_t)d.head_dim;
                int im = 0;
                for (int i = 1; i < d.head_dim && i < 128; i++) if (std::fabs(kr[i]) > std::fabs(kr[im])) im = i;
                kr[im] *= 1.5f;
                gpu::upload(dqkv, qkv.data(), (size_t)QC * 4);
            }
            gpu::mv(m.idx_wkw, dx, dikw, 1);
            gpu::layernorm(dx, m.qn_w, m.qn_b, dxn, 1, H, c.idx_eps);
            gpu::mv(m.idx_wq, dxn, diq, 1);
            gpu::attn_step(m.F, dqkv, dikw, sparse ? diq : 0, doF, 1, t);
            gpu::download(oF.data(), doF, (size_t)OC * 4);
            o_rows++;
            if (memcmp(oF.data(), fo->second.data(), (size_t)OC * 4) != 0) {
                o_bad++;
                for (int i = 0; i < OC; i++) o_maxdiff = std::max(o_maxdiff, (double)std::fabs(oF[(size_t)i] - fo->second[(size_t)i]));
            }
            const bool want = samp.count(t) != 0;
            if (sparse) {
                gpu::download(sel.data(), gpu::attn_dbg_sel(m.F), (size_t)topk * 4);
                auto fs_ = tr.i.find(pre + "sel");
                sel_rows++;
                if (fs_ == tr.i.end() || fs_->second != sel) sel_bad++;
                sc.resize((size_t)t + 1);
                gpu::download(sc.data(), gpu::attn_dbg_scores(m.F), sc.size() * 4);
                auto fsc = tr.f.find(pre + "score");
                sc_rows++;
                if (fsc == tr.f.end() || fsc->second.size() != sc.size() || memcmp(fsc->second.data(), sc.data(), sc.size() * 4) != 0) sc_bad++;
                // exact top-k of the ENGINE's own traced scores on the CPU, against the ENGINE's traced selection
                if (fs_ != tr.i.end() && fsc != tr.f.end() && (int)fsc->second.size() == t + 1) {
                    const std::vector<f32>& es = fsc->second;
                    auto key = [&](int j) { const f32 v = es[(size_t)j]; return std::isnan(v) ? -INFINITY : v; };
                    ord.resize((size_t)t + 1);
                    for (int j = 0; j <= t; j++) ord[(size_t)j] = j;
                    std::nth_element(ord.begin(), ord.begin() + (topk - 1), ord.end(), [&](int p, int q) {
                        const f32 kp = key(p), kq = key(q);
                        return kp > kq || (kp == kq && p < q);        // higher score first; ties (and -0 == +0) -> lower position
                    });
                    want_sel.assign(ord.begin(), ord.begin() + topk);
                    std::sort(want_sel.begin(), want_sel.end());
                    tk_rows++;
                    if (want_sel != fs_->second) tk_bad++;
                }
            }
            if (want) {
                gpu::download(qkv.data(), dqkv, (size_t)QC * 4);
                gpu::download(ikw.data(), dikw, (size_t)KC * 4);
                gpu::download(iq.data(), diq, (size_t)IQC * 4);
            }
            gpu::attn_step(m.R, dqkv, dikw, sparse ? diq : 0, doR, 1, t);
            if (want) {
                gpu::download(oR.data(), doR, (size_t)OC * 4);
                // record: int32 t, a, block, nsel(0 dense), nscore ; q|k|v [QC] ; ikw [KC] ; iq [IQC] ; oF [OC] ; oR [OC] ;
                //         sel [nsel] ; score [nscore]
                int hdr[5] = {t, a, m.block, sparse ? topk : 0, sparse ? t + 1 : 0};
                wfile(fs, hdr, sizeof hdr, out);
                wfile(fs, qkv.data(), (size_t)QC * 4, out);
                wfile(fs, ikw.data(), (size_t)KC * 4, out);
                wfile(fs, iq.data(), (size_t)IQC * 4, out);
                wfile(fs, oF.data(), (size_t)OC * 4, out);
                wfile(fs, oR.data(), (size_t)OC * 4, out);
                if (sparse) {
                    wfile(fs, sel.data(), (size_t)topk * 4, out);
                    wfile(fs, sc.data(), sc.size() * 4, out);
                }
            }
        }
        if ((t + 1) % 500 == 0) eng.ensure_free();     // keep the 1 GB reserve (between steps: legal)
        if ((t + 1) % 500 == 0 || t + 1 == N)
            fprintf(stderr, "t_fp8val: %d / %d tokens, %.1f s (%.1f tokens/s); mirror o %lld/%lld bad, sel %lld/%lld bad, scores %lld/%lld bad; "
                            "engine selection vs exact CPU top-k of its scores %lld/%lld bad\n",
                    t + 1, N, tt.sec(), (t + 1) / tt.sec(), o_bad, o_rows, sel_bad, sel_rows, sc_bad, sc_rows, tk_bad, tk_rows);
    }
    fclose(fs);

    // ---- cache export
    gpu::sync();
    const gpu::AttCacheLayout lf = gpu::attn_cache_layout(mir[0].F), lr = gpu::attn_cache_layout(mir[0].R);
    if (fp8) {
        FILE* f8 = fopen((out + ".kv8").c_str(), "wb");
        FILE* fi = fopen((out + ".ik8").c_str(), "wb");
        if (!f8 || !fi) die("cannot write %s.kv8 / .ik8", out.c_str());
        std::vector<u8> b0(lf.stride[0] * (size_t)N), b1(lf.stride[1] * (size_t)N);
        for (int a = 0; a < NA; a++) {
            void* dst[2] = {b0.data(), b1.data()};
            gpu::attn_export(mir[(size_t)a].F, 0, N, dst);
            wfile(f8, b0.data(), b0.size(), out);
            wfile(fi, b1.data(), b1.size(), out);
        }
        fclose(f8);
        fclose(fi);
    }
    {
        FILE* f3 = fopen((out + ".f32").c_str(), "wb");
        if (!f3) die("cannot write %s.f32", out.c_str());
        std::vector<u8> b0(lr.stride[0] * (size_t)N), b1(lr.stride[1] * (size_t)N), b2(lr.stride[2] * (size_t)N);
        for (int a = 0; a < NA; a++) {
            void* dst[3] = {b0.data(), b1.data(), b2.data()};
            gpu::attn_export(mir[(size_t)a].R, 0, N, dst);
            wfile(f3, b0.data(), b0.size(), out);
            wfile(f3, b1.data(), b1.size(), out);
            wfile(f3, b2.data(), b2.size(), out);
        }
        fclose(f3);
    }
    {
        FILE* fm = fopen((out + ".meta").c_str(), "w");
        if (!fm) die("cannot write %s.meta", out.c_str());
        fprintf(fm, "n %d\nn_att %d\nfp8 %d\nhead_dim %d\nheads %d\nidx_dim %d\nidx_heads %d\ntopk %d\nkv8_stride %zu\nik8_stride %zu\n", N, NA,
                fp8 ? 1 : 0, d.head_dim, d.heads, d.idx_dim, d.idx_heads, topk, fp8 ? lf.stride[0] : 0, fp8 ? lf.stride[1] : 0);
        fprintf(fm, "blocks");
        for (const Mirror& m : mir) fprintf(fm, " %d", m.block);
        fprintf(fm, "\nqkv_cols %d\nikw_cols %d\niq_cols %d\nout_cols %d\n", QC, KC, IQC, OC);
        fprintf(fm, "mirror_o_rows %lld\nmirror_o_bad %lld\nmirror_o_maxdiff %.9g\nmirror_sel_rows %lld\nmirror_sel_bad %lld\nmirror_score_rows %lld\nmirror_score_bad %lld\n",
                o_rows, o_bad, o_maxdiff, sel_rows, sel_bad, sc_rows, sc_bad);
        fprintf(fm, "topk_rows %lld\ntopk_bad %lld\nmutate %d\n", tk_rows, tk_bad, mutate);
        fclose(fm);
    }
    const bool all_ok = o_bad == 0 && sel_bad == 0 && sc_bad == 0 && tk_bad == 0 && tk_rows == sel_rows;
    printf("t_fp8val: %d tokens x %d blocks in %.1f s; mirror of the engine: o %lld of %lld rows differ (max %.3g), selections %lld of %lld differ, "
           "scores %lld of %lld rows differ\nengine selection vs exact CPU top-%d of the engine's own fp32 scores (ties -> lower position): %lld of %lld "
           "rows differ\n%s\n%s\n%s\n",
           N, NA, tt.sec(), o_bad, o_rows, o_maxdiff, sel_bad, sel_rows, sc_bad, sc_rows, topk, tk_bad, tk_rows, eng.kv_line().c_str(),
           (o_bad == 0 && sel_bad == 0 && sc_bad == 0) ? "MIRROR: EXACT" : "MIRROR: DIFFERS",
           mutate ? "NEGATIVE CONTROL (--mutate): the mirror was made wrong on purpose; the expected result is MIRROR: DIFFERS, exit 1"
                  : (all_ok ? "RESULT: PASS" : "RESULT: FAIL"));
    tiers.save_usage();
    for (Mirror& m : mir) { gpu::attn_destroy(m.F); gpu::attn_destroy(m.R); gpu::mat_release(m.wqkv); gpu::mat_release(m.idx_wq); gpu::mat_release(m.idx_wkw); }
    return all_ok ? 0 : 1;
}
