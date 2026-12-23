// pf_main.cpp — pf_prefill.exe: the standalone ingestion engine (docs/PREFILL-DESIGN.md 6.2).
//
// pf_prefill (--ids-file F | --ids-from-npz F) [--ckpt DIR] [--kv fp32|fp8] [--iq fp32|fp8] [--ctx N] [--segment N]
//            [--micro M] [--pexp-chunk C] [--inflight-mb N] [--pack12 on|off] [--pack12-head on|off] [--head mv|gemm]
//            [--vram-reserve-mb 1024] [--max-blocks N] [--max-tokens N]
//            [--logits-out F [--logits-from N]] [--route-log F] [--route-follow F [--follow-tol 2e-5]]
//            [--check-npz F [--tol 1e-3]] [--check-long F] [--session-out F] [--continue K]
//            [--fault K --fault-block B] [--dry-plan] [--profile] [--no-warmup] [--quiet]
// added:
//            [--token-steps K [--token-products mv|gemm] [--token-arity engine|pass] [--token-slots N]]
//                 the LAST K ids are fed token by token through the per-token kernels (pf_step.h TokenPath) on the
//                 cores the pass left: "pass then token steps". K = number of ids: no pass at all (token path only).
//                 mv + engine arity (default) = the token engine's kernels; gemm + pass arity = bit-identical to the
//                 pass (compare --state-out files of a run with and a run without --token-steps).
//            [--boundary-gaps [--gap-row R]]  for every sparse row and attention block, the gap between the idx_topk-th and the next
//                 indexer score relative to max|score| (OUR scores): lists the rows where a selection is a near-tie
//            [--state-hash]     prints a 64-bit FNV-1a of the --state-out payload (cores only, and with the h rows)
// added:
//            [--schedule 0|1]   0 = the first schedule (bisection), 1 = jobs (default); bit-identical results
//            [--bank-sets 0|1|2] [--spec-frac 0.85] [--spec-tokens 8192] [--spec-min-tokens 1024] [--balance on|off]
//            [--io-inflight N] [--io-run-records N] [--io-buffers N]   (0 = the schedule's default: B 4 / 16 / 12)
//            [--checkpoint-every N [--checkpoint-prefix P]]  segments of N tokens, a session file P<pos>.ses after
//                 every segment but the last (default prefix: <--session-out>.at, else pf_ckpt.at)
//            [--resume F]       loads session F (its tokens must be a prefix of the ids) and ingests the rest
// validation of the gemm order:
//            [--token-experts pexp|engine]  with --token-steps: routed experts of the token path by gpu::pexp (default) or by the
//                 token engine's own GPU kernels (gpu::experts_run); mv products + engine arities + engine experts = the
//                 engine's whole kernel sequence. MEASURED : its logits are bit-identical to those of the
//                 engine with every expert on the GPU (`nc logits --provider direct --gpu-experts 2000 --gpu-rule
//                 all`, 6 tokens x 262,144 logits, with and without packing; tests/t_prefill T19 on the tiny models), while
//                 the same path with pexp experts is bit-identical to the mv pass: an all-GPU engine and the mv pass differ
//                 by the routed-expert arithmetic ONLY (gpu/expert.cpp vs gpu/pexp.cpp).
//            NOTE on --gemm-order mv: the mat-vec order of a BF16 matrix depends on whether it is PACKED-12 (exceptions are
//                 added after the chains). To reproduce an engine that runs with packing (the default of `nc run` / `nc bench`),
//                 pass --pack12 on --pack12-head on as well; with the default --pack12 off the pass reproduces `nc logits` /
//                 `nc check` (packing off by default there). The seq order does not depend on --pack12.
// accumulation order:
//            [--gemm-order seq|mv]  accumulation order of every dense product of the pass (prefill.h Options::gemm_order):
//                 seq = one fma chain per output (default); mv = gpu::mv's order, bit-identical to the token engine's
//                 mat-vec (gemm.h "ACCUMULATION ORDER"). --token-products mv --token-arity pass is then bit-identical to the pass.
// Exit code 0 on success; 2 = a check failed; die() = 1.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#define PSAPI_VERSION 2
#include <windows.h>
#include <psapi.h>

#include <algorithm>
#include <map>
#include <set>

#include "../model/npz.h"
#include "../model/session.h"
#include "pf_check.h"
#include "pf_load.h"
#include "pf_step.h"

using namespace nc;
using namespace nc::prefill;

namespace {

struct Args {
    std::map<std::string, std::string> kv;
    std::set<std::string> flags;
    Args(int argc, char** argv) {
        static const std::set<std::string> fl = {"dry-plan", "profile", "no-warmup", "quiet", "verbose", "boundary-gaps", "state-hash"};
        for (int i = 1; i < argc; i++) {
            std::string s = argv[i];
            if (s.rfind("--", 0) != 0) die("unexpected argument \"%s\"", s.c_str());
            s = s.substr(2);
            if (fl.count(s)) { flags.insert(s); continue; }
            if (i + 1 >= argc) die("--%s needs a value", s.c_str());
            kv[s] = argv[++i];
        }
    }
    bool has(const char* k) const { return kv.count(k) || flags.count(k); }
    std::string str(const char* k, const std::string& d = "") const { auto it = kv.find(k); return it == kv.end() ? d : it->second; }
    double num(const char* k, double d) const { auto it = kv.find(k); return it == kv.end() ? d : atof(it->second.c_str()); }
    int integer(const char* k, int d) const { auto it = kv.find(k); return it == kv.end() ? d : atoi(it->second.c_str()); }
    bool on(const char* k, bool d) const {
        auto it = kv.find(k);
        if (it == kv.end()) return d;
        if (it->second == "on") return true;
        if (it->second == "off") return false;
        die("--%s on|off", k);
    }
};

std::vector<int> read_ids_text(const std::string& path, int vocab) {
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
        while (*p == ',' || *p == ' ' || *p == '\n' || *p == '\r') p++;
        if (!*p) break;
        char* end = nullptr;
        long v = strtol(p, &end, 10);
        if (end == p) die("%s: not a comma-separated list of integers", path.c_str());
        if (v < 0 || v >= vocab) die("%s: token id %ld out of range", path.c_str(), v);
        ids.push_back((int)v);
        p = end;
    }
    if (ids.empty()) die("%s holds no id", path.c_str());
    return ids;
}

u64 fnv1a(const u8* p, size_t n, u64 h = 1469598103934665603ull) {
    for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

double kl_exact(const f32* p_logits, const f32* q_logits, int V) {   // KL(P || Q), both softmax of logits, double
    double mp = -INFINITY, mq = -INFINITY;
    for (int i = 0; i < V; i++) { mp = std::max(mp, (double)p_logits[i]); mq = std::max(mq, (double)q_logits[i]); }
    double zp = 0, zq = 0;
    for (int i = 0; i < V; i++) { zp += std::exp((double)p_logits[i] - mp); zq += std::exp((double)q_logits[i] - mq); }
    double kl = 0;
    for (int i = 0; i < V; i++) {
        const double lp = (double)p_logits[i] - mp - std::log(zp), lq = (double)q_logits[i] - mq - std::log(zq);
        kl += std::exp(lp) * (lp - lq);
    }
    return kl;
}

} // namespace

int main(int argc, char** argv) {
    Args a(argc, argv);
    setvbuf(stdout, nullptr, _IONBF, 0);
    const bool quiet = a.has("quiet");
    std::string ckdir = a.str("ckpt", getenv("NC_CKPT") ? getenv("NC_CKPT") : "");
    if (ckdir.empty()) die("--ckpt DIR (or NC_CKPT) is required");
    gpu::init();
    Checkpoint ck = Checkpoint::open(ckdir);
    const ModelConfig& c = ck.cfg;
    const int V = c.vocab, H = c.dim;

    // ---- ids
    std::unique_ptr<Npz> npz, lnpz;
    if (a.has("check-npz")) npz.reset(new Npz(a.str("check-npz")));
    if (a.has("check-long")) lnpz.reset(new Npz(a.str("check-long")));
    std::vector<int> ids;
    if (a.has("ids-file")) ids = read_ids_text(a.str("ids-file"), V);
    else {
        std::string p = a.str("ids-from-npz", a.str("check-npz", a.str("check-long")));
        if (p.empty()) die("--ids-file or --ids-from-npz (or --check-npz / --check-long) is required");
        Npz z(p);
        for (i64 v : z.read_int("ids")) ids.push_back((int)v);
    }
    if (a.has("max-tokens")) ids.resize(std::min(ids.size(), (size_t)a.integer("max-tokens", (int)ids.size())));
    const int n = (int)ids.size();
    if (n < 1) die("no ids");

    // ---- options
    const bool pack12 = a.on("pack12", false);
    gpu::linear_set_pack12(pack12);
    LoadOptions lo;
    lo.kv_fp8 = a.str("kv", "fp32") == "fp8";
    lo.iq_fp8 = a.str("iq", "fp32") == "fp8";
    lo.max_ctx = a.integer("ctx", std::max(n + 64, 4096));
    lo.max_blocks = a.integer("max-blocks", -1);
    lo.verbose = !quiet;
    const int fault = a.integer("fault", 0), fault_block = a.integer("fault-block", -1);
    if (fault >= 1 && fault <= 5) { lo.fault = fault; lo.fault_block = fault_block; }
    Options po;
    po.segment = a.integer("segment", 0);
    po.micro = a.integer("micro", 2048);
    po.pexp_chunk = a.integer("pexp-chunk", 0);
    po.inflight_mb = a.integer("inflight-mb", 2);
    po.vram_reserve = (size_t)(a.num("vram-reserve-mb", 1024) * 1048576.0);
    po.profile = a.has("profile");
    po.verbose = a.has("verbose");
    po.io_inflight = a.integer("io-inflight", 0);
    // 
    po.schedule = a.integer("schedule", 1);
    po.bank_sets = a.integer("bank-sets", 0);
    po.io_buffers = a.integer("io-buffers", 0);
    po.io_run_records = a.integer("io-run-records", 0);
    po.spec_frac = a.num("spec-frac", 0.6);
    po.spec_tokens = a.integer("spec-tokens", 8192);
    po.spec_min_tokens = a.integer("spec-min-tokens", 1024);
    po.balance_segments = a.on("balance", true);
    if (po.schedule < 0 || po.schedule > 1) die("--schedule 0|1");
    // [gemm order] accumulation order of the pass's dense products: seq (default of the module) | mv (= gpu::mv, bit for bit)
    {
        const std::string go = a.str("gemm-order", "seq");
        if (go != "seq" && go != "mv") die("--gemm-order seq|mv");
        po.gemm_order = go == "mv" ? 1 : 0;
    }
    // reader stress (validation only) and a competing VRAM allocation held for the whole run
    po.io_dbg_delay_ms = a.integer("io-dbg-delay-ms", 0);
    po.io_dbg_jitter_ms = a.integer("io-dbg-jitter-ms", 0);
    po.io_dbg_fail_request = a.integer("io-dbg-fail-request", -1);
    po.io_dbg_short_request = a.integer("io-dbg-short-request", -1);
    lo.fuse_db = a.on("fuse-db", false);
    if (fault >= 6) { po.fault = fault; po.fault_block = fault_block; }
    const std::string head_mode = a.str("head", "mv");
    if (head_mode != "mv" && head_mode != "gemm") die("--head mv|gemm");

    Timer t_load;
    if (!quiet) fprintf(stderr, "pf_prefill: %s, %.2f GB VRAM free; %d ids; caches %s / query %s, max_ctx %d; packed-12 %s; gemm order %s\n", gpu::device_name(),
                        gpu::mem_free() / 1e9, n, lo.kv_fp8 ? "FP8" : "fp32", lo.iq_fp8 ? "FP8" : "fp32", lo.max_ctx, pack12 ? "on" : "off",
                        po.gemm_order ? "mv" : "seq");
    Model model(ck, lo);
    gpu::attn_set_alloc_headroom(po.vram_reserve);
    if (!quiet) fprintf(stderr, "pf_prefill: dense weights loaded in %.1f s: %.3f GB of VRAM, %.2f GB free\n", t_load.sec(), model.vram_bytes() / 1e9, gpu::mem_free() / 1e9);
    // --steal-vram-mb N: N MB of device memory taken by this process before planning and held to the end (a
    // competing allocation: the plan must adapt or the run must die with a message, never enter the reserve);
    // --steal-after-plan-mb N: the same but taken AFTER the pass was planned and warmed up (VRAM that disappears
    // between the plan and the run)
    gpu::dptr steal = 0;
    if (a.has("steal-vram-mb")) {
        const size_t sb = (size_t)a.integer("steal-vram-mb", 0) << 20;
        if (gpu::mem_free() < sb + ((size_t)64 << 20)) die("--steal-vram-mb: only %.1f MB free", gpu::mem_free() / 1048576.0);
        steal = gpu::alloc(sb);
        gpu::fill8(steal, 0, sb);
        gpu::sync();
        fprintf(stderr, "pf_prefill: --steal-vram-mb: %.1f MB taken, %.2f GB free now\n", sb / 1048576.0, gpu::mem_free() / 1e9);
    }
    const ModelRef& mr = model.ref();
    const int nb = (int)mr.blk.size();
    int n_moe = 0;
    std::vector<int> moe_block;
    for (int b = 0; b < nb; b++) if (mr.blk[(size_t)b].spec.ffn == 'E') { n_moe++; moe_block.push_back(b); }
    Prefill pf(ck, mr, nullptr, po);
    {
        Plan pl = pf.plan(n, 0);
        fprintf(stderr, "plan for %d tokens: segment %d (%d segment(s)), micro-batch %d, pexp chunk %d, schedule %d, %d set(s) of expert slots; module VRAM %.1f MB, pinned %.1f MB\n", n, pl.segment,
                pl.n_segments, pl.micro, pl.pexp_chunk, po.schedule, pl.bank_sets, pl.vram_total / 1048576.0, pl.pinned / 1048576.0);
        for (auto& t : pl.terms) fprintf(stderr, "    %-44s %9.1f MB\n", t.first.c_str(), t.second / 1048576.0);
        fprintf(stderr, "    plan fits: %s (needs %.1f MB of free VRAM incl. the reserve and the cache rows; %.1f MB free)\n", pl.fits ? "yes" : "NO", pl.vram_needed / 1048576.0,
                gpu::mem_free() / 1048576.0);
        if (a.has("dry-plan")) return 0;
    }

    // ---- warm-up: compiles every kernel of the pass (2 tokens through every block), then empty cores
    if (!a.has("no-warmup")) {
        Timer tw;
        const size_t f0 = gpu::mem_free();
        Options wo = po;
        wo.fault = 0;
        wo.verbose = false;
        wo.profile = false;
        Prefill w(ck, mr, nullptr, wo);
        std::vector<int> wid = {ids[0], ids[(size_t)std::min(1, n - 1)]};
        Request rq;
        rq.ids = wid.data();
        rq.n = 2;
        w.run(rq);
        model.reset_cores(model.cores());
        gpu::sync();
        if (!quiet) fprintf(stderr, "warm-up (2 tokens, kernel compilation): %.2f s; VRAM free %.3f -> %.3f GB (compiled kernels and module caches)\n", tw.sec(),
                            f0 / 1e9, gpu::mem_free() / 1e9);
    }

    if (a.has("steal-after-plan-mb")) {
        const size_t sb = (size_t)a.integer("steal-after-plan-mb", 0) << 20;
        if (gpu::mem_free() < sb + ((size_t)64 << 20)) die("--steal-after-plan-mb: only %.1f MB free", gpu::mem_free() / 1048576.0);
        gpu::dptr s2 = gpu::alloc(sb);
        gpu::fill8(s2, 0, sb);
        gpu::sync();
        fprintf(stderr, "pf_prefill: --steal-after-plan-mb: %.1f MB taken after the plan, %.2f GB free now\n", sb / 1048576.0, gpu::mem_free() / 1e9);
    }

    // ---- resume from a session file (written by --session-out / --checkpoint-every): the cores are loaded,
    // the pass starts at the saved position; the saved tokens must be a prefix of the ids
    int resume = 0;
    if (a.has("resume")) {
        Timer tr;
        std::string err;
        SessionMeta meta;
        SessionStats ss;
        const CoreSet cs = model.cores();
        if (!session_load(a.str("resume"), session_identity(ck), model.gdp_list(cs), model.att_list(cs), &meta, &err, SessionLoadOpts(), &ss))
            die("--resume %s: %s", a.str("resume").c_str(), err.c_str());
        resume = meta.pos;
        if (resume < 1 || resume >= n) die("--resume: the session holds %d tokens, the ids file %d", resume, n);
        for (int t = 0; t < resume; t++)
            if (meta.tokens[(size_t)t] != ids[(size_t)t]) die("--resume: token %d of the session (%d) differs from the ids file (%d)", t, meta.tokens[(size_t)t], ids[(size_t)t]);
        fprintf(stderr, "resume: %s, %d tokens, %.1f MB loaded in %.2f s\n", a.str("resume").c_str(), resume, ss.file_bytes / 1048576.0, tr.sec());
    }

    // ---- wanted hidden rows
    std::vector<int> hrows;
    std::set<int> hset;
    const bool logits_out = a.has("logits-out");
    if (logits_out && a.integer("logits-from", 0) < resume) die("--logits-from must be >= the resumed position %d", resume);
    if (logits_out) for (int t = a.integer("logits-from", 0); t < n; t++) hset.insert(t);
    if (npz) for (int t = 0; t < n; t++) hset.insert(t);
    std::vector<int> long_rows;
    if (lnpz) for (i64 r : lnpz->read_int("logit_rows")) if (r < n) { hset.insert((int)r); long_rows.push_back((int)r); }
    hset.insert(n - 1);
    hrows.assign(hset.begin(), hset.end());
    std::vector<f32> hout((size_t)hrows.size() * H);

    // ---- routing: collection, follow mode
    std::vector<i32> routes((size_t)n * std::max(n_moe, 1) * c.top_k, -1);
    std::vector<i32> refroute;
    const f32 follow_tol = (f32)a.num("follow-tol", 2e-5);
    long long fol_set = 0, fol_order = 0, fol_mis = 0, fol_notes = 0, fol_order_far = 0;
    int fol_first_mis = -1, fol_first_mis_block = -1;      // the earliest token with a set mismatch (notes are capped and come block by block)
    double fol_first_mis_gap = 0;
    std::vector<double> fol_gaps;
    if (a.has("route-follow")) {
        FILE* f = fopen(a.str("route-follow").c_str(), "rb");
        if (!f) die("cannot read %s", a.str("route-follow").c_str());
        std::vector<i32> raw;
        i32 buf[4096];
        size_t got;
        while ((got = fread(buf, 4, 4096, f)) > 0) raw.insert(raw.end(), buf, buf + got);
        fclose(f);
        const size_t rec = (size_t)c.top_k + 1;
        if (raw.size() % rec) die("route log %s: size is not a multiple of %zu int32", a.str("route-follow").c_str(), rec);
        const size_t nrec = raw.size() / rec;
        // --route-follow-warm W: leading TOKENS of the log to skip (1 = nc's logs, which start with the warm-up
        // token; 0 = a log written by this program's --route-log)
        const int fwarm = a.integer("route-follow-warm", 1);
        if (fwarm < 0 || fwarm > 1) die("--route-follow-warm 0|1");
        if (nrec < (size_t)(n + fwarm) * n_moe) die("route log %s: %zu records, expected %d (%d warm-up token + %d tokens) x %d", a.str("route-follow").c_str(), nrec, n + fwarm, fwarm, n, n_moe);
        refroute.resize((size_t)n * n_moe * c.top_k);
        for (int t = 0; t < n; t++)
            for (int j = 0; j < n_moe; j++) {
                const i32* r = raw.data() + ((size_t)(t + fwarm) * n_moe + j) * rec;   // nc: the first n_moe records = warm-up token
                if (r[0] != moe_block[(size_t)j]) die("route log: record of token %d, MoE %d names block %d, expected %d", t, j, r[0], moe_block[(size_t)j]);
                memcpy(refroute.data() + ((size_t)t * n_moe + j) * c.top_k, r + 1, (size_t)c.top_k * 4);
            }
        if (!quiet) fprintf(stderr, "route-follow: reference %s, %zu records (%zu after the warm-up token), follow tolerance %.1e\n", a.str("route-follow").c_str(), nrec,
                            nrec - n_moe, (double)follow_tol);
    }
    std::map<int, int> moe_of;
    for (int j = 0; j < n_moe; j++) moe_of[moe_block[(size_t)j]] = j;
    // routing follow at an ABSOLUTE position (used by the pass's route_hook and by the token steps)
    auto follow_abs = [&](int block, int tabs, const f32* lg, int* rid, f32* w) {
        const int j = moe_of.at(block);
        const BlockRef& k = mr.blk[(size_t)block];
        const f32* bias = k.rbias && !k.rbias->empty() ? k.rbias->data() : nullptr;
        const i32* ref = refroute.data() + ((size_t)tabs * n_moe + j) * c.top_k;
        std::vector<int> before(rid, rid + c.top_k);
        double gap = 0;
        const int r = route_follow(lg, bias, c.n_experts, c.top_k, c.routed_scale, c.bias_in_score_space, ref, rid, w, follow_tol, &gap);
        if (!r) return;
        if (r == 1) fol_set++;
        if (r == 2) fol_order++;
        if (r == 3) {
            // an ORDER-only difference beyond the tolerance at a position in the SPARSE regime (context >
            // idx_topk) is reported and counted apart, and does not fail the run: the set is the same, so only the
            // summation order of the ten experts changes, and key errors of ~1e-4 are expected there after an indexer
            // selection near-tie (the token engine's own A/A moves logits by 2e-3 on such rows). A set difference
            // beyond the tolerance, or any list difference beyond it in the dense regime, fails the run.
            std::vector<int> a(ref, ref + c.top_k), b(before);
            std::sort(a.begin(), a.end()); std::sort(b.begin(), b.end());
            if (a == b && tabs + 1 > c.idx_topk) fol_order_far++; else { fol_mis++; if (fol_first_mis < 0 || tabs < fol_first_mis) { fol_first_mis = tabs; fol_first_mis_block = block; fol_first_mis_gap = gap; } }      // (sparse regime only: a key error that large below idx_topk is a defect)
        }
        fol_gaps.push_back(gap);
        if (fol_notes++ < 60) {
            std::string sa, sb;
            for (int q = 0; q < c.top_k; q++) { sa += strf(" %d", ref[q]); sb += strf(" %d", before[(size_t)q]); }
            fprintf(stderr, "  route: token %d block %d: %s, key gap %.3e: reference [%s ] here [%s ]\n", tabs, block,
                    r == 1 ? "set differs (near-tie, followed)" : r == 2 ? "order only (followed)" : "list differs beyond the tolerance (NOT followed)", gap, sa.c_str(), sb.c_str());
        }
    };

    // ---- checks against an ncref dump with intermediates
    CheckConfig cc;
    cc.tol = a.num("tol", 1e-3);
    cc.follow_tol = follow_tol;
    std::unique_ptr<Checker> chk;
    if (npz) {
        Npz* z = npz.get();
        chk.reset(new Checker(
            mr,
            [z](const std::string& key, int t, std::vector<f32>& out) {
                if (!z->has(key)) return false;
                out = t < 0 ? z->read_f32(key) : z->row_f32(key, t);
                return true;
            },
            [z](const std::string& key, int t, std::vector<int>& out) {
                if (!z->has(key)) return false;
                std::vector<i64> v = z->row_int(key, t);
                out.assign(v.begin(), v.end());
                return true;
            },
            cc, stderr));
    }
    // ---- long check (sparse selections)
    std::map<int, int> sparse_idx;                 // row -> index into lsel
    std::vector<int> sel_flip_rows;
    long sel_rows = 0, sel_same = 0, sel_bad = 0;
    double score_err = 0;                         // max over compared (row, block) of max|ours - reference score| / max|reference score|
    std::map<std::pair<int, int>, std::vector<f32>> our_scores;   // (row, block) -> our scores (rows of sparse_rows)
    std::map<int, std::vector<double>> pos_err;   // block -> per key position: max over compared rows of |ours - reference score| / max|score|
    double sel_worst_gap = 0;
    if (lnpz) {
        std::vector<i64> sr = lnpz->read_int("sparse_rows");
        for (size_t i = 0; i < sr.size(); i++) sparse_idx[(int)sr[i]] = (int)i;
    }

    // ---- requests
    const int cont = a.integer("continue", 0);
    if (cont < 0 || cont >= n) die("--continue %d with %d ids", cont, n);
    const int tsteps = a.integer("token-steps", 0);
    if (tsteps < 0 || tsteps > n) die("--token-steps %d with %d ids", tsteps, n);
    if (tsteps && cont) die("--token-steps and --continue are exclusive");
    if (tsteps && (npz || lnpz)) die("--token-steps cannot be combined with --check-npz / --check-long");
    const std::string tprod = a.str("token-products", "mv"), tarity = a.str("token-arity", tprod == "gemm" ? "pass" : "engine");
    if ((tprod != "mv" && tprod != "gemm") || (tarity != "engine" && tarity != "pass")) die("--token-products mv|gemm, --token-arity engine|pass");
    const bool want_gaps = a.has("boundary-gaps");
    if (want_gaps && lnpz) die("--boundary-gaps cannot be combined with --check-long");
    struct Gap { double rel; int row, block; };
    std::vector<Gap> gaps;
    std::vector<std::pair<int, int>> reqs;          // (row0, count)
    if (resume && (npz || lnpz || tsteps || cont)) die("--resume cannot be combined with --check-npz / --check-long / --token-steps / --continue");
    if (n - cont - tsteps - resume > 0) reqs.push_back({resume, n - cont - tsteps - resume});
    // checkpoints: segments of at most N tokens, a session file after every segment
    const int ckpt_every = a.integer("checkpoint-every", 0);
    const std::string ckpt_prefix = a.str("checkpoint-prefix", a.str("session-out", "pf_ckpt") + ".at");
    if (ckpt_every > 0) {
        if (po.segment > 0 && po.segment != ckpt_every) die("--checkpoint-every %d with --segment %d", ckpt_every, po.segment);
        pf.options().segment = ckpt_every;
    }
    struct CkptLog { int pos; double sec; u64 bytes; };
    std::vector<CkptLog> ckpts;
    for (int i = n - cont; i < n; i++) reqs.push_back({i, 1});
    Stats tot;
    double sec_pass = 0;
    std::vector<double> kind(K_COUNT, 0.0), kind_max(K_COUNT, 0.0);
    std::vector<int> needed_all;
    for (auto& rr : reqs) {
        Request rq;
        rq.ids = ids.data() + rr.first;
        rq.n = rr.second;
        rq.pos0 = rr.first;
        std::vector<int> hr;
        for (int r : hrows) if (r >= rr.first && r < rr.first + rr.second) hr.push_back(r - rr.first);
        std::vector<f32> ho(hr.size() * H);
        rq.h_rows = hr.data();
        rq.n_h = (int)hr.size();
        rq.h_out = ho.data();
        const int off = rr.first;
        rq.on_route = [&, off](int block, int t0, int nt, const i32* rids) {
            const int j = moe_of.at(block);
            for (int i = 0; i < nt; i++) memcpy(routes.data() + ((size_t)(off + t0 + i) * n_moe + j) * c.top_k, rids + (size_t)i * c.top_k, (size_t)c.top_k * 4);
        };
        if (a.has("probe")) {      // --probe KEY:BLOCK:ROW  statistics of one captured row (diagnostics)
            rq.capture = [&, off](const char* key, int block, int t0, int nt, gpu::dptr src, int cols, int ld) {
                char pk[64]; int pb = -1, pr = -1;
                if (sscanf(a.str("probe").c_str(), "%63[^:]:%d:%d", pk, &pb, &pr) != 3) die("--probe KEY:BLOCK:ROW");
                if (strcmp(key, pk) || block != pb) return;
                std::vector<f32> v((size_t)nt * ld);
                gpu::download(v.data(), src, v.size() * 4);
                std::vector<double> sd_all;
                for (int i = 0; i < nt; i++) {
                    const f32* r = v.data() + (size_t)i * ld;
                    const int nk = std::min(cols, c.idx_dim);
                    double mean = 0, var = 0;
                    for (int q = 0; q < nk; q++) mean += r[q];
                    mean /= nk;
                    for (int q = 0; q < nk; q++) var += (r[q] - mean) * (r[q] - mean);
                    var /= nk;
                    sd_all.push_back(std::sqrt(var));
                    if (off + t0 + i == pr) fprintf(stderr, "probe %s block %d row %d: first %d values: mean %.6g, std %.6g\n", key, block, pr, nk, mean, std::sqrt(var));
                }
                std::sort(sd_all.begin(), sd_all.end());
                fprintf(stderr, "probe %s block %d rows %d..%d: std of the first %d values: min %.4g, 1st percentile %.4g, median %.4g, max %.4g\n", key, block, off + t0,
                        off + t0 + nt - 1, std::min(cols, c.idx_dim), sd_all.front(), sd_all[sd_all.size() / 100], sd_all[sd_all.size() / 2], sd_all.back());
            };
        }
        if (chk) {
            rq.capture = [&, off](const char* key, int block, int t0, int nt, gpu::dptr src, int cols, int ld) { chk->capture(key, block, off + t0, nt, src, cols, ld); };
            rq.route_hook = [&, off](int block, int t, const f32* lg, int* rid, f32* w) { chk->route_hook(block, off + t, lg, rid, w); };
        } else if (!refroute.empty()) {
            rq.route_hook = [&, off](int block, int t, const f32* lg, int* rid, f32* w) { follow_abs(block, off + t, lg, rid, w); };
        }
        if (lnpz) {
            rq.on_scores = [&, off](int block, int t0, int nt, const f32* sc, int stride) {
                const std::string kc = strf("b%d.lscore", block);
                if (!lnpz->has(kc)) return;
                for (int i = 0; i < nt; i++) {
                    const int row = off + t0 + i;
                    auto it = sparse_idx.find(row);
                    if (it == sparse_idx.end()) continue;
                    const f32* s = sc + (size_t)i * stride;
                    std::vector<f32> ref = lnpz->row_f32(kc, it->second);
                    double md = 0, mb = 0;
                    for (int p = 0; p <= row; p++) { mb = std::max(mb, std::fabs((double)ref[(size_t)p])); md = std::max(md, std::fabs((double)s[p] - ref[(size_t)p])); }
                    score_err = std::max(score_err, mb > 0 ? md / mb : md);
                    std::vector<double>& pe = pos_err[block];
                    if (pe.size() < (size_t)row + 1) pe.resize((size_t)row + 1, 0.0);
                    for (int p = 0; p <= row; p++) pe[(size_t)p] = std::max(pe[(size_t)p], std::fabs((double)s[p] - ref[(size_t)p]) / std::max(mb, 1e-30));
                    our_scores[{row, block}].assign(s, s + row + 1);
                }
            };
            rq.on_select = [&, off](int block, int t0, int nt, const i32* sel) {
                const std::string ks = strf("b%d.lsel", block), kc = strf("b%d.lscore", block);
                if (!lnpz->has(ks)) return;
                for (int i = 0; i < nt; i++) {
                    const int row = off + t0 + i;
                    auto it = sparse_idx.find(row);
                    if (it == sparse_idx.end()) continue;
                    const i32* s = sel + (size_t)i * c.idx_topk;
                    if (s[0] < 0) continue;            // dense row
                    std::vector<int> ours(s, s + c.idx_topk);
                    std::vector<i64> rv = lnpz->row_int(ks, it->second);
                    std::vector<int> ref(rv.begin(), rv.end());
                    std::sort(ours.begin(), ours.end());
                    std::sort(ref.begin(), ref.end());
                    sel_rows++;
                    if (ours == ref) { sel_same++; continue; }
                    std::vector<f32> sc = lnpz->row_f32(kc, it->second);
                    double mx = 0;
                    for (int p = 0; p <= row && p < (int)sc.size(); p++) if (std::isfinite(sc[(size_t)p])) mx = std::max(mx, std::fabs((double)sc[(size_t)p]));
                    std::vector<int> only_ref, only_ours;
                    std::set_difference(ref.begin(), ref.end(), ours.begin(), ours.end(), std::back_inserter(only_ref));
                    std::set_difference(ours.begin(), ours.end(), ref.begin(), ref.end(), std::back_inserter(only_ours));
                    double hi = -INFINITY, lo = INFINITY;
                    for (int p : only_ref) hi = std::max(hi, (double)sc[(size_t)p]);
                    for (int p : only_ours) lo = std::min(lo, (double)sc[(size_t)p]);
                    const double gap = mx > 0 ? (hi - lo) / mx : INFINITY;
                    sel_worst_gap = std::max(sel_worst_gap, gap);
                    const bool is_near = gap <= 1e-3;
                    if (!is_near) sel_bad++;
                    sel_flip_rows.push_back(row);
                    fprintf(stderr, "  selection: row %d block %d differs from the reference (%zu positions swapped), relative reference-score gap %.3e: %s\n", row, block,
                            only_ref.size(), gap, is_near ? "near-tie" : "NOT a near-tie");
                    auto os = our_scores.find({row, block});
                    if (os != our_scores.end())
                        for (size_t q = 0; q < only_ref.size() && q < 4; q++) {
                            const int pr = only_ref[q], po = only_ours[q];
                            fprintf(stderr, "    position %d (reference took it): reference score %.9g, ours %.9g; position %d (we took it): reference %.9g, ours %.9g; "
                                            "our score error relative to max|score| %.2e / %.2e\n", pr, (double)sc[(size_t)pr], (double)os->second[(size_t)pr], po,
                                    (double)sc[(size_t)po], (double)os->second[(size_t)po], std::fabs(os->second[(size_t)pr] - sc[(size_t)pr]) / mx,
                                    std::fabs(os->second[(size_t)po] - sc[(size_t)po]) / mx);
                        }
                }
            };
        }
        if (want_gaps)
            rq.on_scores = [&, off](int block, int t0, int nt, const f32* sc, int stride) {
                std::vector<f32> v;
                for (int i = 0; i < nt; i++) {
                    const int row = off + t0 + i, len = row + 1;
                    if (len <= c.idx_topk) continue;
                    const f32* srow = sc + (size_t)i * stride;
                    v.assign(srow, srow + len);
                    double mx = 0;
                    for (f32 x : v) mx = std::max(mx, std::fabs((double)x));
                    std::nth_element(v.begin(), v.begin() + c.idx_topk, v.end(), [](f32 x, f32 y) { return x > y; });
                    const double next = v[(size_t)c.idx_topk];                                   // the largest score NOT selected
                    const double last = *std::min_element(v.begin(), v.begin() + c.idx_topk);    // the smallest selected
                    gaps.push_back({mx > 0 ? (last - next) / mx : 0.0, row, block});
                }
            };
        if (ckpt_every > 0)
            rq.on_segment = [&](int pos_end) {
                if (pos_end >= n) return;                 // the final state is --session-out's
                Timer tc;
                SessionMeta meta;
                meta.pos = pos_end;
                meta.tokens.assign(ids.begin(), ids.begin() + pos_end);
                std::string err;
                SessionStats ss;
                const CoreSet cs = model.cores();
                const std::string path = strf("%s%d.ses", ckpt_prefix.c_str(), pos_end);
                if (!session_save(path, session_identity(ck), meta, model.gdp_list(cs), model.att_list(cs), &err, SessionSaveOpts(), &ss)) die("checkpoint %s: %s", path.c_str(), err.c_str());
                ckpts.push_back({pos_end, tc.sec(), ss.file_bytes});
                fprintf(stderr, "checkpoint: %s (%d tokens), %.1f MB in %.2f s\n", path.c_str(), pos_end, ss.file_bytes / 1048576.0, tc.sec());
            };
        Stats st;
        pf.run(rq, &st);
        if (!st.no_room.empty()) die("%s", st.no_room.c_str());
        if (!quiet) {
            fprintf(stderr, "  per segment:");
            for (const Stats::Seg& sg : st.seg)
                fprintf(stderr, " [pos %d, %d tokens, %.2f s, waited %.2f s for reads, %.2f GB read (%.2f GB/s over the segment), VRAM peak %.2f GB]", sg.pos0, sg.n, sg.sec, sg.sec_wait,
                        sg.bytes / 1e9, sg.sec > 0 ? sg.bytes / 1e9 / sg.sec : 0.0, sg.vram_peak / 1e9);
            fprintf(stderr, "\n  stage B: %d set(s) of slots, %d job(s) read ahead as whole banks, %llu read-ahead records withdrawn, %llu records read but not needed; "
                            "SSD: %.2f s with a request in flight, %.2f s first issue -> last completion = %.2f GB/s; GPU idle while waiting for reads %.3f s; checkpoint callbacks %.2f s\n",
                    st.bank_sets, st.spec_jobs, (unsigned long long)st.records_cancelled, (unsigned long long)st.records_unneeded, st.sec_io_inflight, st.sec_io_first_last,
                    st.sec_io_first_last > 0 ? st.bytes_read / 1e9 / st.sec_io_first_last : 0.0, st.sec_gpu_idle_reads, st.sec_callbacks);
        }
        sec_pass += st.sec_total;
        for (int k = 0; k < K_COUNT; k++) { kind[(size_t)k] += st.sec_kind[k]; kind_max[(size_t)k] = std::max(kind_max[(size_t)k], st.max_kind[k]); }
        tot.sec_wait_reads += st.sec_wait_reads;
        tot.sec_route_host += st.sec_route_host;
        tot.sec_decode += st.sec_decode;
        tot.bytes_read += st.bytes_read;
        tot.records_read += st.records_read;
        tot.read_requests += st.read_requests;
        tot.sec_io_busy += st.sec_io_busy;
        tot.vram_peak = std::max(tot.vram_peak, st.vram_peak);
        tot.vram_min_free = tot.vram_min_free ? std::min(tot.vram_min_free, st.vram_min_free) : st.vram_min_free;
        tot.vram_module = std::max(tot.vram_module, st.vram_module);
        tot.followed += st.followed;
        tot.segments += st.segments;
        if (needed_all.empty()) needed_all = st.needed;
        for (size_t i = 0; i < hr.size(); i++) {
            const size_t gi = (size_t)(std::lower_bound(hrows.begin(), hrows.end(), hr[i] + off) - hrows.begin());
            memcpy(hout.data() + gi * H, ho.data() + i * H, (size_t)H * 4);
        }
        if (!quiet && reqs.size() > 1 && rr.second > 1)
            fprintf(stderr, "pass over rows %d..%d: %.2f s (segment %d, micro %d, pexp chunk %d)\n", rr.first, rr.first + rr.second - 1, st.sec_total, st.segment, st.micro, st.pexp_chunk);
        if (reqs.size() == 1 || rr.second > 1) { tot.segment = st.segment; tot.micro = st.micro; tot.pexp_chunk = st.pexp_chunk; }
    }

    // ---- token steps on the cores the pass left (pf_step.h)
    if (tsteps) {
        TokenPathOptions to;
        to.gemm = tprod == "gemm";
        to.fused_reads = tarity == "engine";
        to.slots = a.integer("token-slots", 1024);
        // --token-experts engine: the token engine's GPU expert kernels instead of pexp (pf_step.h)
        const std::string texp = a.str("token-experts", "pexp");
        if (texp != "pexp" && texp != "engine") die("--token-experts must be pexp or engine");
        to.engine_experts = texp == "engine";
        to.vram_reserve = po.vram_reserve;
        Timer tt;
        TokenPath tp(ck, mr, to);
        tp.set_pos(n - tsteps);
        tp.on_route = [&](int block, int t, const int* rid) { memcpy(routes.data() + ((size_t)t * n_moe + moe_of.at(block)) * c.top_k, rid, (size_t)c.top_k * 4); };
        if (!refroute.empty()) tp.route_hook = [&](int block, int t, const f32* lg, int* rid, f32* w) { follow_abs(block, t, lg, rid, w); };
        for (int t = n - tsteps; t < n; t++) {
            const f32* h = tp.step(ids[(size_t)t]);
            auto it = std::lower_bound(hrows.begin(), hrows.end(), t);
            if (it != hrows.end() && *it == t) memcpy(hout.data() + (size_t)(it - hrows.begin()) * H, h, (size_t)H * 4);
        }
        gpu::sync();
        fprintf(stderr, "TOKEN STEPS: rows %d..%d by the per-token kernels (%s products, %s residual arities), %.2f s = %.2f tokens/s; %llu routed pairs, %llu records read\n",
                n - tsteps, n - 1, tprod.c_str(), tarity.c_str(), tt.sec(), tsteps / tt.sec(), tp.pairs, tp.misses);
    }

    // ---- report of the pass
    if (sec_pass <= 0) sec_pass = 1e-9;
    if (reqs.empty()) fprintf(stderr, "(no pass: every token went through the token path)\n");
    else fprintf(stderr, "INGESTION: %d tokens in %.3f s = %.1f tokens/s (%d request(s), %d segment(s); segment %d, micro-batch %d, pexp chunk %d%s)\n", n - tsteps - resume, sec_pass, (n - tsteps - resume) / sec_pass,
            (int)reqs.size(), tot.segments, tot.segment, tot.micro, tot.pexp_chunk, po.profile ? "; PROFILE mode: synchronised, slower" : "");
    fprintf(stderr, "  expert reads: %llu records, %.2f GB in %llu requests; main thread waited %.3f s for reads after the mixers; sum of request latencies %.3f s; host routing %.3f s; decode-once %.3f s\n",
            (unsigned long long)tot.records_read, tot.bytes_read / 1e9, (unsigned long long)tot.read_requests, tot.sec_wait_reads, tot.sec_io_busy, tot.sec_route_host, tot.sec_decode);
    if (po.profile) {
        double s = 0;
        for (double v : kind) s += v;
        fprintf(stderr, "  time by kind of work (synchronised after every kind; sum %.3f s):\n", s);
        for (int k = 0; k < K_COUNT; k++)
            fprintf(stderr, "    %-48s %8.3f s  %5.1f %%  %8.2f us/token   longest synchronised interval %8.2f ms\n", kind_name(k), kind[(size_t)k],
                    100.0 * kind[(size_t)k] / std::max(s, 1e-9), kind[(size_t)k] * 1e6 / n, kind_max[(size_t)k] * 1e3);
        fprintf(stderr, "    (an interval = all the launches of one kind for one micro-batch, or one pexp_run sequence of a block: an upper bound of any single kernel launch)\n");
    }
    if (!needed_all.empty() && n_moe) {
        fprintf(stderr, "  experts needed per MoE block (first segment):");
        double sum = 0;
        for (int j = 0; j < n_moe; j++) { fprintf(stderr, " %d", needed_all[(size_t)j]); sum += needed_all[(size_t)j]; }
        fprintf(stderr, "  (mean %.1f of %d = %.0f %%)\n", sum / n_moe, c.n_experts, 100.0 * sum / n_moe / c.n_experts);
    }
    fprintf(stderr, "  VRAM: high-water mark (total - free) %.3f GB; smallest free %.3f GB; module buffers %.1f MB; weights %.3f GB\n", tot.vram_peak / 1e9,
            tot.vram_min_free / 1e9, tot.vram_module / 1048576.0, model.vram_bytes() / 1e9);
    if (!refroute.empty()) {
        std::sort(fol_gaps.begin(), fol_gaps.end());
        fprintf(stderr, "  route-follow: %lld set difference(s) followed, %lld order-only followed, %lld order-only beyond the tolerance (not followed), %lld SET MISMATCH(es) of %lld records; gaps:",
                fol_set, fol_order, fol_order_far, fol_mis, (long long)n * n_moe);
        for (size_t i = 0; i < fol_gaps.size() && i < 40; i++) fprintf(stderr, " %.2e", fol_gaps[i]);
        fprintf(stderr, "%s\n", fol_gaps.size() > 40 ? " ..." : "");
    }

    if (want_gaps) {
        // exact ties (gap 0) are common and harmless: the indexer score is a sum of ReLU terms, so every key that no head
        // matches scores exactly 0, and the selection then goes by position (attn.cpp's total order). The rows at risk are
        // those with a small NON-ZERO gap: a score error of that relative size exchanges two keys.
        std::sort(gaps.begin(), gaps.end(), [](const Gap& x, const Gap& y) { return x.rel < y.rel; });
        long n0 = 0, n7 = 0, n6 = 0, n5 = 0, n4 = 0;
        for (const Gap& g : gaps) { n0 += g.rel == 0; n7 += g.rel > 0 && g.rel < 1e-7; n6 += g.rel > 0 && g.rel < 1e-6; n5 += g.rel > 0 && g.rel < 1e-5; n4 += g.rel > 0 && g.rel < 1e-4; }
        fprintf(stderr, "  boundary gaps (smallest selected score - largest unselected, relative to max|score|, OUR scores): %zu (row, block) pairs; exact ties %ld; non-zero gaps below 1e-7: %ld, "
                        "1e-6: %ld, 1e-5: %ld, 1e-4: %ld; smallest non-zero:", gaps.size(), n0, n7, n6, n5, n4);
        int shown = 0;
        for (size_t i = 0; i < gaps.size() && shown < 16; i++) if (gaps[i].rel > 0) { fprintf(stderr, " row %d b%d %.2e", gaps[i].row, gaps[i].block, gaps[i].rel); shown++; }
        fprintf(stderr, "\n");
        if (a.has("gap-row")) {
            const int gr = a.integer("gap-row", -1);
            fprintf(stderr, "  boundary gaps of row %d:", gr);
            for (const Gap& g : gaps) if (g.row == gr) fprintf(stderr, " b%d %.3e", g.block, g.rel);
            fprintf(stderr, "\n");
        }
    }

    // ---- route log (nc's format: token-major, int32 block then top_k ids; no warm-up token)
    if (a.has("route-log")) {
        FILE* f = fopen(a.str("route-log").c_str(), "wb");
        if (!f) die("cannot write %s", a.str("route-log").c_str());
        for (int t = 0; t < n; t++)
            for (int j = 0; j < n_moe; j++) {
                const i32 blk = moe_block[(size_t)j];
                fwrite(&blk, 4, 1, f);
                fwrite(routes.data() + ((size_t)t * n_moe + j) * c.top_k, 4, (size_t)c.top_k, f);
            }
        fclose(f);
    }

    // ---- GDP states against the dump (e2_real.npz holds b{b}.gdpS / gdpH after its last token)
    if (chk) for (int b = 0; b < nb; b++) if (mr.blk[(size_t)b].gdp) chk->gdp_state(b, mr.blk[(size_t)b].gdp);

    // ---- raw state dump (bit-exact invariance checks between runs): every GDP core S | hist, every attention core's rows
    // (attn_export, all arrays), then the wanted h rows
    if (a.has("state-out")) {
        FILE* f = fopen(a.str("state-out").c_str(), "wb");
        if (!f) die("cannot write %s", a.str("state-out").c_str());
        gpu::sync();
        const CoreSet cs = model.cores();
        for (gpu::GdpCore* g : model.gdp_list(cs)) {
            const gpu::GdpDims& d = gpu::gdp_dims(g);
            std::vector<f32> s = gpu::download_vec<f32>(gpu::gdp_S(g), (size_t)d.heads * d.dv * d.dk);
            std::vector<f32> h = gpu::download_vec<f32>(gpu::gdp_hist(g), (size_t)d.channels() * (d.conv - 1));
            fwrite(s.data(), 4, s.size(), f);
            fwrite(h.data(), 4, h.size(), f);
        }
        for (gpu::AttCore* at : model.att_list(cs)) {
            const gpu::AttCacheLayout lay = gpu::attn_cache_layout(at);
            const int rows = gpu::attn_len(at);
            std::vector<std::vector<u8>> arr((size_t)lay.n_arrays);
            void* dst[3] = {nullptr, nullptr, nullptr};
            for (int x = 0; x < lay.n_arrays; x++) { arr[(size_t)x].resize((size_t)rows * lay.stride[x]); dst[x] = arr[(size_t)x].data(); }
            gpu::attn_export(at, 0, rows, dst);
            fwrite(&rows, 4, 1, f);
            for (auto& v : arr) fwrite(v.data(), 1, v.size(), f);
        }
        fwrite(hout.data(), 4, hout.size(), f);
        fclose(f);
    }
    if (a.has("state-hash")) {
        const std::vector<u8> sb = model.state_bytes(model.cores());
        const u64 hc = fnv1a(sb.data(), sb.size());
        fprintf(stderr, "STATE HASH: cores %016llx (%zu bytes: GDP states + conv histories + attention cache rows); with the %zu h rows %016llx\n", (unsigned long long)hc, sb.size(),
                hrows.size(), (unsigned long long)fnv1a((const u8*)hout.data(), hout.size() * 4, hc));
    }

    // ---- session
    int rc = 0;
    if (a.has("session-out")) {
        SessionMeta meta;
        meta.pos = n;
        meta.tokens.assign(ids.begin(), ids.end());
        std::string err;
        SessionStats ss;
        Timer ts;
        const CoreSet cs = model.cores();
        if (!session_save(a.str("session-out"), session_identity(ck), meta, model.gdp_list(cs), model.att_list(cs), &err, SessionSaveOpts(), &ss))
            die("session_save: %s", err.c_str());
        SessionInfo info;
        if (!session_peek(a.str("session-out"), &info, &err)) die("session_peek: %s", err.c_str());
        bool ok = info.pos == n && info.n_tokens == n && info.n_gdp == (int)model.gdp_list(cs).size() && info.n_att == (int)model.att_list(cs).size() &&
                  info.fp8 == lo.kv_fp8 && info.fp8_query == lo.iq_fp8 && info.n_ctx == n && info.file_bytes == ss.file_bytes;
        for (int r : info.att_rows) ok = ok && r == n;
        fprintf(stderr, "session: %s, %.1f MB in %.2f s; peek: version %u, pos %d, %d tokens, %d GDP + %d attention cores, rows %d, %s caches: %s\n",
                a.str("session-out").c_str(), ss.file_bytes / 1048576.0, ts.sec(), info.version, info.pos, info.n_tokens, info.n_gdp, info.n_att, info.n_ctx,
                info.fp8 ? "FP8" : "fp32", ok ? "well-formed" : "INCONSISTENT");
        if (!ok) rc = 2;
    }

    // ---- logits (head uploaded now: not resident during the pass)
    {
        Timer th;
        gpu::linear_set_pack12(a.on("pack12-head", false));
        {   // the head (plain BF16: 2 bytes per weight) and the two buffers below must also fit above the reserve
            const size_t need = (size_t)V * H * 2 + (size_t)256 * H * 4 + (size_t)256 * V * 4;
            if (gpu::mem_free() < need + po.vram_reserve)
                die("pf_prefill: the logits head needs %.1f MB, %.1f MB free, reserve %.0f MB (the pass itself is complete: state / session files are written)",
                    need / 1048576.0, gpu::mem_free() / 1048576.0, po.vram_reserve / 1048576.0);
        }
        model.load_head();
        gpu::dptr dh = gpu::alloc((size_t)256 * H * 4), dl = gpu::alloc((size_t)256 * V * 4);
        std::vector<f32> lg((size_t)V);
        FILE* lf = nullptr;
        const int lfrom = a.integer("logits-from", 0);
        if (logits_out) { lf = fopen(a.str("logits-out").c_str(), "wb"); if (!lf) die("cannot write %s", a.str("logits-out").c_str()); }
        std::vector<int> lrow_set(long_rows);
        size_t li = 0;
        std::set<int> flip_exempt;
        for (int r : sel_flip_rows) for (int q = r; q <= r + 256; q++) flip_exempt.insert(q);
        double long_worst = 0;
        int long_fail = 0, long_exempt = 0;
        for (size_t i = 0; i < hrows.size(); i++) {
            const int t = hrows[i];
            gpu::upload(dh, hout.data() + i * H, (size_t)H * 4);
            if (head_mode == "mv") gpu::mv(model.head(), dh, dl, 1);
            else gpu::gemm(model.head(), dh, dl, 1);
            gpu::download(lg.data(), dl, (size_t)V * 4);
            if (lf && t >= lfrom && fwrite(lg.data(), 4, (size_t)V, lf) != (size_t)V) die("write error on %s", a.str("logits-out").c_str());
            if (chk) chk->final_logits(t, lg.data(), V);
            if (lnpz) {
                auto it = std::find(lrow_set.begin(), lrow_set.end(), t);
                if (it != lrow_set.end()) {
                    std::vector<f32> rb = lnpz->row_f32("logits", it - lrow_set.begin());
                    std::vector<f32> rh = lnpz->row_f32("h", it - lrow_set.begin());
                    double md = 0, mb = 0, mdh = 0, mbh = 0;
                    for (int v = 0; v < V; v++) { md = std::max(md, std::fabs((double)lg[(size_t)v] - rb[(size_t)v])); mb = std::max(mb, std::fabs((double)rb[(size_t)v])); }
                    for (int v = 0; v < H; v++) { mdh = std::max(mdh, std::fabs((double)hout[i * H + v] - rh[(size_t)v])); mbh = std::max(mbh, std::fabs((double)rh[(size_t)v])); }
                    const double e = md / mb;
                    const bool ex = flip_exempt.count(t) > 0;
                    const int am = (int)(std::max_element(lg.begin(), lg.end()) - lg.begin()), ar = (int)(std::max_element(rb.begin(), rb.end()) - rb.begin());
                    if (!ex) long_worst = std::max(long_worst, e);
                    if (ex) long_exempt++;
                    else if (!(e <= cc.tol) || am != ar) long_fail++;
                    fprintf(stderr, "  long check row %d: logits array error %.3e (max|d| %.3e), h array error %.3e, argmax %d / reference %d, KL %.3e%s\n", t, e, md, mdh / mbh, am, ar,
                            kl_exact(rb.data(), lg.data(), V), ex ? " (exempt: within 256 rows of a selection near-tie)" : "");
                    li++;
                }
            }
            if (t == n - 1 && !quiet) {
                std::vector<int> idx((size_t)V);
                for (int v = 0; v < V; v++) idx[(size_t)v] = v;
                std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(), [&](int x, int y) { return lg[(size_t)x] > lg[(size_t)y] || (lg[(size_t)x] == lg[(size_t)y] && x < y); });
                fprintf(stderr, "final position %d, top-5:", t);
                for (int q = 0; q < 5; q++) fprintf(stderr, " %d (%.4f)", idx[(size_t)q], (double)lg[(size_t)idx[(size_t)q]]);
                fprintf(stderr, "\n");
            }
        }
        if (lf) fclose(lf);
        gpu::release(dh);
        gpu::release(dl);
        if (!quiet) fprintf(stderr, "head (%s, %zu rows): %.2f s\n", head_mode.c_str(), hrows.size(), th.sec());
        if (lnpz) {
            for (auto& pb : pos_err) {
                std::vector<int> idx(pb.second.size());
                for (size_t q = 0; q < idx.size(); q++) idx[q] = (int)q;
                std::partial_sort(idx.begin(), idx.begin() + std::min<size_t>(6, idx.size()), idx.end(), [&](int x, int y) { return pb.second[(size_t)x] > pb.second[(size_t)y]; });
                std::vector<double> sorted = pb.second;
                std::sort(sorted.begin(), sorted.end());
                fprintf(stderr, "  indexer score error by key position, block %d: median %.2e, 99th percentile %.2e; largest:", pb.first, sorted[sorted.size() / 2], sorted[sorted.size() * 99 / 100]);
                for (int q = 0; q < 6 && q < (int)idx.size(); q++) fprintf(stderr, " pos %d %.2e", idx[(size_t)q], pb.second[(size_t)idx[(size_t)q]]);
                fprintf(stderr, "\n");
            }
            const bool ok = sel_bad == 0 && long_fail == 0 && li == long_rows.size();
            fprintf(stderr, "LONG CHECK: indexer scores: max error relative to max|score| %.3e; selections compared %ld (row, block) pairs, %ld identical, %zu differ (%ld NOT near-ties; worst relative gap %.3e); logits rows %zu "
                            "(%d exempt), worst array error %.3e, %d failing: %s\n",
                    score_err, sel_rows, sel_same, sel_flip_rows.size(), sel_bad, sel_worst_gap, li, long_exempt, long_worst, long_fail, ok ? "PASS" : "FAIL");
            if (!ok) rc = 2;
        }
    }
    if (chk) {
        fprintf(stderr, "CHECK against %s (%ld rows compared):\n", a.str("check-npz").c_str(), chk->compared());
        chk->report(stderr);
        if (!chk->pass()) rc = 2;
    }
    if (fol_mis) { fprintf(stderr, "route-follow: %lld routing SET MISMATCH(es), the first at token %d block %d (key gap %.3e): FAIL\n", fol_mis, fol_first_mis, fol_first_mis_block, fol_first_mis_gap); rc = 2; }
    gpu::sync();
    {   // host memory high-water marks of this process (the watchdog's criteria: RAM and commit)
        PROCESS_MEMORY_COUNTERS pmc;
        memset(&pmc, 0, sizeof pmc);
        pmc.cb = sizeof pmc;
        if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc))
            fprintf(stderr, "HOST MEMORY: peak working set %.2f GB, peak commit %.2f GB; VRAM free at exit %.2f GB\n", pmc.PeakWorkingSetSize / 1e9, pmc.PeakPagefileUsage / 1e9,
                    gpu::mem_free() / 1e9);
        DWORD hc = 0;
        GetProcessHandleCount(GetCurrentProcess(), &hc);
        fprintf(stderr, "HANDLES: %lu open at exit; commit now %.2f GB\n", (unsigned long)hc, pmc.PagefileUsage / 1e9);
    }
    return rc;
}
