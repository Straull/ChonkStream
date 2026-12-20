// t_mtp.cpp — tests, validation and measurements of the MTP draft head (src/model/mtp.h).
//
//   t_mtp                                   self-test: GPU argmax vs host reference; the tiny checkpoints (build\mtp_tiny,
//                                           build\mtp_tk8) against their ncref dumps (fp32 / FP8 caches, CPU / mixed / GPU Inputs: & tests\make_inputs.ps1.
//                                           experts), rollback invariants, step == step_dev, trace on == off. "ALL: PASS".
//   t_mtp --check <ckpt> <dump.npz> [--kv fp8] [--iq fp8] [--gpu none|even|all] [--tol X]
//                                           teacher-forced comparison of every mtp.* array with an ncref dump
//   t_mtp --bench <ckpt> <dump.npz> [gen.bin]
//                                           cost of a head step / a 3-draft chain (real checkpoint); with a generation
//                                           file also the cost of a cycle's draft part while WALKING the generation (a
//                                           new token and new experts at every step: the figures a decode loop obtains)
//   t_mtp --gen <ckpt> <name> <effort> <n_new> <out.bin> <prompt text>
//                                           greedy generation with the engine (trace on) -> ids + final hidden h of every
//                                           position (tier provider, usage file build\mtp_usage.bin)
//   t_mtp --accept <ckpt> [--kv fp8] [--K 3] [--dump] <gen1.bin> [gen2.bin ...]
//                                           acceptance statistics of greedy drafts on those generations (loop form per
//                                           draft depth, all-positions form, estimate for T = 1 / min_p); checks the
//                                           files' (token, h) pairing ("ACCEPT: PASS"); --dump writes <gen>.drafts
// The independent reference of the review is tests/mtp_iref.py (numpy, no code shared with ncref.py or the engine):
//   mtp_iref.py dump <ckpt> <ncref dump.npz> ; mtp_iref.py gen <ckpt> <gen.bin> <out.npz> ; mtp_iref.py cmp <out.npz> <gen.bin.drafts>
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <list>
#include <memory>
#include <random>
#include <unordered_map>

#include "../src/cpu/cpuexp.h"
#include "../src/model/engine.h"
#include "../src/model/mtp.h"
#include "../src/model/npz.h"
#include "../src/tier/tier.h"
#include "../src/tier/tprov.h"
#include "../src/tok/chat.h"

using namespace nc;
using gpu::dptr;

static int g_fail = 0, g_checks = 0;
static void check(bool ok, const char* fmt, ...) {
    g_checks++;
    va_list ap;
    va_start(ap, fmt);
    char buf[2048];
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    printf("%s  %s\n", ok ? "PASS" : "FAIL", buf);
    fflush(stdout);
    if (!ok) g_fail++;
}

static std::string root() {
    const char* r = getenv("NC_ROOT");
    return r ? std::string(r) : std::string(".");
}

// Machine safety: a test must leave >= 1 GB of VRAM to the desktop. Stops with a clear message when `need` bytes plus
// that margin are not free.
static void require_vram(size_t need, const char* what) {
    const size_t margin = (size_t)1 << 30, fr = gpu::mem_free();
    if (fr < need + margin)
        die("%s needs ~%.0f MB of VRAM and must leave 1024 MB free, but only %.0f MB are free: stopping (another GPU program "
            "running?)", what, need / 1048576.0, fr / 1048576.0);
    printf("vram: %.0f MB free, %s needs ~%.0f MB (+1024 MB left free)\n", fr / 1048576.0, what, need / 1048576.0);
}
// VRAM estimate of a real-checkpoint run: unembedding + head weights/cache/scratch (~0.6 GB) + optional slab
static size_t est_vram(const ModelConfig& c, int slab_slots) {
    return (size_t)c.vocab * c.dim * 2 + ((size_t)640 << 20) + (size_t)slab_slots * expert_bytes(c);
}

static Checkpoint open_ckpt(const std::string& dir) {
    DWORD a = GetFileAttributesA((dir + "\\params.json").c_str());
    if (a != INVALID_FILE_ATTRIBUTES) return Checkpoint::open(dir);
    return Checkpoint::open(dir, root() + "\\assets\\params.nano.json");
}

// ------------------------------------------------------------------------------------------------ unembedding upload
// output.weight uploaded in row chunks (host memory: one chunk), as a plain BF16 gpu::Mat. Release with release_out.
static gpu::Mat upload_out(const Checkpoint& ck) {
    const ModelConfig& c = ck.cfg;
    const TensorInfo& t = ck.get("output.weight");
    if (t.dtype != DType::BF16 || t.shape.size() != 2 || t.shape[0] != c.vocab || t.shape[1] != c.dim) die("output.weight: unexpected dtype/shape");
    const size_t row = (size_t)c.dim * 2, n = (size_t)c.vocab * row;
    gpu::Mat m{MatKind::BF16, c.vocab, c.dim, gpu::alloc(n), 0};
    const size_t chunk_rows = std::max<size_t>(1, ((size_t)64 << 20) / row);
    std::vector<u8> buf(chunk_rows * row);
    for (size_t r0 = 0; r0 < (size_t)c.vocab; r0 += chunk_rows) {
        size_t nr = std::min(chunk_rows, (size_t)c.vocab - r0);
        ck.read_bytes(t.shard, t.offset + r0 * row, nr * row, buf.data());
        gpu::upload(m.w + (dptr)(r0 * row), buf.data(), nr * row);
    }
    return m;
}
static void release_out(gpu::Mat& m) {
    if (m.w) gpu::release(m.w);
    m.w = 0;
}

// ------------------------------------------------------------------------------------------------ test provider
// Reads the canonical records of the MTP block's experts from the checkpoint (LRU host cache) and evaluates them with
// nc::CpuExperts. rule: 0 = every expert on the CPU, 1 = even expert ids in a VRAM slab, 2 = every expert in the slab.
struct TestProvider : ExpertProvider {
    const Checkpoint& ck;
    ModelConfig c;
    std::vector<ExpertLoc> locs;
    CpuExperts& cpu;
    int rule;
    gpu::ExpertSlab* slab;
    size_t cap, rec_bytes;
    std::vector<int> slot_of;
    int next_slot = 0;
    std::unordered_map<int, std::pair<std::vector<u8>, std::list<int>::iterator>> cache;
    std::list<int> lru;
    std::vector<int> pend_id;
    std::vector<f32> pend_w;
    u64 reads = 0, evals = 0;
    double read_s = 0, eval_s = 0;
    std::vector<u8> canon;

    TestProvider(const Checkpoint& ck_, CpuExperts& cpu_, int rule_, gpu::ExpertSlab* slab_, size_t cap_records)
        : ck(ck_), c(ck_.cfg), cpu(cpu_), rule(rule_), slab(slab_), cap(cap_records) {
        locs = expert_locs(ck, c.n_moe);
        rec_bytes = expert_bytes(c);
        slot_of.assign((size_t)c.n_experts, -1);
        canon.resize(rec_bytes);
        if (rule && !slab) die("TestProvider: GPU rule without a slab");
    }
    bool on_gpu(int e) const { return rule == 2 || (rule == 1 && e % 2 == 0); }
    const u8* record(int e) {
        auto it = cache.find(e);
        if (it != cache.end()) {
            lru.splice(lru.begin(), lru, it->second.second);
            return it->second.first.data();
        }
        Timer t;
        ck.read_bytes(locs[(size_t)e].shard, locs[(size_t)e].offset, rec_bytes, canon.data());
        reads++;
        if (cache.size() >= cap) {
            int victim = lru.back();
            lru.pop_back();
            cache.erase(victim);
        }
        lru.push_front(e);
        auto& ent = cache[e];
        ent.second = lru.begin();
        ent.first.resize(rec_bytes);
        if (cpu.to_record(canon.data(), ent.first.data()) != 0) die("expert %d has scale bytes 255", e);
        read_s += t.sec();
        return ent.first.data();
    }
    void begin(int moe_ord, const int* ids, const f32* w, int k, std::vector<int>& gs, std::vector<f32>& gw) override {
        if (moe_ord != c.n_moe) die("TestProvider: moe_ord %d, expected the MTP ordinal %d", moe_ord, c.n_moe);
        gs.clear();
        gw.clear();
        pend_id.clear();
        pend_w.clear();
        for (int i = 0; i < k; i++) {
            const int e = ids[i];
            if (e < 0 || e >= c.n_experts) die("TestProvider: expert id %d", e);
            if (on_gpu(e)) {
                if (slot_of[(size_t)e] < 0) {
                    if (next_slot >= gpu::slab_slots(slab)) die("TestProvider: slab full");
                    ck.read_bytes(locs[(size_t)e].shard, locs[(size_t)e].offset, rec_bytes, canon.data());
                    gpu::slab_upload(slab, next_slot, canon.data());
                    slot_of[(size_t)e] = next_slot++;
                }
                gs.push_back(slot_of[(size_t)e]);
                gw.push_back(w[i]);
            } else {
                pend_id.push_back(e);
                pend_w.push_back(w[i]);
            }
        }
    }
    void finish(const f32* r, f32* z) override {
        std::vector<const u8*> recs;
        for (int e : pend_id) recs.push_back(record(e));
        Timer t;
        cpu.evaluate(r, recs.data(), pend_w.data(), (int)recs.size(), z);
        eval_s += t.sec();
        evals += recs.size();
        pend_id.clear();
        pend_w.clear();
    }
    bool has_cpu_work() const override { return !pend_id.empty(); }
};

// ------------------------------------------------------------------------------------------------ error measures
struct Err {
    double arr = 0, l2 = 0, absmax = 0;
};
static Err err_of(const f32* a, const f32* b, size_t n) {
    double m = 0, d = 0, s2 = 0, b2 = 0;
    bool finite = true;
    for (size_t i = 0; i < n; i++) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) finite = false;
        m = std::max(m, (double)std::fabs(b[i]));
        double e = std::fabs((double)a[i] - (double)b[i]);
        d = std::max(d, e);
        s2 += e * e;
        b2 += (double)b[i] * (double)b[i];
    }
    Err r;
    r.arr = m > 0 ? d / m : d;
    r.l2 = b2 > 0 ? std::sqrt(s2 / b2) : std::sqrt(s2);
    r.absmax = d;
    if (!finite) r.arr = r.l2 = INFINITY;
    return r;
}
struct Fam {
    double arr = 0, l2 = 0;
    int worst_row = -1, n = 0;
    void add(const Err& e, int row) {
        n++;
        if (e.arr > arr || !(e.arr == e.arr)) { arr = e.arr; worst_row = row; }
        l2 = std::max(l2, e.l2);
    }
};

// ------------------------------------------------------------------------------------------------ teacher-forced check
struct CheckOut {
    std::map<std::string, Fam> fam;
    int id_rows = 0, id_exact = 0, near_ties = 0, id_mismatch = 0;
    int w_rows = 0;
    int drafts_tf_ok = 0, drafts_free_ok = 0, K = 0;
    int pred_rows = 0, pred_ok = 0;
    bool pass = false;
};

// rows of the dump: T-1 prefill slots (pairs (ids[p+1], h[p])) and K draft steps
static CheckOut check_dump(const Checkpoint& ck, const gpu::Mat& out, const Npz& ref, const MtpOptions& mo, int gpu_rule, double tol,
                           bool verbose, gpu::ExpertSlab* slab, CpuExperts& cpu) {
    const ModelConfig& c = ck.cfg;
    CheckOut R;
    std::vector<i64> ids = ref.read_int("ids");
    const int T = (int)ids.size();
    const int K = (int)ref.info("mtp.draft").shape[0];
    R.K = K;
    std::vector<i64> rdraft = ref.read_int("mtp.draft");
    const int s = (int)ref.read_int("mtp.s")[0];
    const int rows = (int)ref.info("mtp.x").shape[0];
    if (rows != T - 1 + K) die("dump: mtp.x has %d rows, expected %d", rows, T - 1 + K);
    const bool has_pred = ref.has("mtp.pred");
    TestProvider prov(ck, cpu, gpu_rule, slab, 128);
    MtpOptions o = mo;
    o.trace = true;
    MtpHead head(ck, out, &prov, gpu_rule ? slab : nullptr, o);
    if (verbose) printf("    head VRAM (weights + %d-slot cache + scratch): %.1f MB\n", o.max_ctx, head.vram_bytes() / 1048576.0);
    const int Kt = c.top_k;
    // routing: exact ids, with near-tie detection on the engine's own keys; follow the reference at a near-tie
    std::vector<int> ref_ids_row((size_t)Kt);
    std::vector<f32> ref_w_row((size_t)Kt);
    const std::vector<f32> rbias = ck.has("mtp_layers.0.router_biases") ? ck.read_f32("mtp_layers.0.router_biases") : std::vector<f32>();
    bool follow = false;
    int cur_row = -1;
    head.set_route_hook([&](const f32* lg, int* idsx, f32* w) {
        R.id_rows++;
        bool same = true;
        for (int i = 0; i < Kt; i++) same = same && idsx[i] == ref_ids_row[(size_t)i];
        if (same) { R.id_exact++; return; }
        // near tie: at every rank the head's keys of the two choices differ by < 1e-6
        std::vector<f32> keys((size_t)c.n_experts);
        std::vector<int> tmp_ids((size_t)Kt);
        std::vector<f32> tmp_w((size_t)Kt);
        route_topk(lg, rbias.empty() ? nullptr : rbias.data(), c.n_experts, Kt, c.routed_scale, c.bias_in_score_space, tmp_ids.data(), tmp_w.data(),
                   keys.data());
        double gap = 0;
        for (int i = 0; i < Kt; i++) gap = std::max(gap, (double)std::fabs(keys[(size_t)idsx[i]] - keys[(size_t)ref_ids_row[(size_t)i]]));
        const bool is_near = gap < 1e-6;
        if (is_near) R.near_ties++;
        else R.id_mismatch++;
        if (verbose) {
            printf("    row %d: router ids differ (%s, max key gap %.2e):", cur_row, is_near ? "near-tie" : "MISMATCH", gap);
            for (int i = 0; i < Kt; i++) printf(" %d/%d", idsx[i], ref_ids_row[(size_t)i]);
            printf("\n");
        }
        if (follow) {
            for (int i = 0; i < Kt; i++) { idsx[i] = ref_ids_row[(size_t)i]; w[i] = ref_w_row[(size_t)i]; }
        }
    });
    follow = true;
    auto compare_row = [&](int row, bool logits_row, int kdraft) {
        const MtpTrace& tr = head.trace();
        const char* keys[] = {"x", "a", "z", "routed", "shared", "m"};
        for (const char* k : keys) {
            std::vector<f32> rv = ref.row_f32(std::string("mtp.") + k, row);
            const std::vector<f32>& ev = tr.f.at(k);
            if (rv.size() != ev.size()) die("mtp.%s: %zu vs %zu values", k, rv.size(), ev.size());
            R.fam[k].add(err_of(ev.data(), rv.data(), rv.size()), row);
        }
        std::vector<f32> rw = ref.row_f32("mtp.w", row);
        R.fam["w"].add(err_of(tr.f.at("w").data(), rw.data(), rw.size()), row);
        if (logits_row) {
            std::vector<f32> rl = ref.row_f32("mtp.logits", kdraft);
            R.fam["logits"].add(err_of(tr.f.at("logits").data(), rl.data(), rl.size()), kdraft);
        }
    };
    auto load_ref_route = [&](int row) {
        std::vector<i64> ri = ref.row_int("mtp.ids", row);
        std::vector<f32> rw = ref.row_f32("mtp.w", row);
        for (int i = 0; i < Kt; i++) { ref_ids_row[(size_t)i] = (int)ri[(size_t)i]; ref_w_row[(size_t)i] = rw[(size_t)i]; }
        cur_row = row;
    };
    // prefill slots (teacher forced: the dump's h)
    std::vector<i64> pred = has_pred ? ref.read_int("mtp.pred") : std::vector<i64>();
    for (int p = 0; p + 1 < T; p++) {
        load_ref_route(p);
        std::vector<f32> h = ref.row_f32("h", p);
        head.step((int)ids[(size_t)p + 1], h.data(), p, has_pred);
        if (has_pred) {
            R.pred_rows++;
            R.pred_ok += head.argmax() == (int)pred[(size_t)p];
        }
        compare_row(p, false, -1);
    }
    // draft steps, teacher forced: step k uses the dump's draft k-1 and the dump's m of the previous row
    for (int k = 0; k < K; k++) {
        const int row = T - 1 + k;
        load_ref_route(row);
        std::vector<f32> g = k == 0 ? ref.row_f32("h", T - 1) : ref.row_f32("mtp.m", row - 1);
        const int tok = k == 0 ? s : (int)rdraft[(size_t)k - 1];
        head.step(tok, g.data(), row, true);
        R.drafts_tf_ok += head.argmax() == (int)rdraft[(size_t)k];
        compare_row(row, true, k);
    }
    // free-running chain from the same state (the head's own m, its own drafts), no reference following
    head.set_route_hook(nullptr);
    head.set_trace(false);
    head.truncate(T - 1);
    std::vector<f32> hP = ref.row_f32("h", T - 1);
    std::vector<int> d((size_t)K);
    head.draft(s, hP.data(), T - 1, K, d.data());
    for (int k = 0; k < K; k++) R.drafts_free_ok += d[(size_t)k] == (int)rdraft[(size_t)k];
    if (verbose) {
        printf("    drafts: engine");
        for (int k = 0; k < K; k++) printf(" %d", d[(size_t)k]);
        printf(" ; reference");
        for (int k = 0; k < K; k++) printf(" %d", (int)rdraft[(size_t)k]);
        printf("\n");
    }
    bool ok = R.id_mismatch == 0 && R.drafts_tf_ok == K && R.drafts_free_ok == K && (!has_pred || R.pred_ok == R.pred_rows);
    for (auto& kv : R.fam) ok = ok && kv.second.arr <= tol && kv.second.l2 <= tol;
    R.pass = ok;
    return R;
}

static void print_check(const CheckOut& R, const char* title) {
    printf("  %s: router rows %d, exact %d, mismatches %d; drafts teacher-forced %d/%d, free-running %d/%d; prefill argmax %d/%d\n", title,
           R.id_rows, R.id_exact, R.id_mismatch, R.drafts_tf_ok, R.K, R.drafts_free_ok, R.K, R.pred_ok, R.pred_rows);
    for (auto& kv : R.fam)
        printf("    %-7s arrays %3d  max array err %.3e (row %d)  max l2 err %.3e\n", kv.first.c_str(), kv.second.n, kv.second.arr, kv.second.worst_row,
               kv.second.l2);
}

// ------------------------------------------------------------------------------------------------ argmax test
static int host_argmax(const std::vector<f32>& v) {
    int b = 0;
    for (int i = 1; i < (int)v.size(); i++) {
        bool nb = v[(size_t)b] != v[(size_t)b], ni = v[(size_t)i] != v[(size_t)i];
        if (nb) break;
        if (ni || v[(size_t)i] > v[(size_t)b]) b = i;
    }
    return b;
}
static void test_argmax() {
    std::mt19937 rng(7);
    dptr out = gpu::alloc(8);
    const int sizes[] = {1, 2, 255, 256, 257, 1000, 40961, 262144};
    int bad = 0, cases = 0;
    for (int n : sizes) {
        dptr x = gpu::alloc((size_t)n * 4);
        for (int variant = 0; variant < 7; variant++) {
            std::vector<f32> v((size_t)n);
            std::normal_distribution<f32> nd(0, 3);
            for (auto& e : v) e = nd(rng);
            if (variant == 1) for (auto& e : v) e = std::round(e);                      // many exact ties
            if (variant == 2) for (auto& e : v) e = 1.0f;                                // all equal -> 0
            if (variant == 3 && n > 3) { v[(size_t)n / 2] = NAN; v[(size_t)n - 1] = NAN; }   // first NaN wins
            if (variant == 4) for (auto& e : v) e = -0.0f;                               // -0 == +0
            if (variant == 4 && n > 5) v[5] = 0.0f;
            if (variant == 5) for (auto& e : v) e = -INFINITY;
            if (variant == 6 && n > 2) { v[(size_t)n - 1] = INFINITY; v[1] = INFINITY; }
            gpu::upload(x, v.data(), (size_t)n * 4);
            mtp_argmax(x, n, out);
            int r[2];
            gpu::download(r, out, 8);
            cases++;
            if (r[0] != host_argmax(v)) {
                bad++;
                printf("    argmax n=%d variant %d: gpu %d host %d\n", n, variant, r[0], host_argmax(v));
            }
        }
        gpu::release(x);
    }
    gpu::release(out);
    check(bad == 0, "GPU argmax == host first-maximum argmax (NaN first, ties -> lower index) on %d cases", cases);
}

// ------------------------------------------------------------------------------------------------ rollback invariants
// After a draft round (speculative slots) + truncation + catch-up with true pairs, the head must produce the same
// outputs as a head that only ever saw the true pairs. Sequence: random true pairs (tokens, hidden vectors).
static void test_rollback(const Checkpoint& ck, const gpu::Mat& out, CpuExperts& cpu, const MtpOptions& mo, const char* name) {
    const ModelConfig& c = ck.cfg;
    std::mt19937 rng(11);
    const int N = 24;
    std::vector<int> tok((size_t)N + 1);
    std::vector<std::vector<f32>> h((size_t)N, std::vector<f32>((size_t)c.dim));
    std::normal_distribution<f32> nd(0, 1);
    for (auto& t : tok) t = (int)(rng() % (u32)c.vocab);
    for (auto& v : h) for (auto& e : v) e = nd(rng);
    TestProvider pa(ck, cpu, 0, nullptr, 64), pb(ck, cpu, 0, nullptr, 64);
    MtpHead A(ck, out, &pa, nullptr, mo), Bh(ck, out, &pb, nullptr, mo);
    // A: plain true pairs, logits at every slot
    std::vector<int> amax_a((size_t)N);
    std::vector<std::vector<f32>> m_a((size_t)N);
    for (int p = 0; p < N; p++) {
        A.step(tok[(size_t)p + 1], h[(size_t)p].data(), p, true);
        amax_a[(size_t)p] = A.argmax();
        m_a[(size_t)p] = A.hidden();
    }
    // B: draft rounds with K = 3 at irregular positions, truncation and catch-up, then true pairs
    double worst = 0;
    bool amax_same = true;
    int P = 0, rounds = 0;
    std::vector<int> d(3);
    while (P < N) {
        Bh.draft(tok[(size_t)P + 1], h[(size_t)P].data(), P, 3, d.data());       // slot P true, P+1.. speculative
        amax_same = amax_same && d[0] == amax_a[(size_t)P];                      // the first draft step is the true pair at P
        rounds++;
        const int a = (int)(rng() % 3);                // pretend a accepted drafts
        // catch-up: slots P+1..P+a with true pairs (overwriting the speculative rows), checked against A
        for (int j = 1; j <= a && P + j < N; j++) {
            Bh.step(tok[(size_t)P + j + 1], h[(size_t)P + j].data(), P + j, true);
            worst = std::max(worst, err_of(Bh.hidden().data(), m_a[(size_t)P + j].data(), (size_t)c.dim).arr);
            amax_same = amax_same && Bh.argmax() == amax_a[(size_t)P + j];
        }
        P = P + 1 + a;
        if (P < N) Bh.truncate(P);                     // the next round writes slot P itself
    }
    check(worst == 0.0 && amax_same, "%s: %d draft rounds with truncation + catch-up reproduce the true-pair outputs bit for bit (max err %.3e)",
          name, rounds, worst);
    // first step of a draft = true pair: compare the round-start outputs too (re-run B from scratch with drafts at every P)
    TestProvider pc(ck, cpu, 0, nullptr, 64);
    MtpHead C(ck, out, &pc, nullptr, mo);
    double w2 = 0;
    bool am2 = true;
    for (int p = 0; p < N; p++) {
        if (p > 0) C.truncate(p);
        C.draft(tok[(size_t)p + 1], h[(size_t)p].data(), p, 3, d.data());
        am2 = am2 && d[0] == amax_a[(size_t)p];
        C.truncate(p + 1);
        C.step(tok[(size_t)p + 1], h[(size_t)p].data(), p, true);      // overwrite slot p again (same pair)
        w2 = std::max(w2, err_of(C.hidden().data(), m_a[(size_t)p].data(), (size_t)c.dim).arr);
    }
    check(w2 == 0.0 && am2, "%s: drafting at every position (speculative rows dropped each time) leaves the true-pair state identical (err %.3e)",
          name, w2);
}

// step == step_dev, trace on == off
static void test_equivalence(const Checkpoint& ck, const gpu::Mat& out, CpuExperts& cpu, const MtpOptions& mo, const char* name) {
    const ModelConfig& c = ck.cfg;
    std::mt19937 rng(5);
    std::normal_distribution<f32> nd(0, 1);
    TestProvider pa(ck, cpu, 0, nullptr, 64), pb(ck, cpu, 0, nullptr, 64);
    MtpOptions ta = mo, tb = mo;
    ta.trace = true;
    tb.trace = false;
    MtpHead A(ck, out, &pa, nullptr, ta), Bh(ck, out, &pb, nullptr, tb);
    dptr hd = gpu::alloc((size_t)c.dim * 4);
    bool same = true;
    for (int p = 0; p < 10; p++) {
        std::vector<f32> h((size_t)c.dim);
        for (auto& e : h) e = nd(rng);
        int t = (int)(rng() % (u32)c.vocab);
        gpu::upload(hd, h.data(), h.size() * 4);
        A.step(t, h.data(), p, true);
        Bh.step_dev(t, hd, p, true);
        same = same && A.argmax() == Bh.argmax() && memcmp(A.hidden().data(), Bh.hidden().data(), (size_t)c.dim * 4) == 0 &&
               memcmp(A.logits(), Bh.logits(), (size_t)c.vocab * 4) == 0;
    }
    gpu::release(hd);
    check(same, "%s: step (host hidden, trace on) == step_dev (device hidden, trace off), bit for bit, 10 steps", name);
}

// Review tests (independent of ncref): the chain of draft() against a chain built by hand through the HOST (logits
// downloaded, argmax taken on the host, the hidden vector downloaded and fed back with step()), draft_dev, max_logit,
// logits_out, reset(), and the catch-up requirement itself (a head whose accepted slots are NOT rewritten with the true
// pairs must differ: otherwise the rollback test above would prove nothing).
static void test_chain(const Checkpoint& ck, const gpu::Mat& out, CpuExperts& cpu, const MtpOptions& mo, const char* name) {
    const ModelConfig& c = ck.cfg;
    std::mt19937 rng(23);
    std::normal_distribution<f32> nd(0, 1);
    const int N = 12, K = 3;
    std::vector<int> tok((size_t)N + 1);
    std::vector<std::vector<f32>> h((size_t)N, std::vector<f32>((size_t)c.dim));
    for (auto& t : tok) t = (int)(rng() % (u32)c.vocab);
    for (auto& v : h) for (auto& e : v) e = nd(rng);
    TestProvider pa(ck, cpu, 0, nullptr, 64), pb(ck, cpu, 0, nullptr, 64), pc(ck, cpu, 0, nullptr, 64);
    MtpHead A(ck, out, &pa, nullptr, mo), Bh(ck, out, &pb, nullptr, mo), C(ck, out, &pc, nullptr, mo);
    dptr hd = gpu::alloc((size_t)c.dim * 4);
    std::vector<int> dB((size_t)K), dC((size_t)K), first((size_t)N * K);
    std::vector<f32> lgB((size_t)K * (size_t)c.vocab);
    bool chain = true, dev = true, mxl = true, lgo = true, lens = true;
    for (int p = 0; p < N; p++) {
        Bh.draft(tok[(size_t)p + 1], h[(size_t)p].data(), p, K, dB.data(), lgB.data());
        lens = lens && Bh.len() == p + K;
        // by hand, every value through the host
        A.step(tok[(size_t)p + 1], h[(size_t)p].data(), p, true);
        for (int k = 0; k < K; k++) {
            std::vector<f32> lg(A.logits(), A.logits() + c.vocab);
            const int d = host_argmax(lg);
            chain = chain && d == dB[(size_t)k] && d == A.argmax();
            const f32 ml = A.max_logit();
            mxl = mxl && memcmp(&ml, &lg[(size_t)d], 4) == 0;
            lgo = lgo && memcmp(lg.data(), lgB.data() + (size_t)k * (size_t)c.vocab, (size_t)c.vocab * 4) == 0;
            if (k + 1 < K) {
                std::vector<f32> mh = A.hidden();              // the post-mtp_norm output of this step, fed back
                A.step(d, mh.data(), p + k + 1, true);
            }
        }
        gpu::upload(hd, h[(size_t)p].data(), (size_t)c.dim * 4);
        C.draft_dev(tok[(size_t)p + 1], hd, p, K, dC.data());
        dev = dev && dC == dB;
        for (int k = 0; k < K; k++) first[(size_t)p * K + (size_t)k] = dB[(size_t)k];
        A.truncate(p + 1); Bh.truncate(p + 1); C.truncate(p + 1);
        lens = lens && Bh.len() == p + 1;
    }
    check(chain, "%s: draft() == a chain built by hand through the host (host argmax of the downloaded logits, hidden() fed back with step()), %d positions x %d drafts",
          name, N, K);
    check(dev && lgo && mxl && lens, "%s: draft_dev == draft, logits_out == logits() of every step bit for bit, max_logit() == logits()[argmax()], len() == P + K then P + 1", name);
    // reset(): the same sequence again gives the same drafts
    Bh.reset();
    bool again = Bh.len() == 0;
    for (int p = 0; p < N; p++) {
        Bh.draft(tok[(size_t)p + 1], h[(size_t)p].data(), p, K, dB.data());
        for (int k = 0; k < K; k++) again = again && dB[(size_t)k] == first[(size_t)p * K + (size_t)k];
        Bh.truncate(p + 1);
    }
    check(again, "%s: reset() then the same sequence reproduces the same %d drafts", name, N * K);
    // the catch-up is REQUIRED: slots written while chaining hold (draft, m), not (true token, trunk h). A head that
    // keeps them and continues with a true pair at slot K must differ from the true-pair head at that slot.
    A.reset(); C.reset();
    for (int p = 0; p <= K; p++) A.step(tok[(size_t)p + 1], h[(size_t)p].data(), p, false);
    std::vector<f32> m_true = A.hidden();
    C.draft(tok[1], h[0].data(), 0, K, dC.data());                             // slots 1..K-1 speculative
    C.step(tok[(size_t)K], h[(size_t)K - 1].data(), K - 1, false);             // only the last one caught up
    C.step(tok[(size_t)K + 1], h[(size_t)K].data(), K, false);
    const double e_skip = err_of(C.hidden().data(), m_true.data(), (size_t)c.dim).arr;
    C.truncate(1);
    for (int p = 1; p <= K; p++) C.step(tok[(size_t)p + 1], h[(size_t)p].data(), p, false);
    const double e_caught = err_of(C.hidden().data(), m_true.data(), (size_t)c.dim).arr;
    check(e_skip > 1e-6 && e_caught == 0.0, "%s: without the catch-up of the accepted slots the next true step differs (err %.2e); with it, it is identical (err %.1e)",
          name, e_skip, e_caught);
    gpu::release(hd);
}

// Progressive cache (MtpOptions::kv_grow): a growth step may call the process-wide allocation hook, which in the engine
// is the VRAM hand-over (experts are moved out of the slab). The engine's contract: never between ExpertProvider::begin
// and finish. The head must therefore commit the row of a step BEFORE it routes. The test declares the committed rows
// as cached (zero-filled), pretends that no VRAM is free, and looks at WHEN the hook is called during the next step.
struct GrowProbe {
    int* begins = nullptr;            // the provider's begin() counter
    const ExpertProvider* prov = nullptr;
    int begins_at_start = 0, hook_calls = 0;
    bool mid_step = false, full = true;
};
static bool grow_hook(size_t, void* u) {
    GrowProbe* p = (GrowProbe*)u;
    p->hook_calls++;
    if (*p->begins != p->begins_at_start || p->prov->has_cpu_work()) p->mid_step = true;
    p->full = false;                  // "the hand-over made room"
    return true;
}
static size_t grow_free(void* u) { return ((GrowProbe*)u)->full ? 0 : (size_t)1 << 40; }
struct CountingProvider : TestProvider {
    using TestProvider::TestProvider;
    int begins = 0;
    void begin(int moe_ord, const int* ids, const f32* w, int k, std::vector<int>& gs, std::vector<f32>& gw) override {
        begins++;
        TestProvider::begin(moe_ord, ids, w, k, gs, gw);
    }
};
static void test_grow_hook(const Checkpoint& ck, const gpu::Mat& out, CpuExperts& cpu) {
    const ModelConfig& c = ck.cfg;
    MtpOptions mo;
    mo.kv_grow = true;
    mo.max_ctx = 1 << 20;
    CountingProvider prov(ck, cpu, 0, nullptr, 64);
    MtpHead head(ck, out, &prov, nullptr, mo);
    gpu::AttCore* att = head.att();
    const int cap = gpu::attn_capacity(att);
    if (!gpu::attn_progressive(att) || cap >= mo.max_ctx) {
        printf("SKIP  progressive-cache hook timing: the driver has no virtual memory management (cache allocated in full)\n");
        return;
    }
    const gpu::AttDims& d = gpu::attn_dims(att);
    gpu::fill8(gpu::attn_K(att), 0, (size_t)cap * d.head_dim * 4);
    gpu::fill8(gpu::attn_V(att), 0, (size_t)cap * d.head_dim * 4);
    gpu::fill8(gpu::attn_IK(att), 0, (size_t)cap * d.idx_dim * 4);
    gpu::attn_dbg_set_len(att, cap);                          // `cap` zero rows are "cached": the next row needs a growth step
    std::mt19937 rng(3);
    std::normal_distribution<f32> nd(0, 1);
    std::vector<f32> h((size_t)c.dim);
    for (auto& e : h) e = nd(rng);
    GrowProbe pr;
    pr.begins = &prov.begins;
    pr.prov = &prov;
    pr.begins_at_start = prov.begins;
    gpu::attn_set_alloc_hook(grow_hook, &pr);
    gpu::attn_dbg_set_mem_free(grow_free, &pr);
    head.step(1, h.data(), cap, true);
    const int am = head.argmax();
    gpu::attn_dbg_set_mem_free(nullptr, nullptr);
    gpu::attn_set_alloc_hook(nullptr, nullptr);
    check(pr.hook_calls >= 1 && !pr.mid_step && prov.begins == pr.begins_at_start + 1 && gpu::attn_capacity(att) > cap && am >= 0,
          "progressive cache: the growth step of slot %d called the allocation hook %d time(s), %s ExpertProvider::begin (never between begin and finish)",
          cap, pr.hook_calls, pr.mid_step ? "AFTER" : "before");
}

// ------------------------------------------------------------------------------------------------ self-test
static int selftest() {
    gpu::init();
    require_vram((size_t)300 << 20, "the tiny-model self-test");
    test_argmax();
    struct Case { const char* ck; const char* dump; bool kv8, iq8; };
    const Case cases[] = {{"mtp_tiny", "mtp_tiny_fp32.npz", false, false}, {"mtp_tiny", "mtp_tiny_fp8.npz", true, false},
                          {"mtp_tk8", "mtp_tk8_fp32.npz", false, false}, {"mtp_tk8", "mtp_tk8_fp8.npz", true, true}};
    for (const Case& cs : cases) {
        const std::string dir = root() + "\\build\\" + cs.ck;
        Checkpoint ck = Checkpoint::open(dir);
        gpu::Mat out = upload_out(ck);
        CpuExperts cpu(ck.cfg, 1);
        Npz ref(root() + "\\build\\" + cs.dump);
        MtpOptions mo;
        mo.kv_fp8 = cs.kv8;
        mo.iq_fp8 = cs.iq8;
        mo.max_ctx = 64;
        for (int rule = 0; rule < 3; rule++) {
            // the slab keeps its records between rules: a fresh slab per rule keeps the TestProvider's numbering simple
            gpu::ExpertSlab* sl = gpu::slab_create(ck.cfg, ck.cfg.n_experts);
            CheckOut R = check_dump(ck, out, ref, mo, rule, 2e-4, false, sl, cpu);
            std::string t = strf("%s vs %s, experts %s", cs.ck, cs.dump, rule == 0 ? "CPU" : rule == 1 ? "mixed" : "GPU");
            print_check(R, t.c_str());
            check(R.pass, "%s: every mtp.* array within 2e-4 (array and l2), router ids exact, drafts equal", t.c_str());
            gpu::slab_free(sl);
        }
        test_rollback(ck, out, cpu, mo, strf("%s %s", cs.ck, cs.kv8 ? "fp8" : "fp32").c_str());
        test_equivalence(ck, out, cpu, mo, strf("%s %s", cs.ck, cs.kv8 ? "fp8" : "fp32").c_str());
        test_chain(ck, out, cpu, mo, strf("%s %s", cs.ck, cs.kv8 ? "fp8" : "fp32").c_str());
        release_out(out);
    }
    // grow mode works like full allocation (tiny, fp32)
    {
        Checkpoint ck = Checkpoint::open(root() + "\\build\\mtp_tiny");
        gpu::Mat out = upload_out(ck);
        CpuExperts cpu(ck.cfg, 1);
        Npz ref(root() + "\\build\\mtp_tiny_fp32.npz");
        MtpOptions mo;
        mo.kv_grow = true;
        mo.max_ctx = 4096;
        CheckOut R = check_dump(ck, out, ref, mo, 0, 2e-4, false, nullptr, cpu);
        print_check(R, "mtp_tiny fp32, progressive cache");
        check(R.pass, "mtp_tiny with AttOpts::grow: every mtp.* array within 2e-4, drafts equal");
        test_grow_hook(ck, out, cpu);
        release_out(out);
    }
    printf("%d checks, %d failed\n", g_checks, g_fail);
    printf(g_fail ? "ALL: FAIL\n" : "ALL: PASS\n");
    return g_fail ? 1 : 0;
}

// ------------------------------------------------------------------------------------------------ --check (any ckpt)
static int cmd_check(int argc, char** argv) {
    if (argc < 4) die("usage: t_mtp --check <ckpt> <dump.npz> [--kv fp8] [--iq fp8] [--gpu none|even|all] [--tol X]");
    std::string dir = argv[2], dump = argv[3];
    MtpOptions mo;
    int rule = 0;
    double tol = 2e-4;
    for (int i = 4; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--kv" && i + 1 < argc) mo.kv_fp8 = std::string(argv[++i]) == "fp8";
        else if (a == "--iq" && i + 1 < argc) mo.iq_fp8 = std::string(argv[++i]) == "fp8";
        else if (a == "--gpu" && i + 1 < argc) { std::string g = argv[++i]; rule = g == "all" ? 2 : g == "even" ? 1 : 0; }
        else if (a == "--tol" && i + 1 < argc) tol = atof(argv[++i]);
        else die("unknown argument %s", a.c_str());
    }
    gpu::init();
    Checkpoint ck = open_ckpt(dir);
    require_vram(est_vram(ck.cfg, rule ? ck.cfg.n_experts : 0), "--check");
    Timer t;
    gpu::Mat out = upload_out(ck);
    CpuExperts cpu(ck.cfg, 4);
    gpu::ExpertSlab* slab = rule ? gpu::slab_create(ck.cfg, ck.cfg.n_experts) : nullptr;
    Npz ref(dump);
    mo.max_ctx = 256;
    CheckOut R = check_dump(ck, out, ref, mo, rule, tol, true, slab, cpu);
    print_check(R, strf("%s (%.1f s)", dump.c_str(), t.sec()).c_str());
    check(R.pass, "teacher-forced comparison within %.1e", tol);
    if (slab) gpu::slab_free(slab);
    release_out(out);
    printf(g_fail ? "ALL: FAIL\n" : "ALL: PASS\n");
    return g_fail ? 1 : 0;
}

// ------------------------------------------------------------------------------------------------ generation files
// Written by --gen: "MTPG" | i32 dim | i32 n_prompt | i32 n_fed | i32 n_ids | i32 ids[n_ids] | f32 h[n_fed][dim].
// ids = prompt + generated tokens; h[p] = the trunk's final normed hidden of position p (p < n_fed = n_ids - 1).
struct GenFile {
    std::string path;
    int dim = 0, n_prompt = 0, n_fed = 0;
    std::vector<int> ids;
    std::vector<f32> h;
};
static GenFile read_gen(const std::string& p) {
    GenFile g;
    g.path = p;
    FILE* f = fopen(p.c_str(), "rb");
    if (!f) die("cannot read %s", p.c_str());
    char mg[4];
    int hdr[4];
    if (fread(mg, 1, 4, f) != 4 || memcmp(mg, "MTPG", 4) || fread(hdr, 4, 4, f) != 4) die("%s: not a gen file", p.c_str());
    g.dim = hdr[0]; g.n_prompt = hdr[1]; g.n_fed = hdr[2];
    if (g.dim < 1 || g.n_prompt < 1 || g.n_fed < g.n_prompt || hdr[3] != g.n_fed + 1 || g.n_fed > (1 << 22))
        die("%s: inconsistent header (dim %d, %d prompt tokens, %d fed positions, %d ids)", p.c_str(), g.dim, g.n_prompt, g.n_fed, hdr[3]);
    g.ids.resize((size_t)hdr[3]);
    g.h.resize((size_t)g.n_fed * (size_t)g.dim);
    if (fread(g.ids.data(), 4, g.ids.size(), f) != g.ids.size() || fread(g.h.data(), 4, g.h.size(), f) != g.h.size()) die("%s: truncated", p.c_str());
    fclose(f);
    return g;
}

// ------------------------------------------------------------------------------------------------ --bench
static int cmd_bench(int argc, char** argv) {
    if (argc < 4) die("usage: t_mtp --bench <ckpt> <dump.npz> [gen.bin]");
    gpu::init();
    Checkpoint ck = open_ckpt(argv[2]);
    const ModelConfig& c = ck.cfg;
    Npz ref(argv[3]);
    const bool have_gen = argc >= 5;
    const std::string gen_path = have_gen ? argv[4] : "";
    GenFile gf;
    if (have_gen) {
        gf = read_gen(gen_path);
        if (gf.dim != c.dim) die("%s: dim %d", gen_path.c_str(), gf.dim);
    }
    require_vram(est_vram(c, c.n_experts), "--bench");
    std::vector<i64> ids = ref.read_int("ids");
    const int T = (int)ids.size();
    std::vector<std::vector<f32>> h((size_t)T);
    for (int p = 0; p < T; p++) h[(size_t)p] = ref.row_f32("h", p);
    gpu::Mat out = upload_out(ck);
    CpuExperts cpu(c, 0);
    printf("bench: %s, %d true pairs from %s, CPU experts: %s with %d threads\n", gpu::device_name(), T - 1, argv[3], cpu.fast() ? "AVX-512" : "generic",
           cpu.threads());
    // unembedding alone
    {
        dptr x = gpu::alloc((size_t)c.dim * 4), lg = gpu::alloc((size_t)c.vocab * 4), am = gpu::alloc(8);
        gpu::upload(x, h[0].data(), (size_t)c.dim * 4);
        for (int i = 0; i < 3; i++) { gpu::mv(out, x, lg, 1); mtp_argmax(lg, c.vocab, am); }
        gpu::sync();
        const int n = 50;
        Timer t;
        for (int i = 0; i < n; i++) gpu::mv(out, x, lg, 1);
        gpu::sync();
        double t_mv = t.sec() / n;
        t.reset();
        for (int i = 0; i < n; i++) mtp_argmax(lg, c.vocab, am);
        gpu::sync();
        double t_am = t.sec() / n;
        t.reset();
        int r[2];
        for (int i = 0; i < n; i++) { gpu::mv(out, x, lg, 1); mtp_argmax(lg, c.vocab, am); gpu::download(r, am, 8); }
        double t_all = t.sec() / n;
        printf("unembedding (262144x3072 BF16, plain kernel): mv %.3f ms, GPU argmax %.3f ms, mv + argmax + download %.3f ms\n", t_mv * 1e3, t_am * 1e3,
               t_all * 1e3);
        gpu::release(x); gpu::release(lg); gpu::release(am);
    }
    for (int rule : {0, 2}) {
        gpu::ExpertSlab* slab = rule ? gpu::slab_create(c, c.n_experts) : nullptr;
        TestProvider prov(ck, cpu, rule, slab, 300);       // at most 300 records (1.0 GB) of host memory
        MtpOptions mo;
        mo.max_ctx = 512;
        MtpHead head(ck, out, &prov, slab, mo);
        // warm-up: every true pair twice (experts read and cached / uploaded, kernels compiled)
        for (int pass = 0; pass < 2; pass++)
            for (int p = 0; p + 1 < T; p++) head.step((int)ids[(size_t)p + 1], h[(size_t)p].data(), p, false);
        gpu::sync();
        const char* tag = rule ? "experts on the GPU (slab of all 512)" : "experts on the CPU (RAM-resident records)";
        // (1) head step without logits, synchronised after each step
        head.reset_stats();
        const int P = T - 2;
        const int n = 40;
        Timer t;
        for (int i = 0; i < n; i++) { head.step((int)ids[(size_t)P + 1], h[(size_t)P].data(), P, false); gpu::sync(); }
        double t_block = t.sec() / n;
        MtpStats s1 = head.stats();
        // (2) head step with logits and the argmax download
        head.reset_stats();
        t.reset();
        for (int i = 0; i < n; i++) { head.step((int)ids[(size_t)P + 1], h[(size_t)P].data(), P, true); head.argmax(); }
        double t_logit = t.sec() / n;
        // (3) 3-draft chain with the sync each draft token needs
        std::vector<int> d(3);
        head.reset_stats();
        t.reset();
        for (int i = 0; i < n; i++) { head.draft((int)ids[(size_t)P + 1], h[(size_t)P].data(), P, 3, d.data()); }
        double t_chain = t.sec() / n;
        MtpStats s3 = head.stats();
        // (3b) draft part of a speculative cycle for d = 1, 2, 3 (draft(): d steps with logits, d draft-token syncs,
        // then the truncation back to P + 1 a cycle does before verification)
        double t_d[4] = {0, 0, 0, 0};
        for (int dd = 1; dd <= 3; dd++) {
            t.reset();
            for (int i = 0; i < n; i++) { head.draft((int)ids[(size_t)P + 1], h[(size_t)P].data(), P, dd, d.data()); head.truncate(P + 1); }
            t_d[dd] = t.sec() / n;
        }
        // (4) the same 3 steps queued: tokens known in advance (no draft-token download), one sync at the end
        t.reset();
        for (int i = 0; i < n; i++) {
            head.step((int)ids[(size_t)P + 1], h[(size_t)P].data(), P, true);
            head.step_dev(d[0], head.hidden_dev(), P + 1, true);
            head.step_dev(d[1], head.hidden_dev(), P + 2, true);
            head.argmax();
        }
        double t_queued = t.sec() / n;
        // (5) catch-up / prefill step (no logits, tail left queued, no sync per step):
        head.truncate(0);
        gpu::sync();
        t.reset();
        for (int p = 0; p + 1 < T; p++) head.step((int)ids[(size_t)p + 1], h[(size_t)p].data(), p, false);
        gpu::sync();
        double t_prefill = t.sec() / (T - 1);
        printf("%s:\n", tag);
        printf("  head step without logits (synced): %.3f ms   [phases per step:", t_block * 1e3);
        for (int ph = 0; ph < MP_COUNT; ph++) printf(" %s %.3f", mtp_phase_name(ph), s1.sec[ph] * 1e3 / n);
        printf("]\n");
        printf("  head step with logits + argmax download: %.3f ms (=> unembedding + argmax in the step: %.3f ms)\n", t_logit * 1e3,
               (t_logit - t_block) * 1e3);
        printf("  3-draft chain (draft(), 3 argmax syncs): %.3f ms   [phases per chain:", t_chain * 1e3);
        for (int ph = 0; ph < MP_COUNT; ph++) printf(" %s %.3f", mtp_phase_name(ph), s3.sec[ph] * 1e3 / n);
        printf("]\n");
        printf("  draft part of a cycle C_draft(d) (draft(d) + truncate): d=1 %.3f ms, d=2 %.3f ms, d=3 %.3f ms\n", t_d[1] * 1e3, t_d[2] * 1e3,
               t_d[3] * 1e3);
        printf("  3 steps with logits, tokens known (only the routing syncs): %.3f ms\n", t_queued * 1e3);
        printf("  prefill / catch-up steps without logits, unsynchronised: %.3f ms per step (%d steps)\n", t_prefill * 1e3, T - 1);
        if (!rule) printf("  CPU expert evaluation inside finish: %.3f ms per step (10 experts)\n", prov.evals ? prov.eval_s * 1e3 / ((double)prov.evals / c.top_k) : 0.0);
        // (6) THE REALISTIC FIGURES. Everything above repeats ONE position: the same token and the same 10 experts every
        // time, i.e. an embedding row in the page cache and (CPU experts) 33 MB of expert records that stay in the L3
        // cache. A decode loop meets a different token and different experts at every step. Here the head walks a real
        // generation (t_mtp --gen file): at every position P the cycle's draft part = draft(d) + truncate(P + 1), then
        // the next position; the catch-up / prefill figure is the plain true-pair walk. One untimed pass first (expert
        // uploads / reads), then the timed pass; the time the test provider spends READING records from the checkpoint
        // in the timed pass (its RAM cache is bounded) is subtracted and shown.
        if (have_gen) {
            if (gf.n_fed + 3 > mo.max_ctx) die("bench: the generation has %d positions, the head cache %d slots", gf.n_fed, mo.max_ctx);
            const int G0 = gf.n_prompt - 1, npos = gf.n_fed - G0;
            auto pair_h = [&](int p) { return gf.h.data() + (size_t)p * c.dim; };
            head.reset();
            for (int p = 0; p < G0; p++) head.step(gf.ids[(size_t)p + 1], pair_h(p), p, false);
            gpu::sync();
            // per figure: one untimed pass, then 3 timed passes; the MEDIAN is reported with the minimum (the machine is
            // shared: other CPU jobs run during the measurement)
            const int NP = 4;
            double c_d[4] = {0, 0, 0, 0}, cmin_d[4] = {0, 0, 0, 0}, rd_d[4] = {0, 0, 0, 0};
            MtpStats sd[4];
            auto med3 = [](double a, double b, double cc) { return std::max(std::min(a, b), std::min(std::max(a, b), cc)); };
            for (int dd = 1; dd <= 3; dd++) {
                double v[NP] = {}, rv[NP] = {};
                for (int pass = 0; pass < NP; pass++) {
                    head.truncate(G0);
                    gpu::sync();
                    head.reset_stats();
                    const double r0 = prov.read_s;
                    t.reset();
                    for (int P = G0; P < gf.n_fed; P++) { head.draft(gf.ids[(size_t)P + 1], pair_h(P), P, dd, d.data()); head.truncate(P + 1); }
                    gpu::sync();
                    const double el = t.sec();
                    rv[pass] = (prov.read_s - r0) / npos;
                    v[pass] = el / npos - rv[pass];
                    if (pass == NP - 1) sd[dd] = head.stats();
                }
                c_d[dd] = med3(v[1], v[2], v[3]);
                cmin_d[dd] = std::min(v[1], std::min(v[2], v[3]));
                rd_d[dd] = med3(rv[1], rv[2], rv[3]);
            }
            double c_cu = 0, cmin_cu = 0, rd_cu = 0;
            {
                double v[NP] = {}, rv[NP] = {};
                for (int pass = 0; pass < NP; pass++) {
                    head.truncate(G0);
                    gpu::sync();
                    const double r0 = prov.read_s;
                    t.reset();
                    for (int P = G0; P < gf.n_fed; P++) head.step(gf.ids[(size_t)P + 1], pair_h(P), P, false);
                    gpu::sync();
                    rv[pass] = (prov.read_s - r0) / npos;
                    v[pass] = t.sec() / npos - rv[pass];
                }
                c_cu = med3(v[1], v[2], v[3]);
                cmin_cu = std::min(v[1], std::min(v[2], v[3]));
                rd_cu = med3(rv[1], rv[2], rv[3]);
            }
            printf("  WALK over %d positions of %s (a new token and new experts at every step; median of 3 passes [minimum]):\n", npos, gen_path.c_str());
            printf("    draft part of a cycle C_draft(d) = draft(d) + truncate: d=1 %.3f [%.3f] ms, d=2 %.3f [%.3f] ms, d=3 %.3f [%.3f] ms"
                   "   (record reads subtracted: %.3f / %.3f / %.3f ms)\n", c_d[1] * 1e3, cmin_d[1] * 1e3, c_d[2] * 1e3, cmin_d[2] * 1e3, c_d[3] * 1e3,
                   cmin_d[3] * 1e3, rd_d[1] * 1e3, rd_d[2] * 1e3, rd_d[3] * 1e3);
            printf("    phases of C_draft(3) per cycle:");
            for (int ph = 0; ph < MP_COUNT; ph++) printf(" %s %.3f", mtp_phase_name(ph), sd[3].sec[ph] * 1e3 / npos);
            printf("\n    catch-up / prefill step (no logits, no sync per step): %.3f [%.3f] ms per step (record reads subtracted: %.3f ms)\n", c_cu * 1e3,
                   cmin_cu * 1e3, rd_cu * 1e3);
        }
        if (slab) gpu::slab_free(slab);
    }
    release_out(out);
    return 0;
}

// ------------------------------------------------------------------------------------------------ --gen
// File: "MTPG" | i32 dim | i32 n_prompt | i32 n_fed | i32 n_ids | i32 ids[n_ids] | f32 h[n_fed][dim]
static int cmd_gen(int argc, char** argv) {
    if (argc < 8) die("usage: t_mtp --gen <ckpt> <name> <effort> <n_new> <out.bin> <prompt text>");
    const std::string name = argv[3], effort = argv[4], outp = argv[6];
    std::string text = argv[7];
    if (!text.empty() && text[0] == '@') {          // @file: UTF-8 prompt text (argv is in the ANSI code page)
        FILE* pf = fopen(text.c_str() + 1, "rb");
        if (!pf) die("cannot read %s", text.c_str() + 1);
        text.clear();
        char b[4096];
        size_t n;
        while ((n = fread(b, 1, sizeof b, pf)) > 0) text.append(b, n);
        fclose(pf);
        if (text.size() >= 3 && (u8)text[0] == 0xEF && (u8)text[1] == 0xBB && (u8)text[2] == 0xBF) text.erase(0, 3);
        while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) text.pop_back();
    }
    const int n_new = atoi(argv[5]);
    gpu::init();
    Checkpoint ck = open_ckpt(argv[2]);
    const ModelConfig& c = ck.cfg;
    Tekken tok = Tekken::load(ck.dir() + "/tekken.json");
    std::vector<ChatMessage> msgs;
    msgs.push_back({"user", text, "", {}});
    std::vector<int> prompt = build_prompt(tok, msgs, effort);
    EngineOptions eo;               // defaults (fp32 caches, max_ctx 4096) + trace (final hidden of every position) + slab
    eo.trace = true;
    eo.vram_slots = -1;
    eo.vram_reserve = (size_t)1280 << 20;      // machine safety: leave >= 1 GB of VRAM to the desktop
    eo.verbose = false;
    Timer tl;
    const size_t fr0 = gpu::mem_free();
    Engine eng(ck, eo);
    // VRAM taken after the slab was sized (CUDA modules, other processes): give slab chunks back before the tier
    // manager numbers the slots
    const int gave = eng.ensure_free(eo.vram_reserve + ((size_t)256 << 20));
    CpuExperts cpu(c, 0);
    TierOptions to;
    to.ram_bytes = (size_t)900 << 20;
    to.vram_slots = eng.slab_slots();
    to.usage_path = root() + "\\build\\mtp_usage.bin";
    to.lock_memory = false;
    to.verbose = false;
    Tiers tiers(ck, eng.slab(), cpu, to);
    tiers.load_initial();
    fprintf(stderr, "gen: VRAM free %.0f MB before the engine, %.0f MB after the load (%d slab slots given back)\n", fr0 / 1048576.0,
            gpu::mem_free() / 1048576.0, gave);
    if (gpu::mem_free() < ((size_t)1 << 30))
        die("gen: only %.0f MB of VRAM free after the engine load (1024 required): stopping", gpu::mem_free() / 1048576.0);
    TierProvider tp(tiers);
    eng.set_provider(&tp);
    fprintf(stderr, "gen %s: engine + tiers ready in %.1f s (%d experts in VRAM)\n", name.c_str(), tl.sec(), eng.slab_slots());
    std::vector<int> all = prompt;
    std::vector<f32> H;
    Timer tg;
    const f32* lg = nullptr;
    int fed = 0;
    for (size_t i = 0; i < all.size(); i++) {
        lg = eng.step(all[i], true);
        const std::vector<f32>& h = eng.trace().f.at("h");
        H.insert(H.end(), h.begin(), h.end());
        fed++;
    }
    int gen = 0;
    while (gen < n_new) {
        int best = 0;
        for (int v = 1; v < c.vocab; v++) if (lg[v] > lg[best]) best = v;
        all.push_back(best);
        gen++;
        if (best == tok.eos || gen == n_new) break;
        lg = eng.step(best, true);
        const std::vector<f32>& h = eng.trace().f.at("h");
        H.insert(H.end(), h.begin(), h.end());
        fed++;
    }
    tiers.save_usage();
    FILE* f = fopen(outp.c_str(), "wb");
    if (!f) die("cannot write %s", outp.c_str());
    int hdr[4] = {c.dim, (int)prompt.size(), fed, (int)all.size()};
    fwrite("MTPG", 1, 4, f);
    fwrite(hdr, 4, 4, f);
    fwrite(all.data(), 4, all.size(), f);
    fwrite(H.data(), 4, H.size(), f);
    fclose(f);
    std::vector<int> g(all.begin() + (long)prompt.size(), all.end());
    printf("gen %s: %zu prompt tokens, %d generated (%s) in %.1f s; wrote %s\n", name.c_str(), prompt.size(), gen,
           all.back() == tok.eos ? "EOS" : "limit", tg.sec(), outp.c_str());
    printf("text: %s\n", tok.decode(g, true).c_str());
    return 0;
}

// ------------------------------------------------------------------------------------------------ --accept
static int cmd_accept(int argc, char** argv) {
    if (argc < 4) die("usage: t_mtp --accept <ckpt> [--kv fp8] [--K 3] [--dump] <gen.bin>...");
    MtpOptions mo;
    int K = 3;
    bool dump = false;                  // write the drafts of every position to <gen.bin>.drafts ("MTPD" | n | K | n * (P, d[K]))
    std::vector<std::string> files;
    for (int i = 3; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--kv" && i + 1 < argc) { mo.kv_fp8 = mo.iq_fp8 = std::string(argv[++i]) == "fp8"; }
        else if (a == "--K" && i + 1 < argc) K = atoi(argv[++i]);
        else if (a == "--dump") dump = true;
        else files.push_back(a);
    }
    if (K < 1 || K > 16) die("--K %d", K);
    gpu::init();
    Checkpoint ck = open_ckpt(argv[2]);
    const ModelConfig& c = ck.cfg;
    require_vram(est_vram(c, c.n_experts), "--accept");
    gpu::Mat out = upload_out(ck);
    CpuExperts cpu(c, 4);
    gpu::ExpertSlab* slab = gpu::slab_create(c, c.n_experts);       // all 512 head experts on the GPU (speed only)
    printf("acceptance of greedy MTP drafts, K = %d, head cache %s\n", K, mo.kv_fp8 ? "FP8" : "fp32");
    std::vector<long> dist_all((size_t)K + 1, 0);
    std::vector<long> ok_all((size_t)K, 0), cond_n_all((size_t)K, 0), cond_ok_all((size_t)K, 0);
    long pos_all = 0, loop_rounds_all = 0, loop_tokens_all = 0;
    // confidence gate on draft 1: softmax probability of the argmax
    const double thr[] = {0.0, 0.3, 0.5, 0.7, 0.9};
    const int NT = 5;
    std::vector<long> gate_n(NT, 0), gate_ok(NT, 0);
    // loop mode per draft depth d = 1..K (a real speculative loop that drafts d tokens per cycle: the next cycle starts
    // min(a, d) + 1 positions later): rounds, tokens, and per rank reached / accepted AT THE CYCLE STARTS
    std::vector<long> lr_all((size_t)K + 1, 0), lt_all((size_t)K + 1, 0);
    std::vector<std::vector<long>> lreach_all((size_t)K + 1, std::vector<long>((size_t)K, 0)), lacc_all = lreach_all;
    long pair_bad_all = 0, pair_n_all = 0;
    std::vector<double> samp_p_all((size_t)K, 0.0);
    std::vector<long> samp_n_all((size_t)K, 0);
    auto print_samp = [&](const char* title, const std::vector<double>& p, const std::vector<long>& n) {
        printf("%s T = 1, min_p = 0.005, ESTIMATE on the greedy trajectory (expected accepted / reached):", title);
        double Ak = 1, G = 1;
        for (int k = 0; k < K; k++) {
            const double ak = n[(size_t)k] ? p[(size_t)k] / (double)n[(size_t)k] : 0.0;
            Ak *= ak;
            G += Ak;
            printf(" rank %d: %.1f/%ld a=%.3f A=%.3f G%d=%.3f;", k + 1, p[(size_t)k], n[(size_t)k], ak, Ak, k + 1, G);
        }
        printf("\n");
    };
    for (const std::string& fp : files) {
        GenFile g = read_gen(fp);
        if (g.dim != c.dim) die("%s: dim %d", fp.c_str(), g.dim);
        const int P0 = g.n_prompt - 1;
        // The file's own pairing, checked independently of the head: the trunk's h[P] must predict ids[P+1] greedily
        // at every generated position (so (ids[P+1], h[P]) really is the true pair of slot P and ids[P+2..] the targets).
        long pair_bad = 0;
        {
            dptr hx = gpu::alloc((size_t)c.dim * 4), lx = gpu::alloc((size_t)c.vocab * 4), am = gpu::alloc(8);
            for (int P = P0; P < g.n_fed; P++) {
                gpu::upload(hx, g.h.data() + (size_t)P * c.dim, (size_t)c.dim * 4);
                gpu::mv(out, hx, lx, 1);
                mtp_argmax(lx, c.vocab, am);
                int r[2];
                gpu::download(r, am, 8);
                if (r[0] != g.ids[(size_t)P + 1]) pair_bad++;
            }
            gpu::release(hx); gpu::release(lx); gpu::release(am);
        }
        pair_bad_all += pair_bad;
        pair_n_all += g.n_fed - P0;
        TestProvider prov(ck, cpu, 2, slab, 16);
        mo.max_ctx = g.n_fed + K + 8;
        MtpHead head(ck, out, &prov, slab, mo);
        Timer t;
        // prefill over the prompt's true pairs: slots 0..n_prompt-2
        for (int p = 0; p < P0; p++) head.step(g.ids[(size_t)p + 1], g.h.data() + (size_t)p * c.dim, p, false);
        std::vector<int> A;                                      // accepted count per drafting position P (full K window)
        std::vector<int> d((size_t)K);
        std::vector<int> dumped;                                 // (P, d[K]) per position
        std::vector<f32> lg((size_t)K * (size_t)c.vocab);
        std::vector<long> dist((size_t)K + 1, 0), ok((size_t)K, 0), cn((size_t)K, 0), cok((size_t)K, 0);
        for (int P = P0; P < g.n_fed; P++) {
            head.draft(g.ids[(size_t)P + 1], g.h.data() + (size_t)P * c.dim, P, K, d.data(), lg.data());
            head.truncate(P + 1);                               // keep the true slot P, drop the speculative ones
            // targets t_{P+2} .. t_{P+K+1} must all exist: the last index read below is P + K + 1
            if (P + K + 1 >= (int)g.ids.size()) continue;
            dumped.push_back(P);
            dumped.insert(dumped.end(), d.begin(), d.end());
            int a = 0;
            bool run = true;
            for (int k = 0; k < K; k++) {
                const bool hit = d[(size_t)k] == g.ids[(size_t)P + 2 + k];
                ok[(size_t)k] += hit;
                if (run) { cn[(size_t)k]++; cok[(size_t)k] += hit; }
                if (run && hit) a++;
                else run = false;
            }
            dist[(size_t)a]++;
            A.push_back(a);
            // probability of draft 1
            const f32* l0 = lg.data();
            double mx = -INFINITY, sum = 0;
            for (int v = 0; v < c.vocab; v++) mx = std::max(mx, (double)l0[v]);
            for (int v = 0; v < c.vocab; v++) sum += std::exp((double)l0[v] - mx);
            const double p1 = 1.0 / sum;
            for (int i = 0; i < NT; i++)
                if (p1 >= thr[i]) { gate_n[(size_t)i]++; gate_ok[(size_t)i] += a >= 1; }
        }
        // ESTIMATE for the recommended sampler (spec 06 §5.2, §7.1: T = 1, min_p = 0.005, greedy drafts): a draft x is
        // accepted with probability p[x], p = softmax of the trunk's min-p-filtered logits of the verifying row. On the
        // greedy trajectory of the file the verifying row of draft k (1-based) of slot P is position P + k (its logits
        // = output.weight @ h[P+k]), which is only available when drafts 1..k-1 equal the greedy tokens: rank k is
        // counted there. Not a simulation of sampled generation (the contexts are the greedy ones).
        std::vector<double> sp((size_t)K, 0.0);
        std::vector<long> sn((size_t)K, 0);
        {
            dptr hx = gpu::alloc((size_t)c.dim * 4), lx = gpu::alloc((size_t)c.vocab * 4);
            std::vector<f32> l((size_t)c.vocab);
            const double ln_minp = std::log(0.005);
            const int nA = (int)A.size();
            for (int q = P0 + 1; q < g.n_fed; q++) {
                bool need = false;
                for (int k = 0; k < K; k++) {
                    const int i = q - 1 - k - P0;
                    need = need || (i >= 0 && i < nA && A[(size_t)i] >= k);
                }
                if (!need) continue;
                gpu::upload(hx, g.h.data() + (size_t)q * c.dim, (size_t)c.dim * 4);
                gpu::mv(out, hx, lx, 1);
                gpu::download(l.data(), lx, (size_t)c.vocab * 4);
                double mx = -INFINITY, Z = 0;
                for (int v = 0; v < c.vocab; v++) mx = std::max(mx, (double)l[(size_t)v]);
                const double thr = mx + ln_minp;
                for (int v = 0; v < c.vocab; v++) if ((double)l[(size_t)v] >= thr) Z += std::exp((double)l[(size_t)v] - mx);
                for (int k = 0; k < K; k++) {
                    const int i = q - 1 - k - P0;
                    if (i < 0 || i >= nA || A[(size_t)i] < k) continue;
                    const int dk = dumped[(size_t)i * ((size_t)K + 1) + 1 + (size_t)k];
                    const double lv = (double)l[(size_t)dk];
                    sp[(size_t)k] += lv >= thr ? std::exp(lv - mx) / Z : 0.0;
                    sn[(size_t)k]++;
                }
            }
            gpu::release(hx); gpu::release(lx);
        }
        for (int k = 0; k < K; k++) { samp_p_all[(size_t)k] += sp[(size_t)k]; samp_n_all[(size_t)k] += sn[(size_t)k]; }
        // speculative loop simulation: draft at P, accept a, next round at P + a + 1
        long rounds = 0, toks = 0;
        std::vector<long> ldist((size_t)K + 1, 0);
        for (size_t i = 0; i < A.size();) { rounds++; toks += A[i] + 1; ldist[(size_t)A[i]]++; i += (size_t)A[i] + 1; }
        if (dump) {
            const std::string dp = fp + ".drafts";
            FILE* df = fopen(dp.c_str(), "wb");
            if (!df) die("cannot write %s", dp.c_str());
            int hdr[2] = {(int)A.size(), K};
            fwrite("MTPD", 1, 4, df);
            fwrite(hdr, 4, 2, df);
            fwrite(dumped.data(), 4, dumped.size(), df);
            fclose(df);
        }
        printf("%s:\n  pairing of the file: argmax(output.weight @ h[P]) == ids[P+1] at %ld of %d generated positions%s\n", fp.c_str(),
               (long)(g.n_fed - P0) - pair_bad, g.n_fed - P0, pair_bad ? "  ** MISMATCH **" : "");
        // The acceptance form AS THE LOOP WOULD SEE IT, for each draft depth d: a cycle drafts d tokens at its start position,
        // accepts a' = min(a, d) and the next cycle starts a' + 1 positions later. Cycle starts are NOT a uniform sample
        // of the positions (they follow a rejection or a full acceptance), so these rates differ from the all-positions
        // rates printed below; G_d = tokens per cycle is the quantity of the decision rule G_d / C_d.
        for (int dd = 1; dd <= K; dd++) {
            long rounds_d = 0, toks_d = 0;
            std::vector<long> reach((size_t)dd, 0), acc((size_t)dd, 0);
            for (size_t i = 0; i < A.size();) {
                const int a = std::min(A[i], dd);
                rounds_d++;
                toks_d += a + 1;
                for (int k = 0; k < dd; k++) {
                    if (A[i] < k) break;                       // rank k+1 is reached when the k earlier drafts were accepted
                    reach[(size_t)k]++;
                    if (A[i] >= k + 1) acc[(size_t)k]++;
                }
                i += (size_t)a + 1;
            }
            printf("  Q6 form, loop with d = %d (%ld cycles):", dd, rounds_d);
            double Ak = 1, G = 1;
            for (int k = 0; k < dd; k++) {
                const double ak = reach[(size_t)k] ? (double)acc[(size_t)k] / reach[(size_t)k] : 0.0;
                Ak *= ak;
                G += Ak;
                printf(" rank %d: %ld/%ld a=%.3f A=%.3f;", k + 1, acc[(size_t)k], reach[(size_t)k], ak, Ak);
                lreach_all[(size_t)dd][(size_t)k] += reach[(size_t)k];
                lacc_all[(size_t)dd][(size_t)k] += acc[(size_t)k];
            }
            printf(" G%d=%.3f (tokens per cycle %.3f)\n", dd, G, rounds_d ? (double)toks_d / rounds_d : 0.0);
            lr_all[(size_t)dd] += rounds_d;
            lt_all[(size_t)dd] += toks_d;
        }
        print_samp(" ", sp, sn);
        // The same form over ALL drafting positions (overlapping windows; an upper view, not what a loop obtains)
        {
            printf("  Q6 form (all drafting positions):");
            double Ak = 1, G = 1;
            for (int k = 0; k < K; k++) {
                const double ak = cn[(size_t)k] ? (double)cok[(size_t)k] / cn[(size_t)k] : 0.0;
                Ak *= ak;
                G += Ak;
                printf(" rank %d: %ld/%ld a=%.3f A=%.3f G%d=%.3f;", k + 1, cok[(size_t)k], cn[(size_t)k], ak, Ak, k + 1, G);
            }
            printf("\n  speculative-loop rounds, a = 0..%d:", K);
            for (int a = 0; a <= K; a++) printf(" %ld (%.1f%%)", ldist[(size_t)a], rounds ? 100.0 * ldist[(size_t)a] / rounds : 0.0);
            printf("\n");
        }
        const long n = (long)A.size();
        double mean = 0;
        for (int a : A) mean += a;
        mean = n ? mean / n : 0;
        printf("%s: %d prompt + %d generated tokens, %ld drafting positions (%.1f s)\n", fp.c_str(), g.n_prompt, (int)g.ids.size() - g.n_prompt, n, t.sec());
        printf("  accepted a = 0/1/2/3...: ");
        for (int a = 0; a <= K; a++) printf("%ld (%.1f%%) ", dist[(size_t)a], n ? 100.0 * dist[(size_t)a] / n : 0.0);
        printf(" mean %.3f\n", mean);
        printf("  draft k correct (unconditional):");
        for (int k = 0; k < K; k++) printf(" d%d %.1f%%", k + 1, n ? 100.0 * ok[(size_t)k] / n : 0.0);
        printf("   conditional on d1..d(k-1) accepted:");
        for (int k = 0; k < K; k++) printf(" d%d %.1f%% (%ld)", k + 1, cn[(size_t)k] ? 100.0 * cok[(size_t)k] / cn[(size_t)k] : 0.0, cn[(size_t)k]);
        printf("\n  speculative loop (draft every a+1 positions): %ld rounds, %ld tokens, %.3f tokens per round, mean a %.3f\n", rounds, toks,
               rounds ? (double)toks / rounds : 0.0, rounds ? (double)toks / rounds - 1.0 : 0.0);
        for (int a = 0; a <= K; a++) dist_all[(size_t)a] += dist[(size_t)a];
        for (int k = 0; k < K; k++) { ok_all[(size_t)k] += ok[(size_t)k]; cond_n_all[(size_t)k] += cn[(size_t)k]; cond_ok_all[(size_t)k] += cok[(size_t)k]; }
        pos_all += n;
        loop_rounds_all += rounds;
        loop_tokens_all += toks;
        fflush(stdout);
    }
    double mean = 0;
    for (int a = 0; a <= K; a++) mean += (double)a * dist_all[(size_t)a];
    mean = pos_all ? mean / pos_all : 0;
    printf("ALL %ld positions: a = 0..%d: ", pos_all, K);
    for (int a = 0; a <= K; a++) printf("%.1f%% ", pos_all ? 100.0 * dist_all[(size_t)a] / pos_all : 0.0);
    printf(" mean %.3f; draft k correct:", mean);
    for (int k = 0; k < K; k++) printf(" %.1f%%", pos_all ? 100.0 * ok_all[(size_t)k] / pos_all : 0.0);
    printf("; conditional:");
    for (int k = 0; k < K; k++) printf(" %.1f%%", cond_n_all[(size_t)k] ? 100.0 * cond_ok_all[(size_t)k] / cond_n_all[(size_t)k] : 0.0);
    printf("\nALL loop: %ld rounds, %.3f tokens per round\n", loop_rounds_all, loop_rounds_all ? (double)loop_tokens_all / loop_rounds_all : 0.0);
    {
        printf("ALL Q6 form:");
        double Ak = 1, G = 1;
        for (int k = 0; k < K; k++) {
            const double ak = cond_n_all[(size_t)k] ? (double)cond_ok_all[(size_t)k] / cond_n_all[(size_t)k] : 0.0;
            Ak *= ak;
            G += Ak;
            printf(" rank %d: %ld/%ld a=%.3f A=%.3f G%d=%.3f;", k + 1, cond_ok_all[(size_t)k], cond_n_all[(size_t)k], ak, Ak, k + 1, G);
        }
        printf("\n");
    }
    for (int dd = 1; dd <= K; dd++) {
        printf("ALL Q6 form, loop with d = %d (%ld cycles):", dd, lr_all[(size_t)dd]);
        double Ak = 1, G = 1;
        for (int k = 0; k < dd; k++) {
            const long re = lreach_all[(size_t)dd][(size_t)k], ac = lacc_all[(size_t)dd][(size_t)k];
            const double ak = re ? (double)ac / re : 0.0;
            Ak *= ak;
            G += Ak;
            printf(" rank %d: %ld/%ld a=%.3f A=%.3f;", k + 1, ac, re, ak, Ak);
        }
        printf(" G%d=%.3f (tokens per cycle %.3f)\n", dd, G, lr_all[(size_t)dd] ? (double)lt_all[(size_t)dd] / lr_all[(size_t)dd] : 0.0);
    }
    print_samp("ALL", samp_p_all, samp_n_all);
    printf("draft-1 confidence gate (p(d1) >= thr): ");
    for (int i = 0; i < NT; i++)
        printf("thr %.1f: %.1f%% of positions, d1 accepted %.1f%%; ", thr[i], pos_all ? 100.0 * gate_n[(size_t)i] / pos_all : 0.0,
               gate_n[(size_t)i] ? 100.0 * gate_ok[(size_t)i] / gate_n[(size_t)i] : 0.0);
    printf("\n");
    gpu::slab_free(slab);
    release_out(out);
    // the statistics are information; the only pass/fail here is the consistency of the generation files
    printf("pairing of the generation files: %ld mismatches in %ld generated positions\n", pair_bad_all, pair_n_all);
    printf(pair_bad_all ? "ACCEPT: FAIL\n" : "ACCEPT: PASS\n");
    return pair_bad_all ? 1 : 0;
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc >= 2 && std::string(argv[1]) == "--check") return cmd_check(argc, argv);
    if (argc >= 2 && std::string(argv[1]) == "--bench") return cmd_bench(argc, argv);
    if (argc >= 2 && std::string(argv[1]) == "--gen") return cmd_gen(argc, argv);
    if (argc >= 2 && std::string(argv[1]) == "--accept") return cmd_accept(argc, argv);
    if (argc >= 2) die("unknown mode %s", argv[1]);
    return selftest();
}
