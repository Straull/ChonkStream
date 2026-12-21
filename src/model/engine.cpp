// engine.cpp — trunk orchestration (see engine.h). The schedule of step() is DESIGN.md §2 / spec 02 §7.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>

#include "engine.h"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <memory>

#include "../gpu/attn.h"
#include "../gpu/gdp.h"
#include "../gpu/linear.h"
#include "../gpu/small.h"
#include "../prefill/prefill.h"

namespace nc {

using gpu::dptr;
using gpu::Mat;

// ------------------------------------------------------------------------------------------------ driver queue flush
// Under WDDM the CUDA driver batches kernel launches in user mode: the tail of a queued batch is only submitted to the
// GPU at the next blocking call (measured with tools/flushprobe.cpp: of 40 queued mat-vecs about a quarter had not
// started after a 60 ms host sleep). The schedule needs the mixer and the shared expert to RUN while the host
// evaluates the CPU experts, so the queue is flushed explicitly with the non-blocking cuStreamQuery(0) (about 6 us).
// cuda.h has no such call; it is fetched here from the already loaded nvcuda.dll.
static void gpu_flush() {
    typedef int(__stdcall * StreamQuery)(void*);
    static StreamQuery q = (StreamQuery)(void*)GetProcAddress(GetModuleHandleA("nvcuda.dll"), "cuStreamQuery");
    if (q) q(nullptr);
}

// ------------------------------------------------------------------------------------------------ schedule D: sync A
// Waits until the to_host kernel of a MoE block has written `seq` into the host-mapped flag. Normal case: a busy wait
// of 0.1-0.3 ms on that word, no driver call. A wait that lasts is NOT an error by itself — another
// process holds the GPU, the machine was suspended, a debugger stopped the process — and a GPU fault must not look
// like a slow kernel. A plain gpu::spin_u32(flag, seq, 120 s) would die after two minutes in the first case and spin a
// core for two minutes before an uninformative message in the second, where the old schedule's blocking download
// simply waited or reported the CUDA error at once. So:
//   * after kWaitQuery seconds the driver is queried once per millisecond (gpu::stream_done: non-blocking, dies with
//     the CUDA error text if the context is lost);
//   * after kWaitBlock seconds the engine blocks in gpu::sync() like the old schedule did (errors reported by it);
//   * only a flag that is still missing once EVERYTHING queued has completed is a defect (die).
static const double kWaitQuery = 0.02, kWaitBlock = 2.0;
static void wait_flag(const volatile u32* flag, u32 seq) {
    Timer t;
    double next_query = kWaitQuery;
    for (u64 n = 1;; n++) {
        if (*flag == seq) { std::atomic_thread_fence(std::memory_order_acquire); return; }
        if ((n & 1023) == 0) {
            const double s = t.sec();
            if (s > kWaitBlock) {
                gpu::sync();
                std::atomic_thread_fence(std::memory_order_acquire);
                if (*flag != seq)
                    die("engine: schedule D: the router readback never arrived (flag %u, expected %u) although the GPU queue is empty", *flag, seq);
                return;
            }
            if (s > next_query) { (void)gpu::stream_done(nullptr); next_query = s + 0.001; }
        }
        _mm_pause();
    }
}

// ------------------------------------------------------------------------------------------------ routing
void route_topk(const f32* logits, const f32* bias, int n, int k, f32 routed_scale, bool score_space, int* ids, f32* w, f32* keys_out) {
    if (k < 1 || k > n) die("route_topk: k = %d outside 1..%d", k, n);
    thread_local std::vector<f32> sig, key;
    thread_local std::vector<int> top_id;
    thread_local std::vector<f32> top_val;
    if (score_space) sig.resize((size_t)n);
    if (keys_out) key.resize((size_t)n);
    top_id.resize((size_t)k);
    top_val.resize((size_t)k);
    int cnt = 0;
    for (int e = 0; e < n; e++) {
        f32 v;
        if (score_space) {
            const f32 s = sigmoidf(logits[e]);
            sig[(size_t)e] = s;
            v = s + (bias ? bias[e] : 0.0f);
        } else {
            v = logits[e] + (bias ? bias[e] : 0.0f);
        }
        if (v != v) v = INFINITY;
        if (keys_out) key[(size_t)e] = v;
        if (cnt == k && !(v > top_val[(size_t)(k - 1)])) continue;      // strict '>': lower index wins ties
        int pos = cnt < k ? cnt++ : k - 1;
        while (pos > 0 && v > top_val[(size_t)(pos - 1)]) {
            top_val[(size_t)pos] = top_val[(size_t)(pos - 1)];
            top_id[(size_t)pos] = top_id[(size_t)(pos - 1)];
            pos--;
        }
        top_val[(size_t)pos] = v;
        top_id[(size_t)pos] = e;
    }
    if (keys_out) memcpy(keys_out, key.data(), (size_t)n * sizeof(f32));
    f32 sum = 0.0f;
    for (int i = 0; i < k; i++) {
        const int id = top_id[(size_t)i];
        ids[i] = id;
        w[i] = score_space ? sig[(size_t)id] : sigmoidf(logits[id]);
        sum = sum + w[i];
    }
    for (int i = 0; i < k; i++) w[i] = (w[i] / sum) * routed_scale;
}

// ------------------------------------------------------------------------------------------------ routing lookahead
// The router of a MoE block reads only the block-INPUT streams: xs = RMSNorm(sum_s r_sc[s] S[s]) * g_sc, logits =
// gate . xs. The streams change slowly from block to block, so the routing of a LATER MoE block t can be predicted at
// block b < t by applying t's shortcut constants and t's gate to the streams that enter block b. Per MoE block the
// engine queues, right behind the real gate_down mat-vec: ONE read-only residual pass (one read per depth) and the
// gate part of t's gate_down mat-vec (the first n_experts rows: a view, no copy), writing the predicted logits behind
// the real logits + latent, so that sync point A downloads everything in one call. On the host the predicted keys
// are formed exactly like the real ones (sigmoid + router bias of block t) and the top-P ids go to
// ExpertProvider::prefetch after the real begin() of block b (real misses first) and after the GPU work of the block
// has been queued (the GPU is the critical path of a block without misses). When block t later routes, the true
// top_k is ranked in the stored prediction (EngineStats::la). Nothing here feeds back into the model.

// ids[0..p) = the p largest keys, descending, the lower index first among equal keys (keys contain no NaN)
static void top_p_ids(const f32* key, int n, int p, int* ids, std::vector<f32>& tmp) {
    tmp.assign(key, key + n);
    std::nth_element(tmp.begin(), tmp.begin() + (p - 1), tmp.end(), [](f32 a, f32 b) { return a > b; });
    const f32 thr = tmp[(size_t)p - 1];
    int cnt = 0;
    for (int e = 0; e < n; e++) if (key[e] > thr) ids[cnt++] = e;                     // at most p - 1
    for (int e = 0; e < n && cnt < p; e++) if (key[e] == thr) ids[cnt++] = e;
    std::sort(ids, ids + cnt, [key](int a, int b) { return key[a] > key[b] || (key[a] == key[b] && a < b); });
}

// ------------------------------------------------------------------------------------------------ statistics
const char* phase_name(int ph) {
    static const char* const names[PH_COUNT] = {"embedding read + upload", "GPU queueing (host)", "wait at sync A (router readback)",
                                                "routing + provider.begin", "lookahead (host) + provider.prefetch", "provider.finish (CPU experts)",
                                                "sync B (z_cpu upload; 0 in schedule D)", "logits download", "provider.end_token"};
    return ph >= 0 && ph < PH_COUNT ? names[ph] : "?";
}

void print_lookahead(FILE* f, const EngineStats& s) {
    for (int d = 0; d < 2; d++) {
        if (s.la_p[d] <= 0 || s.la[d].empty()) continue;
        LookStats all, by_dist[5];
        for (size_t b = 0; b < s.la[d].size(); b++) {
            all.add(s.la[d][b]);
            by_dist[std::min(4, std::max(0, s.la_dist[d][b]))].add(s.la[d][b]);
        }
        if (!all.n) continue;
        auto pc = [](u64 h, u64 n) { return n ? 100.0 * (double)h / (double)n : 0.0; };
        fprintf(f, "  lookahead, %d MoE block%s ahead, P = %d: %.1f%% of the routed experts were in the predicted top-P (%llu routed ids);", d + 1,
                d ? "s" : "", s.la_p[d], pc(all.hit_p, all.n), (unsigned long long)all.n);
        for (int i = 0; i < LA_NT; i++) fprintf(f, " top-%d %.1f%%", LA_T[i], pc(all.hit[i], all.n));
        fprintf(f, "\n");
        for (int k = 1; k < 5; k++)
            if (by_dist[k].n) {
                fprintf(f, "    predicted %d block%s earlier%s: top-P %.1f%%;", k, k == 1 ? "" : "s", k == 4 ? " or more" : "", pc(by_dist[k].hit_p, by_dist[k].n));
                for (int i = 0; i < LA_NT; i++) fprintf(f, " top-%d %.1f%%", LA_T[i], pc(by_dist[k].hit[i], by_dist[k].n));
                fprintf(f, "  (%llu ids)\n", (unsigned long long)by_dist[k].n);
            }
        fprintf(f, "    per target block, top-P recall %%:");
        for (size_t b = 0; b < s.la[d].size(); b++)
            if (s.la[d][b].n) fprintf(f, " b%zu%s %.0f", b, s.la_dist[d][b] > d + 1 ? "*" : "", pc(s.la[d][b].hit_p, s.la[d][b].n));
        fprintf(f, "   (* = a block without MoE in between)\n");
    }
    if (s.la_p[0] > 0)
        fprintf(f, "  lookahead: running in %llu of %llu tokens (paused by the provider in the others); %.1f predicted expert ids per running token "
                "handed to provider.prefetch\n", (unsigned long long)s.la_tokens, (unsigned long long)s.tokens,
                s.la_tokens ? (double)s.la_ids / (double)s.la_tokens : 0.0);
}

void print_breakdown(FILE* f, const EngineStats& s, const char* title) {
    double n = s.tokens ? (double)s.tokens : 1.0;
    fprintf(f, "%s: %llu tokens (%llu with logits), per token:\n", title, (unsigned long long)s.tokens, (unsigned long long)s.logit_steps);
    for (int p = 0; p < PH_COUNT; p++) fprintf(f, "  %-42s %9.3f ms\n", phase_name(p), s.sec[p] * 1e3 / n);
    double tot = s.total();
    fprintf(f, "  %-42s %9.3f ms  (%.2f tokens/s)\n", "total", tot * 1e3 / n, tot > 0 ? n / tot : 0.0);
    double ex = tot - s.sec[PH_FINISH];
    fprintf(f, "  %-42s %9.3f ms  (%.2f tokens/s)\n", "total without provider.finish", ex * 1e3 / n, ex > 0 ? n / ex : 0.0);
    fprintf(f, "  expert pairs per token: %.1f GPU, %.1f CPU; MoE blocks per token: %.1f, of which %.1f with CPU work (sync B)\n",
            (double)s.gpu_pairs / n, (double)s.cpu_pairs / n, (double)s.moe_blocks / n, (double)s.cpu_blocks / n);
    fprintf(f, "  schedule %s, fused small kernels %s, wqkvg|wdb %s, routed sum %s: %.1f kernel launches per token\n", s.sched == 1 ? "D" : "old",
            s.fuse ? "on" : "off", s.fuse_db ? "one mat-vec" : "two mat-vecs",
            s.ranked_blocks == 0 ? "z_gpu + z_cpu" : s.ranked_blocks == s.moe_blocks ? "in rank order (canonical experts)" : "MIXED", (double)s.launches / n);
    if (s.cand_steps)
        fprintf(f, "  GPU sampling candidates: %llu steps, %.1f candidates per step when they fit, %llu needed the whole row\n", (unsigned long long)s.cand_steps,
                (double)s.cand_total / (double)std::max<u64>(1, s.cand_fit), (unsigned long long)s.cand_full);
    if (s.attn_calls)
        fprintf(f, "  attention blocks (time_attn, synchronised): %.3f ms per token in %.1f attention mixers (projections + core + wo), of which "
                "attn_step %.3f ms\n", s.attn_mixer_sec * 1e3 / n, (double)s.attn_calls / n, s.attn_core_sec * 1e3 / n);
    print_lookahead(f, s);
}

// ------------------------------------------------------------------------------------------------ device model
struct Engine::Blk {
    BlockSpec spec;
    ConnConst c_mix{}, c_ffn{};
    f32 r_sc[3] = {0, 0, 0};
    dptr g_mix = 0, g_ffn = 0, g_sc = 0;
    // GDP
    Mat wqkvg{}, wdb{}, wo{};
    bool db_fused = false;             // wqkvg holds wdb's rows behind its own; wdb is not uploaded
    gpu::GdpCore* gdp = nullptr;
    // attention (wo shared with GDP)
    Mat wqkv{}, idx_wq{}, idx_wkw{};
    gpu::AttCore* att = nullptr;
    // dense FFN
    Mat w1{}, w2{};
    // MoE
    Mat gate_down{}, up{}, sw1{}, sw2{};
    dptr lnorm = 0;
    std::vector<f32> rbias;
    // routing lookahead: the gate rows of gate_down (a view, not owned) and the MoE blocks predicted from this one
    Mat gate{};
    int la_tgt[2] = {-1, -1};          // block index of the next / second next MoE block, -1 = none (dense: [1] >= 0 implies [0] >= 0)
};

struct Engine::Impl {
    std::vector<Blk> blk;
    f32 r_out[3] = {0, 0, 0};
    dptr g_out = 0;
    Mat out{};
    gpu::SplitHead* out_split = nullptr;
    // device scratch (B = 1)
    dptr emb = 0, S = 0, x = 0, xs = 0, f = 0, u = 0, u2 = 0, xn = 0, h = 0, logits = 0;
    dptr gd = 0, zg = 0, zc = 0, z = 0, zn = 0, routed = 0, ftmp = 0;
    dptr qkvg = 0, db = 0, y = 0, qkv = 0, ikw = 0, iq = 0, o = 0;
    // host
    std::vector<f32> h_emb, h_gd, h_zc, h_logits, h_w;
    std::vector<int> h_ids, g_slots;
    std::vector<f32> g_weights;
    std::chrono::steady_clock::time_point t_last;
    // routing lookahead
    dptr xla[2] = {0, 0};              // shortcut reads of the current streams with the target blocks' constants
    size_t la_off = 0;                 // offset (floats) of the predicted logits inside gd / h_gd
    std::vector<f32> la_key[2];        // [n_run][n_experts] predicted keys per target block, per depth
    std::vector<u64> la_stamp[2];      // [n_run] step in which la_key[d][block] was written
    u64 stamp = 0;
    std::vector<int> la_ids;
    std::vector<f32> la_tmp;
    int la_folded = -1;                // (fuse) block whose lookahead read was already done by the previous stream write
    bool fold = false;                 // this step folds the lookahead reads into the previous write (fuse && lookahead on)
    bool la_step = false;              // the lookahead runs in this step
    // schedule D: host-mapped buffers (alloc_mapped, not write-combined)
    f32* gd_h = nullptr; dptr gd_d = 0;            // router logits + latent (+ predicted logits), written by to_host
    u32* flag_h = nullptr; dptr flag_d = 0;        // completion flag of to_host
    u32 seq = 0;
    f32* zc_h = nullptr; dptr zc_d = 0;            // z_cpu, one row of `latent` floats per MoE ordinal
    f32* emb_h = nullptr; dptr emb_d = 0;          // the embedding row (read by streams_init(_read) from host memory)
    // rank-order sum: the GPU experts' rows (device), the CPU experts' rows (host-mapped, one [K][L] block per
    // MoE ordinal: rewritten one token later, after a later flag wait, like z_cpu), the old schedule's upload target
    dptr yg = 0, ycd = 0;
    f32* yc_h = nullptr; dptr yc_d = 0;
    std::vector<f32> h_yc;
    std::vector<int> g_ranks;
    bool has_moe = false;                          // a MoE block is among the blocks run (an in-step sync point exists)
    // segmented CUDA Graphs (Phase 2.1, EngineOptions::cuda_graph; Phase 3 Win C: B=1..4 + rollback)
    std::vector<int> moe_blocks;
    u8* dyn_h = nullptr; dptr dyn_d = 0;
    size_t dyn_seq_off = 0, dyn_delta_off = 0, dyn_ring_off = 0, dyn_moe_off = 0, dyn_moeb_off = 0;
    gpu::Stream cap_stream = nullptr;
    struct GraphSlot { gpu::GraphExec exec = nullptr; bool warmed = false; };
    std::vector<std::array<GraphSlot, 6>> seg_graphs;
    std::array<GraphSlot, 18> epi_graphs{};
    std::vector<std::array<GraphSlot, 3>> seg_graphs_b[3];
    std::array<GraphSlot, 9> epi_graphs_b[3]{};
    i32* dyn_pos0_h(size_t seg) const { return (i32*)(dyn_h + seg * sizeof(i32)); }
    dptr dyn_pos0_d(size_t seg) const { return dyn_d + (dptr)(seg * sizeof(i32)); }
    u32* dyn_seq_h(size_t i) const { return (u32*)(dyn_h + dyn_seq_off + i * sizeof(u32)); }
    dptr dyn_seq_d(size_t i) const { return dyn_d + (dptr)(dyn_seq_off + i * sizeof(u32)); }
    f32* dyn_delta_h() const { return (f32*)(dyn_h + dyn_delta_off); }
    dptr dyn_delta_d() const { return dyn_d + (dptr)dyn_delta_off; }
    i32* dyn_ring_h(size_t seg) const { return (i32*)(dyn_h + dyn_ring_off + seg * 2 * sizeof(i32)); }
    dptr dyn_ring_d(size_t seg) const { return dyn_d + (dptr)(dyn_ring_off + seg * 2 * sizeof(i32)); }
    gpu::DynMoe* dyn_moe_h(size_t i) const { return (gpu::DynMoe*)(dyn_h + dyn_moe_off + i * 256); }
    dptr dyn_moe_d(size_t i) const { return dyn_d + (dptr)(dyn_moe_off + i * 256); }
    gpu::DynMoeBatch* dyn_moeb_h(size_t i) const { return (gpu::DynMoeBatch*)(dyn_h + dyn_moeb_off + i * 640); }
    dptr dyn_moeb_d(size_t i) const { return dyn_d + (dptr)(dyn_moeb_off + i * 640); }
    void destroy_graphs() {
        for (auto& arr : seg_graphs)
            for (auto& gs : arr) {
                if (gs.exec) { gpu::graph_destroy(gs.exec); gs.exec = nullptr; }
                gs.warmed = false;
            }
        for (auto& gs : epi_graphs) {
            if (gs.exec) { gpu::graph_destroy(gs.exec); gs.exec = nullptr; }
            gs.warmed = false;
        }
        for (int bi = 0; bi < 3; bi++) {
            for (auto& arr : seg_graphs_b[bi])
                for (auto& gs : arr) {
                    if (gs.exec) { gpu::graph_destroy(gs.exec); gs.exec = nullptr; }
                    gs.warmed = false;
                }
            for (auto& gs : epi_graphs_b[bi]) {
                if (gs.exec) { gpu::graph_destroy(gs.exec); gs.exec = nullptr; }
                gs.warmed = false;
            }
        }
    }
    // GPU candidates for sampling (slot 0 aliased by cand_out / h_cand / cand_id / cand_val)
    dptr cand_scr = 0, cand_out = 0;
    dptr cand_out_b[4] = {};
    std::vector<u32> h_cand;
    std::vector<int> cand_id;
    std::vector<f32> cand_val;
    std::vector<u32> h_cand_b[4];
    std::vector<int> cand_id_b[4];
    std::vector<f32> cand_val_b[4];
    std::vector<f32> h_logits_b;
    std::vector<gpu::ExpertYGroup> yg_groups;
    std::vector<ExpertProvider::GpuBatchGroup> b_groups;
};

static dptr upload_f32(const std::vector<f32>& v, size_t expect, const char* what) {
    if (v.size() != expect) die("engine: %s has %zu values, expected %zu", what, v.size(), expect);
    return gpu::upload_new(v);
}

// ------------------------------------------------------------------------------------------------ VRAM hand-over
// The attention module calls this (process-wide hook) when a cache growth step does not fit in the free VRAM. Only one
// engine at a time owns the hook (the last one created with kv_grow).
static bool engine_alloc_hook(size_t bytes_needed, void* user) { return ((Engine*)user)->handover(bytes_needed); }

bool Engine::handover(size_t bytes_needed) { return handover(bytes_needed, opt_.handover_bytes); }

bool Engine::handover(size_t bytes_needed, size_t min_release) {
    // the ingestion pass reads slab slots by address (prefill.h ExpertSource::device_record): a hand-over inside it
    // would move records under it. Engine::ingest commits the caches before the pass, so this never fires.
    if (in_ingest_) die("engine: a VRAM hand-over was requested inside the ingestion pass (%.1f MB needed); the caches must be committed before it", bytes_needed / 1048576.0);
    const size_t fr = gpu::mem_free();
    if (!slab_ || gpu::slab_slots(slab_) == 0 || (prov_seen_ && !vacate_)) {
        kv_.refused++;
        if (opt_.verbose)
            fprintf(stderr, "engine: a cache growth step needs %.1f MB of free VRAM (%.1f MB free) and %s\n", bytes_needed / 1048576.0, fr / 1048576.0,
                    !slab_ || gpu::slab_slots(slab_) == 0 ? "the expert slab is empty" : "the provider cannot vacate slab slots (no set_vram_vacate)");
        return false;
    }
    Timer t;
    // free at least what is missing, and at least handover_bytes, in whole chunks from the tail of the slab
    size_t want = bytes_needed > fr ? bytes_needed - fr : 0;
    want = std::max(want, min_release);
    const int before = gpu::slab_slots(slab_);
    const int keep = gpu::slab_shrink_target(slab_, want);
    // 1. the provider stops using slots >= keep (moves their experts to RAM / SSD: reads them out of the slab first);
    // 2. the chunks are released (slab_shrink synchronises first: kernels queued earlier may still read them)
    const int moved = vacate_ ? vacate_(keep) : 0;
    const size_t freed = gpu::slab_shrink(slab_, keep);
    vram_slab_ = gpu::slab_bytes(slab_);
    kv_.handovers++;
    kv_.slots += before - keep;
    kv_.experts += moved;
    kv_.bytes += freed;
    const double ms = t.ms();
    kv_.ms += ms;
    if (opt_.verbose)
        fprintf(stderr, "engine: VRAM hand-over at context %d: %.1f MB needed, %.1f MB free -> expert slab %d -> %d slots (%.1f MB released, %d experts "
                "moved out, %.1f ms); %.1f MB free now\n", pos_, bytes_needed / 1048576.0, fr / 1048576.0, before, keep, freed / 1048576.0, moved, ms,
                gpu::mem_free() / 1048576.0);
    return freed > 0;
}

int Engine::ensure_free(size_t bytes) {
    if (bytes == 0) bytes = opt_.vram_reserve;
    const int before = slab_slots();
    if (before == 0 || (prov_seen_ && !vacate_)) return 0;          // nothing that may be given back
    // each hand-over frees at least handover_bytes in whole chunks; stop when nothing more can be released
    for (int i = 0; i < 64 && gpu::mem_free() < bytes && slab_slots() > 0; i++)
        if (!handover(bytes, 1)) break;           // exactly what is missing (whole chunks), not handover_bytes
    return before - slab_slots();
}

void Engine::kv_commit(int tokens) {
    tokens = std::min(tokens, opt_.max_ctx);
    for (Blk& k : m_->blk)
        if (k.att && gpu::attn_progressive(k.att) && gpu::attn_capacity(k.att) < tokens) gpu::attn_reserve(k.att, tokens);
}

int Engine::slab_slots() const { return slab_ ? gpu::slab_slots(slab_) : 0; }
int Engine::n_attn() const {
    int n = 0;
    for (const Blk& k : m_->blk) n += k.att != nullptr;
    return n;
}
size_t Engine::kv_bytes_committed() const {
    size_t n = 0;
    for (const Blk& k : m_->blk) if (k.att) n += gpu::attn_bytes_committed(k.att);
    return n;
}
size_t Engine::kv_bytes_per_token() const {
    size_t n = 0;
    for (const Blk& k : m_->blk) if (k.att) n += gpu::attn_bytes_per_token(k.att);
    return n;
}
int Engine::kv_capacity() const {
    int n = opt_.max_ctx;
    for (const Blk& k : m_->blk) if (k.att) n = std::min(n, gpu::attn_capacity(k.att));
    return n;
}
bool Engine::kv_progressive() const {
    for (const Blk& k : m_->blk) if (k.att) return gpu::attn_progressive(k.att);
    return false;
}
std::string Engine::kv_line() const {
    const int na = n_attn();
    std::string s = strf("attention caches: %s K/V/indexer key, %s indexer query, %s; context %d of %d tokens; %d blocks x %zu bytes per token; "
                         "%.1f MB committed (holds %d tokens)",
                         opt_.kv_fp8 ? "FP8" : "fp32", opt_.iq_fp8 ? "FP8" : "fp32",
                         kv_progressive() ? "progressive reservation" : (opt_.kv_grow ? "grow requested but VMM unavailable: allocated in full" : "allocated in full"),
                         pos_, opt_.max_ctx, na, na ? kv_bytes_per_token() / (size_t)na : 0, kv_bytes_committed() / 1048576.0, kv_capacity());
    if (slab_)
        s += strf("; expert slab %d slots (%.2f GB)", gpu::slab_slots(slab_), (double)gpu::slab_bytes(slab_) / 1e9);
    if (kv_.handovers || kv_.refused)
        s += strf("; VRAM hand-overs: %d (%d slots, %d experts moved out, %.1f MB released, %.1f ms)%s", kv_.handovers, kv_.slots, kv_.experts,
                  kv_.bytes / 1048576.0, kv_.ms, kv_.refused ? strf(", %d REFUSED", kv_.refused).c_str() : "");
    if (kv_.regrows) s += strf("; slab grown back %d times (%d slots; target %d)", kv_.regrows, kv_.regrow_slots, slab_target_);
    s += strf("; %.2f GB VRAM free", (double)gpu::mem_free() / 1e9);
    return s;
}

Engine::Engine(const Checkpoint& ck, const EngineOptions& opt) : ck_(ck), cfg_(ck.cfg), opt_(opt) {
    const ModelConfig& c = cfg_;
    Timer t_all;
    gpu::init();
    if (c.n_streams != 3) die("engine: %d residual streams (the kernels are built for 3)", c.n_streams);
    if (opt_.max_ctx < 1) die("engine: max_ctx must be >= 1");
    if (opt_.kv_reserve < 0 || opt_.kv_reserve > opt_.max_ctx) die("engine: kv_reserve = %d outside 0..max_ctx = %d", opt_.kv_reserve, opt_.max_ctx);
    if (opt_.slab_chunk_slots < 1) die("engine: slab_chunk_slots = %d", opt_.slab_chunk_slots);
    if (opt_.kv_grow) {
        gpu::attn_set_alloc_hook(engine_alloc_hook, this);
        gpu::attn_set_alloc_headroom(opt_.vram_headroom);
        hook_owner_ = true;
    }
    n_run_ = opt_.max_blocks < 0 ? c.n_blocks : std::min(opt_.max_blocks, c.n_blocks);
    if (opt_.fault != 0 && (opt_.fault_block < 0 || opt_.fault_block >= n_run_)) die("engine: fault %d needs fault_block in 0..%d", opt_.fault, n_run_ - 1);
    m_ = new Impl();
    Impl& m = *m_;
    const size_t free0 = gpu::mem_free();
    const size_t H = (size_t)c.dim;
    if (opt_.verbose)
        fprintf(stderr, "engine: %s, %.2f GB VRAM free; loading %d of %d blocks (dim %d, vocab %d)\n", gpu::device_name(), (double)free0 / 1e9,
                n_run_, c.n_blocks, c.dim, c.vocab);
    m.blk.resize((size_t)n_run_);
    for (int b = 0; b < n_run_; b++) {
        Timer t;
        BlockHost hb = load_block(ck_, b);
        double t_host = t.sec();
        t.reset();
        Blk& k = m.blk[(size_t)b];
        k.spec = hb.spec;
        k.c_mix = hb.c_mix;
        k.c_ffn = hb.c_ffn;
        memcpy(k.r_sc, hb.r_sc, sizeof(k.r_sc));
        k.g_mix = upload_f32(hb.g_mix, H, "attention_norm");
        if (k.spec.mixer == 'M') {
            // one mat-vec for wqkvg and wdb: same input, same columns; the 96 db rows go behind the
            // 18,432 qkvg rows (per row the mat-vec computes the same value whatever the matrix height: t_linear --p3)
            if (opt_.fuse_db && hb.gdp.wqkvg.kind == hb.gdp.wdb.kind && hb.gdp.wqkvg.cols == hb.gdp.wdb.cols) {
                HostMat cat = concat_rows({&hb.gdp.wqkvg, &hb.gdp.wdb});
                k.wqkvg = gpu::mat_upload(cat);
                k.db_fused = true;
            } else {
                k.wqkvg = gpu::mat_upload(hb.gdp.wqkvg);
                k.wdb = gpu::mat_upload(hb.gdp.wdb);
            }
            k.wo = gpu::mat_upload(hb.gdp.wo);
            k.gdp = gpu::gdp_create(c, hb.gdp.conv, hb.gdp.negA, hb.gdp.dt_bias, hb.gdp.onorm);
            if (opt_.enable_rollback) gpu::gdp_enable_rollback(k.gdp);
            const gpu::GdpDims& d = gpu::gdp_dims(k.gdp);
            const bool shp = k.db_fused ? k.wqkvg.rows == d.qkvg_cols() + d.db_cols()
                                        : k.wqkvg.rows == d.qkvg_cols() && k.wdb.rows == d.db_cols() && k.wdb.cols == c.dim;
            if (!shp || k.wo.cols != d.out_cols() || k.wo.rows != c.dim || k.wqkvg.cols != c.dim)
                die("engine: block %d: GDP projection shapes do not match the configuration", b);
        } else if (k.spec.mixer == '*') {
            k.wqkv = gpu::mat_upload(hb.att.wqkv);
            k.idx_wq = gpu::mat_upload(hb.att.idx_wq);
            k.idx_wkw = gpu::mat_upload(hb.att.idx_wkw);
            k.wo = gpu::mat_upload(hb.att.wo);
            gpu::AttOpts ao;
            ao.fp8 = opt_.kv_fp8;
            ao.fp8_query = opt_.iq_fp8;
            ao.grow = opt_.kv_grow;
            ao.chunk_bytes = opt_.kv_chunk;
            k.att = gpu::attn_create(c, hb.att.qn_w, hb.att.qn_b, hb.att.kn_w, hb.att.kn_b, opt_.max_ctx, ao);
            const gpu::AttDims& d = gpu::attn_dims(k.att);
            if (k.wqkv.rows != d.qkv_cols() || k.idx_wkw.rows != d.ikw_cols() || k.idx_wq.rows != d.iq_cols() || k.wo.cols != d.out_cols() ||
                k.wo.rows != c.dim || k.wqkv.cols != c.dim || k.idx_wkw.cols != c.dim || k.idx_wq.cols != c.dim)
                die("engine: block %d: attention projection shapes do not match the configuration", b);
        } else die("engine: block %d has unknown mixer '%c'", b, k.spec.mixer);
        if (k.spec.ffn == '-') {
            k.g_ffn = upload_f32(hb.g_ffn, H, "ffn_norm");
            k.w1 = gpu::mat_upload(hb.ffn.w1);
            k.w2 = gpu::mat_upload(hb.ffn.w2);
            if (k.w1.cols != c.dim || k.w1.rows != c.ffn_hidden || k.w2.cols != c.ffn_hidden || k.w2.rows != c.dim)
                die("engine: block %d: dense FFN shapes do not match the configuration", b);
        } else if (k.spec.ffn == 'E') {
            k.g_ffn = upload_f32(hb.g_ffn, H, "ffn_norm");
            k.g_sc = upload_f32(hb.g_sc, H, "shortcut_moe_pre_norm");
            k.gate_down = gpu::mat_upload(hb.moe.gate_down);
            k.up = gpu::mat_upload(hb.moe.up);
            k.sw1 = gpu::mat_upload(hb.moe.sw1);
            k.sw2 = gpu::mat_upload(hb.moe.sw2);
            k.lnorm = upload_f32(hb.moe.lnorm, (size_t)c.latent, "routed_expert_norm");
            k.rbias = hb.moe.rbias;
            if (!k.rbias.empty() && (int)k.rbias.size() != c.n_experts) die("engine: block %d: router_biases has %zu entries", b, k.rbias.size());
            if (k.gate_down.rows != c.n_experts + c.latent || k.gate_down.cols != c.dim || k.up.rows != c.dim || k.up.cols != c.latent ||
                k.sw1.cols != c.dim || k.sw1.rows != c.shared_hidden || k.sw2.cols != c.shared_hidden || k.sw2.rows != c.dim)
                die("engine: block %d: MoE shapes do not match the configuration", b);
            if (c.n_experts % 4) die("engine: n_experts = %d must be a multiple of 4 (alignment of the latent inside the gate_down output)", c.n_experts);
        } else if (k.spec.ffn != 0) die("engine: block %d has unknown FFN '%c'", b, k.spec.ffn);
        if (opt_.fault != 0 && b == opt_.fault_block) {       // checker self-test: one wrong constant (EngineOptions::fault)
            const bool moe = k.spec.ffn == 'E';
            switch (opt_.fault) {
                case 1: std::swap(k.c_mix.r[0], k.c_mix.r[2]); break;
                case 2: if (!moe || k.rbias.empty()) die("engine: fault 2 needs a MoE block with router biases (block %d)", b); k.rbias.clear(); break;
                case 3: if (!moe) die("engine: fault 3 needs a MoE block (block %d)", b); memcpy(k.r_sc, k.c_mix.r, sizeof(k.r_sc)); break;
                case 4: if (!k.spec.ffn) die("engine: fault 4 needs a block with an FFN (block %d)", b);
                        memcpy(k.c_ffn.w, k.c_mix.w, sizeof(k.c_ffn.w)); memcpy(k.c_ffn.rho, k.c_mix.rho, sizeof(k.c_ffn.rho)); break;
                case 5: if (!k.spec.ffn) die("engine: fault 5 needs a block with an FFN (block %d)", b); memcpy(k.c_ffn.r, k.c_mix.r, sizeof(k.c_ffn.r)); break;
                default: die("engine: unknown fault %d", opt_.fault);
            }
            fprintf(stderr, "engine: FAULT %d injected in block %d (checker self-test)\n", opt_.fault, b);
        }
        if (opt_.verbose)
            fprintf(stderr, "  block %2d %c%c  host %6.2f s  upload %5.2f s  VRAM used %6.3f GB\n", b, k.spec.mixer, k.spec.ffn ? k.spec.ffn : ' ', t_host,
                    t.sec(), (double)(free0 - gpu::mem_free()) / 1e9);
    }
    {
        Timer t;
        HeadHost hh = load_head(ck_);
        double t_host = t.sec();
        t.reset();
        memcpy(m.r_out, hh.r_out, sizeof(m.r_out));
        m.g_out = upload_f32(hh.g_out, H, "norm.weight");
        if (opt_.head_split && gpu::linear_pack12() && hh.out.kind == MatKind::BF16)
            m.out_split = gpu::split_head_upload(hh.out);
        if (m.out_split) {
            if (gpu::split_head_rows(m.out_split) != c.vocab || gpu::split_head_cols(m.out_split) != c.dim)
                die("engine: output.weight shape does not match the configuration");
        } else {
            m.out = gpu::mat_upload(hh.out);
            if (m.out.rows != c.vocab || m.out.cols != c.dim) die("engine: output.weight shape does not match the configuration");
        }
        if (opt_.verbose)
            fprintf(stderr, "  head         host %6.2f s  upload %5.2f s  VRAM used %6.3f GB\n", t_host, t.sec(), (double)(free0 - gpu::mem_free()) / 1e9);
    }
    // device scratch, allocated once for up to NC_MAX_B = 4 (every gpu::alloc pointer satisfies the 16-byte alignment rule of linear.h)
    constexpr size_t MB = 4;
    auto fl = [](size_t n) { return gpu::alloc_n<f32>(n ? n : 4); };
    m.emb = fl(MB * H); m.S = fl(MB * 3 * H); m.x = fl(MB * H); m.xs = fl(MB * H); m.f = fl(MB * H); m.u = fl(MB * H); m.u2 = fl(MB * H); m.xn = fl(MB * H); m.h = fl(MB * H);
    m.logits = fl(MB * (size_t)c.vocab);
    // routing lookahead: targets, gate views, scratch
    if (c.n_moe == 0) opt_.lookahead = 0;
    if (opt_.lookahead < 0 || opt_.lookahead > std::max(c.n_experts, 0)) die("engine: lookahead = %d outside 0..%d (n_experts)", opt_.lookahead, c.n_experts);
    if (opt_.lookahead_depth < 1 || opt_.lookahead_depth > 2) die("engine: lookahead_depth = %d (1 or 2)", opt_.lookahead_depth);
    if (opt_.lookahead2 < 0) opt_.lookahead2 = opt_.lookahead;
    if (opt_.lookahead2 > c.n_experts) die("engine: lookahead2 = %d exceeds n_experts = %d", opt_.lookahead2, c.n_experts);
    if (opt_.lookahead_depth == 2 && opt_.lookahead > 0 && opt_.lookahead2 == 0) opt_.lookahead_depth = 1;
    m.la_off = ((size_t)c.n_experts + (size_t)c.latent + 3) & ~(size_t)3;
    size_t gd_floats = (size_t)c.n_experts + (size_t)c.latent;
    if (opt_.lookahead > 0 && c.n_moe > 0) {
        for (int b = 0; b < n_run_; b++) {
            Blk& k = m.blk[(size_t)b];
            if (k.spec.ffn != 'E') continue;
            k.gate = Mat{k.gate_down.kind, c.n_experts, c.dim, k.gate_down.w, k.gate_down.s};      // the first n_experts rows
            int nt = 0;
            for (int t = b + 1; t < n_run_ && nt < opt_.lookahead_depth; t++)
                if (m.blk[(size_t)t].spec.ffn == 'E') k.la_tgt[nt++] = t;
        }
        gd_floats = m.la_off + (size_t)opt_.lookahead_depth * (size_t)c.n_experts;
        for (int d = 0; d < opt_.lookahead_depth; d++) {
            m.xla[d] = fl(H);
            m.la_key[d].assign((size_t)n_run_ * (size_t)c.n_experts, 0.0f);
            m.la_stamp[d].assign((size_t)n_run_, 0);
        }
        m.la_ids.resize((size_t)std::max({opt_.lookahead, opt_.lookahead2, opt_.l3_warm ? 8 : 0}));
    }
    m.gd = fl(std::max(gd_floats, MB * ((size_t)c.n_experts + (size_t)c.latent)));
    m.zg = fl(MB * (size_t)c.latent); m.zc = fl(MB * (size_t)c.latent); m.z = fl(MB * (size_t)c.latent); m.zn = fl(MB * (size_t)c.latent);
    const size_t kl = (size_t)std::max(c.top_k, 1) * (size_t)std::max(c.latent, 1);
    m.yg = fl(MB * kl);
    m.ycd = fl(MB * kl);
    m.h_yc.assign(MB * kl, 0.0f);
    m.routed = fl(MB * H);
    m.ftmp = fl(MB * (size_t)std::max(c.ffn_hidden, c.shared_hidden));
    m.qkvg = fl(MB * ((size_t)c.gdp_channels() + (size_t)c.gdp_odim() + (size_t)c.gdp_heads * (size_t)(1 + c.gdp_r)));   // + db (fuse_db)
    m.db = fl(MB * (size_t)c.gdp_heads * (size_t)(1 + c.gdp_r));
    m.y = fl(MB * (size_t)c.gdp_odim());
    m.qkv = fl(MB * ((size_t)c.att_qdim() + 2 * (size_t)c.att_head_dim));
    m.ikw = fl(MB * ((size_t)c.idx_dim + (size_t)c.idx_heads));
    m.iq = fl(MB * (size_t)c.idx_qdim());
    m.o = fl(MB * (size_t)c.att_qdim());
    m.h_emb.resize(MB * H);
    m.h_gd.resize(std::max(gd_floats, MB * ((size_t)c.n_experts + (size_t)c.latent)));
    m.h_zc.resize(MB * (size_t)c.latent);
    m.h_logits.resize((size_t)c.vocab);
    m.h_logits_b.resize(MB * (size_t)c.vocab);
    m.h_ids.resize(MB * (size_t)std::max(c.top_k, 1));
    m.h_w.resize(MB * (size_t)std::max(c.top_k, 1));
    // schedule D: host-mapped buffers (small; page-locked, cached for the host)
    for (int b = 0; b < n_run_; b++)
        if (m.blk[(size_t)b].spec.ffn == 'E') { m.has_moe = true; m.moe_blocks.push_back(b); }
    if (opt_.sched != 0 && opt_.sched != 1) die("engine: sched = %d (0 = old, 1 = D)", opt_.sched);
    {
        const size_t gd_map = std::max(gd_floats, MB * ((size_t)c.n_experts + (size_t)c.latent));
        m.gd_h = (f32*)gpu::alloc_mapped(gd_map * sizeof(f32), &m.gd_d);
        m.flag_h = (u32*)gpu::alloc_mapped(64, &m.flag_d);
        *(volatile u32*)m.flag_h = 0;               // != the first seq (1): alloc_mapped memory is not zeroed
        m.seq = 0;
        m.zc_h = (f32*)gpu::alloc_mapped(MB * (size_t)std::max(c.n_moe, 1) * (size_t)std::max(c.latent, 1) * sizeof(f32), &m.zc_d);
        m.emb_h = (f32*)gpu::alloc_mapped(MB * H * sizeof(f32), &m.emb_d);
        m.yc_h = (f32*)gpu::alloc_mapped(MB * (size_t)std::max(c.n_moe, 1) * kl * sizeof(f32), &m.yc_d);
        memset(m.yc_h, 0, MB * (size_t)std::max(c.n_moe, 1) * kl * sizeof(f32));
        if (m.has_moe) {
            static_assert(sizeof(gpu::DynMoe) <= 256, "DynMoe exceeds 256-byte slot");
            static_assert(sizeof(gpu::DynMoeBatch) <= 640, "DynMoeBatch exceeds 640-byte slot");
            const size_t M = m.moe_blocks.size();
            auto al64 = [](size_t v) { return (v + 63) & ~(size_t)63; };
            m.dyn_seq_off = al64((M + 1) * sizeof(i32));
            m.dyn_delta_off = al64(m.dyn_seq_off + M * sizeof(u32));
            m.dyn_ring_off = al64(m.dyn_delta_off + sizeof(f32));
            m.dyn_moe_off = al64(m.dyn_ring_off + (M + 1) * 2 * sizeof(i32));
            m.dyn_moeb_off = al64(m.dyn_moe_off + M * 256);
            const size_t dyn_bytes = m.dyn_moeb_off + M * 640;
            m.dyn_h = (u8*)gpu::alloc_mapped(dyn_bytes, &m.dyn_d);
            memset(m.dyn_h, 0, dyn_bytes);
            m.seg_graphs.resize(M);
            for (int bi = 0; bi < 3; bi++) m.seg_graphs_b[bi].resize(M);
        }
    }
    // GPU candidates for sampling
    if (opt_.cand_cap < 1) die("engine: cand_cap = %d", opt_.cand_cap);
    m.cand_scr = gpu::alloc(gpu::cand_scratch_bytes(c.vocab));
    m.cand_out = gpu::alloc(gpu::cand_out_bytes(opt_.cand_cap));
    m.cand_out_b[0] = m.cand_out;
    for (int b = 1; b < 4; b++) m.cand_out_b[b] = gpu::alloc(gpu::cand_out_bytes(opt_.cand_cap));
    m.h_cand.resize(gpu::cand_out_bytes(opt_.cand_cap) / 4);
    m.cand_id.resize((size_t)opt_.cand_cap);
    m.cand_val.resize((size_t)opt_.cand_cap);
    for (int b = 0; b < 4; b++) {
        m.h_cand_b[b].resize(gpu::cand_out_bytes(opt_.cand_cap) / 4);
        m.cand_id_b[b].resize((size_t)opt_.cand_cap);
        m.cand_val_b[b].resize((size_t)opt_.cand_cap);
    }
    gpu::sync();
    vram_dense_ = free0 - gpu::mem_free();
    if (opt_.vram_slots < 0) {
        // automatic: what is free now (dense model, scratch and the caches' initial memory are allocated) minus the reserve
        opt_.vram_slots = 0;
        if (c.n_moe > 0) {
            const size_t stride = (gpu::expert_record_bytes(c.latent, c.exp_hidden) + 255) & ~(size_t)255;
            const size_t fr = gpu::mem_free();
            const size_t rsv = opt_.vram_reserve + opt_.vram_extra_reserve;
            const size_t avail = fr > rsv ? fr - rsv : 0;
            const size_t n_trunk = (size_t)c.n_moe * (size_t)c.n_experts;
            opt_.vram_slots = (int)std::min<size_t>({avail / stride, n_trunk, (size_t)opt_.vram_slots_max});
        }
    }
    if (opt_.vram_slots > 0) {
        if (c.n_moe == 0) die("engine: vram_slots > 0 but the model has no MoE block");
        size_t f1 = gpu::mem_free();
        slab_ = gpu::slab_create(c, opt_.vram_slots, opt_.slab_chunk_slots);
        vram_slab_ = f1 - gpu::mem_free();
        slab_target_ = opt_.vram_slots;
    }
    reset_state();
    gpu::sync();
    load_sec_ = t_all.sec();
    reset_stats();
    if (opt_.verbose)
        fprintf(stderr, "engine: loaded in %.2f s; VRAM: dense model %.3f GB (incl. %.1f MB of attention caches: %s, %s), expert slab %.3f GB (%d slots), "
                "%.2f GB free\n", load_sec_, (double)vram_dense_ / 1e9, kv_bytes_committed() / 1048576.0, opt_.kv_fp8 ? "FP8" : "fp32",
                kv_progressive() ? "progressive" : "in full", (double)vram_slab_ / 1e9, opt_.vram_slots, (double)gpu::mem_free() / 1e9);
}

void Engine::reset_stats() {
    stats_ = EngineStats();
    stats_.sched = opt_.sched;
    stats_.fuse = opt_.fuse;
    for (const Blk& k : m_->blk) stats_.fuse_db |= k.db_fused;
    if (opt_.lookahead <= 0 || cfg_.n_moe == 0) return;
    for (int d = 0; d < opt_.lookahead_depth; d++) {
        stats_.la_p[d] = d == 0 ? opt_.lookahead : opt_.lookahead2;
        stats_.la[d].assign((size_t)n_run_, LookStats());
        stats_.la_dist[d].assign((size_t)n_run_, 0);
    }
    for (int b = 0; b < n_run_; b++)
        for (int d = 0; d < opt_.lookahead_depth; d++) {
            const int t = m_->blk[(size_t)b].la_tgt[d];
            if (t >= 0) stats_.la_dist[d][(size_t)t] = t - b;
        }
}

Engine::~Engine() {
    if (hook_owner_) gpu::attn_set_alloc_hook(nullptr, nullptr);
    if (!m_) return;
    gpu::sync();
    if (slab_) gpu::slab_free(slab_);
    Impl& m = *m_;
    for (Blk& k : m.blk) {
        for (dptr p : {k.g_mix, k.g_ffn, k.g_sc, k.lnorm})
            if (p) gpu::release(p);
        for (Mat* w : {&k.wqkvg, &k.wdb, &k.wo, &k.wqkv, &k.idx_wq, &k.idx_wkw, &k.w1, &k.w2, &k.gate_down, &k.up, &k.sw1, &k.sw2})
            if (w->w) gpu::mat_release(*w);
        if (k.gdp) gpu::gdp_destroy(k.gdp);
        if (k.att) gpu::attn_destroy(k.att);
    }
    if (m.g_out) gpu::release(m.g_out);
    if (m.out_split) gpu::split_head_release(m.out_split);
    if (m.out.w) gpu::mat_release(m.out);
    for (dptr p : {m.emb, m.S, m.x, m.xs, m.f, m.u, m.u2, m.xn, m.h, m.logits, m.gd, m.zg, m.zc, m.z, m.zn, m.routed, m.ftmp, m.qkvg, m.db, m.y, m.qkv,
                   m.ikw, m.iq, m.o, m.xla[0], m.xla[1], m.cand_scr, m.cand_out, m.cand_out_b[1], m.cand_out_b[2], m.cand_out_b[3], m.yg, m.ycd})
        if (p) gpu::release(p);
    m.destroy_graphs();
    if (m.cap_stream) { gpu::stream_destroy(m.cap_stream); m.cap_stream = nullptr; }
    for (void* p : {(void*)m.gd_h, (void*)m.flag_h, (void*)m.zc_h, (void*)m.emb_h, (void*)m.yc_h, (void*)m.dyn_h})      // after gpu::sync() above
        if (p) gpu::free_pinned(p);
    delete m_;
}

void Engine::reset_state() {
    for (Blk& k : m_->blk) {
        if (k.gdp) gpu::gdp_reset(k.gdp);
        if (k.att) gpu::attn_reset(k.att);      // with kv_grow: releases all but the first chunk of every cache array
    }
    pos_ = 0;
}

std::vector<gpu::GdpCore*> Engine::gdp_cores() const {
    std::vector<gpu::GdpCore*> v;
    for (const Blk& k : m_->blk) if (k.gdp) v.push_back(k.gdp);
    return v;
}
std::vector<gpu::AttCore*> Engine::attn_cores() const {
    std::vector<gpu::AttCore*> v;
    for (const Blk& k : m_->blk) if (k.att) v.push_back(k.att);
    return v;
}
void Engine::restore_pos(int p) {
    if (p < 0 || p > opt_.max_ctx) die("engine: restore_pos(%d) outside 0..max_ctx (%d)", p, opt_.max_ctx);
    for (const Blk& k : m_->blk)
        if (k.att && gpu::attn_len(k.att) != p) die("engine: restore_pos(%d) but an attention core holds %d rows", p, gpu::attn_len(k.att));
    pos_ = p;
    logits_state_ = 0;
    // the rest of what reset() does besides emptying the cores, so that a session can be loaded over a LIVE
    // conversation without a reset() first (session_load verifies the file before it touches a core: a refused file
    // then leaves the running conversation intact): the provider is told that another sequence starts (a no-op right
    // after a reset()). The slab is NOT grown back here: the caller does it (regrow_slab) when the load released VRAM
    // and not when it took some through a hand-over, whose margin (handover_bytes) would be undone at once.
    if (opt_.kv_reserve > 0) kv_commit(opt_.kv_reserve);
    if (prov_) prov_->sequence_reset();
}

void Engine::reset() {
    reset_state();
    if (opt_.kv_reserve > 0) kv_commit(opt_.kv_reserve);
    regrow_slab();                                   // caches released: give the VRAM back to the experts
    if (prov_) prov_->sequence_reset();
}

int Engine::regrow_slab() {
    if (!slab_ || slab_target_ <= 0 || !opt_.regrow) return 0;
    const int before = gpu::slab_slots(slab_);
    if (before >= slab_target_ || (prov_seen_ && !grow_)) return 0;
    Timer t;
    // whole chunks only while vram_reserve stays free; the caches' own headroom rule applies when they grow again
    const int added = gpu::slab_grow(slab_, slab_target_, opt_.vram_reserve);
    if (added <= 0) return 0;
    vram_slab_ = gpu::slab_bytes(slab_);
    const int accepted = grow_ ? grow_(gpu::slab_slots(slab_)) : added;
    kv_.regrows++;
    kv_.regrow_slots += added;
    if (opt_.verbose)
        fprintf(stderr, "engine: expert slab grown back %d -> %d slots (target %d; %d taken over by the provider, %.1f ms); %.2f GB VRAM free\n", before,
                gpu::slab_slots(slab_), slab_target_, accepted, t.ms(), (double)gpu::mem_free() / 1e9);
    return added;
}

const std::vector<f32>& Engine::router_bias(int block) const {
    if (block < 0 || block >= n_run_ || m_->blk[(size_t)block].spec.ffn != 'E') die("router_bias: block %d is not a MoE block", block);
    return m_->blk[(size_t)block].rbias;
}

// The reads that follow the last write of block b: the entry reads of block b+1, or the final readout. With
// EngineOptions::fuse and the lookahead running in this step, the lookahead reads of block b+1 (when it is a MoE block
// that predicts) are appended (at most 2 + 2 = 4 reads, gpu::residual_n / streams_init_read) and block b+1 then skips
// its own read-only pass (Impl::la_folded). Each read is bit-identical to the same read in a separate pass (small.h).
int Engine::next_reads(int b, bool want_logits, void* reads_v) {
    gpu::Read* rd = (gpu::Read*)reads_v;
    Impl& m = *m_;
    if (b + 1 < n_run_) {
        const Blk& n = m.blk[(size_t)b + 1];
        memcpy(rd[0].r, n.c_mix.r, sizeof(rd[0].r));
        rd[0].gain = n.g_mix;
        rd[0].out = m.x;
        if (n.spec.ffn != 'E') return 1;
        memcpy(rd[1].r, n.r_sc, sizeof(rd[1].r));
        rd[1].gain = n.g_sc;
        rd[1].out = m.xs;
        int nr = 2;
        if (m.fold && n.la_tgt[0] >= 0) {
            for (int d = 0; d < opt_.lookahead_depth && n.la_tgt[d] >= 0; d++) {
                const Blk& t = m.blk[(size_t)n.la_tgt[d]];
                memcpy(rd[nr].r, t.r_sc, sizeof(rd[nr].r));
                rd[nr].gain = t.g_sc;
                rd[nr].out = m.xla[d];
                nr++;
            }
            m.la_folded = b + 1;
        }
        return nr;
    }
    if (!want_logits && !opt_.keep_hidden) return 0;
    memcpy(rd[0].r, m.r_out, sizeof(rd[0].r));
    rd[0].gain = m.g_out;
    rd[0].out = m.h;
    return 1;
}

void Engine::tr(const std::string& key, unsigned long long src, size_t n) {
    std::vector<f32>& v = trace_.f[key];
    v.resize(n);
    gpu::download(v.data(), (dptr)src, n * sizeof(f32));
}

const f32* Engine::step(int token, bool want_logits) { return step_impl(token, want_logits, false, 0.0f); }

const LogitCands* Engine::step_cands(int token, f32 delta) {
    if (!(delta <= 0.0f)) die("engine: step_cands delta = %g must be <= 0", (double)delta);
    step_impl(token, true, true, delta);
    return logits_state_ == 2 && cands_.n >= 0 ? &cands_ : nullptr;
}

const f32* Engine::fetch_logits() {
    if (logits_state_ == 0) return nullptr;
    if (logits_state_ == 2) {
        Timer t;
        if (m_->out_split) gpu::split_head_mv(m_->out_split, m_->h, m_->logits);
        gpu::download(m_->h_logits.data(), m_->logits, (size_t)cfg_.vocab * sizeof(f32));
        stats_.sec[PH_LOGITS] += t.sec();
        stats_.cand_full++;
        logits_state_ = 1;
    }
    return m_->h_logits.data();
}

const f32* Engine::fetch_logits_row(int b) {
    if (logits_state_ == 0) return nullptr;
    if (b < 0 || b >= 4) die("engine: fetch_logits_row(%d) out of range", b);
    const dptr lg_b = m_->logits + (dptr)((size_t)b * (size_t)cfg_.vocab * sizeof(f32));
    f32* dst = m_->h_logits_b.data() + (size_t)b * (size_t)cfg_.vocab;
    if (logits_state_ == 2 && m_->out_split)
        gpu::split_head_mv(m_->out_split, hidden_dev(b), lg_b);
    gpu::download(dst, lg_b, (size_t)cfg_.vocab * sizeof(f32));
    return dst;
}

const gpu::Mat& Engine::output_mat() const { return m_->out; }
const gpu::SplitHead* Engine::output_split() const { return m_->out_split; }
gpu::dptr Engine::hidden_dev(int b) const { return m_->h + (dptr)((size_t)b * (size_t)cfg_.dim * sizeof(f32)); }

void Engine::enable_rollback() {
    if (!opt_.enable_rollback && m_) {
        gpu::sync();
        m_->destroy_graphs();
    }
    for (Blk& k : m_->blk)
        if (k.gdp) gpu::gdp_enable_rollback(k.gdp);
    opt_.enable_rollback = true;
    opt_.keep_hidden = true;
}

void Engine::rollback(int new_pos) {
    const int drop = pos_ - new_pos;
    if (drop < 0 || drop > 4 || new_pos < 0)
        die("engine: rollback(%d) from pos %d out of range [pos-4, pos]", new_pos, pos_);
    for (Blk& k : m_->blk) {
        if (k.gdp) gpu::gdp_rollback(k.gdp, drop);
        if (k.att) gpu::attn_truncate(k.att, new_pos);
    }
    pos_ = new_pos;
    logits_state_ = 0;
}

void Engine::step_batch(const int* tokens, int B, bool want_logits, bool cand_mode, f32 cand_delta,
                        LogitCands* cands_out, const f32** logits_out) {
    if (B < 1 || B > 4) die("engine: step_batch B=%d outside 1..4", B);
    if (!tokens) die("engine: step_batch null tokens");
    if (B == 1) {
        const f32* r = step_impl(tokens[0], want_logits, cand_mode, cand_delta);
        if (logits_out) logits_out[0] = r;
        if (cands_out) cands_out[0] = cands_;
        return;
    }
    const ModelConfig& c = cfg_;
    Impl& m = *m_;
    const int H = c.dim, E = c.n_experts, K = c.top_k, L = c.latent;
    const f32 eps = c.norm_eps;
    const int gd_row = E + L;
    const size_t kl = (size_t)K * (size_t)L;
    if (pos_ + B > opt_.max_ctx) die("engine: context full (%d+%d > max_ctx %d)", pos_, B, opt_.max_ctx);
    for (int t = 0; t < B; t++)
        if (tokens[t] < 0 || tokens[t] >= c.vocab) die("engine: step_batch token[%d]=%d out of range", t, tokens[t]);
    const u64 launches0 = gpu::launch_count();
    logits_state_ = 0;
    auto now = [] { return std::chrono::steady_clock::now(); };
    m.t_last = now();
    auto lap = [&](Phase ph) {
        auto t = now();
        stats_.sec[ph] += std::chrono::duration<double>(t - m.t_last).count();
        m.t_last = t;
    };
    if (opt_.kv_grow) kv_commit(pos_ + B);
    m.fold = false; m.la_folded = -1; m.la_step = false;
    const bool use_batched = prov_ && prov_->batched_ranked();
    if (!use_batched) die("engine: step_batch requires a provider with batched_ranked()");

    // Embed B tokens into mapped memory
    for (int t = 0; t < B; t++) read_embedding(ck_, tokens[t], m.emb_h + (size_t)t * (size_t)H);
    lap(PH_EMBED);
    const bool use_cg_b = opt_.cuda_graph && gpu::graph_available() && m.has_moe && m.moe_blocks.size() >= 2 && m.dyn_h != nullptr;
    if (use_cg_b) {
        const size_t M = m.moe_blocks.size();
        const int bi = B - 2;
        int big_from = 1;
        for (const Blk& bk : m.blk)
            if (bk.att) { big_from = gpu::attn_big_from(bk.att); break; }
        const bool sparse = pos_ + B > c.idx_topk;
        const bool big = sparse && (pos_ + B >= big_from);
        const int att_mode = !sparse ? 0 : (big ? 2 : 1);
        const int logit_mode = !want_logits ? 0 : (cand_mode ? 2 : 1);
        const int epi_var = att_mode * 3 + logit_mode;
        int cur_s = 0, h_head = 0;
        if (opt_.enable_rollback) {
            for (const Blk& bk : m.blk)
                if (bk.gdp) { gpu::gdp_ring_state(bk.gdp, &cur_s, &h_head); break; }
        }
        auto set_ring = [&](size_t seg) {
            if (opt_.enable_rollback) { i32* rh = m.dyn_ring_h(seg); rh[0] = cur_s; rh[1] = h_head; }
        };
        auto queue_mixer_bdyn = [&](int b, dptr pos0_dev, dptr ring_dev) {
            Blk& k = m.blk[(size_t)b];
            if (k.spec.mixer == 'M') {
                if (k.db_fused) {
                    const gpu::GdpDims& d = gpu::gdp_dims(k.gdp);
                    const int qc = d.qkvg_cols(), dc = d.db_cols();
                    gpu::mv(k.wqkvg, m.x, m.qkvg, B);
                    if (opt_.enable_rollback)
                        gpu::gdp_step_verify_strided_dyn(k.gdp, m.qkvg, qc + dc, m.qkvg + (dptr)qc * sizeof(f32), qc + dc, m.y, B, ring_dev);
                    else
                        gpu::gdp_step_strided(k.gdp, m.qkvg, qc + dc, m.qkvg + (dptr)qc * sizeof(f32), qc + dc, m.y, B);
                } else {
                    gpu::mv(k.wqkvg, m.x, m.qkvg, B);
                    gpu::mv(k.wdb, m.x, m.db, B);
                    if (opt_.enable_rollback) {
                        const gpu::GdpDims& d = gpu::gdp_dims(k.gdp);
                        gpu::gdp_step_verify_strided_dyn(k.gdp, m.qkvg, d.qkvg_cols(), m.db, d.db_cols(), m.y, B, ring_dev);
                    } else {
                        gpu::gdp_step(k.gdp, m.qkvg, m.db, m.y, B);
                    }
                }
                gpu::mv(k.wo, m.y, m.u, B);
            } else {
                gpu::mv(k.wqkv, m.x, m.qkv, B);
                gpu::mv(k.idx_wkw, m.x, m.ikw, B);
                if (sparse) {
                    gpu::layernorm(m.x, gpu::attn_qn_w(k.att), gpu::attn_qn_b(k.att), m.xn, B, H, c.idx_eps);
                    gpu::mv(k.idx_wq, m.xn, m.iq, B);
                }
                gpu::attn_step_dyn(k.att, m.qkv, m.ikw, sparse ? m.iq : 0, m.o, pos0_dev, sparse, big, B);
                gpu::mv(k.wo, m.o, m.u, B);
            }
        };
        auto write_read_bg = [&](dptr u, dptr u2, const f32* w, const f32* rho, const gpu::Read* r, int n) {
            gpu::residual_n(m.S, B, H, u, u2, w, rho, r, n, eps);
        };
        auto queue_non_moe_b = [&](int b, dptr pos0_dev, dptr ring_dev, bool wl) {
            Blk& k = m.blk[(size_t)b];
            queue_mixer_bdyn(b, pos0_dev, ring_dev);
            gpu::Read rloc[4];
            if (k.spec.ffn == 0) {
                const int nloc = next_reads(b, wl, rloc);
                write_read_bg(m.u, 0, k.c_mix.w, k.c_mix.rho, rloc, nloc);
            } else {
                gpu::Read rf;
                memcpy(rf.r, k.c_ffn.r, sizeof(rf.r));
                rf.gain = k.g_ffn; rf.out = m.f;
                write_read_bg(m.u, 0, k.c_mix.w, k.c_mix.rho, &rf, 1);
                const int nloc = next_reads(b, wl, rloc);
                gpu::ffn(k.w1, k.w2, m.f, m.ftmp, m.u2, B, c.act_clamp);
                write_read_bg(m.u2, 0, k.c_ffn.w, k.c_ffn.rho, rloc, nloc);
            }
        };
        auto queue_moe_pre_sync_b = [&](int b, dptr pos0_dev, dptr ring_dev, dptr seq_dev) {
            Blk& k = m.blk[(size_t)b];
            gpu::mv(k.gate_down, m.xs, m.gd, B);
            gpu::to_host_dyn(m.gd, m.gd_d, B * gd_row, m.flag_d, seq_dev);
            queue_mixer_bdyn(b, pos0_dev, ring_dev);
            gpu::Read rf;
            memcpy(rf.r, k.c_ffn.r, sizeof(rf.r));
            rf.gain = k.g_ffn; rf.out = m.f;
            write_read_bg(m.u, 0, k.c_mix.w, k.c_mix.rho, &rf, 1);
            gpu::ffn(k.sw1, k.sw2, m.f, m.ftmp, m.u2, B, c.act_clamp);
        };
        auto run_seg_b = [&](Impl::GraphSlot& gs, auto&& fn) {
            if (gs.exec) {
                gpu::graph_launch(gs.exec);
            } else if (!gs.warmed) {
                fn();
                gs.warmed = true;
            } else {
                if (!m.cap_stream) m.cap_stream = gpu::stream_create(true);
                {
                    gpu::StreamScope sc(m.cap_stream);
                    gpu::graph_begin_capture(m.cap_stream);
                    fn();
                    gs.exec = gpu::graph_end_capture(m.cap_stream);
                }
                gpu::graph_launch(gs.exec);
            }
        };
        u32 last_masks[4] = {};
        auto finish_moe_host_b = [&](size_t i, u32 seq) {
            const int b = m.moe_blocks[i];
            Blk& k = m.blk[(size_t)b];
            lap(PH_QUEUE);
            gpu::flush();
            wait_flag(m.flag_h, seq);
            const f32* gd_src = m.gd_h;
            lap(PH_SYNC_A);
            for (int t = 0; t < B; t++) {
                route_topk(gd_src + (size_t)t * gd_row, k.rbias.empty() ? nullptr : k.rbias.data(), E, K,
                           c.routed_scale, c.bias_in_score_space, m.h_ids.data() + (size_t)t * K, m.h_w.data() + (size_t)t * K);
                if (hook_) hook_(b, gd_src + (size_t)t * gd_row, m.h_ids.data() + (size_t)t * K, m.h_w.data() + (size_t)t * K);
            }
            prov_->begin_batch_ranked(k.spec.moe_ord, m.h_ids.data(), B, K, m.b_groups, last_masks);
            m.yg_groups.clear();
            int n_gpu = 0;
            for (const auto& bg : m.b_groups) {
                gpu::ExpertYGroup g{};
                g.slot = bg.slot; g.m = bg.m;
                for (int j = 0; j < bg.m; j++) { g.tok[j] = bg.tok[j]; g.row[j] = bg.tok[j] * K + bg.rank[j]; }
                m.yg_groups.push_back(g);
                n_gpu += bg.m;
            }
            const bool cpu = prov_->has_cpu_work() || n_gpu == 0;
            stats_.moe_blocks += (u64)B;
            stats_.gpu_pairs += (u64)n_gpu;
            stats_.cpu_pairs += (u64)(B * K - n_gpu);
            if (cpu) stats_.cpu_blocks += (u64)B;
            lap(PH_ROUTE);
            f32* yrow = m.yc_h + (size_t)k.spec.moe_ord * 4 * kl;
            const f32* rs[4] = {};
            for (int t = 0; t < B; t++) rs[t] = gd_src + (size_t)t * gd_row + E;
            if (cpu && opt_.cpu_early) prov_->start_cpu_batch(rs, B, yrow);
            if (!m.yg_groups.empty()) {
                if (!slab_) die("engine: step_batch GPU groups returned without slab");
                gpu::experts_run_y_batch(slab_, m.gd + (dptr)E * sizeof(f32), gd_row, m.yg, (int)m.yg_groups.size(), m.yg_groups.data(), c.act_clamp);
            }
            if (cpu) {
                if (opt_.flush) gpu_flush();
                lap(PH_QUEUE);
                prov_->finish_batch_y(rs, B, yrow);
                lap(PH_FINISH);
            }
        };
        auto fill_moeb = [&](size_t idx) {
            gpu::DynMoeBatch* dm = m.dyn_moeb_h(idx);
            for (int t = 0; t < B; t++) {
                dm->mask[t] = last_masks[t];
                for (int q = 0; q < K; q++) dm->w[t][q] = m.h_w[(size_t)t * K + q];
            }
        };

        // Segment 0 (Prologue)
        {
            const int b0 = m.moe_blocks[0];
            *m.dyn_pos0_h(0) = pos_;
            set_ring(0);
            const u32 seq = ++m.seq;
            *m.dyn_seq_h(0) = seq;
            const dptr p0d = m.dyn_pos0_d(0), ringd = m.dyn_ring_d(0), seqd = m.dyn_seq_d(0);
            run_seg_b(m.seg_graphs_b[bi][0][(size_t)att_mode], [&] {
                gpu::Read r0[4];
                const int nr0 = next_reads(-1, false, r0);
                gpu::streams_init_read(m.S, m.emb_d, B, H, r0, nr0, eps);
                for (int bb = 0; bb < b0; bb++) queue_non_moe_b(bb, p0d, ringd, false);
                queue_moe_pre_sync_b(b0, p0d, ringd, seqd);
            });
            finish_moe_host_b(0, seq);
        }
        // Segments 1..M-1 (Inter-MoE)
        for (size_t i = 1; i < M; i++) {
            const int bp = m.moe_blocks[i - 1], b = m.moe_blocks[i];
            const Blk& kp = m.blk[(size_t)bp];
            fill_moeb(i - 1);
            *m.dyn_pos0_h(i) = pos_;
            set_ring(i);
            const u32 seq = ++m.seq;
            *m.dyn_seq_h(i) = seq;
            const dptr p0d = m.dyn_pos0_d(i), ringd = m.dyn_ring_d(i), seqd = m.dyn_seq_d(i), dmd = m.dyn_moeb_d(i - 1);
            const dptr yrow_d = m.yc_d + (dptr)((size_t)kp.spec.moe_ord * 4 * kl * sizeof(f32));
            run_seg_b(m.seg_graphs_b[bi][i][(size_t)att_mode], [&] {
                gpu::moe_sum_rmsnorm_batch_dyn(m.yg, yrow_d, dmd, B, K, kp.lnorm, 0, m.zn, L, eps);
                gpu::mv(kp.up, m.zn, m.routed, B);
                gpu::Read rp[4];
                const int nrp = next_reads(bp, false, rp);
                write_read_bg(m.routed, m.u2, kp.c_ffn.w, kp.c_ffn.rho, rp, nrp);
                for (int bb = bp + 1; bb < b; bb++) queue_non_moe_b(bb, p0d, ringd, false);
                queue_moe_pre_sync_b(b, p0d, ringd, seqd);
            });
            finish_moe_host_b(i, seq);
        }
        // Segment M (Epilogue)
        {
            const int bp = m.moe_blocks[M - 1];
            const Blk& kp = m.blk[(size_t)bp];
            fill_moeb(M - 1);
            *m.dyn_pos0_h(M) = pos_;
            set_ring(M);
            if (want_logits && cand_mode) *m.dyn_delta_h() = cand_delta;
            const dptr p0d = m.dyn_pos0_d(M), ringd = m.dyn_ring_d(M), dmd = m.dyn_moeb_d(M - 1), deltad = m.dyn_delta_d();
            const dptr yrow_d = m.yc_d + (dptr)((size_t)kp.spec.moe_ord * 4 * kl * sizeof(f32));
            run_seg_b(m.epi_graphs_b[bi][(size_t)epi_var], [&] {
                gpu::moe_sum_rmsnorm_batch_dyn(m.yg, yrow_d, dmd, B, K, kp.lnorm, 0, m.zn, L, eps);
                gpu::mv(kp.up, m.zn, m.routed, B);
                gpu::Read rp[4];
                const int nrp = next_reads(bp, want_logits, rp);
                write_read_bg(m.routed, m.u2, kp.c_ffn.w, kp.c_ffn.rho, rp, nrp);
                for (int bb = bp + 1; bb < n_run_; bb++) queue_non_moe_b(bb, p0d, ringd, want_logits);
                if (want_logits) {
                    if (m.out_split) {
                        if (cand_mode) gpu::split_head_cands_batch_dyn(m.out_split, m.h, B, deltad, m.cand_out_b, opt_.cand_cap);
                        else gpu::split_head_mv_batch(m.out_split, m.h, B, m.logits);
                    } else {
                        gpu::mv(m.out, m.h, m.logits, B);
                        if (cand_mode)
                            for (int t = 0; t < B; t++)
                                gpu::logits_cand_dyn(m.logits + (dptr)((size_t)t * (size_t)c.vocab * sizeof(f32)), c.vocab, deltad, m.cand_scr, m.cand_out_b[t], opt_.cand_cap);
                    }
                }
            });
        }
        for (Blk& bk : m.blk) {
            if (bk.att) gpu::attn_advance_len(bk.att, pos_, B);
            if (bk.gdp && opt_.enable_rollback) gpu::gdp_advance_ring(bk.gdp, B);
        }
        if (want_logits) {
            lap(PH_QUEUE);
            if (cand_mode) {
                logits_state_ = 2;
                const int first = std::min(opt_.cand_cap, 254);
                for (int t = 0; t < B; t++) {
                    auto& hc = m.h_cand_b[t];
                    gpu::download(hc.data(), m.cand_out_b[t], gpu::cand_out_bytes(first));
                    const u32 total = hc[0];
                    f32 mx; memcpy(&mx, &hc[1], 4);
                    stats_.cand_steps++;
                    LogitCands lc;
                    if (total <= (u32)opt_.cand_cap) {
                        if (total > (u32)first)
                            gpu::download(hc.data() + 4 + 2 * (size_t)first, m.cand_out_b[t] + 16 + 8 * (dptr)first, 8 * ((size_t)total - (size_t)first));
                        for (u32 i = 0; i < total; i++) {
                            m.cand_id_b[t][i] = (int)hc[4 + 2 * (size_t)i];
                            memcpy(&m.cand_val_b[t][i], &hc[5 + 2 * (size_t)i], 4);
                        }
                        lc.n = (int)total; lc.max = mx; lc.id = m.cand_id_b[t].data(); lc.val = m.cand_val_b[t].data();
                        stats_.cand_total += total; stats_.cand_fit++;
                    } else {
                        lc = LogitCands(); lc.n = -1;
                    }
                    if (cands_out) cands_out[t] = lc;
                    if (t == 0) cands_ = lc;
                }
            } else {
                logits_state_ = 1;
                gpu::download(m.h_logits_b.data(), m.logits, (size_t)B * (size_t)c.vocab * sizeof(f32));
                if (logits_out)
                    for (int t = 0; t < B; t++) logits_out[t] = m.h_logits_b.data() + (size_t)t * (size_t)c.vocab;
            }
            lap(PH_LOGITS);
            stats_.logit_steps += (u64)B;
        } else {
            if (opt_.flush) gpu_flush();
            lap(PH_QUEUE);
        }
        stats_.launches += gpu::launch_count() - launches0;
        if (prov_) { prov_->end_token(); lap(PH_END); }
        stats_.tokens += (u64)B;
        pos_ += B;
        return;
    }
    gpu::Read rd[4];
    int nr = next_reads(-1, want_logits, rd);
    gpu::streams_init_read(m.S, m.emb_d, B, H, rd, nr, eps);

    auto queue_mixer_b = [&](int b) {
        Blk& k = m.blk[(size_t)b];
        if (k.spec.mixer == 'M') {
            if (k.db_fused) {
                const gpu::GdpDims& d = gpu::gdp_dims(k.gdp);
                const int qc = d.qkvg_cols(), dc = d.db_cols();
                gpu::mv(k.wqkvg, m.x, m.qkvg, B);
                gpu::gdp_step_strided(k.gdp, m.qkvg, qc + dc, m.qkvg + (dptr)qc * sizeof(f32), qc + dc, m.y, B);
            } else {
                gpu::mv(k.wqkvg, m.x, m.qkvg, B);
                gpu::mv(k.wdb, m.x, m.db, B);
                gpu::gdp_step(k.gdp, m.qkvg, m.db, m.y, B);
            }
            gpu::mv(k.wo, m.y, m.u, B);
        } else {
            gpu::mv(k.wqkv, m.x, m.qkv, B);
            gpu::mv(k.idx_wkw, m.x, m.ikw, B);
            const bool sparse = pos_ + B > c.idx_topk;
            if (sparse) {
                gpu::layernorm(m.x, gpu::attn_qn_w(k.att), gpu::attn_qn_b(k.att), m.xn, B, H, c.idx_eps);
                gpu::mv(k.idx_wq, m.xn, m.iq, B);
            }
            gpu::attn_step(k.att, m.qkv, m.ikw, sparse ? m.iq : 0, m.o, B, pos_);
            gpu::mv(k.wo, m.o, m.u, B);
        }
    };
    auto write_read_b = [&](dptr u, dptr u2, const f32* w, const f32* rho, const gpu::Read* r, int n) {
        gpu::residual_n(m.S, B, H, u, u2, w, rho, r, n, eps);
    };

    for (int b = 0; b < n_run_; b++) {
        Blk& k = m.blk[(size_t)b];
        if (k.spec.ffn == 'E') {
            gpu::mv(k.gate_down, m.xs, m.gd, B);
            const u32 seq = ++m.seq;
            gpu::to_host(m.gd, m.gd_d, B * gd_row, m.flag_d, seq);
            queue_mixer_b(b);
            gpu::Read rf;
            memcpy(rf.r, k.c_ffn.r, sizeof(rf.r));
            rf.gain = k.g_ffn; rf.out = m.f;
            write_read_b(m.u, 0, k.c_mix.w, k.c_mix.rho, &rf, 1);
            nr = next_reads(b, want_logits, rd);
            gpu::ffn(k.sw1, k.sw2, m.f, m.ftmp, m.u2, B, c.act_clamp);
            lap(PH_QUEUE);
            gpu::flush();
            wait_flag(m.flag_h, seq);
            const f32* gd_src = m.gd_h;
            lap(PH_SYNC_A);
            for (int t = 0; t < B; t++) {
                route_topk(gd_src + (size_t)t * gd_row, k.rbias.empty() ? nullptr : k.rbias.data(), E, K,
                           c.routed_scale, c.bias_in_score_space, m.h_ids.data() + (size_t)t * K, m.h_w.data() + (size_t)t * K);
                if (hook_) hook_(b, gd_src + (size_t)t * gd_row, m.h_ids.data() + (size_t)t * K, m.h_w.data() + (size_t)t * K);
            }
            u32 b_masks[4] = {};
            prov_->begin_batch_ranked(k.spec.moe_ord, m.h_ids.data(), B, K, m.b_groups, b_masks);
            m.yg_groups.clear();
            int n_gpu = 0;
            for (const auto& bg : m.b_groups) {
                gpu::ExpertYGroup g{};
                g.slot = bg.slot; g.m = bg.m;
                for (int j = 0; j < bg.m; j++) { g.tok[j] = bg.tok[j]; g.row[j] = bg.tok[j] * K + bg.rank[j]; }
                m.yg_groups.push_back(g);
                n_gpu += bg.m;
            }
            const bool cpu = prov_->has_cpu_work() || n_gpu == 0;
            stats_.moe_blocks += (u64)B;
            stats_.gpu_pairs += (u64)n_gpu;
            stats_.cpu_pairs += (u64)(B * K - n_gpu);
            if (cpu) stats_.cpu_blocks += (u64)B;
            lap(PH_ROUTE);
            f32* yrow = m.yc_h + (size_t)k.spec.moe_ord * 4 * kl;
            const dptr yrow_d = m.yc_d + (dptr)((size_t)k.spec.moe_ord * 4 * kl * sizeof(f32));
            const f32* rs[4] = {};
            for (int t = 0; t < B; t++) rs[t] = gd_src + (size_t)t * gd_row + E;
            if (cpu && opt_.cpu_early) prov_->start_cpu_batch(rs, B, yrow);
            if (!m.yg_groups.empty()) {
                if (!slab_) die("engine: step_batch GPU groups returned without slab");
                gpu::experts_run_y_batch(slab_, m.gd + (dptr)E * sizeof(f32), gd_row, m.yg, (int)m.yg_groups.size(), m.yg_groups.data(), c.act_clamp);
            }
            if (cpu) {
                if (opt_.flush) gpu_flush();
                lap(PH_QUEUE);
                prov_->finish_batch_y(rs, B, yrow);
                lap(PH_FINISH);
            }
            gpu::moe_sum_rmsnorm_batch(m.yg, yrow_d, b_masks, m.h_w.data(), B, K, k.lnorm, 0, m.zn, L, eps);
            gpu::mv(k.up, m.zn, m.routed, B);
            write_read_b(m.routed, m.u2, k.c_ffn.w, k.c_ffn.rho, rd, nr);
            continue;
        }
        queue_mixer_b(b);
        if (k.spec.ffn == 0) {
            nr = next_reads(b, want_logits, rd);
            write_read_b(m.u, 0, k.c_mix.w, k.c_mix.rho, rd, nr);
        } else {
            gpu::Read rf;
            memcpy(rf.r, k.c_ffn.r, sizeof(rf.r));
            rf.gain = k.g_ffn; rf.out = m.f;
            write_read_b(m.u, 0, k.c_mix.w, k.c_mix.rho, &rf, 1);
            nr = next_reads(b, want_logits, rd);
            gpu::ffn(k.w1, k.w2, m.f, m.ftmp, m.u2, B, c.act_clamp);
            write_read_b(m.u2, 0, k.c_ffn.w, k.c_ffn.rho, rd, nr);
        }
    }

    if (want_logits) {
        if (m.out_split) {
            if (cand_mode) gpu::split_head_cands_batch(m.out_split, m.h, B, cand_delta, m.cand_out_b, opt_.cand_cap);
            else gpu::split_head_mv_batch(m.out_split, m.h, B, m.logits);
        } else {
            gpu::mv(m.out, m.h, m.logits, B);
            if (cand_mode)
                for (int t = 0; t < B; t++)
                    gpu::logits_cand(m.logits + (dptr)((size_t)t * (size_t)c.vocab * sizeof(f32)), c.vocab, cand_delta, m.cand_scr, m.cand_out_b[t], opt_.cand_cap);
        }
        lap(PH_QUEUE);
        if (cand_mode) {
            logits_state_ = 2;
            const int first = std::min(opt_.cand_cap, 254);
            for (int t = 0; t < B; t++) {
                auto& hc = m.h_cand_b[t];
                gpu::download(hc.data(), m.cand_out_b[t], gpu::cand_out_bytes(first));
                const u32 total = hc[0];
                f32 mx; memcpy(&mx, &hc[1], 4);
                stats_.cand_steps++;
                LogitCands lc;
                if (total <= (u32)opt_.cand_cap) {
                    if (total > (u32)first)
                        gpu::download(hc.data() + 4 + 2 * (size_t)first, m.cand_out_b[t] + 16 + 8 * (dptr)first, 8 * ((size_t)total - (size_t)first));
                    for (u32 i = 0; i < total; i++) {
                        m.cand_id_b[t][i] = (int)hc[4 + 2 * (size_t)i];
                        memcpy(&m.cand_val_b[t][i], &hc[5 + 2 * (size_t)i], 4);
                    }
                    lc.n = (int)total; lc.max = mx; lc.id = m.cand_id_b[t].data(); lc.val = m.cand_val_b[t].data();
                    stats_.cand_total += total; stats_.cand_fit++;
                } else {
                    lc = LogitCands(); lc.n = -1;
                }
                if (cands_out) cands_out[t] = lc;
                if (t == 0) cands_ = lc;
            }
        } else {
            logits_state_ = 1;
            gpu::download(m.h_logits_b.data(), m.logits, (size_t)B * (size_t)c.vocab * sizeof(f32));
            if (logits_out)
                for (int t = 0; t < B; t++) logits_out[t] = m.h_logits_b.data() + (size_t)t * (size_t)c.vocab;
        }
        lap(PH_LOGITS);
        stats_.logit_steps += (u64)B;
    } else {
        if (opt_.flush) gpu_flush();
        lap(PH_QUEUE);
    }
    stats_.launches += gpu::launch_count() - launches0;
    if (prov_) { prov_->end_token(); lap(PH_END); }
    stats_.tokens += (u64)B;
    pos_ += B;
}

// ------------------------------------------------------------------------------------------------ schedule
// Two orders of the MoE block (EngineOptions::sched); both queue the same kernels on ONE stream (DESIGN.md "One stream"):
//   old: router [+ lookahead] -> blocking download (sync A) -> route, provider.begin, experts_run -> mixer, mixer
//        write + FFN read, shared expert -> flush -> lookahead host part -> provider.finish -> upload z_cpu (sync B) ->
//        z = z_gpu + z_cpu, latent norm, up, tail write.
//   D:   router [+ lookahead] -> to_host(router output -> mapped memory, flag) -> mixer, mixer write + FFN read, shared
//        expert (none of them depends on the routing) -> flush -> spin on the flag (only the router has to be done) ->
//        route, provider.begin, experts_run -> flush if CPU work -> lookahead host part -> provider.finish writes z_cpu
//        into mapped memory (its own row per MoE ordinal) -> add_rmsnorm reads it from there (no upload, no sync B) ->
//        up, tail write. The token's embedding is read from mapped memory too (no upload at token start).
//   Host-memory hazards of D: the host overwrites the router buffer / a z_cpu row / the embedding row only after a
//   flag spin of a LATER to_host returned, and that to_host is queued after every kernel that reads the previous
//   content (same stream, FIFO): the next MoE block's spin for the router buffer and for z_cpu (rows per ordinal, the
//   same row is rewritten one token later), the first MoE block's spin of the step for the embedding (used only when
//   a MoE block is run: Impl::has_moe).
const f32* Engine::step_impl(int token, bool want_logits, bool cand_mode, f32 cand_delta) {
    const ModelConfig& c = cfg_;
    Impl& m = *m_;
    const int B = 1;
    const int H = c.dim;
    const f32 eps = c.norm_eps;
    const bool trace = opt_.trace;
    if (token < 0 || token >= c.vocab) die("engine: token id %d out of range (vocabulary %d)", token, c.vocab);
    if (pos_ >= opt_.max_ctx) die("engine: context full (%d tokens, max_ctx = %d)", pos_, opt_.max_ctx);
    if (trace) { trace_.f.clear(); trace_.i.clear(); }
    const u64 launches0 = gpu::launch_count();
    logits_state_ = 0;

    auto now = [] { return std::chrono::steady_clock::now(); };
    m.t_last = now();
    auto lap = [&](Phase ph) {
        auto t = now();
        stats_.sec[ph] += std::chrono::duration<double>(t - m.t_last).count();
        m.t_last = t;
    };
    auto pre = [](int b, const char* leaf) { return strf("b%d.%s", b, leaf); };
    // progressive caches: commit what this token needs NOW, before any expert of the step is routed. A growth step that
    // does not fit calls the allocation hook (Engine::handover), which may vacate and release slab slots: here no
    // begin() is open and every kernel that reads a slot of an earlier step is waited for by the release.
    if (opt_.kv_grow) kv_commit(pos_ + B);
    // the provider may pause SSD lookahead prefetching when misses are low; keep lookahead running for L3 warm when enabled
    const bool ssd_pf = !prov_ || prov_->wants_prefetch();
    const bool la_on = lookahead_active() && (ssd_pf || opt_.l3_warm);
    if (la_on) { m.stamp++; stats_.la_tokens++; }
    const bool sD = opt_.sched == 1 && !trace;            // schedule D for this step (per block: not around a timed attention mixer)
    const bool fz = opt_.fuse;
    m.fold = fz && la_on;
    m.la_folded = -1;
    m.la_step = la_on;
    const bool rk = opt_.rank_sum && prov_ && prov_->ranked();      // rank-order routed sum in this step
    u32 gmask = 0;                                                   // positions served by the GPU in the current block

    // embedding row -> the three streams -> entry reads of block 0
    const bool emb_mapped = sD && m.has_moe;
    read_embedding(ck_, token, emb_mapped ? m.emb_h : m.h_emb.data());
    if (!emb_mapped) gpu::upload(m.emb, m.h_emb.data(), (size_t)H * sizeof(f32));
    const dptr emb = emb_mapped ? m.emb_d : m.emb;
    lap(PH_EMBED);
    gpu::Read rd[4];
    int nr = next_reads(-1, want_logits, rd);
    const bool need_eager_init = !(opt_.cuda_graph && gpu::graph_available() && sD && rk && fz && !trace && !opt_.time_attn &&
                                   m.has_moe && m.moe_blocks.size() >= 2 && m.dyn_h != nullptr);
    if (need_eager_init) {
        if (fz) gpu::streams_init_read(m.S, emb, B, H, rd, nr, eps);
        else {
            gpu::streams_init(m.S, emb, B, H);
            gpu::residual(m.S, B, H, 0, 0, nullptr, nullptr, rd, nr, eps);
        }
        if (trace) tr("emb", emb, (size_t)H);
    }

    // ---- pieces of a block, shared by both orders
    // the mixer of block b: m.x -> m.u
    auto queue_mixer = [&](int b) {
        Blk& k = m.blk[(size_t)b];
        if (k.spec.mixer == 'M') {
            if (k.db_fused) {
                gpu::mv(k.wqkvg, m.x, m.qkvg, B);         // [qkvg | db]: B = 1, db is the tail of the row
                gpu::gdp_step(k.gdp, m.qkvg, m.qkvg + (dptr)gpu::gdp_dims(k.gdp).qkvg_cols() * sizeof(f32), m.y, B);
            } else {
                gpu::mv(k.wqkvg, m.x, m.qkvg, B);
                gpu::mv(k.wdb, m.x, m.db, B);
                gpu::gdp_step(k.gdp, m.qkvg, m.db, m.y, B);
            }
            gpu::mv(k.wo, m.y, m.u, B);
            if (trace) tr(pre(b, "y"), m.y, (size_t)c.gdp_odim());
        } else {
            // EngineOptions::time_attn (measurement only): wall time between synchronisations = GPU time of the mixer
            Timer ta;
            if (opt_.time_attn) { gpu::sync(); ta.reset(); }
            gpu::mv(k.wqkv, m.x, m.qkv, B);
            gpu::mv(k.idx_wkw, m.x, m.ikw, B);
            const bool sparse = pos_ + B > c.idx_topk;      // context length of the last row > idx_topk
            if (sparse) {
                gpu::layernorm(m.x, gpu::attn_qn_w(k.att), gpu::attn_qn_b(k.att), m.xn, B, H, c.idx_eps);
                gpu::mv(k.idx_wq, m.xn, m.iq, B);
            }
            Timer tc;
            if (opt_.time_attn) { gpu::sync(); tc.reset(); }
            gpu::attn_step(k.att, m.qkv, m.ikw, sparse ? m.iq : 0, m.o, B, pos_);
            if (opt_.time_attn) { gpu::sync(); stats_.attn_core_sec += tc.sec(); }
            if (trace && sparse) {     // the scratch is shared by all attention cores: read it before the next sparse step
                std::vector<int>& sel = trace_.i[pre(b, "sel")];
                sel.resize((size_t)c.idx_topk);
                gpu::download(sel.data(), gpu::attn_dbg_sel(k.att), sel.size() * sizeof(int));
                if (trace_scores_) tr(pre(b, "score"), gpu::attn_dbg_scores(k.att), (size_t)(pos_ + 1));   // row 0 of scores[NC_MAX_B][max_ctx]
            }
            gpu::mv(k.wo, m.o, m.u, B);
            if (opt_.time_attn) { gpu::sync(); stats_.attn_mixer_sec += ta.sec(); stats_.attn_calls++; }
            if (trace) tr(pre(b, "o"), m.o, (size_t)c.att_qdim());
        }
        if (trace) tr(pre(b, "u"), m.u, (size_t)H);
    };
    // a stream write followed by its reads (2 reads at most unfused, 4 fused)
    auto write_read = [&](dptr u, dptr u2, const f32* w, const f32* rho, const gpu::Read* r, int n) {
        if (n > 2 || fz) gpu::residual_n(m.S, B, H, u, u2, w, rho, r, n, eps);
        else gpu::residual(m.S, B, H, u, u2, w, rho, r, n, eps);
    };
    // the router of MoE block b (+ the lookahead's read-only pass and gate mat-vecs); returns the floats to read back
    auto queue_router = [&](int b, int* nla_out) -> size_t {
        Blk& k = m.blk[(size_t)b];
        const int E = c.n_experts, L = c.latent;
        gpu::mv(k.gate_down, m.xs, m.gd, B);
        int nla = 0;
        if (la_on && k.la_tgt[0] >= 0) {
            // lookahead: the streams S are those that enter this block (the pass that produced x / xs is the last
            // writer); read them with the target blocks' shortcut constants (unless that read was folded into the
            // last writer), then the targets' gates
            gpu::Read lr[2];
            for (; nla < opt_.lookahead_depth && k.la_tgt[nla] >= 0; nla++) {
                const Blk& t = m.blk[(size_t)k.la_tgt[nla]];
                memcpy(lr[nla].r, t.r_sc, sizeof(lr[nla].r));
                lr[nla].gain = t.g_sc;
                lr[nla].out = m.xla[nla];
            }
            if (m.la_folded != b) gpu::residual(m.S, B, H, 0, 0, nullptr, nullptr, lr, nla, eps);
            for (int i = 0; i < nla; i++)
                gpu::mv(m.blk[(size_t)k.la_tgt[i]].gate, m.xla[i], m.gd + (dptr)(m.la_off + (size_t)i * (size_t)E) * sizeof(f32), B);
        }
        *nla_out = nla;
        return nla ? m.la_off + (size_t)nla * (size_t)E : (size_t)(E + L);
    };
    // routing of MoE block b from gd_src, provider.begin; returns n_gpu, sets *cpu
    auto route = [&](int b, const f32* gd_src, int* n_gpu_out, bool* cpu_out) {
        Blk& k = m.blk[(size_t)b];
        const int E = c.n_experts, K = c.top_k, L = c.latent;
        route_topk(gd_src, k.rbias.empty() ? nullptr : k.rbias.data(), E, K, c.routed_scale, c.bias_in_score_space, m.h_ids.data(),
                   m.h_w.data());
        if (hook_) hook_(b, gd_src, m.h_ids.data(), m.h_w.data());
        gmask = 0;
        if (rk) {
            prov_->begin_ranked(k.spec.moe_ord, m.h_ids.data(), K, m.g_slots, m.g_ranks);
            if (m.g_ranks.size() != m.g_slots.size()) die("engine: the provider returned %zu ranks for %zu GPU pairs", m.g_ranks.size(), m.g_slots.size());
            for (int q : m.g_ranks) {
                if (q < 0 || q >= K || ((gmask >> q) & 1u)) die("engine: the provider returned an invalid or repeated GPU rank %d", q);
                gmask |= 1u << q;
            }
            stats_.ranked_blocks++;
        } else prov_->begin(k.spec.moe_ord, m.h_ids.data(), m.h_w.data(), K, m.g_slots, m.g_weights);
        const int n_gpu = (int)m.g_slots.size();
        if (n_gpu > K || (!rk && m.g_weights.size() != m.g_slots.size())) die("engine: the provider returned %d GPU pairs for top_k = %d", n_gpu, K);
        if (n_gpu > 0 && !slab_) die("engine: the provider returned GPU pairs but the engine has no slab (vram_slots = 0)");
        const bool cpu = prov_->has_cpu_work() || n_gpu == 0;       // n_gpu == 0: z comes entirely from finish() (zeros if nothing is pending)
        stats_.moe_blocks++;
        stats_.gpu_pairs += (u64)n_gpu;
        stats_.cpu_pairs += (u64)(K - n_gpu);
        if (cpu) stats_.cpu_blocks++;
        if (trace) {
            trace_.f[pre(b, "logits")].assign(gd_src, gd_src + E);
            trace_.f[pre(b, "r")].assign(gd_src + E, gd_src + E + L);
            trace_.i[pre(b, "ids")].assign(m.h_ids.begin(), m.h_ids.begin() + K);
            trace_.f[pre(b, "w")].assign(m.h_w.begin(), m.h_w.begin() + K);
        }
        *n_gpu_out = n_gpu;
        *cpu_out = cpu;
    };
    // r = the latent part of the gate_down output (E floats in: 16-byte aligned because E % 4 == 0)
    auto queue_experts = [&](int n_gpu) {
        if (n_gpu <= 0) return;
        if (rk) gpu::experts_run_y(slab_, m.gd + (dptr)c.n_experts * sizeof(f32), m.yg, n_gpu, m.g_slots.data(), m.g_ranks.data(), c.act_clamp);
        else gpu::experts_run(slab_, m.gd + (dptr)c.n_experts * sizeof(f32), m.zg, B, &n_gpu, m.g_slots.data(), m.g_weights.data(), c.act_clamp);
    };
    // the lookahead's host part for MoE block b: recall of the earlier predictions for b, predictions for b's targets
    auto lookahead_host = [&](int b, const f32* gd_src) {
        Blk& k = m.blk[(size_t)b];
        lap(PH_QUEUE);
        const int E = c.n_experts, K = c.top_k;
        // recall of the predictions that earlier blocks made for THIS block (h_ids = what was really routed)
        if (opt_.la_stats) {
            for (int d = 0; d < opt_.lookahead_depth; d++) {
                if (m.la_stamp[d][(size_t)b] != m.stamp) continue;
                const f32* pk = m.la_key[d].data() + (size_t)b * (size_t)E;
                LookStats& ls = stats_.la[d][(size_t)b];
                const int pd = d == 0 ? opt_.lookahead : opt_.lookahead2;
                for (int i = 0; i < K; i++) {
                    const int id = m.h_ids[(size_t)i];
                    const f32 v = pk[id];
                    int rank = 0;
                    for (int e = 0; e < E; e++) rank += pk[e] > v;
                    for (int e = 0; e < id; e++) rank += pk[e] == v;
                    ls.n++;
                    ls.hit_p += rank < pd;
                    for (int t = 0; t < LA_NT; t++) ls.hit[t] += rank < LA_T[t];
                }
            }
        }
        // predictions for the next MoE block(s): keys exactly like the real routing, top-P to the provider
        for (int d = 0; d < opt_.lookahead_depth && k.la_tgt[d] >= 0; d++) {
            const int tb = k.la_tgt[d];
            const Blk& t = m.blk[(size_t)tb];
            const f32* lg = gd_src + m.la_off + (size_t)d * (size_t)E;
            f32* pk = m.la_key[d].data() + (size_t)tb * (size_t)E;
            const f32* bias = t.rbias.empty() ? nullptr : t.rbias.data();
            for (int e = 0; e < E; e++) {
                f32 v = (c.bias_in_score_space ? sigmoidf(lg[e]) : lg[e]) + (bias ? bias[e] : 0.0f);
                if (v != v) v = INFINITY;
                pk[e] = v;
            }
            if (opt_.la_stats) m.la_stamp[d][(size_t)tb] = m.stamp;
            const int pd = d == 0 ? opt_.lookahead : opt_.lookahead2;
            if (d == 0 && opt_.l3_warm) {
                const int p_warm = std::min(E, std::max(pd, 8));
                top_p_ids(pk, E, p_warm, m.la_ids.data(), m.la_tmp);
                if (prov_) prov_->l3_hint(t.spec.moe_ord, m.la_ids.data(), p_warm);
                if (ssd_pf) {
                    prov_->prefetch(t.spec.moe_ord, m.la_ids.data(), pd);
                    stats_.la_ids += (u64)pd;
                }
            } else if (ssd_pf) {
                top_p_ids(pk, E, pd, m.la_ids.data(), m.la_tmp);
                prov_->prefetch(t.spec.moe_ord, m.la_ids.data(), pd);
                stats_.la_ids += (u64)pd;
            }
        }
        lap(PH_LOOKAHEAD);
    };

    if (!need_eager_init) {
        const size_t M = m.moe_blocks.size();
        const int L = c.latent, K = c.top_k;
        const size_t kl = (size_t)K * (size_t)L;
        int big_from = 1;
        for (const Blk& bk : m.blk)
            if (bk.att) { big_from = gpu::attn_big_from(bk.att); break; }
        const bool sparse = pos_ + 1 > c.idx_topk;
        const bool big = sparse && (pos_ + 1 >= big_from);
        const int att_mode = !sparse ? 0 : (big ? 2 : 1);
        const int seg_var = (la_on ? 3 : 0) + att_mode;
        const int logit_mode = !want_logits ? 0 : (cand_mode ? 2 : 1);
        const int epi_var = seg_var * 3 + logit_mode;

        int cur_s = 0, h_head = 0;
        if (opt_.enable_rollback) {
            for (const Blk& bk : m.blk)
                if (bk.gdp) { gpu::gdp_ring_state(bk.gdp, &cur_s, &h_head); break; }
        }
        auto set_ring1 = [&](size_t seg) {
            if (opt_.enable_rollback) { i32* rh = m.dyn_ring_h(seg); rh[0] = cur_s; rh[1] = h_head; }
        };
        auto queue_mixer_dyn = [&](int b, dptr pos0_dev, dptr ring_dev) {
            Blk& k = m.blk[(size_t)b];
            if (k.spec.mixer == 'M') {
                if (k.db_fused) {
                    const gpu::GdpDims& d = gpu::gdp_dims(k.gdp);
                    const int qc = d.qkvg_cols(), dc = d.db_cols();
                    gpu::mv(k.wqkvg, m.x, m.qkvg, B);
                    if (opt_.enable_rollback)
                        gpu::gdp_step_verify_strided_dyn(k.gdp, m.qkvg, qc + dc, m.qkvg + (dptr)qc * sizeof(f32), qc + dc, m.y, B, ring_dev);
                    else
                        gpu::gdp_step(k.gdp, m.qkvg, m.qkvg + (dptr)qc * sizeof(f32), m.y, B);
                } else {
                    gpu::mv(k.wqkvg, m.x, m.qkvg, B);
                    gpu::mv(k.wdb, m.x, m.db, B);
                    if (opt_.enable_rollback) {
                        const gpu::GdpDims& d = gpu::gdp_dims(k.gdp);
                        gpu::gdp_step_verify_strided_dyn(k.gdp, m.qkvg, d.qkvg_cols(), m.db, d.db_cols(), m.y, B, ring_dev);
                    } else {
                        gpu::gdp_step(k.gdp, m.qkvg, m.db, m.y, B);
                    }
                }
                gpu::mv(k.wo, m.y, m.u, B);
            } else {
                gpu::mv(k.wqkv, m.x, m.qkv, B);
                gpu::mv(k.idx_wkw, m.x, m.ikw, B);
                if (sparse) {
                    gpu::layernorm(m.x, gpu::attn_qn_w(k.att), gpu::attn_qn_b(k.att), m.xn, B, H, c.idx_eps);
                    gpu::mv(k.idx_wq, m.xn, m.iq, B);
                }
                gpu::attn_step_dyn(k.att, m.qkv, m.ikw, sparse ? m.iq : 0, m.o, pos0_dev, sparse, big);
                gpu::mv(k.wo, m.o, m.u, B);
            }
        };
        auto write_read_g = [&](dptr u, dptr u2, const f32* w, const f32* rho, const gpu::Read* r, int n) {
            gpu::residual_n(m.S, B, H, u, u2, w, rho, r, n, eps);
        };
        auto queue_non_moe = [&](int b, dptr pos0_dev, dptr ring_dev, bool wl) {
            Blk& k = m.blk[(size_t)b];
            queue_mixer_dyn(b, pos0_dev, ring_dev);
            gpu::Read rloc[4];
            if (k.spec.ffn == 0) {
                const int nloc = next_reads(b, wl, rloc);
                write_read_g(m.u, 0, k.c_mix.w, k.c_mix.rho, rloc, nloc);
            } else {
                gpu::Read rf;
                memcpy(rf.r, k.c_ffn.r, sizeof(rf.r));
                rf.gain = k.g_ffn;
                rf.out = m.f;
                write_read_g(m.u, 0, k.c_mix.w, k.c_mix.rho, &rf, 1);
                const int nloc = next_reads(b, wl, rloc);
                gpu::ffn(k.w1, k.w2, m.f, m.ftmp, m.u2, B, c.act_clamp);
                write_read_g(m.u2, 0, k.c_ffn.w, k.c_ffn.rho, rloc, nloc);
            }
        };
        auto queue_router_g = [&](int b) -> size_t {
            Blk& k = m.blk[(size_t)b];
            const int E = c.n_experts;
            gpu::mv(k.gate_down, m.xs, m.gd, B);
            int nla = 0;
            if (la_on && k.la_tgt[0] >= 0) {
                gpu::Read lr[2];
                for (; nla < opt_.lookahead_depth && k.la_tgt[nla] >= 0; nla++) {
                    const Blk& t = m.blk[(size_t)k.la_tgt[nla]];
                    memcpy(lr[nla].r, t.r_sc, sizeof(lr[nla].r));
                    lr[nla].gain = t.g_sc;
                    lr[nla].out = m.xla[nla];
                }
                if (m.la_folded != b) gpu::residual(m.S, B, H, 0, 0, nullptr, nullptr, lr, nla, eps);
                for (int i = 0; i < nla; i++)
                    gpu::mv(m.blk[(size_t)k.la_tgt[i]].gate, m.xla[i], m.gd + (dptr)(m.la_off + (size_t)i * (size_t)E) * sizeof(f32), B);
            }
            return nla ? m.la_off + (size_t)nla * (size_t)E : (size_t)(E + L);
        };
        auto queue_moe_pre_sync = [&](int b, dptr pos0_dev, dptr ring_dev, dptr seq_dev) {
            Blk& k = m.blk[(size_t)b];
            const size_t n_rd = queue_router_g(b);
            gpu::to_host_dyn(m.gd, m.gd_d, (int)n_rd, m.flag_d, seq_dev);
            queue_mixer_dyn(b, pos0_dev, ring_dev);
            gpu::Read rf;
            memcpy(rf.r, k.c_ffn.r, sizeof(rf.r));
            rf.gain = k.g_ffn;
            rf.out = m.f;
            write_read_g(m.u, 0, k.c_mix.w, k.c_mix.rho, &rf, 1);
            gpu::ffn(k.sw1, k.sw2, m.f, m.ftmp, m.u2, B, c.act_clamp);
        };
        auto run_seg = [&](Impl::GraphSlot& gs, auto&& fn) {
            if (gs.exec) {
                gpu::graph_launch(gs.exec);
            } else if (!gs.warmed) {
                fn();
                gs.warmed = true;
            } else {
                if (!m.cap_stream) m.cap_stream = gpu::stream_create(true);
                {
                    gpu::StreamScope sc(m.cap_stream);
                    gpu::graph_begin_capture(m.cap_stream);
                    fn();
                    gs.exec = gpu::graph_end_capture(m.cap_stream);
                }
                gpu::graph_launch(gs.exec);
            }
        };
        auto finish_moe_host = [&](size_t i, u32 seq) {
            const int b = m.moe_blocks[i];
            Blk& k = m.blk[(size_t)b];
            lap(PH_QUEUE);
            gpu::flush();
            const bool do_warm = opt_.l3_warm && i > 0 && prov_ && k.spec.moe_ord > 0;
            if (do_warm) prov_->warm_l3_begin(k.spec.moe_ord);
            wait_flag(m.flag_h, seq);
            if (do_warm) prov_->warm_l3_abort();
            const f32* gd_src = m.gd_h;
            lap(PH_SYNC_A);
            int n_gpu = 0;
            bool cpu = false;
            route(b, gd_src, &n_gpu, &cpu);
            lap(PH_ROUTE);
            f32* yrow = m.yc_h + (size_t)k.spec.moe_ord * kl;
            if (cpu && opt_.cpu_early) prov_->start_cpu(gd_src + c.n_experts, yrow);
            queue_experts(n_gpu);
            if (cpu && opt_.flush) gpu::flush();
            if (la_on) lookahead_host(b, gd_src);
            if (cpu) {
                lap(PH_QUEUE);
                prov_->finish_y(gd_src + c.n_experts, yrow);
                lap(PH_FINISH);
            }
        };

        // Segment 0 (Prologue)
        {
            const int b0 = m.moe_blocks[0];
            *m.dyn_pos0_h(0) = pos_;
            set_ring1(0);
            const u32 seq = ++m.seq;
            *m.dyn_seq_h(0) = seq;
            const dptr p0d = m.dyn_pos0_d(0), ringd = m.dyn_ring_d(0), seqd = m.dyn_seq_d(0);
            run_seg(m.seg_graphs[0][(size_t)seg_var], [&] {
                m.la_folded = -1;
                gpu::Read r0[4];
                const int nr0 = next_reads(-1, false, r0);
                gpu::streams_init_read(m.S, emb, B, H, r0, nr0, eps);
                for (int bb = 0; bb < b0; bb++) queue_non_moe(bb, p0d, ringd, false);
                queue_moe_pre_sync(b0, p0d, ringd, seqd);
            });
            finish_moe_host(0, seq);
        }

        // Segments 1..M-1 (Inter-MoE)
        for (size_t i = 1; i < M; i++) {
            const int bp = m.moe_blocks[i - 1], b = m.moe_blocks[i];
            const Blk& kp = m.blk[(size_t)bp];
            gpu::DynMoe* dm = m.dyn_moe_h(i - 1);
            dm->mask = gmask;
            for (int q = 0; q < K; q++) dm->w[q] = m.h_w[(size_t)q];
            *m.dyn_pos0_h(i) = pos_;
            set_ring1(i);
            const u32 seq = ++m.seq;
            *m.dyn_seq_h(i) = seq;
            const dptr p0d = m.dyn_pos0_d(i), ringd = m.dyn_ring_d(i), seqd = m.dyn_seq_d(i), dmd = m.dyn_moe_d(i - 1);
            const dptr yrow_d = m.yc_d + (dptr)((size_t)kp.spec.moe_ord * kl * sizeof(f32));
            run_seg(m.seg_graphs[i][(size_t)seg_var], [&] {
                m.la_folded = -1;
                gpu::moe_sum_rmsnorm_dyn(m.yg, yrow_d, dmd, K, kp.lnorm, 0, m.zn, L, eps);
                gpu::mv(kp.up, m.zn, m.routed, B);
                gpu::Read rp[4];
                const int nrp = next_reads(bp, false, rp);
                write_read_g(m.routed, m.u2, kp.c_ffn.w, kp.c_ffn.rho, rp, nrp);
                for (int bb = bp + 1; bb < b; bb++) queue_non_moe(bb, p0d, ringd, false);
                queue_moe_pre_sync(b, p0d, ringd, seqd);
            });
            finish_moe_host(i, seq);
        }

        // Segment M (Epilogue)
        {
            const int bp = m.moe_blocks[M - 1];
            const Blk& kp = m.blk[(size_t)bp];
            gpu::DynMoe* dm = m.dyn_moe_h(M - 1);
            dm->mask = gmask;
            for (int q = 0; q < K; q++) dm->w[q] = m.h_w[(size_t)q];
            *m.dyn_pos0_h(M) = pos_;
            set_ring1(M);
            if (want_logits && cand_mode) *m.dyn_delta_h() = cand_delta;
            const dptr p0d = m.dyn_pos0_d(M), ringd = m.dyn_ring_d(M), dmd = m.dyn_moe_d(M - 1), deltad = m.dyn_delta_d();
            const dptr yrow_d = m.yc_d + (dptr)((size_t)kp.spec.moe_ord * kl * sizeof(f32));
            run_seg(m.epi_graphs[(size_t)epi_var], [&] {
                m.la_folded = -1;
                gpu::moe_sum_rmsnorm_dyn(m.yg, yrow_d, dmd, K, kp.lnorm, 0, m.zn, L, eps);
                gpu::mv(kp.up, m.zn, m.routed, B);
                gpu::Read rp[4];
                const int nrp = next_reads(bp, want_logits, rp);
                write_read_g(m.routed, m.u2, kp.c_ffn.w, kp.c_ffn.rho, rp, nrp);
                for (int bb = bp + 1; bb < n_run_; bb++) queue_non_moe(bb, p0d, ringd, want_logits);
                if (want_logits) {
                    if (m.out_split) {
                        if (cand_mode) gpu::split_head_cands_dyn(m.out_split, m.h, deltad, m.cand_out, opt_.cand_cap);
                        else gpu::split_head_mv(m.out_split, m.h, m.logits);
                    } else {
                        gpu::mv(m.out, m.h, m.logits, B);
                        if (cand_mode) gpu::logits_cand_dyn(m.logits, c.vocab, deltad, m.cand_scr, m.cand_out, opt_.cand_cap);
                    }
                }
            });
        }
        for (Blk& bk : m.blk) {
            if (bk.att) gpu::attn_advance_len(bk.att, pos_, 1);
            if (bk.gdp && opt_.enable_rollback) gpu::gdp_advance_ring(bk.gdp, 1);
        }

        const f32* result = nullptr;
        if (want_logits) {
            if (cand_mode) {
                lap(PH_QUEUE);
                const int first = std::min(opt_.cand_cap, 254);
                gpu::download(m.h_cand.data(), m.cand_out, gpu::cand_out_bytes(first));
                const u32 total = m.h_cand[0];
                f32 mx;
                memcpy(&mx, &m.h_cand[1], 4);
                stats_.cand_steps++;
                logits_state_ = 2;
                if (total <= (u32)opt_.cand_cap) {
                    if (total > (u32)first)
                        gpu::download(m.h_cand.data() + 4 + 2 * (size_t)first, m.cand_out + 16 + 8 * (dptr)first, 8 * ((size_t)total - (size_t)first));
                    for (u32 i = 0; i < total; i++) {
                        m.cand_id[i] = (int)m.h_cand[4 + 2 * (size_t)i];
                        memcpy(&m.cand_val[i], &m.h_cand[5 + 2 * (size_t)i], 4);
                    }
                    cands_.n = (int)total;
                    cands_.max = mx;
                    cands_.id = m.cand_id.data();
                    cands_.val = m.cand_val.data();
                    stats_.cand_total += total;
                    stats_.cand_fit++;
                } else {
                    cands_ = LogitCands();
                    cands_.n = -1;
                }
                lap(PH_LOGITS);
            } else {
                lap(PH_QUEUE);
                gpu::download(m.h_logits.data(), m.logits, (size_t)c.vocab * sizeof(f32));
                lap(PH_LOGITS);
                result = m.h_logits.data();
                logits_state_ = 1;
            }
            stats_.logit_steps++;
        } else {
            if (opt_.flush) gpu_flush();
            lap(PH_QUEUE);
        }
        stats_.launches += gpu::launch_count() - launches0;
        if (prov_) {
            prov_->end_token();
            lap(PH_END);
        }
        stats_.tokens++;
        pos_ += B;
        if (logits_state_ == 2 && cands_.n < 0) return nullptr;
        return result;
    }

    for (int b = 0; b < n_run_; b++) {
        Blk& k = m.blk[(size_t)b];
        const bool moe = k.spec.ffn == 'E';
        if (trace) {
            tr(pre(b, "x"), m.x, (size_t)H);
            if (moe) tr(pre(b, "xs"), m.xs, (size_t)H);
        }
        if (moe && !prov_) die("engine: no expert provider set (Engine::set_provider)");
        // ---------------------------------------------------------------- MoE block, schedule D
        if (moe && sD && !(opt_.time_attn && k.spec.mixer == '*')) {
            const int L = c.latent;
            int nla = 0;
            const size_t n_rd = queue_router(b, &nla);
            const u32 seq = ++m.seq;
            gpu::to_host(m.gd, m.gd_d, (int)n_rd, m.flag_d, seq);
            queue_mixer(b);
            gpu::Read rf;                                         // mixer write + FFN read
            memcpy(rf.r, k.c_ffn.r, sizeof(rf.r));
            rf.gain = k.g_ffn;
            rf.out = m.f;
            write_read(m.u, 0, k.c_mix.w, k.c_mix.rho, &rf, 1);
            nr = next_reads(b, want_logits, rd);
            gpu::ffn(k.sw1, k.sw2, m.f, m.ftmp, m.u2, B, c.act_clamp);       // shared expert
            lap(PH_QUEUE);
            gpu::flush();                                          // mandatory before the spin (WDDM batches the launches)
            const bool do_warm = opt_.l3_warm && prov_ && k.spec.moe_ord > 0;
            if (do_warm) prov_->warm_l3_begin(k.spec.moe_ord);
            wait_flag(m.flag_h, seq);
            if (do_warm) prov_->warm_l3_abort();
            const f32* gd_src = m.gd_h;
            lap(PH_SYNC_A);
            int n_gpu = 0;
            bool cpu = false;
            route(b, gd_src, &n_gpu, &cpu);
            lap(PH_ROUTE);
            const size_t kl = (size_t)c.top_k * (size_t)L;
            f32* yrow = m.yc_h + (size_t)k.spec.moe_ord * kl;
            const dptr yrow_d = m.yc_d + (dptr)((size_t)k.spec.moe_ord * kl * sizeof(f32));
            if (cpu && rk && opt_.cpu_early) prov_->start_cpu(gd_src + c.n_experts, yrow);
            queue_experts(n_gpu);
            if (cpu && opt_.flush) gpu::flush();                  // the experts run while the host evaluates the CPU ones
            if (la_on) lookahead_host(b, gd_src);
            f32* zrow = m.zc_h + (size_t)k.spec.moe_ord * (size_t)L;
            const dptr zrow_d = m.zc_d + (dptr)((size_t)k.spec.moe_ord * (size_t)L * sizeof(f32));
            if (cpu) {
                lap(PH_QUEUE);
                if (rk) prov_->finish_y(gd_src + c.n_experts, yrow);     // CPU experts' rows, in place in mapped memory
                else prov_->finish(gd_src + c.n_experts, zrow);   // CPU experts overlap with the queued GPU work
                lap(PH_FINISH);
            }
            if (rk) gpu::moe_sum_rmsnorm(m.yg, yrow_d, gmask, m.h_w.data(), c.top_k, k.lnorm, 0, m.zn, L, eps);
            else gpu::add_rmsnorm(n_gpu > 0 ? m.zg : 0, cpu ? zrow_d : 0, k.lnorm, 0, m.zn, B, L, eps);
            gpu::mv(k.up, m.zn, m.routed, B);
            write_read(m.routed, m.u2, k.c_ffn.w, k.c_ffn.rho, rd, nr);
            continue;
        }
        // ---------------------------------------------------------------- old order (and every block without MoE)
        int n_gpu = 0;
        bool cpu = false;
        if (moe) {
            int nla = 0;
            const size_t n_rd = queue_router(b, &nla);
            lap(PH_QUEUE);
            gpu::download(m.h_gd.data(), m.gd, n_rd * sizeof(f32));
            lap(PH_SYNC_A);
            route(b, m.h_gd.data(), &n_gpu, &cpu);
            lap(PH_ROUTE);
            queue_experts(n_gpu);
        }
        queue_mixer(b);
        // ---- mixer write, fused with the FFN read or (no FFN) with the next block's reads
        if (k.spec.ffn == 0) {
            nr = next_reads(b, want_logits, rd);
            write_read(m.u, 0, k.c_mix.w, k.c_mix.rho, rd, nr);
        } else {
            gpu::Read rf;
            memcpy(rf.r, k.c_ffn.r, sizeof(rf.r));
            rf.gain = k.g_ffn;
            rf.out = m.f;
            write_read(m.u, 0, k.c_mix.w, k.c_mix.rho, &rf, 1);
            if (trace) tr(pre(b, "f"), m.f, (size_t)H);
            nr = next_reads(b, want_logits, rd);
            if (!moe) {
                gpu::ffn(k.w1, k.w2, m.f, m.ftmp, m.u2, B, c.act_clamp);
                if (trace) tr(pre(b, "u2"), m.u2, (size_t)H);
                write_read(m.u2, 0, k.c_ffn.w, k.c_ffn.rho, rd, nr);
            } else {
                const int L = c.latent;
                gpu::ffn(k.sw1, k.sw2, m.f, m.ftmp, m.u2, B, c.act_clamp);       // shared expert, queued
                dptr z = m.zg;
                if (cpu && opt_.flush) gpu_flush();                                // let the queued GPU work start now
                if (la_on) lookahead_host(b, m.h_gd.data());
                if (cpu) {
                    lap(PH_QUEUE);
                    if (rk) prov_->finish_y(m.h_gd.data() + c.n_experts, m.h_yc.data());
                    else prov_->finish(m.h_gd.data() + c.n_experts, m.h_zc.data());   // CPU experts overlap with the queued GPU work
                    lap(PH_FINISH);
                    if (rk) gpu::upload(m.ycd, m.h_yc.data(), (size_t)c.top_k * (size_t)L * sizeof(f32));   // sync B
                    else gpu::upload(m.zc, m.h_zc.data(), (size_t)L * sizeof(f32));   // sync B
                    lap(PH_SYNC_B);
                }
                if (rk) {
                    gpu::moe_sum_rmsnorm(m.yg, m.ycd, gmask, m.h_w.data(), c.top_k, k.lnorm, trace ? m.z : 0, m.zn, L, eps);
                    z = m.z;
                } else if (fz) {
                    gpu::add_rmsnorm(n_gpu > 0 ? m.zg : 0, cpu ? m.zc : 0, k.lnorm, trace ? m.z : 0, m.zn, B, L, eps);
                    z = m.z;
                } else {
                    if (cpu) {
                        if (n_gpu > 0) { gpu::axpy2(m.zg, m.zc, m.z, L); z = m.z; }
                        else z = m.zc;
                    }
                    gpu::rmsnorm(z, k.lnorm, m.zn, B, L, eps);
                }
                gpu::mv(k.up, m.zn, m.routed, B);
                if (trace) {
                    tr(pre(b, "z"), z, (size_t)L);
                    tr(pre(b, "routed"), m.routed, (size_t)H);
                    tr(pre(b, "shared"), m.u2, (size_t)H);
                    const std::vector<f32>& a = trace_.f[pre(b, "routed")];
                    const std::vector<f32>& s = trace_.f[pre(b, "shared")];
                    std::vector<f32>& sum = trace_.f[pre(b, "u2")];
                    sum.resize((size_t)H);
                    for (int i = 0; i < H; i++) sum[(size_t)i] = a[(size_t)i] + s[(size_t)i];
                }
                write_read(m.routed, m.u2, k.c_ffn.w, k.c_ffn.rho, rd, nr);
            }
        }
        if (trace) tr(pre(b, "S"), m.S, (size_t)3 * (size_t)H);
    }
    const f32* result = nullptr;
    if (want_logits) {
        if (m.out_split) {
            if (cand_mode && !trace) gpu::split_head_cands(m.out_split, m.h, cand_delta, m.cand_out, opt_.cand_cap);
            else gpu::split_head_mv(m.out_split, m.h, m.logits);
        } else {
            gpu::mv(m.out, m.h, m.logits, B);
            if (cand_mode && !trace)
                gpu::logits_cand(m.logits, c.vocab, cand_delta, m.cand_scr, m.cand_out, opt_.cand_cap);
        }
        if (cand_mode && !trace) {
            // candidate selection on the GPU; the header + the first candidates in one download
            lap(PH_QUEUE);
            const int first = std::min(opt_.cand_cap, 254);       // 16 + 254 * 8 = 2048 bytes
            gpu::download(m.h_cand.data(), m.cand_out, gpu::cand_out_bytes(first));
            const u32 total = m.h_cand[0];
            f32 mx;
            memcpy(&mx, &m.h_cand[1], 4);
            stats_.cand_steps++;
            logits_state_ = 2;
            if (total <= (u32)opt_.cand_cap) {
                if (total > (u32)first)
                    gpu::download(m.h_cand.data() + 4 + 2 * (size_t)first, m.cand_out + 16 + 8 * (dptr)first, 8 * ((size_t)total - (size_t)first));
                for (u32 i = 0; i < total; i++) {
                    m.cand_id[i] = (int)m.h_cand[4 + 2 * (size_t)i];
                    memcpy(&m.cand_val[i], &m.h_cand[5 + 2 * (size_t)i], 4);
                }
                cands_.n = (int)total;
                cands_.max = mx;
                cands_.id = m.cand_id.data();
                cands_.val = m.cand_val.data();
                stats_.cand_total += total;
                stats_.cand_fit++;
            } else {
                cands_ = LogitCands();
                cands_.n = -1;               // too many: step_cands returns nullptr, fetch_logits downloads the row
            }
            lap(PH_LOGITS);
        } else {
            lap(PH_QUEUE);
            gpu::download(m.h_logits.data(), m.logits, (size_t)c.vocab * sizeof(f32));
            lap(PH_LOGITS);
            if (trace) {
                tr("h", m.h, (size_t)H);
                trace_.f["logits"] = m.h_logits;
            }
            result = m.h_logits.data();
            logits_state_ = 1;
        }
        stats_.logit_steps++;
    } else {
        if (opt_.flush) gpu_flush();          // the queued tail runs while the host prepares the next token
        lap(PH_QUEUE);
    }
    stats_.launches += gpu::launch_count() - launches0;
    if (prov_) {
        prov_->end_token();
        lap(PH_END);
    }
    stats_.tokens++;
    pos_ += B;
    if (logits_state_ == 2 && cands_.n < 0) return nullptr;
    return result;
}

// ------------------------------------------------------------------------------------------------ ingestion
// The layer-major pass of src/prefill wired into the engine (engine.h "ingest"; docs/DESIGN.md section 2, the layer-major ingestion pass).
namespace {
// Where the pass finds the routed experts: the provider's VRAM residents (slab slots read in place) and RAM residents
// (converted to canonical bytes on the reader's threads). Asked only between ingest_begin and ingest_end, during which
// the provider guarantees that nothing moves (and the engine that no hand-over happens: Engine::handover dies).
struct IngestSource : prefill::ExpertSource {
    const ExpertProvider* p = nullptr;
    const gpu::ExpertSlab* slab = nullptr;
    bool vram = false, ram = false;
    gpu::dptr device_record(int mo, int e) override {
        if (!vram) return 0;
        const int s = p->ingest_slot(mo, e);
        return s >= 0 ? gpu::slab_slot_ptr(slab, s) : 0;
    }
    bool host_record(int mo, int e) override { return ram && p->ingest_host(mo, e); }
    void host_fill(int mo, int e, u8* dst) override { p->ingest_host_fill(mo, e, dst); }
};
size_t process_commit(size_t* peak = nullptr) {
    PROCESS_MEMORY_COUNTERS pc{};
    pc.cb = sizeof pc;
    if (!K32GetProcessMemoryInfo(GetCurrentProcess(), &pc, sizeof pc)) return 0;
    if (peak) *peak = pc.PeakPagefileUsage;
    return pc.PagefileUsage;
}
double avail_gb() {
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof ms;
    GlobalMemoryStatusEx(&ms);
    return (double)ms.ullAvailPhys / 1073741824.0;
}
double commit_margin_gb() {
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof ms;
    GlobalMemoryStatusEx(&ms);
    return (double)ms.ullAvailPageFile / 1073741824.0;      // commit limit - committed (system-wide)
}
}

int Engine::ingest(const int* ids, int n, const IngestOptions& o, IngestStats* st_out) {
    IngestStats local;
    IngestStats& st = st_out ? *st_out : local;
    st = IngestStats();
    Timer t_all;
    const ModelConfig& c = cfg_;
    Impl& m = *m_;
    st.tokens = n;
    st.slab_before = st.slab_during = st.slab_after = slab_slots();
    st.commit_start = process_commit();
    auto refuse = [&](const std::string& why) {
        st.status = 0;
        st.note = why;
        st.sec = t_all.sec();
        if (opt_.verbose) fprintf(stderr, "ingest: %d tokens NOT ingested by the pass (%s): token steps\n", n, why.c_str());
        return 0;
    };
    if (n < 1 || !ids) return refuse("empty request");
    if (in_ingest_) die("engine: ingest() called from inside a pass");
    if (pos_ + n > opt_.max_ctx) return refuse(strf("%d + %d tokens exceed the context of %d", pos_, n, opt_.max_ctx));
    if (opt_.trace) return refuse("trace mode");
    for (int i = 0; i < n; i++) if (ids[i] < 0 || ids[i] >= c.vocab) die("engine: ingest: token id %d at %d out of range (vocabulary %d)", ids[i], i, c.vocab);
    if (m.has_moe && !prov_) die("engine: no expert provider set (Engine::set_provider)");
    if (o.gemm_order != 0 && o.gemm_order != 1) die("engine: ingest: gemm_order = %d (0 = seq, 1 = mv)", o.gemm_order);
    if (o.bank_sets != 1 && o.bank_sets != 2) die("engine: ingest: bank_sets = %d (1 or 2)", o.bank_sets);
    if (o.seg_max < 1 || o.segment < 0) die("engine: ingest: segment %d / seg_max %d", o.segment, o.seg_max);

    // 1. nothing in flight: the last step's tail, the provider's asynchronous work
    gpu::sync();
    if (prov_) prov_->ingest_begin();
    // 2. caches for the whole prompt now (may hand slab chunks over through the allocation hook; before the plan, since
    //    a hand-over changes what the slab holds, and never inside the pass)
    if (opt_.kv_grow) kv_commit(pos_ + n);
    // 3. the model as the pass sees it: the engine's own device weights and cores
    prefill::ModelRef R;
    R.cfg = &cfg_;
    R.blk.reserve(m.blk.size());
    for (Blk& k : m.blk) {
        prefill::BlockRef r;
        r.spec = k.spec;
        r.c_mix = k.c_mix;
        r.c_ffn = k.c_ffn;
        memcpy(r.r_sc, k.r_sc, sizeof r.r_sc);
        r.g_mix = k.g_mix; r.g_ffn = k.g_ffn; r.g_sc = k.g_sc;
        r.wqkvg = k.wqkvg;
        r.wdb = k.db_fused ? Mat{} : k.wdb;        // fuse_db layout: wdb's rows behind wqkvg's (prefill.h BlockRef)
        r.wo = k.wo;
        r.gdp = k.gdp;
        r.wqkv = k.wqkv; r.idx_wq = k.idx_wq; r.idx_wkw = k.idx_wkw;
        r.att = k.att;
        r.w1 = k.w1; r.w2 = k.w2;
        r.gate_down = k.gate_down; r.up = k.up; r.sw1 = k.sw1; r.sw2 = k.sw2;
        r.lnorm = k.lnorm;
        r.rbias = &k.rbias;
        R.blk.push_back(r);
    }
    memcpy(R.r_out, m.r_out, sizeof R.r_out);
    R.g_out = m.g_out;
    IngestSource src;
    src.p = prov_;
    src.slab = slab_;
    const bool has_src = prov_ && prov_->ingest_source();
    src.vram = has_src && o.src_vram && slab_ != nullptr;
    src.ram = has_src && o.src_ram;
    prefill::Options po;
    po.gemm_order = o.gemm_order;
    po.vram_reserve = opt_.vram_reserve;
    po.bank_sets = o.bank_sets;
    po.host_threads = std::max(1, o.host_threads);
    po.io_inflight = o.io_inflight;
    po.io_buffers = o.io_buffers;
    po.io_run_records = o.io_run_records;
    po.verbose = o.verbose;
    // 4. segment (never the module's automatic one), plan, slab shrink, plan again; smaller segments when it does not fit
    const int seg_max = std::max(1, o.seg_max);
    int T = o.segment > 0 ? std::min(o.segment, n) : n <= seg_max ? n : (n + (n + seg_max - 1) / seg_max - 1) / ((n + seg_max - 1) / seg_max);
    // the GDP prefill kernels are compiled NOW (NVRTC: up to seconds at their first use), not between the
    // plan and the pass's allocations: the free VRAM the plan saw must still be there when the pass allocates.
    for (Blk& k : m.blk) if (k.gdp) gpu::gdp_prefill_variant(k.gdp);
    // Freeing slab chunks until exactly Plan::vram_needed is free and then running the
    // pass, whose allocations are checked against the reserve one by one and DIE when one does not fit, is not safe. The plan is the
    // sum of the requested sizes: the driver rounds every allocation up (measured: 10.6 MB more than planned for a
    // 256-token prompt on the real model, 1-2 MB on the tiny ones), so whenever the chunk granularity (32 slots = 107 MB)
    // left less than that above the plan, the engine died inside the pass ("prefill: the scratch of gdp_prefill /
    // attn_prefill would leave less than the reserve": the second 256-token prompt of a process, every time; about one
    // prompt length in ten). The pass now runs only when vram_margin more than the plan is free (the slab gives it, in
    // whole chunks), which also covers what the desktop takes between the plan and the allocations; else the plan
    // "does not fit" and the caller's token steps take over. tests/t_s2radv T5.
    const size_t margin = o.vram_margin;
    auto fits_now = [&](const prefill::Plan& q) { return q.fits && gpu::mem_free() >= q.vram_needed + margin; };
    // host memory the pass may take: the pinned reader ring and staging (Plan::pinned) + per-token routing tables
    // (router logits [T][E], ids / weights [T][K]) + the routing kept for the route hook
    auto host_need = [&](const prefill::Plan& q) {
        return q.pinned + (size_t)q.segment * ((size_t)c.n_experts * 4 + (size_t)c.top_k * 8) +
               (o.h_out ? (size_t)n * (size_t)c.dim * sizeof(f32) : 0) +
               (hook_ ? (size_t)n * (size_t)c.n_moe * (size_t)(c.top_k + 1) * 4 : 0) +
               ((size_t)64 << 20);
    };
    prefill::Plan p;
    std::unique_ptr<prefill::Prefill> pf;
    bool fits = false, ram_checked = false;
    for (;;) {
        po.segment = T;
        pf.reset(new prefill::Prefill(ck_, R, &src, po));
        p = pf->plan(n, pos_);
        if (!ram_checked) {
            // the physical-memory part of the host check BEFORE the slab is shrunk for the pass: checked only after ensure_free, a
            // machine short of RAM would pay a slab shrink (hundreds of experts moved out), a regrow and a token-by-token
            // refill for every long prompt, to feed it by token steps anyway
            ram_checked = true;
            const double need0 = (double)host_need(p) / 1073741824.0, av = avail_gb();
            if (av - need0 < o.host_keep_ram_gb) {
                st.host_planned = host_need(p);
                st.ram_avail_gb = av;
                if (prov_) prov_->ingest_end(nullptr, 0, nullptr, 0);
                st.slab_after = slab_slots();
                return refuse(strf("host memory: the pass needs %.2f GB, %.2f GB of RAM available (keeps %.1f GB); the slab was not touched", need0, av, o.host_keep_ram_gb));
            }
        }
        if (!fits_now(p)) {
            ensure_free(p.vram_needed + margin);
            p = pf->plan(n, pos_);
        }
        fits = fits_now(p);
        if (fits) break;
        if (po.bank_sets == 2) { po.bank_sets = 1; continue; }
        if (T <= 2048) break;
        T = std::max(2048, T / 2);
    }
    st.vram_needed = p.vram_needed;
    st.segment = p.segment;
    st.segments = p.n_segments;
    st.bank_sets = p.bank_sets;
    st.slab_during = slab_slots();
    if (!fits) {
        regrow_slab();
        if (prov_) prov_->ingest_end(nullptr, 0, nullptr, 0);
        st.slab_after = slab_slots();
        return refuse(strf("the plan does not fit: %.0f MB of free VRAM needed (+ %.0f MB of margin), %.0f MB free with the slab at %d slots", p.vram_needed / 1048576.0,
                           margin / 1048576.0, gpu::mem_free() / 1048576.0, slab_slots()));
    }
    // the host memory again, with the final plan, checked against what is available NOW (the watchdog stops a process
    // when less than 1.5 GB of RAM or 2 GB of commit is left); the commit part only here: the slab shrink released commit
    st.host_planned = host_need(p);
    st.ram_avail_gb = avail_gb();
    const double need_gb = (double)st.host_planned / 1073741824.0;
    if (st.ram_avail_gb - need_gb < o.host_keep_ram_gb || commit_margin_gb() - need_gb < o.host_keep_commit_gb) {
        regrow_slab();
        if (prov_) prov_->ingest_end(nullptr, 0, nullptr, 0);
        st.slab_after = slab_slots();
        return refuse(strf("host memory: the pass needs %.2f GB, %.2f GB of RAM available and %.2f GB of commit left (keeps %.1f / %.1f GB)", need_gb,
                           st.ram_avail_gb, commit_margin_gb(), o.host_keep_ram_gb, o.host_keep_commit_gb));
    }
    st.commit_before = process_commit();
    st.commit_peak = st.commit_before;
    st.ram_avail_min_gb = st.ram_avail_gb;
    st.sec_prepare = t_all.sec();

    // 5. the pass
    const int recent = prov_ ? std::max(0, std::min(n, prov_->ingest_recent_tokens())) : 0;
    const size_t nm = (size_t)std::max(c.n_moe, 1) * (size_t)c.n_experts;
    std::vector<u32> cnt_old(nm, 0), cnt_new(nm, 0);
    std::vector<i32> routes;                     // [n][n_moe][1 + K] for the route hook (token-major afterwards)
    int n_moe_run = 0;
    for (int b = 0; b < n_run_; b++) n_moe_run += m.blk[(size_t)b].spec.ffn == 'E';
    if (hook_) routes.assign((size_t)n * (size_t)std::max(n_moe_run, 1) * (size_t)(1 + c.top_k), 0);
    std::vector<int> moe_idx((size_t)n_run_, -1);           // block -> index among the MoE blocks run
    for (int b = 0, i = 0; b < n_run_; b++) if (m.blk[(size_t)b].spec.ffn == 'E') moe_idx[(size_t)b] = i++;
    prefill::Request rq;
    rq.ids = ids;
    rq.n = n;
    rq.pos0 = pos_;
    std::vector<int> h_rows;
    if (o.h_out) {
        h_rows.resize((size_t)n);
        for (int i = 0; i < n; i++) h_rows[(size_t)i] = i;
        o.h_out->resize((size_t)n * (size_t)c.dim);
        rq.h_rows = h_rows.data();
        rq.n_h = n;
        rq.h_out = o.h_out->data();
    }
    rq.on_route = [&](int block, int t0, int nt, const i32* rid) {
        const int K = c.top_k, E = c.n_experts;
        const size_t base = (size_t)m.blk[(size_t)block].spec.moe_ord * (size_t)E;
        for (int i = 0; i < nt; i++) {
            std::vector<u32>& cn = t0 + i >= n - recent ? cnt_new : cnt_old;
            for (int j = 0; j < K; j++) cn[base + (size_t)rid[(size_t)i * K + j]]++;
            if (!routes.empty()) {
                i32* r = routes.data() + ((size_t)(t0 + i) * (size_t)n_moe_run + (size_t)moe_idx[(size_t)block]) * (size_t)(1 + K);
                r[0] = block;
                memcpy(r + 1, rid + (size_t)i * K, (size_t)K * 4);
            }
        }
    };
    bool user_cancel = false;
    Timer t_cancel;
    rq.cancel = [&]() {
        const size_t cm = process_commit();
        st.commit_peak = std::max(st.commit_peak, cm);
        st.ram_avail_min_gb = std::min(st.ram_avail_min_gb, avail_gb());
        if (!user_cancel && o.cancel && o.cancel()) { user_cancel = true; t_cancel.reset(); }
        return user_cancel;
    };
    prefill::Stats ps;
    in_ingest_ = true;
    Timer t_pass;
    pf->run(rq, &ps);
    st.sec_pass = t_pass.sec();
    in_ingest_ = false;
    st.commit_after = process_commit();
    st.commit_peak = std::max(st.commit_peak, st.commit_after);
    st.ram_avail_min_gb = std::min(st.ram_avail_min_gb, avail_gb());
    st.bytes_read = ps.bytes_read;
    st.rec_ssd = ps.records_read;
    st.rec_ram = ps.records_host;
    st.rec_vram = ps.records_resident;
    st.sec_wait_reads = ps.sec_wait_reads;
    st.sec_decode = ps.sec_decode;
    st.sec_route = ps.sec_route_host;
    st.sec_host = ps.sec_host;
    st.sec_gpu_idle_reads = ps.sec_gpu_idle_reads;
    st.vram_min_free = ps.vram_min_free;
    st.segments = ps.segments;
    st.segment = ps.segment;
    st.bank_sets = ps.bank_sets;
    Timer t_after;
    if (ps.cancelled) {
        // the cores hold an undefined intermediate state (some blocks saw more tokens than others): start over
        reset_state();
        logits_state_ = 0;
        if (opt_.kv_reserve > 0) kv_commit(opt_.kv_reserve);
        regrow_slab();
        if (prov_) { prov_->ingest_end(nullptr, 0, nullptr, 0); prov_->sequence_reset(); }
        st.status = -1;
        st.note = "cancelled";
        st.slab_after = slab_slots();
        st.sec_after = t_after.sec();
        st.sec = t_all.sec();
        st.sec_cancel = t_cancel.sec();
        if (opt_.verbose) fprintf(stderr, "ingest: cancelled after %.2f s of the pass; the sequence was reset (%.0f ms from the cancel to the return)\n", st.sec_pass,
                                  st.sec_cancel * 1e3);
        return -1;
    }
    pos_ += n;
    logits_state_ = 0;
    // 6. the slab grows back (empty slots), the provider sees the prompt's routing and refills them
    regrow_slab();
    if (prov_) prov_->ingest_end(cnt_old.data(), n - recent, cnt_new.data(), recent);
    if (hook_)
        for (int t = 0; t < n; t++)
            for (int i = 0; i < n_moe_run; i++) {
                i32* r = routes.data() + ((size_t)t * (size_t)n_moe_run + (size_t)i) * (size_t)(1 + c.top_k);
                hook_(r[0], nullptr, r + 1, nullptr);
            }
    st.slab_after = slab_slots();
    st.sec_after = t_after.sec();
    st.sec = t_all.sec();
    st.status = 1;
    if (opt_.verbose)
        fprintf(stderr, "ingest: %d tokens in %.2f s (%.0f tokens/s; pass %.2f s, prepare %.2f s, after %.2f s); %d segment(s) of %d, %d bank set(s); experts: "
                        "%llu read in VRAM, %llu from RAM, %llu from the SSD (%.2f GB, %.2f s waiting, GPU idle %.2f s); decode %.2f s, host routing %.2f s, RAM conversions %.2f s (sum "
                "over runs); slab %d -> %d -> %d slots; %.2f GB VRAM free at least\n",
                n, st.sec, n / std::max(1e-9, st.sec), st.sec_pass, st.sec_prepare, st.sec_after, st.segments, st.segment, st.bank_sets,
                (unsigned long long)st.rec_vram, (unsigned long long)st.rec_ram, (unsigned long long)st.rec_ssd, st.bytes_read / 1e9, st.sec_wait_reads,
                st.sec_gpu_idle_reads, st.sec_decode, st.sec_route, st.sec_host, st.slab_before, st.slab_during, st.slab_after, st.vram_min_free / 1e9);
    return n;
}

} // namespace nc
