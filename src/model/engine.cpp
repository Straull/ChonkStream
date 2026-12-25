// engine.cpp — trunk orchestration (see engine.h). The schedule of step() is DESIGN.md §2 / spec 02 §7.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>

#include "engine.h"
#include <functional>
#include "mtpdraft.h"
#include "routepred.h"
#include "sigmoid_approx.h"

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <memory>
#include <stdexcept>
#include <unordered_map>

#include "../gpu/attn.h"
#include "../gpu/gdp.h"
#include "../gpu/graph.h"
#include "../gpu/head2.h"
#include "../gpu/headdraft.h"
#include "../gpu/linear.h"
#include "../gpu/mix11.h"
#include "../gpu/small.h"
#include "../gpu/vram.h"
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
    gpu::graph_cut();
    if (q) q(nullptr);
}

// ------------------------------------------------------------------------------------------------ doorbell: the wait
// wait_flag for the readback of a MoE block queued behind a doorbell gate (EngineOptions::bell): also returns, with
// false, when the gate wrote "given up" (2 g + 1) into its host-mapped result word, since the readback behind it then
// does nothing and its flag never arrives. Same escalation as wait_flag; dies only when neither word arrives once the
// GPU queue is empty.
static bool wait_flag_bell(const volatile u32* flag, u32 seq, const volatile u32* res, u32 g);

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
static const int kMtpRows = 4096;          // rows of the vocabulary a guess of the MTP head may keep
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
static void route_weights(const f32* logits, const int* ids, int k, f32 routed_scale, f32* w) {
    f32 sum = 0.0f;
    for (int i = 0; i < k; i++) { w[i] = sigmoidf(logits[ids[i]]); sum = sum + w[i]; }
    for (int i = 0; i < k; i++) w[i] = (w[i] / sum) * routed_scale;
}
// The k largest keys in one pass: the key of expert e enters behind every key that is not smaller, so among equal keys
// the lower index comes first, as in the k passes of route_topk. Entries arrive in ascending e.
struct TopK {
    f32 v[32];
    int m = 0, k;
    int* ids;
    TopK(int k_, int* ids_) : k(k_), ids(ids_) {}
    bool full() const { return m == k; }
    void add(f32 x, int e) {
        if (m == k && !(x > v[k - 1])) return;
        int j = m < k ? m++ : k - 1;
        for (; j > 0 && x > v[j - 1]; j--) { v[j] = v[j - 1]; ids[j] = ids[j - 1]; }
        v[j] = x;
        ids[j] = e;
    }
};
// The same ids as route_topk's k passes, without computing every key exactly (score space only). Each approximate key is
// within E of the exact one: the bound of sigmoid8 plus the rounding of the two sums (2^-24 of a sum each). With t = the
// k-th largest approximate key, k experts have an exact key >= t - E, and an expert whose approximate key is below
// t - 2 E has an exact key below t - E: it is not among the top k. The exact keys of the others decide.
// false (nothing decided): a NaN or infinite value is present; the caller takes the k passes.
static bool route_prefilter(const f32* logits, const f32* bias, int n, int k, int* ids) {
    alignas(32) thread_local f32 ap[4096];
    const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    __m256 mx = _mm256_setzero_ps(), bad = _mm256_setzero_ps();
    for (int e = 0; e < n; e += 8) {
        const __m256 x = _mm256_loadu_ps(logits + e);
        __m256 s = sigmoid8(x);
        if (bias) s = _mm256_add_ps(s, _mm256_loadu_ps(bias + e));
        _mm256_store_ps(ap + e, s);
        bad = _mm256_or_ps(bad, _mm256_or_ps(_mm256_cmp_ps(x, x, _CMP_UNORD_Q), _mm256_cmp_ps(s, s, _CMP_UNORD_Q)));
        mx = _mm256_max_ps(mx, _mm256_and_ps(s, absm));
    }
    alignas(32) f32 mv[8];
    _mm256_store_ps(mv, mx);
    f32 M = 0.0f;
    for (f32 v : mv) M = std::max(M, v);
    if (_mm256_movemask_ps(bad) || !(M < 1e6f)) return false;
    TopK a(k, ids);
    int e0 = 0;
    for (; e0 < n && !a.full(); e0 += 8) for (int i = 0; i < 8; i++) a.add(ap[e0 + i], e0 + i);
    for (int e = e0; e < n; e += 8) {
        u32 b = (u32)_mm256_movemask_ps(_mm256_cmp_ps(_mm256_load_ps(ap + e), _mm256_set1_ps(a.v[k - 1]), _CMP_GT_OQ));
        for (; b; b &= b - 1) { const int i = e + (int)_tzcnt_u32(b); a.add(ap[i], i); }
    }
    const f32 E = kSigmoidApproxErr + 1.3e-7f * M;
    const f32 lim = a.v[k - 1] - 2.5f * E;                // 2.5, not 2: covers the rounding of this line
    TopK x(k, ids);
    for (int e = 0; e < n; e += 8) {
        u32 b = (u32)_mm256_movemask_ps(_mm256_cmp_ps(_mm256_load_ps(ap + e), _mm256_set1_ps(lim), _CMP_GE_OQ));
        for (; b; b &= b - 1) { const int i = e + (int)_tzcnt_u32(b); x.add(sigmoidf(logits[i]) + (bias ? bias[i] : 0.0f), i); }
    }
    return x.full();
}
void route_topk(const f32* logits, const f32* bias, int n, int k, f32 routed_scale, bool score_space, int* ids, f32* w, f32* keys_out, bool prefilter) {
    if (k < 1 || k > n) die("route_topk: k = %d outside 1..%d", k, n);
    if (prefilter && score_space && !keys_out && k <= 32 && n % 8 == 0 && n <= 4096 && route_prefilter(logits, bias, n, k, ids)) {
        route_weights(logits, ids, k, routed_scale, w);
        return;
    }
    thread_local std::vector<f32> key;
    key.resize((size_t)n);
    for (int e = 0; e < n; e++) {
        f32 v = (score_space ? sigmoidf(logits[e]) : logits[e]) + (bias ? bias[e] : 0.0f);
        if (v != v) v = INFINITY;
        key[(size_t)e] = v;
    }
    if (keys_out) memcpy(keys_out, key.data(), (size_t)n * sizeof(f32));
    // the k largest keys, descending, the first index on ties: one pass, a sorted list of the best so far (no NaN here)
    int have = 0;
    for (int e = 0; e < n; e++) {
        const f32 v = key[(size_t)e];
        if (have == k && !(v > key[(size_t)ids[k - 1]])) continue;
        int i = have < k ? have++ : k - 1;
        for (; i > 0 && v > key[(size_t)ids[i - 1]]; i--) ids[i] = ids[i - 1];
        ids[i] = e;
    }
    route_weights(logits, ids, k, routed_scale, w);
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

std::string spec_line(const EngineStats::MtpStats& m, const EngineStats::SpecStats& s) {
    auto av = [](double x, u64 n) { return n ? x / (double)n : 0.0; };
    auto places = [](const u64* v) { return strf("%llu %llu %llu %llu, %llu", (unsigned long long)v[0], (unsigned long long)v[1], (unsigned long long)v[2], (unsigned long long)v[3], (unsigned long long)v[4]); };
    const u64 k = s.n_kept(), d = s.n_dropped();
    return strf("%llu guesses (%llu queued ahead, %llu of these in vain) and %llu times none (%.0f us each), %.3f right; steps with one token %llu (%.2f ms), with two: kept %llu (%.2f ms), taken back %llu (%.2f ms), so %.3f right; by place kept (%s) "
                "taken back (%s); %llu pauses, %llu tokens in them",
                (unsigned long long)m.drafts, (unsigned long long)m.ahead, (unsigned long long)m.lost, (unsigned long long)m.none, av(1e6 * m.sec, m.drafts + m.none), av((double)s.right, s.seen), (unsigned long long)s.single, av(s.ms_single, s.single), (unsigned long long)k,
                av(s.ms_kept, k), (unsigned long long)d, av(s.ms_dropped, d), av((double)k, k + d), places(s.kept).c_str(), places(s.dropped).c_str(), (unsigned long long)s.pauses,
                (unsigned long long)s.paused);
}
std::string spec_phases(const EngineStats::SpecStats& s) {
    static const char* const names[PH_COUNT] = {"embed", "queue", "sync_a", "routing", "lookahead", "cpu_experts", "sync_b", "logits", "end"};
    const u64 n[3] = {s.single, s.n_kept(), s.n_dropped()};
    auto av = [&](double x, int k) { return n[k] ? x / (double)n[k] : 0.0; };
    std::string l = strf("ms per step, one token / two kept / two taken back: SSD loads %.2f / %.2f + %.2f / %.2f + %.2f", av((double)s.by[0].loads, 0), av((double)(s.by[1].loads - s.by[1].loads1), 1),
                         av((double)s.by[1].loads1, 1), av((double)(s.by[2].loads - s.by[2].loads1), 2), av((double)s.by[2].loads1, 2));
    for (int p = 0; p < PH_COUNT; p++)
        if (s.by[0].sec[p] + s.by[1].sec[p] > 0) l += strf(", %s %.3f / %.3f / %.3f", names[p], av(1e3 * s.by[0].sec[p], 0), av(1e3 * s.by[1].sec[p], 1), av(1e3 * s.by[2].sec[p], 2));
    return l;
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
    if (s.ffn1) {   // device counters since the last reset_stats (downloads: synchronises)
        const gpu::FfnColsStats fs = gpu::ffn_cols_stats();
        if (fs.wait_errors) die("engine: single-launch FFN: %llu bounded waits expired (results invalid)", (unsigned long long)fs.wait_errors);
        u64 rd = 0, tot = 0;
        std::string per;
        for (size_t b = 0; b * 2 + 1 < fs.slots.size(); b++) {
            const u64 r = fs.slots[b * 2], t = fs.slots[b * 2 + 1];
            if (!t) continue;
            rd += r; tot += t;
            per += strf(" b%zu %.0f", b, 100.0 * (double)r / (double)t);
        }
        fprintf(f, "  single-launch FFN (column-stored W2): %.1f%% of the hidden units read (%% per block:%s)\n", tot ? 100.0 * (double)rd / (double)tot : 0.0, per.c_str());
    }
    if (s.cand_steps)
        fprintf(f, "  GPU sampling candidates: %llu steps, %.1f candidates per step when they fit, %llu needed the whole row\n", (unsigned long long)s.cand_steps,
                (double)s.cand_total / (double)std::max<u64>(1, s.cand_fit), (unsigned long long)s.cand_full);
    if (s.h2_steps || s.h2_skipped)
        fprintf(f, "  two-pass head: %llu steps, %.1f rows re-scored per step, %llu full passes (%llu over capacity, %llu void), %llu verified, %llu skipped\n",
                (unsigned long long)s.h2_steps, (double)s.h2_rows / (double)std::max<u64>(1, s.h2_steps - s.h2_full_cap - s.h2_full_flag),
                (unsigned long long)(s.h2_full_cap + s.h2_full_flag), (unsigned long long)s.h2_full_cap, (unsigned long long)s.h2_full_flag,
                (unsigned long long)s.h2_verified, (unsigned long long)s.h2_skipped);
    if (s.dh.steps || s.dh.skipped || s.dh.wide)
        fprintf(f, "  draft head: %llu steps drafted (%.0f rows scored per step, %llu narrower selections), %llu with too many rows, %llu skipped; %llu certified "
                "passes (%llu pieces during SSD waits, %llu at the end of a window, %llu whole rows); %llu wrong drafts, %llu returns, %llu steps repeated\n",
                (unsigned long long)s.dh.steps, (double)s.dh.rows / (double)std::max<u64>(1, s.dh.steps), (unsigned long long)s.dh.retries,
                (unsigned long long)s.dh.wide, (unsigned long long)s.dh.skipped, (unsigned long long)s.dh.passes, (unsigned long long)s.dh.at_gate,
                (unsigned long long)s.dh.at_end, (unsigned long long)s.dh.full, (unsigned long long)s.dh.wrong, (unsigned long long)s.dh.restores,
                (unsigned long long)s.dh.replayed);
    if (s.spec.seen) fprintf(f, "  mtp: %s\n", (spec_line(s.mtp, s.spec) + "\n  mtp: " + spec_phases(s.spec)).c_str());
    if (s.pair.steps)
        fprintf(f, "  two tokens per step: %llu steps, second token kept %llu times, taken back %llu times\n", (unsigned long long)s.pair.steps,
                (unsigned long long)s.pair.kept, (unsigned long long)s.pair.dropped);
    if (s.attn_calls)
        fprintf(f, "  attention blocks (time_attn, synchronised): %.3f ms per token in %.1f attention mixers (projections + core + wo), of which "
                "attn_step %.3f ms\n", s.attn_mixer_sec * 1e3 / n, (double)s.attn_calls / n, s.attn_core_sec * 1e3 / n);
    if (s.gap.blocks) {
        const EngineStats::GapStats& g = s.gap;
        const double nb = (double)g.blocks, nl = (double)std::max<u64>(1, g.late), no = (double)std::max<u64>(1, g.blocks - g.late);
        fprintf(f, "  gap probe: %.2f MoE blocks with CPU work per token, %.2f late (the GPU done before provider.finish returned); per token: GPU idle "
                "before the post-expert kernels %.1f us (late blocks %.1f, on time %.1f), post-expert kernels %.1f us, GPU idle after them %.1f us; "
                "host delay finish -> submission %.1f us per token\n", nb / n, (double)g.late / n, g.idle_before_us / n, g.idle_before_late_us / n,
                (g.idle_before_us - g.idle_before_late_us) / n, g.post_us / n, g.idle_after_us / n, g.host_delay_us / n);
        fprintf(f, "  gap probe per block: idle before %.1f us (late %.1f, on time %.1f), post-expert %.1f us, idle after %.1f us, host delay %.1f us "
                "(late %.1f, on time %.1f); idle before < 5 / 10 / 20 / 50 / 200 / >= 200 us: %llu %llu %llu %llu %llu %llu\n", g.idle_before_us / nb,
                g.idle_before_late_us / nl, (g.idle_before_us - g.idle_before_late_us) / no, g.post_us / nb, g.idle_after_us / nb, g.host_delay_us / nb,
                g.host_delay_late_us / nl, (g.host_delay_us - g.host_delay_late_us) / no, (unsigned long long)g.hist[0], (unsigned long long)g.hist[1],
                (unsigned long long)g.hist[2], (unsigned long long)g.hist[3], (unsigned long long)g.hist[4], (unsigned long long)g.hist[5]);
        auto av = [](double s, u64 k) { return k ? s / (double)k : 0.0; };
        fprintf(f, "  gap probe: host time per submission: before the router wait %.1f us (%.1f per token), after the GPU experts %.1f us (%.1f per "
                "token), early flush %.1f us (%.1f per token)\n", av(g.flush_wait_us, g.n_flush_wait), (double)g.n_flush_wait / n,
                av(g.flush_experts_us, g.n_flush_experts), (double)g.n_flush_experts / n, av(g.flush_early_us, g.n_flush_early), (double)g.n_flush_early / n);
    }
    if (s.bell.gates) {
        const EngineStats::BellStats& b = s.bell;
        const double ng = (double)b.gates;
        fprintf(f, "  doorbell: %.2f gated MoE blocks per token, %llu gave up (time limit; queued again without the gate), GPU wait for the doorbell "
                "%.1f us per token (< 2 / 5 / 20 / 50 / 200 / 1000 / >= 1000 us: %llu %llu %llu %llu %llu %llu %llu); host per gate: queueing %.1f us, "
                "finish -> doorbell %.2f us%s\n", ng / n, (unsigned long long)b.given_up, b.spin_us / n, (unsigned long long)b.hist[0],
                (unsigned long long)b.hist[1], (unsigned long long)b.hist[2], (unsigned long long)b.hist[3], (unsigned long long)b.hist[4],
                (unsigned long long)b.hist[5], (unsigned long long)b.hist[6], b.queue_us / ng, b.release_us / ng,
                b.faults ? strf("; %llu injected faults", (unsigned long long)b.faults).c_str() : "");
        if (b.chained)
            fprintf(f, "  gates queued ahead: %.2f per token in %.2f graphs, given up %llu times for an expert that needed a launch of its own\n", (double)b.chained / n,
                    (double)b.chains / n, (unsigned long long)b.cut);
    }
    if (s.tail.blocks) {
        const EngineStats::TailStats& t = s.tail;
        fprintf(f, "  experts beside the mixer: %.2f MoE blocks per token with %.2f experts, %.2f more experts queued after the routing (%.2f blocks), "
                "%llu lists too late (queued again), host waited %.1f us per token\n", (double)t.blocks / n, (double)t.pairs / n, (double)t.late_pairs / n,
                (double)t.late_blocks / n, (unsigned long long)t.given_up, t.wait_us / n);
    }
    {
        const gpu::GraphStats g = gpu::graph_stats();
        if (g.launched)
            fprintf(f, "  graphs since the start: %llu built in %.1f ms, launched %llu times with %.1f kernels each, %.2f of them with new arguments; %llu kernels held and launched alone; %d exist (about %.0f MB); %.0f MB of VRAM free\n",
                    (unsigned long long)g.built, g.build_ms, (unsigned long long)g.launched, (double)g.nodes / (double)g.launched, (double)g.updated / (double)g.launched,
                    (unsigned long long)g.single, g.exist, g.bytes / 1048576.0, gpu::mem_free() / 1048576.0);
    }
    if (s.early_cpu)
        fprintf(f, "  early start of the CPU experts: %.2f MoE blocks per token (helpers started right after the routing)\n", (double)s.early_cpu / n);
    print_lookahead(f, s);
}

static bool wait_flag_bell(const volatile u32* flag, u32 seq, const volatile u32* res, u32 g) {
    const u32 gave_up = 2u * g + 1u;
    Timer t;
    double next_query = kWaitQuery;
    for (u64 n = 1;; n++) {
        if (*flag == seq) { std::atomic_thread_fence(std::memory_order_acquire); return true; }
        if (*res == gave_up) { std::atomic_thread_fence(std::memory_order_acquire); return false; }
        if ((n & 1023) == 0) {
            const double s = t.sec();
            if (s > kWaitBlock) {
                gpu::sync();
                std::atomic_thread_fence(std::memory_order_acquire);
                if (*flag == seq) return true;
                if (*res == gave_up) return false;
                die("engine: doorbell: neither the router readback (flag %u, expected %u) nor the gate's outcome (%u, gate %u) arrived although the GPU "
                    "queue is empty", *flag, seq, *res, g);
            }
            if (s > next_query) { (void)gpu::stream_done(nullptr); next_query = s + 0.001; }
        }
        _mm_pause();
    }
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
    dptr hint = 0;                     // the same rows in 4 bits (gpu::hint_mv), part of Impl::hints
    int late_tgt = -1;                 // EngineOptions::late_lookahead: the next MoE block of the step, -1 = none
    int la_tgt[2] = {-1, -1};          // block index of the next / second next MoE block, -1 = none (dense: [1] >= 0 implies [0] >= 0)
};

// the k-th largest of n values, 1 <= k <= 64
static f32 kth_largest(const f32* v, int n, int k) {
    f32 top[64];
    int m = 0;
    for (int i = 0; i < n; i++) {
        if (m == k && !(v[i] > top[k - 1])) continue;
        int j = m < k ? m++ : k - 1;
        for (; j > 0 && v[i] > top[j - 1]; j--) top[j] = top[j - 1];
        top[j] = v[i];
    }
    return top[m - 1];
}

// The lookahead targets of every MoE block: the next MoE block(s) of the step; with wrap, the last MoE block(s) go on
// with the first MoE block(s), whose routing is the NEXT token's (EngineOptions::lookahead_wrap). skip: the nearest
// `skip` MoE blocks are left out (EngineOptions::lookahead_skip).
template <class B>
static void la_targets(std::vector<B>& blk, int n_run, int depth, bool wrap, int skip) {
    for (int b = 0; b < n_run; b++) {
        B& k = blk[(size_t)b];
        k.la_tgt[0] = k.la_tgt[1] = -1;
        if (k.spec.ffn != 'E') continue;
        int nt = -skip;
        auto add = [&](int t) {
            if (blk[(size_t)t].spec.ffn != 'E') return;
            if (nt >= 0) k.la_tgt[nt] = t;
            nt++;
        };
        for (int t = b + 1; t < n_run && nt < depth; t++) add(t);
        for (int t = 0; wrap && t < b && nt < depth; t++) add(t);
    }
}

struct Engine::Impl {
    std::vector<Blk> blk;
    f32 r_out[3] = {0, 0, 0};
    dptr g_out = 0;
    Mat out{};
    // device scratch (one row per token of a step: EngineOptions::max_rows, two_rows)
    dptr hcur = 0;                     // the hidden state the head works on: a row of h
    int rows = 1;                      // rows of every step buffer
    dptr hout = 0;                     // where the step in progress writes its final hidden states: h, or the MTP head's ring
    // EngineOptions::mtp
    std::unique_ptr<MtpDraft> mtp;
    MtpDraft* mt = nullptr;            // the same while it is in use (Engine::set_mtp)
    dptr mt_xs = 0, mt_hn = 0;         // draft_prepare's copy of the state and its norm (not used)
    u32* mt_out_h = nullptr; dptr mt_out_d = 0;    // host-mapped candidate record, and its flag behind it
    volatile u32* mt_flag_h = nullptr; dptr mt_flag_d = 0;
    dptr mt_z = 0, mt_scr = 0;         // the guess's own scores and selection scratch: the output head's may still be needed
    volatile u32* mt_bell_h = nullptr; dptr mt_bell_d = 0;       // {doorbell, the gate's outcome}, on a cache line of its own
    u32 mt_gate = 0;                   // the last gate queued
    int mt_armed = -1;                 // position of the token it waits for, -1: none
    f32 mt_armed_delta = 0;
    u32 mt_seq = 0;
    std::vector<int> mt_id;
    std::vector<f32> mt_val, mt_emb;
    int mt_emb_tok = -1;               // token whose embedding is in mt_emb
    dptr emb = 0, S = 0, x = 0, xs = 0, f = 0, u = 0, u2 = 0, xn = 0, h = 0, logits = 0;
    dptr gd = 0, zg = 0, zc = 0, z = 0, zn = 0, routed = 0, ftmp = 0;
    dptr qkvg = 0, db = 0, y = 0, qkv = 0, ikw = 0, iq = 0, o = 0;
    // host
    std::vector<f32> h_emb, h_gd, h_zc, h_logits, h_w;
    // EngineOptions::emb_cache: BF16 rows of the first emb_low_n token ids, and of the other tokens met so far
    std::vector<u16> emb_low;
    int emb_low_n = 0;
    std::unordered_map<int, std::vector<u16>> emb_seen;
    void embedding(const Checkpoint& ck, int token, int rows, f32* dst) {
        const int H = ck.cfg.dim;
        const u16* r = nullptr;
        if (rows > 0) {
            const int n = std::min(rows, ck.cfg.vocab);
            if (emb_low_n < n) { emb_low.resize((size_t)n * (size_t)H); read_embedding_rows(ck, 0, n, emb_low.data()); emb_low_n = n; }
            if (token >= 0 && token < emb_low_n) r = emb_low.data() + (size_t)token * (size_t)H;
            else {
                auto it = emb_seen.find(token);
                if (it == emb_seen.end() && (int)emb_seen.size() < std::min(rows, 5120)) {
                    std::vector<u16> v((size_t)H);
                    read_embedding_rows(ck, token, 1, v.data());
                    it = emb_seen.emplace(token, std::move(v)).first;
                }
                if (it != emb_seen.end()) r = it->second.data();
            }
        }
        if (!r) { read_embedding(ck, token, dst); return; }
        for (int k = 0; k < H; k++) dst[k] = bf16_to_f32(r[k]);
    }
    // EngineOptions::mix0_cache: the large product of block 0's mixer by token id, the kernel's own output, in host-mapped memory
    struct Mix0 {
        int n = 0, built = 0, R = 0;                // entries in use / allocated, floats of one
        f32* h = nullptr;
        dptr d = 0;
        std::unordered_map<int, int> at;            // token id -> entry
        std::vector<int> id;                        // [entry] token id, -1: empty
        std::vector<u64> used;
        u64 clock = 0;
        dptr entry(int i) const { return d + (dptr)((size_t)i * (size_t)R * sizeof(f32)); }
        // the entry of a token; *hit = false: the least recently used one, now the token's, to be written
        int find(int token, bool* hit) {
            const auto it = at.find(token);
            *hit = it != at.end();
            int e = *hit ? it->second : 0;
            if (!*hit) {
                for (int i = 1; i < n; i++) if (used[(size_t)i] < used[(size_t)e]) e = i;
                if (id[(size_t)e] >= 0) at.erase(id[(size_t)e]);
                id[(size_t)e] = token;
                at[token] = e;
            }
            used[(size_t)e] = ++clock;
            return e;
        }
        void resize(int want) {
            n = std::min(std::max(want, 0), built);
            at.clear();
            id.assign((size_t)n, -1);
            used.assign((size_t)n, 0);
        }
    } mix0;
    std::vector<int> h_ids, g_slots;
    std::vector<f32> g_weights;
    std::chrono::steady_clock::time_point t_last;
    std::unique_ptr<RoutePred> guess;  // EngineOptions::warm_guess: null without a map
    bool pair_guessed = false;         // the last step had two rows and told `guess` the routing of both
    // routing lookahead
    dptr xla[2] = {0, 0};              // shortcut reads of the current streams with the target blocks' constants
    size_t la_off = 0;                 // offset (floats) of the predicted logits inside gd / h_gd
    std::vector<f32> la_key[2];        // [n_run][n_experts] predicted keys per target block, per depth
    std::vector<u64> la_stamp[2];      // [n_run] step in which la_key[d][block] was written
    u64 stamp = 0;
    std::vector<int> la_ids;
    std::vector<int> la_ids2;                       // two tokens per step: the second row's prediction, and both merged
    std::vector<f32> la_key1;
    bool la2_follows = true;                        // EngineOptions::lookahead2 was not given (< 0) at construction
    int la2_built = 0;                              // lookahead2 as resolved at construction (Engine::set_lookahead_p)
    std::vector<f32> la_tmp;
    int la_folded = -1;                // (fuse) block whose lookahead read was already done by the previous stream write
    bool fold = false;                 // this step folds the lookahead reads into the previous write (fuse && lookahead on)
    bool la_step = false;              // the lookahead runs in this step
    // schedule D: host-mapped buffers (alloc_mapped, not write-combined)
    f32* gd_h = nullptr; dptr gd_d = 0;            // router logits + latent (+ predicted logits), written by to_host
    u32* flag_h = nullptr; dptr flag_d = 0;        // completion flag of to_host
    u32* flag2_h = nullptr; dptr flag2_d = 0;      // ... of the predicted logits (EngineOptions::lookahead_split; same page)
    u32 la_seq = 0;                                // the seq their readback will carry, 0 = none pending
    u32 seq = 0;
    f32* zc_h = nullptr; dptr zc_d = 0;            // z_cpu, one row of `latent` floats per MoE ordinal
    f32* emb_h = nullptr; dptr emb_d = 0;          // the embedding row (read by streams_init(_read) from host memory)
    // rank-order sum: the GPU experts' rows (device), the CPU experts' rows (host-mapped, one [K][L] block per
    // MoE ordinal: rewritten one token later, after a later flag wait, like z_cpu), the old schedule's upload target
    dptr yg = 0, ycd = 0;
    f32* yc_h = nullptr; dptr yc_d = 0;
    std::vector<f32> h_yc;
    std::vector<int> g_ranks, g_rows;
    bool has_moe = false;                          // a MoE block is among the blocks run (an in-step sync point exists)
    // EngineOptions::gap_probe (measurement): timing events per MoE ordinal; the probed blocks of the current step
    struct GapEv { gpu::Event a = nullptr, b = nullptr, c = nullptr, r = nullptr; };
    std::vector<GapEv> gap_ev;
    struct GapRec { int ord; bool late; double delay_us; bool bell = false; };
    std::vector<GapRec> gap_pend;
    std::chrono::steady_clock::time_point gap_h;   // provider.finish of gap_pend.back() returned
    bool gap_wait_submit = false;                   // gap_pend.back() waits for the next submission of the queue
    int gap_wait_r = -1;                            // MoE ordinal whose R event goes in front of the next kernel queued
    // doorbell (EngineOptions::bell, engine.cpp "doorbell")
    u32* bell_h = nullptr; dptr bell_d = 0;        // the doorbell: the host writes the number of the gate it releases
    u32* bres_h = nullptr; dptr bres_d = 0;        // the gates' outcome: 2 g (released) or 2 g + 1 (given up)
    int* sel_h = nullptr; dptr sel_d = 0;          // Engine::set_record: selected positions [attention blocks][idx_topk], then
    std::vector<int> rec_moe, rec_att;             // one flag word (unused); per block: its index in the record, or -1
    u32* bspin_h = nullptr; dptr bspin_d = 0;      // per MoE ordinal: how long its last gate waited (us)
    dptr brun_d = 0;                               // run-if word of the kernels behind the current gate (device)
    u32 bseq = 0;                                  // gates numbered from 1
    u64 bfault_n = 0;                              // gated blocks seen by the fault injection
    // EngineOptions::expert_tail: the second stream; events behind the large product of the mixer and behind the experts; the
    // experts queued ahead: ticket of gpu::experts_early_queue, block, whether the host has handed the list over
    struct Tail { gpu::Stream s = nullptr; gpu::Event mix = nullptr, done = nullptr; u32 t = 0; int b = -1; bool listed = false, side = false; u64 n = 0; } tl;   // side: a branch of the block's graph instead of the second stream
    // EngineOptions::chain_gates. A link: the gate of MoE block b, what follows it up to the shared expert of the next MoE block nb, all
    // queued and submitted before b is routed
    struct Link {
        int b, nb;
        u32 gate, seq, experts;                    // numbers of its gate, of nb's readback, of the experts queued with nb (0: none)
        size_t n_rd;                               // floats of that readback
        gpu::Read rd[4]; int nr;                   // the stream reads behind the gate
        bool cert;                                 // certified pieces beside the gate wait for a word
    };
    std::vector<Link> links;                       // in the order of the stream; the first one belongs to the block routed next
    u32* ch_h = nullptr; dptr ch_d = 0;            // per MoE ordinal, 64 words: the mask and the weights of its gate
    u64* cw_h = nullptr; dptr cw_d = 0;            // per MoE ordinal, 8 words: the first tells which certified pieces run; the second of ordinal 0: a word was missing
    dptr cw_what = 0;                              // the same words on the device
    // the shared expert's output by MoE ordinal while the doorbell is on: what is queued behind a gate must not write the one of a
    // block before it, which is read when the gate gives up and the block is queued again. More of them than links
    static constexpr int kU2 = 8;
    dptr u2r = 0;
    dptr u2_at(int ord, int H) const { return u2r + (dptr)((size_t)(ord % kU2) * (size_t)rows * (size_t)H * sizeof(f32)); }
    std::vector<f32> late_key, late_score;         // [experts]
    dptr hints = 0, xlate = 0;                     // EngineOptions::late_lookahead: the routers in 4 bits; the streams as the next block's router reads them
    // two tokens per step: the mixer states after the first of them, all blocks in one buffer; per block where its S and its
    // history are in it
    gpu::StateCopy pr_sc;
    dptr pr_st = 0;
    dptr pr_at = 0;                                // where the states after the first token of the open pair are: pr_st, or a checkpoint
    std::vector<std::pair<size_t, size_t>> pr_off;
    // GPU candidates for sampling
    dptr cand_scr = 0, cand_out = 0;
    gpu::Head2Mat h2;                  // the head as two planes (EngineOptions::head2); then `out` is not uploaded
    dptr h2_scr = 0;                   // = cand_scr when that is large enough (it is at Nano sizes), else its own
    bool h2_own_scr = false;
    int h2_cap2 = 0;                   // rows the two-pass selection may hold (more: full pass)
    std::vector<std::pair<u32, u32>> h2_pairs;
    // draft head (EngineOptions::draft_head)
    gpu::DraftMat dm;
    dptr dh_x4[2] = {0, 0}, dh_hn[2] = {0, 0};     // two banks of four hidden states and their norms
    dptr dh_u4 = 0, dh_part4 = 0;                  // bounds and partial maxima of the certified pass
    dptr dh_ck[2] = {0, 0};                        // checkpoints of the mixer states
    gpu::StateCopy dh_sc;
    u32* dh_out_h = nullptr; dptr dh_out_d = 0;    // host-mapped candidate records: 0..3 the certified pass, 4 the draft
    size_t dh_out_n = 0;                           // u32 per record
    u32* dh_flag_h = nullptr; dptr dh_flag_d = 0;  // completion flags: word 0 the certified pass, word 16 the draft
    u32 dh_seq = 0, dh_cseq = 0;
    std::vector<int> ct_id;
    std::vector<f32> ct_val;
    // several rows per pass (engine_rows.inl): copies of the GDP states, [max_rows - 1][gsnap_total] floats, block b at gsnap_off[b]
    dptr gsnap = 0;
    size_t gsnap_total = 0;
    std::vector<size_t> gsnap_off;
    std::vector<int> r_ids;
    dptr rrun_d = 0;                   // outcome words of the gated sums of rows 1.. (nobody else reads them)
    std::vector<u32> h_cand;
    std::vector<int> cand_id;
    std::vector<f32> cand_val;
};

static dptr upload_f32(const std::vector<f32>& v, size_t expect, const char* what) {
    if (v.size() != expect) die("engine: %s has %zu values, expected %zu", what, v.size(), expect);
    return gpu::upload_new(v);
}

// ------------------------------------------------------------------------------------------------ VRAM hand-over
// The attention module calls this (process-wide hook) when a cache growth step does not fit in the free VRAM. Only one
// engine at a time owns the hook (the last one created with kv_grow).
static bool engine_alloc_hook(size_t bytes_needed, void* user) { return ((Engine*)user)->handover(bytes_needed); }

bool Engine::handover(size_t bytes_needed) {
    if (handover(bytes_needed, opt_.handover_bytes)) return true;
    // no expert left to move out: the MTP head only guesses, the context comes first. (A cache grows at the start of a step or of an
    // ingestion: nothing of the head is in use.)
    if (!m_->mtp || in_ingest_ || pair_open_) return false;
    mtp_give_up_(bytes_needed);
    return true;
}

void Engine::mtp_give_up_(size_t bytes_needed) {
    Impl& m = *m_;
    mtp_cancel_();
    gpu::sync();
    const size_t before = gpu::mem_free();
    m.mt = nullptr;
    m.mtp.reset();
    for (dptr* p : {&m.mt_xs, &m.mt_hn, &m.mt_z, &m.mt_scr}) { if (*p) gpu::release(*p); *p = 0; }
    mtp_on_ = false;
    mtp_why_ = "given up while running: the context needed its VRAM";
    fprintf(stderr, "engine: no VRAM left for the context (%.1f MB needed): the MTP head is given up (%.1f MB), generation goes on without its guesses\n",
            bytes_needed / 1048576.0, (double)(gpu::mem_free() - std::min(before, gpu::mem_free())) / 1048576.0);
}

bool Engine::handover(size_t bytes_needed, size_t min_release) {
    // the ingestion pass reads slab slots by address (prefill.h ExpertSource::device_record): a hand-over inside it
    // would move records under it. Engine::ingest commits the caches before the pass, so this never fires.
    if (in_ingest_) die("engine: a VRAM hand-over was requested inside the ingestion pass (%.1f MB needed); the caches must be committed before it", bytes_needed / 1048576.0);
    const size_t fr = gpu::vram_free();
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
                gpu::vram_free() / 1048576.0);
    return freed > 0;
}

int Engine::slab_to(int n) {
    if (!slab_) return 0;
    const int cur = gpu::slab_slots(slab_);
    if (n == cur) return cur;
    mtp_cancel_();
    if (n < 0 || n > slab_target_) die("engine: slab_to(%d): 0 .. %d (the slab's size at construction)", n, slab_target_);
    if (n < cur) {
        // as a hand-over: the provider stops using the slots >= n, then the chunks are released (n must be a chunk boundary)
        if (prov_seen_ && !vacate_) die("engine: slab_to(%d): the provider cannot vacate slab slots", n);
        if (vacate_) vacate_(n);
        gpu::slab_shrink(slab_, n);
    } else {
        if (prov_seen_ && !grow_) die("engine: slab_to(%d): the provider cannot take new slab slots", n);
        gpu::slab_grow(slab_, n, grow_reserve_());
        if (grow_ && gpu::slab_slots(slab_) > cur) grow_(gpu::slab_slots(slab_));
    }
    vram_slab_ = gpu::slab_bytes(slab_);
    return gpu::slab_slots(slab_);
}

int Engine::ensure_free(size_t bytes) {
    if (bytes == 0) bytes = opt_.vram_reserve;
    const int before = slab_slots();
    if (before == 0 || (prov_seen_ && !vacate_)) return 0;          // nothing that may be given back
    mtp_cancel_();
    // each hand-over frees at least handover_bytes in whole chunks; stop when nothing more can be released
    for (int i = 0; i < 64 && gpu::vram_free() < bytes && slab_slots() > 0; i++)
        if (!handover(bytes, 1)) break;           // exactly what is missing (whole chunks), not handover_bytes
    return before - slab_slots();
}

int Engine::keep_floor() {
    if (in_ingest_ || slab_slots() == 0 || (prov_seen_ && !vacate_) || !gpu::vram_low()) return 0;
    const int before = slab_slots();
    const size_t had = gpu::vram_phys_free();
    // the same steps as for a growing cache, chunk by chunk
    for (int i = 0; i < 64 && gpu::vram_free() < opt_.vram_reserve && slab_slots() > 0; i++)
        if (!handover(opt_.vram_reserve, 1)) break;
    const int gave = before - slab_slots();
    if (gave > 0) {
        kv_.floor_gives++;
        if (opt_.verbose)
            fprintf(stderr, "engine: other programs took VRAM (%.0f MB physically free, %.0f to keep): %d expert slots given back, %.0f MB free now\n",
                    had / 1048576.0, opt_.vram_floor / 1048576.0, gave, gpu::vram_phys_free() / 1048576.0);
    }
    return gave;
}

size_t Engine::grow_reserve_() const { return opt_.vram_reserve + (gpu::vram_phys_on() ? EngineOptions::kPhysSlack : 0); }

void Engine::kv_commit(int tokens) {
    tokens = std::min(tokens, opt_.max_ctx);
    for (Blk& k : m_->blk)
        if (k.att && gpu::attn_progressive(k.att) && gpu::attn_capacity(k.att) < tokens) gpu::attn_reserve(k.att, tokens);
}

bool Engine::can_hold(int tokens, std::string* why) {
    tokens = std::min(tokens, opt_.max_ctx);
    if (!opt_.kv_grow || kv_capacity() >= tokens) return true;
    if (pair_open_ || rows_n_) {                // no expert may move now: only what fits as it is
        size_t need = opt_.vram_headroom;
        for (const Blk& k : m_->blk) if (k.att) need += gpu::attn_reserve_bytes(k.att, tokens);
        if (gpu::vram_free() < need) return false;
    } else mtp_cancel_();
    std::vector<int> had;
    for (const Blk& k : m_->blk) had.push_back(k.att ? gpu::attn_capacity(k.att) : 0);
    std::string err;
    const int slots = slab_slots();
    bool ok = true;
    for (Blk& k : m_->blk)
        if (k.att && gpu::attn_capacity(k.att) < tokens && !gpu::attn_try_reserve(k.att, tokens, &err)) { ok = false; break; }
    if (ok) return true;
    // not a part of it: what these cores took goes back to the experts (or to whoever needs it)
    for (size_t b = 0; b < had.size(); b++) if (m_->blk[b].att) gpu::attn_trim(m_->blk[b].att, std::max(had[b], pos_));
    if (slab_slots() < slots) regrow_slab();
    if (opt_.verbose) fprintf(stderr, "engine: no VRAM for a context of %d tokens: %s\n", tokens, err.c_str());
    if (why) *why = strf("Other programs use the VRAM: there is no room for a context of %d tokens (%.0f MB more would be needed)", tokens,
                         (double)kv_bytes_per_token() * std::max(0, tokens - kv_capacity()) / 1048576.0);
    return false;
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
void Engine::set_mix11(bool on) {
    if (on == opt_.mix11) return;
    mtp_cancel_();
    gpu::sync();
    for (Blk& k : m_->blk)
        if (k.wqkvg.w && gpu::mat_is_p12(k.wqkvg)) { if (on) gpu::mix11_close(k.wqkvg); else gpu::mix11_reopen(k.wqkvg); }
    opt_.mix11 = on;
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
    if (gpu::vram_phys_on()) s += strf(" (%.0f MB physically, floor %.0f, given back %d times)", gpu::vram_phys_free() / 1048576.0, opt_.vram_floor / 1048576.0, kv_.floor_gives);
    return s;
}

// VRAM of the MTP head: its experts, its cache, its other weights and buffers (Nano: 552 MB with the defaults)
static size_t mtp_vram_estimate(const ModelConfig& c, const EngineOptions& o) {
    const size_t rec = expert_bytes(c), n = (size_t)std::min(o.mtp_experts, c.n_experts), h = (size_t)c.dim * (size_t)c.dim;
    return n * (o.mtp_bits == 2 ? rec * 9 / 16 : rec) + (size_t)std::min(o.mtp_window, std::max(o.max_ctx, 8)) * (o.kv_fp8 ? 700 : 2600) + 8 * h;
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
    if (opt_.max_rows > 2) opt_.mix11 = false;              // gpu/mix11.h: slower than the 12-bit form with 3 and 4 rows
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
    // single-launch FFN (EngineOptions::ffn1): the second matrix of every FP8 dense FFN / shared expert column-stored
    auto ffn1_ok = [&](const HostMat& w1, const HostMat& w2) { return opt_.ffn1 && w1.kind == MatKind::FP8 && w2.kind == MatKind::FP8; };
    std::vector<u8> hints;                          // EngineOptions::late_lookahead: 4-bit copies of the routers, in block order
    bool hint_ok = opt_.late_lookahead && c.n_experts % 8 == 0;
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
            if (opt_.mix11 && gpu::mat_is_p12(k.wqkvg)) {
                std::string why;
                if (!gpu::mix11_close(k.wqkvg, &why) && opt_.verbose) fprintf(stderr, "  block %2d mixer matrix kept at 12 bits: %s\n", b, why.c_str());
            }
            k.wo = gpu::mat_upload(hb.gdp.wo);
            k.gdp = gpu::gdp_create(c, hb.gdp.conv, hb.gdp.negA, hb.gdp.dt_bias, hb.gdp.onorm);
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
            k.w2 = ffn1_ok(hb.ffn.w1, hb.ffn.w2) ? gpu::mat_upload_cols(hb.ffn.w2) : gpu::mat_upload(hb.ffn.w2);
            if (k.w1.cols != c.dim || k.w1.rows != c.ffn_hidden || k.w2.cols != c.ffn_hidden || k.w2.rows != c.dim)
                die("engine: block %d: dense FFN shapes do not match the configuration", b);
        } else if (k.spec.ffn == 'E') {
            k.g_ffn = upload_f32(hb.g_ffn, H, "ffn_norm");
            k.g_sc = upload_f32(hb.g_sc, H, "shortcut_moe_pre_norm");
            k.gate_down = gpu::mat_upload(hb.moe.gate_down);
            hint_ok = hint_ok && gpu::hint_pack(hb.moe.gate_down, c.n_experts, hints);
            k.up = gpu::mat_upload(hb.moe.up);
            k.sw1 = gpu::mat_upload(hb.moe.sw1);
            k.sw2 = ffn1_ok(hb.moe.sw1, hb.moe.sw2) ? gpu::mat_upload_cols(hb.moe.sw2) : gpu::mat_upload(hb.moe.sw2);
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
    if (opt_.verbose && opt_.mix11) {
        const gpu::Mix11Stats s = gpu::mix11_stats();
        fprintf(stderr, "  mixers       %d matrices at 11.35 bits (%.1f MB less VRAM, every one opened again and compared), %d kept at 12 bits, %.3f s\n", s.mats,
                (double)(s.bytes12 - s.bytes11) / 1e6, s.kept, s.sec);
    }
    {
        Timer t;
        HeadHost hh = load_head(ck_);
        double t_host = t.sec();
        t.reset();
        memcpy(m.r_out, hh.r_out, sizeof(m.r_out));
        m.g_out = upload_f32(hh.g_out, H, "norm.weight");
        if (hh.out.rows != c.vocab || hh.out.cols != c.dim) die("engine: output.weight shape does not match the configuration");
        h2_on_ = false;
        if (!opt_.head2) h2_why_ = "off";
        else if (!gpu::linear_pack12()) h2_why_ = "packing off";
        else {
            std::string why;
            if (gpu::head2_upload(hh.out, m.h2, &why)) { h2_on_ = true; h2_why_ = "on"; }
            else h2_why_ = "not eligible: " + why;
        }
        if (!h2_on_) m.out = gpu::mat_upload(hh.out);
        if (opt_.mtp && !c.has_mtp) { opt_.mtp = false; mtp_why_ = "the checkpoint has no MTP block"; }
        if (opt_.mtp && !opt_.draft_head) gpu::draft_upload(hh.out, m.h2, m.dm, nullptr);     // its ranking alone; without it, a full pass
        if (opt_.draft_head) {
            dh_why_.clear();
            dh_on_ = gpu::draft_upload(hh.out, m.h2, m.dm, &dh_why_, opt_.mtp);
            if (dh_on_) dh_why_ = "on";
            if (opt_.verbose)
                fprintf(stderr, "  head         draft head %s%s\n", dh_why_.c_str(), dh_on_ ? strf(" (%.1f MB, %.2f s)", m.dm.bytes / 1048576.0, m.dm.sec).c_str() : "");
        }
        if (opt_.verbose && opt_.head2)
            fprintf(stderr, "  head         two-pass head %s%s\n", h2_why_.c_str(),
                    h2_on_ ? strf(" (planes + exception table %.3f GB, %zu exceptions, at most %d in a row, k1 = %.9g, k2 = %.3g)", (double)m.h2.bytes / 1e9,
                                  m.h2.n_exc, m.h2.max_exc, (double)m.h2.k1, (double)m.h2.k2).c_str() : "");
        if (opt_.verbose)
            fprintf(stderr, "  head         host %6.2f s  upload %5.2f s  VRAM used %6.3f GB\n", t_host, t.sec(), (double)(free0 - gpu::mem_free()) / 1e9);
    }
    // device scratch, allocated once (every gpu::alloc pointer satisfies the 16-byte alignment rule of linear.h)
    // R rows per step (EngineOptions::max_rows, two_rows): every buffer that holds one row per token of a step has R of them
    if (opt_.max_rows < 1 || opt_.max_rows > 4) die("engine: max_rows = %d (1 .. 4)", opt_.max_rows);
    const size_t R = (size_t)opt_.step_rows();
    m.rows = (int)R;
    auto fl = [](size_t n) { return gpu::alloc_n<f32>(n ? n : 4); };
    m.emb = fl(R * H); m.S = fl(R * 3 * H); m.x = fl(R * H); m.xs = fl(R * H); m.f = fl(R * H); m.u = fl(R * H); m.u2 = fl(R * H); m.xn = fl(R * H);
    m.hcur = m.hout = m.h = fl(R * H);
    m.logits = fl((size_t)c.vocab);
    // routing lookahead: targets, gate views, scratch
    if (c.n_moe == 0) opt_.lookahead = 0;
    if (opt_.lookahead < 0 || opt_.lookahead > std::max(c.n_experts, 0)) die("engine: lookahead = %d outside 0..%d (n_experts)", opt_.lookahead, c.n_experts);
    if (opt_.lookahead_depth < 1 || opt_.lookahead_depth > 2) die("engine: lookahead_depth = %d (1 or 2)", opt_.lookahead_depth);
    m.la2_follows = opt_.lookahead2 < 0;             // no P given for the second prediction: it is the first one's
    if (opt_.lookahead2 < 0) opt_.lookahead2 = opt_.lookahead;
    if (opt_.lookahead2 > c.n_experts) die("engine: lookahead2 = %d exceeds n_experts = %d", opt_.lookahead2, c.n_experts);
    if (opt_.lookahead_depth == 2 && opt_.lookahead > 0 && opt_.lookahead2 == 0) opt_.lookahead_depth = 1;
    m.la2_built = opt_.lookahead2;
    m.la_off = ((size_t)c.n_experts + (size_t)c.latent + 3) & ~(size_t)3;
    size_t gd_floats = R * ((size_t)c.n_experts + (size_t)c.latent);
    if (opt_.lookahead > 0 && c.n_moe > 0) {
        for (int b = 0; b < n_run_; b++) {
            Blk& k = m.blk[(size_t)b];
            if (k.spec.ffn != 'E') continue;
            k.gate = Mat{k.gate_down.kind, c.n_experts, c.dim, k.gate_down.w, k.gate_down.s};      // the first n_experts rows
        }
        la_targets(m.blk, n_run_, opt_.lookahead_depth, opt_.lookahead_wrap, opt_.lookahead_skip);
        la_depth_built_ = opt_.lookahead_depth;
        gd_floats = R * (m.la_off + (size_t)opt_.lookahead_depth * (size_t)c.n_experts);
        for (int d = 0; d < opt_.lookahead_depth; d++) {
            m.xla[d] = fl(R * H);
            m.la_key[d].assign((size_t)n_run_ * (size_t)c.n_experts, 0.0f);
            m.la_stamp[d].assign((size_t)n_run_, 0);
        }
        m.la_ids.resize((size_t)std::max(opt_.lookahead, opt_.lookahead2));
        m.la_ids2.resize(3 * m.la_ids.size());
        m.la_key1.assign((size_t)c.n_experts, 0.0f);
    }
    if (hint_ok && !hints.empty() && (m.hints = gpu::try_alloc(hints.size())) != 0) {
        gpu::upload(m.hints, hints.data(), hints.size());
        const dptr each = (dptr)gpu::hint_bytes(c.n_experts, c.dim);
        dptr at = m.hints;
        int next = -1;
        for (int b = 0; b < n_run_; b++) if (m.blk[(size_t)b].spec.ffn == 'E') { m.blk[(size_t)b].hint = at; at += each; }
        for (int b = n_run_ - 1; b >= 0; b--) if (m.blk[(size_t)b].spec.ffn == 'E') { m.blk[(size_t)b].late_tgt = next; next = b; }
        m.xlate = fl(R * H);
        m.late_key.resize((size_t)c.n_experts);
        m.late_score.resize((size_t)c.n_experts);
        gd_floats = std::max(gd_floats, R * (m.la_off + (size_t)c.n_experts));
    } else if (opt_.late_lookahead && opt_.verbose && c.n_moe > 0)
        fprintf(stderr, "engine: no late lookahead: %s\n", hint_ok ? "no VRAM for the copies of the routers" : "the shape of the routers");
    m.gd = fl(gd_floats);
    m.zg = fl((size_t)c.latent); m.zc = fl((size_t)c.latent); m.z = fl((size_t)c.latent); m.zn = fl(R * (size_t)c.latent);
    const size_t kl = (size_t)std::max(c.top_k, 1) * (size_t)std::max(c.latent, 1);
    m.yg = fl(R * kl);
    m.ycd = fl(kl);
    m.h_yc.assign(kl, 0.0f);
    m.routed = fl(R * H);
    m.ftmp = fl(R * (size_t)std::max(c.ffn_hidden, c.shared_hidden));
    m.qkvg = fl(R * ((size_t)c.gdp_channels() + (size_t)c.gdp_odim() + (size_t)c.gdp_heads * (size_t)(1 + c.gdp_r)));   // + db (fuse_db)
    m.db = fl(R * (size_t)c.gdp_heads * (size_t)(1 + c.gdp_r));
    m.y = fl(R * (size_t)c.gdp_odim());
    m.qkv = fl(R * ((size_t)c.att_qdim() + 2 * (size_t)c.att_head_dim));
    m.ikw = fl(R * ((size_t)c.idx_dim + (size_t)c.idx_heads));
    m.iq = fl(R * (size_t)c.idx_qdim());
    m.o = fl(R * (size_t)c.att_qdim());
    if (opt_.max_rows > 1) {
        m.gsnap_off.assign((size_t)n_run_, 0);
        for (int b = 0; b < n_run_; b++)
            if (m.blk[(size_t)b].gdp) { m.gsnap_off[(size_t)b] = m.gsnap_total; m.gsnap_total += (gpu::gdp_state_floats(m.blk[(size_t)b].gdp) + 3) & ~(size_t)3; }
        m.gsnap = fl(((size_t)opt_.max_rows - 1) * m.gsnap_total);
        m.r_ids.resize((size_t)opt_.max_rows * (size_t)std::max(c.top_k, 1));
        m.rrun_d = gpu::alloc(16);
        gpu::fill8(m.rrun_d, 0, 16);
        if (opt_.verbose) fprintf(stderr, "engine: %d rows per pass: %.1f MB for the copies of the GDP states\n", opt_.max_rows, (double)(((size_t)opt_.max_rows - 1) * m.gsnap_total * 4) / 1e6);
    }
    m.h_emb.resize(H);
    m.h_gd.resize(gd_floats);
    m.h_zc.resize((size_t)c.latent);
    m.h_logits.resize((size_t)c.vocab);
    m.h_ids.resize(R * (size_t)std::max(c.top_k, 1));
    m.h_w.resize(R * (size_t)std::max(c.top_k, 1));
    // schedule D: host-mapped buffers (small; page-locked, cached for the host)
    for (int b = 0; b < n_run_; b++) m.has_moe |= m.blk[(size_t)b].spec.ffn == 'E';
    if (opt_.sched != 0 && opt_.sched != 1) die("engine: sched = %d (0 = old, 1 = D)", opt_.sched);
    {
        m.gd_h = (f32*)gpu::alloc_mapped(gd_floats * sizeof(f32), &m.gd_d);
        m.flag_h = (u32*)gpu::alloc_mapped(128, &m.flag_d);
        m.flag2_h = m.flag_h + 16;
        m.flag2_d = m.flag_d + 64;
        *(volatile u32*)m.flag_h = 0;               // != the first seq (1): alloc_mapped memory is not zeroed
        *(volatile u32*)m.flag2_h = 0;
        m.seq = 0;
        m.zc_h = (f32*)gpu::alloc_mapped((size_t)std::max(c.n_moe, 1) * (size_t)std::max(c.latent, 1) * sizeof(f32), &m.zc_d);
        m.emb_h = (f32*)gpu::alloc_mapped(R * H * sizeof(f32), &m.emb_d);
        m.yc_h = (f32*)gpu::alloc_mapped((size_t)std::max(c.n_moe, 1) * R * kl * sizeof(f32), &m.yc_d);
        memset(m.yc_h, 0, (size_t)std::max(c.n_moe, 1) * R * kl * sizeof(f32));
        // doorbell: three host-mapped words / rows and the device run-if word (small; allocated whatever the option)
        m.bell_h = (u32*)gpu::alloc_mapped(64, &m.bell_d);
        m.bres_h = (u32*)gpu::alloc_mapped(64, &m.bres_d);
        m.bspin_h = (u32*)gpu::alloc_mapped((size_t)std::max(c.n_moe, 1) * sizeof(u32), &m.bspin_d);
        *(volatile u32*)m.bell_h = 0;               // gates are numbered from 1
        *(volatile u32*)m.bres_h = 0;
        memset(m.bspin_h, 0, (size_t)std::max(c.n_moe, 1) * sizeof(u32));
        m.brun_d = gpu::alloc(16);
        gpu::fill8(m.brun_d, 0, 16);
        m.u2r = fl(Impl::kU2 * R * H);
        const size_t no = (size_t)std::max(c.n_moe, 1);
        m.ch_h = (u32*)gpu::alloc_mapped(no * 256, &m.ch_d);
        m.cw_h = (u64*)gpu::alloc_mapped(no * 64, &m.cw_d);
        memset(m.cw_h, 0, no * 64);
        m.cw_what = gpu::alloc(no * 64);
    }
    if (opt_.bell_limit_us < 1 || opt_.bell_limit_us > 100000) die("engine: bell_limit_us = %d outside 1..100000", opt_.bell_limit_us);
    if (opt_.bell_sleep_ns < 0 || opt_.bell_sleep_ns > 1000000) die("engine: bell_sleep_ns = %d outside 0..1000000", opt_.bell_sleep_ns);
    if (opt_.expert_tail_limit_us < 1 || opt_.expert_tail_limit_us > 100000) die("engine: expert_tail_limit_us = %d outside 1..100000", opt_.expert_tail_limit_us);
    if (opt_.bell_fault_every < 1) die("engine: bell_fault_every = %d (at least 1)", opt_.bell_fault_every);
    // GPU candidates for sampling
    if (opt_.cand_cap < 1) die("engine: cand_cap = %d", opt_.cand_cap);
    m.cand_scr = gpu::alloc(gpu::cand_scratch_bytes(c.vocab));
    m.cand_out = gpu::alloc(gpu::cand_out_bytes(opt_.cand_cap));
    m.h_cand.resize(gpu::cand_out_bytes(opt_.cand_cap) / 4);
    m.cand_id.resize((size_t)opt_.cand_cap);
    m.cand_val.resize((size_t)opt_.cand_cap);
    if (h2_on_) {
        // beyond ~65536 selected rows the re-scoring costs as much as the full pass (measured: tests/t_head2 --bench)
        m.h2_cap2 = std::min(c.vocab, 65536);
        const size_t need = gpu::head2_scratch_bytes(c.vocab, m.h2_cap2);
        m.h2_own_scr = need > gpu::cand_scratch_bytes(c.vocab);
        m.h2_scr = m.h2_own_scr ? gpu::alloc(need) : m.cand_scr;
    }
    // the device buffers of the mixer states, in block order: S and history of every GDP core
    auto mixer_state = [&](std::vector<std::pair<size_t, size_t>>* off) {
        std::vector<std::pair<dptr, size_t>> st;
        size_t at = 0;
        for (Blk& k : m.blk) {
            std::pair<size_t, size_t> o{0, 0};
            if (k.gdp) {
                const gpu::GdpDims& d = gpu::gdp_dims(k.gdp);
                const size_t ns = (size_t)d.heads * (size_t)d.dv * (size_t)d.dk, nh = gpu::gdp_state_floats(k.gdp) - ns;
                st.push_back({gpu::gdp_S(k.gdp), ns * sizeof(f32)});
                if (nh) st.push_back({gpu::gdp_hist(k.gdp), nh * sizeof(f32)});
                o = {at, at + ns * sizeof(f32)};
                at += (ns + nh) * sizeof(f32);
            }
            if (off) off->push_back(o);
        }
        return st;
    };
    if (opt_.two_rows) {
        m.pr_sc = gpu::state_copy_create(mixer_state(&m.pr_off));
        m.pr_st = gpu::alloc(m.pr_sc.bytes + 16);
    }
    if (dh_on_) {
        for (int k = 0; k < 2; k++) {
            m.dh_x4[k] = fl(4 * H);
            m.dh_hn[k] = fl(4);
            gpu::fill8(m.dh_x4[k], 0, 16 * H);
            gpu::fill8(m.dh_hn[k], 0, 16);
        }
        m.dh_u4 = fl(4 * (size_t)c.vocab);
        m.dh_part4 = gpu::alloc(8 * 4 * (size_t)gpu::cert_parts(c.vocab));
        m.dh_sc = gpu::state_copy_create(mixer_state(nullptr));
        for (int k = 0; k < 2; k++) m.dh_ck[k] = gpu::alloc(m.dh_sc.bytes + 16);
        m.dh_out_n = (gpu::cand_out_bytes(opt_.cand_cap) + 63) / 64 * 16;
        m.dh_out_h = (u32*)gpu::alloc_mapped(5 * 4 * m.dh_out_n, &m.dh_out_d);
        m.dh_flag_h = (u32*)gpu::alloc_mapped(128, &m.dh_flag_d);
        memset(m.dh_flag_h, 0, 128);
        m.ct_id.resize((size_t)opt_.cand_cap);
        m.ct_val.resize((size_t)opt_.cand_cap);
        if (opt_.verbose) fprintf(stderr, "  head         draft head: two checkpoints of the mixer states, %.1f MB each\n", m.dh_sc.bytes / 1048576.0);
    }
    if (opt_.mtp) {
        // it must not take the place of the main model's experts on a card that is nearly full: they need at least as much again
        const size_t need = mtp_vram_estimate(c, opt_), fr = gpu::mem_free();
        if (fr < 2 * need + opt_.vram_reserve) {
            opt_.mtp = false;
            mtp_why_ = strf("not enough VRAM: %.0f MB free, it takes about %.0f MB and leaves as much for the experts and %.0f MB of reserve", fr / 1048576.0,
                            need / 1048576.0, opt_.vram_reserve / 1048576.0);
        }
    }
    if (opt_.mtp) {
        Timer t;
        if (m.dm.S) {
            m.mt_z = fl((size_t)c.vocab);
            m.mt_scr = gpu::alloc(gpu::head2_scratch_bytes(c.vocab, kMtpRows));
        }
        MtpDraftOptions mo;
        mo.experts = std::min(opt_.mtp_experts, c.n_experts);
        mo.bits = opt_.mtp_bits;
        mo.window = std::min(opt_.mtp_window, std::max(opt_.max_ctx, 8));
        mo.kv_fp8 = opt_.kv_fp8;
        mo.iq_fp8 = opt_.iq_fp8;
        mo.ffn1 = opt_.ffn1;
        m.mtp.reset(new MtpDraft(ck_, mo));
        m.mt = m.mtp.get();
        m.mt_xs = fl(H);
        m.mt_hn = fl(4);
        const size_t rec = (gpu::cand_out_bytes(opt_.cand_cap) + 63) / 64 * 64;
        m.mt_out_h = (u32*)gpu::alloc_mapped(rec + 128, &m.mt_out_d);
        m.mt_flag_h = m.mt_out_h + rec / 4;
        m.mt_flag_d = m.mt_out_d + rec;
        *m.mt_flag_h = 0;
        m.mt_bell_h = m.mt_flag_h + 16;
        m.mt_bell_d = m.mt_flag_d + 64;
        m.mt_bell_h[0] = 0;
        m.mt_bell_h[1] = 0;
        m.mt_id.resize((size_t)opt_.cand_cap);
        m.mt_val.resize((size_t)opt_.cand_cap);
        m.mt_emb.resize(H);
        mtp_on_ = true;
        mtp_why_ = "on";
        if (opt_.verbose)
            fprintf(stderr, "  MTP head     %d of %d experts in %d bits, a cache of %d pairs: %.1f MB of VRAM; ranking %s, %.2f s\n", mo.experts, c.n_experts, mo.bits, mo.window,
                    m.mtp->vram_bytes() / 1048576.0, m.dm.S ? "1 bit" : h2_on_ ? "certified" : "full pass", t.sec());
    } else if (opt_.verbose && mtp_why_ != "off") fprintf(stderr, "  MTP head     not available: %s\n", mtp_why_.c_str());
    gpu::sync();
    vram_dense_ = free0 - gpu::mem_free();
    size_t phys_slots = 0;
    if (opt_.vram_slots < 0) {
        // automatic: what is free now (dense model, scratch and the caches' initial memory are allocated) minus the reserve
        opt_.vram_slots = 0;
        if (c.n_moe > 0) {
            const size_t stride = (gpu::expert_record_bytes(c.latent, c.exp_hidden) + 255) & ~(size_t)255;
            const size_t fr = gpu::mem_free();
            const size_t rsv = opt_.vram_reserve + (opt_.slab_cols ? (size_t)8 << 20 : 0);       // (the scratch of slab_set_cols)
            const size_t avail = fr > rsv ? fr - rsv : 0;
            const size_t n_trunk = (size_t)c.n_moe * (size_t)c.n_experts;
            const size_t most = std::min(n_trunk, (size_t)opt_.vram_slots_max), budget = avail / stride;
            opt_.vram_slots = (int)std::min(budget, most);
            if (opt_.vram_floor > 0 && opt_.vram_slots > 0) {
                const std::string why = gpu::vram_phys_open(opt_.vram_floor, opt_.vram_reserve);
                if (why.empty()) {
                    // the slots of today's rule first, whole chunks; the rest once NVML has shown them (below)
                    const size_t room = rsv + EngineOptions::kPhysSlack + EngineOptions::kPhysLater, pf = gpu::vram_free();
                    phys_slots = std::min({pf > room ? (pf - room) / stride : 0, budget + EngineOptions::kPhysExtra / stride, most});
                    const size_t ch = (size_t)opt_.slab_chunk_slots;
                    if (phys_slots > budget && budget > ch) opt_.vram_slots = (int)(std::min(budget, most) / ch * ch);
                    else opt_.vram_slots = (int)std::min(phys_slots, (size_t)opt_.vram_slots);
                } else if (opt_.verbose) fprintf(stderr, "engine: the slab follows cuMemGetInfo (%s)\n", why.c_str());
            }
        }
    }
    if (opt_.vram_slots > 0) {
        if (c.n_moe == 0) die("engine: vram_slots > 0 but the model has no MoE block");
        slab_ = gpu::slab_create(c, opt_.vram_slots, opt_.slab_chunk_slots);
        if (phys_slots > 0 && gpu::vram_phys_check(gpu::slab_bytes(slab_)))
            gpu::slab_grow(slab_, (int)phys_slots, grow_reserve_() + EngineOptions::kPhysLater + (opt_.slab_cols ? (size_t)8 << 20 : 0));
        opt_.vram_slots = gpu::slab_slots(slab_);
        if (opt_.verbose && gpu::vram_phys_on())
            fprintf(stderr, "engine: expert slab sized by the memory physically free: %d slots, %.0f MB physically free (floor %.0f), %.0f MB by cuMemGetInfo\n",
                    opt_.vram_slots, gpu::vram_phys_free() / 1048576.0, opt_.vram_floor / 1048576.0, gpu::mem_free() / 1048576.0);
        gpu::slab_set_cols(slab_, opt_.slab_cols && opt_.rank_sum && gpu::slab_can_cols(c.latent, c.exp_hidden, c.top_k));
        vram_slab_ = gpu::slab_bytes(slab_);
        slab_target_ = opt_.vram_slots;
    }
    if (opt_.mix0_cache > 1 && n_run_ > 0 && m_->blk[0].spec.mixer == 'M' && m_->blk[0].db_fused) {
        Impl::Mix0& t = m_->mix0;
        t.R = m_->blk[0].wqkvg.rows;
        t.built = std::min(opt_.mix0_cache, c.vocab);
        t.h = (f32*)gpu::alloc_mapped((size_t)t.built * (size_t)t.R * sizeof(f32), &t.d);
        t.resize(t.built);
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
    m_->gap_pend.clear();                  // gap probe: blocks of the step before belong to the statistics just cleared
    m_->gap_wait_submit = false;
    stats_.sched = opt_.sched;
    stats_.fuse = opt_.fuse;
    for (const Blk& k : m_->blk) stats_.fuse_db |= k.db_fused;
    for (const Blk& k : m_->blk) stats_.ffn1 |= (k.w2.w && gpu::mat_is_cols(k.w2)) || (k.sw2.w && gpu::mat_is_cols(k.sw2));
    if (stats_.ffn1) gpu::ffn_cols_stats_reset();
    if (opt_.lookahead <= 0 || cfg_.n_moe == 0) return;
    for (int d = 0; d < std::max(opt_.lookahead_depth, la_depth_built_); d++) {
        stats_.la_p[d] = d == 0 ? opt_.lookahead : opt_.lookahead2;
        stats_.la[d].assign((size_t)n_run_, LookStats());
        stats_.la_dist[d].assign((size_t)n_run_, 0);
    }
    for (int b = 0; b < n_run_; b++)
        for (int d = 0; d < opt_.lookahead_depth; d++) {
            const int t = m_->blk[(size_t)b].la_tgt[d];
            if (t >= 0) stats_.la_dist[d][(size_t)t] = (t - b + n_run_) % n_run_;      // a wrapped target: the next token
        }
}

Engine::~Engine() {
    stop_kernels();
    if (hook_owner_) gpu::attn_set_alloc_hook(nullptr, nullptr);
    gpu::vram_phys_close();
    if (!m_) return;
    gpu::sync();
    gpu::graphs_clear();
    if (slab_) gpu::slab_free(slab_);
    Impl& m = *m_;
    if (m.mix0.h) gpu::free_pinned(m.mix0.h);
    m.mt = nullptr;
    m.mtp.reset();
    for (dptr p : {m.mt_xs, m.mt_hn, m.mt_z, m.mt_scr}) if (p) gpu::release(p);
    if (m.mt_out_h) gpu::free_pinned(m.mt_out_h);
    for (Blk& k : m.blk) {
        for (dptr p : {k.g_mix, k.g_ffn, k.g_sc, k.lnorm})
            if (p) gpu::release(p);
        for (Mat* w : {&k.wqkvg, &k.wdb, &k.wo, &k.wqkv, &k.idx_wq, &k.idx_wkw, &k.w1, &k.w2, &k.gate_down, &k.up, &k.sw1, &k.sw2})
            if (w->w) gpu::mat_release(*w);
        if (k.gdp) gpu::gdp_destroy(k.gdp);
        if (k.att) gpu::attn_destroy(k.att);
    }
    if (m.g_out) gpu::release(m.g_out);
    if (m.out.w) gpu::mat_release(m.out);
    if (m.h2.H) gpu::head2_release(m.h2);
    if (m.h2_own_scr && m.h2_scr) gpu::release(m.h2_scr);
    gpu::draft_release(m.dm);
    gpu::state_copy_release(m.dh_sc);
    gpu::state_copy_release(m.pr_sc);
    if (m.pr_st) gpu::release(m.pr_st);
    for (dptr p : {m.dh_x4[0], m.dh_x4[1], m.dh_hn[0], m.dh_hn[1], m.dh_u4, m.dh_part4, m.dh_ck[0], m.dh_ck[1]}) if (p) gpu::release(p);
    for (void* p : {(void*)m.dh_out_h, (void*)m.dh_flag_h}) if (p) gpu::free_pinned(p);
    for (dptr p : {m.emb, m.S, m.x, m.xs, m.f, m.u, m.u2, m.xn, m.h, m.logits, m.gd, m.zg, m.zc, m.z, m.zn, m.routed, m.ftmp, m.qkvg, m.db, m.y, m.qkv,
                   m.ikw, m.iq, m.o, m.xla[0], m.xla[1], m.cand_scr, m.cand_out, m.yg, m.ycd, m.brun_d, m.u2r, m.cw_what, m.hints, m.xlate, m.gsnap,
                   m.rrun_d})
        if (p) gpu::release(p);
    for (void* p : {(void*)m.gd_h, (void*)m.flag_h, (void*)m.zc_h, (void*)m.emb_h, (void*)m.yc_h, (void*)m.bell_h, (void*)m.bres_h,
                    (void*)m.bspin_h, (void*)m.sel_h, (void*)m.ch_h, (void*)m.cw_h})      // after gpu::sync() above
        if (p) gpu::free_pinned(p);
    for (Impl::GapEv& e : m.gap_ev)
        for (gpu::Event v : {e.a, e.b, e.c, e.r}) if (v) gpu::event_destroy(v);
    for (gpu::Event v : {m.tl.mix, m.tl.done}) if (v) gpu::event_destroy(v);
    if (m.tl.s) gpu::stream_destroy(m.tl.s);
    delete m_;
}

void Engine::set_sched(int sched) {
    if (sched != 0 && sched != 1) die("engine: sched = %d (0 = old, 1 = D)", sched);
    opt_.sched = sched;
    stats_.sched = sched;
}

void Engine::set_bell_limit_us(int us) {
    if (us < 1 || us > 100000) die("engine: bell_limit_us = %d outside 1..100000", us);
    opt_.bell_limit_us = us;
}

void Engine::set_expert_tail(int bits, int limit_us, int fault) {
    if (bits < 0 || bits > 7 || limit_us < 1 || limit_us > 100000 || fault < 0) die("engine: set_expert_tail(%d, %d, %d)", bits, limit_us, fault);
    opt_.expert_tail = bits;
    opt_.expert_tail_limit_us = limit_us;
    opt_.expert_tail_fault = fault;
    m_->tl.n = 0;
}

void Engine::set_bell_fault(int mode, double ms, int every) {
    if (mode < 0 || mode > 12 || ms < 0 || every < 1) die("engine: set_bell_fault(%d, %g, %d)", mode, ms, every);
    opt_.bell_fault = mode;
    opt_.bell_fault_ms = ms;
    opt_.bell_fault_every = every;
    m_->bfault_n = 0;
}

void Engine::set_gap_probe(bool on) {
    opt_.gap_probe = on;
    m_->gap_pend.clear();
    m_->gap_wait_submit = false;
    m_->gap_wait_r = -1;
}

void Engine::set_record(PassRecord* r) {
    rec_ = r;
    if (!r) return;
    Impl& m = *m_;
    r->top_k = cfg_.top_k;
    r->attn_topk = cfg_.idx_topk;
    r->moe_blocks.clear();
    r->attn_blocks.clear();
    m.rec_moe.assign((size_t)n_run_, -1);
    m.rec_att.assign((size_t)n_run_, -1);
    for (int b = 0; b < n_run_; b++) {
        const BlockSpec& s = m.blk[(size_t)b].spec;
        if (s.ffn == 'E') { m.rec_moe[(size_t)b] = (int)r->moe_blocks.size(); r->moe_blocks.push_back(b); }
        if (s.mixer == '*') { m.rec_att[(size_t)b] = (int)r->attn_blocks.size(); r->attn_blocks.push_back(b); }
    }
    const size_t n = r->experts ? r->moe_blocks.size() * (size_t)cfg_.top_k : 0;
    r->ids.assign(n, 0);
    r->weights.assign(n, 0.0f);
    r->tier.assign(n, (u8)PassRecord::UNKNOWN);
    r->pos = r->token = -1;
    r->n_sel = 0;
    r->sel = nullptr;
    if (r->attention && !r->attn_blocks.empty() && !m.sel_h)      // kept until the engine ends (64 KB for Nano)
        m.sel_h = (int*)gpu::alloc_mapped(r->attn_blocks.size() * (size_t)cfg_.idx_topk * sizeof(int) + 64, &m.sel_d);
}

bool Engine::read_hidden(f32* out) {
    if (logits_state_ == 0) return false;
    mtp_cancel_();
    gpu::download(out, m_->hcur, (size_t)cfg_.dim * sizeof(f32));
    return true;
}

int Engine::lookahead_p_max() const { return (int)m_->la_ids.size(); }

void Engine::set_lookahead_wrap(bool on) {
    if (opt_.lookahead <= 0 || cfg_.n_moe == 0 || on == opt_.lookahead_wrap) return;
    opt_.lookahead_wrap = on;
    la_retarget_();
}
void Engine::set_lookahead_skip(int skip) {
    if (skip < 0 || skip > 1) die("engine: set_lookahead_skip(%d): 0 or 1", skip);
    if (opt_.lookahead <= 0 || cfg_.n_moe == 0 || skip == opt_.lookahead_skip) return;
    opt_.lookahead_skip = skip;
    la_retarget_();
}
void Engine::set_lookahead_depth(int depth) {
    if (opt_.lookahead <= 0 || cfg_.n_moe == 0 || depth == opt_.lookahead_depth) return;
    if (depth < 1 || depth > la_depth_built_) die("engine: set_lookahead_depth(%d): 1 .. %d (the depth the engine was built with)", depth, la_depth_built_);
    opt_.lookahead_depth = depth;
    la_retarget_();
}
void Engine::la_retarget_() {
    la_targets(m_->blk, n_run_, opt_.lookahead_depth, opt_.lookahead_wrap, opt_.lookahead_skip);
    m_->la_folded = -1;
    for (int d = 0; d < 2; d++) std::fill(stats_.la_dist[d].begin(), stats_.la_dist[d].end(), 0);
    for (int b = 0; b < n_run_; b++)
        for (int d = 0; d < opt_.lookahead_depth; d++) {
            const int t = m_->blk[(size_t)b].la_tgt[d];
            if (t >= 0) stats_.la_dist[d][(size_t)t] = (t - b + n_run_) % n_run_;
        }
}

void Engine::set_lookahead_p(int p) {
    if (opt_.lookahead <= 0 || cfg_.n_moe == 0) die("engine: set_lookahead_p: the engine was built without the routing lookahead");
    if (p < 1 || p > lookahead_p_max()) die("engine: set_lookahead_p(%d): 1 .. %d (the P the engine was built with)", p, lookahead_p_max());
    // the second prediction's P: the one given at construction, or the first one's when none was given. Not derived from
    // the current pair (lookahead, lookahead2): a sequence of calls would then leave a P that depends on the calls before
    opt_.lookahead2 = m_->la2_follows ? p : m_->la2_built;
    opt_.lookahead = p;
    stats_.la_p[0] = p;
    if (opt_.lookahead_depth > 1) stats_.la_p[1] = opt_.lookahead2;
}

void Engine::reset_state() {
    if (pair_open_) { pair_open_ = false; if (prov_) prov_->pair_done(false); }      // every state is emptied below
    for (Blk& k : m_->blk) {
        if (k.gdp) gpu::gdp_reset(k.gdp);
        if (k.att) gpu::attn_reset(k.att);      // with kv_grow: releases all but the first chunk of every cache array
    }
    pos_ = 0;
    h2_skip_ = h2_backoff_ = 0;
    dh_skip_ = dh_backoff_ = 0;
    cert_abort();
    mtp_cancel_();
    if (m_->mt) m_->mt->reset();
}

std::vector<gpu::GdpCore*> Engine::gdp_cores() const {
    pair_close_("gdp_cores");
    std::vector<gpu::GdpCore*> v;
    for (const Blk& k : m_->blk) if (k.gdp) v.push_back(k.gdp);
    return v;
}
std::vector<gpu::AttCore*> Engine::attn_cores() const {
    pair_close_("attn_cores");
    std::vector<gpu::AttCore*> v;
    for (const Blk& k : m_->blk) if (k.att) v.push_back(k.att);
    return v;
}
void Engine::restore_pos(int p, bool mtp_rows) {
    if (p < 0 || p > opt_.max_ctx) die("engine: restore_pos(%d) outside 0..max_ctx (%d)", p, opt_.max_ctx);
    for (const Blk& k : m_->blk)
        if (k.att && gpu::attn_len(k.att) != p) die("engine: restore_pos(%d) but an attention core holds %d rows", p, gpu::attn_len(k.att));
    pos_ = p;
    logits_state_ = 0;
    mtp_cancel_();
    if (m_->mt) { if (mtp_rows) m_->mt->restored(p); else m_->mt->reset(); }
    h2_skip_ = h2_backoff_ = 0;
    dh_skip_ = dh_backoff_ = 0;
    cert_abort();
    // the rest of what reset() does besides emptying the cores, so that a session can be loaded over a LIVE
    // conversation without a reset() first (session_load verifies the file before it touches a core: a refused file
    // then leaves the running conversation intact): the provider is told that another sequence starts (a no-op right
    // after a reset()). The slab is NOT grown back here: the caller does it (regrow_slab) when the load released VRAM
    // and not when it took some through a hand-over, whose margin (handover_bytes) would be undone at once.
    if (opt_.kv_reserve > 0) can_hold(opt_.kv_reserve);      // (no room: the caches grow with the text)
    if (prov_) prov_->sequence_reset();
}

void Engine::state_save(std::vector<f32>& v) {
    const std::vector<gpu::GdpCore*> cs = gdp_cores();
    size_t n = 0;
    for (gpu::GdpCore* g : cs) n += gpu::gdp_state_floats(g);
    v.resize(n);
    mtp_cancel_();
    gpu::sync();
    f32* p = v.data();
    for (gpu::GdpCore* g : cs) {
        const gpu::GdpDims& d = gpu::gdp_dims(g);
        const size_t s = (size_t)d.heads * d.dv * d.dk, all = gpu::gdp_state_floats(g);
        gpu::download(p, gpu::gdp_S(g), s * sizeof(f32));
        if (all > s) gpu::download(p + s, gpu::gdp_hist(g), (all - s) * sizeof(f32));
        p += all;
    }
}
void Engine::rewind(const std::vector<f32>& v, int pos) {
    const std::vector<gpu::GdpCore*> cs = gdp_cores();
    size_t n = 0;
    for (gpu::GdpCore* g : cs) n += gpu::gdp_state_floats(g);
    if (v.size() != n || pos < 0 || pos > pos_) die("engine: rewind(%zu values, position %d) of a state of %zu at %d", v.size(), pos, n, pos_);
    mtp_cancel_();
    cert_abort();
    gpu::sync();
    const f32* p = v.data();
    for (gpu::GdpCore* g : cs) {
        const gpu::GdpDims& d = gpu::gdp_dims(g);
        const size_t s = (size_t)d.heads * d.dv * d.dk, all = gpu::gdp_state_floats(g);
        gpu::upload(gpu::gdp_S(g), p, s * sizeof(f32));
        if (all > s) gpu::upload(gpu::gdp_hist(g), p + s, (all - s) * sizeof(f32));
        p += all;
    }
    for (Blk& b : m_->blk) if (b.att) gpu::attn_truncate(b.att, pos);
    if (m_->mt) m_->mt->forget(pos);
    pos_ = pos;
    logits_state_ = 0;
}

void Engine::reset() {
    reset_state();
    if (opt_.kv_reserve > 0) can_hold(opt_.kv_reserve);      // (no room: the caches grow with the text)
    regrow_slab();                                   // caches released: give the VRAM back to the experts
    if (prov_) prov_->sequence_reset();
}

bool Engine::load_route_map(const std::string& path, std::string* why) {
    m_->guess.reset();
    if (cfg_.n_moe != RoutePred::O || cfg_.n_experts != RoutePred::E || cfg_.top_k != RoutePred::K || cfg_.dim != RoutePred::H) { *why = "it is for another model"; return false; }
    std::unique_ptr<RoutePred> g(new RoutePred);
    if (!g->load(path, why)) return false;
    m_->guess = std::move(g);
    return true;
}
bool Engine::route_map_ready() const { return m_->guess != nullptr; }

void Engine::set_mix0_cache(int entries) { mtp_cancel_(); gpu::sync(); m_->mix0.resize(entries); }

int Engine::regrow_slab() {
    if (!slab_ || slab_target_ <= 0 || !opt_.regrow) return 0;
    const int before = gpu::slab_slots(slab_);
    if (before >= slab_target_ || (prov_seen_ && !grow_)) return 0;
    Timer t;
    // whole chunks only while vram_reserve stays free; the caches' own headroom rule applies when they grow again
    const gpu::VramPhysRule phys;                    // (also at the end of an ingestion, which runs under today's rule)
    const int added = gpu::slab_grow(slab_, slab_target_, grow_reserve_());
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
    if (!want_logits && !m.mt) return 0;
    memcpy(rd[0].r, m.r_out, sizeof(rd[0].r));
    rd[0].gain = m.g_out;
    rd[0].out = m.hout;
    return 1;
}

void Engine::tr(const std::string& key, unsigned long long src, size_t n) {
    std::vector<f32>& v = trace_.f[key];
    v.resize(n);
    gpu::download(v.data(), (dptr)src, n * sizeof(f32));
}

const f32* Engine::step(int token, bool want_logits) { return step_impl(token, nullptr, want_logits, false, 0.0f); }

const f32* Engine::step_embed(const f32* embed, bool want_logits) {
    if (!embed) die("engine: step_embed called with null embedding");
    return step_impl(0, embed, want_logits, false, 0.0f);
}

const LogitCands* Engine::step_embed_cands(const f32* embed, f32 delta) {
    if (!embed) die("engine: step_embed_cands called with null embedding");
    if (!(delta <= 0.0f)) die("engine: step_embed_cands delta = %g must be <= 0", (double)delta);
    step_impl(0, embed, true, true, delta);
    return logits_state_ == 2 && cands_.n >= 0 ? &cands_ : nullptr;
}

const LogitCands* Engine::step_cands(int token, f32 delta) {
    if (!(delta <= 0.0f)) die("engine: step_cands delta = %g must be <= 0", (double)delta);
    step_impl(token, nullptr, true, true, delta);
    return logits_state_ == 2 && cands_.n >= 0 ? &cands_ : nullptr;
}

bool Engine::borrow_vram_begin(size_t bytes) {
    mtp_cancel_();
    gpu::sync();
    if (prov_) { prov_->ingest_begin(); prov_->ingest_vram_loan(); }
    if (!borrow_) borrow_.reset(new gpu::VramBudgetRule);
    ensure_free(bytes + opt_.vram_reserve);
    // ensure_free gives what the slab can give: without a slab, with a provider that cannot vacate, or with the slab
    // already empty, the memory is NOT there, and gpu::alloc would then take it from the reserve (the desktop's)
    return gpu::mem_free() >= bytes + opt_.vram_reserve;
}

void Engine::borrow_vram_end() {
    gpu::sync();
    borrow_.reset();
    regrow_slab();
    if (prov_) prov_->ingest_end(nullptr, 0, nullptr, 0);
}

// ------------------------------------------------------------------------------------------------ draft head
// docs/HOW-IT-WORKS.md. The certified pass of a window of four states is cut into kCertPass pieces of rows and two pieces with
// the selections (two states each); at most kCertPerGate of them in front of a gate (measured: five cost time).
static const int kCertPass = 9, kCertPerGate = 3;
// EngineOptions::chain_gates: blocks per graph; a new graph is queued when fewer than kChainLow gates are left
static const int kChainBlocks = 4, kChainLow = 2;
// EngineOptions::late_lookahead: RAM residents named per token, and how far below the top_k-th predicted key they may lie
static const int kLateNames = 10;
static const f32 kLateMargin = 0.012f;

// {count, maximum, status, selected}, pairs -> ascending ids. False when they do not decide (status, more than cap)
static bool read_cands(const u32* rec, int cap, std::vector<std::pair<u32, u32>>& tmp, std::vector<int>& id, std::vector<f32>& val, LogitCands* out) {
    const u32 total = rec[0];
    if (rec[2] != 0 || total > (u32)cap) return false;
    tmp.resize(total);
    for (u32 i = 0; i < total; i++) tmp[i] = {rec[4 + 2 * (size_t)i], rec[5 + 2 * (size_t)i]};
    std::sort(tmp.begin(), tmp.end());
    for (u32 i = 0; i < total; i++) {
        id[i] = (int)tmp[i].first;
        memcpy(&val[i], &tmp[i].second, 4);
    }
    out->n = (int)total;
    memcpy(&out->max, &rec[1], 4);
    out->id = id.data();
    out->val = val.data();
    return true;
}

const LogitCands* Engine::step_draft(int token, f32 delta, int bank, int v, bool* exact) {
    dh_slot_(bank, v, delta);
    step_impl(token, nullptr, true, true, delta);
    dh_bank_ = -1;
    *exact = !dh_drafted_;
    return logits_state_ == 2 && cands_.n >= 0 ? &cands_ : nullptr;
}

void Engine::dh_slot_(int bank, int v, f32 delta) {
    if (!dh_on_) die("engine: step_draft without the draft head (%s)", dh_why_.c_str());
    if (bank < 0 || bank > 1 || v < 0 || v > 3 || !(delta <= 0.0f)) die("engine: step_draft(bank %d, state %d, delta %g)", bank, v, (double)delta);
    dh_bank_ = bank;
    dh_v_ = v;
    dh_drafted_ = false;
}

// ------------------------------------------------------------------------------------------------ two tokens per step
// docs/DESIGN.md. step_impl with two rows: every kernel of the step takes both tokens, row 0 with exactly the inputs and
// the arithmetic of a step of its own, row 1 behind it. The mixers write their state after row 1 in place and the state after
// row 0 into pr_st; the attention caches hold both rows (dropping row 1 is a shorter length). The head runs per row: row 0's
// in step_pair, row 1's only in pair_keep.
bool Engine::pair_ready(std::string* why) const {
    const char* w = !opt_.two_rows ? "the engine was built without two_rows" : opt_.trace ? "trace mode" : opt_.sched != 1 ? "schedule \"old\"" :
                    !opt_.rank_sum ? "rank_sum off" : opt_.time_attn ? "time_attn" : hook_ ? "a route hook is set" : rec_ ? "a recording is on" :
                    !m_->has_moe ? "no MoE block" : !prov_ || !prov_->ranked() || prov_->max_rows() < 2 ? "the expert provider takes one token per step" :
                    pos_ + 2 > opt_.max_ctx ? "fewer than two free positions" : nullptr;
    if (why) *why = w ? w : "";
    return !w;
}

bool Engine::rows_ready(std::string* why) const {
    const char* w = m_->mt ? "the MTP head is in use" : opt_.max_rows < 2 ? "the engine was built for one row" : opt_.sched != 1 ? "schedule \"old\"" : opt_.trace ? "trace mode" :
                    opt_.time_attn ? "time_attn" : !opt_.rank_sum ? "rank_sum off" : !opt_.fuse ? "fuse off" : hook_ ? "a route hook is set" : !m_->has_moe ? "no MoE block" :
                    !prov_ || !prov_->ranked() || prov_->max_rows() < opt_.max_rows || cfg_.top_k > 32 ? "the expert provider takes one token per step" : nullptr;
    if (why) *why = w ? w : "";
    return !w;
}

const LogitCands* Engine::step_pair(int t0, int t1, f32 delta) {
    std::string why;
    if (!pair_ready(&why)) die("engine: step_pair: %s", why.c_str());
    if (!(delta <= 0.0f)) die("engine: step_pair delta = %g must be <= 0", (double)delta);
    if (t1 < 0) die("engine: step_pair: token id %d", t1);
    step_impl(t0, nullptr, true, true, delta, t1);
    stats_.pair.steps++;
    return logits_state_ == 2 && cands_.n >= 0 ? &cands_ : nullptr;
}

const LogitCands* Engine::pair_keep(f32 delta) {
    if (!pair_open_) die("engine: pair_keep without step_pair");
    if (!(delta <= 0.0f)) die("engine: pair_keep delta = %g must be <= 0", (double)delta);
    Impl& m = *m_;
    m.t_last = std::chrono::steady_clock::now();
    pair_open_ = false;
    if (m.mt) m.mt->feed(pos_, pair_tok_, m.emb_h + cfg_.dim);
    pos_++;
    logits_state_ = 0;
    m.hcur = m.hout + (dptr)cfg_.dim * 4;
    arm_pos_ = pos_;
    {
        gpu::GraphScope gs(opt_.graphs, 4u << 10);
        head_(0, true, delta);
    }
    arm_pos_ = -1;
    prov_->pair_done(true);
    if (m.pair_guessed && m.guess) m.guess->keep();
    stats_.tokens++;
    stats_.pair.kept++;
    return logits_state_ == 2 && cands_.n >= 0 ? &cands_ : nullptr;
}

void Engine::pair_drop() {
    if (!pair_open_) die("engine: pair_drop without step_pair");
    pair_open_ = false;
    gpu::state_copy_run(m_->pr_sc, m_->pr_at, true);
    for (Blk& b : m_->blk) if (b.att) gpu::attn_truncate(b.att, pos_);
    if (m_->mt) m_->mt->forget(pos_);
    prov_->pair_done(false);
    stats_.pair.dropped++;
}

const LogitCands* Engine::step_pair_draft(int t0, int t1, f32 delta, int bank, int v, bool* exact) {
    dh_slot_(bank, v, delta);
    const LogitCands* r = step_pair(t0, t1, delta);
    dh_bank_ = -1;
    *exact = !dh_drafted_;
    return r;
}

const LogitCands* Engine::pair_keep_draft(f32 delta, int bank, int v, bool* exact) {
    dh_slot_(bank, v, delta);
    const LogitCands* r = pair_keep(delta);
    dh_bank_ = -1;
    *exact = !dh_drafted_;
    return r;
}

void Engine::pair_warm() {
    if (!pair_ready()) return;
    step_pair(0, 0, 0.0f);
    pair_drop();
    step_pair(0, 0, 0.0f);
    pair_keep(0.0f);
}

bool Engine::draft_step_(f32 delta) {
    Impl& m = *m_;
    if (dh_v_ == 3) cert_flush();         // the end of the window: its predecessor must be decided now
    gpu::draft_prepare(m.dm, m.hcur, m.dh_x4[dh_bank_] + (dptr)dh_v_ * (dptr)cfg_.dim * 4, m.dh_hn[dh_bank_] + 4 * (dptr)dh_v_);
    if (dh_skip_ > 0) { dh_skip_--; stats_.dh.skipped++; return false; }
    // rows within the sampler's own window plus a margin for the draft's error; when that holds too many rows, the same
    // ranking with one and two logits less, then the present head
    const int kRows = 16384;
    const f32 w0 = std::max(8.0f, 6.7f - delta);
    const dptr part = gpu::head2_part(m.h2_scr);
    gpu::draft_rank(m.dm, m.logits, part);
    const u32* rec = m.dh_out_h + 4 * m.dh_out_n;
    for (int t = 0; t < 3; t++) {
        gpu::head2_tail(m.h2, m.hcur, delta, w0 - (f32)t, m.logits, part, gpu::draft_parts(cfg_.vocab), m.h2_scr, kRows, m.dh_out_d + 16 * (dptr)m.dh_out_n, opt_.cand_cap,
                        gpu::draft_order(m.dm));
        gpu::signal_host(m.dh_flag_d + 64, ++m.dh_seq);
        if (t == 0) mtp_arm_(); else mtp_cancel_();
        gpu::flush();
        if (t == 0 && prov_) while (!prov_->beside_head() && *(volatile u32*)(m.dh_flag_h + 16) != m.dh_seq) _mm_pause();
        wait_flag(m.dh_flag_h + 16, m.dh_seq);
        if (rec[2] != 2) break;
        stats_.dh.retries++;
    }
    if (!read_cands(rec, opt_.cand_cap, m.h2_pairs, m.cand_id, m.cand_val, &cands_)) {
        mtp_cancel_();
        stats_.dh.wide++;
        dh_backoff_ = dh_backoff_ ? std::min(2 * dh_backoff_, 32) : 1;
        dh_skip_ = dh_backoff_;
        return false;
    }
    dh_backoff_ = 0;
    dh_drafted_ = true;
    logits_state_ = 2;
    h2_partial_ = true;                   // the device row holds the draft's values
    stats_.dh.steps++;
    stats_.dh.rows += rec[3];
    return true;
}

void Engine::cert_start(int bank, int n, f32 delta) {
    if (cert_left_ > 0) die("engine: cert_start while a certified pass is in progress");
    cert_bank_ = bank;
    cert_n_ = n;
    cert_delta_ = delta;
    cert_left_ = kCertPass + (n + 1) / 2;
    stats_.dh.passes++;
}

void Engine::cert_piece_() {
    Impl& m = *m_;
    gpu::GraphPause gp;                   // few and never the same ones: they stay out of the blocks' graphs
    const int V = cfg_.vocab, np = gpu::cert_parts(V), i = kCertPass + (cert_n_ + 1) / 2 - cert_left_;
    const dptr X4 = m.dh_x4[cert_bank_];
    if (i < kCertPass) gpu::cert_piece(m.h2, m.dm, X4, m.dh_hn[cert_bank_], m.dh_u4, m.dh_part4, i, kCertPass);
    else
        for (int v = 2 * (i - kCertPass); v < std::min(cert_n_, 2 * (i - kCertPass) + 2); v++)
            gpu::head2_tail(m.h2, X4 + (dptr)v * (dptr)cfg_.dim * 4, cert_delta_, 0.0f, m.dh_u4 + 4 * (dptr)V * (dptr)v, m.dh_part4 + 8 * (dptr)np * (dptr)v, np, m.h2_scr,
                            m.h2_cap2, m.dh_out_d + 4 * (dptr)m.dh_out_n * (dptr)v, opt_.cand_cap);
    if (--cert_left_ == 0) gpu::signal_host(m.dh_flag_d, ++m.dh_cseq);
}

void Engine::cert_flush() { for (; cert_left_ > 0; stats_.dh.at_end++) cert_piece_(); }

void Engine::cert_wait() {
    if (cert_left_ > 0) mtp_cancel_();    // the pieces queued now come behind the gate
    cert_flush();
    auto wait = [&] {
        if (*(volatile u32*)m_->dh_flag_h == m_->dh_cseq) { std::atomic_thread_fence(std::memory_order_acquire); return; }
        gpu::flush();
        wait_flag(m_->dh_flag_h, m_->dh_cseq);
    };
    wait();
    volatile u32* const missing = (volatile u32*)(m_->cw_h + 1);
    if (!*missing) return;
    mtp_cancel_();
    *missing = 0;                         // pieces beside a chained gate got no word in time and were left out: the whole pass again
    stats_.dh.repeated++;
    cert_left_ = kCertPass + (cert_n_ + 1) / 2;
    cert_flush();
    wait();
}

const LogitCands* Engine::cert_cands(int v) {
    Impl& m = *m_;
    return read_cands(m.dh_out_h + (size_t)v * m.dh_out_n, opt_.cand_cap, m.h2_pairs, m.ct_id, m.ct_val, &cert_cands_) ? &cert_cands_ : nullptr;
}

const f32* Engine::cert_row(int bank, int v) {
    mtp_cancel_();
    Impl& m = *m_;
    gpu::head2_full(m.h2, m.dh_x4[bank] + (dptr)v * (dptr)cfg_.dim * 4, m.logits);
    gpu::download(m.h_logits.data(), m.logits, (size_t)cfg_.vocab * sizeof(f32));
    logits_state_ = 0;                    // both logits rows belong to state v now, not to the last step
    stats_.dh.full++;
    return m.h_logits.data();
}

void Engine::ckpt_save(int k) {
    Impl& m = *m_;
    if (!pair_open_) { gpu::state_copy_run(m.dh_sc, m.dh_ck[k], false); return; }
    // the state after the first token is already in a buffer of its own, of the same layout: it becomes the checkpoint
    if (m.pr_at != m.pr_st) die("engine: ckpt_save twice with an undecided second token");
    std::swap(m.pr_st, m.dh_ck[k]);
}

void Engine::ckpt_load(int k, int pos) {
    if (pair_open_) { pair_open_ = false; prov_->pair_done(false); }
    mtp_cancel_();
    gpu::state_copy_run(m_->dh_sc, m_->dh_ck[k], true);
    for (Blk& b : m_->blk) if (b.att) gpu::attn_truncate(b.att, pos);
    if (m_->mt) m_->mt->forget(pos);
    pos_ = pos;
    logits_state_ = 0;
}

void Engine::draft_warm() {
    if (!dh_on_) return;
    ckpt_save(0);
    const int p = pos_;
    bool ex;
    step_draft(0, 0.0f, 0, 0, &ex);
    cert_start(0, 1, 0.0f);
    cert_wait();
    ckpt_load(0, p);
}

// ------------------------------------------------------------------------------------------------ MTP draft
MtpDraft* Engine::mtp() { return m_->mt; }
bool Engine::mtp_ready() const { return m_->mt != nullptr; }
void Engine::set_mtp(bool on) {
    pair_close_("set_mtp");
    mtp_cancel_();
    MtpDraft* const h = on ? m_->mtp.get() : nullptr;
    if (h == m_->mt || !m_->mtp) return;
    m_->mtp->reset();                    // what it knew of the text is out of date, or not wanted any more
    m_->mt = h;
}

gpu::AttCore* Engine::mtp_core_for_save() {
    pair_close_("mtp_core_for_save");
    mtp_cancel_();
    return m_->mt ? m_->mt->core_for_save(pos_) : nullptr;
}

// queues the candidates of the block's output x, and the flag that tells the host
void Engine::mtp_rank_(dptr x, f32 delta) {
    Impl& m = *m_;
    const int V = cfg_.vocab;
    if (m.dm.S) {
        // rows within the sampler's window plus a margin for the ranking's error; a state with more of them is no good guess
        const f32 kMargin = 2.0f;                       // 4 gave the same drafts, and none at one position in seven
        const dptr part = gpu::head2_part(m.mt_scr);
        gpu::draft_prepare(m.dm, x, m.mt_xs, m.mt_hn);
        const int k = m.dm.groups / 4;                  // a quarter of the vocabulary: 1 % of the guesses miss their best row
        if (k >= 4) gpu::draft_rank_some(m.dm, k, m.mt_z, part);
        else gpu::draft_rank(m.dm, m.mt_z, part);
        gpu::head2_tail(m.h2, x, delta, kMargin - delta, m.mt_z, part, k >= 4 ? k / 2 : gpu::draft_parts(V), m.mt_scr, kMtpRows, m.mt_out_d, opt_.cand_cap,
                        k >= 4 ? gpu::draft_order_some(m.dm, k) : gpu::draft_order(m.dm));
    } else {
        if (h2_on_) gpu::head2_select(m.h2, x, delta, m.logits, m.h2_scr, m.h2_cap2, m.mt_out_d, opt_.cand_cap);
        else {
            gpu::mv(m.out, x, m.logits, 1);
            gpu::logits_cand(m.logits, V, delta, m.cand_scr, m.mt_out_d, opt_.cand_cap);
        }
        if (logits_state_ == 2) h2_partial_ = true;     // the device row of the last step is gone: fetch_logits computes it again
    }
    gpu::signal_host(m.mt_flag_d, ++m.mt_seq);
}

// draft_step_ has queued the output head whose result is the token at arm_pos_: the MTP block for that token, behind a gate
void Engine::mtp_arm_() {
    Impl& m = *m_;
    if (!mtp_ahead_ || arm_pos_ < 0 || !m.mt || !m.dm.S || !m.mt->ready(arm_pos_)) return;
    gpu::MtpGate g;
    g.bell_d = m.mt_bell_d;
    g.res_d = m.mt_bell_d + 4;
    g.seq = ++m.mt_gate;
    g.sleep_ns = opt_.bell_sleep_ns;
    m.mt_armed = arm_pos_;
    m.mt_armed_delta = mtp_delta_;
    mtp_rank_(m.mt->draft_ahead(arm_pos_, g), mtp_delta_);
    stats_.mtp.ahead++;
}
// (its kernels run all the same, about 0.4 ms; without the bell they would first wait for the gate's time limit)
void Engine::mtp_cancel_() {
    Impl& m = *m_;
    if (m.mt_armed < 0) return;
    *m.mt_bell_h = m.mt_gate;
    m.mtp->ahead_drop(m.mt_armed);
    m.mt_armed = -1;
    stats_.mtp.lost++;
}

const LogitCands* Engine::mtp_draft(int token, f32 delta) {
    if (!m_->mt) die("engine: mtp_draft without the MTP head (%s)", mtp_on_ ? "switched off" : mtp_why_.c_str());
    pair_close_("mtp_draft");
    if (token < 0 || token >= cfg_.vocab || !(delta <= 0.0f)) die("engine: mtp_draft(%d, %g)", token, (double)delta);
    Impl& m = *m_;
    EngineStats::MtpStats& st = stats_.mtp;
    if (!m.mt->ready(pos_)) { st.none++; return nullptr; }
    Timer t;
    if (token != m.mt_emb_tok) { m.embedding(ck_, token, opt_.emb_cache, m.mt_emb.data()); m.mt_emb_tok = token; }
    bool ready = false;
    if (m.mt_armed == pos_ && m.mt_armed_delta == delta) {
        // the block has been queued behind the output head: it only waits for the token
        m.mt->ahead_token(token, m.mt_emb.data());
        std::atomic_thread_fence(std::memory_order_release);
        *m.mt_bell_h = m.mt_gate;
        m.mt_armed = -1;
        wait_flag(m.mt_flag_h, m.mt_seq);
        ready = m.mt_bell_h[1] == 2 * m.mt_gate;
        if (!ready) { m.mt->ahead_drop(pos_); st.lost++; }           // it came too late: again, without the gate
    } else mtp_cancel_();
    if (!ready) {
        gpu::GraphScope gs(opt_.graphs, 5u << 10);
        mtp_rank_(m.mt->draft(pos_, token, m.mt_emb.data()), delta);
        gpu::flush();
        wait_flag(m.mt_flag_h, m.mt_seq);
    }
    const bool ok = read_cands(m.mt_out_h, opt_.cand_cap, m.h2_pairs, m.mt_id, m.mt_val, &mtp_cands_);
    st.sec += t.sec();
    if (!ok) { st.none++; return nullptr; }
    st.drafts++;
    return &mtp_cands_;
}

void Engine::mtp_warm() {
    if (!m_->mt) return;
    reset();
    for (int i = 0; i < 4; i++) {
        step(0, false);
        if (i != 1) mtp_draft(0, 0.0f);                 // one and two pairs, then two that are only stored
    }
    step(0, false);
    step(0, false);
    m_->mt->core_for_save(pos_);
    gpu::sync();
}

const f32* Engine::fetch_logits() {
    if (logits_state_ == 0) return nullptr;
    if (logits_state_ == 2) mtp_cancel_();
    if (logits_state_ == 2) {
        Timer t;
        if (h2_partial_) {          // a two-pass step computed only the selected rows: the full pass first
            head_full_();
            h2_partial_ = false;
        }
        gpu::download(m_->h_logits.data(), m_->logits, (size_t)cfg_.vocab * sizeof(f32));
        stats_.sec[PH_LOGITS] += t.sec();
        stats_.cand_full++;
        logits_state_ = 1;
    }
    return m_->h_logits.data();
}

void Engine::head_full_() {
    Impl& m = *m_;
    if (h2_on_) gpu::head2_full(m.h2, m.hcur, m.logits);
    else gpu::mv(m.out, m.hcur, m.logits, 1);
}

// EngineOptions::head2_verify: the full pass on the same hidden state, then gpu::logits_cand on it (what the step
// returns without the two-pass head); the two-pass candidates must be the same rows with the same bits, and the maximum
void Engine::h2_verify_(f32 delta) {
    Impl& m = *m_;
    const int V = cfg_.vocab;
    head_full_();
    h2_partial_ = false;                 // the device row is now the full one
    gpu::logits_cand(m.logits, V, delta, m.cand_scr, m.cand_out, opt_.cand_cap);
    std::vector<u32> ref(gpu::cand_out_bytes(opt_.cand_cap) / 4);
    gpu::download(ref.data(), m.cand_out, ref.size() * 4);
    u32 b2;
    memcpy(&b2, &cands_.max, 4);
    if (ref[1] != b2) die("head2 verify (position %d): maximum 0x%08x, full pass + logits_cand 0x%08x", pos_, b2, ref[1]);
    if (ref[0] != (u32)cands_.n) die("head2 verify (position %d): %d candidates, full pass + logits_cand %u", pos_, cands_.n, ref[0]);
    for (int i = 0; i < cands_.n; i++) {
        u32 bv;
        memcpy(&bv, &cands_.val[i], 4);
        if (ref[4 + 2 * (size_t)i] != (u32)cands_.id[i] || ref[5 + 2 * (size_t)i] != bv)
            die("head2 verify (position %d): candidate %d is (%d, 0x%08x), full pass + logits_cand (%u, 0x%08x)", pos_, i, cands_.id[i], bv, ref[4 + 2 * (size_t)i],
                ref[5 + 2 * (size_t)i]);
    }
    stats_.h2_verified++;
}

// the queue is about to be submitted (flush, query, blocking download): the probed block that waits for it is told
void Engine::gap_submit_() {
    Impl& m = *m_;
    if (!m.gap_wait_submit) return;
    m.gap_pend.back().delay_us = 1e6 * std::chrono::duration<double>(std::chrono::steady_clock::now() - m.gap_h).count();
    m.gap_wait_submit = false;
}

// The end of a step whose logits are wanted: the output head on the hidden state m.hcur (the step's only row, or one of the
// two of step_pair). Returns the host logits row, or nullptr with cand_mode (then cands_).
const f32* Engine::head_(int token, bool cand_mode, f32 cand_delta) {
    const ModelConfig& c = cfg_;
    Impl& m = *m_;
    const bool trace = opt_.trace;
    const f32* result = nullptr;
    auto lap = [&](Phase ph) {
        auto t = std::chrono::steady_clock::now();
        stats_.sec[ph] += std::chrono::duration<double>(t - m.t_last).count();
        m.t_last = t;
    };
    h2_partial_ = false;
    bool h2_done = false;
    if (dh_bank_ >= 0 && cand_mode && !trace) {
        lap(PH_QUEUE);
        h2_done = draft_step_(cand_delta);
        lap(PH_LOGITS);
    }
    // after a step whose two-pass work was wasted (selection over capacity or void, or more candidates than cand_cap:
    // the full pass ran as well) the coarse pass of the next steps is skipped: 1, 2, 4 .. 32 steps, until a step's
    // candidates come from the two passes again; only which path computes the candidates changes, never the candidates
    if (cand_mode && !trace && h2_on_ && h2_skip_ > 0 && cand_delta != h2_skip_delta_) h2_skip_ = h2_backoff_ = 0;
    if (h2_done) {
        // the draft's candidates
    } else if (cand_mode && !trace && h2_on_ && h2_skip_ > 0) {
        h2_skip_--;
        stats_.h2_skipped++;
    } else if (cand_mode && !trace && h2_on_) {
        // two-pass head: coarse pass, certified selection, exact re-scoring and logits_cand's rule on the GPU (the
        // same candidates, maximum and values as below, in another order); the header + the first pairs in one download
        gpu::head2_select(m.h2, m.hcur, cand_delta, m.logits, m.h2_scr, m.h2_cap2, m.cand_out, opt_.cand_cap);
        lap(PH_QUEUE);
        gap_submit_();
        const int first = std::min(opt_.cand_cap, 254);       // 16 + 254 * 8 = 2048 bytes
        gpu::download(m.h_cand.data(), m.cand_out, gpu::cand_out_bytes(first));
        const u32 total = m.h_cand[0], status = m.h_cand[2], selected = m.h_cand[3];
        stats_.h2_steps++;
        if (status == 0) {
            f32 mx;
            memcpy(&mx, &m.h_cand[1], 4);
            stats_.cand_steps++;
            stats_.h2_rows += selected;
            int k = 0;
            while (k < EngineStats::H2H - 1 && (1u << k) < selected) k++;
            stats_.h2_hist[k]++;
            logits_state_ = 2;
            h2_partial_ = true;           // the device row holds the coarse bounds, not the logits
            h2_done = true;
            static FILE* hdump = [] { const char* e = getenv("NC_HDUMP"); return e ? fopen(e, "wb") : nullptr; }();
            if (hdump) {              // measurement only: {position, token fed, final hidden state}
                std::vector<f32> hv((size_t)c.dim);
                gpu::download(hv.data(), m.hcur, hv.size() * 4);
                const int hd[2] = {pos_, token};
                fwrite(hd, 4, 2, hdump);
                fwrite(hv.data(), 4, hv.size(), hdump);
                fflush(hdump);
            }
            if (total <= (u32)opt_.cand_cap) {
                if (total > (u32)first)
                    gpu::download(m.h_cand.data() + 4 + 2 * (size_t)first, m.cand_out + 16 + 8 * (dptr)first, 8 * ((size_t)total - (size_t)first));
                m.h2_pairs.resize(total);
                for (u32 i = 0; i < total; i++) m.h2_pairs[i] = {m.h_cand[4 + 2 * (size_t)i], m.h_cand[5 + 2 * (size_t)i]};
                std::sort(m.h2_pairs.begin(), m.h2_pairs.end());       // ascending ids, as gpu::logits_cand (rows are distinct)
                for (u32 i = 0; i < total; i++) {
                    m.cand_id[i] = (int)m.h2_pairs[i].first;
                    memcpy(&m.cand_val[i], &m.h2_pairs[i].second, 4);
                }
                cands_.n = (int)total;
                cands_.max = mx;
                cands_.id = m.cand_id.data();
                cands_.val = m.cand_val.data();
                stats_.cand_total += total;
                stats_.cand_fit++;
                h2_backoff_ = 0;
                if (opt_.head2_verify) h2_verify_(cand_delta);
            } else {
                cands_ = LogitCands();
                cands_.n = -1;               // too many: step_cands returns nullptr, fetch_logits runs the full pass
                h2_backoff_ = h2_backoff_ ? std::min(2 * h2_backoff_, 32) : 1;
                h2_skip_ = h2_backoff_;
                h2_skip_delta_ = cand_delta;
            }
            lap(PH_LOGITS);
        } else {
            if (status == 1) stats_.h2_full_flag++;
            else stats_.h2_full_cap++;
            h2_backoff_ = h2_backoff_ ? std::min(2 * h2_backoff_, 32) : 1;
            h2_skip_ = h2_backoff_;
            h2_skip_delta_ = cand_delta;
        }
    }
    if (!h2_done) head_full_();
    if (h2_done) {
        // candidates set above
    } else if (cand_mode && !trace) {
        // candidate selection on the GPU; the header + the first candidates in one download
        gpu::logits_cand(m.logits, c.vocab, cand_delta, m.cand_scr, m.cand_out, opt_.cand_cap);
        lap(PH_QUEUE);
        gap_submit_();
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
        gap_submit_();
        gpu::download(m.h_logits.data(), m.logits, (size_t)c.vocab * sizeof(f32));
        lap(PH_LOGITS);
        if (trace) {
            tr("h", m.hcur, (size_t)c.dim);
            trace_.f["logits"] = m.h_logits;
        }
        result = m.h_logits.data();
        logits_state_ = 1;
    }
    stats_.logit_steps++;
    return result;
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
//   EngineOptions::early_flush (off by default): the post-expert kernels (routed sum + norm, up, tail write) are
//   submitted as soon as they are queued instead of with the next block's router. Measured SLOWER (+0.36 to +0.40 ms per
//   generated token, docs/DESIGN.md "Early flush"): the GPU then waits ~22 us per such block for the next block's work,
//   and the ~10 us it waits today in front of the post-expert kernels of the blocks whose CPU part finishes first does
//   not go away.
//   Host-memory hazards of D: the host overwrites the router buffer / a z_cpu row / the embedding row only after a
//   flag spin of a LATER to_host returned, and that to_host is queued after every kernel that reads the previous
//   content (same stream, FIFO): the next MoE block's spin for the router buffer and for z_cpu (rows per ordinal, the
//   same row is rewritten one token later), the first MoE block's spin of the step for the embedding (used only when
//   a MoE block is run: Impl::has_moe).
const f32* Engine::step_impl(int token, const f32* embed_override, bool want_logits, bool cand_mode, f32 cand_delta, int token1) {
    const ModelConfig& c = cfg_;
    Impl& m = *m_;
    pair_close_("a step");
    // two rows (step_pair, which has checked that this step can take them): every buffer below then holds one row per token
    const int B = token1 >= 0 ? 2 : 1;
    const bool two = B == 2;
    mtp_cancel_();
    const size_t EL = (size_t)c.n_experts + (size_t)c.latent;                    // floats of a router output row
    const size_t la_off = two ? (2 * EL + 3) & ~(size_t)3 : m.la_off;             // predicted logits behind them: [depth][row][experts]
    const size_t kl_all = (size_t)m.rows * (size_t)std::max(c.top_k, 1) * (size_t)c.latent;     // CPU rows of one MoE ordinal in yc
    const int H = c.dim;
    const f32 eps = c.norm_eps;
    const bool trace = opt_.trace;
    if (!embed_override && (token < 0 || token >= c.vocab)) die("engine: token id %d out of range (vocabulary %d)", token, c.vocab);
    if (token1 >= c.vocab) die("engine: token id %d out of range (vocabulary %d)", token1, c.vocab);
    if (pos_ + B > opt_.max_ctx) die("engine: context full (%d tokens, max_ctx = %d)", pos_, opt_.max_ctx);
    if (rows_n_) die("engine: a pass of several rows is still open (Engine::rows_end)");
    if (trace) { trace_.f.clear(); trace_.i.clear(); }
    const u64 launches0 = gpu::launch_count();
    logits_state_ = 0;
    step_token_ = embed_override ? -1 : token;
    PassRecord* const rec = rec_;
    if (rec) {
        rec->pos = pos_;
        rec->token = embed_override ? -1 : token;
        rec->n_sel = rec->attention && !rec->attn_blocks.empty() && pos_ + B > c.idx_topk ? c.idx_topk : 0;
        rec->sel = rec->n_sel ? m.sel_h : nullptr;
    }

    auto now = [] { return std::chrono::steady_clock::now(); };
    m.t_last = now();
    auto lap = [&](Phase ph) {
        auto t = now();
        stats_.sec[ph] += std::chrono::duration<double>(t - m.t_last).count();
        m.t_last = t;
    };
    auto pre = [](int b, const char* leaf) { return strf("b%d.%s", b, leaf); };
    // gap probe (EngineOptions::gap_probe): the blocks of the previous step (everything it queued has been submitted:
    // its end downloaded the logits or flushed the queue)
    if (!m.gap_pend.empty()) {
        gpu::event_wait(m.gap_ev[(size_t)m.gap_pend.back().ord].r);
        EngineStats::GapStats& gs = stats_.gap;
        for (const Impl::GapRec& g : m.gap_pend) {
            const Impl::GapEv& e = m.gap_ev[(size_t)g.ord];
            double ab = 1e3 * (double)gpu::event_ms(e.a, e.b), bc = 1e3 * (double)gpu::event_ms(e.b, e.c);
            const double cr = 1e3 * (double)gpu::event_ms(e.c, e.r);
            if (g.bell) {                  // behind a gate: its wait is GPU time spent waiting for the CPU rows
                const double sp = std::min(bc, (double)((volatile u32*)m.bspin_h)[g.ord]);
                ab += sp;
                bc -= sp;
                gs.bell_blocks++;
            }
            gs.blocks++;
            gs.idle_before_us += ab;
            gs.post_us += bc;
            gs.idle_after_us += cr;
            gs.host_delay_us += g.delay_us;
            if (g.late) { gs.late++; gs.idle_before_late_us += ab; gs.host_delay_late_us += g.delay_us; }
            gs.hist[ab < 5 ? 0 : ab < 10 ? 1 : ab < 20 ? 2 : ab < 50 ? 3 : ab < 200 ? 4 : 5]++;
        }
        m.gap_pend.clear();
        m.t_last = now();                  // the wait above is not a phase of this step
    }
    m.gap_wait_submit = false;
    m.gap_wait_r = -1;
    auto gap_submit = [&] { gap_submit_(); };
    // the kernel queued next follows the probed block's post-expert kernels: its R event goes in front of it
    auto gap_r = [&] {
        if (m.gap_wait_r < 0) return;
        gpu::record(m.gap_ev[(size_t)m.gap_wait_r].r);
        m.gap_wait_r = -1;
    };
    // progressive caches: commit what this token needs NOW, before any expert of the step is routed. A growth step that
    // does not fit calls the allocation hook (Engine::handover), which may vacate and release slab slots: here no
    // begin() is open and every kernel that reads a slot of an earlier step is waited for by the release.
    if (opt_.vram_floor) keep_floor();
    if (opt_.kv_grow) kv_commit(pos_ + B);
    // the provider may pause the lookahead for a token (nothing worth predicting): then nothing extra is queued
    const bool sD = opt_.sched == 1 && !trace;            // schedule D for this step (per block: not around a timed attention mixer)
    const bool late_can = opt_.late_lookahead && m.hints && sD && opt_.bell && opt_.flush && !opt_.time_attn;
    const bool la_on = lookahead_active() && (!prov_ || (prov_->wants_prefetch() && (!late_can || prov_->long_prompt())));
    const bool late = late_can && prov_ && !la_on;
    if (la_on) { m.stamp++; stats_.la_tokens++; }
    if (prov_) prov_->swap_between_steps(opt_.chain_gates);
    const bool fz = opt_.fuse;
    m.fold = fz && la_on;
    m.la_folded = -1;
    m.la_step = la_on;
    const bool rk = opt_.rank_sum && prov_ && prov_->ranked();      // rank-order routed sum in this step
    m.hout = m.mt ? m.mt->hidden_at(pos_, B) : m.h;
    u32 gmask[2] = {0, 0};                                           // per row: positions served by the GPU in the current block

    // EngineOptions::graphs: from here to the end of the step the launches are held, and go out as graphs at every flush, copy or
    // event (gpu/graph.h). The key only sorts them; what is compared is every kernel and every argument
    auto gkey = [&](u32 part, int b) { return part << 10 | (two ? 512u : 0u) | (u32)b; };
    gpu::GraphScope gscope(opt_.graphs && sD && rk && !opt_.gap_probe && !opt_.time_attn, gkey(0, 0));
    // embedding row -> the three streams -> entry reads of block 0
    const bool emb_mapped = sD && m.has_moe;
    if (embed_override) memcpy(emb_mapped ? m.emb_h : m.h_emb.data(), embed_override, (size_t)H * sizeof(f32));
    else m.embedding(ck_, token, opt_.emb_cache, emb_mapped ? m.emb_h : m.h_emb.data());
    if (two) m.embedding(ck_, token1, opt_.emb_cache, m.emb_h + H);       // (schedule D with a MoE block: emb_mapped)
    if (!emb_mapped) gpu::upload(m.emb, m.h_emb.data(), (size_t)H * sizeof(f32));
    const dptr emb = emb_mapped ? m.emb_d : m.emb;
    if (m.mt) m.mt->feed(pos_, embed_override ? -1 : token, emb_mapped ? m.emb_h : m.h_emb.data());
    lap(PH_EMBED);
    gpu::Read rd[4];
    int nr = next_reads(-1, want_logits, rd);
    if (fz) gpu::streams_init_read(m.S, emb, B, H, rd, nr, eps);
    else {
        gpu::streams_init(m.S, emb, B, H);
        gpu::residual(m.S, B, H, 0, 0, nullptr, nullptr, rd, nr, eps);
    }
    if (trace) tr("emb", emb, (size_t)H);

    // ---- pieces of a block, shared by both orders
    // the mixer of block b: m.x -> m.u
    // EngineOptions::gpu_reader_mb, only where the launches are held for a graph
    const bool reader = opt_.gpu_reader_mb > 0 && gpu::graph_open();
    const bool beside = reader && opt_.chain_gates;       // EngineOptions::chain_gates: more kernels beside the main sequence of a graph
    // weight run-ahead (EngineOptions::gpu_ahead): what the kernel queued next prefetches
    const int ahm = reader ? opt_.gpu_ahead & ~(1 | 4) : opt_.gpu_ahead;
    const size_t ah_mix = (size_t)opt_.gpu_ahead_mix_mb << 20;
    auto ahead_mixer = [&](int b, size_t bytes) {
        if (b >= n_run_) return;
        const Blk& k = m.blk[(size_t)b];
        gpu::run_ahead_mat(k.spec.mixer == 'M' ? k.wqkvg : k.wqkv, bytes);
    };
    auto ahead_next = [&](int b) {                       // the first weights of the block after b
        if (b + 1 >= n_run_) return;
        const Blk& k = m.blk[(size_t)b + 1];
        if (k.spec.ffn == 'E') gpu::run_ahead_mat(k.gate_down);
        else ahead_mixer(b + 1, ah_mix);
    };
    // what runs behind the experts of block b, read beside the routed sum and the small kernels after it: the up projection, the
    // next router, and every second piece of the next mixer matrix. The mixer product then finds cached and uncached rows side by
    // side, which was faster than a cached front half
    // `behind`: in a chain the reader begins with the gate, as it does where the gate begins the graph
    auto read_behind_experts = [&](int b, bool behind = false) {
        if (!reader || b + 1 >= n_run_) return;
        gpu::L2Range r[3];
        int n = 0;
        auto whole = [&](const gpu::Mat& W) {
            const size_t bytes = ((size_t)W.rows * gpu::mat_row_bytes(W)) & ~(size_t)31;
            if (W.w && bytes) r[n++] = {W.w, bytes, 1u << 20, 1u << 20};
        };
        const Blk &k = m.blk[(size_t)b], &t = m.blk[(size_t)b + 1];
        whole(k.up);
        if (t.spec.ffn == 'E') whole(t.gate_down);
        const gpu::Mat& W = t.spec.mixer == 'M' ? t.wqkvg : t.wqkv;
        if (const size_t piece = W.w ? 4 * gpu::mat_row_bytes(W) : 0; piece && piece % 32 == 0) {      // four rows
            const u32 every = beside ? 3 : 2;
            const size_t pieces = std::min((size_t)opt_.gpu_reader_mb * 1000000 / piece, (size_t)W.rows / (4 * every));
            if (pieces) r[n++] = {W.w, pieces * piece, (u32)piece, (u32)(every * piece)};
        }
        gpu::read_aside(r, n, behind, beside ? 20 : 12);
    };
    // behind the large product of block b, beside its state step: what the block reads next, its output projection and the first matrix
    // of its FFN; without FFN the next block's router and every third piece of its mixer matrix
    auto read_behind_mixer = [&](int b) {
        const Blk& k = m.blk[(size_t)b];
        const bool moe = k.spec.ffn == 'E', dense = !moe && k.spec.ffn != 0;
        if (!beside || (moe && k.spec.mixer != 'M')) return;      // (an attention step leaves no room for it: slower)
        gpu::L2Range r[3];
        int n = 0;
        auto whole = [&](const gpu::Mat& W, size_t most) {
            const size_t bytes = std::min(most, ((size_t)W.rows * gpu::mat_row_bytes(W)) & ~(size_t)31);
            if (W.w && bytes) r[n++] = {W.w, bytes, 1u << 20, 1u << 20};
        };
        whole(k.wo, ~(size_t)0);
        if (moe) whole(k.sw1, ~(size_t)0);
        else if (dense) whole(k.w1, (size_t)12 << 20);
        else if (b + 1 < n_run_) {
            const Blk& t = m.blk[(size_t)b + 1];
            if (t.spec.ffn == 'E') whole(t.gate_down, ~(size_t)0);
            const gpu::Mat& W = t.spec.mixer == 'M' ? t.wqkvg : t.wqkv;
            if (const size_t piece = W.w ? 4 * gpu::mat_row_bytes(W) : 0; piece && piece % 32 == 0)
                if (const size_t pieces = std::min((size_t)opt_.gpu_reader_mb * 1000000 / piece, (size_t)W.rows / 12)) r[n++] = {W.w, pieces * piece, (u32)piece, (u32)(3 * piece)};
        }
        if (moe || dense) gpu::read_aside(r, n, true, 8, 2);
        else gpu::read_aside(r, n, true, 20, 4);
    };
    // block 0 on a plain step: its input depends on the token only. The product [qkvg | db] of row r from the table, or
    // computed and stored; the bits are the kernel's own either way. Returns where the rows are (one row: the table itself)
    const bool mix0 = m.mix0.n > 1 && !trace && !embed_override;
    auto queue_mix0 = [&](const Blk& k) -> dptr {
        int e[2] = {0, 0};
        bool hit[2] = {true, true};
        for (int r = 0; r < B; r++) {
            e[r] = m.mix0.find(r ? token1 : token, &hit[r]);
            (hit[r] ? stats_.mix0_hits : stats_.mix0_miss)++;
        }
        if (!two && hit[0]) return m.mix0.entry(e[0]);
        const int R = m.mix0.R;
        auto row = [&](int r) { return m.qkvg + (dptr)((size_t)r * (size_t)R * sizeof(f32)); };
        if (two && !hit[0] && !hit[1]) gpu::mv(k.wqkvg, m.x, m.qkvg, 2);
        else for (int r = 0; r < B; r++) if (!hit[r]) gpu::mv(k.wqkvg, m.x + (dptr)((size_t)r * (size_t)H * sizeof(f32)), row(r), 1);
        for (int r = 0; r < B; r++) if (!hit[r]) gpu::copy_floats(row(r), m.mix0.entry(e[r]), R);
        for (int r = 0; r < B; r++) if (hit[r]) gpu::copy_floats(m.mix0.entry(e[r]), row(r), R);
        return m.qkvg;
    };
    // EngineOptions::expert_tail, block tail_b (-1: none): what the second stream runs may start behind the mixer's large product
    int tail_b = -1;
    auto tail_anchor = [&](int b, bool before = false) {      // before: the call in front of the product
        if (b != tail_b || before != (m.tl.side && beside)) return;
        if (m.tl.side) { gpu::graph_fork(); return; }
        gpu::record(m.tl.mix);
        gpu::stream_wait(m.tl.s, m.tl.mix);
    };
    auto queue_mixer = [&](int b) {
        Blk& k = m.blk[(size_t)b];
        const bool tab = b == 0 && mix0;
        tail_anchor(b, true);
        if (k.spec.mixer == 'M') {
            if (two) {
                // row b: [qkvg | db] of token b (fused), or the two matrices' own rows
                const gpu::GdpDims& gd = gpu::gdp_dims(k.gdp);
                if (tab) queue_mix0(k);
                else gpu::mv(k.wqkvg, m.x, m.qkvg, B);
                tail_anchor(b);
                read_behind_mixer(b);
                if (!k.db_fused) gpu::mv(k.wdb, m.x, m.db, B);
                if (ahm & 8) gpu::run_ahead_mat(k.wo);
                gpu::gdp_step_pair(k.gdp, m.qkvg, k.db_fused ? m.qkvg + (dptr)gd.qkvg_cols() * sizeof(f32) : m.db, m.y,
                                   k.wqkvg.rows, k.db_fused ? k.wqkvg.rows : k.wdb.rows, m.pr_st + m.pr_off[(size_t)b].first, m.pr_st + m.pr_off[(size_t)b].second);
            } else if (k.db_fused) {
                dptr qk = m.qkvg;
                if (tab) qk = queue_mix0(k);
                else gpu::mv(k.wqkvg, m.x, m.qkvg, B);    // [qkvg | db]: B = 1, db is the tail of the row
                tail_anchor(b);
                read_behind_mixer(b);
                if (k.spec.ffn == 'E' && opt_.inject_mix > 0) gpu::nop_kernels(opt_.inject_mix);
                if (ahm & 8) gpu::run_ahead_mat(k.wo);
                gpu::gdp_step(k.gdp, qk, qk + (dptr)gpu::gdp_dims(k.gdp).qkvg_cols() * sizeof(f32), m.y, B);
            } else {
                gpu::mv(k.wqkvg, m.x, m.qkvg, B);
                tail_anchor(b);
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
            tail_anchor(b);
            read_behind_mixer(b);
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
            if (rec && rec->n_sel) {   // the same scratch, copied in stream order; repeated with the rest behind a gate that gave up
                const size_t n = (size_t)c.idx_topk;
                gpu::to_host(gpu::attn_dbg_sel(k.att), m.sel_d + (dptr)((size_t)m.rec_att[(size_t)b] * n * sizeof(int)), (int)n,
                             m.sel_d + (dptr)(rec->attn_blocks.size() * n * sizeof(int)), 1);
            }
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
    // split (EngineOptions::lookahead_split, schedule D): the router output is sent to the host between the two, with flag
    // m.flag_d = seq, the predicted logits behind them with flag m.flag2_d = seq
    auto queue_router = [&](int b, int* nla_out, bool split = false, u32 seq = 0) -> size_t {
        Blk& k = m.blk[(size_t)b];
        const int E = c.n_experts;
        gpu::mv(k.gate_down, m.xs, m.gd, B);
        if (split) gpu::to_host(m.gd, m.gd_d, B * (int)EL, m.flag_d, seq);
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
                gpu::mv(m.blk[(size_t)k.la_tgt[i]].gate, m.xla[i], m.gd + (dptr)(la_off + (size_t)i * (size_t)B * (size_t)E) * sizeof(f32), B);
        }
        *nla_out = nla;
        if (split && nla) {
            const dptr o = (dptr)la_off * sizeof(f32);
            gpu::to_host(m.gd + o, m.gd_d + o, nla * B * E, m.flag2_d, seq);
            m.la_seq = seq;
        }
        if (split || !nla) return (size_t)B * EL;
        return la_off + (size_t)nla * (size_t)B * (size_t)E;
    };
    // EngineOptions::warm_guess: the experts of the next MoE block, for the CPU helpers that have nothing to do
    RoutePred* const guess = opt_.warm_guess > 0 && sD && n_run_ == (int)m.blk.size() ? m.guess.get() : nullptr;
    auto guess_after = [&](int b) {
        const int o = m.blk[(size_t)b].spec.moe_ord;
        if (!guess || o + 1 >= RoutePred::O) return;
        const f32* s = guess->next(o, m.h_gd.data());
        if (two) { guess->next(o, m.h_gd.data() + EL, 1); s = guess->either(); }
        prov_->warm_hint(o + 1, s, B * opt_.warm_guess);
    };
    // routing of MoE block b from m.h_gd, provider.begin; returns n_gpu, sets *cpu
    auto route = [&](int b, int* n_gpu_out, bool* cpu_out) {
        Blk& k = m.blk[(size_t)b];
        const int E = c.n_experts, K = c.top_k, L = c.latent;
        for (int r = 0; r < B; r++)
            route_topk(m.h_gd.data() + (size_t)r * EL, k.rbias.empty() ? nullptr : k.rbias.data(), E, K, c.routed_scale, c.bias_in_score_space,
                       m.h_ids.data() + r * K, m.h_w.data() + r * K, nullptr, opt_.host_trim);
        if (hook_) hook_(b, m.h_gd.data(), m.h_ids.data(), m.h_w.data());
        gmask[0] = gmask[1] = 0;
        if (rk) {
            if (two) prov_->begin_pair(k.spec.moe_ord, m.h_ids.data(), K, m.g_slots, m.g_ranks);
            else prov_->begin_ranked(k.spec.moe_ord, m.h_ids.data(), K, m.g_slots, m.g_ranks);
            if (m.g_ranks.size() != m.g_slots.size()) die("engine: the provider returned %zu ranks for %zu GPU pairs", m.g_ranks.size(), m.g_slots.size());
            for (int q : m.g_ranks) {
                if (q < 0 || q >= B * K || ((gmask[q / K] >> (q % K)) & 1u)) die("engine: the provider returned an invalid or repeated GPU rank %d", q);
                gmask[q / K] |= 1u << (q % K);
            }
            stats_.ranked_blocks++;
        } else prov_->begin(k.spec.moe_ord, m.h_ids.data(), m.h_w.data(), K, m.g_slots, m.g_weights);
        if (rec && rec->experts) {
            const size_t at = (size_t)m.rec_moe[(size_t)b] * (size_t)K;
            u32 ssd = 0;
            const bool known = rk && prov_->miss_ranks(&ssd);
            for (int i = 0; i < K; i++) {
                rec->ids[at + (size_t)i] = (u16)m.h_ids[(size_t)i];
                rec->weights[at + (size_t)i] = m.h_w[(size_t)i];
                rec->tier[at + (size_t)i] = (u8)(rk && ((gmask[0] >> i) & 1u) ? PassRecord::VRAM : !known ? PassRecord::UNKNOWN
                                                 : ((ssd >> i) & 1u) ? PassRecord::SSD : PassRecord::RAM);
            }
        }
        const int n_gpu = (int)m.g_slots.size();
        if (n_gpu > B * K || (!rk && m.g_weights.size() != m.g_slots.size())) die("engine: the provider returned %d GPU pairs for top_k = %d", n_gpu, K);
        if (n_gpu > 0 && !slab_) die("engine: the provider returned GPU pairs but the engine has no slab (vram_slots = 0)");
        const bool cpu = prov_->has_cpu_work() || n_gpu == 0;       // n_gpu == 0: z comes entirely from finish() (zeros if nothing is pending)
        stats_.moe_blocks++;
        stats_.gpu_pairs += (u64)n_gpu;
        stats_.cpu_pairs += (u64)(B * K - n_gpu);
        if (cpu) stats_.cpu_blocks++;
        if (trace) {
            trace_.f[pre(b, "logits")].assign(m.h_gd.begin(), m.h_gd.begin() + E);
            trace_.f[pre(b, "r")].assign(m.h_gd.begin() + E, m.h_gd.begin() + E + L);
            trace_.i[pre(b, "ids")].assign(m.h_ids.begin(), m.h_ids.begin() + K);
            trace_.f[pre(b, "w")].assign(m.h_w.begin(), m.h_w.begin() + K);
        }
        *n_gpu_out = n_gpu;
        *cpu_out = cpu;
        if (guess) for (int r = 0; r < B; r++) guess->note(k.spec.moe_ord, m.h_ids.data() + r * K, r);
    };
    // r = the latent part of the gate_down output (E floats in: 16-byte aligned because E % 4 == 0)
    auto run_pair = [&](dptr gd, int n, const int* slots, const int* ranks) {
        m.g_rows.resize((size_t)n);
        for (int i = 0; i < n; i++) m.g_rows[(size_t)i] = ranks[i] / c.top_k;
        gpu::experts_run_y_pair(slab_, gd + (dptr)c.n_experts * sizeof(f32), (int)EL, m.yg, n, slots, m.g_rows.data(), ranks, c.act_clamp);
    };
    auto queue_experts = [&](int n_gpu) {
        if (n_gpu <= 0) return;
        if (two) run_pair(m.gd, n_gpu, m.g_slots.data(), m.g_ranks.data());
        else if (rk) gpu::experts_run_y(slab_, m.gd + (dptr)c.n_experts * sizeof(f32), m.yg, n_gpu, m.g_slots.data(), m.g_ranks.data(), c.act_clamp);
        else if (gpu::slab_cols(slab_)) die("engine: EngineOptions::slab_cols needs a provider with ranked() experts");
        else gpu::experts_run(slab_, m.gd + (dptr)c.n_experts * sizeof(f32), m.zg, B, &n_gpu, m.g_slots.data(), m.g_weights.data(), c.act_clamp);
    };
    // the lookahead's host part for MoE block b: recall of the earlier predictions for b, predictions for b's targets
    // recall of the predictions that earlier blocks made for block b (h_ids = what was really routed): statistics only.
    // EngineOptions::host_trim: counted after the block's CPU experts, when the engine thread has nothing else to do
    auto lookahead_recall = [&](int b) {
        const int E = c.n_experts, K = c.top_k;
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
    };
    auto lookahead_host = [&](int b) {
        Blk& k = m.blk[(size_t)b];
        lap(PH_QUEUE);
        const int E = c.n_experts;
        if (m.la_seq) {                    // lookahead_split: the predictions of this block, queued right behind its router
            int nla = 0;
            while (nla < opt_.lookahead_depth && k.la_tgt[nla] >= 0) nla++;
            wait_flag(m.flag2_h, m.la_seq);
            memcpy(m.h_gd.data() + la_off, m.gd_h + la_off, (size_t)nla * (size_t)B * (size_t)E * sizeof(f32));
            m.la_seq = 0;
        }
        if (!opt_.host_trim) lookahead_recall(b);
        // predictions for the next MoE block(s): keys like the real routing (host_trim: within kSigmoidApproxErr of them:
        // only a hint for the reads depends on them), top-P to the provider
        for (int d = 0; d < opt_.lookahead_depth && k.la_tgt[d] >= 0; d++) {
            const int tb = k.la_tgt[d];
            const Blk& t = m.blk[(size_t)tb];
            const int pd = d == 0 ? opt_.lookahead : opt_.lookahead2;
            for (int row = 0; row < B; row++) {          // two rows: the second one's keys only serve its hints
                const f32* lg = m.h_gd.data() + la_off + ((size_t)d * (size_t)B + (size_t)row) * (size_t)E;
                f32* pk = row ? m.la_key1.data() : m.la_key[d].data() + (size_t)tb * (size_t)E;
                const f32* bias = t.rbias.empty() ? nullptr : t.rbias.data();
                if (opt_.host_trim && c.bias_in_score_space && E % 8 == 0) {
                    const __m256 inf = _mm256_set1_ps(INFINITY);
                    for (int e = 0; e < E; e += 8) {
                        const __m256 x = _mm256_loadu_ps(lg + e);
                        __m256 v = sigmoid8(x);
                        if (bias) v = _mm256_add_ps(v, _mm256_loadu_ps(bias + e));
                        _mm256_storeu_ps(pk + e, _mm256_blendv_ps(v, inf, _mm256_or_ps(_mm256_cmp_ps(x, x, _CMP_UNORD_Q), _mm256_cmp_ps(v, v, _CMP_UNORD_Q))));
                    }
                } else for (int e = 0; e < E; e++) {
                    f32 v = (c.bias_in_score_space ? sigmoidf(lg[e]) : lg[e]) + (bias ? bias[e] : 0.0f);
                    if (v != v) v = INFINITY;
                    pk[e] = v;
                }
                top_p_ids(pk, E, pd, row ? m.la_ids2.data() : m.la_ids.data(), m.la_tmp);
            }
            m.la_stamp[d][(size_t)tb] = m.stamp;
            if (two) {                                    // both predictions, by rank, row 0 first (the provider skips repeats)
                int* o = m.la_ids2.data() + pd;
                for (int i = 0; i < pd; i++) { o[2 * i] = m.la_ids[(size_t)i]; o[2 * i + 1] = m.la_ids2[(size_t)i]; }
                prov_->prefetch(t.spec.moe_ord, o, 2 * pd);
            } else prov_->prefetch(t.spec.moe_ord, m.la_ids.data(), pd);
            stats_.la_ids += (u64)(B * pd);
        }
        lap(PH_LOOKAHEAD);
    };

    // ---- doorbell (EngineOptions::bell; docs/DESIGN.md "Doorbell"). For a MoE block b with CPU work whose step goes on to
    // a MoE block b2 (the next one, with only blocks without feed-forward in between: next_moe below), the kernels that
    // follow b's CPU experts in stream order, up to b2's shared expert, are
    // queued and submitted before provider.finish_y, behind a gate kernel (the routed sum, which waits for the doorbell);
    // the CPU pool's helpers already evaluate b's RAM residents meanwhile (start_y). finish_y returns -> one store.
    // The kernels, their arguments and their order on the stream are exactly those of the path without the doorbell;
    // only the time they are submitted changes. The one buffer that a kernel behind the gate would otherwise overwrite
    // while an earlier kernel's result in it is still needed if the gate gives up (the shared expert's output, read by
    // the FFN write of the block before) is one of several by MoE ordinal while the doorbell is on (Impl::u2_at).
    // INVARIANT when a gate gives up (time limit reached; the host never releases it, or releases it too late): no
    // kernel behind it changes the residual streams, a GDP state or the router readback (they test the run-if word set
    // by the gate: cuda.h "CONDITIONAL LAUNCHES"), the routed sum writes nothing, and every other kernel behind it only
    // writes buffers that the same sequence, queued again without the gate, writes before it reads them (the attention
    // step writes the cache row of this position, which the repeated sequence writes again). The host learns the outcome
    // from the gate's result word while it waits for b2's readback, and then queues the sequence again (redo).
    const bool bl = opt_.bell && sD && rk && opt_.flush && !opt_.time_attn;
    auto u2_of = [&](const Blk& k) -> dptr { return bl && opt_.bell_fault != 8 ? m.u2_at(k.spec.moe_ord, H) : m.u2; };
    // ---- EngineOptions::expert_tail. ORDER: the experts of block b (second stream) start behind the event tl.mix, i.e. behind
    // everything queued before it on the default stream: the router whose latent output they read, the routed sum that read m.yg
    // before them, every copy into a slot. With EngineOptions::graphs they are a side branch of the block's graph on the default stream
    // instead (tl.side), behind the same large product; what follows on the stream waits for the whole graph. tail_take makes the default stream wait for tl.done before anything else of block b is
    // queued: the routed sum, copies into the slots, the promotion stream (which waits for an event of the default stream).
    const bool tail_on = opt_.expert_tail && bl && (!two || ((opt_.expert_tail & 4) && gpu::graph_open())) && prov_ && prov_->begin_no_wait() && slab_ && gpu::slab_cols(slab_);
    // ---- EngineOptions::chain_gates. Behind a gated batch the next ones are queued before their blocks are routed: links
    // (Impl::Link), kChainBlocks per graph. The host then routes block after block as before, but instead of queueing a batch it writes
    // the gate's mask and weights into host memory; the CPU experts finish; one store releases the gate.
    // Two ways out, after which the block goes on as without links:
    //   * a gate gives up (time limit): the gates behind it see the run-if word it left and give up too, without waiting; the host
    //     hears of the first one and queues that batch again.
    //   * the host drops them (an expert whose slot needs a kernel of its own first): it raises the bell above every number queued.
    // In both cases the INVARIANT above holds for everything queued ahead, the experts and certified pieces beside the gates are
    // told to compute nothing (drop_links), and the router output of the block in hand, which routers queued ahead have overwritten on
    // the device, is still in host memory.
    auto drop_links = [&] {
        for (const Impl::Link& l : m.links) {
            if (l.cert) *(volatile u64*)(m.cw_h + 8 * (size_t)m.blk[(size_t)l.b].spec.moe_ord) = (u64)l.gate << 32;      // no piece
            if (l.experts) gpu::experts_early_release(slab_, l.experts, 0, nullptr, nullptr);
        }
        m.links.clear();
    };
    auto next_gate = [&] {
        if (m.bseq >= 0x7FFFFFFFu) m.bseq = 0;             // 2 g + 1 must not wrap
        return ++m.bseq;
    };
    auto ring = [&](u32 g) {
        std::atomic_thread_fence(std::memory_order_release);
        *(volatile u32*)m.bell_h = g;
    };
    if (!m.links.empty()) { drop_links(); ring(next_gate()); }      // left by a step that ended in an exception
    if (m.tl.t) {                  // the same: nothing may still wait for a list or write
        if (!m.tl.listed) gpu::experts_early_release(slab_, m.tl.t, 0, nullptr, nullptr);
        if (!m.tl.side) gpu::stream_wait(nullptr, m.tl.done);
        m.tl.t = 0;
    }
    m.tl.side = gpu::graph_open();
    if (tail_on && !m.tl.s) {
        m.tl.s = gpu::stream_create();
        m.tl.mix = gpu::event_create();
        m.tl.done = gpu::event_create();
    }
    if (tail_on) gpu::experts_early_prepare(slab_, two);
    const bool chain = opt_.chain_gates && !two && tail_on && (opt_.expert_tail & 3) == 3 && gpu::graph_open() && !la_on && !rec && opt_.bell_blocks == 0 &&
                       (opt_.bell_fault == 0 || opt_.bell_fault >= 10) && c.top_k <= 16 && m.bseq < 0x7FFFF000u;
    if (chain) gpu::moe_sum_rmsnorm_chained_prepare(c.top_k, c.latent);
    if (late) gpu::hint_prepare(H);
    auto tail_wants = [&](const Blk& k) { return tail_on && (opt_.expert_tail & (k.spec.mixer == 'M' ? 1 : 2)) != 0; };
    auto tail_queue = [&](int b) {                         // behind the mixer of b
        if (m.tl.side) {                                   // behind the anchor on the default stream; what comes next there waits for them
            gpu::GraphSide side;
            m.tl.t = gpu::experts_early_queue(slab_, m.gd + (dptr)c.n_experts * sizeof(f32), m.yg, c.act_clamp, (u32)opt_.expert_tail_limit_us, two ? (int)EL : 0);
            m.tl.b = b;
            m.tl.listed = false;
            return;
        }
        gpu::StreamScope sc(m.tl.s);
        m.tl.t = gpu::experts_early_queue(slab_, m.gd + (dptr)c.n_experts * sizeof(f32), m.yg, c.act_clamp, (u32)opt_.expert_tail_limit_us);
        m.tl.b = b;
        m.tl.listed = false;
        gpu::record(m.tl.done);
    };
    auto tail_drop = [&] {                                 // the block is queued again: the experts queued with it compute nothing
        if (!m.tl.t) return;
        if (!m.tl.listed) gpu::experts_early_release(slab_, m.tl.t, 0, nullptr, nullptr);
        m.tl.t = 0;
    };
    auto tail_take = [&](int n_gpu, dptr gd) {             // after the routing: the list of the experts queued ahead; the rest today's way, from the router output gd
        int sl[64], rw[64], in[64], late[64], lr[64], ns = 0, nl = 0;
        if (n_gpu > 64) die("engine: %d GPU pairs", n_gpu);
        for (int i = 0; i < n_gpu; i++) {
            if (gpu::slab_ready(slab_, m.g_slots[(size_t)i])) { sl[ns] = m.g_slots[(size_t)i]; rw[ns] = m.g_ranks[(size_t)i]; in[ns] = rw[ns] / c.top_k; ns++; }
            else { late[nl] = m.g_slots[(size_t)i]; lr[nl++] = m.g_ranks[(size_t)i]; }
        }
        if (opt_.expert_tail_fault > 0 && ++m.tl.n % (u64)opt_.expert_tail_fault == 0) {
            Timer w;                                       // the gate starts behind the mixer's product: wait for its answer
            while (gpu::experts_early_outcome(slab_, m.tl.t) < 0 && w.sec() < 1.0) _mm_pause();
        }
        gpu::experts_early_release(slab_, m.tl.t, ns, sl, rw, two ? in : nullptr);
        m.tl.listed = true;
        if (!m.tl.side) gpu::stream_wait(nullptr, m.tl.done);
        if (nl && two) run_pair(gd, nl, late, lr);
        else if (nl) gpu::experts_run_y(slab_, gd + (dptr)c.n_experts * sizeof(f32), m.yg, nl, late, lr, c.act_clamp);
        stats_.tail.blocks++;
        stats_.tail.pairs += (u64)ns;
        stats_.tail.late_pairs += (u64)nl;
        stats_.tail.late_blocks += nl > 0;
    };
    // false: the experts' gate gave up. Before anything that uses their rows may run
    auto tail_settled = [&](u32 t) {
        if (!t) return true;
        const auto w0 = now();
        int o;
        for (u64 n = 1; (o = gpu::experts_early_outcome(slab_, t)) < 0; n++) {
            if ((n & 1023) == 0) {
                const double s = std::chrono::duration<double>(now() - w0).count();
                if (s > kWaitBlock) { gpu::sync(); if (gpu::experts_early_outcome(slab_, t) < 0) die("engine: the gate of queued experts (ticket %u) did not answer although the GPU queue is empty", t); }
            }
            _mm_pause();
        }
        stats_.tail.wait_us += 1e6 * std::chrono::duration<double>(now() - w0).count();
        stats_.tail.given_up += !o;
        return o == 1;
    };
    int last_moe = -1;             // ExpertProvider::moe_done
    for (int t = 0; t < n_run_; t++) if (m.blk[(size_t)t].spec.ffn == 'E') last_moe = t;
    int skip_to = -1;              // blocks before it (and after the gated block) were queued by a gated batch
    int pre_b = -1;                // MoE block whose router, readback, mixer and shared expert a gated batch queued
    size_t pre_nrd = 0;
    u32 pre_seq = 0;
    struct BellPend {              // the gate in flight and what queueing its batch again needs
        u32 g = 0;
        int b = -1;
        u32 mask[2] = {0, 0};
        f32 w[64] = {};
        gpu::Read rd[4];
        int nr = 0;
        bool experts = false;      // expert_tail: the GPU experts of b (m.g_slots, m.g_ranks) are to be queued again too
    } bp;
    // The MoE block that ends the gated batch of MoE block b: the next MoE block of the step, if it takes the schedule-D
    // path and no block with a dense feed-forward lies in between; else -1 (b takes the path without the doorbell).
    // A dense feed-forward writes m.u2 with a kernel that does not test the run-if word; behind a gate that gave up it
    // would overwrite the shared expert's output of an even MoE ordinal, which the repeated sequence reads first.
    auto next_moe = [&](int b) {
        for (int t = b + 1; t < n_run_; t++) {
            const BlockSpec& s = m.blk[(size_t)t].spec;
            if (s.ffn == 'E') return (opt_.time_attn && s.mixer == '*') ? -1 : t;
            if (s.ffn != 0) return -1;
        }
        return -1;
    };
    // a block without MoE, as the old order queues it
    auto queue_plain = [&](int b) {
        Blk& k = m.blk[(size_t)b];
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
            gpu::ffn_s(k.w1, k.w2, m.f, m.ftmp, m.u2, B, c.act_clamp, b);
            if (trace) tr(pre(b, "u2"), m.u2, (size_t)H);
            write_read(m.u2, 0, k.c_ffn.w, k.c_ffn.rho, rd, nr);
        }
        if (trace) tr(pre(b, "S"), m.S, (size_t)3 * (size_t)H);
    };
    // ---- EngineOptions::late_lookahead: the routing of the MoE block after b, predicted from the streams behind b's mixer write. Its read
    // is part of that write; the product and the readback are a branch beside the shared expert
    auto late_queue = [&](int b, u32 seq) {
        gpu::GraphSide side(gpu::Side::here);
        const dptr o = (dptr)la_off * sizeof(f32);
        gpu::hint_mv(m.blk[(size_t)m.blk[(size_t)b].late_tgt].hint, c.n_experts, H, m.xlate, m.gd + o, B);
        gpu::to_host(m.gd + o, m.gd_d + o, B * c.n_experts, m.flag2_d, seq);
    };
    u32 late_seen = 0;             // Impl::seq of the last prediction used
    // the prediction queued with b, if it is here (else false): its best RAM residents for the CPU helpers, which have nothing to do
    auto late_take = [&](int b, u32 seq) {
        if (late_seen == seq) return true;
        if (*(volatile u32*)m.flag2_h != seq) return false;
        std::atomic_thread_fence(std::memory_order_acquire);
        late_seen = seq;
        const Blk& t = m.blk[(size_t)m.blk[(size_t)b].late_tgt];
        const int E = c.n_experts, K = c.top_k;
        const f32* bias = t.rbias.empty() ? nullptr : t.rbias.data();
        for (int r = 0; r < B; r++) {                      // a key's distance to the top_k-th of its row; the better of two rows
            const f32* lg = m.gd_h + la_off + (size_t)r * (size_t)E;
            for (int e = 0; e < E; e += 8) {
                __m256 v = c.bias_in_score_space ? sigmoid8(_mm256_loadu_ps(lg + e)) : _mm256_loadu_ps(lg + e);
                if (bias) v = _mm256_add_ps(v, _mm256_loadu_ps(bias + e));
                _mm256_storeu_ps(m.late_key.data() + e, v);
            }
            const __m256 kth = _mm256_set1_ps(kth_largest(m.late_key.data(), E, K));
            for (int e = 0; e < E; e += 8) {
                __m256 v = _mm256_sub_ps(_mm256_loadu_ps(m.late_key.data() + e), kth);
                if (r) v = _mm256_max_ps(v, _mm256_loadu_ps(m.late_score.data() + e));
                _mm256_storeu_ps(m.late_score.data() + e, v);
            }
        }
        prov_->warm_renew(t.spec.moe_ord, m.late_score.data(), B * kLateNames, -kLateMargin);
        return true;
    };
    // schedule D, the part of MoE block b queued before its router wait: router [+ lookahead], readback, mixer, mixer write
    // + FFN read, shared expert
    auto queue_front = [&](int b, size_t* n_rd_out, u32* seq_out) {
        Blk& k = m.blk[(size_t)b];
        int nla = 0;
        const u32 seq = ++m.seq;
        m.la_seq = 0;
        const bool split = opt_.lookahead_split && la_on;
        const size_t n_rd = queue_router(b, &nla, split, seq);
        if (!split) {
            if (ahm & 4) ahead_mixer(b, std::min(ah_mix, (size_t)8 << 20));
            gpu::to_host(m.gd, m.gd_d, (int)n_rd, m.flag_d, seq);
        }
        tail_b = tail_wants(k) ? b : -1;
        queue_mixer(b);
        if (tail_b == b) tail_queue(b);
        tail_b = -1;
        gpu::Read rf[2];                                      // mixer write + FFN read
        memcpy(rf[0].r, k.c_ffn.r, sizeof(rf[0].r));
        rf[0].gain = k.g_ffn;
        rf[0].out = m.f;
        const bool ahead = late && k.late_tgt >= 0;
        if (ahead) {
            const Blk& t = m.blk[(size_t)k.late_tgt];
            memcpy(rf[1].r, t.r_sc, sizeof(rf[1].r));
            rf[1].gain = t.g_sc;
            rf[1].out = m.xlate;
        }
        if ((ahm & 16) && fz && !(beside && k.spec.mixer == 'M')) gpu::run_ahead_mat(k.sw1);
        write_read(m.u, 0, k.c_mix.w, k.c_mix.rho, rf, ahead ? 2 : 1);
        if (ahead) late_queue(b, seq);
        nr = next_reads(b, want_logits, rd);
        gpu::ffn_s(k.sw1, k.sw2, m.f, m.ftmp, u2_of(k), B, c.act_clamp, b);  // shared expert
        *n_rd_out = n_rd;
        *seq_out = seq;
    };

    // Links behind the last front queued, that of MoE block b (nr and rd are its stream reads), in one submission: up to the next MoE
    // ordinal that is a multiple of kChainBlocks, so that chains that begin at different places soon go on with the same graphs
    auto queue_links = [&](int b) {
        gpu::RunIfScope ri(m.brun_d);
        gpu::graph_key(gkey(6, b));
        const Impl::Tail front = m.tl;                     // the experts queued with the block routed next
        int n = 0;
        const int most = kChainBlocks - m.blk[(size_t)b].spec.moe_ord % kChainBlocks;
        for (int nb; n < most && (nb = next_moe(b)) >= 0; n++, b = nb) {
            const Blk& k = m.blk[(size_t)b];
            const size_t ord = (size_t)k.spec.moe_ord;
            Impl::Link l{};
            l.b = b;
            l.nb = nb;
            l.gate = next_gate();
            l.nr = nr;
            for (int i = 0; i < nr; i++) l.rd[i] = rd[i];
            read_behind_experts(b, true);
            l.cert = cert_left_ > (cert_n_ + 1) / 2;
            if (l.cert) {
                gpu::GraphSide side(gpu::Side::loose);
                gpu::cert_pieces_asked(m.h2, m.dm, m.dh_x4[cert_bank_], m.dh_hn[cert_bank_], m.dh_u4, m.dh_part4, kCertPass, kCertPerGate, m.cw_d + (dptr)ord * 64, l.gate,
                                       m.cw_what + (dptr)ord * 64, m.cw_d + 8);
            }
            gpu::Bell bell;
            bell.bell_d = m.bell_d;
            bell.run_d = m.brun_d;
            bell.res_d = m.bres_d;
            bell.limit_us = (u32)opt_.bell_limit_us;
            bell.sleep_ns = opt_.bell_sleep_ns;
            gpu::graph_join();
            gpu::moe_sum_rmsnorm_chained(m.yg, m.yc_d + (dptr)(ord * kl_all * sizeof(f32)), m.ch_d + (dptr)ord * 256, c.top_k, k.lnorm, m.zn, c.latent, eps, bell, l.gate,
                                         m.bspin_d + (dptr)(ord * sizeof(u32)));
            gpu::mv(k.up, m.zn, m.routed, B);
            if ((ahm & 2) && fz) ahead_next(b);
            write_read(m.routed, u2_of(k), k.c_ffn.w, k.c_ffn.rho, rd, nr);
            for (int t = b + 1; t < nb; t++) queue_plain(t);
            m.tl.t = 0;
            queue_front(nb, &l.n_rd, &l.seq);
            l.experts = m.tl.t;
            m.links.push_back(l);
        }
        m.tl = front;
        if (!n) return false;
        gpu::flush();
        stats_.bell.chains++;
        return true;
    };

    for (int b = 0; b < n_run_; b++) {
        Blk& k = m.blk[(size_t)b];
        const bool moe = k.spec.ffn == 'E';
        gap_r();
        gpu::graph_key(gkey(0, b));
        if (b < skip_to) continue;                            // queued by the gated batch of the MoE block before it
        if (trace) {
            tr(pre(b, "x"), m.x, (size_t)H);
            if (moe) tr(pre(b, "xs"), m.xs, (size_t)H);
        }
        if (moe && !prov_) die("engine: no expert provider set (Engine::set_provider)");
        // ---------------------------------------------------------------- MoE block, schedule D
        if (moe && sD && !(opt_.time_attn && k.spec.mixer == '*')) {
            const int L = c.latent;
            size_t n_rd = 0;
            u32 seq = 0;
            if (pre_b == b) {
                // queued and submitted by the gated batch of MoE block bp.b: wait for the readback or for the gate's outcome
                n_rd = pre_nrd;
                seq = pre_seq;
                pre_b = -1;
                const int pord = m.blk[(size_t)bp.b].spec.moe_ord;
                if (wait_flag_bell(m.flag_h, seq, m.bres_h, bp.g)) {
                    const double sp = (double)((volatile u32*)m.bspin_h)[pord];
                    stats_.bell.spin_us += sp;
                    prov_->gate_wait(pord, B * c.top_k - std::popcount(bp.mask[0]) - (two ? std::popcount(bp.mask[1]) : 0), (f32)sp);
                    stats_.bell.hist[sp < 2 ? 0 : sp < 5 ? 1 : sp < 20 ? 2 : sp < 50 ? 3 : sp < 200 ? 4 : sp < 1000 ? 5 : 6]++;
                } else {
                    // the gate gave up: nothing behind it changed state; the same kernels again, without the gate
                    lap(PH_SYNC_A);
                    stats_.bell.given_up++;
                    stats_.bell.spin_us += (double)opt_.bell_limit_us;
                    stats_.bell.hist[EngineStats::BellStats::NH - 1]++;
                    const auto r0 = now();
                    const Blk& kb = m.blk[(size_t)bp.b];
                    tail_drop();
                    drop_links();
                    // the router of b ran behind the gate and wrote m.gd: the readback, which did not, still holds the latent input
                    if (bp.experts && !m.g_slots.empty() && two) run_pair(m.gd_d, (int)m.g_slots.size(), m.g_slots.data(), m.g_ranks.data());
                    else if (bp.experts && !m.g_slots.empty())
                        gpu::experts_run_y(slab_, m.gd_d + (dptr)c.n_experts * sizeof(f32), m.yg, (int)m.g_slots.size(), m.g_slots.data(), m.g_ranks.data(), c.act_clamp);
                    const dptr ybd = m.yc_d + (dptr)((size_t)kb.spec.moe_ord * kl_all * sizeof(f32));
                    if (two) gpu::moe_sum_rmsnorm_pair(m.yg, ybd, bp.mask, bp.w, c.top_k, kb.lnorm, m.zn, L, eps);
                    else gpu::moe_sum_rmsnorm(m.yg, ybd, bp.mask[0], bp.w, c.top_k, kb.lnorm, 0, m.zn, L, eps);
                    gpu::mv(kb.up, m.zn, m.routed, B);
                    write_read(m.routed, u2_of(kb), kb.c_ffn.w, kb.c_ffn.rho, bp.rd, bp.nr);
                    for (int t = bp.b + 1; t < b; t++) queue_plain(t);
                    queue_front(b, &n_rd, &seq);
                    gpu::flush();
                    stats_.bell.redo_us += 1e6 * std::chrono::duration<double>(now() - r0).count();
                    lap(PH_QUEUE);
                    wait_flag(m.flag_h, seq);
                }
                bp.g = 0;
                bp.experts = false;
            } else {
                queue_front(b, &n_rd, &seq);
                lap(PH_QUEUE);
                gap_submit();
                {
                    const auto f0 = opt_.gap_probe ? now() : std::chrono::steady_clock::time_point();
                    gpu::flush();                                      // mandatory before the spin (WDDM batches the launches)
                    if (opt_.gap_probe) { stats_.gap.n_flush_wait++; stats_.gap.flush_wait_us += 1e6 * std::chrono::duration<double>(now() - f0).count(); }
                }
                if (guess && k.spec.moe_ord == 0) {
                    const f32* s = guess->first(token, m.emb_h);
                    if (two) { guess->first(token1, m.emb_h + H, 1); s = guess->either(); }
                    prov_->warm_hint(0, s, 2 * B * opt_.warm_guess);
                }
                wait_flag(m.flag_h, seq);
            }
            if (guess || late) prov_->warm_stop();                     // routing, and the start of the reads, need the memory now
            memcpy(m.h_gd.data(), m.gd_h, n_rd * sizeof(f32));
            lap(PH_SYNC_A);
            int n_gpu = 0;
            bool cpu = false;
            route(b, &n_gpu, &cpu);
            f32* yrow = m.yc_h + (size_t)k.spec.moe_ord * kl_all;
            const f32* r_lat = m.h_gd.data() + c.n_experts;
            const f32* r_lat1 = two ? r_lat + EL : nullptr;
            auto start_cpu = [&] { if (two) prov_->start_pair(r_lat, r_lat1, yrow); else prov_->start_y(r_lat, yrow); };
            auto finish_cpu = [&] { if (two) prov_->finish_pair(r_lat, r_lat1, yrow); else prov_->finish_y(r_lat, yrow); };
            // EngineOptions::early_cpu: the CPU pool's helpers start on the RAM residents now. yrow (mapped) was last read
            // by this ordinal's routed sum of the previous step, which the readback waited for above.
            const bool early = opt_.early_cpu && cpu && rk;
            if (early) {
                start_cpu();
                stats_.early_cpu++;
            }
            lap(PH_ROUTE);
            // EngineOptions::chain_gates: the gate of this block is queued already. It can be used when every expert in VRAM is one of those
            // queued with the block
            const bool queued = !m.links.empty() && m.links.front().b == b;
            bool linked = queued && m.tl.t && m.tl.b == b;
            for (int i = 0; linked && i < n_gpu; i++) linked = gpu::slab_ready(slab_, m.g_slots[(size_t)i]);
            const bool link_fault = linked && opt_.bell_fault >= 10 && (++m.bfault_n % (u64)opt_.bell_fault_every) == 0;
            if (link_fault) stats_.bell.faults++;
            if (link_fault && opt_.bell_fault == 10) linked = false;
            const bool cut = queued && !linked;
            if (cut) {                                                 // the stream reads behind this block, not behind the last one queued
                nr = m.links.front().nr;
                for (int i = 0; i < nr; i++) rd[i] = m.links.front().rd[i];
            }
            if (m.tl.t && m.tl.b == b) tail_take(n_gpu, cut ? m.gd_d : m.gd);
            else queue_experts(n_gpu);
            if (cut) {
                drop_links();
                ring(next_gate());
                stats_.bell.cut++;
            }
            const int ord = k.spec.moe_ord;
            const bool gp = opt_.gap_probe && cpu;                 // gap probe: event A behind everything queued so far
            if (gp) {
                if ((int)m.gap_ev.size() <= ord) m.gap_ev.resize((size_t)ord + 1);
                Impl::GapEv& e = m.gap_ev[(size_t)ord];
                if (!e.a) { e.a = gpu::event_create(false, true); e.b = gpu::event_create(false, true); e.c = gpu::event_create(false, true); e.r = gpu::event_create(false, true); }
                gpu::record(e.a);
            }
            const bool bsel = opt_.bell_blocks == 0 || (prov_->pending_misses() > 0) == (opt_.bell_blocks == 2);
            const int nb = linked ? m.links.front().nb : bl && cpu && bsel ? next_moe(b) : -1;   // the doorbell takes this block (below)
            if (cpu && opt_.flush && !(nb >= 0 && opt_.bell_one_submit)) {   // the experts run while the host evaluates the CPU ones
                gap_submit();
                const auto f0 = opt_.gap_probe ? now() : std::chrono::steady_clock::time_point();
                gpu::flush();
                if (opt_.gap_probe) { stats_.gap.n_flush_experts++; stats_.gap.flush_experts_us += 1e6 * std::chrono::duration<double>(now() - f0).count(); }
            }
            f32* zrow = m.zc_h + (size_t)k.spec.moe_ord * (size_t)L;
            const dptr zrow_d = m.zc_d + (dptr)((size_t)k.spec.moe_ord * (size_t)L * sizeof(f32));
            const dptr yrow_d = m.yc_d + (dptr)((size_t)k.spec.moe_ord * kl_all * sizeof(f32));
            if (nb >= 0) {
                // ---- doorbell: the CPU pool starts on the RAM residents (unless it started after the routing); the rest
                // of the stream up to nb's shared expert is queued behind a gate and submitted; finish_y; one store
                // releases the gate
                if (cpu && !early) start_cpu();
                if (la_on) lookahead_host(b);
                const auto q0 = now();
                // draft head: pieces of the certified pass run while the gate below waits for an SSD read
                const int most = prov_->pending_misses() > 0 ? kCertPerGate : 0;
                for (int i = 0; !linked && i < most && cert_left_ > 0; i++, stats_.dh.at_gate++) cert_piece_();
                const u32 g = linked ? m.links.front().gate : next_gate();
                const u32 tk = m.tl.t;
                if (gp) gpu::record(m.gap_ev[(size_t)ord].b);
                bp.g = g;
                bp.b = b;
                bp.mask[0] = gmask[0];
                bp.mask[1] = gmask[1];
                for (int i = 0; i < B * c.top_k && i < 64; i++) bp.w[i] = m.h_w[(size_t)i];
                if (linked) {
                    const Impl::Link l = m.links.front();
                    m.links.erase(m.links.begin());
                    u32* a = m.ch_h + 64 * (size_t)ord;
                    a[0] = gmask[0];
                    memcpy(a + 1, m.h_w.data(), (size_t)c.top_k * sizeof(f32));
                    if (l.cert) {                               // only pieces of rows run there: the selections behind them have a graph of their own
                        const int left = cert_left_ - (cert_n_ + 1) / 2, n = std::max(0, std::min(most, left));
                        std::atomic_thread_fence(std::memory_order_release);
                        if (!(link_fault && opt_.bell_fault == 12)) *(volatile u64*)(m.cw_h + 8 * (size_t)ord) = (u64)g << 32 | (u64)n << 8 | (u64)(n ? kCertPass - left : 0);
                        cert_left_ -= n;
                        stats_.dh.at_gate += (u64)n;
                    }
                    bp.nr = l.nr;
                    for (int i = 0; i < l.nr; i++) bp.rd[i] = l.rd[i];
                    m.tl.t = l.experts;
                    m.tl.b = nb;
                    m.tl.listed = false;
                    pre_nrd = l.n_rd;
                    pre_seq = l.seq;
                    stats_.bell.chained++;
                } else {
                    gpu::RunIfScope ri(opt_.bell_fault == 6 ? 0 : m.brun_d);
                    gpu::Bell bell;
                    bell.bell_d = m.bell_d;
                    bell.run_d = m.brun_d;
                    bell.res_d = m.bres_d;
                    bell.limit_us = (u32)opt_.bell_limit_us;
                    bell.sleep_ns = opt_.bell_sleep_ns;
                    if ((ahm & 1) && (prov_->pending_misses() > 0 || B * c.top_k - n_gpu >= opt_.gpu_ahead_min_cpu)) {   // a wait is likely
                        gpu::run_ahead_mat(k.up);
                        ahead_next(b);
                        if (m.blk[(size_t)b + 1].spec.ffn == 'E') ahead_mixer(b + 1, ah_mix);
                    }
                    gpu::graph_key(gkey(1, b));
                    read_behind_experts(b);
                    const dptr spin = m.bspin_d + (dptr)((size_t)ord * sizeof(u32));
                    if (two) gpu::moe_sum_rmsnorm_pair(m.yg, yrow_d, gmask, m.h_w.data(), c.top_k, k.lnorm, m.zn, L, eps, &bell, g, spin);
                    else gpu::moe_sum_rmsnorm_gated(m.yg, yrow_d, gmask[0], m.h_w.data(), c.top_k, k.lnorm, 0, m.zn, L, eps, bell, g, spin);
                    if (opt_.inject_gate > 0) gpu::nop_kernels(opt_.inject_gate);
                    gpu::mv(k.up, m.zn, m.routed, B);
                    if ((ahm & 2) && fz) ahead_next(b);
                    write_read(m.routed, u2_of(k), k.c_ffn.w, k.c_ffn.rho, rd, nr);
                    if (gp) {
                        gpu::record(m.gap_ev[(size_t)ord].c);
                        m.gap_wait_r = ord;
                    }
                    for (int i = 0; i < nr; i++) bp.rd[i] = rd[i];
                    bp.nr = nr;
                    gap_r();
                    for (int t = b + 1; t < nb; t++) queue_plain(t);
                    m.tl.t = 0;                            // tk: the experts of b, their list handed over; now those of nb
                    queue_front(nb, &pre_nrd, &pre_seq);
                }
                pre_b = nb;
                skip_to = nb;
                if (!linked) gpu::flush();
                while (chain && (int)m.links.size() < kChainLow && queue_links(m.links.empty() ? nb : m.links.back().nb)) {}
                stats_.bell.gates++;
                stats_.bell.queue_us += 1e6 * std::chrono::duration<double>(now() - q0).count();
                lap(PH_QUEUE);
                const bool fault = opt_.bell_fault != 0 && opt_.bell_fault < 10 && (++m.bfault_n % (u64)opt_.bell_fault_every) == 0;
                if (fault) stats_.bell.faults++;
                // fault delays are timed busy waits (Sleep rounds up to the system timer, ~15.6 ms by default)
                auto fault_wait = [](double ms) { Timer w; while (w.sec() * 1e3 < ms) _mm_pause(); };
                if (fault && opt_.bell_fault == 5) fault_wait(opt_.bell_fault_ms);
                if (fault && opt_.bell_fault == 9) {
                    fprintf(stderr, "engine: doorbell fault injection: process exit with gate %u armed and the CPU pool at work\n", g);
                    fflush(stderr);
                    exit(3);
                }
                if (fault && opt_.bell_fault == 7) *(volatile u32*)m.bell_h = g;            // negative control: too early
                const bool long_wait = prov_->pending_misses() > 0;        // the helpers can read on while the SSD works
                const bool ahead = late && k.late_tgt >= 0;
                if (long_wait) guess_after(b);
                {
                    struct Waiting {                            // the card's prediction comes while the SSD works
                        ExpertProvider* p;
                        std::function<bool()> f;
                        ~Waiting() { if (f) p->set_waiting(nullptr, nullptr); }
                    } waiting{prov_, {}};
                    if (ahead && long_wait) {
                        waiting.f = [&] { return late_take(b, seq); };
                        prov_->set_waiting([](void* f) { return (*(std::function<bool()>*)f)(); }, &waiting.f);
                    }
                    if (cpu) finish_cpu();                      // CPU experts' rows, in place in mapped memory
                }
                lap(PH_FINISH);
                const auto f1 = now();
                // expert_tail: without its experts the block must not go on; the gate is then left to its time limit
                bp.experts = !tail_settled(tk);
                if (fault) {
                    if (opt_.bell_fault == 1) fault_wait(opt_.bell_fault_ms);
                    if (opt_.bell_fault == 3) throw std::runtime_error("engine: doorbell fault injection (exception between queueing and release)");
                    if (opt_.bell_fault == 4) {
                        fprintf(stderr, "engine: doorbell fault injection: process exit with gate %u armed\n", g);
                        fflush(stderr);
                        exit(3);
                    }
                }
                // (ring: every CPU row is written before the doorbell)
                if (!bp.experts && !(fault && (opt_.bell_fault == 2 || opt_.bell_fault == 6 || opt_.bell_fault == 8)) && !(link_fault && opt_.bell_fault == 11)) ring(g);
                const auto f2 = now();
                stats_.bell.release_us += 1e6 * std::chrono::duration<double>(f2 - f1).count();
                if (gp) {
                    // the queue was submitted before finish_y: the query submits nothing
                    const bool late = gpu::event_done(m.gap_ev[(size_t)ord].a);
                    m.gap_pend.push_back({ord, late, 1e6 * std::chrono::duration<double>(f2 - f1).count(), true});
                    m.gap_wait_submit = false;
                }
                m.t_last = now();
                if (!ahead || !late_take(b, seq)) {
                    if (!long_wait) guess_after(b);             // the host's own guess, until the card's arrives
                    if (ahead) {
                        Timer w;
                        while (!late_take(b, seq) && *(volatile u32*)m.flag_h != pre_seq && *(volatile u32*)m.bres_h != 2u * g + 1u && w.sec() < 0.002) _mm_pause();
                    }
                }
                if (la_on && opt_.host_trim) { lookahead_recall(b); lap(PH_LOOKAHEAD); }
                continue;
            }
            if (la_on) lookahead_host(b);
            if (cpu) {
                lap(PH_QUEUE);
                if (rk) finish_cpu();                                    // CPU experts' rows, in place in mapped memory
                else prov_->finish(m.h_gd.data() + c.n_experts, zrow);   // CPU experts overlap with the queued GPU work
                lap(PH_FINISH);
            }
            const u32 tk = m.tl.t;
            m.tl.t = 0;
            if (!tail_settled(tk)) queue_experts(n_gpu);
            if (gp) {
                // the queue is empty here (flushed after the experts), so this query submits nothing
                const bool late = gpu::event_done(m.gap_ev[(size_t)ord].a);
                m.gap_h = now();
                m.gap_pend.push_back({ord, late, 0.0});
                m.gap_wait_submit = true;
                gpu::record(m.gap_ev[(size_t)ord].b);
            }
            gpu::graph_key(gkey(2, b));
            if (b < last_moe) read_behind_experts(b);
            // post-expert kernels: routed sum + latent norm, up projection, FFN write fused with the next block's reads
            if (two) gpu::moe_sum_rmsnorm_pair(m.yg, yrow_d, gmask, m.h_w.data(), c.top_k, k.lnorm, m.zn, L, eps);
            else if (rk) gpu::moe_sum_rmsnorm(m.yg, yrow_d, gmask[0], m.h_w.data(), c.top_k, k.lnorm, 0, m.zn, L, eps);
            else gpu::add_rmsnorm(n_gpu > 0 ? m.zg : 0, cpu ? zrow_d : 0, k.lnorm, 0, m.zn, B, L, eps);
            if (opt_.inject_gate > 0) gpu::nop_kernels(opt_.inject_gate);
            gpu::mv(k.up, m.zn, m.routed, B);
            if ((ahm & 2) && fz) ahead_next(b);
            write_read(m.routed, u2_of(k), k.c_ffn.w, k.c_ffn.rho, rd, nr);
            if (gp) {
                gpu::record(m.gap_ev[(size_t)ord].c);
                m.gap_wait_r = ord;
            }
            if (b == last_moe) {                             // the card goes on while the host moves experts
                if (opt_.flush) { gap_submit(); gpu::flush(); }
                prov_->moe_done();
            }
            // EngineOptions::early_flush: submit them now rather than with the next block's router at its pre-wait flush
            if (cpu && opt_.early_flush) {
                gap_submit();
                const auto f0 = opt_.gap_probe ? now() : std::chrono::steady_clock::time_point();
                gpu::flush();
                if (opt_.gap_probe) { stats_.gap.n_flush_early++; stats_.gap.flush_early_us += 1e6 * std::chrono::duration<double>(now() - f0).count(); }
            }
            if (la_on && opt_.host_trim) { lap(PH_QUEUE); lookahead_recall(b); lap(PH_LOOKAHEAD); }
            guess_after(b);
            continue;
        }
        // ---------------------------------------------------------------- every block without MoE
        if (!moe) {
            queue_plain(b);
            continue;
        }
        // ---------------------------------------------------------------- old order
        int n_gpu = 0;
        bool cpu = false;
        if (moe) {
            int nla = 0;
            const size_t n_rd = queue_router(b, &nla);
            lap(PH_QUEUE);
            gpu::download(m.h_gd.data(), m.gd, n_rd * sizeof(f32));
            lap(PH_SYNC_A);
            route(b, &n_gpu, &cpu);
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
                gpu::ffn_s(k.w1, k.w2, m.f, m.ftmp, m.u2, B, c.act_clamp, b);
                if (trace) tr(pre(b, "u2"), m.u2, (size_t)H);
                write_read(m.u2, 0, k.c_ffn.w, k.c_ffn.rho, rd, nr);
            } else {
                const int L = c.latent;
                gpu::ffn_s(k.sw1, k.sw2, m.f, m.ftmp, m.u2, B, c.act_clamp, b);  // shared expert, queued
                dptr z = m.zg;
                if (cpu && opt_.flush) gpu_flush();                                // let the queued GPU work start now
                if (la_on) { lookahead_host(b); if (opt_.host_trim) lookahead_recall(b); }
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
                    gpu::moe_sum_rmsnorm(m.yg, m.ycd, gmask[0], m.h_w.data(), c.top_k, k.lnorm, trace ? m.z : 0, m.zn, L, eps);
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
    if (pre_b >= 0 || bp.g || !m.links.empty()) die("engine: internal error: a doorbell gate is still pending at the end of the step (block %d, gate %u)", pre_b, bp.g);
    const f32* result = nullptr;
    gap_r();
    m.hcur = m.hout;
    if (m.mt) m.mt->hidden_set(pos_, B);
    gpu::graph_key(gkey(3, 0));
    arm_pos_ = two ? -1 : pos_ + 1;
    if (want_logits) result = head_(token, cand_mode, cand_delta);
    else {
        gap_submit();
        if (opt_.flush) gpu_flush();          // the queued tail runs while the host prepares the next token
        lap(PH_QUEUE);
    }
    stats_.launches += gpu::launch_count() - launches0;
    if (prov_) {
        prov_->end_token();
        lap(PH_END);
    }
    stats_.tokens++;
    pos_++;                                  // two rows: the second token is counted by pair_keep
    pair_open_ = two;
    pair_tok_ = token1;
    m.pair_guessed = two && guess;
    m.pr_at = m.pr_st;
    if (logits_state_ == 2 && cands_.n < 0) return nullptr;
    return result;
}

#include "engine_rows.inl"

// ------------------------------------------------------------------------------------------------ ingestion
// The layer-major pass of src/prefill wired into the engine (engine.h "ingest"; docs/DESIGN.md section 2, the layer-major ingestion pass).
namespace {
// Where the pass finds the routed experts: the provider's VRAM residents (slab slots read in place) and RAM residents
// (converted to canonical bytes on the reader's threads). Asked only between ingest_begin and ingest_end, during which
// the provider guarantees that nothing moves (and the engine that no hand-over happens: Engine::handover dies).
struct IngestSource : prefill::ExpertSource {
    ExpertProvider* p = nullptr;
    const gpu::ExpertSlab* slab = nullptr;
    bool vram = false, ram = false;
    gpu::dptr device_record(int mo, int e) override {
        if (!vram) return 0;
        const int s = p->ingest_slot(mo, e);
        return s >= 0 ? gpu::slab_slot_ptr(slab, s) : 0;
    }
    bool device_cols(int mo, int e) override { return gpu::slab_slot_cols(slab, p->ingest_slot(mo, e)); }
    bool host_record(int mo, int e) override { return ram && p->ingest_host(mo, e); }
    float heat(int mo, int e) override { return p->ingest_heat(mo, e); }
    void host_fill(int mo, int e, u8* dst) override { p->ingest_host_fill(mo, e, dst); }
    bool retain_wanted(int mo, int e) override { return ram && p->ingest_retain_wanted(mo, e); }
    void retain(int mo, int e, const u8* rec) override { p->ingest_retain(mo, e, rec); }
    void consumed(int mo) override { if (ram) p->ingest_consumed(mo); }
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
// Attention caches parked in host memory during a pass (IngestOptions::park): rows [0, len) of every parked core live at
// `host`, core after core, array after array, and all of them use the device cache memory of the first one (attn_lend).
struct ParkedCaches : prefill::CachePark {
    static constexpr size_t PIECE = (size_t)256 << 20;      // registered (page-locked) piece by piece; a copy stays inside one
    std::vector<gpu::AttCore*> cores;
    gpu::AttCacheLayout lay;
    u8* host = nullptr;
    size_t bytes = 0, core_bytes = 0;
    size_t off[3] = {0, 0, 0};
    bool own = false;                                        // host is alloc_pinned memory (else borrowed from the provider)
    std::vector<u8*> reg;
    std::vector<std::pair<gpu::Event, gpu::Event>> ev;       // timing events around the copies of the pass
    u64 copied = 0;
    static size_t host_bytes(const gpu::AttCore* a, int n_cores, int rows) {
        const gpu::AttCacheLayout l = gpu::attn_cache_layout(a);
        size_t b = 0;
        for (int x = 0; x < l.n_arrays; x++) b += ((size_t)rows * l.stride[x] + 4095) / 4096 * 4096;
        return b * (size_t)n_cores;
    }
    void init(std::vector<gpu::AttCore*> c, int rows, u8* mem, bool own_mem) {
        cores = std::move(c);
        lay = gpu::attn_cache_layout(cores[0]);
        for (int x = 0; x < lay.n_arrays; x++) { off[x] = core_bytes; core_bytes += ((size_t)rows * lay.stride[x] + 4095) / 4096 * 4096; }
        bytes = core_bytes * cores.size();
        host = mem;
        own = own_mem;
        if (!own)                                            // refused: the copies go through the driver's staging buffers
            for (size_t o = 0; o < bytes; o += PIECE) {
                if (!gpu::host_register(host + o, std::min(PIECE, bytes - o))) { unregister(); break; }
                reg.push_back(host + o);
            }
    }
    void unregister() {
        for (u8* p : reg) gpu::host_unregister(p);
        reg.clear();
    }
    int index(const gpu::AttCore* a) const { return (int)(std::find(cores.begin(), cores.end(), a) - cores.begin()); }
    bool parked(const gpu::AttCore* a) const override { return index(a) < (int)cores.size(); }
    // queues the copy of rows [row0, row0 + n) of core j
    void copy(int j, int row0, int n, bool to_device) {
        for (int x = 0; x < lay.n_arrays && n > 0; x++) {
            const size_t st = lay.stride[x];
            size_t h = (size_t)j * core_bytes + off[x] + (size_t)row0 * st, left = (size_t)n * st;
            gpu::dptr d = gpu::attn_array_ptr(cores[(size_t)j], x) + (size_t)row0 * st;
            while (left) {
                const size_t k = std::min(left, PIECE - h % PIECE);
                if (to_device) gpu::upload_async(d, host + h, k);
                else gpu::download_async(host + h, d, k);
                h += k; d += k; left -= k; copied += k;
            }
        }
    }
    void timed(int j, int row0, int n, bool to_device) {
        ev.push_back({gpu::event_create(false, true), gpu::event_create(false, true)});
        gpu::record(ev.back().first);
        copy(j, row0, n, to_device);
        gpu::record(ev.back().second);
    }
    void load(gpu::AttCore* a, int rows) override { timed(index(a), 0, rows, true); }
    void store(gpu::AttCore* a, int row0, int n) override { timed(index(a), row0, n, false); }
    double copy_seconds() {                                  // after a gpu::sync()
        double ms = 0;
        for (auto& e : ev) { ms += gpu::event_ms(e.first, e.second); gpu::event_destroy(e.first); gpu::event_destroy(e.second); }
        ev.clear();
        return ms / 1e3;
    }
};
double commit_margin_gb() {
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof ms;
    GlobalMemoryStatusEx(&ms);
    return (double)ms.ullAvailPageFile / 1073741824.0;      // commit limit - committed (system-wide)
}
}

// the model as the pass sees it: the engine's own device weights and cores
prefill::ModelRef Engine::pass_model() const {
    Impl& m = *m_;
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
    return R;
}

void Engine::stop_kernels() {
    if (!kernels_.joinable()) return;
    gpu::set_side_rule(gpu::SideRule::stop);
    kernels_.join();
}
void Engine::load_pass_kernels(int gemm_order) {
    if (gemm_order != 1 || kernels_.joinable()) return;
    gpu::set_side_rule(gpu::SideRule::cached_only);
    kernels_ = std::thread([this, load = prefill::load_kernels(pass_model(), prefill::Options())] {
        gpu::use_context();
        Timer t;
        try { load(); } catch (const gpu::SideStopped&) { return; }
        if (opt_.verbose) fprintf(stderr, "ingest: kernels of the pass loaded in %.2f s, next to the start of the engine\n", t.sec());
    });
}

int Engine::ingest(const int* ids, int n, const IngestOptions& o, IngestStats* st_out, const f32* const* embed_override) {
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
    // (a guess of the MTP head that nobody asked for is dropped here: dropped later, it would take the prompt's pairs with it)
    mtp_cancel_();
    gpu::sync();
    const gpu::VramBudgetRule budget;       // the plan and the pass count what cuMemGetInfo reports
    if (prov_) prov_->ingest_begin();
    stop_kernels();                                // (long done, unless they had to be compiled: what is missing is compiled as needed)
    const prefill::ModelRef R = pass_model();
    IngestSource src;
    src.p = prov_;
    src.slab = slab_;
    const bool has_src = prov_ && prov_->ingest_source();
    src.vram = has_src && o.src_vram && slab_ != nullptr;
    src.ram = has_src && o.src_ram;
    prefill::Options po;
    po.gemm_order = o.gemm_order;
    po.col_cap = o.col_cap;
    po.vram_reserve = opt_.vram_reserve;
    po.bank_sets = o.bank_sets;
    po.host_threads = std::max(1, o.host_threads);
    po.io_inflight = o.io_inflight;
    po.io_buffers = o.io_buffers;
    po.io_run_records = o.io_run_records;
    po.host_inflight = std::max(1, o.host_inflight);
    po.spec_frac = o.ahead_share;
    po.spec_tokens = o.ahead_first;
    po.spec_ram_tokens = o.ahead_ram;
    po.spec_hot = o.ahead_hot;
    po.rank_below = o.ahead_router;
    // (from 8,192 tokens on the reads are hidden behind the kernels: more buffers may wait for their encoding)
    po.retain_share = o.retain_tokens <= 0 || n < o.retain_tokens ? 0.0 : n < 8192 ? 1.0 / 3 : 2.0 / 3;
    po.verbose = o.verbose;
    po.debug_vram_taken = o.debug_vram_taken;
    // 3. segment (never the module's automatic one)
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
        return q.pinned + (size_t)q.segment * ((size_t)c.n_experts * 4 + (size_t)c.top_k * 8) + (hook_ ? (size_t)n * (size_t)c.n_moe * (size_t)(c.top_k + 1) * 4 : 0) +
               (size_t)std::min(n, EmbeddingRows::MAX_ROWS) * (size_t)c.dim * 2 + ((size_t)64 << 20);
    };
    // 4. caches for the whole prompt now (may hand slab chunks over through the allocation hook; before the plan, since
    //    a hand-over changes what the slab holds, and never inside the pass). When they leave no room for the wanted
    //    segment: the lower reserve of a long pass (IngestOptions::long_reserve), then parked caches.
    const int rows = pos_ + n;
    std::unique_ptr<ParkedCaches> park;
    // (a slab past the budget: cuMemGetInfo reads 0 however far past it is; the pass needs more than this back anyway)
    if (gpu::vram_phys_on()) ensure_free();
    // gives the parked cores their own memory back; keep = with their rows (false: the caller resets the sequence)
    // false: another program took the VRAM meanwhile (then the rows are lost, and the caller resets too)
    auto unpark = [&](bool keep) {
        if (!park) return true;
        const bool wanted = keep;
        Timer t;
        std::string why;
        gpu::sync();
        for (gpu::AttCore* a : park->cores) gpu::attn_lend(a, nullptr);
        if (keep) {
            for (size_t j = 0; j < park->cores.size(); j++) {
                if (!(keep = gpu::attn_try_reserve(park->cores[j], gpu::attn_len(park->cores[j]), &why))) break;
                park->copy((int)j, 0, gpu::attn_len(park->cores[j]), true);
            }
            gpu::sync();
        }
        park->unregister();
        if (park->own) gpu::free_pinned(park->host);
        else prov_->ingest_return_ram();
        park.reset();
        st.sec_park_out = t.sec();
        return keep == wanted;
    };
    auto end_provider = [&]() {          // nothing was ingested
        if (!prov_) return;
        prov_->ingest_end(nullptr, 0, nullptr, 0);
        prov_->ingest_refill_ram();
    };
    auto reserve_back = [&]() { if (po.vram_reserve != opt_.vram_reserve) gpu::attn_set_alloc_headroom(opt_.vram_headroom); };
    // the cores hold no usable state any more: start over
    auto start_over = [&](const char* note) {
        reset_state();
        logits_state_ = 0;
        std::string why;
        if (opt_.kv_reserve > 0) can_hold(opt_.kv_reserve, &why);
        regrow_slab();
        if (prov_) { end_provider(); prov_->sequence_reset(); }
        st.status = -1;
        st.note = note;
        st.slab_after = slab_slots();
        st.sec = t_all.sec();
        return -1;
    };
    static const char kTaken[] = "Other programs took the VRAM while the prompt was read";
    // the pass does not run: everything as it was, then `why`
    auto give_up = [&](const std::string& why, bool regrow = true) {
        reserve_back();
        if (!unpark(true)) return start_over(kTaken);
        if (regrow) regrow_slab();
        end_provider();
        st.slab_after = slab_slots();
        return refuse(why);
    };
    std::string no_vram;
    if (opt_.kv_grow && kv_progressive()) {
        std::vector<gpu::AttCore*> att = attn_cores();
        prefill::Options pd = po;
        pd.segment = T;
        pd.bank_sets = 1;
        prefill::Prefill q(ck_, R, &src, pd);
        // the largest segment (steps of 256 tokens, at most T) whose plan fits in `avail` bytes; 0 = not even min(T, 2048)
        auto best_seg = [&](long long avail) {
            auto ok = [&](int t) {
                q.options().segment = t;
                return (long long)(q.plan(n, pos_).vram_total + po.vram_reserve + margin + ((size_t)16 << 20)) <= avail;
            };
            if (ok(T)) return T;
            int lo = std::min(T, 2048), hi = T;
            if (lo == T || !ok(lo)) return 0;
            while (hi - lo > 256) { const int mid = lo + std::max(256, (hi - lo) / 512 * 256); if (ok(mid)) lo = mid; else hi = mid; }
            return lo;
        };
        const long long have = (long long)gpu::mem_free() + (long long)(slab_ && (!prov_seen_ || vacate_) ? gpu::slab_bytes(slab_) : 0);
        long long grow_all = 0;
        for (gpu::AttCore* a : att) grow_all += (long long)gpu::attn_reserve_bytes(a, rows);
        int t0 = best_seg(have - grow_all);
        if (t0 < T && o.long_reserve > 0 && o.long_reserve < po.vram_reserve) {
            po.vram_reserve = o.long_reserve;
            gpu::attn_set_alloc_headroom(std::min(opt_.vram_headroom, o.long_reserve));
            t0 = best_seg(have - grow_all);
        }
        const int N = (int)att.size();
        int parked = 0, t1 = 0;
        if (o.park > 0 && N >= 2) parked = std::clamp(o.park, 2, N);
        else if (o.park < 0 && N >= 2 && n >= o.park_min_tokens && t0 < T) {
            // the last P cores are parked; the first of those keeps its memory and lends it to all of them
            for (int P = 2; P <= N && t1 < T; P++) {
                long long mem = have - (long long)gpu::attn_reserve_bytes(att[(size_t)(N - P)], rows);
                for (int i = 0; i < N - P; i++) mem -= (long long)gpu::attn_reserve_bytes(att[(size_t)i], rows);
                for (int i = N - P + 1; i < N; i++) mem += (long long)gpu::attn_bytes_committed(att[(size_t)i]);
                const int t = best_seg(mem);
                if (t > t1) { t1 = t; parked = P; }
            }
            if ((long long)t1 * 4 < (long long)t0 * 5) parked = 0;
        }
        if (parked) {
            Timer t;
            const size_t bytes = ParkedCaches::host_bytes(att[0], parked, rows);
            u8* mem = prov_ ? prov_->ingest_borrow_ram(bytes) : nullptr;
            const bool own = mem == nullptr;
            if (own && avail_gb() - (double)bytes / 1073741824.0 >= o.host_keep_ram_gb + 1.0 &&
                commit_margin_gb() - (double)bytes / 1073741824.0 >= o.host_keep_commit_gb + 1.0) mem = (u8*)gpu::alloc_pinned(bytes);
            if (mem) {
                park.reset(new ParkedCaches);
                park->init(std::vector<gpu::AttCore*>(att.end() - parked, att.end()), rows, mem, own);
                for (int j = 0; j < parked; j++) park->copy(j, 0, gpu::attn_len(park->cores[(size_t)j]), false);
                gpu::sync();
                for (int j = 1; j < parked; j++) gpu::attn_release_memory(park->cores[(size_t)j]);
                for (int i = 0; i <= N - parked && no_vram.empty(); i++)
                    if (!gpu::attn_try_reserve(att[(size_t)i], rows, &no_vram)) {
                        for (int j = 0; j <= i; j++) gpu::attn_trim(att[(size_t)j], gpu::attn_len(att[(size_t)j]));
                        return give_up("free VRAM: " + no_vram);
                    }
                for (gpu::AttCore* a : park->cores) gpu::attn_lend(a, park->cores[0]);
                po.park = park.get();
                park->copied = 0;
                st.parked = parked;
                st.park_host = park->bytes;
                st.sec_park_in = t.sec();
            }
            if (opt_.verbose)
                fprintf(stderr, "ingest: %d of %d attention caches %s (%.0f MB of %s, %s): segments of up to %d tokens instead of %d; %.2f s\n", parked, N,
                        mem ? "parked in RAM during the pass" : "could not be parked in RAM", bytes / 1048576.0, own ? "page-locked memory" : "RAM lent by the experts",
                        !mem ? "refused" : own || !park->reg.empty() ? "page-locked for the GPU" : "copied through the driver's buffers", t1, t0, t.sec());
        }
        if (!park && !can_hold(rows, &no_vram)) return give_up("free VRAM: " + no_vram);
    }
    st.vram_reserve = po.vram_reserve;
    // 5. plan, slab shrink, plan again; smaller segments when it does not fit
    prefill::Plan p;
    std::unique_ptr<prefill::Prefill> pf;
    // SSD reader (IngestOptions::io_graded). The levels differ only in the host reader (reads in flight, pinned buffers,
    // records per buffer); the plan's VRAM and what the pass computes do not depend on them.
    static const int kLevels[4][3] = {{16, 48, 4}, {16, 32, 4}, {8, 12, 4}, {4, 8, 2}};
    const bool io_default = o.io_inflight == kLevels[0][0] && o.io_buffers == kLevels[0][1] && o.io_run_records == kLevels[0][2];
    const bool graded = o.io_graded && io_default;
    st.io_inflight = o.io_inflight;
    st.io_buffers = o.io_buffers;
    st.io_records = o.io_run_records;
    st.io_level = io_default ? 0 : -1;
    auto ram_avail = [&]() { return o.debug_ram_avail_gb > 0 ? o.debug_ram_avail_gb : avail_gb(); };
    // graded: plans the pass at each level in turn (a new Prefill per level: it keeps its own copy of the options; a plan
    // reads no record and allocates nothing) until one leaves keep_ram_gb of the RAM available av (and, with commit, the
    // commit margin); false when none does (then p is the plan of the smallest reader)
    auto select_level = [&](double av, bool commit, double cm) {
        for (int l = 0; l < 4; l++) {
            po.io_inflight = kLevels[l][0];
            po.io_buffers = kLevels[l][1];
            po.io_run_records = kLevels[l][2];
            po.host_inflight = l == 0 ? std::max(1, o.host_inflight) : std::min(4, std::max(1, o.host_inflight));
            pf.reset(new prefill::Prefill(ck_, R, &src, po));
            p = pf->plan(n, pos_);
            st.io_inflight = kLevels[l][0];
            st.io_buffers = kLevels[l][1];
            st.io_records = kLevels[l][2];
            st.io_level = l;
            const double need = (double)host_need(p) / 1073741824.0;
            if (av - need >= o.host_keep_ram_gb && (!commit || cm - need >= o.host_keep_commit_gb)) return true;
        }
        return false;
    };
    auto reader_text = [&]() { return strf("reader of %d reads in flight x %d buffers x %d records", po.io_inflight, po.io_buffers, po.io_run_records); };
    bool fits = false, ram_checked = false;
    for (;;) {
        po.segment = T;
        if (graded) {
            // the RAM part of the host check at every planning round, before any slab shrink of the round
            const double av = ram_avail();
            if (!select_level(av, false, 0.0)) {
                st.host_planned = host_need(p);
                st.ram_avail_gb = av;
                const bool shrunk = slab_slots() < st.slab_before;
                return give_up(strf("host memory: even the smallest SSD reader (%s) needs %.2f GB, %.2f GB of RAM available (keeps %.1f GB)%s",
                                    reader_text().c_str(), (double)st.host_planned / 1073741824.0, av, o.host_keep_ram_gb,
                                    shrunk ? "; the slab was grown back" : "; the slab was not touched"), shrunk);
            }
        } else {
            pf.reset(new prefill::Prefill(ck_, R, &src, po));
            p = pf->plan(n, pos_);
        }
        if (!graded && !ram_checked) {
            // the physical-memory part of the host check BEFORE the slab is shrunk for the pass: checked only after ensure_free, a
            // machine short of RAM would pay a slab shrink (hundreds of experts moved out), a regrow and a token-by-token
            // refill for every long prompt, to feed it by token steps anyway
            ram_checked = true;
            const double need0 = (double)host_need(p) / 1073741824.0, av = ram_avail();
            if (av - need0 < o.host_keep_ram_gb) {
                st.host_planned = host_need(p);
                st.ram_avail_gb = av;
                return give_up(strf("host memory: the pass needs %.2f GB, %.2f GB of RAM available (keeps %.1f GB); the slab was not touched", need0, av, o.host_keep_ram_gb),
                               gpu::vram_phys_on());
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
        // the largest segment that fits what is free now (the slab has given what it can), in steps of 256 tokens, then
        // equal segments: as many passes, a little less memory. (The segment never changes the results.)
        {
            const size_t fr = gpu::mem_free();
            int lo = 2048, hi = T;
            while (hi - lo > 256) {
                const int mid = lo + std::max(256, (hi - lo) / 512 * 256);
                pf->options().segment = mid;
                if (pf->plan(n, pos_).vram_needed + margin <= fr) lo = mid; else hi = mid;
            }
            T = lo;
            if (o.segment == 0) { const int ns = (n + T - 1) / T; T = std::max(std::min(2048, T), (n + ns - 1) / ns); }
        }
    }
    st.vram_needed = p.vram_needed;
    st.segment = p.segment;
    st.segments = p.n_segments;
    st.bank_sets = p.bank_sets;
    st.slab_during = slab_slots();
    if (!fits)
        return give_up(strf("the plan does not fit: %.0f MB of free VRAM needed (+ %.0f MB of margin), %.0f MB free with the slab at %d slots", p.vram_needed / 1048576.0,
                            margin / 1048576.0, gpu::mem_free() / 1048576.0, slab_slots()));
    // the host memory again, with the final plan, checked against what is available NOW (the watchdog stops a process
    // when less than 1.5 GB of RAM or 2 GB of commit is left); the commit part only here: the slab shrink released commit
    if (graded) {
        // the first reader that fits NOW (RAM and commit), then the VRAM of its plan once more (the plan was made again)
        st.ram_avail_gb = ram_avail();
        const double cm = commit_margin_gb();
        const bool host_ok = select_level(st.ram_avail_gb, true, cm);
        st.host_planned = host_need(p);
        if (!host_ok || !fits_now(p)) {
            if (host_ok)
                return give_up(strf("the free VRAM changed before the pass: %.0f MB needed (+ %.0f MB of margin), %.0f MB free", p.vram_needed / 1048576.0,
                                    margin / 1048576.0, gpu::mem_free() / 1048576.0));
            return give_up(strf("host memory: even the smallest SSD reader (%s) needs %.2f GB, %.2f GB of RAM available and %.2f GB of commit left (keeps %.1f / %.1f GB)",
                                reader_text().c_str(), (double)st.host_planned / 1073741824.0, st.ram_avail_gb, cm, o.host_keep_ram_gb, o.host_keep_commit_gb));
        }
        if (opt_.verbose && st.io_level > 0)
            fprintf(stderr, "ingest: RAM short for the default SSD reader: %s (%.2f GB planned on the host, %.2f GB of RAM available)\n", reader_text().c_str(),
                    (double)st.host_planned / 1073741824.0, st.ram_avail_gb);
    }
    st.host_planned = host_need(p);
    st.ram_avail_gb = graded ? st.ram_avail_gb : ram_avail();
    const double need_gb = (double)st.host_planned / 1073741824.0;
    if (!graded && (st.ram_avail_gb - need_gb < o.host_keep_ram_gb || commit_margin_gb() - need_gb < o.host_keep_commit_gb))
        return give_up(strf("host memory: the pass needs %.2f GB, %.2f GB of RAM available and %.2f GB of commit left (keeps %.1f / %.1f GB)", need_gb,
                            st.ram_avail_gb, commit_margin_gb(), o.host_keep_ram_gb, o.host_keep_commit_gb));
    st.commit_before = process_commit();
    st.commit_peak = st.commit_before;
    st.ram_avail_min_gb = st.ram_avail_gb;
    st.sec_prepare = t_all.sec();

    // 6. the pass
    if (m.mt) {
        // the MTP head's cache: the pairs of the prompt, from the hidden states at the end of each segment
        m.embedding(ck_, ids[0], opt_.emb_cache, m.mt_emb.data());
        m.mt_emb_tok = -1;
        const f32* e0 = embed_override && embed_override[0] ? embed_override[0] : m.mt_emb.data();
        m.mt->feed(pos_, -1, e0);
        m.mt->ingest_begin(pos_, n);
    }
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
    rq.embed_override = embed_override;
    rq.on_route = [&](int block, int t0, int nt, const i32* rid) {
        const int K = c.top_k, E = c.n_experts;
        if (prov_) prov_->ingest_routes(n, m.blk[(size_t)block].spec.moe_ord, t0, nt, rid, K);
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
    if (m.mt) {
        rq.hidden_from = m.mt->ingest_from();
        rq.on_hidden = [&](const prefill::Request::Hidden& q) {
            m.mt->ingest_rows(q, [&](int p, f32* dst) {
                const int i = p - pos_;
                if (embed_override && embed_override[i]) memcpy(dst, embed_override[i], (size_t)c.dim * sizeof(f32));
                else m.embedding(ck_, ids[i], opt_.emb_cache, dst);
            });
        };
    }
    bool user_cancel = false;
    Timer t_cancel;
    prefill::Stats ps;
    int polls = 0;       // the pass polls once before it starts, then before every block
    rq.cancel = [&]() {
        const size_t cm = process_commit();
        st.commit_peak = std::max(st.commit_peak, cm);
        st.ram_avail_min_gb = std::min(st.ram_avail_min_gb, avail_gb());
        if (!user_cancel && o.cancel && o.cancel()) { user_cancel = true; t_cancel.reset(); }
        if (o.progress) { const int tot = std::max(1, ps.segments) * std::max(1, n_run_); o.progress(std::min(std::max(polls++ - 1, 0), tot), tot); }
        return user_cancel;
    };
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
    st.col_copies = ps.col_copies;
    st.sec_route = ps.sec_route_host;
    st.sec_host = ps.sec_host;
    st.sec_gpu_idle_reads = ps.sec_gpu_idle_reads;
    if (!ps.no_room.empty()) {                   // nothing was queued: the sequence is as it was
        if (m.mt) m.mt->forget(pos_);
        return give_up(ps.no_room);
    }
    st.vram_min_free = ps.vram_min_free;
    st.segments = ps.segments;
    st.segment = ps.segment;
    st.bank_sets = ps.bank_sets;
    Timer t_after;
    reserve_back();
    if (park) {
        gpu::sync();
        st.sec_park_copy = park->copy_seconds();
        st.park_bytes = park->copied;
    }
    const bool rows_back = unpark(!ps.cancelled);
    if (ps.cancelled || !rows_back) {
        // the cores hold an undefined intermediate state (some blocks saw more tokens than others), or not all their rows
        start_over(ps.cancelled ? "cancelled" : kTaken);
        st.sec_after = t_after.sec();
        st.sec_cancel = t_cancel.sec();
        if (opt_.verbose) fprintf(stderr, "ingest: %s after %.2f s of the pass; the sequence was reset (%.0f ms from the cancel to the return)\n", st.note.c_str(), st.sec_pass,
                                  st.sec_cancel * 1e3);
        return -1;
    }
    pos_ += n;
    logits_state_ = 0;
    // 7. the slab grows back (empty slots), the provider sees the prompt's routing and refills them
    regrow_slab();
    if (prov_) { prov_->ingest_end(cnt_old.data(), n - recent, cnt_new.data(), recent); prov_->ingest_refill_ram(); }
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
    if (opt_.verbose && st.parked)
        fprintf(stderr, "ingest: %d parked attention caches: %.2f GB copied in %.2f s of GPU time (%.1f GB/s); parked in %.2f s, brought back in %.2f s\n", st.parked,
                st.park_bytes / 1e9, st.sec_park_copy, st.park_bytes / 1e9 / std::max(1e-9, st.sec_park_copy), st.sec_park_in, st.sec_park_out);
    return n;
}

} // namespace nc
