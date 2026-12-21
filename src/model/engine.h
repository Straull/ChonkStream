// engine.h — the trunk of the model, one token per step (DESIGN.md §2, spec 02 §7, spec 05 §6).
//
// The dense part lives on the GPU (uploaded block by block at construction); the routed experts are evaluated by
// an ExpertProvider (provider.h): pairs that live in the engine's VRAM slab run on the GPU, the rest on the CPU
// inside ExpertProvider::finish while the GPU works on the mixer and the shared expert.
//
// Synchronisation points of step() in normal mode (everything else only queues kernels), schedule D (the default,
// EngineOptions::sched = 1, engine.cpp "schedule"): one host spin per MoE block on a flag written by the kernel that
// copies the router output (logits + latent) into host-mapped memory (sync A; the mixer and the shared expert are
// queued before it), and the final logits (or GPU-selected candidates, step_cands) download when want_logits; z_cpu
// and the embedding are read by the kernels from host-mapped memory. Old schedule (sched = 0, and trace mode): the
// embedding upload, one download per MoE block (sync A), one upload per MoE block that had CPU work (z_cpu: sync B)
// and the final logits download.
// ONE STREAM: every kernel and copy goes to the default stream; correctness rests on its FIFO order (DESIGN.md).
// With want_logits == false the tail of the step stays queued; it is absorbed by the next synchronisation point.
// Trace mode (EngineOptions::trace) downloads every intermediate ncref.py dumps and therefore adds many syncs.
//
// B = 1: the first engine is strictly one token at a time (the kernels accept B <= 4).
// Not thread-safe; use from the thread that created it.
#pragma once
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "../gpu/expert.h"
#include "../load/dense.h"
#include "provider.h"

namespace nc {

namespace gpu {
struct GdpCore;       // src/gpu/gdp.h
struct AttCore;       // src/gpu/attn.h
struct Mat;           // src/gpu/linear.h
struct SplitHead;     // src/gpu/linear.h
}

struct EngineOptions {
    int max_ctx = 4096;        // capacity of the attention caches in tokens (the context window)
    // ---- attention caches (src/gpu/attn.h, AttOpts). VRAM per token and attention block: 2560 bytes (fp32) or 648
    // bytes (FP8) for Nano, i.e. x 8 blocks. Without kv_grow the caches of max_ctx tokens are allocated at construction.
    bool kv_fp8 = false;       // FP8 K / V / indexer-key caches (spec 04 §3.4, §5; a close variant of Mistral's own serving
                               // default, not the identical format: see kDefaultKv in src/main.cpp)
    bool iq_fp8 = false;       // FP8 indexer query (changes only which positions the sparse regime selects)
    bool kv_grow = false;      // progressive reservation: the caches are backed by memory as the context grows. The engine
                               // commits what the next token needs at the START of step() (before any expert of the step
                               // is routed), so a growth step — and a VRAM hand-over — never happens in the middle of a step.
    size_t kv_chunk = 0;       // growth step of one cache array (AttOpts::chunk_bytes; 0 = 2 MB; rounded up to 2 MB)
    int kv_reserve = 0;        // measurement / test: every reset() commits the caches for this many tokens (<= max_ctx),
                               // which emulates the VRAM of a long context (and triggers the hand-over) on a short one
    // ---- VRAM hand-over (kv_grow with an expert slab): when a growth step does not fit in the free VRAM, the engine
    // takes VRAM back from the expert slab: the provider vacates the slab's tail slots (set_vram_vacate), then the tail
    // chunks are released (gpu::slab_shrink).
    size_t vram_headroom = (size_t)1024 << 20;   // dedicated VRAM left free after every growth step (attn_set_alloc_headroom);
                                                 // = vram_reserve: the desktop compositor shares the GPU
    size_t handover_bytes = (size_t)256 << 20;   // a hand-over frees at least this much (whole slab chunks), so that the
                                                 // next ~100 growth steps need none
    int slab_chunk_slots = 32;                   // slab allocation unit = hand-over granularity (32 Nano experts = 107 MB)
    int vram_slots = 0;        // expert slab slots to allocate (0 = no slab: every expert goes to the provider's CPU path);
                               // -1 = automatic: what the free VRAM holds once the dense model and the caches are loaded,
                               // minus vram_reserve, at most vram_slots_max (and at most every routed expert of the trunk)
    size_t vram_reserve = (size_t)1024 << 20;    // vram_slots = -1: VRAM left free (desktop, driver); also ensure_free()'s
                                                 // default. Was 512 MB until the 18 Dec display-driver timeout.
    size_t vram_extra_reserve = 0;               // Phase 3.4: extra VRAM reserved ONLY during initial slab auto-sizing (e.g. MtpHead)
    int vram_slots_max = 1 << 30;
    bool time_attn = false;    // measurement: synchronise around every attention mixer and accumulate its GPU time in
                               // EngineStats::attn_* (adds 4 syncs per attention block: slower, never in production)
    bool trace = false;        // record the intermediates of every block (validation; adds syncs)
    int max_blocks = -1;       // run only blocks 0..max_blocks-1, then the final read (as ncref.py --max-blocks); -1 = all
    bool verbose = true;       // print load progress on stderr
    bool flush = true;         // flush the driver's launch queue before the host starts CPU work (see gpu_flush in engine.cpp)
    // ---- routing lookahead (engine.cpp "lookahead"): at every MoE block the routing of the NEXT MoE block(s) is
    // predicted from the current block-input streams and the predicted top-P expert ids are handed to
    // ExpertProvider::prefetch. Never changes a result. 0 = off: nothing extra is queued, downloaded or computed.
    // The provider can pause it token by token (ExpertProvider::wants_prefetch): a paused token costs nothing either.
    int lookahead = 0;         // P for the next MoE block (1 MoE block ahead); 0 = off; at most n_experts
    int lookahead_depth = 1;   // 1 or 2: also predict the MoE block after the next one
    int lookahead2 = -1;       // P for the second MoE block ahead (depth 2); -1 = same as lookahead
    bool la_stats = true;      // accumulate lookahead recall counters (O(K*E) per MoE block); off in run/serve
    // ---- self-test of the CHECKER only (never set in production): one deliberately wrong constant in block
    // fault_block, applied once at load (no cost in step()). `nc check` / tests/t_engine.cpp must then report the
    // first divergence at that block and at the stated key:
    //   1  mixer read with two read factors swapped (r[0] <-> r[2])              -> "b{b}.x"
    //   2  router bias dropped (MoE block)                                       -> "b{b}.ids"
    //   3  shortcut read taken with the MIXER read factors (MoE block)           -> "b{b}.xs"
    //   4  FFN write with the MIXER write/retention factors (block with an FFN)  -> "b{b}.S"   (b{b}.u2 still agrees)
    //   5  FFN read taken with the MIXER read factors (block with an FFN)        -> "b{b}.f"
    int fault = 0, fault_block = -1;
    // ---- block schedule, fused kernels, GPU sampling (see engine.cpp "schedule"). sched, fuse and the GPU candidates of
    // step_cands leave every result bit-identical (tests/t_engine, tests/t_gsamp). fuse_db does too WITHOUT 12-bit
    // packing; WITH packing (linear_set_pack12, the default of run / bench / serve) the 96 wdb rows are packed together
    // with wqkvg and the logits move in their last bits (up to 1.7e-6, array-relative): `nc check` still passes, but the
    // generated ids can change (measured: the 300 generated ids of story1, one of the four reference conversations,
    // differ between --fuse-db on and off). So --fuse-db is NOT result-neutral in the default configuration; off restores the unfused bits.
    int sched = 1;             // 0 = "old": the earlier MoE block (blocking download at sync A, experts queued before the
                               //     mixer, z_cpu uploaded at sync B, embedding uploaded);
                               // 1 = "D": router + lookahead + to_host, then the mixer and the
                               //     shared expert are queued BEFORE the host waits for the router output (flag polled in
                               //     host-mapped memory), z_cpu and the embedding are read by the kernels straight from
                               //     host-mapped memory (no upload, no sync B). Trace mode, and attention blocks under
                               //     time_attn, always use the old order.
    bool fuse = true;          // fused small kernels (src/gpu/small.h): streams_init_read at token start, add_rmsnorm for
                               // z = z_gpu + z_cpu + latent norm, and the routing-lookahead read folded into the
                               // previous stream write (residual_n). Bit-identical to the unfused launches at Nano widths.
    bool fuse_db = true;       // wdb's rows concatenated behind wqkvg at load, one mat-vec per GDP block (the
                               // db values are the tail of the output; B = 1 layout). Only when both are of the same kind.
                               // With 12-bit packing it changes the last bits of the logits (see above).
    int cand_cap = 4096;       // step_cands: more candidates than this -> the caller downloads the whole row (fetch_logits)
    // ---- rank-order routed sum. With a provider that implements the rank-order interface
    // (ExpertProvider::ranked(): DirectProvider, TierProvider, ReplayProvider), every expert's output is computed
    // UNWEIGHTED in the canonical arithmetic of src/cpu/canon.h, whichever tier evaluates it (GPU: gpu::experts_run_y,
    // CPU: CpuExperts::evaluate_each), and the engine forms z = sum_k w_k y_k ONCE, in the router's order, in the kernel
    // that also applies the latent norm (gpu::moe_sum_rmsnorm). The result is then bit-identical whatever the placement,
    // the completion order of the SSD reads, the promotions or the CPU thread count. false (or a provider without the
    // interface): the earlier path (z = z_gpu + z_cpu, sums in slot / completion order).
    bool rank_sum = true;
    bool cpu_early = true;     // start CPU helper threads on RAM hits before queueing GPU experts / lookahead
    bool cuda_graph = true;    // segmented CUDA Graphs for B=1 schedule D + rank_sum
    bool head_split = true;    // 2-pass exact Split-p12 output head (Phase 2.2)
    bool l3_warm = false;      // 3D V-Cache L3 pre-warming of predicted RAM experts during sync_a (Phase 2.3; opt-in)
    bool enable_rollback = false; // Phase 3.3: allocate O(1) GDP rollback ring before slab_create
    bool keep_hidden = false;  // always compute m.h on step(..., false) for MTP
    // reset() grows the expert slab back towards its initial size when VRAM is free again (regrow_slab)
    bool regrow = true;
};

// Candidates of the last step_cands (gpu::logits_cand): every id whose logit is >= max + delta - slack, ascending.
struct LogitCands {
    int n = 0;                 // number of candidates (<= EngineOptions::cand_cap)
    f32 max = 0;               // maximum of the non-NaN logits of the row (-inf if none)
    const int* id = nullptr;
    const f32* val = nullptr;  // the raw logits
};

// Host-side routing of one token (spec 05 §4.2-4.3), fp32:
//   key[e] = sigmoid(logit[e]) + bias[e]   (score space)   or   logit[e] + bias[e]   (logit space); NaN key -> +inf
//   ids    = the k largest keys in descending order, the LOWER index first among equal keys
//   w[i]   = sigmoid(logit[ids[i]]) / (sum of the k sigmoids, added in that order) * routed_scale
// bias may be null (= zeros). keys_out, if not null, receives the n keys.
void route_topk(const f32* logits, const f32* bias, int n, int k, f32 routed_scale, bool score_space, int* ids, f32* w,
                f32* keys_out = nullptr);

enum Phase {
    PH_EMBED,      // embedding row read (host, positional file read) + upload (also absorbs a queued tail of the previous token)
    PH_QUEUE,      // host time spent queueing kernels
    PH_SYNC_A,     // download of router logits + latent (waits for the GPU work queued so far)
    PH_ROUTE,      // routing on the host + ExpertProvider::begin
    PH_LOOKAHEAD,  // lookahead on the host: predicted keys, top-P, recall counters, ExpertProvider::prefetch (0 when off)
    PH_FINISH,     // ExpertProvider::finish (CPU experts)
    PH_SYNC_B,     // upload of z_cpu (joins with the queued mixer / shared expert)
    PH_LOGITS,     // final logits download (waits for the tail of the step + the unembedding)
    PH_END,        // ExpertProvider::end_token (statistics, rebalancing; a provider that moves experts synchronises here)
    PH_COUNT
};
const char* phase_name(int ph);

// Recall of the routing lookahead for one target MoE block and one depth: of the `n` expert ids the block really
// routed (top_k per evaluation), how many were among the predicted top-T for T = LA_T[i] and for T = the P in use.
constexpr int LA_NT = 5;
constexpr int LA_T[LA_NT] = {6, 10, 16, 24, 32};
struct LookStats {
    u64 n = 0, hit_p = 0, hit[LA_NT] = {};
    void add(const LookStats& o) { n += o.n; hit_p += o.hit_p; for (int i = 0; i < LA_NT; i++) hit[i] += o.hit[i]; }
};

struct EngineStats {
    double sec[PH_COUNT] = {};
    u64 tokens = 0, logit_steps = 0;
    u64 moe_blocks = 0, cpu_blocks = 0;      // MoE block evaluations; those that had CPU work (= sync B count)
    u64 gpu_pairs = 0, cpu_pairs = 0;
    // routing lookahead (empty when off): la[d][b] = predictions for target block b made d+1 MoE blocks earlier;
    // la_dist[d][b] = how many BLOCKS earlier that is (1 = the block before, 2 = a block without MoE in between, ...)
    std::vector<LookStats> la[2];
    std::vector<int> la_dist[2];
    int la_p[2] = {0, 0};
    u64 la_ids = 0;                          // expert ids handed to ExpertProvider::prefetch
    u64 la_tokens = 0;                       // tokens computed with the lookahead running (the provider may pause it:
                                             // ExpertProvider::wants_prefetch)
    // EngineOptions::time_attn: GPU time of the attention mixers (projections + attn_step + wo) and of attn_step alone
    double attn_mixer_sec = 0, attn_core_sec = 0;
    u64 attn_calls = 0;
    // kernel launches queued inside step() (gpu::launch_count; includes the provider's experts_run), and the
    // GPU candidate path: steps that used it, those that needed the full row afterwards, candidates downloaded
    u64 launches = 0;
    u64 cand_steps = 0, cand_fit = 0, cand_full = 0, cand_total = 0;
    int sched = 1;
    bool fuse = true, fuse_db = false;
    u64 ranked_blocks = 0;                   // MoE block evaluations done with the rank-order sum
    double total() const { double s = 0; for (double v : sec) s += v; return s; }
};
// Per-token breakdown (ms per token for every phase, total, total without provider.finish, pair counters).
// Reading the figures: the GPU runs the queued mixer and shared expert WHILE the host is inside provider.finish, so
// with a slow provider part of the GPU time hides in the finish phase and "total without provider.finish" is LOWER
// than what the engine costs once finish is fast (the same GPU time then shows up as the wait at sync B). The floor
// of the engine is measured by replaying recorded expert results (replay.h, `nc bench --replay`).
void print_breakdown(FILE* f, const EngineStats& s, const char* title);
void print_lookahead(FILE* f, const EngineStats& s);     // the lookahead recall lines of print_breakdown alone (nothing when off)

// Intermediates of the LAST step, by the key names of ncref.py's dump without the token axis ("b3.x", "b3.S", "h", ...).
struct Trace {
    std::map<std::string, std::vector<f32>> f;
    std::map<std::string, std::vector<int>> i;     // "b{b}.ids", and "b{b}.sel" for attention steps in the sparse regime
    // (f also holds "b{b}.score" for attention steps in the sparse regime: the indexer score of every position < L)
};

// VRAM hand-over statistics (cumulative since construction).
struct KvStats {
    int handovers = 0;          // hook calls that released slab memory
    int slots = 0;              // slab slots given up
    int experts = 0;            // experts that were in them (moved to RAM / SSD by the provider)
    size_t bytes = 0;           // slab bytes released
    double ms = 0;              // time inside the hand-overs (provider + release)
    int refused = 0;            // hook calls that could not free anything (the attention module then dies)
    int regrows = 0;            // reset() calls that grew the slab back
    int regrow_slots = 0;       // slots added by them
};

// Layer-major ingestion of a prompt (Engine::ingest; docs/DESIGN.md section 2, docs/PREFILL-DESIGN.md section 15).
struct IngestOptions {
    // tokens per segment (every segment costs one pass over the expert banks); 0 = the engine's rule: one segment up to
    // seg_max tokens, else equal segments of at most seg_max (never the module's automatic segment, which follows the
    // free VRAM down to 2,048 tokens)
    int segment = 0;
    int seg_max = 65536;
    int gemm_order = 1;        // 0 = seq (one fma chain per output), 1 = mv (the token engine's mat-vec order; the default:
                               // far closer to token steps, docs/DESIGN.md section 2)
    int bank_sets = 1;         // sets of n_experts bank slots (1, or 2: next block's records staged during the current one)
    bool src_vram = true;      // provider with an ingestion source: slab residents read in place
    bool src_ram = true;       // ... RAM residents converted on the host instead of read from the SSD
    int host_threads = 7;      // threads converting RAM residents
    // SSD reader geometry (prefill::Options io_*; 0 = the module's default 4 / 12 / 16): 8 requests of at most 8 records in
    // flight, 24 buffers (642 MB pinned, as the module's default). Measured (docs/DESIGN.md section 2): 4K 5.37-5.40 s against
    // 5.57 s (scattered needed sets: more small requests in flight), 16K 9.26-9.66 against 9.44-9.77 s
    int io_inflight = 8, io_buffers = 24, io_run_records = 8;
    // free VRAM required ON TOP of the pass's plan (Plan::vram_needed = its buffers + the reserve) before it
    // runs: the driver rounds every allocation up and the desktop shares the GPU, and an allocation of the pass that
    // does not fit above the reserve is fatal (engine.cpp "DEFECT FIXED"). 128 MB = a little more than one slab chunk.
    size_t vram_margin = (size_t)128 << 20;
    // host memory that must stay after the pass took what it plans (IngestStats::host_planned): available
    // physical RAM (checked BEFORE the slab is shrunk for the pass, and again before the pass) and system commit left
    // (before the pass). Tests raise them. host_keep_ram_gb is `nc --ingest-keep-gb` (>= 0.5): 1.5 since 1.0.1; the 2.5 of
    // 1.0 refused the pass at default settings on a quiet 32 GB machine (the default arena leaves about 3 GB available and
    // the pass plans 0.7-0.9 GB), so every long prompt was fed by token steps.
    double host_keep_ram_gb = 1.5, host_keep_commit_gb = 3.0;
    std::function<bool()> cancel;   // polled before every block; true = abandon (the sequence is then reset: pos() = 0)
    std::vector<f32>* h_out = nullptr; // optional: if non-null, receives [n][dim] final normed hidden states (for MTP prefill)
    bool verbose = false;      // the module's per-segment lines
};
struct IngestStats {
    int status = 0;            // 1 = ingested, 0 = not run (reason in note: the caller feeds the tokens by step()), -1 = cancelled
    std::string note;
    int tokens = 0, segments = 0, segment = 0, bank_sets = 0;
    double sec = 0;            // whole call
    double sec_prepare = 0;    // quiesce + cache commit + plan + slab shrink
    double sec_pass = 0;       // Prefill::run
    double sec_after = 0;      // slab regrow + provider (counts, refill)
    double sec_wait_reads = 0;
    double sec_decode = 0, sec_route = 0, sec_host = 0;   // pass parts: packed-12 decode, host routing, RAM-record conversions (sum)
    double sec_gpu_idle_reads = 0;                        // part of sec_wait_reads with the GPU idle
    u64 bytes_read = 0;        // from the SSD (sector supersets)
    u64 rec_ssd = 0, rec_ram = 0, rec_vram = 0;      // expert records taken from the SSD, from the RAM arena, read in place in VRAM
    int slab_before = 0, slab_during = 0, slab_after = 0;
    size_t vram_min_free = 0, vram_needed = 0;
    double sec_cancel = 0;     // cancel seen -> the call returned
    // host memory: what the pass allocates on the host at most (pinned reader ring + routing tables), the process commit
    // charge before the call and its peak during it (PROCESS_MEMORY_COUNTERS PagefileUsage / PeakPagefileUsage: on WDDM
    // device memory is charged too), the available physical memory right before the pass
    size_t host_planned = 0;
    size_t commit_start = 0, commit_before = 0, commit_peak = 0, commit_after = 0;   // start = before the slab shrink
    double ram_avail_gb = 0, ram_avail_min_gb = 0;     // available physical RAM before the pass / smallest seen during it
};

class Engine {
  public:
    Engine(const Checkpoint& ck, const EngineOptions& opt);
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    void set_provider(ExpertProvider* p) { prov_ = p; if (p) prov_seen_ = true; }
    // VRAM hand-over: f(keep) must make the provider stop using slab slots >= keep (and return how many experts it
    // moved); it is called from inside a cache growth step, which the engine only runs at the start of step() (or in
    // reset() for kv_reserve), i.e. never between a begin() and the experts_run of its GPU pairs. Without a vacate
    // function, a slab that a provider may have used is never shrunk (the growth then fails with a precise message);
    // before any provider was set (e.g. kv_reserve at construction) the slab may shrink freely.
    typedef std::function<int(int keep)> VacateFn;
    void set_vram_vacate(VacateFn f) { vacate_ = std::move(f); }
    // the slab grows back. reset() (a new conversation: the attention caches have given their memory back)
    // re-allocates slab chunks up to the slab's initial size as long as EngineOptions::vram_reserve stays free
    // (gpu::slab_grow), then calls f(n_slots) so that the provider manages the new, empty slots [old, n_slots) (TierProvider:
    // Tiers::grow_vram, then refill_vram fills them between tokens). Without a grow function, a slab that a provider may
    // have used is never grown. regrow_slab() is the same, callable between steps; returns the slots added.
    typedef std::function<int(int n_slots)> GrowFn;
    void set_vram_grow(GrowFn f) { grow_ = std::move(f); }
    int regrow_slab();
    int slab_target() const { return slab_target_; }   // the slab's size at construction (what regrow_slab aims for)
    // Switches the routing lookahead off (or back on) between steps; only meaningful when EngineOptions::lookahead > 0.
    // Off: step() queues, downloads and computes nothing for it (e.g. when the provider has nothing left to load).
    void set_lookahead(bool on) { la_enabled_ = on; }
    // EngineOptions::kv_reserve between conversations (takes effect at the next reset(); measurement / tests)
    void set_kv_reserve(int n) { if (n < 0 || n > opt_.max_ctx) die("engine: kv_reserve = %d outside 0..max_ctx", n); opt_.kv_reserve = n; }
    bool lookahead_active() const { return la_enabled_ && opt_.lookahead > 0 && cfg_.n_moe > 0; }
    gpu::ExpertSlab* slab() { return slab_; }          // nullptr when vram_slots == 0

    void reset();                                      // new sequence: zero GDP states, empty attention caches, pos = 0
    // Runs one token through the trunk at position pos(), then pos() += 1. Returns the host logits [vocab]
    // (valid until the next step) or nullptr when want_logits is false.
    const f32* step(int token, bool want_logits);
    // step(token, true) whose logits stay on the GPU: the candidate selection gpu::logits_cand(delta)
    // runs there and only the candidates are downloaded (a few KB instead of vocab floats). Returns nullptr when they
    // do not fit EngineOptions::cand_cap (or in trace mode): then fetch_logits() gives the whole row. Valid until the
    // next step. delta <= 0 (Sampler::cand_delta).
    const LogitCands* step_cands(int token, f32 delta);
    // The whole logits row of the last step (downloaded now if step_cands kept it on the GPU), or nullptr if that step
    // computed no logits.
    const f32* fetch_logits();
    // Phase 3.2: batched forward pass (1 <= B <= 4) for MTP speculative verification.
    void step_batch(const int* tokens, int B, bool want_logits, bool cand_mode, f32 cand_delta,
                    LogitCands* cands_out = nullptr, const f32** logits_out = nullptr);
    const f32* fetch_logits_row(int b);
    // Phase 3.3: O(1) rollback of up to 4 verified tokens (GDP ring + KV truncate).
    void enable_rollback();
    void rollback(int new_pos);
    const gpu::Mat& output_mat() const;
    const gpu::SplitHead* output_split() const;
    gpu::dptr hidden_dev(int b = 0) const;
    int pos() const { return pos_; }
    // ---- sequence state for src/model/session.h. The model state of a sequence is exactly the GDP cores and the
    // attention cores of the blocks run (the three streams are rebuilt from the embedding at every step) plus pos().
    // gdp_cores() / attn_cores(): blocks 0..n_run()-1 in order, the non-null cores (the list session_save / session_load
    // take). restore_pos(p): after session_load filled the cores (attn_len() == p in every attention core, checked;
    // dies otherwise): pos() = p, and the provider is told that another sequence starts (sequence_reset; its
    // placement state is not part of the sequence). session_load itself waits for the queued GPU work and empties the
    // attention cores, so no reset() is needed before it — and with SessionLoadOpts::verify_first a refused file leaves
    // the cores (the running conversation) untouched. When the load replaced a longer conversation, call regrow_slab()
    // afterwards (the VRAM its caches released goes back to the experts, as after a reset()); not when the load itself
    // made a hand-over (kv_stats().handovers grew). Never reset() afterwards.
    std::vector<gpu::GdpCore*> gdp_cores() const;
    std::vector<gpu::AttCore*> attn_cores() const;
    void restore_pos(int p);
    // ---- layer-major ingestion: feeds ids[0..n) at positions pos()..pos()+n-1 through src/prefill (the whole
    // prompt block by block, each block's weights and experts read once per segment) and leaves the cores as n step()
    // calls would, up to the fp32 summation order (docs/DESIGN.md section 2: ~1e-4 on the logits until the first routing
    // near-tie). No logits: feed the LAST prompt token with step() (the first logits, the sampler, the provider and the
    // statistics are then the token path's own). Between steps only. Order: provider.ingest_begin (quiescent), caches
    // committed for pos()+n, plan, ensure_free(plan), plan again; when it does not fit (or trace mode, or no MoE
    // provider rule allows it) nothing is done and 0 is returned (status 0, note): feed the tokens by step(). The slab
    // is grown back afterwards (regrow_slab) and the provider gets the prompt's routing (ingest_end). A slab hand-over
    // during the pass dies (it would move records the pass reads by address). Returns n (ingested), 0 (not run) or -1
    // (cancelled through IngestOptions::cancel: the sequence was reset, pos() = 0). The route hook, when set, is called
    // after the pass in token-major order with the pass's routing (logits and weights null; it cannot change it).
    int ingest(const int* ids, int n, const IngestOptions& o, IngestStats* st = nullptr);
    bool ingesting() const { return in_ingest_; }

    const ModelConfig& cfg() const { return cfg_; }
    const EngineOptions& options() const { return opt_; }
    int n_run() const { return n_run_; }               // number of blocks actually run
    EngineStats& stats() { return stats_; }
    void reset_stats();
    double load_seconds() const { return load_sec_; }
    size_t vram_dense_bytes() const { return vram_dense_; }   // VRAM taken by weights, mixer cores and scratch (slab excluded)
    size_t vram_slab_bytes() const { return vram_slab_; }   // current (shrinks with the hand-overs)
    int slab_slots() const;                                  // current slab slots (0 without a slab)
    // ---- attention caches
    int n_attn() const;                                      // attention blocks run
    size_t kv_bytes_committed() const;                       // device memory backing the caches of all of them now
    size_t kv_bytes_per_token() const;                       // cache bytes per token, all attention blocks
    int kv_capacity() const;                                 // tokens the committed memory holds (min over the blocks)
    bool kv_progressive() const;                             // the caches really grow (kv_grow and VMM available)
    const KvStats& kv_stats() const { return kv_; }
    std::string kv_line() const;                             // one line: mode, context, committed VRAM, hand-overs
    bool handover(size_t bytes_needed);                      // the allocation hook (public for the static trampoline)
    bool handover(size_t bytes_needed, size_t min_release);  // the same, releasing at least min_release (whole chunks)
    // Between steps (never inside a begin/finish): if less than `bytes` of VRAM is free (0 = EngineOptions::vram_reserve),
    // hands slab chunks over (exactly like a cache growth step) until at least that much is free or the slab is empty.
    // For the VRAM that other allocations take after the slab was sized (CUDA modules, the tier manager's host
    // registrations, other processes). Returns the slots given up.
    int ensure_free(size_t bytes = 0);

    // ---- validation
    void set_trace(bool on) { opt_.trace = on; }       // switch trace mode between steps (the checker's untraced pass)
    void set_time_attn(bool on) { opt_.time_attn = on; }   // EngineOptions::time_attn between steps (measurement)
    void set_trace_scores(bool on) { trace_scores_ = on; } // trace mode: also record "b{b}.score" (default on; L floats per block)
    const Trace& trace() const { return trace_; }
    const std::vector<f32>& router_bias(int block) const;    // MoE blocks only
    // Called after the host routing of a MoE block, before ExpertProvider::begin, with the engine's router logits and
    // its selection; the hook may overwrite ids / w (the checker uses it to follow the reference through a near-tie).
    typedef std::function<void(int block, const f32* logits, int* ids, f32* w)> RouteHook;
    void set_route_hook(RouteHook h) { hook_ = std::move(h); }

  private:
    struct Blk;
    struct Impl;
    int next_reads(int b, bool want_logits, void* reads);    // up to 4 reads (2 + folded lookahead reads)
    const f32* step_impl(int token, bool want_logits, bool cands, f32 delta);
    void tr(const std::string& key, unsigned long long src, size_t n);
    void reset_state();
    void kv_commit(int tokens);                        // commit the caches for `tokens` rows (may hand VRAM over)

    Checkpoint ck_;
    ModelConfig cfg_;
    EngineOptions opt_;
    ExpertProvider* prov_ = nullptr;
    gpu::ExpertSlab* slab_ = nullptr;
    Impl* m_ = nullptr;
    int n_run_ = 0, pos_ = 0;
    bool la_enabled_ = true;
    EngineStats stats_;
    double load_sec_ = 0;
    size_t vram_dense_ = 0, vram_slab_ = 0;
    Trace trace_;
    RouteHook hook_;
    VacateFn vacate_;
    GrowFn grow_;
    int slab_target_ = 0;
    bool prov_seen_ = false, hook_owner_ = false, trace_scores_ = true;
    KvStats kv_;
    LogitCands cands_;
    int logits_state_ = 0;     // 0 = the last step has no logits, 1 = on the host (h_logits), 2 = on the GPU only (step_cands)
    bool in_ingest_ = false;   // inside the pass: a slab hand-over must not happen (dies)
};

} // namespace nc
