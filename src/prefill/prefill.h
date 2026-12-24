// prefill.h — layer-major ingestion ("prefill") of a prompt: the whole prompt goes through the model block by block,
// each block's weights being read once per SEGMENT for all its tokens, and leaves the GDP / attention cores exactly in
// the state that Engine::step applied to every token in turn would leave (docs/PREFILL-DESIGN.md).
//
// FUNCTION: per token, the same function as Engine::step (src/model/engine.cpp 552-786): same order of operations per
// block, same streams read and written, same norms (norm_eps everywhere, idx_eps only for the indexer LayerNorm), same
// host routing function (nc::route_topk, the engine's own), same clamp and activation, same single FFN write of
// routed + shared in MoE blocks. Differences: fp32 summation order only (GEMM = one sequential FMA chain per output
// against mv's 4 chains + warp trees; routed experts reduced in rank order by pexp against the engine's slab / CPU
// split). GDP (gdp_prefill), attention (attn_prefill), residual passes, norms and routing are bit-identical to the
// token kernels GIVEN identical inputs.
//
// SCHEDULE 0 ("correct full pass"): a request of n tokens is cut into segments of T tokens; a segment goes
// through all blocks; in each block the rows are processed in micro-batches of m rows:
//   MoE blocks: P1 (shortcut read xs, router logits + latent r for every row; host routing; needed expert set) ->
//               expert reads issued (SSD, unbuffered, coalesced) and serviced while P2 runs ->
//               P2 (mixer read x, mixer, mixer write) -> all reads staged, slot tags checked ->
//               P3 (grouped routed experts, chunks of C tokens) -> P4 (FFN read f AFTER the mixer write, shared
//               expert, latent norm, up, ONE write of routed + shared).
//   other blocks: P2 with the dense FFN (or nothing) after the mixer write.
// Everything runs on the DEFAULT stream (gpu::sync() at entry; never set_stream), apart from what pexp_run gives to a
// stream of its own. The queue is paced: micro-batches are submitted Options::submit_mb at a time (every submission leaves the
// GPU idle for a moment), at most Options::inflight_mb submissions are queued ahead of the GPU (an event each), and the SSD
// reader is serviced while waiting.
//
// SCHEDULE 1 (Options::schedule = 1, the default; docs/PREFILL-DESIGN.md 13): the reads are JOBS, one per
// (segment, MoE block), served FIFO by the reader. When the last routed block needed >= spec_frac of its bank (or,
// before any is known, when the segment has >= spec_tokens tokens) a later job is queued as a WHOLE-BANK read-ahead
// as soon as the slots it will use are free (after the P3 of the job bank_sets earlier); P1 of its block then
// withdraws the records it does not need that are not issued yet and adds the missing ones in front of every later
// job. With bank_sets = 2 the slots alternate between consecutive MoE blocks, so block b+1's records are copied to
// the device while block b computes, and the SSD never idles across blocks or segments. P1's router logits are
// downloaded asynchronously and routed on the host while the GPU computes the next micro-batch, and during the last of
// them the first of a GDP mixer. Automatic segments are balanced (equal lengths, same number of passes). Bit-identical to schedule 0.
//
// Results do not depend on the segment size, the micro-batch size or the pexp chunk (bit for bit): tests/t_prefill.
// Not thread-safe; use from the thread that owns the CUDA context (as everything in nc::gpu).
#pragma once
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "../gpu/attnb.h"
#include "../gpu/gdp.h"
#include "../gpu/gemm.h"
#include "../gpu/pexp.h"
#include "../load/dense.h"

namespace nc::prefill {

// Device handles of one block, NOT owned (pf_load's loader or, later, the Engine's own blocks).
struct BlockRef {
    BlockSpec spec;
    ConnConst c_mix{}, c_ffn{};
    f32 r_sc[3] = {0, 0, 0};
    gpu::dptr g_mix = 0, g_ffn = 0, g_sc = 0;                // RMSNorm gains [dim]
    gpu::Mat wqkvg{}, wdb{}, wo{};                           // 'M' (wo also for '*')
                                                             // wdb.w == 0: the engine's fuse_db layout, wqkvg
                                                             // holds wdb's rows BEHIND its own (qkvg_cols + db_cols rows)
    gpu::GdpCore* gdp = nullptr;
    gpu::Mat wqkv{}, idx_wq{}, idx_wkw{};                    // '*'
    gpu::AttCore* att = nullptr;
    gpu::Mat w1{}, w2{};                                     // '-'
    gpu::Mat gate_down{}, up{}, sw1{}, sw2{};                // 'E'
    gpu::dptr lnorm = 0;                                     // routed_expert_norm [latent]
    const std::vector<f32>* rbias = nullptr;                 // host router biases (null or empty = none)
};
struct ModelRef {
    const ModelConfig* cfg = nullptr;
    std::vector<BlockRef> blk;                               // the blocks that run (a prefix of the model when shorter)
    f32 r_out[3] = {0, 0, 0};
    gpu::dptr g_out = 0;
};

// Where canonical expert records come from besides the SSD (integration). Standalone: none.
// The wired engine (Engine::ingest) serves the tier manager's residents: VRAM slab slots in place (device_record),
// RAM arena records converted back to canonical bytes on the reader's worker threads (host_record / host_fill), so
// that only the experts resident nowhere are read from the SSD. The answers must not change during run().
struct ExpertSource {
    virtual ~ExpertSource() = default;
    // a device address holding expert e of MoE block moe_ord (canonical record, 16-byte aligned), read in place; 0 = no
    virtual gpu::dptr device_record(int moe_ord, int e) { (void)moe_ord; (void)e; return 0; }
    // the W2 of that record is by columns (gpu/expert.h slab_slot_cols)
    virtual bool device_cols(int moe_ord, int e) { (void)moe_ord; (void)e; return false; }
    // how much the expert was used so far (any unit; 0 = unknown): the order of the reads ahead of Options::spec_hot
    virtual float heat(int moe_ord, int e) { (void)moe_ord; (void)e; return 0; }
    // the expert (not in device_record) can be produced from host memory by host_fill instead of an SSD read
    virtual bool host_record(int moe_ord, int e) { (void)moe_ord; (void)e; return false; }
    // writes the CANONICAL record of the expert into dst (expert_bytes, pinned); called on worker threads, several
    // at a time: thread-safe, read-only
    virtual void host_fill(int moe_ord, int e, u8* dst) { (void)moe_ord; (void)e; (void)dst; die("ExpertSource::host_fill not implemented"); }
    // Options::retain_share, last segment only. retain_wanted: the source would keep this SSD record; retain: its canonical
    // bytes, valid during the call (both on any thread; retain on the worker threads, several at a time, when no record waits
    // for its conversion). consumed: on the thread of run(), host_fill is not called any more for this MoE block.
    virtual bool retain_wanted(int moe_ord, int e) { (void)moe_ord; (void)e; return false; }
    virtual void retain(int moe_ord, int e, const u8* rec) { (void)moe_ord; (void)e; (void)rec; }
    virtual void consumed(int moe_ord) { (void)moe_ord; }
};

// Attention caches kept in host memory during the pass, all of them using ONE device cache memory in turn (Engine::ingest
// "parked caches"): around the mixer of a parked core's block, load() queues the copy of its rows [0, rows) to the
// device and store() the copy of the rows it appended back to the host. Both queue on the default stream, in order with
// the kernels: no synchronisation, and the bytes the kernels see are those of a cache that never moved.
struct CachePark {
    virtual ~CachePark() = default;
    virtual bool parked(const gpu::AttCore* a) const = 0;
    virtual void load(gpu::AttCore* a, int rows) = 0;
    virtual void store(gpu::AttCore* a, int row0, int n) = 0;
};

constexpr int PEXP_CHUNK = 21846;  // 65,536 / 3, see Options::pexp_chunk

struct Options {
    CachePark* park = nullptr;     // parked attention caches (not owned); their memory is the caller's business
    int segment = 0;               // tokens per segment; 0 = automatic (largest that fits, <= 65536)
    int micro = 2048;              // rows per micro-batch
    int pexp_chunk = 0;            // tokens per pexp_run; 0 = the segment in equal parts of at most PEXP_CHUNK tokens
    bool decode_packed = true;     // packed-12 matrices: decode once per block and segment (gemm_f32); false = gemm on
                                   // the packed matrix (correct, slower, NOT bit-identical to the plain product)
    size_t vram_reserve = (size_t)1 << 30;   // device memory that must stay free (checked before every allocation)
    int io_inflight = 0;           // SSD requests in flight (0 = 2 for schedule 0, 4 for schedule 1)
    int io_run_records = 0;        // records per coalesced request, at most (0 = 8 for schedule 0, 16 for schedule 1)
    int io_buffers = 0;            // pinned buffers of io_run_records records each (0 = 8 for schedule 0, 12 for 1)
    int route_threads = 6;         // host routing threads
    // ---- schedule 1 (docs/PREFILL-DESIGN.md section 13)
    int schedule = 1;              // 0 = the first schedule (reads of block b issued after its routing, drained after its mixer;
                                   //     one set of slots; greedy segments; synchronous router downloads), kept for
                                   //     bisection. 1 = reads in JOBS served FIFO (one job per segment and MoE
                                   //     block), whole-bank read-ahead of later blocks when the needed share is high,
                                   //     bank_sets sets of slots, pipelined router downloads + host routing, balanced
                                   //     segments. Results are bit-identical between the two (tests/t_prefill T15).
    int bank_sets = 0;             // schedule 1: sets of n_experts device slots (1 or 2; 0 = 2 when it fits above the
                                   //     reserve + bank_margin at the planned segment, else 1). With 2 sets the next
                                   //     MoE block's records are copied to the device while the current one computes.
    size_t bank_margin = (size_t)512 << 20;  // auto bank_sets: VRAM that must stay free beyond the reserve
    double spec_frac = 0.6;        // read ahead the WHOLE bank of a later block when the last known needed share >= this
    int spec_tokens = 8192;        // ... and, before any needed share is known, when the segment has >= this many tokens
    int spec_min_tokens = 1024;    // never read ahead whole banks for segments shorter than this
    // short segments, from spec_ram_tokens tokens on (0 = never): where the rules above read nothing ahead, the host-sourced
    // records of the later block are converted ahead, and its spec_hot SSD records of highest ExpertSource::heat read
    int spec_ram_tokens = 0, spec_hot = 0;
    // segments of fewer tokens than this (0 = none): the router of the next MoE block also runs on the streams of the current
    // one, and orders the reads ahead (with spec_ram_tokens: also says which SSD records are read). The real routing, when it is
    // known, decides as before what is used. About 90 % of what it puts first is needed. bank_sets 1 only.
    int rank_below = 0;
    bool balance_segments = true;  // schedule 1, automatic segment: equal segments with the same number of passes
    bool io_thread = true;         // schedule 1: a thread of the pass hands the reads over (copies them to the device, reuses the
                                   //     buffers, issues the next ones) instead of the pass's thread between two micro-batches
    bool skip_tail = true;         // the last block computes nothing past its mixer's state for the micro-batches of which no row is
                                   //     wanted, and of a GDP mixer's inputs only what its state needs (dense FFN or none; not with
                                   //     Request::capture, nor for rows that Request::on_hidden is given): nothing reads those streams again
    bool fold_ids = true;          // block 0 with a GDP mixer: its input products once per distinct token id (same bits)
    int submit_mb = 2;             // micro-batches of the mixers, FFNs and shared experts per submission to the GPU (>= 1)
    int inflight_mb = 2;           // pacing: such submissions queued ahead of the GPU (>= 1)
    // segments of this many tokens or more (0 = none): the routed experts run on two streams (gpu::PexpTune::streams), for 128 MB
    // more on the Nano model; on one when that memory is not free at the start of the pass
    int two_streams_min = 8192;
    // accumulation order of EVERY dense product of the pass (gemm.h "ACCUMULATION ORDER"):
    //   0 = seq: one fma chain per output (the default of the module);
    //   1 = mv : gpu::mv's order (4 chains + warp trees, FP8 scale per 32-column block, packed-12 exceptions last), i.e.
    //            bit-identical to the token engine's mat-vec on the same matrix. Packed-12 matrices are then read
    //            packed (gemm_range), never through the decode-once copy (whose exceptions sit inside the chains).
    int gemm_order = 0;
    // gemm_order 1, requests of this many tokens or more (0 = never): the weights of the dense products are decoded once per
    // block and segment (gpu::gemm_mv_weights, 125 MB on the Nano model). Same bits, faster products; below, the SSD decides
    // the time and the memory serves the experts better.
    int mv_decode_min = 8192;
    // column-stored FFN matrices (gpu::mat_upload_cols; the engine's single-launch FFN): bytes of the row-major copy the
    // pass makes at a time. A matrix that fits is copied once per block visit; a larger one by row ranges, for every
    // product. Results do not depend on it (tests lower it to reach the row-range path on small models).
    size_t col_cap = (size_t)16 << 20;
    // host-sourced records (ExpertSource::host_record): worker threads that convert them and host runs (buffers of
    // io_run_records records) being filled at a time, on top of the SSD requests in flight
    int host_threads = 4, host_inflight = 4;
    double retain_share = 0;       // share of the reader's buffers that may be held at a time for ExpertSource::retain; 0 = not used
    bool profile = false;         // synchronise around every kind of work and accumulate Stats::sec_kind (timing only)
    bool verbose = false;          // one line per segment and block on stderr
    // ---- negative controls (validation only, docs/PREFILL-DESIGN.md 7.4); 0 = production
    //   6  routing of block fault_block computed from the streams AFTER the mixer write
    //   7  GDP states and conv histories reset at every segment boundary after the first
    //   8  indexer queries zeroed for the first sparse micro-batch of block fault_block
    //   11 shared expert of block fault_block fed from the block-INPUT streams
    //   12 one needed expert of block fault_block is not staged AND the slot-tag check is skipped
    //   13 micro-batches 0 and 1 of the mixer of block fault_block run in the wrong order
    //   15 routing weights of block fault_block without routed_scale
    //   20 one needed expert of block fault_block is not staged, slot-tag check ON (must die naming the slot)
    int fault = 0, fault_block = -1;
    size_t debug_vram_taken = 0;   // tests: another program takes that much between the plan and the allocations
    // ---- stress of the SSD reader (validation only, pf_io.h IoDebug); 0 / -1 = production
    int io_dbg_delay_ms = 0, io_dbg_jitter_ms = 0;
    long long io_dbg_fail_request = -1, io_dbg_short_request = -1;
};

struct Request {
    const i32* ids = nullptr;
    int n = 0;                     // tokens at positions pos0 .. pos0+n-1
    int pos0 = 0;                  // must equal attn_len() of every attention core (checked)
    // optional precomputed [cfg.dim] fp32 embeddings overriding token-id lookups at specific rows (non-null entries
    // replace tok_embeddings[ids[i]] verbatim, used for multimodal image patch vectors)
    const f32* const* embed_override = nullptr;
    // rows (relative to pos0, ascending) whose final hidden h = RMSNorm(sum r_out S) * g_out is wanted -> h_out[n_h][dim]
    const int* h_rows = nullptr;
    int n_h = 0;
    f32* h_out = nullptr;
    // optional, called sequentially for every token of a MoE block right after the host routing, before the needed set
    // is formed: t = row relative to pos0, logits = this token's router logits [n_experts]; may overwrite ids / w
    // (validation: following a reference through near-ties, tools' --route-follow / --check-npz).
    std::function<void(int block, int t, const f32* logits, int* ids, f32* w)> route_hook;
    // optional, called per MoE block and segment with the final routing of rows t0..t0+nt-1: ids[nt][top_k] rank order
    std::function<void(int block, int t0, int nt, const i32* ids)> on_route;
    // optional, called per attention block and micro-batch with sparse rows: sel[nt][idx_topk] (rows that are dense: -1)
    std::function<void(int block, int t0, int nt, const i32* sel)> on_select;
    // optional (validation, costly: rows x context floats): indexer scores of the sparse rows of an attention block and
    // micro-batch: scores[i * stride + j] = score of position j for row t0 + i (j <= pos0 + t0 + i), stride = context of
    // the micro-batch's last row; rows that are dense are not written (NaN)
    std::function<void(int block, int t0, int nt, const f32* scores, int stride)> on_scores;
    // optional (validation): called with device data right after it is computed; the callee may download it (any sync
    // it makes only changes timing). key = ncref dump leaf ("x", "xs", "logits", "r", "y", "o", "u", "f", "z", "routed",
    // "shared", "u2" (dense FFN only), "S", "h"), rows t0..t0+nt-1 relative to pos0, `cols` floats per row, ld floats
    // between rows. block = -1 for "h".
    std::function<void(const char* key, int block, int t0, int nt, gpu::dptr src, int cols, int ld)> capture;
    // optional: the final hidden states of every row from hidden_from on (relative to pos0), micro-batch by micro-batch at the
    // end of each segment: h[n][dim] of rows t0 .. t0+n-1, on the device. The callee queues its own kernels on the default
    // stream (it may synchronise) and may use the pass's buffers meanwhile: a[i] = [rows][dim] floats, big = big_floats floats,
    // pin = [rows][dim] floats of page-locked host memory.
    struct Hidden { int t0 = 0, n = 0; gpu::dptr h = 0, a[4] = {}, big = 0; size_t big_floats = 0; int rows = 0; f32* pin = nullptr; };
    std::function<void(const Hidden&)> on_hidden;
    int hidden_from = 0;
    u32* expert_counts = nullptr;  // [n_moe][n_experts] += routed pairs of the request (tier feeding), may be null
    // optional : called after every segment, the GPU idle (synchronised), with the absolute position reached:
    // every core then holds exactly the state after pos_end tokens (a checkpoint: session_save may be called here).
    // Time spent in the callback is included in Stats::sec_total and reported in Stats::sec_callbacks.
    std::function<void(int pos_end)> on_segment;
    // optional: polled before every block of every segment (and after the reads of a MoE block); true = abandon the
    // pass: nothing more is queued, the reads not yet issued are withdrawn, the ones in flight complete, every buffer is
    // freed and run() returns with Stats::cancelled. The cores are then in an UNDEFINED intermediate state (some
    // blocks have seen more tokens than others): the caller must reset them (Engine::ingest resets the sequence).
    std::function<bool()> cancel;
};

struct Plan {
    int segment = 0, micro = 0, pexp_chunk = 0, n_segments = 0, bank_sets = 1, pexp_streams = 1;
    size_t vram_total = 0;         // bytes this module allocates during run() (caches, weights, cores excluded)
    size_t pinned = 0;             // pinned host bytes
    size_t att_grow = 0;           // attention cache bytes run() will still reserve for pos0 + n rows (outside vram_total)
    // run() would not die for lack of VRAM if called now: free VRAM >= att_grow + vram_total + vram_reserve.
    // When false (even one micro-batch-sized segment does not fit), run() dies with a message before computing
    // anything: a caller that must not die (nc serve) checks this first, frees VRAM (vram_needed says how much must be
    // free) or falls back to token steps. vram_total is an upper bound of what the module allocates (measured: 3-8 %
    // above), so `fits` errs on the side of refusing.
    bool fits = true;
    size_t vram_needed = 0;        // gpu::mem_free() that makes this plan fit: att_grow + vram_total + vram_reserve
    std::vector<std::pair<std::string, size_t>> terms;
};

enum Kind { K_EMBED, K_DENSE, K_GDP, K_ATTN, K_EXPERTS, K_ELTWISE, K_ROUTE, K_READS, K_OTHER, K_COUNT };
const char* kind_name(int k);

struct Stats {
    double sec_total = 0;
    double sec_kind[K_COUNT] = {};         // Options::profile only (synchronised): where the time goes
    double max_kind[K_COUNT] = {};         // Options::profile only: the longest single synchronised interval of each kind
                                           // (one micro-batch's launches of that kind): an upper bound of any kernel launch
    double sec_wait_reads = 0;             // main thread blocked waiting for SSD reads after P2 (always measured)
    double sec_route_host = 0;             // host routing (always measured)
    double sec_decode = 0;
    long long folded = 0;                  // rows of block 0 whose input products were copied from a row with the same token id
    u64 col_copies = 0;                    // row-major copies (whole or row ranges) of column-stored FFN matrices queued
    u64 bytes_read = 0, records_read = 0, records_resident = 0, read_requests = 0;
    double sec_io_busy = 0;                // sum over requests of (completion seen - issue): >= SSD time
    std::vector<int> needed;               // [segment][n_moe] needed experts per MoE block and segment
    size_t vram_peak = 0;                  // largest (mem_total - mem_free) seen at the checkpoints
    size_t vram_min_free = 0;              // smallest gpu::mem_free() seen
    size_t vram_module = 0;                // bytes allocated by this module (largest at once)
    int segments = 0, micro = 0, pexp_chunk = 0, segment = 0;
    long long followed = 0;                // route_hook changed ids (counted by the module: list differs after the hook)
    int pexp_streams = 1;                  // of the routed experts
    // schedule 1
    int bank_sets = 1;
    double sec_gpu_idle_reads = 0;         // part of sec_wait_reads during which the GPU had nothing left to do
    double sec_io_inflight = 0;            // wall time with >= 1 SSD request in flight (upper bound of SSD busy time)
    double sec_io_first_last = 0;          // first SSD request issued -> last completion seen
    u64 records_cancelled = 0;             // read-ahead records withdrawn before being read
    u64 records_unneeded = 0;              // records read (read-ahead) that their block did not need
    int spec_jobs = 0;                     // (segment, MoE block) jobs read ahead as whole banks
    double sec_callbacks = 0;              // time spent in Request::on_segment
    // 
    u64 records_host = 0;                  // records produced by ExpertSource::host_fill (not read from the SSD)
    double sec_host = 0;                   // sum over host runs of issue -> completion observed
    bool cancelled = false;                // Request::cancel returned true: the pass stopped early (state undefined)
    std::string no_room;                   // not empty: its buffers did not fit any more, nothing was queued (the cores are untouched)
    double sec_cancel = 0;                 // cancel observed -> run() returned
    struct Seg { int pos0 = 0, n = 0; double sec = 0, sec_wait = 0; u64 bytes = 0; size_t vram_peak = 0; };
    std::vector<Seg> seg;                  // per segment
};

// Compiles and loads every GPU kernel a pass over these blocks uses with gemm_order 1 (about 20 modules, 10 to 15 ms each
// from the kernel cache), so that the first request does not. This call only reads and checks the layouts of the matrices, on
// the thread that uses the engine (which may upload others later: that table has no lock). What it returns does the work: on any
// thread that called gpu::use_context(), while other threads use the engine, but not during a pass.
std::function<void()> load_kernels(const ModelRef& m, const Options& o);

class Prefill {
  public:
    Prefill(const Checkpoint& ck, const ModelRef& m, ExpertSource* src, const Options& o);
    ~Prefill();
    Prefill(const Prefill&) = delete;
    Prefill& operator=(const Prefill&) = delete;
    // Sizes for a request of n tokens at pos0 with the current free VRAM (no allocation).
    Plan plan(int n, int pos0) const;
    // Runs the request; every buffer is allocated here and freed before returning (also the gdp_prefill and attnb
    // scratch). Dies with a message on any violated assumption.
    void run(const Request& rq, Stats* st = nullptr);
    Options& options() { return o_; }

  private:
    struct Impl;
    Checkpoint ck_;
    ModelRef m_;
    ExpertSource* src_;
    Options o_;
};

// ---- routing follow (validation, host only; docs/PREFILL-DESIGN.md 1.2 P1): if the id LIST `ours` differs from the
// reference `ref`, gap = max over ranks j of |key(ref[j]) - key(ours[j])| with key computed from OUR logits exactly as
// route_topk does; gap <= tol: take the reference ids (its order) and recompute w from our logits for them (sum in
// that order, * routed_scale); otherwise keep ours. Returns 0 = same list, 1 = followed (set differs), 2 = followed
// (order only), 3 = MISMATCH (not followed). *gap_out receives the gap.
int route_follow(const f32* logits, const f32* bias, int n_experts, int top_k, f32 routed_scale, bool score_space,
                 const int* ref, int* ours, f32* w, f32 tol, double* gap_out);

} // namespace nc::prefill
