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
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "../gpu/expert.h"
#include "../load/dense.h"
#include "provider.h"

namespace nc::prefill { struct ModelRef; }
namespace nc {

namespace gpu {
struct GdpCore;       // src/gpu/gdp.h
struct AttCore;       // src/gpu/attn.h
struct VramBudgetRule;   // src/gpu/vram.h
}

class MtpDraft;          // src/model/mtpdraft.h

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
    int vram_slots_max = 1 << 30;
    // The slab and the growing caches follow the memory that is physically free on the card (gpu/vram.h) and leave this many
    // bytes of it to everybody else; chunks go back between two tokens when less is free. 0 = off: vram_reserve by
    // cuMemGetInfo (also without NVML, during Engine::ingest and while VRAM is borrowed). At most kPhysExtra beyond what
    // vram_reserve alone would give.
    size_t vram_floor = 0;
    static constexpr size_t kPhysExtra = (size_t)768 << 20, kPhysSlack = (size_t)32 << 20;    // (slack: kept above the floor when the slab grows)
    static constexpr size_t kPhysLater = (size_t)112 << 20;    // left free when the slab is first sized: kernels, graphs (GraphTune::max_graphs) and the first growth of the caches come later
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
    // the last MoE block(s) also predict the first MoE block(s) of the NEXT token, so that its speculative reads run
    // during the output head; placement only; Engine::set_lookahead_wrap
    bool lookahead_wrap = false;
    // 1: the first MoE block predicted is not the next one but the one after it: the same cost, one more block of lead
    // for the speculative read. 0: the next one. Engine::set_lookahead_skip
    int lookahead_skip = 0;
    // rows of the token embedding kept in host memory, so that a token does not begin with a file read: the rows of the
    // first emb_cache token ids (byte tokens and the earliest, most frequent merges) are read at the first step, and up to
    // 5120 others as they are used (as many as emb_cache when that is less). Same bytes, same conversion. 0: every row is read from the checkpoint file
    int emb_cache = 0;
    // block 0's mixer reads the embedding of the token and nothing else: its large product is kept per token id, for the last
    // mix0_cache distinct tokens, in page-locked host memory (74 kB each for Nano), and a token met again takes it from there.
    // The stored values are the kernel's own output: same bits. Steps of one and two tokens. 0: computed every time
    int mix0_cache = 0;
    // engine thread: the router's top k from approximate keys and the exact keys of the few candidates (same ids, same
    // weights: route_topk), the predicted keys approximate too, and the lookahead's recall statistics counted when the
    // block's CPU experts are done. Time only.
    bool host_trim = true;
    // schedule D: the router output is read back in front of the lookahead's gate mat-vecs, the predicted logits after
    // them with a flag of their own, so that the routing does not wait for the prediction; same values
    bool lookahead_split = false;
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
    // reset() grows the expert slab back towards its initial size when VRAM is free again (regrow_slab)
    bool regrow = true;
    // ---- early submission of a MoE block's post-expert kernels (schedule D). Once provider.finish has written the CPU
    // experts' rows, the engine queues the routed sum + latent norm, the up projection and the FFN write fused with the
    // next block's reads. The driver batches launches in user mode (engine.cpp "driver queue flush"), so without
    // early_flush they reach the GPU only with the next block's router, mixer and shared expert at that block's flush
    // before its router wait. early_flush submits them at once (gpu::flush) in every MoE block that had CPU work. Same
    // kernels, same order, same stream: only the time of the submission changes, every result is bit-identical.
    bool early_flush = false;
    // ---- measurement: the GPU idle time around the post-expert kernels (schedule D, MoE blocks with CPU work). Timing
    // events behind the GPU experts (A), in front of the post-expert kernels (B), behind them (C) and in front of the next
    // kernel (R); host clock from the end of provider.finish to the next submission of the queue. EngineStats::gap.
    // Adds 4 event records and 1 event query per such block: for measurement only.
    bool gap_probe = false;
    // ---- two-pass certified output head (src/gpu/head2.h, docs/DESIGN.md "Two-pass certified output head"). With 12-bit
    // packing on, the head is stored as two complementary planes (same VRAM as its packed copy); step_cands then runs a
    // coarse pass over the 8-bit plane with a proven per-row error bound, re-scores exactly every row that can still
    // matter to the sampler and returns those rows' exact logits (the bits of the full pass). Every other use of the
    // logits (step, fetch_logits, trace) runs the full pass on the two planes, bit-identical to the packed mat-vec.
    // Falls back to the full pass + gpu::logits_cand when the selection is void (non-finite hidden state, bound not
    // finite) or holds more than 65,536 rows. Such a step (and one with more than cand_cap candidates) has paid the
    // coarse pass for nothing, so the next 1, 2, 4 .. 32 candidate steps with the same delta run the full pass directly
    // (the same result either way) until a step's candidates come from the two passes again. false, or packing off, or
    // a head that is not eligible: the earlier path.
    bool head2 = false;
    // check every two-pass step against the full pass (die() on any difference): the re-scored logits bit for bit, the
    // maximum, and that every row the candidate rule keeps on the full row was selected. Slower (one more full pass).
    bool head2_verify = false;
    // ---- draft head (src/gpu/headdraft.h, src/model/draftgen.h, docs/HOW-IT-WORKS.md). Allocates what step_draft and the
    // certified pass for four states need next to the two-pass head (about 165 MB of VRAM: a 1-bit copy of the matrix, two
    // checkpoints of the mixer states, bounds). Nothing changes for step / step_cands. Without the two-pass head, or for
    // a matrix of another shape: not available (draft_status()).
    bool draft_head = false;
    // ---- two tokens per step (Engine::step_pair, docs/DESIGN.md): every step buffer gets a second row, and one copy of the
    // mixer states (as they are after the first of the two tokens) is allocated (Nano: 34 MB of VRAM in all). step() and the
    // others are unchanged.
    bool two_rows = false;
    // ---- draft of the token after the next one (src/model/mtpdraft.h, docs/DESIGN.md): the checkpoint's MTP block on the
    // GPU with the first mtp_experts of its routed experts (1.8 MB each in 2 bits, 3.3 MB in 4) and a cache of the last mtp_window pairs. The engine
    // keeps it up to date at every step; mtp_draft gives a proposal. Every step then computes the final hidden state (one more
    // read of the streams on steps without logits); no result of a step changes. Not available without an MTP block (mtp_status()).
    bool mtp = false;
    int mtp_experts = 256;
    int mtp_bits = 2;          // bits per weight of these experts: 4 as in the checkpoint, or 2 (half the VRAM, guesses nearly as good)
    int mtp_window = 32768;
    // ---- single-launch FFN (src/gpu/linear.h "SINGLE-LAUNCH FFN"): the second matrix of every FP8 dense FFN and
    // shared expert is uploaded by columns (same VRAM, no second copy) and each such FFN runs as ONE launch that does
    // not read the columns whose hidden unit is +0. Bit-identical outputs (every token, every batch size); the
    // layer-major ingestion pass reads a row-major copy of the current block's matrix, made in its decode buffer.
    // Fixed at construction. false: the two-launch kernels on row-major matrices, as before.
    bool ffn1 = false;
    // ---- GPU experts (src/gpu/expert.h "W2 BY COLUMNS"): the VRAM slab keeps the second matrix of its records by columns, and
    // their second product reads only the columns whose hidden activation is not zero. Bit-identical. Needs rank_sum and a
    // provider with ranked() experts; ignored for dimensions it does not support.
    bool slab_cols = false;
    // ---- doorbell with queue-ahead (engine.cpp "doorbell", docs/DESIGN.md "Doorbell"). Schedule D, rank-order sum,
    // flush on, outside trace mode and time_attn: in a MoE block with CPU work that is followed by another MoE block in
    // the step, with only blocks without feed-forward in between (Nano: every such pair; a dense feed-forward block in
    // between keeps the order without the doorbell), the engine queues and submits, BEFORE provider.finish_y, the kernels
    // that follow it up to that MoE block's shared expert (routed sum + latent norm behind a GPU gate, up projection,
    // FFN write, the blocks in between, the next router, its readback, mixer and shared expert), while the CPU pool
    // already evaluates the RAM residents (ExpertProvider::start_y). When finish_y returns the host releases the gate
    // with one store. Same kernels, same arguments, same order, same stream: only the submission time changes; every
    // result is bit-identical. A gate that is not released within bell_limit_us gives up: the kernels behind it that
    // change state do nothing (gpu::set_run_if) and the host queues the same kernels again without the gate. Changeable
    // between steps (set_bell).
    bool bell = false;
    int bell_limit_us = 4000;  // longest wait of one gate on the GPU (1 .. 100000)
    int bell_sleep_ns = 0;     // GPU sleep between two polls of the doorbell (0 = poll back to back)
    int bell_blocks = 0;       // which MoE blocks with CPU work take the doorbell: 0 = all, 1 = only those without a demand
                               // read (ExpertProvider::pending_misses() == 0), 2 = only those with one (measurement)
    bool bell_one_submit = true;   // the GPU experts and the gated batch in ONE submission (one flush after the batch); false:
                                   // the experts are submitted first (flush) and the batch in a second submission
    // fault injection (tests only), applied to every bell_fault_every-th gated block: 1 = the doorbell is written
    // bell_fault_ms after provider.finish_y returned; 2 = it is never written; 3 = std::runtime_error is thrown between
    // the queueing and the release; 4 = the process exits (code 3) there; 5 = bell_fault_ms of host delay BEFORE
    // finish_y (CPU experts or a demand read that take that much longer). NEGATIVE CONTROLS of the tests (they must
    // change results): 6 = never written AND the batch queued without the run-if word (the kernels behind a gate that
    // gave up run on stale data); 7 = written BEFORE finish_y (the gate may pass before the CPU rows are there);
    // 8 = never written AND the shared expert's output kept in one buffer. 9 = the process exits (code 3) right after
    // the batch was submitted, before finish_y: a gate is armed and the CPU pool's helpers are evaluating.
    // Of chained gates only (chain_gates), counted among these: 10 = what was queued ahead is given up, as for an expert that
    // needs a launch of its own; 11 = the bell is not rung; 12 = the certified pieces beside the gate never get their word
    int bell_fault = 0;
    double bell_fault_ms = 0;
    int bell_fault_every = 1;
    // ---- the GPU experts beside the end of the mixer (docs/DESIGN.md "Experts beside the mixer"). Needs the doorbell, slab_cols and a provider whose begin_no_wait() is true.
    // The experts of a MoE block are queued with its mixer, before its routing
    // is known, on a second stream behind the mixer's large product (gpu::experts_early_queue); the host hands their list over
    // after the routing. Events order the two streams: no kernel waits for another one that runs. Same kernels' bits. A gate that
    // did not get its list within expert_tail_limit_us computes nothing, and the experts are queued again in today's order.
    // Bits: 1 blocks with a GDP mixer, 2 blocks with an attention mixer, 4 also in steps of two tokens (only with graphs). 0 = off. Changeable between steps (set_expert_tail).
    int expert_tail = 0;
    int expert_tail_limit_us = 6000;   // 1 .. 100000 (starting the reads of a block with many misses took 4 ms twice in 500 tokens)
    int expert_tail_fault = 0;         // tests: every n-th list is handed over after the limit
    // ---- the launches of a step go out as CUDA graphs, one per batch between two submissions (gpu/graph.h; docs/HOW-IT-WORKS.md
    // "One graph per block"): the same kernels, arguments and order with shorter pauses in between. The experts of expert_tail are
    // then a branch of the block's graph and not on a second stream. Schedule D with a ranked provider; without the graph API
    // of the driver, or after it refused a graph, everything is launched one by one. Changeable between steps (set_graphs).
    bool graphs = false;
    // Chained gates: behind a gated block of a step of one token, the gates of the next MoE blocks and the kernels that follow them
    // are queued before the routing of these blocks is known, a few blocks per graph; such a gate reads its mask and its weights
    // from host memory after its bell. Same kernels, same values. Needs graphs, the doorbell and expert_tail; a block that does not
    // fit, and every step without these, is queued as before. With it the graphs also hold a second reader (engine.cpp
    // read_behind_mixer) and the experts begin beside the mixer's large product. Changeable between steps (set_chain_gates).
    bool chain_gates = false;
    // Late lookahead: beside the shared expert of a MoE block the card predicts the routing of the next one from the streams as they
    // are then, with a copy of the routers in 4 bits; idle CPU helpers read the named RAM residents into the L3. The lookahead
    // above then runs only where ExpertProvider::long_prompt() is true. No value depends on it. The copy of the routers is made at
    // construction; without the VRAM for it: off. Changeable between steps (set_late_lookahead).
    bool late_lookahead = false;
    // Weight run-ahead (gpu/cuda.h): which small kernels prefetch the weights that the next matrix products read into the
    // GPU's L2 while they run (hints: no value depends on them). Bits: 1 the doorbell gate while it waits (up projection,
    // next router, head of the next mixer matrix), 2 the residual pass behind up (next router), 4 the router readback (the head of the mixer matrix),
    // 8 the GDP step (its output projection), 16 the residual pass behind the mixer (first matrix of the shared expert).
    int gpu_ahead = 0;
    int gpu_ahead_mix_mb = 8;  // how much of the mixer matrix (bits 1 and 4)
    // Weight reader: MB of the next mixer matrix that a kernel of its own reads into the L2, together with the up projection and
    // the next router, on a branch of the block's graph that no other kernel waits for. 0 = off. In steps whose launches go out as
    // graphs it takes the place of bits 1 and 4 of gpu_ahead; without graphs these bits stay in force. No value depends on it.
    int gpu_reader_mb = 0;
    // The matrix of every GDP mixer at about 11.35 bits per weight instead of 12.25 (gpu/mix11.h): fewer bytes per token,
    // bit-identical outputs. Only with 12-bit packing; a matrix that does not fit the format keeps its 12-bit form,
    // and so does an engine built for more than 2 rows per pass (max_rows), where the 12-bit product is faster.
    bool mix11 = false;
    int gpu_ahead_min_cpu = 0; // bit 1 only for blocks with a demand read or at least this many experts on the CPU
    // Experts of the next MoE block, guessed on the host from the router output of this one (routepred.h, load_route_map), whose
    // RAM records the idle CPU helpers read into the L3: how many per block, twice as many for the first one and in a step of
    // two tokens. 0 = off, and without a map. Needs TierOptions::warm. No value depends on it.
    int warm_guess = 0;
    // Measurement: empty kernels queued per MoE block behind the routed sum / in front of the GDP step
    int inject_gate = 0, inject_mix = 0;
    // ---- early start of the CPU experts (schedule D, rank-order sum). In a MoE block with CPU work, the CPU pool's
    // helpers start on the block's RAM residents (ExpertProvider::start_y) right after the routing, before the GPU experts
    // are queued and submitted and before the lookahead's host part; without it they start where the doorbell starts
    // them (bell on, gated blocks) or inside provider.finish_y. provider.finish_y joins them as before. Every row is
    // computed by the same canonical arithmetic into the same place: results are bit-identical. Changeable between steps
    // (set_early_cpu). EngineStats::early_cpu counts the blocks.
    bool early_cpu = false;
    // ---- several rows per pass (engine_rows.inl): step_rows() runs up to max_rows consecutive tokens through every block
    // together, the first one known and the others proposed (drafts). 1 = off: no memory, no code path. Fixed at construction:
    // the scratch buffers hold max_rows rows, and max_rows - 1 copies of the GDP states are kept for the rejected drafts.
    int max_rows = 1;
    int step_rows() const { return two_rows && max_rows < 2 ? 2 : max_rows; }     // most tokens of one step: what the expert provider is built for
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
// bias may be null (= zeros). keys_out, if not null, receives the n keys. prefilter: the same ids and weights, found from
// approximate keys and the exact keys of the few experts near the top (engine.cpp, route_prefilter); time only.
void route_topk(const f32* logits, const f32* bias, int n, int k, f32 routed_scale, bool score_space, int* ids, f32* w,
                f32* keys_out = nullptr, bool prefilter = true);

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
    // two-pass head: steps that ran the coarse pass, rows re-scored exactly, full-pass fallbacks (more selected rows
    // than the selection holds / void selection), steps checked by head2_verify, candidate steps that ran the full pass
    // directly after a fallback (not counted in h2_steps); h2_hist[k]: steps with 2^(k-1) < rows <= 2^k re-scored
    // (k = 0: 1 row)
    u64 h2_steps = 0, h2_rows = 0, h2_full_cap = 0, h2_full_flag = 0, h2_verified = 0, h2_skipped = 0;
    static constexpr int H2H = 20;
    u64 h2_hist[H2H] = {};
    // draft head: steps whose candidates came from the draft / that took the present head instead (too many rows; back-off),
    // selections repeated with a narrower window, rows scored exactly; certified passes, their pieces queued in front of
    // waiting gates / at the end of a window; proposals that were wrong, engine steps repeated after going back
    struct DraftStats {
        u64 steps = 0, wide = 0, skipped = 0, retries = 0, rows = 0, passes = 0, at_gate = 0, at_end = 0, wrong = 0, restores = 0, replayed = 0, full = 0;
        u64 repeated = 0;        // certified passes computed again because pieces beside a chained gate had got no word
        u64 slot[4] = {};        // the wrong ones by place in their window
    } dh;
    u64 row_passes = 0, row_rows = 0, row_kept = 0;      // step_rows: passes, rows computed, rows kept (`tokens` counts a pass once)
    // two tokens per step: steps, second tokens kept / taken back
    struct PairStats { u64 steps = 0, kept = 0, dropped = 0; } pair;
    // MTP drafts: proposals computed, asked for but not available, time of the calls (host clock, waiting included)
    // (sec: from the call to the candidates.) ahead: queued behind the output head of the step before; lost: of these, not used or
    // given up by the gate
    struct MtpStats { u64 drafts = 0, none = 0, ahead = 0, lost = 0; double sec = 0; } mtp;
    // speculation with them (DraftGen): guesses compared with the token that came / right; steps with one token / with two whose
    // second was kept / taken back, by the place of the first token in its window (4: no window), and their host time; pauses
    // (text on which the guesses do not pay) and the tokens generated in them
    struct SpecStats {
        u64 seen = 0, right = 0, single = 0, kept[5] = {}, dropped[5] = {}, pauses = 0, paused = 0;
        double ms_single = 0, ms_kept = 0, ms_dropped = 0;
        struct Kind { double sec[PH_COUNT] = {}; u64 loads = 0, loads1 = 0; } by[3];      // one token / two, kept / taken back: phase times, SSD loads (loads1: for the second token alone)
        u64 n_kept() const { u64 n = 0; for (u64 x : kept) n += x; return n; }
        u64 n_dropped() const { u64 n = 0; for (u64 x : dropped) n += x; return n; }
    } spec;
    int sched = 1;
    bool fuse = true, fuse_db = false;
    bool ffn1 = false;                       // some FFN runs as one launch on a column-stored W2 (EngineOptions::ffn1)
    u64 ranked_blocks = 0;                   // MoE block evaluations done with the rank-order sum
    u64 mix0_hits = 0, mix0_miss = 0;        // tokens whose block 0 product came from the table / was computed (EngineOptions::mix0_cache)
    u64 early_cpu = 0;                       // MoE blocks whose CPU experts were started right after the routing (EngineOptions::early_cpu)
    // EngineOptions::gap_probe: per MoE block with CPU work (schedule D), GPU clock from timing events, host clock from
    // QueryPerformanceCounter. "late": the GPU had finished everything queued before the routed sum (event A done) when
    // provider.finish returned.
    struct GapStats {
        u64 blocks = 0, late = 0;            // blocks measured; of which late
        double idle_before_us = 0;           // GPU idle between A (GPU experts done) and B (post-expert kernels start)
        double idle_before_late_us = 0;      // ... of which in late blocks
        double post_us = 0;                  // GPU time of the post-expert kernels (B -> C)
        double idle_after_us = 0;            // GPU idle between C (post-expert kernels done) and R (the next kernel starts)
        double host_delay_us = 0;            // host: provider.finish returned -> the next submission of the queue
        double host_delay_late_us = 0;       // ... of which in late blocks
        // host time inside the submissions of MoE blocks (schedule D): the flush before the router wait, the flush after
        // the GPU experts, the early flush (every MoE block of the probed steps, not only the measured ones)
        u64 n_flush_wait = 0, n_flush_experts = 0, n_flush_early = 0;
        double flush_wait_us = 0, flush_experts_us = 0, flush_early_us = 0;
        static constexpr int NH = 6;         // idle_before per block: < 5, < 10, < 20, < 50, < 200, >= 200 us
        u64 hist[NH] = {};
        u64 bell_blocks = 0;                 // measured blocks that were behind a doorbell gate (their idle_before includes
                                             // the gate's wait, their post time excludes it; host delay = finish -> doorbell)
    } gap;
    // EngineOptions::bell
    struct BellStats {
        u64 gates = 0;                       // gated batches (MoE blocks with CPU work followed by a MoE block in the step)
        u64 given_up = 0;                    // gates that reached their time limit; the batch was queued again without a gate
        u64 faults = 0;                      // injected faults (EngineOptions::bell_fault)
        u64 chained = 0, chains = 0;         // EngineOptions::chain_gates: gates that were queued ahead (they count in gates too), batches of them
        u64 cut = 0;                         // times that what was queued ahead was given up, for an expert that needs a launch of its own
        double spin_us = 0;                  // GPU time the gates waited for the doorbell
        static constexpr int NH = 7;         // wait per gate: < 2, < 5, < 20, < 50, < 200, < 1000, >= 1000 us
        u64 hist[NH] = {};
        double queue_us = 0;                 // host time queueing and submitting the gated batches (the CPU pool works meanwhile)
        double release_us = 0;               // host: provider.finish_y returned -> doorbell written
        double redo_us = 0;                  // host time queueing the batches again after a gate gave up
    } bell;
    // EngineOptions::expert_tail
    struct TailStats {
        u64 blocks = 0, pairs = 0;           // MoE blocks whose experts were queued with the mixer, and those experts
        u64 late_blocks = 0, late_pairs = 0; // of them: experts whose record was not by columns yet, queued after the routing
        u64 given_up = 0;                    // lists that came too late: the experts were queued again
        double wait_us = 0;                  // host: waiting for the word that a list was taken
    } tail;
    double total() const { double s = 0; for (double v : sec) s += v; return s; }
};
// Per-token breakdown (ms per token for every phase, total, total without provider.finish, pair counters).
// Reading the figures: the GPU runs the queued mixer and shared expert WHILE the host is inside provider.finish, so
// with a slow provider part of the GPU time hides in the finish phase and "total without provider.finish" is LOWER
// than what the engine costs once finish is fast (the same GPU time then shows up as the wait at sync B). The floor
// of the engine is measured by replaying recorded expert results (replay.h, `nc bench --replay`).
void print_breakdown(FILE* f, const EngineStats& s, const char* title);
std::string spec_line(const EngineStats::MtpStats& m, const EngineStats::SpecStats& s);      // MTP speculation in one line
std::string spec_phases(const EngineStats::SpecStats& s);      // the phases of the three kinds of steps
void print_lookahead(FILE* f, const EngineStats& s);     // the lookahead recall lines of print_breakdown alone (nothing when off)

// Intermediates of the LAST step, by the key names of ncref.py's dump without the token axis ("b3.x", "b3.S", "h", ...).
struct Trace {
    std::map<std::string, std::vector<f32>> f;
    std::map<std::string, std::vector<int>> i;     // "b{b}.ids", and "b{b}.sel" for attention steps in the sparse regime
    // (f also holds "b{b}.score" for attention steps in the sparse regime: the indexer score of every position < L)
};

// Read-only record of ONE step (Engine::set_record): what the routing and the sparse attention of that step chose. The
// step computes exactly the same thing with or without it: the routing is copied on the host after the provider took it,
// and the attended positions are copied by one more kernel per sparse-attention block (the engine's readback kernel, on
// the same stream, into a small host-mapped buffer), without any synchronisation.
struct PassRecord {
    bool experts = true;                 // wanted parts, set before set_record()
    bool attention = false;
    // filled by set_record()
    int top_k = 0, attn_topk = 0;
    std::vector<int> moe_blocks, attn_blocks;      // block numbers, in block order
    // filled by every step
    int pos = -1, token = -1;            // position and id of the token the step read (-1: an embedding was fed)
    std::vector<u16> ids;                // [moe_blocks][top_k]: routed experts, strongest routing key first
    std::vector<f32> weights;            // ... the gate weights of the routed sum
    std::vector<u8> tier;                // ... where the expert was when it was routed: a value of Tier
    enum Tier : u8 { VRAM = 0, RAM = 1, SSD = 2, UNKNOWN = 3 };
    int n_sel = 0;                       // attended positions per attention block: attn_topk in the sparse regime; 0 = the
                                         // context had at most attn_topk tokens and every position 0..pos was attended
    const int* sel = nullptr;            // [attn_blocks][n_sel], ascending; host-mapped memory of the engine: valid after a
                                         // step that returned logits or candidates, until the next step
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
    int floor_gives = 0;        // hand-overs because less than vram_floor was physically free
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
    size_t col_cap = (size_t)16 << 20;   // prefill::Options::col_cap (EngineOptions::ffn1: row copy of a column-stored matrix)
    int bank_sets = 1;         // sets of n_experts bank slots (1, or 2: next block's records staged during the current one)
    bool src_vram = true;      // provider with an ingestion source: slab residents read in place
    bool src_ram = true;       // ... RAM residents converted on the host instead of read from the SSD
    int host_threads = 3;      // threads converting RAM residents (more of them slow the SSD reads down: docs/DESIGN.md)
    // SSD reader geometry (prefill::Options io_*; 0 = the module's default 4 / 12 / 16): 16 requests of at most 4 records in
    // flight, 48 buffers (642 MB pinned, as the module's default): the needed experts are scattered in the file, a request
    // holds 1.6 of them on average. Measured with host_threads and host_inflight (docs/DESIGN.md)
    int io_inflight = 16, io_buffers = 48, io_run_records = 4;
    int host_inflight = 6;     // buffers being filled from RAM residents at a time (prefill::Options::host_inflight)
    // reads ahead of the routing (prefill::Options spec_*): needed share of a block from which the whole bank of the next one
    // is read, tokens from which the first block's bank is, tokens from which RAM residents are converted ahead where no
    // bank is read ahead, and SSD records added to them. Time only.
    double ahead_share = 0.6;
    int ahead_first = 8192, ahead_ram = 150, ahead_hot = 24;
    int ahead_router = 8192;   // segments of fewer tokens: those reads in the order of an early run of the router (prefill::Options::rank_below)
    // prompts of at least this many tokens: experts that lost their VRAM slot to the pass are kept in RAM when the pass reads
    // them from the SSD (ExpertProvider::ingest_retain); 0 = never. Placement only.
    int retain_tokens = 1;
    // Graded reader (`nc --ingest-budget graded`, the nc default; false = the fixed reader above, exactly the earlier
    // engine). Only when the reader above is the default 16 / 48 / 4: if the RAM available does not leave host_keep_ram_gb
    // next to what the pass plans (both host checks below), the smaller readers 16 / 32 / 4, 8 / 12 / 4 and 4 / 8 / 2
    // (reads in flight / buffers / records per buffer: 0.60, 0.40, 0.15 and 0.05 GiB of pinned ring for canonical
    // records of 3.34 MB) are planned in that order and the first that fits runs; the pass is refused only when none
    // does. The reader changes where and when records are read, never what the pass computes: identical results.
    // IngestStats::io_* report the reader that ran (or the last one tried when the pass was refused).
    bool io_graded = false;
    double debug_ram_avail_gb = 0;   // tests only: > 0 replaces the measured available RAM in the host checks
    // free VRAM required ON TOP of the pass's plan (Plan::vram_needed = its buffers + the reserve) before it
    // runs: the driver rounds every allocation up and the desktop shares the GPU, and when an allocation of the pass does
    // not fit above the reserve the pass is not run (status 0) although all is ready for it. 128 MB = a little more than one slab chunk.
    size_t vram_margin = (size_t)128 << 20;
    size_t debug_vram_taken = 0;     // tests only: other programs take that much between the plan and the pass
    // Parked attention caches: when the caches of the whole context leave no room for the wanted segment, some of them live
    // in host memory during the pass (RAM slots borrowed from the provider, else page-locked memory when enough RAM is
    // available) and take turns in ONE device cache memory, around the mixer of their block. Every segment then costs a
    // copy of their rows to the device; the kernels, their inputs and the results are the same.
    // -1 = automatic (requests of at least park_min_tokens, as few parked caches as the wanted segment allows, only when the
    // segment grows by a quarter or more), 0 = never, N >= 2 = that many caches whatever the memory (tests).
    int park = -1;
    int park_min_tokens = 16384;
    // > 0: the VRAM reserve during the pass (and the growth of the caches before it) when the wanted segment does not fit
    // with EngineOptions::vram_reserve; the configured reserve is back after the pass. 0 = off (default).
    size_t long_reserve = 0;
    // host memory that must stay after the pass took what it plans (IngestStats::host_planned): available
    // physical RAM (checked BEFORE the slab is shrunk for the pass, and again before the pass) and system commit left
    // (before the pass). Tests raise them. host_keep_ram_gb is `nc --ingest-keep-gb` (>= 0.5): 1.5 since 1.0.1; the 2.5 of
    // 1.0 refused the pass at default settings on a quiet 32 GB machine (the default arena leaves about 3 GB available and
    // the pass plans 0.7-0.9 GB), so every long prompt was fed by token steps.
    double host_keep_ram_gb = 1.5, host_keep_commit_gb = 3.0;
    // called next to cancel(): the pass is at block blocks_done of blocks_total (blocks x segments; an estimate, first 0)
    std::function<void(int blocks_done, int blocks_total)> progress;
    std::function<bool()> cancel;   // polled before every block; true = abandon (the sequence is then reset: pos() = 0)
    bool verbose = false;      // the module's per-segment lines
};
struct IngestStats {
    int status = 0;            // 1 = ingested, 0 = not run (reason in note: the caller feeds the tokens by step()), -1 = cancelled, or
                               // (note) the VRAM was taken meanwhile: the sequence was reset
    std::string note;
    int tokens = 0, segments = 0, segment = 0, bank_sets = 0;
    // SSD reader of the pass (the last one planned): reads in flight, buffers, records per buffer; io_level = its index in
    // the graded list (0 = the default reader; -1 = a reader fixed by the caller other than the default)
    int io_inflight = 0, io_buffers = 0, io_records = 0, io_level = -1;
    double sec = 0;            // whole call
    double sec_prepare = 0;    // quiesce + cache commit + plan + slab shrink
    double sec_pass = 0;       // Prefill::run
    double sec_after = 0;      // slab regrow + provider (counts, refill)
    double sec_wait_reads = 0;
    double sec_decode = 0, sec_route = 0, sec_host = 0;   // pass parts: packed-12 decode, host routing, RAM-record conversions (sum)
    u64 col_copies = 0;        // row-major copies of column-stored FFN matrices made by the pass (prefill::Stats::col_copies)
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
    // parked attention caches (IngestOptions::park): how many (0 = none), the host bytes they took, the bytes copied to the
    // device during the pass and the GPU time of the copies (both ways), the time to park them and to bring them back
    int parked = 0;
    size_t park_host = 0;
    u64 park_bytes = 0;
    double sec_park_copy = 0, sec_park_in = 0, sec_park_out = 0;
    size_t vram_reserve = 0;   // reserve in effect during the pass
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
    // Same as step() / step_cands(), but feeds a precomputed [cfg.dim] fp32 embedding vector instead of a token id.
    const f32* step_embed(const f32* embed, bool want_logits);
    const LogitCands* step_embed_cands(const f32* embed, f32 delta);
    // step(token, true) whose logits stay on the GPU: the candidate selection gpu::logits_cand(delta)
    // runs there and only the candidates are downloaded (a few KB instead of vocab floats). Returns nullptr when they
    // do not fit EngineOptions::cand_cap (or in trace mode): then fetch_logits() gives the whole row. Valid until the
    // next step. delta <= 0 (Sampler::cand_delta).
    const LogitCands* step_cands(int token, f32 delta);
    // ---- draft head (EngineOptions::draft_head). The host logic is DraftGen (draftgen.h); these are its parts.
    // step_draft: step_cands whose candidates are only PROPOSED (the draft's best rows, with their exact logits) unless
    // *exact comes back true (the present head ran). The final hidden state is kept as state v (0..3) of bank 0 or 1.
    const LogitCands* step_draft(int token, f32 delta, int bank, int v, bool* exact);
    bool draft_ready() const { return dh_on_; }
    const std::string& draft_status() const { return dh_why_; }
    // the certified pass over the first n states of a bank: cert_start only makes its pieces available (they are queued in
    // front of doorbell gates that wait for an SSD read, the rest by cert_flush); cert_wait: everything queued and done.
    // Then cert_cands(v): what step_cands would have returned for state v (null: not decidable from candidates), and
    // cert_row(v): its whole logits row. One pass at a time; cert_abort forgets it.
    void cert_start(int bank, int n, f32 delta);
    void cert_flush();
    void cert_wait();
    void cert_abort() { cert_left_ = 0; }
    const LogitCands* cert_cands(int v);
    const f32* cert_row(int bank, int v);
    // two checkpoints of the sequence state (mixer states; the attention caches only need their length). ckpt_save with an
    // undecided second token: the state before that token, without a copy
    void ckpt_save(int k);
    void ckpt_load(int k, int pos);          // pos: what pos() was at the ckpt_save
    // The same in the memory of the PC, for a longer way back: state_save copies the mixer states of the sequence at pos() (about
    // 32 MB). rewind puts them back and cuts the attention caches to pos, as long as the sequence was only fed further in between
    // (no reset(), no session). Between steps; the next steps give the bits they would have given then.
    void state_save(std::vector<f32>& v);
    void rewind(const std::vector<f32>& v, int pos);
    void draft_warm();                       // compiles the kernels (between steps)
    // ---- several rows per pass (EngineOptions::max_rows; schedule D, rank-order sum, a provider with max_rows() >= B).
    // step_rows(toks, B, delta) computes tokens toks[0 .. B) at positions pos() .. pos() + B - 1 and returns row 0's
    // candidates as step_cands(toks[0], delta) would (nullptr: fetch_logits()); pos() advances by one. While the token
    // sampled from the last returned row equals the next proposed one, row_next(delta) returns the next row's candidates
    // (pos() + 1 again). Not while the MTP head is in use (it keeps the hidden states of single steps and pairs only: dies).
    // rows_end() ends the pass: the rows after the last returned one leave no trace in the sequence
    // state (GDP states restored, attention rows dropped). Required before any other step. EXACT: a returned row and
    // the state behind it are the bits of single steps: every row's GDP step and attention step is a launch of its own
    // with the arguments a single step has (so the partition of the attention sum is that of its own context length), the
    // matrix products compute each row of a batch as they compute it alone, and the experts' rows and sums are per row.
    const LogitCands* step_rows(const int* toks, int B, f32 delta);
    const LogitCands* row_next(f32 delta);
    void rows_end();
    // ---- two consecutive tokens in one step (EngineOptions::two_rows), the second one on trial. step_pair(t0, t1, delta) is
    // step_cands(t0, delta) - same candidates, same bits, pos() + 1 - and also runs t1 at the next position. Then exactly one of
    //   pair_keep(delta)   t1 was right: the state, pos() and the return value are those of step_cands(t1, delta)
    //   pair_drop()        t1 was wrong: the engine is as if t1 had never been fed (one 30 MB copy on the GPU)
    // must come before any other step or use of the state (which dies otherwise; reset() and ckpt_load() imply the drop).
    // The *_draft forms propose the candidates with the draft head, as step_draft: state v of bank for that token.
    // Schedule D with the rank-order sum, no trace, no route hook, no recording, no time_attn, and a provider with max_rows() >= 2; two
    // free positions. pair_ready says whether that holds, *why what is missing.
    bool pair_ready(std::string* why = nullptr) const;
    bool rows_ready(std::string* why = nullptr) const;     // step_rows can run with this engine and these options
    const LogitCands* step_pair(int t0, int t1, f32 delta);
    const LogitCands* pair_keep(f32 delta);
    void pair_drop();
    const LogitCands* step_pair_draft(int t0, int t1, f32 delta, int bank, int v, bool* exact);
    const LogitCands* pair_keep_draft(f32 delta, int bank, int v, bool* exact);
    bool pair_open() const { return pair_open_; }
    void pair_warm();                        // compiles the kernels (between steps, on an empty sequence)
    // ---- MTP draft (EngineOptions::mtp). `token` is the one that will be fed next, at pos(): the candidates (as step_cands)
    // of the draft head for the token after it. nullptr: no proposal (no hidden state or too little text before it: see
    // MtpDraft::ready; or too many candidates). Waits for the GPU. Feeding another token afterwards is allowed. The logits of
    // the last step stay available (fetch_logits computes them again).
    bool mtp_ready() const;                  // built in and in use
    // switches the head off or on again between steps (measurement): off, the steps cost what they cost without it; on, it
    // starts with nothing known of the text so far. Best right after reset()
    void set_mtp(bool on);
    bool mtp_built() const { return mtp_on_; }
    u64 expert_loads(bool second_row = false) const { return prov_ ? prov_->loads(second_row) : 0; }        // ExpertProvider::loads
    const std::string& mtp_status() const { return mtp_why_; }
    const LogitCands* mtp_draft(int token, f32 delta);
    // The caller expects to ask for a guess after each of the next steps: a step whose output head is the draft of it (step_draft,
    // pair_keep_draft) then also queues the MTP block for the token that head will give, behind a gate that mtp_draft releases. The guess
    // is the same; its kernels are launched while the GPU works on the output head. A guess that is not asked for is dropped.
    // delta: that of the mtp_draft to come.
    void mtp_ahead(bool on, f32 delta = 0) { mtp_ahead_ = on; mtp_delta_ = delta; }
    void mtp_warm();                         // compiles the kernels (between steps, on an empty sequence)
    MtpDraft* mtp();                         // nullptr when not available or switched off
    // the draft head's cache as the auxiliary attention core of a session file: the core with the rows a file may hold now.
    // restore_pos(p, true) when session_load has filled it
    gpu::AttCore* mtp_core_for_save();
    // The whole logits row of the last step (downloaded now if step_cands kept it on the GPU), or nullptr if that step
    // computed no logits.
    const f32* fetch_logits();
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
    void restore_pos(int p, bool mtp_rows = false);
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
    int ingest(const int* ids, int n, const IngestOptions& o, IngestStats* st = nullptr,
               const f32* const* embed_override = nullptr);
    // Loads the kernels of the pass on a side thread, so that the first long prompt of the process does not wait for them;
    // returns at once. With an empty kernel cache it waits for finish_pass_kernels() (the engine has started) to go on; ingest()
    // ends it, and compiles what it needs itself.
    void load_pass_kernels(int gemm_order);
    void finish_pass_kernels() { gpu::set_side_rule(gpu::SideRule::all); }
    bool ingesting() const { return in_ingest_; }
    // Temporarily borrows VRAM from the expert slab (pauses background tier prefetch and shrinks the slab so at least
    // `bytes + vram_reserve` is free) and returns it afterwards. Used by the vision encoder between prefill passes.
    // borrow_vram_begin returns false when that much is NOT free afterwards (no slab, a provider that cannot vacate,
    // slab already empty): the caller must then allocate nothing and call borrow_vram_end().
    bool borrow_vram_begin(size_t bytes);
    void borrow_vram_end();
    // Between two tokens: makes room in the attention caches for `tokens` positions, exactly as the step that needs them would
    // (experts move out of the VRAM). false = other programs hold it: nothing has changed, and a step past kv_capacity() would
    // end the process, so the caller ends the answer. With a pass of two tokens still open no expert can move: close it, ask again.
    bool can_hold(int tokens, std::string* why = nullptr);
    // Between two tokens: gives slab chunks back until vram_floor is physically free again. Returns the slots given up.
    int  keep_floor();

    const ModelConfig& cfg() const { return cfg_; }
    const EngineOptions& options() const { return opt_; }
    // two-pass output head (EngineOptions::head2): in use, or why not ("off", "packing off", the eligibility reason)
    bool head2_active() const { return h2_on_; }
    const std::string& head2_status() const { return h2_why_; }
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
                                                             // when the slab has nothing left to give, the MTP head goes
    bool handover(size_t bytes_needed, size_t min_release);  // the same, releasing at least min_release (whole chunks)
    // Between steps (never inside a begin/finish): if less than `bytes` of VRAM is free (0 = EngineOptions::vram_reserve),
    // hands slab chunks over (exactly like a cache growth step) until at least that much is free or the slab is empty.
    // For the VRAM that other allocations take after the slab was sized (CUDA modules, the tier manager's host
    // registrations, other processes). Returns the slots given up.
    int ensure_free(size_t bytes = 0);

    // ---- options that may change between steps of a loaded engine (measurement: `nc abbench`); everything else is
    // fixed at construction. None of them changes a result (see EngineOptions).
    void set_sched(int sched);                         // 0 = old, 1 = D
    void set_fuse(bool on) { opt_.fuse = on; stats_.fuse = on; }
    void set_flush(bool on) { opt_.flush = on; }
    void set_early_flush(bool on) { opt_.early_flush = on; }
    void set_bell(bool on) { opt_.bell = on; }           // EngineOptions::bell
    void set_expert_tail(int bits, int limit_us, int fault = 0);   // EngineOptions::expert_tail, _limit_us, _fault
    void set_graphs(bool on) { opt_.graphs = on; }       // EngineOptions::graphs
    void set_chain_gates(bool on) { opt_.chain_gates = on; }          // EngineOptions::chain_gates
    void set_late_lookahead(bool on) { opt_.late_lookahead = on; }    // EngineOptions::late_lookahead
    void set_early_cpu(bool on) { opt_.early_cpu = on; } // EngineOptions::early_cpu
    void set_bell_limit_us(int us);                      // EngineOptions::bell_limit_us (1 .. 100000)
    void set_bell_fault(int mode, double ms, int every);   // EngineOptions::bell_fault* (tests)
    void set_bell_one_submit(bool on) { opt_.bell_one_submit = on; }
    void set_bell_blocks(int which) { if (which < 0 || which > 2) die("engine: bell_blocks = %d (0, 1, 2)", which); opt_.bell_blocks = which; }
    void set_gap_probe(bool on);
    void set_gpu_ahead(int mask, int mix_mb, int min_cpu) { opt_.gpu_ahead = mask; opt_.gpu_ahead_mix_mb = mix_mb; opt_.gpu_ahead_min_cpu = min_cpu; }    // EngineOptions::gpu_ahead
    void set_gpu_reader(int mb) { opt_.gpu_reader_mb = mb; }         // EngineOptions::gpu_reader_mb
    void set_warm_guess(int names) { opt_.warm_guess = names; }      // EngineOptions::warm_guess
    // The map behind EngineOptions::warm_guess, 23 MB of RAM; between steps. False with *why: no such file, damaged, or made for
    // another model; the engine then runs without the guess.
    bool load_route_map(const std::string& path, std::string* why);
    bool route_map_ready() const;
    // EngineOptions::mix11 on a loaded engine (comparisons in one process; between two generations). Converts every mixer
    // matrix in VRAM; needs about 180 MB free
    void set_mix11(bool on);
    void set_inject(int gate, int mix) { opt_.inject_gate = gate; opt_.inject_mix = mix; }
    // P of the routing lookahead (depth 1), 1 .. the P the engine was built with (its buffers); 0 is not allowed here:
    // set_lookahead(false) pauses it. The second prediction's P (lookahead_depth 2) stays the lookahead2 given at
    // construction, or follows p when none was given (< 0), whatever calls came before
    void set_lookahead_p(int p);
    // EngineOptions::lookahead_wrap / lookahead_skip / lookahead_split / lookahead_depth (at most the depth at
    // construction), between tokens (no-op without the lookahead)
    void set_lookahead_wrap(bool on);
    void set_lookahead_skip(int skip);
    void set_emb_cache(int rows) { opt_.emb_cache = rows < 0 ? 0 : rows; }      // EngineOptions::emb_cache
    void set_mix0_cache(int entries);                                            // EngineOptions::mix0_cache, at most the size at construction; empties it
    void set_lookahead_split(bool on) { opt_.lookahead_split = on; }
    void set_host_trim(bool on) { opt_.host_trim = on; }
    void set_lookahead_depth(int depth);
    int  lookahead_p_max() const;
    // brings the expert slab to exactly n slots (a chunk boundary, at most its size at construction): vacated and released
    // as by a hand-over, or grown while vram_reserve stays free (then the provider takes the new slots: set_vram_grow).
    // Between steps. Returns the slots now (less than n when the VRAM did not allow the growth).
    int  slab_to(int n);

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
    int step_token() const { return step_token_; }     // for the hook: the token of the current step, -1 for an embedding given by the caller
    // ---- read-only recording (the internals API of nc serve). set_record(&r) before a step: that step and the following
    // ones fill r, which must stay alive until set_record(nullptr) (the default: nothing is recorded, queued or copied).
    void set_record(PassRecord* r);
    // The final hidden state [cfg().dim] of the last step (the input of the output head); false when it had no logits.
    bool read_hidden(f32* out);

  private:
    struct Blk;
    struct Impl;
    int next_reads(int b, bool want_logits, void* reads);    // up to 4 reads (2 + folded lookahead reads)
    // token1 >= 0: two rows (step_pair)
    const f32* step_impl(int token, const f32* embed_override, bool want_logits, bool cands, f32 delta, int token1 = -1);
    const f32* head_(int token, bool cand_mode, f32 cand_delta);   // the logits / candidates of the hidden state Impl::hcur
    void gap_submit_();
    void pair_close_(const char* what) const { if (pair_open_) die("engine: %s with an undecided second token (pair_keep / pair_drop)", what); }
    void head_full_();                  // the logits row of the current hidden state into the device logits buffer
    void h2_verify_(f32 delta);         // EngineOptions::head2_verify
    void dh_slot_(int bank, int v, f32 delta);
    bool draft_step_(f32 delta);        // the end of a step_draft: true = cands_ holds the draft's candidates
    void cert_piece_();                 // queues the next piece of the certified pass
    const LogitCands* row_head_(f32 delta);     // the candidates of the open pass's hidden state Impl::hcur
    void tr(const std::string& key, unsigned long long src, size_t n);
    void reset_state();
    void kv_commit(int tokens);                        // commit the caches for `tokens` rows (may hand VRAM over)

    Checkpoint ck_;
    ModelConfig cfg_;
    EngineOptions opt_;
    ExpertProvider* prov_ = nullptr;
    gpu::ExpertSlab* slab_ = nullptr;
    Impl* m_ = nullptr;
    int n_run_ = 0, pos_ = 0, step_token_ = -1;
    int la_depth_built_ = 0;             // EngineOptions::lookahead_depth at construction (sizes of the prediction buffers)
    void la_retarget_();                 // the lookahead targets of every block, after a change of depth / wrap / skip
    bool la_enabled_ = true;
    EngineStats stats_;
    double load_sec_ = 0;
    size_t vram_dense_ = 0, vram_slab_ = 0;
    Trace trace_;
    RouteHook hook_;
    PassRecord* rec_ = nullptr;
    VacateFn vacate_;
    GrowFn grow_;
    int slab_target_ = 0;
    size_t grow_reserve_() const;                      // what slab_grow leaves free: vram_reserve, and a slack under vram_floor
    std::unique_ptr<gpu::VramBudgetRule> borrow_;      // borrow_vram_begin .. borrow_vram_end
    bool prov_seen_ = false, hook_owner_ = false, trace_scores_ = true;
    KvStats kv_;
    LogitCands cands_;
    int logits_state_ = 0;     // 0 = the last step has no logits, 1 = on the host (h_logits), 2 = on the GPU only (step_cands)
    bool h2_on_ = false;
    std::string h2_why_ = "off";
    bool h2_partial_ = false;  // logits_state_ 2 after a two-pass step: the device logits row is NOT computed (fetch_logits runs the full pass)
    int h2_skip_ = 0, h2_backoff_ = 0;   // candidate steps left that skip the coarse pass / the length of the last skip (0, 1, 2 .. 32)
    f32 h2_skip_delta_ = 0.0f;           // the delta those steps were counted for (another delta starts afresh)
    bool mtp_ahead_ = false;
    f32 mtp_delta_ = 0;
    int arm_pos_ = -1;         // the position of the token the output head in progress gives, -1: no guess wanted for it
    void mtp_rank_(unsigned long long x, f32 delta);
    void mtp_arm_();
    void mtp_cancel_();        // a queued guess is not wanted
    void mtp_give_up_(size_t bytes_needed);     // frees the MTP head for good: its VRAM is needed by the context
    bool pair_open_ = false;   // step_pair ran, its second token is undecided
    int pair_tok_ = -1;        // that token
    bool mtp_on_ = false;
    std::string mtp_why_ = "off";
    LogitCands mtp_cands_;
    bool dh_on_ = false;       // draft head available
    std::string dh_why_ = "off";
    int dh_bank_ = -1, dh_v_ = 0;        // the state slot of the step in progress (-1: not a draft step)
    bool dh_drafted_ = false;            // the last step's candidates came from the draft
    int dh_skip_ = 0, dh_backoff_ = 0;   // as h2_skip_ / h2_backoff_, for the draft
    int cert_bank_ = 0, cert_n_ = 0, cert_left_ = 0;   // the certified pass in progress: pieces not yet queued
    f32 cert_delta_ = 0;
    LogitCands cert_cands_;
    int rows_n_ = 0, rows_kept_ = 0;   // step_rows: rows of the open pass (0 = none open), rows returned so far
    bool in_ingest_ = false;   // inside the pass: a slab hand-over must not happen (dies)
    std::thread kernels_;      // load_pass_kernels
    void stop_kernels();
    prefill::ModelRef pass_model() const;
};

} // namespace nc
