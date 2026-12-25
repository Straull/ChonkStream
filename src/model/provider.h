// provider.h — the seam between the engine and whatever evaluates the routed experts (DESIGN.md §2, steps 4-8).
//
// Per MoE block and token the engine calls, in this order and from the thread that owns the CUDA context:
//     begin(moe_ord, ids, weights, k, gpu_slots, gpu_weights)      right after routing (sync point A)
//     [engine queues experts_run on the slab for the returned pairs; old schedule: then the mixer and the shared
//      expert; schedule D (the default): those were queued BEFORE the routing, so the GPU is busy during begin()]
//     [optional, routing lookahead: prefetch(moe_ord', ids', n) for one or two LATER MoE blocks of the same token;
//      only in tokens for which wants_prefetch() returned true at the start of the token]
//     if has_cpu_work() or no GPU pair was returned:  finish(r, z_cpu)      overlaps with the queued GPU work
//     [old schedule: the engine uploads z_cpu (sync point B) only when finish() was called. Schedule D: z_cpu IS
//      host-mapped memory that a kernel queued after finish() returns reads in place (no upload); finish() must have
//      written all `latent` floats before it returns and must not keep the pointer]
// and end_token() once per token after the last block (after the logits download, or with the tail of the step still
// queued when no logits were requested; the engine times it as its own phase).
// A provider that owns VRAM slots uploads them into the engine's slab (Engine::slab()); slot numbers returned in
// gpu_slots index that slab. A slot handed out by begin() must keep its record until the next begin() (the engine
// queues the expert kernels right after begin() returns). Re-using a slot LATER is safe only through an operation
// that is ORDERED BEHIND those kernels on the engine's stream: the synchronous slab_upload, or a copy queued on the
// same (default) stream (slab_upload_async, the tier manager's promotions). Never from another stream (DESIGN.md "One
// stream"; the one exception waits on the host for the copy's completion: TierOptions::promote_stream). In schedule D a synchronous upload inside begin() also waits for the mixer queued before it: correct, slow.
//
// Global expert id = moe_ord * n_experts + e (moe_ord 0..n_moe-1 in block order; n_moe = the MTP block).
#pragma once
#include <string>
#include <vector>

#include "../common/base.h"

namespace nc {

struct ExpertProvider {
    virtual ~ExpertProvider() {}
    // One token row at MoE ordinal moe_ord: ids[k], weights[k] in descending key order. Returns in gpu_slots /
    // gpu_weights (cleared first, same length, at most k entries) the pairs that live in the VRAM slab — possibly
    // none; records the rest as pending CPU work (and may start asynchronous I/O). Must not block on I/O.
    virtual void begin(int moe_ord, const int* ids, const f32* weights, int k, std::vector<int>& gpu_slots,
                       std::vector<f32>& gpu_weights) = 0;
    // Evaluates the pending non-GPU experts for the latent input r[latent] into z_cpu[latent]
    // (z_cpu = sum over the pending pairs of weight * W2 act(W1 r); zeros if none). Blocking. Clears the pending work.
    virtual void finish(const f32* r, f32* z_cpu) = 0;
    virtual bool has_cpu_work() const = 0;           // pending work after begin()
    // Routing lookahead (EngineOptions::lookahead): the engine PREDICTS that MoE ordinal moe_ord (a later block of the
    // token being computed) will route the n expert ids given, most likely first. A hint only: the provider may start
    // loading them, must not block, and must return exactly the same results whether or not it was called. May be
    // called between begin() and finish() of another ordinal. The default ignores it.
    virtual void prefetch(int moe_ord, const int* ids, int n) { (void)moe_ord; (void)ids; (void)n; }
    // Hint for the processor caches: score[e] for every expert e of ordinal moe_ord, higher = more likely to be routed soon. The
    // provider may let idle threads read up to k of its RAM residents ahead, until warm_stop(). Never changes a result.
    virtual void warm_hint(int moe_ord, const f32* score, int k) { (void)moe_ord; (void)score; (void)k; }
    virtual void warm_stop() {}
    // A better guess than warm_hint's has come: up to k RAM residents with a score not under `least` replace what was named, and the idle
    // threads start on them now. Called while they have nothing else to do: from set_waiting's function, or after finish.
    virtual void warm_renew(int moe_ord, const f32* score, int k, f32 least) { (void)moe_ord; (void)score; (void)k; (void)least; }
    // f is called again and again while finish waits for a read, until it returns true. nullptr: nobody
    virtual void set_waiting(bool (*f)(void*), void* arg) { (void)f; (void)arg; }
    // on: experts on their way into the VRAM change over between two steps, so that begin never names a slot that needs a kernel of its
    // own first. Never changes a result.
    virtual void swap_between_steps(bool on) { (void)on; }
    // Asked once at the start of every token when the routing lookahead is configured: false = "a prediction would
    // not pay right now" (e.g. hardly anything is being loaded). The engine then queues, downloads and computes
    // nothing for the lookahead during that token and does not call prefetch(). Never changes a result.
    virtual bool wants_prefetch() const { return true; }
    // The conversation holds a long prompt that was read in one pass: what will be routed is better known, and more of it comes from
    // the SSD, than after a short one. Changes only what is predicted (EngineOptions::late_lookahead).
    virtual bool long_prompt() const { return false; }
    virtual void end_token() {}                       // called once per token (statistics, rebalancing)
    // Called again and again while the card computes the output head of a step, until it returns true: work of end_token for which
    // nothing on the card waits. end_token does what is left, and all of it after a step without such a wait.
    virtual bool beside_head() { return true; }
    // Called once per token in schedule D, right after the last MoE block's experts are complete: the CPU experts are idle
    // until the next token (the dense tail of the step and the output head follow). Work of end_token may start here. The kernels behind
    // the experts are submitted already.
    virtual void moe_done() {}
    // What the card waited for the CPU rows of MoE ordinal moe_ord (the gate's own clock, us) in the step begin opened last, and how many
    // of its rows were not computed on the GPU. Called once the gate has opened, before the next begin. Placement only.
    virtual void gate_wait(int moe_ord, int cpu_rows, f32 us) { (void)moe_ord; (void)cpu_rows; (void)us; }
    virtual void sequence_reset() {}                  // Engine::reset(): a new conversation starts (placement statistics)
    virtual std::string stats_line() const { return ""; }

    // ---- RANK-ORDER interface: the result must not depend on where an expert lives.
    // A provider that implements it returns ranked() == true, and the engine (EngineOptions::rank_sum, default on) then
    // calls begin_ranked() in place of begin() and finish_y() in place of finish(); everything else is unchanged. The
    // weights are applied by the ENGINE, once, in the order of ids (gpu::moe_sum_rmsnorm): every expert's output must
    // therefore be the UNWEIGHTED canonical one (src/cpu/canon.h) whichever tier computes it.
    //   begin_ranked(moe_ord, ids, k, gpu_slots, gpu_ranks): as begin(); gpu_ranks[i] (same length as gpu_slots) is the
    //     position in ids[0..k) of the GPU pair gpu_slots[i]; every position appears at most once.
    //   finish_y(r, y): for every position i < k of the pending step that is NOT one of the gpu_ranks, writes row i of y
    //     (y + i * latent, latent floats) = W2 act(W1 r) of expert ids[i] in the canonical arithmetic (CpuExperts::
    //     evaluate_each); writes nothing else. Called iff has_cpu_work() after begin_ranked() (some position is not on the
    //     GPU). Schedule D: y is host-mapped memory read in place by a kernel queued after finish_y returns: every row
    //     must be written before returning and the pointer must not be kept.
    virtual bool ranked() const { return false; }
    // true: begin_ranked() (and begin_pair()) makes no GPU call that waits (a synchronous copy into a slot, for one). Needed by EngineOptions::expert_tail:
    // while begin_ranked() runs, a gate on the GPU waits for its result, and work submitted later does not pass that gate.
    virtual bool begin_no_wait() const { return false; }
    virtual void begin_ranked(int moe_ord, const int* ids, int k, std::vector<int>& gpu_slots, std::vector<int>& gpu_ranks) {
        (void)moe_ord; (void)ids; (void)k; (void)gpu_slots; (void)gpu_ranks;
        die("ExpertProvider::begin_ranked: this provider does not implement the rank-order interface");
    }
    virtual void finish_y(const f32* r, f32* y) { (void)r; (void)y; die("ExpertProvider::finish_y: not implemented"); }
    //   start_y(r, y): optional, between begin_ranked() and finish_y() with the same r and y, only when has_cpu_work():
    //     the provider may start computing rows now on other threads and return at once (the engine then queues GPU work
    //     before it calls finish_y, which completes every row). It must not change any row's value; the default does
    //     nothing (finish_y computes everything). The engine calls it right after begin_ranked() with
    //     EngineOptions::early_cpu, else (doorbell) after queueing the GPU experts; prefetch() for later ordinals may be
    //     called while the rows are being computed.
    virtual void start_y(const f32* r, f32* y) { (void)r; (void)y; }
    // SEVERAL ROWS of one pass (Engine::step_rows): B tokens routed at the same MoE ordinal as ONE step. ids[r * k + j] =
    // position j of row r; a position is r * k + j everywhere (gpu_ranks, the rows of y). start_rows / finish_rows take the
    // input of every row (r[0 .. B)). Same values as B steps of one row; the demand reads of all rows are in flight
    // together. max_rows(): the most rows the provider was built for (1: not supported).
    virtual int max_rows() const { return 1; }
    virtual void begin_rows(int moe_ord, const int* ids, int k, int B, std::vector<int>& gpu_slots, std::vector<int>& gpu_ranks) {
        (void)moe_ord; (void)ids; (void)k; (void)B; (void)gpu_slots; (void)gpu_ranks;
        die("ExpertProvider::begin_rows: this provider takes one row at a time");
    }
    virtual void start_rows(const f32* const* r, int B, f32* y) { (void)r; (void)B; (void)y; }
    virtual void finish_rows(const f32* const* r, int B, f32* y) { (void)r; (void)B; (void)y; die("ExpertProvider::finish_rows: not implemented"); }
    // ---- TWO TOKENS PER STEP, the second on trial (Engine::step_pair). max_rows() >= 2: begin_pair / start_pair / finish_pair take the place of
    // begin_ranked / start_y / finish_y in such a step: ids[2 * k] (row 0, then row 1), gpu_ranks and the rows of y are
    // positions 0 .. 2k - 1. end_token() once per step; then pair_done(keep) says whether row 1 counts as a token (keep) or
    // never happened as far as the statistics go.
    virtual void begin_pair(int moe_ord, const int* ids, int k, std::vector<int>& gpu_slots, std::vector<int>& gpu_ranks) {
        (void)moe_ord; (void)ids; (void)k; (void)gpu_slots; (void)gpu_ranks;
        die("ExpertProvider::begin_pair: this provider takes one row per step");
    }
    virtual void start_pair(const f32* r0, const f32* r1, f32* y) { (void)r0; (void)r1; (void)y; }
    virtual void finish_pair(const f32* r0, const f32* r1, f32* y) { (void)r0; (void)r1; (void)y; die("ExpertProvider::finish_pair: not implemented"); }
    virtual void pair_done(bool keep) { (void)keep; }
    // SSD loads (misses and speculative reads waited for) up to the last end_token(), all or those only the second row of a
    // two-row step needed; 0 when the provider does not count them
    virtual u64 loads(bool second_row) const { (void)second_row; return 0; }
    // demand reads the open step waits for (blocks with a "miss"); 0 when the provider does not know or has none
    virtual int pending_misses() const { return 0; }
    // Recording only (Engine::set_record): bit i of *mask = position i of the open begin_ranked() step waits for a read from
    // the SSD (its demand misses, a predicted read still in flight included). Read-only; false = this provider cannot tell.
    virtual bool miss_ranks(u32* mask) const { (void)mask; return false; }

    // ---- LAYER-MAJOR INGESTION (Engine::ingest, src/prefill). The pass evaluates the routed experts itself (pexp)
    // from canonical records; the provider only says where they are, and is told the prompt's routing afterwards.
    //   ingest_begin(): between steps, before the pass: complete or cancel everything asynchronous (promotions, fills,
    //     speculative reads) so that nothing moves until ingest_end(). The engine may then shrink the slab (vacate).
    //   ingest_source(): the provider answers the three queries below (false: every expert is read from the SSD).
    //   ingest_slot(moe_ord, e): the slab slot holding the expert's canonical record (read in place), -1 = none.
    //   ingest_host(moe_ord, e): the expert can be produced from host memory by ingest_host_fill (thread-safe, const).
    //   ingest_recent_tokens(): the last N prompt tokens whose routing the placement policy should see as recent.
    //   ingest_routes(n, moe_ord, t0, nt, ids, k): during the pass, on the pass's thread: the routing of prompt tokens
    //     t0 .. t0 + nt - 1 (of n) at MoE ordinal moe_ord, ids[i * k + j] (valid during the call only). Every (token,
    //     ordinal) pair of the pass is reported once, in any order of ordinals and segments.
    //   ingest_end(old, n_old, recent, n_recent): counts[moe_ord * n_experts + e] of the routing of the n_old earlier and
    //     the n_recent last tokens of the ingested prompt (null when the pass was cancelled or refused); placement work
    //     may resume.
    //   ingest_vram_loan(): after ingest_begin: no pass follows, only the slab's VRAM is lent (Engine::borrow_vram_begin). The
    //     experts of the lent slots are not read by anybody and nothing refills the slots at once afterwards: they should
    //     stay in host memory where possible.
    virtual void ingest_begin() {}
    virtual void ingest_vram_loan() {}
    virtual void ingest_routes(int n, int moe_ord, int t0, int nt, const i32* ids, int k) { (void)n; (void)moe_ord; (void)t0; (void)nt; (void)ids; (void)k; }
    virtual bool ingest_source() const { return false; }
    virtual int ingest_slot(int moe_ord, int e) const { (void)moe_ord; (void)e; return -1; }
    virtual bool ingest_host(int moe_ord, int e) const { (void)moe_ord; (void)e; return false; }
    virtual void ingest_host_fill(int moe_ord, int e, u8* dst) const { (void)moe_ord; (void)e; (void)dst; die("ExpertProvider::ingest_host_fill: not implemented"); }
    //   ingest_retain_wanted(moe_ord, e) / ingest_retain(moe_ord, e, record): the provider would like to keep this expert,
    //     which it dropped when the slab was shrunk, if the pass reads it from the SSD / its canonical record (valid during
    //     the call). Worker threads, several at a time. ingest_consumed(moe_ord): on the pass's thread, in the last segment:
    //     no query about this ordinal follows (its RAM residents may be overwritten by kept experts).
    virtual bool ingest_retain_wanted(int moe_ord, int e) const { (void)moe_ord; (void)e; return false; }
    virtual void ingest_retain(int moe_ord, int e, const u8* record) { (void)moe_ord; (void)e; (void)record; }
    virtual void ingest_consumed(int moe_ord) { (void)moe_ord; }
    //   ingest_heat(moe_ord, e): how much the expert was used so far (for reads ahead of the routing; 0 = unknown).
    virtual float ingest_heat(int moe_ord, int e) const { (void)moe_ord; (void)e; return 0; }
    virtual int ingest_recent_tokens() const { return 0; }
    //   ingest_borrow_ram(bytes): between ingest_begin and ingest_end: a contiguous range of the provider's page-locked RAM
    //     (its experts leave it for the SSD), nullptr = not possible. ingest_return_ram(): gives it back (before
    //     ingest_end). ingest_refill_ram(): after ingest_end: fills what was borrowed with experts again.
    virtual u8* ingest_borrow_ram(size_t bytes) { (void)bytes; return nullptr; }
    virtual void ingest_return_ram() {}
    virtual void ingest_refill_ram() {}
    virtual void ingest_end(const u32* counts_old, int n_old, const u32* counts_recent, int n_recent) {
        (void)counts_old; (void)n_old; (void)counts_recent; (void)n_recent;
    }
};

} // namespace nc
