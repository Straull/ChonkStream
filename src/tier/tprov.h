// tprov.h — the tier manager as the engine's ExpertProvider (src/model/provider.h). Header-only adapter.
//
//     CpuExperts cpu(ck.cfg);
//     TierOptions to;  to.ram_bytes = ...;  to.vram_slots = engine.slab() ? gpu::slab_slots(engine.slab()) : 0;
//     to.usage_path = "usage.bin";  to.n_moe = ck.cfg.n_moe + (use_mtp ? 1 : 0);
//     Tiers tiers(ck, engine.slab(), cpu, to);      // on the thread that owns the CUDA context
//     tiers.load_initial();
//     TierProvider prov(tiers);
//     engine.set_provider(&prov);
//     ... generate ...
//     tiers.save_usage();
//
// The engine's calling pattern (begin; finish only if has_cpu_work() or no GPU pair came back; end_token once per
// token) is exactly what Tiers accepts. end_token() runs the promotions RAM -> VRAM: by default Tiers::promote_async
// every token (prepares `rebalance_moves` promotions — `rebalance_moves_starved` while many experts are being loaded
// from the SSD, see TierProviderOptions — every `rebalance_every` tokens on an I/O thread and queues the VRAM
// copies of the prepared ones on the engine's stream: no synchronisation, ~0.02 ms of host time per move), or with
// rebalance_async = false the synchronous Tiers::rebalance (a move costs ~1 ms on the engine thread and synchronises
// with the GPU). A call that finds nothing to move costs one scan of the slot tables (t_tier: RESULT rebalance_noop_us).
#pragma once
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

#include "../load/json.h"      // widen_path
#include "../model/provider.h"
#include "tier.h"

namespace nc {

// How the routing of a prompt ingested by the layer-major pass counts in the heat (the placement statistic) used after it.
//   legacy: Tiers::add_counts twice: the counts of all tokens but the last ingest_recent_tokens() as if routed at once,
//     decayed by the length of the recent part, then the recent counts at full weight.
//   exact: the heat that token steps would have left: every routed pair weighs 2^-(age / half-life) with its age in
//     tokens and ordinals exactly as Tiers::begin counts it (a use at token t of n and ordinal o of L is
//     (n - 1 - t) + (L - 1 - o) / L tokens old), and the earlier heat decays by n tokens.
//   mix: (1 - alpha) x exact + alpha x the prompt's counts spread evenly over its tokens (same total weight per expert as
//     if every token had the prompt's average routing), with the ordinal factor and the decayed earlier heat of exact.
//   automatic: mix for a prompt of at least TierProviderOptions::heat_auto_tokens tokens, legacy below (the rule the
//     paired measurements support: mix pays after long prompts, and after any prompt with a small arena).
// Placement only: the generated tokens do not depend on it.
enum class IngestHeat { legacy, exact, mix, automatic };

// When the VRAM slots that the pass had taken from the experts are filled again (placement and timing only).
//   before: at once, in ingest_end(): the first token waits for it.
//   after:  in one go at the end of the second token step, i.e. behind the first token shown.
//   spread: TierProviderOptions::refill_per_token at a time, beside the tokens.
enum class IngestRefill { before, after, spread };

struct TierProviderOptions {
    int rebalance_moves = 1;      // promotions per rebalance call; 0 = never rebalance
    int rebalance_every = 1;      // tokens between rebalance calls (>= 1)
    // Adaptive rate (0 = off, the rate is rebalance_moves always): while the load average of the lookahead
    // gate below (SSD loads per token, moving average) exceeds rebalance_starved_loads, a call prepares
    // rebalance_moves_starved promotions instead of rebalance_moves. Why: measured on the four reference conversations
    // (paired series), a high rate pays only when the RAM arena is starved. With a
    // 17 GB arena (4-7 misses per token) 4 promotions per token are 2 % SLOWER than none (the GPU, not the CPU, is then
    // what a MoE block waits for, and every copy of 3.3 MB is on the token's path) while 1-2 are 2 % faster; with a
    // 6 GB arena (16-33 misses per token) 4 are 7 % faster than 2 and 22 % faster than none (the VRAM tier follows the
    // conversation faster, and every promotion frees a RAM record). `nc` runs 2 / 4 above 20 loads per token.
    int rebalance_moves_starved = 0;
    double rebalance_starved_loads = 20.0;
    bool rebalance_async = true;  // true: Tiers::promote_async (prepared during the token, copies queued on the engine's
                                  // stream at its end: ~0.02 ms of host time per move); false: the synchronous
                                  // Tiers::rebalance (~1 ms per move on the engine thread)
    // ---- lookahead gate (ExpertProvider::wants_prefetch). The routing lookahead costs the engine a fixed ~0.5 ms per
    // token (two more kernels per MoE block before sync point A, the host prediction) plus the speculative reads that
    // turn out wrong, and it only pays while experts are being loaded from the SSD. Measured with P = 6 against the
    // lookahead off (`nc bench --repeat`, later passes over the same sequence; loads = routed experts per token that
    // were not resident):   0 loads -3.6..-4.4 % (every speculative read wasted),   4.2 loads -1.2 %,
    // 12 loads +1.8 %,   15 loads +2.2 %;   fresh 500-token conversations: 6.7 loads +1.6 %, 17-27 loads +3.6..+4.5 %.
    // The provider therefore watches the demand — loads per token (misses + prefetched experts that were used), as a
    // moving average with weight 1/16 per token — and pauses the lookahead while the average is below
    // lookahead_off_loads, resuming once it exceeds lookahead_on_loads. The demand is observable while paused (every
    // load is then a miss) and does not depend on the lookahead. 0 / 0 = never paused.
    double lookahead_off_loads = 5.0, lookahead_on_loads = 7.0;
    // free VRAM slots (after the slab grew back) are refilled with the hottest non-VRAM experts: at most
    // this many fills prepared per token (Tiers::refill_vram; RAM residents and SSD reads), 0 = never. Asynchronous
    // promotions only (rebalance_async); with the synchronous rebalance the free slots are filled from RAM by its moves.
    // 12 is not tuned: no paired run compares it with another value.
    int refill_per_token = 12;
    // true: the promotion work of end_token (issue what is prepared, prepare the next ones: a conversion of 3.3 MB each on
    // an I/O thread) starts when the last MoE block of the token is done (ExpertProvider::moe_done), so that the
    // conversions run while the CPU experts are idle. Placement and timing only.
    bool promote_tail = false;
    // after the promotions of a token: up to this many experts that promotions threw out of the VRAM are read back into the RAM
    // (Tiers::read_back); with promote_tail in the quiet window between the last MoE block and the next token. 0 = never
    int read_back = 0;
    // the usage file is written every save_every tokens (atomically) besides the clean exit; 0 = never
    // here. A failed periodic save is reported once and does not stop the generation (Tiers::save_usage(false)).
    int save_every = 512;
    // after a layer-major ingestion (ExpertProvider::ingest_end) the slab has grown back with EMPTY slots: they are
    // refilled at once with the prompt's hottest experts (refill_vram + promote_async in a loop, on the engine thread)
    // for at most this many milliseconds; 0 = only the per-token refill above (refill_per_token per token).
    int ingest_refill_ms = 3000;
    IngestRefill ingest_refill = IngestRefill::after;
    // that refill reads at most this many experts from the SSD; the next hottest RAM residents take the other slots. < 0: a
    // third of the free slots. Beyond that the pause waits for the SSD (0.6 ms per expert, against 0.2 ms per slot for the
    // RAM residents), more than the load saved later is worth
    int ingest_refill_ssd = -1;
    // true: the experts of the slots that an ingestion pass takes become SSD experts at once instead of moving into the RAM
    // arena (Tiers::shrink_vram drop)
    bool ingest_vacate_drop = true;
    IngestHeat heat_mode = IngestHeat::legacy;    // weighting of an ingested prompt's routing (IngestHeat above)
    double heat_alpha = 0.75;     // IngestHeat::mix: the share of the even spread, in [0, 1]
    int heat_auto_tokens = 16384; // IngestHeat::automatic: prompts of at least this many tokens use mix, shorter ones legacy
    // diagnostic: after every ingestion pass (before the heat is changed and before the refill) this file is overwritten
    // with "CHS1 n managed vram_slots ram_slots half_life" and one line "tier heat" per expert (tier: 0 SSD, 1 RAM, 2 VRAM)
    std::string heat_snapshot;
    bool verbose = false;         // one line on stderr after the refill of an ingestion
};

class TierProvider : public ExpertProvider {
  public:
    explicit TierProvider(Tiers& t, const TierProviderOptions& o = TierProviderOptions()) : t_(t), o_(o) {
        if (o_.rebalance_moves < 0 || o_.rebalance_every < 1)
            die("TierProvider: rebalance_moves = %d (>= 0) / rebalance_every = %d (>= 1)", o_.rebalance_moves, o_.rebalance_every);
        if (o_.rebalance_moves_starved < 0 || !(o_.rebalance_starved_loads >= 0))
            die("TierProvider: rebalance_moves_starved = %d (>= 0) / rebalance_starved_loads = %g (>= 0)", o_.rebalance_moves_starved, o_.rebalance_starved_loads);
        if (!(o_.lookahead_off_loads >= 0) || !(o_.lookahead_on_loads >= o_.lookahead_off_loads))
            die("TierProvider: lookahead_off_loads = %g / lookahead_on_loads = %g (0 <= off <= on)", o_.lookahead_off_loads, o_.lookahead_on_loads);
        if (!(o_.heat_alpha >= 0.0 && o_.heat_alpha <= 1.0)) die("TierProvider: heat_alpha = %g (0 .. 1)", o_.heat_alpha);
        ema_ = 2.0 * o_.lookahead_on_loads;      // start running: a new conversation loads a lot; a warm one pauses after ~20 tokens
    }

    void begin(int moe_ord, const int* ids, const f32* weights, int k, std::vector<int>& gpu_slots, std::vector<f32>& gpu_weights) override {
        t_.begin(moe_ord, ids, weights, k, gpu_slots, gpu_weights);
    }
    void finish(const f32* r, f32* z_cpu) override { t_.finish(r, z_cpu); }
    // rank-order interface (provider.h)
    bool ranked() const override { return true; }
    bool begin_no_wait() const override { return true; }
    void begin_ranked(int moe_ord, const int* ids, int k, std::vector<int>& gpu_slots, std::vector<int>& gpu_ranks) override {
        t_.begin_ranked(moe_ord, ids, k, gpu_slots, gpu_ranks);
    }
    void finish_y(const f32* r, f32* y) override { t_.finish_y(r, y); }
    void start_y(const f32* r, f32* y) override { t_.start_y(r, y); }
    int max_rows() const override { return t_.max_rows(); }
    void begin_rows(int moe_ord, const int* ids, int k, int B, std::vector<int>& gpu_slots, std::vector<int>& gpu_ranks) override {
        t_.begin_rows(moe_ord, ids, k, B, gpu_slots, gpu_ranks);
    }
    void start_rows(const f32* const* r, int B, f32* y) override { t_.start_rows(r, B, y); }
    void finish_rows(const f32* const* r, int B, f32* y) override { t_.finish_rows(r, B, y); }
    void begin_pair(int moe_ord, const int* ids, int k, std::vector<int>& gpu_slots, std::vector<int>& gpu_ranks) override {
        pair_ = true;
        t_.begin_pair(moe_ord, ids, k, gpu_slots, gpu_ranks);
    }
    void start_pair(const f32* r0, const f32* r1, f32* y) override { t_.start_pair(r0, r1, y); }
    void finish_pair(const f32* r0, const f32* r1, f32* y) override { t_.finish_pair(r0, r1, y); }
    void pair_done(bool keep) override {
        if (!pair_) return;
        pair_ = false;
        t_.pair_done(keep);
        t_.topic_step();
        if (keep) { tokens_++; tokens_on_ += want_; }
        // the loads of the pair: of two tokens when both stay, else of the one that does
        if (keep) { gate(0.5 * pair_loads_); gate(0.5 * pair_loads_); }
        else gate(pair_loads_);
        save_step();
        t_.swap_promoted();
    }
    void prefetch(int moe_ord, const int* ids, int n) override { used_ = true; t_.prefetch(moe_ord, ids, n); }
    void warm_hint(int moe_ord, const f32* score, int k) override { t_.warm_hint(moe_ord, score, k); }
    void warm_stop() override { t_.warm_stop(); }
    void warm_renew(int moe_ord, const f32* score, int k, f32 least) override { t_.warm_renew(moe_ord, score, k, least); }
    void set_waiting(bool (*f)(void*), void* arg) override { t_.set_waiting(f, arg); }
    void swap_between_steps(bool on) override { t_.hold_promoted(on); hold_ = on; }
    bool has_cpu_work() const override { return t_.has_cpu_work(); }
    int pending_misses() const override { return t_.pending_misses(); }
    bool miss_ranks(u32* mask) const override { *mask = t_.miss_ranks(); return true; }
    bool wants_prefetch() const override { return want_; }
    bool long_prompt() const override { return t_.long_prompt(); }
    void moe_done() override {
        if (!o_.promote_tail) return;
        promote_step(tokens_ + 1);
        promoted_ = true;
    }
    void gate_wait(int moe_ord, int cpu_rows, f32 us) override { t_.gate_wait(moe_ord, cpu_rows, us); }
    void end_token() override {
        tokens_++;
        if (!promoted_) promote_step(tokens_);
        promoted_ = false;
        rest_step();
        if (!pair_) t_.swap_promoted();           // (two rows: in pair_done, behind the second one's head)
        end_token_rest();
    }
    bool beside_head() override {
        rest_step();
        if (pair_ || t_.promote_outstanding() == 0) return true;      // (two rows: in pair_done)
        const auto now = std::chrono::steady_clock::now();
        if (now - polled_ < std::chrono::microseconds(15)) return false;
        t_.swap_promoted();                       // their kernel is queued behind the head: nothing of this step reads a slot after it
        polled_ = std::chrono::steady_clock::now();
        return false;
    }

  private:
    void promote_step(u64 token) {
        // the rate of this call: the starved rate while the load average (of the tokens before this one) is high
        const bool starved = o_.rebalance_moves_starved > 0 && ema_ > o_.rebalance_starved_loads;
        const int moves = starved ? o_.rebalance_moves_starved : o_.rebalance_moves;
        tokens_starved_ += starved;
        const bool due = moves > 0 && token % (u64)o_.rebalance_every == 0;
        if (o_.rebalance_async) {
            // every token: completes / issues what earlier tokens prepared; prepares new moves on the due tokens
            if (moves > 0 || t_.promote_outstanding() > 0) t_.promote_async(due ? moves : 0);
            rest_ = true;
        } else if (due) t_.rebalance(moves);
    }
    // the part of promote_step that no copy waits for
    void rest_step() {
        if (!rest_) return;
        rest_ = false;
        t_.topic_step();
        if (o_.read_back > 0) t_.read_back(o_.read_back);
    }
    void end_token_rest() {
        if (burst_in_ > 0 && --burst_in_ == 0) refill_now();
        // free VRAM slots: start filling them (issued by the next token's promote_async).
        // Only with asynchronous promotions. With rebalance_async = false the next token's Tiers::rebalance
        // drains — i.e. CANCELS — every fill prepared here before it could be issued (refilling there would start up to
        // refill_per_token SSD reads and conversions per token for nothing, for as long as a slot stayed free); the
        // synchronous rebalance() itself fills free slots from RAM (one per move, no victim).
        if (o_.refill_per_token > 0 && refill_due_ && o_.rebalance_async) {
            if (t_.refill_vram(o_.refill_per_token) == 0 && t_.promote_outstanding() == 0) refill_due_ = false;
        }
        if (!pair_) save_step();
        // lookahead gate: demand of the token that just ended (see TierProviderOptions)
        tokens_on_ += want_;                      // the answer the token that just ended was computed with
        const Tiers::Stats s = t_.stats();
        const u64 loads = s.misses + s.pf_used_inflight + s.pf_used_ready;
        const double x = loads >= last_loads_ ? (double)(loads - last_loads_) : (double)loads;      // the counters were reset in between
        last_loads_ = loads;
        last_loads1_ = s.row1_loads;
        if (pair_) { pair_loads_ = x; return; }   // pair_done() knows how many tokens they were for
        gate(x);
    }
    // not fatal: a statistics file that cannot be written must not stop a generation
    void save_step() {
        if (o_.save_every <= 0 || tokens_ / (u64)o_.save_every == saved_) return;
        saved_ = tokens_ / (u64)o_.save_every;
        t_.save_usage(false);
    }
    void gate(double x) {
        ema_ += (x - ema_) / 16.0;                // (cmd_abbench in src/main.cpp shifts a restored average by this rule)
        if (want_ && ema_ < o_.lookahead_off_loads) { want_ = false; switches_++; }
        else if (!want_ && ema_ > o_.lookahead_on_loads) { want_ = true; switches_++; }
    }

  public:
    u64 loads(bool second_row) const override { return second_row ? last_loads1_ : last_loads_; }
    double load_average() const { return ema_; }      // loads per token, moving average
    std::string stats_line() const override {
        const Tiers::Stats s = t_.stats();
        const u64 pairs = s.hits_vram + s.hits_ram + s.misses + s.pf_used_inflight;
        const double n = (double)pairs;
        const double d = n > 0 ? 100.0 / n : 0.0;
        std::string line =
            strf("tiers: %llu routed pairs: VRAM %.1f%%, RAM %.1f%%, SSD miss %.2f%% (%llu misses, %.2f ms read + %.2f ms convert each); "
                 "%llu evictions, %llu promotions; CPU evaluate %.1f ms, waiting for reads %.1f ms, rebalance %.1f ms",
                 (unsigned long long)pairs, (double)s.hits_vram * d, (double)s.hits_ram * d, (double)s.misses * d,
                 (unsigned long long)s.misses, s.misses ? s.ms_io / (double)s.misses : 0.0, s.misses ? s.ms_convert / (double)s.misses : 0.0,
                 (unsigned long long)s.evictions, (unsigned long long)s.promotions, s.ms_eval, s.ms_wait, s.ms_rebalance);
        // the source of the reads, and the misses that were alone on the SSD
        line += strf("\nSSD reads: expert file %s; %llu reads from the file (misses, prefetches, fills), %llu re-read from the shards after a "
                     "failed file read; %llu records verified (%.1f ms); %llu steps with misses, %llu misses alone in flight (%.3f ms read each), "
                     "%llu read in pieces",
                     t_.expfile_active() ? "in use" : "not in use", (unsigned long long)s.xf_reads, (unsigned long long)s.xf_fallbacks,
                     (unsigned long long)s.xf_verified, s.ms_xf_verify, (unsigned long long)s.miss_steps, (unsigned long long)s.misses_alone,
                     s.misses_alone ? s.ms_io_alone / (double)s.misses_alone : 0.0, (unsigned long long)s.split_reads);
        if (t_.compact_arena())
            line += strf("\ncompact arena: %d records in slots of %zu bytes; compact file %s; %llu reads from it (misses, prefetches, fills), %llu re-read "
                         "from the version-1 file or the shards after a failed read; %llu records checked (%.1f ms); %llu records encoded (%.3f ms "
                         "each), %llu expanded (%.3f ms each)", t_.n_ram_slots(), t_.ram_stride(), t_.expfile2_active() ? "in use" : "not in use",
                         (unsigned long long)s.xf2_reads, (unsigned long long)s.xf2_fallbacks, (unsigned long long)s.xf2_checked, s.ms_xf2_check,
                         (unsigned long long)s.cx_encodes, s.cx_encodes ? s.ms_cx_encode / (double)s.cx_encodes : 0.0, (unsigned long long)s.cx_expands,
                         s.cx_expands ? s.ms_cx_expand / (double)s.cx_expands : 0.0);
        if (s.promo_prepared || s.ms_promo > 0)
            line += strf("\npromotions (asynchronous, %s): %llu prepared, %llu issued (%llu into free VRAM slots), %llu cancelled at issue, "
                         "%llu issue calls found a preparation still running; victims %llu back to RAM, %llu to SSD, %llu routed while "
                         "demoting (%.1f ms waited); promote_async %.1f ms", rate_text().c_str(), (unsigned long long)s.promo_prepared,
                         (unsigned long long)s.promotions, (unsigned long long)s.promo_free, (unsigned long long)s.promo_cancelled,
                         (unsigned long long)s.promo_late, (unsigned long long)s.demote_ram, (unsigned long long)s.demote_ssd,
                         (unsigned long long)s.promo_settled, s.ms_promo_settle, s.ms_promo);
        if (s.back_reads)
            line += strf("\nread back into RAM after a promotion: %llu experts, %llu of them routed before their read was complete", (unsigned long long)s.back_reads,
                         (unsigned long long)s.back_inflight);
        if (s.grow_calls || s.fills || s.fill_reads || s.fill_cancelled)
            line += strf("\nslab grown back (Tiers::grow_vram): %llu calls, %llu slots (%d managed now); refill from the SSD: %llu reads, %llu uploaded, "
                         "%llu dropped", (unsigned long long)s.grow_calls, (unsigned long long)s.grow_slots, t_.n_vram_slots(),
                         (unsigned long long)s.fill_reads, (unsigned long long)s.fills, (unsigned long long)s.fill_cancelled);
        if (s.vac_calls)
            line += strf("\nVRAM hand-over (Tiers::shrink_vram): %llu calls, %llu slots given up (%d left); their experts: %llu to RAM (%llu RAM residents "
                         "evicted for them), %llu to SSD; %.1f ms", (unsigned long long)s.vac_calls, (unsigned long long)s.vac_slots, t_.n_vram_slots(),
                         (unsigned long long)s.vac_to_ram, (unsigned long long)s.vac_evictions, (unsigned long long)s.vac_to_ssd, s.ms_vacate);
        if (s.pf_calls) {
            const u64 used = s.pf_used_ready + s.pf_used_inflight + s.pf_used_later;
            line += strf("\nprefetch: %llu ids offered in %llu calls: %llu not on SSD, %llu queued, of which %llu dropped (queue full), %llu cancelled "
                         "before the read and %llu routed while still queued (real misses); %llu speculative reads (%.2f ms each): "
                         "%llu used = %llu ready at begin + %llu in flight at begin (%.2f ms done, %.2f ms left to wait) + %llu by a later step; "
                         "%llu evicted unused (wasted reads), %llu unused in RAM; in flight at begin: %.2f%% of the routed pairs; prefetch() %.1f ms",
                         (unsigned long long)s.pf_ids, (unsigned long long)s.pf_calls, (unsigned long long)s.pf_resident, (unsigned long long)s.pf_queued,
                         (unsigned long long)s.pf_dropped, (unsigned long long)s.pf_cancelled, (unsigned long long)s.pf_late, (unsigned long long)s.pf_reads,
                         s.pf_reads ? s.ms_pf_io / (double)s.pf_reads : 0.0, (unsigned long long)used, (unsigned long long)s.pf_used_ready,
                         (unsigned long long)s.pf_used_inflight, s.pf_used_inflight ? s.ms_pf_lead / (double)s.pf_used_inflight : 0.0,
                         s.pf_used_inflight ? s.ms_pf_rest / (double)s.pf_used_inflight : 0.0, (unsigned long long)s.pf_used_later,
                         (unsigned long long)s.pf_wasted, (unsigned long long)(s.pf_reads > used + s.pf_wasted ? s.pf_reads - used - s.pf_wasted : 0),
                         (double)s.pf_used_inflight * d, s.ms_prefetch);
            if (s.warm_ids) line += strf("\nread ahead into the processor caches: %llu predicted RAM residents, %llu of them routed", (unsigned long long)s.warm_ids, (unsigned long long)s.warm_used);
            line += "\nprefetch by predicted rank, used/reads:";
            for (int r = 0; r < Tiers::Stats::PF_RANKS; r++)
                if (s.pf_rank_reads[r])
                    line += strf(" %s%d %llu/%llu", r == Tiers::Stats::PF_RANKS - 1 ? ">=" : "", r, (unsigned long long)s.pf_rank_used[r],
                                 (unsigned long long)s.pf_rank_reads[r]);
        }
        if (used_)                                 // only when the engine runs a lookahead at all
            line += strf("\nlookahead gate: %.1f SSD loads per token (moving average), lookahead %s; wanted in %llu of %llu tokens since start, %llu switches "
                         "(pauses below %.1f, resumes above %.1f loads per token)", ema_, want_ ? "running" : "paused", (unsigned long long)tokens_on_,
                         (unsigned long long)tokens_, (unsigned long long)switches_, o_.lookahead_off_loads, o_.lookahead_on_loads);
        return line;
    }

    // VRAM hand-over: the engine (Engine::set_vram_vacate) asks the provider to stop using slab slots >= keep before it
    // releases them. Tiers::shrink_vram does the bookkeeping (see tier.h).
    int vacate_vram(int keep) { return t_.shrink_vram(keep, in_pass_ && o_.ingest_vacate_drop); }
    // the slab grew back (Engine::set_vram_grow): the new slots are managed and refilled between the next tokens
    int grow_vram(int n) { const int a = t_.grow_vram(n); if (a > 0) refill_due_ = true; return a; }
    void sequence_reset() override { t_.conversation_end(); refill_due_ = true; burst_in_ = 0; }

    // ---- layer-major ingestion (provider.h "LAYER-MAJOR INGESTION"): VRAM residents are read in place by the pass,
    // RAM residents are converted back to canonical bytes on the pass's reader threads, the rest is read from the SSD.
    void ingest_begin() override {
        doc_n_ = 0;
        burst_in_ = 0;
        in_pass_ = true;
        t_.promote_drain();
        t_.prefetch_wait();
        t_.retain_open();
        if (!t_.quiescent()) die("TierProvider::ingest_begin: the tier manager is not quiescent after promote_drain / prefetch_wait");
    }
    void ingest_vram_loan() override { in_pass_ = false; }           // vacate_vram moves the experts into the RAM arena
    bool ingest_source() const override { return true; }
    int ingest_slot(int moe_ord, int e) const override {
        const int g = moe_ord * t_.experts_per_ordinal() + e;
        if (g < 0 || g >= t_.n_managed()) return -1;
        return t_.tier_of(g) == Tiers::VRAM ? t_.slot_of(g) : -1;
    }
    bool ingest_host(int moe_ord, int e) const override { return t_.ram_resident(moe_ord * t_.experts_per_ordinal() + e); }
    void ingest_host_fill(int moe_ord, int e, u8* dst) const override { t_.ram_canonical(moe_ord * t_.experts_per_ordinal() + e, dst); }
    bool ingest_retain_wanted(int moe_ord, int e) const override { return t_.retain_wanted(moe_ord * t_.experts_per_ordinal() + e); }
    void ingest_retain(int moe_ord, int e, const u8* record) override { t_.retain(moe_ord * t_.experts_per_ordinal() + e, record); }
    void ingest_consumed(int moe_ord) override { t_.retain_free(moe_ord); }
    float ingest_heat(int moe_ord, int e) const override { return t_.heat_of(moe_ord * t_.experts_per_ordinal() + e); }
    int ingest_recent_tokens() const override { return (int)std::ceil(4.0 * t_.half_life_tokens()); }
    u8* ingest_borrow_ram(size_t bytes) override { return t_.borrow_ram(bytes); }
    void ingest_return_ram() override { t_.return_ram(); }
    void ingest_refill_ram() override {
        if (t_.promote_outstanding() > 0) t_.promote_drain();
        Timer t;
        const int n = t_.refill_ram();
        if (n > 0 && o_.verbose) fprintf(stderr, "tiers: after the ingestion: %d RAM slots lent to it filled again in %.1f ms\n", n, t.ms());
    }
    // IngestHeat exact / mix: the prompt's routing weighted by token, accumulated during the pass (the pass's thread)
    void ingest_routes(int n, int moe_ord, int t0, int nt, const i32* ids, int k) override {
        if (o_.heat_mode == IngestHeat::legacy) return;
        if (o_.heat_mode == IngestHeat::automatic && n < o_.heat_auto_tokens) return;     // legacy for this prompt
        const int E = t_.experts_per_ordinal(), L = t_.n_managed() / E;
        if (doc_n_ == 0) {
            doc_n_ = n;
            const double h = t_.half_life_tokens();
            doc_w_.resize((size_t)n);
            doc_mass_ = 0;
            for (int t = 0; t < n; t++) {                    // 2^-((n - 1 - t) / h): the weight of a use at token t
                doc_w_[(size_t)t] = std::exp2(-(double)(n - 1 - t) / h);
                doc_mass_ += doc_w_[(size_t)t];
            }
            doc_hits_.assign((size_t)L * (size_t)E, 0.0);
        }
        if (n != doc_n_ || moe_ord < 0 || moe_ord >= L || t0 < 0 || nt < 0 || t0 + nt > n)
            die("TierProvider::ingest_routes: tokens %d + %d of %d (pass of %d), ordinal %d of %d", t0, nt, n, doc_n_, moe_ord, L);
        double* row = doc_hits_.data() + (size_t)moe_ord * (size_t)E;
        for (int i = 0; i < nt; i++) {
            const double w = doc_w_[(size_t)(t0 + i)];
            for (int j = 0; j < k; j++) {
                const int e = ids[(size_t)i * (size_t)k + (size_t)j];
                if (e < 0 || e >= E) die("TierProvider::ingest_routes: expert %d", e);
                row[e] += w;
            }
        }
    }
    void ingest_end(const u32* counts_old, int n_old, const u32* counts_recent, int n_recent) override {
        in_pass_ = false;
        const int kept = t_.retain_commit();
        if (kept > 0 && o_.verbose) fprintf(stderr, "tiers: %d of the experts dropped for the ingestion kept in RAM\n", kept);
        const int n = (counts_old ? n_old : 0) + (counts_recent ? n_recent : 0), M = t_.n_managed();
        if (n > 0 && !o_.heat_snapshot.empty()) write_heat_snapshot(n);
        // exact / mix: the new heat from the earlier heat (read before add_counts moves the decay clock) and the weights
        // gathered by ingest_routes; a pass that reported no routing (no MoE block run) keeps the legacy counting
        std::vector<f32> next, next_use;
        if (n > 0 && o_.heat_mode != IngestHeat::legacy && doc_n_ > 0) {
            if (doc_n_ != n) die("TierProvider::ingest_end: %d prompt tokens, the routing of %d reported", n, doc_n_);
            const int E = t_.experts_per_ordinal(), L = M / E;
            const double h = t_.half_life_tokens(), decay = std::exp2(-(double)n / h);
            const double a = o_.heat_mode == IngestHeat::exact ? 0.0 : o_.heat_alpha;     // mix, or automatic on a long prompt
            next.resize((size_t)M);
            next_use.resize((size_t)M);
            for (int g = 0; g < M; g++) {
                const double tail = std::exp2(-((double)(L - 1 - g / E) / (double)L) / h);    // the ordinal's age
                const u32 cnt = (counts_old && n_old > 0 ? counts_old[g] : 0u) + (counts_recent && n_recent > 0 ? counts_recent[g] : 0u);
                const double even = doc_mass_ * (double)cnt / (double)n;
                const double doc = tail * ((1.0 - a) * doc_hits_[(size_t)g] + a * even);
                next[(size_t)g] = (f32)(decay * (double)t_.heat_of(g) + doc);
                next_use[(size_t)g] = (f32)(decay * (double)t_.use_of(g) + doc);
            }
        }
        doc_n_ = 0;
        // the prompt's routing: earlier tokens first (their heat decays by the recent part's length), then the recent ones,
        // both in the CURRENT conversation (counted once with what begin() routes afterwards)
        if (counts_old && n_old > 0) t_.add_counts(counts_old, n_old, true);
        if (counts_recent && n_recent > 0) t_.add_counts(counts_recent, n_recent, true);
        if (!next.empty()) t_.set_heat(next.data(), next_use.data());
        if (n > 0) t_.topic_step(true);
        refill_due_ = true;
        last_ingest_fills_ = 0;
        last_ingest_refill_ms_ = 0;
        if (o_.ingest_refill_ms <= 0 || !o_.rebalance_async || !counts_old) return;
        if (o_.ingest_refill == IngestRefill::before) refill_now();
        else if (o_.ingest_refill == IngestRefill::after) burst_in_ = 2;
    }

  private:
    int free_vram() const {
        int n = t_.n_vram_slots();
        for (int g = 0; g < t_.n_managed(); g++) n -= t_.tier_of(g) == Tiers::VRAM;
        return n;
    }
    // fills the free VRAM slots with the hottest experts, for at most ingest_refill_ms, on the engine thread; between steps
    void refill_now() {
        Timer t;
        int iters = 0, started_all = 0;
        Tiers::RefillPlan plan = t_.refill_plan(o_.ingest_refill_ssd >= 0 ? o_.ingest_refill_ssd : free_vram() / 3);
        const u64 fills0 = t_.stats().fills;
        t_.hold_promoted(false);                  // here every copy is taken over as soon as it is complete
        for (;;) {
            // issue / complete what is ready first, then start new fills: a round that found every promotion job busy
            // must not end the loop when those jobs complete in the same round

            const int issued = t_.promote_async(0);
            const int started = t_.refill_step(plan);
            last_ingest_fills_ += issued;
            started_all += started;
            iters++;
            if (started == 0 && t_.promote_outstanding() == 0) break;
            if (t.ms() > o_.ingest_refill_ms) break;
            if (started == 0 && issued == 0) std::this_thread::yield();      // (a 1 ms sleep is 1-16 ms on Windows)
        }
        t_.refill_done();
        t_.hold_promoted(hold_);
        last_ingest_refill_ms_ = t.ms();
        if (o_.verbose) {
            int in_vram = 0;
            for (int g = 0; g < t_.n_managed(); g++) in_vram += t_.tier_of(g) == Tiers::VRAM;
            fprintf(stderr, "tiers: after the ingestion: %d VRAM slots refilled with the prompt's hottest experts in %.1f ms (%d jobs started, %llu experts from the SSD, %d rounds); "
                            "%d of %d VRAM slots hold an expert\n", last_ingest_fills_, last_ingest_refill_ms_, started_all, (unsigned long long)(t_.stats().fills - fills0), iters, in_vram, t_.n_vram_slots());
        }
    }

  public:
    int last_ingest_fills() const { return last_ingest_fills_; }
    double last_ingest_refill_ms() const { return last_ingest_refill_ms_; }

    Tiers& tiers() { return t_; }
    u64 tokens() const { return tokens_; }
    u64 tokens_starved() const { return tokens_starved_; }      // end_token() calls that used rebalance_moves_starved

    // ---- measurement (`nc abbench`): the provider's own state (token counter, lookahead gate, refill flag) and its
    // options, read and set between tokens. With Tiers::snapshot / restore this brings the provider back to the state
    // it had at a snapshot; the options may then differ from run to run (promotion rate, lookahead gate, refill, save).
    struct State {
        u64 tokens = 0, tokens_starved = 0, last_loads = 0, tokens_on = 0, switches = 0;
        bool want = true, used = false, refill_due = true;
        double ema = 0;
    };
    State state() const { return State{tokens_, tokens_starved_, last_loads_, tokens_on_, switches_, want_, used_, refill_due_, ema_}; }
    void set_state(const State& s) {
        saved_ = o_.save_every > 0 ? s.tokens / (u64)o_.save_every : 0;
        tokens_ = s.tokens; tokens_starved_ = s.tokens_starved; last_loads_ = s.last_loads; tokens_on_ = s.tokens_on; switches_ = s.switches;
        want_ = s.want; used_ = s.used; refill_due_ = s.refill_due; ema_ = s.ema;
        burst_in_ = 0;
    }
    const TierProviderOptions& options() const { return o_; }
    void set_options(const TierProviderOptions& o) {
        if (o.rebalance_moves < 0 || o.rebalance_every < 1 || o.rebalance_moves_starved < 0 || !(o.rebalance_starved_loads >= 0) ||
            !(o.lookahead_off_loads >= 0) || !(o.lookahead_on_loads >= o.lookahead_off_loads) || o.refill_per_token < 0 || o.save_every < 0 ||
            !(o.heat_alpha >= 0.0 && o.heat_alpha <= 1.0))
            die("TierProvider::set_options: invalid options");
        o_ = o;
    }

  private:
    void write_heat_snapshot(int n) const {
        FILE* f = _wfopen(widen_path(o_.heat_snapshot).c_str(), L"wb");
        if (!f) die("cannot write the heat snapshot %s", o_.heat_snapshot.c_str());
        fprintf(f, "CHS1 %d %d %d %d %.17g\n", n, t_.n_managed(), t_.n_vram_slots(), t_.n_ram_slots(), t_.half_life_tokens());
        for (int g = 0; g < t_.n_managed(); g++) {
            const Tiers::Tier t = t_.tier_of(g);
            fprintf(f, "%d %.9g\n", t == Tiers::VRAM ? 2 : t == Tiers::RAM ? 1 : 0, (double)t_.heat_of(g));
        }
        const bool bad = ferror(f) != 0;
        if (fclose(f) != 0 || bad) die("cannot write the heat snapshot %s", o_.heat_snapshot.c_str());
    }
    std::string rate_text() const {
        if (o_.rebalance_moves_starved <= 0) return strf("%d per token", o_.rebalance_moves);
        return strf("%d per token, %d while the load average exceeds %g SSD loads per token: %llu of %llu tokens since start", o_.rebalance_moves,
                    o_.rebalance_moves_starved, o_.rebalance_starved_loads, (unsigned long long)tokens_starved_, (unsigned long long)tokens_);
    }

    Tiers& t_;
    TierProviderOptions o_;
    u64 tokens_ = 0, tokens_starved_ = 0;
    // lookahead gate
    bool want_ = true, used_ = false;
    bool pair_ = false;                // a two-row step whose second row is undecided (pair_done)
    bool hold_ = false;                // swap_between_steps
    double pair_loads_ = 0;
    u64 saved_ = 0;                    // periodic saves of the usage file so far (tokens / save_every)
    bool promoted_ = false;            // moe_done() did this token's promotion work
    bool rest_ = false;                // ... but rest_step() is still to be called
    std::chrono::steady_clock::time_point polled_{};      // the last look at the copies (beside_head)
    bool refill_due_ = true;           // free VRAM slots may exist: try refill_vram at the end of the tokens
    double ema_ = 0;
    u64 last_loads1_ = 0;              // of last_loads_, those only the second row of a step needed
    u64 last_loads_ = 0, tokens_on_ = 0, switches_ = 0;
    bool in_pass_ = false;             // between ingest_begin() and ingest_end(), a pass (not a loan of VRAM only)
    int burst_in_ = 0;                 // IngestRefill::after: token steps until refill_now() (0 = none due)
    int last_ingest_fills_ = 0;         // VRAM slots filled by the refill after the last ingestion
    double last_ingest_refill_ms_ = 0;
    // IngestHeat exact / mix during a pass: prompt length (0 = nothing reported yet), per-token weights, their sum, and
    // the weighted uses per managed expert
    int doc_n_ = 0;
    std::vector<double> doc_w_, doc_hits_;
    double doc_mass_ = 0;
};

} // namespace nc
