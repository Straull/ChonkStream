// tier.h — expert tier manager (DESIGN.md §2 "Expert tiers" and "The MoE block schedule").
//
// Every routed expert of the managed MoE blocks lives in exactly one of three tiers:
//
//   VRAM  a slot of a gpu::ExpertSlab (canonical checkpoint bytes). The ENGINE evaluates it with gpu::experts_run;
//         the manager only says which slots (begin()).
//   RAM   a slot of the arena: one VirtualAlloc of fixed-size records in the CPU kernel's layout
//         (CpuExperts::to_record), evaluated by CpuExperts::evaluate inside finish(); or, with the compact file in use,
//         COMPACT records in slots of the largest compact record (see "COMPACT ARENA" under "I/O").
//   SSD   everything else. A routed SSD expert ("miss") is read straight from its byte range in the safetensors
//         shard with unbuffered overlapped I/O, converted into a RAM slot chosen by the eviction policy, evaluated,
//         and stays in RAM. With the expert file in use it is read, already converted, straight into the RAM slot
//         (see "EXPERT FILE" under "I/O").
//
// Global expert id  g = moe_ord * cfg.n_experts + e   (moe_ord 0..cfg.n_moe-1 in block order, cfg.n_moe = MTP block).
//
// ---------------------------------------------------------------------------------------------------- one MoE step
//   begin(moe_ord, ids, weights, k, gpu_slots, gpu_weights)          step 4 of the block schedule, ONE token row
//       classifies the k routed experts, returns the VRAM residents as (slot, weight) pairs for gpu::experts_run
//       (cleared first; pass n = gpu_slots.size()), pins the RAM residents, picks a RAM slot for every miss and
//       STARTS its SSD read (all misses of the step are in flight when begin() returns; it never waits).
//   finish(r, z_cpu)                                                 step 7
//       z_cpu[latent] = sum over the non-VRAM experts of the pending step of weight * W2 act(W1 r):
//       RAM residents first (one CpuExperts::evaluate call), then the misses in the order their reads complete
//       (everything that is ready is evaluated in one call). Blocks until z_cpu is complete.
//       REQUIRED when has_cpu_work() is true after begin(); OPTIONAL otherwise (all k experts in VRAM, or k = 0): it
//       then only writes zeros, and the next begin() / rebalance() is legal without it. This is the calling pattern
//       of src/model/provider.h (ExpertProvider); src/tier/tprov.h is the ready-made adapter.
//   z = z_gpu + z_cpu is the routed sum of spec 05 §4.5.
//
// Duplicated ids in one step are legal: every occurrence contributes its weight (a duplicated miss is read once).
// k may be anything in [0, cfg.top_k].
// finish(): the misses of a step are summed in the order their reads complete, so z_cpu of a step with several misses is
// not bit-reproducible from run to run (fp32 summation order; the differences are of the order of 1e-7 relative).
// The rank-order pair begin_ranked() / finish_y() (what the engine uses by default) returns one
// UNWEIGHTED canonical row per position instead (src/cpu/canon.h, CpuExperts::evaluate_each); the engine adds them in the
// router's order. Then no completion order, placement, promotion or thread count changes a bit of the result
// (tests/t_tier R, tests/t_engine "rank-order", the real-model runs of docs/DESIGN.md section 2).
//
// ---------------------------------------------------------------------------------------------------- policies
// Usage statistics  per expert a persistent total (u64, number of times routed; saved by save_usage()), the number
//                   of CONVERSATIONS that routed it at least once (conversation_end() closes one; usage file version
//                   2), and an exponentially decayed counter ("heat": +1 per use, half-life TierOptions::half_life_tokens
//                   tokens) that follows the current conversation. Half-life: the library default of TierOptions is
//                   2000 tokens (what the unit tests assume); `nc` passes 50 (--half-life, measured on real routing
//                   traces: 50 tokens halves the misses of 2000). add_counts() adds routing that did not go through
//                   begin() (a batched ingestion). With a usage file the heat starts at the value the
//                   historical frequency predicts, T * tau / (N + tau) (T uses of the expert in N recorded steps of
//                   its block, tau = half_life / ln 2), so that the first decisions are not blind.
//                   The usage file is accepted only for the checkpoint it was written for. Its identity is the layout
//                   (number and sizes of the shards, expert dimensions, number of MoE ordinals, shard/offset of every
//                   expert of ordinal 0) AND the content of three whole experts of ordinal 0 (first, middle, last),
//                   hashed: two checkpoints of the same architecture written by the same tool (another seed, a
//                   fine-tune) have identical sizes, names and offsets. A file that does not match is ignored with a
//                   message (and overwritten by the next save_usage()). The decay is applied per begin() call with
//                   2^(-1/(half_life * managed ordinals)): "tokens" assumes one begin() per managed ordinal and token.
// Initial placement load_initial(): experts by descending total; the hottest go to VRAM, the next ones to RAM. With
//                   TierOptions::place_by_conv (`nc --place-by conv`, the default of nc) and a usage file holding at
//                   least conv_min (8) conversations: by descending number of conversations, then total. Measured on the
//                   four reference conversations, each placed from the 18 OTHER recorded conversations (held out), 17 GB
//                   arena, 2528 VRAM slots, 2 runs each: misses -21 % (3485 -> 2749 per conversation), 57.05 -> 59.62
//                   tokens/s (+4.5 %; code1 +1.3 %, fr1 +5.8 %, story1 +5.4 %, math1 +5.5 %) (docs/DESIGN.md section 2). Ties
//                   (and everything without a usage file): ascending global id (default), i.e. the first MoE blocks
//                   entirely in VRAM, the next ones in RAM, the last ones on the SSD; or, with TierOptions::interleave
//                   (`nc --first-placement interleave`), INTERLEAVED across the MoE ordinals: ascending (expert index
//                   e, ordinal), so that every block gets the same share of VRAM and RAM .
//                   Measured on cold starts (no usage file, 14 GB arena, 2363 VRAM slots, synchronous promotions):
//                   interleaving is SLOWER, by 4-7 % over the first 100 tokens and 5-9 %
//                   over 500 (code1: 7248 instead of 5880 misses in 500 tokens), and every block then has CPU work
//                   (28.0 instead of 25.3 blocks per token with a sync B). The early blocks of this model route over
//                   many more distinct experts than the late ones, so covering them entirely saves more misses than
//                   an even share does. Ascending id therefore stays the default.
// RAM eviction      decayed frequency: a miss takes a free slot if there is one, otherwise the slot whose expert has
//                   the lowest heat (one linear scan of the slot table per step with misses). Experts of the pending
//                   step are never evicted. The heat of an expert survives its eviction, so an expert that keeps
//                   missing soon outranks residents that are merely old.
// rebalance()       between tokens: while the hottest RAM expert P is clearly hotter than the coldest VRAM expert V
//                   (heat(P) > promote_ratio * heat(V) + promote_margin), SWAP them: P's canonical bytes are
//                   recovered from its RAM record (CpuExperts::from_record, ~0.3 ms, no SSD traffic), V's canonical
//                   bytes are downloaded from its VRAM slot and converted into P's old RAM slot, P is uploaded into
//                   V's slot. V therefore stays available in RAM (it is still warmer than most of the RAM tier).
//                   A free VRAM slot is filled without displacing anything. Synchronous: ~1 ms per swap on the
//                   calling thread (measured 0.95-1.0 ms per token in the engine at one swap per token).
// promote_async()   the same policy OFF the critical path, called once per token between tokens:
//                   1. PREPARE (call n): the hottest RAM experts P that pass the hysteresis against the coldest VRAM
//                      expert are chosen; their RAM slot is protected (never evicted, never handed to a miss or a
//                      prediction) and an I/O thread converts the record into a page-locked buffer (from_record, ~0.3 ms)
//                      while the next token is computed.
//                   2. ISSUE (call n + 1): for every prepared P (hottest first) the victim V = the coldest VRAM expert
//                      NOW is chosen and the hysteresis checked again (else the preparation is dropped); then, on the
//                      calling thread's CURRENT stream (the engine's one stream): [download_async(V's slot -> pinned B)
//                      when demote_keep,] upload_async(pinned A -> V's slot), record(event), and the tables switch at
//                      once: P is a VRAM expert (kernels queued later read it: stream order); kernels queued earlier still
//                      read V (stream order). DEFAULT (demote_keep = false): V becomes an SSD expert at once (its heat and
//                      total are kept, it competes like any SSD expert) and P's old RAM slot is free. ~10-20 us of host
//                      time per move; the buffer A is reused only once the event has completed.
//                   3. demote_keep = true: V is "demoting" into P's old RAM slot; when the event has completed (polled
//                      at begin() and at the next call, never waited for), an I/O thread converts B into the RAM slot
//                      (to_record) and V becomes an ordinary RAM resident. A step that routes V before that (rare: V is
//                      the coldest VRAM expert) waits for the copy and converts on the engine thread
//                      (Stats::promo_settled).
//                      The victim is ALSO kept, whatever demote_keep says, while every managed expert can be resident
//                      (VRAM slots + RAM records >= experts: small models, very large arenas): dropping it would create
//                      SSD misses in a configuration that has none (tests/t_tier X12).
//                   A free VRAM slot is filled without a victim. The GPU executes the 3.3 MB copies (PCIe) in stream
//                   order between the tokens; the next token's synchronous embedding upload waits for them.
//                   Measured (`nc run` on four 500-token conversations, usage file of the
//                   reference series, 2363 VRAM slots, pack12 on; tokens/s, mean of the four conversations, 1-4 runs
//                   each; single runs differ by 1-2 %):
//                                                 14 GB arena (4497 RAM records)   6 GB arena (1927 RAM records)
//                     no promotion (--rebalance 0)      45.73                          23.68
//                     synchronous, 1 per token          (one run, code1, 17 GB arena: 48.98 against 52.77 async)
//                     async 1 / 2 / 4 per token, keep   47.23 / 48.05 / 46.87          25.69 / 27.07 / 28.52
//                     async 2 / 4 per token, to SSD     48.69 / 48.18                  27.34 / 29.34
//                   A second series at the reference capacity, which the series above could not run (same
//                   conversations and usage file, automatic VRAM =
//                   2528 slots, victims to the SSD, old and new interleaved, undisturbed runs only: 1-3 per conversation
//                   at 17 GB, 1-2 at 6 GB; tokens/s, mean of the four conversations):
//                                                 17 GB arena (4-7 misses per token)   6 GB arena (16-33 misses per token)
//                     previous binary, its defaults     47.13                          23.51
//                     previous binary + packing         51.94  (1 synchronous promotion per token)
//                     no promotion (--rebalance 0)      53.86                          25.05
//                     async 1 per token                 54.98
//                     async 2 per token                 54.92                          28.36
//                     async 4 per token                 52.81                          30.46
//                     adaptive: 2, 4 above 20 loads     54.73                          29.99   <- default of `nc` (tprov.h)
//                   So the rate that is the best when the arena is starved (4) is 2 % SLOWER than no promotion at all at
//                   the quiet-machine capacity: there a MoE block waits for the GPU, not for the CPU ("sync B" 1.8-2.4 ms
//                   per token against 0.4-1.3 without promotions), and the copies sit on the token's path (the embedding
//                   upload of the next token, which waits for them, takes 0.38-0.45 ms with 4 per token, 0.20-0.26 with
//                   2, 0.10-0.16 with none). The rate is therefore chosen by the provider from its load average
//                   (TierProviderOptions::rebalance_moves_starved).
//                   Host time of promote_async in the engine: 0.06-0.18 ms per token (was 0.95-1.0 ms synchronous).
//                   rebalance() and the destructor first complete / cancel everything outstanding (promote_drain()).
//                   With reports of gate_wait() the heat is multiplied by the benefit of the block (TierOptions::promote_benefit).
//                   Measured 25 December 2026, eight prompts outside the published ones, 256 tokens, 19 GiB, 16 pairs: 35 us less
//                   waiting for the CPU at the gates per token (s.e. 9), 0.06 ms less per token, as many misses.
//
// ---------------------------------------------------------------------------------------------------- prefetch
// prefetch(moe_ord, ids, n) is a HINT from the engine's routing lookahead: "ordinal moe_ord will probably route these
// experts in a moment". Ids that are on the SSD are queued for a SPECULATIVE read; the call never blocks and never
// changes a result or a usage statistic (totals and heat count real routing only, so the VRAM placement policy sees
// no prefetch).
//   Read scheduling  the queue is ordered by target ordinal (the one routed next first), then by predicted rank; a
//                   new prediction for an ordinal replaces what is still queued for it. At most
//                   TierOptions::prefetch_inflight (1) speculative reads are in flight; the next one is started by
//                   the engine thread's calls prefetch(), begin() and finish(), and its ReadFile call (~50 us for
//                   3.3 MB) is handed to an I/O thread. Real misses keep their priority through that cap and through
//                   the order of issue (the misses of a step are issued in begin(), before the prediction for the
//                   next ordinal arrives): the SSD delivers ~4 GB/s whatever the queue depth (see "measured"), so a
//                   speculative read beside real misses can cost the step at most its own share. With
//                   TierOptions::prefetch_yield speculative reads start only while NO read of a real miss is
//                   outstanding (one is prepared, "armed", and started by the I/O thread that receives the
//                   completion of the last real read); measured on real conversations that is slightly slower.
//                   Only when its read is started (or armed) does a prediction get a RAM slot (eviction policy as
//                   for a miss). A speculative read in flight is never cancelled (CancelIoEx was measured: it does
//                   not shorten an unbuffered read that the device has already accepted).
//   When begin() routes a predicted expert
//                   read complete   -> an ordinary RAM hit                           (Stats::pf_used_ready)
//                   read in flight  -> a pending load of the step: finish() waits for the REST of it; no second
//                                      read is issued                                (Stats::pf_used_inflight)
//                   still queued / armed -> an ordinary miss                         (Stats::pf_late, also a miss)
//   Protection      a prefetched expert has no usage history, so "lowest heat is evicted" would throw it out at the
//                   next miss. It is therefore not evictable from the moment its read starts until the begin() of
//                   the ordinal it was predicted for has passed (or, as a safety net, until one begin() per managed
//                   ordinal has passed). After that the prediction is known to be right (the expert was used: it
//                   now has heat like any routed expert) or wrong: the expert stays in RAM as an ordinary resident
//                   with the heat it had before (it is "stale") and is evicted when that heat is the lowest
//                   (Stats::pf_wasted) — unless a later step uses it first (Stats::pf_used_later). A queued
//                   prediction whose target ordinal is routed without it is dropped (Stats::pf_cancelled).
//   Bounds          at most TierOptions::prefetch_queue predictions are queued (the least urgent are dropped:
//                   Stats::pf_dropped); slots that are being loaded or protected never exceed n_ram_slots() - top_k *
//                   TierOptions::max_rows, so a step of only misses always finds its slots.
//   Demand gate     whether the engine predicts at all is decided token by token by the provider (tprov.h, "lookahead
//                   gate"): with nothing to load every speculative read is wasted (measured on a sequence whose experts
//                   are resident: 1.8 reads per token, none used, generation 3.6-4.4 % slower than without lookahead),
//                   so the lookahead pauses while fewer than ~5 experts per token are being loaded.
//
// ---------------------------------------------------------------------------------------------------- I/O
// EXPERT FILE. With TierOptions::expfile_path (nc --expfile, default auto) every read of an expert that is not for the
// checkpoint identity comes from the derived expert-record file data\experts.ncx (docs/EXPFILE.md) when it is in use: a miss,
// a speculative prefetch read, and the start-up fill of the RAM arena and (expfile_vram) of the VRAM slab.
// A record is already in the CPU kernel's layout and sector-aligned: a RAM read is ONE unbuffered read of
// record_stride bytes straight into its arena slot (no staging buffer, no to_record); a VRAM read (start-up fill)
// lands in the staging buffer and an I/O thread converts it back with CpuExperts::from_record (exact inverse of to_record:
// every VRAM slot filled from the file is byte-identical to the shard bytes, tests/t_tier S1-1). With the file the arena
// stride is the record rounded up to a sector (Nano: unchanged, 816 sectors). Results are bit-identical with and without
// the file (the same records reach the same kernels: the canonical arithmetic of src/cpu/canon.h; t_tier S1, nc logits /
// check / run hashes, docs/DESIGN.md section 2, the derived expert file).
//   Open (constructor): the identity WITH its content part (expfile::checkpoint_identity; its layout part must equal the
//   manager's own), then expfile::File::open (magic, versions, header hash, kind FULL, record layout version, layout probe of
//   THIS converter, identity, geometry, completion, size, table hash, every entry) and spot_check (first, last and
//   expfile_spot random records against their XXH64). Any refusal: one line (verbose) and the shards, never a failure.
//   Run-time failure of a file read (an error completion or a failed ReadFile, a short read, or with expfile_verify a record
//   whose XXH64 differs from the table): THAT request is re-issued from its shard by the I/O thread (its bytes were not
//   handed to anyone: a request reaches the engine thread only after its success), the file is dropped for every later
//   request (one warning line; Stats::xf_fallbacks), the run goes on. While the manager holds the file (FILE_SHARE_READ only)
//   it cannot be deleted, renamed, truncated or written by anyone else (t_tier S1-10).
//   What is NOT guaranteed without expfile_verify: a record whose bytes were damaged on the disk after the build, in a
//   place spot_check did not read, is used as it is (t_tier S1-9n). expfile_verify costs 0.14 ms of I/O-thread time per
//   record (measured: docs/DESIGN.md section 2, the derived expert file); `xf_expfile verify --checksums` checks the whole file in 8 s.
// COMPACT ARENA. With TierOptions::expfile2_path (nc --expfile2, default auto) the RAM arena holds COMPACT records
// (src/cpu/compact.h; the version-2 file data\experts2.ncx, docs/EXPFILE.md section 12) instead of raw ones: the same
// experts with their dead hidden units removed and their scale bytes stored with per-unit palettes, an exact
// transformation (every row of every input bit-identical, docs/EXPFILE.md 12.2). One slot size: the largest compact
// record of the managed ordinals rounded up to a sector (Nano trunk: 3,203,072 bytes against 3,342,336), so the arena
// stays a fixed-stride array with the global-coldest eviction, and a 17 GiB arena holds 5,698 records instead of 5,461
// (+4.3 %). Several size classes were measured on paper first (docs/DESIGN.md, compact records): 4 classes would hold
// 5,799 (about +0.3 GiB of raw capacity more, 0.1 ms per token by the measured price curve) at the cost of separate pools
// whose evictions are no longer the global coldest. The CPU kernel evaluates a compact record directly
// (cx::alt_kernel() on the raw kernel's pool, CpuExperts::evaluate_each_alt).
// TierOptions::ram_classes > 1 builds the slots in that many sizes (see there); everything below holds for them too.
//   Reads: a miss, a speculative read and the start-up fill of the arena read the record straight into its slot (one
//   unbuffered read of the record's length rounded up to a sector, split as SPLIT READS says), and the I/O thread runs
//   cx::validate on it (3 us: a compact record holds offsets, so a damaged one could make the kernel read outside its slot)
//   and checks its header against the table entry; with expfile2_verify also its XXH64. Reads for the VRAM (start-up fill
//   of the slab) take the version-1 file when it is in use (canonical bytes exactly as before), else the
//   compact file (cx::expand, then from_record).
//   Fallbacks, in order: compact file -> version-1 file -> checkpoint shards. A compact file refused at open (missing,
//   partial, foreign identity, other layout version or encoder, incomplete, truncated, damaged head or spot-checked record,
//   or the CPU cannot run the compact kernel) leaves the arena raw: the engine runs exactly as without the option. A read
//   of the compact file that fails at run time (error, short read, structural check, checksum with expfile2_verify) is
//   re-issued from the version-1 file (or the shards) by the I/O thread, the compact file is dropped for the rest of the
//   run (one warning line), and since the arena is compact the raw record is then encoded into the slot on the I/O thread
//   (cx::encode, ~0.5 ms; from the shards to_record first). Never wrong bytes: a compact record reaches the kernel only
//   from the success path.
//   Conversions in compact mode (I/O threads; rebalance(): engine thread): promotion RAM -> VRAM = cx::expand + from_record;
//   victim kept in RAM / shrink_vram / rebalance = to_record + cx::encode; the ingestion pass's RAM source (ram_canonical)
//   = cx::expand + from_record on the pass's reader threads. A record expanded from a compact one is NOT the checkpoint's
//   bytes in its dead units (W1 row of zero codes with scale byte 127, W2 column of +0 codes): every canonical evaluation
//   gives the same bits (docs/EXPFILE.md 12.2), and so do the batched ingestion products (src/gpu/pexp.h): a dead unit's
//   activation is finite for every input and its W2 codes are zeros, so its term in a row's fma chain is a signed zero,
//   which can only change the sign of a row element that is zero; Z = +0 + sum w * y absorbs that (Z is never -0).
//   finish() (the weighted path, rank-order sum off) evaluates compact records as unweighted rows and adds w * y in the
//   order of the step: not the raw kernel's summation order (that path is not reproducible run to run anyway).
// SPLIT READS (TierOptions::miss_split): a miss that is the only one of its step while nothing else is in flight is read
// FROM THE EXPERT FILE as miss_split concurrent pieces of whole sectors; every read is issued as pieces internally (Piece
// in tier.cpp; the I/O thread that receives the last piece processes the request). A read from the SHARDS is
// never split unless TierOptions::miss_split_shards (tests, measurements): on the shards a lone miss in 12 pieces takes
// 2.2 ms instead of 0.84 ms, so splitting them made a run WITHOUT the file (--expfile off, no file found, a refused file,
// a file dropped after a failed read) 20 % slower: 44.8 against 55.8 tokens/s at 17 GB (docs/DESIGN.md section 2,
// the derived expert file).
// One handle per shard opened with FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, bound to one completion port
// served by TierOptions::io_threads threads. A read covers the sector-aligned superset
// [floor(off, 4096), ceil(off + bytes, 4096)) of the record and lands in a page-aligned staging buffer; the I/O
// thread that receives the completion converts staging -> RAM slot (to_record) and hands the request back to the
// engine thread. The OS file cache never holds a copy of an expert. The arena is committed at construction and, if
// lock_memory is set, pinned (SetProcessWorkingSetSize + VirtualLock; on failure the pinned prefix becomes a smaller
// arena, see "NOT measured" below). A read whose sector superset reaches past the end of its shard is cut short by the file system; it
// is accepted when it still covers the whole record (4 experts of the Nano checkpoint end like that).
// Host memory besides the arena (never more than ram_bytes): the staging buffers, max(load_inflight, top_k +
// prefetch_inflight) + top_k * (max_rows - 1), times (record rounded up to 4 KB + 4 KB) = 54 MB with the defaults, pinned with the arena; two scratch records (6.7 MB)
// after the first rebalance swap; a few bytes of tables per expert; during load_initial only, with the VRAM fill read
// from the expert file, one conversion buffer per request (54 MB, pageable, freed at the end of load_initial).
//
// ---------------------------------------------------------------------------------------------------- measured
// (tests/t_tier.exe on the real checkpoint, Sandisk SN5100S; ranges over six runs with the machine at 2-7 % CPU load.
// GB = 2^30 bytes.)
//   one cold 3.34 MB read, nothing else in flight      0.80-0.82 ms median, p90 0.84-0.87 (3.8-3.9 GB/s)
//   1 / 2 / 4 / 8 / 16 reads in flight                 3.7-3.8 / 4.4-4.5 / 4.2-4.4 / 3.8-4.2 / 4.0-4.5 GB/s in total: the SSD is
//                                                      saturated by two reads; concurrent misses queue behind each other
//   all 14,848 experts once (t_tier --scan-all)        46.3 GB at 4.2-4.4 GB/s sustained, 16 in flight (10.5-11.2 s)
//   to_record (vectorised) on an I/O thread            0.17-0.19 ms streaming / 0.25-0.33 ms cached (ek::convert_expert: 3.0 ms)
//   step with ONE miss, begin + finish                 1.04-1.07 ms = 0.81-0.83 read (incl. 0.06 issue in begin) + 0.17-0.19
//                                                      convert + 0.06-0.07 evaluate          (cached stores: 1.07-1.15 ms)
//   step with 10 misses                                7.7-7.9 ms  (33 MB at the SSD's throughput; conversions overlap the
//                                                      reads; begin() itself 0.39-0.46 ms = 10 ReadFile calls)
//   step with 10 RAM residents, DRAM-cold              0.44-0.50 ms median, p90 0.50-0.69 (the kernel's own cost); begin() 0.2-0.3 us
//   step with 10 RAM residents, L3-resident            0.10-0.12 ms
//   rebalance swap / call with nothing to move         1.07-1.5 ms / 1 us (900 slots)
//   load_initial                                       4.1-4.7 GB/s -> 5.1-5.9 s for 24 GB (measured on 2.8 GB);
//                                                      arena commit + pin 3.2-4.6 GB/s -> 5.2-7.5 s for 24 GB (measured on 2.2 GB)
// Conversion is 4-5x shorter than the read and runs on the I/O thread while the next reads are still in flight, so a
// miss is converted first and evaluated by the fast kernel (0.17-0.19 + 0.06 ms); the direct canonical path
// (CpuExperts::evaluate_canonical, 1.25-1.4 ms per expert on one thread) is 5x slower and the record would still have
// to be converted for the next use. One read request per expert.
// Prefetch (`nc run --lookahead P` on four real 500-token conversations, 2249 experts in VRAM + 3624 in RAM, the rest
// on the SSD; tokens/s = mean of the four conversations, two series each where two values are given):
//   no prefetch                                        31.7 / 31.8 tokens/s; 17-27 misses per token, 1.24-1.42 ms each
//   P = 6, one speculative read in flight (default)    32.9 / 32.7        (P = 4: 32.7, P = 10: 32.7, P = 16: 32.0, P = 24: 31.8)
//   P = 6, prefetch_yield                              32.3 / 32.6        (without prefetch_arm 32.1; prefetch_inflight 2: 32.1)
//   P = 6 + the second MoE block ahead with P = 3      33.0               (within the noise of 32.9 / 32.7)
//   per token at P = 6 (first conversation)            27.2 misses -> 20.7 misses + 6.3 prefetch reads in flight at begin()
//                                                      (0.42 ms left to wait) + 0.2 ready; 3.1 reads wasted, 3.5 predictions
//                                                      still queued when routed; waiting for reads 17.8 -> 15.5 ms
//   cost of a speculative read                         real misses beside it take 1.49 instead of 1.41 ms, and every
//                                                      speculative read adds ~0.08 ms to the CPU evaluation of that token
//                                                      (conversion and I/O completion land on the cores of the expert pool)
//   used / read by predicted rank 0, 1, 2, 3, 4, 5, 9  92 / 84 / 70 / 64 / 53 / 46 / 20 % (first conversation)
//   CancelIoEx on a read in flight                     no effect: the read completes normally and a read issued beside it is
//                                                      as slow as without the cancellation (1.04 vs 1.05 ms at +0.4 ms)
// The numbers of this section come from synthetic routing on small tiers (t_tier). Real routing traces were measured
// later: a cache simulation on 19 recorded conversations (not published), the series of docs/DESIGN.md section 2
// (17 GB arenas = ~5,400 pinned RAM records, 2,528 VRAM slots). Pinning: if VirtualLock refuses part
// of the arena, the pinned prefix is kept as a smaller arena (warning; Stats::arena_reduced) or the manager stops with a
// precise message when fewer than top_k records could be pinned; the earlier pageable fallback (touch every page) is
// only used with TierOptions::lock_fallback_shrink = false. The same holds when the system refuses the
// working-set QUOTA, which is what fails first on a machine short of memory: the request is stepped down until it is
// granted, and when nothing can be locked the manager stops (it no longer falls back to the pageable arena).
//
// Threading: the constructor, load_initial / begin / finish / prefetch / rebalance / save_usage / stats are called from
// ONE engine thread (the thread that owns the CUDA context when a slab is used). The I/O threads are internal (they
// convert, and issue the ReadFile of speculative reads; every tier table belongs to the engine thread). The object
// may be destroyed while a step is pending or speculative reads are outstanding: the destructor drains the reads that
// are still in flight.
// GPU ordering: rebalance() and load_initial() write slab slots with the synchronous gpu::upload / gpu::download, which
// the driver orders behind every kernel queued before (default stream). Kernels that the engine queued with slots from
// an earlier begin() therefore still read the old experts (tests/t_tier X7). promote_async() relies on the same rule
// through stream order: its copies are queued on the CURRENT stream of the engine thread, which must be the stream
// the engine queues its kernels on (one stream; measured: a second stream brings nothing under WDDM).
// Tested with queued kernels in tests/t_tier X10.
#pragma once
#include <memory>
#include <string>
#include <vector>

#include "../cpu/cpuexp.h"
#include "../gpu/expert.h"
#include "../load/dense.h"

namespace nc {

struct TierOptions {
    size_t ram_bytes = 0;            // RAM arena; rounded down to whole records. Must hold at least cfg.top_k * max_rows records.
    int vram_slots = 0;              // slots [0, vram_slots) of the slab are managed (0 or a null slab: no VRAM tier)
    std::string usage_path;          // persistent usage counts; "" = none
    int n_moe = 0;                   // MoE ordinals managed: 0 = cfg.n_moe (trunk only); cfg.n_moe + 1 adds the MTP block
    int max_rows = 1;                // most rows (tokens) of one step (begin_rows; begin_pair: 2); each one above 1 adds top_k read requests
                                     // with their staging buffers (Nano: 17 to 34 MB)
    bool lock_memory = true;         // pin the arena and the staging buffers in physical memory
    bool interleave = false;         // load_initial: ties (no usage file) interleaved across the ordinals instead of
                                     // ascending id (see "Initial placement": measured slower on this model)
    bool place_by_conv = false;      // load_initial ranks experts by the number of CONVERSATIONS that routed them
                                     // (usage file v2), then by raw uses; false: by raw uses (the earlier rule)
    int conv_min = 8;                // ... only when the usage file holds at least this many conversations (a file
                                     // converted from version 1 has its uses but only the few conversations seen since)

    // ---- tuning (defaults are the measured choices; tests/t_tier.exe prints the RESULT lines they come from)
    int io_threads = 4;              // completion + conversion threads
    int load_inflight = 16;          // reads kept in flight by load_initial() (the SSD saturates at 2 in flight)
    double half_life_tokens = 2000;  // half-life of the decayed usage counter, in tokens
    f32 promote_ratio = 1.5f;        // rebalance hysteresis: heat(RAM) > ratio * heat(VRAM) + margin
    f32 promote_margin = 3.0f;
    // promote_async: rank promotions by heat x benefit of the block (gate_wait). Without reports of gate_wait: by heat alone, as
    // with false. Placement only.
    bool promote_benefit = true;
    // which RAM resident leaves for a new one. false: the one with the lowest heat (usage file and this conversation, decayed).
    // true: the one this conversation used least (the same decayed counter without the usage file); among experts it has not
    // used, the last in the order of the initial placement. Promotions always follow the heat. Placement only.
    bool evict_by_use = false;
    // LIBRARY OF ROUTINGS (topics.h; `nc topics` writes the file). The part of that counter which is not the conversation's own
    // uses (0 .. 0.5 at its start, by placement rank) is computed again after 20, 40, 60, 100, 200 and 350 tokens, and after an
    // ingested prompt, from the recorded texts whose use of the experts resembles the conversation's; read_back() then takes any
    // expert, not only the victims of promotions. Without usage history the library also gives the initial placement. From a
    // prompt of topics::LONG_PROMPT tokens on the conversation goes on as without a library.
    // "" = none; a missing, damaged or foreign file: one warning, and as without. Needs evict_by_use. Placement only.
    std::string topics_path;
    bool renew_prior = false;        // without a library: that part goes back to the placement rank at each new conversation
                                     // (instead of fading for good), and read_back() takes any expert
    bool demote_keep = false;        // promote_async: the displaced VRAM expert is downloaded (async) into the promoted
                                     // expert's old RAM slot (true) or simply dropped to the SSD (false). Measured (
                                     // 4 conversations, 6 and 14 GB arenas): keeping it does not reduce the misses
                                     // (26.35 vs 26.12 per token at 6 GB, 8.98 vs 9.24 at 14 GB, 4 moves per token) and costs a
                                     // 3.3 MB download + a conversion per move: dropping it is 1-3 % faster
    int promote_jobs = 12;           // promote_async: at most this many promotions outstanding (prepared, copying or
                                     // converting); each holds one page-locked buffer of one record (two once it has
                                     // kept a victim)
    bool miss_streaming = true;      // convert a miss with non-temporal stores (true) or leave the record in cache (false);
                                     // measured: 1.02 ms vs 1.06 ms for a single miss, no difference for 10 misses
    // ---- prefetch (measured with `nc run --lookahead 6` on four 500-token conversations)
    int prefetch_inflight = 1;       // speculative reads in flight at a time (>= 1); each costs one staging buffer.
                                     // Measured: 2 is slower than 1 (more wasted reads in the way of real misses)
    int prefetch_queue = 8;          // predictions waiting for a speculative read (>= 1)
    bool prefetch_yield = false;     // true: start speculative reads only while no read of a real miss is outstanding.
                                     // Measured: slightly SLOWER than starting them at once (the read then begins ~1 ms
                                     // later and the SSD delivers ~10 % more with two reads in flight than with one)
    bool prefetch_offload = true;    // hand the ReadFile call of a speculative read to an I/O thread (false: measurement only)
    bool prefetch_arm = true;        // with prefetch_yield: prepare one speculative read while real reads are in flight; the
                                     // I/O thread that completes the last real read starts it (measured: better than without)
    bool prefetch_low_prio = false;  // speculative reads of the expert files go through second handles with the low I/O
                                     // priority hint (demand reads keep the normal handles); placement only (nc --pf-prio)
    // demand reads (the misses of a step) from the compact file go through a Windows I/O ring: one submission call per
    // step, completions taken by the engine thread without an I/O thread in between. Needs Windows 11; anything missing
    // falls back to the completion port. Same bytes, same checks (nc --miss-io ring|port). The arena is not registered
    // with the ring: with registered buffers the submission call blocked for milliseconds (measured)
    bool miss_ring = false;
    // the RAM residents among the predicted experts (prefetch) are read ahead into the processor caches by the idle helpers
    // of the CPU pool (cpu/warmlist.h): while this step waits for the SSD, and until the next call. Time only.
    bool warm = false;
    // compact arena: slots of up to this many sizes instead of one (nc --ram-classes). A record goes into any slot that is
    // large enough: a miss evicts the coldest resident among those slots. The sizes and their shares follow the experts that the
    // usage file expects in the RAM; without a file, or with a very short history, there is one size. 1 .. 16; 1 = one size, the
    // global coldest
    int ram_classes = 1;
    // promotions into the VRAM are copied on a stream of their own, so that the first kernels of the next token do not
    // wait behind them; the promoted expert stays a RAM resident until the host has seen its copy complete
    // (nc --promote-stream). Not with demote_keep.
    bool promote_stream = false;
    bool verbose = true;             // progress line of load_initial() and warnings on stderr
    bool debug_no_ws_grow = false;   // tests only: do not raise the working-set quota, so that VirtualLock really
                                     // fails and the "cannot pin" fallback is exercised
    // when the arena cannot be pinned whole: true (default) = keep the pinned prefix as a SMALLER arena
    // (a warning says by how much; dies with a precise message if it holds fewer than top_k records); false = the earlier
    // fallback: a pageable arena whose pages are touched once (measured to risk freezing a machine short of memory)
    // The same rule covers the failure that comes FIRST on a machine short of memory, a refused working-set
    // quota (SetProcessWorkingSetSize): the request is stepped down (arena part * 7/8 per attempt, never below top_k
    // records) until it is granted, and when not even the staging buffers can be locked the manager stops with a message
    // (it no longer falls through to the pageable fallback there). t_tier D3 / D4.
    bool lock_fallback_shrink = true;
    size_t debug_commit_limit = 0;   // tests only: Windows "refuses" an arena of more than this many bytes (0 = off)
    size_t debug_lock_limit = 0;     // tests only: VirtualLock "fails" beyond this many arena bytes (0 = off)
    size_t debug_ws_limit = 0;       // tests only: the working-set quota is "refused" for more than this many arena bytes (0 = off)

    // ---- the derived expert-record file (docs/EXPFILE.md; see "expert file" above)
    std::string expfile_path;        // "" = read every expert from the checkpoint shards
    int expfile_spot = 6;            // records checked against their stored checksum at open (+ the first and the last)
    u64 expfile_spot_seed = 0;       // 0 = a different pseudo-random choice at every start (tests fix it)
    bool expfile_verify = false;     // XXH64 of EVERY record read from the file against the table, on the I/O thread,
                                     // before the record is used; a mismatch: the expert is read again from the shards
                                     // and the file is not used any more (diagnostics; measured cost: "expert file" above)
    bool expfile_vram = true;        // the initial fill of the VRAM slab also reads the file (record -> canonical by
                                     // CpuExperts::from_record on the I/O threads); false: the slab is filled from the shards
    int miss_split = 1;              // a miss that is ALONE (the only miss of its step and no other read in
                                     // flight) is read FROM THE EXPERT FILE as this many concurrent pieces of whole sectors
                                     // (1..16; 1 = one read). Shard reads are not split ("SPLIT READS" above)
    bool miss_split_all = false;     // split the misses that are not alone too, when they are read from the compact file
    bool miss_split_shards = false;  // tests / measurements only: split a lone miss read from the shards too (measured
                                     // SLOWER: 2.2 ms instead of 0.84 ms per lone miss with 12 pieces)
    // tests only: the n-th read from the file (1-based, counted over all requests) fails: mode 1 = it is issued past the
    // end of the file (a real error completion), 2 = it straddles the end (a real short read), 3 = its bytes are
    // corrupted after the read (one byte flipped: what expfile_verify must catch)
    u64 debug_xf_fail_at = 0;
    int debug_xf_fail_mode = 1;
    // tests / fault injection only: finish_y() of a step with at least one miss waits this many milliseconds more before
    // it waits for the reads (a demand read that takes that much longer). 0 = off.
    int debug_miss_delay_ms = 0;

    // ---- compact records in the RAM arena (the version-2 file; see "COMPACT ARENA" above)
    std::string expfile2_path;       // "" = raw records in the arena (the earlier engine, exactly)
    int expfile2_spot = 6;           // records checked against their checksum and structure at open (+ the first and the last)
    bool expfile2_verify = false;    // XXH64 of every compact record read (cx::validate runs on every one anyway)
    // tests only: the n-th read from the compact file (1-based) fails: 1 = past the end (an error), 2 = straddling the end
    // (a short read), 3 = 64 bytes corrupted after the read (caught by expfile2_verify only), 4 = its header corrupted
    // (caught by the structural check)
    u64 debug_xf2_fail_at = 0;
    int debug_xf2_fail_mode = 1;
};

class Tiers {
  public:
    enum Tier : u8 { SSD = 0, RAM = 1, VRAM = 2 };

    // slab may be null (no VRAM tier). The slab's record size must equal expert_bytes(cfg) and it must have at least
    // opt.vram_slots slots. Nothing is read from the checkpoint until load_initial() / begin(), except three experts
    // (unbuffered, ~3 ms) for the identity of the usage file when opt.usage_path is set.
    Tiers(const Checkpoint& ck, gpu::ExpertSlab* slab, CpuExperts& cpu, const TierOptions& opt);
    ~Tiers();
    Tiers(const Tiers&) = delete;
    Tiers& operator=(const Tiers&) = delete;

    // Fills the VRAM slots and the RAM arena (see "Initial placement"). Reads run load_inflight at a time in file
    // order; conversion happens on the I/O threads, slab uploads on the calling thread. Prints a progress line on
    // stderr when verbose. Call at most once, before the first begin() (dies otherwise).
    void load_initial();

    void begin(int moe_ord, const int* ids, const f32* weights, int k, std::vector<int>& gpu_slots, std::vector<f32>& gpu_weights);
    void finish(const f32* r, f32* z_cpu);
    bool has_cpu_work() const;       // the step opened by the last begin() has RAM hits or misses: finish() is required
    u32 miss_ranks() const;          // bit i: position i of the open ranked step waits for one of those reads
    int pending_misses() const;      // reads from the SSD the open step waits for (its demand misses; 0 when no step is open)
    // the rank-order variant (src/model/provider.h "RANK-ORDER interface"): same classification, misses,
    // statistics and prefetch handling as begin(); gpu_ranks[i] = position in ids of the VRAM pair gpu_slots[i].
    // finish_y(r, y) writes, for every non-VRAM position i, row i of y (latent floats) = the UNWEIGHTED canonical output
    // of that expert (CpuExperts::evaluate_each): RAM residents first, then the misses as their reads complete; each row
    // is computed on its own, so the completion order of the reads no longer changes any bit (it did with finish()).
    // A duplicated miss is read once and its row copied. finish() after begin_ranked() (or finish_y() after begin()) dies.
    void begin_ranked(int moe_ord, const int* ids, int k, std::vector<int>& gpu_slots, std::vector<int>& gpu_ranks);
    void finish_y(const f32* r, f32* y);
    // Optional, between begin_ranked() and finish_y() with the SAME r and y: starts the evaluation of the RAM residents of
    // the pending step on the CPU pool's helpers and returns at once (CpuExperts::evaluate_each_start); finish_y() then
    // joins it before it waits for the misses. The calling thread may meanwhile do other work that does not touch this
    // manager (the engine queues GPU kernels). Same rows, bit for bit. Does nothing when the step has no RAM resident.
    void start_y(const f32* r, f32* y);

    // Several rows in one step (src/model/provider.h "SEVERAL ROWS"): begin_ranked() over the B * k ids of all rows, so the
    // reads of all rows are queued together; start_rows() starts the RAM residents of the first row that has some;
    // finish_rows() evaluates every position with the input of its own row.
    int max_rows() const;
    void begin_rows(int moe_ord, const int* ids, int k, int B, std::vector<int>& gpu_slots, std::vector<int>& gpu_ranks);
    void start_rows(const f32* const* r, int B, f32* y);
    void finish_rows(const f32* const* r, int B, f32* y);
    // ---- two consecutive tokens in one step (TierOptions::max_rows >= 2), of which the second may be taken back.
    // begin_pair(ids[2 * k]): row 0 = ids[0..k), row 1 = ids[k..2k). As begin_ranked with the positions 0 .. 2k-1: an expert
    // both rows name is read once (row 0's reads are issued first) and evaluated in one group; in the VRAM it comes back
    // once per row. start_pair / finish_pair: start_y / finish_y for the inputs r0 and r1, y[2k][latent].
    // pair_done(keep), once after the steps of the token pair: row 1 becomes a token like any other (keep), or its uses
    // disappear from the totals, the conversation counts and both decayed counters, bit for bit. Until then only begin_pair
    // may open a step. Experts that row 1 loaded stay where they are.
    void begin_pair(int moe_ord, const int* ids, int k, std::vector<int>& gpu_slots, std::vector<int>& gpu_ranks);
    void start_pair(const f32* r0, const f32* r1, f32* y);
    void finish_pair(const f32* r0, const f32* r1, f32* y);
    void pair_done(bool keep);

    // Hint: ordinal moe_ord will probably route ids[0..n) soon (most likely first; duplicates and residents are
    // ignored). Never blocks; legal at any time after load_initial(), also between begin() and finish(). See "prefetch".
    void prefetch(int moe_ord, const int* ids, int n);
    // Hint: score[e] of every expert e of ordinal moe_ord, higher = more likely to be routed soon. The k best RAM residents (at most
    // kMaxWarmHint) join the list that TierOptions::warm has the idle CPU helpers read ahead; no SSD read. warm_stop() ends the reading.
    static constexpr int kMaxWarmHint = 24;
    void warm_hint(int moe_ord, const f32* score, int k);
    void warm_stop();
    // A better prediction than what warm_hint() and prefetch() named has come: the k best RAM residents with a score above `least` are the
    // new list, and the helpers start on it at once. For moments when they have nothing else to do: a wait for the SSD (set_waiting),
    // or after finish_y() / finish_pair().
    void warm_renew(int moe_ord, const f32* score, int k, f32 least);
    // f is called again and again while finish_y() / finish_pair() waits for a read, until it returns true. nullptr: nobody
    void set_waiting(bool (*f)(void*), void* arg);
    // on: an expert promoted on the promotion stream is evaluated on the CPU until swap_promoted(), which moves every one whose copy is
    // complete into the VRAM (between two steps) and turns its second matrix and those of the slots filled since the last call, while
    // the GPU has nothing else to do. off (default):
    // begin() moves them, in the middle of a step, and their matrix is turned at the first use.
    void hold_promoted(bool on);
    void swap_promoted();
    // Tests / diagnostics: blocks until no prediction is queued and no speculative read is in flight (starts the
    // queued ones). Not allowed between begin() and finish().
    void prefetch_wait();
    int  prefetch_outstanding() const;   // predictions queued + speculative reads not yet seen complete by the engine thread
    // TierOptions of the same names, switched between tokens with nothing outstanding (nc abbench)
    void set_prefetch_low_prio(bool on);
    void set_miss_ring(bool on);
    void set_warm(bool on);
    void set_prefetch_limits(int inflight, int queue);        // TierOptions::prefetch_inflight (at most its value at construction) / prefetch_queue
    void set_promote_stream(bool on);
    void set_evict_by_use(bool on);

    // At most max_moves promotions (see "rebalance"). Returns the number of moves made. Not allowed while
    // has_cpu_work(). Synchronises with the GPU (download + upload of 3.3 MB per swap): call it between tokens.
    int rebalance(int max_moves);

    // Asynchronous promotions (see "promote_async" above). Call between tokens (dies while has_cpu_work()), on the
    // engine thread, once per token: completes what earlier calls started, issues the VRAM writes of every promotion
    // prepared by an earlier call whose preparation is complete, and starts preparing up to `prepare` new ones.
    // Returns the number of promotions whose VRAM writes this call queued. prepare = 0: no new preparation.
    int promote_async(int prepare);
    // What the card waited at the gate of MoE ordinal `block` in the step begin() opened last, in microseconds (0: the CPU was
    // first), and how many of its experts were not in the VRAM. Between that step's finish and the next begin(). An expert more in the
    // VRAM shortens a step only in a block whose CPU experts are late, by its own share at most: the manager keeps a moving average of
    // that per block, and promote_async() multiplies the heat of the block's experts by it (0.4 .. 2.5 of the mean block's), those that
    // want in and those that may have to leave. Steps with a read from the SSD say nothing about the CPU and are left out; an ordinal
    // that never reports (the last one has no gate) counts as the mean. Never changes a result.
    void gate_wait(int block, int ram_experts, float us);
    f32  block_benefit(int block) const;      // that factor (1: no reports, or TierOptions::promote_benefit off)
    // Between tokens, once the last MoE block is done: reads up to `max_reads` experts that promotions threw out of the VRAM back
    // from the SSD into the RAM, the most used first (the measure of the RAM eviction): into a free slot, or over the least used
    // resident when that one was used less. At most max_reads are in flight at a time, never more reads than leave the
    // requests of a step free. An expert routed before its read is complete is waited for like any read in flight.
    // Placement only. Returns the reads started.
    int read_back(int max_reads);
    // Waits for every outstanding asynchronous promotion: issued ones complete (V reaches RAM), prepared ones that were
    // not issued are cancelled. Afterwards nothing is outstanding. Called by rebalance() and the destructor.
    void promote_drain();
    int  promote_outstanding() const;    // promotions prepared, copying or converting

    // ---- VRAM hand-over (the slab gives memory back, e.g. to growing attention caches)
    // Vacates the managed VRAM slots [keep, n_vram_slots()) and makes keep the new number of managed slots. Each
    // expert in those slots leaves the VRAM tier, hottest first: it moves into the RAM tier when the RAM policy wants
    // it there, i.e. when a RAM slot is free or its heat exceeds the heat of the coldest EVICTABLE resident (which is
    // then evicted to the SSD, exactly as for a miss; slots of the pending step, slots being loaded and protected
    // prefetches are never taken); otherwise it simply becomes an SSD expert (its heat and total are kept, so it
    // competes like any SSD expert later). Moving costs one gpu::download of the canonical record (synchronous: it
    // waits for the kernels queued so far) + CpuExperts::to_record. Afterwards the slots >= keep are not referenced by
    // any table, so the caller may release them (gpu::slab_shrink). Totals, heat, the usage file and rebalance()
    // continue with the smaller VRAM tier.
    // Legal at any time after load_initial(), also between begin() and finish() (the pending step's RAM slots are
    // pinned, and the GPU pairs it returned were read by kernels that the download waits for) — but NOT between a
    // begin() and the queueing of the gpu::experts_run for the GPU pairs it returned (those slots may be released).
    // Returns the number of experts that were in the vacated slots.
    // drop: every one of them simply becomes an SSD expert: no download, no conversion, and no RAM resident is evicted for
    // it, so the number of experts left on the SSD is the same (for the ingestion pass, which reads every expert once and
    // is followed by a refill). Ignored when every managed expert can be resident (VRAM slots + RAM records >= experts).
    int shrink_vram(int keep, bool drop = false);
    // ---- keeping the dropped experts (the ingestion pass reads nearly all of them from the SSD anyway). From retain_open(),
    // which forgets the dropped experts of earlier passes, to retain_commit(), nothing else may move (quiescent()):
    //   retain_wanted(g): shrink_vram(drop) dropped g since retain_open(). Any thread.
    //   retain_free(moe_ord): the RAM residents of this ordinal are not read any more before retain_commit(): their slots
    //     may take dropped experts. Engine thread.
    //   retain(g, canonical): writes the record of g into a free RAM slot, or over the coldest resident released by
    //     retain_free that is colder than g; false (nothing done) without such a slot. Several threads at a time; the tables
    //     do not change, so ram_resident / tier_of answer as before.
    //   retain_commit(): the tables: the experts written become RAM residents, those overwritten SSD experts. Engine
    //     thread, every retain() returned. Returns the number of experts kept.
    // Placement only. With TierOptions::expfile2_verify every record written is checked against its checksum in the compact
    // file (a difference stops the program).
    void retain_open();
    bool retain_wanted(int g) const;
    void retain_free(int moe_ord);
    bool retain(int g, const u8* canonical);
    int  retain_commit();

    // Writes the totals (and the conversation counts: file version 2) to usage_path: temporary file, flushed,
    // then an atomic rename (MoveFileEx REPLACE_EXISTING | WRITE_THROUGH), so a crash leaves the old or the new file, never
    // a torn one. No-op without a usage_path. A version-1 file (totals only) still loads (conversation counts 0).
    // fatal = true (the clean exit): a failure stops the process. fatal = false (the periodic save of
    // TierProvider::end_token): a failure — the file or its .tmp is held by another process, the disk is full — is
    // reported once on stderr and the generation goes on; returns false. The statistics are only a placement hint.
    bool save_usage(bool fatal = true);

    // ---- the VRAM tier grows back, and routing that did not go through begin()
    // grow_vram(n): the slab has grown (gpu::slab_grow) to at least n slots; slots [n_vram_slots(), n) become managed and
    // free. Returns the slots added. Call between steps.
    int grow_vram(int n);
    // refill_vram(max): starts filling up to `max` free VRAM slots with the hottest experts not in VRAM (heat > 0): RAM
    // residents are prepared like promotions (from_record on an I/O thread), SSD experts are read (unbuffered, one request
    // each, never more than leave top_k * max_rows + prefetch_inflight requests for the misses of a step) into a page-locked buffer;
    // promote_async() uploads the finished ones into free slots, asynchronously on the engine's stream. An SSD expert
    // routed while its fill is in flight is an ordinary miss (the fill is dropped). Returns the jobs started. Between
    // tokens only (dies between begin() and finish()). Uses the promotion jobs (TierOptions::promote_jobs).
    int refill_vram(int max_prepare);
    // The same for all free slots at once, called in a loop with promote_async(0) and nothing else in between: refill_plan()
    // chooses the hottest experts, at most max_ssd of them from the SSD (< 0: no limit; the next hottest RAM residents take
    // the other slots); refill_step() starts as many of them as the read requests and the promotion jobs allow, SSD and RAM
    // side by side, and returns their number.
    struct RefillPlan { std::vector<int> ssd, ram; size_t ssd_next = 0, ram_next = 0; };
    RefillPlan refill_plan(int max_ssd) const;
    int refill_step(RefillPlan& p);
    void refill_done();                                         // after the last one
    // add_counts(counts[n_managed()], tokens, conversation): routing that happened outside begin() (e.g. a batched
    // ingestion of a prompt of `tokens` tokens): the decay clock advances by `tokens` tokens, then every expert's heat and
    // total grow by its count (uses). With `conversation` the counts belong to the CURRENT conversation, exactly like
    // routing seen by begin(): an expert with a nonzero count counts one conversation unless this conversation routed it
    // already, and the conversation stays open until conversation_end() (so a prompt fed here and continued through
    // begin() counts once; `nc usage` closes each recorded file with conversation_end()). conversation = false: uses and heat only.
    // Never touches the tiers (refill_vram / promote_async act on the new heat). Between steps.
    void add_counts(const u32* counts, int tokens, bool conversation);
    // set_heat(heat[n_managed()]): replaces every expert's decayed counter by the given value, in "uses" as heat_of()
    // returns it (finite, >= 0); totals, conversation counts and the tiers are untouched. Between steps (dies inside a
    // pending step).
    // use: the same for the counter of TierOptions::evict_by_use (use_of); null: it takes the values of heat.
    void set_heat(const f32* heat, const f32* use = nullptr);
    // The current conversation is over (Engine::reset -> ExpertProvider::sequence_reset): the next routing starts a new
    // one for the conversation counts.
    void conversation_end();
    // The current conversation does not count as one: its conversation counts are taken back (uses and heat
    // stay) and it is closed. For routing that is no conversation of the user's: the one-token warm-up of `nc run` /
    // `nc bench` (it made every start of the program count one more conversation of 280 experts, so --place-by conv
    // switched on after half the conversations conv_min asks for).
    void conversation_abort();
    // ---- library of routings (TierOptions::topics_path)
    // Once per token, between tokens (does nothing inside a two-row token): puts a finished prior in place, and starts the next
    // one when it is due. ingested: after the add_counts() of an ingested prompt, at once.
    void topic_step(bool ingested = false);
    std::string open_topics(const std::string& path);      // "": none; returns one line of status. Between tokens
    bool topics_active() const;
    bool long_prompt() const;            // topics::Prior::long_prompt, also without a library
    void set_renew_prior(bool on);
    u64  identity();                     // of the checkpoint, as in the usage file (reads three experts the first time)
    // ---- layer-major ingestion (Engine::ingest; src/tier/tprov.h "ingestion"). Between steps, after
    // promote_drain() and prefetch_wait() (then quiescent() is true and nothing moves until the next begin(),
    // promote_async(), refill_vram(), rebalance() or shrink_vram()):
    //   ram_resident(g): g is a complete RAM resident; ram_canonical(g, dst): its canonical (checkpoint) bytes, converted
    //   from its RAM record by CpuExperts::from_record (byte-exact: "expert file" above); const, thread-safe, read-only:
    //   the ingestion pass calls it on its reader's worker threads. VRAM residents: tier_of(g) == VRAM, slot_of(g) =
    //   their slab slot (read in place by the pass).
    int  experts_per_ordinal() const;
    double half_life_tokens() const;
    bool ram_resident(int g) const;
    void ram_canonical(int g, u8* dst) const;
    //   borrow_ram(bytes): lends the last slots of the arena as one contiguous range of at least `bytes` bytes (page-locked
    //   when the arena is): their experts become SSD experts. nullptr when it would take more than half of the arena.
    //   Quiescent only; one loan at a time; return_ram() before the next step. refill_ram(): reads the experts
    //   that were there back (those now in VRAM: the hottest SSD experts instead) into free slots, at most as many as the
    //   loan took (load_initial's sources); returns their number.
    u8*  borrow_ram(size_t bytes);
    void return_ram();
    int  refill_ram();
    bool quiescent() const;              // no step pending, no speculative read, no promotion / fill / demotion outstanding
    u64  conv_of(int g) const;           // conversations that routed expert g (usage file + this process)
    u64  conversations() const;          // conversations counted
    const std::string& usage_path() const;   // "" also when the file could not be opened at the start (this run then leaves it alone)
    bool usage_loaded() const;       // the constructor found a matching usage file

    // ---- state snapshot (measurement: `nc abbench` replays a conversation from the same tier state every time)
    // The state of the manager = every table that decides where an expert lives and what the manager does next: tier and
    // slot of every expert, the owner of every RAM and VRAM slot, the free lists, the usage totals and conversation
    // counts, the decayed heat and its scale, the prefetch marks and protections, the step counter and the pin epoch;
    // plus the CONTENT of the slots, which is the record of their owner. Statistics (Stats) are not part of it.
    // snapshot(): between tokens, quiescent() (after promote_drain() and prefetch_wait()); dies otherwise.
    // restore(s): the same conditions, with the VRAM tier at the snapshot's size (the slab must have grown back: dies
    // otherwise) and the expert files in the state they had (a file dropped after a failed read since the snapshot:
    // dies, the reads would not be those of the snapshot's engine). Every RAM slot and every VRAM slot whose owner
    // differs from the snapshot's is read again into place, from the same sources and through the same paths as
    // load_initial() (a slot whose owner is unchanged keeps its bytes: the same expert's record), then the tables are
    // copied back. Afterwards the manager behaves exactly as at the snapshot: a replayed sequence of steps routes,
    // misses, evicts and promotes the same experts into the same slots (tests/t_tsnap).
    struct State;
    struct RestoreInfo {
        int ram_reads = 0, vram_reads = 0;   // slots read again
        u64 bytes = 0;                       // bytes requested from the SSD
        double ms = 0;
    };
    std::shared_ptr<const State> snapshot() const;
    RestoreInfo restore(const State& s);
    // true when s and the current state are equal (tables and slot owners; the slots' bytes are not compared)
    bool state_equal(const State& s, std::string* why = nullptr) const;
    // TierOptions::promote_ratio / promote_margin / demote_keep between tokens (measurement: `nc abbench`); dies while
    // promotions are outstanding (promote_drain() first)
    void set_promotion_policy(f32 ratio, f32 margin, bool demote_keep);
    f32  promote_ratio() const;
    f32  promote_margin() const;
    bool demote_keep() const;

    struct Stats {
        u64 steps = 0;               // begin() calls
        u64 hits_vram = 0, hits_ram = 0, misses = 0;   // per routed id (a duplicate of a miss counts as hits_ram)
        // ---- prefetch (all zero when prefetch() is never called). Every routed id is counted in exactly one of
        // hits_vram, hits_ram, misses, pf_used_inflight.
        static constexpr int PF_RANKS = 16;            // rank buckets: 0..14, and 15 = rank >= 15
        u64 pf_calls = 0, pf_ids = 0;                  // prefetch() calls, ids offered
        u64 pf_resident = 0;                           // offered ids that were not on the SSD (VRAM, RAM, loading, listed twice)
        u64 pf_queued = 0;                             // SSD ids queued for a speculative read
        u64 pf_dropped = 0;                            // queued ids dropped: queue full / no slot available
        u64 pf_cancelled = 0;                          // queued ids dropped before their read started: target routed without
                                                       // them, or replaced by a newer prediction for the same ordinal
        u64 pf_late = 0;                               // routed while still queued: an ordinary miss (also in `misses`)
        u64 pf_reads = 0;                              // speculative reads completed or taken over by a step (= reads issued)
        u64 pf_rank_reads[PF_RANKS] = {}, pf_rank_used[PF_RANKS] = {};   // by predicted rank: reads, and those that were used
        u64 pf_used_ready = 0;                         // routed at the predicted step, read complete (also in hits_ram)
        u64 row1_loads = 0;                            // of the misses and these: for the second row of a step alone
        u64 pf_used_inflight = 0;                      // routed while the read was in flight: finish() waited for the rest
        u64 pf_used_later = 0;                         // stale prefetched expert used by a later step (also in hits_ram),
                                                       // or promoted to VRAM by rebalance()
        u64 pf_wasted = 0;                             // prefetched experts evicted without ever being used (wasted reads)
        u64 pf_bytes = 0;                              // bytes requested by speculative reads
        double ms_pf_io = 0;                           // sum over speculative reads: issued -> completion received
        double ms_pf_lead = 0;                         // sum over pf_used_inflight: read issued -> routed by begin()
        double ms_pf_rest = 0;                         // sum over pf_used_inflight: routed by begin() -> completion received
        double ms_prefetch = 0;                        // wall time inside prefetch()
        u64 evictions = 0;           // RAM residents dropped to SSD to make room for a miss
        u64 promotions = 0;          // rebalance moves RAM -> VRAM (synchronous and asynchronous)
        // ---- promote_async
        u64 promo_prepared = 0;      // preparations started
        u64 promo_cancelled = 0;     // prepared, then no longer worth it at issue time (or drained)
        u64 promo_late = 0;          // calls that found a preparation still running (it is issued by a later call)
        u64 promo_free = 0;          // issued into a free VRAM slot (no victim)
        u64 demote_ram = 0, demote_ssd = 0;            // victims kept in RAM (downloaded) / dropped to the SSD
        u64 promo_settled = 0;       // a demoting victim routed before its record was ready: begin() waited for it
        u64 warm_ids = 0, warm_used = 0;               // RAM residents read ahead (TierOptions::warm), and those of them the step routed
        u64 ring_reads = 0;          // misses read through the I/O ring (TierOptions::miss_ring)
        u64 back_reads = 0;          // read_back: reads completed or taken over by a step
        u64 back_inflight = 0;       // ... of those, routed while the read was in flight (also in pf_used_inflight)
        double us_gate_cpu = 0, us_gate_ssd = 0;       // gate_wait: steps without / with a read from the SSD
        double ms_promo = 0;         // engine thread inside promote_async / promote_drain
        double ms_promo_settle = 0;  // engine thread waiting in begin() for demoting victims
        u64 bytes_read = 0;          // bytes requested from the SSD by misses (sector-aligned supersets)
        double ms_io = 0;            // sum over misses: read issued -> completion received by an I/O thread
        double ms_convert = 0;       // sum over misses: to_record on the I/O thread
        double ms_eval = 0;          // engine thread inside CpuExperts::evaluate (hits and misses)
        double ms_wait = 0;          // engine thread blocked in finish() waiting for misses
        double ms_begin = 0, ms_finish = 0;            // wall time inside begin() / finish()
        double ms_rebalance = 0;
        u64 load_experts = 0, load_bytes = 0;          // load_initial(): experts placed, bytes read
        double ms_load = 0;
        // shrink_vram (VRAM hand-over); like load_*, kept by reset_stats()
        u64 vac_calls = 0, vac_slots = 0;              // calls that vacated something, slots given up
        u64 vac_to_ram = 0, vac_to_ssd = 0;            // experts of the vacated slots that moved to RAM / became SSD experts
        u64 vac_evictions = 0;                         // RAM residents evicted to the SSD to make room for them
        u64 retained = 0;                              // dropped experts written into the RAM arena while a pass read them
        double ms_vacate = 0;
        // grow_vram / refill_vram
        u64 grow_calls = 0, grow_slots = 0;
        u64 fills = 0;               // SSD experts uploaded into free VRAM slots by refill_vram (RAM ones count as promotions)
        u64 fill_reads = 0;          // their reads completed
        u64 fill_cancelled = 0;      // fills dropped (routed meanwhile, or no free slot any more)
        u64 arena_reduced = 0;       // RAM records given up because the arena could not be pinned whole
        // ---- expert file and split reads
        u64 xf_reads = 0;            // reads served by the expert file (misses, prefetches, fills; load_initial excluded)
        u64 xf_fallbacks = 0;        // file reads that failed (error, short read, checksum) and were re-read from the shards
        u64 xf_verified = 0;         // records checked by expfile_verify
        double ms_xf_verify = 0;     // ... I/O-thread time of those checks
        u64 load_xf = 0;             // load_initial(): experts read from the file
        u64 misses_alone = 0;        // misses that were the only miss of their step with nothing else in flight at issue
        double ms_io_alone = 0;      // ... their read time (issued -> completion)
        u64 split_reads = 0;         // ... of which read in miss_split pieces
        u64 miss_steps = 0;          // steps with at least one miss issued by begin()
        // ---- compact arena
        u64 xf2_reads = 0;           // reads served by the compact file (misses, prefetches, fills; load_initial excluded)
        u64 load_xf2 = 0;            // load_initial(): experts read from the compact file
        u64 xf2_fallbacks = 0;       // compact-file reads that failed and were re-read from the version-1 file / the shards
        u64 xf2_checked = 0;         // compact records checked after their read (structure; + checksum with expfile2_verify)
        double ms_xf2_check = 0;     // ... I/O-thread time of those checks
        u64 cx_encodes = 0;          // raw records encoded into compact slots (fallback reads, demotions, shrink_vram, rebalance)
        double ms_cx_encode = 0;
        u64 cx_expands = 0;          // compact records expanded (promotions, refills and fills from the compact file, ingestion)
        double ms_cx_expand = 0;
    };
    Stats stats() const;
    void reset_stats();              // keeps the load_* and vac_* fields

    // ---- introspection (tests, diagnostics)
    int  n_managed() const;          // managed MoE ordinals * cfg.n_experts
    int  n_ram_slots() const;
    int  n_vram_slots() const;
    bool memory_locked() const;      // the arena is pinned
    const u8* ram_base() const;      // the arena: n_ram_slots() records of ram_stride() bytes, one VirtualAlloc
    size_t ram_stride() const;
    Tier tier_of(int g) const;
    int  slot_of(int g) const;       // slot in its tier, -1 on SSD
    u64  total_of(int g) const;
    f32  heat_of(int g) const;       // decayed counter in "uses"
    f32  use_of(int g) const;        // the same without the usage file (TierOptions::evict_by_use)
    int  pending_cpu() const;        // CPU experts (RAM hits + misses) of the pending step; 0 when none is pending
    const ExpertLoc& loc_of(int g) const;

    // Diagnostic: reads the canonical bytes of the given experts through the unbuffered path with `inflight` reads in
    // flight, without conversion and without changing any tier. Returns the wall time in seconds; lat_ms (optional)
    // receives the latency of every read (issue -> completion), bytes (optional) the bytes requested.
    // dst (optional) receives the records back to back (gs.size() * expert_bytes).
    double read_bench(const std::vector<int>& gs, int inflight, std::vector<double>* lat_ms = nullptr, u64* bytes = nullptr, u8* dst = nullptr);
    // the same through the expert file (dies if it is not in use): records, not converted; dst receives RECORDS
    double read_bench_file(const std::vector<int>& gs, int inflight, std::vector<double>* lat_ms = nullptr, u64* bytes = nullptr, u8* dst = nullptr);

    // expert file: in use now (opened, verified, and no read has failed since); the one-line status printed at start
    bool expfile_active() const;
    std::string expfile_status() const;
    // compact arena: the arena holds compact records (decided at construction, for the life of the object); the compact
    // file is in use now (no read has failed since); its one-line status ("" when no compact file was given)
    bool compact_arena() const;
    bool expfile2_active() const;
    std::string expfile2_status() const;

  private:
    int refill_start(int g);         // one expert of a refill: 1 = started, 0 = not possible now, -1 = not a candidate any more
    void begin_impl(int moe_ord, const int* ids, const f32* weights, int k, std::vector<int>& gpu_slots, std::vector<f32>* gpu_weights,
                    std::vector<int>* gpu_ranks, int rows = 1);
    void start_y_(const f32* r, const f32* r1, f32* y);           // one row (r1 = nullptr) or the two of begin_pair
    void finish_y_(const f32* r, const f32* r1, f32* y);
    struct Impl;
    Impl* im;
};

} // namespace nc
