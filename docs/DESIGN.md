# ChonkStream engine — design contract

A from-scratch inference engine for **Mistral 5 Nano** (`NemoChonk-Nano-95B-A7B`, 95.2B parameters, 6.7B active per
token) on one Windows desktop: Ryzen 7 9800X3D (8 cores, AVX-512), 32 GB DDR5, RTX 5070 Ti 16 GB, NVMe SSD.
Original target: **35 generated tokens/s** (the measured speed is in `docs/PERFORMANCE.md`). This file is the contract between modules; the model math lives in `docs/spec/`.

## 1. Facts everything is built on

Checkpoint (verified on the real files, see `docs/ckpt_inventory.txt`, produced by `tools/inspect_st.py`):

| part | storage | size | where it runs |
|---|---|---|---|
| 14,848 routed experts (29 MoE blocks x 512, incl. MTP) | packed MXFP4, U8, 3,342,336 contiguous bytes each: `w1.weight [4096,384]`, `w1.weight_scale [4096,24]`, `w2.weight [768,2048]`, `w2.weight_scale [768,128]` in that order | 49.6 GB | tiered: VRAM / RAM / SSD |
| GDP mixers (32): `wq wk wv wo_gate wo w_beta w_decay`, conv | **BF16, no scales** ("case BF16" of spec 03 §2.1) | 3.95 GB | GPU |
| MXFP8 linears (BF16 + F32 power-of-two `qscale_weight`): attention `wq wk wv wo`, `indexer.wq_b`, dense FFN `w1 w2`, `shared_experts.w1 w2`, `mtp_linear` | stored BF16; engine keeps E4M3 byte + E8M0 scale byte | 1.2 B weights | GPU |
| `gate`, `routed_expert_down_proj`, `routed_expert_up_proj`, `indexer.wk`, `indexer.weights_proj` | BF16, no scales | 0.35 GB | GPU |
| `output.weight` [262144,3072], `tok_embeddings.weight` | BF16 | 1.61 GB each | GPU / CPU row lookup |
| all `*_logit`, `A_log`, `dt_bias`, norm gains | BF16 (convert to fp32); `router_biases` F32 | tiny | folded at load |
| vision tower | BF16 | 3.3 GB | ignored (text only) |

All MoE tensors of a block (including `ffn_norm`, `ffn_connection.*`) are stored under the **mixer** slot index; the 28
`E` slot indices hold nothing. Resolve names through the slot->block table (spec 02 §1.2) and the leaf name.

Measured on this machine (`probe/` and scratch experiments that are not part of the repository):

| quantity | value |
|---|---|
| CPU streaming read, all cores | ~56 GB/s |
| GPU mat-vec on cold weights (the dense-kernel experiment's third kernel) | ~780-800 GB/s, DRAM-bound |
| queued kernel launch | ~4 us; launch + `sync` of an empty kernel ~30 us |
| tiny GPU->CPU readback + CPU->GPU upload round trip | ~85 us |
| VRAM free | ~15.7 GB |

Per generated token: ~7.2 GB of dense weights are read on the GPU (~9 ms in total) and 280 routed experts
(28 blocks x 10) = 0.94 GB of MXFP4 weights. On the CPU ten cold experts cost ~0.6 ms (memory-bound); on the GPU ~0.05 ms.
The routed experts are therefore the critical path, and **where each expert lives decides the speed**.

## 2. Architecture

```
            +---------------------------- GPU (CUDA, async default stream) -----------------------------+
 token ---> | embed row upload -> 40 blocks: residual read/write, GDP / attention, shared expert, dense FFN,   |
            | router logits + latent down-proj, latent norm + up-proj, GPU-resident experts, unembedding       |
            +-----^--------------------------------------------------------------------------^-----------------+
                  | readback per MoE block: 512 router logits + 768 latent                   | upload: z_cpu[768]
            +-----v--------------------------------------------------------------------------+-----------------+
            | CPU: top-10 routing, AVX-512 MXFP4 expert kernel on a pinned spinning pool (RAM-resident experts) |
            |      tier manager: VRAM slab / RAM arena / SSD (unbuffered overlapped reads of the derived expert  |
            |      file data\experts.ncx straight into the arena, the expert-file step; else the safetensors shards), sampler, tok.|
            +---------------------------------------------------------------------------------------------------+
```

**No conversion step.** The engine reads the Mistral-native checkpoint directly: dense tensors are loaded, transformed
(MXFP8 grid, row concatenation, constant folding) and uploaded at start-up; experts are read from their byte ranges
in the shards (they are contiguous, section 1). (expert-file step) One OPTIONAL derived file exists: `data\experts.ncx`
(docs/EXPFILE.md), every routed expert already in the CPU kernel's record layout; when it is present, complete and
written for this checkpoint and converter, the tier manager reads experts from it (default `--expfile auto`), else from
the shards, with bit-identical results either way (section "SSD misses served by the derived expert file (19 Dec)").

**The MoE block schedule** (spec 05 §2.2; the routed branch depends only on the block-input streams):

```
 1. GPU  : [previous write fused with] reads x (mixer input) and xs (shortcut)          (already queued)
 2. GPU  : gd = [gate ; down_proj] . xs                                  -> logits[512], r[768]
 2b.GPU  : lookahead (if on): xs' = read of the same streams with the next MoE block's shortcut constants ;
           gate' . xs'                                                   -> predicted logits[512] behind logits, r
 3. HOST : download(logits, r [, predicted logits]) <- sync point A (GPU has nothing else queued)
 4. HOST : key = sigmoid(logit) + bias ; top-10 (ties -> lower index) ; w = p / sum(p) * 3.16
           split the 10 ids by tier: G (in VRAM), C (in RAM), D (on SSD -> start async reads now)
 5. HOST : upload {slot, weight} of G ; queue GPU expert kernel on G      -> z_gpu[768]
 6. GPU  : queue mixer (GDP or attention), mixer write, FFN read, shared expert   (asynchronous, returns at once)
 6b.HOST : lookahead (if on): predicted keys -> top-P ids of the next MoE block -> provider.prefetch (SSD reads start)
 7. CPU  : pool evaluates C, then D as their reads complete                -> z_cpu[768]
 8. HOST : upload(z_cpu)                            <- sync point B (joins with the GPU work of step 6)
 9. GPU  : z = z_gpu + z_cpu ; latent RMSNorm ; up-proj ; + shared ; FFN write fused with the next block's reads
```

Two synchronisation points per MoE block, 56 per token (~3 ms). Steps 6 and 7 overlap, so a block costs
`max(GPU mixer + shared expert, CPU experts) + ~0.1 ms`.

**Expert tiers.** Global expert id = `moe_ordinal * 512 + e` (ordinal 0..27 in block order, 28 = MTP block).
- VRAM slab: fixed slots of 3,342,336 bytes in canonical layout; chosen by usage frequency.
- RAM arena: fixed slots in the CPU kernel's record layout (`src/cpu/expert_kernel.h`), filled at start-up.
- SSD: everything else; a miss is read with unbuffered overlapped I/O into a RAM slot (the expert-file step: from the expert file, ONE read of
  816 sectors straight into the slot, no staging, no conversion; without the file from the shard into a staging buffer,
  then `to_record` on an I/O thread; the same file serves prefetch reads, refill reads and the start-up fill of the arena
  and of the VRAM slab, `src/tier/tier.h` "EXPERT FILE") (evicting the resident with the
  lowest decayed usage, "heat") and evaluated.
- Usage counts are persisted (`usage.bin` next to the engine) so that the next start places the hot experts in VRAM.
  Since the canonical-sum step the file (version 2; a version-1 file still loads) also holds, per expert, the number of CONVERSATIONS that
  routed it, and the initial placement ranks by that count first (`--place-by conv`, default; used once the file holds
  at least 8 conversations), then by uses: bursty experts used heavily by one conversation no longer crowd out experts
  that every conversation needs (measured: -21 % misses, +4.5 % tokens/s, section "Canonical-sum step"). The file is also written every
  512 tokens (`--save-every`), atomically (temporary file, flush, rename), not only at a clean exit. `nc usage --rlogs`
  builds a usage file from recorded routing (`--route-log` files, one conversation each).
  Without a usage file (first run) the placement follows the ascending id: the first MoE blocks entirely in VRAM, the
  next ones in RAM, the last ones on the SSD. The alternative of an even share per block
  (`--first-placement interleave`), was implemented and measured SLOWER on cold starts (the packing step: more misses, CPU work in every
  block; `src/tier/tier.h` "Initial placement"), so it is not the default.
- Promotions RAM -> VRAM (`--rebalance N`, hysteresis `--promote-ratio` / `--promote-margin`) are ASYNCHRONOUS since
  the packing step (`Tiers::promote_async`, `src/tier/tier.h`): the promoted expert's canonical image is prepared on an I/O
  thread during a token; at the end of the next token the upload of the promoted one is queued as an asynchronous copy
  from page-locked memory on the engine's stream, into the slot of the coldest VRAM expert, which by default goes back
  to the SSD (`--demote ssd`; `--demote ram` downloads it asynchronously and converts it into the freed RAM slot on an
  I/O thread; the victim is kept anyway while VRAM + RAM can hold every expert, so that no SSD miss is created in a
  configuration that has none). Rate: ADAPTIVE by default, 2 promotions per token and 4 while the provider's load
  average exceeds 20 SSD loads per token (`TierProviderOptions::rebalance_moves_starved`, `--rebalance-starved N`,
  `--starved-loads X`); `--rebalance N` fixes it. `--rebalance-sync` restores the synchronous swap (1 per token, ~1 ms
  per move on the engine thread). Measurements: "Packing step" and "Review of the packing step" below.

**One stream (RULE).** The engine and the tier manager queue every kernel AND every slab copy (`gpu::upload` /
`download`, the asynchronous promotion copies, the zero-copy readbacks of schedule D) on ONE stream, the default
stream, and nothing in them may make another stream current. Why:
1. *Correctness rests on stream order alone.* Slot reuse (a slot rewritten while kernels that read the previous expert
   are still queued), the victim download of a promotion, the hand-over's slab release, and schedule D's host-mapped
   buffers (the router readback, z_cpu, the embedding row are rewritten by the host only after a LATER flag written by
   a kernel queued behind every reader has been seen) all rely on FIFO order within one stream (`tier.h` "GPU
   ordering", `provider.h`, engine.cpp "schedule"). `cuda.h`: default-stream `upload` / `download` are NOT ordered with a
   non-blocking stream, and the engine's `gpu_flush()` / `gpu::flush()` submit only the current stream: on a second
   stream all of these become silent races.
2. *A second stream gains nothing here.* Measured with a two-stream experiment: under WDDM work submitted later never
   overtakes work submitted earlier, whatever the stream or its priority, and two memory-bound kernels on two streams
   take as long as on one (172 against 170 us). The measured gains of the emulation came from the ORDER on one stream
   (schedule D), and the two-stream variants were 37 us per block SLOWER once the host is the bottleneck.
Code that ever moves work to another stream must order it with events against every reader and writer of the slab
and of the mapped buffers, and replace every `gpu::flush()` / `gpu_flush()` of the engine.

**Experts beside the mixer: the exception for kernels (`EngineOptions::expert_tail`, engine.cpp `tail_*`; with graphs: next paragraph).** The GPU experts of a
block run on a second stream, in the submission that holds the block's mixer. Event `tl.mix`, recorded on the default stream
behind the mixer's large product, is waited for by the second stream; event `tl.done`, recorded behind the experts, is waited for
by the default stream right after the routing, before anything else of the block is queued there (`tail_take`). With these two:
- a copy into a slot queued before the mixer is complete before the experts read it; a copy queued after the routing (default
  stream, or promotion stream, which waits for an event of the default stream) starts after they have read it. The last MoE block
  waits before `moe_done()`, where the promotions of the token are issued;
- the experts read the latent input in `gd`, the default stream overwrites it with the next router, behind `tl.done`; they write
  rows of `yg` that the previous routed sum read before `tl.mix`; the scratch of the slab is used by one of them at a time.
The gate (`ey_gate`) starts behind `tl.mix` and polls a host word for at most `expert_tail_limit_us`; the host always releases a
ticket, with an empty list when the block is queued again (`tail_drop`) or when a step ended in an exception. Before the doorbell
of a block, or before its routed sum is queued without one, the host reads the gate's outcome: "gave up" leaves the doorbell to its
time limit and queues the experts again from the mapped readback (the router behind the doorbell gate has overwritten `gd`).

**Graphs (`EngineOptions::graphs`, gpu/graph.h).** `GraphScope` in `step_impl` holds the launches of the thread; every function of
cuda.cpp that touches a stream calls `graph_cut()` first, which submits them as one graph, or one by one when the sequence is new. A
direct driver call elsewhere must do the same (`gpu_flush`). With graphs on, `expert_tail` uses no second stream: `tail_anchor` is
`graph_fork()`, the gate and the two expert kernels are a side branch (`GraphSide`), and the default stream itself orders everything
after the graph, slot copies included, behind them; `tl.mix` and `tl.done` are not used (`tl.side`). Launched one by one the side branch
goes last: its gate waits for a list that the host writes after a readback of the main branch. The router readback must therefore
stay in front of the anchor. In a step of two tokens the experts take both inputs (`experts_early_queue` with `r_stride`).

**Schedule D (the schedule-D step, default; `--sched old|d`, `EngineOptions::sched`).** The MoE block of the diagram above, with
steps 5 and 6 swapped and the two synchronisations replaced: 2 / 2b router + lookahead, then `to_host` (one 1-block
kernel copies logits + latent [+ predicted logits] into host-mapped memory and writes a sequence number into a mapped
flag), then step 6 (mixer, mixer write + FFN read, shared expert: none of them depends on the routing), one flush, and
the host spins on the flag (sync A now waits only for the router, not for the mixer; `wait_flag` in engine.cpp: a
wait that lasts is not an error — after 20 ms the driver is queried every millisecond so that a CUDA error is reported
at once, after 2 s the engine blocks in `gpu::sync()` like the old download did, and only a flag still missing once
the queue is empty is fatal), routes, calls `begin`, queues
the GPU experts, flushes when there is CPU work, runs the lookahead's host part and `provider.finish`, which writes
z_cpu straight into a host-mapped row of its MoE ordinal; `add_rmsnorm` reads it there (no upload: sync B is gone) and
adds z_gpu. The embedding row is read from mapped memory too (no upload at token start: the promotion copies queued at
the end of the previous token no longer block the next token). No early flush after `to_host` (measured worse in the
regime the engine runs in, NOTES.md §4). Trace mode, and attention blocks under `time_attn`, keep the old order.
Fused small kernels (`--fuse`, `src/gpu/small.h`): `streams_init_read` at token start, `add_rmsnorm` (z = z_gpu + z_cpu
and the latent norm in one launch), and the lookahead's read-only pass folded into the previous stream write
(`residual_n`, up to 4 reads). Review P3 (`--fuse-db`): `wdb`'s 96 rows are concatenated behind `wqkvg` at load, one
mat-vec per GDP block (tests/t_linear --p3-only: without packing every row bit-identical to the separate launches, B =
1..4, synthetic and real tensors; with packing the concatenated matrix is packed as a whole, so the 96 db rows are
packed too, and the 9-15 of 96 real db rows that carry a nonzero exception weight are summed in another fp32 order:
array-relative difference <= 8e-8, the same category as every other packed matrix, section 3). Schedule D and the
fused kernels do not change a bit of the result (tests/t_engine "schedules and fusions": 7 configurations x 2 tiny
models x lookahead off / depth 2 x 4 providers incl. a churning slab, logits of every token bit-identical; on the real
model `nc check` passes with the new defaults, packing off and on, and with `--sched old --fuse off --fuse-db off`). Review P7 (`--gpu-sample`):
`nc run` / `bench` sample from candidates selected on the GPU (`gpu::logits_cand`: maximum, ordered compaction of
every logit >= max + T ln(min_p) - slack) and only those are downloaded; `Sampler::sample_cands` re-applies the exact
host filter and draws the same token with the same random number as the host path (tests/t_gsamp); the whole row is
downloaded when the candidates exceed 4096, when the maximum is not finite, or when min_p = 0.

**Routing lookahead + prefetch** (`nc run|bench --lookahead P`, default 6, 0 = off; `--lookahead-min X`, default 5;
`EngineOptions::lookahead`, `ExpertProvider::prefetch` / `wants_prefetch`, `Tiers::prefetch`). The router reads only the block-input streams and those change slowly,
so at every MoE block b the engine also predicts the routing of the NEXT MoE block t (b+1, or b+2 across a block
without MoE): one read-only residual pass over the current streams with t's shortcut constants, then the gate rows
of t's `gate_down` (step 2b below; the 512 predicted logits are downloaded with the real ones at sync point A). The
host forms the predicted keys like the real ones and hands the predicted top-P ids to the provider after the real
`begin()` and after the GPU work of the block is queued (step 6b). The tier manager reads those that are on the SSD
speculatively (at most one such read in flight, never blocking, never touching the usage statistics), so that block
t finds them in RAM or at least in flight. Nothing feeds back into the model: generated token ids are identical with
and without it. The lookahead is not free (two more kernels per MoE block in front of sync point A, the host
prediction, the speculative reads that turn out wrong) and it can only pay while experts are being loaded, so the
tier provider GATES it (`TierProvider::wants_prefetch`, asked by the engine at the start of every token): it keeps a
moving average of the experts loaded from the SSD per token and pauses the lookahead (nothing queued, no prefetch
call) below 5 loads per token, resuming above 7 (`--lookahead-min X`: pause below X, resume above X + 2; 0 = never
pause). Measured on the real model (four 500-token conversations, `build\la_series.ps1` / `build\rv_series.ps1`;
tokens/s = mean of the four):

| quantity | value |
|---|---|
| routed experts found in the predicted top-6 / 10 / 16 / 24 / 32 | 50-53 / 69-75 / 81-88 / 87-93 / 91-95 % (two MoE blocks ahead: top-10 59-66 %) |
| prefetch reads that were used, by predicted rank 0 / 1 / 2 / 3 / 4 / 5 / 9 (first conversation) | 92 / 84 / 70 / 64 / 53 / 46 / 20 % |
| engine floor (`bench --replay`, nothing to load): off / P = 6 / P = 6 and two blocks ahead | 14.05 / 14.33 / 14.72 ms per token |
| 2249 experts in VRAM + 3624 in RAM: off / P = 6 / 10 / 16 / 24 | 31.8 / 32.8 / 32.7 / 32.0 / 31.8 tokens/s |
| 2249 + 4396 in RAM: off / P = 6;  2249 + 5943 in RAM: off / P = 6 | 36.7 / 37.7;  44.1 / 44.7 tokens/s |
| review, final binary (gate on), two series each: 2249 + 3624 in RAM, off / default / P = 10 | 31.66, 31.73 / 33.09, 33.02 / 32.69 tokens/s (+4.3 %; 17-27 loads per token, gate never pauses) |
| 2249 + 4145 in RAM (the miss rates of the 14 GB state: 23 / 18 / 13 / 16 per token): off / default | 36.19 / 37.23 tokens/s (+2.9 %) |
| 2249 + 5461 in RAM: off / default / gate disabled (quiet series) | 43.66 / 44.28 / 44.27 tokens/s (+1.4 %; 8-16 loads per token, the gate pauses 0-43 % of the tokens) |
| nothing to load (`nc bench --tokens 40 --repeat 6`, passes 3-5): off / P = 6 without gate / default | 59.2-60.7 / 56.6-58.3 (-3.6..-4.4 %) / equal to off within the noise (61.6-63.1 against 61.9-63.1 in its own series) |
| 4.2 loads per token (`nc bench --tokens 300 --repeat 3`, passes 2-3): off / P = 6 without gate | 52.9 / 52.3 tokens/s (-1.2 %) |

Why it is only +1.4 to +4.3 %: a prediction is known one block (~1 ms) before it is needed and the 3.3 MB read takes
0.8-1.5 ms on an SSD that is already busy 50-60 % of the time with real misses, so a correct prefetch saves a part of
one read (it is usually still in flight when its block routes); a wrong one costs SSD time (an unbuffered read
cannot be cancelled) and ~0.08 ms of CPU-expert time. Beyond rank ~6 the predictions for SSD residents are mostly
wrong, hence the small P. Predicting two MoE blocks ahead (`--lookahead-depth 2`) and waiting for the real misses to
finish before a speculative read starts (`--pf-yield`) were implemented and measured: no gain, see `tier.h`.

**Packing step (19 Dec): 12-bit packing on, asynchronous promotions, statistics.** Measured with `build\c1\c1_series.ps1` (the
four 500-token conversations of `build\ref\ref_series.ps1`, same seeds and starting usage file `build\ref\ref_usage0.bin`,
one GPU-lock acquisition per conversation with the configurations back to back, CPU seconds of other processes logged
per run; runs with more than 12 s were repeated or discarded; `build\c1\c1_table.ps1` makes the tables). The machine
was shared with other jobs all night: the 17 GB arena of the reference series was killed once by the watchdog (RAM
exhausted by other jobs), so the high-capacity regime is a FIXED 14 GB arena (4497 RAM records); the starved one 6 GB
(1927). VRAM fixed by `--vram-gb` (7.9 GB = 2363 slots with packing, 6.5 GB = 1944 without) except in the final pair.
Tokens/s = mean of the four conversations, 1-4 runs per cell (a single run differs by 1-2 %).

| configuration | 14 GB arena | 6 GB arena |
|---|---|---|
| previous binary, its defaults (packing off, 1 synchronous promotion per token), 1944 slots | 40.17 | 22.26 |
| new, packing OFF, 1 async promotion per token, 1944 slots | 42.29 | - |
| new, packing on, promotions off (`--rebalance 0`) | 45.73 | 23.68 |
| new, packing on, async 1 / 2 / 4 per token, victim kept in RAM | 47.23 / 48.05 / 46.87 | 25.69 / 27.07 / 28.52 |
| new, packing on, async 2 / 4 per token, victim dropped to the SSD | 48.69 / **48.18** | 27.34 / **29.34** |
| final pair, defaults of both binaries, automatic VRAM (2112 / 2528 slots), 2 passes | 40.94 -> **48.06** (+17 %) | - |

Defaults chosen by the stage (the rate was changed by the review below: adaptive 2 / 4): `--pack12 on` for run / bench
(+11 % at equal promotions: 42.29 -> 47.23), `--rebalance 4`, `--demote ssd`
(the best at 6 GB, within the noise of the best at 14 GB; keeping the victim in RAM did not reduce the misses: 26.35 vs
26.12 per token at 6 GB), hysteresis unchanged (1.5 / 3: ratio 1.2 / margin 1 measured no better). The promotion's host
cost (`provider.end_token`) fell from 0.95-1.0 ms to 0.06-0.18 ms per token. Final pair, per conversation (code1 / fr1 /
story1 / math1): 39.8 / 38.3 / 45.4 / 40.2 -> 46.5 / 45.0 / 52.3 / 48.5 tokens/s; misses per token 10.7 -> 8.8;
generation latency per token (median / p90 / p99) 17.6-20.6 / 25.5-31.0 / 37.6-52.4 ms with up to 32-40 misses in a
single token. Generated ids are NOT identical between the binaries (packing changes the fp32 summation order of the rows
with exception weights, and the placement changes which experts are summed on the CPU); with asynchronous promotions
two runs of the same binary may also differ (a promotion is issued only if its preparation has finished).
Cold start (no usage file, 14 GB, 2363 slots; previous binary with packing at the same capacity): first 100 tokens
35.46 -> 35.90 tokens/s, 500 tokens 45.05 -> 47.11 (3 undisturbed conversations each for the new binary). The interleaved
first placement (an even share per block) was measured and rejected (`src/tier/tier.h` "Initial placement").
`nc run` / `nc bench` now print the distribution of the generation latency per token and of the SSD misses / loads per
generated token (mean, median, p90, p99, max; share of tokens without a miss; share of the misses carried by the 10 %
worst tokens).

**Review of the packing step (19 Dec, 02:00-04:40): the rate of 4 per token did not hold at the reference capacity; adaptive rate.** The
stage could not run the 17 GB arena. The review did (`build\c1\rev\rev_series.ps1`, tables by `rev_table.py`: same four
conversations, seeds and starting usage file, automatic VRAM = 2112 slots without packing / 2528 with, configurations
back to back under one GPU-lock acquisition per conversation, pass 2 in reverse order; a run is discarded when other
processes used more than 6.5 CPU seconds during it or when its slab is not the quiet-machine one; 1-3 undisturbed runs
per conversation and cell at 17 GB, 1-2 at 6 GB). Tokens/s, mean of the four conversations:

| configuration | 17 GB arena | 6 GB arena |
|---|---|---|
| previous binary, its defaults (packing off, 1 synchronous promotion per token) | 47.13 | 23.51 |
| previous binary + packing (`NC_PACK12=1`) | 51.94 | - |
| new, promotions off (`--rebalance 0`) | 53.86 | 25.05 |
| new, 1 per token | 54.98 | - |
| new, 2 per token | 54.92 | 28.36 |
| new, 4 per token (the default the stage shipped) | 52.81 | 30.46 |
| new, adaptive 2 / 4 above 20 SSD loads per token (**default since the review**) | **54.73** | **29.99** |

At 17 GB four promotions per token are 2 % slower than none (in every one of the 7 clean pairs; code1 51.6 against 52.5,
fr1 50.0 / 50.8, story1 56.7 / 58.7, math1 53.0 / 53.4) and 1-2 per token 2 % faster: with few misses a MoE block waits for the GPU
at sync B (1.8-2.4 ms per token against 0.4-1.3 without promotions; `provider.finish` 7.4-10.1 against 9.1-12.1 ms), and
the copies are on the token's path (embedding upload 0.38-0.45 ms with 4 per token, 0.20-0.26 with 2, 0.10-0.16 with
none). At 6 GB the token is dominated by the misses and a faster-following VRAM tier removes them (13,000-13,600 misses
per run with 4 per token against 14,900-15,100 with 2 and 16,700-17,900 with none, code1 / fr1). No fixed rate meets
both targets of the stage ("at least `--rebalance 0` at 17 GB" fails for 4), so the provider chooses: 2 per token, 4
while its moving average of SSD loads per token exceeds 20 (at 17 GB that is 1-6 % of the tokens, at the start of a
conversation; at 6 GB 64-99 %). Result against the previous binary's defaults: **47.13 -> 54.73 tokens/s (+16 %) at
17 GB** (22.04 -> 19.05 ms per token; code1 46.0 -> 53.0, fr1 45.1 -> 51.8, story1 50.6 -> 58.6, math1 46.8 -> 55.5),
**23.51 -> 29.99 (+28 %) at 6 GB**; against `--rebalance 0`: +1.6 % (inside the run-to-run noise of 1-2 %: code1 53.0 / 52.5, fr1
51.8 / 50.8, story1 58.6 / 58.7, math1 55.5 / 53.4) and +20 %. Per-token latency of the new default at 17 GB: median
15.9-17.9 ms, p90 22.0-26.1, p99 30.2-40.0, max 35.8-55.8; misses per generated token: mean 3.9-6.0, p90 9-13, p99
18-28, max 22-48 (6 GB: median 27.9-33.7 ms, p99 64-75, max 71-130; misses mean 15.9-23.2, max 66-88).
Generated ids: two runs of the SAME binary and configuration often differ (the previous binary too: code1 gave three
different hashes in three runs), and runs of different binaries often coincide (fr1 and story1: identical 500 tokens
from the previous binary without packing and the new default): run-to-run divergence predates the stage (completion order of the misses: fp32 summation order,
`tier.h`) and the stage adds a second source (a promotion is issued when its preparation has finished), so identity of the
ids between old and new is neither expected nor a usable test on single runs; `nc check` is the correctness test.
Cold start at 17 GB (no usage file, code1, one run each; previous binary + packing / new default / new with
`--first-placement interleave`): first 100 tokens 40.27 / 40.88 / 38.41 tokens/s, 500 tokens 49.77 / 50.85 / 49.32: the
interleaved placement is slower here too, the stage's rejection of the interleaved placement stands.
Also fixed by the review: with `--demote ssd` a promotion dropped its victim to the SSD even when VRAM + RAM could hold
every expert, creating misses in a configuration that had none (tests/t_tier X12); one page-locked buffer per
promotion job was allocated and never used with the default policy. New tests: X11 (40 tokens without any GPU
synchronisation: every step's kernel is queued behind filler launches that read the next victims' slots, promotions
issued while they are unfinished, everything compared with the independent reference only at the end; then the
destructor with promotions outstanding behind 300 queued kernels), X12, and E with the adaptive rate.

**Schedule-D step (19 Dec, 04:40-06:40): schedule D, fused kernels, P3, GPU sampling.** First measurement of schedule D on the real
engine (the stage's figures before were projections from a stream experiment). Series `build\c2\c2_series.ps1` /
`c2_pass.ps1` (copies of the runner of the review of the packing step: the four 500-token conversations, same seeds, starting usage file
`build\ref\ref_usage0.bin`, fixed 17 GB arena, automatic VRAM = 2528 slots for both binaries, configurations back to
back under one lock acquisition per conversation, pass 2 in reverse order, disturbed runs repeated and discarded;
tables by `c2_table.py`: `build\c2\c2s17_table.txt`, `c2s6_table.txt`). `prev` = the binary of the review of the packing step
(`build\c2_prev_nc.exe`), `new` = this stage's defaults; the bisection columns are the new binary with one feature off.
Tokens/s, mean of the four conversations (2-3 undisturbed runs per cell at 17 GB, 1-2 at 6 GB):

| configuration | 17 GB arena | 6 GB arena |
|---|---|---|
| previous binary (the defaults of the review of the packing step) | 54.87 | 30.30 |
| new defaults (D + fused kernels + P3 + GPU sampling) | **58.84 (+7.2 %)** | 30.74 (+1.4 %, within the noise) |
| new, `--sched old` (fusions, P3, GPU sampling only) | 55.98 (+2.0 %) | - |
| new, `--fuse off --fuse-db off` (schedule D only, + GPU sampling) | 58.25 (+6.2 %) | - |
| new, `--gpu-sample off` | 58.42 (+6.5 %) | - |

Per conversation at 17 GB (code1 / fr1 / story1 / math1): 53.2 / 52.6 / 58.6 / 55.2 -> 55.5 / 56.2 / 64.4 / 59.2.
Per token (ms, means of the phases, 17 GB, prev -> new): embedding 0.24 -> 0.13 (no upload), sync A 4.21 -> 4.31
(now the wait for the router only, but the GPU work queued before it), sync B 2.05 -> 0, provider.finish 9.09 -> 9.20,
logits 1.94 -> 1.87 (mostly the wait for the token's tail), sum of the phases 19.00 -> 17.96; generation latency median
17.0 -> 15.8 ms (p99 unchanged within the noise, 33.6 / 34.7). Engine floor (`nc bench --replay --rebalance 0 --tokens 200
--repeat 4`, passes 2-4, `build\c2\c2_replay.ps1`, two passes in opposite order): previous binary 12.70-12.80 ms per
token, new binary with everything off (`--sched old --fuse off --fuse-db off --gpu-sample off`) 12.69-12.76 (no
regression from the code itself), fusions + P3 + GPU sampling in the old schedule 12.55-12.56, schedule D alone
10.98-11.00, new defaults **10.76-10.84** (-1.9 ms, +18 %): the emulation's projection for the GPU-bound case was
1.05-1.35 ms. At 6 GB (SSD-bound) the gain is inside the noise, as projected for the CPU-bound regime (0.3 ms).
Kernel launches per token (`gpu::launch_count`, printed by run / bench): 535.5 -> 479.1 on the replay floor (old
unfused -> new; schedule D adds one `to_host` per MoE block, the fusions remove `axpy2`, the separate `rmsnorm`, the
lookahead's read-only pass, `streams_init` + entry read, and one mat-vec per GDP block; GPU sampling adds 3), 466 in the
17 GB conversations (old schedule with fusions 438, D unfused 514). GPU sampling in isolation (tests/t_gsamp, resident
real row, 400 paired samples under the lock): whole-row download + host sample 117-128 us -> candidates + download +
`sample_cands` 44-45 us; 4.7 candidates per step on average in the conversations, the whole row was never needed.
`nc bench --replay` with promotions on dies at the first routing near-tie ("expert ids differ from the recording") for
the previous binary as well (promotions change the VRAM / CPU split between the passes): use `--rebalance 0`.

**Review of the schedule-D step (19 Dec, 06:30-07:40).** Everything rebuilt and re-run (`build\c2\rev\`, binaries `c2_rev_*`); no defect in
the ordering was found, three small ones were fixed (below). What the review adds to the evidence:
- *Lossless on the REAL model, bit for bit.* `nc logits` on 90 tokens (40 without logits: their tails stay queued; then
  50 rows), deterministic provider (`--provider direct --gpu-experts 1500 --gpu-rule even`, fp32 caches), SHA-256 of the
  50 x 262,144 logits (`rev_bits.ps1`, `bits_summary.txt`): without packing the previous binary and the new one give the
  SAME file in every configuration tried (old unfused, D unfused, D + fused, the defaults, old + fused + P3, D with
  `--lookahead 6 --lookahead-depth 2`); with packing the same holds for every schedule / fusion as long as `--fuse-db
  off`, and P3 alone changes the file (the 96 db rows are packed: logits differ by at most 1.7e-6 array-relative after
  90 tokens; packing itself moves them by 2.3e-6). So with the run / bench defaults (packing on, P3 on) the engine is
  NOT bit-identical to the packing step binary, by P3 only and by the fp32 summation order of the rows with exception weights only.
- *GPU sampling on the real engine*: same seed, `--gpu-sample on` against `off`, deterministic provider, 90-150
  generated tokens (`rev_gs.ps1`): identical ids for the default sampler, `--temp 0.8 --top-k 20 --top-p 0.9`, greedy,
  `--min-p 0.3 --temp 1.5`, `--temp 3 --min-p 0.0005` (89 of 90 steps overflow the 4096 candidates and fall back to
  the whole row: there the candidate pass is pure overhead, ~45 us per token) and `--min-p 0 --top-k 50` (whole row).
- *tests/t_engine "schedule D with a lagging GPU"* (new, also `--sched-only`): a provider wrapper queues slow filler
  kernels inside `begin()` and `end_token()` so that every host write into the mapped buffers happens while earlier
  kernels are unfinished; most steps have no logits; one router wait lasts 2.3 s (19 launches of 120 ms) and takes the
  blocking branch of `wait_flag`. Rows bit-identical to the old schedule, unfused, without filler (2 tiny models x
  lookahead off / depth 2 x CPU-only / mixed / churning slab).
- *Paired series, quiet machine, all 16 runs undisturbed* (`rev_series.ps1` / `rev_pass.ps1`, `rv17_table.txt`; order
  prev, new, new, prev per conversation; 17 GB arena, 2528 slots): **55.10 -> 58.97 tokens/s (+7.0 %)**; code1 53.36 ->
  56.53, fr1 52.69 -> 56.06, story1 58.66 -> 64.08, math1 55.70 -> 59.22 (single runs of one cell differ by 0.1-2.3 %).
  Per token 18.91 -> 17.87 ms: sync B 2.06 -> 0, embedding 0.22 -> 0.13, logits 1.94 -> 1.87, but the host phases GROW:
  GPU queueing 0.83 -> 1.45, routing + begin 0.45 -> 0.67, lookahead 0.10 -> 0.15, finish 9.03 -> 9.18, sync A 4.22 ->
  4.35 (the host now works while the GPU runs; of the 2.2 ms removed, 1.1 ms come back there; not understood further).
  Latency median 16.96 -> 15.78 ms, p99 33.2 -> 33.4; misses 3190 -> 3231 per run. The flush after `experts_run`
  makes no difference (story1, `--no-flush`: 64.07 / 63.36 against 64.01 / 64.08).
  6 GB arena (1-2 undisturbed runs per cell; other jobs disturbed half of the runs): 30.42 -> 30.62 tokens/s
  (code1 29.42 -> 28.95, fr1 28.04 -> 28.11, story1 34.74 -> 34.99, math1 29.46 -> 30.44): no measurable gain, as projected.
  Floor (`rev_replay.ps1`, passes 2-4 of two series in opposite order, ms per token): previous 12.68-12.88, new
  defaults 10.84-11.04, `--fuse-db off` 10.84-10.97, `--fuse off` 10.76-10.84, `--gpu-sample off` 10.86-10.96, `--fuse off
  --fuse-db off` 11.08-11.10, `--sched old` 12.55-12.66. So schedule D carries the gain (1.6-1.9 ms); the fused kernels
  and P3 TOGETHER are worth about 0.25 ms on the floor, neither is resolvable alone, and GPU sampling is not resolvable
  in the engine (0.07 ms in isolation, tests/t_gsamp). They stay on because they are lossless (P3: see above).
- Fixed: (1) the router wait died after 120 s of busy waiting whatever the cause (`gpu::spin_u32`): a suspended machine
  or a GPU held by another process killed the engine, and a lost CUDA context span a core for two minutes before an
  uninformative message; now `wait_flag` (above). (2) `warm_up` did not compile the candidate kernels: the first
  sampled step of every run paid their NVRTC compilation (prefill of the stage's series 8-10 ms longer than with
  `--gpu-sample off` on fr1 / story1; equal within the noise after the fix); the warm-up step of run / bench now goes
  through `step_cands`. (3) `bench --logits` ("every step costs what a generation
  step costs") sampled from candidates at the generation steps, so the prompt steps cost MORE than those; with
  `--logits` every step downloads the whole row again. `provider.h` now states the contract of both schedules.

**Canonical-sum step (19 Dec, 07:45-10:10): results that do not depend on where an expert lives; a VRAM budget that goes both ways;
placement by conversations.** Logs and scripts in `build\c3\` (`c3_*.ps1`, `*_summary.txt`); binaries: `build\c3_prev_nc.exe`
= the schedule-D step `nc.exe`, `build\c3_final_nc.exe` = the final `nc.exe` (4 timestamp bytes differ).
- *Review P6, rank-order sum (default; `--rank-sum on|off`, `EngineOptions::rank_sum`).* Every routed expert is computed
  UNWEIGHTED in ONE canonical fp32 arithmetic, `src/cpu/canon.h`, whichever tier holds it: the CPU kernel
  (`CpuExperts::evaluate_each` = `ek::Pool::evaluate_each`: the i24 W1 kernel with a power-of-two quantisation step, every
  task writes its own partial and the partials of an expert are added in task order by a second, parallel phase of the same
  call), the GPU kernel (`gpu::experts_run_y`: the same digits through `dp4a`, the same sequential fma chains, the
  activation polynomial of `ek::act_ps`, exact E2M1 values, explicit `__fmul_rn` / `__fadd_rn` against NVRTC's contraction)
  and the scalar reference `canon::eval_canonical` (the CPU path of non-Nano models and of `DirectProvider`). The engine
  then forms z = +0 + w_0 y_0 + w_1 y_1 + ... ONCE, in the router's order, products rounded, in the kernel that applies
  the latent norm (`gpu::moe_sum_rmsnorm`; ref/ncref.py's order). Provider seam: `ExpertProvider::ranked / begin_ranked /
  finish_y` (provider.h); `Tiers::begin_ranked / finish_y`; CPU rows go to a host-mapped [K][latent] block per MoE ordinal
  (schedule D: read in place; old schedule: uploaded).
  Evidence: `tests/t_canon` (bit-identical CPU fast path = scalar reference = GPU kernel on synthetic experts of 4 sizes incl.
  an odd number of hidden blocks and a non-power-of-two clamp, edge inputs, 15 REAL experts x 6 inputs; independent of the
  batch, the order and the thread count 1 / 3 / 8; moe_sum z = the host rank-order sum bit for bit); `tests/t_tier` R
  (400 rows through begin_ranked / finish_y / experts_run_y incl. 358 SSD misses, 8 prefetch reads taken over in flight,
  duplicated ids: every row = canon::eval_canonical); `tests/t_engine` "rank-order" (2 tiny models x schedules x fusions x
  lookahead x CPU / GPU / even / 3 seeded churning splits = 34 configurations each: logits bit-identical; the same
  comparison with `--rank-sum off` differs by 5.6e-7 / 8.9e-7). Real model, `nc logits` on 90 tokens (50 rows, fp32
  caches, `place_summary.txt`): direct provider all on the CPU, mostly on the GPU (1900 slots, rule all), even split, tier
  provider with a 6 GB and a 12 GB arena: ONE SHA-256 for all five (05FC5CA4...); the previous binary gives four different
  files for four of them; `--rank-sum off` reproduces the schedule-D step file of the even split (814163E8...). `nc run`, 300 sampled
  tokens (seed 101, code1): the same generated-ids hash for all five placements. Two `nc check` runs of the tier provider
  print identical figures (promotions and SSD timings differ, results do not), and every conversation of the canonical-sum step series
  generated the same tokens in both of its runs (the previous binary: different tokens run to run).
  `nc check --provider tier --ref build\e2_real.npz --tol 1e-3` (fp32 caches): PASS, final logits 2.20e-6 array-relative
  (untraced 2.20e-6, prefill 4.4e-7), z 4.4e-6 / l2 3.3e-6; previous binary 1.78e-6 (untraced 1.96e-6, prefill 4.0e-7), z
  3.1e-6 / l2 3.8e-6; packing on 2.48e-6. NOT tighter: the order now matches the reference (z's l2 error is lower) but the
  GPU experts lost their exact-fp32 W1 (they quantise the input to 22-23 bits like the CPU kernel), which moves the max
  errors up by about as much; both are 500x below the gate.
  Cost: 10 cold Nano experts on the GPU 50.4-50.7 -> 56.6-56.7 us (after a first 61 us version: exact power-of-two scaling
  instead of `ldexpf`, 32 rows per phase-1 block); CPU `evaluate_each` against `evaluate`, DRAM-cold: n = 1 / 2 / 4 / 10
  experts +0 / +1.5 / +1.5 / +3..15 us, L3-warm +2.5 / +3 / +4 / +7 us (per-worker partial buffers; `t_canon --bench`);
  `moe_sum_rmsnorm` with 10 rows (4 host-mapped) 6.9-7.0 us against `add_rmsnorm` 6.4-6.7 us back to back; extra PCIe
  reads 3 KB per CPU expert per block (~0.3 MB per token at 17 GB). Engine floor (`bench --replay --rebalance 0`, passes
  2-4, paired, undisturbed): previous 10.75-10.88 ms, `--rank-sum off` 10.76-10.88, new 10.94-11.02 (+0.12-0.15 ms;
  `rp_summary.txt`). The same 554-token code1 sequence fed to all three (prefill path, identical routing; `sq_summary.txt`):
  previous 59.31 / 60.27 tokens/s, `--rank-sum off` 59.76 / 60.14, new 59.46 / 59.51 (+0.12 ms per token; CPU evaluate
  +0.17 ms per token, +4 %). Reference series (`rs17b_summary.txt`, four conversations, 17 GB arena, 2528 slots, the
  starting usage file `build\ref\ref_usage0.bin`, order prev / new / off then reversed, all 24 runs undisturbed): prev
  58.91, new 58.15 (-1.3 %), new `--rank-sum off` 58.89 tokens/s; per token 17.89 -> 18.11 ms (finish +0.14, sync A +0.09).
  The series differs by more than the identical-sequence pair because new generates OTHER (fixed) texts than prev: single
  runs of one text differ by up to 3.5 % (off, code1, same tokens: 57.63 / 55.69). So P6 costs about 0.12-0.2 ms per token
  (0.7-1.3 %): at the budget, not under it. Default ON: it is the condition for reproducible runs, paired measurements on
  identical tokens, a session that restores identically, and the comparison of the batched and token-by-token paths.
  NOT done: src/gpu/pexp (the batched expert GEMM, not in this stage's files) still has its own arithmetic: it sums in rank
  order but its per-expert outputs are not the canonical ones, so the batched and the token-by-token paths still differ in
  the last bits; making pexp canonical (dp4a on the digits, the same chains) is the remaining step.
  `nc bench --replay` with promotions on still dies ("expert ids differ from the recording", at rank 0, previous binary
  too): not a near-tie as the schedule-D step thought, the replay reuses recorded SLOT numbers whose content the promotions changed. Use
  `--rebalance 0` for replays.
- *Review P5, the slab grows back (`--regrow on|off`, default on).* `gpu::slab_grow` appends chunks (slot numbering
  kept; chunks may differ in size: a per-slot address table, chunk boundaries = first slots of chunks); `Engine::reset()`
  (new conversation, `/reset`) grows the slab back towards its size at construction while `--vram-reserve-mb` stays free
  and calls the provider's grow function (`Engine::set_vram_grow` -> `TierProvider::grow_vram` -> `Tiers::grow_vram`);
  `Tiers::refill_vram` (TierProvider, at most `--refill` 12 started per token) fills the free slots with the hottest
  non-VRAM experts in the background: RAM residents through the asynchronous promotion path, SSD experts by an unbuffered
  read copied by an I/O thread into the job's page-locked buffer; the uploads are queued by the next token's
  `promote_async` on the engine's stream (no victim). An SSD expert routed while its fill is in flight is an ordinary
  miss (the fill is dropped). `Tiers::add_counts(counts, tokens, conversation)` takes routing that did not go through
  begin() (for the batched ingestion). Measured (`grow_summary.txt`, code1, 2 x 300 greedy tokens, 12 GB arena,
  `--kv-reserve 262144` = FP8 caches of a 262,144-token context in pass 1 only, two series in opposite order): slab 2528
  -> 2144 slots in pass 1, then pass 2 at 49.50 / 49.35 tokens/s with the slab back at 2528 against 49.12 / 49.59 for a
  process that never shrank, and 45.45 / 45.33 with `--regrow off` (slab stays at 2144); the regrow itself 2.3-2.9 ms. The
  generated tokens are identical in all six runs (P6). 20 shrink / grow cycles on the real engine (`bench --tokens 2
  --repeat 40 --kv-reserve 262144 --kv-reserve-pattern 10`, `frag40.log`): 2144 / 2528 slots every time, 1.15 GB of VRAM
  free after every grow; `t_tier` G: 20 slab-only cycles with an unrelated 7 MB allocation in between, free VRAM identical
  to the MB. NOT measured: the refill from the SSD at scale (in the runs above the vacated experts were in RAM: 0 SSD
  fills; t_tier G covers the SSD path), a real ingestion feeding add_counts (not wired).
- *Placement by conversations* (usage file v2, `--place-by conv`, default when the file holds >= 8 conversations;
  `nc usage --rlogs` builds a file from recorded routing). Held-out measurement (`pl17_summary.txt`): for each of the four
  reference conversations a usage file built from the 18 OTHER recorded conversations of `build\cs` (19 in all), 17 GB
  arena, 2528 slots, 2 runs per cell, order alternated, all 16 runs undisturbed: misses 3485 -> 2749 per conversation
  (-21 %, the simulator's -21 % at 5,900 residents), tokens/s 57.05 -> 59.62 (+4.5 %; code1 55.75 -> 56.45, fr1 54.09 ->
  57.24, story1 61.87 -> 65.19, math1 56.52 -> 59.61), latency median 16.26 -> 15.74 ms, p99 35.8 -> 32.5 ms; identical
  tokens for both placements (P6). A version-1 file (the reference series' `ref_usage0.bin`) has no conversation counts:
  placement by uses, as before.
- *Fragilities found by an earlier review.* VirtualLock refusing part of the arena no longer leads to touching every page of a pageable
  arena: the pinned prefix becomes a smaller arena (warning; `TierOptions::lock_fallback_shrink`, t_tier D2) or the
  manager stops with a message naming the size that could be pinned when fewer than top_k records fit. The usage file is
  written every 512 tokens too, temporary file + flush + rename. tier.h's comments now state the half-life defaults
  (library 2000, nc 50) and that real traces have been measured since.

**Review of the canonical-sum step (19 Dec, 10:00-11:30).** Everything rebuilt and re-run (`build\c3\rev\`, binaries `c3_rev_*`; `build\nc.exe`
= `build\c3_rev_final_nc.exe`). The three claims hold; five defects were fixed, none of which changes a result.
- *P6 re-proved on other conversations, with the run defaults* (FP8 caches, packing on, lookahead, promotions, GPU
  sampling; `rev_ident.ps1`, `ident_summary.txt`): fr1, 400 sampled tokens: ONE ids hash for the tier provider at 17 GB,
  5 GB, 9 GB with `--threads 3 --lookahead 0 --rebalance 0 --vram-gb 4`, 12 GB with `--sched old --fuse off`, 12 GB with
  `--rebalance-sync`, 7 GB with `--kv-reserve 262144`, and a repeated run; math1, 300 tokens: the same for 17 / 5 / 9 / 7
  GB and for the direct provider (scalar `canon::eval_canonical` + GPU, even split). `--rank-sum off` gives another hash
  (expected). Logits bits: story1 prompt, 12 rows, fp32 caches: tier 5 GB = tier 17 GB with 3 threads = direct with
  1900 GPU experts (one SHA-256). `nc check`: 2.196e-06 (packing 2.477e-06), unchanged by the review.
- *P6 costs a little MORE than the stage wrote.* Reference series, 17 GB, 16 undisturbed runs, order prev / new then
  reversed (`rs17_summary.txt`): 59.50 -> 58.57 tokens/s (-1.6 %), 17.72 -> 17.98 ms per token (finish +0.15, sync A
  +0.11); on IDENTICAL tokens (story1, where both binaries generate the same 500 tokens): 16.21 -> 16.41 / 16.44 ms =
  +0.20-0.23 ms. Floor (`rev_replay.ps1`): 10.73-10.79 -> 10.91-10.94 ms (+0.15-0.18), `--rank-sum off` 10.75-10.79.
  So: about 0.2 ms per token, at or just over the 0.2 ms budget, not 0.12. It stays on (reproducibility is the point of
  the stage); the remaining cost is the CPU reduce phase and the GPU's canonical W1 (see the stage's open issues).
- *Placement by conversations confirmed*, held out, 16 undisturbed runs (`pl17_summary.txt`; the usage files rebuilt with
  `nc usage` are byte-identical to the stage's and equal to an independent numpy count of the 19 recordings,
  `rev_usage_ref.py`): 58.02 -> 60.79 tokens/s (+4.8 %), misses 3487 -> 2751 (-21 %), p99 35.1 -> 31.4 ms, same tokens.
- *Regrow confirmed* (`grow_summary.txt`, code1, 2 x 300 tokens, 12 GB): pass 2 at 50.01 / 49.34 tokens/s with the slab
  grown back, 49.87 / 50.00 never shrunk, 45.91 / 45.93 with `--regrow off`; 20 shrink / grow cycles: 2144 / 2528 slots
  and 1.09 / 1.15 GB free every time. The refill reads NOTHING from the SSD on the real engine, whatever the arena
  (4 GB tried): the vacated experts that are hot are in RAM, and eviction keeps the SSD colder than RAM. The SSD fill
  path therefore only runs when `add_counts` heats experts that are not resident (the future ingestion), and the
  stage's test uploaded two such fills without ever evaluating them: `t_tier` G2 (new) fills 34 slots from the SSD
  with a 16-record arena, routes experts while their fill is in flight, hands the slab over and destroys the manager
  with fills in flight, and compares EVERY filled slot (`experts_run_y`) bit for bit with `canon::eval_canonical`.
- Fixed. (1) *The pageable fallback was still the default outcome of the real failure.* When memory is short the
  system refuses the working-set quota first; then not even the staging buffers lock, and the stage's shrink path
  (which needed them locked) fell through to the pageable arena whose every page is touched. Now the quota request is
  stepped down (arena part x 7/8) until granted, the chunks are locked again in order after a failure (the eight
  threads left holes: 10 of 120 records kept in the test where 50 fit), and nothing pinned = a clean stop
  (`t_tier` D3, D4: D4 runs the default options in a child process). (2) *The periodic save could kill a generation*
  (`die` when the file or its `.tmp` is held by another process): `Tiers::save_usage(false)` reports once and goes on.
  (3) *The warm-up token counted as a conversation* (two per `nc run`, 280 experts with one conversation too many, so
  `--place-by conv` switched on after 4 conversations instead of 8): `Tiers::conversation_abort`. (4) `add_counts(...,
  conversation)` counted a conversation of its own, so a prompt fed by the ingestion and continued through `begin()`
  would have counted twice: it now joins the current conversation (`nc usage` closes each file with
  `conversation_end`; `t_tier` U2). (5) With `--rebalance-sync` every refill prepared at the end of a token was
  cancelled by the next token's drain: up to 12 SSD reads per token for nothing while a slot stayed free; the refill is
  now asynchronous-only. Also: `ReplayProvider` forwards `sequence_reset`; `experts_run_y` refuses a pair list larger
  than a kernel argument.
- NOT a defect, but to know: `nc bench --repeat` and the three passes of `nc check` each count as one conversation in
  the usage file they are given.

### Sessions, local server, structured outputs (19 Dec)

Nothing of the model's arithmetic changed: the reference series generates the same ids as the canonical-sum step on all four
conversations (`build\c4\series\rs17_summary.txt`), `nc check` gives the same 2.196e-06.
- *Engine seam* (engine.h): `gdp_cores()`, `attn_cores()` (blocks in order, the lists `src/model/session.h` takes) and
  `restore_pos(p)` (after `session_load`; checks `attn_len == p` in every attention core). The sequence state of the
  engine is exactly those cores + `pos()`: the streams are rebuilt from the embedding at every step. `Sampler::rng()` /
  `set_rng()` carry the xoshiro state. The engine keeps no ids: `main.cpp` records every fed id (`GenCtl::fed`).
- *Session files in the CLI* (`nc run`): `--save-session F` (end of a one-shot run, `/exit` or end of input in chat;
  `--save-at N` = when the N-th token has been sampled, the run goes on), `--load-session F` (then `--prompt` = a new
  user turn, `--ids-file` = raw ids appended, `--continue` = generate on, nothing = chat), chat `/save [F]`, `/load F`.
  `SessionMeta::pending` is the NEXT id to feed: the last sampled token (never fed), or, for a prefill-only save
  (`--max-tokens 0`), the last prompt id held back so that a continuation computes its logits; `extra` holds a small JSON
  (pending kind, effort, system, sampler settings, seed) adopted on load unless given again; the cache mode of the file
  becomes the engine's unless `--kv/--iq` say otherwise. A new user turn after a sampled pending token gets the EOS
  that closes the assistant turn (the chat rule). Load uses `verify_first` by default (`--session-verify off`). The
  tier placement is NOT in the file (placement never changes a result since the canonical-sum step, P6; the usage file carries the hints).
- *`nc serve`*: `src/server` + `EngineGenerator` (main.cpp), GPU-candidate sampling, state reuse at message level then
  token level, cancellation every 16 prompt tokens and before every generated token; binds 127.0.0.1, a non-loopback
  `--host` needs `--allow-remote`; `--quit-on-stdin` for scripts. `nc::utf8_sanitize` of the server was renamed
  `api_utf8_sanitize` (it collided with the tokenizer's at link time).
- *run.json* (`--json F`, run and bench; schema `nc-run/1`): three
  windows (load from process creation to the end of the warm-up, prefill = prompt hand-over to the last prompt
  position's logits, generation = from there to the last sample), each with wall, foreign CPU (GetSystemTimes busy minus
  GetProcessTimes), process CPU, DPC + interrupt time; `wall_s` / `foreign_cpu_s` = the window of the primary metric
  (generation if > 1 token, else prefill); phases and tier statistics per window (snapshots at the boundary, the printed
  output unchanged); `config` = constant options (`iq` as given: `as_kv`), `effective` = what the machine gave; `status`
  `degraded` when the usage file exists but was ignored, the arena is not pinned, or the slab is below `--gpu-experts`.
  Measured: during our own runs the foreign CPU is 0.8-1.2 cores of KERNEL work the engine causes (DPC/interrupts
  0.25-0.3 core: NVMe completions; the rest invisible to user-mode accounting, not in any listed process): a
  0.10-core threshold on the foreign CPU cannot be used as is (`foreign_other_cpu_s` subtracts the DPC part).
- *Inputs*: `run --ids-file` (formatted ids, sampler, EOS), `--max-tokens 0` = prefill only up to the last logits (also
  `bench --tokens 0`, which before the sessions step stopped at a sync without the final unembedding), `--force-ids F` (replay: the
  sampler draws as usual, the engine is fed F; matches counted).
- *`nc score`*: `npzw.h` writes the score archive (NPZ) directly (stored ZIP, NPY 1.0, CRC-32 IEEE, ZIP64 when needed,
  full rows streamed); summaries in double on a helper thread. Same fp32 rows / top-64 bit for bit as `nc logits` +
  `raw2score.py`; float64 summaries within 2.5e-13 (another summation order).

**Review of the sessions step (19 Dec).** No arithmetic touched; `nc check` unchanged (2.196e-06), reference series: same ids as the canonical-sum step.
Scripts and logs: `build\c4\rev\` (`ses_chain.ps1`, `rev_srv.ps1` + `rev_srv_client.py`, `score_ref.py`, `json_check.py`).
- *Defect, sessions*: `session_load_conv` reset the engine BEFORE `session_load`, so chat `/load` of a corrupt file wiped
  the running conversation although `verify_first` exists to prevent exactly that. Now: no reset before the load
  (`session_load` waits for the queued work and empties the cores itself); a file refused before the cores are touched
  leaves the conversation as it was ("the current conversation is unchanged"). `Engine::restore_pos` therefore also
  tells the provider that another sequence starts (`sequence_reset`), and the caller grows the slab back
  (`regrow_slab`) when the load made no hand-over (a shorter conversation replaced a longer one). New `t_engine` checks
  (24): corrupt file over a live conversation leaves it bit-identical to a twin engine; good file over a live
  conversation without `reset()` continues bit-identically.
- *Defect, sessions*: a session saved before any turn (chat `/save` on a new conversation: 0 tokens, no pending token)
  was continued as `EOS + user turn`, without BOS / system / settings. It is now a new conversation.
- *Defect, serve*: the statistics were read while `stop()` was still running on another thread ("27 chat requests: 18
  completed, 2 cancelled, 6 errors": the request cancelled by the stop was missing); `cmd_serve` now completes the stop
  first. The `--quit-on-stdin` thread and the console handler reached the server through a raw reference / pointer that
  could outlive it (thread still in `fgets` after Ctrl+C): both go through `stop_server()` under a mutex. `--port`,
  `--queue`, `--max-tokens` are checked before the model is loaded (`--max-tokens 0` silently became 1 token per
  request, the API's lower clamp).
  The client is watched before every prompt token, not every 16 (measured: idle 53 ms after a disconnect during the
  prompt, 479 ms before).
- `--effort` / `--system` given with `--load-session` cannot change a loaded conversation: a warning says so.
- *run.json*: `system_process_s` was always null (`OpenProcess(4)` is refused), so `foreign_other_cpu_s` did not subtract
  the System process although it says so. It is now read from the process list (`NtQuerySystemInformation` class 5, no
  handle; equal to `Win32_Process` in a probe; 0.7 ms per snapshot, taken outside the generation timer; `ttft_s` is a
  wall-clock difference). Measured on three 300-token runs (12 GB arena, generation window 7.4 s): foreign CPU
  1.04-1.20 cores = DPC + interrupts 0.30-0.33 + System process 0.44-0.70 + everything else 0.21-0.28. The kernel work
  the stage could not attribute IS the System process (our own SSD reads); what remains (`foreign_other_cpu_s`) is the
  figure to bound, and it was still above 0.10 core on this machine with other tools running: the
  threshold must come from an A/A pilot on a quiet machine.
- Chat `/load` adopts the file's random state but keeps the running chat's sampler settings; `--load-session` adopts
  both.

### SSD misses served by the derived expert file (19 Dec)

The expert-record file `data\experts.ncx` (docs/EXPFILE.md: every routed expert once, already in the CPU kernel's record
layout, sector-aligned; built and verified byte for byte before this stage) is now read by the tier manager for EVERY
expert read that is not for the checkpoint identity: misses (816 sectors straight into the arena slot, no staging buffer,
no `to_record`), speculative prefetch reads, refill reads for free VRAM slots, and the start-up fill of the RAM arena and
of the VRAM slab (`from_record` on the I/O threads). Options (`nc run|bench|check|logits|serve`): `--expfile auto|off|PATH`
(default auto: `%NC_EXPFILE%`, else `data\experts.ncx` beside the directory of nc.exe), `--expfile-verify` (XXH64 of every
record read from the file), `--expfile-vram on|off` (default on), `--expfile-spot N` (default 6), `--miss-split N` (a miss
alone on the SSD read FROM THE FILE as N concurrent pieces; default 12; shard reads are never split: "Review of the expert-file step"). A missing, partial, foreign (identity), other-layout (version
or probe), incomplete, truncated or damaged (header, table, spot-checked records) file is reported in one line and the
shards are read; a read of the file that FAILS at run time (error, short read, checksum with `--expfile-verify`) is
re-issued from the shard by the I/O thread and the file is dropped for the rest of the run — never fatal. What the engine
guarantees about record data, and what it does not: docs/EXPFILE.md section 11. Code: `src/tier/tier.cpp` (pieces,
`io_complete`, `xf_fallback`), `src/tier/tier.h` "EXPERT FILE", `src/expfile/expfile.cpp` (`write_full`, for tests),
`src/main.cpp`; build: `src\expfile\expfile.cpp` now goes wherever `src\tier\tier.cpp` goes (`build.ps1`).

*Correctness (nothing changes a bit).* `tests/t_tier` S1-0..S1-10 (tiny checkpoint with a scratch file written by
`expfile::write_full`, all checks; real checkpoint with `data\experts.ncx` read-only, all checks that need no mutated copy):
every row of every step of a sequence that exercises misses (alone and grouped, duplicates), prefetches taken over in
flight, promotions, a slab shrink + regrow + refill from the SSD, compared bit for bit with the shards-only run (and on the
tiny model with `canon::eval_canonical`); every arena record = `to_record` of the shard bytes and every VRAM slot = the
shard bytes after the start-up fill and at the end; split reads 2 / 4 / 16 pieces; `--expfile-verify`; seven injected
failures (an error and a short read in the start-up fill and mid-run, an error on a 4-piece read, a corrupt record with
verification in the fill and mid-run: one fallback each, rows unchanged); negative controls (a corrupt record WITHOUT
verification changes the rows; an unmodified copy is accepted); refusals of 11 kinds of bad files; the file cannot be
deleted, renamed or opened for writing while in use; identity with the file = the manager's own. Real model: `nc logits`
on 90 tokens (rows 40-89, fp32 caches, `build\c3\ids90.txt`): ONE SHA-256, 05FC5CA47AB9D31A (= the canonical-sum step / the sessions step file), for the
tier provider at 6 GB and 12 GB with the file on, off, with `--miss-split 4 --expfile-verify`, and for the previous binary
(`build\s1\logits_summary.txt`). `nc check --provider tier --ref build\e2_real.npz --tol 1e-3 --ram-gb 12`: ALL PASS with
the file on and off, packing off and on, identical figures (final logits 2.196e-06; `check_summary.txt`). Generated-ids
hashes of the four reference conversations: identical for the previous binary, file on, file off, 1 / 4 / 12 pieces, at
17 GB and 6 GB, with `ref_usage0.bin`, with the held-out conversation-count files and on a cold start (127858a998403ae7,
18987368ad747b4e, 807ddd7f8bb1604a, 0039b0ee6327c38d in every one of the ~150 runs below).

*Measured* (`build\s1\s1_series.ps1`, a copy of the runner of the review of the sessions step: same conversations, seeds and 500 tokens, starting
usage file copied before every run, 2528 VRAM slots, configurations back to back under one lock acquisition per
conversation, pass 2 in reverse order, a run with more than 6.5 s of other processes' CPU repeated; tables by
`s1_table.py`; `prev` = the binary of the review of the sessions step `build\s1_prev_nc.exe`, `on` / `off` = this stage's binary with the file
on / off; 2 undisturbed runs per cell (math1 at 17 GB: 3; its pass-2 pair on / off was dropped: p99 52-59 ms in both, an
unexplained disturbance that the CPU accounting did not see)). Tokens/s, mean of the four conversations:

| regime (misses per generated token) | prev | new, file off | new, file on (1 piece) | ms per token prev -> on |
|---|---|---|---|---|
| 17 GB arena, `ref_usage0.bin` (5.0) | 57.87 | 57.76 | **60.81 (+5.1 %)** | 18.20 -> 17.17 (-1.03) |
| 6 GB arena, `ref_usage0.bin` (20.4) | 30.84 | 30.74 | **35.11 (+13.8 %)** | 34.66 -> 30.18 (-4.48) |
| 17 GB, held-out conversation-count file `c3\rev\usage_ho_{c}.bin` (4.7) | 60.83 | 60.79 | **63.77 (+4.8 %)** | 16.87 -> 16.03 (-0.85) |
| 17 GB, cold start: no usage file, code1 + fr1 (6.4) | 52.88 | 52.74 | **55.75 (+5.4 %)** | 21.00 -> 19.63 (-1.38) |

Per conversation, 17 GB: code1 55.96 -> 58.49, fr1 54.62 -> 58.68, story1 62.98 -> 64.94, math1 57.94 -> 61.13; 6 GB:
30.00 -> 34.12, 28.38 -> 32.67, 34.98 -> 39.32, 29.99 -> 34.31. `provider.finish` per token 9.36 -> 8.31 ms (17 GB),
24.42 -> 19.21 ms (6 GB); read + convert per miss from the statistics line: 1.065 + 0.157 -> 1.008 + 0 ms (17 GB),
1.549 + 0.156 -> 1.357 + 0 ms (6 GB), 1.42 + 0.16 -> 1.27 + 0 (cold); generation latency per token median / p99: 16.12 /
33.75 -> 15.48 / 29.50 ms (17 GB), 30.89 / 67.2 -> 27.26 / 56.0 ms (6 GB), 15.53 / 31.38 -> 14.94 / 27.47 (held-out file).
`off` equals `prev` within 0.2 % everywhere: the reorganised I/O path (pieces) costs nothing.

*Against the expectation* (0.17-0.19 ms per MoE block that waits for a read, about 1.1 ms per token): at 17 GB the blocks
with misses are 5.2 per token (2886 of 553 x 28 for code1) and the token gets 1.03 ms shorter = 0.20 ms per such block: as
expected, no shortfall. Of those blocks 66 % wait for ONE miss with nothing else in flight (55 % of the misses; at 6 GB 32 %
of the blocks, 19 % of the misses): for those the read itself costs the same through the file and through the shards (0.83
/ 0.84 ms, statistics line "alone in flight"; t_tier: one cold read 0.781-0.784 against 0.801-0.805 ms), and the saving is the
conversion (0.16 ms) plus a faster evaluation of the just-read record (t_tier `miss_cost_1`: 1.037-1.042 -> 0.851-0.857 ms per
step, evaluate 0.062-0.067 -> 0.024-0.029 ms). At 6 GB the gain is LARGER than the conversion (0.32 ms per block with misses,
13.8 such blocks per token): the reads themselves are faster when several are in flight (1.55 -> 1.36 ms per miss; t_tier, 10
misses of one block: 7.84-7.85 -> 5.67-5.69 ms per step) and in bulk (start-up fill 4.7 -> 6.2 GB/s). Why: the shards are
FRAGMENTED on the volume (`fsutil file queryextents`: 2204 / 2856 / 9949 / 998 extents, 8.7 / 6.7 / 1.9 / 3.2 MB per extent,
so one 3.3 MB expert often spans two or three extents) while the 49.6 GB file has 2 extents.

*Start-up* (tiers fill, 17 GB arena = 8029 experts, 25.0 GB; `st17_summary.txt` and every series line): shards 5.39-5.57 s
(4600-4750 MB/s) -> file 4.10-4.57 s (5600-6260 MB/s); with `--expfile-vram off` (slab from the shards, arena from the file,
the two streams interleaved) 4.31-4.33 s: the same, so the default reads everything from the file. 6 GB (4062 experts,
12.6 GB): 3.03-3.08 -> 2.30-2.34 s. Opening the file (identity, header, table, probe, 8 records checked): 15-16 ms.

*Split reads (`--miss-split`, step 4).* The research probe (n = 30: 788 us in one piece, 753 / 753 / 742 / 719 us in 2
/ 4 / 7 / 12) is confirmed: t_tier one-miss step 0.851-0.857 ms (file, 1 piece), 0.784-0.785 (4), 0.759-0.762 (12); in
the engine the read of a lone miss 0.83-0.84 -> 0.78 (4) -> 0.76 ms (12). Paired series with the file on
(`sp17_summary.txt`, 8 runs per configuration): 1 / 4 / 12 pieces 61.22 / 61.79 / 62.14 tokens/s, 17.06 / 16.90 /
16.81 ms per token; 12 pieces faster than 1 in 8 of 8 pairs (+0.5..+2.7 %); 6 GB (`sp6_summary.txt`, 6 pairs): 35.18
-> 35.62 tokens/s, 6 of 6 pairs. The gain (+1.5 % / +1.2 %) is about the run-to-run spread of single runs but every
pair has the same sign, so 12 pieces became the default of `nc` (16 since 1.3.0; `TierOptions::miss_split` stays 1 for
the library). A miss that is not alone (another read in flight) is never split (t_tier steps of 10 misses: no read
split, 5.67-5.69 ms with 1 piece configured against 5.74-5.79 ms with 4 / 12, i.e. within the noise).

*`--expfile-verify`* costs 0.14 ms of I/O-thread time per record (t_tier: one-miss step 0.851 -> 0.983-0.985 ms; 10-miss step
5.67 -> 5.85-5.87 ms): as much as the conversion the file saves, so it is a diagnostic, off by default.

Disturbance: the runs were made while other jobs ran their own locked series and, from 14:14 to ~15:05, a CPU-bound
process (one core); every run kept has less than 6.5 s of other processes' CPU (other than its own lock
wrapper). Runs with more were repeated (lines marked DISTURBED in the summaries) and not used. Not measured: `nc bench
--replay` floors (the change touches only the SSD path) and the first-100-token window of the cold start (run prints the
whole generation only).

**Review of the expert-file step (19 Dec, 17:10-19:50).** Everything rebuilt and re-run (`build\s1r\`, binaries `build\s1r_*`; `build\nc.exe` =
`build\s1r_final_nc.exe`, the stage's binary is `build\s1r_prev_nc.exe`). The stage's claims about the file hold; ONE defect
was found in what it shipped, in the path WITHOUT the file, and fixed.
- *Defect: the default `--miss-split 12` also split SHARD reads, which the stage never measured* (its "file off" columns were
  taken before the default changed, at 1 piece). A lone miss read from a shard in 12 pieces takes 2.2 ms instead of 0.84 ms
  (`t_tier --xf-perf`: one-miss step 2.45 ms against 1.03 ms; with the file 0.855 -> 0.765 ms). So a run without the file
  (`--expfile off`, no file found, a refused file, a file dropped after a failed read: the fallback the stage calls "exactly as
  before") generated the same tokens 20 % slower than the binary from before the expert-file step: code1, 17 GB: 44.76 against 55.77 tokens/s, 23.7
  against 18.9 ms per token (`r17stage_summary.txt`). Fixed: only reads of the expert file are split
  (`TierOptions::miss_split_shards`, false, keeps the shard split for tests and measurements). After the fix `off` = `prev`
  (below). `t_tier` S1-3c and `t_xfadv` B6 check that a shard read is not split with `miss_split` 12.
- *Bit identity, with tests that share nothing with the stage's* (`tests/t_xfadv.cpp`, no GPU, the real checkpoint and the real
  file read-only; the reference of every row is `canon::eval_canonical` of shard bytes the test reads itself): all 14,848
  experts, `to_record(shard) == file record` AND `from_record(file record) == shard bytes` (the conversion behind the VRAM fill
  and the refill; 99 GB in 15 s); a starved arena of 14 records over the 28 ordinals, 1320 rows per configuration, lone and
  grouped misses, duplicates, prefetch reads taken over in flight, the two trunk experts whose shard read is cut short by the end
  of their shard (6302, 10851) as lone misses: shards 1 piece / 16 pieces, file 1 / 12 / 16 pieces + verify / 7 pieces after a
  start-up fill: 0 wrong rows (negative control: against the neighbouring expert's reference 1320 of 1320 differ). Engine,
  prompts and seeds of the review's own (`s1r_ident.ps1`), cold start, lookahead and promotions on: 2 GB arena + 448 slots (92
  misses per token) and 0.5 GB + 89 slots (180 misses per token, 64 % of the routed pairs): ONE ids hash per prompt for the
  previous binary, file off, file on, 1 piece, 16 pieces + verify (28,962 records verified), `--expfile-vram off`. Final
  `nc.exe`: the four reference hashes unchanged, `nc check` ALL PASS with packing off / on and the file on / off (2.196e-06 /
  2.477e-06), `nc logits` 05FC5CA47AB9D31A with the file on and off.
- *Fallbacks on damaged COPIES of the real file* (sparse copies of its head in the scratch folder; the real file was only ever
  opened read-only and unbuffered): truncated copy, one flipped bit in the header (2 places), in the table (2), in the first
  record, in the last record: refused in one line, shards, rows correct. A full-size copy whose record data is missing is
  refused by the default spot check; opened with `--expfile-spot 0` it is caught by `--expfile-verify` at the first bad record
  (re-read from the shard, file dropped, rows and engine tokens correct, also when the start-up fill meets it) and NOT caught
  without it (rows wrong; engine: another ids hash). One flipped bit in a record the spot check does not read: the same two
  outcomes, and only that expert's rows are wrong. So the stage's statement stands as written: without `--expfile-verify`
  the record data is trusted beyond the 8 records checked at open — exactly like the shards, which carry no checksum at all.
  `run.json` now says `degraded` ("expert file present but not in use") when a file was given or found and is not in use.
- *Alignment.* The volume is 512e (logical 512, physical 4096, device alignment mask 3). Every read of the file is issued at
  an offset and with a length that are multiples of 4096 into memory at a multiple of 4096 (the arena is one VirtualAlloc and
  its stride with the file is the record rounded up to 4096; pieces are whole 4096-byte units; a reduced arena keeps its base;
  checked in `t_xfadv`), which is legal on 512e and on 4Kn alike. A volume whose logical sector does not divide 4096 is
  refused in one line (read in the code, not testable on this machine).
- *Timings re-measured* (`s1r_series.ps1`, the stage's runner; prev / on / on with 1 piece / off back to back under one lock
  acquisition per conversation, pass 2 in reverse order; 17 GB: 2 undisturbed runs per cell, 6 GB: 1; story1's pass 2 and
  its first repeat were dropped whole (one run at 48 tokens/s, two with reads 7-12 % slower: another process on the SSD) and
  replaced by a second repeat; `s1r_table.py`). Tokens/s, mean of the four conversations:

  | | prev | file off | file on, 1 piece | file on, 12 pieces (default) |
  |---|---|---|---|---|
  | 17 GB arena (5.0 misses per token) | 58.59 | 58.39 | 61.11 (+4.3 %) | **62.11 (+6.0 %)** |
  | ms per token | 17.98 | 18.03 | 17.10 | 16.83 (-1.16) |
  | 6 GB arena (20.4 misses per token) | 30.75 | 30.71 | 35.31 (+14.8 %) | **35.60 (+15.8 %)** |
  | ms per token | 34.75 | 34.81 | 30.00 | 29.84 (-4.91) |

  12 pieces beat 1 piece in 8 of 8 pairs at 17 GB (+1.6 %) and 4 of 4 at 6 GB (+0.8 %): the default stays (for the file).
  Latency p50 / p99 per token: 15.97 / 32.8 -> 15.21 / 28.7 ms (17 GB), 30.9 / 68.8 -> 26.9 / 54.7 ms (6 GB). Start-up fill:
  5.41 s (4736 MB/s) -> 4.39 s (5830 MB/s) at 17 GB, 3.04 -> 2.30 s at 6 GB; opening the file 14.3-14.6 ms: the claim holds.
- *Against the per-miss law.* Two-point fit over the two arenas: token time = 12.5 ms + 1.09 ms x misses for the previous
  binary, 12.6 ms + 0.84 ms x misses with the file: the stage removes 0.25 ms of every miss (23 %) and nothing of the
  intercept. What a miss is now: 0.97 ms of read at 17 GB (1.35 ms at 6 GB, several in flight), 0 conversion, 0.026 ms of
  evaluation; a lone miss 0.76 ms in 12 pieces. A bare unbuffered read of one record by a test program takes 0.73-0.78 ms
  (4.3-4.6 GB/s, the drive's rate): a miss is 97 % transfer time. What is left is the number of misses and the bytes per miss,
  not software around the read.
- *A cost the stage did not report*: with the file the Windows System process uses more CPU during a run (17 GB: 14.1 s ->
  20.7 s per 23 s run; in the start-up fill and during generation alike). Cause not established (kernel work on reads that land
  in the cold arena instead of the cache-resident staging buffers is one candidate); the tokens/s above include it.

### The layer-major ingestion pass wired into the engine (19 Dec)

`nc run` / chat turns / `bench` / `serve` ingested a prompt token by token (52-78 tokens/s here with the 17 GB arena;
7 minutes for 16K tokens at fp32 caches). The reviewed module `src/prefill` (docs/PREFILL-DESIGN.md, sections 1-14)
processes the whole prompt block by block; it is now called from inside the engine.

*API.* `int Engine::ingest(const int* ids, int n, const IngestOptions&, IngestStats*)` (engine.h): feeds ids[0..n) at
positions pos()..pos()+n-1 and leaves the cores as n `step()` calls would (up to the summation order, below); it computes
no logits: the caller feeds the LAST prompt token with `step()`, so the first logits, the sampler, the provider and the
statistics are the token path's own. Order inside: `gpu::sync()`; `ExpertProvider::ingest_begin()` (TierProvider:
`promote_drain` + `prefetch_wait`, then `Tiers::quiescent()` is checked); `kv_commit(pos + n)` (a cache growth may hand
slab chunks over HERE, never inside the pass); `ModelRef` built from the engine's own blocks (`db_fused` -> `BlockRef::wdb`
empty, `rbias` -> `&k.rbias`); segment chosen by the engine (`IngestOptions::segment`, 0 = one segment up to `seg_max`
65,536, else equal segments; never the module's automatic segment); `plan`, `ensure_free(plan.vram_needed)` (the review of the ingestion step:
`+ IngestOptions::vram_margin`, 128 MB — without it the pass died when the freed VRAM matched the plan too closely), `plan` again;
if it still does not fit, 2 bank sets fall back to 1, then the segment is halved down to 2,048; if nothing fits, or the
host check below fails, nothing is done and 0 is returned (`IngestStats::status` 0 + note): the caller feeds the tokens by
`step()`. During `Prefill::run` a slab hand-over dies (`Engine::handover`: the pass reads slab slots by address). After:
`pos += n`, `regrow_slab()`, `ExpertProvider::ingest_end(counts_old, n_old, counts_recent, n_recent)`: TierProvider
adds the prompt's routing to the CURRENT conversation (`Tiers::add_counts`, the last 4 half-lives = 200 tokens as a
second call so that they stay the hottest) and refills the grown-back slab at once with the prompt's hottest experts
(`refill_vram` + `promote_async` in a loop on the engine thread, at most `TierProviderOptions::ingest_refill_ms` 3000 ms;
measured 0.14-0.26 s for 896 slots). The route hook (`--route-log`) is called after the pass, token-major, with the pass's
routing (logits / weights null). Cancellation: `IngestOptions::cancel` is polled before every block; on true the module
withdraws every read not yet issued, waits for those in flight, frees everything and returns; the engine then resets the
sequence (pos 0, every cache empty: the cores were in an undefined intermediate state) and returns -1.

*Expert source* (prefill.h `ExpertSource`, provider.h "LAYER-MAJOR INGESTION", `Tiers::ram_resident` / `ram_canonical`):
VRAM residents are read IN PLACE by pexp (`device_record` = `slab_slot_ptr` of the tier manager's slot); RAM residents
are converted back to canonical bytes (`CpuExperts::from_record`, byte-exact: the review of the expert-file step) by worker threads of the pass's
reader into its pinned buffers (`HostSource`, 4 threads, 4 host runs in flight beside the SSD requests, same jobs, FIFO,
cancel and hand-over as SSD records); only the rest is read from the SSD. Exactness: with the tier manager as the source
(slab + RAM + SSD) the state bytes after the pass and the following logits are IDENTICAL to every expert from the SSD
(t_ingest I2, both tiny models); a source that hands out the neighbouring expert's record for RAM residents changes them
(negative control). SSD source: the checkpoint shards, not `data\experts.ncx`. Measured (`tests/t_s2read.cpp`, the pass's
pattern, unbuffered, 6.9 GB per read; `build\s2\t_s2read*.log`): whole banks in 16-record requests, 4 in flight: shards
6.05-6.10 GB/s, file 6.27-6.34 GB/s (+4 %; 4-record requests, 8 in flight: 5.75 against 6.47 GB/s); single records
(expert-file step): 0.80 against 0.775 ms. The file's records are in the CPU layout: the pass would have to convert every one of them
back (0.28-0.48 ms of CPU each, ~6,000-8,000 per prompt from 2K tokens on, plus a second pinned copy) to save 3-10 % of
the SSD time; not done.

*Reader geometry and read-ahead* (prefill.cpp, pf_io.cpp). With one bank set the next block's whole-bank read-ahead
used to be queued only after this block's routed experts (P3) were queued, so the SSD idled during P3. It is now queued
right after this block's own reads (P1) and its completed reads are HELD in their buffers (`ExpertReader::Ready`, buffer
state 3) until the P3 of the job that used the slots is queued (`job_ready`); a later job is never issued while an
earlier one still has runs queued (no buffer starvation). The engine's default geometry is 8 requests in flight, 24
buffers of 8 records (642 MB pinned, as before): 4K 5.37-5.40 s against 5.57 s with 4 / 12 / 16, 16K 9.26-9.66 against
9.44-9.77 s (`r5_*`, `r6_*`). Two bank sets: no gain at 4K (5.78 / 6.24 against 5.64 / 6.10 s: the 1.7 GB more taken
from the slab costs ~550 more SSD reads); default 1.

*Correctness.* Tiny models (`tests/t_ingest.cpp`, 56 checks): ingest(n-1) + steps against n token steps, last prompt row
and 12 continuation rows, every cache mode (fp32/fp32, fp8/fp32, fp8/fp8), both orders, lengths 2..150 around the sparse
threshold (tk: 7, 8, 9, 10, 17): worst relative logits error 3.4e-6 (fp32) / 2.9e-4 (FP8), no argmax change (bounds 1e-4
/ 1e-2; negative control: one prompt token changed, 0.33-0.57); bit-exact: one call vs two / four calls, segments of 1 /
3 / 7, after a reset, tier source vs SSD (above), session save -> load in another engine -> same state bytes, and a new
turn ingested after the load identical to the original engine's; the pass's routed pairs added to the totals exactly
(n x n_moe x top_k), one conversation more, slab back to its size, tier tables consistent, VRAM reserve held; a pass
cancelled at its 3rd block returns -1 within 0.6-0.8 ms with every cache empty and the engine then ingests exactly as a
fresh one; a plan that cannot fit returns 0 with the state untouched; the route hook's records equal the token steps'.
`t_prefill` 244 / 0 (T19 fixed: its token path now uses the live engine's canonical expert sum, as the canonical-sum step made it; it failed
before this stage too, `build\s2_pre_t_prefill.exe`), t_engine 168 / 0, t_kvadv (kv_tk8, 40k dump) 6 / 0, t_tier real
`--no-perf` ALL PASS, tiny `--xf-only` ALL PASS (tiny without `--xf-only` dies at "Tiers::begin: k = 6" in the previous
binary too).

Real weights (`nc logits --kv fp32 --iq fp32`, 17 GB arena; the rows before `--from` through the pass, the last 32 by
token steps; `build\s2\s2_lcmp.py`, `tools/pf_routes.py`; reference = the same command with `--ingest steps`):

| prompt | order | routing records vs token steps | last 32 rows: max abs dlogit / relative | KL mean / max | top-1 |
|---|---|---|---|---|---|
| 2,048 | seq | 7 set differences (4 tokens) from token 1,226, 24 order-only | 9.8e-3 / 8.3e-4 | 5.9e-8 / 2.8e-7 | 0 changes |
| 2,048 | **mv** | **0** set differences, 4 order-only | **2.7e-5 / 2.3e-6** | 5.1e-12 / 2.1e-11 | 0 |
| 4,096 | seq | 12 set differences (8 tokens) from token 1,226 | 1.1e-2 / 7.1e-4 | 2.8e-8 / 1.2e-7 | 0 |
| 4,096 | **mv** | **0**, 6 order-only | **1.1e-4 / 6.1e-6** | 1.4e-11 / 1.4e-10 | 0 |
| 16,384 | seq | 20,092 set differences (6,799 tokens) from token 1,408: another trajectory | — | — | — |
| 16,384 | **mv** | **432** set differences (267 tokens, scattered) from token 3,687 | — | — | — |

(16K: the token-step reference is `nc run --ingest steps` in two halves through a session, 2 x 155 s, routes only; the
pass's seq and mv logits of the last rows differ from each other by KL 0.034 and 3 top-1 changes in 32.) So with the
token engine's mat-vec order (`--gemm-order mv`, prefill.h `Options::gemm_order`) the pass differs from the token path
only by the routed experts' arithmetic (pexp, not the canonical one of `src/cpu/canon.h`) and stays on its trajectory far
longer; mv is therefore the DEFAULT (`kDefaultGemmOrder`; `--gemm-order seq` for speed — the review of the ingestion step: seq is another trajectory
already at 3K tokens on another text, KL up to 0.65 against token steps: a measurement option only). Cost of mv: +6 % at 4K (6.55
against 6.17 s steady), +30 % at 16K (13.2 against 10.2 s), +36 % at 64K (51.7 against 37.9 s, single runs), slightly FASTER below ~1K (no decode-once of the packed matrices: 2.30 against 2.53 s at 150).
`nc check --provider tier --ref build\e2_real.npz --tol 1e-3 --ram-gb 12` (token steps): ALL PASS with packing off / on,
2.196e-06 / 2.477e-06 as before.

*Measured* (17 GB arena, `ref_usage0.bin`, FP8 caches, packing on, `nc bench --ids-file --tokens 1 --repeat 2`, the
prefill time = the pass + the last prompt token's step; first = first prompt of the process, second = the same prompt
again; `build\s2\m2_summary.txt`; single runs, under the lock, < 9 s of other processes' CPU each):

| tokens | token steps (first) | pass seq first / second | pass mv first / second | experts VRAM / RAM / SSD (first, seq) |
|---|---|---|---|---|
| 64 | 1.29 s | 2.02 / 1.67 s | | 657 / 2,025 / 984 |
| 96 | 1.81 | 2.30 / 1.92 | | 712 / 2,356 / 1,244 |
| 128 | 2.47 | 2.44 / 2.04 | | 762 / 2,601 / 1,426 |
| 150 | 2.61 | 2.53 / 2.12 | 2.30 / 2.03 | 787 / 2,692 / 1,520 |
| 256 | 4.01 | 2.80 / 2.36 | 2.63 / 2.32 | 870 / 3,056 / 1,872 |
| 512 | 7.18 | 3.26 / 2.87 | | 976 / 3,478 / 2,399 |
| 1,024 | 13.06 | 3.94 / 3.44 | 3.85 / 3.46 | 1,070 / 3,831 / 3,025 |
| 2,048 | ~40 (fp32 caches, `nc logits` wall minus load) | 6.11 / 5.54 | | 1,511 / 5,187 / 5,847 |
| 4,096 | ~78 (same) | 6.73 / 6.17 | 8.87 / 6.55; 7.01 / 6.52 | 1,513 / 5,382 / 6,330 |
| 8,192 | | 7.56 / 7.10 | | 1,462 / 5,458 / 6,751 |
| 16,384 | 310 (fp32, 2 x 155 s) | 10.77 / 10.15 | 13.75 / 13.22 | 1,376 / 5,461 / 7,241 |
| 32,768 | | 19.33 / 18.80 | | 1,170 / 5,461 / 7,615 |
| 65,536 | | 37.89 | 51.69 (one run, 11 s of other CPU) | 700 / 5,461 / 8,171 |

Where the experts come from, 4K, mv, first / second ingestion (`m2_src2_*`): every expert from the SSD (`--ingest-source
ssd`, 13,300 records, 44 GB) 9.48 / 9.31 s; slab in place + SSD (`vram`, 1,607 + 11,600) 8.82 / 8.70 s; slab + RAM
converted + SSD (`tiers`, the default: 1,607 + 5,400 + 6,300) 7.01 / 6.52 s: the sources save 2.8 s (30 %).

Threshold (`--ingest-min`, default 150 for the part fed before the last token): the two paths are equal at ~128 tokens
(2.44 against 2.47 s), the pass is faster from 150 in both orders (2.30-2.53 against 2.61 s), and the token path is kept
below (exact, no slab shrink). The four reference conversations (37-54 prompt tokens) therefore stay on token steps.
Against the standalone module (docs/PREFILL-DESIGN.md 14.4, reading every expert from the shards): 4K 7.9 s -> 5.4-5.9 s
of pass (+0.5 s of slab shrink, +0.2 s of refill; the expectation was ~4.5 s); 16K 9.2-9.5 -> 9.2-9.7 s; 64K 36.6 ->
36.2 s. Why 4K is not 4.5 s: a 4K prompt needs 13,100 of the 14,336 trunk experts (91 %, not the 56 % resident share);
the pass's own VRAM (1.7 GB bank + 0.9-1.2 GB buffers at 4K) is taken from the slab (2528 -> 1632 slots, the vacated
experts go to RAM and push 896 colder ones to the SSD), so ~6,000-6,300 records (20-21 GB) still come from the SSD as
scattered single records at ~4.4 GB/s = ~4.6 s: the pass is read-bound (3.6 s waiting, the GPU idle 2.8 s of 5.4 s).
From 16K the computation dominates (0.6 s waiting at 16K, none beyond): nothing to gain there from the sources.
A first ingestion in a process costs 0.4-2.3 s more (kernels compiled by NVRTC at their first use: mv 8.87 against 6.55 s
at 4K); no warm-up pass is made at start (it would shrink and refill the slab before every conversation; open issue).

*VRAM and host memory.* The 1 GB reserve held at every size (smallest free VRAM during the pass 1.10-1.16 GB). The slab:
2528 -> 1632 (4K) / 1408 (16K) / 1170 (32K) / 704 (64K) slots during the pass, grown back to 2528 after (2432 at 64K: the
64K FP8 caches keep 0.34 GB) and refilled (896 slots in 0.14-0.26 s). Host: what the pass allocates is bounded and
checked before it starts: pinned reader ring + router logits + ids / weights per segment row (+ the route hook's table)
= 0.75 GB at 4K, 0.89 GB at 64K (`IngestStats::host_planned`); refused (token steps) when available RAM - that < 2.5 GB or
system commit left - that < 3 GB (the RAM margin is 1.5 GB since 1.0.1, `--ingest-keep-gb`: with 2.5 the pass was
refused at default settings, see the host-memory defect below). Measured at 64K with the 17 GB arena: process commit
33.44 GB before, 27.81 after the slab shrink (VRAM allocations are charged to commit on WDDM), peak 34.22 GB (+0.78 GB),
RAM available 6.56 -> 5.68 GB at least: the standalone 13.7 GB "commit" was its VRAM, which inside the engine is taken
from the slab, not added.

*CLI* (`--ingest auto|pass|steps` default auto for run / chat / bench / serve, steps for logits / check / score unless
given; `--ingest-min N` 150; `--ingest-segment N` 0; `--ingest-seg-max N` 65536; `--gemm-order seq|mv` mv;
`--ingest-sets 1|2` 1; `--ingest-source tiers|vram|ssd` tiers; `--ingest-threads N` 3 (4 up to 1.2.0); `--ingest-io I,B,R` (measurement);
`--ingest-verbose`; since 1.0.1 `--ingest-keep-gb X` 1.5, X >= 0.5). `bench --replay` uses token steps. Statistics
line `ingestion: ...` after `prefill:` and run.json `"ingest"` (result pass / not_run / cancelled / token_steps, note, tokens, seconds, tokens_per_s, prepare / pass / after /
wait_reads seconds, segments, segment, bank_sets, bytes_read, experts_vram / ram / ssd, slab before / during / after,
VRAM free at least, host planned, commit before / peak / after, RAM available) and config `ingest`, `ingest_min`,
`ingest_segment`, `ingest_seg_max`, `gemm_order`, `ingest_sets`, `ingest_source` (and `ingest_keep_gb` since 1.0.1). Sessions: `--save-session` after an
ingested prompt stores the fed ids as usual; `--load-session` then a turn ingested by the pass (real weights: 4,095
tokens by the pass + 1 step, saved; loaded twice and a 512-token turn ingested by the pass: the same 24 sampled ids both
times, a61063e4ee018833). `serve`: state reuse at token / message level as before, then the pass for the new part only;
a client that vanishes during a pass frees the engine within one block (real weights, a 20,223-token prompt cancelled
4 s in: the engine free 69 ms after the cancel, the server idle 228 ms after the reset; the next request starts from a
fresh state; the same 20K prompt twice gives the same greedy answer). Note: before the ingestion step a request cancelled during its
prompt left the part already fed reusable; after a cancelled PASS nothing is (the cores were reset).

*Reference conversations* (paired with the previous binary `build\s1r_final_nc.exe`, `build\s2\s2_series.ps1` = the expert-file step
review runner: 500 tokens, 17 GB arena, `ref_usage0.bin` copied before every run, 2528 slots, prev / new back to back
under one lock acquisition per conversation, pass 2 in reverse order, a run with more than 6.5 s of other processes' CPU
repeated (2 such, dropped); 2 undisturbed runs per cell, at most 5.9 s of other CPU; `s2r_summary.txt`). Their prompts
(37-54 tokens) stay on token steps, and the generated-ids hashes are the previous ones in all 16 kept runs:
127858a998403ae7, 18987368ad747b4e, 807ddd7f8bb1604a, 0039b0ee6327c38d. Tokens/s prev -> new: code1 58.94 / 59.08 ->
59.09 / 59.22, fr1 57.75 / 58.88 -> 58.89 / 59.56, story1 65.64 / 66.51 -> 66.03 / 66.74, math1 60.90 / 60.78 -> 61.57 /
62.00; mean 61.06 -> 61.64 (+0.9 %, within the run-to-run spread), 17.10 -> 16.95 ms per token: no cost for prompts that do
not use the pass.

*Open (ingestion step).* (1) A 4K prompt is read-bound at ~6,000 SSD records (the pass's own 2.7-2.9 GB of VRAM comes out of the slab;
its 512-slot bank is allocated even for the experts it reads in place). (2) With mv the pass still differs from the token path
by the routed experts' arithmetic (pexp is not `src/cpu/canon.h`'s canonical one): 432 scattered routing differences at
16K; a canonical pexp would make the two paths bit-identical. (3) No warm-up pass: the first ingestion of a process pays
the NVRTC compilation of its kernels (+0.5-2.3 s). (4) Generation right after an ingested 4K prompt starts with many misses
(33.5 tokens/s over the first 31 tokens, 35.7 misses per token: the refill places the prompt's hottest experts in VRAM but
the RAM arena keeps its old content); not compared with a prompt fed by token steps. (5) A request of `nc serve`
cancelled during a pass leaves nothing reusable (the cores are reset). (6) The real-weight 16K comparison has no
token-step logits (routes only); 64K was not compared with token steps. (7) `--ingest-sets 2` and the expert file as the
pass's source were measured / estimated, not kept.

**Review of the ingestion step (19-20 Dec, 22:50-00:30).** Everything rebuilt and re-run (`build\s2r\`, binaries `build\s2r_*`; `build\nc.exe`
= `build\s2r_final_nc.exe`, the stage's binary is `build\s2r_prev_nc.exe`; the stage's `nc.exe` was the current sources:
rebuilt, 4 timestamp bytes differ). The pass is correct against token steps and against the tier manager under churn; ONE
fatal defect was found in what the stage shipped, and fixed, plus one ordering defect.
- *Defect (fatal): the engine died inside the pass when the freed VRAM matched the plan too closely.* `Engine::ingest` freed
  slab chunks until exactly `Plan::vram_needed` was free, then ran the pass, whose allocations are checked one by one
  against the reserve and `die`. The plan is the sum of the REQUESTED sizes; the driver rounds every allocation up (10.6 MB
  more than planned for a 256-token prompt, 1-2 MB on the tiny models), so whenever the chunk granularity (32 slots = 107 MB)
  left less than that above the plan the process ended with "fatal: prefill: the scratch of gdp_prefill / attn_prefill
  (159.5 MB) would leave less than the reserve of 1024 MB of free VRAM (free now 1182.3 MB)". Seen at once on the review's
  own 256-token prompt: `nc bench --ids-file build\s2r\r256.ids --tokens 200 --repeat 2` dies at the SECOND prompt of the
  process, in both runs (2920.9 MB planned, 2930.3 MB free after the shrink; the first prompt passed with 0.8 MB to spare):
  about one prompt length in ten, in a chat, in `serve` (the server dies) and in `bench`. The stage's lengths passed by luck,
  and its "1 GB reserve held at every size" was not exact either (256 tokens: smallest free VRAM 1.07e9 bytes = 1,020 MiB).
  Fixed: the pass runs only when `IngestOptions::vram_margin` (128 MB) MORE than the plan is free (the slab gives it, in
  whole chunks; else "the plan does not fit" and the caller's token steps take over), and the GDP prefill kernels are
  compiled before the plan, not between the plan and the allocations. Cost: at 256 tokens the slab goes to 1888 instead of
  1952 slots during the pass and the pass takes 3.86 instead of 3.80 s; the smallest free VRAM seen during a pass is now
  1.22-1.30e9 bytes (119 tokens .. 64K). `tests/t_s2radv` T5: children whose reserve leaves the plan + a slack of -2 MB ..
  +300 MB: with the stage's engine the five children with 0 .. 1 MB of slack die inside the pass; now 13 refuse cleanly
  (token steps) and 2 ingest.
- *Defect (order): the host-memory check came after the slab shrink*, so a machine short of RAM paid a slab shrink (hundreds
  of experts moved out), a regrow and a token-by-token refill for every long prompt, to feed it by token steps anyway. The
  physical-memory part is now checked before the slab is touched (`IngestOptions::host_keep_ram_gb` 2.5,
  `host_keep_commit_gb` 3.0; t_s2radv T6: state, slab, totals untouched, no vacate call).
- *Defect (1.0, fixed in 1.0.1): the 2.5 GB RAM margin refused the pass at default settings.* The default arena is the
  available RAM minus `--reserve-gb` 3 GiB, which leaves about 2.9 to 3.05 GB available on a quiet 32 GB machine; the
  pass plans 0.70 to 0.76 GB, so 2.98 - 0.70 = 2.28 < 2.5 and every prompt of 150 tokens or more was fed by token steps
  (measured on 1.0: 4,112 and 16,393 tokens at default settings, 66,065 at `--ram-gb 21`, a 64K prompt then takes about
  17 minutes instead of 52 s). It was not seen in the 1.0 measurements because they all used `--ram-gb 17`. 1.0.1: the
  default margin is 1.5 GB and is an option (`--ingest-keep-gb X`, X >= 0.5, recorded as `config.ingest_keep_gb` in the
  run report); a refusal for host memory prints one `warning:` line naming the remedy, also with `--quiet`, and the
  server reports `ingest` / `ingest_note` in `usage.engine`; `--reserve-gb` stays 3, so generation at default settings
  is unchanged. t_s2radv T7 checks the option through `nc.exe`.
- *Adversarial tests with independent references* (`tests/t_s2radv.cpp`, tiny models ta / tk, 38 checks, 46 with T7 of 1.0.1; `& .\build.ps1
  s2radv`). T1, twins bit for bit: engine A = DirectProvider without slab (every expert from the shards), engine B = the real
  tier manager under churn (12 slab slots, RAM arena of top_k + 6 records, routing lookahead, asynchronous promotions with
  the victim kept or dropped, refill, half-life 6 tokens); the same random script on both — ingestions with random segment
  (0 / 1 / 4 / 9), 1 or 2 bank sets, reader geometry down to 1 request / 2 buffers / 1 record, 1-4 conversion threads on B;
  token steps; resets; a session saved, the engine used for another conversation, the session loaded back; passes cancelled
  at a random poll. 576 operations, 305 ingestions (10,557 tokens; 47 entered with promotions / fills / speculative reads
  outstanding; 17,711 experts read in place, 12,344 from RAM, 25,917 from the SSD), 37 cancelled passes, 23 sessions, every
  cache mode x both orders: pos, the state bytes of every core after every operation and the logits of every step are
  IDENTICAL. A probe that runs inside the pass (the cancel poll, before every block: 21,400 polls) found the tier manager
  quiescent every time, no expert changing tier or slot during a pass, every slab slot equal to the checkpoint bytes of its
  expert (256,800 comparisons) and every RAM resident converting back to them (208,434): a slab slot read in place does not
  change under the pass, and `shrink_vram` (the only thing that moves experts between `ingest_begin` and the pass) is
  synchronous. Bookkeeping after every ingestion: routed pairs added = tokens x n_moe x top_k, tables consistent, slab back
  to its size, conversations counted = conversations fed. T2, chats of six turns against token steps (teacher-forced
  continuations, every turn through the pass, turn boundaries at 7 / 8 / 9 cached tokens around tk's sparse threshold, both
  saved and reloaded into fresh engines after the third turn): worst logits error fp32 6.8e-6 (seq) / 1.5e-6 (mv), FP8
  4.4e-4 / 1.5e-6, no argmax change; final GDP states within 1.9e-6 / 4e-7 (fp32), caches 3.9e-6 / 1.3e-6, FP8 cache bytes
  differing 2.3e-3 (seq) / 2e-5 (mv); the reloaded engines are bit-identical to the ones that went on; pair totals,
  per-expert totals, conversation counts and slab size equal to the token path's. T3 negative controls (a changed prompt
  token: 0.23-0.48; the next expert's slab slot handed to the pass; the routing withheld: all seen). T4: a VRAM hand-over
  forced by the cache growth of an 18,000-token ingestion (3 hand-overs inside `ingest`, slab 24 -> 12 -> 24): state and
  continuation identical to the twin's.
- *Real weights, texts of the review's own* (`build\s2r\txt_all.txt`: project documents, 111,267 tokens; `s2r_cmp.py`).
  3,001 tokens (across the 2,048 threshold), last 32 rows, fp32 caches, against token steps: **mv** max |dlogit| 6.3e-5, KL
  mean 1.3e-11, top-1 32 of 32 — the stage's claim holds; **seq** max |dlogit| 7.1, KL mean 4.7e-2 / max 0.65, top-1 30 of
  32, top-5 sets 21 of 32: on this text seq is ANOTHER TRAJECTORY already at 3K (the stage's table shows 1e-2 at 2K / 4K on
  its own text): `--gemm-order seq` changes results and is a measurement option, not a speed setting. With the DEFAULT FP8
  caches the pass (mv) is not the token path either: KL mean 4.5e-2 / max 0.61, top-1 27 of 32 against FP8 token steps —
  the FP8 chaos of section 3 amplifying pexp's last bits — but both are equally far from the fp32 token steps (KL mean
  0.331 token steps, 0.343 pass; top-1 23 / 22 of 32): no loss of quality, another rounding path. A four-turn chat (380 +
  315 + 297 + 17 prompt tokens, greedy, 40 tokens per turn; `s2r_chat.ps1`), every turn through the pass, saved after turn 2
  and reloaded in another process: fp32 caches: the SAME text in all four turns as the chat on token steps (saved and
  reloaded the same way) and as the pass in one process; FP8 caches: pass + reload = pass in one process in all four turns,
  the token-step chat says something else from turn 2 on. `nc run`, 150 tokens, 100 sampled tokens, FP8: the pass and the
  token steps give the same ids hash (9538f0fb435f8986).
- *Memory* (17 GB arena resident, sampled every ~0.2 s from outside; `mem_16k`, `mem_64k`): 16,384 tokens in 13.9 s: RAM
  available 6.5 -> 5.78 GB at least, system commit at most 44.8 of 61.1 GB, process private bytes at most 31.7 GB (33.45 GB
  before the slab shrink by the engine's own counter), VRAM free at least 1.22e9 bytes (engine) / 1.57 GiB (nvidia-smi),
  slab 2528 -> 1472 -> 2496. 65,536 tokens in 51.6 s: RAM 6.55 -> 5.72 GB, commit 44.8 GB, private 31.7 GB, VRAM free at
  least 1.30e9 bytes, slab 2528 -> 736 -> 2432, 1,696 slots refilled in 0.46 s. The watchdog stopped nothing.
- *Cancellation in `serve`* (`s2r_srv.ps1` + `s2r_srv_client.py`, 12 GB arena): a 65,120-token prompt reset 7 s in: the
  engine free 92 ms after the cancel was seen, the server idle 750 ms after the reset (one block of a 64K pass); a
  16,528-token prompt reset 0.25 s in (during the slab shrink) and 11 s in: idle after 366 / 279 ms; after each, a short
  request is served from a fresh state with the answer of a fresh server; the 16K prompt completed twice with another
  request in between gives the same answer; message-level reuse ingests only the new 790 tokens (at position 16,540, by
  the pass, 4.85 s); `quit` typed while a 64K pass runs: the server exits cleanly 0.79 s later.
- *The threshold, paired* (`s2r_thr.ps1`: prompt + 200 greedy tokens, `nc bench --repeat 2`, steps / pass / pass / steps
  under one lock acquisition, 17 GB arena, all runs under 6.5 s of other processes' CPU; seconds = prefill + generation;
  P1 = first prompt of the process, P2 = the same prompt again):

  | prompt | P1 token steps | P1 pass | P2 token steps | P2 pass | misses per generated token, P1 steps / pass |
  |---|---|---|---|---|---|
  | 119 (pass forced) | 3.30 + 3.84 = 7.14 | 3.12 + 4.36 = 7.48 (+4.8 %) | 2.51 + 3.48 | 2.34 + 3.04 | 8.0 / 11.4 |
  | 150 | 3.61 + 3.48 = 7.09 | 3.21 + 3.52 = 6.73 (-5.1 %) | 2.88 + 2.95 | 2.41 + 2.37 | 5.6 / 6.4 |
  | 256 | 6.11 + 3.45 = 9.56 | 3.92 + 3.55 = 7.47 (-22 %) | 5.48 + 3.32 | 3.28 + 2.47 | 5.7 / 6.4 |

  So `--ingest-min 150` stands, narrowly: the crossover of a one-shot run is between 119 and 150 tokens once the generation
  that follows is counted — the cost the stage did not measure: after a pass the first 200 tokens see 0.7-3.4 more misses
  each (the slab shrink pushes RAM residents to the SSD), 0.04-0.5 s. (P2's gain is inflated: the same tokens are generated
  again.) The FIRST pass ever run with a new build on the machine took 9.70 s for 150 tokens instead of 3.16 s (the NVIDIA
  driver's on-disk JIT cache; once per build), on top of the per-process compilation the stage reported.
- *Unchanged where it must be.* `nc check --provider tier --ref build\e2_real.npz --tol 1e-3 --ram-gb 12` with the final
  binary: ALL PASS, packing off / on, 2.2e-06 / 2.5e-06 as before. The four reference conversations, previous binary
  (`s2_prev_nc.exe`) against the review's, 2-3 undisturbed runs per cell, at most 4.4 s of other CPU (`rs_summary.txt`):
  the same four hashes in all 20 runs; code1 59.90 -> 59.88, fr1 59.85 -> 59.73, story1 66.55 -> 66.47, math1 62.18 ->
  62.16 tokens/s, mean 62.12 -> 62.06: no cost. Prompts of 119 and 148 tokens before the last one: the previous binary's
  hashes (token steps).
- Suites on the final sources: t_s2radv 38 / 0, t_ingest 56 / 0, t_prefill 244 / 0, t_engine 168 / 0, t_kvadv (kv_tk8 + 40k
  dump) 6 / 0, t_tier real `--no-perf` ALL PASS. Not run: t_tier tiny (its scratch file lives in another stage's folder),
  t_server, t_gexpert, t_stream, t_linear, t_canon, t_gsamp (modules untouched by the stage and the review).
- *Remains.* The stage's open issues (1)-(7), with (6) partly closed above (3K logits; nothing at 16K / 64K against token
  steps), and: (8) with FP8 caches a prompt of 150 tokens or more continues on another, equally good, rounding path than the
  token path would (fp32 caches: the same tokens in the review's tests); only a canonical pexp removes that. (9) An
  ingestion refused AFTER the slab shrink (VRAM taken by another program meanwhile) leaves the grown-back slots to the
  12-per-token refill. (10) `--ingest-io` is not validated against itself (fewer buffers than requests in flight).

### Final step: thread placement, `serve --page`, start-up processor check, live statistics, texts (20 Dec)

Five separable changes; none of them changes a generated token (the four reference conversations give the same ids
with the thread placement on and off, and against the previous binary).

#### Thread placement

The CPU expert pool (`ek::Pool`, `src/cpu/expert_kernel.*`) used to pin the engine thread (the pool's worker 0, the
thread that runs `Engine::step`) to logical CPU 0 and helper k to the first logical CPU of physical core k. The engine
thread measured slower there (the likely reason, the GPU driver's interrupt work on logical CPU 0, was not measured). Now (`ek::Pool::Options::leave_first_core`, `nc --thread-placement on`, the
default):

- the usable cores are derived at start from the process affinity mask (`GetProcessAffinityMask`) and the physical-core
  topology (`GetLogicalProcessorInformationEx`, processor group 0): a core is usable when one of its logical CPUs is in
  the mask, and it is represented by the lowest such logical CPU; no CPU number is hard-coded;
- with 3 or more usable cores the first one is left to the system, the engine thread goes to the last one (on a hybrid
  processor the last one of the most performant efficiency class) and the helpers to the cores between (on a hybrid
  processor the more performant ones first), so `--threads`
  defaults to usable cores - 1; with 1 or 2 usable cores no core is left out;
- an explicit `--threads N` larger than the cores between is placed on the first core next, then on the second logical
  CPUs of the cores, then on the engine core's sibling, and wraps around beyond that;
- `--thread-placement off` restores the fixed placement exactly (engine thread on logical CPU 0, one thread per physical
  core by default). The load log prints the placement in one line (`cpu experts (<kernel>): ...`) and `run.json` echoes it.

`tests/t_placement.cpp` sets 11 process affinity masks on itself (all logical CPUs, 6 cores, one logical CPU per core as
with hyper-threading off, only second logical CPUs, the first logical CPU excluded, two cores, one core, one logical CPU,
one core that is not the first, scattered cores) and explicit thread counts from 1 to 2 x cores + 3: 244 checks (every
thread on one allowed logical CPU, the engine thread on the last usable core and really pinned there, the first core
free while the threads fit, helpers on distinct cores, the caller's mask restored). Hyper-threading switched off in the
firmware, a hybrid processor and more than 64 logical CPUs (processor groups) could not be tested on the development
machine (8-core Zen 5, 16 logical CPUs, one group).

Measured before the change with a probe build (engine thread on logical CPU 14, six helpers on logical CPUs 2-12, core 0
left free): -0.68 ms per token over the four reference conversations at a 17 GiB arena (-0.55 to -0.77), and, each on one
conversation, -0.70 with a two-thread background load, -1.1 at a 6 GiB arena, -0.68 with the process restricted to 6 cores
and -0.68 at the default arena; a helper fewer alone is worth -0.14 ms (noise). The gain is in host phases (GPU queueing and
routing), not in the CPU experts.

Paired series of the final binary against the previous one (500 tokens per conversation, the reference starting usage
file copied before every run, one engine at a time, the two passes in opposite orders, all 32 runs undisturbed: at most
2.8 CPU-seconds of other processes per run; generation rate = (generated tokens - 1) / generation time; "ms per token"
= 1000 / rate; "engine time per step" = the time breakdown's total, prompt steps included):

| 17 GiB arena | previous | this stage, placement on | this stage, placement off |
|---|---|---|---|
| code1 tokens/s | 60.02 / 60.09 | 62.30 / 62.56 | 60.14 / 60.04 |
| fr1 tokens/s | 59.68 / 60.09 | 62.29 / 62.18 | 59.92 / 59.82 |
| story1 tokens/s | 67.18 / 67.20 | 69.64 / 69.68 | 67.23 / 67.35 |
| math1 tokens/s | 62.54 / 62.61 | 65.27 / 65.32 | 62.73 / 62.63 |
| mean tokens/s | 62.43 | 64.91 (+4.0 %) | 62.48 |
| mean ms per generated token | 16.05 | 15.44 (-0.62) | 16.04 |
| mean engine time per step, ms | 16.73 | 16.09 (-0.64) | 16.71 |

| default arena (available RAM - 3 GB: 20.45-21.30 GiB) | previous | this stage |
|---|---|---|
| code1 tokens/s (arena GiB) | 65.74 (20.45) / 67.37 (21.22) | 69.78 (21.03) / 70.17 (21.22) |
| story1 tokens/s (arena GiB) | 72.93 (21.05) / 73.32 (21.30) | 75.65 (21.11) / 76.04 (21.29) |
| mean ms per generated token | 14.35 | 13.74 (-0.61) |

The first code1 pair at the default arena is confounded by a 0.58 GiB arena difference (the default arena follows the
RAM available at start); the second pair (equal arenas) gives -0.60 ms per generated token, story1 -0.54 / -0.50.
Every run gave the reference ids hashes (127858a998403ae7, 18987368ad747b4e, 807ddd7f8bb1604a, 0039b0ee6327c38d).

#### `nc serve --page FILE`

`ApiOptions::page_html`: the file is read once before the model is loaded (refused in one line when it is missing,
empty, larger than 4 MB or not valid UTF-8) and served at `GET /` (and `HEAD /`) with the headers and the content
security policy of the built-in page. The usage text contains the words `--page FILE`, which the easy-start script looks
for. `tests/t_server.cpp` checks the body byte for byte and every header against the built-in page's.

#### Start-up processor check

`src/common/cpucheck.cpp` is compiled for baseline x86-64 (the build's flags without `-march`, plus `-march=x86-64`;
an `#error` refuses any other compilation) and is the program's entry point: `nc.exe` is linked with
`-Wl,--entry=nc_cpucheck_entry`, which runs the check and then hands over to the C runtime's `mainCRTStartup`, before
the runtime initialises anything and before any static initialiser of code built with `-march` (a constructor of
priority 101 repeats the check for a build linked without the entry option). The list of instruction sets comes from
`src/common/cpufeat.cpp`, compiled with the build's own flags: the compiler's feature macros recorded as constant data.
Every instruction set the compiler may use on its own is checked with CPUID, and the operating system's support of the
AVX / AVX-512 registers with XGETBV; sets reachable only through intrinsics the engine does not use (AES, SHA, PCLMUL,
VAES, VPCLMULQDQ, RDRAND, VP2INTERSECT, ...) are not. On a miss `nc.exe` prints one line and exits with code 1: "this nc.exe
was built for AMD Zen 5 (-march=znver5); this CPU lacks ... Rebuild nc.exe with the default portable target ...", or
"This processor is not supported" when an x86-64-v3 set is missing (AVX2, FMA, BMI2, ...: the needs of the AVX2
fallback units, checked in every build). Since the AVX2 fallback, AVX-512 F / BW / VL / VBMI / VNNI are required
only by a build whose flags list them (`NC_MARCH = 'znver5'`); the default build (x86-64-v3) starts without them and
`src/common/cpudispatch.cpp` selects the kernel. `NC_CPUCHECK_TEST=lack:<set>[,<set>]`, `=noos`, `=noos512` and
`=report` simulate a missing set, missing operating-system support (AVX and AVX-512, or AVX-512 only), or print what
was checked and the kernel; `tests/t_cpucheck.cpp` (a static initialiser with the build's widest vectors) shows the
check's line first and nothing else on a simulated miss. Checked on the binary: the PE entry point is `nc_cpucheck_entry`, and the
check's object file contains no AVX or AVX-512 instruction. NOT tested: a real processor without these instruction sets.

#### Live statistics (`usage.engine`, `/health` `engine`)

`Usage::engine_json` and `ApiOptions::health_extra` (`src/server/api.*`): a JSON object after the standard usage fields
(JSON answer and final streamed chunk) and an `engine` member of `/health`; without them every answer is byte-identical
to before. `EngineGenerator` (`src/main.cpp`) fills `usage.engine` with `prompt_ms`, `generation_ms`, `tokens_per_second`
(exactly the `serve:` log line's), the tier counters of the generation loop (`expert_lookups`, `vram_hits`, `ram_hits`,
`ssd_loads` = misses + speculative reads waited for, `ssd_bytes_read`) and the current `experts_in_vram`, `experts_in_ram`,
`experts_total`, `vram_used_bytes`, `vram_total_bytes`, `ram_experts_bytes`; with `--provider direct` only the three
timings. `/health` reads a `LiveStats` block published by the engine thread after every generated token (one copy of
`Tiers::Stats`, relaxed atomic stores behind a sequence counter, so a reader sees one consistent publication and never
blocks the engine) and at the end of every answer (the only place `gpu::mem_free` is called). Verified against a real
server: `expert_lookups` = `vram_hits + ram_hits + ssd_loads` = 280 x (completion tokens - 1); the timings equal the log
line; the `/health` difference over an answer = 280 x (prompt steps + completion tokens - 1).

#### Texts

The program names itself ChonkStream in the first line of `nc help`, in the `serve:` banner (after the address, which
scripts wait for) and in the built-in page's title; the command stays `nc`. The usage text states the real `--threads`
default, the `serve` defaults (`--queue 4`, `--model-name mistral-5-nano`), the chat page at `GET /`, the base URL `/v1`
and `--quit-on-stdin` as the way scripts stop the server. Comments and the usage text no longer cite unpublished
material or development-stage labels. The comment of `EngineOptions` (`src/model/engine.h`) now says what is true:
`sched`, `fuse` and GPU sampling leave the results bit-identical, but `fuse_db` with 12-bit packing (the default of
run / bench / serve) changes the last bits of the logits and can change generated ids (the 300 generated ids of story1
differ between `--fuse-db on` and `off`).

#### Review of the final step

Independent checks of the five changes on the same machine, with the final sources rebuilt from scratch (33 units):

- *Results unchanged.* The four reference conversations give the reference ids hashes with the placement on and off
  and with the previous binary (44 runs). Teacher-forced logits of a 600-token sequence (rows 480-599, 126 MB of
  fp32) are byte-identical between the previous binary and this one with the placement on, off, `--threads` 1, 3, 4,
  5, 11 and 16, without and with 12-bit packing, and through the ingestion pass (15 runs, three distinct settings,
  one hash each). `nc check` on the real model prints the same error table as the previous binary, digit for digit,
  with packing off and on. A 120-token run gives the same ids under process affinity masks of 1, 2, 3 and 4 logical
  CPUs, a mask without logical CPU 0, four cores with one logical CPU each, and `--threads` 2, 8, 9 and 20.
- *Thread placement.* Paired series as above (two passes in opposite orders, all runs with less than 3.5
  CPU-seconds of other processes):

  | generation, ms per token (mean of 8 runs) | previous | placement on | placement off |
  |---|---|---|---|
  | 17 GiB arena, four conversations | 16.10 | 15.51 (-0.59; 8 pairs of 8 faster, -0.44 to -0.74) | 16.18 |
  | default arena (20.5-20.9 GiB), code1 and story1 (4 runs) | 14.52 | 13.87 (-0.48, -0.48, -0.59; -1.07 with a 0.29 GiB larger arena) | |

  Where the gain comes from (17 GiB, code1 / math1, one run each): the engine thread on logical CPU 14 with 7
  helpers, the first core included, 62.39 / 64.84 tokens/s, against 62.47 / 64.95 with 6 helpers; the engine thread
  on logical CPU 0 with 6 helpers 60.01 / 62.67, against 60.24 / 62.60 with 7. So the gain is the engine thread
  leaving logical CPU 0; one helper more or fewer changes nothing measurable. That logical CPU 0 is busy with the
  GPU driver's interrupts is the likely reason; it was not measured.
  Under a process affinity mask the thread masks of the running engine were read from outside
  (`NtQueryInformationThread`): the engine thread and every helper on one allowed logical CPU each, all other threads
  (I/O, server, tier manager) on the whole process mask, none outside it, in `run`, `bench`, `score` and `serve`.
  With one usable core the pool has no helper and the engine thread does the work alone (same ids). With the fixed
  placement (`--thread-placement off`) and a mask without logical CPU 0 the pinning fails, the load log says so, and
  the eight unpinned threads share the allowed CPUs: 5.8 tokens/s against 35.6 with the placement on (the previous
  binary: 5.9). An explicit `--threads` above the usable logical CPUs is accepted and slow (20 threads on 16 logical
  CPUs: 13.9 tokens/s against 37.5): the helpers spin while they wait. Two engines at once were not tried (they do not
  fit in the VRAM); both would compute the same placement, as with the fixed one.
- *Processor check.* In the linked executable the entry point is `nc_cpucheck_entry`, which calls the check and
  jumps to `mainCRTStartup`; the check's four functions contain no VEX / EVEX instruction and call only
  `GetEnvironmentVariableA`, `GetStdHandle`, `WriteFile` and `ExitProcess`; the only TLS callback of the image, which
  Windows runs before the entry point, is the C runtime's own. Simulated misses (one set, several, every set, the
  operating system's AVX-512 state) print one line on stderr, nothing on stdout, and exit with code 1; an unknown or
  over-long value of the test variable is ignored.
- *`--page`.* A missing file, a directory, an empty file, `NUL`, 4 MiB + 1 byte, Latin-1 and truncated UTF-8 are
  refused in one line before the model is loaded; 4 MiB exactly, a byte-order mark, a non-ASCII file name and relative
  paths are accepted. Against the real server: `GET /` returns the file's bytes (4 MiB too), also after the file was
  rewritten and deleted on disk; 34 requests (other paths, traversal attempts, methods, a foreign Host, malformed
  bodies) get the same status, headers and body with and without `--page`, and, but for the page's length and the
  `engine` member of `/health`, the same as from the previous binary. The easy-start relay tests pass against the
  engine with `--page` and through the relay.
- *Live statistics.* One answer of 4500 tokens while two threads read `/health` in a tight loop: 969,488 answers in
  63 s, every one self-consistent (`expert_lookups` = `vram_hits` + `ram_hits` + `ssd_loads`), no cumulative field
  ever lower than before, totals equal to the token counts and to 280 lookups per engine step; the answer ran at 72.5
  tokens/s. Cost of polling, same request twelve times (300 tokens, fixed seed, identical text): no polling 17.84 ms
  per token, one `/health` per second 17.96, a tight loop (12,000 per second) 18.00; without the first triple, whose
  unpolled run had fewer SSD loads, the differences are +0.01 and +0.07 ms.
- *Texts.* Corrected in this review: the fallback model folder of eight test programs was an absolute path of the
  development machine (now `<NC_CKPT not set>`: set `NC_CKPT`); development-stage tags that remained in test labels
  and comments; references in this document to material that is not part of the repository.

### Version 1.3.0: two tokens per step, graphs, supply of experts

What the users see is in `docs/HOW-IT-WORKS.md`, what each change gave in `docs/PERFORMANCE.md`. This section holds the
interfaces and the rules that later changes must keep.

#### Rules

- **No buffered handle on a checkpoint shard, anywhere in the process.** Use `Checkpoint::read_bytes`, or open the file with
  `FILE_FLAG_NO_BUFFERING`. One buffered read of 8 KB is enough to lose the rate of all later reads of that file (6.4 to
  about 4 GB/s), and closing the handle restores only part of it. An unbuffered read always costs a request to the SSD, so
  rows of the token embedding stay in memory (`EmbeddingRows`, `--emb-cache`).
- **Device memory goes through `alloc`, `try_alloc` or `vmm_commit`**, or is reported with `gpu::device_note(bytes)`: the
  ledger that the slab's floor relies on (`gpu/vram.h`) counts them, and the graphs by their kernels (`graph_bytes`). Room is judged with
  `vram_free()`, not `mem_free()`, outside the ingestion pass and borrowed VRAM.
- **A direct driver call that touches a stream needs `gpu::graph_cut()` first.** Code that unloads kernel modules calls
  `graphs_clear()`. At most `GraphTune::max_graphs` (384) graphs and `max_bytes` (64 MB) exist; the one not launched for longest makes room.
- **While gates are queued ahead (`EngineOptions::chain_gates`) nothing on the default stream may be waited for** except what
  comes before the first of them: they wait for the host. Copies into slots and turned matrices belong behind the last expert of a
  step (`Tiers::swap_promoted`, called while the card computes the head), and a kernel that a chain needs is compiled before the first gate is queued.
- **Whoever frees or unmaps the RAM arena calls `CpuExperts::warm_quiesce()` first** (`--warm`).
- **Kernels of the ingestion pass are listed in `prefill::load_kernels`**, or the first prompt of a process pays for them.
  `Engine::load_pass_kernels` starts the side thread; a thread that compiles calls `gpu::use_context()` first, and a
  function that keeps a kernel under a lock calls `gpu::side_wait()` before the lock. With an empty kernel cache the thread
  stops after 2 s (`gpu::SideRule`) and goes on once the engine has started: the start may need the same table of kernels.
  A prompt that arrives earlier ends the thread and compiles what it needs. The table of packed matrices has no lock: it
  is read on the engine's thread only (`gemm_mv_form`, before the side thread starts).

#### The speculation loop

`DraftGen` (`src/model/draftgen.*`) is the one loop for both heads; its contract (`next`, `pos`, `settle`) is
described in `draftgen.h`.

- **One state after the other.** A window still holds four states. A state comes from a step of its own, or it is the
  second token of the step before: then only its output head runs (`pair_keep_draft`). The two rows may lie in two
  windows; the checkpoint at the start of the second window is then the state the pair saved after its first token
  (the buffers change places, no copy).
- **The second token stays undecided** until the next step is wanted. Whoever feeds a token at that position keeps it
  (same token) or takes it back. `settle()`, a checkpoint that is loaded and a reset take it back.
- **Two kinds of errors, two depths.** A wrong guess of the MTP head is undone by `pair_drop` before anything depends
  on it. A wrong draft of the output head is found up to eight states later; its checkpoint also undoes every
  two-token step made since, with the MTP head's own cache (`forget`).
- **Without the draft of the output head** (`--draft-head off`, or during the 128 tokens after two wrong drafts) the
  same code runs with `step_pair` / `pair_keep`: nothing to certify, tokens one by one.
- No guess is made for the last token the caller accepts, and the end-of-text token never runs ahead.
- **Automatic part** (`MtpPolicy`). A guess runs when the time it is expected to save is positive:
  `p (one - kept) - (1 - p) dropped`, with p the share of right guesses of that confidence in this text (six classes,
  half forgotten after 64) and the running means of the host times of the three kinds of steps (the first times of a
  one-token step count more, so that the built-in expectation is soon forgotten; when every guess runs, one step in 33
  takes one token all the same, and its time stays known). After 64 guesses whose balance, with their own time, is
  negative: a pause of 128 tokens, then 256, .. 2,048; back to 128 after a stretch that paid. Every try starts with
  half of what was learned forgotten. The times are kept from one answer to the next.
- **What a one-token step costs where a guess runs.** At temperature 0 these steps are the unsure ones and load up to 3 more
  experts from the SSD, so every guess seemed to pay. `MtpPolicy::one` corrects their mean time by 0.6 ms per load of
  difference to the first token of the two-token steps (the tier manager counts the loads of the second token apart).
- `Engine::set_mtp(false)`: the steps cost what they cost without the head, which `nc abbench` uses for
  `--mtp-spec off` (the VRAM stays taken, so both sides of a comparison pay for it).

#### The MTP block as a draft head

| Part | Where |
|---|---|
| the block, its cache, the pairs, ingestion, the choice of the proposal | `src/model/mtpdraft.*` |
| its small kernels, routing on the GPU | `src/gpu/mtpg.*` |
| which experts stay in VRAM, best first | `src/model/mtpset.h` |
| engine: `mtp_draft`, `mtp_core_for_save`, `EngineOptions::mtp*` | `src/model/engine.*` |

```
const LogitCands* q = eng.mtp_draft(tok, delta);            // tok: sampled, not fed yet. Candidates for the token after it
MtpPick g = picker.pick(q, sampler);                        // sampler: as it is after drawing tok
if (g.conf >= gate) cands = eng.step_pair(tok, g.tok, delta);  // then pair_keep / pair_drop as below
else                cands = eng.step_cands(tok, delta);
```

- **Pairs.** The block reads pairs (token, final hidden state of the position before it). Its cache has one row per pair, and a
  row depends on nothing but its pair. A pair of a prompt or of an accepted guess therefore needs three matrix products, not the
  whole block; at most one such pair waits and is computed as a second row of the next draft. The engine does all of this:
  every step stores its final hidden states in a ring of 32, `pair_drop`, `ckpt_load`, `reset` and `restore_pos` take back what
  has to go. A caller only calls `mtp_draft`, or does not. Proposing for one token and feeding another is allowed.
- **Experts in 2 bits** (`src/gpu/mtpx.*`). The checkpoint's experts have 4 bits per weight (MXFP4). A draft need not
  be exact, so the block's own are coded again while loading: a sign bit, a magnitude bit (1 or 3 times the scale) and
  one scale byte per 32 columns (steps of an eighth of an octave, least squared error). The sign of a zero counts: the
  checkpoint keeps it, and with every zero taken as positive the right guesses fell from 0.64 to 0.62 on code and from
  0.49 to 0.43 on the story. `--mtp-bits 4` keeps the exact record.
- **Queued ahead.** After a one-token step and after a kept pair the next thing is a guess. Its 28 kernels take the
  host 0.19 ms to launch, so they are queued right behind the output head whose token they need (`Engine::mtp_arm_`):
  a gate kernel waits for a host-mapped doorbell and then copies the token's embedding (`mtp_gate`). `mtp_draft` rings
  it. After 4 ms the gate gives up; the draft is then dropped and made again without a gate. `mtp_cancel_` drops one
  that nobody asked for: every entry point that reads the GPU or changes the sequence calls it. The ranking has its
  own score row and scratch, because the output head's may be needed again.
- **On the GPU only.** The routing, the choice of the experts present and their weights are computed by a kernel
  (`mtp_route`), so a draft waits for the GPU once, at its end. Routed experts that are not in VRAM are left out of the sum; the
  weights of the others stay as if all ten were there.
- **Logits.** The 1-bit ranking of the output head, then the exact logits of the rows within the sampler's window plus
  2 of the best estimate. More than 4,096 of them: no proposal (1 to 2 % of the positions). A margin of 4 gave the
  same proposals and none at one position in seven.
- **Proposal and confidence** (`MtpPicker`). The random number of the next draw is already known, so the proposal is
  the token the sampler would draw from the head's distribution with that number. 32 repetitions with fixed noise on
  the logits vote; the winner is proposed, its share of the votes is the confidence. The candidates are always those
  of a window of at least 5.3 logits (`MtpPicker::window`), that of temperature 1 with min_p 0.005. At temperature 0
  the sampler's own window holds one candidate, all votes agreed and every guess ran; with the wider one the
  confidence separates as it does at temperature 1.
- **Window.** The block has no notion of distance, so a missing row only removes something to attend to. The cache is
  a fixed allocation of `mtp_window` rows; when it is full the older half goes. It never grows and takes no part in
  the hand-over of VRAM.
- **After an ingestion** the block's cache is complete at once: the pass computes the rows of the prompt from the
  final hidden states at the end of each segment, in its own buffers (`Request::on_hidden`; the last block of the pass
  is then computed to its end, which `skip_tail` leaves out otherwise). No measurable time (6.68 s against 6.87 s for
  3,375 tokens). Of a prompt longer than the window, the last three quarters of a window are kept.
- **After loading a session** the hidden state of the last position is not known: one step without a guess.
- `ready()`: guesses need every pair of the text so far, or at least 64 pairs.

#### Two tokens in one step

```
std::string why;
if (eng.pair_ready(&why)) {
    cands = eng.step_pair(t0, t1, delta);     // = step_cands(t0, delta), same bits; t1 runs along at the next position
    if (sample(cands) == t1) cands = eng.pair_keep(delta);      // = step_cands(t1, delta)
    else eng.pair_drop();                     // as if t1 had never been fed
}
```

- Exactly one of `pair_keep` / `pair_drop` must follow before anything else touches the engine; other steps, checkpoints and
  the access to the caches for a session save stop the program otherwise. `reset()` and `ckpt_load()` imply the drop.
- After `step_pair` the engine's position is one further, after `pair_keep` two. `fetch_logits()` gives the whole row of the
  token decided last.
- `step_pair_draft` / `pair_keep_draft` take the candidates from the draft of the output head and keep the hidden state in
  a slot of a window, as `step_draft` does. `ckpt_save` while the second token is undecided: the state before that token.
- Requirements (`pair_ready`): schedule D, rank-order sum, no trace, no route hook (`--route-log`), no internals
  recording (`set_record`), no `time_attn`, a provider with `max_rows() >= 2` (the tier manager with
  `TierOptions::max_rows = 2`), two free positions.

##### Beside `step_rows` (`--lookup`)

The engine has two passes over several tokens. `step_rows` (`engine_rows.inl`) takes up to four and runs the mixer,
the experts and the sums of every row in launches of their own; `step_pair` takes two and has kernels for both rows at
once. They share the step buffers (`EngineOptions::step_rows()` rows of each), the hidden state the output head reads
(`Impl::hcur`), the read requests and RAM slots kept for the misses of a step (`Tiers`, `step_k`) and the ranked
positions of the provider (row * k + i). They do not run in one engine at the same time: the MTP head follows single
steps and pairs only, and `step_rows` stops the program while it is in use.

`--gpu-ahead` works in both. In a step with two tokens the gate of `moe_sum_rmsnorm_pair` reads the next weights into
the L2 while it waits, as the gate for one token does.

##### Why every row has the bits of a step of its own

| Part | Two rows |
|---|---|
| dense products, feed-forward layers, norms, residual streams | the existing kernels with a batch of two: a row never sees the other |
| mixer (`gdp_step_pair`) | the one-row kernel's source with two tokens in order; it also writes the state after the first token to a second buffer |
| attention (`attn_step`) | the context is split into blocks whose size depends on its length (changes at 512, 1,024 and 1,536 tokens) and the split decides the order of the sums. A batch whose rows need different splits now runs row by row: at most three positions of a conversation. Crossing into the sparse regime at 2,048 needs nothing: a row at the limit goes through the sparse path with all its rows, the same operations |
| GPU experts (`experts_run_y_pair`) | one list for both rows; a record both rows use is read and decoded once |
| CPU experts (`evaluate_pair_start`) | one pool call for both rows; a task of an expert both rows use runs twice on the same thread, the second time from its cache |
| routed sum and doorbell (`moe_sum_rmsnorm_pair`) | both rows behind one gate; a gate that gives up repeats both |
| output head | per row, the second one only when its token is kept |

Before the change of `attn_step`, a pair at 512, 1,024 or 1,536 tokens gave the first row other bits than a single step (seen in
the test with the rule switched off), and everything after it differed.

##### Taking the second token back

The mixer states after the first token are copied back (30 MB, one launch, about 0.05 ms), the attention caches only
get shorter, the random generator and the sampler were never involved. In the tier manager the uses counted for the
second row (totals, conversations, both decayed counters) are restored to the values before; the experts it loaded
stay in memory. When the token is kept, the decay clock advances by a token; its uses were then counted one token
early, so the decayed counters differ slightly from those of single steps (placement only).

A two-row step can miss up to 20 experts: `max_rows = 2` adds ten staging buffers (33 MB of RAM). VRAM: 34 MB.

#### Measuring the pairs

`nc run --pair-probe FILE` runs with two tokens per step and takes every second token from FILE (token ids of an
earlier run, separated by spaces or commas). `--pair-wrong N` replaces every N-th of them by another id,
`--pair-single N` takes one token in every N-th step. The generated tokens are the same as without it. The times per
kind of step and a line fit of time against SSD misses are printed at the end. The draft of the output head is not
used in such a run. On the real model, `--mtp-fault N` together with `--draft-fault MODE[:N]` forces both kinds of
errors, as options or in the configurations of `nc abbench`, which also takes `--mtp-spec`, `--mtp-gate` and
`--mtp-policy` per configuration when it is started with `--mtp-spec on`.

At 17 GiB (code, one run each) a second row costs 3.1 to 3.8 ms without misses, and a miss 0.5 to 0.7 ms in both kinds of
steps. The first expert matrix is read at 285 GB/s for two rows instead of 428: that kernel is limited by its arithmetic.

#### The mixer matrices at 11.37 bits (`src/gpu/mix11.*`)

The exponent distance of a weight takes 3 bits instead of 4; larger ones go to a pool of the row group. Passes of three and
four rows (`--lookup 2` and `3`) are slower in this form (+16 and +80 us per product), so the engine keeps the 12-bit rows
there. The ingestion pass still works on 12-bit rows: each matrix is opened once per block and segment into one buffer of
87 MB (7 ms per segment). A direct decoder would need, per row and per group of 1,024 columns, one full warp with one lane
per 32-column block: `load11()` and `deltas()` give each lane its block's distances as nibbles and its exponent, exactly
what the 12-bit rows hold, but the place of a block's escapes in the pool depends on all blocks before it in the group.

#### Ingestion: products, supply, refill

- **Dense products** (`src/gpu/gemm.cpp`, the bound is explained next to `GEMX_SRC`). `gpu::gemm_mv_weights(memory, bytes)`
  lends the memory for decoded weights; `gemm_mv_forget()` and `gemm_mv_forget_at()` drop decoded copies when a matrix takes
  the address of another. `prefill::Options::mv_decode_min` (8,192) is the smallest request that uses it, 0 = never. Test:
  `t_gemm --mv-wide`, on both sides of the bound; rates: `t_gemm --bench-mv`.
- **Early router.** `gpu::pexp_margins` reduces a micro-batch of router outputs to one number per expert: how close it came to
  being chosen. The fifth value of `--ingest-ahead` is the length below which it runs.
- **One-step conversion** (`cx::`, AVX-512) of a compact record into checkpoint bytes, and a vector form of the encoder
  (`cx::encode`, 0.13 ms per record instead of 0.44). The conversion and the unbuffered reads pay only together: faster reads
  slowed the old conversion from 1.9 to 2.8 ms per record.
- **Kept experts** (`--ingest-retain`). A third of the reader's buffers (16 of 48) may wait for the encoding, two thirds from
  8,192 tokens on. At 4K two thirds keep more experts but delay the first token by 0.05 s.
- **Routed experts of the pass** keep the second matrix by columns too (`PexpTune::flip_rows`, internal). The gain follows
  the share of non-zero activations: 12 % on a short text, 18 % on a very long one, none at about 30 %.
- **A segment is cut into equal parts of at most 21,846 tokens** (`Options::pexp_chunk`), for up to 420 MB more VRAM
  in the pass.
- **`nc abbench`** takes prompts given as token ids (a file that ends in `.ids`).

Reading a prompt in pieces leaves the same state, byte for byte (53 MB, a 4,113-token prompt in up to four pieces, also with a
last piece of one token). The wait after the last piece, at 17 GiB: 0.27 s for 1 token, 0.54 for 16, 0.82 for 32, 1.36 for 64,
1.81 for 128, 2.27 for 256, against 4.2 for the whole prompt. Nothing was built on it.

#### Tried and left out

- The router product that raises the host's flag itself: 5 to 7 us later with the read-ahead that the copy carries.
- The shared expert and the GPU experts of a block at the same time: 1 to 2 us per block saved.
- Refilling the VRAM while the last two blocks of the pass run: the copies do not start while the pass keeps the GPU busy.
- Converting the experts on the GPU during the pass: 0.12 s at 4K for 320 MB of VRAM; the SSD then gives 5.7 to 5.8 GB/s
  instead of 6.0.
- 96 buffers of 2 records, 24 reads in flight, 64 SSD experts read ahead instead of 24, embedding rows read first.
- For the MTP block: a ranking on half of the columns (13 to 75 of 500 positions more without a guess), one bit per weight
  with all 512 experts (as good as 256 at 2 bits for 10 % more room), a gate of 0.4 or 0.6, giving up the second token inside
  a step that loads much.

## 3. Numerics

The engine computes in **fp32 with exactly decoded weights**: raw BF16 values; `W_eff = s * RNE_E4M3(clamp(W/s, +-448))`
for tensors with a `qscale_weight`; MXFP4 codes x E8M0 scales for experts. It does **not** reproduce the reference's
BF16 rounding of intermediates nor its dynamic FP8 activation quantisation (same choice as the llama.cpp port; the fork's
own Hopper path also runs unquantised activations — spec 05 §5.1). Attention caches: `nc run|bench` default to FP8 K / V /
indexer-key caches + FP8 indexer query with progressive reservation (Mistral's serving mode, spec 04 FP8 section; 648
instead of 2560 bytes per token and attention block; `--kv fp32|fp8 --iq fp32|fp8 --ctx N`, default window 262,144);
`nc check` defaults to fp32 like `ref/ncref.py` (`--kv fp8` dumps exist). VRAM for growing caches is taken from the expert
slab (Engine::handover -> Tiers::shrink_vram -> gpu::slab_shrink); 1 GB of VRAM is always left to the desktop
(`--vram-reserve-mb`, also the growth headroom). Correctness is judged against `ref/ncref.py`, which makes the same choices.
FP8 caches make the model chaotic at the 1e-6 level (an element within the fp32 error of an E4M3 rounding boundary
flips by one FP8 step): ncref itself, perturbed by 1e-6, moves attention outputs by up to 4e-2 and logits by up to 1e-2
on the real model. An FP8 check is therefore done in two steps (review of 18 Dec; figures for `build\kv_real8.npz`, 53 rows):
1. `nc check --ref <fp8 dump> --kv fp8 --iq fp8` at the DEFAULT tolerance (2e-4): everything must match up to a FIRST
   DIVERGENCE at an attention output "b{b}.o" (real model: tokens 0-13 of all 40 blocks match), and
   `tools/fp8_flip.py <ckpt> <dump> b T i <engine value>` must show that this divergence is ONE cache element that sits
   on a rounding boundary (real model: V row 14 index 41 of block 32, value/scale 3.87500023 against the boundary 3.875;
   the flipped reference reproduces the engine's value to 1e-8). Anything else is a real difference.
2. `nc check ... --tol 5e-2 --tol-logits 2e-3 --explained-ties` over the whole dump: the flips move single intermediates
   by up to a few 1e-2 (hence 5e-2: this gate alone does NOT tell FP8 caches from fp32 caches, whose difference is of the
   same size), so the verdict rests on the final logits (2e-3 array / l2; measured 5e-5 .. 7.4e-4 in the runs of 18 Dec; the
   engine in the wrong cache mode fails at token 0) and on the routing: a difference of expert ids counts as a near-tie
   when the reference-key gap is at most twice the engine's key error on those experts and that error is at most 1e-3
   (measured 1e-5 .. 2.5e-4; wrong cache mode: 2e-3). Near-ties are followed in the traced pass AND in the two untraced
   passes (the route hook is host code, the schedule stays the normal one): unfollowed, one near-tie at the rank-10
   boundary puts another expert into the set and moves the logits of that token by ~1e-2 (0.19 logit units seen), which
   made this check fail in 2 of 4 runs before the untraced passes followed them.
Beyond a few hundred tokens the flips accumulate (full depth, 2,169 tokens: logits differ by 0.4 between ncref and
ncref perturbed by 1e-6), so long FP8 sequences can only be compared over the first attention blocks (`--max-blocks 8`).

**12-bit packing of the BF16 weights** (`--pack12 on|off`, `src/gpu/linear.h`; default ON for `nc run` / `nc bench`
since the packing step, OFF for `nc check` / `nc logits`; a non-empty environment variable `NC_PACK12=0|1` overrides the
command's default, `--pack12` overrides both). Lossless: the 121 BF16 matrices of >= 2^20 weights are stored as 12-bit
codes plus an exception table (0.0085 % of the weights) and every weight is verified bit-identical after the upload.
But NOT bit-identical in its results: a row that carries an exception weight is summed in a different fp32 order (the
exception is added after the packed part), so two runs with and without packing differ in the last bit of some
outputs and can diverge at near-ties (routing, sampling). `nc check --provider tier --ref build\e2_real.npz --tol 1e-3`
passes in both modes (the packing step final binary, `build\c1\c1_final_check_pack_off.log` / `_on.log`: final-logits array error
over the 53 traced rows 1.89e-6 off / 1.58e-6 on, untraced 1.87e-6 / 1.55e-6; routing: 0 near-ties, 0 mismatches).

**Routed experts (canonical-sum step).** With the rank-order sum (default) every routed expert is evaluated in the canonical arithmetic of
`src/cpu/canon.h` on the CPU and on the GPU alike (the latent input quantised per block of 32 to 22-23 bits with a
power-of-two step, exact integer W1 sums, fixed fp32 chains, the activation polynomial of `ek::act_ps`), and z is summed
in the router's order like `ref/ncref.py`. The result is the same bits whatever the placement (section 2 "Canonical-sum step").

## 4. Repository layout

```
env.ps1, build.ps1         toolchain variables; the build script (& .\build.ps1 list) and the input recipes (tests\make_inputs.ps1)
docs/spec/*.md             model specification extracted from the reference implementations (authoritative for math)
docs/ckpt_inventory.txt    tensor inventory of the real checkpoint
ref/                       numpy golden model + tiny synthetic checkpoint generator
src/common/base.h          number formats (bf16, e4m3, e8m0, mxfp4), activation, timer, die()       [done]
src/gpu/cuda.h, cuda.cpp   CUDA driver API + NVRTC loader, alloc/upload/download/launch             [done]
src/load/                  JSON, safetensors checkpoint reader, ModelConfig, host-side dense tensors
src/tok/                   Tekken tokenizer + chat template
src/gpu/linear.*           mat-vec kernels (FP8 block-scaled, BF16), FFN, residual read/write, RMSNorm
src/gpu/gdp.*              GDP linear-attention step
src/gpu/attn.*             MQA attention + indexer, KV caches
src/gpu/expert.*           MXFP4 routed experts resident in VRAM
src/cpu/                   AVX-512 MXFP4 expert kernel + worker pool
src/tier/                  expert tier manager (VRAM slab, RAM arena, SSD reads, usage statistics)
src/expfile/               (expert-file step) the derived expert-record file data\experts.ncx: format, reader, writer (docs/EXPFILE.md)
src/model/                 forward orchestration, sampler, generation loop
src/main.cpp               CLI
tests/t_<module>.cpp       one self-checking executable per module: prints "ALL: PASS" and returns 0
```

Rules for every module:
- C++20, clang (MinGW-w64/UCRT), Windows only. No third-party libraries. `namespace nc` (`nc::gpu` for GPU code).
- Build with `. .\env.ps1; & .\build.ps1 t_x` (outputs to `build\`); a program is one main source file, its other sources follow from its `#include` lines.
- Dimensions come from `ModelConfig`; nothing is hard-coded to Nano except clearly marked fast paths that fall back to
  a generic implementation for other sizes (the tiny synthetic checkpoint must run through the whole engine).
- CUDA kernels are C++ source strings compiled with `gpu::compile` (NVRTC); pass sizes as `-D` defines or arguments.
  Device data is fp32 unless stated. Launches are asynchronous; a module never calls `gpu::sync()` in its hot path.
- Batch convention: `B` consecutive tokens of one sequence, `1 <= B <= NC_MAX_B = 4`, rows contiguous `[B][n]`.
- Every optimised kernel is tested against a straightforward scalar implementation of the spec on random data.
- `die()` with a precise message on any unexpected input; never continue silently.

## 5. Module interfaces

### 5.1 `src/load` — checkpoint access (host)

```cpp
// json.h : minimal DOM (objects, arrays, strings with escapes, numbers, bool, null). Must parse a 33 MB file in < 1 s.
struct Json { ... is_object()/is_array()/..., const Json* find(key), const Json& at(key|index), size(),
              as_string(), as_double(), as_i64(), as_bool(); static Json parse(const char* p, size_t n); static Json parse_file(path); };

// config.h
struct BlockSpec { char mixer;      // 'M' (GDP) or '*' (attention)
                   char ffn;        // 0, '-' (dense) or 'E' (MoE)
                   int mixer_slot, ffn_slot;      // indices in the 72-symbol pattern (ffn_slot = -1 if none)
                   int gdp_ord, att_ord, moe_ord; // ordinal among blocks of that kind, -1 if not applicable
};
struct ModelConfig {
    int dim, vocab, n_slots, n_blocks, n_streams;  f32 norm_eps, max_forget, act_clamp;
    std::vector<BlockSpec> blocks;
    int ffn_hidden;                                                    // dense FFN width (12288)
    int gdp_heads, gdp_dk, gdp_dv, gdp_r, gdp_conv;                    // 24, 128, 64, 3, 4
    int att_heads, att_head_dim;                                       // 16, 256 (one shared K/V head of att_head_dim)
    int idx_heads, idx_dim, idx_topk;  f32 idx_eps;                    // 4, 128, 2048, 1e-6
    int n_experts, top_k, latent, exp_hidden, shared_hidden;  f32 routed_scale;  bool bias_in_score_space;
    bool has_mtp;
    static ModelConfig from_params(const Json& params);                // validates everything the engine relies on
};

// ckpt.h
enum class DType { BF16, F32, U8, OTHER };
struct TensorInfo { std::string name; DType dtype; std::vector<i64> shape; int shard; u64 offset; u64 nbytes; };   // offset = absolute file offset of the data
struct Checkpoint {
    static Checkpoint open(const std::string& dir);          // params.json + every *.safetensors header in dir
    ModelConfig cfg;  Json params;
    bool has(const std::string& name) const;
    const TensorInfo& get(const std::string& name) const;    // dies if missing
    const std::string& shard_path(int shard) const;
    void read(const TensorInfo& t, void* dst) const;         // whole tensor, thread-safe positional read
    void read_bytes(int shard, u64 offset, u64 n, void* dst) const;
    std::vector<f32> read_f32(const std::string& name) const;            // BF16 or F32 -> fp32
    std::string slot_name(int slot, const char* leaf) const;             // "layers.<slot>.<leaf>"
};

// dense.h : engine-ready host tensors
enum class MatKind { BF16, FP8 };
struct HostMat { MatKind kind; int rows, cols; std::vector<u8> w;   // BF16: rows*cols*2 bytes LE ; FP8: rows*cols E4M3 bytes
                 std::vector<u8> s; };                               // FP8 only: rows*(cols/32) E8M0 bytes
HostMat load_linear(const Checkpoint&, const std::string& weight_name);  // FP8 iff "<base>.qscale_weight" exists (verifies power-of-two scales)
HostMat concat_rows(const std::vector<const HostMat*>&);                 // same kind and cols
struct ConnConst { f32 r[3], w[3], rho[3]; };                            // sigmoid(read), 2*sigmoid(write), 1-max_forget*sigmoid(-retention)
struct GdpHost { HostMat wqkvg;      // rows q | k | v | gate   (checkpoint row order kept inside each part)
                 HostMat wdb;        // rows decay(H) | beta(H*R), BF16
                 HostMat wo;
                 std::vector<f32> conv;      // [C][4], channels q | k | v, tap 3 multiplies the current token
                 std::vector<f32> negA, dt_bias, onorm; };            // negA = -exp(A_log)
struct AttHost { HostMat wqkv;       // rows q (heads*head_dim) | k | v
                 HostMat wo, idx_wq; // idx_wq = indexer.wq_b
                 HostMat idx_wkw;    // rows indexer.wk (idx_dim) | indexer.weights_proj (idx_heads), BF16
                 std::vector<f32> qn_w, qn_b, kn_w, kn_b; };
struct FfnHost { HostMat w1, w2; };
struct MoeHost { HostMat gate_down;  // rows gate (n_experts) | routed_expert_down_proj (latent), BF16
                 HostMat up, sw1, sw2;
                 std::vector<f32> rbias, lnorm; };
struct ExpertLoc { int shard; u64 offset; };     // start of the 4 contiguous tensors of one expert (verified, else die)
struct BlockHost { BlockSpec spec; ConnConst c_mix, c_ffn; f32 r_sc[3];
                   std::vector<f32> g_mix, g_ffn, g_sc;            // RMSNorm gains
                   GdpHost gdp; AttHost att; FfnHost ffn; MoeHost moe; };   // only the parts the block has are filled
BlockHost load_block(const Checkpoint&, int block);                 // one block at a time: keep peak host memory low
struct HeadHost { f32 r_out[3]; std::vector<f32> g_out; HostMat out; };
HeadHost load_head(const Checkpoint&);
std::vector<ExpertLoc> expert_locs(const Checkpoint&, int moe_ord); // 512 entries; moe_ord == n_moe_blocks selects the MTP block
size_t expert_bytes(const ModelConfig&);                            // 3,342,336 for Nano
void read_embedding(const Checkpoint&, int token, f32* dst);        // one row of tok_embeddings, BF16 -> fp32
```

### 5.2 `src/gpu/linear` — dense kernels

```cpp
namespace nc::gpu {
struct Mat { MatKind kind; int rows, cols; dptr w, s; };
Mat  mat_upload(const HostMat&);
void mat_release(Mat&);
void mv(const Mat& W, dptr x, dptr y, int B);                 // y[b][r] = sum_c W[r][c] x[b][c]
void act(dptr v, int n, f32 clamp);                           // in place: relu(clamp*tanh(v/clamp))^2
void ffn(const Mat& W1, const Mat& W2, dptr x, dptr tmp, dptr y, int B, f32 clamp);   // y = W2 act(W1 x)
struct Read { f32 r[3]; dptr gain; dptr out; };               // out[B][H] = RMSNorm(sum_s r[s] S[b][s]) * gain
// One pass over the streams S[B][3][H]: optional write S[s] = rho[s]*S[s] + w[s]*(u [+ u2]), then n_reads (0..2) reads.
void residual(dptr S, int B, int H, dptr u, dptr u2, const f32* w, const f32* rho, const Read* reads, int n_reads, f32 eps);
void streams_init(dptr S, dptr e, int B, int H);              // S[b][s] = e[b] for the 3 streams
void rmsnorm(dptr x, dptr gain, dptr y, int B, int n, f32 eps);
void axpy2(dptr a, dptr b, dptr y, int n);                    // y = a + b
}
```

### 5.3 `src/gpu/gdp`, `src/gpu/attn` — mixers (state lives on the GPU)

These modules own everything *between* the projections; the engine runs the projections with `gpu::mv` (so the mixer
modules do not depend on `linear`):

```
GDP block :  qkvg = mv(wqkvg, x) ; db = mv(wdb, x) ; y = gdp_step(qkvg, db) ; out = mv(wo, y)
attention :  qkv = mv(wqkv, x) ; ikw = mv(idx_wkw, x) ; [iq = mv(idx_wq, layernorm(x))] ; o = attn_step(qkv, ikw, iq) ; out = mv(wo, o)
```

```cpp
namespace nc::gpu {
struct GdpCore;
GdpCore* gdp_create(const ModelConfig&, const std::vector<f32>& conv, const std::vector<f32>& negA,
                    const std::vector<f32>& dt_bias, const std::vector<f32>& onorm);
// qkvg[B][C + H*dv]  : raw projections, channels q | k | v (C = H*dk + H*R*dk + H*R*dv) then the output-gate logits
// db[B][H + H*R]     : decay logits | beta logits
// y[B][H*dv]         : gated, group-normed read (the input of wo)
// Applies conv+SiLU, gates, L2 norms, the R delta-rule updates and the read for B consecutive tokens, in order
// (spec 03 §4.2-4.6); updates the conv history and the state S.
void gdp_step(GdpCore*, dptr qkvg, dptr db, dptr y, int B);
void gdp_reset(GdpCore*);                                     // zero state and history

struct AttCore;
AttCore* attn_create(const ModelConfig&, const std::vector<f32>& qn_w, const std::vector<f32>& qn_b,
                     const std::vector<f32>& kn_w, const std::vector<f32>& kn_b, int max_ctx);
void layernorm(dptr x, dptr w, dptr b, dptr y, int B, int n, f32 eps);   // true LayerNorm (mean-centred, bias)
dptr attn_qn_w(AttCore*);  dptr attn_qn_b(AttCore*);                      // device copies of the indexer query norm
// qkv[B][heads*hd + 2*hd] : q (head-major) | k | v          ikw[B][idx_dim + idx_heads] : indexer key proj | head weights
// iq[B][idx_heads*idx_dim] : indexer queries, may be 0 while the context is <= idx_topk (dense regime)
// o[B][heads*hd]           : attention output (the input of wo)
// Appends the B rows at positions pos0..pos0+B-1 (K, V and the k_norm'ed indexer key), then attends causally (spec 04).
void attn_step(AttCore*, dptr qkv, dptr ikw, dptr iq, dptr o, int B, int pos0);
void attn_reset(AttCore*);
int  attn_len(AttCore*);
void attn_truncate(AttCore*, int len);                        // drop rows >= len (rollback)
}
```
Attention must be exact in the dense regime (context <= `idx_topk`) and must store the indexer keys of every token; the
sparse top-k regime beyond that is required too but may be less optimised.

### 5.4 `src/gpu/expert` — routed experts resident in VRAM

```cpp
namespace nc::gpu {
struct ExpertSlab;  ExpertSlab* slab_create(const ModelConfig&, int n_slots);
void slab_upload(ExpertSlab*, int slot, const u8* canonical_record);     // 3,342,336 bytes for Nano
// z[b][latent] = sum_k weight[b][k] * W2_k act(W1_k r[b]) over the n[b] pairs given for row b (slots/weights uploaded by the call)
void experts_run(ExpertSlab*, dptr r, dptr z, int B, const int* n, const int* slots, const f32* weights, f32 clamp);
// (canonical-sum step) Y[rows[p]] = W2_p act(W1_p r), unweighted, canonical arithmetic (src/cpu/canon.h), B = 1
void experts_run_y(ExpertSlab*, dptr r, dptr Y, int n, const int* slots, const int* rows, f32 clamp);
int  slab_grow(ExpertSlab*, int n_slots, size_t min_free);   // (canonical-sum step) chunks appended, numbering kept; returns slots added
}
// src/gpu/small.h (canonical-sum step): z = sum_k w_k Y_k in rank order (rows from yg or host-mapped yc by mask) + the latent RMSNorm
void moe_sum_rmsnorm(dptr yg, dptr yc, u32 gpu_mask, const f32* w, int k, dptr gain, dptr z_out, dptr y, int n, f32 eps);
```

### 5.5 `src/cpu`, `src/tier` — CPU experts and tiering (written once the CPU kernel was final)

### 5.6 `ref/` — golden model

`ref/ncref.py` implements `docs/spec` literally in numpy fp32 (section 3 numerics), reading the native checkpoint with
lazy loading so that it also runs a few tokens of the **real** model. `ref/make_tiny.py` writes a tiny random checkpoint
with the real tensor names/dtypes/companions. The engine is correct when it matches `ncref.py` on the tiny checkpoint
(all intermediates) and on the real checkpoint (logits of a short prompt).
