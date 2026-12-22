# Optimisation lane: notes for the documents

One section per change. Each says what it does, why it is exact, what was measured and whether it is the default.

## Kernel probe (measurement only, stage 1)

What: with the environment variable `NC_KPROBE=1` set when the engine starts, every GPU kernel launch is bracketed by
two timing events on its stream. At exit the engine prints to stderr one line per kernel entry point (lines start with
`kprobe:`): calls, total and mean GPU time, the longest call, the bytes of weights the kernel reads per call (matrix-vector
products, the single-launch feed-forward layers and the GPU experts; 0 where not counted) and the resulting bandwidth.

Exact how: the probe only records events around launches that happen anyway; no kernel, argument or stream order changes.
Without the variable nothing is recorded. Checked once on the real model: the generated ids of a 500-token reference run
are unchanged (hash `127858a998403ae7`), and a 200-token run with the probe on gives the same first 200 ids.

Cost: the host side is slower while it is on (about 2.5 ms more per token: 57.9 against 67.6 tokens/s at 17 GiB), and
each kernel's time includes a few microseconds of launch overhead (the shortest kernels show 3.8 us). Use it to compare
kernels with each other and with the memory bandwidth, not to time a whole token. With `--bell on` (the default) the
gate kernels include the time they wait for the CPU; run it with `--bell off`.

Use:

```powershell
$env:NC_KPROBE = '1'; nc run --prompt-file question.txt --max-tokens 200 --bell off 2> probe.txt; Remove-Item Env:NC_KPROBE
```

Default: off (a measurement switch, no command-line option).

## Stage 1 measurements (no behaviour change)

These numbers decide which of the planned optimisations are built. All on the official checkpoint and expert files,
17 GiB arena unless stated.

- Cost of one SSD miss: 0.89 ms per miss at 21 GiB and 0.74 ms at 17 GiB (per-token time against misses per token,
  over earlier benchmark runs whose arenas differ by one or five GiB). The engine's own counters: a read takes 0.79 to
  0.94 ms, of which 0.50 to 0.57 ms is waited for.
- GPU chain before the routing (kernel probe): the packed matrix-vector products reach 624 GB/s, the shared-expert
  feed-forward 585 GB/s, the GPU experts 447 to 480 GB/s, the dense feed-forward layers 863 GB/s and the output head's
  coarse pass 843 GB/s. Summed over the chain, the kernels take 1.9 to 3.2 ms per token more than their bytes need at
  850 GB/s; about 0.66 ms of it is in one-block residual and norm kernels.
- Ingestion of a 4,096-token prompt: 6.53 to 6.56 s at 21 GiB, of which the GPU waits 2.2 s for SSD reads; 7.39 s at
  17 GiB (3.0 s waiting). Shrinking the expert slab before the pass and refilling it after take 0.32 s each, both
  before the first token. At 16K and 64K the reads are hidden.
- Expert records: the 4-bit codes carry 3.89 bits each (11.66 bits per group of three), so lossless entropy coding
  would save under 3 %. The output head is already stored packed.

## Stage 2: SSD reads and expert placement

All numbers: official checkpoint and expert files, `--ram-gb 17`, 1,024 MB VRAM reserve, 500 generated tokens, paired
runs of `nc abbench` on one loaded engine unless stated. "Clean" pairs are those abbench did not mark as disturbed by
other programs. A negative difference is faster. None of these options changes a token: every configuration below gave the
reference ids of its conversation (`127858a998403ae7`, `18987368ad747b4e`, `807ddd7f8bb1604a`, `0039b0ee6327c38d`), and
with the final defaults the teacher-forced logits (rows 480 to 599 of a 600-token text) are byte-identical to the previous
build. They decide where an expert is held and when its bytes are read, never what is computed.

| Option | Difference, ms per token | Pairs | Default |
|---|---|---|---|
| `--promote-margin 10` (was 3) | median -0.36 (-0.45 to -0.07) | 9 clean, all negative; 10 of 15 disturbed ones | **on (10)** |
| `--promote-stream on --promote-tail on` | mean -0.14 (-0.36 to -0.05) | 5 clean, all negative; 13 of 15 disturbed ones | **on** |
| `--ingest-heat auto` (was legacy) | after 64K: +2.2 tokens/s; after 16K: +0.9 | 2 and 2, separate runs, 3 of 4 faster | **auto** |
| `--emb-cache 5120` | about -0.03 | 10 clean, 7 negative | 0 (off) |
| `--ram-classes 3` | under 0.05 (see below) | separate processes | 1 (off) |
| `--lookahead-wrap on` | -0.03 | 8 clean, 5 negative | off |
| `--lookahead-split on` | +0.08 | 4 disturbed, all positive | off |
| lookahead always on, split, one more block ahead, 16 experts | +2.2 | 3 clean, all positive | off |
| `--pf-prio low` | +4.2 | 3 clean, all positive | normal |
| `--miss-io ring` | -0.01 | 4 clean, 2 negative | port |
| `--demote ram` | +0.21 (margin 3) | 3 pairs | off |

### Stricter promotions: `--promote-margin 10`

An expert moves from RAM to VRAM when its heat exceeds 1.5 times that of the coldest VRAM expert plus a margin. With the
old margin of 3 many promotions swapped experts of nearly equal use, and the expert pushed out of VRAM returns to the SSD:
some of those swaps came back as misses. With 10, misses per token fall (3.33 to 2.98, 5.36 to 5.10, 5.35 to 5.31, 4.83 to
4.70 on the four conversations), and so does the wait for the router. After a 64K prompt it is not slower: 62.9 and 63.6
tokens/s against 54.7 and 63.1 with 3 (257 tokens, order 3, 10, 10, 3), although fewer requests hit the VRAM (55 against
58 %). Not measured: a conversation that changes subject half-way. `--promote-margin 3` restores the previous behaviour.

### Promotions off the critical path: `--promote-stream`, `--promote-tail`

Before, a promotion was prepared at the end of the token and its copy went on the engine's main GPU stream, in front of the
first kernels of the next token. Now the preparation runs while the GPU computes the output head (tail) and the copy goes on
a stream of its own (stream). The expert stays a RAM resident until the host has seen the copy finish, and only then moves
to its VRAM slot, so no kernel can read a slot that is still being written.

### Heat after a long prompt: `--ingest-heat auto`

`auto` uses the `mix` weighting (`--ingest-heat-alpha`, 0.75) after prompts of at least `--ingest-heat-tokens` tokens
(default 16,384) and `legacy` after shorter ones; with a RAM arena below 19 GiB it uses `mix` after every prompt, because
there `mix` was faster after 4K prompts too. Measured at 17 GiB, 257 tokens after the prompt, order legacy, auto, auto,
legacy: 16K: 66.2 and 65.0 against 65.9 and 67.1 tokens/s, VRAM hits 60 to 63 %; 64K: 58.4 and 57.2 against 62.0 and 58.0
tokens/s, VRAM hits 50 to 58 %, misses 2.57 to 2.29 %.

### What makes the slowest tokens slow

`nc abbench` now prints, per run, an `abbench p99` line on stderr that compares the slowest 1 % of tokens with all of them.
The slowest tokens (20 to 35 ms) have 18 to 34 SSD misses against 3 to 5 on average and wait 9 to 18 ms for reads. They have
the same two promotions as any other token, which cost 0.04 ms of host time. The tail is bursts of misses, not promotions.

### Options kept, off

- `--emb-cache N`: the embedding rows of the first N token ids and of up to N others stay in RAM, instead of one 6 KB file
  read at the start of each token. The runs above had every row in the Windows file cache already; a row read for the
  first time costs more, so a new text may gain more than this shows. 5,120 rows take 31 MB.
- `--ram-classes N`: the compact RAM arena gets slots of N sizes instead of one size for the largest record. 3 sizes hold 60
  more experts in the same bytes (5,758 against 5,698) and save 0.06 to 0.12 misses per token. Between processes the time
  moved by -0.1 ms in one series and by less than 0.05 ms in the second.
- `--lookahead-wrap on`: the last MoE block predicts the first MoE block of the next token, so its speculative reads run
  during the output head. Misses do not change.
- `--lookahead-split on`: the router output is read back before the prediction is computed. `--lookahead-skip 1`: predict
  one block further ahead. Forcing the lookahead on with 16 experts and 4 reads in flight lowers the
  misses (3.3 to 1.5 and 4.8 to 3.0 per token), but the extra reads delay the needed ones: +1.1 to +2.9 ms per token.
- `--pf-prio low`: speculative reads carry the Windows low I/O priority hint. This is much slower, because an expert
  that turns out to be needed is then waited for at low priority: the slowest 1 % of tokens go from 26-30 to 81-100 ms.
- `--miss-io ring`: needed reads go through a Windows 11 I/O ring. With the arena registered as ring buffers, tokens took
  23 to 39 ms, so it is not registered; without that, the ring is as fast as the completion port and no faster.

## Processor side and eviction

Same setup as above: official files, `--ram-gb 17`, 500 tokens, the four reference conversations, `nc abbench`, pairs that
other programs disturbed left out. Negative is faster. The logits (600 ids, rows 480 to 599) are byte-identical to the
earlier binary and every configuration generated the reference ids.

| Option | ms per token, paired | Clean pairs | Default |
|---|---|---|---|
| `--evict-by use` (was: by heat) | median -0.30 (code, math), -0.20 (French, story); -0.37 to +0.26 | 7, 6 negative | **use** |
| `--host-trim on` | median -0.06 (code, math), -0.03 (French, story); -0.20 to -0.02 | 6, all negative | **on** |
| both, against the previous defaults | median -0.25 (-0.43 to -0.14) | 5, all negative | |
| `--pool-tail on` | median +0.08 and -0.03 (-0.18 to +0.14) | 6, 3 negative | off |
| `--l2-entry on` | median -0.02 and -0.02 (-0.18 to +0.57) | 7, 5 negative | off |

### Eviction by the use of this conversation: `--evict-by use`

When an expert is read from the SSD, one RAM resident leaves. It used to be the one with the lowest heat, and the heat
contains the counts of the usage file: an expert that earlier conversations used a lot stayed although this one never asked
for it. Now a second counter decides, with the same decay but without the usage file: it starts below half a use, by the
rank of the initial placement, so experts this conversation has not used leave first, the least likely of them before the
others. Promotions to the VRAM still follow the heat. Misses over all steps: code 3,121 to 2,951, French 2,799 to 2,735,
story 1,623 to 1,424, math 2,785 to 2,538. After a 16K prompt there is no difference (68.3 and 69.0 tokens/s against 69.0
and 69.2; the same share of misses). `--evict-by heat` restores the previous rule.

With this rule, `--promote-margin 3` is still slower than 10 (median +0.20 ms, 5 of 7 pairs) and `--demote ram` still costs
time (+0.17 ms, 7 of 7 pairs) although it removes 0.2 to 0.3 misses per token.

### Less work on the engine thread: `--host-trim`

- Routing: the 512 sigmoids are computed approximately, 8 at a time (`src/model/sigmoid_approx.h`), and only the experts
  that can be among the top 10 get their exact key. The approximation is within 1.2e-7 of the exact function for every
  float; the bound used is 1e-6. A NaN or infinite value takes the old path. The ids and the weights are the same.
- The predicted keys of the lookahead use the approximation too (they only choose what to read ahead), and its recall
  statistics are counted after the block's CPU experts instead of before them.
- The input of the CPU experts is quantised with AVX-512 instead of a scalar loop: 3.2 microseconds less per call, the same
  digits for every input (480,000 blocks compared with the reference, NaN, infinities and subnormals included).

The small GPU kernels no longer build their option strings on every launch (no option, not measured on its own).

### Options kept, off

- `--pool-tail on`: at the end of a CPU expert call a task waits for a free thread instead of being claimed in advance, and
  an expert's partial sums are added as soon as its own tasks are done. up to 1.3 microseconds less per call in a benchmark with
  cold records (`t_compact --bench --real <version-1 expert file>`); nothing measurable per token.
- `--l2-entry on`: the 12-bit mat-vecs prefetch their first weight row into the GPU's L2 before they read the input.

### Tried and removed, or not built

- One W2 pass for 3, 5, 6 or 7 columns, and passes of up to 16 columns: 0.3 to 2.3 microseconds per call SLOWER on cold records
  than the passes of 8, 4, 2 and 1 (16 columns: 27.3 to 27.7, 69.2 to 70.5 and 111.2 to 113.5 for 1, 3 and 5 experts). Removed.
- Digits kept from one wave of a block to the next: with the vectorised loop the
  estimated gain is about a microsecond per token. Not built.
- Keeping reused experts in the L3, non-temporal reads of the others and an L3 pre-touch: not built. At most about 28 of the
  130 RAM evaluations of a token could find their record in the L3, which bounds the gain at about 0.16 ms.
- Large pages for the RAM arena: they need the Windows right "Lock pages in memory", which the process does not have.

## GPU chain

All numbers: official files, `--ram-gb 17`, 500 tokens, paired `nc abbench`; pairs disturbed by other programs left out;
negative is faster. Every configuration gave the reference ids of each conversation it was run on.

### Weights read ahead into the GPU's L2: `--gpu-ahead` (default 21)

A 12-bit mat-vec whose matrix is already in the GPU's L2 is 3.6 to 5.6 microseconds faster (up projection 10.1 to 6.5, router
12.1 to 8.5, output projection of the GDP 14.1 to 8.5). Some small kernels therefore get extra thread blocks that read the
weights of the kernels queued behind them. These blocks compute nothing and write only one scratch word, so no value can
change. The option is a sum of bits:

| Bit | What reads | What it reads | Default |
|---|---|---|---|
| 1 | the doorbell gate, while it waits for the CPU experts | up projection, next router, 24 MB of the next mixer matrix | on |
| 2 | the residual behind the experts | the next router | off |
| 4 | the copy of the router output to the host | 8 MB of the mixer matrix of the same block | on |
| 8 | the GDP step | its output projection | off |
| 16 | the residual behind the mixer | the first matrix of the shared expert | on |

- Bit 1 pays only when the gate really waits. In a benchmark of the chain from the gate to the mixer product, it costs 4 to 6
  microseconds with the doorbell already rung, gains about 4 to 6 after a wait of 20 and about 22 after a wait of 60. It is therefore used
  only for blocks with a demand read from the SSD or at least 6 experts on the CPU (`--gpu-ahead-min-cpu 6`): -0.15 ms per
  token (4 of 4 pairs), against -0.08 without that rule. The extra blocks stop when the doorbell rings or when their
  ranges are read; the time limit of the gate is unchanged, so the display is as safe as before.
- Bit 4 on top (with `--expert-geo auto` in the same run, which alone gave 0.00): -0.06 ms (4 of 4 pairs).
- Final comparison on four conversations against `--gpu-ahead 0`: 5 (bits 1 and 4) -0.16 ms (4 of 5 pairs), 21 (bits 1, 4 and
  16) **-0.27 ms, 7 of 7 pairs**. Bit 16 was not compared alone with 5 in the engine; by itself it is within the noise in the chain
  benchmark (-0.6, +1.3 and -0.3 microseconds per block in three runs).
- Bits 2 and 8 are slower or equal in the chain benchmark (0 to +2 and +1.4 to +3.3 microseconds per block): off.
- `--gpu-ahead-mix-mb X`: how much of the mixer matrix (default 24; bit 4 never takes more than 8).

A prefetch instruction per 128 bytes brings only part of the line into the L2; one per 32 bytes is needed. Behind the gate
the blocks use loads and wait for them, because prefetches alone run far ahead of what the memory delivers.

### Options kept, off

- `--ffn1-w2pre on`: phase 1 of the shared expert prefetches the columns of the second matrix. 3.3 to 4.7 microseconds SLOWER
  per block.
- `--expert-geo auto` or `r1,ru1,r2,ru2,pipe,w2pre`: thread geometry of the GPU experts, and a phase 1 that asks for the next
  rows before it uses the current ones. In a benchmark with cold records 1.4 to 5.9 microseconds per call faster for 1 to 5 experts,
  equal for 8. In the engine 0.00 ms per token (4 pairs, 2 of each sign).

### Cost of a launch: `--inject-gate N`, `--inject-mix N` (measurement only)

N empty kernels per block behind the gate, or behind the mixer. Undisturbed pairs only: 56 more launches per token behind the
gate cost 0.14 ms (one pair), 40 more behind the mixer 0.04 ms (mean of 3 pairs, from -0.08 to +0.11). That is 1 to 2.5 microseconds per
launch, so a kernel that merged the four or five launches between the gate and the router readback could save about 0.1 to
0.3 ms per token at most.

### Not built

- One kernel for sum, up projection, residual, router and readback. See the bound above; part of it is what bit 1 already
  takes.
- The first block's table and the timing of the residual kernel on its own.
- The output head was already stored in 12 bits.

`tests/t_chain.cpp <checkpoint dir> [--reps N] [--no-experts]` compares all variants bit for bit on real weights and times them.

## Fixed costs around the ingestion pass

A long prompt goes through the layer-major pass, which borrows VRAM slots from the experts. Two things were done on the
engine thread before the first token and are not needed by it: moving the experts of those slots into the RAM arena before the
pass, and filling the slots again after it.

| Option | What | Default |
|---|---|---|
| `--ingest-vacate drop` (was: `ram`) | the experts of the borrowed slots become SSD experts at once. Before, each was copied out of the VRAM, encoded and put in the place of a colder RAM expert, so the pass read as many experts from the SSD either way | **drop** |
| `--ingest-refill after` (was: `before`) | the slots are filled again with the prompt's hottest experts at the end of the second token step, so behind the first token shown. `spread` fills 12 per token instead | **after** |

Why exact: both decide only where an expert is held and when it is copied; a slot is handed out after its copy is queued.
Every run below gave the same tokens for its prompt in every mode, the 500-token reference conversation keeps
its ids hash (`127858a998403ae7`), and the logits of rows 480 to 599 of the 600-token text are byte-identical to the earlier binary.

Measured with separate processes, `--ram-gb 17`, 257 generated tokens, means. "Total" is the time to the first token plus the
generation:

| Prompt | | First token | Generation | Total | Runs |
|---|---|---:|---:|---:|---|
| 4K | before + ram | 7.20 s | 3.79 s | 10.99 s | 2 |
| | **after + drop** | **6.59 s** | 4.08 s | 10.67 s | 2 |
| | spread + drop | 6.57 s | 4.09 s | 10.66 s | 2 |
| 16K | before + ram | 13.19 s | 3.73 s | 16.92 s | 2 |
| | **after + drop** | **12.57 s** | 4.16 s | 16.72 s | 2 |
| | spread + drop | 12.55 s | 4.27 s | 16.81 s | 2 |
| 64K | before + ram | 50.68 s | 3.96 s | 54.63 s | 1 |
| | **after + drop** | **49.77 s** | 4.48 s | 54.25 s | 1 |

- The refill (0.22 to 0.34 s) is now a pause behind the second token, so the tokens/s shown for a short answer after a long
  prompt are lower (4K: 62.8 instead of 67.7 over 257 tokens) although the answer is complete earlier.
- `drop` leaves fewer of the prompt's experts in RAM: 2.1 to 2.5 % of the routed experts of the answer are read from the SSD instead of 1.8
  to 2.3 %. That costs 0.1 to 0.2 s over 256 tokens and is included in the totals. `--ingest-refill before --ingest-vacate ram`
  restores the previous behaviour.
- `t_tier` V4d checks the new hand-over; `t_ingest` runs with both defaults.

## Several tokens per pass and lookup drafts: `--lookup N` (option, off)

What: `--lookup N` (1 to 3) proposes the N tokens that followed an earlier occurrence of the last `--lookup-min` tokens
(default 6; the longest match up to 16 tokens, the most recent one on a tie) in the prompt and the text generated since. The
current token and the proposed ones go through the model in one pass. The sampler then draws as usual from the first row; if
it draws the proposed token, the next row's logits are already there, and so on. At the first difference the rest is thrown
away. It helps when the answer copies its context: editing a given piece of code, quoting a document. Works with `nc run`
(chat included; only the current turn's prompt is searched) and `nc abbench`; refused by the other commands. Recommended
setting: `--lookup 3`.

Exact how: the tokens are those of a run without it. In a pass of several rows the matrix products read the weights once and
compute each row as they do alone. Everything whose result could depend on the grouping runs once per row with the arguments
of a single step: the GDP step (the state behind every row but the last is copied, and restored when the next rows are
rejected), the attention step (so the partial sums are cut by that row's own context length), the routing, the experts'
outputs and their sum, and the output head. The experts of all rows are one step for the tier manager, so their SSD reads are
in flight together. Checked: all four reference conversations give their reference ids with every next token proposed
correctly, with every one proposed wrongly, and with lookup drafts of 1 and 3 tokens. The three copying conversations also give
the same ids with and without it. Contexts longer than about 3,200 tokens were not tried.

Measured: `--ram-gb 17`, paired `nc abbench`, median, ms per generated token.

| Conversations | `--lookup 1 --lookup-min 3` | `--lookup 3 --lookup-min 3` | `--lookup 3` (match of 6) |
|---|---|---|---|
| edit a given program (1) | 14.6 to 12.6 | 14.7 to 11.5 | 14.6 to **11.5** (68 to 87 tokens/s) |
| edit a given program (2) | 15.5 to 13.7 | 15.5 to 12.9 | 15.5 to **12.9** (64 to 78 tokens/s) |
| quote a document | 13.3 to 12.5 | 13.3 to 12.3 | 13.3 to **12.5** (75 to 80 tokens/s) |
| the four reference conversations | -0.04, 6 of 8 pairs faster | not run | -0.05, 6 of 8 pairs faster |

Default: off. On ordinary text the gain is at the 0.05 ms guide, and the option takes 32 MB of VRAM per proposed token for the
state copies (about 12 experts each).

Cost of the second row (the number that decides whether a draft model could pay): with a proposed token in every pass, a pass
takes 5.6 to 7.9 ms more than a single step of 11.6 to 13.9 ms when the token is right, and 4.5 to 5.4 ms more when it is wrong,
with 1.3 to 4.2 more SSD misses. Without the misses that is 3.1 ms (straight-line fit over the eight averages, 1.1 ms per miss)
to 4.1 ms (at the 0.74 ms per miss measured earlier). A draft model would need about 3.0 ms or less at this speed: not built.

For developers: `Engine::step_rows`, `row_next`, `rows_end` (`src/model/engine_rows.inl`), `EngineOptions::max_rows`,
`TierOptions::max_rows`, `begin_rows` / `start_rows` / `finish_rows` of the provider. With `max_rows` 1, the default, no memory
is taken and no such code runs. `nc abbench --lookup 1 --configs "A: --draft-probe off; B: --draft-probe right; C: --draft-probe
wrong"` repeats the measurement above; A must run first, because it records the ids the others propose.

## Lossless coding of the expert records below 12 bits: dropped

The expert codes carry 11.66 bits per 12-bit symbol. The limit for trying was 11.3 bits: a decoder on the read path would
cost more than the 3 % of bytes it could save.

## The branch against 1.1.0

"Base" is the engine this branch started from plus the unused kernel probe. Both at `--ram-gb 17` (about 23 GiB of RAM was free,
too little for the 21 GiB setting), official files, separate processes in the order base, branch, branch, base; each process
measured the four conversations once after a lead-in run. 500 tokens.

| Conversation | Base | Branch | SSD misses, base to branch |
|---|---:|---:|---|
| code | 68.4 tokens/s | 72.1 | 2,668 to 2,488 |
| French | 69.9 (one run; the other was disturbed) | 73.6 | 2,678 to 2,478 |
| story | 80.7 (both runs disturbed) | 86.5 | 1,659 to 1,273 |
| math | 71.0 | 75.9 | 2,413 to 2,113 |

Paired difference: **median -0.80 ms per token** (-1.01 to -0.69) over the 5 undisturbed pairs; the 3 disturbed pairs are faster
too. Same ids everywhere, equal to the reference hashes.

Ingestion, once each, kernel cache filled, 257 generated tokens:

| Prompt | First token, base | First token, branch | Prompt + 257 tokens |
|---|---:|---:|---|
| 4K | 7.25 s | **6.58 s** | 11.06 to 10.63 s |
| 16K | 13.39 s | **12.53 s** | 17.28 to 16.69 s |
| 64K | 51.32 s | **49.67 s** | 55.68 to 54.10 s |

Final binary: logits of rows 480 to 599 of the 600-token text byte-identical to the base, code conversation
`127858a998403ae7`, `t_engine` and `t_tier --no-perf` pass.

## Summary of the lane

Gains are ms per token at 17 GiB (negative is faster), each measured against the defaults of its own stage: do not add them up.

| Idea | Measured | Result |
|---|---|---|
| Stricter promotions, `--promote-margin 10` | -0.36 | **default** |
| Eviction by the use of this conversation, `--evict-by use` | -0.30 / -0.20 | **default** |
| Weights read ahead into the L2, `--gpu-ahead 21` | -0.27 | **default** |
| Promotions off the critical path, `--promote-stream`, `--promote-tail` | -0.14 | **default** |
| Less work on the engine thread, `--host-trim` | -0.06 / -0.03 | **default** |
| Heat after a long prompt, `--ingest-heat auto` | +0.9 (16K) and +2.2 (64K) tokens/s | **default** |
| Nothing moved before the pass, refill behind the first token (`--ingest-vacate`, `--ingest-refill`) | first token -0.6 s (4K, 16K), -0.9 s (64K) | **default** |
| Lookup drafts, `--lookup 3` | -0.8 to -3.1 when copying, -0.05 otherwise | option |
| Embedding rows in RAM, `--emb-cache` | -0.03 | option |
| Slots of several sizes in RAM, `--ram-classes` | about -0.1, then under 0.05 | option |
| Lookahead over the token boundary, `--lookahead-wrap` | -0.03 | option |
| Router read back before the prediction, `--lookahead-split` | +0.08 | option |
| Stronger lookahead | +2.2 | option |
| Needed reads before speculative ones, `--pf-prio low` | +4.2 | option |
| I/O ring, `--miss-io ring` | -0.01 | option |
| Evicted VRAM expert kept in RAM, `--demote ram` | +0.17 | option |
| Last tasks of an expert call, `--pool-tail` | +0.08 / -0.03 | option |
| L2 prefetch at the entry of a mat-vec, `--l2-entry` | -0.02 | option |
| Thread geometry of the GPU experts, `--expert-geo` | 0.00 | option |
| Prefetch in the shared expert, `--ffn1-w2pre` | 3 to 5 microseconds slower per block | option |
| Refill spread over the tokens, `--ingest-refill spread` | equal at 4K, 0.09 s slower at 16K | option |
| W2 passes for other column counts | 0.3 to 2.3 microseconds slower per call | dropped |
| Entropy coding of the expert records | 11.66 bits per 12-bit symbol | dropped |
| 7-bit packing of the FP8 matrices | 1.3 % exceptions, limit about 1 % | dropped |
| Digit reuse, L3 retention, non-temporal reads | bounds of 0.001 and 0.16 | not built |
| One kernel from the gate to the router readback | bound of 0.1 to 0.3, partly taken by `--gpu-ahead` | not built |
| Draft model (MTP) | second row costs 3.1 to 4.1 ms, about 3.0 needed | not built |
| Large pages | the process lacks the Windows right | not available |
| Packed output head | already packed | nothing to do |
