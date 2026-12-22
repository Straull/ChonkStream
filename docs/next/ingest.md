# Ingestion of very long prompts

What changed in the ingestion pass for contexts of several hundred thousand tokens, item by item. All of it keeps the
results of the pass bit for bit: the same kernels run on the same bytes in the same order; only where data waits, how
many tokens one segment holds and how a search is divided over the GPU change. The summary is at the end of the page.

Reference machine: RTX 5070 Ti 16 GB, 32 GB of RAM, `--ram-gb 17`, the default VRAM reserve of 1,024 MB. The long runs
use one prompt of 1,045,097 tokens fed in four processes with a session file in between; one run each.

After the first three items only (parked caches, segment search, selection blocks):

| part (about 261,000 tokens) | before | now | segments before -> now | caches parked |
|---|---:|---:|---|---:|
| 1 | 224.0 s | 228.1 s | 4 x 65,318 -> the same | 0 |
| 2 | 300.7 s | 294.2 s | 9 x 32,659 -> 5 x 52,255 | 0 |
| 3 | 386.7 s | 364.4 s | 17 x 16,329 -> 4 x 65,319 | 4 of 8 |
| 4 | 684.2 s | 477.7 s | 65 x 4,082 -> 4 x 65,319 | 5 of 8 |
| whole prompt | 1,595.6 s | 1,364.3 s | | |

In the last part the pass waited 311 s for the SSD before and 0.00 s now, and read 129 GB instead of 1,390 GB. The 44
tokens generated after the whole prompt are the same as before the change. Part 1 runs the same segments as before: its
4 seconds are the run-to-run difference of a machine that was also doing other work.

## Largest segment by search (default)

A segment goes through all the layers with one pass over the expert banks, so fewer and longer segments mean fewer
reads. When the wanted segment did not fit in the free VRAM the engine halved it until it did. It now searches the
largest one that fits, in steps of 256 tokens, then makes the segments equal. Same results: a segment's length never
changes what the pass computes (`t_ingest`, `t_prefill`). Measured alone in part 2 above: 52,255 tokens instead of
32,659.

## Parked attention caches (default, `--ingest-park auto|off`)

At a million tokens the attention caches of the eight attention layers take 5.4 GB of VRAM, although the pass uses one
at a time. When they leave no room for the wanted segment, the engine keeps some of them in RAM during the pass. They
take turns in one device cache memory: the rows of a layer are copied to the GPU before its attention runs, and only
the rows it appended are copied back. The engine parks as few caches as the wanted segment allows, and only for
requests of at least 16,384 tokens whose segments grow by a quarter or more.

* The RAM is lent by the expert arena (its last slots, at most half of it). The experts that lived there are read from
  the SSD if the pass needs them, and are put back after it (0.5 s for 1,058 of them). No extra memory is used. Without
  an expert arena, page-locked memory is allocated if enough RAM is available; otherwise nothing is parked.
* Why exact: the kernels read the same bytes at another address. `t_ingest` I9 compares every state byte and the
  following logits with a pass that parks nothing, in the three cache modes, with and without the expert tiers, over
  two calls and after a cancelled pass.
* Cost: 12.3 GB copied in 0.61 s of GPU time over the whole of part 4 (20 GB/s), 0.4 s to park the caches and bring them back.

## Selection blocks by context (default)

The exact selection of the 2,048 best positions divides its work into blocks. Their number was fixed at 1,024; it is
now 1,024 below 40,960 tokens, 4,096 below 163,840 and 8,192 from there on. The selection is exact for any number.

| selection only, us per token and layer | 16K | 64K | 256K | 512K | 1M |
|---|---:|---:|---:|---:|---:|
| 1,024 blocks | 0.41 | 2.47 | 9.43 | 18.87 | 37.59 |
| 4,096 blocks | 0.64 | 1.96 | 9.29 | 18.52 | 36.86 |
| 8,192 blocks | 1.10 | 2.16 | 7.63 | 15.03 | 29.38 |

Calculated from the table: about 30 s less over a prompt of a million tokens.

## A smaller VRAM reserve for long passes (option, off: `--ingest-long-reserve-mb N`)

When the wanted segment does not fit with `--vram-reserve-mb`, the pass may keep only N MB of VRAM free (at least 256)
and give the configured reserve back afterwards. With parked caches it brings nothing more, so it stays off. Same 60,000 tokens
behind a context of 783,821, one run each, same 44 tokens generated:

| | segments | ingestion | read from the SSD | lowest free VRAM |
|---|---|---:|---:|---:|
| parked caches (default) | 1 x 60,000 | 101.9 s | 31 GB | 1.27 GB |
| no parking | 3 x 20,000 | 102.2 s | 83 GB | 1.19 GB |
| no parking, reserve 256 MB | 2 x 30,000 | 101.4 s | 57 GB | 0.76 GB |

The same table shows where the limit is now: once segments reach about 20,000 tokens the reads are hidden behind the
computation, and only faster GPU work shortens a long ingestion further.

New fields of the run report (`ingest`): `parked_caches`, `park_copy_s`, `park_bytes`, `park_s`, `vram_reserve_mb`.

## Fused search of the 2,048 positions (default from 32,768 tokens on)

Each token of a long context attends the 2,048 positions with the best indexer scores. The pass used to store the score
of every (token, position) pair and to read the whole table five times to find those positions. Now, per row:

1. a threshold is read off the scores of a sample, every 16th position (`ab_sample`, `ab_thr`);
2. the score kernel runs over every position and keeps only the (position, score) pairs at or above the threshold,
   about 3,000 of them (`ab_emit`);
3. one block per row picks the best 2,048 of that list, equal scores in favour of the lower position (`ab_pick`).

Why exact: every score is computed by the same operations as before. If the list holds at least 2,048 entries, the
2,048th best score of the whole context is at or above the threshold, so everything that could be selected, ties
included, is in the list. The threshold is only a guess of how long the list gets. A list that is too short or longer
than 4,096 is detected and the row is searched again the old way. On real keys and queries (one long prompt, all eight
attention layers, 640 rows at 65,536 and at 262,144 tokens, 320 at 783,822) the lists held 2,335 to 3,556 entries: no
row had to be redone. Rows with thousands of equal scores are redone; if more than a quarter of a call is, the next
calls of that layer use the old search for a while.

The score kernel is also faster at every length: keys are unpacked a word at a time, and the grid is walked in chunks of
131,072 positions so that all the rows of a pass find the keys in the GPU's L2 cache.

## Attention on the selected positions by tiles (default)

`ab_part8` replaces `ab_part` for FP8 caches when the head size is a multiple of 128 and the number of heads a multiple
of 8. The rows are unpacked once per block into shared memory, and the 32-way sum of each dot product is evaluated as
the same tree without most of its shuffles. Same additions in the same order, so the same bits. The gain is 1.46x at
16,384 tokens and 1.29x at a million, just under the 1.5x aimed at. It is kept because it is faster at every length
measured and adds no option.

Synthetic data, one layer, us per token (columns: scores / selection / attention):

| context | first version | now |
|---:|---|---|
| 16,384 | 1.09 / 0.39 / 7.45 | 1.00 / 0.39 / 5.09 |
| 65,536 | 4.34 / 2.47 / 7.50 | 4.28 / 0.85 / 5.28 |
| 262,144 | 19.97 / 9.39 / 7.57 | 15.85 / 1.67 / 5.76 |
| 1,048,576 | 80.25 / 37.55 / 7.72 | 62.97 / 5.48 / 6.00 |

"First version" is before the selection blocks by context above (29.4 instead of 37.55 at a million with them). The "now"
runs use non-negative head weights: with random signs, 1 row in 16 of the synthetic data has only zero scores and is
searched twice, which did not happen on real data.

Real model, `--ram-gb 17`, one run each:

| | before | now |
|---|---:|---:|
| 60,000 tokens behind a context of 783,821 | 101.9 s | 70.4 s |
| first 261,272 tokens of the long prompt | 228.1 s | 207.0 s |

The gain on the real model at 800,000 tokens is about twice what the table above predicts; the reason was not looked for.

Checks: `t_attnb` (positions, outputs and caches bit-identical to one-token steps on tiny and Nano shapes, fused search
forced on tiny ones, and at contexts of 131,072 and 262,144 tokens), `t_ingest`, the reference conversation, and the same 44
tokens after 843,821 tokens of context.

## Discarding whole blocks of positions by an upper bound (dropped)

Measured on real FP8 keys and queries before building anything, limit 40 % of the positions discarded. Layer 2 of the
eight, 32 rows, share discarded per row with the best possible threshold:

| bound | 65,536 | 262,144 | 800,000 |
|---|---:|---:|---:|
| centre and radius, blocks of 16, 64 or 256 positions | 0 % | 0 % | 0 % |
| centre and radius / box, blocks of 4 | 0 / 0.1 % | 0.1 / 1.2 % | 0.4 / 3.8 % |
| box (minimum and maximum per dimension), blocks of 16 to 256 | 0 % | 0 % | 0 % |
| single positions, best 32 of 128 rotated dimensions + norm of the rest | 0.4 % | 2.1 % | 12.5 % |
| single positions, best 64 of 128 rotated dimensions + norm of the rest | 27 % | 50 % | 73 % |

Neighbouring positions have unrelated keys, so a block's radius is as large as the keys themselves. The last line passes
at length only for single positions and one row at a time; for the 32 rows of a tile it falls to 4 %, 16 % and 31 %, and
it costs half of the full product. Leaving out the heads with a negative weight (they can only lower a score) helps in
two or three layers of eight only (5 to 24 % of the positions left), and nothing in the others. As no bound was built,
no rounding margin had to be proved.

## Faster dense products in the mat-vec's order (default)

The dense matrix products are the largest part of a long ingestion (475 us per token of 775 at 16,384 tokens, about 470 s
of a million-token prompt). They follow the summation order of the one-token matrix-vector kernel, so that a prompt
ingested in one pass and the same prompt fed token by token give the same bits. That order costs almost twice the time of
a plain product, and unpacking the 12-bit weights had been suspected. Measured on the GPU, that was not the reason:

* a kernel that decodes each weight once into 16-bit pairs in shared memory, otherwise unchanged, gives 0.90 to 1.05 times
  the speed, so decoding once per block (the plan's first idea) was dropped;
* with the operand loads replaced by registers (wrong results, timing only) the same arithmetic runs three times faster.
  The time goes into operand loads and their latency, not into the additions of the tree.

The new kernel (`gemh` in `src/gpu/gemm.cpp`) is arranged around that. One GPU thread computes half of a 32-column block
of the mat-vec (two of its four chains) for 8 input rows that stay in registers; 256 threads share the weights of 32
outputs, staged in shared memory as 16-bit pairs. The 32 partial sums of a warp are combined by shuffles that halve what
each thread holds, so every addition of the tree is made once instead of 32 times. The input is read through a rearranged
copy, made before each product (about 1 % of the time) in 32 MB of VRAM that the plan counts.

Why exact: the same chains in the same column order, the same tree, the same FP8 scaling, the same order of the warps, the
exceptions of the packed matrices after them; only which thread makes an addition changes, and a + b = b + a bit for bit.
`t_gemm --mv-wide` compares every output with the plain kernel (three weight formats, exceptions that matter, activation,
accumulation, strides, row ranges, small scratch).

| product, 2,048 rows, ms | before | now |
|---|---:|---:|
| 18,432 x 3,072, 12-bit | 15.2 | 10.8 |
| 1,280 x 3,072, 12-bit | 1.18 | 0.84 |
| 3,072 x 1,536, 12-bit | 1.36 | 1.19 |
| 4,096 x 3,072, FP8 | 3.50 | 2.61 |
| 3,072 x 12,288, FP8 | 10.3 | 8.5 |

Products of fewer than 256 outputs, or whose width is not a multiple of 256, keep the plain kernel.

On the real model (17 GiB, one run each), 16,384 tokens: 13.31 s before, 11.88 s after; GPU time of the dense products
7.82 s before, 6.04 s after, with the copies.

With the two next items, one run each, same tokens generated:

| | before | now |
|---|---:|---:|
| 4,096 tokens | 7.36 s | 7.00 s |
| 16,384 tokens | 13.31 s | 11.67 s |
| 65,536 tokens (*) | 49.9 s | 42.8 s |
| 60,000 tokens behind a context of 783,821 | 70.4 s | 63.6 s |

(*) The run "before" read its experts from the checkpoint files instead of the expert files, by mistake; neither run waited
for the SSD. Calculated from the last line: about 120 s less for a million tokens.

## Reads handed over by a thread of the pass (default)

The records that arrive from the SSD or from the RAM conversion threads were copied to the GPU, their buffers reused and
the next reads issued by the thread that queues the GPU work, between two micro-batches. A thread of the pass now does
only that (`Options::io_thread`). Same records in the same slots, and a block still starts only when all of its experts
have arrived. One run each: 4,096 tokens, pass 6.78 s before, 6.32 s after; 16,384 tokens, 11.02 s before, 10.80 s after
(that figure includes the next item).

## Nothing past the last mixer (default)

The state left by a prompt is the state of the mixers and of the attention caches. After the last block's mixer, its output
product and its dense network only feed the final hidden state, which the engine takes from the last token, fed on its own.
The pass now stops there for the last block when no hidden row is wanted (`Options::skip_tail`). Calculated from the
product times: about 9 us per token (9 s for a million tokens, 0.14 s for 16,384).

## What limits a prompt of 4,096 tokens now (measured, nothing built)

The GPU is idle for about 3 s of the 6.3 s of the pass, waiting for experts. In the pass the SSD delivers 3.9 to 4.0 GB/s
with 8 reads always in flight (4.7 GB/s when nothing is converted from RAM), against 6.3 GB/s for the same kind of reads
(6 MB with gaps, one thread, page-locked memory, 8 in flight) in a program that does only that. More reads in flight,
smaller buffers or more conversion threads change nothing. `--ingest-verbose` now prints the reader's rate and, per
block, when it was routed and when its experts had arrived.

## Integer pre-filter of the 2,048 positions (default from 40,960 tokens on)

The fused search still computed every fp32 score only to throw 99 % of them away. A cheaper computation now discards most
positions first, and the exact scores are computed for the others only:

1. the queries (`ab_cq`) and the keys are split into an 8-bit integer part and a remainder;
2. the threshold of a row is read off a sample of integer scores (`ab_csample`); it is a guess, as before;
3. `ab_coarse` computes, for every position, an upper bound of its score from 4-way byte dot products (128 products
   instead of 512 multiply-adds) and keeps the positions whose bound reaches the threshold;
4. `ab_refine` computes the scores of those positions with the operations of the one-token kernel, in its order, and
   keeps the ones at or above the threshold; `ab_pick` selects from that list as before.

Why exact: with k = 4 (kI + e) and q = u (qI + f), the product k.q / 4 differs from the integer estimate u (kI.qI) by at most
|e| |q| + |kI| |u f| (Cauchy-Schwarz). The integer sum is exact. A head with a positive weight can only raise a score with
its product, a head with a negative weight can only lower it, so the sum of the per-head bounds bounds the score. The
margin is widened by several times the largest rounding error of the fp32 score and of the bound itself (the count is in
`src/gpu/attnb.cpp`). A position that is dropped therefore has a score below the threshold and was not in the list
before either: the list is the same set, and so is everything after it. Rows whose list overflows (16,384 positions), or with
infinite or NaN queries, are searched again the plain way.

Checked: the lists of 256 rows at 262,144 random keys are identical to those of the fp32 search; `t_attnb` compares positions, outputs
and caches with one-token steps (tiny shapes with the pre-filter forced, and 262,144 tokens).

Synthetic data, one layer, us per token (scores / selection):

| context | before | now |
|---:|---|---|
| 65,536 | 4.28 / 0.85 | 2.97 / 0.66 |
| 262,144 | 15.85 / 1.67 | 6.34 / 0.94 |
| 1,048,576 | 62.97 / 5.48 | 20.82 / 2.70 |

Real model, 60,000 tokens behind a context of 783,821: 63.6 s before, 47.0 s after, same tokens generated.

The byte dot product runs at half the rate of a multiply-add on this GPU (12.7 against 23.6 T/s measured on registers); the kernel
reaches about 7 T/s. Ten tile shapes were measured; 64 rows x 64 keys with 4 x 4 pairs per thread is the best.

## Faster host routing (default)

During the routing phase of a block the GPU waited for the processor, which picks the 10 experts of each token out of 512. The
selection now takes one pass over the keys instead of ten, and the router outputs are copied by the routing threads. Same
experts in the same order (largest key first, lower index on ties), same weights. 60,000 tokens: 1.85 s of routing before, 1.07 s
after; 47.0 s in all before, 46.4 s after.

## Expert products (measured, nothing changed)

On full tiles of 64 rows the expert kernels run at 31 TFLOP/s, 65 % of the peak rate measured on registers. Eight other tile shapes give the
same bits and 5 to 30 TFLOP/s: none is faster.

## Summary

Reference machine, 17 GiB for the experts, default VRAM reserve, one run each. "Before" is the engine without any item of this
page. The generated tokens are the same on every line.

| prompt | before | now | |
|---|---:|---:|---:|
| 4,096 tokens | 7.29 s | 6.94 s | 1.05x |
| 16,384 tokens | 13.62 s | 11.53 s | 1.18x |
| 65,536 tokens | 51.96 s | 41.67 s | 1.25x |
| 261,272 tokens (part 1 below) | 224.0 s | 164.6 s | 1.36x |
| 1,045,097 tokens, in four parts | 1,595.6 s | 727.0 s | 2.19x |

The long prompt, part by part (about 261,000 tokens each, a session file in between; loading the model and the session files
is not counted):

| part | before | now | segments now | caches parked | wait for the SSD |
|---|---:|---:|---|---:|---:|
| 1 | 224.0 s | 164.6 s | 4 x 65,318 | 0 | 0.00 s |
| 2 | 300.7 s | 176.3 s | 5 x 52,255 | 0 | 0.00 s |
| 3 | 386.7 s | 187.3 s | 4 x 65,319 | 4 of 8 | 0.00 s |
| 4 | 684.2 s | 198.9 s | 4 x 65,319 | 5 of 8 | 0.00 s |

The question at the end asks for five numbers planted at 1, 26, 49, 74 and 100 % of the prompt: all five are right, and the 44
generated tokens are those of the run before these changes. Generation after the prompt: 21.5 tokens/s (22.2 before).

The aim was 660 s: 67 s are missing. Where the time goes, from the GPU time of every kernel over 60,000 tokens
behind 783,821 (measured, 46.5 s in all), and carried over to the whole prompt (calculated):

| phase | 60,000 tokens, GPU time | whole prompt, calculated |
|---|---:|---:|
| dense products | 21.6 s | 376 s |
| routed experts | 8.4 s | 146 s |
| search of the 2,048 positions | 8.8 s | about 100 s (grows with the context) |
| attention on them | 2.5 s | 44 s |
| state-space mixer | 1.4 s | 24 s |
| residual streams, norms | 1.0 s | 17 s |
| outside the kernels | 2.6 s | about 20 s |

What could come next, exact as well, with calculated ceilings: larger token chunks for the experts (1.9 s of their 8.4 s go into tiles
of 32 and 16 rows, the leftovers of each chunk: 15 to 20 s; costs VRAM for the output slots); the pre-filter
closer to the peak rate of its instruction (about 20 s); the attention on the selected positions, which runs at about
6 TFLOP/s (about 20 s); the dense products (each 10 % is 38 s).
