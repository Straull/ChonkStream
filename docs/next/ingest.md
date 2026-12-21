# Ingestion of very long prompts

What changed in the ingestion pass for contexts of several hundred thousand tokens, item by item. All of it keeps the
results of the pass bit for bit: the same kernels run on the same bytes in the same order; only where data waits, how
many tokens one segment holds and how a search is divided over the GPU change. Prompts that already fitted (up to about
260,000 tokens on the reference machine) take the same path as before.

Reference machine: RTX 5070 Ti 16 GB, 32 GB of RAM, `--ram-gb 17`, the default VRAM reserve of 1,024 MB. The long runs
use one prompt of 1,045,097 tokens fed in four processes with a session file in between; one run each.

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
