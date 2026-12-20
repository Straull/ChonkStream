# Performance

Every speed measurement of ChonkStream (nc.exe) with its conditions, what the figures measure, what makes them vary,
and how to measure your own machine. Why a miss costs what it costs is explained in [HOW-IT-WORKS.md](HOW-IT-WORKS.md#what-a-miss-costs).

## Contents

- [The reference](#the-reference)
- [What the figures measure](#what-the-figures-measure)
- [Generation](#generation)
- [RAM given to the experts](#ram-given-to-the-experts)
- [How often the SSD is needed](#how-often-the-ssd-is-needed)
- [Fresh installation, learnt statistics and new topics](#fresh-installation-learnt-statistics-and-new-topics)
- [Prompt ingestion](#prompt-ingestion)
- [Context length](#context-length)
- [Resources](#resources)
- [Determinism and sessions](#determinism-and-sessions)
- [Thread placement and live statistics](#thread-placement-and-live-statistics)
- [Development measurements](#development-measurements)
- [What makes the numbers vary](#what-makes-the-numbers-vary)
- [Open points](#open-points)
- [Reproducing the figures](#reproducing-the-figures)
- [Being studied](#being-studied)

## The reference

The results table of the [README](../README.md#benchmarks) is the reference. The tables below are the full results
of the same benchmark runs, plus a few measurements made beside them on the same binary. Unless a section says
otherwise:

- **Machine:** NVIDIA GeForce RTX 5070 Ti 16 GB (15.9 GiB reported, driver 621.47, PCIe gen 5 x16; it also drives
  the display), AMD Ryzen 7 9800X3D (8 cores / 16 threads, Zen 5, AVX-512), 32 GB DDR5-6000 (31.1 GiB usable),
  Sandisk PC SN5100S 1 TB NVMe SSD holding the model and the expert file, Windows 11, default power plan.
- **Binary:** `nc.exe` 1.0.1, release build (SHA-256 `b4f13c3a15b0a3b0...`), with the expert file `data\experts.ncx`
  in use in every run.
- **Two configurations.** **Maximum**: `--ram-gb 21 --vram-reserve-mb 256`, a 21 GiB arena and 256 MB of VRAM left
  to the desktop. **Default settings**: no option; the engine sizes the arena itself (the available RAM minus 3 GiB:
  20.9 to 21.6 GiB here) and leaves 1024 MB of VRAM.
- **Suite runs, 20 December 2026** (`bench\run_bench.ps1 -Profile standard`): at the maximum configuration, scenarios
  generation, memory, request shapes, held-out prompts, domains, cold / warm and determinism, 61 runs in 24.5
  minutes, 1 flagged and left out (another program used 1.5 CPU cores during one `chat` run); at default settings,
  the generation scenario, 12 runs, none flagged; at 22 GiB with the 256 MB reserve, the generation scenario, 12
  runs, none flagged. Every run started from the **learnt statistics**: the usage file that the suite's own 8
  teaching runs (`code`, `fr`, `story`, `math`, `chat`, 128 tokens each) produce, byte-identical whenever it is
  rebuilt.
- **The first measurement run** of the project (version 1.0, the night before) used a 17 GiB arena and the default
  1024 MB VRAM reserve as its main setting. Its figures are kept where nothing replaced them, always labelled "17 GiB"
  and "1.0". Version 1.0.1 changes no arithmetic: every repeated-run group of the new runs has the same token hash as
  in the first run.
- **Quiet machine:** every application closed, 24.1 to 24.9 GiB of RAM available at the start; the suite flags and
  leaves out a run during which other programs used more than one CPU core on average.
- Every run is one engine process; the model load (14.5 s at 21 GiB) is excluded from every rate. Cells are
  **median [min-max]** over the runs; GB = 10^9 bytes, `--ram-gb` and the machine's RAM and VRAM in GiB.
- **Fresh installation** means the expert file already built and no usage file yet. Without the expert file the
  engine is slower (experts are then read from the original checkpoint files); that configuration was not measured.

## What the figures measure

The engine prints three kinds of timing at the end of a run; they cover different time windows and must not be
mixed.

- **Generation rate** (`generation: ... tokens/s`, and `gen_tps` in the JSON report): generated tokens minus one,
  divided by the time from the end of the prompt to the moment the last token is sampled. The window includes every
  generation step, sampling and the printing of each token; it excludes loading, the warm-up token and the prompt.
  (The first token's logits come from the last prompt step, so N tokens cost N - 1 generation steps.) **This is the
  primary figure everywhere in these documents.**
- **Time between generated tokens** (the `generation latency per token ...` line, which the benchmark suite reads
  from the console output): the wall time between two consecutive sampled tokens, that is one generation step plus
  one sample and the printing of the token. Its mean is, to within the first sample, the reciprocal of the generation
  rate of that run (13.87 ms against 72.11 tokens/s in the table below); its median and percentiles show the spread.
- **Engine time per step** (the `total` line of the `time breakdown`): the engine's own phases (GPU queueing,
  waits, CPU experts, logits download, ...) summed and divided by **every** engine step since the warm-up, prompt
  steps included. Sampling and printing are not in it. Prompts shorter than 150 tokens are fed one token per step, and
  those steps are slower than generation steps, so this figure is higher than the time between generated tokens: it
  is **not** a time per generated token, and 1000 divided by it is not a generation rate.

## Generation

256 generated tokens, 3 runs per prompt, each prompt with its fixed seed, learnt statistics.

| Prompt | Maximum: tokens/s | ms between tokens: mean / median / 99th pct | SSD misses per token | Time to first token s | Default settings: tokens/s | ms: median / 99th pct | Time to first token s |
|---|---|---|---|---|---|---|---|
| `code` | 65.71 [65.70-65.79] | 15.22 / 14.47 / 25.87 | 5.2 | 1.92 | 65.11 [64.43-65.44] | 14.67 / 25.71 | 1.97 |
| `fr` | 72.81 [72.53-72.85] | 13.73 / 13.36 / 20.76 | 3.8 | 0.96 | 72.20 [72.08-72.45] | 13.46 / 20.07 | 0.97 |
| `story` | 78.07 [78.07-78.13] | 12.81 / 12.38 / 18.16 | 2.6 | 0.90 | 77.97 [77.90-77.98] | 12.44 / 18.04 | 0.92 |
| `math` | 71.66 [71.65-71.68] | 13.95 / 13.37 / 22.42 | 4.1 | 1.64 | 71.04 [71.03-71.07] | 13.38 / 23.11 | 1.65 |
| **all prompts** (12 runs) | **72.11** [65.70-78.13] | 13.87 / 13.36 / 21.81 | 3.9 | 1.30 | **71.57** [64.43-77.98] | 13.38 / 21.81 | 1.32 |

The generation rate and the mean time between tokens agree (1000 / 72.11 = 13.87 ms). The prompts have 77 to 132
tokens and are fed token by token (below the 150-token threshold of the ingestion pass). At default settings the
engine chose arenas of 20.93 to 21.61 GiB with 24.35 to 24.87 GiB available, so on this empty machine the two
configurations differ mostly by the VRAM reserve (2,784 experts in VRAM against 2,560).

The four prompts at every measured setting (all prompts, 12 runs each):

| Setting | Version | Tokens/s | `code` / `fr` / `story` / `math` | ms between tokens: median / 99th pct |
|---|---|---|---|---|
| 17 GiB, VRAM reserve 1024 MB (first run) | 1.0 | 63.06 [57.73-71.80] | 57.77 / 62.36 / 71.63 / 63.73 | 15.12 / 26.10 |
| default settings | 1.0.1 | 71.57 [64.43-77.98] | 65.11 / 72.20 / 77.97 / 71.04 | 13.38 / 21.81 |
| 21 GiB, VRAM reserve 256 MB | 1.0.1 | **72.11** [65.70-78.13] | 65.71 / 72.81 / 78.07 / 71.66 | 13.36 / 21.81 |
| 22 GiB, VRAM reserve 256 MB | 1.0.1 | 73.24 [67.14-78.74] | 67.22 / 74.04 / 78.68 / 72.56 | 13.20 / 21.55 |

22 GiB is faster still but is not a recommended setting: see [the trade-off](#ram-given-to-the-experts). The
17 GiB and 21 GiB rows differ by two settings at once (4 GiB more arena, 768 MB less VRAM reserve) and by the binary.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/chart-domain-dark.svg">
  <img alt="Generation speed by kind of prompt at 21 GiB with a 256 MB VRAM reserve and learnt statistics, median of 3 runs: code 65.71, French 72.81, story 78.07, mathematics 71.66 tokens/s; all prompts 72.11" src="img/chart-domain-light.svg" width="100%">
</picture>

**Domains** (every prompt of the 21 GiB run grouped by kind; learnt statistics / fresh installation, tokens/s):
code 65.79 / 61.64, mathematics 71.65 / 64.63, conversation 74.48 / 65.85, French 72.83 / 62.55, creative writing
78.07 / 65.03, science explanation 72.96 / 63.11, summarisation 67.64 / 54.89, structured output (JSON) 64.41 /
53.04, practical advice 73.75 / 63.58. The conversation is a real 5-turn exchange of 338 tokens (3 of its 4 learnt
runs used; one was flagged). Fresh-installation cells are 1 run per prompt.

## RAM given to the experts

The single largest factor. By default the engine pins the available RAM minus 3 GiB
([USAGE.md](USAGE.md#choosing-how-much-ram-the-experts-get)). Prompt `code`, 256 tokens, learnt statistics, 3 runs
per point. Two VRAM reserves and two binaries are in this table: compare rows of the same reserve.

| `--ram-gb` | VRAM reserve | Version | RAM arena | Experts in RAM / VRAM | Tokens/s | SSD misses per token |
|---|---|---|---|---|---|---|
| 6 | 1024 MB | 1.0 | 6.4 GB | 1,927 / 2,528 | 32.15 [32.11-32.16] | 25.1 |
| 12 | 1024 MB | 1.0 | 12.9 GB | 3,855 / 2,528 | 47.68 [47.60-47.76] | 11.5 |
| 17 | 1024 MB | 1.0 | 18.3 GB | 5,461 / 2,528 | 57.77 [57.73-57.93] | 6.6 |
| engine default (20.6 GiB, 23.9 GiB free) | 1024 MB | 1.0 | 22.1 GB | 6,619 / 2,528 | 63.45 [63.36-63.50] | 5.1 |
| engine default (20.93 to 21.57 GiB, 24.35 to 24.87 GiB free) | 1024 MB | 1.0.1 | 22.5 to 23.2 GB | 6,724 to 6,930 / 2,560 | 65.11 [64.43-65.44] | 5.2 |
| 21 | 256 MB | 1.0.1 | 22.5 GB | 6,746 / 2,784 | 65.71 [65.70-65.79] | 5.2 |
| 22 | 256 MB | 1.0.1 | 23.6 GB | 7,067 / 2,784 | 67.22 [67.14-67.25] | 4.9 |
| 22.5 | 256 MB | 1.0.1 | 24.2 GB | 7,228 / 2,784 | 67.88 [67.43-67.91] | 4.8 |

From a fresh installation (first run, version 1.0, 1 run per point): 29.76 tokens/s at 6 GiB, 46.70 at 12, 56.50 at
17 and 59.76 at the 20.6 GiB default arena. The default arena depends on what else runs: with a browser open it is
smaller. On this 32 GB machine a 6 GiB arena makes generation about 45 % slower than 17 GiB; between 17 GiB and the
default arena, each GiB was worth about 0.4 ms per token (version 1.0).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/chart-memory-dark.svg">
  <img alt="Generation speed against the RAM given to the experts, prompt code, median of 3 runs: with the default 1024 MB VRAM reserve (version 1.0) 32.15 tokens/s at 6 GiB, 47.68 at 12 GiB, 57.77 at 17 GiB; at default settings (1.0.1, arena chosen by the engine, median 21.48 GiB) 65.11; with a 256 MB VRAM reserve (1.0.1) 65.71 at 21 GiB, 67.22 at 22 GiB, 67.88 at 22.5 GiB" src="img/chart-memory-light.svg" width="100%">
</picture>

**The trade-off above 21 GiB.** On a 32 GB machine a larger arena still makes generation a little faster, but long
prompts can no longer count on the ingestion pass. The pass runs only when the RAM available before it covers the
host memory it plans (0.75 to 0.88 GB at 4K) plus `--ingest-keep-gb` (1.5 GB). At 21 GiB, a 66,066-token prompt had
3.35 GB available before the pass and at least 2.61 GB during it. At 22 GiB, with 24.85 GiB available at the start,
a 4,113-token prompt still went through the pass (6.44 s, 638.9 tokens/s) but had only 2.60 GB before it and 1.94 GB
at the lowest; with a little less free RAM, or a longer prompt (larger plan), the pass is refused and the prompt is
fed token by token, about ten times slower. Longer prompts at 22 GiB were not tried. 21 GiB is the largest setting
measured with every feature working.

**The VRAM reserve.** Probes on version 1.0 (prompt `code`, 256 tokens, learnt statistics, **single runs**, nothing
else running, no display or driver event in any of them):

| `--ram-gb` | `--vram-reserve-mb` | Experts in VRAM at load | Tokens/s |
|---|---|---|---|
| 21 | 1024 (default) | 2,568 | 64.35 |
| 21 | 512 | 2,720 | 65.22 |
| 21 | 256 | 2,809 | 66.11 |
| 21.5 | 256 | 2,809 | 66.55 |
| 22 | 256 | 2,809 | 67.38 |
| 22 | 192 | 2,829 | 67.43 |
| 22 | 128 | 2,849 | 67.29 |
| 22.25 | 256 | 2,809 | 67.50 |
| 22.5 | 256 | 2,784 | 67.73 |

Nothing measurable was gained below 256 MB, so 256 MB is the reserve of the maximum configuration. The card drives
the display: when and when not to lower the reserve is in [USAGE.md](USAGE.md#using-all-the-memory).

## How often the SSD is needed

A token routes 280 experts (28 layers x 10). The engine counts, for every routed expert lookup of the generation,
where it was found. Pooled over the 12 runs of each generation set (856,800 lookups per set, learnt statistics):

| Setting | Experts held in VRAM and RAM (of 14,336) | VRAM | RAM | SSD, demand read | SSD, read already in flight (lookahead) | Without a demand read | Misses per token |
|---|---|---|---|---|---|---|---|
| 21 GiB, reserve 256 MB (1.0.1) | 9,530 = 66.48 % | **67.40 %** | **31.12 %** | **1.40 %** | 0.07 % | **98.59 %** | 3.92 |
| default settings (1.0.1) | median 9,436 = 65.82 % (9,284 to 9,501) | 65.62 % | 32.87 % | 1.42 % | 0.09 % | 98.58 % | 3.97 |
| 22 GiB, reserve 256 MB (1.0.1) | 9,851 = 68.71 % | 67.40 % | 31.23 % | 1.32 % | 0.05 % | 98.68 % | 3.69 |
| 17 GiB, reserve 1024 MB (1.0) | 7,989 = 55.72 % | 65.46 % | 32.08 % | 1.97 % | 0.49 % | 98.03 % | 5.53 |

Per prompt at 21 GiB (VRAM / RAM / demand read / in flight): `code` 60.66 / 37.25 / 1.85 / 0.25 %, `fr` 64.70 /
33.94 / 1.36 / 0.00 %, `math` 67.41 / 31.08 / 1.46 / 0.05 %, `story` 76.85 / 22.22 / 0.93 / 0.00 %. The same four
prompts from a fresh installation (1 run each): 52.38 / 45.46 / 1.76 / 0.40 %.

So with 2,784 experts in VRAM and 6,746 in RAM (two thirds of the routed experts), **98.59 % of the lookups were
served without a demand read from the SSD**: 3.92 misses per generated token on average. An expert that a lookahead
read is still fetching when it is needed is not a miss but is not in memory either. With learnt statistics more of
the traffic is served from VRAM (67.40 % against 52.38 % from a fresh installation), which is what makes the
GPU-side work cheaper.

## Fresh installation, learnt statistics and new topics

The engine places experts from the usage file it learns as it runs (`usage.bin` next to `nc.exe`). A fresh
installation has none (the expert file is assumed built; see [the reference](#the-reference)).

- **Ten held-out prompts** written for the suite, which no statistics had seen (code in two languages, mathematics,
  science, conversation, French, a summary, JSON, a poem, advice), 21 GiB, reserve 256 MB, 256 tokens, 1 run each:
  63.21 tokens/s [53.04-66.04] from a fresh installation, 70.30 [64.41-77.11] from the learnt statistics (17 GiB,
  1.0: 59.02 and 61.98). Statistics learnt on other prompts carry over, most for summaries (54.89 to 67.64) and
  structured output (53.04 to 64.41), the slowest from a fresh start. The four standard prompts from a fresh
  installation: 63.46 [59.07-66.11].
- **Cold and warm start**, held-out prompt `h_science`, 300 tokens, 2 runs each (each start run for 100 and 300
  tokens with the same seed; the first tokens are identical, so the rate of tokens 101 to 300 is the difference):

| Start | Setting | Tokens/s, all 300 | First 100 tokens | Tokens 101 to 300 | SSD misses per token, first 100 / after | Time to first token |
|---|---|---|---|---|---|---|
| cold: no usage file | 21 GiB, 256 MB | 64.40 | 58.08 | 68.07 | 5.5 / 4.2 | 2.66 s |
| warm: statistics of 8 teaching runs | 21 GiB, 256 MB | 73.56 | 73.59 | 73.55 | 3.7 / 3.5 | 1.35 s |
| cold | 17 GiB, 1024 MB (1.0) | 60.19 | 53.77 | 63.98 | 7.3 / 4.8 | 3.04 s |
| warm | 17 GiB, 1024 MB (1.0) | 64.42 | 61.96 | 65.71 | 5.4 / 4.9 | 1.64 s |

The first 100 tokens of a new topic are the slow ones: misses concentrate there, before the placement has followed
the conversation (the engine promotes the hottest experts from RAM to VRAM as it runs, 2 per token, 4 when many
experts come from the SSD).

## Prompt ingestion

Prompts of 150 tokens or more go through the layer-major pass inside the engine (`--ingest auto`, the default of
`run`, chat turns, `bench` and `serve`). All figures below use the engine's default ingestion options: the pass takes
its VRAM from the expert slab, uses the token engine's accumulation order (`--gemm-order mv`), one set of expert
slots (`--ingest-sets 1`) and takes each expert from where it is (`--ingest-source tiers`: the slab in place, the RAM
arena converted for the GPU, the SSD for the rest). Prompts are built from this repository's own source files by
`bench\longctx.py`; learnt statistics.

| Prompt | Setting | Ingestion | Tokens/s | Time to first token | Generation right after | Runs | Source |
|---:|---|---|---:|---:|---:|---|---|
| 4,113 tokens | 21 GiB, 256 MB (1.0.1) | layer-major pass | 618.3 | 6.70 s | 62.09 tokens/s (128 tokens) | 1 | suite, request shape |
| 16,394 tokens | 21 GiB, 256 MB (1.0.1) | layer-major pass | 1,205.0 | 13.66 s | 69.69 (512 tokens) | 1 | suite, request shape |
| 66,066 tokens | 21 GiB, 256 MB (1.0.1) | layer-major pass | 1,275.3 | 51.86 s | 61.29 (256 tokens) | 1 | suite, request shape |
| 258,924 tokens | 21 GiB, 256 MB (1.0.1) | layer-major pass, in two processes | 1,109 | 233.37 s of ingestion | 43.90 (64 tokens) | 1 | `nc run`, beside the suite |
| 4,113 tokens | default settings (1.0.1) | layer-major pass | 620.6 | 6.68 s (13.52 s on the first run) | 59.79 (64 tokens) | 2 | `nc bench --ids-file` |
| 16,394 tokens | default settings (1.0.1) | layer-major pass | 1,200.2 | 13.72 s | 56.55 (64 tokens) | 1 | `nc bench --ids-file` |
| 66,066 tokens | default settings (1.0.1) | layer-major pass | 1,272.0 | 52.00 s | 55.38 (64 tokens) | 1 | `nc bench --ids-file` |
| 1,020 tokens | 17 GiB (1.0) | layer-major pass | 198 | 5.20 s | 53.3 (64 tokens) | 3 | suite, long context |
| 1,020 tokens | 17 GiB (1.0) | token steps (`--ingest steps`) | 62.1 | 16.44 s | 43.4 | 3 | suite |
| 4,113 tokens | 17 GiB (1.0) | layer-major pass | 585 | 7.09 s | 52.8 (64 tokens) | 3 | suite |
| 4,113 tokens | 17 GiB (1.0) | token steps | 65.6 | 62.66 s | 44.6 | 3 | suite |
| 16,394 tokens | 17 GiB (1.0) | layer-major pass | 1,195 | 13.79 s | 50.8 (64 tokens) | 2 | suite |
| 66,066 tokens | 17 GiB (1.0) | layer-major pass | 1,270 | 52.08 s | 53.3 (256 tokens) | 1 (two more: 52.1 s each) | suite, request shape |
| 130,407 tokens | 17 GiB (1.0) | layer-major pass | 1,250 | 104.4 s | 43.4 (64 tokens) | 1 | `nc run`, beside the suite |
| 258,924 tokens | 17 GiB (1.0) | layer-major pass, in two processes | 1,138 | 227.52 s of ingestion | 33.24 (64 tokens) | 1 | `nc run`, beside the suite |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/chart-ingestion-dark.svg">
  <img alt="Prompt ingestion speed inside the engine against prompt length, logarithmic axis: at 21 GiB with a 256 MB VRAM reserve (1.0.1) 618 tokens/s at 4K, 1,205 at 16K, 1,275 at 64K, 1,109 at 256K (two processes); at 17 GiB (1.0) 198 at 1K, 585 at 4K, 1,195 at 16K, 1,268 at 64K, 1,250 at 128K, 1,138 at 256K; token steps 62.05 and 65.65 tokens/s" src="img/chart-ingestion-light.svg" width="100%">
</picture>

- **The 256K rows** were fed in two processes through a session file (the first half of the ids, saved, then loaded
  by a second process that ingested the second half and generated): 109.71 + 123.66 s at 21 GiB (129,461 and 129,463
  tokens), 103.72 + 123.80 = 227.52 s at 17 GiB. The engine used the same 4 segments it would have used in one
  process; the second model load and the session save and load (under 1 s) are left out. It is a measurement of the
  ingestion, not of one user request. At 21 GiB the whole was 2.6 % slower, all of it in the first process (single
  runs; not explained).
- **Memory during the pass at 21 GiB:** 3.35 GB of RAM available before the pass and at least 2.61 GB during it at
  66,066 tokens; 3.57 / 2.73 GB and 3.60 / 2.69 GB in the two 256K processes. At default settings: 2.92 to 3.04 GB
  before the pass, at least 2.18 GB during it. The pass shrank the expert slab from 2,784 to 928 (first 256K process)
  and 704 slots (second), and the slab grew back to 2,592 and 2,400 after it. The smallest free VRAM the engine saw
  was 0.28 to 0.50 GB; `nvidia-smi`, sampled every 0.7 s, never showed less than 955 MiB. No display or driver event.
- **A first long prompt can take twice as long.** At default settings the first 4K prompt of a series took 13.24 and
  13.52 s (two series), the next one 6.65 and 6.68 s. The warm-up token was normal (0.26 s), so this is not the
  driver translating kernels; the extra time is on the host side of the pass (conversion of RAM-resident experts:
  21.68 s of CPU time against 12.71 s). It was seen after runs with a smaller arena; the cause is not known. The 4K,
  16K and 64K prompts of the 21 GiB suite were all normal.
- **Below 150 tokens** prompts are fed token by token. At 1,020 tokens the pass is already 3.2 times faster to the
  first token than token steps (17 GiB, 1.0); the crossover itself was not measured on the final engine (the threshold
  comes from development measurements of an earlier token path).
- **At 4K the pass waits for the SSD** (17 GiB, 1.0): about 6,500 expert records (21.8 GB) are read for a 4K prompt
  and the pass waits 3.6 to 3.9 s for them. A quiet machine that has run the binary before: 6.99 to 7.13 s of
  ingestion (4 runs, fresh start). `--gemm-order seq` is 5 to 6 % faster there (6.59 to 6.75 s) but its results are
  further from the token path's. A second 4K prompt in the same process takes 6.2 s, because more of its experts are
  already in RAM.
- **Against the standalone program** measured during development (515 tokens/s at 4K, 1,724 to 1,792 at 16K and
  64K, 1,544 at 255K): inside the engine the pass shares the VRAM with the expert slab, so experts the slab held must
  be moved out and read again, and the default `mv` order costs about 30 % from 16K on; at 4K the engine is faster
  because it takes RAM-resident experts from the arena instead of the SSD.
- **Learnt statistics make the pass about 1 s slower from 16K on** (17 GiB, 1.0): moving the slab's placed experts
  out before the pass takes 0.65 to 0.86 s instead of 0.03 s. From a fresh start: 13.24 s at 16K, 51.1 to 51.2 s at
  64K.
- **Generation right after a long prompt is slower for the first tokens**, because the pass shrank the slab and the
  attention caches took part of it: at 21 GiB, 62.09 tokens/s over the 128 tokens after 4K and 61.29 over 256 tokens
  after 64K, against 72.11 after the short prompts (different texts, so only a rough comparison); at 17 GiB (1.0),
  52.8 to 55.9 tokens/s over the first 64 to 128 tokens after a 1K to 4K prompt with learnt statistics, 33 to 41 from
  a fresh start. The slab fills again as generation goes on (69.69 tokens/s over 512 tokens after 16K at 21 GiB).
- **The first long prompt after a new build** took about 8 s longer at 4K in an emulation (17 GiB, 1.0): with the
  NVIDIA driver's kernel cache disabled for one process (`CUDA_CACHE_DISABLE=1`), 15.5 s instead of 7.0 s at 4K and a
  warm-up token of 1.7 s instead of 0.3 to 0.5 s; the driver keeps the translated kernels in its cache, so later
  prompts take the normal time. The real first run of a new build was not reproduced.

## Context length

The engine's context window is 262,144 tokens, the largest context it is configured and validated for; the largest
context reached in generation is **258,987 tokens** (the 258,924-token prompt above, then 64 generated tokens). The
attention caches take their VRAM from the expert slab as the context grows: 1.36 GB of FP8 caches at 259K tokens.
Generation after the prompt, at 21 GiB with a 256 MB reserve: 43.90 tokens/s at 259K (slab 2,400 experts after the
prompt; lookups 23.9 % from VRAM, 70.1 % from RAM, 4.2 % demand reads, 11.76 misses per token against 3.92 after a
short prompt). At 17 GiB (1.0): 53 tokens/s at 66K, 43 at 130K, 33 at 259K (slab 2,144 experts after the prompt,
22.19 misses per token), with at least 1.21 GB of VRAM free in every long run. The slab grows back at the next
conversation.

## Resources

Per run, from the process and the engine's report:

| Run | Peak RAM (working set) | Peak commit | RAM arena (pinned) | Engine VRAM | Peak VRAM used (whole GPU) | Smallest free VRAM | Expert bytes read from the SSD per generated token |
|---|---|---|---|---|---|---|---|
| `code`, 21 GiB, 256 MB | 22.8 GB | 38.6 GB | 22.5 GB | 15.45 GB | 15.71 GB | 0.34 GB | 21.4 MB |
| 64K request, 21 GiB, 256 MB | 23.6 GB | 39.1 GB | 22.5 GB | 15.48 GB | 15.71 GB | 0.30 GB | 23.6 MB |
| `code`, 22.5 GiB, 256 MB | 24.4 GB | 40.2 GB | 24.2 GB | 15.45 GB | 15.71 GB | 0.34 GB | 18.1 MB |
| `code`, default settings | 23.3 GB [22.8-23.4] | 38.3 GB | 23.1 GB | 14.70 GB | 14.90 GB | 1.09 GB | 21.8 MB |
| `code`, 17 GiB (1.0) | 18.5 GB | 33.5 GB | 18.3 GB | 14.59 GB | 14.90 GB | 1.15 GB | 35.8 MB |
| 64K request, 17 GiB (1.0) | 19.3 GB | 34.0 GB | 18.3 GB | 14.62 GB | 14.90 GB | 1.12 GB | 42.2 MB |

SSD bytes per token at 21 GiB for the other prompts: `fr` 12.7 MB, `story` 8.7 MB, `math` 14.7 MB. The smallest
free VRAM is the smallest of the `nvidia-smi` samples (every 2 s) and of what the engine itself saw at the end of the
run and during a pass. No display or driver event occurred in any run. The suite's free-RAM check asks for the arena
plus `-RamMarginGb` (4.5 GB by default; 1.9 GB for the maximum configuration on this empty machine), plus 1.5 GB more
before a prompt of 32K tokens or more.

## Determinism and sessions

Runs with the same prompt, seed, token budget and ingestion option generated the same token ids in every group of
repeated runs: 17 groups at 21 GiB (up to 7 runs per group, at 21 and 22.5 GiB, from a fresh start and from learnt
statistics), 4 at default settings and 4 at 22 GiB, and all 25 hashes equal those of the first run (version 1.0, 22
groups at 6, 12 and 17 GiB and the default arena; for example `code`, seed 1101: `45a502cdba7f4d9a`). In the first
run, `--ingest steps` and the pass gave the same tokens at 1K and 4K (a near-tie could make them differ:
[CORRECTNESS.md](CORRECTNESS.md#reproducibility)), and a session saved at token 128 at 17 GiB and loaded at 6 GiB in
another process continued identically (save 0.01 s, load 0.06 s, 32.7 MB).

## Thread placement and live statistics

**Thread placement** (`--thread-placement on`, the default): the engine thread runs on the last usable core, the
other expert threads on the cores between, and the first core is left to the system. Paired series on the
release engine (version 1.0), 500 tokens per run, two passes in opposite orders, four conversations, 8 runs per arm,
17 GiB:

| Placement | ms per generated token | Tokens/s |
|---|---|---|
| on (default) | 15.51 | 64.59 |
| off (the earlier fixed placement: engine thread on logical CPU 0) | 16.18 | 61.94 |

The gain, about 0.6 ms per token, comes entirely from the engine thread leaving logical CPU 0 (leaving the first core
free of expert threads is worth nothing measurable). Why CPU 0 is slower (Windows may handle the GPU's interrupts
there) was not measured. At the default arena (two conversations) the gain was 0.48 to 0.59 ms. Configurations to
avoid: `--threads 20` on these 16 logical CPUs ran at 13.9 tokens/s against 37.5 (8 GiB arena); placement off under
a process mask without CPU 0 at 5.8 tokens/s.

**Live statistics** (`GET /health` and `usage.engine`, [USAGE.md](USAGE.md#live-statistics)): the same 300-token
request twelve times with a fixed seed gave 17.84 ms per token without polling, 17.96 with one `/health` request per
second and 18.00 with about 12,000 per second: at or below the noise of the measurement.

## Development measurements

Measured during development on an earlier binary, with a usage file recorded on other conversations and four
500-token conversations. They are not on the same basis as the tables above; they are kept because no final run
measured the expert file switched off.

| Configuration | Tokens/s (mean of four conversations) |
|---|---:|
| 17 GiB arena, expert file | 62.1 |
| 17 GiB arena, expert file switched off | 58.4 |
| 6 GiB arena, expert file | 35.6 |
| 6 GiB arena, expert file switched off | 30.7 |

So the expert file made generation 6 % faster at 17 GiB and 16 % faster at 6 GiB, with identical output. Other
gains measured during development, described in [HOW-IT-WORKS.md](HOW-IT-WORKS.md): lossless 12-bit packing (1.3 to
1.4 ms per step on the engine floor), speculative reads (1 to 4 % depending on the miss rate), placement by
conversations once the usage file holds 8 of them (4.8 % on an earlier binary). The canonical expert arithmetic costs
about 0.2 ms per token.

## What makes the numbers vary

- **Free RAM.** See [above](#ram-given-to-the-experts): the default arena follows the free RAM, and the maximum
  configuration needs an empty machine.
- **Other programs.** Anything using the CPU, the SSD or the GPU slows the engine. During development one run of a
  conversation disturbed by other SSD activity fell to 48 tokens/s, against 64 to 67 undisturbed. A game or a video
  editor also takes VRAM, and the engine then has fewer expert slots from the start.
- **The text itself.** The four reference prompts range from 65.70 to 78.13 tokens/s at the maximum configuration:
  some topics use a smaller set of experts.
- **The usage file**, and the first tokens of a new topic: see
  [above](#fresh-installation-learnt-statistics-and-new-topics).
- **Context length** and the tokens right after a long prompt: see [Prompt ingestion](#prompt-ingestion) and
  [Context length](#context-length).
- **Variation between runs** of the same configuration is under 1 % on a quiet machine (most rows above).

## Open points

- One machine. No other GPU, CPU, amount of RAM or SSD was measured; thread placement was measured on one 8-core
  Zen 5 only (hybrid processors, processors with two core complexes and hyper-threading switched off are untested).
- The first long prompt of a series sometimes takes twice the usual time (above); the cause is not known.
- Generation right after a long prompt is slower for the first tokens (above); the slab refill is not tuned for it.
- An explicit `--threads` above the number of usable logical CPUs is accepted without a warning and is much slower.
- Not measured at the maximum configuration: the context and session scenarios, the 1K prompt and token steps, the
  128K prompt (17 GiB figures above), the four-prompt set at 22.5 GiB (only `code`), prompts longer than 4K at 22
  GiB, and ingestion at default settings within the suite (single runs above). No same-arena speed comparison of
  1.0 and 1.0.1 was made; their outputs are identical.
- The 256K figures were measured over two processes, and the first run of a new build only by emulation.
- Fidelity ([CORRECTNESS.md](CORRECTNESS.md)) was measured on version 1.0; 1.0.1 changes no arithmetic.
- The quick and full profiles of the suite were not run on the release binary, and the expert file's speed-up comes
  from development measurements.

## Reproducing the figures

### The benchmark suite

`bench\run_bench.ps1` runs `nc run` (and `nc bench` for the request shapes) with fixed prompts, seeds and token
budgets, one engine process at a time, and keeps every run's JSON report. Before it starts it checks free RAM, free
VRAM, free disk space and its input files, and it refuses (after waiting up to 2 minutes) rather than push the
machine into swapping. It writes only inside its output folder. The runs of the reference, from the repository
root, each starting from the same learnt statistics (`work\usage_warm.bin` of a first run that has the coldwarm
scenario; the 21 GiB run rebuilds a byte-identical file):

```powershell
# the maximum configuration: 21 GiB arena, 256 MB VRAM reserve, 22.5 GiB as the extra sweep point. -RamMarginGb 1.9:
# the RAM that must be free beyond the arena before each run (the default 4.5 would refuse 21 GiB on 32 GB)
powershell -NoProfile -ExecutionPolicy Bypass -File bench\run_bench.ps1 -Profile standard -Engine dist\nc.exe `
    -Checkpoint D:\models\nano -RamGb 21 -EngineArgs '--vram-reserve-mb 256' -RamMarginGb 1.9 -RamSweep 22.5 `
    -Scenarios gen,memory,shapes,heldout,domain,coldwarm,determinism `
    -UsageFile C:\nc-bench\usage_warm.bin -OutDir bench\results\max-21

# default settings: no --ram-gb, no extra option, the default margin
powershell -NoProfile -ExecutionPolicy Bypass -File bench\run_bench.ps1 -Profile standard -Engine dist\nc.exe `
    -Checkpoint D:\models\nano -RamGb default -Scenarios gen `
    -UsageFile C:\nc-bench\usage_warm.bin -OutDir bench\results\default

# 22 GiB (generation only)
powershell -NoProfile -ExecutionPolicy Bypass -File bench\run_bench.ps1 -Profile standard -Engine dist\nc.exe `
    -Checkpoint D:\models\nano -RamGb 22 -EngineArgs '--vram-reserve-mb 256' -RamMarginGb 1.9 -Scenarios gen `
    -UsageFile C:\nc-bench\usage_warm.bin -OutDir bench\results\max-22

# the first run (version 1.0): A from a fresh installation (its 8 teaching runs write work\usage_warm.bin), then C
powershell -NoProfile -ExecutionPolicy Bypass -File bench\run_bench.ps1 -Profile standard -Engine dist\nc.exe `
    -Checkpoint D:\models\nano -RamGb 17 -UsageFile none -OutDir bench\results\std-A
powershell -NoProfile -ExecutionPolicy Bypass -File bench\run_bench.ps1 -Profile standard -Engine dist\nc.exe `
    -Checkpoint D:\models\nano -RamGb 17 -UsageFile bench\results\std-A\work\usage_warm.bin -OutDir bench\results\std-C
```

Close every program first: the maximum configuration was measured with 24.1 to 24.9 GiB available. The runs above
also passed `-ExpertFile` with the path of the expert file (the default `auto` finds the same `data\experts.ncx`)
and `-GpuLockScript` (one GPU job at a time on the development machine), which change no figure. `-EngineArgs` and
`-RamMarginGb` are recorded in the results' `env.json` (`engine_args`, `ram_margin_gb`) and printed in `summary.md`.

| Profile | Duration on the development machine | What it runs |
|---|---|---|
| `quick` (default) | about 6 to 7 minutes, the script's estimate (15 runs without a usage file, 17 with one; not timed on the release binary) | prompts `code` and `fr`, 128 tokens, 1 run; one memory point; 1K and 4K prompts; the 4K request; 2 held-out prompts; the conversation; one cold and one warm run; determinism |
| `standard` | 30 to 34 minutes measured (69 to 83 runs) for every scenario; 24.5 minutes for the 61 runs of the maximum configuration | the four prompts x 3, 256 tokens; memory sweep 6 / 12 GiB / the default; 1K, 4K and 16K prompts; three request shapes (4K / 128, 16K / 512, 64K / 256); ten held-out prompts from both starts; the conversation; cold and warm after 8 teaching runs; one session pair |
| `full` | about 2 hours, the script's estimate (not run) | the four prompts x 5, 512 tokens; sweep 4 / 6 / 9 / 12 / 15 GiB / the default; prompts up to 128K tokens; more repeats |

- **Engine**: `-Engine FILE`; default `dist\nc.exe`, then `build\nc.exe`, then `nc.exe` on the PATH.
- **Arena**: every run except the memory sweep uses `-RamGb X`; by default min(17, free RAM - `-RamMarginGb`) GiB, so
  a busy machine is measured at a smaller arena (the summary prints the value used); `-RamGb default` gives no
  `--ram-gb` at all.
- **Extra engine options**: `-EngineArgs '...'`, added to every run. Figures measured with extra options are not
  default-settings figures.
- **Usage file**: `-UsageFile auto` (default) starts every run from a fresh copy of the `usage.bin` next to the
  engine, if there is one; `none` measures a fresh installation; or give a path. The original is never modified.
- **Expert file**: `-ExpertFile auto|off|PATH`, with the engine's own rule by default.
- **Prompts**: `bench\prompts\` holds the standard prompts (`code` seed 1101, `fr` 2203, `story` 3307, `math` 4409;
  effort `low` for `story`, `high` for the others), the conversation and the ten held-out prompts. The long prompts
  are assembled at run time from the repository's own `src\` files and counted with the engine's tokenizer
  (`bench\longctx.py`).
- **Python 3.8+** (`python` or `py -3` on the PATH, or `-Python`) is needed for the long prompts, the conversation
  and the summary.
- **Disturbed runs**: a run during which other programs used more than one CPU core on average (`-BusyCores`) is
  flagged and left out of the statistics, not repeated. Close everything you can before a measurement.
- **Results**: the output folder holds every run's report and console output, `summary.md` (ending with a block for the
  README; `python -I bench\summarize.py <folder> --readme README.md` writes it in place, between the README's two
  marker comments) and `summary.json`; `python -I bench\plot.py <folder>\summary.json --out docs\img` draws the
  charts. The README's table is a hand-trimmed version of that block, with both configurations side by side.

The 128K and 256K prompts were made by the suite's prompt builder and run with `nc run --prompt-file` (128K) or
`--ids-file` (256K, in two halves with `--save-session` and `--load-session`):

```powershell
python -I bench\longctx.py --repo . --engine dist\nc.exe --ckpt D:\models\nano --out C:\nc-bench\long --sizes 65536,131072,258048
# 256K at the maximum configuration, two processes (the ids of the 258,048-token prompt split in two halves)
dist\nc.exe run --ram-gb 21 --vram-reserve-mb 256 --max-tokens 0 --ids-file part1.ids --save-session C:\nc-bench\half.ses `
    --usage C:\nc-bench\usage_run.bin --json C:\nc-bench\part1.json
dist\nc.exe run --ram-gb 21 --vram-reserve-mb 256 --load-session C:\nc-bench\half.ses --ids-file part2.ids `
    --max-tokens 64 --seed 5501 --usage C:\nc-bench\usage_run.bin --json C:\nc-bench\part2.json
```

Everything else (scenarios, columns, flags, sharing results):
[bench/README.md](../bench/README.md).

### By hand

The conditions of the suite's generation runs (from the repository root):

```powershell
New-Item -ItemType Directory -Force C:\nc-bench | Out-Null
Copy-Item dist\usage.bin C:\nc-bench\usage_start.bin                  # once: a fixed starting point (exists after a first run)
Copy-Item C:\nc-bench\usage_start.bin C:\nc-bench\usage_run.bin -Force # before every run
dist\nc.exe run --prompt-file bench\prompts\code.txt --seed 1101 --effort high --max-tokens 256 `
    --ram-gb 21 --vram-reserve-mb 256 --usage C:\nc-bench\usage_run.bin --json C:\nc-bench\code_21.json
```

- The other prompts: `fr.txt` (seed 2203, effort high), `story.txt` (3307, low), `math.txt` (4409, high). For a
  fresh start, leave out the two copies and give `--usage` a path that does not exist yet. For default settings,
  leave out `--ram-gb` and `--vram-reserve-mb`.
- Fix the arena (`--ram-gb`) so that runs are comparable; the default arena depends on what else is running.
- Give every run the same starting usage file (a copy): every run updates the file it is given.
- Read `generation: ... tokens/s` at the end of the output, or `gen_tps` and `misses_per_token` in the JSON report
  ([what they measure](#what-the-figures-measure)); its `foreign_other_cpu_s` (CPU time used by other programs during
  the measured window) tells you whether something else was running.
- Run each configuration at least twice, alternating the order (A, B, B, A), and discard runs that other programs
  disturbed.
- `nc bench --tokens 128 --repeat 3 --usage C:\nc-bench\scratch.bin` is a quick greedy check; its later passes find
  the experts already in memory and are faster than a real conversation.

## Being studied

None of these changes the generated tokens, none is in this release, and none has a measured gain inside the engine
yet; they are not promises: a two-pass output head (8-bit screening with a proven error bound, then an exact pass;
expected saving about 0.3 ms per token), fewer kernel launches per token, starting the CPU expert work earlier in each
layer, smaller expert records by dropping all-zero hidden units, and refilling the expert slab faster after a long
prompt.
