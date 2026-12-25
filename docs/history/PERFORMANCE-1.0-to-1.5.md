# Performance of the versions 1.0 to 1.5

The measurements of the versions before 1.6.0, as they were published, each with its conditions. **The newest series, of real tasks, long
prompts and long answers, is in [PERFORMANCE.md](../PERFORMANCE.md).** Most speeds here come from four short prompts of 77 to 132 tokens with
256 generated tokens, from statistics that were taught with these same prompts, and in the newer series with 20 GiB of RAM for the experts. They compare
versions and settings with each other; they do not show what a user gets with a long prompt or a long answer.

"Now", "not measured" and "open" are meant as of 1.5.0. Commands are run from the root of the repository.

## Contents

- [The reference](#the-reference)
- [What the figures measure](#what-the-figures-measure)
- [Generation](#generation)
- [RAM given to the experts](#ram-given-to-the-experts)
- [How often the SSD is needed](#how-often-the-ssd-is-needed)
- [Fresh installation, learnt statistics and new topics](#fresh-installation-learnt-statistics-and-new-topics)
- [The library of routings](#the-library-of-routings)
- [The table of embedding rows](#the-table-of-embedding-rows)
- [Prompt ingestion](#prompt-ingestion)
- [Context length](#context-length)
- [Contexts beyond 262,144 tokens](#contexts-beyond-262144-tokens)
- [Resources](#resources)
- [Determinism and sessions](#determinism-and-sessions)
- [Thread placement and live statistics](#thread-placement-and-live-statistics)
- [Development measurements](#development-measurements)
- [The speculative head](#the-speculative-head)
- [What the changes of 1.4.0 were worth](#what-the-changes-of-140-were-worth)
- [What the changes of 1.3.0 were worth](#what-the-changes-of-130-were-worth)
- [What the changes of 1.2.0 were worth](#what-the-changes-of-120-were-worth)
- [What makes the numbers vary](#what-makes-the-numbers-vary)
- [Open points](#open-points)
- [Reproducing the figures](#reproducing-the-figures)
- [Being studied](#being-studied)

## The reference

The tables below are the full results of the benchmark runs behind the README of each version, plus a few measurements made beside them
on the same binary. Each table says which version it measured: **1.5.0**
rows come from a short series with the 1.5.0 engine (25 December 2026); 1.6.0 is in [PERFORMANCE.md](../PERFORMANCE.md); **1.4.0** rows come from the 1.4.0 benchmark runs and
include the [library of routings](#the-library-of-routings) unless they say otherwise; **1.3.0** rows come from the 1.3.0
benchmark runs, unless they name an earlier build; **1.2.0** rows come from the 1.2.0 benchmark runs; **1.1.0** rows come from the
1.1.0 benchmark runs; **1.0.1** rows and sections were not measured again and are kept for comparison or because nothing replaced
them. Unless a section says otherwise:

- **Machine:** NVIDIA GeForce RTX 5070 Ti 16 GB (15.9 GiB reported, PCIe gen 5 x16; it also drives
  the display), AMD Ryzen 7 9800X3D (8 cores / 16 threads, Zen 5, AVX-512), 32 GB DDR5-6000 (31.1 GiB usable),
  Sandisk PC SN5100S 1 TB NVMe SSD holding the model and the expert files, Windows 11, default power plan.
- **Binary, 1.5.0:** `nc.exe` built from the engine sources of 1.5.0 (SHA-256 `f565a989c8a88012...`; only version numbers changed
  since), everything else as for 1.4.0. The published program is built again after the documents were completed, so its SHA-256 is
  another one.
- **Binary, 1.4.0:** `nc.exe` 1.4.0, the default build, both expert files, the library of routings and the guess map in use, every
  option at its default except `--ram-gb`, `--vram-reserve-mb` and, where a table says so, `--mtp-spec on` or `--topics off`; the
  same learnt statistics file as before (SHA-256 of the measured binary `1801b38b8bb7c04f...`, driver 621.47). The published program
  is built again from the same engine sources after the documents were completed, so its SHA-256 is another one. 24 December 2026; RAM available at
  the start of a run: 23.7 to 24.1 GiB at 20 GiB, 23.6 to 24.4 at default settings, 23.0 to 23.5 at 17 GiB. 14 runs were left out
  because other programs used more than one core, all of them at 17 GiB. The rows of 8 runs have 2 per prompt, those of 12 have 3.
- **Not measured with 1.4.0:** 21.5, 12 and 6 GiB, `code` with the default VRAM reserve (the memory chart), the
  503-token, 128K and 256K prompts, a fresh installation, the domains, the held-out prompts, the cold and warm starts. Their
  earlier figures are kept, labelled with their version. None of them includes the library of routings.
- **Binary, 1.3.0:** `nc.exe` 1.3.0, the default build, both expert files in use, every option at its default except
  `--ram-gb`, `--vram-reserve-mb` and, where a table says so, `--mtp-spec on`; the same learnt statistics file as before
  (SHA-256 of the measured binary `9ad503a862461ee4...`, driver 621.47). The published program is built again from the same
  engine sources after the documents were completed, so its SHA-256 is another one. 23 December 2026; RAM available at the
  start: 23.7 to 24.6 GiB. 64 runs at 20 GiB, at 21.5 GiB and at default settings, none left out.
- **How that much RAM was free.** The PC was not restarted and no program was closed. Before each step the script asked
  Windows to take back the idle memory of the other programs (the Windows call `EmptyWorkingSet`). Without it only about 21.7
  GiB were available on this machine: the default arena would then have been smaller, and the default speed lower than in the
  tables below. The maximum configuration needs about 23.5 GiB.
- **1.3.0 at 12 and 17 GiB:** the same binary, some hours earlier on the same day, 21.8 to 21.9 GiB available at the start, 36
  runs, none left out.
- **Not measured with 1.3.0:** 6 GiB, long prompts at default settings and at 21.5 GiB, the 128K and 256K prompts, a fresh
  installation, the domains, the held-out prompts, the cold and warm starts. Their earlier figures are kept, labelled.
- **Binary, 1.2.0:** `nc.exe` 1.2.0, the default build, both expert files in use, every option at its default except
  `--ram-gb` and `--vram-reserve-mb`, the same learnt statistics file as before (SHA-256 of the measured binary
  `065836b17f244305...`, driver 621.47). Suite runs of 22 December 2026, at **20 GiB**: the generation scenario (12
  runs, none flagged), the three request shapes (one run each) and the prompt of a million tokens; the generation
  scenario at default settings, 4 prompts x 2 runs; `code` at 12 and 17 GiB, one run each. Two `code` runs at default
  settings were left out and run again: the first compiled GPU kernels (74.48 tokens/s), the second was disturbed by
  another program (82.32). The 1.1.0 binary ran `code` three times on the same day at 20 GiB: 74.07 tokens/s, against
  73.96 the day before. **21 GiB was not measured with 1.2.0**: the suite asks for 24.5 GiB of available RAM before
  such a run, and the machine had at most 24.22 GiB in five attempts. **Not measured again for 1.2.0** either: 6 GiB,
  the domains, the held-out prompts, the cold and warm starts and the session scenarios; their earlier figures are
  kept, labelled.
- **Binary, 1.1.0:** `nc.exe` 1.1.0, built by `build.ps1` from the 1.1.0 sources (SHA-256 of the measured binary
  `5238b2abd3f854b1...`), NVIDIA driver
  621.47, with both expert files (`data\experts.ncx` and `data\experts2.ncx`) in use in every
  run and every option at its default except `--ram-gb` and `--vram-reserve-mb`. Suite runs of
  21 December 2026 (`bench\run_bench.ps1 -Profile standard`, one scenario per suite): the generation
  scenario at the maximum configuration, 12 runs, none flagged; the generation scenario at default settings (no
  engine option, the suite's default RAM margin), 12 runs, 2 flagged and left out (other programs used 1.2 CPU cores
  during the prompt of one `code` run and during the generation of one `math` run), so `code` and `math` rest on 2
  runs each there; the memory sweep at 6, 12 and 17 GiB, 3 runs each (one 17 GiB run flagged, left out and run
  again); the three request shapes at the maximum configuration (4K: one run kept, two flagged and left out; 16K and
  64K: one run each). 24.6 to 25.0 GiB of RAM available at the start of the generation runs at the maximum, 23.8 to
  24.3 GiB at default settings. Every 1.1.0 run started from the same learnt statistics file as the 1.0.1 runs
  (below). **Not measured for 1.1.0:** 22 GiB, the 256K prompt and ingestion at default settings; their 1.0.1
  figures are kept below, labelled.
- **Binary, 1.0.1:** `nc.exe` 1.0.1, release build (SHA-256 `b4f13c3a15b0a3b0...`), driver 621.47, with the expert
  file `data\experts.ncx` in use in every run.
- **Two configurations.** **Maximum**: `--ram-gb 21 --vram-reserve-mb 256` for 1.0.1 and 1.1.0, `--ram-gb 20 --vram-reserve-mb
  256` for 1.2.0 to 1.5.0: a fixed arena and 256 MB of VRAM left to the desktop (since 1.3.0 the experts also fill the card up to
  512 MB of physically free memory). To compare the versions, use the 1.1.0 rows at 20 GiB. **Default settings**: no option; the
  engine sizes the arena itself (about the available RAM minus 3 GiB: 20.5 to 20.6 GiB in the 1.5.0 runs, 20.3 to 21.0 GiB in the
  1.4.0 runs, 21.2 to 21.3 GiB in the 1.3.0 runs, 20.1 to 20.8 GiB in the 1.2.0 runs, 20.5 to 21.1 GiB in the 1.1.0 runs, 21.1 to
  21.5 GiB in the 1.0.1 runs) and leaves 1024 MB of VRAM.
- **1.0.1 suite runs, 20 and 21 December 2026** (`bench\run_bench.ps1 -Profile standard`): at the maximum configuration,
  scenarios generation, request shapes, held-out prompts, domains, cold / warm and determinism, 55 runs, 1 flagged
  and left out (another program used 1.3 CPU cores during one teaching run); at default settings, the generation
  scenario, 12 runs, none flagged; at 22 GiB with the 256 MB reserve, the generation scenario, 12 runs, none flagged;
  the memory sweep at 6, 12 and 17 GiB, `code` at 22.5 GiB and the conversation at 21 GiB, 3 runs each, none
  flagged. Every run started from the **learnt statistics**: the usage file that the suite's own 8
  teaching runs (`code`, `fr`, `story`, `math`, `chat`, 128 tokens each) produce, byte-identical whenever it is
  rebuilt.
- **The first measurement run** of the project (version 1.0, the night before) used a 17 GiB arena and the default
  1024 MB VRAM reserve as its main setting. Its figures are kept where nothing replaced them, always labelled "17 GiB"
  and "1.0". Version 1.0.1 changes no arithmetic.
- **One run at a time:** other development work used the machine between runs and waited for each run to end;
  23.3 to 25.1 GiB of RAM available at the start; the suite flags and leaves out a run during which other programs
  used more than one CPU core on average.
- **1.0.1 ingestion rows re-measured on 21 December 2026** (4K and 16K at 21 GiB, and the 17 GiB rows of
  [Prompt ingestion](#prompt-ingestion) up to 64K): every recorded run started from a folder in which an earlier,
  unrecorded run of the same command had already compiled the GPU kernels, so none includes that compile
  ([why it mattered](#prompt-ingestion)). The 21 GiB rows were run by hand with the suite's request-shape command (same
  options), the 17 GiB rows by the suite.
- Every run is one engine process; the model load (16.0 s at 21 GiB with 1.0.1) is excluded from every rate. Cells are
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
  rate of that run (13.80 ms against 72.46 tokens/s in the 1.0.1 runs); its median and percentiles show the spread.
- **Engine time per step** (the `total` line of the `time breakdown`): the engine's own phases (GPU queueing,
  waits, CPU experts, logits download, ...) summed and divided by **every** engine step since the warm-up, prompt
  steps included. Sampling and printing are not in it. Prompts shorter than 150 tokens are fed one token per step, and
  those steps are slower than generation steps, so this figure is higher than the time between generated tokens: it
  is **not** a time per generated token, and 1000 divided by it is not a generation rate.

## Generation

256 generated tokens, 3 runs per prompt unless a row says otherwise (1.2.0 and 1.3.0 at default settings, 1.3.0 at 12, 17 and 21.5 GiB: 2), each prompt
with its fixed seed, learnt statistics.

**Version 1.5.0**, 25 December 2026, the same prompts, seeds, statistics and settings as the rows of 1.4.0 below:

| Setting | Tokens/s, all prompts | By prompt | 99th percentile of the time between two tokens, ms |
|---|---|---|---|
| 20 GiB, the maximum (8 runs) | **122.40** | code 115.88 / French 122.16 / story 132.55 / mathematics 122.71; all runs 115.60 to 132.55 | 43 |
| 20 GiB, speculative head (8 runs) | 128.21 | code 123.84 / French 123.92 / story 141.54 / mathematics 132.62; all runs 123.71 to 141.63 | 48 |
| default settings (4 runs) | 121.39 | code 114.41 / French 119.98 / story 130.96 / mathematics 122.80; all runs 114.41 to 130.96 | 46 |

- **Against 1.4.0** (118.24, and 127.40 with the head): +3.5 % and +0.6 %. The program without the changes to generation gave
  118.28 earlier the same night (below).
- **Part of this gain belongs to the measurement.** One of the changes is [a table of embedding
  rows](#the-table-of-embedding-rows). It helps the first use of a token in a process, and these runs start a new process for 256
  tokens each. A server that has been answering for a while gains less.
- `--ram-gb 20` means as much RAM as before: the engine takes the 170 MB of the larger table off the arena, which then holds 6,790 experts
  instead of 6,843.
- **Not measured with 1.5.0:** 17 GiB, runs without the library of routings or without the expert files, the AVX2 kernel, and
  prompts longer than 4K. The rows of 1.4.0 are the latest figures for them. After 4,113 tokens the first token came after 3.60 s
  (1.4.0: 3.60).
- RAM available at the start of a run: 23.6 to 24.2 GiB. No run was disturbed by other programs; one was repeated because it
  compiled GPU kernels.

**Version 1.4.0**, VRAM reserve 256 MB except at default settings (1024 MB). "Speculative head" = `--mtp-spec on`, which is off by default:

| Setting | Tokens/s, all prompts | By prompt | 99th percentile of the time between two tokens, ms |
|---|---|---|---|
| 20 GiB, the maximum (8 runs) | **118.24** | code 112.53 / French 117.54 / story 128.84 / mathematics 118.99; all runs 112.22 to 128.91 | 44 |
| 20 GiB, **without the library of routings** (12 runs) | 117.55 | code 107.82 / French 117.59 / story 127.92 / mathematics 117.45; all runs 107.64 to 127.96 | 44 |
| 20 GiB, **without the two expert files**, the small start (8 runs) | 106.81 | code 97.72 / French 104.94 / story 121.17 / mathematics 108.66; all runs 97.60 to 121.21 | 56 |
| 20 GiB, **AVX2 kernel forced** (`NC_CPU_KERNEL=avx2`; 8 runs) | 109.99 | code 101.64 / French 107.98 / story 124.66 / mathematics 111.65; all runs 101.55 to 124.86 | 53 |
| 20 GiB, speculative head (8 runs) | 127.40 | code 123.11 / French 122.15 / story 138.45 / mathematics 131.34; all runs 121.78 to 138.60 | 48 |
| 17 GiB (12 runs) | 108.16 | code 99.23 / French 106.10 / story 122.84 / mathematics 111.29; all runs 99.09 to 123.03 | 58 |
| 17 GiB, speculative head (8 runs) | 108.46 | code 101.24 / French 104.22 / story 127.19 / mathematics 113.60; all runs 101.18 to 127.79 | 62 |
| default settings (8 runs) | 117.41 | code 111.36 / French 117.01 / story 127.24 / mathematics 118.08; all runs 110.64 to 127.44 | 45 |
| default settings, speculative head (8 runs) | 124.38 | code 118.93 / French 119.19 / story 136.04 / mathematics 128.50; all runs 117.34 to 136.09 | 50 |

- **The published speeds of 1.4.0 include the statistics that come with the engine**, the
  [library of routings](#the-library-of-routings). The second row is the same series without them.
- **Against 1.3.0** at the same setting: +12 % with 20 GiB (105.36), +15 % with the speculative head
  (110.50), +12 % with 17 GiB (96.38), +12 % at default settings (105.11). Without the library at 20 GiB: +12 %.
- **At default settings** the engine took 20.3 to 21.0 GiB for the experts, a little less than in the runs of 1.3.0 (21.2 to 21.3).
- **The rows without the expert files and with the AVX2 kernel** were measured on 25 December 2026 with the same 1.4.0 program, prompts
  and setting, 23.5 to 24.1 GiB of RAM available at the start of a run. The reference, repeated between them, gave 118.05 (8 runs).
  The AVX2 kernel cannot use the compact records of the second expert file: like the small start, it had 6,425 experts in RAM instead
  of 6,843. The kernel was forced on a processor that has AVX-512; no processor without it was tried.
- **The program of 1.5.0 before its changes to generation** gave 118.28 tokens/s in the same session, at 20 GiB with both files (8
  runs): code 112.06 / French 117.36 / story 128.82 / mathematics 119.26, with the same tokens. So it is as fast as 1.4.0.
- **Left out of these four series, and repeated:** 4 runs because other programs used more than one core, 3 because the new program was
  still compiling GPU kernels.
- **21.5 and 12 GiB were not measured again.** The rows of 1.3.0 below are the latest figures for them.

**Longer answers.** The four 500-token reference conversations, which are the texts that the development used, at 20 GiB with a
256 MB reserve, tokens/s (2 runs per text):

| Speculative head | code / French / story / mathematics | Mean |
|---|---|---|
| off | 111.6 / 117.7 / 131.5 / 119.5 | 120.1 |
| on | 118.2 / 125.7 / 145.1 / 132.3 | 130.3 |

**Version 1.3.0**, maximum = 20 GiB arena and 256 MB VRAM reserve. "Speculative head" = `--mtp-spec on`, which is off by
default:

| Setting | Tokens/s, all prompts | By prompt | 99th percentile of the time between two tokens, ms |
|---|---|---|---|
| maximum (12 runs) | **105.36** | code 97.16 / French 104.97 / story 114.78 / mathematics 105.73; all runs 96.79 to 114.89 | 51 |
| maximum, speculative head (12 runs) | 110.50 | code 105.79 / French 106.12 / story 119.56 / mathematics 114.65; all runs 105.47 to 119.67 | 55 |
| default settings (8 runs) | **105.11** | code 97.25 / French 104.95 / story 114.30 / mathematics 105.22; all runs 97.23 to 114.37 | 50 |
| default settings, speculative head (8 runs) | 109.34 | code 104.96 / French 105.75 / story 119.39 / mathematics 113.26; all runs 104.78 to 119.40 | 56 |
| 17 GiB, reserve 256 MB (8 runs) | 96.38 | code 87.59 / French 95.03 / story 108.48 / mathematics 97.64; all runs 87.22 to 108.53 | 60 |
| 17 GiB, reserve 256 MB, speculative head (8 runs) | 99.12 | code 95.59 / French 92.69 / story 110.44 / mathematics 102.61; all runs 92.62 to 110.63 | 62 |
| 12 GiB, reserve 256 MB (8 runs) | 76.17 | code 67.35 / French 71.16 / story 86.62 / mathematics 81.16; all runs 67.27 to 86.62 | 79 |
| 12 GiB, reserve 256 MB, speculative head (8 runs) | 77.00 | code 68.97 / French 68.65 / story 85.04 / mathematics 85.34; all runs 68.53 to 85.44 | 87 |
| *tight setting:* 21.5 GiB, reserve 256 MB (8 runs) | 108.19 | code 99.24 / French 107.96 / story 115.62 / mathematics 108.40; all runs 98.30 to 115.62 | 48 |
| *tight setting:* 21.5 GiB, reserve 256 MB, speculative head (8 runs) | 114.99 | code 110.95 / French 111.13 / story 122.91 / mathematics 118.77; all runs 110.87 to 123.00 | 52 |

- **The maximum is 18 % faster than 1.2.0** at the same setting (88.93). The default settings are 20 % faster (87.72), but with
  a larger arena than 1.2.0 had: 21.2 to 21.3 GiB against 20.1 to 20.8.
- **Default and maximum are level here** only because so much RAM was free: the default had more experts in RAM (about 7,130
  against 6,704), the maximum more in VRAM (2,907 against 2,560). With less free RAM the default arena is smaller and the
  speed lower; the 17 and 12 GiB rows show how much.
- **21.5 GiB is a tight setting**, not the recommended one: with 24.4 to 24.5 GiB available at the start about 2.5 GiB stay
  free, and long prompts were not tried with it.
- **`code` stays just under 100 tokens/s** without the speculative head; only one of the two runs at 21.5 GiB passed it
  (100.17).

**Version 1.2.0**, maximum = 20 GiB arena and 256 MB VRAM reserve:

| Prompt | Maximum: tokens/s | 1.1.0 at the same setting | ms between tokens: mean | SSD misses per token | Time to first token s | Default settings: tokens/s (2 runs) | ms: mean | SSD misses per token | Time to first token s |
|---|---|---|---|---|---|---|---|---|---|
| `code` | 83.25 [82.97-83.36] | 73.96 [73.79-74.08] | 12.01 | 4.3 | 1.82 | 83.02 [82.47-83.58] | 12.04 | 4.3 | 1.83 |
| `fr` | 88.85 [88.82-89.02] | 79.75 [79.45-79.99] | 11.25 | 3.2 | 0.88 | 86.97 [86.71-87.22] | 11.50 | 3.5 | 0.92 |
| `story` | 95.87 [95.79-96.19] | 84.33 [83.90-84.50] | 10.43 | 1.9 | 0.83 | 95.00 [94.63-95.37] | 10.53 | 2.1 | 0.83 |
| `math` | 89.38 [88.77-89.39] | 79.38 [79.34-79.75] | 11.19 | 3.2 | 1.51 | 88.56 [88.22-88.89] | 11.29 | 3.3 | 1.51 |
| **all prompts** (12 runs; default settings: 8) | **88.93** [82.97-96.19] | 79.60 [73.79-84.50] | 11.24 | 3.15 | 1.19 (0.83 to 1.83) | **87.72** [82.47-95.37] | 11.39 | 3.29 | 1.22 (0.83 to 1.85) |

That is 11.7 % faster than 1.1.0 in both configurations. At default settings the engine chose arenas of 20.08 to 20.83
GiB with 23.33 to 24.15 GiB available.

With the [draft head](../HOW-IT-WORKS.md#the-draft-head) of 1.2.0 the tokens reach the output in groups of up to four.
The time between two tokens is therefore uneven by design: its median is close to 0 and its 99th percentile, the wait
between two groups, is 60 ms at the maximum configuration (1.1.0: 20 ms for a single token). Neither is comparable with
earlier versions; the generation rate and the mean are.

**Version 1.1.0:**

| Prompt | Maximum: tokens/s | ms between tokens: mean / median / 99th pct | SSD misses per token | Time to first token s | Default settings: tokens/s | ms: median / 99th pct | Time to first token s |
|---|---|---|---|---|---|---|---|
| `code` | 75.43 [74.30-75.52] | 13.26 / 12.54 / 21.91 | 4.6 | 1.69 | 73.19 [73.06-73.33] (2 runs) | 12.92 / 22.32 | 1.82 |
| `fr` | 80.91 [80.87-80.96] | 12.36 / 11.83 / 19.84 | 3.4 | 0.88 | 78.57 [77.22-78.84] | 12.15 / 20.35 | 0.92 |
| `story` | 84.63 [84.14-84.68] | 11.82 / 11.50 / 15.95 | 2.5 | 0.86 | 83.29 [82.52-83.53] | 11.62 / 15.96 | 0.88 |
| `math` | 80.38 [80.36-80.43] | 12.44 / 11.92 / 20.58 | 3.5 | 1.55 | 78.43 [78.42-78.43] (2 runs) | 12.18 / 20.67 | 1.59 |
| **all prompts** (12 runs; default settings: 10) | **80.65** [74.30-84.68] | 12.40 / 11.87 / 20.21 | 3.48 | 1.21 (0.86 to 1.74) | **78.50** [73.06-83.53] | 12.15 / 20.48 | 0.92 (0.88 to 1.84) |

The prompts have 77 to 132 tokens and are fed token by token (below the 150-token threshold of the ingestion pass).
At default settings two of the 12 runs were flagged by the suite and left out (one `code` run, 71.80 tokens/s, and one
`math` run, 77.80); counting them, the median of the 12 runs is 78.43 tokens/s. With fewer runs of the two longer
prompts among the 10 kept, the all-prompts time to first token is lower than at the maximum mostly for that reason
(per prompt it is higher). The engine chose arenas of 20.55 to
21.10 GiB with 23.80 to 24.29 GiB available, so on this empty machine the two configurations differ mostly by the
VRAM reserve (2,784 experts in VRAM against 2,528).

The same table for 1.0.1 (same prompts, seeds and token budget):

| Prompt | Maximum: tokens/s | ms between tokens: mean / median / 99th pct | SSD misses per token | Time to first token s | Default settings: tokens/s | ms: median / 99th pct | Time to first token s |
|---|---|---|---|---|---|---|---|
| `code` | 67.42 [66.26-67.44] | 14.83 / 14.04 / 26.41 | 4.8 | 1.93 | 66.26 [65.87-66.56] | 14.20 / 25.62 | 2.02 |
| `fr` | 72.45 [72.08-72.55] | 13.80 / 13.20 / 23.18 | 3.6 | 0.98 | 71.11 [70.76-71.66] | 13.46 / 23.03 | 0.99 |
| `story` | 78.16 [78.10-78.27] | 12.79 / 12.37 / 17.26 | 2.6 | 0.92 | 77.09 [76.11-77.40] | 12.54 / 17.60 | 0.93 |
| `math` | 72.47 [71.96-72.50] | 13.80 / 13.05 / 23.72 | 3.6 | 1.68 | 71.68 [69.34-71.99] | 13.29 / 24.58 | 1.70 |
| **all prompts** (12 runs) | **72.46** [66.26-78.27] | 13.80 / 13.16 / 23.41 | 3.6 | 1.33 | **71.39** [65.87-77.40] | 13.38 / 23.61 | 1.34 |

In 1.0.1 the engine chose arenas of 21.06 to 21.52 GiB at default settings, with 24.34 to 24.86 GiB available.

The four prompts at every measured setting (all prompts, 12 runs each unless stated):

| Setting | Version | Tokens/s | `code` / `fr` / `story` / `math` | ms between tokens: median / 99th pct |
|---|---|---|---|---|
| 17 GiB, VRAM reserve 1024 MB (first run) | 1.0 | 63.06 [57.73-71.80] | 57.77 / 62.36 / 71.63 / 63.73 | 15.12 / 26.10 |
| default settings | 1.0.1 | 71.39 [65.87-77.40] | 66.26 / 71.11 / 77.09 / 71.68 | 13.38 / 23.61 |
| 21 GiB, VRAM reserve 256 MB | 1.0.1 | 72.46 [66.26-78.27] | 67.42 / 72.45 / 78.16 / 72.47 | 13.16 / 23.41 |
| 22 GiB, VRAM reserve 256 MB | 1.0.1 | 73.58 [68.84-78.52] | 68.99 / 73.73 / 78.33 / 73.34 | 13.20 / 21.55 |
| default settings (10 runs) | 1.1.0 | 78.50 [73.06-83.53] | 73.19 / 78.57 / 83.29 / 78.43 | 12.15 / 20.48 |
| 21 GiB, VRAM reserve 256 MB | 1.1.0 | 80.65 [74.30-84.68] | 75.43 / 80.91 / 84.63 / 80.38 | 11.87 / 20.21 |
| 20 GiB, VRAM reserve 256 MB | 1.1.0 | 79.60 [73.79-84.50] | 73.96 / 79.75 / 84.33 / 79.38 | 12.02 / 20.22 |
| default settings (8 runs) | 1.2.0 | 87.72 [82.47-95.37] | 83.02 / 86.97 / 95.00 / 88.56 | not comparable |
| 20 GiB, VRAM reserve 256 MB | 1.2.0 | 88.93 [82.97-96.19] | 83.25 / 88.85 / 95.87 / 89.38 | not comparable |
| default settings (8 runs) | 1.3.0 | 105.11 [97.23-114.37] | 97.25 / 104.95 / 114.30 / 105.22 | not comparable |
| 12 GiB, VRAM reserve 256 MB (8 runs) | 1.3.0 | 76.17 [67.27-86.62] | 67.35 / 71.16 / 86.62 / 81.16 | not comparable |
| 17 GiB, VRAM reserve 256 MB (8 runs) | 1.3.0 | 96.38 [87.22-108.53] | 87.59 / 95.03 / 108.48 / 97.64 | not comparable |
| 20 GiB, VRAM reserve 256 MB | 1.3.0 | **105.36** [96.79-114.89] | 97.16 / 104.97 / 114.78 / 105.73 | not comparable |
| 21.5 GiB, VRAM reserve 256 MB (8 runs; tight) | 1.3.0 | 108.19 [98.30-115.62] | 99.24 / 107.96 / 115.62 / 108.40 | not comparable |
| 17 GiB, VRAM reserve 256 MB (12 runs) | 1.4.0 | 108.16 | 99.23 / 106.10 / 122.84 / 111.29 | not comparable |
| default settings (8 runs) | 1.4.0 | 117.41 | 111.36 / 117.01 / 127.24 / 118.08 | not comparable |
| 20 GiB, VRAM reserve 256 MB, without the library | 1.4.0 | 117.55 | 107.82 / 117.59 / 127.92 / 117.45 | not comparable |
| 20 GiB, VRAM reserve 256 MB (8 runs) | 1.4.0 | **118.24** | 112.53 / 117.54 / 128.84 / 118.99 | not comparable |
| default settings (4 runs) | 1.5.0 | 121.39 | 114.41 / 119.98 / 130.96 / 122.80 | not comparable |
| 20 GiB, VRAM reserve 256 MB (8 runs) | 1.5.0 | **122.40** | 115.88 / 122.16 / 132.55 / 122.71 | not comparable |

With 1.0.1, 22 GiB was faster still but is not a recommended setting: see [the trade-off](#ram-given-to-the-experts).
22 GiB was not measured for 1.1.0, 21 and 22 GiB not for 1.2.0 to 1.5.0. The 17 GiB row of 1.0 and the 21 GiB rows differ
by two settings at once (4 GiB more arena, 768 MB less VRAM reserve) and by the binary.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../img/chart-domain-dark.svg"> <img alt="Generation speed by kind
  of prompt, version 1.5.0, at 20 GiB with a 256 MB VRAM reserve, learnt statistics and the library of routings, speculative head
  off, median of the runs of each prompt, tokens/s: code 115.88, French 122.16, story 132.55, mathematics 122.71; all prompts
  122.40" src="../img/chart-domain-light.svg" width="100%">
</picture>

The chart shows the 1.5.0 runs at the maximum configuration. **Domains** (1.0.1, not measured again: every prompt of the 21 GiB
run grouped by kind; learnt statistics / fresh installation, tokens/s): code 67.42 / 61.64, mathematics 72.22 / 63.49,
conversation 75.22 / 64.22, French 72.50 / 60.96, creative writing 78.13 / 63.90, science explanation 72.03 / 62.00, summarisation
66.79 / 53.69, structured output (JSON) 64.93 / 51.24, practical advice 74.65 / 63.93. The conversation is a real 5-turn exchange
of 338 tokens (3 learnt runs) and the held-out conversation prompt (1 run). Fresh-installation cells are 1 run per prompt.

## RAM given to the experts

The single largest factor. By default the engine pins the available RAM minus 3 GiB
([USAGE.md](../USAGE.md#choosing-how-much-ram-the-experts-get)). Prompt `code`, 256 tokens, learnt statistics, 3 runs per
point unless the row says otherwise, speculative head off. Two VRAM reserves and several binaries are in this table: compare rows of the
same reserve and version. In 1.1.0 the arena holds [compact records](../HOW-IT-WORKS.md#compact-expert-records), so the
same arena holds more experts.

| `--ram-gb` | VRAM reserve | Version | RAM arena | Experts in RAM / VRAM | Tokens/s | SSD misses per token |
|---|---|---|---|---|---|---|
| 12 | 1024 MB | 1.3.0 | 12.9 GB | 4,022 / 2,560 | 61.92 [61.83-62.00] (2 runs) | 11.1 |
| 17 | 1024 MB | 1.3.0 | 18.3 GB | 5,698 / 2,560 | 84.12 [84.06-84.17] (2 runs) | 5.3 |
| engine default (21.19 and 21.27 GiB, 24.43 and 24.51 GiB free) | 1024 MB | 1.3.0 | 22.8 GB | 7,103 and 7,131 / 2,560 | 97.25 [97.23-97.27] (2 runs) | 3.5 |
| 12 | 256 MB | 1.3.0 | 12.9 GB | 4,022 / 2,907 | 67.35 [67.27-67.43] (2 runs) | 9.5 |
| 17 | 256 MB | 1.3.0 | 18.3 GB | 5,698 / 2,907 | 87.59 [87.22-87.96] (2 runs) | 5.1 |
| 20 | 256 MB | 1.3.0 | 21.5 GB | 6,704 / 2,907 | 97.16 [96.79-97.22] | 3.7 |
| 17 | 256 MB | 1.4.0 | 18.3 GB | 5,829 / 2,895 | 99.23 | not kept |
| 20 | 256 MB | 1.4.0 | 21.5 GB | 6,843 / 2,900 | 112.53 | not kept |
| 20 | 256 MB | 1.5.0 | 21.3 GB | 6,790 / 2,900 | 115.88 [115.60-116.16] (2 runs) | 2.6 |
| 21.5 (tight) | 256 MB | 1.3.0 | 23.1 GB | 7,207 / 2,907 | 99.24 [98.30-100.17] (2 runs) | 3.1 |
| 12 | 1024 MB | 1.2.0 | 12.9 GB | 4,022 / 2,496 | 54.97 (1 run) | 11.4 |
| 17 | 1024 MB | 1.2.0 | 18.3 GB | 5,698 / 2,496 | 73.62 (1 run) | 5.4 |
| engine default (20.47 and 20.83 GiB, 23.78 and 24.15 GiB free) | 1024 MB | 1.2.0 | 22.0 and 22.4 GB | 6,861 and 6,984 / 2,496 | 83.02 [82.47-83.58] (2 runs) | 4.3 |
| 20 | 256 MB | 1.2.0 | 21.5 GB | 6,704 / 2,720 | 83.25 [82.97-83.36] | 4.3 |
| 6 | 1024 MB | 1.1.0 | 6.4 GB | 2,011 / 2,528 | 34.14 [34.03-34.32] | 25.4 |
| 12 | 1024 MB | 1.1.0 | 12.9 GB | 4,022 / 2,528 | 52.24 [52.20-52.26] | 11.3 |
| 17 | 1024 MB | 1.1.0 | 18.3 GB | 5,698 / 2,528 | 65.44 [65.28-65.47] | 6.1 |
| engine default (20.99 to 21.02 GiB, 24.22 to 24.29 GiB free) | 1024 MB | 1.1.0 | 22.5 to 22.6 GB | 7,036 to 7,048 / 2,528 | 73.19 [73.06-73.33] (2 runs) | 4.8 |
| 20 | 256 MB | 1.1.0 | 21.5 GB | 6,704 / 2,784 | 73.96 [73.79-74.08] | 4.8 |
| 21 | 256 MB | 1.1.0 | 22.5 GB | 7,039 / 2,784 | 75.43 [74.30-75.52] | 4.6 |
| 6 | 1024 MB | 1.0.1 | 6.4 GB | 1,927 / 2,528 | 30.92 [30.89-30.94] | 26.2 |
| 12 | 1024 MB | 1.0.1 | 12.9 GB | 3,855 / 2,528 | 46.16 [46.06-46.20] | 12.2 |
| 17 | 1024 MB | 1.0.1 | 18.3 GB | 5,461 / 2,528 | 58.18 [58.11-58.42] | 6.4 |
| engine default (20.6 GiB, 23.9 GiB free) | 1024 MB | 1.0 | 22.1 GB | 6,619 / 2,528 | 63.45 [63.36-63.50] | 5.1 |
| engine default (21.26 to 21.48 GiB, 24.34 to 24.60 GiB free) | 1024 MB | 1.0.1 | 22.8 to 23.1 GB | 6,831 to 6,898 / 2,528 | 66.26 [65.87-66.56] | 5.0 |
| 21 | 256 MB | 1.0.1 | 22.5 GB | 6,746 / 2,784 | 67.42 [66.26-67.44] | 4.8 |
| 22 | 256 MB | 1.0.1 | 23.6 GB | 7,067 / 2,784 | 68.99 [68.84-69.05] | 4.5 |
| 22.5 | 256 MB | 1.0.1 | 24.2 GB | 7,228 / 2,784 | 69.81 [69.67-69.84] | 4.3 |

From a fresh installation (first run, version 1.0, 1 run per point): 29.76 tokens/s at 6 GiB, 46.70 at 12, 56.50 at 17 and 59.76
at the 20.6 GiB default arena. The default arena depends on what else runs: with a browser open it is smaller. On this 32 GB
machine a 6 GiB arena makes generation about 47 % slower than 17 GiB (1.0.1; 1.1.0: 34.14 against 65.44 tokens/s, about 48 %);
between 17 GiB and the default arena of version 1.0, each GiB was worth about 0.4 ms per token. The 1.1.0 engine-default row rests
on 2 runs (the third was flagged by the suite and left out: 71.80 tokens/s, 20.34 GiB arena). 22 GiB was not measured for 1.1.0.
The chart below shows only the points with the default 1024 MB reserve (not measured with 1.4.0 or 1.5.0), the last of each line
at default settings, so that the lines can be compared; the points with a 256 MB reserve are in the table. 1.2.0 gained less with
a small arena (5 % at 12 GiB, one run) than with a large one (12 to 13 % at 17 and 20 GiB). 1.3.0 gains 13 % over 1.2.0 at 12 GiB,
14 % at 17 GiB (1024 MB reserve) and 17 % at 20 GiB (256 MB).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../img/chart-memory-dark.svg"> <img alt="Generation speed against
  the RAM given to the experts, prompt code, VRAM reserve 1024 MB at every point: version 1.3.0 61.92 tokens/s at 12 GiB,
  84.12 at 17 GiB and 97.25 at default settings (about 21.2 GiB), 2 runs each; version 1.2.0 54.97 at 12 GiB, 73.62 at 17
  GiB (one run each) and 83.02 at default settings (about 20.7 GiB, 2 runs); version 1.1.0 34.14 at 6 GiB, 52.24 at 12
  GiB, 65.44 at 17 GiB (3 runs each) and 73.19 at default settings (about 21.0 GiB, 2 runs)" src="../img/chart-memory-light.svg" width="100%">
</picture>

**The trade-off above 21 GiB.** On a 32 GB machine a larger arena still made generation a little faster with 1.0.1
(`code`: 68.99 tokens/s at 22 GiB against 67.42 at 21; 1.1.0 was not measured above 21 GiB), but long prompts can no
longer count on the ingestion pass. The pass runs only when the RAM available before it covers the host memory it
plans (0.75 to 0.88 GB at 4K) plus `--ingest-keep-gb` (1.5 GB). At 21 GiB, a 66,066-token prompt had 3.64 GB available
before the pass and at least 2.86 GB during it (1.1.0; 1.0.1: 3.57 and 2.71 GB). At 22 GiB, with 24.85 GiB available
at the start, a 4,113-token prompt still went through the pass (6.44 s, 638.9 tokens/s) but had only 2.60 GB before it
and 1.94 GB at the lowest (1.0.1). With a little less free RAM, or a longer prompt (larger plan), 1.0.1 refused the
pass and fed the prompt token by token, about ten times slower; 1.1.0 first tries smaller readers ([graded ingestion
reader](../HOW-IT-WORKS.md#the-graded-ingestion-reader)), which need less RAM, and feeds the prompt token by token only
when even the smallest does not fit. Longer prompts at 22 GiB were not tried. 21 GiB is the largest setting measured
with every feature working (1.1.0); with 1.2.0 to 1.4.0 it is 20 GiB. With 1.2.0 a 66,066-token prompt had 3.74 GB
available before the pass and at least 2.94 GB during it; with 1.3.0, which started with more free RAM, 4.05 and 3.15 GB.
21.5 GiB was used with 1.3.0 for short prompts only.

**The VRAM reserve.** Probes on version 1.0, not measured again (prompt `code`, 256 tokens, learnt statistics,
**single runs**, nothing else running, no display or driver event in any of them):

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
the display: when and when not to lower the reserve is in [USAGE.md](../USAGE.md#using-all-the-memory).

## How often the SSD is needed

A token routes 280 experts (28 layers x 10). The engine counts, for every routed expert lookup of the generation, where it was
found. Pooled over the 12 runs of each generation set (856,800 lookups per set, learnt statistics; 1.1.0 at default settings: the
10 runs kept, 714,000 lookups; 1.2.0 at default settings, 1.3.0 except at 20 GiB, 1.4.0, and 1.5.0 at 20 GiB: 8 runs, 571,200
lookups; 1.5.0 at default settings: 4 runs, 285,600; speculative head off):

| Setting | Experts held in VRAM and RAM (of 14,336) | VRAM | RAM | SSD, demand read | SSD, read already in flight (lookahead) | Without a demand read | Misses per token |
|---|---|---|---|---|---|---|---|
| 20 GiB, reserve 256 MB (1.5.0) | 9,690 = 67.59 % | 64.7 % | 34.6 % | 0.6 % | 0.0 % | **99.37 %** | 1.77 |
| default settings (1.5.0) | median 9,572 = 66.77 % (9,564 to 9,584) | 61.7 % | 37.7 % | 0.7 % | 0.0 % | 99.34 % | 1.84 |
| 20 GiB, reserve 256 MB (1.4.0) | 9,743 = 67.96 % | 65.5 % | 33.9 % | 0.6 % | 0.0 % | **99.38 %** | 1.73 |
| default settings (1.4.0) | median 9,670 = 67.45 % (9,577 to 9,708) | 62.9 % | 36.4 % | 0.6 % | 0.0 % | 99.36 % | 1.80 |
| 20 GiB, reserve 256 MB (1.3.0) | 9,611 = 67.04 % | **65.72 %** | **33.42 %** | **0.85 %** | 0.01 % | **99.15 %** | 2.38 |
| default settings (1.3.0) | median 9,692 = 67.61 % (9,663 to 9,702) | 63.29 % | 35.88 % | 0.82 % | 0.01 % | 99.18 % | 2.31 |
| 21.5 GiB, reserve 256 MB (1.3.0) | 10,114 = 70.55 % | 65.72 % | 33.57 % | 0.71 % | 0.00 % | 99.29 % | 1.99 |
| 17 GiB, reserve 256 MB (1.3.0) | 8,605 = 60.02 % | 65.72 % | 32.86 % | 1.35 % | 0.07 % | 98.65 % | 3.79 |
| 12 GiB, reserve 256 MB (1.3.0) | 6,929 = 48.33 % | 65.86 % | 30.75 % | 2.57 % | 0.82 % | 97.43 % | 7.19 |
| 20 GiB, reserve 256 MB (1.2.0) | 9,424 = 65.74 % | **64.51 %** | **34.35 %** | **1.12 %** | 0.02 % | **98.88 %** | 3.15 |
| default settings (1.2.0) | median 9,294 = 64.83 % (9,227 to 9,480) | 62.77 % | 36.03 % | 1.17 % | 0.02 % | 98.83 % | 3.29 |
| 20 GiB, reserve 256 MB (1.1.0) | 9,488 = 66.18 % | 67.96 % | 30.68 % | 1.30 % | 0.05 % | 98.70 % | 3.65 |
| 21 GiB, reserve 256 MB (1.1.0) | 9,823 = 68.52 % | **67.96 %** | **30.78 %** | **1.24 %** | 0.02 % | **98.76 %** | 3.48 |
| default settings (1.1.0) | median 9,560 = 66.69 % (9,416 to 9,600) | 66.52 % | 32.17 % | 1.28 % | 0.03 % | 98.72 % | 3.60 |
| 21 GiB, reserve 256 MB (1.0.1) | 9,530 = 66.48 % | **67.96 %** | **30.69 %** | **1.31 %** | 0.04 % | **98.69 %** | 3.66 |
| default settings (1.0.1) | median 9,388 = 65.48 % (9,293 to 9,443) | 66.10 % | 32.49 % | 1.35 % | 0.06 % | 98.66 % | 3.78 |
| 22 GiB, reserve 256 MB (1.0.1) | 9,851 = 68.71 % | 67.96 % | 30.79 % | 1.23 % | 0.02 % | 98.77 % | 3.44 |
| 17 GiB, reserve 1024 MB (1.0) | 7,989 = 55.72 % | 65.46 % | 32.08 % | 1.97 % | 0.49 % | 98.03 % | 5.53 |

Per prompt at 21 GiB with 1.0.1 (VRAM / RAM / demand read / in flight): `code` 64.75 / 33.39 / 1.72 / 0.14 %, `fr`
64.48 / 34.22 / 1.30 / 0.00 %, `math` 67.04 / 31.64 / 1.29 / 0.02 %, `story` 75.56 / 23.52 / 0.92 / 0.00 %. The same
four prompts from a fresh installation (1 run each): 52.38 / 45.46 / 1.76 / 0.40 %. With 1.1.0 at 21 GiB: `code` 64.75
/ 33.54 / 1.64 / 0.07 %, `fr` 64.48 / 34.31 / 1.21 / 0.00 %, `math` 67.04 / 31.71 / 1.24 / 0.01 %, `story` 75.56 /
23.56 / 0.89 / 0.00 % (the same in each of the 3 runs of a prompt).

With 1.2.0 at 20 GiB: `code` 61.16 / 37.25 / 1.54 / 0.05 %, `fr` 62.25 / 36.61 / 1.14 / 0.00 %, `math` 63.73 / 35.13 /
1.13 / 0.02 %, `story` 70.92 / 28.39 / 0.69 / 0.00 %. Fewer lookups find their expert in VRAM than with 1.1.0 (the
draft head takes some of the slots and promotions are rarer), and fewer still go to the SSD.

**With 1.4.0 at 20 GiB:** 99.38 % of the lookups need no on-demand read (1.73 misses per token), with 2,900 experts in VRAM and 6,843 in RAM. With the speculative head on, where the lookups of the second token are counted too:
99.24 % of the lookups need no on-demand read (2.36 misses per token), with 2,688 experts in VRAM and 6,848 in RAM. RAM holds more experts than with 1.3.0 because the arena has [slots of several
sizes](../HOW-IT-WORKS.md#compact-expert-records).

**With 1.3.0 at 20 GiB:** 99.15 % of the lookups need no on-demand read (2.38 misses per token), with 2,907 experts in VRAM and
6,704 in RAM. With the speculative head on: 99.00 % and 3.04 misses per token, with 2,723 experts in VRAM; the lookups of the
second token are counted too.

So in 1.1.0, with 2,784 experts in VRAM and 7,039 in RAM,
**98.76 % of the lookups were served without a demand read from the SSD**: 3.48 misses
per generated token on average (1.0.1: 2,784 and 6,746 experts, 98.69 %, 3.66 misses). An expert that a lookahead
read is still fetching when it is needed is not a miss but is not in memory either. With learnt statistics more of
the traffic is served from VRAM (67.96 % against 52.38 % from a fresh installation, 1.0.1), which is what makes the
GPU-side work cheaper.

## Fresh installation, learnt statistics and new topics

The engine places experts from the usage file it learns as it runs (`usage.bin` next to `nc.exe`). A fresh
installation has none (the expert file is assumed built; see [the reference](#the-reference)). The figures of this
section were measured with 1.0.1 (and 1.0 where marked) and not measured again for 1.1.0.

- **Ten held-out prompts** written for the suite, which no statistics had seen (code in two languages, mathematics,
  science, conversation, French, a summary, JSON, a poem, advice), 21 GiB, reserve 256 MB, 256 tokens, 1 run each:
  62.16 tokens/s [51.24-64.22] from a fresh installation, 69.87 [64.93-76.55] from the learnt statistics (17 GiB,
  1.0: 59.02 and 61.98). Statistics learnt on other prompts carry over, most for structured output (51.24 to 64.93)
  and summaries (53.69 to 66.79), the slowest from a fresh start. The four standard prompts from a fresh
  installation: 62.92 [57.74-65.16].
- **Cold and warm start**, held-out prompt `h_science`, 300 tokens, 2 runs each (each start run for 100 and 300
  tokens with the same seed; the first tokens are identical, so the rate of tokens 101 to 300 is the difference):

| Start | Setting | Tokens/s, all 300 | First 100 tokens | Tokens 101 to 300 | SSD misses per token, first 100 / after | Time to first token |
|---|---|---|---|---|---|---|
| cold: no usage file | 21 GiB, 256 MB | 63.53 | 55.06 | 68.77 | 6.3 / 3.5 | 2.76 s |
| warm: statistics of 8 teaching runs | 21 GiB, 256 MB | 72.99 | 69.03 | 75.12 | 4.6 / 3.2 | 1.39 s |
| cold | 17 GiB, 1024 MB (1.0) | 60.19 | 53.77 | 63.98 | 7.3 / 4.8 | 3.04 s |
| warm | 17 GiB, 1024 MB (1.0) | 64.42 | 61.96 | 65.71 | 5.4 / 4.9 | 1.64 s |

The first 100 tokens of a new topic are the slow ones: misses concentrate there, before the placement has followed
the conversation (the engine promotes the hottest experts from RAM to VRAM as it runs, 2 per token, 4 when many
experts come from the SSD).

## The library of routings

Since 1.4.0 the engine comes with a file of statistics, `experts-topics.bin` (2 MB), and uses it by default: how often each
expert was used while the model read and answered 143 prompts. It helps to keep the right experts in RAM
([how](../HOW-IT-WORKS.md#what-moves-between-the-tiers)). What this means for the figures:

- **The speeds published for 1.4.0 and 1.5.0 include it.** Those of 1.3.1 and earlier were measured without it.
- **What it was worth** on the four benchmark prompts at 20 GiB with 1.4.0, speculative head off: 118.24 tokens/s
  with it, 117.55 without it (+1 %).
- **It is made from recordings of the model at work**, on prompts written for this purpose (`tools\topics\prompts.txt`). It holds
  counts only: no weight and no text. It changes where an expert is held, never a token.
- **Most of the published benchmark prompts were known when the library's prompts were written.** None of them is in the
  library, but the choice of its subjects is not independent of them. The ten held-out prompts of `bench\prompts` were not known
  then, and they were measured apart.
- **A subject that no recorded text resembles** gains less, and can lose a little.
- **After a prompt of 1,024 tokens or more it takes no part**: the prompt says more about the text than the library, which made
  the answers after such prompts slower.
- **To measure without it:** `--topics off`, in `bench\run_bench.ps1` as `-EngineArgs '--topics off'`.

## The table of embedding rows

A token begins with its embedding row: 6 kB of a table of 262,144 rows. Since 1.5.0 the engine reads the rows of the first 32,768
tokens at its first step and keeps them in RAM (`--emb-cache 32768`, 201 MB; before: 5,120 rows). Of the other tokens it keeps up
to 5,120 once they are used, as before.

- **What it does.** A row that is not in RAM is read from the SSD, and that read waits behind those of the experts. With the table most
  tokens find their row in RAM the first time.
- **It helps only the first use of a token in a process.** Afterwards the row was already kept before. The benchmark runs are
  short and each starts a new process, so they gain the most; in a server that runs for hours the gain fades.
- **What it costs:** 170 MB, taken off the RAM arena, so 53 experts fewer at 20 GiB and about 0.05 more reads from the SSD per
  token. With a small arena this weighs more; that was not measured. `--emb-cache 5120` brings the former state back.
- **What it was worth:** about 0.09 ms per token (at 19 GiB, five prompts).

It is one of three changes to generation. The other two do not depend on whether a token is new: the host's work on moving experts
no longer stands in front of the GPU's (0.08 ms, same runs), and experts move into VRAM by their use and by how long the GPU waits
for the processor in their layer, found by a faster search (0.11 ms at 19 GiB, eight prompts). The parts overlap. **All together:
0.24 ms per token** at 20 GiB (standard error 0.02, 8 of 8 pairs), and 0.12 ms with the speculative head (4 of 4). These
comparisons used eight prompts that are not among the published ones, 256 tokens each, one process per run. No token changes.

## Prompt ingestion

Prompts of 150 tokens or more go through the layer-major pass inside the engine (`--ingest auto`, the default of
`run`, chat turns, `bench` and `serve`). All figures below use the engine's default ingestion options: the pass takes
its VRAM from the expert slab, uses the token engine's accumulation order (`--gemm-order mv`), one set of expert
slots (`--ingest-sets 1`) and takes each expert from where it is (`--ingest-source tiers`: the slab in place, the RAM
arena converted for the GPU, the SSD for the rest). Prompts are built from this repository's own source files by
`bench\longctx.py`; learnt statistics. 1.1.0 also uses the [graded reader](../HOW-IT-WORKS.md#the-graded-ingestion-reader)
by default; at these settings the default reader fitted in every run. No row includes the one-time kernel compile
after installation (see below). The 1.0.1 rows at 21 GiB and 17 GiB from 1K to 64K tokens were measured in processes
started from a folder the engine had already run in, so they do not include the kernel compile that 1.0.1 paid at a
first start from a new folder.

| Prompt | Setting | Ingestion | Tokens/s | Time to first token | Generation right after | Runs | Source |
|---:|---|---|---:|---:|---:|---|---|
| 4,113 tokens | 20 GiB, 256 MB (1.5.0) | layer-major pass | 1,173 | 3.60 s [3.58-3.61] | 86.77 (256 tokens) | 2 | suite, request shape |
| 4,113 tokens | 20 GiB, 256 MB (1.4.0) | layer-major pass | 1,171 | 3.60 s | 85.10 (256 tokens) | 2 | suite, request shape |
| 16,394 tokens | 20 GiB, 256 MB (1.4.0) | layer-major pass | 2,020 | 8.21 s | 83.16 (256 tokens) | 2 | suite, request shape |
| 66,066 tokens | 20 GiB, 256 MB (1.4.0) | layer-major pass | 2,081 | 31.84 s | 79.51 (256 tokens) | 2 | suite, request shape |
| 1,045,097 tokens | 17 GiB, 256 MB (1.4.0) | layer-major pass, in one process | 2,004 | 521.4 s | 28.5 (44 tokens) | 1 | `nc run`, beside the suite ([below](#contexts-beyond-262144-tokens)) |
| 503 tokens | 20 GiB, 256 MB (1.3.0) | layer-major pass | 226.5 [222.8-230.2] | 2.29 s [2.25-2.32] | 68.38 tokens/s (128 tokens) | 2 | suite, request shape |
| 4,113 tokens | 20 GiB, 256 MB (1.3.0) | layer-major pass | 1,163.5 | 3.60 s [3.59-3.60] | 66.50 [66.35-66.66] (128 tokens) | 2 | suite, request shape |
| 16,394 tokens | 20 GiB, 256 MB (1.3.0) | layer-major pass | 1,927.6 | 8.57 s [8.57-8.58] | 88.94 (512 tokens) | 2 | suite, request shape |
| 66,066 tokens | 20 GiB, 256 MB (1.3.0) | layer-major pass | 2,005.9 | 33.01 s | 75.73 (256 tokens) | 2 | suite, request shape |
| 1,045,097 tokens | 20 GiB, 256 MB (1.3.0) | layer-major pass, in one process | 1,941 | 538.6 s | 31.9 (44 tokens) | 1 | `nc run`, beside the suite ([below](#contexts-beyond-262144-tokens)) |
| 512 tokens | 17 GiB, 256 MB (1.3.0) | layer-major pass | 208.8 | 2.51 s | 63.8 (100 tokens) | 2 | `nc run` |
| 4,113 tokens | 17 GiB, 256 MB (1.3.0) | layer-major pass | 1,077.7 | 3.89 s | 59.4 (100 tokens) | 2 | `nc run` |
| 16,394 tokens | 17 GiB, 256 MB (1.3.0) | layer-major pass | 1,952 | 8.47 s [8.46-8.49] | 57.5 (100 tokens) | 2 | `nc run` |
| 66,066 tokens | 17 GiB, 256 MB (1.3.0) | layer-major pass | 2,005 | 33.04 s [33.03-33.05] | 53.1 (100 tokens) | 2 | `nc run` |
| 1,045,097 tokens | 17 GiB, 256 MB (1.3.0, an earlier build) | layer-major pass, in one process | 1,938 | 539.4 s | 27.81 tokens/s (44 tokens) | 1 | `nc run` |
| 4,113 tokens | 17 GiB, 256 MB (1.2.0) | layer-major pass | | 6.24 s | 54.9 tokens/s (128 tokens) | 2 | `nc run` |
| 16K | 17 GiB, 256 MB (1.2.0) | layer-major pass | | 10.69 s | 63.2 (256 tokens) | 2 | `nc run` |
| 64K | 17 GiB, 256 MB (1.2.0) | layer-major pass | | 40.76 s | 61.4 (256 tokens) | 1 | `nc run` |
| 4,113 tokens | 20 GiB, 256 MB (1.2.0) | layer-major pass | 734.8 | 5.67 s | 58.90 tokens/s (128 tokens) | 1 | suite, request shape |
| 16,394 tokens | 20 GiB, 256 MB (1.2.0) | layer-major pass | 1,572.2 | 10.50 s | 74.49 (512 tokens) | 1 | suite, request shape |
| 66,066 tokens | 20 GiB, 256 MB (1.2.0) | layer-major pass | 1,624.2 | 40.76 s | 65.55 (256 tokens) | 1 | suite, request shape |
| 1,045,097 tokens | 20 GiB, 256 MB (1.2.0) | layer-major pass, in four processes | 1,448 | 721.8 s of ingestion | 30.30 (44 tokens) | 1 | `nc run`, beside the suite ([below](#contexts-beyond-262144-tokens)) |
| 4,113 tokens | 20 GiB, 256 MB (1.1.0) | layer-major pass | 603.1 | 6.87 s | 67.32 tokens/s (128 tokens) | 1 | suite, request shape |
| 16,394 tokens | 20 GiB, 256 MB (1.1.0) | layer-major pass | 1,205.6 | 13.65 s | 74.92 (512 tokens) | 1 | suite, request shape |
| 4,113 tokens | 21 GiB, 256 MB (1.1.0) | layer-major pass | 631.3 | 6.56 s | 68.12 tokens/s (128 tokens) | 1 | the suite's request-shape command |
| 16,394 tokens | 21 GiB, 256 MB (1.1.0) | layer-major pass | 1,214.4 | 13.55 s | 75.94 (512 tokens) | 1 | the suite's request-shape command |
| 66,066 tokens | 21 GiB, 256 MB (1.1.0) | layer-major pass | 1,277.6 | 51.77 s | 69.97 (256 tokens) | 1 | suite, request shape |
| 4,113 tokens | 21 GiB, 256 MB (1.0.1) | layer-major pass | 594.5 [593.8-595.2] | 6.92 s [6.91-6.94] | 58.84 [57.11-60.58] tokens/s (128 tokens) | 2 | the suite's request-shape command |
| 16,394 tokens | 21 GiB, 256 MB (1.0.1) | layer-major pass | 1,194.2 | 13.74 s | 68.82 (512 tokens) | 1 | the suite's request-shape command |
| 66,066 tokens | 21 GiB, 256 MB (1.0.1) | layer-major pass | 1,272.5 | 51.97 s | 62.66 (256 tokens) | 1 | suite, request shape |
| 258,924 tokens | 21 GiB, 256 MB (1.0.1) | layer-major pass, in two processes | 1,110 | 233.31 s of ingestion | 41.76 (64 tokens) | 1 | `nc run`, beside the suite |
| 4,113 tokens | default settings (1.0.1) | layer-major pass | 620.6 | 6.68 s (13.52 s on the first run) | 59.79 (64 tokens) | 2 | `nc bench --ids-file` |
| 16,394 tokens | default settings (1.0.1) | layer-major pass | 1,200.2 | 13.72 s | 56.55 (64 tokens) | 1 | `nc bench --ids-file` |
| 66,066 tokens | default settings (1.0.1) | layer-major pass | 1,272.0 | 52.00 s | 55.38 (64 tokens) | 1 | `nc bench --ids-file` |
| 1,020 tokens | 17 GiB (1.0.1) | layer-major pass | 180.2 [179.1-180.4] | 5.67 s [5.66-5.70] | 50.81 (64 tokens) | 3 | suite, long context |
| 1,020 tokens | 17 GiB (1.0.1) | token steps (`--ingest steps`) | 60.4 [59.7-61.1] | 16.89 s [16.69-17.10] | 42.13 | 5 | suite |
| 4,113 tokens | 17 GiB (1.0.1) | layer-major pass | 540.5 [539.0-541.9] | 7.62 s [7.60-7.64] | 52.07 (64 tokens) | 2 | suite |
| 4,113 tokens | 17 GiB (1.0.1) | token steps | 64.5 [64.3-64.8] | 63.80 s [63.46-64.01] | 43.69 | 4 | suite |
| 16,394 tokens | 17 GiB (1.0.1) | layer-major pass | 1,183 [1,076-1,187] | 13.86 s [13.81-15.24] | 50.75 [42.16-50.84] (64 tokens) | 3 | suite |
| 66,066 tokens | 17 GiB (1.0.1) | layer-major pass | 1,268.2 | 52.10 s | 54.84 (256 tokens) | 1 | suite, request shape |
| 130,407 tokens | 17 GiB (1.0.1) | layer-major pass | 1,251 | 104.3 s | 39.2 (64 tokens) | 1 | `nc run`, beside the suite |
| 258,924 tokens | 17 GiB (1.0) | layer-major pass, in two processes | 1,138 | 227.52 s of ingestion | 33.24 (64 tokens) | 1 | `nc run`, beside the suite |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../img/chart-ingestion-dark.svg"> <img alt="Prompt ingestion speed
  inside the engine against prompt length, logarithmic axis, three lines of the layer-major pass, at 20 GiB with a
  256 MB VRAM reserve: version 1.4.0, 1,171 tokens/s at 4K, 2,020 at 16K, 2,081 at 64K, 2,004 at
  a million tokens (17 GiB); version 1.3.0, 226 at 503 tokens, 1,164 at 4K, 1,928 at 16K, 2,006 at 64K, 1,941 at a million tokens;
  version 1.2.0, 735 at 4K, 1,572 at 16K, 1,624 at 64K, 1,602 at 256K, 1,448 at a million tokens (four processes)" src="../img/chart-ingestion-light.svg"
  width="100%">
</picture>

The chart shows only rows at 20 GiB with a 256 MB reserve, so that the lines can be compared, with one exception: 1.4.0 read the
million tokens with 17 GiB (dashed). For 1.3.0 that made no difference (538.6 s with 20 GiB, 539.4 s with 17). The table above has
the others. Its 1.2.0 point at 256K is the first quarter of the million-token prompt (261,272 tokens in 163.1 s, one process). The points of 1.1.0 are only in the table. Its
row of 4,113 tokens at 21 GiB is one run: two more runs were flagged as disturbed and left out (their ingestion rates, 633.8 and
634.3 tokens/s, agree with it).

- **Where 1.4.0 is faster:** on long prompts, where the graphics card decides: the first token comes 3 to 4 % earlier after 16K
  and 64K tokens and after a million ([what each change was worth](#what-the-changes-of-140-were-worth)). A 4K prompt still waits
  for the SSD and takes as long as with 1.3.0.
- **Right after a long prompt, 1.4.0** (20 GiB, tokens/s): 85.10 after 4K (over 256 tokens; 1.3.0 gave 66.50 over 128 tokens, which is not the same measurement), 83.16 after 16K
  (over 256 tokens; 1.3.0 gave 88.94 over 512 tokens, which is not the same measurement), 79.51 after 64K (1.3.0: 75.73). After a prompt of 1,024 tokens or more the library of routings takes no
  part, so these figures do not include it.
- **With the speculative head on:** 96.97 after 4K, 88.41 after 16K, 83.91 after 64K, over as many tokens.
- **Where 1.3.0 is faster than 1.2.0:** up to about 8,000 tokens the SSD decides, and the checkpoint is now read without the Windows
  file cache and in a better order; above that the graphics card decides, and the dense products, the attention and the
  experts of the pass are faster ([what each change was worth](#what-the-changes-of-130-were-worth)).
- **Right after a long prompt** the first tokens are still slower than the rest, less than with 1.2.0. At 20 GiB: 66.50 tokens/s
  over the 128 tokens after 4K (1.2.0: 58.90; 1.1.0: 67.32, so 1.3.0 is about level with it, not faster), 88.94 over 512
  tokens after 16K (1.2.0: 74.49), 75.73 over 256 tokens after 64K (1.2.0: 65.55). At 17 GiB, during development, with the
  first of these changes only and against 1.2.0 (tokens/s over the 128 tokens that follow, two runs each at 4K and 16K,
  one at 64K): 58.5 against 54.9 after 4K, 59.1 against 52.9 after 16K, 55.9 against 49.5 after 64K.
- **1.2.0 is slower right after a 4K prompt.** Over the 128 tokens after 4,113 tokens it gave 58.90 tokens/s, 1.1.0 at
  the same 20 GiB 67.32 (one run each; 6.6 SSD misses per token against 4.9). A likely reason, not isolated: 1.2.0
  fills the VRAM again after the first tokens instead of before them. After 16K the two are level (74.49 and 74.92
  over 512 tokens); after 64K 1.2.0 gave 65.55 at 20 GiB and 1.1.0 69.97 at 21 GiB. The whole request is shorter in
  every case: 7.8 against 8.8 s, 17.4 against 20.5 s, and 44.6 against 55.4 s (1.1.0 at 21 GiB).
- **The 256K rows** were fed in two processes through a session file (the first half of the ids, saved, then loaded
  by a second process that ingested the second half and generated; not measured for 1.1.0): 109.81 + 123.50 s at
  21 GiB with 1.0.1 (129,461 and 129,463 tokens), 103.72 + 123.80 = 227.52 s at 17 GiB
  with 1.0. The engine used the same 4 segments it would have used in one
  process; the second model load and the session save and load (under 1 s) are left out. It is a measurement of the
  ingestion, not of one user request. With 1.0.1 at 21 GiB the whole was 2.5 % slower, all of it in the first
  process (single runs; not explained).
- **Memory during the pass at 21 GiB:** with 1.1.0, 3.64 GB of RAM available before the pass and at least 2.86 GB
  during it at 66,066 tokens. With 1.0.1: 3.57 GB before the pass and at least 2.71 GB during it at 66,066 tokens;
  2.92 / 2.12 GB and 3.15 / 2.35 GB in the two 256K processes. At default settings (1.0.1): 2.92 to 3.04 GB before the
  pass, at least 2.18 GB during it. The pass shrank the expert slab from 2,784 to 896 (first 256K process) and 704
  slots (second), and the slab grew back to 2,592 and 2,400 after it. The smallest free VRAM the engine saw was 0.28
  to 0.51 GB; `nvidia-smi`, sampled every 0.7 s, never showed less than 955 MiB. No display or driver event.
- **The kernel compile of 1.3.0** (not measured again for 1.4.0), once after installation or an update: with an empty kernel cache the engine was ready
  after 20.2 s instead of about 14, and the first 4K prompt took 18.6 s instead of 4.2 (one run, 17 GiB, a build with
  nearly the final rule). With `--mtp-spec on` the start took 33 s (one run).
- **The kernel compile, once after installation (1.1.0).** The engine compiles its GPU kernels at run time and keeps
  them in its own [kernel cache](../HOW-IT-WORKS.md#compiled-kernels-and-the-kernel-cache) next to `nc.exe`. The first
  start after installation, or after an update of the engine or of the NVIDIA driver, compiles them:
  about 3 s more in the warm-up token (3.4 s against 0.4 s) and about 8.6 s more to the first token of the first
  4,113-token prompt (15.9 to 16.0 s against 7.3 to 7.4 s), measured at `--ram-gb 17` with the default 1024 MB
  reserve, 2 repetitions; the first start wrote 107 files into `kernel-cache\`. A third start from another working
  folder wrote no file and took the time of the second. Later starts do not pay it, from whatever folder `nc.exe` is
  started; generation speed and the generated tokens are the same.
- **In 1.0.1 every start from a new folder paid that compile.** NVRTC kept its own cache entries in the NVIDIA
  driver's cache folder, and they depended on the folder `nc.exe` was started from: the first process started from a
  folder where the engine had never run compiled all its kernels again, about 8.6 s of CPU time on the engine
  thread, about 1 s of it in the warm-up token and 6 to 7 s in the first long prompt. At 21 GiB the 4,113-token
  prompt took 13.4 to 13.6 s to the first token in such a process (warm-up token 1.3 to 1.4 s) against 6.9 s from a
  folder already used (warm-up token 0.2 to 0.4 s). At default settings the first 4K prompt of a series took 13.24
  and 13.52 s and the next one 6.65 and 6.68 s, with a normal warm-up token (0.26 s); whether that was the same
  compile was not checked.
- **The 16K pass at 17 GiB** took 13.81 and 13.86 s in two runs and 15.24 s in a third. During the slower run other
  programs used more CPU time (9.3 against 6.6 CPU-seconds during the prompt) and the pass found fewer experts in VRAM
  (1,372 against 1,468; the expert slab had 2,464 slots before it instead of 2,528); the suite did not flag it (its
  threshold is one core on average), so it is kept.
- **Below 150 tokens** prompts are fed token by token. At 1,020 tokens the pass is already 3.0 times faster to the
  first token than token steps (5.67 s against 16.89 s, 17 GiB, 1.0.1); the crossover itself was not measured on
  the final engine (the threshold comes from development measurements of an earlier token path).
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
  attention caches took part of it (1.2.0 and 1.1.0: table above). With 1.0.1 at 21 GiB, 58.84 tokens/s (57.11 and
  60.58) over the 128 tokens after 4K and 62.66 over 256 tokens after 64K, against 72.46 after the short prompts
  (different texts, so only a rough comparison); at 17 GiB, 50.81 and 52.07 tokens/s over the 64 tokens after a 1K and
  a 4K prompt with learnt statistics (1.0.1), 33 to 41 from a fresh start (1.0). The slab fills again as generation
  goes on (68.82 tokens/s over 512 tokens after 16K at 21 GiB).
- **The first long prompt after a new build** took about 8 s longer at 4K in an emulation (17 GiB, 1.0): with the
  NVIDIA driver's kernel cache disabled for one process (`CUDA_CACHE_DISABLE=1`), 15.5 s instead of 7.0 s at 4K and a
  warm-up token of 1.7 s instead of 0.3 to 0.5 s; with the cache in use, later prompts take the normal time. In 1.1.0
  this is the one-time compile after installation described above.

## Context length

The default context window is 262,144 tokens. The figures of this section are for contexts within it and were measured
with 1.0.1: the largest is **258,987 tokens** (the 258,924-token prompt above, then 64 generated tokens). The
attention caches take their VRAM from the expert slab as the context grows: 1.36 GB of FP8 caches at 259K tokens.
Generation after the prompt, at 21 GiB with a 256 MB reserve (not measured for 1.1.0), with 1.0.1: 41.76 tokens/s at
259K (slab 2,400 experts after the prompt; lookups 17.4 % from VRAM, 76.8 % from RAM, 4.1 % demand reads, 11.40 misses
per token against 3.66 after a short prompt). At 17 GiB (1.0): 53 tokens/s at 66K and 33 at 259K (slab 2,144 experts
after the prompt, 22.19 misses per token), with at least 1.21 GB of VRAM free in every long run; 39 at 130K (1.0.1).
The slab grows back at the next conversation.

## Contexts beyond 262,144 tokens

`--ctx` accepts up to 1,048,576 tokens, the number of positions of the model's configuration.

**Version 1.4.0** read a prompt of 1,045,097 tokens in one go, in one process, in **521.4 s** (8.7 minutes,
2,004 tokens/s) with `--ctx 1048576 --ram-gb 17 --vram-reserve-mb 256` and the speculative head off. 1.3.0 took 538.6 s with
20 GiB, and an earlier build of it 539.4 s with 17. The
five planted numbers came back right, and the 44 tokens of the answer are those of the earlier versions, at 28.5
tokens/s (31.9 with 1.3.0, which had 3 GiB more for the experts). One run. **It leaves little memory free**: 5.3 GB of RAM at the
lowest, 23.4 GiB having been available before the start. Not tried with 1.4.0: the same with 20 GiB.

**Version 1.3.0** read a prompt of 1,045,097 tokens in one go, in one process, in **538.6 s** (just under 9 minutes, 1,941
tokens/s) with `--ctx 1048576 --ram-gb 20 --vram-reserve-mb 256` and the speculative head off; 16 segments of 65,319 tokens,
five of the eight attention caches parked in RAM, no wait for the SSD. The five planted numbers came back right, and the 44
tokens of the answer are those of the earlier versions, at 31.9 tokens/s. One run. **It leaves little memory free**: the engine
saw 2.9 GB of available RAM at the lowest and 0.42 GB of VRAM within its budget (`nvidia-smi`, every 2 s: at least 536 MiB
physically free). More than 24 GiB of RAM were available before the start.

With 17 GiB, an earlier build of 1.3.0 read it in 539.4 s and answered at 27.8 tokens/s (one run). That is the setting to try
with less free RAM: 21.3 GiB were available before the start and 2.4 GB at the lowest. Not tried: such a prompt with the
speculative head, or beside other programs that need memory.

**Version 1.2.0** read the same prompt of 1,045,097 tokens in 12.0 minutes and then generated at 30.3 tokens/s over
the 44 tokens of its answer. One run, `--ctx 1048576 --ram-gb 20 --vram-reserve-mb 256`, in four processes with a
session file in between; loading the model and the sessions is not counted.

| Part | Tokens | Ingestion | Tokens/s | Caches parked |
|---|---:|---:|---:|---:|
| 1 | 261,272 | 163.1 s | 1,602 | 0 of 8 |
| 2 | 261,273 | 174.6 s | 1,497 | 0 of 8 |
| 3 | 261,273 | 186.1 s | 1,404 | 3 of 8 |
| 4 | 261,275 | 198.0 s | 1,320 | 4 of 8 |
| **sum** | | **721.8 s** | 1,448 | |

All five planted numbers were recalled (see below for the test). The session file of the whole prompt takes 5.45 GB;
it was saved in 11.7 s, and loaded in 2.9 s with every checksum verified, plus about 15 s for the model. An answer
saved in the middle and continued by another process went on with the same 100 tokens, at 50.33 tokens/s. At the
lowest 2.71 GiB of RAM were available, and 0.40 GB of VRAM were free during the pass.

**Recall.** Before the changes to the ingestion described below, each window was tried once with one prompt that
filled it to about 99 %: the project's own source and text files, each file once, with five invented facts near the
start, at 25, 50 and 75 % and near the end. The prompt ended with a question that asked for the five numbers. The
answer was greedy.

| Window | Prompt tokens | Facts recalled | Attention caches | Expert slots left in VRAM, of 2,528 | Session file |
|---:|---:|---:|---:|---:|---:|
| 262,144 | 260,314 | 5 of 5 | 1.31 GB | 2,144 | 1.38 GB |
| 524,288 | 521,457 | 5 of 5 | 2.59 GB | 1,760 | 2.74 GB |
| 786,432 | 777,776 | 5 of 5 | 3.90 GB | 1,344 | 4.07 GB |
| 1,048,576 | 1,045,097 | 5 of 5 | 5.18 GB | 928 | 5.45 GB |

This is one easy retrieval question for each window, on one kind of text. It shows that the whole context is read, not
how well the model reasons over it. The prompts were fed in 2 to 4 processes through session files. Reproducibility at
these lengths was checked on one case only: the 44 tokens after the whole prompt stayed the same after the changes to
the ingestion.

**Where the time goes.** The attention of a new token costs more as the context grows, and the caches take VRAM from
the segments of the pass. The development runs below used a 17 GiB arena and the default VRAM reserve on a machine
that was also doing other work, one run each. They compare builds with each other and are **not** the figures of the
release, which are in the table above.

| Part of the 1,045,097-token prompt | Before | Parked caches, larger segments, selection by blocks |
|---|---:|---:|
| tokens 1 to 261,000 | 224.0 s | 228.1 s |
| to 522,000 | 300.7 s | 294.2 s |
| to 784,000 | 386.7 s | 364.4 s |
| to 1,045,097 | 684.2 s | 477.7 s |
| whole prompt | 1,595.6 s | 1,364.3 s |

In the last part the SSD reads fell from 1,390 to 129 GB. The rest of the work on the pass came after this column: the
fused search and the new attention kernel (60,000 tokens behind a context of 783,821: 101.9 to 70.4 s), the faster
dense products, the reads on their own thread and nothing computed past the last mixer (63.6 s), the integer
pre-filter (47.0 s) and the faster routing (46.4 s). With all of it, the same prompt again:

| Part of the 1,045,097-token prompt | Before | All changes | Segments | Caches parked |
|---|---:|---:|---|---:|
| tokens 1 to 261,000 | 224.0 s | 164.6 s | 4 x 65,318 | 0 |
| to 522,000 | 300.7 s | 176.3 s | 5 x 52,255 | 0 |
| to 784,000 | 386.7 s | 187.3 s | 4 x 65,319 | 4 of 8 |
| to 1,045,097 | 684.2 s | 198.9 s | 4 x 65,319 | 5 of 8 |
| whole prompt | 1,595.6 s | 727.0 s | | |

The 44 tokens generated after the prompt were the same in the three columns, and none of the parts of the last one
waited for the SSD. Generation after the whole prompt ran at 21.5 tokens/s. The dense products now take about half of
the time (calculated from the kernel times of 60,000 tokens).

`--vram-reserve-mb 256` made the first version of the pass 12 % faster at a million tokens. With parked caches it
brings nothing measurable.

## Resources

Per run, from the process and the engine's report:

| Run | Peak RAM (working set) | Peak commit | RAM arena (pinned) | Engine VRAM | Peak VRAM used (whole GPU) | Smallest free VRAM | Expert bytes read from the SSD per generated token |
|---|---|---|---|---|---|---|---|
| `code`, 20 GiB, 256 MB (1.3.0) | 21.9 GB | 38.1 GB | 21.5 GB | 15.84 GB | 16.07 GB | 0.63 GB | 12.0 MB |
| 64K request, 20 GiB, 256 MB (1.3.0, 2 runs) | 22.8 GB | 38.4 GB | 21.5 GB | 15.88 GB | 16.13 GB | 0.58 GB | 27.3 MB |
| `code`, default settings (1.3.0, 2 runs) | 23.3 GB | 38.3 GB | 22.8 GB | 14.68 GB | 14.91 GB | 1.04 GB | 11.6 MB |
| `code`, 20 GiB, 256 MB (1.2.0) | 21.8 GB | 37.5 GB | 21.5 GB | 15.41 GB | 15.70 GB | 0.36 GB | 14.4 MB |
| 64K request, 20 GiB, 256 MB (1.2.0) | 22.6 GB | 38.2 GB | 21.5 GB | 15.44 GB | 15.70 GB | 0.32 GB | 32.4 MB |
| `code`, default settings (1.2.0, 2 runs) | 22.5 GB [22.3-22.7] | 37.4 GB | 22.2 GB | 14.66 GB | 14.90 GB | 1.11 GB | 14.4 MB |
| `code`, 21 GiB, 256 MB (1.1.0) | 22.8 GB | 38.6 GB | 22.5 GB | 15.45 GB | 15.70 GB | 0.31 GB | 15.6 MB |
| 64K request, 21 GiB, 256 MB (1.1.0) | 23.6 GB | 39.2 GB | 22.5 GB | 15.48 GB | 15.70 GB | 0.27 GB | 19.0 MB |
| `code`, default settings (1.1.0, 2 runs) | 22.8 GB [22.8-22.9] | 37.8 GB | 22.6 GB | 14.59 GB | 14.90 GB | 1.16 GB | 17.1 MB |
| `code`, 21 GiB, 256 MB (1.0.1) | 22.8 GB | 38.6 GB | 22.5 GB | 15.45 GB | 15.71 GB | 0.34 GB | 21.4 MB |
| 64K request, 21 GiB, 256 MB (1.0.1) | 23.6 GB | 39.1 GB | 22.5 GB | 15.48 GB | 15.71 GB | 0.30 GB | 23.6 MB |
| `code`, 22.5 GiB, 256 MB (1.0.1) | 24.4 GB | 40.2 GB | 24.2 GB | 15.45 GB | 15.71 GB | 0.34 GB | 18.1 MB |
| `code`, default settings (1.0.1) | 23.3 GB [22.8-23.4] | 38.3 GB | 23.1 GB | 14.70 GB | 14.90 GB | 1.09 GB | 21.8 MB |
| `code`, 17 GiB (1.0) | 18.5 GB | 33.5 GB | 18.3 GB | 14.59 GB | 14.90 GB | 1.15 GB | 35.8 MB |
| 64K request, 17 GiB (1.0) | 19.3 GB | 34.0 GB | 18.3 GB | 14.62 GB | 14.90 GB | 1.12 GB | 42.2 MB |

The SSD column is the expert bytes the generation read (`tiers.ssd_bytes_read`) divided by the generation steps. The
1.0.1 values of that column were not computed from the 1.0.1 benchmark runs of the other 1.0.1 figures; computed from
those runs the same way as the 1.1.0 rows, they are 18.4 MB for `code` and 21.0 MB for the 64K request, against 15.6
and 19.0 MB with 1.1.0 (the 1.0.1 default-settings row was not recomputed). SSD bytes per token at 21 GiB for the
other prompts (1.0.1, same caveat): `fr` 12.7 MB, `story` 8.7 MB, `math` 14.7 MB. The smallest free VRAM is the
smallest of the `nvidia-smi` samples (every 2 s) and of what the engine itself saw at the end of the run and during a
pass; for 1.3.0 at 20 GiB, which fills its Windows budget on purpose, it is the `nvidia-smi` value alone (over the whole
series at least 0.54 GB). No display or driver event occurred in any run. The suite's free-RAM check asks for the arena plus
`-RamMarginGb` (4.5 GB by default; 1.9 GB for the maximum configuration on this empty machine), plus 1.5 GB more
before a prompt of 32K tokens or more.

## Determinism and sessions

**1.5.0 against the versions before.** The same token ids in all 22 runs of its series. The other checks are in
[CORRECTNESS.md](../CORRECTNESS.md#what-exact-means-here).

**1.4.0 against the versions before.** The same token ids: the four 500-token conversations and the answers after 4K, 16K and 64K
tokens, with the head off and on, the answer after 1,045,097 tokens with the head off, all runs of the benchmark series, and one text
at default settings without a statistics file. Against a development build of 1.4.0 from before the last changes to the step and to
the prompt pass, also the same: 2,011 rows of logits of the four conversations bit for bit, saved sessions exchanged between the two
programs, a picture, and chats through the server with the game mode switched in between.

**1.3.0 against 1.2.0.** The four 500-token reference conversations give the same token ids with the speculative head off
and on, and so do the answers after prompts of 4K and 16K tokens (off and on), 64K and 1,045,097 tokens (off). All 100 runs of
the 1.3.0 benchmark series at 12, 17, 20 and 21.5 GiB and at default settings, with the head off and on, gave the token ids
of 1.2.0.

**1.2.0 against 1.1.0.** In the benchmark runs above every group of 1.2.0 gave the token ids of the matching 1.1.0 group:
the four prompts at 20 GiB and at default settings, `code` also at 12 and 17 GiB, and the tokens after the 4K, 16K and
64K prompts. The further checks are in [CORRECTNESS.md](../CORRECTNESS.md#what-exact-means-here).

**1.1.0 against 1.0.1.** None of the 1.1.0 mechanisms changes the arithmetic: on the teacher-forced logits check of
the release tests, 1.1.0 at its defaults gives logits byte-identical to those of 1.0.1, with packing off and on and
through the ingestion pass, and the same generated tokens for the same prompt, options and seed. The fidelity figures
of [CORRECTNESS.md](../CORRECTNESS.md#the-fidelity-benchmark) and the determinism results below were measured with 1.0.1
and carry over to 1.1.0 unchanged. Checked on the release binary: `nc logits` over the same 120 positions gave
byte-identical files with 1.0.1 and 1.1.0 with packing off, with packing on and through the ingestion pass; the four
500-token reference conversations gave the same token ids; and every group of the 1.1.0 benchmark runs gave the same
token ids as the matching 1.0.1 group (`code` with seed 1101: `9e07a74059013670` at 6, 12, 17 and 21 GiB and at
default settings).

The results below were measured with 1.0.1. Runs with the same prompt, seed, token budget and ingestion option
generated the same token ids in every group of repeated runs: 16 groups at 21 GiB (up to 5 runs per group, from a
fresh start and from learnt statistics), 4 at default settings and 4 at 22 GiB. `code` with seed 1101 gave the same
tokens at every arena measured, 6, 12, 17, 21, 22 and 22.5 GiB, from a fresh start and from learnt statistics (hash
`9e07a74059013670`). At 17 GiB, `--ingest steps` and the pass gave the same tokens at 4K and different ones at 1K (a
near-tie can make them differ: [CORRECTNESS.md](../CORRECTNESS.md#reproducibility)), and a session saved at token 128 at
17 GiB and loaded at 6 GiB in another process continued identically (save 0.01 s, load 0.03 s, 32.7 MB).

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

**Live statistics** (`GET /health` and `usage.engine`, [API.md](../API.md#health-and-live-statistics)): the same 300-token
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
gains measured during development, described in [HOW-IT-WORKS.md](../HOW-IT-WORKS.md): lossless 12-bit packing (1.3 to
1.4 ms per step on the engine floor), speculative reads (1 to 4 % depending on the miss rate), placement by
conversations once the usage file holds 8 of them (4.8 % on an earlier binary). The canonical expert arithmetic costs
about 0.2 ms per token.

## The speculative head

`--mtp-spec on` ([how to use it](../USAGE.md#the-speculative-head), [how it works](../HOW-IT-WORKS.md#the-speculative-head)) is
experimental and off by default. **With 1.5.0** turning it on gave 128.21 against 122.40 tokens/s at 20 GiB (256 MB reserve; +5
%): code +7 %, French +1 %, the story +7 %, mathematics +8 %; the 99th percentile between two tokens is 48 against 43 ms. **With
1.4.0** it gave at 20 GiB (256 MB reserve) 127.40 against 118.24 tokens/s (+8 %): code +9 %, French +4 %, the story +7 %,
mathematics +10 %; the 99th percentile between two tokens is 48 against 44 ms. At default settings: 124.38 against 117.41 (+6 %).
**With 17 GiB it gains nothing**: 108.46 against 108.16, and French is 2 % slower. After a long chat turn about 18 MB of VRAM, the
room of 5 or 6 experts, stay in use with it (seen on a build before the release; the answers are the same).

**With 1.3.0**, at more settings ([Generation](#generation)), turning it on changed:

| Setting | All prompts | code | French | story | mathematics | 99th percentile between two tokens, ms |
|---|---|---|---|---|---|---|
| 21.5 GiB, 256 MB (tight) | +6 % | +12 % | +3 % | +6 % | +10 % | 48 to 52 |
| 20 GiB, 256 MB | +5 % | +9 % | +1 % | +4 % | +8 % | 51 to 55 |
| default settings (21.2 to 21.3 GiB) | +4 % | +8 % | +1 % | +4 % | +8 % | 50 to 56 |
| 17 GiB, 256 MB | +3 % | +9 % | **-2 %** | +2 % | +5 % | 60 to 62 |
| 12 GiB, 256 MB | +1 % | +2 % | **-4 %** | **-2 %** | +5 % | 79 to 87 |

**So it is worth turning on from about 20 GiB for the experts**: there, with 1.3.0, each of the four prompts is at least as fast, French only
just. With less, it depends on the text. The longest waits get a little longer at every size. Other texts can differ: on the
four 500-token texts of the development, at 17 GiB, the measured release program was faster with it on all four (97.6 to 103.4
tokens/s on average, 2 runs each).

The figures below were measured while it was built, at 17 GiB with 500 tokens per text, against an engine started
**without** it, which keeps 586 MB for about 190 more experts. The tokens were the same everywhere.

| Text | Off, tokens/s | On, tokens/s | 99th percentile between two tokens, off / on, ms | Runs |
|---|---|---|---|---|
| code | 76.55 | 82.97 | not kept / 101 | 3 / 3 |
| French | 77.72 | 81.69 | not kept / 104 | 2 / 2 |
| story | 91.70 | 96.85 | not kept / 66 | 2 / 2 |
| mathematics | 80.22 | 88.30 | not kept / 98 | 2 / 3 |

- **Waits.** Without it the 99th percentile lay between 57 and 102 ms in these runs. With it, it is level on code and
  mathematics and 4 to 5 ms longer on French and the story.
- **Temperature 0:** code 73.7 to 82.7 tokens/s (+12 %), French 77.5 to 81.6 (+5 %; one run each).
- **After long prompts** (one run each, 256 tokens): 60.75 to 62.68 tokens/s after 16,394 tokens, 58.31 to 62.19 after
  66,066; the first token comes 0.2 to 0.4 s later.
- **How good the guesses are.** With 256 experts at 2 bits, 0.64 of the proposals were right on code, 0.55 on French, 0.49
  on the story and 0.69 on mathematics; of those sure enough to run, 0.71 to 0.78. A guess takes about 0.45 ms.
- **What a step costs.** On code a step of two tokens took 20 to 22 ms, against 14 for one token; most of the difference
  is the waiting for the second token's experts.
- **Number of experts.** All 512 at 2 bits give no more than 256; 128 at 4 bits gave 1 to 3 % less for the same memory.

## What the changes of 1.4.0 were worth

Measured during development on an RTX 5070 Ti, with the same tokens on both sides. As in the tables below, these are differences
between two builds, made to choose the defaults: **they do not add up, and they are not the speed of the release**. A negative
time is faster. "Pairs" are pairs of runs, one of each build, mostly in mirrored order.

| Change | Speculative head off | on | Conditions |
|---|---|---|---|
| Work of up to four layers queued ahead (`--chain-gates`), the late look-ahead (`--late-lookahead`) and the cheaper guess, together, ms per token | -0.63 | -0.41 | 500 tokens, 20 GiB, 8 pairs each |
| of these, the guess that reads a quarter of the vocabulary, ms per token | no part | -0.06 | the same |
| Experts guessed on the processor (`--warm-guess`) also in steps of two tokens, ms per token | no part | -0.23 | 20 GiB, 8 pairs |
| Prompt pass: second matrices, two streams, larger submissions, first token after 16K | -6 % | not measured | 17 GiB, 8 pairs |
| the same after 64K | -4.5 % | not measured | 17 GiB, 4 pairs |

- The [library of routings](#the-library-of-routings) was measured in the final series, with and without it.
- **The cost of the faster prompt pass:** the first 100 tokens after a prompt were about 1 % slower, 10 to 25 ms in all.
- Smaller gains, measured on other builds: the dense layers in two launches (`--ffn-cols`), the kernel that reads the next weights
  (`--gpu-reader`), the guess on the processor (`--warm-guess`) and the slot sizes in RAM (`--ram-classes`).

Tried and left out of 1.4.0: a third token per step, loading experts from the SSD on the word of the guess, a larger table of
embedding rows ([used since 1.5.0](#the-table-of-embedding-rows)), and the 1-bit ranking by groups for the main output head.

## What the changes of 1.3.0 were worth

Measured during development with 500 tokens per text, on an RTX 5070 Ti, at a 17 GiB arena unless a row says otherwise.
Like the table for 1.2.0 below, these are differences between two settings or builds, made to choose the defaults; **they do
not add up**, and none of them changes a token. A negative time is faster.

**Generation**

| Change | code | French | story | mathematics | Pairs |
|---|---|---|---|---|---|
| Second matrix of the VRAM experts by columns (`--slab-cols`), tokens/s | 78.4 to 79.8 | 80.8 to 82.6 | 94.4 to 97.3 | 82.1 to 84.9 | 1 to 2 |
| First block's large product from a table (`--mix0-cache`), tokens/s | 79.1 to 79.8 | 81.3 to 82.3 | 97.0 to 98.2 | 84.7 to 85.5 | 1 to 2, some disturbed |
| Mixer matrices at 11.4 bits (`--mix11`), ms per token | -0.14 | -0.18 | -0.19 | -0.17 | 5 to 7 |
| GPU experts beside the mixer (`--expert-tail`), ms per token | -0.20, -0.25 | -0.28 | -0.36, -0.38 | -0.27, -0.32 | 1 to 2 |
| One graph per block (`--graphs`), with the row above, ms per token | -0.54, -0.46 | -0.56, -0.46 | -0.53, -0.47 | -0.49, -0.43 | 2 |
| VRAM filled to 512 MB free (`--vram-floor-mb`), ms per token | -0.18 | -0.23 | -0.14 | -0.25 | 7 |
| Displaced VRAM experts read back (`--read-back`), 20 GiB, tokens/s | 83.1 to 84.1 | 88.0 to 89.9 | 98.5 to 100.2 | 88.3 to 89.8 | 2 |
| Idle CPU threads read ahead (`--warm`), with the speculative head, ms per token | -0.29 | -0.15 | 0.00 | -0.23 | not kept |
| The same without it, ms per token | -0.29, -0.23 | -0.09, -1.21 | -0.29, +0.04 | -0.45, -0.10 | 2, all disturbed |

A single miss read in 16 pieces instead of 12 takes 0.696 ms instead of 0.717 (4,400 misses, two runs of each).

**First token**, seconds:

| Change | 512 | 2K | 4K | 16K | 64K | Runs |
|---|---|---|---|---|---|---|
| Shards read past the file cache, a new reader and conversion, more read-ahead (20 GiB) | 3.66 to 2.49 | 5.03 to 3.60 | 5.73 to 4.26 | 10.55 to 10.32 | 40.81 to 40.54 | 2 each, 64K 1 |
| Dense products from weights decoded once (from 8,192 tokens) | | | 4.8 to 4.9 | 9.7 to 8.8 | 37.5 to 33.6 | 1 to 2 |
| Kernels loaded beside the start (first long prompt of a process only) and the early router | 3.24 to 2.73 | 4.40 to 3.51 | 4.87 to 4.19 | 8.8 to 8.5 | 33.6 to 33.3 | 1 to 4 |

**Very long prompts**, first quarter of the million / 60,000 tokens behind a context of 783,821: 1.2.0 164.6 / 45.5 s;
position search on the tensor cores and skipped zero activations 154.9 / 38.9; attention on the selected positions, larger
parts and the first block once per distinct token 145.3 / 37.1; the dense products 129.1 / 33.8. One run each, 17 to 20
GiB.

**After a long prompt** (`--ingest-retain`, `--ingest-refill-ssd`): the pause in which the VRAM is filled again fell from
254 to 185 ms at 4K, 298 to 219 at 16K and 357 to 265 at 64K (20 GiB).

The four texts at 17 GiB, after the changes were joined: 91.6 tokens/s without the graphs and the experts beside the mixer,
95.9 with them, 97.0 with the VRAM floor and the rest (means).

Tried and left out of 1.3.0: converting the experts on the graphics card while a prompt is read (0.12 s at 4K for 320 MB of
VRAM), a library of routings on by default (`--topics`: a small one helped on familiar topics and cost a little on others; 1.4.0
has [a broader one](#the-library-of-routings)), the shared expert
and the GPU experts at the same time, a router product that raises the flag itself, and weights of the speculative head at 4
bits.

## What the changes of 1.2.0 were worth

Measured during development at a **17 GiB arena** with a 1,024 MB VRAM reserve, on the four 500-token reference
conversations. These are differences between two settings of one build, made to choose the defaults. They are not the
speed of the release (that is [Generation](#generation)), and they do not add up. "Pairs" are the [`nc
abbench`](../USAGE.md#other-commands) pairs that no other program disturbed. A negative number is faster.

| Change | ms per token | Pairs |
|---|---|---|
| [Draft head](../HOW-IT-WORKS.md#the-draft-head), VRAM cost included | -0.71 (mean of four texts, separate processes) | 7 runs with it, 4 without |
| `--promote-margin 10` instead of 3 | median -0.36 (-0.45 to -0.07) | 9 |
| `--promote-stream on --promote-tail on` | mean -0.14 (-0.36 to -0.05) | 5 |
| `--evict-by use` instead of `heat` | median -0.30 (code, mathematics) and -0.20 (French, story); -0.37 to +0.26 | 7 |
| `--host-trim on` | median -0.06 and -0.03 (-0.20 to -0.02) | 6 |
| `--gpu-ahead 21` instead of 0 | median -0.27, all pairs faster | 7 |
| `--ingest-heat auto`, tokens after a 64K prompt | +2.2 tokens/s | 2 against 2 runs |
| `--ingest-vacate drop --ingest-refill after`, first token after 4K / 16K / 64K | -0.61 / -0.62 / -0.91 s | 2, 2 and 1 |
| `--lookup 3` (off by default), three answers that copy their context | -0.8 to -3.1 | median of each |
| `--lookup 3`, the four reference conversations | median -0.05, 6 of 8 pairs faster | 8 |

An earlier build that held all of the changes to generation was compared with the 1.1.0 binary in separate processes at
17 GiB: 71.7 to 79.4 tokens/s on average over the four texts (code 65.5 to 73.9, French 69.6 to 75.7, story 81.1 to
90.0, mathematics 70.7 to 78.0), with the same tokens. Other programs disturbed some of the 1.1.0 runs; the two texts
without disturbance gained 1.2 ms per token.

With the draft head the four texts went from 72.6 to 76.5 tokens/s in that set-up. It was not compared on and off
with a 256 MB VRAM reserve, at long contexts, or on very open text (a high temperature with a small `min_p`).

Tried and not used by default, because they were slower or made no difference: reads through a Windows I/O ring, low-priority
speculative reads (+4.2 ms), a deeper look-ahead (+1.1 to +2.9 ms), slots of several sizes in the arena, a RAM copy of the most
used embedding rows (used since [1.5.0](#the-table-of-embedding-rows)), keeping displaced VRAM experts in RAM (+0.17 to +0.21 ms),
and discarding blocks of far positions by an upper bound (the bound almost never excludes a block, because neighbouring positions
have unrelated keys).

## What makes the numbers vary

- **Free RAM.** See [above](#ram-given-to-the-experts): the default arena follows the free RAM, and the maximum
  configuration needs an empty machine. Since 1.3.0 the idle memory of the other programs is taken back first
  ([the reference](#the-reference)).
- **Other programs.** Anything using the CPU, the SSD or the GPU slows the engine. During development one run of a
  conversation disturbed by other SSD activity fell to 48 tokens/s, against 64 to 67 undisturbed. A game or a video
  editor also takes VRAM, and the engine then has fewer expert slots from the start.
- **The text itself.** The four reference prompts range from 115.60 to 132.55 tokens/s at the maximum configuration
  with 1.5.0 (1.4.0: 112.22 to 128.91; 1.3.0: 96.79 to 114.89; 1.2.0: 82.97 to 96.19; 1.1.0: 74.30 to 84.68; 1.0.1: 66.26 to 78.27):
  some topics use a smaller set of experts.
- **The library of routings** helps most on subjects that its 143 texts cover ([above](#the-library-of-routings)).
- **The usage file**, and the first tokens of a new topic: see
  [above](#fresh-installation-learnt-statistics-and-new-topics).
- **Context length** and the tokens right after a long prompt: see [Prompt ingestion](#prompt-ingestion) and
  [Context length](#context-length).
- **The first start after installation** (or after an update of the engine or of the NVIDIA driver) compiles the GPU
  kernels once: see [Prompt ingestion](#prompt-ingestion). In 1.0.1 this happened at every first start from a new
  folder.
- **Variation between runs** of the same configuration is under 1 % in most rows above.

## Open points

- 1.5.0 was measured at 20 GiB (2 runs per prompt) and at default settings (1 run per prompt), and with one long prompt of 4,113
  tokens (2 runs). How much of its gain a server keeps that has been answering for hours was not measured.
- 1.4.0 was measured at 20 GiB, 17 GiB and default settings only, with 2 or 3 runs per prompt, 2 for each long prompt and one for
  the million tokens; everything named under
  [the reference](#the-reference) as not measured is open. What the library of routings is worth on texts unlike its own was only
  tried on a few prompts during development.
- 1.3.0 rests on 2 runs per prompt except at 20 GiB (3), on 2 runs for each long prompt and on one for the million tokens, all
  within one day ([the reference](#the-reference)).
- One machine. No other GPU, CPU, amount of RAM or SSD was measured; thread placement was measured on one 8-core
  Zen 5 only (hybrid processors, processors with two core complexes and hyper-threading switched off are untested).
- The first start after installation compiles the GPU kernels once (above). In 1.0.1 the slow first 4K prompt at
  default settings, with a normal warm-up token, was not traced to the compile.
- Not measured for 1.2.0: a 21 GiB arena, 6 GiB, long prompts at default settings, and everything else that has no row
  labelled 1.2.0. The long prompts, the million-token prompt and the 12 and 17 GiB points are one run each.
- Generation after a 4K prompt became slower in 1.2.0 (above). 1.3.0 repairs two causes: the pause while the VRAM is filled
  again, and the experts that had lost their place to the pass. It is back near the level of 1.1.0 (66.50 against 67.32), not
  above it.
- Not measured again for 1.1.0: 22 GiB, the 256K prompt, the domains, the held-out prompts and the cold and warm
  starts, the VRAM reserve probes, the 1K prompt and token steps, ingestion at default settings and at 17 GiB, the
  128K prompt, and the session and determinism scenarios; their 1.0.1 figures are kept above, labelled. The 1.1.0 4K
  ingestion row rests on one run, the 1.1.0 default-settings `code` and `math` figures on two runs each, and the
  first-start compile was measured at 17 GiB, not at the maximum configuration.
- Generation right after a long prompt is still slower for the first tokens (above).
- An explicit `--threads` above the number of usable logical CPUs is accepted without a warning and is much slower.
- Not measured at the maximum configuration: the context and session scenarios, the 1K prompt and token steps, the
  128K prompt (17 GiB figures above), the four-prompt set at 22.5 GiB (only `code`), prompts longer than 4K at 22
  GiB, and ingestion at default settings within the suite (single runs above). No same-arena speed comparison of
  1.0 and 1.0.1 was made.
- The 256K figures were measured over two processes, and the first run of a new build only by emulation.
- The quick and full profiles of the suite were not run on the release binary, and what the first expert file is
  worth alone comes from development measurements. Both files together were measured with 1.4.0 ([above](#generation)).

## Reproducing the figures

### The benchmark suite

`bench\run_bench.ps1` runs `nc run` (and `nc bench` for the request shapes) with fixed prompts, seeds and token
budgets, one engine process at a time, and keeps every run's JSON report. Before it starts it checks free RAM, free
VRAM, free disk space and its input files, and it refuses (after waiting up to 2 minutes) rather than push the
machine into swapping. It writes only inside its output folder. The runs of the reference, from the repository
root, each starting from the same learnt statistics (`work\usage_warm.bin` of a first run that has the coldwarm
scenario; the 21 GiB run rebuilds a byte-identical file):

```powershell
# 1.5.0 and 1.4.0: the maximum configuration; more folders with '--vram-reserve-mb 256 --mtp-spec on', with '--vram-reserve-mb 256 --topics off'
# and with -RamGb 17; the default settings with -RamGb default and no -EngineArgs; the request shapes with -Scenarios shapes -Shapes 4096x256,16384x256,65536x256
powershell -NoProfile -ExecutionPolicy Bypass -File bench\run_bench.ps1 -Profile standard -Engine dist\nc.exe `
    -Checkpoint D:\models\nano -RamGb 20 -EngineArgs '--vram-reserve-mb 256' -RamMarginGb 1.9 -Scenarios gen `
    -UsageFile C:\nc-bench\usage_warm.bin -OutDir bench\results\v140-max-20

# 1.3.0: the maximum configuration and the request shapes; a second folder with '--vram-reserve-mb 256 --mtp-spec on' and
# -Scenarios gen; the default settings with -RamGb default as below, without and with -EngineArgs '--mtp-spec on';
# -RamGb 12, 17 and 21.5 with -Scenarios gen -Repeats 2
powershell -NoProfile -ExecutionPolicy Bypass -File bench\run_bench.ps1 -Profile standard -Engine dist\nc.exe `
    -Checkpoint D:\models\nano -RamGb 20 -EngineArgs '--vram-reserve-mb 256' -RamMarginGb 1.9 -Scenarios gen,shapes `
    -Shapes 512x128,4096x128,16384x512,65536x256 `
    -UsageFile C:\nc-bench\usage_warm.bin -OutDir bench\results\v130-max-20

# 1.2.0: the maximum configuration and the request shapes; the default settings with -RamGb default as below
powershell -NoProfile -ExecutionPolicy Bypass -File bench\run_bench.ps1 -Profile standard -Engine dist\nc.exe `
    -Checkpoint D:\models\nano -RamGb 20 -EngineArgs '--vram-reserve-mb 256' -RamMarginGb 1.9 -Scenarios gen,shapes `
    -UsageFile C:\nc-bench\usage_warm.bin -OutDir bench\results\max-20

# 1.0.1 and 1.1.0: the maximum configuration: 21 GiB arena, 256 MB VRAM reserve, 22.5 GiB as the extra sweep point. -RamMarginGb 1.9:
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

Close every program first: the maximum configuration was measured with 23.3 GiB or more available (1.1.0 at 21 GiB:
24.6 GiB or more; 1.2.0 to 1.5.0 at 20 GiB: about 23.5 GiB or more; 1.3.0 at 21.5 GiB: 24.4 GiB). The 1.0.1 runs above also passed
`-ExpertFile` with the path of the expert file (the default `auto` finds the same `data\experts.ncx`), the 1.1.0 runs
`-ExpertFile` and `-ExpertFile2` with the paths of both files (the defaults find the same files in `data\`), one
scenario per suite. The 1.0.1 runs passed `-GpuLockScript` (one GPU job at a time on the development machine); each
1.1.0 suite ran whole inside such a lock. None of this changes a figure. `-EngineArgs` and `-RamMarginGb` are recorded
in the results' `env.json` (`engine_args`, `ram_margin_gb`) and printed in `summary.md`.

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
- **The kernel compile.** With 1.1.0 the GPU kernels are compiled once, at the first start after installation, and
  kept in `kernel-cache\` next to `nc.exe`: run the engine once before a measurement and no run of a suite includes
  the compile. With 1.0.1 the first engine of a new output folder compiled the kernels again (the script starts every
  engine from the output folder's `work\` folder); the 1.0.1 ingestion figures above from 1K to 64K are later runs of
  their suites, or runs made after an unrecorded run from the same folder.
- **Results**: the output folder holds every run's report and console output, `summary.md` (ending with a block for the
  README; `python -I bench\summarize.py <folder> --readme README.md` writes it in place, between the README's two
  marker comments) and `summary.json`; `python -I bench\plot.py <folder>\summary.json --out docs\img` draws the
  charts.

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
[bench/README.md](../../bench/README.md).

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
- Do not time the first run after installation or after an update: it compiles the GPU kernels
  ([Prompt ingestion](#prompt-ingestion)).
- To compare two option sets that can change on a loaded engine (the switches of the token path), `nc abbench` runs
  them on one engine from the same saved state ([USAGE.md](../USAGE.md#other-commands)); options fixed for the process
  (the arena, the expert files, packing) need one process per run.
- Give every run the same starting usage file (a copy): every run updates the file it is given.
- Read `generation: ... tokens/s` at the end of the output, or `gen_tps` and `misses_per_token` in the JSON report
  ([what they measure](#what-the-figures-measure)); its `foreign_other_cpu_s` (CPU time used by other programs during
  the measured window) tells you whether something else was running.
- Run each configuration at least twice, alternating the order (A, B, B, A), and discard runs that other programs
  disturbed.
- `nc bench --tokens 128 --repeat 3 --usage C:\nc-bench\scratch.bin` is a quick greedy check; its later passes find
  the experts already in memory and are faster than a real conversation.

## Being studied

Not in this release, without a measured gain, and no promise: the VRAM refill after a long prompt spread over several tokens.
