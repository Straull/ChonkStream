# Performance

What you can expect from ChonkStream (nc.exe), how it was measured, and how to measure your own PC. The newest series comes first. The
tables of the versions 1.0 to 1.5 are in [history/PERFORMANCE-1.0-to-1.5.md](history/PERFORMANCE-1.0-to-1.5.md), with nothing left out. Why a miss costs what it costs
is explained in [HOW-IT-WORKS.md](HOW-IT-WORKS.md#what-a-miss-costs).

## Contents

- [Real use, version 1.6.0](#real-use-version-160): [the main figures](#the-main-figures), [conditions](#conditions),
  [by kind of work](#by-kind-of-work), [over the length of an answer](#over-the-length-of-an-answer), [settings](#settings),
  [short questions](#short-questions), [the fixed form](#the-fixed-form), [runs left out](#runs-left-out),
  [what it does not show](#what-this-series-does-not-show)
- [Context length](#context-length)
- [Quality: what the FP8 cache changes](#quality-what-the-fp8-cache-changes)
- [Reproducing the figures](#reproducing-the-figures)
- [What the figures measure](#what-the-figures-measure)
- [Generation: the short prompts, by version](#generation)
- [RAM given to the experts](#ram-given-to-the-experts)
- [How often the SSD is needed](#how-often-the-ssd-is-needed)
- [The library of routings](#the-library-of-routings)
- [The table of embedding rows](#the-table-of-embedding-rows)
- [Prompt ingestion](#prompt-ingestion)
- [Contexts beyond 262,144 tokens](#contexts-beyond-262144-tokens)
- [Determinism and sessions](#determinism-and-sessions)
- [The speculative head](#the-speculative-head)
- [What makes the numbers vary](#what-makes-the-numbers-vary)
- [Open points](#open-points)
- [Being studied](#being-studied)

## Real use, version 1.6.0

The figures published before came from four prompts of 77 to 132 tokens and 256 generated tokens. Nobody works like that. This series
measures coding tasks with their files, chats, a long manual, an agent with tools, contexts up to 512K tokens and answers of thousands of
tokens. The scenarios, the settings, the headline and the rules for leaving a run out were written down before the first run. No setting
was changed and no run was repeated because of its figure.

### The main figures

**Coding: 120.4 tokens/s** (nine runs, 115.1 to 122.8), all of it thinking. The prompts have 10,099 to 13,017 tokens, all from this
project's own source files. The first token came after 6.7 s; with this waiting it is 110.5 tokens/s. Default settings, no learnt
statistics, speculative head off, 23.4 GiB of RAM available before a run. Behind 128K tokens it was 113.1 tokens/s, behind 256K 107.1.

Three things belong to this figure:

1. **It is the speed of thinking.** All nine coding answers were cut at 8,192 tokens, after 73 s (median), and none had reached the first
   word of the answer itself. The same is true of every run behind 4K to 512K tokens with an answer of thousands of tokens. The text is
   real reasoning about the task, not a loop. How long a finished coding answer takes was not measured.
2. **The beginning is slower.** The first 225 to 253 tokens of a coding answer ran at 75.6 tokens/s. A short answer behind a long prompt stays
   at 80 to 91 tokens/s ([below](#context-length)).
3. **Three tasks are not "coding in general".** All three come from this project. The range shows different answers on the same PC, not
   other kinds of work.

### Conditions

- **PC:** NVIDIA GeForce RTX 5070 Ti 16 GB (it also drives the display; driver 621.47), AMD Ryzen 7 9800X3D (8 cores, AVX-512), 32 GB
  DDR5-6000 (31.1 GiB usable), Sandisk PC SN5100S 1 TB NVMe SSD, Windows 11.
- **Program:** `nc.exe` 1.6.0 (SHA-256 `6a1ecde63fa68da1...`), 25 December 2026. A program built again from the same sources has another
  SHA-256.
- **Default settings** means no engine option. The engine took 19.8 to 20.0 GiB of RAM for the experts (512K: 19.7). **Both [faster
  files](INSTALL.md#the-faster-files-whenever-you-want) were in use**, and the [library of routings](#the-library-of-routings) that comes
  with the engine. Without the faster files it is slower; that was not measured in this series.
- **No learnt statistics:** every run began like a fresh installation, with no `usage.bin`.
- **RAM:** 23.2 to 23.5 GiB were available before a run with default settings. No RAM was freed for these runs. With more programs open
  less is available, and the engine is slower.
- **A quiet PC:** other programs used 0.10 to 0.28 processor cores on average during a run.
- **Every run is a new process** and goes through the local server, like the chat page. Its start, 15.1 s (14.8 to 21.7), is in no figure.
- **Sampling** at the defaults (temperature 1), with a seed fixed for each run. The nine coding runs are nine different answers.
- **The GPU programs were compiled before.** A new user meets this once, and no figure contains it. After the first start, which compiled
  196, the first long prompt compiled 18 more: its first token came after 16.3 s instead of 7.0 s. Other kinds of work compiled 3 more
  each.
- The speed is the engine's own figure. By the clock of the client the coding runs gave 121.1 tokens/s.

### By kind of work

Default settings, no learnt statistics. Median, and the lowest and highest where they differ. One answer had at most 8,192 tokens in coding
and 4,096 elsewhere.

| Work | Runs | Prompt tokens | First token, first question (s) | First token, later questions (s) | Generation tokens/s | With the waiting | Answers cut at the limit |
|---|---|---|---|---|---|---|---|
| coding, C++ | 3 | 13,017 | 7.01 (6.99 to 7.01) | - | 122.5 (122.5 to 122.8) | 111.5 | 3 of 3 |
| coding, Python | 3 | 12,275 | 6.73 (6.71 to 6.75) | - | 119.5 (115.1 to 120.5) | 109.4 | 3 of 3 |
| coding, JavaScript | 3 | 10,099 | 5.77 (5.74 to 5.95) | - | 120.4 (119.9 to 120.6) | 111.5 | 3 of 3 |
| chat in English, 6 questions | 2 | 77 to 17,131 | 0.81 | 0.53 (0.48 to 0.62) | 129.8 | 127.0 | 4 of 12 |
| chat in French, 6 questions | 2 | 62 to 18,854 | 0.71 (0.70 to 0.71) | 0.80 (0.40 to 1.11) | 120.6 (120.4 to 120.7) | 118.2 | 8 of 12 |
| a manual, 4 questions | 2 | 56,190 to 66,715 | 27.16 (27.16 to 27.17) | 0.65 (0.62 to 3.64) | 114.0 (113.9 to 114.2) | 91.7 | 4 of 8 |
| agent with tools, Python project | 2 | 772 to 55,554 | 2.76 (2.73 to 2.79) | 0.81 (0.11 to 7.45) | 114.6 (112.6 to 116.7) | 100.2 | 5 of 35 |
| agent with tools, C++ project | 2 | 786 to 29,596 | 2.73 (2.72 to 2.74) | 2.15 (0.45 to 6.30) | 119.1 (119.1 to 119.2) | 102.3 | 6 of 15 |

All chats together gave 124.5 tokens/s, all agent sessions 115.9. The prompt tokens of the chats, the manual and the agents are those of
the first run.

- **The first word of the answer itself** comes after the thinking: after 20.9 s (8.6 to 31.1) in the English chat, 27.7 s (16.7 to 34.0)
  in the French one and 34.6 s (19.1 to 50.0) with the manual. Only the answers that reached it are counted.
- **The agent sessions show the speed of such requests, not an agent that does its work.** 11 of the 12 requests ended in an answer that was
  cut at 4,096 tokens while the model was still thinking. Three of the four sessions changed no file; one finished its third request and
  changed four.
- **What stays in memory is not read again.** In the first session with the Python project the 28 prompts had 998,686 tokens in all, and the
  engine read 28,570 of them.
- **Sometimes a cut answer is read again.** When an answer was cut in its thinking, the next question sometimes made the engine read all of
  it once more: 4,142 tokens with the manual, 3.6 s to the first token instead of 0.6. The cause is not known yet.
- **Pauses in the text**, in coding: 31 ms in the median, and 99 % of them were not longer than 56 to 60 ms. The longest was 74 to 92 ms in
  eight runs and 661 ms in one (Python); its cause is not known.

### Over the length of an answer

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/chart-answer-dark.svg"> <img alt="Generation speed over the length of an
  answer, version 1.6.0, default settings. Coding, 9 runs: 75.6 tokens/s for tokens 1 to 256, 122.1 for 257 to 1,024, 126.1 for 1,025 to
  2,048, 121.2 for 2,049 to 4,096 and 122.6 for 4,097 to 8,192. Contexts of 4K to 256K, 10 runs: 72.3, 114.6, 117.3 and 121.3 for the first
  four parts" src="img/chart-answer-light.svg" width="100%">
</picture>

Tokens/s in each part of the answer, median (lowest to highest):

| Answers | 1 to 256 | 257 to 1,024 | 1,025 to 2,048 | 2,049 to 4,096 | 4,097 to 8,192 |
|---|---|---|---|---|---|
| coding, 9 runs | 75.6 (73.8 to 80.9) | 122.1 (119.6 to 125.5) | 126.1 (121.5 to 128.8) | 121.2 (118.2 to 127.4) | 122.6 (113.1 to 126.8) |
| behind 4K to 256K, 10 runs | 72.3 (58.4 to 78.8) | 114.6 (102.8 to 124.1) | 117.3 (114.4 to 125.8) | 121.3 (107.6 to 125.7) | - |

The engine's counter was read four times a second, and a part goes from the first to the last reading inside it. So the first column ends
after 225 to 253 tokens, not at 256, and is a little too low: carried on to 256 it would be about 79 in coding.

Reading a long prompt takes graphics memory from the experts. They come back while the answer begins, so its first few hundred tokens are
slower. That is why a short answer after a long prompt is slower than the headline, and why the earlier versions, measured over 256 tokens,
showed 80 to 87 tokens/s there. The higher figures here come from longer answers, not from a faster engine.

### Settings

The same tasks with the same seeds, so the same tokens. "Against default" compares each run with its twin.

| Work | Settings | Runs | Tokens/s | Against default | First token (s) | Experts read from the SSD per token |
|---|---|---|---|---|---|---|
| coding | **default, no learnt statistics** | 9 | **120.4** | - | 6.73 | 1.83 |
| coding | default, learnt statistics | 6 | 121.7 | +0.6 % | 6.62 | 1.66 |
| coding | default, [speculative head](#the-speculative-head) on | 6 | 133.7 | +10.5 % | 6.96 | 2.26 |
| coding | `--ram-gb 20 --vram-reserve-mb 256` | 6 | 123.8 | +2.3 % | 6.73 | 1.38 |
| coding | the same, speculative head on | 6 | 139.1 | +15.0 % | 6.91 | 1.73 |
| chats | default, no learnt statistics | 4 | 124.5 | - | 0.76 | 1.51 |
| chats | default, learnt statistics | 2 | 125.1 | +0.4 % | 0.71 | 1.41 |

- **`--ram-gb 20` does not show the effect of more RAM.** The experts got 19.8 GiB with it and 19.9 GiB by default. What differs is the
  graphics memory kept free. Also, Windows was asked to take back idle memory before these runs (23.6 to 24.1 GiB available), but not
  before the others.
- 60 % of the guesses of the speculative head were right in coding.

### Short questions

The ten held-out prompts of `bench/prompts`, one run each, default settings, no learnt statistics: 122.9 tokens/s for all tokens together.

| Prompt | Prompt tokens | Tokens generated | of which thinking | First token (s) | First word of the answer (s) | Tokens/s |
|---|---|---|---|---|---|---|
| code, JavaScript | 136 | 4,096 (cut) | 4,096 | 1.76 | not reached | 118.5 |
| code, C | 130 | 4,096 (cut) | 4,096 | 1.79 | not reached | 116.6 |
| mathematics | 114 | 2,043 | 1,645 | 1.61 | 15.2 | 120.9 |
| science | 97 | 1,698 | 1,291 | 1.16 | 11.2 | 129.6 |
| conversation | 95 | 1,297 | 1,001 | 0.91 | 8.3 | 135.3 |
| French | 124 | 709 | 579 | 1.29 | 5.9 | 125.4 |
| summary | 222 | 711 | 607 | 1.90 | 7.2 | 112.6 |
| JSON | 220 | 1,140 | 1,003 | 2.07 | 11.0 | 111.2 |
| poem | 83 | 2,390 | 2,206 | 0.85 | 17.4 | 133.2 |
| advice | 103 | 3,787 | 3,306 | 1.08 | 26.7 | 129.2 |

### The fixed form

Other engines publish figures like pp512 and tg128: reading 512 tokens, generating 128. "@" means behind that many tokens. Here with two
differences: the prompts are pieces of real source text, because the place of the experts follows the text and random tokens would measure
a case that does not exist; and the time includes the sampling. Default settings, no learnt statistics. Five pieces of text, each in a new
process, mean ± standard deviation:

| Test | Tokens/s | Test | Tokens/s |
|---|---|---|---|
| pp512 | 228.1 ± 6.6 | tg128 @ 512 | 66.3 ± 3.7 |
| pp2048 | 679.8 ± 12.6 | tg128 @ 2,048 | 64.3 ± 1.9 |

A second message of about 2,000 tokens in a long chat, then 256 tokens, one run each:

| Already read | Reads the new message at, tokens/s | Then generates 256 tokens at, tokens/s |
|---|---|---|
| 4,094 tokens | 633.7 | 84.5 |
| 16,407 | 634.4 | 86.1 |
| 32,786 | 612.8 | 85.2 |
| 65,660 | 622.1 | 80.4 |
| 130,957 | 619.2 | 91.4 |

### Runs left out

102 runs were made and 98 count. A run is left out only when the engine fails, when other programs use more than one processor core on
average, when GPU programs are compiled in it, or when other programs hold the graphics memory it needs. Then it is made again. Four were
left out, all because GPU programs were compiled:

| Run | It had given | The run that counts |
|---|---|---|
| coding, C++, run 1 | 111.0 tokens/s, first token after 16.28 s | 122.5 tokens/s, 7.01 s |
| coding, Python, run 1 | 120.4, 6.80 s | 120.5, 6.73 s |
| chat in English, run 1 | 130.0, 0.85 s | 129.8, 0.81 s |
| coding, C++, speculative head, run 1 | 134.7, 7.16 s | 136.4, 7.16 s |

### What this series does not show

- **A finished coding answer** and the time to it, and an agent that works to its end on the C++ project.
- **Whether the answers are good.** It measures speed only.
- **Another PC**, a card with 12 GB, less RAM, a PC on which much else is running, a server that has been answering for hours.
- **An installation without the faster files.** With 1.4.0 and the short prompts it gave 106.81 tokens/s instead of 118.24.
- **More than one run** at 512K, of the speculative head by context length, of each short question, and of the fixed form behind 4K to 128K
  tokens.
- **Code of other projects.** The reading of long prompts was developed with source code of this project. The statistics that come with
  the engine never saw these texts.

## Context length

One question about the last file of a part of this program's source, then up to 4,096 tokens of answer (2,048 at 512K). Version 1.6.0,
default settings, no learnt statistics; 512K with `--ctx 524288`. Median (lowest to highest). All of the answers is thinking.

| Context | Runs | Prompt tokens | Reading, tokens/s | First token (s) | Generation, tokens/s | Whole request (s) |
|---|---|---|---|---|---|---|
| 4K | 2 | 4,067 | 1,107 | 4.0 | 118.1 (116.3 to 119.9) | 38.4 |
| 16K | 2 | 16,383 | 2,022 | 8.5 | 117.8 (116.3 to 119.3) | 42.9 |
| 64K | 2 | 65,567 | 2,075 | 32.1 | 114.9 (113.6 to 116.2) | 67.3 |
| 128K | 2 | 131,087 | 2,098 | 63.1 | 113.1 (112.2 to 114.1) | 98.7 |
| 256K | 2 | 255,733 | 2,099 | 122.6 | 107.1 (103.5 to 110.8) | 160.1 |
| 512K | 1 | 512,549 | 2,039 | 252.1 | 89.7 | 274.2 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/chart-depth-dark.svg"> <img alt="Generation speed against the length of the
  context, version 1.6.0, default settings. Over an answer of 4,096 tokens: 118.1 tokens/s behind 4K tokens, 117.8 behind 16K, 114.9 behind
  64K, 113.1 behind 128K, 107.1 behind 256K, and 89.7 behind 512K (one run, 2,048 tokens). Over an answer of 256 tokens, one run each: 84.5
  behind 6,109 tokens, 86.1 behind 18,422, 85.2 behind 34,801, 80.4 behind 67,675, 91.4 behind 132,974" src="img/chart-depth-light.svg"
  width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/chart-first-token-dark.svg"> <img alt="Waiting time for the first token against
  the length of the prompt, version 1.6.0, default settings: 4.0 s at 4K tokens, 8.5 s at 16K, 32.1 s at 64K, 63.1 s at 128K, 122.6 s at
  256K, 252.1 s at 512K (one run)" src="img/chart-first-token-light.svg" width="100%">
</picture>

- **You wait once.** The next question about the same text needs only its own tokens: 0.65 s to the first token with the manual of 56,000
  tokens (median).
- **With the speculative head on**, one run each: 125.3 tokens/s behind 4K, 124.9 behind 16K, 124.1 behind 64K, 122.1 behind 128K and 113.9
  behind 256K. The first token comes 0.2 to 0.4 s later.
- **Why it gets slower:** the attention caches grow with the context and take graphics memory from the experts. It comes back with the next
  conversation.
- One million tokens: [below](#contexts-beyond-262144-tokens).

## Quality: what the FP8 cache changes

By default the engine keeps its attention cache in FP8, which loses a little. This compares it with fp32 caches in the same engine, token by
token, in the form that makers of quantized models use. Version 1.6.0, two texts of 8,192 tokens, 17 GiB for the experts:

| Text | Positions | Perplexity, fp32 | Perplexity, FP8 | KL divergence, mean | KL median / 90 % / 99 % / 99.9 % | KL, largest | Same first choice |
|---|---|---|---|---|---|---|---|
| prose (the manual of this project) | 8,191 | 5.2263 ± 0.1364 | 5.2253 ± 0.1364 | 0.00190 | 0.0007 / 0.0047 / 0.0175 / 0.0455 | 0.128 | 98.36 % |
| prose, from position 2,048 | 6,143 | 5.0437 ± 0.1495 | 5.0396 ± 0.1494 | 0.00183 | 0.0007 / 0.0047 / 0.0161 / 0.0361 | 0.056 | 98.39 % |
| code (its source) | 8,191 | 5.2219 ± 0.1514 | 5.2263 ± 0.1516 | 0.00193 | 0.0005 / 0.0049 / 0.0183 / 0.0506 | 0.258 | 98.29 % |
| code, from position 2,048 | 6,143 | 4.9421 ± 0.1616 | 4.9453 ± 0.1618 | 0.00209 | 0.0006 / 0.0055 / 0.0196 / 0.0488 | 0.073 | 98.23 % |

- **It is no comparison with the vendor's program, and no test of what the model can do.** Both columns use the 4-bit experts as the vendor
  stores them.
- The two texts have nearly the same perplexity by chance: their tokens differ.
- KL is computed from the 512 most likely tokens of each position, with all others as one group, so it can only come out too low. ± is one
  standard error, as if the positions were independent.
- The texts were scored token by token. The pass that reads long prompts is not tested by this.

How the engine compares with the reference calculation, and what is exact: [CORRECTNESS.md](CORRECTNESS.md#the-fidelity-benchmark).

## Reproducing the figures

The series above, from the root of the repository, with a program from the ZIP or built from the sources. Close other programs first.

```powershell
# everything. Stop it when you like; the same command goes on where it stopped
powershell -NoProfile -ExecutionPolicy Bypass -File bench\run_bench.ps1 -Profile real -Engine dist\nc.exe `
    -Checkpoint D:\models\nano -UsageFile C:\nc-bench\usage_warm.bin

# only one part: the coding tasks, or the contexts
powershell -NoProfile -ExecutionPolicy Bypass -File bench\run_bench.ps1 -Profile real -Scenarios coding -Engine dist\nc.exe `
    -Checkpoint D:\models\nano
powershell -NoProfile -ExecutionPolicy Bypass -File bench\run_bench.ps1 -Profile real -Scenarios depth -Engine dist\nc.exe `
    -Checkpoint D:\models\nano

# the charts of this page, from the values in bench\figures.json
python -I bench\plot.py --figures bench\figures.json --out docs\img
```

The whole series took 2 hours and 37 minutes here (98 steps). The tables are written to `bench\results\real\real.md`. The scenarios, the
rules and every option are in [bench/README.md](../bench/README.md#real-use). `-UsageFile` gives the learnt statistics; without it only the
runs that need them are left open.

**The short prompts of the earlier versions** are the scenario `history` of the same suite. The standard suite, its profiles, the commands of
every older series and how to measure by hand: [history](history/PERFORMANCE-1.0-to-1.5.md#reproducing-the-figures).

- Do not time the first runs after installation or after an update: they compile GPU programs ([conditions](#conditions)).
- Compare two settings on the same prompt and the same seed only. The same prompt and seed give the same tokens in every setting.
- A folder of results belongs to one engine and one machine.

## What the figures measure

These timings cover different time windows and must not be mixed.

- **Generation rate** (`generation: ... tokens/s`, and `gen_tps` in the JSON report): generated tokens minus one,
  divided by the time from the end of the prompt to the moment the last token is sampled. The window includes every
  generation step, sampling and the printing of each token; it excludes loading, the warm-up token and the prompt.
  (The first token's logits come from the last prompt step, so N tokens cost N - 1 generation steps.) **This is the
  primary figure everywhere in these documents.** Several answers together count as one: all their tokens by all
  their time.
- **First token**, in the series of 1.6.0, is counted by the client, from sending the request to the first piece of
  text. With this model that is the first word of the thinking, not of the answer.
- **With the waiting** is all tokens divided by the whole time of the request, reading the prompt included.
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

**The short prompts, by version.** Four prompts of 77 to 132 tokens, 256 generated tokens, median of all runs, speculative head off. The
statistics were taught with these same prompts. **These figures compare versions; a new user does not get them.** Real use is
[above](#real-use-version-160).

| Version | Setting | Tokens/s | code / French / story / mathematics |
|---|---|---|---|
| **1.6.0** (8 runs) | 20 GiB | **122.18** | 115.33 / 121.93 / 132.36 / 122.27 |
| 1.5.0 (8 runs) | 20 GiB | 122.40 | 115.88 / 122.16 / 132.55 / 122.71 |
| 1.5.0 (4 runs) | default settings, 20.5 to 20.6 GiB | 121.39 | 114.41 / 119.98 / 130.96 / 122.80 |
| 1.4.0 (8 runs) | 20 GiB | 118.24 | 112.53 / 117.54 / 128.84 / 118.99 |
| 1.4.0 (8 runs) | 20 GiB, without the two faster files | 106.81 | 97.72 / 104.94 / 121.17 / 108.66 |
| 1.4.0 (8 runs) | 20 GiB, AVX2 kernel forced | 109.99 | 101.64 / 107.98 / 124.66 / 111.65 |
| 1.4.0 (12 runs) | 17 GiB | 108.16 | 99.23 / 106.10 / 122.84 / 111.29 |
| 1.4.0 (8 runs) | default settings, 20.3 to 21.0 GiB | 117.41 | 111.36 / 117.01 / 127.24 / 118.08 |
| 1.3.0 (12 runs) | 20 GiB | 105.36 | 97.16 / 104.97 / 114.78 / 105.73 |
| 1.3.0 (8 runs) | 12 GiB | 76.17 | 67.35 / 71.16 / 86.62 / 81.16 |
| 1.2.0 (12 runs) | 20 GiB | 88.93 | 83.25 / 88.85 / 95.87 / 89.38 |
| 1.1.0 (12 runs) | 21 GiB | 80.65 | 75.43 / 80.91 / 84.63 / 80.38 |
| 1.0.1 (12 runs) | 21 GiB | 72.46 | 67.42 / 72.45 / 78.16 / 72.47 |

"20 GiB" and the other fixed sizes mean `--ram-gb N --vram-reserve-mb 256`. 1.6.0 and 1.5.0 are level here, with the same tokens and the
same GPU programs. The gain of 1.5.0 over 1.4.0 belongs in part to the measurement ([why](#the-table-of-embedding-rows)).

Every row with its range, its waits between two tokens and its conditions, the other settings, and the chart by prompt:
[history](history/PERFORMANCE-1.0-to-1.5.md#generation).

## RAM given to the experts

The most important setting. By default the engine takes the available RAM minus 3 GiB
([USAGE.md](USAGE.md#choosing-how-much-ram-the-experts-get)). The series of 1.6.0 compares no two sizes, so these are the latest figures:
prompt `code`, 256 tokens, learnt statistics, speculative head off.

| `--ram-gb` | VRAM reserve | Version | Experts in RAM / VRAM | Tokens/s | SSD misses per token |
|---|---|---|---|---|---|
| 6 | 1024 MB | 1.1.0 | 2,011 / 2,528 | 34.14 | 25.4 |
| 12 | 256 MB | 1.3.0 | 4,022 / 2,907 | 67.35 (2 runs) | 9.5 |
| 17 | 256 MB | 1.4.0 | 5,829 / 2,895 | 99.23 | not kept |
| 20 | 256 MB | 1.5.0 | 6,790 / 2,900 | 115.88 (2 runs) | 2.6 |
| 21.5 (tight) | 256 MB | 1.3.0 | 7,207 / 2,907 | 99.24 (2 runs) | 3.1 |

The rows are of different versions: read each as "what was last measured", not all as one line. The chart compares sizes within one version:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/chart-memory-dark.svg"> <img alt="Generation speed against
  the RAM given to the experts, prompt code, VRAM reserve 1024 MB at every point: version 1.3.0 61.92 tokens/s at 12 GiB,
  84.12 at 17 GiB and 97.25 at default settings (about 21.2 GiB), 2 runs each; version 1.2.0 54.97 at 12 GiB, 73.62 at 17
  GiB (one run each) and 83.02 at default settings (about 20.7 GiB, 2 runs); version 1.1.0 34.14 at 6 GiB, 52.24 at 12
  GiB, 65.44 at 17 GiB (3 runs each) and 73.19 at default settings (about 21.0 GiB, 2 runs)" src="img/chart-memory-light.svg" width="100%">
</picture>

Above 21 GiB a PC with 32 GB may not have enough free RAM for the fast reading of long prompts. That trade-off, the VRAM reserve and every
point that was measured: [history](history/PERFORMANCE-1.0-to-1.5.md#ram-given-to-the-experts).

## How often the SSD is needed

A token uses 280 experts (28 layers x 10). Those that are neither on the card nor in RAM are read from the SSD.

- **In real use** (1.6.0, default settings, no learnt statistics): 1.83 experts read from the SSD per token in coding, 1.51 in the chats.
- **With the short prompts** at 20 GiB (1.5.0, learnt statistics): 1.77 misses per token. 64.7 % of the lookups found their expert on the
  card, 34.6 % in RAM, and 99.37 % needed no read on demand.

By version, setting and prompt: [history](history/PERFORMANCE-1.0-to-1.5.md#how-often-the-ssd-is-needed).

## The library of routings

Since 1.4.0 the engine comes with a file of statistics, `experts-topics.bin` (2 MB), and uses it by default: how often each
expert was used while the model read and answered 143 prompts. It helps to keep the right experts in RAM
([how](HOW-IT-WORKS.md#what-moves-between-the-tiers)). What this means for the figures:

- **The speeds published for 1.4.0 to 1.6.0 include it.** Those of 1.3.1 and earlier were measured without it.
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

A prompt of 150 tokens or more is read by a pass that works layer by layer, a shorter one token by token. Speed and waiting time of 1.6.0
are under [Context length](#context-length).

- **Up to about 8,000 tokens the SSD decides**, above that the graphics card (found with 1.3.0). With 1.6.0, 512 tokens are read at 228
  tokens/s and 16,000 or more at about 2,000 to 2,100.
- **Right after a long prompt the first tokens are slower.** The pass borrows graphics memory from the experts, and they come back while the
  answer begins: [over the length of an answer](#over-the-length-of-an-answer). With 20 GiB, over 256 tokens: 86.77 tokens/s after 4K
  (1.5.0), 83.16 after 16K and 79.51 after 64K (1.4.0).
- **The kernel compile.** The engine compiles its GPU programs once after an installation, after an update that changes them, or after a new
  NVIDIA driver, and keeps them in `kernel-cache\` next to `nc.exe`. The first start takes longer, and so does the first long prompt: 16.3 s
  instead of 7.0 s for 13,017 tokens (1.6.0, one run). Later starts do not pay it.
- **Memory:** the pass needs about 3.4 GiB of RAM beside the experts. With less it uses [smaller
  readers](HOW-IT-WORKS.md#the-graded-ingestion-reader).

By version, from 503 to 1,045,097 tokens, with the chart: [history](history/PERFORMANCE-1.0-to-1.5.md#prompt-ingestion).

## Contexts beyond 262,144 tokens

`--ctx` accepts up to 1,048,576 tokens, the number of positions of the model's configuration.

- **512K, version 1.6.0**, default settings with `--ctx 524288`, one run: the first token of the answer came after 252 s for 512,549 tokens,
  then 89.7 tokens/s over 2,048 tokens.
- **A million, version 1.4.0**, one run: 1,045,097 tokens read in one go in **521.4 s** (8.7 minutes, 2,004 tokens/s) with `--ctx 1048576
  --ram-gb 17 --vram-reserve-mb 256`, speculative head off, then 28.5 tokens/s over the 44 tokens of the answer. Five invented numbers hidden
  in the text came back right. **It leaves little memory free**: 5.3 GB of RAM at the lowest, with 23.4 GiB available before the start. It
  was not measured again with 1.5.0 or 1.6.0.
- **Recall** was tried once for each window (262,144, 524,288, 786,432 and 1,048,576 tokens) with five planted facts: 5 of 5 each time. That
  is one easy question on one kind of text. It shows that the whole context is read, not how well the model reasons over it.

The earlier versions, the parts of the million, and where the time goes: [history](history/PERFORMANCE-1.0-to-1.5.md#contexts-beyond-262144-tokens).

## Determinism and sessions

**The same prompt, options and seed give the same tokens.** In the series of 1.6.0, 14 texts with their seeds ran more than once: again with
the same settings, with learnt statistics, with the speculative head, or with a fixed size of the RAM. All 14 gave the same tokens each time.
What this covers and what not: [CORRECTNESS.md](CORRECTNESS.md#what-exact-means-here).

The comparisons between the earlier versions, and sessions that were saved and loaded: [history](history/PERFORMANCE-1.0-to-1.5.md#determinism-and-sessions).

## The speculative head

`--mtp-spec on` ([how to use it](USAGE.md#the-speculative-head), [how it works](HOW-IT-WORKS.md#the-speculative-head)) is experimental and
off by default. It never changes a token.

- **In real coding work** (1.6.0, six pairs of runs with the same tokens): +10.5 % with default settings (133.7 tokens/s), +15.0 % with
  `--ram-gb 20 --vram-reserve-mb 256` (139.1), both against the default without it.
- **Behind long contexts**, one run each: 125.3 tokens/s behind 4K, 113.9 behind 256K.
- **With the short prompts** (1.5.0, 20 GiB): 128.21 against 122.40, +5 %. Code +7 %, French +1 %, the story +7 %, mathematics +8 %. The
  longest waits grow a little: the 99th percentile between two tokens was 48 ms against 43.
- **With 17 GiB it gains nothing** (1.4.0): 108.46 against 108.16, and French was 2 % slower. It is worth turning on from about 20 GiB.
- After a long chat turn about 18 MB of graphics memory stay in use with it (seen on a build before 1.4.0 was released; the answers are the
  same).

More settings, and the measurements made while it was built: [history](history/PERFORMANCE-1.0-to-1.5.md#the-speculative-head).

## What makes the numbers vary

- **The length of the answer.** The first 256 tokens are much slower than the rest ([above](#over-the-length-of-an-answer)).
- **The length of the context** ([above](#context-length)).
- **Free RAM.** The default takes the available RAM minus 3 GiB. With a browser and other programs open that is less, and the engine is
  slower ([above](#ram-given-to-the-experts)).
- **Other programs** that use the processor, the SSD or the card. A game or a video editor also takes graphics memory, and then fewer experts
  fit on the card.
- **The text itself.** Some topics use fewer different experts: the two chats gave 129.8 and 120.6 tokens/s, the ten short questions 111.2 to
  135.3 (1.6.0).
- **Learnt statistics** (`usage.bin`) helped little in real use: +0.6 % in coding, +0.4 % in the chats (1.6.0). With 1.0.1, before the
  library of routings, they helped more ([history](history/PERFORMANCE-1.0-to-1.5.md#fresh-installation-learnt-statistics-and-new-topics)).
- **The faster files** ([above](#generation): 118.24 against 106.81 tokens/s with 1.4.0).
- **The first start and the first requests after installation** compile GPU programs ([above](#prompt-ingestion)).

## Open points

- Everything under [what this series does not show](#what-this-series-does-not-show).
- Why an answer that was cut in its thinking is sometimes read again, and what made the one pause of 661 ms.
- Not measured again since the version named: 17 GiB, the small start without the faster files, the AVX2 kernel and the million tokens
  (1.4.0); 12 and 21.5 GiB (1.3.0); 6 GiB (1.1.0).
- Only one PC was measured. No processor without AVX-512 was tried.
- `--threads` above the number of usable logical processors is accepted without a warning and is much slower.
- The open points of the earlier series: [history](history/PERFORMANCE-1.0-to-1.5.md#open-points).

## Being studied

Not in this release, without a measured gain, and no promise: the VRAM refill after a long prompt spread over several tokens.
