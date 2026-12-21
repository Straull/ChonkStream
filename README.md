# ChonkStream

**Run Mistral 5 Nano 95B on a consumer gaming PC.**

**72 tokens/s · 16 GB VRAM · 32 GB RAM · no speculative decoding**

72.1 tokens/s is the median of 12 runs (four prompts x 3, 256 tokens each) with `--ram-gb 21 --vram-reserve-mb 256`
on a 32 GB machine with nothing else running; **71.6 tokens/s with no option at all**. [Conditions](#benchmarks).

**Only two thirds of the experts fit in memory, yet 98.6 % of expert lookups need no on-demand SSD read.**

> ### Branch `opt/chonkstream-v1` — Phases 1–3 Performance Summary (vs `main` 1.0.1)
>
> Measured on the same machine (RTX 5070 Ti 16 GB, Ryzen 7 9800X3D, 32 GB DDR5, Samsung 990 PRO NVMe) with `--ram-gb 21 --vram-reserve-mb 256`, 256 generated tokens, `usage_warm.bin`, and `data\experts.ncx` (3 repeats × 4 prompts). **100 % bit-identical** to `main`: all 4 determinism hashes unchanged (`9e07a74059013670`, `4d255390b10585ee`, `7539f18f5f09271c`, `b977da110b2a9deb`).
>
> | Metric | `main` (1.0.1) | `opt/chonkstream-v1` *(default, `--mtp off`)* | `opt/chonkstream-v1` *(`--mtp on`)* | Δ *(default / `--mtp on`)* |
> |---|---:|---:|---:|---:|
> | **`code`** | 69.02 tok/s | 76.44 tok/s | **78.05 tok/s** | +10.75 % / **+13.08 %** |
> | **`fr`** | 73.48 tok/s | **77.73 tok/s** | 76.76 tok/s *(2/3)* | **+5.78 %** / +4.46 % |
> | **`math`** | 74.03 tok/s | 79.57 tok/s | **85.80 tok/s** | +7.48 % / **+15.90 %** |
> | **`story`** | 78.30 tok/s | 84.18 tok/s | **84.75 tok/s** | +7.51 % / **+8.24 %** |
> | **Median (4 prompts)** | **73.85 tok/s** | **78.65 tok/s** *(P2 gate: 80.04)* | **81.40 tok/s** | **+6.50 %** / **+10.22 %** *(P2→P3: +3.43 %, chained P1×P2×P3: ≈ +12.7 %)* |
> | Inter-token `p50 / p99` | 13.00 / 20.75 ms | 12.16 / 21.23 ms | **10.91** / 23.36 ms | −0.84 / **−2.09 ms** `p50` |
> | Kernel launches / token | ~456 | 85 *(−81 %)* | **52.3** | **−88.5 %** |
> | GPU queue (`gpu_q`) | ~2.4 ms | 0.53 ms | **0.37–0.45 ms** | −1.9 to −2.0 ms |
> | Output head (`logits`) | ~2.1 ms | 1.66 ms | **1.04–1.21 ms** | −0.45 to −1.06 ms |
>
> **What landed (all reversible via CLI flags):**
> - **Phase 1 (Quick wins):** host/routing overhead cleanup, selective VRAM→RAM demotion (`--demote smart`), early AVX-512 CPU expert launch (`--cpu-early on|off`), and faster long-context prefill/refill (reusable thread pool, event-driven `ingest_end`, pipelined `shrink_vram`).
> - **Phase 2 (Structural `B=1`):** segmented CUDA Graphs (`--cuda-graph on|off`), 2-pass exact Split-p12 output head (`--head-split on|off`), and opt-in 3D V-Cache L3 pre-warming (`--l3-warm on|off`, default `off` at `B=1`).
> - **Phase 3 (Lossless MTP speculative decoding):** `--mtp on|off` (default `off`), `--draft-k 1..3` (default `1`), `--mtp-head short64k|int4|split|full` (default `short64k`), `--mtp-conf-thr` (default `0.65`), grouped `B=2..4` CPU/GPU experts, O(1) GDP rollback ring, batched CUDA Graphs, register-cached batched Split-p12 head, and ordinal-28 RAM pinning.
> - **Checks:** `build.ps1 check` **11/11 PASS** (`t_engine` 197/197), `t_engine --batch-only` 25/25, `t_engine --graph-only` 4/4, `t_gexpert`, `t_linear --split-only`, `t_mtp` 43/43, `t_tier`, `fidelity -Set quick` **PASS**, and 100 % bit-identical `--temp 0` token hashes across all 4 prompts + `--ingest auto`.
> - **Details:** full breakdown, sweeps, and empirical measurements in [OPTIMIZATION_PLAN.md](OPTIMIZATION_PLAN.md) (Annexes A–D).

ChonkStream is a standalone C++20 and CUDA inference engine for Mistral 5 Nano (a 95B-parameter mixture of experts,
63 GB checkpoint), written from scratch for memory-constrained consumer hardware.

- Native MXFP4 experts and losslessly packed BF16 weights.
- Dynamic expert placement across GPU, RAM and NVMe, learned from your own conversations.
- Custom CUDA kernels (compiled at run time with NVRTC) and an AVX-512 kernel for the experts in RAM.
- No PyTorch, cuBLAS or llama.cpp dependency.
- A chat page with live engine statistics, served by the engine itself, and OpenAI-style chat completions.

[Quick start](#quick-start) · [Benchmarks](#benchmarks) · [Architecture](#architecture) · [Correctness](#correctness)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/demo-dark.gif">
  <img alt="The chat page answering 'Give me three quick tips for sleeping better.' in real time: the thinking (about 1.5 s) folded, the answer streaming, and the live statistics strip of the light recording: 69.1 tokens/s, 182 tokens, first token after 0.5 s, 98.7 % of the experts served from memory (dark recording: 76.7 tokens/s, 181 tokens, 99.5 %)" src="docs/img/demo-light.gif" width="100%">
</picture>

A real recording on the test machine below, in real time: default settings (the engine took a 20.68 GiB arena), the
benchmark's usage statistics, thinking set to Light. Answers are sampled, so the two recordings differ.

ChonkStream is an independent project, not affiliated with or endorsed by Mistral AI. It contains no weights: you
download them yourself, under the model's own licence.

## Benchmarks

<!-- BENCH:START -->

**Measured on:** RTX 5070 Ti 16 GB (also driving the display; driver 621.47), Ryzen 7 9800X3D (8 cores, AVX-512),
32 GB DDR5-6000, Sandisk PC SN5100S 1 TB NVMe SSD, Windows 11; `nc.exe` 1.0.1; `bench\run_bench.ps1 -Profile
standard`, 20 December 2026: 61 runs at 21 GiB (1 flagged and left out), 12 at default settings (none flagged).

**Conditions:** nothing else running, 24.1 to 24.9 GiB of RAM free at the start (the suite drops any run where other
programs used more than one CPU core). One process per run, model load excluded; expert file in use; 256 generated
tokens; fixed prompts and seeds; median (min to max). Usage statistics: those the suite's own 8 short teaching runs
produce. "Fresh installation" = expert file already built, no usage statistics yet (without the expert file the engine
is slower, as experts are then read from the checkpoint files; not measured). **Maximum** = `--ram-gb 21
--vram-reserve-mb 256`; **default** = no option (the engine chose a 20.9 to 21.6 GiB arena, 1024 MB VRAM reserve).

| What | Maximum (21 GiB, 256 MB) | Default settings | Conditions |
|---|---|---|---|
| Generation, four prompts x 3 runs | **72.11 tokens/s** (65.70 to 78.13) | **71.57** (64.43 to 77.98) | code / French / story / maths: 65.71 / 72.81 / 78.07 / 71.66 at the maximum, 65.11 / 72.20 / 77.97 / 71.04 at default |
| Time between generated tokens | median 13.36 ms, 99th percentile 21.81 ms | 13.38 / 21.81 ms | same 12 runs |
| Time to first token, short prompt | 1.30 s (0.90 to 1.92) | 1.32 s (0.91 to 2.13) | 77 to 132 prompt tokens |
| Long prompt, time to first token | 6.70 s for 4,113 tokens, 13.66 s for 16,394, 51.86 s for 66,066 | 6.68 s (13.52 s on a first run), 13.72 s, 52.00 s | layer-major pass inside the engine (618, 1,205 and 1,275 tokens/s at the maximum); single runs, two at default 4K |
| Ten prompts the statistics never saw | 70.30 (64.41 to 77.11); fresh installation 63.21 (53.04 to 66.04) | not measured | 1 run per prompt and start |
| Expert lookups without a demand read | 98.59 % (3.92 SSD misses per token) | 98.58 % (3.97) | the generation runs above |
| Other arenas, prompt `code` | 67.88 at 22.5 GiB, against 65.71 at 21 | 65.11 | 3 runs per point. Smaller arenas, 1024 MB reserve, version 1.0: 57.77 at 17 GiB, 47.68 at 12, 32.15 at 6 |

Determinism: identical tokens in all 21 groups of repeated runs of the two configurations (other RAM sizes, starting
statistics, processes), with the same hashes as the first measurement run at 17 GiB.

<!-- BENCH:END -->

**The trade-off above 21 GiB.** On a 32 GB machine a larger arena still makes generation a little faster (73.24
tokens/s at 22 GiB, same four prompts), but long prompts can no longer count on the fast ingestion pass: at 22 GiB a
4,113-token prompt still went through it with 1.94 GB of RAM left at the lowest; with a little less free RAM or a
longer prompt the pass is refused and the prompt is fed token by token, about ten times slower.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/chart-memory-dark.svg">
  <img alt="Generation speed against the RAM given to the experts, prompt code, median of 3 runs: with the default 1024 MB VRAM reserve (version 1.0) 32.15 tokens/s at 6 GiB, 47.68 at 12 GiB, 57.77 at 17 GiB; at default settings (1.0.1, arena chosen by the engine, median 21.48 GiB) 65.11; with a 256 MB VRAM reserve (1.0.1) 65.71 at 21 GiB, 67.22 at 22 GiB, 67.88 at 22.5 GiB" src="docs/img/chart-memory-light.svg" width="100%">
</picture>

**Context window:** 262,144 tokens, the largest the engine is configured and validated for; the largest context
reached in generation is 258,987 tokens: at the maximum configuration a 258,924-token prompt (two processes through a
session) was ingested in 233.37 s, then 64 tokens at 43.90 tokens/s. 130,407 tokens at 17 GiB (1.0): 104.32 s, then
43.43 tokens/s.

A generation rate is generated tokens minus one, divided by the time from the end of the prompt to the last sampled
token. Every table and how to reproduce it: [docs/PERFORMANCE.md](docs/PERFORMANCE.md). To measure your own machine
([bench/README.md](bench/README.md)):

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File bench\run_bench.ps1 -Checkpoint D:\models\nano -DryRun   # the plan and its duration; runs nothing
```

## Requirements

| | Needed |
|---|---|
| OS | Windows 11, 64-bit (Windows 10 never tried). No Linux or macOS |
| GPU | NVIDIA, 16 GB of VRAM, a driver for CUDA 12.9 or later (tested: 621.47); no CUDA toolkit needed |
| CPU | **AVX-512 is mandatory today** (F, BW, VL, VBMI, VNNI); there is no fallback. The default build targets AMD Zen 5; other AVX-512 processors need one setting and are untested |
| RAM | 32 GB |
| Disk | NVMe SSD. Everything on one drive: about **175 GB free** to start. The expert-file builder needs about 110 GB free when it starts, after the 63.3 GB download; afterwards 113 GB stay used |
| Software | Windows PowerShell 5.1; Python 3 with the `py` launcher (toolchain set-up; `nc.exe` does not use it) |

Tested on one machine. `doctor.ps1` checks a PC and changes nothing. Other hardware:
[docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md#other-hardware).

## Quick start

Download or clone this repository into a folder with a short path, for example `C:\nc`, and open Windows PowerShell
there. Paths are examples. Step by step, with what you should see: [docs/INSTALL.md](docs/INSTALL.md).

```powershell
powershell -ExecutionPolicy Bypass -File .\doctor.ps1
```

**Weights (63.3 GB).** From `mistralai/NemoChonk-Nano-95B-A7B-Preview` on Hugging Face, put exactly these files in one
folder, with no other weight file: `consolidated-0000{1..4}-of-00004.safetensors`,
`consolidated.safetensors.index.json`, `params.json`, `tekken.json`.

**Toolchain (300 MB download) and start.**

```powershell
powershell -ExecutionPolicy Bypass -File tools\setup_toolchain.ps1 -Dir C:\nc-tc
.\start.bat -ToolchainDir C:\nc-tc -ModelDir D:\models\nano
```

The first time, `start.bat` builds `nc.exe` (25 s on the development machine), loads the model (ready about 15 s
later), serves the chat page on 127.0.0.1:8080 and opens it. The folders are remembered: later, just `.\start.bat` or
a double-click. Stop it with Ctrl+C or Q. On a CPU other than AMD Zen 5, set `$env:NC_MARCH = 'native'` and add
`-Rebuild`: a Zen 5 build stops at start-up with one line naming the missing instruction sets.

**Expert file (recommended).** Built once from the weights (49.6 GB, about 5 minutes), it made generation 6 % faster
at 17 GiB of RAM for experts and 16 % at 6 GiB in development measurements, with identical output:
[docs/INSTALL.md, step 5](docs/INSTALL.md#step-5-build-the-expert-file-recommended).

**First-use costs.** The first conversations are slower while the engine learns which experts you use (63.21 against
70.30 tokens/s on ten new prompts at the maximum configuration above; keep `usage.bin`). The first long prompt after a
build can take about 8 s more, once (the driver translates the ingestion kernels and keeps them in its cache), and the
first long prompt of a series has sometimes taken twice the usual time for a reason not yet found
([open points](docs/PERFORMANCE.md)).

## Using it

| Way | Command |
|---|---|
| Chat page in the browser | `.\start.bat` |
| Chat in the terminal | `.\start.bat -Console`, or `dist\nc.exe run` |
| One answer | `dist\nc.exe run --prompt "..."` |
| OpenAI-style server | `dist\nc.exe serve --quit-on-stdin` (`POST /v1/chat/completions` on port 8080) |

Outside `start.bat`, give the model folder with `--ckpt DIR`. `--ram-gb X` is the biggest speed lever (default: the
available RAM minus 3 GiB); the maximum configuration and when not to use it:
[docs/USAGE.md](docs/USAGE.md#using-all-the-memory). The chat page shows the engine's live statistics, also available
to programs from `GET /health`. Options, sessions, the API: [docs/USAGE.md](docs/USAGE.md).

## Architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/architecture-dark.svg">
  <img alt="How the 63 GB model is spread over VRAM, pinned RAM and the SSD, and the path of one token through a mixture-of-experts block" src="docs/img/architecture-light.svg" width="100%">
</picture>

Per token the model reads all of its dense weights (6.1 GB in VRAM once packed) but only 280 of its 14,336 routed
experts (28 layers x 10 of 512, 3.34 MB each). The dense weights stay in VRAM; the experts are spread over a VRAM
**slab** (on the tested card 2,784 with a 256 MB VRAM reserve, 2,560 at default settings; run on the GPU), a pinned
RAM **arena** (6,746 more at 21 GiB, run by the AVX-512 kernel) and the NVMe SSD, read on a **miss** in about 1 ms.

At the maximum configuration the two memory tiers hold 9,530 experts, about two thirds, yet in the 12 generation
runs only 1.40 % of the expert lookups waited for a read from the SSD (67.40 % from VRAM, 31.12 % from RAM, 0.07 % by
a read the lookahead had already started): 3.92 misses per generated token among 280. At default settings: 65.82 %
of the experts held (median), 98.58 % of the lookups without a demand read, 3.97 misses per token.

While the CPU evaluates its experts, the GPU runs the layer's mixer and shared expert. Every routed expert is computed
in one canonical arithmetic, bit for bit the same on GPU and CPU, so **the output does not depend on where an expert
was**. Prompts of 150 tokens or more go through a layer-major pass inside the engine. The engine thread runs on the
last usable core, away from logical CPU 0. Details: [docs/HOW-IT-WORKS.md](docs/HOW-IT-WORKS.md).

## Correctness

**Native expert weights, lossless BF16 packing, FP8 KV cache.** The MXFP4 experts are used as stored and the BF16
weights are packed reversibly (verified after upload); layers with an FP8 block scale are rounded to it at load, as
the vendor's reference does. Not bit-exact with respect to fp32 everywhere:

- the default FP8 attention cache agrees with fp32 caches on 98.47 % of top-1 predictions (11 texts, 5,300
  positions; perplexity 4.576 against 4.574);
- a prompt of 150 tokens or more is ingested by a pass that rounds differently from token-by-token feeding, so with
  the default FP8 cache the generated text can differ from the token path's, both being equally close to fp32;
- activations are computed in fp32 where the vendor's implementation rounds to BF16, and accumulation orders differ;
- **no numerical comparison with the vendor's implementation was made.**

`nc check` compares every intermediate array with the project's own NumPy reference (final logits within 2.2e-6 of
the largest logit); final logits agree on top-1 at all 85 positions compared with fp32 caches and 53 with FP8, a
limited set. Details: [docs/CORRECTNESS.md](docs/CORRECTNESS.md).

## Limitations

- One model (its consolidated safetensors release), text only, one request at a time; no tool calls, no images, no
  multi-token-prediction (speculative) drafting.
- Windows and NVIDIA only, and **AVX-512 is mandatory today**. Measured on one machine; a research code base.
- 32 GB of RAM is the binding constraint: time per token is uneven, a new topic starts slower, and the first tokens
  after a long prompt are slower (the pass borrows the expert slab's VRAM).
- The model's configuration allows 1,048,576 positions; the engine is configured and validated for 262,144, and the
  largest context reached in generation is 258,987 tokens.

**What would widen support** (ideas, not promises): an AVX2 fallback kernel; a prebuilt Windows release (subject to
its dependencies' redistribution terms); Linux support; an automated weights download; tool calls for coding agents.

## Documentation

| Document | Contents |
|---|---|
| [docs/INSTALL.md](docs/INSTALL.md) | step-by-step installation, daily use, updating, uninstalling |
| [docs/USAGE.md](docs/USAGE.md) | commands, options, memory, long contexts, sessions, server and API, run report |
| [docs/PERFORMANCE.md](docs/PERFORMANCE.md) | every measurement with its conditions, what makes numbers vary, reproducing them |
| [docs/HOW-IT-WORKS.md](docs/HOW-IT-WORKS.md) | tiers, misses, expert file, packing, token path, KV cache, ingestion, code layout |
| [docs/CORRECTNESS.md](docs/CORRECTNESS.md) | what is exact and what is not, `nc check`, fidelity, tests, open points |
| [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) | FAQ, error messages, other hardware |
| [bench/README.md](bench/README.md) | the benchmark suite |
| [CHANGELOG.md](CHANGELOG.md) | changes between versions |

## Credits and licence

Written by **Straull**, with the assistance of **Claude Fable 5.2** (Anthropic).

Mistral 5 Nano, its weights, tokenizer and configuration are Mistral AI's, under the model's own licence. This
repository contains no weights, no tokenizer file and no file derived from the weights; `assets\params.nano.json` is a
stand-in rebuilt from the model's published values. Third-party material (llvm-mingw, numpy, NVIDIA NVRTC, Unicode
data) is listed in [NOTICE](NOTICE); NVIDIA's terms apply to the two NVRTC DLLs copied into `dist\`.

ChonkStream's own code is released under the [MIT licence](LICENSE). Copyright (c) 2026 Straull.
