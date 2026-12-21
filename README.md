# ChonkStream

**Run Mistral 5 Nano 95B on a consumer gaming PC.**

**72 tokens/s · 16 GB VRAM · 32 GB RAM · no speculative decoding**

72.5 tokens/s is the median of 12 runs (four prompts x 3, 256 tokens each) with `--ram-gb 21 --vram-reserve-mb 256`
on a 32 GB machine, one run at a time; **71.4 tokens/s with no option at all**. [Conditions](#benchmarks).

**Only two thirds of the experts fit in memory, yet 98.7 % of expert lookups need no on-demand SSD read.**

ChonkStream is a standalone C++20 and CUDA inference engine for Mistral 5 Nano (a 95B-parameter mixture of experts,
63 GB checkpoint), written from scratch for memory-constrained consumer hardware.

- Native MXFP4 experts and losslessly packed BF16 weights.
- Dynamic expert placement across GPU, RAM and NVMe, learned from your own conversations.
- Custom CUDA kernels (compiled at run time with NVRTC) and an AVX-512 CPU kernel with an x86-64-v3 AVX2 fallback for the experts in RAM.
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
standard`, 20 December 2026: 55 runs at 21 GiB (1 flagged and left out), 12 at default settings (none flagged).

**Conditions:** one run at a time (other development work used the machine between runs and waited for each run to
end), 23.3 to 24.5 GiB of RAM free at the start (the suite drops any run where other programs used more than one CPU
core). One process per run, model load excluded; expert file in use; 256 generated
tokens; fixed prompts and seeds; median (min to max). Usage statistics: those the suite's own 8 short teaching runs
produce. "Fresh installation" = expert file already built, no usage statistics yet (without the expert file the engine
is slower, as experts are then read from the checkpoint files; not measured). **Maximum** = `--ram-gb 21
--vram-reserve-mb 256`; **default** = no option (the engine chose a 21.1 to 21.5 GiB arena, 1024 MB VRAM reserve).

| What | Maximum (21 GiB, 256 MB) | Default settings | Conditions |
|---|---|---|---|
| Generation, four prompts x 3 runs | **72.46 tokens/s** (66.26 to 78.27) | **71.39** (65.87 to 77.40) | code / French / story / maths: 67.42 / 72.45 / 78.16 / 72.47 at the maximum, 66.26 / 71.11 / 77.09 / 71.68 at default |
| Time between generated tokens | median 13.16 ms, 99th percentile 23.41 ms | 13.38 / 23.61 ms | same 12 runs |
| Time to first token, short prompt | 1.33 s (0.92 to 1.93) | 1.34 s (0.92 to 2.10) | 77 to 132 prompt tokens |
| Long prompt, time to first token | 6.92 s for 4,113 tokens (6.91 and 6.94), 13.74 s for 16,394, 51.97 s for 66,066 | 6.68 s (13.52 s on a first run), 13.72 s, 52.00 s | layer-major pass inside the engine (594, 1,194 and 1,273 tokens/s at the maximum); two runs at 4K, otherwise single runs; a first start from a new folder adds 6 to 7 s ([why](docs/PERFORMANCE.md#prompt-ingestion)) |
| Ten prompts the statistics never saw | 69.87 (64.93 to 76.55); fresh installation 62.16 (51.24 to 64.22) | not measured | 1 run per prompt and start |
| Expert lookups without a demand read | 98.69 % (3.66 SSD misses per token) | 98.66 % (3.78) | the generation runs above |
| Other arenas, prompt `code` | 69.81 at 22.5 GiB, against 67.42 at 21 | 66.26 | 3 runs per point. Smaller arenas, 1024 MB reserve: 58.18 at 17 GiB, 46.16 at 12, 30.92 at 6 |

Determinism: identical tokens in all 20 groups of repeated runs of the two configurations (other RAM sizes, starting
statistics, processes).

<!-- BENCH:END -->

**The trade-off above 21 GiB.** On a 32 GB machine a larger arena still makes generation a little faster (73.58
tokens/s at 22 GiB, same four prompts), but long prompts can no longer count on the fast ingestion pass: at 22 GiB a
4,113-token prompt still went through it with 1.94 GB of RAM left at the lowest; with a little less free RAM or a
longer prompt the pass is refused and the prompt is fed token by token, about ten times slower.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/chart-memory-dark.svg">
  <img alt="Generation speed against the RAM given to the experts, prompt code, median of 3 runs: with the default 1024 MB VRAM reserve 30.92 tokens/s at 6 GiB, 46.16 at 12 GiB, 58.18 at 17 GiB; at default settings (arena chosen by the engine, median 21.31 GiB) 66.26; with a 256 MB VRAM reserve 67.42 at 21 GiB, 68.99 at 22 GiB, 69.81 at 22.5 GiB" src="docs/img/chart-memory-light.svg" width="100%">
</picture>

**Context window:** 262,144 tokens, the largest the engine is configured and validated for; the largest context
reached in generation is 258,987 tokens: at the maximum configuration a 258,924-token prompt (two processes through a
session) was ingested in 233.31 s, then 64 tokens at 41.76 tokens/s. 130,407 tokens at 17 GiB: 104.32 s, then
39.23 tokens/s.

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
| CPU | **x86-64-v3** (AVX2, FMA, BMI2); **AVX-512** (F, BW, VL, VBMI, VNNI) recommended. The default build selects the AVX-512 kernel or its AVX2 fallback at start-up, with bit-identical results. No processor without AVX-512 has been tried: the fallback was measured forced (`NC_CPU_KERNEL=avx2`) on the development machine, where the kernel alone is about 1.9 times slower on one thread and generation is less than 1 % slower ([details](docs/TROUBLESHOOTING.md#other-hardware)). Set `$env:NC_MARCH = 'znver5'` (or `'native'`) for a build targeted at one processor |
| RAM | 32 GB |
| Disk | NVMe SSD. Everything on one drive: about **175 GB free** to start. The expert-file builder needs about 110 GB free when it starts, after the 63.3 GB download; afterwards 113 GB stay used |
| Software | Windows PowerShell 5.1 (built into Windows). No Python, Visual Studio or CUDA toolkit needed to install or run ChonkStream (Python 3 is only needed for the test suite, NumPy reference and chart scripts) |

Tested on one machine. `doctor.ps1` checks a PC and changes nothing. Other hardware:
[docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md#other-hardware).

## Quick start

Download a prebuilt Windows release ZIP from the Releases page when one is published (no compiler needed), or clone this repository into a
folder with a short path, for example `C:\nc`, and open Windows PowerShell there. Paths are examples. Full guide and
manual steps: [docs/INSTALL.md](docs/INSTALL.md).

Preview the full installation plan first (downloads nothing, changes nothing):

```powershell
powershell -ExecutionPolicy Bypass -File .\install.ps1 -ModelDir D:\models\nano -DryRun
```

Then run the single-command installer:

```powershell
powershell -ExecutionPolicy Bypass -File .\install.ps1 -ModelDir D:\models\nano
```

`install.ps1` checks your PC, lists every external source with its exact size and pinned SHA-256 digest, asks for your
confirmation (including the Mistral 5 Nano model licence), and then:

1. downloads the 7 model files (63.3 GB) from `mistralai/NemoChonk-Nano-95B-A7B-Preview` with HTTP resume and SHA-256
   verification;
2. fetches NVIDIA's two NVRTC DLLs directly from NVIDIA's PyPI wheel in PowerShell (no Python needed);
3. builds `nc.exe` if you downloaded the source repository (skipped when using a prebuilt release ZIP);
4. builds the optional 49.6 GB expert file (`data\experts.ncx`, resumable; pass `-SkipExpertFile` to skip);
5. saves your folders in `start.settings.json`, starts the engine, and opens the chat page at `http://127.0.0.1:8080/`.

If interrupted at any point, run the exact same command again: it resumes where it stopped. Later, start with
`.\start.bat` (or double-click it) and stop with Ctrl+C or Q. To run every step by hand instead, see the
[manual installation appendix](docs/INSTALL.md#appendix-manual-step-by-step-installation).

Building `nc.exe` takes about 30 s on the development machine. The default build targets `x86-64-v3` and picks
AVX-512 or AVX2 at start-up; to build the all-AVX-512 Zen 5 reference binary (or tune for your own CPU), set
`$env:NC_MARCH = 'znver5'` (or `'native'`) and add `-Rebuild` to `.\start.bat`.

**First-use costs.** The first conversations are slower while the engine learns which experts you use (62.16 against
69.87 tokens/s on ten new prompts at the maximum configuration above; keep `usage.bin`). The first time `nc.exe` is
started from a folder it compiles its GPU kernels again: about 1 s more at start-up and 6 to 7 s more on the first
long prompt (4K: about 13.5 s instead of 6.9 s to the first token); later prompts and later starts from the same
folder are not affected. `start.bat` and `start.ps1` start it from the installation folder, so this happens once
after installation; if you start `nc.exe` yourself, always start it from the same folder
([details](docs/PERFORMANCE.md#prompt-ingestion)).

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
**slab** (on the tested card 2,784 with a 256 MB VRAM reserve, 2,528 at default settings; run on the GPU), a pinned
RAM **arena** (6,746 more at 21 GiB, run by the AVX-512 kernel) and the NVMe SSD, read on a **miss** in about 1 ms.

At the maximum configuration the two memory tiers hold 9,530 experts, about two thirds, yet in the 12 generation
runs only 1.31 % of the expert lookups waited for a read from the SSD (67.96 % from VRAM, 30.69 % from RAM, 0.04 % by
a read the lookahead had already started): 3.66 misses per generated token among 280. At default settings: 65.48 %
of the experts held (median), 98.66 % of the lookups without a demand read, 3.78 misses per token.

While the CPU evaluates its experts, the GPU runs the layer's mixer and shared expert. Every routed expert is computed
in one canonical arithmetic, bit for bit the same on GPU and CPU, so **the output does not depend on where an expert
was**. Prompts of 150 tokens or more go through a layer-major pass inside the engine. The engine thread runs on the
last usable core, away from logical CPU 0. Details: [docs/HOW-IT-WORKS.md](docs/HOW-IT-WORKS.md).

## Correctness

**Native expert weights, lossless BF16 packing, FP8 KV cache.** The MXFP4 experts are used as stored and the BF16
weights are packed reversibly (verified after upload); layers with an FP8 block scale are rounded to it at load, as
the vendor's reference does. Not bit-exact with respect to fp32 everywhere:

- the default FP8 attention cache agrees with fp32 caches on 98.53 % of top-1 predictions (11 texts, 5,300
  positions; perplexity 4.558 against 4.555);
- a prompt of 150 tokens or more is ingested by a pass that rounds differently from token-by-token feeding, so with
  the default FP8 cache the generated text can differ from the token path's, both being equally close to fp32;
- activations are computed in fp32 where the vendor's implementation rounds to BF16, and accumulation orders differ;
- **no numerical comparison with the vendor's implementation was made.**

`nc check` compares every intermediate array with the project's own NumPy reference (final logits within 2.4e-6 of
the largest logit); final logits agree on top-1 at all 85 positions compared with fp32 caches and 53 with FP8, a
limited set. With fp32 caches they differ by at most 1.2e-4 except after one expert choice that is a near-tie
(position 1,230 of a 2,169-token sequence, routing keys 3.3e-7 apart), where the engine picks the other expert:
up to 1.04 after it. Details: [docs/CORRECTNESS.md](docs/CORRECTNESS.md).

## Limitations

- One model (its consolidated safetensors release), text only, one request at a time; no tool calls, no images, no
  multi-token-prediction (speculative) drafting.
- Windows and NVIDIA only; x86-64-v3 CPUs without AVX-512 use the AVX2 fallback kernel (bit-identical output; never
  run on such a CPU: forced on the development machine it cost less than 1 % of the generation speed). Measured on one
  machine; a research code base.
- 32 GB of RAM is the binding constraint: time per token is uneven, a new topic starts slower, and the first tokens
  after a long prompt are slower (the pass borrows the expert slab's VRAM).
- The model's configuration allows 1,048,576 positions; the engine is configured and validated for 262,144, and the
  largest context reached in generation is 258,987 tokens.

**What would widen support** (ideas, not promises): a published prebuilt Windows release (the workflow exists; subject
to its dependencies' redistribution terms); Linux support; tool calls for coding agents.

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
