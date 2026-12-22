# ChonkStream

**Run Mistral 5 Nano 95B on a consumer gaming PC.**

**88.9 tokens/s · 16 GB VRAM · 32 GB RAM · no draft model**

88.93 tokens/s is the median of 12 runs (four prompts x 3, 256 tokens each) with `--ram-gb 20 --vram-reserve-mb
256` on a 32 GB machine, one run at a time (version 1.1.0 at the same setting: 79.60); **87.72 tokens/s with no option
at all** (median of 8 runs; 1.1.0: 78.50). [Conditions](#benchmarks).

**Only about two thirds of the experts fit in memory, yet 98.88 % of expert lookups need no on-demand SSD read.**

ChonkStream is a standalone C++20 and CUDA inference engine for Mistral 5 Nano (a 95B-parameter mixture of experts,
63 GB checkpoint), written from scratch for memory-constrained consumer hardware.

- Native MXFP4 experts (held in RAM as smaller compact records with bit-identical results) and losslessly packed BF16
  weights.
- Dynamic expert placement across GPU, RAM and NVMe, learned from your own conversations.
- Custom CUDA kernels (compiled at run time with NVRTC) and an AVX-512 CPU kernel with an x86-64-v3 AVX2 fallback for
  the experts in RAM.
- No PyTorch, cuBLAS or llama.cpp dependency.
- Context up to 1,048,576 tokens (262,144 by default); the state of a long document can be saved and reused.
- OpenAI-style chat completions with tool calls, images, log probabilities, stop strings and a thinking budget.
- A chat page served by the engine itself: branches, projects, documents, live engine statistics, and a recipe that
  repeats an answer token for token.
- Tools for the model (files, web pages, local search, scripts) and MCP servers, off by default. Scripts run in a
  Windows sandbox without network, and risky calls ask you first.
- Jobs that run without the page, and recorded runs that can be replayed exactly.
- No telemetry. Nothing leaves your PC unless you turn on the web tools or an MCP server with network access.

[Quick start](#quick-start) · [Benchmarks](#benchmarks) · [Architecture](#architecture) · [Correctness](#correctness)
· [Security](docs/SECURITY-MODEL.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/demo-dark.gif">
  <img alt="The chat page answering 'Give me three quick tips for sleeping better.' in real time: the thinking (about 1.5 s) folded, the answer streaming, and the live statistics strip of the light recording: 69.1 tokens/s, 182 tokens, first token after 0.5 s, 98.7 % of the experts served from memory (dark recording: 76.7 tokens/s, 181 tokens, 99.5 %)" src="docs/img/demo-light.gif" width="100%">
</picture>

A real recording of version 1.0.1 on the test machine below, in real time, with default settings. The engine is faster
and the page looks different since then.

ChonkStream is an independent project, not affiliated with or endorsed by Mistral AI. It contains no weights: you
download them yourself, under the model's own licence.

## Benchmarks

<!-- BENCH:START -->

**Measured on:** RTX 5070 Ti 16 GB (also driving the display; driver 621.47), Ryzen 7 9800X3D (8 cores, AVX-512), 32
GB DDR5-6000, Sandisk PC SN5100S 1 TB NVMe SSD, Windows 11; `nc.exe` 1.2.0; `bench\run_bench.ps1 -Profile standard`,
22 December 2026.

**Conditions:** one run at a time, one process per run, model load excluded; both expert files in use; 256 generated
tokens; fixed prompts and seeds; median (min to max). The suite drops any run during which other programs used more
than one CPU core. Usage statistics: those that the suite's own 8 short teaching runs produce. **Maximum** = `--ram-gb
20 --vram-reserve-mb 256`; **default** = no option (the engine took 20.1 to 20.8 GiB for 1.2.0, 20.5 to 21.1 GiB for
1.1.0). The 1.1.0 columns are the runs of that version at the same settings. 1.2.0 was not measured at 21 GiB, the
setting of the 80.65 tokens/s published for 1.1.0: the machine never had the 24.5 GiB of free RAM that it asks for.

| What | 1.2.0: maximum | 1.2.0: default settings | 1.1.0: maximum | 1.1.0: default settings |
|---|---|---|---|---|
| Generation, four prompts, tokens/s | **88.93** (82.97 to 96.19), 12 runs | **87.72** (82.47 to 95.37), 8 runs | 79.60 (73.79 to 84.50), 12 runs | 78.50 (73.06 to 83.53), 10 runs |
| Time to first token, short prompt (77 to 132 tokens) | 1.19 (0.83 to 1.83) s | 1.22 (0.83 to 1.85) s | 1.24 (0.87 to 1.83) s | 0.92 (0.88 to 1.84) s (see below) |
| Time to first token, long prompt: 4,113 / 16,394 / 66,066 tokens | **5.67 / 10.50 / 40.76 s** | not measured | 6.87 / 13.65 s / not measured (21 GiB: 51.77 s) | not measured |
| Generation right after those prompts, tokens/s | 58.90 / 74.49 / 65.55 | not measured | 67.32 / 74.92 / not measured (21 GiB: 69.97) | not measured |
| Expert lookups without a demand read | 98.88 % (3.15 SSD misses per token) | 98.83 % (3.29) | 98.70 % (3.65) | 98.72 % (3.60) |

- **Generation right after a 4K prompt is slower than with 1.1.0**: 58.90 against 67.32 tokens/s over the 128 tokens
  that follow. The first token comes earlier, so the whole request is still shorter (7.8 s against 8.8 s).
- The long prompts are one run each.
- 1.2.0 at default settings: 4 prompts x 2 runs, after two `code` runs were left out and run again (one compiled the
  GPU kernels, one was disturbed). 1.1.0: 2 of 12 runs left out, both of longer prompts, which lowers its median time
  to first token; prompt by prompt 1.2.0 is as fast (within 0.01 s) or faster.

A text request gives the same tokens as with 1.1.0 for the same prompt, options and seed
([details](docs/CORRECTNESS.md#what-exact-means-here)).

<!-- BENCH:END -->

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/chart-memory-dark.svg"> <img alt="Generation speed
  against the RAM given to the experts, prompt code: version 1.2.0 54.97 tokens/s at 12 GiB and 73.62 at 17 GiB (one
  run each, VRAM reserve 1024 MB), 83.25 at 20 GiB (median of 3 runs, VRAM reserve 256 MB) and 83.02 at default
  settings (no option: arena of 20.47 and 20.83 GiB chosen by the engine, VRAM reserve 1024 MB, 2 runs); version 1.1.0
  34.14 at 6 GiB, 52.24 at 12 GiB, 65.44 at 17 GiB (VRAM reserve 1024 MB), 73.96 at 20 GiB and 75.43 at 21 GiB (256
  MB), median of 3 runs" src="docs/img/chart-memory-light.svg" width="100%">
</picture>

Speed depends mostly on the RAM given to the experts. Above 21 GiB a 32 GB machine no longer has enough free RAM for
the fast reading of long prompts ([the trade-off](docs/PERFORMANCE.md#ram-given-to-the-experts)).

**Context window:** 262,144 tokens by default, up to 1,048,576 with `--ctx 1048576`. A prompt of 1,045,097 tokens was
read in 12.0 minutes, and generation then ran at 30.3 tokens/s over the 44 tokens of the answer (one run, maximum
configuration). In one test for each window size, the model
answered five questions out of five about facts spread over the whole context
([details](docs/PERFORMANCE.md#contexts-beyond-262144-tokens)).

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
| Disk | NVMe SSD. Everything on one drive: about **225 GB free** to start. Each expert-file builder needs about 110 GB free when it starts (the second one after the first file is built); afterwards about 160 GB stay used (model 63.3 GB, expert files 49.6 and 46.5 GB). Without the second file: about 175 GB to start, 113 GB used |
| Software | Windows PowerShell 5.1 (built into Windows). No Python, Visual Studio or CUDA toolkit needed to install or run ChonkStream (Python 3 is only needed for the test suite, NumPy reference and chart scripts) |

Tested on one machine. `doctor.ps1` checks a PC and changes nothing. Other hardware:
[docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md#other-hardware).

## Quick start

Download a prebuilt Windows release ZIP from the Releases page when one is published (no compiler needed), or clone
this repository into a folder with a short path, for example `C:\nc`, and open Windows PowerShell there. Paths are
examples. Full guide and manual steps: [docs/INSTALL.md](docs/INSTALL.md).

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
4. builds the optional 49.6 GB expert file (`data\experts.ncx`, resumable; pass `-SkipExpertFile` to skip), then
   from it the optional 46.5 GB second expert file of compact records (`data\experts2.ncx`, resumable;
   `-SkipExpertFile2` skips only this one; skipped on processors without AVX-512, which do not use it);
5. saves your folders in `start.settings.json`, starts the engine, and opens the chat page at `http://127.0.0.1:8080/`.

If interrupted at any point, run the exact same command again: it resumes where it stopped. Later, start with
`.\start.bat` (or double-click it) and stop with Ctrl+C or Q. To run every step by hand instead, see the
[manual installation appendix](docs/INSTALL.md#appendix-manual-step-by-step-installation).

Building `nc.exe` takes about 30 s on the development machine. The default build targets `x86-64-v3` and picks
AVX-512 or AVX2 at start-up; to build the all-AVX-512 Zen 5 reference binary (or tune for your own CPU), set
`$env:NC_MARCH = 'znver5'` (or `'native'`) and add `-Rebuild` to `.\start.bat`.

**First-use costs.** The first conversations are slower while the engine learns which experts you use; keep
`usage.bin`. The first start after installation, or after an update of the engine or of the NVIDIA driver, compiles
the GPU kernels, which takes some seconds at the start and on the first long prompt
([details](docs/HOW-IT-WORKS.md#compiled-kernels-and-the-kernel-cache)).

## Using it

| Way | Command |
|---|---|
| Chat page in the browser | `.\start.bat` |
| Chat in the terminal | `.\start.bat -Console`, or `dist\nc.exe run` |
| One answer | `dist\nc.exe run --prompt "..."` |
| OpenAI-style server | `dist\nc.exe serve --quit-on-stdin` (`POST /v1/chat/completions` on port 8080) |
| Python | the package in `python\` ([README](python/README.md)) |
| From another MCP client | `dist\nc.exe mcp`, with the server running |

Outside `start.bat`, give the model folder with `--ckpt DIR`. `--ram-gb X` is the biggest speed lever (default: the
available RAM minus 3 GiB); the maximum configuration and when not to use it:
[docs/USAGE.md](docs/USAGE.md#using-all-the-memory).

Chats are stored on your disk in clear text, next to `nc.exe`. Tools and MCP servers are off until you turn them on in
the page or with `--mcp on`. Before you do, read [what protects you and what does
not](docs/SECURITY-MODEL.md#in-short): an allowed web site or an MCP server with network access can receive what the
model reads.

## Architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/architecture-dark.svg">
  <img alt="How the 63 GB model is spread over VRAM, pinned RAM and the SSD, and the path of one token through a mixture-of-experts block" src="docs/img/architecture-light.svg" width="100%">
</picture>

Per token the model reads all of its dense weights (6.1 GB in VRAM once packed, 6.3 GB with the draft head) but only
280 of its 14,336 routed experts (28 layers x 10 of 512, 3.34 MB each). The dense weights stay in VRAM; the experts
are spread over a VRAM **slab** (run on the GPU), a pinned RAM **arena** (stored as compact records without their
all-zero hidden units and run by the AVX-512 kernel) and the NVMe SSD, read on a **miss** in about 1 ms.

At the maximum configuration the two memory tiers hold 9,424 experts (2,720 + 6,704), about two thirds, yet only 3.15
of the 280 lookups of a token wait for a read from the SSD (64.5 % are served from VRAM, 34.4 % from RAM).

While the CPU evaluates its experts, the GPU runs the layer's mixer and shared expert, and the GPU work that needs the
CPU's results is already queued behind a gate the CPU side opens with one store. Every routed expert is computed in
one canonical arithmetic, bit for bit the same on GPU and CPU, so **the output does not depend on where an expert
was**. The output head screens its 262,144 rows with a proven error bound and computes exactly only those the sampler
can keep. A 1-bit copy of the head proposes the token first, so that the engine can go on; the exact head checks four
tokens at a time before they are shown. Every token goes through the whole model: there is no draft model. Prompts of
150 tokens or more go through a layer-major pass inside the engine. The engine thread runs on the last usable core,
away from logical CPU 0. Details: [docs/HOW-IT-WORKS.md](docs/HOW-IT-WORKS.md).

## Correctness

**Native expert weights, lossless BF16 packing, FP8 KV cache.** The MXFP4 experts are used as stored and the BF16
weights are packed reversibly (verified after upload); layers with an FP8 block scale are rounded to it at load, as
the vendor's reference does. The changes of 1.1.0 and 1.2.0 leave the generated tokens as they were, so the figures
below, measured with 1.0.1, still hold. Not bit-exact with respect to fp32 everywhere:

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

- One model (its consolidated safetensors release), text and images as input, one request at a time.
- Windows and NVIDIA only; x86-64-v3 CPUs without AVX-512 use the AVX2 fallback kernel (bit-identical output; never
  run on such a CPU). Measured on one machine; a research code base.
- 32 GB of RAM is the binding constraint: time per token is uneven, a new topic starts slower, and the first tokens
  after a long prompt are slower (the pass borrows the expert slab's VRAM).
- **Much of 1.2.0 was tested only lightly**: once, on one PC. No published MCP server and no third-party chat client
  was tried, long contexts were tried with one question for each size, and nobody outside the project reviewed the
  security ([the list](docs/CORRECTNESS.md#what-120-tested-only-lightly)).
- PDF files cannot be read. `tool_choice: "required"` and JSON-schema output are not supported.
- How well the model uses tools or answers about images was not measured.

**What would widen support** (ideas, not promises): Linux support; constrained decoding for structured output; tests
with common MCP servers and clients.

## Documentation

| Document | Contents |
|---|---|
| [docs/INSTALL.md](docs/INSTALL.md) | step-by-step installation, daily use, updating, uninstalling |
| [docs/USAGE.md](docs/USAGE.md) | commands, every option, memory, long contexts, the chat page, tools, MCP servers, jobs, privacy |
| [docs/API.md](docs/API.md) | the routes of the server and the fields of a request |
| [docs/SECURITY-MODEL.md](docs/SECURITY-MODEL.md) | what is protected, what is not, what is stored on your disk |
| [docs/PERFORMANCE.md](docs/PERFORMANCE.md) | every measurement with its conditions, what makes numbers vary, reproducing them |
| [docs/HOW-IT-WORKS.md](docs/HOW-IT-WORKS.md) | tiers, misses, expert files, token path, output heads, placement rules, KV cache, ingestion, sandbox and network exit, code layout |
| [docs/EXPFILE.md](docs/EXPFILE.md) | the format of the two expert files and their tools |
| [docs/CORRECTNESS.md](docs/CORRECTNESS.md) | what is exact and what is not, `nc check`, fidelity, tests, open points |
| [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) | FAQ, error messages, other hardware |
| [bench/README.md](bench/README.md) | the benchmark suite |
| [CHANGELOG.md](CHANGELOG.md) | changes between versions |
| [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) | how to contribute; how to report a vulnerability |

## Credits and licence

Written by **Straull**, with the assistance of **Claude Fable 5.2** (Anthropic).

Mistral 5 Nano, its weights, tokenizer and configuration are Mistral AI's, under the model's own licence. This
repository contains no weights, no tokenizer file and no file derived from the weights; `assets\params.nano.json` is a
stand-in rebuilt from the model's published values. Third-party material (llvm-mingw, numpy, NVIDIA NVRTC, Unicode
data) is listed in [NOTICE](NOTICE); NVIDIA's terms apply to the two NVRTC DLLs copied into `dist\`.

ChonkStream's own code is released under the [MIT licence](LICENSE). Copyright (c) 2026 Straull.
