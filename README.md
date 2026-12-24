# ChonkStream

**Run Mistral 5 Nano 95B on a consumer gaming PC.**

**118.24 tokens/s · 16 GB VRAM · 32 GB RAM · no draft model**

118.24 tokens/s is the median of 8 runs (four prompts, 256 tokens each) with `--ram-gb 20
--vram-reserve-mb 256` on a 32 GB machine, one run at a time (version 1.3.0 at the same setting: 105.36). **It includes the
[routing statistics that come with the engine](#routing-statistics-come-with-the-engine)**; without them it is
117.55. With the experimental speculative head (`--mtp-spec on`, off by default): 127.40. More than 23 GiB
of RAM were free at the start; **with less free RAM it is slower**, for example 108.16 tokens/s with 17 GiB for the
experts. With no option at all it gave 117.41 (1.3.0: 105.11). [Conditions](#benchmarks).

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
- An agent mode that works on a private copy of a folder: a plan first, your review of every change last.
- Jobs that run without the page, and recorded runs that can be replayed exactly.
- No telemetry. Nothing leaves your PC unless you turn on the web tools or an MCP server with network access.

[New in 1.4.0](#new-in-140) · [Quick start](#quick-start) · [Benchmarks](#benchmarks) · [Architecture](#architecture) ·
[Correctness](#correctness) · [Limitations](#limitations) · [Security](docs/SECURITY-MODEL.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/demo-dark.gif">
  <img alt="The chat page of version 1.3.0 in real time: the question 'Why is the sky blue? Two sentences, the formula, then three short facts.' is typed, the model thinks for about 3 s, and the answer streams with a drawn formula. At the end the strip above shows 20.7 GB of RAM used for experts, 56 % of the experts found in VRAM, 42 % in RAM and 1 % on the SSD, and 89.8 tokens/s for the whole answer of 376 tokens, thinking included (dark recording: 91.3 tokens/s, 342 tokens, 21.2 GB)" src="docs/img/demo-light.gif" width="100%">
</picture>

A real recording of version 1.3.0 on the test machine below: real time, no cut, light thinking (**Effort: low**). Default
settings, which gave the experts 21.2 GiB of RAM (21.3 in the dark version); the speculative head is off. One answer each,
with the recorder at work beside the engine; the measured medians are under [Benchmarks](#benchmarks).

ChonkStream is an independent project, not affiliated with or endorsed by Mistral AI. It contains no weights: you
download them yourself, under the model's own licence.

## New in 1.4.0

Every token of a text request is the one that 1.3.1 gives for the same prompt, options and seed.

- **Speed.** The work of the graphics card for the next layers is queued before their experts are known, the experts that the
  next layer will probably need are read early, and a little more of them fits into RAM
  ([what changed](CHANGELOG.md#faster)).
- **Long prompts** are read 3 to 4 % faster, measured from 16K tokens on. A prompt of 4K takes as long as before.
- **Two data files come with the engine**, 25 MB together: a library of routings and a map that guesses experts. They hold
  statistics of the model at work, no weights and no text ([what they are](NOTICE)).
- **Nothing gets lost**: an old tab cannot overwrite newer project texts, and the browser asks before a typed message is lost.
- **After Stop or Regenerate** the conversation is not read again, and **Regenerate with a locked seed gives the same answer**.
- **Many corrections** in the server, the page, the tools, the agent mode, the installer and the Python package.

**Before you update:** the first start compiles the new GPU kernels and is slower, and so is its first long prompt. Cards older
than the RTX 30 series are now refused by name; they never worked. The rest:
[CHANGELOG.md](CHANGELOG.md#before-you-update-to-140). Coming from 1.2 or older, read [the notes of
1.3.0](CHANGELOG.md#before-you-update-to-130) too: `--allow-remote` needs a key since then.

## Benchmarks

<!-- BENCH:START -->

**Measured on:** RTX 5070 Ti 16 GB (also driving the display; driver 621.47), Ryzen 7 9800X3D (8 cores, AVX-512), 32
GB DDR5-6000, Sandisk PC SN5100S 1 TB NVMe SSD, Windows 11; `nc.exe` 1.4.0; 24 December 2026; 23.0 to 24.4 GiB of RAM
available at the start of a run. To have that much RAM, Windows was first asked to take back the idle memory of the other
programs ([how](docs/PERFORMANCE.md#the-reference)).

**Conditions:** one run at a time, one process per run, model load excluded; both expert files, the library of routings and the
guess map in use; 256 generated tokens; fixed prompts and seeds; median of 8 or 12 runs. Any run during which other programs
used more than one CPU core is dropped (14 runs, all at 17 GiB). Usage statistics: those that the suite's own 8 short teaching runs produce. The setting:
`--ram-gb 20 --vram-reserve-mb 256`; the row of 17 GiB has `--ram-gb 17`, the last row neither option.

| Generation, four prompts, tokens/s | 1.4.0 | 1.4.0, `--mtp-spec on` | 1.3.0 | 1.3.0, `--mtp-spec on` |
|---|---|---|---|---|
| **20 GiB for the experts** | **118.24** | 127.40 | 105.36 | 110.50 |
| the same without the library of routings (`--topics off`) | 117.55 | not measured | it had none | it had none |
| 99th percentile of the time between two tokens, ms | 44 | 48 | 51 | 55 |
| 17 GiB for the experts | 108.16 | 108.46 | 96.38 | 99.12 |
| no option at all (20.3 to 21.0 GiB here; 1.3.0: 21.2 to 21.3) | 117.41 | 124.38 | 105.11 | 109.34 |

| Prompt of (speculative head off) | 4,113 tokens | 16,394 | 66,066 | 1,045,097 |
|---|---|---|---|---|
| First token, 1.4.0 | 3.60 s | 8.21 s | 31.84 s | 521.4 s |
| First token, 1.3.0 | 3.60 s | 8.57 s | 33.01 s | 538.6 s |
| Prompt read at, 1.4.0, tokens/s | 1,171 | 2,020 | 2,081 | 2,004 |

With 20 GiB for the experts, two runs each. The million tokens are one run each: 1.4.0 with 17 GiB, 1.3.0 with 20 (an earlier
build of 1.3.0 took 539.4 s with 17).

**Where it is modest.** The speed depends on the text: code 112.53 / French 117.54 / story 128.84 / mathematics 118.99
tokens/s; all runs 112.22 to 128.91. Right after a long prompt it is lower: 85.10 tokens/s after 4K, 83.16 after 16K, 79.51
after 64K. With 17 GiB the speculative head gains nothing.

**With 12 GiB for the experts** 1.3.0 gave 76.17 tokens/s. The speculative head is worth turning on from about 20 GiB ([when it
helps](docs/USAGE.md#the-speculative-head)).

A text request gives the same tokens as with 1.1.0 to 1.3.1 for the same prompt, options and seed
([details](docs/CORRECTNESS.md#what-exact-means-here)).

<!-- BENCH:END -->

### Routing statistics come with the engine

Since 1.4.0 a file of 2 MB, made from recordings of the model at work, tells which experts texts of many kinds use. The speeds
published for 1.4.0 include it: 118.24 tokens/s with it, 117.55 without it. It changes no token. Most of the
benchmark prompts were known when the texts for the recordings were written; none of them is among these texts.
`--topics off` turns it off ([what it is and what it was made from](docs/PERFORMANCE.md#the-library-of-routings)).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/chart-memory-dark.svg"> <img alt="Generation speed
  against the RAM given to the experts, prompt code, VRAM reserve 1024 MB at every point: version 1.3.0 61.92 tokens/s at
  12 GiB, 84.12 at 17 GiB and 97.25 at default settings (about 21.2 GiB); version 1.2.0 54.97 at 12 GiB, 73.62 at 17 GiB
  and 83.02 at default settings (about 20.7 GiB); version 1.1.0 34.14 at 6 GiB, 52.24 at 12 GiB, 65.44 at 17 GiB and
  73.19 at default settings (about 21.0 GiB)" src="docs/img/chart-memory-light.svg" width="100%">
</picture>

The chart shows the prompt `code` with the default VRAM reserve, up to version 1.3.0: these points were not measured again. Speed depends mostly on the RAM given to the experts. Above
21 GiB a 32 GB machine may not have enough free RAM for the fast reading of long prompts ([the
trade-off](docs/PERFORMANCE.md#ram-given-to-the-experts)).

**Context window:** 262,144 tokens by default, up to 1,048,576 with `--ctx 1048576`. A prompt of 1,045,097 tokens was
read in one go in 8.7 minutes with 17 GiB for the experts; five facts planted in it were all recalled, and
generation then ran at 28.5 tokens/s over the 44 tokens of the answer (one run). **Such a prompt leaves little RAM
free**: 5.3 GB at the lowest in that run, which began with 23.4 GiB free. Start nothing else while it is read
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
| GPU | NVIDIA GeForce RTX 30 series, RTX A series or newer (compute capability 8.0), 16 GB of VRAM, a driver for CUDA 12.9 or later (tested: 621.47); no CUDA toolkit needed |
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

Does your PC fit? This reads the GPU, RAM, processor and disk space, starts nothing, and gives a verdict, settings and an
estimate from the figures measured with 1.1.0:

```powershell
powershell -ExecutionPolicy Bypass -File .\tools\fit.ps1
```

Preview the full installation plan (downloads nothing, changes nothing):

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
the GPU kernels. That start takes some seconds longer, and its first long prompt too (once seen: 20 s instead of 14 until
ready, and 19 s instead of 4 for a 4K prompt; [details](docs/HOW-IT-WORKS.md#compiled-kernels-and-the-kernel-cache)).

## Using it

| Way | Command |
|---|---|
| Chat page in the browser | `.\start.bat` |
| Chat in the terminal | `.\start.bat -Console`, or `dist\nc.exe run` |
| One answer | `dist\nc.exe run --prompt "..."` |
| OpenAI-style server | `dist\nc.exe serve --quit-on-stdin` (`POST /v1/chat/completions` on port 8080) |
| From another computer at home | with a key: [how, and what it does not protect](docs/USAGE.md#use-the-engine-from-another-computer) |
| Python | the package in `python\` ([README](python/README.md)) |
| From another MCP client | `dist\nc.exe mcp`, with the server running |

Outside `start.bat`, give the model folder with `--ckpt DIR`. The options that matter most:

| Option | What it does |
|---|---|
| `--ram-gb X` | RAM for the experts, the biggest speed lever (default: the available RAM minus 3 GiB) |
| `--vram-reserve-mb 256` | more experts in VRAM, only when nothing else uses the GPU ([the maximum configuration](docs/USAGE.md#using-all-the-memory)) |
| `--mtp-spec on` | the experimental speculative head (off by default) |
| `--ctx N` | context window, up to 1,048,576 |

Chats are stored on your disk in clear text, next to `nc.exe`. Tools and MCP servers are off until you turn them on in
the page or with `--mcp on`. Before you do, read [what protects you and what does
not](docs/SECURITY-MODEL.md#in-short): an allowed web site or an MCP server with network access can receive what the
model reads. Programs in the sandbox have no network, but they **can read much of the Windows registry**, your user
variables included: keep no key in a variable set with `setx`.

**Agent mode** was tried on ten small tasks in sample folders and passed all ten, one attempt each. That does not say how
often it succeeds on a real project; more than 27 steps were never tried. Do not use it for changes that nobody reads, as
a proof that something is safe or right, to judge a program you do not trust, or on a folder with secrets in unusual
places ([more](docs/USAGE.md#what-the-agent-mode-must-not-be-used-for)).

## Architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/architecture-dark.svg">
  <img alt="How the 63 GB model is spread over VRAM, pinned RAM and the SSD, and the path of one token through a mixture-of-experts block" src="docs/img/architecture-light.svg" width="100%">
</picture>

Per token the model reads all of its dense weights (6.1 GB in VRAM once packed, draft head included) but only 280 of
its 14,336 routed experts (28 layers x 10 of 512, 3.34 MB each). The dense weights stay in VRAM; the experts are
spread over a VRAM **slab** (run on the GPU), a pinned RAM **arena** (stored as compact records without their all-zero
hidden units and run by the AVX-512 kernel) and the NVMe SSD, read on a **miss** in about 1 ms.

At the maximum configuration the two memory tiers hold about two thirds of the experts, yet few lookups wait for the SSD:
99.38 % of the lookups need no on-demand read (1.73 misses per token), with 2,900 experts in VRAM and 6,843 in RAM.

While the CPU evaluates its experts, the GPU runs the layer's mixer and shared expert, and the GPU work that needs the
CPU's results, up to four layers of it, is already queued behind gates that the CPU side opens with one store each. Every routed expert is computed in
one canonical arithmetic, bit for bit the same on GPU and CPU, so **the output does not depend on where an expert
was**. The output head screens its 262,144 rows with a proven error bound and computes exactly only those the sampler
can keep. A 1-bit copy of the head proposes the token first, so that the engine can go on; the exact head checks four
tokens at a time before they are shown. Every token goes through the whole model: there is no draft model, and the
speculative head, when it is on, only guesses which token to compute next to the current one. Prompts of 150 tokens or
more go through a layer-major pass inside the engine. The engine thread runs on the last usable core, away from
logical CPU 0. Details: [docs/HOW-IT-WORKS.md](docs/HOW-IT-WORKS.md).

## Correctness

**Native expert weights, lossless BF16 packing, FP8 KV cache.** The MXFP4 experts are used as stored and the BF16
weights are packed reversibly (verified after upload); layers with an FP8 block scale are rounded to it at load, as
the vendor's reference does. The changes of 1.1.0 to 1.4.0 leave the generated tokens as they were, so the figures
below, measured with 1.0.1, still hold. Not bit-exact with respect to fp32 everywhere:

- the default FP8 attention cache agrees with fp32 caches on 98.53 % of top-1 predictions (11 texts, 5,300
  positions; perplexity 4.558 against 4.555);
- a prompt of 150 tokens or more is ingested by a pass that rounds differently from token-by-token feeding, so with
  the default FP8 cache the generated text can differ from the token path's, both being equally close to fp32;
- activations are computed in fp32 where the vendor's implementation rounds to BF16, and accumulation orders differ;
- **no numerical comparison with the vendor's implementation was made.**

`nc check` compares every intermediate array with the project's own NumPy reference (final logits within 2.4e-6 of
the largest logit); final logits agree on top-1 at all 85 positions compared with fp32 caches and 53 with FP8, a
limited set, and differ by at most 1.2e-4 with fp32 caches except after one near-tie. Details:
[docs/CORRECTNESS.md](docs/CORRECTNESS.md).

## Limitations

- One model (its consolidated safetensors release), text and images as input, one request at a time.
- Windows and NVIDIA only; x86-64-v3 CPUs without AVX-512 use the AVX2 fallback kernel (bit-identical output; never
  run on such a CPU). Measured on one machine; a research code base.
- 32 GB of RAM is the binding constraint: time per token is uneven, a new topic starts slower, the first tokens after a
  long prompt are slower (the pass borrows the expert slab's VRAM), and a very long prompt leaves little RAM free.
- **Measured and not measured.** Speed was measured on one machine. Not measured with 1.4.0: 21.5, 12 and
  6 GiB, a fresh installation, the 128K and 256K prompts. How well the model uses tools, works in the agent mode on real
  projects, reads large tables or answers about images was not measured.
- **With the speculative head on, about 18 MB of VRAM stay in use after a long chat turn**, the room of 5 or 6 experts. Answers
  are not affected.
- **Much of 1.2.0 to 1.4.0 was tested only lightly**: once, on one PC. No published MCP server and no third-party chat
  client was tried, the lock for other computers was never tried between two real ones, and nobody outside the project
  reviewed the security ([the list](docs/CORRECTNESS.md#what-140-tested-only-lightly)).
- **`--allow-remote` is a first lock over plain HTTP.** It does not make the engine fit for the public internet.
- PDF files cannot be read. `tool_choice: "required"` and JSON-schema output are not supported.

**What would widen support** (ideas, not promises): Linux support; constrained decoding for structured output; tests
with common MCP servers and clients.

## Documentation

| Document | Contents |
|---|---|
| [docs/INSTALL.md](docs/INSTALL.md) | step-by-step installation, daily use, updating, uninstalling |
| [docs/USAGE.md](docs/USAGE.md) | commands, every option, memory, long contexts, the speculative head, the chat page, tools, MCP servers, jobs, the agent mode, privacy |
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
repository contains no weights and no tokenizer file; `assets\params.nano.json` is a stand-in rebuilt from the model's
published values. Two files are made from recordings of the model at work, and hold neither weights nor text:
`assets\experts-guess.bin` (regressions) and `assets\experts-topics.bin` (how often each expert was used in 143 texts).
Third-party material (llvm-mingw, numpy, NVIDIA NVRTC, Unicode data) is listed in [NOTICE](NOTICE); NVIDIA's terms apply
to the two NVRTC DLLs copied into `dist\`.

ChonkStream's own code is released under the [MIT licence](LICENSE). Copyright (c) 2026 Straull.
