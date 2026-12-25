# ChonkStream

**Run Mistral 5 Nano, a model of 95 billion parameters, on one 16 GB NVIDIA card and 32 GB of RAM: 122 tokens/s on an
RTX 5070 Ti, on Windows 11** ([what that speed needs](#what-122-tokenss-needs)).

**[Download the newest ZIP](https://github.com/Straull/ChonkStream/releases/latest)**
(`ChonkStream-v...-win-x64.zip` under *Assets*, about 21 MB: no Python, compiler or CUDA toolkit needed)

ChonkStream is an independent project, not affiliated with or endorsed by Mistral AI. It is free ([MIT](LICENSE)) and contains
no weights: you download them yourself, under the model's own licence.

The model takes 63 GB, far more than the card holds. It is a mixture of experts: each token needs only a few of its 14,336 parts,
the *experts*. ChonkStream keeps the most wanted ones on the card and in the RAM, and reads the others from the SSD when they are
needed.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/demo-dark.gif">
  <img alt="The chat page of version 1.5.0 in real time: the question 'Why is the sky blue? Two sentences, the formula, then three short facts.' is typed, the model thinks for about 2 s, and the answer streams with a drawn formula while the message box shows its speed. Under the finished answer stands '310 tokens in 3.0 s', thinking included: 103.6 tokens/s. The coloured line at the top of the message box shows where the experts of the last seconds came from; for this answer 56 % from the graphics card, 43 % from the RAM and 1 % from the SSD (dark recording: 406 tokens in 3.8 s, 105.8 tokens/s)" src="docs/img/demo-light.gif" width="100%">
</picture>

A real recording of version 1.5.0 on the test machine, made before the last speed changes of that version: real time, no cut,
**Short thinking**, default settings. One answer each; the measured medians are under [Benchmarks](#benchmarks).

## Start in three steps

1. **[Download the ZIP](https://github.com/Straull/ChonkStream/releases/latest)** and unpack it into a new folder with a short
   path, for example `C:\nc`. (The programs are not signed: Windows may warn.)
2. **Open that folder in File Explorer, type `powershell` in the address bar, press Enter**, and give the installer a folder on an
   NVMe SSD for the model:

   ```powershell
   powershell -ExecutionPolicy Bypass -File .\install.ps1 -ModelDir D:\models\nano
   ```

   It checks your PC, shows everything it would download, and asks before it starts. A download that is cut goes on where it
   stopped. Add `-DryRun` to see the plan only.
3. **Chat** in the page that opens. Later, double-click `start.bat`; Ctrl+C in its window stops the engine.

The first answers are slower, while the engine learns which parts of the model you use. The full guide, also for building from
the sources: [docs/INSTALL.md](docs/INSTALL.md).

### How much disk

| | Small start: what the installer does | With the two faster files |
|---|---|---|
| Download | 63.4 GB | nothing more: they are made from the model on your PC |
| Free space to begin | about **75 GB** (65 GB is the least, the rest is room for Windows) | about **160 GB more**, or 225 GB for everything at once |
| Stays used | 64 GB | 160 GB |
| Speed on the test PC | 106.81 tokens/s (1.4.0) | 122.40 tokens/s |
| How | the command above | `install.ps1 -FastFiles`, on any later day; about 17 minutes there |

The answers are the same with and without these files. They only change how fast the engine finds what it needs.
Each speed is the median of 8 runs with the setting described next. With 1.4.0 the faster files gave 118.24; the small start was not
measured with 1.5.0.

### What 122 tokens/s needs

122.40 tokens/s is the median of 8 runs (four prompts, 256 tokens each) with version 1.5.0 on the PC below. The figures
for other settings in this list are of 1.4.0, which gave 118.24, unless they say otherwise. It needs:

- **a processor with AVX-512.** Without it the same PC gives 109.99 tokens/s (the AVX2 kernel, forced on the same processor;
  no processor without AVX-512 has been tried);
- **20 GiB of RAM for the experts**, so about 23.5 GiB of the 32 GB free at the start. With 17 GiB it is 108.16;
- **both faster files**, and an NVMe SSD;
- **a graphics card that nothing else uses**: `--ram-gb 20 --vram-reserve-mb 256`. With no option, and as much free RAM, it
  is 121.39 (1.5.0).

It includes the [routing statistics that come with the engine](#routing-statistics-come-with-the-engine) (1.4.0 without them: 117.55) and
uses no draft model. An experimental [speculative head](docs/USAGE.md#the-speculative-head), off by default, gives 128.21
(1.5.0).
What your PC can do: `powershell -ExecutionPolicy Bypass -File .\tools\fit.ps1` reads the hardware, starts nothing and gives a
verdict.

## What it does

- A chat page served by the engine itself: branches, projects, documents, images, and a record of each answer that can write it
  again, token for token, and shows which memory its parts came from.
- Context up to 1,048,576 tokens (262,144 by default); a long document is read once and stays ready.
- OpenAI-style chat completions with tool calls, images, log probabilities, stop strings and a thinking budget.
- Tools for the model (files, web pages, local search, scripts) and MCP servers, off by default. Scripts run in a
  Windows sandbox without network, and risky calls ask you first.
- An agent mode that works on a private copy of a folder: a plan first, your review of every change last. Jobs run without the page.
- No telemetry. Nothing leaves your PC unless you turn on the web tools or an MCP server with network access.

Written from scratch in C++20 and CUDA, without PyTorch, cuBLAS or llama.cpp.

**New in 1.5.0:** a new chat page ([where things are now](docs/USAGE.md#new-page-where-things-are-now)); about 75 GB of free disk
space is enough to begin; other chat programs are refused less often, and a short request of theirs no longer makes the engine read
your long chat again. A stop of the engine on long prompts is repaired. The same request with the same limit gives the same tokens as
with 1.4.0. Read [before you update](CHANGELOG.md#before-you-update-to-150); the rest is in the [CHANGELOG](CHANGELOG.md).

[Benchmarks](#benchmarks) · [Requirements](#requirements) · [Using it](#using-it) · [Architecture](#architecture) ·
[Correctness](#correctness) · [Limitations](#limitations) · [Security](docs/SECURITY-MODEL.md) · [All documents](#documentation)

## Benchmarks

<!-- BENCH:START -->

**Measured on:** RTX 5070 Ti 16 GB (also driving the display; driver 621.47), Ryzen 7 9800X3D (8 cores, AVX-512), 32 GB
DDR5-6000, Sandisk PC SN5100S 1 TB NVMe SSD, Windows 11; `nc.exe` 1.5.0 on 25 December 2026, 1.4.0 the day before.

**Conditions:** median of 8 or 12 runs, of 4 for 1.5.0 without options, one at a time; fixed prompts and seeds, 256 generated
tokens; loading excluded; both faster files in use. 23.0 to 24.4 GiB of RAM were free at the start, after Windows had been asked to
take back the idle memory of other programs. The setting is `--ram-gb 20 --vram-reserve-mb 256`; the row of 17 GiB has
`--ram-gb 17`, the last row neither option. [All conditions](docs/PERFORMANCE.md#the-reference).

| Generation, four prompts, tokens/s | 1.5.0 | 1.5.0, `--mtp-spec on` | 1.4.0 | 1.4.0, `--mtp-spec on` | 1.3.0 | 1.3.0, `--mtp-spec on` |
|---|---|---|---|---|---|---|
| **20 GiB for the experts** | **122.40** | 128.21 | 118.24 | 127.40 | 105.36 | 110.50 |
| the same without the library of routings (`--topics off`) | not measured | not measured | 117.55 | not measured | it had none | it had none |
| 99th percentile of the time between two tokens, ms | 43 | 48 | 44 | 48 | 51 | 55 |
| 17 GiB for the experts | not measured | not measured | 108.16 | 108.46 | 96.38 | 99.12 |
| no option at all (1.5.0: 20.5 to 20.6 GiB here; 1.4.0: 20.3 to 21.0; 1.3.0: 21.2 to 21.3) | 121.39 | not measured | 117.41 | 124.38 | 105.11 | 109.34 |

| Prompt of (speculative head off) | 4,113 tokens | 16,394 | 66,066 | 1,045,097 |
|---|---|---|---|---|
| First token, 1.4.0 | 3.60 s | 8.21 s | 31.84 s | 521.4 s |
| First token, 1.3.0 | 3.60 s | 8.57 s | 33.01 s | 538.6 s |
| Prompt read at, 1.4.0, tokens/s | 1,171 | 2,020 | 2,081 | 2,004 |

With 20 GiB for the experts, two runs each. The million tokens are one run each: 1.4.0 with 17 GiB, 1.3.0 with 20 (an earlier
build of 1.3.0 took 539.4 s with 17). With 1.5.0 only the shortest one was measured: 3.60 s.

**Where it is modest.** The speed depends on the text (1.5.0): code 115.88 / French 122.16 / story 132.55 / mathematics 122.71
tokens/s; all runs 115.60 to 132.55. In short runs in a new process, as here, 1.5.0 gains a little more than in a server that has
been answering for a while ([why](docs/PERFORMANCE.md#the-table-of-embedding-rows)). Right after a long prompt it is lower: 86.77
tokens/s after 4K (1.5.0), 83.16 after 16K and 79.51 after 64K (1.4.0). With 17 GiB the speculative head gains nothing (1.4.0).

**With 12 GiB for the experts** 1.3.0 gave 76.17 tokens/s. The speculative head is worth turning on from about 20 GiB ([when it
helps](docs/USAGE.md#the-speculative-head)).

A text request gives the same tokens as with 1.1.0 to 1.4.0 for the same prompt, options and seed
([details](docs/CORRECTNESS.md#what-exact-means-here)).

<!-- BENCH:END -->

### Routing statistics come with the engine

A file of 2 MB, made from recordings of the model at work, tells which experts texts of many kinds use. The speeds above include
it. It changes no token. Most of the benchmark prompts were known when the texts for the recordings were written; none of them is
among these texts. `--topics off` turns it off ([what it is and what it was made from](docs/PERFORMANCE.md#the-library-of-routings)).

**RAM matters most.** Speed depends mainly on the RAM given to the experts: [chart and table, from 6 GiB
up](docs/PERFORMANCE.md#ram-given-to-the-experts). Above 21 GiB a 32 GB machine may not have enough free RAM for the fast reading of
long prompts.

**A million tokens:** a prompt of 1,045,097 tokens was read in 8.7 minutes with 17 GiB for the experts, and five facts planted in it
were all recalled (1.4.0, one run). It leaves little RAM free, 5.3 GB at the lowest: start nothing else meanwhile
([details](docs/PERFORMANCE.md#contexts-beyond-262144-tokens)).

Every table, what a rate means and how to reproduce it: [docs/PERFORMANCE.md](docs/PERFORMANCE.md). To measure your own PC, use the
benchmark suite of the sources ([bench/README.md](bench/README.md)).

## Requirements

| | Needed |
|---|---|
| OS | Windows 11, 64-bit (Windows 10 never tried). No Linux or macOS |
| GPU | NVIDIA GeForce RTX 30 series, RTX A series or newer (compute capability 8.0), 16 GB of VRAM, a driver for CUDA 12.9 or later (tested: 621.47); no CUDA toolkit needed |
| CPU | **x86-64-v3** (AVX2, FMA, BMI2); **AVX-512** (F, BW, VL, VBMI, VNNI) recommended. The engine chooses its kernel when it starts, with bit-identical results ([other processors](docs/TROUBLESHOOTING.md#other-hardware)) |
| RAM | 32 GB |
| Disk | NVMe SSD, about 75 GB free to begin ([how much disk](#how-much-disk)) |
| Software | Windows PowerShell 5.1 (built into Windows) |

Tested on one machine. `doctor.ps1` checks a PC and changes nothing. Other hardware:
[docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md#other-hardware).

## Using it

| Way | Command |
|---|---|
| Chat page in the browser | `.\start.bat` |
| Chat in the terminal | `.\start.bat -Console`, or `dist\nc.exe run` |
| One answer | `dist\nc.exe run --prompt "..."` |
| OpenAI-style server | `dist\nc.exe serve --quit-on-stdin` (`POST /v1/chat/completions` on port 8080) |
| Another chat program, or a coding agent | [settings for Open WebUI and OpenCode](docs/CLIENTS.md), from their documentation; not tried with the programs yet |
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

**Your data.** Chats are stored in clear text next to `nc.exe`. A long chat, also one of another program, is
[written to a file](docs/API.md#a-conversation-put-aside) for up to 15 minutes when an unrelated request needs the engine
(`--put-aside off` stops that).

**Tools and MCP servers** are off until you turn them on in the settings of the page or with `--mcp on`. Before you do, read [what
protects you and what does not](docs/SECURITY-MODEL.md#in-short): an allowed web site or an MCP server with network access can
receive what the model reads. Programs in the sandbox have no network, but they **can read much of the Windows registry**, your user
variables included: keep no key in a variable set with `setx`.

**Agent mode** passed ten small tasks in sample folders, one attempt each. That does not say how often it succeeds on a real
project. Do not use it for changes that nobody reads, as a proof that something is safe or right, to judge a program you do not
trust, or on a folder with secrets in unusual places ([more](docs/USAGE.md#what-the-agent-mode-must-not-be-used-for)).

## Architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/architecture-dark.svg">
  <img alt="How the 63 GB model is spread over VRAM, pinned RAM and the SSD, and the path of one token through a mixture-of-experts block" src="docs/img/architecture-light.svg" width="100%">
</picture>

Per token the model reads all of its dense weights (6.1 GB, always in VRAM) but only 280 of its 14,336 routed experts (3.34 MB
each). The experts are spread over the card, the RAM and the NVMe SSD, which is read on a **miss** in about 1 ms. With 1.5.0 and
20 GiB of RAM for the experts, 99.37 % of the lookups need no such read (1.77 misses per token).

The processor computes the experts that are in RAM while the card works on the rest of the layer. Every expert is computed bit for
bit the same on both, so **the output does not depend on where an expert was**. Which ones stay on the card is learned from your
own conversations. How it all works: [docs/HOW-IT-WORKS.md](docs/HOW-IT-WORKS.md).

## Correctness

**Mistral's 4-bit experts are used as stored, not reduced further.** The BF16 weights are packed without loss (verified after
upload). Not everything is exact: layers with an FP8 block scale are rounded to it at load, as Mistral's reference does; the
default attention cache is FP8 and agrees with fp32 caches on 98.53 % of the most likely tokens (5,300 positions); and a long
prompt goes through a pass that rounds differently from token-by-token reading. `nc check` compares every intermediate array with
the project's own NumPy reference. **No numerical comparison with the vendor's implementation was made.** Details, limits and
figures: [docs/CORRECTNESS.md](docs/CORRECTNESS.md).

## Limitations

- One model (its consolidated safetensors release), text and images as input, one request at a time.
- Windows and NVIDIA only; x86-64-v3 CPUs without AVX-512 use the AVX2 fallback kernel (bit-identical output; never
  run on such a CPU). Measured on one machine; a research code base.
- 32 GB of RAM is the binding constraint: time per token is uneven, and a new topic or the first tokens after a long prompt are
  slower.
- **Not measured with 1.5.0:** 17 GiB, the small start, the AVX2 kernel, and prompts beyond 4K; nor with 1.4.0: 21.5, 12 and 6
  GiB, a fresh installation, the 128K and 256K prompts. Never measured: how well the model uses tools, works in the agent mode on
  real projects, reads large tables or answers about images.
- **Much of 1.2.0 to 1.5.0 was tested only lightly**: once, on one PC. No published MCP server and no third-party chat
  client was tried, the lock for other computers was never tried between two real ones, and nobody outside the project
  reviewed the security ([the list](docs/CORRECTNESS.md#what-150-tested-only-lightly)).
- **`--allow-remote` is a first lock over plain HTTP.** It does not make the engine fit for the public internet.
- With the speculative head on, about 18 MB of VRAM stay in use after a long chat turn. Answers are not affected.
- PDF files cannot be read. `tool_choice: "required"` and JSON-schema output are not supported.

**What would widen support** (ideas, not promises): Linux support; constrained decoding for structured output; tests
with common MCP servers and clients.

## Documentation

| Document | Contents |
|---|---|
| [docs/INSTALL.md](docs/INSTALL.md) | step-by-step installation, daily use, updating, uninstalling |
| [docs/USAGE.md](docs/USAGE.md) | the chat page, tools, jobs, the agent mode, privacy; commands and every option |
| [docs/API.md](docs/API.md) | the routes of the server and the fields of a request |
| [docs/CLIENTS.md](docs/CLIENTS.md) | settings for Open WebUI and OpenCode, and what any other program needs |
| [docs/SECURITY-MODEL.md](docs/SECURITY-MODEL.md) | what is protected, what is not, what is stored on your disk |
| [docs/PERFORMANCE.md](docs/PERFORMANCE.md) | every measurement with its conditions, and how to repeat it |
| [docs/HOW-IT-WORKS.md](docs/HOW-IT-WORKS.md) | how a token is made, where experts are kept, how long prompts are read, the code layout |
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
