# ChonkStream

**Run Mistral 5 Nano, a model of 95 billion parameters, on one 16 GB NVIDIA card and 32 GB of RAM: 120 tokens/s on an
RTX 5070 Ti, on Windows 11** ([what that speed needs](#what-120-tokenss-needs)).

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
| Speed on the test PC, four short prompts (1.4.0) | 106.81 tokens/s | 118.24 tokens/s |
| How | the command above | `install.ps1 -FastFiles`, on any later day; about 17 minutes there |

The answers are the same with and without these files. They only change how fast the engine finds what it needs.
Each speed is the median of 8 runs with 20 GiB of RAM for the experts. The small start was not measured with later versions.

### What 120 tokens/s needs

120.4 tokens/s is the speed of version 1.6.0 in three coding tasks with 10,099 to 13,017 tokens of this project's own source, over the first
8,192 tokens of the answer, all of them thinking. The first token came after 6.7 s; with this waiting it is 110.5 tokens/s. Behind 128K tokens
it was 113.1, behind 256K 107.1 ([Benchmarks](#benchmarks)). It needs:

- **about 23 GiB of the 32 GB of RAM free at the start.** No option is needed: the engine then takes 19.9 GiB for the experts. With less it is
  slower;
- **a processor with AVX-512, both faster files and an NVMe SSD**;
- **a graphics card that little else uses.**

How much each is worth was measured with 1.4.0 and four short prompts, where it gave 118.24 tokens/s with 20 GiB: 108.16 with 17 GiB, 109.99
with the kernel for processors without AVX-512 (forced on the same processor; no other has been tried), 106.81 without the faster files.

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

**New in 1.6.0:** *Calculate with Python*, off by default: the model may write small programs for a question and run them in the
sandbox. You allow each one, or all of one chat. Answers in the chat page have no length limit unless you set one. The repairs since 1.5.0
are in it too. The same request gives the same tokens as with 1.5.0. The benchmarks are new: real tasks, long prompts and long
answers. Read [before you update](CHANGELOG.md#before-you-update-to-160).

**New in 1.5.0:** a new chat page ([where things are now](docs/USAGE.md#new-page-where-things-are-now)); about 75 GB of free disk
space is enough to begin; other chat programs are refused less often, and a short request of theirs no longer makes the engine read
your long chat again. A stop of the engine on long prompts is repaired. The same request with the same limit gives the same tokens as
with 1.4.0. Read [before you update](CHANGELOG.md#before-you-update-to-150); the rest is in the [CHANGELOG](CHANGELOG.md).

[Benchmarks](#benchmarks) · [Requirements](#requirements) · [Using it](#using-it) · [Architecture](#architecture) ·
[Correctness](#correctness) · [Limitations](#limitations) · [Security](docs/SECURITY-MODEL.md) · [All documents](#documentation)

## Benchmarks

<!-- BENCH:START -->

**What a user gets** with version 1.6.0, default settings and [both faster files](#how-much-disk), without statistics learnt before:

| Work | Prompt, tokens | First token | Generation | With the waiting |
|---|---|---|---|---|
| **Coding**: three tasks with their files, 9 runs of 8,192 tokens, all thinking | 10,099 to 13,017 | 6.7 s | **120.4 tokens/s** (115.1 to 122.8) | 110.5 |
| Chats, English and French, 6 questions each | 62 to 18,854 | 0.4 to 1.1 s | 129.8 and 120.6 | 127.0 and 118.2 |
| An agent with tools, two projects | 772 to 55,554 | 2.8 and 2.7 s, then 0.1 to 7.5 s | 114.6 and 119.1 | 100.2 and 102.3 |
| Questions about a manual | 56,190 to 66,715 | 27.2 s, then 0.6 to 3.6 s | 114.0 | 91.7 |

| Tokens in front of the answer | 4K | 16K | 64K | 128K | 256K | 512K (one run) |
|---|---|---|---|---|---|---|
| First token | 4.0 s | 8.5 s | 32.1 s | 63.1 s | 122.6 s | 252.1 s |
| Tokens/s over an answer of 4,096 tokens (512K: 2,048) | 118.1 | 117.8 | 114.9 | 113.1 | 107.1 | 89.7 |

**Read these with it:**

- **It is mostly the speed of thinking.** All nine coding answers were cut at 8,192 tokens, after 73 s, still thinking; so were all answers
  of the second table and 11 of the 12 agent requests, at their limits. The time to a finished coding answer was not measured.
- **An answer begins slower:** 75.6 tokens/s over the first 225 to 253 tokens in coding, 80 to 91 over 256 tokens behind 4K to 128K tokens.
- **The three coding tasks are this project's own source files.** Other work can be faster or slower.
- **After an installation** the first long prompt also compiles GPU programs: 16.3 s to the first token instead of 7.0 s, once.

**Measured on** 25 December 2026, once, by rules written before: RTX 5070 Ti 16 GB, Ryzen 7 9800X3D (8 cores,
AVX-512), 32 GB DDR5-6000, Sandisk PC SN5100S 1 TB NVMe SSD, Windows 11; 23.2 to 23.5 GiB of RAM available, little else running. [All conditions, charts and runs](docs/PERFORMANCE.md#real-use-version-160).

**Settings, same coding tasks:** the experimental [speculative head](docs/USAGE.md#the-speculative-head) gives +10.5 % (133.7 tokens/s),
learnt statistics +0.6 %.

**Four short prompts**, the figure of the earlier versions: **122.18 tokens/s** (1.5.0: 122.40, 1.4.0: 118.24). Prompts of 77 to 132 tokens,
256 generated tokens, 20 GiB for the experts, statistics taught with these same prompts, median of 8 runs. It compares versions; a new user
does not get it. [By version](docs/PERFORMANCE.md#generation).

**Quality.** The default FP8 attention cache against fp32, over 8,191 positions each of prose and code: the same first choice at 98.36 % and
98.29 %, mean KL divergence 0.0019 for both, perplexity 5.2263 to 5.2253 and 5.2219 to 5.2263. This compares the engine with itself, not with
the vendor's program ([what is exact and what is not](docs/CORRECTNESS.md)).

<!-- BENCH:END -->

### Routing statistics come with the engine

A file of 2 MB, made from recordings of the model at work, tells which experts texts of many kinds use. The speeds above include
it. It changes no token. The texts of the new benchmarks were written after it was made. Most of the four short prompts were known
before; none of them is among its texts. `--topics off` turns it off ([what it is and what it was made from](docs/PERFORMANCE.md#the-library-of-routings)).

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
- **Not measured since 1.4.0:** 17 GiB, the small start, the AVX2 kernel, a million tokens; not since 1.3.0 or earlier: 21.5, 12 and 6
  GiB. Never measured: the time to a finished coding answer, how well the model uses tools, works in the agent mode on
  real projects, reads large tables or answers about images, and whether its own programs make its answers
  better.
- **Much of 1.2.0 to 1.6.0 was tested only lightly**: once, on one PC. No published MCP server and no third-party chat
  client was tried, the lock for other computers was never tried between two real ones, and nobody outside the project
  reviewed the security ([the list](docs/CORRECTNESS.md#what-160-tested-only-lightly)).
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
