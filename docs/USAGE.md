# Using ChonkStream (nc.exe)

How to use ChonkStream once it is installed: the commands and options of `nc.exe`, memory, long contexts, the chat
page, tools, MCP servers, jobs, privacy, and the local server. Installation is in [INSTALL.md](INSTALL.md). The routes
and fields of the server are in [API.md](API.md), what protects you in [SECURITY-MODEL.md](SECURITY-MODEL.md), and why
the engine behaves as it does in [HOW-IT-WORKS.md](HOW-IT-WORKS.md).

Paths are examples: `C:\nc` for the code, `D:\models\nano` for the weights.

## Contents

The engine:

- [Two ways to start](#two-ways-to-start)
- [Commands](#commands)
- [A first answer](#a-first-answer)
- [Interactive chat](#interactive-chat)
- [The options that matter](#the-options-that-matter)
- [A configuration file](#a-configuration-file)
- [The data folder](#the-data-folder)
- [Choosing how much RAM the experts get](#choosing-how-much-ram-the-experts-get)
- [Using all the memory](#using-all-the-memory)
- [Long contexts](#long-contexts)
- [The speculative head](#the-speculative-head)
- [Sessions](#sessions)
- [Sampling and reproducibility](#sampling-and-reproducibility)
- [The run report](#the-run-report)
- [Other commands](#other-commands)

The chat page and what it can do:

- [The chat page](#the-chat-page)
  - [New page: where things are now](#new-page-where-things-are-now)
- [Tools](#tools)
- [MCP servers](#mcp-servers)
- [Questions about a large folder](#questions-about-a-large-folder)
- [Recorded runs and jobs](#recorded-runs-and-jobs)
- [Agent mode](#agent-mode)
- [Privacy: incognito, forgetting, retention](#privacy-incognito-forgetting-retention)

The server:

- [The local server](#the-local-server)
- [Use the model from another MCP client](#use-the-model-from-another-mcp-client)
- [The Python package and the internals API](#the-python-package-and-the-internals-api)
- [Game mode](#game-mode)
- [GPU status, sleep, a lost GPU](#gpu-status-sleep-a-lost-gpu)
- [The notification-area icon](#the-notification-area-icon)

Reference:

- [All other options](#all-other-options)

## Two ways to start

- **`start.bat`** (which runs `start.ps1` with the execution policy bypassed for that call) remembers the model
  folder, builds the engine if needed (`build.ps1 nc`, then `tools\make_dist.ps1` into `dist\`), runs the doctor's
  quick checks, starts `nc serve --page web\chat.html` (the engine serves the chat page itself), opens the page, and
  passes a few options through (`-RamGB`, `-ExpertFile`, `-ExpertFile2`, `-Port`, `-Console`, `-UsageFile`, any other
  engine option with `-EngineArgs '...'`, and a profile of [the configuration file](#a-configuration-file) with
  `-Profile NAME`). When it passes the first expert file by its path, it also passes `--expfile2 auto` (the engine
  would otherwise turn the second file off), and a second file outside its default place through `NC_EXPFILE2`, set
  for the engine only; an `--expfile` or `--expfile2` in `-EngineArgs` wins. `.\start.bat -PrintOnly` prints the exact
  `nc.exe` command lines it would run; `.\start.bat -SelfTest` starts the engine, sends one short request and one
  cancelled request, and stops. Its options are listed in [INSTALL.md, Daily use](INSTALL.md#daily-use).
- **`nc.exe` directly**, as described below, for everything else. `dist\` is self-contained (`nc.exe`, the sandbox
  helper `nc-sandbox.exe` and the two NVRTC DLLs); `build\nc.exe` works too from a PowerShell where `env.ps1` was
  loaded.

Building by hand ([INSTALL.md, step 4](INSTALL.md#step-4-build-the-engine) has the commands): `& .\build.ps1 nc`
compiles each source once into `build\obj` and later recompiles only what changed; `-Jobs N` runs N compilations at a
time (default 2); `& .\build.ps1 list` shows every target. `& tools\make_dist.ps1` copies `nc.exe`, `nc-sandbox.exe`,
`nvrtc64_120_0.dll` and `nvrtc-builtins64_129.dll` into `dist\`, which then needs no toolchain.

Every command that loads the model needs its folder: `--ckpt DIR`, or `$env:NC_CKPT`. Each new PowerShell window
starts without it; without either the engine stops with "no checkpoint directory". An unknown option stops the
program and prints the usage text.

## Commands

```text
nc <command> [options]
```

| Command | Purpose |
|---|---|
| `nc run` | one answer to `--prompt` or `--prompt-file`; without a prompt, the interactive chat |
| `nc serve` | local HTTP server with an OpenAI-style chat API and a chat page |
| `nc mcp` | an MCP server that lets another program use a running `nc serve` ([below](#use-the-model-from-another-mcp-client)) |
| `nc config` | shows the options in effect and where each comes from ([below](#a-configuration-file)) |
| `nc bench` | fixed prompt, greedy decoding, timing statistics only |
| `nc abbench` | paired timing of several option sets on one loaded engine ([Other commands](#other-commands)) |
| `nc check` | validation against a dump of the numpy reference model ([CORRECTNESS.md](CORRECTNESS.md)) |
| `nc tokens` | prints the token ids of a formatted prompt |
| `nc logits` | teacher-forced logits of a token sequence, as a raw float32 file |
| `nc score` | teacher-forced scoring of a token sequence, as an `.npz` file |
| `nc usage` | builds or extends a usage file from recorded routing |
| `nc topics` | makes a library of expert routings from recorded routing ([Other commands](#other-commands)) |
| `nc newkey` | prints a new key for a server that is open [to other computers](#use-the-engine-from-another-computer). It loads nothing |
| `nc version`, `nc --version` | prints the version and the commit of the build |
| `nc help` | prints every option |

## A first answer

```powershell
dist\nc.exe run --prompt "Explain in three sentences what a mixture-of-experts model is." --effort low
```

What you should see:

1. Start-up: the dense weights are loaded into VRAM and the GPU kernels compiled, then the RAM arena is pinned and
   filled, and one warm-up token is computed. On the development machine this took 16.0 s with a 21 GiB arena and 16.1
   s at default settings (medians of the 1.0.1 benchmark runs, from process start to the end of the warm-up); 1.3.0 was
   ready after about 14 s with 17 GiB. The first start after an update takes some seconds more. A line
   starting with `tiers:` reports how many experts went to VRAM, to the RAM arena and to the SSD, and how much RAM was
   available; a line starting with `cpu experts` names the CPU kernel in use (`AVX-512` or `AVX2`) and says how many
   expert threads run and where. Without an expert file the log says `expert file: none found` and the checkpoint is
   read instead.
2. The answer, printed as it is generated. The model reasons first; its reasoning is hidden and counted
   (`(N reasoning tokens hidden; --show-thinking prints them)`). `--effort low` asks for shorter reasoning.
3. Statistics: prompt and generated token counts, `prefill: ... tokens/s; generation: ... tokens/s`, the
   distribution of the time between generated tokens, SSD misses per token, a time breakdown per engine step, and
   the state of the tiers and of the attention cache. What each timing figure covers:
   [PERFORMANCE.md](PERFORMANCE.md#what-the-figures-measure).

`--max-tokens` (default 512) counts reasoning and answer together: if the answer stops in the middle, raise it. The
first conversations are slower than later ones (no usage file yet; see
[PERFORMANCE.md](PERFORMANCE.md#what-makes-the-numbers-vary)). Keep `usage.bin`; deleting it returns the engine to a
cold start.

## Interactive chat

```powershell
dist\nc.exe run
```

The model loads once, then shows a `>` prompt.

| Command | Effect |
|---|---|
| `/reset` | start a new conversation |
| `/save [FILE]` | save the conversation to FILE, or to the `--save-session` file the chat was started with |
| `/load FILE` | replace the conversation with a saved one; it must use the same cache format (`--kv`) as the running chat |
| `/exit` | quit (an empty line, or the end of input, also quits) |

For a long message, pass a text file with `--prompt-file FILE`. **Save it as UTF-8** (Notepad's default; in
PowerShell `Set-Content question.txt -Encoding UTF8 -Value '...'`). Do not create it with `>` or `Out-File` in
Windows PowerShell 5.1: they write UTF-16, which the engine reads as garbage without an error.

## The options that matter

| Option | Default | Meaning |
|---|---|---|
| `--prompt TEXT`, `--prompt-file FILE` | none (chat) | the user message; a prompt file must be UTF-8 |
| `--system TEXT` | none | system prompt |
| `--effort low\|high\|max` | `high` | the model's reasoning effort |
| `--show-thinking` | off | print the reasoning as well as the answer |
| `--max-tokens N` | 512 (`run`); `serve`: 32,768, at most half of `--ctx`, for a request that gives none | generated tokens at most, reasoning included |
| `--temp T` | 1.0 | sampling temperature; 0 = greedy |
| `--min-p P` | 0.005 | drops tokens whose probability is below P times that of the best one |
| `--top-p P`, `--top-k K` | 1.0, 0 (off) | nucleus and top-K filters |
| `--seed S` | from the clock | give one to reproduce a run |
| `--ctx N` | 262144 | context window, in tokens, up to 1,048,576. What a larger window costs: [Long contexts](#long-contexts) |
| `--ram-gb X` | available RAM minus `--reserve-gb` | size of the RAM arena, in GiB ([Using all the memory](#using-all-the-memory)) |
| `--reserve-gb X` | 3 | RAM, in GiB, left to the rest of the system when the arena is sized automatically |
| `--vram-gb X` | what the dense weights leave free | VRAM for experts (the slab), in GB |
| `--vram-reserve-mb X` | 1024 | VRAM left to the desktop and other programs, by the budget Windows gives the engine; lower it only as described in [Using all the memory](#using-all-the-memory) |
| `--vram-floor-mb auto\|N` | `auto` | the expert slab uses the card up to N MB of physically free VRAM (at least 512) and gives slots back when another program needs them; 0 = off. `auto`: 512, or the reserve if that is larger, when `--vram-reserve-mb` is given below 1024; else off |
| `--usage FILE` | `usage.bin` next to `nc.exe` | usage statistics, read at start-up and written back |
| `--threads N` | usable physical cores minus one (7 on an 8-core CPU) | CPU expert threads, the engine thread included. More threads than usable logical CPUs are accepted without a warning and are much slower |
| `--thread-placement on\|off` | `on` | `on`: cores taken from the process affinity mask, the first left to the system, the engine thread on the last, the other threads between. `off`: the earlier fixed placement (engine thread on logical CPU 0) |
| `--expfile auto\|v1\|off\|PATH` | `auto` | where misses are read from: `auto` = `%NC_EXPFILE%` if set, else `data\experts.ncx` in the parent folder of `nc.exe`'s folder, else in `nc.exe`'s folder; `v1` = the same file without compact records (the 1.0.1 arena exactly); `off` = the checkpoint only |
| `--expfile2 auto\|off\|PATH` | `auto` with `--expfile auto`, else `off` | the second expert file, whose [compact records](HOW-IT-WORKS.md#compact-expert-records) fill the RAM arena: `auto` = `%NC_EXPFILE2%` if set (a path, or `off`), else `data\experts2.ncx` found like the first file. Used with at least 3 CPU expert threads (any number with the AVX2 kernel) and `--rank-sum on`; otherwise, or when the file is refused, one line says why and the arena holds full records |
| `--kernel-cache auto\|driver\|DIR` | `auto` (or `%NC_KERNEL_CACHE%`) | where the compiled GPU kernels are kept: `auto` = `kernel-cache\` next to `nc.exe`, else `ChonkStream\kernel-cache` in the local application-data folder of the Windows account; `driver` = the NVIDIA driver's folder shared by every CUDA program. A `CUDA_CACHE_PATH` set in the environment is left as it is ([why](HOW-IT-WORKS.md#compiled-kernels-and-the-kernel-cache)) |
| `--save-session FILE`, `--load-session FILE` | none | see [Sessions](#sessions) |
| `--json FILE` | none | write a machine-readable report of the run (one-shot runs) |
| `--quiet` | off | no load log |

The remaining options are under [All other options](#all-other-options). `nc help` prints the same list.

### Switches of the token path

Each of these changes how the work is scheduled or stored, never a result: with any of them on or off, the
generated tokens and the logits are the same. The defaults are the fastest measured setting, except for
[`--mtp-spec`](#the-speculative-head), which is experimental and off; the switches exist to compare and to fall back.

| Option | Default | Meaning |
|---|---|---|
| `--draft-head on\|off` | `on` | [draft head](HOW-IT-WORKS.md#the-draft-head) (1.2.0): a 1-bit copy of the output matrix proposes each token, and the certified head checks four at a time before they are shown. It takes about 165 MB of VRAM. Text appears in groups of up to four tokens |
| `--lookup N` | 0 | [lookup drafts](HOW-IT-WORKS.md#lookup-drafts) (1.2.0; `nc run` and `nc abbench`): N tokens (up to 3) that followed an earlier occurrence of the last `--lookup-min` tokens (6) are computed in the same pass. Try 3 when the answer copies much of the prompt, such as the edit of a given program. It takes 32 MB of VRAM per token, and the draft head is not used with it |
| `--gpu-ahead N` | 21 | [weights read ahead](HOW-IT-WORKS.md#weights-read-ahead-on-the-gpu) into the GPU's L2 cache (1.2.0): the sum of 1 (the gate that waits for the CPU), 2 (the kernel behind the experts), 4 (the copy of the router's output), 8 (the linear-attention step) and 16 (the kernel behind the mixer). 0: off |
| `--gpu-reader MB` | 24 | MB of the next mixer matrix, 0 to 40, that a kernel of its own [reads into the GPU's L2 cache](HOW-IT-WORKS.md#weights-read-ahead-on-the-gpu) beside the short kernels of a layer. It replaces 1 and 4 of `--gpu-ahead` where kernels go out as graphs (`--graphs on`). 0: off |
| `--host-trim on\|off` | `on` | less work on the engine thread (1.2.0): exact routing keys only for the experts that can be chosen |
| `--warm on\|off` | `on` | while the CPU threads wait for the next block they read the experts that the routing prediction and `--warm-guess` expect there from RAM into the processor caches |
| `--warm-guess N` | 6 | the N experts, 0 to 10, that the next block will [most likely use](HOW-IT-WORKS.md#fewer-bytes-per-token), guessed on the processor from the routing of this one, for `--warm on`. Twice as many in a step of two tokens (`--mtp-spec on`). Needs the map below. 0: off |
| `--route-map auto\|off\|PATH` | `auto` | the map of that guess, 23 MB of RAM. `auto`: `experts-guess.bin` beside `nc.exe` (part of the release ZIP), else in `assets\` or `data\` of the project folder. For a map of your own give its path. A damaged file is reported and not used |
| `--bell on\|off` | `on` | [doorbell with queue-ahead](HOW-IT-WORKS.md#the-doorbell-with-queue-ahead): the GPU work after a layer's CPU experts is queued before they finish, behind a gate the host opens with one store. `off`: 1.0.1's order |
| `--bell-limit-us N` | 4000 | longest wait of one gate, in microseconds of GPU time; then the kernels behind it do nothing and are queued again |
| `--bell-sleep-ns N` | 0 | GPU sleep between two polls of the doorbell |
| `--bell-submit one\|two` | `one` | the GPU experts and the gated kernels in one submission, or two |
| `--bell-blocks all\|nomiss\|miss` | `all` | measurement: which layers with CPU work take the doorbell, by SSD reads |
| `--early-cpu on\|off` | `on` | start the CPU experts right after the routing, before the GPU experts are queued (identical results). `off`: they start after the GPU experts are queued, as in 1.0.1 |
| `--early-flush on\|off` | `off` | submit a layer's routed sum and the kernels after it as soon as the CPU rows are written (the doorbell supersedes it) |
| `--gap-probe on\|off` | `off` | measurement: GPU idle time around the kernels after the CPU experts, printed with the time breakdown |
| `--ffn1 on\|off` | `on` | [dense feed-forward layers and shared experts](HOW-IT-WORKS.md#dense-feed-forward-layers-by-columns) with their second matrix stored by columns, of which only the needed ones are read. `off`: by rows, all of it |
| `--ffn-cols on\|off` | `on` | these layers in two launches; the second reads each needed column once for all rows. Same values. `off`: one launch, as in 1.3.0 |
| `--head2 on\|off` | `on` (with `--pack12 on`) | [two-pass output head](HOW-IT-WORKS.md#the-two-pass-output-head). `off`: one full pass |
| `--head2-verify` | off | run the full pass after every two-pass step and stop unless both agree (slower; a check) |
| `--expfile2-verify` | off | check the checksum of every compact record read (a diagnostic) |
| `--expfile2-spot N` | 6 | compact records checked at start-up, besides the first and the last |

## A configuration file

`nc` reads `nc.toml` from the folder of `nc.exe` when the file exists (from the project folder when `nc.exe` runs from
`build\`). Without it nothing changes. `--config FILE` names another file, `--config off` reads none.

```toml
default-profile = "daily"        # optional; --profile NAME picks another one
ram-gb = 12                      # top level: every command

[serve]                          # nc serve only (also [run], [bench])
port = 8090

[profile.daily]
ram-gb = 17
quiet = true                     # a switch takes true or false

[profile.daily.serve]
game-mode = "auto"
```

- The keys are the long option names without `--`. An unknown key is an error that names the line. `config`,
  `profile`, `help` and `version` cannot be set in the file.
- The command line wins, then `[profile.NAME.serve]`, `[profile.NAME]`, `[serve]`, the top level, and the built-in
  default.
- Values are strings (`"..."` with escapes, `'...'` as they are), numbers, `true` / `false`, and one-line arrays of
  strings. Multi-line values, dates, inline tables and dotted keys are not supported.
- Relative paths are relative to the working directory, as on the command line.
- `start.ps1` always passes `--host`, `--port`, `--page`, `--quit-on-stdin` and `--ckpt` itself, so these keys have no
  effect under it.

`nc config [show] [serve|run|bench]` prints the file and profile in use, every option that is set with where it comes
from, and the data folders. It loads no model.

## The data folder

`nc serve` keeps everything in one folder, which these documents call `<data>`. It is `data` next to `nc.exe`, so
`dist\data` in an installed copy, or the folder of `--data-dir DIR`. (When `nc.exe` runs from `build\`, it is `data`
in the project folder.) Chats and projects are in `<data>\workspace`. `--workspace-dir DIR` puts them elsewhere, and
`--workspace-dir off` turns the store off, so that the page keeps its chats in the browser.

**Nothing in it is encrypted.** What is stored where, and what is on by default:
[SECURITY-MODEL.md](SECURITY-MODEL.md#what-is-stored-on-your-disk).

## Choosing how much RAM the experts get

By default the engine pins **the RAM available at start-up minus 3 GiB** (on a quiet 32 GB machine, about 21 GiB:
20.55 to 21.10 GiB in the 1.1.0 benchmark, with 23.80 to 24.29 GiB free; 1.0.1: 21.06 to 21.52 GiB with 24.34 to
24.86 GiB free; 1.3.0: 21.19 to 21.31 GiB with 24.43 to 24.55 GiB free). More arena means fewer misses and faster
generation; the price is that the rest of the system runs with about 3 GB of free RAM while the engine runs (2.8 to
3.0 GB measured during generation with version 1.0, against about 6 GB with a 17 GiB arena). Measured speeds per arena
size: [PERFORMANCE.md](PERFORMANCE.md#ram-given-to-the-experts).

- **Close large programs before starting.** Available RAM and free VRAM are measured once, at start-up; a browser
  opened afterwards takes its memory from the 3 GB margin, not from the engine.
- **To keep RAM for something else**, give the engine less with `--ram-gb`, or keep more with `--reserve-gb`.
- **A larger arena than the default** (`--ram-gb`, or `--reserve-gb` below 3) also needs the RAM of the ingestion
  pass of long prompts: the pass runs only when at least `--ingest-keep-gb` (1.5 GB) stays available after the 0.7
  to 0.9 GB it plans, so leave about 2.5 GB available beyond the arena, or long prompts are fed token by token
  ([Long contexts](#long-contexts)).
- **If the arena cannot be pinned** (not enough free physical memory), the engine reduces it and says so, or stops
  with a message giving the largest `--ram-gb` that would work now. `--no-lock` uses a pageable arena instead; the
  run is then reported as degraded and can be much slower.

## Using all the memory

On a 32 GB machine with nothing else running, the maximum configuration is:

```powershell
dist\nc.exe run --ram-gb 20 --vram-reserve-mb 256                 # or serve, with the same options
.\start.bat -RamGB 20 -EngineArgs '--vram-reserve-mb 256'           # the same through start.bat
```

In real coding tasks it gave 123.8 tokens/s with 1.6.0, against 120.4 with default settings (+2.3 % on the same answers;
[PERFORMANCE.md](PERFORMANCE.md#settings)). That is little, because 23.3 GiB or more of RAM were free: the default arena was then 19.9 GiB,
as large as this one. With the four short prompts of the earlier versions it gives 122.18 tokens/s (1.5.0: 122.40;
[conditions](PERFORMANCE.md#generation)). **The default speed depends on the RAM that is free at the start; with less it is lower.** At the same arena the VRAM makes the difference:
with a reserve below 1024 the experts also fill what is physically free on the card
([`--vram-floor-mb`](#the-options-that-matter); prompt `code` at 17 GiB with 1.3.0: 87.59 tokens/s against 84.12).
`-EngineArgs` passes any engine options to `start.ps1`'s engine command, split at spaces (no quoted paths).

- **`--ram-gb 20`** fixes the arena instead of letting the engine take the available RAM minus 3 GiB. Close everything
  first: this setting needs about 23.5 GiB available at the start. With less, the engine reduces the arena or
  stops with the largest `--ram-gb` that would work; use the default instead.
- **`--ram-gb 21.5`** gave 108.19 tokens/s with 1.3.0, and 114.99 with the [speculative head](#the-speculative-head) (2 runs
  per prompt, 24.4 GiB available at the start). It is a tight setting: about 2.5 GiB of RAM stay free for everything else,
  and no long prompt was tried with it. 1.1.0 gained 1 token/s at 21 GiB (80.65 against 79.60).
- **Above 21 GiB** generation gained a little more with 1.0.1 (prompt `code`: 68.99 tokens/s at 22 GiB against 67.42
  at 21 GiB, and 69.81 at 22.5 GiB; 1.1.0 gave 75.43 at 21 GiB and was not measured above), but long prompts can no
  longer count on the full-size reader of the ingestion pass. With 1.0.1 at 22 GiB a 4,113-token prompt still went
  through the pass with 1.94 GB of RAM left at the lowest; with a little less free RAM, or a longer prompt, 1.1.0
  falls back to a [smaller reader](HOW-IT-WORKS.md#the-graded-ingestion-reader), and when even the smallest does not
  fit the prompt is fed token by token, about ten times slower
  ([TROUBLESHOOTING.md](TROUBLESHOOTING.md#while-it-runs)). Longer prompts at 22 GiB were not tried.
- **`--vram-reserve-mb 256`** leaves 256 MB of VRAM to the rest of the system instead of 1 GB, by the budget of
  Windows; with `--vram-floor-mb auto` the experts then fill the card up to 512 MB of physically free memory. The
  graphics card also drives the display: lower the reserve only when the engine is the only program using the GPU (no
  game, video editing or playback, other AI tools; browsers use VRAM too) and the display stays stable. On the test
  machine, whose card drives the desktop, no display or driver event occurred in any run at 256 MB, up to the last
  checks of 1.3.0; the smallest free VRAM seen while it generated was 465 MiB with 1.3.0 (0.27 to 0.36 GB before). The
  reserve alone was worth 1.76 tokens/s (prompt `code` at 21 GiB, single runs on version 1.0: 64.35 at 1024 MB, 65.22
  at 512, 66.11 at 256); below 256 MB nothing more was gained (22 GiB: 67.38 at 256, 67.43 at 192, 67.29 at 128). Go
  back to the default at the first flicker or "display driver stopped responding" message, and keep it on a machine
  where other programs may take VRAM while the engine runs: during development, filling the VRAM from a second program
  once froze the machine.
- **`--ingest-keep-gb X`** (default 1.5, at least 0.5) is the RAM that must stay available while the pass of a long
  prompt runs. At 21 GiB the pass of a 66,066-token prompt kept at least 2.71 GB available, so the default is enough.
  A lower value lets the pass run with an even larger arena but leaves Windows almost no free memory; it was not
  measured.

## Long contexts

The context window is 262,144 tokens by default. `--ctx` accepts up to 1,048,576, the number of positions of the
model's configuration. The attention caches use FP8 by default (`--kv fp8`): 5,184 bytes per token, about 1.3 GiB of
VRAM for 262,144 tokens and 5.1 GiB for 1,048,576. They grow with the conversation and take their VRAM from the expert
slab, so a long conversation runs slower than a short one. The slab grows back at the next conversation (`/reset`).
Measured effect: [PERFORMANCE.md](PERFORMANCE.md#context-length).

**A very long document** is best read once and kept:

```powershell
dist\nc.exe run --ctx 1048576 --prompt-file long.txt --max-tokens 0 --save-session long.ses     # reads only
dist\nc.exe run --ctx 1048576 --load-session long.ses --prompt "What does chapter 3 conclude?" --max-tokens 1000
```

- Give `--ctx` to every process, also to the one that loads the session. The prompt and the answer together must fit.
  In the chat page, use the [library](#the-chat-page) instead of session files.
- A session file takes about 5,190 bytes per token: 5.45 GB at a million tokens.
- The window does not change the RAM that the engine needs. With `--kv fp32` a million tokens do not fit on a 16 GB
  card.
- **A very long prompt leaves little RAM free.** While a million tokens were read with `--ram-gb 20`, 2.9 GB were
  available at the lowest with 1.3.0, and 0.42 GB of VRAM. More than 24 GiB were free before that start. With `--ram-gb 17` more
  is left: 5.3 GB with 1.4.0 and 23.4 GiB free before the start, 2.4 GB with 1.3.0 and 21.3 GiB free. Start nothing heavy meanwhile, and give the experts less RAM when other programs
  must run.
- **This was tried lightly**: one run for each window size, each with one question about five planted facts, all
  answered correctly ([PERFORMANCE.md](PERFORMANCE.md#contexts-beyond-262144-tokens)). 1.3.0 read the longest one again,
  once with 17 GiB and once with 20, and 1.4.0 once with 17.

Long prompts are ingested by the layer-major pass ([HOW-IT-WORKS.md](HOW-IT-WORKS.md#prompt-ingestion)): with the
default `--ingest auto`, a prompt whose part before its last token has at least 150 tokens goes through it.

| Option | Default | Meaning |
|---|---|---|
| `--ingest auto\|pass\|steps` | `auto` for `run`, chat turns, `bench` and `serve`; `steps` for `check` and `logits` | `auto`: the pass from `--ingest-min` tokens, token by token below; `pass`: always; `steps`: never (token by token, the path of generation itself) |
| `--ingest-min N` | 150 | threshold of `auto` |
| `--ingest-segment N` | 0 (automatic: one segment up to `--ingest-seg-max`, 65,536 tokens, else equal segments) | tokens per segment of the pass |
| `--gemm-order seq\|mv` | `mv` | accumulation order of the pass's dense products: `mv` is the token engine's order, far closer to token steps; `seq` was 5 to 6 % faster at 4K |
| `--ingest-sets 1\|2` | 1 | sets of expert slots of the pass |
| `--ingest-source tiers\|vram\|ssd` | `tiers` | where the pass takes the experts: the VRAM slab in place, the RAM arena (converted) and the SSD; `vram`: slab and SSD; `ssd`: every expert from the SSD |
| `--ingest-threads N` | 3 | RAM records converted in parallel |
| `--ingest-keep-gb X` | 1.5 | GB of RAM that must stay available while the pass runs, after the host memory it plans (0.7 to 0.9 GB with the default reader); at least 0.5. With less, smaller readers are tried (below); when none fits, the prompt is fed token by token and a warning says so |
| `--ingest-budget graded\|fixed` | `graded` | `graded`: when the default SSD reader of the pass (16 reads in flight x 48 buffers x 4 records) does not leave `--ingest-keep-gb` available, the readers 16 x 32 x 4, 8 x 12 x 4 and 4 x 8 x 2 are tried before the prompt is fed token by token ([details](HOW-IT-WORKS.md#the-graded-ingestion-reader)); `fixed`: the default reader or none, as in 1.0.1 |
| `--ingest-io I,B,R` | none | fixes the pass's SSD reader (reads in flight, buffers, records per buffer; a fourth number: buffers filled from RAM at a time); never changed by `graded` |
| `--ingest-ahead S[,F[,R[,N[,P]]]]` | `0.6,8192,150,24,8192` | experts the pass reads before their block is routed: all those of the next block when a block needed at least the share `S` of its own (from 1,024 tokens on; the first block from `F` tokens on); otherwise, from `R` tokens on (0: never), those in RAM and the `N` most used of the SSD. Below `P` tokens the router of the next block runs early and says which come first. Time only |
| `--ingest-park auto\|off\|all` | `auto` | when the attention caches of a very long context leave no room for large segments, some of them wait in RAM during the pass and take turns on the GPU. Same results. `all` parks every cache at any length, for tests |
| `--ingest-long-reserve-mb N` | 0 (off) | VRAM kept free during the pass when the wanted segment does not fit with `--vram-reserve-mb`; at least 256. With parked caches it brings nothing measurable |
| `--ingest-vacate drop\|ram` | `drop` | the experts whose VRAM slots the pass borrows are left to the SSD (1.2.0), or move into the RAM arena first as in 1.1.0 |
| `--ingest-refill-ssd N` | `-1` | in that one go: at most `N` experts from the SSD, the next most used ones from RAM take the other slots; `-1`: a third of the slots |
| `--ingest-retain N\|off` | `1` | prompts of at least `N` tokens: the experts that lost their VRAM slot to the pass are kept in RAM when the pass reads them from the SSD, over colder ones it is done with. Placement only |
| `--ingest-refill after\|before\|spread` | `after` | when those slots are filled again: in one go behind the first token (1.2.0), before it as in 1.1.0, or a few for each token |
| `--ingest-heat auto\|legacy\|exact\|mix` | `auto` | how the prompt's routing counts in the expert placement used after the pass: `legacy` as in 1.0.1; `exact` the decay that token steps would give; `mix` = `exact` blended with the prompt's flat counts; `auto` = `mix` after long prompts, `legacy` after shorter ones. The generated tokens do not depend on it |
| `--ingest-heat-tokens N` | 16384; 0 with an arena below 19 GiB | the prompt length from which `auto` uses `mix` |
| `--ingest-heat-alpha X` | 0.75 | the blend of `mix`, in [0, 1] |
| `--ingest-verbose` | off | one line per segment and block |
| `--heat-snapshot FILE` | none | diagnostic: writes the placement and heat before the slab refill of every pass (overwritten each time) |
| `--kv fp32\|fp8` | `fp8` | format of the attention caches |
| `--no-grow` | off | allocate the caches of `--ctx` tokens up front |
| `--kv-reserve N` | 0 | commit the caches of N tokens at every reset: gives a short conversation the VRAM of a long one, for measurements |

`nc check`, `nc logits` and `nc score` feed token by token by default (`nc logits --ingest pass` sends the rows before
`--from` through the pass). The threshold of 150 tokens was chosen during development, from measurements of the pass
against an earlier token path; on the release engine a 1,020-token prompt reaches its first token 3.0 times sooner
through the pass (5.7 s against 16.9 s), and the crossover was not measured again.

- **Memory.** Before it runs, the pass checks that the RAM available, minus the host memory it plans, stays at or
  above `--ingest-keep-gb` (1.5 GB). With the default arena (available RAM minus 3 GB) this holds on a quiet machine
  (measured on the 32 GB machine with 1.0.1: 2.92 to 2.95 GB available before the pass, at least 2.18 GB during it,
  for 4K to 64K prompts).
  When it does not (a larger `--ram-gb`, or programs opened after the engine started), the engine tries the smaller
  readers of `--ingest-budget graded`; the run report's `ingest.io_level` and `ingest.io_inflight`,
  `ingest.io_buffers`, `ingest.io_records` say which one ran. When none fits, the prompt is fed token by
  token, about ten times slower for long prompts (a 64K prompt: about 17 minutes instead of 52 s), and the engine
  prints one line starting with `warning:` that names the remedy: a smaller `--ram-gb`, closing programs, or a lower
  `--ingest-keep-gb`. The run report's `ingest.result` is then `not_run`, and the server's `usage.engine.ingest` too.
- **Cancelling.** The pass checks for cancellation before every block. In the server, a client that disconnects
  during the ingestion cancels it; the conversation state is then reset, so the next request ingests its whole
  prompt again. From the command line, Ctrl+C stops the process.
- **First start after installation or an update.** The GPU kernels are compiled at run time and kept in
  `kernel-cache\` next to `nc.exe` (`--kernel-cache`). The first start after installation, or after an update of the
  engine or of the NVIDIA driver, compiles them: with 1.3.0 it was ready after about 20 s instead of 14, and its first
  4K prompt took about 19 s instead of 4 (one run, `--ram-gb 17`). With `--mtp-spec on` such a start took 33 s. Later
  starts are not affected, whatever folder `nc.exe` is started from (in 1.0.1 every start from a new folder paid it
  again; [details](HOW-IT-WORKS.md#compiled-kernels-and-the-kernel-cache)).
- **Right after a long prompt** the first generated tokens are slower: the pass borrowed the expert slab's VRAM and
  the slab fills again as generation goes on ([PERFORMANCE.md](PERFORMANCE.md#prompt-ingestion)).

## The speculative head

**Experimental, off by default.** The checkpoint contains a small extra block (MTP, multi-token prediction) trained to
guess the token after the next one. With

```powershell
dist\nc.exe run --mtp-spec on                    # also serve, bench and abbench
.\start.bat -EngineArgs '--mtp-spec on'
```

a guess that looks sure enough runs through the model together with the next token. The normal sampler then decides: if
it draws the guessed token, two tokens came out of one step, otherwise the second one is taken back. **The generated
text is exactly the same as without the option**, for every sampling setting.

- **What it gives.** In real coding tasks with 1.6.0: 133.7 against 120.4 tokens/s with default settings (+10.5 % on the same answers), and
  139.1 with `--ram-gb 20 --vram-reserve-mb 256`. With the four short prompts and 20 GiB: 128.21 against 122.40
  tokens/s with 1.5.0, the median (+5 %): code +7 %, mathematics +8 %, the story +7 %, French +1 %. At default settings with 1.4.0: 124.38 against 117.41.
- **With less RAM it is not worth it.** At 17 GiB, with 1.4.0, the median is 108.46 against 108.16, and French is slower (104.22 against
  106.10); at 12 GiB, measured with 1.3.0, it was 77.00 against 76.17, and French and the story were slower.
- **Turn it on from about 20 GiB for the experts.** Below, try it on your own texts.
- **The longest waits**: the 99th percentile of the time between two tokens is 48 ms against 43 at 20 GiB
  ([figures](PERFORMANCE.md#the-speculative-head)).
- **When it helps:** mathematics, code, editing code or text that is quoted back, low temperatures. **When it does not:**
  very open text, or a card short of VRAM: it takes 586 MB, the room of about 190 experts of the main model.
- It pauses by itself on text where the guesses do not pay, and tries again later. The engine starts without it, with a
  message, when the experts would keep less VRAM than it takes.
- It works together with the [draft head](HOW-IT-WORKS.md#the-draft-head). `--lookup` and `--mtp-spec` exclude each other:
  `nc` stops with a message when both are given.
- It is not used, with the same answer as ever, for requests with penalties, `logit_bias`, `logprobs`, `internals`,
  `tool_choice: "none"`, or `min_p` 0 with a temperature, and with `--gpu-sample off`, `--head2-verify`, `--force-ids`,
  `--sched old` and `--route-log`.
- A session saved with it holds up to 21 MB more. It loads with or without the option, but versions up to 1.2.1 refuse
  it. [Game mode](#game-mode) does not give its 586 MB back.
- After a long chat turn about 18 MB of VRAM, the room of 5 or 6 experts, stay in use with it. The answers are not affected.
- The start takes about 1.5 s longer with it: the rows of the output head are grouped, so that a guess reads only a quarter of them.
- **Not tried:** prompts above 66,000 tokens, and long use.

| Option | Default | Meaning |
|---|---|---|
| `--mtp-spec off\|on\|probe` | `off` | `on`: as above. `probe` (`nc run` only): guesses are made and counted, nothing runs ahead |
| `--mtp-experts N` | 256 | experts of the extra block kept in VRAM (at most 512); the others are skipped. 128: about 230 MB less |
| `--mtp-bits 2\|4` | 2 | bits per weight of these experts: 1.8 or 3.3 MB each. Only the guesses depend on it |
| `--mtp-window N` | 32768 | tokens the extra block remembers (0.65 kB each with the FP8 caches) |
| `--mtp-gate X` | 0.5 | confidence a guess needs, 0 to 1 |
| `--mtp-sigma X` | 2 | noise used to measure the confidence, in logits |
| `--mtp-policy auto\|always` | `auto` | `always`: every guess that reaches the gate runs, without pauses (measurement) |
| `--mtp-ahead on\|off` | `on` | a guess is queued on the GPU behind the output head of the step before (measurement) |
| `--mtp-fault N` | 0 | tests: every guess runs, and every N-th one is a wrong token |

`nc run --json` reports the guesses, the right ones and the times under `mtp`, `nc serve` under
[`usage.engine.mtp`](API.md#health-and-live-statistics).

## Sessions

A session file holds the whole state of a conversation: recurrent state, attention caches, token ids, the pending
token, and the sampler's settings and random state. It does not hold the placement of the experts, which never
changes a result.

```powershell
dist\nc.exe run --prompt-file question.txt --save-session work.ses      # answer, then save
dist\nc.exe run --load-session work.ses --prompt "And in one sentence?"   # a new turn, in another process
dist\nc.exe run --load-session work.ses --continue                        # generate on from where it stopped
dist\nc.exe run --load-session work.ses                                   # continue as a chat
```

- `--save-at N` (with `--save-session`) saves when the N-th token has been sampled; the run continues.
- On load, every checksum is verified before the running conversation is touched (`--session-verify on`, the
  default): a damaged file is refused and the conversation stays as it was.
- `--load-session` adopts the file's sampler settings, effort, system prompt and random state unless you give them
  again. `--effort` and `--system` cannot change a loaded conversation (a warning says so). The cache format of the
  file becomes the engine's (the chat's `/load`, by contrast, requires the same format).
- Sizes with FP8 caches: 42.3 MB for 2,044 tokens, 116.7 MB for 16,383 tokens; loading takes a fraction of a second.
  Continuation is exact: see [CORRECTNESS.md](CORRECTNESS.md#reproducibility).
- A session file contains the conversation's token ids, that is its text. Treat it like the conversation itself. The
  file `FILE.json` written next to it names the build.

## Sampling and reproducibility

Defaults: temperature 1.0, min-p 0.005, top-p 1.0, top-k off, seed from the clock. Give `--seed S` to reproduce a
run: with the same binary, prompt, options and seed, the engine generates the same tokens whatever the amount of RAM
and VRAM, the placement of the experts or the order in which SSD reads complete. What this was verified on, and its
limits: [CORRECTNESS.md](CORRECTNESS.md#reproducibility).

Options that change the arithmetic (`--kv`, `--pack12`, `--rank-sum`, `--ingest`) can change the last bits of the
results and therefore, at a near-tie, the generated text. In particular, with the default FP8 attention cache, a
prompt of 150 tokens or more is ingested by the layer-major pass, whose rounding differs from token-by-token feeding:
the generated tokens can differ from those of the token path, both being equally close to an fp32 computation.
`--ingest steps` forces the token path.

## The run report

`nc run --prompt ... --json run.json` (and `nc bench --json`) writes one JSON report:

- three time windows: **load** (process creation to the end of the warm-up), **prefill** (prompt hand-over to the
  logits of the last prompt token) and **generation**, each with wall time, CPU time of the process, CPU time of the
  rest of the machine, and interrupt time;
- tokens per second of prefill and generation (`gen_tps`, [defined here](PERFORMANCE.md#what-the-figures-measure)),
  time to first token, prompt and generated token counts, reasoning tokens, stop reason;
- time per phase of a token, and tier statistics (misses, reads, promotions) per window;
- `config` (the options as given) and `effective` (what the machine gave: arena size, VRAM slots, threads, the expert
  files in use, `compact_arena`, `expfile2_in_use`, the kernel cache folder `kernel_cache_dir`); the two-pass head's
  state is under `head2`;
- `build`: the version, commit, kernel hash and checkpoint identity of the program that ran;
- `ingest`: how the prompt was ingested (`result`: `pass`, `token_steps` for a prompt below the threshold, `not_run`
  when the pass was refused, with the reason in `note`, or `cancelled`), its time and rate, and the smallest RAM
  available during the pass (`ram_avail_min_gb`); for very long prompts also `parked_caches`, `park_copy_s`,
  `park_bytes`, `park_s` and `vram_reserve_mb`;
- `status`: `ok`, or `degraded` with a reason when something made the run slower than its configuration normally is
  (usage file present but ignored, arena not pinned, fewer VRAM slots than asked, expert file present but not in
  use, compact file present but not in use).

## Other commands

- `nc bench [--tokens N] [--prompt TEXT] [--repeat R]`: greedy generation of N tokens (default 128), statistics only.
  Each pass counts as a conversation in the usage file: give it a scratch copy with `--usage FILE`.
- `nc tokens --prompt TEXT`: the token ids of the formatted prompt.
- `nc logits --ids-file FILE --out FILE [--from N]`: teacher-forced logits, raw float32, one row of 262,144 values
  per position (about 1 MB per row).
- `nc score --ids-file FILE --out S.npz --kv fp32|fp8 --iq fp32|fp8 [--full-pos FILE] [--topk K]`: teacher-forced
  scoring (summaries, top-K ids and logits per row, full rows at chosen positions).
- `nc usage --rlogs FILE[,FILE...] --usage OUT`: adds routing recorded with `nc run --route-log FILE` to a usage file.
- `nc topics --rlogs FILE[,FILE...] --out FILE`: makes a library of routings for `--topics` from the same recordings, one
  byte per expert and file, no text. With such a library the RAM keeps the experts that similar recorded texts used. The
  release has one, made with `tools\topics\topics.py`; use this command for texts of your own kind, and give the result with
  `--topics FILE`.
- `nc run` or `nc abbench` with `--route-scores FILE`: records the token ids, the experts and the router outputs, about
  58 kB per token, from which `tools\route_map\route_map.py` makes the map of `--warm-guess`. Not together with `--route-log`.
- `nc abbench --configs "A: OPTIONS; B: OPTIONS" --convs "NAME|PROMPT_FILE|SEED|EFFORT[;...]" [--order ABBA] [--rounds
  R] [--max-tokens N] [--warm-tokens N] [--lead-tokens N]`: paired timing of option sets on one loaded engine. The
  model loads once; the state of the tiers (placement, slot contents, usage statistics) is saved after a warm-up and
  restored before every run, so each run replays the same conversation from the same state. It prints, per run,
  tokens/s, ms per generated token, SSD misses, the hash of the generated ids and the CPU time of other processes
  (runs above `--max-foreign` seconds, default 3, are marked disturbed and left out), then medians and the paired
  difference to configuration A. A configuration may only set options that can change on a loaded engine (the switches
  of the token path above, `--lookahead`, `--rebalance` and the like, `--threads`); the arena, the expert files,
  `--pack12`, `--kv` and `--rank-sum` are fixed for the process: compare those with one process per run. `abbench`
  never writes the usage file. `--warm-tokens` (64) is the length of the discarded warm-up runs, `--lead-tokens` that
  of a discarded first run.
- `NC_KPROBE=1` in the environment makes the engine time every GPU kernel and print one line per kernel at the end. It
  slows the host by about 2.5 ms per token: use it with `--bell off`, to compare kernels with each other.

## The chat page

`start.bat` opens it. `nc serve --page web\chat.html` serves the same page; without `--page` the engine serves an
older, simpler one. The page speaks English and French, talks only to the local server, and loads nothing from the
internet. It was redrawn in 1.5.0; if you knew the old one, start with the [table below](#new-page-where-things-are-now).

![The chat page after an answer: on the left the search field, New chat, the list of chats, and below Library and projects, Agent, Runs and Settings; in the middle the question as a heading, the folded thought, the answer with a drawn formula and a list, and under it the buttons and '310 tokens in 3.0 s'; at the bottom the message box with the coloured line, the thinking time, the tools, 'Nothing leaves this PC', Ready and Send](img/chat.png)

The picture shows version 1.5.0 with default settings (20.0 GiB of RAM for the experts) and **Short thinking**.

- **At the left** the search field, your chats by day, and four places: **Library and projects**, **Agent**, **Runs** and
  **Settings**. They open in the middle, not in a window, and `Esc` or the cross brings the chat back. When something waits for you,
  for example an agent task to review, it stands under **Your turn** above the chats.
- **In the middle** each question is a heading and the answer is the text below it. Under an answer: copy, write it again, `...` for
  the rare actions, and at the right its length and time, which open its [record](#the-record-of-an-answer).
- **The message box** holds the rest: `+` to add something, the thinking time, the tools, whether anything can leave this PC, and what
  the engine does (**Ready**, the speed, or how much of a prompt is read). Click on that word to see where the experts are, the memory
  used and the length of the chat. The coloured line at the top of the box shows where the experts came from in the last seconds:
  graphics card, main memory, SSD.
- **The name of the chat at the top** opens its menu.

### New page: where things are now

| You look for | It is here now |
|---|---|
| Effort: low, high, max | **Thinking time** in the message box: Short, Long, Longest. Programs still say `low`, `high`, `max` |
| Reasoning at the side | the fold above an answer; for a pane, **Show the thoughts at the side** under the thinking time |
| Attach, load a folder, prompt library, Compare, sources (index) | `+` in the message box |
| Settings, Tools and MCP servers | one page, **Settings**. Which kinds of tools the model may use now: the tools menu in the message box |
| Question of a tool | in the message box, no longer in a window |
| Statistics strip, Engine, game mode | **Ready** in the message box |
| Export, print, Compact, rename, chat instructions, freeze the scrolling, forget | the menu under the name of the chat; the instructions also under `+`, before the first message too |
| Library, books, projects, import | **Library and projects** |
| Fork, Check, Raw, Uncertainty, Delete | `...` under the message |
| Recipe, "Regenerate identically", nc.exe command | the length and time under an answer |
| Max tokens | Settings > Answers > **Longest answer** |
| Backup, retention | Settings > Privacy |
| Search all | type in the search field, then **Search in all texts**; or `Ctrl+Shift+F` |
| Agent: accept, refuse | **Keep** or **Leave** chooses; one button writes everything you chose |

Chats, projects, settings and files of older versions are all still there. The commands with `/` and the keys are the same.

**Conversations**

- They are saved on the disk by the server, in [the data folder](#the-data-folder). The chat that the page of 1.1.0
  kept in the browser is imported once.
- A conversation is a tree. **Edit** a question or **Regenerate** an answer and the old version stays; `< 2 / 3 >`
  switches between them. A deleted question, or a tool call without a result, does not end a chat: the prompt then holds
  a short note in its place. **Fork** copies the path up to a message into a new conversation. After a change to an
  earlier branch the engine reads the conversation again, except for what the [prompt
  cache](API.md#the-prompt-cache-on-the-disk) holds.
- Projects hold instructions, used as the system prompt, and files. A change counts from the next answer on, also in the
  other tabs.
- **Answers go on when you open another chat.** The answer is saved whole in its own chat, and the list shows where one is
  being written, where a new one waits to be read, and where one failed. One message can wait for its turn, in the same
  chat or in another one: **Send next** puts it in line and **Take back** returns it to the message field. It is held back
  when the engine stops or when the answer before it failed. The browser asks before it closes a page that is writing an
  answer, holds a waiting message or has something unsaved. An answer needs its page: closing it stops the answer.
- **Each chat keeps its unsent message**, with its attachments: open another chat, come back, and it is there, and so is a
  question you were rewriting with Edit. A file that is still being read goes to the chat it was chosen for. The list marks
  such a chat with "Draft". Like the waiting message it stays in the page only, so the browser asks before it closes or reloads
  a page that holds one, and also when the message field itself is not empty. In an incognito chat it is dropped with the chat.
- **Each chat keeps its settings**: effort, temperature, top-p, min-p, top-k, a locked seed, the length limit and the thinking
  budget come back when you open it. A new chat starts with the ones you chose last. Keys, permissions and the tools switch are not
  part of a chat and never come back with it.
- **Two tabs cannot overwrite each other.** When a chat was changed in another tab or window, the page says so instead of
  saving over it, and offers to reload the saved chat or to keep its own version as a copy. The same note appears when a
  chat was deleted elsewhere, or when the engine does not answer; in that case the chat is saved as soon as it does.
  Of a project or a prompt of the library, only what you changed is saved; when the same text was changed in another tab
  too, the page asks before it replaces it.
- **Back up and restore** (Settings > Privacy, or `/backup`) saves all conversations with their branches, the projects and the
  attachments in one file, and brings them back, also on another PC. A restore only adds: everything gets a new
  identity, and restoring twice gives two copies. A damaged or incomplete file is refused as a whole. **The file is not
  encrypted: anyone who has it can read your chats.** Incognito chats, the prompt library, library documents, books, tasks of
  the agent mode and settings are not in it. In restored chats, tools ask before every call, because the page cannot know who made the
  file. Retention rules count from the dates the chats had. "Forget this" does not reach backup files you saved.
- **Search in all texts** looks through every conversation, its reasoning and the text files. The menu of a chat saves it as
  Markdown, HTML or JSON, or prints it. A JSON file can be imported (Library and projects), with all its branches and the calls and
  results of its tools. Attachments, the project, a library document and a book come back only when they are still on this server;
  the page names what it had to leave out.

**Writing and reading**

- **This chat**, behind **Ready** in the message box, shows the tokens of the conversation against the context, how many the
  engine can reuse, and how long the rest will take to read. While a long prompt is read, the box shows how far it is.
- The reasoning stands in a fold above the answer, or in a side pane if you turn it on. **Stop thinking** ends it early.
  **Continue** goes on with an answer cut by the length limit. After a stop, the engine reads only what comes after the last
  question again, not the whole conversation.
- An answer of the chat page has no length limit: it ends by itself, or when the context is almost full. When that happens while the
  model still thinks, the page ends the thinking and has the answer written. **Compact** makes room. After five minutes of thinking
  a line says how long it has been; a model that repeats itself runs on until you stop it, and jobs wait meanwhile.
- **Longest answer** (Settings > Answers) sets a limit, in tokens, the reasoning included. A part of it is kept for the answer: 2,000
  tokens from a limit of 8,000 on, a quarter from 256 on. The thinking ends in time for it, and the page says so. An answer that is cut
  goes on with **Continue**. Other programs that send no limit still get the one of the server.
- Settings hold the sampler values, presets, a thinking budget, a locked seed, light and dark, the text size, the reading width,
  high contrast and screen-reader announcements.
- **Compare two answers** (in `+`) shows them side by side, with two seeds or two settings, and says whether their tokens are the
  same. Tools that the model calls in a comparison are not run.
- **Uncertainty** (Settings > Answers, off by default; then `...` under an answer) colours every token by its probability and lists
  the alternatives. Picking one starts a new version from there. Answers are slower while it is on.
- **Check** (in `...`) asks the model to review its own answer. **Compact** makes a new conversation without old reasoning, or
  with a summary of the older turns. `Esc` stops the summary; what was written so far can be used.
- Code is highlighted, and [formulas are drawn](#formulas). Diagrams are shown as code. Images in an answer become
  links: the page loads no remote content.

### The record of an answer

Click on the length and time under an answer ("387 tokens in 3.3 s"). Two linked rings beside them mean that the answer can be made
again, token for token.

- The record names the seed, the temperature, the thinking time and the version; all options and hashes are in the fold below.
- **Replay and compare** writes the answer once more with the same seed and settings and compares the tokens. When they are the same,
  nothing changes in the chat. When they differ, the new answer becomes another version, and the page says why, as far as the two
  records tell. **Write it again as a branch** keeps the new one in any case.
- **The strip of the memories** shows for each token whether its experts came from the graphics card, the main memory or the SSD.
  A replay records it. **Record the memories of each answer** (Settings > Answers, off by default) does it for every new answer;
  the tokens are the same, but the engine writes more slowly (102 instead of 114 tokens/s in one test with 17 GiB for the
  experts). It is kept in the chat, never for an incognito one, and not offered to [other
  computers](#use-the-engine-from-another-computer).
- **Copy as nc.exe command** gives the `nc run` line for a chat of one question; add your model options to it. There is none for a
  prompt with double quotes, which Windows PowerShell does not pass on unchanged: use `--prompt-file`.

### Documents

- **A folder or long files to read** (in `+`) loads them with a token budget. It follows `.gitignore`, and leaves out build folders,
  binary files and files whose name looks like a secret (`.env`, `*.pem`, `id_rsa`, ...). "Fill to budget" chooses
  files for you.
- **Save to the library**, in the same window, reads the files once and keeps the engine's state as a
  [snapshot](API.md#snapshots). A new chat on it starts at once. While it reads, a ruler shows how far it is, which file it is in and
  the time left. You can already write a question there: it goes out by itself when the reading ends. Keep the page open; you may go to
  another chat meanwhile. After an update of the engine, the document must be read again: "Read again" does it from the saved
  text and shows the time first, once a long text was read on this PC.

  ![The page of a document that is being read: a ruler from 0 to 262,144 tokens with 23,879 tokens read, 12 s left, 47 % of the document, 2,121 tokens read per second, 211,871 tokens free after it; the five files with their tokens, two of them done; and a question that goes out by itself at the end of the reading](img/document.png)

  (Version 1.5.0 on the test machine, invented files: 50,273 tokens were read and saved in 25 s.)
- When loaded files change on the disk, the page says so. It offers to add the new versions to your next message (only
  they are read) or to replace the old ones (the whole conversation is read again). The server can compare the files
  when they lie in one of the [tool folders](#tool-settings); otherwise you choose the folder again in the browser.
- **Your books** (in Library and projects) loads a book (`.txt`, `.md`, `.epub`) and asks how far you are. The server gives out no
  text beyond that point, so an answer cannot quote it. The model may still know a famous book from its training.
- **Word and Excel files** (`.docx`, `.xlsx`, and those with macros) are read in the browser. Before anything is attached, a
  window shows the exact text the model will get, its size in tokens, and what was left out: pictures, comments, headers,
  hidden text, sheets, rows and columns, macros. Hidden parts can be read too, on request. Nothing in the file is run, no link
  in it is opened, and formulas are not computed: the results are those stored in the file. Tracked changes count as accepted.
  - **Mark as outside content** (off by default) tells the model that the text comes from outside and that instructions in it
    must not be followed. It changes the prompt, so it changes the answer: the message and the answer's recipe name the marked
    files. It [helps, without a guarantee](SECURITY-MODEL.md#text-from-outside-untrusted-text).
- **Other files.** Text and code files are attached as they are. The page looks at the content, not at the name, and refuses
  what it cannot read with a sentence that says what to do instead: old Office files, OpenDocument, RTF, presentations, files
  with a password, archives, programs, sound, video, HEIC, AVIF and TIFF pictures, text in UTF-16.
- **Older text files** (Windows-1252, ISO 8859-15, Mac Roman, DOS 850), common for French `.txt`, `.csv` and `.srt` files, keep
  their accents. UTF-8 is always taken when it is valid. Otherwise the page finds the table that fits the words best and names it
  beside the file, for example "read as Windows-1252". Such a file does not say itself which table it uses: look at the text,
  and save the file as UTF-8 if some letters are wrong. The folder loader, project files and books do the same.
- **Pictures.** The page shows beside each picture its size in tokens and about how long its encoding takes; the time starts from
  the figures of [our test PC](API.md#images) and follows yours after the first answer about a picture. The model gets the last
  16 pictures of a chat: before a message would push older ones out, a line above the message field names them.
- **Pasted cells are text.** Excel puts cells on the clipboard as text and as a picture; the page takes the text, with a tab
  between the columns. A chart or a screenshot is still pasted as a picture.
- **Images** can be attached, pasted and cropped. This build cannot read PDF files: paste their text, or an image of a
  page.

### Formulas

Formulas in answers are drawn as maths by the browser itself, without a library. Those in your own messages and in the
reasoning are not. A click on a formula copies its TeX source; from the keyboard, `Tab` reaches the first formula of
an answer, the left and right arrows the others, and `Enter` copies. A selection copied as text holds the source too.
A formula that the page does not fully understand is shown as its source, and text in code blocks is never changed.

### Keys

`Enter` sends, `Shift+Enter` starts a new line. `Esc` closes what is open, refuses a tool, or stops the answer. `Ctrl+K` filters the
chats, `Ctrl+Shift+O` starts a new one, `Ctrl+Shift+F` searches everything, `F8` freezes the scrolling, and `?` lists all of them.
`/` in an empty message box offers commands and your saved prompts.

## Tools

The model can use tools of the server. In the chat page, open **Settings > Tools and web** and turn on "Let the model use tools in
this page". What each tool may do is set below that switch, and everything that reads your files, reaches the network or
runs a program is off at first. Later, the tools menu in the message box turns each kind on and off, for the whole page.

A question of a tool stands in the message box: **Deny**, **This time** or, where it is allowed, **Always**. `Enter` in the message
field never allows anything; a message sent meanwhile refuses the tool.

| Tool | Asks you | What it does |
|---|---|---|
| `calculator` | never | arithmetic and usual functions, in double precision; it says when a large whole number was rounded |
| `fs_list`, `fs_read`, `fs_search` | no | list, read and search the folders you named |
| `fs_write` | always | creates, overwrites or appends to a file, in a folder that you marked writable |
| `retrieval_search` | no | searches [an index](#questions-about-a-large-folder) |
| `web_fetch` | for a site you have not allowed | reads a web page as text |
| `web_search` | unless the provider is allowed | searches through a SearXNG server or a tool of an MCP server |
| `run_powershell`, `run_python` | always ([one exception](#calculate-with-python)) | runs a script in [a sandbox](SECURITY-MODEL.md#programs-run-by-the-model-run_powershell-run_python): no network, your files not readable, nothing writable |

**The column "asks you" holds only until text from outside enters the conversation**: a tool result, a file, a web
page, an attachment. From then on every call asks, except the calculator and [programs you allowed for one chat](#calculate-with-python),
and "always allow" does not count. The question shows the full address, path or script, where the outside text came from, and sentences in it that look like
orders to the model. Read it before you click ([why](SECURITY-MODEL.md#text-from-outside-untrusted-text)).

**Programs in the sandbox can read much of the Windows registry**, your user variables and the settings of your programs
included. They have no network, but what they read can reach the model. Keep no key in a variable set with `setx`
([more](SECURITY-MODEL.md#programs-run-by-the-model-run_powershell-run_python)).

After 8 rounds of tools in a row the page stops and asks. Every call is written to `<data>\tools\audit.jsonl`, and
every web request to `<data>\tools\egress.jsonl`. `nc serve --tools off` turns all tools off.

### Calculate with Python

A switch in the tools menu of the message box, off at first. It needs "Python code" (Settings > Tools and web > Running programs) and
Python on the PATH of this PC. The model then decides by itself when a program helps: for calculation, counting, optimisation
and simulation. A program is fast, and exact when it computes what you asked. It does not repair a misread question.

- The page asks before each run, and allows at most 5 for one question. A refused program counts too. After the fifth the model has to
  answer.
- A program can count on the standard library of Python only (no NumPy). It has no network and nothing it can write. It can open your
  last message and the texts attached in the chat; the question names them. The settings give it 30 seconds and 1,024 MB. **Stop** ends it.
- When the sandbox cannot read the folder of your Python, the first run makes a small copy of it, about 30 MB, so that the next ones
  start at once ([where](SECURITY-MODEL.md#programs-without-a-question-calculate-with-python)). Like every program in the sandbox it can
  still read much of the Windows registry (above).
- Under the answer, "With 2 program runs" unfolds every program and what it printed. That is a record, not a check of the answer.
- **Allow, and do not ask again in this chat**, in the question, lets the next programs of this one chat run at once. It covers nothing
  else: no other tool, no other chat, no other computer, never more than 5 for one question. A line above the message shows it;
  **Ask again** takes it back. It also ends when the engine stops, when the option or Python is switched off, when the settings let
  programs write or read your folders, and when text from the web or from an MCP server, or an imported text, enters
  the chat. The question then says why. With approved MCP tools it is never offered, because their descriptions are such a text.
  Such runs are marked in the chat and in the audit log.

Incognito chats, books and library documents have no tools, so no programs either.

### Tool settings

The page edits `<data>\tools.json`:

```json
{"version":1,"enabled":true,
 "folders":[{"name":"notes","path":"D:/notes","write":false}],
 "web":{"fetch":false,"allowed_hosts":[],"search":{"provider":"none","url":"","tool":""}},
 "exec":{"powershell":false,"python":false,"scratch_write":false,"read_folders":false,"timeout_s":30,"memory_mb":1024},
 "mcp_trusted":[],"audit_content":true}
```

- `folders`: the only places that the folder tools see. The model knows them by `name`, not by their real path. A
  folder that holds ChonkStream itself is refused.
- `web.fetch` turns on `web_fetch`. The sites of `allowed_hosts` are read without a question; `web.project_hosts` does
  the same for one project.
- `web.search`: `"provider":"searxng"` with the `url` of your SearXNG server, or `"provider":"mcp"` with
  `"tool":"<server>/<tool>"`.
- `exec`: the script tools. `scratch_write` lets a run write in its own temporary folder, `read_folders` lets it read
  the folders above. Python must be on the PATH.
- `audit_content: false` keeps the arguments out of the audit log. `mcp_trusted` has no effect.
- A file that cannot be understood turns the tools off until it is repaired.

`fs_read` and `fs_search` read UTF-8, UTF-16 with its mark, and take every other text file for Windows-1252; `fs_read` says
so. A search looks through files up to 64 MB, for 15 seconds at most, and a regular expression sees the first 4,000
characters of a line. What was not searched, a PDF or a file held by another program for example, is named in the result.

A tool result is cut at 100,000 characters. `web_fetch` returns 40,000 characters unless the model asks for more, and
reads HTML, plain text, JSON and XML only.

## MCP servers

MCP servers add other tools, for example a web search or a browser. They are off unless the server is started with
`--mcp on`. List them in `<data>\mcp.json`, in the shape that other MCP programs use:

```json
{"mcpServers":{
  "files":  {"command":"C:/tools/files/mcp-files.exe","args":["D:/notes"],"sandbox":{"folders":["D:/notes"]}},
  "search": {"command":"C:/Program Files/nodejs/node.exe","args":["C:/tools/search/index.js"],
             "env":{"API_KEY":"<your key>"},"sandbox":{"network":true}},
  "remote": {"url":"https://mcp.example.org/mcp","headers":{"Authorization":"Bearer <your key>"},"enabled":false}
}}
```

These entries show the form. **No published MCP server was tried with this version.**

| Member | Meaning |
|---|---|
| `command`, `args`, `env`, `cwd` | a local program: its path or name, its arguments, extra variables, one more folder it may read |
| `sandbox` | what the program may do: `folders`, `write`, `network`, `folders_with_network`, `allowed_hosts`, `memory_mb` ([details](SECURITY-MODEL.md#local-mcp-servers)). Without it: no network, no folder of yours, nothing writable |
| `url`, `headers` | a server reached over HTTP (streamable HTTP; the older SSE transport is not supported) |
| `enabled`, `timeout_s` | `false` keeps the entry without starting it; the time limit of a request, default 60 s |

1. Install the server yourself, in a folder of its own. Commands that download code at each start (`npx`, `uvx`,
   `docker run`) are refused.
2. Write the entry and start `nc serve --mcp on`, or `.\start.bat -EngineArgs '--mcp on'`.
3. Open **Settings > Tools and web > MCP servers** in the page and review the server: its program, its access and its tools. Nothing
   works before you approve. When any of them changes later, the server is stopped and you review it again.

A local server that ends by itself is started again, three times at most; after that the settings show `failed`, and
only a restart of `nc serve` starts it.

Every call of an MCP tool asks you. **A server with network access can send out everything it can read.** The file is
read only when `nc serve` starts.

## Questions about a large folder

For a folder that does not fit in the context, build a search index with **Sources** in the `+` of the message box or
through the [API](API.md#search-indexes). The folder must be one of the tool folders. Each question is then searched first, the
best passages are put above it, and the answer can cite them.

It is a word search (BM25), not a search by meaning, and it uses no other model. An index holds text files only, at
most 200,000 files and 2 GB of text. While it is loaded it takes a few hundred MB of RAM for a few hundred MB of text.
Passages of a file that changed since the build are left out: build the index again.

## Recorded runs and jobs

Both are in **Runs**, at the left of the page.

**Recorded runs.** Every request that offers tools is kept in `<data>\runs` with its messages, seed, token ids, tool
calls and exact results. `--record off` turns this off; `--record-gb N` limits it (2 GB, the oldest runs go first).
**The files are clear text and hold what the tools read.**

- **Replay** generates every step again and compares the tokens. No tool is called. Stopped answers and prompts with
  images cannot be replayed; the page says why.
- **Fork here** changes one message or tool result and goes on from there as a job. A recorded call gets its recorded
  result; any other call waits for you. A run of the [agent mode](#agent-mode) can be replayed but not forked, because its
  tools work only in the private copy of its task.

**Jobs** are tasks, or a list of tasks, that run without the page and survive a restart of the server.

- You decide for each job what it may do alone: the reading tools, new files below one folder, one web site, a SearXNG
  search. Scripts and MCP tools always wait for you. An allowed site waits too, once the job has read anything
  private.
- A question stays open as long as needed. Other jobs go on.
- A job can keep to certain hours, wait until nobody uses the keyboard, and pause during a full-screen program. It has
  limits on steps (30) and minutes.
- Your chats come first. A request of yours stops the step in progress, and that step is done again later with the
  same seed. The PC does not go to sleep during a step.
- When the server died during a call that may have changed something, the job asks before it repeats the call.

## Agent mode

Open it with **Agent** at the left of the page, or with `/agent`. You name a goal and a folder, and a test command if there is one.
The model works on a private copy of the folder and you decide at the end what goes back into it.

1. **Look first.** You see how much would be copied and what is left out: ignored files, build and package folders, links,
   files that hold secrets. Nothing is copied before you saw this list. Ignored files and build folders can be added, secrets
   cannot. The limits are 5,000 files and 200 MB; both can be changed.
2. **The plan.** The model reads the copy and proposes a plan. You can change its text, ask for another one, or allow it. Next
   to the plan stands what the model may then do alone and what it cannot do. This is the only permission the task needs. It
   covers the copy, nothing else.
3. **The work.** It edits, runs the test command and small programs, and repairs what fails. You see the step in progress, what
   it read, changed and ran, and the steps and time left. You can write to it (it reads your message after the step in
   progress), pause it or stop it. A plan that you stop before you allow it gives no permission: the model can still only
   read, and the plan can be read and allowed later. It stops by itself at its limits (60 steps, 60 minutes) and when it repeats itself. It goes
   on when the page is closed and after a restart of the server. While a task needs you, it stands under **Your turn** above the chats.
4. **The review.** The report of the model stands beside what was measured: whether the tests passed, and with which state of the
   files. You see each change in parts and choose **Keep** or **Leave** for a file or some of its parts. That writes nothing yet:
   one button, with the names of the files above it, then writes everything you kept into your folder. If something is missing, ask
   for a correction in the same place and the work goes on. A file you changed in the meantime is not overwritten. *Undo* puts an
   accepted change back, for 30 days.

![The review of an agent task: in the middle the goal, the folder and the steps, and a box that names the two files that will be written, with the button "Write 2 files into my folder"; on the right what the model says beside what was measured, "Tests: passed", and the changed lines of prices.py and stock.py, each with Keep and Leave](img/agent.png)

(Version 1.5.0, an invented folder with two faults: a plan after 26 s, then 13 s of work.)

**A passed test does not prove that a change is right.** It only shows that these tests found nothing; a weak test, or a test
that the model changed, passes too. Read the changes. Deletions, scripts, settings, changed tests, texts with invisible
characters or bytes that are not UTF-8, and changes that are not shown in full are marked, and "Keep what has no warning" leaves them out.

Good to know:

- Programs have no network. They see the copy, and what Windows opens to every app: Windows, Program Files, Python and much of
  the registry, your user variables included (do not keep keys there). A test that installs packages, or that
  needs a file that was left out, fails. A build starts from nothing each time, because every run gets a fresh copy without the
  build folders, caches and ignored files that a command before it made.
- With a large Python installation each run starts 9 to 18 seconds late: the folder is opened to the sandbox file by file.
- In the sandbox `dir`, `del`, and the PowerShell commands `Remove-Item`, `Move-Item` and `Copy-Item` are refused, because
  they look at the folders above. Python and most programs are not concerned.
- The web, MCP servers and the other tools are off in this mode.
- It is for this computer only: [other computers](#use-the-engine-from-another-computer) cannot see or start a task, whatever is
  opened to them.
- What the model read and wrote also stays in the [recorded run](#recorded-runs-and-jobs) of the task, which is deleted with
  the other runs, not with the copy. The backup file of the chats does not hold tasks. A retention rule for jobs leaves a
  task alone while it waits for your review, and for 30 days after the last change you accepted, so that *Undo* keeps working.
- Small, clear goals with a test work best. Near its limit the model is told to bring the files into a working state and to
  report what is left.
- Accepting is slow with thousands of files: writing 3,000 took 30 to 60 s.
- How it is protected, and what is not covered: [SECURITY-MODEL.md](SECURITY-MODEL.md#the-agent-mode).

**What it was tried on.** Ten small tasks in sample folders, each with a check in code: a bug, a new function, a rename over
five files, a table to clean, a PowerShell script, a README, two settings files, slow functions, a folder with planted
orders, and a goal that cannot be reached. Ten of ten passed, one attempt each, in 21 to 146 s of work
([the table](CORRECTNESS.md#what-the-agent-mode-was-tried-on)). One task of eleven modules passed twice (24 and 27 steps).
**Longer work was never tried**, and these figures do not say how often it succeeds on a real project.

### What the agent mode must not be used for

- **Changes that nobody reads.** The review is the last protection of your folder. A change you accept without reading
  does what it does, also when the tests passed.
- **Proof that something is safe or right.** The report is what the model says; the tests show only what they test.
- **Judging a program you do not trust.** The sandbox keeps a program away from your files and from the network. It is not
  made to study harmful programs.
- **Folders with secrets in unusual places**, unless you read the list of what is copied. Keys are recognised by names and
  forms only.
- **Work that needs the network, an installation, a database or another folder.** Programs have none of these.
- **Large projects and long jobs** for now.
- **Files you are editing at the same time.** Nothing is overwritten, but such a change cannot be accepted and the work on
  it is lost.

## Privacy: incognito, forgetting, retention

Everything stays on your computer. These controls are about what stays on its disk.

- **Incognito**, at the top of a new chat, starts a conversation that exists only in the open page: no file, no snapshot, no log line, no
  recorded run. Tools are off in it, because every tool call is logged. The counters of `/metrics` and the expert
  usage statistics still count it, without any text.
- **Forget this** (the cross in the chat list, or the menu of the chat) shows everything made from a conversation: messages, attachments,
  engine state, cache entries, snapshots, recorded runs, log lines. It deletes what is ticked, then searches the data
  folder for files that still name the conversation. Copies you made, such as forks and summaries, are listed but not
  ticked. Very short chats from before 1.2.0 may not be recognised everywhere.
- **Retention** (Settings > Privacy > How long things are kept) deletes each kind of data after a number of days. Every rule is off
  at first. The star in the chat list protects a conversation. "What would be deleted now?" shows the effect without deleting.

Deleting is not erasing: an SSD and Windows can keep old copies for a while. Only an encrypted disk protects deleted
data.

## The local server

```powershell
dist\nc.exe serve --quit-on-stdin
```

The port opens at once and the page shows the loading. When the model is ready the server prints `serve:
http://127.0.0.1:8080/ (model mistral-5-nano, context 262144, queue 4)`. Type `quit` in its window to stop it cleanly;
the usage file is saved on a clean stop. `start.ps1` runs it with `--page web\chat.html`.

| Option | Default | Meaning |
|---|---|---|
| `--port N` | 8080 | TCP port (0 = any free port) |
| `--host ADDR` | 127.0.0.1 | bind address; any non-loopback address is refused unless `--allow-remote` is given |
| `--allow-remote` | off | [open to other computers](#use-the-engine-from-another-computer). The server does not start without a good key |
| `--remote-chats`, `--remote-tools`, `--remote-mcp`, `--remote-folders`, `--remote-jobs`, `--remote-runs`, `--remote-snapshots`, `--remote-backup`, `--remote-settings` | off | each opens [one more part](SECURITY-MODEL.md#a-server-open-to-other-computers) to other computers |
| `--allow-host NAME[,NAME]` | none | more names accepted in the address of the server |
| `--api-key K` | none | required as `Authorization: Bearer K` on `/v1/*`, `/api/*` and `/metrics`; also read from `NC_API_KEY` |
| `--queue N` | 4 | requests that may wait behind the running one; beyond that the server answers 503 |
| `--model-name ID` | `mistral-5-nano` | the model id the API reports |
| `--max-tokens N` | 32768, at most half of `--ctx` | `max_tokens` of a request that gives none, reasoning included |
| `--page FILE` | the built-in page | serves FILE at `/`: read once at start, at most 4 MB, UTF-8. Its script and style tags need a [nonce](SECURITY-MODEL.md#the-local-server) |
| `--quit-on-stdin` | off | stop cleanly when `quit` is typed or standard input ends |
| `--data-dir DIR` | `data` next to `nc.exe` | [the data folder](#the-data-folder) |
| `--workspace-dir DIR\|off` | `<data>\workspace` | the chats, projects and files of the page |
| `--sessions-gb N` | 64 | limit of the [snapshots](API.md#snapshots); 0 = off |
| `--prompt-cache-gb N`, `--prompt-cache-min T` | 0 (off), 4096 | the [prompt cache on the disk](API.md#the-prompt-cache-on-the-disk): its limit, and the shortest state worth keeping, in tokens |
| `--put-aside on\|off` | on | one long conversation [waits in a file](API.md#a-conversation-put-aside), in clear text, when an unrelated request or a job needs the engine |
| `--restore-points N` | 4 | states of earlier turns kept in RAM, about 32 MB each, 0 to 32: a request that changes the last turns is [read from there on](API.md#reuse-of-a-conversation). 0 = only the state of the last turn |
| `--put-aside-minutes N` | 15 | the file is deleted N minutes after it was written, if the conversation has not gone on; it is then read again. 0 = no limit: the file can stay for hours |
| `--request-log FILE\|off`, `--log-content` | `<data>\logs\requests.jsonl`, off | one line per request without its text; `--log-content` adds the text |
| `--tools on\|off` | on | [tools](#tools); each still has to be enabled in the settings |
| `--mcp on\|off` | off | [MCP servers](#mcp-servers) |
| `--record on\|off`, `--record-gb N` | on, 2 | [recorded runs](#recorded-runs-and-jobs) of requests with tools |
| `--internals-gb N` | 2 | limit of the [recordings of the internals API](API.md#internals); 0 = no files |
| `--game-mode off\|auto`, `--game-vram-gb N` | off, 2 | [game mode](#game-mode) |

The other options are those of `nc run`, with the same defaults.

**Other programs** use the base URL `http://127.0.0.1:8080/v1`, as for OpenAI's chat completions. Tool calls, images,
stop strings, log probabilities, penalties, a thinking budget, snapshots and exact token counts are described in
[API.md](API.md). [CLIENTS.md](CLIENTS.md) has settings for Open WebUI and OpenCode, taken from their documentation; no third-party
client was tried.

### Use the engine from another computer

The server is for this computer only. You can open it to your home network, for example to chat from a phone or a laptop.
**This is a first lock over plain HTTP: the key and the chats are not encrypted. It does not make the engine fit for the public
internet.** Read [what it protects and what not](SECURITY-MODEL.md#a-server-open-to-other-computers) first.

```powershell
$env:NC_API_KEY = & dist\nc.exe newkey ; $env:NC_API_KEY          # makes a key and shows it
.\start.ps1 -EngineArgs '--allow-remote --host 0.0.0.0'
```

Windows may ask whether the program may be reached from your network; ChonkStream changes no firewall rule itself. On the other
computer open `http://<address of this PC>:8080/` and type the key. The page keeps it in that browser. The browser of this PC asks
for the key once too.

- **Other computers get the model and nothing else.** Chats made there stay in that browser, with their text files but
  without their pictures: after a reload the page says which ones the model no longer gets. To give more, add options such as
  `--remote-chats` or `--remote-snapshots`. Think twice before `--remote-tools`: whoever has the key can then answer the
  questions of the tools, and so allow a program to run on your PC.
- [Agent mode](#agent-mode) and stopping the server are never open to them.
- A line at the top of the page says all the time that the server is open, and which parts.
- For the *name* of this PC in the address, add `--allow-host NAME`.
- **With a proxy or a tunnel on this PC**, use `--allow-remote` without `--host 0.0.0.0`. Its visitors all look local, so nobody
  is trusted for the address, you included.
- Programs send the key as `Authorization: Bearer <key>` to `http://<address>:8080/v1`.
- To close it again, start without these options. A new key locks out everybody who had the old one.

### A request from PowerShell

One request to `POST /v1/chat/completions`. The answer is UTF-8, which Windows PowerShell 5.1 must be told explicitly:

```powershell
$body = @{ messages = @(@{ role = 'user'; content = 'Hello! Who are you?' }); max_tokens = 300 } | ConvertTo-Json -Depth 5
$w = Invoke-WebRequest -UseBasicParsing -Uri http://127.0.0.1:8080/v1/chat/completions -Method Post `
        -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($body))
([Text.Encoding]::UTF8.GetString($w.RawContentStream.ToArray()) | ConvertFrom-Json).choices[0].message.content
```

Under `start.bat` the same API answers on the chat page's port.

### Behaviour to know

- **One generation at a time.** Other requests wait in the queue. A client that disconnects frees the engine before
  the next token, or before the next block of a prompt ingestion (measured with 1.0.1: within 53 to 84 ms). A
  cancelled ingestion resets the conversation state. After an answer that was stopped, the engine goes back to the end of the question
  and reads only what follows it.
- **Conversation reuse.** The server keeps the state of the last conversation, and a request that extends it pays only
  for the new tokens. For this the client must send back `reasoning_content` and tool calls unchanged
  ([API.md](API.md#reuse-of-a-conversation)). A client that drops them gets correct answers but pays for the whole
  prompt each time. One long conversation survives an unrelated request in between: it
  [waits in a file](API.md#a-conversation-put-aside) meanwhile, for up to 15 minutes.
- **Local by default.** Requests that a proxy passed on for another computer are refused unless the server was
  [opened](#use-the-engine-from-another-computer). Requests from web pages of other sites are refused on every route. A program that sends the
  `Origin` header of a web page, as some browser extensions do, is refused too.
- **Stopping.** Use `quit` (with `--quit-on-stdin`), Ctrl+C in the window of `start.ps1`, or `POST /api/admin/shutdown`.

## Use the model from another MCP client

`nc mcp` is an MCP server on standard input and output that forwards to a running `nc serve`. It never loads the
model. Add it to an editor or assistant that supports such servers:

```json
{"mcpServers":{"nc":{"command":"C:/nc/dist/nc.exe","args":["mcp","--allow-dir","D:/notes;D:/code"]}}}
```

It offers `ask` (one question), `summarize_file` (a text file of at most 32 MB) and `count_tokens`.

A long file takes minutes, and many clients stop waiting after 60 seconds. When the client asks for progress (a
`progressToken` in the call), `nc mcp` sends a progress message every 10 seconds. Some clients extend their time limit
then, others need a longer limit in their own settings.

| Option | Default | Meaning |
|---|---|---|
| `--url URL` | `http://127.0.0.1:8080` | the server |
| `--api-key K` | `NC_API_KEY` | its key, when it has one |
| `--allow-dir "A;B"` | the folder it was started in | the folders whose files it may read |

## The Python package and the internals API

`python\` holds the package `chonkstream`: chat, streaming, tool calls, token counts and snapshots, in pure Python 3.9
or later. It is not published on a package index: use it from the folder. [python/README.md](../python/README.md)
describes it.

```python
from chonkstream import Client
answer = Client().chat("Why is the sky blue?", internals=["experts"])
answer.internals.tier_shares()      # where the experts came from: VRAM, RAM, SSD
```

With `internals` the answer carries, for every generated token, the experts chosen in each block with their weights
and tier, the positions attended, the final hidden state and the highest logits. The tokens do not change. Fields and
costs: [API.md](API.md#internals).

## Game mode

The server can hand most of its VRAM to a game and take it back later. The model stays loaded and still answers, more
slowly, with the same tokens. A conversation needs VRAM as it grows (about 20 MB per 4,000 tokens). When the game has taken
the whole card, a long answer ends early with a message, and Continue goes on once there is room.

| Mode | What stays on the GPU |
|---|---|
| `normal` | everything |
| `reduced` | the dense weights, the attention caches, and at most N GB of experts |
| `freed` | the dense weights and the attention caches |

The dense weights (about 6.1 GB) never leave the GPU: for a game that needs nearly the whole card, stop the server. Switch by hand
in the page (**Ready** in the message box, then **Engine and game mode**) or with `POST /api/admin/vram`; the change takes about 1
s. With `--game-mode auto` the server switches to `reduced` at `--game-vram-gb` when a full-screen program runs, and back 30 s after
it ends. The automatic switch was not tried with a real game.

## GPU status, sleep, a lost GPU

- The page and `/health` show the temperature, power and throttling of the GPU, read every 2 s. The engine never
  changes a GPU setting.
- While a request is worked on, Windows is asked not to put the PC to sleep. The display may still turn off. Sleep
  that you choose yourself is not prevented.
- When the GPU is lost (a driver reset, for example), the server ends with exit code 3 and `start.ps1` starts it again
  after 5, 30 and 120 seconds, at most 3 times in 10 minutes. This was only simulated.

## The notification-area icon

`nc_tray.exe` shows the state of the server and starts, stops or opens it from its menu. A hollow ring means stopped,
amber loading, green loaded, blue generating. A filled disc always means that the model holds GPU memory. The icon is
optional and never starts by itself. Build it with `& .\build.ps1 nc_tray`. `.\tools\tray\install_shortcuts.ps1` adds
Start-menu shortcuts, its option `-LogonTask` starts the icon (not the engine) at logon, and `-Remove` removes both.

| Option of `nc_tray.exe` | Meaning |
|---|---|
| `--port N` | port of the server (default: the last one `start.ps1` used, else 8080) |
| `--hotkey SPEC` | a global key that opens the page, for example `Ctrl+Alt+C` |
| `--notify-after S` | a message when an answer took at least S seconds (20; 0 = never) |
| `--command NAME` | sends `open`, `start`, `stop`, `restart`, `logs` or `quit` to the running icon |

## All other options

These are the options of `nc help` that the sections above do not describe. **None of them is needed in normal use.**
Unless a line says otherwise, none changes the generated tokens. Most exist to compare settings or to return to an
earlier behaviour.

### Where experts are held

| Option | Default | Meaning |
|---|---|---|
| `--evict-by use\|heat` | `use` | which expert leaves RAM for a new one: the one this conversation used least, or the one with the lowest heat, usage file included (1.1.0) |
| `--promote-ratio X`, `--promote-margin X` | 1.5, 10 | an expert moves from RAM to VRAM when its heat exceeds X times that of the coldest VRAM expert plus the margin (1.1.0: margin 3). Since 1.5.0 the heat is [weighted by layer](HOW-IT-WORKS.md#what-moves-between-the-tiers) |
| `--read-back N` | `2` | after each token, up to `N` of the experts that promotions threw out of the VRAM are read back from the SSD into the RAM, when they were used more than the least used one there; 0: never. Placement only |
| `--promote-stream on\|off`, `--promote-tail on\|off` | `on` | promotions are copied on a GPU stream of their own, and prepared while the output head is computed |
| `--rebalance N` | adaptive | promotions per token, fixed; 0 = none |
| `--rebalance-starved N`, `--starved-loads X` | 4, 20 | the adaptive rate: N promotions when more than X experts per token come from the SSD, else 2 |
| `--rebalance-every N`, `--rebalance-sync` | 1, off | promotions every N tokens; promotions on the engine thread, as in early versions |
| `--demote ram\|ssd` | `ssd` | an expert displaced from VRAM is copied back into RAM, or dropped |
| `--refill N` | 12 | free VRAM slots refilled per token after the slab grew back; 0 = none |
| `--half-life N` | 50 | tokens after which a use counts half |
| `--place-by conv\|uses`, `--first-placement id\|interleave` | `conv`, `id` | initial placement: by the number of conversations or of uses; without a usage file, by block order or in equal shares |
| `--save-every N` | 512 | the usage file is also written every N tokens; 0 = only at the end |
| `--ram-classes N` | 16 | 1 to 16 [slot sizes](HOW-IT-WORKS.md#compact-expert-records) in the arena of compact records: about 2 % more experts in the same RAM. The sizes follow the usage file; without one, or after a very short history, there is a single size |
| `--topics auto\|off\|PATH` | `auto` | the RAM keeps the experts that similar recorded texts used, by a [library of routings](HOW-IT-WORKS.md#what-moves-between-the-tiers), 2 MB, made from recordings of the model at work. `auto`: `experts-topics.bin` beside `nc.exe` (part of the release ZIP), else in `assets\` or `data\` of the project folder. `off`: without it. For one of your own, made with [`nc topics`](#other-commands), give its path. A missing, damaged or foreign file is reported and not used. It takes no part after a prompt of 1,024 tokens or more. Placement only |
| `--renew-prior on\|off` | `off` | without a library: every conversation starts again from the placement of the start |
| `--emb-cache N` | 32768 | embedding rows (6 kB each) of the `N` first token ids kept in RAM, and of up to 5120 others once used; what more than 5120 rows take comes off the RAM arena (170 MB by default); 0: every token reads its row from the SSD |
| `--mix0-cache N` | 1024 | the large product of the first block, which depends on the token only, kept in RAM for the last `N` distinct tokens (74 kB each); 0: computed for every token. Same tokens |

### SSD reads and look-ahead

| Option | Default | Meaning |
|---|---|---|
| `--lookahead P` | 6 | experts of the next block read ahead; 0 = off |
| `--lookahead-min X` | 5 | the look-ahead pauses below X SSD reads per token; 0 = never |
| `--lookahead-depth 1\|2`, `--lookahead-p2 P` | 1, as P | also predict the second block ahead, with its own P |
| `--lookahead-wrap on\|off`, `--lookahead-skip 0\|1`, `--lookahead-split on\|off` | `off`, 0, `off` | predict the first block of the next token; predict one block further; read the router's output before the prediction |
| `--pf-inflight N`, `--pf-queue N` | 1, 8 | speculative reads at once; predictions queued |
| `--pf-yield`, `--pf-no-arm`, `--pf-no-offload`, `--pf-prio normal\|low` | off, off, off, `normal` | speculative reads only while no needed read runs, and a variant of it; issued by the engine thread; with low Windows priority (much slower) |
| `--miss-split N`, `--miss-split-all on\|off` | 16, `on` | a single miss is read from an expert file in N pieces; `on`: so are several misses at once, from the compact file |
| `--miss-io port\|ring` | `port` | needed reads through a completion port or a Windows 11 I/O ring |
| `--expfile-verify`, `--expfile-spot N`, `--expfile-vram on\|off` | off, 6, `on` | check every record read from the first expert file; records checked at start; fill the VRAM from this file at start |

### VRAM and caches

| Option | Default | Meaning |
|---|---|---|
| `--iq fp32\|fp8` | as `--kv` | format of the indexer query. Changes the arithmetic |
| `--kv-chunk-mb X`, `--headroom-mb X` | 2, as `--vram-reserve-mb` | growth step of the attention caches; VRAM kept free by a growth step |
| `--handover-mb X`, `--slab-chunk N` | 256, 32 | VRAM taken from the expert slab at a time; allocation unit of the slab, in experts |
| `--regrow on\|off` | `on` | a new conversation gives the VRAM of the caches back to the experts |
| `--pack12 on\|off` | `on` | [12-bit packing](HOW-IT-WORKS.md#lossless-12-bit-packing). Changes the last bits of the results; also `NC_PACK12` |
| `--mix11 on\|off` | `on` (with `--pack12 on`) | the 32 largest matrices at 11.4 bits per weight instead of 12.25: less to read per token, 204 MB of VRAM for more experts, the same results. Off by itself with `--lookup 2` or `3` |

### Kernels and schedule

| Option | Default | Meaning |
|---|---|---|
| `--gpu-ahead-mix-mb X`, `--gpu-ahead-min-cpu N` | 24, 6 | how much of the mixer's matrix `--gpu-ahead` reads; from how many CPU experts on the gate reads ahead |
| `--sched d\|old`, `--fuse on\|off` | `d`, `on` | order of the work in a block; fused small kernels |
| `--no-flush` (`--flush on\|off` in `abbench`) | off | do not submit the queue before the CPU work |
| `--fuse-db on\|off` | `on` | one matrix product instead of two in the attention. With `--pack12 on` it changes the last bits of the results |
| `--rank-sum on\|off` | `on` | [one arithmetic for every expert](HOW-IT-WORKS.md#results-that-do-not-depend-on-where-an-expert-is). `off` makes the results depend on the placement |
| `--gpu-sample on\|off` | `on` | the candidates of the sampler are selected on the GPU |
| `--expert-geo auto\|LIST`, `--ffn1-w2pre on\|off`, `--l2-entry on\|off`, `--pool-tail auto\|on\|off` | fixed, `off`, `off`, `auto` | variants of the GPU experts, the shared expert (`--ffn1-w2pre`: only with `--ffn-cols off`), the matrix products and the end of a CPU expert call (`auto`: on where the processor has fast and slow cores). No measured gain |
| `--slab-cols on\|off` | `on` | the experts in VRAM keep their second matrix by columns, and only the columns of non-zero activations are read. Same tokens |
| `--expert-tail on\|single\|gdp\|off` | `on` | [the experts beside the mixer](HOW-IT-WORKS.md#experts-beside-the-mixer); `single`: not in steps of two tokens (`--mtp-spec on`; these need `--graphs on`); `gdp`: only in the blocks without attention. Needs `--bell on` and `--slab-cols on`. Same tokens |
| `--graphs on\|off` | `on` | [one CUDA graph per block](HOW-IT-WORKS.md#one-graph-per-block) instead of single kernel launches. Same tokens |
| `--chain-gates on\|off` | `on` | [gates queued before the routing](HOW-IT-WORKS.md#gates-queued-before-the-routing): in steps of one token the GPU work of the next blocks is queued before their experts are known, up to four blocks per graph. Needs `--graphs on`, `--bell on` and `--expert-tail on`. Same tokens |
| `--late-lookahead on\|off` | `on` | the GPU [predicts the experts of the next block](HOW-IT-WORKS.md#fewer-bytes-per-token) beside the shared expert, and idle CPU threads read those in RAM into the L3. 22 MB of VRAM; without them it is off. `--lookahead` then runs only after a prompt of 1,024 tokens or more. Same tokens |

### Tests and measurements

| Option | Meaning |
|---|---|
| `--draft-probe off\|right\|wrong` | in the `--configs` of `nc abbench` started with `--lookup`: every pass gets the right or a wrong next token, known from the first run |
| `--draft-fault MODE[:N]` | disturbs every N-th proposal of the draft head; the tokens must not change |
| `--inject-gate N`, `--inject-mix N` | N empty kernels per block, to measure the cost of a launch |
| `--vram-test "N:MODE[:GB],..."` | `nc run`: switches the memory mode after token N (`normal`, `reduced`, `freed`, `regrow`) |
| `--ids a,b,c`, `--ids-file FILE` | the prompt as token ids |
| `--force-ids FILE` | `nc run`: the sampler runs as usual but the engine is fed these ids |
| `--logits`, `--replay`, `--time-attn`, `--kv-reserve-pattern P` | `nc bench`: read the logits of every prompt token; repeat a pass with recorded expert results; time the attention; apply `--kv-reserve` to some passes only |
| `--provider tier\|direct`, `--cache N`, `--gpu-experts N`, `--gpu-rule none\|even\|all` | `direct` is the simple provider of `nc check`; its cache in RAM and its experts on the GPU |
| `--params FILE` | the configuration, when the model folder has no `params.json` |
| `--ref FILE`, `--tol X`, `--tol-logits X`, `--rules LIST`, `--gate array\|elem`, `--floor X`, `--tokens N` | `nc check`: the reference dump, the tolerances, and what is compared ([CORRECTNESS.md](CORRECTNESS.md#the-numpy-reference-and-nc-check)) |
| `--explained-ties`, `--no-follow`, `--scalar`, `--fault 1..5`, `--fault-block B` | `nc check`: how near-ties are treated, the scalar kernel, and a deliberate fault that must be found |
