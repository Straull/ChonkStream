# Using ChonkStream (nc.exe)

How to run ChonkStream's engine, `nc.exe`, once it is installed: commands, options, memory, long contexts, sessions,
sampling, the local server and its API, and the run report. Installation is in [INSTALL.md](INSTALL.md); why the engine behaves
as it does is in [HOW-IT-WORKS.md](HOW-IT-WORKS.md).

Paths are examples: `C:\nc` for the code, `D:\models\nano` for the weights.

## Contents

- [Two ways to start](#two-ways-to-start)
- [Commands](#commands)
- [A first answer](#a-first-answer)
- [Interactive chat](#interactive-chat)
- [The options that matter](#the-options-that-matter)
- [Choosing how much RAM the experts get](#choosing-how-much-ram-the-experts-get)
- [Using all the memory](#using-all-the-memory)
- [Long contexts](#long-contexts)
- [Sessions](#sessions)
- [Sampling and reproducibility](#sampling-and-reproducibility)
- [The run report](#the-run-report)
- [Other commands](#other-commands)
- [The local server](#the-local-server)

## Two ways to start

- **`start.bat`** (which runs `start.ps1` with the execution policy bypassed for that call) remembers the model
  folder, builds the engine if needed (`build.ps1 nc`, then `tools\make_dist.ps1` into `dist\`), runs the doctor's
  quick checks, starts `nc serve --page web\chat.html` (the engine serves the chat page itself), opens the page, and
  passes a few options through (`-RamGB`, `-ExpertFile`, `-ExpertFile2`, `-Port`, `-Console`, `-UsageFile`, and any
  other engine option with `-EngineArgs '...'`). When it passes the first expert file by its path, it also passes
  `--expfile2 auto` (the engine would otherwise turn the second file off), and a second file outside its default
  place through `NC_EXPFILE2`, set for the engine only; an `--expfile` or `--expfile2` in `-EngineArgs` wins.
  `.\start.bat -PrintOnly` prints the exact `nc.exe` command lines it would run; `.\start.bat -SelfTest` starts the
  engine, sends one short request and one cancelled request, and stops. Its options are listed in
  [INSTALL.md, Daily use](INSTALL.md#daily-use).
- **`nc.exe` directly**, as described below, for everything else. `dist\` is self-contained (`nc.exe` and the two
  NVRTC DLLs); `build\nc.exe` works too from a PowerShell where `env.ps1` was loaded.

![The chat page after an answer: the statistics strip at the top shows 71.6 tokens/s for the answer, 616 tokens, first token after 0.6 s, 99.0 % of the experts served from memory, 2.9 SSD reads per token, 2,528 experts in VRAM and 6,649 in RAM; below it the question and the answer, with the folded thinking](img/chat.png)

The chat page after an answer, on the development machine at the default settings (version 1.0.1). The strip shows the engine's
[live statistics](#live-statistics); the thinking is folded above the answer.

Building by hand ([INSTALL.md, step 4](INSTALL.md#step-4-build-the-engine) has the commands): `& .\build.ps1 nc`
compiles each source once into `build\obj` and later recompiles only what changed; `-Jobs N` runs N compilations at a
time (default 2); `& .\build.ps1 list` shows every target. `& tools\make_dist.ps1` copies `nc.exe`,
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
| `nc bench` | fixed prompt, greedy decoding, timing statistics only |
| `nc abbench` | paired timing of several option sets on one loaded engine ([Other commands](#other-commands)) |
| `nc check` | validation against a dump of the numpy reference model ([CORRECTNESS.md](CORRECTNESS.md)) |
| `nc tokens` | prints the token ids of a formatted prompt |
| `nc logits` | teacher-forced logits of a token sequence, as a raw float32 file |
| `nc score` | teacher-forced scoring of a token sequence, as an `.npz` file |
| `nc usage` | builds or extends a usage file from recorded routing |
| `nc help` | prints every option |

## A first answer

```powershell
dist\nc.exe run --prompt "Explain in three sentences what a mixture-of-experts model is." --effort low
```

What you should see:

1. Start-up: the dense weights are loaded into VRAM and the GPU kernels compiled, then the RAM arena is pinned and
   filled, and one warm-up token is computed. On the development machine this took 16.0 s with a 21 GiB arena and
   16.1 s at default settings (medians of the 1.0.1 benchmark runs, from process start to the end of the warm-up). A
   line starting with `tiers:` reports how many experts went to VRAM, to the RAM arena and to the SSD, and how much
   RAM was available; a line starting with `cpu experts` names the CPU kernel in use (`AVX-512` or `AVX2`) and says how many expert
   threads run and where. Without an
   expert file the log says `expert file: none found` and the checkpoint is read instead.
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
| `--max-tokens N` | 512 (`run`), 2048 (`serve`, for a request that gives none) | generated tokens at most, reasoning included |
| `--temp T` | 1.0 | sampling temperature; 0 = greedy |
| `--min-p P` | 0.005 | drops tokens whose probability is below P times that of the best one |
| `--top-p P`, `--top-k K` | 1.0, 0 (off) | nucleus and top-K filters |
| `--seed S` | from the clock | give one to reproduce a run |
| `--ctx N` | 262144 | context window, in tokens. 262,144 is the largest context the engine is configured and validated for (the largest reached in generation: 258,987 tokens); the model's `params.json` allows 1,048,576 positions (`max_position_embeddings`), but the engine is not validated beyond 262,144 |
| `--ram-gb X` | available RAM minus `--reserve-gb` | size of the RAM arena, in GiB ([Using all the memory](#using-all-the-memory)) |
| `--reserve-gb X` | 3 | RAM, in GiB, left to the rest of the system when the arena is sized automatically |
| `--vram-gb X` | what the dense weights leave free | VRAM for experts (the slab), in GB |
| `--vram-reserve-mb X` | 1024 | VRAM left to the desktop and other programs; lower it only as described in [Using all the memory](#using-all-the-memory) |
| `--usage FILE` | `usage.bin` next to `nc.exe` | usage statistics, read at start-up and written back |
| `--threads N` | usable physical cores minus one (7 on an 8-core CPU) | CPU expert threads, the engine thread included. More threads than usable logical CPUs are accepted without a warning and are much slower |
| `--thread-placement on\|off` | `on` | `on`: cores taken from the process affinity mask, the first left to the system, the engine thread on the last, the other threads between. `off`: the earlier fixed placement (engine thread on logical CPU 0) |
| `--expfile auto\|v1\|off\|PATH` | `auto` | where misses are read from: `auto` = `%NC_EXPFILE%` if set, else `data\experts.ncx` in the parent folder of `nc.exe`'s folder, else in `nc.exe`'s folder; `v1` = the same file without compact records (the 1.0.1 arena exactly); `off` = the checkpoint only |
| `--expfile2 auto\|off\|PATH` | `auto` with `--expfile auto`, else `off` | the second expert file, whose [compact records](HOW-IT-WORKS.md#compact-expert-records) fill the RAM arena: `auto` = `%NC_EXPFILE2%` if set (a path, or `off`), else `data\experts2.ncx` found like the first file. Used with the AVX-512 CPU kernel, at least 3 CPU expert threads and `--rank-sum on`; otherwise, or when the file is refused, one line says why and the arena holds full records |
| `--kernel-cache auto\|driver\|DIR` | `auto` (or `%NC_KERNEL_CACHE%`) | where the compiled GPU kernels are kept: `auto` = `kernel-cache\` next to `nc.exe`, else `ChonkStream\kernel-cache` in the local application-data folder of the Windows account; `driver` = the NVIDIA driver's folder shared by every CUDA program. A `CUDA_CACHE_PATH` set in the environment is left as it is ([why](HOW-IT-WORKS.md#compiled-kernels-and-the-kernel-cache)) |
| `--save-session FILE`, `--load-session FILE` | none | see [Sessions](#sessions) |
| `--json FILE` | none | write a machine-readable report of the run (one-shot runs) |
| `--quiet` | off | no load log |

`nc help` lists everything else, including measurement switches.

### Switches of the token path (new in 1.1.0)

Each of these changes how the work is scheduled or stored, never a result: with any of them on or off, the
generated tokens and the logits are the same. The defaults are the fastest measured setting; the switches exist to
compare and to fall back.

| Option | Default | Meaning |
|---|---|---|
| `--bell on\|off` | `on` | [doorbell with queue-ahead](HOW-IT-WORKS.md#the-doorbell-with-queue-ahead): the GPU work after a layer's CPU experts is queued before they finish, behind a gate the host opens with one store. `off`: 1.0.1's order |
| `--bell-limit-us N` | 4000 | longest wait of one gate, in microseconds of GPU time; then the kernels behind it do nothing and are queued again |
| `--bell-sleep-ns N` | 0 | GPU sleep between two polls of the doorbell |
| `--bell-submit one\|two` | `one` | the GPU experts and the gated kernels in one submission, or two |
| `--bell-blocks all\|nomiss\|miss` | `all` | measurement: which layers with CPU work take the doorbell, by SSD reads |
| `--early-cpu on\|off` | `on` | start the CPU experts right after the routing, before the GPU experts are queued (identical results). `off`: they start after the GPU experts are queued, as in 1.0.1 |
| `--early-flush on\|off` | `off` | submit a layer's routed sum and the kernels after it as soon as the CPU rows are written (the doorbell supersedes it) |
| `--gap-probe on\|off` | `off` | measurement: GPU idle time around the kernels after the CPU experts, printed with the time breakdown |
| `--ffn1 on\|off` | `on` | [dense feed-forward layers and shared experts in one launch](HOW-IT-WORKS.md#dense-feed-forward-layers-in-one-launch), their second matrix stored by columns. `off`: two launches |
| `--head2 on\|off` | `on` (with `--pack12 on`) | [two-pass output head](HOW-IT-WORKS.md#the-two-pass-output-head). `off`: one full pass |
| `--head2-verify` | off | run the full pass after every two-pass step and stop unless both agree (slower; a check) |
| `--expfile2-verify` | off | check the checksum of every compact record read (a diagnostic) |
| `--expfile2-spot N` | 6 | compact records checked at start-up, besides the first and the last |

## Choosing how much RAM the experts get

By default the engine pins **the RAM available at start-up minus 3 GiB** (on a quiet 32 GB machine, about 21 GiB:
20.55 to 21.10 GiB in the 1.1.0 benchmark, with 23.80 to 24.29 GiB free; 1.0.1: 21.06 to 21.52 GiB with 24.34 to
24.86 GiB free). More arena means fewer misses and faster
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

On a 32 GB machine with nothing else running, the fastest configuration measured with every feature working is:

```powershell
dist\nc.exe run --ram-gb 21 --vram-reserve-mb 256                 # or serve, with the same options
.\start.bat -RamGB 21 -EngineArgs '--vram-reserve-mb 256'           # the same through start.bat
```

It gave 80.65 tokens/s against 78.50 at default settings (four prompts x 3 runs, learnt statistics:
[PERFORMANCE.md](PERFORMANCE.md#generation); 1.0.1: 72.46 against 71.39). On such an empty machine the default
arena is already about 21 GiB, so most of the gain comes from the smaller VRAM reserve: 2,784 experts in VRAM
instead of 2,528.
`-EngineArgs` passes any engine options to `start.ps1`'s engine command, split at spaces (no quoted paths).

- **`--ram-gb 21`** fixes the arena instead of letting the engine take the available RAM minus 3 GiB. Close everything
  first: the 1.0.1 measurements started with 23.3 to 24.5 GiB available. With less, the engine reduces the arena or
  stops with the largest `--ram-gb` that would work; use the default instead.
- **Above 21 GiB** generation gained a little more with 1.0.1 (prompt `code`: 68.99 tokens/s at 22 GiB against
  67.42 at 21 GiB, and 69.81 at 22.5 GiB; 1.1.0 gave 75.43 at 21 GiB and was not measured above), but long prompts
  can no longer count on the full-size reader of the ingestion pass. With 1.0.1 at 22 GiB a 4,113-token prompt still went through
  the pass with 1.94 GB of RAM left at the lowest; with a little less free RAM, or a longer prompt, 1.1.0 falls back
  to a [smaller reader](HOW-IT-WORKS.md#the-graded-ingestion-reader), and when even the smallest does not fit the
  prompt is fed token by token, about ten times slower ([TROUBLESHOOTING.md](TROUBLESHOOTING.md#while-it-runs)).
  Longer prompts at 22 GiB were not tried.
- **`--vram-reserve-mb 256`** leaves 256 MB of VRAM to the rest of the system instead of 1 GB. The graphics card also
  drives the display: lower the reserve only when the engine is the only program using the GPU (no game, video
  editing or playback, other AI tools; browsers use VRAM too) and the display stays stable. On the test machine,
  whose card drives the desktop, no display or driver event occurred in any run at 256 MB; the smallest free VRAM
  seen was 0.28 to 0.34 GB. The reserve alone was worth 1.76 tokens/s (prompt `code` at 21 GiB, single runs on
  version 1.0: 64.35 at 1024 MB, 65.22 at 512, 66.11 at 256); below 256 MB nothing more was gained (22 GiB: 67.38 at
  256, 67.43 at 192, 67.29 at 128). Go back to the default at the first flicker or "display driver stopped
  responding" message, and keep it on a machine where other programs may take VRAM while the engine runs: during
  development, filling the VRAM from a second program once froze the machine.
- **`--ingest-keep-gb X`** (default 1.5, at least 0.5) is the RAM that must stay available while the pass of a long
  prompt runs. At 21 GiB the pass of a 66,066-token prompt kept at least 2.71 GB available, so the default is enough.
  A lower value lets the pass run with an even larger arena but leaves Windows almost no free memory; it was not
  measured.
## Long contexts

The engine's context window is 262,144 tokens by default (`--ctx`), the largest context it is configured and
validated for; the largest context reached in generation is 258,987 tokens (below). The model's configuration file
(`params.json`, `max_position_embeddings`) allows 1,048,576 positions; the engine is not validated beyond 262,144. The attention caches use FP8 by default (`--kv fp8`): 648
bytes per token and attention layer, about 1.3 GiB of VRAM for a full window (5 GiB with `--kv fp32`). They grow
with the conversation and take their VRAM from the expert slab, so a long conversation runs slower than a short one;
the slab grows back at the next conversation (`/reset`). Measured effect: [PERFORMANCE.md](PERFORMANCE.md#context-length).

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
| `--ingest-threads N` | 4 | RAM records converted in parallel |
| `--ingest-keep-gb X` | 1.5 | GB of RAM that must stay available while the pass runs, after the host memory it plans (0.7 to 0.9 GB with the default reader); at least 0.5. With less, smaller readers are tried (below); when none fits, the prompt is fed token by token and a warning says so |
| `--ingest-budget graded\|fixed` | `graded` | `graded`: when the default SSD reader of the pass (8 reads in flight x 24 buffers x 8 records) does not leave `--ingest-keep-gb` available, the readers 8 x 16 x 8, 8 x 12 x 4 and 4 x 8 x 2 are tried before the prompt is fed token by token ([details](HOW-IT-WORKS.md#the-graded-ingestion-reader)); `fixed`: the default reader or none, as in 1.0.1 |
| `--ingest-io I,B,R` | none | fixes the pass's SSD reader (reads in flight, buffers, records per buffer); never changed by `graded` |
| `--ingest-heat legacy\|exact\|mix` | `legacy` | how the prompt's routing counts in the expert placement used after the pass: `legacy` as in 1.0.1; `exact` the decay that token steps would give; `mix` = `exact` blended with the prompt's flat counts. The generated tokens do not depend on it |
| `--ingest-heat-alpha X` | 0.75 | the blend of `mix`, in [0, 1]; refused with the other modes |
| `--heat-snapshot FILE` | none | diagnostic: writes the placement and heat before the slab refill of every pass (overwritten each time) |
| `--kv fp32\|fp8` | `fp8` | format of the attention caches |
| `--no-grow` | off | allocate the caches of `--ctx` tokens up front |

`nc check`, `nc logits` and `nc score` feed token by token by default (`nc logits --ingest pass` sends the rows
before `--from` through the pass). The threshold of 150 tokens was chosen during development, from measurements of the pass against an earlier token path;
on the release engine a 1,020-token prompt reaches its first token 3.0 times sooner through the pass (5.7 s against
16.9 s), and the crossover was not measured again.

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
- **First start after installation.** The GPU kernels are compiled at run time and kept in `kernel-cache\` next to
  `nc.exe` (`--kernel-cache`). The first start after installation, or after an update of the engine or of the NVIDIA
  driver, compiles them: about 3 s more at start-up and about 8.6 s more on its first long prompt (measured at
  `--ram-gb 17`). Later starts are not affected, whatever folder `nc.exe` is started from (in 1.0.1 every
  start from a new folder paid it again; [details](HOW-IT-WORKS.md#compiled-kernels-and-the-kernel-cache)).
- **Right after a long prompt** the first generated tokens are slower: the pass borrowed the expert slab's VRAM and
  the slab fills again as generation goes on ([PERFORMANCE.md](PERFORMANCE.md#prompt-ingestion)).

Verified at length: a 258,924-token prompt (fed in two processes through a session) followed by 64 generated tokens
at 258,987 tokens of context, with 1.36 GB of FP8 caches (1.0.1 at `--ram-gb 21 --vram-reserve-mb 256`; also with
version 1.0 at 17 GiB); 130,407 tokens in one process (17 GiB).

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
- A session file contains the conversation's token ids, that is its text. Treat it like the conversation itself.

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
- `ingest`: how the prompt was ingested (`result`: `pass`, `token_steps` for a prompt below the threshold, `not_run`
  when the pass was refused, with the reason in `note`, or `cancelled`), its time and rate, and the smallest RAM
  available during the pass (`ram_avail_min_gb`);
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
- `nc abbench --configs "A: OPTIONS; B: OPTIONS" --convs "NAME|PROMPT_FILE|SEED|EFFORT[;...]" [--order ABBA]
  [--rounds R] [--max-tokens N]` (new in 1.1.0): paired timing of option sets on one loaded engine. The model loads
  once; the state of the tiers (placement, slot contents, usage statistics) is saved after a warm-up and restored
  before every run, so each run replays the same conversation from the same state. It prints, per run, tokens/s, ms
  per generated token, SSD misses, the hash of the generated ids and the CPU time of other processes (runs above
  `--max-foreign` seconds, default 3, are marked disturbed and left out), then medians and the paired difference to
  configuration A. A configuration may only set options that can change on a loaded engine (the switches of the
  token path above, `--lookahead`, `--rebalance` and the like, `--threads`); the arena, the expert files, `--pack12`,
  `--kv` and `--rank-sum` are fixed for the process: compare those with one process per run. `abbench` never writes
  the usage file. `nc help` lists every option.

## The local server

```text
nc serve [--port N] [--host ADDR] [--allow-remote] [--api-key K] [--queue N] [--model-name ID]
         [--max-tokens N] [--quit-on-stdin] [memory and model options as for nc run]
```

```powershell
dist\nc.exe serve --quit-on-stdin
```

Once the model is loaded it prints `serve: http://127.0.0.1:8080/ (model mistral-5-nano, context 262144, queue 4)`.
Open that address for the engine's built-in chat page, or send requests (example below). Type `quit` in its window
to stop it cleanly; the usage file is saved on a clean stop. `start.ps1` runs it with `--page web\chat.html`, the
full chat page with its statistics strip, and the banner then ends with `page from --page`. (`web\relay.py` serves
the same page in front of an older engine without `--page`; `start.ps1` uses it only then.)

| Option | Default | Meaning |
|---|---|---|
| `--port N` | 8080 | TCP port (0 = any free port) |
| `--host ADDR` | 127.0.0.1 | bind address; any non-loopback address is refused unless `--allow-remote` is given |
| `--allow-remote` | off | accept connections from the network. Set an API key if you do this |
| `--api-key K` | none | required as `Authorization: Bearer K` on `/v1/*`; also read from `NC_API_KEY` |
| `--queue N` | 4 | requests that may wait behind the running one; beyond that the server answers 503 |
| `--model-name ID` | `mistral-5-nano` | the model id the API reports |
| `--max-tokens N` | 2048 | `max_tokens` of a request that gives none |
| `--page FILE` | the built-in page | serve FILE at `GET /` instead: read once before the model loads, at most 4 MB, UTF-8, not empty, else the server refuses to start with one line; same headers and content security policy as the built-in page |
| `--quit-on-stdin` | off | stop cleanly when `quit` is typed or standard input ends |

The server uses the same defaults as `nc run` (FP8 caches, 12-bit packing, `--ingest auto`).

### A request from PowerShell

One request to `POST /v1/chat/completions`. The answer is UTF-8, which Windows PowerShell 5.1 must be told explicitly:

```powershell
$body = @{ messages = @(@{ role = 'user'; content = 'Hello! Who are you?' }); max_tokens = 300 } | ConvertTo-Json -Depth 5
$w = Invoke-WebRequest -UseBasicParsing -Uri http://127.0.0.1:8080/v1/chat/completions -Method Post `
        -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($body))
([Text.Encoding]::UTF8.GetString($w.RawContentStream.ToArray()) | ConvertFrom-Json).choices[0].message.content
```

Under `start.bat` the same API answers on the chat page's port.

### Routes

| Route | Answer |
|---|---|
| `GET /` | a self-contained chat page (the built-in one, or the `--page` file) |
| `GET /health` | `{"status":"ok","model":...,"busy":bool,"queued":n,"engine":{...}}`, no key needed ([live statistics](#live-statistics)) |
| `GET /v1/models`, `GET /v1/models/<id>` | the model list, the model object |
| `POST /v1/chat/completions` | chat completion, as one JSON answer or as server-sent events (`"stream": true`) |

### Request fields of `/v1/chat/completions`

| Field | Accepted |
|---|---|
| `messages` | required; roles `system` (or `developer`), `user`, `assistant`; `content` a string, null, or an array of text parts. An assistant message may carry `reasoning_content` |
| `max_tokens`, `max_completion_tokens` | integer >= 1; capped by the context length |
| `temperature` | 0 to 2 (default 1.0) |
| `top_p` | above 0, up to 1 (default 1.0) |
| `seed` | integer |
| `stream`, `stream_options.include_usage` | booleans |
| `reasoning_effort` | `low`, `high` (default), `max` |
| `top_k`, `min_p` | extensions, same meaning as on the command line (`min_p` default 0.005) |
| `n`, `stop`, `presence_penalty`, `frequency_penalty`, `logprobs`, `tools`, `response_format`, `logit_bias` | accepted only with their neutral value; otherwise 400 |

The request body must be UTF-8 (a `charset` other than `utf-8` in its `Content-Type` is refused). The answer follows
the OpenAI layout: `choices[0].message.content`, plus `reasoning_content` when the model reasoned; `finish_reason` is
`stop` or `length`; `usage` gives `prompt_tokens`, `completion_tokens`, `prompt_tokens_details.cached_tokens` (prompt
tokens reused from the previous state) and `completion_tokens_details.reasoning_tokens`. JSON answers are UTF-8 sent
as `application/json`; Windows PowerShell 5.1 misreads accents and typographic quotes with `Invoke-RestMethod`, so
decode them explicitly as in the [example above](#a-request-from-powershell). Errors are `{"error":{"message","type","param","code"}}` with an
HTTP status of 400, 401, 403, 404, 405, 413, 415 or 503; a prompt longer than the context gives 400
`context_length_exceeded`. Not supported: tool and function calls, images, several choices per request.

### Live statistics

The engine publishes its counters after every generated token and at the end of every answer; the chat page's strip
reads them. They cost nothing measurable (17.84 ms per token without polling, 18.00 with about 12,000 `/health`
requests per second).

- `GET /health` → `engine`: integers, cumulative since start, in this order: `uptime_ms`, `tokens_generated`,
  `expert_lookups`, `vram_hits`, `ram_hits`, `ssd_loads`, `ssd_bytes_read`, `experts_in_vram`, `experts_in_ram`,
  `experts_total`, `vram_used_bytes`, `vram_total_bytes`, `ram_experts_bytes`. `uptime_ms` is the time of the last
  publication, so it does not advance while the engine is idle or ingesting a prompt; the object is absent until the
  first publication.
- Each answer's `usage.engine` (the JSON answer, or the last chunk of a stream; absent from a cancelled answer):
  `prompt_ms`, `generation_ms`, `tokens_per_second` (completion tokens minus one, divided by the generation time),
  `ingest` (how the new part of the prompt was ingested: `pass`, `token_steps` below the threshold, or `not_run` when
  the pass was refused, then with the reason in `ingest_note`), `expert_lookups`, `vram_hits`, `ram_hits`,
  `ssd_loads`, `ssd_bytes_read` (generation only), `experts_in_vram`, `experts_in_ram`, `experts_total`,
  `vram_used_bytes`, `vram_total_bytes`, `ram_experts_bytes`. With `--provider direct` only the three timings and
  `ingest` are sent.

The share of experts served from memory is `(vram_hits + ram_hits) / expert_lookups` of the same window.

### Behaviour to know

- **One generation at a time.** Other requests wait in the queue. A client that disconnects is detected before every
  token, and before every block of a prompt ingestion, and frees the engine (measured: within 53 to 84 ms; a
  cancelled ingestion resets the conversation state).
- **Conversation reuse.** The server keeps the state of the last conversation. A request that extends it only pays
  for the new tokens (verified: 120 of 133 prompt tokens reused on a second turn, 177 of 187 on a third, with the same
  answers as from a fresh state). For this the client must send back the assistant's `reasoning_content` of earlier
  turns unchanged; a client that drops it, or edits an earlier message, pays for the whole prompt again (never a
  wrong answer; measured: 642 tokens ingested again in 3.3 s).
- **Local by default.** With a loopback address, requests whose `Host` header is not local are refused (403).
- **Stopping.** Stop the server with `quit` (`--quit-on-stdin`): the usage file is saved on a clean stop. The Ctrl+C
  and window-close paths of `nc serve` exist but were not exercised by the tests.
- The API was tested with the project's own client and test suite, not with an OpenAI client library.
