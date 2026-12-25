# Benchmarks

This folder holds the benchmark suites of ChonkStream (`nc.exe`): the scripts that produced the speed tables of the main README, and
everything you need to measure the engine on your own machine and compare your numbers with ours.

**To repeat the published figures**, use the suite of [real use](#real-use). For a first look at a PC:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File bench\run_bench.ps1 -Engine dist\nc.exe -Checkpoint D:\models\nano
```

That is the quick profile: about 6 to 7 minutes by the script's estimate, one run per configuration and one small run
of every scenario. It ends with `summary.md`, a set of tables in the new folder under `bench\results\`.

| File | What it is |
|---|---|
| `run_bench.ps1` | runs the scenarios below, one engine process at a time, and keeps every run's report and resources |
| `real/` | the suite of [real use](#real-use) (`run_bench.ps1 -Profile real`): coding, chats, documents, an agent, long contexts and long answers |
| `summarize.py` | turns a results folder into `summary.md` / `summary.json`, and can update the README's table block |
| `longctx.py` | assembles the long prompts (and their token ids) from the repository's own source files |
| `chatids.py` | turns a multi-turn conversation prompt into token ids in the engine's own chat format |
| `plot.py`, `make_architecture.py`, `figures.json`, `published.json` | draw the charts and the architecture figure of the documents; `figures.json` holds the newest measured values (`real_use`: 1.6.0), `published.json` the points of earlier ones |
| `sim12gb.ps1` | a trial, not a benchmark: the engine on a 16 GB card as if it had 12 GB, tokens compared with known hashes |
| `prompts/` | the short prompts (original texts, MIT, see `prompts/README.md`), their seeds, sets and domains |

## Real use

A short prompt and 256 tokens say little about a working day. This suite measures what a person waits for: a coding task with its
files, a chat, a long manual, an agent that calls tools, answers of thousands of tokens, contexts up to 256K and beyond.

```powershell
# everything, 2 h 37 min on the reference machine; stop it when you like, and start the same command again to go on
powershell -NoProfile -ExecutionPolicy Bypass -File bench\run_bench.ps1 -Profile real -Engine dist\nc.exe -Checkpoint D:\models\nano

# one part
powershell -NoProfile -ExecutionPolicy Bypass -File bench\run_bench.ps1 -Profile real -Scenarios coding -Engine dist\nc.exe -Checkpoint D:\models\nano
```

The tables are written to `bench\results\real\real.md` after every call, with what is missing named at the end. The results of version 1.6.0
are in [docs/PERFORMANCE.md](../docs/PERFORMANCE.md#real-use-version-160).

**Before you start**, step by step:

1. The engine with both faster files ([how](../docs/INSTALL.md#the-faster-files-whenever-you-want)); without them it also works, and is slower.
   Python 3.8 or later; numpy only for the quality table.
2. A quiet PC with at least 20 GiB of RAM available; the scenarios with `--ram-gb 20` need 23.5. About 400 MB of disk for the results.
3. To measure the settings with learnt statistics too, make them once and give the file with `-UsageFile`:
   `bench\run_bench.ps1 -Profile standard -Scenarios coldwarm -OutDir bench\results\teach ...`, then
   `-UsageFile bench\results\teach\work\usage_warm.bin`.
4. Compare with the published tables: same scenario, same settings, and look at the RAM available before a run.

| Scenario | What it runs | Runs |
|---|---|---|
| `coding` | three tasks with their source files: C++ (13,000 tokens), Python (12,300), JavaScript (10,100). The model answers to its own end, at most 8,192 tokens | 3 each, every run with its own seed |
| `depth` | one question behind 4K, 16K, 64K, 128K and 256K tokens of source code, at most 4,096 tokens of answer | 2 each, two seeds |
| `chat` | two conversations of six questions, English and French | 2 each |
| `agent` | two sessions with six tools on a project of about ten files, three requests each, up to 45 answers or 7 minutes | 2 each, two seeds |
| `document` | four questions about a manual of 56,000 tokens | 2 |
| `settings` | the coding tasks with the speculative head, with learnt statistics, and with `--ram-gb 20 --vram-reserve-mb 256`; the contexts with the speculative head; the chats with learnt statistics | 2, the last two 1 |
| `everyday` | the ten held-out prompts of `prompts/`, answered to the end | 1 each |
| `synthetic` | the fixed form of other engines: pp512, pp2048, tg128, and both behind 4K to 128K tokens | 5; at depth 1 |
| `beyond` | the question of `depth` behind 512K tokens, with `--ctx 524288` | 1 |
| `quality` | the default FP8 attention cache against fp32 on two texts of 8,192 tokens: perplexity, KL divergence, first choice | 1 |
| `history` | the four short prompts of the earlier versions, to compare versions | 2 each |

**The rules, written before the first run.**

- **The headline** is the speed of `coding`: all generated tokens of its nine runs, thinking included, divided by the time they
  took. Default settings, a fresh installation without learnt statistics, speculative head off. It is never given alone: beside it stand
  the length of the prompts, the time to the first token, the speed with the waiting included, and the speed of the other work, also
  when that is lower.
- **Every run is a new engine process** and goes through the local server, like the chat page. There is no warm-up inside a run.
  One start before the series is not recorded, because the GPU programs are compiled in it.
- **Default settings mean the PC as it is.** RAM is freed (`-FreeRamScript`) only for a fixed `--ram-gb`, and those runs come last. A
  run at default settings needs 20 GiB of available RAM on a PC with 32, one with `--ram-gb N` needs N + 3.5.
- **A run is left out** when the engine failed, when other programs used more than one processor core on average, when GPU programs were
  compiled in it, or when other programs held the graphics memory that the context needed. Then it is made again, at most twice.
  The report names it with its figure. Nothing is left out for its speed, with one limit: an answer that is not complete after at least
  15 minutes counts as a failure of the engine, and is named as one.
- **Seeds are fixed** and sampling is at its defaults. The nine runs of `coding` are nine different answers, not three answers timed three
  times. The same prompt and seed give the same tokens in every setting; the report counts it, and compares settings on the same answers only.
- **A folder that was begun is kept.** When the suite itself has to be repaired and a new folder is needed, the results say so.
- **The engine is never ended by force.**

**What the first series (1.6.0) taught about the suite itself.** The scenarios stay as they are, so that later versions can be compared:

- 8,192 tokens were too few for the coding tasks: all nine answers were cut while the model was still thinking. The headline is a speed
  of thinking, and the suite does not give the time to a finished answer.
- 4,096 tokens were too few for the agent: an answer that is cut in its thinking ends the request, and 11 of 12 ended so. The sessions
  give the speed of such requests, not the success of an agent.
- One unrecorded start does not compile every GPU program: four runs were left out for this and made again.
- `--ram-gb 20` gave the experts as much RAM as the default did on that day. The suite does not measure the effect of more or less RAM; the
  memory sweep of the [standard suite](#1-what-the-standard-suite-measures-and-why) does.
- After the series three sentences and three column names of the report were corrected (it had called cut answers "answered"), and one
  rounding: a coding request took 73 s in the median, not 74.

**The texts** are in `real/texts`, under the licence of the repository, each checked by its SHA-256 before it is used:

- The tasks, the chats and the questions were written for this suite on 25 December 2026, after the engine's
  [library of routings](../docs/PERFORMANCE.md#the-library-of-routings), its guess map and the learnt statistics were made.
- Source and manual are those of this project as they were on that day. They are frozen in the folder, so that later versions
  read the same words.
- `python bench\real\real.py texts` looks for the longest run of words that a text shares with the texts behind the statistics. It is at
  most 5 words in the tasks and chats, and 11 and 10 in the source and the manual: the name of a tool that also stands in a comment there.
- What this does not show: a subject can be similar without sharing words. And the reading of long prompts was developed with
  source code of this project; the statistics never saw it, the developers did.

**Reading the tables.** *First token* is counted by the client, from sending the request to the first piece of text; with this
model that is the thinking. *First word after the thinking* is where the answer itself begins. *Generation tokens/s* is the engine's own
figure: tokens after the first, divided by their time; `by_client` in `real.json` is the same by the client's clock. *With the waiting* is
all tokens by the whole time of the requests, reading the prompt included. Several answers count as one: all tokens by all the time. *Pauses* are the
times between two pieces of text, which hold up to four tokens each. *Speed along an answer* uses the engine's token counter,
read four times a second.

The agent works in memory: nothing that the model writes is run or saved, except in the answers file. It cannot run tests, only
check the syntax of a Python file. The answers are kept beside the figures (`raw/*.answers.json`), so that anybody can see what was generated.

| Option | Default | Meaning |
|---|---|---|
| `-Scenarios` | all | the parts to run, separated by commas |
| `-OutDir` | `bench\results\real` | the folder, continued when it exists. It belongs to one engine and one machine |
| `-UsageFile` | none | learnt statistics for `settings` and `history`; without it these runs are left open. `-Scenarios coldwarm` of the standard suite makes such a file (`work\usage_warm.bin`). Your own `usage.bin` is never touched |
| `-MaxMinutes` | no limit | ends the call after the last step that fits; exit code 3 means "start it again" |
| `-FreeRamScript` | none | a script that defines `Invoke-FreeRam` |
| `-ExpertFile`, `-ExpertFile2`, `-Python`, `-BusyCores`, `-GpuLockScript`, `-DryRun` | | as below. Every other option is refused |

`python bench\real\test_real.py` tests the suite with a stand-in for the engine, without a graphics card.

## 1. What the standard suite measures, and why

`nc` keeps the model's dense weights and the most used experts on the GPU, more experts in a pinned RAM "arena",
and reads the rest from the SSD when the router asks for them. Which expert goes where is decided from usage
statistics that the engine learns and keeps in a usage file. Its speed therefore depends on the prompt, on how much
RAM you give it, on the length of the context and on the statistics it starts from. Each scenario isolates one of
these.

| Scenario | What it runs | What it tells you |
|---|---|---|
| `gen`: generation speed | each standard prompt with its fixed seed, a fixed number of generated tokens, default engine settings (plus `-EngineArgs`, if given), the RAM arena of `-RamGb` | tokens per second, milliseconds per token (mean, median, 99th percentile), SSD misses per token, time to first token, model load time |
| `memory`: memory sweep | the `code` prompt at several RAM arenas (`--ram-gb`), plus the engine's own default | what to expect when you can spare less (or more) RAM: speed falls as more experts must be read from the SSD |
| `context`: long context | prompts of about 1K, 4K, 16K, 64K and 128K tokens (depending on the profile), then a few generated tokens | how fast a long prompt is ingested, the time to the first token, and the generation speed once the context is long |
| `shapes`: fixed request shapes | three typical requests: about 4,000 prompt tokens and 128 generated, 16,000 and 512, 64,000 and 256 | what one request of that size costs end to end: exact prompt tokens, ingestion rate, time to first token, generation rate, total time. Exactly the requested number of tokens is generated (section 5) |
| `heldout`: held-out prompts | ten prompts written for this test (code in two languages, mathematics, science, conversation, French, summary, JSON, poem, advice) that no usage statistics have ever seen, from the statistics a new installation starts with, next to the standard prompts | how well the expert placement generalises to text it was not tuned on |
| `domain`: domains | every prompt of the run grouped by domain, plus a real multi-turn conversation | whether some kinds of text (code, mathematics, conversation, French, ...) are faster or slower |
| `coldwarm`: cold and warm starts | one held-out prompt from no usage file (cold), and from statistics learnt by a few teaching runs of other prompts (warm); the first 100 tokens apart from the rest | how much the first conversation of a new installation, and the first tokens of a new topic, cost |
| `determinism` | the same prompt and seed several times, at two different RAM arenas (and from different statistics) | that the generated token ids are identical: placement of the experts never changes a result |
| `session` | a run saves its session halfway through generation; a new process, with another RAM arena, loads it and continues | that the continuation is identical to the uninterrupted run, and how long saving and loading take |

Every run, whatever its scenario, also records its **resources**: peak RAM of the engine process, peak commit,
the RAM arena and whether it is pinned, the engine's VRAM, the peak VRAM used and the smallest free VRAM, the bytes
read by the process and the expert bytes the engine read from the SSD, per run and per generated token (section 5,
"Resources").

All runs use the engine's machine-readable run report (`nc run --json`, or `nc bench --json` for the shapes); the
suite adds the latency percentiles printed by the engine, the process counters and a few samples taken around and
during each run.

## 2. Requirements

- Windows 11 (Windows 10 was not tried) with Windows PowerShell 5.1 (built in) or PowerShell 7.
- `nc.exe` built from this repository (main README, "Quick start") with the NVRTC DLLs next to it (the `dist\`
  folder has them; otherwise set `NC_NVRTC` as for any use of the engine), and the model folder (`params.json`,
  `tekken.json` and the `*.safetensors` shards). The derived expert file `data\experts.ncx` (see [docs/INSTALL.md](../docs/INSTALL.md#step-5-build-the-expert-files-recommended), step 5) is
  optional; the engine uses it when it finds it, and runs are faster with it. So is the second expert file
  `data\experts2.ncx` of 1.1.0 (compact records in the RAM arena, built from the first, same step of the installation
  guide; used only with the AVX-512 CPU kernel). The summary records whether each was in use.
- Python 3.8 or later on the PATH (`python` or `py`), standard library only. Without it the context and shapes
  scenarios and the conversation prompt are skipped, and you run `summarize.py` yourself.
- Free memory: the RAM arena of the runs plus `-RamMarginGb` (4.5 GB by default: 17 + 4.5 = 21.5 GB with the default
  arena; 1.5 GB more for prompts of 32K tokens and longer), and about 7.5 GB of free VRAM. `nvidia-smi` (installed with the NVIDIA driver)
  is used to read the VRAM and the GPU model.
- About 3 GB of free disk space for the results folder (the session scenario writes a session file there for a
  moment).

The script checks all of this before the first run. If memory is short it waits up to two minutes, then stops
with a message saying what to close or which option to lower: it never starts a run that would push Windows into
swapping. During the runs it re-checks the free RAM before each one.

## 3. Profiles and duration

| Profile | Runs | Duration on the reference machine | Use it for |
|---|---|---|---|
| `quick` (default) | 17 runs: 2 prompts x 1 run, 128 tokens; one memory point; one determinism run; 1K and 4K context; the 4K / 128 shape; 2 held-out prompts; the conversation; one cold and one warm run after 2 teaching runs | about 6 to 7 minutes, the script's estimate (15 runs without a usage file, 17 with one; an engine without `--ingest` spends about 3 of them on the two 4K prompts, token by token) | a first look, checking that everything works |
| `standard` | 4 prompts x 3 runs, 256 tokens; memory sweep 6 / 12 GB / main / engine default; context 1K, 4K, 16K; the three shapes; 10 held-out prompts (and the 4 standard ones) from a fresh start, and from the main usage file; the conversation x 3; cold and warm x 2, each split at 100 tokens, after 8 teaching runs; one session pair | 30 to 34 minutes measured on the reference machine (69 runs without a usage file, 83 with one; the script estimates 36 to 41) | numbers worth comparing or publishing |
| `full` | 4 prompts x 5 runs, 512 tokens; sweep 4 / 6 / 9 / 12 / 15 GB / main / default; context up to 128K; the shapes x 2; the held-out prompts x 2; cold and warm x 3; two session pairs | about 2 hours, the script's estimate (not run) | a complete picture of one machine |

The reference machine: NVIDIA GeForce RTX 5070 Ti (16 GB), AMD Ryzen 7 9800X3D (8 cores), 32 GB DDR5, Sandisk PC
SN5100S 1 TB NVMe SSD, Windows 11. The script prints its own estimate before starting; `-DryRun` prints the whole plan and runs nothing.

Long prompts and engine versions: an engine whose usage text lists `--ingest auto|pass|steps` ingests long
prompts with its layer-major pass (much faster than token by token); the context scenario then measures every
size of the profile, plus forced token steps (`--ingest steps`) at the small sizes for comparison, and every
shape is run. An engine without that option ingests token by token, at roughly 50 tokens per second on the
reference machine (a 4K prompt takes about 80 seconds, a 16K prompt would take 6 to 7 minutes, a 64K prompt more
than half an hour): context sizes and shapes above 4K (16K for `full`) are then skipped and listed as such in the
summary.

## 4. Running it

```powershell
# quick profile, everything automatic
powershell -NoProfile -ExecutionPolicy Bypass -File bench\run_bench.ps1 -Engine dist\nc.exe -Checkpoint D:\models\nano

# the short prompts at the largest memory setting of 1.0.1 and 1.1.0 (a 32 GB machine with nothing else running): 21 GiB arena,
# 256 MB VRAM reserve, and a 1.9 GB free-RAM margin instead of 4.5 (see -RamMarginGb below). 1.2.0 to 1.5.0: -RamGb 20 -RamMarginGb 3.5
powershell -NoProfile -ExecutionPolicy Bypass -File bench\run_bench.ps1 -Profile standard -Engine dist\nc.exe `
    -Checkpoint D:\models\nano -RamGb 21 -EngineArgs '--vram-reserve-mb 256' -RamMarginGb 1.9 -RamSweep 22.5 `
    -Scenarios gen,memory,shapes,heldout,domain,coldwarm,determinism

# the default-settings column: no memory option at all
powershell -NoProfile -ExecutionPolicy Bypass -File bench\run_bench.ps1 -Profile standard -Engine dist\nc.exe `
    -Checkpoint D:\models\nano -Scenarios gen -RamGb default

# the first measurement run of the project (17 GiB arena, every scenario)
powershell -NoProfile -ExecutionPolicy Bypass -File bench\run_bench.ps1 -Profile standard -Engine dist\nc.exe `
    -Checkpoint D:\models\nano -RamGb 17

# a machine with less free RAM: smaller main arena, custom sweep
powershell -NoProfile -ExecutionPolicy Bypass -File bench\run_bench.ps1 -Profile standard -Engine dist\nc.exe `
    -Checkpoint D:\models\nano -RamGb 10 -RamSweep 4,6,8

# only some scenarios, more repeats
powershell -NoProfile -ExecutionPolicy Bypass -File bench\run_bench.ps1 -Engine dist\nc.exe `
    -Checkpoint D:\models\nano -Scenarios gen,determinism -Repeats 5

# only the request shapes and the cold / warm comparison, with the 100-token split
powershell -NoProfile -ExecutionPolicy Bypass -File bench\run_bench.ps1 -Engine dist\nc.exe `
    -Checkpoint D:\models\nano -Scenarios shapes,coldwarm -Shapes 4096x128,16384x512 -ColdWarmFirst 100
```

`-Checkpoint` can be omitted when the environment variable `NC_CKPT` is set; `-Engine` can be omitted when
`dist\nc.exe` or `build\nc.exe` exists.

| Parameter | Default | Meaning |
|---|---|---|
| `-Engine` | `dist\nc.exe`, else `build\nc.exe`, else `nc.exe` on the PATH | the binary to measure |
| `-Checkpoint` | `%NC_CKPT%` | model folder |
| `-ExpertFile` | `auto` | `auto` = the engine's own rule (`NC_EXPFILE`, else `data\experts.ncx`); `off` = read the shards; or a path |
| `-ExpertFile2` | `auto` | `auto\|off\|PATH`, the second expert file (engines from 1.1.0): `auto` = the engine's own rule (`NC_EXPFILE2`, else `data\experts2.ncx`; when `-ExpertFile` is a path the script passes `--expfile2 auto`, because the engine turns the second file off when `--expfile` is not `auto`); `off` = full records in the RAM arena; or a path, refused with `-ExpertFile off`, with a file that does not exist or with an engine without `--expfile2`. `auto` and `off` are ignored by an engine without `--expfile2`. Recorded in `env.json` as `expert_file2_option` |
| `-Profile` | `quick` | `quick`, `standard`, `full`, or `real` ([real use](#real-use)) |
| `-Repeats` | from the profile | runs per configuration |
| `-Scenarios` | from the profile | any of `gen,memory,context,shapes,heldout,domain,coldwarm,determinism,session` |
| `-Prompts` | from the profile | standard prompt ids of `prompts/prompts.json` for the generation scenario |
| `-Tokens` | 128 / 256 / 512 | generated tokens per run (generation, memory, determinism, held-out, domain) |
| `-RamGb` | min(17, free RAM - `-RamMarginGb`) | RAM arena (`--ram-gb`) of every run except the sweep; `default` = no `--ram-gb` on those runs (the engine's own arena, what a user gets with no option; 12 GB must be free) |
| `-RamMarginGb` | 4.5 | RAM that must be free beyond the arena before a run (at least 1.5; prompts of 32K tokens and more need 1.5 GB more); lower it only on a machine with nothing else running. Recorded in `env.json` (`ram_margin_gb`) and printed in the settings of `summary.md` |
| `-EngineArgs` | none | extra engine options added to every run, in one string, e.g. `'--vram-reserve-mb 512'`; recorded in `env.json` (`engine_args`, a list) and printed in the settings, the generation section and the README block of `summary.md`. Figures measured with extra options are not default-settings figures: say which options they used |
| `-RamSweep` | from the profile | sweep points besides `-RamGb`; `default` = no `--ram-gb` (the engine takes the available RAM minus 3 GB) |
| `-ContextSizes` | from the profile | long-context sizes in tokens |
| `-Shapes` | `4096x128` (quick), `4096x128,16384x512,65536x256` | fixed request shapes, prompt tokens x generated tokens |
| `-HeldOut` | 2 prompts (quick), `all` | held-out prompt ids for the heldout scenario |
| `-ColdWarmPrompt` | `h_science` | the measured prompt of the coldwarm scenario; must be a held-out prompt |
| `-ColdWarmTokens` | 200 / 300 / 500 | its token budget |
| `-ColdWarmFirst` | 0 (quick), 100 | length of the "first tokens" window (0 = no split) |
| `-TeachRuns` | 2 (quick), 8 | teaching runs that build the warm usage file (128 tokens each) |
| `-UsageFile` | `auto` | the main usage statistics: `auto` (`usage.bin` next to the engine, if any), `none` (no file), or a path |
| `-SampleSec` | 2 | seconds between two samples of the GPU memory and of the process counters during a run; 0 = none |
| `-OutDir` | `bench\results\<date-time>` | output folder; must be new or empty |
| `-RepoRoot` | the parent of `bench\` | where `src\` is read for the long prompts |
| `-Python` | `python`, else `py -3` | Python 3.8+ |
| `-BusyCores` | 1.0 | flag a run when other programs used more CPU cores than this during it |
| `-GpuLockScript` | none | a script that defines `Invoke-WithGpuLock -Name N { ... }`: every engine call is then made inside that lock (for machines where several jobs share the GPU) |
| `-Priority` | inherited | `Normal`, `BelowNormal` or `AboveNormal` for the engine processes |
| `-DryRun` | | prints the plan and the estimated duration; runs and writes nothing |

### How runs are made comparable

- **One engine at a time.** Runs never overlap; each run is a fresh process (the model load is part of every run
  and reported separately).
- **Interleaved, not grouped.** Within each repeat the scenarios take turns (one generation run, one memory run,
  one context run, ...) and the order is reversed every other repeat, so a slow drift of the machine (heat, a
  background task) spreads over all configurations instead of penalising one. Inside the held-out scenario the two
  starts of each prompt run back to back in alternating order. The teaching runs of the coldwarm
  scenario are the exception: they come first, because the warm runs need what they learn.
- **Same starting point.** The engine learns which experts are used and keeps that in a usage file. Every run
  starts from its own fresh copy of one of three starting points, recorded in its metadata as `start`, and what it
  learns is thrown away:

  | Start | Usage file the run starts from |
  |---|---|
  | `main` | a copy of `-UsageFile` (none when there is no such file). All the generation, memory, context, shapes and domain runs, and the held-out runs' second start |
  | `fresh` | no usage file: what a new installation starts from (section 6). The held-out runs (and, in the standard and full profiles, the standard prompts again for comparison) and the cold runs |
  | `warm` | a copy of the statistics learnt by the teaching runs (section 6). The warm runs |

  The original files are never modified.
- **Fixed arena.** All runs except the sweep use the same `--ram-gb`; the arena the engine actually got is in the
  report.
- **Fixed seeds and budgets.** Each prompt has its own seed (`prompts/prompts.json`); every run of a configuration
  generates the same number of tokens (unless the model ends its answer earlier, which the seed makes repeatable;
  the fixed request shapes never stop early).

## 5. Reading the tables

`summary.md` (and the same numbers in `summary.json`) has one section per scenario. Every cell is
**median [min-max]** over the repeats of that configuration; the min-max part is left out when all runs agree to
the shown precision. `Runs 3/3` means 3 runs were used out of 3; flagged runs are left out (section 7).

| Column | Meaning |
|---|---|
| Generation tokens/s | generated tokens per second, from the second generated token to the last (the engine's `gen_tps`) |
| ms/token mean, p50, p99 | latency of each generated token (engine step + sampling): mean, median and 99th percentile. The p99 shows the tokens that waited for SSD reads |
| SSD misses/token | experts per generated token that were in neither VRAM nor RAM and had to be read from the SSD. The main driver of speed: more RAM, fewer misses |
| Time to first token s | from the moment the prompt is handed to the engine until the first token is sampled (prompt ingestion included, model load excluded) |
| Model load s | from process start to the engine being ready: dense weights to the GPU, experts to the RAM arena and VRAM, warm-up |
| RAM arena GB, Experts in RAM / VRAM | what the engine actually allocated for the requested `--ram-gb`. The arena is shown in 10^9 bytes while `--ram-gb` counts 2^30 bytes: `--ram-gb 17` gives an arena of about 18.3 GB |
| Ingestion | `layer-major pass` or `token steps`: how the long prompt was ingested |
| Ingestion tokens/s | prompt tokens per second of the ingestion (the pass's own rate when the pass ran, else the prompt rate by token steps) |
| Prompt time s | wall time from prompt hand-over to the end of the prompt (the logits of its last token) |
| Generation tokens/s after | generation speed with the long context in place |
| KV caches GB | attention-cache memory committed on the GPU at the end of the run |
| Prompt SHA-256 | first characters of the SHA-256 of the long prompt: equal values = the same text |

**Fixed request shapes.** Each shape is one request: a long prompt from the same corpus as the context scenario
(section 8), given to `nc bench --ids-file` as the token ids `nc tokens` makes of it (chat template included).
`nc bench` fed with ids has no end-of-answer stop, so it always generates exactly the requested number of tokens
(greedy sampling; `nc run` would stop where the model ends its answer). "Prompt tokens (exact)" is the number of ids
fed, "Tokens out / requested" the number generated; a shape that generated fewer is flagged `stopped early`.
"End of answer" says at which token the model's own answer ended when it did so before the requested length (the
tokens after it are still generated and timed). "Request time" is the prompt window plus the generation window of
the report, from the prompt hand-over to the last token; "Process wall" adds the model load and the exit.

**Held-out prompts.** The ten `h_*` prompts were written for this suite and have never been part of any usage file
of the project, nor of the suite's teaching runs. Their table puts them next to the standard prompts, both from the
fresh start (no usage file) and, when a usage file is given, from that main start; the "all held-out" and "all
standard" rows pool the runs. A held-out row much slower than the standard rows from the main start means the
statistics fitted the standard prompts and do not carry over; from the fresh start no prompt has an advantage.

**Domains.** Every short run of the main arena and token budget is grouped by the `domain` of its prompt in
`prompts/prompts.json` (code, mathematics, conversation, French, creative writing, science explanation,
summarisation, structured output, practical advice). The conversation domain includes `chat`, a real multi-turn
conversation (three user and two assistant turns) given to the engine as token ids in its own chat format
(`chatids.py`, section 8).

**Cold and warm.** One held-out prompt (`-ColdWarmPrompt`) is run cold and warm (section 6). The run report has no
per-token times, so with `-ColdWarmFirst 100` each start is run twice with the same seed: once for 100 tokens and
once for the whole budget. Both generate the same first 100 tokens (checked on the ids), so the rate of the tokens
after the first 100 is (tokens of the long run - 100) / (generation time of the long run - that of the short run),
and the SSD misses per token likewise. The "Conversations in the usage statistics" column is the engine's own count
at the end of the run: the teaching runs that built the warm file **plus the measured run itself** (2 teaching runs
show 3); "none" for the cold runs, which load no file.

**Resources.** One row per configuration; each figure comes from the source below. The engine's own report is used
wherever it has the figure; the process counters and the GPU samples fill in what it lacks.

| Column | Source |
|---|---|
| Peak RAM (working set) GB | the engine process, read through its handle when it ends (`PeakWorkingSetSize`); the pinned RAM arena is part of it |
| Peak commit GB | the same call (`PeakPagefileUsage`): private memory committed by the process, pinned or not |
| RAM arena GB, pinned | the run report: `effective.ram_arena_gb`, `effective.memory_locked` |
| Engine VRAM GB | the run report at the end of the run: dense model + expert slab (`vram_gb`) + attention caches (`effective.kv_committed_gb`) |
| Peak VRAM used GB | sampled every `-SampleSec` seconds with `nvidia-smi` (whole GPU, minus what was in use just before the run; MiB converted to 10^9 bytes like the engine's figures): the report has no peak. A short peak between two samples can be missed, and another program's VRAM during the run is counted |
| Min free VRAM GB | the smallest of the samples, the free VRAM the engine saw at the end (`effective.vram_free_gb_end`) and during a layer-major pass (`ingest.vram_min_free_gb`) |
| Process reads GB | the process' I/O counters (`ReadTransferCount`): every byte it read, model load included, from the disk or from the Windows file cache |
| Engine SSD reads GB | the engine's own counters: expert reads during the prompt (`tiers_prefill.ssd_bytes_read`), the layer-major pass (`ingest.bytes_read`) and the generation (`tiers.ssd_bytes_read`); the start-up fill of the arena is not counted |
| SSD MB/token | `tiers.ssd_bytes_read` / (generated tokens - 1): expert bytes read from the SSD per generation step, misses and prefetches together (so it is larger than SSD misses/token x the size of one expert) |

The same figures, run by run, are in `runs/<run>.meta.json` (`resources`) and in `summary.json` (`runs[].resources`).

The **determinism** table groups runs with the same prompt, seed, token budget and ingestion option, whatever
their arena and starting statistics. "Same tokens: yes" means every run of the group generated exactly the same
token ids (compared through a hash of the ids). A "NO" there is a bug worth reporting. Note that `--ingest pass` and
`--ingest steps` are different computations of the prompt and are not expected to give bit-identical results; they
are never grouped together.

The **sessions** table compares the tokens generated after reloading a session in a new process with the second
half of the uninterrupted run.

## 6. Usage statistics: fresh installation, cold and warm

**What a fresh installation starts from.** The engine reads its usage statistics from `usage.bin` next to `nc.exe`
(`--usage` overrides it) and writes them back at the end of every run. The published repository ships **no usage
file** (`*usage*.bin` is excluded from the tree, and the `build\` folder where the project's own files live is not
published). A new installation therefore starts with no statistics: the engine places the experts by a fixed rule
(blocks in ascending order, `--first-placement id`) and learns from the first conversation on. With 8 or more
recorded conversations it switches to the placement by conversations (`--place-by conv`). In this suite "fresh" and
"cold" both mean exactly that state: no usage file.

**Warm, and why the measured prompt never teaches it.** The warm statistics are built by the teaching runs
(`-TeachRuns`, 128 tokens each) of the standard prompts (`code`, `fr`, `story`, `math`, `chat`, in turn, with a new
seed on every round). They start from no file and all update the same file, which is frozen after the last one;
every warm run starts from its own copy of the frozen file, so nothing it learns reaches the next one. The measured
prompt is a held-out prompt; the script refuses a measured prompt that is a teaching prompt or has the same text as
one (compared by SHA-256), and `coldwarm.json` records the teaching runs, the prompts' hashes and the file's hash.

**Cold after a reboot.** The engine reads experts (misses during generation, prefetches, the start-up fill of the
RAM arena and VRAM, the layer-major pass) with unbuffered I/O (`FILE_FLAG_NO_BUFFERING`), from the expert file or
from the shards: the Windows file cache never holds an expert, so those reads cost the same in the first run after
a reboot as in any other run, and repeating a run does not warm them up. Only the dense weights (about 6 GB, read
once at start-up through ordinary buffered reads) can be served from the file cache by a later run. After a reboot,
expect a longer **model load** on the first run and the same generation speed; the suite's "cold" is about the
usage statistics, not about the operating system's cache. The "Process reads GB" column counts both kinds of read.

## 7. What makes a run unreliable

The suite does not silently drop anything: a doubtful run stays in the folder, is left out of the statistics, and
is listed under "Flagged runs" with the reason.

| Flag | Cause | What to do |
|---|---|---|
| `busy: other programs used N CPU cores during the generation` | the run report shows that other processes took more than `-BusyCores` cores on average during the prefill or the generation. The CPU evaluates the RAM experts, so any other load slows the engine | close browsers, IDE indexers, updates, cloud sync; run again |
| `GPU busy before the run` | the GPU was more than 30 % busy just before the run (a video, a game, another model) | close it |
| `little free VRAM before the run` | another program held VRAM, so the engine got fewer expert slots | close it |
| `engine status degraded (...)` | the engine reports a configuration that is correct but slower than it should be: the expert file found but not used, the usage file ignored, or the RAM arena not pinned | read the reason; for "not pinned", free more RAM |
| `stopped early: N of M tokens` | a fixed request shape generated fewer tokens than requested (the context was full, or the engine stopped) | look at `logs/<run>.stdout.txt` |
| `skipped: N GB of RAM free, M GB needed` | not enough free RAM before the run (waited one minute) | free RAM or lower `-RamGb` / the sweep points |
| `skipped: the teaching runs left no usage file` | every teaching run failed, so there is no warm file | look at the teaching runs' logs |
| `took longer than N s`, `engine exit code N`, `no run report` | the engine failed or hung. The suite waits and never ends it by force: a program that is killed in the middle of its work on the card can take the display driver with it. Ctrl+C stops the suite | look at `logs/<run>.stderr.txt` |
| `low free RAM at the end` | less than 1 GB of RAM was free when the run ended: Windows may have paged | free RAM |

Other things that change the numbers without being visible in a report:

- **Laptop power settings and thermal limits.** Use the mains and a performance power plan; the plan's name is
  recorded in `env.json`.
- **The file cache and a reboot.** See section 6: only the model load time is affected.
- **The kernel compile.** The engine compiles its GPU kernels at run time. From 1.1.0 it keeps them in
  `kernel-cache\` next to `nc.exe`, so only the first run after installing or updating the engine (or the NVIDIA
  driver) compiles them, whatever results folder it runs in: run the engine once before measuring. With 1.0.1 the
  compiler's cache depended on the folder the engine was started from, and the script starts every engine from the
  results folder's `work/`, so the first run of every new results folder compiled the kernels again: about 1 s more in
  its model load (the warm-up token) and 6 to 7 s more in its first long prompt (4,113 tokens: about 13.5 s instead
  of 6.9 s to the first token). The 1.0.1 ingestion figures at 21 and 17 GiB in `docs/history/PERFORMANCE-1.0-to-1.5.md` are later runs
  of their suites, or runs made after an unrecorded run from the same folder. Do not compare the time to first token
  of a compiling run with that of a later run.
- **The usage file.** Runs that start without usage statistics are slower at first. Compare numbers only between
  runs with the same `usage_start` (written in the summary) and the same start.
- **A different engine build or prompt.** The summary records the SHA-256 of the engine binary, of each prompt
  file, of each long prompt and of the conversation's ids.

## 8. Long prompts and conversation prompts

The long prompts are made from this repository's own source code, so they need no external text and can be
rebuilt identically anywhere. `longctx.py`:

1. reads every `src/**/*.h` and `src/**/*.cpp`, sorted by relative path, skipping the generated Unicode table
   `src/tok/unicode_tables.h`; each file is decoded as UTF-8, its line ends normalised to LF (a Git checkout with
   CRLF line ends gives the same text) and preceded by a header line `// ===== file: <path> =====`;
2. for each size, keeps the longest prefix that ends at a line end and whose prompt has about that many tokens
   (within 1.5 %, counted with the engine's own tokenizer through `nc tokens`, chat template included);
3. wraps it as: a one-line introduction, the source text, then a fixed question asking what the code does;
4. writes the prompt (`ctx_<N>.txt`, for the context scenario) and its token ids (`ctx_<N>.ids`, for the shapes).

`longctx.json` in the results folder records the corpus (file count, characters, SHA-256) and each prompt's
token count, character count and SHA-256, and the SHA-256 of its ids. Two results with the same SHA-256 used exactly
the same prompt; a newer version of the repository changes the source files and therefore the prompts and their
hashes. The shapes use the same sizes as the context scenario (4096, 16384, 65536), so their prompts are the same
texts; the exact token count of each is in the shapes table.

`chatids.py` builds the conversation prompt `prompts/chat.json` (user and assistant turns, ending with a user
turn) the way the engine's chat template does (`src/tok/chat.cpp`): BOS and the model settings, then
`[INST] user [/INST]` for a user turn and `assistant </s>` for an assistant turn. The text of every turn is
tokenized by the engine itself (`nc tokens`, whose template part is cut off), and the id of `</s>` is read from the
end of the model's `tekken.json`. The ids go to `nc run --ids-file`; `conversations.json` in the results folder
records their count and SHA-256.

## 9. The results folder

| Path | Content | Share it? |
|---|---|---|
| `summary.md`, `summary.json` | the tables, the machine description, the flagged runs | yes |
| `env.json` | hardware by model (GPU, VRAM, driver, CPU, cores, RAM size and speed, OS build, power plan, disk model and bus), engine hash, settings (including `ram_gb`, `ram_margin_gb`, the extra engine options `engine_args` and the second expert file's `expert_file2_option`), the disk of each expert file (`disk_expert_file2` for the second) and the engine options found in its help (`engine.features`, `expfile2` among them) | yes |
| `plan.json`, `longctx.json`, `conversations.json`, `coldwarm.json` | the planned runs; the long prompts' hashes and sizes; the conversation's ids hash; the teaching runs and the warm file's hash | yes |
| `runs/*.run.json`, `runs/*.meta.json` | the engine's report of every run (including the generated token ids) and the suite's metadata (including the resources) | yes |
| `logs/*.txt` | the engine's console output of every run (including the generated text of the benchmark prompts) | if useful |
| `work/` | the usage-file copies (start, teaching, warm), the assembled long prompts and ids, temporary files | no: a usage file describes conversations |

Reports and logs are cleaned as they are written: absolute paths are reduced to placeholders (`<model>`,
`<out>`, ...) or to a file name, and the Windows account name and the computer name are replaced. The machine
is recorded by hardware model only. Read `summary.md` before sharing it anyway.

## 10. Reporting results from another machine

1. Run the standard profile on a quiet machine (close what you can, plug the laptop in):
   `bench\run_bench.ps1 -Profile standard -Engine dist\nc.exe -Checkpoint <model folder>`.
2. If runs were flagged, run again; a summary with all runs used is worth more than a large one.
3. Open an issue titled "Benchmark: <GPU> / <CPU> / <RAM>" and attach `summary.md` and `summary.json` (or paste
   `summary.md`). Mention anything unusual: a laptop, another GPU in use, a SATA SSD, a RAM arena other than 17 GB.

Comparing two folders: only compare tables made with the same profile, the same engine SHA-256, the same prompt
hashes and the same `usage_start`.

## 11. Updating the README's tables

`summary.md` ends with a block between `<!-- BENCH:START -->` and `<!-- BENCH:END -->`. It holds, when the
scenarios ran: the generation table, the memory sweep, the long contexts, the request shapes, held-out against
standard prompts, the domains, cold against warm, one line of resources (the main generation configuration and the
largest shape), and the determinism and session verdicts. To replace the block of the main README with it:

```powershell
python -I bench\summarize.py bench\results\<folder> --readme README.md
```

The block starts with the machine (GPU, CPU, RAM, disk bus, Windows build, engine SHA-256, date) and the conditions
(repeats, RAM arena, generated tokens per run, starting statistics, how many runs were used or flagged, units), so it
can be read without this folder. **The README of the project now holds the series of real use, written by hand between these markers: the
command would replace it.** The markers must already be in the README; nothing else in the file is touched. `summarize.py` can be re-run on
any results folder at any time (for instance with another `--busy-cores` threshold); it only reads the run files.

## 12. Licence

The scripts and the prompts of this folder are part of the repository and under its licence (MIT, `LICENSE` at the
root). The prompts, the held-out prompts and the conversation are original texts written for this suite; the long
prompts are made from the repository's own source files.
