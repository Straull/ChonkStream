# How ChonkStream works

How a 63 GB mixture-of-experts model runs on a 16 GB GPU and 32 GB of RAM: the tiers, what a miss costs, the
expert file, 12-bit packing, the path of one token, the attention cache and prompt ingestion. Measured speeds are in
[PERFORMANCE.md](PERFORMANCE.md); the options named here are in [USAGE.md](USAGE.md).

This is an overview. The full contract between modules is [DESIGN.md](DESIGN.md), the model's mathematics is
[SPEC.md](SPEC.md) and [spec/](spec/), the expert file format is [EXPFILE.md](EXPFILE.md), and the ingestion pass is
[PREFILL-DESIGN.md](PREFILL-DESIGN.md).

## Contents

- [Terms used here](#terms-used-here)
- [The model in numbers](#the-model-in-numbers)
- [Why 63 GB fits](#why-63-gb-fits)
- [What a miss costs](#what-a-miss-costs)
- [The expert file](#the-expert-file)
- [Lossless 12-bit packing](#lossless-12-bit-packing)
- [One token, step by step](#one-token-step-by-step)
- [Results that do not depend on where an expert is](#results-that-do-not-depend-on-where-an-expert-is)
- [The key/value cache](#the-keyvalue-cache)
- [Prompt ingestion](#prompt-ingestion)
- [Start-up checks and live statistics](#start-up-checks-and-live-statistics)
- [Where the code is](#where-the-code-is)
- [Repository layout](#repository-layout)

## Terms used here

| Term | Meaning |
|---|---|
| Expert | one routed feed-forward network of a mixture-of-experts layer; a record of 3,342,336 bytes (3.34 MB) in MXFP4 |
| Dense weights | every weight that is not a routed expert: attention and linear-attention layers, shared experts, dense layers, routers, output head. Every token uses all of them |
| Tier | where an expert is stored: **VRAM** (evaluated on the GPU), **RAM** (evaluated on the CPU) or **SSD** (read when needed) |
| Slab | the part of VRAM that holds experts, divided into **expert slots**, one expert each |
| Arena | the part of RAM that holds experts ("RAM for experts"). It is pinned, so Windows cannot page it out |
| Miss | an expert that a token needs and that is in neither VRAM nor RAM; the token waits while it is read from the SSD |
| Usage file | `usage.bin`: which experts your conversations used. Read at start-up to decide placement, updated as the engine runs. No text |
| Expert file | `data\experts.ncx`, 49.6 GB, built once from the checkpoint: every expert in the CPU kernel's layout, so a miss is one read with no conversion |
| Layer-major pass | the ingestion path for long prompts: the whole prompt goes through one layer at a time |

## The model in numbers

Mistral 5 Nano has 40 blocks working on three residual streams. Each block has a mixer, either a Gated
DeltaProduct linear-attention layer (32 blocks) or a softmax attention layer with a sparse indexer (8 blocks), and
most have a feed-forward part after it: 28 blocks have a latent mixture-of-experts layer (a router picks 10 of 512
routed experts, plus one shared expert), 4 have a dense feed-forward layer, 8 have none. The output head has 262,144
rows, one per vocabulary entry. A multi-token-prediction block holds another 512 experts; the engine does not use it.

| Part | Size | Where the engine keeps it |
|---|---|---|
| Routed experts: 14,336 (28 x 512), MXFP4 (4-bit, one scale per block of 32 values) | 47.9 GB (49.6 GB with the unused prediction block) | three tiers |
| Dense weights: BF16, some rounded to FP8 at load | 7.6 GB, 6.1 GB in VRAM with 12-bit packing; all of it read per token | VRAM |
| Embedding table | 1.6 GB | RAM, one row read per token |
| Vision tower | 3.3 GB | not loaded (text only) |

## Why 63 GB fits

Per token, the model reads all of its dense weights but only 280 of its 14,336 routed experts (28 x 10, 0.94 GB).
The dense weights go to VRAM. The experts cannot all be in memory, so they are spread over the three tiers, and the
usage file decides which ones are worth memory.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/architecture-dark.svg">
  <img alt="How the 63 GB model is spread over VRAM, pinned RAM and the SSD, and the path of one token through a mixture-of-experts block" src="img/architecture-light.svg" width="100%">
</picture>

- **GPU (16 GB):** the dense weights of all 40 blocks and the output head (6.1 GB), the expert slab (on the tested
  card 2,528 slots, 8.45 GB, when 1 GB is left to the desktop, the default; 2,784 slots, 9.3 GB, with
  `--vram-reserve-mb 256`), and the attention caches, which grow with the context.
- **CPU and RAM:** routing, sampler, tokenizer and scheduler; the arena (by default the available RAM minus 3 GB)
  with the next most used experts, evaluated by the CPU kernel (AVX-512, or its AVX2 fallback) on the other cores; the embedding table. With the
  default arena on the 32 GB test machine (21.1 to 21.5 GiB in the measured runs), 6,765 to 6,915 experts are in
  RAM.
- **NVMe SSD:** `experts.ncx`, or the checkpoint shards when there is no expert file. A miss is one 3.3 MB read.

With a 21 GiB arena and a 256 MB VRAM reserve, 2,784 experts live in VRAM and 6,746 in RAM: 66.48 % of the experts,
but the ones that carry most of the traffic. In the benchmark's generation runs at that setting a generated token had
3.66 misses on average among its 280 routed experts: 98.69 % of the expert lookups were served without a demand read
from the SSD (67.96 % from VRAM, 30.69 % from RAM, 0.04 % by a lookahead read already under way; at default settings
98.66 %, and 98.03 % with a 17 GiB arena; conditions in [PERFORMANCE.md](PERFORMANCE.md#how-often-the-ssd-is-needed)). Holding every expert that is not in
VRAM would take an arena of about 40 GB.

## What a miss costs

A miss stops the layer that needs the expert until the record arrives. With the expert file, a miss is one
unbuffered read of 816 disk sectors straight into a RAM slot, with no conversion: 0.76 ms for a miss alone, about
0.97 ms on average at 17 GiB and 1.35 ms at 6 GiB where more reads overlap; a lone miss is about 97 % SSD transfer
time. Without the file the engine reads the expert's byte range from the checkpoint and converts it to the CPU
kernel's layout, about 0.25 ms more per miss. A two-point fit over the 17 GiB and 6 GiB series, of the engine time
per step ([as defined in PERFORMANCE.md](PERFORMANCE.md#what-the-figures-measure), prompt steps included) against the
misses per generated token, gives about 12.6 ms + 0.84 ms per miss with the expert file. It is a rough model from two
points, not a prediction of the generation rate. Further gains have to come from fewer misses or fewer bytes per
miss, not from software around the read.

## The expert file

`experts.ncx` stores the 14,848 expert records of the checkpoint (the 512 of the prediction block included), each
already in the layout of the CPU kernel and aligned on 4,096-byte boundaries, behind a 1 MiB header that records the
checkpoint's identity, the record layout, a table of checksums and a completion flag. The engine checks the header,
the table and 8 records when it opens the file (about 14 ms); `--expfile-verify` checks every record it reads, at
0.14 ms per record. It serves misses, speculative reads, the refill of VRAM and the start-up fill of the arena and of
the slab. Results are bit-identical with and without the file.

- The build is resumable: run the same command again after an interruption; it never takes an unfinished file for a
  finished one (exit code 3 means "not finished, run it again"). The one full build on the development machine took
  8.5 minutes of builder time (0.10 GB/s on average; the drive slowed to 0.05 to 0.26 GB/s once its write cache was
  full).
- `verify --checksums` reads the file only (49.6 GB, 8.0 s on the development machine); `verify --against-shards`
  re-derives every record from the checkpoint and compares all bytes (99 GB read, 28 s). Exit code 4 means a
  difference. `info` and `verify` take `--file FILE`; `build` takes `--out FILE`.
- The file is only valid for the checkpoint it was built from: the engine refuses a file that does not match, is
  incomplete or is damaged, says so in one line, and reads the checkpoint instead. The match is checked through an
  identity of the shard sizes, the tensor layout and three of the experts: model files that share these have the
  same identity, so the check does not tell them apart. The file is derived from the weights: never share it.

## Lossless 12-bit packing

The 121 large BF16 matrices of the dense weights are stored in VRAM as 12-bit codes plus a table of exceptions
(0.0085 % of the weights), and every weight is verified identical after the upload. This saves 1.43 GB of VRAM,
which becomes about 400 more expert slots, and made each token 1.3 to 1.4 ms faster on the engine floor (a replay
measurement over a few runs) because the GPU reads fewer bytes. A row that holds an exception weight is summed in
another order, so results differ from unpacked weights in the last bits (`--pack12 off` restores the plain layout).

## One token, step by step

For each of the 28 mixture-of-experts layers:

1. The GPU computes the router scores and the layer's latent input, and (look-ahead) a prediction of the next
   layer's routing.
2. The engine thread reads them through host-mapped memory, picks the 10 experts, and splits them by tier: VRAM
   experts are queued on the GPU, RAM experts go to the CPU thread pool, missing experts are read from the SSD at
   once. The predicted experts of the next layer that are on the SSD are read speculatively (at most one such read in
   flight; this gives 1 to 4 % depending on the miss rate, and pauses itself when there are few misses).
3. While the CPU evaluates its experts, the GPU runs the layer's attention or linear-attention mixer and its shared
   expert, which do not depend on the routing.
4. The CPU writes its results into host-mapped memory; one kernel adds every expert's contribution in the router's
   order, normalises, and continues with the next layer.

Everything is queued on one GPU stream; correctness rests on that order. A layer costs roughly the longer of the
GPU's mixer work and the CPU's expert work. After the last layer the output head produces the logits, the candidates
for sampling are selected on the GPU, and only those are copied back. Between tokens, the hottest RAM experts are
promoted to VRAM asynchronously (2 per token, 4 when many experts come from the SSD).

**Thread placement** (`--thread-placement on`, the default). The engine takes the cores the process is allowed to
use (its affinity mask), leaves the first one to the system and the GPU driver, runs the engine thread on the last
one and the other expert threads on the cores between: by default one thread per usable physical core minus one,
the engine thread included (7 on an 8-core processor). With one or two usable cores it uses them all. Leaving logical
CPU 0 made each token about 0.6 ms faster on the test machine; that Windows handles the GPU's interrupts there is the
likely cause, not a measured one. The I/O threads, the server's threads and the ingestion's host threads are not
pinned. `--thread-placement off` restores the earlier fixed placement (engine thread on logical CPU 0).

## Results that do not depend on where an expert is

An expert's output would normally depend on which tier computed it, because the GPU and the CPU add numbers in
different orders. The engine avoids this: every routed expert is evaluated in **one canonical arithmetic**, bit for
bit the same on the CPU kernel, on the GPU kernel and in a scalar reference (the expert's latent input is rounded to
22 to 23 bits per group of 32 values, the integer sums are exact, the fp32 operations run in a fixed order), and the
weighted sum of the 10 experts is formed once, in the router's order. The output therefore depends only on the
prompt, the options and the seed, never on the memory configuration or on the order in which reads complete. This
costs about 0.2 ms per token and is on by default (`--rank-sum on`).

## The key/value cache

The 8 attention layers keep keys, values and indexer keys per token. With `--kv fp8` (the default) each group of 128
values is stored as FP8 E4M3 codes with a power-of-two scale: 648 bytes per token and attention layer instead of
2,560 in fp32. Beyond 2,048 tokens of context the attention becomes sparse: an indexer selects which earlier
positions each token attends to. The caches grow 2 MB at a time and borrow VRAM from the expert slab when they need
it; a new conversation gives that VRAM back.

## Prompt ingestion

Fed token by token, a long prompt would go through the whole token path once per token, with the expert reads and
the waits that come with it. The **layer-major pass** instead processes the whole prompt one layer at a time: each
layer's dense weights are applied to all tokens at once, and each expert is fetched once per segment of the prompt,
not once per token. With the default `--ingest auto`, a prompt whose part before its last token has at least 150
tokens goes through it (`--ingest-min`); one segment holds up to 65,536 tokens, and a longer prompt is cut into
equal segments.

- **Memory.** The pass runs inside the engine and takes its VRAM from the expert slab: before the pass, the slab's
  experts are moved out of the way (0.03 s from a fresh start, 0.65 to 0.86 s when the slab holds placed experts),
  and the slab fills again during generation. This is why the first tokens after a long prompt are slower. On the
  host the pass plans 0.7 to 0.9 GB (pinned read buffers and routing tables) and runs only when at least
  `--ingest-keep-gb` (1.5 GB) of RAM stays available after that; otherwise the prompt goes through token steps and a
  warning names the remedy.
- **Where the experts come from** (`--ingest-source tiers`, the default): the VRAM slab in place, the RAM arena
  (converted for the GPU by 4 host threads) and the SSD for the rest. From a few thousand tokens on, a segment uses
  nearly all of the experts: from a fresh start, a 4,113-token prompt takes about 4,960 experts from RAM, reads
  about 6,500 (21.8 GB) from the SSD and waits 3.6 to 3.9 s for those reads; prompts of a few thousand tokens are
  bound by the SSD, longer ones by the GPU. Short prompts fetch only the experts they route.
- **Arithmetic.** The dense products use the token engine's accumulation order by default (`--gemm-order mv`), which
  keeps the pass close to token steps; `seq` is a few per cent faster. The last token of the prompt always goes
  through the normal token path, so its logits come from the generation path. With fp32 caches the pass gives the
  same states bit for bit whatever its segmentation and the order of its reads; with the default FP8 caches its
  rounding differs from token-by-token feeding ([CORRECTNESS.md](CORRECTNESS.md#reproducibility)).
- **Cancelling.** The pass checks for cancellation before every block. The server cancels it when the client
  disconnects; the sequence is then reset (its state would be incomplete), so the next request starts from an empty
  conversation and ingests its whole prompt.
- **First use.** The GPU kernels are compiled by NVRTC to PTX when they are first needed (during loading, in the
  warm-up token and in the first pass); the NVIDIA driver translates the PTX to machine code and keeps the result in
  its cache. NVRTC keeps its own cache in the same folder, and its entries depend on the working directory of the
  process, so the first process started from a new folder compiles every kernel again: about 8.6 s of CPU time on
  the engine thread, about 1 s at start-up and 6 to 7 s in the first long prompt. Later prompts of that process and
  later starts from the same folder find the kernels in the cache.

## Start-up checks and live statistics

`nc.exe` checks at start-up, before any instruction specific to its build runs, that the processor has every
instruction set the build uses and that Windows has enabled their registers. If one is missing it prints one line and
exits with code 1, for example `fatal: this nc.exe was built for <target>; this CPU lacks avx512vbmi. ...`. The line
ends with how to rebuild (the default target, or `$env:NC_MARCH = 'native'`) when only build-specific sets are
missing, or says that the processor is not supported when one of the x86-64-v3 sets every build needs (AVX2, FMA,
BMI2, ...) is missing. This replaces the silent "illegal instruction" crash of a build run on the wrong processor.
The CPU kernel is chosen after this check: the AVX-512 one when the processor and Windows provide AVX-512 F, BW, VL,
VBMI and VNNI, the AVX2 fallback otherwise (same results bit for bit; `NC_CPU_KERNEL=avx2` forces the fallback, and
the load log names the kernel in its `cpu experts (...)` line).

While it serves, the engine publishes its counters (tokens, expert lookups and where they were served, SSD reads,
experts and memory per tier) after every generated token; `GET /health` and each answer's `usage.engine` carry them
([USAGE.md](USAGE.md#live-statistics)), and the chat page draws its statistics strip from them.

## Where the code is

```text
src\main.cpp      the nc.exe command line, chat, server glue, run report
src\common\       shared base definitions, the start-up processor check
src\load\         checkpoint reader (safetensors), configuration, dense weights
src\tok\          tokenizer (tekken.json) and chat template
src\gpu\          CUDA driver API, NVRTC kernels: linear layers, 12-bit packing, mixers, attention, experts
src\cpu\          expert kernel (AVX-512 and AVX2 fallback), canonical expert arithmetic
src\tier\         the three tiers: VRAM slab, RAM arena, SSD reads, placement, promotions
src\expfile\      reader of the expert file
src\model\        engine, sampler, sessions, validation against the reference
src\prefill\      the layer-major ingestion pass
src\server\       HTTP server and OpenAI-style API
ref\              numpy reference model (ncref.py) and tiny synthetic checkpoint generator (make_tiny.py)
docs\             SPEC.md and spec\ (the model), DESIGN.md (the engine), EXPFILE.md, PREFILL-DESIGN.md,
                  ckpt_inventory.txt (the list of the checkpoint's tensors)
probe\            hardware probe
assets\           params.nano.json, a stand-in configuration rebuilt from the model's published values, for tests
```

## Repository layout

```text
start.ps1, start.bat  single entry point: builds if needed, starts the server, opens the chat page
doctor.ps1            checks the PC and says what to do next; changes nothing
build.ps1, env.ps1    build script (& .\build.ps1 list) and toolchain environment
src\                  the engine (detailed above)
web\                  chat page (chat.html, served by the engine with --page) and a relay for older engines (relay.py)
tests\                one self-checking program per module, the input recipes (make_inputs.ps1) and the relay tests (Python)
ref\                  numpy reference model (ncref.py), tiny synthetic checkpoints (make_tiny.py)
docs\                 these documents, img\, and the design documents (SPEC, DESIGN, EXPFILE, ...)
tools\                toolchain set-up, distribution folder, expert-file tool, demo recorder (demo\), helpers
probe\                hardware probe
bench\                benchmark suite (run_bench.ps1, summarize.py, prompts\), charts (plot.py), diagrams
                      (make_architecture.py) and fidelity\
assets\               params.nano.json, a stand-in configuration for tests
LICENSE, NOTICE       MIT licence; third-party notices
```

Created locally, never committed: `build\`, `dist\`, `data\` (expert file), `logs\`, `bench\results\`,
`bench\fidelity\results\`, `usage.bin`, `start.settings.json`, session files.
