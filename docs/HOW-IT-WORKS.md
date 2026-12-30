# How ChonkStream works

How a 63 GB mixture-of-experts model runs on a 16 GB GPU and 32 GB of RAM: the tiers, what a miss costs, the
expert files, 12-bit packing, the path of one token, the attention cache, prompt ingestion and the compiled kernels.
Measured speeds are in [PERFORMANCE.md](PERFORMANCE.md); the options named here are in [USAGE.md](USAGE.md).

Version 1.5.0 keeps more [rows of the embedding table](PERFORMANCE.md#the-table-of-embedding-rows) in RAM and moves experts
between RAM and VRAM beside the GPU's work, [the layers in which the GPU waits first](#what-moves-between-the-tiers). No token
changes. It also adds a chat page that can show [which memory](USAGE.md#the-record-of-an-answer) the experts of each token came
from, and lets [one long conversation wait in a file](API.md#a-conversation-put-aside).

Version 1.4.0 queues the work of several layers [before their routing is known](#gates-queued-before-the-routing), guesses
[which experts come next](#fewer-bytes-per-token) and reads them early, keeps RAM experts in [slots of several
sizes](#compact-expert-records), comes with a [library of routings](#what-moves-between-the-tiers) that is on by default, and reads
[prompts of 8,192 tokens or more](#very-long-prompts) faster. No token changes.

Version 1.3.0 reads [fewer bytes per token](#fewer-bytes-per-token), submits each layer as [one CUDA
graph](#one-graph-per-block) with the [experts beside the mixer](#experts-beside-the-mixer), fills the
[VRAM that is really free](#the-vram-that-is-really-free), reads prompts faster ([short](#the-supply-of-experts) and
[very long](#very-long-prompts)), and adds the experimental [speculative head](#the-speculative-head) and, around the engine,
the [agent mode](#around-the-engine-server-tools-sandbox-network-exit). No token changes.

Version 1.2.0 added the [draft head](#the-draft-head), [weights read ahead on the
GPU](#weights-read-ahead-on-the-gpu), a new [rule for what leaves RAM](#what-moves-between-the-tiers), a
[faster ingestion of very long prompts](#very-long-prompts), an [encoder for images](#images), and, around the
engine, [a server with tools, a sandbox and one network exit](#around-the-engine-server-tools-sandbox-network-exit). The
changes to the engine leave every generated token of a text request as it was.

Version 1.1.0 added six mechanisms, each described below: [compact expert records](#compact-expert-records) in the
RAM arena, the [two-pass output head](#the-two-pass-output-head), [dense feed-forward layers by
columns](#dense-feed-forward-layers-by-columns), the [doorbell with queue-ahead](#the-doorbell-with-queue-ahead),
the engine's own [kernel cache](#compiled-kernels-and-the-kernel-cache) and the [graded ingestion
reader](#the-graded-ingestion-reader). None of them changes a generated token or a logit.

This is an overview. The full contract between modules is [DESIGN.md](DESIGN.md), the model's mathematics is
[SPEC.md](SPEC.md) and [spec/](spec/), the expert file format is [EXPFILE.md](EXPFILE.md), and the ingestion pass is
[PREFILL-DESIGN.md](PREFILL-DESIGN.md).

## Contents

- [Terms used here](#terms-used-here)
- [The model in numbers](#the-model-in-numbers)
- [Why 63 GB fits](#why-63-gb-fits)
- [What a miss costs](#what-a-miss-costs)
- [The expert file](#the-expert-file)
- [Compact expert records](#compact-expert-records)
- [Lossless 12-bit packing](#lossless-12-bit-packing)
- [One token, step by step](#one-token-step-by-step)
- [Results that do not depend on where an expert is](#results-that-do-not-depend-on-where-an-expert-is)
- [The doorbell with queue-ahead](#the-doorbell-with-queue-ahead)
- [Experts beside the mixer](#experts-beside-the-mixer)
- [One graph per block](#one-graph-per-block)
- [Gates queued before the routing](#gates-queued-before-the-routing)
- [Fewer bytes per token](#fewer-bytes-per-token)
- [Dense feed-forward layers by columns](#dense-feed-forward-layers-by-columns)
- [The two-pass output head](#the-two-pass-output-head)
- [The draft head](#the-draft-head)
- [The speculative head](#the-speculative-head)
- [Lookup drafts](#lookup-drafts)
- [Weights read ahead on the GPU](#weights-read-ahead-on-the-gpu)
- [What moves between the tiers](#what-moves-between-the-tiers)
- [The VRAM that is really free](#the-vram-that-is-really-free)
- [The key/value cache](#the-keyvalue-cache)
- [Prompt ingestion](#prompt-ingestion)
- [The supply of experts](#the-supply-of-experts)
- [The graded ingestion reader](#the-graded-ingestion-reader)
- [Very long prompts](#very-long-prompts)
- [Images](#images)
- [Compiled kernels and the kernel cache](#compiled-kernels-and-the-kernel-cache)
- [Start-up checks and live statistics](#start-up-checks-and-live-statistics)
- [Around the engine: server, tools, sandbox, network exit](#around-the-engine-server-tools-sandbox-network-exit)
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
| Compact record | an expert record without its all-zero hidden units and with its scale bytes stored as small palettes; same results, fewer bytes |
| Second expert file | `data\experts2.ncx`, about 46.5 GB, built once from the first: every expert as a compact record. It feeds the RAM arena |
| Kernel cache | `kernel-cache\` next to `nc.exe`: the machine code of the engine's GPU kernels, kept by the NVIDIA driver |
| Layer-major pass | the ingestion path for long prompts: the whole prompt goes through one layer at a time |

## The model in numbers

Mistral 5 Nano has 40 blocks working on three residual streams. Each block has a mixer, either a Gated
DeltaProduct linear-attention layer (32 blocks) or a softmax attention layer with a sparse indexer (8 blocks), and
most have a feed-forward part after it: 28 blocks have a latent mixture-of-experts layer (a router picks 10 of 512
routed experts, plus one shared expert), 4 have a dense feed-forward layer, 8 have none. The output head has 262,144
rows, one per vocabulary entry. A multi-token-prediction block holds another 512 experts; the engine uses it only for the
[speculative head](#the-speculative-head), which is off by default.

| Part | Size | Where the engine keeps it |
|---|---|---|
| Routed experts: 14,336 (28 x 512), MXFP4 (4-bit, one scale per block of 32 values) | 47.9 GB (49.6 GB with the prediction block) | three tiers |
| Dense weights: BF16, some rounded to FP8 at load | 7.6 GB, 6.1 GB in VRAM once packed, with the draft head; all of it read per token | VRAM |
| Embedding table | 1.6 GB | SSD, one row read per token; 0.2 GB of it, the rows of the first 32,768 tokens, stays in RAM (since 1.5.0) |
| Vision tower | 3.3 GB | nowhere permanently: read from the checkpoint when an [image](#images) is encoded |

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
  `--vram-reserve-mb 256`; 2,496 and 2,720 with 1.2.0, whose [draft head](#the-draft-head) takes some of the room; 2,560 and 2,907 with 1.3.0; 2,528 and 2,900 with
  1.4.0 and 1.5.0), and
  the attention caches, which grow with the context.
- **CPU and RAM:** routing, sampler, tokenizer and scheduler; the arena (by default the available RAM minus 3 GB)
  with the next most used experts, evaluated by the CPU kernel (AVX-512, or its AVX2 fallback) on the other cores;
  a part of the embedding table. 1.1.0 holds [compact records](#compact-expert-records) there, so more experts fit in the same
  arena: with the default arena on the 32 GB test machine (20.5 to 21.1 GiB in the 1.1.0 runs), 6,888 to 7,072
  experts are in RAM (1.0.1: 6,765 to 6,915 in 21.1 to 21.5 GiB), and 7,039 at 21 GiB against 6,746.
- **NVMe SSD:** `experts2.ncx` and `experts.ncx`, or the checkpoint shards when there is no expert file. A miss is one
  read of 3.3 MB or less.

With 1.5.0 at `--ram-gb 20`, a 256 MB VRAM reserve and the library of routings: 99.37 % of the lookups need no on-demand read
(1.77 misses per token), with 2,900 experts in VRAM and 6,790 in RAM. That is 53 experts fewer in RAM than with 1.4.0, because the
[table of embedding rows](PERFORMANCE.md#the-table-of-embedding-rows) takes 170 MB of the arena.

With 1.4.0, a 20 GiB arena, a 256 MB VRAM reserve and the library of routings: 99.38 % of the lookups need no on-demand read
(1.73 misses per token), with 2,900 experts in VRAM and 6,843 in RAM. At default settings, with a 20.3 to 21.0 GiB arena: 2,528
and about 7,140 experts, 99.36 % and 1.80 misses.

With 1.3.0, a 20 GiB arena and a 256 MB VRAM reserve, 2,907 experts live in VRAM and 6,704 in RAM: 67.04 % of the experts.
99.15 % of the lookups need no on-demand read (2.38 misses per token; 65.72 % from VRAM, 33.42 % from RAM). At default
settings, with a 21.2 to 21.3 GiB arena: 2,560 and about 7,130 experts, 99.18 % and 2.31 misses.

With 1.2.0, a 20 GiB arena and a 256 MB VRAM reserve, 2,720 experts live in VRAM and 6,704 in RAM: 65.74 % of the
experts. A generated token had 3.15 misses on average among its 280 routed experts: 98.88 % of the expert lookups were
served without a demand read from the SSD (64.51 % from VRAM, 34.35 % from RAM; at default settings 98.83 % and 3.29
misses). 1.1.0 at the same setting held 9,488 experts, with 3.65 misses and 98.70 %: the new rules of
[what moves between the tiers](#what-moves-between-the-tiers) miss less often with fewer experts in memory.

With 1.1.0, a 21 GiB arena and a 256 MB VRAM reserve, 2,784 experts lived in VRAM and
7,039 in RAM: 68.52 % of the experts, but the ones that carry most of the
traffic. In the benchmark's generation runs at that setting a generated token had 3.48 misses on
average among its 280 routed experts: 98.76 % of the expert lookups were served without a demand read
from the SSD (67.96 % from VRAM, 30.78 % from RAM, 0.02 % by a
lookahead read already under way; at default settings 98.72 % and 3.60 misses per token; conditions in the
[history](history/PERFORMANCE-1.0-to-1.5.md#how-often-the-ssd-is-needed)). Version 1.0.1 at the same setting: 2,784 and 6,746
experts, 66.48 %, 3.66 misses per token, 98.69 % of the lookups without a demand read. Holding every expert that is
not in VRAM would take an arena of about 40 GB.

## What a miss costs

The figures of this section were measured with version 1.0.1, whose RAM arena held full-size records. In 1.1.0 a miss
reads a [compact record](#compact-expert-records), a few per cent shorter; the cost model below is otherwise
unchanged.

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

## Compact expert records

An expert record of the first file holds, for each of the expert's 4,096 hidden units, one row of the first matrix
(W1, 768 latent inputs) and one column of the second (W2, 768 latent outputs), as MXFP4 codes with one scale byte
per block of 32 values. Two things in it can be stored in fewer bytes without changing any result:

- **Dead hidden units.** Some units have a W2 column whose codes are all zero (+0 or -0). Whatever the unit's
  activation, its contribution to every output is a zero. A compact record drops the unit's W1 row and W2 column and
  keeps a bit mask of the live units.
- **Scale bytes.** Within a group of 16 rows of W1, or a block of W2, the scale bytes take only a few distinct
  values. A compact record stores each group's distinct values once (a palette) and, per scale, an index of 0 to 4
  bits; a group with more than 16 distinct values stays raw.

**Why the result is exact.** The engine's [canonical arithmetic](#results-that-do-not-depend-on-where-an-expert-is)
fixes every operation and its order. The live units' codes and scale bytes are kept byte for byte, and they are
summed in the same order as before. For a dead unit, the activation is finite and at least +0 for every input (a NaN
or a negative input gives +0), so its product with a zero code is a zero (+0 or -0), never a NaN. Every sum it would
have entered starts at +0 and, under round-to-nearest, can never become -0; adding a signed zero to such a sum
changes no bit. A block of outputs reached only through dead units gives at most a different sign of zero in one
partial sum, and the final sum, which also starts at +0, absorbs it. So the compact record gives the bits of the
full record for every input, NaN and infinities included. The builder checks the conditions this needs on every
record: every dropped column holds only zero codes, every kept byte is identical, no scale byte is 255.

**Where compact records are used.** In the RAM arena only. The CPU kernel evaluates a compact record directly; the
VRAM slab keeps full records, so a promotion from RAM to VRAM first expands the record (the dropped units come back
as zero rows, which gives the same results). A record is rounded up to 4,096-byte sectors, and the arena has slots of up to
16 sizes (`--ram-classes 16`): at 20 GiB it holds 6,843 experts, against 6,704 in slots of the largest size. A record goes
into any slot that is large enough; a new expert takes the place of the coldest one among those slots. The sizes and
their shares follow the experts that the usage file expects in the RAM. Without that file, or after a very short history,
there is one size: shares taken from all experts left too few large slots and made tokens slower. A miss reads only the
record's own length. The second
file, `data\experts2.ncx` (about 46.5 GB, built from `data\experts.ncx` by `xf_expfile2.exe`), holds every expert in
this form; its format is in [EXPFILE.md](EXPFILE.md#9-the-second-file-dataexperts2ncx-compact-records).

**Checks and fallbacks.** A compact record contains offsets, so a damaged one could make the kernel read outside its
slot: every compact record read is checked for structure (its offsets stay inside it, its header agrees with the
file's table) before use, which takes a few microseconds. `--expfile2-verify` also checks each record's checksum. A
file that does not match the checkpoint or the first file, or is incomplete or damaged, is refused at start-up in
one line and the arena holds full records, as in 1.0.1. A read that fails while the engine runs is served again from
the first file (else from the checkpoint) and encoded into its slot, and the second file is dropped for the rest of
the run. Reads for the VRAM slab come from the first file when it is in use.

**When it applies.** With `--expfile2 auto` (the default when `--expfile` is `auto`), the engine uses the file when
it finds it, when it runs at least 3 CPU expert threads (on one thread the AVX-512 kernel is slower on compact records
than on full ones; the AVX2 kernel is not, and has no such limit) and with `--rank-sum on` (the default); otherwise one line
says why and the arena holds full records. `--expfile v1` gives the engine without compact records, exactly.

## Lossless 12-bit packing

The 121 large BF16 matrices of the dense weights are stored in VRAM as 12-bit codes plus a table of exceptions
(0.0085 % of the weights), and every weight is verified identical after the upload. This saves 1.43 GB of VRAM,
which becomes about 400 more expert slots, and made each token 1.3 to 1.4 ms faster on the engine floor (a replay
measurement over a few runs) because the GPU reads fewer bytes. A row that holds an exception weight is summed in
another order, so results differ from unpacked weights in the last bits (`--pack12 off` restores the plain layout).

Since 1.3.0 the 32 mixer matrices, the largest ones, take 11.37 bits per weight on average (`--mix11 on`): the distance of a
weight's exponent to the largest one of its block is written in 3 bits instead of 4, and the few larger distances go to a
small pool. The values and the order of the sums are the same, bit for bit. Every matrix is opened again at the start and
compared with the rows that were checked against the checkpoint; one that does not fit stays at 12 bits.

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
   order, normalises, and continues with the next layer. Since 1.1.0 the GPU work that follows is already queued,
   waiting behind a gate that the host opens with one store ([the doorbell](#the-doorbell-with-queue-ahead)).

Everything is queued on one GPU stream; correctness rests on that order. A layer costs roughly the longer of the GPU's
mixer work and the CPU's expert work. The dense feed-forward layers and the shared experts read [only the columns
they need](#dense-feed-forward-layers-by-columns). After the last layer the output head produces the logits ([in two
passes](#the-two-pass-output-head) since 1.1.0), the candidates for sampling are selected on the GPU, and only those
are copied back. Since 1.2.0 a [draft head](#the-draft-head) proposes the token first and the certified head checks it
a little later. While the GPU computes the output head, the hottest RAM experts are [promoted to
VRAM](#what-moves-between-the-tiers) asynchronously (2 per token, 4 when many experts come from the SSD).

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

## The doorbell with queue-ahead

In a mixture-of-experts layer with experts on the CPU, the GPU work after the routed sum (the sum itself, the
projection back to the residual stream, every layer without experts up to the next mixture-of-experts layer, that
layer's router, mixer and shared expert) needs the CPU's rows. In 1.0.1 the host submitted that work only once the
CPU experts had finished, and the GPU sat idle while the submission travelled to it.

With `--bell on` (the default) the host queues that whole sequence in one submission **before** the CPU rows exist,
behind a small gate kernel. The gate polls a word in host-mapped memory, the doorbell. When the CPU experts are done,
the host writes their rows, issues a memory fence and stores the gate's number into the doorbell; the gate sees it
and the queued kernels run at once. The kernels, their arguments and their order are exactly those of the path
without the doorbell, so the results are identical.

What waits for what: the gate waits for the doorbell; the host, at the next mixture-of-experts layer, waits either
for that layer's router readback or for the gate's "given up" word. The gate waits at most `--bell-limit-us` of GPU
time (4,000 µs by default). If the doorbell has not rung by then (the CPU side was descheduled, an SSD read was very
slow), the gate gives up: it clears a run-if word and writes "given up" into its host-mapped result. Every kernel
queued behind it that changes state kept between kernels (the residual streams, the linear-attention state, the
readback) tests the run-if word and does nothing; the other kernels behind it only write scratch buffers that are
written again before they are read. The host sees "given up" and queues the same sequence again without a gate. So
a late CPU never makes the GPU compute with missing rows, and a gate never holds the GPU longer than the limit. No
gate is left armed when a token step returns.

The doorbell is used for token steps (`run`, `bench`, `serve`, chat, and prompts fed token by token). The layer-major
ingestion pass and the last mixture-of-experts layer of a step use the previous path. `--bell off` restores 1.0.1's
order. The CPU experts also start earlier: right after the routing, before the GPU experts are queued (`--early-cpu`,
default on; identical results, included in the 1.1.0 figures; `--early-cpu off` starts them after the GPU experts are
queued, as in 1.0.1).

## Experts beside the mixer

The GPU cannot start a layer's experts before the host has chosen them, and by then the layer's mixer is already queued, so
the experts used to run behind everything else of the layer. The end of the mixer leaves much of the GPU idle: the small
state update and the products around it. With `--expert-tail on` (the default) the kernels of the experts are queued **with**
the mixer, without knowing which experts they will compute: as a side branch of the layer's [graph](#one-graph-per-block), or on
a second stream with `--graphs off`. A small gate in front of them waits until the
host has written the list, which it normally does while the large product of the mixer still runs.

- **Order.** The branch, or two events per layer: the experts start behind the mixer's large product, hence behind everything queued before
  it, copies of experts into the graphics memory included; everything that uses their results, and every later copy into a
  slot, waits for their end. No kernel waits for another one that is running, only for the host.
- **A list that comes too late.** The gate waits 6 ms. After that it hands over an empty list and says so; the experts compute
  nothing, and the host queues them again in the old order. If the layer's own doorbell gate gave up, the host releases the
  experts with an empty list and queues them again with the rest.
- **An expert whose record has just arrived** and is not yet stored by columns is computed in the old order, behind the others. With
  `--chain-gates on` this hardly occurs.
- Steps of two tokens (`--mtp-spec on`) do the same with graphs on; without graphs they keep the old order, as passes of several
  rows and the ingestion of prompts always do.

The kernels compute the same bits, so the tokens do not change.

## One graph per block

Between two kernels of a stream the GPU idles for about 2 µs, and the driver cuts long submissions in two. A token launches
several hundred small kernels one after the other, so this adds up. A CUDA graph is a prepared list of launches: inside it the pause is
0.3 to 0.5 µs. With `--graphs on` (the default) the engine holds back the launches of a step and submits each batch, everything
between two points where the host or another stream takes part, as one graph: gate, routed sum, router, readback, mixer, shared
expert, and the GPU experts beside the end of the mixer.

- **Nothing is assumed about a batch.** A sequence of kernels met for the second time becomes a graph. After that every argument
  and every size is compared with what the graph holds, and what differs is updated before the launch: positions, addresses after a
  cache has grown or the expert memory has shrunk, weights of the routed sum, other kernels. A sequence never met before (the first
  long-context step, a table hit instead of a product, a gate that gave up) is launched kernel by kernel.
- **Order.** Any copy, event, flush or synchronisation submits first what is being held, so every stream sees the same order of
  the same kernels as without graphs.
- **Steps aside** for passes of several rows (`--lookup`), the pieces of the certified head, the ingestion of prompts and the
  measuring options. If the driver has no graph API or refuses a graph, a line on stderr says so and everything is launched one by one.

Around 70 to 150 graphs are built during the first tokens, 0.2 to 1 ms each. One of 20 kernels takes about 0.13 MB of video memory,
one of four blocks about 0.3 MB. There are at most 384 and at most 64 MB of them; then the one not launched for longest makes room,
unless all of them are in use.

## Gates queued before the routing

The GPU can only start a graph when the host has submitted it, and between two graphs it idles for about 10 µs. In a step of one
token the [doorbell](#the-doorbell-with-queue-ahead) still needed one graph per layer, because the gate carried the layer's routing:
which rows of the routed sum are on the GPU, and the weights. With `--chain-gates on` (the default since 1.4.0) the gate reads these
from host memory once the doorbell has rung. So the gates of the next layers, and everything behind them, are queued before the
host has seen what those layers route, up to four layers in one graph. For each layer the host routes, writes mask and weights, lets
the CPU experts finish and rings. About 26 of the 27 gates of a step are queued that way.

- **A gate that gives up** closes the ones behind it: they see the word it left and end at once. The host hears of it, tells the
  experts queued beside those gates to compute nothing, and queues the layer again as described for the doorbell.
- **The host can take back what it queued** when a layer needs a kernel of its own first, which happens when an expert's record
  has just arrived in the slab. It writes a number into the doorbell that is higher than that of every gate queued, and all of
  them give up. To make this rare, promoted experts change over to the VRAM behind the last expert of a step (since 1.5.0 while
  the card computes the output head), and their second matrix is turned there.
- **The pieces of the [draft head](#the-draft-head)'s certified pass** run while the GPU waits for the SSD. They are a branch beside
  the gate that asks the host which of them to compute. Should the answer not come within 10 ms, nothing is computed and the host repeats the
  whole pass before a token is shown.
- **More runs side by side in such a graph:** the experts start beside the large product of the mixer instead of behind it, and a
  second reader fetches the output projection and the first matrix of the shared expert while the state is updated.

Steps of two tokens, steps in which the look-ahead reads from the SSD, and `--graphs off` keep one gate at a time. The kernels
compute the same bits in every case.

## Fewer bytes per token

Two more changes of 1.3.0 leave out work whose result is known. Neither changes a bit.

- **Experts in VRAM by columns** (`--slab-cols on`). An expert multiplies its input by a first matrix, sets the negative
  results to zero, and multiplies the rest by a second matrix. About one of the 4,096 values in eight is not zero. The
  slab keeps the second matrix by columns, so the GPU reads only the columns of those values: about 0.3 MB instead of 1.6.
  Two small kernels turn the matrix in place, about 10 µs per expert: at the start, during the refill after a prompt, or
  at the first use.
- **The first block from a table** (`--mix0-cache`). The first block reads the embedding of the token and nothing else, so
  its large product is the same every time a token comes back. The results of the last 1,024 distinct tokens stay in
  page-locked RAM (76 MB in all). In a text of 500 tokens that starts with an empty table about half of the tokens are
  found.

While the CPU threads wait for the next layer, they read the RAM experts that will probably be needed there into the
processor's caches (`--warm on`); an expert whose first matrix is already in the L3 cache takes about half the time. The names
come from two places. One is the routing prediction of the GPU, which pauses while few experts are loaded from the SSD. The other
costs the GPU nothing (`--warm-guess 6`): the processor sees the output of every router anyway, and a linear map turns the 48 best
scores of one layer, the experts of the two layers before it and the experts used lately into scores for the next layer. The first
layer is guessed from the embedding of the token. On sixteen texts that the map was not made from, its six names per layer (twelve
for the first) hold 54 % of the RAM experts really used; the past use alone gives 27 %. A wrong name costs a little memory traffic
and never changes a result. The map is one file of 23 MB, `experts-guess.bin` beside `nc.exe`. It holds fitted weights and no text, and
`tools\route_map\route_map.py` makes it from the prompts beside it. Without the file, or with a damaged one, the guess is off.
A step of two tokens (the speculative head) guesses for both: each expert keeps the better of its two scores, and twice as many
names are read, at most 24.

A better list comes a little later (`--late-lookahead on`, the default since 1.4.0). While the GPU computes the shared expert of a layer,
it also multiplies the streams, as they are by then, with a copy of the next layer's router in 4 bits per weight (22 MB for all layers).
About 70 % of its first names are right. It replaces the guess of the processor as soon as it arrives, which is also while the host waits for the SSD.
It names experts in RAM only. The look-ahead that reads from the SSD (`--lookahead`) then runs only after a prompt of 1,024 tokens or
more, where many experts still come from there.

<a id="dense-feed-forward-layers-in-one-launch"></a>

## Dense feed-forward layers by columns

Four blocks of the model have a dense feed-forward layer (12,288 hidden units), and the 28 mixture-of-experts blocks
each have a shared expert (4,096 hidden units); their weights are FP8. In 1.0.1 each ran as two kernel launches: the
first matrix with the activation, then the second matrix. Since 1.1.0 the second one reads only what it needs.

The activation gives exactly +0 for every non-positive input, and a large share of the hidden units are +0 on any
token. The second matrix is therefore stored by columns (the same bytes, no second copy), and the kernel reads only
the columns of hidden units that are not +0. A skipped term would have been `fma(w, +0, p)`, which equals `p` except
that it can turn a -0 running sum into +0; every output is formed as +0 plus its terms, so that sign never reaches
it. The activation never returns -0, NaN or infinity, and the FP8 weights are finite (checked at upload), so the
results are bit for bit those of the product by rows. The layer-major ingestion pass needs the second matrix by rows:
it makes row copies, one block at a time. `--ffn1 off` restores the two launches of 1.0.1, which read every row.

Until 1.3 both products ran in one launch, whose thread blocks took the parts of the second as the hidden units became
known. Each thread block read the columns for its own batch row, so a step of two tokens read a column twice when both
needed it. With `--ffn-cols on` (the default) there are two launches again: the ordinary matrix product, then a kernel in
which every group of 32 threads lists the columns of its part that are not zero for some row, and reads each of them once
for all rows. The additions and their order are those of the single launch, so the bits are too. The single launch
remains for batches of three or four rows, for hidden widths that are not a multiple of 1,024 and for `--ffn-cols off`.

## The two-pass output head

The output head (262,144 rows of 3,072 weights) is the largest matrix-vector product of a token and always on its
critical path. The sampler never needs all of its rows: with greedy decoding it needs the largest logit, and with
the default sampling only the rows that can pass the `--min-p` cut, which depends on the largest logit alone.

With `--head2 on` (the default, with `--pack12 on`) the packed head is stored as two complementary planes, with no
extra VRAM: plane H holds the sign, the three high mantissa bits and the exponent of each weight (a block exponent
per 32 weights and a 4-bit offset per weight; 3,168 bytes per row), plane L the four low mantissa bits (1,536 bytes
per row). Together they are exactly the 12-bit packed row; the packing's few exception weights are used exactly in
both passes.

1. **Coarse pass.** Every row is computed from plane H alone, with each weight's four missing bits replaced by the
   middle of their range. For each row the pass also computes a bound on the difference between this coarse value
   and the logit the full pass would compute: the quantisation error of every weight, plus a rounding-error bound
   for every addition of both passes (the standard bound for floating-point sums in any order). The bound is rounded
   upward, so the coarse value plus the bound is never below the full logit. It is a proof, not an estimate.
2. **Selection.** The row with the highest upper bound is computed exactly; its logit is a lower bound of the
   largest logit. Every row whose upper bound reaches the sampler's cut computed from it (with a margin far larger
   than any rounding of that comparison) is selected. No row the sampler can keep is left out.
3. **Exact pass.** The selected rows are computed exactly, with the arithmetic of the full pass, from both planes.
   The candidates, their logits and the largest logit are the ones the full pass gives, so the sampled token is the
   same.

The engine falls back to the full pass when the proof does not apply: an input that is not finite, a bound too
large, more than 65,536 selected rows, or `--min-p 0` with a temperature above 0 (the softmax then needs every
logit). Commands that need whole rows (`nc check`, `nc logits`, `nc score`) always run the full pass.
`--head2-verify` runs the full pass after every two-pass step and stops the program unless both give the same
candidates, values and token. `--head2 off` restores the single pass.

## The draft head

The two-pass head still reads two thirds of the head's bytes for every token, and nothing else can start until the token
is known. With `--draft-head on` (the default since 1.2.0) the engine works in windows of four tokens:

1. **Draft.** A 1-bit copy of the output matrix (one sign per weight and a scale) ranks all 262,144 rows. The best
   ones, about 1,000 on average with the default sampling, are computed exactly, and the sampler draws a token from
   them. The engine goes on with that token at once. This takes about 0.16 ms of GPU time instead of about 1.0 ms.
2. **Certification.** The two-pass head of the previous section then runs for the four hidden states together, so its
   first plane is read once for four tokens. The pass is cut into pieces that are placed in front of a gate that waits
   for an SSD read, so most of it uses time in which the GPU would wait. What is left runs before the last draft of
   the next window.
3. **Repeat of the draw.** Every draw is repeated on the certified candidates from the same random state. Only then is
   the token shown, or used to stop. If the certified token differs, the engine goes back to a checkpoint and feeds at
   most seven tokens again.

**Why the text is exact.** The draft decides nothing that is kept. Each token handed out was drawn from the candidates
of the certified head, with the random number that the plain path would have used, and every state after a wrong
proposal is computed again from the right tokens. The bound of the certified pass is a proof for each row, as for one
state ([the bound](CORRECTNESS.md#the-bound-of-the-draft-heads-certified-pass)).

**This is not a draft model.** Every token still goes through all 40 blocks with the full weights; only the last
matrix product is anticipated. The model's multi-token-prediction block is not used here; the
[speculative head](#the-speculative-head) uses it.

**What it costs.** About 165 MB of VRAM: 32 experts fewer in VRAM at the default reserve, 64 fewer with
`--vram-reserve-mb 256`. Text arrives in groups of up to four
tokens, and the second token of an answer appears about eight steps after the first. A wrong proposal costs about 90
ms. None appeared by itself in the runs made during development, about 11,000 drafted tokens; the tests force them.
After two wrong proposals within 64 tokens the next 128 tokens are generated without the draft.

**When it is not used.** The draft needs a sampler that can work from the best candidates: temperature 0, or `--min-p`
above 0. With penalties, `logit_bias`, log probabilities, a recording of the engine's internals, `--lookup`,
`--logits`, `--force-ids` or `--head2-verify` the two-pass or full head runs as in 1.1.0. Where the next word is very open, single tokens also use the two-pass head. The load
log says why when the draft head is not available.

## The speculative head

An option, **experimental and off by default** (`--mtp-spec on`; [how to use it](USAGE.md#the-speculative-head)). The
checkpoint has an extra block (MTP, multi-token prediction) that guesses the token after the next one.

1. **Guess.** After a token is drawn, the extra block runs on it and on the final hidden state before it. It uses the 256 of
   its 512 experts that count most, coded again in 2 bits per weight and kept in VRAM; the others are left out. A 1-bit
   ranking picks the best rows of the output head. It reads a quarter of them: the rows lie in 4,096 groups of 64 similar ones, and the
   centres of the groups say which are worth reading. The groups are computed from the weights at the start (about 1.5 s with this option). The random number of the next draw is already known, so the guess is the
   token the sampler would draw with it. 32 repetitions with noise on the logits vote; the share of the votes is the
   confidence.
2. **Two tokens in one step.** When the confidence reaches 0.5, the drawn token and the guess go through all 40 blocks
   together. Each weight is read once for both, and each row is computed as it is alone: whatever could depend on the
   grouping runs once per row.
3. **Check.** The sampler draws from the first row as usual. When it draws the guess, the second row is already there. When
   not, the second token is taken back: the mixer states after the first token are copied back, the attention caches get
   shorter, and the uses counted for the experts are restored.

**Why the text is exact.** The guess decides only what is computed next to the current token. Every token that is shown was
drawn from the logits of the full model, with the random number of the plain path. A wrong guess costs time only.

**It watches its own use.** The engine keeps the times of the steps and the share of right guesses for this text, runs a
guess only when it is expected to save time, and pauses for 128 to 2,048 tokens when it does not.

**What it costs:** 586 MB of VRAM, taken from the experts of the main model, and 33 MB of RAM. The second token brings its
own misses: 6 to 8 reads from the SSD per step on code at 17 GiB. [Figures](PERFORMANCE.md#the-speculative-head).

## Lookup drafts

An option, off by default (`--lookup N`, 1 to 3; `nc run` and `nc abbench` only). When the last `--lookup-min` tokens
(6) already occurred in the prompt or in the text generated since, the N tokens that followed them are proposed, and
the current token and the proposed ones go through the model in one pass. The sampler draws as usual from the first
row; while it draws the proposed token, the next row is already there. At the first difference the rest is thrown
away. This helps when an answer copies its context, such as the edit of a given program.

The tokens are those of a run without it. The matrix products read the weights once and compute each row as they do
alone; everything whose result could depend on the grouping (the linear-attention step, the attention step, the
routing, the sums of the experts, the output head) runs once per row with the arguments of a single step, and the
state is put back behind the last row that was kept.

It takes 32 MB of VRAM for each proposed token, and the draft head is not used with it: both propose the next tokens.
Measured gains: [history of the measurements](history/PERFORMANCE-1.0-to-1.5.md#what-the-changes-of-120-were-worth).

## Weights read ahead on the GPU

A matrix product is faster when its matrix is already in the GPU's L2 cache (3.6 to 5.6 microseconds for the matrices
in question). Some small kernels therefore get extra thread blocks that read the weights of the kernels queued behind
them. These blocks compute nothing and write only one scratch word, so no value can change.

`--gpu-ahead` is a sum of places; the default 21 is 1 + 4 + 16. The gate of the
[doorbell](#the-doorbell-with-queue-ahead) reads the next weights while it waits for the CPU (1), the copy of the
router's output reads part of the mixer's matrix (4), and the kernel behind the mixer reads the first matrix of the
shared expert (16). The first one pays only when the gate really waits, so it is used only in blocks with an SSD read
or at least 6 experts on the CPU. `--gpu-ahead 0` turns it off.

Extra blocks make their kernel longer. The reader (`--gpu-reader 24`) is therefore a kernel of its own, on a branch of the block's
[graph](#one-graph-per-block) that nothing waits for: it starts with the routed sum and reads the up projection, the next router
and 24 MB of the next mixer matrix while the short kernels run. It takes every third group of four rows (every second one with
`--chain-gates off`), so the mixer product finds cached and uncached rows side by side, and that product marks what it loads itself as
the first to leave the cache. Where the launches go out as graphs it replaces the places 1 and 4 of `--gpu-ahead`;
elsewhere these stay in force.

## What moves between the tiers

The engine keeps a heat for each expert: a count of its uses that fades with a half-life of 50 tokens and starts from
the usage file. These rules decide where an expert is held and when it is read, never what is computed.

- **Promotion from RAM to VRAM.** An expert is promoted when its heat exceeds 1.5 times that of the coldest VRAM
  expert plus a margin. The margin is 10 since 1.2.0 (it was 3): with the small one, experts of nearly equal use were
  swapped, and the one pushed out of VRAM returned to the SSD and was soon missed. The copy runs on a GPU stream of
  its own while the output head is computed, and the expert stays usable in RAM until the copy has finished.
  Since 1.5.0 the heat is first multiplied by a factor of the layer, 0.4 to 2.5: larger where the GPU has lately waited for the
  processor, because one expert more in VRAM saves time only there.
- **Eviction from RAM.** When an expert is read from the SSD, one RAM resident leaves. In 1.1.0 it was the one with
  the lowest heat, so an expert that earlier conversations used a lot stayed although the present one never asked for
  it. Since 1.2.0 a second counter without the usage file decides (`--evict-by use`): experts that this conversation
  has not used leave first.
- **After a long prompt** the heat is set from the prompt's routing. `--ingest-heat auto` weighs the whole prompt
  after prompts of at least 16,384 tokens, or after every prompt when the arena is below 19 GiB, and only its end
  after shorter ones.

- **Back into RAM.** Since 1.3.0 an expert that a promotion pushed out of VRAM is read back into RAM between two tokens,
  while no step waits for the SSD (`--read-back 2`). One load in six had been such an expert coming back.
- **A library of routings** (`--topics auto`, on by default since 1.4.0). A conversation says little about its topic in its first
  tokens. The library is a file of 2 MB, `experts-topics.bin` beside `nc.exe`: for 143 recorded texts (code, mathematics,
  science, history, advice, French and other languages, stories, everyday questions) it says how often each expert was used, one
  byte per expert and text. After 20, 40, 60, 100, 200 and 350 tokens, and after a prompt read in one pass, the engine compares the experts
  the conversation has used with those of the recorded texts. The experts of the texts most like it leave RAM last, and those
  that are on the SSD are read back first. This is computed on a thread of its own, and your own history counts too: with a long
  one the library only refines. Without any history the library also gives the first placement.
  From a prompt of 1,024 tokens on, earlier turns of the conversation included, the library stays out until the next
  conversation: such a prompt has shown which experts the text needs, and the library would push them out of RAM.
  The file was made from recordings of the model at work, on prompts written for it (`tools\topics`). It holds no weight and no
  text, and nothing about your conversations is added to it. It cannot change a token. On a subject that none of the 143 texts
  resembles it may cost a little time instead of saving some. With a missing, damaged or foreign file the engine works as without
  one. `--topics off` turns it off, and [`nc topics`](USAGE.md#other-commands) makes a library of your own.

`--evict-by heat`, `--promote-margin 3`, `--promote-stream off`, `--promote-tail off`, `--ingest-heat legacy`,
`--read-back 0` and `--topics off` restore the rules of 1.1.0, except the factor of the layer, which has no option.

## The VRAM that is really free

Windows gives every program a budget of video memory that is smaller than the card. Up to 1.2.1 the slab was sized by that
budget: with `--vram-reserve-mb 256` about 1 GB of the card stayed unused. Since 1.3.0 the engine asks the driver's
management library (NVML) how much is physically free and fills the card up to 512 MB of free memory: 128 to 160 more
experts on a 16 GB card.

- **Only with a `--vram-reserve-mb` below 1024.** The default leaves about 1.8 GB physically free for displays, browsers and
  games, as before. `--vram-floor-mb 0` brings the earlier rule back.
- **When another program takes video memory**, the engine notices it between two tokens (it looks four times a second; every
  2 s when idle) and gives slots back until 512 MB are free again. A program that took 1,000 MB at once left 86 MB for less
  than half a second. For a game, use the default reserve or the [game mode](USAGE.md#game-mode).
- **Without a usable NVML reading** the earlier rule holds, with one line that says so. The slab never goes more than 768 MB
  past the budget. Microsoft documents that a program above its budget may be slowed down; this was not seen here, with one
  display. Several displays, video calls and games were not tried.

## The key/value cache

The 8 attention layers keep keys, values and indexer keys per token. With `--kv fp8` (the default) each group of 128
values is stored as FP8 E4M3 codes with a power-of-two scale: 648 bytes per token and attention layer instead of
2,560 in fp32. Beyond 2,048 tokens of context the attention becomes sparse: an indexer selects which earlier
positions each token attends to. The caches grow 2 MB at a time and borrow VRAM from the expert slab when they need
it; a new conversation gives that VRAM back.

The model has no position encoding, and its configuration allows 1,048,576 positions. With `--ctx 1048576` the caches
take 5.06 GiB when the window is full, against 1.27 GiB at 262,144 tokens. That VRAM comes from the expert slab, so
generation slows down as the context fills.

## Prompt ingestion

Fed token by token, a long prompt would go through the whole token path once per token, with the expert reads and
the waits that come with it. The **layer-major pass** instead processes the whole prompt one layer at a time: each
layer's dense weights are applied to all tokens at once, and each expert is fetched once per segment of the prompt,
not once per token. With the default `--ingest auto`, a prompt whose part before its last token has at least 150
tokens goes through it (`--ingest-min`); one segment holds up to 65,536 tokens, and a longer prompt is cut into
equal segments.

- **Memory.** The pass runs inside the engine and takes its VRAM from the expert slab: before the pass, the slab's
  experts give up their slots, and the slab fills again during generation. Since 1.2.0 these experts are simply left
  to the SSD (`--ingest-vacate drop`), because the pass reads every expert once anyway: moving them into the RAM arena
  took 0.34 to 0.60 s and pushed as many others out of it. Those the pass reads from the SSD are kept in RAM on the way,
  over colder residents of layers it is done with (`--ingest-retain`). The slots are filled again in one go at the end of
  the second token step, behind the first token (`--ingest-refill after`), at most a third of them from the SSD: a pause
  of 0.17 to 0.27 s after the second token, and a first token that comes that much earlier. On the host the pass plans 0.7 to 0.9 GB (pinned read buffers and routing tables) and runs only when at least
  `--ingest-keep-gb` (1.5 GB) of RAM stays available after that. When it does not, 1.1.0 first tries smaller SSD
  readers ([below](#the-graded-ingestion-reader)); only when none fits does the prompt go through token steps, with
  a warning that names the remedy.
- **Where the experts come from** (`--ingest-source tiers`, the default): the VRAM slab in place, the RAM arena
  (converted for the GPU by 3 host threads) and the SSD for the rest. From a few thousand tokens on, a segment uses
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
- **Placement after the pass.** The routing of the prompt counts in the heat that places the experts for the
  generation that follows. `--ingest-heat legacy` counts it as 1.0.1 did; `exact` gives each prompt
  token the decay that token steps would have given it, and `mix` blends `exact` with the prompt's flat counts
  (`--ingest-heat-alpha`, default 0.75). `auto`, the default since 1.2.0, chooses between `legacy` and `mix`
  ([above](#what-moves-between-the-tiers)). The generated tokens do not depend on this choice, only the speed.
- **First use.** The GPU kernels are compiled when they are first needed; see
  [Compiled kernels and the kernel cache](#compiled-kernels-and-the-kernel-cache).

## The supply of experts

Up to about 8,000 tokens a prompt waits for its experts, not for the GPU. Version 1.3.0 removes much of that wait:

- **The checkpoint is never read through the Windows file cache.** Once a process has read a file through the cache, Windows
  serialises its other reads of that file: the SSD gave 4.0 GB/s where it can give 6.4. Every read of the model files is now
  unbuffered, and the token embedding rows in use stay in RAM (`--emb-cache`; since 1.5.0 the rows of the first
  32,768 tokens are there from the first step on).
- **RAM experts become GPU experts in one step**, 0.67 ms per expert instead of 1.08 (with AVX-512).
- **More read-ahead** (`--ingest-ahead`). Below 8,192 tokens the router of the next block runs early on the values of the
  current one, and the experts it asks for are read first. At 2,000 tokens, 90 % of the first three quarters of that list
  turn out to be needed. The real routing still decides what is used.
- **The kernels of the pass are loaded beside the start** of the engine, on a thread of their own, so the first long prompt
  does not wait for them.
- **The experts that make room for the pass are kept.** The pass borrows 864 to 1,376 expert slots. The experts it then reads
  again from the SSD are written into RAM on the way (`--ingest-retain`), and at most a third of the freed slots are filled
  from the SSD afterwards (`--ingest-refill-ssd`).

## The graded ingestion reader

The pass reads the experts it needs from the SSD through a pinned reader: by default 16 reads in flight, 48 buffers
of 4 records. That reader is most of the host memory the pass plans (about 0.75 GB at 4K). In 1.0.1, when the RAM
available minus the plan was below `--ingest-keep-gb`, the pass was refused and the prompt was fed token by token,
about ten times slower.

With `--ingest-budget graded` (the default) the engine plans three smaller readers in turn before it gives up:
16 x 32 x 4, 8 x 12 x 4 and 4 x 8 x 2 (about 0.54, 0.27 and 0.16 GB at 4K). Planning reads and allocates nothing;
the first plan that leaves `--ingest-keep-gb` available runs. A smaller reader keeps fewer reads in flight, so the
pass may wait longer for the SSD, but it computes exactly the same thing: the reader holds full records, whatever
the arena's layout, and only the order in which reads complete changes, which the pass's results do not depend on.
On a quiet 32 GB machine at the default arena the default reader fits, so the smaller ones are reached only when
other programs take RAM. `--ingest-budget fixed` restores 1.0.1's rule; `--ingest-io` fixes one reader.

## Very long prompts

The ingestion pass reads the experts once per segment of the prompt, so few long segments mean few reads. The cost of
attention grows with the context. Version 1.2.0 changes both parts, and every change keeps the results of the pass bit
for bit:

- **The largest segment that fits.** When the wanted segment did not fit in the free VRAM, the engine halved it until
  it did. It now searches the largest one that fits, in steps of 256 tokens.
- **Parked attention caches** (`--ingest-park auto`). At a million tokens the caches of the eight attention blocks
  take 5.4 GB of VRAM, although the pass uses one at a time. When they leave no room for the wanted segment, some of
  them wait in RAM during the pass and take turns on the GPU. The RAM is lent by the expert arena, at most half of it,
  so no extra memory is used; the experts that lived there are read again afterwards.
- **Fused search of the 2,048 positions.** Beyond 2,048 tokens each token attends the 2,048 positions with the best
  indexer scores. The pass used to store the score of every pair and read the table several times. From 32,768 tokens
  on, it now takes a threshold from a sample, keeps only the scores at or above it while they are computed, about
  3,000 for each token, and picks the best 2,048 of that list. The threshold is only a guess of how long the list
  gets. A list that is too short or too long is detected, and that row is searched the old way. A list of at least
  2,048 entries contains every position that can be selected, ties included, so the selection is exact.
- **Integer pre-filter.** From 40,960 tokens on, 8-bit dot products first give an upper bound of every score; only the
  positions whose bound reaches the threshold get their exact score, computed by the same operations as before. The
  bound is [proved](CORRECTNESS.md#the-bound-of-the-ingestions-integer-pre-filter), so the list is the same.
- **Attention on the selected positions** unpacks each cache row once for a block of rows, with the same additions in
  the same order.
- **Dense products.** The large products of the pass follow the summation order of token steps. A new kernel keeps
  that order and loads far fewer operands: it adds the partial sums of 32 threads once, where every thread added them
  all before.
- **Reads.** A thread of the pass hands over the records that arrive from the SSD, instead of the thread that queues
  the GPU work. The pass no longer computes the output of the last block after its mixer, because only the last token
  needs it, and that one is fed on its own.
- **Routing.** The processor picks the 10 experts of each token in one pass over the 512 keys instead of ten.

Version 1.3.0 goes on, again with the same results:

- **The integer pre-filter runs on the tensor cores** of the card, 3.2 times faster. The sums are exact integers, so the
  positions kept are the same.
- **Attention on the selected positions** keeps the query in registers: 1.8 times faster.
- **Dense products** unpack the weights of a block once and read them through the L1 cache: 1.2 to 1.5 times faster, from
  8,192 tokens on, for 124 MB of VRAM during the pass. The scale of 8-bit weights is applied before the products; the card
  checks every input against a proven bound, and outside it the former kernel does the product.
- **Zero activations** of the routed experts are skipped, and a segment is cut into larger parts (at most 21,846 tokens).
- **The first block** computes its input product once per distinct token.

Version 1.4.0, still with the same results:

- **The second matrices of the dense and shared FFNs** no longer need that former kernel. Their inputs are the activations,
  some of them so small (2^-120 and below) that they fell outside the bound in most blocks, and the product was then done
  twice over. Their scales are now kept apart and applied to the sums, as in token steps, which is right for every
  input. The dense FFN's matrix is unpacked as a whole: a third at a time gave the card too little to do.
- **Routed experts on two streams.** The last pieces of a product leave part of the card empty. From segments of 8,192 tokens
  on, consecutive parts of 8,192 rows go to two streams in turn, so that the next part starts in that space. This takes 128 MB
  of VRAM during the pass; without them the parts follow each other as before.
- **The last block** computes only what the state of its mixer needs, group of 2,048 tokens by group: since 1.2.0 this
  held for a whole segment or not at all, and the queries and the output gate were computed for nothing.
- **Fewer, larger submissions.** Windows leaves the card idle for a moment between two submissions. The pass now hands its work
  over 4,096 tokens at a time instead of 2,048, and starts the mixer of a block while the processor still routes the last tokens.

What each change was worth, in the history of the measurements: [1.4.0](history/PERFORMANCE-1.0-to-1.5.md#what-the-changes-of-140-were-worth),
[1.3.0](history/PERFORMANCE-1.0-to-1.5.md#what-the-changes-of-130-were-worth) and
[1.2.0](history/PERFORMANCE-1.0-to-1.5.md#contexts-beyond-262144-tokens).

## Images

The vision encoder runs on the GPU from the weights of the checkpoint. It holds no VRAM between requests: when a
request has an image that is not in the cache, the expert slab hands over the memory, the encoder's weights are
streamed from the checkpoint, and the slab grows back. Its kernels are compiled at the first image. An image becomes
rows of 28-pixel cells, one token for each cell and one at the end of each row. A request without an image does not
enter this code.

## Compiled kernels and the kernel cache

The engine's GPU kernels are compiled at run time for the card it finds. NVIDIA's run-time compiler (NVRTC, the two
DLLs next to `nc.exe`) turns each kernel's source into PTX, and the NVIDIA driver turns the PTX into machine code
when the kernel is loaded. Both steps keep their result in a cache folder; when the result is found there, loading
takes a fraction of the time.

By default the driver keeps that cache in one folder of the Windows account, shared by every CUDA program, where other
programs' entries can evict the engine's. In 1.1.0 the engine keeps its own: before the driver is loaded it points the
cache at `kernel-cache\` next to `nc.exe` (or `ChonkStream\kernel-cache` in the local application-data folder of the
Windows account when that folder cannot be written), limited to 512 MB. A `CUDA_CACHE_PATH` already set in the
environment is left as it is, and `--kernel-cache driver` (or `NC_KERNEL_CACHE=driver`) keeps the driver's shared
folder. The machine code is the same wherever it is kept, so results do not change.

In 1.0.1 the compiler's cache entries also depended on the folder `nc.exe` was started from, so every start from a
new folder compiled all the kernels again. In 1.1.0 they no longer do: the kernels are compiled once, at the first
start after installation, and again only after an update of the engine or of the NVIDIA driver. With 1.3.0 that first
start was ready after about 20 s instead of 14, and its first long prompt (4K tokens) took about 19 s instead of 4 (one run
at `--ram-gb 17`; 1.1.0: about 3 s and 8.6 s more). Later starts, from any folder, do not pay it. The thread that loads the
kernels of the ingestion pass stops after 2 s when the cache is empty and goes on once the engine has started, so that it
does not hold the start back.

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
([API.md](API.md#health-and-live-statistics)), and the chat page draws the memory line of its message box from them.

## Around the engine: server, tools, sandbox, network exit

`nc serve` is one process with a small HTTP server of its own. One thread runs the model; other threads answer the
routes that do not need it, so `/health` and token counts never wait for a generation.

- **One check before every route.** The address, the origin, the API key and the token of a request are checked from
  its first lines, before the body is read. The list of routes and their classes is one table in the source, and a
  test fails when a route is missing from it.
- **The tool loop runs in the client.** `/v1/chat/completions` only returns the calls of the model. The chat page
  sends each call to the server's tool routes, shows you the question when there is one, and gives the result back to
  the model.
- **Programs run in a sandbox.** A script or a local MCP server is started by a small helper, `nc-sandbox.exe`, under
  a Windows identity made for that call. By default it has no network, cannot write and cannot read your files. If the
  helper is missing or the sandbox cannot be set up, nothing runs.
- **One network exit.** Every outgoing request of the tools goes through one module that checks the real address, asks
  about new sites and writes a line into a local list. Nothing else in the engine opens an outgoing connection.
- **Jobs** use the same queue as your chats and give way to them. A job's state is written to the disk after each step.
- **The agent mode** is a job with tools of its own, on a private copy of a folder. The model never gets the tools of the
  chat there. Programs run in the sandbox on a throwaway copy of the copy, and the real folder is written only by your yes
  to a change at the end.
- **Another computer** is told from this one by its address, the `Host` header and the headers of proxies. It gets the
  routes of the model, with the key; each other part is a separate option.

What these protect, and what they do not, is in [SECURITY-MODEL.md](SECURITY-MODEL.md).

## Where the code is

```text
src\main.cpp      the nc.exe command line, chat, server glue, run report
src\common\       shared base definitions, the start-up processor check
src\load\         checkpoint reader (safetensors), configuration, dense weights
src\tok\          tokenizer (tekken.json) and chat template
src\gpu\          CUDA driver API, NVRTC kernels: linear layers, 12-bit packing, mixers, attention, experts
src\cpu\          expert kernel (AVX-512 and AVX2 fallback), compact records, canonical expert arithmetic
src\tier\         the three tiers: VRAM slab, RAM arena, SSD reads, placement, promotions
src\expfile\      readers of the two expert files
src\model\        engine, sampler, sessions, validation against the reference
src\prefill\      the layer-major ingestion pass
src\server\       HTTP server, OpenAI-style API, access check, workspace, snapshots, privacy, internals
src\runs\         recorded runs, replay, jobs
src\agent\        the agent mode: the private copy, its tools, the review
src\tools\        the server's tools, approvals, record of outside text, sandbox client
src\mcp\          MCP client and server
src\net\          the network exit
src\retrieval\    local search indexes
src\vision\       image decoding and the vision encoder
ref\              numpy reference model (ncref.py) and tiny synthetic checkpoint generator (make_tiny.py)
docs\             SPEC.md and spec\ (the model), DESIGN.md (the engine), EXPFILE.md, PREFILL-DESIGN.md,
                  ckpt_inventory.txt (the list of the checkpoint's tensors)
probe\            hardware probe
assets\           params.nano.json, a stand-in configuration rebuilt from the model's published values, for tests;
                  experts-guess.bin, the map of the expert guess (made by tools\route_map); experts-topics.bin, the
                  library of routings (made by tools\topics)
```

## Repository layout

```text
start.ps1, start.bat  single entry point: builds if needed, starts the server, opens the chat page
doctor.ps1            checks the PC and says what to do next; changes nothing
build.ps1, env.ps1    build script (& .\build.ps1 list) and toolchain environment
src\                  the engine (detailed above)
web\                  chat page (chat.html, served by the engine with --page), a relay for older engines (relay.py) and a
                      mock server for work on the page without the model (dev\mock_server.py)
python\               the Python package chonkstream
update.ps1, uninstall.ps1  update with checksum and rollback; removal by group
tests\                one self-checking program per module, the input recipes (make_inputs.ps1) and the relay tests (Python)
ref\                  numpy reference model (ncref.py), tiny synthetic checkpoints (make_tiny.py)
docs\                 these documents, img\, and the design documents (SPEC, DESIGN, EXPFILE, ...)
tools\                toolchain set-up, distribution folder, expert-file tools (expfile\, expfile2\), sandbox helper
                      (sandbox\), notification-area icon (tray\), hardware fit, storage and bug-report scripts, demo
                      recorder (demo\), the map of the expert guess (route_map\), helpers
probe\                hardware probe
bench\                benchmark suite (run_bench.ps1, summarize.py, prompts\), charts (plot.py), diagrams
                      (make_architecture.py), fidelity\, the trial tasks of the agent mode (agent\), a 16 GB card made
                      to look like a 12 GB one (sim12gb.ps1, with tools\vramhold.cpp)
assets\               params.nano.json, a stand-in configuration for tests
LICENSE, NOTICE       MIT licence; third-party notices
```

Created locally, never committed: `build\`, `dist\` (with `dist\data\`, the data folder of the server), `data\`
(expert files), `logs\`, `bench\results\`, `bench\fidelity\results\`, `usage.bin`, `kernel-cache\` (next to `nc.exe`),
`start.settings.json`, session files.
