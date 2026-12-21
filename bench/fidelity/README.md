# bench/fidelity — does the engine compute the model faithfully?

This folder measures **fidelity**, not speed: whether the numbers the engine produces are the numbers the model
specification says it should produce. It gives five kinds of figures, each with what it means and what it does not.

**What fidelity is measured against.** Two things only:

1. the project's own **NumPy reference implementation** of the model specification (`ref/ncref.py`, written from
   `docs/spec/`, float32, weights decoded exactly; see `ref/README.md`), and
2. the engine's **internal consistency** (the same logits whatever the memory placement, the same tokens for the
   same seed, FP8 caches against fp32 caches).

**No comparison with the vendor's own runtime was run.** The reference is an independent reading of the same
specification by the same project; an error in that reading that both implementations share would not show here.
The perplexity texts below exist so that anyone with another runtime can close that gap (see "Comparing with another
runtime").

## Running it

Needs: a built `nc.exe`, the checkpoint directory (with `tekken.json`), an NVIDIA GPU, Python 3 with numpy
(`-Python <path>` if `python` on the PATH has no numpy), and RAM for the arena plus about 5.5 GB.

```powershell
cd bench\fidelity
powershell -ExecutionPolicy Bypass -File .\fidelity.ps1 -Nc ..\..\build\nc.exe -Ckpt <checkpoint dir> -Set quick
powershell -ExecutionPolicy Bypass -File .\fidelity.ps1 -Nc ..\..\build\nc.exe -Ckpt <checkpoint dir> -Set full -RefDir <dir with ncref dumps>
```

With all parts (the default), `-Set quick` is 15 engine runs (6 scoring, 6 exactness, 3 determinism), `-Set full`
31 runs (22 scoring, 6, 3); part c adds one run per reference sequence found (5 with the project's dumps, two of them
of 2,169 tokens). On the test machine (RTX 5070 Ti, NVMe SSD) a run takes 12 to 25 s, a 2,169-token one about 75 s:
quick is about 4 minutes, full with the dumps about 13 minutes. `-Parts ppl` alone: 6 or 22 runs.

Options: `-Parts ppl,ref,exact,det` (any subset), `-RamGb 12` (the RAM arena of every run, fixed so that runs are
comparable), `-RamGbAlt 6` and `-VramGbAlt 2` (the other RAM arena and expert VRAM of the exactness check), `-UsageSeed <usage.bin>` (every engine
process starts from a copy of this usage file; default: none), `-FullStride 8` (every 8th position keeps its whole
logit row, for KL and largest-difference figures), `-KeepRaw` (keep the `.npz` score files, about 1 MB per kept row),
`-Batch 6` (engine processes per GPU-lock section), `-Python <python with numpy>`, `-Out <dir>`.
The machine needs the RAM arena plus about 5.5 GB free; the script refuses to start a run otherwise.

Outputs in `-Out` (default `results\<date>-<set>`): `results.json` (every figure), `summary.md` (tables, with a
ready-to-paste block between `<!-- FIDELITY:START -->` and `<!-- FIDELITY:END -->`), `steps.json` (every engine
command, exit code and duration), `logs\` (engine output). Paths of the machine are replaced by placeholders in all of them.

Everything goes through `nc score` (teacher-forced: the engine is fed the given ids and writes, per position, the
log-probability of the next id, the top-64 logits and, at chosen positions, the whole fp32 logit row) and `nc run`.
Scoring runs pass every option that could change a result explicitly (`--kv`, `--iq`, `--pack12`, `--expfile`,
`--ram-gb`, `--provider tier`), so neither a default nor an environment variable decides what is measured.

## The figures

### a. Perplexity (fp32 caches and FP8 caches)

`texts/` holds 11 fixed texts, 5,300 scored tokens in total (`-Set quick`: the first 3, 1,210 tokens): narrative
prose in English and French, a science explanation, step-by-step instructions in French, a worked mathematical
proof, two conversations (English, French), Python code written for this benchmark, and three excerpts of this
project's own documentation and C++ source. All are MIT-licensed (original writing, or this repository's files);
`texts/manifest.json` records for each one its SHA-256, its size, its token count and the SHA-256 of its token ids.

The evaluated sequence of a text is `BOS + tokens(text)` (`texts/ids/*.ids`, the same ids the script regenerates and
checks with the engine's tokenizer). The text is the whole file, its final newline included; no special token other
than the leading BOS is in the sequence, and BOS itself is never a target. A sequence of n ids has n − 1 scored positions: position i predicts id i + 1
from ids 0..i. NLL is the mean of −ln p(next id) over the scored positions, in nats; perplexity is exp(NLL). The
overall figure weights every token equally.

*It means:* the model, as this engine computes it, assigns that probability to these texts. *It does not mean:* a
quality score of the model in general (11 short texts), nor a comparison with published perplexities, which use other
texts, other tokenizations and other context lengths. Its value is as a **fixed point** that another implementation
can reproduce on exactly the same ids.

### b. FP8 key/value cache against fp32 cache

The FP8 cache (`--kv fp8 --iq fp8`, the default of `nc run`, the vendor's own serving mode) stores the attention keys
and values as E4M3 codes with power-of-two scales per group of 128 values. It is a deliberate approximation, so this
part measures its size on the same texts: top-1 agreement (does the most likely next token change?), the mean and
maximum KL divergence KL(fp32 ‖ FP8) over the positions whose whole row was kept, the largest logit difference (on
those whole rows, and on the shared top-64 tokens at every position), the change of NLL, and — where the top-1 token
differs — the fp32 margin between the two best tokens, which shows whether the disagreements are near-ties.

*It does not mean* that either cache mode is "right": both are exact implementations of their own arithmetic
(checked against the reference in part c); this part only says how far apart the two modes are.

### c. Engine against the NumPy reference

The reference writes dumps (`ref/ncref.py ... --out dump.npz`, `tools/kv_lref.py` for long prompts) holding the
logits of every token row it ran. The script feeds the dump's ids to the engine (`nc score`, the same cache mode) and
compares the rows: top-1 agreement, largest absolute logit difference and that difference relative to the largest
reference logit, mean KL. `refs.json` lists the dumps used, their cache mode and which ones repeat rows of another
(counted once). The summary states how many distinct positions and distinct id sequences were compared; it is
**tens of positions from a handful of sequences, not thousands**: the reference is slow (see below). It is a spot
check of the final logits, not a broad validation.

What the figures mean: with fp32 caches the engine and the reference make the same arithmetic choices
(`docs/DESIGN.md` section 3) but sum in other orders, so the rows are close, not equal. Measured on the short dumps
(up to 53 tokens): about 1e-6 of the largest logit. On the 2,169-token prompt (sparse attention: each row attends to
2,048 positions chosen by an indexer) the compared rows before position 1,230 stay within about 4e-6 of the largest
logit. At position 1,230 one expert choice is a near-tie (the reference's 10th and 11th routing keys differ by
3.3e-7) and the engine takes the other expert; from there the differences grow up to 0.034 of the largest logit
(1.04 at position 2,153), with the same top-1 at every compared row. With that one choice imposed on the reference,
every compared row stays within about 4e-6 of the largest logit again. Top-1 agreement
and KL show whether such differences matter for the output. With FP8 caches a value within an fp32 rounding error
of an E4M3 boundary can round
either way, and one such flip spreads: after a few hundred tokens the reference itself, perturbed by 1e-6, moves logits
by up to 0.4 (DESIGN.md section 3). FP8 rows of a long sequence are therefore reported, not judged (`"judged": false` in `refs.json`: shown in the table,
left out of the totals).

The project's own deeper check is `nc check --ref dump.npz` (every intermediate of every block compared, routing
near-ties explained); this benchmark compares the final logits only.

**Making a reference dump.** Python 3 with numpy, the checkpoint, and patience:

```powershell
python ref\ncref.py <checkpoint dir> --params assets\params.nano.json --ids 1,1000,20000 --out d.npz   # ~80 s, < 1 GB
python ref\ncref.py <checkpoint dir> --params assets\params.nano.json --ids <comma-separated ids> --gen 24 --out d.npz [--kv fp8 --iq fp8]
python tools\kv_lref.py <checkpoint dir> --params assets\params.nano.json --ids-file long.txt --out l.npz [--kv fp8 --iq fp8]
```

`ref/README.md` gives the cost: about 80 s for 3 tokens through all 40 blocks with a warm file cache, under 1 GB of
memory; a full dump takes about 6 MB of memory per token, so beyond roughly 150 tokens use `--lite` (final logits
only). The time grows with the number of tokens; for long prompts it was not measured for this benchmark, plan for a
long CPU job. Add the new dump to `refs.json` with the `--kv` / `--iq` it was made with (dumps do not record it) and
pass `-RefDir`.

### d. Exactness: what must be bit for bit identical

The same 96 ids (the start of the first quick text), whole rows 40..94 hashed with SHA-256, fp32 caches, against a
base run (`--ram-gb 12`, derived expert file in use, plain BF16 dense weights):

| change | claim in the sources | why |
|---|---|---|
| a second process with the same options | identical | no run-to-run nondeterminism |
| `--ram-gb 6` instead of 12 (same experts on the GPU, fewer in RAM, more read from the SSD) | identical | every routed expert is computed in one canonical arithmetic whichever tier holds it and wherever its bytes came from, and summed in the router's order (DESIGN.md "Canonical-sum step", tests/t_canon, t_tier, t_engine) |
| `--vram-gb 2` (about 600 experts on the GPU instead of about 2,100: many more computed by the CPU kernel) | identical | the same canonical arithmetic on the GPU and on the CPU (as above) |
| `--expfile off` (experts read from the checkpoint shards instead of the derived file) | identical | the file holds the same bytes, verified at open (DESIGN.md "SSD misses served by the derived expert file (19 Dec)", the expert-file checks of tests/t_tier) |
| `--pack12 on` (12-bit lossless packing of the large BF16 matrices) | **not** identical, close | every weight is verified bit-identical after upload, but a row holding an exception weight is summed in another fp32 order (DESIGN.md section 3): the summary reports the measured difference instead of a pass |

*It does not mean* that other options (other `--kv`, the layer-major ingestion pass `--ingest`, other binaries) give
the same bits: they are not claimed to.

### e. Generation determinism

`nc run` on `texts/det_prompt.txt` with `--seed 1234 --max-tokens 64` and the default sampler (temperature 1, FP8
caches, packing on) three times: twice with the same options and once with `--ram-gb 6`. The generated token ids
must be the same in all three. *It means* a reported conversation can be reproduced; *it does not mean* that another
binary, another cache mode or another sampler setting gives the same tokens.

## Comparing with another runtime

The texts and their ids are the transferable part. With any implementation of Mistral 5 Nano that can return
log-probabilities:

1. feed `texts/ids/<name>.ids` (comma-separated token ids, starting with BOS = 1) — the ids, not the text, so that
   tokenization differences do not enter — with no chat template;
2. for every position i from 0 to n − 2, take ln p(ids[i + 1] | ids[0..i]);
3. NLL = −mean, perplexity = exp(NLL), per text and over all texts (token-weighted), and compare with
   `results.json` → `perplexity`.

Part b gives a scale: the FP8 cache, a small and deliberate approximation, moves the NLL by the amount shown there.
A runtime that computes in BF16 or quantises activations will differ from the fp32 column by its own approximation,
which is not necessarily an error; a difference far larger than that, or a different top-1 token at many confident
positions, points at a defect on one side. If the runtime exposes top-1 tokens, the top-1 agreement with the engine at
every position (from `nc score` with `-KeepRaw`) is the stronger comparison.

## Files

| file | content |
|---|---|
| `fidelity.ps1` | runs the engine (Windows PowerShell 5.1), then the analysis |
| `fidelity.py` | tokens → ids, reference planning, analysis and summary (Python 3, numpy) |
| `texts/*.txt, *.md` | the evaluation texts; `texts/manifest.json` their hashes and token counts; `texts/ids/` their ids |
| `texts/det_prompt.txt` | the prompt of the determinism check |
| `refs.json` | the reference dumps compared in part c and their cache modes |
