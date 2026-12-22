# Correctness

What "exact" means for ChonkStream (nc.exe), how the engine is validated against the project's numpy reference, which
test programs exist, and what has been verified and what has not. The mechanisms named here are described in
[HOW-IT-WORKS.md](HOW-IT-WORKS.md).

## Contents

- [What "exact" means here](#what-exact-means-here)
- [The numpy reference and nc check](#the-numpy-reference-and-nc-check)
- [Reproducibility](#reproducibility)
- [Test programs](#test-programs)
- [The fidelity benchmark](#the-fidelity-benchmark)
- [What has been verified, and what has not](#what-has-been-verified-and-what-has-not)
- [What 1.2.0 tested only lightly](#what-120-tested-only-lightly)
- [The bound of the draft head's certified pass](#the-bound-of-the-draft-heads-certified-pass)
- [The bound of the ingestion's integer pre-filter](#the-bound-of-the-ingestions-integer-pre-filter)

## What "exact" means here

In one line: **native expert weights, lossless BF16 packing, FP8 KV cache.** The weights are used as the checkpoint
stores them (with the FP8 rounding below, as the vendor's reference does); the arithmetic and the default attention
cache are not bit-exact with respect to an fp32 computation everywhere, and nothing was compared numerically with the
vendor's implementation.

- **Weights.** BF16 weights are used as stored; the linear layers that carry a `qscale_weight` (an FP8 block scale)
  are rounded to FP8 E4M3 with their power-of-two scales at load, as in the vendor's reference; MXFP4 experts are
  decoded from their 4-bit codes and 8-bit scales exactly. 12-bit packing is reversible: every packed weight is
  verified identical, after the upload, to the weight it encodes. The expert file is verified identical to the
  checkpoint, byte for byte. The second expert file (1.1.0) drops only hidden units whose second-matrix codes are all
  zero and stores the scale bytes as palettes; it is verified record by record against the first file, by bytes where
  no unit is dropped and by the outputs of the canonical arithmetic otherwise
  ([why that is exact](HOW-IT-WORKS.md#compact-expert-records)).
- **What 1.2.0 changes.** Nothing in the tokens of a text request with the default options. The draft head hands out
  only tokens drawn from the certified candidates; the weights read ahead write nothing that is used; the new
  placement rules decide where an expert is, not what it gives; the changes to the ingestion pass keep its results bit
  for bit ([why, one by one](HOW-IT-WORKS.md#the-draft-head)). The draft head and the placement and processor changes
  were checked on the real model against the four 500-token reference conversations of 1.1.0 (the hashes of the
  generated ids are `127858a998403ae7`, `18987368ad747b4e`, `807ddd7f8bb1604a` and `0039b0ee6327c38d`), the placement
  and processor changes also by byte-identical logits. The changes to the ingestion were checked by tests that compare
  every bit (`t_ingest`, `t_attnb`, `t_gemm`), by one of the reference conversations and by one answer after 843,821
  tokens of context.
- **What changes the tokens in 1.2.0, only on request.** Penalties, `logit_bias`, `tool_choice: "none"` with tools, a
  thinking budget once it is reached, and `continue` when the engine no longer holds the state
  ([API.md](API.md#a-chat-request)). Tools, images and documents change the prompt.
- **What 1.1.0 changes.** Nothing in the arithmetic. Compact records, the two-pass output head, the single-launch
  feed-forward layers, the doorbell, the kernel cache and the graded ingestion reader each give bit-identical
  results, shown by the release tests and by the teacher-forced logits check: 1.1.0 at its defaults gives logits
  byte-identical to those of 1.0.1, with 12-bit packing off and on and through the ingestion pass. Every figure of
  this document was measured with 1.0.1 or earlier and holds for 1.1.0.
- **Arithmetic.** Activations are computed in fp32 where the vendor's implementation rounds intermediates to BF16
  (it also quantises activations to FP8 dynamically); this engine does neither, apart from a 22 to 23-bit fixed-point
  rounding of the expert input in the
  [canonical expert arithmetic](HOW-IT-WORKS.md#results-that-do-not-depend-on-where-an-expert-is). Accumulation
  orders also differ (12-bit packing, the canonical expert sum, the layer-major pass). The results are therefore not
  bit-identical to the vendor's, nor to a plain fp32 computation.
- **FP8 attention cache** (the default). A close variant of the vendor's serving format, and a lossy one. The
  vendor's code rounds values to BF16 before quantising them, this engine does not, so about 1 cached code in 30
  differs by one step. Against fp32 caches, FP8 caches agreed on 98.53 % of top-1 predictions over the 11 texts of
  the [fidelity benchmark](#the-fidelity-benchmark) (5,222 of 5,300 positions; where they disagree, the fp32 margin
  between the two best tokens was at most 0.54), for a perplexity of 4.558 against 4.555.
- **Prompt ingestion.** A prompt of 150 tokens or more is ingested by the layer-major pass, which adds numbers in
  another order than token-by-token feeding. With fp32 caches the difference stays in the last bits (during
  development, on a 3,000-token prompt: logits within 6.3e-5, the same top-1 at all 32 positions compared). With the
  default FP8 caches a last-bit difference can move a value across an FP8 rounding step, so **the generated tokens
  can differ from those of the token path**, while both are equally close to the fp32 computation. The fidelity
  benchmark below scores every position by token steps: it does not cover the pass. `--ingest steps` forces the token
  path.
- **Not compared with the vendor's implementation.** The reference below is the project's own implementation of the
  model, written from the published source code of the model's implementations and from its documentation. No
  numerical comparison with outputs of the vendor's implementation is part of the project's validation.

## The numpy reference and nc check

`ref/ncref.py` implements the specification literally, in numpy fp32, and runs on the real checkpoint. `nc check`
runs the engine on the same tokens and compares every intermediate array of every block with a dump of the
reference:

```powershell
& $env:NC_PY ref\ncref.py $env:NC_CKPT --ids 1,1000,20000 --out dump.npz
dist\nc.exe check --provider tier --ref dump.npz --tol 1e-3 --usage check_usage.bin
```

- `nc check` must end with `ALL: PASS`, or it names the first array that differs.
- The reference is slow and memory-hungry: its dump takes about 6 MB per token and outgrows 2 GB at about 150
  tokens; keep prompts to a few dozen tokens (`ref\ncref.py --lite` for longer ones: logits only, no per-block
  arrays).
- `--usage check_usage.bin` keeps the check away from your own usage file (a check counts as several conversations).
- By default `nc check` uses the settings of the reference: fp32 caches, no 12-bit packing. `--pack12 on` checks the
  packed weights. FP8-cache dumps need a two-step procedure described in [DESIGN.md](DESIGN.md), section 3.
- On the project's 53-token acceptance dump, through all 40 blocks, the final logits of the release engine differ
  from the reference by 2.4e-6 of the largest logit (2.3e-6 with 12-bit packing), with no routing difference,
  against a tolerance of 1e-3. The same figure holds with and without the expert file.

## The fidelity benchmark

`bench\fidelity\` ([README](../bench/fidelity/README.md)) scores fixed texts with the engine (`nc score`,
teacher-forced) and compares the results with each other and with reference dumps. Its full set, run on the release
engine (36 engine runs, 15 minutes, every check PASS):

| Part | Result |
|---|---|
| Perplexity, 11 texts (English, French, code, mathematics, conversation, technical text), 5,300 scored tokens | fp32 caches: 4.555 (mean NLL 1.5163); FP8 caches: 4.558 (1.5169) |
| FP8 against fp32 caches | top-1 agreement 98.53 %; mean KL 0.0016 nats, max 0.037 (667 full rows); NLL +0.0006 nats per token |
| Engine against the NumPy reference, final logits | fp32 caches: top-1 agrees at 85 of 85 positions (3 distinct sequences up to 2,169 tokens), largest difference 1.2e-4 before position 1,230 of the 2,169-token sequence, where one expert choice is a near-tie, and up to 1.04 after it (below); FP8 caches: 53 of 53 (one 53-token sequence), 0.018 |
| Exactness (55 full logit rows, SHA-256) | identical in a second process, at `--ram-gb 6`, at `--vram-gb 2` and with the expert file off; with 12-bit packing on: largest difference 2.5e-5, same top-1 at 55 of 55 |
| Determinism (`nc run`, seed 1234, 64 tokens, at 12, 12 and 6 GiB) | identical ids |

On the 2,169-token sequence with fp32 caches, the engine and the reference differ in one of their 60,732 expert
choices: at position 1,230, in block 18 (counted from 0), the reference's 10th and 11th best experts have routing keys
3.3e-7 apart (0.281429201 and 0.281428874), and the engine selects the 11th instead of the 10th. The later logits move
with it (0.12 at position 1,279, 1.04 at position 2,153), top-1 unchanged. With the engine's choice imposed on the
reference at that one place, the engine agrees with it within 1.2e-4 at all 49 full rows compared, with the same
top-1. The engine's own key values at that position cannot be read for a long sequence with 1.0.1, so its rounding
difference there is not measured.

The comparison with the reference is a spot check of the final logits on a limited number of positions, not a broad
validation. With FP8 caches, a long sequence was reported but not judged: after one rounding flip the FP8 values
spread (14 of 16 positions agree on a 2,169-token sequence). The reference dumps of that part are made with
`ref\ncref.py` and are not shipped; without them the benchmark runs every other part.

## Reproducibility

With the same binary, prompt, options and seed, the engine generates the same tokens whatever the amount of RAM and
VRAM, the placement of the experts or the order in which SSD reads complete. This was verified on the real model:
400 sampled tokens identical across several memory configurations with arenas from 5 to 17 GB, a different thread
count and the memory of a full context reserved; logits identical bit for bit across three placements. Sessions: a
run saved, then continued through three successive new processes with different memory settings, produced exactly
the tokens of the uninterrupted run.

Limits:

- verified on conversations of a few hundred tokens, on a chain of sessions up to 2,109 tokens, and by the benchmark
  suite on prompts up to 16,394 tokens (22 groups of repeated runs, identical;
  [PERFORMANCE.md](PERFORMANCE.md#determinism-and-sessions)); not on the longest contexts;
- options that change the arithmetic (`--kv`, `--pack12`, `--rank-sum`, `--ingest`) can change the last bits and, at
  a near-tie, the text;
- a prompt ingested by the layer-major pass can lead to a different (equally valid) text than the same prompt
  ingested token by token, because the two paths add numbers in a different order (see
  [Prompt ingestion](#what-exact-means-here) above). In the benchmark suite the two paths happened to give the same
  tokens for its 1K and 4K prompts. `--ingest steps` forces the token path.

## Test programs

Each test program in `tests\` checks one module against a plain reference and ends with a pass line (`ALL: PASS`, a
count of failed checks that must be 0, or `RESULT: PASS`) and exit code 0. Run GPU tests one at a time.

```powershell
& .\build.ps1 check       # builds, then runs every test that needs neither the model nor a generated file
& .\build.ps1 tests       # builds every test program
& tests\make_inputs.ps1   # writes the generated inputs (tiny checkpoints, reference dumps) into build\, a few seconds
```

`build.ps1 check` runs its tests one after the other. The fifteen tests of 1.1.0 took about 18 minutes in one run on
the development machine while other work used it; 1.2.0 adds the tests of the server, the tools and the page's stores,
most of which take seconds. Run the other tests from `build\` (or with the paths shown), one GPU test at a time. The
tests that need the expert files find them through `NC_ROOT` (`data\experts.ncx`, `data\experts2.ncx`, opened
read-only). On the 1.2.0 sources every test of the table passed once, except those listed as not run under the
table.

| Group | Tests |
|---|---|
| Need nothing but the toolchain (run by `build.ps1 check`) | `t_tok` (tokenizer and chat template), `t_npzw` (then `tests\t_npzw.py` reads its files with numpy), `t_server` (HTTP server and API against a mock generator), `t_load --no-real`, `t_avx2` (the AVX2 fallback kernels against the scalar reference and the AVX-512 kernels, bit for bit, including the start / join of the CPU experts; CPU only), `t_compact --no-real` (compact records on synthetic records: encoder, expander, validator, scalar evaluator and kernel against the full record and the canonical arithmetic, with negative controls; CPU only; without AVX-512 the kernel checks are skipped with a message), and on the GPU `t_base`, `t_stream`, `t_attnb`, `t_attn`, `t_gdp`, `t_gemm`, `t_ffn1` (the single-launch feed-forward layer against the two-launch one, bit for bit, synthetic shapes), `t_head2` (the two-pass output head against the full pass and the full-row candidate rule, synthetic), `t_engine` (the whole engine on tiny synthetic checkpoints against the numpy reference; uses the toolchain's Python) |
| The same, new in 1.2.0 (also run by `build.ps1 check`; no GPU) | `t_vision` (image decoding and layout), `t_workspace` (the stores of the chat page), `t_context` (forget, retention, changed files, books; its canary test requires a forgotten word to be nowhere in the data folder), `t_ops_config`, `t_ops_power`, `t_ops_game` (configuration file, GPU status and simulated sleep and GPU loss, game-mode rules), `t_caps_tools`, `t_caps_mcp`, `t_caps_retrieval` (tools, MCP client and server, search indexes), `t_sec` (attacks that must fail, [SECURITY-MODEL.md](SECURITY-MODEL.md#checked-by-tests)), `t_egress` (the network exit against local servers), `t_runs` (recorded runs and jobs) |
| Need nothing either (not in `check`) | `t_placement` (thread placement under 11 process affinity masks; CPU only), `t_cpucheck` (the start-up processor check runs before any other code: run it plain, with `$env:NC_CPUCHECK_TEST = 'report'`, and with `'lack:avx2'`, which must print one `fatal:` line and exit 1; `'lack:avx512vbmi'` does the same in a build made with `NC_MARCH = 'znver5'` and changes nothing in the default build), and on the GPU `t_session`, `t_belladv` (the doorbell: the gate kernel alone, other block layouts, late and never-released gates, against the doorbell off bit for bit; tiny checkpoints it writes itself, needs `NC_PY`), `t_earlyadv` (the early start of the CPU experts and the start / join protocol, same kind of references), `t_ffn1adv` and `t_h2adv` without arguments (synthetic parts); `t_sandbox <scratch folder> [--no-public]` (the sandbox; it creates and removes sandbox identities on the machine, and needs `nc-sandbox.exe` and `sb-probe.exe`), `python tests\test_page_untrusted.py` (the chat page in a headless browser against hostile text), `python -m unittest discover -s tests` in `python\`; `t_attn --lc huge` and `t_attnb --refhuge` (contexts of 524,288 and 1,048,576 positions against the token path and a CPU reference); `t_canon`, `t_cpuexp`, `t_gexpert`, `t_pexp` with `--no-real` |
| Use the real model (`NC_CKPT`) | `t_load` (all parts), `t_canon` (canonical expert arithmetic: CPU = GPU = scalar reference), `t_cpuexp`, `t_gexpert --no-bench`, `t_pexp`, `t_linear --no-bench`, `t_tier --no-perf` (tier manager), `t_ffn1 --real <model folder>` and `t_ffn1adv --real <model folder>` (every dense feed-forward layer and shared expert of the checkpoint), `t_head2 --real <model folder> <dump.npz>` and `t_h2adv --real <model folder>` (the checkpoint's output head); `t_fp8val` is a tool for the FP8 attention cache, checked with `tools\fp8val.py` |
| Need the real model and the expert files | `t_expfile [FILE]`, `t_xfadv <scratch folder> [--xf FILE]`, `t_compact` (also real records of the first file), `t_cxadv` (compact records as the RAM arena uses them, each record between inaccessible pages; CPU only), `t_cxtier <scratch folder>` (the tier manager with a compact arena: every read path and the fallbacks after injected failures), `t_tsnap` and `t_abadv` (the tier state snapshot behind `nc abbench`, for the compact arena, the full arena and the checkpoint); `t_s2read <model folder> <FILE>` is a read-speed measurement, not a pass/fail test |
| Need generated inputs (`tests\make_inputs.ps1`) | `t_prefill`, `t_ingest` (the ingestion pass inside the engine), `t_ingadv` (the heat weighting after the pass against a closed form, and the graded reader), `t_s2radv` (its part T7 also runs `build\nc.exe` when it is built), `t_mtp`, `t_kvadv build\kv_tk8 build\kv_tk8_fp32_fp32.npz` (part B also needs `build\kv_tk8_40k_32.npz`: `make_inputs.ps1 -Long`, several minutes of numpy), part 6 of `t_load`; `t_gsamp` needs a dump of the real model's logits (header of `make_inputs.ps1`) |
| Draft head and GPU chain (1.2.0) | `t_head2` part S5 (the bound for four states on every row, candidates against the one-state pass, checkpoint copy); `nc run --draft-fault MODE[:N]` disturbs every N-th proposal on the real model and the ids must not change; `t_chain <model folder>` (all read-ahead variants bit for bit on real weights); `t_gemm --mv-wide` (the dense products of the ingestion pass) |

Not run on the 1.2.0 sources: `t_fp8val` (a tool, not a pass/fail test), the real-model parts of `t_load`,
`t_cpuexp`, `t_compact`, `t_ffn1`, `t_ffn1adv`, `t_head2`, `t_h2adv`, `t_attn` and `t_gdp`, `t_gsamp` (it needs a dump
of the real model's logits that the repository does not ship), `t_attnb` without `--tiny` and with `--refhuge`,
`t_attn --lc huge`, the parts of `t_cxtier` other than `seq`, part B of `t_kvadv` (it needs the long dump of
`make_inputs.ps1 -Long`), and the benchmark modes of the tests. The large shapes of `t_attnb` passed on the ingestion
work just before it was merged.

## What has been verified, and what has not

Verified at the bit level on the real model, among other things: 12-bit packing (every weight compared after
upload), the canonical expert arithmetic (CPU fast path = scalar reference = GPU kernel), placement independence
(identical tokens and logits across memory configurations, thread counts and thread placements), sessions
(continued runs identical to uninterrupted ones), and the expert file (all 14,848 records against the checkpoint, by
two independent programs). The start-up processor check was exercised by simulated missing instruction sets only.

**Open points:**

- **No numerical comparison with the vendor's implementation was made.** The project's reference is its own.
- **The comparison with that reference covers a limited number of positions:** every intermediate array on short
  sequences (`nc check`), and the final logits at 85 positions with fp32 caches and 53 with FP8 caches.
- **The ingestion pass** is compared with token steps on development measurements only (fp32 caches); with the
  default FP8 caches its generated tokens can differ from the token path's (above). The fidelity benchmark does not
  cover it.
- **Generation right after a long prompt is slower for the first tokens** (the pass borrows the expert slab's
  VRAM): a speed matter, not a correctness one ([PERFORMANCE.md](PERFORMANCE.md#prompt-ingestion)).
- Contexts of 262,144 to 1,048,576 tokens were tried with one prompt and one question for each window (the largest one
  again on the final build)
  ([PERFORMANCE.md](PERFORMANCE.md#contexts-beyond-262144-tokens)); reproducibility at those lengths was checked on
  one case only.
- One machine: no other processor, GPU or driver was tested, and no processor without the required instruction sets.

## What 1.2.0 tested only lightly

Most of what 1.2.0 adds around the engine was checked once, on one PC, by the project's own programs. Expect rough
edges here:

- **The chat page**: each feature was checked once, most of them against a mock server that imitates the engine, the
  main ones also on the real model. Only Chromium-based browsers were used.
- **Tools** (file reading, a sandboxed script, a web page, the calculator) each ran once with the real model. How well
  the model uses tools was not measured.
- **MCP** was tested with the project's own test servers. **No published MCP server was tried**, and no other MCP
  client was tried with `nc mcp`. Some useful servers will not pass the first review
  ([why](SECURITY-MODEL.md#mcp-servers-approved-once-then-pinned)). Web search through SearXNG was never tried.
- **Images**: the encoder's results were not compared with the vendor's implementation, and the quality of answers
  about images was not scored.
- **The draft head**: about 11,000 drafted tokens over eight texts, plus forced faults. It was not compared on and off
  with a 256 MB VRAM reserve, nor on contexts of tens of thousands of tokens.
- **Game mode** by hand gave the reference tokens in one run and worked once in the server. The automatic switch was
  tried once with a simulated full-screen program (`NC_GAME_MODE_TEST=FILE`, for tests only: one "runs" while FILE
  exists), never with a real game.
- **Lookup drafts** (`--lookup`, off by default) gave the reference tokens with every proposal right, every one wrong
  and with real ones, on contexts up to about 3,200 tokens. There is no separate test program for the pass of several
  tokens.
- **Loss of the GPU, sleep and wake-up** were only simulated. No real driver reset was provoked.
- **Jobs**: waiting, permission, restart and interruption were tried once each on the real server. Work hours, the
  idle rule and the game rule were tested with a scripted model only. Batches and a page fetch inside a job were never
  run.
- **Retention rules** were applied for real in a unit test only; on the real server only their preview was run.
- **`update.ps1` and `uninstall.ps1`** were tried on a stand-in installation. `update.ps1 -Fetch` was never run.
- **The notification-area icon** was tested against a stand-in server; stopping the real engine from it was not tried.
- **The security** of the server, the tools and the sandbox was tested by the project itself. There was no outside
  review.

## The bound of the draft head's certified pass

The [draft head](HOW-IT-WORKS.md#the-draft-head) certifies four tokens at a time with a bound that needs one stored
number for each row. Let `w` be a row of the output matrix, `w^` its coarse copy (the first plane), `x` the hidden
state, `D` any positive diagonal matrix, and `u = 2^-24`. By the Cauchy-Schwarz inequality,

```text
|sum (w - w^) x| <= ||D (w - w^)|| ||x / D||
```

so a row needs one number and a state one number `h = ||x / D||`, both rounded up.

**Rounding.** A sum in which each term passes through at most `n` roundings differs from the exact sum by at most
`g(n) sum |w x|`, with `g(n) = n u / (1 - n u)`, and that is at most `g(n) ||D w|| ||x / D||`. For a row with `k`
exceptions, `n` is at most 39 + k for the coarse sum (one chain of 32, the tree over 32 threads, the sum of the three
thread groups, the exceptions) and at most 18 + k for the exact logit. Therefore

```text
e_r = up( ||D (w - w^)|| + g(39 + k) ||D w^|| + g(18 + k) ||D w|| )
U_r = fma_up(e_r, h, a_r) + kabs
```

is never below the computed exact logit, where `a_r` is the coarse logit and `kabs` covers underflow. The engine uses
the largest `k` of any row, and `||D w^|| <= ||D w|| + ||D (w - w^)||`. `h` is computed on the GPU with every
operation rounded up. `D` comes from the typical size of the hidden state in earlier texts; a bad `D` only makes the
bound looser and the pass slower.

On 4,678 hidden states of ten sampled conversations the pass gave the same candidates, bit for bit, as the one-state
pass, and on the 49 states where every row was compared no bound was violated.

## The bound of the ingestion's integer pre-filter

From 40,960 tokens of context on, the ingestion pass [discards most positions](HOW-IT-WORKS.md#very-long-prompts)
before it computes their exact indexer scores. A key `k = 4 (kI + e)` and a query `q = u (qI + f)` are split into an
8-bit integer part and a remainder. The product `k.q / 4` differs from the integer estimate `u (kI.qI)` by at most
`|e| |q| + |kI| |u f|` (Cauchy-Schwarz), and the integer sum itself is exact. A head with a positive weight can only
raise a score with its product and one with a negative weight can only lower it, so the sum of the bounds of the heads
bounds the score. The margin is widened by several times the largest rounding error of the fp32 score and of the bound
(the count is in `src/gpu/attnb.cpp`).

A dropped position therefore has a score below the threshold, and the list that the best 2,048 are taken from is the
same set as without the filter. A row whose list overflows, or whose query is infinite or NaN, is searched again the
plain way. `t_attnb` compares positions, outputs and caches with token steps.
