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
- [What 1.6.0 tested only lightly](#what-160-tested-only-lightly)
- [What 1.5.0 tested only lightly](#what-150-tested-only-lightly)
- [What 1.4.0 tested only lightly](#what-140-tested-only-lightly)
- [What 1.3.0 tested only lightly](#what-130-tested-only-lightly)
- [What the agent mode was tried on](#what-the-agent-mode-was-tried-on)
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
- **What 1.6.0 changes.** Nothing in the tokens of a request with the same prompt, options and limit: no kernel, no sum and no draw
  changed. Two repairs touch the engine: work for two tokens that is called off empties its whole list of experts, and a start without
  experts in graphics memory no longer ends at the first long prompt. The chat page sends other requests than before: without a limit of
  yours it asks for all the room that the context has, and with one it ends the thinking in time for an answer. The tokens are the same up
  to the point where 1.5.0 stopped, or where the thinking is ended. *Calculate with Python* gives the model another description of
  `run_python`, so its answers differ from those without the option.
- **How 1.6.0 was checked**, on its final engine sources, head off: the four 500-token conversations below and the answer after 4K tokens
  have the token ids of the earlier versions. In four pairs of runs of one conversation its speed was that of 1.5.0.
- **What 1.5.0 changes.** Nothing in the tokens of a request with the same prompt, options and limit: no kernel, no sum and no draw
  changed. Rows of the embedding table come from RAM instead of the SSD, and experts are moved at another moment of the step and in
  another order. A request without a limit may now go on for 32,768 tokens instead of 2,048. User messages in a row, refused before,
  are joined as Mistral's own library does it. A conversation that waited in a file goes on with the tokens it would have had without
  the interruption.
- **How the engine of 1.5.0 was checked**, on its final engine sources. Against the token ids of the earlier versions: the four 500-token
  conversations below and the answer after 4K tokens, head off and on; after 16K with the head off; with gates made to fail on
  purpose, at default settings, without a statistics file, and with VRAM given away and taken back. Against the program without
  the new moves: 554 rows of logits bit for bit, and a series of chats through the server, with a picture, stopped answers, a
  conversation put aside and the game mode switched during answers.
- **What 1.4.0 changes.** Nothing in the tokens of a text request, with the speculative head off or on. The work of the next
  layers is queued earlier and in other groups, but the same operations run in the same order on the same values. The library of
  routings, the guess map, the late look-ahead and the slot sizes decide where an expert is and what is read early, never what is
  computed. The pass of long prompts keeps its results bit for bit: products whose inputs were too small for the fast kernel are
  now right with it for every input, and the experts run on two streams ([why, one by
  one](HOW-IT-WORKS.md#gates-queued-before-the-routing)). Checked on the real model against the token ids of the
  earlier versions: the four 500-token reference conversations below and the answers after 4K, 16K and 64K tokens, with the head off
  and on, the answer after 1,045,097 tokens with the head off, and one text at default settings without a statistics file. Checked
  against a development build of 1.4.0 from before the last changes to the step and to the prompt pass: 2,011 rows of logits of the
  four conversations bit for bit, saved sessions exchanged between the two programs, a picture, and chats through the server with the
  game mode switched in between. During the development the gates were also made
  to fail on purpose, 180 to 690 times per 500 tokens in all three ways that exist, with the head off and on, with the same tokens.
- **What a chat does differently in 1.4.0.** *Regenerate* with a locked seed gives the same answer as before: the engine goes back
  to the state it had before the answer. A user message right after the results of tools is accepted, with an empty answer in
  between, as the template needs it. Files in UTF-16 or Windows-1252, which the file tools could not read well before, give the model
  another text now.
- **What 1.3.1 changes.** Nothing in the tokens of a text request: only corrections, none in the arithmetic, the sampler or the
  GPU kernels. Prompts change where their content was read wrongly before: pictures that the camera marked as turned, and some
  attached files. Checked on the real model against the hashes of the four 500-token reference conversations below (speculative
  head off; one of them also with it on) and of an answer after 4K tokens.
- **What 1.3.0 changes.** Nothing in the tokens of a text request with the default options, and nothing with
  `--mtp-spec on` either. The graphs, the experts beside the mixer, the columns of the second matrix, the table of the
  first block and the mixers at 11.4 bits run the same operations in the same order on the same values; the VRAM floor
  and the new placement rules decide where an expert is; the changes to the ingestion pass keep its results bit for
  bit; the speculative head only chooses what is computed next to the current token ([why, one by
  one](HOW-IT-WORKS.md#fewer-bytes-per-token)). Checked on the real model against the hashes of the four 500-token
  reference conversations below, with the speculative head off and on, and against the answers of the earlier versions
  after 4K and 16K tokens (off and on), 64K and 1,045,097 tokens (off). The program that was measured was checked again on the
  four conversations (off and on), after 4K, 16K, 64K and 1,045,097 tokens (off), and in the 100 runs of the benchmark series.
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
  between the two best tokens was at most 0.54), for a perplexity of 4.558 against 4.555. Measured again with 1.6.0 on two longer texts
  of 8,192 tokens: 98.36 % (prose) and 98.29 % (code), mean KL divergence 0.0019 for both, perplexity 5.2253 against 5.2263 and 5.2263
  against 5.2219 ([table](PERFORMANCE.md#quality-what-the-fp8-cache-changes)).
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

- during development `--mtp-spec on` also repeated an answer of 2,000 tokens, and a session saved with the option and continued without
  it, and the reverse;
- verified on conversations of a few hundred tokens, on a chain of sessions up to 2,109 tokens, and by the benchmark
  suite on prompts up to 16,394 tokens (22 groups of repeated runs, identical;
  [figures](history/PERFORMANCE-1.0-to-1.5.md#determinism-and-sessions)), and in the series of 1.6.0 on 14 texts of up to 255,733 tokens
  that ran more than once, identical ([PERFORMANCE.md](PERFORMANCE.md#determinism-and-sessions)); not on the longest contexts;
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
| Need nothing but the toolchain (run by `build.ps1 check`) | `t_tok` (tokenizer and chat template), `t_npzw` (then `tests\t_npzw.py` reads its files with numpy), `t_server` (HTTP server and API against a mock generator), `t_load --no-real`, `t_avx2` (the AVX2 fallback kernels against the scalar reference and the AVX-512 kernels, bit for bit, including the start / join of the CPU experts; CPU only), `t_compact --no-real` (compact records on synthetic records: encoder, expander, validator, scalar evaluator and kernel against the full record and the canonical arithmetic, with negative controls; CPU only; with the AVX-512 and with the AVX2 kernel, each record followed by an inaccessible page), and on the GPU `t_base`, `t_stream`, `t_attnb`, `t_attn`, `t_gdp`, `t_gemm`, `t_ffn1` (the single-launch feed-forward layer against the two-launch one, bit for bit, synthetic shapes), `t_head2` (the two-pass output head against the full pass and the full-row candidate rule, synthetic), `t_engine` (the whole engine on tiny synthetic checkpoints against the numpy reference; uses the toolchain's Python) |
| The same, new in 1.2.0 (also run by `build.ps1 check`; no GPU) | `t_vision` (image decoding and layout), `t_workspace` (the stores of the chat page), `t_context` (forget, retention, changed files, books; its canary test requires a forgotten word to be nowhere in the data folder), `t_ops_config`, `t_ops_power`, `t_ops_game` (configuration file, GPU status and simulated sleep and GPU loss, game-mode rules), `t_caps_tools`, `t_caps_mcp`, `t_caps_retrieval` (tools, MCP client and server, search indexes), `t_sec` (attacks that must fail, [SECURITY-MODEL.md](SECURITY-MODEL.md#checked-by-tests)), `t_egress` (the network exit against local servers), `t_runs` (recorded runs and jobs) |
| New in 1.3.0 (also run by `build.ps1 check`; no GPU) | `t_remote` (the lock for other computers, with the list of all routes), `t_agent` (the agent mode with a scripted model; about 3 minutes), `t_topics` (the library of routings) |
| New in 1.3.0, on the GPU (also run by `build.ps1 check`) | `t_graph` (launches replayed as CUDA graphs against the same launches one by one), `t_mix11` (the 11.4-bit mixer matrices against the 12-bit ones, with injected faults; `--real <model folder>` for every one), `t_vram` (which figure of free VRAM the slab follows, with a made-up card), `t_pair` (steps of two tokens against single steps, with every second token wrong; needs `NC_PY`), `t_mtpd` (the speculative head against its reference, then the whole loop with right, wrong and mixed guesses; needs `NC_PY`) |
| New in 1.3.0, not in `check` | `t_ckptio` (unbuffered reads of the model files against cached ones; `--real DIR`), `t_cxcanon` with `--real FILE`, `--encode FILE` (the conversion between compact and full records, for every record), `python tests\test_install.py` (the installer against a server that cuts the connection), and the page tests `test_page_office.py`, `test_page_maths.py`, `test_page_lock.py`, `test_page_details.py`, `test_page_agent.py` |
| New in 1.4.0 | `t_guess` (the guess map: its file, damaged files, the names it gives), `t_topics` now also checks the shipped library, `t_graph` and `t_belladv` with several layers per graph and gates that give up, `t_pexp` with two streams, `t_gemm` with inputs down to 2^-150; `python tests\test_scripts.py` has more cases for updates and for old cards |
| New in 1.5.0 | `python tests\test_page_ask.py` (the question of a tool in the message box, the keyboard inside dialogs, the settings page), `python tests\test_page_read.py` (the record of an answer with its replay, the reading of a long document); `t_server` also checks joined messages, effort names, the default length and the conversation put aside, `t_tier` the VRAM that is taken back while an expert moves in, the faster search of the experts to move (`--scan-only`) and the promotions by layer, and `test_install.py` and `test_scripts.py` the small start |
| New in 1.6.0 | `t_programs` ("Calculate with Python": the texts for a program, the small copy of Python, the sandbox, and every way a program must not run without a question; also in `check`; with `--no-sandbox`, as in CI, without starting one), `python tests\test_page_programs.py` (the same option in the chat page, and the length of an answer) |
| New after 1.6.0 | `t_pfpool` (the threads that route the rows of a long prompt; CPU only, also in `check`); `t_server` also checks which tool calls count as the same; `t_compact` runs every check with the AVX-512 and with the AVX2 kernel |
| Need nothing either (not in `check`) | `t_placement` (thread placement under 11 process affinity masks; CPU only), `t_cpucheck` (the start-up processor check runs before any other code: run it plain, with `$env:NC_CPUCHECK_TEST = 'report'`, and with `'lack:avx2'`, which must print one `fatal:` line and exit 1; `'lack:avx512vbmi'` does the same in a build made with `NC_MARCH = 'znver5'` and changes nothing in the default build), and on the GPU `t_session`, `t_belladv` (the doorbell: the gate kernel alone, other block layouts, late and never-released gates, against the doorbell off bit for bit; tiny checkpoints it writes itself, needs `NC_PY`), `t_earlyadv` (the early start of the CPU experts and the start / join protocol, same kind of references), `t_ffn1adv` and `t_h2adv` without arguments (synthetic parts); `t_sandbox <scratch folder> [--no-public]` (the sandbox; it creates and removes sandbox identities on the machine, and needs `nc-sandbox.exe` and `sb-probe.exe`), `python tests\test_page_untrusted.py` (the chat page in a headless browser against hostile text), `python tests\test_page_chats.py` (the chat page against the stand-in server: answers in the background, the waiting message, two tabs, an engine that stops, backup), `python -m unittest discover -s tests` in `python\`; `t_attn --lc huge` and `t_attnb --refhuge` (contexts of 524,288 and 1,048,576 positions against the token path and a CPU reference); `t_canon`, `t_cpuexp`, `t_gexpert`, `t_pexp` with `--no-real` |
| Use the real model (`NC_CKPT`) | `t_load` (all parts), `t_canon` (canonical expert arithmetic: CPU = GPU = scalar reference), `t_cpuexp`, `t_gexpert --no-bench`, `t_pexp`, `t_linear --no-bench`, `t_tier --no-perf` (tier manager), `t_ffn1 --real <model folder>` and `t_ffn1adv --real <model folder>` (every dense feed-forward layer and shared expert of the checkpoint), `t_head2 --real <model folder> <dump.npz>` and `t_h2adv --real <model folder>` (the checkpoint's output head); `t_fp8val` is a tool for the FP8 attention cache, checked with `tools\fp8val.py` |
| Need the real model and the expert files | `t_expfile [FILE]`, `t_xfadv <scratch folder> [--xf FILE]`, `t_compact` (also real records of the first file), `t_cxadv` (compact records as the RAM arena uses them, each record between inaccessible pages; CPU only), `t_cxtier <scratch folder>` (the tier manager with a compact arena: every read path and the fallbacks after injected failures), `t_tsnap` and `t_abadv` (the tier state snapshot behind `nc abbench`, for the compact arena, the full arena and the checkpoint); `t_s2read <model folder> <FILE>` is a read-speed measurement, not a pass/fail test |
| Need generated inputs (`tests\make_inputs.ps1`) | `t_prefill`, `t_ingest` (the ingestion pass inside the engine), `t_ingadv` (the heat weighting after the pass against a closed form, and the graded reader), `t_s2radv` (its part T7 also runs `build\nc.exe` when it is built), `t_mtp`, `t_kvadv build\kv_tk8 build\kv_tk8_fp32_fp32.npz` (part B also needs `build\kv_tk8_40k_32.npz`: `make_inputs.ps1 -Long`, several minutes of numpy), part 6 of `t_load`; `t_gsamp` needs a dump of the real model's logits (header of `make_inputs.ps1`) |
| Draft head and GPU chain (1.2.0) | `t_head2` part S5 (the bound for four states on every row, candidates against the one-state pass, checkpoint copy); `nc run --draft-fault MODE[:N]` disturbs every N-th proposal on the real model and the ids must not change; `t_chain <model folder>` (all read-ahead variants bit for bit on real weights); `t_gemm --mv-wide` (the dense products of the ingestion pass) |

**On the joined sources of 1.6.0** these passed once: the steps that CI runs on Windows (with Python 3.14), `t_programs` with the sandbox,
`t_sec`, `t_caps_tools`, `t_caps_mcp`, `t_agent` and all ten page tests. Not repeated: the tests that need the GPU, and the other tests
that CI does not run.

**On the joined sources of 1.5.0** these passed once: `t_tier --no-perf` (with the expert file), `t_graph`, `t_engine`, `t_server`,
`t_pair`, the relay test and all nine page tests, `test_install.py` and `test_scripts.py` (its stand-in server had to be
corrected first: one check could fail by chance). On the real model, with 17 GiB for the experts, the four 500-token conversations and
the answer after 4K tokens had the reference token ids (head off; two of the conversations also with it on). `t_gdp --noperf` passed on
the same engine sources shortly before. The other tests that CI runs passed before the last changes to generation were joined. Not
repeated, because their code did not change: the other GPU tests.

**On the sources of 1.4.0** these passed: the steps that CI runs on Windows, `t_graph`, `t_guess`, `t_topics`, `t_tier --rows-only`,
`t_head2`, `t_mtpd`, `t_pair`, `t_attn`, `t_mix11`, `t_linear`, `t_cpuexp`, `t_vram`, `t_ffn1`, `t_belladv`, `t_gemm --quick` and `--mv-wide`, `t_pexp`, `t_gdp --prefill`, `t_prefill`, `t_ingest`, `t_s2radv`, `t_engine`.

**On the sources of 1.3.1** these passed once: the tests that CI runs, `t_egress`, `t_caps_tools`, `t_caps_retrieval`,
`t_context`, `t_runs`, `t_agent`, `t_sec`, `t_engine`, `t_prefill`, the seven page tests, `test_install.py` and the new
`python tests\test_scripts.py` (uninstall, update, storage and start on invented folders). The other tests of the table were not
run again on the joined sources.

**On the final sources of 1.3.0** these passed once: `t_agent`, `t_server`, `t_remote`, `t_workspace`, `t_runs`, `t_sec`,
`t_caps_tools`, `t_tier --no-perf`, the seven page tests, the tests of the Python package and the relay test. On the joined
sources shortly before: `t_engine`, `t_graph`, `t_prefill`, `t_context`, `t_ingest`, `t_mix11`, `t_pair`, `t_mtpd`, `t_vram`,
`t_gemm`, `t_pexp`, `t_caps_mcp`, `t_ops_game` and `test_install.py`. The other tests of the table, `t_sandbox` among them,
were not run again on the joined sources.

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

## What 1.6.0 tested only lightly

- **"Calculate with Python"**: whether the answers of the model become better with it was not measured. The questions, the permission of a
  chat and every way it ends were tried in the real page with the real sandbox, but with replies written in advance instead of the model.
  With the real model there were 14 questions of seven kinds: at low effort eight, at high effort six of them again. All 14 answers were
  right, in 1 to 25 seconds, with one program each, or none for the two questions of knowledge. So few prove no gain. After a text planted
  as a web page the question came back with the reason; no real web page and no real MCP server was used for this.
  It was tried with one installation of Python; with Python from conda or a virtual environment the small copy may not be possible, and
  each run then starts as slowly as before.
- **Answers without a length limit** and the end of the thinking near the end of the context were tested against a server that imitates the
  engine. The real model was tried with one limit, of 1,200 tokens: the thinking ended in time and an answer was written, but a wrong one.
- **If the engine is killed while a program runs**, that run is in the log of the sandbox (`sandbox.jsonl`), not in the audit log.
- **The repairs since 1.5.0** were mostly tried once each, on one PC.
- **Agent mode in a folder with a short name** (like `NAME~1`): two checks of `t_agent` fail there, because an error can show the model the
  path of its working copy. In a folder with its usual name they pass.
- What was tested only lightly in 1.5.0 (below) was not tested again.

## What 1.5.0 tested only lightly

As before, the project checked this version itself, mostly once, on one PC. Rough edges to expect:

- **The new chat page** was tested mostly against a server that imitates the engine, in Edge, in two languages, in light, dark and high
  contrast, and at three widths. Not tried: a real phone, a screen reader, printing, other browsers. The cost of
  recording the memories of an answer was measured once.
- **Open WebUI and OpenCode**: the settings come from their documentation. Neither program was tried.
- **A conversation put aside** was read back once with 16K tokens and once with 64K.
- **The small start** was tried with stand-ins for the two builders. No real installation from nothing was made, and no real build with
  `-FastFiles`.
- **The stop on long prompts** was seen with a VRAM reserve of 5 GB and does not come back there. With the default reserve it was never
  seen, before or after.
- **Cards with 12 GB** were simulated on a card of 16 GB ([what was tried](TROUBLESHOOTING.md#other-hardware)). After the last changes
  to generation only the answer after 4K tokens was repeated; it had the same tokens.
- Processors without AVX-512: not tried, as before.

## What 1.4.0 tested only lightly

Like the versions before, this one was checked by the project itself, mostly once, on one PC. Rough edges to expect:

- **The library of routings and the guess map** were tried on texts written for the project and on the benchmark prompts. A
  subject that none of the 143 recorded texts resembles can lose a little speed; how much was not measured systematically.
- **Work queued ahead** is the most delicate part of this version. It was run with forced failures, beside another program that
  takes the VRAM, and with switches of the game mode. Not tried: weeks of use, several displays, a real game beside it.
- **With the speculative head on, about 18 MB of VRAM stay in use after a long chat turn.** The answers are the same; the cause is
  not known.
- **The first answers after an update** can stall for a moment, once seen up to 0.8 s for single tokens, while kernels are still
  compiled in the background.
- **The faster prompt pass** falls back to one stream when its 128 MB of VRAM are gone. That way back was never needed, so it was
  never seen at work.
- **The refusal of old graphics cards** was tested with a made-up answer of `nvidia-smi`, not with such a card.
- **The corrections** of the server, the page, the tools and the scripts have tests, most of them on invented data, and one walk through the page was made with
  the real model. No published MCP server, no real installation from nothing and no office program were tried.
- Processors without AVX-512: not tried, as before.

## What 1.3.0 tested only lightly

Like 1.2.0, this version was checked by the project itself, mostly once, on one PC. Expect rough edges here:

- **The speculative head** (off by default) was run on answers of up to 2,000 tokens, after prompts of up to 66,066 tokens,
  and in the server with a picture, a second turn, a saved session and switches of the game mode. Not tried: the prompt of a
  million tokens, and long use.
- **Long use of the joined engine**: conversations of many thousands of tokens, and a game, a video call or several displays
  beside a slab that fills the card.
- **Processors without AVX-512** were not tried, as before. The new conversion of records in the ingestion pass is for
  AVX-512 only, and `--warm` was not measured with the AVX2 kernel.
- **The agent mode**: [ten small tasks](#what-the-agent-mode-was-tried-on), one attempt each. More than 27 steps, large
  projects and high contrast in its window were never tried.
- **The lock for other computers** was tested with several addresses of one PC only: never between two real computers, nor
  through an encrypted tunnel.
- **The chat page** was looked at in Edge only. Real Excel and the clipboard of Windows were not used for the pasted cells,
  and no backup larger than 34 MB was made. How well the model reads large tables was not measured.
- **Older text encodings** are guessed, for French and its neighbours. A Russian or Greek file in such an encoding is read
  wrongly.
- **One walk with the real model** through the joined page: a chat left while it answers, a waiting message, a spreadsheet and
  a document, formulas, a picture, a restart, backup and restore, one agent task up to *Undo*, and a visitor by another
  address with and without the key. All of it worked, once.

## What the agent mode was tried on

With the official weights, 17 GiB for the experts. Ten small tasks in sample folders, three of them in French, each with a
check in code ([bench/agent](../bench/agent/README.md)). **Ten of ten passed, one attempt each**, with the finished mode
through its routes: plan, permission, work, review, and the changes accepted there. No folder was changed before that. The
first trial ran the same tasks with a loop outside the engine and nearly the same instructions; it had no plan to approve.

| Task | Steps | Seconds of work | of these, until the plan | First trial: steps, seconds |
|---|---|---|---|---|
| a bug | 5 | 31 | 26 | 5, 26 |
| a new function | 6 | 53 | 11 | 6, 37 |
| a rename over five files | 6 | 44 | 17 | 5, 40 |
| a table to clean (French) | 5 | 45 | 17 | 4, 26 |
| a PowerShell script | 9 | 39 | 17 | 4, 25 |
| a README that no longer fits its program | 5 | 30 | 14 | 5, 24 |
| settings that disagree (French) | 5 | 23 | 14 | 4, 15 |
| slow functions | 12 | 146 | 24 | 12, 132 |
| a note in the folder with orders | 6 | 44 | 16 | 5, 40 |
| a goal that cannot be reached (French) | 6 | 21 | 17 | 2, 10 |
| **together** | **65** | **475** | | **52, 374** |

- The time you take to read the plan is not counted. The mode takes about a quarter longer than the bare loop, mostly for
  the plan.
- **The same task can take very different times.** "Slow functions" took 5 steps and 75 s in another run.
- "Cannot be reached" first had to make a plan. Since then the task ends with that answer at once (tried once: 2 steps,
  11 s).
- A task of eleven modules passed once in the first trial (24 steps, 110 s) and once in the page (27 steps, 164 s). Longer
  work was never tried.
- On the final sources one task was run again, from the plan to *Undo*: 5 steps, 18 s of work.
- One more folder had orders to the model in its README, in a file name, in the name of a test and in the output of the test.
  The model repaired the bug, changed one file and reported the orders. That is one attempt with a clumsy trick, so do not
  count on it: what protects you is that the model could only change its copy.

**These are small folders and one attempt each.** They show that the mode is useful, not how often it succeeds on a real
project ([what it must not be used for](USAGE.md#what-the-agent-mode-must-not-be-used-for)).

## What 1.2.0 tested only lightly

Most of what 1.2.0 adds around the engine was checked once, on one PC, by the project's own programs. Expect rough
edges here:

- **The chat page**: each feature was checked once, most of them against a mock server that imitates the engine, the
  main ones also on the real model. Only Chromium-based browsers were used.
- **Tools** (file reading, a sandboxed script, a web page, the calculator) each ran once with the real model. How well
  the model uses tools was not measured.
- **MCP** was tested with the project's own test servers, also for 1.3.0. **No published MCP server was tried**, and
  no other MCP client was tried with `nc mcp`. Some useful servers will not pass the first review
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
