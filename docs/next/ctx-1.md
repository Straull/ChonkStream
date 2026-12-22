# Context windows beyond 262,144 tokens (up to 1,048,576)

The model has no position encoding and its configuration allows 1,048,576 positions. The engine takes the window as
`--ctx N` (default 262,144, unchanged). This note says what was checked for larger windows and what to expect.

## What changed

* Layer-major ingestion (the prompt pass): the scratch that holds the indexer scores of one sparse pass is now sized
  from the window. `AttbOpts::score_bytes = 0` (the new default) means max(32 MB, 128 bytes x max_ctx): 32 MB for every
  window up to 262,144 tokens (exactly the old fixed value, so nothing changes there), 64 MB at 524,288, 128 MB at
  1,048,576. A pass then always holds 32 query rows. With the old fixed 32 MB the indexer search of the pass became
  3.4 times slower at 1,048,576 tokens (8 rows per pass). Pass sizes never change the results.
  `attnb_score_budget()` gives the value in effect.
* No other limit tied to 262,144 was found in the attention, the ingestion pass, the caches or the session files:
  positions are 32-bit (enough up to 2^31), every product of positions and widths is computed in 64 bits, and session
  files have 32-bit row counts and 64-bit offsets.

## Checked (once)

* `t_attnb --refhuge`: the batched path (`attn_prefill`) against the token path (`attn_step`, B = 1) and against the
  independent CPU reference, with Nano's attention shape. 1,048,576 tokens (FP8 caches + FP8 query), 524,288 tokens
  (fp32), and 300 rows at 524,288 (10 passes). The fp32 scores, the selected lists, the outputs and the cache bytes
  are identical between the two paths. Every score, list and output agrees with the CPU reference.
* `t_attn --lc huge`: token steps on caches of 1,048,576 (FP8) and 524,288 (fp32) positions. Every checked row is
  compared with the CPU reference over its whole context (contexts 1,048,576 / 524,288 / 262,144 / ... / 2,049), and
  a batch of 4 gives the same result as the same 4 tokens one by one. `t_attn --rev` already covered the selection
  over 1,048,576 positions with injected scores.
* Real model, default options: the code1 reference gives the same ids hash as 1.1.0. It also gives the same hash with
  `--ctx 1048576`.

## Measured: attention of one layer in the ingestion pass (FP8, RTX 5070 Ti)

`t_attnb --bench fp8` with `AB_LMAX=1048576`, microseconds per token per attention layer (Nano has 8 such layers):

| context   | indexer search | selection | attention | total | total, old 32 MB budget |
|-----------|---------------:|----------:|----------:|------:|------------------------:|
| 262,144   | 20.0           | 9.4       | 7.6       | 37.0  | 37.0                    |
| 524,288   | 40.0           | 18.8      | 7.6       | 66.4  | 97.8                    |
| 1,048,576 | 80.3           | 37.5      | 7.7       | 125.4 | 315.5                   |

The cost now grows in proportion to the context. Over the 8 layers that is about 1 ms per prompt token at a context
of 1,048,576. Reading a whole 1M prompt therefore costs about 0.5 ms per token on average for attention alone, i.e.
roughly 9 to 10 minutes, plus the rest of the pass.

## Memory

* Attention caches (FP8, the default): 648 bytes per token per attention layer, x 8 layers = 5,184 bytes per token.
  That is 1.27 GiB at 262,144, 2.53 GiB at 524,288, 3.80 GiB at 786,432 and 5.06 GiB at 1,048,576. The caches live in
  VRAM only and grow 2 MB at a time. They take their room from the expert slab: the slab had 2,564 slots of about
  3.35 MB, and 1,048,576 tokens take about 1,600 of them. With `--kv fp32` it is 20,480 bytes per token, so a 1M
  window does not fit on 16 GB.
* Scratch: token steps 16 bytes x window (16 MiB at 1M). The ingestion pass needs about 170 MB at 1M (73 MB at 262K),
  only while it runs.
* RAM: the window does not change the RAM needs.
* Session files: about 5,184 bytes per token for the attention caches (5.4 GB at 1M), plus the fixed state.
* What gives first: VRAM. The KV caches push experts out of the GPU, so generation slows down as the context fills.
  Next comes time: the indexer search of every token, in the pass and in generation, grows linearly with the context.
  RAM is not affected.

## Ingesting a long prompt

```
nc tokens --prompt-file long.txt --out long_ids.txt
nc run --ctx 1048576 --ids-file long_ids.txt --max-tokens 0 --json run.json [--save-session long.ncs]
nc run --ctx 1048576 --load-session long.ncs --prompt "question" --max-tokens 500
```

The ids file holds integers separated by commas or white space. A prompt of 150 tokens or more goes through the
layer-major pass by default (`--ingest auto`). It runs in segments of up to 65,536 tokens (`--ingest-segment`).
`--max-tokens 0` stops after the logits of the last prompt position. `--kv-reserve N` commits the caches for N tokens
up front.
