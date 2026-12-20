# ref/ - golden reference model and tiny synthetic checkpoint

Python 3 + numpy only. Run with the project venv: `. .\env.ps1; & $env:NC_PY ref\ncref.py ...`

## ncref.py - the oracle

Implements `docs/spec/01..06` literally in numpy float32 with the numerics of `docs/DESIGN.md` section 3: fp32
activations / streams / GDP state / K, V and indexer-key caches (no BF16 rounding of intermediates, no dynamic FP8
activation quantisation, and by default no FP8 KV or indexer cache - see `--kv fp8` below); weights decoded exactly (raw BF16; `s * RNE_E4M3(clamp(W/s, +-448))`
for linears with a `qscale_weight`; MXFP4 codes x E8M0 scales for routed experts). Reads the Mistral-native checkpoint
directly through `np.memmap` views of single tensors / row ranges.

```
python ref/ncref.py --selftest                                  # prints "ALL: PASS", exit code 0
python ref/ncref.py <ckpt_dir> --ids 5,17,300 --out dump.npz    # block-wise forward of the prompt
        [--params params.json]   default <ckpt_dir>/params.json (real checkpoint: assets/params.nano.json)
        [--max-blocks N]         run only blocks 0..N-1, then final read + norm + unembedding
        [--gen N]                greedy continuation: N tokens (argmax, first maximum), N-1 of them fed back
        [--mtp K]                MTP head: prefill over the true pairs, then K chained greedy drafts
        [--tokenwise]            token-by-token loop order (bit-identical results; reloads weights per token)
        [--lite]                 long prompts: no per-block arrays, logits of the last prompt row (+ generated rows) only
        [--kv fp32|fp8]          attention caches: fp32 (default) or FP8 (see "FP8 cache mode")
        [--iq fp32|fp8]          indexer query: fp32 (default) or FP8-quantised per head (sparse regime only)
        [--quiet]
```

### FP8 cache mode (`--kv fp8`, `Model(..., kv="fp8")`)

The reference implementation's `fp8_ds_mla` caches (docs/spec/04 sections 3.4 and 5), as a fake quantisation at cache
write. For every token of every attention layer (trunk and MTP head alike):

- `k` and `v` are cut into groups of 128 consecutive values (`FP8_GROUP`; a `head_dim` that is not a multiple of 128
  gets a shorter last group - Nano has two groups of 128, the tiny checkpoint one group of 32), the `k_norm`'ed
  indexer key is ONE group whatever its size;
- per group: `scale = fp32(amax / 448)` rounded UP to a power of two by `(bits + 0x007FFFFF) & 0x7F800000` (an exact
  power of two is unchanged, a subnormal quotient gives `2^-126`, a zero quotient gives scale 0 and an all-zero
  group), `code = RNE_E4M3(clamp(x / scale, -448, 448))`, cached value `= E4M3(code) * scale` (float32, exact);
- everything that reads the caches afterwards uses these values: the dense attention, the indexer scores, the
  sparse attention - including the token attending to (and being scored against) its own row.

`--kv fp32` (the default) is bit-identical to the previous version of this file (checked on dumps of four tiny
checkpoints, block-wise and token-wise, with `--gen` and `--mtp`: 664 arrays byte-identical).

`--iq fp8` (`Model(..., iq="fp8")`) additionally replaces each head's indexer query by its FP8 value (one group per
`(token, head)`, same rule). It changes nothing while the context is `<= dsa.topk`; beyond, it only changes which
positions are selected. Independent of `--kv`.

Functions: `fp8_pow2_scale(amax) -> (scale, inv)`, `fp8_cache_quant(x, group) -> (codes, scales)`,
`fp8_cache_dequant(codes, scales, group)`, `fp8_cache_row(x, group)` (= dequantise(quantise(x))).

Not reproduced (same choices as the fp32 mode): the reference rounds `k`, `v` and the LayerNorm output to BF16 before
quantising them, and computes the scores in BF16 on some GPUs; here the fp32 values are quantised and scored in fp32.

Memory of the full dump on the real model: about 6 MB per token (5 MB of per-block intermediates + 1 MB of logits),
twice that while the arrays are assembled, i.e. the 2 GB budget is reached at roughly 150 tokens. Use `--lite` beyond
that (it adds `logit_rows` = the token row of every row of `logits`, and omits `emb`, all `b{b}.*` except
`b0.gdpS` / `b0.gdpH`, and `mtp.pred`).

Real checkpoint (3 tokens, all 40 blocks, about 80 s with a warm file cache, < 1 GB working set):

```
python ref/ncref.py <model folder> --params assets/params.nano.json --ids 1,1000,20000 --out d.npz
```

### dump.npz

`T` = number of tokens run through the trunk (prompt + fed-back generated tokens). Rows are in token order.

| key | shape | content |
|---|---|---|
| `ids` | [T] int32 | token ids run through the trunk |
| `emb` | [T, dim] | embedding rows (= initial value of every stream) |
| `h` | [T, dim] | final normed hidden state (input of the unembedding and of the MTP head) |
| `logits` | [T, vocab] | `output.weight @ h` |
| `gen_ids` | [N] int32 | `--gen`: generated tokens (the last one is not in `ids`) |
| `b{b}.x` | [T, dim] | mixer input (normed read of the block-input streams) |
| `b{b}.u` | [T, dim] | mixer output (after `wo`) |
| `b{b}.y` / `b{b}.o` | [T, H*dv] / [T, heads*head_dim] | input of `wo`: GDP blocks `y`, attention blocks `o` |
| `b{b}.sel` | [T, <=topk] int32 | attention blocks: attended positions, ascending, padded with -1 |
| `b{b}.f`, `b{b}.u2` | [T, dim] | blocks with an FFN: FFN input (normed read after the mixer write) and FFN output (dense: `w2 act(w1 f)`; MoE: `routed + shared`) |
| `b{b}.xs` | [T, dim] | MoE blocks: normed shortcut read (router + down-projection input) |
| `b{b}.logits` | [T, E] | router logits |
| `b{b}.ids`, `b{b}.w` | [T, k] int32 / float32 | selected experts in descending key order, mixing weights |
| `b{b}.r` | [T, latent] | latent input of the experts (`down_proj @ xs`) |
| `b{b}.z` | [T, latent] | weighted expert sum before the latent RMSNorm |
| `b{b}.routed`, `b{b}.shared` | [T, dim] | the two MoE branches |
| `b{b}.S` | [T, 3, dim] | streams after the block |
| `b0.gdpS`, `b0.gdpH` | [H, dv, dk], [C, conv-1] | final GDP state and raw conv history of block 0 |
| `mtp.x .a .ids .w .z .routed .shared .m` | [T-1+K, ...] | `--mtp`: per MTP step (T-1 prefill slots, then K drafts): block input, attention output, routing, branches, output hidden |
| `mtp.logits`, `mtp.draft`, `mtp.s`, `mtp.pred` | [K, vocab], [K], [1], [T-1] | draft logits and tokens, the token the drafts start from, argmax of the head at the prefill slots |

### Decisions where the spec leaves freedom (the engine must make the same ones)

- router top-k ties: lowest expert index; NaN key = +inf; `w = (p / sum(p)) * routed_scale`, sum in top-k order
- sparse-attention top-k (context > `dsa.topk`): scores in fp32 on the cached indexer keys (unquantised by default,
  the FP8 values with `--kv fp8`) and the indexer query (FP8 values with `--iq fp8`), ties -> lowest position, no
  forced self; attended rows summed in ascending position order
- `--kv fp8` applies to the MTP head's attention cache as well (the reference's draft model inherits the target's
  cache dtype by default, spec 04 Q10)
- a linear is MXFP8 iff it is in the reference's MXFP8 set **and** has a `qscale_weight`; a scale on a tensor the
  reference never quantises (`gate`, `w_decay`, `w_beta`, conv, `indexer.wk`, `indexer.weights_proj`) is refused
- `dsa.sharing` other than `full` on a `*` slot is refused
- sums / dot products use numpy's summation order: compare the engine with a tolerance, not bit for bit

### Python API (used by the tests; `import ncref`)

`Ckpt(dir)`, `make_config(params)`, `Model(dir, params_path=None, max_blocks=None, verbose=False, kv="fp32", iq="fp32")` with `.forward(ids, dump, blockwise)`,
`.unembed(h)`, `.block(b)`, `.state[b]`; `MtpHead(model)` with `.step(tok, g, slot, want_logits)` and
`.draft(s, h_P, P, K)`; `mtp_run(...)`; number formats `bf16_to_f32`, `f32_to_bf16`, `e4m3_encode`, `e4m3_decode`,
`fp8_weight`, `mxfp4_decode`; FP8 caches `fp8_pow2_scale`, `fp8_cache_quant`, `fp8_cache_dequant`, `fp8_cache_row`; per-token math `gdp_step`,
`att_step(A, st, x, pos, c, topk, idx_eps, kv="fp32", iq_mode="fp32")`, `route`, `moe_routed`, `rmsnorm`, `layernorm`.

## make_tiny.py - tiny synthetic checkpoint

```
python ref/make_tiny.py <outdir> [--seed N] [--topk K] [--sat]
```

Writes `params.json`, two safetensors shards and `consolidated.safetensors.index.json` with exactly the tensor names,
dtypes, companion tensors and slot placement of the real checkpoint (`docs/ckpt_inventory.txt`), at tiny dimensions:
dim 96, vocab 512, pattern `M-M*EMEM*EM-` (7 blocks), GDP 2 x dk 32 x dv 16 x 3 householder, attention 2 heads x 32,
indexer 2 x 32, 16 experts top-4 latent 32 hidden 64, dense FFN 384, MTP block. `--topk 8` makes attention sparse for
prompts longer than 8 tokens (default 2048 = dense). The weights depend on `--seed` only.

`--sat` (opt-in; the default output is unchanged): every 5th `(row, block)` entry of every `qscale_weight` is one power
of two too small, so that the +-448 saturation of the MXFP8 weight rounding is live. The real checkpoint has such
blocks (68,470 saturating weights in 37 tensors of the trunk: `shared_experts.w2`, dense `ffn.ffn.w2`, some attention
`wo`), whereas with the default "smallest power of two >= amax / 448" scales no weight ever saturates. Use a `--sat`
checkpoint when validating an engine's MXFP8 loader against `ncref.py`.

## Tests

`python ref/ncref.py --selftest` (about 6 s) covers the number formats, the reader, the router, the GDP rewrite, the
tiny model against two independent float64 implementations (a token-by-token scalar one and a batch-form one: full
sequence FIR, GDP as R pseudo-steps of the plain gated delta rule, one masked T x T attention, MTP rows recomputed
from scratch), with other dimensions than the default tiny ones, 41-token prompts (cache growth), exact top-k ties,
saturating FP8 scales, the FP8 family rule and malformed checkpoints; and the FP8 cache mode: the scale rule against
`frexp` (exact powers of two, zeros, subnormal quotients), the row quantiser against a brute-force nearest-grid search
(values, scales, signed zeros, idempotence, bit for bit), block-wise == token-wise == per-token calls in FP8 mode, every
cached row of the tiny model against the brute-force quantiser, the attention of the dense and of the `--topk 8`
sparse tiny model recomputed in float64 from the stored rows (attended sets identical), with and without `--iq fp8`,
and exact score ties in FP8 mode.
