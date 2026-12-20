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

