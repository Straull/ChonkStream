# 01 - Checkpoint layout, tensor inventory, MXFP4 / FP8 weight formats, activation quantization

Model: Mistral 5 Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview`), text-only inference.

Sources (read-only, never executed):

- (A) Mistral's vLLM fork, paths relative to the fork root (`vllm/...`, `csrc/...`, `tests/...`). Authoritative.
- (B) llama.cpp branch `pr35025`, paths relative to the llama.cpp root (`conversion/...`, `src/...`, `gguf-py/...`, `ggml/...`). Cross-check.

Tags: **[A]** read in the fork, **[B]** read in llama.cpp, **[A+B]** both agree, **[GUESS]** my inference (reason given).

IMPORTANT LIMITATION: the checkpoint itself (params.json, safetensors headers) is NOT available locally. Everything about
on-disk dtypes and about which optional companion tensors actually exist is inferred from loader code, loader comments and
test fixtures. Those points are marked and repeated under OPEN QUESTIONS. The reader MUST take dtype/shape from the
safetensors header and must detect companions per tensor, never assume.

---------------------------------------------------------------------------------------------------------------------

## 0. Safetensors reader notes

File set: `params.json`, `tekken.json`, `consolidated*.safetensors` (4 shards), `consolidated.safetensors.index.json`.

One safetensors file [B] `gguf-py/gguf/utility.py:301-334`:

```
bytes 0..7      : N  = u64 little-endian, length of the JSON header
bytes 8..8+N-1  : UTF-8 JSON object  { "<tensor name>": {"dtype": "<str>", "shape": [d0, d1, ...],
                                                         "data_offsets": [begin, end]}, ...,
                                       "__metadata__": {...}   // optional, not a tensor, skip it }
bytes 8+N ..    : raw tensor data; tensor bytes = file[8+N+begin : 8+N+end], little-endian, row-major (C order)
```

- dtype strings used by this checkpoint family: `"BF16"`, `"F32"`, `"U8"`, possibly `"F8_E4M3"`
  ([B] `conversion/base.py:3498-3509` maps them; [A] `model.py:961-966` accepts weights that are already
  `float8_e4m3fn`). Size check: `end - begin == prod(shape) * sizeof(dtype)`.
- [GUESS: safetensors format spec, not in the repos] the JSON may be right-padded with spaces; a 0-d tensor has `shape: []`.

Shard index [A] `vllm/model_executor/model_loader/default_loader.py:201-204`,
`vllm/model_executor/model_loader/weight_utils.py:554-578`: `consolidated.safetensors.index.json` is a JSON object whose
`"weight_map"` member maps every tensor name to the shard file (path relative to the model dir, may be in a
sub-directory) that contains it. (A) uses only the SET of shard files named there (and rejects paths outside the model
dir); tensor names/offsets are then taken from each shard's own header.
(B) ignores the index for Mistral-format checkpoints and simply opens every `consolidated*.safetensors` part
([B] `conversion/base.py:250-283`, the `weight_map` branch is skipped when `is_mistral_format`).
=> Engine: read `weight_map` if present (set of shards + completeness check), else glob `consolidated*.safetensors`;
build `name -> (file, offset, size, dtype, shape)` from the shard headers. Names are unique across shards
(B raises on duplicates after renaming, [B] `conversion/nemochonk.py:128-129`).

Scale of the job: 28 MoE blocks x 512 experts x 4 tensors = 57,344 expert tensors in the trunk (+2,048 for the MTP head);
use mmap and do not materialise per-tensor objects eagerly.

---------------------------------------------------------------------------------------------------------------------

## 1. params.json -> internal config (Nano values)

Remap chain in (A): `_remap_general_mistral_args` (`vllm/transformers_utils/configs/mistral.py:224-251`) ->
`_remap_mistral_quantization_args` (`:319-384`) -> `_remap_mistral_large5_args` (`:500-647`);
MTP draft config: `get_mistral_large_5_mtp_config` (`:850-939`).

### 1.1 Generic fields [A] `mistral.py:224-251`

| params.json | internal | Nano |
|---|---|---|
| dim | hidden_size | 3072 |
| n_layers | num_hidden_layers (before pattern parse) | 72 (= number of pattern symbols, see 2) |
| n_heads | num_attention_heads | 16 |
| n_kv_heads | num_key_value_heads | 1 |
| head_dim | head_dim | 256 |
| hidden_dim | intermediate_size (dense FFN) | 12288 |
| norm_eps | rms_norm_eps | 1e-5 |
| vocab_size | vocab_size | 262144 |
| tied_embeddings | tie_word_embeddings | false (separate `output.weight`) |
| max_position_embeddings | max(mpe or 0, max_seq_len or 128000) [A] `:510-513` | 1048576 |

Note on the last row: the fork states that the REAL ML5 params.json carries the context length as `max_seq_len` and has no
`max_position_embeddings` key ([A] comment `mistral.py:507-509`, test `tests/models/mistral/test_mistral_large5.py:911-919`).
Read both keys and take the max as above; do not fail when `max_position_embeddings` is absent.

### 1.2 Hard requirements checked by the remap [A] `mistral.py:519-529, 556-564`

`layer_naming_convention == "megatron"`, `ffn_type == "squared_relu"`, `nope == "nope"`, `moe.shortcut_moe_pos1 == true`,
`moe.expert_latent_rms_norm == true`, `gdp.n_v_heads == gdp.n_qk_heads`, `gdp.output_gate == "mamba2"`,
`gdp.decay.activation == "softplus"`. Anything else raises. Nano satisfies all.

### 1.3 Derived values Nano ends up with

Layer structure [A] `mistral.py:536-549`, `vllm/models/mistral/common/layer_pattern.py:19-52`:

- `len(hybrid_layer_pattern) == n_layers == 72` is asserted, then `num_hidden_layers := number of blocks = 40`.
- `layer_types[40]`: `M -> "linear_attention"` (GDP, 32 blocks), `* -> "full_attention"` (DSA sparse MQA, 8 blocks).
- `ffn_layer_types[40]`: `- -> "dense"` (4), `E -> "moe"` (28), mixer followed directly by another mixer -> `"none"` (8).
- `first_k_dense_replace = 3` (index of the first MoE block).

Activation [A] `mistral.py:531-534`: `hidden_act = "clamped_relu2"`, `activation_tanh_clamp_scale = 16.0`.

Full (DSA) attention sizes [A] `vllm/models/mistral/mistral_large5/nvidia/sparse_mqa.py:715-813`,
[B] `src/models/nemochonk.cpp:131-134`:

- q projection out = n_heads * head_dim = 16 * 256 = **4096**; k and v projection out = n_kv_heads * head_dim = **256** each (MQA, 1 KV head).
- output projection: 4096 -> 3072. Attention scale = head_dim^-0.5 = 1/16.

GDP sizes [A] `mistral.py:565-572`, `vllm/models/mistral/mistral_large5/nvidia/gdp.py:693-726`:

| name | formula | Nano |
|---|---|---|
| linear_num_key_heads / value_heads | n_qk_heads / n_v_heads | 24 / 24 |
| linear_key_head_dim / value_head_dim | qk_head_dim / v_head_dim | 128 / 64 |
| linear_num_householder | num_householder | 3 |
| linear_conv_kernel_dim | conv_kernel_size | 4 |
| linear_decay_lower_bound | decay.lower_bound | None |
| q_dim | heads * qk_dim | 3072 |
| k_dim | heads * householder * qk_dim | 9216 |
| v_dim | heads * householder * v_dim | 4608 |
| output_dim | heads * v_dim | 1536 |
| conv channels | q_dim + k_dim + v_dim | 16896 |

Wide residual [A] `mistral.py:575-576`: `num_residual_streams = 3`, `wide_residual_max_forget = 0.1`.
Stream tensor = `[T, 3*3072]` (embedding repeated 3x, [A] `model.py:688-831`, `MistralLarge5Model`).
`residual_in_fp32` is not set by Nano's params -> streams are stored in the model dtype (BF16) in (A).

Latent shortcut MoE [A] `mistral.py:579-596`:

| internal | Nano |
|---|---|
| n_routed_experts | 512 |
| num_experts_per_tok | 10 |
| moe_intermediate_size (expert hidden) | 4096 |
| moe_latent_size | 768 |
| n_shared_experts | 1 (shared expert hidden = 4096 * 1) |
| routed_scaling_factor | 3.16 |
| n_group / topk_group | 1 / 1 |
| use_load_balancing_bias | true |
| router_bias_space | "score" |
| scoring_func | "sigmoid" (because renorm_strategy == NORMALIZED_SIGMOID) |
| norm_topk_prob | true |

DSA / indexer [A] `mistral.py:599-634`:

| internal | Nano |
|---|---|
| index_topk | 2048 |
| index_n_heads / index_head_dim | 4 / 128 (indexer q projection out = 512) |
| indexer_norm_eps | 1e-6 |
| dsa_fp8_indexer | true -> index_kv_dtype = "fp8" |
| dsa_fp8_kv_cache | true (trunk) |
| dsa_fp8_kv_cache_scale_floor, dsa_fp8_indexer_k_amax_floor, dsa_fp8_indexer_q_amax_floor | 0.0 each (absent/None -> `or 0.0`) |
| indexer_ssmax_scaling | false |
| index_topk_pattern | one letter per BLOCK, see below |

`dsa.sharing` semantics [A] `mistral.py:618-634`, `layer_pattern.py:78-125`, test `tests/models/mistral/test_mistral_large5.py:359-378`:

```
sharing_str = dsa["sharing"]                       # (A) treats it as ONE comma-separated string and calls .split(",")
per_sublayer = expand(sharing_str.split(","), 72)  # len 72 as is; len 1 -> repeat; len dividing 72 -> tile; else error
per_block    = [mode for mode, ch in zip(per_sublayer, pattern) if ch in "M*"]     # 40 entries
index_topk_pattern = [{"full":"F", "shared":"S", "off":"D"}[m] for m in per_block]
if sharing is null: "F" for every '*' block, "D" for every 'M' block
```

- One entry per pattern SYMBOL (sublayer slot), not per block; entries at FFN positions ('-', 'E') are discarded.
- `F` ("full"): block runs sparse top-k attention AND owns an indexer (indexer tensors present in the checkpoint).
- `S` ("shared"): sparse attention re-using the top-k indices of the most recent `F` block; no indexer tensors.
- `D` ("off"): dense attention, no indexer. For GDP ('M') blocks the entry is always "off" and has no effect.
- Nano (per the fork's own Nano fixture, `test_mistral_large5.py` Nano config, `index_topk_pattern.count("F") == 8`):
  "full" at every '*' position, "off" elsewhere => all 8 DSA blocks are `F` and each has its own indexer.
  (B) hard-requires indexer tensors for every non-GDP block ([B] `src/models/nemochonk.cpp:136-142`), consistent with this.
- The task statement describes `sharing` as a JSON list; (A)'s code would call `.split` on it. Accept both a JSON array
  of 72 strings and a comma-joined string (see OPEN QUESTIONS #4).

Head [A] `mistral.py:636-637`: `unemb_logits_in_fp32 = true -> head_dtype = "float32"` (see 7.3).

Model dtype [A] `mistral.py:502-505`: dtype inferred as float32 from the safetensors is forced to `"bfloat16"`
(comment: consolidated ML5 checkpoints store BF16 weights alongside FP32 scales and router biases).

Quantization [A] `mistral.py:277-384`:

- `_is_ocp_mxfp8`: `qformat_weight == "fp8_e4m3"` and `qscheme_weight == "BLOCK"` and `(block_size_out, block_size_in) == (1, 32)`
  and `use_ue8m0_for_qscales` -> true for Nano -> trunk linears are "MXFP8" (OCP Microscaling FP8).
- Resulting quant config: `quant_method = "modelopt"`, `quant_algo = "MXFP8"`, `kv_cache_quant_algo = None`,
  `exclude_modules = ["*lm_head", "*output"]` (plus `"*self_attn.indexer.wq_b"` only if
  `quantize_indexer_q_projection` were false; Nano: true, so `indexer.wq_b` IS an MXFP8 linear),
  `packed_mxfp4_routed_experts = true` (from `converted.PackMxfp4RoutedExperts`).
- Selected method name: "mistral_modelopt_mxfp8_mxfp4_mxfp8_routed_experts"
  ([A] `mistral_large5/nvidia/mxfp4_routed_experts.py:449-509`): routed experts = packed MXFP4 weights with MXFP8 dynamic
  activations; every other quantizable linear = MXFP8 weight + MXFP8 dynamic activation.
- `drop_trunk_quantization_without_scales` ([A] `mistral.py:287-316`): if the checkpoint contained NO tensor ending in
  `qscale_weight`, trunk quantization would be dropped entirely (all linears BF16). The fork's test comment states
  Nano-style checkpoints ship `qscale_weight`, and the sample names given for the released checkpoint contain
  `...qscale_weight`, so MXFP8 stays.
- Header-driven exclusions ([A] `mistral_large5/nvidia/fp8_scales.py:26-27, 159-198`), evaluated from tensor NAMES:
  - if `attention.wo_gate.weight`, `attention.w_beta.weight`, `attention.w_decay.weight` have no `qscale_weight`/`weight_scale`
    companion -> ALL linears of every GDP block (`wq, wk, wv, wo_gate, wo`) are served in plain BF16 (raw weights, no FP8
    rounding, no activation quantization);
  - if `routed_expert_down_proj.weight` / `routed_expert_up_proj.weight` have no companion -> those two are served BF16;
  - "all or none" per family, otherwise the loader raises. Same test for the MTP head's latent projections (`mtp_` names).
  - Exact decision rule ([A] `fp8_scales.py:175-198`), because it is easy to get wrong:
    ```
    has_scales(family) :
        weights = { n in trunk_names : n ends with ".<m>.weight" for some m in family }      # trunk_names = names not starting "mtp_"
        scaled  = { w in weights : (w - "weight" + "qscale_weight") in names  or  (w - "weight" + "weight_scale") in names }
        if scaled is non-empty and scaled != weights: raise ValueError("... must all be scaled or none")
        return scaled is non-empty                                                           # False also when weights is empty
    GDP family    = ("attention.wo_gate", "attention.w_beta", "attention.w_decay")           # fp8_scales.py:26
    latent family = ("routed_expert_down_proj", "routed_expert_up_proj")                     # fp8_scales.py:27
    not has_scales(GDP family)    -> exclude "model.layers.{b}.self_attn.*" for every linear_attention block b
    not has_scales(latent family) -> exclude "*routed_expert_down_proj", "*routed_expert_up_proj"
    ```
    Consequences: (i) the GDP decision looks ONLY at `wo_gate`, `w_beta`, `w_decay` - scales on GDP `wq/wk/wv/wo` are never
    inspected; (ii) for GDP to be MXFP8-served, `w_beta` and `w_decay` must ALSO carry scales in every GDP slot (else
    ValueError), even though `w_decay_beta` is built with `quant_config=None` and those two scales are then ignored
    (`gdp.py:742-748`, `model.py:988-1019`); (iii) the suffix test `".attention.wo_gate.weight"` only matches GDP slots
    (DSA slots have no such tensors), and the latent test also matches nothing else.
  - The check is skipped (nothing excluded) for the all-BF16-trunk preset `mistral_bf16_mxfp4_mxfp8_routed_experts`
    (`fp8_scales.py:57-61`), which is not Nano's case when the checkpoint has any `qscale_weight`.
  The module docstring says ML5 checkpoints keep these in BF16 "without exporting qscale_weight for them (earlier
  conversions scaled them)" (`fp8_scales.py:5-6`). Supporting evidence that Nano's GDP mixers are unscaled: the fork's
  "Nano-style MXFP8 trunk" name list contains `layers.0.attention.wq.weight` (a GDP slot) with NO scale next to
  `layers.12.attention.wq.qscale_weight` (a DSA slot) (`tests/models/mistral/test_mistral_large5.py:1003-1017`), and none
  of the sample names given for the released checkpoint is a GDP or latent-projection scale. This is evidence, not proof:
  which case the released Nano checkpoint is in must be read from the headers -> OPEN QUESTION #2.

Fields NOT consumed by (A)'s remap or model code (grep over `vllm/` found no reader): `rope_theta`, `lerope`, `ssmax_scaling`,
`residual.wide_residual.{wide_embedding, write_init_scale, retention.init, residual_discount}`, `moe.experts_fake_quant`,
`moe.route_every_n`, `moe.first_k_dense_replace` (recomputed), `quantization.{qformat_act, qdynamic_act, qscheme_act,
quantize_kv_a, quantize_attn_projections}`, `dsa.{rope_head_dim, match_nope}`. They are training-side or implied.

MTP head config [A] `mistral.py:850-939`: `model_type "mistral_large5_mtp"`, 1 block, `layer_types ["full_attention"]`,
`ffn_layer_types ["moe"]`, `num_residual_streams = 1`, `latent_moe_shortcut = true` (mtp.shortcut_moe),
`mtp_depth = 3`, `n_predict = 1`, `mtp_norm_strategy = "megatron"`, `index_topk = 2048`, `index_n_heads = 4`,
`index_head_dim = 128`, `index_topk_pattern ["F"]`, `dsa_fp8_indexer = true`, `dsa_fp8_kv_cache = false`;
`mtp.dsa.sharing` must be null.

---------------------------------------------------------------------------------------------------------------------

## 2. What a "layer" is in Megatron naming; the 72 positions

### 2.1 Definitions

- **Sublayer slot** = one symbol of `hybrid_layer_pattern`. `n_layers = 72` counts slots. The checkpoint index `N` in
  `layers.N.*` is the SLOT index = position in the pattern string (0-based). [A] `model.py:119, 291-301`
  (`_SUBLAYER_WEIGHT`, `sublayer_blocks[sublayer_idx]`, error if `N >= len(pattern)`); [B] `conversion/nemochonk.py:117-122`.
- **Block** = a mixer slot (`M` or `*`) plus the FFN slot (`-` or `E`) that immediately follows it, if any
  ([A] `layer_pattern.py:19-52`; [B] regex `[M*][-E]?`, `conversion/nemochonk.py:28`). 40 blocks. A block is what both
  runtimes call a "layer" (`model.layers.{block}` in A, `blk.{block}` in B).
- So a checkpoint "layer" is ONE PATTERN SYMBOL, not an attention+FFN pair.

### 2.2 Which slot index carries which tensors

Established from the fork's weight-name test ([A] `tests/models/mistral/test_mistral_large5.py:276-335`, comments
"Type #0: standalone GDP (slot 0)", "Type #1: standalone dense FFN (slot 1)", "Type #2: fused DSA + shortcut MoE
(slot 5 -> block 3)") and the release-layout names at `:1003-1017`, plus the sample names given for the released checkpoint:

- Mixer slot `p` (`M` or `*`): `layers.p.attention_norm.*`, `layers.p.attention_connection.*`, `layers.p.attention.*`.
- Dense FFN slot `p` (`-`): `layers.p.ffn_norm.*`, `layers.p.ffn_connection.*`, `layers.p.ffn.ffn.{w1,w2}.*`.
- Shortcut MoE of a block whose FFN symbol is `E` at slot `p+1`: ALL MoE tensors are stored under the index of the
  PRECEDING MIXER slot `p`: `layers.p.{gate, router_biases, routed_expert_down_proj, routed_expert_up_proj,
  routed_expert_norm, experts.*, shared_experts.*, shortcut_moe_pre_norm, shortcut_moe_reader}`.
  (Example: slot 12 is `*`, slot 13 is `E`; the checkpoint has `layers.12.router_biases`, `layers.12.experts.0.w1.weight`,
  `layers.12.shared_experts.w1.qscale_weight`.) In Megatron terms "mixer + shortcut MoE" is one fused layer type
  (`shortcut_moe_pos1 = true`), and the `E` symbol only reserves an index so that numbering stays aligned with the pattern.
- NOT determinable from the sources: under which index (`p` or `p+1`) the `ffn_norm.weight` and `ffn_connection.*`
  tensors of an MoE block live, and whether `layers.{p+1}.*` contains anything at all (OPEN QUESTION #1).

Both loaders are deliberately index-agnostic inside a block: they map `layers.N.rest -> block(N), rest` and merge
([A] `model.py:291-301`; [B] `conversion/nemochonk.py:117-130`, which raises on a duplicate `rest` within a block, so
`rest` names are unique per block). **Engine rule: do exactly this**: `block = block_of_slot[N]`, key `(block, rest)`,
error on duplicates. Then the unknown above does not matter.

### 2.3 Table of all 72 positions

`block_of_slot` increments at each mixer symbol. "MoE@p" means the MoE tensors of that block are stored under index p.

| slot N | sym | block | mixer of block | FFN of block | tensors expected under `layers.N.*` |
|---|---|---|---|---|---|
| 0 | M | 0 | GDP | dense | attention_norm, attention_connection, attention (GDP) |
| 1 | - | 0 | | dense | ffn_norm, ffn_connection, ffn.ffn.w1/w2 |
| 2 | M | 1 | GDP | dense | GDP mixer tensors |
| 3 | - | 1 | | dense | dense FFN tensors |
| 4 | M | 2 | GDP | none | GDP mixer tensors only (block has no FFN) |
| 5 | * | 3 | DSA+indexer | moe | DSA mixer tensors + indexer + MoE@5 |
| 6 | E | 3 | | moe | (see OPEN QUESTION #1) |
| 7 | M | 4 | GDP | moe | GDP mixer tensors + MoE@7 |
| 8 | E | 4 | | moe | (OQ #1) |
| 9 | M | 5 | GDP | moe | GDP + MoE@9 |
| 10 | E | 5 | | moe | (OQ #1) |
| 11 | M | 6 | GDP | none | GDP only |
| 12 | * | 7 | DSA+indexer | moe | DSA + indexer + MoE@12 |
| 13 | E | 7 | | moe | (OQ #1) |
| 14 | M | 8 | GDP | moe | GDP + MoE@14 |
| 15 | E | 8 | | moe | (OQ #1) |
| 16 | M | 9 | GDP | moe | GDP + MoE@16 |
| 17 | E | 9 | | moe | (OQ #1) |
| 18 | M | 10 | GDP | moe | GDP + MoE@18 |
| 19 | E | 10 | | moe | (OQ #1) |
| 20 | M | 11 | GDP | none | GDP only |
| 21 | * | 12 | DSA+indexer | moe | DSA + indexer + MoE@21 |
| 22 | E | 12 | | moe | (OQ #1) |
| 23 | M | 13 | GDP | moe | GDP + MoE@23 |
| 24 | E | 13 | | moe | (OQ #1) |
| 25 | M | 14 | GDP | moe | GDP + MoE@25 |
| 26 | E | 14 | | moe | (OQ #1) |
| 27 | M | 15 | GDP | moe | GDP + MoE@27 |
| 28 | E | 15 | | moe | (OQ #1) |
| 29 | M | 16 | GDP | none | GDP only |
| 30 | * | 17 | DSA+indexer | moe | DSA + indexer + MoE@30 |
| 31 | E | 17 | | moe | (OQ #1) |
| 32 | M | 18 | GDP | moe | GDP + MoE@32 |
| 33 | E | 18 | | moe | (OQ #1) |
| 34 | M | 19 | GDP | moe | GDP + MoE@34 |
| 35 | E | 19 | | moe | (OQ #1) |
| 36 | M | 20 | GDP | moe | GDP + MoE@36 |
| 37 | E | 20 | | moe | (OQ #1) |
| 38 | M | 21 | GDP | none | GDP only |
| 39 | * | 22 | DSA+indexer | moe | DSA + indexer + MoE@39 |
| 40 | E | 22 | | moe | (OQ #1) |
| 41 | M | 23 | GDP | moe | GDP + MoE@41 |
| 42 | E | 23 | | moe | (OQ #1) |
| 43 | M | 24 | GDP | moe | GDP + MoE@43 |
| 44 | E | 24 | | moe | (OQ #1) |
| 45 | M | 25 | GDP | moe | GDP + MoE@45 |
| 46 | E | 25 | | moe | (OQ #1) |
| 47 | M | 26 | GDP | none | GDP only |
| 48 | * | 27 | DSA+indexer | moe | DSA + indexer + MoE@48 |
| 49 | E | 27 | | moe | (OQ #1) |
| 50 | M | 28 | GDP | moe | GDP + MoE@50 |
| 51 | E | 28 | | moe | (OQ #1) |
| 52 | M | 29 | GDP | moe | GDP + MoE@52 |
| 53 | E | 29 | | moe | (OQ #1) |
| 54 | M | 30 | GDP | moe | GDP + MoE@54 |
| 55 | E | 30 | | moe | (OQ #1) |
| 56 | M | 31 | GDP | none | GDP only |
| 57 | * | 32 | DSA+indexer | moe | DSA + indexer + MoE@57 |
| 58 | E | 32 | | moe | (OQ #1) |
| 59 | M | 33 | GDP | moe | GDP + MoE@59 |
| 60 | E | 33 | | moe | (OQ #1) |
| 61 | M | 34 | GDP | moe | GDP + MoE@61 |
| 62 | E | 34 | | moe | (OQ #1) |
| 63 | M | 35 | GDP | none | GDP only |
| 64 | * | 36 | DSA+indexer | moe | DSA + indexer + MoE@64 |
| 65 | E | 36 | | moe | (OQ #1) |
| 66 | M | 37 | GDP | moe | GDP + MoE@66 |
| 67 | E | 37 | | moe | (OQ #1) |
| 68 | M | 38 | GDP | dense | GDP mixer tensors |
| 69 | - | 38 | | dense | dense FFN tensors |
| 70 | M | 39 | GDP | dense | GDP mixer tensors |
| 71 | - | 39 | | dense | dense FFN tensors |

Summary: DSA blocks = {3, 7, 12, 17, 22, 27, 32, 36} (slots 5, 12, 21, 30, 39, 48, 57, 64);
blocks without any FFN = {2, 6, 11, 16, 21, 26, 31, 35} (the GDP block right before each DSA block);
dense-FFN blocks = {0, 1, 38, 39}; MoE blocks = the remaining 28. Cross-check against the fork's slot comment
([A] `test_mistral_large5.py:177-180`: slots 0+1 -> block 0, 2+3 -> block 1, 4 -> block 2, 5+6 -> block 3, 7+8 -> block 4).

---------------------------------------------------------------------------------------------------------------------

## 3. Complete tensor inventory (text model)

Conventions:

- All 2-D linear weights are stored PyTorch-style `[out_features, in_features]`, row-major; `y = W x`, no biases anywhere
  except the two indexer LayerNorms. [A] every linear is created `bias=False`; [B] ggml shapes are the reverse
  `{in, out}` of the same memory layout (`src/models/nemochonk.cpp:85-176`).
- "dtype" column = what the loaders imply (see 7 for the evidence level). `Q8?` = BF16 weight that MAY have an FP32
  companion `<prefix>.qscale_weight` of shape `[out, in/32]` (then the layer is an MXFP8 linear, section 5).
- Bare parameters (no `.weight` suffix in the checkpoint name): `*_logit`, `A_log`, `dt_bias`, `router_biases`
  ([B] `conversion/nemochonk.py:52-55` appends `.weight` / `.bias` to exactly these).
- Tensors to IGNORE: any name ending `.qscale_act` ([A] `model.py:944-945, 983-984, 989-990`), names containing
  `.image_tokens_fake_quantizer`, and the vision prefixes `mm_embeddings.vision_encoder.`, `mm_embeddings.patch_merger.`,
  `mm_embeddings.pre_mm_projector_norm.`, `mm_embeddings.vision_language_projection.` ([A] `model.py:125-130, 278-281`).

### 3.1 Global tensors [A] `model.py:282-289`; [B] `src/models/nemochonk.cpp:85-88`, `gguf-py/gguf/tensor_mapping.py:3516-3544`

| checkpoint name | role | shape | dtype | notes |
|---|---|---|---|---|
| `tok_embeddings.weight` (alias `mm_embeddings.tok_embeddings.weight`) | token embedding | [262144, 3072] | BF16 | row lookup; result copied into all 3 streams |
| `output.weight` | unembedding (lm_head) | [262144, 3072] | BF16 | never FP8-quantized (`*lm_head`, `*output` excluded); logits accumulated in fp32 (7.3) |
| `norm.weight` | final RMSNorm gain (eps 1e-5) | [3072] | BF16 | applied to the final stream read-out |
| `wide_residual_readout.read_logit` | final stream read logits | [3] | fp32 in memory | read weight = sigmoid(logit) |

### 3.2 Every mixer slot p (40 slots) [A] `model.py:234-258`, `wide_residual.py:433-470`; [B] `tensor_mapping.py:3516-3544`, `nemochonk.cpp:97-101`

| name under `layers.p.` | role | shape | dtype |
|---|---|---|---|
| `attention_norm.weight` | RMSNorm gain before the mixer, eps 1e-5 | [3072] | BF16 |
| `attention_connection.reader.read_logit` | stream read logits | [3] | fp32 in memory |
| `attention_connection.writer.write_logit` | stream write logits (write = 2*sigmoid) | [3] | fp32 in memory |
| `attention_connection.writer.discount.retention_logit` | retention logits (ret = 1 - 0.1*sigmoid(-logit)) | [3] | fp32 in memory |

(A)'s regex is looser than the three names above (`model.py:120-124`): for a branch in `attention | ffn | shortcut_moe` it
accepts `<branch>_connection.reader.`, `<branch>_connection.writer.`, `<branch>_connection.writer.discount.` or
`<branch>_reader.` followed by any of `read_logit | write_logit | retention_logit`, and maps the result to
`{attention_wide_residual | ffn_wide_residual | mlp.shortcut_wide_residual}.<kind>_logit` (`model.py:236-243`).
(B) and the fork test use exactly the three names above (`gguf-py/gguf/tensor_mapping.py:3517-3523`,
`tests/models/mistral/test_mistral_large5.py:276-335`). Engine: match on the final component
(`read_logit` / `write_logit` / `retention_logit`) plus the branch prefix.

### 3.3 GDP mixer, `M` slots (32) [A] `gdp.py:723-801`, `model.py:1042-1048, 1165-1178`; [B] `nemochonk.cpp:109-126`, `conversion/nemochonk.py:111-114, 143-147, 172-173`

| name under `layers.p.attention.` | role | shape [out, in] | dtype | quantization |
|---|---|---|---|---|
| `wq.weight` | query projection | [3072, 3072] | BF16 | Q8? |
| `wk.weight` | key projection, 3 Householder keys per head | [9216, 3072] | BF16 | Q8? |
| `wv.weight` | value projection, 3 values per head | [4608, 3072] | BF16 | Q8? |
| `wo_gate.weight` | output-gate projection | [1536, 3072] | BF16 | Q8? |
| `wo.weight` | output projection | [3072, 1536] | BF16 | Q8? |
| `w_decay.weight` | per-head decay logit | [24, 3072] | BF16 | never quantized in (A) |
| `w_beta.weight` | per-head, per-Householder beta logit | [72, 3072] | BF16 | never quantized in (A) |
| `q_conv1d.weight` | depthwise causal conv taps for q channels | [3072, 4] | BF16 | never quantized |
| `k_conv1d.weight` | same for k channels | [9216, 4] | BF16 | never quantized |
| `v_conv1d.weight` | same for v channels | [4608, 4] | BF16 | never quantized |
| `o_norm.weight` | gain of the gated per-head RMSNorm (group size 64, eps 1e-5) | [1536] | BF16 | |
| `decay.A_log` | per-head decay parameter | [24] | fp32 in memory | bare name |
| `decay.dt_bias` | per-head decay bias | [24] | fp32 in memory | bare name |

Loader transformations:

- (A) concatenates rows: `wqkv_gate = cat(wq, wk, wv, wo_gate)` -> [18432, 3072] (one GEMM, output split in that order),
  `w_decay_beta = cat(w_decay, w_beta)` -> [96, 3072], `conv1d = cat(q_conv1d, k_conv1d, v_conv1d)` -> [16896, 4].
  `wo -> o_proj`. No transposes. [A] `model.py:1170-1178`, `gdp.py:732-785`.
- Row order inside `wk`, `wv`, `w_beta`, `k_conv1d`, `v_conv1d` on disk is **head-major**:
  row index = `(head * 3 + householder) * dim + d` for wk/wv/k_conv1d/v_conv1d, `head * 3 + householder` for w_beta.
  [A] k is viewed `[tokens, heads, num_householder, key_dim]` and beta `unflatten(-1, (heads, num_householder))`
  (`gdp.py:136, 176-178, 952-964`); [B] `_reorder_updates` reshapes `(n_qk_heads, num_householder, -1, in)` and swaps the
  first two axes to get householder-major for its own kernel (`conversion/nemochonk.py:111-114`). [A+B] agree on the
  on-disk order; the engine may keep head-major.
- The conv kernel is expected 2-D `[channels, 4]` on disk (no singleton middle axis): [A] the destination parameter is a
  `MergedColumnParallelLinear(input_size = 4, output_sizes = [3072, 9216, 4608])` weight, i.e. `[16896, 4]`, filled shard by
  shard (`gdp.py:777-785`, `model.py:1176-1178`); [B] the GGUF tensor is declared `{k, channels}` = torch `[16896, 4]`
  (`src/models/nemochonk.cpp:121`). Neither repo contains a test with a real conv shape, and B's converter code alone
  would also tolerate `[channels, 1, 4]` (`conversion/nemochonk.py:111-114, 145-146`), so check `len(shape) == 2` from
  the header and, if a `[C, 1, 4]` tensor shows up, squeeze the middle axis.
  Which tap index is "newest" is specified in the GDP section, not here.
- (B) bakes `A = -exp(A_log)` at conversion (`conversion/nemochonk.py:170-171`); (A) keeps `A_log` and computes
  `-exp(A_log) * softplus(decay + dt_bias)` in fp32 (`gdp.py:678`).

### 3.4 DSA mixer, `*` slots (8) [A] `sparse_mqa.py:715-813`, `mistral_large5/nvidia/indexer.py:570-704`, `model.py:1180-1190`; [B] `nemochonk.cpp:128-142`

| name under `layers.p.attention.` | role | shape [out, in] | dtype | quantization |
|---|---|---|---|---|
| `wq.weight` | query proj (16 heads x 256) | [4096, 3072] | BF16 | Q8 (fork test names `layers.12.attention.wq.qscale_weight`, `layers.5.attention.wq.qscale_weight`, `test_mistral_large5.py:307, 1008`; the released-checkpoint samples only show the MTP analogue `mtp_layers.0.attention.wq.qscale_weight`) -> scale [4096, 96] |
| `wk.weight` | key proj (1 KV head) | [256, 3072] | BF16 | Q8? |
| `wv.weight` | value proj (1 KV head) | [256, 3072] | BF16 | Q8? |
| `wo.weight` | output proj | [3072, 4096] | BF16 | Q8? |
| `indexer.wq_b.weight` | indexer query proj (4 heads x 128) | [512, 3072] | BF16 | Q8? (MXFP8 target because `quantize_indexer_q_projection = true`) |
| `indexer.wk.weight` | indexer key proj | [128, 3072] | BF16 | never quantized (`quant_config=None`) |
| `indexer.weights_proj.weight` | indexer per-head weight proj | [4, 3072] | BF16 | never quantized |
| `indexer.q_input_norm.weight`, `.bias` | LayerNorm (with bias) before `wq_b`, eps 1e-6 | [3072] each | BF16 | |
| `indexer.k_norm.weight`, `.bias` | LayerNorm on indexer keys, eps 1e-6 | [128] each | BF16 | |

(A) stacks `wq, wk, wv` into `qkv_proj` ([4608, 3072]) and `indexer.wk, indexer.weights_proj` into
`indexer.wk_weights_proj` ([132, 3072], split 128 | 4). Indexer tensors exist only for blocks with sharing mode `F`.

### 3.5 Dense FFN, `-` slots (4) [A] `model.py:247-262`, `mlp.py`; [B] `nemochonk.cpp:149-158`

| name under `layers.p.` | role | shape | dtype | quantization |
|---|---|---|---|---|
| `ffn_norm.weight` | RMSNorm gain before the FFN, eps 1e-5 | [3072] | BF16 | |
| `ffn_connection.reader.read_logit` | read logits | [3] | fp32 in memory | |
| `ffn_connection.writer.write_logit` | write logits | [3] | fp32 in memory | |
| `ffn_connection.writer.discount.retention_logit` | retention logits | [3] | fp32 in memory | |
| `ffn.ffn.w1.weight` | up projection | [12288, 3072] | BF16 | Q8 (sample: `layers.1.ffn.ffn.w1.qscale_weight`, [12288, 96]) |
| `ffn.ffn.w2.weight` | down projection | [3072, 12288] | BF16 | Q8 (fork test: `layers.1.ffn.ffn.w2.qscale_weight`, [3072, 384]) |

(A) also accepts the prefix `feed_forward.` in place of `ffn.ffn.` (`model.py:261-262`; used by MTP dense variants).

### 3.6 Latent shortcut MoE of an `E` block (28 blocks), stored under the MIXER slot index p [A] `moe.py:277-381`, `model.py:249-272`, `mxfp4_routed_experts.py:249-319`; [B] `nemochonk.cpp:160-176`, `tensor_mapping.py:3516-3544`

| name under `layers.p.` | role | shape | dtype | quantization |
|---|---|---|---|---|
| `shortcut_moe_pre_norm.weight` | RMSNorm gain on the shortcut read, eps 1e-5 | [3072] | BF16 | |
| `shortcut_moe_reader.read_logit` | stream read logits of the shortcut (read only, no write) | [3] | fp32 in memory | |
| `gate.weight` | router | [512, 3072] | BF16 | never quantized; logits computed/accumulated in fp32 |
| `router_biases` | load-balancing bias, added to sigmoid SCORES for top-k selection only | [512] | FP32 | bare name |
| `routed_expert_down_proj.weight` | hidden -> latent | [768, 3072] | BF16 | Q8? (OQ #2) |
| `routed_expert_norm.weight` | RMSNorm gain on the summed expert output, eps 1e-5 | [768] | BF16 | |
| `routed_expert_up_proj.weight` | latent -> hidden | [3072, 768] | BF16 | Q8? (OQ #2) |
| `experts.{e}.w1.weight`, e = 0..511 | expert up proj, packed MXFP4 codes | U8 [4096, 384] | U8 | logical [4096, 768], section 4 |
| `experts.{e}.w1.weight_scale` | E8M0 block exponents | U8 [4096, 24] | U8 | |
| `experts.{e}.w2.weight` | expert down proj, packed MXFP4 codes | U8 [768, 2048] | U8 | logical [768, 4096] |
| `experts.{e}.w2.weight_scale` | E8M0 block exponents | U8 [768, 128] | U8 | |
| `shared_experts.w1.weight` | shared expert up proj | [4096, 3072] | BF16 | Q8 (sample: `layers.12.shared_experts.w1.qscale_weight`, [4096, 96]) |
| `shared_experts.w2.weight` | shared expert down proj | [3072, 4096] | BF16 | Q8 (fork test: `layers.5.shared_experts.w2.qscale_weight`, [3072, 128]) |
| `ffn_norm.weight`, `ffn_connection.*` (3 logits) | norm + stream connection of the block's FFN update | [3072], [3] x 3 | as 3.5 | stored under p or p+1 (OQ #1) |

- No gate/up split: experts have only `w1` and `w2` (non-gated activation, [A] `mxfp4_routed_experts.py:218`
  "ML5 experts have only w1, not gate/up").
- (A) copies the per-expert tensors into stacked `[512, 4096, 384]` / `[512, 768, 2048]` buffers with NO transpose and NO
  code re-encoding ([A] `mxfp4_routed_experts.py:89-95`; loader `vllm/model_executor/layers/fused_moe/routed_experts.py`
  per-expert copy). (B) stacks them the same way then repacks bytes into ggml `block_mxfp4`
  (`conversion/nemochonk.py:150-157`, `conversion/base.py:1284-1349`).
- `experts.{e}.{w1,w2}` may additionally carry stray `qscale_act` / `qscale_weight`; (A) drops both for MXFP4 expert
  targets (`model.py:979-986`).

### 3.7 MTP head (out of the trunk; needed only for speculative decoding) [A] `mistral_large5/nvidia/mtp.py:52-79, 99-115, 133-156, 227-288`; [B] `conversion/nemochonk.py:103-109`, `nemochonk.cpp:102-106, 163-167`

| checkpoint name | role | shape | notes |
|---|---|---|---|
| `mtp_linear.weight` (+ `mtp_linear.qscale_weight` [3072, 192], in the sample names) | input projection | [3072, 6144] | input = cat(norm_e(token embedding), norm_h(trunk hidden)): columns 0..3071 embedding, 3072..6143 hidden ([A] `mtp.py:115`) |
| `mtp_norm_e.weight`, `mtp_norm_h.weight` | RMSNorm gains on the two inputs (norm_strategy "megatron"), eps 1e-5 | [3072] each | |
| `mtp_norm.weight` | final RMSNorm of the head, eps 1e-5 | [3072] | |
| `mtp_layers.0.attention_norm.weight`, `mtp_layers.0.ffn_norm.weight` | pre-norms | [3072] | |
| `mtp_layers.0.attention.{wq,wk,wv,wo}.weight` (+ qscale; sample `mtp_layers.0.attention.wq.qscale_weight`) | DSA attention as 3.4 | as 3.4 | |
| `mtp_layers.0.attention.indexer.*` | indexer as 3.4 | as 3.4 | head has its own indexer (`has_indexer=True`) |
| `mtp_layers.0.shortcut_moe_pre_norm.weight` | shortcut norm | [3072] | present because `mtp.shortcut_moe = true`; optional in (B) |
| `mtp_layers.0.{gate.weight, router_biases, routed_expert_down_proj, routed_expert_norm, routed_expert_up_proj, experts.*, shared_experts.*}` | latent MoE as 3.6 | as 3.6 | |

- The MTP block has a single residual stream: no `*_connection.*` / `shortcut_moe_reader` logits are expected
  (A builds it with `uses_wide_residual=False`; B creates no stream tensors for it). If such names do appear under
  `mtp_layers.0.` the loaders' behaviour is not defined by the code I read (OQ #8).
- Embedding and unembedding are shared with the trunk (`tok_embeddings.weight`, `output.weight`).
- (A) maps `mtp_layers.{i}.rest` with the same sub-name table as trunk layers and all `mtp_*` names are skipped by the
  trunk loader (`model.py:278`).

### 3.8 Parameter-count sanity check [GUESS: my arithmetic from the shapes above; use it to validate the reader]

- routed experts: 512 x (4096x768 + 768x4096) = 3,221,225,472 per MoE block; x 28 = 90.19 B
- other MoE tensors per block (shared 25.17 M, gate 1.57 M, down 2.36 M, up 2.36 M) = 31.46 M; x 28 = 0.88 B
- GDP mixer = 61.70 M x 32 = 1.97 B; DSA mixer + indexer = 28.72 M x 8 = 0.23 B; dense FFN = 75.50 M x 4 = 0.30 B
- embedding + unembedding = 2 x 805.3 M = 1.61 B
- total trunk = 95.19 B (matches "95.2 B total"); per-token active = 28 x (10 x 6.29 M + 31.46 M) + 1.97 B + 0.23 B +
  0.30 B + 1.61 B = 6.75 B (matches "6.7 B active"). The MTP head (about 3.30 B = 3.221 B routed experts + 31.5 M other
  MoE + 28.7 M DSA/indexer + 18.9 M `mtp_linear`) is not in the 95.2 B figure.
- Exact per-unit counts for the reader's self-check (weights only, norms/logits excluded): GDP linears + conv =
  61,704,192; DSA + indexer linears = 28,717,056; dense FFN = 75,497,472; shared expert = 25,165,824; gate = 1,572,864;
  down = up = 2,359,296.
- Expert storage: 0.5 byte/weight + 1/32 byte/weight scale = 1.71 GB per MoE block, 47.9 GB for the trunk.

---------------------------------------------------------------------------------------------------------------------

## 4. MXFP4 packed routed experts (`converted.PackMxfp4RoutedExperts = true`)

All of this section is **[A+B]** unless noted: [A] `vllm/model_executor/layers/quantization/utils/mxfp4_utils.py:247-268`,
`tests/quantization/reference_mxfp4.py`, `mistral_large5/nvidia/mxfp4_routed_experts.py:89-158, 249-319`;
[B] `conversion/base.py:1284-1319`, `ggml/src/ggml-common.h:231-236, 1156-1159`, `ggml/src/ggml-impl.h:494-550`,
`ggml/src/ggml-quants.c:572-590`.

### 4.1 Stored tensors

For expert `e` of an MoE block, projection `P`:

| P | logical W [out, in] | `experts.{e}.P.weight` (U8) | `experts.{e}.P.weight_scale` (U8) |
|---|---|---|---|
| w1 | [4096, 768] (latent -> hidden) | [4096, 384] | [4096, 24] |
| w2 | [768, 4096] (hidden -> latent) | [768, 2048] | [768, 128] |

Orientation is `(out, in)`: rows = output features, the packed/blocked axis is the LAST axis = input features
(`block_size_out = 1` -> one scale row per output row; `block_size_in = 32` -> one scale per 32 consecutive INPUT columns).
[A] `_create_packed_weights`: w13 rows = intermediate (4096), columns = hidden (768, the latent width);
w2 rows = hidden (768), columns = intermediate (4096); the assertion at `mxfp4_routed_experts.py:147-151`
("one E8M0 scale per 32 unpacked weight elements") and `weight_block_size = [1, 32]` (`:171`).

### 4.2 Nibble order

Byte `b = weight[i, j >> 1]` holds two 4-bit codes: element with EVEN column index `j` in the LOW nibble, element with
ODD column index in the HIGH nibble:

```
code(i, j) = (j & 1) ? (weight[i, j >> 1] >> 4) : (weight[i, j >> 1] & 0x0F)
```

[A] `mxfp4_utils.py:256-268` ("two E2M1 values per byte, the even element in the low nibble");
[B] `conversion/base.py:1290, 1312-1313`.

### 4.3 E2M1 code table

Bit 3 = sign, bits 2..1 = exponent field (bias 1), bit 0 = mantissa; exponent field 0 is subnormal.

| code | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| value | +0 | 0.5 | 1 | 1.5 | 2 | 3 | 4 | 6 | -0 | -0.5 | -1 | -1.5 | -2 | -3 | -4 | -6 |

[A] `_E2M1_VALUES`, `mxfp4_utils.py:247-250`; [B] `kvalues` are the same table doubled:
{0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12} with the scale halved (`ggml-common.h:1156-1159`).
There are no NaN/Inf codes.

### 4.4 Scale encoding (E8M0 / "UE8M0")

`weight_scale[i, k]` is one unsigned byte `s` = biased power-of-two exponent, bias 127, no sign, no mantissa:

```
scale(s) = 2^(s - 127)            s in 0..254     (s = 255 is NaN in E8M0; never produced)
```

[A] scale bytes are viewed as `float8_e8m0fnu` (`mxfp4_utils.py:256-268`), reference `2^(scale-127)`
(`tests/quantization/reference_mxfp4.py`), "UE8M0 code 127 is a unit scale"
(`mistral_large5/nvidia/flashinfer_cutedsl_mxfp4_moe.py:166`); [B] `ggml-impl.h:494-550` (`s == 0` handled as the
subnormal 2^-127; 0xFF not handled).

### 4.5 Dequantization formula

```
W_P[e][i, j] = E2M1[ code(i, j) ] * 2^( weight_scale[i, j >> 5] - 127 )        (exact in fp32)
               i in [0, out), j in [0, in);  block index = j >> 5 = j // 32
```

Integer form (exploitable for AVX-512/VNNI or integer CUDA kernels): with `K[c] = 2 * E2M1[c]` in {0, +-1, +-2, +-3, +-4,
+-6, +-8, +-12} (fits int8), `W = K[code] * 2^(s - 128)`. A row dot-product is
`sum over blocks b of 2^(s_b - 128) * (sum over the 32 columns of block b of K * x)`, i.e. an integer/low-precision inner
sum per 32-block followed by one power-of-two scale per block. w1 rows have 24 blocks, w2 rows have 128 blocks.
(B) stores exactly this: per block one scale byte then 16 code bytes, byte `t` holding element `t` in the low nibble and
element `t+16` in the high nibble ([B] `conversion/base.py:1293-1319`) - a different nibble arrangement from the
checkpoint, same values.

### 4.6 How the codes were produced (for reference only; not needed at inference) [A] `mxfp4_utils.py:310-400`

This describes the fork's ONLINE quantizer (used when a checkpoint ships BF16 experts). Which tool produced the packed
bytes of the released checkpoint is not stated anywhere, so do not assume the stored codes satisfy these exact rules;
the decoder of 4.5 does not depend on them.

Per 32-block ([A] `mxfp4_utils.py:326-340`):

```
r      = amax rounded to a power of two:  bits(r) = (bits(amax) + 0x200000) & 0x7F800000
         # i.e. 2^floor(log2 amax), bumped to the next power of two when the fp32 mantissa of amax is >= 1.75
e      = clamp( floor(log2(r)) - 2, -127, 127 )          # all-zero block: r = 0 -> e = -127
byte   = e + 127 ;  scale = 2^e
code   = RNE onto the E2M1 grid of x / scale, magnitude saturated at 6 (code 7 / 15)        # :359-392
packed = code[even j] | (code[odd j] << 4)                                                    # :394-398
```

(The previous revision of this section gave `floor(log2(amax)) - 2` without the amax rounding step; (B)'s reference
quantizer `quantize_row_mxfp4_ref` does use the plain form, `ggml/src/ggml-quants.c:347-379` - the two disagree for blocks
whose amax mantissa is in [1.75, 2).) (A) insists that for the online path MXFP4 "must encode original BF16 experts, not
MXFP8 dequantization" (`mxfp4_routed_experts.py:389-391`). For the released packed checkpoint the codes ARE the model's
expert weights; there is no higher-precision copy in the checkpoint.

---------------------------------------------------------------------------------------------------------------------

## 5. FP8 E4M3 block-quantized ("MXFP8") trunk weights

### 5.1 What is on disk

For every MXFP8 linear with checkpoint prefix `X` (e.g. `layers.1.ffn.ffn.w1`):

| tensor | content | shape | dtype |
|---|---|---|---|
| `X.weight` | the REAL-VALUED weight (not FP8 bytes) | [out, in] | BF16 |
| `X.qscale_weight` | per-block scale = a positive power of two as a float | [out, in/32] | FP32 |

Evidence: [A] `prepare_ml5_weights` docstring "Convert BF16 + FP32 `qscale_weight` pairs on the fly" (`model.py:916`),
`mxfp8_scale_exponents` "Convert power-of-two FP32 MXFP8 scales into E8M0 uint8 exponents" (`model.py:133-149`),
config comment `mistral.py:502-503`; [B] "the BF16 weights hold the real values, qscale_weight is only their FP8 grid:
round them to it as the reference does at load time, without rescaling them" (`conversion/nemochonk.py:131-140`).
(B)'s converter also only works for a FLOAT scale holding the real power of two: `_fp8_round` uses `scale.float()`
directly as the divisor (`conversion/nemochonk.py:97-98`), which would be wrong for U8 exponent bytes.
[A+B] agree. Not verified against real headers (OQ #3).

Alternative encodings and what (A)'s loader really does with them ([A] `prepare_ml5_weights`, `model.py:943-977,
1023-1031`). The previous revision claimed all of these are accepted interchangeably; they are not:

| on disk for an MXFP8-served layer `X` | (A) behaviour |
|---|---|
| BF16 `X.weight` + FP32 `X.qscale_weight`, either arrival order | supported (the release layout): 5.2 |
| `F8_E4M3` `X.weight` + FP32 `X.qscale_weight`, either order | supported: bytes used as is, scale -> E8M0 byte (`:952-954, 961-966`); `real = fp8 * scale` |
| BF16 `X.weight` + U8 `X.qscale_weight` | correct ONLY if the weight arrives before the scale (`:947-951` -> `quantize_weight_to_mxfp8` U8 branch, `:171-173`: `scale = float32_from_bits(u8 << 23)`, valid for u8 in 1..254; u8 = 0 gives 0.0, not 2^-127). If the scale arrives first it goes through `mxfp8_scale_exponents` (`:956-958`), which does `.float()` on the bytes and then asserts/extracts float exponent bits -> assertion failure on CPU, garbage on GPU |
| `F8_E4M3` `X.weight` + U8 `X.weight_scale` | passes through untouched (`:961-966, 976`) |
| BF16 `X.weight` + `X.weight_scale` (any dtype), no `qscale_weight` | load error "MXFP8 target layers missing qscale_weight" (`:1023-1025`): the `weight_scale` leaf is not paired with a BF16 weight |

(`fp8_scales.py:189-190` accepts both spellings `qscale_weight` and `weight_scale` when deciding whether a family is
scaled, but the weight converter above pairs BF16 weights only with `qscale_weight`.) Engine: implementing all rows with
the obvious semantics (`scale = 2^(u8 - 127)` for U8, order-independent) is a harmless superset; the first row is the
only one the released checkpoint is expected to use.

Block geometry: `block_size_out = 1` -> one scale row per output row; `block_size_in = 32` -> one scale per 32
consecutive input columns: `scale(i, j) = qscale_weight[i, j // 32]`. [A] `KMxfp8Static`: weight `(out, in)`
`float8_e4m3fn`, weight_scale `(out, in/32)` uint8, `weight_block_size [1, 32]`
(`vllm/model_executor/layers/quantization/modelopt.py:2969-3040`, `vllm/model_executor/kernels/linear/mxfp8/pytorch.py:53-58`);
[B] `scale.repeat_interleave(block_size, dim=1)` (`conversion/nemochonk.py:97`).
All quantized linears have `in` divisible by 32 (3072, 12288, 4096, 1536, 768, 6144).

Scale encoding (UE8M0, `use_ue8m0_for_qscales = true`): the FP32 scale must have sign = 0, mantissa = 0 and biased
exponent field in [1, 254]; the E8M0 byte is that exponent field:
`e8m0 = (float_bits >> 23) & 0xFF`, `scale = 2^(e8m0 - 127)`. [A] `model.py:133-149`. The two validity assertions
(`(bits & 0x807FFFFF) == 0`, exponent in [1, 254]) run only when the scale tensor is on the CPU; on an accelerator (A)
extracts the exponent field without checking (`:148-149`). The engine should always validate.

### 5.2 Effective weight (exact formula)

```
s      = qscale_weight[i, j // 32]                         # power of two, fp32
q      = RNE_E4M3( clamp( float32(W_bf16[i, j]) / s, -448.0, +448.0 ) )      # 8-bit code, section 5.3
W_eff[i, j] = value(q) * s
```

- [A] `quantize_weight_to_mxfp8` (`model.py:152-181`): divide by the scale (exact, power of two), clamp to
  `finfo(float8_e4m3fn).min/max` = -448/+448, cast to `float8_e4m3fn`; the layer then stores `q` (1 byte) and the E8M0
  byte and multiplies by `2^(e8m0-127)` inside the GEMM (`pytorch.py:109-116`) or dequantizes once at load
  (`vllm/model_executor/kernels/linear/mxfp8/emulation.py:53-72`, `dequant_mxfp8_to_bf16`: `x * 2^(scale-127)`).
- [B] `_fp8_round` (`conversion/nemochonk.py:95-100`): `x = clamp(w/scale, -448, 448)`;
  `step = 2^(max(floor(log2|x|), -6) - 3)`; `W_eff = round_half_even(x / step) * step * scale`.
  `torch.round` is round-half-to-even; for `x = 0` the step is `2^-9` and the result 0. Rounding up to the next binade
  (`round(x/step) == 16`) yields a representable value, and 448 is the clamp bound, so this is exactly a saturating
  round-to-nearest-even E4M3 quantize-dequantize.
- (B)'s C runtime contains the same encoder spelled out bit by bit: `ggml_fp32_to_f8_e4m3`
  (`ggml/src/ggml-impl.h:630-668`): ties-to-even, subnormals `round_half_even(|x| * 512)`, saturation to 0x7E at
  `|x| >= 448`. [B]
- Same result in A and B provided the torch `float32 -> float8_e4m3fn` cast used by (A) rounds to nearest-even. That cast's
  rounding mode is not stated in the fork [GUESS: torch cast semantics; consistent with B's explicit RNE code and with the
  explicit `"rtne"` in A's Triton activation quantizer, `wide_residual.py:99`]. Since (A) clamps to +-448 before the
  cast, overflow behaviour of the cast is irrelevant here.
- `W_eff` has at most 4 significant bits times a power of two, so it is exactly representable in BF16/FP16/FP32. An
  fp32 engine can simply store `W_eff` (or keep `q` + `e8m0` for an 8-bit kernel). The operation is idempotent, so apply
  it regardless of whether the stored BF16 values are already on the grid (OQ #6).
- Stacked modules (wq/wk/wv/wo_gate etc.): each source tensor has its own `qscale_weight`; because blocks never span
  rows, concatenating rows concatenates scale rows.

Which layers get this treatment:

- (A): only layers that are MXFP8 targets, i.e. every linear built with the model quant config and not excluded:
  DSA `wq/wk/wv/wo`, `indexer.wq_b`, dense `ffn.ffn.w1/w2`, `shared_experts.w1/w2`, `mtp_linear`, the MTP head's
  attention/shared-expert linears, plus - only if their scales exist in the checkpoint - GDP `wq/wk/wv/wo_gate/wo` and
  `routed_expert_down_proj/up_proj` (section 1.3, `fp8_scales.py`). A target layer WITHOUT a scale is a load error
  (`model.py:1023-1025`). For linears served in BF16 (`gate`, `w_decay`, `w_beta`, conv, `indexer.wk`,
  `indexer.weights_proj`, and excluded families) the raw BF16 weight is used and a stray `qscale_weight` /
  `weight_scale` is IGNORED, no rounding (`model.py:988-1019`, test `tests/models/mistral/test_mistral_large5.py:569-603`).
  `output` is likewise used raw (excluded by `*lm_head` / `*output`).
- (B): rounds EVERY tensor that has a `.qscale_weight` companion, whatever the layer (`conversion/nemochonk.py:136-140`).
- These coincide iff the checkpoint ships scales exactly for (A)'s MXFP8-served set. They differ whenever a scale exists
  on a tensor that (A) serves in BF16 (the previous revision listed only the first of these cases):
  1. GDP `wq/wk/wv/wo` carry scales while the deciding trio `wo_gate/w_beta/w_decay` carries none -> A: whole GDP mixer
     raw BF16; B: rounds the scaled ones.
  2. GDP is fully scaled (then `w_beta`/`w_decay` MUST carry scales too, section 1.3) -> A: `w_beta`, `w_decay` raw BF16
     (their module has no quant config), the other five rounded; B: rounds all seven.
  3. A stray scale on `gate`, `indexer.wk`, `indexer.weights_proj` or a conv kernel -> A ignores it; B rounds.
     (`output` / `tok_embeddings` are not `LinearBase` modules in A - `ParallelLMHead`, `model.py:1059` - so a scale
     tensor for them is not covered by the BF16-linear branch and would be forwarded to the generic loader as an
     unknown parameter; behaviour not established. None is expected.)
  If the released checkpoint has no GDP / latent scales (expected, OQ #2), none of the three occurs and A == B.
  (A) is authoritative: implement (A)'s rule; log when any of these cases is hit.

### 5.3 E4M3 value format and special values

`float8_e4m3fn` byte: bit 7 sign `S`, bits 6..3 exponent field `E` (bias 7), bits 2..0 mantissa `M`.

```
E == 0            : value = (-1)^S * M * 2^-9                 (zero and subnormals; step 2^-9)
1 <= E <= 15      : value = (-1)^S * (8 + M) * 2^(E - 10)     ( = (1 + M/8) * 2^(E-7) )
except E == 15 and M == 7 (bytes 0x7F, 0xFF): NaN
```

- max finite = 0x7E = 14 * 2^5 = 448; min normal = 2^-6; min subnormal = 2^-9; +0 = 0x00, -0 = 0x80; no infinities.
- **[B]** This decode is spelled out in (B)'s runtime: `ggml_f8_e4m3_to_fp32` (`ggml/src/ggml-impl.h:612-628`: 0x7F and
  0xFF are NaN; `E == 0 -> M / 512`; otherwise fp32 with exponent field `E + 120` and the 3 mantissa bits on top; sign
  from bit 7), and the matching encoder `ggml_fp32_to_f8_e4m3` (`:630-668`, see 5.2). (The previous revision tagged this
  block [GUESS, "not spelled out in either repo"]; that was wrong.) (A) relies on torch's `float8_e4m3fn` dtype and never
  spells the format out; everything it does state is consistent: clamp bound `finfo(float8_e4m3fn).max` used as 448
  (A `model.py:179-180`, `mxfp8_utils.py:63`), and B's converter comment "E4M3: 4 significant bits, subnormals below
  2^-6, max 448" with step `2^(max(e,-6)-3)` (`conversion/nemochonk.py:96-99`).
- NaN codes are never produced by the quantizer (inputs are clamped); a reader may treat 0x7F/0xFF as an error.

---------------------------------------------------------------------------------------------------------------------

## 6. Dynamic activation quantization (`qformat_act = fp8_e4m3`, `qdynamic_act = true`, `qscheme_act = BLOCK`)

### 6.1 The operation ("MXFP8 dynamic", quant key `kMxfp8Dynamic`: fp8 values, uint8 scale, group shape (1, 32))

[A] `vllm/model_executor/layers/quantization/utils/quant_utils.py:254-267`,
`vllm/model_executor/layers/quantization/utils/mxfp8_utils.py:40-87, 158-171`,
`mistral_large5/nvidia/wide_residual.py:84-112`.

Input: activation row `x[t, 0..K-1]` (one token), in (A) a BF16 tensor converted to fp32; K divisible by 32.
Per token, per block `b` of 32 consecutive FEATURES (last axis); nothing is shared across tokens:

```
amax_b = max_{j in block b} |x[t, j]|                        # fp32
e_b    = clamp( ceil(log2(amax_b / 448)) + 127, 0, 254 )      # uint8 E8M0 byte
s_b    = 2^(e_b - 127)                                        # smallest power of two with amax_b / s_b <= 448
q[t,j] = RNE_E4M3( x[t, j] / s_b )                            # 5.3; |x / s_b| <= 448 by construction
x_hat[t, j] = value(q[t, j]) * s_b                            # what the consuming GEMM effectively sees
```

(A) has three implementations of this; they compute the same function but differ in the corners (the previous revision
merged them into one formula with a clamp and a zero-block rule that only one of them has):

| step | generic torch `_mxfp8_e4m3_quantize_torch` (`mxfp8_utils.py:58-71`) | generic Triton (`mxfp8_utils.py:156-171`) | fused read kernel (`wide_residual.py:84-101`) |
|---|---|---|---|
| amax floor | `amax = max(amax, FLT_MIN)` (1.17549435e-38) | same (`TINY`) | none |
| exponent | fp32 `ceil(log2(amax / 448)) + 127`, clamp [0, 254] | same | bit trick on `v = amax * fl32(1/448)`: `e = expfield(v) + r`, `r = (mant(v) != 0) and (expfield(v) != 0 or mant(v) > 0x400000)`, then `min(e, 254)` |
| scaling | `x / 2^(e-127)` | `x * 2^(127-e)` | `x * 2^(127-e)`, but `x * 0` when `e == 0` (q = 0 for the whole block) |
| clamp to +-448 | none (not needed: \|x/s\| <= 448) | none | explicit `min(max(., -448), 448)` |
| fp8 cast | torch cast | Triton cast, rounding mode not specified in the call | Triton cast with `fp_downcast_rounding="rtne"` |
| input | whatever the caller passes, converted to fp32 | same | the BF16-rounded RMSNorm output, converted to fp32 |

- Exact integer form of the exponent [GUESS: my derivation from 448 = 1.75 * 2^8, valid for normal fp32 amax]: with
  `Ef` = biased fp32 exponent field of `amax_b` and `Mf` its 23-bit mantissa field,
  `e_b = clamp(Ef - 8 + (Mf > 0x600000 ? 1 : 0), 0, 254)`. A block whose amax is exactly `1.75 * 2^k` keeps the smaller
  scale and lands exactly on 448. For BF16-valued activations all three implementations agree with this form (the nearest
  other BF16 mantissa is 1/224 away from the boundary, far above fp32 rounding error of `log2` or of the reciprocal
  multiply); for arbitrary fp32 inputs they can disagree by one exponent step only within about 1e-7 relative of the
  boundary. Unit-test the boundary values `amax = 448 * 2^k` and `amax = nextafter(448 * 2^k)`.
- All-zero block: `e_b = 0`, all `q = 0` in every implementation. Blocks with `0 < amax <= 448 * 2^-127` (not reachable
  with sane activations) are zeroed by the fused kernel but not by the generic paths.
- Scale choice puts the block maximum in (224, 448], "at the top of the e4m3 range rather than at 1.0"
  (`mxfp8_utils.py:158-160`). No static/calibrated scale is used: `qscale_act` tensors in the checkpoint are dropped.
- Rounding: round-to-nearest-even is explicit only in the fused kernel (`wide_residual.py:99`); for the torch and plain
  Triton casts it is assumed (OQ #9).
- [GUESS: derived from the formula] consequences inside one block: elements smaller than `2^-6 * s_b` (about amax/2^14.8
  ... amax/2^13.8) land on the subnormal grid with absolute step `2^-9 * s_b`; elements below half that step become 0.
  Normal-range elements carry 4 significant bits: relative rounding error is at most 1/16 (half a step at the bottom of
  a binade) and about 1/32 at the top of a binade.

### 6.2 Where it is applied in the forward pass

Rule in (A): **the input of every MXFP8 linear is quantized this way immediately before the GEMM**, and the GEMM is
`out = sum_j x_hat[j] * W_eff[i, j]` with the output delivered in BF16
(`vllm/model_executor/kernels/linear/mxfp8/pytorch.py:72-118`: an already-quantized input is consumed as is, a plain
tensor is quantized by `mxfp8_e4m3_quantize` first; `Mxfp8LinearKernel.py:15-30` default `activation_quant_key = kMxfp8Dynamic`;
the Blackwell kernel does the same, `vllm/model_executor/kernels/linear/mxfp8/flashinfer.py:95-97, 129-150`: a
pre-quantized activation is consumed as is, otherwise `mxfp8_e4m3_quantize(x.view(-1, K))`, then
`mm_mxfp8(x_fp8, W_fp8^T, x_scale, w_scale, out_dtype = BF16)`). The accumulation precision inside that external GEMM
is not visible in the fork.
Layers that are not MXFP8 linears (router `gate`, `w_decay`/`w_beta`, conv, `indexer.wk`/`weights_proj`, `output`, all
norms, residual reads/writes) see unquantized BF16 activations.

Concretely, for Nano (K = feature width of the quantized row, blocks = K/32):

| consumer (checkpoint name) | quantized input | K | condition |
|---|---|---|---|
| GDP `wq, wk, wv, wo_gate` (one fused GEMM) | BF16(RMSNorm(attention read)) | 3072 | only if GDP linears are MXFP8 (OQ #2) |
| GDP `wo` | o_norm(output, gate) | 1536 | only if GDP linears are MXFP8 (OQ #2) |
| DSA `wq, wk, wv` | BF16(RMSNorm(attention read)) | 3072 | always |
| DSA `wo` | attention output (16 heads x 256) | 4096 | always |
| `indexer.wq_b` | q_input_norm(LayerNorm) of the normed hidden state | 3072 | always (`indexer.py:658-659`) |
| dense `ffn.ffn.w1` | BF16(RMSNorm(ffn read)) | 3072 | always |
| dense `ffn.ffn.w2` | clamped_relu2(w1 output) | 12288 | always |
| `shared_experts.w1` | BF16(RMSNorm(ffn read)) | 3072 | always |
| `shared_experts.w2` | clamped_relu2(w1 output) | 4096 | always |
| `routed_expert_down_proj` | BF16(shortcut RMSNorm(shortcut read)) | 3072 | only if it is MXFP8 (OQ #2) |
| routed experts, GEMM 1 (`experts.e.w1`) | down_proj output (latent) | 768 | always: experts require fp8 input + per-32 scales |
| routed experts, GEMM 2 (`experts.e.w2`) | clamped_relu2(GEMM 1 output) | 4096 | see below |
| `routed_expert_up_proj` | routed_expert_norm(sum of weighted expert outputs) | 768 | only if it is MXFP8 (OQ #2) |
| `mtp_linear` | cat(norm_e(emb), norm_h(hidden)) | 6144 | always (MTP only) |

Details and evidence:

- Residual reads: the quantization of a read is fused into the "write + read + RMSNorm" kernel when the read feeds an
  MXFP8 linear. Order inside the kernel ([A] `wide_residual.py:76-112, 192-196`): mix = sum_s BF16(sigmoid(read_logit_s)) *
  stream_s accumulated in fp32; mix rounded to BF16; RMSNorm in fp32 (`x * rsqrt(mean(x^2) + eps) * w`); result rounded
  to BF16; THEN the per-32 quantization of that BF16 value. Which reads are pre-quantized
  ([A] `model.py:415-445, 558-568`): the mixer read for GDP (`wqkv_gate`) and for DSA blocks without an indexer
  (`qkv_proj`), the FFN read (`ffn.w1` / `shared_experts.w1`), the shortcut read (`routed_expert_down_proj`). For DSA
  blocks WITH an indexer the read is delivered unquantized (the indexer needs it) and `qkv_proj` quantizes its own
  input - same math. Consumers of the same read that are not MXFP8 linears (router `gate` reads the BF16 normed
  shortcut, `w_decay_beta` reads the BF16 normed mixer input) get the UNquantized BF16 value
  ([A] `moe.py:383-403`, `gdp.py:739-748`).
- Routed experts: the expert kernel asserts `hidden_states.dtype == float8_e4m3fn` and requires the per-32 input scales
  ([A] `flashinfer_cutedsl_mxfp4_moe.py:328-331`, scales reshaped `[T, 768/32 = 24]` at `:337`); method key
  `activation_quant_key = kMxfp8Dynamic` (`mxfp4_routed_experts.py:165`). The kernel mode is named "w4a8"
  (`flashinfer_cutedsl_mxfp4_moe.py:241`). The body of that kernel (FlashInfer CuTe-DSL) is NOT in the repo, so whether
  the INTERMEDIATE activation (relu2 output, K = 4096) is re-quantized to MXFP8 before GEMM 2 is not readable.
  [GUESS: it is, per 32 along the 4096 axis, because (i) the mode is "a8" for the whole expert, and (ii) the other
  backends in the same fork that are source-visible do exactly that - `experts/lut_b_moe.py:221, 241` quantizes both
  GEMM inputs, and `experts/marlin_moe.py:570-572, 647-661` "round[s] the inputs of both GEMMs to MXFP8 values when the
  experts were trained against MXFP8 activations".] -> OPEN QUESTION #5.
- `clamped_relu2` is evaluated in fp32 and cast back to BF16 before the next quantization
  ([A] `moe.py:195-199`, `mlp.py`).
- Other runtime FP8 quantizers that are NOT "linear input" quantization and are specified in the attention section:
  the indexer's FP8 Q/K scoring (`dsa_fp8_indexer`, per-head / per-128 blocks, scale = amax/448 rounded up to a power of
  two, `mistral_large5/nvidia/indexer.py`) and the FP8 DSA KV cache (`dsa_fp8_kv_cache = true` in the trunk, false in the
  MTP head; `sparse_mqa_fp8_cache.py`). `quantize_kv_a = false` and `kv_cache_quant_algo = None` concern the generic
  vLLM KV path, not these.

### 6.3 Is an fp32-activation engine numerically faithful?

What the sources establish:

1. On the primary reference path (CUDA, Blackwell-class) activations ARE quantized as in 6.1/6.2; this is the path that
   corresponds to the training-time setting `qformat_act = fp8_e4m3, qdynamic_act = true, qscheme_act = BLOCK`
   (dynamic per-block scale, nothing stored). [A]
2. The fork itself contains unquantized-activation ("A16") execution paths for the same checkpoint: the emulation linear
   kernel dequantizes MXFP8 weights to BF16 once and runs a plain BF16 linear with unquantized inputs ("Retain the
   existing A16 fallback for W8A8 checkpoints", `kernels/linear/mxfp8/emulation.py:21-37, 53-87`); the wide-residual
   read falls back to plain BF16 normed reads off CUDA or in batch-invariant mode (`wide_residual.py:514-528`); on
   Hopper the ML5 online expert method is built with `activation_quant_key=None` (`mxfp4_routed_experts.py:400-404`;
   the packed Hopper path uses the generic `Mxfp4MoEMethod` with its default activation key, `:502-505`),
   and ML5 does not pass `qat_activation_key` to the expert factory (it is passed only by other model families), so no
   activation rounding is emulated there. [A]
3. (B) applies no activation quantization anywhere and is an independently working port. [B]

Conclusion:

- Skipping activation quantization (fp32 or bf16 activations, with weights on the FP8/FP4 grids of sections 4-5) is a
  legitimate, reference-sanctioned execution mode. It is NOT bit-identical to the primary reference path: every
  quantized GEMM input differs by FP8 rounding noise (4 significant bits per element, block-relative), and all
  inter-op activations in (A) are additionally rounded to BF16.
- The size of the resulting logit difference is not measured or stated anywhere in the sources (OQ #7). The model was
  evidently trained with activation fake-quant (params `qdynamic_act`, `moe.experts_fake_quant = "mxfp4"`), so the
  quantized path is the one closest to training; the unquantized path is "higher precision than training" rather than
  "wrong".
- Recommendation for the engine: implement 6.1 as an optional, exactly specified "emulate activation fake-quant" stage
  (a quantize-dequantize `x -> x_hat` on the rows listed in 6.2, cheap: one max-reduce per 32 floats plus a rounding),
  default it per the outcome of an A/B test on real prompts, and use it whenever logits are compared against the vLLM
  reference. Do not skip the WEIGHT rounding of section 5.2 in either mode.

---------------------------------------------------------------------------------------------------------------------

## 7. Dtypes: what is BF16, what is FP32, `unemb_logits_in_fp32`

### 7.1 On disk (evidence level: loader code/comments only; verify from headers)

| tensor class | on-disk dtype | evidence |
|---|---|---|
| routed expert `weight` / `weight_scale` | U8 / U8 | [A] asserts uint8 (`mxfp4_routed_experts.py:121-124`), [B] `conversion/base.py:1299-1300`; sample names |
| all other `*.weight` matrices (embeddings, unembedding, projections, conv kernels, router `gate`) | BF16 | [A] `mistral.py:502-505`, `model.py:916`; [B] `conversion/nemochonk.py:131` |
| `*.qscale_weight` | FP32 (power of two) | [A] `mistral.py:502-503`, `model.py:133-134, 916`; [B] `conversion/nemochonk.py:97-98` uses it as a float divisor |
| `router_biases` | FP32 | [A] `mistral.py:502-503` ("FP32 scales and router biases") |
| norm gains (`*_norm.weight`, `norm.weight`, `o_norm.weight`, LayerNorm weight/bias) | BF16 [GUESS: the A comment names only scales and router biases as FP32] | not stated |
| `*_logit` (read/write/retention), `decay.A_log`, `decay.dt_bias` | unknown (BF16 or FP32) | not stated; both loaders cast (OQ #3) |
| `*.qscale_act` | present or absent unknown; ignored | [A] `model.py:944-945`, test `:569-603` |

### 7.2 In memory in the reference (A), i.e. the precision the model is run at

- Model dtype BF16: embeddings, all linear weights that are not MXFP8/MXFP4, conv kernels, norm gains, the residual
  streams (`[T, 9216]` BF16, since `residual_in_fp32` is unset) and all inter-op activations.
- FP32 parameters: `read_logit`, `write_logit`, `retention_logit` (`wide_residual.py:439, 468-471`), `A_log`, `dt_bias`
  (`gdp.py:786-789`), `router_biases` (`moe.py:314-318`).
- FP32 computations on BF16 data: RMSNorm internals, stream mix/write arithmetic (result rounded back to BF16),
  `clamped_relu2`, GDP decay (`-exp(A_log) * softplus(decay + dt_bias)`), router logits (`gate`: BF16 operands,
  fp32 output, `moe.py:307-313`), sigmoid scores / top-k / routing weights (fp32), final logits (7.3).
- Read factors are rounded to BF16 before use (`sigmoid(read_logit)` cast to the stream dtype, `wide_residual.py:443-444`
  and `:193-196`); in the fused kernel write/retention factors stay fp32, in the unfused path they are cast to BF16
  (`wide_residual.py:476-479`). An fp32 engine that keeps these in fp32 deviates at the BF16-rounding level only.
- (B) converts logits to baked fp32 constants (`sigmoid`, `2*sigmoid`, `diag(1 - 0.1*sigmoid(-x))`) and forces the
  retention matrix to F32 (`conversion/nemochonk.py:160-179`).

### 7.3 `unemb_logits_in_fp32 = true`

[A] `mistral.py:636-637` -> `head_dtype = float32`; `vllm/model_executor/layers/logits_processor.py:140-182`:
the lm_head is excluded from quantization (`*lm_head`), so its weight is plain BF16; logits are computed as

```
h      = BF16( norm(final stream read-out) )            # [T, 3072], BF16
logits = h @ output.weight^T                             # BF16 operands, products accumulated and returned in fp32, [T, 262144]
```

(`torch.mm(flat, lm_head.weight.t(), out_dtype=float32)`; the fallback casts both operands to fp32 first - identical
values, since BF16 -> fp32 is exact). No bias, no soft-cap (`softmax_tanh_gating` unset), no logit scale.
An fp32 engine reproduces this by using the BF16 weight values and fp32 accumulation; the only extra step to match (A)
exactly is rounding `h` to BF16 before the matmul.

---------------------------------------------------------------------------------------------------------------------

## 8. Recommended load procedure (engine side, derived from sections 0-7)

```
entries = union of headers of all shards            # name -> (file, offset, dtype, shape)
block_of_slot = [...]                               # section 2.3
for name in entries:
    if name ends with ".qscale_act": skip
    if ".image_tokens_fake_quantizer" in name or name starts with a vision prefix: skip
    if name starts with "mtp_": route to MTP head (3.7); continue
    if name matches ^layers\.(\d+)\.(.+)$: key = (block_of_slot[N], rest); error if key already present
    else: global tensor (3.1); unknown global names -> warn, do not silently drop

gdp_fp8    = has_scales(("attention.wo_gate", "attention.w_beta", "attention.w_decay"))   # section 1.3; raises if mixed
latent_fp8 = has_scales(("routed_expert_down_proj", "routed_expert_up_proj"))            # trunk names; MTP: same on mtp_ names
mxfp8_served(X) :=  X is one of  DSA attention.{wq,wk,wv,wo}, attention.indexer.wq_b, ffn.ffn.{w1,w2},
                                 shared_experts.{w1,w2}, mtp_linear, mtp_layers.0.attention.{wq,wk,wv,wo},
                                 mtp_layers.0.attention.indexer.wq_b, mtp_layers.0.shared_experts.{w1,w2}
                    or (gdp_fp8    and X is GDP attention.{wq,wk,wv,wo_gate,wo})
                    or (latent_fp8 and X is routed_expert_{down,up}_proj)
                    # never: gate, w_decay, w_beta, *_conv1d, indexer.wk, indexer.weights_proj, output, tok_embeddings

for each linear prefix X with X.weight:
    if X is experts.{e}.{w1,w2}:                                    MXFP4 expert, section 4; require U8 weight + U8 weight_scale,
                                                                    shape checks 4.1; drop stray qscale_weight / qscale_act
    elif mxfp8_served(X):                                           require a scale (else error, as A); W_eff per 5.2
    else:                                                           plain BF16 weight (ignore stray scale; log it)
validate: every shape in section 3; scale shape == [out, in/32]; FP32 scales are exact powers of two;
          parameter total == 95.19 B for the trunk (3.8).
```

---------------------------------------------------------------------------------------------------------------------

## 9. (A) vs (B) differences relevant to this section

| topic | (A) vLLM fork | (B) llama.cpp pr35025 | which to follow |
|---|---|---|---|
| activation quantization | MXFP8 dynamic on every MXFP8-linear input and expert input (primary path) | none | A is the reference; B = the "A16" mode A also has (6.3) |
| FP8 weight rounding scope | only MXFP8-served layers; stray scales on BF16-served layers ignored; GDP / latent projections excluded when their scales are absent | every tensor with `.qscale_weight` | A; identical unless one of the three cases listed in 5.2 occurs |
| E4M3 codec | relies on torch `float8_e4m3fn` (format and cast rounding not spelled out) | explicit decode + RNE saturating encode in `ggml/src/ggml-impl.h:612-668` | B's code is the readable reference for 5.3 |
| MXFP4 block scale when quantizing | amax first rounded to a power of two (bump at mantissa >= 1.75), then exponent - 2 | plain `floor(log2(amax)) - 2` | irrelevant for decoding the packed checkpoint (4.6) |
| expert storage | checkpoint bytes used as is, scales re-tiled for the kernel | repacked to `block_mxfp4` (scale byte + 16 code bytes, doubled values / halved scale) | same values |
| GDP row order | head-major as on disk | re-ordered to householder-major at conversion | either; on-disk is head-major |
| stacked modules | wq+wk+wv+wo_gate, w_decay+w_beta, q/k/v conv, wq+wk+wv, indexer wk+weights_proj | only the conv kernel is concatenated | implementation detail |
| stream logits | fp32 parameters, sigmoid at run time (read factor rounded to BF16) | baked fp32 constants | A |
| shard index | `consolidated.safetensors.index.json` `weight_map` selects shard files | ignored; all `consolidated*.safetensors` opened | either |
| sharing | per-slot list -> F/S/D per block | assumes every `*` block owns an indexer | A (Nano: equivalent) |
| final logits | BF16 operands, fp32 accumulation | GGUF tensor type dependent | A |

Both read the same released checkpoint; none of the differences implies a different on-disk layout.

---------------------------------------------------------------------------------------------------------------------

## OPEN QUESTIONS

1. **Contents of the `E` slot indices.** Under which index (`p` = mixer slot or `p+1` = `E` slot) do `ffn_norm.weight`
   and `ffn_connection.{reader.read_logit, writer.write_logit, writer.discount.retention_logit}` of an MoE block live,
   and is `layers.{p+1}.*` otherwise empty? Checked: A `model.py:234-303` and B `conversion/nemochonk.py:116-130` both
   collapse slot -> block before looking at the sub-name; the fork test (`test_mistral_large5.py:276-335`) lists only
   mixer and MoE names for the fused type. Mitigation: merge per block (2.2); resolve by listing the real header.
2. **Which trunk linears actually have `qscale_weight` in the released Nano checkpoint.** Specifically GDP
   `wq/wk/wv/wo_gate/wo` (and the never-quantized `w_beta/w_decay`, whose scales decide the GDP family in
   `fp8_scales.py`) and `routed_expert_down_proj/up_proj` (trunk and MTP). `fp8_scales.py`'s docstring says ML5
   checkpoints omit them (-> BF16, no weight rounding, no activation quantization for those layers), but that is a
   statement about the family, not verified for this file. Determines the "condition" column of 6.2 and the rounding
   scope of 5.2. Resolve from headers. What the code does pin down: the GDP decision is taken on `wo_gate`, `w_beta`,
   `w_decay` only, all-or-none across all 32 GDP slots (mixed -> load error); the latent decision on down/up proj,
   all-or-none across all 28 MoE blocks (`fp8_scales.py:159-198`). Indirect evidence for "unscaled": the fork test's
   Nano-style name list has `layers.0.attention.wq.weight` without a scale (`test_mistral_large5.py:1003-1017`), and the
   sample names of the released checkpoint show scales only for DSA / dense FFN / shared expert / MTP tensors.
3. **Real on-disk dtypes** of `qscale_weight` (FP32 per comments vs U8), of the bare parameters (`*_logit`, `A_log`,
   `dt_bias`), of norm gains, and whether `qscale_act` tensors exist at all. Checked: only loader comments/docstrings
   (A `mistral.py:502-503`, `model.py:916`) - the checkpoint is not available locally.
4. **Exact `dsa.sharing` value and JSON type** in the released params.json (array of 72 strings vs one comma-joined
   string; "full" exactly at the 8 `*` positions?). Checked: A `mistral.py:618-634` (expects a string), fork Nano test
   fixture (builds `"full"` at `*`, `"off"` elsewhere), B (requires an indexer on every `*` block).
5. **Activation quantization inside the routed-expert kernel between GEMM 1 and GEMM 2** (and the accumulation precision
   / output rounding of the "w4a8" kernel). The kernel body lives in the external FlashInfer package
   (`flashinfer.fused_moe.cute_dsl_fused_moe`), not in the fork. Checked: `flashinfer_cutedsl_mxfp4_moe.py` (call site
   only), analogous source-visible backends `lut_b_moe.py`, `marlin_moe.py`.
6. **Are the stored BF16 trunk weights already on their FP8 grid?** If not, 5.2 changes them (as the reference does);
   if yes, 5.2 is a no-op. Either way applying 5.2 is correct. Not determinable without the data.
7. **Magnitude of the logit / text difference between quantized-activation and fp32-activation execution.** Not stated
   or tested in either repo (searched for comparisons around `emulation.py`, `wide_residual.py`,
   `test_mistral_large5.py`). Needs an empirical A/B once the engine runs.
8. **MTP head name details**: whether `mtp_layers.0.*` contains any `*_connection.*` / `shortcut_moe_reader.*` logits
   (not expected for a single-stream head), and whether the MTP latent projections have scales (see #2). Checked:
   A `mtp.py:52-79, 133-156`, B `nemochonk.cpp:98-107, 163-167`.
9. **Rounding mode of the torch float -> float8_e4m3fn cast** used by A's weight quantizer (and by the generic
   activation quantizer, plus the un-annotated Triton cast at `mxfp8_utils.py:177-181`) is assumed
   round-to-nearest-even. It matches B's explicit implementations (`conversion/nemochonk.py:95-100` with `torch.round`,
   `ggml/src/ggml-impl.h:630-668` ties-to-even, saturating) and A's explicit "rtne" in the fused Triton read kernel
   (`wide_residual.py:99`); it is not stated in the fork for the torch cast. For weights it is irrelevant if #6 is
   "already on grid"; for activations it only matters for bit-exact comparison against the reference.
10. **`consolidated.safetensors.index.json` extra members**: only `weight_map` is read by A; any other keys (e.g. a
    `metadata` block) are unknown and unused.
11. **Shape of the GDP conv kernels on disk** (`[C, 4]` expected from A's parameter shape and B's GGUF declaration; no
    fixture with a real shape in either repo). Check `len(shape)`; see 3.3.
12. **Accumulation precision / output rounding of the external MXFP8 GEMM** (`mm_mxfp8`, FlashInfer CUTLASS) used for
    every MXFP8 linear on the reference path: only the call site is in the fork (`kernels/linear/mxfp8/flashinfer.py:143-150`,
    output dtype BF16). An fp32-accumulating engine followed by BF16 rounding is the natural emulation; bit-exactness
    with the reference GEMM cannot be established from the sources.

---------------------------------------------------------------------------------------------------------------------

## VERIFICATION LOG

Adversarial re-read of this section against the sources (both repos read-only; nothing from them was executed). Every
equation, shape, constant and citation was re-derived from the files named; the 72-row table of 2.3 was regenerated
from the pattern string by an independent script and compared row by row (0 mismatches; counts 32 M / 28 E / 8 * / 4 -,
40 blocks, DSA blocks {3,7,12,17,22,27,32,36}, FFN-less blocks {2,6,11,16,21,26,31,35}, dense {0,1,38,39}).

### Changed (real errors or statements the code contradicts)

1. **5.3 tag.** The E4M3 format was tagged [GUESS, "not spelled out in either repo"]. It IS spelled out in (B):
   decoder `ggml/src/ggml-impl.h:612-628`, RNE saturating encoder `:630-668`. Tag changed to [B]; 5.2, OQ #9 and the
   table in 9 now cite it.
2. **5.1 "alternative encodings".** The claim that (A) accepts a U8 E8M0 scale "in `X.qscale_weight` or
   `X.weight_scale`" interchangeably was wrong. Replaced by a table of what `prepare_ml5_weights` does
   (`model.py:943-977, 1023-1031`): U8 `qscale_weight` is correct only when the BF16 weight arrives first; scale-first
   goes through `mxfp8_scale_exponents` (`.float()` on bytes) and fails; a `weight_scale` leaf is never paired with a
   BF16 weight (load error); `u8 << 23` gives 0.0 for u8 = 0.
3. **5.2 A-vs-B difference.** "They differ only in the corner case GDP wq/wk/wv/wo scaled but wo_gate/w_beta/w_decay not"
   was wrong: if GDP is MXFP8-served, `w_beta`/`w_decay` must carry scales (`fp8_scales.py:175-198`) and are then
   rounded by B but not by A; stray scales on other BF16 linears also differ. Now three cases; table in 9 updated.
   Also corrected the claim that a stray scale on `output` is "ignored" by the BF16-linear branch (lm_head is not a
   `LinearBase`, `model.py:1059`).
4. **4.6 MXFP4 quantizer.** `floor(log2(amax)) - 2` omitted the amax rounding step
   `(bits + 0x200000) & 0x7F800000` (`mxfp4_utils.py:329-331`): the exponent is one higher when the amax mantissa is
   >= 1.75. Rewritten; labelled as the fork's ONLINE quantizer (provenance of the released packed bytes unknown);
   B's plain `floor - 2` reference (`ggml/src/ggml-quants.c:365`) noted as different.
5. **6.1 activation quantizer.** The single formula showed a +-448 clamp and an "e == 0 -> q = 0" rule for all paths.
   Only the fused read kernel has them (`wide_residual.py:93-96`); the generic torch/Triton paths have neither and
   clamp amax to FLT_MIN instead (`mxfp8_utils.py:62-71, 161-171`). The fused kernel's bit trick was also
   mis-summarised ("+1 if the mantissa is non-zero"): the actual condition is
   `(mant != 0) and (exp != 0 or mant > 0x400000)` on `amax * (1/448)` (`wide_residual.py:88-92`). Replaced by a
   per-implementation table and an exact integer form of the exponent (tagged [GUESS: derivation]).
6. **3.4 attribution.** `layers.12.attention.wq.qscale_weight` was labelled a released-checkpoint "sample"; it is a
   fork test name (`tests/models/mistral/test_mistral_large5.py:1008`). The released samples only show the MTP analogue.
7. **3.3 conv kernel shape.** "both loaders treat it as 2-D" overstated B: the converter code would also tolerate
   `[C, 1, 4]`; the 2-D evidence is A's parameter shape (`gdp.py:777-785`) and B's GGUF declaration
   (`nemochonk.cpp:121`). Re-tagged, added OQ #11.
8. **3.8.** MTP head size 3.28 B -> 3.30 B (3.221 B experts + 31.5 M + 28.7 M + 18.9 M); exact per-unit counts added.

### Added (missing pieces)

- 1.1: the released params.json states the context as `max_seq_len` and has no `max_position_embeddings`
  (`mistral.py:507-513`, test `:911-919`).
- 1.3: the exact `_has_fp8_weight_scales` rule as pseudocode, its three consequences, the skip condition
  (`fp8_scales.py:57-61`), and the fork-test evidence that Nano GDP slots are unscaled (`test_mistral_large5.py:1003-1017`).
- 3.2: the full set of connection-logit spellings (A)'s regex accepts (`<branch>_reader.` form, `shortcut_moe_connection.`).
- 5.1: (B) evidence that `qscale_weight` is a float divisor; CPU-only validation of scales in (A) (`model.py:137-149`).
- 6.2: the Blackwell MXFP8 linear kernel call site (`kernels/linear/mxfp8/flashinfer.py:95-97, 129-150`).
- 8: explicit `mxfp8_served(X)` predicate driven by the family rule instead of "a scale exists".
- OPEN QUESTIONS #11 (conv shape) and #12 (precision of the external MXFP8 GEMM); #2 and #9 extended.

### Confirmed unchanged (re-derived from source, no discrepancy found)

- 0: safetensors header layout (`gguf-py/gguf/utility.py:301-334`); index semantics in A
  (`default_loader.py:201-204`, `weight_utils.py:554-578`) and B ignoring it for Mistral format (`conversion/base.py:250-283`).
- 1: remap chain and call order; every table value in 1.1-1.3; hard requirements; `first_k_dense_replace = 3`; GDP
  sizes 3072 / 9216 / 4608 / 1536 / 16896; MoE values incl. `scoring_func = sigmoid`; DSA defaults
  (`fp8_indexer` default true, `fp8_kv_cache` default false, floors `or 0.0`); `sharing.split(",")` per pattern SYMBOL
  then filtered to mixer positions, `full/shared/off -> F/S/D`, null -> F at `*` (`mistral.py:618-634`, test `:359-378`);
  `head_dtype`; dtype forcing float32 -> bfloat16; quant config (`exclude_modules`, indexer `wq_b` quantizable for
  Nano); `drop_trunk_quantization_without_scales`; MTP config.
- 2: `layers.N` = pattern-symbol index; block = mixer + optional FFN symbol; both loaders collapse slot -> block before
  looking at the sub-name (`model.py:291-301`, `conversion/nemochonk.py:117-130`); MoE tensors under the mixer slot index
  (fork test names at slot 5; released sample names at slot 12); the unknown about `ffn_norm` / `ffn_connection` of MoE
  blocks stays (OQ #1).
- 3: all shapes and `(out, in)` orientation against A module constructors and B's reversed ggml shapes
  (`nemochonk.cpp:85-176`); no transposes in either loader; stacking order `wq, wk, wv, wo_gate` / `w_decay, w_beta` /
  `q, k, v` conv / `wq, wk, wv` / `indexer.wk, weights_proj` (`model.py:1165-1191`); head-major row order of GDP
  `wk / wv / w_beta` (A views `gdp.py:952-964`; B's `_reorder_updates`); bare parameter names; indexer LayerNorms with
  bias, eps 1e-6; `o_norm` group 64, eps 1e-5; MTP names and `cat(embedding, hidden)` column order; expert tensors
  U8 `[4096, 384]` + `[4096, 24]`, `[768, 2048]` + `[768, 128]`; trunk total 95.19 B and active 6.75 B arithmetic.
- 4: even element in the LOW nibble (`mxfp4_utils.py:259-264`, `conversion/base.py:1284-1349`); E2M1 table; E8M0 bias
  127 (`reference_mxfp4.py:31`, `flashinfer_cutedsl_mxfp4_moe.py:166`, `ggml-impl.h:494-528`); blocks of 32 along the
  input (last) axis; dequant formula; B's repacked layout and doubled `kvalues` with halved scale.
- 5: on-disk pairing BF16 weight + FP32 power-of-two `qscale_weight [out, in/32]`; exponent extraction
  `(bits >> 23) & 0xFF`; quantize = divide, clamp to +-448, cast (`model.py:152-181`); idempotence; B's `_fp8_round`
  equals a saturating RNE E4M3 quantize-dequantize; target-without-scale is a load error; stray scales on BF16 linears
  ignored (`model.py:988-1019`, test `:569-603`).
- 6: which reads are pre-quantized (`model.py:415-445, 558-568`); order inside the fused read kernel (mix -> BF16 ->
  RMSNorm in fp32 -> BF16 -> quantize, `wide_residual.py:76-101`); non-MXFP8 consumers get the unquantized value; expert
  kernel requires fp8 input (`flashinfer_cutedsl_mxfp4_moe.py:328-337`); `lut_b_moe.py:221, 241` and
  `marlin_moe.py:572, 648-660` as cited; ML5 does not pass `qat_activation_key` (only `ergo` / `minimax_m3` do);
  A16 fallbacks (`emulation.py`, `wide_residual.py:514-528`, `mxfp4_routed_experts.py:400-404`); B has no activation
  quantization.
- 7: fp32 parameters (`wide_residual.py:439, 468-471`, `gdp.py:786-791`, `moe.py:314-318`); read factor cast to the
  stream dtype, write / retention cast in the unfused path (`wide_residual.py:443-444, 476-479`); logits via
  `torch.mm(..., out_dtype=float32)` on BF16 operands (`logits_processor.py:140-182`).

### Not verifiable from the sources (unchanged status)

Everything that needs the real safetensors headers or params.json: OQ #1 (contents of `E` slot indices), #2 (which
linears carry scales), #3 (on-disk dtypes), #4 (JSON type of `dsa.sharing`), #6, #8, #11; and everything that lives in
the external FlashInfer package: OQ #5 (re-quantization between expert GEMM 1 and 2), #12.
