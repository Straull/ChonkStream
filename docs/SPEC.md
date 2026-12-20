# Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview): text-decode specification

Scope: autoregressive TEXT decoding (prompt prefill + one-token steps with recurrent state and caches).
Vision is out of scope. MTP is specified as far as the sources allow; it is optional for correct output.

This document is a synthesis of 7 model-written reading reports plus 3 model-written gap-resolution reports
(revision 2; see section 11 for what changed). The gap round read the checkpoint's `params.json` and the first
~40k characters of `consolidated.safetensors.index.json`. No safetensors header and no `tekken.json` was read,
so no on-disk dtype is verified. Section 10 lists what is still unknown.

---

## 0. Confidence legend and sources

### 0.1 Tags

| Tag | Meaning |
|---|---|
| **[C3]** | A report read the code doing this in the Mistral vLLM fork (reference). Also used, with the source named (`P` or `I`), for a value or tensor name read directly in the checkpoint's own first-party files. |
| **[C2]** | Read in a third-party port (llama.cpp PR, mlx-lm PR, Splash PR, mistral-common), or agreed by two independent ports. |
| **[C1]** | Inferred (by a report or by the spec editor). Treat as a hypothesis. |

Suffixes: `[C3+]` = reference read and at least one port agrees. `[C1-std]` = standard format definition, not read in any source.
A tag on a code block header applies to every line in the block unless a line carries its own tag.

Rules applied when merging reports: a statement a report marked as read outranks one it marked as inferred; an
inference is never promoted by repetition; "read absence" (a key is not consumed by the code that was read) is
tagged at the level of that code but says nothing about unread code. `[C3: I]` covers only names that were seen;
the index was read partially, so "no such tensor" statements from it are [C1]. Some sightings attributed to I
(names at high layer indices, `mtp_linear.qscale_weight`) may stem from the fetch tool's summary of the unread
remainder rather than from verbatim text. They are kept because the fork's naming code and the ports' loaders
agree with them, but the loader must assert every one of them.

### 0.2 Sources (as named by the reports; URLs were read by the reports, not by the editor)

Reference (vLLM fork), repo `https://github.com/mistral/Mistral5-NemoChonk-Preview`, branch `main`, tree sha `16916ca8d880553d3fa46e40715654c1b6d2f2c3`.
Raw prefix `https://raw.githubusercontent.com/mistral/Mistral5-NemoChonk-Preview/main/`:

| ID | Path | Status |
|---|---|---|
| V-model | `vllm/models/mistral/mistral_large5/nvidia/model.py` | read (gap round: first ~39.8k of 52k chars verbatim; the tail only via tool summary, not used) |
| V-pattern | `vllm/models/mistral/common/layer_pattern.py` | read |
| V-wide | `vllm/models/mistral/mistral_large5/nvidia/wide_residual.py` | read |
| V-gdp | `.../nvidia/gdp.py` (gap round: first ~39.8k of 66k chars verbatim), `gdp_log_decay.py`, `gdp_decode_triton.py` (PR #15 diff) | read / partial |
| V-mtp | `.../nvidia/mtp.py` | read (gap round) |
| V-cfg | `vllm/transformers_utils/configs/mistral.py` (`adapt_config_dict`, `_remap_general_mistral_args`, `_remap_mistral_large5_args`) | read (gap round) |
| V-fmoe | `vllm/model_executor/layers/fused_moe/post_expert_norm.py`, `routed_experts.py` (partial), `experts/ocp_mx_routed_dequant.py`; `experts/flashinfer_cutedsl_moe.py` (NVFP4, not this checkpoint's format) | read / partial (gap round) |
| V-fla | `vllm/third_party/flash_linear_attention/ops/fused_recurrent.py` | read |
| V-mqa | `.../nvidia/sparse_mqa.py`, `sparse_mqa_triton.py`, `sparse_mqa_fp8_cache.py` | read |
| V-idx | `.../nvidia/indexer.py`; `vllm/model_executor/layers/sparse_attn_indexer.py` (first ~40k of 78k chars) | read / partial |
| V-moe | `.../nvidia/moe.py`, `mlp.py` | read |
| V-mxfp4 | `.../nvidia/mxfp4_routed_experts.py`; `vllm/model_executor/layers/quantization/utils/mxfp4_utils.py` | read |
| V-fp8 | `.../nvidia/fp8_scales.py`; `prepare_ml5_weights`, `quantize_weight_to_mxfp8` in model.py | read |
| V-norm | `vllm/model_executor/layers/layernorm.py`, `logits_processor.py` | read |
| V-readme | `README.md` | read |
| not read | `gdp_decode_prep.py`, `flashinfer_cutedsl_mxfp4_moe.py`, `cute_dsl_moe.py`, FLA `ops/chunk.py`, DeepGEMM MQA-logits kernel (`fp8_fp4_mqa_logits`), `csrc/attention/dsa/*`, the second half of `sparse_attn_indexer.py`, the ModelOpt MXFP8 linear (in-linear activation quantization), the caller of `post_expert_norm.py`, the MTP proposer / verify code, the `--load-format mistral` loader | |

Gap-round fetch notes: one gap report got HTTP 404 for `gdp.py` and `sparse_mqa*.py` because it requested them
without the `vllm/models/mistral/` prefix; those 404s do not contradict the earlier reads of V-gdp and V-mqa, but
V-mqa was NOT re-read in the gap round. V-mxfp4 and `gdp_log_decay.py` were likewise not re-read.

Third-party:

| ID | Source | Status |
|---|---|---|
| L1 | llama.cpp PR #35028 `https://github.com/ggml-org/llama.cpp/pull/35028` at `14e7c7adc73efa66de842a1f89802fa03d6c34a6`: `src/models/nemochonk.cpp`, `src/models/delta-net-base.cpp`, `conversion/nemochonk.py`, `conversion/base.py` (partial), `src/llama-graph.cpp` (partial) | read / partial |
| L2 | llama.cpp PR #35025 `https://github.com/ggml-org/llama.cpp/pull/35025` at `ea376968dc58bfe2b75dfb53be22d14506896392` (draft; DSA, MTP, replay, chat template `models/templates/mistralai-NemoChonk-Nano-95B-A7B-Preview.jinja`, `common/speculative.cpp` partial) | read / partial |
| X | mlx-lm PR #2203 `https://github.com/ml-explore/mlx-lm/pull/2203` at `2c56535e8779e7258127d7ea384af87b9e3cdc21`: `mlx_lm/models/nemochonk/{config,checkpoint,layers,model}.py`, `mlx_lm/layers/recurrent.py` | read |
| S | Splash PR #1312, repo `incoai/splash` at `2951d502893547ccc636bbed07300340bfe74809`: `runtime/model/NemoChonk.mm`, `runtime/metal/kernels/shared/latent_experts.metal`, `server/tekken.py`, `dev/tests/engine/delta_product_metal_test.mm` | read |
| T | mistral-common `main`: `src/mistral_common/tokens/tokenizers/{tekken,instruct,base,model_settings_builder}.py`, `protocol/instruct/request.py`, `tests/data/chat_templates/v15_reasoning_effort_image_think.jinja` | read |
| H | Model card `https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview` | read |

Checkpoint files (first-party, `https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/resolve/main/`):

| ID | File | Status |
|---|---|---|
| P | `params.json` | read (gap round) |
| I | `consolidated.safetensors.index.json` | PARTIAL: first ~39.8k of 5.17M chars verbatim (metadata `total_size` = 63,283,851,710 B and part of the weight map); the rest only via tool summary |
| - | `tekken.json` | NOT read (HTTP 302 to a signed CDN URL the fetch tool could not follow) |
| - | safetensors headers | NOT read (no byte-range reads available) |
| - | `chat_template.jinja` | does not exist in the repo (file list: README, LICENSE, 4 shards, index, params.json, tekken.json) |

Unread ggml kernels (L1/L2): `ggml_gated_delta_net_ext`, `ggml_lightning_indexer`, `ggml_ssm_conv`, `ggml_top_k` tie handling, `build_top_k_mask`, `build_recurrent_attn`. Unread Splash: `runtime/ops/{HybridText,DeltaProduct,SparseSelect}.cpp`, `delta_product.metal`, `block_indexer.metal`. Unread MLX: `mlx_lm/layers/attention.py::head_sum`.

---

## 1. Hyperparameters and derived sizes

### 1.1 From params.json (given)

| Name | Value | Used for |
|---|---|---|
| dim `H` | 3072 | hidden width of one stream |
| n_layers | 72 | number of SUBLAYER symbols, not blocks |
| hybrid_layer_pattern | `M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-` | 32 `M`, 8 `*`, 28 `E`, 4 `-` |
| n_heads / head_dim / n_kv_heads | 16 / 256 / 1 | `*` attention (MQA) |
| hidden_dim | 12288 | dense `-` FFN width |
| norm_eps | 1e-5 | every RMSNorm: mapped to `rms_norm_eps` [C3: V-cfg generic remap; C2: X config] |
| rope_theta, nope | 10000, "nope" | NO positional encoding in the text path. `nope` is validated and discarded, `rope_theta` is never consumed by the ML5 remap [C3: V-cfg, read absence]; main attention has no RoPE [C3+]; X and S apply none anywhere [C2]. Indexer caveat in 5.3. |
| vocab_size | 262144 | |
| tied_embeddings | false | `output.weight` is separate from `tok_embeddings.weight` |
| gdp | n_qk_heads=24, n_v_heads=24, qk_head_dim=128, v_head_dim=64, conv_kernel_size=4, num_householder=3, decay softplus, lower_bound=null, output_gate="mamba2" | `M` |
| dsa | topk=2048, n_heads=4, head_dim=128, rope_head_dim=0, norm_eps=1e-6 (mapped to `indexer_norm_eps` [C3: V-cfg]), fp8_indexer=true, fp8_kv_cache=true, match_nope=true, sharing = 72 comma-separated entries, `full` at symbols 5, 12, 21, 30, 39, 48, 57, 64 and `off` elsewhere [C3: P] | `*` indexer (5.5) |
| moe | num_experts=512, num_experts_per_tok=10, routed_scale=3.16, expert_hidden_dim=4096, expert_latent_dim=768, num_shared_experts=1, renorm NORMALIZED_SIGMOID, use_load_balancing_bias=true, router_bias_space="score" | `E` |
| ffn_type, clamp | squared_relu, squared_relu_tanh_clamp_scale=16.0 | all FFNs and experts; mapped to `hidden_act="clamped_relu2"`, `activation_tanh_clamp_scale=16.0` [C3: V-cfg] |
| wide_residual | num_residuals=3, wide_embedding=false, retention.max_forget=0.1 | streams; `max_forget` mapped to `wide_residual_max_forget` [C3: V-cfg] |
| unemb_logits_in_fp32 | true | mapped to `head_dtype="float32"` [C3: V-cfg]; section 8.1 |
| softmax_tanh_gating | null | not consumed by the ML5 remap [C3: P, V-cfg read absence]; no logit soft cap (8.1) |
| quantization | weights fp8_e4m3 BLOCK [1 x 32], ue8m0 scales; activations fp8_e4m3 dynamic BLOCK; PackMxfp4RoutedExperts=true | section 2; the fork maps this checkpoint to its ModelOpt `MXFP8` config with `packed_mxfp4_routed_experts=True` [C3: V-cfg] |
| mtp | n_layers=1, depth=3, is_moe, shortcut_moe, norm_strategy="megatron", target_activation_layers="-1", own dsa with fp8_kv_cache=false | section 8 |

Config conversion facts [C3: V-cfg]: `num_hidden_layers` is reset to the number of blocks (40); `max_position_embeddings` = max(params value, `max_seq_len`).
`residual_in_fp32` is NOT a key of `params.json` [C3: P]; the fork default is false [C3: V-model].

Not used at inference [C3: not referenced in read code]: `write_init_scale=0.01`, `retention.init=0.999` (training init; not read by the config remap), `residual.residual_discount=null`.

Flags, resolved in the gap round:

| Flag | Value | Effect |
|---|---|---|
| `moe.shortcut_moe_pos1` | true | Validation only: the fork raises unless true, then drops it [C3: V-cfg]; Splash requires it [C2]. It names the behaviour already in 3.3: the routed path reads the streams BEFORE the mixer write. |
| `moe.expert_latent_rms_norm` | true | Validation only; the latent RMSNorm of section 6 is always applied. [C3: V-cfg] |
| `dsa.match_nope` | true | Consumed only by a different model family's alias path; the ML5 remap does not read it; Splash does not check it. No effect. [C3: V-cfg read absence] |
| `mtp.norm_strategy` | "megatron" | Apply `mtp_norm_e` and `mtp_norm_h` before the concat; `"eagle"` would skip both. [C3: V-mtp] |
| `quantization.quantize_kv_a` | false | Not referenced in any file read. No effect assumed. [C1] |
| `wide_residual.wide_embedding` | false | Not read by V-cfg or Splash; assumed to mean "the embedding table is not wider than `H`"; consistent with 3.3 (one row copied to 3 streams). [C1] |
| `mtp.target_activation_layers` | "-1" | Not found in V-mtp. Assumed: the MTP head consumes the trunk's final normed hidden `hN`. [C1] |

### 1.2 Derived

```
S (streams)          = 3
blocks               = 40   (one per mixer symbol: 32 GDP + 8 MQA)                      [C3+]
FFN-bearing blocks   = 32   (28 MoE + 4 dense); 8 mixer-only blocks                     [C3+]
GDP: q_dim  = 24*128     = 3072
     k_dim  = 24*3*128   = 9216
     v_dim  = 24*3*64    = 4608
     conv_dim            = 16896      (q|k|v)
     gate/out dim        = 24*64 = 1536
     beta 24*3 = 72, decay 24
MQA: q 16*256 = 4096, k 256, v 256, scale 256^-0.5 = 0.0625
IDX: q 4*128 = 512, k 128, head weights 4, weights_scale = (128*4)^-0.5 = 0.04419417
MoE: latent 768, expert hidden 4096, shared-expert hidden 4096*1 = 4096
```

### 1.3 Block table (verified by script from the pattern string) [C3+ for the rule]

Rule: scan the pattern; each `M` or `*` opens a new block; a following `-` or `E` is that block's FFN (regex `[M*][-E]?`).
`sym` = 0-based symbol index of the mixer; `ffn_sym` = symbol index of the FFN symbol.

| blk | kind | sym | ffn_sym | | blk | kind | sym | ffn_sym |
|---|---|---|---|---|---|---|---|---|
| 0 | M- | 0 | 1 | | 20 | ME | 36 | 37 |
| 1 | M- | 2 | 3 | | 21 | M | 38 | none |
| 2 | M | 4 | none | | 22 | *E | 39 | 40 |
| 3 | *E | 5 | 6 | | 23 | ME | 41 | 42 |
| 4 | ME | 7 | 8 | | 24 | ME | 43 | 44 |
| 5 | ME | 9 | 10 | | 25 | ME | 45 | 46 |
| 6 | M | 11 | none | | 26 | M | 47 | none |
| 7 | *E | 12 | 13 | | 27 | *E | 48 | 49 |
| 8 | ME | 14 | 15 | | 28 | ME | 50 | 51 |
| 9 | ME | 16 | 17 | | 29 | ME | 52 | 53 |
| 10 | ME | 18 | 19 | | 30 | ME | 54 | 55 |
| 11 | M | 20 | none | | 31 | M | 56 | none |
| 12 | *E | 21 | 22 | | 32 | *E | 57 | 58 |
| 13 | ME | 23 | 24 | | 33 | ME | 59 | 60 |
| 14 | ME | 25 | 26 | | 34 | ME | 61 | 62 |
| 15 | ME | 27 | 28 | | 35 | M | 63 | none |
| 16 | M | 29 | none | | 36 | *E | 64 | 65 |
| 17 | *E | 30 | 31 | | 37 | ME | 66 | 67 |
| 18 | ME | 32 | 33 | | 38 | M- | 68 | 69 |
| 19 | ME | 34 | 35 | | 39 | M- | 70 | 71 |

`*` blocks: 3, 7, 12, 17, 22, 27, 32, 36 (mixer symbols 5, 12, 21, 30, 39, 48, 57, 64). Every `*` block is preceded by a mixer-only `M` block.
These are exactly the positions where `dsa.sharing` says `full` [C3: P]. Dense `-` symbols: 1, 3, 69, 71.

### 1.4 Per-sequence state sizes

| Layer kind | State | Size |
|---|---|---|
| GDP (x32) | matrix state `S` | 24 x 64 x 128 fp32 = 786,432 B per layer (25.2 MB total); fork `state_shape` / `state_dtype="float32"` [C3] |
| GDP (x32) | conv window | 3 x 16896 values (bf16: 101,376 B per layer); the fork allocates `kernel - 1 + num_spec` columns [C3] |
| MQA (x8) | K, V per token | 256 + 256 values (bf16 1024 B, or FP8 row 528 B) |
| MQA indexer | key per token | 128 values (FP8 row 132 B, or bf16 256 B) |

---

## 2. Checkpoint format

Files: `params.json`, `tekken.json`, `consolidated-0000{1..4}-of-00004.safetensors`, `consolidated.safetensors.index.json`.
ALWAYS take shape and dtype from the safetensors header and assert against the tables below. Expected dtypes below are [C2] (Splash loader asserts) unless stated. No report read a safetensors header, so every on-disk dtype in this section is unverified (section 10, item 1).

### 2.1 Layer-index mapping

Resolved in the gap round: names and index convention are confirmed against the checkpoint index.

- `layers.N.<rest>`: `N` is a 0-based SYMBOL index into the 72-char pattern. [C3]
- Reference rule: `block = blocks_of_sublayers(pattern)[N]` = (number of mixer symbols in positions 0..N) - 1. A mixer opens a block; an FFN symbol belongs to the preceding mixer. [C3: V-pattern]
- Consequence: an `E` at symbol `p` shares its block with the mixer at `p-1`, so either index resolves to the same block. [C3]
- Convention in the checkpoint [C3+: names seen in I at the expected indices; fork `_map_ml5_layer_subname`; X `checkpoint.py::sanitize` (`raw_to_block`); S `Loader`]:
  - mixer at symbol `m`: all `attention*` tensors under `layers.m`.
  - dense `-` at symbol `p`: `ffn_norm`, `ffn_connection.*`, `ffn.ffn.*` under `layers.p` (its own index). Seen: indices 1, 3, 69, 71.
  - MoE `E` at symbol `p`: EVERYTHING (ffn_norm, ffn_connection, shortcut reader and norm, gate, router_biases, routed_expert_*, shared_experts, experts) under `layers.(p-1)`, the mixer's index. There is no `layers.p` entry. Seen: router/shared tensors at 5, 7, 9, 12, 14, 16, 18, 21, 23, 25, 27, 30, ... (the visible part of I). 44 of the 72 indices carry tensors [C1: follows from the rule; the full index was not read].
- This is a naming convention only; there is no arithmetic offset in the forward pass. The "p-1" offset is the checkpoint convention, not a bug. [C3]
- Loader recommendation: map `layers.N.` to `block = blocks_of_sublayers[N]`, then dispatch on the sub-name. This is robust to either convention. [C3 rule]

### 2.2 Tensor inventory (text trunk)

Shapes are `[out, in]` (row = output). `b` = block, `m` = mixer symbol, `f` = index holding the FFN tensors (see 2.1).

Global:

| Name | Shape | Expected dtype | Role |
|---|---|---|---|
| `tok_embeddings.weight` | [262144, 3072] | BF16 | embedding, no scaling [C3] |
| `output.weight` | [262144, 3072] | BF16 | unembedding (untied) |
| `norm.weight` | [3072] | BF16 | final RMSNorm |
| `wide_residual_readout.read_logit` | [3] | BF16 (use as fp32) | final stream read |

Every mixer symbol `m`:

| Name | Shape | Role |
|---|---|---|
| `layers.m.attention_norm.weight` | [3072] | RMSNorm of mixer input |
| `layers.m.attention_connection.reader.read_logit` | [3] | |
| `layers.m.attention_connection.writer.write_logit` | [3] | |
| `layers.m.attention_connection.writer.discount.retention_logit` | [3] | this spelling (with `discount.`) is the one in the checkpoint [C3: I, seen for `layers.0.attention_connection` and `layers.1.ffn_connection`]; also accept `writer.retention_logit` (fork regex accepts both) [C3] |

GDP (`M`) mixer at `m`:

| Name | Shape | Notes |
|---|---|---|
| `layers.m.attention.wq.weight` | [3072, 3072] | rows `h*128+d` |
| `layers.m.attention.wk.weight` | [9216, 3072] | rows HEAD-MAJOR `h*384 + r*128 + d` [C3+] |
| `layers.m.attention.wv.weight` | [4608, 3072] | rows HEAD-MAJOR `h*192 + r*64 + e` [C3+] |
| `layers.m.attention.wo_gate.weight` | [1536, 3072] | output-gate projection |
| `layers.m.attention.w_decay.weight` | [24, 3072] | never quantized [C3] |
| `layers.m.attention.w_beta.weight` | [72, 3072] | rows `h*3 + r`; never quantized [C3] |
| `layers.m.attention.q_conv1d.weight` | [3072, 4] | depthwise taps |
| `layers.m.attention.k_conv1d.weight` | [9216, 4] | same row order as `wk` |
| `layers.m.attention.v_conv1d.weight` | [4608, 4] | same row order as `wv` |
| `layers.m.attention.decay.A_log` | [24] | use as fp32 |
| `layers.m.attention.decay.dt_bias` | [24] | use as fp32 |
| `layers.m.attention.o_norm.weight` | [1536] | gated group RMSNorm weight |
| `layers.m.attention.wo.weight` | [3072, 1536] | |

No GDP tensor has a `qscale_weight` companion: the fork states that ML5 checkpoints keep the DeltaNet mixers in BF16 without exported scales [C3: V-fp8 docstring]; no such key was seen for `layers.0.attention.*` in the visible part of I. Splash asserts `w_beta` out = 72, `w_decay` out = 24, `A_log`/`dt_bias` length 24 [C2].

MQA (`*`) mixer at `m`:

| Name | Shape |
|---|---|
| `layers.m.attention.wq.weight` | [4096, 3072] |
| `layers.m.attention.wk.weight` | [256, 3072] |
| `layers.m.attention.wv.weight` | [256, 3072] |
| `layers.m.attention.wo.weight` | [3072, 4096] |
| `layers.m.attention.indexer.wq_b.weight` | [512, 3072] |
| `layers.m.attention.indexer.wk.weight` | [128, 3072] |
| `layers.m.attention.indexer.weights_proj.weight` | [4, 3072] |
| `layers.m.attention.indexer.q_input_norm.{weight,bias}` | [3072] |
| `layers.m.attention.indexer.k_norm.{weight,bias}` | [128] |

Shapes above are asserted by the Splash loader [C2]. `attention.indexer.*` tensors were reported for all 8 `*` symbols (5, 12, 21, 30, 39, 48, 57, 64) [C3: I, but from the partially read index; confirm when loading]. `wq`, `wk`, `wv`, `wo` and `indexer.wq_b` carry `qscale_weight`; `indexer.wk` and `indexer.weights_proj` do not [C3: I + V-fp8].

FFN tensors at index `f`:

| Name | Shape | Notes |
|---|---|---|
| `layers.f.ffn_norm.weight` | [3072] | RMSNorm of FFN input |
| `layers.f.ffn_connection.reader.read_logit` | [3] | |
| `layers.f.ffn_connection.writer.write_logit` | [3] | |
| `layers.f.ffn_connection.writer.discount.retention_logit` | [3] | |
| dense: `layers.f.ffn.ffn.w1.weight` | [12288, 3072] | fork also accepts `feed_forward.*` |
| dense: `layers.f.ffn.ffn.w2.weight` | [3072, 12288] | |
| MoE: `layers.f.shortcut_moe_reader.read_logit` | [3] | |
| MoE: `layers.f.shortcut_moe_pre_norm.weight` | [3072] | |
| MoE: `layers.f.gate.weight` | [512, 3072] | router; compute in fp32 [C3] |
| MoE: `layers.f.router_biases` | [512] F32 | selection only |
| MoE: `layers.f.routed_expert_down_proj.weight` | [768, 3072] | |
| MoE: `layers.f.routed_expert_norm.weight` | [768] | |
| MoE: `layers.f.routed_expert_up_proj.weight` | [3072, 768] | |
| MoE: `layers.f.shared_experts.w1.weight` | [4096, 3072] | |
| MoE: `layers.f.shared_experts.w2.weight` | [3072, 4096] | |
| MoE: `layers.f.experts.{e}.w1.weight` | U8 [4096, 384] | MXFP4 codes, e = 0..511 |
| MoE: `layers.f.experts.{e}.w1.weight_scale` | U8 [4096, 24] | E8M0 |
| MoE: `layers.f.experts.{e}.w2.weight` | U8 [768, 2048] | MXFP4 codes |
| MoE: `layers.f.experts.{e}.w2.weight_scale` | U8 [768, 128] | E8M0 |

Companions: `<X>.qscale_weight` (weight block scale, section 2.4) and `<X>.qscale_act` (ignore: the fork loader skips it, activations are quantized dynamically [C3]).

MTP (dropped by the trunk loader [C3]): `mtp_linear.weight` [3072, 6144] (has `qscale_weight` [C3: I]), `mtp_norm_e.weight`, `mtp_norm_h.weight`, `mtp_norm.weight` [3072], and `mtp_layers.0.*` with the same sub-names as a `*E` block (attention_norm, attention.{wq,wk,wv,wo}, indexer.*, ffn_norm, shortcut_moe_pre_norm, gate, router_biases, routed_expert_*, shared_experts, experts) [C3+: fork `map_ml5_mtp_weight_name`; L1, L2, S]. Vision prefixes: skip.

### 2.3 MXFP4 routed experts

```
[C3+] (fork `ocp_mx_routed_dequant.py::dequant_routed_mxfp4` read in the gap round: e2m1 codes, low nibble first,
       one e8m0 scale per 32 values, result bf16; fork generic dequantizer `dequantize_mxfp4_e8m0` agrees;
       S kernel read; L1 agrees via summary. The fork's ML5 CuTe kernel copies the codes verbatim and its own
       nibble expectation was not read.)

row n (output), input index k in [0, K):
  byte   = weight[n][k >> 1]
  nibble = (k & 1) == 0 ? (byte & 0x0F) : (byte >> 4)        # even element in the LOW nibble
  mag    = {0, 0.5, 1, 1.5, 2, 3, 4, 6}[nibble & 7]
  val    = (nibble & 8) ? -mag : mag
  e      = weight_scale[n][k >> 5]                            # one byte per 32 consecutive inputs of one row
  W[n][k] = val * 2^(e - 127)                                 # fp32 bit pattern (e << 23)
y[n] = sum_k W[n][k] * x[k]
```

- Block geometry: `block_size_out=1, block_size_in=32`: 16 code bytes + 1 scale byte per block. [C3]
- `w1`: K=768 -> 384 bytes, 24 scales per row, 4096 rows. `w2`: K=4096 -> 2048 bytes, 128 scales per row, 768 rows. [C3+]
- Scale byte edge cases, two variants:
  - (a) fork routed dequant: byte 0 maps to `2^-127` (not zero), byte 255 maps to inf. [C3: V-fmoe]
  - (b) bit-pattern rule `float_bits = e << 23`: byte 0 gives +0.0, byte 255 gives inf. [C1-std; this is also the E8M0 decode the fork uses for FP8 scales, 2.4]
  - PREFERRED: (a), because it was read in the fork's code for exactly this tensor kind. The difference is at most `6 * 2^-127`, far below bf16 resolution of any real activation; assert that byte 255 never occurs.
- The fork dequantizes only the experts a batch routes to, into bf16 `[rows, cols]` matrices [C3: V-fmoe]. Splash dequantizes per tile to bf16 and runs a bf16 GEMM with fp32 accumulation [C2]. So `W[n][k]` held as bf16 is exact within the bf16 exponent range (a 3-bit code times a power of two) [C1].
- Dtypes: X dispatches on `weight.dtype == uint8` for the packed path [C2]; `weight_scale` as U8 E8M0 is [C2] (Splash assert) and not verified from a header.
- Integer form: `2*mag` in {0,1,2,3,4,6,8,12}, so a block is an int4-like vector times `2^(e-128)`. [C1]
- Size check [C1, editor arithmetic]: 3,342,336 B per expert, 1,711,276,032 B per MoE block. `total_size` is 63,283,851,710 B [C3: I]. Trunk experts (28 blocks) take 47.92 GB; if `mtp_layers.0` also carries 512 packed experts [C2] the total is 49.63 GB, leaving 13.66 GB. The non-expert text + MTP parameters number about 5.08 B (10.15 GB as BF16; about 8.9 GB if the roughly 1.3 B qscale-bearing weights were 1 B each). The vision tower's size is unknown, so this check does NOT decide between 2.4 A and B. (Revision 1 claimed it supported A; that used a 28-block count and is withdrawn.) Parameter count cross-check: 28 x 512 x 6,291,456 + 5.0 B = 95.2 B, matching the "95B" in the model name.

### 2.4 FP8 E4M3 block-scaled weights (`<X>.weight` + `<X>.qscale_weight`)

The fork's loader (`prepare_ml5_weights`) handles BOTH encodings and dispatches on the dtype of `X.weight` [C3: V-model]. Do the same: decide per tensor from the header dtype.

```
Variant A  (header dtype of X.weight is BF16)      EXPECTED for this checkpoint [C1: no header read]
  Evidence that Nano ships variant A: L2 converter comment and PR text (the BF16 weights are the real values and
  the qscale only describes their FP8 grid; round, do not rescale) [C2]; L1 skips `qscale_weight` when the weight is BF16 [C2];
  X drops every `qscale_weight` and uses `.weight` directly [C2]; S requires BF16 [C2];
  the fork has an explicit "BF16 weight + qscale -> quantize to MXFP8" branch [C3].

  X.weight holds real-scale values. NEVER multiply it by the scale.
  s = decoded qscale, one per (row, 32 consecutive inputs).
  A1, reference effective weight (rounds onto the E4M3 grid, does NOT rescale):
     x    = clamp(W / s, -448, 448)                    # fork: divide by the block scale, clamp, cast to e4m3 [C3]
     step = 2^( max(floor(log2|x|), -6) - 3 )          # x == 0 -> 0                       [C2: L2 `_fp8_round`]
     W'   = round_half_even(x / step) * step * s       # the fork's cast rounding mode was not read; RNE assumed [C1]
  A2, unrounded: use W as stored.
  Who does what: the fork serving path and L2 use W' (A1). L1 (at the commit read in the gap round), X and S use W (A2).
  CHOSEN: A1 (W'), behind a load-time switch. Reason: it is what the reference executes [C3]; the cost is one pass
  at load. A2 is the fallback for comparing against the X or L1 ports. The two differ at FP8-grid level
  (up to 2^-4 relative per weight if the stored values are not already on the grid [C1]); the effect on logits
  has not been measured by any source.

Variant B  (header dtype of X.weight is F8_E4M3)   not expected for this checkpoint; keep the code path
  [C3: fork `dequantize_fp8_weight_to_bf16`: float(weight) * scale per block, then bf16; C2: L1 keeps the scale
   as `weight_scale` in this case]
  W[i][j] = e4m3_decode(byte[i][j]) * s[i][j // 32]
```

- Scale decode: if `qscale_weight` dtype is U8, `s = 2^(byte - 127)` (E8M0; fp32 bit pattern `byte << 23`). If float, use the value as is; the fork asserts it is a positive power of two. The fork accepts either dtype [C3]; which one is on disk is unverified.
- Scale shape: `[out, in/32]` for block [1, 32] [C2: L2 repeats the scale 32x along the input axis]. General rule for scale shape (m, n) and weight (R, C), with the fork asserting `R % m == 0` and `C % n == 0`: `s[i*m//R][j*n//C]`. [C3]
- E4M3 decode [C1-std]: bits `s eeee mmm`; `E == 0`: `(-1)^s * 2^-6 * (m/8)`; else `(-1)^s * 2^(E-7) * (1 + m/8)`; max finite 448; no infinities.
- Which linears are quantized: exactly those with a `qscale_weight` entry in `consolidated.safetensors.index.json`.
  - Seen [C3: I]: `layers.1.ffn.ffn.w1`, `layers.12.attention.wq`, `layers.12.shared_experts.w1`, `mtp_linear`; earlier report: `mtp_layers.0.attention.wq`. By site (2.5 table): `*` `wq/wk/wv/wo`, `indexer.wq_b`, dense `w1/w2`, shared-expert `w1/w2`, `mtp_linear`.
  - Never quantized: all GDP mixer linears (`wq, wk, wv, wo, wo_gate, w_beta, w_decay`) and the latent projections `routed_expert_down_proj`, `routed_expert_up_proj` [C3: V-fp8 docstring and exclusion list]; indexer `wk` and `weights_proj` [C3].
  - Unknown: `output.weight` (no `qscale_weight` was seen for it, but the index was read only partially). Embedding, norm weights, `gate.weight`: believed BF16, unverified [C1].
- A module group must not mix scaled and unscaled tensors (fork check `_has_fp8_weight_scales`). [C3]

### 2.5 Dynamic activation quantization (MXFP8), reference only

```
[C3] V-wide `_rms_norm_store` (fused "wide read + RMSNorm + quantize" kernel). Applied to the RMSNorm output
     y (bf16 values, widened to fp32) that feeds a quantized linear, in blocks of 32 consecutive elements:
   amax     = max |y_i|
   t        = fp32(amax * (1/448));  e = biased exponent field of t;  m = 23-bit mantissa field of t
   round_up = (m != 0) and (e != 0 or m > 0x400000)
   E8       = min(e + round_up, 254)                   # stored scale byte (E8M0)
   s        = 2^(E8 - 127);   inv = 0 if E8 == 0 else 2^(127 - E8)
   q_i      = RNE_to_e4m3( clamp(y_i * inv, -448, 448) )
   y'_i     = q_i * s                                  # value the linear effectively sees
```

In short `s = 2^ceil(log2(amax/448))`, with the subnormal and cap cases as written. The scale bytes are stored in a GPU-specific 128-row interleaved layout; ignore that on CPU. [C3]

When the fused path runs [C3]: CUDA only; norm weight bf16; stream dtype fp32 or bf16; not in batch-invariant mode; the target linear is marked "dynamic MXFP8 input" and its output dimension is a multiple of 128. Otherwise the read returns bf16 normed rows unquantized and any quantization is left to the linear itself.

Sites [C3: V-model `input_reads`/`forward`, V-fp8, V-moe, I] (fused = quantized by the rule above at the wide read; in-linear = the ModelOpt MXFP8 linear quantizes its own input, rule NOT read):

| Linear | Weight | Input activation |
|---|---|---|
| GDP `wq, wk, wv, w_decay, w_beta, wo_gate, wo` | BF16 | bf16, never quantized |
| `*` `wq, wk, wv` | MXFP8 | NOT fused (the read for an indexer-bearing layer gets no linear); in-linear |
| `*` `wo` | MXFP8 | in-linear [C1: not stated per site] |
| `indexer.wq_b` | MXFP8 | in-linear [C1: not stated per site]; `indexer.wk`, `indexer.weights_proj`: BF16 weights |
| dense `ffn.ffn.w1` | MXFP8 | fused |
| dense `ffn.ffn.w2` (after `clampsq`) | MXFP8 | in-linear |
| `shared_experts.w1` | MXFP8 | fused |
| `shared_experts.w2` | MXFP8 | in-linear |
| `routed_expert_down_proj` | BF16 | bf16 normed shortcut, not quantized (the read is given this linear but quantize is off for it) |
| `routed_expert_up_proj` | BF16 | bf16 output of `routed_expert_norm` |
| routed `experts.{e}.w1/w2` | MXFP4 | UNRESOLVED, see section 6 notes |
| `gate.weight` (router) | BF16, fp32 compute | fp32 |
| `output.weight` | unknown | unknown |
| `mtp_linear` | MXFP8 | unknown |

- All three third-party ports skip activation quantization entirely and run bf16/fp32 activations. [C2] The MLX port (which has its own prefill-versus-decode consistency test, not a test against the fork) is a usable numerics baseline for the unquantized path.
- CHOSEN: implement the fused rule behind a switch, default OFF for bring-up; turn ON (at the two "fused" sites only) for reference-parity tests. Do not guess the in-linear rule; leave those sites unquantized until it is read.
- The size of the drift from skipping this has not been measured by any source.

### 2.6 Plain tensors

Compute dtypes are known; raw on-disk dtypes are not (no header read). Convert on load and assert nothing about the raw dtype beyond "BF16 or F32".

- `router_biases`: fp32 parameter in the fork [C3: V-moe]; X casts to fp32 [C2]; F32 on disk per the Splash loader [C2].
- `read_logit`, `write_logit`, `retention_logit`: fp32 parameters of length `num_residuals` in the fork [C3: V-wide]; BF16 on disk per the Splash loader [C2]. Convert to fp32.
- `A_log`, `dt_bias`: fp32 parameters in the fork [C3: V-gdp]; X casts to fp32 [C2]. On-disk dtype unverified.
- `gate.weight`: the fork's gate linear forces fp32 compute and fp32 output [C3: V-moe]. On-disk dtype unverified.
- Norm weights and biases: model dtype (bf16) in the fork; X initialises `o_norm` as bf16 [C2]. BF16 expected on disk. [C1]

---

## 3. Forward pass, top level

### 3.1 Primitives

```
RMSNorm(x; w, eps)   = x * rsqrt(mean(x^2) + eps) * w        # no bias, no +1 on w, eps = 1e-5       [C3+]
                       computed in fp32, result rounded to bf16
LayerNorm(x; w, b)   = (x - mean(x)) * rsqrt(var(x) + 1e-6) * w + b     # indexer only               [C3+]
sigmoid(z)           = 1 / (1 + exp(-z))
silu(z)              = z * sigmoid(z)
softplus(z)          = z if z > 20 else log(1 + exp(z))                                              [C3]
clampsq(z)           = relu(16 * tanh(z / 16))^2                                                     [C3+]
```

### 3.2 Wide residual (3 streams)

State: `S[s]`, s = 0..2, each `[3072]`. Per connection there are 3-vectors of logits.

```
read(S; r):                                                             [C3+]
    f[s] = sigmoid(r[s])                    # fp32; NOT normalized, NOT softmax
    return sum_s f[s] * S[s]                # [3072], accumulate in fp32

write(S; u, wl, rl):                                                    [C3+]
    gain[s]   = 2 * sigmoid(wl[s])                         # in (0, 2)
    retain[s] = 1 - 0.1 * sigmoid(-rl[s])                  # in (0.9, 1]; 0.1 = retention.max_forget
    S[s]      = retain[s] * S[s] + gain[s] * u             # same u added to every stream
```

Precompute `f`, `gain`, `retain` at load (9 + 3 scalars per connection).

`0.1` is `retention.max_forget`, mapped by the fork to `wide_residual_max_forget` [C3: V-cfg]; Splash hard-codes 0.1 [C2]. (`retention.init = 0.999` would correspond to `sigmoid(-rl) = 0.01` at initialisation [C1]; it is not used at inference.)

Rounding variants:
- Fork: streams stored in bf16 unless `residual_in_fp32` is set; that key is absent from `params.json` [C3: P] and defaults to false [C3], so the fork runs bf16 streams for this checkpoint. In the fused path `f` is cast to bf16 before the multiply; accumulation fp32; `S` rounded to bf16 after each write. [C3]
- MLX: bf16 streams, weights cast to bf16. [C2]
- Splash: fp32 streams, fp32 weights; the read sums in fp32, rounds the mixed vector to bf16, applies RMSNorm and rounds to bf16 again; the write is fp32. [C2]
- CHOSEN: bf16 stream storage with fp32 arithmetic (fork). fp32 streams are an acceptable simplification; differences are rounding-level.

### 3.3 Model

```
[C3+]
h0 = tok_embeddings[token]                     # [3072], no scaling
S[0] = S[1] = S[2] = h0

for b in 0..39:
    S_in = S
    if block b has MoE:
        x_sc = RMSNorm(read(S_in; shortcut_moe_reader.read_logit), shortcut_moe_pre_norm.weight)   # BEFORE the mixer write

    x_mix = RMSNorm(read(S_in; attention_connection.reader.read_logit), attention_norm.weight)
    u_mix = Mixer_b(x_mix)                                           # section 4 (M) or 5 (*)
    S     = write(S_in; u_mix, attention_connection.writer.write_logit, ...retention_logit)

    if block b has an FFN:
        x_ffn = RMSNorm(read(S; ffn_connection.reader.read_logit), ffn_norm.weight)                # AFTER the mixer write
        u_ffn = dense: DenseFFN(x_ffn)            (section 7)
                MoE:   MoE(x_ffn, x_sc)           (section 6)
        S     = write(S; u_ffn, ffn_connection.writer.write_logit, ...retention_logit)

hN     = RMSNorm(read(S; wide_residual_readout.read_logit), norm.weight)
logits = output.weight @ hN                                          # section 8
```

- Each block has its own logits for every connection. [C3]
- There is no normalization of the streams themselves and no plain residual add. [C3]
- The MoE shortcut reads the block-input streams; the shared expert reads the post-mixer streams. [C3+] (fork, L1, L2, X, S all agree). This is what `shortcut_moe_pos1=true` names (1.1).
- The three initial streams are plain copies of the embedding row (`wide_embedding=false`). [C3+: fork repeats the embedding, X broadcasts, S copies]
- Block order confirmed in the gap round by three independent reads (fork `input_reads`/`read_normed`, X decoder layer, S `Impl::forward`).

### 3.4 What persists between tokens

Only: GDP conv window + GDP matrix state (per `M` block), K/V rows + indexer key rows (per `*` block). The streams `S` are per-token activations and are not cached. No position counter is needed by the model (NoPE). [C3+]

### 3.5 Prefill

Same math. Process block by block over the whole prompt: GDP runs the recurrence token-sequentially from a zero conv window and zero `S`; MQA attends causally (key j visible to query i iff j <= i).

- The MLX prefill is exactly the per-token loop of 4.2. [C2]
- The fork's prefill feeds a chunked kernel with an expanded layout: each token becomes 3 steps, the decay is applied only on the first step (log-decay 0 on the others) and the query is zero except on the last step [C3: V-gdp `_expand_householder_updates` and its docstring]. That construction is meant to reproduce 4.2; exact equivalence, and the query scale that kernel uses by default, were not verified because the chunked kernel was not read [C1] (section 10, item 6).
- The fork writes the final matrix state back into the per-sequence state after prefill. [C3]
- CHOSEN: sequential recurrence for prefill.

---

## 4. Sublayer `M`: Gated DeltaProduct (GDP) linear attention

Input `x = x_mix` `[3072]`. H = 24 heads (q, k, v head counts equal), Dk = 128, Dv = 64, R = 3 Householder steps.

### 4.1 Projections and conv

```
[C3+]
pq = wq x  [3072];  pk = wk x  [9216];  pv = wv x  [4608]            # no bias
z  = wo_gate x [1536]                                                # gate; NOT convolved
a  = w_decay x [24];  bl = w_beta x [72]                             # bf16 linear, never quantized

u_t = concat(pq, pk, pv)                                             # [16896], "pre-conv" vector of token t
Wc  = concat(q_conv1d.weight, k_conv1d.weight, v_conv1d.weight)      # [16896, 4], depthwise, no bias

y[c] = sum_{j=0..3} Wc[c][j] * u_{t-3+j}[c]        # u_{<0} = 0;  j = 3 multiplies the CURRENT token   [see tap-order note]
m    = silu(y)                                     # [16896]                                            [C3+]
```

Tap-order note (still not confirmed at kernel level; section 10, item 3):
- Read [C2: X, L1]: the conv input is `concat(previous 3 pre-conv rows, current row)`; the depthwise weight is used as stored; neither converter touches the tap axis (the k/v reorder permutes channel rows only); no flip anywhere.
- Inferred [C1]: with a cross-correlation conv (the MLX and PyTorch convention, not read in source) tap 3 lands on the current token and tap 0 on `t-3`. `ggml_ssm_conv` and the fork's causal-conv update were not read.
- All gap reports agree on this direction and none found a contrary source, but it remains an inference. Validate numerically: with a reversed tap order the first conv output of the first GDP layer is already wrong.

Splits, in checkpoint-native (head-major) layout [C3 via fork `view`s; C2 X/L1 reorders confirm]:

```
q[h][d]    = m[           h*128 + d]                 h<24, d<128
k[h][r][d] = m[ 3072 +    h*384 + r*128 + d]         r<3
v[h][r][e] = m[12288 +    h*192 + r*64  + e]         e<64
beta[h][r] = sigmoid(bl[h*3 + r])                    # fp32; plain sigmoid, no factor 2        [C3+]
g[h]       = -exp(A_log[h]) * softplus(a[h] + dt_bias[h])     # fp32, <= 0, no clamp (lower_bound null)   [C3+]
```

Gates re-read in the gap round: fork `compute_log_decay` and `_gates` [C3], MLX `compute_g` identical [C2]. The fork clamps `g` from below only when `decay.lower_bound` is set; it is null here. (llama.cpp loads a `decay_min` hyperparameter for the same purpose [C2].)

Note: llama.cpp and MLX convert `wk`, `wv`, `w_beta`, `k_conv1d`, `v_conv1d` to update-major (`r*24 + h`) at conversion time. Do not copy their index formulas when reading the raw checkpoint.

### 4.2 Recurrence (per token, per head h; state `St[h]` in R^{64 x 128}, row = value index, fp32)

```
[C3+]  (fork FLA kernel + gdp.py docstring "only the first step applies the token's decay, only the last step
        reads the state with q"; MLX `recurrent.py` step ops and `gdp_householder_update`; S scalar test)
St[h] = exp(g[h]) * St[h]                               # decay ONCE per token, before the updates
for r in 0..2:
    kn    = k[h][r] / sqrt(sum_d k[h][r][d]^2 + 1e-6)   # eps added to the sum of squares
    pred  = St[h] @ kn                                  # [64]
    delta = beta[h][r] * (v[h][r] - pred)               # [64]; v is NOT normalized
    St[h] = St[h] + outer(delta, kn)                    # [64 x 128]
qn   = q[h] / sqrt(sum_d q[h][d]^2 + 1e-6) * 128^-0.5
o[h] = St[h] @ qn                                       # [64]; read AFTER the three updates (includes own write)
```

Equivalent step form: `St <- St (I - beta kn kn^T) + beta v kn^T`.

Normalisation and query scale, per source:
- MLX [C2, read in `recurrent.py::normalize_qk`]: it is written with RMS norms and `inv_scale = 128^-0.5`, `eps = 1e-6`; expanding the algebra gives exactly `qn = q * 128^-0.5 / sqrt(sum q^2 + 1e-6)` and `kn = k / sqrt(sum k^2 + 1e-6)`, i.e. the lines above. The scale is on q only.
- Fork cuDNN path [C3]: passes `scale = Dk^-0.5` explicitly and asks the kernel to L2-normalise q and k.
- Fork fused-recurrent decode path: the call site passes NO scale and relies on the kernel default [C3: V-gdp]; the default being `Dk^-0.5` is [C3] per the revision-1 read of V-fla, not re-read in the gap round.
- Fork chunked prefill path: passes no scale; its default was not read [C1].
- llama.cpp: `build_gdn_l2_norm(q, 1e-6)` shows no scale; whether the unread `build_recurrent_attn` applies it is unknown [C2 for the absence at the call site].
- PREFERRED: `128^-0.5` on q, as written. Reason: explicit in two reads (fork cuDNN call, MLX) and nothing read contradicts it. A missing scale would shrink every GDP output by a constant 11.3x before `o_norm`; note that the per-head RMSNorm in 4.3 largely cancels a constant factor (only the 1e-5 eps makes it visible), so an output-level test is a weak detector [C1, editor]. Test the scale on `o[h]` directly.

### 4.3 Output gate, norm, projection

```
[C3+]
t = o_flat * silu(z)                                    # [1536], o_flat index h*64 + e; gate BEFORE norm
for each head h (group of 64):
    n[h*64 .. h*64+63] = t_group * rsqrt(mean(t_group^2) + 1e-5)
n     = n * o_norm.weight                               # [1536], per channel
u_mix = wo n                                            # [1536] -> [3072], no bias
```

Re-read in the gap round: the fork builds `o_norm` as a gated group RMSNorm with group size 64, gate applied before the norm, SiLU activation [C3]; MLX `_gdp_gate_norm` does gate, weightless per-head RMSNorm with eps 1e-5, then the `o_norm` multiply [C2].

### 4.4 Dtypes

- `g`, `beta`, `St` and the recurrence: fp32. [C3] (MLX casts `g`, `beta` to bf16 first [C2]; do not copy.)
- `m` (conv output) is bf16 in the fork; q/k/v are widened to fp32 inside the kernel. [C3]
- `o` is rounded to bf16 before the gated norm; the gated norm computes in fp32 and rounds to bf16. [C3]

### 4.5 State carried per `M` block

```
conv window : last 3 pre-conv vectors u_{t-3}, u_{t-2}, u_{t-1}   [3 x 16896]   (cache dtype; bf16)     [C3+]
St          : [24, 64, 128] fp32                                                                         [C3+]
```

Initial state: zeros. No positional state. For speculative decode, snapshot both per accepted position (the fork keeps `num_spec` extra conv columns; llama.cpp replays pending inputs).

The conv window holds PRE-conv, pre-SiLU projections (the concatenated `wq x, wk x, wv x`), not conv outputs. [C3+: fork state shape; X caches the last 3 rows of the conv input; L1 `build_conv_state`]

Not read: the fork's fused decode-prep kernel (`gdp_decode_prep.py`, used for pure decode and speculative verify with kernel size 4). Its numerical identity to the unfused path above is unverified.

---

## 5. Sublayer `*`: softmax MQA with DSA indexer

Input `x = x_mix` `[3072]`.

### 5.1 Main attention

```
[C3+]
q = wq x -> [16, 256];  k = wk x -> [256];  v = wv x -> [256]       # no bias, no q/k norm, no RoPE
append (k, v) for the current position to the KV cache               # current token is a valid key
I = selected key set for this query (5.2 / 5.3)
for head a in 0..15:
    s_j  = (q[a] . K_j) * 0.0625          for j in I                 # 256^-0.5
    p    = softmax_{j in I}(s_j)                                     # fp32 accumulation
    o[a] = sum_j p_j * V_j                                           # [256]
u_mix = wo concat_a(o[a])                                            # [4096] -> [3072]
```

No attention sink, no logit soft cap, no sliding window. Empty `I` gives output 0 (cannot happen in decode). [C3]

### 5.2 Dense regime (keys visible to the query, including itself, <= 2048)

`I` = all cached positions `0..t`. [C2: L1/L2 `n_kv <= 2048` branch, X `total keys > 2048` test; C1 for the fork, which has no branch but pads unused top-k slots with -1 and masks them, giving the same set.]

Indexer keys must still be computed and cached for every token in this regime, so that the sparse regime can start later. [C2]

### 5.3 Sparse regime (more than 2048 visible keys)

```
indexer, per token t:
  ik_t = LayerNorm(indexer.wk x; k_norm.weight, k_norm.bias)             # [128]; cached per position     [C3+]
  iq   = indexer.wq_b( LayerNorm(x; q_input_norm.weight, q_input_norm.bias) ) -> [4, 128]                 [C3+]
  iw   = (indexer.weights_proj x) * 0.04419417                           # [4];  (128*4)^-0.5             [C3+]

  score[j] = sum_{h=0..3} iw[h] * relu( iq[h] . ik_j )      for j in 0..t   [C2: X read, decode (T==1) branch;
                                                                             C1 in the fork (DeepGEMM kernel unread),
                                                                             L1/L2 (`ggml_lightning_indexer` unread),
                                                                             and the X prefill branch (`head_sum` unread)]
  I = indices of the 2048 largest score[j]                                # no softmax on scores          [C3]
```

Details of the score, as read in the MLX decode branch [C2]: ReLU is applied per head BEFORE the head weighting; there is no `1/sqrt(128)` on the dot product; the only scale is `(128*4)^-0.5` folded into `iw`; both indexer norms are LayerNorms with bias and eps 1e-6. llama.cpp has the same structure up to the unread kernel (`weights = proj(x) / sqrt(dim*heads)`, LayerNorm'd cached keys) [C2].

- Visibility: prefill masks future positions to -inf before selection; decode sees all cached keys [C2: X]. Selection is therefore over causally visible keys only.
- The current token is an ordinary key: neither MLX nor llama.cpp forces it into the selected set [C2: read absence]. Whether the fork forces it is unknown.
- Tie-breaking in top-k: undefined in MLX (`argpartition`) and unread in llama.cpp (`ggml_top_k`) and the fork (`deep_select_topk`; a "stable" selector exists on some fork paths, which suggests index-ordered ties [C1]). CHOSEN: lower index wins, for determinism. [C1]
- The fork pre-fills unused top-k slots with -1 and masks them. [C3]
- Head-count note: an `indexer.py` docstring says "8 heads padded to 32"; the checkpoint shape `wq_b` [512, 3072] and params say 4. Use 4. Padding to 32 is a DeepGEMM kernel detail (zero heads). [C3 for the padding, C2 for 4]
- RoPE in the indexer, two variants:
  - (a) none. `dsa.rope_head_dim = 0` and `nope = "nope"` [C3: P]; the ML5 config remap maps neither `rope_head_dim` nor `rope_theta` [C3: V-cfg, read absence]; MLX and Splash have no rotary step [C2].
  - (b) the fork's generic `sparse_attn_indexer.py` contains a fused kernel that rotates the first 64 of the 128 index-query dims before quantizing [C3: read in the first half of the file]. Whether the ML5 path calls it with a non-zero rotary width was not read.
  - PREFERRED: (a). Reason: every source that is specific to this model says zero rotary dims; (b) is shared code written for another model family. That (b) is inactive for Nano is [C1].

FP8 indexer (reference, `fp8_indexer=true`) [C3]:

```
per head h:  amax = max(|iq[h]|, 1e-10);  sc = roundup_pow2(amax / 448);  iq8[h] = e4m3(clamp(iq[h] / sc, -448, 448))
             iw_eff[h] = iw_raw[h] * sc * 0.04419417
per key:     amax = max(|ik|, 1e-10);     sc = roundup_pow2(amax / 448);  ik8 = e4m3(clamp(ik / sc)); row = 128 B + fp32 scale (132 B)
roundup_pow2(x): bits = (float_bits(x) + 0x007FFFFF) & 0x7F800000
```

Gap-round re-read of the fork's query kernel agrees with the query lines above: `scale_raw = max(amax, 1e-10) / 448`, scale rounded up to a power of two, amax over the 128 dims of one head, and the scale folded into the per-head weight together with the softmax and head scales [C3]. The key side goes through `indexer_k_quant_and_cache`, whose scale format can be either the fp32 form above or an "mxfp8" (E8M0) form depending on a runtime switch; which one Nano uses, and the key scale rule in the mxfp8 form, were not read. Treat the per-key line above as [C3] for the fp32 format only.

Ports use unquantized indexer q/k. Scores then differ slightly, which can change the selected set at the margin. CHOSEN: unquantized (MLX formula) by default; implement the FP8 form for the sparse regime only if reference parity past 2048 tokens matters.

### 5.4 KV cache

- Row content: K [256] and V [256] per position per `*` block, one KV head. [C3+]
- bf16 row = 1024 B. [C3]
- FP8 row (`fp8_ds_mla`, 528 B) [C3]: bytes 0..255 K as e4m3, 256..511 V as e4m3, then 4 fp32 scales in order K_g0, K_g1, V_g0, V_g1, one per 128-element group. Quantization per group: `amax = max|x|` (floor `448 * dsa_fp8_kv_cache_scale_floor`, default 0), `sc = roundup_pow2(amax / 448)`, `q = e4m3(clamp(x / sc, -448, 448))`, dequant `x ~= q * sc`. The FP8 kernel is mathematically equal to attention over the dequantized values.
- Which row format the reference uses: the fork README states that the KV cache "defaults to `fp8_ds_mla`" (block size 64) for both models and offers `--kv-cache-dtype bfloat16` as the full-precision alternative, without saying that bf16 deviates from trained behaviour [C3: V-readme]. So the reference's DEFAULT serving numerics attend over FP8-rounded K and V at all context lengths, and bf16 is a supported mode. How params `dsa.fp8_kv_cache=true` (trunk) versus `mtp.dsa.fp8_kv_cache=false` relate to that serving flag was not read [C1].
- Whether, in the FP8 mode, the current token's own K/V is read back rounded (written before the read) is [C1]; no source read in the gap round shows it either way, and V-mqa was not re-read.
- Ports (L1, L2, X, S) store K/V at 16-bit precision and attend over unrounded values. [C2]
- CHOSEN: bf16 K/V (a mode the reference supports, and what MLX does); FP8 rows as a switch for default-serving parity and memory (4.2 GB vs 8.2 GB at 1M tokens). Do not round the current token's K/V in bf16 mode.

### 5.5 Sharing

Resolved in the gap round.

- `dsa.sharing` is a comma-separated string with 72 entries, one per SYMBOL. The 8 `full` entries are at symbols 5, 12, 21, 30, 39, 48, 57, 64, exactly the `*` symbols; the other 64 are `off`. [C3: P]
- Fork remap [C3: V-cfg]: keep the entries at mixer symbols (40 values, one per block) and translate `full -> F`, `shared -> S`, `off -> D`. Result: `F` at blocks 3, 7, 12, 17, 22, 27, 32, 36 (the `*` blocks of 1.3), `D` at the 32 `M` blocks.
- Fork `get_ml5_layer_specs` [C3: V-pattern]: only `*` blocks consult the pattern. `F` = sparse with own indexer; `S` = sparse, reuses another layer's top-k; `D` = dense causal MQA. `M` blocks never use DSA.
- Consequence: all 8 `*` blocks are sparse with their OWN indexer; no block shares indices and no `*` block is dense-only. [C3] This matches what the ports do (every `*` block computes its own top-k) [C2].
- Within 2048 visible keys the top-k covers the whole context, so the result equals dense attention (5.2). [C1 for the fork; C2 as an explicit branch in X and L1]
- Loader rule: a `*` block is sparse iff its sharing entry is `full`; assert that its `indexer.*` tensors exist (reported present for all 8, from the partially read index).

---

## 6. Sublayer `E`: latent MoE

Inputs: `x_sc` (shortcut, from block-input streams) and `x_ffn` (from post-mixer streams), both `[3072]`.

```
[C3+] unless tagged
# router
logit = gate.weight @ x_sc                                  # [512], fp32 compute and output
p     = sigmoid(logit)                                      # fp32
key   = p + router_biases                                   # bias in SCORE space; selection only
ids   = indices of the 10 largest key; ties -> lower expert index   [tie rule: C3 at best, see notes]
w_k   = 3.16 * p[ids_k] / sum_j p[ids_j]                    # unbiased p; renormalized over the 10; scale folded in here

# routed path (latent)
lat    = routed_expert_down_proj @ x_sc                     # [768]
o_k    = W2_{ids_k} @ clampsq( W1_{ids_k} @ lat )           # W1 [4096, 768], W2 [768, 4096], MXFP4, no bias, no gate branch
mix    = sum_k w_k * o_k                                    # [768]
mixn   = RMSNorm(mix; routed_expert_norm.weight, 1e-5)      # AFTER the weighted sum, once
routed = routed_expert_up_proj @ mixn                       # [3072]

# shared expert
shared = shared_experts.w2 @ clampsq( shared_experts.w1 @ x_ffn )     # 3072 -> 4096 -> 3072

u_ffn  = routed + shared                                    # then written via the ffn connection
```

Notes:
- Router re-read in the gap round: fork `sigmoid_bias_routing` adds the bias after the sigmoid for selection and takes weights from the unbiased sigmoid of the selected logits, normalised and multiplied by `routed_scale` [C3]; MLX and Splash do the same [C2]. llama.cpp's flag `router_bias_on_logits` is false for `"score"` [C2].
- Top-10 tie rule ("lower expert index"): it inherited the block tag in revision 1; no gap report re-read it in the fork, and MLX and llama.cpp define no tie rule. Treat it as [C3] at best, not [C3+]. Keep lower-index-wins for determinism.
- Zero-sum guard: llama.cpp clamps the sum at about 6.1035e-5 [C2, summary]; MLX and Splash add 1e-20 to the denominator [C2]; fork unstated. Irrelevant unless all ten sigmoids underflow. CHOSEN: `max(sum, 1e-20)`.
- Fork default for `router_bias_space` is `"logit"`; Nano sets `"score"`. [C3]
- Input of the routed path: `x_sc` feeds both the router and `routed_expert_down_proj`; `x_ffn` feeds only the shared expert. [C3+]
- Latent norm placement, two variants:
  - (a) ONE RMSNorm after the weighted sum, weight `routed_expert_norm.weight` applied directly, eps 1e-5: fork module code (`MistralLatentMoE`) [C3], MLX, llama.cpp, Splash [C2]. This is the block above.
  - (b) per-route RMSNorm BEFORE the weighted sum, with weight `(w + gain_center)`: fork `fused_moe/post_expert_norm.py` [C3: kernel read]. Its caller was not found; `routed_experts.py` (partly read) does not call it.
  - PREFERRED: (a). Reason: it is the module-level code path, all four ports agree, and the checkpoint tensor name matches it; (b) is a kernel with no located call site.
- Expert input activation (`lat`), two variants:
  - (a) bf16, not quantized: Splash [C2]; the fork code that was read shows no quantization either (`routed_experts.py`, partly read, passes the input straight to the quantized-weight apply; the routed dequant produces bf16 weights) [C3, partial read].
  - (b) dynamic MXFP8 on the expert input: suggested only by the fork's config names ("... MXFP4 ... MXFP8 routed experts") [C1]. The GEMM call site for the packed-MXFP4 path was not read.
  - PREFERRED: (a), because it is what the code that was read does; (b) rests on a name. Keep a switch.
- Rounding points, Splash Metal [C2]: router logits and weights fp32; `W1 lat` rounded to bf16, `clampsq`, rounded to bf16; each `o_k` rounded to bf16; `mix` summed in fp32 from bf16 `o_k` then rounded to bf16 before the RMSNorm; `routed + shared` summed in fp32 then rounded to bf16. The fork's rounding inside its fused expert kernel is unread. CHOSEN: the Splash rounding points when emulating bf16; otherwise fp32 throughout.

---

## 7. Sublayer `-`: dense FFN, and activations

```
[C3+]
u_ffn = ffn.ffn.w2 @ clampsq( ffn.ffn.w1 @ x_ffn )          # 3072 -> 12288 -> 3072, no bias, no gate branch
clampsq(z) = relu(16 * tanh(z / 16))^2                       # bounded by 256
```

- Width 12288: [C2] (L1 converter, X `DenseFFN`, S shape asserts); [C1] in the fork reports.
- The activation and its scale come from `hidden_act="clamped_relu2"` and `activation_tanh_clamp_scale=16.0` [C3: V-cfg]; llama.cpp loads `relu_clamp = 16.0` [C2]. That the dense FFN uses the same function as the experts is read in MLX [C2] and follows from the single `hidden_act` in the fork.
- Rounding variants in the fork [C3]:
  - Triton path: fp32 through tanh, relu and square, then round. (revision-1 read)
  - torch path (`clamped_relu2`, re-read in the gap round): tanh in fp32, CAST to the input dtype (bf16), then relu, then square.
  - One gap report recommends the bf16 rounding point "to match vLLM"; it read only the torch path. Which path the reference serving run takes is not established.
  - CHOSEN: fp32 throughout, round at the end (Triton path); offer the torch-path rounding as a switch. The difference is one bf16 rounding of a value bounded by 16.
- Splash computes `(16*tanh(relu(z)/16))^2`, which is identical, and rounds to bf16 before and after the activation. [C2]

---

## 8. Final norm, unembedding, MTP

### 8.1 Head

```
[C3+]
hN     = RMSNorm( sum_s sigmoid(wide_residual_readout.read_logit[s]) * S[s];  norm.weight, 1e-5 )
logits = output.weight @ hN                                 # [262144], no bias
```

- fp32 logits: `unemb_logits_in_fp32=true` is mapped to `head_dtype="float32"` [C3: V-cfg]; with that setting and a bf16 hidden state the fork's `_apply_head` projects into fp32 with fp32 accumulation [C3: V-norm]. Splash accumulates the logits in fp32 [C2]. For MLX the reports disagree (revision 1: fp32 logits; one gap report: the MLX head does not cast); this does not affect the choice. CHOSEN: widen `hN` and the weights to fp32 for the product (fork behaviour).
- Soft cap: the fork applies `logits = c * tanh(logits / c)` only when a cap `c` is configured [C3]. `softmax_tanh_gating` is null in `params.json` [C3: P] and the ML5 remap does not consume it [C3: V-cfg, read absence]; the logits processor's cap argument defaults to none; Splash has no cap step [C2]. Conclusion: no cap [C1, well supported]. CHOSEN: no cap.
- Whether `output.weight` is FP8-quantized in the reference is unknown (2.4, 2.5).

### 8.2 MTP block (draft head)

The fork's `mtp.py` (model forward and decoder-layer forward) was read in the gap round. The block below is [C3+] (V-mtp, agreeing with the L1/L2 graphs and the Splash loader) unless a line carries its own tag.

```
inputs: token id tok (the NEXT token; its embedding comes from the trunk table), hidden h [3072]
        first step: h = hN of the trunk at the last position [C1];  later steps: h = h_next of the previous step [C1]

e      = RMSNorm(tok_embeddings[tok]; mtp_norm_e.weight)             # norm_strategy "megatron": both norms applied
hh     = RMSNorm(h; mtp_norm_h.weight)                               #   ("eagle" would skip both)
x      = mtp_linear.weight @ concat(e, hh)                           # [6144] -> [3072], e FIRST, no bias
c      = RMSNorm(x; mtp_layers.0.attention_norm.weight)
a      = x + MQA(c)                                                  # single stream, plain residual, NO wide streams;
                                                                     #   own K/V cache; indexer present and used
c2     = RMSNorm(a; mtp_layers.0.ffn_norm.weight)
s      = RMSNorm(SRC; mtp_layers.0.shortcut_moe_pre_norm.weight)     # SRC: see variants below
y      = a + ( shared(c2) + routed(s) )                              # section 6 with the mtp_layers.0 tensors;
                                                                     #   s feeds BOTH the router and the down-projection
h_next = RMSNorm(y; mtp_norm.weight)                                 # fused add + norm in the fork
logits = output.weight @ h_next                                      # trunk unembedding, shared
```

Shortcut source `SRC`, two variants (a contradiction between the fork read and the ports):
- (a) `SRC = a`, the POST-attention residual `x + MQA(c)`. Fork, as paraphrased by the gap report: the post-attention norm returns the updated residual, and the shortcut norm is applied to that residual. [C3]
- (b) `SRC = x`, the block input. L1/L2 graphs (revision 1). [C2]
- PREFERRED: (b), the block input (corrected on 19 December 2026; this revision used to prefer (a)). In the fork's `mtp.py` the shortcut variable is an alias of the residual, and the fused add + norm after the attention then adds into that residual in place: variant (a) is what the code computes by accident, not what it means. An upstream pull request (vllm-project/vllm #75718, open on 19 December 2026) replaces the alias by a copy taken before the attention, which is (b) and matches the trunk, where the shortcut reads the pre-mixer streams. The detailed specification (`docs/spec/06-mtp-and-generation.md`), the engine (`src/model/mtp.cpp`) and the independent reference (`tests/mtp_iref.py`) all implement (b). A wrong choice only lowers draft acceptance: drafts are verified by the trunk.

Resolved by the fork read [C3]:
- The MTP attention is sparse MQA WITH its indexer (the layer is built with an indexer and requires a top-k). This settles the L1 (indexer used) versus L2 (dense) disagreement in favour of L1.
- The MTP MoE has no wide residual; the shortcut is enabled by the same latent-shortcut setting as the trunk.
- The MTP block has its own attention state and KV cache. A code comment says draft prefill shares the trunk's sparse-attention metadata and indexer prefill workspaces, which implies the MTP block is run over the prompt positions.

Still open (section 10, item 10): how exactly the MTP cache is populated for prompt positions (presumably the block runs on every position with `(tok_{i+1}, hN_i)` [C1]; the proposer code was not read); which trunk hidden is passed (`target_activation_layers="-1"` is not referenced in `mtp.py`; the trunk forward returns the final normed hidden, so `hN` is assumed [C1]); how `depth=3` chains the single block [C1]; `mtp.dsa.fp8_kv_cache=false`; the activation quantization of `mtp_linear`.

### 8.3 Speculative decode and verify

```
[C1] design; draft loop per L2 summary and S loader
1. Trunk step at position t -> logits_t, hN_t.  Sample x_{t+1}.
2. Draft: tok = x_{t+1}; h = hN_t
   for j in 1..3 (mtp.depth):  (logits_d, h) = MTP(tok, h);  d_j = argmax(logits_d);  tok = d_j
   (optional: stop when the draft's top probability is below a threshold)
3. Verify: run the trunk on [x_{t+1}, d_1, .., d_n] as n+1 consecutive positions, snapshotting GDP state after each.
   For i = 1..n: sample y_i from the trunk logits at the position of the preceding token with the normal sampler;
   accept while y_i == d_i.  At the first mismatch keep y_i, discard later positions:
   truncate K/V and indexer rows, restore the GDP conv window and St snapshot of the last accepted position.
```

- Output is identical to non-speculative decoding (sample-and-match), so MTP errors only reduce the acceptance rate. [C1]
- The reference's verify/accept rule was not found in any source read in either round; the rule above is the editor's design, not the reference's.
- Reported acceptance (L2 author, unverified): 63 / 48 / 37 % for 1 / 2 / 3 drafted tokens; best speedup with 1 draft.

---

## 9. Tokenizer, chat template, sampling

### 9.1 tekken.json

No report read the checkpoint's `tekken.json`; the gap round tried and failed (the download redirects to a signed URL the fetch tool could not follow). Everything about the file's contents is therefore taken from loaders, not from the file. Schema per mistral-common [C2]:

```
config:  version (string), pattern (regex for pre-splitting), default_vocab_size, default_num_special_tokens
vocab:   list of {rank:int, token_bytes: base64, token_str}
         rank i < 256 must be the single byte i; ranks are contiguous from 0
special_tokens: list of {rank:int, token_str, is_control}
model_settings_builder (v15+): allowed reasoning_effort values and default

id(special token)  = its rank                         # 0 .. num_special-1
id(regular token)  = rank + num_special               # inner vocab = default_vocab_size - num_special, truncated to that
```

- Splash's loader raises unless `version == "v15"` and `num_special_tokens == 1000`, so regular ids start at 1000 and the inner vocab has 261,144 entries (if `default_vocab_size` is 262144, which is [C1]). [C2] The fork README requires `mistral-common >= 2.0.0rc1` and names the tokenizer as tekken v15 [C3: V-readme].
- Ids asserted by Splash [C2]: `</s>` = 2, `[AVAILABLE_TOOLS]` = 5, `[TOOL_CALLS]` = 9, `[IMG]` = 10, `[IMG_BREAK]` = 12, `[IMG_END]` = 13, `[ARGS]` = 32, `[THINK]` = 34, `[/THINK]` = 35.
- Ids NOT verified by any source: `<s>` (1 by Tekken convention [C1]), `[INST]`, `[/INST]`, `[SYSTEM_PROMPT]`, `[/SYSTEM_PROMPT]`, `[MODEL_SETTINGS]`, `[/MODEL_SETTINGS]`, `[/AVAILABLE_TOOLS]`, `[TOOL_RESULTS]`, `[/TOOL_RESULTS]`. Look every control token up by string in `special_tokens`; do not hardcode; assert the nine Splash ids as a sanity check. mistral-common's built-in fallback table (3, 4, 17, 18 for the first four) applies only to files without a `special_tokens` list and version <= v7, so it is not evidence for this file [C2]. Editor's recollection (`<unk>`=0, `[INST]`=3, `[/INST]`=4) is [C1] only.
- `config.pattern`: not found. mistral-common has no default regex and reads the pattern from the file [C2]. It must come from `tekken.json`.
- "n4-v6" label: the version enum in mistral-common `main` has the members v1, v2, v3, v7, v11, v13, v15, and loading raises on any other string [C2]. The string "n4-v6" was found in no source read in the gap round. Splash, llama.cpp and the fork README all say v15. Either the label is not `config.version` or it comes from somewhere no report looked. Unresolved, but nothing supports implementing anything other than v15. CHOSEN: v15 semantics; if `config.version` is not "v15", stop with an error rather than guess. [C2]

### 9.2 Encode / decode

```
encode_text(s):                                                              [C2 structure; C1 for the tiktoken algorithm]
   pieces = regex_findall(config.pattern, s)
   for each piece (as UTF-8 bytes): start from single bytes; repeatedly merge the adjacent pair whose
       concatenation has the lowest rank in the vocab, until no adjacent pair is in the vocab
   ids = rank + num_special
```

- Read in mistral-common `tekken.py` [C2]: regular id = BPE rank + `num_special_tokens`; BOS/EOS are added only on request; the vocab is truncated to `vocab_size - num_special`; ranks 0..255 must be the single bytes; decoding an id below `num_special` yields the special string, otherwise `vocab[id - num_special]` bytes.
- Special tokens are never matched inside text (user text goes through the ordinary encoder). `"[INST]"` typed by a user encodes as ordinary bytes. Control tokens are inserted only by the template encoder. [C2: mistral-common, Splash comments]
- Decode: concatenate `token_bytes` of regular ids, then UTF-8 decode with replacement; special tokens dropped by default. For streaming, buffer incomplete UTF-8 sequences. [C2 / C1]

### 9.3 Chat template (v15 layout)

`X` in brackets are single control tokens; `{..}` is text encoded with `encode_text`, no BOS/EOS added.

```
[C2] (mistral-common v15 encoder and the llama.cpp template agree)
<s>
[SYSTEM_PROMPT]{system}[/SYSTEM_PROMPT]                              # if a system message exists
[AVAILABLE_TOOLS]{json list of tools}[/AVAILABLE_TOOLS]              # if tools; before the first user turn
[MODEL_SETTINGS]{"reasoning_effort": "<level>"}[/MODEL_SETTINGS]     # exact JSON text, one space after the colon
[INST]{user}[/INST]
{assistant text}</s>                                                 # history turns end with </s>
[INST]{user}[/INST]
...
```

- The checkpoint repo ships no `chat_template.jinja` (file list read in the gap round). The only template files are the ones in the llama.cpp PRs; the L1 template was re-read in full in the gap round and matches the layout above [C2].
- Template details read there [C2]: for a run of consecutive user messages `[/INST]` is emitted only after the last one; an optional `json_schema` entry may be added to the settings object; an assistant turn ends with `</s>` unless it is a prefix to be continued.
- Assistant history with reasoning: `[THINK]{reasoning}[/THINK]{answer}`. Tool calls: `[TOOL_CALLS]{name}[ARGS]{json args}` per call (no call id emitted). Tool results: `[TOOL_RESULTS]{content}[/TOOL_RESULTS]`. JSON is dumped with `ensure_ascii=False`.
- Generation prompt, two variants:
  - (a) nothing is appended after the final `[/INST]`. [C2: mistral-common, llama.cpp template (read absence)] The fork README's reasoning parser extracts `[THINK]...[/THINK]` from the output, which implies the MODEL emits `[THINK]` itself [C3: V-readme, C1 for the implication].
  - (b) Splash appends `[THINK]` (34) after the encoded chat, and additionally `[/THINK]` (35) when thinking is off. Thinking is on when the request enables it or the effort is not "none". [C2: read in the gap round]
  - PREFERRED: (a), because two independent sources agree and it matches the vendor serving stack; (b) is one port's way of forcing or suppressing reasoning. Offer (b) as an opt-in "no thinking" mode.
- The model emits `[THINK]...[/THINK]` before the answer when reasoning; strip or surface it. [C3 README: `--reasoning-parser mistral`]
- reasoning_effort: allowed `low`, `high`, `max` [C2+C3 README]. Splash maps other spellings: minimal/low -> low, medium/high -> high, xhigh/max -> max [C2].
- reasoning_effort DEFAULT, conflict (unresolved; revision 1 chose `high`):
  - `low`: the fork README says the field defaults to "low" when omitted [C3: V-readme]; Splash sends `low` when thinking is off [C2].
  - `high`: the llama.cpp template falls back to `high` [C2]; revision 1 also reported the model card as saying `high` (not re-read in the gap round).
  - The authoritative value is `model_settings_builder` in `tekken.json`, which is unread.
  - PREFERRED: `low`. Reason: the README is the only statement about what the reference serving stack does when the field is omitted, and it ranks above a port's template. This reverses the revision-1 choice. Always emit the `[MODEL_SETTINGS]` block explicitly and expose the level as a setting, so that the default is a one-line change once `tekken.json` is read.
- Position of `[MODEL_SETTINGS]`: llama.cpp emits it once after system/tools, in front of the first user message; mistral-common attaches tools and settings to the first user message. Identical when the conversation starts system -> user.

### 9.4 Sampling and stop

```
temperature = 1.0, top_p = 1.0, min_p = 0.005                         [C3 README, model card]
min_p: drop tokens with p < min_p * max_p, renormalize                [C1-std]
stop on </s> (id 2)                                                   [C2]
```

The fork README warns that `top_p = 0.95` can cause endless generations. Context limit 1,048,576 tokens.

---

## 10. Open questions (ordered by damage from a wrong guess)

Only what is STILL unknown after the gap round. Each item says what is unknown, what the spec does meanwhile, and how to close it. Items resolved in the gap round are listed in section 11, not here.

1. **On-disk dtypes: no safetensors header was read.**
   - Unknown: the dtype of `<X>.weight` for the qscale-bearing linears (BF16 expected, 2.4 A; F8_E4M3 possible, 2.4 B); the dtype of `qscale_weight` (U8 E8M0 or F32 power of two) and its actual shape; the dtype of expert `weight_scale`; the raw dtypes of the logits, `A_log`, `dt_bias`, `router_biases`, `gate.weight` and the norm weights; whether `output.weight` has a `qscale_weight`.
   - Meanwhile: dispatch on the header dtype with both 2.4 variants implemented. Without the dispatch a wrong assumption gives garbage; with it the failure is loud.
   - Close: read the four shard headers locally (8-byte length + JSON).

2. **Tokenizer file: `tekken.json` was not read.**
   - Unknown: `config.pattern` (the pre-split regex; no default exists); `config.version` and where the "n4-v6" label comes from; `default_vocab_size`; the ids of `<s>`, `[INST]`, `[/INST]`, `[SYSTEM_PROMPT]`, `[/SYSTEM_PROMPT]`, `[MODEL_SETTINGS]`, `[/MODEL_SETTINGS]`, `[/AVAILABLE_TOOLS]`, `[TOOL_RESULTS]`, `[/TOOL_RESULTS]`; the `model_settings_builder` block (allowed efforts and default).
   - Meanwhile: v15 semantics, every control token looked up by string, nine Splash-asserted ids used as a sanity check (9.1).
   - Close: read the file locally. A wrong pattern or id gives well-formed but wrong prompts.

3. **GDP conv tap order at kernel level (4.1).**
   - Unknown: that `Wc[c][3]` multiplies the current token. The structure is read in two ports; the direction is inferred from the cross-correlation convention. Not read: the fork's causal-conv update, `ggml_ssm_conv`.
   - Meanwhile: tap 3 = current token.
   - Close: one numerical comparison against the MLX port on random input, or read either kernel. Wrong order is silent and corrupts all 32 GDP layers.

4. **Activation quantization beyond the two fused sites, and unmeasured drift (2.4, 2.5, 6, 8.1).**
   - Unknown: the input-quantization rule inside the fork's MXFP8 linear (sites: `*` `wq/wk/wv/wo`, dense and shared `w2`, `indexer.wq_b`, `mtp_linear`); whether routed-expert inputs are MXFP8 or bf16 in the fork; whether the unembedding is quantized; the rounding mode of the fork's weight cast to E4M3 (RNE assumed).
   - Unmeasured by any source: the logit drift from skipping activation quantization, and from weight rounding 2.4 A1 versus A2.
   - Meanwhile: fused rule at dense `w1` and shared `w1` only (switch, default off); bf16 expert inputs; A1 weights.
   - Close: read the ModelOpt MXFP8 linear and the packed-MXFP4 GEMM call site; compare logits against a fork run.

5. **FP8 KV cache in the trunk (5.4).**
   - Unknown: whether, in the fork's default FP8 mode, the current token's own K/V is read back rounded; how `dsa.fp8_kv_cache` (true for the trunk, false for MTP) relates to the serving flag; the fork's sparse-MQA files were not re-read in the gap round.
   - Meanwhile: bf16 K/V (a mode the fork supports), FP8 rows as a switch.

6. **GDP fast paths in the fork (3.5, 4.2, 4.5).**
   - Unknown: the default query scale of the chunked prefill kernel; exact equivalence of chunked prefill to the per-token recurrence; numerical identity of the fused decode-prep kernel; where (or whether) llama.cpp applies the `128^-0.5` scale.
   - Meanwhile: sequential recurrence with the scale on q.
   - Close: read FLA `ops/chunk.py` and `gdp_decode_prep.py`. Note the weak observability of the scale (4.2).

7. **Indexer in the reference, contexts above 2048 keys only (5.3).**
   - Unknown: the DeepGEMM logits formula (ReLU and head sum are read only in the MLX decode branch); the MLX prefill `head_sum`; whether the fork's generic rotary step is active for Nano; the key scale format in the FP8 indexer (fp32 or E8M0); the top-k tie-break in every implementation; whether the fork forces the current token into the selected set.
   - Meanwhile: MLX formula, no rotary step, lower index wins ties, no forced key.

8. **Default `reasoning_effort` (9.3).**
   - Unknown: the real default. Fork README says `low`; llama.cpp template and (per revision 1) the model card say `high`; the deciding `model_settings_builder` is in the unread `tekken.json`.
   - Meanwhile: `low`, always emitted explicitly, configurable.

9. **Routed-expert kernel in the fork (6, 7).**
   - Unknown: the bf16 rounding points inside the fork's expert kernel; whether anything calls `post_expert_norm.py` (per-route norm before the weighted sum); which `clampsq` rounding path (Triton or torch) the reference serving run takes; the top-10 tie rule (not re-read in the fork; undefined in the ports).
   - Meanwhile: one norm after the sum, Splash rounding points, fp32 `clampsq`, lower index wins.

10. **MTP (8.2, 8.3). Affects speed only.**
    - Unknown: the shortcut source (post-attention residual per the fork read, block input per the ports; 8.2); which trunk hidden the head consumes (`target_activation_layers="-1"`); how `depth=3` chains the block; how the MTP cache is filled for prompt positions; the reference's verify/accept rule; the meaning of `mtp.dsa.fp8_kv_cache=false`; input quantization of `mtp_linear`.
    - Meanwhile: variant (a) for the shortcut, `hN` as the hidden, sample-and-match verification.

11. **Minor, low damage.**
    - `quantization.quantize_kv_a` and `wide_residual.wide_embedding`: no code reference found; assumed to have no effect.
    - MXFP4 scale byte 0: `2^-127` (fork routed dequant) or 0 (bit pattern); numerically irrelevant (2.3).
    - The checkpoint index was read only up to its first ~40k characters: the complete set of qscale-bearing tensors, the indexer tensors of all 8 `*` symbols and the "44 of 72 indices" count are to be confirmed by the loader's own asserts.

Suggested validation: implement with fp32 streams and no activation quantization; check item 3 and the q scale (item 6) with unit tests against the MLX port; check that a short greedy completion is coherent; then compare logits against a port on the same prompt before enabling the parity switches (2.4 A1 rounding, 2.5, 5.3 FP8, 5.4 FP8).

---

## 11. Revision log

Revision 2 integrates three gap-resolution reports (FP8 / names / activation sites / GDP / MTP; tokenizer / config / sharing / expert rounding / flags; conv taps / FP8 KV / indexer / chat defaults).

Resolved and removed from section 10:
- Tensor names and the `layers.(p-1)` convention for `E` blocks; `writer.discount.retention_logit` spelling (2.1, 2.2).
- params.json to config mapping: `norm_eps`, `head_dtype`, `max_forget`, activation scale; `softmax_tanh_gating` is null; `residual_in_fp32` is absent (1.1, 3.2, 8.1).
- DSA sharing list: 72 per-symbol entries, all 8 `*` blocks sparse with their own indexer (5.5).
- Flags `shortcut_moe_pos1`, `expert_latent_rms_norm`, `match_nope`, `mtp.norm_strategy` (1.1).
- The exact dynamic-MXFP8 rule and the two fused sites (2.5); which linears carry FP8 scales (2.4).
- MXFP4 nibble order, now read in the fork (2.3).
- MTP block structure, indexer use and unembedding sharing, now read in the fork (8.2).
- Indexer score formula as implemented by the ports, and "current token is an ordinary key" in the ports (5.3).

Choices changed:
- Default `reasoning_effort`: `high` -> `low` (9.3).
- MTP shortcut source: block input -> post-attention residual, with a caveat (8.2). REVERTED on 19 December 2026 to the block input: the post-attention reading reproduced an aliasing defect of the fork (8.2).
- Indexer top-k ties: unspecified -> lower index wins (5.3).
- Routed-expert input: revision 1 assumed dynamic MXFP8 [C1]; now bf16 preferred, MXFP8 kept as a variant (section 6).

Tags lowered or claims withdrawn:
- Conv tap direction: was [C2]; now [C2] for the structure and [C1] for the direction (4.1).
- Router tie rule: was covered by a [C3+] block tag; now [C3] at best (6).
- The size check no longer supports 2.4 variant A; it is inconclusive (2.3).

Contradictions kept as explicit variants with a stated preference: 2.3 (scale byte 0), 2.4 (A1/A2 weight rounding), 5.3 (indexer rotary step), 5.4 (KV row format), section 6 (latent norm placement; expert input quantization), section 7 (`clampsq` rounding), 8.2 (MTP shortcut source), 9.3 (generation suffix; default effort).
