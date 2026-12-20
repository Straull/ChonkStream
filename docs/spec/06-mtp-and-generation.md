# 06 - MTP head (multi-token prediction), speculative decoding, sampling

Scope: text-only autoregressive inference of Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview).
This section specifies the MTP draft head, how drafts are chained, how the trunk verifies them,
what must be rolled back, the sampler, stop conditions, and the full decode loop.

Sources. `A:` = Mistral's vLLM fork (authoritative), `B:` = llama.cpp branch pr35025 (cross-check).
Paths are repo-relative. Tags: **[A]** read in the fork, **[B]** read in llama.cpp, **[A+B]** both agree,
**[GUESS]** my inference (reason given). Blocks that are specified in other sections (RMSNorm numerics,
DSA sparse attention + indexer, latent MoE, FP8/MXFP4 weight formats, wide-residual readout) are referenced
by name and only the MTP-specific deltas are given here.

Path abbreviations after first use: `mtp.py`, `model.py`, `moe.py`, `gdp.py`, `sparse_mqa.py`, `fp8_scales.py`
are under `A: vllm/models/mistral/mistral_large5/nvidia/`; `configs/mistral.py` is
`A: vllm/transformers_utils/configs/mistral.py`; `sample/...` is `A: vllm/v1/worker/gpu/sample/...`;
`nemochonk.cpp` is `B: src/models/nemochonk.cpp`; `nemochonk.py` is `B: conversion/nemochonk.py`.

Constants used below (Nano): `D = 3072`, `V = 262144`, `norm_eps = 1e-5`, attention `n_heads = 16`,
`head_dim = 256`, `n_kv_heads = 1`, MoE `E = 512`, `top_e = 10`, `latent = 768`, `expert_hidden = 4096`,
`routed_scale = 3.16`, `K` = number of draft tokens per round (recommended 3).

---------------------------------------------------------------------------------------------------

## 1. Summary of what the MTP head is

- One extra transformer block ("draft head") that is **not** part of the 72 trunk sublayers. It is a
  sequential, EAGLE-style drafter: the *same* module is applied once per draft token, feeding its own
  output hidden state back in. `n_predict = 1` in the derived draft config; the comment there says the
  single shared module is repeated `num_speculative_tokens` times.
  **[A]** `A: vllm/transformers_utils/configs/mistral.py:886-900`
- It owns: one input projection (`mtp_linear`), three RMSNorms (`mtp_norm_e`, `mtp_norm_h`, `mtp_norm`),
  one block `mtp_layers.0.*` (DSA attention with its own indexer + latent shortcut MoE).
- It **shares** with the trunk: the token embedding table (`tok_embeddings.weight`) and the unembedding
  (`output.weight`). It has no embeddings / lm_head of its own.
  **[A]** `A: vllm/models/mistral/mistral_large5/nvidia/mtp.py:303-304, 360-366, 437-438`,
  `A: vllm/v1/worker/gpu/spec_decode/eagle/utils.py:117-170`;
  **[B]** `B: src/models/nemochonk.cpp:305, 348` (uses `model.tok_embd`, `model.output`). **[A+B]**
- It runs on a **single residual stream** (`num_residual_streams = 1`, `uses_wide_residual=False`): none of
  the wide-residual read/write/retention parameters exist for the MTP block.
  **[A]** `A: .../configs/mistral.py:897`, `A: .../mistral_large5/nvidia/mtp.py:151-157`;
  **[B]** `B: src/models/nemochonk.cpp:98-107, 150-165` (no `hc_*` tensors when `is_mtp`). **[A+B]**
- It has **no recurrent (GDP) state**. Its only per-sequence state is an attention KV cache (plus an
  indexer key cache in [A]) and one pending 3072-vector. **[A+B]** (block type is always DSA attention:
  `A: mtp.py:141-147`, `B: conversion/nemochonk.py:42` appends block `"*E"`.)
- `depth = 3` in `params.json` is copied to `mtp_depth` and **never read again** anywhere in the fork
  (grep: only `configs/mistral.py:894` and one test). The number of drafts is the runtime option
  `num_speculative_tokens`; if unset it defaults to `n_predict = 1`.
  **[A]** `A: vllm/v1/worker/gpu/spec_decode/speculator_config.py:368-385`.
  The fork's README serves both models with `{"method": "mtp", "num_speculative_tokens": 3}` and states that
  3 speculative tokens are built into the checkpoints and recommended.
  **[A]** `A: README.md:182, 215`. So `K = 3` is the reference setting; `depth=3` is presumably the training
  unroll depth **[GUESS]** (it equals the recommended K; nothing in the code says so).
- `target_activation_layers = "-1"` is **not read** by the Mistral-Large-5 MTP path (grep: only the ML4/DSpark
  code reads that key). What the code actually feeds is the trunk's final output hidden state (section 3.1).
  **[A]**

---------------------------------------------------------------------------------------------------

## 2. Tensor inventory

Checkpoint names are the Mistral-native ones. Mapping rules: `A: .../nvidia/mtp.py:52-79` (MTP prefixes) and
`A: .../nvidia/model.py:234-273` (per-layer sub-names); `B: conversion/nemochonk.py:103-109`.
The loader accepts every tensor whose name starts with `mtp_` (`A: mtp.py:402-403`); the trunk loader skips
them (`A: model.py:278`).

Names marked (*) are confirmed by the sample tensor list or read literally in source; the others are derived
from the mapping rules by analogy with the trunk block and must be checked against the safetensors header
at load time (see OPEN QUESTIONS Q1).

| Checkpoint tensor | Shape (out, in) | Role | Source |
|---|---|---|---|
| `mtp_linear.weight` (*) (+ `mtp_linear.qscale_weight` (*)) | [3072, 6144] | input projection, no bias | [A] `mtp.py:66-67, 235-242`; [B] `nemochonk.cpp:103` `{2*n_embd, n_embd}` |
| `mtp_norm_e.weight` (*) | [3072] | RMSNorm on token embedding | [A] `mtp.py:70-71, 229-231`; [B] `nemochonk.cpp:104` |
| `mtp_norm_h.weight` (*) | [3072] | RMSNorm on incoming hidden state | [A] `mtp.py:72-73`; [B] `nemochonk.cpp:105` |
| `mtp_norm.weight` (*) | [3072] | final RMSNorm of the head | [A] `mtp.py:68-69, 268`; [B] `nemochonk.cpp:106` (`shared_head_norm`) |
| `mtp_layers.0.attention_norm.weight` | [3072] | pre-attention RMSNorm | [A] `model.py:245-246`; [B] `nemochonk.cpp:97` |
| `mtp_layers.0.attention.wq.weight` (+ `.qscale_weight` (*)) | [4096, 3072] | Q, 16 heads x 256 | [B] `nemochonk.cpp:131` |
| `mtp_layers.0.attention.wk.weight` | [256, 3072] | K, 1 KV head | [B] `nemochonk.cpp:132` |
| `mtp_layers.0.attention.wv.weight` | [256, 3072] | V, 1 KV head | [B] `nemochonk.cpp:133` |
| `mtp_layers.0.attention.wo.weight` | [3072, 4096] | output projection | [A] `model.py:255-256`; [B] `nemochonk.cpp:134` |
| `mtp_layers.0.attention.indexer.wq_b.weight` [512, 3072]; `.indexer.wk.weight` [128, 3072]; `.indexer.weights_proj.weight` [4, 3072]; `.indexer.q_input_norm.{weight,bias}` [3072]; `.indexer.k_norm.{weight,bias}` [128] | as trunk DSA indexer (4 heads x 128); the two norms are **LayerNorm** (weight + bias, eps 1e-6), not RMSNorm | top-k selector | [A] `mtp.py:405-417` (`wk` + `weights_proj` are stacked into one `wk_weights_proj` module), `A: .../nvidia/indexer.py:585-626`; [B] names `B: gguf-py/gguf/tensor_mapping.py:3532-3536`, loaded at `nemochonk.cpp:136-142` (weight + bias for both norms), unused by the MTP graph |
| `mtp_layers.0.ffn_norm.weight` | [3072] | pre-FFN RMSNorm (shared-expert input) | [A] `model.py:247-248`; [B] `nemochonk.cpp:149` |
| `mtp_layers.0.shortcut_moe_pre_norm.weight` | [3072] | RMSNorm of the shortcut (router + routed-expert input) | [A] `model.py:249-250`, `mtp.py:61-65`; [B] `nemochonk.cpp:167` |
| `mtp_layers.0.gate.weight` | [512, 3072] | router | [A] `model.py:263-272`; [B] `nemochonk.cpp:168` |
| `mtp_layers.0.router_biases` | [512] | load-balancing bias (score space) | [A] `model.py:266`; [B] `nemochonk.cpp:169` |
| `mtp_layers.0.routed_expert_down_proj.weight` | [768, 3072] | latent down | [A] `fp8_scales.py:27`; [B] `nemochonk.cpp:170` |
| `mtp_layers.0.routed_expert_up_proj.weight` | [3072, 768] | latent up | [B] `nemochonk.cpp:171` |
| `mtp_layers.0.routed_expert_norm.weight` | [768] | RMSNorm in latent space | [B] `nemochonk.cpp:172` |
| `mtp_layers.0.experts.{0..511}.w1.weight` + `.weight_scale` | [4096, 768] each, MXFP4 | routed expert up | [B] `conversion/nemochonk.py:150-157`, `nemochonk.cpp:173` |
| `mtp_layers.0.experts.{0..511}.w2.weight` + `.weight_scale` | [768, 4096] each, MXFP4 | routed expert down | same, `nemochonk.cpp:174` |
| `mtp_layers.0.shared_experts.w1.weight` | [4096, 3072] | shared expert up | [B] `nemochonk.cpp:175` |
| `mtp_layers.0.shared_experts.w2.weight` | [3072, 4096] | shared expert down | [B] `nemochonk.cpp:176` |
| `tok_embeddings.weight` (trunk) | [262144, 3072] | token embedding, reused | [A] `model.py:282-283` |
| `output.weight` (trunk) | [262144, 3072] | unembedding, reused | [A] `model.py:286-287` |

Weight precision of the head:
- Linears carrying a `.qscale_weight` companion are FP8-E4M3 block-scaled exactly like trunk linears (the
  MTP loader goes through the same `prepare_ml5_weights` path). **[A]** `A: mtp.py:426-436`.
  Cross-check **[B]** `B: conversion/nemochonk.py:95-100, 131-140` (applies to `mtp_*` tensors as well, they
  are renamed first at `:124-127`): the `.weight` tensor holds the real BF16 values and `.qscale_weight` only
  defines the FP8 grid; one scale covers `block_size_in = 32` consecutive **input** columns of one output row
  (scale repeated along dim 1 of the (out, in) matrix); the weight is rounded to
  `round(w/s / step) * step * s` with `w/s` clamped to +-448 and `step = 2^(max(floor(log2|w/s|), -6) - 3)`.
- The two latent projections (`routed_expert_down_proj`, `routed_expert_up_proj`) are served in BF16 if the
  `mtp_*` tensors carry no FP8 weight scale for them. **[A]** `A: .../nvidia/fp8_scales.py:119-156`.
  Rule for the engine: per tensor, "has `qscale_weight` => FP8 grid; else BF16".
- Routed experts are MXFP4 with per-block scales, same packing as the trunk MoE layers. **[B]**
  `B: conversion/nemochonk.py:143-157` (the loop covers the appended MTP block).
- Size **[GUESS: arithmetic from the shapes above]**: routed experts 512 x 2 x 768 x 4096 = 3.22e9 weights
  (about 1.6 GB in MXFP4 plus scales); everything else about 79e6 weights. The 95.2B headline figure matches
  the trunk alone (28 MoE layers x 3.22e9 + about 3.4e9 dense + 1.6e9 embed/unembed), so the MTP head is an
  additional ~3.3e9 weights that only matter if MTP is enabled.

---------------------------------------------------------------------------------------------------

## 3. Exact forward of one MTP step

### 3.1 Inputs

An MTP step consumes a pair `(tok, g)` and a cache slot index:

- `g in R^3072`: a hidden state. For "true" steps it is the **trunk output hidden state** `h_p` at some
  position `p`: the vector obtained after the wide-residual readout **and** the trunk's final RMSNorm
  (`norm.weight`, eps 1e-5) - i.e. exactly the vector the trunk multiplies by `output.weight` to get logits.
  **[A]** trunk returns `wide_residual_readout.read_normed(streams, norm)` (`A: .../nvidia/model.py:827-831`),
  the runner passes that tensor to the drafter unless the model defines `get_mtp_target_hidden_states`
  (`A: vllm/v1/worker/gpu/spec_decode/utils.py:22-38`) and the ML5 model does not define it (grep).
  **[B]** `B: src/models/nemochonk.cpp:269-273` ("the MTP head reads the normed output of every token").
  **[A+B]**. For chained steps `g` is the MTP head's own previous output (section 4).
- `tok`: the token id that **follows** the position `g` belongs to (`t_{p+1}`). Its embedding is the plain
  trunk embedding row, no scaling. **[A]** `A: mtp.py:270-271, 281-282`; **[B]** `nemochonk.cpp:305`.
- `slot`: the MTP cache row this step writes (section 4.1). The model is NoPE: `positions` is deleted on
  entry (`A: mtp.py:280`), so the slot index only orders the cache; it never enters the math.

### 3.2 Per-token pseudocode

`rmsnorm(x, w, eps) = x * rsqrt(mean_i(x_i^2) + eps) * w` (elementwise `w`; eps is added to the mean square
**inside** the rsqrt; no mean subtraction, no bias). Reference numeric recipe **[A]**
`A: vllm/ir/ops/layernorm.py:10-21` (called from the `RMSNorm` class, `A: vllm/model_executor/layers/layernorm.py:36-117`):
cast `x` to FP32, `var = mean(x^2)` over the last axis, `xn = x * rsqrt(var + eps)` in FP32, then
`xn.to(w.dtype) * w` (the normalised value is rounded to the weight dtype, BF16, **before** the multiply by `w`),
result cast to the input dtype. The CUDA path is a fused kernel not re-derived here. The three MTP-level norms
(`mtp_norm_e`, `mtp_norm_h`, `mtp_norm`), the three block norms and `routed_expert_norm` all use `eps = 1e-5`
(`config.rms_norm_eps`, inherited from the trunk config by the deep copy at `A: configs/mistral.py:850-939`).
**[A]** `A: mtp.py:133-136, 230-231, 268`, `A: moe.py:277-453`.

Fused "add + norm" (`norm(x, residual)`, used at `mtp.py:180` and `mtp.py:294`) **[A]**
`A: vllm/ir/ops/layernorm.py:44-62`: `sum = x.float() + residual.float()` (FP32 add); the returned residual is
`sum` cast back to the stream dtype (BF16); the norm is computed from the **FP32** `sum` (not from the rounded
residual). So in the pseudocode below `r` is carried as BF16, but `f_in` is the norm of the unrounded FP32 `x + a`,
and `m` is the norm of the FP32 `(routed + shared) + r`.

```
mtp_step(tok, g, slot, want_logits):
  # (1) EAGLE-style input, norm_strategy = "megatron"
  e   = tok_embeddings.weight[tok]                        # [3072]
  e_n = rmsnorm(e, mtp_norm_e.weight, 1e-5)               # [A] mtp.py:283-285   [B] nemochonk.cpp:316
  g_n = rmsnorm(g, mtp_norm_h.weight, 1e-5)               # [A] mtp.py:286       [B] nemochonk.cpp:317
  z   = concat(e_n, g_n)                                  # [6144]; EMBEDDING FIRST, hidden second
                                                          # [A] mtp.py:115       [B] nemochonk.cpp:319
  x   = mtp_linear.weight @ z                             # [3072] = [3072x6144]@[6144], no bias
                                                          # [A] mtp.py:235-242, 288

  # (2) attention sub-block (pre-norm, single stream)
  a_in = rmsnorm(x, mtp_layers.0.attention_norm.weight, 1e-5)      # [A] mtp.py:174  [B] nemochonk.cpp:322
  q = wq @ a_in  -> [16, 256];  k = wk @ a_in -> [1, 256];  v = wv @ a_in -> [1, 256]
  append (k, v) to MTP-KV at row `slot`   (and the indexer key, [A] only)
  a = wo @ MQA(q, K[0..slot], V[0..slot], scale = 256^-0.5 = 1/16, causal, NoPE)   # -> [3072]
                                                          # [A] sparse_mqa.py:796-813 (scale, 1 KV head)
                                                          # [B] nemochonk.cpp:324-327 (1/sqrt(n_embd_head_k))
  r = x + a                                               # [A] mtp.py:180 (fused add+norm)  [B] nemochonk.cpp:329

  # (3) latent MoE with shortcut
  f_in = rmsnorm(r, mtp_layers.0.ffn_norm.weight, 1e-5)                 # shared-expert input
  s_in = rmsnorm(x, mtp_layers.0.shortcut_moe_pre_norm.weight, 1e-5)    # NOTE: block INPUT x, not r
                                                          # [A] mtp.py:178, 183-185  [B] nemochonk.cpp:332-334
  router_logits = gate.weight @ s_in                      # [512], fp32
  lat   = routed_expert_down_proj.weight @ s_in           # [768]
  lat   = routed_experts(lat, router_logits)              # top-10 of 512, see MoE section
  lat   = rmsnorm(lat, routed_expert_norm.weight, 1e-5)   # [768]
  routed = routed_expert_up_proj.weight @ lat             # [3072]
  shared = shared_experts.w2 @ act(shared_experts.w1 @ f_in)            # [3072]
                                                          # [A] moe.py:431-453   [B] nemochonk.cpp:189-214
  y = r + routed + shared                                 # [A] mtp.py:188-189, 294  [B] nemochonk.cpp:335

  # (4) head norm; this ONE vector is both the logits input and the fed-back hidden state
  m = rmsnorm(y, mtp_norm.weight, 1e-5)                   # [A] mtp.py:293-297   [B] nemochonk.cpp:338-340
  if want_logits:
      logits = output.weight @ m                          # [262144], accumulate in fp32
                                                          # [A] mtp.py:399-400   [B] nemochonk.cpp:348
  return m, logits
```

Meaning of `norm_strategy` **[A]** `A: mtp.py:226-233, 283-286`: the code knows two values. `"megatron"`
(Nano) creates `norm_e` and `norm_h` and applies them to the token embedding and to the incoming hidden state
before the concat; `"eagle"` (the code default when the key is absent) creates neither and concatenates the raw
embedding and raw hidden state; anything else raises. Everything after `mtp_linear` (block, final `mtp_norm`)
is the same for both. In [B] the two norms are loaded unconditionally and always applied
(`B: nemochonk.cpp:104-105, 316-317`).

Notes on (3), all identical to a trunk MoE sublayer except for the inputs:
- routing: `keys = sigmoid(router_logits) + router_biases` (bias in score space), take the 10 largest keys,
  weights `w_j = sigmoid(router_logits_j) / sum_{selected} sigmoid(.) * 3.16`.
  **[A]** `A: .../nvidia/moe.py:154-192`.
- activation in every expert (routed and shared): `act(u) = relu(16 * tanh(u / 16))^2`. Rounding differs
  between the two [A] code paths: the **shared expert** kernel loads `u` as FP32, does tanh-clamp, ReLU **and
  the square in FP32**, and only then casts to the output dtype (`A: .../nvidia/mlp.py:17-35`); the
  **routed-expert** reference fallback does the tanh-clamp in FP32, casts to the input dtype (BF16) and then
  applies ReLU and the square in BF16 (`A: moe.py:195-199`). **[A]**; **[B]** `nemochonk.cpp:26, 201`
  (`relu_clamp = 16`, `LLM_FFN_RELU_SQR`), `B: src/llama-graph.cpp:2214-2219, 2334-2337, 2760-2761`
  (scale by 1/16, tanh, scale by 16, relu, square; F32 throughout). FFNs have no bias and no gate branch.
- tie-break / NaN in routing **[A]** `A: moe.py:51-102, 154-192`: router logits and biases are FP32; a NaN key
  is treated as +inf; equal keys resolve toward the lower expert index.
- the router input and the latent down-projection input are the *same* tensor `s_in`
  (`mlp(normed_ffn, routed_in, routed_in)`). **[A]** `A: mtp.py:188`.
- order of the final additions in [A] is `(routed + shared)` first, then `+ r` inside the fused add+norm
  (`A: mtp.py:189, 294`); [B] computes `shared + up(lat)` then `+ r` (`B: nemochonk.cpp:213, 335`).
  Same set of three terms; only the float addition order of routed/shared differs.

Differences from a trunk block: (i) no wide residual: plain `+` with coefficient 1, no read/write/retention
gains; (ii) the shortcut is the block input `x` itself; (iii) the indexer is always the block's own ("F"
pattern, no sharing: `A: configs/mistral.py:904-907, 924`); (iv) one final norm `mtp_norm` instead of the
readout + `norm`; (v) logits: no bias, no soft-cap (`softmax_tanh_gating` absent), scale 1
(`A: mtp.py:367-370`, `A: vllm/model_executor/layers/logits_processor.py:112-124`).

Logits dtype: `unemb_logits_in_fp32 = true` maps to `head_dtype = "float32"`; the head matmul takes the
BF16 hidden and BF16 `output.weight` and accumulates directly into FP32. The same logits processor config
applies to trunk and draft. **[A]** `A: configs/mistral.py:636-637`, `A: logits_processor.py:162-177`.

### 3.3 Attention variant: [A] sparse, [B] dense

- **[A]** The MTP attention is the same `MistralSparseMQAAttention` as trunk `*` layers, constructed with
  `has_indexer=True`, `index_topk = 2048`, 4 indexer heads x 128, `indexer_norm_eps = 1e-6`, FP8 indexer
  key cache, no SSMax. The indexer input is the same normed vector `a_in`.
  `A: mtp.py:141-147`, `A: configs/mistral.py:908-926`, `A: sparse_mqa.py:796-813`.
- **[B]** The MTP graph uses plain dense causal attention over its own KV cache and ignores the loaded
  indexer tensors. Stated rationale: drafts are verified by the trunk, so a wider selection only changes the
  acceptance rate. `B: src/models/nemochonk.cpp:284-285, 324-327`.
- Which matches the checkpoint: [A] (the head was trained/served with top-2048 selection). For a context of
  at most 2048 MTP rows the two are the same computation: **[B]** states and implements this for its trunk
  DSA layers (dense path whenever `n_kv <= indexer_top_k`, "with at most top-k cells every visible cell is
  selected", `B: src/models/nemochonk.cpp:396-405`); on the [A] side it is still a **[GUESS]** (top-k over
  <= k candidates selects all of them; the [A] indexer kernel was not opened for this section, see Q6).
  Beyond that, [B]'s dense attention is a legal
  approximation: **nothing the MTP head computes can change the output distribution** (section 5), only the
  acceptance rate. This is the main exploitable property of the whole head: it may be run at reduced
  precision, with dense or sparse attention, or with an approximate argmax.
- KV cache precision of the head: `mtp.dsa.fp8_kv_cache = false` (the trunk has `true`). The fork copies the
  flag to `dsa_fp8_kv_cache` (`A: configs/mistral.py:927-928`) and **nothing reads it** (grep over `vllm/`:
  the only reader of a similarly named field is `dsa_fp8_kv_cache_scale_floor`, `A: sparse_mqa.py:502`).
  What the reference stack actually does **[A]**: the attention picks FP8 storage iff the cache dtype string is
  `"fp8_ds_mla"` (`A: sparse_mqa.py:471`); the target's `cache_dtype == "auto"` is rewritten to `"fp8_ds_mla"`
  whenever the target config has `index_topk` (`A: vllm/model_executor/models/config.py:2121-2130`,
  `A: README.md:213`); and the draft model inherits the target's KV-cache dtype unless the speculative config
  sets its own `kv_cache_dtype` (`A: vllm/config/speculative.py:434-441, 516-519, 1966-1977`). So with the
  README serve command the MTP K/V rows are stored in the **same FP8 (`fp8_ds_mla`) format as the trunk DSA
  layers**, despite `fp8_kv_cache = false` in `params.json`. (Config chain read; the draft layer's cache
  allocation site was not traced further.) For the engine this is a free choice: FP8 rows reproduce the
  reference acceptance rate most closely, unquantized BF16/FP32 rows are equally legal (acceptance rate only,
  section 5). See Q3.
- [A] also points the draft block's top-k index buffer at the target's buffer
  (`A: vllm/v1/worker/gpu/spec_decode/eagle/utils.py:159-168`); this is buffer reuse only (the MTP indexer
  recomputes its own selection, `index_topk_pattern = ["F"]`), not index sharing.

---------------------------------------------------------------------------------------------------

## 4. Chaining the drafts

### 4.1 Index convention

Tokens `t_0, t_1, ...` (`t_0` = BOS); trunk hidden `h_p` = normed output at position `p` (predicts `t_{p+1}`).
MTP **slot p** is defined by the true pair `(tok = t_{p+1}, g = h_p)`:

```
x_p = mtp_linear([norm_e(E[t_{p+1}]) ; norm_h(h_p)])        m_p = MTP(x_p | MTP-KV slots 0..p)
logits_mtp(p) = output.weight @ m_p   predicts  t_{p+2}
```

**[A]** `A: vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py:352-354` ("The output hidden state at
position P and the token id at P+1 are used to draft the token at P+2"); the input-id shift is done in
`_prepare_prefill_inputs_kernel` (same file, 442-522): row `q+i-1` receives the target's input id of row
`q+i`, and the last valid row receives the last sampled token (or the next prompt token under chunked prefill).

**[B]** uses the same pairing but labels the row with the token's position (`p+1`):
`B: common/speculative.cpp:2004, 2190-2227`. Because the model is NoPE, the label is immaterial.
One real difference: [B] also creates a row for `t_0`, paired with an all-zero hidden vector
(`pending_h` is zero-initialised, `speculative.cpp:2093, 2222-2224`); [A] has no such row (its first row is
`(t_1, h_0)`). [A] matches the reference serving stack; the extra row only perturbs the draft's attention
context (acceptance rate), never the output.

### 4.2 MTP cache must cover the whole sequence

The MTP attention attends over MTP rows of **all** earlier positions, so the head must be run over every
prompt position too ("draft prefill"), not just at generation time:

- **[A]** after every trunk step the speculator runs the head over *all* rows of that trunk batch, reusing the
  trunk's batch layout / attention metadata, then samples only from the last valid row.
  `A: target_dependent_ar/speculator.py:142-147, 164-174, 184, 237-246, 339-389`.
  With `num_speculative_tokens == 0` the pass still runs "only to keep the drafter KV in sync" (`:370-372`).
- **[B]** `process()` is a hook on every target batch that decodes the same tokens into the draft context
  with the hidden states shifted by one row. `B: common/speculative.cpp:2155-2259`; a warning is printed if
  the draft context did not see every prompt position (`:2146-2152`).

Cost consequence: prompt prefill costs one extra MTP block per prompt token (about 2.4% of a trunk token,
section 8) and one extra K/V row (2 x 256 values) per token per sequence.

### 4.3 Recurrence over draft steps (K drafts)

State at the start of a round: `P` = last position whose input token is final and has been through the trunk;
`h_P`; `s = t_{P+1}` = the newest sampled token (not yet through the trunk); MTP slots `0..P-1` final.

```
(m, lg) = mtp_step(tok = s,       g = h_P, slot = P,       want_logits = true)   # true pair -> slot P is final
d_1     = draft_sample(lg)                                                      # candidate for t_{P+2}
for k = 2..K:
    (m, lg) = mtp_step(tok = d_{k-1}, g = m, slot = P+k-1, want_logits = true)   # speculative pair
    d_k     = draft_sample(lg)                                                  # candidate for t_{P+k+1}
```

- The fed-back hidden state is the head's own **post-`mtp_norm`** output `m` of the previous step - the same
  vector that produced that step's logits (the model returns a single tensor; the speculator uses it for
  both). It goes through `mtp_norm_h` again on entry.
  **[A]** `A: target_dependent_ar/speculator.py:330-337, 384-387, 426-439` and `_update_draft_inputs_kernel`
  (same file, 619-689); **[B]** `B: nemochonk.cpp:337-340`, `B: common/speculative.cpp:2383, 2439-2440`. **[A+B]**
- The fed-back token is the draft just produced; the slot advances by one per step; each step is a one-row
  decode that appends one KV row. **[A]** `_prepare_decode_inputs_kernel` (same file, 564-616: input id =
  `draft_tokens[:,0]`, position `min(P+1, max_model_len-1)`, `seq_len = target_seq_len - num_rejected + 1`),
  loop `for step in range(1, num_speculative_steps)` in
  `A: vllm/v1/worker/gpu/spec_decode/autoregressive/speculator.py:243`.
- What the MTP attention sees at chain step k: MTP rows `0..P` (true pairs) plus rows `P+1..P+k-1`
  (speculative pairs written earlier in this round) plus its own row.
- Speculative rows `P+1..P+K-1` are **not** kept: in the next round those slots are recomputed from true
  pairs and overwritten (section 6.3).
- The fork warns that K > 1 re-runs the same layer and may lower the acceptance rate of later drafts.
  **[A]** `A: vllm/v1/worker/gpu/spec_decode/mtp/config.py:94-103`.

### 4.4 Draft sampling

- **[A] default** `draft_sample_method = "greedy"`: `d_k = argmax(lg)`; the draft distribution is treated as
  one-hot by the verifier. `A: vllm/config/speculative.py:696-702`,
  `A: vllm/v1/worker/gpu/spec_decode/speculator.py:614-661`.
  Optional `"probabilistic"`: Gumbel-max sample of `softmax(lg / T_draft)` with
  `T_draft = draft_temperature_scale * T` (floored; `A: vllm/v1/worker/gpu/sample/states.py:66-72`), the
  pre-temperature draft logits being cached for the ratio test; draft sampling applies temperature only, never
  top-k / top-p / min-p (`A: spec_decode/speculator.py:734-738`). The reference serve command sets neither
  option, so greedy drafting is the reference behaviour (`A: README.md:182`).
- **[B]** draft sampler chain is top-k 10 only; greedy mode takes the top candidate; drafting stops early for
  a sequence when the top candidate's probability is below `p_min` (confidence gate).
  `B: common/speculative.cpp:2054-2058, 2394-2402`.

---------------------------------------------------------------------------------------------------

## 5. Verification by the trunk

### 5.1 Verify batch

The trunk runs **one forward over K+1 consecutive positions** `P+1 .. P+K+1` with inputs `[s, d_1, ..., d_K]`,
producing `H[0..K]` (`H[j] = h_{P+1+j}`) and logits rows `L[0..K]`. Row `j` (`j < K`) verifies `d_{j+1}`;
row `K` is only used for the bonus token.
**[A]** input assembly `A: vllm/v1/worker/gpu/input_batch.py:436-494` (last sampled token at the first logits
row, drafts after it); logits for all rows `A: vllm/v1/worker/gpu/model_runner.py:1818-1819`; in the
rejection kernel the draft checked against row `i` is the input id of row `i+1`
(`A: vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py:614-616`).
**[B]** `B: common/sampling.cpp:698-730` (`idxs.size() == draft.size() + 1`).

Within the batch the trunk must behave exactly as K+1 sequential single-token decodes (causal attention
inside the batch, GDP recurrence advanced token by token). See section 6 for the state bookkeeping.

### 5.2 Acceptance rule

Let `Lp[j]` = row `j` after the sampling pipeline of section 7 (logit processors, temperature, min-p,
top-k/top-p) - the pipeline is applied to the **target** logits *before* the test
(`A: vllm/v1/worker/gpu/spec_decode/rejection_sampler.py:268-321`), `p_j = softmax(Lp[j])`.

Reference rule (**[A]**, `rejection_sample_method = "standard"`, the default: `A: vllm/config/speculative.py:610-617`):

```
a = 0
for j = 0..K-1:                       # stop at the first rejection
    x = d_{j+1}
    if x == -1 and T != 0: break      # placeholder draft ends verification            # :617-625
    if T == 0:   accept = (argmax(Lp[j]) == x)                              # rejection_sampler_utils.py:633-651
                 # Lp == L at T == 0 unless a logit processor / mask is active (section 7.2)
    else:        u ~ Uniform(0,1], u > 0                                    # :631-632 (includes_zero=False)
                 accept = log p_j[x] > log(u) + log q_j[x]                 # :731-733 (Leviathan et al.)
                 # greedy drafting: q is one-hot => log q_j[x] = 0  =>  accept iff p_j[x] > u
    if not accept: break
    a += 1
# exactly one extra token is always produced:
if a == K:   nxt ~ p_K                                  (bonus token)       # :966-969
elif T == 0: nxt = argmax(Lp[a])                                           # :767-772
elif greedy drafting:  nxt ~ p_a with p_a[d_{a+1}] set to 0, renormalised   # :1013-1025
else (probabilistic):  nxt ~ normalise(max(p_a - q_a, 0))                  # :1001-1012
emitted this round = d_1..d_a, nxt          (num_sampled = a + 1)
```

Sampling of `nxt` is Gumbel-max on the (residual) logits. Rows whose draft slot holds the placeholder `-1`
are rejected. Other verifier modes exist (`block` verification after Sun et al., `synthetic`, `fly`); none is
the default and none is needed.

Equivalent simpler rule (**[B]**, used when the draft is greedy): sample `y ~ p_j` with the normal sampler;
accept iff `y == d_{j+1}`; otherwise emit `y` and stop. `B: common/sampling.cpp:698-730`,
`B: common/speculative.cpp:2320-2323`; with probabilistic drafts and `T > 0` [B] switches to the same
`min(1, p/q)` / residual rule (`B: common/sampling.cpp:741-744`, `B: tools/server/server-context.cpp:595-598, 5000-5014`).
The two greedy-draft rules give the same output law: `P(accept) = p_j[x]` in both; on rejection both emit a
token distributed as `p_j` conditioned on `!= x` (**[GUESS]: two-line derivation, not stated in the sources**).
Either way the emitted tokens are distributed exactly as plain trunk sampling: MTP is lossless.

With the recommended sampling (T = 1, min_p = 0.005, greedy drafts) this means: draft `x` is accepted with
probability equal to its min-p-filtered target probability, and a draft that min-p filters out is always
rejected.

EOS inside a draft: [B] stops accepting after an accepted end-of-generation token so that later drafts never
enter the context (`B: common/sampling.cpp:714-718`). [A]'s kernel has no such check (the request simply ends
when the output processor sees EOS). Engine rule: after accepting a draft that is a stop token, emit it and
end generation; do not accept anything behind it.

---------------------------------------------------------------------------------------------------

## 6. Checkpoint / rollback protocol

After verification with `a` accepted drafts, rows `0..a` of the verify batch are valid (row 0's input `s` is
always valid) and rows `a+1..K` consumed rejected tokens. Everything written by rows `> a` must be undone.
New round state: `P' = P + 1 + a`, `h_{P'} = H[a]`, `s' = nxt`.

### 6.1 Trunk state inventory and what to do

| State | Per | Written by verify rows | Rollback |
|---|---|---|---|
| GDP recurrent matrix `S` (FP32, [24 heads, 64, 128]) | each of the 32 `M` sublayers | advanced once per row | restore to "state after row a" |
| GDP conv history (last `conv_kernel-1 = 3` conv inputs, 16896 channels) | each `M` sublayer | shifted once per row | restore window ending at row a |
| DSA K/V rows + indexer key rows | each of the 8 `*` sublayers (subject to index sharing), per position | appended, one per row | truncate to positions `0..P'`; later writes overwrite |
| Wide-residual streams, MoE, norms | - | none (no cross-token state) | nothing |
| Sampler state (RNG stream, penalty counters, thinking-budget counters) | sequence | advanced by accepted tokens only | only account for emitted tokens |

GDP shapes: state `(v_heads, v_head_dim, qk_head_dim) = (24, 64, 128)`, FP32 by default;
`conv_dim = key_dim + num_householder * (key_dim + value_dim) = 3072 + 3 * (3072 + 1536) = 16896`.
**[A]** `A: vllm/models/mistral/mistral_large5/nvidia/gdp.py:867-902`.

### 6.2 How the two references do it

**[A] per-token snapshots.** With speculative decoding the recurrent-state table has `num_spec + 1` slot
columns per sequence. During a multi-token (verify) step, token `t` of the window stores the state *after*
that token in column `t`; the next step starts from column `num_accepted_tokens - 1`, i.e. the state after
the previous step's last accepted token. Width-1 steps update in place.
`A: .../nvidia/gdp.py:216-221, 465-522, 605-607, 1288-1337`.
`num_accepted_tokens` is initialised to 1 and set to `max(num_sampled, 1)` after each step
(`A: vllm/v1/worker/gpu/model_states/mamba_hybrid.py:95, 135, 396-414`); since `num_sampled = a + 1`, the
column read is `a`.
The conv state is a sliding window of `conv_kernel - 1 + num_spec` past inputs
(`A: gdp.py:867-888`): each forward shifts it and appends the new inputs, and the next forward reads its
history starting at offset `num_accepted_tokens - 1`
(`A: vllm/model_executor/layers/mamba/ops/causal_conv1d.py:858-876, 1245-1248`).
DSA KV / indexer rows of rejected positions are not erased; the sequence length is reduced by
`num_rejected` and the rows are overwritten by the next step.

**[B] replay.** Keeps one committed recurrent state per sequence plus the *inputs* of the last short batch
(per pending token: the GDN key, value, gate and beta of each Householder update, and the conv history
extended by `n_pend = n_rs_seq + 1` columns). `seq_rm` only shortens the pending count; the next batch first
replays the kept pending tokens to advance the committed state, then runs its own tokens. Valid for batches of
`2 .. n_rs_seq + 1` tokens; longer drafts fall back to a full checkpoint restore and re-decode of the accepted
prefix. `B: src/llama-memory-recurrent.cpp:107-139, 236-262`, `B: src/models/delta-net-base.cpp:127-135, 137-290`,
`B: tools/server/server-context.cpp:5018-5052, 5093`. A draft (MTP) context has no recurrent layers, so there
only the position moves back (`llama-memory-recurrent.cpp:242-246`).

### 6.3 Protocol for this engine (either variant reproduces the reference results)

```
verify(tokens[0..K], pos0 = P+1):
    for each M sublayer l:
        for j = 0..K (in order, inside the layer's batched kernel):
            advance conv window with row j's conv input; advance S_l with row j
            SNAP_l[j] = S_l                      # variant A: K+1 snapshots of [24,64,128] fp32
            keep conv inputs of rows 0..K appended to the 3-entry history (ring of 3+K entries)
    for each * sublayer: write K/V/indexer rows at positions P+1..P+K+1 (causal inside the batch)

commit(a):                                       # a = number of accepted drafts, 0..K
    for each M sublayer l:  S_l = SNAP_l[a];  conv history = the 3 most recent conv inputs up to row a
    for each * sublayer:    valid length = P + 2 + a rows (positions 0..P+1+a); rows beyond are garbage
    P = P + 1 + a;  h_P = H[a]
```

- Memory for variant A: 786,432 bytes per snapshot per layer; x 32 layers x (K+1 = 4) = about 101 MB per
  sequence **[GUESS: arithmetic]**. Variant B stores per pending token and layer only the rank-1 update
  inputs (3 Householder updates x 24 heads of key 128 + value 64, plus gates) and replays `a + 1` of them.
- Do **not** snapshot by copying after the fact: the snapshot must be taken between rows of the same
  layer's recurrence (the layer processes all K+1 rows before the next layer runs).
- MTP head rollback: nothing to snapshot. Slots `>= P'` (new P) are simply treated as unwritten. The next
  round's catch-up (section 9, step 5) recomputes slots `P_old+1 .. P'-1` from true pairs
  `(d_{j+1}, H[j])`, `j = 0..a-1`, and the next draft step rewrites slot `P'` with `(s', H[a])`.
  **[A]** does this by running the head over all K+1 rows of the previous trunk batch, with the query length
  reduced by `num_rejected` so that the last valid row is the one sampled from; rows past it are computed
  but dead (`A: target_dependent_ar/speculator.py:142-147` and kernel 442-522).
  **[B]** equivalent: `process()` on the verify batch, `accept()` picks `pending_h = H[min(a, rows-1)]`
  (`B: common/speculative.cpp:2261-2297, 2468-2488`).

---------------------------------------------------------------------------------------------------

## 7. Sampling and stop tokens

### 7.1 Recommended parameters

`temperature = 1.0`, `top_p = 1.0`, `min_p = 0.005`. temperature and top_p are the server defaults; min_p is
not and must be passed explicitly. The README warns that lowering top_p (e.g. 0.95) makes endless generations
more likely. The published reference scores were measured with MTP K = 3. **[A]** `A: README.md:228, 333`.

### 7.2 Pipeline (order matters)

**[A]** `A: vllm/v1/worker/gpu/sample/sampler.py:226-287, 289-367`:

```
logits  : fp32[V]  (copied to a fresh fp32 buffer before any processing)
0. optional: masked_token_ids -> -inf; grammar bitmask          # model_runner.py:1821-1834 (off by default)
1. logit bias, then penalties, then bad-words, custom processors # sampler.py:71-78, 265-267 (all off by default)
2. thinking-budget forcing                                       # sampler.py:269-271 (request-dependent; not analysed here)
3. temperature:  if T not in {0, 1}:  logits /= T                # sample/gumbel.py:22-45
4. min_p:        if min_p != 0:
                     thr = max_i(logits_i) + ln(min_p)           # sample/min_p.py:23-35
                     logits_i = -inf  where  logits_i < thr      # sample/min_p.py:44 (strict <)
5. top_k / top_p (skipped when top_k = V and top_p = 1.0)        # sample/states.py:132-154
6. T == 0:  token = argmax(logits)
   T != 0:  token = argmax_i(logits_i + G_i),  G_i = -ln(-ln(u_i)),  u_i ~ U(0,1) i.i.d. (Gumbel-max)
                                                                 # sample/gumbel.py:172-212
```

**Definition of min_p.** Applied to the post-temperature logits: keep token `i` iff
`logit_i >= max_logit + ln(min_p)`, equivalently `p_i >= min_p * p_max` under the softmax of the
temperature-scaled logits; everything else gets probability 0 and the survivors are renormalised implicitly.
For `min_p = 0.005`: `ln(0.005) = -5.298317`. With `T = 1`, `top_p = 1` the whole recommended sampler is:
mask tokens whose logit is more than 5.298317 below the maximum, then draw from the softmax of the rest.
**[A]**. The Gumbel-max draw is just an implementation of categorical sampling; the engine may use any exact
categorical sampler (bit-exact reproduction of vLLM's seeded stream is not required for correctness).

When nothing needs processing the whole pipeline (steps 1-5, including the FP32 copy) is skipped and the raw
logits go straight to step 6 (`sample/sampler.py:238-242`). "Needs processing" is, per request:
`T != 0 and (T != 1 or min_p != 0 or top_k != V or top_p != 1)` (`sample/states.py:92-97`), OR a stage that
can mask logits is active (min-p/top-k/top-p at `T != 0`, thinking-budget forcing, any logit processor:
`sample/sampler.py:101-108`, `sample/states.py:156-163`). Two consequences **[A]**:
- at `T == 0` temperature, min_p, top-k and top-p are all inert (the flag is false; and they could not change
  the argmax anyway); logit bias / bad-words / forcing still apply at `T == 0`;
- with the recommended parameters (`T = 1`, `min_p = 0.005`) the pipeline runs and only step 4 changes the
  logits.

### 7.3 Stop conditions

- End of sequence: the tokenizer's EOS token. The chat template terminates every assistant turn with
  `eos_token` (`B: models/templates/mistralai-NemoChonk-Nano-95B-A7B-Preview.jinja:106`); both stacks take the id
  from the Mistral tokenizer (`A: vllm/tokenizers/mistral.py:319-320`; `B: conversion/base.py:3142-3148`, and
  `add_eos = false`, `add_bos = true` at `:3155-3156`). The numeric id is defined by `tekken.json`, which is
  not in either repo: read it from the tokenizer file (OPEN QUESTIONS Q5).
- Reasoning is delimited in-band by `[THINK] ... [/THINK]` (`A: README.md:216`, template lines 21, 85); these
  are content, not stop tokens. Tool calls are emitted as `[TOOL_CALLS]name[ARGS]json` followed by EOS
  (template lines 92-106).
- Engine limits: `max_tokens`, context length (`max_position_embeddings = 1048576`), user stop strings.
- Under MTP: check stop conditions on each emitted token in order; discard anything after the first stop
  token (section 5.2).

---------------------------------------------------------------------------------------------------

## 8. Cost per accepted token

Definitions: `c_T` = one trunk token in plain decoding (all 72 sublayers + unembedding); `c_M` = one MTP block
without logits; `c_L` = one unembedding product (262144 x 3072); `C_V(n)` = one trunk forward over `n`
consecutive positions; `A_i` = probability that the first `i` drafts of a round are all accepted;
`E[a] = sum_{i=1..K} A_i`.

Per round the protocol of section 9 needs: 1 trunk verify of K+1 rows; K MTP steps with logits; `a` MTP
catch-up steps without logits; and it emits `a + 1` tokens. (The reference stack **[A]** is slightly more
wasteful: its draft "prefill" pass runs the MTP block over all K+1 rows of the previous trunk batch - `a`
true catch-up rows, the row that yields `d_1`, and `K - a` dead rows - followed by `K - 1` one-row decode
steps, i.e. `2K` MTP block evaluations and `K` unembeddings per round regardless of `a`:
`A: target_dependent_ar/speculator.py:237-268, 339-439`. The difference is at most `K * c_M`, about 7% of
`c_T`.) Hence

```
cost per emitted token = ( C_V(K+1) + K * (c_M + c_L) + E[a] * c_M ) / ( 1 + E[a] )
plain decoding         =   c_T   per token
```

Multiply-accumulate counts **[GUESS: my arithmetic from the tensor shapes; not stated in the sources]**:
- `c_M` ~ 0.142e9 (mtp_linear 18.9e6, attention 26.7e6, indexer 2.0e6, router + latent projections 6.3e6,
  10 routed experts 62.9e6, shared expert 25.2e6).
- `c_L` ~ 0.805e9.
- `c_T` ~ 5.95e9 (32 GDP mixers ~1.97e9, 8 DSA mixers ~0.23e9, 28 MoE ~2.64e9, 4 dense FFN ~0.30e9,
  unembedding 0.805e9). So `c_M ~ 0.024 c_T`, `c_L ~ 0.135 c_T`, and K = 3 drafting costs about
  `0.48 c_T + 0.024 c_T * a` per round. Note that the draft cost is dominated by the three unembedding
  products, not by the MTP block.

Regimes (K = 3):
- Latency-bound batch (GPU, `C_V(4) ~ c_T`): `(1.48 + 0.024 a) / (1 + a)` -> 1.48 at a=0, 0.75 at a=1,
  0.51 at a=2, 0.39 at a=3. Break-even at `E[a] ~ 0.5`. This is the regime the reference targets
  ("recommended for lower latency", `A: README.md:215`).
- No batching gain (`C_V(4) = 4 c_T`): `(4.48 + 0.024 a) / (1 + a)` -> 4.48, 2.25, 1.50, 1.14: never below 1.
  **MTP saves no arithmetic; it only converts batch slack into fewer sequential trunk passes.**
- In general, with `rho` = marginal cost of one extra batched row relative to a single-row pass
  (`C_V(4) = (1 + 3 rho) c_T`): MTP wins iff `E[a] > 3 rho + 0.48`. On a memory-bandwidth-bound CPU the
  dense weights are streamed once for all four rows (rho small for those), but the routed experts are
  token-specific (up to 4 x 10 distinct experts per MoE layer) and the compute still scales with rows.
  Measure `rho` before enabling MTP on CPU.

Acceptance rates are not given anywhere in the two repos (OPEN QUESTIONS Q4). The fork only notes that later
chained drafts may be accepted less often (`A: spec_decode/mtp/config.py:94-103`).

Legal savings (all follow from "the head cannot change the output", **[GUESS]** as engineering advice):
- Trunk logits of verify row `j+1` are needed only if draft `j+1` was accepted: evaluate the unembedding
  lazily, saving `c_L` per rejected row.
- Catch-up MTP steps never need logits.
- Stop drafting early when the draft's top probability is low ([B]'s `p_min` gate, section 4.4), and verify
  only the drafts produced (a shorter verify batch).
- The draft only needs an argmax of `output.weight @ m`; an approximate / low-precision argmax is allowed.
- If the batch brings no gain on a given machine, a sequential verify (one row at a time, stop at the first
  rejection) needs no rollback at all and wastes no trunk work, at the price of the MTP steps.

---------------------------------------------------------------------------------------------------

## 9. Full decode loop with MTP (single sequence)

```
INPUT: prompt tokens t[0..T-1] (t[0] = BOS), K (=3), sampler params
STATE: trunk caches (GDP S_l + conv history per M layer; KV/indexer per * layer), MTP cache (KV [+ indexer keys]),
       P, h_P, s

# ---- prefill --------------------------------------------------------------------------------
h[0..T-1] = trunk_forward(t[0..T-1], positions 0..T-1)        # commit all trunk state; keep every h[p]
s = sample(pipeline(output.weight @ h[T-1]))                  # = t[T]
emit(s); if is_stop(s): return
for p = 0..T-2:                                               # MTP prefill, batchable, no logits
    mtp_step(tok = t[p+1], g = h[p], slot = p, want_logits = false)
P = T-1;  h_P = h[T-1]
# (h[0..T-2] can be freed as soon as the MTP rows are written; with chunked prefill pair the last row of a
#  chunk with the first token of the next chunk.)

# ---- generation -----------------------------------------------------------------------------
loop:
    # 1. draft K tokens (section 4.3)
    (m, lg) = mtp_step(tok = s, g = h_P, slot = P, want_logits = true)
    d[1] = argmax(lg)
    for k = 2..K:
        (m, lg) = mtp_step(tok = d[k-1], g = m, slot = P+k-1, want_logits = true)
        d[k] = argmax(lg)

    # 2. verify: one trunk forward over K+1 consecutive positions, with per-row GDP snapshots (section 6.3)
    H[0..K] = trunk_verify([s, d[1..K]], positions P+1 .. P+K+1)

    # 3. accept (section 5.2); L[j] = output.weight @ H[j] computed lazily
    a = 0; nxt = none
    for j = 0..K-1:
        Lp = pipeline(L[j])
        if T == 0:  ok = (argmax(Lp) == d[j+1]);    if not ok: nxt = argmax(Lp)
        else:       y = categorical_sample(Lp);     ok = (y == d[j+1]);  if not ok: nxt = y
                    # (equivalently: ok = softmax(Lp)[d[j+1]] > u; on reject resample with d[j+1] masked)
        if not ok: break
        a += 1
        emit(d[j+1]); if is_stop(d[j+1]): return               # generation over; drop d[j+2..K], no bonus token
    if a == K: nxt = sample(pipeline(L[K]))                    # bonus token
    emit(nxt)

    # 4. commit / roll back the trunk to "after row a" (section 6.3)
    commit(a)                                                  # P_old = P;  P = P_old + 1 + a;  h_P = H[a]
    if is_stop(nxt): return

    # 5. MTP catch-up with true pairs (overwrites this round's speculative slots), no logits
    for j = 0..a-1:
        mtp_step(tok = d[j+1], g = H[j], slot = P_old + 1 + j, want_logits = false)
    s = nxt
    # slot P (new) is written by step 1 of the next round with the true pair (s, h_P)
```

Invariants to assert in tests:
- With MTP disabled (K = 0) the loop degenerates to plain decoding; with `T = 0` the emitted token sequence
  must be identical for every K (drafts only change speed).
- After `commit(a)` the trunk state must equal the state obtained by feeding `s, d[1..a]` one token at a time.
- MTP slot `p` content depends only on `(t[p+1], h_p)` and earlier slots; after catch-up, slots `0..P-1` must
  equal what a from-scratch MTP prefill over the accepted sequence would produce.

---------------------------------------------------------------------------------------------------

## 10. [A] vs [B] differences (which matches the checkpoint)

| Topic | [A] vLLM fork | [B] llama.cpp pr35025 | Matches released checkpoint |
|---|---|---|---|
| MTP attention | sparse DSA, own indexer, top-2048 | dense, indexer tensors ignored | [A]; [B] is an acceptance-rate-only approximation, identical while the MTP context <= 2048 rows ([B] `nemochonk.cpp:396-405` for its own trunk; [GUESS] for the [A] kernel, Q6) |
| MTP K/V cache precision | `fp8_ds_mla` by default (inherits the target's cache dtype; `mtp.dsa.fp8_kv_cache` is unread) | the draft context's KV type (not traced) | acceptance rate only |
| Shared-expert activation rounding | tanh, relu, square in FP32, then cast (`mlp.py:17-35`); routed fallback rounds to BF16 before relu/square (`moe.py:195-199`) | F32 throughout | rounding-level only |
| Row for `t_0` | none (first row is `(t_1, h_0)`) | extra row `(t_0, zero vector)` | [A] |
| Slot label | position of the hidden state (`p`) | position of the token (`p+1`) | irrelevant (NoPE) |
| Draft pick | argmax (default) or Gumbel sample | top-k 10 chain, argmax or sample, `p_min` gate | both lossless |
| Verifier | `p[x] > u` test + masked resample; exact argmax match at T=0 | sample-and-match; p/q rejection when probabilistic and T>0 | same output law |
| Trunk rollback | per-token GDP state snapshots (num_spec+1 columns), sliding conv window | replay of kept pending tokens' inputs, or checkpoint restore | same result |
| Routed/shared sum order | `(routed + shared) + r` | `r + (shared + routed)` | float-order only |
| Default `reasoning_effort` when omitted | "low" (`A: README.md:229`) | "high" (`B: ...jinja:2-4`) | prompt-format matter; see the chat-template section |

---------------------------------------------------------------------------------------------------

## OPEN QUESTIONS

- **Q1. Exact `mtp_*` tensor names and which of them carry `.qscale_weight`.** Only `mtp_linear.qscale_weight`
  and `mtp_layers.0.attention.wq.qscale_weight` are confirmed by the sample list; the remaining names in
  section 2 are derived from the mapping rules (`A: mtp.py:52-79`, `A: model.py:234-273`, `B: nemochonk.py:103-109`).
  Neither repo contains the checkpoint header. In particular: whether the latent projections of the MTP block
  have FP8 scales (the fork handles both cases, `fp8_scales.py:119-156`; it accepts either a `qscale_weight`
  or a `weight_scale` companion, all-or-none, `fp8_scales.py:175-198`), and the exact MXFP4 scale tensor
  layout for `mtp_layers.0.experts.*`. The indexer norm names (`q_input_norm`, `k_norm`, each weight + bias)
  are given by [B]'s name map (`B: gguf-py/gguf/tensor_mapping.py:3535-3536`) and match the [A] module
  attribute names (`A: .../nvidia/indexer.py:608, 624`), but are still unconfirmed against the file. Resolve
  by listing the safetensors header.
- **Q2. Meaning of `mtp.depth = 3` and `mtp.target_activation_layers = "-1"`.** Neither value is consumed by
  the ML5 MTP code path (checked by grep over `vllm/`): `depth` is stored as `mtp_depth` and never read;
  `target_activation_layers` is read only by the ML4 DSpark path. The spec uses the trunk's final normed
  hidden state (both references do) and K = 3 (README). That `depth` is the training unroll length is a guess.
- **Q3. Precision of the MTP attention KV cache in the reference stack - mostly resolved (section 3.3).**
  `mtp.dsa.fp8_kv_cache = false` is copied into the draft config and never read. The served behaviour follows
  the cache-dtype string: target `auto` -> `fp8_ds_mla` (`A: vllm/model_executor/models/config.py:2121-2130`),
  draft inherits the target's dtype unless overridden (`A: vllm/config/speculative.py:434-441, 516-519,
  1966-1977`), attention uses FP8 iff the string is `fp8_ds_mla` (`A: sparse_mqa.py:471`). Residual unknown:
  whether Mistral *trained* the head against FP8 or unquantized K/V (the `false` flag hints at the latter);
  not determinable from the repos, and it affects only the acceptance rate. Measure both if acceptance matters.
- **Q4. Acceptance rates** (per draft position, for T = 1 / min_p = 0.005 and for T = 0) are not documented in
  either repo, so the expected speed-up in section 8 is a formula, not a number. Must be measured.
- **Q5. Numeric EOS / BOS ids and the full special-token table** live in `tekken.json` (not in the repos).
  Both stacks read them from the tokenizer at load time.
- **Q6. Whether the MTP indexer's top-k degenerates to "all rows" for contexts <= 2048** (so that dense MTP
  attention is exactly equal to [A] for short contexts) was not re-verified on the [A] side; it depends on the
  indexer kernel described in the DSA section. [B] asserts it and takes the dense path for `n_kv <= top_k` in
  its trunk DSA layers (`B: src/models/nemochonk.cpp:396-405`). Note that with FP8 K/V rows in [A] (Q3) and
  F32/F16 rows in a dense port the two are still only equal up to cache quantisation.
- **Q7. Bit-exact reproduction of vLLM's sampling stream** (murmur3-keyed uniforms per (seed, position, token
  id), Philox uniform for the acceptance test) is specified in `A: vllm/v1/worker/gpu/sample/gumbel.py:104-212`
  and `rejection_sampler_utils.py:631-632` but deliberately not transcribed: it is only needed to reproduce
  vLLM outputs token-for-token at T > 0, not for correctness.
- **Q8. Numeric dtype inside the MTP norms / residual adds - partly resolved (section 3.2).** The Python IR
  reference computes norms and the fused residual add in FP32 and stores the residual in the stream dtype
  (`A: vllm/ir/ops/layernorm.py:10-21, 44-62`); the CUDA fused kernels that actually run were not re-derived.
  Still open: whether dynamic FP8 **activation** quantisation (`qformat_act = fp8_e4m3`, `qdynamic_act = true`)
  is applied at the inputs of the MTP head's FP8 linears exactly as in the trunk - the head builds its linears
  with `vllm_config.quant_config` (`A: mtp.py:240`) but the draft may get its own quant config
  (`A: vllm/model_executor/models/utils.py:1204-1226`), which was not traced. Affects acceptance rate only.
- **Q9. How [B] stores the MTP context's K/V rows** (type and whether any quantisation applies) was not traced.

---------------------------------------------------------------------------------------------------

## VERIFICATION LOG

Adversarial re-read of this section against both repos (Read/Grep only; nothing executed). Every file cited
below was opened; line numbers are from the local clones.

### Changed (the code contradicted or did not support the text)

1. **RMSNorm citation and recipe (section 3.2).** The cited `A: vllm/model_executor/layers/layernorm.py:379-380`
   lies inside `RMSNormGated.forward_static`, a different module. The `RMSNorm` used by the head is
   `layernorm.py:36-117`, whose math is `A: vllm/ir/ops/layernorm.py:10-21` (FP32 compute, eps inside the
   rsqrt, rounding to the weight dtype before the multiply by `w`). Citation replaced, recipe written out, and
   the fused add+norm semantics added (`ir/ops/layernorm.py:44-62`: FP32 add, residual stored in the stream
   dtype, norm taken from the FP32 sum).
2. **Activation rounding (section 3.2 notes).** The text said every expert casts the tanh-clamped value to BF16
   before ReLU and square. That holds only for the routed-expert reference fallback (`A: moe.py:195-199`); the
   shared expert (and the dense FFN) kernel does tanh, ReLU and the square in FP32 and casts last
   (`A: .../nvidia/mlp.py:17-35`). Rewritten; [B] citation extended to `B: src/llama-graph.cpp:2214-2219, 2334-2337, 2760-2761`.
3. **MTP KV-cache precision (section 3.3, section 10, Q3).** The text guessed "unquantized" from
   `mtp.dsa.fp8_kv_cache = false`. That flag is never read; the draft inherits the target cache dtype, which
   defaults to `fp8_ds_mla` (`A: vllm/model_executor/models/config.py:2121-2130`,
   `A: vllm/config/speculative.py:434-441, 516-519, 1966-1977`, `A: sparse_mqa.py:471`, `A: README.md:213`).
   Rewritten as [A] with the remaining unknown (training-time precision) kept in Q3.
4. **Greedy verification uses the processed logits (sections 5.2, 9).** `argmax(L[j])` -> `argmax(Lp[j])`:
   the rejection kernel receives the target logits after `apply_sampling_params`
   (`A: spec_decode/rejection_sampler.py:268-321`). Identical unless a logit processor / mask is active.
   Placeholder (`-1`) handling made explicit (`rejection_sampler_utils.py:617-625`).
5. **Pipeline skip condition (section 7.2).** The text listed only the `T = 1, min_p = 0` case. The flag is
   also false for every `T == 0` request (`sample/states.py:92-97, 156-163`, `sample/sampler.py:101-108, 238-242`),
   and when false the whole pipeline (steps 1-5) is bypassed, not only steps 3-5. Rewritten.
6. **Cost statement attributed to [A] (section 8).** "The reference stack does K MTP steps + a catch-up steps"
   describes this spec's loop, not [A]: [A] evaluates the MTP block on all K+1 rows of the previous trunk
   batch plus K-1 decode steps (`A: target_dependent_ar/speculator.py:237-268, 339-439`). Reworded; the
   formula (which is for the section 9 loop) is unchanged.
7. **Top-k degeneracy tag (sections 3.3, 10, Q6).** The single [GUESS] now separates what [B] states and
   implements (`B: nemochonk.cpp:396-405`) from what remains a guess for the [A] kernel.

### Added

- Indexer tensor names, shapes and norm type for the MTP block (section 2 table): `wq_b` [512, 3072] no bias,
  `wk` [128, 3072], `weights_proj` [4, 3072], `q_input_norm` / `k_norm` are LayerNorm with weight + bias,
  eps 1e-6 (`A: .../nvidia/indexer.py:585-626`, `B: gguf-py/gguf/tensor_mapping.py:3532-3536`,
  `B: nemochonk.cpp:136-142`).
- Meaning of `norm_strategy` ("megatron" vs "eagle") (`A: mtp.py:226-233, 283-286`).
- Routing tie-break / NaN rule (`A: moe.py:51-102, 154-192`).
- [B]'s FP8-grid rounding rule and block axis for `.qscale_weight` (`B: conversion/nemochonk.py:95-100, 131-140`).
- Top-k index buffer reuse between target and draft is not index sharing (`A: spec_decode/eagle/utils.py:159-168`).
- Two rows in the section 10 table; Q8 narrowed, Q9 added.

### Confirmed against source (no change needed)

- MTP name map and module structure: `A: mtp.py:52-79, 115, 120-192, 203-297, 303-304, 360-370, 399-438`;
  `A: model.py:234-303`; draft config derivation `A: configs/mistral.py:850-939` (`n_predict = 1`,
  `num_residual_streams = 1`, sharing must be null, pattern `["F"]`); `mtp_depth` and
  `target_activation_layers` have no reader in the ML5 path (grep over `vllm/`).
- Forward order: `norm_e(E[tok])`, `norm_h(g)`, concat **embedding first** (`mtp.py:115`), `mtp_linear`
  (6144 -> 3072, no bias); pre-norm attention; residual; shortcut norm applied to the block **input**
  (`mtp.py:178, 185`); router and latent down-projection both read the shortcut (`mtp.py:188`);
  `routed + shared` (`mtp.py:189`); final `mtp_norm` over `ffn_out + r` (`mtp.py:292-294`); one tensor is both
  logits input and fed-back hidden. [B] graph agrees line by line (`B: nemochonk.cpp:284-350`, `189-214`).
- Latent MoE order gate -> down_proj -> experts -> `routed_expert_norm` -> up_proj -> shared
  (`A: moe.py:431-453`); sigmoid + score-space bias for selection, unbiased sigmoid / sum * 3.16 for weights
  (`A: moe.py:154-192`).
- Trunk hidden fed to the head is the post-readout, post-final-norm vector (`A: model.py:827-831`,
  `A: wide_residual.py:446-447`, `A: spec_decode/utils.py:22-38`; `B: nemochonk.cpp:269-273`); embeddings and
  unembedding are the trunk's (`A: spec_decode/eagle/utils.py:117-170`; `B: nemochonk.cpp:305, 348`).
- Slot convention and chaining: `A: target_dependent_ar/speculator.py:103-270, 273-337, 339-439, 442-522,
  564-616, 619-689`; `A: autoregressive/speculator.py:243`; `A: mtp/config.py:94-103`;
  `B: common/speculative.cpp:2004, 2054-2058, 2093, 2146-2152, 2155-2300, 2302-2466, 2468-2488`.
  Derived and checked: after a round with `a` accepts, [A]'s K+1-row draft pass writes true pairs
  `(d_{j+1}, H[j])` for `j < a` and `(nxt, H[a])` at row `a`, which is exactly section 9 steps 5 and 1.
- Verification: `A: input_batch.py:436-494`, `A: model_runner.py:1792-1872`,
  `A: rejection_sampler_utils.py:129-204, 596-651, 731-733, 767-772, 966-1025`,
  `A: vllm/config/speculative.py:610-617, 696-714`; `B: common/sampling.cpp:698-819`,
  `B: tools/server/server-context.cpp:595-598, 4993-5014, 5018-5052, 5093`.
- Rollback: `A: gdp.py:216-221, 465-522, 605-607, 867-902, 1288-1337`; `A: model_states/mamba_hybrid.py:95,
  135, 393-414`; `A: causal_conv1d.py:858-876, 1245-1248` (conv window arithmetic re-derived: reading 3
  columns at offset `a` yields the 3 inputs ending at verify row `a`);
  `B: src/llama-memory-recurrent.cpp:107-139, 236-262`; `B: src/models/delta-net-base.cpp:127-290`.
- Sampler: order of stages `A: sample/sampler.py:71-78, 226-287`; min_p `threshold = max + ln(min_p)`, strict
  `<` (`A: sample/min_p.py:23-35, 44`); temperature kernel skips T in {0, 1}; Gumbel-max
  (`A: sample/gumbel.py:22-45, 172-212`); FP32 unembedding (`A: logits_processor.py:112-124, 162-177`,
  `A: configs/mistral.py:636-637`).
- Stop tokens / template: `B: ...jinja:2-4, 21, 85, 92-106`; `A: vllm/tokenizers/mistral.py:319-320`;
  `B: conversion/base.py:3142-3156`; README lines 182, 213, 215, 216, 228, 229, 333.
- Section 8 multiply-accumulate counts for `c_M` and `c_L` recomputed from the shapes (142.0e6 and 805.3e6).
  `c_T` and its per-component split depend on other spec sections and remain [GUESS].

### Not re-verified (treat as the tag says, or lower)

- Safetensors header: every `mtp_*` name not marked (*) in section 2 is derived from mapping code (Q1).
- The [A] CUDA/CuTe kernels behind RMSNorm, sparse attention and the indexer top-k (Q6, Q8); the draft
  model's quantisation config and whether activation FP8 quantisation applies inside the head (Q8).
- `A: vllm/v1/worker/gpu/sample/ops/topk_topp_sampler.py` (top-k / top-p internals; inactive with the
  recommended parameters).
- The thinking-budget forcing stage (section 7.2 step 2) was not analysed.
