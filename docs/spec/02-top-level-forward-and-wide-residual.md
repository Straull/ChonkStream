# 02 — Top-level forward pass, wide residual streams, norms, dense FFN, final norm + unembedding

Model: Mistral 5 Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview`), text-only inference.

Sources (read-only, never executed):

- **[A]** Mistral vLLM fork. Paths below are relative to the fork root (`refs/vllm-fork/`).
- **[B]** llama.cpp branch `pr35025`. Paths below are prefixed `B:` and are relative to `refs/llama.cpp/`.

Tags: **[A]** read in the fork, **[B]** read in llama.cpp, **[A+B]** both agree, **[GUESS]** my inference (reason given),
**[DERIVED]** a mathematical consequence of tagged equations (not stated in either source).

Notation: `H = dim = 3072`, `R = num_residuals = 3`, `V = vocab_size = 262144`, `F = hidden_dim = 12288`,
`eps_n = norm_eps = 1e-5`. `sigmoid(z) = 1/(1+exp(-z))`. `bf16(x)` = round to bfloat16, `f32(x)` = convert to float32.
All linear layers `y = W x` use the PyTorch convention `W.shape = [out, in]` (safetensors row-major: element
`(o, i)` at offset `o*in + i`). [B] declares the same tensors with ggml's reversed dimension order, e.g.
`ffn_up = {n_embd, n_ff}` = ggml `[in, out]` (`B:src/models/nemochonk.cpp:157-158`), which is the *same* memory layout —
no transpose is needed anywhere in this section. [A+B]

---

## 0. Summary of what is established

1. The trunk is a list of **40 blocks** built from the 72-symbol pattern; each block = one mixer sublayer (`M` = GDP,
   `*` = sparse attention) followed by **at most one** FFN sublayer (`-` dense, `E` latent MoE). [A+B]
2. Every token carries **3 residual streams of width 3072** (9216 values). They are initialised to 3 copies of the token
   embedding. [A+B]
3. Every sublayer **reads** a scalar-weighted sum of the 3 streams (weights `sigmoid(read_logit)`, one scalar per stream,
   *not* normalised, *not* per-channel), applies an RMSNorm with learned gain, runs its body, then **writes** its output `u`
   into all 3 streams: `S_s <- rho_s * S_s + w_s * u` with `w_s = 2*sigmoid(write_logit_s)` and
   `rho_s = 1 - 0.1*sigmoid(-retention_logit_s)`. [A+B]
4. All mixing coefficients are **input-independent learned constants** (735 scalars in the whole trunk) and can be folded
   at load time. [A+B]
5. In an MoE block the **routed experts and the router read the streams as they were at the block input** (before the
   mixer wrote), through their own reader + RMSNorm; the **shared expert reads after the mixer wrote**. Both outputs are
   summed and written once. This is `shortcut_moe_pos1`. [A+B]
6. The final hidden vector is a 4th kind of read (`wide_residual_readout.read_logit`) followed by the final RMSNorm
   (`norm.weight`), then `logits = output.weight @ h` with fp32 accumulation, no bias, no scaling, no soft cap. [A+B]
7. The top level is strictly **position-wise**: no state is carried between tokens outside `GDP()` and `ATTN()`. [A+B]

---

## 1. Top-level forward

### 1.1 Config resolution for Nano

| quantity | value | source |
|---|---|---|
| `hidden_size` | 3072 (`dim`) | [A] `vllm/transformers_utils/configs/mistral.py:226-233` |
| `rms_norm_eps` | 1e-5 (`norm_eps`) | [A] `mistral.py:228`; [B] `B:conversion/base.py:2099-2100` |
| `intermediate_size` | 12288 (`hidden_dim`) | [A] `mistral.py:232` |
| number of *sublayers* | 72 = `n_layers` = `len(hybrid_layer_pattern)` (checked equal) | [A] `mistral.py:536-542`; [B] `B:conversion/nemochonk.py:22-24` |
| number of *blocks* (`num_hidden_layers` after remap) | 40 = count of `M` + `*` = 32 + 8 | [A] `mistral.py:543`, `tests/models/mistral/test_mistral_large5.py:270`; [B] `nemochonk.py:28,35` |
| `num_residual_streams` | 3 (`residual.wide_residual.num_residuals`) | [A] `mistral.py:575`; [B] `nemochonk.py:90`, `B:src/models/nemochonk.cpp:37` (hard-requires 3) |
| `wide_residual_max_forget` | 0.1 (`residual.wide_residual.retention.max_forget`) | [A] `mistral.py:576`; [B] `nemochonk.py:168` |
| `activation_tanh_clamp_scale` | 16.0 | [A] `mistral.py:531-534`; [B] `nemochonk.py:25`, `nemochonk.cpp:26` |
| `head_dtype` | float32 (from `unemb_logits_in_fp32=true`) | [A] `mistral.py:636-637` |
| `residual_in_fp32` | **False** (key not in the Nano params list; read with default False) | [A] `vllm/models/mistral/mistral_large5/nvidia/model.py:700`; the fork's own Nano fixture sets it False explicitly: `tests/models/mistral/test_mistral_large5.py:256,627,642` |
| `tie_word_embeddings` | False | [A] `mistral.py:238`, `model.py:1065-1066` |
| logit soft cap (`softmax_tanh_gating`) | None (key absent) | [A] `model.py:1067-1070` |

Hard requirements enforced by [A] (it raises otherwise): `layer_naming_convention == "megatron"`,
`ffn_type == "squared_relu"`, `nope == "nope"`, `moe.shortcut_moe_pos1 == True`, `moe.expert_latent_rms_norm == True`
(`mistral.py:519-529`). So none of these is a runtime branch: only this one variant exists in the reference.

Fields of `residual.wide_residual` that **neither** implementation reads: `wide_embedding`, `write_init_scale`,
`retention.init`, `residual_discount` (grep over both repos: the first three occur only in the fork's test fixture,
`tests/models/mistral/test_mistral_large5.py:74-76`; `residual_discount` occurs nowhere in either repo). The remap
reads exactly two keys of that dict, `num_residuals` and `retention.max_forget` (`mistral.py:575-576`); [B] reads the
same two (`nemochonk.py:90,168`). See Open Questions Q6.

### 1.2 Pattern grammar and block table

Grammar [A+B]: a block is `[M*][-E]?`. `M` → `linear_attention` (GDP), `*` → `full_attention` (sparse MQA + indexer),
`-` → dense FFN, `E` → latent MoE. An FFN symbol attaches to the mixer immediately before it; an FFN symbol with no
free mixer before it is an error. ([A] `vllm/models/mistral/common/layer_pattern.py:9-41`; [B] `nemochonk.py:27-30`.)

Sublayer index → block index: the block counter increments on every mixer symbol ([A] `layer_pattern.py:44-52`;
[B] `nemochonk.py:117`).

Nano pattern (72 symbols; 32 `M`, 28 `E`, 8 `*`, 4 `-`):
`M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-`

Resulting 40 blocks (computed by me from the grammar above; counts: 20×`ME`, 8×`M`, 8×`*E`, 4×`M-`):

| block | kind | mixer sublayer idx | FFN sublayer idx | | block | kind | mixer idx | FFN idx |
|---|---|---|---|---|---|---|---|---|
| 0 | `M-` | 0 | 1 | | 20 | `ME` | 36 | 37 |
| 1 | `M-` | 2 | 3 | | 21 | `M`  | 38 | — |
| 2 | `M`  | 4 | — | | 22 | `*E` | 39 | 40 |
| 3 | `*E` | 5 | 6 | | 23 | `ME` | 41 | 42 |
| 4 | `ME` | 7 | 8 | | 24 | `ME` | 43 | 44 |
| 5 | `ME` | 9 | 10 | | 25 | `ME` | 45 | 46 |
| 6 | `M`  | 11 | — | | 26 | `M`  | 47 | — |
| 7 | `*E` | 12 | 13 | | 27 | `*E` | 48 | 49 |
| 8 | `ME` | 14 | 15 | | 28 | `ME` | 50 | 51 |
| 9 | `ME` | 16 | 17 | | 29 | `ME` | 52 | 53 |
| 10 | `ME` | 18 | 19 | | 30 | `ME` | 54 | 55 |
| 11 | `M`  | 20 | — | | 31 | `M`  | 56 | — |
| 12 | `*E` | 21 | 22 | | 32 | `*E` | 57 | 58 |
| 13 | `ME` | 23 | 24 | | 33 | `ME` | 59 | 60 |
| 14 | `ME` | 25 | 26 | | 34 | `ME` | 61 | 62 |
| 15 | `ME` | 27 | 28 | | 35 | `M`  | 63 | — |
| 16 | `M`  | 29 | — | | 36 | `*E` | 64 | 65 |
| 17 | `*E` | 30 | 31 | | 37 | `ME` | 66 | 67 |
| 18 | `ME` | 32 | 33 | | 38 | `M-` | 68 | 69 |
| 19 | `ME` | 34 | 35 | | 39 | `M-` | 70 | 71 |

Regularity: every `*` is preceded by an FFN-less `M` (blocks 2, 6, 11, 16, 21, 26, 31, 35) and is itself followed by `E`.
The sample tensor names given for the checkpoint are consistent with this table: sublayer 12 is the `*` of block 7
(`layers.12.attention.indexer.*`), sublayer 1 is the `-` of block 0 (`layers.1.ffn.ffn.w1`).

Per-block spec in [A] (`layer_pattern.py:78-125`): `is_linear_attention`, `ffn_type ∈ {none,dense,moe}`, and for `*`
blocks `use_sparse`/`has_indexer` from `dsa.sharing` (Nano: every `*` is `"full"` → own indexer;
`tests/models/mistral/test_mistral_large5.py:261-263,273`).

### 1.3 Forward, batched form (T tokens)

```
# inputs: token ids t[0..T-1], absolute positions p[0..T-1]
E   = tok_embeddings.weight                 # [V, H] bf16
e   = E[t]                                  # [T, H]   plain lookup, no sqrt(H) scale, no position embedding   [A+B]
S   = concat(e, e, e) along channel         # [T, R*H] ; stream s = columns [s*H, (s+1)*H)                      [A+B]
for b in 0..39:  S = BLOCK_b(S, p)          # section 5
h   = RMSNorm(sum_s sigmoid(read_logit_out[s]) * S[:, s, :]; gain = norm.weight, eps = 1e-5)   # [T, H]         [A+B]
logits = h @ output.weight^T                # [T, V] float32, no bias                                             [A+B]
```

Citations:

- Embedding lookup is `F.embedding` with no scaling: [A] `model.py:780-781`,
  `vllm/model_executor/layers/vocab_parallel_embedding.py:92-93`; [B] `nemochonk.cpp:220`.
- Stream initialisation by tiling the embedding R times along the channel axis: [A] `model.py:796-798`
  (`hidden_states.repeat(1, num_residual_streams)`; stream `s` is recovered by `unflatten(-1, (R, -1))`,
  `wide_residual.py:442`); [B] `nemochonk.cpp:227` (`ggml_repeat_4d` to `[R, H*T]`).
  With `residual_in_fp32 = False` the streams keep the model dtype (bf16) in [A] (`model.py:796-797`); [B] keeps fp32.
- No positional information is added at top level (`nope`): `positions` is only handed to the GDP mixer, which
  discards it immediately ("Gated DeltaNet reads no positions", `gdp.py:1532-1534`); the DSA call does not receive it
  at all ([A] `model.py:524-530`). Whatever position handling exists lives inside the attention module (other section).
- Block loop: [A] `model.py:817-822`; [B] `nemochonk.cpp:238-268`.
- Final read + norm: [A] `model.py:750-752, 762-768, 827-831`; [B] `nemochonk.cpp:269`.
- Unembedding: [A] `model.py:1059-1070, 1162-1163`; [B] `nemochonk.cpp:280`.

### 1.4 Final norm and unembedding in detail

```
m[c]   = sum_{s=0..2} r_out[s] * S[s][c]            c = 0..H-1        r_out = sigmoid(wide_residual_readout.read_logit)
h      = RMSNorm(m; g = norm.weight, eps = 1e-5)    # section 3
logits[v] = sum_{c} f32(h[c]) * f32(output.weight[v][c])              v = 0..V-1 , accumulated in float32
```

- `wide_residual_readout` is a read-only connection (it has only `read_logit`, shape `[3]`): [A] `model.py:751`,
  `wide_residual.py:433-447`; name mapping `model.py:288-289`; [B] `nemochonk.cpp:88`,
  `B:gguf-py/gguf/tensor_mapping.py:10`.
- fp32 logits in [A]: `head_dtype = float32` makes the head run `torch.mm(h_bf16, W_bf16^T, out_dtype=float32)`, i.e.
  bf16 operands, fp32 products and accumulation, without materialising an fp32 copy of the 262144×3072 matrix
  (`vllm/model_executor/layers/logits_processor.py:140-182`, `vllm/config/model.py:2828-2849`). So in [A] `h` has
  already been rounded to bf16 by the RMSNorm before the product.
- No bias (`ParallelLMHead(bias=False)` default, `vocab_parallel_embedding.py:621-625`), logit scale 1.0, soft cap None
  (`logits_processor.py:73-75,113-124`, `model.py:1067-1070`).
- The head is excluded from weight quantisation (`exclude_modules = ["*lm_head", "*output"]`, `mistral.py:327`), so
  `output.weight` is used as stored (bf16). `tied_embeddings=false` → `output.weight` and `tok_embeddings.weight` are
  two distinct [V, H] tensors.
- [B] differs only in precision: `h` stays fp32 and `output.weight` has whatever GGUF type the user converted to.

Engine notes:

- The final read, final norm and unembedding are needed **only for positions whose logits (or MTP hidden state) are
  requested**. [B] gathers the requested rows before the unembedding (`nemochonk.cpp:275-280`); in [A] the trunk
  returns the normed hidden for all rows (`model.py:827-831`) and row selection happens outside the model code read
  for this section. During prefill **without MTP drafting** only the last prompt token needs them.
- **MTP caveat (do not skip blindly).** [B] exports the normed `h` of *every* token row to the draft head
  (`nemochonk.cpp:271-273`; its device buffer holds `n_batch + n_seq_max` rows, `B:src/llama-context.cpp:1853`), and the
  MTP block is an attention block with its own KV cache (`nemochonk.cpp:314,327`); in [A] the MTP model likewise takes
  the target's `hidden_states` for the rows it is run on (`mtp.py:273-288`). So with MTP enabled the final read + final
  norm may be required at **every** position the MTP block has to see, not only at sampled positions. Which positions
  those are is decided in the MTP section; until that is settled, apply the skips in the next bullet only when MTP is
  off. [B] for the "every token" statement; the consequence for the skip is [DERIVED].
- [DERIVED] Dense-FFN sublayer 71 (last block's `-`) writes to streams that are read *only* by the final readout.
  For prompt tokens whose logits **and final hidden `h`** are not needed (see the MTP caveat above), sublayer 71, the
  final read and the unembedding can all be skipped with bit-identical results for every later token. Likewise the *output* half of GDP sublayer 70 (everything after
  its recurrent-state update) feeds only sublayer 71's read and the final read, so only its state update is required
  for such tokens (provided the GDP state update does not depend on the layer's own output — confirm in the GDP
  section). This follows from the dataflow in §5; neither reference implements it.
- The normed final hidden `h` (not the raw streams) is what the MTP head consumes: [B] `nemochonk.cpp:271-273`
  ("reads the normed output of every token"). For [A] see the MTP section of the spec.

---

## 2. Wide residual mechanism

### 2.1 Modules and parameters

Three module kinds exist ([A] `wide_residual.py:433-484`):

| module | parameters (each `float32[3]`, one scalar per stream) | where |
|---|---|---|
| `WideResidualConnection` (read + write) | `read_logit`, `write_logit`, `retention_logit` | one per mixer sublayer (`attention_connection`), one per FFN sublayer (`ffn_connection`) — [A] `model.py:334,343` |
| `WideResidualReadout` (read only) | `read_logit` | one per MoE block for the routed-expert shortcut (`shortcut_moe_reader`) — [A] `moe.py:298-302`; one global for the final readout — [A] `model.py:751` |

Shapes are asserted in [A]: `logit.shape == (num_streams,)` (`wide_residual.py:348-350`); [B] creates all of them as
`{n_stream}` and the retention one as an `n_stream × n_stream` matrix that the converter fills with a **diagonal**
(`nemochonk.cpp:99-101,151-153,164`, `nemochonk.py:166-169`).

Checkpoint names (megatron naming; `i` = sublayer index, see §5.3 for which index):

| parameter | checkpoint tensor | sources |
|---|---|---|
| mixer read | `layers.{i}.attention_connection.reader.read_logit` | [A] `model.py:120-124,236-243`, `tests/.../test_mistral_large5.py:286-288`; [B] `tensor_mapping.py:3517` |
| mixer write | `layers.{i}.attention_connection.writer.write_logit` | [A] same, test `:289-291`; [B] `tensor_mapping.py:3518` |
| mixer retention | `layers.{i}.attention_connection.writer.discount.retention_logit` | [A] test `:292-294`; [B] `tensor_mapping.py:3519` |
| FFN read | `layers.{i}.ffn_connection.reader.read_logit` | [A] test `:301-303`; [B] `tensor_mapping.py:3520` |
| FFN write | `layers.{i}.ffn_connection.writer.write_logit` | [A] regex; [B] `tensor_mapping.py:3521` |
| FFN retention | `layers.{i}.ffn_connection.writer.discount.retention_logit` | [A] regex; [B] `tensor_mapping.py:3522` |
| shortcut read | `layers.{i}.shortcut_moe_reader.read_logit` | [A] test `:317-319`; [B] `tensor_mapping.py:3523` |
| final read | `wide_residual_readout.read_logit` | [A] `model.py:288-289`; [B] `tensor_mapping.py:10` |

The [A] regex (`model.py:120-124`) is more permissive than [B]'s fixed names: after `{attention|ffn|shortcut_moe}` it
accepts `_connection.reader.`, `_connection.writer.`, `_connection.writer.discount.` or `_reader.` before any of
`read_logit|write_logit|retention_logit`. An engine loader should accept the same set (Q3).

Total scalar count: 40 mixer connections × 9 + 32 FFN connections × 9 + 28 shortcut readers × 3 + 3 = **735**.

### 2.2 Read equation

For a reader with logits `read_logit[0..2]` and its RMSNorm gain `g`:

```
r[s]  = sigmoid(read_logit[s])                       s = 0,1,2     # in (0,1); NOT normalised across s; scalar per stream
m[c]  = r[0]*S[0][c] + r[1]*S[1][c] + r[2]*S[2][c]   c = 0..H-1
x     = RMSNorm(m; g, eps_n)                         # section 3; this is the sublayer input
```

- [A] reference form: `factors = sigmoid(read_logit.float())`, `matmul(factors.to(stream dtype), streams[T,3,H])`
  (`wide_residual.py:441-447`). [A] production kernel: `wide_residual.py:192-196` (per stream:
  `factor = 1/(1+exp(-logit))` in fp32, rounded to the stream dtype, then `mix = fma(factor, x, mix)` in fp32).
- [B]: sigmoid applied once at conversion (`nemochonk.py:162-163`), then `weights[1×3] @ streams[3×(H·T)]`
  (`nemochonk.cpp:228-231`).
- Mixing weights are a **plain element-wise sigmoid** — no softmax, no renormalisation, no bias. [A+B]
- They are **scalars per stream**, identical for all 3072 channels and all tokens. [A+B]
- They are **constants** (learned parameters, no dependence on the input) → pre-fold at load. [A+B]; [B] literally does
  this in its converter ("the stream weights are constant, so apply sigmoid once during conversion", `nemochonk.py:161`).

### 2.3 Write (update) equation

For a connection with `write_logit[0..2]`, `retention_logit[0..2]`, `max_forget = 0.1`, and sublayer output `u ∈ R^H`:

```
w[s]    = 2 * sigmoid(write_logit[s])                          # in (0, 2)
rho[s]  = 1 - max_forget * sigmoid(-retention_logit[s])        # in (0.9, 1) ;  = 1 - 0.1/(1 + exp(retention_logit[s]))
S[s][c] <- rho[s] * S[s][c] + w[s] * u[c]                      for s = 0,1,2 and c = 0..H-1
```

- [A] reference form: `wide_residual.py:473-484` (`write = 2*sigmoid(write_logit)`,
  `retention = 1 - max_forget*sigmoid(-retention_logit)`, `addcmul(residuals*retention, update, write)`).
- [A] production kernel: `wide_residual.py:178-191` (`write = sigmoid(wl)*2.0`,
  `retention = fma(sigmoid(-rl), -max_forget, 1.0)`, `x = fma(update, write, f32(x)*retention)` then cast to the stream
  dtype). The CuTe-DSL all-reduce variant computes the same two constants
  (`_all_reduce_wide_residual_cutedsl.py:300-306`).
- [B]: `write → 2*sigmoid`, `retention → diag(1 - max_forget*sigmoid(-x))` at conversion (`nemochonk.py:164-169`);
  `streams = mix @ streams + w[3×1] @ u[1×(H·T)]` (`nemochonk.cpp:232-236`).
- The **same** `u` is written to all three streams; only the scalar gain `w[s]` and the scalar decay `rho[s]` differ.
  Streams never mix with each other (the retention matrix is diagonal). [A+B]
- Sign convention to get right: retention uses `sigmoid(` **minus** `retention_logit)`. A large positive logit means
  "retain everything" (`rho → 1`); a large negative logit means maximal forgetting (`rho → 0.9`). [A+B]
- The write happens **after** the sublayer body and uses the pre-write streams of the *current* depth (i.e. not the
  streams as they were when the sublayer read, if another write happened in between — relevant only for the MoE
  shortcut, §6). [A+B]

For an MoE sublayer `u = routed_output + shared_output` (one write, with the FFN connection's constants).
[A] `model.py:664-667, 673-685` (passed as `update` and `extra_update`, summed in fp32 inside the kernel,
`wide_residual.py:164-173`); [B] `nemochonk.cpp:213` (`ggml_add` inside `build_latent_moe`), `:265`.

`retention.init = 0.999` and `write_init_scale = 0.01` are training initialisations and are not used at inference
[GUESS: not referenced by either implementation; `rho = 0.999` corresponds to `retention_logit = ln(99) ≈ 4.595`].

### 2.4 Numeric precision in the reference [A] (Nano, CUDA production path)

The fused Triton kernel (`wide_residual.py:115-237`, selected when on CUDA, norm weight is bf16/fp16 and the stream
dtype is fp32 or the weight dtype — `wide_residual.py:514-519`) performs, per token row:

1. `u32 = f32(update) [+ f32(extra_update)]` — the sublayer output arrives in bf16 (`:164-173`).
2. For each stream: `x_new = fma(u32, w[s], f32(S[s]) * rho[s])` with **fp32** `w`, `rho`; then `S[s] <- bf16(x_new)`
   (stream dtype; Nano streams are bf16 because `residual_in_fp32` is False) (`:178-191`).
3. For each requested read (one or two per call): `mix += f32(bf16(r[s])) * f32(S[s])` using the just-rounded stream
   and the read factor **rounded to the stream dtype** (`:192-202`).
4. `x = f32(bf16(mix))` (the mix is rounded to the norm-weight dtype), `var = sum(x*x)/H`,
   `out = bf16( x * rsqrt(var + eps) * f32(g) )` (`:76-81`).
5. Optional MXFP8 quantisation of `out` (§2.6).

The non-fused fallback (`wide_residual.py:520-528`, CPU / batch-invariant mode) differs in rounding only: it rounds
`w` and `rho` to the stream dtype before use (`:476-479`), evaluates the write (`S*rho`, then `addcmul`, `:480-484`)
and the 3-term read mix (`matmul`, `:444`) entirely in the stream dtype (bf16 on Nano) instead of fp32, and multiplies
by the gain in bf16 (`vllm/ir/ops/layernorm.py:19-21`). With bf16 streams that would round `rho ≈ 0.999` to 1.0 or 0.99609375, so the two
[A] paths are *not* numerically interchangeable on Nano. **Use fp32 coefficients** (the production path; also what
[B] does). See Q8.

[B] keeps streams, coefficients and norms in fp32 throughout (`nemochonk.cpp:227-236`; `nemochonk.py:176-179` forces
the retention matrix to F32).

Engine recommendation: keep `w`, `rho`, `r` as fp32 constants; keep the streams in fp32 (cheap: 36.9 kB/token) and
provide an optional "reference-rounding" mode that rounds the streams to bf16 after each write, the read factor to
bf16, the mix to bf16 before the norm and the norm output to bf16, for bit-level comparisons against [A]. Which of the
two is closer to how the checkpoint was trained cannot be determined from the sources (Q1).

### 2.5 Exploitable properties

- **Pre-folded constants.** At load compute once per connection `r[3]`, `w[3]`, `rho[3]` in fp32 (§2.2, §2.3). [A+B]
- **Fuse "write of sublayer k" with "read(s) of sublayer k+1".** [A] does exactly this: one pass over the 3×3072 row
  performs the write and up to two reads (+ their sums of squares for the RMSNorm), so the streams are touched once
  per sublayer (`wide_residual.py:503-577`; wiring `model.py:396, 569-575, 673-685, 757-768`). The two-read case is
  "next block is an MoE block": its mixer read and its shortcut read are both taken from the same post-write streams.
  The last block's final write is fused with the final readout (`model.py:762-768`).
- **Shortcut path is independent of the mixer** (§6): the routed-expert half of an MoE block can start as soon as the
  block-input streams exist, concurrently with GDP/attention. [A] runs it on a side CUDA stream
  (`model.py:329, 351-362, 495-522`; the fork states the property in words: "The routed experts depend only on the
  block input (the normed shortcut), so they can start before the mixer", `routed_moe_overlap.py:6-7`). An engine can run routed-expert GEMMs on other
  cores/devices while the mixer runs.
- **Position-wise.** No cross-token coupling at top level, so prefill parallelises trivially over tokens outside
  `GDP()`/`ATTN()`. [A+B]
- [DERIVED] Because all streams start as `e` and every write adds the same `u` with scalar gains, each read at depth
  `L` equals `c_e·e + Σ_{k<L} c_{L,k}·u_k` with load-time constants
  `c_{L,k} = Σ_s r_s^{(L)} w_s^{(k)} Π_{k<j<L} rho_s^{(j)}` and `c_e = Σ_s r_s^{(L)} Π_{j<L} rho_s^{(j)}`, where
  `k`, `j` index the 72 writes in sublayer order and `L` is the number of writes that precede the read (the mixer
  read and the shortcut read of a block share the same `L`). The 3-stream recursion is the cheap way to evaluate
  this; the closed form is only useful as an independent unit test of an implementation (in fp32/fp64, not under
  bf16 stream rounding).
- [DERIVED] Block 0's mixer read happens before any write, when all three streams equal `e`, so its mix is
  `(r_0 + r_1 + r_2)·e` with the three sigmoids of `layers.0.attention_connection.reader.read_logit` — a cheap
  sanity check for a loader (in [A]-exact mode the sum is still three FMAs with bf16-rounded factors, §2.4).

### 2.6 Activation quantisation attached to the read in [A] (cross-reference to the quantisation section)

When the consumer of a read is an MXFP8 linear layer, the fused kernel additionally emits the normed vector as
**MXFP8 dynamic activations**: FP8-E4M3 values with one power-of-two scale per 32 consecutive channels
(`wide_residual.py:84-112`; enabling condition `:529-535`: consumer advertises the `kMxfp8Dynamic` input key, the
RMSNorm gain's dtype is bf16, `H % 128 == 0`). Math, for each block `B` of 32 channels of the bf16-rounded norm output
`y`:

```
amax  = max_{c in B} |y[c]|
t     = amax * fl32(1/448)                          (float32 multiply by the rounded reciprocal, NOT a division;
                                                     wide_residual.py:88)
E     = biased exponent of t ; M = 23-bit mantissa of t
E8    = min(E + ((M != 0) and (E != 0 or M > 0x400000)), 254)      # scale = 2^(E8-127) = smallest power of two >= t
inv   = 0 if E8 == 0 else 2^(127 - E8)
q[c]  = fp8_e4m3( clamp(y[c] * inv, -448, +448) )   round-to-nearest-even
value represented = q[c] * 2^(E8 - 127)
```

Which reads carry a consumer linear in [A] (`model.py:415-445, 554-568, 766-768`):

| read | consumer passed to the fused read | normed bf16 also kept? |
|---|---|---|
| GDP mixer read | `wqkv_gate` (stacked `wq`,`wk`,`wv`,`wo_gate`; `gdp.py:1535`) | yes (`w_decay_beta` reads the bf16 normed vector, `gdp.py:1128`) |
| DSA mixer read, layer **with** indexer (all Nano `*`) | none | yes (bf16 only; the attention module handles its own inputs) |
| shortcut read | `routed_expert_down_proj` | yes (the router `gate` reads the bf16 normed vector) |
| FFN read (dense) | `ffn.ffn.w1` | no |
| FFN read (MoE) | `shared_experts.w1` | no |
| final readout | none | yes |

[B] performs **no** activation quantisation; it only rounds the weights to their FP8 grid at conversion
(`nemochonk.py:131-140`). This is an [A]-vs-[B] difference; [A] is authoritative for the released checkpoint
(`quantization.qformat_act = fp8_e4m3`, `qdynamic_act = true`, `qscheme_act = BLOCK`). Details of which linears are
MXFP8 and how they consume these activations belong to the quantisation section; the point here is that the
quantiser sits **after** the RMSNorm gain and operates on 32-channel blocks of the 3072-wide normed vector (96 blocks).

---

## 3. Normalisation layers at top level

All top-level norms are **RMSNorm with a learned per-channel gain, no bias, no mean subtraction**, `eps = 1e-5`
inside the square root, applied **to the read mix (pre-norm)**. There is no post-norm and no norm on the write path.

```
RMSNorm(x; g, eps):   var = (1/n) * sum_c x[c]^2 ;   y[c] = x[c] * (var + eps)^(-1/2) * g[c]          n = len(x)
```

- [A] `vllm/ir/ops/layernorm.py:10-21` (fp32 compute; `rsqrt(variance + epsilon)`; gain multiply after rounding to the
  weight dtype) and the fused kernel `wide_residual.py:76-81` (gain multiply in fp32). Class `RMSNorm`,
  `vllm/model_executor/layers/layernorm.py:36-74`.
- [B] `B:src/llama-graph.cpp:2049-2082` (`ggml_rms_norm` then multiply by the weight),
  `B:ggml/src/ggml-cpu/ops.cpp:4296` (`scale = 1/sqrt(mean + eps)`), eps = `f_norm_rms_eps`
  (`nemochonk.cpp:6`, written from `norm_eps` by `B:conversion/base.py:2099-2100`).

| norm | applied to | width | eps | checkpoint tensor | sources |
|---|---|---|---|---|---|
| mixer pre-norm | mixer read mix | 3072 | 1e-5 | `layers.{i}.attention_norm.weight` | [A] `model.py:333, 245-246`, test `:285`; [B] `nemochonk.cpp:97,240`, `tensor_mapping.py:252` |
| FFN pre-norm | FFN read mix (dense FFN input; MoE **shared-expert** input) | 3072 | 1e-5 | `layers.{i}.ffn_norm.weight` | [A] `model.py:340-342, 247-248`, test `:300`; [B] `nemochonk.cpp:149,254`, `tensor_mapping.py:627` |
| shortcut pre-norm | shortcut read mix (router + routed-expert down-projection input) | 3072 | 1e-5 | `layers.{i}.shortcut_moe_pre_norm.weight` | [A] `moe.py:303-305`, `model.py:249-250`, test `:314-316`; [B] `nemochonk.cpp:167,241`, `tensor_mapping.py:3524` |
| final norm | final readout mix | 3072 | 1e-5 | `norm.weight` | [A] `model.py:752, 284-285`; [B] `nemochonk.cpp:87,269`, `tensor_mapping.py:111` |

Counts for Nano: 40 mixer pre-norms, 32 FFN pre-norms, 28 shortcut pre-norms, 1 final norm = 101 read+norm operations
per token.

Norms that live *inside* sublayer bodies and are specified in their own sections (listed so nothing is missed):
`routed_expert_norm` (RMSNorm over the 768-wide latent, eps 1e-5, [A] `moe.py:326`), GDP `o_norm`, and the DSA
indexer's `q_input_norm`/`k_norm` (these two are **LayerNorm with bias** and use `dsa.norm_eps = 1e-6`:
[B] `nemochonk.cpp:136-139,367-370`, `nemochonk.py:81`; [A] `mistral.py:604`,
`vllm/models/mistral/mistral_large5/nvidia/indexer.py:606-608,624`) [A+B]. The only non-RMS *parametrised* norm
layers in the model are those indexer LayerNorms. (The GDP body additionally L2-normalises its q/k vectors, a
parameter-free operation with its own eps — [B] `nemochonk.cpp:455-456`; see the GDP section.)

Note on the default: the fork's `RMSNorm` class defaults to `eps = 1e-6`
(`vllm/model_executor/layers/layernorm.py:48`); every ML5 top-level norm overrides it with `config.rms_norm_eps`
= 1e-5 (`model.py:333,341,752`, `moe.py:304,326`). Do not pick up the class default.

---

## 4. Dense FFN (`-` sublayers; Nano sublayers 1, 3, 69, 71)

```
FFN(x):                       x: [3072]  (output of the FFN pre-norm)
    a = W1 @ x                # [12288]   W1 = layers.{j}.ffn.ffn.w1.weight  [12288, 3072], no bias
    z = act(a)                # [12288]
    u = W2 @ z                # [3072]    W2 = layers.{j}.ffn.ffn.w2.weight  [3072, 12288], no bias
    return u

act(a) = ( relu( 16 * tanh(a / 16) ) )^2
       = 256 * tanh(a/16)^2  if a > 0,  else 0            # equivalent closed form; range [0, 256)
```

- Order of operations: **tanh soft-clamp first, then ReLU, then square**. Non-gated (no third matrix, no gate
  product). [A] `vllm/models/mistral/mistral_large5/nvidia/mlp.py:17-35, 38-39, 72-109`
  (`clamped = 16*tanh(x*(1/16)); relu = max(0, clamped); out = relu*relu`); [B] `B:src/llama-graph.cpp:2214-2219,
  2332-2339` (`relu(limit*tanh(x/limit))` then `sqr`), `nemochonk.cpp:258-263`, `relu_clamp = 16` at `:26`. [A+B]
- Both linears have `bias=False`: [A] `mlp.py:87-101`; [B] passes `nullptr` biases, `nemochonk.cpp:258-263`.
- Shapes: [A] `model.py:364-371` (`hidden_size=3072`, `intermediate_size=12288`); [B] `nemochonk.cpp:157-158`.
- Checkpoint names: `layers.{j}.ffn.ffn.w1.weight`, `layers.{j}.ffn.ffn.w2.weight`, each with a companion
  `…​.qscale_weight` ([A] `model.py:259-260`, test `:304-305`; [B] `tensor_mapping.py:3537-3538`). [A] also accepts
  the alias prefix `feed_forward.` (`model.py:261-262`); the only place the sources show it is a *dense-FFN* MTP layer
  (`mtp_layers.0.feed_forward.w1.weight`, test `:533-535`, a Flash-style fixture). Nano's MTP block is MoE
  (`mtp.is_moe = true`), so this alias is not expected in the Nano trunk or MTP head; accept it anyway.
- `qscale_weight` shapes [DERIVED from `block_size_out = 1`, `block_size_in = 32`; [B] `nemochonk.py:97` repeats the
  scale 32× along dim 1, [A] `model.py:156-178` views the weight as `[m, out/m, n, in/n]` for a scale `[m, n]`]:
  `w1.qscale_weight = [12288, 96]`, `w2.qscale_weight = [3072, 384]`; scale `[o, g]` covers input columns
  `32g .. 32g+31` of output row `o`. Blocks run along the **input** axis.
- Precision in [A]: `a` is bf16 (output of the `w1` linear); the activation is evaluated in fp32 from that bf16 value
  and rounded to bf16 **once, after the square** (`mlp.py:32-35`). Note the routed-expert fallback helper
  `clamped_relu2` in `moe.py:195-199` uses a *different* rounding point (round to bf16 after the tanh clamp, then
  relu and square in bf16); for the dense FFN and the shared expert the single-rounding kernel in `mlp.py` is the one
  used (`moe.py:374-381` builds the shared expert from the same `ClampedReLU2FeedForward` class).
- `nan` propagates through the `max` (`tl.PropagateNan.ALL`, `mlp.py:34`) — irrelevant unless debugging.
- Weight/activation quantisation: both `w1` and `w2` are MXFP8 linears in the Nano checkpoint (bf16 `weight` +
  fp32 `qscale_weight`, one scale per 32 input columns per output row: [B] `nemochonk.py:95-100,131-140`;
  [A] `model.py:152-181, 910-975`). The input of `w1` arrives pre-quantised from the fused read (§2.6). See the
  quantisation section for the exact weight grid and for the activation quantisation in front of `w2`.

The MoE **shared expert** has the identical structure with width 4096 (`shared_experts.w1 [4096, 3072]`,
`shared_experts.w2 [3072, 4096]`, same activation, no bias) — [A] `moe.py:374-381`; [B] `nemochonk.cpp:175-176,
207-212`. It is described in the MoE section; it is mentioned here because it shares the FFN pre-norm and the FFN
connection.

---

## 5. Block structure and checkpoint indices

### 5.1 The four block kinds

Let `S` be the 3 streams at block entry. `READ(S, conn, norm)` = §2.2 + §3; `WRITE(S, conn, u)` = §2.3.

```
BLOCK "M" (GDP only):                       blocks 2, 6, 11, 16, 21, 26, 31, 35
    x  = READ(S, attention_connection, attention_norm)
    u  = GDP(x)
    S  = WRITE(S, attention_connection, u)

BLOCK "M-" (GDP + dense FFN):               blocks 0, 1, 38, 39
    x  = READ(S, attention_connection, attention_norm)
    u  = GDP(x)
    S  = WRITE(S, attention_connection, u)
    y  = READ(S, ffn_connection, ffn_norm)
    u2 = FFN(y)
    S  = WRITE(S, ffn_connection, u2)

BLOCK "ME" / "*E" (mixer + latent shortcut MoE):     20 + 8 blocks
    x  = READ(S, attention_connection, attention_norm)
    xs = READ(S, shortcut_moe_reader, shortcut_moe_pre_norm)      # same S as the line above (block input)
    u  = GDP(x)  or  ATTN(x)
    S  = WRITE(S, attention_connection, u)
    y  = READ(S, ffn_connection, ffn_norm)                         # post-mixer streams
    u2 = MOE(y, xs)        # = SharedExpert(y) + RoutedPath(xs)
    S  = WRITE(S, ffn_connection, u2)
```

[A] `model.py:415-445` (which reads a block needs at entry), `:476-477` (first block reads without a write),
`:524-530` (mixer), `:549-575` (mixer write fused with FFN read), `:590-669` (MoE / dense body), `:673-685` (final
write of the block fused with the next block's reads). [B] `nemochonk.cpp:238-268`. [A+B]

Read/write ordering facts that matter:

- The mixer read and the shortcut read of a block are both taken from the streams **after the previous block's last
  write** (they are the "next reads" fused into that write). [A] `model.py:757-761`; [B] `nemochonk.cpp:240-241`.
- There is exactly one write per sublayer symbol: 72 writes per token.
- A lone `M` block performs no FFN read/write at all (`ffn_norm`, `ffn_connection` do not exist for it):
  [A] `model.py:336-343`; [B] `nemochonk.cpp:145-147`.

### 5.2 Sublayer body interfaces (placeholders)

| placeholder | input(s) | output | state | section |
|---|---|---|---|---|
| `GDP(b, x, pos)` | `x[3072]` normed (plus its MXFP8 form in [A]) | `u[3072]` (after `attention.wo`) | conv state + per-head fast-weight state, updated in place | GDP section |
| `ATTN(b, x, pos)` | `x[3072]` normed | `u[3072]` (after `attention.wo`) | KV cache row + indexer cache row appended | sparse-attention section |
| `FFN(b, y)` | `y[3072]` normed | `u[3072]` | none | §4 |
| `MOE(b, y, xs)` | `y[3072]` (shared expert), `xs[3072]` (router + routed experts) | `u[3072] = shared + routed` | none | MoE section |

### 5.3 Which checkpoint index feeds what

Both loaders **collapse the sublayer index to the block index** and then identify tensors purely by the rest of the
name: [A] `model.py:291-301` with `blocks_of_sublayers` (`layer_pattern.py:44-52`); [B] `nemochonk.py:117-130`
(which also raises on a duplicate name after collapsing, so the mixer-sublayer and FFN-sublayer name sets are
disjoint in the real checkpoint). An engine should do the same: for block `b` with sublayer indices `(i, j)` look up
`layers.i.<suffix>` **or** `layers.j.<suffix>`.

Global tensors:

| tensor | shape | use |
|---|---|---|
| `tok_embeddings.weight` (also accepted: `mm_embeddings.tok_embeddings.weight`) | [262144, 3072] | embedding — [A] `model.py:282-283`; [B] `tensor_mapping.py:20` |
| `norm.weight` | [3072] | final RMSNorm gain |
| `output.weight` | [262144, 3072] | unembedding — [A] `model.py:286-287`; [B] `tensor_mapping.py:88` |
| `wide_residual_readout.read_logit` | [3] | final read |
| `mtp_*`, `mm_embeddings.vision_*`, `*.image_tokens_fake_quantizer*` | — | not part of the text trunk ([A] `model.py:125-130, 278-281`) |

Per-sublayer tensors relevant to this section (`i` = mixer sublayer index, `j = i+1` = FFN sublayer index):

| tensor suffix | shape | index where it is **known** to live | evidence |
|---|---|---|---|
| `attention_norm.weight` | [3072] | `i` | [A] test `:285` (slot 0) |
| `attention_connection.reader.read_logit` | [3] | `i` | task sample (`layers.0.attention_connection…`), [A] test `:286-294` |
| `attention_connection.writer.write_logit` | [3] | `i` | same |
| `attention_connection.writer.discount.retention_logit` | [3] | `i` | same |
| `attention.*` (GDP or DSA body) | — | `i` | task samples (`layers.0.attention.decay.A_log`, `layers.12.attention.indexer.wq_b.weight`) |
| dense: `ffn_norm.weight` | [3072] | `j` | [A] test `:300` (slot 1) |
| dense: `ffn_connection.{reader.read_logit, writer.write_logit, writer.discount.retention_logit}` | [3] each | `j` | [A] test `:301-303` (slot 1) |
| dense: `ffn.ffn.w1.weight` (+`.qscale_weight`) | [12288, 3072] | `j` | task sample `layers.1.ffn.ffn.w1.qscale_weight`; [A] test `:304` |
| dense: `ffn.ffn.w2.weight` (+`.qscale_weight`) | [3072, 12288] | `j` | [A] test `:305` |
| MoE: `shortcut_moe_pre_norm.weight` | [3072] | **`i` (the mixer index)** | [A] test `:314-316` (slot 5 = the `*`) |
| MoE: `shortcut_moe_reader.read_logit` | [3] | **`i`** | [A] test `:317-319` |
| MoE: `gate.weight`, `router_biases`, `routed_expert_down_proj.*`, `experts.{n}.w1/w2.*`, `shared_experts.w1/w2.*` | (MoE section) | **`i`** | task samples `layers.12.router_biases`, `layers.12.shared_experts.w1.qscale_weight`, `layers.12.experts.0.w1.weight`; [A] test `:320-328` |
| MoE: `ffn_norm.weight`, `ffn_connection.*`, `routed_expert_norm.weight`, `routed_expert_up_proj.*` | [3072] / [3] / … | **unknown: `i` or `j`** | not shown in any source; see Q2 |

So under megatron naming a `-` FFN is a standalone layer with its own index, while an MoE block's tensors that we can
verify are stored under the **mixer's** index (the fork's test comments call these "Type #0: standalone GDP",
"Type #1: standalone dense FFN", "Type #2: fused DSA + shortcut MoE", `tests/.../test_mistral_large5.py:284,299,306`).
[GUESS: by the same logic the MoE block's `ffn_norm`/`ffn_connection` are probably also under `i`, leaving the `E`
index with no tensors — plausible because the block is one fused module, but unverified.] Collapsing to the block
index makes the engine independent of this.

[B] additionally renames 1-D parameters when writing GGUF (appends `.weight` to `*_logit` and `A_log`, `.bias` to
`dt_bias` and `router_biases`, `nemochonk.py:52-55`) — a GGUF artefact, not a checkpoint fact.

---

## 6. `shortcut_moe_pos1`

In a conventional pre-norm block the whole FFN/MoE reads the residual *after* the mixer has written. Here, with
`h0` = streams at block input and `h1` = streams after the mixer write:

```
h1      = WRITE(h0, attention_connection, MIXER( READ(h0, attention_connection, attention_norm) ))
xs      = READ(h0, shortcut_moe_reader, shortcut_moe_pre_norm)        # <- reads h0, NOT h1
y       = READ(h1, ffn_connection,      ffn_norm)
routed  = routed_expert_up_proj( RMSNorm_768( Experts_topk( routed_expert_down_proj(xs) ; routing = gate(xs) ) ) )
shared  = SharedExpert(y)
h2      = WRITE(h1, ffn_connection, routed + shared)
```

What is shortcut around what: **the router (`gate`) and the routed latent experts skip the mixer sublayer** — their
input is a dedicated read (own `read_logit[3]`, own RMSNorm gain `shortcut_moe_pre_norm`) of the streams at the
position of the block's *first* sublayer, i.e. the same stream state the mixer itself reads. Only the shared expert
sees the mixer's output. The MoE's single write still lands after the mixer write, through the FFN connection.

- [A] `model.py:436-445` (the shortcut read is declared as a block-entry read, with `routed_expert_down_proj` as its
  consumer), `:498-522` and `:645-659` (router and down-projection are fed from `block_input[1]`),
  `moe.py:298-305` (reader + norm), `moe.py:431-453` (`gate(router_input)`, `routed_expert_down_proj(down_proj_input)`,
  `shared_experts(ffn_input)`), `model.py:664-667` (sum).
- [B] `nemochonk.cpp:241` (shortcut read taken before the mixer), `:189-214` ("the routed ones run in a latent space
  and read the shortcut"), and for the single-stream MTP block `:333-335` ("the shortcut reads the input of the
  block").
- [A] refuses any checkpoint with `shortcut_moe_pos1 != true` (`mistral.py:523`), so there is no other variant to
  implement for the trunk. [GUESS: "pos1" names the read position — sublayer position 1 of the fused pair, i.e. the
  mixer's input — as opposed to position 2, the FFN's own input. The name is not explained in either source; the
  behaviour above is read, the etymology is not.]

Consequences for an engine:

- The routed path (`gate` → top-10 selection → 10 expert MLPs in the 768-latent → latent RMSNorm → up-projection)
  depends only on `h0`. It can be scheduled **in parallel with** the mixer of the same block; only the final add
  needs both. [A] exploits this (`routed_moe_overlap.py`, `model.py:495-547`).
- `xs` must be computed (or the block-input streams preserved) **before** the mixer write overwrites the streams.
  The fused "previous write + two reads" pass of §2.5 gives `x` and `xs` together.
- For MTP the same module is used without a wide residual (`uses_wide_residual=False`, single stream):
  [A] `mtp.py:156`, test `:502`; [B] `nemochonk.cpp:90, 284-350`. See the MTP section.

---

## 7. Complete per-token trunk pseudocode (incremental form)

The top level is identical for prefill and decode: it is applied independently to every token row. A prefill of `T`
tokens is this procedure for `T` rows (in any order across rows *outside* `GDP`/`ATTN`, which impose their own
causal order); a decode step is `T = 1`; an MTP verification batch is a small `T` of consecutive positions.
No top-level tensor persists between tokens.

Load-time constant folding (fp32):

```
for each block b (0..39), with tensors resolved per section 5.3:
    rA[b][s]   = sigmoid(attention_connection.reader.read_logit[s])
    wA[b][s]   = 2 * sigmoid(attention_connection.writer.write_logit[s])
    rhoA[b][s] = 1 - 0.1 * sigmoid(-attention_connection.writer.discount.retention_logit[s])
    gA[b]      = attention_norm.weight                       # [3072]
    if block has FFN ('-' or 'E'):
        rF[b][s], wF[b][s], rhoF[b][s]  likewise from ffn_connection.*
        gF[b]  = ffn_norm.weight                             # [3072]
    if block FFN is 'E':
        rS[b][s] = sigmoid(shortcut_moe_reader.read_logit[s])
        gS[b]    = shortcut_moe_pre_norm.weight              # [3072]
rOut[s] = sigmoid(wide_residual_readout.read_logit[s])
gOut    = norm.weight                                        # [3072]
```

Helpers:

```
READ(S, r, g):                       # S: [3][3072]
    m[c]  = r[0]*S[0][c] + r[1]*S[1][c] + r[2]*S[2][c]
    var   = (1/3072) * sum_c m[c]^2
    k     = 1 / sqrt(var + 1e-5)
    return x[c] = m[c] * k * g[c]                            # [3072]
    # [A]-exact rounding: r -> bf16 ; m -> bf16 before var ; x -> bf16 ; then optional MXFP8 (section 2.6)

WRITE(S, w, rho, u):                 # u: [3072]
    for s in 0..2: for c in 0..3071:
        S[s][c] = rho[s] * S[s][c] + w[s] * u[c]             # one FMA: fma(u, w, S*rho)
    # [A]-exact rounding (Nano): u is bf16 on entry, result stored as bf16
```

Trunk step:

```
function TRUNK_STEP(token_id, pos, need_logits, need_h_for_mtp):
    e = tok_embeddings.weight[token_id]                      # [3072]
    S[0] = S[1] = S[2] = e                                   # 3 independent copies

    x  = READ(S, rA[0], gA[0])                               # block 0 entry read (no preceding write)
    xs = none                                                # block 0 is "M-": no shortcut

    for b in 0..39:
        # --- mixer sublayer -------------------------------------------------------------
        # invariant: x  = READ(S, rA[b], gA[b])   taken from the block-input streams
        #            xs = READ(S, rS[b], gS[b])   if block b is an MoE block, same streams
        if kind[b].mixer == 'M':  u = GDP(b, x, pos)         # updates GDP recurrent state of block b
        else:                     u = ATTN(b, x, pos)        # appends KV + indexer cache rows of block b
        # (an engine may launch ROUTED(b, xs) here, concurrently with the mixer)

        WRITE(S, wA[b], rhoA[b], u)

        # --- FFN sublayer (if any) ------------------------------------------------------
        if kind[b].ffn == '-':
            y  = READ(S, rF[b], gF[b])
            u2 = FFN(b, y)                                   # section 4
            WRITE(S, wF[b], rhoF[b], u2)
        elif kind[b].ffn == 'E':
            y  = READ(S, rF[b], gF[b])
            u2 = MOE(b, y, xs)                               # = SHARED(b, y) + ROUTED(b, xs)
            WRITE(S, wF[b], rhoF[b], u2)

        # --- reads for the next block (fused with the WRITE just above in an optimised engine) ---
        if b < 39:
            x  = READ(S, rA[b+1], gA[b+1])
            xs = READ(S, rS[b+1], gS[b+1]) if kind[b+1].ffn == 'E' else none

    if not (need_logits or need_h_for_mtp): return           # need_h_for_mtp: see the MTP caveat in section 1.4
    h      = READ(S, rOut, gOut)                             # final hidden, [3072]; also the MTP input
    if not need_logits: return h
    logits = output.weight @ h                               # [262144], float32 accumulation, no bias
    return h, logits
```

Optimised single-pass form of "WRITE then up to two READs" (what [A]'s fused kernel computes,
`wide_residual.py:154-237`), for one token:

```
acc1 = acc2 = 0-vectors[3072]
for s in 0..2:
    S[s] = fma(u, w[s], S[s]*rho[s])            # vector FMA over 3072 channels
    acc1 = fma(r1[s], S[s], acc1)
    acc2 = fma(r2[s], S[s], acc2)               # only if a second read is needed (next block is MoE)
k1 = rsqrt(dot(acc1,acc1)/3072 + 1e-5) ;  x1 = acc1 * k1 * g1
k2 = rsqrt(dot(acc2,acc2)/3072 + 1e-5) ;  x2 = acc2 * k2 * g2
```

Per-token work at top level (excluding sublayer bodies): 72 writes × 9216 FMAs, 101 reads × 9216 FMAs, 101 RMSNorms
over 3072, one 262144×3072 GEMV when logits are needed.

---

## 8. [A] vs [B] differences relevant to this section

| topic | [A] vLLM fork (authoritative) | [B] llama.cpp | matches released checkpoint |
|---|---|---|---|
| stream dtype | bf16 for Nano (`residual_in_fp32` False), each write computed in fp32 then rounded | fp32 | [A] by definition; see Q1 |
| read/write/retention constants | fp32 logits; read factor rounded to stream dtype; write/retention fp32 in the fused kernel | sigmoid etc. folded at conversion, fp32 | same math |
| norm output | rounded to bf16 | fp32 | same math |
| activation quantisation after the read | MXFP8 dynamic (32-channel blocks) for reads feeding MXFP8 linears | none | [A] |
| FFN activation | fp32 compute from bf16 input, one rounding after the square | fp32 | same math |
| logits | bf16 operands, fp32 accumulate | fp32 hidden × GGUF-typed weights | same math |
| structure (block order, shortcut read position, write equation, eps) | — | — | identical in both |

No structural disagreement between [A] and [B] was found for anything in this section.

---

## OPEN QUESTIONS

- **Q1 — `residual_in_fp32` for the real Nano `params.json`.** The key is not among the provided Nano values; [A]
  reads it with default False and the fork's Nano test fixture sets False (`tests/models/mistral/test_mistral_large5.py:256,627`),
  so the reference keeps bf16 streams for Nano (fp32 for Flash). Not verified against the actual file. Also unknown:
  whether training used bf16 or fp32 streams, i.e. whether an fp32-stream engine is "more" or "less" faithful than
  [A]. Checked: `model.py:700,796-797`, `mistral.py:500-647` (key is passed through untouched), both test fixtures.
  Resolution: read the key from `params.json`; implement both modes.
- **Q2 — Sublayer index of the MoE block's `ffn_norm.weight`, `ffn_connection.*`, `routed_expert_norm.weight`,
  `routed_expert_up_proj.*`.** Verified names put the rest of an MoE block's tensors under the *mixer* index, and a
  dense FFN's tensors under its own index. For these four the index (mixer `i` or FFN `i+1`) is not shown anywhere:
  both loaders collapse to block index before matching (`model.py:291-301`, `nemochonk.py:117-130`). Resolution: list
  the safetensors header keys for `layers.12.*` vs `layers.13.*`; until then match on either index.
- **Q3 — Exact spelling of the retention tensor.** [A]'s test and [B]'s map both use
  `…_connection.writer.discount.retention_logit`; [A]'s regex would also accept `…_connection.writer.retention_logit`.
  The task's sample list only confirms `layers.0.attention_connection.writer.write_logit`. Accept both spellings.
- **Q4 — Stored dtype of the `*_logit` tensors** (fp32 vs bf16) is not visible in the sources; both implementations
  convert to fp32 before the sigmoid (`wide_residual.py:443,476,478`; `nemochonk.py:162-169`). Convert to fp32 on load.
- **Q5 — Logit soft cap.** [A] applies `cap*tanh(logits/cap)` if the config has `softmax_tanh_gating`
  (`model.py:1067-1070`, `logits_processor.py:113-120`). The key is not in the provided Nano values and the ML5 remap
  does not create it, so the spec says "none". If the real `params.json` contains it, it must be applied ([B] has no
  such step).
- **Q6 — Unused `residual.wide_residual` fields.** `wide_embedding` (false), `write_init_scale`, `retention.init`,
  `residual_discount` (null) are read by neither implementation. I treat the last three as training-only; what
  `wide_embedding=true` or a non-null `residual_discount` would change is unknown (the checkpoint path
  `writer.discount.retention_logit` suggests "discount" is the retention module itself, but that is a guess).
  Not a risk for Nano as configured.
- **Q7 — Activation quantisation fidelity.** [A] quantises the normed read to MXFP8 before MXFP8 linears; [B] does
  not. Whether a given consumer linear actually takes the pre-quantised input or re-quantises internally depends on
  kernel selection in [A] (`get_input_quant_key`, `wide_residual.py:529-535`) which I did not trace beyond the read
  itself; the resulting math should be the same block-32 E4M3 quantisation either way, but that equivalence, and the
  quantisation in front of `w2` (after the activation), must be confirmed in the quantisation section.
- **Q8 — Two rounding behaviours inside [A].** The fused CUDA kernel uses fp32 `w`/`rho`; the fallback rounds them to
  the stream dtype (bf16 on Nano), which changes `rho` materially (§2.4). I specify fp32 because it is the production
  path and matches [B]; there is no source stating which one training matched.
- **Q9 — `tok_embeddings` name and dtype.** [A] accepts `tok_embeddings.weight` and
  `mm_embeddings.tok_embeddings.weight` (`model.py:282`); which one the Nano checkpoint uses, and whether it is bf16,
  was not verifiable without the checkpoint header. Indirect evidence from [B]: its converter has no rule that strips
  an `mm_embeddings.` prefix (`B:conversion/base.py:883-892,1960-1977`, `nemochonk.py:48-56`) and its name map only
  knows `tok_embeddings` (`tensor_mapping.py:20`), so a checkpoint storing `mm_embeddings.tok_embeddings.weight`
  would fail to convert with "Can not map tensor" — [GUESS: therefore the released Nano checkpoint most likely uses
  the plain `tok_embeddings.weight`]. Accept both.
- **Q10 — Meaning of "pos1".** Behaviour is established (§6); the reading of the name is a guess.

---

## VERIFICATION LOG

Adversarial re-derivation of this section from the sources (both repos opened and read; nothing executed from them;
the block table was recomputed with a standalone script from the pattern string). Verifier's verdict: **no equation,
shape, constant, eps, ordering or tensor name in this section was contradicted by the code.** The changes below are
one behavioural caveat, one formula made bit-exact, and several clarifications/additions.

### Changed

1. **§1.4 / §7 — MTP caveat on skipping the final read (behavioural trap, was stated too broadly).** The section said
   "during prefill only the last prompt token needs" the final read/norm and offered skipping sublayer 71 for all
   other prompt tokens. That is only safe without MTP drafting: [B] exports the normed `h` of *every* row to the draft
   head (`nemochonk.cpp:271-273`, `llama-context.cpp:1853`) and the MTP block has its own attention KV cache
   (`nemochonk.cpp:314,327`). Added the caveat, a `need_h_for_mtp` flag in `TRUNK_STEP`, and an early `return h`.
2. **§2.6 — scale threshold is a multiply, not a divide.** `t = amax / 448` → `t = amax * fl32(1/448)`
   (`wide_residual.py:88`). For bf16-valued `y` the two give the same `E8` (checked by hand: the only bf16 `amax`
   whose quotient is a power of two is `1.75·2^e`, and `448·fl32(1/448)` rounds to exactly 1.0), so this matters only
   for a bit-exact port fed non-bf16 inputs. Also clarified that the "weight dtype bf16" condition refers to the
   RMSNorm gain.
3. **§2.4 — fallback path description completed.** The non-fused path not only rounds `w`/`rho` to the stream dtype,
   it also evaluates the write and the 3-term read mix in the stream dtype (`wide_residual.py:444,480-484`).
4. **§4 — `feed_forward.` alias.** "which is what the MTP layer uses" was imprecise: the sources show it only for a
   dense-FFN MTP layer (test `:533-535`); Nano's MTP block is MoE.
5. **§1.1 — unread config fields.** `residual_discount` does not occur in the test fixture (it occurs nowhere);
   added the exact two keys each implementation does read.

### Added

- Notation: explicit statement that [B]'s ggml dimension order is the reverse of PyTorch's and no transpose is needed.
- §2.5: definition of `c_e` and of the write index in the closed form; block-0 read sanity check; the fork's own
  statement that the routed experts depend only on the block input (`routed_moe_overlap.py:6-7`).
- §3: [A] citation for the indexer LayerNorms (`indexer.py:606-608,624`), tag raised to [A+B]; warning that the
  `RMSNorm` class default eps is 1e-6 while every ML5 norm is constructed with 1e-5; GDP L2-norm pointer.
- §4: `qscale_weight` shapes `[12288, 96]` / `[3072, 384]`, blocks along the input axis.
- Q9: indirect [B] evidence for the embedding tensor name (tagged [GUESS]).

### Confirmed against the code (line numbers re-checked)

- Pattern grammar, block counter, 40-block table (20 `ME`, 8 `M`, 8 `*E`, 4 `M-`), lone-`M` blocks
  {2,6,11,16,21,26,31,35}, `*` blocks {3,7,12,17,22,27,32,36}: `layer_pattern.py:19-52`, `nemochonk.py:28,117`.
- Config remap: `mistral.py:226-233,238,519-529,531-534,536-543,575-576,636-637`; `residual_in_fp32` read with default
  False (`model.py:700`), Nano fixture False / Flash True (test `:69,256,627,641-653`).
- Embedding lookup without scale, 3× tiling along the channel axis, stream `s` = columns `[sH,(s+1)H)`:
  `model.py:780-798`, `wide_residual.py:163,177,442`; [B] `nemochonk.cpp:220,227`.
- Read: `sigmoid(read_logit)`, scalar per stream, no normalisation, then RMSNorm: `wide_residual.py:441-447,192-196`;
  [B] `nemochonk.py:162-163`, `nemochonk.cpp:228-231`.
- Write: `S <- rho*S + w*u`, `w = 2*sigmoid(write_logit)`, `rho = 1 - max_forget*sigmoid(-retention_logit)`,
  retention applied to the old stream only (not to the update): `wide_residual.py:473-484,178-191`,
  `_all_reduce_wide_residual_cutedsl.py:299-306`; [B] `nemochonk.py:164-169`, `nemochonk.cpp:232-236`
  (ggml `mul_mat` shapes checked: `mix[3,3] @ streams[3, H·T] + w[1,3]ᵀ ⊗ u[1, H·T]`; `mix` is diagonal).
- MoE write = one write of `routed + shared` (`model.py:664-685`, `wide_residual.py:164-173`; [B] `nemochonk.cpp:213,265`).
- RMSNorm: `x * rsqrt(mean(x²) + eps) * g`, eps inside the root, 1e-5: `vllm/ir/ops/layernorm.py:10-21`,
  `wide_residual.py:76-81`; [B] `llama-graph.cpp:2049-2082`, `ggml-cpu/ops.cpp:4295-4296`.
- Fused-kernel rounding points (fp32 `w`/`rho`, stream rounded after the write, read factor rounded to the stream
  dtype, mix rounded to the gain dtype before the variance, output rounded to the gain dtype): `wide_residual.py:77,81,
  179-183,193-196`.
- MXFP8 activation quantiser math and which reads carry a consumer: `wide_residual.py:84-112,529-538`,
  `model.py:415-445,554-568,766-768`.
- Dense FFN: `W2 · relu(16·tanh(a/16))² `, tanh → relu → square, no biases, no gate: `mlp.py:32-35,87-109`;
  [B] `llama-graph.cpp:2214-2219,2332-2339`, `nemochonk.cpp:258-263`, `:26`.
- Shortcut: mixer read and shortcut read both taken at block entry; router + routed down-projection read the shortcut,
  shared expert reads the post-mixer FFN read: `model.py:415-445,476-477,498-522,549-575,645-659`, `moe.py:298-305,
  431-453`; [B] `nemochonk.cpp:189-214,240-241,253-265`.
- Final read → `norm.weight` RMSNorm → `output.weight` (no bias, scale 1, soft cap None, bf16 operands with fp32
  accumulation): `model.py:751-752,762-768,827-831,1059-1070,1162-1163`, `logits_processor.py:113-124,140-182`,
  `vllm/config/model.py:2828-2849`, `vocab_parallel_embedding.py:92-93,625`; [B] `nemochonk.cpp:269-280`.
- Name mapping and sublayer→block collapse: `model.py:119-124,234-301`, test `:276-335`; [B] `nemochonk.py:117-130`,
  `tensor_mapping.py:10,20,88,111,252,627,3517-3524,3537-3542`.
- Counts: 735 mixing scalars, 101 read+norm operations and 72 writes per token.

### Not resolvable from the sources (left as Open Questions)

Q1 (training-time stream dtype), Q2 (sublayer index of the MoE block's `ffn_norm` / `ffn_connection` /
`routed_expert_norm` / `routed_expert_up_proj`), Q3, Q4, Q5, Q7, Q9 remain open as written; nothing in either repo
settles them. Q2 in particular must be settled from the safetensors header; the loader rule "collapse to block index,
match on the suffix" is what both references do and is safe either way.
