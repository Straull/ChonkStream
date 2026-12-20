# 05 — 'E' sublayers: latent mixture-of-experts (router, shared expert, routed MXFP4 experts, shortcut)

Scope: the feed-forward half of every block whose pattern symbol pair is `ME` or `*E` (28 blocks in the trunk, plus the single MTP block).
Text-only inference, Nano values resolved. The MoE is **stateless**: it has no recurrent state and no cache; every token row is processed independently.

Sources. (A) = vLLM fork, paths relative to `refs/vllm-fork/`. (B) = llama.cpp `pr35025`, paths relative to `refs/llama.cpp/`.
Tags: **[A]** read in the fork, **[B]** read in llama.cpp, **[A+B]** both agree, **[GUESS]** inference (reason given), **[DERIVED]** arithmetic/algebra on top of read facts.

Abbreviations used in citations:

| short | file |
|---|---|
| `moe.py` | `vllm/models/mistral/mistral_large5/nvidia/moe.py` |
| `mlp.py` | `vllm/models/mistral/mistral_large5/nvidia/mlp.py` |
| `model.py` | `vllm/models/mistral/mistral_large5/nvidia/model.py` |
| `wide_residual.py` | `vllm/models/mistral/mistral_large5/nvidia/wide_residual.py` |
| `mxfp4_routed_experts.py` | `vllm/models/mistral/mistral_large5/nvidia/mxfp4_routed_experts.py` |
| `fi_mxfp4.py` | `vllm/models/mistral/mistral_large5/nvidia/flashinfer_cutedsl_mxfp4_moe.py` |
| `overlap.py` | `vllm/models/mistral/mistral_large5/nvidia/routed_moe_overlap.py` |
| `mtp.py` | `vllm/models/mistral/mistral_large5/nvidia/mtp.py` |
| `fp8_scales.py` | `vllm/models/mistral/mistral_large5/nvidia/fp8_scales.py` |
| `layer_pattern.py` | `vllm/models/mistral/common/layer_pattern.py` |
| `cfg.py` | `vllm/transformers_utils/configs/mistral.py` |
| `mxfp4_utils.py` | `vllm/model_executor/layers/quantization/utils/mxfp4_utils.py` |
| `test_ml5.py` | `tests/models/mistral/test_mistral_large5.py` |
| `nemochonk.cpp` | `src/models/nemochonk.cpp` |
| `llama-graph.cpp` | `src/llama-graph.cpp` |
| `conv/nemochonk.py` | `conversion/nemochonk.py` |
| `conv/base.py` | `conversion/base.py` |
| `tensor_mapping.py` | `gguf-py/gguf/tensor_mapping.py` |

---

## 1. Constants (Nano)

| symbol | value | params.json | cite |
|---|---|---|---|
| `D` (model dim) | 3072 | `dim` | |
| `L` (latent dim) | 768 | `moe.expert_latent_dim` -> `moe_latent_size` | [A] cfg.py:582 |
| `F` (expert hidden) | 4096 | `moe.expert_hidden_dim` -> `moe_intermediate_size` | [A] cfg.py:581 |
| `E` (routed experts) | 512 | `moe.num_experts` | [A] cfg.py:579 |
| `K` (experts per token) | 10 | `moe.num_experts_per_tok` | [A] cfg.py:580 |
| shared experts | 1, hidden `F*1 = 4096`, operating in dim `D` | `moe.num_shared_experts` | [A] cfg.py:583, moe.py:374-381 |
| `routed_scale` | 3.16 | `moe.routed_scale` | [A] cfg.py:584 |
| scoring | sigmoid, renormalised over the top-K | `renorm_strategy="NORMALIZED_SIGMOID"` | [A] cfg.py:589-596; [B] conv/nemochonk.py:72-76 |
| bias space | `"score"` (bias added to sigmoid(logit)) | `moe.router_bias_space` | [A] cfg.py:588, test_ml5.py:266; [B] nemochonk.cpp:28-33 |
| `clamp` | 16.0 | `squared_relu_tanh_clamp_scale` | [A] cfg.py:532-534; [B] nemochonk.cpp:26 |
| `eps` (all three RMS norms here) | 1e-5 | `norm_eps` -> `rms_norm_eps` | [A] cfg.py:228, moe.py:304,326, model.py:340-342; [B] conv/base.py:2099-2100, llama-graph.cpp:2057 |
| expert groups | 1 (no grouped top-k) | `num_expert_groups=1` | [A] cfg.py:585-586 |
| streams `R` | 3 | `residual.wide_residual.num_residuals` | [A] cfg.py:575 |
| stream dtype | BF16 for Nano (`residual_in_fp32` absent/false) | | [A] model.py:700,796-798, test_ml5.py:256,627 |

**Trap — code default differs from Nano.** `MistralLatentMoE` itself falls back to bias space `"logit"` when the config attribute is missing (`getattr(config, "router_bias_space", "logit")`, [A] moe.py:337), whereas the params.json remap defaults to `"score"` ([A] cfg.py:588) and Nano sets `"score"` explicitly. Nano = score space; do not copy the class default.

`shortcut_moe_pos1=true` and `expert_latent_rms_norm=true` are **mandatory**: the fork refuses to load anything else [A] cfg.py:519-529. `route_every_n=1`, `first_k_dense_replace=0`, `num_expert_groups=1` from params.json are not consulted by the Nano code path (the fork derives "which blocks are MoE" purely from the pattern, cfg.py:536-549) [A].

No tensor in this sublayer has a bias term (all `bias=False`; expert kernel asserts `not moe.has_bias`) [A] moe.py:322,330, mlp.py:90,96, mxfp4_routed_experts.py:174; [B] nemochonk.cpp:194-213 (all bias args `nullptr`).

---

## 2. Where the E sublayer sits in a block, and what `shortcut_moe_pos1` means

### 2.1 Block structure

The 72-symbol pattern is folded into 40 **blocks**, each = one mixer (`M` or `*`) + at most one FFN (`-` dense, `E` MoE) [A] layer_pattern.py:19-41, cfg.py:536-545; [B] conv/nemochonk.py:28.

Nano block list [DERIVED from the pattern with layer_pattern.py:44-52]:

```
block: 0   1   2  | 3   4   5   6 | 7   8   9   10  11 | 12  13  14  15  16 | 17 18 19 20 21 | 22 23 24 25 26 | 27 28 29 30 31 | 32  33  34  35 | 36  37  38  39
type : M-  M-  M  | *E  ME  ME  M | *E  ME  ME  ME  M  | *E  ME  ME  ME  M  | *E ME ME ME M  | *E ME ME ME M  | *E ME ME ME M  | *E  ME  ME  M  | *E  ME  M-  M-
```

MoE blocks (28): 3,4,5, 7-10, 12-15, 17-20, 22-25, 27-30, 32-34, 36,37 — 8 are `*E`, 20 are `ME`. Every `*` is preceded by an FFN-less `M` block.
Pattern-slot index of the mixer of each `*E` block: 5, 12, 21, 30, 39, 48, 57, 64; the `E` symbol is the next slot.

### 2.2 Exact data flow of one MoE block  **[A+B]**

Let `S_in` (shape `[R=3, D]` per token) be the residual streams entering the block (= streams after the previous block's last write; for block 0 the embedding repeated 3x, model.py:798).

```
# --- both reads are taken from S_in, i.e. BEFORE this block's mixer writes ---      [A] model.py:415-445, 476-477
a = RMSNorm(attention_norm)      ( sum_s sigmoid(attn_read_logit[s])     * S_in[s] )   # mixer input
u = RMSNorm(shortcut_moe_pre_norm)( sum_s sigmoid(shortcut_read_logit[s]) * S_in[s] )   # "shortcut": routed-MoE input

m      = Mixer(a)                                   # GDP or sparse attention (other spec sections)
S_mid  = write_attn(S_in, m)                        #                                   [A] model.py:569-575

f      = RMSNorm(ffn_norm)( sum_s sigmoid(ffn_read_logit[s]) * S_mid[s] )   # AFTER the mixer write   [A] model.py:554-568
shared = SharedExpert(f)                            # dim D -> F -> D                   [A] moe.py:452
routed = RoutedMoE(u)                               # router + down-proj + 10 experts + latent norm + up-proj   [A] moe.py:445-451
S_out  = write_ffn(S_mid, routed + shared)          # ONE write with the SUM            [A] model.py:664-685, wide_residual.py:164-173
```

(B) builds the identical graph: `shortcut = read(hc_moe_read, ffn_pre_exp_norm)` is evaluated on `streams` before `write(hc_attn_mix, hc_attn_write, cur)`, `cur = read(hc_ffn_read, ffn_norm)` after it, and the single FFN write receives `shared + latent_up(norm(routed))` [B] nemochonk.cpp:240-241, 252-256, 265, 189-214.

### 2.3 Answer to "is the MoE fed from the residual before the preceding mixer?"

* **Router and all routed experts: YES.** `gate`, `routed_expert_down_proj` and therefore the 10 routed experts consume `u`, which is a function of `S_in` only — the same stream state the block's own mixer reads, through its **own** read weights (`shortcut_moe_reader.read_logit`) and its **own** RMSNorm (`shortcut_moe_pre_norm`). They do not depend on this block's mixer output. [A] model.py:436-444, moe.py:383-403; [B] nemochonk.cpp:241.
* **Shared expert: NO.** It consumes `f`, read from `S_mid` (after the mixer's write), through `ffn_connection.reader.read_logit` + `ffn_norm`. [A] model.py:558-568, 588-592; [B] nemochonk.cpp:254, 207-212.
* **Latent norm + up-projection** depend only on the routed experts' output, so they are also mixer-independent [A] moe.py:421-429.
* The two branches meet only in the final sum fed to the FFN write.

So per block the dependency graph is:

```
S_in ──┬─> a ─> Mixer ─> m ─> S_mid ─> f ─> SharedExpert ─┐
       └─> u ─> gate/top-k ─> down ─> 10 experts ─> norm ─> up ─┴─> (+) ─> write_ffn ─> S_out
```

Critical path = `max(T_mixer + T_attn_write + T_shared, T_routed) + T_write`. The routed branch of block `b+1` needs `S_out(b)`, which includes block `b`'s routed output, so there is **no** cross-block look-ahead; the concurrency is strictly *within* a block (routed MoE ‖ mixer+shared expert).

The fork states this property verbatim as the reason `overlap.py` exists ("The routed experts depend only on the block input (the normed shortcut), so they can start before the mixer") [A] overlap.py:6-8.

What the *name* `pos1` refers to is not explained anywhere in either repo; only the value `true` is implemented and no code path for `false` exists [A] cfg.py:523-529. Do not infer behaviour for `false`.

### 2.4 Wide-residual read/write formulas used above (summary; the wide-residual section is authoritative)

```
read(logit[3], S[3,D])      = sum_s sigmoid(logit[s]) * S[s]                        [A] wide_residual.py:441-444, 192-196; [B] nemochonk.cpp:228-231 + conv/nemochonk.py:162-163
RMSNorm_w(x)                = x * rsqrt(mean(x^2) + 1e-5) * w                       [A] wide_residual.py:76-81; [B] llama-graph.cpp:2057
write(S, upd)[s]            = S[s] * (1 - 0.1*sigmoid(-retention_logit[s])) + upd * (2*sigmoid(write_logit[s]))
                                                                                    [A] wide_residual.py:473-484, 178-183; [B] conv/nemochonk.py:164-169, nemochonk.cpp:232-236
```

Reference rounding points in the fused CUDA kernel [A] wide_residual.py:192-196, 76-81, 164-183: the sigmoid factor is rounded to the stream dtype (BF16) before the multiply; the 3-term mix is accumulated in fp32, rounded to BF16, then normalised in fp32, and the normed result is rounded to BF16. `routed + shared` is summed in fp32 from the two BF16 updates before the stream update, which is then rounded to BF16. In the fused write kernel the write factor `2*sigmoid(write_logit)` and the retention factor `1 - max_forget*sigmoid(-retention_logit)` stay in fp32 and are applied with FMAs (`x = fma(upd, write, x*retention)`) [A] wide_residual.py:164-191; the pure-PyTorch fallback instead rounds both factors to the stream dtype first [A] wide_residual.py:473-484. Same math, different last-bit rounding.

---

## 3. Checkpoint tensors of one MoE block

Leaf names are from the fork's name mapper [A] model.py:119-124, 234-273 and (B)'s tensor map [B] tensor_mapping.py:709, 3520-3543. `<S>` is the Megatron layer-slot index (see 3.1).

| role | checkpoint name | shape (PyTorch `[out, in]`) | stored dtype | used as |
|---|---|---|---|---|
| shortcut read weights | `layers.<S>.shortcut_moe_reader.read_logit` | `[3]` | fp32 | `sigmoid()` -> 3 mix factors |
| shortcut norm gain | `layers.<S>.shortcut_moe_pre_norm.weight` | `[3072]` | BF16 | RMSNorm gain, eps 1e-5 |
| router | `layers.<S>.gate.weight` | `[512, 3072]` | BF16 | fp32-accumulated GEMV, no bias |
| load-balancing bias | `layers.<S>.router_biases` | `[512]` | fp32 | selection only (4.2) |
| latent down-proj | `layers.<S>.routed_expert_down_proj.weight` (+ maybe `.qscale_weight` `[768, 96]`) | `[768, 3072]` | BF16 (+fp32 pow-2 scales) | MXFP8 or BF16, see 3.2 |
| routed expert `e` up | `layers.<S>.experts.<e>.w1.weight` / `.weight_scale` | codes `uint8 [4096, 384]`, scales `uint8 [4096, 24]` | packed MXFP4 | `W1_e` logical `[4096, 768]` |
| routed expert `e` down | `layers.<S>.experts.<e>.w2.weight` / `.weight_scale` | codes `uint8 [768, 2048]`, scales `uint8 [768, 128]` | packed MXFP4 | `W2_e` logical `[768, 4096]` |
| latent norm gain | `layers.<S>.routed_expert_norm.weight` | `[768]` | BF16 | RMSNorm gain, eps 1e-5 |
| latent up-proj | `layers.<S>.routed_expert_up_proj.weight` (+ maybe `.qscale_weight` `[3072, 24]`) | `[3072, 768]` | BF16 (+scales) | MXFP8 or BF16, see 3.2 |
| shared expert up | `layers.<S>.shared_experts.w1.weight` + `.qscale_weight` `[4096, 96]` | `[4096, 3072]` | BF16 + fp32 scales | MXFP8 |
| shared expert down | `layers.<S>.shared_experts.w2.weight` + `.qscale_weight` `[3072, 128]` | `[3072, 4096]` | BF16 + fp32 scales | MXFP8 |
| FFN input norm | `layers.<S>.ffn_norm.weight` | `[3072]` | BF16 | RMSNorm gain (shared-expert input) |
| FFN read / write | `layers.<S>.ffn_connection.reader.read_logit`, `.writer.write_logit`, `.writer.discount.retention_logit` | `[3]` each | fp32 | read of `S_mid`, write of the sum |

Citations for shapes/orientation: router/projections/norms [A] moe.py:303-333; shared expert [A] moe.py:374-381, mlp.py:87-101; packed expert layout "weights uint8 (E, N, K/2), scales E8M0 uint8 (E, N, K/32)" with `w13 = (rows=intermediate, cols=hidden)`, `w2 = (rows=hidden, cols=intermediate)` and `hidden=latent=768` [A] mxfp4_routed_experts.py:89-95, 258-281, moe.py:352-356; `ckpt_names=("w1","w2",None)` i.e. no gate/`w3` projection [A] moe.py:366; (B) creates `ffn_up_exps {d=768, f=4096, n_expert}` / `ffn_down_exps {f, d, n_expert}` and all the same per-layer tensors [B] nemochonk.cpp:160-176 and pops `experts.<e>.{w1,w2}.weight` + `.weight_scale` per expert [B] conv/nemochonk.py:150-157. The `router_biases` and `*_logit` tensors being fp32 while weights are BF16 is stated at [A] cfg.py:502-505. The `qscale_weight` shapes are [DERIVED] from `block_size_out=1, block_size_in=32` ([A] model.py:156-178; [B] conv/nemochonk.py:95-97,134).

Everything is **per MoE block**; nothing is shared across blocks. The latent projections are **shared by all 512 experts of the block** (one down, one up per block); each expert owns only its `W1_e`, `W2_e`.

### 3.1 Which slot index `<S>` carries the MoE tensors

Both loaders map *any* slot index of a block to that block and then dispatch on the leaf name: (A) `block = blocks_of_sublayers(pattern)[S]` [A] model.py:291-301, layer_pattern.py:44-52; (B) `block_ids[int(idx)]` and it errors on duplicates [B] conv/nemochonk.py:117-130.
The fork's own name-mapping test uses the **mixer's** slot for the MoE tensors (`layers.5.gate.weight`, `layers.5.router_biases`, `layers.5.experts.17.w1.weight`, `layers.5.shared_experts.w2.qscale_weight`, `layers.5.shortcut_moe_pre_norm.weight`, comment "fused DSA + shortcut MoE (slot 5 -> block 3)"), while a dense FFN sits in its own slot (`layers.1.ffn.ffn.w1.weight`) [A] test_ml5.py:299-328. That agrees with the sample names in the task statement (`layers.12.router_biases` next to `layers.12.attention.indexer...`; slot 12 is a `*`).
**Implementation rule: resolve `<S>` -> block with the slot->block table and key on the leaf name; never assume the E tensors live at the `E` slot.** Whether `ffn_norm` / `ffn_connection.*` of an MoE block are stored under the mixer slot or the `E` slot is not determinable from the code (OPEN QUESTION Q1) and irrelevant under this rule.

### 3.2 Weight formats

**MXFP8 linears** (`shared_experts.w1/w2`; `routed_expert_down_proj`/`up_proj` only if the checkpoint ships a `qscale_weight` for them). Effective weight **[A+B]**:

```
s[r, b]      = qscale_weight[r, b]            # fp32, positive power of two, one per (row, 32 input columns)
q[r, c]      = round_to_e4m3( clamp( W_bf16[r, c] / s[r, c // 32], -448, +448 ) )   # round-to-nearest-even onto the FP8 E4M3 grid
W_eff[r, c]  = q[r, c] * s[r, c // 32]
```
[A] model.py:152-181 (cast to `float8_e4m3fn`; scale must be a power of two and is stored as its E8M0 exponent); [B] conv/nemochonk.py:95-100, 131-140 ("the BF16 weights hold the real values, qscale_weight is only their FP8 grid"). `qscale_act` tensors, if present, are ignored [A] model.py:944-945.

Whole-trunk escape hatch [A] cfg.py:287-316 (`drop_trunk_quantization_without_scales`): if a `PackMxfp4RoutedExperts` checkpoint declares a `quantization` block but its tensor list contains **no** `*qscale_weight` at all, the fork discards the block and serves every trunk linear (shared expert included) as plain BF16 with packed MXFP4 routed experts (`mistral_bf16_mxfp4_mxfp8_routed_experts`, cfg.py:373-382). The sample tensor names given for Nano include `layers.12.shared_experts.w1.qscale_weight`, so Nano is the MXFP8-trunk case; the rule "apply the FP8 grid iff the scale tensor is present, per tensor" covers both.

`routed_expert_down_proj` / `routed_expert_up_proj`: the fork inspects the safetensors header; if these weights have no `qscale_weight`/`weight_scale` they are served as plain BF16, and it is an error for only some of them to have scales [A] fp8_scales.py:3-9, 26-27, 159-198. (B) rounds to the FP8 grid exactly when a `qscale_weight` exists [B] conv/nemochonk.py:136-140. Both rules reduce to: **apply the FP8 rounding iff the scale tensor is present** (OPEN QUESTION Q2: which case the released Nano file is).

**`gate.weight`** is never quantised in (A): `GateLinear` is built without a quant config and computes with fp32 accumulation [A] moe.py:307-313; a stray `gate.qscale_weight` would be dropped and the raw BF16 used [A] model.py:988-1019. (B) would FP8-round it if a `qscale_weight` exists [B] conv/nemochonk.py:136-140. (A) is authoritative: **use raw BF16 gate weights** (OPEN QUESTION Q3 if a scale tensor turns out to exist). `GateLinear` is a plain replicated linear with the unquantised method (hence in the "BF16 linears" group whose stray scales are dropped); depending on kernel availability it keeps the weight in BF16 with fp32 accumulation or upcasts the weight to fp32 — both are the exact BF16 values [A] `vllm/model_executor/layers/fused_moe/router/gate_linear.py`:94-97.

**Packed MXFP4 routed experts** (`converted.PackMxfp4RoutedExperts=true`): bytes are consumed as stored, with no re-encoding ("FP4 codes are neither re-encoded nor gate/up reordered") [A] mxfp4_routed_experts.py:89-95, model.py:979-986; (B) repacks losslessly [B] conv/base.py:1285-1319. Decode **[A+B]**:

```
# row r of a logical [N, Kin] matrix; codes[r] has Kin/2 bytes, scales[r] has Kin/32 bytes
for c in 0 .. Kin-1:
    byte   = codes[r, c >> 1]
    nib    = (c & 1) ? (byte >> 4) : (byte & 0x0F)          # even element in the LOW nibble
    mag    = {0, 0.5, 1, 1.5, 2, 3, 4, 6}[nib & 7]          # E2M1
    sign   = (nib & 8) ? -1 : +1
    W[r,c] = sign * mag * 2^(scales[r, c >> 5] - 127)       # E8M0, one scale per 32 consecutive INPUT columns of a row
```
[A] mxfp4_utils.py:246-268 (LUT, low-nibble-first, E8M0 scale); [B] conv/base.py:1284-1319, `ggml/src/ggml-common.h`:1156-1159 (same table doubled) with `ggml/src/ggml-impl.h`:494-553 (half scale), `ggml/src/ggml-quants.c`:572-589. In (A)'s reference decoder the scale bytes are reinterpreted as torch `float8_e8m0fnu`, i.e. `2^(b-127)` for b = 0..254 and NaN for b = 255 [A] mxfp4_utils.py:246-268; (B) maps byte 0 to 2^-127 like any other code. Whether byte 255 occurs in the released file was not checked (it should not). Per-expert checkpoint tensors are copied into the stacked `(E, N, K/2)` / `(E, N, K/32)` buffers **without transpose** (`param.data[expert_id]`), so the stored per-expert layout is `[out, in/2]` codes and `[out, in/32]` scales [A] `vllm/model_executor/layers/fused_moe/routed_experts.py`:380-1032 (per-expert loader), mxfp4_routed_experts.py:258-281.
For `W1_e` the 32-blocks run along the latent input (24 blocks/row); for `W2_e` along the hidden input (128 blocks/row).

---

## 4. Routed branch: exact math (per token)

Input: `u` = normed shortcut, `[3072]`.

### 4.1 Router logits  **[A+B]**

```
logits[e] = sum_c gate.weight[e, c] * u[c]        e = 0..511, accumulate in fp32, no bias, no temperature
```
[A] moe.py:307-313 (`out_dtype=float32`, `force_fp32_compute=True`), 389, 445; the routing kernel asserts fp32 logits and fp32 bias [A] moe.py:116-118. [B] nemochonk.cpp:192.
In (A) `u` is the BF16-rounded normed shortcut (the *un*quantised copy: `store_normed` stays true for the shortcut read and the gate gets `block_input[1][0]`) [A] model.py:439-444, 508-510, wide_residual.py:536-538.

### 4.2 Selection (NORMALIZED_SIGMOID, bias in score space)  **[A+B]**

```
score[e] = sigmoid(logits[e])                         # fp32
key[e]   = score[e] + router_biases[e]                # "score" space; ("logit" space would be logits[e] + bias[e] — Flash, not Nano)
if isnan(key[e]): key[e] = +inf
ids[0..9] = the 10 experts with the largest key, in descending key order
```
[A] moe.py:72-75 (Triton CUDA kernel, taken whenever `router_biases` exists and the logits are on CUDA, moe.py:170-178), 179-186 (fallback); [B] llama-graph.cpp:2488-2491, 2507-2511, 2552 with `router_bias_on_logits=false` nemochonk.cpp:33 and gating func forced to sigmoid (conv/nemochonk.py:76, nemochonk.cpp:38).

* The bias is used **only for selection**. It never enters the mixing weights. [A] moe.py:94-95 (weights reload the raw logits), 187; [B] llama-graph.cpp:2505-2507, 2563.
* If `use_load_balancing_bias` were false there would be no tensor and `key = score` [A] moe.py:314-318, 184-185. Nano has it.
* **Tie-breaking [A]:** the CUDA kernel sorts a 64-bit key `(order_preserving_int(key) << 32) | (BLOCK_E-1-e)` and takes maxima, so among bit-identical keys the **lowest expert index wins** [A] moe.py:76-92 (both kernel variants: bitonic `topk` for <= 256 tokens and the iterative-max loop above that, moe.py:83-92, 133). The CPU fallback (`torch.topk`) and (B) (`ggml_argsort_top_k` = full descending argsort, first K kept, `ggml/src/ggml.c`:5502-5516) leave ties unspecified [A] moe.py:186; [B] llama-graph.cpp:2552. Use lowest-index-wins. Ties are not exotic here: fp32 `sigmoid` saturates to exactly 1.0 for large logits, after which only the bias and the index order separate experts [DERIVED].
* No expert groups, no hash routing, no per-layer variation of K [A] cfg.py:585-586, moe.py:352-371.

### 4.3 Mixing weights and `routed_scale`  **[A+B]**

```
p[k] = sigmoid(logits[ids[k]])                        # raw logits, NO bias
w[k] = p[k] / (p[0] + ... + p[9]) * 3.16              # fp32; divide by the sum first, then multiply
```
[A] moe.py:94-96, 187-188; `routed_scale_mode=ROUTER` = the factor lives in the top-k weights and nowhere else (the runner does not rescale the output, and the expert kernel receives per-expert `alpha = 1`) [A] moe.py:367, fi_mxfp4.py:106-110, 221-225. [B] llama-graph.cpp:2563, 2580-2605 (`norm_w` from `NORMALIZED_SIGMOID`, `w_scale = routed_scale`; conv/nemochonk.py:71-75).
Difference: (A) divides by the raw sum with no epsilon; (B) clamps the sum to `>= 6.103515625e-5` [B] llama-graph.cpp:2589-2594 (the clamp branch is the one taken: `expert_weights_norm_eps` defaults to 0 in `src/llama-hparams.h`:142 and the NemoChonk loader never sets it). They differ only if all ten sigmoids are below ~6e-6; follow (A).

**[DERIVED] consequence worth knowing.** The weighted expert sum is immediately RMS-normalised (4.6), so multiplying all ten weights by a common positive factor changes the result only through `eps=1e-5` inside the norm. Hence `routed_scale` and the `1/sum` renormalisation are near-no-ops numerically (only the *ratios* `p[k]/p[j]` matter), and a wrong `routed_scale` will not visibly break text. Implement them exactly anyway: they set the latent magnitude relative to `eps`.

### 4.4 Latent down-projection (shared by all experts of the block)  **[A+B]**

```
r = routed_expert_down_proj.weight[768, 3072] @ u          # no bias, no norm on the input side besides shortcut_moe_pre_norm
```
[A] moe.py:319-325, 402, 446; [B] nemochonk.cpp:193. The same `r` is the input of all ten selected experts.
Reference numerics (A): when the projection is MXFP8, its input is the dynamic-MXFP8 quantisation of `u` produced inside the fused shortcut read (5.1), and `r` is emitted in BF16 [A] model.py:439-443, moe.py:390-402.

### 4.5 Routed experts  **[A+B]**

For each selected expert `e = ids[k]`:

```
h_k = W1_e[4096, 768] @ r                 # MXFP4 weights, no bias
g_k = act(h_k)                            # act(x) = relu(16 * tanh(x / 16))^2, elementwise; range [0, 256)
y_k = W2_e[768, 4096] @ g_k               # MXFP4 weights, no bias
z   = sum_{k=0..9} w[k] * y_k             # [768]; routing weight applied AFTER the second GEMM
```
* Non-gated: there is no `w3`/gate projection and no multiply ("CLAMPED_RELU2_NO_MUL") [A] moe.py:364-366, mxfp4_routed_experts.py:218, fi_mxfp4.py:322-324; [B] nemochonk.cpp:196-198 (`gate_exps=nullptr`), llama-graph.cpp:2755-2763.
* Activation: `relu(clamp * tanh(x/clamp))` then square, `clamp = 16` [A] moe.py:195-199, mlp.py:32-35; [B] llama-graph.cpp:2214-2219, 2760-2761. Order matters only for clarity: tanh-clamp, then ReLU, then square.
* Weights applied after GEMM2, not on the input [A] fi_mxfp4.py:325-327; [B] llama-graph.cpp:2820-2834 (`weight_before_ffn` is true only for the llama4 arch, llama-graph.cpp:2466).
* The kernel returns the already-combined `z` in BF16 ("CuTe owns activation and top-k reduction", `output_dtype=bfloat16`) [A] fi_mxfp4.py:59, 233, 281-282.
* Rounding-point nuance in (A): the unquantised Triton fallback (pre-Blackwell, no quant config) rounds the tanh-clamped value to BF16 *before* ReLU/square [A] moe.py:195-199, 202-226, and so does the Humming (Hopper) expert kernel [A] `vllm/model_executor/layers/quantization/utils/humming/activation.py`:97-107, while the dense/shared-expert kernel squares in fp32 and rounds once [A] mlp.py:32-35. Irrelevant for an fp32 engine.
* (B) does not apply its optional F16 amax rescale around the down GEMM for this arch (`llm_arch_mmid_down_bf16` lists other archs only) [B] `src/llama-arch.cpp`:1663-1673, llama-graph.cpp:2772.

### 4.6 Latent RMS norm (`expert_latent_rms_norm`) and up-projection  **[A+B]**

```
zn     = z * rsqrt( mean_{i<768}(z[i]^2) + 1e-5 ) * routed_expert_norm.weight[768]
routed = routed_expert_up_proj.weight[3072, 768] @ zn          # no bias
```
[A] moe.py:326-333, 427-428, 450-451; [B] nemochonk.cpp:205, 213. The norm is applied **once, to the weighted sum of the ten expert outputs** (not per expert, not on the expert input); its gain is a learned 768-vector, eps is the model's `norm_eps` (1e-5), not the DSA 1e-6. [A] moe.py:326 (`eps=config.rms_norm_eps`); [B] `LLM_NORM_RMS` -> `f_norm_rms_eps` llama-graph.cpp:2057.

---

## 5. Shared expert: exact math  **[A+B]**

Operates in the full model dimension, on the *post-mixer* FFN read `f`:

```
shared = shared_experts.w2[3072, 4096] @ act( shared_experts.w1[4096, 3072] @ f )      # same act as 4.5, no biases, no gate
```
[A] moe.py:374-381 (`hidden_size=D`, `intermediate = moe_intermediate_size * n_shared = 4096`), mlp.py:103-109; [B] nemochonk.cpp:175-176, 207-212.
It is unconditional (no router weight, no scale factor) and is combined with the routed output by plain addition before the single FFN write: `update = routed + shared` [A] model.py:664-685, wide_residual.py:164-173; [B] nemochonk.cpp:213.

### 5.1 Activation quantisation in the reference, and whether fp32 activations are faithful

What (A) does on Blackwell with the Nano quantisation preset (`mistral_modelopt_mxfp8_mxfp4_mxfp8_routed_experts`: MXFP8 trunk linears + MXFP4 routed experts, README.md:212):

1. **Inputs of MXFP8 linears are dynamically quantised to MXFP8** (per token, per 32-element block, power-of-two scale). For the two reads feeding this sublayer the quantisation is fused into the read kernel [A] wide_residual.py:84-101, 529-535, model.py:439-443, 558-568:
   ```
   for each block j of 32 consecutive elements of the BF16-rounded normed vector y:
       t        = max|y_block| / 448
       e8m0     = biased exponent of the smallest power of two >= t      (0 if t == 0; capped at 254)
       q        = round_to_e4m3( clamp( y_block * 2^(127 - e8m0), -448, 448 ) )     # RNE
       y_block' = q * 2^(e8m0 - 127)
   ```
   This applies to `f` -> `shared_experts.w1` and to `u` -> `routed_expert_down_proj` (the latter only if that projection is MXFP8). The **router always sees the unquantised `u`** [A] model.py:508-510.
2. **The routed experts run "W4A8"**: MXFP4 weights x MXFP8 activations. The kernel requires its input `r` as `float8_e4m3fn` plus per-32-block E8M0 scales [A] mxfp4_routed_experts.py:165, fi_mxfp4.py:328-337, 241. The quantisation of `r` (768 -> 24 blocks) is done by the generic modular-kernel prepare step: quant dtype `"mxfp8"` for both `a1` and `a2` ([A] `vllm/model_executor/layers/fused_moe/config.py`:771-796) -> `moe_kernel_quantize_input` ([A] `vllm/model_executor/layers/fused_moe/prepare_finalize/no_dp_ep.py`:14-35, `vllm/model_executor/layers/fused_moe/utils.py`:640-657) -> `mxfp8_e4m3_quantize` ([A] `vllm/model_executor/layers/quantization/utils/mxfp8_utils.py`:296-337). On Blackwell with FlashInfer installed that function calls the external `flashinfer.mxfp8_quantize(..., backend="cute-dsl")` (not in the clone); the in-repo reference implementation is `scale_biased = clamp(ceil(log2(max(amax, FLT_MIN) / 448)) + 127, 0, 254)`, `q = cast_e4m3(x / 2^(scale_biased-127))` per 32-element block ([A] mxfp8_utils.py:40-87) — the same "smallest power of two >= amax/448" rule as item 1 (they differ only in how an all-zero block is encoded, which yields zeros either way). What happens to the 4096-wide intermediate `g_k` before GEMM2 is inside FlashInfer's `cute_dsl_fused_moe`, which is not in this repo (OPEN QUESTION Q4).
3. The `csrc/quantization/fp4/mxfp4_experts_quant.cu` kernels ("MXFP4 activation quantization kernel for MoE experts", BF16 -> E2M1 codes with E8M0 scales over 32 elements, optional fused SiLU*mul; lines 1-13, 59-71, 417-501) implement **W4A4** activation quantisation for other MXFP4 MoE models. ML5 never selects an MXFP4 activation key: its method pins `activation_quant_key = kMxfp8Dynamic` and only accepts `(kMxfp4Static, kMxfp8Dynamic)` [A] mxfp4_routed_experts.py:165, fi_mxfp4.py:267-271. **These kernels are not on the Nano path.**

Are full-precision activations faithful? Evidence that activation quantisation is a kernel/hardware choice and not model semantics:

* On Hopper (device capability exactly 9.0) the same MXFP4 expert weights run with **BF16 activations**. The dispatch is [A] mxfp4_routed_experts.py:498-509: a *packed* checkpoint (Nano: `packed_routed_experts=true`) gets the generic `Mxfp4MoEMethod(moe=layer.moe_config)` — constructed with no activation key (line 504); a *non-packed* BF16-expert checkpoint gets `MistralHopperOnlineMxfp4MoEMethod`, which pins `activation_quant_key=None` (lines 400-404, 505); only Blackwell gets `MistralMxfp4Mxfp8BF16MoEMethod` (W4A8, lines 506-508). For the packed/Nano case the backend is forced to Humming ([A] moe.py:261-267) and the generic method resolves its activation key as `activation_key or moe.qat_activation_key` ([A] `vllm/model_executor/layers/quantization/mxfp4.py`:531-543); ML5 never sets `qat_activation_key` (default `None`, [A] `vllm/model_executor/layers/fused_moe/config.py`:1432; no occurrence under `mistral_large5/`), so without a user override the key is `None` = "BF16 activation" ([A] `vllm/model_executor/layers/fused_moe/oracle/mxfp4.py`:508, 521-528). The "block FP8 (group 128) on Hopper" branch ([A] oracle/mxfp4.py:633-642) is reached only when a checkpoint-defaulted key equals `kMxfp8Dynamic`, which does not happen for ML5; a user-requested MXFP8 activation on Hopper/Humming is rejected ([A] oracle/mxfp4.py:603-632). So the Hopper reference for the Nano routed experts is W4A16 (MXFP4 weights x BF16 activations), not the Blackwell block-32 MXFP8 scheme.
* The non-CUDA / batch-invariant path of the wide read returns the plain normed tensors with no quantisation at all [A] wide_residual.py:514-528.
* The Flash preset serves every non-expert linear in BF16 with the same model code [A] mxfp4_routed_experts.py:512-563.
* (B) uses float activations throughout and only reproduces the *weight* grids [B] nemochonk.cpp:189-214, conv/nemochonk.py:131-140.

Conclusion: **fp32 (or BF16) activations with exactly-decoded weights are a legitimate reference configuration; they are not bit-identical to the Blackwell W4A8/MXFP8 path** (which adds relative noise of about 2^-4 per 32-block on each quantised activation). params.json (`qformat_act=fp8_e4m3, qdynamic_act=true, qscheme_act=BLOCK`, `experts_fake_quant=mxfp4`) indicates the model was trained with these quantisers in the loop, so both variants are in-distribution [GUESS: inferred from config names; the training code is not in either repo]. If bit-level agreement with the fork's Blackwell logits is ever required, items 1-2 above must be emulated and Q4 resolved.

---

## 6. Per-token pseudocode (incremental form)

The MoE has no state, so prefill of `T` tokens and decode of 1 (or a few MTP-verify) tokens are the same row-wise function. Only the scheduling differs (section 8).

```
# ---- per block with FFN type E; all vectors fp32 unless noted ------------------------------------
# inputs : S_in[3][3072]  (streams entering the block, this token)
#          m[3072]        (this block's mixer output for this token; needed only from step B on)
# params : see table in section 3 (W_eff = decoded weights)

# A. routed branch — depends on S_in ONLY (may start before/while the mixer runs)
x_sc    = sum_{s<3} sigmoid(shortcut_read_logit[s]) * S_in[s]                    # [3072]
u       = x_sc * rsqrt(mean(x_sc^2) + 1e-5) * shortcut_pre_norm_w                # [3072]
logits  = gate_w[512,3072] @ u                                                   # [512] fp32
key[e]  = sigmoid(logits[e]) + router_biases[e]
ids     = top10_desc(key, tie -> lower index)                                    # int[10]
p[k]    = sigmoid(logits[ids[k]]);  w[k] = p[k] / sum(p) * 3.16
r       = down_w[768,3072] @ u                                                   # [768]
z       = 0[768]
for k in 0..9:
    h   = W1[ids[k]][4096,768] @ r                                               # MXFP4-decoded
    g   = square(relu(16 * tanh(h / 16)))
    z  += w[k] * (W2[ids[k]][768,4096] @ g)                                      # MXFP4-decoded
zn      = z * rsqrt(mean(z^2) + 1e-5) * routed_norm_w                            # [768]
routed  = up_w[3072,768] @ zn                                                    # [3072]

# B. mixer write (other sections), then shared branch — depends on the mixer
S_mid[s] = S_in[s] * ret_attn[s] + m * wr_attn[s]
x_ff    = sum_{s<3} sigmoid(ffn_read_logit[s]) * S_mid[s]
f       = x_ff * rsqrt(mean(x_ff^2) + 1e-5) * ffn_norm_w
shared  = sh_w2[3072,4096] @ square(relu(16 * tanh((sh_w1[4096,3072] @ f) / 16)))

# C. join + single FFN write
upd      = routed + shared
S_out[s] = S_mid[s] * ret_ffn[s] + upd * wr_ffn[s]
#   ret_x[s] = 1 - 0.1 * sigmoid(-retention_logit_x[s]),  wr_x[s] = 2 * sigmoid(write_logit_x[s])   (precompute at load)
```

Precomputable at load time: the nine sigmoids per block (3 read factors x {shortcut, ffn} + write/retention), and — because `gate` and `down_proj` share the input `u` — one stacked `[1280, 3072]` matrix for a single GEMV. All ten `W1_e` share the input `r`, so step A's first GEMM is one `[10*4096, 768]` GEMV over gathered rows; the ten `W2_e` each have their own input.

Batch of `T` consecutive tokens (prefill, MTP verification): apply the same function to each row; group rows by expert id for the two expert GEMMs (the union of selected experts is at most `min(512, 10*T)`). Results must not depend on the grouping.

### 6.1 MTP block variant  **[A+B]**

The MTP head (`mtp_layers.0.*`, one `*E` block, single residual stream, no read/write logits) uses the same `MistralLatentMoE` with `has_shortcut=mtp.shortcut_moe (true)`, `uses_wide_residual=False` [A] mtp.py:148-157, cfg.py:895-899:

```
x        = mtp_linear([norm_e(emb) ; norm_h(h)])          # block input (other section)
attn_out = Attn(RMSNorm(attention_norm)(x))
res      = x + attn_out
f        = RMSNorm(ffn_norm)(res)                         # shared-expert input
u        = RMSNorm(shortcut_moe_pre_norm)(x)              # shortcut = block input, plain RMSNorm, no stream mix
out      = res + Routed(u) + Shared(f)                    # Routed/Shared exactly as sections 4-5
```
[A] mtp.py:167-192, 288-297; [B] nemochonk.cpp:322-335 ((B) falls back to `u = f` if `ffn_pre_exp_norm` is absent, nemochonk.cpp:167, 334). Tensor leaf names are the same as in section 3 under the `mtp_layers.0.` prefix [A] mtp.py:52-79; (B) renames `mtp_layers.0.` to an extra block and treats its experts as packed MXFP4 with `.weight_scale` like the trunk [B] conv/nemochonk.py:104, 148-157. If `mtp_layers.0.routed_expert_{down,up}_proj` have no FP8 scales they are BF16 [A] fp8_scales.py:119-156.

---

## 7. What `routed_moe_overlap.py` does

Semantics: **nothing changes numerically.** It is a scheduler that runs the routed branch (step A of section 6) on a second CUDA stream concurrently with the block's mixer and shared expert, then joins before the FFN write [A] overlap.py:1-11.

The property it exploits is exactly 2.3: the routed experts depend only on the block input (the normed shortcut `u`), not on the mixer.

Mechanics, reduced to their meaning [A]:
* `fork(u, quantised u)` right after the block-input reads and before the mixer: runs the *prologue* (gate GEMV + down-projection, reusing the MXFP8 quantisation of `u` that the fused read already produced) and the experts on the side stream [A] overlap.py:466-492, model.py:506-522, moe.py:383-403.
* `join()` after the shared expert: main stream waits for the side stream; then the *epilogue* (latent RMSNorm + up-projection) runs, or has already run on the side stream [A] overlap.py:574-604, model.py:590-639, moe.py:421-429.
* Placement variants (prologue on main or side stream, epilogue on side stream, late fork for piecewise graph capture) only exist to satisfy CUDA-graph capture and multi-GPU all-reduce ordering [A] overlap.py:13-30.
* In full CUDA graphs at or above a token threshold the experts run in a CUDA "green context" that owns a fixed number of SMs, so that neither branch starves the other; the checked-in policy for the Nano shape on B200 is `green_min_tokens=1`, `green_sm_count=112`, `clc_min_tokens=2`, `side_all_reduce_max_tokens=0`, i.e. the routed experts get 112 SMs first and the mixer + shared expert get the rest, from 1 token up [A] overlap.py:35-43, 96-110, `vllm/models/mistral/mistral_large5/nvidia/routed_moe_overlap_configs/E=512,top_k=10,H=768,N=4096,device_name=NVIDIA_B200,experts=FlashInferCuteDSLMxfp4Experts.json`:1-6. (B200 SM count is not stated in the repo, so the share this represents is not asserted here.)
* It is opt-in (`VLLM_MISTRAL_ROUTED_MOE_OVERLAP=1`, default off) and is disabled with micro-batching, sequence-parallel MoE and similar modes [A] overlap.py:157-165, 317-345. Constraint to copy: each block holds a single fork/join state, at most one fork in flight per block [A] overlap.py:323, 360.

Exploitable for our engine [DERIVED]:
1. `logits`/`ids` are known as soon as `S_in` is known — before the mixer starts. Expert weight rows can be **prefetched / paged in / uploaded** during the mixer.
2. The routed GEMMs (the bulk of the MoE arithmetic) can run on a different device or thread pool than the mixer + shared expert of the same block.
3. The only synchronisation point is the final add before `write_ffn`.
4. No speculation across blocks is possible (2.3).

---

## 8. Cost structure  **[DERIVED from the shapes in section 3]**

Per MoE block, per token, single stream of tokens. "MXFP8" = 1 byte/weight + 1 scale byte per 32 weights; "MXFP4" = 4 bits/weight + 1 scale byte per 32 weights (4.25 bit/weight).

| piece | matrix | weights | bytes touched per token | fixed or data-dependent |
|---|---|---|---|---|
| router `gate` | 512 x 3072 | 1,572,864 | 3,145,728 (BF16) | fixed |
| `router_biases` | 512 | 512 | 2,048 (fp32) | fixed |
| latent down | 768 x 3072 | 2,359,296 | 2,433,024 (MXFP8) or 4,718,592 (BF16) | fixed |
| latent up | 3072 x 768 | 2,359,296 | 2,433,024 (MXFP8) or 4,718,592 (BF16) | fixed |
| shared `w1` | 4096 x 3072 | 12,582,912 | 12,976,128 (MXFP8) | fixed |
| shared `w2` | 3072 x 4096 | 12,582,912 | 12,976,128 (MXFP8) | fixed |
| **shared-side total** | | 31,457,792 | **33.97 MB** (MXFP8 proj.) / 38.54 MB (BF16 proj.) | same bytes every token |
| one routed expert `W1_e` | 4096 x 768 | 3,145,728 | 1,572,864 + 98,304 = 1,671,168 | |
| one routed expert `W2_e` | 768 x 4096 | 3,145,728 | 1,572,864 + 98,304 = 1,671,168 | |
| one routed expert | | 6,291,456 | 3,342,336 (3.19 MiB) | |
| **routed total (10 experts)** | | 62,914,560 | **33,423,360 (33.4 MB, 31.9 MiB)** | chosen per token out of 1.711 GB |
| norms / logits | 3072+768+3072 + 9 | ~7k | ~14 kB | fixed |

* Per MoE block per token: about **67.4 MB of weights read, 94.4 M multiply-adds** (gate 1.57 M, down 2.36 M, experts 62.9 M, up 2.36 M, shared 25.2 M). Roughly half the bytes and two thirds of the arithmetic are in the routed experts.
* Trunk total (28 MoE blocks): ~1.89 GB of weights read and ~2.64 G multiply-adds per token for the E sublayers; +1 block for each MTP draft step.
* Storage: routed experts are 512 x 3,342,336 B = **1.711 GB (1.594 GiB) per block**, 47.9 GB over 28 trunk blocks (+1.711 GB for the MTP block); the routed experts hold 28 x 512 x 6,291,456 = 90.2 B of the model's 95.2 B parameters. The shared-side tensors total ~0.95 GB over the trunk.
* Per token only 10/512 = 1.95% of a block's expert bytes are touched; which 2% is known at the start of the block (section 7).
* Prefill of `T` tokens: the union of experts grows towards 512 (expected distinct experts for uniform routing `512*(1-(1-10/512)^T)`, e.g. ~230 at T=30, ~440 at T=100), so above a few hundred tokens per chunk every expert of the block is read once and the cost becomes GEMM-bound rather than memory-bound.

---

## 9. (A) vs (B) differences in this sublayer

| topic | (A) vLLM fork | (B) llama.cpp | which to follow |
|---|---|---|---|
| top-k tie-break | lowest index (CUDA kernel) | unspecified | (A) |
| weight-sum guard | none | clamp sum >= 6.1e-5 | (A); differ only in degenerate cases |
| activations | routed experts: MXFP8 dynamic (W4A8) on Blackwell, BF16 (W4A16, Humming) on Hopper; MXFP8 linears: dynamic MXFP8 inputs | float | either is in-family; not bit-equal |
| `gate.weight` with a scale tensor | raw BF16 | FP8-rounded | (A) (Q3) |
| down/up projections without scales | BF16 | BF16 (no rounding without `qscale_weight`) | same |
| read factors, write/retention | computed at run time, factor rounded to BF16 | folded at conversion in fp32 | same math |
| MXFP4 experts | bytes used as stored | lossless repack | same values |

No structural disagreement was found: block wiring, shortcut source, router formula, bias space, weight normalisation, scale placement, activation, latent norm position and the final sum are identical in both.

---

## OPEN QUESTIONS

* **Q1 — slot index of the MoE tensors.** Is `<S>` the mixer slot (as in the fork's test names and the task's samples, `layers.12.router_biases`) for *all* E-tensors, and where do `ffn_norm` / `ffn_connection.*` of an MoE block live (mixer slot or `E` slot)? Checked: model.py:276-303, layer_pattern.py:44-52, conv/nemochonk.py:116-130, test_ml5.py:284-328 — both loaders are slot-agnostic within a block, so the code cannot tell. Resolve by listing the safetensors header; implement the slot->block rule regardless.
* **Q2 — are `routed_expert_down_proj` / `routed_expert_up_proj` MXFP8 or BF16 in the released Nano file?** The fork decides from the header at load time (fp8_scales.py:159-198) and its docstring says ML5 checkpoints keep latent-MoE projections in BF16 without `qscale_weight` "(earlier conversions scaled them)". Resolve by checking for `layers.<S>.routed_expert_down_proj.qscale_weight`. Same question for `mtp_layers.0.*`.
* **Q3 — does `gate.qscale_weight` exist?** If yes, (A) ignores it and (B) applies it. Not determinable without the header. Also confirm `gate.weight` is BF16 and `router_biases` fp32 (stated generally at cfg.py:502-505, not per tensor).
* **Q4 — intermediate activation inside the W4A8 expert kernel.** Whether `g_k` (4096-wide, post-activation) is re-quantised to MXFP8 before GEMM2, with which block size and rounding, and in what precision the ten outputs are accumulated, is implemented in FlashInfer's `cute_dsl_fused_moe` (called at fi_mxfp4.py:214-246), which is not in the clone. [GUESS: "w4a8" suggests both GEMMs take 8-bit activations.] Only matters for bit-exactness with the Blackwell reference.
* **Q5 — exact rounding of the dynamic MXFP8 quantisation of `r`** (expert input, 768 -> 24 blocks): now traced (5.1 item 2) to `mxfp8_e4m3_quantize` (mxfp8_utils.py:296-337). The in-repo torch reference (mxfp8_utils.py:40-87) is the ceil-power-of-two block-32 scheme; what remains unknown is only whether the external `flashinfer.mxfp8_quantize` CuTe-DSL kernel used on Blackwell is bit-identical to it (rounding mode of the E4M3 cast, treatment of exact powers of two). Only matters for bit-exactness.
* **Q6 — MTP expert storage.** (B) assumes `mtp_layers.0.experts.<e>.w{1,2}.weight` are packed MXFP4 with `.weight_scale` (conv/nemochonk.py:143-157). The fork picks the draft quant config separately (mtp.py:331-341) and I did not find a statement of the stored dtype. Check the header.
* **Q7 — meaning of the name `shortcut_moe_pos1` and behaviour for `false`.** Not documented; only `true` is accepted (cfg.py:523-529).
* **Q8 — training-time fake-quant.** That fp32 activations are "in-distribution" rests on config names (`experts_fake_quant`, `qformat_act`) plus the fork's own BF16-activation Hopper path, not on training code.

---

## VERIFICATION LOG

Adversarial re-read of every statement above against the sources (both repos opened read-only; nothing executed). Paths as in the abbreviation table.

### Changed

1. **5.1, Hopper bullet (branch resolved for the wrong config / left untraced).** The original text attributed BF16 activations on Hopper to `MistralHopperOnlineMxfp4MoEMethod` and said the path of the packed Nano checkpoint "was not traced", leaving block-FP8-128 activations as a possibility. Code: packed checkpoints on capability 9.0 get the generic `Mxfp4MoEMethod` (mxfp4_routed_experts.py:502-504); `MistralHopperOnlineMxfp4MoEMethod` is the non-packed path only (:505). The generic method's activation key resolves to `None` (BF16) for ML5 because no `qat_activation_key` is ever set (quantization/mxfp4.py:531-543, fused_moe/config.py:1432, oracle/mxfp4.py:508, 521-528); the block-FP8-128 branch (oracle/mxfp4.py:633-642) is unreachable for ML5 without a checkpoint-defaulted MXFP8 key. Rewritten; table row in section 9 adjusted.
2. **5.1 item 2 / Q5 (untraced assumption).** The quantiser of the expert input `r` is now traced: `FusedMoEQuantDesc("mxfp8")` for a1/a2 (fused_moe/config.py:771-796) -> `moe_kernel_quantize_input` (no_dp_ep.py:14-35, fused_moe/utils.py:640-657) -> `mxfp8_e4m3_quantize` (mxfp8_utils.py:296-337), in-repo reference at mxfp8_utils.py:40-87. Q5 narrowed to the external FlashInfer kernel's bit-level behaviour.
3. **Section 1: added trap note** — class-level default of the bias space is `"logit"` (moe.py:337) while the remap default and Nano are `"score"` (cfg.py:588).
4. **2.4: added** that the fused write kernel keeps write/retention factors in fp32 with FMAs (wide_residual.py:164-191) whereas the fallback rounds them to the stream dtype (wide_residual.py:473-484).
5. **3.2: added** the whole-trunk BF16 escape hatch `drop_trunk_quantization_without_scales` (cfg.py:287-316, 373-382); the gate's storage/compute dtype note (gate_linear.py:94-97); (A)'s E8M0 semantics for scale bytes 0 and 255 (was "not checked"); the no-transpose per-expert copy (routed_experts.py loader).
6. **4.2: added** the condition under which the Triton kernel is used (moe.py:170-178), that both kernel variants share the lowest-index tie-break (moe.py:83-92, 133), what `ggml_argsort_top_k` is (ggml.c:5502-5516), and (B)'s forced sigmoid gating (conv/nemochonk.py:76, nemochonk.cpp:38).
7. **4.3: added** why (B) takes the clamp branch (`expert_weights_norm_eps` default 0, llama-hparams.h:142).
8. **4.5: added** Humming's identical BF16 rounding point (humming/activation.py:97-107), scope of the Triton fallback (moe.py:202-274), and that (B)'s F16 amax rescale is not enabled for this arch (llama-arch.cpp:1663-1673).

### Confirmed (re-derived from code, no change needed)

* **Block wiring / shortcut (2.1-2.3):** pattern folding and slot->block table (layer_pattern.py:19-52; conv/nemochonk.py:28); both the mixer read and the shortcut read are taken from the block-input streams before the mixer write (model.py:415-445, 476-477; nemochonk.cpp:240-241); FFN read after the mixer write (model.py:558-575; nemochonk.cpp:252-254); non-overlap call `self.mlp(ffn_input, shortcut, down_proj_input)` and single FFN write of `routed + shared` (model.py:650-685; nemochonk.cpp:256, 265); streams initialised as the embedding repeated 3x (model.py:798; nemochonk.cpp:227). The routed branch (gate, down-proj, experts, latent norm, up-proj) depends on `S_in` only; the shared expert depends on the mixer.
* **Read/write formulas (2.4):** sigmoid read factors, `2*sigmoid(write)`, `1 - max_forget*sigmoid(-retention)`, RMSNorm `x*rsqrt(mean(x^2)+eps)*w` (wide_residual.py:76-81, 164-196, 441-484; conv/nemochonk.py:162-169; nemochonk.cpp:228-236).
* **Tensor names, shapes, orientation (3):** name mapper and logit-name regex (model.py:119-124, 234-303); `[out, in]` for all linears (moe.py:303-333, mlp.py:87-101); packed experts `w1 [4096, 384]+[4096, 24]`, `w2 [768, 2048]+[768, 128]` uint8, no transpose, no gate/up reordering (mxfp4_routed_experts.py:89-95, 258-281; routed_experts.py loader); (B) tensor shapes (nemochonk.cpp:160-176) and names (tensor_mapping.py:709, 866, 1056, 3517-3543); MoE tensors under the mixer slot in the fork's own test (test_ml5.py:299-328), consistent with slot 12 = `*`.
* **Weight formats (3.2):** MXFP8 grid = per (row, 32 input columns) power-of-two scale, clamp to +-448, E4M3 cast (model.py:152-181; conv/nemochonk.py:95-100, 131-140); `qscale_act` dropped (model.py:944-945); latent projections BF16 when unscaled, error if partially scaled (fp8_scales.py:159-198); gate never quantised, stray scale dropped (moe.py:307-313, model.py:988-1019); MXFP4 decode: E2M1 LUT, even element in the low nibble, one E8M0 scale per 32 consecutive input columns of a row (mxfp4_utils.py:246-268; conv/base.py:1280-1349; ggml-common.h:1154-1159, ggml-quants.c:572-590).
* **Router (4.1-4.3):** fp32 logits, no bias on the GEMV (moe.py:307-313, 116-118; nemochonk.cpp:192); key = `sigmoid(logit) + bias` in score space, NaN -> +inf (moe.py:74-75, 183); bias used for selection only, weights = sigmoid of the raw logits at the selected ids (moe.py:94-95, 187; llama-graph.cpp:2507-2511, 2563); `w = p/sum(p)*routed_scale`, no eps in (A) (moe.py:96, 188); scale lives only in the router weights (`RoutedScaleMode.ROUTER`, moe.py:367; fused_moe/config.py:111-128; alpha = 1 in the kernel, fi_mxfp4.py:106-110); (B) `norm_w` + `w_scale` (llama-graph.cpp:2580-2605; conv/nemochonk.py:71-76).
* **Latent path (4.4-4.6):** one down-proj and one up-proj per block shared by all experts, both bias-free (moe.py:319-333; nemochonk.cpp:193, 213); experts `hidden_size=latent=768`, `intermediate=4096`, non-gated (moe.py:352-371); activation `relu(16*tanh(x/16))^2` (moe.py:195-199, mlp.py:32-35; llama-graph.cpp:2214-2219, 2755-2763); routing weights applied after the second GEMM (fi_mxfp4.py:322-327; llama-graph.cpp:2820-2823, 2466); latent RMSNorm applied once to the weighted sum, eps = `rms_norm_eps` = 1e-5, then up-proj (moe.py:326, 421-429; nemochonk.cpp:205, 213).
* **Shared expert (5):** dim 3072 -> 4096 -> 3072 on the post-mixer FFN read, same activation, no bias, added unweighted (moe.py:374-381, 452; mlp.py:103-109; nemochonk.cpp:207-213).
* **Activation quantisation (5.1 items 1 and 3):** fused-read MXFP8 quantiser (wide_residual.py:84-101, 529-538); router gets the unquantised normed shortcut; ML5 pins `kMxfp8Dynamic` and accepts only `(kMxfp4Static, kMxfp8Dynamic)` (mxfp4_routed_experts.py:165; fi_mxfp4.py:267-271, 322-337); `mxfp4_experts_quant.cu` is a W4A4 activation quantiser (header lines 1-13, kernel signature 59-71) not selected by ML5.
* **MTP variant (6.1):** mtp.py:148-192, 288-297; cfg.py:896-899; nemochonk.cpp:322-335 (fallback `shortcut = cur` when `ffn_pre_exp_norm` is absent, line 334).
* **Overlap (7):** docstring/property, fork/join mechanics, opt-in env default "0", unsupported modes (overlap.py:1-44, 88-113, 157-165, 317-345, 466-604); B200 policy JSON values `side_all_reduce_max_tokens=0, green_min_tokens=1, clc_min_tokens=2, green_sm_count=112` (file read, lines 1-6); Nano preset name (README.md:212).
* **Cost table (8):** all byte and weight counts, totals, MiB/GB conversions and the expected-distinct-experts figures recomputed; all match.

### Not re-verified (treat as the original author's reading)

* `test_ml5.py:627` (second citation for the BF16 stream dtype; :256 was confirmed).
* `mxfp4_experts_quant.cu` lines 417-501 (only the header and the kernel signature were re-read).
* The literal quote attributed to `fi_mxfp4.py:59`; the facts it supports (kernel owns activation and top-k reduction, BF16 output) were confirmed at fi_mxfp4.py:214-246, 281-282.
* Tie order of `ggml_argsort` itself (only that `ggml_argsort_top_k` is argsort + truncation).
* Anything inside FlashInfer (`cute_dsl_fused_moe`, `mxfp8_quantize`) — not in the clone (Q4, Q5).
