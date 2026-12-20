# 03 — 'M' sublayers: Gated DeltaProduct (GDP) linear attention

Scope: the mixer of every `M` symbol of `hybrid_layer_pattern` (32 of the 72 sublayers of Nano).
Text-only inference, prefill + incremental decode. Everything outside the mixer (the wide-residual
read that produces the input `x`, the RMSNorm `attention_norm`, the wide-residual write of the
output, MXFP8 weight/activation quantisation) is specified in other sections and only referenced here.

**Read section 2.1 first**: whether the GDP projections are FP8-quantised AT ALL is decided by the
checkpoint's tensor list, not by params.json. Everything else in this section (the math) is independent of that.

Source tags: **[A]** read in the vLLM fork, **[B]** read in llama.cpp `pr35025`, **[A+B]** both agree,
**[GUESS]** my inference (reason given). Paths are repo-relative. Abbreviations:

| abbrev | file |
|---|---|
| A:gdp | `vllm/models/mistral/mistral_large5/nvidia/gdp.py` |
| A:prep | `vllm/models/mistral/mistral_large5/nvidia/gdp_decode_prep.py` |
| A:logdecay | `vllm/models/mistral/mistral_large5/nvidia/gdp_log_decay.py` |
| A:model | `vllm/models/mistral/mistral_large5/nvidia/model.py` |
| A:cfg | `vllm/transformers_utils/configs/mistral.py` |
| A:fla_rec | `vllm/third_party/flash_linear_attention/ops/fused_recurrent.py` |
| A:fla_chunk | `vllm/third_party/flash_linear_attention/ops/chunk.py` |
| A:fla_norm | `vllm/third_party/flash_linear_attention/ops/layernorm_guard.py` |
| A:conv | `vllm/model_executor/layers/mamba/ops/causal_conv1d.py` |
| A:fp8s | `vllm/models/mistral/mistral_large5/nvidia/fp8_scales.py` |
| A:wres | `vllm/models/mistral/mistral_large5/nvidia/wide_residual.py` |
| A:layernorm | `vllm/model_executor/layers/layernorm.py` |
| B:nemo | `src/models/nemochonk.cpp` |
| B:dnb | `src/models/delta-net-base.cpp` |
| B:ops | `ggml/src/ggml-cpu/ops.cpp` |
| B:conv | `conversion/nemochonk.py` |

---

## 1. Where GDP layers are, and their dimensions

`M` = "linear_attention" = Gated DeltaProduct; `*` = sparse attention. [A] `vllm/models/mistral/common/layer_pattern.py:9-41`; [B] B:conv:28,44 (blocks with `M` get `n_kv_heads = 0` = recurrent).

Nano pattern `M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-`:
GDP sublayer indices `i` (the `i` of checkpoint names `layers.{i}.attention.*`, counted over all 72 symbols — [A+B]: both loaders translate `layers.{i}` through a per-symbol table, A `vllm/models/mistral/common/layer_pattern.py:44-52` + A:model:291-301, B B:conv:117-122):

```
0 2 4 7 9 11 14 16 18 20 23 25 27 29 32 34 36 38 41 43 45 47 50 52 54 56 59 61 63 66 68 70      (32 layers)
```

Eight of them (4, 11, 20, 29, 38, 47, 56, 63) are immediately followed by `*`, i.e. have no FFN of their own.

Resolved constants for Nano (params.json `gdp` -> config, [A] A:cfg:551-572; constructor A:gdp:693-726):

| symbol | value | meaning |
|---|---|---|
| `D` | 3072 | model dim (input and output of the sublayer) |
| `H` | 24 | heads (`n_qk_heads == n_v_heads` is required: A:cfg:556-564) |
| `dk` | 128 | key/query head dim (`qk_head_dim`) |
| `dv` | 64 | value head dim (`v_head_dim`) |
| `R` | 3 | `num_householder` = delta-rule updates per token |
| `W` | 4 | `conv_kernel_size` |
| `q_dim` | `H*dk` = 3072 | |
| `k_dim` | `H*R*dk` = 9216 | |
| `v_dim` | `H*R*dv` = 4608 | |
| `o_dim` | `H*dv` = 1536 | recurrence output / gate width |
| `C` | `q_dim+k_dim+v_dim` = 16896 | conv channels |
| decay lower bound | none (`null`) | no clamp for Nano |

B hard-requires the same shape: `ssm_d_state == 128`, `ssm_d_inner == 64*H`, `ssm_d_conv == 4`, householder count 3 ([B] B:nemo:25,34-41).

GDP reads **no positions** (no RoPE, no positional input at all): [A] A:gdp:1526-1534.

---

## 2. Parameters and checkpoint tensors

All linears are bias-free ([A] A:gdp:732-785: `bias=False` everywhere; [B] B:nemo:116-126 creates weights only).
Shapes are PyTorch `[out, in]`. `{i}` is the sublayer index.

"Q*" in the precision column means: **BF16 if the GDP mixers are excluded from quantisation (2.1 case BF16), MXFP8 (FP8-E4M3 values x 1x32-block power-of-two scales) if they are not (2.1 case MXFP8)**. On disk the weights are BF16 real-scale values either way, with an FP32 `qscale_weight` companion where a tensor is quantised ([A] A:cfg:502-503, A:model:910-916; [B] B:conv:131-132); A converts BF16+scale to FP8 at load.

| checkpoint tensor | shape | precision in A | used as |
|---|---|---|---|
| `layers.{i}.attention.wq.weight` (+ `.qscale_weight` only in case MXFP8) | [3072, 3072] | Q* | `Wq` |
| `layers.{i}.attention.wk.weight` (+ `.qscale_weight` only in case MXFP8) | [9216, 3072] | Q* | `Wk`, row order `[h][u][dk]` |
| `layers.{i}.attention.wv.weight` (+ `.qscale_weight` only in case MXFP8) | [4608, 3072] | Q* | `Wv`, row order `[h][u][dv]` |
| `layers.{i}.attention.wo_gate.weight` (+ `.qscale_weight` only in case MXFP8) | [1536, 3072] | Q* | `Wg`, row order `[h][dv]` |
| `layers.{i}.attention.w_decay.weight` | [24, 3072] | BF16, never quantised (even if a `qscale_weight` exists) | `Wd`, row = head |
| `layers.{i}.attention.w_beta.weight` | [72, 3072] | BF16, never quantised (even if a `qscale_weight` exists) | `Wb`, row order `[h][u]` |
| `layers.{i}.attention.q_conv1d.weight` | [3072, 4] | BF16 | conv taps for q channels |
| `layers.{i}.attention.k_conv1d.weight` | [9216, 4] | BF16 | conv taps for k channels |
| `layers.{i}.attention.v_conv1d.weight` | [4608, 4] | BF16 | conv taps for v channels |
| `layers.{i}.attention.decay.A_log` | [24] | FP32 | per-head log decay rate |
| `layers.{i}.attention.decay.dt_bias` | [24] | FP32 | per-head decay bias |
| `layers.{i}.attention.o_norm.weight` | [1536] | model dtype | RMS-norm gain, index `[h][dv]` |
| `layers.{i}.attention.wo.weight` (+ `.qscale_weight` only in case MXFP8) | [3072, 1536] | Q* | `Wo` |

Evidence:
- Name mapping `attention.decay.A_log -> self_attn.A_log`, `attention.decay.dt_bias -> self_attn.dt_bias`, `attention.wo.* -> self_attn.o_proj.*`, other `attention.* -> self_attn.*`: [A] A:model:251-258. B maps the same names: `gguf-py/gguf/tensor_mapping.py:3525-3531`.
- A fuses `wq|wk|wv|wo_gate` into one `[18432, 3072]` matrix `wqkv_gate` (row order q, k, v, gate), `w_decay|w_beta` into `[96, 3072]` `w_decay_beta`, and the three conv kernels into `[16896, 4]` `conv1d` (order q, k, v): [A] A:gdp:732-785, A:model:1042-1047, 1169-1178. This is only packing; the math is four/two/three independent row blocks.
- `w_decay_beta` and `conv1d` are built with `quant_config=None` (plain BF16): [A] A:gdp:739-748, 779-785. `wqkv_gate` and `o_proj` are built with the model quant config (A:gdp:732-738, 767-775), **but that config can exclude every GDP mixer — see 2.1**. Only for linears that end up MXFP8 does the loader assert a `qscale_weight` (A:model:1023-1025); for a linear that ends up unquantised a `qscale_weight` is dropped and the BF16 weight is used as stored (A:model:988-1019).
- Conv kernel is 2-D `[channels, 4]`: A's packed loader requires `param.shape == loaded.shape` (`vllm/model_executor/layers/linear.py:960`) and the decode kernel asserts `conv_weight.shape == (dim, 4)` (A:prep:536-538). B concatenates `{q,k,v}_conv1d.weight` along dim 0 and loads it as a 2-D `{4, C}` ggml tensor (B:conv:145-147, B:nemo:121). (See OPEN QUESTIONS #3 for the `[C,1,4]` caveat.)
- Row orders `[h][u][d]` for `wk`, `wv` and `[h][u]` for `w_beta`: [A] `_split_qkv` views k as `[T, H, R, dk]` and v as `[T, H, R, dv]` (A:gdp:938-959), `_beta_logits` unflattens to `[T, H, R]` (A:gdp:961-964). [B] the converter reshapes these three tensors (and the k/v conv kernels) as `(H, R, -1, in)` and transposes to update-major for its own layout (B:conv:111-114, 145-146, 172-173) — confirming the checkpoint is head-major. **[A+B]**
- `o_norm.weight` has `H*dv = 1536` entries (not 64 shared): [A] `RMSNormGated(output_dim, group_size=head_v_dim)` A:gdp:792-798, weight indexed `group*group_size + col` A:fla_norm:154 with 1-D weight stride = group_size (A:fla_norm:412); [B] `ssm_norm {v}` with `v = ssm_d_inner = 1536` B:nemo:112,126. **[A+B]**
- `A_log`, `dt_bias` are FP32 `[H]` parameters: [A] A:gdp:786-791.

Parameter count per GDP layer: 56,623,104 (qkv+gate) + 294,912 (decay+beta) + 67,584 (conv) + 4,718,592 (wo) + 1,536 + 48 = **61,705,776**; x32 layers = 1.97 B.

### 2.1 Are the GDP projections FP8-quantised? Decided by the checkpoint's tensor names   [A]

params.json's `quantization` block (MXFP8) does NOT settle this for GDP layers. Before building the model, A reads the
safetensors headers and applies this rule (A:fp8s:1-9, 26, 159-198; called from `vllm/model_executor/models/config.py:2082-2088`):

```
W3   = all trunk tensors (name not starting with "mtp_") ending in
       ".attention.wo_gate.weight", ".attention.w_beta.weight" or ".attention.w_decay.weight"
scaled = { w in W3 : (w with "weight" -> "qscale_weight") exists  or  (w with "weight" -> "weight_scale") exists }
if scaled is non-empty and scaled != W3:  ERROR ("they must all be scaled or none")
if scaled is empty:      case BF16   -> exclude pattern "model.layers.{block}.self_attn.*" for EVERY GDP block
else (scaled == W3):     case MXFP8  -> GDP mixers stay under the MXFP8 config
```

- **case BF16** (none of `wo_gate`/`w_beta`/`w_decay` has a scale tensor): the whole GDP mixer is unquantised in A.
  `wq, wk, wv, wo_gate, wo` are used as stored BF16 values; their inputs are NOT FP8-quantised (`x_q = x`, and `y` goes
  into `Wo` as BF16). An excluded linear gets `UnquantizedLinearMethod` (`.../quantization/modelopt.py:283-305`); the
  wide-residual read emits a quantised activation only when the consuming linear's input key is MXFP8-dynamic (A:wres:529-535),
  otherwise it hands over the plain normed tensor. If such a checkpoint nevertheless carried `wq/wk/wv/wo.qscale_weight`,
  A would drop them (A:model:988-1019).
- **case MXFP8** (all three have a scale tensor): `wqkv_gate` (wq|wk|wv|wo_gate) and `o_proj` (wo) are MXFP8 linears with
  dynamically FP8-quantised inputs; each of the five tensors must then have a `qscale_weight` (A:model:1023-1025).
  `w_decay`/`w_beta`/conv stay raw BF16 regardless (`quant_config=None`), their scale tensors are ignored.

Which case the released Nano checkpoint is in was not verified (no header was read): the module docstring states that ML5
checkpoints "keep DeltaNet mixers ... in BF16 without exporting `qscale_weight` for them (earlier conversions scaled
them)" (A:fp8s:5-6), which points to **case BF16**. [GUESS for Nano until the header is checked — OPEN QUESTIONS #2.]
The loader must implement the rule above literally and log which case it found.

B has no such rule: it rounds a weight to the FP8 grid iff that weight itself has a `qscale_weight` (B:conv:131-140) and never
quantises activations. In case BF16 with no GDP scale tensors, B and A therefore use identical (raw BF16) GDP weights.

---

## 3. Inputs / outputs of the sublayer

```
x      : [T, 3072]   = RMSNorm_attention_norm( wide-residual read )      (other section)
x_q    : input of Wq/Wk/Wv/Wg:  case BF16 (2.1): x_q = x (identical tensor, no quantisation)
                                case MXFP8 (2.1): x, MXFP8-dynamic-quantised (per token, per 32-feature block; other section)
out    : [T, 3072]   mixer output, handed to the wide-residual write      (other section)
```

[A] A:model:524-528: the layer is called as `self_attn(positions, normed, qkv_gate_input=linear_input)`;
`wqkv_gate` consumes `qkv_gate_input`, while the decay/beta projection always consumes
the un-quantised BF16 `normed` (`hidden_states`): A:gdp:1535, 1544-1552, A:prep:305-320. `linear_input` is a
`QuantizedActivation(kMxfp8Dynamic)` produced by the fused wide-residual read **only if** `wqkv_gate`'s input
quant key is MXFP8-dynamic (A:wres:529-535, 560-576); otherwise it is the same BF16 `normed` tensor
(A:wres:527-528, 570-571; docstring A:gdp:1532-1533 "hidden_states, or the same tensor pre-quantized").
B applies all projections with a plain matmul on the F32 normed `x` (B:nemo:445-446, 458-459, 481, 484) — no activation quantisation.

---

## 4. Per-token math (INCREMENTAL form — the normative definition)

State carried from the previous token of the same sequence (section 6):
`hist[c][0..2]` = the last three **raw** (pre-conv, pre-activation) projection outputs of channel `c`, oldest first;
`S[h]` = `[dv=64, dk=128]` matrix per head (row = value dim, column = key dim).

### 4.1 Projections   [A+B]

```
m_raw[0:3072]      = Wq · x_q          # q  channels, layout [h][dk]
m_raw[3072:12288]  = Wk · x_q          # k  channels, layout [h][u][dk]
m_raw[12288:16896] = Wv · x_q          # v  channels, layout [h][u][dv]
gate[0:1536]       = Wg · x_q          # NOT convolved, layout [h][dv]
d[0:24]            = Wd · x            # decay logits, one per head
b[0:72]            = Wb · x            # beta logits, layout [h][u]
```

[A] A:gdp:1535-1555 (split `[q+k+v | gate]`, then `[decay | beta]`); [B] B:nemo:445-446, 458-459, 481.
Only q, k, v go through the convolution; the gate, decay and beta do not. **[A+B]**

Precision in A: `wqkv_gate` output is BF16. `d`,`b`: BF16 weights x BF16 `x`, products accumulated in FP32, result
**stored as BF16** (`out = hidden_states.new_empty(...)`, A:prep:314-324, 579; alternative path `_ll_bf16_linear` also returns BF16, A:gdp:1625-1636), then promoted to FP32 for the gates.

### 4.2 Causal depthwise conv (kernel 4) + SiLU on q, k, v   [A+B]

Depthwise (one 4-tap FIR per channel, no cross-channel mixing), **no bias**, cross-correlation orientation
(tap 3 multiplies the current token, tap 0 the token three steps back), followed by **SiLU**:

```
for c in 0..16895:
    a      = hist[c][0]*w[c][0] + hist[c][1]*w[c][1] + hist[c][2]*w[c][2] + m_raw[c]*w[c][3]   # fp32, this order
    m[c]   = a * sigmoid(a)            # SiLU; A writes it as a / (1 + exp(-a))
    hist[c] = (hist[c][1], hist[c][2], m_raw[c])       # shift in the RAW input, not the activated output
```

`w[c] = conv1d.weight[c, 0..3]` with channel order q | k | v as in `m_raw`.

- [A] A:prep:66-76 (4 taps per channel), 88-107 (load s0,s1,s2, shift, FP32 accumulate in the order above, SiLU), 115 (state takes the raw `xv`); generic kernel A:conv:878-895, 993-1022; call sites pass `bias=None`, activation `"silu"`: A:gdp:1313-1324, 1417-1437.
- [B] `ggml_silu(ggml_ssm_conv(conv, l.ssm_conv1d))` B:nemo:448-449; `ssm_conv` is `sum_i0 s[t+i0][c]*w[i0][c]` over a window `[state(3) | new tokens]` (B:ops:10107-10127); the state stored back is the last 3 columns of the raw conv input (B:dnb:66-80, `src/llama-graph.cpp:4409-4419`).
- A stores `m` back in the q/k/v buffer's dtype (BF16), and `hist` in the conv-cache dtype (BF16 by default: A:gdp:890-902). B is F32 throughout.

Split of `m` (views, no copy)   [A] A:gdp:938-959:

```
q[h][:]     = m[ h*128               : +128 ]                 h in 0..23
k[h][u][:]  = m[ 3072  + (h*3+u)*128 : +128 ]                 u in 0..2
v[h][u][:]  = m[ 12288 + (h*3+u)*64  : +64  ]
```

### 4.3 Gates (FP32)   [A+B]

```
g[h]      = -exp(A_log[h]) * softplus(d[h] + dt_bias[h])        # log-decay, <= 0
alpha[h]  = exp(g[h])                                            # in (0, 1]; applied ONCE per token
beta[h][u] = sigmoid(b[h*3+u])                                   # in (0, 1); NO factor 2
softplus(z) = log(1 + exp(z)) for z <= 20, else z
```

- [A] `compute_log_decay`: `-A_log.float().exp() * F.softplus(decay.float() + dt_bias)`, clamp only if `lower_bound is not None` (A:gdp:672-681); Triton twin with the explicit threshold 20 (A:logdecay:31-35); `beta = beta_logits.float().sigmoid()` — FP32 on purpose, "in bf16 any beta above ~0.998 rounds to 1" (A:gdp:930-936, 291-293).
- [B] `g = softplus(ssm_alpha·x + ssm_dt_b) * ssm_a` with `ssm_a = -exp(A_log)` baked at conversion (B:nemo:459-460, B:conv:170-171); clamp to `[decay_min, 0]` only if `decay_min < 0` (B:nemo:461-463; key written only when `lower_bound` is not null, B:conv:88-89); `beta = sigmoid(ssm_beta·x)` (B:nemo:458); softplus threshold 20 (`ggml/src/ggml-cpu/unary-ops.cpp:80-82`).
- Nano: `decay.lower_bound = null` -> **no clamp** (A:cfg:552-555, 572; test `tests/models/mistral/test_mistral_large5.py:259,271`).
- Load-time precompute: `negA[h] = -exp(A_log[h])`.

### 4.4 L2 normalisation of q and of each key   [A+B]

```
qn[h]    = q[h]    / sqrt( sum_j q[h][j]^2    + 1e-6 )           # eps INSIDE the sqrt, on the sum of squares
kn[h][u] = k[h][u] / sqrt( sum_j k[h][u][j]^2 + 1e-6 )
```

Values `v` are **not** normalised.
- [A] `use_qk_l2norm_in_kernel=True` on every path (A:gdp:200, 351, 509); kernel form `b / sqrt(sum(b*b) + 1e-6)` (A:fla_rec:128-130); chunk path `l2norm_fwd(eps=1e-6)` = `x * rsqrt(sum + eps)` (A:fla_chunk:115-117, `.../ops/l2norm.py:105,140`).
- [B] `build_gdn_l2_norm(x, 1e-6)` = `rms_norm(x, eps/n) / sqrt(n)` = `x / sqrt(sum x^2 + eps)` (`src/models/models.h:14-18`, B:ops:4295-4296; call B:nemo:455-456).

### 4.5 State recurrence: decay, then 3 delta-rule updates, then read   [A+B]

One token contributes ONE query, ONE decay per head, and `R = 3` (key, value, beta) triples per head.
Per head `h` (heads are fully independent), all in FP32:

```
S = alpha[h] * S                                   # 1. decay, once per token (before the first update)
for u in 0, 1, 2:                                  # 2. three delta-rule ("Householder") updates, in index order
    e = beta[h][u] * ( v[h][u] - S · kn[h][u] )    #    e in R^64 ;  S·k = matvec [64x128]·[128]
    S = S + e ⊗ kn[h][u]                           #    rank-1: S[i][j] += e[i] * kn[h][u][j]
o[h] = ( S · qn[h] ) * 128^-0.5                    # 3. read AFTER the writes, scale = dk^-0.5 = 0.08838834764831845
```

Equivalently each update is `S <- S (I - beta k k^T) + beta v k^T` (a generalised Householder reflection applied on the key side plus a write).
The token's own writes are visible to its own read (read-after-write).

- [A] The expansion that defines the semantics: each token becomes `R` consecutive steps of the plain gated delta rule; "Only the first step applies the token's decay: the others get a zero log-decay ... Only the last step reads the state with q" (A:gdp:122-147); docstring "each token applies its decay, then its num_householder delta-rule updates, then reads the state with q" (A:gdp:169-170). Step body in the reference kernel: `h *= exp(g)`; `v -= sum(h * k, 1)`; `v *= beta`; `h += v ⊗ k`; `o = sum(h * q, 1)` with `q` pre-multiplied by `scale` (A:fla_rec:123-149). Default `scale = K^-0.5` (A:fla_rec:645-646, A:fla_chunk:262-263); the cuDNN path passes `scale=q.shape[-1] ** -0.5` explicitly (A:gdp:344).
- [B] same construction: q left-padded with `R-1` zero steps (read on the last), g right-padded with zeros (decay on the first) (B:nemo:465-467, 473-479); op body: scale state by `exp(g)`, `delta = (v - S k) * beta`, `S += k ⊗ delta`, `out = (S q) * scale`, `scale = 1/sqrt(S_v)` with `S_v = 128` after B's zero-padding of values to 128 (B:ops:11381, 11488-11508; B:nemo:470).
- State layout `[H][dv][dk]`, row-major: [A] A:fla_rec:120, A:gdp:883-887 (`recurrent_shape = (H, dv, dk)`). B keeps a square `[128][128]` per head, stored transposed, of which only 64 value rows are ever non-zero (B:nemo:469-472, B:ops:11475-11476) — numerically the same recurrence.

### 4.6 "mamba2" output gate + per-head RMS norm   [A+B]

```
z[i]   = o_flat[i] * silu(gate[i])            for i in 0..1535        # gate FIRST (norm_before_gate = False)
for h in 0..23:                                                        # one group of 64 per head
    r        = 1 / sqrt( mean_{j<64}( z[h*64+j]^2 ) + 1e-5 )           # eps = norm_eps = 1e-5, inside the sqrt
    y[h*64+j] = z[h*64+j] * r * o_norm.weight[h*64+j]
```

`silu(t) = t * sigmoid(t)`. No bias, no mean subtraction.
- [A] `RMSNormGated(o_dim, eps=config.rms_norm_eps, group_size=head_v_dim, norm_before_gate=False, activation="silu")` (A:gdp:792-798); semantics `out = rms_norm(x * act(z))` per group, times weight (A:layernorm:375-388; Triton twin A:fla_norm:121-167); called as `o_norm(output, gate)` (A:gdp:1572). `rms_norm_eps` is params.json `norm_eps` = 1e-5 (A:cfg:228), **not** `dsa.norm_eps`.
- [B] `out *= silu(wg·x)`; `rms_norm` over `[v=64, h, T]` with `f_norm_rms_eps`; `* ssm_norm` (B:nemo:481-483).
- Computed in FP32, cast back to the model dtype in A (A:layernorm:367-393).

### 4.7 Output projection   [A+B]

```
out[0:3072] = Wo · y            # wo.weight [3072, 1536], no bias, no extra scale constant
```

[A] A:gdp:767-775, 1572-1573 (in case MXFP8 of 2.1 its input `y` is dynamically FP8-quantised by the linear method — see quantisation section; in case BF16 it is a plain BF16 GEMV); [B] B:nemo:484.
There is no residual add, dropout, or scaling inside the mixer; the write strength lives in the wide-residual connection.

### 4.8 Summary of constants

| constant | value | where |
|---|---|---|
| L2-norm eps (q, k) | 1e-6 (added to the sum of squares) | 4.4 |
| read scale | `dk^-0.5 = 1/sqrt(128)` | 4.5 |
| o_norm eps | 1e-5 (`norm_eps`) | 4.6 |
| softplus threshold | 20 | 4.3 |
| beta range | sigmoid, (0,1) | 4.3 |
| decay clamp | none for Nano | 4.3 |
| conv | depthwise, W=4, no bias, SiLU | 4.2 |

---

## 5. Equivalent low-pass-count form of the per-token state update   [GUESS — derived, not in the sources]

Algebraic rewrite of 4.5 (exact in real arithmetic; FP rounding differs slightly from A's step-by-step order).
With `G = [kn0 kn1 kn2 qn]` (`128 x 4`) and `P = S_prev · G` (`64 x 4`, a single read pass over `S_prev`):

```
c01 = kn0·kn1 ; c02 = kn0·kn2 ; c12 = kn1·kn2 ; c0q = kn0·qn ; c1q = kn1·qn ; c2q = kn2·qn      # 6 dot products of 128
e0 = beta0 * ( v0 - alpha*P[:,0] )
e1 = beta1 * ( v1 - alpha*P[:,1] - c01*e0 )
e2 = beta2 * ( v2 - alpha*P[:,2] - c02*e0 - c12*e1 )
o  = ( alpha*P[:,3] + c0q*e0 + c1q*e1 + c2q*e2 ) * 128^-0.5
S  = alpha*S_prev + e0⊗kn0 + e1⊗kn1 + e2⊗kn2                                                      # one write pass (rank-3)
```

Derivation: `S_u·k_u = alpha*S_prev·k_u + sum_{j<u} e_j (k_j·k_u)`. This touches `S` twice per head per token (one read pass, one write pass)
instead of eight (1 scale + 3 `S·k` matvecs + 3 rank-1 writes + 1 `S·q` read), and the output `o` does not depend on the write pass, so the write can overlap the gate/norm/`Wo` work.
Validate against the literal 4.5 loop before relying on it.

---

## 6. Recurrent state an incremental decoder must keep (per GDP layer, per sequence)

| state | shape | dtype in A | bytes (Nano) | initial value |
|---|---|---|---|---|
| `S` | `[24][64][128]` = 196,608 values | **FP32** | 786,432 (768 KiB) | all zeros |
| conv tail `hist` | `[16896][3]` = 50,688 values (raw pre-conv q\|k\|v of the last 3 tokens) | BF16 (cache dtype) | 101,376 (FP32: 202,752) | all zeros |

- Shapes: [A] `state_shape`: `conv_dim = key_dim + R*(key_dim + value_dim) = 3072 + 3*(3072+1536) = 16896`, `conv_len = W-1 (+num_spec)`, recurrent `(H, dv, dk)` (A:gdp:867-888). [B] `n_embd_r = (4-1)*(q + 3*(q + d_inner)) = 50,688`, `n_embd_s = 128*128*24` (`src/llama-hparams.cpp:236-239, 276-278`).
- Dtypes: [A] conv state in the cache dtype (model dtype BF16), recurrent state FP32 "as the trainer keeps it" unless overridden (A:gdp:890-902; `mamba_utils.py:107-126`). The fast decode kernel requires FP32 state, `dk == 128`, `dv == 64`, and equal k/v head counts — exactly Nano (A:gdp:910-928).
- Initial value zero: [A] rows of sequences without cached state are zero-filled before prefill (A:gdp:1468-1470, 1509-1510); conv history of a fresh sequence is zeros (A:conv:173-187). [B] fresh cells read a zero-filled state (`src/llama-graph.cpp:4267-4270`, `src/llama-memory-recurrent.cpp:741-763`).
- `hist` holds q, k **and** v channels (all 16896), 3 past frames each. Nothing else is carried: no positions, no token count, no gate/beta history.

Totals for the 32 GDP layers of Nano, one sequence:

| variant | per layer | x32 |
|---|---|---|
| S FP32 + hist BF16 (as A) | 887,808 B | 28,409,856 B = 27.1 MiB |
| S FP32 + hist FP32 | 989,184 B | 31,653,888 B = 30.2 MiB |
| B's layout (S padded to 128x128, hist F32) | 1,775,616 B | 56,819,712 B = 54.2 MiB |

### 6.1 Rollback for MTP / speculative verification

The MTP head itself contains no GDP layer; rollback is needed because the trunk's GDP state is destructive when verified draft tokens are rejected.
- [A] A verifies a window of `1 + num_spec` consecutive tokens: the conv state keeps `3 + num_spec` raw frames so the window can be re-based at the accepted prefix (A:gdp:871-878, A:conv:858-876, A:prep:81-95), and `S` after **every** window token is written to that token's own slot; the next step starts from the slot of the last accepted token (A:gdp:465-511, 1288-1337).
- [B] alternative "replay": keep only the committed `S` plus the pending inputs of the last short batch (`kn`, `v`, `g`, `beta` per update) and re-run the recurrence for the kept tokens on the next call (B:dnb:127-135, 200-290; `ggml/include/ggml.h:2499-2506`).
- Options for this engine (all equivalent in result): (a) snapshot `S` per verified token (786 KiB x layers x tokens); (b) snapshot `S` + `hist` once before the verification batch and recompute accepted tokens; (c) B-style replay buffer: per pending token and layer `kn` 9216 + `v` 4608 + `alpha` 24 + `beta` 72 FP32 values = 55,680 B, replay costs only the 4.5 recurrence (no GEMV). For `hist`, keep the last `3 + n_draft` raw frames (16896 x BF16 each).

---

## 7. Prefill of T tokens

Sequential application of section 4 for `t = 0..T-1` is exact and is what both references reduce to. Structure it as:

1. Batched GEMMs: `M_raw[T,16896] | Gate[T,1536] = X_q · [Wq;Wk;Wv;Wg]^T`, `[Dlog[T,24] | Blog[T,72]] = X · [Wd;Wb]^T`.
2. Conv as a 4-tap FIR along `t` per channel with the 3-frame history (zeros for a new sequence); afterwards `hist` = the last 3 raw rows of `M_raw` (if `T < 3`, shift the old history left by `T` and append). [A] A:conv:189-292; [B] B:dnb:66-80.
3. Gates, L2 norms: elementwise / per-vector, fully parallel over `t`.
4. The recurrence 4.5 (or section 5): sequential in `t`, independent across the 24 heads -> parallelise over heads. One head's state is 64x128 FP32 = 32 KiB.
5. Gate + norm + `Wo`: batched over `t`.

Chunked alternative (optional): lay each token out as `R = 3` pseudo-steps `(q,k,v,g,beta)` = `(0,k0,v0,g,b0), (0,k1,v1,0,b1), (q,k2,v2,0,b2)` and feed the resulting `3T`-step sequence to any standard chunk-wise *gated delta rule* (FLA WY form, chunk = 64 steps), keeping the output of every third step. [A] A:gdp:122-203 (`FLA_CHUNK_SIZE = 64`, `.../ops/utils.py:32`). A zero query normalises to zero (`0/sqrt(0+1e-6)`), so the padded steps emit nothing. This is only a throughput optimisation for long prompts; it changes FP rounding, not the math.

A's fast prefill (cuDNN "Frost") and fast decode (FlashInfer "Cake") kernels apply the `R` updates natively without expansion and compute `g` and `sigmoid(beta)` in-kernel from the raw logits plus `A_log`/`dt_bias` (A:gdp:229-394, 560-639); their source is not in the repo (OPEN QUESTIONS #1).

---

## 8. Cost structure per token per GDP layer (Nano)

| step | operation | size | MACs |
|---|---|---|---|
| qkv+gate projection | 1 GEMV (or 4: 3072/9216/4608/1536 rows) | 18432 x 3072, BF16 or FP8 weights (2.1) | 56,623,104 |
| decay+beta projection | 1 GEMV | 96 x 3072, BF16 weights | 294,912 |
| conv + SiLU | 4-tap FIR per channel | 16896 channels | 67,584 (+16,896 SiLU) |
| L2 norms | 24 q + 72 k vectors | 128 each | 12,288 (+96 rsqrt) |
| gates | 24 softplus+exp, 72 sigmoid | | |
| state read `S·k` | 3 x 24 matvecs | 64 x 128 each | 589,824 |
| state rank-1 write | 3 x 24 outer products (decay folded into the first) | 64 x 128 each | 589,824 |
| state read `S·q` | 24 matvecs | 64 x 128 each | 196,608 |
| gate + group RMS norm | elementwise | 1536 (24 groups of 64) | ~4,600 (+1536 SiLU) |
| output projection | 1 GEMV | 3072 x 1536, BF16 or FP8 weights (2.1) | 4,718,592 |

So: **3 dense GEMVs** (56.6 M + 0.29 M + 4.7 M MACs, about 61.6 M total, 98% of the work, memory-bound on the weights: per layer, in case MXFP8 of 2.1 roughly 64 MB = 61.3 M FP8 bytes + 1.9 M E8M0 scale bytes + 0.36 M BF16 values; in case BF16 roughly 123 MB = 61.7 M BF16 values, x32 layers = 3.9 GB)
plus **96 small matvecs of 64x128** and **72 rank-1 updates of 64x128** on a 768 KiB FP32 state (about 1.4 M MACs; with section 5: one `64x128 · 128x4` product and one rank-3 update per head).
Across the 32 GDP layers: ~1.97 G weight MACs per token.

Exploitable properties:
- `d`/`b` (decay/beta logits) depend only on `x`, not on the conv or on the big GEMV: compute them concurrently with it (A fuses "conv update + decay/beta GEMV" into one kernel that overlaps the tail of `wqkv_gate`: A:prep:1-9, 305-324).
- The conv's three history taps are known before the token arrives: precompute `p[c] = hist0*w0 + hist1*w1 + hist2*w2` at the end of the previous token, then `a = p[c] + m_raw[c]*w3` — same accumulation order as A (A:prep:102-106). The filter itself can be prefetched before the GEMV finishes (A:prep:65-68).
- The gate projection `Wg·x_q` bypasses conv and recurrence; it is only needed at 4.6.
- Heads are independent in 4.4-4.6 (24-way parallel); per-head state fits L1/L2.
- `negA = -exp(A_log)` is a load-time constant (B bakes it into the file: B:conv:170-171).
- The read `o` needs only `P = S_prev·G` and small vectors (section 5), so the state write-back can be deferred/overlapped.

---

## 9. Differences between A and B (A is authoritative)

| topic | A (vLLM fork) | B (llama.cpp) | impact |
|---|---|---|---|
| structure, order of ops, constants (sections 4.1-4.7) | — | identical | none |
| state shape | `[24][64][128]` FP32 | `[24][128][128]` F32, values zero-padded 64->128 | none (extra rows stay 0); B uses 2x memory |
| channel/update layout | head-major `[h][u][d]` (checkpoint order) | converter permutes k, v, beta rows and conv kernels to update-major `[u][h][d]` | pure permutation |
| which GDP linears are quantised | all-or-none per the header rule of 2.1 (keyed on `wo_gate`/`w_beta`/`w_decay` scale tensors) | per tensor: quantised iff that tensor has a `qscale_weight` | identical when no GDP tensor has a scale (case BF16); see next rows otherwise |
| input of `wq/wk/wv/wo_gate` and of `wo` | case BF16: plain BF16 activations; case MXFP8: MXFP8-dynamic-quantised activations | plain F32 activations, always | none in case BF16; quantisation noise in case MXFP8 |
| `wq/wk/wv/wo_gate/wo` weights | case BF16: raw BF16 (scales, if any, dropped); case MXFP8: FP8-E4M3 values x block scale | BF16 values rounded onto the FP8 grid at conversion iff the tensor has a `qscale_weight` (B:conv:131-140) | equal in both consistent cases |
| `w_decay`, `w_beta`, `*_conv1d` weights | always raw BF16; a `qscale_weight` is ignored (A:model:988-1019) | rounded to the FP8 grid **iff** the checkpoint carries a `qscale_weight` for them (B:conv:136-140) | differs only in case MXFP8 (where `w_decay`/`w_beta` scales must exist); follow A |
| intermediate precision | BF16 for projections/conv output/`o`; FP32 for gates, state, norm | F32 everywhere | rounding only |
| decay/beta logits | rounded to BF16 before softplus/sigmoid | F32 | rounding only |

Nothing structural differs. For the released checkpoint, A's numerics are the reference: raw BF16 for decay/beta/conv, FP32 state and gates, and for `wq/wk/wv/wo_gate/wo` whichever case of 2.1 the header selects (case BF16: raw BF16 weights and activations, which is also exactly what B computes up to F32-vs-BF16 intermediates; case MXFP8: FP8 weights + FP8 dynamic activations, which B only approximates).

---

## 10. Reference implementation checklist

0. Load: apply the header rule of 2.1 once (all GDP layers share the outcome) to decide BF16 vs MXFP8 for `wq/wk/wv/wo_gate/wo` and their input activations; never quantise `w_decay`, `w_beta`, the conv taps.
1. Load: de-interleave nothing — keep checkpoint row order; `negA = -exp(A_log)`; conv taps `[C][4]` with q|k|v channel order.
2. Per token: 4.1 -> 4.2 -> 4.3 -> 4.4 -> 4.5 (24 heads) -> 4.6 -> 4.7.
3. State: `S` FP32 zeros, `hist` zeros; update `hist` with **raw** projections, `S` in place.
4. Gates, L2 norms, recurrence and the RMS norm in FP32 (do not evaluate `sigmoid(beta)` or `exp(g)` in BF16/FP16).
5. Unit test: literal 3-step loop of 4.5 vs. section 5 form; sequential prefill vs. token-by-token decode must agree bit-for-bit when using the same code path.

---

## OPEN QUESTIONS

1. **Cake / cuDNN kernels are closed to this analysis.** A's default GPU decode path for Nano is FlashInfer's `cake_gated_delta_product_mtp` and the default SM100 prefill path is cuDNN's `run_gdp_fwd`; neither source is in the fork. The recurrence in 4.5 is taken from (i) the vendored FLA kernels that A uses as the equivalent fallback (A:fla_rec:123-149), (ii) A's own docstrings stating equivalence (A:gdp:169-170, 245-253, 575-578), (iii) the explicit arguments A passes to cuDNN (`scale = dk^-0.5`, `use_qk_l2norm_in_kernel`, `use_beta_sigmoid_in_kernel`, A:gdp:344-352) and (iv) B. Not directly visible: the L2-norm eps and read scale *inside Cake* (the caller passes neither, A:gdp:620-639) — assumed 1e-6 and `128^-0.5` as in every other path. Also not visible: the precision in which cuDNN evaluates the in-kernel log-decay — A hands it the decay logits in BF16 and only the beta logits in FP32 (A:gdp:291-306), the comment there says cuDNN rounds beta to the logits' dtype; whether `g` is likewise rounded to BF16 in that path is unknown. This spec uses FP32 for `g` as `compute_log_decay`, the Triton twin and Cake's documented behaviour do (A:gdp:575-578, 672-681).
2. **Which case of 2.1 is the released Nano checkpoint in?** i.e. do `layers.{i}.attention.wo_gate / w_beta / w_decay` (and then `wq/wk/wv/wo`) have `.qscale_weight` tensors? Not determinable without the safetensors headers (none was read). It changes the numerics of five of the six GDP projections (BF16 weights + BF16 inputs vs FP8 weights + FP8-quantised inputs). A's module docstring says current ML5 checkpoints do NOT ship these scales (A:fp8s:5-6) -> expected case BF16. Resolve by listing the tensor names; implement the rule of 2.1 verbatim, and fail loudly on the mixed situation A rejects. Separately: if `w_decay`, `w_beta` or `{q,k,v}_conv1d` carry a `.qscale_weight`, A ignores it and uses the raw BF16 weight while B rounds the weight to the FP8 grid; follow A.
3. **Exact stored shape of `{q,k,v}_conv1d.weight`.** Both loaders imply 2-D `[channels, 4]` (A: `linear.py:960` shape assert + A:prep:536-538; B: 2-D `{4, C}` tensor), but neither was run here and B's reorder helper would also accept `[channels, 1, 4]`. Loader should accept both and assert `numel == channels*4`. Tap order (index 3 = current token) is firm for the 2-D case [A+B].
4. **Stored dtype of `A_log`, `dt_bias`, `o_norm.weight`** (FP32 vs BF16 on disk): A's parameters are FP32 for `A_log`/`dt_bias` (A:gdp:786-791) and model dtype for `o_norm.weight`; the on-disk dtype was not inspected. Convert to FP32 at load.
5. **Activation quantisation details at the GDP boundary** (only relevant in case MXFP8 of 2.1: how `x_q` is formed for `wqkv_gate`, and how `y` is quantised inside `o_proj`) were only traced to their entry points (`wide_residual.py:255-259, 529-535, 563-569`; A:gdp:732-738, 767-775), not through the MXFP8 linear method. They belong to the quantisation/wide-residual sections; this section assumes "MXFP8 linear = FP8 weights x FP8 block-scaled input".
6. **Bit-exactness target.** A rounds several intermediates to BF16 (4.1, 4.2, `o`, `y`). Whether the engine should reproduce those roundings or run FP32 throughout (as B does) is a project decision; neither source shows the model to be sensitive to it, but that was not measured here.

---

## VERIFICATION LOG

Adversarial re-read of every equation against the sources (A: gdp.py, gdp_decode_prep.py, gdp_log_decay.py, model.py, fp8_scales.py, wide_residual.py, configs/mistral.py, layer_pattern.py, FLA fused_recurrent.py / chunk.py / l2norm.py / layernorm_guard.py, layernorm.py, mamba/ops/causal_conv1d.py, mamba_utils.py, quantization/modelopt.py, models/config.py; B: nemochonk.cpp, delta-net-base.cpp, conversion/nemochonk.py, models.h, llama-hparams.cpp, llama-graph.cpp, llama-memory-recurrent.cpp, ggml-cpu/ops.cpp, unary-ops.cpp, ggml.h, gguf tensor_mapping.py). Nothing from either repo was executed; sizes were recomputed with stand-alone arithmetic.

### Changed

1. **Quantisation status of the GDP projections was stated as unconditional MXFP8 — wrong / unsupported.** The original said `wq/wk/wv/wo_gate/wo` are MXFP8, "must ship" a `qscale_weight`, and that their inputs are always MXFP8-dynamic-quantised. A actually inspects the safetensors tensor names and excludes every GDP mixer from quantisation (pattern `model.layers.{block}.self_attn.*`) when `wo_gate`/`w_beta`/`w_decay` have no scale tensors (fp8_scales.py:26, 159-198; config.py:2082-2088), and the wide-residual read quantises the activation only when the consuming linear is MXFP8 (wide_residual.py:529-535). The fork's own docstring says current ML5 checkpoints are in that BF16 case. Added section 2.1 with the exact rule; made the table of section 2, sections 3, 4.7, 8, 9, 10 and OPEN QUESTIONS #2/#5 conditional on it; removed the "must ship one" claim. Tag for "Nano is in case BF16": [GUESS] until a header is read.
2. Section 2 table: the column mixed up on-disk storage and run-time precision. On disk the weights are BF16 real-scale values plus FP32 `qscale_weight` (configs/mistral.py:502-503, model.py:910-916, B conversion/nemochonk.py:131-132); corrected.
3. Section 5: pass count of the literal loop is eight (1 scale + 3 matvec + 3 rank-1 + 1 read), not seven.
4. Section 8: weight-memory figure given for both cases (about 64 MB/layer FP8 vs about 123 MB/layer BF16).
5. OPEN QUESTIONS #1: added the unknown precision of cuDNN's in-kernel log-decay (decay logits are passed in BF16, gdp.py:291-306).

### Confirmed (no change)

- Sublayer indexing: `layers.{i}` = position in the 72-symbol pattern (A layer_pattern.py:44-52 + model.py:291-301; B conversion/nemochonk.py:117-122); the 32 indices of section 1 and the 8 FFN-less ones recomputed.
- Dimensions H=24, dk=128, dv=64, R=3, W=4; q/k/v/gate/decay/beta widths 3072/9216/4608/1536/24/72; C=16896; parameter count 61,705,776.
- Weight orientation `[out,in]`, no biases, fused row order q|k|v|gate and decay|beta, conv channel order q|k|v (gdp.py:732-785; model.py:1042-1047, 1169-1178).
- Head-major row order `[h][u][d]` for `wk`, `wv`, k/v conv taps and `[h][u]` for `w_beta` (gdp.py:938-964; gdp_decode_prep.py:156-166, 228-229, 469-486; B reorders with `reshape(H, R, -1, in).transpose(0,1)`).
- Conv: depthwise, no bias, tap 3 = current token, FP32 accumulation order hist0,hist1,hist2,current, SiLU after, on q/k/v only; state stores the RAW inputs (gdp_decode_prep.py:66-76, 91-115; causal_conv1d.py:887-895, 993-1022; B ops.cpp:10107-10127, llama-graph.cpp:4409-4419).
- Gates: `g = -exp(A_log) * softplus(d + dt_bias)` (threshold 20), no clamp for Nano, `beta = sigmoid(b)` with no factor 2, both FP32 from BF16 logits; decay/beta read the un-quantised `x`.
- L2 norm of q and each k: `x / sqrt(sum x^2 + 1e-6)`; v not normalised.
- Recurrence order per token: decay once -> 3 x (e = beta*(v - S k); S += e k^T) -> read `o = S q * 128^-0.5` (read AFTER write); state `[24][64][128]`, value-row x key-column (fused_recurrent.py:120-149; gdp.py:122-147, 344; B ops.cpp:11381, 11488-11508 with values zero-padded to 128).
- Output: `o * silu(Wg x)` first, then per-head RMS norm over 64 with eps = `norm_eps` = 1e-5 inside the sqrt, 1536-entry weight, then `Wo`; no residual/scale inside the mixer.
- State sizes and initial zeros; conv tail = 3 raw frames of all 16896 channels (+ num_spec frames in A's speculative layout); byte totals of section 6.
- Section 5 algebra re-derived by hand (still [GUESS]-tagged as an untested rewrite).
- The path:line citations of the original that were opened during this pass (all of the A:gdp, A:prep, A:logdecay, A:fla_rec, A:conv, A:layernorm, A:cfg, B:nemo, B:dnb, B:conv, B:ops ones, plus the model.py / llama-graph.cpp / llama-hparams.cpp / ggml.h ones) point at the stated code.
