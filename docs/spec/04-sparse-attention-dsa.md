# 04 — '*' sublayers: softmax MQA attention with the DSA indexer, KV cache

Scope: the 8 `*` mixers of Mistral 5 Nano (text-only, autoregressive). Covers q/k/v/o, positional
encoding (none), the DSA "lightning indexer", top-k selection, `dsa.sharing`, FP8 caches, the
incremental state and the per-token cost. The wide-residual read/write around the mixer, RMSNorm,
the MXFP8 linear numerics and the MTP head are specified in their own sections and only referenced.

## 0. Conventions

Tags: **[A]** read in the vLLM fork, **[B]** read in llama.cpp `pr35025`, **[A+B]** both agree,
**[GUESS]** inference (reason given). (A) is authoritative.

Path abbreviations (all repo-relative):

| abbrev | path |
|---|---|
| `A:ml5/` | `vllm/models/mistral/mistral_large5/nvidia/` |
| `A:sai` | `vllm/model_executor/layers/sparse_attn_indexer.py` |
| `A:topk` | `vllm/model_executor/layers/indexer_topk.py` |
| `A:idxmeta` | `vllm/v1/attention/backends/mla/indexer.py` |
| `A:cfg` | `vllm/transformers_utils/configs/mistral.py` |
| `A:lp` | `vllm/models/mistral/common/layer_pattern.py` |
| `B:nc` | `src/models/nemochonk.cpp` |
| `B:conv` | `conversion/nemochonk.py` |

Nano constants used below:
`D=3072` (dim), `H=16` (n_heads), `Dh=256` (head_dim), `Hkv=1` (n_kv_heads),
`Hi=4` (dsa.n_heads), `Di=128` (dsa.head_dim), `TOPK=2048`, `eps_idx=1e-6` (dsa.norm_eps).

Positions are 0-based. For a query token at position `p`, its **context length** is `L = p+1`
(the token itself is part of its own context).

---

## 1. Which sublayers, which tensors

### 1.1 Placement

`hybrid_layer_pattern` has 72 symbols; `*` occurs at **sublayer indices 5, 12, 21, 30, 39, 48, 57, 64**
(derived by counting the pattern string; split on `*` gives segment lengths 5,6,8,8,8,8,8,6,7).
Each `*` is immediately followed by an `E` (latent MoE FFN), forming one "block" in both
implementations. Block indices (mixers counted from 0, 40 blocks total) are 3, 7, 12, 17, 22, 27, 32, 36.

Megatron checkpoint names are `layers.<i>.<rest>`; both references interpret `<i>` as the
**sublayer index into the 72-symbol pattern** and map it to a block:
[A] `A:ml5/model.py:291-301` with `blocks_of_sublayers` `A:lp:44-52`; [B] `B:conv:117-122`. [A+B]
The fork's own unit test pins the convention down [A] (`tests/models/mistral/test_mistral_large5.py:175-180,306-328`):
sublayer slots map `[0,0,1,1,2,3,3,4,4,...]` to blocks, and for a fused `*E` pair **both the attention tensors
and the MoE tensors are stored under the `*` sublayer's own index** (test names `layers.5.attention.wq`,
`layers.5.attention.indexer.wq_b`, `layers.5.router_biases`, `layers.5.experts.17.w1`,
`layers.5.shared_experts.w2`, `layers.5.shortcut_moe_pre_norm`, all -> block 3). This matches the Nano sample
names `layers.12.attention.indexer.wq_b.weight` / `layers.12.router_biases` (sublayer 12 is a `*`).
So for Nano the eight attention prefixes are exactly
`layers.{5,12,21,30,39,48,57,64}.attention.` (Q2 is resolved).

A `*` block is built as `MistralSparseMQAAttention` for every non-GDP mixer [A] `A:ml5/model.py:375-392`.

### 1.2 Checkpoint tensors of one `*` sublayer `i` (prefix `layers.<i>.attention.`)

PyTorch layout `[out, in]`, `y = W x`, no biases on linears.

| tensor | shape | role | runtime precision in (A) |
|---|---|---|---|
| `wq.weight` | [4096, 3072] | query proj, 16 heads x 256 | MXFP8 linear |
| `wk.weight` | [256, 3072] | key proj, 1 shared head | MXFP8 linear |
| `wv.weight` | [256, 3072] | value proj, 1 shared head | MXFP8 linear |
| `wo.weight` | [3072, 4096] | output proj | MXFP8 linear |
| `indexer.q_input_norm.weight`, `.bias` | [3072], [3072] | LayerNorm before indexer q proj | BF16 params |
| `indexer.wq_b.weight` | [512, 3072] | indexer query proj, 4 heads x 128 | MXFP8 linear (`quantize_indexer_q_projection=true`) |
| `indexer.wk.weight` | [128, 3072] | indexer key proj, 1 head | BF16 linear |
| `indexer.weights_proj.weight` | [4, 3072] | per-token per-head score weights | BF16 linear |
| `indexer.k_norm.weight`, `.bias` | [128], [128] | LayerNorm after indexer key proj | BF16 params |

That is **4 main-attention weights + 7 indexer tensors** (`q_input_norm.{weight,bias}`, `wq_b.weight`,
`wk.weight`, `weights_proj.weight`, `k_norm.{weight,bias}`) per `*` sublayer,
plus `*.qscale_weight` companions for the MXFP8 linears (and possibly others, see Q7).
Both LayerNorms have a bias in the checkpoint ((B) loads all four norm tensors as required, `B:nc:136-139`).

Sources:
- q/k/v merged as `qkv_proj` from `wq`,`wk`,`wv`; `wo`->`o_proj`: [A] `A:ml5/sparse_mqa.py:740-767`,
  `A:ml5/model.py:255-258,1180-1182`. Split sizes `[H*Dh, Hkv*Dh, Hkv*Dv] = [4096, 256, 256]`
  [A] `A:ml5/sparse_mqa.py:754-756,802`. `Dv = v_head_dim or head_dim = 256` `A:ml5/sparse_mqa.py:738`;
  the backend only supports K and V head size 256 and exactly one KV head `A:ml5/sparse_mqa.py:90,223-224,456-464`.
- [B] same shapes: `wq {n_embd, 256*16}`, `wk {n_embd, n_embd_k_gqa}`, `wv`, `wo {256*16, n_embd}` `B:nc:131-134`.
- indexer modules: [A] `A:ml5/indexer.py:608-624`; `wk` and `weights_proj` are stacked into one
  `[132, 3072]` BF16 linear `wk_weights_proj` (rows 0..127 = `wk`, rows 128..131 = `weights_proj`)
  `A:ml5/model.py:1183-1190`, `A:ml5/indexer.py:616-623,661-662`.
- [B] names and shapes: `B:nc:136-142`, `gguf-py/gguf/tensor_mapping.py:3532-3536`
  (`indexer.wq_b`, `indexer.wk`, `indexer.weights_proj`, `indexer.k_norm`, `indexer.q_input_norm`). [A+B]
- Which linears are quantised: `qkv_proj`, `o_proj`, `indexer.wq_b` receive `quant_config`
  (`A:ml5/sparse_mqa.py:746,765`, `A:ml5/indexer.py:609-615`); `wk_weights_proj` is built with
  `quant_config=None` (`A:ml5/indexer.py:616-623`). `indexer.wq_b` is excluded from MXFP8 only when
  `quantize_indexer_q_projection` is false (`A:cfg:327-329`); for Nano it is true, so it is MXFP8. [A]
  MXFP8 = FP8-e4m3 weights with a power-of-two (e8m0) scale per 1x32 block **and dynamic FP8 quantisation of
  the input activation** (`vllm/model_executor/layers/quantization/modelopt.py:3552-3554`). The exact
  GEMM numerics belong to the quantisation section; here only "`MXFP8Linear(W, x)`" is written.
  `quantize_kv_a` and `quantize_attn_projections` are **not read anywhere** in the fork (grep over
  both repos: only `quantize_indexer_q_projection` is consumed). [A]

---

## 2. Attention math (definition, batched over a sequence)

Input per token `t`: `x_t in R^3072` = RMSNorm(`attention_norm`) of the wide-residual read
(`attention_connection.reader`), BF16. [A] `A:ml5/model.py:423-434,491,529-530`; [B] `B:nc:240`.
The same `x_t` feeds q/k/v and the indexer (`normed_hidden_states`) [A] `A:ml5/sparse_mqa.py:801-810`; [B] `B:nc:247-250,367-374`.

### 2.1 Projections [A+B]

```
qkv_t = MXFP8Linear([wq; wk; wv], x_t)            # [4608], BF16 out          A:ml5/sparse_mqa.py:801
q_t   = qkv_t[0:4096].view(16, 256)               # head h = elements h*256 .. h*256+255
k_t   = qkv_t[4096:4352]                          # [256]  ONE key shared by all 16 heads
v_t   = qkv_t[4352:4608]                          # [256]  ONE value shared by all 16 heads
```
`A:ml5/sparse_mqa.py:802`, view to `[tokens, heads, head]` `vllm/model_executor/layers/attention/attention.py:600-605`;
[B] `B:nc:247-249`.

MQA answer: yes, a single shared K head and a single shared V head (`n_kv_heads=1`); `wk` and `wv`
each output 256 values per token. The 16 heads differ only in their query.

No q/k normalisation, no bias, no temperature, no soft-cap, no ALiBi, no sliding window, no sink:
[A] `A:ml5/sparse_mqa.py:446-449,796-813` (nothing between the split and the attention op); [B] `B:nc:247-250,398-399`.

### 2.2 Positional encoding: none [A+B]

- `nope="nope"` is *required* by the Nano/ML5 remap (`A:cfg:519-529`) and means **no positional
  encoding in attention**: `MistralSparseMQAAttention.forward` takes no positions at all
  (`A:ml5/sparse_mqa.py:796-800`), the decoder layer passes `positions` only to the GDP mixer
  (`A:ml5/model.py:524-530`) — which itself discards them ("Gated DeltaNet reads no positions",
  `A:ml5/gdp.py:1528-1534`), so **no module of the text trunk consumes token positions at all** —
  the MTP model deletes them (`A:ml5/mtp.py:280`), and nothing under
  `A:ml5/` references RoPE (grep `rope|rotary` over the directory: only an unrelated workspace-size
  formula). The class docstring says "(NoPE)" `A:ml5/sparse_mqa.py:719`.
- [B] `build_dsa` applies no RoPE and the graph has no position input `B:nc:216-282,352-432`.
- `rope_theta=10000`, `lerope=false`, `ssmax_scaling=false`, `dsa.rope_head_dim=0`, `dsa.match_nope=true`
  are therefore unused in the text trunk; `common/rope.py` is not imported by `A:ml5/`. The indexer is
  also position-free ("NoPE, no SSMax" `A:ml5/indexer.py:571`).
- Where position information comes from: [GUESS — architectural inference, not stated in code]
  (i) the causal structure itself (each token sees a different prefix), and
  (ii) the 32 GDP (`M`) mixers, which are order-sensitive recurrences with a causal conv, and which write
  into the wide residual before the first `*` (three `M` blocks precede sublayer 5).
  For the implementation this means: **an engine must not add any positional term in `*` layers**, and
  a KV entry does not depend on its absolute position (only on the token's hidden state).

### 2.3 Scores, mask, softmax [A+B]

Let `S_t` be the set of key positions visible to token `t` (section 3.5; in the dense regime
`S_t = {0..t}`).

```
scale    = Dh^-0.5 = 1/16 = 0.0625                               # A:ml5/sparse_mqa.py:757 ; B:nc:399,423
logit[h,j] = scale * sum_d q_t[h,d] * K_j[d]        for j in S_t  # A:ml5/sparse_mqa_triton.py:108,823
p[h,j]     = exp(logit[h,j]) / sum_{j' in S_t} exp(logit[h,j'])   # A:ml5/sparse_mqa_triton.py:39-58,277-283
o_t[h]     = sum_{j in S_t} p[h,j] * V_j                          # [256] per head, A:ml5/sparse_mqa_triton.py:113-118
```
`K_j`, `V_j` are the **cached** key/value of position `j` (after cache quantisation, section 5),
including `j = t` itself: the cache is written before the attention op runs
(`forward_includes_kv_cache_update=False` `A:ml5/sparse_mqa.py:176`; update-then-attend
`vllm/model_executor/layers/attention/attention.py:606-647`; [B] `B:nc:388-394`).

Causality: the only mask is membership in `S_t`; every index in `S_t` is `< L_t = t+1`
(section 3.5), so no future position can be attended. Entries equal to `-1` or out of range are
skipped (`A:ml5/sparse_mqa_triton.py:100`). If `S_t` were empty the output is 0 (`:277-283`); this cannot
happen for a real token because `t in` candidates.

Numerics in (A): q BF16, K/V read from the cache, dot products accumulated in FP32, softmax in FP32
(online, base-2: `sm_scale_log2 = scale*log2(e)`), `p` rounded to BF16 before the `p*V` product, result
stored BF16 (`A:ml5/sparse_mqa_triton.py:108,118,281-283,823`). In the FP8-row kernel the K dot product is
split into the two 128-groups, `(q[0:128].K8[0:128])*sK0 + (q[128:256].K8[128:256])*sK1`, and the V side uses
`bf16(p * sV_g)` times the raw e4m3 values (`:195-197,212-213`) — the same values as the BF16 route because the
scales are powers of two. An FP32 implementation is a superset.
Caveat: on SM100 (Blackwell) GPUs the fork prefers FlashMLA's compiled sparse-MQA kernels over these Triton ones
when the build has them (`A:ml5/sparse_mqa.py:143-166,472-490`); their source is not in the repo, the Triton
kernels are the readable definition of the same contract.

### 2.4 Output projection [A+B]

```
y_t = MXFP8Linear(wo, concat_h o_t[h])          # input [4096] head-major (h*256 + d), output [3072]
```
`A:ml5/sparse_mqa.py:759-767,811-813`; [B] `B:nc:404,431`. `y_t` is the mixer update handed to the
wide-residual writer (`attention_connection.writer`), see that section.

---

## 3. The DSA lightning indexer

Purpose: for each query token choose at most `TOPK=2048` cached positions; the main attention then runs
only on those. It has **no effect on the output while `L <= 2048`** (section 3.5).

### 3.1 Per-token indexer key (stored, one per token per `*` layer) [A+B]

```
ik_raw_t = W_ik x_t                                    # [128]   W_ik = indexer.wk.weight, BF16 linear on x_t (NOT layer-normed)
mean     = (1/128) * sum_d ik_raw_t[d]
var      = (1/128) * sum_d (ik_raw_t[d] - mean)^2      # biased variance
ik_t     = (ik_raw_t - mean) * rsqrt(var + 1e-6) * k_norm.weight + k_norm.bias     # [128]
```
[A] `A:ml5/indexer.py:661-662` (projection), `:340-345` (fused LayerNorm in FP32, then rounded to BF16),
eps = `dsa.norm_eps` `A:ml5/indexer.py:606,624`, `A:cfg:604`. [B] `B:nc:370` (`LLM_NORM` = LayerNorm with bias;
eps from `dsa.norm_eps` `B:conv:81`, `B:nc:7`).
`ik_t` is then written to the indexer key cache at the token's position (FP8 in (A), section 3.6).

### 3.2 Per-token indexer query and head weights (transient, only needed for scoring) [A+B]

```
xq_t  = LayerNorm(x_t; q_input_norm.weight, q_input_norm.bias, eps=1e-6)   # [3072], mean-centred, biased var
iq_t  = MXFP8Linear(indexer.wq_b, xq_t).view(4, 128)                        # head g = elements g*128 .. g*128+127
w_t   = W_w x_t                                                             # [4]  W_w = indexer.weights_proj.weight, on x_t (NOT layer-normed)
w'_t  = w_t * (128^-0.5 * 4^-0.5)                                           # = w_t / sqrt(512) = w_t * 0.04419417
```
[A] `A:ml5/indexer.py:608,658-662` (q path), `:625` (`weights_scale = head_dim**-0.5 * n_heads**-0.5`),
`:151-155` and `:692,703` (weights multiplied by `weights_scale`).
[B] `B:nc:367-368` (q), `:374` (`1/sqrt(d*h)` pre-scale). Note the asymmetry, identical in both:
the **query** path sees `LayerNorm(x)`, the **key** and **weight** paths see `x` directly.

`w_t` is an unconstrained linear output (no sigmoid/softmax): it can be negative.

### 3.3 Score [A+B]

```
score[t, j] = sum_{g=0..3} w'_t[g] * max(0, sum_{d=0..127} iq_t[g,d] * IK_j[d])        for 0 <= j < L_t
```
- ReLU is applied **per head on the dot product, before** the head weight; then a weighted sum over the 4 heads.
- [B] code: `ggml/src/ggml-cpu/ops.cpp:13014-13024`, API contract `ggml/include/ggml.h:2535-2551`.
- [A] the logits kernel is DeepGEMM (external binary, source not in the repo). The fork's own tests state the
  kernel contract as executable references, which is the strongest in-repo evidence:
  `tests/kernels/attention/test_fused_mqa_topk.py:76-80` ("`sum_h w * relu(q . k) * scale`, -inf off-range"),
  `tests/model_executor/layers/test_mla_short_prefill_indexer.py:1322`
  (`(dots.relu() * weights[:, :, None]).sum(1) * scale`), and
  `tests/models/mistral/test_fused_ops.py:417-423` (per-row reference over keys `[0 .. own position]`
  inclusive, `relu` then head weights then sum over heads). The fork also documents the
  same formula for the kernels it shares with sibling models:
  `vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/mqa_logits.py:5-7,54-56`
  ("`scale * sum_h weights[m,h] * relu(q[m,h] . k)`"), and the scale-folding argument
  "relu commutes with a positive scale" `vllm/utils/deep_gemm.py:722-725`. The ML5 indexer calls these
  generic kernels through `SparseAttnIndexer` (`A:ml5/indexer.py:644-655,683`, `A:sai:1025-1033,1237-1247`).
- In (A) the 4 heads are zero-padded to 32 (query rows = 0, weights = 0) to fit DeepGEMM's supported
  head counts — no mathematical effect (`A:ml5/indexer.py:53,82-89,156-159`).

### 3.4 FP8 quantisation of the indexer (`dsa.fp8_indexer=true`) [A]

What is quantised: both the stored key and the transient query; the score is computed on the
quantised values. Granularity: **one power-of-two scale per 128-vector** (per token for keys,
per (token, head) for queries).

Power-of-two scale from an absolute maximum (`A:ml5/indexer.py:92-105`):
```
pow2_scale(amax):                       # all FP32
    amax  = max(amax, floor)            # floor = 0.0 for Nano (see below)
    s     = amax / 448.0
    bits  = (float_bits(s) + 0x007FFFFF) & 0x7F800000      # round UP to a power of two (exact powers unchanged)
    scale = bits_to_float(bits)
    inv   = 0 if scale == 0 else 1/scale
```
Floors: the config remap sets `dsa_fp8_indexer_{k,q}_amax_floor = float(dsa.get(...) or 0.0)`
(`A:cfg:610-615`); Nano's `dsa` block has no such keys, so both floors are **0.0** (the `1e-10` module
defaults at `A:ml5/indexer.py:55-56,592-605` are overridden). An all-zero vector gets `scale=0`, `inv=0`
and quantises to zeros.

Key (`A:ml5/indexer.py:260-296,340-361`):
```
ik_t      = bf16(ik_t)                                   # LayerNorm result is rounded to BF16 first (:345)
(s_k, inv) = pow2_scale(max_d |ik_t[d]|)
IKq_t[d]  = e4m3( clamp(ik_t[d] * inv, -448, 448) )      # 128 bytes
stored row = [ IKq_t (128 x e4m3) | s_k (4 bytes) ]      # 132 bytes / token / layer   (indexer_cache_row :459-464)
```
The 4 scale bytes are an FP32 on SM90-class GPUs or four identical UE8M0 exponent bytes on SM100
(`A:ml5/indexer.py:293-296,392-400`, `vllm/utils/deep_gemm.py:695-705`) — same value either way.
"Row" is logical: physically (A) stores each cache page struct-of-arrays, `block_size` x 128 value bytes
followed by `block_size` x 4 scale bytes (`A:ml5/indexer.py:288-296`) — a vLLM paging detail an engine need
not copy.

Query (`A:ml5/indexer.py:108-166`):
```
for g in 0..3:
    (s_q[g], inv) = pow2_scale(max_d |iq_t[g,d]|)
    IQq_t[g,d]    = e4m3( clamp(iq_t[g,d] * inv, -448, 448) )
    w''_t[g]      = w_t[g] * s_q[g] * (1/sqrt(512))      # query scale folded into the head weight (FP32)
```
Score actually computed in (A):
```
score[t,j] = s_k[j] * sum_g w''_t[g] * max(0, IQq_t[g] . IKq_j)
           = sum_g w'_t[g] * max(0, deq(IQq_t[g]) . deq(IKq_j))          # identical value: scales are > 0 powers of two
```
i.e. exactly section 3.3 evaluated on FP8-rounded `iq` and `ik`.
Logits dtype (CORRECTED): the ML5 config hook sets the indexer logits to **BF16 on SM100 (Blackwell) and FP32
elsewhere** (`vllm/model_executor/models/config.py:74-84,2121-2122`; the `"float32"` at `A:sai:1436-1438` is only
the fallback when that hook did not run). With BF16 logits the head weights `w''` are cast to BF16 and the
reduction over heads runs in BF16 (`vllm/utils/deep_gemm.py:695-702,714-739`); a sibling kernel describes that
"stock DeepGEMM" SM100 precision as `scale[k] * sum_h bf16(relu(q.k)) * w[h]` with BF16 FMAs
(`vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/dsa/indexer.py:34-37`). So the score precision — and hence
the exact top-2048 set near the cut — is hardware-dependent inside (A) itself (Q3/Q4). FP32 is the superset.

e4m3 grid (for an emulation): sign, 4-bit exponent, 3-bit mantissa; max 448; for `|x| in [2^e, 2^(e+1))`
the step is `2^(e-3)` with `e >= -6`, below that the subnormal step is `2^-9`
([B] states the same grid `B:conv:95-100`). Rounding mode of the cast: [GUESS] round-to-nearest-even
(it is a plain dtype cast in Triton/torch; (B) uses `torch.round`, which is half-to-even).

(B) does **not** quantise the indexer query (FP32) and stores keys in the generic cache type
(`B:nc:367-374,388,392`; K is converted to float inside the op `ggml/src/ggml-cpu/ops.cpp:12985-13013`).

### 3.5 Selection, visible set `S_t`, dense regime

Candidates for token `t` are the cached positions `0 .. L_t-1` with `L_t = t+1`:
- prefill rows: `ke - ks = start_pos + 1 + offset` `A:idxmeta:496-518`;
- decode with `n` tokens appended at once (MTP verify): row `j` gets `L = seq_len - n + j + 1`
  `A:idxmeta:142-148,1356-1369`; single-token decode is `n=1`, `L = seq_len`.
- The token's own indexer key is written **before** scoring (`A:ml5/indexer.py:674-683`; unfused path
  `A:sai:809-827`), so the token itself is a candidate. [B] same: keys copied into the cache before
  `get_k` `B:nc:388,392`. [A+B]

Top-k contract [A] (`A:topk:442-443,539,618-630`; reference backend = mask columns `>= L` to `-inf`,
`topk(2048)`, then replace ranks `>= L` by `-1`):
```
if L_t <= 2048:  S_t = {0, 1, ..., t}                 # every candidate, buffer padded with -1
else:            S_t = the 2048 positions j in [0, L_t) with the largest score[t, j]
```
The result is written to a shared `int32 [max_tokens, 2048]` buffer (`A:ml5/model.py:711-719`), pre-filled
with `-1` (`A:ml5/indexer.py:161-166`, `A:sai:841-842`), as request-relative positions
(`A:ml5/sparse_mqa.py:5-11`), then translated to cache rows with a count of valid entries
(`A:ml5/sparse_mqa.py:596-617`).

**Dense regime — confirmed.** For `L_t <= 2048` both implementations attend to *all* positions
`0..t`, i.e. ordinary causal softmax attention:
- [A] implicitly: scoring still runs, but the selection returns every candidate regardless of the scores
  (contract "-1 fill for rows shorter than topk_tokens" `A:topk:442-443,539`). A sibling model's fused kernel
  states the same property as an explicit bypass: "a row of at most `topk` keys takes all of them without
  reading logits" (`vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/dsa/indexer.py:27-29`).
- [B] explicitly: `if n_kv <= indexer_top_k` skip scoring and run plain masked attention; "the indexer only
  stores its keys" `B:nc:396-405`. Note `n_kv` there is llama.cpp's KV-cache cell window (highest used cell
  + 1, padded up to a multiple of 256, `src/llama-kv-cache.cpp:1316-1330`), not the per-token `L`; since 2048
  is a multiple of 256 the shortcut is taken exactly while the cache holds <= 2048 cells. It is a whole-graph
  decision; the per-token equivalence beyond it comes from the masking described next.
  When `n_kv > top_k`, rows with fewer than 2048 visible cells still
  select all of them (masked cells score `-inf` and the original causal mask is re-added
  `src/llama-graph.cpp:3737-3770`), so (B) is equivalent to (A) per token.

The first token with a real selection is position `p = 2048` (`L = 2049`: 2048 of 2049 kept).

**Is the current token always included?** In the dense regime yes (everything is). Beyond it:
**no forced inclusion in either implementation** — the current position competes on its score like any
other candidate ([A] `A:topk:618-630` plain top-k over `[0, L)`; fused variant "padded when fewer than
k keys are visible" `vllm/model_executor/kernels/attention/dsa/fused_mqa_topk.py:159-168`;
[B] `B:nc:415-423` plain `ggml_top_k` of `score + mask`). Do not add a "self always attends" rule.

Order of the selected indices is irrelevant to the result (a sum). Tie-breaking among equal scores is
backend-specific and unspecified (Q3); exact ties at `score = 0` are plausible when every head's
dot product is negative.

### 3.6 What the indexer costs in each regime (exploitable)

- `L <= 2048`: only section 3.1 is needed (compute and **store** `ik_t`, because later tokens will score
  against it). `q_input_norm`, `wq_b`, `weights_proj` and the scoring/top-k can be skipped with
  bit-identical output — this is what (B) does. (A) computes them anyway.
- If the engine hard-limits the context to `<= 2048` tokens it may skip the indexer and its cache entirely.
- `L > 2048`: scoring is `Hi*Di*L = 512*L` multiply-adds over 132-byte rows plus a top-2048 selection
  per token per `*` layer.

---

## 4. `dsa.sharing`

[A] `A:cfg:618-634`: `dsa.sharing` is a **comma-separated string** with one mode per *sublayer* of
`hybrid_layer_pattern` (72 entries for Nano; a shorter list is tiled if its length divides 72, a single
entry is repeated — `_expand_ml5_layer_pattern` `A:cfg:490-497`). Entries at FFN positions (`-`,`E`) are
dropped; the remaining per-block list (40 mixers) is mapped
`"full" -> "F"`, `"shared" -> "S"`, `"off" -> "D"` into `index_topk_pattern`.
If `sharing` is absent: `F` for every `*`, `D` for every `M` (`A:cfg:631-634`).

[A] `A:lp:95-124` turns that into per-block flags, only for `full_attention` (`*`) mixers:

| mode | `use_sparse` | `has_indexer` | meaning |
|---|---|---|---|
| `full` (F) | true | true | the layer owns an indexer (tensors `attention.indexer.*` exist), computes its own keys/scores/top-k |
| `shared` (S) | true | false | no indexer tensors; attends with the top-k index list left in the shared buffer by the **closest preceding** indexer of the same forward pass |
| `off` (D) | false | false | no DSA for this mixer |

What is shared under `shared` is therefore the **selected index list** (the `topk_indices_buffer`, one
buffer for the whole trunk `A:ml5/model.py:711-719,742`; a layer without indexer simply does not
overwrite it `A:ml5/sparse_mqa.py:803-810`), *not* indexer keys and not K/V: every `*` layer always
has its own K/V cache. "closest preceding indexer" is also the documented semantics of the sibling
spec `vllm/models/mistral/common/layer_spec.py:16-19`.

For Nano the list contains only `off`/`full` (per the task statement). Resolution: `M` mixers are GDP
and never consult the flag (`A:lp:102-104`); every `*` mixer must be `full` -> **each of the 8 `*`
layers has its own indexer and its own selection; nothing is shared between layers.** [A]
The fork's unit test builds the Nano config with exactly this value — `"full"` at every `*` sublayer,
`"off"` at every other sublayer (72 comma-separated entries) — and asserts 8 `F` blocks
(`tests/models/mistral/test_mistral_large5.py:250-273`, same construction for Flash `:58-61,221-222`). [A, test
fixture — not the released params.json itself, see Q1]
Caveat [A]: the test comment calls `off` on a `*` "dense" (`tests/models/mistral/test_mistral_large5.py:364-378`,
`use_sparse=False`), but the model code would *not* make it dense — the decoder layer
ignores `use_sparse` and always builds the sparse backend (`A:ml5/model.py:381-392`), which would read
whatever indices the previous indexer left. So `off` on a `*` is effectively unsupported; see Q1.

[B] ignores `dsa.sharing` entirely: every non-recurrent block requires and uses its own indexer tensors
(`B:nc:127-143,244-251`). Consistent with "all `*` are `full`".

MTP head: `mtp.dsa.sharing` must be null (`A:cfg:902-907`), pattern `["F"]` (`A:cfg:924`).

---

## 5. KV cache of the main attention, FP8 format (`dsa.fp8_kv_cache=true`)

[A] The fork serves ML5 with `kv_cache_dtype="fp8_ds_mla"` by default whenever DSA is configured
(`vllm/model_executor/models/config.py:2121-2130`; overridable to `bfloat16` by the operator). Note:
the parsed flag `dsa_fp8_kv_cache` (`A:cfg:606`) is **not read anywhere else** in the fork — the default
above is what makes the trunk FP8. The backend docstring states the intent: FP8 rows are "for
checkpoints trained with an FP8 KV cache, `dsa.fp8_kv_cache`" (`A:ml5/sparse_mqa.py:13-19`); the config hook's
own comment motivates the default as halving the KV footprint "with matching accuracy"
(`vllm/model_executor/models/config.py:2123-2125`). `bfloat16` remains an officially supported cache dtype of
the backend (`A:ml5/sparse_mqa.py:171-175`).

Row layout, one per token per `*` layer, **528 bytes** (`A:ml5/sparse_mqa_fp8_cache.py:5-8,16-18`):
```
[ K e4m3 x256 | V e4m3 x256 | sK0 sK1 sV0 sV1 (4 x FP32) ]
```
Scale granularity: **one power-of-two scale per group of 128 values** -> 2 groups for K, 2 for V.

Write (`A:ml5/sparse_mqa_fp8_cache.py:47-66`), inputs are the BF16 `k_t`, `v_t` of section 2.1:
```
for part in (k_t, v_t):
  for grp in (part[0:128], part[128:256]):
      amax  = max(max_d |grp[d]|, 448*scale_floor)        # scale_floor = 0.0 for Nano (A:cfg:607-609; sparse_mqa_fp8_cache.py:108)
      s     = amax / 448.0                                 # FP32
      scale = round_up_to_power_of_two(s)                  # (bits + 0x7FFFFF) & 0x7F800000
      inv   = 0 if scale == 0 else 1/scale
      store e4m3( clamp(grp * inv, -448, 448) ), store scale
```
Read: `K_j[d] = e4m3_value * scale_of_its_group` (exact in BF16/FP32). The decode kernel factors the
scales out of the dot products (`A:ml5/sparse_mqa_triton.py:171-213`); long prefills dequantise the rows once
into a BF16 workspace, which the fork calls exact (`A:ml5/sparse_mqa_triton.py:674-712`,
`A:ml5/sparse_mqa.py:13-19,630-643`). Both routes compute section 2.3 on the dequantised K/V.
The main-attention **query is not quantised** (BF16; the backend does not set
`supports_quant_query_input`, default false `vllm/v1/attention/backend.py:852`).

BF16 alternative in (A): rows `[K bf16 x256 | V bf16 x256]` = 1024 bytes, plain copy
(`A:ml5/sparse_mqa.py:548-558`, `A:ml5/sparse_mqa_triton.py:5-6`).

[B] stores K/V in llama.cpp's generic cache types (F16 unless the user picks another), no FP8 emulation;
optional Hadamard rotation before a quantised cache (`B:nc:376-394,401-403,427-429`) is a llama.cpp
feature with no counterpart in (A).

### 5.1 Is an engine with fp16/fp32 caches faithful?

- **Indexer caches**: in the dense regime (`L <= 2048`) completely irrelevant — any precision gives the
  identical output. Beyond it, an unquantised indexer can change *which* 2048 positions are selected
  only for candidates whose scores straddle the cut within the FP8 rounding error; outputs then differ
  slightly from (A). Not bit-faithful, semantically equivalent.
- **K/V caches**: an fp16/fp32 cache changes the numbers in *every* `*` layer at every context length:
  e4m3 keeps 4 significant bits (relative rounding error up to ~6% per element, zero-mean), and (A)'s
  reference output is defined on those rounded values. The fork's own docstring says the checkpoint was
  trained with the FP8 cache, so (A)-with-FP8 is the reference behaviour and the unquantised cache is
  the deviation. (B) ships without FP8 K/V emulation, which suggests its author considered the
  deviation acceptable — but neither source quantifies it (Q6). [GUESS on magnitude]
- **Recommendation** (cheap, exact): apply the section-5 fake-quantisation at cache-write time
  (per token: 4 amax over 128, 512 roundings) and store either the 528-byte row or the *dequantised*
  values. Dequantised e4m3 x 2^n is exactly representable in BF16 and FP32, and in FP16 unless the value
  under/overflows FP16's range. Make it a switch (default on = matches (A)); with it off the engine
  matches (B).

---

## 6. Incremental (per-token) form

### 6.1 State per `*` layer (8 trunk layers) and per sequence

For every already-processed position `j`:

| item | logical content | (A) FP8 bytes | BF16 bytes | FP32 bytes |
|---|---|---|---|---|
| `K_j` | 256 values | 256 + 8 (2 scales) | 512 | 1024 |
| `V_j` | 256 values | 256 + 8 (2 scales) | 512 | 1024 |
| `IK_j` (indexer key) | 128 values | 128 + 4 (1 scale) | 256 | 512 |
| **per token per layer** | | **660** (528 + 132) | **1280** | **2560** |
| **per token, 8 layers** | | **5280** | **10240** | **20480** |

(528: `A:ml5/sparse_mqa_fp8_cache.py:16`; 132 = `head_dim + head_dim//128*4`, BF16 256: `A:ml5/indexer.py:459-464`.)
Examples: 2048 tokens -> 10.8 MB (FP8) / 21.0 MB (BF16); 8192 tokens -> 43 MB / 84 MB;
the full 1,048,576-token window -> 5.5 GB / 10.7 GB.
No other per-layer attention state exists: no positions, no running sums, nothing derived from the query.
The selected-index list is transient (per forward pass), `int32[2048]` per query token.
The MTP head adds one more attention layer of the same shape in (A) (own K/V + indexer cache,
`A:ml5/indexer.py:467-489`); see the MTP section.

### 6.2 Decode one token at position `p` (cache holds positions `0..p-1`)

```
# x : [3072] BF16 = RMSNorm(attention_norm)(wide-residual read)           (other sections)

# --- projections
qkv = MXFP8Linear([wq; wk; wv], x)                       # [4608]
q   = qkv[0:4096].view(16,256);  k = qkv[4096:4352];  v = qkv[4352:4608]

# --- indexer key (always)
ik  = LayerNorm(W_ik x; k_norm, eps=1e-6)                # [128]
IK[p] = fp8q_128(ik)                                     # section 3.4 (or raw, section 5.1)

# --- main cache append
K[p] = fp8q_2x128(k);  V[p] = fp8q_2x128(v)              # section 5 (or raw)

L = p + 1
if L <= 2048:
    S = {0 .. p}
else:
    iq = MXFP8Linear(wq_b, LayerNorm(x; q_input_norm, eps=1e-6)).view(4,128)
    w  = (W_w x) / sqrt(512)                             # [4]
    for j in 0 .. p:   score[j] = sum_g w[g] * max(0, fp8q(iq[g]) . IK[j])
    S  = indices of the 2048 largest score[j]            # no forced self, ties unspecified

# --- attention over S (all 16 heads share K and V)
for h in 0..15:
    for j in S: a[h,j] = (q[h] . K[j]) / 16
    pr[h,:] = softmax_j(a[h,:])
    o[h]    = sum_{j in S} pr[h,j] * V[j]                # [256]

y = MXFP8Linear(wo, concat_h o[h])                       # [3072] -> wide-residual write
```
Order in (A): indexer (key write + scoring) -> K/V write -> attention (`A:ml5/sparse_mqa.py:801-813`,
`A:ml5/indexer.py:664-683`); mathematically the three writes commute.

### 6.3 Small batch of `n` consecutive tokens at positions `p0 .. p0+n-1` (MTP verification)

Append `K, V, IK` for all `n` tokens first, then for token `i` (0-based) use `L_i = p0 + i + 1` in
section 6.2 — it must **not** see positions `> p0+i` although they are already in the cache.
[A] `A:idxmeta:142-148,1356-1369` (per-row context lengths), index validity mask `A:ml5/sparse_mqa_triton.py:100`.
On rejection of speculative tokens, truncate the three caches back to the accepted length; no other
attention state has to be rolled back.

### 6.4 Prefill of `T` tokens

Identical to 6.3 with `p0 = 0` (or the cached-prefix length) and `n = T`: one GEMM for the projections,
append all rows, then per-token causal attention. For `p0 + T <= 2048` this is plain causal attention
(lower-triangular mask) and the q-side of the indexer can be skipped. Beyond 2048, tokens with
`L_i > 2048` each need their own score row and top-k; (A) does this in chunks to bound the
`[rows, keys]` logits matrix (`A:sai:843-1099`) — a memory-management detail, not semantics.

---

## 7. Per-token cost structure (one `*` layer, decode, `n = min(L, 2048)` attended keys)

Multiply-accumulate counts:

| step | MACs | note |
|---|---|---|
| q/k/v projection | 3072 x 4608 = 14.16 M | one GEMV on the same input |
| output projection | 4096 x 3072 = 12.58 M | |
| indexer key | 3072 x 128 = 0.39 M | always (needed by future tokens) |
| indexer query + weights | 3072 x 512 + 3072 x 4 = 1.59 M | only when `L > 2048` |
| indexer scoring | 512 x L | only when `L > 2048`; reads 132 (FP8) or 256 (BF16) bytes per key |
| top-2048 select | O(L) | only when `L > 2048` |
| Q.K^T | 16 x 256 x n = 4096 n | `[16,256] x [256,n]` — one small GEMM thanks to the shared key |
| P.V | 16 x n x 256 = 4096 n | `[16,n] x [n,256]` |

Total ~ `27.1 M + 8192 n` (+ `1.6 M + 512 L` beyond 2048). At `n = 2048` the attention part is 16.8 M,
i.e. the same order as the two projections; attention cost is **capped** at that value for any longer
context, and only the cheap 512-MAC/key scoring grows with `L`.
Memory traffic per token per layer in the dense regime: `n` rows of K and V = `n x 1024` bytes (BF16) or
`n x 528` (FP8): 2.1 MB vs 1.1 MB at `n=2048`, x 8 layers. The FP8 row format halves this bandwidth and
its power-of-two per-128 scales can be factored out of the dot products
(`(q0.k0)*sK0 + (q1.k1)*sK1`, `A:ml5/sparse_mqa_triton.py:195-197`), so int8/FP8-domain kernels are possible.

Across the 8 `*` layers these are ~8 x the above per token; the other 32 mixers are GDP (separate section).

## 8. Dense regime (ctx <= 2048) vs beyond — summary

| | `L <= 2048` | `L > 2048` |
|---|---|---|
| attended set | all positions `0..t` (standard causal MQA) | top-2048 by indexer score, self not guaranteed |
| indexer key `IK_t` | must still be computed and stored | computed and stored |
| indexer query/weights/scoring | no influence on the output; may be skipped | required |
| FP8 of indexer | irrelevant to output | affects which keys are selected |
| FP8 of K/V | affects values (section 5.1) | same |
| cost | `27.1 M + 8192 L` MACs / layer / token | `28.7 M + 16.8 M + 512 L` |

## 9. (A) vs (B) differences, and which matches the released checkpoint

| topic | (A) vLLM fork | (B) llama.cpp | reference for the checkpoint |
|---|---|---|---|
| K/V cache | FP8 e4m3 + pow2 scale per 128 by default (`fp8_ds_mla`) | generic cache type (F16 default), optional Hadamard rotation | (A); params.json `dsa.fp8_kv_cache=true` |
| indexer key cache | FP8 + pow2 scale per token | generic cache type | (A); `dsa.fp8_indexer=true` |
| indexer query | FP8, pow2 scale per (token, head), folded into weights | FP32 | (A) |
| dense shortcut | none (selection returns everything) | explicit when `n_kv <= 2048` | equivalent |
| linears `wq/wk/wv/wo/indexer.wq_b` | MXFP8 weights **and dynamic FP8 input activations** | weights rounded to the FP8 grid at conversion (`B:conv:131-141`), activations unquantised | (A); `qformat_act=fp8_e4m3`, `qdynamic_act=true` |
| `indexer.wk`, `indexer.weights_proj` | run in BF16; a BF16-stored weight is used as stored and any `qscale_weight` ignored, an FP8-stored weight would be dequantised with its scale (`A:ml5/model.py:988-1019`) | rounded to FP8 grid iff a `qscale_weight` exists | (A) — see Q7 |
| `dsa.sharing` | honoured (F/S/D) | ignored, every `*` has an indexer | same for Nano if all `*` are `full` |
| MTP head attention | sparse MQA with its own indexer (`A:ml5/mtp.py:141-147`) | dense attention (`B:nc:285,327`) | (A); identical while `L <= 2048` |

Everything else in this section (shapes, scale `1/16`, NoPE, LayerNorm placement, `1/sqrt(512)`,
ReLU-then-weighted-sum, top-2048, context length `t+1`) is [A+B].

---

## OPEN QUESTIONS

- **Q1 — actual `dsa.sharing` value.** params.json was not available locally (no `params.json` under the
  scratch refs), so the per-sublayer string of the *released* checkpoint could not be inspected. The fork's
  unit test constructs Nano with `full` exactly at the `*` sublayers {5,12,21,30,39,48,57,64} and `off`
  elsewhere (`tests/models/mistral/test_mistral_large5.py:250-273`) — strong but indirect evidence.
  Also note the type: (A) calls `.split(",")` on it (`A:cfg:618-622`), i.e. it expects a comma-separated
  **string** of 72 entries, not a JSON list. To verify at load: (a) those 8 entries are `full`,
  (b) each of those sublayers has all seven `attention.indexer.*` tensors of section 1.2 (plus
  `wq_b.qscale_weight`). If any `*` were `shared`, it has
  no indexer tensors and reuses the previous `*` layer's index list (section 4); if any `*` were `off`, the
  fork's behaviour is "reuse stale indices", not dense — treat as unsupported.
- **Q2 — index base of `layers.<i>`: RESOLVED** (verification pass). `<i>` is the sublayer index 0..71, and a
  fused `*E` pair stores its MoE tensors under the `*` index — pinned by the fork's unit test
  `tests/models/mistral/test_mistral_large5.py:175-180,306-328` and consistent with the Nano sample names
  (`layers.12.attention.indexer.wq_b` + `layers.12.router_biases`; `layers.1.ffn.ffn.w1` for a `-` sublayer).
  Both loaders map any sublayer of a block to that block, so they also tolerate tensors stored under the
  `E` index. Still worth a one-line header assertion: max `layers.<i>` index == 71.
- **Q3 — top-k tie-breaking and score precision.** The top-k backends (DeepGEMM/CuTe/radix kernels) are
  not specified for equal scores ("ties at the k-th score are taken in atomic order" for the fused prefill
  kernel, `vllm/model_executor/kernels/attention/dsa/fused_mqa_topk.py:75-76`), and for ML5 the logits are
  BF16 on SM100 and FP32 elsewhere (`vllm/model_executor/models/config.py:74-84,2122`, `A:topk:285-323`).
  Selection near the 2048th score is therefore not uniquely defined even within (A). Only matters for `L > 2048`.
- **Q4 — DeepGEMM kernel source.** The score formula in (A) is taken from the fork's test references
  (section 3.3), fork docstrings of sibling models using the same kernels, the scale-folding code, and (B)'s
  CPU op; the DeepGEMM source itself is not in the repo. Rounding inside it (a sibling CuTe kernel documents
  "stock DeepGEMM SM100" precision as rounding each head's `relu(q.k)` to BF16 before weighting and summing
  with BF16 FMAs, `vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/dsa/indexer.py:14-16,34-37`)
  is not confirmable for the path Nano takes. The same holds for the SM100 FlashMLA sparse-MQA attention
  kernels (section 2.3 caveat).
- **Q5 — FP8 cast rounding mode** (`.to(float8_e4m3)` in Triton): assumed round-to-nearest-even; not
  stated in the sources.
- **Q6 — how much the output depends on FP8 K/V.** The sources say the checkpoint was trained with an FP8
  KV cache but give no number for the degradation without it; (B) runs without. Needs an A/B measurement
  in our engine (switch in section 5.1).
- **Q7 — `qscale_weight` on BF16-target indexer tensors.** Whether the checkpoint ships
  `indexer.wk.qscale_weight` / `indexer.weights_proj.qscale_weight` is unknown. If present, (A) ignores
  them (weights used as stored) while (B) rounds the weight to the FP8 grid. Follow (A). Also unverified
  against the real header: the shapes of `qscale_weight`. Both loaders imply `[out, in/32]` FP32 powers of two
  — (B) expands the scale with `repeat_interleave(block_size_in, dim=1)` (`B:conv:95-100,134-140`), (A) views
  the weight as `[m, out/m, n, in/n]` against a `[m, n]` scale and asserts power-of-two values
  (`A:ml5/model.py:133-181`) — i.e. `[4096,96]`, `[256,96]`, `[256,96]`, `[3072,128]`, `[512,96]` for
  `wq, wk, wv, wo, indexer.wq_b`. [A+B for the layout rule; the concrete numbers are derived, check the header.]
- **Q8 — MXFP8 linear numerics** (dynamic activation quantisation granularity, rounding, accumulation
  dtype) for `wq/wk/wv/wo/indexer.wq_b` were not derived here; they determine `k_t`, `v_t`, `q_t` bit-wise
  and must come from the quantisation section. (B) omits activation quantisation altogether.
- **Q9 — LayerNorm compute precision.** (A)'s generic `LayerNorm` runs in the wider of input/parameter
  dtype (BF16 if both are BF16) for `q_input_norm`, while the fused key path computes `k_norm` in FP32
  and rounds to BF16 (`A:ml5/indexer.py:340-345`). FP32 everywhere is the safe superset; exact BF16
  reproduction of `q_input_norm` is not pinned down (and only matters for `L > 2048`).
- **Q10 — MTP draft cache dtype.** `mtp.dsa.fp8_kv_cache=false` is parsed (`A:cfg:927-928`) but, like the
  trunk flag, never read. In (A) a draft model inherits the target's `--kv-cache-dtype` unless the operator
  sets `speculative_config.kv_cache_dtype` (`vllm/config/speculative.py:433-441,516-519`), and the ML5 block
  packing sizes the draft's attention row with the target's page size (`A:ml5/indexer.py:467-489`) — so by
  default the draft layer also runs on `fp8_ds_mla` rows although its params say `fp8_kv_cache=false` [A, read
  from the generic speculative plumbing, not traced end-to-end for ML5]. Whether that is intended, and which
  one matches how the head was trained, is unresolved (belongs to the MTP section; it only affects draft
  acceptance rate, not trunk output).

---

## VERIFICATION LOG

Adversarial re-derivation pass (every equation re-read in the sources; (A) = vLLM fork, (B) = llama.cpp
`pr35025`). Files opened: (A) `sparse_mqa.py`, `sparse_mqa_fp8_cache.py`, `sparse_mqa_triton.py`, `indexer.py`,
`model.py`, `mtp.py`, `gdp.py` (positions only), `fp8_scales.py`, `sp_residual.py`, `wide_residual.py` (read
plumbing), `common/layer_pattern.py`, `common/layer_spec.py`, `transformers_utils/configs/mistral.py`,
`model_executor/layers/sparse_attn_indexer.py`, `indexer_topk.py`, `layers/attention/attention.py`,
`layers/layernorm.py`, `v1/attention/backends/mla/indexer.py`, `utils/deep_gemm.py`,
`models/kimi_k3/common/dsa_cache.py`, `model_executor/models/config.py`, `config/speculative.py`,
`kernels/attention/dsa/fused_mqa_topk.py`, and the fork's tests `tests/models/mistral/test_mistral_large5.py`,
`tests/models/mistral/test_fused_ops.py`, `tests/kernels/attention/test_fused_mqa_topk.py`;
(B) `src/models/nemochonk.cpp`, `conversion/nemochonk.py`, `ggml/src/ggml-cpu/ops.cpp` (lightning indexer,
norm), `ggml/include/ggml.h`, `src/llama-graph.cpp` (top-k mask, LLM_NORM), `src/llama-kv-cache.cpp` (`get_n_kv`),
`gguf-py/gguf/tensor_mapping.py`.

### Changed (real errors or unsupported statements)

1. **Indexer logits dtype (section 3.4)** — the section said logits are FP32 "by default". For ML5 the config
   hook selects BF16 logits on SM100 and FP32 elsewhere (`vllm/model_executor/models/config.py:74-84,2122`);
   with BF16 logits the head weights are cast to BF16 and the head reduction runs in BF16. Rewritten; Q3 updated.
   (Affects only the exact top-2048 set for `L > 2048`.)
2. **Indexer tensor count (Q1)** — "all nine `attention.indexer.*` tensors" was not supported by anything read:
   the modules define seven tensors (2 LayerNorms x {weight,bias}, `wq_b`, `wk`, `weights_proj`) plus
   `wq_b.qscale_weight`. Corrected in Q1 and stated explicitly in section 1.2.
3. **Q2 (index base of `layers.<i>`) was left open but is decidable from the sources** — the fork's unit test
   fixes sublayer indexing and that a `*E` pair stores MoE tensors under the `*` index. Moved into section 1.1
   as [A]; Q2 marked resolved.
4. **Q1 (`dsa.sharing`)** — added the fork's Nano test fixture (`full` at `*`, `off` elsewhere, 8 `F`) as
   evidence, tagged as fixture not as the released params.json; noted that (A) parses a comma-separated string.
5. **`indexer.wk` / `indexer.weights_proj` precision (section 9 table)** — "any `qscale_weight` ignored" was only
   half of the loader branch: an FP8-stored weight is dequantised with its scale, a BF16-stored one is used
   as-is (`A:ml5/model.py:988-1019`). Row reworded.
6. **`qscale_weight` shape (Q7)** — tag upgraded from [GUESS] to [A+B] for the layout rule `[out, in/32]`
   (both loaders implement it); the missing `wv` entry `[256,96]` was added to the list.
7. **Q10** — added what the generic speculative plumbing does (draft inherits the target cache dtype), tagged
   as not traced end-to-end.

### Added (missing pieces, no contradiction with the original text)

- Section 2.2: GDP mixers also discard `positions` (`A:ml5/gdp.py:1528-1534`) -> nothing in the text trunk
  consumes positions; position information is purely structural (causality + recurrent GDP state). The
  "where does position come from" paragraph stays [GUESS] as architectural inference.
- Section 2.3: exact form of the FP8-row kernel (two 128-groups, `bf16(p*sV)`), and the SM100 FlashMLA caveat.
- Section 3.3: executable references for the score formula from the fork's tests (strongest [A] evidence,
  since DeepGEMM is external).
- Section 3.4: physical struct-of-arrays layout of (A)'s indexer cache page (values then scales per block).
- Section 3.5: (B)'s `n_kv` is the padded cache-cell window, not `L`; sibling-kernel statement of the
  short-context bypass.
- Section 5: the config hook's "matching accuracy" comment; BF16 is a supported cache dtype of the backend.

### Confirmed against the code (no change)

- Shapes/orientation: `wq [4096,3072]`, `wk [256,3072]`, `wv [256,3072]`, `wo [3072,4096]`, PyTorch `[out,in]`,
  `y = W x`, no bias; merged `[wq;wk;wv]` split `[4096,256,256]` in that order; q viewed head-major
  `[16,256]`; one shared K head and one shared V head (backend rejects `num_kv_heads != 1`, head size != 256).
  (B) GGUF dims are the same shapes in ggml's reversed order.
- Indexer: 4 heads x 128; `wq_b [512,3072]`, `wk [128,3072]`, `weights_proj [4,3072]`; fused BF16 linear rows
  0..127 = `wk`, 128..131 = `weights_proj`; **query path = LayerNorm(x) -> wq_b; key and weight paths read x
  directly**; key = LayerNorm(wk x) with weight+bias; both LayerNorms mean-centred, biased variance, eps inside
  the sqrt, eps = `dsa.norm_eps` = 1e-6 in both implementations (the `1e-5` class default and the `norm_eps=1e-5`
  RMSNorm eps do not apply here).
- Score = `sum_g w'[g] * relu(iq[g] . IK_j)`, ReLU per head before the (signed, unconstrained) head weight,
  `w' = w / sqrt(128*4)`; identical in (A) (tests + scale-folding code) and (B) (`ops.cpp:13014-13024`).
- FP8 indexer: pow2 scale rounded **up** (`(bits + 0x7FFFFF) & 0x7F800000`), `amax/448`, clamp to +-448, one
  scale per 128 (per token for keys, per (token, head) for queries), LayerNorm output rounded to BF16 before
  quantisation, query scale folded into the head weight; amax floors resolve to **0.0** for Nano (config remap
  writes `0.0` when the key is absent, overriding the `1e-10` module default).
- Top-k: candidates are positions `0 .. t` (the token's own key is written before scoring in both
  implementations), `L_t = t+1` (prefill `start_pos + 1 + offset`, multi-token decode `seq_len - n + j + 1`);
  `L <= 2048` -> all candidates (dense causal attention); no forced inclusion of the current token beyond that.
- `dsa.sharing`: per-sublayer comma string -> per-block `F/S/D`; `shared` reuses the index list of the closest
  preceding indexer through the single trunk-wide `topk_indices_buffer`; K/V caches are never shared; (B)
  ignores sharing.
- Attention: scale `256^-0.5 = 0.0625`; cache written before attending (self included); no positional term,
  no q/k norm, no bias, no soft-cap/ALiBi/window/sink; output head-major `[4096]` -> `wo`.
- FP8 K/V row: 528 bytes `[K 256 | V 256 | sK0 sK1 sV0 sV1 fp32]`, one pow2 scale per 128 values, same
  round-up rule, `scale_floor = 0.0`; main-attention query not quantised; default cache dtype for ML5 is
  `fp8_ds_mla` irrespective of the parsed `dsa_fp8_kv_cache` flag (which no code reads).
- Sizes: 660 B/token/layer FP8 (528 + 132), 1280 B BF16, x 8 layers; MAC counts and the `*` sublayer indices
  {5,12,21,30,39,48,57,64} / block indices {3,7,12,17,22,27,32,36} recomputed.
- All path:line citations in sections 1-7 were opened; the ones that were off by a line or two were left as
  they point at the right statement.

### Not verifiable from the sources (kept as open questions)

DeepGEMM logits kernel and SM100 FlashMLA sparse-MQA kernel internals (external binaries); FP8 cast rounding
mode in Triton; top-k tie-breaking; the released params.json `dsa.sharing` string; whether the checkpoint ships
`qscale_weight` for `indexer.wk` / `indexer.weights_proj`; magnitude of the FP8-vs-unquantised K/V difference.
