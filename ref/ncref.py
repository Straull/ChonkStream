#!/usr/bin/env python3
"""ncref.py - golden numpy reference of Mistral 5 Nano (NemoChonk) and of the tiny synthetic checkpoint.

This file is the ORACLE the engine is validated against. It implements docs/spec/01..06 literally, in numpy
float32, with the numerics of docs/DESIGN.md section 3:

  * activations, residual streams, GDP state, K/V and indexer-key caches: fp32, never rounded to BF16, never
    FP8-quantised (no dynamic activation quantisation, no FP8 KV cache, no FP8 indexer) - this is the DEFAULT;
  * optional FP8 cache mode (`--kv fp8`, Model(..., kv="fp8"); spec 04 sections 3.4 and 5): K, V and the indexer key
    of every token are quantised and dequantised at cache write (E4M3 codes x one power-of-two scale per group of 128
    values of K and of V, one scale per indexer key); everything that reads the caches afterwards - the dense and the
    sparse attention, the indexer scores, a token attending to itself - sees the dequantised values. `--iq fp8`
    (Model(..., iq="fp8")) additionally quantises the transient indexer QUERY, one scale per (token, head); it only
    changes which positions are selected in the sparse regime;
  * weights decoded exactly: raw BF16 values; W_eff = s * RNE_E4M3(clamp(W / s, +-448)) for the linears that have a
    `qscale_weight` companion; MXFP4 codes x E8M0 scales for the routed experts.

The normative definition is the INCREMENTAL per-token form (spec 02 section 7, 03 section 4, 04 section 6, 05
section 6). The code below is written per token; `Model.forward` only chooses the loop order:

  block-wise (default): for block: load weights; for token: step      -> every block's weights are loaded once
  token-wise          : for token: for block: step                    -> the literal incremental order

Both orders call the same per-token functions with the same inputs and therefore give bit-identical results
(checked by --selftest).

Choices made where the spec leaves freedom (the engine must make the same ones to match bit-for-bit decisions):
  * router top-k ties            -> lowest expert index wins (spec 05 section 4.2, reference CUDA kernel)
  * sparse-attention top-k ties  -> lowest position wins (unspecified in the references, spec 04 Q3)
  * attended positions are summed in ascending position order
  * a `*` block whose dsa.sharing entry is not "full" is refused (Nano has "full" on every `*`)

usage:
  python ncref.py <ckpt_dir> --ids 5,17,300 --out dump.npz [--params params.json] [--max-blocks N] [--gen N]
                  [--mtp K] [--tokenwise] [--lite] [--quiet] [--kv fp32|fp8] [--iq fp32|fp8]
      --lite: for long prompts - no per-block intermediates, logits of the last prompt row (+ generated rows) only.
              The full dump needs about 6 MB per token on the real model (12 MB while it is assembled).
  python ncref.py --selftest
"""
import argparse
import glob
import json
import os
import struct
import sys
import time
from types import SimpleNamespace

import numpy as np

F32 = np.float32


class Fatal(Exception):
    pass


def die(msg):
    raise Fatal(msg)


# =====================================================================================================================
# 1. Number formats (spec 01 sections 4, 5; mirrors src/common/base.h)
# =====================================================================================================================

def bf16_to_f32(u16):
    """bfloat16 bit patterns (uint16) -> float32. bf16 = upper 16 bits of an IEEE float32 (exact)."""
    u = np.asarray(u16).astype(np.uint32)
    u <<= 16
    return u.view(np.float32)


def f32_to_bf16(x):
    """float32 -> bfloat16 bit patterns (uint16), round-to-nearest-even (same as base.h f32_to_bf16; no NaN care)."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    u = u + 0x7FFF + ((u >> 16) & 1)
    return (u >> 16).astype(np.uint16)


def e4m3_decode(b):
    """FP8 E4M3 (torch float8_e4m3fn) byte -> float32.  byte = s eeee mmm.
    E == 0: (-1)^s * m * 2^-9 ; else (-1)^s * (8 + m) * 2^(E - 10) ; 0x7F and 0xFF are NaN."""
    b = np.asarray(b, dtype=np.uint8)
    s = b >> 7
    e = ((b >> 3) & 15).astype(np.int32)
    m = (b & 7).astype(np.float32)
    v = np.where(e == 0, m * F32(1.0 / 512.0), np.ldexp(F32(8.0) + m, e - 10)).astype(np.float32)
    v = np.where((b & 0x7F) == 0x7F, F32(np.nan), v)
    return np.where(s == 1, -v, v).astype(np.float32)


def e4m3_encode(x):
    """float32 -> FP8 E4M3 byte: round-to-nearest-even, saturating at +-448 (0x7E / 0xFE); NaN -> 0x7F.

    Subnormal range |x| < 2^-6: code = rint(|x| * 512) (0..8; 8 is the first normal, 0x08).
    Normal range: |x| = mant * 2^ex with mant in [0.5, 1) (frexp); code = (ex + 6) * 8 + rint(mant * 16) - 8.
    A mantissa that rounds up to 2.0 carries into the exponent field by plain integer addition.
    All scalings are by powers of two, hence exact; np.rint rounds half to even."""
    x = np.asarray(x, dtype=np.float32)
    a = np.abs(x)
    with np.errstate(invalid="ignore"):
        mant, ex = np.frexp(a)
        sub = np.rint(a * F32(512.0))
        nor = (ex.astype(np.float32) + F32(6.0)) * F32(8.0) + np.rint(mant * F32(16.0)) - F32(8.0)
        code = np.where(a < F32(0.015625), sub, nor)
        code = np.where(a >= F32(448.0), F32(126.0), code)
        isnan = np.isnan(x)
        code = np.where(isnan, F32(127.0), code)
        code = code.astype(np.uint8)
    sign = np.where(isnan, 0, np.signbit(x)).astype(np.uint8) << 7
    return (code | sign).astype(np.uint8)


E4M3_LUT = e4m3_decode(np.arange(256, dtype=np.uint8))          # value of every code (NaN at 0x7F, 0xFF)


def e8m0_decode(b):
    """E8M0 scale byte -> 2^(b - 127) as float32 (b = 0 gives the fp32 subnormal 2^-127). 255 is NaN in E8M0."""
    b = np.asarray(b, dtype=np.uint8)
    return np.ldexp(F32(1.0), b.astype(np.int32) - 127).astype(np.float32)


def check_pow2_scales(s, what):
    """FP32 MXFP8 scales must be positive normal powers of two (spec 01 section 5.1)."""
    bits = np.ascontiguousarray(s, dtype=np.float32).view(np.uint32)
    ex = (bits >> 23) & 0xFF
    if np.any(bits & np.uint32(0x807FFFFF)) or np.any(ex == 0) or np.any(ex == 255):
        die(f"{what}: qscale_weight is not a positive power of two everywhere")


def fp8_weight(w, s, what="weight", inplace=False):
    """MXFP8 effective weight (spec 01 section 5.2):  W_eff[i, j] = s[i, j // 32] * RNE_E4M3(clamp(W[i, j] / s, +-448)).
    w: [out, in] float32 (the BF16 values), s: [out, in / 32] float32 powers of two. inplace overwrites w."""
    if w.ndim != 2 or s.shape != (w.shape[0], w.shape[1] // 32) or w.shape[1] % 32:
        die(f"{what}: scale shape {s.shape} does not match weight shape {w.shape} with 1x32 blocks")
    check_pow2_scales(s, what)
    out = w if inplace else np.empty_like(w)
    rows = max(1, (1 << 21) // max(1, w.shape[1]))               # ~2M elements per chunk: bounded temporaries
    for r0 in range(0, w.shape[0], rows):
        r1 = min(w.shape[0], r0 + rows)
        sc = np.repeat(s[r0:r1], 32, axis=1)
        x = np.clip(w[r0:r1] / sc, F32(-448.0), F32(448.0))
        out[r0:r1] = E4M3_LUT[e4m3_encode(x)] * sc
    return out


MXFP4_LUT = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
                     dtype=np.float32)                            # E2M1 code -> value (bit 3 = sign)


def mxfp4_decode(codes, scales, what="expert"):
    """Packed MXFP4 -> float32 matrix (spec 01 section 4.5).
    codes: uint8 [out, in / 2] (element with EVEN column index in the LOW nibble), scales: uint8 [out, in / 32]
    (E8M0, one per 32 consecutive INPUT columns of a row).  W[i, j] = E2M1[code(i, j)] * 2^(scale[i, j >> 5] - 127)."""
    codes = np.asarray(codes, dtype=np.uint8)
    scales = np.asarray(scales, dtype=np.uint8)
    out, half = codes.shape
    if scales.shape != (out, half // 16) or half % 16:
        die(f"{what}: MXFP4 scale shape {scales.shape} does not match code shape {codes.shape}")
    if np.any(scales == 255):
        die(f"{what}: E8M0 scale byte 255 (NaN)")
    nib = np.empty((out, half * 2), dtype=np.uint8)
    nib[:, 0::2] = codes & 0x0F
    nib[:, 1::2] = codes >> 4
    return MXFP4_LUT[nib] * np.repeat(e8m0_decode(scales), 32, axis=1)


# =====================================================================================================================
# 2. Safetensors checkpoint reader (spec 01 section 0) - lazy, np.memmap per tensor / per row range
# =====================================================================================================================

_DT = {"BF16": ("<u2", 2), "F32": ("<f4", 4), "U8": ("u1", 1)}


class Ckpt:
    """name -> (shard, dtype, shape, absolute file offset, nbytes); tensor data is only touched through np.memmap
    views of exactly the requested byte range (a whole shard is never read)."""

    def __init__(self, d):
        self.dir = d
        shards = None
        self.weight_map = None
        idx = os.path.join(d, "consolidated.safetensors.index.json")
        if os.path.exists(idx):
            with open(idx, "r", encoding="utf-8") as f:
                self.weight_map = json.load(f).get("weight_map")
            if self.weight_map:
                shards = sorted(set(self.weight_map.values()))
        if shards is None:
            shards = sorted(os.path.basename(p) for p in glob.glob(os.path.join(d, "consolidated*.safetensors")))
        if not shards:
            shards = sorted(os.path.basename(p) for p in glob.glob(os.path.join(d, "*.safetensors")))
        if not shards:
            die(f"no safetensors shard in {d}")
        self.shards = []
        self.t = {}
        root = os.path.abspath(d)
        for si, sh in enumerate(shards):
            p = os.path.abspath(os.path.join(d, sh))
            if os.path.commonpath([root, p]) != root:
                die(f"shard path {sh} is outside the checkpoint directory")
            self.shards.append(p)
            size = os.path.getsize(p)
            with open(p, "rb") as f:
                (n,) = struct.unpack("<Q", f.read(8))
                if n > size - 8:
                    die(f"{sh}: bad header length {n}")
                hdr = json.loads(f.read(n))
            base = 8 + n
            for name, v in hdr.items():
                if name == "__metadata__":
                    continue
                if name in self.t:
                    die(f"tensor {name} appears in two shards")
                dt, shape = v["dtype"], tuple(int(x) for x in v["shape"])
                b, e = v["data_offsets"]
                if dt in _DT and e - b != int(np.prod(shape, dtype=np.int64)) * _DT[dt][1]:
                    die(f"{name}: byte size {e - b} does not match dtype {dt} shape {shape}")
                if base + e > size:
                    die(f"{name}: data range ends beyond the end of {sh}")
                self.t[name] = (si, dt, shape, base + b, e - b)
        if self.weight_map:
            for name, sh in self.weight_map.items():
                if name not in self.t:
                    die(f"index.json lists {name} but no shard header contains it")
                if os.path.basename(self.shards[self.t[name][0]]) != os.path.basename(sh):
                    die(f"index.json places {name} in {sh} but it is in another shard")

    def has(self, name):
        return name in self.t

    def info(self, name):
        if name not in self.t:
            die(f"tensor {name} is missing from the checkpoint")
        return self.t[name]

    def shape(self, name):
        return self.info(name)[2]

    def dtype(self, name):
        return self.info(name)[1]

    def raw(self, name, r0=None, r1=None):
        """np.memmap view of the tensor (or of rows [r0, r1) of it) in its stored dtype (BF16 as uint16)."""
        si, dt, shape, off, _ = self.info(name)
        if dt not in _DT:
            die(f"{name}: unsupported dtype {dt}")
        npdt, isz = _DT[dt]
        if r0 is not None:
            row = int(np.prod(shape[1:], dtype=np.int64))
            if not (0 <= r0 < r1 <= shape[0]):
                die(f"{name}: row range [{r0}, {r1}) out of bounds")
            off += r0 * row * isz
            shape = (r1 - r0,) + shape[1:]
        return np.memmap(self.shards[si], dtype=npdt, mode="r", offset=off, shape=shape)

    def f32(self, name, r0=None, r1=None):
        """Tensor (or a row range) as a float32 array: BF16 widened exactly, F32 copied."""
        dt = self.dtype(name)
        mm = self.raw(name, r0, r1)
        if dt == "BF16":
            out = bf16_to_f32(mm)
        elif dt == "F32":
            out = np.array(mm, dtype=np.float32)
        else:
            die(f"{name}: dtype {dt} cannot be read as float")
        del mm
        return out

    def u8(self, name):
        if self.dtype(name) != "U8":
            die(f"{name}: expected U8, found {self.dtype(name)}")
        mm = self.raw(name)
        out = np.array(mm, dtype=np.uint8)
        del mm
        return out


# =====================================================================================================================
# 3. Configuration (spec 01 section 1, spec 02 section 1)
# =====================================================================================================================

def parse_pattern(pattern):
    """72-symbol pattern -> blocks. A block is [M*][-E]? ; the slot index is the position in the string."""
    blocks = []
    for slot, ch in enumerate(pattern):
        if ch in "M*":
            blocks.append(SimpleNamespace(mixer=ch, ffn=None, mixer_slot=slot, ffn_slot=-1,
                                          gdp_ord=-1, att_ord=-1, moe_ord=-1))
        elif ch in "-E":
            if not blocks or blocks[-1].ffn is not None:
                die(f"hybrid_layer_pattern: FFN symbol '{ch}' at slot {slot} has no free mixer before it")
            blocks[-1].ffn = ch
            blocks[-1].ffn_slot = slot
        else:
            die(f"hybrid_layer_pattern: unknown symbol '{ch}'")
    g = a = m = 0
    for b in blocks:
        if b.mixer == "M":
            b.gdp_ord, g = g, g + 1
        else:
            b.att_ord, a = a, a + 1
        if b.ffn == "E":
            b.moe_ord, m = m, m + 1
    return blocks


def _sharing_modes(sharing, pattern):
    """dsa.sharing -> one mode per pattern symbol (spec 01 section 1.3). None -> full at '*', off elsewhere."""
    if sharing is None:
        return ["full" if ch == "*" else "off" for ch in pattern]
    modes = sharing.split(",") if isinstance(sharing, str) else list(sharing)
    modes = [m.strip() for m in modes]
    n = len(pattern)
    if len(modes) == n:
        return modes
    if len(modes) == 1:
        return modes * n
    if n % len(modes) == 0:
        return modes * (n // len(modes))
    die(f"dsa.sharing has {len(modes)} entries, cannot be expanded to {n} sublayers")


def make_config(p):
    def need(cond, msg):
        if not cond:
            die("params.json: " + msg)

    c = SimpleNamespace()
    c.dim = int(p["dim"])
    c.vocab = int(p["vocab_size"])
    c.norm_eps = F32(p["norm_eps"])
    c.pattern = p["hybrid_layer_pattern"]
    need(len(c.pattern) == int(p["n_layers"]), "len(hybrid_layer_pattern) != n_layers")
    need(p.get("layer_naming_convention") == "megatron", "layer_naming_convention must be megatron")
    need(p.get("ffn_type") == "squared_relu", "ffn_type must be squared_relu")
    need(p.get("nope") == "nope", "nope must be 'nope'")
    need(not p.get("tied_embeddings", False), "tied_embeddings is not supported")
    need(p.get("softmax_tanh_gating") is None, "logit soft cap (softmax_tanh_gating) is not supported")
    c.blocks = parse_pattern(c.pattern)
    c.n_slots = len(c.pattern)
    c.n_blocks = len(c.blocks)
    c.act_clamp = F32(p.get("squared_relu_tanh_clamp_scale", 16.0))
    c.ffn_hidden = int(p["hidden_dim"])

    wr = p["residual"]["wide_residual"]
    c.n_streams = int(wr["num_residuals"])
    c.max_forget = F32(wr["retention"]["max_forget"])

    g = p["gdp"]
    need(g["n_qk_heads"] == g["n_v_heads"], "gdp.n_v_heads must equal gdp.n_qk_heads")
    need(g.get("output_gate") == "mamba2", "gdp.output_gate must be mamba2")
    need(g["decay"].get("activation") == "softplus", "gdp.decay.activation must be softplus")
    c.gdp_heads, c.gdp_dk, c.gdp_dv = int(g["n_qk_heads"]), int(g["qk_head_dim"]), int(g["v_head_dim"])
    c.gdp_r, c.gdp_conv = int(g["num_householder"]), int(g["conv_kernel_size"])
    lb = g["decay"].get("lower_bound")
    c.gdp_decay_lb = None if lb is None else F32(lb)

    c.att_heads, c.att_head_dim = int(p["n_heads"]), int(p["head_dim"])
    need(int(p["n_kv_heads"]) == 1, "n_kv_heads must be 1 (MQA)")
    d = p["dsa"]
    c.idx_heads, c.idx_dim, c.idx_topk = int(d["n_heads"]), int(d["head_dim"]), int(d["topk"])
    c.idx_eps = F32(d["norm_eps"])
    modes = _sharing_modes(d.get("sharing"), c.pattern)
    for b in c.blocks:
        if b.mixer == "*" and modes[b.mixer_slot] != "full":
            die(f"dsa.sharing: mode '{modes[b.mixer_slot]}' at '*' slot {b.mixer_slot} is not supported (only 'full')")

    m = p["moe"]
    need(m.get("shortcut_moe_pos1") is True, "moe.shortcut_moe_pos1 must be true")
    need(m.get("expert_latent_rms_norm") is True, "moe.expert_latent_rms_norm must be true")
    need(m.get("renorm_strategy") == "NORMALIZED_SIGMOID", "moe.renorm_strategy must be NORMALIZED_SIGMOID")
    need(m.get("use_load_balancing_bias") is True, "moe.use_load_balancing_bias must be true")
    need(int(m.get("num_expert_groups", 1)) == 1, "moe.num_expert_groups must be 1")
    c.n_experts, c.top_k = int(m["num_experts"]), int(m["num_experts_per_tok"])
    c.latent, c.exp_hidden = int(m["expert_latent_dim"]), int(m["expert_hidden_dim"])
    c.shared_hidden = c.exp_hidden * int(m["num_shared_experts"])
    need(int(m["num_shared_experts"]) >= 1, "moe.num_shared_experts must be >= 1")
    c.routed_scale = F32(m["routed_scale"])
    space = m.get("router_bias_space", "score")
    need(space in ("score", "logit"), "moe.router_bias_space must be score or logit")
    c.bias_in_score_space = space == "score"
    need(1 <= c.top_k <= c.n_experts, "moe.num_experts_per_tok out of range")

    q = p.get("quantization", {})
    need(int(q.get("block_size_in", 32)) == 32 and int(q.get("block_size_out", 1)) == 1,
         "quantization block size must be 1x32")

    c.has_mtp = "mtp" in p and p["mtp"] is not None
    if c.has_mtp:
        mt = p["mtp"]
        need(int(mt.get("n_layers", 1)) == 1, "mtp.n_layers must be 1")
        need(mt.get("is_moe") is True and mt.get("shortcut_moe") is True, "mtp must be a shortcut MoE block")
        need(mt.get("norm_strategy") == "megatron", "mtp.norm_strategy must be megatron")
        md = mt["dsa"]
        need(md.get("sharing") is None, "mtp.dsa.sharing must be null")
        need(int(md["n_heads"]) == c.idx_heads and int(md["head_dim"]) == c.idx_dim,
             "mtp.dsa indexer shape differs from the trunk's")
        c.mtp_topk = int(md["topk"])
        c.mtp_idx_eps = F32(md["norm_eps"])
    return c


# =====================================================================================================================
# 4. Elementary functions - all float32, formulas of src/common/base.h
# =====================================================================================================================

def sigmoid(x):
    with np.errstate(over="ignore"):
        return (F32(1.0) / (F32(1.0) + np.exp(-x))).astype(np.float32)


def silu(x):
    with np.errstate(over="ignore"):
        return (x / (F32(1.0) + np.exp(-x))).astype(np.float32)


def softplus(x):
    with np.errstate(over="ignore"):
        return np.where(x > F32(20.0), x, np.log1p(np.exp(np.minimum(x, F32(20.0))))).astype(np.float32)


def act(a, clamp):
    """clamped_relu2: relu(clamp * tanh(a / clamp))^2  (tanh soft-clamp, then ReLU, then square)."""
    c = clamp * np.tanh(a / clamp)
    return np.where(a > 0, c * c, F32(0.0)).astype(np.float32)


def rmsnorm(x, g, eps):
    """y = x * (mean(x^2) + eps)^-1/2 * g   (no mean subtraction, no bias; eps inside the root)."""
    var = np.mean(x * x, dtype=np.float32)
    k = F32(1.0) / np.sqrt(var + eps)
    return (x * k) * g


def layernorm(x, w, b, eps):
    """True LayerNorm: (x - mean) * (biased var + eps)^-1/2 * w + b."""
    d = x - np.mean(x, dtype=np.float32)
    var = np.mean(d * d, dtype=np.float32)
    return (d * (F32(1.0) / np.sqrt(var + eps))) * w + b


def read_mix(S, r):
    """Wide-residual read mix: sum_s r[s] * S[s], accumulated in stream order (spec 02 section 2.2)."""
    m = r[0] * S[0]
    for s in range(1, S.shape[0]):
        m = m + r[s] * S[s]
    return m


def stream_write(S, w, rho, u):
    """S[s] <- rho[s] * S[s] + w[s] * u   (in place; spec 02 section 2.3)."""
    for s in range(S.shape[0]):
        S[s] = rho[s] * S[s] + w[s] * u


# =====================================================================================================================
# 5. GDP mixer (spec 03 section 4)
# =====================================================================================================================

class GdpState:
    def __init__(self, c):
        ch = c.gdp_heads * (c.gdp_dk + c.gdp_r * (c.gdp_dk + c.gdp_dv))
        self.S = np.zeros((c.gdp_heads, c.gdp_dv, c.gdp_dk), dtype=np.float32)     # [H][dv][dk]
        self.hist = np.zeros((ch, c.gdp_conv - 1), dtype=np.float32)              # raw conv inputs, oldest first


def gdp_recur_literal(S, alpha, beta, kn, v, qn, scale):
    """Spec 03 section 4.5 for one head, in place on S [dv, dk]: decay once, R delta-rule updates, then read."""
    S *= alpha
    for u in range(kn.shape[0]):
        e = beta[u] * (v[u] - S @ kn[u])
        S += np.outer(e, kn[u])
    return (S @ qn) * scale


def gdp_recur_rewrite(S, alpha, beta, kn, v, qn, scale):
    """Spec 03 section 5 (one read pass, one rank-R write pass), generalised to any R. Returns (o, S_new)."""
    R = kn.shape[0]
    G = np.concatenate([kn, qn[None, :]], axis=0)                 # [R + 1, dk]
    P = S @ G.T                                                   # [dv, R + 1] : single read of S_prev
    e = []
    for u in range(R):
        acc = v[u] - alpha * P[:, u]
        for j in range(u):
            acc = acc - (kn[j] @ kn[u]) * e[j]
        e.append(beta[u] * acc)
    o = alpha * P[:, R]
    for u in range(R):
        o = o + (kn[u] @ qn) * e[u]
    S_new = alpha * S
    for u in range(R):
        S_new = S_new + np.outer(e[u], kn[u])
    return o * scale, S_new


def gdp_step(G, st, x, c):
    """One token through a GDP mixer. x: normed mixer input [dim]. Returns (out [dim], y = input of wo)."""
    H, dk, dv, R = c.gdp_heads, c.gdp_dk, c.gdp_dv, c.gdp_r
    qd, kd = H * dk, H * R * dk
    # 4.1 projections (q | k | v go through the conv; gate, decay, beta do not)
    m_raw = np.concatenate([G.wq @ x, G.wk @ x, G.wv @ x])
    gate = G.wg @ x
    d = G.wd @ x
    b = G.wb @ x
    # 4.2 causal depthwise conv, tap W-1 multiplies the current token; SiLU; history keeps the RAW inputs
    h, w = st.hist, G.conv
    nt = w.shape[1]
    if nt > 1:
        a = h[:, 0] * w[:, 0]
        for i in range(1, nt - 1):
            a = a + h[:, i] * w[:, i]
        a = a + m_raw * w[:, nt - 1]
    else:
        a = m_raw * w[:, 0]
    m = silu(a)
    st.hist = np.concatenate([h[:, 1:], m_raw[:, None]], axis=1)
    q = m[:qd].reshape(H, dk)
    k = m[qd:qd + kd].reshape(H, R, dk)
    v = m[qd + kd:].reshape(H, R, dv)
    # 4.3 gates
    g = G.negA * softplus(d + G.dt_bias)
    if c.gdp_decay_lb is not None:
        g = np.maximum(g, c.gdp_decay_lb)
    alpha = np.exp(g)
    beta = sigmoid(b).reshape(H, R)
    # 4.4 L2 normalisation of q and of each key (eps inside the root, on the sum of squares)
    qn = q / np.sqrt(np.sum(q * q, axis=1, keepdims=True, dtype=np.float32) + F32(1e-6))
    kn = k / np.sqrt(np.sum(k * k, axis=2, keepdims=True, dtype=np.float32) + F32(1e-6))
    # 4.5 state recurrence per head
    scale = F32(dk ** -0.5)
    o = np.empty((H, dv), dtype=np.float32)
    for hh in range(H):
        o[hh] = gdp_recur_literal(st.S[hh], alpha[hh], beta[hh], kn[hh], v[hh], qn[hh], scale)
    # 4.6 output gate first, then per-head RMS norm (group = dv) with gain
    z = (o.reshape(-1) * silu(gate)).reshape(H, dv)
    r = F32(1.0) / np.sqrt(np.mean(z * z, axis=1, keepdims=True, dtype=np.float32) + c.norm_eps)
    y = (z * r).reshape(-1) * G.onorm
    # 4.7 output projection
    return G.wo @ y, y


# =====================================================================================================================
# 6. Sparse MQA attention with the DSA indexer (spec 04 section 6)
# =====================================================================================================================

FP8_GROUP = 128                 # values per power-of-two scale in a K / V cache row (spec 04 section 5)


def fp8_pow2_scale(amax):
    """Scale of an FP8 cache group from its absolute maximum (spec 04 section 3.4 `pow2_scale`, amax floor 0), fp32:
    s = amax / 448, rounded UP to a power of two by (bits(s) + 0x007FFFFF) & 0x7F800000 (exact powers of two are
    unchanged; a subnormal s > 0 gives 2^-126; s == 0 gives 0). Returns (scale, inv) with inv = 1 / scale, or 0
    where scale == 0 (the whole group then quantises to zeros)."""
    amax = np.asarray(amax, dtype=np.float32)
    s = np.atleast_1d(amax / F32(448.0)).astype(np.float32)       # fp32 quotient
    bits = (s.view(np.uint32).astype(np.uint64) + 0x007FFFFF) & 0x7F800000
    scale = bits.astype(np.uint32).view(np.float32)
    with np.errstate(divide="ignore"):
        inv = np.where(scale == F32(0.0), F32(0.0), F32(1.0) / scale).astype(np.float32)
    return scale.reshape(amax.shape), inv.reshape(amax.shape)


def fp8_cache_quant(x, group=None):
    """Quantise the vector x for an FP8 cache: consecutive groups of `group` values (the last one may be shorter;
    None = one group = the whole vector), each with its own power-of-two scale:
        code = RNE_E4M3(clamp(x * inv, -448, 448)).
    Returns (codes uint8 [n], scales float32 [number of groups])."""
    x = np.ascontiguousarray(x, dtype=np.float32).reshape(-1)
    n = x.size
    g = n if group is None else int(group)
    codes = np.empty(n, dtype=np.uint8)
    scales = np.empty((n + g - 1) // g, dtype=np.float32)
    for i, d0 in enumerate(range(0, n, g)):
        part = x[d0:d0 + g]
        scale, inv = fp8_pow2_scale(np.max(np.abs(part)))
        with np.errstate(over="ignore", invalid="ignore"):
            y = np.clip(part * inv, F32(-448.0), F32(448.0)).astype(np.float32)
        codes[d0:d0 + g] = e4m3_encode(y)
        scales[i] = scale
    return codes, scales


def fp8_cache_dequant(codes, scales, group=None):
    """Value of an FP8 cache row: E4M3 value x the scale of its group, exact in fp32 (a power-of-two product)."""
    codes = np.asarray(codes, dtype=np.uint8).reshape(-1)
    g = codes.size if group is None else int(group)
    sc = np.repeat(np.asarray(scales, dtype=np.float32), g)[:codes.size]
    return (E4M3_LUT[codes] * sc).astype(np.float32)


def fp8_cache_row(x, group=None):
    """What an FP8 cache holds for the vector x: dequantise(quantise(x)), float32."""
    codes, scales = fp8_cache_quant(x, group)
    return fp8_cache_dequant(codes, scales, group)


class AttState:
    """Caches of one attention layer: K, V [n, head_dim] and the k_norm'ed indexer keys IK [n, idx_dim], as fp32
    values. In the FP8 cache mode the rows appended are already the dequantised FP8 values (att_step)."""

    def __init__(self, c):
        self.n = 0
        self.K = np.zeros((16, c.att_head_dim), dtype=np.float32)
        self.V = np.zeros((16, c.att_head_dim), dtype=np.float32)
        self.IK = np.zeros((16, c.idx_dim), dtype=np.float32)

    def append(self, k, v, ik):
        if self.n == self.K.shape[0]:
            for name in ("K", "V", "IK"):
                a = getattr(self, name)
                setattr(self, name, np.concatenate([a, np.zeros_like(a)], axis=0))
        self.K[self.n], self.V[self.n], self.IK[self.n] = k, v, ik
        self.n += 1


def att_step(A, st, x, pos, c, topk, idx_eps, kv="fp32", iq_mode="fp32"):
    """One token at position pos (== number of cached rows). Returns (out [dim], o = input of wo, selection or None).
    kv = "fp8": K, V (groups of 128 values) and the indexer key (one group) go through the FP8 cache quantisation
    before they are stored; the token then attends to / is scored against its own QUANTISED row like any other.
    iq_mode = "fp8": the indexer query of each head is replaced by its FP8 value (one scale per head)."""
    if pos != st.n:
        die(f"attention: token position {pos} but the cache holds {st.n} rows")
    Hh, hd, Hi, Di = c.att_heads, c.att_head_dim, c.idx_heads, c.idx_dim
    q = (A.wq @ x).reshape(Hh, hd)
    k = A.wk @ x
    v = A.wv @ x
    ik = layernorm(A.iwk @ x, A.kn_w, A.kn_b, idx_eps)            # indexer key: always computed and stored
    if kv == "fp8":                                               # spec 04 sections 5 (K, V) and 3.4 (indexer key)
        k, v, ik = fp8_cache_row(k, FP8_GROUP), fp8_cache_row(v, FP8_GROUP), fp8_cache_row(ik)
    st.append(k, v, ik)                                           # the token is part of its own context
    L = pos + 1
    sel = None
    if L > topk:                                                  # sparse regime (spec 04 sections 3.2 - 3.5)
        iq = (A.iwq @ layernorm(x, A.qn_w, A.qn_b, idx_eps)).reshape(Hi, Di)
        if iq_mode == "fp8":                                      # spec 04 section 3.4: one scale per (token, head)
            iq = np.stack([fp8_cache_row(iq[g]) for g in range(Hi)])
        wp = (A.iww @ x) * F32((Di * Hi) ** -0.5)
        IK = st.IK[:L]
        score = np.zeros(L, dtype=np.float32)
        for g in range(Hi):                                       # ReLU per head on the dot product, then the weight
            score = score + wp[g] * np.maximum(IK @ iq[g], F32(0.0))
        key = np.where(np.isnan(score), F32(-np.inf), score)
        sel = np.sort(np.argsort(-key, kind="stable")[:topk])     # top-k, ties -> lower position; ascending order
        Ks, Vs = st.K[sel], st.V[sel]
    else:                                                         # dense regime: plain causal attention
        Ks, Vs = st.K[:L], st.V[:L]
    a = (q @ Ks.T) * F32(hd ** -0.5)                              # [heads, n] ; no positional term (NoPE)
    a = a - np.max(a, axis=1, keepdims=True)
    p = np.exp(a)
    p = p / np.sum(p, axis=1, keepdims=True, dtype=np.float32)
    o = (p @ Vs).reshape(-1)                                      # head-major [heads * head_dim]
    return A.wo @ o, o, sel


# =====================================================================================================================
# 7. Latent MoE (spec 05 sections 4 - 6)
# =====================================================================================================================

def route(logits, bias, k, routed_scale, score_space=True):
    """Selection + mixing weights. Returns (ids [k] in descending key order, w [k]).
    key = sigmoid(logit) + bias (score space); NaN -> +inf; ties -> lower expert index; the bias never enters w."""
    sc = sigmoid(logits)
    key = (sc + bias) if score_space else (logits + bias)
    key = np.where(np.isnan(key), F32(np.inf), key).astype(np.float32)
    ids = np.argsort(-key, kind="stable")[:k]
    p = sc[ids]
    s = F32(0.0)
    for i in range(k):
        s = s + p[i]
    w = (p / s) * routed_scale
    return ids.astype(np.int32), w.astype(np.float32)


def moe_routed(M, xs_rows, c, expert_fn):
    """Routed branch for a list of rows (it depends on the shortcut read only). expert_fn(e) -> (W1, W2) decoded.
    Every expert is decoded once; the weighted sum of a row is accumulated in its own top-k order, so the result of
    a row does not depend on which other rows are in the call."""
    T = len(xs_rows)
    out = SimpleNamespace(logits=[], ids=[], w=[], r=[], z=[], routed=[])
    for t in range(T):
        lg = M.gate @ xs_rows[t]
        ids, w = route(lg, M.rbias, c.top_k, c.routed_scale, c.bias_in_score_space)
        out.logits.append(lg)
        out.ids.append(ids)
        out.w.append(w)
        out.r.append(M.down @ xs_rows[t])
    Y = np.zeros((T, c.top_k, c.latent), dtype=np.float32)
    users = {}                                                    # expert -> [(row, rank)] (one pass; long prompts)
    for t in range(T):
        for k in range(c.top_k):
            users.setdefault(int(out.ids[t][k]), []).append((t, k))
    for e in sorted(users):
        W1, W2 = expert_fn(e)
        for t, k in users[e]:
            Y[t, k] = W2 @ act(W1 @ out.r[t], c.act_clamp)
        del W1, W2
    for t in range(T):
        z = np.zeros(c.latent, dtype=np.float32)
        for k in range(c.top_k):                                  # routing weight applied AFTER the second GEMM
            z = z + out.w[t][k] * Y[t, k]
        zn = rmsnorm(z, M.lnorm, c.norm_eps)                      # latent RMSNorm on the weighted sum
        out.z.append(z)
        out.routed.append(M.up @ zn)
    return out


def shared_expert(M, f, c):
    return M.sw2 @ act(M.sw1 @ f, c.act_clamp)


# =====================================================================================================================
# 8. Model: weight loading and the forward pass (spec 02 section 7)
# =====================================================================================================================

class Dump:
    """Collects per-token rows under names; finish() stacks them to [T, ...] arrays."""

    def __init__(self):
        self.d = {}

    def add(self, key, row):
        self.d.setdefault(key, []).append(np.array(row))

    def finish(self):
        out = {}
        for k, rows in self.d.items():
            n = max(r.shape[0] if r.ndim else 0 for r in rows)
            if rows[0].ndim == 1 and any(r.shape[0] != n for r in rows):         # ragged (top-k selections)
                a = np.full((len(rows), n), -1, dtype=rows[0].dtype)
                for i, r in enumerate(rows):
                    a[i, :r.shape[0]] = r
                out[k] = a
            else:
                out[k] = np.stack(rows)
        return out


class Model:
    def __init__(self, ckpt_dir, params_path=None, max_blocks=None, verbose=False, kv="fp32", iq="fp32"):
        if kv not in ("fp32", "fp8") or iq not in ("fp32", "fp8"):
            die(f"Model: kv / iq must be 'fp32' or 'fp8' (got {kv!r}, {iq!r})")
        self.kv, self.iq = kv, iq                                 # cache mode of every attention layer (trunk and MTP)
        self.ck = Ckpt(ckpt_dir)
        pp = params_path or os.path.join(ckpt_dir, "params.json")
        if not os.path.exists(pp):
            die(f"{pp} not found (use --params)")
        with open(pp, "r", encoding="utf-8") as f:
            self.params = json.load(f)
        try:
            self.cfg = c = make_config(self.params)
        except (KeyError, TypeError, AttributeError) as e:
            die(f"{pp}: missing or malformed field ({type(e).__name__}: {e})")
        self.verbose = verbose
        self.n_run = c.n_blocks if max_blocks is None else max(0, min(int(max_blocks), c.n_blocks))
        ck = self.ck
        for name in ("tok_embeddings.weight", "output.weight"):
            if ck.shape(name) != (c.vocab, c.dim):
                die(f"{name}: shape {ck.shape(name)}, expected {(c.vocab, c.dim)}")
        # which linear families carry FP8 scales (spec 01 section 1.3, literal rule of the reference loader)
        self.gdp_fp8 = self._has_scales(("attention.wo_gate", "attention.w_beta", "attention.w_decay"), mtp=False)
        self.latent_fp8 = self._has_scales(("routed_expert_down_proj", "routed_expert_up_proj"), mtp=False)
        self.mtp_latent_fp8 = self._has_scales(("routed_expert_down_proj", "routed_expert_up_proj"), mtp=True)
        # head
        self.r_out = sigmoid(self._vec("wide_residual_readout.read_logit", c.n_streams))
        self.g_out = self._vec("norm.weight", c.dim)
        # per-block state
        self.state = [GdpState(c) if b.mixer == "M" else AttState(c) for b in c.blocks]
        self.pos = 0
        # keep decoded dense weights of all blocks only when they are small (tiny model); else one block at a time
        dense_bytes = sum(int(np.prod(sh, dtype=np.int64)) * 4 for n, (_, dt, sh, _, _) in ck.t.items()
                          if dt == "BF16" and n.startswith("layers."))
        self.keep_weights = dense_bytes <= (256 << 20)
        self._wcache = {}
        self._ecache = {}

    # ---- tensor access helpers ------------------------------------------------------------------------------------
    def _has_scales(self, family, mtp):
        names = [n for n in self.ck.t if n.startswith("mtp_") == mtp]
        weights = [n for n in names if any(n.endswith("." + m + ".weight") for m in family)]
        scaled = [w for w in weights if self.ck.has(w[:-len("weight")] + "qscale_weight")
                  or self.ck.has(w[:-len("weight")] + "weight_scale")]
        if scaled and len(scaled) != len(weights):
            die(f"linears {family} must all carry FP8 scales or none ({len(scaled)} of {len(weights)} do)")
        return bool(scaled)

    def _vec(self, name, n):
        v = self.ck.f32(name)
        if v.shape != (n,):
            die(f"{name}: shape {v.shape}, expected ({n},)")
        return v

    def _linear(self, name, shape, kind):
        """name = full name of the `.weight` tensor. kind: 'fp8' (scale required), 'raw' (never quantised: a scale
        is an error), 'raw_ok' (never quantised, scale tolerated and ignored), 'gdp' / 'latent' / 'mtp_latent'
        (FP8 iff the family carries scales)."""
        ck = self.ck
        if not name.endswith(".weight"):
            die(f"internal: {name} is not a weight name")
        base = name[:-len(".weight")]
        w = ck.f32(name)
        if w.ndim == 3 and w.shape[1] == 1:
            w = w[:, 0, :]
        if w.shape != tuple(shape):
            die(f"{name}: shape {w.shape}, expected {tuple(shape)}")
        has = ck.has(base + ".qscale_weight")
        if kind in ("gdp", "latent", "mtp_latent"):
            fam = {"gdp": self.gdp_fp8, "latent": self.latent_fp8, "mtp_latent": self.mtp_latent_fp8}[kind]
            if has and not fam:
                die(f"{base}: has a qscale_weight although its family is served in BF16 (reference drops it, "
                    f"llama.cpp applies it) - refusing to guess")
            kind = "fp8" if fam else "raw"
        if kind == "fp8":
            if not has:
                die(f"{base}: MXFP8 linear without qscale_weight")
            if ck.dtype(base + ".qscale_weight") != "F32":
                die(f"{base}.qscale_weight: expected F32, found {ck.dtype(base + '.qscale_weight')}")
            return fp8_weight(w, ck.f32(base + ".qscale_weight"), base, inplace=True)
        if has and kind != "raw_ok":
            die(f"{base}: stray qscale_weight on a linear the reference never quantises - refusing to guess")
        return w

    def _block_namer(self, b):
        """leaf -> full tensor name, looked up under the block's mixer slot OR its FFN slot (spec 02 section 5.3)."""
        sp = self.cfg.blocks[b]
        slots = [sp.mixer_slot] + ([sp.ffn_slot] if sp.ffn_slot >= 0 else [])

        def nm(leaf, optional=False):
            found = [f"layers.{s}.{leaf}" for s in slots if self.ck.has(f"layers.{s}.{leaf}")]
            if len(found) > 1:
                die(f"block {b}: tensor {leaf} exists under two slots")
            if not found:
                if optional:
                    return None
                die(f"block {b}: tensor layers.{{{','.join(map(str, slots))}}}.{leaf} is missing")
            return found[0]
        return nm

    def _conn(self, nm, branch):
        """Folded stream constants of a read+write connection: r = sigmoid(read), w = 2 sigmoid(write),
        rho = 1 - max_forget * sigmoid(-retention)."""
        c = self.cfg
        rl = self._vec(nm(f"{branch}_connection.reader.read_logit"), c.n_streams)
        wl = self._vec(nm(f"{branch}_connection.writer.write_logit"), c.n_streams)
        ret = nm(f"{branch}_connection.writer.discount.retention_logit", optional=True) \
            or nm(f"{branch}_connection.writer.retention_logit")
        tl = self._vec(ret, c.n_streams)
        return sigmoid(rl), F32(2.0) * sigmoid(wl), F32(1.0) - c.max_forget * sigmoid(-tl)

    def _load_gdp(self, nm):
        c = self.cfg
        H, dk, dv, R, D = c.gdp_heads, c.gdp_dk, c.gdp_dv, c.gdp_r, c.dim
        G = SimpleNamespace()
        G.wq = self._linear(nm("attention.wq.weight"), (H * dk, D), "gdp")
        G.wk = self._linear(nm("attention.wk.weight"), (H * R * dk, D), "gdp")
        G.wv = self._linear(nm("attention.wv.weight"), (H * R * dv, D), "gdp")
        G.wg = self._linear(nm("attention.wo_gate.weight"), (H * dv, D), "gdp")
        G.wo = self._linear(nm("attention.wo.weight"), (D, H * dv), "gdp")
        raw = "raw_ok" if self.gdp_fp8 else "raw"
        G.wd = self._linear(nm("attention.w_decay.weight"), (H, D), raw)
        G.wb = self._linear(nm("attention.w_beta.weight"), (H * R, D), raw)
        G.conv = np.concatenate([
            self._linear(nm("attention.q_conv1d.weight"), (H * dk, c.gdp_conv), "raw"),
            self._linear(nm("attention.k_conv1d.weight"), (H * R * dk, c.gdp_conv), "raw"),
            self._linear(nm("attention.v_conv1d.weight"), (H * R * dv, c.gdp_conv), "raw")], axis=0)
        G.negA = -np.exp(self._vec(nm("attention.decay.A_log"), H))
        G.dt_bias = self._vec(nm("attention.decay.dt_bias"), H)
        G.onorm = self._vec(nm("attention.o_norm.weight"), H * dv)
        return G

    def _load_att(self, nm):
        c = self.cfg
        Hh, hd, Hi, Di, D = c.att_heads, c.att_head_dim, c.idx_heads, c.idx_dim, c.dim
        A = SimpleNamespace()
        A.wq = self._linear(nm("attention.wq.weight"), (Hh * hd, D), "fp8")
        A.wk = self._linear(nm("attention.wk.weight"), (hd, D), "fp8")
        A.wv = self._linear(nm("attention.wv.weight"), (hd, D), "fp8")
        A.wo = self._linear(nm("attention.wo.weight"), (D, Hh * hd), "fp8")
        A.iwq = self._linear(nm("attention.indexer.wq_b.weight"), (Hi * Di, D), "fp8")
        A.iwk = self._linear(nm("attention.indexer.wk.weight"), (Di, D), "raw")
        A.iww = self._linear(nm("attention.indexer.weights_proj.weight"), (Hi, D), "raw")
        A.qn_w = self._vec(nm("attention.indexer.q_input_norm.weight"), D)
        A.qn_b = self._vec(nm("attention.indexer.q_input_norm.bias"), D)
        A.kn_w = self._vec(nm("attention.indexer.k_norm.weight"), Di)
        A.kn_b = self._vec(nm("attention.indexer.k_norm.bias"), Di)
        return A

    def _load_moe(self, nm, latent_kind):
        c = self.cfg
        D = c.dim
        M = SimpleNamespace()
        M.gate = self._linear(nm("gate.weight"), (c.n_experts, D), "raw")
        if self.ck.dtype(nm("router_biases")) != "F32":
            die(f"{nm('router_biases')}: expected F32")
        M.rbias = self._vec(nm("router_biases"), c.n_experts)
        M.down = self._linear(nm("routed_expert_down_proj.weight"), (c.latent, D), latent_kind)
        M.up = self._linear(nm("routed_expert_up_proj.weight"), (D, c.latent), latent_kind)
        M.lnorm = self._vec(nm("routed_expert_norm.weight"), c.latent)
        M.sw1 = self._linear(nm("shared_experts.w1.weight"), (c.shared_hidden, D), "fp8")
        M.sw2 = self._linear(nm("shared_experts.w2.weight"), (D, c.shared_hidden), "fp8")
        return M

    def _expert(self, nm, e):
        """Decode routed expert e of the block addressed by nm: (W1 [hidden, latent], W2 [latent, hidden])."""
        c = self.cfg
        n1, n2 = nm(f"experts.{e}.w1.weight"), nm(f"experts.{e}.w2.weight")
        s1, s2 = n1 + "_scale", n2 + "_scale"
        ck = self.ck
        if ck.shape(n1) != (c.exp_hidden, c.latent // 2) or ck.shape(s1) != (c.exp_hidden, c.latent // 32) \
                or ck.shape(n2) != (c.latent, c.exp_hidden // 2) or ck.shape(s2) != (c.latent, c.exp_hidden // 32):
            die(f"expert {n1}: unexpected packed MXFP4 shapes")
        return mxfp4_decode(ck.u8(n1), ck.u8(s1), n1), mxfp4_decode(ck.u8(n2), ck.u8(s2), n2)

    def load_block(self, b):
        c, sp = self.cfg, self.cfg.blocks[b]
        nm = self._block_namer(b)
        W = SimpleNamespace(nm=nm)
        W.rA, W.wA, W.rhoA = self._conn(nm, "attention")
        W.gA = self._vec(nm("attention_norm.weight"), c.dim)
        if sp.mixer == "M":
            W.gdp = self._load_gdp(nm)
        else:
            W.att = self._load_att(nm)
        if sp.ffn is not None:
            W.rF, W.wF, W.rhoF = self._conn(nm, "ffn")
            W.gF = self._vec(nm("ffn_norm.weight"), c.dim)
        if sp.ffn == "-":
            w1 = nm("ffn.ffn.w1.weight", optional=True) or nm("feed_forward.w1.weight")
            w2 = nm("ffn.ffn.w2.weight", optional=True) or nm("feed_forward.w2.weight")
            W.w1 = self._linear(w1, (c.ffn_hidden, c.dim), "fp8")
            W.w2 = self._linear(w2, (c.dim, c.ffn_hidden), "fp8")
        elif sp.ffn == "E":
            W.rS = sigmoid(self._vec(nm("shortcut_moe_reader.read_logit"), c.n_streams))
            W.gS = self._vec(nm("shortcut_moe_pre_norm.weight"), c.dim)
            W.moe = self._load_moe(nm, "latent")
        return W

    def block(self, b):
        if b in self._wcache:
            return self._wcache[b]
        W = self.load_block(b)
        if self.keep_weights:
            self._wcache[b] = W
        return W

    def expert(self, key, nm, e):
        if not self.keep_weights:
            return self._expert(nm, e)
        if (key, e) not in self._ecache:
            self._ecache[(key, e)] = self._expert(nm, e)
        return self._ecache[(key, e)]

    def embed(self, tok):
        tok = int(tok)
        if not (0 <= tok < self.cfg.vocab):
            die(f"token id {tok} out of range [0, {self.cfg.vocab})")
        return self.ck.f32("tok_embeddings.weight", tok, tok + 1)[0]

    def unembed(self, h_rows):
        """logits[t, v] = sum_c output.weight[v, c] * h[t, c], fp32, no bias. output.weight is streamed in chunks."""
        c = self.cfg
        h_rows = np.asarray(h_rows, dtype=np.float32).reshape(-1, c.dim)
        out = np.empty((h_rows.shape[0], c.vocab), dtype=np.float32)
        rows = max(1, (64 << 20) // (c.dim * 4))
        for r0 in range(0, c.vocab, rows):
            r1 = min(c.vocab, r0 + rows)
            w = self.ck.f32("output.weight", r0, r1)
            for t in range(h_rows.shape[0]):
                out[t, r0:r1] = w @ h_rows[t]
            del w
        return out

    # ---- forward ---------------------------------------------------------------------------------------------------
    def run_block(self, b, W, S, pos0, D=None):
        """Block b on the consecutive token rows S [n, n_streams, dim] (updated in place), first row at position
        pos0. Per-token math only; rows are processed in order."""
        c, sp, st = self.cfg, self.cfg.blocks[b], self.state[b]
        n = S.shape[0]
        pre = f"b{b}."
        # block-entry reads: mixer input and (MoE blocks) the shortcut, both from the block-input streams
        x = [rmsnorm(read_mix(S[t], W.rA), W.gA, c.norm_eps) for t in range(n)]
        ro = None
        if sp.ffn == "E":
            xs = [rmsnorm(read_mix(S[t], W.rS), W.gS, c.norm_eps) for t in range(n)]
            ro = moe_routed(W.moe, xs, c, lambda e: self.expert(b, W.nm, e))   # depends on the block input only
        for t in range(n):
            # mixer
            if sp.mixer == "M":
                u, y = gdp_step(W.gdp, st, x[t], c)
                sel = None
            else:
                u, y, sel = att_step(W.att, st, x[t], pos0 + t, c, c.idx_topk, c.idx_eps, self.kv, self.iq)
            stream_write(S[t], W.wA, W.rhoA, u)
            # FFN
            f = u2 = shared = None
            if sp.ffn is not None:
                f = rmsnorm(read_mix(S[t], W.rF), W.gF, c.norm_eps)           # post-mixer streams
                if sp.ffn == "-":
                    u2 = W.w2 @ act(W.w1 @ f, c.act_clamp)
                else:
                    shared = shared_expert(W.moe, f, c)
                    u2 = ro.routed[t] + shared
                stream_write(S[t], W.wF, W.rhoF, u2)
            if D is not None:
                D.add(pre + "x", x[t])
                D.add(pre + "u", u)
                D.add(pre + ("y" if sp.mixer == "M" else "o"), y)
                if sp.mixer == "*":
                    D.add(pre + "sel", (sel if sel is not None else np.arange(pos0 + t + 1)).astype(np.int32))
                if sp.ffn is not None:
                    D.add(pre + "f", f)
                    D.add(pre + "u2", u2)
                if sp.ffn == "E":
                    D.add(pre + "xs", xs[t])
                    D.add(pre + "logits", ro.logits[t])
                    D.add(pre + "ids", ro.ids[t])
                    D.add(pre + "w", ro.w[t])
                    D.add(pre + "r", ro.r[t])
                    D.add(pre + "z", ro.z[t])
                    D.add(pre + "routed", ro.routed[t])
                    D.add(pre + "shared", shared)
                D.add(pre + "S", S[t])

    def forward(self, ids, D=None, blockwise=True):
        """Append the tokens `ids` to the sequence. Returns h [T, dim], the final normed hidden state of each."""
        c = self.cfg
        T = len(ids)
        S = np.empty((T, c.n_streams, c.dim), dtype=np.float32)
        for t, tok in enumerate(ids):
            e = self.embed(tok)
            S[t, :, :] = e[None, :]
            if D is not None:
                D.add("emb", e)
        if blockwise:
            for b in range(self.n_run):
                t0 = time.time()
                W = self.block(b)
                t1 = time.time()
                self.run_block(b, W, S, self.pos, D)
                del W
                if self.verbose:
                    sp = c.blocks[b]
                    rms = np.sqrt(np.mean(S.astype(np.float64) ** 2, axis=(0, 2)))
                    print(f"  block {b:2d} {sp.mixer}{sp.ffn or ' '}  load {t1 - t0:6.2f}s  run {time.time() - t1:6.2f}s"
                          f"  stream rms {' '.join(f'{v:9.4f}' for v in rms)}"
                          f"  finite={bool(np.all(np.isfinite(S)))}", flush=True)
        else:
            for t in range(T):
                for b in range(self.n_run):
                    W = self.block(b)
                    self.run_block(b, W, S[t:t + 1], self.pos + t, D)
                    del W
        self.pos += T
        h = np.stack([rmsnorm(read_mix(S[t], self.r_out), self.g_out, c.norm_eps) for t in range(T)])
        return h


# =====================================================================================================================
# 9. MTP head (spec 06 section 3) - drafting only
# =====================================================================================================================

class MtpHead:
    """The draft head: mtp_linear + one single-stream `*E` block + mtp_norm. Shares the trunk's embedding and
    unembedding. State: its own attention K/V/indexer-key cache, one row ("slot") per position."""

    def __init__(self, model):
        self.m = model
        c, ck = model.cfg, model.ck
        if not c.has_mtp:
            die("params.json has no mtp block")
        nm = self._nm
        W = SimpleNamespace()
        W.lin = model._linear("mtp_linear.weight", (c.dim, 2 * c.dim), "fp8")
        W.gE = model._vec("mtp_norm_e.weight", c.dim)
        W.gH = model._vec("mtp_norm_h.weight", c.dim)
        W.gM = model._vec("mtp_norm.weight", c.dim)
        W.gA = model._vec(nm("attention_norm.weight"), c.dim)
        W.gF = model._vec(nm("ffn_norm.weight"), c.dim)
        W.gS = model._vec(nm("shortcut_moe_pre_norm.weight"), c.dim)
        W.att = model._load_att(nm)
        W.moe = model._load_moe(nm, "mtp_latent")
        for n in ck.t:
            if n.startswith("mtp_layers.0.") and ("_connection." in n or "shortcut_moe_reader" in n):
                die(f"{n}: stream logits are not expected in the single-stream MTP block")
        self.W = W
        self.st = AttState(c)

    def _nm(self, leaf, optional=False):
        name = "mtp_layers.0." + leaf
        if not self.m.ck.has(name):
            if optional:
                return None
            die(f"MTP tensor {name} is missing")
        return name

    def step(self, tok, g, slot, want_logits=True, D=None):
        """One MTP step on the pair (tok = token following the position g belongs to, g = hidden state), written to
        cache row `slot`; rows >= slot are discarded first (they were speculative). Returns (m, logits or None)."""
        c, W, m = self.m.cfg, self.W, self.m
        if slot > self.st.n:
            die(f"MTP: slot {slot} but only {self.st.n} rows are cached")
        self.st.n = slot
        e_n = rmsnorm(m.embed(tok), W.gE, c.norm_eps)
        g_n = rmsnorm(np.asarray(g, dtype=np.float32), W.gH, c.norm_eps)
        x = W.lin @ np.concatenate([e_n, g_n])                    # embedding FIRST, hidden second
        a_in = rmsnorm(x, W.gA, c.norm_eps)
        a, o, sel = att_step(W.att, self.st, a_in, slot, c, c.mtp_topk, c.mtp_idx_eps, m.kv, m.iq)
        r = x + a
        f_in = rmsnorm(r, W.gF, c.norm_eps)                       # shared-expert input
        s_in = rmsnorm(x, W.gS, c.norm_eps)                       # shortcut = block INPUT x
        ro = moe_routed(W.moe, [s_in], c, lambda e: m.expert("mtp", self._nm, e))
        shared = shared_expert(W.moe, f_in, c)
        y = (ro.routed[0] + shared) + r
        hm = rmsnorm(y, W.gM, c.norm_eps)                         # logits input AND fed-back hidden state
        logits = m.unembed(hm[None, :])[0] if want_logits else None
        if D is not None:
            D.add("mtp.x", x)
            D.add("mtp.a", a)
            D.add("mtp.ids", ro.ids[0])
            D.add("mtp.w", ro.w[0])
            D.add("mtp.z", ro.z[0])
            D.add("mtp.routed", ro.routed[0])
            D.add("mtp.shared", shared)
            D.add("mtp.m", hm)
        return hm, logits

    def draft(self, s, h_P, P, K, D=None):
        """Spec 06 section 4.3: K greedy drafts from the true pair (s = t_{P+1}, h_P) at slot P. Returns the K draft
        token ids; draft logits are appended to D as "mtp.logits"."""
        out = []
        tok, g = s, h_P
        for k in range(K):
            g, lg = self.step(tok, g, P + k, True, D)
            tok = int(np.argmax(lg))
            out.append(tok)
            if D is not None:
                D.add("mtp.logits", lg)
        return out


# =====================================================================================================================
# 10. CLI
# =====================================================================================================================

def _peak_mem_mb():
    """(peak working set, peak commit) of this process in MB; (None, None) when not available."""
    try:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        if not psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return None, None
        return pmc.PeakWorkingSetSize / 2 ** 20, pmc.PeakPagefileUsage / 2 ** 20
    except Exception:
        return None, None


def logits_summary(lg):
    lg64 = lg.astype(np.float64)
    p = np.exp(lg64 - lg64.max())
    p /= p.sum()
    ent = float(-(p[p > 0] * np.log(p[p > 0])).sum())
    top = np.argsort(-lg64, kind="stable")[:5]
    return ent, [(int(i), float(lg64[i]), float(p[i])) for i in top]


def mtp_run(model, ids, h, last_logits, K, want_pred=True):
    """MTP prefill over the true pairs (ids[p + 1], h[p]) for p = 0..T-2 (slots 0..T-2), then K greedy drafts from
    (s = argmax(last trunk logits), h[T-1]) at slots T-1.. (spec 06 section 9). Returns dump arrays:
    "mtp.x", "mtp.a", "mtp.ids", "mtp.w", "mtp.z", "mtp.routed", "mtp.shared", "mtp.m" [T-1+K, ...],
    "mtp.logits" [K, V], "mtp.s" [1], "mtp.draft" [K], and (want_pred) "mtp.pred" [T-1] = argmax of the head's logits
    at the prefill slots (slot p predicts token p + 2; a sanity signal, not needed for drafting - it costs one
    unembedding per prefill slot, so --lite leaves it out)."""
    head = MtpHead(model)
    Dm = Dump()
    T = len(ids)
    pred = []
    for p in range(T - 1):
        _, lg = head.step(ids[p + 1], h[p], p, want_pred, Dm)
        if want_pred:
            pred.append(int(np.argmax(lg)))
    s = int(np.argmax(last_logits))
    drafts = head.draft(s, h[T - 1], T - 1, K, Dm)
    out = Dm.finish()
    out["mtp.s"] = np.array([s], dtype=np.int32)
    out["mtp.draft"] = np.array(drafts, dtype=np.int32)
    if want_pred:
        out["mtp.pred"] = np.array(pred, dtype=np.int32)
    return out


def run_cli(a):
    t_start = time.time()
    try:
        ids = [int(s) for s in a.ids.split(",") if s.strip() != ""]
    except ValueError:
        die(f"--ids must be a comma-separated list of integers, got {a.ids!r}")
    if not ids:
        die("--ids is empty")
    verbose = not a.quiet
    model = Model(a.ckpt, a.params, a.max_blocks, verbose, kv=getattr(a, "kv", "fp32"), iq=getattr(a, "iq", "fp32"))
    c = model.cfg
    if verbose:
        print(f"checkpoint {a.ckpt}: {len(model.ck.t)} tensors in {len(model.ck.shards)} shards; "
              f"{c.n_blocks} blocks ({c.pattern}), running {model.n_run}; dim {c.dim}, vocab {c.vocab}")
        print(f"GDP linears: {'MXFP8' if model.gdp_fp8 else 'BF16'}; latent projections: "
              f"{'MXFP8' if model.latent_fp8 else 'BF16'}; ids {ids}", flush=True)
        if model.kv != "fp32" or model.iq != "fp32":
            print(f"attention caches: K / V / indexer key {model.kv}; indexer query {model.iq}", flush=True)
    # --lite: no per-block intermediates and logits of the LAST prompt row only (+ the generated rows). The full dump
    # costs about 6 MB per token on the real model (5 MB of intermediates + 1 MB of logits, doubled while the arrays
    # are stacked), i.e. the 2 GB budget is exhausted at roughly 150 tokens; --lite keeps long prompts feasible.
    lite = bool(getattr(a, "lite", False))
    D = None if lite else Dump()
    h = model.forward(ids, D, blockwise=not a.tokenwise)
    t0 = time.time()
    logits = model.unembed(h[-1:] if lite else h)
    logit_rows = [len(ids) - 1] if lite else list(range(len(ids)))
    if verbose:
        print(f"  unembedding of {logits.shape[0]} rows: {time.time() - t0:.2f}s", flush=True)
    all_ids, all_h, all_logits, gen = list(ids), [h], [logits], []
    for i in range(a.gen):
        nxt = int(np.argmax(all_logits[-1][-1]))                  # greedy; first maximum on ties
        gen.append(nxt)
        if verbose:
            print(f"  gen {i}: token {nxt}", flush=True)
        if i == a.gen - 1:
            break
        hi = model.forward([nxt], D, blockwise=True)
        logit_rows.append(len(all_ids))
        all_ids.append(nxt)
        all_h.append(hi)
        all_logits.append(model.unembed(hi))
    out = D.finish() if D is not None else {}
    out["ids"] = np.array(all_ids, dtype=np.int32)
    out["h"] = np.concatenate(all_h, axis=0)
    out["logits"] = np.concatenate(all_logits, axis=0)
    if lite:
        out["logit_rows"] = np.array(logit_rows, dtype=np.int32)  # token row of every row of "logits"
    if gen:
        out["gen_ids"] = np.array(gen, dtype=np.int32)
    if model.n_run > 0 and c.blocks[0].mixer == "M":
        out["b0.gdpS"] = model.state[0].S.copy()
        out["b0.gdpH"] = model.state[0].hist.copy()
    if a.mtp > 0:
        if a.max_blocks is not None and model.n_run < c.n_blocks:
            die("--mtp needs the full trunk (do not combine with --max-blocks)")
        out.update(mtp_run(model, all_ids, out["h"], out["logits"][-1], a.mtp, want_pred=not lite))
        if verbose and lite:
            print(f"  MTP: s = {int(out['mtp.s'][0])}, drafts = {out['mtp.draft'].tolist()}")
        elif verbose:
            actual = all_ids[2:] + [int(out["mtp.s"][0])]
            hits = [int(x == y) for x, y in zip(out["mtp.pred"].tolist(), actual)]
            print(f"  MTP: s = {int(out['mtp.s'][0])}, drafts = {out['mtp.draft'].tolist()}; prefill slots predicting "
                  f"the token two positions ahead: pred {out['mtp.pred'].tolist()} vs actual {actual} "
                  f"({sum(hits)} of {len(hits)} equal)")
    bad = [k for k, v in out.items() if v.dtype.kind == "f" and not np.all(np.isfinite(v))]
    if a.out:
        np.savez(a.out, **out)
    ent, top = logits_summary(out["logits"][-1])
    if verbose:
        print(f"last logits: entropy {ent:.4f} nats; top-5 (id, logit, p): "
              + ", ".join(f"({i}, {l:.4f}, {p:.4f})" for i, l, p in top))
        print(f"|h| rms per row: {' '.join(f'{v:.4f}' for v in np.sqrt(np.mean(out['h'].astype(np.float64) ** 2, axis=1)))}")
        ws, pf = _peak_mem_mb()
        mem = f"; peak working set {ws:.0f} MB, peak commit {pf:.0f} MB" if ws is not None else ""
        print(f"non-finite arrays: {bad if bad else 'none'}; wall time {time.time() - t_start:.1f}s{mem}")
        if a.out:
            print(f"wrote {a.out} ({len(out)} arrays)")
    if bad:
        die(f"non-finite values in {bad}")
    return out


# =====================================================================================================================
# 11. Self-test (python ncref.py --selftest)
# =====================================================================================================================

class _Checks:
    def __init__(self):
        self.ok = True
        self.n = 0

    def __call__(self, name, cond, detail=""):
        self.n += 1
        cond = bool(cond)
        self.ok = self.ok and cond
        print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""), flush=True)
        return cond


def _expect_fatal(fn):
    try:
        fn()
    except Fatal:
        return True
    return False


def _test_formats(chk):
    rng = np.random.default_rng(123)
    # ---- E4M3 decode: all 256 codes against the scalar definition of spec 01 section 5.3 --------------------------
    ref = np.zeros(256, dtype=np.float64)
    for b in range(256):
        s, e, m = b >> 7, (b >> 3) & 15, b & 7
        if (b & 0x7F) == 0x7F:
            ref[b] = np.nan
            continue
        v = m / 512.0 if e == 0 else (1.0 + m / 8.0) * 2.0 ** (e - 7)
        ref[b] = -v if s else v
    fin = ~np.isnan(ref)
    dec = E4M3_LUT.astype(np.float64)
    chk("E4M3 decode of all 256 codes (254 finite + 2 NaN)",
        fin.sum() == 254 and np.array_equal(dec[fin], ref[fin]) and np.all(np.isnan(dec[~fin]))
        and np.signbit(E4M3_LUT[0x80]) and not np.signbit(E4M3_LUT[0]) and dec[0x7E] == 448.0 and dec[0x08] == 2.0 ** -6)
    codes = np.arange(256, dtype=np.uint8)[fin]
    chk("E4M3 encode(decode(c)) == c for the 254 finite codes", np.array_equal(e4m3_encode(E4M3_LUT[codes]), codes))
    # ---- ties to even, and the two neighbours of every midpoint --------------------------------------------------
    pos = ref[:127]
    ok = bool(np.all(np.diff(pos) > 0))
    for sgn, base in ((1.0, 0), (-1.0, 0x80)):
        for i in range(126):
            mid = F32(0.5 * (pos[i] + pos[i + 1]))
            ok = ok and float(mid) == 0.5 * (pos[i] + pos[i + 1])
            even = i if i % 2 == 0 else i + 1
            got = [int(e4m3_encode(F32(sgn) * mid)),
                   int(e4m3_encode(F32(sgn) * np.nextafter(mid, F32(np.inf)))),
                   int(e4m3_encode(F32(sgn) * np.nextafter(mid, F32(0.0))))]
            ok = ok and got == [base + even, base + i + 1, base + i]
    chk("E4M3 rounding at all 2 x 126 midpoints: ties to even, neighbours to nearest", ok)
    sat = e4m3_encode(np.array([448.0, 449.0, 1e30, np.inf, 447.99, 432.0, -448.0, -1e30, -np.inf, np.nan, 0.0, -0.0],
                               dtype=np.float32))
    chk("E4M3 saturation at +-448, NaN -> 0x7F, signed zero",
        sat.tolist() == [0x7E, 0x7E, 0x7E, 0x7E, 0x7E, 0x7E, 0xFE, 0xFE, 0xFE, 0x7F, 0x00, 0x80], str(sat.tolist()))
    # ---- brute force: nearest grid value with ties to the even code ----------------------------------------------
    n = 200000
    x = (rng.choice([-1.0, 1.0], n) * 2.0 ** rng.uniform(-13.0, 9.3, n)).astype(np.float32)
    x = np.concatenate([x, E4M3_LUT[codes], np.array([0.0, -0.0], dtype=np.float32)])
    a = np.abs(x.astype(np.float64))
    j = np.clip(np.searchsorted(pos, a), 1, 126)
    dlo, dhi = a - pos[j - 1], pos[j] - a
    pick = np.where(dlo < dhi, j - 1, np.where(dhi < dlo, j, np.where((j - 1) % 2 == 0, j - 1, j)))
    pick = np.where(a >= 448.0, 126, pick)
    want = np.where(np.signbit(x), -pos[pick], pos[pick])
    got = E4M3_LUT[e4m3_encode(x)].astype(np.float64)
    chk(f"E4M3 encode vs brute-force nearest-even on {x.size} values", np.array_equal(got, want))
    # ---- MXFP8 weight rounding against the step formula of spec 01 section 5.2 (llama.cpp form), in float64 -------
    w = bf16_to_f32(f32_to_bf16((rng.standard_normal((6, 96)) * 0.1).astype(np.float32)))
    w[0, :5] = [0.0, -0.0, 1e-9, -3e-7, 5.0]
    amax = np.abs(w).reshape(6, 3, 32).max(axis=2)
    s = np.ldexp(1.0, np.ceil(np.log2(amax / 448.0)).astype(np.int32)).astype(np.float32)
    s[1, 1] /= F32(8.0)                                           # too small a scale: the +-448 clamp is exercised
    s64 = np.repeat(s.astype(np.float64), 32, axis=1)
    xq = np.clip(w.astype(np.float64) / s64, -448.0, 448.0)
    with np.errstate(divide="ignore"):
        ex = np.floor(np.log2(np.abs(xq)))
    step = 2.0 ** (np.maximum(ex, -6.0) - 3.0)
    want = np.round(xq / step) * step * s64
    got = fp8_weight(w, s)
    chk("MXFP8 weight: s * RNE_E4M3(clamp(W / s)) == round_half_even(x / step) * step * s",
        np.array_equal(got.astype(np.float64), want) and got.dtype == np.float32
        and np.mean(got != w) > 0.5 and np.max(np.abs(xq)) == 448.0,
        f"{100 * np.mean(got != w):.0f}% of the BF16 values are off the FP8 grid")
    chk("MXFP8 weight rounding is idempotent", np.array_equal(fp8_weight(got, s), got))
    bad = s.copy()
    bad[2, 2] = 3.0
    chk("MXFP8 scales that are not powers of two are refused",
        _expect_fatal(lambda: fp8_weight(w, bad)) and _expect_fatal(lambda: fp8_weight(w, -s))
        and _expect_fatal(lambda: fp8_weight(w, s[:, :2])))
    # ---- BF16 -----------------------------------------------------------------------------------------------------
    pat = np.arange(65536, dtype=np.uint16)
    v = bf16_to_f32(pat)
    nn = ~np.isnan(v)
    ties = np.array([0x3F808000, 0x3F818000, 0x3F808001, 0x3F807FFF, 0xBF808000], dtype=np.uint32).view(np.float32)
    chk("BF16: widening is exact, narrowing is round-to-nearest-even",
        np.array_equal(f32_to_bf16(v[nn]), pat[nn]) and np.array_equal(v.view(np.uint32), pat.astype(np.uint32) << 16)
        and f32_to_bf16(ties).tolist() == [0x3F80, 0x3F82, 0x3F81, 0x3F80, 0xBF80])
    # ---- MXFP4 ----------------------------------------------------------------------------------------------------
    mags = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    cd = rng.integers(0, 256, (6, 32), dtype=np.uint8)
    cd[0, :8] = [0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE]  # the 16 codes in order, even element = low nibble
    sc = np.array([[127, 127], [0, 250], [120, 126], [1, 200], [126, 121], [64, 190]], dtype=np.uint8)
    want = np.zeros((6, 64))
    for i in range(6):
        for jj in range(64):
            byte = int(cd[i, jj >> 1])
            nib = (byte >> 4) if (jj & 1) else (byte & 0x0F)
            want[i, jj] = (-mags[nib & 7] if nib & 8 else mags[nib & 7]) * 2.0 ** (int(sc[i, jj >> 5]) - 127)
    got = mxfp4_decode(cd, sc)
    chk("MXFP4 decode vs scalar loop (nibble order, E2M1 table, E8M0 scale per 32 input columns)",
        got.dtype == np.float32 and np.array_equal(got.astype(np.float64), want)
        and got[0, :16].tolist() == [0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6]
        and np.signbit(got[0, 8]))
    chk("MXFP4: scale byte 255 and mismatched shapes are refused",
        _expect_fatal(lambda: mxfp4_decode(cd, np.full((6, 2), 255, dtype=np.uint8)))
        and _expect_fatal(lambda: mxfp4_decode(cd, sc[:, :1])))
    # ---- elementary functions against base.h formulas in float64 ------------------------------------------------
    z = np.concatenate([np.linspace(-40, 40, 801), [-1e4, 1e4, 0.0, 20.0, 20.0001]]).astype(np.float32)
    z64 = z.astype(np.float64)
    with np.errstate(over="ignore"):
        e1 = np.max(np.abs(sigmoid(z) - 1 / (1 + np.exp(-z64))))
        e2 = np.max(np.abs(silu(z) - z64 / (1 + np.exp(-z64))) / (1 + np.abs(z64)))
        e3 = np.max(np.abs(softplus(z) - np.where(z64 > 20, z64, np.log1p(np.exp(np.minimum(z64, 20))))) / (1 + np.abs(z64)))
        e4 = np.max(np.abs(act(z, F32(16.0)) - np.where(z64 > 0, (16 * np.tanh(z64 / 16)) ** 2, 0)) / 256)
    chk("sigmoid / silu / softplus / clamped_relu2 vs float64 formulas (relative)", max(e1, e2, e3, e4) < 1e-6
        and act(np.array([-1.0, 0.0], dtype=np.float32), F32(16.0)).tolist() == [0.0, 0.0]
        and all(f(z).dtype == np.float32 for f in (sigmoid, silu, softplus)),
        f"max err {max(e1, e2, e3, e4):.1e}")


def _test_route(chk):
    k, rs = 3, F32(3.16)
    ids, w = route(np.array([50, 50, -1, 50, 0.3, 50], dtype=np.float32), np.zeros(6, dtype=np.float32), k, rs)
    chk("router: sigmoid saturates to 1.0, ties resolved to the lowest expert index",
        ids.tolist() == [0, 1, 3] and np.allclose(w, 3.16 / 3))
    lg = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float32)
    ids, w = route(lg, np.array([10.0, 0, 0, 0], dtype=np.float32), 2, rs)
    p = 1 / (1 + np.exp(-np.array([0.0, 3.0])))
    chk("router: bias used for selection only; w = p / sum(p) * routed_scale in descending key order",
        ids.tolist() == [0, 3] and np.allclose(w, p / p.sum() * 3.16, rtol=1e-6) and w.dtype == np.float32)
    ids, _ = route(np.array([0.0, np.nan, 5.0, 1.0], dtype=np.float32), np.zeros(4, dtype=np.float32), 2, rs)
    ids2, _ = route(np.array([0.0, 0.5, 0.2, 0.1], dtype=np.float32), np.array([0, 0, 0, 0.45], dtype=np.float32), 2,
                    rs, score_space=False)
    chk("router: NaN key -> +inf; logit-space bias variant", ids.tolist() == [1, 2] and ids2.tolist() == [3, 1])


def _test_gdp_rewrite(chk):
    rng = np.random.default_rng(5)
    worst = 0.0
    for dv, dk, R in ((16, 32, 3), (64, 128, 3), (8, 16, 1), (8, 16, 4)):
        S1 = np.zeros((dv, dk), dtype=np.float32)
        S2 = S1.copy()
        scale = F32(dk ** -0.5)
        for _ in range(40):
            kn = rng.standard_normal((R, dk)).astype(np.float32)
            kn /= np.sqrt((kn * kn).sum(axis=1, keepdims=True) + F32(1e-6))
            qn = rng.standard_normal(dk).astype(np.float32)
            qn /= np.sqrt((qn * qn).sum() + F32(1e-6))
            v = rng.standard_normal((R, dv)).astype(np.float32)
            alpha = F32(rng.uniform(0.3, 1.0))
            beta = rng.uniform(0.02, 0.98, R).astype(np.float32)
            o1 = gdp_recur_literal(S1, alpha, beta, kn, v, qn, scale)
            o2, S2 = gdp_recur_rewrite(S2, alpha, beta, kn, v, qn, scale)
            worst = max(worst, float(np.max(np.abs(o1 - o2)) / (np.max(np.abs(o1)) + 1e-9)),
                        float(np.max(np.abs(S1 - S2)) / (np.max(np.abs(S1)) + 1e-9)))
    chk("GDP: literal decay + R delta-rule updates + read == one-read / rank-R-write rewrite (spec 03 section 5)",
        worst < 1e-4, f"max relative difference {worst:.1e} over 4 shapes x 40 tokens")


# ---- independent float64 implementation of the whole tiny model (explicit indices, token by token) -------------

def _naive_reader(d):
    t = {}
    for p in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
        with open(p, "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            hdr = json.loads(f.read(n))
            blob = f.read()
        for k, v in hdr.items():
            b, e = v["data_offsets"]
            raw = blob[b:e]
            if v["dtype"] == "BF16":
                a = (np.frombuffer(raw, "<u2").astype(np.uint32) << 16).view(np.float32).astype(np.float64)
            elif v["dtype"] == "F32":
                a = np.frombuffer(raw, "<f4").astype(np.float64)
            else:
                a = np.frombuffer(raw, np.uint8)
            t[k] = a.reshape(v["shape"])
    return t


def _naive_forward(d, ids, mtp_k=0):
    import math
    T_ = _naive_reader(d)
    with open(os.path.join(d, "params.json"), "r", encoding="utf-8") as f:
        P = json.load(f)
    eps, cl = P["norm_eps"], P["squared_relu_tanh_clamp_scale"]
    g = P["gdp"]
    H, dk, dv, R, CW = g["n_qk_heads"], g["qk_head_dim"], g["v_head_dim"], g["num_householder"], g["conv_kernel_size"]
    Hh, hd = P["n_heads"], P["head_dim"]
    Hi, Di, topk, ieps = P["dsa"]["n_heads"], P["dsa"]["head_dim"], P["dsa"]["topk"], P["dsa"]["norm_eps"]
    mo = P["moe"]
    E, K, Lt, Fh, rscale = (mo["num_experts"], mo["num_experts_per_tok"], mo["expert_latent_dim"],
                            mo["expert_hidden_dim"], mo["routed_scale"])
    mf = P["residual"]["wide_residual"]["retention"]["max_forget"]
    Wc = {}

    def sig(z):
        return 1.0 / (1.0 + np.exp(-z))

    def rms(x, gname):
        return x / math.sqrt(float(np.mean(x * x)) + eps) * T_[gname]

    def ln(x, wn, bn):
        mu = x.mean()
        return (x - mu) / math.sqrt(float(((x - mu) ** 2).mean()) + ieps) * T_[wn] + T_[bn]

    def actf(a):
        return np.where(a > 0, (cl * np.tanh(a / cl)) ** 2, 0.0)

    def lin(base):
        if base not in Wc:
            w = T_[base + ".weight"]
            if base + ".qscale_weight" in T_:
                s = np.repeat(T_[base + ".qscale_weight"], 32, axis=1)
                x = np.clip(w / s, -448.0, 448.0)
                with np.errstate(divide="ignore"):
                    ex = np.floor(np.log2(np.abs(x)))
                step = 2.0 ** (np.maximum(ex, -6.0) - 3.0)
                w = np.round(x / step) * step * s
            Wc[base] = w
        return Wc[base]

    def expert(pfx, e, leaf, n_out, n_in):
        key = (pfx, e, leaf)
        if key not in Wc:
            cd, sc = T_[f"{pfx}experts.{e}.{leaf}.weight"], T_[f"{pfx}experts.{e}.{leaf}.weight_scale"]
            mags = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
            W = np.zeros((n_out, n_in))
            for i in range(n_out):
                for j in range(n_in):
                    byte = int(cd[i, j >> 1])
                    nib = (byte >> 4) if (j & 1) else (byte & 15)
                    W[i, j] = (-mags[nib & 7] if nib & 8 else mags[nib & 7]) * 2.0 ** (int(sc[i, j >> 5]) - 127)
            Wc[key] = W
        return Wc[key]

    def conn(pfx):
        return (sig(T_[pfx + ".reader.read_logit"]), 2.0 * sig(T_[pfx + ".writer.write_logit"]),
                1.0 - mf * sig(-T_[pfx + ".writer.discount.retention_logit"]))

    def attention(pfx, st, x, top):
        q, k, v = lin(pfx + "wq") @ x, lin(pfx + "wk") @ x, lin(pfx + "wv") @ x
        ik = ln(lin(pfx + "indexer.wk") @ x, pfx + "indexer.k_norm.weight", pfx + "indexer.k_norm.bias")
        st["K"].append(k)
        st["V"].append(v)
        st["IK"].append(ik)
        L = len(st["K"])
        if L <= top:
            sel = list(range(L))
        else:
            iq = lin(pfx + "indexer.wq_b") @ ln(x, pfx + "indexer.q_input_norm.weight", pfx + "indexer.q_input_norm.bias")
            w = (lin(pfx + "indexer.weights_proj") @ x) / math.sqrt(Hi * Di)
            score = [sum(w[gg] * max(0.0, float(iq[gg * Di:(gg + 1) * Di] @ st["IK"][j])) for gg in range(Hi))
                     for j in range(L)]
            sel = sorted(sorted(range(L), key=lambda j: (-score[j], j))[:top])
        o = np.zeros(Hh * hd)
        for h in range(Hh):
            lg = np.array([q[h * hd:(h + 1) * hd] @ st["K"][j] for j in sel]) / math.sqrt(hd)
            p = np.exp(lg - lg.max())
            p /= p.sum()
            for pj, j in zip(p, sel):
                o[h * hd:(h + 1) * hd] += pj * st["V"][j]
        return lin(pfx + "wo") @ o, sel

    def gdpf(pfx, st, x):
        mraw = np.concatenate([lin(pfx + "wq") @ x, lin(pfx + "wk") @ x, lin(pfx + "wv") @ x])
        gate = lin(pfx + "wo_gate") @ x
        dd, bb = lin(pfx + "w_decay") @ x, lin(pfx + "w_beta") @ x
        cw = np.concatenate([T_[pfx + "q_conv1d.weight"], T_[pfx + "k_conv1d.weight"], T_[pfx + "v_conv1d.weight"]])
        a = mraw * cw[:, CW - 1]
        for i in range(CW - 1):
            a = a + st["hist"][i] * cw[:, i]
        m = a * sig(a)
        st["hist"] = st["hist"][1:] + [mraw]
        y = np.zeros(H * dv)
        k0, v0 = H * dk, H * dk + H * R * dk
        for h in range(H):
            q = m[h * dk:(h + 1) * dk]
            qn = q / math.sqrt(float(q @ q) + 1e-6)
            gl = -math.exp(T_[pfx + "decay.A_log"][h]) * math.log1p(math.exp(dd[h] + T_[pfx + "decay.dt_bias"][h]))
            S = st["S"][h] * math.exp(gl)
            for u in range(R):
                k = m[k0 + (h * R + u) * dk: k0 + (h * R + u + 1) * dk]
                kn = k / math.sqrt(float(k @ k) + 1e-6)
                v = m[v0 + (h * R + u) * dv: v0 + (h * R + u + 1) * dv]
                S = S + np.outer(sig(bb[h * R + u]) * (v - S @ kn), kn)
            st["S"][h] = S
            gt = gate[h * dv:(h + 1) * dv]
            z = (S @ qn) / math.sqrt(dk) * (gt * sig(gt))
            y[h * dv:(h + 1) * dv] = z / math.sqrt(float(np.mean(z * z)) + eps) * T_[pfx + "o_norm.weight"][h * dv:(h + 1) * dv]
        return lin(pfx + "wo") @ y

    def moef(pfx, xs, f):
        lg = T_[pfx + "gate.weight"] @ xs
        key = sig(lg) + T_[pfx + "router_biases"]
        sel = sorted(range(E), key=lambda e: (-key[e], e))[:K]
        pw = sig(lg[sel])
        w = pw / pw.sum() * rscale
        r = lin(pfx + "routed_expert_down_proj") @ xs
        z = np.zeros(Lt)
        for kk, e in enumerate(sel):
            z = z + w[kk] * (expert(pfx, e, "w2", Lt, Fh) @ actf(expert(pfx, e, "w1", Fh, Lt) @ r))
        routed = lin(pfx + "routed_expert_up_proj") @ (z / math.sqrt(float(np.mean(z * z)) + eps)
                                                         * T_[pfx + "routed_expert_norm.weight"])
        shared = lin(pfx + "shared_experts.w2") @ actf(lin(pfx + "shared_experts.w1") @ f)
        return routed, shared, sel

    pat = P["hybrid_layer_pattern"]
    blocks = []
    for i, ch in enumerate(pat):
        if ch in "M*":
            blocks.append([ch, None, i, None])
        else:
            blocks[-1][1], blocks[-1][3] = ch, i
    C = H * (dk + R * (dk + dv))
    states = [dict(S=[np.zeros((dv, dk)) for _ in range(H)], hist=[np.zeros(C) for _ in range(CW - 1)])
              if b[0] == "M" else dict(K=[], V=[], IK=[]) for b in blocks]
    res = dict(logits=[], h=[], ids={}, sel={})
    emb = T_["tok_embeddings.weight"]
    for t, tok in enumerate(ids):
        S = [emb[tok].copy() for _ in range(3)]
        for b, (mx, ff, i, j) in enumerate(blocks):
            p = f"layers.{i}."
            rA, wA, rhoA = conn(p + "attention_connection")
            x = rms(rA[0] * S[0] + rA[1] * S[1] + rA[2] * S[2], p + "attention_norm.weight")
            if ff == "E":
                rS = sig(T_[p + "shortcut_moe_reader.read_logit"])
                xs = rms(rS[0] * S[0] + rS[1] * S[1] + rS[2] * S[2], p + "shortcut_moe_pre_norm.weight")
            if mx == "M":
                u = gdpf(p + "attention.", states[b], x)
            else:
                u, sel = attention(p + "attention.", states[b], x, topk)
                res["sel"][(b, t)] = sel
            S = [rhoA[s] * S[s] + wA[s] * u for s in range(3)]
            if ff is not None:
                pf = p if ff == "E" else f"layers.{j}."
                rF, wF, rhoF = conn(pf + "ffn_connection")
                f = rms(rF[0] * S[0] + rF[1] * S[1] + rF[2] * S[2], pf + "ffn_norm.weight")
                if ff == "-":
                    u2 = lin(pf + "ffn.ffn.w2") @ actf(lin(pf + "ffn.ffn.w1") @ f)
                else:
                    routed, shared, sel_e = moef(p, xs, f)
                    res["ids"][(b, t)] = sel_e
                    u2 = routed + shared
                S = [rhoF[s] * S[s] + wF[s] * u2 for s in range(3)]
        rO = sig(T_["wide_residual_readout.read_logit"])
        h = rms(rO[0] * S[0] + rO[1] * S[1] + rO[2] * S[2], "norm.weight")
        res["h"].append(h)
        res["logits"].append(T_["output.weight"] @ h)
    if mtp_k:
        st = dict(K=[], V=[], IK=[])
        p = "mtp_layers.0."
        mtop = P["mtp"]["dsa"]["topk"]

        def mstep(tok, gh, slot):
            for kk in ("K", "V", "IK"):
                del st[kk][slot:]
            x = lin("mtp_linear") @ np.concatenate([rms(emb[tok], "mtp_norm_e.weight"), rms(gh, "mtp_norm_h.weight")])
            a, _ = attention(p + "attention.", st, rms(x, p + "attention_norm.weight"), mtop)
            r = x + a
            routed, shared, _ = moef(p, rms(x, p + "shortcut_moe_pre_norm.weight"), rms(r, p + "ffn_norm.weight"))
            m = rms(r + routed + shared, "mtp_norm.weight")
            return m, T_["output.weight"] @ m

        ms, drafts = [], []
        n = len(ids)
        for q_ in range(n - 1):
            ms.append(mstep(ids[q_ + 1], res["h"][q_], q_)[0])
        tok, gh = int(np.argmax(res["logits"][-1])), res["h"][-1]
        res["mtp_s"] = tok
        for kk in range(mtp_k):
            gh, lg = mstep(tok, gh, n - 1 + kk)
            ms.append(gh)
            tok = int(np.argmax(lg))
            drafts.append(tok)
        res["mtp_m"], res["mtp_draft"] = ms, drafts
    return res


# ---- tiny-checkpoint tests ---------------------------------------------------------------------------------------

def _name_pattern(name):
    import re
    p = re.sub(r"^layers\.\d+\.", "layers.<i>.", name)
    p = re.sub(r"^mtp_layers\.\d+\.", "mtp_layers.<i>.", p)
    return re.sub(r"\.experts\.\d+\.", ".experts.<e>.", p)


_VISION = ("vision_", "patch_merger.", "pre_mm_projector_norm.", "mm_embeddings.")


def _inventory_patterns(path):
    """pattern -> (dtype set, ndim) from the pattern-aggregated section of docs/ckpt_inventory.txt."""
    import re
    pats, on = {}, False
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("=== pattern-aggregated"):
                on = True
            elif line.startswith("=== targeted"):
                break
            elif on and " | " in line:
                parts = [x.strip() for x in line.split(" | ")]
                shp = re.match(r"\[([^\]]*)\]", parts[4]).group(1)
                pats[parts[0]] = (frozenset(re.findall(r"'(\w+)':", parts[3])), shp.count(",") + 1)
    return pats


def _test_tiny_format(chk, d):
    ck = Ckpt(d)
    with open(os.path.join(d, "params.json"), "r", encoding="utf-8") as f:
        c = make_config(json.load(f))
    chk("tiny ckpt: 2 shards + index.json listing every tensor",
        len(ck.shards) == 2 and ck.weight_map is not None and set(ck.weight_map) == set(ck.t))
    by_slot = {}
    for n in ck.t:
        if n.startswith("layers."):
            by_slot.setdefault(int(n.split(".")[1]), []).append(n)
    ne = 4 * c.n_experts
    want = {}
    for b in c.blocks:
        want[b.mixer_slot] = (17 if b.mixer == "M" else 20) + ((15 + ne) if b.ffn == "E" else 0)
        if b.ffn == "-":
            want[b.ffn_slot] = 8
    chk("tiny ckpt: per-slot tensor counts as in the real file (17 GDP / 20 DSA / 8 dense / +15+4E MoE under the "
        "mixer slot, nothing under E slots)", {s: len(v) for s, v in by_slot.items()} == want,
        str({s: len(v) for s, v in sorted(by_slot.items())}))
    ok = True
    pfx = [f"layers.{b.mixer_slot}." for b in c.blocks if b.ffn == "E"] + ["mtp_layers.0."]
    for p in pfx:
        for e in range(c.n_experts):
            names = [f"{p}experts.{e}.w1.weight", f"{p}experts.{e}.w1.weight_scale",
                     f"{p}experts.{e}.w2.weight", f"{p}experts.{e}.w2.weight_scale"]
            inf = [ck.info(n) for n in names]
            ok = ok and len({i[0] for i in inf}) == 1 and all(i[1] == "U8" for i in inf)
            ok = ok and all(inf[i][3] + inf[i][4] == inf[i + 1][3] for i in range(3))
            ok = ok and [i[2] for i in inf] == [(c.exp_hidden, c.latent // 2), (c.exp_hidden, c.latent // 32),
                                                (c.latent, c.exp_hidden // 2), (c.latent, c.exp_hidden // 32)]
    chk(f"tiny ckpt: {len(pfx) * c.n_experts} experts stored as 4 contiguous U8 tensors in the order w1.weight, "
        f"w1.weight_scale, w2.weight, w2.weight_scale", ok)
    scaled = {_name_pattern(n) for n in ck.t if n.endswith(".qscale_weight")}
    ok = all(ck.dtype(n) == "F32" and ck.dtype(n[:-len("qscale_weight")] + "weight") == "BF16"
             and ck.shape(n) == (ck.shape(n[:-len("qscale_weight")] + "weight")[0],
                                 ck.shape(n[:-len("qscale_weight")] + "weight")[1] // 32)
             for n in ck.t if n.endswith(".qscale_weight"))
    for n in ck.t:
        if n.endswith(".qscale_weight"):
            check_pow2_scales(ck.f32(n), n)
    want_scaled = {f"{p}{m}.qscale_weight" for p in ("layers.<i>.", "mtp_layers.<i>.")
                   for m in ("attention.wq", "attention.wk", "attention.wv", "attention.wo", "attention.indexer.wq_b",
                             "shared_experts.w1", "shared_experts.w2")}
    want_scaled |= {"layers.<i>.ffn.ffn.w1.qscale_weight", "layers.<i>.ffn.ffn.w2.qscale_weight",
                    "mtp_linear.qscale_weight"}
    gdp_slots = {b.mixer_slot for b in c.blocks if b.mixer == "M"}
    ok = ok and scaled == want_scaled and not any(
        n.endswith(".qscale_weight") and n.startswith("layers.") and int(n.split(".")[1]) in gdp_slots
        and ".attention." in n for n in ck.t)
    chk("tiny ckpt: F32 power-of-two qscale_weight [out, in/32] exactly for the MXFP8 linears of the real file", ok)
    inv = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "ckpt_inventory.txt")
    if os.path.exists(inv):
        real = {k: v for k, v in _inventory_patterns(inv).items() if not k.startswith(_VISION)}
        mine = {}
        for n, (_, dt, shp, _, _) in ck.t.items():
            if not n.startswith(_VISION):
                mine.setdefault(_name_pattern(n), set()).add((dt, len(shp)))
        diff = sorted(set(real) ^ set(mine))
        bad = [k for k in mine if k in real and (len(mine[k]) != 1 or real[k] != (frozenset({next(iter(mine[k]))[0]}),
                                                                             next(iter(mine[k]))[1]))]
        chk(f"tiny ckpt: name patterns, dtypes and ranks identical to docs/ckpt_inventory.txt ({len(real)} patterns)",
            not diff and not bad, f"differences: {diff + bad}" if diff or bad else "")
    else:
        print("SKIP  tiny ckpt vs docs/ckpt_inventory.txt (file not found)")


def _run_tiny(d, ids, mode="block", keep=True, kv="fp32", iq="fp32"):
    """mode: 'block' (one block-wise call), 'token' (one token-wise call), 'calls' (one forward call per token),
    ('split', n) (two block-wise calls)."""
    m = Model(d, kv=kv, iq=iq)
    m.keep_weights = keep
    D = Dump()
    if mode == "block":
        h = m.forward(ids, D, True)
    elif mode == "token":
        h = m.forward(ids, D, False)
    elif mode == "calls":
        h = np.concatenate([m.forward([t], D, True) for t in ids])
    else:
        h = np.concatenate([m.forward(ids[:mode[1]], D, True), m.forward(ids[mode[1]:], D, True)])
    out = D.finish()
    out["h"] = h
    out["logits"] = m.unembed(h)
    for b, sp in enumerate(m.cfg.blocks):
        if sp.mixer == "M":
            out[f"b{b}.gdpS"] = m.state[b].S.copy()
            out[f"b{b}.gdpH"] = m.state[b].hist.copy()
        else:
            out[f"b{b}.K"] = m.state[b].K[:m.state[b].n].copy()
            out[f"b{b}.V"] = m.state[b].V[:m.state[b].n].copy()
            out[f"b{b}.IK"] = m.state[b].IK[:m.state[b].n].copy()
    return m, out


def _same(a, b):
    return set(a) == set(b) and all(a[k].dtype == b[k].dtype and a[k].shape == b[k].shape
                                    and np.array_equal(a[k], b[k]) for k in a)


def _closed_form_error(m, out):
    """Spec 02 section 2.5: every read mix equals c_e * e + sum_k c_{L,k} * u_k with load-time constants. Returns the
    largest |RMSNorm(closed-form mix) * g - dumped read| over all reads of the model (float64 closed form)."""
    c, ck = m.cfg, m.ck
    ns = c.n_streams

    def sg(z):
        return 1.0 / (1.0 + np.exp(-z.astype(np.float64)))

    e = out["emb"].astype(np.float64)
    writes = []                                                   # (w[ns], rho[ns], update [T, dim]) in sublayer order
    worst = 0.0

    def check(r, g, got):
        nonlocal worst
        nw = len(writes)
        mix = np.zeros_like(e)
        for s in range(ns):
            suffix = 1.0                                          # prod of rho_s over the writes after index k
            coef = [0.0] * nw
            for k in range(nw - 1, -1, -1):
                coef[k] = r[s] * writes[k][0][s] * suffix
                suffix *= writes[k][1][s]
            mix += r[s] * suffix * e                              # suffix is now the product over ALL writes
            for k in range(nw):
                mix += coef[k] * writes[k][2]
        pred = mix / np.sqrt(np.mean(mix * mix, axis=1, keepdims=True) + float(c.norm_eps)) * g
        worst = max(worst, float(np.max(np.abs(pred - got))))

    mf = float(c.max_forget)
    for b, sp in enumerate(c.blocks):
        nm = m._block_namer(b)

        def L(leaf):
            return ck.f32(nm(leaf)).astype(np.float64)

        check(sg(L("attention_connection.reader.read_logit")), L("attention_norm.weight"), out[f"b{b}.x"])
        if sp.ffn == "E":
            check(sg(L("shortcut_moe_reader.read_logit")), L("shortcut_moe_pre_norm.weight"), out[f"b{b}.xs"])
        writes.append((2.0 * sg(L("attention_connection.writer.write_logit")),
                       1.0 - mf * sg(-L("attention_connection.writer.discount.retention_logit")),
                       out[f"b{b}.u"].astype(np.float64)))
        if sp.ffn is not None:
            check(sg(L("ffn_connection.reader.read_logit")), L("ffn_norm.weight"), out[f"b{b}.f"])
            writes.append((2.0 * sg(L("ffn_connection.writer.write_logit")),
                           1.0 - mf * sg(-L("ffn_connection.writer.discount.retention_logit")),
                           out[f"b{b}.u2"].astype(np.float64)))
    check(sg(ck.f32("wide_residual_readout.read_logit")), ck.f32("norm.weight").astype(np.float64), out["h"])
    return worst, len(writes)


def _test_tiny(chk, tmp):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    sys.dont_write_bytecode = True
    import make_tiny
    dd, ds = os.path.join(tmp, "dense"), os.path.join(tmp, "sparse")
    make_tiny.make_tiny(dd, seed=11, topk=2048)
    make_tiny.make_tiny(ds, seed=11, topk=8)
    _test_tiny_format(chk, dd)
    ids = [5, 17, 300, 5, 0, 511, 42, 42, 44, 45, 46, 47, 1, 300]
    T = len(ids)
    runs = {}
    for tag, d in (("dense topk=2048", dd), ("sparse topk=8", ds)):
        m, ob = _run_tiny(d, ids, "block")
        runs[tag] = (m, ob)
        c = m.cfg
        fl = [k for k, v in ob.items() if v.dtype.kind == "f"]
        chk(f"{tag}: all {len(fl)} float arrays are float32 and finite, logits [{T}, {c.vocab}]",
            all(ob[k].dtype == np.float32 and np.all(np.isfinite(ob[k])) for k in fl)
            and ob["logits"].shape == (T, c.vocab) and ob["h"].shape == (T, c.dim))
        _, ot = _run_tiny(d, ids, "token")
        chk(f"{tag}: block-wise == token-wise, bit for bit, on all {len(ob)} arrays", _same(ob, ot))
        _, oc = _run_tiny(d, ids, "calls")
        _, os_ = _run_tiny(d, ids, ("split", 5))
        chk(f"{tag}: one call of {T} tokens == {T} calls of 1 token == calls of 5 + {T - 5} tokens (bit for bit)",
            _same(ob, oc) and _same(ob, os_))
        _, on = _run_tiny(d, ids, "block", keep=False)
        chk(f"{tag}: weights reloaded per block / experts decoded on demand == cached weights (bit for bit)",
            _same(ob, on))
        worst, nw = _closed_form_error(m, ob)
        chk(f"{tag}: closed-form wide-residual reads (spec 02 section 2.5) over {nw} writes", worst < 2e-4,
            f"max |closed form - recursion| = {worst:.1e}")
        # block 0 reads before any write: mix = (r0 + r1 + r2) * e
        W0 = m.block(0)
        e0 = ob["emb"]
        x0 = np.stack([rmsnorm((W0.rA[0] + W0.rA[1] + W0.rA[2]) * e0[t], W0.gA, c.norm_eps) for t in range(T)])
        chk(f"{tag}: block-0 mixer read == RMSNorm((r0 + r1 + r2) * embedding)", np.allclose(x0, ob["b0.x"], atol=1e-5))
        # independent float64 implementation
        nv = _naive_forward(d, ids, mtp_k=3)
        dl = float(np.max(np.abs(ob["logits"] - np.array(nv["logits"]))))
        dh = float(np.max(np.abs(ob["h"] - np.array(nv["h"]))))
        ids_ok = all(ob[f"b{b}.ids"][t].tolist() == nv["ids"][(b, t)] for (b, t) in nv["ids"])
        sel_ok = all([int(v) for v in ob[f"b{b}.sel"][t] if v >= 0] == nv["sel"][(b, t)] for (b, t) in nv["sel"])
        chk(f"{tag}: logits and hidden vs the independent float64 scalar-index implementation", dl < 2e-3 and dh < 2e-3,
            f"max |dlogit| {dl:.1e}, max |dh| {dh:.1e}")
        chk(f"{tag}: expert selections ({len(nv['ids'])} token-blocks) and attended sets ({len(nv['sel'])}) identical "
            f"to the float64 implementation", ids_ok and sel_ok)
        # MTP head
        mo = mtp_run(m, ids, ob["h"], ob["logits"][-1], 3)
        dm = float(np.max(np.abs(mo["mtp.m"] - np.array(nv["mtp_m"]))))
        chk(f"{tag}: MTP head (prefill {T - 1} slots + 3 chained drafts) vs the float64 implementation",
            dm < 2e-3 and mo["mtp.draft"].tolist() == nv["mtp_draft"] and int(mo["mtp.s"][0]) == nv["mtp_s"]
            and mo["mtp.m"].shape == (T - 1 + 3, c.dim) and mo["mtp.m"].dtype == np.float32,
            f"max |dm| {dm:.1e}, drafts {mo['mtp.draft'].tolist()}")
        # MTP slots are functions of the true pairs only: speculative rows are overwritten by the catch-up
        head = MtpHead(m)
        ms = [head.step(ids[p + 1], ob["h"][p], p, False)[0] for p in range(4)]
        head.draft(7, ob["h"][4], 4, 3)                           # speculative slots 4..6
        ms += [head.step(ids[p + 1], ob["h"][p], p, False)[0] for p in range(4, T - 1)]
        chk(f"{tag}: MTP slots recomputed after a speculative round equal a from-scratch MTP prefill",
            np.array_equal(np.stack(ms), mo["mtp.m"][:T - 1]))
    od, os2 = runs["dense topk=2048"][1], runs["sparse topk=8"][1]
    c = runs["sparse topk=8"][0].cfg
    att = [b for b, sp in enumerate(c.blocks) if sp.mixer == "*"]
    sel_ok = True
    for b in att:
        for t in range(T):
            s = [int(v) for v in os2[f"b{b}.sel"][t] if v >= 0]
            sel_ok = sel_ok and s == sorted(set(s)) and all(0 <= v <= t for v in s) and len(s) == min(t + 1, 8)
            sel_ok = sel_ok and [int(v) for v in od[f"b{b}.sel"][t] if v >= 0] == list(range(t + 1))
    dropped = sum(1 for b in att for t in range(8, T) if t not in os2[f"b{b}.sel"][t])
    chk("sparse regime: context <= topk attends to every position; beyond it exactly topk causal positions",
        sel_ok and any(len(set(os2[f"b{b}.sel"][t].tolist()) - {-1}) == 8 and
                       set(os2[f"b{b}.sel"][t].tolist()) != set(range(t - 7, t + 1)) for b in att for t in range(9, T)),
        f"the current token is not among the selected in {dropped} of {len(att) * (T - 8)} sparse rows")
    chk("sparse regime: rows 0..7 bit-identical to the dense run, rows 8.. differ",
        np.array_equal(od["logits"][:8], os2["logits"][:8]) and np.array_equal(od["b2.S"][:8], os2["b2.S"][:8])
        and not np.array_equal(od["logits"][8:], os2["logits"][8:]),
        f"max |dlogit| rows 8..{T - 1}: {float(np.max(np.abs(od['logits'][8:] - os2['logits'][8:]))):.3f}")
    # literal GDP loop vs rewrite on the real tiny inputs: recompute block 0 of the dense run with the rewrite
    m, ob = runs["dense topk=2048"]
    c, G = m.cfg, m.block(0).gdp
    st = GdpState(c)
    worst = 0.0
    for t in range(T):
        x = ob["b0.x"][t]
        H, dk, dv, R = c.gdp_heads, c.gdp_dk, c.gdp_dv, c.gdp_r
        m_raw = np.concatenate([G.wq @ x, G.wk @ x, G.wv @ x])
        a = st.hist[:, 0] * G.conv[:, 0] + st.hist[:, 1] * G.conv[:, 1] + st.hist[:, 2] * G.conv[:, 2] + m_raw * G.conv[:, 3]
        mm = silu(a)
        st.hist = np.concatenate([st.hist[:, 1:], m_raw[:, None]], axis=1)
        q = mm[:H * dk].reshape(H, dk)
        k = mm[H * dk:H * dk + H * R * dk].reshape(H, R, dk)
        v = mm[H * dk + H * R * dk:].reshape(H, R, dv)
        alpha = np.exp(G.negA * softplus(G.wd @ x + G.dt_bias))
        beta = sigmoid(G.wb @ x).reshape(H, R)
        qn = q / np.sqrt(np.sum(q * q, axis=1, keepdims=True) + F32(1e-6))
        kn = k / np.sqrt(np.sum(k * k, axis=2, keepdims=True) + F32(1e-6))
        o = np.empty((H, dv), dtype=np.float32)
        for h in range(H):
            o[h], st.S[h] = gdp_recur_rewrite(st.S[h], alpha[h], beta[h], kn[h], v[h], qn[h], F32(dk ** -0.5))
        z = (o.reshape(-1) * silu(G.wg @ x)).reshape(H, dv)
        y = (z / np.sqrt(np.mean(z * z, axis=1, keepdims=True) + c.norm_eps)).reshape(-1) * G.onorm
        worst = max(worst, float(np.max(np.abs(y - ob["b0.y"][t]))))
    worst = max(worst, float(np.max(np.abs(st.S - ob["b0.gdpS"]))))
    chk("GDP block 0 of the tiny model recomputed with the rank-3 rewrite: same y for every token, same final state",
        worst < 1e-4, f"max abs difference {worst:.1e}")
    # CLI round trip
    npz = os.path.join(tmp, "dump.npz")
    a = SimpleNamespace(ckpt=ds, ids=",".join(map(str, ids[:10])), out=npz, params=None, max_blocks=None, gen=4, mtp=2,
                        tokenwise=False, quiet=True)
    run_cli(a)
    with np.load(npz) as zf:
        z = {k: zf[k] for k in zf.files}
    need = ["ids", "logits", "h", "b0.gdpS", "gen_ids", "mtp.m", "mtp.draft"]
    for b, sp in enumerate(c.blocks):
        need += [f"b{b}.x", f"b{b}.u", f"b{b}.S", f"b{b}.y" if sp.mixer == "M" else f"b{b}.o"]
        if sp.ffn == "E":
            need += [f"b{b}.{k}" for k in ("xs", "logits", "ids", "w", "r", "z", "routed", "shared")]
    n = 10 + 3
    m2, o2 = _run_tiny(ds, z["ids"].tolist(), "token")
    chk("CLI: --gen 4 --mtp 2 writes every documented array; greedy continuation == token-wise recomputation",
        all(k in z for k in need) and z["ids"].shape == (n,) and z["logits"].shape == (n, c.vocab)
        and z["b2.S"].shape == (n, 3, c.dim) and z["b2.ids"].shape == (n, c.top_k)
        and z["b0.gdpS"].shape == (c.gdp_heads, c.gdp_dv, c.gdp_dk)
        and z["ids"][:10].tolist() == ids[:10] and z["ids"][10:].tolist() == z["gen_ids"][:3].tolist()
        and [int(np.argmax(z["logits"][9 + i])) for i in range(4)] == z["gen_ids"].tolist()
        and np.array_equal(z["logits"], o2["logits"]) and np.array_equal(z["b0.gdpS"], o2["b0.gdpS"]))
    a.max_blocks, a.gen, a.mtp, a.out = 3, 0, 0, None
    o3 = run_cli(a)
    chk("CLI: --max-blocks 3 runs blocks 0..2 only", "b2.S" in o3 and "b3.S" not in o3
        and np.array_equal(o3["b2.S"], z["b2.S"][:10]))
    # error handling
    chk("bad inputs are refused (token id out of range, missing params, unsupported sharing)",
        _expect_fatal(lambda: Model(dd).forward([512])) and _expect_fatal(lambda: Model(dd, os.path.join(tmp, "nope.json")))
        and _expect_fatal(lambda: make_config(dict(runs["dense topk=2048"][0].params,
                                                   dsa=dict(topk=8, n_heads=2, head_dim=32, norm_eps=1e-6, sharing="shared")))))


# ---- review tests: a second, BATCH-form float64 implementation and adversarial cases ---------------------------
# Written independently, directly from docs/spec, in the batched form of spec 02 section 1.3. It shares no code with
# sections 1-9 nor with _naive_forward: own safetensors reader (BF16 decoded from its bit fields), FP8 rounding by
# exhaustive search over the 127 grid magnitudes, MXFP4 from the E2M1 bit fields, GDP as a full-sequence FIR followed
# by the expansion into R pseudo-steps of the plain gated delta rule (spec 03 section 7), attention as one masked
# T x T softmax, MTP rows recomputed from scratch for every draft step (no cache, no truncation logic).

_RV_GRID = np.array([m * 2.0 ** -9 for m in range(8)] +
                    [(8 + m) * 2.0 ** (E - 10) for E in range(1, 16) for m in range(8) if not (E == 15 and m == 7)])
_RV_NEVER_FP8 = (".w_decay", ".w_beta", "_conv1d", ".gate", ".indexer.wk", ".indexer.weights_proj")


def _rv_load(d):
    t = {}
    for p in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
        with open(p, "rb") as f:
            buf = f.read()
        n = int.from_bytes(buf[:8], "little")
        for k, v in json.loads(buf[8:8 + n].decode("utf-8")).items():
            if k == "__metadata__":
                continue
            b, e = v["data_offsets"]
            raw = buf[8 + n + b:8 + n + e]
            if v["dtype"] == "BF16":
                u = np.frombuffer(raw, "<u2").astype(np.int64)
                ex, man = (u >> 7) & 0xFF, u & 0x7F
                a = np.where(ex == 0, man / 128.0 * 2.0 ** -126, (1.0 + man / 128.0) * 2.0 ** (ex - 127.0))
                a = np.where(u >> 15, -a, a)
            elif v["dtype"] == "F32":
                a = np.frombuffer(raw, "<f4").astype(np.float64)
            else:
                a = np.frombuffer(raw, np.uint8)
            assert k not in t
            t[k] = a.reshape(v["shape"])
    return t


def _rv_fp8(w, s):
    """Nearest of the 127 E4M3 magnitudes by exhaustive search, ties to the even code, saturation at 448; x scale.
    Returns (W_eff float64, number of saturated elements)."""
    sc = np.kron(s, np.ones((1, 32)))
    x = w / sc
    nsat = int(np.count_nonzero(np.abs(x) > 448.0))
    x = np.clip(x, -448.0, 448.0)
    a = np.abs(x).reshape(-1)
    q = np.empty_like(a)
    for i0 in range(0, a.size, 8192):
        dist = np.abs(a[i0:i0 + 8192, None] - _RV_GRID[None, :])
        cand = dist == dist.min(axis=1)[:, None]
        first = cand.argmax(axis=1)
        idx = np.where(cand.sum(axis=1) == 1, first, np.where(first % 2 == 0, first, first + 1))
        q[i0:i0 + 8192] = _RV_GRID[idx]
    return np.where(np.signbit(x), -1.0, 1.0) * q.reshape(x.shape) * sc, nsat


def _rv_mxfp4(codes, scales):
    out = codes.shape[0]
    nib = np.stack([codes & 15, codes >> 4], axis=-1).reshape(out, -1).astype(np.int64)   # element 2j low, 2j+1 high
    e, m = (nib >> 1) & 3, nib & 1
    mag = np.where(e == 0, m * 0.5, (1.0 + m * 0.5) * 2.0 ** (e - 1.0))
    val = np.where(nib >> 3, -mag, mag)
    return (val.reshape(out, -1, 32) * (2.0 ** (scales.astype(np.float64) - 127.0))[:, :, None]).reshape(out, -1)


def _rv_forward(d, ids, mtp_k=0):
    T_ = _rv_load(d)
    with open(os.path.join(d, "params.json"), "r", encoding="utf-8") as f:
        P = json.load(f)
    eps, cl = P["norm_eps"], P["squared_relu_tanh_clamp_scale"]
    g = P["gdp"]
    H, dk, dv, R, CW = g["n_qk_heads"], g["qk_head_dim"], g["v_head_dim"], g["num_householder"], g["conv_kernel_size"]
    Hh, hd = P["n_heads"], P["head_dim"]
    Hi, Di = P["dsa"]["n_heads"], P["dsa"]["head_dim"]
    E, K, rscale = P["moe"]["num_experts"], P["moe"]["num_experts_per_tok"], P["moe"]["routed_scale"]
    mf = P["residual"]["wide_residual"]["retention"]["max_forget"]
    n = len(ids)
    res, wc = {"_nsat": 0}, {}

    def sg(z):
        return 1.0 / (1.0 + np.exp(-z))

    def rmsn(x, gname):
        return x / np.sqrt((x ** 2).mean(axis=-1, keepdims=True) + eps) * T_[gname]

    def lnorm(x, pfx, e):
        mu = x.mean(axis=-1, keepdims=True)
        return (x - mu) / np.sqrt(((x - mu) ** 2).mean(axis=-1, keepdims=True) + e) * T_[pfx + ".weight"] + T_[pfx + ".bias"]

    def actf(a):
        return np.maximum(cl * np.tanh(a / cl), 0.0) ** 2

    def W(base):
        if base not in wc:
            w = T_[base + ".weight"]
            if base + ".qscale_weight" in T_ and not base.endswith(_RV_NEVER_FP8):
                w, ns = _rv_fp8(w, T_[base + ".qscale_weight"])
                res["_nsat"] += ns
            wc[base] = w
        return wc[base]

    def gdp(p, X):
        Tn = X.shape[0]
        Mraw = np.concatenate([X @ W(p + "wq").T, X @ W(p + "wk").T, X @ W(p + "wv").T], axis=1)
        cw = np.concatenate([T_[p + "q_conv1d.weight"], T_[p + "k_conv1d.weight"], T_[p + "v_conv1d.weight"]])
        Mp = np.concatenate([np.zeros((CW - 1, Mraw.shape[1])), Mraw])          # zero history before the sequence
        A = sum(Mp[i:i + Tn] * cw[:, i] for i in range(CW))                     # tap CW-1 multiplies the current token
        M = A * sg(A)
        gate, dlog, blog = X @ W(p + "wo_gate").T, X @ W(p + "w_decay").T, X @ W(p + "w_beta").T
        q = M[:, :H * dk].reshape(Tn, H, dk)
        k = M[:, H * dk:H * dk + H * R * dk].reshape(Tn, H, R, dk)
        v = M[:, H * dk + H * R * dk:].reshape(Tn, H, R, dv)
        qn = q / np.sqrt((q ** 2).sum(-1, keepdims=True) + 1e-6)
        kn = k / np.sqrt((k ** 2).sum(-1, keepdims=True) + 1e-6)
        zz = dlog + T_[p + "decay.dt_bias"]
        gl = -np.exp(T_[p + "decay.A_log"]) * np.where(zz > 20, zz, np.log(1.0 + np.exp(np.minimum(zz, 20))))
        beta = sg(blog).reshape(Tn, H, R)
        St, o = np.zeros((H, dv, dk)), np.zeros((Tn, H, dv))
        for t in range(Tn):
            for u in range(R):                     # pseudo-step u: decay only on the first, query only on the last
                gg = gl[t] if u == 0 else np.zeros(H)
                qq = qn[t] if u == R - 1 else np.zeros((H, dk))
                St = St * np.exp(gg)[:, None, None]
                vv = beta[t, :, u, None] * (v[t, :, u] - np.einsum("hij,hj->hi", St, kn[t, :, u]))
                St = St + np.einsum("hi,hj->hij", vv, kn[t, :, u])
                o[t] += np.einsum("hij,hj->hi", St, qq) / np.sqrt(dk)
        z = (o.reshape(Tn, -1) * (gate * sg(gate))).reshape(Tn, H, dv)
        y = (z / np.sqrt((z ** 2).mean(-1, keepdims=True) + eps)).reshape(Tn, -1) * T_[p + "o_norm.weight"]
        return y @ W(p + "wo").T, y, St, Mp[Mp.shape[0] - (CW - 1):].T        # history = last CW-1 raw rows

    def attn(p, X, top, ieps):
        Tn = X.shape[0]
        Q = (X @ W(p + "wq").T).reshape(Tn, Hh, hd)
        Kc, Vc = X @ W(p + "wk").T, X @ W(p + "wv").T
        IK = lnorm(X @ W(p + "indexer.wk").T, p + "indexer.k_norm", ieps)
        allowed = np.tril(np.ones((Tn, Tn), dtype=bool))
        if Tn > top:
            IQ = (lnorm(X, p + "indexer.q_input_norm", ieps) @ W(p + "indexer.wq_b").T).reshape(Tn, Hi, Di)
            Wt = (X @ W(p + "indexer.weights_proj").T) / np.sqrt(Hi * Di)
            score = np.einsum("tg,tgj->tj", Wt, np.maximum(np.einsum("tgd,jd->tgj", IQ, IK), 0.0))
            for t in range(top, Tn):               # context length t + 1 > top
                keep = np.lexsort((np.arange(t + 1), -score[t, :t + 1]))[:top]
                allowed[t] = False
                allowed[t, keep] = True
        lg = np.where(allowed[:, None, :], np.einsum("thd,jd->thj", Q, Kc) / np.sqrt(hd), -np.inf)
        pr = np.exp(lg - lg.max(axis=-1, keepdims=True))
        pr = pr / pr.sum(axis=-1, keepdims=True)
        o = np.einsum("thj,jd->thd", pr, Vc).reshape(Tn, Hh * hd)
        return o @ W(p + "wo").T, o, [np.nonzero(allowed[t])[0].tolist() for t in range(Tn)], Kc, IK

    def moe(p, Xs, F):
        lg = Xs @ T_[p + "gate.weight"].T
        sc = sg(lg)
        key = sc + T_[p + "router_biases"]
        r = Xs @ W(p + "routed_expert_down_proj").T
        idl, wl, z = [], [], np.zeros_like(r)
        for t in range(Xs.shape[0]):
            sel = np.lexsort((np.arange(E), -key[t]))[:K]
            w = sc[t, sel] / sc[t, sel].sum() * rscale
            for kk, e in enumerate(sel):
                if (p, e) not in wc:
                    wc[(p, e)] = (_rv_mxfp4(T_[f"{p}experts.{e}.w1.weight"], T_[f"{p}experts.{e}.w1.weight_scale"]),
                                  _rv_mxfp4(T_[f"{p}experts.{e}.w2.weight"], T_[f"{p}experts.{e}.w2.weight_scale"]))
                z[t] += w[kk] * (wc[(p, e)][1] @ actf(wc[(p, e)][0] @ r[t]))
            idl.append(sel.tolist())
            wl.append(w)
        routed = rmsn(z, p + "routed_expert_norm.weight") @ W(p + "routed_expert_up_proj").T
        shared = actf(F @ W(p + "shared_experts.w1").T) @ W(p + "shared_experts.w2").T
        return routed, shared, dict(logits=lg, ids=np.array(idl), w=np.array(wl), r=r, z=z)

    def conn(pfx):
        return (sg(T_[pfx + ".reader.read_logit"]), 2.0 * sg(T_[pfx + ".writer.write_logit"]),
                1.0 - mf * sg(-T_[pfx + ".writer.discount.retention_logit"]))

    blocks = []
    for i, ch in enumerate(P["hybrid_layer_pattern"]):
        if ch in "M*":
            blocks.append([ch, None, i, None])
        else:
            blocks[-1][1], blocks[-1][3] = ch, i
    emb = T_["tok_embeddings.weight"]
    S = np.repeat(emb[np.array(ids)][:, None, :], 3, axis=1)                    # [T, 3, dim]
    res["emb"] = S[:, 0].copy()
    for b, (mx, ff, i, j) in enumerate(blocks):
        p = f"layers.{i}."
        rA, wA, rhoA = conn(p + "attention_connection")
        x = res[f"b{b}.x"] = rmsn(np.einsum("s,tsd->td", rA, S), p + "attention_norm.weight")
        if ff == "E":
            xs = res[f"b{b}.xs"] = rmsn(np.einsum("s,tsd->td", sg(T_[p + "shortcut_moe_reader.read_logit"]), S),
                                        p + "shortcut_moe_pre_norm.weight")
        if mx == "M":
            u, res[f"b{b}.y"], res[f"b{b}.gdpS"], res[f"b{b}.gdpH"] = gdp(p + "attention.", x)
        else:
            u, res[f"b{b}.o"], res[f"b{b}.sel"], res[f"b{b}.K"], res[f"b{b}.IK"] = attn(
                p + "attention.", x, P["dsa"]["topk"], P["dsa"]["norm_eps"])
        res[f"b{b}.u"] = u
        S = rhoA[None, :, None] * S + wA[None, :, None] * u[:, None, :]
        if ff is not None:
            pf = p if ff == "E" else f"layers.{j}."
            rF, wF, rhoF = conn(pf + "ffn_connection")
            f = res[f"b{b}.f"] = rmsn(np.einsum("s,tsd->td", rF, S), pf + "ffn_norm.weight")
            if ff == "-":
                u2 = actf(f @ W(pf + "ffn.ffn.w1").T) @ W(pf + "ffn.ffn.w2").T
            else:
                res[f"b{b}.routed"], res[f"b{b}.shared"], mm = moe(p, xs, f)
                for kk, vv in mm.items():
                    res[f"b{b}.{kk}"] = vv
                u2 = res[f"b{b}.routed"] + res[f"b{b}.shared"]
            res[f"b{b}.u2"] = u2
            S = rhoF[None, :, None] * S + wF[None, :, None] * u2[:, None, :]
        res[f"b{b}.S"] = S.copy()
    h = res["h"] = rmsn(np.einsum("s,tsd->td", sg(T_["wide_residual_readout.read_logit"]), S), "norm.weight")
    res["logits"] = h @ T_["output.weight"].T
    if mtp_k:
        p, md = "mtp_layers.0.", P["mtp"]["dsa"]

        def rows(toks, gs):                        # the whole MTP block over all rows, from scratch
            x = np.concatenate([rmsn(emb[np.array(toks)], "mtp_norm_e.weight"), rmsn(gs, "mtp_norm_h.weight")],
                               axis=1) @ W("mtp_linear").T
            a = attn(p + "attention.", rmsn(x, p + "attention_norm.weight"), md["topk"], md["norm_eps"])[0]
            r = x + a
            routed, shared, mm = moe(p, rmsn(x, p + "shortcut_moe_pre_norm.weight"), rmsn(r, p + "ffn_norm.weight"))
            return rmsn(r + routed + shared, "mtp_norm.weight"), mm["ids"]

        toks, gs = list(ids[1:]), [h[q] for q in range(n - 1)]
        tok, gh, drafts = int(np.argmax(res["logits"][-1])), h[n - 1], []
        res["mtp.s"] = tok
        for _ in range(mtp_k):
            toks.append(tok)
            gs.append(gh)
            m, mids = rows(toks, np.array(gs))
            gh = m[-1]
            tok = int(np.argmax(gh @ T_["output.weight"].T))
            drafts.append(tok)
        res["mtp.m"], res["mtp.ids"], res["mtp.draft"] = m, mids, drafts
    return res


def _rv_ncref(d, ids, mtp_k=3, blockwise=True, split=None):
    """ncref on a checkpoint directory: all dumps + final states (+ MTP run)."""
    m = Model(d)
    D = Dump()
    if split is None:
        h = m.forward(ids, D, blockwise)
    else:
        h = np.concatenate([m.forward(ids[:split], D, blockwise), m.forward(ids[split:], D, blockwise)])
    out = D.finish()
    out["h"], out["logits"] = h, m.unembed(h)
    for b, sp in enumerate(m.cfg.blocks):
        if sp.mixer == "M":
            out[f"b{b}.gdpS"], out[f"b{b}.gdpH"] = m.state[b].S.copy(), m.state[b].hist.copy()
        else:
            out[f"b{b}.K"], out[f"b{b}.IK"] = m.state[b].K[:m.state[b].n].copy(), m.state[b].IK[:m.state[b].n].copy()
    mo = mtp_run(m, ids, h, out["logits"][-1], mtp_k) if mtp_k else None
    return m, out, mo


def _rv_compare(out, mo, ref, tol=5e-5):
    """(worst relative error, list of problems) of ncref's arrays against the batch reference, every array."""
    worst, bad = 0.0, []
    for k, v in ref.items():
        if k in ("mtp.s", "mtp.draft", "_nsat"):
            continue
        src = mo if k.startswith("mtp.") else out
        if src is None or k not in src:
            bad.append(f"missing {k}")
        elif k.endswith(".sel"):
            if [[int(x) for x in row if x >= 0] for row in src[k]] != v:
                bad.append(f"{k}: attended sets differ")
        elif np.asarray(src[k]).shape != np.asarray(v).shape:
            bad.append(f"{k}: shape {np.asarray(src[k]).shape} vs {np.asarray(v).shape}")
        elif np.asarray(src[k]).dtype.kind in "iu":
            if not np.array_equal(src[k], v):
                bad.append(f"{k}: integer arrays differ")
        else:
            err = float(np.max(np.abs(src[k] - v)) / (1.0 + np.max(np.abs(v)))) if np.asarray(v).size else 0.0
            worst = max(worst, err)
            if not err <= tol:
                bad.append(f"{k}: relative error {err:.1e}")
    if mo is not None and (int(mo["mtp.s"][0]) != ref["mtp.s"] or mo["mtp.draft"].tolist() != ref["mtp.draft"]):
        bad.append("MTP drafts differ")
    return worst, bad


def _rv_write_ckpt(d, tensors, params, make_tiny):
    """One shard, no index.json (exercises the glob path of the reader)."""
    os.makedirs(d, exist_ok=True)
    make_tiny.write_shard(os.path.join(d, "consolidated.safetensors"), [(n, dt, a) for n, (dt, a) in tensors.items()])
    with open(os.path.join(d, "params.json"), "w", encoding="utf-8") as f:
        json.dump(params, f)


def _rv_test_reader(chk, tmp):
    """Safetensors reader against hand-written files: __metadata__, unpadded header, header order != data order, a
    gap between tensors, 0-d and 3-d tensors, an unsupported dtype, row ranges; and every malformed case."""
    rng = np.random.default_rng(21)

    def shard(path, entries, blob, pad=0):
        js = json.dumps(entries).encode("utf-8") + b" " * pad
        with open(path, "wb") as f:
            f.write(struct.pack("<Q", len(js)) + js + blob)

    a = rng.integers(0, 65536, (5, 3, 2)).astype("<u2")
    bq = rng.standard_normal((4, 7)).astype("<f4")
    c8 = rng.integers(0, 256, (6, 5)).astype(np.uint8)
    s0 = np.array(1.5, dtype="<f4")
    i64 = np.arange(3, dtype="<i8")
    d = os.path.join(tmp, "rd_ok")
    os.makedirs(d)
    shard(os.path.join(d, "consolidated-x.safetensors"),
          {"t.a": {"dtype": "BF16", "shape": [5, 3, 2], "data_offsets": [33, 93]},
           "__metadata__": {"format": "pt"},
           "t.c": {"dtype": "U8", "shape": [6, 5], "data_offsets": [0, 30]}},
          c8.tobytes() + b"\xAA\xBB\xCC" + a.tobytes())
    shard(os.path.join(d, "consolidated-y.safetensors"),
          {"t.i": {"dtype": "I64", "shape": [3], "data_offsets": [0, 24]},
           "t.s": {"dtype": "F32", "shape": [], "data_offsets": [24, 28]},
           "t.b": {"dtype": "F32", "shape": [4, 7], "data_offsets": [28, 140]}},
          i64.tobytes() + s0.tobytes() + bq.tobytes(), pad=5)
    ck = Ckpt(d)
    fa = ck.f32("t.a")
    ok = sorted(ck.t) == ["t.a", "t.b", "t.c", "t.i", "t.s"] and ck.weight_map is None
    ok = ok and np.array_equal(np.array(ck.raw("t.a")), a) and fa.dtype == np.float32 and fa.shape == (5, 3, 2)
    ok = ok and np.array_equal(fa.view(np.uint32), a.astype(np.uint32) << 16)
    ok = ok and np.array_equal(np.array(ck.raw("t.a", 2, 5)), a[2:5]) and np.array_equal(np.array(ck.raw("t.a", 4, 5)), a[4:5])
    ok = ok and np.array_equal(ck.f32("t.b"), bq) and np.array_equal(ck.f32("t.b", 1, 3), bq[1:3])
    ok = ok and np.array_equal(ck.u8("t.c"), c8) and np.array_equal(np.array(ck.raw("t.c", 5, 6)), c8[5:6])
    ok = ok and ck.f32("t.s").shape == () and float(ck.f32("t.s")) == 1.5 and ck.shape("t.i") == (3,)
    chk("reader: metadata entry, unpadded / padded header, shuffled data order with a gap, 0-d and 3-d tensors, row "
        "ranges", ok)
    chk("reader: wrong dtype, unsupported dtype, missing tensor and bad row ranges are refused",
        all(_expect_fatal(fn) for fn in (lambda: ck.u8("t.b"), lambda: ck.f32("t.c"), lambda: ck.raw("t.i"),
                                         lambda: ck.f32("t.nope"), lambda: ck.raw("t.a", 2, 2),
                                         lambda: ck.raw("t.a", 3, 6), lambda: ck.raw("t.a", -1, 2))))
    del ck
    bad = []

    def case(name, files, index=None, sub=None):
        dd = os.path.join(tmp, "rd_" + name)
        os.makedirs(dd)
        for fn, (entries, blob) in files.items():
            if sub and fn == sub:
                os.makedirs(os.path.join(dd, "sub"), exist_ok=True)
                shard(os.path.join(dd, "sub", fn), entries, blob)
            else:
                shard(os.path.join(dd, fn), entries, blob)
        if index is not None:
            with open(os.path.join(dd, "consolidated.safetensors.index.json"), "w", encoding="utf-8") as f:
                json.dump(index, f)
        return dd

    e1 = {"p": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]}}
    e2 = {"q": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]}}
    blob = b"\x01\x02\x03\x04"
    bad.append(_expect_fatal(lambda: Ckpt(case("dup", {"consolidated-1.safetensors": (e1, blob),
                                                       "consolidated-2.safetensors": (e1, blob)}))))
    bad.append(_expect_fatal(lambda: Ckpt(case("size", {"consolidated-1.safetensors": (
        {"p": {"dtype": "BF16", "shape": [4], "data_offsets": [0, 4]}}, blob)}))))
    bad.append(_expect_fatal(lambda: Ckpt(case("eof", {"consolidated-1.safetensors": (
        {"p": {"dtype": "U8", "shape": [5], "data_offsets": [0, 5]}}, blob)}))))
    dd = case("hdr", {})
    with open(os.path.join(dd, "consolidated-1.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", 1000) + b"{}")
    bad.append(_expect_fatal(lambda: Ckpt(dd)))
    bad.append(_expect_fatal(lambda: Ckpt(case("empty", {}))))
    two = {"consolidated-1.safetensors": (e1, blob), "consolidated-2.safetensors": (e2, blob)}
    bad.append(_expect_fatal(lambda: Ckpt(case("ix_missing", two, {"weight_map": {
        "p": "consolidated-1.safetensors", "zz": "consolidated-2.safetensors"}}))))
    bad.append(_expect_fatal(lambda: Ckpt(case("ix_wrong", two, {"weight_map": {
        "p": "consolidated-2.safetensors", "q": "consolidated-1.safetensors"}}))))
    bad.append(_expect_fatal(lambda: Ckpt(case("ix_outside", two, {"weight_map": {
        "p": "../rd_ix_wrong/consolidated-1.safetensors"}}))))
    chk("reader: duplicate tensor, size mismatch, data past the end of file, bad header length, no shard, index.json "
        "naming an absent tensor / the wrong shard / a path outside the directory are all refused", all(bad), str(bad))
    ck = Ckpt(case("ix_subset", two, {"metadata": {"total_size": 8}, "weight_map": {"p": "consolidated-1.safetensors"}}))
    ck2 = Ckpt(case("ix_sub", two, {"weight_map": {"p": "consolidated-1.safetensors",
                                                    "q": "sub/consolidated-2.safetensors"}},
                    sub="consolidated-2.safetensors"))
    chk("reader: index.json selects the shard set (an unlisted shard is not opened; a shard in a sub-directory is)",
        ck.has("p") and not ck.has("q") and len(ck.shards) == 1 and ck2.has("q") and ck2.u8("q").tolist() == [1, 2, 3, 4])


def _rv_test_fp8_extremes(chk):
    """MXFP8 rounding with scales from 2^-126 to 2^100, quotients that overflow to inf, saturation, signed zeros and
    every midpoint, against the exhaustive-search reference."""
    rng = np.random.default_rng(31)
    w = bf16_to_f32(f32_to_bf16((rng.standard_normal((40, 64)) * 2.0 ** rng.uniform(-30, 6, (40, 64))).astype(np.float32)))
    s = np.ldexp(F32(1.0), rng.integers(-20, 4, (40, 2)).astype(np.int32)).astype(np.float32)
    s[0], s[1], s[2] = F32(2.0 ** -126), F32(2.0 ** 100), F32(2.0 ** -71)
    w[0, :6] = [1.0, -1.0, 0.0, -0.0, 3e-38, -4e-37]                # 1 / 2^-126 = 2^126; BF16(3e-38) / 2^-126 ~ 2.55
    w[3, :32] = 448.0 * s[3, 0]                                     # exactly at the bound
    w[3, 5], w[3, 6], w[3, 7] = 449.0 * s[3, 0], -1e30, 1e30
    mid = (0.5 * (_RV_GRID[:-1] + _RV_GRID[1:])).astype(np.float32)[:64]
    w[4], s[4] = mid * F32(0.25), F32(0.25)                         # every midpoint of the low half of the grid
    w[5], s[5] = -(0.5 * (_RV_GRID[:-1] + _RV_GRID[1:])).astype(np.float32)[62:126] * F32(8.0), F32(8.0)
    with np.errstate(over="ignore"):
        got = fp8_weight(w, s)
        want, nsat = _rv_fp8(w.astype(np.float64), s.astype(np.float64))
    chk("MXFP8 extremes: scales 2^-126 .. 2^100, saturation, midpoints, signed zeros vs exhaustive grid search",
        np.array_equal(got.astype(np.float64), want) and np.array_equal(np.signbit(got), np.signbit(want))
        and nsat > 40 and got[0, 0] == F32(448.0) * s[0, 0] and got[3, 6] == F32(-448.0) * s[3, 0]
        and np.all(np.isfinite(got)), f"{nsat} saturated elements")


def _rv_test_sparse_ties(chk, kv="fp32"):
    """att_step in the sparse regime with exact score ties: all-zero head weights (every score is 0) must select the
    LOWEST positions, i.e. not the current token; negative head weights rank the non-positive dot products first.
    The float64 check reads the stored caches, so it holds for the FP8 cache mode as well (kv="fp8")."""
    rng = np.random.default_rng(41)
    c = SimpleNamespace(att_heads=2, att_head_dim=4, idx_heads=2, idx_dim=3)
    dim, topk, n = 6, 3, 9
    eps = F32(1e-6)

    def mk(iww):
        A = SimpleNamespace()
        for nme, shp in (("wq", (8, dim)), ("wk", (4, dim)), ("wv", (4, dim)), ("wo", (dim, 8)), ("iwq", (6, dim)),
                         ("iwk", (3, dim))):
            setattr(A, nme, rng.standard_normal(shp).astype(np.float32))
        A.iww = iww
        A.qn_w, A.qn_b = np.ones(dim, dtype=np.float32), np.zeros(dim, dtype=np.float32)
        A.kn_w, A.kn_b = np.ones(3, dtype=np.float32), np.zeros(3, dtype=np.float32)
        return A

    ok, detail, zero_ties = True, [], 0
    for label, iww in (("zero", np.zeros((2, dim), dtype=np.float32)),
                       ("negative", None)):
        A = mk(iww)
        st = AttState(c)
        xs_ = rng.standard_normal((n, dim)).astype(np.float32)
        for t in range(n):
            if label == "negative":                               # weight of both heads = -|.| for this token
                A.iww = -np.abs(rng.standard_normal((2, 1)).astype(np.float32)) * np.sign(xs_[t])[None, :] / F32(dim)
            out, o, sel = att_step(A, st, xs_[t], t, c, topk, eps, kv)
            x64 = xs_[t].astype(np.float64)
            L = t + 1
            if L <= topk:
                want = list(range(L))
                ok = ok and sel is None
            else:
                xn = x64 - x64.mean()
                xn = xn / np.sqrt((xn ** 2).mean() + 1e-6)
                iq = (A.iwq.astype(np.float64) @ xn).reshape(2, 3)
                wgt = (A.iww.astype(np.float64) @ x64) / np.sqrt(6.0)
                sc = [sum(wgt[g_] * max(0.0, float(iq[g_] @ st.IK[j_].astype(np.float64))) for g_ in range(2))
                      for j_ in range(L)]
                want = sorted(sorted(range(L), key=lambda j_: (-sc[j_], j_))[:topk])
                ok = ok and sel.tolist() == want
                if label == "zero":
                    ok = ok and want == [0, 1, 2]
                else:
                    ok = ok and all(v <= 0 for v in sc)
                    zero_ties = max(zero_ties, sum(1 for v in sc if v == 0.0))
            q = (A.wq.astype(np.float64) @ x64).reshape(2, 4)
            o64 = np.zeros(8)
            for hh in range(2):
                lg = np.array([q[hh] @ st.K[j_].astype(np.float64) for j_ in want]) / 2.0
                pr = np.exp(lg - lg.max())
                pr /= pr.sum()
                o64[hh * 4:(hh + 1) * 4] = sum(pj * st.V[j_].astype(np.float64) for pj, j_ in zip(pr, want))
            ok = ok and np.allclose(o, o64, atol=1e-5) and np.allclose(out, A.wo.astype(np.float64) @ o64, atol=1e-4)
        detail.append(f"{label}: last selection {sel.tolist()}")
    chk(f"sparse attention with exact score ties ({kv} caches): lowest positions win (current token excluded when "
        "every score is 0); negative head weights", ok and zero_ties >= 2,
        "; ".join(detail) + f"; up to {zero_ties} candidates tied at score 0 with negative weights")


def _rv_test_batch(chk, tmp):
    import make_tiny
    rng = np.random.default_rng(99)
    cfgs = [
        ("tiny dims, topk 8, 41 tokens (caches grow past 16 rows), saturating FP8 scales", {}, 8, 41, True),
        ("tiny dims, dense, 1 token", {}, 2048, 1, False),
        ("tiny dims, topk 8, 2 tokens", {}, 8, 2, False),
        ("dim 64, pattern *EM-MEM*E*EM, GDP 3 x dk 20 x dv 12, R 2, conv 3, attention 3 x 32, indexer 3 x 24, "
         "12 experts top-5, 2 shared experts, topk 5, 23 tokens",
         dict(dim=64, vocab=300, pattern="*EM-MEM*E*EM", ffn_hidden=160, gdp_heads=3, gdp_dk=20, gdp_dv=12, gdp_r=2,
              gdp_conv=3, att_heads=3, att_head_dim=32, idx_heads=3, idx_dim=24, n_experts=12, top_k=5, latent=64,
              exp_hidden=96, n_shared=2), 5, 23, False),
        ("dim 32, pattern M*EM-ME, GDP 1 head dv 24 > dk 8, R 1, conv 2, top-k = all 5 experts, dense, 19 tokens",
         dict(dim=32, vocab=64, pattern="M*EM-ME", ffn_hidden=64, gdp_heads=1, gdp_dk=8, gdp_dv=24, gdp_r=1, gdp_conv=2,
              att_heads=1, att_head_dim=32, idx_heads=1, idx_dim=8, n_experts=5, top_k=5, latent=32, exp_hidden=32,
              n_shared=1), 2048, 19, False),
        ("dim 32, pattern *EM*E, R 4, conv 5, top-1 expert, topk 1 (one attended position), 20 tokens",
         dict(dim=32, vocab=64, pattern="*EM*E", ffn_hidden=64, gdp_heads=2, gdp_dk=8, gdp_dv=8, gdp_r=4, gdp_conv=5,
              att_heads=2, att_head_dim=16, idx_heads=4, idx_dim=8, n_experts=6, top_k=1, latent=32, exp_hidden=64,
              n_shared=1), 1, 20, True),
    ]
    saved = dict(make_tiny.TINY)
    try:
        for i, (name, over, topk, T, sat) in enumerate(cfgs):
            make_tiny.TINY.clear()
            make_tiny.TINY.update(saved)
            make_tiny.TINY.update(over)
            d = os.path.join(tmp, f"rv{i}")
            make_tiny.make_tiny(d, seed=3 + i, topk=topk, sat=sat)
            ids = rng.integers(0, make_tiny.TINY["vocab"], T).tolist()
            try:
                m, out, mo = _rv_ncref(d, ids)
                ref = _rv_forward(d, ids, 3)
                worst, bad = _rv_compare(out, mo, ref)
                _, ot, _ = _rv_ncref(d, ids, 0, blockwise=False)
                if not all(np.array_equal(out[k], ot[k]) for k in out) or set(out) != set(ot):
                    bad.append("token-wise != block-wise")
                if T > 20:
                    _, os_, _ = _rv_ncref(d, ids, 0, split=13)
                    if not all(np.array_equal(out[k], os_[k]) for k in out):
                        bad.append("calls of 13 + rest != one call")
                if sat and not ref["_nsat"] > 0:
                    bad.append("no weight saturated although --sat was requested")
                n_arr = sum(1 for k in ref if not k.startswith("_"))
                chk(f"batch reference [{name}]: all {n_arr} arrays, expert ids, attended sets, final GDP / K / IK "
                    f"states, MTP head; block-wise == token-wise", not bad,
                    f"max relative error {worst:.1e}" + (f", {ref['_nsat']} saturated weights" if sat else "")
                    + (f"; PROBLEMS: {bad[:6]}" if bad else ""))
            except Fatal as e:
                chk(f"batch reference [{name}]", False, f"fatal: {e}")
    finally:
        make_tiny.TINY.clear()
        make_tiny.TINY.update(saved)

    # ---- MTP cache: truncation after the cache has grown, rows recomputed from true pairs -------------------------
    d = os.path.join(tmp, "rv0")
    ids = rng.integers(0, 512, 24).tolist()
    m, out, _ = _rv_ncref(d, ids, 0)
    head = MtpHead(m)
    full = [head.step(ids[p + 1], out["h"][p], p, False)[0] for p in range(23)]         # 23 rows: the cache grew
    g1, lg1 = head.step(7, out["h"][5], 5, True)                                        # back to slot 5, other pair
    g2, _ = head.step(9, g1, 6, False)
    fresh = MtpHead(m)
    for p in range(5):
        fresh.step(ids[p + 1], out["h"][p], p, False)
    f1, lf1 = fresh.step(7, out["h"][5], 5, True)
    f2, _ = fresh.step(9, f1, 6, False)
    chk("MTP cache: rewinding to slot 5 after 23 rows gives exactly the rows of a fresh head; a slot beyond the cache "
        "is refused", np.array_equal(g1, f1) and np.array_equal(g2, f2) and np.array_equal(lg1, lf1)
        and not np.array_equal(g1, full[5]) and head.st.n == 7 and _expect_fatal(lambda: head.step(1, g2, 9, False)))

    # ---- FP8 family rule (spec 01 section 1.3): GDP and latent projections with scales -----------------------------
    tensors = make_tiny.build_tensors(5)
    params = make_tiny.tiny_params(8)

    def add_scale(tt, name, shrink=1.0):
        w = bf16_to_f32(tt[name][1]).astype(np.float64)
        amax = np.abs(w).reshape(w.shape[0], -1, 32).max(axis=2)
        tt[name[:-len("weight")] + "qscale_weight"] = (
            "F32", (2.0 ** np.ceil(np.log2(amax / 448.0)) * shrink).astype(np.float32))

    fam = dict(tensors)
    gdp_slots = [i for i, ch in enumerate(params["hybrid_layer_pattern"]) if ch == "M"]
    for sl in gdp_slots:
        for leaf in ("wq", "wk", "wv", "wo_gate", "wo", "w_decay", "w_beta"):
            add_scale(fam, f"layers.{sl}.attention.{leaf}.weight", 0.5 if leaf == "wk" else 1.0)
    for n_ in [k for k in tensors if k.startswith("layers.") and k.endswith(("routed_expert_down_proj.weight",
                                                                             "routed_expert_up_proj.weight"))]:
        add_scale(fam, n_)
    d = os.path.join(tmp, "rv_fam")
    _rv_write_ckpt(d, fam, params, make_tiny)
    ids = rng.integers(0, 512, 12).tolist()
    m, out, mo = _rv_ncref(d, ids)
    ref = _rv_forward(d, ids, 3)
    worst, bad = _rv_compare(out, mo, ref)
    _, out0, _ = _rv_ncref(os.path.join(tmp, "rv0"), ids, 0)
    chk("FP8 family rule: GDP wq/wk/wv/wo_gate/wo and the trunk latent projections are MXFP8 when the families carry "
        "scales (w_decay / w_beta stay raw, the MTP latent projections stay BF16); no index.json",
        not bad and m.gdp_fp8 and m.latent_fp8 and not m.mtp_latent_fp8 and ref["_nsat"] > 0,
        f"max relative error {worst:.1e}; PROBLEMS: {bad[:6]}" if bad else f"max relative error {worst:.1e}")
    refused = []
    for label, edit in (("GDP family partially scaled", lambda tt: tt.pop(f"layers.{gdp_slots[1]}.attention.w_beta.qscale_weight")),
                        ("latent family partially scaled", lambda tt: tt.pop(next(k for k in tt if k.endswith("routed_expert_up_proj.qscale_weight")))),
                        ("GDP wq without scale in a scaled family", lambda tt: tt.pop(f"layers.{gdp_slots[0]}.attention.wq.qscale_weight")),
                        ("scale on the router gate", lambda tt: add_scale(tt, next(k for k in tt if k.endswith(".gate.weight")))),
                        ("scale on a conv kernel", None),
                        ("non power-of-two scale", None),
                        ("MXFP8 linear without scale", None)):
        tt = dict(fam)
        if edit is not None:
            edit(tt)
        elif label == "scale on a conv kernel":
            tt[f"layers.{gdp_slots[0]}.attention.q_conv1d.qscale_weight"] = ("F32", np.ones((64, 1), dtype=np.float32))
        elif label == "non power-of-two scale":
            k_ = "layers.1.ffn.ffn.w1.qscale_weight"
            sc = tt[k_][1].copy()
            sc[3, 1] *= F32(1.5)
            tt[k_] = ("F32", sc)
        else:
            tt.pop("layers.1.ffn.ffn.w2.qscale_weight")
        dd = os.path.join(tmp, f"rv_bad{len(refused)}")
        _rv_write_ckpt(dd, tt, params, make_tiny)
        refused.append(_expect_fatal(lambda: Model(dd).forward(ids[:2])))
    chk("FP8 scale policy: partially scaled families, a missing scale, a stray scale on gate / conv and a scale that is "
        "not a power of two are refused", all(refused), str(refused))

    # ---- CLI --lite -------------------------------------------------------------------------------------------------
    d = os.path.join(tmp, "rv0")
    a = SimpleNamespace(ckpt=d, ids=",".join(map(str, ids)), out=None, params=None, max_blocks=None, gen=3, mtp=2,
                        tokenwise=False, quiet=True, lite=False)
    full = run_cli(a)
    a.lite = True
    lite = run_cli(a)
    chk("CLI --lite: no per-block arrays, logits only for the last prompt row and the generated rows, same values",
        not any(k.startswith("b") and k not in ("b0.gdpS", "b0.gdpH") for k in lite) and "emb" not in lite
        and lite["logit_rows"].tolist() == [11, 12, 13] and np.array_equal(lite["logits"], full["logits"][11:])
        and np.array_equal(lite["h"], full["h"]) and np.array_equal(lite["ids"], full["ids"])
        and np.array_equal(lite["gen_ids"], full["gen_ids"]) and np.array_equal(lite["mtp.m"], full["mtp.m"])
        and np.array_equal(lite["b0.gdpS"], full["b0.gdpS"]) and "logit_rows" not in full
        and "mtp.pred" in full and "mtp.pred" not in lite and np.array_equal(lite["mtp.draft"], full["mtp.draft"]))
    pbad = os.path.join(tmp, "params_bad.json")
    with open(pbad, "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in m.params.items() if k != "gdp"}, f)
    a.ids, a.lite = "5,x7", False
    chk("malformed inputs give Fatal, not a traceback: params.json without a required block, non-integer --ids",
        _expect_fatal(lambda: Model(d, pbad)) and _expect_fatal(lambda: run_cli(a)))


# ---- FP8 cache mode (spec 04 sections 3.4, 5) ------------------------------------------------------------------------
def _bf_pow2_scale(amax):
    """Independent of fp8_pow2_scale: the smallest power of two >= fp32(amax / 448), by frexp (0 for 0; the smallest
    NORMAL float 2^-126 for a subnormal quotient)."""
    s = float(np.float32(amax) / np.float32(448.0))               # the fp32 quotient, as in the definition
    if s == 0.0:
        return 0.0
    mant, ex = np.frexp(s)                                        # s = mant * 2^ex, mant in [0.5, 1)
    p = 2.0 ** (ex - 1) if mant == 0.5 else 2.0 ** ex
    return max(p, 2.0 ** -126)


def _bf_fp8_row(x, group):
    """Brute force, float64: per group, scale by _bf_pow2_scale, clamp to +-448, nearest of the 127 E4M3 magnitudes
    by exhaustive search (ties -> even code), times the scale. Returns (values float64, scales, saturated count)."""
    x = np.asarray(x, dtype=np.float32).astype(np.float64)
    n = x.size
    g = n if group is None else group
    out, scales, nsat = np.zeros(n), [], 0
    for d0 in range(0, n, g):
        part = x[d0:d0 + g]
        sc = _bf_pow2_scale(np.max(np.abs(part)))
        scales.append(sc)
        if sc == 0.0:
            out[d0:d0 + g] = np.where(np.signbit(part), -0.0, 0.0)
            continue
        y = np.clip(part / sc, -448.0, 448.0)
        nsat += int(np.count_nonzero(np.abs(y) == 448.0))
        dist = np.abs(np.abs(y)[:, None] - _RV_GRID[None, :])
        cand = dist == dist.min(axis=1)[:, None]
        first = cand.argmax(axis=1)
        idx = np.where(cand.sum(axis=1) == 1, first, np.where(first % 2 == 0, first, first + 1))
        out[d0:d0 + g] = np.where(np.signbit(y), -1.0, 1.0) * _RV_GRID[idx] * sc
    return out, scales, nsat


def _test_fp8_cache(chk, tmp):
    rng = np.random.default_rng(77)
    # ---- scale rounding ------------------------------------------------------------------------------------------
    amax = [0.0, 448.0, 448.0 * 0.5, 448.0 * 2.0 ** -20, 448.0 * 2.0 ** 30, 1.0, 3.5, 7.0, 449.0, 447.99, 1e-30, 3e38,
            float(np.nextafter(F32(448.0), F32(1e9))), float(np.nextafter(F32(448.0), F32(0.0))),
            float(np.nextafter(F32(3.5), F32(9.0))), 448.0 * 2.0 ** -126, 448.0 * 2.0 ** -127, 1e-40, 1e-45, 6e-36]
    amax += (2.0 ** rng.uniform(-60, 60, 400)).tolist()
    amax = np.array(amax, dtype=np.float32)
    sc, inv = fp8_pow2_scale(amax)
    want = np.array([_bf_pow2_scale(a) for a in amax])
    pow2 = np.all((sc.view(np.uint32) & np.uint32(0x807FFFFF)) == 0)
    cover = np.all(sc[sc > 0].astype(np.float64) * 448.0 * (1 + 2.0 ** -23) >= amax[sc > 0].astype(np.float64))
    tight = np.all((sc.astype(np.float64) * 0.5 * 448.0 < amax.astype(np.float64)) | (sc <= F32(2.0 ** -126)))
    chk("FP8 cache scale: amax / 448 rounded UP to a power of two (exact powers unchanged, 0 -> 0 with inverse 0, "
        f"subnormal quotients -> 2^-126) on {amax.size} values vs frexp",
        np.array_equal(sc.astype(np.float64), want) and pow2 and cover and tight
        and sc[0] == 0 and inv[0] == 0 and sc[1] == 1 and sc[2] == 0.5 and sc[3] == F32(2.0 ** -20) and sc[4] == F32(2.0 ** 30)
        and sc[5] == F32(2.0 ** -8) and sc[6] == F32(2.0 ** -7) and sc[7] == F32(2.0 ** -6) and sc[8] == 2 and sc[9] == 1
        and sc[12] == 2 and sc[13] == 1 and sc[14] == F32(2.0 ** -6) and sc[15] == F32(2.0 ** -126)
        and sc[16] == F32(2.0 ** -126) and sc[17] == F32(2.0 ** -126) and sc[18] == 0 and inv[18] == 0   # quotient 0
        and np.array_equal(inv[sc > 0] * sc[sc > 0], np.ones(int(np.count_nonzero(sc > 0)), dtype=np.float32)),
        f"scale(448)={sc[1]}, scale(nextafter 448)={sc[12]}, scale(1e-40)={sc[17]:.3e}, scale(1e-45)={sc[18]}")
    # ---- row quantiser vs brute force ----------------------------------------------------------------------------
    rows = []
    for _ in range(300):
        n = int(rng.choice([256, 128, 32, 24, 1, 7, 300]))
        x = (rng.standard_normal(n) * 2.0 ** rng.uniform(-12, 12)).astype(np.float32)
        r = rng.random()
        if r < 0.15:
            x *= (2.0 ** rng.uniform(-25, 3, n)).astype(np.float32)            # values far below the scale
        elif r < 0.25:
            x[rng.integers(0, n)] = F32(448.0) * F32(2.0 ** int(rng.integers(-10, 10)))   # amax exactly on the grid
        elif r < 0.30:
            x[:] = 0.0
        elif r < 0.35:
            x[: n // 2] = 0.0
            x[0] = -0.0
        rows.append(x)
    mids = (0.5 * (_RV_GRID[:-1] + _RV_GRID[1:])).astype(np.float32)          # every midpoint of the grid, scale 4
    rows.append(np.concatenate([mids * F32(4.0), -mids * F32(4.0), [F32(448.0 * 4.0)]]).astype(np.float32))
    rows.append(np.array([1e30, -1e30, 1.0, 1e-30, 0.0], dtype=np.float32))
    rows.append(np.array([3e-39, -1e-40, 1e-45, 0.0], dtype=np.float32))       # subnormal inputs
    rows.append(np.array([1e-36, -5e-37, 2e-38], dtype=np.float32))            # scale 2^-126, saturating quotients
    ok, nsat, nzero, nvals, nfar = True, 0, 0, 0, 0
    for x in rows:
        for group in (FP8_GROUP, None):
            got = fp8_cache_row(x, group)
            codes, scales = fp8_cache_quant(x, group)
            want, wsc, ns = _bf_fp8_row(x, group)
            ok = ok and got.dtype == np.float32 and np.array_equal(got.astype(np.float64), want)
            ok = ok and np.array_equal(np.signbit(got), np.signbit(x))
            ok = ok and np.array_equal(scales.astype(np.float64), np.array(wsc))
            ok = ok and np.array_equal(fp8_cache_dequant(codes, scales, group), got)
            ok = ok and not np.any((codes & 0x7F) == 0x7F)                     # never the NaN code
            ok = ok and np.array_equal(fp8_cache_row(got, group), got)         # idempotent
            nsat += ns
            nzero += int(np.count_nonzero((got == 0) & (x != 0)))
            nfar += int(np.count_nonzero((np.abs(got) > 0) & (codes & 0x78 == 0)))
            nvals += x.size
    chk(f"FP8 cache row (groups of {FP8_GROUP} and whole-vector groups) vs brute-force nearest-grid search on "
        f"{len(rows)} vectors: values, scales, signs of zero, dequantise(codes) and idempotence, bit for bit",
        ok and nsat > 50 and nzero > 100 and nfar > 100,
        f"{nvals} values: {nsat} at +-448 x scale, {nzero} non-zero inputs rounded to 0, {nfar} subnormal codes")
    x = (rng.standard_normal(256) * 3.0).astype(np.float32)
    x[130] = 1000.0
    y = fp8_cache_row(x, FP8_GROUP)
    chk("FP8 cache row: the two 128-groups of a 256-vector have independent scales",
        np.array_equal(y[:128], fp8_cache_row(x[:128])) and np.array_equal(y[128:], fp8_cache_row(x[128:]))
        and fp8_cache_quant(x, FP8_GROUP)[1].tolist() == [fp8_pow2_scale(np.abs(x[:128]).max())[0],
                                                          fp8_pow2_scale(F32(1000.0))[0]]
        and float(np.abs(y[:128] - x[:128]).max()) < float(np.abs(y[128:] - x[128:]).max()))

    # ---- the tiny model in FP8 cache mode ------------------------------------------------------------------------
    import make_tiny
    ids = [5, 17, 300, 5, 0, 511, 42, 42, 44, 45, 46, 47, 1, 300, 9, 250, 3, 77, 77, 501, 128, 64]
    T = len(ids)
    for tag, topk in (("dense topk=2048", 2048), ("sparse topk=8", 8)):
        d = os.path.join(tmp, f"fp8_{topk}")
        make_tiny.make_tiny(d, seed=21, topk=topk)
        m32, o32 = _run_tiny(d, ids, "block")
        for iq in ("fp32", "fp8"):
            name = f"FP8 caches{' + FP8 indexer query' if iq == 'fp8' else ''}, {tag}"
            m, ob = _run_tiny(d, ids, "block", kv="fp8", iq=iq)
            _, ot = _run_tiny(d, ids, "token", kv="fp8", iq=iq)
            _, oc = _run_tiny(d, ids, "calls", kv="fp8", iq=iq)
            _, os_ = _run_tiny(d, ids, ("split", 9), kv="fp8", iq=iq)
            chk(f"{name}: block-wise == token-wise == {T} calls of 1 token == calls of 9 + {T - 9} (bit for bit, "
                f"{len(ob)} arrays)", _same(ob, ot) and _same(ob, oc) and _same(ob, os_)
                and all(np.all(np.isfinite(v)) for v in ob.values() if v.dtype.kind == "f"))
            c = m.cfg
            att0 = next(b for b, sp in enumerate(c.blocks) if sp.mixer == "*")
            Hh, hd, Hi, Di = c.att_heads, c.att_head_dim, c.idx_heads, c.idx_dim
            ok_cache, ok_att, ok_sel, e_o, n_sparse, n_noself, n_diff = True, True, True, 0.0, 0, 0, 0
            for b, sp in enumerate(c.blocks):
                if sp.mixer != "*":
                    continue
                A = m.block(b).att
                K, V, IK = ob[f"b{b}.K"], ob[f"b{b}.V"], ob[f"b{b}.IK"]
                for t in range(T):
                    x = ob[f"b{b}.x"][t]
                    # (1) the cache rows are the brute-force FP8 values of this token's projections
                    for row, raw, grp in ((K[t], A.wk @ x, FP8_GROUP), (V[t], A.wv @ x, FP8_GROUP),
                                          (IK[t], layernorm(A.iwk @ x, A.kn_w, A.kn_b, c.idx_eps), None)):
                        ok_cache = ok_cache and np.array_equal(row.astype(np.float64), _bf_fp8_row(raw, grp)[0])
                    # (2) float64 attention from the STORED rows 0..t (the token's own quantised row included)
                    L = t + 1
                    sel = [int(v) for v in ob[f"b{b}.sel"][t] if v >= 0]
                    if L <= c.idx_topk:
                        want = list(range(L))
                    else:
                        iqv = (A.iwq @ layernorm(x, A.qn_w, A.qn_b, c.idx_eps)).reshape(Hi, Di)
                        if iq == "fp8":
                            iqv = np.stack([_bf_fp8_row(iqv[g], None)[0] for g in range(Hi)])
                        wgt = (A.iww @ x).astype(np.float64) / np.sqrt(float(Di * Hi))
                        sc = np.zeros(L)
                        for g in range(Hi):
                            sc += wgt[g] * np.maximum(IK[:L].astype(np.float64) @ iqv[g].astype(np.float64), 0.0)
                        order = sorted(range(L), key=lambda j: (-sc[j], j))
                        want = sorted(order[:c.idx_topk])
                        gap = sc[order[c.idx_topk - 1]] - sc[order[c.idx_topk]]
                        n_sparse += 1
                        n_noself += t not in sel
                        if gap < 1e-5 * (1.0 + abs(sc[order[c.idx_topk]])):      # cut inside fp32 rounding noise
                            want = sel
                    ok_sel = ok_sel and sel == want
                    q = (A.wq @ x).astype(np.float64).reshape(Hh, hd)
                    lg = (q @ K[sel].astype(np.float64).T) / np.sqrt(float(hd))
                    pr = np.exp(lg - lg.max(axis=1, keepdims=True))
                    pr /= pr.sum(axis=1, keepdims=True)
                    o64 = (pr @ V[sel].astype(np.float64)).reshape(-1)
                    e_o = max(e_o, float(np.max(np.abs(ob[f"b{b}.o"][t] - o64))))
                n_diff += int(not np.array_equal(K, o32[f"b{b}.K"])) + int(not np.array_equal(IK, o32[f"b{b}.IK"]))
            chk(f"{name}: every cached K / V / indexer-key row == brute-force FP8 of the token's own projection",
                ok_cache and n_diff > 0)
            chk(f"{name}: attention recomputed in float64 from the stored (dequantised) rows, self included: attended "
                f"sets identical, outputs equal", ok_sel and e_o < 2e-5 and (topk == 2048 or n_sparse > 20),
                f"max |do| {e_o:.1e}; {n_sparse} sparse rows, current token not selected in {n_noself}")
            dl = float(np.max(np.abs(ob["logits"] - o32["logits"])))
            chk(f"{name}: differs from the fp32-cache run, moderately (first token of the first attention block "
                f"included: a token attends to its quantised self)",
                0 < dl < 2.0 and not np.array_equal(ob[f"b{att0}.o"][0], o32[f"b{att0}.o"][0])
                and ob["logits"].shape == o32["logits"].shape,
                f"max |dlogit| vs fp32 caches {dl:.3f}")
            if iq == "fp8":
                _, okv = _run_tiny(d, ids, "block", kv="fp8")
                same_dense = all(np.array_equal(ob[k], okv[k]) for k in ob)
                chk(f"{name}: the query quantisation changes nothing while the context is <= topk"
                    + ("" if topk == 2048 else ", and only selections beyond it"),
                    same_dense if topk == 2048 else (np.array_equal(ob["logits"][:8], okv["logits"][:8])
                                                     and np.array_equal(ob[f"b{att0}.K"], okv[f"b{att0}.K"])))
            # MTP head runs on the same cache mode
            mo = mtp_run(m, ids, ob["h"], ob["logits"][-1], 3)
            mo32 = mtp_run(m32, ids, o32["h"], o32["logits"][-1], 3)
            chk(f"{name}: MTP head runs with the same cache mode (finite, differs from the fp32 run)",
                np.all(np.isfinite(mo["mtp.m"])) and not np.array_equal(mo["mtp.m"], mo32["mtp.m"]))
    chk("Model refuses an unknown cache mode", _expect_fatal(lambda: Model(d, kv="bf16")) and _expect_fatal(lambda: Model(d, iq="x")))


def _test_review(chk, tmp):
    _rv_test_reader(chk, tmp)
    _rv_test_fp8_extremes(chk)
    _rv_test_sparse_ties(chk)
    _rv_test_sparse_ties(chk, "fp8")
    _rv_test_batch(chk, tmp)
    _test_fp8_cache(chk, tmp)


def selftest():
    import tempfile
    t0 = time.time()
    chk = _Checks()
    _test_formats(chk)
    _test_route(chk)
    _test_gdp_rewrite(chk)
    with tempfile.TemporaryDirectory(prefix="ncref_", ignore_cleanup_errors=True) as tmp:
        _test_tiny(chk, tmp)
        _test_review(chk, tmp)
    print(f"{chk.n} checks in {time.time() - t0:.1f}s")
    print("ALL: PASS" if chk.ok else "ALL: FAIL")
    return 0 if chk.ok else 1


def main():
    ap = argparse.ArgumentParser(description="NemoChonk golden reference (numpy fp32)")
    ap.add_argument("ckpt", nargs="?", help="checkpoint directory (safetensors shards [+ params.json])")
    ap.add_argument("--ids", help="comma-separated token ids")
    ap.add_argument("--out", help="output .npz with logits and all intermediates")
    ap.add_argument("--params", help="params.json (default: <ckpt>/params.json)")
    ap.add_argument("--max-blocks", type=int, default=None, help="run only the first N blocks (sanity runs)")
    ap.add_argument("--gen", type=int, default=0, help="greedy continuation: generate N tokens")
    ap.add_argument("--mtp", type=int, default=0, help="also run the MTP head: prefill + K greedy drafts")
    ap.add_argument("--tokenwise", action="store_true", help="token-by-token loop order (same results, slower)")
    ap.add_argument("--lite", action="store_true",
                    help="long prompts: no per-block intermediates, logits of the last prompt row (+ generated rows) only")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--kv", choices=("fp32", "fp8"), default="fp32",
                    help="attention caches: fp32 (default) or FP8 (K, V, indexer key quantised at cache write; spec 04)")
    ap.add_argument("--iq", choices=("fp32", "fp8"), default="fp32",
                    help="indexer query: fp32 (default) or FP8-quantised per head (selection only; spec 04 section 3.4)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    try:
        if a.selftest:
            return selftest()
        if not a.ckpt or not a.ids:
            ap.error("need <ckpt_dir> and --ids (or --selftest)")
        run_cli(a)
        return 0
    except Fatal as e:
        print(f"fatal: {e}", file=sys.stderr)
        return 1
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as e:       # unreadable / malformed input files
        print(f"fatal: {type(e).__name__}: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
