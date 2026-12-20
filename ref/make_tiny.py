#!/usr/bin/env python3
"""make_tiny.py - writes a tiny random checkpoint in the exact Mistral-native format of Mistral 5 Nano.

usage: python make_tiny.py <outdir> [--seed N] [--topk K] [--sat]

Output (same file set as the real checkpoint, see docs/ckpt_inventory.txt):
  params.json                                  same schema as assets/params.nano.json, tiny dimensions
  consolidated-0000{1,2}-of-00002.safetensors  2 shards; header in data order, padded with spaces, no __metadata__;
                                               inside a shard the tensors are laid out F32, then BF16, then U8, each
                                               group sorted by name (as in the real shards) -> the four tensors of a
                                               routed expert are contiguous in the order
                                               w1.weight, w1.weight_scale, w2.weight, w2.weight_scale
  consolidated.safetensors.index.json          {"metadata": {"total_size"}, "weight_map": {name: shard}}

Tensor names, dtypes, companions and slot placement follow the real file:
  BF16 weights / norm gains / *_logit / A_log / dt_bias; F32 power-of-two `qscale_weight` [out, in/32] only for
  attention wq/wk/wv/wo, indexer.wq_b, ffn.ffn.w1/w2, shared_experts.w1/w2, mtp_linear; F32 router_biases;
  packed MXFP4 U8 experts; every MoE tensor (incl. ffn_norm, ffn_connection.*) under the MIXER slot, nothing under
  the E slots; a few dummy vision tensors that a text engine must ignore.

Tiny dimensions: dim 96, vocab 512, pattern "M-M*EMEM*EM-" (blocks M-, M, *E, ME, M, *E, M-), GDP 2 heads x dk 32 x
dv 16 x 3 householder, conv 4, attention 2 heads x 32 (1 KV head), indexer 2 heads x 32, 16 experts top-4 latent 32
hidden 64, dense FFN 384, MTP block included. dsa.topk defaults to 2048 (dense attention); --topk 8 exercises the
sparse regime for prompts longer than 8 tokens. The weights depend on --seed only, not on --topk.
--sat (opt-in, default output unchanged): the qscale_weight of every 5th (row, block) is one power of two too small, so
that the +-448 saturation of the MXFP8 weight rounding is exercised (the real checkpoint has such blocks; with the
default "smallest power of two >= amax / 448" scales no weight ever saturates).

This script is deliberately independent of ncref.py (it shares no code with the reader it is used to test).
"""
import argparse
import json
import os
import struct
import sys

import numpy as np

TINY = dict(dim=96, vocab=512, pattern="M-M*EMEM*EM-", ffn_hidden=384,
            gdp_heads=2, gdp_dk=32, gdp_dv=16, gdp_r=3, gdp_conv=4,
            att_heads=2, att_head_dim=32, idx_heads=2, idx_dim=32,
            n_experts=16, top_k=4, latent=32, exp_hidden=64, n_shared=1)

SHARDS = ["consolidated-00001-of-00002.safetensors", "consolidated-00002-of-00002.safetensors"]


def to_bf16(x):
    """float32 -> bfloat16 bit patterns, round-to-nearest-even."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    u = u + 0x7FFF + ((u >> 16) & 1)
    return (u >> 16).astype(np.uint16)


def from_bf16(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)


def pow2_ceil(x):
    """Smallest power of two >= x (float32, x > 0), by the bit trick (bits + 0x7FFFFF) & 0x7F800000."""
    b = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((b + np.uint32(0x007FFFFF)) & np.uint32(0x7F800000)).view(np.float32)


def tiny_params(topk):
    t = TINY
    n = len(t["pattern"])
    sharing = ",".join("full" if ch == "*" else "off" for ch in t["pattern"])
    dsa = {"topk": int(topk), "n_heads": t["idx_heads"], "head_dim": t["idx_dim"], "rope_head_dim": 0,
           "match_nope": True, "ssmax_scaling": False, "norm_eps": 1e-06, "fp8_indexer": True}
    return {
        "_comment": "tiny synthetic NemoChonk checkpoint written by ref/make_tiny.py",
        "dim": t["dim"], "n_layers": n, "head_dim": t["att_head_dim"], "hidden_dim": t["ffn_hidden"],
        "n_heads": t["att_heads"], "n_kv_heads": 1, "rope_theta": 10000.0, "norm_eps": 1e-05,
        "vocab_size": t["vocab"], "tied_embeddings": False, "max_position_embeddings": 1048576,
        "nope": "nope", "ssmax_scaling": False, "lerope": False,
        "dsa": dict(dsa, fp8_kv_cache=True, sharing=sharing),
        "moe": {"expert_parallel": 1, "expert_model_parallel": 1, "route_every_n": 1, "first_k_dense_replace": 0,
                "num_experts": t["n_experts"], "num_experts_per_tok": t["top_k"], "num_expert_groups": 1,
                "num_expert_groups_per_tok": 1, "routed_scale": 3.16, "expert_hidden_dim": t["exp_hidden"],
                "num_shared_experts": t["n_shared"], "expert_latent_dim": t["latent"],
                "expert_latent_rms_norm": True, "shortcut_moe_pos1": True, "experts_fake_quant": "mxfp4",
                "renorm_strategy": "NORMALIZED_SIGMOID", "use_load_balancing_bias": True,
                "router_bias_space": "score"},
        "mtp": {"n_layers": 1, "depth": 3, "target_activation_layers": "-1", "norm_strategy": "megatron",
                "is_moe": True, "nope": "nope", "shortcut_moe": True,
                "dsa": dict(dsa, sharing=None, fp8_kv_cache=False)},
        "hybrid_layer_pattern": t["pattern"], "layer_naming_convention": "megatron", "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0, "unemb_logits_in_fp32": True,
        "gdp": {"n_qk_heads": t["gdp_heads"], "n_v_heads": t["gdp_heads"], "qk_head_dim": t["gdp_dk"],
                "v_head_dim": t["gdp_dv"], "conv_kernel_size": t["gdp_conv"], "output_gate": "mamba2",
                "decay": {"activation": "softplus", "lower_bound": None}, "num_householder": t["gdp_r"]},
        "residual": {"wide_residual": {"num_residuals": 3, "wide_embedding": False, "write_init_scale": 0.01,
                                       "retention": {"init": 0.999, "max_forget": 0.1}, "residual_discount": None}},
        "quantization": {"qscheme_act": "BLOCK", "qformat_weight": "fp8_e4m3", "qdynamic_act": True,
                         "qscheme_weight": "BLOCK", "use_ue8m0_for_qscales": True, "block_size_out": 1,
                         "block_size_in": 32, "quantize_kv_a": False, "qformat_act": "fp8_e4m3",
                         "quantize_attn_projections": True, "quantize_indexer_q_projection": True},
        "converted": {"PackMxfp4RoutedExperts": True},
    }


def build_tensors(seed, sat=False):
    """Returns {name: (dtype string, ndarray in the stored representation)}.
    sat=True: every 5th (row, block) of every qscale_weight is half the minimal power of two, so that some
    |W / s| exceed 448 and the +-448 saturation of the MXFP8 rounding is live, as it is in the real checkpoint
    (weights and all other tensors are identical to sat=False; only those scales differ)."""
    t = TINY
    rng = np.random.default_rng(seed)
    D, V = t["dim"], t["vocab"]
    out = {}

    def put_bf16(name, arr):
        assert name not in out, name
        out[name] = ("BF16", to_bf16(np.asarray(arr, dtype=np.float32)))

    def weight(name, n_out, n_in, std=None):
        """BF16 weight ~ N(0, 1/sqrt(fan_in)); returns the BF16-rounded values."""
        w = rng.standard_normal((n_out, n_in)) * (std if std is not None else n_in ** -0.5)
        put_bf16(name, w)
        return from_bf16(out[name][1])

    def qweight(base, n_out, n_in):
        """MXFP8 linear: BF16 real-valued weight + F32 power-of-two scale per (row, 32 input columns), chosen as
        the smallest power of two >= block amax / 448. The BF16 values are NOT on the FP8 grid."""
        w = weight(base + ".weight", n_out, n_in)
        amax = np.abs(w).reshape(n_out, n_in // 32, 32).max(axis=2)
        s = pow2_ceil((amax / np.float32(448.0)).astype(np.float32))
        s = np.where(amax == 0, np.float32(1.0), s).astype(np.float32)
        if sat:                                                    # opt-in: scale one step too small -> clamp is live
            r, k = np.indices(s.shape)
            s = np.where((r + 3 * k) % 5 == 0, s * np.float32(0.5), s).astype(np.float32)
        out[base + ".qscale_weight"] = ("F32", s)

    def gain(name, n):
        put_bf16(name, 1.0 + 0.1 * rng.standard_normal(n))

    def logit(name, n, std):
        put_bf16(name, std * rng.standard_normal(n))

    def connection(prefix):
        logit(prefix + ".reader.read_logit", 3, 1.0)
        logit(prefix + ".writer.write_logit", 3, 1.0)
        logit(prefix + ".writer.discount.retention_logit", 3, 1.5)

    def gdp(p):
        H, dk, dv, R, C = t["gdp_heads"], t["gdp_dk"], t["gdp_dv"], t["gdp_r"], t["gdp_conv"]
        weight(p + "wq.weight", H * dk, D)
        weight(p + "wk.weight", H * R * dk, D)
        weight(p + "wv.weight", H * R * dv, D)
        weight(p + "wo_gate.weight", H * dv, D)
        weight(p + "wo.weight", D, H * dv)
        weight(p + "w_decay.weight", H, D)
        weight(p + "w_beta.weight", H * R, D)
        weight(p + "q_conv1d.weight", H * dk, C)
        weight(p + "k_conv1d.weight", H * R * dk, C)
        weight(p + "v_conv1d.weight", H * R * dv, C)
        gain(p + "o_norm.weight", H * dv)
        put_bf16(p + "decay.A_log", -1.0 + 0.3 * rng.standard_normal(H))     # exp(A_log) ~ 0.37
        put_bf16(p + "decay.dt_bias", 0.5 * rng.standard_normal(H))          # decay alpha ~ 0.6 .. 0.9

    def attention(p):
        Hh, hd, Hi, Di = t["att_heads"], t["att_head_dim"], t["idx_heads"], t["idx_dim"]
        qweight(p + "wq", Hh * hd, D)
        qweight(p + "wk", hd, D)
        qweight(p + "wv", hd, D)
        qweight(p + "wo", D, Hh * hd)
        qweight(p + "indexer.wq_b", Hi * Di, D)
        weight(p + "indexer.wk.weight", Di, D)
        weight(p + "indexer.weights_proj.weight", Hi, D)
        gain(p + "indexer.q_input_norm.weight", D)
        put_bf16(p + "indexer.q_input_norm.bias", 0.1 * rng.standard_normal(D))
        gain(p + "indexer.k_norm.weight", Di)
        put_bf16(p + "indexer.k_norm.bias", 0.1 * rng.standard_normal(Di))

    def moe(p):
        E, L, Fh = t["n_experts"], t["latent"], t["exp_hidden"]
        gain(p + "shortcut_moe_pre_norm.weight", D)
        weight(p + "gate.weight", E, D, std=2.0 * D ** -0.5)                 # router logits ~ N(0, 2)
        out[p + "router_biases"] = ("F32", (0.05 * rng.standard_normal(E)).astype(np.float32))
        weight(p + "routed_expert_down_proj.weight", L, D)
        gain(p + "routed_expert_norm.weight", L)
        weight(p + "routed_expert_up_proj.weight", D, L)
        qweight(p + "shared_experts.w1", Fh * t["n_shared"], D)
        qweight(p + "shared_experts.w2", D, Fh * t["n_shared"])
        # Routed experts: uniformly random E2M1 codes (rms 2.93) and E8M0 scale bytes uniform in 120..124
        # (scales 2^-7 .. 2^-3, rms 2^-4). That gives expert pre-activations of std ~1 (|h| up to ~4, so the tanh
        # clamp matters at the percent level) and expert outputs of rms ~2, comparable to the other branches.
        # (Bytes up to 126 would make the outputs ~50x larger, because the rms is dominated by the largest scales.)
        for e in range(E):
            for leaf, n_out, n_in in (("w1", Fh, L), ("w2", L, Fh)):
                out[f"{p}experts.{e}.{leaf}.weight"] = ("U8", rng.integers(0, 256, (n_out, n_in // 2), dtype=np.uint8))
                out[f"{p}experts.{e}.{leaf}.weight_scale"] = (
                    "U8", rng.integers(120, 125, (n_out, n_in // 32), dtype=np.uint8))

    # ---- trunk --------------------------------------------------------------------------------------------------
    pat = t["pattern"]
    for slot, ch in enumerate(pat):
        p = f"layers.{slot}."
        if ch in "M*":
            gain(p + "attention_norm.weight", D)
            connection(p + "attention_connection")
            (gdp if ch == "M" else attention)(p + "attention.")
            if slot + 1 < len(pat) and pat[slot + 1] == "E":       # all MoE tensors live under the MIXER slot
                gain(p + "ffn_norm.weight", D)
                connection(p + "ffn_connection")
                logit(p + "shortcut_moe_reader.read_logit", 3, 1.0)
                moe(p)
        elif ch == "-":
            gain(p + "ffn_norm.weight", D)
            connection(p + "ffn_connection")
            qweight(p + "ffn.ffn.w1", t["ffn_hidden"], D)
            qweight(p + "ffn.ffn.w2", D, t["ffn_hidden"])
        # 'E' slots hold nothing
    weight("tok_embeddings.weight", V, D, std=1.0)
    weight("output.weight", V, D)
    gain("norm.weight", D)
    logit("wide_residual_readout.read_logit", 3, 1.0)

    # ---- MTP head (single stream: no connection / reader logits) ----------------------------------------------
    qweight("mtp_linear", D, 2 * D)
    gain("mtp_norm.weight", D)
    gain("mtp_norm_e.weight", D)
    gain("mtp_norm_h.weight", D)
    p = "mtp_layers.0."
    gain(p + "attention_norm.weight", D)
    attention(p + "attention.")
    gain(p + "ffn_norm.weight", D)
    moe(p)

    # ---- dummy vision tensors (ignored by a text engine) ------------------------------------------------------
    weight("vision_encoder.patch_conv.weight", 8, 12)
    out["vision_encoder.patch_conv.weight"] = ("BF16", out["vision_encoder.patch_conv.weight"][1].reshape(8, 3, 2, 2))
    gain("vision_encoder.ln_pre.weight", 8)
    weight("vision_encoder.transformer.0.attention.wq.weight", 8, 8)
    gain("vision_encoder.transformer.0.attention_norm.weight", 8)
    weight("patch_merger.merging_layer.weight", 8, 32)
    gain("pre_mm_projector_norm.weight", 8)
    weight("vision_language_adapter.w_in.weight", D, 8)
    weight("vision_language_adapter.w_out.weight", D, D)
    return out


def shard_of(name):
    """Deterministic 2-way split: scales of the upper layers sit in a different shard than their weights, and the
    MTP experts are split over both shards (the real checkpoint also splits them)."""
    if name.endswith(".qscale_weight"):
        return 0
    if name.startswith("layers."):
        return 0 if int(name.split(".")[1]) <= 5 else 1
    if name.startswith("mtp_layers.0.experts."):
        return 1 if int(name.split(".")[3]) < TINY["n_experts"] // 2 else 0
    if name.startswith("mtp_") or name in ("output.weight", "norm.weight", "wide_residual_readout.read_logit"):
        return 1
    return 0


def write_shard(path, tensors):
    """tensors: list of (name, dtype, ndarray) in layout order."""
    hdr, off = {}, 0
    for name, dt, arr in tensors:
        n = arr.nbytes
        hdr[name] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [off, off + n]}
        off += n
    js = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    js += b" " * ((-len(js)) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(js)))
        f.write(js)
        for _, _, arr in tensors:
            f.write(np.ascontiguousarray(arr).astype(arr.dtype.newbyteorder("<"), copy=False).tobytes())
    return off


def make_tiny(outdir, seed=1, topk=2048, sat=False):
    os.makedirs(outdir, exist_ok=True)
    tensors = build_tensors(seed, sat)
    rank = {"F32": 0, "BF16": 1, "U8": 2}
    total, weight_map = 0, {}
    for si, sh in enumerate(SHARDS):
        names = sorted((n for n in tensors if shard_of(n) == si), key=lambda n: (rank[tensors[n][0]], n))
        total += write_shard(os.path.join(outdir, sh), [(n, tensors[n][0], tensors[n][1]) for n in names])
        for n in names:
            weight_map[n] = sh
    with open(os.path.join(outdir, "consolidated.safetensors.index.json"), "w", encoding="utf-8") as f:
        json.dump({"metadata": {"total_size": total}, "weight_map": weight_map}, f, indent=2)
    with open(os.path.join(outdir, "params.json"), "w", encoding="utf-8") as f:
        json.dump(tiny_params(topk), f, indent=2)
    return {"tensors": len(tensors), "bytes": total}


def main():
    ap = argparse.ArgumentParser(description="write the tiny synthetic NemoChonk checkpoint")
    ap.add_argument("outdir")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--topk", type=int, default=2048, help="dsa.topk written to params.json (8 = sparse attention)")
    ap.add_argument("--sat", action="store_true",
                    help="make every 5th qscale_weight entry one power of two too small, so that the +-448 saturation "
                         "of the MXFP8 weight rounding is exercised (it is live in the real checkpoint)")
    a = ap.parse_args()
    info = make_tiny(a.outdir, a.seed, a.topk, a.sat)
    print(f"wrote {a.outdir}: {info['tensors']} tensors, {info['bytes']} data bytes in {len(SHARDS)} shards, "
          f"seed {a.seed}, dsa.topk {a.topk}{', saturating scales' if a.sat else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
