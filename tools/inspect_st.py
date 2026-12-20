"""Read-only inspection of a Mistral-native safetensors checkpoint (headers only; no tensor data is loaded).

usage: python -I inspect_st.py <checkpoint dir> <report.txt>
Writes a pattern-aggregated tensor inventory and answers the open questions of docs/spec.
"""
import json
import os
import re
import struct
import sys
from collections import Counter, defaultdict

ckpt, out_path = sys.argv[1], sys.argv[2]
shards = sorted(f for f in os.listdir(ckpt) if f.endswith(".safetensors"))
tensors = {}  # name -> (dtype, shape, shard, begin, end)
meta = {}
for sh in shards:
    with open(os.path.join(ckpt, sh), "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        hdr = json.loads(f.read(n))
    meta[sh] = (n, hdr.get("__metadata__"))
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        assert k not in tensors, k
        tensors[k] = (v["dtype"], tuple(v["shape"]), sh, v["data_offsets"][0], v["data_offsets"][1])

lines = []
P = lines.append
P(f"checkpoint: {ckpt}")
for sh in shards:
    P(f"  {sh}: header {meta[sh][0]} bytes, metadata={meta[sh][1]}")
P(f"tensors: {len(tensors)}")

by_dtype = Counter()
bytes_dtype = Counter()
for name, (dt, shp, sh, b, e) in tensors.items():
    by_dtype[dt] += 1
    bytes_dtype[dt] += e - b
P("dtype histogram (count, GB): " + ", ".join(f"{d}: {by_dtype[d]} / {bytes_dtype[d]/1e9:.3f}" for d in sorted(by_dtype)))


def pattern(name):
    p = re.sub(r"^layers\.\d+\.", "layers.<i>.", name)
    p = re.sub(r"^mtp_layers\.\d+\.", "mtp_layers.<i>.", p)
    p = re.sub(r"\.experts\.\d+\.", ".experts.<e>.", p)
    p = re.sub(r"(transformer|layers)\.(layers\.)?\d+\.", r"\1.<n>.", p) if p.startswith(("vision", "mm_")) else p
    return p


agg = defaultdict(lambda: [0, 0, Counter(), Counter(), set()])  # count, bytes, dtypes, shapes, layer idx
for name, (dt, shp, sh, b, e) in tensors.items():
    a = agg[pattern(name)]
    a[0] += 1
    a[1] += e - b
    a[2][dt] += 1
    a[3][shp] += 1
    m = re.match(r"^layers\.(\d+)\.", name)
    if m:
        a[4].add(int(m.group(1)))

P("")
P("=== pattern-aggregated inventory (pattern | count | GB | dtypes | shapes | layer indices) ===")
for p in sorted(agg):
    c, by, dts, shps, idx = agg[p]
    shp_s = ", ".join(f"{list(s)}x{n}" for s, n in shps.most_common(4))
    idx_s = ""
    if idx:
        srt = sorted(idx)
        idx_s = f" | idx({len(srt)}): {srt if len(srt) <= 40 else str(srt[:40]) + '...'}"
    P(f"{p} | {c} | {by/1e9:.4f} | {dict(dts)} | {shp_s}{idx_s}")

# ---- targeted answers
P("")
P("=== targeted checks ===")
layer_idx = sorted({int(m.group(1)) for n in tensors for m in [re.match(r"^layers\.(\d+)\.", n)] if m})
P(f"layer indices present: min={layer_idx[0]} max={layer_idx[-1]} count={len(layer_idx)}")
all_idx = set(range(layer_idx[-1] + 1))
P(f"layer indices with NO tensors: {sorted(all_idx - set(layer_idx))}")
for li in (0, 1, 4, 5, 6, 7, 8, 12, 13, 71):
    names = sorted(pattern(n).replace('layers.<i>.', '') for n in tensors if n.startswith(f"layers.{li}."))
    P(f"layers.{li}: {len(names)} tensors; distinct leaves: {sorted(set(names))}")

P("")
P("weights WITH a qscale_weight companion (pattern -> count):")
withq, without = Counter(), Counter()
for n in tensors:
    if n.endswith(".weight") and len(tensors[n][1]) >= 2:
        q = n[: -len("weight")] + "qscale_weight"
        ws = n + "_scale"
        if q in tensors:
            withq[pattern(n)] += 1
        elif ws in tensors:
            withq[pattern(n) + "  [weight_scale]"] += 1
        else:
            without[pattern(n)] += 1
for p, c in sorted(withq.items()):
    P(f"  {p}: {c}")
P("2-D+ weights WITHOUT any scale companion (pattern -> count):")
for p, c in sorted(without.items()):
    P(f"  {p}: {c}")
P("other companion kinds: " + str(Counter(re.sub(r'.*\.', '', n) for n in tensors if 'scale' in n.rsplit('.', 1)[-1] or 'qscale' in n)))

P("")
P("top-level (non layers.*) tensors:")
for n in sorted(tensors):
    if not n.startswith(("layers.", "mtp_layers.")) and not n.startswith(("vision", "mm_", "patch", "pre_mm", "vision_")):
        dt, shp, sh, b, e = tensors[n]
        P(f"  {n} {dt} {list(shp)} {sh} [{b},{e})")
P("vision / multimodal tensors: %d, GB %.3f" % (
    sum(1 for n in tensors if n.startswith(("vision", "mm_", "patch", "pre_mm"))),
    sum(tensors[n][4] - tensors[n][3] for n in tensors if n.startswith(("vision", "mm_", "patch", "pre_mm"))) / 1e9))

P("")
P("expert storage per MoE layer index (count of experts.*.w1.weight):")
ec = Counter()
for n in tensors:
    m = re.match(r"^(layers|mtp_layers)\.(\d+)\.experts\.(\d+)\.w1\.weight$", n)
    if m:
        ec[(m.group(1), int(m.group(2)))] += 1
P("  " + ", ".join(f"{k[0]}.{k[1]}:{v}" for k, v in sorted(ec.items())))

# contiguity of one expert's 4 tensors on disk
P("")
P("on-disk placement of a few experts (name dtype shape shard begin end):")
for pre in ("layers.5.experts.0.", "layers.5.experts.1.", "layers.64.experts.511.", "mtp_layers.0.experts.0."):
    for leaf in ("w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale"):
        n = pre + leaf
        if n in tensors:
            dt, shp, sh, b, e = tensors[n]
            P(f"  {n} {dt} {list(shp)} {sh} [{b},{e})")

P("")
P("bytes by top-level group (GB):")
grp = Counter()
for n, (dt, shp, sh, b, e) in tensors.items():
    if ".experts." in n:
        g = "routed experts"
    elif n.startswith("mtp"):
        g = "mtp (non-expert)"
    elif n.startswith("layers."):
        g = "trunk (non-expert)"
    else:
        g = "top-level:" + n.split(".")[0]
    grp[g] += e - b
for g, b in grp.most_common():
    P(f"  {g}: {b/1e9:.3f}")

with open(out_path, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print(f"wrote {out_path}: {len(lines)} lines, {len(tensors)} tensors")
