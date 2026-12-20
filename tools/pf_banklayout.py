"""pf_banklayout.py - file layout of the routed-expert banks (reads the safetensors HEADERS only, a few MB).
For every layer holding routed experts: shard, byte span, whether the 512 x 4 expert tensors are contiguous, and the
file order of the experts (numeric or lexicographic). Used by docs/PREFILL-DESIGN.md section 4.

usage: python -I tools/pf_banklayout.py <checkpoint dir>
"""
import json
import os
import re
import struct
import sys


def main():
    d = sys.argv[1]
    shards = sorted(f for f in os.listdir(d) if f.endswith(".safetensors"))
    ten = {}
    for si, f in enumerate(shards):
        with open(os.path.join(d, f), "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(n))
        base = 8 + n
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            a, b = v["data_offsets"]
            ten[k] = (si, base + a, base + b)
    pat = re.compile(r"^(.*)\.experts\.(\d+)\.(w1\.weight|w1\.weight_scale|w2\.weight|w2\.weight_scale)$")
    layers = {}
    for k, (si, a, b) in ten.items():
        m = pat.match(k)
        if m:
            layers.setdefault(m.group(1), []).append((si, a, b, int(m.group(2)), m.group(3)))
    leaf_order = ["w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale"]
    for name in sorted(layers, key=lambda s: [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", s)]):
        L = sorted(layers[name], key=lambda t: (t[0], t[1]))
        shard_set = {t[0] for t in L}
        contiguous = all(L[i][2] == L[i + 1][1] for i in range(len(L) - 1)) and len(shard_set) == 1
        rec_ok = True
        order = []
        for i in range(0, len(L), 4):
            g = L[i:i + 4]
            if [t[4] for t in g] != leaf_order or len({t[3] for t in g}) != 1:
                rec_ok = False
                break
            order.append(g[0][3])
        numeric = order == sorted(order)
        span = L[-1][2] - L[0][1]
        print(f"{name:28s} shard {sorted(shard_set)} experts {len(L) // 4:4d} span {span / 1e9:6.3f} GB "
              f"contiguous {contiguous} records-in-leaf-order {rec_ok} file-order {'numeric' if numeric else 'NOT numeric'}"
              f" first ids in file order {order[:6]}")


if __name__ == "__main__":
    main()
