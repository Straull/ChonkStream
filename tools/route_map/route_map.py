#!/usr/bin/env python3
"""route_map.py - makes experts-guess.bin, the map from which `nc --warm-guess N` guesses the experts of the next MoE block.

The guess names experts whose weights idle processor threads read into the L3 cache early (docs/HOW-IT-WORKS.md). It never changes
a result: a wrong name costs a little memory traffic. The map is linear and is fitted to recordings of the model at work:
  record   runs `nc abbench` on the prompts of prompts.txt (beside this file) and records, for every generated token and MoE
           block, the token id, the experts used and the router outputs (`nc --route-scores`). Needs about 60 kB of disk per token
  fit      makes the map from recordings; with --test, prints the share of experts found on other recordings
The map holds fitted weights only: no text, no token of the recordings. Use prompts that you may publish if you publish the map.

  python tools/route_map/route_map.py record --out rec1.bin --part 1/2 -- --ckpt DIR --ram-gb 17
  python tools/route_map/route_map.py fit rec1.bin rec2.bin --ckpt DIR --out my-guess.bin [--test other.bin]

Try it with `nc --route-map my-guess.bin`. The project's own map is assets/experts-guess.bin; tools/make_dist.ps1 and the release put
it beside nc.exe, where it is found first.

Everything after `--` goes to nc. Needs numpy. Fitting 21,000 tokens takes about 20 seconds and 1.5 GB of RAM.

What is fitted (ridge regressions, targets 0/1 per expert). Ordinal o + 1 from ordinal o of the same token: the 48 best router
outputs above the 49th, the experts of o - 1 and of o - 2. Ordinal 0 from the embedding of the token, through 128 directions.
File, little-endian: "WMP1", int32 rank, f32 c0[E], f32 U[H][rank], f32 P[rank][E], then for each of the O - 1 following ordinals
f32 c[E], f32 scale[3], int8 w[3][E][E] (src/model/routepred.h reads it).
"""
import argparse
import json
import mmap
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np

O, E, K, H, NV, RANK = 28, 512, 10, 3072, 48, 128  # MoE blocks, experts, experts per token, width, router outputs used, directions
REC = np.dtype([("block", "<i4"), ("token", "<i4"), ("ids", "<i4", K), ("q", "<f4", E)])
HERE = os.path.dirname(os.path.abspath(__file__))


def read_prompts(path):
    out = []
    for line in open(path, encoding="utf-8"):
        if line.startswith("== "):
            name, seed, effort = line[3:].split()
            out.append((name, int(seed), effort, []))
        elif out:
            out[-1][3].append(line)
    if not out:
        sys.exit(f"{path}: no prompt found")
    return [(n, s, e, "".join(t).strip() + "\n") for n, s, e, t in out]


def record(a, nc_args):
    prompts = read_prompts(a.prompts)
    i, n = (int(x) for x in a.part.split("/"))
    if not 1 <= i <= n:
        sys.exit("--part must be I/N with 1 <= I <= N")
    prompts = prompts[i - 1 :: n]
    with tempfile.TemporaryDirectory() as d:
        convs = []
        for name, seed, effort, text in prompts:
            p = os.path.join(d, name + ".txt")
            with open(p, "w", encoding="utf-8", newline="\n") as f:
                f.write(text)
            convs.append(f"{name}|{p}|{seed}|{effort}")
        cmd = [a.nc, "abbench", "--configs", "A:", "--order", "A", "--rounds", "1", "--max-tokens", str(a.tokens), "--warm-tokens", "1",
               "--lead-tokens", "0", "--convs", ";".join(convs), "--route-scores", os.path.abspath(a.out)] + nc_args
        r = subprocess.run(cmd).returncode
    if r:
        sys.exit(f"nc failed (exit code {r})")
    print(f"{a.out}: {len(prompts)} prompts, {os.path.getsize(a.out) // (REC.itemsize * O)} tokens")


def load(paths):
    """records [tokens][O]; steps that did not run every block are refused"""
    out = []
    for p in paths:
        r = np.memmap(p, REC, "r")
        if len(r) % O or (np.asarray(r["block"]).reshape(-1, O) != np.asarray(r["block"][:O])).any():
            sys.exit(f"{p}: not a recording of whole tokens with {O} MoE blocks")
        out.append(r.reshape(-1, O))
    return out


def used(recs, o):
    """[tokens][E]: 1 for the experts that ordinal o used; zeros for o < 0"""
    n = sum(len(r) for r in recs)
    y = np.zeros((n, E), np.float32)
    if o >= 0:
        ids = np.concatenate([np.asarray(r["ids"][:, o]) for r in recs])
        y[np.arange(n)[:, None], ids] = 1
    return y


def inputs(recs, o):
    q = np.concatenate([np.asarray(r["q"][:, o]) for r in recs])
    i = np.argpartition(-q, NV, axis=1)[:, : NV + 1]
    v = np.take_along_axis(q, i, 1)
    top = np.zeros_like(q)
    np.put_along_axis(top, i, v - v.min(1, keepdims=True), 1)
    return np.concatenate([top, used(recs, o - 1), used(recs, o - 2)], 1)


def ridge(x, y, lam):
    g = (x.T @ x + lam * np.eye(x.shape[1], dtype=np.float32)).astype(np.float64)
    return np.linalg.solve(g, (x.T @ y).astype(np.float64))


def embeddings(ckpt, tokens):
    """rows of the token embedding, BF16 in the checkpoint; only the rows needed are read"""
    index = json.load(open(os.path.join(ckpt, "consolidated.safetensors.index.json")))["weight_map"]
    key = next(k for k in index if "tok_embeddings" in k)
    ids, back = np.unique(tokens, return_inverse=True)
    with open(os.path.join(ckpt, index[key]), "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        n = struct.unpack("<Q", m[:8])[0]
        t = json.loads(m[8 : 8 + n])[key]
        if t["dtype"] != "BF16" or t["shape"][1] != H:
            sys.exit(f"{key}: {t['dtype']} {t['shape']} is not what this tool expects")
        at = 8 + n + t["data_offsets"][0]
        rows = np.stack([np.frombuffer(m[at + 2 * H * i : at + 2 * H * (i + 1)], "<u2") for i in ids.tolist()])
    return (rows.astype(np.uint32) << 16).view(np.float32)[back]


def quantise(w):
    s = np.float32((np.quantile(np.abs(w), 0.99995) / 127) or 1.0)
    return np.clip(np.rint(w / s), -127, 127).astype(np.int8), s


def fit(a):
    recs = load(a.recordings)
    tokens = np.concatenate([np.asarray(r["token"][:, 0]) for r in recs])
    print(f"{len(tokens)} tokens")
    test = load(a.test) if a.test else None
    found = {}

    def score(o, s):
        y = used(test, o)
        for k in (6, 12):
            top = np.argpartition(-s, k, axis=1)[:, :k]
            found.setdefault(k, []).append(np.take_along_axis(y, top, 1).sum() / y.sum())

    out = [b"WMP1", struct.pack("<i", RANK)]
    x = embeddings(a.ckpt, tokens)
    y = used(recs, 0)
    mx, sx, my = x.mean(0), x.std(), y.mean(0)
    x = (x - mx) / sx
    g = (x.T @ x + 3000 * np.eye(H, dtype=np.float32)).astype(np.float64)
    low = np.linalg.cholesky(g)
    z = np.linalg.solve(low, (x.T @ (y - my)).astype(np.float64))
    v = np.linalg.eigh(z.T @ z)[1][:, -RANK:]
    u = (np.linalg.solve(low.T, z @ v) / sx).astype(np.float32)
    p = v.T.astype(np.float32)
    c = (my - (mx @ u) @ p).astype(np.float32)
    out += [c.tobytes(), u.tobytes(), p.tobytes()]
    if test:
        score(0, embeddings(a.ckpt, np.concatenate([np.asarray(r["token"][:, 0]) for r in test])) @ u @ p + c)
    del x, g, low, z
    for o in range(O - 1):
        x = inputs(recs, o)
        y = used(recs, o + 1)
        mx, sx, my = x.mean(0), x.std(), y.mean(0)
        w = (ridge((x - mx) / sx, y - my, 1000) / sx).astype(np.float32)
        parts = [quantise(w[E * i : E * (i + 1)]) for i in range(3)]
        w = np.concatenate([q * s for q, s in parts])
        c = (my - mx @ w).astype(np.float32)
        out += [c.tobytes(), struct.pack("<3f", *[s for _, s in parts])] + [q.tobytes() for q, _ in parts]
        if test:
            score(o + 1, inputs(test, o) @ w + c)
    data = b"".join(out)
    with open(a.out + ".part", "wb") as f:
        f.write(data)
    os.replace(a.out + ".part", a.out)
    print(f"{a.out}: {len(data)} bytes")
    for k, v in found.items():
        print(f"other recordings: {k} names per block find {100 * np.mean(v):.1f} % of the experts used (first block {100 * v[0]:.1f} %)")


def main():
    argv, extra = sys.argv[1:], []
    if "--" in argv:
        argv, extra = argv[: argv.index("--")], argv[argv.index("--") + 1 :]
    ap = argparse.ArgumentParser(description="Makes the map of nc --warm-guess.", formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record", help="run the prompts and record the routing")
    r.add_argument("--out", required=True)
    r.add_argument("--nc", default=os.path.join(HERE, "..", "..", "build", "nc.exe"))
    r.add_argument("--prompts", default=os.path.join(HERE, "prompts.txt"))
    r.add_argument("--tokens", type=int, default=450, help="at most so many generated per prompt")
    r.add_argument("--part", default="1/1", help="I/N: every N-th prompt, from the I-th on")
    f = sub.add_parser("fit", help="make the map")
    f.add_argument("recordings", nargs="+")
    f.add_argument("--ckpt", required=True, help="checkpoint directory (rows of the token embedding)")
    f.add_argument("--out", required=True)
    f.add_argument("--test", nargs="*", help="recordings that the map is not made from")
    a = ap.parse_args(argv)
    record(a, extra) if a.cmd == "record" else fit(a)


if __name__ == "__main__":
    main()
