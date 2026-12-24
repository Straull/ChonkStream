#!/usr/bin/env python3
"""topics.py - makes experts-topics.bin, the library of expert routings that `nc --topics` uses.

The library says how often every expert was used in each of a number of recorded texts. The engine keeps the experts in RAM that
the texts most like the running conversation used (docs/HOW-IT-WORKS.md). It never changes a result. Two steps:
  record   runs `nc abbench` on the prompts of prompts.txt (beside this file) and records the experts used at every token
           (`nc --route-log`, about 1.2 kB per token); the lengths of the conversations go to OUT.json
  make     cuts the recordings into conversations and has `nc topics` write the library, one row per conversation
A library holds one byte per expert and conversation and the identity of the checkpoint: no text, no token, no order of use, no
weight. Use prompts that you may publish if you publish the library.

  python tools/topics/topics.py record --out rec1.rlog --part 1/4 -- --ckpt DIR --ram-gb 17
  python tools/topics/topics.py make rec1.rlog rec2.rlog rec3.rlog rec4.rlog --out my-topics.bin -- --ckpt DIR

Try it with `nc --topics my-topics.bin`. The project's own library is assets/experts-topics.bin; tools/make_dist.ps1 and the
release put it beside nc.exe, where it is found first.

Everything after `--` goes to nc. Standard library only."""
import argparse
import array
import json
import os
import re
import subprocess
import sys
import tempfile

O, K = 28, 10  # MoE blocks, experts per token
STEP = 4 * O * (K + 1)  # bytes per token: for every MoE block an int32 block index and K int32 expert ids
HERE = os.path.dirname(os.path.abspath(__file__))


def read_prompts(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("== "):
                name, seed, effort = line[3:].split()
                out.append((name, int(seed), effort, []))
            elif out:
                out[-1][3].append(line)
    if not out:
        sys.exit(f"{path}: no prompt found")
    return [(n, s, e, "".join(t).strip() + "\n") for n, s, e, t in out]


def record(a, nc_args):
    i, n = (int(x) for x in a.part.split("/"))
    if not 1 <= i <= n:
        sys.exit("--part must be I/N with 1 <= I <= N")
    prompts = read_prompts(a.prompts)[i - 1 :: n]
    with tempfile.TemporaryDirectory() as d:
        convs = []
        for name, seed, effort, text in prompts:
            p = os.path.join(d, name + ".txt")
            with open(p, "w", encoding="utf-8", newline="\n") as f:
                f.write(text)
            convs.append(f"{name}|{p}|{seed}|{effort}")
        cmd = [a.nc, "abbench", "--configs", "A:", "--order", "A", "--rounds", "1", "--max-tokens", str(a.tokens), "--warm-tokens", "1",
               "--lead-tokens", "0", "--topics", "off", "--convs", ";".join(convs), "--route-log", os.path.abspath(a.out)] + nc_args
        r = subprocess.run(cmd, stdout=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    runs = [(m[1], int(m[2]), int(m[3])) for m in re.finditer(r"^abbench run: conv (\S+) .*?prompt (\d+) gen (\d+)", r.stdout, re.M)]
    if r.returncode or [x[0] for x in runs] != [p[0] for p in prompts]:
        print(r.stdout)
        sys.exit(f"nc failed (exit code {r.returncode}, {len(runs)} of {len(prompts)} conversations)")
    with open(a.out + ".json", "w", encoding="utf-8") as f:
        json.dump(runs, f)
    print(f"{a.out}: {len(runs)} conversations, {os.path.getsize(a.out) // STEP} tokens")


def conversations(path):
    """{name: recording of the conversation, with the token before it: `nc topics` leaves the first token of a file out}"""
    with open(path, "rb") as f:
        data = f.read()
    with open(path + ".json", encoding="utf-8") as f:
        runs = json.load(f)
    # the last generated token is not computed; before the first conversation stands the warm-up of nc
    steps = [p + g - 1 for _, p, g in runs]
    at = len(data) // STEP - sum(steps)
    if len(data) % STEP or at < 1:
        sys.exit(f"{path}: not the recording that {path}.json describes")
    out, first = {}, None
    for (name, _, _), n in zip(runs, steps):
        rec = array.array("i", data[at * STEP : (at + 1) * STEP])
        ids = [sorted(rec[i + 1 : i + 1 + K]) for i in range(0, len(rec), K + 1)]
        first = first or ids
        if ids != first:  # every conversation starts with the same token, and that one always uses the same experts
            sys.exit(f"{path}: {name} does not start where {path}.json says")
        out[name] = data[(at - 1) * STEP : (at + n) * STEP]
        at += n
    return out


def make(a, nc_args):
    convs = {}
    for p in a.recordings:
        for name, rec in conversations(p).items():
            if name in convs:
                sys.exit(f"{p}: {name} is recorded twice")
            convs[name] = rec
    nc, out = os.path.abspath(a.nc), os.path.abspath(a.out)
    with tempfile.TemporaryDirectory() as d:
        names = [f"{i}.rlog" for i in range(len(convs))]
        for f, name in zip(names, sorted(convs)):
            with open(os.path.join(d, f), "wb") as g:
                g.write(convs[name])
        nc_args = [os.path.abspath(x) if i and nc_args[i - 1] == "--ckpt" else x for i, x in enumerate(nc_args)]
        r = subprocess.run([nc, "topics", "--rlogs", ",".join(names), "--out", out] + nc_args, cwd=d).returncode
    if r:
        sys.exit(f"nc topics failed (exit code {r})")


def main():
    argv, extra = sys.argv[1:], []
    if "--" in argv:
        argv, extra = argv[: argv.index("--")], argv[argv.index("--") + 1 :]
    ap = argparse.ArgumentParser(description="Makes the library of nc --topics.", formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record", help="run the prompts and record the routing")
    r.add_argument("--out", required=True)
    r.add_argument("--prompts", default=os.path.join(HERE, "prompts.txt"))
    r.add_argument("--tokens", type=int, default=200, help="at most so many generated per prompt")
    r.add_argument("--part", default="1/1", help="I/N: every N-th prompt, from the I-th on")
    m = sub.add_parser("make", help="make the library")
    m.add_argument("recordings", nargs="+")
    m.add_argument("--out", required=True)
    for p in (r, m):
        p.add_argument("--nc", default=os.path.join(HERE, "..", "..", "build", "nc.exe"))
    a = ap.parse_args(argv)
    record(a, extra) if a.cmd == "record" else make(a, extra)


if __name__ == "__main__":
    main()
