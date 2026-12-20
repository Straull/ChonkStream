"""pf_cmp.py — compare the teacher-forced logits of two runs (raw little-endian f32 [rows][vocab], `nc logits` /
`pf_prefill --logits-out` format) row by row, one row of each in memory, and optionally their route logs.

usage: python -I tools/pf_cmp.py A.raw B.raw --vocab 262144 --from-a 0 --from-b 0 [--rows N] [--split 2048]
                                 [--route-a A.route --warm-a 1] [--route-b B.route --warm-b 0] [--n-moe 28] [--top-k 10]
                                 [--every 1] [--json out.json] [--label NAME]

A is the reference. Per row (row index = absolute position t): exact KL(A || B) in float64 (log-softmax of both rows),
max |delta logit|, top-1 of each, the reference's top-2 gap. Rows are grouped by regime: context t + 1 <= split
(dense attention) and > split (sparse). Prints per regime: max |delta|, mean / max KL, top-1 flips with the
reference's top-2 gap and that row's |delta|, the rows with the 10 largest KL. Route logs: per (token, MoE block)
record, identical / order-only / set difference (a route log = int32 block + top_k int32 ids per record, token-major;
--warm-x = number of leading TOKENS to skip, nc's logs start with its warm-up token).
Nothing is deleted by this tool.
"""
import argparse, json, math, os, sys
import numpy as np


def logsoftmax(x):
    x = x.astype(np.float64)
    m = x.max()
    return x - (m + math.log(np.exp(x - m).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a"); ap.add_argument("b")
    ap.add_argument("--vocab", type=int, default=262144)
    ap.add_argument("--from-a", type=int, default=0, help="absolute position of the first row of A")
    ap.add_argument("--from-b", type=int, default=0, help="absolute position of the first row of B")
    ap.add_argument("--rows", type=int, default=-1)
    ap.add_argument("--every", type=int, default=1, help="compare every k-th row (plus the last 64)")
    ap.add_argument("--split", type=int, default=2048)
    ap.add_argument("--route-a"); ap.add_argument("--route-b")
    ap.add_argument("--warm-a", type=int, default=1); ap.add_argument("--warm-b", type=int, default=0)
    ap.add_argument("--n-moe", type=int, default=28); ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--json"); ap.add_argument("--label", default="")
    ap.add_argument("--bins", type=int, default=0, help="also print per-bin statistics over bins of this many rows")
    ap.add_argument("--gate-abs", type=float, default=0.0, help="list the rows whose max |delta logit| exceeds this")
    a = ap.parse_args()
    V = a.vocab
    na = os.path.getsize(a.a) // (4 * V)
    nb = os.path.getsize(a.b) // (4 * V)
    A = np.memmap(a.a, dtype="<f4", mode="r", shape=(na, V))
    B = np.memmap(a.b, dtype="<f4", mode="r", shape=(nb, V))
    t0 = max(a.from_a, a.from_b)
    t1 = min(a.from_a + na, a.from_b + nb)
    if a.rows > 0:
        t1 = min(t1, t0 + a.rows)
    rows = [t for t in range(t0, t1) if (t - t0) % a.every == 0 or t >= t1 - 64]
    reg = {"dense": [], "sparse": []}
    for t in rows:
        ra = np.asarray(A[t - a.from_a], dtype=np.float32)
        rb = np.asarray(B[t - a.from_b], dtype=np.float32)
        if not (np.isfinite(ra).all() and np.isfinite(rb).all()):
            print(f"row {t}: NON-FINITE values (A finite {np.isfinite(ra).all()}, B finite {np.isfinite(rb).all()})")
            reg["dense" if t + 1 <= a.split else "sparse"].append((t, math.inf, math.inf, -1, -1, 0.0))
            continue
        la, lb = logsoftmax(ra), logsoftmax(rb)
        kl = float(np.sum(np.exp(la) * (la - lb)))
        d = float(np.max(np.abs(ra.astype(np.float64) - rb.astype(np.float64))))
        ia = int(np.argmax(ra)); ib = int(np.argmax(rb))
        top2 = np.partition(ra, -2)[-2:]
        gap = float(top2[1] - top2[0])
        reg["dense" if t + 1 <= a.split else "sparse"].append((t, d, kl, ia, ib, gap))
    out = {"label": a.label, "rows_compared": len(rows), "first": t0, "last": t1 - 1}
    for name, L in reg.items():
        if not L:
            continue
        d = np.array([x[1] for x in L]); kl = np.array([x[2] for x in L])
        flips = [x for x in L if x[3] != x[4]]
        worst = sorted(L, key=lambda x: -x[2])[:10]
        out[name] = {"rows": len(L), "max_abs": float(d.max()), "mean_abs_max": float(d.mean()), "kl_mean": float(kl.mean()), "kl_max": float(kl.max()),
                     "kl_median": float(np.median(kl)), "top1_flips": [(x[0], x[3], x[4], x[5], x[1]) for x in flips],
                     "worst_kl_rows": [(x[0], x[2], x[1]) for x in worst]}
        print(f"[{a.label}] {name} rows ({len(L)} rows, positions {L[0][0]}..{L[-1][0]}): max |delta logit| {d.max():.3e} (mean of row maxima {d.mean():.3e}); "
              f"KL mean {kl.mean():.3e} median {np.median(kl):.3e} max {kl.max():.3e}; top-1 flips {len(flips)}")
        for x in flips:
            print(f"    flip at row {x[0]}: reference {x[3]}, other {x[4]}; reference top-2 gap {x[5]:.3e}, row max |delta| {x[1]:.3e} "
                  f"({'explained: gap < |delta|' if x[5] < x[1] else 'NOT explained'})")
        print("    largest KL rows: " + ", ".join(f"{x[0]}:{x[2]:.2e}/{x[1]:.1e}" for x in worst))
        if a.gate_abs > 0:
            over = [x[0] for x in L if x[1] > a.gate_abs]
            print(f"    rows with max |delta| > {a.gate_abs:.2e}: {len(over)} {over[:40]}")
        if a.bins > 0:
            for b0 in range(L[0][0] - L[0][0] % a.bins, L[-1][0] + 1, a.bins):
                sel = [x for x in L if b0 <= x[0] < b0 + a.bins]
                if sel:
                    print(f"    bin {b0:6d}..{b0 + a.bins - 1:6d}: {len(sel):4d} rows, max |delta| {max(x[1] for x in sel):.2e}, KL mean {np.mean([x[2] for x in sel]):.2e} "
                          f"median {np.median([x[2] for x in sel]):.2e} max {max(x[2] for x in sel):.2e}")
    if a.route_a and a.route_b:
        rec = a.top_k + 1
        ra = np.fromfile(a.route_a, dtype="<i4").reshape(-1, rec)[a.warm_a * a.n_moe:]
        rb = np.fromfile(a.route_b, dtype="<i4").reshape(-1, rec)[a.warm_b * a.n_moe:]
        n = min(len(ra), len(rb))
        ra, rb = ra[:n], rb[:n]
        blocks_ok = bool((ra[:, 0] == rb[:, 0]).all())
        same = (ra[:, 1:] == rb[:, 1:]).all(axis=1)
        sa = np.sort(ra[:, 1:], axis=1); sb = np.sort(rb[:, 1:], axis=1)
        sameset = (sa == sb).all(axis=1)
        order = int((~same & sameset).sum()); sets = int((~sameset).sum())
        print(f"[{a.label}] routes: {n} records ({n // a.n_moe} tokens), block fields {'equal' if blocks_ok else 'DIFFER'}; identical {int(same.sum())}, "
              f"order-only {order}, SET differences {sets}")
        for i in np.nonzero(~sameset)[0][:20]:
            print(f"    set difference: token {i // a.n_moe} block {ra[i, 0]}: A {list(ra[i, 1:])} B {list(rb[i, 1:])}")
        out["routes"] = {"records": n, "identical": int(same.sum()), "order_only": order, "set_diff": sets, "blocks_equal": blocks_ok}
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
