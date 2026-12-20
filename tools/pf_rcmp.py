"""pf_rcmp.py — the REVIEW's comparison of two teacher-forced logits dumps and of their route logs (written
independently of tools/pf_cmp.py; same file formats: raw little-endian f32 [rows][vocab]; route log = records of
int32 block + top_k int32 expert ids, token-major, `nc` logs start with the warm-up token).

usage: python -I tools/pf_rcmp.py REF.raw OTHER.raw [--from-ref N] [--from-other N] [--vocab 262144] [--split 2048]
           [--route-ref F --warm-ref 1] [--route-other F --warm-other 0] [--n-moe 28] [--top-k 10] [--bins 256]
           [--label NAME] [--json OUT]

Per compared position t (absolute): exact KL(ref || other) in float64 from the log-softmax of both rows, max |delta
logit|, argmax of each, the reference's top-2 gap. Reported per regime (context t + 1 <= split: dense attention;
beyond: sparse), per bin of --bins positions (median / max KL, max |delta|: a state error shows as a drift, a near-tie
as a burst that decays), and for the routes: identical / order-only / set-difference records, the set differences
listed by (token, block) with the number of exchanged experts, and the first token with a set difference.
With routes given, the logits statistics are ALSO reported for the positions before the first routing set difference
and from it on (a routing flip changes the state of every later position).
Reads the dumps in blocks of 8 rows (33 MB of float64); deletes nothing.
"""
import argparse, json, math, os
import numpy as np


def stats(name, rows, d, kl, flips, label):
    if not len(rows):
        return None
    o = {"rows": int(len(rows)), "first": int(rows[0]), "last": int(rows[-1]), "max_abs": float(d.max()), "mean_abs": float(d.mean()),
         "kl_mean": float(kl.mean()), "kl_median": float(np.median(kl)), "kl_max": float(kl.max()), "kl_max_row": int(rows[int(kl.argmax())]),
         "max_abs_row": int(rows[int(d.argmax())]), "flips": flips}
    print(f"[{label}] {name}: {o['rows']} rows ({o['first']}..{o['last']}): max |dlogit| {o['max_abs']:.3e} (row {o['max_abs_row']}), mean of row maxima "
          f"{o['mean_abs']:.3e}; KL mean {o['kl_mean']:.3e}, median {o['kl_median']:.3e}, max {o['kl_max']:.3e} (row {o['kl_max_row']}); top-1 flips {len(flips)}")
    for f in flips[:20]:
        print(f"      flip at {f[0]}: ref {f[1]} other {f[2]}; ref top-2 gap {f[3]:.3e}, row max |dlogit| {f[4]:.3e} -> {'explained (gap < delta)' if f[3] < 2 * f[4] else 'NOT explained'}")
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref"); ap.add_argument("other")
    ap.add_argument("--from-ref", type=int, default=0); ap.add_argument("--from-other", type=int, default=0)
    ap.add_argument("--vocab", type=int, default=262144); ap.add_argument("--split", type=int, default=2048)
    ap.add_argument("--route-ref"); ap.add_argument("--route-other")
    ap.add_argument("--warm-ref", type=int, default=1); ap.add_argument("--warm-other", type=int, default=0)
    ap.add_argument("--n-moe", type=int, default=28); ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--bins", type=int, default=256); ap.add_argument("--label", default=""); ap.add_argument("--json")
    ap.add_argument("--shift", type=int, default=0, help="comparer self-test: compare ref row t with other row t + shift")
    a = ap.parse_args()
    V = a.vocab
    na, nb = os.path.getsize(a.ref) // (4 * V), os.path.getsize(a.other) // (4 * V)
    if os.path.getsize(a.ref) % (4 * V) or os.path.getsize(a.other) % (4 * V):
        raise SystemExit("a dump is not a whole number of rows")
    A = np.memmap(a.ref, dtype="<f4", mode="r", shape=(na, V))
    B = np.memmap(a.other, dtype="<f4", mode="r", shape=(nb, V))
    t0 = max(a.from_ref, a.from_other - a.shift)
    t1 = min(a.from_ref + na, a.from_other + nb - a.shift)
    if t1 <= t0:
        raise SystemExit("no common rows")
    n = t1 - t0
    rows = np.arange(t0, t1)
    d = np.zeros(n); kl = np.zeros(n); ia = np.zeros(n, dtype=np.int64); ib = np.zeros(n, dtype=np.int64); gap = np.zeros(n)
    nonfinite = 0
    for c0 in range(0, n, 8):
        c1 = min(n, c0 + 8)
        x = np.asarray(A[t0 - a.from_ref + c0: t0 - a.from_ref + c1], dtype=np.float64)
        y = np.asarray(B[t0 + a.shift - a.from_other + c0: t0 + a.shift - a.from_other + c1], dtype=np.float64)
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            nonfinite += 1
        lx = x - x.max(axis=1, keepdims=True); lx -= np.log(np.exp(lx).sum(axis=1, keepdims=True))
        ly = y - y.max(axis=1, keepdims=True); ly -= np.log(np.exp(ly).sum(axis=1, keepdims=True))
        kl[c0:c1] = (np.exp(lx) * (lx - ly)).sum(axis=1)
        d[c0:c1] = np.abs(x - y).max(axis=1)
        ia[c0:c1] = x.argmax(axis=1); ib[c0:c1] = y.argmax(axis=1)
        top2 = np.partition(x, V - 2, axis=1)[:, V - 2:]
        gap[c0:c1] = top2[:, 1] - top2[:, 0]
    if nonfinite:
        print(f"[{a.label}] WARNING: {nonfinite} blocks of rows hold non-finite values")
    out = {"label": a.label, "from": int(t0), "to": int(t1 - 1)}

    def sub(name, mask):
        idx = np.nonzero(mask)[0]
        fl = [(int(rows[i]), int(ia[i]), int(ib[i]), float(gap[i]), float(d[i])) for i in idx if ia[i] != ib[i]]
        out[name] = stats(name, rows[idx], d[idx], kl[idx], fl, a.label)

    sub("dense (ctx <= %d)" % a.split, rows + 1 <= a.split)
    sub("sparse (ctx > %d)" % a.split, rows + 1 > a.split)
    if a.bins > 0:
        print(f"[{a.label}] per bin of {a.bins} positions: first row, median KL, max KL, max |dlogit|")
        bl = []
        for b0 in range(0, n, a.bins):
            s = slice(b0, min(n, b0 + a.bins))
            bl.append((int(rows[b0]), float(np.median(kl[s])), float(kl[s].max()), float(d[s].max())))
            print(f"      {bl[-1][0]:6d}  {bl[-1][1]:.2e}  {bl[-1][2]:.2e}  {bl[-1][3]:.2e}")
        out["bins"] = bl
    # ---- routes
    if a.route_ref and a.route_other:
        rec = a.top_k + 1
        ra = np.fromfile(a.route_ref, dtype="<i4"); rb = np.fromfile(a.route_other, dtype="<i4")
        if ra.size % rec or rb.size % rec:
            raise SystemExit("a route log is not a whole number of records")
        ra = ra.reshape(-1, rec)[a.warm_ref * a.n_moe:]; rb = rb.reshape(-1, rec)[a.warm_other * a.n_moe:]
        m = min(len(ra), len(rb)) // a.n_moe * a.n_moe
        ra, rb = ra[:m], rb[:m]
        if not (ra[:, 0] == rb[:, 0]).all():
            raise SystemExit("route logs: block numbers differ (misaligned logs)")
        same = (ra[:, 1:] == rb[:, 1:]).all(axis=1)
        sa, sb = np.sort(ra[:, 1:], axis=1), np.sort(rb[:, 1:], axis=1)
        same_set = (sa == sb).all(axis=1)
        order_only = int((~same & same_set).sum()); set_diff = np.nonzero(~same_set)[0]
        print(f"[{a.label}] routes: {m} records ({m // a.n_moe} tokens x {a.n_moe} MoE blocks): {int(same.sum())} identical, {order_only} order-only, {len(set_diff)} set differences")
        sd = []
        for i in set_diff:
            tok = int(i // a.n_moe); blk = int(ra[i, 0])
            only_a = sorted(set(ra[i, 1:].tolist()) - set(rb[i, 1:].tolist())); only_b = sorted(set(rb[i, 1:].tolist()) - set(ra[i, 1:].tolist()))
            # rank of the exchanged expert in each list (9 = the last of the ten: a rank-10 / rank-11 exchange)
            rk_a = [int(np.nonzero(ra[i, 1:] == e)[0][0]) for e in only_a]; rk_b = [int(np.nonzero(rb[i, 1:] == e)[0][0]) for e in only_b]
            sd.append((tok, blk, only_a, only_b, rk_a, rk_b))
        for s in sd[:40]:
            print(f"      token {s[0]} block {s[1]}: ref has {s[2]} (rank {s[4]}), other has {s[3]} (rank {s[5]})")
        if len(sd) > 40:
            print(f"      ... {len(sd) - 40} more")
        out["routes"] = {"records": int(m), "identical": int(same.sum()), "order_only": order_only, "set_diff": len(sd), "set_diff_list": sd[:200],
                         "exchanged_one": int(sum(1 for s in sd if len(s[2]) == 1)), "exchanged_at_last_rank": int(sum(1 for s in sd if s[4] == [a.top_k - 1] and s[5] == [a.top_k - 1]))}
        if sd:
            first = sd[0][0]
            print(f"[{a.label}] {out['routes']['exchanged_one']} of {len(sd)} set differences exchange ONE expert, {out['routes']['exchanged_at_last_rank']} at the last rank on both sides; first at token {first}")
            sub("before the first routing set difference (token %d)" % first, rows < first)
            sub("from the first routing set difference on", rows >= first)
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
