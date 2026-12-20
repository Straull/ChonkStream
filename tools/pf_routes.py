"""pf_routes.py — [review B] compare two routing logs (records of int32 block + top_k int32 expert ids, token-major;
`nc logits --route-log` starts with the records of its warm-up token: --warm 1; `pf_prefill --route-log`: --warm 0).

usage: python -I tools/pf_routes.py A.route B.route [--warm-a 1] [--warm-b 0] [--n-moe 28] [--top-k 10] [--label NAME]

Prints: records compared, identical lists, order-only differences, set differences, the first token with a set
difference, set differences per quarter of the tokens, and how many tokens / blocks are touched. Reads both files whole
(20 MB at 16K tokens). Deletes nothing. Self-test: --self-test (a log against a copy with one id changed must report
exactly one set difference at that token).
"""
import argparse, sys
import numpy as np


def load(path, warm, n_moe, k):
    a = np.fromfile(path, dtype="<i4")
    rec = k + 1
    if a.size % (rec * n_moe):
        sys.exit(f"{path}: {a.size} int32 is not a multiple of {rec} x {n_moe}")
    a = a.reshape(-1, n_moe, rec)[warm:]
    return a[:, :, 0], a[:, :, 1:]


def compare(ba, ia, bb, ib, label):
    n = min(len(ia), len(ib))
    ia, ib, ba, bb = ia[:n], ib[:n], ba[:n], bb[:n]
    if not (ba == bb).all():
        sys.exit("the block columns of the two logs differ")
    same = (ia == ib).all(axis=2)
    sset = (np.sort(ia, axis=2) == np.sort(ib, axis=2)).all(axis=2)
    order = sset & ~same
    setd = ~sset
    tok = np.nonzero(setd.any(axis=1))[0]
    first = int(tok[0]) if len(tok) else -1
    q = [int(setd[i * n // 4:(i + 1) * n // 4].sum()) for i in range(4)]
    print(f"[{label}] {n} tokens x {ia.shape[1]} MoE blocks = {same.size} records: {int(same.sum())} identical, {int(order.sum())} order-only, "
          f"{int(setd.sum())} set differences; first token with a set difference: {first}; tokens touched {len(tok)}; "
          f"per quarter of the tokens: {q}; blocks touched {int(setd.any(axis=0).sum())}")
    return int(setd.sum()), first


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a", nargs="?"); ap.add_argument("b", nargs="?")
    ap.add_argument("--warm-a", type=int, default=1); ap.add_argument("--warm-b", type=int, default=0)
    ap.add_argument("--n-moe", type=int, default=28); ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--label", default=""); ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        rng = np.random.default_rng(1)
        ids = np.stack([np.stack([rng.permutation(512)[:10] for _ in range(28)]) for _ in range(50)]).astype(np.int32)
        blk = np.tile(np.arange(28, dtype=np.int32), (50, 1))
        other = ids.copy()
        other[17, 5, 9] = (set(range(512)) - set(ids[17, 5].tolist())).pop()     # one id replaced: a set difference
        other[30, 2, [0, 1]] = other[30, 2, [1, 0]]                              # two ids exchanged: order only
        nset, first = compare(blk, ids, blk, other, "self-test")
        ok = nset == 1 and first == 17
        print("self-test:", "PASS" if ok else "FAIL")
        sys.exit(0 if ok else 1)
    ba, ia = load(a.a, a.warm_a, a.n_moe, a.top_k)
    bb, ib = load(a.b, a.warm_b, a.n_moe, a.top_k)
    compare(ba, ia, bb, ib, a.label or f"{a.a} vs {a.b}")


if __name__ == "__main__":
    main()
