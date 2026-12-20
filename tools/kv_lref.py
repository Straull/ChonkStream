#!/usr/bin/env python3
"""kv_lref.py - long-prompt reference for `nc check --long` (sparse attention regime on the real model).

Runs ref/ncref.py's Model exactly like `ncref.py --lite` (block-wise, same per-token functions, nothing changed in the
model code) and additionally records, for every attention block and every row whose context exceeds idx_topk:
  b{b}.lsel   [n_sparse, topk] int32  : the attended positions (ascending), as att_step selected them
  b{b}.lscore [n_sparse, Lmax] float32: the indexer score of every candidate position (NaN padded beyond the context)
The scores are recomputed with the very lines of ncref.att_step (same numpy calls, same inputs, hence the same values),
and the wrapper checks that its own top-k equals the selection att_step returned.

Output keys: ids [T], logits [R', vocab] (the last R rows, + every N-th with --logit-every N), logit_rows [R'], h [R', dim],
nblocks [1] (blocks run),
sparse_rows [n_sparse] (row index t of each recorded row), b{b}.lsel / b{b}.lscore for every attention block run;
all_sparse_rows [n_all] (EVERY row in the sparse regime), b{b}.asel [n_all, topk] (its selection) and b{b}.amargin [n_all]
((k-th largest - (k+1)-th largest score) / max|score|: how close the selection boundary is to a tie).

usage: python tools/kv_lref.py <ckpt> --params P --ids-file F --out O [--kv fp8] [--iq fp8] [--max-blocks N] [--rows R]
                                [--sel-every N] [--noise EPS]
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ref"))
import ncref  # noqa: E402

F32 = np.float32


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--params")
    ap.add_argument("--ids-file", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--kv", default="fp32", choices=("fp32", "fp8"))
    ap.add_argument("--iq", default="fp32", choices=("fp32", "fp8"))
    ap.add_argument("--max-blocks", type=int, default=None)
    ap.add_argument("--rows", type=int, default=16, help="logits of the last R rows (-1 = every row)")
    ap.add_argument("--logit-every", type=int, default=0,
                    help="also the logits of every row t with t %% N == N - 1 (0 = only the last R rows)")
    ap.add_argument("--sel-every", type=int, default=1,
                    help="record selections / scores only for rows t with t %% N == 0 or among the last min(R, 16) rows")
    ap.add_argument("--noise", type=float, default=0.0,
                    help="sensitivity runs: multiply every attention-block input x by (1 + EPS * N(0,1)) (seeded) before it is used")
    a = ap.parse_args()
    rng = np.random.default_rng(1)
    ids = [int(s) for s in open(a.ids_file).read().replace("\n", ",").split(",") if s.strip()]
    t0 = time.time()
    model = ncref.Model(a.ckpt, a.params, a.max_blocks, True, kv=a.kv, iq=a.iq)
    c = model.cfg
    topk = c.idx_topk
    rec = {}                       # block -> list of (t, sel, score)       (rows selected by --sel-every)
    allrec = {}                    # block -> list of (t, sel, margin)      (every sparse row)
    R = len(ids) if a.rows < 0 else min(a.rows, len(ids))
    cur = {"b": -1, "pos0": 0}
    orig_run_block = ncref.Model.run_block
    orig_att = ncref.att_step

    def run_block(self, b, W, S, pos0, D=None):
        cur["b"] = b
        return orig_run_block(self, b, W, S, pos0, D)

    def att_step(A, st, x, pos, cc, tk, idx_eps, kv="fp32", iq_mode="fp32"):
        if a.noise:
            x = (x * (1 + a.noise * rng.standard_normal(x.shape))).astype(np.float32)
        out = orig_att(A, st, x, pos, cc, tk, idx_eps, kv, iq_mode)
        L = pos + 1
        if L > tk:
            # the same lines as ncref.att_step (sparse branch): identical inputs -> identical scores
            Hi, Di = cc.idx_heads, cc.idx_dim
            iq = (A.iwq @ ncref.layernorm(x, A.qn_w, A.qn_b, idx_eps)).reshape(Hi, Di)
            if iq_mode == "fp8":
                iq = np.stack([ncref.fp8_cache_row(iq[g]) for g in range(Hi)])
            wp = (A.iww @ x) * F32((Di * Hi) ** -0.5)
            IK = st.IK[:L]
            score = np.zeros(L, dtype=np.float32)
            for g in range(Hi):
                score = score + wp[g] * np.maximum(IK @ iq[g], F32(0.0))
            key = np.where(np.isnan(score), F32(-np.inf), score)
            sel = np.sort(np.argsort(-key, kind="stable")[:tk])
            if out[2] is None or not np.array_equal(sel, out[2]):
                ncref.die(f"kv_lref: recomputed selection differs from att_step's (block {cur['b']}, pos {pos})")
            # every sparse row: the selection and its margin = (k-th largest key - (k+1)-th largest key) / max|score|
            part = -np.partition(-key, (tk - 1, tk))[tk - 1:tk + 1]
            mx = float(np.max(np.abs(score))) or 1.0
            allrec.setdefault(cur["b"], []).append((pos, sel.astype(np.int32), float(part[0] - part[1]) / mx))
            if pos % a.sel_every == 0 or pos >= len(ids) - min(R, 16):
                rec.setdefault(cur["b"], []).append((pos, sel.astype(np.int32), score))
        return out

    ncref.Model.run_block = run_block
    ncref.att_step = att_step
    print(f"kv_lref: {len(ids)} ids, kv {a.kv}, iq {a.iq}, blocks {model.n_run}, topk {topk}", flush=True)
    h = model.forward(ids, None, blockwise=True)
    lrows = set(range(len(ids) - R, len(ids)))
    if a.logit_every > 0:
        lrows |= set(range(a.logit_every - 1, len(ids), a.logit_every))
    lrows = np.array(sorted(lrows), dtype=np.int32)
    logits = model.unembed(h[lrows])
    out = {"ids": np.array(ids, dtype=np.int32), "logits": logits.astype(np.float32),
           "logit_rows": lrows, "h": h[lrows].astype(np.float32),
           "nblocks": np.array([model.n_run], dtype=np.int32)}
    rows = None
    for b, lst in sorted(rec.items()):
        r = np.array([p for p, _, _ in lst], dtype=np.int32)
        if rows is None:
            rows = r
        elif not np.array_equal(rows, r):
            ncref.die("kv_lref: attention blocks recorded different rows")
        Lmax = max(len(s) for _, _, s in lst)
        sc = np.full((len(lst), Lmax), np.nan, dtype=np.float32)
        for i, (_, _, s) in enumerate(lst):
            sc[i, :len(s)] = s
        out[f"b{b}.lsel"] = np.stack([s for _, s, _ in lst])
        out[f"b{b}.lscore"] = sc
    out["sparse_rows"] = rows if rows is not None else np.zeros(0, dtype=np.int32)
    arows = None
    for b, lst in sorted(allrec.items()):
        arows = np.array([p for p, _, _ in lst], dtype=np.int32)
        out[f"b{b}.asel"] = np.stack([s for _, s, _ in lst])
        out[f"b{b}.amargin"] = np.array([m for _, _, m in lst], dtype=np.float32)
    out["all_sparse_rows"] = arows if arows is not None else np.zeros(0, dtype=np.int32)
    np.savez(a.out, **out)
    top = np.argsort(-logits[-1].astype(np.float64), kind="stable")[:5]
    print(f"kv_lref: last row top-5 {[(int(i), float(logits[-1][i])) for i in top]}; "
          f"{len(out['sparse_rows'])} sparse rows x {len(rec)} attention blocks; wall {time.time() - t0:.1f}s; wrote {a.out}",
          flush=True)


if __name__ == "__main__":
    main()
