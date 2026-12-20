"""fp8val.py - independent checks of the engine's FP8 attention caches on identical inputs (CPU, numpy, float64).

Reads what tests/t_fp8val.cpp captured (PREFIX.meta / .f32 / .kv8 / .ik8 / .samp) and the raw logits of `nc logits`.

  python -I tools/fp8val.py quant  PREFIX            (a) engine FP8 cache bytes == ref/ncref.py's fp8_cache_quant of
                                                         the engine's own fp32 rows, byte for byte (codes, scale bytes,
                                                         pads), K, V and indexer keys, every row of every block;
                                                     (b) fp32 -> E4M3 versus fp32 -> BF16 -> E4M3 (Mistral's reference
                                                         rounds k, v and the k_norm output to BF16 before quantising)
  python -I tools/fp8val.py sel    PREFIX            (c) for every sampled row: scores recomputed in float64 from the
                                                         engine's FP8 indexer-key bytes and its indexer query (FP8 per
                                                         head, ncref's rule), stable top-k, compared with the engine's
                                                         selection; the selection kernel against the engine's own fp32
                                                         scores (exact); the attention output recomputed in float64 from
                                                         the cache bytes of the selected rows
  python -I tools/fp8val.py logits IDS A B [--label X] [--split 2048]
                                                     (d) teacher-forced comparison of two raw logits files [rows][vocab]
                                                         (row t = logits after ids[0..t]; target ids[t+1]): exact
                                                         KL(A || B) per row, top-1 agreement, margins, delta log p(true)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ref"))
import ncref  # noqa: E402  (the reference's own FP8 functions)

F32 = np.float32


def read_meta(prefix):
    m = {}
    with open(prefix + ".meta") as f:
        for line in f:
            p = line.split()
            if not p:
                continue
            m[p[0]] = [int(v) for v in p[1:]] if p[0] == "blocks" else (float(p[1]) if "." in p[1] or "e" in p[1] else int(p[1]))
    return m


def lut64():
    return ncref.e4m3_decode(np.arange(256, dtype=np.uint8)).astype(np.float64)


def sb_of(scales):
    """ncref scale (fp32 power of two or 0) -> the engine's scale byte (biased exponent; 0 for scale 0)."""
    s = np.ascontiguousarray(np.asarray(scales, dtype=F32))
    return ((s.view(np.uint32) >> 23) & 0xFF).astype(np.uint8)


def bf16_round(x):
    return ncref.bf16_to_f32(ncref.f32_to_bf16(np.asarray(x, dtype=F32))).astype(F32)


def load_caches(prefix, m):
    N, NA, hd, idd = m["n"], m["n_att"], m["head_dim"], m["idx_dim"]
    f32 = np.fromfile(prefix + ".f32", dtype=F32)
    per = N * (2 * hd + idd)
    if f32.size != NA * per:
        sys.exit(f"{prefix}.f32: {f32.size} floats, expected {NA * per}")
    K, V, IK = [], [], []
    for a in range(NA):
        blk = f32[a * per:(a + 1) * per]
        K.append(blk[:N * hd].reshape(N, hd))
        V.append(blk[N * hd:2 * N * hd].reshape(N, hd))
        IK.append(blk[2 * N * hd:].reshape(N, idd))
    kvs, iks = m["kv8_stride"], m["ik8_stride"]
    kv8 = np.fromfile(prefix + ".kv8", dtype=np.uint8).reshape(NA, N, kvs)
    ik8 = np.fromfile(prefix + ".ik8", dtype=np.uint8).reshape(NA, N, iks)
    return K, V, IK, kv8, ik8


def ref_row_bytes(k, v, ik, hd, idd, kvs, iks, rnd=None):
    """The bytes the engine's layout must hold for these fp32 rows, from ncref.fp8_cache_quant."""
    if rnd is not None:
        k, v, ik = rnd(k), rnd(v), rnd(ik)
    hd4, id4 = (hd + 3) // 4 * 4, (idd + 3) // 4 * 4
    ng = (hd + ncref.FP8_GROUP - 1) // ncref.FP8_GROUP
    kc, ks = ncref.fp8_cache_quant(k, ncref.FP8_GROUP)
    vc, vs = ncref.fp8_cache_quant(v, ncref.FP8_GROUP)
    ic, isc = ncref.fp8_cache_quant(ik)
    row = np.zeros(kvs, dtype=np.uint8)
    row[:hd] = kc
    row[hd4:hd4 + hd] = vc
    row[2 * hd4:2 * hd4 + ng] = sb_of(ks)
    row[2 * hd4 + ng:2 * hd4 + 2 * ng] = sb_of(vs)
    irow = np.zeros(iks, dtype=np.uint8)
    irow[:idd] = ic
    irow[id4] = sb_of(isc)[0]
    return row, irow


def cmd_quant(prefix):
    m = read_meta(prefix)
    if not m["fp8"]:
        sys.exit("quant needs an FP8 capture")
    N, NA, hd, idd, kvs, iks = m["n"], m["n_att"], m["head_dim"], m["idx_dim"], m["kv8_stride"], m["ik8_stride"]
    hd4, id4 = (hd + 3) // 4 * 4, (idd + 3) // 4 * 4
    ng = (hd + 127) // 128
    K, V, IK, kv8, ik8 = load_caches(prefix, m)
    print(f"(a) {prefix}: {N} rows x {NA} attention blocks {m['blocks']}, head_dim {hd}, idx_dim {idd}, KV row {kvs} B, IK row {iks} B")
    bad_rows = 0
    diff = {"Kc": 0, "Vc": 0, "Ks": 0, "Vs": 0, "IKc": 0, "IKs": 0, "pad": 0}
    first = []
    # (b) counters: codes that differ between fp32->E4M3 and fp32->BF16->E4M3 (same engine layout), scale bytes that differ
    bd = {"K": [0, 0, 0], "V": [0, 0, 0], "IK": [0, 0, 0]}   # [codes differing, scale bytes differing, codes compared]
    bstep = {"K": 0, "V": 0, "IK": 0}                         # of the differing codes (same scale): exactly one E4M3 step apart
    zero_groups = 0
    for a in range(NA):
        for t in range(N):
            r, ir = ref_row_bytes(K[a][t], V[a][t], IK[a][t], hd, idd, kvs, iks)
            e, ei = kv8[a, t], ik8[a, t]
            if not (np.array_equal(r, e) and np.array_equal(ir, ei)):
                bad_rows += 1
                diff["Kc"] += int(np.count_nonzero(r[:hd] != e[:hd]))
                diff["Vc"] += int(np.count_nonzero(r[hd4:hd4 + hd] != e[hd4:hd4 + hd]))
                diff["Ks"] += int(np.count_nonzero(r[2 * hd4:2 * hd4 + ng] != e[2 * hd4:2 * hd4 + ng]))
                diff["Vs"] += int(np.count_nonzero(r[2 * hd4 + ng:2 * hd4 + 2 * ng] != e[2 * hd4 + ng:2 * hd4 + 2 * ng]))
                diff["IKc"] += int(np.count_nonzero(ir[:idd] != ei[:idd]))
                diff["IKs"] += int(ir[id4] != ei[id4])
                diff["pad"] += int(np.count_nonzero(r[hd:hd4] != e[hd:hd4])) + int(np.count_nonzero(ir[id4 + 1:] != ei[id4 + 1:]))
                if len(first) < 5:
                    first.append((a, t))
            zero_groups += int(np.count_nonzero(e[2 * hd4:2 * hd4 + 2 * ng] == 0)) + int(ei[id4] == 0)
            # (b) the reference's format: BF16 first
            rb, irb = ref_row_bytes(K[a][t], V[a][t], IK[a][t], hd, idd, kvs, iks, rnd=bf16_round)
            for name, c0, c1, s0, s1 in (("K", r[:hd], rb[:hd], r[2 * hd4:2 * hd4 + ng], rb[2 * hd4:2 * hd4 + ng]),
                                         ("V", r[hd4:hd4 + hd], rb[hd4:hd4 + hd], r[2 * hd4 + ng:2 * hd4 + 2 * ng], rb[2 * hd4 + ng:2 * hd4 + 2 * ng]),
                                         ("IK", ir[:idd], irb[:idd], ir[id4:id4 + 1], irb[id4:id4 + 1])):
                dc = c0 != c1
                bd[name][0] += int(np.count_nonzero(dc))
                bd[name][1] += int(np.count_nonzero(s0 != s1))
                bd[name][2] += c0.size
                if dc.any():
                    # one E4M3 step: adjacent codes of the same sign (|code| differs by 1), in the groups whose scale is
                    # unchanged (group by group: a K / V row has two groups with independent scales)
                    same = np.repeat(s0 == s1, ncref.FP8_GROUP if name != "IK" else c0.size)[:c0.size]
                    a0, a1 = (c0 & 0x7F).astype(int), (c1 & 0x7F).astype(int)
                    bstep[name] += int(np.count_nonzero(dc & same & (np.abs(a0 - a1) == 1) & ((c0 & 0x80) == (c1 & 0x80))))
    rows = N * NA
    print(f"(a) rows compared: {rows} KV rows + {rows} IK rows ({rows * (2 * hd + idd)} codes, {rows * (2 * ng + 1)} scale bytes)")
    print(f"(a) rows whose bytes differ from ncref.fp8_cache_quant: {bad_rows}  detail {diff}  first {first}")
    print(f"(a) all-zero groups (scale byte 0): {zero_groups}")
    print("(a) RESULT: " + ("PASS (byte-identical)" if bad_rows == 0 else "FAIL"))
    print("(b) fp32->E4M3 (engine, ncref) versus fp32->BF16->E4M3 (Mistral's vLLM fork):")
    for name in ("K", "V", "IK"):
        dcodes, dsc, n = bd[name]
        print(f"(b)   {name:2s}: codes differing {dcodes} of {n} ({dcodes / n:.5f} = 1 in {n / max(dcodes, 1):.1f}), scale bytes differing {dsc}, "
              f"{bstep[name]} of the differing codes ({100.0 * bstep[name] / max(dcodes, 1):.1f} %) are in a group with an unchanged scale and exactly "
              f"one E4M3 step apart (the others are in the groups whose scale changed)")
    tot = sum(v[0] for v in bd.values())
    n = sum(v[2] for v in bd.values())
    print(f"(b)   all: {tot} of {n} codes ({tot / n:.5f} = 1 in {n / max(tot, 1):.1f})")
    return 0 if bad_rows == 0 else 1


def read_samples(prefix, m):
    QC, KC, IQC, OC = m["qkv_cols"], m["ikw_cols"], m["iq_cols"], m["out_cols"]
    raw = np.fromfile(prefix + ".samp", dtype=np.uint8)
    off, out = 0, []
    while off < raw.size:
        t, a, b, nsel, nsc = np.frombuffer(raw, dtype=np.int32, count=5, offset=off)
        off += 20
        def take(n, dt=F32):
            nonlocal off
            v = np.frombuffer(raw, dtype=dt, count=n, offset=off)
            off += 4 * n
            return v
        rec = dict(t=int(t), a=int(a), block=int(b), qkv=take(QC), ikw=take(KC), iq=take(IQC), oF=take(OC), oR=take(OC))
        rec["sel"] = take(int(nsel), np.int32) if nsel else None
        rec["score"] = take(int(nsc)) if nsc else None
        out.append(rec)
    return out


def topk_stable(score, k):
    key = np.where(np.isnan(score), -np.inf, score)
    return np.sort(np.argsort(-key, kind="stable")[:k])


def cmd_sel(prefix):
    m = read_meta(prefix)
    N, NA, hd, idd, H, IH, topk = m["n"], m["n_att"], m["head_dim"], m["idx_dim"], m["heads"], m["idx_heads"], m["topk"]
    kvs, iks = m["kv8_stride"], m["ik8_stride"]
    hd4, id4, ng = (hd + 3) // 4 * 4, (idd + 3) // 4 * 4, (hd + 127) // 128
    kv8 = np.fromfile(prefix + ".kv8", dtype=np.uint8).reshape(NA, N, kvs)
    ik8 = np.fromfile(prefix + ".ik8", dtype=np.uint8).reshape(NA, N, iks)
    K32, V32, IK32, _, _ = load_caches(prefix, m)
    L64 = lut64()

    def pow2(sb):
        sb = np.asarray(sb).astype(np.int64)
        return np.where(sb == 0, 0.0, np.ldexp(1.0, sb - 127))

    def dec_kv(a, rows):
        b = kv8[a, rows]
        kd = L64[b[:, :hd]] * np.repeat(pow2(b[:, 2 * hd4:2 * hd4 + ng]), 128, axis=1)[:, :hd]
        vd = L64[b[:, hd4:hd4 + hd]] * np.repeat(pow2(b[:, 2 * hd4 + ng:2 * hd4 + 2 * ng]), 128, axis=1)[:, :hd]
        return kd, vd

    def dec_ik(a, n):
        b = ik8[a, :n]
        return L64[b[:, :idd]] * pow2(b[:, id4])[:, None]

    recs = read_samples(prefix, m)
    print(f"(c) {prefix}: {len(recs)} sampled (row, block) pairs, {sum(r['sel'] is not None for r in recs)} in the sparse regime")
    # Acceptance (18 Dec): the engine's fp32 scores and outputs agree with float64 to 2.4e-7 / 7.5e-7 on the
    # real model; the tolerances were 1e-4, which let an injected error of 3e-5 pass. A selection that differs from the
    # float64 top-k is accepted only at a near-tie: every differing position within 2 x (that row's score error) of the cut.
    TOL_SCORE, TOL_OUT = 5e-6, 5e-6
    n_sp = n_sel_eq = n_kernel_eq = n_sel_bad = 0
    worst_gap_mis = 0.0          # largest gap (relative to max|score|) among positions the engine selected differently
    worst_err = 0.0              # largest |engine score - float64 score| / max|score|
    mis_pos = 0
    o_err = 0.0                  # attention output: max |oF - o64| / max |o64|
    o_err_abs = 0.0
    fp8_vs_fp32_o = []           # |oF - oR| / max|oR| per sample (information)
    bsel_diff = []               # (b): selections that change with BF16-rounded keys and query
    sel32_diff = []              # selections that change with the fp32 (unquantised) keys and query
    cut_gaps = []                # gap between the k-th and (k+1)-th float64 scores, relative
    ikb_cache = {}
    for r in recs:
        a, t = r["a"], r["t"]
        L = t + 1
        q = r["qkv"][:H * hd].astype(np.float64).reshape(H, hd)
        if r["sel"] is not None:
            n_sp += 1
            # ---- scores from the FP8 bytes, float64
            ikd = dec_ik(a, L)
            iq = r["iq"].reshape(IH, idd)
            iq8 = np.stack([ncref.fp8_cache_row(iq[g]) for g in range(IH)]).astype(np.float64)
            w = r["ikw"][idd:idd + IH].astype(np.float64) * (idd * IH) ** -0.5
            s64 = np.zeros(L)
            for g in range(IH):
                s64 += w[g] * np.maximum(ikd @ iq8[g], 0.0)
            smax = np.max(np.abs(s64))
            se = r["score"].astype(np.float64)
            err = np.max(np.abs(se - s64)) / smax
            worst_err = max(worst_err, err)
            # ---- selection kernel against the engine's own fp32 scores: must be exact
            sel_e = np.asarray(r["sel"], dtype=np.int64)
            sel_k = topk_stable(r["score"], topk)
            n_kernel_eq += int(np.array_equal(sel_k, sel_e))
            # ---- float64 selection
            sel64 = topk_stable(s64, topk)
            srt = np.sort(s64)[::-1]
            cut_gaps.append((srt[topk - 1] - srt[topk]) / smax)
            if np.array_equal(sel64, sel_e):
                n_sel_eq += 1
            else:
                sd = np.setxor1d(sel64, sel_e)
                mis_pos += sd.size
                cut = srt[topk - 1]
                gap = np.max(np.abs(s64[sd] - cut)) / smax
                worst_gap_mis = max(worst_gap_mis, gap)
                near_tie = gap <= 2.0 * err
                n_sel_bad += 0 if near_tie else 1
                print(f"(c)   row {t} block {r['block']}: {sd.size} positions differ from the float64 top-{topk}, largest gap to the cut "
                      f"{gap:.3g} of max|score| (engine score error here {err:.3g}): {'near-tie, accepted' if near_tie else 'NOT a near-tie'}")
            # ---- (b) selection with the reference's BF16 rounding before the FP8 conversion (keys and query)
            if a not in ikb_cache:
                ikb_cache[a] = np.stack([ncref.fp8_cache_row(bf16_round(IK32[a][j])) for j in range(N)]).astype(np.float64)
            ikb = ikb_cache[a][:L]
            iqb = np.stack([ncref.fp8_cache_row(bf16_round(iq[g])) for g in range(IH)]).astype(np.float64)
            sb = np.zeros(L)
            for g in range(IH):
                sb += w[g] * np.maximum(ikb @ iqb[g], 0.0)
            bsel_diff.append(np.setxor1d(topk_stable(sb, topk), sel64).size // 2)
            # ---- selection with fp32 keys and query (no FP8 at all): how much FP8 itself moves the selection
            s32 = np.zeros(L)
            ik32 = IK32[a][:L].astype(np.float64)
            for g in range(IH):
                s32 += w[g] * np.maximum(ik32 @ iq[g].astype(np.float64), 0.0)
            sel32_diff.append(np.setxor1d(topk_stable(s32, topk), sel64).size // 2)
            rows = sel_e
        else:
            rows = np.arange(L)
        # ---- attention output from the cache bytes of the attended rows, float64
        kd, vd = dec_kv(a, rows)
        lg = (q @ kd.T) / np.sqrt(hd)
        lg -= lg.max(axis=1, keepdims=True)
        p = np.exp(lg)
        p /= p.sum(axis=1, keepdims=True)
        o64 = (p @ vd).reshape(-1)
        oF = r["oF"].astype(np.float64)
        e = np.max(np.abs(oF - o64))
        o_err_abs = max(o_err_abs, e)
        o_err = max(o_err, e / np.max(np.abs(o64)))
        oR = r["oR"].astype(np.float64)
        fp8_vs_fp32_o.append(np.max(np.abs(oF - oR)) / np.max(np.abs(oR)))
    print(f"(c) sparse rows: {n_sp}; selection kernel == exact stable top-{topk} of the engine's own fp32 scores: {n_kernel_eq} of {n_sp}")
    print(f"(c) engine fp32 scores vs float64 recomputation from the cache bytes: max error {worst_err:.3g} of max|score|")
    print(f"(c) engine selection == float64 top-{topk} from the same bytes: {n_sel_eq} of {n_sp}; positions differing {mis_pos}; "
          f"largest gap of a differing position to the cut {worst_gap_mis:.3g} of max|score|; rows differing beyond a near-tie: {n_sel_bad}")
    if cut_gaps:
        cg = np.array(cut_gaps)
        nz = cg[cg > 0]
        print(f"(c) gap between the {topk}th and {topk + 1}th float64 scores (relative): rows with an exact tie (gap 0): {int(np.sum(cg == 0))}; "
              f"smallest non-zero gap {nz.min() if nz.size else 0:.3g}, median {np.median(cg):.3g}, "
              f"rows with gap < 1e-6: {int(np.sum(cg < 1e-6))}, < 1e-4: {int(np.sum(cg < 1e-4))}")
    print(f"(c) attention output vs float64 recomputation from the FP8 bytes of the selected rows: max {o_err:.3g} relative to max|o| "
          f"({o_err_abs:.3g} absolute), over {len(recs)} rows")
    fo = np.array(fp8_vs_fp32_o)
    print(f"(c) information: FP8-cache output vs fp32-cache output (same inputs, same row): median {np.median(fo):.3g}, max {fo.max():.3g} of max|o|")
    if bsel_diff:
        bs, s3 = np.array(bsel_diff), np.array(sel32_diff)
        print(f"(b) selection with BF16-rounded keys and query before E4M3 (Mistral's format) vs ours (float64, same rows): "
              f"positions swapped per row mean {bs.mean():.2f}, median {np.median(bs):.0f}, max {bs.max()}, rows with any change {int(np.sum(bs > 0))} of {bs.size}")
        print(f"(c) information: selection with fp32 keys and query (no FP8) vs FP8: positions swapped per row mean {s3.mean():.1f}, "
              f"median {np.median(s3):.0f}, max {s3.max()} of {topk}")
    ok = n_kernel_eq == n_sp and n_sel_bad == 0 and worst_err < TOL_SCORE and o_err < TOL_OUT
    print(f"(c) RESULT: " + ("PASS" if ok else "CHECK") + f" (tolerances: scores {TOL_SCORE:g}, output {TOL_OUT:g}, selection = float64 top-k except near-ties)")
    return 0 if ok else 1


def cmd_logits(ids_path, fa, fb, label="", split=2048, vocab=262144):
    ids = np.array([int(v) for v in open(ids_path).read().replace("\n", "").split(",") if v.strip()], dtype=np.int64)
    rows = os.path.getsize(fa) // (4 * vocab)
    if os.path.getsize(fb) // (4 * vocab) != rows or rows * 4 * vocab != os.path.getsize(fa):
        sys.exit("logits files differ in size or are not whole rows")
    if rows != ids.size:
        sys.exit(f"{rows} rows but {ids.size} ids")
    A = np.memmap(fa, dtype=F32, mode="r", shape=(rows, vocab))
    B = np.memmap(fb, dtype=F32, mode="r", shape=(rows, vocab))
    kl = np.zeros(rows - 1)
    top_eq = np.zeros(rows - 1, dtype=bool)
    marg = np.full(rows - 1, np.nan)
    dlp = np.zeros(rows - 1)
    lpa_true = np.zeros(rows - 1)
    maxd = np.zeros(rows - 1)
    bad_rows = []                       # rows with a NaN / inf logit in either file: a broken run, never counted as KL 0
    for t in range(rows - 1):           # the last row has no target
        a = A[t].astype(np.float64)
        b = B[t].astype(np.float64)
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            # (python's max(0.0, nan) is 0.0: without this test such a row was silently counted with KL = 0)
            bad_rows.append(t)
            kl[t], dlp[t], lpa_true[t], maxd[t] = np.inf, np.nan, np.nan, np.inf
            continue
        la = a - (a.max() + np.log(np.sum(np.exp(a - a.max()))))
        lb = b - (b.max() + np.log(np.sum(np.exp(b - b.max()))))
        pa = np.exp(la)
        kl[t] = max(0.0, float(np.sum(pa * (la - lb))))
        ia, ib = int(np.argmax(a)), int(np.argmax(b))
        top_eq[t] = ia == ib
        if ia != ib:
            marg[t] = la[ia] - la[ib]
        y = ids[t + 1]
        dlp[t] = lb[y] - la[y]
        lpa_true[t] = la[y]
        maxd[t] = np.max(np.abs(a - b))
    ctx = np.arange(1, rows)            # context length of row t = t + 1
    print(f"(d) {label}: {rows} rows ({rows - 1} with a target), A = {os.path.basename(fa)}, B = {os.path.basename(fb)}")
    if bad_rows:
        print(f"(d) INVALID: {len(bad_rows)} rows hold non-finite logits (first {bad_rows[:5]}); they are counted with KL = inf and the "
              f"means below are not usable")

    def summary(name, msk):
        if not msk.any():
            return
        k = kl[msk]
        dis = ~top_eq[msk]
        mg = marg[msk][dis]
        print(f"(d)   {name:16s} rows {int(msk.sum()):5d}: KL(A||B) mean {k.mean():.3e} median {np.median(k):.3e} p99 {np.percentile(k, 99):.3e} "
              f"max {k.max():.3e}; >0.1: {int(np.sum(k > 0.1))}, >1: {int(np.sum(k > 1))}; top-1 agree {100 * (1 - dis.mean()):.2f} % "
              f"({int(dis.sum())} disagreements, A margin max {np.max(mg) if mg.size else 0:.3f} median {np.median(mg) if mg.size else 0:.3f}); "
              f"dlogp(true) mean {dlp[msk].mean():+.4e} +- {dlp[msk].std(ddof=1) / np.sqrt(max(msk.sum(), 2)):.1e} (s.e.) (|.| mean {np.abs(dlp[msk]).mean():.3e}); ppl ratio B/A {np.exp(-dlp[msk].mean()):.5f} "
              f"(ppl A {np.exp(-lpa_true[msk].mean()):.3f}); max|dlogit| {maxd[msk].max():.3f}")
    summary("all", np.ones(rows - 1, dtype=bool))
    summary(f"ctx <= {split}", ctx <= split)
    summary(f"ctx > {split}", ctx > split)
    return 1 if bad_rows else 0


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    cmd = sys.argv[1]
    if cmd == "quant":
        return cmd_quant(sys.argv[2])
    if cmd == "sel":
        return cmd_sel(sys.argv[2])
    if cmd == "logits":
        label = ""
        split = 2048
        args = sys.argv[2:]
        if "--label" in args:
            i = args.index("--label")
            label = args[i + 1]
            del args[i:i + 2]
        if "--split" in args:
            i = args.index("--split")
            split = int(args[i + 1])
            del args[i:i + 2]
        return cmd_logits(args[0], args[1], args[2], label, split)
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
