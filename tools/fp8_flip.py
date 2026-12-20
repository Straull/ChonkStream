#!/usr/bin/env python3
"""fp8_flip.py - is an engine-vs-ncref difference of an FP8-cache run ONE rounding flip of a cache element?

With FP8 attention caches (nc --kv fp8) a K / V element whose fp32 value lies within the engine's own ~1e-6 error of an
E4M3 rounding boundary is stored as the neighbouring code, and the attention output then differs from ref/ncref.py by
far more than the fp32 tolerance (1e-4 .. 1e-2), after which the two runs drift apart. So an FP8 check is done in two
steps:
  1. nc check --ref <full ncref dump made with --kv fp8 --iq fp8> --kv fp8 --iq fp8          (default tolerance 2e-4)
     Everything up to the FIRST DIVERGENCE line matches at the fp32 tolerance. That line names token T, attention block
     b, key "b{b}.o", the worst index i and the engine's value there.
  2. python tools/fp8_flip.py <ckpt> <dump.npz> b T i <engine value>
     recomputes the K / V rows 0..T of block b from the dump's b{b}.x with ncref's own functions (in float64 for the
     distance to the boundaries), lists the cache elements closest to a rounding boundary, flips each candidate to the
     code on the other side and recomputes the attention output of token T. The divergence is EXPLAINED when one flip
     reproduces the engine's value at index i (|o_flipped - engine| ~ 1e-7) and the max |o_flipped - o_ref| equals the
     error `nc check` printed. Anything else is a real difference.
Verified cases (18 Dec, review of the FP8 cache integration): tiny kv_tiny (token 11, block 5: V row 9, 2.4e-5 from a
boundary), tiny kv_tk8 (token 9, block 2, sparse regime: K row 8, 9e-7), real checkpoint (token 14, block 32: V row 14
index 41, 6e-8 from the boundary 3.875; flipped value 0.0544803441 against the engine's 0.0544803329).
Only K and V flips of the attended rows are tried (dense regime: all rows; sparse regime: the rows of the dump's
b{b}.sel); a flip of an indexer key that changes the SELECTION shows up in `nc check` as a "sel" difference instead.
Run from the project root (it imports ref/ncref.py); CPU only, a few seconds; set OPENBLAS_NUM_THREADS=6.
"""
import sys, numpy as np
sys.path.insert(0, "ref"); import ncref
F32 = np.float32
ck, dump, b, T, oi, eng = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6])
d = np.load(dump)
m = ncref.Model(ck, kv="fp8", iq="fp8")
c = m.cfg
A = m.block(b).att
X = d[f"b{b}.x"][:T + 1]
Hh, hd = c.att_heads, c.att_head_dim
vals = np.sort(np.unique(np.abs(ncref.E4M3_LUT[~np.isnan(ncref.E4M3_LUT)]).astype(np.float64)))
mids = (vals[1:] + vals[:-1]) / 2
def rows(t):
    x = X[t]
    return {"K": A.wk @ x, "V": A.wv @ x}, {"K": A.wk.astype(np.float64) @ x.astype(np.float64), "V": A.wv.astype(np.float64) @ x.astype(np.float64)}
cand = []
K = np.zeros((T + 1, hd), F32); V = np.zeros((T + 1, hd), F32)
codes = {}
for t in range(T + 1):
    r32, r64 = rows(t)
    for name in ("K", "V"):
        x32 = r32[name]
        cd, sc = ncref.fp8_cache_quant(x32, ncref.FP8_GROUP)
        codes[(name, t)] = (cd.copy(), sc.copy())
        (K if name == "K" else V)[t] = ncref.fp8_cache_dequant(cd, sc, ncref.FP8_GROUP)
        for g0 in range(0, hd, ncref.FP8_GROUP):
            s = float(sc[g0 // ncref.FP8_GROUP])
            amax = float(np.max(np.abs(x32[g0:g0 + ncref.FP8_GROUP])))
            # distance of amax/448 to the power of two below it (a scale flip): relative
            q = amax / 448.0
            lg = np.log2(q) if q > 0 else 0
            cand.append((abs(lg - round(lg)) * np.log(2), "scale", name, t, g0, q, 0))
            y = np.abs(r64[name][g0:g0 + ncref.FP8_GROUP]) / s
            for i, yy in enumerate(y):
                j = int(np.argmin(np.abs(mids - yy)))
                rel = abs(mids[j] - yy) / max(yy, 1e-30)
                cand.append((rel, "elem", name, t, g0 + i, yy, j))
cand.sort(key=lambda z: z[0])
print("closest cache elements to an E4M3 rounding boundary (relative distance), rows 0..%d of block %d:" % (T, b))
for z in cand[:6]:
    print("  rel %.3e  %s %s row %d index %d  value/scale %.9g" % (z[0], z[1], z[2], z[3], z[4], z[5]))
def SEL(t):
    L = t + 1
    if L <= c.idx_topk: return np.arange(L)
    r = d[f'b{b}.sel'][t]
    return r[:c.idx_topk]
def attend(Kc, Vc, t):
    sel = SEL(t)
    q = (A.wq @ X[t]).reshape(Hh, hd)
    a = (q @ Kc[sel].T) * F32(hd ** -0.5)
    a = a - np.max(a, axis=1, keepdims=True)
    p = np.exp(a); p = p / np.sum(p, axis=1, keepdims=True, dtype=np.float32)
    return (p @ Vc[sel]).reshape(-1)
o_ref = d[f"b{b}.o"][T]
o0 = attend(K, V, T)
print("recomputed o[%d] %.9g, dump %.9g, engine %.9g (max |recomputed - dump| over o: %.2e)" % (oi, o0[oi], o_ref[oi], eng, np.max(np.abs(o0 - o_ref))))
for z in cand[:6]:
    if z[1] != "elem": continue
    _, _, name, t, i, yy, j = z
    cd, sc = codes[(name, t)]
    cd2 = cd.copy()
    v0 = float(ncref.E4M3_LUT[cd[i] & 0x7F])
    lo, hi = vals[j], vals[j + 1]
    newv = hi if abs(v0 - lo) < abs(v0 - hi) else lo
    nc_ = int(ncref.e4m3_encode(np.array([newv], F32))[0]) | (cd[i] & 0x80)
    cd2[i] = nc_
    K2, V2 = K.copy(), V.copy()
    (K2 if name == "K" else V2)[t] = ncref.fp8_cache_dequant(cd2, sc, ncref.FP8_GROUP)
    o1 = attend(K2, V2, T)
    print("  flip %s row %d index %d (code value %g -> %g, rel distance %.2e): o[%d] = %.9g ; |o_flipped - engine| at that index %.2e ; max|o_flipped - o_ref| %.3e"
          % (name, t, i, v0, newv, z[0], oi, o1[oi], abs(o1[oi] - eng), np.max(np.abs(o1 - o_ref))))
