# mtp_iref.py - INDEPENDENT reference of the MTP draft head, written for the adversarial review of src/model/mtp.*.
#
# It shares no code with ref/ncref.py nor with the engine: it parses the safetensors headers itself, decodes the weight
# formats itself (BF16, FP8-E4M3 grid with power-of-two block scales, MXFP4 experts) and evaluates docs/spec/06 section
# 3.2 in float64 (the unembedding in float32). Batched over rows: every linear part is one matrix product, the routed
# experts are grouped by expert id. Dense attention only (context <= dsa.topk); fp32-exact K / V rows.
#
#   python -I tests/mtp_iref.py dump <ckpt> <ncref dump.npz>
#       teacher-forced on the dump's own h / tokens: compares x, a, ids, w, z, routed, shared, m, draft logits, drafts,
#       prefill argmax with the dump's mtp.* arrays. Exit code 1 on a mismatch.
#   python -I tests/mtp_iref.py gen <ckpt> <gen.bin> <out.npz> [max_positions]
#       gen.bin = the file written by "t_mtp --gen". Checks that argmax(output.weight @ h[p]) == ids[p + 1] for every
#       generated position (the (token, h) pairing of the file), then drafts K = 3 tokens greedily at every drafting
#       position with the true-pair cache, and writes drafts [n, 3], P [n], and the acceptance counts. The C++ driver's
#       per-position drafts ("t_mtp --accept ... --dump f") are compared with this file by "cmp".
#   python -I tests/mtp_iref.py cmp <iref out.npz> <t_mtp dump.bin>
import json
import struct
import sys
import time

import numpy as np

F64 = np.float64


def die(msg):
    print("mtp_iref: " + msg)
    sys.exit(2)


# ---------------------------------------------------------------------------------------------------- checkpoint
class Ck:
    def __init__(self, d):
        import glob
        import os
        self.dir = d
        self.t = {}
        self.files = sorted(glob.glob(os.path.join(d, "*.safetensors")))
        if not self.files:
            die("no safetensors in " + d)
        for fi, p in enumerate(self.files):
            with open(p, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(n))
            for name, v in hdr.items():
                if name == "__metadata__":
                    continue
                self.t[name] = (fi, 8 + n + v["data_offsets"][0], v["data_offsets"][1] - v["data_offsets"][0], v["dtype"], v["shape"])
        with open(os.path.join(d, "params.json"), "rb") as f:
            self.params = json.load(f)

    def raw(self, name, off=0, nbytes=None):
        fi, o, n, dt, sh = self.t[name]
        if nbytes is None:
            nbytes = n - off
        with open(self.files[fi], "rb") as f:
            f.seek(o + off)
            b = f.read(nbytes)
        if len(b) != nbytes:
            die("short read of " + name)
        return b

    def shape(self, name):
        return self.t[name][4]

    def f(self, name):
        """tensor as float64 (BF16 or F32), exact"""
        fi, o, n, dt, sh = self.t[name]
        b = self.raw(name)
        if dt == "BF16":
            a = (np.frombuffer(b, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
        elif dt == "F32":
            a = np.frombuffer(b, dtype="<f4")
        else:
            die(f"{name}: dtype {dt}")
        return a.astype(F64).reshape(sh)

    def u8(self, name):
        fi, o, n, dt, sh = self.t[name]
        if dt != "U8":
            die(f"{name}: dtype {dt}")
        return np.frombuffer(self.raw(name), dtype=np.uint8).reshape(sh)


def e4m3_rne(x):
    """round-to-nearest-even onto the FP8 E4M3 grid, |x| clamped to 448 (3 mantissa bits, exponents -6..8, subnormals
    with step 2^-9)"""
    a = np.minimum(np.abs(x), 448.0)
    m, ex = np.frexp(a)                       # a = m * 2^ex, m in [0.5, 1)
    e = np.maximum(ex - 1, -6)
    step = np.ldexp(1.0, e - 3)
    q = np.rint(a / step) * step              # np.rint = ties to even; a / step is exact (power of two)
    q = np.minimum(q, 448.0)
    return np.copysign(q, x)


def linear(ck, base):
    """effective weight matrix of '<base>.weight': the FP8 grid values when '<base>.qscale_weight' exists, else BF16"""
    w = ck.f(base + ".weight")
    qn = base + ".qscale_weight"
    if qn in ck.t:
        s = ck.f(qn)
        rows, cols = w.shape
        if s.shape != (rows, cols // 32) or cols % 32:
            die(f"{qn}: shape {s.shape}")
        if np.any(s <= 0) or np.any(np.frexp(s)[0] != 0.5):
            die(f"{qn}: not powers of two")
        sf = np.repeat(s, 32, axis=1)
        w = e4m3_rne(w / sf) * sf
    return w


E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0.0, -.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)


def mxfp4(codes, scales):
    """codes [rows, cols/2] (low nibble = even column), scales [rows, cols/32] E8M0 -> float32 [rows, cols] (exact)"""
    rows, half = codes.shape
    w = np.empty((rows, half * 2), dtype=np.float32)
    w[:, 0::2] = E2M1[codes & 15]
    w[:, 1::2] = E2M1[codes >> 4]
    sc = np.ldexp(np.float32(1.0), scales.astype(np.int32) - 127).astype(np.float32)
    w *= np.repeat(sc, 32, axis=1)
    return w


def rmsnorm(x, g, eps):
    return x * (1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)) * g


def act(u, c):
    return np.square(np.maximum(c * np.tanh(u / c), 0.0))


def sigmoid32(x):
    x = x.astype(np.float32)
    return (np.float32(1) / (np.float32(1) + np.exp(-x))).astype(np.float32)


class Head:
    def __init__(self, ck):
        p = ck.params
        self.ck = ck
        self.dim = p["dim"]
        self.eps = p["norm_eps"]
        self.heads, self.hd = p["n_heads"], p["head_dim"]
        self.topk_ctx = p["mtp"]["dsa"]["topk"]
        mo = p["moe"]
        self.E, self.k, self.scale = mo["num_experts"], mo["num_experts_per_tok"], np.float32(mo["routed_scale"])
        if mo.get("router_bias_space") != "score":
            die("router_bias_space != score")
        self.clamp = p["squared_relu_tanh_clamp_scale"]
        L = "mtp_layers.0."
        self.lin = linear(ck, "mtp_linear")
        self.gE, self.gH, self.gM = ck.f("mtp_norm_e.weight"), ck.f("mtp_norm_h.weight"), ck.f("mtp_norm.weight")
        self.gA, self.gF, self.gS = ck.f(L + "attention_norm.weight"), ck.f(L + "ffn_norm.weight"), ck.f(L + "shortcut_moe_pre_norm.weight")
        self.wq, self.wk, self.wv, self.wo = (linear(ck, L + "attention." + n) for n in ("wq", "wk", "wv", "wo"))
        self.gate = ck.f(L + "gate.weight")
        self.rbias = ck.f(L + "router_biases").astype(np.float32)
        self.down = linear(ck, L + "routed_expert_down_proj")
        self.up = linear(ck, L + "routed_expert_up_proj")
        self.gL = ck.f(L + "routed_expert_norm.weight")
        self.sw1, self.sw2 = linear(ck, L + "shared_experts.w1"), linear(ck, L + "shared_experts.w2")
        if self.lin.shape != (self.dim, 2 * self.dim):
            die("mtp_linear shape")

    def embed(self, toks):
        out = np.empty((len(toks), self.dim), dtype=F64)
        for i, t in enumerate(toks):
            b = self.ck.raw("tok_embeddings.weight", int(t) * self.dim * 2, self.dim * 2)
            out[i] = (np.frombuffer(b, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
        return out

    def pre(self, toks, G):
        """rows -> x, q, k, v"""
        e_n = rmsnorm(self.embed(toks), self.gE, self.eps)
        g_n = rmsnorm(np.asarray(G, dtype=F64), self.gH, self.eps)
        x = np.concatenate([e_n, g_n], axis=1) @ self.lin.T            # embedding FIRST, hidden second
        a_in = rmsnorm(x, self.gA, self.eps)
        return x, a_in @ self.wq.T, a_in @ self.wk.T, a_in @ self.wv.T

    def attend(self, q, Kc, Vc):
        """one row: q [heads*hd], context rows Kc, Vc [n, hd] (own row last) -> a [dim]"""
        if Kc.shape[0] > self.topk_ctx:
            die("context beyond dsa.topk: the sparse regime is not implemented in this reference")
        s = (q.reshape(self.heads, self.hd) @ Kc.T) * (self.hd ** -0.5)      # [heads, n]
        s = s - s.max(axis=1, keepdims=True)
        p = np.exp(s)
        p /= p.sum(axis=1, keepdims=True)
        return (p @ Vc).reshape(-1) @ self.wo.T

    def post(self, x, a):
        """rows x [n, dim], attention outputs a [n, dim] -> dict of the intermediates and m"""
        n = x.shape[0]
        r = x + a
        f_in = rmsnorm(r, self.gF, self.eps)
        s_in = rmsnorm(x, self.gS, self.eps)                            # block INPUT x
        rl = (s_in @ self.gate.T).astype(np.float32)
        sg = sigmoid32(rl)
        key = sg + self.rbias[None, :]
        key = np.where(np.isnan(key), np.float32(np.inf), key)
        ids = np.argsort(-key, axis=1, kind="stable")[:, :self.k]       # descending, lower index first on ties
        w = np.empty((n, self.k), dtype=np.float32)
        for i in range(n):
            sel = sg[i, ids[i]]
            tot = np.float32(0)
            for v in sel:
                tot = np.float32(tot + v)
            w[i] = sel / tot * self.scale
        lat = s_in @ self.down.T
        z = np.zeros_like(lat)
        pfx = "mtp_layers.0.experts."
        for e in np.unique(ids):
            rows, cols = np.nonzero(ids == e)
            w1 = mxfp4(self.ck.u8(f"{pfx}{e}.w1.weight"), self.ck.u8(f"{pfx}{e}.w1.weight_scale")).astype(F64)
            w2 = mxfp4(self.ck.u8(f"{pfx}{e}.w2.weight"), self.ck.u8(f"{pfx}{e}.w2.weight_scale")).astype(F64)
            y = act(lat[rows] @ w1.T, self.clamp) @ w2.T
            z[rows] += w[rows, cols].astype(F64)[:, None] * y
        routed = rmsnorm(z, self.gL, self.eps) @ self.up.T
        shared = act(f_in @ self.sw1.T, self.clamp) @ self.sw2.T
        m = rmsnorm((routed + shared) + r, self.gM, self.eps)
        return dict(ids=ids, w=w, z=z, routed=routed, shared=shared, m=m, rl=rl)

    def unembed(self, M):
        """M [n, dim] -> logits [n, vocab] float32, the unembedding streamed in row chunks (never whole in memory)"""
        fi, o, nb, dt, sh = self.ck.t["output.weight"]
        if dt != "BF16":
            die("output.weight dtype")
        V, D = sh
        M32 = np.ascontiguousarray(np.asarray(M, dtype=np.float32).T)
        out = np.empty((M32.shape[1], V), dtype=np.float32)
        step = 8192
        with open(self.ck.files[fi], "rb") as f:
            f.seek(o)
            for r0 in range(0, V, step):
                nr = min(step, V - r0)
                w = (np.frombuffer(f.read(nr * D * 2), dtype="<u2").astype(np.uint32) << 16).view(np.float32).reshape(nr, D)
                out[:, r0:r0 + nr] = (w @ M32).T
        return out


def relerr(a, b):
    b = np.asarray(b, dtype=F64)
    a = np.asarray(a, dtype=F64)
    den = np.max(np.abs(b), axis=-1)
    den = np.where(den > 0, den, 1.0)
    return float(np.max(np.max(np.abs(a - b), axis=-1) / den))


# ---------------------------------------------------------------------------------------------------- dump mode
def cmd_dump(ckdir, npz):
    t0 = time.time()
    ck = Ck(ckdir)
    H = Head(ck)
    D = np.load(npz)
    ids = D["ids"].astype(np.int64)
    h = D["h"]
    T = len(ids)
    K = len(D["mtp.draft"])
    s = int(D["mtp.s"][0])
    rd = D["mtp.draft"].astype(np.int64)
    rows = T - 1 + K
    if D["mtp.x"].shape[0] != rows:
        die("row count")
    # teacher forced inputs of every row
    toks = list(ids[1:]) + [s] + list(rd[:K - 1])
    G = np.concatenate([h[:T - 1], h[T - 1:T], D["mtp.m"][T - 1:T - 1 + K - 1]], axis=0)
    x, q, k, v = H.pre(toks, G)
    a = np.empty_like(x)
    for i in range(rows):                 # row i attends rows 0..i (draft rows follow the true rows: same cache order)
        a[i] = H.attend(q[i], k[:i + 1], v[:i + 1])
    R = H.post(x, a)
    lg = H.unembed(R["m"])
    print(f"independent reference: {rows} rows ({T - 1} prefill + {K} drafts) in {time.time() - t0:.1f} s")
    ok = True
    for key, mine in (("x", x), ("a", a), ("w", R["w"]), ("z", R["z"]), ("routed", R["routed"]), ("shared", R["shared"]), ("m", R["m"])):
        e = relerr(mine, D["mtp." + key])
        good = e < 1e-4
        ok = ok and good
        print(f"  mtp.{key:7s} max row error / row max  {e:.3e}  {'ok' if good else 'MISMATCH'}")
    same_ids = bool(np.array_equal(R["ids"], D["mtp.ids"]))
    ok = ok and same_ids
    print(f"  mtp.ids     {'identical' if same_ids else 'MISMATCH'} ({rows} rows)")
    e = relerr(lg[T - 1:], D["mtp.logits"])
    dr = [int(np.argmax(lg[T - 1 + i])) for i in range(K)]
    good = e < 1e-4 and dr == [int(t) for t in rd]
    ok = ok and good
    print(f"  mtp.logits  {e:.3e}; drafts {dr} vs dump {[int(t) for t in rd]}  {'ok' if good else 'MISMATCH'}")
    if "mtp.pred" in D:
        pr = np.argmax(lg[:T - 1], axis=1)
        good = bool(np.array_equal(pr, D["mtp.pred"]))
        ok = ok and good
        # the pairing itself: slot p predicts ids[p + 2]
        hits = int(np.sum(pr[:T - 2] == ids[2:]))
        print(f"  prefill argmax == mtp.pred: {good}; slot p == ids[p+2] at {hits} of {T - 2} slots")
    # the trunk side of the pairing: h[p] really is the vector that predicts ids[p+1] (generated part only)
    if "gen_ids" in D:
        n_gen = len(D["gen_ids"])
        p0 = T - n_gen + 1 if n_gen > 1 else T
        if p0 < T:
            tl = np.argmax(H.unembed(h[p0 - 1:T - 1]), axis=1)
            good = bool(np.array_equal(tl, ids[p0:T]))
            ok = ok and good
            print(f"  argmax(output.weight @ h[p]) == ids[p+1] on the {T - p0} generated positions of the dump: {good}")
    print("IREF DUMP: " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


# ---------------------------------------------------------------------------------------------------- gen mode
def read_gen(path):
    with open(path, "rb") as f:
        if f.read(4) != b"MTPG":
            die("not a gen file")
        dim, n_prompt, n_fed, n_ids = struct.unpack("<4i", f.read(16))
        ids = np.frombuffer(f.read(4 * n_ids), dtype="<i4").astype(np.int64)
        h = np.frombuffer(f.read(4 * n_fed * dim), dtype="<f4").reshape(n_fed, dim)
    if n_ids != n_fed + 1:
        die("ids / fed")
    return dim, n_prompt, n_fed, ids, h


def cmd_gen(ckdir, gen, outp, max_pos):
    t0 = time.time()
    ck = Ck(ckdir)
    H = Head(ck)
    dim, n_prompt, n_fed, ids, h = read_gen(gen)
    Kd = 3
    P0 = n_prompt - 1
    # last drafting position whose K targets ids[P+2 .. P+K+1] all exist
    P1 = len(ids) - Kd - 2
    if max_pos > 0:
        P1 = min(P1, P0 + max_pos - 1)
    n_true = P1 + 1                          # true-pair slots 0..P1
    # (1) the file's pairing: the trunk's own h[p] must predict ids[p+1] greedily on the generated part
    tl = np.argmax(H.unembed(h[P0:n_fed]), axis=1)
    pair_ok = bool(np.array_equal(tl, ids[P0 + 1:n_fed + 1]))
    print(f"gen file: {n_prompt} prompt tokens, {len(ids) - n_prompt} generated; argmax(out @ h[p]) == ids[p+1] for p = {P0}..{n_fed - 1}: {pair_ok}")
    # (2) true pairs at every slot
    x, q, k, v = H.pre(ids[1:n_true + 1], h[:n_true])
    a = np.empty_like(x)
    for p in range(n_true):
        a[p] = H.attend(q[p], k[:p + 1], v[:p + 1])
    R = H.post(x, a)
    Ps = np.arange(P0, P1 + 1)
    drafts = np.empty((len(Ps), Kd), dtype=np.int64)
    m = R["m"][Ps]
    drafts[:, 0] = np.argmax(H.unembed(m), axis=1)
    print(f"  step 1 done ({time.time() - t0:.0f} s)", flush=True)
    # (3) chained steps: token = previous draft, hidden = previous m, cache = true rows 0..P + this chain's rows
    # the pairing, tested on data: draft 1 of slot P must match ids[P+2] far more often than its neighbours
    off = {o: int(np.sum(drafts[:, 0] == ids[Ps + o])) for o in (0, 1, 2, 3)}
    print(f"  draft 1 of slot P equals ids[P+o]: " + ", ".join(f"o={o}: {c}/{len(Ps)}" for o, c in off.items()) + "   (the spec's pairing is o = 2)", flush=True)
    spec_k = np.empty((len(Ps), 0, k.shape[1]))
    spec_v = np.empty((len(Ps), 0, v.shape[1]))
    for step in range(1, Kd):
        x2, q2, k2, v2 = H.pre(drafts[:, step - 1], m)
        a2 = np.empty_like(x2)
        for i, P in enumerate(Ps):
            Kc = np.concatenate([k[:P + 1], spec_k[i], k2[i:i + 1]], axis=0)
            Vc = np.concatenate([v[:P + 1], spec_v[i], v2[i:i + 1]], axis=0)
            a2[i] = H.attend(q2[i], Kc, Vc)
        R2 = H.post(x2, a2)
        m = R2["m"]
        drafts[:, step] = np.argmax(H.unembed(m), axis=1)
        spec_k = np.concatenate([spec_k, k2[:, None, :]], axis=1)
        spec_v = np.concatenate([spec_v, v2[:, None, :]], axis=1)
        print(f"  step {step + 1} done ({time.time() - t0:.0f} s)", flush=True)
    # acceptance against the tokens the trunk generated: draft k (0-based) at P targets ids[P + 2 + k]
    reached = [0] * Kd
    acc = [0] * Kd
    for i, P in enumerate(Ps):
        for kk in range(Kd):
            reached[kk] += 1
            if drafts[i, kk] != ids[P + 2 + kk]:
                break
            acc[kk] += 1
    print("  acceptance (accepted / reached): " + "  ".join(f"rank {kk + 1}: {acc[kk]}/{reached[kk]}" for kk in range(Kd)))
    np.savez(outp, P=Ps, drafts=drafts, acc=np.array(acc), reached=np.array(reached), pair_ok=np.array([pair_ok]))
    print("IREF GEN: " + ("PASS" if pair_ok else "FAIL"))
    return 0 if pair_ok else 1


def cmd_cmp(iref_npz, dump_bin):
    """dump_bin (t_mtp --accept --dump): "MTPD" | i32 n | i32 K | n * (i32 P, i32 d[K])"""
    I = np.load(iref_npz)
    with open(dump_bin, "rb") as f:
        if f.read(4) != b"MTPD":
            die("not a draft dump")
        n, K = struct.unpack("<2i", f.read(8))
        a = np.frombuffer(f.read(4 * n * (K + 1)), dtype="<i4").reshape(n, K + 1)
    mine = {int(P): d for P, d in zip(I["P"], I["drafts"])}
    same = diff = 0
    first = None
    for row in a:
        P = int(row[0])
        if P not in mine:
            continue
        if np.array_equal(mine[P][:K], row[1:]):
            same += 1
        else:
            diff += 1
            if first is None:
                first = (P, mine[P].tolist(), row[1:].tolist())
    print(f"positions compared: {same + diff}; identical draft triples: {same}; different: {diff}" + (f"; first difference at P = {first[0]}: reference {first[1]} engine {first[2]}" if first else ""))
    ok = same + diff > 0 and diff == 0
    print("IREF CMP: " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) >= 3 and a[0] == "dump":
        sys.exit(cmd_dump(a[1], a[2]))
    if len(a) >= 4 and a[0] == "gen":
        sys.exit(cmd_gen(a[1], a[2], a[3], int(a[4]) if len(a) > 4 else 0))
    if len(a) >= 3 and a[0] == "cmp":
        sys.exit(cmd_cmp(a[1], a[2]))
    die("usage: mtp_iref.py dump <ckpt> <dump.npz> | gen <ckpt> <gen.bin> <out.npz> [max_positions] | cmp <out.npz> <dump.bin>")
