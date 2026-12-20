"""pf_needset.py - distinct routed experts per MoE block over windows of T consecutive tokens, from an engine
--route-log file (per MoE block evaluation: int32 block, then top_k int32 ids; the first token is the warm-up token
and is skipped). Used by docs/PREFILL-DESIGN.md section 4 (needed-set size versus segment length).

usage: python -I tools/pf_needset.py <route file> [top_k=10] [n_moe=28]
"""
import sys
import numpy as np


def main():
    path = sys.argv[1]
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    nm = int(sys.argv[3]) if len(sys.argv) > 3 else 28
    a = np.fromfile(path, dtype=np.int32).reshape(-1, 1 + k)
    if a.shape[0] % nm:
        sys.exit(f"{a.shape[0]} records, not a multiple of {nm}")
    ntok = a.shape[0] // nm - 1                       # minus the warm-up token
    a = a[nm:]                                         # skip warm-up
    blocks = a[:nm, 0]
    if not all((a[i * nm:(i + 1) * nm, 0] == blocks).all() for i in range(ntok)):
        sys.exit("block order differs between tokens")
    ids = a[:, 1:].reshape(ntok, nm, k)               # [token][moe ordinal][k]
    print(f"{path}: {ntok} tokens, {nm} MoE blocks (block ids {blocks[0]}..{blocks[-1]})")
    print("   T   offsets  distinct experts per block: mean / min / max over blocks (mean over offsets)   share of 512")
    for T in [16, 64, 128, 256, 512, 1024, 1536, ntok]:
        if T > ntok:
            continue
        offs = list(range(0, ntok - T + 1, max(1, T // 2)))[:16]
        per = []
        for o in offs:
            w = ids[o:o + T]
            per.append([len(np.unique(w[:, b, :])) for b in range(nm)])
        per = np.array(per, dtype=float)               # [offsets][blocks]
        m = per.mean(axis=0)
        print(f"{T:5d}  {len(offs):3d}      {m.mean():7.1f} / {m.min():6.1f} / {m.max():6.1f}"
              f"                                     {m.mean() / 512 * 100:5.1f} %")
    # usage concentration over the whole text: experts used at least once / at least 10 times per block
    cnt = np.zeros((nm, 512), dtype=np.int64)
    for b in range(nm):
        np.add.at(cnt[b], ids[:, b, :].ravel(), 1)
    print(f"whole text: experts used >= 1 / >= 5 / >= 20 times, mean over blocks: "
          f"{(cnt >= 1).sum(1).mean():.1f} / {(cnt >= 5).sum(1).mean():.1f} / {(cnt >= 20).sum(1).mean():.1f}")


if __name__ == "__main__":
    main()
