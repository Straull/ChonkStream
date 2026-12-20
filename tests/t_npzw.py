"""independent reader for the archives written by tests/t_npzw.cpp: zipfile (CRC of every member) + numpy.load.
    python -I tests/t_npzw.py OUTDIR
"""
import sys
import zipfile
from pathlib import Path

import numpy as np

fails = 0


def check(c, msg):
    global fails
    if not c:
        fails += 1
        print("FAIL", msg)


d = Path(sys.argv[1])
for name in ("t_small.npz", "t_z64.npz"):
    p = d / name
    with zipfile.ZipFile(p) as z:
        check(z.testzip() is None, f"{name}: CRC error in a member")
        infos = {i.filename: i for i in z.infolist()}
        check(set(infos) == {"full_logits.npy", "ids.npy", "logprob_target.npy", "full_pos.npy", "empty2d.npy"}, f"{name}: members {sorted(infos)}")
        check(all(i.compress_type == zipfile.ZIP_STORED for i in infos.values()), f"{name}: not stored")
        if name == "t_z64.npz":
            raw = p.read_bytes()
            check(b"PK\x06\x06" in raw and b"PK\x06\x07" in raw, "zip64 end records missing")
    a = np.load(p, allow_pickle=False)
    fl = a["full_logits"]
    check(fl.dtype == np.float32 and fl.shape == (3, 5), f"{name}: full_logits {fl.dtype} {fl.shape}")
    check(np.array_equal(fl, (np.arange(3)[:, None] * 10 + np.arange(5)[None, :] + 0.25).astype(np.float32)), f"{name}: full_logits values")
    check(a["ids"].dtype == np.int32 and a["ids"].tolist() == [1, 7, 262143, 0], f"{name}: ids")
    lp = a["logprob_target"]
    check(lp.dtype == np.float64 and lp.tolist() == [-1.5, 0.0, 3.141592653589793, 1e-300], f"{name}: f8")
    check(a["full_pos"].shape == (0,) and a["full_pos"].dtype == np.int32, f"{name}: empty 1-d")
    check(a["empty2d"].shape == (0, 262144) and a["empty2d"].dtype == np.float32, f"{name}: empty 2-d")
print(f"t_npzw.py: {fails} failed\nALL: {'FAIL' if fails else 'PASS'}")
sys.exit(1 if fails else 0)
