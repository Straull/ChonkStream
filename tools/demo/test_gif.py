#!/usr/bin/env python3
"""test_gif.py - checks the GIF writer and the PNG reader of record_demo.py without a browser.

    python test_gif.py            prints one line per check and "ALL: PASS" (exit 0)
    python test_gif.py FILE.gif   also decodes FILE.gif with the independent decoder below and prints its frames

The decoder here is written separately from the encoder (after the GIF89a specification, appendix F, and the way
common decoders grow the code width), so that an off-by-one in the encoder cannot hide behind the same mistake.
"""
import os
import struct
import sys
import tempfile
import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import record_demo as rd  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print("%s  %s%s" % ("PASS" if ok else "FAIL", name, ("  (" + detail + ")") if detail else ""))
    if not ok:
        FAILS.append(name)


def lzw_decode(data, min_size):
    clear, eoi = 1 << min_size, (1 << min_size) + 1
    pos = 0
    nbits_total = len(data) * 8
    size = min_size + 1
    table = None
    prev = None
    out = bytearray()

    def reset():
        return [bytes([i]) for i in range(1 << min_size)] + [b"", b""]

    table = reset()
    while pos + size <= nbits_total:
        code = 0
        for k in range(size):
            bit = (data[(pos + k) >> 3] >> ((pos + k) & 7)) & 1
            code |= bit << k
        pos += size
        if code == clear:
            table = reset()
            size = min_size + 1
            prev = None
            continue
        if code == eoi:
            break
        if prev is None:
            entry = table[code]
            out += entry
            prev = entry
            continue
        if code < len(table):
            entry = table[code]
            table.append(prev + entry[:1])
        elif code == len(table):
            entry = prev + prev[:1]
            table.append(entry)
        else:
            raise ValueError("bad LZW code %d (table %d)" % (code, len(table)))
        out += entry
        prev = entry
        if len(table) >= (1 << size) and size < 12:
            size += 1
    return bytes(out)


def decode_gif(path):
    b = open(path, "rb").read()
    assert b[:6] == b"GIF89a"
    w, h, packed, _, _ = struct.unpack("<HHBBB", b[6:13])
    i = 13
    gct = None
    if packed & 0x80:
        n = 2 << (packed & 7)
        gct = np.frombuffer(b[i:i + 3 * n], dtype=np.uint8).reshape(n, 3)
        i += 3 * n
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    frames, delays = [], []
    trans, delay = None, 0
    while True:
        t = b[i]
        if t == 0x3B:
            break
        if t == 0x21:
            label = b[i + 1]
            i += 2
            if label == 0xF9:
                _, pk, delay, ti, _ = struct.unpack("<BBHBB", b[i:i + 6])
                trans = ti if pk & 1 else None
            while b[i]:
                i += b[i] + 1
            i += 1
            continue
        assert t == 0x2C
        x, y, fw, fh, pk = struct.unpack("<HHHHB", b[i + 1:i + 10])
        i += 10
        mcs = b[i]
        i += 1
        data = bytearray()
        while b[i]:
            data += b[i + 1:i + 1 + b[i]]
            i += b[i] + 1
        i += 1
        idx = np.frombuffer(lzw_decode(bytes(data), mcs), dtype=np.uint8)
        assert idx.size == fw * fh, "frame has %d pixels, expected %d" % (idx.size, fw * fh)
        idx = idx.reshape(fh, fw)
        rgb = gct[idx]
        if trans is not None:
            keep = idx == trans
            region = canvas[y:y + fh, x:x + fw]
            rgb = np.where(keep[..., None], region, rgb)
        canvas[y:y + fh, x:x + fw] = rgb
        frames.append(canvas.copy())
        delays.append(delay)
    return w, h, frames, delays


def png_encode(img, filt_for_row):
    """a PNG with the given filter per row (for the reader's test)"""
    h, w, c = img.shape
    raw = bytearray()
    prev = np.zeros(w * c, dtype=np.int32)
    for y in range(h):
        row = img[y].reshape(-1).astype(np.int32)
        f = filt_for_row(y)
        a = np.concatenate([np.zeros(c, np.int32), row[:-c]])
        cc = np.concatenate([np.zeros(c, np.int32), prev[:-c]])
        if f == 0:
            pr = np.zeros_like(row)
        elif f == 1:
            pr = a
        elif f == 2:
            pr = prev
        elif f == 3:
            pr = (a + prev) >> 1
        else:
            p = a + prev - cc
            pa, pb, pc = abs(p - a), abs(p - prev), abs(p - cc)
            pr = np.where((pa <= pb) & (pa <= pc), a, np.where(pb <= pc, prev, cc))
        raw.append(f)
        raw += ((row - pr) & 255).astype(np.uint8).tobytes()
        prev = row

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2 if c == 3 else 6, 0, 0, 0)) +
            chunk(b"IDAT", zlib.compress(bytes(raw))) + chunk(b"IEND", b""))


def main():
    rng = np.random.default_rng(1)
    # PNG reader: every filter type, RGB and RGBA
    for c in (3, 4):
        img = rng.integers(0, 256, size=(23, 37, c), dtype=np.uint8)
        got = rd.png_decode(png_encode(img, lambda y: y % 5))
        check("PNG reader, filters 0-4, %d channels" % c, np.array_equal(got, img[:, :, :3]))
    # LZW round trip: short, long, runs, all 256 values, table resets (> 4096 codes)
    cases = {"empty": b"", "one": b"\x07", "run": b"\x05" * 100000, "all": bytes(range(256)) * 40,
             "noise": rng.integers(0, 256, 300000, dtype=np.uint8).tobytes(),
             "ui-like": (rng.integers(0, 4, 200000, dtype=np.uint8) * 60).tobytes()}
    for k, v in cases.items():
        check("LZW round trip: %s (%d bytes)" % (k, len(v)), lzw_decode(rd.lzw_encode(v), 8) == v)
    # whole GIF: frames that change in places, one identical frame (merged), exact palette colours
    base = np.full((120, 200, 3), 240, dtype=np.uint8)
    frames = [base.copy()]
    for t in range(6):
        f = frames[-1].copy()
        f[10 + t * 15:20 + t * 15, 20:60 + t * 20] = (40, 90, 176)
        f[100:110, 150:190] = (t * 40, 20, 20)
        frames.append(f)
    frames.append(frames[-1].copy())
    fd, path = tempfile.mkstemp(suffix=".gif")
    os.close(fd)
    try:
        size, written = rd.write_gif(path, frames, [10] * len(frames))
        w, h, dec, delays = decode_gif(path)
        pal = rd.build_palette(frames, 255)
        expect = [pal[rd.to_indices(f, pal)] for f in frames]
        same = all(np.array_equal(dec[i], expect[i]) for i in range(len(dec)))
        check("GIF: size and frame count", (w, h) == (200, 120) and len(dec) == written == len(frames) - 1,
              "%d frames stored of %d" % (written, len(frames)))
        check("GIF: decoded frames equal the quantised input", same)
        check("GIF: an unchanged frame lengthens the previous one", delays[-1] == 20, str(delays))
        check("GIF: flat colours are kept exactly", np.array_equal(dec[3], frames[3]))
        many = rng.integers(0, 256, size=(60, 60, 3), dtype=np.uint8)
        many[:30] = (17, 18, 20)
        pal = rd.build_palette([many], 200)
        check("palette: at most the colours asked for, the common one exact", len(pal) <= 200 and tuple(pal[0]) == (17, 18, 20), "%d" % len(pal))
    finally:
        os.remove(path)
    if len(sys.argv) > 1:
        w, h, dec, delays = decode_gif(sys.argv[1])
        check("decode %s" % os.path.basename(sys.argv[1]), len(dec) > 0,
              "%d x %d, %d frames, %.1f s" % (w, h, len(dec), sum(delays) / 100))
    print("ALL: PASS" if not FAILS else "FAILED: %s" % ", ".join(FAILS))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
