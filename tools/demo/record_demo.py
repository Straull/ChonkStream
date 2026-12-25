#!/usr/bin/env python3
"""record_demo.py - records the ChonkStream chat page while it answers, as an animated GIF (for the README).

    python record_demo.py --url http://127.0.0.1:8080/ --prompt "Write a haiku about the sea." --out demo.gif

What it does, in order:
  1. starts headless Microsoft Edge (no window) with a fresh, temporary profile and its DevTools port on 127.0.0.1;
     every address that is not on this machine is made unreachable (dead proxy + host resolver rules), so the browser
     talks only to the page's server;
  2. opens the page, sets the page's own settings (effort, answer length, theme, language, reasoning pane) in its local
     storage, reloads it and waits until its state dot says the engine is ready;
  3. types the prompt into the message box, presses Enter, and captures the page (Page.captureScreenshot) at a steady
     rate while the answer streams; it stops when the page has written its statistics of the finished answer (or at
     --max-seconds, after pressing Esc so that the engine stops generating);
  4. closes the browser, deletes the temporary profile, and writes an animated GIF: one global palette, frames stored
     as the rectangle that changed (unchanged pixels transparent), each frame shown for the time that really passed
     (playback is real time: nothing is sped up).

With --frames DIR the captured pictures are kept there, and --encode-only DIR writes the GIF from them later, so that
the encoding does not run beside the engine.

Only the Python standard library and numpy. The WebSocket client (RFC 6455, client side, no extensions), the PNG
decoder and the GIF encoder (LZW) are written here. Nothing in the GIF but pixels: no comment, no metadata.
"""
import argparse
import base64
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
import zlib

import numpy as np

EDGE_PATHS = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"]


def say(msg):
    sys.stdout.write("record: %s\n" % msg)
    sys.stdout.flush()


# ============================================================================================ minimal WebSocket client
class WebSocket:
    """Client side of RFC 6455 for ws://127.0.0.1 only: text frames out (masked), text/binary/continuation in."""

    def __init__(self, url, timeout=30):
        u = urllib.parse.urlsplit(url)
        if u.scheme != "ws" or u.hostname not in ("127.0.0.1", "localhost"):
            raise ValueError("only ws://127.0.0.1 is supported: %s" % url)
        self.sock = socket.create_connection((u.hostname, u.port or 80), timeout=timeout)
        key = base64.b64encode(os.urandom(16)).decode()
        path = u.path + ("?" + u.query if u.query else "")
        req = ("GET %s HTTP/1.1\r\nHost: %s:%d\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
               "Sec-WebSocket-Key: %s\r\nSec-WebSocket-Version: 13\r\n\r\n" % (path, u.hostname, u.port or 80, key))
        self.sock.sendall(req.encode())
        head = b""
        while b"\r\n\r\n" not in head:
            b = self.sock.recv(4096)
            if not b:
                raise ConnectionError("WebSocket handshake: connection closed")
            head += b
        head, self.buf = head.split(b"\r\n\r\n", 1)
        if not head.startswith(b"HTTP/1.1 101"):
            raise ConnectionError("WebSocket handshake refused: %s" % head.split(b"\r\n")[0].decode("latin-1"))

    def send(self, text):
        data = text.encode("utf-8")
        n = len(data)
        hdr = bytearray([0x81])
        if n < 126:
            hdr.append(0x80 | n)
        elif n < 65536:
            hdr.append(0x80 | 126)
            hdr += struct.pack(">H", n)
        else:
            hdr.append(0x80 | 127)
            hdr += struct.pack(">Q", n)
        mask = os.urandom(4)
        m = np.frombuffer(mask * (n // 4 + 1), dtype=np.uint8)[:n]
        payload = (np.frombuffer(data, dtype=np.uint8) ^ m).tobytes()
        self.sock.sendall(bytes(hdr) + mask + payload)

    def _read(self, n):
        while len(self.buf) < n:
            b = self.sock.recv(1 << 20)
            if not b:
                raise ConnectionError("WebSocket closed")
            self.buf += b
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def recv(self):
        parts = []
        while True:
            b0, b1 = self._read(2)
            op, fin = b0 & 0x0F, b0 & 0x80
            n = b1 & 0x7F
            if n == 126:
                n = struct.unpack(">H", self._read(2))[0]
            elif n == 127:
                n = struct.unpack(">Q", self._read(8))[0]
            mask = self._read(4) if b1 & 0x80 else None
            data = self._read(n)
            if mask:
                data = (np.frombuffer(data, dtype=np.uint8) ^ np.frombuffer(mask * (n // 4 + 1), dtype=np.uint8)[:n]).tobytes()
            if op == 0x8:
                raise ConnectionError("WebSocket closed by the browser")
            if op == 0x9:                                   # ping -> pong (masked, as a client must)
                mk = os.urandom(4)
                pl = bytes(x ^ mk[i % 4] for i, x in enumerate(data[:125]))
                self.sock.sendall(bytes([0x8A, 0x80 | len(pl)]) + mk + pl)
                continue
            if op == 0xA:
                continue
            parts.append(data)
            if fin:
                return b"".join(parts).decode("utf-8")

    def close(self):
        try:
            self.sock.close()
        except OSError:
            pass


class Cdp:
    """Chrome DevTools Protocol over the WebSocket of one page target."""

    def __init__(self, ws_url):
        self.ws = WebSocket(ws_url)
        self.n = 0
        self.events = []

    def call(self, method, timeout=60, **params):
        self.n += 1
        my = self.n
        self.ws.send(json.dumps({"id": my, "method": method, "params": params}))
        t0 = time.time()
        while True:
            m = json.loads(self.ws.recv())
            if m.get("id") == my:
                if "error" in m:
                    raise RuntimeError("%s: %s" % (method, m["error"].get("message")))
                return m.get("result", {})
            if "method" in m:
                self.events.append(m)
                del self.events[:-200]
            if time.time() - t0 > timeout:
                raise TimeoutError(method)

    def js(self, expr):
        r = self.call("Runtime.evaluate", expression=expr, returnByValue=True, awaitPromise=True)
        if "exceptionDetails" in r:
            raise RuntimeError("page script error: %s" % r["exceptionDetails"].get("text"))
        return r.get("result", {}).get("value")


# ============================================================================================ browser
def find_edge(given):
    for p in ([given] if given else []) + EDGE_PATHS:
        if p and os.path.isfile(p):
            return p
    return None


def start_edge(exe, profile, width, height):
    args = [exe, "--headless=new", "--remote-debugging-port=0", "--remote-debugging-address=127.0.0.1",
            "--user-data-dir=" + profile, "--no-first-run", "--no-default-browser-check", "--disable-extensions",
            "--disable-sync", "--disable-gpu", "--disable-background-networking", "--disable-component-update", "--disable-default-apps",
            "--disable-domain-reliability", "--disable-client-side-phishing-detection", "--no-pings",
            "--metrics-recording-only", "--disable-breakpad", "--mute-audio", "--hide-scrollbars", "--lang=en-US",
            "--disable-lcd-text",                 # grey edges on the letters, not coloured ones: fewer colours in the GIF
            # nothing outside this machine: a dead proxy for every remote address, and no name resolution
            "--proxy-server=http://127.0.0.1:9", "--host-resolver-rules=MAP * ~NOTFOUND , EXCLUDE 127.0.0.1, EXCLUDE localhost",
            "--force-device-scale-factor=1", "--window-size=%d,%d" % (width, height), "about:blank"]
    flags = 0x08000000 if os.name == "nt" else 0          # CREATE_NO_WINDOW
    p = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         creationflags=flags)
    port_file = os.path.join(profile, "DevToolsActivePort")
    t0 = time.time()
    while time.time() - t0 < 30:
        if p.poll() is not None:
            raise RuntimeError("Edge exited at once (code %s)" % p.returncode)
        try:
            with open(port_file, encoding="ascii") as f:
                port = int(f.readline().strip())
            return p, port
        except (OSError, ValueError):
            time.sleep(0.1)
    p.kill()
    raise RuntimeError("Edge did not open its DevTools port within 30 s")


def http_json(port, path, method="GET"):
    rq = urllib.request.Request("http://127.0.0.1:%d%s" % (port, path), method=method)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(rq, timeout=10) as r:
        return json.loads(r.read().decode("utf-8"))


# ============================================================================================ PNG decoding
def png_decode(data):
    """8-bit RGB / RGBA, non-interlaced PNG (what Page.captureScreenshot returns) -> HxWx3 uint8."""
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG")
    i, idat, w = 8, [], 0
    while i < len(data):
        n, typ = struct.unpack(">I4s", data[i:i + 8])
        body = data[i + 8:i + 8 + n]
        if typ == b"IHDR":
            w, h, depth, ctype, _, _, inter = struct.unpack(">IIBBBBB", body)
            if depth != 8 or ctype not in (2, 6) or inter:
                raise ValueError("unsupported PNG (depth %d, colour type %d, interlace %d)" % (depth, ctype, inter))
            bpp = 3 if ctype == 2 else 4
        elif typ == b"IDAT":
            idat.append(body)
        elif typ == b"IEND":
            break
        i += 12 + n
    raw = np.frombuffer(zlib.decompress(b"".join(idat)), dtype=np.uint8).reshape(h, 1 + w * bpp)
    filt, rows = raw[:, 0], raw[:, 1:]
    out = np.zeros((h, w * bpp), dtype=np.uint8)
    prev = np.zeros(w * bpp, dtype=np.uint8)
    for y in range(h):
        f, r = filt[y], rows[y]
        if f == 0:
            cur = r.copy()
        elif f == 1:      # Sub: a running sum per channel
            cur = np.cumsum(r.reshape(w, bpp), axis=0, dtype=np.uint8).reshape(-1)
        elif f == 2:      # Up
            cur = r + prev
        elif f == 3:      # Average: sequential
            cur = _avg_row(r, prev, bpp)
        elif f == 4:      # Paeth: sequential
            cur = _paeth_row(r, prev, bpp)
        else:
            raise ValueError("bad PNG filter %d" % f)
        out[y] = cur
        prev = cur
    img = out.reshape(h, w, bpp)
    return np.ascontiguousarray(img[:, :, :3])


def _avg_row(r, prev, bpp):
    r, p = r.tolist(), prev.tolist()
    cur = [0] * len(r)
    for i in range(len(r)):
        a = cur[i - bpp] if i >= bpp else 0
        cur[i] = (r[i] + ((a + p[i]) >> 1)) & 255
    return np.array(cur, dtype=np.uint8)


def _paeth_row(r, prev, bpp):
    r, p = r.tolist(), prev.tolist()
    cur = [0] * len(r)
    for i in range(len(r)):
        if i >= bpp:
            a, c = cur[i - bpp], p[i - bpp]
        else:
            a = c = 0
        b = p[i]
        pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
        pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
        cur[i] = (r[i] + pr) & 255
    return np.array(cur, dtype=np.uint8)


# ============================================================================================ GIF encoding
TRANSPARENT = 255


def pack24(img):
    a = img.astype(np.uint32)
    return (a[..., 0] << 16) | (a[..., 1] << 8) | a[..., 2]


def unpack24(k):
    return np.stack([(k >> 16) & 255, (k >> 8) & 255, k & 255], axis=-1).astype(np.int32)


def build_palette(frames, ncolors):
    """The colours of the pages themselves, most frequent first (flat surfaces keep their exact colour), leaving out
    one that is almost the same as a colour already taken; the tolerance grows until the rest fits."""
    keys, counts = [], []
    step = max(1, len(frames) // 24)
    for f in frames[::step] + [frames[-1]]:
        k, c = np.unique(pack24(f), return_counts=True)
        keys.append(k)
        counts.append(c)
    k, inv = np.unique(np.concatenate(keys), return_inverse=True)
    n = np.bincount(inv, weights=np.concatenate(counts))
    order = np.argsort(-n, kind="stable")
    col = unpack24(k[order])
    if len(col) <= ncolors:
        return col.astype(np.uint8)
    exact = min(48, ncolors)                                  # the surfaces, lines and text colours: never merged
    for tol in range(2, 256):
        taken = np.zeros((ncolors, 3), dtype=np.int32)
        taken[:exact] = col[:exact]
        m = exact
        for c in col[exact:]:
            if ((taken[:m] - c) ** 2).sum(axis=1).min() <= tol * tol:
                continue
            if m == ncolors:
                break
            taken[m] = c
            m += 1
        else:
            return taken[:m].astype(np.uint8)
    return taken[:m].astype(np.uint8)


def to_indices(img, pal):
    """every pixel -> the nearest palette entry (no dithering: flat surfaces stay flat)"""
    k, inv = np.unique(pack24(img), return_inverse=True)
    col, p = unpack24(k), pal.astype(np.int32)
    near = np.empty(len(k), dtype=np.uint8)
    for s in range(0, len(k), 4096):
        near[s:s + 4096] = ((col[s:s + 4096, None, :] - p[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)
    return near[inv].reshape(img.shape[:2])


def lzw_encode(idx, min_size=8):
    """GIF LZW of a bytes object of colour indices -> code stream bytes (not yet in sub-blocks)."""
    clear, eoi = 1 << min_size, (1 << min_size) + 1
    out = bytearray()
    acc = nbits = 0
    size = min_size + 1
    nxt = eoi + 1
    table = {}

    def emit(code):
        nonlocal acc, nbits
        acc |= code << nbits
        nbits += size
        while nbits >= 8:
            out.append(acc & 255)
            acc >>= 8
            nbits -= 8

    emit(clear)
    if not idx:
        emit(eoi)
        if nbits:
            out.append(acc & 255)
        return bytes(out)
    it = iter(idx)
    prefix = next(it)
    get = table.get
    for b in it:
        k = (prefix << 8) | b
        c = get(k)
        if c is not None:
            prefix = c
            continue
        emit(prefix)
        if nxt < 4096:
            table[k] = nxt
            nxt += 1
            if nxt > (1 << size) and size < 12:
                size += 1
        else:
            emit(clear)
            table.clear()
            get = table.get
            size = min_size + 1
            nxt = eoi + 1
        prefix = b
    emit(prefix)
    emit(eoi)
    if nbits:
        out.append(acc & 255)
    return bytes(out)


def sub_blocks(data):
    out = bytearray()
    for i in range(0, len(data), 255):
        c = data[i:i + 255]
        out.append(len(c))
        out += c
    out.append(0)
    return bytes(out)


def write_gif(path, frames, delays_cs, ncolors=255):
    """frames: list of HxWx3 uint8 (same size); delays_cs: display time of each frame in 1/100 s."""
    h, w = frames[0].shape[:2]
    pal = build_palette(frames, min(ncolors, 255))
    gpal = np.zeros((256, 3), dtype=np.uint8)
    gpal[:len(pal)] = pal
    out = bytearray(b"GIF89a")
    out += struct.pack("<HHBBB", w, h, 0xF7, 0, 0)            # global colour table of 256 entries
    out += gpal.tobytes()
    out += b"\x21\xFF\x0BNETSCAPE2.0\x03\x01\x00\x00\x00"      # loop forever
    prev = None
    written = 0
    for f, d in zip(frames, delays_cs):
        ind = to_indices(f, pal)
        if prev is None:
            x0, y0, x1, y1 = 0, 0, w, h
            sub = ind
        else:
            ch = ind != prev
            ys, xs = np.nonzero(ch.any(axis=1))[0], np.nonzero(ch.any(axis=0))[0]
            if not len(ys):                                   # nothing changed: lengthen the previous frame instead
                _add_delay(out, d)
                continue
            y0, y1, x0, x1 = ys[0], ys[-1] + 1, xs[0], xs[-1] + 1
            sub = np.where(ch[y0:y1, x0:x1], ind[y0:y1, x0:x1], TRANSPARENT).astype(np.uint8)
        # graphic control: disposal 1 (keep), transparent index on frames after the first
        packed = (1 << 2) | (1 if prev is not None else 0)
        out += struct.pack("<BBBBHBB", 0x21, 0xF9, 4, packed, max(2, min(65535, int(d))), TRANSPARENT, 0)
        out += struct.pack("<BHHHHB", 0x2C, int(x0), int(y0), int(x1 - x0), int(y1 - y0), 0)
        out.append(8)
        out += sub_blocks(lzw_encode(np.ascontiguousarray(sub).tobytes()))
        prev = ind
        written += 1
    out.append(0x3B)
    with open(path, "wb") as fh:
        fh.write(out)
    return len(out), written


def _add_delay(out, d):
    # the last graphic control extension: 21 F9 04 packed delay(2) transparent 00
    i = out.rfind(b"\x21\xF9\x04")
    if i >= 0:
        old = struct.unpack("<H", out[i + 4:i + 6])[0]
        out[i + 4:i + 6] = struct.pack("<H", min(65535, old + int(d)))


# ============================================================================================ recording
# What the recorder reads in the page (web/chat.html of 1.5.0): the state dot, the Stop button of a running answer, the
# figures behind the word beside Send ("Ready") and the line under the answer.
READY = "document.getElementById('h-dot').classList.contains('ok') && !!document.querySelector('.empty-state')"
RUNNING = "getComputedStyle(document.getElementById('btn-stop')).display !== 'none'"
SETTLED = "document.getElementById('t-tps').textContent.includes('last answer')"
FIGURES = """(() => { const t = id => document.getElementById(id).textContent.trim();
  const last = s => { const l = document.querySelectorAll(s); return l.length ? l[l.length - 1].textContent.trim() : ''; };
  return { speed: t('t-tps'), vram: t('t-vram'), ram: t('t-ram'), tiers: t('t-tiers'),
           thinking: last('.msg-wrap.assistant details.reason summary'),
           under_the_answer: last('.msg-wrap.assistant .took'), figures_of_the_answer: last('.msg-wrap.assistant .msg-foot > span:first-child'), status: t('comp-status'),
           drawn_formulas: document.querySelectorAll('.msg-wrap.assistant math').length, note: last('.msg-note'),
           wider_than_the_window: document.documentElement.scrollWidth > window.innerWidth }; })()"""


def page_settings(a):
    """the page's own settings, as its Settings panel would save them; the rest keeps its default"""
    s = {"cs_effort": a.effort, "cs_theme": a.theme, "nc.lang": "en"}
    if a.max_tokens:
        s["cs_maxt"] = str(a.max_tokens)
        s["nc.maxt.own"] = "1"
    if a.reasoning_pane != "page":
        s["nc.rpane"] = "1" if a.reasoning_pane == "open" else "0"
    return s


def record(a):
    edge = find_edge(a.edge)
    if not edge:
        sys.exit("record: Microsoft Edge was not found (give its path with --edge).")
    own_profile = not a.profile_dir
    profile = a.profile_dir or tempfile.mkdtemp(prefix="chonkstream-demo-")
    if not own_profile:
        if os.path.exists(profile) and os.listdir(profile):
            sys.exit("record: --profile-dir must be a new or empty folder (a fresh browser profile).")
        os.makedirs(profile, exist_ok=True)
    say("starting headless Edge (fresh profile, DevTools on 127.0.0.1, no remote address reachable)")
    try:
        proc, port = start_edge(edge, profile, a.width, a.height)
    except BaseException:
        # Edge did not come up: still remove the scratch profile before giving up
        time.sleep(1.0)
        shutil.rmtree(profile, ignore_errors=True)
        raise
    shots = []          # (time, png bytes)
    cdp = None
    outcome = "?"
    try:
        target = http_json(port, "/json/new?about:blank", "PUT")
        cdp = Cdp(target["webSocketDebuggerUrl"])
        cdp.call("Page.enable")
        cdp.call("Runtime.enable")
        cdp.call("Emulation.setDeviceMetricsOverride", width=a.width, height=a.height, deviceScaleFactor=1, mobile=False)
        cdp.call("Emulation.setEmulatedMedia", features=[{"name": "prefers-color-scheme", "value": a.theme},
                                                         {"name": "prefers-reduced-motion", "value": "no-preference"}])
        cdp.call("Page.navigate", url=a.url)
        wait_js(cdp, "document.readyState === 'complete' && !!document.getElementById('input')", 20, "the page did not load")
        cdp.js("localStorage.clear(); for (const [k, v] of Object.entries(%s)) localStorage.setItem(k, v); true"
               % json.dumps(page_settings(a)))
        cdp.call("Page.reload", ignoreCache=True)
        wait_js(cdp, "document.readyState === 'complete' && !!document.getElementById('input')", 20, "the page did not reload")
        say("page loaded: %s; waiting for the engine to be ready" % a.url)
        wait_js(cdp, READY, a.ready_timeout, "the page does not report a ready engine with an empty chat (status: {status})")
        time.sleep(1.0)                                       # the lists and buttons of the start are drawn
        cdp.js("document.getElementById('input').focus(); true")
        period = 1.0 / a.fps
        t_start = time.time()

        def shot():
            r = cdp.call("Page.captureScreenshot", format="png", optimizeForSpeed=True, captureBeyondViewport=False)
            shots.append((time.time(), base64.b64decode(r["data"])))

        def pace():
            # the next frame at its own time on one clock: a slow capture does not shift the ones after it
            nonlocal due
            due = max(due + period, time.time() - period)
            time.sleep(max(0, due - time.time()))

        due = time.time()
        # a still moment on the empty page, then the prompt typed at a human pace
        shot()
        time.sleep(0.7)
        due = time.time()
        per_frame = max(1, int(round(a.type_cps * period)))
        text = a.prompt
        for i in range(0, len(text), per_frame):
            cdp.call("Input.insertText", text=text[i:i + per_frame])
            shot()
            pace()
        cdp.js("document.getElementById('input').dispatchEvent(new Event('input')); true")
        shot()
        time.sleep(0.4)
        for typ in ("keyDown", "keyUp"):
            cdp.call("Input.dispatchKeyEvent", type=typ, key="Enter", code="Enter", windowsVirtualKeyCode=13,
                     nativeVirtualKeyCode=13, **({"text": "\r"} if typ == "keyDown" else {}))
        t_send = time.time()
        say("prompt sent (%d characters); capturing at %.1f frames/s" % (len(text), a.fps))
        started = False
        ended = 0.0
        due = time.time()
        while True:
            shot()
            now = time.time()
            if cdp.js(RUNNING):
                started, ended = True, 0.0
            elif started or now - t_send > 10:
                ended = ended or now
                outcome = "answer complete" if started else "the page never started an answer"
                # the page has the speed of the whole answer at the page's next look at the engine
                if not started or (now - ended > 0.5 and cdp.js(SETTLED)) or now - ended > 5:
                    break
            if not ended and now - t_send > a.max_seconds:
                cdp.call("Input.dispatchKeyEvent", type="keyDown", key="Escape", code="Escape", windowsVirtualKeyCode=27)
                cdp.call("Input.dispatchKeyEvent", type="keyUp", key="Escape", code="Escape", windowsVirtualKeyCode=27)
                outcome = "stopped after --max-seconds %g (Esc pressed: the engine stopped generating)" % a.max_seconds
                time.sleep(0.8)
                shot()
                break
            pace()
        time.sleep(0.2)
        shot()
        say("%s; %d frames in %.1f s" % (outcome, len(shots), shots[-1][0] - t_start))
        say("figures on the page: " + json.dumps(cdp.js(FIGURES), ensure_ascii=True))
        bad = [e for e in cdp.events if e["method"] == "Runtime.exceptionThrown" or
               (e["method"] == "Runtime.consoleAPICalled" and e["params"].get("type") == "error")]
        say("errors in the page's console: %d" % len(bad))
        if a.png:
            with open(a.png, "wb") as fh:
                fh.write(base64.b64decode(cdp.call("Page.captureScreenshot", format="png", captureBeyondViewport=False)["data"]))
            say("wrote %s (the finished page)" % a.png)
        try:
            cdp.call("Browser.close", timeout=5)
        except Exception:
            pass
    finally:
        if cdp:
            cdp.ws.close()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
        say("Edge stopped (exit code %s)" % proc.returncode)
        for _ in range(20):
            try:
                shutil.rmtree(profile)
                break
            except OSError:
                time.sleep(0.5)
        say("temporary profile %s" % ("deleted" if not os.path.exists(profile) else "could not be deleted: " + profile))
    return shots, outcome


def wait_js(cdp, expr, timeout, msg):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if cdp.js(expr):
                return
        except RuntimeError:
            pass
        time.sleep(0.25)
    status = ""
    try:
        status = cdp.js("(document.getElementById('comp-status')||{}).textContent || ''")
    except Exception:
        pass
    raise RuntimeError(msg.replace("{status}", status or "?"))


def save_frames(shots, folder):
    os.makedirs(folder, exist_ok=True)
    for i, (_, png) in enumerate(shots):
        with open(os.path.join(folder, "%04d.png" % i), "wb") as fh:
            fh.write(png)
    with open(os.path.join(folder, "times.json"), "w", encoding="ascii") as fh:
        json.dump([round(t - shots[0][0], 4) for t, _ in shots], fh)
    say("kept %d frames in %s" % (len(shots), folder))


def load_frames(folder):
    with open(os.path.join(folder, "times.json"), encoding="ascii") as fh:
        times = json.load(fh)
    shots = []
    for i, t in enumerate(times):
        with open(os.path.join(folder, "%04d.png" % i), "rb") as fh:
            shots.append((t, fh.read()))
    return shots


def encode(shots, a):
    t0 = time.time()
    frames = [png_decode(p) for _, p in shots]
    if a.scale != 1.0:
        frames = [downscale(f, a.scale) for f in frames]
    times = [t for t, _ in shots]
    ends = [int(round((t - times[0]) * 100)) for t in times]                   # rounded on one clock: no drift
    delays = [max(2, ends[i + 1] - ends[i]) for i in range(len(ends) - 1)] + [int(a.hold * 100)]
    size, written = write_gif(a.out, frames, delays, a.colors)
    h, w = frames[0].shape[:2]
    dur = sum(delays) / 100.0
    say("wrote %s: %d x %d, %d frames (%d stored), %.1f s with the last one held %.1f s, %.1f frames/s before it, "
        "%.2f MB (encoded in %.1f s)" % (a.out, w, h, len(frames), written, dur, a.hold,
                                         (len(frames) - 1) / max(0.01, dur - a.hold), size / 1e6, time.time() - t0))
    if size > 3e6:
        say("note: above 3 MB; lower --fps, --colors or --scale, or use a shorter answer")
    return size, dur, written


def downscale(f, s):
    h, w = f.shape[:2]
    nh, nw = int(h * s), int(w * s)
    ys = (np.arange(nh) / s).astype(int)
    xs = (np.arange(nw) / s).astype(int)
    return f[ys][:, xs]


def main():
    ap = argparse.ArgumentParser(description="Record the ChonkStream chat page answering a prompt, as an animated GIF.")
    ap.add_argument("--url", default="", help="address of the chat page, e.g. http://127.0.0.1:8080/ (127.0.0.1 only)")
    ap.add_argument("--prompt", default="", help="the message typed into the page")
    ap.add_argument("--out", required=True, help="the GIF file to write")
    ap.add_argument("--width", type=int, default=1180, help="page width in pixels (default 1180)")
    ap.add_argument("--height", type=int, default=750, help="page height in pixels (default 750)")
    ap.add_argument("--fps", type=float, default=12.0, help="frames captured per second (default 12)")
    ap.add_argument("--colors", type=int, default=255, help="palette size, at most 255 (default 255)")
    ap.add_argument("--scale", type=float, default=1.0, help="shrink the frames (e.g. 0.8); text gets less legible")
    ap.add_argument("--theme", choices=("light", "dark"), default="light")
    ap.add_argument("--effort", choices=("low", "high", "max"), default="low", help="the page's Effort setting (default low)")
    ap.add_argument("--reasoning-pane", choices=("page", "open", "closed"), default="page",
                    help="the pane with the reasoning beside the chat (default: as the page opens, closed)")
    ap.add_argument("--max-tokens", type=int, default=0, help="the page's setting Longest answer (default: none, the server's own limit)")
    ap.add_argument("--max-seconds", type=float, default=60, help="stop the answer (Esc) and the recording after this (default 60)")
    ap.add_argument("--type-cps", type=float, default=45, help="typing speed in characters per second (default 45)")
    ap.add_argument("--hold", type=float, default=3.0, help="how long the last frame stays (default 3 s)")
    ap.add_argument("--ready-timeout", type=float, default=120, help="seconds to wait for a ready engine (default 120)")
    ap.add_argument("--edge", default="", help="path of msedge.exe (default: the standard install)")
    ap.add_argument("--profile-dir", default="", help="new or empty folder for the temporary browser profile (default: a temp folder)")
    ap.add_argument("--png", default="", help="also write the finished page as this PNG file")
    ap.add_argument("--frames", default="", metavar="DIR", help="keep the captured frames in DIR and write no GIF yet")
    ap.add_argument("--encode-only", default="", metavar="DIR", help="record nothing: write the GIF from the frames in DIR")
    a = ap.parse_args()
    if not 0 < a.colors <= 255 or not 0.5 <= a.fps <= 15 or not 0.25 <= a.scale <= 1:
        sys.exit("record: --colors 1..255, --fps 0.5..15, --scale 0.25..1")
    if a.encode_only:
        encode(load_frames(a.encode_only), a)
        return
    if not a.url or not a.prompt:
        sys.exit("record: --url and --prompt are needed")
    host = urllib.parse.urlsplit(a.url).hostname
    if host not in ("127.0.0.1", "localhost"):
        sys.exit("record: the page must be on this machine (127.0.0.1)")
    shots, outcome = record(a)
    if len(shots) < 2:
        sys.exit("record: no frames captured")
    if a.frames:
        save_frames(shots, a.frames)
    else:
        encode(shots, a)
    say("done (%s)" % outcome)


if __name__ == "__main__":
    main()
