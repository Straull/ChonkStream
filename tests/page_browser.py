"""page_browser.py - runs the real chat page for the page tests: web/chat.html served by web/dev/mock_server.py on 127.0.0.1, in a
headless Edge or Chrome with a new, empty profile. Speaks the DevTools protocol over a socket. Python standard library only.
Every host name is made unresolvable in the browser, so nothing is sent anywhere."""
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
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def find_browser():
    for v in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"):
        for p in (r"Microsoft\Edge\Application\msedge.exe", r"Google\Chrome\Application\chrome.exe"):
            exe = os.path.join(os.environ.get(v, ""), p)
            if os.path.isfile(exe):
                return exe
    return None


class WebSocket:
    def __init__(self, url):
        host, path = url[5:].split("/", 1)
        name, port = host.split(":")
        self.s = socket.create_connection((name, int(port)), timeout=60)
        key = base64.b64encode(os.urandom(16)).decode()
        self.s.sendall(("GET /%s HTTP/1.1\r\nHost: %s\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: %s\r\nSec-WebSocket-Version: 13\r\n\r\n"
                        % (path, host, key)).encode())
        self.b = b""
        while b"\r\n\r\n" not in self.b:
            self.b += self.s.recv(4096)
        head, self.b = self.b.split(b"\r\n\r\n", 1)
        if b" 101 " not in head.split(b"\r\n", 1)[0]:
            raise RuntimeError("no DevTools connection")

    def send(self, text):
        d = text.encode()
        n, m = len(d), os.urandom(4)
        h = b"\x81" + (bytes([0x80 | n]) if n < 126 else b"\xfe" + struct.pack(">H", n) if n < 65536 else b"\xff" + struct.pack(">Q", n))
        mk = (m * (n // 4 + 1))[:n]
        self.s.sendall(h + m + (int.from_bytes(d, "big") ^ int.from_bytes(mk, "big")).to_bytes(n, "big"))

    def take(self, n):
        while len(self.b) < n:
            c = self.s.recv(1 << 20)
            if not c:
                raise EOFError
            self.b += c
        r, self.b = self.b[:n], self.b[n:]
        return r

    def recv(self):
        out = b""
        while True:
            a, c = self.take(2)
            n = c & 127
            if n == 126:
                n = struct.unpack(">H", self.take(2))[0]
            elif n == 127:
                n = struct.unpack(">Q", self.take(8))[0]
            d = self.take(n)
            if a & 15 in (0, 1, 2):
                out += d
                if a & 128:
                    return out.decode("utf-8", "replace")
            elif a & 15 == 8:
                raise EOFError


class Page:
    """The stand-in server, the browser and the open page. close() ends all three and deletes the profile."""

    def __init__(self, exe, scratch=None, width=1400, height=900, tps=120, setup="", args=(), name="127.0.0.1", page=None):
        # setup: Python lines run in the process of the stand-in server before it starts (m is the module)
        # args: more options of it. name: the host name of the address, for a page that thinks it is on another computer
        # page: (url, process) of a server that runs already, in place of the stand-in one
        self.work = tempfile.mkdtemp(prefix="nc_page_", dir=scratch)
        self.srv = self.p = None
        self.id, self.log, self.dialogs, self.requests = 0, [], [], []
        with socket.socket() as k:
            k.bind(("127.0.0.1", 0))
            port = k.getsockname()[1]
        self.url = "http://%s:%d/" % (name, port)
        code = "import sys; sys.dont_write_bytecode = True; sys.path.insert(0, sys.argv.pop(1)); import mock_server as m\n" + setup + "\nm.main()"
        if page:
            self.url, self.srv = page
        else:
            self.srv = subprocess.Popen([sys.executable, "-c", code, os.path.join(ROOT, "web", "dev"), "--port", str(port), "--tps", str(tps),
                                         "--page", os.path.join(ROOT, "web", "chat.html")] + list(args), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        profile = os.path.join(self.work, "profile")
        self.p = subprocess.Popen([exe, "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check", "--disable-background-networking",
                                   "--disable-component-update", "--disable-sync", "--disable-extensions", "--lang=en-US", "--accept-lang=en-US",
                                   "--host-resolver-rules=" + ("" if name == "127.0.0.1" else "MAP %s 127.0.0.1, " % name) + "MAP * ~NOTFOUND, EXCLUDE 127.0.0.1", "--remote-debugging-port=0",
                                   "--window-size=%d,%d" % (width, height), "--user-data-dir=" + profile, "about:blank"],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        tabs = []
        for _ in range(150):
            time.sleep(0.2)
            try:
                with open(os.path.join(profile, "DevToolsActivePort")) as f:
                    dev = f.read().split()[0]
                tabs = [t for t in json.load(op.open("http://127.0.0.1:%s/json" % dev)) if t["type"] == "page"]
            except (OSError, ValueError, IndexError):
                continue
            if tabs:
                break
        self.ws = WebSocket(tabs[0]["webSocketDebuggerUrl"])
        for m in ("Page.enable", "Runtime.enable", "Log.enable", "Network.enable", "DOM.enable"):
            self.cmd(m)
        self.size(width, height)

    def open(self, ready="state.booted && state.ready && state.activeConv"):      # the last thing of the start is to open a chat
        self.cmd("Page.navigate", url=self.url)
        if not self.wait("typeof state !== 'undefined' && " + ready, 40):
            raise RuntimeError("the page did not start: " + str(self.log))

    def size(self, w, h, scale=1):
        self.cmd("Emulation.setDeviceMetricsOverride", width=w, height=h, deviceScaleFactor=scale, mobile=False)

    def dark(self, on):
        self.cmd("Emulation.setEmulatedMedia", features=[{"name": "prefers-color-scheme", "value": "dark" if on else "light"}])

    def cmd(self, method, **params):
        self.id += 1
        i = self.id
        self.ws.send(json.dumps({"id": i, "method": method, "params": params}))
        end = time.time() + 120
        while True:
            if time.time() > end:
                raise RuntimeError("no answer in 120 s: " + method + " " + str(params.get("expression", ""))[:300])
            j = json.loads(self.ws.recv())
            if j.get("id") == i:
                if "error" in j:
                    raise RuntimeError(method + ": " + json.dumps(j["error"]))
                return j.get("result", {})
            self.event(j.get("method"), j.get("params", {}))

    def event(self, m, p):
        if m == "Runtime.exceptionThrown":
            self.log.append("EXCEPTION " + json.dumps(p["exceptionDetails"])[:600])
        elif m == "Runtime.consoleAPICalled" and p["type"] in ("error", "warning"):
            self.log.append("console." + p["type"] + " " + json.dumps(p["args"])[:400])
        elif m == "Log.entryAdded" and p["entry"]["level"] in ("error", "warning"):
            self.log.append("log " + p["entry"]["text"][:300] + " " + p["entry"].get("url", ""))
        elif m == "Network.requestWillBeSent":
            self.requests.append(p["request"]["url"])
        elif m == "Page.javascriptDialogOpening":
            self.dialogs.append(p["message"])
            self.id += 1
            self.ws.send(json.dumps({"id": self.id, "method": "Page.handleJavaScriptDialog", "params": {"accept": True}}))

    def outside(self):
        """addresses the page asked for that are not its own server"""
        return [u for u in self.requests if not u.startswith((self.url, "data:", "blob:", "about:"))]

    def errors(self):
        return [x for x in self.log if "favicon" not in x]

    def js(self, expr):
        r = self.cmd("Runtime.evaluate", expression=expr, awaitPromise=True, returnByValue=True, userGesture=True)
        if "exceptionDetails" in r:
            raise RuntimeError(json.dumps(r["exceptionDetails"])[:900])
        return r["result"].get("value")

    def wait(self, expr, timeout=60):
        end = time.time() + timeout
        while time.time() < end:
            v = self.js(expr)
            if v:
                return v
            time.sleep(0.1)
        return None

    def key(self, key, code, vk, text=None):
        for t in ("keyDown", "keyUp"):
            self.cmd("Input.dispatchKeyEvent", type=t, key=key, code=code, windowsVirtualKeyCode=vk, **({"text": text} if text and t == "keyDown" else {}))

    def pick(self, selector, paths):
        """files chosen in a file field"""
        root = self.cmd("DOM.getDocument")["root"]["nodeId"]
        node = self.cmd("DOM.querySelector", nodeId=root, selector=selector)["nodeId"]
        self.cmd("DOM.setFileInputFiles", nodeId=node, files=paths)

    def shot(self, path):
        with open(path, "wb") as f:
            f.write(base64.b64decode(self.cmd("Page.captureScreenshot", format="jpeg", quality=80)["data"]))

    def close(self):
        try:
            self.cmd("Browser.close")
        except (OSError, EOFError, RuntimeError, AttributeError):
            pass
        for q in (self.p, self.srv):
            if q:
                try:
                    q.wait(0.1 if q is self.srv else 10)
                except subprocess.TimeoutExpired:
                    subprocess.run(["taskkill", "/F", "/T", "/PID", str(q.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    q.wait(10)
        time.sleep(0.3)
        shutil.rmtree(self.work, ignore_errors=True)
