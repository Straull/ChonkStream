#!/usr/bin/env python3
"""relay.py - ChonkStream: serves web/chat.html and forwards the API to a local `nc serve` (nc.exe is the ChonkStream
engine; Python standard library only).

Why it exists: the engine's server has no route for a static file and sends no CORS headers, so a page opened from
disk cannot call it. This relay serves the chat page and forwards every other request to the engine, on the same
origin. start.ps1 runs it for you; you only need it by hand if you start the engine yourself:

    nc.exe serve --port 8081 ...                       (the engine, on an internal port)
    python web\\relay.py --port 8080 --engine-port 8081
    then open http://127.0.0.1:8080/

What it does:
  GET /  (and /index.html)  -> web/chat.html (read at every request)
  GET /health               -> the engine's /health; while the engine is not answering yet:
                               503 {"status":"loading", "detail": ...} if the engine process is alive (--engine-pid),
                               503 {"status":"down"} otherwise
  anything else             -> forwarded to http://127.0.0.1:<engine-port> unchanged (streaming included).
                               When the browser goes away (Stop button, tab closed) the connection to the engine
                               is closed at once, which cancels the generation. Bodies are passed on byte for byte:
                               extra fields of the engine (e.g. the "engine" statistics) reach the page as sent.
It listens on 127.0.0.1 only, refuses requests whose Host header is not local, that come from a page of another origin, or that a
proxy or a tunnel passed on for another computer (as the engine does), adds no CORS header, and never writes a file. It is not a way
to open the engine to other computers: that is --allow-remote of the engine itself, with a key (docs/SECURITY-MODEL.md). --quit-on-stdin: stops on "quit" or the end of standard input (used by start.ps1).
"""
import argparse
import http.client
import http.server
import ipaddress
import json
import os
import queue
import re
import select
import socket
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CSP = ("default-src 'none'; script-src 'nonce-%s'; style-src 'nonce-%s'; style-src-attr 'unsafe-inline'; "
       "img-src 'self' data: blob:; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
# response headers of the engine that are passed on to the browser
PASS_HEADERS = ("content-type", "cache-control", "retry-after", "www-authenticate", "allow", "x-accel-buffering")
# request headers of the browser that are passed on to the engine
FWD_HEADERS = ("content-type", "authorization", "accept", "x-nc-token")


def process_alive(pid):
    """True if the process exists and has not exited (Windows: OpenProcess + WaitForSingleObject)."""
    if not pid:
        return False
    if os.name == "nt":
        import ctypes
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x00100000 | 0x1000, False, int(pid))   # SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        try:
            return k32.WaitForSingleObject(h, 0) == 0x102              # WAIT_TIMEOUT: still running
        finally:
            k32.CloseHandle(h)
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


# Plain-words phase of the engine start-up, from the last lines of its log (start.ps1 writes it with --log).
PHASES = [
    (r"^serve: http", "ready"),
    (r"^warm-up token", "Preparing the GPU kernels"),
    (r"tiers: loading experts|^tiers: \d+ experts of", "Loading the experts into VRAM and RAM"),
    (r"^engine: loaded", "Loading the experts into VRAM and RAM"),
    (r"^\s*block\s+\d+|^engine: NVIDIA|^dense weights", "Loading the model's dense weights onto the GPU"),
]


def loading_detail(log_path):
    if not log_path:
        return ""
    try:
        with open(log_path, "rb") as f:
            f.seek(0, os.SEEK_END)
            n = f.tell()
            f.seek(max(0, n - 8192))
            tail = f.read().decode("utf-8", "replace")
    except OSError:
        return ""
    lines = [l for l in re.split(r"[\r\n]+", tail) if l.strip()]
    for line in reversed(lines):
        for pat, phase in PHASES:
            if re.search(pat, line):
                return phase
    return "Starting the engine"


def host_is_local(h):
    if h is None:
        return True          # HTTP/1.0 without Host
    m = re.fullmatch(r"(\[[0-9A-Fa-f:.]+\]|[^:\[\]]+)(:\d{1,5})?", h.strip())
    if not m:
        return False
    host = m.group(1).lower()
    return host in ("localhost", "127.0.0.1", "[::1]")


def foreign_origin(headers):
    """True for a request of a web page of another origin (as guard.cpp of the engine, which sees only this relay)."""
    host = headers.get("Host") or ""
    for o in headers.get_all("Origin") or []:
        if o.lower() not in ("http://" + host.lower(), "https://" + host.lower()):
            return True
    return any(s.lower() not in ("same-origin", "none") for s in headers.get_all("Sec-Fetch-Site") or [])


def passed_on(headers):
    """True when a header says that a proxy passed the request on for an address that is not of this computer (as remote.cpp of the
    engine, which would only see this relay)."""
    names = ("X-Forwarded-For", "X-Real-IP", "X-Client-IP", "X-Original-Forwarded-For", "True-Client-IP", "CF-Connecting-IP", "CF-Connecting-IPv6", "Fly-Client-IP", "X-Cluster-Client-IP")
    said = [a for n in names for v in headers.get_all(n) or [] for a in v.split(",")]
    said += [p.strip()[4:] for v in headers.get_all("Forwarded") or [] for p in re.split("[,;]", v) if p.strip().lower().startswith("for=")]
    for a in said:
        a = a.strip(' \t"')
        a = a[1:].split("]")[0] if a.startswith("[") else a.split(":")[0] if a.count(":") == 1 else a
        try:
            ip = ipaddress.ip_address(a)
            here = (getattr(ip, "ipv4_mapped", None) or ip).is_loopback
        except ValueError:
            here = a.lower() in ("", "localhost")
        if not here:
            return True
    return False


def engine_token(port, key):
    """The token of the /api/ routes, new at each start of the engine: it is in the page the engine itself serves. key: the
    Authorization header of the browser; an engine that was started with --allow-remote gives no token without it."""
    try:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
        c.request("GET", "/", headers={"Authorization": key} if key else {})
        m = re.search(rb'<meta name="nc-token" content="([0-9a-f]+)">', c.getresponse().read(8 << 20))
        c.close()
        return m.group(1) if m else b""
    except (OSError, http.client.HTTPException):
        return b""


class Relay(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False      # Windows: SO_REUSEADDR would let two servers share the port


class Handler(http.server.BaseHTTPRequestHandler):
    server_version = "nc-relay"
    protocol_version = "HTTP/1.0"    # one request per connection: the end of a stream is the close
    opts = None                      # set in main()

    def log_message(self, fmt, *args):
        if self.opts.verbose:
            sys.stderr.write("relay: %s %s\n" % (self.address_string(), fmt % args))

    # ---------------------------------------------------------------- helpers
    def _send(self, status, ctype, body, extra=()):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in extra:
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _error(self, status, msg, code, etype="server_error", extra=()):
        self._send(status, "application/json",
                   json.dumps({"error": {"message": msg, "type": etype, "param": None, "code": code}}), extra)

    def _client_gone(self):
        try:
            r, _, _ = select.select([self.connection], [], [], 0)
            if not r:
                return False
            return self.connection.recv(1, socket.MSG_PEEK) == b""
        except (OSError, ValueError):
            return True

    # ---------------------------------------------------------------- routes
    def _handle(self):
        if not host_is_local(self.headers.get("Host")):
            return self._error(403, "the Host header must name this machine (localhost)", None, "permission_error")
        if passed_on(self.headers):
            return self._error(403, "a proxy or a tunnel passed this request on for another computer, and this relay is for this computer only "
                                    "(docs/SECURITY-MODEL.md)", "not_open", "permission_error")
        path = self.path.split("?", 1)[0]
        is_page = path in ("/", "/index.html") and self.command in ("GET", "HEAD")
        if foreign_origin(self.headers) and not (is_page and not self.headers.get("Origin") and
                                                 self.headers.get("Sec-Fetch-Mode") == "navigate" and self.headers.get("Sec-Fetch-Dest") == "document"):
            return self._error(403, "requests from a web page of another origin are refused", "foreign_origin", "permission_error")
        if is_page:
            try:
                with open(self.opts.page, "rb") as f:
                    page = f.read()
            except OSError as e:
                return self._error(500, "cannot read the chat page %s: %s" % (self.opts.page, e.strerror), "no_page")
            nonce = os.urandom(16).hex()
            page = page.replace(b"__NC_NONCE__", nonce.encode()).replace(b"__NC_TOKEN__", engine_token(self.opts.engine_port, self.headers.get("Authorization")))
            return self._send(200, "text/html; charset=utf-8", page,
                              [("Content-Security-Policy", CSP % (nonce, nonce)), ("X-Content-Type-Options", "nosniff"),
                               ("X-Frame-Options", "DENY"), ("Referrer-Policy", "no-referrer")])
        self._forward(path)

    def _forward(self, path):
        body = b""
        if not self.path.startswith("/"):        # absolute-form or '*' targets: only origin-form is forwarded
            return self._error(400, "the request target must be a path", "bad_target", "invalid_request_error")
        if self.headers.get("Transfer-Encoding"):
            return self._error(411, "send the body with a Content-Length", "length_required", "invalid_request_error")
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = -1
        if n < 0:
            return self._error(400, "invalid Content-Length", "bad_length", "invalid_request_error")
        if n > 32 << 20:
            return self._error(413, "request body too large", "too_large", "invalid_request_error")
        if n:
            body = self.rfile.read(n)
        headers = {k: self.headers[k] for k in FWD_HEADERS if self.headers.get(k)}
        headers["Host"] = "127.0.0.1:%d" % self.opts.engine_port
        headers["Connection"] = "close"

        q = queue.Queue()
        conn = http.client.HTTPConnection("127.0.0.1", self.opts.engine_port, timeout=None)
        # Our own reference to the socket: http.client hands it over to the response object when the engine answers
        # "Connection: close", after which conn.sock is None. Shutting this socket down is what tells the engine that
        # the client left (it then cancels the generation), and it ends the upstream thread's blocking read.
        held = {}
        lock = threading.Lock()

        def upstream():
            try:
                conn.connect()
                with lock:
                    held["sock"] = conn.sock
                    if held.get("closed"):
                        raise ConnectionAbortedError("client gone before the request was sent")
                conn.request(self.command, self.path, body=body if (body or self.command == "POST") else None, headers=headers)
                resp = conn.getresponse()
                q.put(("head", resp.status, resp.reason, resp.getheaders()))
                while True:
                    chunk = resp.read1(65536) if hasattr(resp, "read1") else resp.read(4096)
                    if not chunk:
                        break
                    q.put(("data", chunk))
                q.put(("end",))
            except Exception as e:      # connection refused, reset, closed by us
                q.put(("fail", e))

        t = threading.Thread(target=upstream, daemon=True)
        t.start()
        started = False
        try:
            while True:
                try:
                    ev = q.get(timeout=0.1)
                except queue.Empty:
                    if self._client_gone():
                        return       # finally: closes the engine connection -> the engine cancels
                    continue
                if ev[0] == "fail":
                    if started:
                        return
                    if path == "/health":
                        if process_alive(self.opts.engine_pid):
                            detail = loading_detail(self.opts.log)
                            return self._send(503, "application/json",
                                              json.dumps({"status": "loading", "detail": detail, "relay": True}))
                        return self._send(503, "application/json", json.dumps({"status": "down", "relay": True}))
                    if process_alive(self.opts.engine_pid):
                        return self._error(503, "the model is still loading; try again in a moment", "engine_loading",
                                           extra=[("Retry-After", "2")])
                    return self._error(503, "the engine is not running (start it with start.ps1)", "engine_down")
                if ev[0] == "head":
                    _, status, reason, hdrs = ev
                    started = True
                    self.send_response(status, reason)
                    length = None
                    for k, v in hdrs:
                        lk = k.lower()
                        if lk in PASS_HEADERS:
                            self.send_header(k, v)
                        elif lk == "content-length":
                            length = v
                    if length is not None:
                        self.send_header("Content-Length", length)
                    self.end_headers()
                    self.wfile.flush()
                elif ev[0] == "data":
                    if self.command != "HEAD":
                        self.wfile.write(ev[1])
                        self.wfile.flush()
                else:   # end
                    return
        except (ConnectionError, OSError):
            return           # the browser went away while we wrote
        finally:
            with lock:
                held["closed"] = True
                s = held.get("sock")
            if s is not None:
                try:
                    s.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                try:
                    s.close()
                except OSError:
                    pass
            conn.close()

    do_GET = do_HEAD = do_POST = do_OPTIONS = do_PUT = do_DELETE = do_PATCH = _handle


def main():
    ap = argparse.ArgumentParser(description="ChonkStream chat page + API relay for nc serve (127.0.0.1 only)")
    ap.add_argument("--port", type=int, default=8080, help="port of the page (default 8080)")
    ap.add_argument("--engine-port", type=int, default=8081, help="port of nc serve (default 8081)")
    ap.add_argument("--page", default=os.path.join(HERE, "chat.html"), help="the page served at / (default: chat.html beside this file)")
    ap.add_argument("--engine-pid", type=int, default=0, help="process id of the engine (to tell 'loading' from 'down')")
    ap.add_argument("--log", default="", help="log file of the engine (to describe the loading phase)")
    ap.add_argument("--quit-on-stdin", action="store_true", help='stop on "quit" or the end of standard input')
    ap.add_argument("--verbose", action="store_true", help="one line per request on stderr")
    o = ap.parse_args()
    if not (0 < o.port < 65536 and 0 < o.engine_port < 65536):
        sys.exit("relay: ports must be in 1..65535")
    Handler.opts = o
    try:
        srv = Relay(("127.0.0.1", o.port), Handler)
    except OSError as e:
        sys.exit("relay: cannot listen on 127.0.0.1:%d (%s). Another program uses this port: choose another one "
                 "(start.ps1 -Port N)." % (o.port, e.strerror or e))
    sys.stderr.write("relay: http://127.0.0.1:%d/ -> engine on 127.0.0.1:%d\n" % (o.port, o.engine_port))
    sys.stderr.flush()
    if o.quit_on_stdin:
        def watch():
            for line in sys.stdin:
                if line.strip() in ("quit", "exit"):
                    break
            srv.shutdown()
        threading.Thread(target=watch, daemon=True).start()
    try:
        srv.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    sys.stderr.write("relay: stopped\n")


if __name__ == "__main__":
    main()
