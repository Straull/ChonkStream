#!/usr/bin/env python3
"""mock_engine.py - a stand-in for ChonkStream's `nc serve` with the same routes and byte formats (src/server/api.cpp), no GPU.

    python tests/mock_engine.py --port 8091 [--load-delay 5] [--tps 40] [--key K] [--no-engine-stats]

Routes: GET / (a tiny page), GET /health, GET /v1/models, GET /v1/models/<id>, POST /v1/chat/completions (stream or
not), OPTIONS (204 + Allow, no CORS), 404 / 405 / 415 / 400 / 401 / 503 as the engine. One generation at a time,
a queue of --queue waiting requests, 503 beyond. A client that disconnects cancels the generation (checked before
every token, as the engine does). --load-delay N: the port opens only after N seconds (the engine listens only once
the model is loaded).

The answer is chosen by the LAST user message (for tests):
  "!long"     -> about 1,500 tokens of text with a code block
  "!html"     -> text that looks like HTML / script / markdown traps
  "!err400"   -> 400 context_length_exceeded before any text
  "!errmid"   -> an error after some text (data: {"error":...} then [DONE])
  "!think"    -> a long reasoning part then a short answer
  "!slowstart"-> 3 s before the first token (prefill)
  "!length"   -> stops with finish_reason "length" at max_tokens
  anything else -> a short reasoning part and an answer that quotes the message
Every request is appended to --journal (JSON lines) when given, with its outcome (completed / cancelled).

Engine statistics: by default the mock also sends the statistics fields the chat page can show, with SYNTHETIC
values (they describe no real run): "engine" in the /health answer (cumulative counters) and "engine" in the usage
object of an answer. --no-engine-stats leaves them out, as an engine that does not send them.
"""
import argparse
import http.server
import json
import random
import select
import socket
import sys
import threading
import time

O = None
LOCK = threading.Lock()          # the "engine": one generation at a time
QLOCK = threading.Lock()
WAITING = [0]
BUSY = [False]
JOURNAL_LOCK = threading.Lock()
T_START = time.time()
# counters (synthetic): cumulative since the start, updated per generated token, read by /health
ENG = {"tokens_generated": 0, "expert_lookups": 0, "vram_hits": 0, "ram_hits": 0, "ssd_loads": 0, "ssd_bytes_read": 0}
ENG_LOCK = threading.Lock()
RNG = random.Random(5)
MOCK_RES = {"experts_in_vram": 2528, "experts_in_ram": 2176, "experts_total": 14336,
            "vram_total_bytes": 17094000000, "ram_experts_bytes": 12000000000}
LOOKUPS_PER_TOKEN = 384        # synthetic
BYTES_PER_LOAD = 5500000       # synthetic


def eng_token():
    """one generated token of the synthetic counters"""
    with ENG_LOCK:
        loads = max(0, int(RNG.gauss(5.0, 2.2)))
        vram = int((LOOKUPS_PER_TOKEN - loads) * RNG.uniform(0.55, 0.65))
        ENG["tokens_generated"] += 1
        ENG["expert_lookups"] += LOOKUPS_PER_TOKEN
        ENG["vram_hits"] += vram
        ENG["ram_hits"] += LOOKUPS_PER_TOKEN - loads - vram
        ENG["ssd_loads"] += loads
        ENG["ssd_bytes_read"] += loads * BYTES_PER_LOAD


def eng_snapshot():
    with ENG_LOCK:
        d = dict(ENG)
    d.update(MOCK_RES)
    d["vram_used_bytes"] = 15200000000 + (300000000 if BUSY[0] else 0)
    d["uptime_ms"] = int((time.time() - T_START) * 1000)
    return d


def eng_json(d):
    return json.dumps(d, separators=(",", ":"))


def jq(s):
    # json_quote of api.cpp: escapes < > & and U+2028/2029 too
    out = json.dumps(s, ensure_ascii=False)
    return out.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def err_body(msg, etype, param=None, code=None):
    return ('{"error":{"message":%s,"type":%s,"param":%s,"code":%s}}' %
            (jq(msg), jq(etype), "null" if param is None else jq(param), "null" if code is None else jq(code)))


def journal(rec):
    if O.journal:
        with JOURNAL_LOCK, open(O.journal, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")


LONG = ("Here is a long answer to exercise scrolling and rendering. " * 6 + "\n\n") * 8 + \
       "```python\ndef fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n```\n\n" + \
       ("- item one with `inline code`\n- item **two**\n1. first\n2. second\n\n") + ("More text. " * 120)
HTML = ("<script>alert('x')</script> <img src=x onerror=alert(1)> &amp; &lt;b&gt; <b>not bold</b>\n\n"
        "**bold** and `<code>` and a fence:\n```html\n<div onclick=\"alert(2)\">hi</div>\n</script>\n```\n"
        "Unicode: é ü 中文 😀 \u2028 line-sep, tab\tend. [link](javascript:alert(3))\n| a | b |\n|---|---|\n| 1 | 2 |\n")


def plan(msgs, max_tokens):
    user = ""
    for m in msgs:
        if m.get("role") == "user":
            c = m.get("content")
            user = c if isinstance(c, str) else ""
    u = user.strip()
    if u == "!err400":
        return ("err400", [], [])
    if u == "!errmid":
        return ("errmid", ["Thinking a bit."], ["Partial ", "answer ", "before ", "an ", "error."])
    if u == "!long":
        return ("ok", ["Plan the long answer."], tokenize(LONG))
    if u == "!html":
        return ("ok", ["Careful with <tags>."], tokenize(HTML))
    if u == "!think":
        return ("ok", tokenize("Let me reason step by step. " * 40), tokenize("The answer is 42."))
    if u == "!slowstart":
        return ("slow", ["ok"], tokenize("This answer started after a slow prefill."))
    if u == "!length":
        return ("ok", [], tokenize("word " * (max_tokens + 50)))
    return ("ok", tokenize("The user wrote something; answer briefly."),
            tokenize("You said: \u201c%s\u201d. This is the mock engine answering in a few tokens." % user[:200]))


def tokenize(s):
    # pieces of ~4 characters, never splitting a surrogate pair
    out, i = [], 0
    while i < len(s):
        out.append(s[i:i + 4])
        i += 4
    return out


class H(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "nc"

    def log_message(self, *a):
        pass

    def send_response(self, code, message=None):
        # as the engine: a request with "Connection: close" gets "Connection: close" back (http.client then hands the
        # socket over to the response object, the case that hid a cancellation bug in the relay)
        super().send_response(code, message)
        if (self.headers.get("Connection") or "").lower() == "close":
            self.send_header("Connection", "close")

    def send_json(self, status, body, extra=()):
        b = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        for k, v in extra:
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(b)

    def gone(self):
        try:
            r, _, _ = select.select([self.connection], [], [], 0)
            return bool(r) and self.connection.recv(1, socket.MSG_PEEK) == b""
        except OSError:
            return True

    def route(self):
        p = self.path.split("?")[0]
        get = self.command in ("GET", "HEAD")
        allow = ""
        if p == "/":
            allow = "GET, HEAD, OPTIONS"
        elif p in ("/health", "/v1/models") or p.startswith("/v1/models/"):
            allow = "GET, HEAD, OPTIONS"
        elif p == "/v1/chat/completions":
            allow = "POST, OPTIONS"
        if not allow:
            return self.send_json(404, err_body("unknown route " + p, "not_found_error", None, "not_found"))
        if self.command == "OPTIONS":
            self.send_response(204)
            self.send_header("Allow", allow)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if not ((("GET" in allow) and get) or ("POST" in allow and self.command == "POST")):
            return self.send_json(405, err_body("method %s not allowed on %s" % (self.command, p), "invalid_request_error", None,
                                                "method_not_allowed"), [("Allow", allow)])
        if p.startswith("/v1") and O.key:
            a = self.headers.get("Authorization", "")
            if a != "Bearer " + O.key:
                return self.send_json(401, err_body("missing or invalid API key (Authorization: Bearer <key>)",
                                                    "authentication_error", None, "invalid_api_key"), [("WWW-Authenticate", "Bearer")])
        if p == "/":
            b = b"<!DOCTYPE html><title>nc chat</title><p>built-in page (mock)"
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(b)
            return
        if p == "/health":
            extra = "" if O.no_engine_stats else ',"engine":' + eng_json(eng_snapshot())
            return self.send_json(200, '{"status":"ok","model":%s,"busy":%s,"queued":%d%s}' %
                                  (jq(O.model), "true" if BUSY[0] else "false", WAITING[0], extra), [("Cache-Control", "no-store")])
        mj = '{"id":%s,"object":"model","created":0,"owned_by":"nc","context_length":%d}' % (jq(O.model), O.ctx)
        if p == "/v1/models":
            return self.send_json(200, '{"object":"list","data":[%s]}' % mj)
        if p.startswith("/v1/models/"):
            if p[11:] != O.model:
                return self.send_json(404, err_body("unknown model", "not_found_error", "model", "model_not_found"))
            return self.send_json(200, mj)
        self.chat()

    def chat(self):
        ct = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b""
        if ct != "application/json":
            return self.send_json(415, err_body("Content-Type must be application/json (UTF-8)", "invalid_request_error"))
        try:
            j = json.loads(raw.decode("utf-8"))
        except Exception as e:
            return self.send_json(400, err_body("malformed JSON body: %s" % e, "invalid_request_error", None, "invalid_json"))
        msgs = j.get("messages")
        if not isinstance(msgs, list) or not msgs:
            return self.send_json(400, err_body("'messages' must be a non-empty array", "invalid_request_error", "messages"))
        for i, m in enumerate(msgs):
            if m.get("role") not in ("system", "developer", "user", "assistant", "tool"):
                return self.send_json(400, err_body("messages[%d].role is not supported" % i, "invalid_request_error", "messages[%d].role" % i))
            if m.get("role") in ("system", "developer") and i:
                return self.send_json(400, err_body("messages[%d]: a system message is only allowed as the first message: the model has no place for a "
                                                    "later one. Put its text into the first system message, or send it as a user message" % i,
                                                    "invalid_request_error", "messages[%d].role" % i))
        # as the engine: other vendors' effort names, user messages that follow each other (texts only here)
        eff = {"none": "low", "minimal": "low", "medium": "high", "xhigh": "max"}.get(str(j.get("reasoning_effort")), j.get("reasoning_effort", "high"))
        joined = []
        for m in msgs:
            a, b = joined[-1] if joined else {}, m
            if a.get("role") == b.get("role") == "user" and isinstance(a.get("content"), str) and isinstance(b.get("content"), str):
                joined[-1] = dict(a, content="\n\n".join(x for x in (a["content"], b["content"]) if x))
            else:
                joined.append(m)
        msgs = joined
        if eff not in ("low", "high", "max"):
            return self.send_json(400, err_body("'reasoning_effort' must be \"low\", \"high\" or \"max\"", "invalid_request_error", "reasoning_effort"))
        t = j.get("temperature", 1.0)
        if not isinstance(t, (int, float)) or not 0 <= t <= 2:
            return self.send_json(400, err_body("'temperature' must be in [0, 2]", "invalid_request_error", "temperature"))
        mt = j.get("max_tokens", j.get("max_completion_tokens", min(32768, max(2048, O.ctx // 2))))
        if not isinstance(mt, int) or mt < 1:
            return self.send_json(400, err_body("'max_tokens' must be an integer >= 1", "invalid_request_error", "max_tokens"))
        mt = min(mt, O.ctx)
        stream = bool(j.get("stream", False))
        inc_usage = bool((j.get("stream_options") or {}).get("include_usage", False))
        # queue
        with QLOCK:
            if BUSY[0] and WAITING[0] >= O.queue:
                full = True
            else:
                full = False
                WAITING[0] += 1
        if full:
            journal({"outcome": "busy"})
            return self.send_json(503, err_body("the server is busy (generation queue full); retry later", "overloaded_error", None,
                                                "server_busy"), [("Retry-After", "1")])
        got = False
        while not got:
            got = LOCK.acquire(timeout=0.05)
            if not got and self.gone():
                with QLOCK:
                    WAITING[0] -= 1
                journal({"outcome": "cancelled_in_queue"})
                return
        with QLOCK:
            WAITING[0] -= 1
        BUSY[0] = True
        try:
            self.generate(j, msgs, mt, stream, inc_usage, eff)
        finally:
            BUSY[0] = False
            LOCK.release()

    def generate(self, j, msgs, mt, stream, inc_usage, eff):
        cid = "chatcmpl-%024x" % (int(time.time() * 1e6) & ((1 << 96) - 1))
        created = int(time.time())
        kind, reasoning, content = plan(msgs, mt)
        user_last = next((m.get("content") for m in reversed(msgs) if m.get("role") == "user"), "")
        prompt_tokens = sum(len(str(m.get("content") or "")) // 4 + 4 for m in msgs)
        rec = {"messages": len(msgs), "effort": eff, "temperature": j.get("temperature"), "max_tokens": mt,
               "last_user": user_last if isinstance(user_last, str) else None,
               "system": msgs[0].get("content") if msgs[0].get("role") == "system" else None,
               "has_reasoning_history": any(m.get("reasoning_content") for m in msgs if m.get("role") == "assistant")}
        if kind == "err400":
            journal(dict(rec, outcome="error400"))
            return self.send_json(400, err_body("the prompt has 300000 tokens, the context %d" % O.ctx, "invalid_request_error",
                                                None, "context_length_exceeded"))
        # prefill
        pre = 3.0 if kind == "slow" else 0.15
        t0 = time.time()
        while time.time() - t0 < pre:
            if self.gone():
                journal(dict(rec, outcome="cancelled", at="prefill"))
                return
            time.sleep(0.02)
        events = [("r", x) for x in reasoning] + [("c", x) for x in content]
        started = False
        n = 0
        out_c, out_r = [], []
        finish = "stop"
        dt = 1.0 / O.tps
        e0 = eng_snapshot()
        t_pf = time.time() - t0
        t_gen0 = time.time()

        def chunk(delta, fin):
            return ('data: {"id":"%s","object":"chat.completion.chunk","created":%d,"model":%s,"choices":[{"index":0,"delta":%s,'
                    '"finish_reason":%s}]}\n\n' % (cid, created, jq(O.model), delta, "null" if fin is None else '"%s"' % fin))

        def send(s):
            b = s.encode("utf-8")
            self.wfile.write(b"%x\r\n" % len(b) + b + b"\r\n")
            self.wfile.flush()

        try:
            for i, (k, text) in enumerate(events):
                if self.gone():
                    journal(dict(rec, outcome="cancelled", at="token %d" % n))
                    return
                if n >= mt:
                    finish = "length"
                    break
                if kind == "errmid" and k == "c" and i == len(events) - 2:
                    if stream:
                        send("data: " + err_body("generator failure: simulated", "server_error") + "\n\ndata: [DONE]\n\n")
                        self.wfile.write(b"0\r\n\r\n")
                        journal(dict(rec, outcome="errmid"))
                        return
                    journal(dict(rec, outcome="error500"))
                    return self.send_json(500, err_body("generator failure: simulated", "server_error"))
                time.sleep(dt)
                n += 1
                eng_token()
                (out_r if k == "r" else out_c).append(text)
                if stream:
                    if not started:
                        started = True
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("X-Accel-Buffering", "no")
                        self.send_header("Transfer-Encoding", "chunked")
                        self.end_headers()
                        send(chunk('{"role":"assistant","content":""}', None))
                    send(chunk(('{"reasoning_content":%s}' if k == "r" else '{"content":%s}') % jq(text), None))
            usage = ('{"prompt_tokens":%d,"completion_tokens":%d,"total_tokens":%d,"prompt_tokens_details":{"cached_tokens":%d},'
                     '"completion_tokens_details":{"reasoning_tokens":%d}}' %
                     (prompt_tokens, n, prompt_tokens + n, max(0, prompt_tokens - 20), len(out_r)))
            if not O.no_engine_stats:
                e1 = eng_snapshot()
                gen_s = time.time() - t_gen0
                st = {"prompt_ms": round(t_pf * 1000, 1), "generation_ms": round(gen_s * 1000, 1),
                      "tokens_per_second": round((n - 1) / gen_s, 2) if n > 1 and gen_s > 0 else 0}
                for k in ("expert_lookups", "vram_hits", "ram_hits", "ssd_loads", "ssd_bytes_read"):
                    st[k] = e1[k] - e0[k]
                for k in ("experts_in_vram", "experts_in_ram", "experts_total", "vram_used_bytes", "vram_total_bytes", "ram_experts_bytes"):
                    st[k] = e1[k]
                usage = usage[:-1] + ',"engine":' + eng_json(st) + "}"
            if stream:
                if not started:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    send(chunk('{"role":"assistant","content":""}', None))
                out = chunk("{}", finish)
                if inc_usage:
                    out += ('data: {"id":"%s","object":"chat.completion.chunk","created":%d,"model":%s,"choices":[],"usage":%s}\n\n' %
                            (cid, created, jq(O.model), usage))
                out += "data: [DONE]\n\n"
                send(out)
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            else:
                msg = '{"role":"assistant","content":%s' % jq("".join(out_c))
                if out_r:
                    msg += ',"reasoning_content":%s' % jq("".join(out_r))
                self.send_json(200, '{"id":"%s","object":"chat.completion","created":%d,"model":%s,"choices":[{"index":0,"message":%s},'
                                    '"finish_reason":"%s"}],"usage":%s}' % (cid, created, jq(O.model), msg, finish, usage))
            journal(dict(rec, outcome="completed", tokens=n, finish=finish))
        except (ConnectionError, OSError):
            journal(dict(rec, outcome="cancelled", at="send"))

    do_GET = do_HEAD = do_POST = do_OPTIONS = do_PUT = do_DELETE = route


def main():
    global O
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--load-delay", type=float, default=0)
    ap.add_argument("--tps", type=float, default=40)
    ap.add_argument("--queue", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=262144)
    ap.add_argument("--model", default="mistral-5-nano")
    ap.add_argument("--key", default="")
    ap.add_argument("--journal", default="")
    ap.add_argument("--no-engine-stats", action="store_true", help="do not send the statistics fields (as an engine without them, or with --provider direct)")
    O = ap.parse_args()
    if O.load_delay:
        sys.stderr.write("mock: loading for %.0f s\n" % O.load_delay)
        sys.stderr.flush()
        time.sleep(O.load_delay)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", O.port), H)
    srv.daemon_threads = True
    sys.stderr.write("serve: http://127.0.0.1:%d/ (model %s, mock)\n" % (O.port, O.model))
    sys.stderr.flush()
    try:
        srv.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
