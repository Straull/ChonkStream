#!/usr/bin/env python3
"""mock_server.py - a stand-in for `nc serve` to develop and check the chat page without the model or a GPU.

    python web/dev/mock_server.py [--port 8090] [--page web/chat.html] [--load-seconds 0] [--load-error]
                                  [--tps 40] [--ctx 262144] [--no-vision] [--no-workspace] [--key K]

Python standard library only. Everything is kept in memory and lost when the mock stops. It binds to 127.0.0.1.
It answers the routes of the 1.2 API contract with canned data and the same shapes: /, /health (with the loading
phases when --load-seconds is given), /v1/models, /v1/chat/completions (stream or not, recipe, system_fingerprint,
progress comments with stream_options.include_progress), /v1/tokenize, /v1/detokenize, /v1/requests and cancel,
/api/projects, /api/conversations, /api/files, /api/prompts, /api/presets, /api/search, /api/sessions (empty) and
/api/prompt-cache. Later stages of the interface lane extend it (tools, MCP, retrieval, admin).

Tokens are a toy tokenizer (words, spaces and punctuation), so counts are plausible, not the model's.

The answer depends on the LAST user message (for tests):
  "!error"   -> 400 before any text          "!errmid" -> an error event after some text
  "!cut"     -> the stream stops without a finish reason or [DONE] (a cut connection)
  "!length"  -> finish_reason "length" after a few tokens    "!think" -> a long reasoning part
  "!slow"    -> a slow ingestion with progress comments      "!table" -> markdown with a table and code
  "!rich"    -> every Markdown construct the page renders
  anything else -> a short reasoning part and an answer that quotes the message
With a temperature above 0 the answer ends with a few words drawn from the seed, so two seeds give two answers.
"continue": true resumes the canned answer after the partial one (usage.engine.continue "state" when the previous
request ended with "length", else "rendered"); max_reasoning_tokens cuts the reasoning and sets reasoning_truncated.
--prompt-cache announces features.prompt_cache. GET /mock/last returns the body of the last chat request.
"""
import argparse
import base64
import hashlib
import json
import os
import random
import re
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ARGS = None
T_START = time.time()
LOCK = threading.Lock()
STATE = {
    "held": [],            # token ids the "engine" holds after the last request
    "busy": None,          # the running request
    "cancelled": set(),
    "tokens_generated": 0,
    "lookups": 0,
    "last_finish": "", "last_seed": None, "last_body": None,
    "projects": {}, "conversations": {}, "files": {}, "prompts": {}, "presets": {},
}
PHASES = ["starting", "checkpoint", "experts", "tiers", "kernels", "warmup"]
CSP = ("default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src 'self' data: blob:; "
       "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
VERSION = {"version": "1.2.0-dev", "commit": "0000000", "dirty": False, "kernel_hash": "5e6f7a8b9c0d1e2f",
           "checkpoint_id": "0123456789abcdef", "kv": "fp8", "system_fingerprint": "nc-1.2.0-dev-0000000-5e6f7a8b-fp8"}


def now_ms():
    return int(time.time() * 1000)


def rid(prefix, n=12):
    return prefix + "_" + "".join(random.choice("0123456789abcdef") for _ in range(n))


# ---------------------------------------------------------------- toy tokenizer
PIECE = re.compile(r"\w+|\s+|[^\w\s]", re.UNICODE)


def tok(text):
    return [int(hashlib.blake2b(p.encode("utf-8"), digest_size=4).hexdigest(), 16) % 131072 for p in PIECE.findall(text or "")]


def part_text(content):
    if content is None:
        return "", 0
    if isinstance(content, str):
        return content, 0
    txt, imgs = [], 0
    for p in content:
        if p.get("type") == "text":
            txt.append(p.get("text", ""))
        elif p.get("type") == "image_url":
            imgs += 1
    return "\n".join(txt), imgs


def render(messages, effort="high", continue_last=False):
    """Returns (ids, breakdown) for a chat request, as /v1/tokenize would."""
    header = [1] + [10 + i for i in range(40)] + [{"low": 3, "high": 4, "max": 5}.get(effort, 4)]
    ids = list(header)
    bd = {"header": len(header), "tools": 0, "system": 0, "messages": []}
    for i, m in enumerate(messages):
        role = m.get("role")
        text, imgs = part_text(m.get("content"))
        t = tok(text)
        rs = tok(m.get("reasoning_content") or m.get("reasoning") or "") if role == "assistant" else []
        img_tokens = imgs * 256
        block = [7 if role == "system" else 3 if role == "user" else 6] + [99] * img_tokens + rs + t
        if not (continue_last and i == len(messages) - 1):
            block.append(4 if role != "assistant" else 2)
        ids += block
        if role == "system":
            bd["system"] += len(block)
        else:
            bd["messages"].append({"index": i, "role": role, "tokens": len(block), "reasoning_tokens": len(rs),
                                   "image_tokens": img_tokens})
    return ids, bd


def common_prefix(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def fnv(ids):
    h = 0xCBF29CE484222325
    for x in ids:
        for k in range(4):
            h ^= (x >> (8 * k)) & 0xFF
            h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return "%016x" % h


def loading_state():
    if ARGS.load_seconds <= 0:
        return None
    el = time.time() - T_START
    if el >= ARGS.load_seconds:
        return None
    per = ARGS.load_seconds / len(PHASES)
    k = min(len(PHASES) - 1, int(el / per))
    prog = (el - k * per) / per
    st = {"phase": PHASES[k], "progress": round(prog, 3) if PHASES[k] in ("experts", "tiers", "kernels") else -1,
          "elapsed_ms": int(el * 1000)}
    if ARGS.load_error and PHASES[k] == "kernels":
        st["error"] = "NVRTC could not compile the attention kernel (mock error)"
    return st


# ---------------------------------------------------------------- answers
LOREM = ("The engine streams the experts that do not fit in video memory from system memory and, when needed, "
         "from the disk. ").split(" ")


def answer_for(text, seed=None, temp=0.0):
    r, c = answer_base(text)
    if temp and temp > 0 and seed is not None:
        rng = random.Random(seed)
        c += "\n\nSampled with seed " + str(seed) + ": " + " ".join(rng.choice(LOREM[:-1]) for _ in range(6)) + "."
    return r, c


RICH = """# Heading one
## Heading two
### Heading three
#### Heading four

A paragraph with **bold**, *italic*, ~~struck~~, `code`, a [safe link](https://example.org/docs?a=1), an autolink
<https://example.com>, a bare www.example.net/page, a mailto [mail](mailto:someone@example.org) and a refused
[script link](javascript:alert(1)) and [data link](data:text/html,hi). snake_case_name stays as it is.

1. First item
   - nested bullet with `code`
   - another one
     1. deeper ordered
2. Second item
3. Third item

- [x] done task
- [ ] open task

> A quote with **bold**
> > and a nested quote

| Left | Centre | Right |
|:-----|:------:|------:|
| a \\| pipe | `x|y` | 1.5 |
| b | c | 22 |

---

```cpp
#include <cstdio>
// a comment
template <typename T> static int add(T a, T b) { return a + b + 0x1F; }
int main() { std::printf("%d\\n", add(2, 3)); return 0; }
```

```python
@decorator
def f(x: int) -> str:
    \"\"\"Doc string.\"\"\"
    return f"{x}" if x > 1 else None  # comment
```

```js
const a = `template ${1 + 2}`; // note
async function go() { return await fetch("/x").then(r => r.json()); }
```

```bash
export NAME="world"; echo "hello $NAME" # greet
```

```powershell
$files = Get-ChildItem -Path . | Where-Object { $_.Length -gt 1KB }  # big files
```

```json
{"a": 1, "b": [true, false, null], "c": "text"}
```

```sql
SELECT id, name FROM users WHERE age > 21 ORDER BY name; -- adults
```

```html
<!-- comment --><a href="https://example.org" class="x">link &amp; text</a>
```

```diff
--- a/file
+++ b/file
@@ -1 +1 @@
-old line
+new line
```

$$
\\int_0^1 x^2 \\, dx = \\frac{1}{3}
$$

```mermaid
graph TD; A-->B;
```
"""


def answer_base(text):
    t = text.strip()
    if "!table" in t:
        return ("Let me think about the layout.", "Here is a summary:\n\n| Tier | Latency | Size |\n|---|---|---|\n"
                "| VRAM | 0.1 ms | 12 GB |\n| RAM | 1 ms | 26 GB |\n| SSD | 8 ms | 190 GB |\n\n```python\ndef hit_rate(v, r, s):\n"
                "    return v / (v + r + s)\n```\n\nSee the **table** above.")
    if "!rich" in t:
        return ("Showing every Markdown construct.", RICH)
    if "!think" in t:
        return (" ".join(LOREM * 12), "After a long thought: the answer is **42**.")
    quoted = t.replace("\n", " ")[:160]
    return ("The user wrote: " + quoted[:60] + ". I should answer briefly.",
            "You said: *" + quoted + "*\n\nThis is the **mock server**: no model ran. Lists work:\n\n- one\n- two\n\nAnd `inline code`.")


def pieces(s):
    return PIECE.findall(s)


# ---------------------------------------------------------------- HTTP
class H(BaseHTTPRequestHandler):
    server_version = "nc-mock/1.2"
    protocol_version = "HTTP/1.0"

    def log_message(self, fmt, *a):
        if ARGS.verbose:
            super().log_message(fmt, *a)

    # -- helpers
    def send(self, status, body, ctype="application/json", headers=None):
        data = body if isinstance(body, bytes) else (json.dumps(body) if not isinstance(body, str) else body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def err(self, status, msg, code=None, param=None, headers=None):
        typ = {401: "authentication_error", 403: "permission_error", 404: "not_found_error", 503: "overloaded_error"}.get(
            status, "server_error" if status >= 500 else "invalid_request_error")
        self.send(status, {"error": {"message": msg, "type": typ, "param": param, "code": code}}, headers=headers)

    def body_json(self):
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b""
        if self.command in ("POST", "PUT"):
            if not (self.headers.get("Content-Type") or "").startswith("application/json"):
                self.err(415, "the body must be application/json")
                return None
            try:
                return json.loads(raw.decode("utf-8") or "{}")
            except Exception:
                self.err(400, "the body is not valid JSON")
                return None
        return {}

    def authed(self):
        if not ARGS.key:
            return True
        if self.headers.get("Authorization") == "Bearer " + ARGS.key:
            return True
        self.err(401, "missing or wrong API key", headers={"WWW-Authenticate": "Bearer"})
        return False

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        self.route("GET")

    def do_POST(self):
        self.route("POST")

    def do_PUT(self):
        self.route("PUT")

    def do_DELETE(self):
        self.route("DELETE")

    # -- dispatch
    def route(self, method):
        u = urllib.parse.urlsplit(self.path)
        path, query = u.path, urllib.parse.parse_qs(u.query)
        if path == "/" and method == "GET":
            with open(ARGS.page, "rb") as f:
                page = f.read()
            return self.send(200, page, "text/html; charset=utf-8",
                             {"Content-Security-Policy": CSP, "X-Content-Type-Options": "nosniff",
                              "X-Frame-Options": "DENY", "Referrer-Policy": "no-referrer"})
        if path == "/health":
            return self.health()
        if path == "/mock/last":
            return self.send(200, STATE["last_body"] or {})
        if not self.authed():
            return
        body = self.body_json() if method in ("POST", "PUT") else {}
        if body is None:
            return
        load = loading_state()
        engine_route = path.startswith("/v1/") or path.startswith("/api/sessions") or path.startswith("/api/admin")
        if load and engine_route:
            return self.err(503, "the model is still loading (" + load["phase"] + ")", "model_loading",
                            headers={"Retry-After": "2"})
        if path == "/v1/models":
            return self.send(200, {"object": "list", "data": [{"id": "mistral-5-nano", "object": "model", "owned_by": "local",
                                                               "context_length": ARGS.ctx, "vision": not ARGS.no_vision,
                                                               "system_fingerprint": VERSION["system_fingerprint"]}]})
        if path == "/v1/chat/completions" and method == "POST":
            return self.chat(body)
        if path == "/v1/tokenize" and method == "POST":
            return self.tokenize(body)
        if path == "/v1/detokenize" and method == "POST":
            return self.send(200, {"object": "detokenize", "text": " ".join("<%d>" % i for i in body.get("ids", []))})
        if path == "/v1/requests":
            with LOCK:
                b = STATE["busy"]
            return self.send(200, {"object": "list", "data": [b] if b else []})
        m = re.fullmatch(r"/v1/requests/([^/]+)/cancel", path)
        if m and method == "POST":
            with LOCK:
                b = STATE["busy"]
                if b and b["id"] == m.group(1):
                    STATE["cancelled"].add(b["id"])
                    return self.send(200, {"id": b["id"], "cancelled": True})
            return self.err(404, "no such request", "not_found")
        if path.startswith("/api/"):
            if ARGS.no_workspace and not path.startswith(("/api/sessions", "/api/prompt-cache")):
                return self.err(404, "unknown route " + path, "not_found")
            return self.api(method, path, query, body)
        return self.err(404, "unknown route " + path, "not_found")

    # -- /health
    def health(self):
        load = loading_state()
        h = {"status": "ok", "model": "mistral-5-nano", "busy": STATE["busy"] is not None, "queued": 0,
             "context_length": ARGS.ctx, "version": dict(VERSION)}
        if not ARGS.no_vision:
            h["vision"] = True
        if not ARGS.no_workspace:
            h["workspace"] = True
        if load:
            h["status"] = "error" if load.get("error") else "loading"
            h["loading"] = load
            h["version"]["kernel_hash"] = "pending"
            h["version"]["checkpoint_id"] = "pending"
            return self.send(200, h)
        h["features"] = {"tokenize": True, "sessions": True, "prompt_cache": bool(ARGS.prompt_cache), "tools": False, "mcp": False,
                         "retrieval": False, "game_mode": False}
        with LOCK:
            lk = STATE["lookups"]
            tg = STATE["tokens_generated"]
        h["engine"] = {"uptime_ms": int((time.time() - T_START) * 1000), "tokens_generated": tg,
                       "expert_lookups": lk, "vram_hits": int(lk * 0.61), "ram_hits": int(lk * 0.36),
                       "ssd_loads": lk - int(lk * 0.61) - int(lk * 0.36), "ssd_bytes_read": 0,
                       "experts_in_vram": 2210, "experts_in_ram": 5100, "experts_total": 8192,
                       "vram_used_bytes": 14_800_000_000, "vram_total_bytes": 17_100_000_000,
                       "ram_experts_bytes": 17_000_000_000}
        return self.send(200, h)

    # -- /v1/tokenize
    def tokenize(self, b):
        given = [k for k in ("text", "texts", "messages") if k in b]
        if len(given) != 1:
            return self.err(400, "give exactly one of text, texts or messages", param="text")
        if "text" in b:
            ids = tok(b["text"])
            r = {"object": "tokenize", "count": len(ids)}
            if b.get("return_ids"):
                r["ids"] = ids
            return self.send(200, r)
        if "texts" in b:
            return self.send(200, {"object": "tokenize", "counts": [len(tok(t)) for t in b["texts"][:4096]]})
        msgs = b["messages"]
        if not isinstance(msgs, list) or not msgs:
            return self.err(400, "'messages' must be a non-empty array", param="messages")
        ids, bd = render(msgs, b.get("reasoning_effort", "high"), bool(b.get("continue")))
        with LOCK:
            reuse = common_prefix(ids, STATE["held"])
        r = {"object": "tokenize", "count": len(ids), "context_length": ARGS.ctx, "reusable_tokens": reuse,
             "cache_hit_tokens": 0, "breakdown": bd}
        if b.get("return_ids"):
            r["ids"] = ids
        return self.send(200, r)

    # -- /v1/chat/completions
    def chat(self, b):
        msgs = b.get("messages")
        if not isinstance(msgs, list) or not msgs:
            return self.err(400, "'messages' must be a non-empty array", param="messages")
        STATE["last_body"] = b
        if b.get("continue") and msgs[-1].get("role") != "assistant":
            return self.err(400, "'continue' needs an assistant message last", param="messages")
        last_user = ""
        for m in msgs:
            if m.get("role") == "user":
                last_user = part_text(m.get("content"))[0]
        if "!error" in last_user:
            return self.err(400, "mock error: the prompt is longer than the context (!error)", "context_length_exceeded",
                            param="messages")
        with LOCK:
            if STATE["busy"]:
                return self.err(503, "the server is busy", "server_busy", headers={"Retry-After": "1"})
            cid = "chatcmpl-" + "".join(random.choice("0123456789abcdef") for _ in range(24))
            ids, _ = render(msgs, b.get("reasoning_effort", "high"), bool(b.get("continue")))
            cached = common_prefix(ids, STATE["held"])
            STATE["busy"] = {"id": cid, "kind": "chat", "state": "ingesting", "position": 0, "created": int(time.time()),
                             "prompt_tokens": len(ids), "cached_tokens": cached, "ingested_tokens": 0,
                             "generated_tokens": 0, "reasoning_tokens": 0}
        try:
            self.chat_run(b, cid, ids, cached, last_user)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        finally:
            with LOCK:
                STATE["busy"] = None
                STATE["cancelled"].discard(cid)

    def chat_run(self, b, cid, ids, cached, last_user):
        stream = bool(b.get("stream"))
        so = b.get("stream_options") or {}
        max_tokens = int(b.get("max_tokens") or b.get("max_completion_tokens") or 2048)
        seed = b.get("seed")
        cont = bool(b.get("continue"))
        cont_mode = None
        if cont:
            cont_mode = "state" if STATE["last_finish"] == "length" else "rendered"
            if cont_mode == "state" and STATE["last_seed"] is not None:
                seed = STATE["last_seed"]       # the state path keeps the sampler: the seed is ignored
        if seed is None:
            seed = random.randrange(0, 2 ** 53)
        temp = b.get("temperature", 0.7)
        reasoning, content = answer_for(last_user, seed, temp)
        if "!length" in last_user:
            max_tokens = min(max_tokens, 30)
        effort = b.get("reasoning_effort", "high")
        if effort == "low":
            reasoning = ""
        seq_r = [("r", p) for p in pieces(reasoning)]
        seq_c = [("c", p) for p in pieces(content)]
        if cont:
            last = b["messages"][-1]
            done_r = len(pieces(last.get("reasoning_content") or ""))
            done_c = len(pieces(part_text(last.get("content"))[0]))
            if done_c:
                seq_r, seq_c = [], seq_c[done_c:]
            else:
                seq_r = seq_r[done_r:]
        truncated = False
        mrt = b.get("max_reasoning_tokens")
        if isinstance(mrt, int) and mrt >= 1 and len(seq_r) > mrt:
            seq_r, truncated = seq_r[:mrt], True
        seq = seq_r + seq_c
        finish = "stop"
        if len(seq) > max_tokens:
            seq, finish = seq[:max_tokens], "length"
        to_read = len(ids) - cached
        ing_rate = 300.0 if "!slow" not in last_user else 60.0
        ing_s = min(8.0, to_read / ing_rate) if to_read > 0 else 0.02
        created = int(time.time())
        fp = VERSION["system_fingerprint"]

        def chunk(delta, fin=None, extra=None):
            c = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": "mistral-5-nano",
                 "system_fingerprint": fp, "choices": [{"index": 0, "delta": delta, "finish_reason": fin}]}
            if extra:
                c.update(extra)
            return "data: " + json.dumps(c) + "\n\n"

        def w(s):
            self.wfile.write(s.encode("utf-8"))
            self.wfile.flush()

        if stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Request-Id", cid)
            self.end_headers()
        # ingestion
        t0 = time.time()
        steps = max(1, int(ing_s * 2))
        for i in range(steps):
            time.sleep(ing_s / steps)
            done = int(to_read * (i + 1) / steps)
            with LOCK:
                STATE["busy"]["ingested_tokens"] = done
            if stream and so.get("include_progress"):
                w(": progress " + json.dumps({"phase": "ingest", "done": done, "total": to_read,
                                              "elapsed_ms": int((time.time() - t0) * 1000)}) + "\n\n")
            if cid in STATE["cancelled"]:
                return
        prompt_ms = (time.time() - t0) * 1000
        with LOCK:
            STATE["held"] = list(ids)
            STATE["busy"]["state"] = "generating"
        if stream:
            w(chunk({"role": "assistant", "content": ""}))
        out_r, out_c, gen_ids = "", "", []
        t1 = time.time()
        n_r = 0
        for k, (ch, p) in enumerate(seq):
            if cid in STATE["cancelled"]:
                return
            time.sleep(1.0 / ARGS.tps)
            gen_ids += tok(p)
            with LOCK:
                STATE["tokens_generated"] += 1
                STATE["lookups"] += 44
                STATE["busy"]["generated_tokens"] += 1
                if ch == "r":
                    STATE["busy"]["reasoning_tokens"] += 1
            if ch == "r":
                out_r += p
                n_r += 1
                if stream:
                    w(chunk({"reasoning_content": p}))
            else:
                out_c += p
                if stream:
                    w(chunk({"content": p}))
            if stream and "!errmid" in last_user and k == len(seq) // 2:
                w("data: " + json.dumps({"error": {"message": "mock error in the middle of the answer (!errmid)",
                                                   "type": "server_error", "param": None, "code": None}}) + "\n\n")
                w("data: [DONE]\n\n")
                return
            if stream and "!cut" in last_user and k == len(seq) // 2:
                return     # the connection closes: no finish_reason, no [DONE]
        gen_ms = (time.time() - t1) * 1000
        n = len(seq)
        with LOCK:
            STATE["last_finish"] = finish
            STATE["last_seed"] = seed
        lk = 44 * n
        usage = {"prompt_tokens": len(ids), "completion_tokens": n, "total_tokens": len(ids) + n,
                 "prompt_tokens_details": {"cached_tokens": cached},
                 "completion_tokens_details": {"reasoning_tokens": n_r},
                 "engine": {"prompt_ms": round(prompt_ms, 1), "generation_ms": round(gen_ms, 1),
                            "tokens_per_second": round((n - 1) / (gen_ms / 1000), 2) if n > 1 and gen_ms > 0 else 0,
                            "ingest": "token_steps" if to_read < 64 else "layer_major",
                            "expert_lookups": lk, "vram_hits": int(lk * 0.6), "ram_hits": int(lk * 0.37),
                            "ssd_loads": lk - int(lk * 0.6) - int(lk * 0.37), "ssd_bytes_read": 0,
                            "experts_in_vram": 2210, "experts_in_ram": 5100, "experts_total": 8192}}
        if cont_mode:
            usage["engine"]["continue"] = cont_mode
        recipe = {"seed": seed, "temperature": temp, "top_p": b.get("top_p", 1), "min_p": b.get("min_p", 0.005),
                  "top_k": b.get("top_k", 0), "reasoning_effort": effort, "max_tokens": max_tokens,
                  "max_reasoning_tokens": b.get("max_reasoning_tokens"), "penalties": False,
                  "system_fingerprint": fp, "prompt_tokens": len(ids), "cached_tokens": cached,
                  "ingest": usage["engine"]["ingest"], "prompt_ids_hash": fnv(ids), "output_ids_hash": fnv(gen_ids),
                  "reproducible": cont_mode != "rendered"}
        if stream:
            fc = json.loads(chunk({}, finish, {"recipe": recipe})[6:])
            if truncated:
                fc["choices"][0]["reasoning_truncated"] = True
            w("data: " + json.dumps(fc) + "\n\n")
            if so.get("include_usage"):
                c = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": "mistral-5-nano",
                     "system_fingerprint": fp, "choices": [], "usage": usage}
                w("data: " + json.dumps(c) + "\n\n")
            w("data: [DONE]\n\n")
        else:
            self.send(200, {"id": cid, "object": "chat.completion", "created": created, "model": "mistral-5-nano",
                            "system_fingerprint": fp, "recipe": recipe,
                            "choices": [{"index": 0, "message": {"role": "assistant", "content": out_c,
                                                                 "reasoning_content": out_r or None},
                                         "finish_reason": finish, "reasoning_truncated": truncated}], "usage": usage},
                      headers={"X-Request-Id": cid})

    # -- /api/*
    def api(self, method, path, query, body):
        parts = [p for p in path.split("/") if p][1:]     # after "api"
        coll = parts[0] if parts else ""
        oid = parts[1] if len(parts) > 1 else None
        if coll == "sessions":
            if method == "GET" and not oid:
                return self.send(200, {"object": "list", "data": [], "quota_bytes": 64 << 30, "used_bytes": 0})
            return self.err(409, "no state to save (mock)", "no_state")
        if coll == "prompt-cache":
            if method == "DELETE":
                return self.send(200, {"deleted": 0})
            return self.send(200, {"data": [], "entries": 0, "bytes": 0, "quota_bytes": 0})
        if coll == "search":
            return self.search(query)
        if coll == "files":
            return self.files(method, parts, body)
        if coll not in ("projects", "conversations", "prompts", "presets"):
            return self.err(404, "unknown route " + path, "not_found")
        store = STATE[coll]
        key_c, key_u = ("created", "updated") if coll in ("prompts", "presets") else ("created_at", "updated_at")
        prefix = {"projects": "proj", "conversations": "conv", "prompts": "prompt", "presets": "preset"}[coll]
        if not oid:
            if method == "GET":
                items = list(store.values())
                if coll == "conversations":
                    pf = (query.get("project_id") or [""])[0]
                    out = []
                    for c in items:
                        if pf and c.get("project_id", "") != pf:
                            continue
                        prev = next((m.get("content", "") for m in c.get("messages", []) if m.get("role") == "user"), "")
                        out.append({"id": c["id"], "title": c.get("title", "New chat"), "project_id": c.get("project_id", ""),
                                    "message_count": len(c.get("messages", [])), "preview": prev[:140],
                                    "created_at": c[key_c], "updated_at": c[key_u],
                                    "pinned": bool(c.get("pinned"))})
                    out.sort(key=lambda x: -x["updated_at"])
                    return self.send(200, {"conversations": out})
                items.sort(key=lambda x: -x.get(key_u, 0))
                if coll == "projects":
                    return self.send(200, {"projects": items})
                items.sort(key=lambda x: x.get("name", ""))
                return self.send(200, {"object": "list", "data": items})
            if method == "POST":
                if coll in ("projects", "prompts", "presets") and not body.get("name"):
                    return self.err(400, "'name' is required", param="name")
                o = dict(body)
                o["id"] = rid(prefix)
                o[key_c] = o[key_u] = now_ms()
                if coll == "conversations":
                    o.setdefault("title", "New chat")
                    o.setdefault("messages", [])
                    o.setdefault("project_id", "")
                    if len(json.dumps(o)) > (64 << 20):
                        return self.err(413, "conversation exceeds 64 MB limit")
                store[o["id"]] = o
                return self.send(201, o)
            return self.err(405, "method not allowed")
        o = store.get(oid)
        if not o:
            return self.err(404, "not found", "not_found")
        if method == "GET":
            return self.send(200, o)
        if method == "PUT":
            o.update(body)
            o["id"] = oid
            o[key_u] = now_ms()
            return self.send(200, o)
        if method == "DELETE":
            del store[oid]
            nf = 0
            if coll == "conversations":
                for m in o.get("messages", []):
                    for a in m.get("attachments", []) or []:
                        if a.get("id") in STATE["files"] and not self.file_used(a["id"]):
                            del STATE["files"][a["id"]]
                            nf += 1
            return self.send(200, {"deleted": True, "files_deleted": nf})
        return self.err(405, "method not allowed")

    def file_used(self, fid):
        for c in STATE["conversations"].values():
            for m in c.get("messages", []):
                if any(a.get("id") == fid for a in m.get("attachments", []) or []):
                    return True
        return any(fid in (p.get("file_ids") or []) for p in STATE["projects"].values())

    def files(self, method, parts, body):
        fs = STATE["files"]
        if len(parts) == 1:
            if method == "GET":
                return self.send(200, {"files": [f["meta"] for f in fs.values()]})
            if method == "POST":
                if "text" in body:
                    data = body["text"].encode("utf-8")
                    mime = body.get("mime_type") or "text/plain"
                elif "data_base64" in body:
                    data = base64.b64decode(body["data_base64"])
                    mime = body.get("mime_type") or "application/octet-stream"
                else:
                    return self.err(400, "file upload requires 'text' or 'data_base64'")
                fid = rid("file")
                is_img = mime in ("image/png", "image/jpeg", "image/webp", "image/gif", "image/bmp")
                meta = {"id": fid, "name": body.get("name") or "attachment", "mime_type": mime, "size": len(data),
                        "is_image": is_img, "is_text": not is_img, "hash": "0" * 16, "created_at": now_ms()}
                fs[fid] = {"meta": meta, "data": data}
                return self.send(201, meta)
            return self.err(405, "method not allowed")
        fid = parts[1]
        f = fs.get(fid)
        if not f:
            return self.err(404, "file not found", "not_found")
        if len(parts) > 2 and parts[2] == "meta":
            return self.send(200, f["meta"])
        if method == "DELETE":
            del fs[fid]
            return self.send(200, {"deleted": True})
        mime = f["meta"]["mime_type"]
        return self.send(200, f["data"], mime if f["meta"]["is_image"] else "text/plain; charset=utf-8")

    def search(self, query):
        q = (query.get("q") or [""])[0]
        if not q:
            return self.err(400, "'q' is required", param="q")
        ql = q.lower()
        out = []

        def snip(t, p):
            a, b = max(0, p - 60), min(len(t), p + len(q) + 80)
            esc = lambda s: s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", " ")
            return ("..." if a else "") + esc(t[a:p]) + "<mark>" + esc(t[p:p + len(q)]) + "</mark>" + esc(t[p + len(q):b]) + \
                   ("..." if b < len(t) else "")
        for c in STATE["conversations"].values():
            hit = None
            t = c.get("title") or ""
            if ql in t.lower():
                hit = (None, snip(t, t.lower().find(ql)))
            for m in ([] if hit else (c.get("messages") or []) + (c.get("nodes") or [])):
                for f in ("content", "reasoning"):
                    t = m.get(f) or ""
                    p = t.lower().find(ql)
                    if p >= 0:
                        hit = (m.get("id"), snip(t, p))
                        break
                if hit:
                    break
            if hit:
                out.append({"kind": "conversation", "id": c["id"], "node": hit[0], "title": c.get("title", ""),
                            "snippet": hit[1], "updated": c.get("updated_at", 0)})
        for fid, f in STATE["files"].items():
            meta = f["meta"]
            if not meta.get("is_text"):
                continue
            t = f["data"].decode("utf-8", "replace")
            p = meta.get("name", "").lower().find(ql)
            sn = snip(meta.get("name", ""), p) if p >= 0 else None
            if sn is None and t.lower().find(ql) >= 0:
                sn = snip(t, t.lower().find(ql))
            if sn is not None:
                out.append({"kind": "file", "id": fid, "node": None, "title": meta.get("name", ""), "snippet": sn,
                            "updated": meta.get("created_at", 0)})
        out.sort(key=lambda x: -x["updated"])
        return self.send(200, {"object": "list", "data": out[:int((query.get("limit") or ["50"])[0])]})


def main():
    global ARGS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--page", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "chat.html"))
    ap.add_argument("--load-seconds", type=float, default=0)
    ap.add_argument("--load-error", action="store_true", help="fail the load at the kernels phase")
    ap.add_argument("--tps", type=float, default=40)
    ap.add_argument("--ctx", type=int, default=262144)
    ap.add_argument("--no-vision", action="store_true")
    ap.add_argument("--no-workspace", action="store_true")
    ap.add_argument("--key", default="")
    ap.add_argument("--prompt-cache", action="store_true", help="announce features.prompt_cache")
    ap.add_argument("--verbose", action="store_true")
    ARGS = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", ARGS.port), H)
    srv.daemon_threads = True
    print("mock nc serve on http://127.0.0.1:%d/ (page %s)" % (ARGS.port, os.path.normpath(ARGS.page)), flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
