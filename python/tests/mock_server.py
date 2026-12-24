"""A stand-in for nc serve with the routes the package uses (no model). It answers from fixed rules."""
import base64
import json
import socket
import struct
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HEADER = {"format": "chonkstream-internals", "version": 1, "id": "chatcmpl-1", "parts": ["experts", "attention", "hidden", "top_logits"],
          "moe_blocks": [1, 3], "top_k": 3, "n_experts": 8, "attention_blocks": [2], "attention_top_k": 4, "dim": 2, "vocab": 10,
          "top_logits": 2, "tiers": ["vram", "ram", "ssd", "unknown"]}


def record(index, position, token, dense=False):
    body = struct.pack("<6f", 1, .5, .25, 1, .5, .25) + struct.pack("<6H", 1, 2, 3, 4, 5, 6 + index) + bytes([0, 1, 2, 0, 0, 1]) + b"\0\0"
    if not dense:
        body += struct.pack("<4I", 0, 5, 6, position)
    body += struct.pack("<2f", .5, -1) + struct.pack("<2i", 7, 2) + struct.pack("<2f", 3.5, 3.25)
    return struct.pack("<IIiiiIII", 32 + len(body), index, position, 4, token, 15, 0 if dense else 4, 2) + body


RECORDS = [record(0, 3, 7, dense=True), record(1, 9, 8)]


def nci():
    h = json.dumps(HEADER).encode()
    h += b" " * (-len(h) % 4)
    return b"NCINTRN1" + struct.pack("<I", len(h)) + h + b"".join(RECORDS)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def reply(self, status, body, ctype="application/json", **headers):
        b = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        for k, v in headers.items():
            self.send_header(k.replace("_", "-"), v)
        self.end_headers()
        self.wfile.write(b)

    def fail(self, status, code, message="no"):
        self.reply(status, {"error": {"message": message, "type": "x", "param": None, "code": code}})

    def handle_any(self):
        s = self.server
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n)) if n else None
        path, _, query = self.path.partition("?")
        s.seen.append((self.command, self.path, body, dict(self.headers)))
        if path.startswith("/api/") and self.headers.get("X-NC-Token") != s.token:
            return self.fail(403, "invalid_token")
        if path == "/health":
            return self.reply(200, {"status": "ok"})
        if path == "/v1/tokenize":
            if "text" in body:
                return self.reply(200, {"count": len(body["text"]), "ids": [ord(c) for c in body["text"]]})
            return self.reply(200, {"count": 5, "context_length": 100, "reusable_tokens": 0})
        if path == "/v1/detokenize":
            return self.reply(200, {"text": "".join(map(chr, body["ids"]))})
        if path == "/v1/chat/completions":
            return self.chat(body)
        if path == "/api/sessions" and self.command == "GET":
            return self.reply(200, {"object": "list", "data": [{"name": k} for k in s.sessions]})
        if path == "/api/sessions":
            if body["name"] in s.sessions and not body["overwrite"]:
                return self.fail(409, "name_taken")
            s.sessions[body["name"]] = body
            return self.reply(201, {"name": body["name"], "tokens": 7})
        if path.startswith("/api/sessions/"):
            name = path.split("/")[3]
            if name not in s.sessions:
                return self.fail(404, "not_found")
            if self.command == "DELETE":
                del s.sessions[name]
            return self.reply(200, {"name": name, "tokens": 7})
        if path == "/api/internals/chatcmpl-1" and self.command == "GET":
            q = dict(x.split("=") for x in query.split("&"))
            at, m = int(q["offset"]), min(int(q["length"]), 100)          # small parts, so that the client needs several
            return self.reply(200, nci()[at:at + m], "application/octet-stream", X_Total_Bytes=str(len(nci())))
        self.fail(404, "not_found")

    do_GET = do_POST = do_DELETE = handle_any

    def chat(self, body):
        last = body["messages"][-1]
        text, reasoning, calls, fin = "Caf\u00e9 " + str(last["content"]), "hm", [], "stop"
        if last["content"] == "fail":
            return self.fail(400, "context_length_exceeded", "too long")
        if last["content"] == "hang up":                      # a part of the answer, then the connection is reset
            self.send_response(200)
            self.send_header("Content-Length", "1000")
            self.end_headers()
            self.wfile.write(b"data: {}\n\n")
            self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("hh", 1, 0))
            self.close_connection = True
            self.connection.close()
            return None
        if body.get("tools") and last["role"] == "user":
            text, fin = "", "length" if last["content"] == "cut" else "tool_calls"
            calls = [("call_1", "add", '{"a": 2, "b": 3}'), ("call_2", "add", '{"a": "x", "b": 3}'), ("call_3", "nope", "{}")]
        elif last["role"] == "tool":
            text = "|".join(m["content"] for m in body["messages"] if m["role"] == "tool")
        base = {"id": "chatcmpl-1", "created": 1, "model": "mock"}
        usage = {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
        summary = {"internals": {"records": 2}} if body.get("internals") else {}
        if not body.get("stream"):
            m = {"role": "assistant", "content": text or None, "reasoning_content": reasoning}
            if calls:
                m["tool_calls"] = [{"id": i, "type": "function", "function": {"name": n, "arguments": a}} for i, n, a in calls]
            return self.reply(200, dict(base, choices=[{"index": 0, "message": m, "finish_reason": fin}], usage=usage, recipe={"seed": 1}, **summary))
        ev = []

        def delta(d, f=None, **top):
            ev.append(dict(base, choices=[{"index": 0, "delta": d, "finish_reason": f}], **top))
        delta({"role": "assistant", "content": ""})
        if body.get("internals"):
            ev.append(dict(base, choices=[], internals={"header": HEADER}))
            for i, r in enumerate(RECORDS):
                ev.append(dict(base, choices=[], internals={"index": i, "token_id": 7 + i, "record": base64.b64encode(r).decode()}))
        delta({"reasoning_content": reasoning})
        for i, (cid, name, args) in enumerate(calls):
            delta({"tool_calls": [{"index": i, "id": cid, "type": "function", "function": {"name": name, "arguments": ""}}]})
            for k in range(0, len(args), 5):
                delta({"tool_calls": [{"index": i, "function": {"arguments": args[k:k + 5]}}]})
        if text:
            delta({"content": text[:2]})
            delta({"content": text[2:]})
        if last["content"] == "break":
            ev.append({"error": {"message": "gone", "type": "x", "param": None, "code": "device_lost"}})
        else:
            delta({}, fin, recipe={"seed": 1}, **summary)
            ev.append(dict(base, choices=[], usage=usage))
        out = b': keep-alive\n\n: progress {"phase":"ingest","done":3,"total":3,"elapsed_ms":1}\n\n' + b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in ev)
        out += b"data: [DONE]\n\n"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("X-Request-Id", "chatcmpl-1")
        self.end_headers()
        for k in range(0, len(out), 97):                  # chunks that end anywhere
            c = out[k:k + 97]
            self.wfile.write(b"%x\r\n" % len(c) + c + b"\r\n")
        self.wfile.write(b"0\r\n\r\n")


def start(token="t1"):
    s = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    s.daemon_threads = True
    s.token, s.sessions, s.seen = token, {}, []
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s
