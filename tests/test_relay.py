#!/usr/bin/env python3
"""test_relay.py - checks web/relay.py (the ChonkStream chat page relay) against tests/mock_engine.py (or the real engine with --real).

    python tests/mock_engine.py --port 8091 --journal J.jsonl &
    python web/relay.py --port 8090 --engine-port 8091 &
    python tests/test_relay.py --port 8090 --journal J.jsonl

Prints one line per check and "ALL: PASS" at the end (exit 0), or the failures (exit 1).
"""
import argparse
import http.client
import json
import socket
import sys
import threading
import time

A = None
FAILS = []


def check(name, ok, detail=""):
    print("%s  %s%s" % ("PASS" if ok else "FAIL", name, ("  (" + detail + ")") if detail else ""))
    if not ok:
        FAILS.append(name)


def conn():
    return http.client.HTTPConnection("127.0.0.1", A.port, timeout=60)


def post(body, headers=None):
    c = conn()
    h = {"Content-Type": "application/json"}
    h.update(headers or {})
    c.request("POST", "/v1/chat/completions", json.dumps(body).encode("utf-8"), h)
    return c, c.getresponse()


def sse(resp):
    """yields parsed data objects (or 'DONE') as they arrive"""
    buf = b""
    while True:
        b = resp.read1(65536)
        if not b:
            return
        buf += b
        while b"\n\n" in buf:
            ev, buf = buf.split(b"\n\n", 1)
            for line in ev.split(b"\n"):
                if line.startswith(b"data: "):
                    d = line[6:].decode("utf-8")
                    yield "DONE" if d == "[DONE]" else json.loads(d)


def hard_close(c, r):
    """closes the client socket the way a browser does when fetch() is aborted"""
    s = c.sock
    if s is None and r is not None:
        s = r.fp.raw._sock          # http.client hands the socket to the response of an HTTP/1.0 answer
    if s is not None:
        try:
            s.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        s.close()
    c.close()


def last_journal():
    if not A.journal:
        return None
    with open(A.journal, encoding="utf-8") as f:
        lines = f.read().splitlines()
    return json.loads(lines[-1]) if lines else None


def health():
    c = conn()
    c.request("GET", "/health")
    r = c.getresponse()
    return r.status, json.loads(r.read() or b"{}")


def wait_idle(limit=5.0):
    t0 = time.time()
    while time.time() - t0 < limit:
        s, j = health()
        if s == 200 and not j.get("busy"):
            return time.time() - t0
        time.sleep(0.02)
    return None


def msgs(text):
    return [{"role": "user", "content": text}]


def delta_of(ev):
    if ev == "DONE" or not ev.get("choices"):
        return ""
    d = ev["choices"][0].get("delta", {})
    return (d.get("content") or "") + (d.get("reasoning_content") or "")


def main():
    global A
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--journal", default="")
    ap.add_argument("--real", action="store_true", help="the engine behind the relay is the real one: fewer, generic checks")
    A = ap.parse_args()

    # page
    c = conn(); c.request("GET", "/"); r = c.getresponse(); page = r.read()
    check("GET / serves chat.html", r.status == 200 and b"<title>ChonkStream" in page and b"<script nonce=" in page and b"__NC_" not in page)
    check("page has a CSP without network sources", "connect-src 'self'" in (r.getheader("Content-Security-Policy") or ""))
    # the only addresses the page may contain: two examples on this machine, and the prefix added to a www. link in an answer
    rest = page
    for known in (b"http://127.0.0.1:8080/", b'placeholder="http://127.0.0.1:8888"', b'url = "https://" + url;'):
        rest = rest.replace(known, b"")
    check("page loads nothing from the network", b"http://" not in rest and b"https://" not in rest)

    # Host check (DNS rebinding)
    c = conn(); c.putrequest("GET", "/health", skip_host=True); c.putheader("Host", "evil.example:8090"); c.endheaders()
    r = c.getresponse(); r.read()
    check("foreign Host header refused", r.status == 403)

    # a request that a proxy or a tunnel passed on for another computer
    for name, value, want in (("X-Forwarded-For", "203.0.113.9", 403), ("X-Forwarded-For", "127.0.0.1, 192.168.1.7", 403), ("Forwarded", 'proto=http;for="[2001:db8::1]:80"', 403),
                              ("X-Real-IP", "unknown", 403), ("X-Forwarded-For", "127.0.0.1, ::1", 200), ("Forwarded", "for=127.0.0.1:80", 200)):
        for path in ("/", "/health"):
            c = conn(); c.request("GET", path, headers={name: value}); r = c.getresponse(); r.read()
            check("%s with %s: %s -> %d" % (path, name, value, want), r.status == want, "status %d" % r.status)

    # OPTIONS: no CORS
    c = conn(); c.request("OPTIONS", "/v1/chat/completions", headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "POST"})
    r = c.getresponse(); r.read()
    check("OPTIONS from another origin refused, no CORS header", r.status == 403 and r.getheader("Access-Control-Allow-Origin") is None,
          "status %d" % r.status)

    # streaming, normal
    t0 = time.time()
    c, r = post({"messages": msgs("Say hello in five words." if A.real else "hello <b> \u00e9\u4e2d\U0001F600"), "stream": True,
                 "stream_options": {"include_usage": True}, "max_tokens": 60, "reasoning_effort": "low", "temperature": 0.3})
    check("stream: 200 text/event-stream", r.status == 200 and (r.getheader("Content-Type") or "").startswith("text/event-stream"))
    first = None; content = ""; fin = None; usage = None; done = False; n = 0
    for ev in sse(r):
        if ev == "DONE":
            done = True
            continue
        if ev.get("usage"):
            usage = ev["usage"]
        ch = ev.get("choices") or []
        if ch:
            if delta_of(ev):
                n += 1
                if first is None:
                    first = time.time() - t0
            content += ch[0].get("delta", {}).get("content") or ""
            fin = ch[0].get("finish_reason") or fin
    total = time.time() - t0
    check("stream: deltas, finish_reason, usage, [DONE]", n > 1 and fin in ("stop", "length") and usage is not None and done,
          "%d deltas, finish %s, %s completion tokens" % (n, fin, usage and usage.get("completion_tokens")))
    check("stream: arrives incrementally (first delta before the end)", first is not None and first < total - 0.05,
          "first delta %.2f s, end %.2f s" % (first or -1, total))
    if not A.real:
        check("stream: special characters intact", "<b> \u00e9\u4e2d\U0001F600" in content, ascii(content[:80]))
    print("      answer: %s" % ascii(content[:160]))
    # engine statistics: whatever the engine sends must reach the page unchanged (the relay filters no field)
    hs, hj = health()
    if "engine" in hj:
        e = (usage or {}).get("engine") or {}
        check("/health 'engine' and usage 'engine' pass through", isinstance(hj["engine"], dict) and
              "expert_lookups" in hj["engine"] and "tokens_per_second" in e and "ssd_loads" in e, ", ".join(sorted(e)))
    else:
        check("no statistics fields: usage has the standard fields only", usage is not None and "engine" not in usage)

    # non-streaming
    c, r = post({"messages": msgs("Say hello."), "max_tokens": 20, "reasoning_effort": "low"})
    j = json.loads(r.read())
    check("json answer", r.status == 200 and j["object"] == "chat.completion" and "usage" in j)

    # malformed request -> engine's 400 passes through
    c = conn(); c.request("POST", "/v1/chat/completions", b"{bad json", {"Content-Type": "application/json"})
    r = c.getresponse(); j = json.loads(r.read())
    check("400 malformed JSON passed through", r.status == 400 and "error" in j)
    c = conn(); c.request("POST", "/v1/chat/completions", b"{}", {"Content-Type": "text/plain"})
    r = c.getresponse(); r.read()
    check("415 wrong content type passed through", r.status == 415)

    # cancellation while tokens flow
    check("idle before the cancel test", wait_idle(30) is not None)
    c, r = post({"messages": msgs("!long" if not A.real else "Write a long story about a lighthouse keeper."), "stream": True,
                 "max_tokens": 600, "reasoning_effort": "low"})
    got = 0
    for ev in sse(r):
        if delta_of(ev):
            got += 1
        if got >= 5:
            break
    hard_close(c, r)
    idle = wait_idle(10)
    check("cancel mid-stream frees the engine", idle is not None, "engine idle %.0f ms after the close" % ((idle or 0) * 1000))
    if not A.real:
        time.sleep(0.2)
        lj = last_journal()
        check("cancel mid-stream: the generation was cancelled", lj is not None and lj.get("outcome") == "cancelled", str(lj and lj.get("at")))

        # cancellation during the prefill (no byte sent to the client yet)
        c = conn()
        c.request("POST", "/v1/chat/completions", json.dumps({"messages": msgs("!slowstart"), "stream": True}).encode(),
                  {"Content-Type": "application/json"})
        time.sleep(0.8)
        hard_close(c, None)
        time.sleep(0.5)
        lj = last_journal()
        check("cancel during the prefill reaches the engine", lj is not None and lj.get("outcome") == "cancelled" and lj.get("at") == "prefill",
              str(lj and lj.get("at")))

        c, r = post({"messages": msgs("!err400"), "stream": True})
        j = json.loads(r.read())
        check("400 context_length_exceeded passed through", r.status == 400 and j["error"]["code"] == "context_length_exceeded")

        c, r = post({"messages": msgs("!errmid"), "stream": True})
        evs = list(sse(r))
        check("error after text arrives as an SSE error event", any(isinstance(e, dict) and "error" in e for e in evs) and evs[-1] == "DONE")

        # queue full -> 503 from the engine passes through
        results = []

        def one():
            try:
                cc, rr = post({"messages": msgs("!long"), "stream": True, "max_tokens": 30})
                results.append(rr.status)
                rr.read()
            except Exception as e:
                results.append(str(e))
        ts = [threading.Thread(target=one) for _ in range(7)]
        for t in ts:
            t.start()
            time.sleep(0.05)
        for t in ts:
            t.join()
        check("queue full -> 503 passed through", 503 in results and 200 in results, str(sorted(map(str, results))))

    print("ALL: PASS" if not FAILS else "FAILED: %s" % ", ".join(FAILS))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
