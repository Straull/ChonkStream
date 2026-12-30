#!/usr/bin/env python3
"""api_check.py - speed and endurance of a running ChonkStream server, through its API (standard library only).

  python bench/api_check.py speed [--repeat 5]     tokens per second of three fixed prompts: the first pass and the later ones
  python bench/api_check.py soak  [--minutes 10]   real use at random, everything checked; exit code 1 when something failed

speed: temperature 0, 256 tokens. A repeated prompt finds its experts in memory, so "later" is a peak, not what a new question gets:
       compare "first" with "first". The rates are the server's own (usage.engine).
soak:  answers, streams, clients that hang up, requests side by side, malformed requests, and conversations whose last turns are
       edited. The same request must give the same text again, also when the server reads it from the start instead of going back to
       an earlier state (docs/API.md, "Reuse of a conversation"). It uses the server like any client: do not run it beside your work.
"""
import argparse
import http.client
import json
import os
import random
import statistics
import sys
import threading
import time
import urllib.parse

PROMPTS = {
    "code": "Write a Python function that merges overlapping intervals, with type hints and three unit tests.",
    "math": "Prove by induction that 1 + 3 + 5 + ... + (2n - 1) = n^2, then compute the sum of the first 50 odd numbers.",
    "text": "Explain in a few paragraphs how the railway changed daily life in the nineteenth century.",
}
FILLER = "The lighthouse keeper wrote down the wind, the tide and the names of the ships that passed before noon. "


class Failed(Exception):
    pass


class Server:
    def __init__(self, url, key):
        u = urllib.parse.urlsplit(url)
        if u.scheme != "http" or not u.hostname:
            sys.exit("--url must look like http://127.0.0.1:8080")
        self.host, self.port, self.key = u.hostname, u.port or 80, key

    def open(self, method, path, body=None, timeout=900):
        c = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        head = {"Content-Type": "application/json"}
        if self.key:
            head["Authorization"] = "Bearer " + self.key
        c.request(method, path, body if body is None or isinstance(body, bytes) else json.dumps(body).encode(), head)
        return c, c.getresponse()

    def call(self, method, path, body=None):
        c, r = self.open(method, path, body)
        try:
            raw = r.read()
        finally:
            c.close()
        try:
            return r.status, json.loads(raw)
        except ValueError:
            raise Failed(f"{method} {path}: status {r.status}, no JSON: {raw[:120]!r}")

    def chat(self, messages, max_tokens=64, **more):
        """the answer as {text, reasoning, usage, message}; waits while the queue is full"""
        body = dict({"messages": messages, "max_tokens": max_tokens, "temperature": 0, "reasoning_effort": "low"}, **more)
        for _ in range(600):
            st, j = self.call("POST", "/v1/chat/completions", body)
            if st != 503:
                break
            time.sleep(1)
        if st != 200:
            raise Failed(f"chat: status {st}: {json.dumps(j)[:300]}")
        m = j["choices"][0]["message"]
        return {"text": m.get("content") or "", "reasoning": m.get("reasoning_content") or "", "usage": j["usage"], "message": m}

    def stream(self, messages, max_tokens=64, stop_after=None):
        """the same over SSE; stop_after: hang up after so many pieces of the answer"""
        body = {"messages": messages, "max_tokens": max_tokens, "temperature": 0, "reasoning_effort": "low", "stream": True}
        for _ in range(600):
            c, r = self.open("POST", "/v1/chat/completions", body)
            if r.status != 503:
                break
            c.close()
            time.sleep(1)
        try:
            if r.status != 200:
                raise Failed(f"stream: status {r.status}: {r.read()[:300]!r}")
            text, reasoning, pieces, done = "", "", 0, False
            for line in r:
                if not line.startswith(b"data: "):
                    continue
                if line.strip() == b"data: [DONE]":
                    done = True
                    break
                j = json.loads(line[6:])
                if "error" in j:
                    raise Failed(f"stream: {json.dumps(j)[:300]}")
                for ch in j.get("choices", []):
                    d = ch.get("delta") or {}
                    text += d.get("content") or ""
                    reasoning += d.get("reasoning_content") or ""
                    pieces += 1
                if stop_after and pieces >= stop_after:
                    return None
            if not done:
                raise Failed("stream: it ended without [DONE]")
            return {"text": text, "reasoning": reasoning}
        finally:
            c.close()


def user(t):
    return {"role": "user", "content": t}


def cached(a):
    return (a["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0)


def speed(s, a):
    print(f"{'prompt':<8}{'tokens':>7}{'first':>9}{'later':>9}{'min':>9}{'max':>9}   tokens/s")
    for name, p in PROMPTS.items():
        rates = []
        for _ in range(1 + a.repeat):
            u = s.chat([user(p)], 256)["usage"]
            t = (u.get("engine") or {}).get("tokens_per_second")
            if not t:
                sys.exit("this server sends no usage.engine.tokens_per_second")
            rates.append(t)
        later = rates[1:]
        print(f"{name:<8}{u['completion_tokens']:>7}{rates[0]:>9.1f}{statistics.median(later):>9.1f}{min(later):>9.1f}{max(later):>9.1f}", flush=True)
    return 0


# ------------------------------------------------------------------------------------------------ soak
def same(what, a, b):
    if (a["text"], a["reasoning"]) != (b["text"], b["reasoning"]):
        raise Failed(f"{what}: two answers to the same request differ:\n    {a['text'][:160]!r}\n    {b['text'][:160]!r}")


def check_malformed(s, rnd):
    for body in (b"{", {}, {"messages": []}, {"messages": [{"role": "nobody", "content": "x"}]}, {"messages": [user("x")], "temperature": 9},
                 {"messages": [user("x")], "max_tokens": 0}):
        st, j = s.call("POST", "/v1/chat/completions", body)
        if st != 400 or "error" not in j:
            raise Failed(f"malformed request {body!r}: status {st}, 400 expected")
    st, _ = s.call("GET", "/v1/no-such-route")
    if st != 404:
        raise Failed(f"unknown route: status {st}, 404 expected")


def check_stream(s, rnd):
    m = [user(f"Name {rnd.randint(3, 9)} animals, separated by commas.")]
    same("stream and plain answer", s.stream(m), s.chat(m))


def check_hang_up(s, rnd):
    s.stream([user(f"Count from 1 to {rnd.randint(200, 900)}.")], 400, stop_after=rnd.randint(1, 20))
    t = time.time()
    s.chat([user("Say yes.")], 4)
    if time.time() - t > 120:
        raise Failed("after a client hung up the next answer took more than two minutes")


def check_side_by_side(s, rnd):
    m = [[user(f"Write one sentence about the number {rnd.randint(1, 10**6)}.")] for _ in range(3)]
    got, bad = [None] * len(m), []

    def one(i):
        try:
            got[i] = s.chat(m[i], 40)
        except Exception as e:
            bad.append(e)
    th = [threading.Thread(target=one, args=(i,)) for i in range(len(m))]
    for t in th:
        t.start()
    for t in th:
        t.join()
    if bad:
        raise bad[0]
    for i in range(len(m)):
        same("side by side and alone", got[i], s.chat(m[i], 40))


def check_edited_history(s, rnd):
    """a conversation of some turns; then an earlier question is changed: once from the state the server kept, once read from the start"""
    msgs = [user(FILLER * rnd.randint(20, 60) + "How many things did the keeper write down?")]
    for i in range(rnd.randint(3, 5)):
        r = s.chat(msgs, 48)
        msgs.append({k: v for k, v in r["message"].items() if k in ("role", "content", "reasoning_content") and v is not None})
        msgs.append(user(f"{FILLER * 6}Question {i + 2}: name one of them."))
    k = rnd.randrange(2, len(msgs), 2)
    edited = msgs[:k] + [user(f"Forget that. What is {rnd.randint(2, 99)} times 7?")]
    r1 = s.chat(edited, 48)
    s.chat([user(f"Say the word {rnd.choice(['blue', 'red', 'green'])}.")], 8)       # another conversation: the state is gone
    r2 = s.chat(edited, 48)
    # an answer that is read again from its text can have other token boundaries: another prompt, not a fault
    if r1["usage"]["prompt_tokens"] == r2["usage"]["prompt_tokens"]:
        same(f"edited history ({cached(r1)} and {cached(r2)} tokens reused)", r1, r2)
    return cached(r1), r1["usage"]["prompt_tokens"]


def soak(s, a):
    seed = a.seed if a.seed is not None else random.randrange(10**6)
    rnd = random.Random(seed)
    print(f"seed {seed}, {a.minutes:g} minutes", flush=True)
    checks = [check_malformed, check_stream, check_hang_up, check_side_by_side, check_edited_history]
    count, failed, reused, end = {c.__name__: 0 for c in checks}, 0, [], time.time() + 60 * a.minutes
    todo = []
    while time.time() < end or min(count.values()) == 0:
        if not todo:
            todo = rnd.sample(checks, len(checks))
        c = todo.pop()
        count[c.__name__] += 1
        try:
            got = c(s, rnd)
            if got:
                reused.append(got)
            st, h = s.call("GET", "/health")
            if st != 200 or h.get("status") != "ok":
                raise Failed(f"/health: status {st}, {json.dumps(h)[:200]}")
        except (Failed, OSError, http.client.HTTPException, ValueError, KeyError) as e:
            failed += 1
            print(f"FAIL {c.__name__}: {type(e).__name__}: {e}", flush=True)
            if isinstance(e, ConnectionRefusedError):
                print("the server is gone")
                break
    print(", ".join(f"{k[6:]} {v}" for k, v in count.items()))
    if reused:
        print(f"edited histories: {sum(x for x, _ in reused)} of {sum(y for _, y in reused)} prompt tokens were not read again")
    print("ALL: PASS" if not failed else f"ALL: FAIL ({failed})")
    return 1 if failed else 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["speed", "soak"])
    p.add_argument("--url", default="http://127.0.0.1:8080")
    p.add_argument("--key", default=os.environ.get("NC_API_KEY", ""), help="the server's API key (default: the variable NC_API_KEY)")
    p.add_argument("--repeat", type=int, default=5, help="speed: passes after the first")
    p.add_argument("--minutes", type=float, default=10, help="soak: every check runs at least once")
    p.add_argument("--seed", type=int, help="soak: repeat an earlier run")
    a = p.parse_args()
    if a.repeat < 1:
        p.error("--repeat must be at least 1")
    s = Server(a.url, a.key)
    try:
        return speed(s, a) if a.mode == "speed" else soak(s, a)
    except ConnectionRefusedError:
        sys.exit(f"no server answers at {a.url}")


if __name__ == "__main__":
    sys.exit(main())
