"""Tests of real.py and real.ps1 without a graphics card and without the model.

    python bench/real/test_real.py               the tests (with numpy also those of the quality table)
    python test_real.py serve|bench|run|score ...   the stand-in for nc.exe that the tests give to the suite

The stand-in answers like `nc serve` (same stream, same counters), with invented tokens and an invented clock. No figure it gives
means anything. A file `fault` in its model folder makes one start go wrong; it is deleted when it has.
"""
import http.server
import json
import os
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def option(name, default=""):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def fault():
    p = os.path.join(option("--ckpt"), "fault")
    if not os.path.exists(p):
        return ""
    with open(p) as fh:
        t = fh.read().strip()
    os.remove(p)
    return t


# ---------------------------------------------------------------------------------------------------------------- the stand-in
def serve(bad):
    if bad == "load":
        print("fatal: C:\\Users\\somebody\\secret folder\\experts.ncx cannot be read", file=sys.stderr, flush=True)
        return 1
    count, held, n_calls, t0 = [0], [""], [0], time.time()

    class H(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, *a):
            pass

        def engine(self):
            return dict(uptime_ms=int(count[0] * 10 + (time.time() - t0)), tokens_generated=count[0], expert_lookups=count[0] * 280, vram_hits=0, ram_hits=0, ssd_loads=count[0] * 2,
                        experts_in_vram=2560, experts_in_ram=6800, ram_experts_bytes=20 << 30)

        def do_GET(self):
            b = json.dumps(dict(status="ok", version=dict(version="0.0.0"), context_length=262144, engine=self.engine())).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b)

        def do_POST(self):
            q = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            text = str(q.get("reasoning_effort")) + "".join(json.dumps(m) for m in q["messages"])          # the effort stands at the head of the prompt
            prompt, cached = len(text) // 3, len(held[0]) // 3 if held[0] and text.startswith(held[0]) else 0
            made = min(q["max_tokens"], 9000 if len(q["messages"]) == 1 else 300)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            def put(delta, **kw):
                self.wfile.write(b"data: " + json.dumps(dict(choices=[dict(index=0, delta=delta, **kw)])).encode() + b"\n\n")
                self.wfile.flush()

            for i in range(0, made, 100):
                put({"reasoning_content": "hm "} if i < made // 3 else {"content": "word "})
                count[0] += min(100, made - i)
                time.sleep(0.02)
            finish, msg = "length" if made == q["max_tokens"] else "stop", None
            script = [("list_files", {}), ("read_file", {"path": "python/README.md"}), ("replace_text", {"path": "nowhere", "old_text": "a", "new_text": "b"}), None]
            if q.get("tools") and n_calls[0] % 4 < 3:
                name, args = script[n_calls[0] % 4]
                put({"tool_calls": [{"index": 0, "id": "c%d" % n_calls[0], "type": "function", "function": {"name": name, "arguments": ""}}]})
                put({"tool_calls": [{"index": 0, "function": {"arguments": json.dumps(args)}}]})
                finish = "tool_calls"
            n_calls[0] += 1
            held[0] = text
            usage = dict(prompt_tokens=prompt, completion_tokens=made, prompt_tokens_details=dict(cached_tokens=cached), completion_tokens_details=dict(reasoning_tokens=made // 3),
                         engine=dict(prompt_ms=max(1.0, (prompt - cached) / 2.0), generation_ms=made * 10.0, tokens_per_second=100.0, ssd_loads=made * 2, expert_lookups=made * 280))
            if bad == "vram":
                usage["engine"]["stopped_by"] = "vram"
            if "--mtp-spec" in sys.argv:
                usage["engine"]["mtp"] = dict(guesses=100, right=60, steps_two=50, kept=40, tokens_in_pauses=0)
            self.wfile.write(b"data: " + json.dumps(dict(choices=[dict(index=0, delta={}, finish_reason=finish)], system_fingerprint="nc-0", usage=usage,
                                                          recipe=dict(output_ids_hash="%x" % (prompt * 31 + made + q["seed"] * 100003), prompt_ids_hash="0"))).encode() + b"\n\n")
            if bad != "cut":
                self.wfile.write(b"data: [DONE]\n\n")

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", int(option("--port", "0"))), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print("serve: http://127.0.0.1:%d/ (stand-in)" % srv.server_port, file=sys.stderr, flush=True)
    for line in sys.stdin:
        if line.startswith("quit"):
            break
    return 0


def report(kind):
    n = int(option("--tokens", option("--max-tokens", "0")))
    with open(option("--ids-file") or option("--prompt-file"), encoding="utf-8") as fh:
        size = len(fh.read().split("," if kind == "bench" else None))
    w = dict(wall_s=1.0, foreign_other_s=0.1)
    with open(option("--json"), "w") as fh:
        json.dump(dict(status="ok", prompt_tokens=size, generated_tokens=n, prefill_tps=200.0 + size / 10, gen_tps=80.0 + size % 7, ttft_s=2.0, load_s=9.0, stop_reason="length", generated_ids=[1] * n,
                       windows=dict(prefill=w, generation=w), effective=dict(ram_arena_gb=20.0)), fh)
    return 0


def score():
    import numpy as np
    with open(option("--ids-file")) as fh:
        ids = np.array([int(x) for x in fh.read().split(",")], dtype=np.int32)
    with open(option("--full-pos")) as fh:
        pos = np.array([int(x) for x in fh.read().split(",")], dtype=np.int32)
    n, V, K, r = len(ids) - 1, 900, int(option("--topk")), np.random.default_rng(1)
    x = r.normal(size=(n, V)).astype(np.float32) * 3
    if option("--kv") == "fp8":
        x += np.random.default_rng(2).normal(size=(n, V)).astype(np.float32) * 0.05
    lse = np.log(np.exp(x.astype(float)).sum(1))
    top = np.argsort(-x, 1, kind="stable")[:, :K].astype(np.int32)
    np.savez(option("--out"), ids=ids, topk_ids=top, topk_logits=np.take_along_axis(x, top, 1), logsumexp=lse, logprob_target=x[np.arange(n), ids[1:] % V] - lse, full_logits=x[pos], full_pos=pos)
    print("score: %d rows; mean NLL 1.0 -> %s" % (n, option("--out")))
    return 0


# ---------------------------------------------------------------------------------------------------------------- the tests
def tests():
    import real
    fails = []

    def check(ok, what):
        print("%s  %s" % ("ok  " if ok else "FAIL", what))
        if not ok:
            fails.append(what)

    # the plan and the figures of a run
    plan = real.make_plan(usage="x")
    check(len({s["id"] for s in plan}) == len(plan), "every step has its own name")
    check(plan[0]["scenario"] == "coding" and all(s["est_s"] <= 540 for s in plan), "coding comes first; no step is planned for more than 9 minutes")
    check([s["phase"] for s in plan] == sorted(s["phase"] for s in plan), "every step at default settings comes before the first one for which RAM may be freed")
    check(all(s.get("not_run") for s in real.make_plan() if s["start"] == "learnt"), "without a usage file the steps with learnt statistics are not run")
    coding = {(s["text"], s["seed"]) for s in plan if s["scenario"] == "coding"}
    check(len(coding) == 9 and all((s["text"], s["seed"]) in coding for s in plan if s["scenario"] == "settings" and s["text"] in real.CODING), "nine runs of coding are nine answers; every settings run has its twin")
    check(sum(s["scenario"] == "coding" for s in plan[:35]) == 9, "the headline is complete within the first 35 steps")
    r = [dict(completion_tokens=101, total_s=4.0, arrivals_ms=[0, 1000.0], finish="length"), dict(completion_tokens=99, total_s=1.0, arrivals_ms=[0, 960.0], finish="stop")]
    check(real.waited(r) == 40 and abs(real.by_client(r) - 198 / 1.96) < 1e-9 and real.cut(r) == 1, "speed with the waiting, speed by the client's clock, answers cut at the limit")
    q = dict(samples=[[i * 100, i * 10, 0, 0] for i in range(1, 400)], completion_tokens=3990, arrivals_ms=[0, 0.1, 30, 30.2, 75], engine={})
    check(abs(real.window(q, 1025, 2048) - 100) < 1e-9 and real.window(q, 2049, 4096) is None, "speed between two counts of tokens; an answer that is too short gives none")
    check([round(x) for x in real.pauses(q)] == [30, 45], "pieces of text less than 1 ms apart are one")
    check(round(real.pooled([dict(completion_tokens=101, engine=dict(generation_ms=1000)), dict(completion_tokens=11, engine=dict(generation_ms=1000))]), 6) == 55, "tokens/s of several answers: all tokens by all the time")
    p = real.Project("===== file: a.py =====\nx = 1\n===== file: b/c.txt =====\nhello\n")
    check(p.call("list_files", "") == "a.py  1 lines\nb/c.txt  1 lines", "tool list_files")
    check(p.call("replace_text", '{"path":"a.py","old_text":"1","new_text":"("}') == "Changed." and p.call("check_file", '{"path":"a.py"}').startswith("Error in line"), "tools replace_text and check_file")
    check(all(p.call(n, a).startswith("Error") for n, a in (("nope", "{}"), ("read_file", "{"), ("read_file", '{"path":"../x"}'), ("read_file", "{}"), ("__init__", '{"bundle":""}'), ("search", "[]"))), "wrong calls give an error text")
    check("somebody" not in real.clean("open C:\\Users\\somebody\\a b\\x.bin: no") and "x.bin" in real.clean("C:/Users/somebody/x.bin"), "folders are taken out of the logs")
    t = real.Texts()
    check(all(t.turns(s["text"]) for s in plan if s["kind"] == "chat"), "every prompt is there and is the published one")

    # the whole suite with the stand-in, through run_bench.ps1
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        ck, out, use = os.path.join(d, "model"), os.path.join(d, "out put"), os.path.join(d, "usage.bin")
        os.makedirs(ck)
        with open(use, "wb") as fh:
            fh.write(b"learnt")
        with open(os.path.join(d, "ram.ps1"), "w") as fh:
            fh.write("function Invoke-FreeRam { }\n")
        ps = [os.path.join(os.environ["SystemRoot"], "System32", "WindowsPowerShell", "v1.0", "powershell.exe"), "-NoProfile", "-ExecutionPolicy", "Bypass", "-File"]

        def suite(*more):
            r = subprocess.run(ps + [os.path.join(HERE, "real.ps1"), "-Engine", os.path.abspath(__file__), "-Checkpoint", ck, "-OutDir", out, "-Python", sys.executable, "-BusyCores", "99", "-NoChecks",
                                     "-FreeRamScript", os.path.join(d, "ram.ps1")] + list(more), capture_output=True, text=True, stdin=subprocess.DEVNULL)
            return r.returncode, r.stdout + r.stderr

        def plant(kind):
            with open(os.path.join(ck, "fault"), "w") as fh:
                fh.write(kind)

        def raw():
            return sorted(x for x in os.listdir(os.path.join(out, "raw")) if x.endswith(".json") and "answers" not in x) if os.path.isdir(os.path.join(out, "raw")) else []

        code, text = suite("-DryRun")
        check(code == 0 and "98 steps" in text and not os.path.exists(out), "a dry run writes nothing" + ("" if code == 0 else ": " + text[-600:]))
        r = subprocess.run(ps + [os.path.join(HERE, "..", "run_bench.ps1"), "-Profile", "real", "-Scenarios", "coding,depth", "-Python", sys.executable, "-DryRun"], capture_output=True, text=True, stdin=subprocess.DEVNULL)
        check(r.returncode == 0 and "19 steps" in r.stdout, "run_bench.ps1 -Profile real starts it")
        r = subprocess.run(ps + [os.path.join(HERE, "..", "run_bench.ps1"), "-Profile", "real", "-Tokens", "9"], capture_output=True, text=True, stdin=subprocess.DEVNULL)
        check(r.returncode == 2 and "-Tokens has no effect" in r.stdout, "an option that it does not have is refused")
        plant("load")
        code, text = suite("-Scenarios", "synthetic")
        check(code == 7 and not raw(), "a first start that fails stops the suite (%s) %s" % (code, "" if code == 7 else text[-600:]))
        code, text = suite("-Scenarios", "coding", "-MaxMinutes", "1")
        check(code == 3 and not raw() and "not recorded" in text, "the first start is not recorded; no step fits behind it into one minute (%s)" % code)
        code, text = suite("-Scenarios", "coding", "-MaxMinutes", "1")
        check(code == 3 and len(raw()) == 1, "a call makes at least one step, and -MaxMinutes ends it there (%s, %d)" % (code, len(raw())))
        for kind in ("load", "cut", "vram"):
            plant(kind)
            code, text = suite("-Scenarios", "coding", "-MaxMinutes", "1")
            check("LEFT OUT" in text, "a run that went wrong (%s) is left out: %s" % (kind, next((x for x in text.splitlines() if "LEFT OUT" in x), text)))
            suite("-Scenarios", "coding", "-MaxMinutes", "1")
        code, text = suite("-UsageFile", use)
        check(code == 0, "all steps, one after the other (%s) %s" % (code, "" if code == 0 else text[-1500:]))
        names = raw()
        check(len(names) == 101 and sum(".a2" in x or ".a3" in x for x in names) >= 1, "98 good runs and the 3 that were left out (%d files)" % len(names))
        with open(os.path.join(out, "real.md"), encoding="utf-8") as fh:
            md = fh.read()
        with open(os.path.join(out, "real.json"), encoding="utf-8") as fh:
            js = json.load(fh)
        check(js["headline"]["runs"] == 9 and abs(js["headline"]["tokens_per_s"] - 100) < 0.1 and not js["not_run"] and len(js["left_out"]) == 3, "the report has every run (%s)" % js["headline"])
        check(all("## " + x in md for x in ("Real use", "Speed along", "By length", "Settings", "Sessions", "Short questions", "Fixed form", "Quality", "The series", "Conditions", "Runs that were left out")), "the report has every table")
        deep = [json.load(open(os.path.join(out, "raw", n), encoding="utf-8"))["requests"][1] for n in names if n.startswith("synthetic-depth")]
        check(len(deep) == 5 and all(x["cached_tokens"] > 10 * x["new_tokens"] or x["new_tokens"] < 4000 for x in deep), "the second message of the fixed form reads only what is new")
        check(js["same_tokens"][0] == js["same_tokens"][1] > 10 and ("+0.0 % (6)" in md or "-0.0 % (6)" in md), "the same text and seed are compared with each other (%s)" % js["same_tokens"])
        x = js["quality"][0]
        check(abs(x["top512_mean"] / x["whole_mean"] - 1) < 0.05, "KL from 512 tokens agrees with the whole rows (%.6f, %.6f)" % (x["top512_mean"], x["whole_mean"]))
        both = md + json.dumps(js) + "".join(open(os.path.join(out, "raw", n), encoding="utf-8").read() for n in names)
        check("somebody" not in both and os.environ.get("USERNAME", "??") not in both, "no folder and no account in the files")
        code, text = suite("-UsageFile", use)
        check(code == 0 and "0 to do" in text and len(raw()) == 101, "a second call has nothing to do")
        keep = os.environ.get("KEEP_REPORT")
        if keep:
            with open(keep, "w", encoding="utf-8") as fh:
                fh.write(md)
    print("test_real.py: %d failed" % len(fails))
    return 1 if fails else 0


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what in ("serve", "bench", "run", "score"):
        wrong = fault()
        sys.exit(serve(wrong) if what == "serve" else 1 if wrong else score() if what == "score" else report(what))
    sys.exit(tests())
