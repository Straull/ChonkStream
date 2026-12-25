"""Benchmarks of real use: coding, chats, documents, an agent with tools, long contexts. See bench/README.md, "Real use".

    python -I real.py plan   --out DIR [--only coding,depth] [--usage FILE]      the steps, one JSON line each, with their state
    python -I real.py step   --out DIR --id STEP --engine NC.EXE --ckpt MODEL     one step: one engine process, one raw file
    python    real.py report --out DIR                                            DIR/real.md and DIR/real.json from the raw files
    python -I real.py texts  [--repo ROOT]                                        checks the prompt texts, and what they share with
                                                                                  the texts behind the engine's statistics

`run_bench.ps1 -Profile real` calls these. Python 3.8 or later, standard library only (the quality table needs numpy).

A step is one start of the engine. Its raw file (raw/<step>.a<attempt>.json) has every number the tables use; its answers are
beside it (.answers.json). A step is done when it has a raw file whose "left_out" is empty. The rules for leaving a run out are in
`judge`: they look at the machine, never at a speed. A run that was left out is made again, three attempts at most, and named in
the report. The engine is never killed: it is asked to stop, and waited for.
"""
import argparse
import ctypes
import glob
import hashlib
import http.client
import json
import lzma
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TEXTS = os.path.join(HERE, "texts")
PROMPTS = os.path.join(HERE, "..", "prompts")
SCHEMA = "nc-real/1"
ATTEMPTS = 3
SCENARIOS = ("coding", "depth", "chat", "agent", "document", "settings", "everyday", "synthetic", "quality", "history", "beyond")
WINDOWS = ((1, 256), (257, 1024), (1025, 2048), (2049, 4096), (4097, 8192))
MAX20 = ["--vram-reserve-mb", "256"]
MTP = ["--mtp-spec", "on"]
DEPTHS = ("4K", "16K", "64K", "128K", "256K")
CODING = ("coding_cpp", "coding_python", "coding_js")
SEED = 20261225
NC_KEEP = ("NC_NVRTC", "NC_EXPFILE", "NC_EXPFILE2")          # every other NC_ variable is taken out of the engine's environment


# ---------------------------------------------------------------------------------------------------------------- the texts
def sha(b):
    return hashlib.sha256(b if isinstance(b, bytes) else b.encode("utf-8")).hexdigest()


class Texts:
    """The prompt texts, each checked against texts.json when it is read."""

    def __init__(self):
        with open(os.path.join(TEXTS, "texts.json"), encoding="utf-8") as fh:
            self.info = json.load(fh)["files"]
        self.cache = {}
        self.talk = json.loads(self.read("talk.json"))

    def read(self, name):
        if name not in self.cache:
            with open(os.path.join(TEXTS, name), "rb") as fh:
                b = fh.read()
            b = lzma.decompress(b) if name.endswith(".xz") else b
            if sha(b) != self.info[name]["sha256"]:
                raise SystemExit("real.py: %s is not the published text (SHA-256): the figures would not be comparable" % name)
            self.cache[name] = b.decode("utf-8")
        return self.cache[name]

    def depth(self, size):
        d = self.talk["depth"]
        e = d["sizes"][size]
        p = d["intro"] + self.read("source.txt.xz")[:e["cut"]] + d["last_file"] + d["ask"]
        if sha(p) != e["sha256"]:
            raise SystemExit("real.py: the prompt of %s tokens is not the published one" % size)
        return p

    def turns(self, k):
        """The user messages of a chat step."""
        if k in CODING:
            return [self.read(k + ".txt")]
        if k.startswith("depth_"):
            return [self.depth(k[6:])]
        if k.startswith("chat_"):
            return list(self.talk["chat"][k[5:]])
        if k == "document":
            q = self.talk["document"]["questions"]
            return [self.read("manual.txt.xz") + q[0]] + q[1:]
        if k.startswith("syn_"):
            d, c = self.talk["synthetic_depth"], self.read("source.txt.xz")
            return [c[:d["sizes"][k[4:]]["cut"]] + d["first"], c[d["more"][0]:d["more"][1]] + d["ask"]]
        with open(os.path.join(PROMPTS, k + ".txt"), encoding="utf-8") as fh:
            return [fh.read()]


# ---------------------------------------------------------------------------------------------------------------- the plan
def make_plan(only=(), usage=""):
    """Every step, the most important first: a stop at any point leaves whole tables with fewer runs. Phase 1 is everything at default
    settings. The steps with a fixed arena come after it (phase 2), because RAM may be freed for them, and default settings are
    measured on the PC as it is.

    Seeds: the runs of one text in coding, depth and agent have different seeds, so that nine runs are nine different answers and not three
    answers timed three times. The same seed gives the same tokens, so chat, document and history, which keep theirs, show how far the
    machine alone moves a figure, and each settings run has its twin at default settings with the same seed."""
    plan = []

    def add(scen, variant, text, rep, est, kind="chat", ram="default", opts=(), start="fresh", **kw):
        plan.append(dict(id="%s-%s-%s-r%d" % (scen, variant, text.replace("_", "-"), rep), scenario=scen, variant=variant, text=text, rep=rep,
                         kind=kind, ram=ram, opts=list(opts), start=start, est_s=est, phase=1 if ram == "default" else 2, **kw))

    depth_s = {"4K": 85, "16K": 90, "64K": 120, "128K": 175, "256K": 290}
    def coding(rep, c):
        add("coding", "default", c, rep, 140, max_tokens=8192, seed=SEED + CODING.index(c) + 100 * (rep - 1))

    for rep in (1, 2):
        for c in CODING:
            coding(rep, c)
        for d in DEPTHS:
            add("depth", "default", "depth_" + d, rep, depth_s[d], max_tokens=4096, seed=SEED + 10 + 100 * (rep - 1))
        for c in ("chat_walk", "chat_money"):
            add("chat", "default", c, rep, 150, max_tokens=4096, seed=SEED + 20)
        for c in ("agent_python", "agent_cpp"):
            add("agent", "default", c, rep, 480, kind="agent", max_tokens=4096, seed=SEED + 30 + 100 * (rep - 1))
        add("document", "default", "document", rep, 150, max_tokens=4096, seed=SEED + 40)

    def pairs(third, *variants):                             # the settings of one text back to back; the second time in the opposite order
        for rep, twin in ((1, 3), (2, 1)):                   # twin: the run of coding at default settings that has the same seed
            for c in CODING[::1 if rep == 1 else -1]:
                if third and rep == 1:
                    coding(3, c)                             # the third run of coding stands beside its twins
                for name, kw in variants[::1 if rep == 1 else -1]:
                    add("settings", name, c, rep, 135, max_tokens=8192, seed=SEED + CODING.index(c) + 100 * (twin - 1), **kw)

    pairs(True, ("mtp", dict(opts=MTP)), ("learnt", dict(start="learnt")))
    for d in DEPTHS:
        add("settings", "mtp", "depth_" + d, 1, depth_s[d], opts=MTP, max_tokens=4096, seed=SEED + 10)
    for c in ("chat_walk", "chat_money"):
        add("settings", "learnt", c, 1, 145, start="learnt", max_tokens=4096, seed=SEED + 20)
    for i, h in enumerate(("h_js", "h_c", "h_math", "h_science", "h_chat", "h_fr", "h_summary", "h_json", "h_poem", "h_advice")):
        add("everyday", "default", h, 1, 55, max_tokens=4096, seed=SEED + 50 + i)
    for i in range(5):
        for n in (512, 2048):
            add("synthetic", "pp%d" % n, "piece_%d" % (i + 1), 1, 32, kind="bench", ids=n, piece=i, tokens=128)
    for d in ("4K", "16K", "32K", "64K", "128K"):
        add("synthetic", "depth", "syn_" + d, 1, {"128K": 105, "64K": 70}.get(d, 45), max_tokens=256, seed=SEED + 60)
    add("beyond", "default", "depth_512K", 1, 420, opts=["--ctx", "524288"], max_tokens=2048, seed=SEED + 10)
    pairs(False, ("20", dict(ram="20", opts=MAX20)), ("20-mtp", dict(ram="20", opts=MAX20 + MTP)))
    for rep in (1, 2):
        for name, seed, effort in (("code", 1101, "high"), ("fr", 2203, "high"), ("story", 3307, "low"), ("math", 4409, "high")):
            add("history", "20-learnt", name, rep, 28, kind="run", ram="20", opts=MAX20, start="learnt", seed=seed, effort=effort, tokens=256)
    for t in ("prose", "code"):
        for kv in ("fp32", "fp8"):
            add("quality", kv, "quality_" + t, 1, 260, kind="score", ram="17", opts=MAX20)
    for s in plan:
        s["need_gib"] = need_gib(s["ram"])
        if s["start"] == "learnt" and not usage:
            s["not_run"] = "needs -UsageFile"
    return [s for s in plan if not only or s["scenario"] in only]


def need_gib(ram):
    """RAM that must be available before a run. Default settings: 20 GiB on a PC with 32, so that no run measures a PC full of other work."""
    return round(min(20.0, 0.65 * memory().total / 2.0 ** 30), 1) if ram == "default" else float(ram) + 3.5


def attempts(out, sid):
    r = []
    for p in sorted(glob.glob(os.path.join(glob.escape(os.path.join(out, "raw")), glob.escape(sid) + ".a[0-9].json"))):
        with open(p, encoding="utf-8") as fh:
            r.append(json.load(fh))
    return r


def state(out, step):
    a = attempts(out, step["id"])
    if any(not x["left_out"] for x in a):
        return "done"
    if step.get("not_run"):
        return "not run: " + step["not_run"]
    return "given up" if len(a) >= ATTEMPTS else "to do"


# ---------------------------------------------------------------------------------------------------------------- the machine
k32, nt = ctypes.WinDLL("kernel32", use_last_error=True), ctypes.WinDLL("ntdll")


class MemStatus(ctypes.Structure):
    _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in ("total", "avail", "tpage", "apage", "tvirt", "avirt", "ext")]


class ProcMem(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong), ("faults", ctypes.c_ulong)] + [(n, ctypes.c_size_t) for n in ("peak_ws", "ws", "a", "b", "c", "d", "commit", "peak_commit")]


def memory():
    m = MemStatus()
    m.len = ctypes.sizeof(m)
    k32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m


def peak_ram_gb(handle):
    m = ProcMem()
    m.cb = ctypes.sizeof(m)
    return round(m.peak_ws / 1e9, 2) if k32.K32GetProcessMemoryInfo(ctypes.c_void_p(int(handle)), ctypes.byref(m), m.cb) else None


def cpu_by_process():
    """{process id: CPU seconds}, from the system's own list: it needs no handle and no right."""
    size = 1 << 20
    while True:
        buf, got = ctypes.create_string_buffer(size), ctypes.c_ulong(0)
        st = nt.NtQuerySystemInformation(5, buf, size, ctypes.byref(got)) & 0xFFFFFFFF
        if st == 0:
            break
        if st != 0xC0000004:                                 # anything but "the buffer is too small"
            return {}
        size = max(size * 2, got.value + 65536)
    out, at = {}, 0
    while True:                                              # x64: UserTime 0x28, KernelTime 0x30, UniqueProcessId 0x50
        step = ctypes.c_ulong.from_buffer(buf, at).value
        user, kernel = ctypes.c_longlong.from_buffer(buf, at + 0x28).value, ctypes.c_longlong.from_buffer(buf, at + 0x30).value
        out[ctypes.c_ulonglong.from_buffer(buf, at + 0x50).value] = (user + kernel) * 1e-7
        if not step:
            return out
        at += step


class Cpu:
    """CPU seconds of the other programs since a moment: every process but idle, System, the engine and this one."""

    def __init__(self, engine_pid):
        self.mine = {0, 4, os.getpid(), engine_pid}
        self.t, self.c = time.perf_counter(), cpu_by_process()

    def seconds(self):
        now = cpu_by_process()
        return sum(max(0.0, v - self.c.get(p, 0.0)) for p, v in now.items() if p not in self.mine), time.perf_counter() - self.t


def gpu_now():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
                           capture_output=True, timeout=20, stdin=subprocess.DEVNULL)
        v = [x.strip() for x in r.stdout.decode("ascii", "replace").splitlines()[0].split(",")]
        return dict(name=v[0], driver=v[1], total_mib=int(v[2]), free_mib=int(v[3]), use=int(v[4]))
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return {}


# ---------------------------------------------------------------------------------------------------------------- the engine
class Bad(Exception):
    """The run gave no usable figure; the text is the reason."""


def command(engine):
    return [sys.executable, engine] if engine.endswith(".py") else [engine]        # .py: the stand-in of the tests


def engine_env():
    return {k: v for k, v in os.environ.items() if (not k.upper().startswith("NC_") or k.upper() in NC_KEEP) and k.upper() != "CUDA_CACHE_PATH"}


def common(a, step):
    o = list(step["opts"])
    if step["ram"] != "default":
        o += ["--ram-gb", step["ram"]]
    for k, v in (("--expfile", a.expfile), ("--expfile2", a.expfile2)):
        if v != "auto" or (k == "--expfile2" and a.expfile not in ("auto", "off")):      # a path for the first file turns the second off
            o += [k, v]
    return o


def note_pid(a, p):
    with open(os.path.join(a.out, "work", "engine.pid"), "w") as fh:
        fh.write(str(p.pid))


def wait_end(p, *files):
    """(exit code, peak RAM), or (None, None) when the engine still runs. It is never killed."""
    try:
        p.wait(900)
    except subprocess.TimeoutExpired:
        print("real.py: the engine (process %d) still runs 15 minutes later. It is left alone." % p.pid, flush=True)
        return None, None
    for x in files:
        x.close()
    return p.returncode, peak_ram_gb(p._handle)


def last_line(t):
    v = [x for x in t.splitlines() if x.strip()]
    return clean(v[-1])[:300] if v else "no message"


class Server:
    """One `nc serve`, for one step."""

    def __init__(self, a, step, work, usage):
        data = os.path.join(work, "data")                    # never the data folder of the user, and never that of the run before
        shutil.rmtree(data, ignore_errors=True)
        os.makedirs(data, exist_ok=True)
        self.err_path = os.path.join(work, "engine.err")
        self.err = open(self.err_path, "wb")
        self.t0 = time.perf_counter()
        self.p = subprocess.Popen(command(a.engine) + ["serve", "--ckpt", a.ckpt, "--config", "off", "--port", "0", "--data-dir", data, "--workspace-dir", "off",
                                                       "--request-log", "off", "--record", "off", "--usage", usage, "--quit-on-stdin"] + common(a, step),
                                  stdin=subprocess.PIPE, stdout=self.err, stderr=self.err, cwd=work, env=engine_env())
        note_pid(a, self.p)
        self.port = None

    def log(self):
        with open(self.err_path, "rb") as fh:
            return fh.read().decode("utf-8", "replace")

    def ready(self, limit=600):
        while time.perf_counter() - self.t0 < limit:
            m = re.search(r"^serve: http://127\.0\.0\.1:(\d+)/", self.log(), re.M)
            if m:
                self.port = int(m.group(1))
                return time.perf_counter() - self.t0
            if self.p.poll() is not None:
                raise Bad("the engine ended while it was loading: %s" % last_line(self.log()))
            time.sleep(0.1)
        raise Bad("the engine was not ready after %d s" % limit)

    def health(self):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            c.request("GET", "/health")
            h = json.loads(c.getresponse().read())
            return {k: h.get(k) for k in ("version", "context_length", "engine")}
        except (OSError, ValueError, http.client.HTTPException) as e:
            raise Bad("no answer from /health: %s" % e)
        finally:
            c.close()

    def ask(self, messages, limit, **opts):
        """One streamed answer: the message for the conversation, and every time that a client can see."""
        data = json.dumps(dict(opts, messages=messages, stream=True, stream_options={"include_usage": True}), ensure_ascii=False).encode("utf-8")
        before = (self.health()["engine"] or {}).get("tokens_generated", 0)
        samples, stop = [], threading.Event()

        def poll():                                          # the engine's own count and clock, four times a second
            while not stop.wait(0.25):
                try:
                    e = self.health()["engine"] or {}
                except Bad:
                    continue
                s = [e.get(k, 0) for k in ("uptime_ms", "tokens_generated", "ssd_loads", "expert_lookups")]
                s[1] -= before
                if s[1] > 0 and (not samples or s != samples[-1]):
                    samples.append(s)

        conn = http.client.HTTPConnection("127.0.0.1", self.port)
        hit = []

        def give_up():                                       # the server ends the answer by itself when the client is gone
            hit.append(1)
            if conn.sock:
                conn.sock.shutdown(socket.SHUT_RDWR)

        watch, th = threading.Timer(limit, give_up), threading.Thread(target=poll, daemon=True)
        stamps, text, think, calls, end, t_answer, done = [], [], [], [], {}, None, False
        cpu = Cpu(self.p.pid)
        watch.start()
        th.start()
        t0 = now = time.perf_counter()
        try:
            conn.request("POST", "/v1/chat/completions", data, {"Content-Type": "application/json", "Connection": "close"})
            r = conn.getresponse()
            if r.status != 200:
                raise Bad("the server answered %d: %s" % (r.status, r.read().decode("utf-8", "replace")[:300]))
            while not done:
                line = r.readline()
                now = time.perf_counter()
                if not line:
                    break
                if not line.startswith(b"data: "):
                    continue
                if line.strip() == b"data: [DONE]":
                    done = True
                    continue
                j = json.loads(line[6:])
                if "error" in j:
                    raise Bad("the server ended the answer: %s" % j["error"].get("message"))
                for k in ("usage", "recipe", "system_fingerprint"):
                    end[k] = j.get(k) or end.get(k)
                for ch in j.get("choices", []):
                    d = ch.get("delta") or {}
                    end["finish"] = ch.get("finish_reason") or end.get("finish")
                    if d.get("reasoning_content"):
                        think.append(d["reasoning_content"])
                    if d.get("content"):
                        text.append(d["content"])
                    for c in d.get("tool_calls") or []:
                        fun = c.get("function") or {}
                        if "id" in c:
                            calls.append(dict(id=c["id"], name=fun.get("name", ""), arguments=fun.get("arguments") or ""))
                        elif calls:
                            calls[-1]["arguments"] += fun.get("arguments") or ""
                    if d.get("reasoning_content") or d.get("content") or d.get("tool_calls"):
                        stamps.append(now)
                        if t_answer is None and not d.get("reasoning_content"):
                            t_answer = now
        except (OSError, http.client.HTTPException, ValueError) as e:
            if not hit:
                raise Bad("%s: %s" % (type(e).__name__, e))
        finally:
            watch.cancel()
            other, wall = cpu.seconds()
            stop.set()
            conn.close()
            th.join()
        if not done:
            raise Bad("no complete answer after %d s" % limit if hit else "the connection ended before the end of the answer")
        msg = {"role": "assistant", "content": "".join(text)}
        if think:
            msg["reasoning_content"] = "".join(think)
        if calls:
            msg["content"] = msg["content"] or None
            msg["tool_calls"] = [{"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}} for c in calls]
        u, rec = end.get("usage") or {}, end.get("recipe") or {}
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        return msg, dict(
            prompt_tokens=u.get("prompt_tokens", 0), cached_tokens=cached, new_tokens=u.get("prompt_tokens", 0) - cached, completion_tokens=u.get("completion_tokens", 0),
            reasoning_tokens=(u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0), finish=end.get("finish"),
            first_token_s=round(stamps[0] - t0, 4) if stamps else None, first_answer_s=round(t_answer - t0, 4) if t_answer else None, total_s=round(now - t0, 4),
            arrivals_ms=[round((x - stamps[0]) * 1e3, 1) for x in stamps], samples=samples, other_cpu_s=round(other, 2), wall_s=round(wall, 2), engine=u.get("engine") or {},
            seed=opts.get("seed"), prompt_hash=rec.get("prompt_ids_hash"), output_hash=rec.get("output_ids_hash"), fingerprint=end.get("system_fingerprint"),
            tool_calls=[c["name"] for c in calls])

    def close(self):
        try:
            self.p.stdin.write(b"quit\n")
            self.p.stdin.close()
        except OSError:
            pass
        return wait_end(self.p, self.err)


# ---------------------------------------------------------------------------------------------------------------- the kinds of step
def do_chat(a, step, work, usage, res, answers):
    turns, msgs = Texts().turns(step["text"]), []
    srv = Server(a, step, work, usage)
    try:
        res["load_s"] = round(srv.ready(), 2)
        res["health"] = srv.health()
        for i, t in enumerate(turns):
            msgs.append({"role": "user", "content": t})
            opts = dict(max_tokens=step["max_tokens"], seed=step["seed"] + 1000 * i)
            if step["text"].startswith("syn_"):              # the same effort for both: it stands at the head of the prompt, and a change makes the engine read all again
                opts.update(max_tokens=step["max_tokens"] if i else 32, reasoning_effort="low")       # the first answer only marks the depth
            m, q = srv.ask(msgs, max(900, 6 * step["est_s"]), **opts)
            res["requests"].append(dict(q, turn=i + 1))
            msgs.append(m)
        res["health_end"] = srv.health()
    finally:
        answers["messages"] = [m if m["role"] == "assistant" else {"role": "user", "sha256": sha(m["content"]), "chars": len(m["content"])} for m in msgs]
        res["exit_code"], res["peak_ram_gb"] = srv.close()
        res["log"] = clean(srv.log())[-6000:]


FILE = {"type": "string", "description": "path of the file, as list_files gives it"}


def fn(name, about, need, **props):
    return {"type": "function", "function": {"name": name, "description": about, "parameters": {"type": "object", "properties": props, "required": need}}}


TOOLS = [
    fn("list_files", "Lists the files of the project with their number of lines.", []),
    fn("read_file", "Reads a file, or a part of it when first_line and last_line are given. At most 400 lines at once.", ["path"], path=FILE,
       first_line={"type": "integer", "description": "from 1"}, last_line={"type": "integer", "description": "the last line, included"}),
    fn("search", "Finds a text in all files. Gives the file, the number and the content of every line that has it, 60 at most.", ["text"],
       text={"type": "string", "description": "the text, upper and lower case as written"}),
    fn("replace_text", "Replaces one passage. old_text must stand in the file exactly once.", ["path", "old_text", "new_text"], path=FILE,
       old_text={"type": "string", "description": "the passage as it is now"}, new_text={"type": "string", "description": "the passage as it will be"}),
    fn("write_file", "Writes a whole file, new or existing.", ["path", "content"], path=FILE, content={"type": "string", "description": "the whole text"}),
    fn("check_file", "Reads a Python file without running it and reports the first syntax error.", ["path"], path=FILE)]


class Project:
    """The project of the agent, in memory only. Nothing that the model writes is run, or saved outside the answers file."""

    def __init__(self, bundle):
        p = re.split(r"^===== file: (.+) =====\n", bundle, flags=re.M)
        self.files, self.changed = dict(zip(p[1::2], p[2::2])), set()

    def call(self, name, raw):
        try:
            args = json.loads(raw or "{}")
            if name not in [t["function"]["name"] for t in TOOLS] or not isinstance(args, dict):
                return "Error: there is no such tool, or its arguments are not an object."
            if "path" in args and name != "write_file" and args["path"] not in self.files:
                return "Error: there is no file %s." % args["path"]
            return getattr(self, "t_" + name)(**args)
        except (ValueError, TypeError, AttributeError) as e:
            return "Error: %s" % e

    def t_list_files(self):
        return "\n".join("%s  %d lines" % (p, t.count("\n")) for p, t in sorted(self.files.items()))

    def t_read_file(self, path, first_line=1, last_line=None):
        v = self.files[path].rstrip("\n").split("\n")
        a = max(1, int(first_line))
        b = min(len(v), int(last_line or len(v)), a + 399)
        return "%s, lines %d to %d of %d\n%s" % (path, a, b, len(v), "\n".join(v[a - 1:b]))

    def t_search(self, text):
        r = ["%s:%d: %s" % (p, i, x[:200]) for p, t in sorted(self.files.items()) for i, x in enumerate(t.split("\n"), 1) if text and text in x]
        return "\n".join(r[:60]) or "Not found."

    def t_replace_text(self, path, old_text, new_text):
        n = self.files[path].count(old_text) if old_text else 0
        if n != 1:
            return "Error: old_text stands %d times in %s. Nothing was changed." % (n, path)
        self.files[path] = self.files[path].replace(old_text, new_text)
        self.changed.add(path)
        return "Changed."

    def t_write_file(self, path, content):
        self.files[path] = content + ("" if content.endswith("\n") else "\n")
        self.changed.add(path)
        return "Written: %d lines." % self.files[path].count("\n")

    def t_check_file(self, path):
        if not path.endswith(".py"):
            return "Only Python files can be checked."
        try:
            compile(self.files[path], path, "exec", dont_inherit=True)   # read and compiled, never run
            return "No syntax error."
        except SyntaxError as e:
            return "Error in line %s: %s" % (e.lineno, e.msg)


AGENT_ANSWERS, AGENT_SECONDS = 45, 420


def do_agent(a, step, work, usage, res, answers):
    tx = Texts()
    talk, proj = tx.talk["agent"], Project(tx.read(step["text"] + ".txt"))
    msgs, n, turn, why = [{"role": "system", "content": talk["system"]}], 0, 0, "every request was answered"
    srv = Server(a, step, work, usage)
    try:
        res["load_s"] = round(srv.ready(), 2)
        res["health"] = srv.health()
        t0 = time.perf_counter()
        for turn, t in enumerate(talk[step["text"][6:]], 1):
            msgs.append({"role": "user", "content": t})
            calls = [None]
            while calls:
                if n >= AGENT_ANSWERS or time.perf_counter() - t0 > AGENT_SECONDS:
                    why = "the limit of %s was reached" % ("%d answers" % AGENT_ANSWERS if n >= AGENT_ANSWERS else "%d s" % AGENT_SECONDS)
                    break
                m, q = srv.ask(msgs, 900, tools=TOOLS, max_tokens=step["max_tokens"], seed=step["seed"] + n)
                n += 1
                res["requests"].append(dict(q, turn=turn))
                msgs.append(m)
                calls = m.get("tool_calls") or []
                msgs += [{"role": "tool", "tool_call_id": c["id"], "content": proj.call(c["function"]["name"], c["function"]["arguments"])} for c in calls]
            if calls:
                break
        res["session_s"], res["health_end"] = round(time.perf_counter() - t0, 2), srv.health()
    finally:
        res["ended"], res["user_turns"], res["files_changed"], answers["messages"] = why, turn, sorted(proj.changed), msgs
        res["exit_code"], res["peak_ram_gb"] = srv.close()
        res["log"] = clean(srv.log())[-6000:]


def do_command(a, step, work, usage, res, answers):
    """nc bench (the fixed form), nc run (the series of the earlier versions), nc score (the quality table)"""
    js, ids, tx = os.path.join(work, "report.json"), os.path.join(work, "p.ids"), Texts()
    if step["kind"] == "bench":
        with open(ids, "w") as fh:
            fh.write(",".join(map(str, json.loads(tx.read("synthetic.json"))["pieces"][step["piece"]][:step["ids"]])))
        cmd = ["bench", "--ids-file", ids, "--tokens", str(step["tokens"]), "--json", js]
    elif step["kind"] == "run":
        cmd = ["run", "--prompt-file", os.path.join(PROMPTS, step["text"] + ".txt"), "--seed", str(step["seed"]), "--effort", step["effort"],
               "--max-tokens", str(step["tokens"]), "--json", js]
    else:
        with open(ids, "w") as fh:
            fh.write(tx.read(step["text"] + ".ids"))
        npz, pos = os.path.join(a.out, "work", "%s_%s.npz" % (step["text"], step["variant"])), os.path.join(work, "pos.txt")
        with open(pos, "w") as fh:
            fh.write(",".join(str(i) for i in range(63, 8191, 128)))
        cmd = ["score", "--ids-file", ids, "--out", npz, "--kv", step["variant"], "--iq", step["variant"], "--topk", "512", "--full-pos", pos]
    out, err = os.path.join(work, "engine.out"), os.path.join(work, "engine.err")
    with open(out, "wb") as o, open(err, "wb") as e:
        p = subprocess.Popen(command(a.engine) + cmd + ["--ckpt", a.ckpt, "--config", "off", "--usage", usage] + common(a, step),
                             stdin=subprocess.DEVNULL, stdout=o, stderr=e, cwd=work, env=engine_env())
        note_pid(a, p)
        res["exit_code"], res["peak_ram_gb"] = wait_end(p)
    with open(out, encoding="utf-8", errors="replace") as o, open(err, encoding="utf-8", errors="replace") as e:
        answers["stdout"], res["log"] = clean(o.read()), clean(e.read())[-6000:]
    if res["exit_code"] != 0:
        raise Bad("the engine said: %s" % last_line(res["log"]))
    if step["kind"] == "score":
        res["score"] = next((x for x in answers["stdout"].splitlines() if x.startswith("score:")), "").split(" -> ")[0]
        return
    with open(js, encoding="utf-8") as fh:
        j = json.load(fh)
    if j.get("status") not in (None, "ok"):
        raise Bad("the engine reports: %s" % ", ".join(j.get("status_reasons") or [str(j["status"])]))
    w = [(j.get("windows") or {}).get(k) or {} for k in ("prefill", "generation")]
    res["run"] = dict({k: j.get(k) for k in ("prompt_tokens", "generated_tokens", "prefill_tps", "gen_tps", "ttft_s", "load_s", "stop_reason", "reasoning_tokens")},
                      ids_sha256=sha(",".join(map(str, j.get("generated_ids") or []))), arena_gb=(j.get("effective") or {}).get("ram_arena_gb"),
                      other_cpu_s=sum(x.get("foreign_other_s") or 0 for x in w), wall_s=sum(x.get("wall_s") or 0 for x in w))


# ---------------------------------------------------------------------------------------------------------------- one step
def judge(res, busy_cores):
    """Why a run is left out. These rules were written before the first run, and none looks at a speed or a waiting time."""
    why = list(res["left_out"])
    if res.get("exit_code") != 0:
        why.append("the engine ended with exit code %s" % res.get("exit_code"))
    if any(q["engine"].get("stopped_by") == "vram" for q in res["requests"]):
        why.append("other programs held the graphics memory that the context needed")
    if res["step"]["kind"] == "score":                       # no speed is taken from it: a busy machine changes nothing
        return why
    parts = res["requests"] or ([res["run"]] if res.get("run") else [])
    wall, other = sum(x["wall_s"] for x in parts), sum(x["other_cpu_s"] for x in parts)
    res["other_cores"] = round(other / wall, 2) if wall else None
    if wall and other / wall > busy_cores:
        why.append("disturbed: other programs used %.1f processor cores on average" % (other / wall))
    if res["kernels_compiled"]:
        why.append("%d GPU programs were compiled during the run" % res["kernels_compiled"])
    return why


def clean(t):
    """No account, computer or folder in a file that may be shared."""
    t = re.sub(r"(?<![A-Za-z0-9])[A-Za-z]:(?:\\\\|\\|/)[^\"'\r\n<>|*?]*[\\/]", "<path>/", t)
    for n in {os.environ.get("USERNAME", ""), os.environ.get("COMPUTERNAME", ""), os.path.basename(os.environ.get("USERPROFILE", ""))}:
        if len(n) >= 3:
            t = re.sub(re.escape(n), "<name>", t, flags=re.I)
    return t


def kernels(engine):
    return sum(len(fs) for _, _, fs in os.walk(os.path.join(os.path.dirname(engine), "kernel-cache")))


def write_json(path, obj):
    with open(path + ".tmp", "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n")
    os.replace(path + ".tmp", path)


def file_sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def machine(a):
    import winreg
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
        cpu = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    g = gpu_now()
    return dict(schema="nc-real-env/1", engine_sha256=file_sha(a.engine), gpu=g.get("name"), driver=g.get("driver"), vram_mib=g.get("total_mib"), cpu=cpu,
                ram_gib=round(memory().total / 2.0 ** 30, 1), windows=sys.getwindowsversion().build, busy_cores=a.busy_cores,
                expert_files=[x if x in ("auto", "off") else "given" for x in (a.expfile, a.expfile2)], usage_sha256=file_sha(a.usage) if a.usage else None)


def same_folder(a):
    """One output folder belongs to one program on one machine."""
    envf, env = os.path.join(a.out, "env.json"), machine(a)
    if os.path.exists(envf):
        with open(envf, encoding="utf-8") as fh:
            old = json.load(fh)
        for k in ("engine_sha256", "gpu", "driver", "busy_cores", "expert_files", "usage_sha256"):
            if old.get(k) != env[k] and not (k == "usage_sha256" and None in (old.get(k), env[k])):
                raise SystemExit("real.py: this output folder was begun with another %s: give a new one" % k)
        env["usage_sha256"] = env["usage_sha256"] or old.get("usage_sha256")
    write_json(envf, env)


def run_step(a):
    for d in ("raw", os.path.join("work", "step")):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    if a.id == "warmup":                                     # unrecorded: the GPU programs are compiled, the driver and the files are awake
        step = dict(id="warmup", kind="chat", text="depth_4K", ram="default", opts=MTP, start="fresh", est_s=60, need_gib=16.0, max_tokens=200, seed=1)
    else:
        step = next((s for s in make_plan(usage=a.usage) if s["id"] == a.id), None)
        if not step or state(a.out, step) != "to do":
            print("%s: %s" % (a.id, state(a.out, step) if step else "there is no such step"))
            return 0 if step else 2
    ram = memory().avail / 2.0 ** 30
    if ram < step["need_gib"] and not a.no_checks:
        print("%s: NOT STARTED, %.1f GiB of RAM available, %.1f needed" % (step["id"], ram, step["need_gib"]))
        return 4
    gpu = gpu_now()
    for _ in range(30):                                      # the figure is an average that may still hold the run before
        if (gpu.get("use") or 0) < 30 or a.no_checks:
            break
        time.sleep(2)
        gpu = gpu_now()
    else:
        print("%s: NOT STARTED, another program uses the graphics card (%d %%)" % (step["id"], gpu["use"]))
        return 4
    same_folder(a)
    work = os.path.join(a.out, "work", "step")
    usage = os.path.join(work, "usage.bin")
    for p in (usage, usage + ".tmp", os.path.join(work, "report.json")):
        if os.path.exists(p):
            os.remove(p)
    if step["start"] == "learnt":
        with open(a.usage, "rb") as src, open(usage, "wb") as dst:
            dst.write(src.read())
    n, k0, t0 = len(attempts(a.out, step["id"])) + 1, kernels(a.engine), time.perf_counter()
    res = dict(schema=SCHEMA, step=step, attempt=n, started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), ram_available_gib=round(ram, 2),
               gpu_before={k: gpu.get(k) for k in ("free_mib", "use")}, requests=[], left_out=[])
    answers = {}
    try:
        dict(chat=do_chat, agent=do_agent).get(step["kind"], do_command)(a, step, work, usage, res, answers)
    except Bad as e:
        res["left_out"].append(clean(str(e)))
    res["wall_s"], res["kernels_compiled"] = round(time.perf_counter() - t0, 1), kernels(a.engine) - k0
    if res.get("exit_code") is None:
        print("%s: the engine still runs; nothing was recorded" % step["id"])
        return 6
    os.remove(os.path.join(a.out, "work", "engine.pid"))
    if step["id"] == "warmup":
        print("start that is not recorded: %.0f s, %d GPU programs compiled%s" % (res["wall_s"], res["kernels_compiled"], "; " + res["left_out"][0] if res["left_out"] else ""))
        return 5 if res["left_out"] else 0
    res["left_out"] = judge(res, a.busy_cores)
    base = os.path.join(a.out, "raw", "%s.a%d" % (step["id"], n))
    write_json(base + ".answers.json", answers)
    write_json(base + ".json", res)
    print("%s: %s; %.0f s%s" % (step["id"], short(res), res["wall_s"], "; LEFT OUT: " + "; ".join(res["left_out"]) if res["left_out"] else ""))
    return 5 if res["left_out"] else 0


# ---------------------------------------------------------------------------------------------------------------- figures of a run
def median(v):
    s = sorted(v)
    return None if not s else s[len(s) // 2] if len(s) % 2 else (s[len(s) // 2 - 1] + s[len(s) // 2]) / 2


def percentile(v, p):
    s = sorted(v)
    return s[min(len(s) - 1, max(0, math.ceil(p * len(s)) - 1))] if s else None


def pooled(qs):
    """Tokens after the first of every answer, divided by the time that all of them took."""
    t = sum(q["engine"].get("generation_ms", 0) for q in qs) / 1e3
    return sum(max(0, q["completion_tokens"] - 1) for q in qs) / t if t else None


def waited(qs):
    """All tokens of the answers by all the time from sending a request to its end, reading the prompt included, by the client's clock."""
    t = sum(q["total_s"] for q in qs)
    return sum(q["completion_tokens"] for q in qs) / t if t else None


def by_client(qs):
    """The generation speed as the client saw it, from the first piece of text to the last: it checks the engine's own figure."""
    t = sum(q["arrivals_ms"][-1] for q in qs if q["arrivals_ms"]) / 1e3
    return sum(max(0, q["completion_tokens"] - 1) for q in qs) / t if t else None


def cut(qs):
    return sum(q["finish"] == "length" for q in qs)


def twin(r):
    """What two runs must share to have the same tokens: the text and the seed."""
    return r["step"]["text"], r["step"].get("seed")


def prompt_rate(q):
    return q["new_tokens"] * 1e3 / q["engine"]["prompt_ms"] if q["engine"].get("prompt_ms") else None


def window(q, a, b):
    """Tokens/s between two counts of generated tokens, by the engine's own clock; None when the answer was shorter."""
    s = [x for x in q["samples"] if a <= x[1] <= b]
    if q["completion_tokens"] < b or len(s) < 2 or s[-1][1] - s[0][1] < 0.7 * (b - a):
        return None
    return (s[-1][1] - s[0][1]) * 1e3 / max(1, s[-1][0] - s[0][0])


def pauses(q):
    """ms between two pieces of text that a reader sees; pieces less than 1 ms apart are one."""
    v = q["arrivals_ms"]
    return [b - a for a, b in zip(v, v[1:]) if b - a >= 1.0]


def ssd(qs):
    n = sum(q["completion_tokens"] for q in qs)
    return sum(q["engine"].get("ssd_loads", 0) for q in qs) / n if n else None


def num(x, d=1):
    return "-" if x is None else "{:,.{}f}".format(x, d)


def span(v, d=1):
    v = [x for x in v if x is not None]
    if not v:
        return "-"
    return num(median(v), d) if num(min(v), d) == num(max(v), d) else "%s [%s to %s]" % (num(median(v), d), num(min(v), d), num(max(v), d))


def short(r):
    q = r["requests"]
    if q:
        return "%d answer%s, %d tokens at %s tokens/s, first token after %s s" % (len(q), "" if len(q) == 1 else "s", sum(x["completion_tokens"] for x in q), num(pooled(q)), num(q[0]["first_token_s"], 2))
    if r.get("run"):
        return "prompt %s, generation %s tokens/s" % (num(r["run"]["prefill_tps"]), num(r["run"]["gen_tps"]))
    return r.get("score") or "no figure"


# ---------------------------------------------------------------------------------------------------------------- the quality table
def quality(out, text):
    """The FP8 attention cache (the default) against fp32 caches on one text, in the form of the KL tables of other engines."""
    import numpy as np
    files = [os.path.join(out, "work", "%s_%s.npz" % (text, k)) for k in ("fp32", "fp8")]
    if not all(os.path.exists(p) for p in files):
        return None
    z = []
    for p in files:
        with np.load(p, allow_pickle=False) as x:
            z.append({k: x[k] for k in ("ids", "topk_ids", "topk_logits", "logsumexp", "logprob_target", "full_logits", "full_pos")})
    if not np.array_equal(z[0]["ids"], z[1]["ids"]) or not np.array_equal(z[0]["full_pos"], z[1]["full_pos"]):
        raise SystemExit("real.py: the two score files of %s do not belong together" % text)
    top, val, lse, tgt = ([x[k] for x in z] for k in ("topk_ids", "topk_logits", "logsumexp", "logprob_target"))
    n = len(tgt[0])
    kl, rest = np.zeros(n), np.zeros(n)
    for i in range(n):
        _, a, b = np.intersect1d(top[0][i], top[1][i], assume_unique=True, return_indices=True)
        p, q = val[0][i][a].astype(float) - lse[0][i], val[1][i][b].astype(float) - lse[1][i]
        rp, rq = max(1e-12, 1 - np.exp(p).sum()), max(1e-12, 1 - np.exp(q).sum())
        kl[i], rest[i] = max(0.0, (np.exp(p) * (p - q)).sum() + rp * math.log(rp / rq)), rp
    whole = []
    for a, b in zip(z[0]["full_logits"].astype(float), z[1]["full_logits"].astype(float)):
        p, q = a - np.logaddexp.reduce(a), b - np.logaddexp.reduce(b)
        whole.append((np.exp(p) * (p - q)).sum())
    same = (top[0][:, 0] == top[1][:, 0]).astype(float)
    five = np.array([len(set(a) & set(b)) / 5 for a, b in zip(top[0][:, :5].tolist(), top[1][:, :5].tolist())])
    parts = {}
    for name, first in (("all", 0), ("late", 2048)):
        k = n - first
        if k < 2:
            continue
        se = lambda v: float(np.std(v[first:], ddof=1) / math.sqrt(k))
        mean = lambda v: float(v[first:].mean())
        ppl = [math.exp(-mean(t)) for t in tgt]
        parts[name] = dict(positions=k, ppl=ppl, ppl_se=[ppl[0] * se(tgt[0]), ppl[1] * se(tgt[1])], ln_ratio=mean(tgt[0] - tgt[1]), ln_ratio_se=se(tgt[0] - tgt[1]), kl_mean=mean(kl), kl_se=se(kl),
                           kl_max=float(kl[first:].max()), kl_pct={str(p): float(np.percentile(kl[first:], p)) for p in (50, 90, 99, 99.9)}, top1=mean(same), top1_se=se(same), top5=mean(five))
    return dict(text=text[8:], parts=parts, rest_mean=float(rest.mean()), whole_rows=len(whole), whole_mean=float(np.mean(whole)), top512_mean=float(kl[z[0]["full_pos"]].mean()))


# ---------------------------------------------------------------------------------------------------------------- the report
NAMES = {"coding_cpp": "coding, C++", "coding_python": "coding, Python", "coding_js": "coding, JavaScript", "chat_walk": "chat in English, 6 questions", "chat_money": "chat in French, 6 questions",
         "document": "a manual, 4 questions", "agent_python": "agent with tools, Python project", "agent_cpp": "agent with tools, C++ project"}
LABEL = {"default": "default settings, fresh installation", "learnt": "default settings, learnt statistics", "mtp": "default settings, speculative head on",
         "20": "`--ram-gb 20 --vram-reserve-mb 256`", "20-mtp": "`--ram-gb 20 --vram-reserve-mb 256`, speculative head on"}


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] + [""]


def first_common(hashes):
    """True when every run gave the same answers, as far as the shorter one goes (a session can end at its time limit)."""
    return all(x == y for h in hashes[1:] for x, y in zip(hashes[0], h))


def limit_note(q, limit):
    """how many of the answers were cut at the limit, and how many of these had not begun with what the user sees"""
    n, silent = cut(q), sum(x["finish"] == "length" and not x["first_answer_s"] for x in q)
    s = "%s of the %d answers %s cut at %s tokens" % (("All" if n == len(q) else n, len(q), "was" if n == 1 else "were", num(limit, 0)) if n else ("None", len(q), "was", num(limit, 0)))
    return s + (", %s still in the thinking: no word of the answer itself had come." % ("all" if silent == n else silent) if silent else ".")


def unanswered(q):
    """questions of a session whose last answer was cut in the thinking: the session goes on, but the user got no word"""
    last = {x["turn"]: x for x in q}
    return sum(x["finish"] == "length" and not x["first_answer_s"] for x in last.values()), len(last)


def report(out):
    with open(os.path.join(out, "env.json"), encoding="utf-8") as fh:
        env = json.load(fh)
    plan, good, bad, todo = make_plan(usage="given"), {}, [], []
    for s in plan:
        at = attempts(out, s["id"])
        bad += [x for x in at if x["left_out"]]
        ok = next((x for x in at if not x["left_out"]), None)
        if ok:
            good.setdefault((s["scenario"], s["variant"]), []).append(ok)
        else:
            todo.append(s["id"])

    def runs(scen, var="default", text=""):
        return [r for r in good.get((scen, var), []) if r["step"]["text"].startswith(text)]

    def asked(rs):
        return [q for r in rs for q in r["requests"]]

    L, J = [], {"schema": "nc-real-report/1", "env": env, "headline": None}
    c = runs("coding")
    if c:
        q, by = asked(c), [pooled(r["requests"]) for r in c]
        J["headline"] = h = dict(tokens_per_s=round(pooled(q), 2), runs=len(c), of=9, slowest_run=round(min(by), 2), fastest_run=round(max(by), 2), first_token_s=round(median([x["first_token_s"] for x in q]), 2),
                                 generated=sum(x["completion_tokens"] for x in q), thinking=sum(x["reasoning_tokens"] for x in q), cut_at_limit=cut(q), with_waiting=round(waited(q), 2),
                                 by_client=round(by_client(q) or 0, 2), request_s=round(median([x["total_s"] for x in q]), 2), ram_available_gib=round(median([r["ram_available_gib"] for r in c]), 1), prompt_tokens=[min(x["prompt_tokens"] for x in q), max(x["prompt_tokens"] for x in q)])
        L += ["**%s tokens/s in real coding work** (%d of 9 runs, %s to %s): prompts of %s to %s tokens, answers of %s tokens on average, %.0f %% of them thinking, first token after %s s. "
              "Default settings, a fresh installation without learnt statistics, speculative head off, %s GiB of RAM available before a run." % (num(h["tokens_per_s"]), h["runs"], num(h["slowest_run"]), num(h["fastest_run"]),
              num(h["prompt_tokens"][0], 0), num(h["prompt_tokens"][1], 0), num(h["generated"] / h["runs"], 0), 100.0 * h["thinking"] / max(1, h["generated"]), num(h["first_token_s"]), num(h["ram_available_gib"])), "",
              "A whole request took %s s (median); with the reading of the prompt that is %s tokens/s. %s %s." % (
                  num(h["request_s"], 0), num(h["with_waiting"]), limit_note(q, 8192),
                  "Every run had its own seed" if len({twin(r) for r in c}) == len(c) else "Some runs share a seed"), ""]
        J["other_work"] = other = [[what, round(pooled(asked(rs)), 2)] for what, rs in (("chats", runs("chat")), ("agents", runs("agent")), ("a manual of 56,000 tokens", runs("document")),
                                   ("behind 128K tokens", runs("depth", "default", "depth_128K")), ("behind 256K tokens", runs("depth", "default", "depth_256K"))) if rs and pooled(asked(rs))]
        if other:
            L += ["Other work, same settings, generation tokens/s: %s." % ", ".join("%s %s" % (k, num(v)) for k, v in other), ""]
    rows = []
    for t in NAMES:
        rs = runs(t.split("_")[0], "default", t)
        if rs:
            q, one = asked(rs), rs[0]["requests"]
            p = [x for y in q for x in pauses(y)]
            size = [x["prompt_tokens"] for x in one]
            rows.append([NAMES[t], len(rs), len(one), num(size[0], 0) + (" to " + num(max(size), 0) if len(size) > 1 else ""), num(sum(x["completion_tokens"] for x in one), 0),
                         span([r["requests"][0]["first_token_s"] for r in rs], 2), span([x["first_token_s"] for r in rs for x in r["requests"][1:]], 2), span([x["first_answer_s"] for x in q]),
                         span([pooled(r["requests"]) for r in rs]), span([waited(r["requests"]) for r in rs]), "%d of %d" % (cut(q), len(q)), "%s / %s / %s" % (num(median(p), 0), num(percentile(p, .99), 0), num(max(p) if p else None, 0))])
    if rows:
        J["real_use"] = rows
        L += ["## Real use, default settings, fresh installation", "", "Median [lowest to highest].", ""] + table(
            ["Work", "Runs", "Answers, first run", "Prompt tokens, first run", "Tokens generated, first run", "First token, first question (s)", "First token, later ones (s)", "First word after the thinking (s)",
             "Generation tokens/s, by run", "With the waiting, tokens/s", "Answers cut at the limit", "Pauses in the text, ms: median / 99 % / longest"], rows)
    rows = []
    for name, rs in (("coding", runs("coding")), ("contexts of 4K to 256K", runs("depth"))):
        v = [[x for x in (window(q, a, b) for q in asked(rs)) if x] for a, b in WINDOWS]
        if rs:
            rows.append([name] + ["%s (%d)" % (span(x), len(x)) if x else "-" for x in v])
    if rows:
        J["windows"] = rows
        L += ["## Speed along an answer", "", "Tokens/s between two counts of generated tokens; in brackets how many answers were long enough. A column further right holds fewer "
              "answers, not the same ones: compare two columns only where the numbers in brackets are equal.", ""] + table(
            ["Answers"] + ["%s to %s" % (num(a, 0), num(b, 0)) for a, b in WINDOWS], rows)
    rows = []
    for scen, var, head in (("depth", "default", "off"), ("beyond", "default", "off"), ("settings", "mtp", "on")):
        for d in DEPTHS + ("512K",):
            q = asked(runs(scen, var, "depth_" + d))
            if q:
                rows.append([d, head, len(q), num(q[0]["prompt_tokens"], 0), span([prompt_rate(x) for x in q], 0), span([x["first_token_s"] for x in q]), num(q[0]["completion_tokens"], 0),
                             span([pooled([x]) for x in q]), span([window(x, 1025, 2048) for x in q]), span([x["total_s"] for x in q])])
    if rows:
        J["depth"] = rows
        L += ["## By length of the context", "", "One question about the last file of a part of this program's source, up to 4,096 tokens of answer (2,048 at 512K).", ""] + table(
            ["Context", "Speculative head", "Runs", "Prompt tokens", "Prompt tokens/s", "First token (s)", "Tokens generated", "Generation tokens/s", "of which tokens 1,025 to 2,048", "Whole request (s)"], rows)
    rows, base = [], {}
    for r in runs("coding") + runs("chat"):
        base.setdefault(twin(r), []).append(r)
    for what in ("coding", "chat"):
        for var, label in LABEL.items():
            rs = runs(what) if var == "default" else runs("settings", var, what)
            if rs:
                q = asked(rs)
                m = [x["engine"]["mtp"] for x in q if x["engine"].get("mtp")]
                pair = [r for r in rs if twin(r) in base]
                gain = pooled(asked(pair)) / pooled(asked([b for r in pair for b in base[twin(r)][:1]])) if var != "default" and pair else None
                arena = [((r.get("health") or {}).get("engine") or {}).get("ram_experts_bytes") for r in rs]
                rows.append([what, label, len(rs), span([r["ram_available_gib"] for r in rs]), span([x / 2.0 ** 30 for x in arena if x]), num(pooled(q)), "-" if gain is None else "%+.1f %% (%d)" % (100 * gain - 100, len(pair)), span([pooled(r["requests"]) for r in rs]),
                             span([r["requests"][0]["first_token_s"] for r in rs], 2), "%.0f %%" % (100.0 * sum(x["right"] for x in m) / max(1, sum(x["guesses"] for x in m))) if m else "-", num(ssd(q), 2)])
    if len({r[1] for r in rows}) > 1:
        J["settings"] = rows
        L += ["## Settings", "", "\"Against default\" compares the same answers only: runs with the same text and the same seed, how many in brackets.", ""] + table(["Work", "Settings", "Runs", "RAM available before (GiB)", "RAM for the experts (GiB)", "Generation tokens/s, all tokens", "Against default", "by run", "First token (s)",
                                          "Guesses right", "Experts read from the SSD per token"], rows)
    J["sessions"] = {}
    for t in ("agent_python", "agent_cpp", "chat_walk", "chat_money", "document"):
        rs = runs(t.split("_")[0], "default", t)
        if not rs:
            continue
        if not J["sessions"]:
            L += ["## Sessions, answer by answer", "", "The first run of each. \"Read\" is what the engine had to read for this answer; the rest of the prompt was still in its state.", ""]
        r, q = rs[0], rs[0]["requests"]
        total, new = sum(x["prompt_tokens"] for x in q), sum(x["new_tokens"] for x in q)
        L += ["**%s**: %d answers in %s s; %s prompt tokens in all, %s of them read (%.0f %% reused).%s" % (NAMES[t], len(q), num(r.get("session_s") or sum(x["total_s"] for x in q), 0), num(total, 0), num(new, 0),
              100 * (1 - new / max(1, total)), " The session ended because %s." % r["ended"].replace("answered", "dealt with") if r.get("ended") else ""), ""]
        if unanswered(q)[0]:
            L += ["%d of its %d questions got no word of an answer: the last answer was cut at the limit in the thinking." % unanswered(q), ""]
        J["sessions"][t] = [[i, x["turn"], ", ".join(x["tool_calls"]) or "answer", num(x["prompt_tokens"], 0), num(x["new_tokens"], 0), num(x["first_token_s"], 2), num(x["completion_tokens"], 0),
                             num(pooled([x])), num(x["total_s"])] for i, x in enumerate(q, 1)]
        L += table(["", "Question", "Gave", "Prompt tokens", "Read", "First token (s)", "Tokens generated", "Tokens/s", "Seconds"], J["sessions"][t])
    rs = runs("everyday")
    if rs:
        J["everyday"] = [[r["step"]["text"], num(x["prompt_tokens"], 0), num(x["completion_tokens"], 0), num(x["reasoning_tokens"], 0), num(x["first_token_s"], 2), num(x["first_answer_s"]), num(pooled([x]))]
                         for r in rs for x in r["requests"]]
        L += ["## Short questions", "", "The held-out prompts of bench/prompts, one run each: %s tokens/s for all tokens together. %s" % (num(pooled(asked(rs))), limit_note(asked(rs), 4096)), ""] + table(
            ["Prompt", "Prompt tokens", "Tokens generated", "of which thinking", "First token (s)", "First word after the thinking (s)", "Generation tokens/s"], J["everyday"])
    rows = []
    for n in (512, 2048):
        for test, k in (("pp%d" % n, "prefill_tps"), ("tg128 @ %d" % n, "gen_tps")):
            v = [r["run"][k] for r in runs("synthetic", "pp%d" % n)]
            if v:
                m = sum(v) / len(v)
                rows.append([test, len(v), "%s ± %s" % (num(m), num(math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)))) if len(v) > 1 else num(m)])
    for r in sorted(runs("synthetic", "depth"), key=lambda r: r["requests"][0]["prompt_tokens"]):
        x = r["requests"][-1]
        rows += [["pp%d @ %s" % (x["new_tokens"], num(x["cached_tokens"], 0)), 1, num(prompt_rate(x))], ["tg%d @ %s" % (x["completion_tokens"], num(x["prompt_tokens"], 0)), 1, num(pooled([x]))]]
    if rows:
        J["synthetic"] = rows
        L += ["## Fixed form (synthetic)", "", "In the names of llama-bench: pp = reading that many tokens, tg = generating that many, @ = behind that many tokens. Two differences. The prompts are pieces of real "
              "source text: where the experts lie follows the text, so random tokens would measure a case that does not exist. And the time includes the sampling. pp512 and pp2048: five pieces of text, each in a new "
              "process, mean ± standard deviation. Default settings, fresh installation.", ""] + table(["Test", "Runs", "Tokens/s"], rows)
    try:
        ql = [x for x in (quality(out, "quality_" + t) for t in ("prose", "code")) if x]
    except ImportError:
        ql, L = [], L + ["The quality table needs numpy.", ""]
    if ql:
        J["quality"] = ql
        rows = [[x["text"] + (", all" if name == "all" else ", from position 2,048"), num(p["positions"], 0), "%.4f ± %.4f" % (p["ppl"][0], p["ppl_se"][0]), "%.4f ± %.4f" % (p["ppl"][1], p["ppl_se"][1]),
                 "%.5f ± %.5f" % (p["ln_ratio"], p["ln_ratio_se"]), "%.5f ± %.5f" % (p["kl_mean"], p["kl_se"]), " / ".join("%.4f" % p["kl_pct"][k] for k in ("50", "90", "99", "99.9")), "%.3f" % p["kl_max"],
                 "%.2f ± %.2f %%" % (100 * p["top1"], 100 * p["top1_se"]), "%.2f %%" % (100 * p["top5"])] for x in ql for name, p in x["parts"].items()]
        L += ["## Quality: the FP8 attention cache against fp32", "", "By default the engine keeps its attention cache in FP8. This compares that with fp32 caches in the same engine, token by token over two texts of 8,192 tokens: "
              "how much this lossy step moves the model. It is no comparison with another program and no test of what the model can do.", ""]
        L += table(["Text", "Positions", "Perplexity, fp32", "Perplexity, FP8", "ln(ratio)", "KL divergence, mean", "KL median / 90 % / 99 % / 99.9 %", "KL, largest", "Same first choice", "Shared among the first five"], rows)
        L += ["KL is computed from the 512 most likely tokens of each position; all others count as one group (%s of the probability on average), so it can only come out too low. Check on the %d positions of each text whose whole row "
              "was kept: %s. ± is one standard error, as if the positions were independent." % (" and ".join("%.2f %%" % (100 * x["rest_mean"]) for x in ql), ql[0]["whole_rows"],
              ", ".join("%s %.6f this way, %.6f from the whole rows" % (x["text"], x["top512_mean"], x["whole_mean"]) for x in ql)), ""]
    rs = runs("history", "20-learnt")
    if rs:
        by = {}
        for r in rs:
            by.setdefault(r["step"]["text"], []).append(r["run"]["gen_tps"])
        J["history"] = by
        L += ["## The series of the earlier versions", "", "Four short prompts, 256 tokens, 20 GiB for the experts, statistics that were taught with these same prompts. It is kept to compare versions; a new user does not get it. "
              "Median of %d runs: **%s tokens/s** (%s)." % (len(rs), num(median([x for v in by.values() for x in v]), 2), ", ".join("%s %s" % (k, num(median(v), 2)) for k, v in by.items())), ""]
    every = [r for v in good.values() for r in v]
    if every:
        d = [r["ram_available_gib"] for r in every if r["step"]["ram"] == "default"]
        fixed = [r["ram_available_gib"] for r in every if r["step"]["ram"] != "default"]
        ver = next((r["health"]["version"] for r in every if r.get("health")), None)
        hashes = {}
        for r in every:
            if r["requests"]:
                hashes.setdefault(twin(r), []).append([x["output_hash"] for x in r["requests"]])
        hashes = {k: v for k, v in hashes.items() if len(v) > 1}
        J["same_tokens"] = [sum(first_common(v) for v in hashes.values()), len(hashes)]
        L += ["## Conditions", "", "- %s, %s MiB, driver %s; %s; %s GiB of RAM; Windows build %s." % (env["gpu"], num(env["vram_mib"], 0), env["driver"], env["cpu"], env["ram_gib"], env["windows"]),
              "- Engine %s, SHA-256 `%s`; runs from %s to %s." % (ver.get("version") if isinstance(ver, dict) else ver, env["engine_sha256"][:16], min(r["started_utc"] for r in every), max(r["started_utc"] for r in every)),
              "- Every run is a new process, without a warm-up in it. Sampling at the defaults (temperature 1) with a seed fixed for each run; the fixed form with `nc bench` is greedy.",
              "- From the start of the program until it takes a question: %s s. It is in no other figure. Compiling the GPU programs, once after an installation, is not in it either." % span([r.get("load_s") for r in every if r["requests"]]),
              "- RAM available before a run: %s GiB with default settings%s." % (span(d), ", %s GiB with a fixed arena" % span(fixed) if fixed else ""),
              "- Other programs used %s processor cores on average during a run." % span([r.get("other_cores") for r in every], 2),
              "- Same prompt and seed, same tokens: %d of %d texts and seeds that ran more than once, whatever the settings." % tuple(J["same_tokens"]), ""]
    L += ["## Runs that were left out", ""] + (["- `%s`, attempt %d: %s. It had given: %s." % (x["step"]["id"], x["attempt"], "; ".join(x["left_out"]), short(x)) for x in bad] or ["None."]) + [""]
    if todo:
        L += ["Not run, %d of %d steps: %s." % (len(todo), len(plan), ", ".join(todo)), ""]
    J["left_out"], J["not_run"] = [[x["step"]["id"], x["attempt"], x["left_out"]] for x in bad], todo
    for name, t in (("real.md", "\n".join(["# Real use: results", ""] + L)), ("real.json", json.dumps(J, indent=1, ensure_ascii=False) + "\n")):
        with open(os.path.join(out, name), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(clean(t))
    print("real.md and real.json: %d of %d steps" % (len(plan) - len(todo), len(plan)))
    return 0


# ---------------------------------------------------------------------------------------------------------------- the check of the texts
def words(t):
    return re.findall(r"\w+", t.lower())


def check_texts(repo):
    """The longest run of words that a prompt shares with a text behind the engine's statistics."""
    tx, seen = Texts(), {}
    for p in ["tools/topics/prompts.txt", "tools/route_map/prompts.txt"] + ["bench/prompts/" + x for x in ("code.txt", "fr.txt", "story.txt", "math.txt", "chat.json")]:
        with open(os.path.join(repo, p), encoding="utf-8") as fh:
            w = words(fh.read())
        for n in range(1, 41):
            seen.setdefault(n, set()).update(tuple(w[i:i + n]) for i in range(len(w) - n + 1))
    talk = tx.talk
    new = {n: tx.read(n + ".txt") for n in CODING + ("agent_python", "agent_cpp")}
    new.update({"source": tx.read("source.txt.xz"), "manual": tx.read("manual.txt.xz"), "chat_walk": " ".join(talk["chat"]["walk"]), "chat_money": " ".join(talk["chat"]["money"]),
                "document questions": " ".join(talk["document"]["questions"]), "agent requests": " ".join([talk["agent"]["system"]] + talk["agent"]["python"] + talk["agent"]["cpp"]),
                "last file and its work": talk["depth"]["last_file"] + talk["depth"]["ask"]})
    for p in sorted(glob.glob(os.path.join(glob.escape(PROMPTS), "h_*.txt"))):
        with open(p, encoding="utf-8") as fh:
            new[os.path.basename(p)[:-4]] = fh.read()
    worst = 0
    for name, t in new.items():
        w, best, what = words(t), 0, ""
        for n in range(1, 41):
            at = next((i for i in range(len(w) - n + 1) if tuple(w[i:i + n]) in seen[n]), None)
            if at is None:
                break
            best, what = n, " ".join(w[at:at + n])
        worst = max(worst, best)
        print("%-24s %7d words, longest run in common %2d: %s" % (name, len(w), best, what))
    print("every text has its published SHA-256; longest run of words in common with a text behind the statistics: %d" % worst)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=("plan", "step", "report", "texts"))
    ap.add_argument("--out", default="")
    ap.add_argument("--only", default="", help="scenarios, separated by commas: " + ", ".join(SCENARIOS))
    ap.add_argument("--id", default="", help="the step to run, or warmup")
    ap.add_argument("--engine", default="")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--expfile", default="auto")
    ap.add_argument("--expfile2", default="auto")
    ap.add_argument("--usage", default="", help="learnt statistics; every step that starts from them gets a copy")
    ap.add_argument("--busy-cores", type=float, default=1.0)
    ap.add_argument("--no-checks", action="store_true", help="for the tests: start whatever the RAM and the graphics card do")
    ap.add_argument("--repo", default=os.path.join(HERE, "..", ".."))
    a = ap.parse_args()
    if a.what == "texts":
        return check_texts(a.repo)
    if not a.out:
        ap.error("--out is needed")
    a.out = os.path.abspath(a.out)
    if a.what == "plan":
        only = [x for x in a.only.split(",") if x]
        for x in only:
            if x not in SCENARIOS:
                raise SystemExit("real.py: unknown scenario %s (%s)" % (x, ", ".join(SCENARIOS)))
        for s in make_plan(only, a.usage):
            print(json.dumps(dict({k: s[k] for k in ("id", "scenario", "phase", "est_s", "need_gib", "ram", "start")}, opts=" ".join(s["opts"]), state=state(a.out, s))))
        return 0
    if a.what == "report":
        return report(a.out)
    a.engine, a.ckpt = os.path.abspath(a.engine), os.path.abspath(a.ckpt)
    return run_step(a)


if __name__ == "__main__":
    sys.exit(main())
