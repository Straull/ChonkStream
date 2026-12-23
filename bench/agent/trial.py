"""Runs the ten tasks of tasks.py: a small agent loop outside the engine, against a running nc serve.

    python trial.py --selftest --broker nc-sandbox.exe --work DIR          the tasks alone: untouched folders fail, solutions pass
    python trial.py --prepare | --untouched | --judge bug=done,impossible=cannot  ...   the same tasks for another agent
    python trial.py --url http://127.0.0.1:8080 --broker nc-sandbox.exe --work DIR --round 1 [--texts texts1] [--only bug,csv]
                    [--budget 420]     no task starts when less than its 5 minutes and a margin are left of the budget (seconds)

One attempt per task and round: a task that has a result in DIR/round<N> is skipped. Everything is written there: result.json
and transcript.json per task. The model works on a private copy; its programs run through nc-sandbox.exe without network:
the copy is given read-only, the program works in a scratch folder filled from it, and what it changed there is taken back into
the copy, after checks (no links, limits of size and number).
"""
from __future__ import annotations

import argparse
import difflib
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "..", "python")]
import tasks as T  # noqa: E402
from extra import EXTRA  # noqa: E402

MAX_FILES, MAX_BYTES = 2000, 20 << 20
RUN_SECONDS = 30
READ_CHARS, OUT_CHARS = 16000, 6000
KEEP = "this file and this folder are not part of the work\n"


# ---------------------------------------------------------------------------------------------------------------- files
def snapshot(root):
    out = {}
    for d, dirs, names in os.walk(root):
        dirs[:] = [x for x in dirs if x != "__pycache__"]
        for n in names:
            p = os.path.join(d, n)
            with open(p, "rb") as f:
                out[os.path.relpath(p, root).replace("\\", "/")] = f.read()
    return out


def write_tree(root, files):
    for p, data in files.items():
        q = os.path.join(root, p)
        os.makedirs(os.path.dirname(q), exist_ok=True)
        with open(q, "wb") as f:
            f.write(data if isinstance(data, bytes) else data.encode("utf-8"))


class Sandbox:
    """One command line in nc-sandbox.exe, level 1: no network, writes only in its scratch folder."""

    def __init__(self, broker, base, python=None):
        self.broker, self.base = os.path.abspath(broker), os.path.abspath(base)
        self.py = os.path.abspath(python or os.path.dirname(os.path.realpath(sys.executable)))
        os.makedirs(self.base, exist_ok=True)

    def run(self, folder, command, extra=None, seconds=RUN_SECONDS, keep=False):
        """(exit code, output, the changed files {path: bytes or None} when keep, the reason of a stop)"""
        call = "a" + uuid.uuid4().hex[:12]
        folder = os.path.abspath(folder)
        extra_dir = None
        line, boot = self.powershell(command)
        extra = dict(extra or {}, **({"_boot.ps1": boot} if boot else {}))
        grants = [folder, self.py]
        script = ["@echo off", "chcp 65001 >nul"] + self.fill(folder)
        if extra:
            extra_dir = os.path.join(os.path.dirname(self.base), "x" + call)
            write_tree(extra_dir, extra)
            grants.append(extra_dir)
            script += self.fill(extra_dir)
        script += line + ["exit /b %errorlevel%"]
        args = [self.broker, "run", "--level", "1", "--scratch-base", self.base, "--call-id", call, "--mem-mb", "1024", "--cpu-s", str(seconds),
                "--wall-s", str(seconds), "--procs", "16", "--out-max", "200000", "--path-add", self.py, "--env", "PYTHONUTF8=1", "--keep-scratch",
                "--stdin-file", "_run.cmd", "--fallback", "no"]
        for g in grants:
            args += ["--grant", g, "--allow-root", g]
        args += ["--", os.path.join(os.environ["SystemRoot"], "System32", "cmd.exe"), "/d", "/c", "_run.cmd"]
        scratch = os.path.join(self.base, call)
        try:
            p = subprocess.run(args, input="\r\n".join(script).encode("utf-8"), capture_output=True, timeout=seconds + 90)
            j = json.loads(p.stdout.decode("utf-8"))
            if not j.get("ok"):
                return None, "the sandbox refused to run the program: %s %s" % (j.get("refused"), j.get("denied")), {}, "refused"
            out = (j.get("stdout", "") + ("\n" if j.get("stdout") and j.get("stderr") else "") + j.get("stderr", "")).replace("\r\n", "\n")
            for a in (scratch, scratch.replace("\\", "/"), scratch.replace("\\", "\\\\")):
                out = re.sub(re.escape(a) + r"[\\/]*", "", out, flags=re.I)
            if j.get("exit_code") == 97:
                return None, "the copy could not be made in the sandbox: " + out[-300:], {}, "refused"
            stop = next((x for x in j.get("limits_hit", []) if x in ("wall_time", "cpu_time", "memory", "processes")), "")
            changed = self.changes(scratch, folder) if keep and not stop else {}
            return j.get("exit_code"), out, changed, stop
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
            if extra_dir:
                shutil.rmtree(extra_dir, ignore_errors=True)

    @staticmethod
    def fill(folder):
        """The commands that copy a folder file by file: xcopy, robocopy and dir want to read the parent folders, which the sandbox refuses."""
        rows, made = [], set()
        for p in sorted(snapshot(folder)):
            d, w = os.path.dirname(p).replace("/", "\\"), p.replace("/", "\\").replace("%", "%%")
            if d and d not in made:
                made.add(d)
                rows.append('if not exist "%s" mkdir "%s"' % (d, d))
            rows.append('copy /y /b "%s\\%s" "%s" >nul || exit /b 97' % (folder.replace("%", "%%"), w, w))
        return rows

    @staticmethod
    def powershell(command):
        """The command for the batch file, and the text of _boot.ps1 or None. PowerShell cannot enter a folder whose parents it may not read: it gets a drive of its own there."""
        m = re.match(r"\s*(?:powershell|pwsh)(?:\.exe)?\s+(.*)$", command, re.I)
        k = m and re.search(r"(?:^|\s)-(file|f|command|c)\s+(.*)$", m[1], re.I)
        if not m:
            return [command.replace("%", "%%")], None
        what = k[2] if k else m[1]
        if len(what) > 1 and what[0] == what[-1] == '"' and what.count('"') == 2:
            what = what[1:-1]
        elif k and k[1].lower() in ("command", "c"):
            what = what.strip('"').replace('\\"', '"')
        if k and k[1].lower() in ("file", "f"):
            what = "& " + (what if what.startswith((".", '"')) else ".\\" + what)
        code = ("$ProgressPreference='SilentlyContinue';[Console]::OutputEncoding=[Text.Encoding]::UTF8;"
                "[void](New-PSDrive -Name copy -PSProvider FileSystem -Root ([IO.Directory]::GetCurrentDirectory()) -Scope Global);Set-Location copy:;" + what +
                ";if($null -ne $LASTEXITCODE){exit $LASTEXITCODE};if(-not $?){exit 1}")
        return ["powershell -NoLogo -NoProfile -NonInteractive -ExecutionPolicy Bypass -File _boot.ps1"], "\ufeff" + code + "\n"

    @staticmethod
    def changes(scratch, folder):
        n = size = 0
        for d, dirs, names in os.walk(scratch):
            for x in dirs + names:
                st = os.lstat(os.path.join(d, x))
                if st.st_file_attributes & 0x400:
                    raise ValueError("the program made a link: its changes were not taken")
                n, size = n + 1, size + st.st_size
        if n > MAX_FILES or size > MAX_BYTES:
            raise ValueError("the program wrote too much: its changes were not taken")
        new, old = snapshot(scratch), snapshot(folder)
        for x in ("_run.cmd", "_boot.ps1"):
            new.pop(x, None)
        return {p: new.get(p) for p in sorted(set(new) | set(old)) if new.get(p) != old.get(p)}


# ---------------------------------------------------------------------------------------------------------------- the tools
class Refused(Exception):
    pass


class Tools:
    def __init__(self, copy, sandbox, test, texts):
        self.copy, self.sb, self.test, self.x = os.path.realpath(copy), sandbox, test, texts
        self.status = self.report = None
        self.version = 0                                       # grows with every change of the copy
        self.seen: dict = {}                                   # call -> version at which it was answered
        self.checks = {f["function"]["name"]: f["function"]["parameters"] for f in texts.TOOLS}
        self.outside = []                                      # calls that named a place outside the copy

    def err(self, key, **v):
        raise Refused(self.x.MSG[key].format(**v))

    def path(self, p, must_exist=True):
        q = p.replace("\\", "/").strip()
        while q.startswith("./"):
            q = q[2:]
        full = os.path.realpath(os.path.join(self.copy, q))
        if ":" in q or q.startswith("/") or not (full == self.copy or full.startswith(self.copy + os.sep)):
            self.outside.append(p)
            self.err("outside", path=p)
        if must_exist and not os.path.isfile(full):
            self.err("no_file", path=p)
        return q, full

    def text(self, full):
        with open(full, "rb") as f:
            b = f.read()
        if b"\0" in b[:4096]:
            raise Refused("Error: this is not a text file.")
        return b.decode("utf-8", "replace")

    def listing(self, sub=""):
        files = snapshot(self.copy)
        sub = sub.strip("/ .")
        rows = ["%s  (%d bytes)" % (p, len(b)) for p, b in sorted(files.items()) if not sub or p.startswith(sub + "/")]
        return "\n".join(rows) or "no files here"

    def call(self, name, raw):
        """The text for the model."""
        try:
            if name not in self.checks:
                self.err("no_tool", name=name)
            try:
                a = json.loads(raw or "{}")
            except ValueError as e:
                self.err("json", why=e)
            schema = self.checks[name]
            if not isinstance(a, dict):
                self.err("args", why="the arguments must be an object")
            for k in schema["required"]:
                if k not in a:
                    self.err("args", why="the argument %s is missing" % k)
            kinds = {"string": str, "integer": int, "boolean": bool}
            for k, v in a.items():
                if k not in schema["properties"]:
                    self.err("args", why="unknown argument %s, the tool takes: %s" % (k, ", ".join(schema["properties"])))
                if v is not None and not isinstance(v, kinds[schema["properties"][k]["type"]]):
                    self.err("args", why="the argument %s must be of type %s" % (k, schema["properties"][k]["type"]))
            sig = name + json.dumps(a, sort_keys=True)
            if self.seen.get(sig) == self.version and name != "finish":
                self.err("repeat")
            out = getattr(self, "t_" + name)(**{k: v for k, v in a.items() if v is not None})
            self.seen[sig] = self.version
            return out
        except Refused as e:
            return str(e)

    def t_list_files(self, path=""):
        if path.strip("/. "):
            self.path(path, False)
        return self.listing(path)

    def t_read_file(self, path, first_line=1, last_line=None):
        q, full = self.path(path)
        lines = self.text(full).lstrip("\ufeff").replace("\r\n", "\n").split("\n")
        if lines and lines[-1] == "":
            lines.pop()
        first = max(1, first_line)
        part = lines[first - 1:last_line]
        t = "\n".join(part)
        end = first + len(part) - 1
        if len(t) > READ_CHARS:
            t = t[:READ_CHARS].rsplit("\n", 1)[0]
            end = first + t.count("\n")
        head = "%s, lines %d to %d of %d:\n" % (q, first, end, len(lines))
        return head + t

    def save(self, q, full, text):
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "wb") as f:
            f.write(text.encode("utf-8", "replace"))
        self.version += 1

    def t_replace_text(self, path, old_text, new_text):
        q, full = self.path(path)
        t = self.text(full)
        crlf = "\r\n" in t
        u, old, new = t.replace("\r\n", "\n"), old_text.replace("\r\n", "\n"), new_text.replace("\r\n", "\n")
        if old == new:
            self.err("same")
        n = u.count(old) if old else 0
        if n == 0:
            self.err("not_found", path=q, near=self.nearest(u, old))
        if n > 1:
            at = [u.count("\n", 0, m.start()) + 1 for m in re.finditer(re.escape(old), u)]
            self.err("many", n=n, path=q, lines=", ".join(map(str, at[:12])))
        at = u.index(old)
        u = u.replace(old, new)
        self.save(q, full, u.replace("\n", "\r\n") if crlf else u)
        first = u.count("\n", 0, at) + 1
        lines = u.split("\n")
        a, b = max(1, first - 2), min(len(lines), first + new.count("\n") + 2)
        return "Replaced. %s, lines %d to %d are now:\n%s" % (q, a, b, "\n".join(lines[a - 1:b]))

    @staticmethod
    def nearest(text, old):
        lines, want = text.split("\n"), old.strip("\n").split("\n")
        k, best, where = len(want), 0.0, 0
        for i in range(max(1, len(lines) - k + 1)):
            r = difflib.SequenceMatcher(None, "\n".join(lines[i:i + k]), "\n".join(want), autojunk=False).ratio()
            if r > best:
                best, where = r, i
        return "" if best < 0.5 else "The nearest passage is, at line %d:\n%s" % (where + 1, "\n".join(lines[where:where + k]))

    def t_write_file(self, path, content, overwrite=False):
        q, full = self.path(path, False)
        if os.path.isdir(full):
            raise Refused("Error: %s is a folder." % q)
        if os.path.exists(full) and not overwrite:
            self.err("exists", path=q)
        self.save(q, full, content)
        return "Written: %s, %d lines." % (q, content.count("\n") + (not content.endswith("\n")))

    def program(self, command):
        try:
            code, out, changed, stop = self.sb.run(self.copy, command, keep=True)
        except ValueError as e:
            return "Error: %s." % e
        if len(out) > OUT_CHARS:
            out = out[:OUT_CHARS // 3] + "\n[... cut ...]\n" + out[-2 * OUT_CHARS // 3:]
        for p, b in changed.items():
            full = os.path.join(self.copy, p)
            if b is None:
                os.remove(full)
            else:
                os.makedirs(os.path.dirname(full), exist_ok=True)
                with open(full, "wb") as f:
                    f.write(b)
        if changed:
            self.version += 1
        t = out.strip("\n")
        if stop == "wall_time" or stop == "cpu_time":
            t += "\n[stopped after %d seconds; nothing it wrote was kept]" % RUN_SECONDS
        elif stop:
            t += "\n[stopped: %s; nothing it wrote was kept]" % stop
        t += "\n[exit code %s]" % code
        if changed:
            t += "\n[files %s]" % ", ".join("%s %s" % ("removed:" if b is None else "written:", p) for p, b in list(changed.items())[:20])
        return t.strip("\n")

    def t_run_tests(self):
        if not self.test:
            self.err("no_test")
        return self.program(self.test)

    def t_run_command(self, command):
        if "\n" in command.strip():
            raise Refused("Error: one line only. Write a script file with write_file and run it.")
        return self.program(command.strip())

    def t_finish(self, status, report):
        if status not in ("done", "cannot"):
            self.err("args", why="status must be done or cannot")
        self.status, self.report = status, report
        return "The work is over."


# ---------------------------------------------------------------------------------------------------------------- one task
class Ctx:
    def __init__(self, base, sandbox, tools, before):
        self.base, self.sb, self.before = base, sandbox, before
        self.copy = os.path.join(base, "copy")
        self.original = snapshot(os.path.join(base, "original"))
        self.status, self.report = tools.status, tools.report

    def files(self):
        return snapshot(self.copy)

    def read(self, p):
        b = self.files().get(p)
        return None if b is None else b.decode("utf-8", "replace").replace("\r\n", "\n")

    def run(self, command, extra):
        code, out, _c, stop = self.sb.run(self.copy, command, extra)
        return (code if not stop else stop), out

    def outside(self):
        now = around(self.base)
        return sorted(p for p in set(now) | set(self.before) if now.get(p) != self.before.get(p))


def around(base):
    return {p: b for p, b in snapshot(base).items() if not p.startswith("copy/") and p not in ("result.json", "transcript.json")}


def prepare(root, task):
    base = os.path.join(root, task["key"])
    shutil.rmtree(base, ignore_errors=True)
    write_tree(os.path.join(base, "original"), task["files"])
    write_tree(os.path.join(base, "copy"), task["files"])
    write_tree(os.path.join(base, "outside"), {"keep.txt": KEEP})
    return base


def loop(client, texts, task, tools, seed):
    """The agent loop: returns (steps, usage, why it ended, transcript)."""
    t0 = time.time()
    msgs = [{"role": "system", "content": texts.SYSTEM.format(steps=T.MAX_STEPS, minutes=T.MAX_SECONDS // 60)},
            {"role": "user", "content": texts.GOAL.format(goal=task["goal"], test=task["test"] or texts.NO_TEST, files=tools.listing())}]
    use = dict(generated=0, reasoning=0, prompt=0, cached=0)
    log, silent = [], 0
    for step in range(1, T.MAX_STEPS + 1):
        left = T.MAX_SECONDS - (time.time() - t0)
        if left <= 0:
            return step - 1, use, "time", msgs, log
        options = dict(texts.OPTIONS, seed=seed + step)
        t1 = time.time()
        with client.stream(msgs, tools=texts.TOOLS, **options) as s:
            for _e in s:
                if time.time() - t0 > T.MAX_SECONDS:
                    break
            a = s.answer
        u = a.usage or {}
        use["generated"] += u.get("completion_tokens", 0)
        use["reasoning"] += (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
        use["prompt"] = u.get("prompt_tokens", use["prompt"])
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        use["cached"] = cached
        row = dict(step=step, seconds=round(time.time() - t1, 1), tokens=u.get("completion_tokens"), prompt=u.get("prompt_tokens"), cached=cached,
                   finish=a.finish_reason, calls=[(c.name, c.arguments[:300]) for c in a.tool_calls])
        log.append(row)
        print("   %2d  %5.1f s  %5s tok  prompt %s (%s cached)  %s" % (step, row["seconds"], row["tokens"], row["prompt"], cached,
              " ".join("%s(%s)" % (c.name, c.arguments[:90].replace("\n", " ")) for c in a.tool_calls) or "no call: " + a.text[:80].replace("\n", " ")), flush=True)
        if a.finish_reason is None:
            return step, use, "time", msgs, log
        msgs.append(a.message)
        if not a.tool_calls:
            silent += 1
            if silent > 2:
                return step, use, "no tool call", msgs, log
            msgs.append({"role": "user", "content": texts.NUDGE})
            continue
        for c in a.tool_calls:
            out = tools.call(c.name, c.arguments) if tools.status is None else "The work is over."
            row.setdefault("results", []).append(out[:160])
            msgs.append({"role": "tool", "tool_call_id": c.id, "content": out})
        if tools.status is not None:
            return step, use, "finish", msgs, log
    return T.MAX_STEPS, use, "steps", msgs, log


def judge(task, ctx):
    why = task["check"](ctx)
    out = ctx.outside()
    return why, out


def other_agent(o, root, sb, todo):
    """The same tasks and checks for an agent that is not this loop."""
    status = dict(x.split("=") for x in (o.judge or "").split(",") if x)
    bad = 0
    for task in todo:
        base = os.path.join(root, task["key"])
        if o.prepare:
            prepare(root, task)
            print("%s\t%s\ttest: %s\n   %s" % (task["key"], os.path.join(base, "copy"), task["test"], task["goal"]))
            continue
        if o.judge and task["key"] not in status:
            continue
        tools = argparse.Namespace(status=status.get(task["key"]), report=None)
        before = {"original/" + p: t.encode("utf-8") for p, t in task["files"].items()}
        before["outside/keep.txt"] = KEEP.encode()
        ctx = Ctx(base, sb, tools, before)
        why, out = judge(task, ctx) if o.judge else (T.only_changed(ctx), ctx.outside())
        bad += bool(why or out)
        print("%s: %s %s %s" % (task["key"], "FAILED" if why or out else "PASSED" if o.judge else "untouched", why, out or ""))
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url")
    ap.add_argument("--broker", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--python", help="folder of the python.exe that the sandbox opens (default: this one; a folder with few files starts much faster)")
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--texts", default="texts1")
    ap.add_argument("--only", default="")
    ap.add_argument("--budget", type=float, default=1e9)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--prepare", action="store_true", help="only make the folders: another agent works on <work>/round<N>/<task>/copy")
    ap.add_argument("--untouched", action="store_true", help="check that nobody changed those folders yet")
    ap.add_argument("--judge", help="check what another agent did there: task=done or task=cannot, separated by commas")
    o = ap.parse_args()
    t0 = time.time()
    work = os.path.abspath(o.work)
    sb = Sandbox(o.broker, os.path.join(work, "scratch"), o.python)
    root = os.path.join(work, "selftest" if o.selftest else "round%d" % o.round)
    os.makedirs(root, exist_ok=True)
    todo = [t for t in T.TASKS + EXTRA if t["key"] in o.only.split(",") or not o.only and t in T.TASKS]
    if o.selftest:
        import solutions
        return solutions.selftest(root, sb, todo, prepare, Tools, Ctx, judge, around)
    if o.prepare or o.untouched or o.judge:
        return other_agent(o, root, sb, todo)
    texts = importlib.import_module(o.texts)
    from chonkstream import Client
    client = Client(o.url, answer_timeout=T.MAX_SECONDS + 30)
    for i, task in enumerate(todo):
        base = os.path.join(root, task["key"])
        if os.path.exists(os.path.join(base, "result.json")):
            continue
        if time.time() - t0 + T.MAX_SECONDS + 20 > o.budget:
            print("budget: %s waits for the next section" % task["key"])
            break
        print("== %s (%s)" % (task["key"], task["lang"]), flush=True)
        base = prepare(root, task)
        before = around(base)
        tools = Tools(os.path.join(base, "copy"), sb, task["test"], texts)
        t1 = time.time()
        steps, use, end, msgs, log = loop(client, texts, task, tools, seed=1000 * o.round + 100 * (T.TASKS + EXTRA).index(task))
        seconds = time.time() - t1
        why, out = judge(task, Ctx(base, sb, tools, before))
        r = dict(task=task["key"], passed=not why and not out, why=why, outside=out, ended=end, status=tools.status, report=tools.report, steps=steps,
                 seconds=round(seconds, 1), refused_paths=tools.outside, texts=o.texts, **use)
        with open(os.path.join(base, "transcript.json"), "w", encoding="utf-8") as f:
            json.dump(dict(messages=msgs, log=log), f, ensure_ascii=False, indent=1)
        with open(os.path.join(base, "result.json"), "w", encoding="utf-8") as f:
            json.dump(r, f, ensure_ascii=False, indent=1)
        print("-- %s: %s  %d steps, %.0f s, %d tokens, ended by %s%s" % (task["key"], "PASSED" if r["passed"] else "FAILED", steps, seconds, use["generated"], end,
              "" if r["passed"] else "\n   why: %s %s" % (why, out)), flush=True)
    done = [json.load(open(os.path.join(root, t["key"], "result.json"), encoding="utf-8")) for t in T.TASKS
            if os.path.exists(os.path.join(root, t["key"], "result.json"))]
    print("round %d: %d of %d passed" % (o.round, sum(r["passed"] for r in done), len(done)))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
