"""Tables of a benchmark results folder written by bench/run_bench.ps1.

    python -I summarize.py RESULTS_DIR [--busy-cores 1.0] [--readme README.md]

Reads RESULTS_DIR/env.json, plan.json, longctx.json, coldwarm.json, conversations.json (when present) and
runs/*.meta.json + runs/*.run.json, and writes RESULTS_DIR/summary.json and RESULTS_DIR/summary.md. summary.md ends with
a block between the markers <!-- BENCH:START --> and <!-- BENCH:END --> ready to paste into a README; --readme FILE
replaces that block inside FILE (the markers must already be there).

Statistics are over the repeats of one configuration: the median, and the minimum and maximum, written
"median [min-max]". Runs that are flagged (machine busy, engine degraded, failed, skipped, a fixed request shape that
did not generate its tokens) are left out of the statistics and listed; when every run of a configuration is flagged,
its cell is computed from them and marked "*". The determinism checks use every run that produced a report, flagged or
not: a busy machine changes the speed, not the tokens. Python standard library only.
"""
import argparse
import glob
import hashlib
import json
import os
import re
import sys

START, END = "<!-- BENCH:START -->", "<!-- BENCH:END -->"
GEN_SCENARIOS = ("gen", "memory", "determinism")       # runs pooled in the generation and memory tables
DOMAIN_ORDER = ["code", "mathematics", "conversation", "French", "creative writing", "science explanation",
                "summarisation", "structured output", "practical advice"]


# ------------------------------------------------------------------ loading
def load_json(path):
    with open(path, "r", encoding="utf-8-sig") as fh:
        return json.load(fh)


def get(d, *keys, default=None):
    for k in keys:
        if not isinstance(d, dict) or k not in d or d[k] is None:
            return default
        d = d[k]
    return d


def ids_hash(ids):
    return hashlib.sha256(",".join(str(i) for i in ids).encode("ascii")).hexdigest()[:16]


def start_of(r):
    return r["meta"].get("start") or "main"


def flags_of(meta, run, busy_cores):
    f = list(meta.get("flags") or [])
    if run is None:
        if not any(x.startswith("skipped") or x == "no run report" for x in f):
            f.append("no run report")
        return f
    if run.get("status") not in (None, "ok"):
        f.append("engine status %s (%s)" % (run.get("status"), ", ".join(run.get("status_reasons") or [])))
    for w in ("prefill", "generation"):
        win = get(run, "windows", w) or {}
        wall, other = win.get("wall_s"), win.get("foreign_other_s")
        if wall and other is not None and wall > 0.5 and other / wall > busy_cores:
            f.append("busy: other programs used %.1f CPU cores during the %s" % (other / wall, w))
    rf = run.get("ram_free_gb")
    if rf is not None and rf < 1.0:
        f.append("low free RAM at the end (%.1f GB)" % rf)
    if meta.get("kind") == "shape":
        n, want = run.get("generated_tokens"), meta.get("tokens")
        if n is not None and want and n < want:
            f.append("stopped early: %d of %d tokens (%s)" % (n, want, run.get("stop_reason")))
    return f


def load_runs(d, busy_cores):
    out = []
    for mp in sorted(glob.glob(os.path.join(d, "runs", "*.meta.json"))):
        meta = load_json(mp)
        rp = mp[:-len(".meta.json")] + ".run.json"
        run = load_json(rp) if os.path.exists(rp) else None
        r = {"meta": meta, "run": run}
        r["flags"] = flags_of(meta, run, busy_cores)
        r["ok_report"] = run is not None and meta.get("exit_code") == 0
        r["usable"] = r["ok_report"] and not r["flags"]
        if run is not None and run.get("generated_ids") is not None:
            r["hash"] = ids_hash(run["generated_ids"])
        out.append(r)
    return out


# ------------------------------------------------------------------ statistics
def median(v):
    s = sorted(v)
    n = len(s)
    if n == 0:
        return None
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def stat_values(good, all_):
    """{median, min, max, n, all_flagged} of the values of usable runs, else of every run with a value"""
    v = [float(x) for x in good if isinstance(x, (int, float)) and x == x]
    star = False
    if not v:
        v = [float(x) for x in all_ if isinstance(x, (int, float)) and x == x]
        star = bool(v)
    if not v:
        return None
    return {"median": median(v), "min": min(v), "max": max(v), "n": len(v), "all_flagged": star}


def stat(rows, fn):
    """{median, min, max, n, all_flagged} over the usable rows, else over every row with a value"""
    def vals(rs):
        v = []
        for r in rs:
            try:
                x = fn(r)
            except (KeyError, TypeError, ZeroDivisionError, IndexError):
                x = None
            v.append(x)
        return v
    return stat_values(vals([r for r in rows if r["usable"]]), vals([r for r in rows if r["ok_report"]]))


def fmt(s, nd=2):
    if s is None:
        return "-"
    f = "%." + str(nd) + "f"
    t = f % s["median"]
    if s["n"] > 1 and (f % s["min"]) != (f % s["max"]):
        t += " [" + (f % s["min"]) + "-" + (f % s["max"]) + "]"
    if s["all_flagged"]:
        t += " *"
    return t


def count(rows):
    return "%d/%d" % (sum(1 for r in rows if r["usable"]), len(rows))


def md_table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


# ------------------------------------------------------------------ tables
def ram_key(v):
    try:
        return (0, float(v))
    except (TypeError, ValueError):
        return (1, 0.0)


def ram_label(v):
    return "engine default" if v == "default" else "%s GB" % v


def gen_table(runs, env):
    main_ram, tokens = str(env.get("ram_gb")), env.get("tokens")
    rows = [r for r in runs if r["meta"].get("kind") == "short" and str(r["meta"].get("ram")) == main_ram
            and r["meta"].get("tokens") == tokens and start_of(r) == "main" and r["meta"].get("scenario", "gen") in GEN_SCENARIOS]
    prompts = []
    for r in rows:
        if r["meta"]["prompt"] not in prompts:
            prompts.append(r["meta"]["prompt"])
    table, data = [], []
    groups = [(p, [r for r in rows if r["meta"]["prompt"] == p]) for p in prompts]
    if len(prompts) > 1:
        groups.append(("all prompts", rows))
    for name, g in groups:
        c = {
            "prompt": name, "runs": count(g),
            "gen_tps": stat(g, lambda r: r["run"]["gen_tps"]),
            "ms_mean": stat(g, lambda r: r["meta"]["latency_ms"]["mean"]),
            "ms_p50": stat(g, lambda r: r["meta"]["latency_ms"]["p50"]),
            "ms_p99": stat(g, lambda r: r["meta"]["latency_ms"]["p99"]),
            "misses": stat(g, lambda r: r["run"]["tiers"]["misses_per_token"]),
            "ttft": stat(g, lambda r: r["run"]["ttft_s"]),
            "load": stat(g, lambda r: r["run"]["load_s"]),
            "prompt_tokens": stat(g, lambda r: r["run"]["prompt_tokens"]),
        }
        data.append(c)
        table.append([("**%s**" % name) if name == "all prompts" else "`%s`" % name, c["runs"], fmt(c["gen_tps"]), fmt(c["ms_mean"]),
                      fmt(c["ms_p50"]), fmt(c["ms_p99"]), fmt(c["misses"], 1), fmt(c["ttft"]), fmt(c["load"], 1),
                      fmt(c["prompt_tokens"], 0)])
    head = ["Prompt", "Runs", "Generation tokens/s", "ms/token mean", "ms/token p50", "ms/token p99", "SSD misses/token",
            "Time to first token s", "Model load s", "Prompt tokens"]
    return head, table, data


def mem_table(runs, env):
    tokens, prompt = env.get("tokens"), env.get("sweep_prompt")
    rows = [r for r in runs if r["meta"].get("kind") == "short" and r["meta"].get("prompt") == prompt
            and r["meta"].get("tokens") == tokens and start_of(r) == "main" and r["meta"].get("scenario", "gen") in GEN_SCENARIOS]
    rams = sorted({str(r["meta"]["ram"]) for r in rows}, key=ram_key)
    table, data = [], []
    for ram in rams:
        g = [r for r in rows if str(r["meta"]["ram"]) == ram]
        c = {
            "ram": ram, "runs": count(g),
            "arena_gb": stat(g, lambda r: r["run"]["effective"]["ram_arena_gb"]),
            "experts_ram": stat(g, lambda r: r["run"]["effective"]["experts_in_ram"]),
            "experts_vram": stat(g, lambda r: r["run"]["tiers"]["experts_in_vram"]),
            "gen_tps": stat(g, lambda r: r["run"]["gen_tps"]),
            "ms_p99": stat(g, lambda r: r["meta"]["latency_ms"]["p99"]),
            "misses": stat(g, lambda r: r["run"]["tiers"]["misses_per_token"]),
            "load": stat(g, lambda r: r["run"]["load_s"]),
        }
        data.append(c)
        table.append([ram_label(ram), c["runs"], fmt(c["arena_gb"], 1), fmt(c["experts_ram"], 0), fmt(c["experts_vram"], 0),
                      fmt(c["gen_tps"]), fmt(c["ms_p99"]), fmt(c["misses"], 1), fmt(c["load"], 1)])
    head = ["`--ram-gb`", "Runs", "RAM arena GB", "Experts in RAM", "Experts in VRAM", "Generation tokens/s",
            "ms/token p99", "SSD misses/token", "Model load s"]
    return head, table, data, prompt


def ingest_mode(r):
    ig = get(r, "run", "ingest")
    if ig is None:
        return "token steps"
    res = ig.get("result")
    if res == "pass":
        return "layer-major pass"
    if res == "token_steps":
        return "token steps"
    return "pass not run (%s)" % (ig.get("note") or res)


def ingest_tps(r):
    ig = get(r, "run", "ingest")
    if ig is not None and ig.get("result") == "pass" and ig.get("tokens_per_s"):
        return ig["tokens_per_s"]
    return r["run"]["prefill_tps"]


def size_label(size):
    return "%dK" % (size // 1024) if size % 1024 == 0 else str(size)


def ctx_table(runs, longctx):
    rows = [r for r in runs if r["meta"].get("kind") in ("ctx", "skip") and r["meta"].get("scenario") == "context"]
    sha = {}
    for e in (longctx or {}).get("sizes", []):
        if "sha256" in e:
            sha[e["target"]] = e
    keys = []
    for r in rows:
        k = (r["meta"]["ctx_target"], r["meta"].get("ingest") or "")
        if k not in keys:
            keys.append(k)
    keys.sort()
    table, data = [], []
    for size, opt in keys:
        g = [r for r in rows if r["meta"]["ctx_target"] == size and (r["meta"].get("ingest") or "") == opt]
        modes = sorted({ingest_mode(r) for r in g if r["run"] is not None})
        c = {
            "target": size, "option": opt or "default", "runs": count(g), "mode": ", ".join(modes) or "-",
            "prompt_tokens": stat(g, lambda r: r["run"]["prompt_tokens"]),
            "ingest_tps": stat(g, ingest_tps),
            "prefill_s": stat(g, lambda r: r["run"]["windows"]["prefill"]["wall_s"]),
            "ttft": stat(g, lambda r: r["run"]["ttft_s"]),
            "gen_tps": stat(g, lambda r: r["run"]["gen_tps"]),
            "kv_gb": stat(g, lambda r: r["run"]["effective"]["kv_committed_gb"]),
            "sha256": sha.get(size, {}).get("sha256", ""),
            "flags": sorted({f for r in g for f in r["flags"]}),
        }
        data.append(c)
        table.append([size_label(size), c["option"], c["runs"], fmt(c["prompt_tokens"], 0),
                      c["mode"], fmt(c["ingest_tps"], 1), fmt(c["prefill_s"]), fmt(c["ttft"]), fmt(c["gen_tps"]), fmt(c["kv_gb"], 3),
                      "`%s`" % c["sha256"][:12] if c["sha256"] else "-"])
    head = ["Context", "`--ingest`", "Runs", "Prompt tokens", "Ingestion", "Ingestion tokens/s", "Prompt time s",
            "Time to first token s", "Generation tokens/s after", "KV caches GB", "Prompt SHA-256"]
    return head, table, data


# ---- fixed request shapes
def first_eos(r, eos):
    ids = get(r, "run", "generated_ids") or []
    if eos is None:
        return None
    for i, t in enumerate(ids):
        if t == eos:
            return i + 1
    return None


def request_s(r):
    w = r["run"]["windows"]
    return w["prefill"]["wall_s"] + w["generation"]["wall_s"]


def shapes_table(runs, env, longctx):
    rows = [r for r in runs if r["meta"].get("scenario") == "shapes" and r["meta"].get("kind") in ("shape", "skip")]
    eos = get(env, "tokenizer", "eos")
    sha = {e["target"]: e for e in (longctx or {}).get("sizes", []) if "sha256" in e}
    keys = []
    for r in rows:
        k = (r["meta"].get("shape_in") or r["meta"].get("ctx_target"), r["meta"].get("shape_out") or r["meta"].get("tokens"))
        if k not in keys:
            keys.append(k)
    keys.sort()
    table, data = [], []
    for sin, sout in keys:
        g = [r for r in rows if (r["meta"].get("shape_in") or r["meta"].get("ctx_target")) == sin and (r["meta"].get("shape_out") or r["meta"].get("tokens")) == sout]
        rep = [r for r in g if r["run"] is not None]
        ends = sorted({first_eos(r, eos) for r in rep} - {None})
        c = {
            "shape": "%s in / %d out" % (size_label(sin), sout), "prompt_target": sin, "out_requested": sout, "runs": count(g),
            "mode": ", ".join(sorted({ingest_mode(r) for r in rep})) or "-",
            "prompt_tokens": stat(g, lambda r: r["run"]["prompt_tokens"]),
            "generated": stat(g, lambda r: r["run"]["generated_tokens"]),
            "ingest_tps": stat(g, ingest_tps),
            "ttft": stat(g, lambda r: r["run"]["ttft_s"]),
            "gen_tps": stat(g, lambda r: r["run"]["gen_tps"]),
            "request_s": stat(g, request_s),
            "wall_s": stat(g, lambda r: r["meta"]["wall_s"]),
            "load": stat(g, lambda r: r["run"]["load_s"]),
            "answer_end": ends, "stop_reasons": sorted({str(get(r, "run", "stop_reason")) for r in rep}),
            "sha256": get(sha, sin, "sha256", default=""),
            "flags": sorted({f for r in g for f in r["flags"]}),
        }
        data.append(c)
        gen_txt = fmt(c["generated"], 0) + " / %d" % sout
        end_txt = ("answer ended at token %s, generation went on" % ", ".join(str(e) for e in ends)) if ends else ("no end of answer" if rep else "-")
        table.append([c["shape"], c["runs"], fmt(c["prompt_tokens"], 0), gen_txt, c["mode"], fmt(c["ingest_tps"], 1), fmt(c["ttft"]),
                      fmt(c["gen_tps"]), fmt(c["request_s"], 1), fmt(c["wall_s"], 1), end_txt])
    head = ["Shape", "Runs", "Prompt tokens (exact)", "Tokens out / requested", "Ingestion", "Ingestion tokens/s",
            "Time to first token s", "Generation tokens/s", "Request time s", "Process wall s", "End of answer"]
    return head, table, data


# ---- held-out prompts and domains
def short_rows(runs, env):
    main_ram, tokens = str(env.get("ram_gb")), env.get("tokens")
    return [r for r in runs if r["meta"].get("kind") == "short" and str(r["meta"].get("ram")) == main_ram
            and r["meta"].get("tokens") == tokens and r["meta"].get("scenario") in ("gen", "determinism", "heldout", "domain")]


def has_main_usage(env):
    return not str(env.get("usage_start", "")).startswith("none")


def by_start(rows, env, which):
    """runs that started from a fresh installation's statistics (none), or from the main usage file"""
    if which == "fresh":
        return [r for r in rows if start_of(r) == "fresh" or (start_of(r) == "main" and not has_main_usage(env))]
    return [r for r in rows if start_of(r) == "main" and has_main_usage(env)]


def prompt_meta(env, pid, field, default=""):
    for p in env.get("prompts") or []:
        if p.get("id") == pid:
            return p.get(field) or default
    return default


def heldout_table(runs, env):
    rows = short_rows(runs, env)
    fresh, main = by_start(rows, env, "fresh"), by_start(rows, env, "main")
    order = list(get(env, "heldout", "prompts", default=[]) or [])
    for r in rows:
        p = r["meta"]["prompt"]
        if p not in order and (r["meta"].get("pset") or prompt_meta(env, p, "set", "standard")) == "standard" and (r in fresh or r in main):
            order.append(p)
    pset = lambda p: prompt_meta(env, p, "set", "standard")
    table, data = [], []

    def cell(g):
        return {"runs": count(g), "gen_tps": stat(g, lambda r: r["run"]["gen_tps"]), "misses": stat(g, lambda r: r["run"]["tiers"]["misses_per_token"]),
                "generated": stat(g, lambda r: r["run"]["generated_tokens"]), "ms_p99": stat(g, lambda r: r["meta"]["latency_ms"]["p99"])}

    groups = [(p, pset(p), [r for r in fresh if r["meta"]["prompt"] == p], [r for r in main if r["meta"]["prompt"] == p]) for p in order]
    for s in ("heldout", "standard"):
        ps = [p for p in order if pset(p) == s]
        if ps:
            groups.append(("all %s" % ("held-out" if s == "heldout" else "standard"), s, [r for r in fresh if r["meta"]["prompt"] in ps],
                           [r for r in main if r["meta"]["prompt"] in ps]))
    for name, s, gf, gm in groups:
        if not gf and not gm:
            continue
        c = {"prompt": name, "set": s, "domain": prompt_meta(env, name, "domain", ""), "fresh": cell(gf), "main": cell(gm)}
        data.append(c)
        label = ("**%s**" % name) if name.startswith("all ") else "`%s`" % name
        row = [label, "held-out" if s == "heldout" else "standard", c["domain"] or "-",
               c["fresh"]["runs"], fmt(c["fresh"]["gen_tps"]), fmt(c["fresh"]["misses"], 1), fmt(c["fresh"]["generated"], 0)]
        if has_main_usage(env):
            row += [c["main"]["runs"], fmt(c["main"]["gen_tps"]), fmt(c["main"]["misses"], 1)]
        table.append(row)
    head = ["Prompt", "Set", "Domain", "Fresh: runs", "Fresh: generation tokens/s", "Fresh: SSD misses/token", "Tokens generated"]
    if has_main_usage(env):
        head += ["Main start: runs", "Main start: generation tokens/s", "Main start: SSD misses/token"]
    return head, table, data


def domain_table(runs, env):
    rows = short_rows(runs, env)
    fresh, main = by_start(rows, env, "fresh"), by_start(rows, env, "main")
    dom = lambda r: r["meta"].get("domain") or prompt_meta(env, r["meta"]["prompt"], "domain", "")
    present = {dom(r) for r in rows} - {""}
    order = [d for d in DOMAIN_ORDER if d in present] + sorted(present - set(DOMAIN_ORDER))
    table, data = [], []
    for d in order:
        gm, gf = [r for r in main if dom(r) == d], [r for r in fresh if dom(r) == d]
        prompts = sorted({r["meta"]["prompt"] for r in gm + gf})
        c = {"domain": d, "prompts": prompts,
             "main": {"runs": count(gm), "gen_tps": stat(gm, lambda r: r["run"]["gen_tps"]), "ms_p99": stat(gm, lambda r: r["meta"]["latency_ms"]["p99"]),
                      "misses": stat(gm, lambda r: r["run"]["tiers"]["misses_per_token"])},
             "fresh": {"runs": count(gf), "gen_tps": stat(gf, lambda r: r["run"]["gen_tps"]), "misses": stat(gf, lambda r: r["run"]["tiers"]["misses_per_token"])}}
        data.append(c)
        row = [d, ", ".join("`%s`" % p for p in prompts)]
        if has_main_usage(env):
            row += [c["main"]["runs"], fmt(c["main"]["gen_tps"]), fmt(c["main"]["ms_p99"]), fmt(c["main"]["misses"], 1)]
        row += [c["fresh"]["runs"], fmt(c["fresh"]["gen_tps"]), fmt(c["fresh"]["misses"], 1)]
        table.append(row)
    head = ["Domain", "Prompts"]
    if has_main_usage(env):
        head += ["Main start: runs", "Generation tokens/s", "ms/token p99", "SSD misses/token"]
    head += ["Fresh: runs", "Fresh: generation tokens/s", "Fresh: SSD misses/token"]
    return head, table, data


# ---- cold and warm starts
def gen_seconds(run):
    n, tps = run.get("generated_tokens") or 0, run.get("gen_tps")
    return (n - 1) / tps if tps and n > 1 else None


def coldwarm_table(runs, env):
    cw = env.get("coldwarm") or {}
    first, total = int(cw.get("first") or 0), int(cw.get("tokens") or 0)
    rows = [r for r in runs if r["meta"].get("scenario") == "coldwarm" and r["meta"].get("kind") == "short"]
    table, data = [], []
    for role, label in (("cold", "cold: no usage file (fresh installation)"), ("warm", "warm: statistics learnt from %s teaching runs" % cw.get("teach_runs"))):
        g = [r for r in rows if r["meta"].get("cw_role") == role]
        if not g:
            continue
        whole = [r for r in g if r["meta"].get("tokens") == total]
        pairs = []
        for b in whole:
            a = next((x for x in g if x["meta"].get("tokens") == first and x["meta"].get("repeat") == b["meta"].get("repeat")), None) if first else None
            p = {"usable": b["usable"] and (a is None or a["usable"]), "ok": b["ok_report"] and (a is None or a["ok_report"]),
                 "first_tps": None, "rest_tps": None, "first_misses": None, "rest_misses": None, "note": ""}
            if a is not None and a["run"] is not None and b["run"] is not None:
                na, nb = a["run"].get("generated_tokens") or 0, b["run"].get("generated_tokens") or 0
                ia, ib = a["run"].get("generated_ids") or [], b["run"].get("generated_ids") or []
                ta, tb = gen_seconds(a["run"]), gen_seconds(b["run"])
                ma, mb = get(a, "run", "tiers", "misses"), get(b, "run", "tiers", "misses")
                if na < first:
                    p["note"] = "answer ended at token %d, inside the first window" % na
                elif nb <= na or ib[:na] != ia:
                    p["note"] = "the two runs do not share their first %d tokens" % na if nb > na else "answer ended at token %d" % nb
                elif ta and tb and tb > ta:
                    p["first_tps"] = a["run"]["gen_tps"]
                    p["rest_tps"] = (nb - na) / (tb - ta)
                    p["first_misses"] = get(a, "run", "tiers", "misses_per_token")
                    if ma is not None and mb is not None:
                        p["rest_misses"] = (mb - ma) / float(nb - na)
                    if nb < total:
                        p["note"] = "answer ended at token %d" % nb
            pairs.append(p)

        def pstat(key):
            return stat_values([p[key] for p in pairs if p["usable"]], [p[key] for p in pairs if p["ok"]])
        c = {"start": role, "label": label, "runs": count(g),
             "conversations": sorted({get(r, "run", "effective", "usage_conversations") for r in g if r["run"] is not None and get(r, "run", "effective", "usage_loaded")} - {None}),
             "usage_loaded": sorted({bool(get(r, "run", "effective", "usage_loaded")) for r in g if r["run"] is not None}),
             "gen_tps": stat(whole, lambda r: r["run"]["gen_tps"]), "misses": stat(whole, lambda r: r["run"]["tiers"]["misses_per_token"]),
             "ttft": stat(whole, lambda r: r["run"]["ttft_s"]), "load": stat(whole, lambda r: r["run"]["load_s"]),
             "generated": stat(whole, lambda r: r["run"]["generated_tokens"]),
             "first_tps": pstat("first_tps"), "rest_tps": pstat("rest_tps"), "first_misses": pstat("first_misses"), "rest_misses": pstat("rest_misses"),
             "notes": sorted({p["note"] for p in pairs if p["note"]})}
        data.append(c)
        conv = ", ".join(str(x) for x in c["conversations"]) if c["conversations"] else ("none" if role == "cold" else "-")
        row = [label, conv, c["runs"], fmt(c["generated"], 0), fmt(c["gen_tps"]), fmt(c["misses"], 1)]
        if first:
            row += [fmt(c["first_tps"]), fmt(c["rest_tps"]), fmt(c["first_misses"], 1), fmt(c["rest_misses"], 1)]
        row += [fmt(c["ttft"]), fmt(c["load"], 1), "; ".join(c["notes"]) or ""]
        table.append(row)
    head = ["Start", "Conversations in the usage statistics (engine report, end of run)", "Runs", "Tokens generated", "Generation tokens/s (all)", "SSD misses/token (all)"]
    if first:
        head += ["First %d tokens: tokens/s" % first, "Tokens %d-%d: tokens/s" % (first + 1, total),
                 "First %d: SSD misses/token" % first, "Tokens %d-%d: SSD misses/token" % (first + 1, total)]
    head += ["Time to first token s", "Model load s", "Note"]
    return head, table, data


# ---- resources
def engine_ssd_bytes(r):
    run = r["run"]
    t = (get(run, "tiers_prefill", "ssd_bytes_read") or 0) + (get(run, "tiers", "ssd_bytes_read") or 0)
    ig = run.get("ingest") or {}
    if ig.get("result") == "pass":
        t += ig.get("bytes_read") or 0
    return t


def min_vram_free(r):
    v = [get(r, "meta", "resources", "vram_free_min_gb"), get(r, "run", "effective", "vram_free_gb_end")]
    ig = get(r, "run", "ingest") or {}
    if ig.get("result") == "pass":
        v.append(ig.get("vram_min_free_gb"))
    v = [x for x in v if isinstance(x, (int, float))]
    return min(v) if v else None


def vram_peak_used(r):
    a, b = get(r, "meta", "resources", "vram_used_max_gb"), get(r, "meta", "resources", "vram_used_before_gb")
    return a - b if isinstance(a, (int, float)) and isinstance(b, (int, float)) else None


def ssd_mb_per_token(r):
    n = r["run"].get("generated_tokens") or 0
    b = get(r, "run", "tiers", "ssd_bytes_read")
    return b / 1e6 / (n - 1) if b is not None and n > 1 else None


def run_resources(r):
    """the resource figures of one run, each from the source named in RES_SOURCES"""
    res = r["meta"].get("resources") or {}
    run = r["run"] or {}
    out = {"peak_working_set_gb": res.get("peak_working_set_gb"), "peak_commit_gb": res.get("peak_commit_gb"),
           "process_read_gb": res.get("process_read_gb"), "vram_used_peak_gb": None, "vram_free_min_gb": None,
           "ram_arena_gb": get(run, "effective", "ram_arena_gb"), "arena_pinned": get(run, "effective", "memory_locked"),
           "engine_vram_gb": None, "engine_ssd_read_gb": None, "ssd_mb_per_token": None,
           "ingest_commit_peak_gb": None}
    if r["run"] is not None:
        try:
            out["vram_used_peak_gb"] = vram_peak_used(r)
            out["vram_free_min_gb"] = min_vram_free(r)
            out["engine_vram_gb"] = (run.get("vram_gb") or 0) + (get(run, "effective", "kv_committed_gb") or 0)
            out["engine_ssd_read_gb"] = engine_ssd_bytes(r) / 1e9
            out["ssd_mb_per_token"] = ssd_mb_per_token(r)
            if get(run, "ingest", "result") == "pass":
                out["ingest_commit_peak_gb"] = get(run, "ingest", "commit_peak_gb")
        except (KeyError, TypeError):
            pass
    return out


RES_SOURCES = [
    ("Peak RAM (working set) GB", "the process, read through its handle when it ends (PROCESS_MEMORY_COUNTERS.PeakWorkingSetSize); the pinned RAM arena is part of it"),
    ("Peak commit GB", "the process, same call (PeakPagefileUsage: private memory committed, pinned or not)"),
    ("RAM arena GB", "the run report (effective.ram_arena_gb); \"pinned\" = effective.memory_locked"),
    ("Engine VRAM GB", "the run report at the end of the run: dense model + expert slab (vram_gb) + attention caches (effective.kv_committed_gb)"),
    ("Peak VRAM used GB", "sampled from outside every few seconds with nvidia-smi (whole GPU, minus what was in use just before the run): the report has no peak"),
    ("Min free VRAM GB", "the smallest of: the nvidia-smi samples, the free VRAM the engine saw at the end (effective.vram_free_gb_end) and during a layer-major pass (ingest.vram_min_free_gb)"),
    ("Process reads GB", "the process' I/O counters (IO_COUNTERS.ReadTransferCount): every byte it read, model load included, whether from the disk or from the Windows file cache"),
    ("Engine SSD reads GB", "the engine's own counters: expert reads during the prompt (tiers_prefill.ssd_bytes_read), the layer-major pass (ingest.bytes_read) and the generation (tiers.ssd_bytes_read); the start-up fill of the RAM arena and VRAM is not included"),
    ("SSD MB/token", "tiers.ssd_bytes_read / (generated tokens - 1): expert bytes read from the SSD per generation step, misses and prefetches together"),
]


def res_parts(r):
    m = r["meta"]
    k = m.get("kind")
    if k == "shape":
        lab = "shape %s in / %s out" % (size_label(m.get("shape_in") or 0), m.get("shape_out"))
    elif k == "ctx":
        lab = "context %s%s" % (size_label(m.get("ctx_target") or 0), (" --ingest " + m["ingest"]) if m.get("ingest") else "")
    elif k == "teach":
        lab = "teaching runs"
    else:
        lab = "`%s`" % m.get("prompt")
        if m.get("tokens") and k == "short":
            lab += ", %s tokens" % m.get("tokens")
    return m.get("scenario"), lab, ram_label(str(m.get("ram"))), start_of(r)


def res_label(r):
    return "%s / %s / %s / %s" % res_parts(r)


def resources_table(runs):
    rows = [r for r in runs if r["run"] is not None or r["meta"].get("resources")]
    keys = []
    for r in rows:
        k = res_label(r)
        if k not in keys:
            keys.append(k)
    table, data = [], []
    for k in keys:
        g = [r for r in rows if res_label(r) == k]
        rr = [(r, run_resources(r)) for r in g]

        def s(field):
            return stat_values([x[field] for r, x in rr if r["usable"]], [x[field] for r, x in rr if r["ok_report"] or r["meta"].get("resources")])
        pinned = sorted({x["arena_pinned"] for r, x in rr if x["arena_pinned"] is not None})
        sc, lab, ram, stt = res_parts(g[0])
        c = {"group": k, "scenario": sc, "label": lab, "ram": ram, "start": stt, "shape_in": g[0]["meta"].get("shape_in") or 0, "runs": count(g)}
        for f in ("peak_working_set_gb", "peak_commit_gb", "ram_arena_gb", "engine_vram_gb", "vram_used_peak_gb", "vram_free_min_gb",
                  "process_read_gb", "engine_ssd_read_gb", "ssd_mb_per_token"):
            c[f] = s(f)
        c["arena_pinned"] = pinned
        data.append(c)
        table.append([k, c["runs"], fmt(c["peak_working_set_gb"], 1), fmt(c["peak_commit_gb"], 1),
                      fmt(c["ram_arena_gb"], 1) + ("" if not pinned else (" pinned" if pinned == [True] else " NOT pinned" if pinned == [False] else " partly pinned")),
                      fmt(c["engine_vram_gb"], 2), fmt(c["vram_used_peak_gb"], 2), fmt(c["vram_free_min_gb"], 2), fmt(c["process_read_gb"], 1),
                      fmt(c["engine_ssd_read_gb"], 2), fmt(c["ssd_mb_per_token"], 1)])
    head = ["Scenario / prompt / arena / start", "Runs", "Peak RAM (working set) GB", "Peak commit GB", "RAM arena GB", "Engine VRAM GB",
            "Peak VRAM used GB", "Min free VRAM GB", "Process reads GB", "Engine SSD reads GB", "SSD MB/token"]
    return head, table, data


def det_groups(runs):
    rows = [r for r in runs if r["ok_report"] and "hash" in r and r["meta"].get("kind") in ("short", "ctx")]
    groups = {}
    for r in rows:
        m = r["meta"]
        key = (m["kind"], m["prompt"], m.get("seed"), m.get("effort"), m.get("tokens"), m.get("ingest") or "")
        groups.setdefault(key, []).append(r)
    out = []
    for key, g in groups.items():
        if len(g) < 2:
            continue
        hashes = sorted({r["hash"] for r in g})
        out.append({
            "prompt": key[1], "seed": key[2], "tokens": key[4], "ingest": key[5] or "default", "runs": len(g),
            "ram": sorted({str(r["meta"]["ram"]) for r in g}, key=ram_key),
            "starts": sorted({start_of(r) for r in g}),
            "identical": len(hashes) == 1, "hashes": hashes,
            "generated": sorted({len(r["run"]["generated_ids"]) for r in g}),
        })
    out.sort(key=lambda x: (str(x["prompt"]), x["ingest"], x["tokens"] or 0))
    return out


def session_pairs(runs):
    by_id = {r["meta"]["id"]: r for r in runs}
    out = []
    for r in runs:
        m = r["meta"]
        if m.get("session_role") != "load":
            continue
        a = by_id.get(m.get("session_pair"))
        res = {"save_run": m.get("session_pair"), "load_run": m["id"], "save_at": m.get("save_at"),
               "ram_save": a["meta"]["ram"] if a else None, "ram_load": m.get("ram"), "identical": None, "note": ""}
        if a is None or a["run"] is None or r["run"] is None:
            res["note"] = "missing report"
        else:
            ida, idb = a["run"]["generated_ids"], r["run"]["generated_ids"]
            k = int(m.get("save_at") or 0)
            want = ida[k:]
            res["identical"] = want == idb
            res["compared_tokens"] = len(idb)
            if not res["identical"]:
                n = next((i for i in range(min(len(want), len(idb))) if want[i] != idb[i]), min(len(want), len(idb)))
                res["note"] = "first difference at continued token %d (%d expected, %d generated)" % (n, len(want), len(idb))
            res["save_s"] = get(a, "run", "session", "save_s")
            res["load_s"] = get(r, "run", "session", "load_s")
            b = get(a, "run", "session", "save_bytes")
            res["file_mb"] = round(b / 1e6, 1) if b else None
            res["saved_tokens"] = get(a, "run", "session", "saved_tokens")
        out.append(res)
    return out


# ------------------------------------------------------------------ text
def vram_total(g):
    """the card's memory as nvidia-smi gives it (MiB), shown in GiB as cards are sold ("16 GB" = 16 GiB); old folders: GB"""
    if g.get("vram_total_gib") is not None:
        return "%s GiB" % g["vram_total_gib"]
    return "%s GB" % g.get("vram_total_gb")


def arena_text(env):
    """the main RAM arena of a results folder: a --ram-gb value, or the engine's own choice (-RamGb default)"""
    v = str(env.get("ram_gb"))
    return "the engine's default (no `--ram-gb`)" if v == "default" else "%s GB" % v


def engine_args_text(env):
    """the extra engine options of every run (run_bench.ps1 -EngineArgs), or none"""
    a = env.get("engine_args") or []
    if isinstance(a, str):
        a = a.split()
    return "`%s`" % " ".join(a) if a else "none (default engine settings)"


def env_lines(env):
    g, c, ram, o = env.get("gpu") or {}, env.get("cpu") or {}, env.get("ram") or {}, env.get("os") or {}
    dk = env.get("disk_model") or {}
    e = env.get("engine") or {}
    feats = ", ".join(k for k, v in (e.get("features") or {}).items() if v)
    lines = [
        "- GPU: %s, %s, driver %s%s" % (g.get("name"), vram_total(g), g.get("driver"),
                                           (", PCIe " + g["pcie"]) if g.get("pcie") else ""),
        "- CPU: %s, %s cores / %s threads" % (c.get("model"), c.get("cores"), c.get("threads")),
        "- RAM: %s GiB%s; %s GiB free at the start" % (ram.get("total_gb"), (" at %s MT/s" % ram["speed_mts"]) if ram.get("speed_mts") else "",
                                                     ram.get("free_at_start_gb")),
        "- Model disk: %s (%s%s)" % (dk.get("model"), dk.get("bus"), (", " + dk["media"]) if dk.get("media") else ""),
        "- OS: %s, version %s%s" % (o.get("name"), o.get("version"), (", power plan " + o["power_plan"]) if o.get("power_plan") else ""),
        "- Engine: `%s`, SHA-256 `%s`, options found: %s" % (e.get("file"), (e.get("sha256") or "")[:16], feats),
        "- Settings: profile %s, %s repeat(s), RAM arena %s, %s generated tokens per run, usage statistics (main start): %s, expert file option: %s%s" % (
            env.get("profile"), env.get("repeats"), arena_text(env), env.get("tokens"), env.get("usage_start"), env.get("expert_file_option"),
            (", second expert file option: %s" % env["expert_file2_option"]) if env.get("expert_file2_option") is not None else ""),
        "- Engine options added to every run: %s; RAM that had to be free beyond the arena before a run: %s" % (
            engine_args_text(env), ("%s GB" % env["ram_margin_gb"]) if env.get("ram_margin_gb") is not None else "4.5 GB (not recorded: suite before 1.0.1)"),
        "- Date (UTC): %s" % env.get("started_utc"),
    ]
    return lines


def build(d, busy_cores):
    env = load_json(os.path.join(d, "env.json"))
    opt = lambda name: load_json(os.path.join(d, name)) if os.path.exists(os.path.join(d, name)) else None
    longctx, cwrec, convs = opt("longctx.json"), opt("coldwarm.json"), opt("conversations.json")
    plan = opt("plan.json") or {}
    runs = load_runs(d, busy_cores)
    if not runs:
        raise SystemExit("summarize: no runs/*.meta.json in %s" % d)
    gh, gt, gd = gen_table(runs, env)
    mh, mt, md_, mprompt = mem_table(runs, env)
    ch, ct, cd = ctx_table(runs, longctx)
    sh, st, sd = shapes_table(runs, env, longctx)
    hh, ht, hd = heldout_table(runs, env)
    dh, dt, dd = domain_table(runs, env)
    wh, wt, wd = coldwarm_table(runs, env)
    rh, rt, rd = resources_table(runs)
    dg = det_groups(runs)
    sp = session_pairs(runs)
    flagged = [{"id": r["meta"]["id"], "scenario": r["meta"].get("scenario"), "flags": r["flags"]} for r in runs if r["flags"]]
    used = sum(1 for r in runs if r["usable"])
    scen = env.get("scenarios") or []

    md = ["# nc benchmark results", ""]
    md += ["Machine and settings:", ""] + env_lines(env) + [""]
    xf = [get(r, "run", "effective", "expfile_in_use") for r in runs if r["run"] is not None]
    uc = sorted({get(r, "run", "effective", "usage_conversations") for r in runs if r["run"] is not None and get(r, "run", "effective", "usage_loaded")} - {None})
    # the second expert file (compact records in the RAM arena): reported by engines from 1.1.0 only
    x2 = [get(r, "run", "effective", "expfile2_in_use") for r in runs if r["run"] is not None]
    x2_known = [x for x in x2 if x is not None]
    md += ["- Expert file in use in %d of %d runs with a report%s; usage statistics loaded in %d of them%s" % (
        sum(1 for x in xf if x), len(xf),
        (", second expert file (compact records) in %d of them" % sum(1 for x in x2_known if x)) if x2_known else "",
        sum(1 for r in runs if get(r, "run", "effective", "usage_loaded")),
        (" (%s conversations)" % ", ".join(str(u) for u in uc)) if uc else ""), ""]
    md += ["%d runs, %d used in the statistics, %d flagged (listed at the end). Values: median [min-max] over the repeats; "
           "\"*\" = computed from flagged runs only." % (len(runs), used, len(flagged)), ""]
    md += ["## Generation speed", "",
           "Each prompt with its fixed seed, %s generated tokens, RAM arena %s, engine options: %s, main usage statistics." % (
               env.get("tokens"), arena_text(env), engine_args_text(env)), ""]
    md += [md_table(gh, gt) if gt else "(no run)", ""]
    md += ["## Memory sweep", "", "Prompt `%s`, generation speed against the RAM arena given to the experts (`--ram-gb`)." % mprompt, ""]
    md += [md_table(mh, mt) if mt else "(no run)", ""]
    md += ["## Long context", "",
           "Prompts assembled from the repository's own source files (bench/longctx.py); %s tokens generated after each." % env.get("context_gen_tokens"), ""]
    md += [md_table(ch, ct) if ct else "(no run)", ""]
    for s in env.get("skipped") or []:
        if s.get("scenario", "context") == "context":
            md.append("- context %s tokens not measured: %s" % (s.get("ctx_target"), s.get("reason")))
    if longctx:
        cp = longctx.get("corpus", {})
        md += ["", "Corpus: %s files, %s characters, SHA-256 `%s`." % (cp.get("files"), cp.get("chars"), (cp.get("sha256") or "")[:16]), ""]
    if "shapes" in scen or st:
        md += ["## Fixed request shapes", "",
               "One request of a given size: a long prompt from the same licence-clean corpus as the long-context scenario, given as token ids "
               "to `nc bench`, which has no end-of-answer stop: exactly the requested number of tokens is generated (greedy). \"Prompt tokens\" "
               "is the exact count fed; \"Request time\" runs from the prompt hand-over to the last token (prompt + generation windows of the "
               "report); \"Process wall\" adds the model load. \"End of answer\" says where the model's own answer ended, when it ended before "
               "the requested length.", ""]
        md += [md_table(sh, st) if st else "(no run)", ""]
        for s in env.get("skipped") or []:
            if s.get("scenario") == "shapes":
                md.append("- shape %s not measured: %s" % (s.get("shape"), s.get("reason")))
        md.append("")
    if "heldout" in scen or ht:
        md += ["## Held-out prompts", "",
               "Held-out prompts (%d in this run, of the ten in prompts/) that no usage statistics of the project and no teaching run of this suite have seen, next to the standard prompts. "
               "\"Fresh\" = no usage file, as in a new installation (the published tree ships none); \"main start\" = %s. %s generated tokens, "
               "RAM arena %s." % (len(get(env, "heldout", "prompts", default=[]) or []), env.get("usage_start"), env.get("tokens"), arena_text(env)), ""]
        md += [md_table(hh, ht) if ht else "(no run)", ""]
    if "domain" in scen or dt:
        md += ["## Domains", "", "Every prompt of the run grouped by domain (prompts/prompts.json), same arena and token budget.", ""]
        md += [md_table(dh, dt) if dt else "(no run)", ""]
        if convs:
            for k, v in convs.items():
                md.append("- `%s` is a conversation of %s turns given as %s token ids (bench/chatids.py), SHA-256 `%s`." % (k, v.get("turns"), v.get("tokens"), (v.get("ids_sha256") or "")[:16]))
            md.append("")
    if "coldwarm" in scen or wt:
        cw = env.get("coldwarm") or {}
        md += ["## Cold and warm starts", "",
               "Prompt `%s` (held-out), %s generated tokens. Cold = no usage file, the first run of a new installation. Warm = a frozen copy "
               "of the statistics learnt by %s teaching runs of the standard prompts (%s), which never include the measured prompt." % (
                   cw.get("prompt"), cw.get("tokens"), cw.get("teach_runs"), ", ".join("`%s`" % p for p in cw.get("teach_prompts") or [])), ""]
        if cw.get("first"):
            md += ["The run report has no per-token times, so each start is run twice with the same seed, once for %d tokens and once for %s: "
                   "both generate the same first tokens (checked), and the rate of tokens %d-%s is (tokens of the long run - %d) / (its "
                   "generation time - that of the short run); the SSD misses likewise." % (cw["first"], cw.get("tokens"), cw["first"] + 1, cw.get("tokens"), cw["first"]), ""]
        md += [md_table(wh, wt) if wt else "(no run)", ""]
        if cwrec:
            md += ["Guarantee: %s. Measured prompt in the teaching set: %s; learnt file unchanged after it was frozen: %s." % (
                cwrec.get("guarantee"), "**yes**" if cwrec.get("measured_prompt_in_teaching") else "no", cwrec.get("learn_file_unchanged_after_freeze")), ""]
    md += ["## Resources per run", "",
           "Median [min-max] per configuration. Every run's own figures are in `runs/<run>.meta.json` (\"resources\") and in summary.json.", ""]
    md += [md_table(rh, rt) if rt else "(no run)", ""]
    md += ["Sources:", ""] + ["- %s: %s." % (a, b) for a, b in RES_SOURCES] + [""]
    md += ["## Determinism", "",
           "Runs with the same prompt, seed, token budget and ingestion option must generate the same token ids, whatever the RAM arena "
           "and whatever usage statistics they start from.", ""]
    if dg:
        md.append(md_table(["Prompt", "Seed", "Tokens", "`--ingest`", "Runs", "RAM arenas", "Starts", "Same tokens", "Hash of the ids"],
                           [["`%s`" % g["prompt"], g["seed"], g["tokens"], g["ingest"], g["runs"], ", ".join(ram_label(x) for x in g["ram"]),
                             ", ".join(g["starts"]), "yes" if g["identical"] else "**NO**", " / ".join("`%s`" % h for h in g["hashes"])] for g in dg]))
    else:
        md.append("(no group of two runs or more)")
    md.append("")
    if sp:
        md += ["## Sessions", "", "A run saves its session halfway through; another process loads it and continues: the continued tokens must equal "
               "the second half of the uninterrupted run.", ""]
        md.append(md_table(["Saved at token", "RAM save / load", "Continued tokens", "Identical", "Save s", "Load s", "File MB", "Note"],
                           [[p["save_at"], "%s / %s GB" % (p["ram_save"], p["ram_load"]), p.get("compared_tokens", "-"),
                             "-" if p["identical"] is None else ("yes" if p["identical"] else "**NO**"),
                             "%.2f" % p["save_s"] if p.get("save_s") is not None else "-", "%.2f" % p["load_s"] if p.get("load_s") is not None else "-",
                             p.get("file_mb") if p.get("file_mb") is not None else "-", p["note"] or ""] for p in sp]))
        md.append("")
    md += ["## Flagged runs", ""]
    if flagged:
        for f in flagged:
            md.append("- `%s` (%s): %s" % (f["id"], f["scenario"], "; ".join(f["flags"])))
    else:
        md.append("none")
    md.append("")

    # ---- README block
    rb = [START, ""]
    g, c = env.get("gpu") or {}, env.get("cpu") or {}
    eng = env.get("engine") or {}
    rb.append("Measured with `bench/run_bench.ps1 -Profile %s` on %s (%s), %s, %s GiB RAM, %s SSD; Windows %s; engine `%s` (SHA-256 `%s`), %s (UTC)." % (
                  env.get("profile"), g.get("name"), vram_total(g), c.get("model"), (env.get("ram") or {}).get("total_gb"),
                  (env.get("disk_model") or {}).get("bus"), (env.get("os") or {}).get("build"), eng.get("file"), (eng.get("sha256") or "")[:12],
                  (env.get("started_utc") or "")[:10]))
    rb.append("")
    rb.append("Conditions: one engine process per run (model load excluded from every rate), %s repeat(s) of each generation, memory and short-context configuration (the shapes, held-out, cold / warm and session runs have fewer: see the Runs columns of summary.md), runs interleaved; "
              "RAM arena %s unless stated; engine options added to every run: %s; %s generated tokens per short-prompt run (%s after each long context); each prompt has a fixed "
              "seed; every run starts from its own copy of its usage statistics (\"main\" = %s; \"fresh\" = no usage file, as in a new installation). "
              "Cells: median [min-max] over the repeats; \"*\" = only flagged runs (busy machine, degraded engine) were available; %d of %d runs used, "
              "%d flagged. Tokens/s count generated tokens from the second to the last (the first one ends the prompt); time to first token "
              "includes the prompt; GB in the tables = 10^9 bytes (`--ram-gb` and the sizes of the machine's RAM and VRAM are in GiB). Method and every column: `bench/README.md`." % (
                  env.get("repeats"), ("`--ram-gb %s`" % env.get("ram_gb")) if str(env.get("ram_gb")) != "default" else arena_text(env),
                  engine_args_text(env), env.get("tokens"), env.get("context_gen_tokens"), env.get("usage_start"),
                  used, len(runs), len(flagged)))
    rb.append("")
    if gt:
        rb += [md_table(["Prompt", "Generation tokens/s", "ms/token p99", "Time to first token s"], [[r[0], r[2], r[5], r[7]] for r in gt]), ""]
    if mt and len(mt) > 1:
        rb += [md_table(["`--ram-gb`", "Generation tokens/s", "SSD misses/token"], [[r[0], r[5], r[7]] for r in mt]), ""]
    if ct:
        rb += [md_table(["Context", "Prompt tokens", "Ingestion", "Ingestion tokens/s", "Time to first token s", "Generation tokens/s after"],
                        [[r[0], r[3], r[4], r[5], r[7], r[8]] for r in ct]), ""]
    if st:
        rb += [md_table(["Request (in / out tokens)", "Prompt tokens", "Ingestion tokens/s", "Time to first token s", "Generation tokens/s", "Request time s"],
                        [[r[0], r[2], r[5], r[6], r[7], r[8]] for r in st]), ""]
    agg = [x for x in hd if x["prompt"].startswith("all ")]
    if agg:
        rows = []
        for x in agg:
            name = "held-out prompts" if x["set"] == "heldout" else "standard prompts"
            if x["fresh"]["gen_tps"]:
                rows.append([name, "fresh installation", fmt(x["fresh"]["gen_tps"]), fmt(x["fresh"]["misses"], 1)])
            if has_main_usage(env) and x["main"]["gen_tps"]:
                rows.append([name, "main usage file", fmt(x["main"]["gen_tps"]), fmt(x["main"]["misses"], 1)])
        rb += [md_table(["Prompts", "Starting statistics", "Generation tokens/s", "SSD misses/token"], rows), ""]
    if dd:
        side = "main" if has_main_usage(env) else "fresh"
        rb += [md_table(["Domain (%s start)" % side, "Generation tokens/s", "SSD misses/token"],
                        [[x["domain"], fmt(x[side]["gen_tps"]), fmt(x[side]["misses"], 1)] for x in dd]), ""]
    if wt:
        first = int((env.get("coldwarm") or {}).get("first") or 0)
        if first:
            rb += [md_table(["Start", "Generation tokens/s", "First %d tokens: tokens/s" % first, "After them: tokens/s"],
                            [[x["label"], fmt(x["gen_tps"]), fmt(x["first_tps"]), fmt(x["rest_tps"])] for x in wd]), ""]
        else:
            rb += [md_table(["Start", "Generation tokens/s", "SSD misses/token"], [[x["label"], fmt(x["gen_tps"]), fmt(x["misses"], 1)] for x in wd]), ""]
    main_ram = ram_label(str(env.get("ram_gb")))
    gres = [x for x in rd if x["scenario"] in ("gen", "heldout", "domain") and x["start"] == "main" and x["ram"] == main_ram] or \
        [x for x in rd if x["scenario"] in ("gen", "heldout", "domain") and x["ram"] == main_ram]
    big = sorted([x for x in rd if x["scenario"] == "shapes"], key=lambda x: x["shape_in"])
    if gres or big:
        rows = []
        for x in gres[:1] + big[-1:]:
            rows.append([x["label"], fmt(x["peak_working_set_gb"], 1), fmt(x["vram_used_peak_gb"], 1), fmt(x["vram_free_min_gb"], 1),
                         fmt(x["ssd_mb_per_token"], 1)])
        rb += [md_table(["Run", "Peak RAM GB", "Peak VRAM used GB", "Min free VRAM GB", "SSD MB per generated token"], rows), ""]
    if dg:
        ok = all(x["identical"] for x in dg)
        rb.append("Determinism: %d group(s) of repeated runs, %s." % (len(dg), "identical tokens in every group" if ok else "**differences found**"))
    if sp:
        oks = [p["identical"] for p in sp if p["identical"] is not None]
        rb.append("Sessions: %d save / reload pair(s), %s." % (len(sp), "identical continuation" if oks and all(oks) else "**not identical or not measured**"))
    rb += ["", END]

    md += ["## Block for the README", "", "\n".join(rb), ""]
    summary = {
        "schema": "nc-bench-summary/2", "env": env, "busy_cores": busy_cores, "longctx": longctx, "coldwarm_record": cwrec, "conversations": convs,
        "generation": gd, "memory": md_, "context": cd, "shapes": sd, "heldout": hd, "domains": dd, "coldwarm": wd, "resources": rd,
        "resource_sources": dict(RES_SOURCES), "determinism": dg, "sessions": sp, "flagged": flagged,
        "runs": [{
            "id": r["meta"]["id"], "scenario": r["meta"].get("scenario"), "kind": r["meta"].get("kind"), "prompt": r["meta"].get("prompt"),
            "start": start_of(r), "ram": r["meta"].get("ram"), "ingest": r["meta"].get("ingest"), "repeat": r["meta"].get("repeat"),
            "usable": r["usable"], "flags": r["flags"],
            "gen_tps": get(r, "run", "gen_tps"), "prefill_tps": get(r, "run", "prefill_tps"), "ttft_s": get(r, "run", "ttft_s"),
            "load_s": get(r, "run", "load_s"), "prompt_tokens": get(r, "run", "prompt_tokens"),
            "generated_tokens": get(r, "run", "generated_tokens"), "requested_tokens": r["meta"].get("tokens"), "stop_reason": get(r, "run", "stop_reason"),
            "misses_per_token": get(r, "run", "tiers", "misses_per_token"),
            "latency_ms": r["meta"].get("latency_ms"), "ids_hash": r.get("hash"), "wall_s": r["meta"].get("wall_s"),
            "resources": run_resources(r),
        } for r in runs],
        "plan_skipped": plan.get("skipped"),
    }
    return "\n".join(md), json.dumps(summary, indent=2, ensure_ascii=False) + "\n", "\n".join(rb)


# ------------------------------------------------------------------ privacy guard
def scrub(text):
    """last line of defence: account / host names and absolute paths never leave in the outputs"""
    # paths first (reduced to their last component), then the names wherever they are left (any case, also inside a
    # word), except inside JSON keys (written by the engine and this script, never personal): a short account name such as
    # "gen" must not turn "gen_tps" into another key
    text = re.sub(r'(?<![A-Za-z0-9])[A-Za-z]:(?:\\\\|\\|/)[^"\s<>|*?`]*',
                  lambda m: "<path>/" + ([p for p in re.split(r"[\\/]+", m.group(0)) if p] or [""])[-1], text)
    for n in {os.environ.get("USERNAME", ""), os.environ.get("COMPUTERNAME", ""), os.path.basename(os.environ.get("USERPROFILE", ""))}:
        if n and len(n) >= 3:
            text = re.sub(r'("[A-Za-z0-9_]+"(?=\s*:))|' + re.escape(n), lambda m: m.group(1) or "<redacted>", text, flags=re.IGNORECASE)
    return text


def write(path, text):
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def main():
    ap = argparse.ArgumentParser(description="tables of a bench/run_bench.ps1 results folder")
    ap.add_argument("results", help="results folder (holds env.json and runs/)")
    ap.add_argument("--busy-cores", type=float, default=1.0,
                    help="flag a run when other programs used more than this many CPU cores during its prefill or generation (default 1.0)")
    ap.add_argument("--readme", help="a README whose block between %s and %s is replaced by the new one" % (START, END))
    a = ap.parse_args()
    md, js, block = build(a.results, a.busy_cores)
    md, js, block = scrub(md), scrub(js), scrub(block)
    write(os.path.join(a.results, "summary.md"), md)
    write(os.path.join(a.results, "summary.json"), js)
    print("summary: %s" % os.path.join(os.path.basename(os.path.normpath(a.results)), "summary.md"))
    if a.readme:
        with open(a.readme, "r", encoding="utf-8", newline="") as fh:       # line ends kept as they are
            t = fh.read()
        i, j = t.find(START), t.find(END)
        if i < 0 or j < i:
            print("summarize: %s has no %s ... %s block; nothing changed" % (os.path.basename(a.readme), START, END), file=sys.stderr)
            return 2
        if "\r\n" in t:
            block = block.replace("\n", "\r\n")
        t = t[:i] + block + t[j + len(END):]
        with open(a.readme, "w", encoding="utf-8", newline="") as fh:
            fh.write(t)
        print("README block replaced in %s" % os.path.basename(a.readme))
    return 0


if __name__ == "__main__":
    sys.exit(main())
