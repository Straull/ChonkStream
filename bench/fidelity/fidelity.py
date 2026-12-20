#!/usr/bin/env python3
"""fidelity.py - analysis half of the fidelity benchmark (bench/fidelity). Standard library + numpy only.

fidelity.ps1 runs the engine and calls the subcommands below; every one can also be run by hand:

  prep      --manifest M --chat-ids DIR --out-ids DIR [--set quick|full] [--write]
            The engine's `nc tokens` output for a text is the chat prompt BOS [MODEL_SETTINGS]...[/MODEL_SETTINGS]
            [INST] text [/INST]; the evaluation sequence is BOS + the tokens between [INST] and [/INST]. Checks the
            text SHA-256 and the ids against the manifest (--write: record them instead; for maintainers).
  fullpos   --ids F --stride S --out F       positions 0, S, 2S, ... of the rows nc score will produce (full rows kept)
  refprep   --refs refs.json --ref-dir DIR --out DIR      ids / full-pos files for the reference dumps that exist
  analyze   --run DIR --manifest M --refs refs.json [--ref-dir DIR] [--set quick|full] --json OUT --md OUT

Definitions (see README.md): a sequence of n ids gives n - 1 scored positions; row i holds the logits after ids[0..i]
and its target is ids[i + 1]. NLL = -mean(log softmax(row)[target]) in nats, perplexity = exp(NLL).
"""
import argparse
import hashlib
import json
import math
import os
import sys
import zipfile

import numpy as np

BOS, INST, END_INST = 1, 3, 4      # Tekken control ids of Mistral 5 Nano (checked against `nc tokens` output in prep)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_ids(p):
    with open(p, "r", encoding="ascii") as f:
        t = f.read().replace("\n", ",").replace(" ", ",")
    return [int(x) for x in t.split(",") if x.strip()]


def ids_text(ids):
    return ",".join(str(int(x)) for x in ids)


def write_text(p, s):
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write(s)


def load_json(p):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def texts_of(man, which):
    return [t for t in man["texts"] if which == "full" or t["set"] == "quick"]


# ------------------------------------------------------------------------------------------------ prep
def cmd_prep(a):
    man = load_json(a.manifest)
    tdir = os.path.dirname(os.path.abspath(a.manifest))
    bad = 0
    for t in texts_of(man, a.set):
        chat = read_ids(os.path.join(a.chat_ids, t["name"] + ".chat"))
        if chat[0] != BOS or chat[-1] != END_INST or INST not in chat:
            sys.exit("prep: %s: the tokenizer output is not BOS ... [INST] text [/INST]" % t["name"])
        k = chat.index(INST)
        ids = [BOS] + chat[k + 1:-1]
        s = ids_text(ids)
        sh_text = sha256_file(os.path.join(tdir, t["file"]))
        sh_ids = hashlib.sha256(s.encode("ascii")).hexdigest()
        write_text(os.path.join(a.out_ids, t["name"] + ".ids"), s + "\n")
        if a.write:
            t["sha256"], t["bytes"] = sh_text, os.path.getsize(os.path.join(tdir, t["file"]))
            t["n_ids"], t["scored_tokens"], t["ids_sha256"] = len(ids), len(ids) - 1, sh_ids
            write_text(os.path.join(tdir, "ids", t["name"] + ".ids"), s + "\n")
            print("prep: %-22s %5d ids  text %s  ids %s" % (t["name"], len(ids), sh_text[:16], sh_ids[:16]))
            continue
        ok = sh_text == t.get("sha256") and sh_ids == t.get("ids_sha256")
        print("prep: %-22s %5d ids  text sha256 %s  ids sha256 %s  %s" % (t["name"], len(ids), sh_text[:16], sh_ids[:16],
              "OK" if ok else "MISMATCH (text %s, ids %s)" % ("same" if sh_text == t.get("sha256") else "CHANGED",
                                                               "same" if sh_ids == t.get("ids_sha256") else "DIFFERENT")))
        bad += not ok
    if a.write:
        write_text(a.manifest, json.dumps(man, indent=1, ensure_ascii=False) + "\n")
    if bad:
        sys.exit("prep: %d text(s) do not match the manifest: the figures would not be comparable" % bad)


# ------------------------------------------------------------------------------------------------ fullpos / refprep
def cmd_fullpos(a):
    n = len(read_ids(a.ids)) - 1
    write_text(a.out, ",".join(str(i) for i in range(0, n, a.stride)) + "\n")


def npz_member(path, key):
    with zipfile.ZipFile(path) as z:
        with z.open(key + ".npy") as f:
            return np.lib.format.read_array(f)


def npz_has(path, key):
    with zipfile.ZipFile(path) as z:
        return (key + ".npy") in z.namelist()


def dump_rows(path):
    """(ids, rows) of a reference dump: rows = the token rows of its logits."""
    ids = npz_member(path, "ids").astype(np.int64)
    if npz_has(path, "logit_rows"):
        rows = npz_member(path, "logit_rows").astype(np.int64)
    else:
        with zipfile.ZipFile(path) as z, z.open("logits.npy") as f:
            ver = np.lib.format.read_magic(f)
            shape = (np.lib.format.read_array_header_1_0(f) if ver == (1, 0) else np.lib.format.read_array_header_2_0(f))[0]
        rows = np.arange(shape[0], dtype=np.int64)
    return ids, rows


def cmd_refprep(a):
    refs = load_json(a.refs)
    os.makedirs(a.out, exist_ok=True)
    plan = {}
    for r in refs["dumps"]:
        p = os.path.join(a.ref_dir, r["file"])
        if not os.path.exists(p):
            print("refprep: %s: not found, skipped" % r["file"])
            continue
        ids, rows = dump_rows(p)
        run = r.get("engine_run", r["name"])
        plan.setdefault(run, {"ids": None, "rows": set(), "kv": r["kv"], "iq": r["iq"]})
        e = plan[run]
        if e["ids"] is None or len(ids) > len(e["ids"]):
            if e["ids"] is not None and list(e["ids"]) != list(ids[:len(e["ids"])]):
                sys.exit("refprep: %s: ids are not a continuation of the other dumps of run %s" % (r["file"], run))
            e["ids"] = ids
        elif list(e["ids"][:len(ids)]) != list(ids):
            sys.exit("refprep: %s: ids are not a prefix of run %s" % (r["file"], run))
        e["rows"].update(int(x) for x in rows)
        print("refprep: %-22s %5d ids, %3d logit rows -> engine run %s (--kv %s --iq %s)" % (r["file"], len(ids), len(rows), run, r["kv"], r["iq"]))
    out = []
    for run, e in plan.items():
        # nc score writes rows 0..n-2 (row i is followed by its target ids[i+1]); a dump also holds the row of the LAST id,
        # so one placeholder target (BOS) is appended: it is never fed to the model and changes no logit of rows < n
        ids = list(int(x) for x in e["ids"]) + [BOS]
        write_text(os.path.join(a.out, run + ".ids"), ids_text(ids) + "\n")
        write_text(os.path.join(a.out, run + ".pos"), ",".join(str(x) for x in sorted(e["rows"])) + "\n")
        out.append({"run": run, "kv": e["kv"], "iq": e["iq"], "n_ids": len(ids) - 1, "rows": len(e["rows"])})
    write_text(os.path.join(a.out, "plan.json"), json.dumps(out, indent=1) + "\n")


# ------------------------------------------------------------------------------------------------ analysis helpers
def load_score(p):
    d = np.load(p)
    return {k: d[k] for k in d.files}


def log_softmax64(x):
    x = x.astype(np.float64)
    m = x.max(axis=-1, keepdims=True)
    return x - (m + np.log(np.exp(x - m).sum(axis=-1, keepdims=True)))


def q(v, p):
    return float(np.quantile(v, p)) if len(v) else None


def fmt(x, f="%.4g"):
    if x is None:
        return "n/a"
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return str(x)
    return f % x


def compare_rows(a, b):
    """a = reference rows, b = rows under test, [R][V] f32. Top-1, logit differences, KL(a || b)."""
    la, lb = log_softmax64(a), log_softmax64(b)
    kl = (np.exp(la) * (la - lb)).sum(axis=1)
    d = np.abs(a.astype(np.float64) - b.astype(np.float64))
    return {"rows": int(a.shape[0]), "top1_agree": int((a.argmax(1) == b.argmax(1)).sum()),
            "max_abs_logit_diff": float(d.max()), "max_abs_logit": float(np.abs(a).max()),
            "rel_max_diff": float(d.max() / np.abs(a).max()),
            "mean_kl": float(kl.mean()), "max_kl": float(kl.max()),
            "row_max_abs_diff": [float(x) for x in d.max(axis=1)]}


# ------------------------------------------------------------------------------------------------ analyze: parts
def part_ppl(run, man, which):
    res = {"texts": [], "modes": {}}
    tot = {}
    for t in texts_of(man, which):
        row = {"name": t["name"], "set": t["set"], "lang": t["lang"], "domain": t["domain"]}
        for m in ("fp32", "fp8"):
            p = os.path.join(run, "score", "%s.%s.npz" % (t["name"], m))
            if not os.path.exists(p):
                continue
            s = load_score(p)
            ids = read_ids(os.path.join(run, "ids", t["name"] + ".ids"))
            if list(s["ids"]) != ids:
                sys.exit("analyze: %s: the score file was made from other ids" % p)
            lp = s["logprob_target"]
            n = len(lp)
            nll = float(-lp.sum() / n)
            row[m] = {"scored_tokens": n, "nll": nll, "ppl": math.exp(nll)}
            acc = tot.setdefault(m, [0.0, 0])
            acc[0] += float(-lp.sum())
            acc[1] += n
        res["texts"].append(row)
    for m, (s, n) in tot.items():
        res["modes"][m] = {"scored_tokens": n, "texts": sum(1 for r in res["texts"] if m in r), "nll": s / n, "ppl": math.exp(s / n)}
    return res


def part_fp8(run, man, which):
    per, all_agree, all_n, dis_m, all_m, nll_d, kl_rows, kd = [], 0, 0, [], [], [], [], []
    max_full, max_topk, full_rows = 0.0, 0.0, 0
    for t in texts_of(man, which):
        p32 = os.path.join(run, "score", "%s.fp32.npz" % t["name"])
        p8 = os.path.join(run, "score", "%s.fp8.npz" % t["name"])
        if not (os.path.exists(p32) and os.path.exists(p8)):
            continue
        a, b = load_score(p32), load_score(p8)
        if list(a["ids"]) != list(b["ids"]):
            sys.exit("analyze: %s: fp32 and fp8 scores of different ids" % t["name"])
        n = len(a["logprob_target"])
        t32, t8 = a["topk_ids"][:, 0], b["topk_ids"][:, 0]
        agree = t32 == t8
        margin = (a["topk_logits"][:, 0] - a["topk_logits"][:, 1]).astype(np.float64)
        # largest logit difference over every row, restricted to the fp32 top-K tokens that are also in the fp8 top-K
        mt = 0.0
        for i in range(n):
            pos8 = {int(x): j for j, x in enumerate(b["topk_ids"][i])}
            for j, x in enumerate(a["topk_ids"][i]):
                k = pos8.get(int(x))
                if k is not None:
                    mt = max(mt, abs(float(a["topk_logits"][i, j]) - float(b["topk_logits"][i, k])))
        item = {"name": t["name"], "rows": n, "top1_agree": int(agree.sum()),
                "disagree_positions": [int(i) for i in np.nonzero(~agree)[0]],
                "disagree_fp32_margins": [float(margin[i]) for i in np.nonzero(~agree)[0]],
                "nll_fp32": float(-a["logprob_target"].mean()), "nll_fp8": float(-b["logprob_target"].mean()),
                "max_abs_logit_diff_topk": mt}
        if a["full_logits"].shape[0] and list(a["full_pos"]) == list(b["full_pos"]):
            c = compare_rows(a["full_logits"], b["full_logits"])
            item["full_rows"] = c["rows"]
            item["full_mean_kl"], item["full_max_kl"] = c["mean_kl"], c["max_kl"]
            item["full_max_abs_logit_diff"], item["full_rel_max_diff"] = c["max_abs_logit_diff"], c["rel_max_diff"]
            la, lb = log_softmax64(a["full_logits"]), log_softmax64(b["full_logits"])
            kl_rows.append((np.exp(la) * (la - lb)).sum(axis=1))
            max_full = max(max_full, c["max_abs_logit_diff"])
            full_rows += c["rows"]
        per.append(item)
        all_agree += int(agree.sum())
        all_n += n
        dis_m.extend(margin[~agree].tolist())
        all_m.extend(margin.tolist())
        nll_d.append((n, item["nll_fp8"] - item["nll_fp32"]))
        max_topk = max(max_topk, mt)
        kd.extend(np.abs(a["logprob_target"] - b["logprob_target"]).tolist())
    if not per:
        return None
    kl = np.concatenate(kl_rows) if kl_rows else np.zeros(0)
    all_m = np.array(all_m)
    return {"texts": per, "rows": all_n, "top1_agree": all_agree, "top1_agree_rate": all_agree / all_n,
            "disagreements": all_n - all_agree,
            "disagree_margin_fp32": {"max": max(dis_m) if dis_m else None, "median": q(dis_m, 0.5)},
            "margin_fp32_all_rows": {"median": q(all_m, 0.5), "p10": q(all_m, 0.1),
                                     "share_below_max_disagree_margin": float((all_m <= max(dis_m)).mean()) if dis_m else None},
            "full_rows": full_rows, "mean_kl": float(kl.mean()) if len(kl) else None, "max_kl": float(kl.max()) if len(kl) else None,
            "max_abs_logit_diff_full_rows": max_full if full_rows else None, "max_abs_logit_diff_topk_all_rows": max_topk,
            "nll_delta_fp8_minus_fp32": sum(n * d for n, d in nll_d) / all_n,
            "mean_abs_target_logprob_diff": float(np.mean(kd))}


def part_ref(run, refs, ref_dir):
    out = []
    for r in refs["dumps"]:
        p = os.path.join(ref_dir, r["file"]) if ref_dir else None
        run_name = r.get("engine_run", r["name"])
        sp = os.path.join(run, "ref", run_name + ".npz")
        if not p or not os.path.exists(p) or not os.path.exists(sp):
            out.append({"name": r["name"], "file": r["file"], "status": "not run"})
            continue
        ids, rows = dump_rows(p)
        ref = npz_member(p, "logits")
        s = load_score(sp)
        if list(s["ids"][:len(ids)]) != [int(x) for x in ids]:
            sys.exit("analyze: %s: engine run on other ids" % r["file"])
        fp = {int(x): i for i, x in enumerate(s["full_pos"])}
        eng = np.stack([s["full_logits"][fp[int(t)]] for t in rows])
        c = compare_rows(ref, eng)
        c.update({"name": r["name"], "file": r["file"], "kv": r["kv"], "iq": r["iq"], "status": "compared",
                  "sequence_tokens": int(len(ids)), "first_row": int(rows[0]), "last_row": int(rows[-1]),
                  "counted": not r.get("duplicate", False), "judged": r.get("judged", True), "role": r.get("role", ""),
                  "ids_sha256": hashlib.sha256(ids_text(ids).encode("ascii")).hexdigest(),
                  "engine_run": run_name})
        out.append(c)
    return out


def part_exact(run):
    p = os.path.join(run, "exact", "plan.json")
    if not os.path.exists(p):
        return None
    plan = load_json(p)
    rows = {}
    for c in plan["configs"]:
        sp = os.path.join(run, "exact", c["name"] + ".npz")
        if not os.path.exists(sp):
            continue
        s = load_score(sp)
        fl = np.ascontiguousarray(s["full_logits"].astype("<f4"))
        rows[c["name"]] = {"cfg": c, "logits": fl, "sha256": hashlib.sha256(fl.tobytes()).hexdigest(),
                           "lp_sha256": hashlib.sha256(np.ascontiguousarray(s["logprob_target"].astype("<f8")).tobytes()).hexdigest()}
    if "base" not in rows:
        return None
    base = rows["base"]
    res = {"rows": int(base["logits"].shape[0]), "base": {"args": base["cfg"]["args"], "sha256": base["sha256"]}, "checks": []}
    for name, r in rows.items():
        if name == "base":
            continue
        same = r["sha256"] == base["sha256"]
        item = {"name": name, "label": r["cfg"]["label"], "args": r["cfg"]["args"], "expect": r["cfg"]["expect"],
                "sha256": r["sha256"], "bit_identical": same}
        if not same:
            c = compare_rows(base["logits"], r["logits"])
            item.update({"max_abs_logit_diff": c["max_abs_logit_diff"], "rel_max_diff": c["rel_max_diff"],
                         "top1_agree": c["top1_agree"], "mean_kl": c["mean_kl"]})
        item["verdict"] = ("PASS" if same else "FAIL") if r["cfg"]["expect"] == "identical" else ("identical" if same else "measured difference")
        res["checks"].append(item)
    return res


def part_det(run):
    p = os.path.join(run, "det", "plan.json")
    if not os.path.exists(p):
        return None
    plan = load_json(p)
    runs = []
    for c in plan["runs"]:
        jp = os.path.join(run, "det", c["name"] + ".json")
        if not os.path.exists(jp):
            continue
        j = load_json(jp)
        g = [int(x) for x in j.get("generated_ids", [])]
        runs.append({"name": c["name"], "label": c["label"], "args": c["args"], "tokens": len(g),
                     "ids_sha256": hashlib.sha256(ids_text(g).encode("ascii")).hexdigest(), "ids": g})
    if len(runs) < 2:
        return {"runs": runs, "verdict": "not run"}
    same = all(r["ids"] == runs[0]["ids"] for r in runs[1:])
    return {"runs": runs, "prompt": plan.get("prompt"), "verdict": "PASS" if same and runs[0]["tokens"] > 0 else "FAIL"}


# ------------------------------------------------------------------------------------------------ analyze
def cmd_analyze(a):
    man = load_json(a.manifest)
    refs = load_json(a.refs)
    meta = load_json(os.path.join(a.run, "meta.json")) if os.path.exists(os.path.join(a.run, "meta.json")) else {}
    R = {"format": 1, "meta": meta, "set": a.set,
         "perplexity": part_ppl(a.run, man, a.set), "fp8_vs_fp32": part_fp8(a.run, man, a.set),
         "engine_vs_reference": part_ref(a.run, refs, a.ref_dir), "exactness": part_exact(a.run),
         "determinism": part_det(a.run)}
    for r in R["engine_vs_reference"]:
        r.pop("row_max_abs_diff", None) if r.get("status") != "compared" else None
    write_text(a.json, json.dumps(R, indent=1) + "\n")
    write_text(a.md, render_md(R))
    print("analyze: %s, %s" % (os.path.basename(a.json), os.path.basename(a.md)))


def render_md(R):
    L = []
    meta = R["meta"]
    L.append("# Fidelity benchmark: results")
    L.append("")
    L.append("Run: %s, set `%s`, engine `%s` (SHA-256 %s), %s." % (
        meta.get("date", "?"), R["set"], meta.get("engine_name", "?"), meta.get("engine_sha256", "?")[:16], meta.get("machine", "?")))
    L.append("")
    blk = []
    blk.append("Fidelity is measured against the project's own NumPy reference (`ref/ncref.py`) and the engine's internal "
               "consistency only: **no comparison with the vendor's runtime was run** (bench/fidelity/README.md).")
    blk.append("")
    pp = R["perplexity"]
    if pp["modes"]:
        blk.append("**Perplexity** (teacher-forced, natural log, BOS + text, texts in `bench/fidelity/texts`, every position scored)")
        blk.append("")
        blk.append("| text | lang | domain | scored tokens | NLL fp32 | PPL fp32 | NLL FP8 | PPL FP8 |")
        blk.append("|---|---|---|---:|---:|---:|---:|---:|")
    for t in (pp["texts"] if pp["modes"] else []):
        f32, f8 = t.get("fp32"), t.get("fp8")
        blk.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
            t["name"], t["lang"], t["domain"], (f32 or f8 or {}).get("scored_tokens", "n/a"),
            fmt(f32 and f32["nll"], "%.4f"), fmt(f32 and f32["ppl"], "%.3f"), fmt(f8 and f8["nll"], "%.4f"), fmt(f8 and f8["ppl"], "%.3f")))
    for m in ("fp32", "fp8"):
        if m in pp["modes"]:
            o = pp["modes"][m]
            blk.append("| **all (%s)** | | | **%d** | **%.4f** | **%.3f** | | |" % (m, o["scored_tokens"], o["nll"], o["ppl"]) if m == "fp32" else
                       "| **all (%s)** | | | **%d** | | | **%.4f** | **%.3f** |" % ("FP8", o["scored_tokens"], o["nll"], o["ppl"]))
    if pp["modes"]:
        blk.append("")
    f = R["fp8_vs_fp32"]
    if f:
        blk.append("**FP8 key/value cache against fp32 cache** (same ids, same engine)")
        blk.append("")
        blk.append("| measure | value |")
        blk.append("|---|---|")
        blk.append("| top-1 agreement | %d / %d positions (%.2f %%) |" % (f["top1_agree"], f["rows"], 100 * f["top1_agree_rate"]))
        blk.append("| fp32 margin (top-1 minus top-2 logit) where they disagree | max %s, median %s (all positions: median %s) |" % (
            fmt(f["disagree_margin_fp32"]["max"], "%.3g"), fmt(f["disagree_margin_fp32"]["median"], "%.3g"), fmt(f["margin_fp32_all_rows"]["median"], "%.3g")))
        blk.append("| mean / max KL(fp32 ‖ FP8), nats | %s / %s over %d full rows |" % (fmt(f["mean_kl"], "%.3g"), fmt(f["max_kl"], "%.3g"), f["full_rows"]))
        blk.append("| largest logit difference | %s (full rows); %s (tokens in both top-64 lists, every position) |" % (
            fmt(f["max_abs_logit_diff_full_rows"], "%.3g"), fmt(f["max_abs_logit_diff_topk_all_rows"], "%.3g")))
        blk.append("| NLL FP8 minus fp32 | %+.5f nats per token |" % f["nll_delta_fp8_minus_fp32"])
        blk.append("")
    rr = [r for r in R["engine_vs_reference"] if r.get("status") == "compared"]
    if rr:
        blk.append("**Engine against the NumPy reference** (`ref/ncref.py` dumps; the engine fed the same ids, teacher-forced)")
        blk.append("")
        blk.append("| dump | cache | sequence | rows compared | top-1 agree | max abs logit diff | relative | mean KL |")
        blk.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for r in rr:
            tag = "" if r["counted"] else " (dup.)"
            if not r.get("judged", True):
                tag += " (reported, not judged)"
            blk.append("| %s%s | %s | %d tokens | %d (rows %d..%d) | %d / %d | %.3g | %.2g | %.2g |" % (
                r["file"], tag, r["kv"], r["sequence_tokens"], r["rows"], r["first_row"], r["last_row"],
                r["top1_agree"], r["rows"], r["max_abs_logit_diff"], r["rel_max_diff"], r["mean_kl"]))
        notes = []
        for kv in ("fp32", "fp8"):
            sel = [r for r in rr if r["kv"] == kv and r["counted"] and r.get("judged", True)]
            if sel:
                n = sum(r["rows"] for r in sel)
                blk.append("| **all %s, distinct, judged** | | | **%d** | **%d / %d** | **%.3g** | | |" % (
                    kv, n, sum(r["top1_agree"] for r in sel), n, max(r["max_abs_logit_diff"] for r in sel)))
                notes.append("%s: %d positions from %d distinct id sequence(s)" % (kv, n, len(set(r["ids_sha256"] for r in sel))))
        blk.append("")
        blk.append("Scope: a spot check of the final logits, not a broad validation (%s; sequences shared between cache modes "
                   "are counted once per mode). Rows marked *not judged* are FP8 rows of a long sequence, where one rounding "
                   "flip spreads (README part c); they are left out of the totals." % "; ".join(notes))
        blk.append("")
    e = R["exactness"]
    if e:
        blk.append("**Exactness checks** (`nc score`, %d full logit rows, SHA-256 of the fp32 rows; base: %s)" % (e["rows"], e["base"]["args"]))
        blk.append("")
        blk.append("| change against the base run | expected | SHA-256 (first 16) | verdict |")
        blk.append("|---|---|---|---|")
        blk.append("| (base) | | %s | |" % e["base"]["sha256"][:16])
        for c in e["checks"]:
            v = c["verdict"]
            if not c["bit_identical"]:
                v += ": max %.3g (relative %.2g), top-1 %d / %d" % (c["max_abs_logit_diff"], c["rel_max_diff"], c["top1_agree"], e["rows"])
            blk.append("| %s | %s | %s | %s |" % (c["label"], c["expect"], c["sha256"][:16], v))
        blk.append("")
    d = R["determinism"]
    if d and d.get("runs"):
        blk.append("**Generation determinism** (`nc run`, same prompt and seed, default sampler)")
        blk.append("")
        blk.append("| run | options | tokens | SHA-256 of the ids (first 16) |")
        blk.append("|---|---|---:|---|")
        for r in d["runs"]:
            blk.append("| %s | %s | %d | %s |" % (r["label"], r["args"], r["tokens"], r["ids_sha256"][:16]))
        blk.append("")
        blk.append("Verdict: **%s**" % d["verdict"])
        blk.append("")
    L.append("<!-- FIDELITY:START -->")
    L.extend(blk)
    L.append("<!-- FIDELITY:END -->")
    L.append("")
    if f:
        L.append("## FP8 disagreements by text")
        L.append("")
        L.append("| text | positions | top-1 agree | fp32 margins at the disagreements | KL mean (full rows) | NLL fp32 | NLL FP8 |")
        L.append("|---|---:|---:|---|---:|---:|---:|")
        for t in f["texts"]:
            L.append("| %s | %d | %d | %s | %s | %.4f | %.4f |" % (t["name"], t["rows"], t["top1_agree"],
                     ", ".join("%.3g" % x for x in t["disagree_fp32_margins"]) or "-", fmt(t.get("full_mean_kl"), "%.3g"), t["nll_fp32"], t["nll_fp8"]))
        L.append("")
    nr = [r for r in R["engine_vs_reference"] if r.get("status") != "compared"]
    if nr:
        L.append("Reference dumps not compared in this run: " + ", ".join(r["file"] for r in nr))
        L.append("")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prep"); p.add_argument("--manifest", required=True); p.add_argument("--chat-ids", required=True)
    p.add_argument("--out-ids", required=True); p.add_argument("--set", default="full", choices=("quick", "full")); p.add_argument("--write", action="store_true")
    p = sp.add_parser("fullpos"); p.add_argument("--ids", required=True); p.add_argument("--stride", type=int, default=4); p.add_argument("--out", required=True)
    p = sp.add_parser("refprep"); p.add_argument("--refs", required=True); p.add_argument("--ref-dir", required=True); p.add_argument("--out", required=True)
    p = sp.add_parser("analyze"); p.add_argument("--run", required=True); p.add_argument("--manifest", required=True)
    p.add_argument("--refs", required=True); p.add_argument("--ref-dir", default=""); p.add_argument("--set", default="quick", choices=("quick", "full"))
    p.add_argument("--json", required=True); p.add_argument("--md", required=True)
    a = ap.parse_args()
    {"prep": cmd_prep, "fullpos": cmd_fullpos, "refprep": cmd_refprep, "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
