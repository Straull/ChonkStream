"""Long-context prompts of the benchmark suite, assembled from the repository's own source files.

    python -I longctx.py --repo ROOT --engine NC.EXE --ckpt MODEL_DIR --out DIR --sizes 1024,4096,16384

Python standard library only. What it does, in a fixed and documented order (bench/README.md, "Long-context prompts"):

  1. corpus: every file matching src/**/*.h and src/**/*.cpp under ROOT, sorted by its relative path (forward
     slashes, plain code-point order), minus the generated data tables listed in EXCLUDE. Each file is decoded as
     UTF-8, its byte-order mark dropped and its line ends normalised to LF (so a Git checkout with CRLF line ends
     gives the same text), and it is preceded by one header line "// ===== file: <relative path> =====".
  2. for each target size T (in tokens), the longest prefix of the corpus that ends at a line end and whose prompt,
     wrapped as below, has about T tokens: counted with the engine's own tokenizer (`nc tokens`), so the count includes
     the chat template exactly as `nc run --prompt-file` builds it. The cut is searched by a fixed rule (secant steps
     on the character count, then snapped to the next line end), so the same corpus gives the same prompts.
  3. the prompt = INTRO + the prefix + QUESTION (below).

Output in DIR: ctx_<T>.txt (the user message, UTF-8 without BOM) and ctx_<T>.ids (the whole prompt as token ids,
chat template included, exactly as `nc tokens` gives them: the fixed request shapes feed these to `nc bench
--ids-file`) for every size that fits in the corpus, and longctx.json: the corpus' file count, characters and SHA-256, and per size the token count, character count and SHA-256
of the prompt file. Two runs whose SHA-256 match used the same text. Paths in longctx.json are relative to ROOT.

Nothing is written outside DIR. The engine is only asked for token counts (`nc tokens`, no GPU, no model weights read).
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys

PATTERNS = ("src/**/*.h", "src/**/*.cpp")
EXTS = (".h", ".cpp")
# generated tables (Unicode data): not the project's own writing, and not useful as a prompt
EXCLUDE = ("src/tok/unicode_tables.h",)
INTRO = ("Below is a part of the source code of an open-source program, file by file. "
         "It may stop in the middle of a file.\n\n")
QUESTION = ("\n\nQuestion: in three or four sentences, what does the code above do, and which file would you read "
            "first to understand it? Answer briefly.")
TOLERANCE = 0.015          # accepted relative distance to the target token count
VERSION = 1


def corpus(repo):
    src = os.path.join(repo, "src")
    rel = []
    for root, _dirs, files in os.walk(src):
        for f in files:
            if f.endswith(EXTS):
                p = os.path.relpath(os.path.join(root, f), repo).replace(os.sep, "/")
                if p not in EXCLUDE:
                    rel.append(p)
    rel.sort()
    parts = []
    for p in rel:
        with open(os.path.join(repo, p), "rb") as fh:
            b = fh.read()
        if b.startswith(b"\xef\xbb\xbf"):
            b = b[3:]
        t = b.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
        if not t.endswith("\n"):
            t += "\n"
        parts.append("// ===== file: %s =====\n%s" % (p, t))
    return rel, "".join(parts)


def prompt_of(text, cut):
    return INTRO + text[:cut] + QUESTION


def snap(text, c):
    """the cut moved forward to just after the next line end (or the end of the corpus)"""
    c = max(1, min(c, len(text)))
    j = text.find("\n", c - 1)
    return len(text) if j < 0 else j + 1


class Counter:
    def __init__(self, engine, ckpt, work):
        self.engine, self.ckpt, self.work = engine, ckpt, work
        self.cache = {}
        self.ids = {}           # sha256 of the prompt -> its ids text (kept for the cuts that are written)
        self.calls = 0

    def __call__(self, prompt):
        key = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        if key in self.cache:
            return self.cache[key]
        pf = os.path.join(self.work, "_count_prompt.txt")
        idf = os.path.join(self.work, "_count_ids.txt")
        with open(pf, "wb") as fh:
            fh.write(prompt.encode("utf-8"))
        r = subprocess.run([self.engine, "tokens", "--ckpt", self.ckpt, "--prompt-file", pf, "--out", idf],
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        self.calls += 1
        if r.returncode != 0:
            msg = r.stderr.decode("utf-8", errors="replace").strip().splitlines()
            raise SystemExit("longctx: `nc tokens` failed (exit %d): %s" % (r.returncode, msg[-1] if msg else "no message"))
        with open(idf, "r", encoding="ascii") as fh:
            ids_text = fh.read().strip()
        n = len([x for x in ids_text.split(",") if x.strip()])
        for f in (pf, idf):
            try:
                os.remove(f)
            except OSError:
                pass
        self.cache[key] = n
        self.ids[key] = ids_text
        return n

    def ids_of(self, prompt):
        self(prompt)
        return self.ids[hashlib.sha256(prompt.encode("utf-8")).hexdigest()]


def fit(text, target, count, overhead, full):
    """(cut, tokens) of the prompt of about `target` tokens, by a fixed rule; None if the corpus is too small.
    overhead = tokens of the prompt without corpus text, full = tokens of the prompt with the whole corpus."""
    if full < target * (1 - TOLERANCE):
        return None
    if full <= target:
        return len(text), full
    c = snap(text, int((target - overhead) * 3.2))      # first guess: about 3.2 characters per token of source code
    best = None
    for _ in range(8):
        n = count(prompt_of(text, c))
        if best is None or abs(n - target) < abs(best[1] - target):
            best = (c, n)
        if abs(n - target) <= target * TOLERANCE:
            break
        body = max(1, n - overhead)
        c2 = snap(text, int(c * (target - overhead) / body))      # secant step through the origin of the body
        if c2 == c:
            break
        c = c2
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo", required=True, help="repository root (holds src/)")
    ap.add_argument("--engine", required=True, help="nc.exe (for `nc tokens`)")
    ap.add_argument("--ckpt", required=True, help="model folder (tekken.json is read by `nc tokens`)")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--sizes", required=True, help="comma-separated token counts, e.g. 1024,4096,16384,65536")
    a = ap.parse_args()
    sizes = sorted({int(x) for x in a.sizes.split(",") if x.strip()})
    os.makedirs(a.out, exist_ok=True)
    rel, text = corpus(a.repo)
    if not rel:
        raise SystemExit("longctx: no src/**/*.h or *.cpp file under the repository root given with --repo")
    count = Counter(a.engine, a.ckpt, a.out)
    rep = {
        "version": VERSION,
        "rule": "src/**/*.h + src/**/*.cpp, sorted by relative path, LF line ends, header line per file; "
                "prompt = intro + longest line-aligned prefix of about N tokens + question",
        "excluded": list(EXCLUDE),
        "corpus": {"files": len(rel), "chars": len(text),
                   "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()},
        "intro_sha256": hashlib.sha256(INTRO.encode("utf-8")).hexdigest(),
        "question": QUESTION.strip(),
        "sizes": [],
    }
    overhead = count(prompt_of(text, 0))
    full = count(prompt_of(text, len(text)))
    rep["corpus"]["prompt_tokens_whole"] = full
    for t in sizes:
        best = fit(text, t, count, overhead, full)
        if best is None:
            rep["sizes"].append({"target": t, "skipped": "the corpus holds only %d tokens" % full})
            print("longctx: %6d tokens: SKIPPED (the corpus holds %d tokens)" % (t, full))
            continue
        cut, n = best
        p = prompt_of(text, cut)
        name = "ctx_%d.txt" % t
        with open(os.path.join(a.out, name), "wb") as fh:
            fh.write(p.encode("utf-8"))
        ids_text = count.ids_of(p)
        with open(os.path.join(a.out, "ctx_%d.ids" % t), "w", encoding="ascii", newline="") as fh:
            fh.write(ids_text)
        files_in = text[:cut].count("// ===== file: ")
        e = {"target": t, "file": name, "tokens": n, "chars": len(p), "corpus_chars": cut, "files": files_in,
             "sha256": hashlib.sha256(p.encode("utf-8")).hexdigest(), "ids_file": "ctx_%d.ids" % t,
             "ids_sha256": hashlib.sha256(ids_text.encode("ascii")).hexdigest()}
        rep["sizes"].append(e)
        print("longctx: %6d tokens: %d tokens, %d characters, %d files, sha256 %s" % (t, n, len(p), files_in, e["sha256"][:16]))
    rep["tokenizer_calls"] = count.calls
    with open(os.path.join(a.out, "longctx.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(rep, fh, indent=2)
        fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
