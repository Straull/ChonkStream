"""Token ids of a multi-turn conversation prompt, in the engine's own chat format.

    python -I chatids.py --engine NC.EXE --ckpt MODEL_DIR --conv prompts/chat.json --effort low --out chat.ids
    python -I chatids.py --specials --ckpt MODEL_DIR          (only prints the ids of <s>, </s>, [INST], [/INST])

`nc run --prompt-file` sends one user message; a conversation with earlier assistant turns has to be given to the
engine as token ids (`nc run --ids-file`). This script builds those ids exactly as the engine's chat template does
(src/tok/chat.cpp: build_prompt, chat_user, chat_assistant):

    BOS [MODEL_SETTINGS]{"reasoning_effort": ...}[/MODEL_SETTINGS]
    [INST] user 1 [/INST] assistant 1 </s> [INST] user 2 [/INST] assistant 2 </s> ... [INST] last user [/INST]

The text of every message is tokenized by the engine itself (`nc tokens`, which wraps one user message in the same
template): the template part is found by comparing two probe prompts and cut off, so the ids of a message are exactly
what the engine's tokenizer gives for it. The id of </s> (which closes an assistant turn) is read from the
"special_tokens" list at the end of the model's tekken.json (only the last 4 MB of the file are read).

Output: the ids file (comma-separated, ASCII) and one JSON line on stdout: token count, SHA-256 of the ids file, the
special ids used. Python standard library only; nothing is written outside --out and its folder.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys

TAIL_BYTES = 4 << 20


def special_ids(ckpt):
    """{token_str: id} of the special tokens of tekken.json (id == rank), from the end of the file"""
    path = os.path.join(ckpt, "tekken.json")
    size = os.path.getsize(path)
    with open(path, "rb") as fh:
        fh.seek(max(0, size - TAIL_BYTES))
        tail = fh.read().decode("utf-8", errors="replace")
    i = tail.rfind('"special_tokens"')
    if i < 0:
        raise SystemExit("chatids: no \"special_tokens\" list in the last %d MB of tekken.json" % (TAIL_BYTES >> 20))
    j = tail.find("[", i)
    arr, _ = json.JSONDecoder().raw_decode(tail[j:])
    return {e["token_str"]: int(e["rank"]) for e in arr if isinstance(e, dict) and "token_str" in e and "rank" in e}


class Tok:
    def __init__(self, engine, ckpt, work, effort):
        self.engine, self.ckpt, self.work, self.effort = engine, ckpt, work, effort

    def __call__(self, text):
        pf = os.path.join(self.work, "_chat_piece.txt")
        idf = os.path.join(self.work, "_chat_piece.ids")
        with open(pf, "wb") as fh:
            fh.write(text.encode("utf-8"))
        r = subprocess.run([self.engine, "tokens", "--ckpt", self.ckpt, "--prompt-file", pf, "--effort", self.effort, "--out", idf],
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        if r.returncode != 0:
            msg = r.stderr.decode("utf-8", errors="replace").strip().splitlines()
            raise SystemExit("chatids: `nc tokens` failed (exit %d): %s" % (r.returncode, msg[-1] if msg else "no message"))
        with open(idf, "r", encoding="ascii") as fh:
            ids = [int(x) for x in fh.read().split(",") if x.strip()]
        for f in (pf, idf):
            try:
                os.remove(f)
            except OSError:
                pass
        return ids


def common_prefix(a, b):
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return a[:n]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--engine")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--conv", help="JSON file: {\"messages\": [{\"role\": \"user\"|\"assistant\", \"content\": ...}, ...]}")
    ap.add_argument("--effort", default="high", choices=["low", "high", "max"])
    ap.add_argument("--out", help="ids file to write")
    ap.add_argument("--specials", action="store_true", help="only print the ids of the special tokens used")
    a = ap.parse_args()
    if a.specials:
        sp = special_ids(a.ckpt)
        print(json.dumps({"bos": sp.get("<s>"), "eos": sp.get("</s>"), "inst": sp.get("[INST]"), "inst_end": sp.get("[/INST]")}))
        return 0
    if not (a.engine and a.conv and a.out):
        ap.error("--engine, --conv and --out are needed (or --specials)")
    with open(a.conv, "r", encoding="utf-8-sig") as fh:
        msgs = json.load(fh)["messages"]
    roles = [m.get("role") for m in msgs]
    if not msgs or roles[-1] != "user" or any(r != ("user" if i % 2 == 0 else "assistant") for i, r in enumerate(roles)):
        raise SystemExit("chatids: the messages must alternate user / assistant, starting and ending with a user message")
    work = os.path.dirname(os.path.abspath(a.out))
    os.makedirs(work, exist_ok=True)
    tok = Tok(a.engine, a.ckpt, work, a.effort)
    sp = special_ids(a.ckpt)
    for name in ("<s>", "</s>", "[INST]", "[/INST]"):
        if name not in sp:
            raise SystemExit("chatids: special token %s not found in tekken.json" % name)
    # template = head + [INST] + text + [/INST]; found by two probes that differ from their first character
    p1, p2 = tok("x"), tok("q")
    head = common_prefix(p1, p2)
    tail = common_prefix(p1[::-1], p2[::-1])[::-1]
    if not head or head[0] != sp["<s>"] or head[-1] != sp["[INST]"] or tail != [sp["[/INST]"]]:
        raise SystemExit("chatids: unexpected chat template in `nc tokens` (head %s ..., tail %s)" % (head[:4], tail))
    ids = list(head[:-1])                       # BOS + model settings
    for m in msgs:
        full = tok(m["content"])
        if full[:len(head)] != head or full[-len(tail):] != tail:
            raise SystemExit("chatids: `nc tokens` did not wrap a message in the expected template")
        body = full[len(head):len(full) - len(tail)]
        if m["role"] == "user":
            ids += [sp["[INST]"]] + body + [sp["[/INST]"]]
        else:
            ids += body + [sp["</s>"]]
    text = ",".join(str(i) for i in ids)
    with open(a.out, "w", encoding="ascii", newline="") as fh:
        fh.write(text)
    print(json.dumps({"tokens": len(ids), "sha256": hashlib.sha256(text.encode("ascii")).hexdigest(), "turns": len(msgs),
                      "bos": sp["<s>"], "eos": sp["</s>"], "inst": sp["[INST]"], "inst_end": sp["[/INST]"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
