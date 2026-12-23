#!/usr/bin/env python3
"""test_page_maths.py - formulas in the answers of the chat page.

    python tests/test_page_maths.py [scratch folder] [--shots] [--freeze]

Runs the real web/chat.html in a headless Edge or Chrome (tests/page_browser.py) against the stand-in server on 127.0.0.1 with
the page's real policy. Checks the formulas of tests/page_maths/formulas.txt against their structure in expected.json, formulas
that must be refused (their source is shown), texts that are not formulas (prices, shell variables, code), a formula that is
still being written, hostile input, copying, the exports, search, branches, comparing and a stored chat read back.
--shots writes pictures to the scratch folder; --freeze writes expected.json again (then read it).
No model and no GPU. Python standard library only. Exit code 0 = all pass, 1 = a failure, 2 = no browser.
"""
import json
import os
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import page_browser                                                             # noqa: E402

DATA = os.path.join(HERE, "page_maths")
# The source must be shown, never a part of the formula
REFUSED = [r"\foo{x}", r"\frac{a}", r"\left( x", r"a^b^c", r"{x", r"x}", r"\begin{foo} x \end{foo}", r"\begin{matrix} a \end{pmatrix}", r"\begin{matrix} a & b",
           r"\href{javascript:alert(1)}{x}", r"\newcommand{\x}{y} \x", r"x # y", r"a & b", r"\text{\foo}", r"\sqrt[3{x}", r"x^", r"_", r"\\", r"\left< x \right",
           r"\color{url(x)} y", r"\hspace{1e9em} x", r"\begin{array}{c;x:y} a \end{array}", r"\constructor", r"\__proto__", r"\mathrm{}^", r"x % hidden", "",
           "{" * 60 + "x" + "}" * 60, "x" * 4001, r"\hat" * 60 + " x", "x+" * 1900 + "x", r"\includegraphics{http://example.org/a.png}"]
# Markdown, number of formulas, the visible text (formulas as «source»)
TRAPS = [
    ("It costs $5 and $10.", 0, None), ("between $5-$10 a month", 0, None), ("$5/$10 per unit", 0, None), ("from $1,000 to $2,000", 0, None),
    ("I have 5$, you have 10$.", 0, None), ("$20 million in cash, 30$", 0, None), ("$5/month or 6$", 0, None), ("5 $ à 10 $ par mois", 0, None),
    ("US$5 and CA$6$", 0, None), ("Set $HOME and $PATH.", 0, None), ("$HOME/bin:$PATH", 0, None), ("echo $HOME$", 0, None), ("${a}${b} and ${name}$", 0, None),
    ("$(ls)$(pwd)", 0, None), ('"$foo" and "$bar"', 0, None), ("$my_var$ stays", 0, None), ("$env:PATH;$env:TEMP", 0, None), ("kill $$ ; echo $$", 0, None),
    ("cheap $$, dear $$$", 0, None), ("`$x^2$` is code", 0, "$x^2$ is code"), ("``$x$ ` $y$`` ok", 0, "$x$ ` $y$ ok"), ("```\n$x^2$\n$$y$$\n```", 0, None),
    ("```bash\necho $A$B $((x_1^2))\n```", 0, None), ("    \\$5\\$ escaped \\$x\\$", 0, "$5$ escaped $x$"), ("a \\[1\\] note", 0, "a [1] note"), ("call f\\(x\\) now", 0, "call f(x) now"),
    ("\\(see the note\\)", 0, "(see the note)"), ("- \\[x\\] done", 0, "[x] done"), ("https://example.org/?a=$b&c=$d", 0, None), ("[a $5 link](https://example.org/$x$)", 0, "a $5 link"),
    ("$ PATH $", 0, None), ("$a and b$", 0, None), ("$x\ny$", 0, "$xy$"), ("$$ $$", 0, None), ("the $$ sign alone", 0, None), ("| a | b |\n|---|---|\n| $5 | $10 |", 0, "ab$5$10"),
    ("|a|b|\n|---|---|\n|$5|$10|", 0, "ab$5$10"),
    ("\\(\\foo{x} * y * z\\)", 0, "\\(\\foo{x} * y * z\\)"), ("$\\foo{a}_b$ and *c*", 0, "$\\foo{a}_b$ and c"),
    ("<img src=x onerror=alert(1)> $\\text{<img src=x onerror=alert(1)>}$", 1, "<img src=x onerror=alert(1)> «\\text{<img src=x onerror=alert(1)>}»"),
    ("private \ue0000\ue001 $x$", 0, None),
    # what must be found
    ("Let $x$ be.", 1, "Let «x» be."), ("the $n$th and $k$-means", 2, "the «n»th and «k»-means"), ("cost $5 but $x^2$ grows", 1, "cost $5 but «x^2» grows"),
    ("**bold $a*b$ and** *it $c_1$* $d_1$", 3, "bold «a*b» and it «c_1» «d_1»"), ("\\(a+b\\) and \\(ABCD\\), $ABCD$", 3, "«a+b» and «ABCD», «ABCD»"), ("[see $x$](https://example.org)", 1, "see «x»"),
    ("a \\(x\n= y\\) b", 1, "a «x\n= y» b"), ("text $$x^2$$ text", 1, "text «x^2» text"), ("$$x$$.", 1, "«x»."), ("\\[ x \\]", 1, "«x»"), ("\\[\nx = 1\n\\]\nthen", 1, "«x = 1»then"),
    ("$$\na\n- b\n+ c\n$$", 1, "«a\n- b\n+ c»"), ("$$a\n- b$$ where a", 1, "«a\n- b»where a"), ("1. one\n   $$\n   x\n   $$\n2. two", 1, "one«x»two"), ("> $$\n> x\n> $$", 1, "«x»"),
    ("\\begin{align}\na &= b \\\\\n&= c\n\\end{align}", 1, "«\\begin{align}\na &= b \\\\\n&= c\n\\end{align}»"), ("| $|x|$ | b |\n|---|---|\n| $P(A\\|B)$ | $y$ |", 3, "«|x|»b«P(A|B)»«y»"),
    ("$ \\alpha + 1 $", 1, "«\\alpha + 1»"), ("# Title $x^2$", 1, "Title «x^2»"), ("$\\hat{x}_i + \\hat{y}_j$ and $a_i$", 2, "«\\hat{x}_i + \\hat{y}_j» and «a_i»"),
    ("$$\n\\foo{x}\n$$", 0, "math (TeX)Copy\\foo{x}"), ("$$\nnever closed", 0, "math (TeX)Copynever closed"),
]
HELPERS = r"""
window.__ser = n => {
  if (n.nodeType === 3) return n.nodeValue;
  const k = Array.from(n.childNodes), s = k.map(__ser).filter(Boolean), t = n.localName;
  if (t === "mspace") return ""; if (t === "mtext") return '"' + n.textContent.replace(/\u00a0/g, " ") + '"';
  if (/^m[ino]$/.test(t)) return n.textContent;
  if (t === "math") return s.join(" "); if (t === "mrow") return s.length > 1 ? "{" + s.join(" ") + "}" : s.join("");
  return t.slice(1) + "(" + (t === "mtable" ? k.map(r => Array.from(r.children).map(c => Array.from(c.childNodes).map(__ser).filter(Boolean).join(" ")).join(" & ")).join(" // ") : k.map(__ser).join(" | ")) + ")";
};
window.__draw = (md, live) => { const d = document.createElement("div"); d.className = "md"; renderMarkdown(d, md, live); return d; };
window.__seen = d => {
  d = d.cloneNode(true);
  for (const x of d.querySelectorAll(".tex")) { const after = Array.from(x.firstChild.childNodes).slice(1).map(y => y.textContent).join(""); x.replaceWith("\u00ab" + x.getAttribute("aria-label") + "\u00bb" + after); }
  return d.textContent;
};
0"""
SAMPLE = r"""# Sample of maths

The roots of $ax^2 + bx + c = 0$ with \(a \neq 0\) are

$$
x = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}
$$

- It costs $5, not $10, and $\sum_{i=1}^{n} i = \frac{n(n+1)}{2}$ stays in the line.
- **Matrix** product: \[ \begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix} \begin{pmatrix} x \\ y \end{pmatrix} = \begin{pmatrix} x + 2y \\ 3x + 4y \end{pmatrix} \]

| Name | Formula |
|---|---|
| norm | $\|v\| = \sqrt{v_1^2 + v_2^2}$ |
| mean | $\bar{x} = \frac{1}{n} \sum_i x_i$ |

Done.
"""


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    scratch = args[0] if args else tempfile.gettempdir()
    freeze, shots = "--freeze" in sys.argv, "--shots" in sys.argv
    exe = page_browser.find_browser()
    if not exe:
        print("no Edge or Chrome found")
        return 2
    os.makedirs(scratch, exist_ok=True)
    bad, count = [], 0
    p = None
    try:
        p = page_browser.Page(exe, scratch, 1100, 900, 60, "o = m.answer_base; S = %r; m.answer_base = lambda t: ('Short.', S) if '!maths' in t else o(t)" % SAMPLE)
        p.open()
        p.js(HELPERS)
        # ---- formulas
        rows = [(l[0] == "D", l[2:].rstrip("\n").replace("⏎", "\n")) for l in open(os.path.join(DATA, "formulas.txt"), encoding="utf-8") if l[:2] in ("I ", "D ")]
        got = p.js("(" + json.dumps(rows) + ").map(([d, s]) => { const n = TexMath.build(s, d); return n && __ser(n); })")
        want_file = os.path.join(DATA, "expected.json")
        if freeze:
            with open(want_file, "w", encoding="utf-8", newline="\n") as f:
                json.dump({("D " if d else "I ") + s: g for (d, s), g in zip(rows, got)}, f, ensure_ascii=False, indent=0)
        want = json.load(open(want_file, encoding="utf-8"))
        for (d, s), g in zip(rows, got):
            if not g or want.get(("D " if d else "I ") + s) != g:
                bad.append("formula %r: %r" % (s, g))
        size = p.js("(async () => { const h = document.createElement('div'); h.className = 'md'; h.style.cssText = 'position:absolute;top:0;left:0;width:1000px'; document.body.appendChild(h); const r = []; "
                    "for (const [d, s] of " + json.dumps(rows) + ") { const m = TexMath.build(s, d); h.replaceChildren(m); const b = m.getBoundingClientRect(); if (!(b.width > 3 && b.height > 5 && b.height < 260)) r.push([s, b.width, b.height]); } h.remove(); return r; })()")
        bad += ["size " + str(x) for x in size]
        no = p.js("(" + json.dumps(REFUSED) + ").filter(s => TexMath.build(s, true) && !(s === 'a & b') || (s === 'a & b' && TexMath.build(s, false)))")
        bad += ["accepted " + repr(x)[:80] for x in no]
        # ---- traps
        for md, n, text in TRAPS:
            r = p.js("(() => { const d = __draw(" + json.dumps(md) + "); return [d.querySelectorAll('.tex').length, __seen(d), d.querySelectorAll('img,script,iframe').length]; })()")
            if text is None:
                text = md.replace("`", "") if "```" not in md else None
            if r[0] != n or r[2] or (text is not None and r[1] != text):
                bad.append("trap %r: %r, wanted %d %r" % (md, r, n, text))
        for md in ("```\n$x^2$\n$$y$$\n```", "```bash\necho $A$B $((x_1^2))\n```"):
            if p.js("__draw(" + json.dumps(md) + ").querySelector('code').textContent") != "\n".join(md.split("\n")[1:-1]):
                bad.append("code block changed " + repr(md))
        # ---- streaming: every beginning of the sample. A formula, once drawn, stays; an unfinished one is its plain source.
        r = p.js("(() => { const S = " + json.dumps(SAMPLE) + ", bad = []; let last = 0; for (let k = 1; k <= S.length; k++) { const d = __draw(S.slice(0, k), true), n = d.querySelectorAll('.tex').length; "
                 "if (n < last) bad.push([k, n, last, S.slice(k - 20, k)]); last = n; if (d.querySelector('.code-blk')) bad.push([k, 'code']); } return [bad, last]; })()")
        if r[0] or r[1] != 7:
            bad.append("streaming %r" % (r,))
        for md, want_text in (("so \\(x^2 + *a* b", "so \\(x^2 + *a* b"), ("so $x_1 + y_1", "so $x_1 + y_1"), ("$$\nx = _a_", "$$\nx = _a_"), ("costs $5 and *more", "costs $5 and *more"), ("costs $5 and *more*", "costs $5 and more")):
            g = p.js("__draw(" + json.dumps(md) + ", true).textContent")
            if g != want_text:
                bad.append("unfinished %r: %r" % (md, g))
        # ---- speed: a long answer drawn again, and hostile input
        ms = p.js("(() => { const S = " + json.dumps(SAMPLE) + ".repeat(40); __draw(S); const t = performance.now(); __draw(S); return performance.now() - t; })()")
        print("280 formulas drawn again: %.0f ms" % ms)
        for name, src in (("open", "'\\\\('.repeat(20000)"), ("dollars", "'$x'.repeat(20000)"), ("pairs", "'$$a'.repeat(9999)"), ("ticks", "'`'.repeat(3000) + '$x$'"), ("lines", "'\\\\[x\\n'.repeat(4000)"),
                          ("many", "'$x^2$ '.repeat(20000)"), ("braces", "'$' + '{'.repeat(3000) + '}'.repeat(3000) + '$'")):
            t = p.js("(() => { const s = " + src + ", t = performance.now(); TexMath.begin(false); TexMath.scan(s); const l = s.split('\\n'); for (let i = 0; i < l.length; i++) TexMath.block(l, i); return performance.now() - t; })()")
            print("hostile %-8s %6.0f ms" % (name, t))
            if t > 3000:
                bad.append("slow " + name)
        for name, src in (("row", "'|a|b|\\n|---|---|\\n|' + '\\\\('.repeat(8000) + '|x|'"), ("cells", "'|a|b|\\n|---|---|\\n' + '|$x|$$y$|\\n'.repeat(2000)"), ("quote", "'> $$ x\\n'.repeat(3000)"), ("list", "'- $x_{\\n'.repeat(3000)"), ("open", "'$$\\nx\\n\\n'.repeat(3000)")):
            t = p.js("(() => { const s = " + src + ", t = performance.now(); __draw(s, true); __draw(s, false); return performance.now() - t; })()")
            print("drawn %-10s %6.0f ms" % (name, t))
            if t > 3000:
                bad.append("slow to draw: " + name)
        # ---- in the page: a streamed answer, copy by mouse and keys, export
        p.js("$('input').value = '!maths'; $('input').dispatchEvent(new Event('input')); $('btn-send').click()")
        if not p.wait("!isBusy() && !state.saving.size && document.querySelectorAll('#log .tex').length === 7", 60):
            bad.append("streamed answer: %r %r" % (p.js("document.querySelectorAll('#log .tex').length"), p.log))
        p.js("window.__clip = []; navigator.clipboard.writeText = s => { __clip.push(s); return Promise.resolve(); }; 0")
        r = p.js("(async () => { const a = [...document.querySelectorAll('#log .tex')], tab = a.filter(x => x.tabIndex === 0).length; a[1].click(); a[0].focus(); const key = k => document.activeElement.dispatchEvent(new KeyboardEvent('keydown', { key: k, bubbles: true, cancelable: true })); "
                 "key('ArrowRight'); key('ArrowRight'); key('Enter'); await new Promise(r => setTimeout(r, 60)); return [tab, __clip, document.activeElement === a[2], a[2].dataset.note, a[2].getAttribute('aria-label'), a[2].title]; })()")
        if r[0] != 1 or r[1] != ["a \\neq 0", r[4]] or not r[2] or r[3] != "Copied" or not r[4].startswith("x = "):
            bad.append("copy %r" % (r,))
        r = p.js("(async () => { let out = ''; const old = downloadText; downloadText = (n, s) => { out = s; }; await exportHtml(); downloadText = old; return out; })()")
        if r.count("<math") != 7 or "tabindex=\"-1" in r or "tabindex=\"0\" title" in r or 'role="button"' in r:
            bad.append("export: %d formulas" % r.count("<math") + r[-1500:])
        r = p.js("(() => { LANG = 'fr'; const x = __draw('$x$').querySelector('.tex').title; LANG = 'en'; return x; })()")
        if r != "Cliquer pour copier la formule":
            bad.append("French %r" % r)
        # ---- the rest of the page with formulas
        def check(name, got, want=True):
            nonlocal count
            count += 1
            if got != want:
                bad.append("%s: %r, wanted %r" % (name, got, want))
        p.js("window.__idle = async () => { while (isBusy() || state.saving.size || state.queued) await new Promise(r => setTimeout(r, 25)); }; window.__tex = () => document.querySelectorAll('#log .tex').length; "
             "window.__copy = (a, b) => { const s = getSelection(), g = document.createRange(); g.setStartBefore(a); g.setEndAfter(b); s.removeAllRanges(); s.addRange(g); const d = new DataTransfer(), e = new ClipboardEvent('copy', { clipboardData: d, bubbles: true, cancelable: true }); "
             "a.dispatchEvent(e); s.removeAllRanges(); return [e.defaultPrevented, d.getData('text/plain'), d.getData('text/html').includes('<math')]; }; 0")
        answer = "document.querySelector('#log .msg-wrap.assistant .md')"
        r = p.js("(() => { const m = " + answer + "; return __copy(m.firstChild, m.lastChild); })()")
        check("a selection is copied with the source of its formulas", [r[0], r[2], "The roots of $ax^2 + bx + c = 0$ with $a \\neq 0$ are" in r[1], "\n$$x = \\frac{-b \\pm \\sqrt{b^2 - 4ac}}{2a}$$\n" in r[1],
                                                                                "It costs $5, not $10, and $\\sum_{i=1}^{n} i" in r[1], "norm\t$\\|v\\| = " in r[1] or "norm\t$|v| = " in r[1]], [True] * 6)
        if not r[0] or "norm" not in r[1]:
            print(r[1])
        check("a selection without a formula is left to the browser", p.js("(() => { const h = " + answer + ".querySelector('h1'); return __copy(h, h)[0]; })()"), False)
        p.js("window.__clip = []; 0")
        check("the Copy button gives the Markdown", p.js("(async () => { [...document.querySelectorAll('#log .msg-wrap.assistant .msg-foot button')].find(b => b.textContent === 'Copy').click(); await new Promise(r => setTimeout(r, 50)); return __clip[0] === state.activeConv.messages[1].content && __clip[0].startsWith(" + json.dumps(SAMPLE) + "); })()"))
        check("the Markdown and the JSON export hold the source", p.js("(() => { const old = downloadText, o = []; downloadText = (n, s) => { o.push(s); }; exportActive('md'); exportActive('json'); downloadText = old; const S = state.activeConv.messages[1].content; return [o[0].includes(S), JSON.parse(o[1]).messages[1].content === S]; })()"), [True, True])
        check("Raw shows the source, Rendered the formulas", p.js("(() => { document.querySelector('#log .raw-toggle').click(); const a = [__tex(), document.querySelector('#log .raw-src').textContent === state.activeConv.messages[1].content]; document.querySelector('#log .raw-toggle').click(); return a.concat(__tex()); })()"), [0, True, 7])
        check("regenerated identically: the same tokens, the formulas again", p.js("(async () => { await regenerateIdentically(state.activeConv.messages[1]); await __idle(); const m = state.activeConv.messages[1]; return [/Identical tokens/.test(m.note || ''), __tex(), childrenOf(state.activeConv, m.parent).length]; })()"), [True, 7, 2])
        check("the earlier branch", p.js("(() => { const c = state.activeConv; switchBranch(childrenOf(c, c.messages[0].id)[0]); return __tex(); })()"), 7)
        id_ = p.js("state.activeConv.id")
        check("found by a piece of a formula, opened again from the disk", p.js("(async () => { const id = " + json.dumps(id_) + "; await startNewChat(); forgetLive([id]); openSearch(); $('fs-q').value = 'pmatrix'; await runSearch(); const hits = document.querySelectorAll('#fs-list .fs-row').length; "
                                                                               "await jumpToHit({ kind: 'chat', id }, '\\\\frac{1}{n}'); return [hits > 0, state.activeConv.id === id, __tex(), !!document.querySelector('#log .msg-wrap.assistant.flash')]; })()"), [True, True, 7, True])
        check("two answers side by side", p.js("(async () => { await startNewChat(); const s = samplerFromFields(); state.cmpArm = { a: { s: Object.assign({}, s, { seed: 1 }), label: 'One' }, b: { s: Object.assign({}, s, { seed: 2 }), label: 'Two' } }; "
                                              "$('input').value = '!maths'; $('input').dispatchEvent(new Event('input')); $('btn-send').click(); await new Promise(r => setTimeout(r, 200)); await __idle(); return [document.querySelectorAll('#log .cmp-col').length, [...document.querySelectorAll('#log .cmp-col')].map(c => c.querySelectorAll('.tex').length)]; })()"), [2, [7, 7]])
        check("Esc and typing are not caught by a formula", p.js("(() => { const x = document.querySelector('#log .tex'); x.focus(); const e = new KeyboardEvent('keydown', { key: 'a', bubbles: true, cancelable: true }); x.dispatchEvent(e); return e.defaultPrevented; })()"), False)
        check("nothing was asked from another address", p.outside(), [])
        check("browser log", p.errors()[:5], [])
        if shots:
            p.js("document.querySelector('#log').scrollTop = 0; 0")
            for theme in ("light", "dark"):
                p.js("document.documentElement.dataset.theme = %s; 0" % json.dumps(theme))
                time.sleep(0.3)
                p.shot(os.path.join(scratch, "chat_%s.jpg" % theme))
            p.size(360, 800, 2)
            time.sleep(0.3)
            print("narrow, wider than the window: ", p.js("[document.documentElement.scrollWidth, innerWidth]"))
            p.shot(os.path.join(scratch, "chat_narrow.jpg"))
            p.size(1500, 1250)
            for part in range(2):
                sub = rows[part * 54:(part + 1) * 54 + 6 * part]
                p.js("(() => { let h = document.getElementById('sheet'); if (h) h.remove(); h = document.createElement('div'); h.id = 'sheet'; h.className = 'md'; h.style.cssText = 'position:fixed;inset:0;z-index:9999;background:var(--panel);color:var(--fg);columns:3;column-gap:18px;padding:8px;overflow:hidden;font-size:15px'; "
                     "for (const [d, s] of " + json.dumps(sub) + ") { const r = document.createElement('div'); r.style.cssText = 'break-inside:avoid;border-bottom:1px solid var(--bd);padding:2px 0'; const c = document.createElement('div'); c.textContent = s; c.style.cssText = 'font:9px/1.2 monospace;color:var(--mut)'; const v = document.createElement('div'); v.appendChild(TexMath.build(s, d)); r.append(c, v); h.appendChild(r); } document.body.appendChild(h); })()")
                p.js("document.documentElement.dataset.theme = %s; 0" % json.dumps("dark" if part else "light"))
                time.sleep(0.4)
                p.shot(os.path.join(scratch, "sheet_%d.jpg" % part))
        count += len(rows) + len(REFUSED) + len(TRAPS)
    finally:
        if p:
            p.close()
    for b in bad:
        print("  FAIL " + b)
    print("%d checks, %d failed\nALL: %s" % (count, len(bad), "FAIL" if bad else "PASS"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
