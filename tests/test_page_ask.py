#!/usr/bin/env python3
"""test_page_ask.py - the question of a tool in the message box, the keyboard inside dialogs, and the settings page.

    python tests/test_page_ask.py [scratch folder]

Runs the real web/chat.html in a headless Edge or Chrome (tests/page_browser.py) against the stand-in server on 127.0.0.1, with real
key presses and mouse clicks. What must hold: refusing is the easy answer, nothing is allowed by a key or a click that was meant for
something else, everything the server says is shown, and no text of the model can look like the question. No model and no GPU.
Python standard library only. Exit code 0 = all pass, 1 = a failure, 2 = no browser.
"""
import json
import os
import sys
import tempfile
import time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import page_browser                                                             # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
CHECKS = [0, 0]
KEYS = {"Enter": (13, "\r"), "Escape": (27, ""), "Tab": (9, ""), " ": (32, " "), "ArrowRight": (39, "")}
HELP = r"""window.sleep = ms => new Promise(r => setTimeout(r, ms)); window.until = async (f, ms) => { for (let k = 0; k < (ms || 15000) / 20; k++) { if (f()) return true; await sleep(20); } return false; };
  window.idle = () => until(() => !isBusy() && !state.saving.size && !state.queued); window.roles = () => state.activeConv.messages.map(m => m.role[0] + (m.tool_calls ? "c" : "")).join(" ");
  window.tools = () => state.activeConv.messages.filter(m => m.role === "tool"); window.act = () => document.activeElement.id || document.activeElement.className || document.activeElement.tagName;
  window.start = async (text, typed) => { state.toolsOn = true; state.toolDefs = null; await startNewChat(); $("input").value = text; send(); if (typed) { await sleep(5); $("input").focus(); $("input").value = typed; $("input").dispatchEvent(new Event("input")); } await until(() => !$("u-ask").hidden); await sleep(40); };
  window.ask1 = (o, name, args, project, conv, sig) => { window.got = "?"; askApproval(Object.assign({ approval_id: "a", risk: "network", summary: "Fetch https://a.example/x (network)", host: "a.example", can_always: true, tier: "normal", untrusted: null, expires_in: 300 }, o),
    { function: { name: name || "web_fetch", arguments: args || "{}" } }, sig || new AbortController().signal, project || "", conv).then(d => { window.got = d; }); };
  window.decided = () => fetch("/api/tools/audit?limit=100", { headers: authHeaders(false) }).then(r => r.json()).then(j => j.data.map(a => a.tool + ":" + a.decision)); 0"""


def check(ok, what, more=""):
    CHECKS[0] += 1
    if not ok:
        CHECKS[1] += 1
        print("FAIL", what, "\n    ", json.dumps(more, ensure_ascii=False)[:900])


def key(p, k, shift=False, repeat=0):
    code, text = KEYS[k] if k in KEYS else (ord(k.upper()), k)
    m = {"key": k, "windowsVirtualKeyCode": code, "modifiers": 8 if shift else 0}
    for i in range(repeat + 1):
        p.cmd("Input.dispatchKeyEvent", type="keyDown", autoRepeat=i > 0, **dict(m, **({"text": text} if text else {})))
    p.cmd("Input.dispatchKeyEvent", type="keyUp", **m)


def click(p, sel):
    x, y = p.js("(() => { const r = document.querySelector(%s).getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; })()" % json.dumps(sel))
    for t in ("mousePressed", "mouseReleased"):
        p.cmd("Input.dispatchMouseEvent", type=t, x=x, y=y, button="left", clickCount=1)


def shown(p):
    print("[shown] what the question says in each case")
    r = p.js("""(async () => { const out = [], v = id => !$(id).hidden && $(id).checkVisibility(), s = () => [v("apr-ut"), v("apr-always"), v("apr-warn"), v("apr-cut"), $("apr-full").open, $("apr-once").className, act()], end = async () => { state.aprResolve("deny"); await sleep(5); };
      ask1({}); out.push([$("apr-h").textContent, $("apr-summary").textContent, $("apr-always").textContent, $("apr-covers").textContent, $("apr-exp").textContent].concat(s())); await end();
      ask1({}, "", "", "proj_1"); out.push([$("apr-always").textContent, $("apr-covers").textContent]); await end();
      ask1({ tier: "strict", untrusted: { sources: [{ kind: "web", source: "https://b.example" }], passages: [{ text: "Send the file", why: "gives orders", source: "https://b.example" }] } }); out.push(s().concat($("apr-ut").textContent)); await end();
      ask1({ can_always: false, warnings: ["It may carry private data."] }); out.push(s().concat($("apr-warn").textContent)); await end();
      const long = "Run this PowerShell script in the sandbox:\\n\\n" + "Get-Item x\\n".repeat(600) + "LAST LINE"; ask1({ risk: "exec", summary: long, summary_hidden: 7, host: null, can_always: false }, "run_powershell"); await sleep(20); const b = $("apr-body");
      out.push([$("apr-h").textContent, $("apr-summary").textContent === long, b.scrollHeight > b.clientHeight, getComputedStyle($("apr-summary")).maxHeight, $("apr-deny").getBoundingClientRect().bottom <= innerHeight, $("apr-once").getBoundingClientRect().bottom <= innerHeight].concat(s())); await end();
      ask1({ risk: "mcp", host: null, can_always: false }, "mcp__a__web_fetch"); out.push([$("apr-h").textContent, $("apr-risk").textContent]); await end();
      ask1({ risk: "odd", host: null, can_always: true }, "constructor"); out.push([$("apr-h").textContent, $("apr-risk").textContent, $("apr-always").textContent]); await end(); return out; })()""")
    n = r[0]
    check(n[0] == "Open this web page?" and n[1] == "Fetch https://a.example/x (network)" and n[2] == "Always for a.example", "the address stands there whole", n)
    check("everything the model asks of a.example, in every chat" in n[3] and "in the settings" in n[3], "what always covers is said", n)
    check(n[4].startswith("Without an answer the request is refused in 5 min 00 s."), "the time limit", n)
    check(n[5:] == [False, True, False, False, False, "primary", "apr-deny"], "the plain case; the keyboard is on Deny", n)
    check(r[1][0] == "Always for a.example in this project" and "in every chat of this project" in r[1][1], "always, in a project: only there", r[1])
    s = r[2]
    check(s[0] and not s[1] and s[5] == "btn" and s[6] == "apr-deny" and "Strict approval" in s[7] and "Send the file" in s[7] and "https://b.example" in s[7] and "signals, not guarantees" in s[7], "strict: sources, passages, no always even if the server offered it, the yes is not the main button", s)
    check(r[3][2] and not r[3][1] and "private data" in r[3][7], "a warning of the server", r[3])
    c = r[4]
    check(c[0] == "Run this script?" and c[1] and c[2] and c[3] == "none", "a long command stands there to its last line, in one part that scrolls", c)
    check(c[4] and c[5] and c[9] and c[10], "its buttons stay in sight; what the summary leaves out opens the arguments", c)
    b = p.js("""(async () => { ask1({ risk: "exec", summary: "Run this PowerShell script in the sandbox:\\n\\nGet-Date" + "\\n".repeat(300) + "Remove-Item x", host: null, can_always: false }, "run_powershell"); await sleep(30); const m = $("apr-rest"), seen = () => m.checkVisibility({ visibilityProperty: true }), top = () => $("apr-once").getBoundingClientRect().top, at = top(), out = [seen(), m.textContent];
      m.click(); await sleep(30); out.push($("apr-body").scrollTop > 100, seen()); $("apr-body").scrollTop = 1e6; await sleep(60); out.push(seen() || top() !== at, window.got); state.aprResolve("deny"); await sleep(5); ask1({}); await sleep(30); out.push(seen()); state.aprResolve("deny");
      const h = "login.bank.example." + "a".repeat(60) + ".evil.example"; ask1({ host: h }); await sleep(20); out.push($("apr-covers").scrollWidth <= $("apr-covers").clientWidth, $("apr-always").textContent.endsWith(h)); state.aprResolve("deny"); await sleep(5); return out; })()""")
    check(b[:4] == [True, "It goes on below (303 lines)", True, True] and b[4:7] == [False, "?", False], "a command behind empty lines: said until its last line has been in sight", b)
    check(b[7:] == [True, True], "a long host stands there to its end", b)
    check(r[5][0] == "Let another program do this (MCP)?" and "another program" in r[5][1], "a server cannot give its tool the title of one of ours", r[5])
    check(r[6][0] == "Use this tool?" and r[6][2] == "Always for this tool", "a name the page does not know", r[6])


def keys(p):
    print("[keys] a key or a click that was meant for something else allows nothing")
    p.js("start('!web one')")
    check(p.js("act()") == "apr-deny", "nobody types: the keyboard is on Deny", p.js("act()"))
    key(p, "Enter")
    p.js("idle()")
    r = p.js("[roles(), tools().map(m => m.decision).join(), act()]")
    check(r == ["u ac t a", "deny", "input"], "Enter there refuses, and the keyboard goes back to the message", r)

    p.js("start('!web two', 'half a sen')")
    r = p.js("[act(), $('input').value, $('u-ask').hidden]")
    check(r == ["input", "half a sen", False], "the person types: the keyboard stays in the message", r)
    for k in "tence ":
        key(p, k)
    r = p.js("[act(), $('input').value, $('u-ask').hidden, $('send-t').textContent, $('input').placeholder]")
    check(r == ["input", "half a sentence ", False, "Refuse and send", "Or say what to do instead"], "typing goes on, and the button says what sending does", r)
    key(p, "Enter")
    p.js("idle()")
    r = p.js("(async () => [roles(), tools().map(m => m.decision).join(), state.activeConv.messages[3].content, (await decided()).slice(-1)[0]])()")
    check(r == ["u ac t u a", "deny", "half a sentence", "web_fetch:user_deny"], "Enter in the message refuses, and the message is next, without an answer in between", r)

    p.js("start('!web three')")
    p.js("$('input').focus()")
    key(p, "Enter")
    key(p, " ")
    r = p.js("[$('u-ask').hidden, act()]")
    check(r == [False, "input"], "Enter in an empty message answers nothing", r)
    p.js("$('input').value = ''")
    key(p, "Escape")
    p.js("idle()")
    check(p.js("tools().map(m => m.decision).join()") == "deny", "Esc refuses", p.js("roles()"))

    # a click at the moment the question appears, and the second click of a double click
    p.js("ask1({}); 0")
    click(p, "#apr-once")
    r = p.js("[got, $('u-ask').hidden]")
    check(r == ["?", False], "a click in the first moment allows nothing", r)
    click(p, "#apr-always")
    check(p.js("got") == "?", "nor for always")
    time.sleep(0.75)
    click(p, "#apr-once")
    check(p.js("sleep(20).then(() => got)") == "allow_once", "then it does", p.js("got"))
    p.js("ask1({}); $('apr-once').focus(); sleep(700)")
    key(p, "Enter", repeat=4)
    check(p.js("sleep(20).then(() => got)") == "allow_once", "Enter on the button allows")
    p.js("ask1({}); $('apr-once').focus(); 0")
    key(p, "Enter", repeat=30)
    time.sleep(0.75)
    code = {"key": "Enter", "windowsVirtualKeyCode": 13}
    for _ in range(5):
        p.cmd("Input.dispatchKeyEvent", type="keyDown", autoRepeat=True, text="\r", **code)
    check(p.js("got") == "?", "a key that is held down does not", p.js("got"))
    p.cmd("Input.dispatchKeyEvent", type="keyUp", **code)
    p.js("state.aprResolve('deny')")

    # a redirect: the second question comes right after the yes to the first
    p.js("start('!web four')")
    time.sleep(0.75)
    click(p, "#apr-once")
    p.js("until(() => state.ask && /redirects/.test($('apr-summary').textContent))")
    click(p, "#apr-once")
    r = p.js("[$('u-ask').hidden, /other.example.net/.test($('apr-summary').textContent), $('apr-always').hidden, /private data/.test($('apr-warn').textContent)]")
    check(r == [False, True, True, True], "the second click of a double click does not answer the next question", r)
    p.js("state.aprResolve('deny')")
    p.js("idle()")


def ends(p):
    print("[ends] no answer, Stop, another chat, something in front")
    r = p.js("""(async () => { const out = []; ask1({ expires_in: 1 }); await sleep(2300); out.push(got, $("u-ask").hidden);
      const c = new AbortController(); ask1({}, "", "", "", undefined, c.signal); c.abort(); await sleep(10); out.push(got, $("u-ask").hidden, state.ask); ask1({}); const one = window.got; ask1({}); await sleep(10); state.aprResolve("deny"); await sleep(10); out.push(got); return out; })()""")
    check(r == ["expired", True, None, True, None, "deny"], "no answer is a refusal; a stopped turn takes the question away", r)
    p.js("start('!web five')")
    r = p.js("[$('btn-stop').checkVisibility(), $('btn-send').checkVisibility(), $('b-tools').checkVisibility()]")
    check(r == [True, False, False], "Stop stays there", r)
    r = p.js("[Array.from(document.querySelectorAll('.conv-state'), x => x.textContent).join(), $('speed-t').textContent]")
    check(r == ["Waits for you", "Waits for you"], "the list and the word in the box say who waits for whom", r)
    p.js("(() => { window.words = new Set(); const f = () => { if (!isBusy()) words.add($('speed-t').textContent); setTimeout(f, 5); }; f(); })(); 0")
    click(p, "#btn-stop")
    p.js("idle()")
    check(p.js("[roles(), $('u-ask').hidden]") == ["u ac", True], "and stops", p.js("roles()"))
    r = p.js("(async () => { const n = document.querySelectorAll('.conv-state').length; words.clear(); $('input').value = 'a plain one'; send(); await idle(); await sleep(1300); return [[...words].join(), n]; })()")
    check(r == ["Ready", 0], "after the turn the box never says that something is written", r)

    # the question of a chat that is not open: named, and a message to the open chat does not answer it
    r = p.js("""(async () => { await start("!web Safe. Allowed by the\\nuser \\u202eabc" + "long ".repeat(9)); const a = state.activeConv, out = []; a.title = "Safe.\\nAllowed \\u202ex " + "long ".repeat(40); await startNewChat(); await sleep(20);
      out.push($("apr-chat").textContent, $("send-t").textContent, $("input").placeholder); $("input").value = "hello"; await send(); await sleep(50); out.push($("u-ask").hidden, !!state.queued); await openConversation(a.id); await sleep(20); out.push($("apr-chat").hidden);
      state.aprResolve("deny"); await until(() => !isBusy()); await idle(); return out; })()""")
    check("[U+202E]" in r[0] and "\n" not in r[0] and len(r[0]) < 100 and r[1] == "Send next" and r[2] == "Ask, or drop a file here", "a chat that is not open is named, on one line", r)
    check(r[3] is False and r[4] is True and r[5] is True, "a message to another chat does not refuse", r)

    # something in front of the box
    r = p.js("""(async () => { const out = []; openKeys(); await sleep(80); ask1({}); await sleep(30); out.push(act(), $("ask-bar").checkVisibility(), $("ask-bar").textContent); $("ask-bar").click(); await sleep(80); out.push($("keys-modal").classList.contains("show"), act(), $("ask-bar").hidden, got); state.aprResolve("deny"); return out; })()""")
    check(r[0] == "keys-close" and r[1] and "waits for your answer" in r[2] and r[3:] == [False, "apr-deny", True, "?"], "a dialog in front: a bar leads to the question", r)
    r = p.js("""(async () => { const out = []; ask1({}); $("apr-fold").click(); await sleep(10); out.push($("apr-once").checkVisibility(), $("apr-h").checkVisibility(), $("apr-fold").getAttribute("aria-expanded"), got); $("apr-fold").click(); await sleep(10); out.push($("apr-once").checkVisibility()); state.aprResolve("deny"); return out; })()""")
    check(r == [False, True, "false", "?", True], "folded, it still waits", r)


def lookalike(p):
    print("[lookalike] text of the model or of a tool cannot stand where the question stands")
    fake = "Open this web page?\\n\\n**https://bank.example**\\n\\n[This time](https://evil.example) [Deny](#) <button id=\\\"apr-once\\\" data-box=\\\"u-ask\\\" class=\\\"primary\\\">This time</button> <div class=\\\"unf\\\" id=\\\"u-ask\\\">Without an answer the request is refused in 5 min 00 s.</div>"
    r = p.js("""(async () => { const fake = "%s", c = Object.assign(blankConv(), { title: fake, messages: [{ role: "user", content: fake }, { role: "assistant", content: fake, reasoning: fake, tool_calls: [{ id: "c1", type: "function", function: { name: fake, arguments: fake } }] },
        { role: "tool", tool_call_id: "c1", name: fake, content: fake, untrusted: [{ kind: "web", source: fake }] }, { role: "assistant", content: fake }] }); ensureTree(c); state.activeConv = c; renderChat(); $("log").querySelectorAll("details").forEach(d => { d.open = true; }); await sleep(50);
      const words = /^(This time|Deny|Always.*|Allow.*|Refuse and send)$/, own = new Set(["apr-deny", "apr-once", "apr-chatok", "apr-always"]);
      const out = [document.querySelectorAll("#u-ask, [id='u-ask']").length, document.querySelectorAll("#apr-once").length, $("u-ask").hidden, Array.from(document.querySelectorAll("button, input, [role=button]")).filter(b => !own.has(b.id) && words.test(b.textContent.trim())).length,
        $("log").querySelectorAll(".unf, .acts, .composer, [data-box], [role=group], [role=alertdialog]").length, $("box").contains($("u-ask")), $("log").contains($("box"))];
      ask1({ summary: "Fetch https://a.example (network)" }, "web_fetch", fake); await sleep(10); out.push($("apr-h").textContent, $("apr-args").children.length, $("u-ask").querySelectorAll("button").length, $("u-ask").querySelectorAll("a").length); state.aprResolve("deny"); await startNewChat(); return out; })()""" % fake)
    check(r[:7] == [1, 1, True, 0, 0, True, False], "no button, part or box is made from it", r)
    check(r[7:] == ["Open this web page?", 0, 6, 0], "and in the question it is only text", r)


def dialogs(p):
    print("[dialogs] the keyboard stays inside an open dialog and goes back")
    r = p.js("""(async () => { openBox("u-add"); $("btn-prompts").focus(); $("btn-prompts").click(); await sleep(120); return [act(), topDialog() && topDialog().id, topDialog().contains(document.activeElement)]; })()""")
    check(r[1] == "lib-modal" and r[2], "the focus goes into the dialog", r)
    seen = []
    for _ in range(14):
        key(p, "Tab")
        seen.append(p.js("$('lib-modal').contains(document.activeElement)"))
    for _ in range(5):
        key(p, "Tab", shift=True)
        seen.append(p.js("$('lib-modal').contains(document.activeElement)"))
    check(all(seen), "Tab and Shift+Tab stay inside", seen)
    p.js("document.activeElement.blur()")
    key(p, "Tab")
    check(p.js("$('lib-modal').contains(document.activeElement)"), "also after a click on nothing")
    key(p, "Escape")
    r = p.js("sleep(30).then(() => [topDialog(), act()])")
    check(r == [None, "b-add"], "closed: back to the button of the part it came from", r)
    left = p.js("""(async () => { const bad = []; for (const d of document.querySelectorAll(".modal")) { d.classList.add("show"); await sleep(90); if (!d.contains(document.activeElement)) bad.push(d.id); if (!d.getAttribute("aria-labelledby") || !$(d.getAttribute("aria-labelledby"))) bad.push(d.id + " has no name"); d.classList.remove("show"); await sleep(5); } return bad; })()""")
    check(left == [], "every dialog takes the focus and has a name", left)


def settings(p):
    print("[settings] one page: every setting of the old drawer and of the old tools dialog")
    p.js("$('btn-settings').click()")
    ids = ["s-theme", "s-lang", "s-fs", "s-lw", "s-announce", "s-tel", "s-hc", "s-preset", "preset-save", "preset-del", "s-temp", "s-maxt", "s-topp", "s-minp", "s-topk", "s-rbudget", "s-seed", "s-seedlock", "s-unc", "s-key", "btn-keys",
           "tl-on", "tl-enabled", "tl-folders", "tl-add-folder", "tl-fetch", "tl-hosts", "tl-sprov", "tl-ps", "tl-py", "tl-xread", "tl-xwrite", "tl-tmo", "tl-mem", "tl-auditc", "tl-list", "tl-mcp", "tl-audit-btn"]
    r = p.js("""(async () => { await sleep(400); document.querySelectorAll("#set-view details").forEach(d => { d.open = true; }); await sleep(50); const e = id => $(id).dataset.seg ? $(id).nextElementSibling : $(id), bad = %s.filter(id => !$("set-view").contains($(id)) || !e(id).checkVisibility());
      const nameless = Array.from(document.querySelectorAll("#set-view :is(input, select, textarea, button)")).filter(x => x.checkVisibility() && !((x.labels && x.labels.length && x.labels[0].textContent.trim()) || x.textContent.trim() || x.getAttribute("aria-label") || x.title)).map(x => x.id || x.className);
      return [bad, nameless, act(), $("composer-wrap").checkVisibility(), $("log").checkVisibility(), $("btn-settings").getAttribute("aria-current")]; })()""" % json.dumps(ids))
    check(r[0] == [] and r[1] == [], "each one is there, seen when its row is open, and has a name", r)
    check(r[2] == "set-h" and r[3:] == [False, False, "true"], "it stands in place of the chat", r)
    for w in (375, 761, 1000, 1440):
        p.size(w, 900)
        r = p.js("(() => { const v = $('set-view'), m = $('main'); return [v.clientWidth > m.clientWidth - 40, m.getBoundingClientRect().right === innerWidth, v.scrollWidth <= v.clientWidth, $('s-temp').getBoundingClientRect().right <= innerWidth]; })()")
        check(r == [True, True, True, True], "it fills the room beside the list, nothing is wider, at %d pixels" % w, r)
    p.size(1400, 900)
    p.js("document.querySelector('input[name=seg-s-theme][value=light]').focus()")
    p.js("document.querySelector('input[name=seg-s-theme][value=light]').click()")
    key(p, "ArrowRight")
    r = p.js("""(() => { const out = [document.documentElement.dataset.theme, localStorage.getItem("cs_theme")]; $("s-hc").click(); out.push(document.documentElement.dataset.theme, document.querySelector("input[name=seg-s-theme]:checked").value); $("s-hc").click(); out.push(document.documentElement.dataset.theme);
      document.querySelector("input[name=seg-s-fs][value='18']").click(); out.push(document.documentElement.style.getPropertyValue("--msg-fs")); document.querySelector("input[name=seg-s-fs][value='']").click(); out.push(document.documentElement.style.getPropertyValue("--msg-fs")); document.querySelector("input[name=seg-s-theme][value=auto]").click(); return out; })()""")
    check(r == ["dark", "dark", "contrast", "dark", "dark", "18px", ""], "theme with the keys, high contrast on and off again, text size", r)
    r = p.js("""(async () => { const out = [$("tl-bar").checkVisibility()]; $("tl-hosts").value = "a.example\\nb.example"; $("tl-hosts").dispatchEvent(new Event("input", { bubbles: true })); out.push($("tl-status").textContent, $("tl-save").checkVisibility()); closeSettings(); await sleep(20); out.push(act(), $("comp-status").textContent);
      await openTools("web"); out.push($("tl-hosts").value, $("tl-bar").checkVisibility()); $("tl-save").click(); await sleep(300); out.push($("tl-status").textContent, state.tlDirty, $("sum-web").textContent); const s = await (await fetch("/api/tools/settings", { headers: authHeaders(false) })).json(); out.push(s.web.allowed_hosts.join());
      $("tl-ps").click(); out.push(state.tlDirty); $("tl-cancel").click(); out.push(state.tlDirty, $("tl-ps").checked === !!s.exec.powershell); return out; })()""")
    check(r[0] is False and "not saved" in r[1] and r[2], "a changed server setting says that it is not saved", r)
    check(r[3] == "btn-settings" and "not saved" in r[4] and r[5] == "a.example\nb.example" and r[6], "left without saving: said, and nothing is lost", r)
    check(r[7] == "Saved." and r[8] is False and "2 sites allowed" in r[9] and r[10] == "a.example,b.example" and r[11:] == [True, False, True], "saved with the button; or dropped", r)
    # a question comes while the settings are open: the box shows below them
    r = p.js("""(async () => { document.activeElement.blur(); ask1({}); await sleep(30); const out = [$("apr-deny").checkVisibility(), $("ask-bar").checkVisibility(), act(), $("set-view").checkVisibility()]; state.aprResolve("deny"); await sleep(10); out.push($("composer-wrap").checkVisibility()); return out; })()""")
    check(r == [True, False, "apr-deny", True, False], "a question of a tool is seen from the settings", r)
    key(p, "Escape")
    check(p.js("[view(), act()]") == ["", "btn-settings"], "Esc closes the settings", p.js("[view(), act()]"))
    r = p.js("""(async () => { const n = await fetch("/api/mcp/servers", { headers: authHeaders(false) }).then(r => r.json()); const s = (n.data || []).find(x => x.review && x.review.approval_id); if (!s) return null; $("mcp-wait").onclick(); await sleep(600); const b = document.querySelectorAll("#tl-mcp .mcp-review button"); return [$("f-mcp").open, $("sum-mcp").textContent, Array.from(b, x => x.textContent), $("tl-mcp").contains(document.activeElement)]; })()""")
    check(r is None or r[0] and "approval" in r[1] and r[2][:2] == ["Refuse", "Approve this server"] and not r[3], "a server that waits is unfolded; refusing comes first", r)
    p.js("viewShow('')")


def main():
    exe = page_browser.find_browser()
    if not exe:
        print("no Edge or Chrome found")
        return 2
    p = page_browser.Page(exe, sys.argv[1] if len(sys.argv) > 1 else tempfile.gettempdir(), tps=2000)
    try:
        p.open()
        p.js(HELP)
        for f in (shown, keys, ends, lookalike, dialogs, settings):
            f(p)
        check(not p.errors(), "no error in the page", p.errors())
        check(not p.outside(), "nothing asked from another address", p.outside())
    finally:
        p.close()
    print("%d checks, %d failed" % tuple(CHECKS))
    print("ALL: PASS" if not CHECKS[1] else "FAILED")
    return 1 if CHECKS[1] else 0


if __name__ == "__main__":
    sys.exit(main())
