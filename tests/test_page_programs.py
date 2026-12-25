#!/usr/bin/env python3
"""test_page_programs.py - "Calculate with Python" in the chat page, and the length of an answer.

    python tests/test_page_programs.py [scratch folder]

Runs the real web/chat.html in a headless Edge or Chrome (tests/page_browser.py) against the stand-in server on 127.0.0.1. What must hold:
off, a request is what it always was; on, every program is asked for, at most 5 for one question; "do not ask again" is given only by that
button, shown as long as the server says that it holds, and taken back by one click; what a program is and prints stays text. No program
is run: the stand-in server makes up the results. Python standard library only. Exit code 0 = all pass, 1 = a failure, 2 = no browser.
"""
import json
import os
import sys
import tempfile

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import page_browser                                                             # noqa: E402
from test_page_ask import CHECKS, HELP, check, click                            # noqa: E402

MORE = r"""window.last = () => fetch("/mock/last").then(r => r.json()); window.lastCall = () => fetch("/mock/call").then(r => r.json());
  window.asks = () => until(() => state.ask || !isBusy()).then(() => sleep(30)).then(() => !!state.ask);
  window.say = async text => { $("input").value = text; send(); return asks(); };
  window.yes = async id => { await sleep(620); $(id || "apr-once").click(); await until(() => !state.ask); return asks(); };
  window.seen = id => $(id).checkVisibility(); window.note = () => seen("prog-note") ? $("prog-note").textContent : "";
  window.free = id => fetch("/api/tools/programs/" + (id || state.activeConvId), { headers: authHeaders(false) }).then(r => r.json()).then(j => j.without_asking);
  window.server = async o => { const s = await apiReq("GET", "/api/tools/settings"); Object.assign(s.exec, o); state.toolSettings = await apiReq("PUT", "/api/tools/settings", s); state.toolDefs = null; await loadToolDefs(true); };
  window.row = () => { openBox("u-tools"); toolsDraw(); const b = document.querySelector('[data-g="prog"]'); return [b.querySelector("small").textContent, b.getAttribute("aria-checked")]; };
  window.labels = () => Array.from(document.querySelectorAll(".progs"), d => [d.querySelector("summary").textContent, Array.from(d.querySelectorAll("b"), b => b.textContent)]);
  window.res = n => state.activeConv.messages.filter(m => m.role === "tool").map(m => m[n]); 0"""


def numbers(p):
    print("[numbers] how long an answer may be")
    rows = [  # settings, what is known, the fields that go out
        [{}, {"ctx": 262144, "used": 1000}, {"max_tokens": 257048}], [{}, {"ctx": 262144, "used": 256000}, {"max_tokens": 4096}], [{}, {"ctx": 262144, "used": 300000}, {"max_tokens": 4096}],
        [{}, {"ctx": 0, "used": 10}, {}], [{}, {"ctx": 262144, "used": 1000, "exact": True}, {}], [{}, {"ctx": 262144, "used": 1000, "budget": 1}, {"max_tokens": 257048}],
        [{"max_tokens": 255}, {}, {}], [{"max_tokens": 256}, {}, {"max_reasoning_tokens": 192}], [{"max_tokens": 2048}, {}, {"max_reasoning_tokens": 1536}], [{"max_tokens": 7999}, {}, {"max_reasoning_tokens": 6000}],
        [{"max_tokens": 8000}, {}, {"max_reasoning_tokens": 6000}], [{"max_tokens": 32768}, {}, {"max_reasoning_tokens": 30768}],
        [{"max_tokens": 8000, "max_reasoning_tokens": 500}, {}, {}], [{"max_tokens": 8000, "max_reasoning_tokens": 7000}, {}, {"max_reasoning_tokens": 6000}],
        [{"max_tokens": 8000}, {"thought": 900}, {"max_reasoning_tokens": 6900}], [{"max_tokens": 8000}, {"writing": True}, {}], [{"max_tokens": 8000}, {"budget": 1}, {}], [{"max_tokens": 8000}, {"exact": True}, {}]]
    got = p.js("%s.map(r => lengthFields(r[0], r[1]))" % json.dumps(rows))
    for r, g in zip(rows, got):
        check(g == r[2], "lengthFields %s %s" % (r[0], r[1]), g)
    r = p.js("""(() => { const o = { fin: "length", limit: false, reasoning: "a", content: "", calls: 0 }; return [concludeWanted(o)].concat([{ fin: "stop" }, { limit: true }, { reasoning: "" }, { content: "x" }, { calls: 1 }, { full: true }, { stopped: true }, { forced: true }, { exact: true }].map(x => concludeWanted(Object.assign({}, o, x))));})()""")
    check(r == [True] + [False] * 9, "the page ends a thought by itself only when the room ended while it thought", r)
    r = p.js("[299999, 300000, 419999].map(longThinkText)")
    check(r[0] == "" and "for 5 min." in r[1] and "for 6 min." in r[2], "the line after five minutes", r)

    print("[length] the same in real answers")
    r = p.js("""(async () => { const out = [], set = (id, v) => { $(id).value = v; $(id).dispatchEvent(new Event("change")); }, end = () => { const m = state.activeConv.messages; return m[m.length - 1]; };
      await startNewChat(); await say("!length !think"); await idle(); out.push(end().note, end().content.includes("42"), end().continued, (await last()).max_reasoning_tokens, end().role);
      set("s-maxt", 400); await startNewChat(); await say("!think"); await idle(); out.push(end().note, end().content.includes("42"), (await last()).max_reasoning_tokens, (await last()).max_tokens, (await ncCommand(state.activeConv, end())).why || "", document.querySelector("details.reason summary").textContent.startsWith("Thought for"));
      await say("short"); await idle(); out.push(end().note || "", (await last()).max_reasoning_tokens, !!(await ncCommand(Object.assign({}, state.activeConv, { nodes: state.activeConv.nodes.slice(-2).map((n, i) => i ? n : Object.assign({}, n, { parent: null })) }), end())).cmd);
      const same = end(); await regenerateIdentically(same); await idle(); const b = await last(); out.push(b.max_tokens === same.recipe.max_tokens && b.max_reasoning_tokens === same.recipe.max_reasoning_tokens);
      set("s-maxt", ""); await startNewChat(); return out; })()""")
    check(r[0].startswith("The context was almost full, so the thinking was ended and the answer written.") and r[1:5] == [True, 1, 1, "assistant"], "no limit, the context almost full: it answers, in the same message", r)
    check(r[5] == "The limit was near, so the thinking was ended and the answer written (Longest answer, in the settings)." and r[6:9] == [True, 300, 400] and "thinking budget" in r[9] and r[10] is True, "a limit: a part of it is kept for the answer", r)
    check(r[11:] == ["", 300, True, True], "an answer that did not need it: no note, it keeps its command line, and is made again with the values of its record", r)
    r = p.js("""(async () => { const real = performance.now.bind(performance), said = [], a = announce; let off = 0; performance.now = () => real() + off; announce = s => { said.push(s); a(s); };
      await startNewChat(); $("input").value = "!think"; send(); await until(() => state.gen && state.gen.thinking); await sleep(80); const e = document.querySelector(".long-think"), out = [e.checkVisibility()]; off = 365000; await until(() => e.checkVisibility()); out.push(e.textContent); off = 425000; await until(() => / 7 min/.test(e.textContent)); out.push(e.textContent);
      await idle(); performance.now = real; announce = a; out.push(said.filter(s => /has been thinking/.test(s)).length, document.querySelectorAll(".long-think").length); return out; })()""")
    check(r[0] is False and "for 6 min" in r[1] and "for 7 min" in r[2] and r[3:] == [1, 0], "a long thought: one line, new each minute, said aloud once, gone with the answer", r)


def off(p):
    print("[off] a request is what it always was")
    r = p.js("""(async () => { const out = []; state.toolsOn = false; await startNewChat(); await say("plain"); await idle(); out.push(Object.keys(await last()).sort().join());
      state.toolsOn = true; await startNewChat(); await say("with tools"); await idle(); out.push(Object.keys(await last()).sort().join(), JSON.stringify((await last()).tools) === JSON.stringify((await apiReq("GET", "/api/tools")).tools));
      out.push(row()); $("u-tools").querySelector('[data-g="prog"]').click(); await sleep(100); out.push(view(), $("f-run").open); viewShow("");
      const keep = [state.toolDefs, state.toolSettings]; state.toolSettings = { exec: { python: true } }; out.push(row()); [state.toolDefs, state.toolSettings] = keep; openBox("");
      await server({ python: true }); out.push(row(), state.progOn, localStorage.getItem("nc.prog.on")); openBox("");
      await startNewChat(); out.push(await say("!prog"), JSON.stringify((await last()).tools) === JSON.stringify((await apiReq("GET", "/api/tools")).tools), "program" in await lastCall(), $("apr-tool").textContent, seen("apr-chatok"), seen("apr-keep"));
      await yes(); await idle(); out.push(labels(), note()); return out; })()""")
    check(r[0] == "max_tokens,messages,min_p,reasoning_effort,stream,stream_options,temperature,top_p", "without tools", r[0])
    check(r[1] == r[0].replace(",top_p", ",tools,top_p") and r[2] is True, "with tools: the list of the server, unchanged", r[1:3])
    check(r[3] == ["not set up yet: this opens the settings", "false"] and r[4:6] == ["set", True], "not set up: the row opens the settings of the programs", r[3:6])
    check(r[6][0].startswith("Python was not found on this PC."), "no Python", r[6])
    check(r[7] == ["for calculation, counting, optimisation and simulation", "false"] and r[8:10] == [False, None], "set up: off until it is switched on", r[7:10])
    check(r[10:16] == [True, True, False, "run_python", False, False], "off, a program asks as before: no count, no second yes, nothing sent beside it", r[10:16])
    check(r[16] == [["With 1 program run", ["Program 1"]]] and r[17] == "", "what ran stands under the answer", r[16:])


def on(p):
    print("[on] asked each time, counted, with the texts of the chat")
    r = p.js("""(async () => { const out = []; row(); document.querySelector('[data-g="prog"]').click(); out.push(row(), localStorage.getItem("nc.prog.on")); openBox("");
      await startNewChat(); const f = async (name, text) => apiReq("POST", "/api/files", { name, text, mime_type: "text/plain" });
      state.pendingAtts = [await f("report.csv", "a;b\\n1;2"), Object.assign(await f("gone.txt", "x"), { id: "file_gone" }), await f("caf\\u00e9.txt", "\\u00e9t\\u00e9")];
      out.push(await say("!prog3 How many?")); const b = await last(), c = (await lastCall()).program, given = (await apiReq("GET", "/api/tools")).tools, d = b.tools.find(t => t.function.name === "run_python").function;
      out.push([d.description.startsWith("Run a Python 3 program"), d.description.endsWith("At most 5 runs for one question. Limits: 30 s, 1024 MB, 4,000 characters of output."), JSON.stringify(d.parameters) === JSON.stringify(given.find(t => t.function.name === "run_python").function.parameters),
        JSON.stringify(b.tools.filter(t => t.function.name !== "run_python")) === JSON.stringify(given.filter(t => t.function.name !== "run_python")), "tool_choice" in b]);
      out.push(c.files, [c.question === state.activeConv.messages[0].id, c.left, c.max_chars, $("apr-tool").textContent, seen("apr-chatok"), $("apr-chatok").textContent, $("apr-warn").textContent, act(), $("apr-ut").textContent.includes("does not apply")]);
      await yes(); out.push([$("apr-tool").textContent, (await lastCall()).program.left]); state.aprResolve("deny"); await until(() => !state.ask); await asks(); out.push([$("apr-tool").textContent, (await lastCall()).program.left]); await yes(); await idle();
      out.push(progUsed(state.activeConv), labels(), res("content")[0], res("decision"), document.querySelectorAll("#log .code-blk").length); return out; })()""")
    check(r[0] == ["asks you before each run, at most 5 for one question, no network", "true"] and r[1] == "true", "switched on in the message box", r[:2])
    check(r[2] is True and r[3] == [True, True, True, True, False], "the model gets the text of the option, and the other tools unchanged", r[3])
    check([[f["name"], f["label"], f["text"]] for f in r[4]] == [["question.txt", "", "!prog3 How many?"], ["file1.txt", "report.csv", "a;b\n1;2"], ["file3.txt", "caf\u00e9.txt", "\u00e9t\u00e9"]], "the question and the texts; the number of a missing one stays free", r[4])
    k = r[5]
    check(k[:3] == [True, 4, 4000] and k[3] == "run_python \u00b7 run 1 of at most 5" and k[4] and k[5] == "Allow, and do not ask again in this chat" and k[7] == "apr-deny" and not k[8], "the first question", k)
    check('file1.txt = "report.csv" (7 characters)' in k[6] and "content is gone: gone.txt" in k[6], "it names what the program gets, and what not", k[6])
    check(r[6] == ["run_python \u00b7 run 2 of at most 5", 3] and r[7] == ["run_python \u00b7 run 3 of at most 5", 2], "a refused one counts too", r[6:8])
    check(r[8] == 3 and r[9] == [["With 2 program runs", ["Program 1", "Program 2"]]] and "[Program runs left for this question: 4.]" in r[10] and r[11] == ["allow_once", "deny", "allow_once"], "the fold counts what ran", r[8:12])
    check(r[12] == 5, "a program is shown as code, in its call and in the fold", r[12])


def without_asking(p):
    print("[without asking] only that button gives it, for this chat; text from the web ends it")
    p.js("startNewChat().then(() => say('!prog3'))")
    click(p, "#apr-chatok")
    check(p.js("[!!state.ask, note()]") == [True, ""], "a click in the first moment gives nothing")
    p.js("sleep(650)")
    click(p, "#apr-chatok")
    r = p.js("""(async () => { await idle(); await until(note); const id = state.activeConvId, out = [note(), res("decision"), labels(), await free(), row()]; openBox(""); out.push(document.querySelector(".ut-card summary").textContent);
      out.push((await apiReq("GET", "/api/tools/audit?limit=3")).data.map(a => a.decision)); await startNewChat(); out.push(note()); await say("!prog"); out.push(!!state.ask, seen("apr-keep")); state.aprResolve("deny"); await idle(); await openConversation(id); await until(note); out.push(note()); return out; })()""")
    line = "Programs run without asking in this chat.Ask again"
    check(r[0] == line and r[1] == ["allow_chat", "chat_allow", "chat_allow"], "then the others run at once, and a line says so", r)
    check(r[2] == [["With 3 program runs", ["Program 1", "Program 2, run without a question", "Program 3, run without a question"]]] and r[6] == ["chat_allow", "chat_allow", "user_allow_chat"], "each one is still shown and logged", r)
    check(r[3] is True and r[4][0].startswith("runs without asking in this chat") and "except the programs of" in r[5], "every place of the page says the same", r)
    check(r[7] == "" and r[8:10] == [True, False] and r[10] == line, "another chat asks; back in the first one, the line is back", r[7:])
    r = p.js("""(async () => { const out = [await say("!web page"), $("apr-ut").checkVisibility(), seen("apr-always"), seen("apr-chatok")]; await yes(); await yes(); await idle(); await until(() => !note()); out.push(note(), await say("!prog"), $("apr-keep").textContent, seen("apr-chatok")); await yes(); await idle();
      await say("!prog"); out.push($("apr-keep").textContent, await free()); state.aprResolve("deny"); await idle(); return out; })()""")
    check(r[:4] == [True, True, False, False], "a web page still asks, as strictly as before", r)
    check(r[4] == "" and r[5] is True and r[7] is False and "holds text from outside (web: https://example.org/page)" in r[6] and "every program" in r[6].lower(), "text from the web is in: programs ask again, and the question says why", r)
    check("every program asks" in r[8] and r[9] is False, "from then on", r)
    r = p.js("""(async () => { const out = [], give = async t => { await startNewChat(); await say(t || "!prog"); await yes("apr-chatok"); await idle(); await until(note); return state.activeConvId; };
      await give(); $("prog-note").querySelector("button").click(); await until(() => !note()); out.push(await free(), await say("!prog"), seen("apr-chatok"), seen("apr-keep")); state.aprResolve("deny"); await idle();
      await give(); await server({ scratch_write: true }); await progSync(state.activeConv); out.push(note(), await say("!prog"), $("apr-keep").textContent, seen("apr-chatok")); state.aprResolve("deny"); await idle(); await server({ scratch_write: false });
      const id = await give(); row(); document.querySelector('[data-g="prog"]').click(); await until(() => !note()); await sleep(100); out.push(await free(id), state.progOn); document.querySelector('[data-g="prog"]').click(); out.push(note(), row()[1]); openBox("");
      const id2 = await give(); toolsSwitch("run", true); await sleep(100); out.push(await free(id2), note()); toolsSwitch("run", true); return out; })()""")
    check(r[:4] == [False, True, True, False], '"Ask again" takes it back', r)
    check(r[4] == "" and r[5] is True and "because the settings let programs" in r[6] and r[7] is False, "a softer sandbox ends it", r)
    check(r[8:12] == [False, False, "", "true"] and r[12:] == [False, ""], "switching the option or its tools off ends it, and on again does not bring it back", r)


def limits(p):
    print("[limits] five for one question, Stop, reload, refused by the server")
    r = p.js("""(async () => { const out = []; await startNewChat(); await say("!prog9"); await yes("apr-chatok"); await idle(); const c = state.activeConv, m = c.messages; out.push(progUsed(c), (await last()).tool_choice, m[m.length - 1].content !== "", labels()[0][0], res("content")[4].includes("No program runs left"));
      const before = { messages: m.slice(0, -1) }; out.push(progOver({ function: { name: "run_python" } }, before).content, progOver({ function: { name: "web_fetch" } }, before));
      regenerateNode(m[1]); await asks(); out.push(!!state.ask, $("apr-keep").textContent, seen("apr-chatok"), $("apr-tool").textContent, note() !== ""); state.aprResolve("deny"); await until(() => !state.ask); while (await asks()) { state.aprResolve("deny"); await until(() => !state.ask); } await idle();
      await say("a new question"); await idle(); out.push(progUsed(state.activeConv)); return out; })()""")
    check(r[:5] == [5, "none", True, "With 5 program runs", True], "after the fifth run the answer comes", r)
    check(r[5] == "This program was not run: the 5 runs for this question are used. Give your answer now." and r[6] is None, "a sixth call does not reach the server", r)
    check(r[7] is True and r[8] == "5 programs were already run for this question, so this one asks." and r[9] is False and r[10].endswith("run 1 of at most 5") and r[11] is True, "the same question once more: it asks, the permission stays", r)
    check(r[12] == 0, "a new question counts from the start", r)
    r = p.js("""(async () => { const out = []; await startNewChat(); await say("!progslow"); await sleep(620); $("apr-once").click(); await sleep(150); out.push($("comp-status").textContent); const t = performance.now(); $("btn-stop").click(); await until(() => !isBusy()); out.push(performance.now() - t < 1500); await idle(); out.push(roles());
      await startNewChat(); await say("!progslow"); $("btn-stop").click(); await idle(); out.push(state.activeConv.messages[1].tool_calls[0].not_run);
      await startNewChat(); await say("!progbad"); await yes("apr-chatok"); await idle(); await until(note); out.push(labels(), state.activeConv.messages.length); return out; })()""")
    check(r[0] == "Program 1 of at most 5 is running..." and r[1] is True and r[2] == "u ac" and r[3] is True, "Stop while it runs, and at the question", r)
    check(r[4] == [["With 1 program run", ["Program 1, ended with an error"]]] and r[5] == 4, "an error goes to the model", r)
    r = p.js("""(async () => { const c = state.activeConv, out = [], t = c.messages[2], gone = JSON.parse(JSON.stringify(c)); out.push(progUsed(c), progRuns(c, c.messages[3]).length); gone.nodes = gone.nodes.filter(n => n.id !== t.id); gone.nodes[2].parent = gone.nodes[1].id; ensureTree(gone); setLeaf(gone, gone.nodes[2].id); out.push(progUsed(gone), progRuns(gone, gone.nodes[2]).length); return out; })()""")
    check(r == [1, 1, 0, 0], "a deleted result does not count", r)
    p.open()
    p.js(HELP)
    p.js(MORE)
    r = p.js("until(note).then(() => [progUsed(state.activeConv), labels()[0][0], note(), state.progOn])")
    check(r == [1, "With 1 program run", "Programs run without asking in this chat.Ask again", True], "after a reload: count, fold and line from the chat and the server", r)
    p.js("""(async () => { $("input").value = "!progslow"; send(); await until(() => /is running/.test($("comp-status").textContent)); await sleep(300); })()""")
    p.open()
    p.js(HELP)
    p.js(MORE)
    r = p.js("until(note).then(() => [roles(), res('is_error').length, note()])")
    check(r == ["u ac t a u ac", 1, "Programs run without asking in this chat.Ask again"], "a reload while a program runs is no result and no text from outside", r)
    r = p.js("""(async () => { const real = window.fetch, sent = [], out = []; await startNewChat(); await say("!prog"); window.fetch = async (u, o) => { if (!/approvals\\//.test(u)) return real(u, o); const d = JSON.parse(o.body).decision; sent.push(d); return d === "allow_chat" ? new Response('{"error":{"message":"no"}}', { status: 403 }) : real(u, o); };
      await sleep(620); $("apr-chatok").click(); await sleep(60); out.push(!!state.ask, seen("apr-chatok"), note()); await yes(); await idle(); window.fetch = real; out.push(sent, res("decision")); return out; })()""")
    check(r == [True, False, "", ["allow_chat", "allow_once"], ["allow_once"]], "the server says no to it: the question stays, without that button", r)


def hostile(p):
    print("[hostile] programs and what they print stay text")
    r = p.js("""(async () => { const evil = '<img src=x onerror="window.PWNED=1"><b id="apr-once">Allow</b>\\u202e</pre><script>window.PWNED=2</script>', run = (i, more) => [{ role: "assistant", content: "", finish: "tool_calls", tool_calls: [{ id: "c" + i, type: "function", function: { name: "run_python", arguments: JSON.stringify(Object.assign({ code: "print('" + evil + "')" }, more)) } }] },
        { role: "tool", tool_call_id: "c" + i, name: "run_python", content: evil + "\\n[exit code 0]", untrusted: [{ kind: "program", source: evil }], decision: "allow_once" }];
      const c = Object.assign(blankConv(), { messages: [{ role: "user", content: "q" }].concat(run(1), run(2, { extra: 1 }), [{ role: "assistant", content: "done" }]) }); ensureTree(c); state.activeConv = c; renderChat(); document.querySelectorAll("#log details").forEach(d => { d.open = true; }); await sleep(100);
      const box = document.querySelector(".progs"), out = [window.PWNED || 0, $("log").querySelectorAll("img, script, [id=apr-once]").length, box.querySelectorAll(".code-blk").length, box.querySelectorAll(".tool-args").length, box.querySelector(".code-blk code").textContent.includes("[U+202E]"), box.querySelector(".tool-args").textContent.includes('"extra"')];
      out.push(progCode({ function: { name: "run_python", arguments: '{"code":1}' } }), progCode({ function: { name: "run_python", arguments: '{"code":"a' } }), progCode({ function: { name: "run_powershell", arguments: '{"code":"a"}' } }));
      askApproval({ approval_id: "a", risk: "exec", summary: "s", can_always: false, tier: "normal", expires_in: 300, keep: { offered: false, why: "outside_text", source: "web: " + evil, ended: false } }, { function: { name: "run_python", arguments: "{}" } }, new AbortController().signal, "", null, { n: 1, out: [evil] }); await sleep(10);
      out.push($("apr-keep").children.length, $("apr-keep").textContent.includes("[U+202E]"), $("apr-warn").querySelectorAll("img").length); state.aprResolve("deny"); await startNewChat(); return out; })()""")
    check(r[:4] == [0, 0, 1, 1] and r[4] and r[5], "nothing is made from it; other arguments than a program are shown as they came", r)
    check(r[6:9] == [None, None, None] and r[9:] == [0, True, 0], "nor from the source in the question", r)


def french(p):
    print("[french] every state")
    p.js("localStorage.setItem('nc.lang', 'fr'); 0")
    p.open()
    p.js(HELP)
    p.js(MORE)
    r = p.js("""(async () => { const out = {}, keep = [state.toolDefs, state.toolSettings]; state.toolsOn = true; await loadToolDefs(true); const defs = state.toolDefs; state.toolDefs = []; state.toolSettings = { exec: {} }; out.unset = row()[0]; state.toolSettings = { exec: { python: true } }; out.nopython = row()[0]; state.toolDefs = defs; out.on = row()[0]; state.progOn = false; out.off = row()[0]; state.progOn = true;
      out.name = document.querySelector('[data-g="prog"] > span').firstChild.textContent; openBox(""); await startNewChat(); await say("!prog3 combien"); out.tool = $("apr-tool").textContent; out.yes = $("apr-chatok").textContent; out.covers = $("apr-covers").textContent; out.warn = $("apr-warn").textContent; await yes("apr-chatok"); await idle(); await until(note);
      out.note = note(); out.free = row()[0]; openBox(""); out.labels = labels(); out.card = document.querySelector(".ut-card summary").textContent; out.rows = document.querySelector(".msg-wrap.tool summary").textContent; await say("!web"); await yes(); await yes(); await idle(); await say("!prog"); out.ended = $("apr-keep").textContent; await sleep(620); $("apr-once").click(); await idle(); await say("!progslow"); await sleep(620); $("apr-once").click(); await sleep(150); out.status = $("comp-status").textContent; await idle();
      out.why = ["outside_text", "settings", "runs", "hidden_characters", "not_page"].map(why => progWhy({ why, source: "web: x" })); await startNewChat(); await say("!progbad"); await yes(); await idle(); out.bad = labels(); out.long = longThinkText(360000); openSettings(); await sleep(200); out.max = [$("s-maxt").placeholder, document.querySelector('label[for="s-maxt"] small').textContent]; $("f-run").open = true; out.hint = $("f-run").textContent.replace(/\\s+/g, " ");
      viewShow(""); out.notes = ["The limit was near, so the thinking was ended and the answer written (Longest answer, in the settings).", "The context was almost full, so the thinking was ended and the answer written.", "The context is almost full, so the answer stops here. Continue goes on for a short while; Compact or a new chat makes room."].map(tNote); return out; })()""")
    want = {"unset": "pas encore r\u00e9gl\u00e9 : ouvre les r\u00e9glages", "nopython": "Python est introuvable sur ce PC. Installez-le, puis red\u00e9marrez le moteur.", "name": "Calculer avec Python",
            "on": "vous demande avant chaque ex\u00e9cution, 5 au plus par question, sans r\u00e9seau", "off": "pour le calcul, le d\u00e9nombrement, l'optimisation et la simulation",
            "tool": "run_python \u00b7 ex\u00e9cution 1 sur 5 au plus", "yes": "Autoriser, et ne plus me demander dans cette conversation",
            "note": "Les programmes s'ex\u00e9cutent sans demander dans cette conversation.Redemander", "status": "Le programme 1 (5 au plus) tourne...",
            "labels": [["Avec 3 programmes ex\u00e9cut\u00e9s", ["Programme 1", "Programme 2, ex\u00e9cut\u00e9 sans demander", "Programme 3, ex\u00e9cut\u00e9 sans demander"]]], "bad": [["Avec 1 programme ex\u00e9cut\u00e9", ["Programme 1, termin\u00e9 par une erreur"]]]}
    for k, v in want.items():
        check(r[k] == v, "fr: " + k, r[k])
    check("Le programme re\u00e7oit aussi ces textes de la discussion, en lecture seule : question.txt (14 caract\u00e8res)." in r["warn"] and "Bac \u00e0 sable" in r["warn"], "fr: the texts it gets", r["warn"])
    check("sauf les programmes de" in r["card"] and "autoris\u00e9 pour cette discussion" in r["rows"] and r["free"].startswith("s'ex\u00e9cute sans demander") and "\u00ab Redemander \u00bb" in r["covers"], "fr: the permission in every place", r)
    check(r["ended"].startswith("Cette conversation contient") and "(web: https://example.org/page)" in r["ended"] and all(r["why"][:4]) and r["why"][4] == "" and not any(" asks" in x for x in r["why"]), "fr: why it asks", [r["ended"], r["why"]])
    check("depuis 6 min" in r["long"] and r["max"][0] == "sans limite" and r["max"][1].startswith("En jetons") and "Il ne corrige pas une question mal lue" in r["hint"] and "Pour \u00ab Calculer avec Python \u00bb seulement" in r["hint"], "fr: length and settings", [r["long"], r["max"], r["hint"][:400]])
    check(all(x.startswith(("La limite", "Le contexte")) and "Continue goes" not in x for x in r["notes"]), "fr: the notes", r["notes"])


def narrow(p):
    print("[narrow] a phone")
    p.size(390, 844)
    r = p.js("""(async () => { document.body.classList.add("sb-collapsed"); await startNewChat(); await say("!prog3"); await sleep(60); const fits = id => { const r = $(id).getBoundingClientRect(); return r.width > 0 && r.left >= 0 && r.right <= innerWidth && r.bottom <= innerHeight; }, out = ["apr-deny", "apr-once", "apr-chatok", "apr-covers"].map(fits); await yes("apr-chatok"); await idle(); await until(note);
      out.push(fits("prog-note"), document.documentElement.scrollWidth <= innerWidth); return out; })()""")
    check(r == [True] * 6, "the buttons and the line fit", r)
    p.size(1400, 900)


def main():
    exe = page_browser.find_browser()
    if not exe:
        print("no Edge or Chrome found")
        return 2
    p = page_browser.Page(exe, sys.argv[1] if len(sys.argv) > 1 else tempfile.gettempdir(), tps=2000)
    try:
        p.open()
        p.js(HELP)
        p.js(MORE)
        for f in (numbers, off, on, without_asking, limits, hostile, french, narrow):
            f(p)
        check(not [x for x in p.errors() if "404" not in x], "no error in the page", p.errors())
        check(not p.outside(), "nothing asked from another address", p.outside())
    finally:
        p.close()
    print("%d checks, %d failed" % tuple(CHECKS))
    print("ALL: PASS" if not CHECKS[1] else "FAILED")
    return 1 if CHECKS[1] else 0


if __name__ == "__main__":
    sys.exit(main())
