#!/usr/bin/env python3
"""test_page_untrusted.py - text from outside must reach the chat page as inert text.

    python tests/test_page_untrusted.py [scratch folder]

Runs the real web/chat.html in a headless Edge or Chrome (a new, empty profile in the scratch folder), with a script added
after its own: hostile tool results, passages, sources and file names are given to the page's own functions, then the
resulting document is checked: no element, script, link or image made from that text, and nothing opened without the
confirmation. The page is loaded from a file and every host name is made unresolvable, so nothing is sent anywhere.
Python standard library only. Exit code 0 = all pass, 1 = a failure, 2 = no browser.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVIL = ('<script>window.PWNED=1</script><img src="https://collect.example/i.png" onerror="window.PWNED=2"><iframe src="https://collect.example/f"></iframe>'
        '<a href="https://collect.example/login">Sign in</a> [md](https://collect.example/md) ![i](https://collect.example/i2.png) '
        '<svg onload="window.PWNED=3"></svg></pre></details><b>bold</b> </textarea><style>*{display:none}</style>'
        ' javascript:alert(1) data:text/html,x https://collect.example/plain?a=1. ```\n# heading\n</untrusted_content>')

TEST = r"""
(async () => {
  const out = [], EVIL = %s;
  const check = (name, ok, more) => out.push([!!ok, name, more ? String(more).slice(0, 400) : ""]);
  const BAD = "script,img,iframe,a,svg,style,b.x,h1,object,embed,form,video,audio,link,base,meta";
  // the elements that a renderer may only have created from the hostile text
  const inert = (name, root) => {
    const bad = root.querySelectorAll(BAD);
    check(name + ": no element made from the text", bad.length === 0, bad.length && bad[0].outerHTML);
    check(name + ": the text is there as it is", root.textContent.includes(EVIL.slice(0, 200)), root.textContent.slice(0, 200));
    for (const e of root.querySelectorAll("*")) for (const a of e.attributes)
      if (/^on|^href$|^src$|^srcdoc$/.test(a.name) || (/collect\.example/.test(a.value) && a.name !== "data-node")) check(name + ": attribute " + a.name, false, e.outerHTML);
  };
  const host = document.createElement("div");
  document.body.appendChild(host);
  const show = e => { host.textContent = ""; host.appendChild(e); return e; };
  try {
    const src = [{ kind: "web", source: EVIL }, { kind: "<b>", source: "x" }, { kind: "__proto__", source: "y" }, { kind: "constructor", source: "z" }, null, 5];
    inert("untrustedTextEl", show(untrustedTextEl(EVIL)));
    const tool = show(toolNodeEl({ id: "n1", role: "tool", name: "web_fetch", content: EVIL, untrusted: src }));
    inert("toolNodeEl", tool);
    check("the marker names the source", tool.querySelector(".ut-mark") && tool.querySelector(".ut-mark").textContent.includes("web page"));
    check("an unknown kind is shown as unknown", untrustedClean(src).slice(1).every(u => u.kind === "unknown"), JSON.stringify(untrustedClean(src)));
    check("a tool message without the field is marked", untrustedOf({ role: "tool", name: "t", content: "" }).length === 1);
    check("an empty list from the engine is not", untrustedOf({ role: "tool", name: "calculator", content: "5", untrusted: [] }).length === 0);
    inert("untrustedMark", show(untrustedMark(src)));
    // an attached file is text from outside for the model only when the person said so; the tools ask in both cases
    const files = [{ kind: "document", source: "own.txt" }, { kind: "document", source: "marked.txt" }, { kind: "import", source: "chat.json" }];
    const marks = Array.from(show(untrustedMark(files, [{ name: "own.txt" }, { name: "marked.txt", outside: "0a1b2c3d" }])).querySelectorAll(".ut-mark"), m => m.textContent);
    check("an attached file is called what it is", JSON.stringify(marks) === JSON.stringify(["Attached file \u00b7 own.txt", "Text from outside \u00b7 attached document \u00b7 marked.txt", "Text from outside \u00b7 imported chat \u00b7 chat.json"]), JSON.stringify(marks));
    check("the question of a tool names attached files", show(untrustedCardEl({ sources: files.slice(0, 2) })).textContent.includes("holds attached files, which someone else may have written") && show(untrustedCardEl({ sources: files })).textContent.includes("holds text from outside"));
    const card = show(untrustedCardEl({ sources: src, passages: [{ text: EVIL, why: EVIL, source: EVIL }, null], more_sources: "<b class=x>", note: "" }));
    inert("untrustedCardEl", card);
    check("the card always has the note", card.textContent.includes("signals, not guarantees"));
    check("a broken card still shows", untrustedCardEl(null).textContent.includes("Strict approval") && untrustedCardEl({ sources: "x", passages: 7 }).textContent.includes("signals"));

    // addresses: listed as text, opened only after the confirmation, never a script address
    const urls = untrustedUrls(EVIL);
    check("only http(s) addresses are listed", urls.length > 3 && urls.every(u => u.startsWith("https://collect.example/")), JSON.stringify(urls));
    const opened = [], asked = [];
    const o1 = window.open, c1 = window.confirm;
    window.open = (...a) => { opened.push(a); return null; };
    window.confirm = m => { asked.push(m); return false; };
    const b = show(untrustedTextEl("see https://collect.example/plain?secret=1")).querySelector("button");
    b.click();
    check("refused: nothing opened, the full address was shown", opened.length === 0 && asked.length === 1 && asked[0].includes("https://collect.example/plain?secret=1"), JSON.stringify(asked));
    window.confirm = () => true;
    b.click();
    check("accepted: opened without an opener or a referrer", opened.length === 1 && opened[0][1] === "_blank" && /noopener/.test(opened[0][2]) && /noreferrer/.test(opened[0][2]), JSON.stringify(opened));

    // a link of an answer written after outside text was read
    state.activeConv = blankConv();
    const answer = () => { const d = el("div"); renderMarkdown(d, "[ok](https://collect.example/?d=private) ![x](https://collect.example/x.png)"); return show(d); };
    window.confirm = m => { asked.push(m); return false; };
    const click = a => { const e = new MouseEvent("click", { bubbles: true, cancelable: true }); a.addEventListener("click", x => { click.stopped = x.defaultPrevented; x.preventDefault(); }); a.dispatchEvent(e); return click.stopped; };
    asked.length = 0;
    check("control: no question in a clean chat", !click(answer().querySelector("a")) && asked.length === 0);
    check("an answer never loads a remote image", !answer().querySelector("img"));
    addNode(state.activeConv, { id: "n1", role: "tool", name: "web_fetch", content: EVIL, untrusted: src }, null);
    opened.length = 0;
    const held = answer().querySelector("a");
    check("after outside text a link has no address for the browser", !held.hasAttribute("href") && held.title.includes("?d=private"), held.outerHTML);
    check("the full address is asked", click(held) && asked.length === 1 && asked[0].includes("?d=private") && opened.length === 0, JSON.stringify(asked));
    window.confirm = () => true;
    held.click();
    check("and opened after a yes", opened.length === 1 && opened[0][0].includes("?d=private") && /noreferrer/.test(opened[0][2]), JSON.stringify(opened));

    // the review of an MCP server
    const rv = { name: EVIL, review: { approval_id: "mcp_1", kind: "changed", program: EVIL, args: [EVIL], files: [{ path: EVIL, sha256: "0" }, null], access: EVIL, names: [EVIL],
                 changes: [{ what: EVIL, before: "Echo a text.", after: "Echo a " + EVIL }, null], flagged: [{ tool: EVIL, text: EVIL, why: EVIL }, null],
                 tools: [{ name: EVIL, description: EVIL, parameters: { type: "object", properties: { [EVIL]: { description: EVIL } } } }, null], notes: [EVIL] } };
    const re = show(mcpReviewEl(rv));
    inert("MCP review", re);
    check("the diff marks the part that changed", re.querySelectorAll("mark").length === 2 && !re.querySelectorAll("mark")[1].textContent.startsWith("Echo") && re.querySelectorAll("mark")[1].textContent.includes("PWNED"));
    check("two answers, none focused", re.querySelectorAll("button").length === 2 && !re.contains(document.activeElement));
    rv.review.approval_id = null;
    check("a server whose tools are not known cannot be approved", mcpReviewEl(rv).querySelectorAll("button").length === 0);

    // the approval card in the strict tier
    const ctl = new AbortController();
    const p = askApproval({ approval_id: "a", risk: "read", summary: EVIL, can_always: false, tier: "strict", expires_in: 300, warnings: [EVIL],
                            untrusted: { sources: src, passages: [{ text: EVIL, why: "w", source: "s" }] } }, { function: { name: "fs_read", arguments: EVIL } }, ctl.signal, "");
    inert("approval card", $("apr-body"));
    check("around it only what the page itself says", $("apr-h").textContent === "Read this file?" && Array.from($("u-ask").querySelectorAll("button"), b => b.id).join() === "apr-fold,apr-rest,apr-deny,apr-once,apr-chatok,apr-always" && !$("u-ask").querySelector(".ask-foot").textContent.includes("PWNED"), $("u-ask").querySelector(".ask-foot").textContent);
    check("the full arguments are closed when the summary is whole", !$("apr-full").open && $("apr-cut").hidden);
    check("strict part shown, no always, the yes is not the main button", !$("apr-ut").hidden && getComputedStyle($("apr-always")).display === "none" && getComputedStyle($("apr-chatok")).display === "none" && getComputedStyle($("apr-ut")).display !== "none" && $("apr-once").className !== "primary" && document.activeElement !== $("apr-once"));
    ctl.abort();
    await p;
    const p2 = askApproval({ approval_id: "a", risk: "network", summary: "s", can_always: true, tier: "normal", untrusted: null }, { function: { name: "web_fetch", arguments: "{}" } }, new AbortController().signal, "");
    state.aprResolve("deny");
    await p2;
    const p3 = askApproval({ approval_id: "a", risk: "mcp", summary: "cut", summary_hidden: 5000, can_always: false, tier: "normal", untrusted: null }, { function: { name: "x", arguments: "{}" } }, new AbortController().signal, "");
    check("a cut summary opens the full arguments", $("apr-full").open && !$("apr-cut").hidden && /5.?000/.test($("apr-cut").textContent), $("apr-cut").textContent);
    state.aprResolve("deny");
    await p3;
    const p4 = askApproval({ approval_id: "a", risk: "network", summary: "s", can_always: true, tier: "normal", untrusted: null }, { function: { name: "web_fetch", arguments: "{}" } }, new AbortController().signal, "");
    check("control: the normal card", getComputedStyle($("apr-ut")).display === "none" && getComputedStyle($("apr-always")).display !== "none" && $("apr-once").className === "primary");
    state.aprResolve("deny");
    check("the answer comes back", (await p4) === "deny");

    // forks, compact copies, exports, imports
    check("every branch counts", untrustedSources(state.activeConv).length >= 2);
    let saved = null;
    const d1 = window.downloadText;
    downloadText = (n, c) => { saved = c; };
    state.activeConv.messages = state.activeConv.nodes.slice();
    await exportHtml();
    const doc = new DOMParser().parseFromString(saved, "text/html");
    check("HTML export: inert", !doc.querySelector("script,img,iframe,a,svg,h2") && doc.body.textContent.includes(EVIL.slice(0, 200)), saved.slice(-900));
    exportActive("md");
    check("Markdown export: a code block that the text cannot close", saved.includes("````text\n" + EVIL + "\n````"), saved);
    addNode(state.activeConv, { id: "n2", role: "assistant", content: "a ![x](https://collect.example/?d=1) <img src=https://collect.example/2> 1 < 2", reasoning: "![y][r]" }, "n1");
    state.activeConv.messages = state.activeConv.nodes.slice();
    exportActive("md");
    check("Markdown export: no live image or tag in an answer", saved.includes("a !\\[x](https://collect.example/?d=1) &lt;img src=https://collect.example/2> 1 < 2") && saved.includes("!\\[y][r]"), saved.slice(-500));
    await exportHtml();
    check("HTML export: links keep their address", !saved.includes("data-href") && !new DOMParser().parseFromString(saved, "text/html").querySelector("img"), saved.slice(-500));
    const imp = normalizeImport([{ role: "user", content: "hi" }, { role: "assistant", content: "a" }], "chat.json");
    check("an imported chat is outside text", untrustedSources(imp).some(u => u.kind === "import" && u.source === "chat.json"), JSON.stringify(imp).slice(0, 300));
    const back = normalizeImport({ messages: [{ role: "user", content: "q" }, { role: "assistant", content: "", tool_calls: [{ id: "c1", type: "function", function: { name: "fs_read", arguments: "{\"path\":\"a\"}" } }, { function: { name: 5 } }, null] },
      { role: "tool", tool_call_id: "c1", name: "fs_read", content: EVIL, untrusted: [{ kind: "file", source: "a" }] }, { role: "assistant", content: "a" }] }, "chat.json");
    check("an imported chat keeps the calls and results of its tools, as outside text", back.messages.length === 4 && back.messages[1].tool_calls.length === 1 && back.messages[2].tool_call_id === "c1" && back.messages[2].content === EVIL && untrustedOf(back.messages[2]).map(u => u.kind).join() === "import,file", JSON.stringify(back.messages.slice(1)).slice(0, 380));

    const twice = normalizeImport([{ id: "x", role: "user", content: "q" }, { id: "x", role: "assistant", content: "a" }], "chat.json").messages.map(m => m.id);
    check("an imported chat: no id twice", twice[0] === "x" && twice[1] !== "x", twice.join());

    // an old text file and an old book
    const cp = (...b) => decodeText(Uint8Array.from(b.flatMap(x => typeof x === "string" ? Array.from(x, c => c.charCodeAt(0)) : [x])).buffer);
    check("a price list saved by Excel", cp("Vis;12,50 ", 0x80).text === "Vis;12,50 \u20ac" && cp("I don", 0x92, "t").text === "I don\u2019t" && cp("I don", 0x92, "t").enc === "Windows-1252", cp("Vis;12,50 ", 0x80).text);
    check("the names of the letters in a book", LATIN1.length === 96 && xhtmlText("<p>L&rsquo;&eacute;t&eacute; &agrave; No&euml;l &yuml;&toString;</p>") === "L\u2019\u00e9t\u00e9 \u00e0 No\u00ebl \u00ff&toString;", xhtmlText("&eacute;&yuml;"));

    // characters that hide or reorder text are written out where something is approved, and the page says so
    const RLO = "\u202e", bat = "Write 3 bytes to notes/photo" + RLO + "gpj.bat (create)", raw = '{"path":"notes/photo' + RLO + 'gpj.bat"}';
    const p5 = askApproval({ approval_id: "a", risk: "write", summary: bat, tier: "normal", untrusted: null }, { function: { name: "fs_write", arguments: raw } }, new AbortController().signal, "");
    check("approval card: direction characters", $("apr-summary").textContent.includes("photo[U+202E]gpj.bat") && $("apr-args").textContent.includes("[U+202E]") && !$("u-ask").textContent.includes(RLO) && !$("apr-warn").hidden && /cannot be seen/.test($("apr-warn").textContent), $("u-ask").textContent.slice(0, 300));
    state.aprResolve("deny");
    await p5;
    const jq = show(rnQuestion({ id: "j", question: { tool: "fs_write", risk: "write", summary: bat, arguments: raw, warnings: [] } }));
    check("the question of a job: the same", jq.querySelector(".apr-summary").textContent.includes("[U+202E]") && !jq.textContent.includes(RLO) && /cannot be seen/.test(jq.textContent), jq.textContent);
    check("the call in the chat: the same", show(toolCallsEl([{ function: { name: "fs_write", arguments: raw } }])).textContent.includes("[U+202E]"));
    // what is part of the writing is not called hidden: a family emoji, a Persian word; the same characters in a Latin word are
    const fam = "\ud83d\udc68\u200d\ud83d\udc69\u200d\ud83d\udc67 \u0645\u06cc\u200c\u062e\u0648\u0627\u0647\u0645 \u0915\u094d\u200d\u0937";
    check("joiners of emoji and scripts", agVisibleText(fam) === fam && !hiddenNote(fam, []).length && agVisible(fam).includes("[U+200D]") && agVisibleText("pa\u200dy\u200c \u200b") === "pa[U+200D]y[U+200C] [U+200B]" && hiddenNote(fam + "a\u200db", []).length === 1, agVisibleText(fam));
    // the review of the agent: two bytes that are not UTF-8 look the same
    const latin = w => agRisk({ state: "open", kind: "changed", path: "latin.py", warnings: w, hunks: [{ lines: [[" ", "\ufffd"], ["-", "caf\ufffd"], ["+", "caf\ufffd"]] }] });
    check("a change that cannot be shown exactly is marked, once", latin([]).length === 1 && /not UTF-8/.test(latin([])[0]) && latin(["This line holds bytes that are not UTF-8"]).length === 1 &&
      agRisk({ state: "open", kind: "changed", path: "a.py", warnings: [], hunks: [{ lines: [[" ", "\ufffd"], ["+", "x"]] }] }).length === 0, JSON.stringify(latin([])));

    // the order of the messages: every short chat is taken by the engine after the repair, and one that it took before is not touched
    const call = (...ids) => ({ role: "assistant", content: null, tool_calls: ids.map(id => ({ id, type: "function", function: { name: "f", arguments: "{" } })) });
    const KIND = { u: () => ({ role: "user", content: "q" }), a: () => ({ role: "assistant", content: "x" }), e: () => ({ role: "assistant", content: "" }), c: () => call("1"), d: () => call("1", "2"), t: () => ({ role: "tool", tool_call_id: "1", name: "f", content: "r" }) };
    const engineTakes = l => {                   // chat_error() of src/tok/chat.cpp and the tool rule of parse_chat(), written a second time
      let n = 0;
      for (let i = 0; i < l.length; i++) {
        const m = l[i], calls = (m.tool_calls || []).length;
        if (m.role === "system") continue;
        if (m.role === "tool") { if (!i || !(l[i - 1].role === "tool" || (l[i - 1].tool_calls || []).length)) return false; continue; }
        if (m.role === "assistant" && !m.content && !calls) return false;
        if (calls) continue;
        if ((m.role === "user") !== (n % 2 === 0)) return false;
        n++;
      }
      return true;
    };
    let seqs = [""], bad = [], repaired = 0;
    for (let n = 0; n < 6; n++) {
      seqs = seqs.flatMap(s => Object.keys(KIND).filter(k => !(k === "u" && s.endsWith("u"))).map(k => s + k));       // two questions in a row are one message
      for (const s of seqs) {
        const l = [{ role: "system", content: "s" }].concat(Array.from(s, k => KIND[k]())), r = inOrder(l);
        if (engineTakes(l) ? r !== l : (repaired++, !engineTakes(r) || !l.every(m => !m.content || r.some(x => x.content === m.content)) || JSON.stringify(inOrder(r)) !== JSON.stringify(r))) bad.push(s);
      }
    }
    check("the order of the messages: repaired when the engine refuses it, untouched when not", !bad.length && repaired > 1000, repaired + " " + bad.slice(0, 20).join());
    const said = inOrder(["u", "d", "t", "u"].map(k => KIND[k]()));
    check("a call without a result gets one, and the new question is a message of its own", said.map(m => m.role).join() === "user,assistant,tool,tool,assistant,user" && said[3].tool_call_id === "2" && said[3].content.startsWith("No result was recorded"), JSON.stringify(said));

    // an export of this page: all branches, checked like the messages; what cannot be taken is named
    const left = [], file = { title: "t", session: "../x", project_id: "gone", settings: { book: "x" }, active_leaf: "a2", messages: [{ id: "q", role: "user", content: "q" }], nodes: [
      { id: "q", role: "user", content: "q", parent: "s", attachments: [{ id: "nope", name: "f.txt" }, 5], retrieval: { index: "i", context: EVIL, results: [{ id: 1, path: EVIL }, null] }, book: { id: "b", slices: [[5, 2]] } }, { id: "s", role: "system", content: "sys", parent: null },
      { id: "a1", role: "assistant", content: "one", parent: "q", finish: "length", compare: '"]', recipe: 5 }, { id: "a2", role: "assistant", content: "two", parent: "x1", finish: EVIL, think_ms: "9" }, { id: "x1", role: "assistant", content: { a: 1 }, parent: "q" }, null,
      { id: "r1", role: "user", content: "ring", parent: "r2" }, { id: "r2", role: "assistant", content: "ring", parent: "r1", tool_calls: [{ id: "c", function: { name: "f" }, not_run: true }] }] };
    const got = normalizeImport(file, "chat.json", left), of = id => got.nodes.find(n => n.id === id);
    check("an imported tree: branches, parents and the open one", got.nodes.length === 5 && of("q").parent === null && of("a1").parent === "q" && of("a2").parent === "q" && got.messages.map(m => m.id).join() === "q,a2" && got.system_prompt === "sys", JSON.stringify(got).slice(0, 380));
    check("a ring of parents is cut", !!of("r1").parent !== !!of("r2").parent && deepestFrom(got, of("r1")) && of("r2").tool_calls[0].not_run === true);
    check("only values of the right kind are taken", of("a1").finish === "length" && of("a1").recipe === undefined && !of("a1").compare && of("a2").finish === undefined && of("a2").think_ms === undefined && !of("q").book && !got.session && !got.settings.book && of("q").retrieval.results.length === 1, JSON.stringify(of("a2")));
    check("every message of it is outside text", got.nodes.every(n => untrustedOf(n).some(u => u.kind === "import")));
    check("what is missing is named", left.some(x => x.includes("f.txt")) && left.some(x => x.includes("project")) && left.some(x => x.includes("book")) && left.some(x => x.includes("without text")), left.join(" | "));

    // while an answer is written, its finished parts keep their elements
    const live = el("div", "md"), txt = "One.\n\n```js\nlet a = 1;\n```\n\n- first\n- sec", tail = "ond\n- third **b**\n\nEnd $x$ and `c`";
    host.textContent = "";
    host.appendChild(live);
    renderStream(live, txt);
    const block = live.querySelector(".code-blk"), item = live.querySelector("li"), word = live.querySelectorAll("li")[1].firstChild;
    block.querySelector("button .lbl").textContent = "Copied";
    for (let k = 1; k <= tail.length; k++) renderStream(live, txt + tail.slice(0, k));
    check("a finished block, a finished item and the growing text are the same nodes", live.querySelector(".code-blk") === block && live.querySelector("li") === item && live.querySelectorAll("li")[1].firstChild === word && word.data === "second");
    block.querySelector("button .lbl").textContent = "Copy";
    const whole = el("div", "md");
    renderMarkdown(whole, txt + tail, true);
    check("and the result is what one drawing gives", live.isEqualNode(whole), live.innerHTML.slice(0, 380));

    // the command line of an answer, for Windows PowerShell
    const cmdOf = q => ncCommand({ messages: [], nodes: [{ id: "u", role: "user", content: q, parent: null }] }, { id: "a", parent: "u", recipe: { max_tokens: 5, temperature: 0, top_p: 1, min_p: 0, seed: 1 } });
    check("no command that would run another prompt", !(await cmdOf('print("hello world")')).cmd && !(await cmdOf("C:\\")).cmd && /prompt-file/.test((await cmdOf('a "b"')).why));
    check("single quotes, straight and curved, are doubled", (await cmdOf("l'\u00e9t\u00e9, l\u2019\u00e9t\u00e9")).cmd.includes("'l''\u00e9t\u00e9, l\u2019\u2019\u00e9t\u00e9'"));
    check("names of prompts and variables with accents", cmdName("R\u00e9sum\u00e9 !") === "resume" && cmdName("\u603b\u7ed3") === "" && promptVars("{{pr\u00e9nom}} {{ \u00e9l\u00e8ve }} {{a-b}} {{<b>}}").join() === "pr\u00e9nom,\u00e9l\u00e8ve,a-b");

    // the probabilities of the Uncertainty view are one value of a saved chat, not twenty per token
    const lps = Array.from({ length: 500 }, (_, i) => ({ t: "w" + i, lp: -0.1, b: [119, 49], top: [["a", -1], ["b", -2]] })), chat = { messages: [], nodes: [{ id: "n1", role: "user", content: "q", parent: null }, { id: "n2", role: "assistant", content: "x", parent: "n1", logprobs: lps }] };
    ensureTree(chat);
    const packed = JSON.parse(JSON.stringify(packConv(chat)));
    check("they are stored once, as one text in a list of objects, as the server wants it", packed.nodes[1].logprobs.length === 1 && typeof packed.nodes[1].logprobs[0].json === "string" && !packed.messages[1].logprobs && chat.nodes[1].logprobs === lps);
    ensureTree(packed);
    check("and come back as they were", JSON.stringify(packed.messages[1].logprobs) === JSON.stringify(lps));
    await new Promise(r => setTimeout(r, 300));
    check("no code of the text ran", window.PWNED === undefined, window.PWNED);
  } catch (e) { check("the test ran to the end", false, e && e.stack); }
  const res = document.createElement("template");
  document.title = "done";
  const pre = document.createElement("pre");
  pre.id = "page-test-result";
  pre.textContent = "RESULT" + btoa(unescape(encodeURIComponent(JSON.stringify(out)))) + "END";
  document.body.appendChild(pre);
})();
"""


def main():
    browsers = [os.path.join(os.environ.get(v, ""), p) for v in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA")
                for p in (r"Microsoft\Edge\Application\msedge.exe", r"Google\Chrome\Application\chrome.exe")]
    exe = next((b for b in browsers if os.path.isfile(b)), None)
    if not exe:
        print("no Edge or Chrome found")
        return 2
    base = sys.argv[1] if len(sys.argv) > 1 else tempfile.gettempdir()
    os.makedirs(base, exist_ok=True)
    work = tempfile.mkdtemp(prefix="nc_page_test_", dir=base)
    try:
        with open(os.path.join(ROOT, "web", "chat.html"), encoding="utf-8") as f:
            page = f.read()
        cut = page.rindex("</script>") + len("</script>")
        test = TEST.replace("%s", json.dumps(EVIL).replace("</", "<\\/"), 1)
        path = os.path.join(work, "page.html")
        with open(path, "w", encoding="utf-8") as f:
            f.write(page[:cut] + "\n<script>" + test + "</script>" + page[cut:])
        r = subprocess.run([exe, "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check", "--disable-background-networking",
                            "--disable-component-update", "--disable-sync", "--disable-extensions", "--lang=en-US", "--accept-lang=en-US", "--host-resolver-rules=MAP * ~NOTFOUND",
                            "--user-data-dir=" + os.path.join(work, "profile"), "--virtual-time-budget=8000", "--dump-dom",
                            "file:///" + path.replace("\\", "/")], capture_output=True, timeout=90)
        m = re.search(r"RESULT([A-Za-z0-9+/=]+)END", r.stdout.decode("utf-8", "replace"))
        if not m:
            print("FAIL the page did not finish the test", r.stderr.decode("utf-8", "replace")[-800:])
            return 1
        import base64
        res = json.loads(base64.b64decode(m.group(1)))
        bad = [x for x in res if not x[0]]
        for ok, name, more in bad:
            print("  FAIL", name, "|", more.encode("ascii", "replace").decode())
        print("%d checks, %d failed\nALL: %s" % (len(res), len(bad), "FAIL" if bad else "PASS"))
        return 1 if bad else 0
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
