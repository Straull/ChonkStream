"""test_page_details.py - small things of the chat page that go wrong without a word: old text files, cells pasted from Excel, more than
16 pictures, the unsent message and the settings of each chat, stopped tool calls, deleted questions, attachments that are not ready,
projects and prompts changed in two tabs, dialogs left by accident, what moves while an answer is written, files held by another program,
chats kept in the browser only, French. Runs the page against the stand-in server (page_browser.py)
in a headless Edge or Chrome. No model, no GPU, no network.

    python tests/test_page_details.py [scratch folder]
"""
import base64
import json
import os
import sys
import tempfile

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import page_browser

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
CHECKS = [0, 0]
# the stand-in model for "!deep": it thinks for a long time, and calls a tool when its thinking is ended; "!coded": a block of code, then
# words for some seconds; "!full": an answer that ends with the context
DEEP = r"""
import json, time
first = m.H.chat
def chat(self, b):
    said = [m.part_text(x.get("content"))[0] for x in b["messages"] if x.get("role") == "user"]
    if said and ("!coded" in said[-1] or "!full" in said[-1]) and not m.order_error(b["messages"]):
        return coded(self, "!full" in said[-1])
    if not said or "!deep" not in said[-1] or b["messages"][-1]["role"] == "tool" or m.order_error(b["messages"]):
        return first(self, b)
    self.send_response(200)
    self.send_header("Content-Type", "text/event-stream")
    self.end_headers()
    def w(delta, fin=None):
        self.wfile.write(("data: " + json.dumps({"id": "chatcmpl-deep", "choices": [{"index": 0, "delta": delta, "finish_reason": fin}]}) + "\n\n").encode())
        self.wfile.flush()
    try:
        for k in range(0 if b.get("continue") else 200):
            w({"reasoning_content": "thinking about the file "})
            time.sleep(0.05)
        w({"tool_calls": [{"index": 0, "id": "call_1", "type": "function", "function": {"name": "calculator", "arguments": "{}"}}]})
        w({}, "tool_calls")
        self.wfile.write(b"data: [DONE]\n\n")
    except OSError:
        pass
def coded(self, full):
    self.send_response(200)
    self.send_header("Content-Type", "text/event-stream")
    self.end_headers()
    def w(delta, fin=None, usage=None):
        j = {"id": "chatcmpl-coded", "choices": [{"index": 0, "delta": delta, "finish_reason": fin}]}
        if usage:
            j["usage"] = usage
        self.wfile.write(("data: " + json.dumps(j) + "\n\n").encode())
        self.wfile.flush()
    try:
        w({"reasoning_content": "a thought"})
        w({"content": "First words.\n\n```python\nx = 1  # " + "wide " * 80 + "\n```\n\nThen "})
        for k in range(2 if full else 160):
            w({"content": "word "})
            time.sleep(0.02)
        w({}, "length" if full else "stop", {"prompt_tokens": 262100 if full else 10, "completion_tokens": 44, "engine": {"prompt_ms": 1}})
        self.wfile.write(b"data: [DONE]\n\n")
    except OSError:
        pass
m.H.chat = chat
"""
# runs before the page: the newest chat cannot be read, the list of chats is slow, and the user is fast
EARLY = """if (location.hostname === "127.0.0.1") { const real = window.fetch; window.fetch = async (u, o) => {
    if (String(u) === "/api/conversations") await new Promise(r => setTimeout(r, 900));
    if (%BUSY% && /^\\/api\\/conversations\\/.+/.test(String(u)) && (!o || !o.method || o.method === "GET")) return new Response(JSON.stringify({ error: { message: "another program holds the file", code: "file_busy" } }), { status: 503 });
    return real(u, o); };
  addEventListener("DOMContentLoaded", () => setTimeout(() => { document.getElementById("input").value = "typed early"; attachFiles([new File(["early text"], "early.txt")]); }, 200)); }"""


def check(ok, what, more=""):
    CHECKS[0] += 1
    if not ok:
        CHECKS[1] += 1
        print("  FAIL", what, "|", str(more)[:600])


TEXT = "Été à Noël : l'élève a reçu ses clés près de l'hôtel, où ça brûle. Dès août, le maïs coûte 3 £.\nÇA ALORS, DÉJÀ ÉCRIT À L'ÉCOLE !\n"
OLD = [("cp1252", "Windows-1252", TEXT + "Un cœur d'œuf « bœuf » – l’été… 12 €\n"), ("latin-1", "Windows-1252", TEXT), ("iso8859-15", "ISO 8859-15", TEXT + "Un cœur, un œuf, 12 €\n"),
       ("mac_roman", "Mac Roman", TEXT + "Un cœur d'œuf « bœuf » l’été\n"), ("cp850", "DOS (850)", TEXT), ("cp1252", "Windows-1252", "\"Prénom\";\"Prix\"\r\n\"Zoé\";\"12,50\"\r\n"),
       ("cp1252", "Windows-1252", "Vis;12,50 €\r\n"), ("cp1252", "Windows-1252", "I don’t think it’s ready. We’ll see – “maybe”\n"),
       ("cp1252", "Windows-1252", "Désignation;Prix\r\nVis à bois;12,50 €\r\nMètre;4 €\r\n" + "Clou;3 €\r\n" * 8), ("cp1252", "Windows-1252", "½ tasse, 10 €\n"),
       ("cp1252", "Windows-1252", "1\r\n00:00:01,000 --> 00:00:02,000\r\n- Où ça ?\r\n- Là-bas.\r\n"), ("cp1252", "Windows-1252", "Grüße aus Köln, schöne Straße. El niño comió piñas.\n")]


def old_texts(p):
    print("[files] older text files")
    files = [{"name": "f%d.txt" % i, "b": base64.b64encode(t.encode(e)).decode()} for i, (e, _, t) in enumerate(OLD)]
    utf = TEXT + "naïve ŝ 日本 🙂\n"
    cut = TEXT.encode() + b"\xc3"
    files += [{"name": "u.txt", "b": base64.b64encode(utf.encode()).decode()}, {"name": "bom.txt", "b": base64.b64encode(b"\xef\xbb\xbf" + TEXT.encode()).decode()},
              {"name": "cut.txt", "b": base64.b64encode(cut).decode()}]
    r = p.js("""(async () => { await startNewChat();
      await attachFiles(%s.map(f => new File([Uint8Array.from(atob(f.b), c => c.charCodeAt(0))], f.name, { type: "text/plain" })));
      const out = []; for (const a of state.pendingAtts) out.push([await getFileText(a.id), a.enc || "", a.src.files[0][2]]); return out; })()""" % json.dumps(files))
    for (enc, name, text), got in zip(OLD, r):
        check(got[0] == text and got[1] == name and got[2] == len(text.encode(enc)), "read " + enc, got)
    check(r[-3][0] == utf and r[-3][1] == "", "valid UTF-8 is UTF-8", r[-3])
    check(r[-2][0] == TEXT and r[-2][1] == "", "UTF-8 with a mark", r[-2])
    check(r[-1][0] == TEXT + "\ufffd" and "UTF-8" in r[-1][1], "a cut UTF-8 file stays UTF-8", r[-1])
    chips = p.js("Array.from(document.querySelectorAll('#pending-atts .att-sub'), x => x.textContent)")
    check("read as Windows-1252" in chips[0] and "read as DOS (850)" in chips[4] and "read as" not in chips[-3], "the page names the reading", chips)
    p.js("$('input').value = 'hello'; send()")
    p.wait("!isBusy()")
    b = p.js("Array.from(document.querySelectorAll('#log .file-badge'), x => x.textContent)")
    check("read as Windows-1252" in b[0], "and keeps it with the message", b)
    r = p.js("""(async () => { const f = new File([Uint8Array.from(atob("%s"), c => c.charCodeAt(0))], "a.txt"), z = new File([new Uint8Array([1,2,3,0,200,201])], "b.dat");
      openFolderLoader("attach"); await flLoad([{ file: f, path: "d/a.txt" }, { file: z, path: "d/b.dat" }], "d"); const x = state.fl.items.map(i => [i.path, i.text, i.enc || "", i.skip]);
      closeModal("fl-modal"); return x; })()""" % files[0]["b"])
    check(r[0][1] == OLD[0][2] and r[0][2] == "Windows-1252" and r[1][1] is None, "the folder loader too", r)


def paste(p):
    print("[paste] cells from Excel, pictures")
    r = p.js("""(async () => { await startNewChat(); const png = new File([new Uint8Array([137,80,78,71])], "image.png", { type: "image/png" });
      const go = (text, files) => { const d = new DataTransfer(); if (text) d.setData("text/plain", text); for (const f of files) d.items.add(f);
        const e = new ClipboardEvent("paste", { clipboardData: d, bubbles: true, cancelable: true }), crop = cropDialog; let seen = false;
        cropDialog = () => { seen = true; return Promise.resolve(null); }; $("input").dispatchEvent(e); cropDialog = crop; return [e.defaultPrevented, seen]; };
      return [go("a\\tb\\r\\n1,5\\t2\\r\\n", [png]), go("", [png]), go("https:" + "//example.org/a.png", [png]), go("plain", [])]; })()""")
    check(r[0] == [False, False], "cells: the browser pastes their text", r)
    check(r[1] == [True, True] and r[2] == [True, True], "a picture alone, or with its address, stays a picture", r)
    check(r[3] == [False, False], "text stays text", r)


def pictures(p):
    print("[pictures] seconds of encoding, the 17th picture")
    r = p.js("""(async () => { await startNewChat(); const cv = document.createElement("canvas"); cv.width = cv.height = 448;
      const blob = await new Promise(r => cv.toBlob(r)); const add = n => attachFiles(Array.from({ length: n }, (_, i) => new File([blob], "p" + (++window.np) + ".png", { type: "image/png" })));
      window.np = 0; window.addPics = add; await add(1); const sub = () => document.querySelector("#pending-atts .att-sub:nth-of-type(3)").textContent; const out = [sub()];
      learnVision({ engine: { vision_ms: 5100, vision_images: 1 } }, [{ w: 448, h: 448 }]); renderPendingAtts(); out.push(sub());
      learnVision({ engine: { vision_ms: 9e9, vision_images: 1 } }, [{ w: 448, h: 448 }, { w: 448, h: 448 }]); renderPendingAtts(); out.push(sub());
      await add(9); $("input").value = "a"; await send(); return out; })()""")
    check("272 image tokens" in r[0] and "about 2 s to encode" in r[0], "the time from the documents", r)
    check("about 5 s to encode" in r[1] and r[2] == r[1], "then the time of this PC, and not when a part of the pictures was held", r)
    note = "$('img-note').hidden ? '' : $('img-note').textContent"
    p.js("addPics(6)")
    check(p.js(note) == "", "16 pictures: no word", p.js(note))
    p.js("addPics(2)")
    n = p.js(note)
    check("makes 18" in n and "p1.png, p2.png." in n, "18: the two oldest are named before anything is sent", n)
    sent = p.js("""buildApiMessages(Object.assign({}, state.activeConv, { messages: state.activeConv.messages.concat({ role: "user", content: "b", attachments: state.pendingAtts }) }))
      .then(m => m[0].content.find(x => x.type === "text").text)""")
    check("[image p1.png omitted" in sent and "[image p2.png omitted" in sent and "p3.png" not in sent, "and those are the ones left out", sent)
    p.js("discardPending()")
    check(p.js(note) == "", "taken back: the line goes")


def drafts(p):
    print("[drafts] the unsent message of each chat")
    p.js("""(async () => { window.F = n => new File(["text of " + n], n, { type: "text/plain" }); window.box = () => [$("input").value, state.pendingAtts.map(a => a.name).join()];
      window.mk = async s => { await startNewChat(); $("input").value = s; await send(); return state.activeConvId; }; window.A = await mk("chat A"); window.B = await mk("chat B"); })()""")
    r = p.js("""(async () => { const out = []; $("input").value = "for B"; await attachFiles([F("b.txt")]); await openConversation(A); out.push(box()); $("input").value = "for A";
      await startNewChat(); out.push(box()); $("input").value = "new one"; await openConversation(B); out.push(box()); out.push(Array.from(document.querySelectorAll(".conv-state"), x => x.textContent).join());
      out.push(await getFileText(state.pendingAtts[0].id), holdsWork()); await openConversation(A); out.push(box()); await startNewChat(); out.push(box()); return out; })()""")
    check(r[0] == ["", ""] and r[1] == ["", ""], "nothing follows into another chat", r)
    check(r[2] == ["for B", "b.txt"] and r[4] == "text of b.txt" and r[6] == ["for A", ""] and r[7] == ["new one", ""], "each message comes back, with its file", r)
    check(r[3] == "Draft" and r[5] is True, "the list says Draft, and closing the page asks", r)
    r = p.js("""(async () => { const out = []; $("input").value = ""; await openConversation(B); await send(); out.push(box(), state.activeConv.messages.length); await openConversation(A); await openConversation(B); out.push(box());
      await startIncognito(); out.push(box()); $("input").value = "secret"; await startNewChat(); out.push(box(), JSON.stringify(Array.from(state.drafts)).includes("secret"));
      await openConversation(B); $("input").value = "gone"; await openConversation(A); await deleteConversation(B); out.push(state.drafts.size); $("input").value = ""; await startNewChat(); return out; })()""")
    check(r[0] == ["", ""] and r[1] == 4 and r[2] == ["", ""], "sent: no draft is left", r)
    check(r[3] == ["", ""] and r[4] == ["", ""] and r[5] is False, "an incognito text goes nowhere", r)
    check(r[6] == 0, "a deleted chat takes its draft along", r)


def settings(p):
    print("[settings] the settings of a chat come back with it")
    r = p.js("""(async () => { const set = (id, v) => { const e = $(id); if (e.type === "checkbox") e.checked = v; else e.value = v; e.dispatchEvent(new Event("change")); };
      window.now = () => { const s = samplerFromFields(); return [s.temperature, s.top_p, s.min_p, s.top_k, s.seed, s.max_tokens, s.max_reasoning_tokens, s.reasoning_effort].join(); };
      const out = [now()]; await startNewChat(); set("s-temp", 0); set("s-topk", 40); set("s-seed", 42); set("s-rbudget", 300); set("effort", "low"); $("input").value = "cold"; await send(); window.C = state.activeConvId; out.push(now());
      await startNewChat(); set("s-temp", 1.2); set("s-seedlock", false); set("s-rbudget", ""); set("effort", "max"); set("s-topk", 0); $("input").value = "warm"; await send(); window.W = state.activeConvId; out.push(now());
      await openConversation(C); out.push(now(), $("comp-status").textContent); set("s-maxt", 512); await until(() => !state.saving.size); await startNewChat(); out.push(now()); await openConversation(W); await openConversation(C); out.push(now());
      return out; })()""".replace("(async () => {", "(async () => { const until = async f => { while (!f()) await new Promise(r => setTimeout(r, 30)); };", 1))
    check(r[0] == "0.7,1,0.005,0,,,,high", "the first values", r)
    check(r[3] == r[1] == "0,1,0.005,40,42,,300,low" and "own settings" in r[4], "back, and the page says so", r)
    check(r[2] == "1.2,1,0.005,0,,,,max" and r[5] == "1.2,1,0.005,0,,512,,max", "a new chat has the settings chosen last, not those of the old chat", r)
    check(r[6] == "0,1,0.005,40,42,512,300,low", "a change in an old chat is kept with it", r)
    r = p.js("""(async () => { const last = () => fetch("/mock/last").then(r => r.json()), out = [requestBody([], samplerFromFields()).max_tokens];
      const own = localStorage.getItem("cs_maxt"), set = v => { $("s-maxt").value = v; $("s-maxt").dispatchEvent(new Event("change")); };
      set(""); await startNewChat(); out.push($("s-maxt").placeholder); $("input").value = "no limit"; await send(); const n = (await last()).max_tokens; out.push(n < state.ctx - 4096 && n > state.ctx - 8192, state.activeConv.settings.max_tokens);
      const c = await storeCreateConversation({ title: "v140", messages: [{ id: "n1", role: "user", content: "x" }], file_ids: [], settings: { max_tokens: 2048 } }); await openConversation(c.id); out.push($("s-maxt").value);
      set("2048"); await until(() => !state.saving.size); await openConversation(C); await openConversation(c.id); out.push($("s-maxt").value);
      localStorage.removeItem("nc.maxt.own"); localStorage.setItem("cs_maxt", "2048"); loadSamplerPrefs(); out.push($("s-maxt").value); localStorage.setItem("cs_maxt", "2048"); loadSamplerPrefs(); out.push($("s-maxt").value);
      localStorage.setItem("cs_maxt", own); await startNewChat(); return out; })()""".replace("(async () => {", "(async () => { const until = async f => { while (!f()) await new Promise(r => setTimeout(r, 30)); };", 1))
    check(r == [512, "no limit", True, None, "", "2048", "", "2048"], "no limit of one's own: the answer gets the room there is, but for 4,096 tokens; the 2048 of older versions was no choice", r)
    r = p.js("""(async () => { const was = [state.api12, state.presets], old = { id: "p1", name: "v140", temperature: 0.7, top_p: 1, min_p: 0.005, top_k: 0, seed: null, reasoning_effort: "high", max_tokens: 2048 };
      const own = localStorage.getItem("cs_maxt"), keep = localStorage.getItem("nc.presets"); await startNewChat(); state.api12 = false; localStorage.setItem("nc.presets", JSON.stringify([old, Object.assign({}, old, { id: "p2", own_limit: true })])); await loadPresets();
      const out = []; for (const q of state.presets) { applyPreset(q); out.push(samplerFromFields().max_tokens, cmpSamplerFor(q.id).s.max_tokens); }
      if (keep === null) localStorage.removeItem("nc.presets"); else localStorage.setItem("nc.presets", keep); [state.api12, state.presets] = was; $("s-maxt").value = own; $("s-temp").value = 1.2; $("effort").value = "max"; saveSamplerPrefs(); await startNewChat(); return out; })()""")
    check(r == [None, None, 2048, 2048], "a preset of 1.4.0 brings no limit back, one with a chosen limit does", r)
    r = p.js("""(async () => { const c = document.createElement("canvas"); c.width = 2000; c.height = 40; const x = c.getContext("2d", { willReadFrequently: true }); x.fillStyle = "#000"; x.fillRect(900, 10, 200, 20);
      const b = await new Promise(r => c.toBlob(r, "image/webp")), s = await shrinkImage(new File([b], "logo", { type: b.type })), bm = await createImageBitmap(s.blob);
      c.width = bm.width; c.height = bm.height; x.drawImage(bm, 0, 0); const at = q => x.getImageData(Math.round(bm.width * q), 15, 1, 1).data[0]; return [b.type, s.mime, at(0.1) > 240, at(0.5) < 20]; })()""")
    check(r == ["image/webp", "image/jpeg", True, True], "a large transparent WebP picture gets a white ground", r)
    r = p.js("""(async () => { const key = $("s-key").value, on = state.toolsOn, ls = JSON.stringify(Object.entries(localStorage).filter(x => !/^nc.rates/.test(x[0])).sort());
      const c = await storeCreateConversation({ title: "from a file", messages: [{ id: "n1", role: "user", content: "x" }], file_ids: [], settings: { temperature: 99, top_p: "0.2", seed: -1, effort: "root", toolsOn: true, tools: true, key: "k",
        cs_key: "k", api_key: "k", approvals: { fs_write: "always" }, access: { opened: ["tools"] } } });
      await openConversation(c.id); return [now(), $("s-key").value === key, state.toolsOn === on, JSON.stringify(Object.entries(localStorage).filter(x => !/^nc.rates/.test(x[0])).sort()) === ls, state.access]; })()""")
    check(r == ["1.2,1,0.005,0,,512,,max", True, True, True, None], "a chat from a file brings back no key, no permission and no wild value", r)
    r = p.js("""(async () => { await openConversation(C); $("input").value = "again"; send(); await openConversation(W); while (isBusy()) await new Promise(r => setTimeout(r, 30));
      const c = await storeGetConversation(C), a = c.messages[c.messages.length - 1]; return [a.recipe.temperature, a.recipe.seed, c.settings.temperature]; })()""")
    check(r == [0, 42, 0], "sent, then another chat opened at once: the settings of the chat it was sent from", r)


# what the tests below share: the roles of the last request, as the engine would get them
HELP = """window.sleep = ms => new Promise(r => setTimeout(r, ms)); window.until = async (f, ms) => { for (let k = 0; k < (ms || 20000) / 20; k++) { if (f()) return true; await sleep(20); } return false; };
  window.idle = async () => { await until(() => !isBusy() && !state.saving.size && !state.queued); while ((await (await fetch("/health")).json()).busy) await sleep(30); }; window.ask = async x => { $("input").value = x; await send(); await idle(); };
  window.roles = () => state.activeConv.messages.map(m => m.role[0] + (m.tool_calls ? "c" : "")).join(" "); window.note = () => { const n = document.querySelector("#log .turn-note"); return n ? n.textContent : ""; };
  window.last = () => state.activeConv.messages[state.activeConv.messages.length - 1]; window.sent = async () => (await (await fetch("/mock/last")).json()).messages; window.drop = async i => { await deleteNode(state.activeConv.messages[i]); await idle(); };"""


def broken(p):
    print("[order] stopped tool calls, deleted questions, imports: the chat goes on")
    p.js(HELP)
    r = p.js("""(async () => { const out = []; state.toolsOn = true; const slow = toolCall; await startNewChat();
      toolCall = async (c, v, ctl) => { await sleep(300); if (ctl.signal.aborted) return { aborted: true }; return slow(c, v, ctl); };
      $("input").value = "!tool one"; send(); await until(() => roles() === "u ac"); await sleep(50); stopAnswer(); await idle(); out.push(roles(), last().note || ""); await ask("go on"); out.push(roles(), note(), last().content.slice(0, 20));
      await startNewChat(); $("input").value = "!tool two"; send(); await until(() => roles() === "u ac t"); stopAnswer(); await idle(); out.push(roles()); await ask("go on"); out.push(roles(), note()); await ask("and on"); out.push(note());
      toolCall = slow; await startNewChat(); await ask("!tool three"); out.push(roles()); const js = JSON.stringify(state.activeConv); await drop(1); await ask("after the call was deleted"); out.push(note());
      state.toolsOn = false; await importFile(new File([js], "x.json")); out.push(roles()); await ask("imported"); out.push(note(), roles());
      return out; })()""")
    check(r[0] == "u ac" and "Stopped during the tool calls" in r[1], "a stopped call says so", r)
    check(r[2] == "u ac u a" and r[3] == "" and r[4].startswith("You said: *go on"), "and the next message is answered", r)
    check(r[5] == "u ac t" and r[6] == "u ac t u a" and r[7] == r[8] == "", "stopped after the result: the same", r)
    check(r[9] == "u ac t a" and r[10] == "", "the call deleted, its result left: the same", r)
    check(r[11] == "u ac t a" and r[12] == "" and r[13] == "u ac t a u a", "an import keeps the tools and goes on", r)
    r = p.js("""(async () => { const out = []; await startNewChat(); await ask("one"); await ask("two"); await drop(2); out.push(roles()); await ask("three"); out.push(note(), (await sent()).map(m => m.role[0]).join(""));
      await drop(0); await ask("four"); out.push(roles(), note()); await startNewChat(); await ask("plain"); await ask("chat"); out.push(JSON.stringify((await sent()).map(m => m.content)).includes("deleted"));
      const c = state.activeConv; c.messages[1].content = ""; c.messages[1].reasoning = "only thoughts"; await ask("more"); openCompact(); await compactDropReasoning(); out.push(state.activeConv.messages[1].reasoning); await ask("compacted"); out.push(note()); return out; })()""")
    check(r[0] == "u a a" and r[1] == "" and r[2] == "uauau", "a deleted question: the chat goes on", r)
    check(r[3] == "a a u a u a" and r[4] == "", "also when it was the first one", r)
    check(r[5] is False, "nothing is added to a chat in order", r)
    check(r[6] == "only thoughts" and r[7] == "", "compact: an answer that is only reasoning keeps it", r)
    # the limit of the rounds, a comparison, and a call after "Stop thinking"
    r = p.js("""(async () => { const out = []; state.toolsOn = true; await startNewChat(); state.cmpArm = { a: { s: samplerFromFields(), label: "One" }, b: { s: samplerFromFields(), label: "Two" } }; await ask("!tool compared");
      out.push(state.activeConv.nodes.filter(n => /not run in a comparison/.test(n.note || "")).length); await ask("then"); out.push(note());
      await startNewChat(); $("input").value = "!deep read my todo"; send(); await until(() => state.gen && state.gen.thinking && state.gen.nTok > 3); await sleep(700); await earlyStopThinking(); await idle(); out.push(roles(), last().content.slice(0, 17), state.activeConv.messages[1].finish, last().recipe.max_reasoning_tokens);
      state.toolsOn = false; return out; })()""")
    check(r[0] == 2 and r[1] == "", "compare: the calls are not run, and the page says so", r)
    check(r[2] == "u ac t a" and r[3] == "The tool returned" and r[4] == "tool_calls" and r[5] == 512 - 128, "a call made after Stop thinking is run, and the next answer may think again (up to the room its limit keeps for the answer)", r)


def mouse(p, what, x, y, n=1):
    p.cmd("Input.dispatchMouseEvent", type=what, x=x, y=y, button="left", buttons=0 if what == "mouseReleased" else 1, clickCount=n)


def shared(p):
    print("[shared] projects and prompts changed in two tabs, uploads into a project")
    p.js("""(() => { window.asked = []; window.answer = true; window.wasConfirm = window.confirm; window.confirm = m => { asked.push(m); return answer; };
      window.put = (path, b) => apiReq("PUT", path, b); window.proj = async () => apiReq("GET", "/api/projects/" + P.id); })()""")
    r = p.js("""(async () => { const out = []; window.P = await storeCreateProject({ name: "Shared", description: "", system_prompt: "old instructions", color: COLORS[0], file_ids: [] }); state.projects = await storeListProjects(); const path = "/api/projects/" + P.id;
      await put(path, { system_prompt: "new instructions" }); await openProjectModal(findProject(P.id)); out.push($("pm-sys").value);
      const f = await storeUploadBrowserFile(new File(["x"], "added.txt"), undefined, true); await put(path, { system_prompt: "newer", file_ids: [f.id] }); $("pm-desc").value = "only this"; await saveProjectModal();
      let q = await proj(); out.push(q.system_prompt, q.file_ids.length, q.description, asked.length, (await storeListFiles()).some(x => x.id === f.id), $("proj-modal").classList.contains("show"));
      await openProjectModal(P); await put(path, { system_prompt: "theirs" }); $("pm-sys").value = "mine"; answer = false; await saveProjectModal(); out.push((await proj()).system_prompt, $("pm-sys").value, asked.length, $("proj-modal").classList.contains("show"));
      answer = true; await saveProjectModal(); out.push((await proj()).system_prompt); await put(path, { system_prompt: "from there" }); await refreshShared(); out.push(findProject(P.id).system_prompt); return out; })()""")
    check(r[0] == "new instructions", "the dialog shows the project as it is now", r)
    check(r[1:7] == ["newer", 1, "only this", 0, True, False], "only what was changed here is saved; the file that was added elsewhere stays", r)
    check(r[7:11] == ["theirs", "mine", 1, True], "the same text changed twice: asked, and nothing is saved without a yes", r)
    check(r[11] == "mine" and r[12] == "from there", "replaced after a yes; read again when the window gets the focus", r)
    r = p.js("""(async () => { const out = [], real = storeUploadBrowserFile, Q = await storeCreateProject({ name: "Other", file_ids: [] }), choose = n => { const d = new DataTransfer(); d.items.add(new File(["private"], n)); $("pm-file-picker").files = d.files; $("pm-file-picker").dispatchEvent(new Event("change")); };
      storeUploadBrowserFile = async (...a) => { const m = await real(...a); await sleep(400); return m; }; await openProjectModal(P); choose("late.txt"); await sleep(50); out.push($("pm-save").disabled, $("pm-save").textContent); closeProjectModal(); await openProjectModal(Q); out.push($("pm-save").disabled);
      await sleep(600); out.push(state.editingProjFiles.length, (await storeListFiles()).some(f => f.name === "late.txt")); choose("right.txt"); await until(() => state.editingProjFiles.length === 1); await until(() => !$("pm-save").disabled); await saveProjectModal(); out.push((await apiReq("GET", "/api/projects/" + Q.id)).file_ids.length);
      storeUploadBrowserFile = real; return out; })()""")
    check(r == [True, "Uploading...", False, 0, False, 1], "a file that is ready late does not come into another project, and Save waits for it", r)
    r = p.js("""(async () => { const out = [], add = async (n, c, t) => { await openLibrary(""); $("lp-name").value = n; $("lp-cmd").value = c; $("lp-text").value = t; await libSave(); return $("lp-err").textContent; }; asked.length = 0;
      out.push(await add("\u603b\u7ed3", "", "a"), await add("\u7ffb\u8bd1", "", "b"), await add("R\u00e9sum\u00e9", "", "Pour {{pr\u00e9nom}} : {{\u00e9l\u00e8ve}}")); const x = state.prompts.find(q => q.name[0] === "R"); out.push(x.command, promptVars(x.text).join());
      $("input").value = "/r\u00e9s"; slashUpdate(); out.push(state.slash && state.slash.items.some(i => i.cmd === "resume")); $("input").value = ""; slashClose();
      libEdit(x.id); await put("/api/prompts/" + x.id, { text: "theirs" }); $("lp-name").value = "Bilan"; await libSave(); let q = await apiReq("GET", "/api/prompts/" + x.id); out.push(q.name, q.text, asked.length);
      libEdit(x.id); await put("/api/prompts/" + x.id, { text: "again" }); $("lp-text").value = "mine"; answer = false; await libSave(); out.push((await apiReq("GET", "/api/prompts/" + x.id)).text, $("lib-editor").hidden, asked.length); answer = true; $("lib-editor").hidden = true; closeModal("lib-modal"); return out; })()""")
    check(r[0:3] == ["", "", ""] and r[3] == "resume", "names without Latin letters, and with accents", r)
    check(r[4] == "prénom,élève" and r[5] is True, "variables and commands with accents", r)
    check(r[6:9] == ["Bilan", "theirs", 0] and r[9:12] == ["again", False, 1], "a prompt changed elsewhere is not overwritten either", r)
    p.js("window.confirm = wasConfirm; void 0")
    p.log[:] = [x for x in p.log if " 409 " not in x]          # the refusals above


def by_hand(p):
    print("[hand] a selection that ends outside a dialog, a click on Copy while the answer is written, dropped text, typed text")
    box = "(() => { const b = $('%s').getBoundingClientRect(); return [b.left + 20, b.top + 15]; })()"
    p.js("(async () => { await openLibrary(''); $('lp-name').value = 'Long'; $('lp-text').value = 'a long prompt that was not saved'; })()")
    x, y = p.js(box % "lp-text")
    mouse(p, "mousePressed", x, y); mouse(p, "mouseMoved", 200, y); mouse(p, "mouseMoved", 4, 300); mouse(p, "mouseReleased", 4, 300)
    check(p.js("$('lib-modal').classList.contains('show')"), "let go outside: the dialog stays")
    mouse(p, "mousePressed", 4, 300); mouse(p, "mouseReleased", 4, 300)
    r = p.js("(async () => { const shut = !$('lib-modal').classList.contains('show'); await openLibrary(); const t = [$('lib-editor').hidden, $('lp-text').value]; $('lib-editor').hidden = true; closeModal('lib-modal'); return [shut, ...t]; })()")
    check(r == [True, False, "a long prompt that was not saved"], "a click outside closes it, and the text is still there", r)
    p.js("(async () => { window.copied = []; window.realClip = clipWrite; clipWrite = t => { copied.push(t); return Promise.resolve(); }; await startNewChat(); $('input').value = '!coded'; send(); await until(() => document.querySelector('#log .md p + .code-blk + p')); })()")
    p.js("(() => { const s = document.querySelector('#log .code-blk pre'); s.scrollLeft = 100; getSelection().selectAllChildren(document.querySelector('#log .md p')); $('log').querySelector('details.reason').open = true; openKeys(); closeModal('keys-modal'); })()")
    p.js("sleep(300)")
    x, y = p.js("(() => { const h = document.querySelector('#log .code-head button').getBoundingClientRect(); return [h.left + 5, h.top + 5]; })()")
    kept = p.js("[document.querySelector('#log .code-blk pre').scrollLeft, String(getSelection())]")
    mouse(p, "mousePressed", x, y)
    p.js("sleep(150)")
    mouse(p, "mouseReleased", x, y)
    r = p.js("(async () => { const out = [copied.length, isBusy()]; openKeys(); await idle(); out.push(document.activeElement.id, $('log').querySelector('details.reason').open); closeModal('keys-modal'); clipWrite = realClip; return out; })()")
    check(kept == [100, "First words."], "a scrolled block keeps its place, a selection stays", kept)
    check(r[0] == 1 and r[1] is True, "Copy works while the answer goes on", r)
    check(r[2] == "keys-close" and r[3] is True, "the end of an answer takes no focus from a dialog, and an opened thought stays open", r)
    r = p.js("""(() => { const drop = (where, file) => { const d = new DataTransfer(); if (file) d.items.add(new File(["x"], "x.txt")); else d.setData("text/plain", "dragged"); const e = new DragEvent("drop", { dataTransfer: d, bubbles: true, cancelable: true }), was = attachFiles; let got = 0; attachFiles = () => { got++; };
      where.dispatchEvent(e); attachFiles = was; return [e.defaultPrevented, got]; }; return [drop($("input")), drop($("log")), drop($("input"), true)]; })()""")
    check(r == [[False, 0], [True, 0], [True, 1]], "text goes into the field, a file is attached", r)
    r = p.js("""(async () => { const leaves = () => !window.dispatchEvent(new Event("beforeunload", { cancelable: true })), out = [leaves()]; $("input").value = "long message"; out.push(leaves()); $("s-lang").value = "fr"; $("s-lang").onchange(); await sleep(200); out.push($("input").value, $("comp-status").textContent); $("s-lang").value = "auto"; localStorage.removeItem("nc.lang");
      $("input").value = ""; await attachFiles([new File(["x"], "x.txt")]); out.push(leaves()); discardPending(); return out; })()""")
    check(r[0] is False and r[1] is True and r[4] is True, "closing the page asks when the message field or its attachments are not empty", r)
    check(r[2] == "long message" and "when the page is reloaded" in r[3], "another language does not cost the message", r)


def views(p):
    print("[views] the keyboard, the library, a new project, the first screen and the settings while something else goes on")
    r = p.js("""(async () => { const out = [], begin = async () => { $("input").value = "!coded"; send(); await until(() => state.gen && state.gen.nTok > 1); }; await startNewChat(); await begin();
      insertComposer("a saved text"); out.push($("btn-send").style.display); $("btn-settings").focus(); await idle(); out.push(document.activeElement.id); $("input").value = "";
      await begin(); await openLib(); $("btn-new-proj").focus(); await idle(); out.push(document.activeElement.id); libShow(false); document.activeElement.blur(); await begin(); await idle(); out.push(document.activeElement.id); return out; })()""")
    check(r[0] == "", "a saved text put in while an answer is written has its Send button", r)
    check(r[1:] == ["btn-settings", "btn-new-proj", "input"], "the end of an answer takes the keyboard from no button, only from nowhere", r)
    r = p.js("""(async () => { const out = [], start = () => $("log").textContent; await openLib(); await openProjectModal(null); $("pm-name").value = "Garden"; $("pm-sys").value = "Speak of plants."; await saveProjectModal();
      const c = state.activeConv, id = state.activeProjectId; out.push(view(), c.nodes.length, c.project_id === id, $("pb-title").textContent); await openProjectModal(findProject(id)); $("pm-name").value = "Kitchen"; await saveProjectModal(); out.push(start().includes("Kitchen"));
      await openProjectModal(findProject(id)); await $("pm-delete").onclick(); out.push(start().includes("Kitchen"), state.activeProjectId); return out; })()""")
    check(r[:4] == ["", 0, True, "Garden"], "a new project opens a new chat in it", r)
    check(r[4:] == [True, False, ""], "the first screen follows a changed and a deleted project", r)
    r = p.js("""(async () => { const out = []; await ask("Holiday plans"); const id = state.activeConv.id; await startNewChat(); out.push($("log").textContent.includes("Holiday plans")); await deleteConversation(id); out.push($("log").textContent.includes("Holiday plans"));
      $("b-add").click(); $("add-sys").click(); $("s-sys").value = "Answer in verse."; $("s-sys").onchange(); closeModal("cv-modal"); out.push($("log").textContent.includes("Answer in verse.")); await ask("first"); out.push((await sent())[0].content);
      openCompact(); $("cp-text").value = "what was said"; state.cp.conv = state.activeConv; await compactStartSummary(); out.push($("log").textContent.includes("what was said"), $("h-title").hidden); return out; })()""")
    check(r[:2] == [True, False], "the first screen forgets a deleted chat", r)
    check(r[2] is True and "Answer in verse." in str(r[3]), "instructions before the first message", r)
    check(r[4:] == [True, False], "a chat made from a summary shows it, and has its menu", r)
    r = p.js("""(async () => { const out = [], shut = () => Array.from($("log").querySelectorAll(".msg-foot button")).some(b => b.disabled); await startNewChat(); await ask("one"); state.ready = false; renderChat(); out.push(shut()); await pollHealth(); out.push(shut());
      const m = [{ id: "n_1", role: "user", content: "look", parent: null }, { id: "n_2", role: "assistant", content: "", parent: "n_1", tool_calls: [{ id: "c1", type: "function", function: { name: "web_fetch", arguments: "{}" } }] }];
      const c = await storeCreateConversation(Object.assign(blankConv(), { title: "Look", messages: m, nodes: m, active_leaf: "n_2" })); await openConversation(c.id); out.push(note(), $("log").querySelector(".step") === null); $("log").querySelector(".turn-note button").click(); await sleep(50); await idle();
      out.push(note(), last().content.length > 0); return out; })()""")
    check(r[:2] == [True, False], "the buttons of the answers work when the model is ready", r)
    check("has no result" in r[2] and r[3] is True and r[4] == "" and r[5] is True, "a page closed at the question of a tool: said, with a button", r)
    r = p.js("""(async () => { const out = [], real = window.fetch, was = $("btn-books").hidden, b = { id: "b1", title: "Tide", position: 0, bytes: 100, chapters: [], chapters_read: 0, chapter_count: 1 };
      window.fetch = async (u, o) => String(u).startsWith("/api/books") ? (o && o.method === "PUT" && (b.position = 50), new Response(JSON.stringify(u === "/api/books" ? { data: [b] } : b))) : real(u, o);
      $("btn-books").hidden = false; const row = () => $("lv-books-list").textContent; await openLib(); await until(() => row().includes("Tide")); const before = row(); await openPosition("b1"); await savePosition(); await until(() => row() !== before); out.push(row() !== before);
      window.fetch = real; $("btn-books").hidden = was; libShow(false); return out; })()""")
    check(r == [True], "the library shows a new reading position at once", r)
    n = len(p.dialogs)
    r = p.js("""(async () => { const out = [], drop = () => { const d = new DataTransfer(); d.items.add(new File(["x"], "x.txt")); $("main").dispatchEvent(new DragEvent("drop", { dataTransfer: d, bubbles: true, cancelable: true })); };
      for (const v of ["set", "runs"]) { viewShow(v); drop(); await sleep(100); out.push(state.pendingAtts.length); } viewShow(""); toolsDirty(true); out.push(holdsWork()); toolsDirty(false); out.push(holdsWork());
      await startIncognito(); const c = state.activeConv; await newChatOnSession({ name: "gone" }); out.push(state.activeConv === c); dropped.add(c); await startNewChat(); return out; })()""")
    check(r[:2] == [0, 0] and all("Nothing was attached" in x for x in p.dialogs[n:n + 2]), "a file dropped where no chat is seen is refused, with a sentence", (r, p.dialogs[n:]))
    check(r[2:4] == [True, False], "changed tool settings are work that a closed page would lose", r)
    check(r[4] is True and "could not be read" in p.dialogs[-1], "a document that cannot be read leaves the open chat alone", (r, p.dialogs[n:]))
    p.log[:] = [x for x in p.log if "/api/sessions/gone" not in x]


def rounds(p):
    print("[rounds] results saved one by one, what is known of a call, the view, the end of the context")
    r = p.js("""(async () => { const out = [], stored = async () => (await apiReq("GET", "/api/conversations/" + state.activeConv.id)).messages.map(m => m.role[0]).join(""), tools = async () => (await sent()).filter(m => m.role === "tool").map(m => m.content); state.toolsOn = true;
      await startNewChat(); $("input").value = "!tool !web"; send(); await until(() => state.aprResolve); await until(() => !state.saving.size); out.push(await stored()); stopAnswer(); await idle(); await ask("go on"); out.push((await tools())[1]);
      const slow = toolCall; toolCall = (c, v, ctl) => c.function.name === "web_fetch" ? new Promise(r => ctl.signal.addEventListener("abort", () => r({ aborted: true }))) : slow(c, v, ctl);
      await startNewChat(); $("input").value = "!tool !web"; send(); await until(() => roles() === "u ac t"); await sleep(100); stopAnswer(); await idle(); await ask("go on"); out.push((await tools())[1]); toolCall = slow; return out; })()""")
    check(r[0] == "uat", "a result is saved before the next call asks", r)
    check(r[1] == "This call was not run." and r[2].startswith("No result was recorded"), "the prompt says only what is known of a stopped call", r)
    r = p.js("""(async () => { const out = [], slow = toolCall, l = $("log"); toolCall = async (...a) => { await sleep(250); return slow(...a); }; await startNewChat(); await ask("!rich"); await ask("!rich"); const yes = setInterval(() => { if (state.aprResolve) state.aprResolve("allow_once"); }, 50);
      for (const freeze of [false, true]) { $("input").value = "!tool x"; send(); await until(() => state.ctl && last().role === "assistant" && hasCalls(last())); setFreeze(freeze); l.scrollTop = 100; await idle(); out.push(l.scrollTop, l.scrollHeight > 1500); } clearInterval(yes); setFreeze(false); toolCall = slow; state.toolsOn = false; out.push(isBusy()); return out; })()""")
    check(r == [100, True, 100, True, False], "a reader further up stays there through the rounds of tools", r)
    r = p.js("""(async () => { await startNewChat(); await ask("!full"); const w = Array.from(document.querySelectorAll("#log .msg-wrap.assistant")).pop(), out = [last().finish, last().note, !!w.querySelector(".cont")]; LANG = "fr"; out.push(tNote(last().note)); LANG = "en"; await ask("!length " + "word ".repeat(12)); out.push(!!document.querySelector("#log .cont")); return out; })()""")
    check(r[0] == "length" and "fills the context" in r[1] and r[2] is False and r[4] is True, "the end of the context is not the length limit: no Continue", r)
    check(r[3].startswith("La conversation remplit") and "Utilisez Compacter" in r[3], "in French too", r)


def held(p):
    print("[held] a stored file that another program holds, an export with branches")
    r = p.js("""(async () => { const out = [], real = window.fetch; await startNewChat(); await attachFiles([new File(["the number is 4711"], "notes.txt")]); await ask("read"); const id = state.activeConv.messages[0].attachments[0].id; let left = 99, code = 503;
      window.fetch = async (u, o) => String(u) === "/api/files/" + id && left-- > 0 ? new Response(JSON.stringify({ error: { message: "held", code: "x" } }), { status: code }) : real(u, o);
      const before = JSON.stringify(await sent()); state.fileTextCache.clear(); await ask("held file"); out.push(note(), JSON.stringify(await sent()) === before); left = 2; await regenerateLast(); await idle(); out.push(JSON.stringify(await sent()).includes("4711"));
      left = 99; code = 404; state.fileTextCache.clear(); await ask("gone file"); out.push(JSON.stringify(await sent()).includes("is no longer available")); window.fetch = real; return out; })()""")
    check("notes.txt" in r[0] and "nothing was sent" in r[0] and "Retry" in r[0] and r[1] is True, "a held file stops the request, with a reason", r)
    check(r[2] is True and r[3] is True, "it is tried again for a moment; only a file that is not there is gone", r)
    r = p.js("""(async () => { await startNewChat(); await ask("one"); await submitEdit(state.activeConv.messages[0], "one, edited"); await idle(); await ask("two"); await regenerateLast(); await idle(); const c = state.activeConv; c.messages[0].retrieval = { index: "docs", context: "<sources>x</sources>", results: [] };
      const js = JSON.stringify(Object.assign({}, c, { session: "not-here", project_id: "proj_gone" })); await importFile(new File([js], "x.json")); const d = state.activeConv, shape = x => x.nodes.map(n => [n.role, n.content, n.parent ? x.nodes.findIndex(y => y.id === n.parent) : -1]);
      return [d !== c && JSON.stringify(shape(d)) === JSON.stringify(shape(c)), d.messages.map(m => m.content).join("|") === c.messages.map(m => m.content).join("|"), d.nodes.length, d.messages[0].retrieval && d.messages[0].retrieval.context, d.session || ""]; })()""")
    check(r == [True, True, 7, "<sources>x</sources>", ""], "an exported chat comes back with its branches and sources", r)
    check("not-here" in p.dialogs[-1] and "project" in p.dialogs[-1], "and the page says what it had to leave out", p.dialogs[-1:])
    p.log[:] = [x for x in p.log if "/api/sessions/not-here" not in x]


def early(p):
    print("[early] the page is slow to start, the newest chat cannot be read")
    for busy in (False, True):
        i = p.cmd("Page.addScriptToEvaluateOnNewDocument", source=EARLY.replace("%BUSY%", str(busy).lower()))["identifier"]
        p.open()
        r = p.js("(async () => { for (let k = 0; k < 100 && !state.pendingAtts.length; k++) await new Promise(r => setTimeout(r, 50)); return [!!state.activeConv, state.activeConv && !!state.activeConv.id, $('input').value, state.pendingAtts.map(a => a.name).join(), $('log').textContent.length > 0]; })()")
        check(r == [True, not busy, "typed early", "early.txt", True], "typed and attached before the page was ready" + (", the chat is held" if busy else ""), r)
        p.js("discardPending(); $('input').value = ''")
        p.cmd("Page.removeScriptToEvaluateOnNewDocument", identifier=i)
    check(any("could not load" in d.lower() for d in p.dialogs), "said", p.dialogs[-2:])
    p.log[:] = [x for x in p.log if " 503 " not in x]
    p.open()
    p.js(HELP)
    p.js("(async () => { await startNewChat(); await ask('!coded'); })()")
    p.cmd("Emulation.setEmulatedMedia", media="print")
    r = p.js("(() => { const s = document.querySelector('#log .code-blk pre'), v = e => getComputedStyle(e).display; return [s.scrollWidth <= s.clientWidth + 1, v($('set-view')), v(document.querySelector('#log .code-head button')), Math.abs(document.body.getBoundingClientRect().bottom - document.querySelector('#log').lastElementChild.getBoundingClientRect().bottom) < 1]; })()")
    p.cmd("Emulation.setEmulatedMedia", media="")
    check(r == [True, "none", "none", True], "on paper: no line is cut, no buttons, no edge of the closed settings, no room after the last message (it can make an empty page)", r)


def crossed(p):
    print("[crossed] what comes late stays with its chat")
    r = p.js("""(async () => { const out = [], real = window.fetch, gone = []; window.confirm = () => true; await startNewChat(); await ask("chat A"); const A = state.activeConv; await startNewChat(); await ask("chat B"); const B = state.activeConv;
      window.fetch = async (u, o) => { if (u !== "/api/privacy/forget") return real(u, o); const q = JSON.parse(o.body); if (q.delete) { gone.push(q.conversation); return new Response(JSON.stringify({ deleted: [], failed: [], left: [] })); }
        await sleep(q.conversation === A.id ? 500 : 60); return new Response(JSON.stringify({ items: [{ kind: "conversation", key: "conv:" + q.conversation, label: q.conversation === A.id ? "chat A" : "chat B" }], stays: [] })); };
      const was = state.features.privacy; state.features.privacy = true; openForget(A.id, "chat A"); $("fg-close").click(); openForget(B.id, "chat B"); await until(() => $("fg-items").textContent.includes("chat B")); await sleep(800); out.push($("fg-name").textContent, $("fg-items").textContent); $("fg-go").click(); await until(() => gone.length && $("fg-go").hidden); await sleep(300);
      out.push(gone.join() === B.id); closeModal("fg-modal"); state.features.privacy = was; window.fetch = real; await idle();
      await openConversation(A.id); openCompact(); compactSummarise(); await until(() => state.ctl && $("cp-text").value.length > 3); $("cp-sum").focus(); document.activeElement.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true })); await idle();
      out.push($("cmpct-modal").classList.contains("show"), $("cp-status").textContent, $("cp-start").hidden); compactSummarise(); await until(() => state.ctl && $("cp-text").value.length > 3); $("cp-close").click(); await startNewChat(); await ask("chat C"); openCompact(); await sleep(300);
      out.push($("cp-start").hidden, $("cp-text").value, isBusy()); closeCompact(); return out; })()""")
    check(r[0] == "chat B" and "chat A" not in r[1] and "chat B" in r[1] and r[2] is True, "forget: only the chat that the dialog names", r)
    check(r[3] is True and r[4] == "Stopped." and r[5] is False, "Esc stops the summary, and the text so far can be used", r)
    check(r[6] is True and r[7] == "" and r[8] is False, "closed: stopped, and nothing of it in the dialog of another chat", r)
    r = p.js("""(async () => { const out = [], wait = storeUploadBrowserFile; storeUploadBrowserFile = async (...a) => { await sleep(250); return wait(...a); }; const F = n => new File(["text of " + n], n, { type: "text/plain" });
      await startNewChat(); await ask("home"); const H = state.activeConv; $("input").value = "with the file"; let job = attachFiles([F("one.txt")]); await sleep(50); await send(); out.push(roles(), $("input").value, $("comp-status").textContent); await job; await send(); await idle();
      out.push(H.messages[2].attachments.length); job = attachFiles([F("two.txt")]); await sleep(50); await startNewChat(); await job; out.push(state.pendingAtts.length); await startNewChat(); job = attachFiles([F("three.txt")]); await sleep(50); await startIncognito(); await job; out.push(state.pendingAtts.length);
      await openConversation(H.id); out.push(state.pendingAtts.map(a => a.name).join()); discardPending();
      const cv = document.createElement("canvas"); cv.width = cv.height = 1200; const blob = await new Promise(r => cv.toBlob(r)); await attachFiles([new File([blob], "p.png", { type: "image/png" })]); const a = state.pendingAtts[0]; job = reprocessImage(a, a._src, 512);
      $("input").value = "look"; await send(); out.push(roles()); await job; await send(); await idle(); const id = H.messages[4] && H.messages[4].attachments[0].id; out.push(id === last().id ? "" : (await fetch("/api/files/" + state.activeConv.messages[4].attachments[0].id)).status, state.activeConv.messages[4].attachments[0].w); storeUploadBrowserFile = wait; return out; })()""")
    check(r[0] == "u a" and r[1] == "with the file" and "not ready yet" in r[2] and r[3] == 1, "a message waits for its attachment", r)
    check(r[4] == 0 and r[5] == 0 and r[6] == "two.txt", "a file that is ready late is in the chat it was chosen for, never in an incognito one", r)
    check(r[7] == "u a u a" and r[8] == 200 and r[9] == 512, "a picture made smaller: the one that was sent is there", r)
    r = p.js("""(async () => { const out = []; await plainFetch("/api/retrieval/indexes", { method: "POST", headers: Object.assign(authHeaders(true), { "X-NC-Token": ncToken }), body: JSON.stringify({ name: "docs", folder: "notes" }) }); await sleep(3200);
      state.retrUse = "docs"; await startNewChat(); await ask("about x"); await submitEdit(state.activeConv.messages[0], "about y"); await idle(); out.push(!!state.activeConv.messages[0].retrieval, (await sent())[0].content.includes("Mock passage 1 about: about y")); state.retrUse = "";
      const list = []; for (let i = 0; i < 120; i++) list.push({ file: new File(["file " + i], "f" + i + ".txt"), path: "f" + i + ".txt" }); openFolderLoader("attach"); const one = flLoad(list, "p"); await sleep(3); const two = flLoad(list, "p"); await one; await two; out.push(state.fl.items.length, flSelected().length); closeModal("fl-modal"); state.fl.items = [];
      await startNewChat(); await ask("a question"); const c = state.activeConv; Array.from(document.querySelectorAll("#log .msg-wrap.user button")).find(b => b.textContent === "Edit").click(); const ta = () => document.querySelector("#log .edit-box textarea"); out.push(holdsWork()); ta().value = "rewritten"; ta().dispatchEvent(new Event("input")); out.push(holdsWork());
      await startNewChat(); out.push(!!ta(), document.querySelector(".conv-state") && document.querySelector(".conv-state").textContent); await openConversation(c.id); out.push(ta() && ta().value); await submitEdit(state.activeConv.messages[0], ta().value); await idle(); out.push(state.activeConv.messages[0].content, holdsWork()); return out; })()""")
    check(r[0] is True and r[1] is True, "an edited question is searched in the index too", r)
    check(r[2] == 120 and r[3] == 120, "the folder loader started twice lists each file once", r)
    check(r[4] is False and r[5] is True and r[6] is False and r[7] == "Draft" and r[8] == "rewritten" and r[9] == "rewritten" and r[10] is False, "a rewritten question comes back with its chat", r)


def browser_only(exe, scratch):
    print("[browser] chats kept in the browser: what is gone is said, a fork keeps its files, a move takes them along")
    p = page_browser.Page(exe, scratch, tps=2000, args=["--no-workspace", "--no-tools"])
    try:
        p.open()
        p.js(HELP)
        note = "($('gone-note').hidden ? '' : $('gone-note').textContent)"
        r = p.js("""(async () => { const out = [], cv = document.createElement("canvas"); cv.width = cv.height = 56; const blob = await new Promise(r => cv.toBlob(r)); window.confirm = () => true;
          await startNewChat(); await attachFiles([new File([blob], "photo.png", { type: "image/png" })]); out.push(%s); await ask("what is it?"); out.push(typeof (await sent())[0].content, %s);
          await startNewChat(); await attachFiles([new File(["the word is plum"], "word.txt", { type: "text/plain" })]); await ask("read it"); const c = state.activeConv; await forkConversation(c.messages[1]); await deleteConversation(state.activeConv.id); await openConversation(c.id);
          out.push(!!localStorage.getItem("cs_ftxt_" + c.messages[0].attachments[0].id)); return out; })()""" % (note, note))
        check("kept in this browser only" in r[0] and r[1] == "object" and r[2] == "", "a picture: said before it is sent", r)
        check(r[3] is True, "the deleted fork leaves the file of the original", r)
        p.open()
        p.js(HELP)
        r = p.js("""(async () => { const out = [], id = s => state.conversations.find(c => c.title.startsWith(s)).id; await openConversation(id("what is it")); await until(() => !$("gone-note").hidden, 4000); out.push(%s); await ask("and now?"); out.push((await sent())[0].content);
          await openConversation(id("read it")); await ask("again"); out.push((await sent())[0].content, %s);
          // the workspace of the server is turned on: the chats move there. Its answers are made here
          const files = [], chats = []; apiReq = async (m, path, b) => { if (path === "/api/files") { const f = { id: "file_disk" + files.length, name: b.name, size: b.text.length, is_text: true }; files.push(b.text); return f; } b = JSON.parse(JSON.stringify(b)); b.id = "conv_disk" + chats.length; chats.push(b); return b; };
          state.workspaceApi = true; const n = await migrateOldChats(); const w = chats.find(c => c.title.startsWith("read it")), x = chats.find(c => c.title.startsWith("what is")); out.push(n, files.join("|"), w.nodes[0].attachments[0].id, x.nodes[0].attachments[0].name, Object.keys(localStorage).filter(k => k.startsWith("cs_ftxt_")).length); return out; })()""" % (note, note))
        check("photo.png" in r[0] and "Not sent to the model" in r[0] and "[image photo.png is no longer available]" in str(r[1]), "after a reload the page and the prompt say that the picture is gone", r)
        check("the word is plum" in str(r[2]) and r[3] == "", "a text file is still there", r)
        check(r[4] == 2 and r[5] == "the word is plum" and r[6] == "file_disk0" and r[7] == "photo.png" and r[8] == 0, "moved to the disk with its text", r)
        errors = [x for x in p.errors() if not x.endswith(("/api/presets", "/api/prompts"))]        # routes of the workspace
        check(not errors, "no error in the page", errors)
    finally:
        p.close()


def still(p):
    print("[still] nothing moves when an answer runs")
    for w in (1000, 1180, 1400, 1920):
        p.size(w, 750)
        r = p.js("""(async () => { await startNewChat(); const s = $("engine-stats"), h = new Set(), box = new Set(), strip = () => { openBox("u-mem"); h.add(s.offsetHeight); openBox(""); }, see = () => { $("t-tps").textContent = "100.5 tok/s (now)"; $("t-tiers").textContent = "57% / 42% / 1%"; strip(); box.add($("box").offsetHeight); };
          $("t-tps").textContent = $("t-tiers").textContent = "-"; strip(); $("input").value = "!think"; const d = send();
          while (isBusy()) { await pollHealth(); see(); await new Promise(r => setTimeout(r, 40)); } await d; await pollHealth(); see(); $("t-tps").textContent = "100.5 tok/s (last answer)"; strip();
          return [Array.from(h), $("t-q-item").hidden, Array.from(document.querySelectorAll("details.reason summary")).pop().textContent, getComputedStyle($("set-view")).display, Array.from(box)]; })()""")
        check(len(r[0]) == 1 and r[0][0] > 0 and r[1], "the statistics, unfolded in the message box, keep their height at %d pixels" % w, r)
        check(len(r[4]) == 1, "and so does the message box at %d pixels" % w, r)
        check(r[2].startswith("Thought for "), "how long the model thought stays when the answer is done", r)
        check(r[3] == "none", "nothing of the closed settings", r)
    p.size(1400, 900)


ENGLISH = r"\\b(the|and|with|your|this|from|are|will|not|for|of|to|is|was|it|you|new|when|has|have|waiting|reading|tokens|files|be|by)\\b"
KEEP = ["Explain this {{language}} code step by step:"]          # an example of what a prompt may look like


def french(p):
    print("[french] nothing left in English, numbers")
    p.js("localStorage.setItem('nc.lang', 'fr')")
    p.open()
    scan = """((keep) => { const out = [], re = new RegExp("%s", "i"), chats = /from a file|unless the host|^files(, search)?$|Program Files(,| et) Python/, w = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT | NodeFilter.SHOW_ELEMENT);
      const see = s => { s = (s || "").trim().replace(/\\s+/g, " "); if (s && re.test(s) && !chats.test(s) && !keep.some(k => s.startsWith(k))) out.push(s.slice(0, 160)); };
      for (let n = w.nextNode(); n; n = w.nextNode()) { if (n.nodeType === 3) { if (!n.parentElement.closest("script, style, .ag-text, .ag-diff, .ag-call, .ag-side li, .ag-file b, #ag-view pre, .conv-title, .bubble .md, .bubble > div:not([class]), #apr-args, .tl-table .hint-txt, .reason-body, #rp-body, #rc-cmd, .snip, .file-badge")) see(n.nodeValue); }
        else for (const a of ["title", "placeholder", "aria-label"]) if (n.id !== "fm-title") see(n.getAttribute(a)); }
      return Array.from(new Set(out)); })(%s)""" % (ENGLISH, json.dumps(KEEP))
    left = p.js(scan)
    check(left == ["File preview"] or not left, "the page as it opens", left)          # a title that is replaced before anybody sees it
    # every window, with what it says when it is filled
    left = p.js("""(async () => { const wait = ms => new Promise(r => setTimeout(r, ms));
      await startNewChat(); $("input").value = "hello there"; await send(); $("input").value = "!think again"; await send();
      openEngine(); await openTools(); auditRender(); openRetr(); openLibrary(); openSearch("hello"); if (window.openShelf) openShelf(); openCompact(); openCompare(); openRecipe(state.activeConv.messages[1]); openFolderLoader("attach"); $("btn-shelf") && $("btn-shelf").click();
      await openAgent(); await agGo("new"); $("ag-folder").value = "D:/x"; await agLook(true); fillCtxPop(); await wait(900); const out = %s; $("ag-folder").value = "C:/refused"; await agLook(true); await wait(100);
      return Array.from(new Set(out.concat(%s))); })()""" % (scan, scan))
    check([x for x in left if x != "File preview"] == [], "the windows, filled", left)
    # a task of the agent, from the plan to the review: every state of its window, the mark above the chat and the title of the tab
    left = p.js("""(async () => { const out = [], wait = ms => new Promise(r => setTimeout(r, ms)), until = async s => { for (let i = 0; i < 400 && !(state.ag.t && state.ag.t.stage === s && state.ag.shape.includes(s)); i++) await wait(50); await wait(200); };
      const see = () => { document.querySelectorAll("#ag-view details").forEach(d => { d.open = true; }); return wait(80).then(() => { for (const s of %s) if (!out.includes(s)) out.push(s); }); };
      $("ag-goal").value = "Réparer."; $("ag-folder").value = "D:/x"; $("ag-test").value = "python -m unittest"; await agLook(true); await agStart(); await until("approve"); await see(); await wait(700);
      Array.from(document.querySelectorAll("#ag-task button.primary")).pop().click(); await until("working"); await see(); await until("review"); await see();
      await agDecide("refuse", [{ id: state.ag.ch[0].id }]); await see(); await agDo("/finish"); await until("closed"); await see(); await agGo("list"); await wait(200); await see(); return out; })()""" % scan)
    check([x for x in left if x != "File preview"] == [], "a task of the agent", left)
    r = p.js("""(() => { const h = (n) => { agSync(Object.assign({}, state.health, { agent: Object.assign({ tasks: 1, working: 0, waiting: 0, review: 0 }, n) })); return $("ag-chip").textContent; }, was = tabAway; tabAway = () => true;
      const out = [h({ working: 1 }), document.title, h({ waiting: 1 }), document.title, h({ review: 1 }), h({})]; tabAway = was; agSync(state.health); tabTitle(); return out; })()""")
    check(r == ["Agent : au travail", "ChonkStream", "Agent : plan à lire", "L'agent vous attend - ChonkStream", "Agent : à vérifier", "Agent : à l'arrêt"], "what waits for the person", r)
    r = p.js("""(async () => { const f = window.fetch, s = () => $("comp-status").textContent, out = []; $("comp-status").textContent = STATUS_IDLE; window.fetch = (u, o) => u === "/health" ? Promise.reject(new TypeError("x")) : f(u, o);
      for (let i = 0; i < 50 && !s().startsWith("Le moteur"); i++) { await pollHealth(); await new Promise(r => setTimeout(r, 60)); } out.push(s());      // a question asked before may still be answered, and rightly takes the sentence away
      window.fetch = f; await pollHealth(); await new Promise(r => setTimeout(r, 60)); out.push(s()); return out; })()""")
    check(r[0].startswith("Le moteur ne répond pas") and r[1].startswith("Entrée envoie"), "the engine is back: the sentence goes", r)
    foot = p.js("Array.from(document.querySelectorAll('#log .msg-foot > span'), x => x.textContent).filter(x => x.length > 5)")
    check(foot and all("prompt " in x and "générés" in x and "jetons/s" in x and "." not in x for x in foot), "the figures under an answer", foot)
    en = p.js("state.activeConv.messages[1].stats")
    check("generated" in en and "tok/s" in en, "saved in one form for every language", en)
    r = p.js("""[fmtInt(262144), fmtBytes(1500000), fmtSec(0.4), t("1,234 prompt (1,000 reused)"), t("40.5 tok/s"), pct(Math.log(0.025)), $("ctx-text").textContent, t("Not saved: conversation not found"),
      new Date(0).toLocaleDateString("fr-FR") === new Date(0).toLocaleDateString(dateLang())]""")
    check(r[:6] == ["262\u202f144", "1,4 Mo", "0,4 s", "prompt 1\u202f234 (1\u202f000 réutilisés)", "40,5 jetons/s", "2,5 %"] and "262\u202f144" in r[6] and r[7] == "Non enregistré : discussion introuvable" and r[8], "numbers in the French form", r)
    # what the server says before something is allowed; what the model wrote is never touched
    r = p.js("""[tSummary("Run this PowerShell script in the sandbox:\\n\\nFetch the data (network)"), tSummary("Fetch https:" + "//a.example/x (network)\\n\\nhttps:" + "//b.example redirects to this other host."),
      tSummary("Write 12 bytes to notes/a.txt (create)\\n\\nNot saved: 5 tokens"), t("Sandbox level 0: no network; nothing writable; reads only Windows, Program Files and the program's own folder (not your files)."),
      t("The address may carry private data (text from your files or this conversation) to a.example."),
      t("This MCP server has network access (sandbox level 2): it can send anything it can read to the internet. That includes its own program folder and the arguments below. The engine cannot force its traffic through the egress proxy."),
      t("network: yes; writes in its own temporary folder: yes; folders it reads: D:/a (not given, because it has the network); allowed_hosts: x.example")]""")
    check(r[0] == "Lancer ce script PowerShell dans le bac à sable :\n\nFetch the data (network)" and r[2] == "Écrire 12 octets dans notes/a.txt (nouveau fichier)\n\nNot saved: 5 tokens", "the model's text stays as it is", r)
    check(r[1].startswith("Lire https://a.example/x (réseau)") and r[1].endswith("https://b.example renvoie vers cet autre site."), "a page to read", r[1])
    check(r[3].startswith("Bac à sable, niveau 0 : aucun réseau ; aucune écriture possible") and "envoyées à a.example." in r[4] and r[5].startswith("Ce serveur MCP a accès au réseau") and "sites autorisés : x.example" in r[6], "the warnings", r[3:])


def main():
    exe = page_browser.find_browser()
    if not exe:
        print("no Edge or Chrome found")
        return 2
    scratch = sys.argv[1] if len(sys.argv) > 1 else tempfile.gettempdir()
    browser_only(exe, scratch)
    p = page_browser.Page(exe, scratch, tps=2000, setup=DEEP)
    try:
        p.open()
        old_texts(p)
        paste(p)
        pictures(p)
        drafts(p)
        settings(p)
        broken(p)
        crossed(p)
        shared(p)
        by_hand(p)
        views(p)
        rounds(p)
        held(p)
        early(p)
        still(p)
        french(p)
        errors = [x for x in p.errors() if "/api/privacy/release" not in x and "/chatcmpl-deep/cancel" not in x]      # what the stand-in server does not have
        check(not errors, "no error in the page", errors)
        check(not p.outside(), "nothing asked from another address", p.outside())
    finally:
        p.close()
    print("%d checks, %d failed" % tuple(CHECKS))
    print("ALL: PASS" if not CHECKS[1] else "FAILED")
    return 1 if CHECKS[1] else 0


if __name__ == "__main__":
    sys.exit(main())
