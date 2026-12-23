"""test_page_details.py - small things of the chat page that go wrong without a word: old text files, cells pasted from Excel, more than
16 pictures, the unsent message and the settings of each chat, French. Runs the page against the stand-in server (page_browser.py)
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


def check(ok, what, more=""):
    CHECKS[0] += 1
    if not ok:
        CHECKS[1] += 1
        print("  FAIL", what, "|", str(more)[:600])


TEXT = "Été à Noël : l'élève a reçu ses clés près de l'hôtel, où ça brûle. Dès août, le maïs coûte 3 £.\nÇA ALORS, DÉJÀ ÉCRIT À L'ÉCOLE !\n"
OLD = [("cp1252", "Windows-1252", TEXT + "Un cœur d'œuf « bœuf » – l’été… 12 €\n"), ("latin-1", "Windows-1252", TEXT), ("iso8859-15", "ISO 8859-15", TEXT + "Un cœur, un œuf, 12 €\n"),
       ("mac_roman", "Mac Roman", TEXT + "Un cœur d'œuf « bœuf » l’été\n"), ("cp850", "DOS (850)", TEXT), ("cp1252", "Windows-1252", "\"Prénom\";\"Prix\"\r\n\"Zoé\";\"12,50\"\r\n"),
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
    check(r[0] == "0.7,1,0.005,0,,2048,,high", "the first values", r)
    check(r[3] == r[1] == "0,1,0.005,40,42,2048,300,low" and "own settings" in r[4], "back, and the page says so", r)
    check(r[2] == "1.2,1,0.005,0,,2048,,max" and r[5] == "1.2,1,0.005,0,,512,,max", "a new chat has the settings chosen last, not those of the old chat", r)
    check(r[6] == "0,1,0.005,40,42,512,300,low", "a change in an old chat is kept with it", r)
    r = p.js("""(async () => { const key = $("s-key").value, on = state.toolsOn, ls = JSON.stringify(Object.entries(localStorage).filter(x => !/^nc.rates/.test(x[0])).sort());
      const c = await storeCreateConversation({ title: "from a file", messages: [{ id: "n1", role: "user", content: "x" }], file_ids: [], settings: { temperature: 99, top_p: "0.2", seed: -1, effort: "root", toolsOn: true, tools: true, key: "k",
        cs_key: "k", api_key: "k", approvals: { fs_write: "always" }, access: { opened: ["tools"] } } });
      await openConversation(c.id); return [now(), $("s-key").value === key, state.toolsOn === on, JSON.stringify(Object.entries(localStorage).filter(x => !/^nc.rates/.test(x[0])).sort()) === ls, state.access]; })()""")
    check(r == ["1.2,1,0.005,0,,512,,max", True, True, True, None], "a chat from a file brings back no key, no permission and no wild value", r)
    r = p.js("""(async () => { await openConversation(C); $("input").value = "again"; send(); await openConversation(W); while (isBusy()) await new Promise(r => setTimeout(r, 30));
      const c = await storeGetConversation(C), a = c.messages[c.messages.length - 1]; return [a.recipe.temperature, a.recipe.seed, c.settings.temperature]; })()""")
    check(r == [0, 42, 0], "sent, then another chat opened at once: the settings of the chat it was sent from", r)


def still(p):
    print("[still] nothing moves when an answer runs")
    for w in (1000, 1180, 1400, 1920):
        p.size(w, 750)
        r = p.js("""(async () => { await startNewChat(); const s = $("engine-stats"), h = new Set(), see = () => { $("t-tps").textContent = "100.5 tok/s (now)"; $("t-tiers").textContent = "57% / 42% / 1%"; h.add(s.offsetHeight); };
          $("t-tps").textContent = $("t-tiers").textContent = "-"; h.add(s.offsetHeight); $("input").value = "!think"; const d = send();
          while (isBusy()) { await pollHealth(); see(); await new Promise(r => setTimeout(r, 40)); } await d; await pollHealth(); see(); $("t-tps").textContent = "100.5 tok/s (last answer)"; h.add(s.offsetHeight);
          return [Array.from(h), $("t-q-item").hidden, Array.from(document.querySelectorAll("details.reason summary")).pop().textContent, getComputedStyle($("settings-drawer")).boxShadow]; })()""")
        check(len(r[0]) == 1 and r[1], "the statistics strip keeps its height at %d pixels" % w, r)
        check(r[2].startswith("Thought for "), "how long the model thought stays when the answer is done", r)
        check(r[3] == "none", "no shadow of the closed settings", r)
    p.size(1400, 900)


ENGLISH = r"\\b(the|and|with|your|this|from|are|will|not|for|of|to|is|was|it|you|new|when|has|have|waiting|reading|tokens|files|be|by)\\b"
KEEP = ["Explain this {{language}} code step by step:"]          # an example of what a prompt may look like


def french(p):
    print("[french] nothing left in English, numbers")
    p.js("localStorage.setItem('nc.lang', 'fr')")
    p.open()
    scan = """((keep) => { const out = [], re = new RegExp("%s", "i"), chats = /from a file|unless the host|^files$|Program Files(,| et) Python/, w = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT | NodeFilter.SHOW_ELEMENT);
      const see = s => { s = (s || "").trim().replace(/\\s+/g, " "); if (s && re.test(s) && !chats.test(s) && !keep.some(k => s.startsWith(k))) out.push(s.slice(0, 160)); };
      for (let n = w.nextNode(); n; n = w.nextNode()) { if (n.nodeType === 3) { if (!n.parentElement.closest("script, style, .ag-text, .ag-diff, .ag-call, .ag-side li, .ag-file b, #ag-modal pre, .conv-title, .bubble .md, .bubble > div:not([class]), #apr-args, .tl-table .hint-txt, .reason-body, #rp-body, #rc-cmd, .snip, .file-badge")) see(n.nodeValue); }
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
      const see = () => { document.querySelectorAll("#ag-modal details").forEach(d => { d.open = true; }); return wait(80).then(() => { for (const s of %s) if (!out.includes(s)) out.push(s); }); };
      $("ag-goal").value = "Réparer."; $("ag-folder").value = "D:/x"; $("ag-test").value = "python -m unittest"; await agLook(true); await agStart(); await until("approve"); await see();
      Array.from(document.querySelectorAll("#ag-task button.primary")).pop().click(); await until("working"); await see(); await until("review"); await see();
      await agDecide("refuse", [{ id: state.ag.ch[0].id }]); await see(); await agDo("/finish"); await until("closed"); await see(); await agGo("list"); await wait(200); await see(); return out; })()""" % scan)
    check([x for x in left if x != "File preview"] == [], "a task of the agent", left)
    r = p.js("""(() => { const h = (n) => { agSync(Object.assign({}, state.health, { agent: Object.assign({ tasks: 1, working: 0, waiting: 0, review: 0 }, n) })); return $("ag-chip").textContent; }, was = tabAway; tabAway = () => true;
      const out = [h({ working: 1 }), document.title, h({ waiting: 1 }), document.title, h({ review: 1 }), h({})]; tabAway = was; agSync(state.health); tabTitle(); return out; })()""")
    check(r == ["Agent : au travail", "ChonkStream", "Agent : plan à lire", "L'agent vous attend - ChonkStream", "Agent : à vérifier", "Agent : à l'arrêt"], "what waits for the person", r)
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
    p = page_browser.Page(exe, scratch, tps=2000)
    try:
        p.open()
        old_texts(p)
        paste(p)
        pictures(p)
        drafts(p)
        settings(p)
        still(p)
        french(p)
        errors = [x for x in p.errors() if "/api/privacy/release" not in x]      # a route the stand-in server does not have
        check(not errors, "no error in the page", errors)
        check(not p.outside(), "nothing asked from another address", p.outside())
    finally:
        p.close()
    print("%d checks, %d failed" % tuple(CHECKS))
    print("ALL: PASS" if not CHECKS[1] else "FAILED")
    return 1 if CHECKS[1] else 0


if __name__ == "__main__":
    sys.exit(main())
