#!/usr/bin/env python3
"""test_page_read.py - the record of an answer (replay, strip of the memories) and the reading of a document (ruler, question that waits).

    python tests/test_page_read.py [scratch folder]

Runs the real web/chat.html in a headless Edge or Chrome (tests/page_browser.py) against the stand-in server on 127.0.0.1 with the
page's real policy. No model and no GPU. Python standard library only. Exit code 0 = all pass, 1 = a failure, 2 = no browser.
"""
import json
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
import page_browser                                                             # noqa: E402

base = sys.argv[1] if len(sys.argv) > 1 else tempfile.gettempdir()
exe = page_browser.find_browser()
if not exe:
    print("no Edge or Chrome found")
    sys.exit(2)
sys.stdout.reconfigure(encoding="utf-8")
os.makedirs(base, exist_ok=True)
bad, n = [], 0


def ok(what, got, want=True):
    global n
    n += 1
    if got != want:
        bad.append(what)
        print("FAIL", what, "\n   got ", repr(got)[:900], "\n   want", repr(want)[:900])


P = page_browser.Page(exe, base, tps=120)
js, wait = P.js, P.wait
text = lambda sel: js("(e => e ? e.textContent : '')(document.querySelector(%s))" % json.dumps(sel))
idle = lambda: wait("!isBusy() && !state.saving.size", 40)
last = lambda: js("fetch('/mock/last').then(r => r.json())")
MSG = "state.activeConv.messages"


def ask(s):
    js("$('input').value = %s; send(); 1" % json.dumps(s))
    time.sleep(0.1)
    idle()


def files(sizes, title):
    js("""(async () => { openFolderLoader('library'); await flLoad(%s.map((n, i) => ({ file: new File(['a boat comes back. '.repeat(n)], 'part ' + i + '.md'), path: 'part ' + i + '.md' })), %s); $('fl-all').click(); })()"""
       % (json.dumps(sizes), json.dumps(title)))


try:
    P.open()
    wait("state.booted && state.ready && state.features.internals")
    # ---- the record: nothing is asked for before the person wants it
    js("startNewChat()")
    ask("First question")
    ok("an ordinary answer does not ask for the internals", "internals" in last(), False)
    ask("Second question")
    js("document.querySelectorAll('.took')[0].click()")
    ok("the record opens below its answer, with the focus", js("[$('rec').closest('.msg-wrap').dataset.node === %s[1].id, document.activeElement.id, document.querySelectorAll('.took')[0].getAttribute('aria-expanded')]" % MSG), [True, "rc-title", "true"])
    ok("no seed of one's own: the drawn one makes it exact all the same", js("[%s[1].recipe.reproducible, $('rc-exact').textContent.startsWith('Exact'), exactAgain({ recipe: { seed: 1, reproducible: false }, continued: 1 })]" % MSG), [False, True, False])
    ok("no strip, and it says why", (js("document.querySelectorAll('.mem-strip').length"), "were not recorded" in text("#rec")), (0, True))
    nodes, leaf, before = js("state.activeConv.nodes.length"), js("state.activeConv.active_leaf"), js("%s[1].content" % MSG)
    js("$('rc-replay').click()")
    wait("isBusy()")
    ok("Stop thinking is not offered while an answer is repeated", js("[...document.querySelectorAll('.msg-foot.live button')].filter(b => b.style.display !== 'none').length"), 0)
    idle()
    wait("$('rec')")
    b = last()
    ok("the replay: same seed, the memories by the stream only", (b["seed"] == js("%s[1].recipe.seed" % MSG), b["internals"]), (True, {"experts": True, "output": "stream"}))
    ok("the same tokens: no second copy, the chat goes on to its end", js("[state.activeConv.nodes.length, state.activeConv.active_leaf, %s[1].content]" % MSG), [nodes, leaf, before])
    k = js("%s[1].replay.n" % MSG)
    ok("the record says so", text(".rec-eq b"), "%d tokens of %d identical." % (k, k))
    ok("one strip, six characters per token", js("[document.querySelectorAll('.mem-strip').length, %s[1].replay.mem.t.length / 6, %s[1].replay.mem.n]" % (MSG, MSG)), [1, k, 280])
    js("(s => { s.value = 4; s.dispatchEvent(new Event('input')); })(document.querySelector('.mem-strip input'))")
    say = text(".mem-strip p")
    ok("the words at a place of the strip", say.startswith("Token 5 of %d" % k) and say.endswith("Experts: 59% graphics card, 40% memory, 3 read from the SSD."))
    P.open()
    wait("state.booted && state.ready")
    js("openConversation(state.conversations[0].id)")
    wait("%s.length === 4" % MSG)
    ok("kept with the chat", js("[%s[1].replay.same, %s[1].replay.mem.t.length / 6]" % (MSG, MSG)), [True, k])
    # another engine: the new answer stays beside the old one
    js("%s[3].recipe.output_ids_hash = 'other'; openRecipe(%s[3])" % (MSG, MSG))
    js("$('rc-replay').click()")
    wait("isBusy()")
    idle()
    ok("other tokens: a branch, with the reason", js("[childrenOf(state.activeConv, %s[2].id).length, /The tokens differ from the earlier answer/.test(%s[3].note)]" % (MSG, MSG)), [2, True])
    # stopped
    js("openRecipe(%s[3])" % MSG)
    was = js("[state.activeConv.nodes.length, state.activeConv.active_leaf]")
    js("$('rc-replay').click()")
    wait("isBusy()")
    js("$('effort').value = 'low'; $('effort').dispatchEvent(new Event('change')); 1")          # a setting changed meanwhile saves the chat
    wait("!state.saving.size")
    ok("saved during a replay: the stored chat keeps its end", js("storeGetConversation(state.activeConv.id).then(c => [c.nodes.length, c.active_leaf, c.messages.length])"), was + [4])
    js("stopAnswer()")
    idle()
    ok("a replay that is stopped leaves everything as it was", js("[state.activeConv.nodes.length, state.activeConv.active_leaf]"), was)
    wait("fetch('/v1/requests', { headers: authHeaders(false) }).then(r => r.json()).then(j => !j.data.length)")      # the server needs a moment to stop
    ok("and says it", wait("$('rec') && $('rec').querySelector('.rec-eq').textContent === 'Stopped.'"))
    js("closeRecipe()")
    ok("closed: the keyboard is on the button that opened it", js("[!$('rec'), document.activeElement.classList.contains('took')]"), [True, True])
    # recorded with every answer, when the person wants it
    js("$('s-rec').click()")
    ask("Third question")
    ok("recorded while it was written", js("%s.at(-1).mem.t.length / 6 > 5" % MSG))
    js("state.features.privacy = true; startIncognito()")
    ask("Something private")
    b = last()
    ok("incognito: only by the stream, marked, in no saved chat", (b["internals"]["output"], b.get("incognito"), js("[!!%s.at(-1).mem, state.activeConv.id]" % MSG), js("(async () => (await Promise.all((await storeListConversations()).map(c => storeGetConversation(c.id)))).some(c => JSON.stringify(c).includes('Something private')))()")), ("stream", True, [True, ""], False))
    js("dropped.add(state.activeConv); startNewChat()")
    ok("not for another computer, not without the engine's word", js("(() => { const a = state.access, f = state.features.internals; state.access = { remote: true }; const x = memWanted({ replay: 1 }); state.access = a; state.features.internals = false; const y = memWanted({ replay: 1 }); state.features.internals = f; return [x, y, memWanted({ replay: 1 })]; })()"), [False, False, True])
    ok("a layout that is not known gives no strip", js("(() => { const h = { version: 2, parts: ['experts'], moe_blocks: [1], top_k: 10 }, a = { n: 0, t: '', bad: false }, b = { n: 0, t: '', bad: false }; memTake(a, { header: h }); memTake(a, { record: 'AAAA' }); memTake(b, { header: Object.assign(h, { version: 1 }) }); memTake(b, { record: '<b>' }); return [memKeep(a), memKeep(b), memStrip({ n: 280, t: '' }), memStrip({ n: 280, t: 7 })]; })()"), [None] * 4)
    js("$('s-rec').click()")

    # ---- the ruler and the question that waits
    js("startNewChat()")
    js("$('input').value = 'my draft'; 1")
    files([900, 1400, 700], "Harbour books")
    ok("before: the ruler ends at the window of this server", js("[document.querySelector('#fl-modal .lab.last').textContent, document.querySelector('#fl-modal .ruler').getAttribute('aria-valuetext'), $('fl-sum').textContent.includes(fmtInt(state.fl.tokens))]"), [js("fmtInt(state.ctx)"), js("fmtInt(state.fl.tokens)") + " tokens", True])
    js("$('fl-libsave').click()")
    ok("the page of the document opens", wait("view() === 'read' && document.activeElement.id === 'rd-h'") and js("[$('rd-h').textContent, document.querySelectorAll('.chap li').length, $('fl-modal').classList.contains('show')]"), ["Harbour books", 3, False])
    js("$('rd-in').value = 'Which boat came back twice?'; $('rd-in').dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true })); 1")
    ok("a question waits", js("[document.querySelector('.rd-q h3').textContent, document.querySelector('.rd-box').hidden, state.read.st, holdsWork()]"), ["Which boat came back twice?", True, "reading", True])
    ok("the place says how far it is", wait("/^\\d+%$/.test($('lib-mini').textContent) && $('lib-mini').textContent !== '0%'", 20))
    P.key("Escape", "Escape", 27)
    ok("Esc: back to the chat, the reading goes on", js("[view(), state.read.st, $('input').value]"), ["", "reading", "my draft"])
    ok("and the box says that something is read, not written", wait("/^Reads, \\d+%$/.test($('speed-t').textContent)", 5))
    wait("state.read.st === 'done'", 30)
    wait("state.conversations.some(c => c.title === 'On Harbour books')", 30)
    idle()
    ok("who is elsewhere is not taken away", js("[view(), state.activeConv.id, $('input').value]"), ["", "", "my draft"])
    ok("the speed of the reading is known for the next one, not that of short questions", js("[rates().ingest_large > 0, (() => { const r = rates(); learnRates({ prompt_tokens: 30, engine: { prompt_ms: 1000 } }); const s = rates(); return s.ingest_small === r.ingest_small; })()]"), [True, True])
    ok("and the question was answered in its own chat", js("(async () => { const c = await storeGetConversation(state.conversations.find(c => c.title === 'On Harbour books').id); return [c.session, c.nodes.map(m => m.role), c.nodes[0].content]; })()"), ["Harbour-books", ["user", "assistant"], "Which boat came back twice?"])
    js("$('input').value = ''; openRead()")
    ok("read: every part has its mark", js("[document.querySelectorAll('.chap .done').length, document.querySelector('.ruler').getAttribute('aria-valuenow') === document.querySelector('.ruler').getAttribute('aria-valuemax')]"), [3, True])
    js("$('rd-in').value = 'And who repaired it?'; readAsk($('rd-in')); 1")
    wait("state.activeConv.session === 'Harbour-books' && %s.length === 2" % MSG, 20)
    idle()
    ok("a question to a document that is read goes at once", js("[view(), %s[0].content]" % MSG), ["", "And who repaired it?"])
    # one answer is written and one message waits already
    js("startNewChat()")
    js("$('input').value = '!think about it'; send(); $('input').value = 'next in line'; send(); openRead(); $('rd-in').value = 'Who waits longest?'; readAsk($('rd-in')); 1")
    ok("no free place: the question stays, and the page says when it goes", js("[view(), document.querySelector('.rd-q h3').textContent, $('read-note').hidden, state.queued.text]"), ["read", "Who waits longest?", False, "next in line"])
    js("closeRead()")
    ok("then it goes by itself", wait("!isBusy() && !state.queued && !state.read.q && $('read-note').hidden", 40) and wait("(async () => { for (const c of state.conversations.slice(0, 3)) { const m = (await storeGetConversation(c.id)).messages; if (m.length === 2 && m[0].content === 'Who waits longest?') return true; } })()", 20))
    # stopped
    files([4000, 4000], "Long books")
    js("$('fl-libsave').click()")
    wait("view() === 'read' && state.read.id")
    js("readStop()")
    ok("stopped: nothing is kept", wait("state.read.st === 'stopped'", 10) and js("apiReq('GET', '/api/sessions').then(j => j.data.map(s => s.name).includes('Long-books'))"), False)
    ok("and the page says it", "Nothing was kept" in text("#read-view"))
    # a document of another version is read again on the same page
    js("""(async () => { const f0 = window.fetch; window.fetch = async (u, o) => { const r = await f0(u, o); if (u !== '/api/sessions' || o && o.method === 'POST') return r; const j = await r.json(); for (const s of j.data) s.compatible = false; return new Response(JSON.stringify(j)); };
          await openShelf(); window.fetch = f0; [...document.querySelectorAll('#sh-list button')].find(b => /^Read again/.test(b.textContent)).click(); })()""")
    ok("read again in the library: on the ruler", wait("view() === 'read' && state.read.st === 'reading' && state.read.live", 10) and js("[$('rd-h').textContent, $('shelf-modal').classList.contains('show'), !!document.querySelector('#read-view .ruler'), $('sh-status').textContent]"), ["Harbour books", False, True, ""])
    js("$('rd-in').value = 'Who came back?'; readAsk($('rd-in')); 1")
    ok("and its question waits too", wait("view() === '' && state.activeConv.session === 'Harbour-books' && %s.length === 2 && %s[0].content === 'Who came back?'" % (MSG, MSG), 30))
    idle()
    # an error of the server, as text
    js("window.f0 = window.fetch; window.fetch = (u, o) => u === '/api/sessions' && o && o.method === 'POST' ? Promise.resolve(new Response(JSON.stringify({ error: { message: '<img src=x> no room', code: 'storage_quota' } }), { status: 507 })) : f0(u, o); 1")
    files([50], "Small")
    js("$('fl-libsave').click()")
    ok("refused: said, as text", wait("state.read.st === 'failed'", 10) and js("[$('read-view').textContent.includes('Not read: <img src=x> no room'), document.querySelectorAll('#read-view img').length]"), [True, 0])
    js("window.fetch = f0; state.read.q = 'Is it kept?'; readDraw(); 1")
    ok("a question that was not sent can be changed", js("[...document.querySelectorAll('.rd-acts button')].map(b => b.textContent)"), ["Choose the files again", "Edit", "Take away"])
    files([900], "Small again")
    js("$('fl-libsave').click()")
    ok("and goes with the next reading", wait("view() === '' && state.activeConv.session === 'Small-again' && %s.length === 2 && %s[0].content === 'Is it kept?'" % (MSG, MSG), 30))
    idle()
    # a long text in a chat
    js("startNewChat()")
    js("$('input').value = 'Read: ' + 'a boat comes back. '.repeat(3000); send(); 1")
    ok("a long text in a chat is shown on the ruler", wait("document.querySelector('.ingest .ruler') && document.querySelector('.ingest .lab.last').textContent === fmtInt(state.ctx)", 20))
    js("stopAnswer()")
    idle()
    P.size(390, 800)
    js("openRead()")
    ok("narrow: nothing is wider than the page", js("[document.documentElement.scrollWidth <= innerWidth, document.querySelector('.rd').scrollWidth <= document.querySelector('.rd').clientWidth]"), [True, True])
    # (the stand-in server has no route for incognito, and the stopped reading ends with a 409)
    ok("no error, nothing asked from another place", ([x for x in P.errors() if "409" not in x and "/api/privacy/release" not in x], P.outside()), ([], []))
except Exception as x:                                                          # noqa: BLE001
    bad.append(repr(x))
    print("STOPPED:", repr(x)[:1500], "\n", P.errors()[:5])
finally:
    P.close()
print("%d checks, %d failed" % (n, len(bad)))
sys.exit(1 if bad else 0)
