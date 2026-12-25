#!/usr/bin/env python3
"""test_page_agent.py - the agent mode in the chat page: form, plan, permission, live view, review.

    python tests/test_page_agent.py [scratch folder]

Runs the real web/chat.html in a headless Edge or Chrome (tests/page_browser.py) against the stand-in server on 127.0.0.1 with the
page's real policy. The model and the folder are those of web/dev/mock_agent.py: nothing on the disk is read or changed.
No model and no GPU. Python standard library only. Exit code 0 = all pass, 1 = a failure, 2 = no browser.
"""
import json
import os
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "web", "dev"))
sys.dont_write_bytecode = True
import mock_agent                                                               # noqa: E402
import page_browser                                                             # noqa: E402

base = sys.argv[1] if len(sys.argv) > 1 else tempfile.gettempdir()
exe = page_browser.find_browser()
if not exe:
    print("no Edge or Chrome found")
    sys.exit(2)
sys.stdout.reconfigure(encoding="utf-8")
os.makedirs(base, exist_ok=True)
bad, n = [], 0
FILES = mock_agent.FILES


def ok(what, got, want=True):
    global n
    n += 1
    if got != want:
        bad.append(what)
        print("FAIL", what, "\n   got ", repr(got)[:900], "\n   want", repr(want)[:900])


P = page_browser.Page(exe, base, setup="import mock_agent; mock_agent.STEP[0] = 0.12")
js, wait = P.js, P.wait
text = lambda sel: js("(e => e ? e.textContent : '')(document.querySelector(%s))" % json.dumps(sel))
real = lambda: js("apiReq('GET', '/mock/agent')")
put_real = lambda path, t: js("apiReq('POST', '/mock/agent', %s)" % json.dumps({"path": path, "text": t}))
stage = lambda s, more="true", limit=40: wait("state.ag.t && state.ag.t.stage === %s && state.ag.shape.includes(%s) && %s" % (json.dumps(s), json.dumps(s), more), limit)
file = lambda path: "[...document.querySelectorAll('.ag-file')].find(d => d.querySelector('.ag-fn b').textContent === %s)" % json.dumps(path)
settled = lambda: wait("performance.now() - state.ag.born > AG_WAIT", 5)          # a click in the first moment allows and writes nothing


def click(label, root="document.getElementById('ag-view')"):
    r = js("(r => { const b = r && [...r.querySelectorAll('button')].find(b => b.textContent === %s && !b.disabled && b.offsetParent); if (b) b.click(); return !!b; })(%s)" % (json.dumps(label), root))
    if not r:
        ok("the button " + label, r)


def fill(id_, v):
    js("(e => { e.value = %s; e.dispatchEvent(new Event('input', { bubbles: true })); e.dispatchEvent(new Event('change', { bubbles: true })); })($(%s))" % (json.dumps(v), json.dumps(id_)))


def start(goal, folder="D:/work/stock", test="python -m unittest"):
    js("openAgent().then(() => agGo('new'))")
    wait("!$('ag-new').hidden")
    fill("ag-goal", goal)
    fill("ag-test", test)
    fill("ag-folder", folder)
    wait("state.ag.prev && state.ag.prev.p.folder === %s" % json.dumps(folder))
    click("Make the copy and ask for a plan")
    wait("state.ag.view === 'task' && state.ag.t")


def write(n):                                                                   # what was chosen goes into the folder with one button
    settled()
    click("Write %d file%s into my folder" % (n, "" if n == 1 else "s"))


def allow():
    stage("approve")
    settled()
    click("Allow and start the work")


try:
    P.open()
    wait("!$('btn-agent').hidden")
    # ---- the form: nothing is copied before the list was shown
    js("$('btn-agent').click()")
    ok("the form opens when there is no task", wait("!$('ag-new').hidden && document.activeElement === $('ag-goal')"))
    click("Make the copy and ask for a plan")
    ok("a goal is needed", text("#ag-status"), "Write the goal first.")
    fill("ag-goal", "Repair the shelf.")
    js("$('ag-folder').value = 'D:/work/stock'")
    click("Make the copy and ask for a plan")
    wait("!$('ag-prev').hidden && $('ag-status').textContent.startsWith('This is')")
    ok("the first press only shows what will be copied", js("apiReq('GET', '/api/agent/tasks').then(r => r.data.length)"), 0)
    p = text("#ag-prev")
    ok("size and what is left out", "Will be copied: 7 files" in p and "Left out of the copy: 6" in p and ".env" in p and "holds what looks like an API key (line 12)" in p)
    ok("the secrets are shown open", js("document.querySelector('#ag-prev details[data-kind=secret]').open"))
    ok("secrets and version control have no button", js("[...document.querySelectorAll('#ag-prev li')].filter(l => l.querySelector('button')).map(l => l.querySelector('span').textContent)"), ["run.log", "node_modules/"])
    js("document.querySelector('#ag-prev details[data-kind=ignored]').open = true")
    click("Copy it too", "document.querySelector('#ag-prev details[data-kind=ignored]')")
    ok("a file that .gitignore names can be copied after all", wait("$('ag-prev').textContent.includes('Copied after all: run.log') && $('ag-prev').textContent.includes('8 files')"))
    fill("ag-folder", "C:/refused")
    ok("a refused folder", wait("$('ag-prev').textContent.includes('a whole drive cannot be used') && state.ag.include.length === 0"))
    click("Make the copy and ask for a plan")
    ok("and no task", js("apiReq('GET', '/api/agent/tasks').then(r => r.data.length)"), 0)
    fill("ag-folder", "D:/big")
    ok("over the limits", wait("$('ag-prev').textContent.includes('more than 5000 files') && $('ag-prev').textContent.includes('raise the limits')"))

    # ---- the plan and the single permission
    start("The test of the shelf fails. Repair the program, not the test.")
    stage("approve")
    plan = js("$('ag-plan').value")
    ok("the plan can be edited", plan, mock_agent.PLAN)
    may = text("#ag-task .ag-may")
    for s in ("private copy (7 files", "run your test command: python -m unittest", "at most 120 s", "at most 60 steps and 60 minutes", "nothing is written there before you decide", "the network, the web tools, MCP servers", "what was left out of the copy",
              "for this task only"):
        ok("the permission says: " + s, s in may)
    fill("ag-psteps", "40")
    js("$('ag-pprog').value = 'test'; $('ag-pprog').oninput()")
    may = text("#ag-task .ag-may ul")
    ok("the words follow the terms", "at most 40 steps" in may and "small programs" not in may)
    js("$('ag-pprog').value = 'all'; $('ag-pprog').oninput()")
    js("state.ag.born = performance.now()")
    click("Allow and start the work")
    ok("a click in the first moment allows nothing", js("apiReq('GET', '/api/agent/tasks').then(r => r.data[0].stage)"), "approve")
    settled()
    fill("ag-say", "Leave the settings alone.")
    click("Allow and start the work")
    ok("a correction is not lost by allowing", wait("$('ag-err').textContent.includes('Ask for another plan')") and js("state.ag.t.stage"), "approve")
    click("Ask for another plan")
    ok("another plan comes", stage("approve", "state.ag.t.plans === 2 && $('ag-plan').value.includes('version 2') && !$('ag-say').value"))
    settled()
    fill("ag-plan", "Only repair take and low. No other file.")
    click("Allow and start the work")
    stage("working")
    ok("the plan of the person counts", js("[state.ag.t.plan, state.ag.t.plan_edited, state.ag.t.limits.steps]"), ["Only repair take and low. No other file.", True, 40])

    # ---- the live view; the page is closed and the task found again
    wait("state.ag.t.steps >= 5")
    ok("steps left and time", js("/step \\d+ of 40 \\(\\d+ left\\) · .* of work \\(60 min left\\)/.test($('ag-task').textContent)"))
    click("Pause")
    ok("pause", stage("paused"))
    fill("ag-msg", "Please keep it short.")
    P.open()
    ok("the page marks an open task after a new start", wait("state.health.agent.tasks === 1"))
    js("openAgent()")
    ok("the task is found again, with its steps", stage("paused", "document.querySelectorAll('.ag-feed li').length > 3"))
    click("Look at the changes so far")
    ok("the changes so far", wait("document.querySelectorAll('.ag-file').length > 0"))
    fill("ag-msg", "Please keep it short.")
    js("$('ag-msg').dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', ctrlKey: true, bubbles: true }))")
    stage("working")
    ok("while it works nothing can be decided", js("document.querySelectorAll('.ag-file [data-f=a]').length"), 0)
    fill("ag-msg", "not sent")
    js("agSync(state.health)")
    ok("closing the page would lose what was typed: it asks", js("[holdsWork(), (() => { $('ag-msg').value = ''; $('ag-msg').oninput(); return holdsWork(); })()]"), [True, False])
    ok("the mark in the status line", wait("$('ag-chip').textContent === 'Agent: at work' && !$('ag-chip').hidden"))
    js("agClose()")
    ok("a review is announced while the view is closed", wait("$('announce').textContent.includes('The agent has finished') && $('ag-chip').textContent === 'Agent: to review'", 40))
    ok("the title of a tab that is not in front says so", js("(() => { const was = tabAway; tabAway = () => true; tabTitle(); const s = document.title; tabAway = () => false; tabTitle(); const f = document.title; tabAway = was; return [s, f]; })()"), ["Agent waiting - ChonkStream", "ChonkStream"])
    js("$('ag-chip').click()")
    ok("the review opens", stage("review", "document.querySelectorAll('.ag-file').length === 7"))
    you = js("[...document.querySelectorAll('.ag-feed li.you')].map(l => l.textContent)")
    ok("the person's words are apart from the answers of the tools", any("Only repair take and low" in x and x.startswith("You approved the plan") for x in you) and "YouPlease keep it short." in you)
    ok("side by side: tools and results", js("[...document.querySelectorAll('.ag-feed summary')].map(s => s.textContent).filter(s => /test command|web_fetch/.test(s))"),
       ["Ran the test command · failed, exit code 1", "Asked for a tool that does not exist here: web_fetch · not done: there is no tool named web_fetch. The web, MCP servers and other tools are not available in this mode.", "Ran the test command · passed"])

    # ---- the review
    ok("the folder is untouched before the review", real(), FILES)
    t = text("#ag-task .ag-two")
    ok("report beside facts", "What the model says" in t and "both are repaired" in t and "Tests: passed (0.8 s), with the files as they are now" in t and "3 changed, 3 new, 1 deleted" in t)
    ok("a passed test is no proof", "A passed test does not prove that a change is right" in text(".ag-panel") and "A passed test does not prove" in text(".ag-q"))
    ok("what must be read with care", js("[...document.querySelectorAll('.ag-file.risky .ag-fn b')].map(b => b.textContent)"), ["logo.png", "old_notes.txt", "settings.json", "test.cmd"])
    ok("hidden characters are written out", "[U+202E]admin" in js(file("settings.json") + ".textContent") and "\u202e" not in js("$('ag-task').textContent"))
    ok("nothing is a main button before a decision", js("[...document.querySelectorAll('#ag-task button.primary')].filter(b => b.offsetParent && b.textContent !== 'Send').length"), 0)
    shelf = file("stock/shelf.py")
    writes = lambda: js("[...document.querySelectorAll('.ag-q button')].map(b => b.textContent).filter(s => s.startsWith('Write'))")
    js(shelf + ".querySelector('[data-f=y1]').click()")
    ok("parts: the rest must be decided too", (writes(), js(shelf + ".textContent.includes('parts still to decide: 1')")), ([], True))
    js(shelf + ".querySelector('[data-f=n2]').focus(); " + shelf + ".querySelector('[data-f=n2]').click()")
    ok("the keyboard stays where it was", js("document.activeElement.dataset.f"), "n2")
    ok("a choice writes nothing", (writes(), real()), (["Write 1 file into my folder"], FILES))
    js("state.ag.born = performance.now()")
    click("Write 1 file into my folder")
    time.sleep(0.2)
    ok("a click in the first moment writes nothing", real(), FILES)
    write(1)
    wait("state.ag.ch.find(c => c.path === 'stock/shelf.py').state === 'accepted'")
    want = FILES["stock/shelf.py"].replace("        return have\n", "        return self.items[name]\n")
    ok("only the accepted part is written", real()["stock/shelf.py"], want)
    ok("the keyboard is in the view", js("$('ag-task').contains(document.activeElement)"))
    ok("no more work after a decision", js("[...document.querySelectorAll('#ag-msg')].filter(e => e.offsetParent).length"), 0)
    before = real()
    click("Keep what has no warning")
    ok("keep what has no warning: chosen, named, without the risky ones, not written", (text(".ag-q .names"), "4 of 7 decided" not in text(".ag-q") and "3 of 7 decided" in text(".ag-q"), real() == before), ("Will be written: CHANGES.md, docs/shelf.md", True, True))
    js(file("CHANGES.md") + ".querySelector('[data-f=a]').click()")
    ok("a second press takes the choice back", text(".ag-q .names"), "Will be written: docs/shelf.md")
    js(file("CHANGES.md") + ".querySelector('[data-f=a]').click()")
    write(2)
    wait("state.ag.t.changes.accepted === 3")
    ok("what cannot be shown is decided alone", (real()["logo.png"] == FILES["logo.png"], "cannot be shown" in js(file("logo.png") + ".textContent")), (True, True))
    js(file("logo.png") + ".querySelector('[data-f=a]').click()")
    write(1)
    wait("state.ag.t.changes.accepted === 4")
    r = real()
    ok("and only these are written", ("CHANGES.md" in r, "docs/shelf.md" in r, r["logo.png"] != FILES["logo.png"], "old_notes.txt" in r, "test.cmd" in r, r["settings.json"] == FILES["settings.json"]), (True, True, True, True, False, True))
    put_real("settings.json", "{}\n")
    js("agPoll(true)")
    ok("a file changed meanwhile cannot be accepted", wait(file("settings.json") + ".textContent.includes('Cannot be written now: the file in the folder was changed')") and js(file("settings.json") + ".querySelector('[data-f=a]') === null"))
    ok("a deletion says so", js(file("old_notes.txt") + ".querySelector('[data-f=a]').textContent"), "Delete it")
    js(file("old_notes.txt") + ".querySelector('[data-f=a]').click()")
    ok("and once more before it is done", text(".ag-q .names"), "Will be written: old_notes.txt (deletion)")
    settled()
    click("Make 1 change in my folder")
    wait("state.ag.t.changes.accepted === 5")
    ok("deleted", "old_notes.txt" in real(), False)
    click("Undo", file("old_notes.txt"))
    wait("state.ag.t.changes.accepted === 4")
    ok("undo brings it back", real().get("old_notes.txt"), FILES["old_notes.txt"])
    ok("and says so", wait(file("old_notes.txt") + ".textContent.includes('Restored: old_notes.txt in your folder is as it was before you accepted')"))
    js(file("test.cmd") + ".querySelector('[data-f=r]').click()")
    js("agWrite()")
    wait("state.ag.t.changes.refused === 1")
    click("Decide again", file("test.cmd"))
    ok("a refusal can be taken back", wait("state.ag.t.changes.refused === 0"))
    ok("which restores nothing and does not say so", "Restored" in js(file("test.cmd") + ".textContent"), False)
    P.dialogs.clear()
    settled()
    click("End the review")
    ok("the end of the review", stage("closed") and "3 change(s) are still open" in P.dialogs[0])
    click("Undo", shelf)
    wait("state.ag.t.changes.accepted === 3")
    ok("undo after the end", real()["stock/shelf.py"], FILES["stock/shelf.py"])
    ok("said after the end too", wait(shelf + ".textContent.includes('Restored: stock/shelf.py')"))
    click("New task like this one")
    ok("a new task with the same settings", js("[$('ag-folder').value, $('ag-test').value, $('ag-steps').value]"), ["D:/work/stock", "python -m unittest", "40"])

    # ---- other courses
    start("!cannot check the prices")
    stage("review")
    t = text("#ag-task")
    ok("cannot", "It says that the goal cannot be reached" in t and "no price list" in t and "nothing was changed" in t and "never run" in t)
    P.dialogs.clear()
    click("Delete")
    ok("deleted after a question", wait("state.ag.view === 'list'") and len(P.dialogs), 1)
    start("!stale")
    allow()
    stage("review")
    ok("an old test result is called old", "This result is old" in text("#ag-task .ag-two"))
    click("Delete")
    wait("state.ag.view === 'list'")
    start("!limit", test="")
    stage("approve")
    ok("no test command: no such permission", "test command:" in text("#ag-task .ag-may ul"), False)
    settled()
    fill("ag-psteps", "9")
    click("Allow and start the work")
    stage("stopped")
    t = text("#ag-task")
    ok("the limit", "The work stopped: the limit of 9 steps is reached" in t and "Tests: none. No test checked this work." in t and "No report" in t)
    click("Go on")
    ok("more steps", stage("working", "state.ag.t.limits.steps === 29"))
    click("Stop")
    ok("stop", stage("stopped", "state.ag.t.reason === 'by you'"))
    ok("a task that stopped keeps its mark", wait("$('ag-chip').textContent === 'Agent: stands still' && !$('ag-chip').hidden"))
    ok("the list of jobs leaves the tasks out", js("(async () => { openRuns('jobs'); for (let i = 0; i < 50 && !$('rn-body').textContent; i++) await new Promise(r => setTimeout(r, 50)); const s = $('rn-body').textContent; closeRuns(); return s; })()"),
       "No job yet. A job is a task that runs without this page.")

    # ---- a plan that is stopped before it is approved gives no permission
    start("!stopped plan")
    stage("approve")
    click("Stop")
    stage("stopped")
    ok("no permission is claimed", ("same permission" in text("#ag-task"), "changes nothing before you allow it" in text("#ag-task")), (False, True))
    click("Read the plan", "document.getElementById('ag-task')")
    ok("the plan can still be approved", stage("approve") and js("$('ag-plan').value"), mock_agent.PLAN)
    click("Stop")
    stage("stopped")
    js("document.querySelectorAll('#ag-task details').forEach(d => { d.open = true; })")
    fill("ag-msg", "Not like this.")
    js("$('ag-msg').dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', ctrlKey: true, bubbles: true }))")
    ok("other words: another plan that waits", stage("approve", "state.ag.t.plans === 2") and js("state.ag.t.grant"), None)

    # ---- text that attacks the page
    start("hostile " + mock_agent.EVIL, "D:/hostile")
    inert = "[...document.querySelectorAll('#ag-view *')].filter(e => /^(IMG|SCRIPT|IFRAME|A|SVG|OBJECT)$/i.test(e.tagName) || e.className === 'x' || [...e.attributes].some(a => /^on|^href$|^src$/.test(a.name))).filter(e => !own(e)).length"
    # the pictures of the page itself: in a button or before the name of the folder, one <use> of the list of pictures and nothing else
    inert = "(own => " + inert + ")(e => { const s = e.closest('button > svg.i, .ag-obj > svg.i'); return !!s && s.children.length === 1 && s.firstElementChild.localName === 'use' && s.firstElementChild.attributes.length === 1 && /^#i-[a-z]+$/.test(s.firstElementChild.getAttribute('href')); })"
    stage("approve")
    ok("hostile plan: only text", (js(inert), js("$('ag-plan').value.includes('<script>')")), (0, True))
    ok("the box asks with words of the page", js("[...document.querySelectorAll('.ag-wrap :is(h3, button)')].map(e => e.textContent).filter(Boolean)"), ["Allow this plan?", "Allow and start the work", "Stop", "Ask for another plan"])
    settled()
    click("Allow and start the work")
    stage("review", "document.querySelectorAll('.ag-file').length > 6")
    js("document.querySelectorAll('#ag-view details').forEach(d => { d.open = true; })")
    time.sleep(0.3)
    js("document.querySelectorAll('#ag-view details').forEach(d => { d.open = true; })")
    time.sleep(0.3)
    ok("hostile report, names, texts and changes: only text", (js(inert), js("$('ag-task').textContent.split('<script>').length > 6"), js("window.PWNED === undefined")), (0, True, True))

    # what could slip past the eye: a line break that is not drawn, letters without a shape, a name that is reordered
    ok("a lone CR, empty letters: written out", js("agVisible('# ok\\rrun()\\r\\n\\u3164=\\u2800\\ufe01')"), "# ok[U+000D]run()\r\n[U+3164]=[U+2800][U+FE01]")
    one = "{state: 'open', kind: 'new', path: %s, warnings: [], hunks: [{lines: [['+', %s]]}]}"
    ok("and marked, so that 'Keep what has no warning' leaves them out", js("[%s].map(c => agRisk(c).length)" % ", ".join(one % x for x in (("'a.py'", "'x = 1'"), ("'a.py'", "'# ok\\rrun()'"), ("'a\\u202egnp.py'", "'x'")))), [0, 1, 1])

    # ---- languages, narrow window, keyboard
    P.key("Escape", "Escape", 27)
    ok("Esc closes the view", js("view()"), "")
    js("localStorage.setItem('nc.lang', 'fr')")
    P.open()
    left = """[...(function* () { const w = document.createTreeWalker($('ag-view'), 4); while (w.nextNode()) yield w.currentNode; })()].filter(n => n.nodeValue.trim() && !n.parentElement.closest('pre,textarea,.no-i18n'))
      .map(n => n.nodeValue.trim()).filter(s => /\\b(the|and|with|your|of|it|is|not)\\b/i.test(s))"""
    js("openAgent().then(() => agGo('new'))")
    wait("!$('ag-new').hidden")
    ok("French: the form", (js(left), text("#ag-go")), ([], "Faire la copie et demander un plan"))
    P.size(390, 800)
    fill("ag-goal", "Répare l'étagère.")
    fill("ag-folder", "D:/travail/stock")
    wait("!$('ag-prev').hidden")
    wide = "[...document.querySelectorAll('#ag-view, .ag-page:not([hidden]), #ag-task > *, .ag-panel, .ag-main, .ag-q, .ag-file')].filter(e => e.scrollWidth > e.clientWidth + 1 && getComputedStyle(e).display !== 'inline').map(e => e.className + ' ' + e.id + ' ' + e.scrollWidth)"
    ok("French, narrow: what is copied", (js(left), js(wide)), ([], []))
    js("$('ag-go').click()")
    stage("approve")
    ok("French, narrow: the plan", (js(left), js(wide), "Il ne peut pas" in text("#ag-task")), ([], [], True))
    settled()
    js("[...document.querySelectorAll('#ag-task button.primary')].pop().click()")
    stage("working", "state.ag.t.steps > 5")
    ok("French, narrow: the work", (js(left), js(wide)), ([], []))
    stage("review", "document.querySelectorAll('.ag-file').length === 7")
    ok("French, narrow: the review", (js(left), js(wide), "Un test réussi ne prouve pas" in text("#ag-task")), ([], [], True))
    ok("no error, nothing asked from another place", (P.errors(), P.outside()), ([], []))
except Exception as e:                                                          # noqa: BLE001
    bad.append(repr(e))
    print("STOPPED:", repr(e)[:1500], "\n", P.errors()[:5], "\n", js("$('ag-task').textContent.slice(0, 600)") if P.p.poll() is None else "")
finally:
    P.close()
print("%d checks, %d failed" % (n, len(bad)))
sys.exit(1 if bad else 0)
