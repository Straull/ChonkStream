#!/usr/bin/env python3
"""test_page_lock.py - the chat page of a server that is open to other computers (src/server/remote.h).

    python tests/test_page_lock.py [scratch folder] [--shots] [--server build/t_server.exe]

Runs the real web/chat.html in a headless Edge or Chrome (tests/page_browser.py) against the stand-in server, which binds to 127.0.0.1
only. The browser is told that "desk.test" is 127.0.0.1: a page opened by that name counts as another computer, and it is an
insecure page for the browser, as over a network. --server: the real server with a made-up generator, in place of the stand-in one.
No model and no GPU. Python standard library only. Exit code 0 = all pass, 1 = a failure, 2 = no browser.
"""
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
import page_browser                                                             # noqa: E402

KEY = "k7qm2-xvd9r-anhf4-tw3pe-b6sjz"
bad, n = [], 0


def ok(what, got, want=True):
    global n
    n += 1
    if got != want:
        bad.append(what)
        print("FAIL", what, "\n   got ", repr(got)[:900], "\n   want", repr(want)[:900])


def main():
    argv = sys.argv[1:]
    server = os.path.abspath(argv.pop(argv.index("--server") + 1)) if "--server" in argv else ""
    args = [a for a in argv if not a.startswith("--")]
    scratch, shots = args[0] if args else tempfile.gettempdir(), "--shots" in argv
    exe = page_browser.find_browser()
    if not exe:
        print("no Edge or Chrome found")
        return 2
    os.makedirs(scratch, exist_ok=True)
    root = page_browser.ROOT

    def start(families, name, **kw):
        if not server:
            return page_browser.Page(exe, scratch, args=["--key", KEY, "--network", families], name=name, **kw)
        with socket.socket() as k:
            k.bind(("127.0.0.1", 0))
            port = k.getsockname()[1]
        data = tempfile.mkdtemp(prefix="nc_lock_", dir=scratch)
        srv = subprocess.Popen([server, "--demo", str(port), "120", os.path.join(root, "web", "chat.html"), data.replace("/", "\\"), families],
                               env=dict(os.environ, NC_API_KEY=KEY), stdout=subprocess.DEVNULL)
        time.sleep(1)
        p = page_browser.Page(exe, scratch, name=name, page=("http://%s:%d/" % (name, port), srv), **kw)
        p.data = data
        return p

    def shot(p, name, **size):
        if not shots:
            return
        if size:
            p.size(size["w"], size["h"], 2 if size["w"] < 500 else 1)
        time.sleep(0.3)
        p.shot(os.path.join(scratch, name + ".jpg"))

    def end(p):
        p.close()
        if server:
            shutil.rmtree(p.data, ignore_errors=True)
    locked = "typeof state !== 'undefined' && !$('lock').hidden"
    bar = "$('net-bar').hidden ? '' : $('net-bar').textContent"

    def type_key(p, k):
        p.js("$('lock-key').value = %s; $('lock-key').focus(); 0" % json.dumps(k))
        p.key("Enter", "Enter", 13, "\r")

    # ---- another computer, nothing opened besides the model
    p = start("none", "desk.test")
    try:
        p.open(locked)
        ok("the question for the key stands alone", p.js("[document.activeElement.id, $('app').inert, state.booted === true, document.querySelector('meta[name=\"nc-token\"]').content, isSecureContext]"), ["lock-key", True, False, "", False])
        ok("it says that the connection is not encrypted", "not encrypted" in p.js("$('lock-note').textContent"))
        shot(p, "lock_light")
        shot(p, "lock_narrow", w=360, h=700)
        p.size(1400, 900)
        type_key(p, "not-the-key-of-this-engine")
        ok("a wrong key", p.wait("$('lock-say').textContent"), "Wrong key.")
        type_key(p, "wrong-key-é")
        ok("a key that no header can carry", p.wait("$('lock-say').textContent"), "Wrong key.")
        for i in range(5):
            p.js("$('lock-say').textContent = ''; 0")
            type_key(p, "guess-%d-of-somebody" % i)
            p.wait("$('lock-say').textContent")
        type_key(p, KEY)
        ok("after six wrong keys even the right one waits", p.wait("/Too many/.test($('lock-say').textContent)"))
        time.sleep(2.2)
        type_key(p, KEY)
        ok("the right key", p.wait("$('lock').hidden && state.booted && state.ready && !$('app').inert"))
        ok("the line stays", p.js(bar), "The engine runs on another computer. Open to you: the model. Not encrypted, not made for the internet.")
        ok("closed parts do not show", p.js("['btn-library','btn-books','btn-tools','btn-runs','s-bkp-f','s-ret-f','btn-agent','ag-chip'].map(x => $(x).hidden)"), [True] * 8)
        if not server:                                    # the made-up server has no such route at all
            ok("and nothing opens the agent mode", p.js("apiReq('GET', '/api/agent/tasks').then(() => 'open', e => e.code)"), "closed_to_remote")
        ok("own chats stay in the browser", p.js("[state.workspaceApi, $('storage-mode').textContent, /closed to you/.test($('storage-mode').title)]"), [False, "Browser storage only", True])
        p.js("$('input').value = 'hello from the sofa'; $('input').dispatchEvent(new Event('input')); $('btn-send').click(); 0")
        ok("a chat works", p.wait("!isBusy() && state.activeConv && state.activeConv.messages.length === 2 && state.activeConv.messages[1].content.length > 3 && !state.saving.size"))
        ok("a private route says that it is closed", p.js("apiReq('GET', '/api/conversations').then(() => 'open', e => [e.code, /Closed to other computers/.test(e.message)])"), ["closed_to_remote", True])
        ok("copying works without navigator.clipboard", p.js("(async () => { let got = ''; document.addEventListener('copy', () => { got = document.activeElement.value; }, { once: true }); await clipWrite('copied text'); return [navigator.clipboard === undefined, got]; })()"), [True, "copied text"])
        p.js("$('btn-search-all').click(); $('fs-q').value = 'x'; runSearch()")
        ok("the search says so too", p.js("/Closed to other computers/.test($('fs-status').textContent)"))
        p.key("Escape", "Escape", 27)
        shot(p, "remote_light")
        p.cmd("Page.reload")
        time.sleep(0.5)
        ok("the key is remembered", p.wait("typeof state !== 'undefined' && state.booted && state.ready && $('lock').hidden"))
        ok("the chat is still in this browser", p.js("state.activeConv.messages.length"), 2)
        p.js("$('s-key').value = 'an old key of this browser'; savePrefs(); 0")
        time.sleep(1)
        ok("a key that is no longer right brings the question back", p.wait(locked) and p.js("/not the right one/.test($('lock-say').textContent)"))
        time.sleep(3)                                     # the seventh wrong key: a pause of two seconds
        type_key(p, KEY)
        ok("and the page goes on where it was", p.wait("$('lock').hidden && state.activeConv.messages.length === 2 && document.activeElement.id === 'input'"))
        ok("nothing was loaded from elsewhere", p.outside(), [])
        log = [x for x in p.errors() if not any(s in x for s in ("status of 401", "status of 403", "status of 429", "Cross-Origin-Opener-Policy"))]
        ok("no error in the console", log, [])
    finally:
        end(p)

    # ---- another computer, some parts opened; French, dark, narrow
    p = start("chats,tools,snapshots", "desk.test")
    try:
        p.open(locked)
        p.dark(True)
        p.js("localStorage.setItem('nc.lang', 'fr'); localStorage.setItem('nc.rpane', 'false'); 0")
        p.cmd("Page.reload")
        time.sleep(0.5)
        p.wait(locked)
        ok("the question in French", p.js("[$('lock-title').textContent, $('lock-go').textContent]"), ["Ce moteur tourne sur un autre ordinateur", "Ouvrir"])
        shot(p, "lock_fr_dark", w=360, h=700)
        p.js("$('lock-key').value = %s; $('lock-go').click(); 0" % json.dumps(KEY))
        ok("opened with the button", p.wait("$('lock').hidden && state.booted && state.ready"))
        ok("the line names what is open", p.js(bar), "Le moteur tourne sur un autre ordinateur. Ouvert pour vous\u00a0: le modèle, ses discussions et fichiers, les outils, la bibliothèque et les instantanés. Non chiffré, pas fait pour internet.")
        ok("open parts show, closed ones do not", p.js("[state.workspaceApi, $('btn-library').hidden, $('btn-tools').hidden, $('btn-runs').hidden, $('s-bkp-f').hidden]"), [True, bool(server), not p.js("!!(state.features.tools)"), True, True])      # the made-up generator has no library
        ok("narrow: nothing is wider than the window", p.js("document.documentElement.scrollWidth <= innerWidth"))
        shot(p, "remote_fr_dark", w=360, h=700)
        p.js("$('input').value = 'bonjour'; $('input').dispatchEvent(new Event('input')); $('btn-send').click(); 0")
        ok("a chat is saved there", p.wait("!isBusy() && !state.saving.size && state.activeConv.id && state.activeConv.messages.length === 2 && !state.unsaved.size"))
        p.js("openTools()")
        ok("the settings of the tools are closed", p.wait("/Fermé aux autres ordinateurs/.test($('tl-unavail').textContent) && /Fermé aux autres/.test($('tl-mcp').textContent) && $('tl-server').hidden"))
        ok("no request elsewhere", p.outside(), [])
    finally:
        end(p)

    # ---- the computer itself
    p = start("tools", "127.0.0.1")
    try:
        p.open(locked)
        ok("here too the key is asked, in other words", p.js("[$('lock-title').textContent, /encrypted/.test($('lock-note').textContent)]"), ["This engine asks for its key", False])
        shot(p, "lock_here")
        type_key(p, KEY)
        ok("the key", p.wait("$('lock').hidden && state.booted && state.ready"))
        ok("the line says what is open", p.js(bar), "Open to the network. With the key, other computers can use the model, and also: tools. Not encrypted, not made for the internet.")
        ok("everything is there as before", p.js("[state.workspaceApi, $('btn-library').hidden]"), [True, bool(server)])
        ok("its own chats", p.js("apiReq('GET', '/api/conversations').then(() => 'open', e => e.message)"), "open")
        shot(p, "local_light")
    finally:
        end(p)

    # ---- a server for this computer only: nothing of all this
    p = page_browser.Page(exe, scratch)
    try:
        p.open()
        ok("no line, no question", p.js("[$('net-bar').hidden, $('lock').hidden, state.access, $('app').inert]"), [True, True, None, False])
    finally:
        p.close()
    print("%d checks, %d failed\nALL: %s" % (n, len(bad), "FAIL" if bad else "PASS"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
