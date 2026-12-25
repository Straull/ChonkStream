#!/usr/bin/env python3
"""test_page_chats.py - nothing gets lost: chats, answers and waiting messages of the chat page.

    python tests/test_page_chats.py [scratch folder]

Runs the real web/chat.html in a headless Edge or Chrome (a new, empty profile in the scratch folder) against the stand-in
server web/dev/mock_server.py on 127.0.0.1, once with the workspace of the server and once with chats kept in the browser
only. A script added after the page's own acts as the user and as a second tab: answers that go on while another chat is
open, the message that waits, a save made from an old revision, a deleted chat, an engine that stops, incognito chats.
No model and no GPU. Python standard library only. Exit code 0 = all pass, 1 = a failure, 2 = no browser.
"""
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "web", "dev"))
sys.dont_write_bytecode = True

TEST = r"""
(async () => {
  const DISK = %DISK%, out = [];
  const check = (name, ok, more) => out.push([!!ok, (DISK ? "" : "browser only: ") + name, more === undefined ? "" : String(more).slice(0, 500)]);
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const until = async (fn, what, ms) => { for (let k = 0; k < (ms || 20000) / 25; k++) { if (fn()) return true; await sleep(25); } check("in time: " + what, false); return false; };
  const idle = () => until(() => !isBusy() && !state.saving.size, "the answer ends");
  const type = text => { $("input").value = text; $("input").dispatchEvent(new Event("input")); };
  const say = text => { type(text); $("btn-send").click(); };
  const stored = id => storeGetConversation(id);
  const get = async id => DISK ? (await (await fetch("/api/conversations/" + id)).json()) : stored(id);
  const count = async () => (await storeListConversations()).length;
  const row = title => Array.from($("conv-list").querySelectorAll(".conv-item")).find(r => r.querySelector(".conv-title").textContent.startsWith(title));
  const mark = title => { const r = row(title), m = r && r.querySelector(".conv-state"); return m ? m.textContent : ""; };
  const note = id => $(id).hidden ? "" : $(id).textContent;
  const press = (id, label) => { const b = Array.from($(id).querySelectorAll("button")).find(x => x.textContent === label); if (!b) return check("button " + label, false, note(id)); b.click(); };
  const last = c => c.messages[c.messages.length - 1];
  const leaves = () => !window.dispatchEvent(new Event("beforeunload", { cancelable: true }));
  // what a second tab does: it read the chat at some moment and saves its own version
  const otherTab = async (id, change) => { const c = JSON.parse(JSON.stringify(await get(id))); change(c); return storeUpdateConversation(id, c); };
  try {
    await until(() => state.booted && state.ready && state.activeConv, "the page starts");
    window.confirm = () => true;
    const alerts = [];
    window.alert = m => alerts.push(m);

    // ---- an answer goes on while another chat is open
    say("!think first question");
    await until(() => state.gen && state.gen.nTok > 5, "the answer starts");
    const A = state.activeConv;
    check("closing the page asks during an answer", leaves());
    check("the send button is out of the way while the field is empty", $("btn-send").style.display === "none" && $("btn-stop").style.display === "");
    await startNewChat();
    const B = state.activeConv;
    check("a new chat does not stop the answer", state.turn && state.turn.conv === A && !state.ctl.signal.aborted);
    check("the list marks the chat that is answering", mark("!think first") === "Answering", $("conv-list").textContent);
    check("the bar names it", note("run-note").includes("!think first question"), note("run-note"));
    check("no text of it in the open chat", !$("log").querySelector(".msg-wrap"), $("log").textContent.slice(0, 200));
    check("Esc in another chat does not stop it", (document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true })), !state.ctl.signal.aborted));

    // ---- one message waits, can be taken back, then goes out in its own chat
    say("second question");
    check("the message waits, visibly", state.queued && state.queued.conv === B && note("queue-note").includes("second question") && $("input").value === "", note("queue-note"));
    say("a third one");
    check("only one waits; the other stays in the field", $("input").value === "a third one" && state.queued.text === "second question");
    type("");
    press("queue-note", "Take back");
    check("taken back into the field", !state.queued && $("input").value === "second question" && note("queue-note") === "");
    $("btn-send").click();
    await openConversation(A.id);
    check("back in the chat that answers: the same object, the text so far", state.activeConv === A && $("log").querySelectorAll(".msg-wrap.assistant").length === 1);
    await until(() => /expert|engine/.test($("log").querySelector(".msg-wrap.assistant .reason-body").textContent), "the running text is shown again", 3000);
    check("the waiting message names its chat only when it is known", note("queue-note").includes("second question"));
    await startNewChat();                         // leaves both
    await until(() => B.nodes.length === 2 && !isBusy() && !state.saving.size, "both answers end", 40000);
    const sA = await get(A.id), sB = await get(B.id);
    check("the whole answer is in its chat", sA.nodes.length === 2 && sA.messages[1].content.startsWith("After a long thought: the answer is **42**.") && sA.messages[1].reasoning.length > 1000 && sA.messages[1].finish === "stop", JSON.stringify(sA).slice(0, 400));
    check("the waiting message and its answer are in theirs", sB.nodes.length === 2 && sB.messages[0].content === "second question" && sB.messages[1].content.startsWith("You said: *second question*"), JSON.stringify(sB).slice(0, 400));
    check("the third chat got nothing", state.activeConv.nodes.length === 0 && state.activeConv.id === "");
    check("both are marked as new answers", mark("!think first") === "New answer" && mark("second question") === "New answer", $("conv-list").textContent);
    check("closing the page asks nothing when all is saved", !leaves());
    await openConversation(B.id);
    check("the mark goes when the chat is opened", mark("second question") === "" && mark("!think first") === "New answer");

    // ---- in the same chat, after a branch
    say("same chat one");
    await until(() => state.gen && state.gen.nTok > 2, "it writes");
    type("same chat two");
    check("the button says that it waits", $("btn-send").style.display === "" && $("btn-send").textContent === "Send next", $("btn-send").textContent);
    $("btn-send").click();
    await until(() => state.activeConv.messages.length === 6 && !isBusy(), "both are answered");
    await idle();
    check("the messages follow each other", state.activeConv.messages.map(m => m.role[0]).join("") === "uauaua" && state.activeConv.messages[4].content === "same chat two");
    const q2 = state.activeConv.messages[2];
    await submitEdit(q2, "same chat one, edited");
    await idle();
    const sBr = await get(state.activeConv.id);
    check("branches are kept", sBr.nodes.length === 8 && sBr.messages.length === 4 && sBr.active_leaf === last(sBr).id, sBr.nodes.length + " " + sBr.messages.length);

    // ---- Stop ends only the running answer; the waiting one goes out
    say("!think stop me");
    await until(() => state.gen && state.gen.nTok > 5, "it writes");
    say("after the stop");
    $("btn-stop").click();
    await until(() => { const m = state.activeConv.messages; return m[m.length - 2].content === "after the stop" && last(state.activeConv).finish === "stop" && !isBusy(); }, "the waiting message is answered");
    await idle();
    check("the stopped answer is kept with its note", state.activeConv.messages.some(m => m.note === "Stopped."));

    // ---- a failed answer holds the waiting message back
    say("!errmid x");
    await until(() => state.gen, "it runs");
    say("held back");
    await until(() => state.queued && state.queued.paused, "it is held");
    check("the reason is shown", note("queue-note").includes("the answer before it failed"), note("queue-note"));
    press("queue-note", "Send now");
    await until(() => !state.queued && last(state.activeConv).content.includes("held back") && !isBusy(), "sent by hand");
    await idle();

    // ---- two tabs
    const id = state.activeConv.id;
    await otherTab(id, c => { c.title = "Renamed elsewhere"; delete c.messages; delete c.nodes; delete c.rev; for (const k of Object.keys(c)) if (k !== "title") delete c[k]; });
    say("after a rename");
    await until(() => state.gen, "it runs");
    await idle();
    let s = await get(id);
    check("a new name from elsewhere is no conflict and stays", !state.unsaved.size && s.title === "Renamed elsewhere" && state.activeConv.title === s.title && last(s).content.includes("after a rename"), s.title + " " + JSON.stringify([...state.unsaved.values()]));
    await otherTab(id, c => { c.system_prompt = "from the other tab"; });
    const before = JSON.stringify(await get(id)), n0 = await count();
    say("written too late");
    await until(() => state.unsaved.size, "the save is refused");
    await idle();
    check("a stale save: the message says so, the engine was not asked", note("save-note").includes("another tab") && last(state.activeConv).content === "written too late" && !state.activeConv.messages.some(m => m.role === "assistant" && m.content.includes("too late")), note("save-note"));
    check("the stored chat is as the other tab left it", JSON.stringify(await get(id)) === before);
    check("closing the page asks", leaves());
    await startNewChat();
    check("the unsaved version waits in the list", mark("Renamed elsewhere") === "Not saved", $("conv-list").textContent);
    await openConversation(id);
    check("and is opened as it was", last(state.activeConv).content === "written too late" && note("save-note") !== "");
    press("save-note", "Reload the saved chat");
    await until(() => !state.unsaved.size, "reloaded");
    check("reload: the other tab's version, the question back in the field", state.activeConv.system_prompt === "from the other tab" && $("input").value === "written too late" && note("save-note") === "" && JSON.stringify(await get(id)) === before);
    await otherTab(id, c => { c.system_prompt = "changed again"; });
    const before2 = JSON.stringify(await get(id));
    $("btn-send").click();
    await until(() => state.unsaved.size, "refused again");
    await idle();
    press("save-note", "Save this version as a copy");
    await until(() => !state.unsaved.size && !state.saving.size, "copied");
    s = await get(state.activeConv.id);
    check("copy: a new chat with everything, the other untouched", s.id !== id && s.title === "Copy: Renamed elsewhere" && last(s).content === "written too late" && s.settings.copy_of === id && await count() === n0 + 1 && JSON.stringify(await get(id)) === before2, s.title);

    // ---- changed elsewhere while the answer was written: the answer is not lost
    say("!think busy tab");
    await until(() => state.gen && state.gen.nTok > 5, "it writes");
    const C = state.activeConv;
    await otherTab(C.id, c => { c.system_prompt = "x"; });
    await startNewChat();
    await until(() => state.unsaved.size, "the save of the answer is refused", 40000);
    await idle();
    check("the answer is held, whole, and marked", last(C).content.includes("**42**") && mark(C.title) === "Not saved" && last(await get(C.id)).role === "user");
    await openConversation(C.id);
    check("opening it shows the answer", state.activeConv === C && $("log").textContent.includes("After a long thought"));
    press("save-note", "Save this version as a copy");
    await until(() => !state.unsaved.size && !state.saving.size, "copied");
    check("and it can be saved", last(await get(C.id)).content.includes("**42**"));

    // ---- deleted while it answers, here and elsewhere
    say("!think delete me");
    await until(() => state.gen && state.gen.nTok > 5, "it writes");
    const D = state.activeConv, nD = await count();
    say("for the deleted chat");
    await startNewChat();
    await deleteConversation(D.id);
    await idle();
    check("deleted by the user: stopped, gone, not made again", await count() === nD - 1 && !state.unsaved.size && !liveConv(D.id));
    check("its waiting message is kept, with the reason", state.queued && note("queue-note").includes("deleted"), note("queue-note"));
    press("queue-note", "Take back");
    check("and can be taken back", $("input").value === "for the deleted chat" && !state.queued);
    type("");
    say("deleted elsewhere");
    await idle();
    const E = state.activeConv;
    await storeDeleteConversation(E.id);
    say("one more");
    await until(() => state.unsaved.size, "the save fails");
    await idle();
    check("deleted elsewhere: said, and not made again by itself", note("save-note").includes("deleted elsewhere") && !(await storeListConversations()).some(c => c.id === E.id), note("save-note"));
    press("save-note", "Save this version as a copy");
    await until(() => !state.unsaved.size && !state.saving.size, "copied");
    check("the copy has all of it", (await get(state.activeConv.id)).messages.length === 3);

    // ---- saves of one chat that overlap do not refuse each other
    const F = state.activeConv;
    F.system_prompt = "1"; const p1 = persistConv(F); F.system_prompt = "2"; const p2 = persistConv(F);
    check("two quick saves", (await p1) === "ok" && (await p2) === "ok" && (await get(F.id)).system_prompt === "2");

    // ---- a chat of 1.2, without a number
    if (DISK) {
      await fetch("/mock/old");
      await openConversation("conv_old");
      check("a chat of 1.2 opens", state.activeConv.id === "conv_old" && state.activeConv.rev === undefined && state.activeConv.nodes.length === 2);
      say("go on");
      await until(() => state.gen, "it runs");
      await idle();
      const o = await get("conv_old");
      check("and saves with a number", o.rev === 2 && o.messages.length === 4 && !state.unsaved.size, JSON.stringify(o).slice(0, 300));
    }

    // ---- the engine stops during an answer
    if (DISK) {
      say("!think engine stops");
      await until(() => state.gen && state.gen.nTok > 5, "it writes");
      say("waits for nobody");
      await fetch("/mock/away?1");
      await until(() => state.unsaved.size && state.queued.paused, "the stop is noticed", 40000);
      const G = state.activeConv;
      check("the text so far is kept, and said to be unsaved", last(G).reasoning.length > 5 && note("save-note").includes("keep this page open") && last(G).noteBad, note("save-note") + JSON.stringify(last(G)).slice(0, 200));
      check("the waiting message is not sent to nobody", note("queue-note").includes("does not answer"), note("queue-note"));
      await fetch("/mock/away?0");
      await until(() => !state.unsaved.size, "saved when the engine is back");
      check("then it is saved without being asked", last(await get(G.id)).reasoning === last(G).reasoning && note("save-note") === "");
      press("queue-note", "Take back");
      type("");
    }

    // ---- incognito
    if (DISK) {
      say("!think normal one");
      await until(() => state.gen && state.gen.nTok > 5, "it writes");
      const H = state.activeConv, nH = await count();
      await startIncognito();
      check("an incognito chat does not stop another one", isIncognito(state.activeConv) && state.turn.conv === H);
      say("a secret question");
      check("its message waits", state.queued && state.queued.conv === state.activeConv);
      await until(() => state.turn && state.turn.conv === state.activeConv && state.gen && state.gen.nTok > 3, "its turn comes", 40000);
      check("the first one is saved whole", last(await get(H.id)).content.includes("**42**"));
      await openConversation(H.id);
      await idle();
      check("leaving it stops it and leaves nothing", !state.unsaved.size && await count() === nH && !JSON.stringify(await (await fetch("/api/conversations")).json()).includes("secret"));
      check("not in the list either", !$("conv-list").textContent.includes("secret"));
    }

    // ---- turns of several requests, left and opened again on the way
    await startNewChat();
    state.cmpArm = { a: { s: samplerFromFields(), label: "One" }, b: { s: samplerFromFields(), label: "Two" } };
    say("compare me");
    await until(() => state.gen && state.gen.nTok > 3 && state.cmpRunning, "the first of two");
    const K = state.activeConv;
    await startNewChat();
    await until(() => K.nodes.length === 2 && state.gen && state.gen.nTok > 3, "the second of two");
    await openConversation(K.id);
    check("both columns are shown", $("log").querySelectorAll(".cmp-col").length === 2, $("log").textContent.slice(0, 300));
    await idle();
    let k = await get(K.id);
    check("two answers side by side, the first chosen", k.nodes.length === 3 && k.active_leaf === k.nodes[1].id && $("log").querySelectorAll(".cmp-col").length === 2 && k.nodes[1].compare === k.nodes[2].compare);
    if (DISK) {
      say("!think early");
      await until(() => state.gen && state.gen.thinking, "it thinks");
      await earlyStopThinking();
      await idle();
      check("stop thinking: the answer follows", last(state.activeConv).content.includes("**42**") && last(state.activeConv).early_stop, JSON.stringify(last(state.activeConv)).slice(0, 300));
      $("s-maxt").value = 4000;                // a limit of the user's own: without one the page ends the thinking by itself
      say("!length " + "word ".repeat(12));
      await idle();
      const cut = last(state.activeConv), n1 = cut.content.length;
      check("cut by the length limit", cut.finish === "length");
      check("the note says what the limit counts and how to go on", cut.note.includes("(Longest answer, in the settings)") && cut.note.includes("This number counts the reasoning too. Continue "), cut.note);
      const going = continueAnswer(cut);
      await startNewChat();
      await openConversation(K.id);
      check("one bubble for the answer that goes on", $("log").querySelectorAll('.msg-wrap').length === state.activeConv.messages.length + 1, $("log").querySelectorAll('.msg-wrap').length);   // + the second column
      await going;
      check("continued in place", cut.continued === 1 && cut.content.length > n1 && last(await get(K.id)).content === cut.content);
      $("s-maxt").value = "";
    }
    await checkAnswer(last(state.activeConv));
    check("the self-check is saved", !!last(await get(K.id)).review.content);

    // ---- backup and restore
    if (DISK) {
      await fetch("/mock/attach");
      const saved = [];
      downloadText = (name, f) => saved.push([name, f]);
      $("btn-backup").click();
      check("the page says who can read the file, and what is not in it", /anyone who has it can read/.test($("bkp-modal").textContent) && /Incognito chats are not in it/.test($("bkp-modal").textContent));
      const wait = () => until(() => !state.transfer, "the transfer ends");
      $("bkp-save").click();
      check("closing the page asks during a transfer", leaves() && $("bkp-save").disabled);
      await wait();
      const n = await count(), txt = saved.length ? await saved[0][1].text() : "";
      check("one file with everything", saved.length === 1 && /^chonkstream-backup-\d{4}-\d\d-\d\d\.jsonl$/.test(saved[0][0]) && txt.split("\n").filter(l => l.startsWith('{"kind":"conversation"')).length === n && $("bkp-status").textContent.includes(n + " conversations, 0 projects, 1 attachment"), $("bkp-status").textContent);
      check("the damaged ones are named", $("bkp-status").textContent.includes("conv_<b>damaged") && !$("bkp-status").querySelector("b"), $("bkp-status").textContent);
      check("no secret of an incognito chat", !txt.includes("secret"));
      const old = JSON.stringify(await get("conv_old"));
      await backupRestore(new File([txt], "b.jsonl"));
      const list = await storeListConversations();
      check("restore: added, nothing changed", list.length === 2 * n && JSON.stringify(await get("conv_old")) === old && $("bkp-status").textContent.startsWith("Added: " + n + " conversations"), $("bkp-status").textContent);
      check("the list shows them", state.conversations.length === 2 * n);
      const twin = list.find(c => c.title === "Old" && c.id !== "conv_old");
      await openConversation(twin.id);
      check("a restored chat opens, with its attachment, as text from outside", state.activeConv.nodes.length === JSON.parse(old).nodes.length && state.activeConv.nodes[0].attachments[0].id !== "file_a" && (await getFileText(state.activeConv.nodes[0].attachments[0].id)) === "attached text" && untrustedSources(state.activeConv).some(u => u.kind === "import"), [state.activeConv.nodes.length, state.activeConv.nodes[0].attachments[0].id, await getFileText(state.activeConv.nodes[0].attachments[0].id), JSON.stringify(untrustedSources(state.activeConv))].join(" | "));
      for (const [what, bad, says] of [["cut", txt.slice(0, txt.length - 100), "incomplete"], ["changed", txt.replace("old question", "new question"), "checksum"], ["foreign", "hello", "not a backup"]]) {
        await backupRestore(new File([bad], "x.jsonl"));
        check("a file that is " + what + " is refused", $("bkp-status").textContent.startsWith("Nothing was restored: ") && $("bkp-status").textContent.includes(says) && await count() === 2 * n, $("bkp-status").textContent);
      }
      const stopped = backupRestore(new File(["x".repeat(100000)], "x.jsonl"));
      $("bkp-stop").click();
      await stopped;
      check("a restore can be stopped", $("bkp-status").textContent === "Stopped." && !state.transfer && !$("bkp-save").disabled, $("bkp-status").textContent);
      closeModal("bkp-modal");
    }

    // ---- a tool question for a chat that is not open names the chat
    if (DISK && toolsAvailable()) {
      await startNewChat();
      state.toolsOn = true;
      say("!web from the first chat");
      await until(() => state.gen, "it runs");
      await startNewChat();
      await until(() => !$("u-ask").hidden, "the question");
      check("the question names its chat", !$("apr-chat").hidden && $("apr-chat").textContent.includes("!web from the first chat"));
      state.aprResolve("deny");
      await idle();
      state.toolsOn = false;
    }
    check("no error box", !alerts.length, alerts.join(" | "));
    check("no error in the page", !window.TESTERR.length, window.TESTERR.join(" | "));
  } catch (e) { check("the test ran to the end", false, e && e.stack); }
  await plainFetch("/mock/result", { method: "POST", body: JSON.stringify(out) });
})();
"""


def run(exe, base, disk):
    import importlib
    import mock_server
    mock = importlib.reload(mock_server)              # its state is empty again
    work = tempfile.mkdtemp(prefix="nc_page_chats_", dir=base)
    done = threading.Event()
    result = []
    away = [False]
    route = mock.H.route

    def test_route(self, method):
        if self.path == "/mock/result":
            result.extend(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send(200, {})
            done.set()
        elif self.path.startswith("/mock/away"):
            away[0] = self.path.endswith("1")
            self.send(200, {})
        elif away[0]:
            self.close_connection = True              # no answer at all, as when the program is gone
            self.connection.close()
        elif self.path == "/mock/attach":
            old = mock.STATE["conversations"]["conv_old"]
            old["nodes"][0]["attachments"] = old["messages"][0]["attachments"] = [{"id": "file_a", "name": "a.txt", "is_text": True, "size": 13}]
            mock.STATE["files"]["file_a"] = {"meta": {"id": "file_a", "name": "a.txt", "mime_type": "text/plain", "size": 13, "is_image": False, "is_text": True, "created_at": 1}, "data": b"attached text"}
            mock.STATE["left_out"] = [{"kind": "conversation", "id": "conv_<b>damaged", "reason": "the file is damaged"}]
            self.send(200, {})
        elif self.path == "/mock/old":
            m = [{"id": "n_1", "role": "user", "content": "old question", "parent": None}, {"id": "n_2", "role": "assistant", "content": "old answer", "parent": "n_1"}]
            mock.STATE["conversations"]["conv_old"] = {"id": "conv_old", "title": "Old", "project_id": "", "messages": m, "nodes": m, "active_leaf": "n_2",
                                                       "settings": {}, "file_ids": [], "created_at": 1, "updated_at": 1}
            self.send(200, {})
        else:
            route(self, method)

    mock.H.route = test_route
    sleep = time.sleep

    class Clock:                                       # the running answer is cut when the server is away
        def __getattr__(self, k):
            return getattr(time, k)

        def sleep(self, s):
            sleep(s)
            if away[0]:
                raise ConnectionResetError
    mock.time = Clock()
    with open(os.path.join(ROOT, "web", "chat.html"), encoding="utf-8") as f:
        page = f.read()
    cut = page.rindex("</script>") + len("</script>")
    head = '<script nonce="__NC_NONCE__">window.TESTERR=[];addEventListener("error",e=>TESTERR.push(e.message));addEventListener("unhandledrejection",e=>TESTERR.push(String(e.reason&&e.reason.stack||e.reason)));</script>'
    at = page.index("<script nonce")
    test = '\n<script nonce="__NC_NONCE__">' + TEST.replace("%DISK%", "true" if disk else "false", 1) + "</script>"
    path = os.path.join(work, "page.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(page[:at] + head + page[at:cut] + test + page[cut:])
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    sys.argv = ["mock_server.py", "--port", str(port), "--page", path, "--tps", "120"] + ([] if disk else ["--no-workspace", "--no-tools"])
    threading.Thread(target=mock.main, daemon=True).start()
    time.sleep(0.5)
    p = subprocess.Popen([exe, "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check", "--disable-background-networking",
                          "--disable-component-update", "--disable-sync", "--disable-extensions", "--lang=en-US", "--accept-lang=en-US",
                          "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1", "--remote-debugging-port=0", "--user-data-dir=" + os.path.join(work, "profile"),
                          "http://127.0.0.1:%d/" % port], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        if not done.wait(240):
            result.append([False, "the page did not finish the test", ""])
    finally:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        p.wait(20)
        time.sleep(0.5)
        shutil.rmtree(work, ignore_errors=True)
    return result


def main():
    browsers = [os.path.join(os.environ.get(v, ""), p) for v in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA")
                for p in (r"Microsoft\Edge\Application\msedge.exe", r"Google\Chrome\Application\chrome.exe")]
    exe = next((b for b in browsers if os.path.isfile(b)), None)
    if not exe:
        print("no Edge or Chrome found")
        return 2
    base = sys.argv[1] if len(sys.argv) > 1 else tempfile.gettempdir()
    os.makedirs(base, exist_ok=True)
    res = run(exe, base, True) + run(exe, base, False)
    bad = [x for x in res if not x[0]]
    for ok, name, more in bad:
        print("  FAIL", name, "|", more.encode("ascii", "replace").decode())
    print("%d checks, %d failed\nALL: %s" % (len(res), len(bad), "FAIL" if bad else "PASS"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
