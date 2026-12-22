# Incognito, forgetting, retention, changed files, reading companion

Three groups of features of the chat page and of `nc serve`. The tokens of a normal request do not change.

## Files that changed since they were loaded

The page remembers the SHA-256 of every text file and folder you load, in a message or in the library. When a file is different on
the disk later, the page says "4 files changed since loading", lists them, and offers to reload them. It never reloads anything by
itself. It looks when you open the conversation, when you come back to the window, and when you press "Check...".

**How the page finds the files again.** A browser tells a page the names of files, not where they are.

1. If the files lie in a folder of the tool settings (Tools, "Folders the tools may use"), the server finds them there and compares
   them. This is the comfortable way. It needs the tools to be on.
2. Else, in Chrome and Edge, "Choose a folder..." gives the page access to that folder. The browser may ask again after a restart.
3. Else the page says that it cannot tell. "Choose the folder or the files again..." compares them.

**Two ways to reload, each with its cost in tokens:**

| way | what is read | what stays valid |
|---|---|---|
| add the new versions to your next message | only the changed files | everything read before. The old versions stay in the context too, and the model is told that the new ones replace them |
| replace them in the conversation | the whole conversation again, except what the prompt cache holds | nothing after the first changed file: the engine cannot go back to an earlier point. Earlier answers stay as they were written |

A conversation on a library document can only use the first way. For a clean copy, load the folder into the library again. New files in
a folder are not reported, only those that were loaded. Images, project files and files loaded before this version are not compared.

## Incognito

"Incognito" starts a conversation that exists only in the open page. On this computer nothing is written about it:

- no entry in the chat list, no attachment file, no fork or summary on the disk;
- no snapshot and no prompt cache entry of its state (saving one is refused with 409 `incognito`);
- no line in the request log, also with `--log-content`;
- no recorded run, and it is never put aside on the disk when a job takes the engine: it is read again after the job;
- tools are off in it, because every tool call is logged.

The answers are the same as in a normal chat. When you leave the conversation or close the page, the engine drops it from its state.
The conversation cannot be opened again. An export you ask for is a file like any other.

What remains: the numbers in memory until they are overwritten or the server stops, the page file of Windows if the system swaps, the
counters of `/metrics` (totals), and the expert usage statistics (how often each part of the model was used, no text). Browser
extensions and other programs can still read the page.

Programs use the field `"incognito": true` of `POST /v1/chat/completions`.

## Forget this conversation

The cross in the chat list opens the list of everything that was made from the conversation, before anything is deleted:

- its messages in all branches, and its attachments that nothing else uses;
- the state in the engine's memory, its prompt cache entries, its library snapshots (you can keep one);
- its lines in the tool log, the network log, the sandbox log and the request log, and the record of its outside texts;
- its recorded runs, and its recordings of the internals API when the program named the conversation;
- not ticked, for you to add: copies (forks, compact copies, summaries), jobs forked from its recorded runs, and the book it is about.

The page also lists what stays: a library document the conversation started from, files shared with another chat, files the model
wrote in your folders, a search index (it is made from your folder, not from the chat), exports, usage counters.

After the deletion the server searches the data folder for files that still name the conversation, and reports them with everything
that could not be deleted (for example a file in use).

**Deleting is not erasing.** An SSD keeps old data for a while, and Windows can hold copies: backups, shadow copies, the page file.
Only an encrypted disk (BitLocker, device encryption) protects deleted data.

Snapshots, cache entries and log lines made before this version do not name their conversation. They are recognised by their text or by
the hash of an answer. A very short old chat may not be recognised.

## Retention rules

Settings, "Privacy and retention...": a number of days per kind of data. 0 means for ever, and every rule is off at first.

| kind | age counted from |
|---|---|
| conversations, with everything made from them | the last change |
| uploaded files that no chat uses | the upload |
| library snapshots | the day they were saved |
| prompt cache | the last use |
| tool, network and sandbox logs; request log | each line |
| recorded runs | the last step; the run of a job that still works stays |
| jobs that have ended | their end |
| recordings of the internals API | the end of the answer |

"What would be deleted now?" shows the effect without deleting. The star in the chat list protects a conversation. The rules run one
minute after the start of the server, then every six hours. They are kept in `<data>\retention.json`; if that file cannot be
understood, nothing is deleted.

## Reading companion

"Reading" loads a book or a course (`.txt`, `.md` or `.epub`, at most 16 MB of text), finds its chapters, and asks where you are: the end
of a chapter, or the last words you read. A conversation about the book then knows the text up to that point.

- **The text after your position is never given out.** The server refuses it (403 `after_position`), so it can be in no prompt and no
  summary. It is not searched by "Search all" either. Titles of unread chapters are hidden until you ask for them.
- **Moving forward reads only the new part.** It comes with your next message; what was read before stays in the engine.
- The card above the conversation shows the position. Going back is possible, but a conversation that has read further keeps what it
  read: start a new one.
- Tools and search sources are off in such a conversation, because they could read ahead.
- **The model may know a famous book from its training.** It is told not to reveal what comes later, but nothing can guarantee that.
- When no chapters are found, the book is cut into parts of about 16 KB; use the last words you read. Protected `.epub` files cannot be
  read.

Books are kept in `<workspace>\books\`.

## API

All `/api/` routes need the token of the running server (see `security.md`).

| route | what it does |
|---|---|
| `POST /v1/chat/completions` `"incognito":true` | writes nothing about the request to the disk |
| `POST /v1/chat/completions` `"conversation":"ID"` | names the conversation in what is saved from it, so that "forget this" finds it |
| `POST /api/sessions` `"sources_json":"..."` | with `messages`: a text kept in the sidecar (the page puts the fingerprints of the files there) |
| `POST /api/privacy/forget` `{"conversation":ID}` | the list; with `"delete":true` it deletes. `skip` and `also` are lists of item keys |
| `POST /api/privacy/release` `{}` | the engine drops an incognito conversation now |
| `GET`, `PUT /api/privacy/retention`, `POST /api/privacy/retention/run` | the rules; `{"dry_run":true}` deletes nothing |
| `/api/books`, `/api/books/{id}`, `/api/books/{id}/text?from=&to=` | books, position, the text up to it |
| `POST /api/context/locate`, `check`, `read` | loaded files compared with the folders of the tool settings |

`DELETE /api/conversations/{id}` still deletes only the conversation and its attachments.

## For developers

- **A part of the server that starts to keep something made from a conversation must add a Keeper** (`src/server/privacy.h`: find, erase,
  expire). Until then only the final search reports its files. `src/runs/routes.inc` has the keepers of the recorded runs and the jobs.
- `t_context` checks the three parts without a model. Its canary test fills every store and requires the word to be nowhere in the data
  folder after "forget this".
