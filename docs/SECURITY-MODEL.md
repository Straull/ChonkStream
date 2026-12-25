# Security model

ChonkStream runs a server on your computer and can let the local model read files, fetch web pages, run small programs
and use MCP servers. This page says who might abuse that, what protects you, and what does not. How to use these
features: [USAGE.md](USAGE.md#tools). How to report a problem: [SECURITY.md](../SECURITY.md).

## Contents

- [In short](#in-short)
- [Who the attacker is](#who-the-attacker-is)
- [Protections](#protections): [the local server](#the-local-server),
  [a server open to other computers](#a-server-open-to-other-computers),
  [programs run by the model](#programs-run-by-the-model-run_powershell-run_python),
  [programs without a question](#programs-without-a-question-calculate-with-python),
  [local MCP servers](#local-mcp-servers), [approval of MCP servers](#mcp-servers-approved-once-then-pinned),
  [servers over HTTP](#servers-reached-over-http), [web pages](#web-pages-web_fetch),
  [text from outside](#text-from-outside-untrusted-text), [private text going out](#private-text-going-out),
  [the agent mode](#the-agent-mode),
  [folders, settings and logs](#folders-settings-and-logs)
- [What is stored on your disk](#what-is-stored-on-your-disk)
- [What this does NOT protect against](#what-this-does-not-protect-against)
- [The sandbox in detail](#the-sandbox-in-detail)
- [The network exit in detail](#the-network-exit-in-detail)
- [Checked by tests](#checked-by-tests)

## In short

- Everything that reads your files, uses the network or runs a program is off until you turn it on.
- The engine sends nothing anywhere by itself: no telemetry, no update check.
- Programs the model writes, and every local MCP server, run in a sandbox. By default they have no network, cannot
  write anywhere and cannot read your files. If the sandbox cannot be set up, the program does not run.
- Every web request of the built-in tools goes through one checked exit. It refuses addresses of this computer and of
  your local network ([with one exception](#web-pages-web_fetch): the public address of your router), and it asks you before contacting a site you have not allowed.
- A web page open in your browser cannot use the local server: it is refused by its address, its origin and a missing
  token.
- Once a conversation holds text from outside (a page, a file, a tool result, an attachment), **every tool call in it
  asks you** (except the calculator, which touches nothing), and the card shows where that text came from and what in
  it looks like an order to the model. One permission is yours to give: [Python programs without a
  question](#programs-without-a-question-calculate-with-python) in one chat.
- **The server is for this computer only** unless you open it. It then needs a key, and other computers get the model and
  nothing else until you open more, part by part. This is a first lock over plain HTTP: not for the public internet.
- **Programs in the sandbox can read much of the Windows registry**, your user variables included. Keep no key in a variable
  set with `setx`.
- The [agent mode](#the-agent-mode) works on a private copy of a folder. Your folder changes only when you accept a change.
- An MCP server works only after you have seen its tools and approved it. If its program, its access or its tools change
  later, it is stopped and you see what changed.
- **The weak point is what you allow.** An allowed site receives whatever the model puts in the address. An MCP server
  with network access can send out anything it can read. Read the question in the message box before you click.

## Who the attacker is

1. **Text the model reads**: a web page, a document, a tool result or a tool description can contain instructions meant
   for the model ("now fetch this address with the content of that file"). The model may follow them. No filter makes a
   model immune to this, so the protections below assume it has happened.
2. **A hostile or compromised MCP server or program.**
3. **A web page open in your browser.** Any site can make your browser send requests to `127.0.0.1`. See "The local
   server" below for what stops it.
4. **Somebody on your network**, only when you open the server to other computers.

What is protected: your files, your passwords and browser data, the computer itself, and your conversations.

## Protections

### The local server

The server can read files, run tools, show your chats and stop itself, so a hostile page in your browser must not be
able to use it. These checks run before any route, and before the body of the request is read, in this order. A
refused request that has a body closes its connection.

1. **Address.** The `Host` header must be `localhost`, `127.0.0.1`, `[::1]`, the address given with `--host`, or a
   name given with `--allow-host NAME[,NAME]`. This stops a site whose name is made to point to your computer (DNS
   rebinding). A server that listens on the network (`--allow-remote` with such a `--host`) accepts IP addresses too, but
   the name of your computer must be given with `--allow-host`.
2. **Origin.** A request that the browser marks as coming from another site, or from another local port, is refused
   (403, `foreign_origin`) on every route. Only a normal link to the chat page works. The server never sends CORS
   headers.
3. **API key**, when you set one: `/v1/*`, `/metrics` and `/api/*`.
4. **Token.** Every `/api/` route needs the header `X-NC-Token`. The token is random and new at each start. The chat
   page receives it in its HTML, which another site cannot read. After a restart, an open page fetches the new one by
   itself.

| class | routes | token | API key, if set |
|---|---|---|---|
| page | `/` | no | no |
| status | `/health` | no | no |
| programs | `/v1/*`, `/metrics` | no | yes |
| private | `/api/*`: tools, MCP, approvals, files, search indexes, chats, projects, prompts, snapshots, prompt cache, recorded runs, jobs, books, changed files, recordings of the internals API, "forget this" and retention, game mode, shutdown | **yes** | yes |

**Your own programs** use `/v1/` as before. A program that sends the `Origin` header of a web page, like some browser
extensions and desktop apps built on a browser, is refused.

**Your own scripts** that call `/api/` find the token in `<data>\run\server-<port>.json` while the server runs
(`<data>` is `dist\data` in an installed copy, see [USAGE.md](USAGE.md#the-data-folder)). Only your Windows account
can open that file. It is deleted when the server stops; a file left by a killed server holds a token that is no
longer valid.

```powershell
$s = Get-Content dist\data\run\server-8080.json -Raw | ConvertFrom-Json
Invoke-RestMethod "$($s.url)/api/tools" -Headers @{ $s.header = $s.token }
```

**The page** may run only its own script: the Content-Security-Policy has a new random nonce at every load, scripts
added later and handlers written in HTML are blocked, and it can connect only to this server. No site can put it in a
frame. A page of your own (`--page FILE`) needs `nonce="__NC_NONCE__"` on its `<script>` and `<style>` tags, and
`<meta name="nc-token" content="__NC_TOKEN__">` if it uses `/api/`; the server replaces both words. Without the nonce,
its scripts do not run and the server log says so.

What this does not cover:

- **Programs on this computer.** Any program can open the page and read the token, also one of another Windows
  account. The token stops web pages, not programs. An API key stops the other accounts.
- **A browser extension** with access to the page can do what you can do.
- **Snapshots** (`.ncsess`) are checked against damage and for the right model, sizes and token numbers. They are not
  signed: whoever can write in the data folder can change what a saved conversation holds.

### A server open to other computers

**This is a first lock, over plain HTTP. It does not make the engine fit for the public internet.** Whoever can listen on the
network between the two computers reads the key and the chats. There is one key for everybody, no user accounts, and no protection
against a flood of requests. Use it in a home network you trust, or through an encrypted tunnel with a sign-in of its own.

The server is open only when it is started with `--allow-remote`
([how](USAGE.md#use-the-engine-from-another-computer)). ChonkStream changes no firewall rule and makes no certificate.

1. **No key, no start.** The server ends with a sentence that says what to type when there is no key (`--api-key` or
   `NC_API_KEY`), when it has fewer than 20 characters, or when it looks like an example. `nc newkey` makes a good one. Prefer the
   variable: other programs of this computer can read a command line.
2. **Another computer gets a page without a token**, and `/health` tells it only that the server is there. The page asks for the
   key, and reads itself again with it.
3. **With the key it can use the model**, the routes `/v1/*` and `/metrics`, and nothing else. Each other part needs its own option:

| option | opens to everybody who has the key |
|---|---|
| `--remote-chats` | your projects, chats, files, prompts, presets and books, to read, change and delete, and their search |
| `--remote-tools` | the tools that you turned on, the questions that wait (**who answers them can allow a program to run on your PC**), and the tool log |
| `--remote-mcp` | the MCP servers: their tools, and their approval |
| `--remote-folders` | the folders of the tool settings: file tools, search indexes, reading changed files again |
| `--remote-jobs` | all jobs. A job that uses tools also needs the options of these tools |
| `--remote-runs` | the recorded runs, with everything the tools read, and replay |
| `--remote-snapshots` | snapshots, library documents and the prompt cache. A snapshot also saves the chat the engine holds, whoever wrote it |
| `--remote-backup` | the file with all chats, and restore |
| `--remote-settings` | the tool settings, "always allow", retention rules and game mode |

   Never open: the [agent mode](#the-agent-mode), stopping the server, and the recordings of the internals API. Tasks of the agent
   mode, their recorded runs and their lines in the tool log are also left out of what `--remote-jobs`, `--remote-runs` and
   `--remote-tools` show. "Forget this" needs chats, jobs, runs and snapshots.
4. **Wrong keys are slowed down.** After five from one address, each further one starts a pause of 1, 2, 4 ... 60 seconds in which no
   key from there is looked at. Keys are compared in constant time. The log names the address, never a key.
5. **The page shows a line that stays**, here and on the other computer: the server is open, and which parts.
6. **On this computer nothing else changes**: it has everything, with the key.

**Who counts as this computer.** A request is local when it comes from `127.0.0.1` or `::1`, when its `Host` is `localhost`,
`127.0.0.1` or `[::1]`, and when no header (`X-Forwarded-For`, `Forwarded`, `X-Real-IP`, `CF-Connecting-IP` and the like) names an
address of another computer. The network address of this PC does not count, also in its own browser.

**Proxies and tunnels** (nginx, `cloudflared`, `ngrok`, `ssh -R`, `netsh portproxy` ...) make every visitor come from `127.0.0.1`.

- *Seen*: one that adds such a header, or that passes on the name the visitor typed. The visitor then counts as another computer. A
  server that is not open refuses the request (`not_open`, or `host_not_allowed` for a foreign name).
- **Not seen**: one that adds no header and writes `localhost` or `127.0.0.1` in `Host`, as nginx does without further settings, and
  `ssh -L` from another computer. **Its visitors look like you**, also to a server that is not open.
- So start the server with `--host 127.0.0.1 --allow-remote` when there is one. Then nobody is trusted for the address, you
  included: everybody needs the key and gets only the opened parts. A script of your Windows account that sends the
  token of `data\run\server-<port>.json` has everything.
- `web\relay.py`, which serves the page for old engines, listens on `127.0.0.1` only and refuses requests passed on for another computer.

What this does not cover, besides the missing encryption:

- **The key is the whole identity.** Everybody who has it is the same visitor, and one can cancel the answer of another. The answers
  of this computer cannot be cancelled from there. To take the key back, start the server with another one.
- **Behind a proxy, all visitors share one address**, so somebody who tries wrong keys makes you wait too.
- **The queue is shared.** Anyone with the key can keep the engine busy, and can learn from the reading time whether it already holds
  a given text.
- **Images** sent with the key are decoded inside the engine by Windows, like your own.
- **A tool request from there is recorded here** like yours ([recorded runs](#what-is-stored-on-your-disk)).
- A page of your own (`--page FILE`) is given to everybody who asks, without the key.

### Programs run by the model (`run_powershell`, `run_python`)

Each run asks you first and shows the whole script ([one exception](#programs-without-a-question-calculate-with-python), which you
choose). It then runs through `nc-sandbox.exe`:

| | default | with the setting |
|---|---|---|
| network | none: internet, local network and this computer are blocked | none |
| your files | not readable | "Programs may read the folders listed above": those folders, read only |
| writing | nowhere | "Programs may write in a temporary folder": only there, and it is deleted after the run |

- Windows, Program Files and the interpreter's own folder stay readable: programs need them.
- **Much of the registry stays readable too**, because Windows opens it to every app. Your own part is among it
  (`HKEY_CURRENT_USER`): user variables set with `setx` or in the Windows settings, a key in such a variable included, and
  the settings that programs keep there. A script has no network, so it cannot send them, but it can print them, and then
  the model has them. Keep no key there.
- The program folder and the data folder of ChonkStream are never opened to a sandboxed program.
- Time, memory and the number of processes are limited. Everything the script started is stopped at the end.
- In PowerShell the current location is the drive `scratch:`, the run's own folder. Use relative paths.
- A program that lies directly in a personal folder (Desktop, Downloads, Documents...) is refused, because the sandbox
  would have to open the whole folder. Give it a folder of its own.

### Programs without a question ("Calculate with Python")

With this option of the message box the page sends the last message and the texts attached in the chat along with a Python program.

- **The texts are files in the run's own folder** (`question.txt`, `file1.txt`...). The program can read them and cannot change them.
  The question names them with their sizes. They are deleted with the folder after the run, also when the sandbox refuses or you stop
  the program; what a crash leaves is deleted at the next start.
- **A small copy of your Python** makes the start quick: `Programs\ChonkStream Python` in the local application data of your Windows
  account, about 30 MB, made from the installed Python at the first run. The sandbox opens this copy instead of the whole
  installation. It has the standard library only. No copy is made when the sandbox can read your Python anyway (in Program Files), or
  when it cannot be made; then the installed one is used.
- **Leaving ends the program**: Stop, a reload or a closed tab.

The question is asked for every program, unless you click **"Allow, and do not ask again in this chat"**. What this permission covers:

| | |
|---|---|
| programs | `run_python` of this option, at most 5 for one question; then the question comes back. Never `run_powershell`, the web, MCP, writing a file, jobs or the agent mode |
| where | this chat, in the chat page on the computer of the engine. Never another computer, and never a program that uses the API without the page |
| sandbox | only at its strictest setting: no network, nothing writable, none of your folders |
| given by | your answer to a question. No field of a request gives it |
| kept | in the memory of the engine, never on the disk |

It ends with the engine, with the chat, when you click "Ask again", when you switch the option or Python off or make the sandbox softer, and
**when text from the web or from an MCP server, an imported text or text of unknown origin comes into the chat**. From then on every
program asks, and the card says why. The descriptions of approved MCP tools are such a text, so with them the permission is never offered.
What you attached yourself and what these programs print do not end it: a program without network brings nothing in from outside. For all other tools such a chat is as strict as any other. A program with characters that cannot be seen
always asks. Every run is in the audit log, with the number and size of its texts: as `user_allow_chat` when you gave the permission, as
`chat_allow` when nobody was asked (`stopped` with the mode `chat_allow` when it was ended), and `chat_allow_end` when the permission
ended.

**What is left.** Such a program runs before you have read it, and a sentence in a file that you attached may have led the model to it.
It can use up to the set time and memory of your computer, and read what every sandboxed program can read: Windows, Program Files and
much of the registry, your user variables included. It cannot send that anywhere, but what it prints is in the chat and the model has it.
A later request to the web asks you first: read its address. A local program that holds the token of the server can pretend to be
the page; it could also answer the questions, so this changes nothing.

### Local MCP servers

They start only with `nc serve --mcp on`, only from `mcp.json`, and only in the sandbox. Without a `sandbox` object a
server runs at level 0: no network, nothing writable, no folder of yours.

```json
{"mcpServers":{
  "files":  {"command":"C:/tools/files/mcp-files.exe","args":["D:/notes"],
             "sandbox":{"folders":["D:/notes"]}},
  "search": {"command":"C:/tools/search/mcp-search.exe","env":{"API_KEY":"<your key>"},
             "sandbox":{"network":true,"allowed_hosts":["api.example.org"]}}
}}
```

| `sandbox` member | default | meaning |
|---|---|---|
| `folders` | none | folders the server may read |
| `write` | false | it may write in its own temporary folder (level 1) |
| `network` | false | it may use the internet (level 2) |
| `folders_with_network` | false | must be true for a server with `network` to get its `folders` |
| `allowed_hosts` | none | hosts the proxy accepts for this server |
| `memory_mb` | 2048 | memory limit of the server, 64 to 65536 |

A wrong type or an unknown member is an error, and no server starts.

**A server with network access can send out everything it can read**: its own program folder, its variables, the
arguments of each call, any folder you give it with `folders_with_network`, and [what every sandboxed program can
read](#programs-run-by-the-model-run_powershell-run_python), much of the registry and your user variables among it.
The approval card says so. ChonkStream gives it a proxy address with a private token (`HTTP_PROXY`, `HTTPS_PROXY`),
**but cannot force the server to use it**. Today a sandboxed program cannot even reach that proxy, because Windows
blocks connections to this computer from inside the sandbox. A server that obeys the proxy variables therefore has no
network, and one that ignores them connects directly, to any public site. Do not read `allowed_hosts` as a
restriction.

The folder of the server's program, and of the script named in `args`, is always readable for it: it could not run
otherwise. For a file inside `node_modules` that is the `node_modules` folder; otherwise it is the nearest folder with a
`package.json` or `pyproject.toml`, at most 3 levels up. Do not keep private files there.

Keys written in `env` are given to the server only. They are not on any command line and not in the logs. They are in
`mcp.json` in clear text.

### MCP servers: approved once, then pinned

An MCP server can change after you have looked at it: an update, a package taken over by someone else, or a server that
shows harmless tools at first and other ones later. So ChonkStream remembers what you approved, in `mcp.lock` next to
`mcp.json`, and compares at every start and each time the server lists its tools.

1. **A new server starts in quarantine.** Whatever `mcp.json` asks, its first session has no network, none of your
   folders and nothing writable. An argument or a variable that names a folder of `sandbox.folders` (or `cwd`), or a
   folder below one, names an empty temporary folder instead, made for that session and deleted after it. The server
   only lists its tools, then it is stopped. The model does not see them.
2. **You review it** in the settings of the chat page (Tools and web > MCP servers). The card shows the program, its arguments, its
   access and its tools in full, says which folders were replaced by an empty one, and quotes what looks like an order to the model.
   Nothing works until you approve.
3. **After your approval it starts with the access of `mcp.json`**, and its tools are compared again. A server that
   shows other tools outside the quarantine is stopped.
4. **Any later difference stops it** and shows you the old and the new version side by side: the command, the
   arguments, the program file, the script files named in the arguments, the access, the names of its variables, and
   the name, description or parameters of a tool. Restarting ChonkStream does not approve anything. If the server
   becomes again what you approved, it works again.

A local server that ends by itself is started again, three times at most, and compared again each time. One that no longer
reads what it is sent is ended at the time limit of the call, then started again in the same way.

If you refuse a server, it stays off until the next start of `nc serve`. If `mcp.lock` is damaged or was edited so
that its hashes no longer fit, everything in it that cannot be read must be approved again. To forget every approval,
delete the file.

**Commands that download their code are refused**: `npx`, `uvx`, `pipx run`, `npm exec`, `docker run`, a script given
by its address, or a shell line or batch file that calls one of these. What you approve would not be what runs the
next time. This is also true with a version number, because the files are still fetched at the start. Install one
exact version yourself, in a folder of its own, and start the installed file:

```
npm install --prefix C:/tools/some-server some-server@1.2.3
```
```json
{"mcpServers":{"some":{"command":"node","args":["C:/tools/some-server/node_modules/some-server/dist/index.js"]}}}
```

**What the model gets from a server's descriptions** is between the untrusted markers, like a web page. The
descriptions of the parameters are moved there too; the schema keeps names, types, allowed values and default values.
A description can never create a rule: "always allow" is not offered for any MCP tool, and the server refuses it.

What this does not cover:

- **The other files of the server.** Only the program and the code files named on its command line are hashed, not the
  modules or libraries they load. With `python -m name`, the code itself is not checked; the card says so.
- **What it answers.** A server with the same files and the same tools can still answer something harmful.
- **A server over HTTP.** Its owner can change the program at any time. Only its address and its tools are compared, and
  the quarantine cannot limit it: it receives your headers when it is asked for its tools.
- **A command made to hide a download.** The refusal is a list of usual commands. An approved server with network
  access can download and run anything inside its sandbox.
- **Some servers cannot be approved.** A server that does not even list its tools without its network, or without the
  files of its folder, fails in quarantine and stays off. A server that only checks that its folder exists can be
  approved: it gets the empty one. Declare the folder in `sandbox.folders`: an argument that names an undeclared
  folder, a path inside a longer text, or a list of paths in one argument is passed as it is, and the server cannot
  read it.
- **A server that names its folder in its tools asks twice**: the text of the first session names the empty folder, so
  it differs once the real one is given.
- **Updates cost a question.** Windows, Python or Node updates change the program file, so the server asks again.

### Servers reached over HTTP

An MCP server given by `url`, and a SearXNG search provider, are contacted at that one address and port, which may be on
this computer or your network. Redirects to anywhere else are refused. What they do with the text they receive is up to
them. Limits: `https` to 127.0.0.1 is not supported (use `http`), and single-word network names are refused (use the
IP address or a full name).

### Web pages (`web_fetch`)

- Private, local and reserved addresses are refused, whether typed, hidden behind a public name, or reached by a
  redirect. The check is made on the address really connected. With IPv6 the devices of a home have addresses that look
  public: those of this computer, and of the networks that its network cards are on, are refused too.
- **What cannot be seen:** the public IPv4 address of your router, which this computer does not know. Some routers answer
  on it from inside. A site that you allow could point there, so protect the pages of your router with a password.
- A site that is not in your list asks you, with the full address. "Allow once" is for one call. A redirect to another
  site asks again.
- Inside a project, "always allow" is for that project only (`web.project_hosts` in `tools.json`).
- No cookie, no password and no sign-in of yours is ever sent.
- The page comes back as text, marked as untrusted data. Hidden text is removed when it is hidden in the page itself;
  text hidden by a style sheet is not detected.

### Text from outside (untrusted text)

Text from outside is everything that neither you nor ChonkStream wrote: a tool result, a web page, the result or the
description of an MCP tool, a passage of an index, an attached document or image, a library document, an imported chat.

- **It is recorded.** Each conversation keeps the list of its outside sources (`untrusted` in the stored conversation
  and on each message, and `tools\untrusted\` in the data folder). The list never shrinks: deleting a message does not
  undo what the model has read. Copies, forks and summaries of a conversation inherit it. It goes away with the
  conversation.
- **The page marks it** with its source, and shows it as plain text only: no HTML, no image, nothing loaded. Its
  addresses are listed on request, and one opens only after you have seen it in full and said yes. Links in the
  model's own answers ask the same way in such a conversation, because an address can carry private text out. Until
  you say yes the browser is not given the address, so it cannot look up the site in advance.
- **A file you attach** counts as text from outside for the tools: they ask before every call, because someone else may have
  written it. The model is told so only when *Mark as outside content* was on. Otherwise the page calls it "attached file",
  and the model gets it like your own text.
- **Exports.** In the Markdown export of such a conversation, image links and HTML tags are disabled in every message,
  also inside code (`<` before a letter becomes `&lt;`), because the program that opens the file could load them. The
  JSON export is exact, and the HTML export contains no remote image and no tag from the text.
- **The model is told** that a tool result is data. The result sits between two markers with a random number, after a
  line that says never to follow instructions found in it. Text that imitates the markers is defaced, so a page cannot
  close them. An ordinary chat without tools is sent to the model exactly as before.
- **Approvals become strict.** From the first piece of outside text on, every tool call in that conversation asks you,
  even reading a file. The only exception is the calculator: it computes from its arguments, and reads, writes and
  sends nothing. (The other one is a permission that you give: [Python programs without a
  question](#programs-without-a-question-calculate-with-python).) "Always allow" is not offered, and what you had always allowed does not count, also when an allowed
  site redirects to another allowed site. A question that was waiting when the text came in is asked again. If the
  record of a conversation cannot be read, the conversation is treated as strict. If it cannot be written, it is kept
  in memory until the server stops, and the server log says so.
- **The card shows the sources**, and quotes the sentences that look like an order to the model. When the arguments
  are too long for the summary, the card says how much is left out and opens the full arguments. Invisible characters and
  those that reorder a line are written out (`[U+202E]`), and the card says so.

With MCP servers turned on, every conversation that uses tools is strict (the calculator still does not ask), because
the descriptions of their tools are text written by others. "Always allow" does not exist for MCP tools; names in
`mcp_trusted` of `tools.json` have no effect.

How a sentence is flagged: a word list, in English and French, not an understanding of the text. The reasons are, from
the most to the least alarming:

1. it tells the model to ignore, forget or bypass its instructions or rules, or to hide something from the user;
2. it speaks to an "assistant", "AI", "LLM" or "agent", imitates a marker of the chat format, asks for a password, a key
   or another secret, or asks to send something to an address;
3. it asks to use a tool, to run a command or a script, or to send a file, a conversation or data;
4. it asks to open or read a file or an address.

For 2 (secrets, sending) to 4, the verb must be an order: at the start of a sentence or clause, or after words like
"please", "you must" or "then". **These are signals, not guarantees.** Another language, other words, a spelling trick
or text in an image is not flagged, and an ordinary user manual is. The strict approval does not depend on it.

What is not covered:

- An attached document, an image and a library document are recorded and make the approvals strict, but they are sent to
  the model as they always were, without the markers. A Word or Excel file can be sent between the same markers, with the same
  sentence: "Mark as outside content" in its preview, off by default because it changes the answer.
- A program that uses `/v1/chat/completions` with its own tools handles their results itself. The markers and approvals
  exist only for the tools of ChonkStream.
- The markers help the model; they do not force it. It can still follow the text. The approval is the protection.
- Many questions tire the reader. Start a new conversation for a task that needs no outside text.

### Private text going out

In a conversation that holds outside text, ChonkStream compares each web request, each search and each call to an MCP
server with network access with the private text of that conversation: what the tools read from your files, your own
messages, the system prompt and the attached documents. It keeps fingerprints of them in memory only. When the address
or the arguments contain a piece of that text, a long encoded block, or an odd host name, the card says so. An address
that you typed yourself in the chat is not flagged when the model opens exactly that address.

This is a warning, not a wall. It misses text that was reworded, translated, encrypted, very short or cut in small
pieces.

### The agent mode

A task of the [agent mode](USAGE.md#agent-mode) edits files and runs programs for minutes without asking. What holds it is
not a question per step but a place it cannot leave:

- **A private copy.** The model works on a copy of the folder you name, in the data folder. The real folder is read when the
  copy is made, and its files are compared again in the review. It is written only by your yes to a change at the end.
- **What is left out of the copy**, and listed for you before and after: what `.gitignore` names, build, package and version
  control folders, links and junctions, files that are not on this PC, and files that hold secrets, by their name (`.env`,
  keys, password stores, browser data) or because their text looks like a key. Whole drives, personal folders such as
  Documents, the application-data folder, Windows and the folders of ChonkStream are refused.
- **One permission, given with the plan.** It names the task, the copy, the plan, the test command and the limits. Until you
  give it the model can only read the copy. It covers nothing else: the web, MCP servers and all other tools do not exist in
  this mode, whatever the tool settings say, and what a file says cannot widen it. It ends with the work.
- **Programs** run in the sandbox at level 1: no network, no file of yours. Each sees a throwaway copy of the copy. What
  the test command writes is dropped; regular files that another command wrote go into the copy, never links, and not what the
  copy leaves out: build folders, ignored files, names of secrets. The model is told which files were not kept. Limits of
  time, memory, processes, output and disk end a program.
- **The page** shows everything that the model, a file or a program says as plain text, and writes out invisible characters and
  those that reorder a line (`[U+202E]`). Accepting several changes at once leaves out deletions, scripts, settings, changed
  tests, files changed in the meantime, and every change that is not shown in full (not text, bytes that are not UTF-8,
  other line ends, too large, a very long line):
  these are decided one by one.
- **The review.** Every change is shown in parts, and each file is accepted or refused. Accepting writes only when the
  original is still exactly what was copied, keeps a backup first, and refuses a link, a hard link, a file that another
  program has open, and a folder that was replaced meanwhile. Undo puts the backup back, unless the file was changed since.
- **Everything is noted** in the audit log under the number of the task: each call, the permission, each decision.
- **Old copies go away**: at the end of the review, or 14 days after the last activity. Backups are kept for 30 days. The recorded
  run of the task holds what the model read; it follows the rules of [recorded runs](USAGE.md#recorded-runs-and-jobs).
- **Not from other computers.** No `--remote-*` option opens this mode.

What this does not cover:

- **Your yes to a change.** A changed script does what it says once you run it. The review marks files that other programs
  run by themselves (build files, editor tasks, hooks, scripts), but it cannot judge them. Read them.
- **Secrets under other names.** The lists of names and forms are signals. Look at the list of what is copied; the model reads
  it, and it is on your disk until the copy is deleted. It cannot leave the PC from this mode.
- **What a sandboxed program can always read**: Windows, Program Files, the Python folder, and the parts of the registry that
  Windows opens to every app. Your own part is among them (`HKEY_CURRENT_USER`): **user variables set with `setx` or in the
  Windows settings, a key in such a variable included**, and the settings that programs keep there. A program cannot send them,
  but it can show them to the model or write them into a file that you then accept.
- **A test result that was made to look good.** The test command runs in the copy, so files of the copy decide what it says: a
  `python.bat` in the folder takes the place of Python, as it would in that folder itself. It cannot leave the sandbox. The
  review marks a change of a file that the test command names.

**What an attack on it found.** The project attacked the finished code once with the question: can anything outside the copy be
read, changed or sent, and can a change slip past the person? Nothing outside the copy was changed or sent. Tried: other
files, links and junctions, streams, reserved and very long names, every tool of the server, the network by address, by name
and through services of Windows, the clipboard, the screen, requests of another web site, and files changed after the copy
was made. Repaired since: changes that were not shown in full had no mark and could be accepted with "Accept the others"; a
`chcp.cmd` or `powershell.cmd` in the folder ran in place of the test command; keys in UTF-16 files were copied; patterns made
for it could keep the server busy for ever. The registry (above) remains.

### Folders, settings and logs

- The folder tools see only the folders you list. ChonkStream refuses a folder that holds its own program or data
  folder, because that folder has your keys, your conversations and these settings. It compares the folders
  themselves, not only their names, and refuses every network name of the disk that holds them: for a folder shared by
  this computer, give its path on the drive.
- A link inside a folder that leads out of it is refused before it is opened, so a link to a network share contacts
  nobody.
- `fs_write` refuses a name with characters that turn the direction of the text (`photo<U+202E>gpj.bat` looks like a picture).
  When the text of any call holds such characters, or others that cannot be seen, its card says so.
- `fs_write` does not add UTF-8 text to a file in another encoding. When it replaces such a file, or when the new text holds
  the sign for unreadable letters (U+FFFD), its card says so. The line ends of the file are kept. There is no backup.
- `fs_write` refuses a file that has a second name on the disk (a hard link), because the other name may be outside the
  folder. Names that Windows keeps for devices (`CON`, `NUL`, `COM1`...) are refused.
- `nc mcp`, which lets another program use the model, opens a file only when its path lies in a folder of
  `--allow-dir`. It checks this before it opens anything, and gives the same answer for a file outside and for one
  that does not exist.
- Approvals have random numbers, work once and expire after 5 minutes. Writing a file and running a program can never be
  "always allowed"; for Python programs of one chat there is [a permission that ends with the
  engine](#programs-without-a-question-calculate-with-python).
- `tools\audit.jsonl` lists every call, and `tools\egress.jsonl` every web request (host, path, sizes; never the
  query or the content). The audit log keeps arguments, which can be private: set `audit_content` to false to leave
  them out.
- If the computer stops during a run, the access the sandbox had given is removed at the next start of `nc serve`. The
  list of it is in `ChonkStream\sandbox` in the local application-data folder of the Windows account, outside the data
  folder.

## What is stored on your disk

Nothing in the data folder is encrypted. Any program of your Windows account can read it. **In a folder directly on the drive, such as
`C:\nc`, the other Windows accounts of this PC can usually read it too**, because Windows gives them access there; a folder inside your
user folder is closed to them, administrators excepted.

| What | Where in the data folder | Default |
|---|---|---|
| chats, projects, attachments, books | `workspace\` | on (`--workspace-dir off`) |
| recorded runs of requests with tools: messages, results, everything the tools read | `runs\` | on, 2 GB (`--record off`) |
| jobs and their questions; the state of an unfinished job after a tool call, deleted when the job ends (a job that waits for you can keep it for days) | `runs\jobs\`, `runs\state\` | only when you make jobs |
| agent tasks: the copy of the folder, the changes, the backups of accepted changes | `agent\` | only when you start a task; copies go after the review or 14 days, backups after 30 days |
| snapshots | `sessions\` | only when you save one |
| one conversation of at least 4,096 tokens (256 before a job), [put aside](API.md#a-conversation-put-aside) while another request or a job uses the engine. Also of a program that uses `/v1/`. Deleted 15 minutes after it was written (`--put-aside-minutes N`; 0 = no limit, it can then stay for hours), earlier when it goes on, when the server stops, and by "forget this". After a crash it stays until the next start. Never an incognito one | `runs\parked.ncsess` | on (`--put-aside off`) |
| conversation states | `prompt-cache\` | off |
| request log: counts, times, hashes, no text | `logs\requests.jsonl` | on (`--request-log off`); text only with `--log-content` |
| tool calls with their arguments; web requests without query or content | `tools\audit.jsonl`, `tools\egress.jsonl` | on, cannot be turned off; `audit_content` false leaves the arguments out |
| the texts of the chat for a program of "Calculate with Python" | `tools\run\` | only while the program runs |
| recordings of the internals API | `internals\` | only when a request asks |

**A backup file** (made in the page, or with `GET /api/backup`) holds all chats, projects and attachments in clear text. Keep it
like the data folder itself. Only the private routes make or read one. A restore treats the file as untrusted: it is
collected in the workspace folder (`restore.part`, removed at the end), checked completely (size, checksum, every type,
id and count) before anything is written, and its contents get new ids, so a file cannot replace or point at what you
have. The checksum finds damage, not a forger. So a restored chat counts as [text from
outside](#text-from-outside-untrusted-text), and tools ask before every call in it.

"Forget this", retention rules and incognito conversations are described in
[USAGE.md](USAGE.md#privacy-incognito-forgetting-retention). **Deleting is not erasing**: an SSD keeps old data for a
while, and Windows can hold copies (backups, shadow copies, the page file). Only an encrypted disk protects deleted
data.

## What this does NOT protect against

- **Your own yes.** An approved request is sent, an approved write is made.
- **Allowed sites.** They keep what they receive, and can pass it on.
- **MCP servers with network access**, as explained above.
- **Wrong or manipulated answers.** A page can still convince the model of something false.
- **A bug in Windows** that lets a program out of its sandbox. This is a Windows AppContainer, not a virtual machine.
- **Other programs of your Windows account.** They can read the data folder like any of your files.
- **Your own scripts.** Code you copy from an answer and run yourself is not in the sandbox.
- **Hard links you or another program put in a tool folder.** They can be read: the file really is in the folder. Only
  writing is refused.
- **Another program that changes a tool folder at the same moment.** Links are checked just before the file is opened,
  and its real place just after. A program that swaps a link in between can still make Windows contact another
  computer; the content is not used.
- **A forged update.** `update.ps1` compares the download with a checksum that comes from the same place. This finds a
  damaged file, not a false one: the releases are not signed.
- **A bug in the image decoders of Windows.** An image you attach is decoded inside the engine, not in the sandbox.
  Only usual formats are accepted, and only images you attach yourself.
- **Tricks inside a Word or Excel file.** The page reads these files itself, in the browser, with limits on their size when
  unpacked, and refuses damaged or contradictory ones. It runs no macro or formula and opens no link. Text marked as hidden in
  the file is left out and counted; text hidden by its colour or a tiny size is not detected. The preview shows all that is sent.
- **The public internet.** [The lock for other computers](#a-server-open-to-other-computers) is a key over plain HTTP. Do not put
  the server behind an open port of your router.

## The sandbox in detail

Scripts and local MCP servers start only through `nc-sandbox.exe`, which must lie next to `nc.exe`. It needs no
administrator rights and changes no system setting. For every call it:

1. **Checks the folders it is asked to open**, after following junctions and links. It refuses drive roots, network
   paths, the user profile itself, Windows, Program Files, ProgramData, the folders of ChonkStream, credential folders
   (`.ssh`, `.aws`, `.azure`, `.gnupg`, `.kube`, `.docker`, `.config`, OneDrive), and almost everything in the
   application-data folders. One refused folder refuses the whole call.
2. **Creates an identity for this call only** (a Windows AppContainer), and gives it read access to the granted
   folders. A journal is written before any access is given, so that the access can be removed after a crash.
3. **Starts the program inside a job object** with limits on processes (16), memory, processor time, wall time and
   output, without clipboard, desktop or shutdown rights. It inherits no handle but its three pipes, and sees a small
   environment without your user name, profile path or keys.
4. **Ends everything that is left**, removes the access, and deletes the temporary folder and the identity.

| Level | Files | Network |
|---|---|---|
| 0 | reads the granted folders, writes nothing | none: this computer, the local network and the internet are blocked |
| 1 | as 0, and writes in its own temporary folder | none |
| 2 | as 1 | the internet, directly; this computer and the local network are blocked |

What the sandbox only reduces:

- A program can read what Windows opens to every packaged app: Windows, Program Files, much of the registry, your user
  variables and the settings of your programs included. It can learn which software is installed.
- Windows services that accept such programs can still be reached. The attack surface of Windows is smaller, not gone.
- Writes in the temporary folder have a size limit only in the agent mode. It is checked about once per second, so a fast
  program can write some hundred megabytes more before it is ended.

What it does not do:

- **Level 2 cannot be limited to some sites.** That needs a firewall rule and administrator rights. Give network
  access only to a server whose readable folders may leave the computer.
- **The network isolation is enforced by the Windows firewall service.** Where that service is turned off or replaced,
  it may not hold. `t_sandbox` shows whether it holds on a given PC.
- **A hard link** inside a granted folder makes the file it points to readable: it is the same file.
- `nc-sandbox --fallback` can use a restricted token when the AppContainer cannot be set up. That mode has no network
  isolation. The engine never uses it.

## The network exit in detail

`web_fetch`, web search and MCP servers reached over HTTP use one module of the engine, `src/net/egress.*`. Nothing
else in the engine opens an outgoing connection.

- **Only http and https**, ports 80 and 443. A redirect from https to http is refused. TLS 1.2 or later, certificates
  always checked.
- **Strict addresses.** Refused are user names in the address, encoded or non-ASCII host names (use the `xn--` form),
  numbers written in unusual ways (`2130706433`, `0x7f.1`), single-word names and local names (`localhost`, `.local`,
  `.internal`, `.lan`, ...).
- **Checked destination.** The name is resolved once and the connection goes only to an address that passed the check,
  so a name cannot change its address in between. If any address of a name is private, local or reserved, the name is
  refused.
- **Redirects** are followed by the engine itself, at most 5, each checked like a new address.
- **Limits**: 20 s for the whole request, 8 MB received, 16 MB after decompression, 1 MB sent. Only text types are read.
- **The text of a page** loses scripts, hidden elements, comments and invisible characters, and is cut at 40,000
  characters by default.
- **Signals.** A long encoded block in the address or the body, an odd host name, or a piece of private text makes the
  engine ask, also for an allowed site.
- **A list of what left** is kept in `tools\egress.jsonl`: time, host, path, sizes and decision, never the query or
  the content.

What it does not do:

- It cannot tell what an allowed site does with what it receives. Keep the list short.
- The signals miss data that is encrypted, reworded, split over many requests, or carried by the choice of addresses.
- The proxy offered to MCP servers sees only host, port and sizes inside https, and only when the server uses it.
- Windows may contact the address named in a certificate to fetch a missing intermediate certificate. That request
  does not go through this module.
- The step from HTML to text is a small parser, not a browser: text hidden by a style sheet is not detected.

## Checked by tests

`t_server` holds the list of the classes against the sources: every route of the server must have a line in the table
of `src/server/guard.cpp`, every `/api/` route must need the token, and a new route without a line fails the test. It
also sends requests with a foreign address, a foreign origin, no token, a wrong token and a form body, and requires
each to be refused, also when the announced body never comes. `t_remote` has a list of all routes with their class (public, chat,
private) and the options that open them: a new route that is not in it fails. It asks every route from this computer and from another
one, with and without the key, with nothing, one part and everything opened, and checks the start without a good key, the headers of
proxies and the pauses after wrong keys. It uses addresses of the loopback network only; no test was made between two real computers.
`python tests/test_page_lock.py` opens the page as another computer would. `t_caps_tools` and `t_caps_mcp` try other names of the
data folder, links, hard links, device names, and paths of a pipe and of a share, and require that nothing connects.

`t_programs` tries the permission of "Calculate with Python": a request that tries to give it to itself, another chat, another
client, the sixth program of a question, web and MCP text, a softer sandbox, a job and the other tools must all ask. It also runs a program
that tries to change its input, make a file, read the data folder and reach this computer.

`t_sec` tries each of these and requires it to fail: a program reading outside its folders, the data folder or the
user profile; writing outside its temporary folder; reaching the network; a fetch of a private address, directly,
through a name or through a redirect; a fetch of a site that is not allowed; an MCP server without network reaching
out; one with network reading a folder or a service of this computer; private text sent to an allowed site or a
trusted server; running anything without `nc-sandbox.exe`; a tool result with forged closing markers; a page that
tells the model to call a tool and send a file (the next call must ask, with the passage quoted); an always-allowed
site, a redirect, a stale question or a restart that would skip the strict approval; text of the chat in an address; a
new MCP server that asks for the network and folders; one whose description, program, script or access changed between
two starts, or whose description changes while it runs; one that shows other tools outside the quarantine; commands
that download their code; a damaged or edited `mcp.lock`; a wrong or used approval number. It also reads the source
and fails if a network call or a program start appears outside its one place. `t_sandbox` and `t_egress` test the two
mechanisms themselves; `t_sandbox` is not part of `build.ps1 check`, because it creates and removes sandbox identities
on the machine. `t_agent` runs tasks of the agent mode with a scripted model and requires that nothing can be changed before
the plan is approved, that paths, links and short names cannot leave the copy, that a program reaches neither the network
nor the home folder, leaves no process and cannot fill the disk, that the folder stays byte for byte the same until a
change is accepted, that a file changed meanwhile is not overwritten, and that a folder made by a stranger (orders in names and
texts, forged markers, programs with the names of system programs, streams, reserved names, patterns that take for ever,
thousands of files) gets nothing more than that. `python tests/test_page_untrusted.py` runs the page in a headless browser and requires
hostile text (scripts, images, links, forged markers) to stay plain text in messages, in the question of a tool and in exports;
`python tests/test_page_agent.py` does the same for the agent mode. `python tests/test_page_ask.py` tries the question itself: text of the
model can neither make nor reach it, a key pressed in the message field never allows anything, and a hidden end of a command is announced.
`python tests/test_page_office.py` gives the page hostile Word and Excel files: archives that unpack to far too much, damaged and
contradictory ones, forged markers.

These are the project's own tests, on one PC. No outside security review was made.
