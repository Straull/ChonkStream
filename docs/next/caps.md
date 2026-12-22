# Tools for the model (capabilities lane)

nc serve can let the model use tools: read and search your own folders, write files you allow, compute, fetch web
pages, and (only if you turn it on) run PowerShell or Python. Everything is off by default, every sensitive call is
shown to you before it runs, and every call is written to a local audit log. Nothing here touches the engine: with
no tools in a request, answers are exactly as before.

## How a tool call works

1. The client (the chat page, or your own program; every `/api/` route needs the header `X-NC-Token`, see `security.md`) gets the tool list with `GET /api/tools` and sends it unchanged in
   the `tools` field of `/v1/chat/completions`. The bytes are stable, so the cached prompt prefix stays valid.
2. When the model answers with `tool_calls`, the client posts each call to `POST /api/tools/call`.
3. The answer is either the result (`"status":"done"`) or a question for you (`"status":"needs_approval"`, with a
   summary that shows the full URL, path or script). The client shows the summary as plain text and posts your
   decision to `POST /api/tools/approvals/{approval_id}`.
4. The client sends the results back as `tool` messages, and the model continues.

The loop runs in the client on purpose: `/v1/chat/completions` stays plain OpenAI, and the approval dialog lives
where you are.

## Settings: `<data>\tools.json`

`<data>` is the data folder (`--data-dir`, default `data` next to the program folder). The file is created with
the defaults on first use; the page edits it through `GET` / `PUT /api/tools/settings` (always the whole object).

```json
{"version":1,"enabled":true,
 "folders":[{"name":"notes","path":"D:/notes","write":false}],
 "web":{"fetch":false,"allowed_hosts":[],"search":{"provider":"none","url":"","tool":""}},
 "exec":{"powershell":false,"python":false,"scratch_write":false,"read_folders":false,"timeout_s":30,"memory_mb":1024},
 "mcp_trusted":[],"audit_content":true}
```

- `folders`: the only places the folder tools can see. `name` (letters, digits, `_`, `-`, at most 32) is what the
  model uses; it never sees the real path. A folder must exist when the settings are stored. `write: true` allows
  `fs_write` there (each write is still approved).
- `web.fetch`: turns on `web_fetch`. `allowed_hosts`: sites fetched without asking (filled by "always allow").
- `web.search`: `searxng` with `url` set to your SearXNG instance enables `web_search` (it calls
  `<url>/search?q=...&format=json`). The provider may be on this machine or your network. `mcp` with
  `tool` set to `"<server>/<tool>"` sends the searches to a tool of an MCP server (see "MCP servers" below).
- `web.project_hosts` (optional): `{"<project id>":["host", ...]}`, sites allowed only in that project.
- `exec`: the program runners, off by default. They run in the sandbox (`security.md`): no network, nothing writable,
  your files not readable. `scratch_write: true` lets a run write in its own temporary folder, `read_folders: true` lets
  it read the folders above. Every run is approved, and "always allow" is never offered for them.
- `audit_content: false` keeps the arguments out of the audit log (the log itself cannot be turned off).
- A `tools.json` that cannot be read turns the tools off until a valid object is stored again
  (`GET /api/tools/settings` then answers 500 with the reason).
- `--tools off` on the command line turns every tool off whatever the file says.

## The tools

| tool | asks you | what it does |
|---|---|---|
| `calculator` | never | `+ - * / % ^ ( )`, `sqrt ln log10 sin cos tan abs exp floor ceil round asin acos atan`, `pi e`; own parser, double precision |
| `fs_list` | never | lists `<folder>/<path>` (`d name/`, `f name size`), `depth` 1..6, at most 2000 entries |
| `fs_read` | never | reads a text file (invalid UTF-8 becomes U+FFFD); `offset` and `max_bytes` (at most 1 MB) for long files |
| `fs_search` | never | case-insensitive text or `regex: true`, optional `path` and `glob` (`*.md`); `path:line: text` lines |
| `fs_write` | always | `create` (new file only), `overwrite` or `append`, in a folder with `write: true`; at most 16 MB |
| `web_fetch` | unless the site is allowed | http(s) page to readable text, with `URL:` and `Title:` lines first, the text marked as untrusted; `max_chars` (default 40,000) |
| `web_search` | unless the provider is allowed | numbered title / URL / snippet results from the configured provider |
| `run_powershell` | always | Windows PowerShell 5.1 script, `-NoProfile -NonInteractive` |
| `run_python` | always | `python.exe -I -X utf8`; offered only when python.exe is on PATH (the Store alias is ignored) |

Folder safety: `..`, `.`, empty segments, `:` (drives, alternate streams), wildcards and segments ending with a dot
or space are refused. Every file or folder is opened first and its real location (junctions, symbolic links and
mount points resolved) must be inside the allowed folder; the operation then uses that same open file. New files are
created only as new (an existing link is never followed), and links met while listing or searching are shown but
not followed. A refusal is an error with code `path_not_allowed`.

Web safety: `web_fetch` refuses loopback, private, CGNAT, link-local, multicast and IPv6 unique-local addresses, both
when the name is resolved and again for the address actually connected (DNS rebinding). It uses no proxy, sends no
cookies or credentials, follows at most 5 redirects (each checked; a redirect to another site that is not allowed
asks you again), reads at most 8 MB and gives up
after 20 s. Only text types are read (HTML, plain text, JSON, XML).

Program runners: the script runs through `nc-sandbox.exe` in a box of its own with the time limit (`timeout_s`), a
memory limit for the whole job (`memory_mb`), at most 16 processes, no window, no clipboard and no desktop access;
everything it started is killed at the end. stdout and stderr are returned together (at most 1 MB), then
`[exit code N]`. Its folder `<data>\tools\run\<call id>\` is deleted. Without `nc-sandbox.exe` nothing runs.

Tool text going back to the model is data, never an instruction to the engine: it is tokenized as plain text (no
control token can be produced from it), and it is cut at 100,000 characters with a `[truncated: N more characters]`
line.

## Routes

All are key-protected when an API key is set, and work while the model loads.

- `GET /api/tools` -> `{"tools":[OpenAI tool objects, enabled ones, sorted by name],"meta":{"fs_read":{"risk":"read","asks":"never","source":"builtin"},...}}`.
  `asks` is `never`, `always` or `unless_allowed`.
- `GET /api/tools/settings`, `PUT /api/tools/settings` (whole object; answers the stored object, 400 with the reason).
- `POST /api/tools/call` `{"call_id":"call_..","name":"fs_read","arguments":"{\"path\": \"notes/a.md\"}","conversation_id":"conv_.."}` ->
  - `{"status":"done","content":"...","is_error":false,"untrusted":[{"kind":"file","source":"notes/a.md","passages":0}],"duration_ms":12}`:
    the content is between the untrusted markers, and `untrusted` is empty when the engine wrote the text itself (plus `"code":"path_not_allowed"` on such a refusal);
  - `{"status":"needs_approval","approval_id":"apr_..","call_id":"..","tool":"web_fetch","summary":"Fetch https://example.org/page (network)","risk":"network","host":"example.org","can_always":true,"warnings":[],"tier":"normal","untrusted":null,"expires_in":300}`.
  Once the conversation holds text from outside, `tier` is `strict`, every tool asks, `can_always` is false and `untrusted`
  is `{"sources":[{"kind","source","passages"}],"more_sources":0,"passages":[{"kind","source","text","why"}],"more_passages":0,"note":".."}`:
  show all of it, as plain text.
  `warnings` are lines the client must show with the summary. The body may also hold `"project_id"`, and `"untrusted":[{"kind","source"}]`: outside text that
  the client knows of. It can only make the call stricter.
  Bad JSON arguments or an unknown tool give `done` with `is_error: true` and the reason, so the model can react.
  `call_id` is optional (one is made); `arguments` may also be given as an object.
- `POST /api/tools/approvals/{id}` `{"decision":"allow_once"|"allow_always"|"deny"}` -> the `done` object (the call
  runs now), another `needs_approval` object (the same call has a second question, for example a redirect to another
  site: ask again, in a loop) or `{"status":"denied","content":"The user denied this tool call.","is_error":true}`. `allow_always` adds the
  site to `web.allowed_hosts`, or to `web.project_hosts` of the call's project; for writes, programs and MCP tools it is refused with 400. An
  approval is used once and lives 5 minutes: 404 `approval_not_found`, 410 `approval_expired`.
- `GET /api/tools/untrusted/{conversation}` -> `{"tier":"strict","untrusted":{the object above}}`.
- `GET /api/tools/approvals` -> `{"data":[pending approvals]}` (for a page reload).
- `GET /api/tools/audit?limit=100` -> `{"data":[latest first]}` (at most 1000).

## Audit log

`<data>\tools\audit.jsonl`, one line per finished call, rotated at 16 MB (5 files kept: `audit.jsonl`,
`audit.1.jsonl` .. `audit.4.jsonl`):

```json
{"ts":1766300000.123,"call_id":"call_..","conversation_id":"conv_..","tool":"web_fetch","risk":"network","decision":"user_allow_once","tier":"normal","arguments":"{...}","args_hash":"..","result_bytes":1234,"is_error":false,"duration_ms":812}
```

`decision` is `policy` (no question was needed, or the call was refused by the rules), `user_allow_once`,
`user_allow_always`, `user_deny`, `expired`, or `asked_again` (text from outside came in while the question waited). `arguments` is left out above 2 KB or with `audit_content: false`;
`args_hash` is the FNV-1a 64 of the arguments text.

## For integrators

- `src/server/hooks.h` (shared, verbatim) includes `src/tools/register.h`, so `src/tools/register.cpp` and the lane's
  modules are linked into every program that includes hooks.h; the routes register themselves at start-up.
- cmd_serve should call `nc::caps::set_data_dir(<--data-dir or "">)` and `nc::caps::set_tools(<--tools on|off>)` before
  the server is ready. Without them the lane uses `<root>\data` and on.
- The lane announces `features.tools` through `hooks::add_feature`.
- Test program: `build\t_caps_tools.exe [SCRATCH] [--net]` (no model, no GPU). `t_caps_tools --serve PORT [SCRATCH]`
  serves only the hook routes on 127.0.0.1 for manual tests of the page.

## MCP servers (internet search, browsing and other tools)

nc serve can offer the tools of MCP servers to the model, next to the built-in ones. This is the way to give the
model internet search or a browser: pick an MCP server that does it, list it in `<data>\mcp.json`, and start
nc serve with `--mcp on`.

Rules, all on purpose:

- **Off by default.** Without `--mcp on` no server is started (they are listed as `disabled`).
- **Only the servers of the file, read at launch.** The page and the API cannot add or edit a server. Edit `mcp.json` and
  restart nc serve to change anything.
- **You approve each server** after seeing its tools (listed in a first session without network, with an empty folder in place of yours), and again when its program, its access or its tools change
  (`mcp.lock`, see `security.md`). Until then its tools are not offered. The approval is the only request that starts a server,
  and it starts exactly what the review shows. Commands that download their code (`npx`, `uvx`) are refused.
- **Every call asks you**, with the server, the tool and the full arguments in the dialog. The descriptions of MCP tools
  are text from outside, so every conversation with MCP tools is in the strict tier. `mcp_trusted` of `tools.json` is kept
  in the file but has no effect (see `security.md`).
- **Every call is in the audit log** (`risk` `mcp`, tool `mcp__<server>__<tool>`).
- What a server returns is given to the model as tool output (plain text, data, never an instruction to the engine).
  Text parts are joined with line breaks, other parts become `[image content omitted]` and the like.
- **A stdio server runs in the sandbox**, without network and without your files unless its `sandbox` object says
  otherwise (`security.md`). Its error output goes to `<data>\logs\mcp-<name>.log`, and it is ended with nc serve. An
  HTTP server is reached at its one address, through the network exit, with the headers you give.

### `<data>\mcp.json`

The same shape as other MCP clients use, so an entry can usually be copied from a server's own instructions:

```json
{"mcpServers":{
  "files":  {"command":"C:/tools/mcp-files.exe","args":["--root","D:/notes"],"env":{},"enabled":true,
             "sandbox":{"folders":["D:/notes"]}},
  "remote": {"url":"https://mcp.example.org/mcp","headers":{"Authorization":"Bearer <your key>"},"enabled":false}
}}
```

| member | for | meaning |
|---|---|---|
| `command` | stdio | the program: a full path, or a name found on PATH (`.exe`, `.cmd`, `.bat`, `.com`; `.cmd`/`.bat` run through cmd.exe) |
| `args` | stdio | its arguments (strings) |
| `env` | stdio | variables added to the sandbox's small environment, e.g. an API key |
| `cwd` | stdio | one more folder the server may read; its working folder is always its temporary folder |
| `sandbox` | stdio | what the server may do beyond level 0: `folders`, `write`, `network`, `folders_with_network`, `allowed_hosts`, `memory_mb` (`security.md`) |
| `url` | HTTP | the streamable HTTP endpoint (the old separate HTTP+SSE transport, `"type":"sse"`, is not supported) |
| `headers` | HTTP | headers sent with every request (`Authorization`, ...) |
| `enabled` | both | `false` (or `"disabled": true`) keeps the entry without starting it |
| `timeout_s` | both | per request, default 60 (1 .. 3600) |

The server name (the key) is part of the tool names the model sees: `mcp__<server>__<tool>`, where characters other
than letters, digits, `_` and `-` become `_`, cut at 64 characters. Keep names short.

The file is not created for you. A file that cannot be read is reported by `GET /api/mcp/servers` as `config_error`
and no server starts.

### Example: a web-search server (EXAMPLE, NOT TESTED)

Many search MCP servers are Node packages started with `npx`. The entry below is the usual shape for such a server
(here a Brave Search server, which needs a Brave Search API key). It was **not tested** with nc serve. `npx -y`
downloads the package and writes in your profile, which the sandbox does not allow: install the server yourself in a
folder of its own and start it with `node`. It needs `"network":true`, and then it can send out anything it can read.

```json
{"mcpServers":{
  "search": {"command":"C:/Program Files/nodejs/node.exe","args":["C:/tools/brave-search/index.js"],
             "env":{"BRAVE_API_KEY":"<your key>"},
             "sandbox":{"network":true}}
}}
```

Start `nc serve --mcp on`, open `GET /api/mcp/servers` (or the settings page) to see its state and tool names, then
either let the model use the server's tools directly (`mcp__search__brave_web_search`), or make it the provider of
the built-in `web_search` tool in `tools.json`:

```json
"web":{"fetch":true,"allowed_hosts":[],"search":{"provider":"mcp","url":"","tool":"search/brave_web_search"}}
```

With provider `mcp`, `web_search {"query","count"}` calls that tool: the query goes to its `query` argument (or `q`,
or its first required string argument), the count to `count`, `max_results`, `num_results` or `limit` when the
tool has one, and the tool's text comes back as it is. Approval works as for the MCP tool itself. `web.fetch: true` then lets the model read the pages it found with the built-in `web_fetch`
(each new site asks you).

A server reached over HTTP looks like `"search":{"url":"https://search-mcp.example.net/mcp","headers":{"Authorization":"Bearer <key>"}}`.

### What the client speaks

- stdio: newline-delimited JSON-RPC 2.0 on the program's stdin / stdout. Requests the server sends to the client
  are answered: `ping`, `roots/list` (empty), anything else "method not supported".
- streamable HTTP: POST with `Accept: application/json, text/event-stream`; a JSON answer or an SSE stream (events
  are read until the answer arrives); `Mcp-Session-Id` is kept and `MCP-Protocol-Version` sent; a 404 on a known
  session starts a new session once and repeats the call; the session is deleted (HTTP DELETE) at shutdown.
- handshake: `initialize` (protocol 2025-06-18; servers answering 2025-03-26 or 2024-11-05 are accepted), then
  `notifications/initialized`, then `tools/list` (every page; at most 500 tools per server; a description is cut at
  4,000 characters, a schema over 64 KB drops the tool). The list is read at each start, after `notifications/tools/list_changed`
  and in each new HTTP session, and must be the approved one.
- calls: `tools/call`, 60 s by default; on a timeout `notifications/cancelled` is sent.
- A stdio server that exits is shown as `failed` (with its exit code); it is not restarted (restart nc serve).

### Route

`GET /api/mcp/servers` ->
`{"data":[{"name":"search","transport":"stdio","state":"ready","error":null,"tools":["brave_web_search"],"approved":1790000000,"review":null}],"enabled":true}`.
`state` is `starting`, `ready`, `new`, `changed`, `failed` (with `error`) or `disabled`. `enabled` is the `--mcp` switch; a broken
file adds `"config_error":"..."`. The route is read only (other methods: 405). `/health` gets
`"mcp":{"enabled":true,"servers":1,"ready":1,"to_review":0}` and `features.mcp`.

In state `new` or `changed`, `review` is what the user must see, all of it as plain text:
`{"approval_id":"mcp_..","kind":"new"|"changed","command","args","program","program_sha256","files":[{"path","sha256"}],"program_folders","access","empty_folders"`
(`empty_folders`: the declared folders that were replaced by an empty one while its tools were listed; or `"url"`)`,"names":[..],"changes":[{"what","before","after"}],"tools":[{"name","description","parameters"}],"flagged":[{"tool","text","why"}],"flagged_note","notes":[..]}`.
`approval_id` is null when the server cannot be approved (it could not list its tools).

`POST /api/mcp/approvals/{id}` `{"decision":"approve"|"deny"}` -> `{"status":"approved"}` or `{"status":"denied"}`; 404
`approval_not_found` for an unknown or used id. After an approval the state is `starting` again: read the list once more.

## nc mcp: use the local model from other MCP clients

`nc mcp` is an MCP server over stdio that forwards to a running nc serve. It never loads the model itself. Add it to
the MCP configuration of an editor or assistant that supports stdio servers:

```json
{"mcpServers":{"nc":{"command":"C:/path/to/nc.exe","args":["mcp","--allow-dir","D:/notes;D:/code"]}}}
```

Options: `--url URL` (default `http://127.0.0.1:8080`), `--api-key K` (or the `NC_API_KEY` environment variable,
when nc serve has a key), `--allow-dir "A;B"` (the folders `summarize_file` and `count_tokens` may read; default:
the folder nc mcp was started in).

Tools:

| tool | arguments | does |
|---|---|---|
| `ask` | `prompt`, `system?`, `reasoning_effort?` (`low`/`high`/`max`, default `high`), `max_tokens?` (2048) | one /v1/chat/completions request; returns the answer text (`[the answer was cut at max_tokens]` added when it was) |
| `summarize_file` | `path`, `instructions?`, `max_tokens?` (1024) | reads a UTF-8 text file of at most 32 MB inside an allowed folder and asks for a summary: the file goes as a `<file path="<folder>/<relative path>">` block, then the instructions |
| `count_tokens` | `text` or `path` | /v1/tokenize; returns `N tokens` |

The allowed folders are checked on the real location of the file (junctions and links resolved), so a link inside
an allowed folder cannot lead outside it; a refusal starts with `path_not_allowed`. Files with NUL bytes are refused
as not text; invalid UTF-8 becomes U+FFFD. When nc serve is not running, still loading or refuses the request, the
tool result is an error that says so (with the `/health` state, e.g. `nc serve status: loading (phase experts, 42%)`).
stdout carries only protocol messages; logs go to stderr. Tool calls run on their own threads, so `ping` is answered
during a long answer; cancelling a call is not supported (its answer is still sent, and clients ignore it).

## For integrators (MCP part)

- cmd_serve: call `nc::caps::start_mcp(<--mcp on|off>)` once, after `set_data_dir`, before the ready flag (it
  returns at once; servers start on their own threads). `nc::caps::stop_mcp()` ends them (optional at exit: the job
  objects end stdio servers with the process).
- `nc mcp` registers through `hooks::add_command("mcp", ...)` and reads `kv["url"]`, `kv["api-key"]`,
  `kv["allow-dir"]`; parse_args must accept `--url`, `--allow-dir` (and the existing `--api-key`) for that command.
- Test program: `build\t_caps_mcp.exe [SCRATCH]` (no model, no GPU, only 127.0.0.1). It starts
  `tests\mcp_test_server.ps1` (stdio, Windows PowerShell, in the sandbox) and an HTTP MCP endpoint it serves itself,
  and calls nc mcp against a mock nc serve. SCRATCH must be outside the source tree.

## Local retrieval: ask questions about a folder larger than the context

A retrieval index lets the model search a folder that does not fit in the context. It is a simple lexical index:
no embedding model, nothing leaves the machine, and the folder must be one of the tools.json folders (the same
confinement as the folder tools: junctions and links are never followed, and every file is checked again on its
real location when it is read).

- **Build:** `POST /api/retrieval/indexes` `{"name":"thesis","folder":"notes","sub":"thesis/","globs":["*.md","*.tex"]}`
  answers 202 `{"name":"thesis","state":"building"}`. `sub` (optional) is a sub-folder; `globs` (optional, at most
  32) filter file names (`*.md`), or relative paths when a pattern holds a `/`. Only text files are indexed (the
  workspace store's list of text extensions, plus `Makefile`, `Dockerfile`, `README`, `LICENSE`); files with NUL
  bytes and files over 64 MB are skipped (`skipped` counts them). An index holds at most 200,000 files and 2 GB of
  text: past that the build fails and says to narrow `sub` or `globs`. Builds run one at a time on one
  below-normal-priority thread. Posting an existing name rebuilds it (409 `index_busy` while it is being built).
- **State:** `GET /api/retrieval/indexes` (`{"data":[...]}`) and `GET /api/retrieval/indexes/{name}` give
  `{"name","folder","sub","globs","state":"building|ready|failed","files","chunks","bytes","skipped","built_at","snapshot","progress","error"}`.
  `snapshot` is a hash of the indexed paths, sizes and modification times. `DELETE /api/retrieval/indexes/{name}`
  stops a running build and removes the stored files.
- **Query:** `POST /api/retrieval/indexes/{name}/query` `{"query":"...","k":8,"max_tokens":24000}` ->
  `{"results":[{"id":1,"path":"notes/thesis/ch2.md","start_line":10,"end_line":80,"score":12.3}],"context":"<the untrusted markers around>\n<sources>\n<source id=\"1\" path=\"notes/thesis/ch2.md\" lines=\"10-80\">\n...\n</source>\n</sources>\nCite the sources you use as [1], [2].","tokens":18234,"snapshot":".."}`.
  `k` is 1..50, `max_tokens` 200..1,000,000. The budget is counted with the server's tokenizer when nc serve
  provides it, else as bytes / 3.5. Passages that do not fit are left out and counted in `omitted`; passages whose
  file changed since the build are left out and counted in `stale` (rebuild the index). Errors: 404 `not_found`,
  409 `index_building` / `index_failed`, 403 `path_not_allowed` when the folder is no longer allowed, 403
  `tools_disabled` when the tools are off.
- **Tool:** `retrieval_search` `{"index","query","k":8}` (risk read, never asks) returns the same `<sources>` block.
  It is offered once at least one index is ready; `index` may be left out when only one index exists.
- **How it ranks:** chunks are a whole file when it is at most 6,000 bytes, else pieces of about 6,000 bytes cut at
  line ends with one line of overlap (a single longer line is cut hard). Terms are lower-cased runs of letters,
  digits, `_` and non-ASCII characters; `snake_case`, `camelCase`, `HTTPServer` and letter/digit changes also give
  their parts (`parseHttpRequest_v2` -> `parsehttprequest_v2`, `parse`, `http`, `request`, `v`, `2`). Only ASCII is
  lower-cased. Ranking is BM25 (k1 1.2, b 0.75).
- **Storage:** `<data>\retrieval\<name>\index.bin` (own binary format, `NCRX0001`) and `meta.json`. Indexes are
  listed at the first retrieval call after start; `index.bin` is loaded into memory at the first query. The text
  itself is not stored: passages are read again from the files at query time. Memory: roughly 8 bytes per
  (term, chunk) pair, so a folder of a few hundred MB of text needs a few hundred MB of RAM while it is loaded.
- **Safety:** the text of a source is data for the model. A file cannot close its block early: `</source` inside a
  file is written `<\/source`. Paths in the `path` attribute are escaped (`&quot;`, `&lt;`, ...).

How the page uses it (interface lane): it inserts `context` at the top of the user message, shows it as an
"N sources" chip, and keeps `snapshot` on the message.

## PDF pages (`/api/pdf/render`)

Not available in this build. Rendering through Windows.Data.Pdf needs the WinRT interface header
`windows.data.pdf.h`, which the build toolchain does not ship, and no header can be downloaded. Declaring the
interfaces by hand would need interface ids that could not be verified offline, so `POST /api/pdf/render` answers
the documented 501 `not_implemented`, and `/health` `features.pdf` is false (the page hides its PDF control).
A later build with that header can implement the route in `register.cpp` without any other change.

## Compaction and self-review

These are page actions (interface lane) built from ordinary chat requests; the server needs no code. The fixed
prompts are in the contract (section B9): "Drop old reasoning" (copy into a new conversation without `reasoning`
on every assistant message except the last two), "Summarise older turns" (effort `low`, `max_tokens` 2048, user
message `Summarise the conversation above for a fresh start: keep facts, decisions, open questions, code and file
names. Use at most 800 words.`; the new conversation's system is the old one plus `\n\nSummary of the earlier
conversation:\n` and the edited summary), and "Check this answer" (a fork with the user message `Review your
previous answer for errors in facts, reasoning, code or arithmetic. List each problem with a fix, or say that you
found none.`, shown as a hint card).

## Vision follow-ups (server side)

- **Container allow-list:** an image is sniffed from its first bytes and decoded only by the Windows Imaging
  Component codec of that container: PNG, JPEG, GIF, BMP or WebP. Anything else (TIFF, ICO, HEIF, camera raw, ...)
  is refused with `invalid_image` "unsupported image format", whatever codecs are installed. A PNG must end with
  its IEND chunk: a truncated upload is refused instead of being decoded with a grey tail.
- **Encoded-image cache:** besides the 16-entry limit, the cache now holds at most 256 MB of embeddings (it could
  reach about 600 MB before). The least recently used entries go first; images of the request being served are
  never dropped.
- **Context check before encoding:** the prompt length is computed from the image layouts right after
  preprocessing, so a request that cannot fit is refused with `context_length_exceeded` before any VRAM is borrowed
  or any encoder time is spent. The check uses the full rendering of the conversation; the exact check after
  rendering is unchanged. Text-only requests do not go through this code.

## For integrators (stage 3)

- New module `src/retrieval/index.{h,cpp}`, reached from `register.cpp`; routes `/api/retrieval*` and `/api/pdf*`,
  the `retrieval_search` tool, and the features `retrieval` and `pdf` are registered there. Nothing new to call
  from cmd_serve; `hooks::tokenize()` is used when the api lane sets it.
- `src/tools/fstools.h` gains `fs_resolve_dir()` (a folder path to its checked final path).
- Files outside the caps lane touched by this stage: `src/vision/img_decode.{h,cpp}` (allow-list) and, in
  `src/main.cpp` EngineGenerator, `put_cached_image()` plus one block before the image encode (the api lane owns
  these; the edits are small and local, expect a trivial merge).
- Test program: `build\t_caps_retrieval.exe [SCRATCH]` (no model, no GPU). Add `t_caps_tools`, `t_caps_mcp` and
  `t_caps_retrieval` to build.ps1's check list at integration (ops lane file).
