# Tools for the model (capabilities lane, part 1)

nc serve can let the model use tools: read and search your own folders, write files you allow, compute, fetch web
pages, and (only if you turn it on) run PowerShell or Python. Everything is off by default, every sensitive call is
shown to you before it runs, and every call is written to a local audit log. Nothing here touches the engine: with
no tools in a request, answers are exactly as before.

## How a tool call works

1. The client (the chat page, or your own program) gets the tool list with `GET /api/tools` and sends it unchanged in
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
 "exec":{"powershell":false,"python":false,"timeout_s":30,"memory_mb":1024},
 "mcp_trusted":[],"audit_content":true}
```

- `folders`: the only places the folder tools can see. `name` (letters, digits, `_`, `-`, at most 32) is what the
  model uses; it never sees the real path. A folder must exist when the settings are stored. `write: true` allows
  `fs_write` there (each write is still approved).
- `web.fetch`: turns on `web_fetch`. `allowed_hosts`: sites fetched without asking (filled by "always allow").
- `web.search`: `searxng` with `url` set to your SearXNG instance enables `web_search` (it calls
  `<url>/search?q=...&format=json`). The provider may be on this machine or your network. `mcp` comes with the MCP
  part of this work.
- `exec`: the program runners, off by default. **They have no network or file isolation: a script runs with your
  rights.** Every run is approved, and "always allow" is never offered for them.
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
| `web_fetch` | unless the site is allowed | http(s) page to readable text, with `Title:` and `URL:` lines first; `max_chars` (default 40,000) |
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
stops the fetch and tells the model the new URL, so fetching it asks you again), reads at most 8 MB and gives up
after 20 s. Only text types are read (HTML, plain text, JSON, XML).

Program runners: the script is written to `<data>\tools\run\<call id>\` and run there in a job object with the time
limit (`timeout_s`), a memory limit for the whole job (`memory_mb`), at most 32 processes, no window, no clipboard and
no desktop access; everything it started is killed at the end. stdout and stderr are returned together (at most
1 MB), then `[exit code N]`. The run folders are kept (delete them when you like).

Tool text going back to the model is data, never an instruction to the engine: it is tokenized as plain text (no
control token can be produced from it), and it is cut at 100,000 characters with a `[truncated: N more characters]`
line.

## Routes

All are key-protected when an API key is set, and work while the model loads.

- `GET /api/tools` -> `{"tools":[OpenAI tool objects, enabled ones, sorted by name],"meta":{"fs_read":{"risk":"read","asks":"never","source":"builtin"},...}}`.
  `asks` is `never`, `always` or `unless_allowed`.
- `GET /api/tools/settings`, `PUT /api/tools/settings` (whole object; answers the stored object, 400 with the reason).
- `POST /api/tools/call` `{"call_id":"call_..","name":"fs_read","arguments":"{\"path\": \"notes/a.md\"}","conversation_id":"conv_.."}` ->
  - `{"status":"done","content":"...","is_error":false,"duration_ms":12}` (plus `"code":"path_not_allowed"` on such a refusal);
  - `{"status":"needs_approval","approval_id":"apr_..","call_id":"..","tool":"web_fetch","summary":"Fetch https://example.org/page (network)","risk":"network","host":"example.org","can_always":true,"expires_in":300}`.
  Bad JSON arguments or an unknown tool give `done` with `is_error: true` and the reason, so the model can react.
  `call_id` is optional (one is made); `arguments` may also be given as an object.
- `POST /api/tools/approvals/{id}` `{"decision":"allow_once"|"allow_always"|"deny"}` -> the `done` object (the call
  runs now) or `{"status":"denied","content":"The user denied this tool call.","is_error":true}`. `allow_always` adds the
  site to `web.allowed_hosts` (or the tool to `mcp_trusted`); for writes and programs it is refused with 400. An
  approval is used once and lives 5 minutes: 404 `approval_not_found`, 410 `approval_expired`.
- `GET /api/tools/approvals` -> `{"data":[pending approvals]}` (for a page reload).
- `GET /api/tools/audit?limit=100` -> `{"data":[latest first]}` (at most 1000).

## Audit log

`<data>\tools\audit.jsonl`, one line per finished call, rotated at 16 MB (5 files kept: `audit.jsonl`,
`audit.1.jsonl` .. `audit.4.jsonl`):

```json
{"ts":1766300000.123,"call_id":"call_..","conversation_id":"conv_..","tool":"web_fetch","risk":"network","decision":"user_allow_once","arguments":"{...}","args_hash":"..","result_bytes":1234,"is_error":false,"duration_ms":812}
```

`decision` is `policy` (no question was needed, or the call was refused by the rules), `user_allow_once`,
`user_allow_always`, `user_deny` or `expired`. `arguments` is left out above 2 KB or with `audit_content: false`;
`args_hash` is the FNV-1a 64 of the arguments text.

## For integrators

- `src/server/hooks.h` (shared, verbatim) includes `src/tools/register.h`, so `src/tools/register.cpp` and the lane's
  modules are linked into every program that includes hooks.h; the routes register themselves at start-up.
- cmd_serve should call `nc::caps::set_data_dir(<--data-dir or "">)` and `nc::caps::set_tools(<--tools on|off>)` before
  the server is ready. Without them the lane uses `<root>\data` and on.
- The lane announces `features.tools` through `hooks::add_feature`.
- Test program: `build\t_caps_tools.exe [SCRATCH] [--net]` (no model, no GPU). `t_caps_tools --serve PORT [SCRATCH]`
  serves only the hook routes on 127.0.0.1 for manual tests of the page.
