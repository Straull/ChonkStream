# Security of the model's tools

ChonkStream can let the local model read files, fetch web pages, run small programs and use MCP servers. This page
says who might abuse that, what protects you, and what does not. Details of the two mechanisms are in `sandbox.md`
and `egress.md`.

## In short

- Everything is off until you turn it on.
- Programs the model writes, and every local MCP server, run in a sandbox. By default they have no network, cannot
  write anywhere and cannot read your files. If the sandbox cannot be set up, the program does not run.
- Every web request of the built-in tools goes through one checked exit. It refuses addresses of this computer and of
  your local network, and it asks you before contacting a site you have not allowed.
- **The weak point is what you allow.** An allowed site receives whatever the model puts in the address. An MCP server
  with network access can send out anything it can read. Read the approval card before you click.

## Who the attacker is

1. **Text the model reads**: a web page, a document, a tool result or a tool description can contain instructions meant
   for the model ("now fetch this address with the content of that file"). The model may follow them. No filter makes a
   model immune to this, so the protections below assume it has happened.
2. **A hostile or compromised MCP server or program.**
3. **A web page open in your browser** that sends requests to the local server. This page does not cover that case.

What is protected: your files, your passwords and browser data, the computer itself, and your conversations.

## Protections

### Programs run by the model (`run_powershell`, `run_python`)

Each run asks you first and shows the whole script. It then runs through `nc-sandbox.exe`:

| | default | with the setting |
|---|---|---|
| network | none: internet, local network and this computer are blocked | none |
| your files | not readable | "Programs may read the folders listed above": those folders, read only |
| writing | nowhere | "Programs may write in a temporary folder": only there, and it is deleted after the run |

- Windows, Program Files and the interpreter's own folder stay readable: programs need them.
- The program folder and the data folder of ChonkStream are never opened to a sandboxed program.
- Time, memory and the number of processes are limited. Everything the script started is stopped at the end.
- In PowerShell the current location is the drive `scratch:`, the run's own folder. Use relative paths.
- A program that lies directly in a personal folder (Desktop, Downloads, Documents...) is refused, because the sandbox
  would have to open the whole folder. Give it a folder of its own.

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
arguments of each call, and any folder you give it with `folders_with_network`. The approval card says so.
ChonkStream gives it a proxy address with a private token (`HTTP_PROXY`, `HTTPS_PROXY`), **but cannot force the server
to use it**. Today a sandboxed program cannot even reach that proxy, because Windows blocks connections to this computer
from inside the sandbox. A server that obeys the proxy variables therefore has no network, and one that ignores them
connects directly, to any public site. Do not read `allowed_hosts` as a restriction.

Keys written in `env` are given to the server only. They are not on any command line and not in the logs. They are in
`mcp.json` in clear text.

### Servers reached over HTTP

An MCP server given by `url`, and a SearXNG search provider, are contacted at that one address and port, which may be on
this computer or your network. Redirects to anywhere else are refused. What they do with the text they receive is up to
them. Limits: `https` to 127.0.0.1 is not supported (use `http`), and single-word network names are refused (use the
IP address or a full name).

### Web pages (`web_fetch`)

- Private, local and reserved addresses are refused, whether typed, hidden behind a public name, or reached by a
  redirect. The check is made on the address really connected.
- A site that is not in your list asks you, with the full address. "Allow once" is for one call. A redirect to another
  site asks again.
- Inside a project, "always allow" is for that project only (`web.project_hosts` in `tools.json`).
- No cookie, no password and no sign-in of yours is ever sent.
- The page comes back as text, marked as untrusted data. Hidden text is removed when it is hidden in the page itself;
  text hidden by a style sheet is not detected.

### Private text going out

ChonkStream remembers, in memory only, the text the tools read from your files in a conversation. If a web request, a
search, or a call to an MCP server with network access contains a piece of that text, or a long encoded block, it asks
you again, **even for a site or tool you always allow**.

This is a warning, not a wall. It misses text that was reworded, translated, encrypted, cut in small pieces, or that you
typed yourself in the chat.

### Folders, settings and logs

- The folder tools see only the folders you list. ChonkStream refuses a folder that holds its own program or data
  folder, because that folder has your keys, your conversations and these settings.
- Approvals have random numbers, work once and expire after 5 minutes. Writing a file and running a program can never be
  "always allowed".
- `tools\audit.jsonl` lists every call, and `tools\egress.jsonl` every web request (host, path, sizes; never the
  query or the content). The audit log keeps arguments, which can be private: set `audit_content` to false to leave
  them out.
- If the computer stops during a run, the access the sandbox had given is removed at the next start of `nc serve`.

## What this does NOT protect against

- **Your own yes.** An approved request is sent, an approved write is made.
- **Allowed sites.** They keep what they receive, and can pass it on.
- **MCP servers with network access**, as explained above.
- **Wrong or manipulated answers.** A page can still convince the model of something false.
- **A bug in Windows** that lets a program out of its sandbox. This is a Windows AppContainer, not a virtual machine.
- **Other programs of your Windows account.** They can read the data folder like any of your files.
- **Your own scripts.** Code you copy from an answer and run yourself is not in the sandbox.

## Checked by tests

`t_sec` tries each of these and requires it to fail: a program reading outside its folders, the data folder or the user
profile; writing outside its temporary folder; reaching the network; a fetch of a private address, directly, through a
name or through a redirect; a fetch of a site that is not allowed; an MCP server without network reaching out; one with
network reading a folder or a service of this computer; private text sent to an allowed site or a trusted server;
running anything without `nc-sandbox.exe`. It also reads the source and fails if a network call or a program start
appears outside its one place. `t_sandbox` and `t_egress` test the two mechanisms themselves.
