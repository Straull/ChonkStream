# Gaps closed before the merge

## MCP servers that check their folder when they start

A new MCP server runs once without network and without your folders, only to list its tools (`security.md`, "approved once, then
pinned"). Many servers that work on a folder refuse to start when that folder is missing, so they could never be approved. Now an
argument or a variable that names a folder of `sandbox.folders` (or `cwd`), or a folder below one, names an **empty temporary
folder** in that first session. The folder is made for that run, is read-only for the server, and is deleted when it stops. The
review card lists the folders that were replaced. After your approval the server gets the real folders, with the access the card
shows, and its tools are compared again.

```json
{"mcpServers":{"notes":{"command":"C:/tools/mcp-notes.exe","args":["--root=D:/notes"],"sandbox":{"folders":["D:/notes"]}}}}
```

- Recognised: `D:/notes`, `--root=D:/notes`, a variable of `env` whose whole value is the folder; upper and lower case and both
  slashes are the same. Not recognised: a path in the middle of a longer text, a list of paths in one argument.
- An argument that names a file, or a folder that is not declared, is passed as it is. The server cannot read it.
- A server that puts its folder in the text of its tools asks a second time, because that text changes.
- API: the `review` of `GET /api/mcp/servers` has `empty_folders`. `nc-sandbox run` has `--empty-dir NAME` (an empty folder in
  the scratch folder).

## Python package in the distribution

`tools\make_dist.ps1` copies the Python package to `dist\python`, and the release archive has it as `python\`. It is source text;
nothing is installed.

## For developers

`NC_GAME_MODE_TEST=FILE` with `nc serve --game-mode auto`: the automatic game mode behaves as if a full-screen application ran while
FILE exists. Windows is not asked. For tests only.
