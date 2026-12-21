# Operations (ops lane): configuration file, profiles, new options

## nc.toml

nc reads `nc.toml` from its root folder when the file exists. The root folder is the folder of nc.exe, or its parent
when that folder is named `build`. Use `--config FILE` to read another file, or `--config off` to read none.
Without a file, nc behaves exactly as 1.1.0.

```toml
# nc.toml
default-profile = "daily"        # optional; --profile NAME picks another one
ram-gb = 12                      # top level: every command

[serve]                          # nc serve only (also [run], [bench])
port = 8090
page = 'web\chat.html'           # 'literal string': backslashes stay as they are

[profile.daily]
ram-gb = 17
quiet = true                     # switches (flags) take true or false

[profile.daily.serve]
game-mode = "auto"

[profile.small]
ram-gb = 8
```

- Keys are the long option names without `--`. A key nc does not know is an error that names the key and its line, and
  so is anything outside the supported subset (see below). `config`, `profile`, `help` and `version` cannot be set in
  the file.
- Precedence, highest first: command line, profile command table (`[profile.NAME.serve]`), profile
  (`[profile.NAME]`), command table (`[serve]`), top level, built-in default.
- Values: `"basic strings"` (escapes `\" \\ \n \t \r \b \f \uXXXX \UXXXXXXXX`), `'literal strings'`, integers, floats,
  `true` / `false`, and one-line arrays of strings. A switch (an option without a value, like `quiet`) takes `true`
  or `false`. `false` turns off a switch that a lower layer turned on. An option that takes a value accepts `true` /
  `false` as `on` / `off`. An array is joined with `,` (`;` for `allow-dir`).
- Not supported: multi-line strings and arrays, dotted or quoted keys, `[[arrays of tables]]`, dates, inline tables.
- Relative paths in the file are passed on unchanged, so they are relative to the working directory, as on the
  command line.
- `nc help` does not read the file, so a broken file never hides the help text. Every other command stops with the
  file's error.
- `start.ps1 -Profile NAME` passes `--profile NAME`. start.ps1 always passes `--host`, `--port`, `--page`,
  `--quit-on-stdin` and `--ckpt` itself, so those keys in the file have no effect under start.ps1.

## nc config

`nc config [show] [serve|run|bench] [--config FILE|off] [--profile NAME] [options]` prints the file and profile in
use. It then prints every option that the command line and the file set for that command (serve by default), as
`name = value   (cli|profile:NAME|file)`, and the data folders (root, data-dir, workspace, sessions, prompt-cache,
tools, retrieval, logs, tools.json, mcp.json). It loads no model.

## New command-line options (all lanes; parsed and listed in nc help)

| option | default |
|---|---|
| `--version` | (prints the version; handled by the api lane) |
| `--data-dir DIR` | `data` in the root folder. When it is given, the workspace moves to `DIR\workspace` unless `--workspace-dir` is also given |
| `--sessions-gb N` | 64 |
| `--prompt-cache-gb N`, `--prompt-cache-min T` | 0 (off), 4096 |
| `--request-log FILE\|off`, `--log-content` | `data\logs\requests.jsonl`, off |
| `--tools on\|off`, `--mcp on\|off` | on, off |
| `--url URL`, `--allow-dir "A;B"` (nc mcp) | `http://127.0.0.1:8080`, the current folder |
| `--config FILE\|off`, `--profile NAME` | `nc.toml` in the root folder |
| `--game-mode off\|auto`, `--game-vram-gb N` | off, 2 |

A build without a feature accepts that feature's options and ignores them. Only `--game-mode` has its value checked
at parse time.

## Notes for the other lanes and the integrator

- `src/server/hooks.h` was added verbatim from the contract (E3).
- `config::json_object()` (src/common/config.h) returns `{"file":"nc.toml","profile":"daily"}`, with `null` members
  when there is no file or profile. config.cpp registers it as a health hook (`"config":{...}`). The api lane can put
  the same object into the run report.
- config.cpp registers the hook command `config`. parse_args passes the words after a hook command in `kv["_args"]`.
  Other commands still refuse positional words.
- main() got a minimal generic hook-command dispatch so that `nc config` works on this branch. At integration, keep
  the api lane's main() dispatch (contract E5). It must also look up `hooks::commands()`.
- parse_args does not read the file for `help`, `--help` or `--version`.
