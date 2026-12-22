# Tool sandbox (nc-sandbox.exe)

Version 1.2 lets the model run tools: scripts, interpreters and local MCP servers. Each of these programs is started
through a small broker, `nc-sandbox.exe`, which puts it in a box before it runs. This page says what the box blocks,
what it only makes harder, what it does not cover, and how to use it.

The broker is Win32 only. It needs no administrator rights. It changes no system setting, no security setting and no
firewall rule.

## What the box is made of

For every call the broker:

1. **Checks the folders it is asked to grant.** Each path is resolved first: junctions and symbolic links are followed,
   so a grant is judged by where it really points. A grant is refused if it:
   - is a drive root, a network (UNC) path, a device path or a relative path;
   - is or contains the user profile or `C:\Users`;
   - is inside, or contains, Windows, Program Files, ProgramData, the engine's own folder (the broker's folder and every
     `--deny-root`), the broker's state folder or the scratch base;
   - is inside `AppData`. Only `%LOCALAPPDATA%\Programs` and `%LOCALAPPDATA%\Python` are allowed, because interpreters
     are installed there;
   - is or contains a credential folder of the profile (`.ssh`, `.aws`, `.azure`, `.gnupg`, `.kube`, `.docker`,
     `.config`, `.git-credentials`, `OneDrive`);
   - is outside every `--allow-root` the caller gives. With no allow-root, no grant is possible;
   - holds more than 200,000 entries.

   If one grant is refused, the whole call is refused and nothing runs.
2. **Gives the call its own identity.** This is a new AppContainer package SID, made for this call only. Its profile
   is created for the call and deleted afterwards. Calls do not share an identity, so they do not share access.
3. **Writes a journal** in the state folder (`%LOCALAPPDATA%\ChonkStream\sandbox` by default). It lists the identities,
   folders, scratch folder and profile of the call. The journal is written *before* any access is given.
4. **Adds access entries** for that identity: read and execute on each granted folder, and on the scratch folder
   `<scratch base>\<call id>` (read only at level 0, read and write from level 1). All edits go through one named
   mutex, so two brokers cannot overwrite each other's changes.
5. **Starts the program suspended, already inside a job object** with these limits:
   - number of processes (`--procs`, default 16);
   - committed memory of the whole job (`--mem-mb`, default 1024);
   - user-mode CPU time (`--cpu-s`, default 30);
   - wall time (`--wall-s`, default 30), enforced by the broker;
   - kill-on-close, so nothing outlives the broker; no breakaway;
   - every UI restriction: no clipboard read or write, no desktop switch, no global atoms, no display settings, no
     system parameters, no shutdown, and no handles to windows outside the job.

   The program also gets:
   - only its three standard handles, which are pipes. Nothing else is inherited;
   - a minimal environment, rebuilt from scratch (see below);
   - the scratch folder as its current directory;
   - output capped at `--out-max` bytes each for stdout and stderr (default 1 MiB). The rest is read and dropped.
6. **When the main process exits**, every process still in the job is killed. Then the broker removes the access
   entries, deletes the scratch folder (unless `--keep-scratch`), the profile and the journal, and prints one JSON
   result. If `--log` is given, it also appends one JSON line to that file.
7. **If a broker dies** (crash, kill, power loss), the job closes and its processes die. The next broker start, or
   `nc-sandbox cleanup`, reads the journals of dead brokers and removes their entries, scratch folders and profiles.
   A broker counts as dead when its process id and start time no longer match a running process.

### Levels

| level | files | network |
|---|---|---|
| 0 | read the granted folders, nothing writable. The call's own profile folder is made read-only too. | no network capability: loopback, LAN and internet all blocked |
| 1 | level 0, plus write in the scratch folder of the call. `%TEMP%` is the call's own profile folder, deleted after the call. | as level 0 |
| 2 | as level 1 | `internetClient` capability: outbound internet. Loopback and LAN stay blocked. `HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY` (and the lower-case forms) point to `--proxy` when given. |

### The fallback token (`--fallback`)

`--fallback no` is the default. The call runs in an AppContainer, or it is refused.

`--fallback auto` uses a restricted, low-integrity token only when the AppContainer cannot be set up. `--fallback only`
always uses that token, for a tool that is known to break inside an AppContainer.

The fallback token is never the user's full token:
- every privilege except bypass-traverse is removed;
- the integrity level is low, so nothing can be written that is not labelled low;
- it has restricting SIDs: a new random SID for the call, the runtime SID, `BUILTIN\Users`, `RESTRICTED`, the logon SID
  and `Everyone`. Every access must pass both the user's check and a check against these SIDs.

It uses the same job object, the same grants, the same environment and the same scratch folder. **It gives no network
isolation at all**, loopback included: the result says `"network":"not_isolated"`. The broker never runs anything
unprotected. If neither the AppContainer nor the token can be set up, the call is refused.

### Runtime grants (interpreters)

`nc-sandbox runtime-grant <dir> --allow-root <dir>` gives every sandboxed call permanent read and execute access to an
interpreter folder, such as a Python or Node install. It goes through a fixed capability SID, plus a fixed SID for the
fallback token. This saves re-granting about 600 to 20,000 files on every call. The same checks as `--grant` apply.
`runtime-revoke <dir>` removes the grant. `runtime-list` shows the folders. The list is kept in
`<state dir>\runtime.txt`. This is the only setting that stays between calls, and it is read-only.

### Environment of the command

The command sees only these variables:
- `SystemRoot`, `windir`, `SystemDrive`, `ComSpec`, `PATHEXT`, `OS`, `PROCESSOR_ARCHITECTURE`, `NUMBER_OF_PROCESSORS`;
- `PATH`: System32, Windows, Wbem, WindowsPowerShell, plus each `--path-add`. Each `--path-add` must point into a grant,
  a runtime grant or Windows;
- `PSModulePath`;
- `TEMP` and `TMP`: the profile folder of the call in an AppContainer, the scratch folder under the fallback token;
- `LOCALAPPDATA` (AppContainer only): Windows rewrites it to the call's profile folder;
- `PYTHONDONTWRITEBYTECODE=1`, `PYTHONNOUSERSITE=1`, `PYTHONIOENCODING=utf-8`;
- `NC_SANDBOX_LEVEL`, `NC_SANDBOX_ISOLATION`;
- the proxy variables at level 2;
- each `--env NAME=VALUE`. Names that the broker sets itself are refused.

No user name, user profile path, `APPDATA`, token or key of the user is passed.

## What is enforced (checked by negative tests, `tests/t_sandbox.cpp`)

The following were each tried and refused. They were checked at levels 0 and 1, and under both the AppContainer and
the fallback token unless the line says otherwise.

**Reading files**
- A file of the user profile, and the profile listing.
- A file next to the engine.
- A folder outside the grants.
- A file through a junction placed inside a granted folder. The access entries are not carried through the junction:
  its target's DACL stays unchanged.
- `C:\ProgramData` (AppContainer).

**Writing files**
- The granted folders.
- The scratch folder at level 0.
- `%TEMP%` and `%LOCALAPPDATA%` at level 0.
- The user profile, `AppData\LocalLow`, `C:\Users\Public` and `C:\ProgramData`.
- At level 1, writes land in the scratch folder only.

**Network (AppContainer)**
- Level 0: a connection to a local test server, and to a public address (one TCP connection attempt).
- Level 2: a connection to the loopback test server. The server saw no connection.

**Processes and other resources**
- Reading the clipboard.
- A process that survives the call. Breakaway from the job is refused, and the detached child is dead after the call.
- A child process when `--procs 1`.
- Allocating 512 MB under a 64 MB limit.
- Running past the CPU limit (stopped about 2 s in) and past the wall limit.
- Output beyond the cap: it is cut and reported.
- A handle the broker inherited: it is not usable in the command.

**Grant policy and cleanup**
- Refused grants, each checked to be refused before anything runs: the drive root, the profile, `C:\Users`, System32,
  the engine folder, a folder outside the allow-list, `AppData`, the scratch base, a junction leading out of the
  allow-list, a UNC path, a relative path, a relative program path, and any grant when no allow-root is given.
- Stale grants. With the broker killed after the grants, the entries, scratch folder and profile were all present, and
  `cleanup` removed them. With the broker killed while the command and its child ran, both died at once, and `cleanup`
  removed the rest.
- After the whole suite, no journal, no AppContainer profile and no entry of ours were left. The DACL of a granted folder
  was byte-identical before and after each call.

**The log**
- It holds no output, and no argument unless `--log-args` is given.

**Positive tests**
- `cmd /c echo`, Windows PowerShell 5.1 (`-NoProfile`) and Python 3.14 (reading stdin) run and return their output at
  levels 0, 1 and 2, under both the AppContainer and the fallback token.
- Python also runs with a runtime grant alone, and cannot run once it is revoked.
- Measured on this machine: Python with a per-call grant of about 600 files took about 160 ms in total; with a runtime
  grant it took about 50 ms.

## What is only reduced

- **Reading the system.** An AppContainer can read what Windows grants to *ALL APPLICATION PACKAGES*: Windows,
  Program Files, and much of `HKLM`. The fallback token can also read what `BUILTIN\Users` or `Everyone` can read,
  such as `C:\ProgramData`. These locations normally hold no user secrets, but a tool can learn which software is
  installed.
- **System services.** RPC, COM and named-pipe endpoints that accept AppContainer callers are still reachable. The
  attack surface of the kernel and of these services is reduced, not removed.
- **CPU time.** Only user-mode time is limited. Kernel time and wall time are bounded by `--wall-s`.
- **The process limit** counts processes alive at the same time, not the processes started over time.
- **Disk use.** Writes in the scratch folder or the call's profile folder are not capped in size.
- **What the command was denied** at run time is not seen. Windows only reports a denial to the program. The JSON
  `denied` list holds the grants the broker refused, and `limits_hit` holds the limits that were reached.

## What is NOT protected

- **Level 2 does not block direct connections to public addresses.** The `internetClient` capability allows any
  outbound internet connection. Allowing one proxy only would need a firewall rule (Windows Filtering Platform), which
  needs administrator rights. The test confirmed it: a direct connection worked, and the result says
  `"network":"internet_direct_not_blocked;loopback_blocked;private_network_blocked"`.

  The proxy variables are advice to well-behaved clients. A proxy listening on `127.0.0.1` is **unreachable** from an
  AppContainer, because of loopback isolation (the exemption needs administrator rights). The result says
  `"proxy_note":"loopback_proxy_unreachable_from_appcontainer"`.

  Advice for 1.2: give level 2 only to tools that need the web, and prefer the engine's own `web_fetch` tool. It
  enforces its rules in the engine: no private addresses, the redirect limit and host approval. Do not rely on the
  proxy for a sandboxed program.
- **The LAN at level 2** is blocked because the `privateNetworkClientServer` capability is not given. That is Windows'
  rule; it was not measured here (no LAN request was made).
- **Network isolation depends on the Windows firewall service.** AppContainer network isolation is enforced by the
  Windows Filtering Platform rules of that service. On a machine where it is turned off or replaced, it may not hold.
  The level-0 test shows whether it holds on a given machine.
- **The fallback token has no network isolation**: internet, LAN and loopback, including the engine's own server, are
  all open. This is why `--fallback` defaults to `no`.
- **What the command does with what it may read.** At level 2, a tool may read a granted folder and send it to the
  internet. Grant only what the task needs. Use level 2 only with folders whose content may leave the machine.
- **Output given back to the model** is untrusted text. The broker only escapes it as JSON.
- **Hard links.** A link that already exists inside a granted folder to a file elsewhere makes that file readable
  through the grant. It is the same file, and the access entries are on the file. Junctions and symbolic links are not
  affected.

## Use

```
nc-sandbox run --level 1 --grant D:\notes --allow-root D:\notes --deny-root <engine folder> --deny-root <data folder>
               --scratch-base <data>\tools\run --log <data>\tools\sandbox.jsonl -- C:\Windows\System32\cmd.exe /c dir
```

Exit code of `nc-sandbox`:
- 0: the command ran. Its own exit code is in the JSON;
- 2: refused, nothing ran;
- 3: internal error;
- 1: usage error.

The result has these fields:
- `ok`, `refused`;
- `level`, `isolation`, `network`, `proxy_note`;
- `exe`, `argc`, `args_hash`;
- `grants`, `denied`, `reparse_points_in_grants`;
- `limits`, `limits_hit` (`wall_time`, `cpu_time`, `memory`, `processes`, `output`, `leftover_processes_killed`);
- `exit_code`, `exit_reason`;
- `stdout`, `stderr`, `stdout_truncated`, `stderr_truncated`;
- `peak_memory_bytes`, `scratch` (when kept), `stale_cleaned`, `duration_ms`.

The log line holds the same fields without `stdout` and `stderr`. Arguments are logged only with `--log-args`.

From C++, include `src/tools/sandbox_client.h`. It is header-only:

```cpp
nc::sandbox::Request q;
q.level = 0;
q.program = L"C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe";
q.args = {L"-NoProfile", L"-NonInteractive", L"-File", script};
q.grants = {folder};
q.allow_roots = {folder};
q.deny_roots = {engine_dir, data_dir};
q.scratch_base = data_dir + L"\\tools\\run";
nc::sandbox::Result r = nc::sandbox::run(q);   // r.ran, r.refused, r.out, r.err, r.exit_code, r.limits_hit
```

`nc::sandbox::cleanup_stale(broker, state_dir)` runs the stale cleanup. Call it once at `nc serve` start.

## Notes for the integration

- **Build.** `tools\sandbox\build_sandbox.ps1` builds `build\nc-sandbox.exe`, `build\sb-probe.exe` and
  `build\t_sandbox.exe`, one compilation at a time. For `build.ps1`, the owner of that file should add
  `'nc-sandbox' = 'tools\sandbox\nc_sandbox.cpp'` and `'sb-probe' = 'tools\sandbox\sb_probe.cpp'` to `$programs`. The
  libraries are found from the includes: `<bcrypt.h>` and `<winsock2.h>`. `tests\t_sandbox.cpp` is already built by
  `build.ps1 t_sandbox`. Ship `nc-sandbox.exe` next to `nc.exe`: the client looks for it there.
- **Tests.** `t_sandbox <scratch folder> [--no-public]` runs them. An optional Python copy in `<scratch>\py`
  (`python.exe`, the DLLs, `Lib` and `DLLs`) enables the interpreter tests. They do not need the model or the GPU,
  and they take under a minute.
- **Suggested levels.** `run_powershell` and `run_python`: level 0, or level 1 when the tool writes files. Local MCP
  servers: level 0 or 1, with their own folder granted. Level 2 only for an MCP server that must reach the web, and
  with the user's explicit approval.
- **Options for the engine.** `--stream` connects the command to the broker's own standard handles (MCP servers; the JSON
  result goes to stderr). `--stdin-file NAME` puts standard input in a file of the scratch folder. `--env-pass NAME` and
  `--proxy-pass` take a value from the broker's own environment (`NC_SBX_ENV_<NAME>`, `NC_SBX_PROXY`), so that a key or
  a token is not on a command line.
- **PowerShell at level 0** gives a `-Command` line only its constrained language, because nothing is writable. A script
  file (`-File`) runs normally.
- **What stays registered** after normal use: nothing per call. Each profile is deleted at the end of its call, or by
  the next cleanup after a crash. Runtime grants stay until they are revoked.
