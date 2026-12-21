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

## GPU status (temperature, power, throttling)

`nc serve` reads the GPU's status every 2 s through NVML, the monitoring library that ships with the NVIDIA driver
(`nvml.dll`, loaded at run time from the system folder or the driver's NVSMI folder). It only reads; it never changes
a GPU setting, and it does not touch what the engine computes. Without NVML the members are simply absent.

- `/health`: `"gpu":{"name":"NVIDIA GeForce RTX 5070 Ti","temperature_c":61,"power_w":182.4,"power_limit_w":300,
  "fan_pct":42,"clock_mhz":2610,"throttle":["power"],"util_pct":97}`. A value the board does not report is left out.
  `throttle` lists what holds the clock down: `power` (power limit), `thermal` (software or hardware thermal
  slowdown), `hw_slowdown`, `power_brake`. Idle and fixed application clocks are not listed.
- `/metrics`: `nc_gpu_temperature_celsius`, `nc_gpu_power_watts`, and `nc_gpu_throttle{reason="power|thermal|hw_slowdown|power_brake"}`
  (0 or 1).
- `/health` `features`: `gpu_status` (true when NVML answers), `keep_awake` (always true in this build).
- The device read is NVML index 0, which is the engine's GPU on a one-GPU machine.

## Sleep, resume and keep-awake

- While a request is being worked on, the engine asks Windows not to put the PC to sleep (the display may still turn
  off). When the request ends, the PC may sleep again as usual. Sleep that you choose yourself (Start menu, lid, power
  button) is not prevented.
- A request that spans a sleep keeps running after the PC wakes up.
- `/health`: `"power":{"keep_awake":true,"last_suspend":1766300000,"last_resume":1766300100}`. `keep_awake` is true
  while a request holds the PC awake. The times are Unix seconds, or `null` before the first sleep or wake-up of this
  run. The engine's log gets one line on each sleep and wake-up.

## When the GPU is lost (driver reset, device removed)

- If the GPU fails in a way the engine cannot recover from (a driver reset or timeout, a device that was removed, an
  illegal address), the engine prints one `fatal: the GPU was lost ...` line. Every request then gets
  `503 {"error":{...,"code":"device_lost"}}`, and after 2 s the engine exits with **exit code 3**.
- `start.ps1` restarts the engine when it exits with code 3. It waits 5 s before the first restart, 30 s before the
  second and 120 s before the third. After 3 restarts within 10 minutes it gives up and says so. While it waits,
  Q or Ctrl+C stops it. The chat page sees the connection drop, then the model loading again, then normal answers.
- Other exit codes are not restarted, as before.
- `nc run` and the other commands are unchanged: a GPU error still ends them with exit code 1.

### Notes for the other lanes and the integrator

- New files: `src/gpu/nvml.h/.cpp` (NVML reader and formatting) and `src/common/opsrt.h/.cpp` (registrations in
  `hooks.h`: `on_busy`, two `health` members, `metrics`, two `features`). The sampler thread, the sleep/resume
  notification and the device-loss handler are only started for `nc serve` (`opsrt::start_serve()` at the top of
  `configure_kernel_cache` in main.cpp). main.cpp gets one `#include "common/opsrt.h"`.
- `src/gpu/cuda.h`: `gpu::is_device_lost_error(code)` and `gpu::set_device_lost_handler(fn)`. When a CUDA call fails
  with a sticky code and a handler is installed, the handler runs on that thread. It sets `hooks::device_lost()`,
  waits 2 s, then ends the process with code 3, without running exit handlers, because they would call into the dead
  context. The failing thread never returns. The api lane must check `hooks::device_lost()` before each job, and also
  while it waits for a running job, because the engine thread is stuck in the handler and never finishes that job.
  Without a handler, the behaviour is as before (`fatal: CUDA error ...`, exit code 1).
- Sticky codes: 3, 4, 46, 101, 214, 700, 702, 709, 714-719, 999. Out of memory (2) is not one of them. A failed
  `cuMemAlloc` with a sticky code now reports the CUDA error instead of "GPU out of memory".
- On a device loss, the usage statistics of that run are not saved, because the process ends without its normal
  shutdown.
- start.ps1 restarts the relay together with the engine, because the relay is given the engine's process id.
- The api lane calls `hooks::on_busy()` on the engine thread around each job (contract E3). Until it does, keep-awake
  does nothing.
