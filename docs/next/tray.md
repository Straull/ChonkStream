# Notification-area tray (nc_tray.exe)

A small Windows companion that shows the state of the local ChonkStream server and starts or stops it. Win32 only,
no extra library, talks only to 127.0.0.1, sends nothing anywhere.

Build: `.\build.ps1 nc_tray` gives `build\nc_tray.exe`. Run it (double-click, or the Start-menu shortcut below).

## Icon and tooltip

| Icon | State | GPU memory |
|---|---|---|
| hollow grey ring | stopped: nothing answers and no engine process runs | free |
| amber disc | loading (the relay says "loading", or an engine process runs but does not answer yet) | in use |
| green disc | model loaded, idle | in use |
| blue disc with a white dot | model loaded, generating | in use |

A filled disc always means the model holds GPU memory; the tooltip says it in words ("model LOADED ... uses GPU
memory"), so a forgotten server in a minimised window is never invisible. The state comes from `GET /health` on
127.0.0.1, every 2 s (every second while loading or generating).

Balloons: when the model has finished loading, when the server stops, and when a generation that lasted at least
`--notify-after` seconds (default 20, 0 = never) finishes.

## Menu

Double-click opens the chat page. Right-click:

- Open the chat page (`http://127.0.0.1:<port>/`)
- Start the server: runs `start.ps1 -NoBrowser -Port <port>` in a new, minimised console window (it stays in the
  taskbar; first-run questions of start.ps1 appear there).
- Stop the server (frees the GPU): the same as pressing Q in the start.ps1 window, so the engine stops cleanly and
  saves its usage statistics. An engine started some other way gets Ctrl+C in its console. The engine is never
  killed; if it is still running after 60 s a balloon says so.
- Restart the server (stop, then start).
- Open the log folder (`logs\` next to start.ps1).
- Quit (the server, if running, keeps running).

## Options

| Option | Meaning |
|---|---|
| `--port N` | port of the chat page. Default: `Port` of start.settings.json (start.ps1 now saves the last port it used), else 8080 |
| `--hotkey SPEC` | global hotkey that opens the chat page, e.g. `Ctrl+Alt+C` (modifiers Ctrl, Alt, Shift, Win; a letter, digit or F1..F24). Off by default |
| `--notify-after S` | see Balloons |
| `--command NAME` | sends `open`, `start`, `stop`, `restart`, `logs` or `quit` to the running tray (for scripts) |
| `--root DIR` | folder of start.ps1 (default: found from the location of nc_tray.exe) |
| `--poll-ms N`, `--engine-name NAME` | polling period; process name of the engine (default nc.exe) |
| `--start-cmd CMD`, `--stop-cmd CMD` | replace the built-in start / stop with a command line |
| `--trace FILE`, `--no-shell` | log states and actions; log instead of opening pages and folders (tests) |

One tray per user session. `tools\tray\mock_health.py` is a stand-in server for trying the tray without the model.

## Shortcuts, never automatic start

The tray does not start with Windows by itself.

```
.\tools\tray\install_shortcuts.ps1                     Start menu > ChonkStream: "ChonkStream" and "ChonkStream tray"
.\tools\tray\install_shortcuts.ps1 -Hotkey Ctrl+Alt+C  the tray shortcut passes --hotkey
.\tools\tray\install_shortcuts.ps1 -LogonTask          also start the tray (not the engine) at logon (a scheduled task of your account)
.\tools\tray\install_shortcuts.ps1 -Remove             remove the shortcuts and the logon task
.\tools\tray\install_shortcuts.ps1 -PrintOnly          show what it would do
```
