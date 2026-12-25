# ChonkStream demo recorder

`record_demo.py` records the real ChonkStream chat page (`web/chat.html`) while the engine (`nc.exe`) answers a
question, and writes an animated GIF for the README: the question typed, the thinking, the answer being written with its
speed in the message box, and the line at the top of the box that shows from which memory the experts came.

Requirements: Windows with Microsoft Edge (installed with Windows), Python 3 with numpy (the toolchain's Python has
it). No other package, no download, no network: the browser runs headless with a temporary profile, its DevTools port
is on 127.0.0.1, and every address that is not on this machine is made unreachable.

## Before you record

The pictures are public. The page lists the saved chats and projects, so record with a server that has none: give it a
new, empty data folder, for example

```powershell
.\start.ps1 -NoBrowser -EngineArgs '--data-dir C:\chonk-demo-data'
```

The recorder stops with a message when the page does not open on an empty chat. The page is then at
`http://127.0.0.1:8080/`. Ask one question first over the [API](../../docs/API.md): the first answer after a start is not
typical, and a question asked over the API is not saved as a chat.

## Use

```
python tools\demo\record_demo.py --url http://127.0.0.1:8080/ --prompt "In three short sentences, why is the sky blue?" --out demo.gif
```

The tool prints what it does: browser started, page loaded, prompt sent, the end of the answer, the figures that the page
shows, the errors in the page's console, browser stopped, temporary profile deleted, and the GIF's size, frame count,
duration and frame rate.

Useful options (all have defaults): `--width 1180 --height 750` (page size in pixels), `--fps 12` (frames captured
per second), `--theme light|dark`, `--effort low|high|max` and `--max-tokens N` (the page's own settings: thinking time
and longest answer), `--reasoning-pane page|open|closed` (the page opens with the pane closed), `--type-cps 45` (typing
speed), `--hold 3` (seconds the last frame stays), `--max-seconds 60` (after this, Esc stops the answer and the
recording ends), `--png FILE` (also a still picture of the finished page), `--colors 255`, `--scale 1.0`, `--edge PATH`,
`--profile-dir DIR` (a new, empty folder for the temporary browser profile; deleted afterwards).

To keep the encoding away from the running engine, record with `--frames DIR`, stop the engine, then write the GIF with
`--encode-only DIR --out demo.gif`.

Playback is real time: each frame is shown for the time that really passed between two captures, so the speed seen in
the GIF is the engine's, while the recorder also uses some of the processor. The page at 12 frames per second makes about
0.2 MB for 13 s. For a smaller file, lower `--fps` or record a shorter answer, rather than `--scale` (text gets less
legible).

## Files

- `record_demo.py`: the recorder (minimal WebSocket client for the DevTools protocol, PNG reader, GIF writer with one
  global palette of the page's own colours and LZW, frames stored as the changed rectangle with transparency).
- `test_gif.py`: checks the PNG reader and the GIF writer against an independent decoder (`python test_gif.py`), and
  decodes a given GIF (`python test_gif.py FILE.gif`).
