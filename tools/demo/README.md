# ChonkStream demo recorder

`record_demo.py` records the real ChonkStream chat page (`web/chat.html`) while the engine (`nc.exe`) answers a
prompt, and writes an animated GIF for the README: the answer being written, and the statistics strip above it
(tokens per second, tokens, time to first token, and, when the engine sends them, the share of expert lookups served
from VRAM or RAM, SSD reads per token, experts resident in VRAM and RAM, VRAM and RAM in use).

Requirements: Windows with Microsoft Edge (installed with Windows), Python 3 with numpy (the toolchain's Python has
it). No other package, no download, no network: the browser runs headless with a temporary profile, its DevTools port
is on 127.0.0.1, and every address that is not on this machine is made unreachable.

## Use

1. Start ChonkStream as usual and wait until it is ready: `.\start.ps1 -NoBrowser` (the chat page is then at
   `http://127.0.0.1:8080/`).
2. In another window:

```
python tools\demo\record_demo.py --url http://127.0.0.1:8080/ --prompt "In three short sentences, why is the sky blue?" --out demo.gif
```

The tool prints what it does: browser started, page loaded, prompt sent, number of frames, the answer's end, browser
stopped, temporary profile deleted, and the GIF's size, frame count, duration and frame rate.

Useful options (all have defaults): `--width 1000 --height 640` (page size in pixels), `--fps 4` (frames captured
per second), `--colors 255`, `--scale 1.0`, `--theme light|dark`, `--effort low|high|max` and `--max-tokens 512`
(the page's own Thinking and Answer length settings), `--max-seconds 60` (after this, Esc stops the answer and the
recording ends), `--hold 3` (seconds the last frame stays), `--edge PATH`, `--profile-dir DIR` (a new, empty folder for
the temporary browser profile; deleted afterwards).

Playback is real time: each frame is shown for the time that really passed between two captures, so the speed seen in
the GIF is the engine's. To stay under about 3 MB, lower `--fps` or `--colors`, or record a shorter answer, rather
than `--scale` (text gets less legible).

## Files

- `record_demo.py`: the recorder (minimal WebSocket client for the DevTools protocol, PNG reader, GIF writer with one
  global palette and LZW, frames stored as the changed rectangle with transparency).
- `test_gif.py`: checks the PNG reader and the GIF writer against an independent decoder (`python test_gif.py`), and
  decodes a given GIF (`python test_gif.py FILE.gif`).
