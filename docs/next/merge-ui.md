# Chat page, local workspace and vision (merged into 1.2 development)

This note lists what a user needs to know about the redesigned chat page, the local workspace store and image input.
It is meant to be folded into README, USAGE and INSTALL later.

## Text-only use is unchanged

With no image in a request, the engine generates exactly the same tokens as 1.1.0. The vision encoder costs nothing
until the first image arrives: its CUDA kernels are compiled on first use and its weights are streamed from the
checkpoint for each encode. No VRAM is held by it between requests.

## The chat page

`nc serve --page web\chat.html` serves the new page at `http://127.0.0.1:8080/`. Without `--page`, the built-in page
of the engine (the older, simpler one) is still served.

- Conversations, projects (a name, a description, instructions used as the system prompt, attached files) and files.
- Images can be attached or dropped when the model has a vision encoder (the "Vision" pill is shown).
- Settings: appearance (system, light, dark), sampling, effort, API key, and **Engine statistics**: a strip that shows the
  engine's own counters from `/health` and from the last answer. It is shown on the page only; nothing is ever sent
  anywhere.
- Storage: "Saved on disk" when the server has a workspace (see below), otherwise the browser's local storage.

## The workspace store

- `--workspace-dir DIR` puts the store in DIR; `--workspace-dir off` turns it off. The default is `data\workspace`
  next to the executable, or next to the project folder when `nc.exe` runs from `build\`.
- Conversations, project instructions and uploaded files are stored there as plain files, unencrypted. Delete that folder
  to remove them.
- Writes from another web site are refused: a write must carry `Content-Type: application/json` and, when the browser
  sends an `Origin` header, it must be the server's own origin. With `--api-key`, `/api/*` needs the key too.
- Limits: a project's description and instructions are 64 KB each, its colour 64 bytes, at most 256 files per project;
  a conversation is up to 16 MB; a file up to 32 MB.

## Image input (API)

`POST /v1/chat/completions` accepts, in a user message, content parts of the form
`{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}` next to text parts. Only `data:` URLs are
accepted; nothing is ever fetched from the network. Limits: 24 MB per image, 16 images per message and per request.
Images are decoded with the Windows Imaging Component (PNG, JPEG, GIF, BMP, WebP and other installed codecs), resized
to at most 1540 px a side and encoded on the GPU after the expert slab has handed the VRAM over; when the VRAM cannot be
freed, the answer is 503 `vision_vram_unavailable`. An image costs about 1 to 2 s at 448 px and about 45 s at 1540 px on
an RTX 5070 Ti, plus the prefill of its tokens (272 tokens at 448 px, 3080 at 1540 px). Encoded images are kept in a
cache of 16 entries for follow-up questions.

`/health` gains `"vision":true` and `"workspace":true` when available, `/v1/models` gains `"vision"`, and
`usage.engine` gains `vision_ms` and `vision_images` when an image was encoded.
