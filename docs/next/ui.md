# Chat page and workspace store (interface lane), 1.2 development notes

What a user needs to know about the chat page (`web/chat.html`, served by `nc serve --page web/chat.html`) and the
workspace store additions. Later stages of the lane append to this file.

## Fixes to the merged page

- An error no longer wipes the message: the question stays in the conversation, with the error under it and a
  **Retry** button. A partial answer that ends in an error, a Stop or a cut connection is kept with a note.
- A cut connection (no finish reason and no `[DONE]`) is reported as such.
- Two user messages in a row (after a Stop or an error) are sent as one turn. The last unanswered message always
  has **Generate answer** (or **Retry**).
- **Esc** stops the running answer (when no dialog is open). Enter does not send while an IME is composing.
- Every clickable item (projects, chats, file chips, images) is reachable with Tab and opens with Enter or Space.
  The chat actions show on keyboard focus too.
- The log follows new text only while you are at the bottom; scroll up and it stays where you are.
- The statistics strip is live: speed and the VRAM / RAM / SSD split are measured between two `/health` polls
  (every second while busy), and show the last answer's speed when idle.
- Images larger than 1540 pixels on their longest side (the vision encoder's input size) are shrunk in the page
  before upload, so they are stored and re-sent small. PNG stays PNG; JPEG and WebP become JPEG at quality 0.92.
  The 16 most recent images of a conversation are sent; older ones are replaced by a short text note (the server
  accepts 16 per request).
- Removing an attachment before sending deletes the uploaded file. Deleting a conversation deletes its attached
  files, and deleting a project (or removing a file from it) deletes its files, unless another conversation or
  project still uses them.
- The single chat of the 1.1.0 page (browser key `nc.chat.v1`) is imported once as a conversation, with its
  effort, length, theme and API key settings. Chats the page had to keep in the browser are moved to disk once the
  disk store answers. When the page has no disk store, the sidebar says "Browser storage only" in amber.
- A 420 px window: short placeholder, the statistics strip scrolls sideways instead of wrapping.

## New features

- **Loading page.** While `/health` says `"status":"loading"`, the page shows the load phases (starting,
  checkpoint, experts, tiers, kernels, warmup), the phase progress and the elapsed time; Send is disabled. On
  `"status":"error"` it shows the reason. The sidebar and saved chats work meanwhile.
- **Context meter.** Under the composer: tokens used by the conversation plus the draft, against the context
  length, counted by `/v1/tokenize` 400 ms after you stop typing. Click it for the breakdown (header, system,
  each message, reasoning and image tokens). Without `/v1/tokenize` the page shows an estimate marked with "≈".
- **Ingestion preview and progress.** Next to the meter: how many tokens the engine can reuse and how many it must
  read, with a time estimate from the rates measured on earlier answers (kept in the browser as `nc.rates`).
  While the prompt is read, the answer shows a progress bar from the server's progress comments
  (`stream_options.include_progress`), or an estimate when the server sends none.
- **Sampler settings and presets.** Settings has temperature, top-p, min-p, top-k, max tokens, a thinking budget
  and a seed with a **Lock** box. Built-in presets: **Default** (the 1.1.0 values: temperature 0.7, top-p 1, min-p
  0.005, no top-k, no seed, effort high, 2048 tokens) and **Deterministic** (temperature 0, seed 0 locked). "Save
  as..." stores your own presets through `/api/presets` (in the browser when the server lacks the route). A default
  request sends exactly the fields 1.1.0's page sent, plus `include_progress`; top-k, seed and the thinking budget
  are only sent when set.
- **Answer recipe and Exact badge.** Each answer keeps the server's `recipe` (seed, sampler values, effort, prompt
  and output ids hashes, build fingerprint). The badge reads **Exact** when the recipe says the answer is
  reproducible; it opens the recipe with:
  - **Copy as nc.exe command** (a chat of one text question only; not with a thinking budget or penalties): an
    `nc run` line with the same prompt, system prompt, effort, sampler values and seed. Add your model options.
  - **Regenerate identically** (last answer only): sends the same request with the recorded seed and settings,
    then says whether the output ids hash matches the earlier answer.
  - **Download ids + command**: a JSON file with the recipe, the command and the prompt token ids
    (`/v1/tokenize` with `return_ids`).
- **Message actions.** Every message has Copy (its Markdown source) and Delete. The sidebar exports the chat as
  Markdown, HTML (a standalone page, images embedded) or JSON, prints it (print layout without the interface), and
  imports a JSON export (this page's export, or a 1.1.0 `nc.chat.v1` object, or a bare message array). Imported
  attachments are kept only when their files exist in the store.

## Store (src/server/store.*)

- Conversations keep the pass-through fields `nodes` (array), `active_leaf` and `session` (string or null) and
  `pinned` (bool); a field left out of a PUT keeps its stored value. The size limit is 64 MB per conversation.
- `DELETE /api/conversations/{id}` and `DELETE /api/projects/{id}` answer `{"deleted":true,"files_deleted":n}`.
- `/api/prompts` and `/api/presets` (GET, POST; GET, PUT, DELETE on `/{id}`) and `GET /api/search?q=&limit=` are
  registered through `hooks::add_route` and answer once the api lane's server dispatches hook routes. Search scans
  titles, message content and reasoning, and text files on each call (no index); the snippet is HTML-escaped text
  with the match in `<mark>`.

## Developing the page without the model

`python web/dev/mock_server.py --port 8090 [--load-seconds 12] [--load-error]` serves the page and answers the
contract's routes with canned data (standard library only, in memory, 127.0.0.1). Messages containing `!error`,
`!errmid`, `!cut`, `!length`, `!think`, `!slow` or `!table` trigger the matching cases.
