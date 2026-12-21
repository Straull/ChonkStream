# Chat page and workspace store (interface lane), 1.2 development notes

What a user needs to know about the chat page (`web/chat.html`, served by `nc serve --page web/chat.html`) and the
workspace store additions. The feature map below is the summary; the sections after it give the details, stage by
stage.

## Feature map: what each feature does and what it needs

"Without it" says what the page does when the server lacks the route or the `/health` flag. A server that has no
`version` object in `/health` is taken for a 1.1.0 server (see the next section).

| feature | what it does | needs | without it |
|---|---|---|---|
| Loading page | load phases, progress, elapsed time, load error | `/health` `status:"loading"`, `loading` | the page waits for `/health` to answer |
| Context meter | prompt tokens against the context, with a breakdown | `/v1/tokenize` (messages) | an estimate marked "≈" |
| Ingestion preview and progress | tokens reused / to read, time estimate, progress bar | `/v1/tokenize` `reusable_tokens`; `stream_options.include_progress` | estimate; an indeterminate bar |
| Sampler presets, seed lock | temperature, top-p, min-p, top-k, max tokens, seed | `/api/presets` | presets kept in the browser |
| Thinking budget | ends the reasoning after N tokens | `max_reasoning_tokens` (A10) | hidden on a 1.1.0 server |
| Exact badge, answer recipe | the recipe, "Regenerate identically", "Copy as nc.exe command", ids download | `recipe` in the answer; `/v1/tokenize` `return_ids` | no badge (no recipe); no ids download |
| Edit, regenerate, branches, fork, delete | conversations kept as a tree | `/api/conversations` (`nodes`, `active_leaf`) | browser storage when there is no disk store |
| Continue | goes on after a length cut | `continue:true` (A11) | hidden on a 1.1.0 server |
| Live reasoning pane, early stop | reasoning live with search; "Stop thinking, answer now" | reasoning deltas; `/v1/requests/{id}/cancel` + `continue` + `max_reasoning_tokens` | the pane works; early stop hidden on a 1.1.0 server |
| Compare mode | two answers side by side (two seeds or two settings) | two chat requests; `save_prompt_state` only with `features.prompt_cache` | works; no identical/different line without `recipe` |
| Rich rendering, raw toggle, highlighter | Markdown, tables, code colours; TeX and Mermaid shown as code | page only | - |
| Prompt library, slash commands | prompts with `{{variables}}`, `/` autocomplete | `/api/prompts` | prompts kept in the browser |
| Full-text search | conversations, reasoning and text files | `/api/search` | button hidden on a 1.1.0 server; a message on a server without the route |
| Languages, comfort, accessibility | English/French, text size, line width, high contrast, announcements, freeze scroll, `?` overlay | page only | - |
| Message actions, export, import | copy, delete, HTML export, print, JSON import | page only | - |
| Folder / codebase loader | `.gitignore`-aware loader with a token budget | `/v1/tokenize` `texts`; `/api/files` | estimates marked "≈" |
| Library shelf | documents read once and kept as engine snapshots | `/api/sessions`, `features.sessions` | button hidden |
| Uncertainty view | tokens coloured by probability, alternatives | `logprobs`, `top_logprobs` (A8) | setting hidden on a 1.1.0 server |
| Tools and approvals | tool loop with an approval dialog | `/api/tools`, `/api/tools/call`, approvals; `features.tools` or `features.mcp` | Tools button hidden |
| Tools / web / MCP settings | tools.json, MCP servers, audit log | `/api/tools/settings`, `/api/mcp/servers`, `/api/tools/audit` | button hidden; a message per missing route |
| Compaction, self-check | drop old reasoning, summarise, "Check" card | ordinary chat requests | - |
| Engine status, game mode | build, GPU, memory mode, keep-awake, queue with Cancel | `/health` `version`, `gpu`, `vram`, `power`; `/api/admin/vram`; `/v1/requests` | rows left out; "Game mode is not available"; "does not list its requests" (asked once) |
| Vision follow-ups | crop, size menu, image token count, PDF pages | `/v1/tokenize`, `/api/pdf/render` | estimates; PDF refused with a message |
| Sources (retrieval) | answer from a local search index: the best passages go at the top of the question, with a "N sources" list | `/api/retrieval/*`, `features.retrieval` | button hidden |

## Against a 1.1.0 server

The page is served by the engine, but a newer page can also be pointed at an older engine
(`nc serve --page web/chat.html`). The page treats a server whose `/health` has no `version` object as 1.1.0. It then:
- hides the thinking budget, Continue, "Stop thinking", the uncertainty setting, "Search all" and Sources;
- does not send `max_reasoning_tokens` or `logprobs`, and does not ask `/api/presets`, `/api/prompts`,
  `/v1/tokenize` or `/v1/requests`, so the browser console stays free of 404 errors;
- keeps presets and prompts in the browser, shows the context meter as an estimate, and hides Library and Tools
  (no `features` in `/health`);
- refuses PDF files with a message before uploading them.
Chat, branches, compare, rendering, export, the folder loader (with estimates) and the engine status (status and
queue only) keep working. `python web/dev/mock_server.py --legacy` imitates such a server.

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

## Conversations as a tree (stage 2)

- **Every message keeps its versions.** A conversation stores all messages of all branches in `nodes` (each with a
  `parent`) and the branch on screen in `active_leaf`; `messages` stays the active path (what is sent, exported and
  counted). A conversation saved without `nodes` (1.1.0, older 1.2 chats, imports) is read as one chain.
- **Edit** (on a user message): edit in place, Ctrl+Enter sends, Esc cancels. The edited text becomes a new branch
  next to the old one and gets a new answer; the old question and its answers stay.
- **Regenerate** (on any answer): a new answer to the same question as a sibling branch. **Regenerate identically**
  in the recipe works on any answer too (not on a continued one) and says whether the output ids hash matches.
- **Branch switcher** `‹ 2 / 3 ›` under every message that has other versions. Switching shows the newest branch
  below that version. When the engine holds the other branch, a note under the composer says the next answer makes
  it read the conversation again from the fork point; the ingestion preview gives the token count.
- **Fork** (on any message): copies the path up to that message into a new conversation ("Fork: title"). Files are
  shared, not copied; the store keeps them while any conversation uses them.
- **Delete** removes one node; its children move up to its parent, so the rest of the branch stays.
- When a new answer fails or is stopped with nothing written, the question shows **Back to the earlier answer**.
- With `features.prompt_cache` on, Regenerate and Compare send `save_prompt_state: true` (contract A14).

## Continue

An answer that ended with `finish_reason: "length"` shows **Continue** while it is the last message of the branch.
It sends `continue: true` with the partial answer (content and reasoning exactly as received) and the answer's
own sampler settings, with the current Max tokens as the extra length. The new text is appended to the same
message. The note says whether the engine continued from its state (the same tokens as one uncut answer) or from
the text (`usage.engine.continue` "rendered": not identical). "Copy as nc.exe command" is refused for a continued
answer.

## Live reasoning pane

The **Reasoning** button in the header opens a side pane (remembered in `nc.rpane`; open by default on windows at
least 1200 px wide; an overlay below 1000 px). While the model thinks, the reasoning streams there with its own
token count, rate and the thinking budget. After the answer, the pane shows the last answer's reasoning; the
**Thoughts** button of any answer shows that one. Search highlights the matches (Enter / Shift+Enter or the arrows
move between them, Esc clears).

**Stop thinking, answer now** (in the pane, and under the live answer): cancels the request
(`/v1/requests/{id}/cancel`), then continues the partial reasoning with `continue: true` and
`max_reasoning_tokens: 1`, so the engine thinks one more token, closes the reasoning and writes the answer. This
changes the output by design and is marked on the answer. Answers cut by a thinking budget show "thinking budget
reached".

## Compare mode

The ⇄ button next to the attach button opens **Compare two answers**: two seeds with the current settings, or two
settings (the current values or any preset). **Compare on the next message** arms it (a chip above the composer,
× cancels); **Compare on the last question** runs it now on the last question of the branch. The two requests run
one after the other (the second retries briefly while the engine is still busy). The answers show side by side
with their statistics and a line saying whether their tokens are identical (output ids hash); each node keeps
`compare` (group id) and `compare_label`. The first answer is selected; **Use this answer** continues the
conversation with the other one. Below 900 px the two columns stack.

## Decisions (stage 2)

- Branch selection goes to the newest child at each level (no per-node memory of the last visited child).
- Import keeps only the active path of a JSON export (its `messages`); the export itself contains `nodes`.
- The early thinking stop uses continue + `max_reasoning_tokens: 1` (the contract's minimum), so one more reasoning
  token is sampled before `[/THINK]` is forced. It needs A3 cancel, A10 and A11 on the server.
- `save_prompt_state` is sent only when `/health` announces `features.prompt_cache`.

## Mock additions

`--prompt-cache` announces the prompt cache; `continue`, `max_reasoning_tokens` (with `reasoning_truncated`) and
seed-dependent answers (temperature above 0) are simulated; `GET /mock/last` returns the last chat request body.

## Stage 3: rich rendering, prompts, search, languages, comfort

- **Rich rendering** (the page's own code, no library): headings h1-h6, bold, italic, strike, inline code, tables
  with column alignment (they scroll sideways when wide), nested ordered and unordered lists, task lists, nested
  quotes, rules, and links. Links open in a new tab with `rel="noopener noreferrer"`. Only `http:`, `https:` and
  `mailto:` links are made clickable. A link with any other scheme (`javascript:`, `data:`, relative paths) keeps
  only its text. Images in Markdown become links: the page never loads remote content.
- **Code blocks** get a light syntax highlighter for C, C++, CUDA, Java, Kotlin, C#, JavaScript, TypeScript, Go,
  Rust, Python, Bash, PowerShell, SQL, JSON, YAML, TOML/INI, CSS, HTML/XML and diff. Other languages are shown
  plain, and so are code blocks over 200 KB.
- **TeX and diagrams are not drawn.** `$$ … $$`, `\[ … \]` and fences marked `math`, `latex`, `mermaid`, `dot` or
  `plantuml` show as labelled code blocks ("math (TeX)", "diagram (Mermaid)") that can be copied. Inline `$…$` stays
  as text.
- **Raw / Rendered** under each answer switches it between the formatted view and its Markdown source.
- **Prompt library** (the `/` button next to the message box, or `/prompts`): save prompts with a name, a command
  and a text. `{{name}}` in a text is a variable. With the disk store the prompts are kept in `/api/prompts`;
  without it they are kept in the browser (`nc.prompts`).
- **Slash commands:** type `/` at the start of an empty message box to get a list of your prompt commands and the
  built-in ones: `/new`, `/prompts`, `/search`, `/shortcuts`, `/settings`. The arrow keys move in the list, and
  Enter or Tab picks. A prompt with variables opens a form with one field per variable and a live preview. The
  expanded text goes into the message box and is never sent by itself.
- **Search all** (the button next to the chat filter, `/search`, or Ctrl+Shift+F) searches every conversation
  (titles, messages on all branches, reasoning) and every text file through `/api/search`. The results show
  snippets with the match marked. Opening a chat result shows the conversation, switches to the matching branch
  if needed, scrolls to the message and highlights it, and opens its reasoning when the match is there. A file
  result opens the file preview. Without `/api/search` the dialog says that search is not available.
- **Language** (Settings): browser language (the default), English or Français. The page reloads to apply it and
  sets the `lang` attribute. The page text is written in English. The French dictionary (`I18N.fr`, with a few
  patterns in `I18N_RX.fr`) translates text, `title`, `placeholder` and `aria-label` as the page shows them. It
  never touches messages, code, reasoning, file names or user-given names. A string missing from the dictionary
  stays in English. To add a language, add a dictionary and an option.
- **Comfort and accessibility** (Settings):
  - **Text size** (13 to 22 px) for messages and the message box. **Line width:** narrow, default, wide or the
    full window.
  - **High contrast** theme: black, white and yellow, with strong borders and focus rings.
  - **Screen reader announcements:** an answer is announced once, when it is finished, never token by token.
    "Short" says "Answer ready". "Full" reads the whole answer as plain text, up to 4000 characters.
  - **Freeze scroll** (the button under the message box, or F8): new text no longer moves the view while the answer
    is written.
  - **?** (outside a text field), the ? button in the header, or `/shortcuts` lists the keyboard shortcuts.
  - Animations are off when the system asks for reduced motion.
- Browser keys: `nc.lang`, `nc.fontsize`, `nc.linewidth`, `nc.announce`, `nc.prompts` (only without the store).
- Mock server: `!rich` in a message answers with every Markdown construct. `/api/search` also covers `nodes`,
  titles and text files.

Decisions: TeX and diagrams are shown as code because no library may be downloaded. The contract's "TeX to
MathML" is left for later. The French translation works on the rendered page (an observer) rather than on every
string in the code, so the English page is unchanged and runs no translation code. Switching the language reloads
the page.

## Stage 4: folders, library, uncertainty, tools, compaction, engine status, vision

None of these changes a default request: tools and token probabilities are off until you turn them on, and the
other features are separate actions.

- **Folder and codebase loader** (the folder button next to attach, `/folder`, or drop a folder anywhere on the
  page). Choose a folder or files, or drop them in the dialog. Filters, each with a box:
  - `.gitignore` rules: every `.gitignore` of the folder, with negation, folder-only and anchored patterns, `*`,
    `**`, `?` and `[...]`. The page has its own matcher.
  - Build and dependency folders are skipped (`node_modules`, `build`, `dist`, `target`, `.venv`, `__pycache__`
    and others); `.git` is always skipped.
  - Binary files are skipped by extension and by a NUL byte in the first 8 KB. Files that are not valid UTF-8 are
    skipped too.
  - Secret-looking names are skipped: `.env*`, `*.pem`, `*.key`, `id_rsa*`, `credentials*`, `secrets*`,
    `*.kdbx`, `.npmrc`, `.netrc`, `*.tfstate` and similar.
  - Files over a size limit (1 MB by default) are skipped, and at most 32 MB is read in all.

  The skipped list says why each file was left out. The tree shows each file's token count, counted by
  `/v1/tokenize` with `texts` in batches (an estimate marked "≈" without the route), and each folder's selected
  and total tokens. Folder boxes select everything below them. **Fill to budget** ticks files until the budget is
  used: documentation first (README, `.md`, `.txt`), then the files nearest the top, smallest first. The default
  budget is the context left after the conversation, Max tokens and 1024 spare tokens. The summary line gives the
  ingestion time from the rates measured on earlier answers.

  The selection becomes one preamble of `<file path="...">` blocks. **Attach to the message** uploads it as one
  text file, which is sent as is, without a `<file name>` wrapper. **Save to the library** reads it once into a
  snapshot.
- **Library** (sidebar button, `/library`; shown when `/health` announces `features.sessions`). It lists the
  snapshots from `GET /api/sessions` with their tokens, size on disk, effort, date and quota use. An incompatible
  snapshot is marked and cannot be used. Actions:
  - **New chat on it** starts a conversation whose `session` field is the snapshot's name. Its requests begin with
    the snapshot's own messages (read from the sidecar) and carry `"session"` and the snapshot's effort, so the
    document is not read again.
  - **Load now** warms the engine with the snapshot. **Delete** removes it.
  - **Add a folder or files** saves documents through `POST /api/sessions` with `messages: [{role: "system",
    content: preamble}]`.
  - **Save this conversation's engine state** saves what the engine holds after the last answer of this chat.

  A library conversation shows a card at the top. It ignores the conversation's system prompt and project files
  and never sends tools, because they would change the prefix.
- **Uncertainty view** (Settings, off by default). Requests then carry `logprobs: true, top_logprobs: 5`. The
  server keeps the tokens unchanged; it only takes the slower full-row path. Each answer keeps its content-channel
  probabilities (`logprobs` on the node) and gets an **Uncertainty** button. That view colours every token by
  probability (90% and above, 60-90, 30-60, 10-30, under 10%) and lists the alternatives on hover. Keyboard: focus
  the text, use Left and Right to move between tokens, Enter opens the list, and Up and Down move in it. Picking
  an alternative makes a new version of the answer: the text up to that token plus the alternative, continued with
  `continue: true`. This uses the rendered path, so it is not identical to an uncut answer, and the answer says so.
- **Tools** (header button and `/tools`; shown when `/health` announces `features.tools` or `features.mcp`).
  - **Let the model use tools in this page** is off by default. When it is on, every request carries the tool list
    from `GET /api/tools`, exactly as returned. When an answer ends with `finish_reason: "tool_calls"`, the page
    runs each call through `/api/tools/call` and stores one `tool` node per result. It then asks for the next
    answer, for at most 8 rounds in a row.
  - Calls that need approval open a dialog with the server's summary (full URL, path, script or MCP call, shown as
    plain text), the risk, the raw arguments and the time left. The choices are **Deny** (the default focus, and
    Esc), **Allow once**, and **Always allow** when the server offers it.
  - Stop ends the loop. A conversation that ends with a tool result shows **Generate answer**.
  - The settings dialog edits `tools.json` through `/api/tools/settings`: folders (name, path, writable), web
    fetch and allowed hosts, the search provider (SearXNG address or MCP tool), PowerShell and Python with their
    limits (the dialog warns that they have no network isolation), trusted MCP tools, and arguments in the audit
    log. It also lists the offered tools with their risk, the MCP servers from `/api/mcp/servers` with their state
    and error (configured in `mcp.json` only), and the last 100 audit entries.
- **Compact** (the button under the message box, or `/compact`). Both actions make a new conversation and say so
  first.
  - **Drop old reasoning** copies the active path without the reasoning of all but the last two answers.
  - **Summarise older turns** asks for the contract's summary (effort low, 2048 tokens), streams it into an
    editable box, then starts a conversation whose system prompt is the old one plus `Summary of the earlier
    conversation:` and the summary. In a library conversation, the summary becomes the first message instead.
- **Check** (on each answer) sends the path up to that answer plus the contract's review message as a separate
  request. The result is a "Self-check" card under the answer (kept as `review` on the node, with Dismiss); it is
  never a message of the conversation.
- **Engine status** (the header button shows the temperature, or the memory mode when it is not normal; `/engine`).
  It shows the build fingerprint, version, nc.toml profile and context, then the GPU name, temperature, power and
  limit, fan, clock, use and throttling, the memory mode and slab size, keep-awake and the last sleep and wake. It
  also shows the requests from `/v1/requests`, refreshed every second, each with a Cancel button.
  **Game mode** (normal, reduced to N GB, freed) calls `POST /api/admin/vram`; it is shown only with
  `features.game_mode`. The statistics strip gains GPU (temperature and power) and Queue items. The setting is now
  called "Statistics strip".
- **Vision.** Pasting one image opens a crop dialog. Drag to select a region, or use the arrow keys (Shift resizes)
  or the x, y, width and height fields; the dialog shows the region's image tokens. Pending images show their
  size and their image tokens (rows x (columns + 1) of 28-pixel cells, after fitting in 1540 px). Each has a size
  menu (1540, 1024, 768 or 512 px on the longest side: shrunk in the page and uploaded again) and **Crop**. A PDF
  is uploaded, then a dialog asks for pages (for example `1-5, 8`) and the resolution, and calls
  `/api/pdf/render`. The pages are attached as images, and the PDF itself is deleted from the store. Without the
  route the dialog says the server cannot render PDFs.

Decisions (stage 4):
- `image_url.detail` is not sent; the size menu does the same job with a visible token count.
- Library conversations never send tools; snapshot messages are taken from `GET /api/sessions/{name}` and cached in
  the page; `settings.session_title` keeps the title.
- Tool nodes are `{role:"tool", tool_call_id, name, content, is_error, decision, duration_ms}`; an assistant node with
  calls keeps `tool_calls` and is sent with `content: null` when it has no text. Compare answers do not run tools.
- Reasoning-channel probabilities are not stored, to keep conversations small.
- The folder preamble is the file blocks only, sorted by path, with no header sentence.
- Pending approvals of an earlier page (`GET /api/tools/approvals`) are not shown after a reload: the tool loop lives
  in the page and ends with it; they expire after 5 minutes.

Mock: with `tools` in the request, `!tool` (fs_read, runs at once), `!web` (web_fetch, asks) and `!write`
(fs_write, asks, no "always"); answers from tool messages; made-up logprobs; in-memory `/api/sessions` with the
`session` prefix check; `/api/pdf/render` (grey PNG pages of a 7-page document); `/api/admin/vram`; `/health` gpu,
vram, power and config. `--no-tools`, `--no-pdf` and `--no-game` hide them.

## Stage 5: coherence pass, 1.1.0 fallback, sources

- **Sources (retrieval, contract B6).** The book button next to the folder button (or `/sources`) opens the index
  list: build an index from a folder of the tool settings (name, optional sub-folder and file patterns), watch it build,
  delete it, and choose the index used for the next messages (kept in the browser as `nc.retr`; the button then shows
  its name). Each question is then searched first (`k` 8, `max_tokens` 24000); the returned `context` is put at the top
  of the user message and kept on the user node as `retrieval` (`index`, `snapshot`, `tokens`, `context`, `results`),
  so Regenerate sends the same text. The question shows a "N sources" list. If the search fails or finds nothing, the
  question is sent without sources and the status line says so. Library chats never use sources.
- **1.1.0 servers** (no `version` in `/health`): see "Against a 1.1.0 server" above.
- **Narrow windows** (560 px and less): the header controls scroll sideways, the model name is shortened and the
  vision pill hidden; form rows in the dialogs no longer run off the screen.
- **French:** the notes under answers (length limit, continue, cut stream...) and the ingestion preview are now
  translated. Some run-time strings (statistics lines, index details) stay English.
- **Engine status:** the request list is asked once when the server has no `/v1/requests`, not every second.
- **Mock:** `--legacy` imitates a 1.1.0 server (only its routes and `/health` fields; the 1.2 request fields are
  ignored, no `recipe`, no `system_fingerprint`). Retrieval routes answer with canned indexes that are ready 3 s after
  their creation (off with `--no-tools`).

