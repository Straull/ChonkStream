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
