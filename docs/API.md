# The API of nc serve

Every route of the local server, the fields of a chat request and of its answer, and what a client must do to reuse a
conversation. How to start the server and what it is for: [USAGE.md](USAGE.md#the-local-server). What protects it:
[SECURITY-MODEL.md](SECURITY-MODEL.md#the-local-server).

The API was tested with the project's own test programs, chat page and Python package. No OpenAI client library and no
third-party chat client was tried. Settings for two chat programs, from their documentation: [CLIENTS.md](CLIENTS.md).

## Contents

- [Access](#access)
- [Routes](#routes)
- [A chat request](#a-chat-request)
- [The answer](#the-answer)
- [Reuse of a conversation](#reuse-of-a-conversation)
- [Tool calls](#tool-calls)
- [Images](#images)
- [Stop sequences](#stop-sequences)
- [Log probabilities](#log-probabilities)
- [Penalties and logit_bias](#penalties-and-logit_bias)
- [Thinking budget and hidden reasoning](#thinking-budget-and-hidden-reasoning)
- [Continue a cut answer](#continue-a-cut-answer)
- [The recipe](#the-recipe)
- [Snapshots](#snapshots)
- [A conversation put aside](#a-conversation-put-aside)
- [The prompt cache on the disk](#the-prompt-cache-on-the-disk)
- [Progress of a long prompt](#progress-of-a-long-prompt)
- [Tokens](#tokens)
- [Requests, queue and cancel](#requests-queue-and-cancel)
- [Health and live statistics](#health-and-live-statistics)
- [Metrics and the request log](#metrics-and-the-request-log)
- [Administration](#administration)
- [The tools of the server](#the-tools-of-the-server)
- [MCP routes](#mcp-routes)
- [Search indexes](#search-indexes)
- [Recorded runs and jobs](#recorded-runs-and-jobs)
- [Agent mode](#agent-mode)
- [Privacy, books and changed files](#privacy-books-and-changed-files)
- [Internals](#internals)

## Access

- With `--api-key`, every route under `/v1/` and `/api/`, and `/metrics`, needs `Authorization: Bearer <key>`.
- Every `/api/` route also needs the header `X-NC-Token` with the token of the running server (403 `invalid_token`
  otherwise). The chat page has it. A script reads it from `<data>\run\server-<port>.json` while the server runs.
  `/v1/` needs no token.
- A request that a browser marks as coming from another web site gets 403 `foreign_origin`, on every route. A `Host`
  header that does not name this machine gets 403 `host_not_allowed` (`--allow-host NAME` adds a name).
- The body of a POST or PUT must be `application/json`, in UTF-8, with at most 64 MB and 200,000 JSON values. A conversation
  (`/api/conversations`) may hold 4,000,000 values; a larger one is refused with 413 `too_large`, and the stored file stays as it was.
- On a slow link a body may take as long as it needs while it goes on arriving at 16 KB/s or more on average. After a pause of
  60 s, or below that rate, the request ends with 408.
- **A server for this computer only** answers 403 `not_open` to a request that a proxy passed on for another computer.

**From another computer** ([`--allow-remote`](SECURITY-MODEL.md#a-server-open-to-other-computers), a first lock over plain HTTP, not
for the public internet):

- `/v1/*` and `/metrics` need the key. A wrong key gives 401 `invalid_api_key` on every route, also on `/` and `/health`. After more
  than five of them: 429 `too_many_wrong_keys` with `Retry-After`.
- `/api/` routes give 403 `closed_to_remote` unless the options of their part were given; no option opens `/api/agent`. They also need a token: that of the page,
  read with the key (`GET /`, the `nc-token` element).
- In a chat request, `session` and `save_prompt_state` need `--remote-snapshots`, and `internals` is always refused.
- `/health` without the key gives only `status` and `access` (`{"remote":true,"key_needed":true}`). With it, `features` shows what is
  open to you.

`<data>` is the data folder: `data` next to `nc.exe`, so `dist\data` in an installed copy, or the folder given with
`--data-dir`.

```powershell
$s = Get-Content dist\data\run\server-8080.json -Raw | ConvertFrom-Json
Invoke-RestMethod "$($s.url)/api/tools" -Headers @{ $s.header = $s.token }
```

## Routes

| Route | What it does |
|---|---|
| `GET /` | the chat page |
| `GET /health` | state, load progress, version, features, statistics; no key needed |
| `GET /metrics` | counters in the Prometheus text format |
| `GET /v1/models`, `GET /v1/models/<id>` | the model, with `context_length`, `vision`, `system_fingerprint` |
| `POST /v1/chat/completions` | one chat answer, as JSON or as server-sent events |
| `POST /v1/tokenize`, `POST /v1/detokenize` | exact token counts of a text or a conversation; ids to text |
| `GET /v1/requests`, `POST /v1/requests/<id>/cancel` | the running and waiting jobs; cancels one |
| `GET`, `POST /api/sessions`; `GET`, `DELETE /api/sessions/<name>`; `POST /api/sessions/<name>/load` | snapshots |
| `GET`, `DELETE /api/prompt-cache` | lists or wipes the prompt cache |
| `POST /api/admin/vram`, `POST /api/admin/shutdown` | game mode; stops the server |
| `/api/projects`, `/api/conversations`, `/api/files`, `/api/files/<id>/meta` | the workspace of the chat page |
| `GET /api/backup`, `/api/backup/restore`, `/api/backup/restore/<id>` | [the workspace as one file, and back](#backup) |
| `/api/prompts`, `/api/presets`, `GET /api/search?q=&limit=` | prompt library, sampler presets, text search (every word, in any order, without letter case and accents) |
| `GET /api/tools`, `GET`, `PUT /api/tools/settings`, `POST /api/tools/call` | [the server's tools](#the-tools-of-the-server) |
| `GET /api/tools/approvals`, `POST /api/tools/approvals/<id>` | questions that wait for the user |
| `GET`, `DELETE /api/tools/programs/<conversation>`, `DELETE /api/tools/programs` | [programs without a question](#programs-of-the-chat-page): show it, end it |
| `GET /api/tools/untrusted/<conversation>`, `GET /api/tools/audit?limit=N` | outside text of a conversation; the audit log |
| `GET /api/mcp/servers`, `POST /api/mcp/approvals/<id>` | [MCP servers](#mcp-routes) |
| `/api/retrieval/indexes`, `/api/retrieval/indexes/<name>`, `.../query` | [search indexes](#search-indexes) |
| `/api/runs`, `/api/replay`, `/api/jobs` | [recorded runs and jobs](#recorded-runs-and-jobs) |
| `/api/agent`, `/api/agent/preview`, `/api/agent/tasks/*` | [agent mode](#agent-mode) |
| `/api/privacy/*`, `/api/books`, `/api/context/*` | [forget, retention, books, changed files](#privacy-books-and-changed-files) |
| `GET /api/internals`, `GET`, `DELETE /api/internals/<id>` | [recordings](#internals) |
| `POST /api/pdf/render` | 501 `not_implemented`: this build cannot render PDF pages |

Errors are `{"error":{"message","type","param","code"}}`, `code` a word or null. A prompt longer than the context gives 400
`context_length_exceeded`.

**While the model loads** the port is already open. `/health`, the page and the workspace routes answer; `/v1/` routes
answer 503 `model_loading` with `Retry-After: 2`. The log line `serve: http://127.0.0.1:8080/ ...` still means that the
model is ready.

## A chat request

`POST /v1/chat/completions`. A request without the fields of the second table gets the tokens of version 1.1.0.

| Field | Accepted |
|---|---|
| `messages` | required; roles `system` (or `developer`), `user`, `assistant`, `tool`. `content` is a string, null, or an array of text and [image](#images) parts. An assistant message may carry `reasoning_content` and `tool_calls`. An empty one is accepted, except as the last message: an answer that reached `max_tokens` while thinking has no text. The order is fixed, see below |
| `max_tokens`, `max_completion_tokens` | integer >= 1; capped by the context. Reasoning included: an answer cut while the model still thinks has an empty `content` and `finish_reason` `length`. **Without a limit: 32,768 tokens, at most half of the context** (`--max-tokens` sets another default; up to 1.4.0 it was 2,048) |
| `temperature`, `top_p`, `min_p`, `top_k` | 0 to 2 (default 1.0); above 0 up to 1 (1.0); `min_p` (0.005) and `top_k` (0 = off) are extensions |
| `seed` | integer (64 bits). Without it the server draws one and reports it in the [recipe](#the-recipe) |
| `stream`, `stream_options.include_usage` | booleans |
| `reasoning_effort` | `low`, `high` (default), `max`, or [a name of another vendor](#effort-names) |
| `n`, `response_format` | only their neutral value; otherwise 400 |

| Field, new in 1.2.0 | Meaning | Changes the tokens |
|---|---|---|
| `tools`, `tool_choice` | [tool calls](#tool-calls) | the tools are part of the prompt; `"none"` forbids calls |
| `stop` | up to 4 [stop strings](#stop-sequences) | no, the answer ends earlier |
| `logprobs`, `top_logprobs` | [log probabilities](#log-probabilities) | no |
| `presence_penalty`, `frequency_penalty`, `logit_bias` | [penalties and biases](#penalties-and-logit_bias) | yes |
| `max_reasoning_tokens` | [thinking budget](#thinking-budget-and-hidden-reasoning) | yes, once the budget is reached |
| `include_reasoning` | `false`: the reasoning is not sent | no |
| `continue`, or `continue_final_message` | [goes on with a cut answer](#continue-a-cut-answer) | not when the engine still holds the state |
| `session` | starts from a [snapshot](#snapshots) | no |
| `save_prompt_state` | keeps the state after the prompt in the [prompt cache](#the-prompt-cache-on-the-disk) | no |
| `stream_options.include_progress` | [progress](#progress-of-a-long-prompt) while the prompt is read | no |
| `internals` | [records what the engine chose](#internals) | no |
| `incognito` | `true`: nothing about the request is written to the disk | no |
| `conversation` | names the conversation in what is saved from it, so that "forget this" finds it | no |

**The order of the messages** is that of the model's chat template; anything else gives 400, most often `invalid_conversation`:

- at most one `system` (or `developer`) message, the first one. A later one is refused: put its text into the first system message, or
  send it as a user message;
- then `user` and `assistant` in turn. **User messages that follow each other are joined into one**, as Mistral's own library does it
  ([`normalize.py`](https://github.com/mistralai/mistral-common/blob/main/src/mistral_common/protocol/instruct/normalize.py)): an empty
  line between two texts, nothing next to a picture, pictures in their order. Two answers in a row are refused;
- `assistant` messages with `tool_calls` and the `tool` messages after them do not count for the turn. A user message may follow tool
  results, or calls without results, directly: the server then writes an empty answer in between, as the template needs it;
- the last message is from `user` or `tool`. A conversation that ends with an answer needs [`"continue": true`](#continue-a-cut-answer).

### Effort names

The model knows three efforts. The names that other vendors use are taken as the nearest one:

| In the request | Used |
|---|---|
| `none`, `minimal`, `low` | `low` |
| `medium`, `high`, or no effort | `high` |
| `xhigh`, `max` | `max` |

The answer says what was used: `recipe.reasoning_effort`, and `recipe.reasoning_effort_sent` when the request had another name. `none`
does not switch thinking off: the model thinks briefly. [`max_reasoning_tokens`](#thinking-budget-and-hidden-reasoning) limits it.
Any other name gives 400.

## The answer

The layout is OpenAI's: `choices[0].message.content`, `reasoning_content` when the model reasoned, `tool_calls` when it
called tools. `finish_reason` is `stop`, `length` or `tool_calls`. `usage` gives `prompt_tokens`, `completion_tokens`,
`prompt_tokens_details.cached_tokens` and `completion_tokens_details.reasoning_tokens`.

Since 1.2.0 every answer also has:

- `system_fingerprint`: `nc-<version>-<commit>-<kernel hash>-<kv>`. Two answers with the same fingerprint, request,
  seed and cache state come from the same build, checkpoint and cache format;
- `recipe` ([below](#the-recipe));
- the header `X-Request-Id`, on errors too. It is the `id` of the completion;
- `usage.engine`: [the statistics of the answer](#health-and-live-statistics).

With the [draft head](HOW-IT-WORKS.md#the-draft-head) (on by default) the text of a stream arrives in groups of up to
four tokens. Count the tokens with `usage`, not by the pieces of the stream.

Windows PowerShell 5.1 misreads accents with `Invoke-RestMethod`; decode the bytes as in
[this example](USAGE.md#a-request-from-powershell).

## Reuse of a conversation

The server keeps the state of the last conversation. A request that extends it pays only for the new tokens. The state
of the recurrent layers cannot be rolled back step by step, so there are two cases:

- the token ids that the engine holds are a prefix of the new prompt, or
- the request is the previous conversation, then the answer the server gave, then one user message or one or more tool
  messages.

The server also keeps the state from before the last answer (about 32 MB of RAM, for prompts of 256 tokens or more). When an answer was
stopped, or ended at a stop string, the next request goes back to that state and reads only what comes after the question. Another try of
the same question reads one token.

The states before the answers of up to 4 earlier turns stay in RAM too (`--restore-points N`, 0 to 32, about 32 MB each). When a request
changes, drops or replaces the last turns, the engine goes back to the latest of these states that the request still contains, and reads
from there. With many turns the kept ones lie close together at the end of the conversation and further apart before. If more than half
of the conversation and at least 4,096 tokens are given up, it is [put aside](#a-conversation-put-aside) first, in case it goes on.

For the second case the client must send back `reasoning_content` and `tool_calls` unchanged, with the same `tools` and
`reasoning_effort`. Call ids are not compared, nor is white space at the ends of the answer. The `arguments` of a call are compared as
JSON: other white space, another order of the keys or `1.0` for `1` makes no difference. A client that drops the reasoning, or
edits an early message, gets a correct answer but pays for all that follows the last state that fits, or for the whole prompt, unless the [prompt
cache](#the-prompt-cache-on-the-disk) holds a state that fits. An unrelated request in between, such as a title, does not cost a
long conversation: it is [put aside](#a-conversation-put-aside). `/v1/tokenize` tells beforehand how many tokens can be reused.

## Tool calls

On `/v1/chat/completions` **the client runs the tools**. The server only passes the definitions to the model and returns
the calls.

- `tools`: at most 128 entries `{"type":"function","function":{"name","description"?,"parameters"?}}`. The name must
  match `^[A-Za-z0-9_-]{1,64}$`. Anything else gives 400 `invalid_tools`. The list is written into the prompt in one
  canonical form with the key order kept: **send your tools in a stable order**, or the state cannot be reused.
- `tool_choice`: `"auto"` (default) or `"none"`, which keeps the tools in the prompt and forbids calls. `"required"`
  and a named function give 400 `not_supported`, because they need constrained decoding. `parallel_tool_calls` is
  ignored: the model may make several calls.
- `message.tool_calls`: one entry per call, with an id made by the server. `arguments` is the generated text without the
  white space around it. It is never repaired, so it may not be valid JSON.
- A call cut by `max_tokens` gives `finish_reason` `length` and the partial call.
- Send the results as `{"role":"tool","tool_call_id":...,"content":...}` after the assistant message with the calls. The
  chat template has no call ids, so the order of the results matters, not their id.
- When streaming, a call begins with its id and name, then come pieces of `arguments`.

When the model writes a call although the request had no tools, 1.2.0 reports it as `tool_calls`; 1.1.0 dropped that
text.

## Images

A user message may hold parts `{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}`. Only `data:` URLs
are accepted: nothing is fetched from the network.

- PNG, JPEG, GIF, BMP and WebP, recognised by their first bytes and decoded by Windows. At most 24 MB per image and 16
  images per request. The whole request is limited to 64 MB, and base64 adds a third: about 48 MB of pictures together.
- A JPEG or WebP that says how the camera was held (EXIF orientation) is turned upright first, as a browser shows it.
- An image is resized to at most 1540 pixels a side. It costs 272 tokens at 448 pixels and 3,080 at 1540 pixels.
- Encoding takes about 1 to 2 s at 448 pixels and about 45 s at 1540 pixels on the test machine, plus the reading of the
  tokens. The encoder borrows its VRAM from the experts and holds none between requests; when it cannot get any, the
  answer is 503 `vision_vram_unavailable`.
- Encoded images are kept in memory for follow-up questions: at most 16, and at most 256 MB.

A request without an image does not use any of this.

## Stop sequences

- `stop` is a string or an array of at most 4 strings of 1 to 256 bytes. `""`, `[]` and `null` mean none.
- Only the text of the answer is compared: never the reasoning, never a tool call.
- The answer ends just before the earliest match. `finish_reason` is `stop` and the choice has
  `"stop_reason":"<matched string>"` (null when the answer ended another way; absent when the request had no `stop`).
- Text that could be the start of a stop string is held back until this is clear, so a stop string is never streamed.
- After a match the engine holds text that the client never saw. The next request goes back to the state before the answer
  ([reuse](#reuse-of-a-conversation)); with the prompt cache on, such a request also saves that state to the disk.
- With `continue`, a stop string that began before the cut is recognised too; the part of it that was sent stays sent.

## Log probabilities

`"logprobs": true` adds `choices[0].logprobs = {"content":[...],"reasoning_content":[...]}`; `top_logprobs` (0 to 20)
adds the most likely alternatives.

- An entry is `{"token","logprob","bytes","top_logprobs":[...]}`. `bytes` holds the exact bytes of the token.
- The values are the log-softmax of the raw logits: temperature 1, before `min_p`, `top_k`, `top_p` and the penalties.
  They describe the model, not the sampler. Minus infinity is written as -9999.0.
- Control tokens and the tokens of tool calls have no entry.
- The tokens do not change, but every step reads the whole row of logits, so generation is slower.

## Penalties and logit_bias

These change the tokens. With their neutral values (absent, 0, `{}`) the normal path runs.

- `presence_penalty` and `frequency_penalty` take values in [-2, 2]. `presence * [c > 0] + frequency * c` is
  subtracted from the logit of every token generated `c > 0` times in this request, reasoning included.
- `logit_bias` is `{"<token id>": bias}`, at most 1,024 entries, each in [-100, 100]. It is added after the penalties.
  -100 bans the token.

## Thinking budget and hidden reasoning

- `max_reasoning_tokens` (integer >= 1): when that many reasoning tokens were generated and the model still thinks,
  the end of the reasoning is forced and the answer begins. The choice then has `"reasoning_truncated": true`.
- `"include_reasoning": false`: the model thinks as usual but `reasoning_content` is not sent. The usage still counts
  it. The server remembers the reasoning of the last answer, so the next turn continues from the state. After another
  conversation or a restart that reasoning is lost, and the model no longer sees it.

## Continue a cut answer

After `finish_reason` `length`, send the same conversation with the partial answer as the last message, exactly as received, and
`"continue": true` (or `"continue_final_message": true`, the name other servers use). The response holds only the new text.
`usage.engine.continue` says how it was done:

- `"state"`: the engine still held the cut answer. The tokens are those of one uncut answer with the same sampling
  options, and `seed` is ignored. Checked once: 200 + 300 tokens gave the same text as 500, greedy and seeded.
- `"rendered"`: another request came in between, the text was edited, or the server restarted. The partial answer is
  part of the prompt and the model goes on from there, but not exactly as an uncut answer would.

An answer that stopped at a stop string or inside a tool call cannot use the state. A partial answer with tool calls
gives 400 `not_supported`.

An answer also ends with `length` when the context has to grow and other programs hold the VRAM; `usage.engine.stopped_by`
is then `vram`. A prompt that finds no room gets 503 `context_vram_unavailable`. The server goes on in both cases. It is `context` when
the conversation fills the context: a continue would be refused, only a shorter conversation goes on.

## The recipe

Every answer has a top-level `recipe` (when streaming, in the chunk with the `finish_reason`):

```json
{"seed":101,"temperature":1,"top_p":1,"min_p":0.005,"top_k":0,"reasoning_effort":"high","max_tokens":500,
 "max_reasoning_tokens":null,"penalties":false,"system_fingerprint":"nc-...","prompt_tokens":54,"cached_tokens":0,
 "ingest":"token_steps","prompt_ids_hash":"bee831b813d69311","output_ids_hash":"127858a998403ae7","reproducible":true}
```

Send the seed back to get the same answer again with the same build, request and cache state. `output_ids_hash` is the
same hash as the line `generated ids hash` of `nc run`. `reproducible` is true when the request was greedy or had a
seed and no rendered `continue` was used.

## Snapshots

A snapshot is the state of a conversation, kept as a file: a long document is read once and asked about for days. It
takes about 32 MB plus 5.2 KB per token (1.4 GB at 262,144 tokens) in `<data>\sessions\`. `--sessions-gb` limits the
total size (default 64, 0 = off).

| Request | What it does |
|---|---|
| `GET /api/sessions` | the list, with `compatible`, `quota_bytes`, `used_bytes` |
| `GET /api/sessions/<name>` | its description, messages included |
| `POST /api/sessions` `{"name","title"?,"overwrite"?}` | saves the state that the engine holds now |
| `POST /api/sessions` `{"name","messages":[...],"reasoning_effort"?,"tools"?,"sources_json"?}` | reads these messages and saves the state. The last one must be a system or assistant message; put documents in the system message. No images |
| `POST /api/sessions/<name>/load` | restores the state |
| `DELETE /api/sessions/<name>` | deletes it |

- A name has 1 to 64 characters of `A-Z a-z 0-9 . _ -`.
- The chat field `"session":"<name>"` starts from the snapshot. Send the same first messages, `tools` and
  `reasoning_effort`; otherwise 409 `session_mismatch` and nothing is generated.
- **A snapshot only fits the build that wrote it**: same version, commit, GPU kernels, checkpoint and `--kv`. After an
  update, read the document again.
- Errors: 404 `not_found`; 409 `no_state`, `name_taken`, `session_incompatible`, `session_busy`; 507 `storage_quota`
  (the quota, or less than 1 GB would stay free); 501 when snapshots are off.

## A conversation put aside

The engine holds one conversation. When a request that has nothing to do with it arrives (a title, tags, another chat) or a
[job](#recorded-runs-and-jobs) starts, the server first writes the conversation to `<data>\runs\parked.ncsess`. The next request that
continues it reads this file instead of the whole conversation again, and gets the tokens it would have had without the interruption.

- **One conversation**, of at least 4,096 tokens (256 before a job). A shorter one is read again.
- A state of less than 4,096 tokens never replaces the one in the file. Nor does a longer one that answered a single question, unless it is
  longer than the file's, or the same conversation tried again.
- The file takes about 32 MB plus 5.2 KB per token (0.37 GB at 65,536 tokens). It is not written when less than 2 GB would stay free, or
  when the [prompt cache](#the-prompt-cache-on-the-disk) has just saved the same state.
- Another try of the last answer, after an interruption, reads the conversation again: the file holds the state after the answer.
- An answer that was stopped or cut by its limit is not in the file: it holds the conversation up to its last question, and only what
  comes after that is read again.
- Reading a document into a [snapshot](#snapshots), or loading one, puts the conversation aside too.
- **It holds the conversation in clear text, for 15 minutes at most.** The server deletes it 15 minutes after writing it, also while a long
  answer or a job runs; earlier when the conversation goes on, when the server stops, and when a chat of the page is deleted with "forget
  this". After that the conversation is read again.
- **`--put-aside-minutes N`** sets another time. **0 means no limit**: the file can then stay for hours, as long as the server runs.
- Exceptions to the time: a file that is just being read back is deleted right after; one that another program has open, as soon as the
  server can (it tries every 15 seconds). While the PC sleeps nothing is deleted, but soon after it wakes. After a crash or a power cut
  the file stays until the server starts again.
- Who can read it: [the same as your chats](SECURITY-MODEL.md#what-is-stored-on-your-disk). An `incognito` conversation is never written.
- `usage.engine.put_aside` is `saved` in the answer of the request that interrupted, `restored` in the one that read the file, with
  `put_aside_ms`.
- **`--put-aside off`** never writes it, for jobs too. Every interruption then costs a full read.

## The prompt cache on the disk

Off by default. With `--prompt-cache-gb N` the server keeps conversation states in `<data>\prompt-cache\` and loads
the longest one that a request extends, when the engine holds less. A conversation then also survives a restart: send
it again. **The files hold your conversations in clear text.**

- A state is saved after an answer when nobody waits, if the conversation has at least `--prompt-cache-min` tokens
  (4,096) and has grown by as many since the last save. A save that has begun is finished first, about one second per
  GB.
- `"save_prompt_state": true` saves the state after the prompt. Regenerating the answer then reads one token.
- `usage.engine.prompt_cache` is `hit`, `miss` or `off`, with `prompt_cache_tokens` and `prompt_cache_load_ms`.
- At the quota, the least recently used states are deleted. `DELETE /api/prompt-cache` deletes all of them.

## Progress of a long prompt

Reading a long prompt takes a while (about 9 minutes for a million tokens), and waiting behind another request adds to
it. Many programs give up when they hear nothing for that long.

- **With `"stream": true`** the headers are sent after at most one second, then a comment line `: keep-alive` after
  every 10 seconds without output. The event-stream format says that clients ignore such lines. An error found within
  the first second has its HTTP status; a later one is a `data:` line with an `error` object, on a stream whose status
  is 200.
- **Without streaming** HTTP allows one answer and nothing before it, so there is no sign of life. Raise the time limit
  of the client, or let it stream.

With `"stream": true` and `"stream_options": {"include_progress": true}` the stream holds comment lines, at most two
per second, which standard clients ignore: `: progress
{"phase":"ingest","done":61440,"total":140213,"elapsed_ms":41000}`. `total` counts the prompt tokens that were not
cached. `done` is an estimate during the ingestion pass.

## Tokens

`POST /v1/tokenize` takes one of `text`, `texts` (at most 4,096 strings) or `messages`. It never waits for a generation.

- `{"text":"Hello"}` gives `{"object":"tokenize","count":1}`; `"return_ids": true` adds the ids.
- With `messages` (and `tools`, `reasoning_effort`, `continue` as in a chat request) it counts the whole prompt exactly:

```json
{"object":"tokenize","count":1873,"context_length":262144,"reusable_tokens":1650,"cache_hit_tokens":0,
 "breakdown":{"header":13,"tools":0,"system":1290,"messages":[{"index":1,"role":"user","tokens":542,"reasoning_tokens":0,"image_tokens":0}]}}
```

`index` is the place of the message in your request; user messages that follow each other are joined, and counted under the first one.
`reusable_tokens` is what the engine would not compute again; `cache_hit_tokens` is the longest fitting state in the
prompt cache.

`POST /v1/detokenize` `{"ids":[1,22,333],"keep_special":false}` gives the text.

## Requests, queue and cancel

The engine works on one request at a time; `--queue` limits how many may wait. `GET /v1/requests` lists the running job
(`position` 0) and the waiting ones with `state` (`queued`, `ingesting`, `generating`, `running`), `prompt_tokens`,
`cached_tokens`, `ingested_tokens`, `generated_tokens` and `reasoning_tokens`. Its `kind` is `chat`, `session_save`,
`session_load`, `vram`, `replay` or `job`.

`POST /v1/requests/<id>/cancel` removes a waiting request or stops the running one before its next token. Its client
gets 409 `cancelled` (with `x-should-retry: false`, so that the OpenAI libraries do not send it again), or an error event on a stream that has begun. Closing the connection cancels too, before the
next token or the next block of an ingestion. A cancelled ingestion resets the conversation state; an answer that is stopped does not
([reuse](#reuse-of-a-conversation)).

## Health and live statistics

`GET /health`:

- `status`: `loading`, `ok`, `error` or `device_lost`. While loading, `loading` has the phase (`starting`, `checkpoint`,
  `experts`, `tiers`, `kernels`, `warmup`, `ready`), the progress and the elapsed time. After a load error the server
  answers for 5 seconds, then ends with exit code 1.
- `model`, `busy`, `queued`, `vision`, `workspace`, `context_length`, `version`, and `features`: which parts this
  server has (`tokenize`, `sessions`, `prompt_cache`, `tools`, `mcp`, `retrieval`, `pdf`, `runs`, `recorder`, `books`,
  `tools_switch` (false with `--tools off`; `tools` is also false while tools.json turns them off), `privacy`,
  `context_check`, `internals`, `gpu_status`, `keep_awake`, `game_mode`).
- `gpu`: temperature, power, fan, clock, use, and what limits the clock (`throttle`). Read through NVML, which only
  reads. A value that the board does not report is left out.
- `vram`: the memory mode ([game mode](USAGE.md#game-mode)). `power`: whether a request keeps the PC awake, and the
  times of the last sleep and wake-up. `mcp`, `jobs`, `config`: the state of these parts.
- `access`: only when the server is open to other computers: `remote` (you are one) and `opened`, the parts that are open to them.
- `engine`: counters since the start, in this order: `uptime_ms`, `tokens_generated`, `expert_lookups`, `vram_hits`,
  `ram_hits`, `ssd_loads`, `ssd_bytes_read`, `experts_in_vram`, `experts_in_ram`, `experts_total`, `vram_used_bytes`,
  `vram_total_bytes`, `ram_experts_bytes`. They are published after every token, so `uptime_ms` does not advance while
  the engine is idle or reads a prompt.

`usage.engine` of an answer has `prompt_ms`, `generation_ms`, `tokens_per_second` (completion tokens minus one,
divided by the generation time), `ingest` (`pass`, `token_steps` or `not_run`, the last with `ingest_note`),
`stopped_by` when an answer with `finish_reason` `length` was not ended by `max_tokens`: `vram` (other programs left no VRAM for a
longer context) or `context` (the context is full), the
expert counters of this generation and the sizes of the tiers. Depending on the request it also has `session`,
`prompt_cache`, `prompt_state`, `continue`, `vision_ms` and `vision_images`. With
[`--mtp-spec on`](USAGE.md#the-speculative-head) it has `mtp`: `guesses`, `right`, `steps_two` (steps of two tokens), `kept`
(those that gave both) and `tokens_in_pauses`.

The share of experts served from memory is `(vram_hits + ram_hits) / expert_lookups`. Reading the counters costs nothing
measurable ([PERFORMANCE.md](history/PERFORMANCE-1.0-to-1.5.md#thread-placement-and-live-statistics)).

## Metrics and the request log

`GET /metrics` gives Prometheus counters (`nc_requests_total`, `nc_prompt_tokens_total`, `nc_cached_tokens_total`,
`nc_generated_tokens_total`, `nc_reasoning_tokens_total`, `nc_prompt_cache_hits_total`, `nc_expert_lookups_total`,
`nc_vram_hits_total`, `nc_ram_hits_total`, `nc_ssd_loads_total`, `nc_ssd_bytes_read_total`) and gauges (`nc_busy`,
`nc_queue_depth`, `nc_context_tokens`, `nc_uptime_seconds`, `nc_info`, `nc_gpu_temperature_celsius`,
`nc_gpu_power_watts`, `nc_gpu_throttle`). Nothing is sent anywhere: a program on this machine has to ask.

`<data>\logs\requests.jsonl` gets one line per finished job: counts, times, seed, hashes, outcome. **It holds no
text.** `--log-content` adds the messages and answers in clear text, and the server says so when it starts.
`--request-log FILE` moves the file, `off` turns it off. It is rotated at 16 MB, 5 files are kept.

## Administration

- `POST /api/admin/vram` `{"mode":"reduced","vram_gb":4}`, `{"mode":"freed"}` or `{"mode":"normal"}`: [game
  mode](USAGE.md#game-mode). The change waits for the running answer. 409 `vram_mode_failed` when the server holds no experts in
  graphics memory (`--vram-gb 0`): there is nothing to give back.
- `POST /api/admin/shutdown` `{}`: cancels the running answer, saves the usage statistics and ends the server. Only
  from this machine, also with `--allow-remote`. With `--host` set to the address of a network card, a script of this machine
  needs the token of the file for that, like for everything else.
- **When the GPU is lost** (a driver reset, for example) `/health` says `device_lost`, requests fail with 503
  `device_lost`, and after 2 s the server ends with exit code 3. `start.ps1` then starts it again. The usage
  statistics of that run are not saved.

## The tools of the server

The server has [tools of its own](USAGE.md#tools). They are reached through these routes; the loop runs in the client:

1. `GET /api/tools` gives `{"tools":[...],"meta":{...}}`. Send `tools` unchanged in the chat request. `meta` says for
   each tool its `risk` and whether it asks (`never`, `always`, `unless_allowed`).
2. Post each call of the model: `POST /api/tools/call`
   `{"call_id"?,"name":"fs_read","arguments":"{...}","conversation_id"?,"project_id"?,"untrusted"?}`.
3. The answer is `{"status":"done","content","is_error","untrusted","duration_ms"}`, or a question:
   `{"status":"needs_approval","approval_id","tool","summary","risk","host","can_always","warnings","tier","untrusted","expires_in":300}`.
   Show the summary, the warnings and the outside passages as plain text.
4. Answer the question: `POST /api/tools/approvals/<id>` `{"decision":"allow_once"|"allow_always"|"deny"}` ([one more](#programs-of-the-chat-page)). The reply
   is the result, `denied`, or a second question for the same call (a redirect to another site), so ask in a loop. An
   approval works once and expires after 5 minutes (404 `approval_not_found`, 410 `approval_expired`).
5. Send the `content` back as a `tool` message.

`untrusted` in a request names outside text that the client knows of; it can only make the call stricter. Wrong
arguments or an unknown tool give `done` with `is_error`, so that the model can react. `GET` and `PUT
/api/tools/settings` always carry the whole [settings object](USAGE.md#tool-settings).

When the client closes the connection while a program of `run_python` or `run_powershell` runs, the program is ended.

### Programs of the chat page

The option "Calculate with Python" of the page adds a member to a call of `run_python`. `meta.run_python` has `"program_input":true` when
the server knows it, the `limits` of a run as text, and `can_keep`, which is true when the page may offer `allow_chat`.

`"program":{"question":"<id>","files":[{"name":"question.txt","label":"","text":"..."}],"left":4,"max_chars":4000}`

| Member | Meaning |
|---|---|
| `files` | at most 50, 4 MB together: `question.txt` and `file1.txt` to `file50.txt`, which the program finds in its current folder, read only. `label` (at most 200 characters) is shown in the question |
| `left` | 0 to 4: the runs left after this one. The server adds a line about it after the output |
| `max_chars` | 100 to 100,000: a longer output keeps its first two thirds and its last third |
| `question` | id of the message that is answered (`[A-Za-z0-9_-]`, at most 64) |

Anything else gives 400. A question about such a call has `"keep":{"offered","why","ended","source"}`. When `offered` is true, the
decision `allow_chat` runs the program and lets the next ones of this chat run without a question ([what this
covers](SECURITY-MODEL.md#programs-without-a-question-calculate-with-python)). Only the chat page on the computer of the engine can
give it and use it: for other clients `why` is `not_page`, and the decision gets 403 `page_only`. The other reasons are
`outside_text`, `settings`, `runs` (5 programs were run for this question) and `hidden_characters`. A run without a question has
`"by":"chat_allow"`. `ended` is true when the chat had the permission and lost it for this reason, and `source` names the outside text.

`GET /api/tools/programs/<conversation>` gives `{"without_asking","runs"}`, `DELETE` ends the permission; `DELETE /api/tools/programs` ends
it in every chat. These routes are closed to other computers.

## MCP routes

`GET /api/mcp/servers` gives for each server of `mcp.json` its `transport`, `state` (`starting`, `ready`, `new`,
`changed`, `failed`, `disabled`), `error`, `tools`, `approved` and `review`. A file that cannot be read adds
`config_error`.

In the states `new` and `changed`, `review` holds what the user must see, all of it as plain text: the program or
address, its arguments and files with their hashes, its access, its tools with their full descriptions, what changed,
passages that look like orders to the model, and `empty_folders`, the declared folders that were replaced by an empty
one while the tools were listed. `POST /api/mcp/approvals/<id>` `{"decision":"approve"|"deny"}`
answers it.

## Search indexes

| Request | What it does |
|---|---|
| `POST /api/retrieval/indexes` `{"name","folder","sub"?,"globs"?}` | builds or rebuilds an index of a folder of the tool settings: 202 |
| `GET /api/retrieval/indexes`, `GET .../<name>` | state (`building`, `ready`, `failed`), files, chunks, bytes, `snapshot` |
| `DELETE .../<name>` | stops a build and removes the files; 409 `index_busy` while another program has one of them open |
| `POST .../<name>/query` `{"query","k"?:8,"max_tokens"?:24000}` | the best passages: `results` with path and lines, and `context`, the text to put into the message |

`k` is 1 to 50, `max_tokens` 200 to 1,000,000. Passages that do not fit are counted in `omitted`; passages whose file
changed since the build are left out and counted in `stale`. Files in UTF-16 and Windows-1252 are read like those of the folder tools. A
rebuild replaces the index when it is complete: when it fails, or the server ends before, the index of before goes on.

## Recorded runs and jobs

| Request | What it does |
|---|---|
| `GET`, `DELETE /api/runs` | the recorded runs, newest first; deletes all |
| `GET`, `DELETE /api/runs/<id>`; `GET /api/runs/<id>/steps/<n>` | the steps; one step with all its messages |
| `POST /api/runs/<id>/fork` | `{"step":2,"edits":[{"index":2,"content":"..."}],"seed"?,"title"?,"allow"?,"window"?,"limits"?}`: a job that goes on from there; 409 for a run of the agent mode |
| `POST /api/replay` `{"run","from"?,"to"?}` | generates the steps again and compares; `GET` shows the progress and the result, `DELETE` stops it |
| `GET`, `POST /api/jobs`; `GET`, `DELETE /api/jobs/<id>` | the jobs; a new job or a batch; one job with its open question |
| `POST /api/jobs/<id>/pause`, `/cancel`, `/resume` | `resume` takes new limits `{"steps"?,"minutes"?}`. `cancel` ends a script or a call to a local MCP server that is running; `pause` waits for its result. A server that is stopped ends them too, and asks you again before it repeats the call |
| `POST /api/jobs/<id>/decide` | `{"call_id","card","decision":"allow_once"\|"allow_job"\|"deny"}` |

```json
{"title":"Weekly notes","prompt":"...","system":"...","tools":["fs_write"],
 "allow":[{"tool":"fs_read"},{"tool":"fs_write","path":"notes/out","overwrite":false},{"tool":"web_fetch","host":"example.org"}],
 "window":{"hours":"22:00-07:00","idle_minutes":10,"not_in_game":true},"limits":{"steps":30,"minutes":120},
 "reasoning_effort":"high","temperature":0.7,"max_tokens":4096,"seed":1}
```

`"prompts":["..",".."]` makes one job for each; `messages` starts from a conversation of texts. The states are
`queued`, `running`, `waiting`, `paused`, `stopped` (a limit), `done`, `failed` and `cancelled`; `reason` and
`blocked` say why. When other programs hold the VRAM, a job or a task waits and makes the step again, after one minute at first and at
most 15.

## Agent mode

A task works on a private copy of a folder ([USAGE.md](USAGE.md#agent-mode)). Its `id` is that of a job: it also stands in `/api/jobs`,
with a member `agent`, and its recorded run has the `source` `agent`. These routes are for this computer only.

| Request | What it does |
|---|---|
| `GET /api/agent` | `available`, the default and largest limits, after how many days copies and backups are deleted |
| `POST /api/agent/preview` `{"folder","limits"?,"include"?}` | what would be copied (`files`, `bytes`) and what is `left_out`, with the reasons; writes nothing |
| `GET`, `POST /api/agent/tasks`; `GET`, `DELETE /api/agent/tasks/<id>` | the tasks; a new one; one with its messages; deletes it with its copy and backups |
| `POST .../<id>/approve` | `{"plan":"<plan_id>","text"?,"note"?,"test"?,"programs"?,"limits"?}`: the permission; `text` is the plan as the person changed it, only that version then counts; 409 `plan_changed` for another plan |
| `POST .../<id>/message` `{"text"}` | a word to the model: corrects the plan, or is read after the step in progress |
| `POST .../<id>/pause`, `/stop`, `/resume` | `resume` takes new limits `{"steps"?,"minutes"?}`. After a stop while a plan waited, `resume` asks for that plan again, and a message leads to a new one |
| `GET .../<id>/changes` | the changes, each with `id`, `path`, `kind`, `state`, `after` and its `hunks` |
| `POST .../<id>/accept` | `{"changes":[{"id","after","hunks"?:[1,3]}]}`: writes them into the real folder; one result per change |
| `POST .../<id>/refuse`, `/undo` | `{"changes":[{"id"}]}`; `undo` puts the backup back |
| `POST .../<id>/finish` | ends the review: open changes are refused, the copy is deleted |

```json
{"goal":"The test of the parser fails. Repair it.","folder":"D:/work/calc","test":"python -m unittest","programs":"all",
 "include":[],"limits":{"steps":60,"minutes":60,"files":5000,"mb":200,"run_seconds":120}}
```

Only `goal` and `folder` are needed; the sampling fields and `window` of a job are accepted too. `programs` is `all`, `test`
(only the test command) or `none`. `stage` says where a task is: `planning`, `approve` (the plan waits), `working`, `paused`,
`stopped` (a limit, a repetition, an error: `reason`), `review`, `closed`. `/health` counts them in `agent`: `tasks` (not closed),
`working`, `waiting` (a plan), `review`. A result of `accept` has `ok`, or a `code` such as
`changed_outside`, `exists`, `missing`, `link`, `in_use`, and a `message`.

## Privacy, books and changed files

| Request | What it does |
|---|---|
| `POST /api/privacy/forget` `{"conversation":ID}` | lists everything made from the conversation; with `"delete":true` deletes it. `skip` and `also` are lists of item keys. A `delete`, `skip`, `also` or `dry_run` of another type is refused with 400 |
| `POST /api/privacy/release` `{}` | the engine drops an incognito conversation now |
| `GET`, `PUT /api/privacy/retention`, `POST /api/privacy/retention/run` | the retention rules; `{"dry_run":true}` deletes nothing. A rule for conversations also deletes the snapshots saved from them (`snapshot` in the answer), but not one that another conversation names. `job` leaves tasks of the agent mode alone until their review has ended, and 30 days longer while an accepted change can be undone |
| `/api/books`, `/api/books/<id>`, `/api/books/<id>/text?from=&to=` | books, the reader's position, the text up to it (403 `after_position` beyond). `unreadable` in the list counts the books whose file is damaged or held by another program |
| `POST /api/context/locate`, `check`, `read` | loaded files compared with the folders of the tool settings |

`DELETE /api/conversations/<id>` deletes only the conversation and those of its attachments that no other conversation or project
uses. While the file of a conversation or project cannot be read (damaged, or held by another program) nobody knows what it uses:
no attachment is deleted then. A file that another program holds (also of a book, or `retention.json`) gives 503 `file_busy`; 404 means that it is not there. A `POST` or `PUT` to `/api/projects`,
`/api/conversations` or `/api/files` with a known field of the wrong type is refused with 400, and nothing is written (new in
1.3.0; before, it could end the server).

### The revision of a conversation

`/api/conversations/<id>` has a number `rev`: 1 when the conversation is made, one more at every save. A chat written by
version 1.2 or before has none, which counts as 0. A `PUT` that sends the `rev` it was made from is refused with 409
(`revision_conflict`) when the conversation has changed since; the file stays as it was. A `PUT` without `rev` is
accepted, so a script that wants to be safe sends it. A request with only `title`, `pinned` or `project_id` needs no number
and does not change it. Projects, prompts and presets have the same number and the same rule (new in 1.4.0; what
was written before counts as 0).

### Backup

`GET /api/backup` sends one file with every conversation, project and attachment of the workspace. It is text, one JSON object
per line: a first line with `format` (`chonkstream-backup`) and `version` (1), then `project`, `conversation` and `file`
entries (attachments in base64), then an `end` line with the counts, the objects that were `left_out` because their files are
damaged or held by another program, and the SHA-256 of everything before it. A file without that last line is incomplete.

To restore: `POST /api/backup/restore` `{"bytes":N}` answers `{"id","part_bytes"}`; send the file in order with
`PUT /api/backup/restore/<id>?offset=K` (`application/octet-stream`, at most `part_bytes` each); then
`POST /api/backup/restore/<id>` `{}` checks the whole file and adds its contents under new ids. Nothing that exists is
changed. An incomplete, changed, foreign or malformed file is refused with 400 (`bad_backup`) and nothing of it is kept.
`DELETE` gives up. One restore runs at a time, of at most 16 GB; it needs about twice the size of the file on the disk.

## Internals

A recording holds, for every generated token, what the engine chose. It is meant for research and teaching. The format
is experimental: `version` in its header changes when it changes. The tokens are the same with and without it.

```json
"internals": {"experts": true, "attention": false, "hidden": false, "top_logits": 0, "output": "stream"}
```

| Member | Recorded for every generated token | Bytes per token | Time per token |
|---|---|---|---|
| `experts` | the 10 experts of each of the 28 expert blocks: id, gate weight, tier (VRAM, RAM, SSD) | 1,992 | 0.02 ms |
| `attention` | the 2,048 positions read by each of the 8 attention blocks; nothing up to 2,048 tokens of context, where every position is read | 65,536 | 0.1 ms |
| `hidden` | the final hidden state, 3,072 floats | 12,288 | with `top_logits` |
| `top_logits` | the N highest raw logits, 0 to 100 | 8 N | 2.3 ms, with `hidden` |

The times were measured once with a 12 GiB arena.

- `output` is `"stream"` or `"file"`. A stream carries one chunk with the header, then one record per token in base64.
  If the client reads slowly, the generation waits once 32 MB are pending.
- A file is written to `<data>\internals\<request id>.nci`. `GET /api/internals` lists them, `GET
  /api/internals/<id>?offset=N&length=M` reads at most 16 MB. `--internals-gb` limits their size (default 2 GB, 0 = no
  files). An incognito request can only stream.
- A record describes the pass that produced the token, so it reads the token before it. The prompt is not recorded.
  The tier depends on what ran before; the ids and weights do not. An attended position was read; that is not a reason
  for the token.
- Only clients on this machine may ask (403 `local_only`). **A recording is conversation data**: it holds the token
  ids, reasoning included.
- The answer has a summary: `"internals": {"output","id","file_bytes","records","bytes","truncated","record_ms"}`.

The byte layout is described in `src/server/internals.h`. The [Python package](../python/README.md) reads it into
arrays.
