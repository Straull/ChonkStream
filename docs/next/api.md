# nc serve and the API: what is new in 1.2 (api lane)

This file lists the server and API features added for 1.2. A later step folds it into the main documents. Each table
entry has its details in a section below.

### Routes

| route | what it does |
|---|---|
| `GET /health` | state, load progress, version, features, engine statistics (no key needed) |
| `GET /metrics` | the same counters for Prometheus |
| `GET /v1/models` | the model, with `context_length`, `vision`, `system_fingerprint` |
| `POST /v1/chat/completions` | chat; the new fields are in the next table |
| `POST /v1/tokenize`, `POST /v1/detokenize` | exact token counts of a text or a whole conversation; ids to text |
| `GET /v1/requests`, `POST /v1/requests/<id>/cancel` | the running and waiting jobs; cancel one |
| `/api/sessions`, `/api/sessions/<name>`, `/api/sessions/<name>/load` | named snapshots |
| `GET`, `DELETE /api/prompt-cache` | list or wipe the prompt cache on the disk |
| `POST /api/admin/vram`, `POST /api/admin/shutdown` | game mode; stop the server |

With `--api-key`, every route under `/v1/` and `/api/`, and `/metrics`, needs `Authorization: Bearer <key>`. A POST or PUT
body must be `application/json`.

Every `/api/` route also needs the header `X-NC-Token`, with the token of the running server (403 `invalid_token` otherwise). The
chat page has it; a script reads it in `data\run\server-<port>.json`. Requests from a web page of another origin get 403
`foreign_origin` on every route, and a `Host` that does not name this machine gets 403 `host_not_allowed` (`--allow-host NAME`
adds a name). `/v1/` needs no token. See "The local server" in `security.md`.

### New fields of `POST /v1/chat/completions`

| field | meaning | changes the tokens |
|---|---|---|
| `tools`, `tool_choice` `"auto"` or `"none"`, role `tool` | tool calling | the tools are part of the prompt; `"none"` bans calls |
| `stop` | up to 4 stop strings | no, it ends the answer earlier |
| `logprobs`, `top_logprobs` | log probabilities | no |
| `presence_penalty`, `frequency_penalty`, `logit_bias` | penalties and biases | yes |
| `max_reasoning_tokens` | thinking budget | yes, once the budget is reached |
| `include_reasoning` | `false`: the reasoning is not sent | no |
| `continue` | goes on with a cut answer | not on the `state` path |
| `session` | starts from a snapshot | no |
| `save_prompt_state` | keeps the state after the prompt | no |
| `stream_options.include_progress` | progress comments while the prompt is read | no |

New in every answer: `system_fingerprint`, `recipe`, the header `X-Request-Id`. A request that uses none of the fields above
gets the tokens of 1.1.0.

### New options of `nc serve`

| option | default | meaning |
|---|---|---|
| `--data-dir DIR` | `data` in the ChonkStream folder | workspace, snapshots, prompt cache and logs |
| `--sessions-gb N` | 64 | quota of the snapshots; 0 = off |
| `--prompt-cache-gb N` | 0 = off | quota of the prompt cache |
| `--prompt-cache-min T` | 4096 | the smallest state worth keeping, in tokens |
| `--request-log FILE\|off` | `<data>\logs\requests.jsonl` | one line per request, without its text |
| `--log-content` | off | also writes the text into the request log |

`nc --version` works without a command.

## Version and build identity

- `nc --version` and `nc version` print one line and exit with 0 without loading anything:
  `nc 1.2.0-dev (commit a1b2c3d, clean)`. A build made without git information prints `nc 1.2.0-dev (commit unknown)`.
- The first line of the `nc serve` log is `nc 1.2.0-dev (commit a1b2c3d) serve`.
- `/health` has a `version` object:
  `{"version":"1.2.0-dev","commit":"a1b2c3d","dirty":false,"kernel_hash":"...","checkpoint_id":"...","kv":"fp8","system_fingerprint":"..."}`.
  While the model loads, `kernel_hash` and `checkpoint_id` read `"pending"`. `kernel_hash` reads `"unknown"` in a build
  whose GPU layer does not compute the kernel-source hash.
- `system_fingerprint` (`nc-<version>-<commit>-<first 8 digits of kernel_hash>-<kv>`) is a top-level member of every chat
  completion, every stream chunk and every `/v1/models` object, as in the OpenAI API. Two answers with the same
  fingerprint, the same request and the same seed come from the same build, checkpoint and cache mode.
- The run report (`nc run --json FILE`, schema nc-run/1) has a `build` member holding the same object.
- Every session saved by `nc run --save-session FILE` (or `/save FILE`) gets a sidecar `FILE.json`:
  `{"build":{...}}`. The session file itself is unchanged (format version 2).

## The server answers while the model loads

`nc serve` opens its port first, then loads the model. Until the model is ready:

- `GET /health` answers 200 with `"status":"loading"` and
  `"loading":{"phase":"checkpoint","progress":-1,"elapsed_ms":8123}`. The phases are, in order, `starting`,
  `checkpoint`, `experts`, `tiers`, `kernels`, `warmup`, then `ready`. `progress` is between 0 and 1 within a phase, or -1
  when it is not known.
- Every `/v1/*` route, the writes and loads of `/api/sessions*` and `/api/admin/*` answer 503 with code `model_loading` and `Retry-After: 2`.
- `GET /` (the page), the workspace routes and the routes of the other parts of the server work.
- If the load fails, `/health` answers `"status":"error"` with `loading.error` for 5 seconds, then the process ends with
  exit code 1. The detailed reason is in the server log.
- The line `serve: http://127.0.0.1:8080/ ...` that scripts wait for is still printed when the model is READY, as
  before. The earlier line `listening on http://...` tells that the port is open.
- Ctrl+C while the model loads ends the process at once, as in 1.1.0.

## /health

`/health` (no API key needed) now always has `vision` and `workspace` (booleans), `context_length` once the model is
ready, `version`, and `features`:

```json
{"status":"ok","model":"mistral-5-nano","busy":false,"queued":0,"vision":true,"workspace":true,
 "context_length":262144,"version":{...},"features":{"tokenize":true,"sessions":true,"prompt_cache":false},"engine":{...}}
```

`status` is `ok`, `loading`, `error` or `device_lost`. The features of the other parts of the server (tools, mcp,
gpu status, ...) and their `/health` members are added after `tokenize`, `sessions` and `prompt_cache` when those parts are present.

## Request ids, the queue, cancel

- Every response of `POST /v1/chat/completions`, errors included, has an `X-Request-Id: chatcmpl-...` header. It is the
  `id` of the completion.
- `GET /v1/requests` lists the running job (`position` 0) and the queued ones (1, 2, ...):
  `{"object":"list","data":[{"id":"chatcmpl-...","kind":"chat","state":"generating","position":0,"created":1766300000,
  "prompt_tokens":140213,"cached_tokens":0,"ingested_tokens":140213,"generated_tokens":311,"reasoning_tokens":250}]}`.
  `state` is `queued`, `ingesting` (the prompt is being fed), `generating` or `running` (a job that is not a chat).
  `ingested_tokens` counts the NEW prompt tokens fed so far (from 0 to `prompt_tokens - cached_tokens`); after a
  layer-major ingestion pass it jumps to the end of the pass. The route never waits for the engine.
- `POST /v1/requests/<id>/cancel` (an empty body is allowed) answers `{"id":"...","cancelled":true}`. A queued request is
  removed; the running one stops before its next token (as when its client disconnects). The client of a cancelled
  request gets 409 with code `cancelled` when nothing was sent yet, or, on a stream that has started,
  `data: {"error":{...,"code":"cancelled"}}` followed by `data: [DONE]`. A finished or unknown id gives 404.

## Tokenize and detokenize

They run on the server's I/O threads and never wait for a generation (the tokenizer is read-only and thread-safe;
checked once while a 500-token generation ran: 86 calls, all exact, at most 26 ms each). 503 `model_loading` until the
model is ready.

`POST /v1/tokenize` takes exactly one of `text`, `texts` or `messages`:

- `{"text":"Hello"}` -> `{"object":"tokenize","count":1}`: plain BPE, no special tokens. `"return_ids":true` adds `ids`.
- `{"texts":["a","b"]}` (at most 4096 strings) -> `{"object":"tokenize","counts":[1,1]}`.
- `{"messages":[...],"reasoning_effort":"high"}`: the whole chat prompt exactly as `/v1/chat/completions` renders it,
  with the same validation (the same 400 errors) and images (their tokens come from the image size):

```json
{"object":"tokenize","count":1873,"context_length":262144,"reusable_tokens":1650,"cache_hit_tokens":0,
 "breakdown":{"header":13,"tools":0,"system":1290,"messages":[{"index":1,"role":"user","tokens":542,"reasoning_tokens":0,"image_tokens":0}]}}
```

  `header` is the BOS token and the settings block; `system`, `tools` and each message count their control tokens.
  `reusable_tokens` is the number of tokens the engine holds now that a chat request with these messages would not
  compute again (0 when it would start from scratch). `cache_hit_tokens` is the length of the longest state
  in the prompt cache on the disk that the request extends (0 when the cache is off).

`POST /v1/detokenize` `{"ids":[1,22,333],"keep_special":false}` -> `{"object":"detokenize","text":"..."}` (valid UTF-8).
An id outside the vocabulary gives 400 with param `ids`.

## Decisions (where the contract left a choice)

- The `serve: http://` line keeps its 1.1.0 meaning (the model is ready) so that existing scripts keep working; the
  port is open earlier (`listening on ...`).
- `reusable_tokens` follows the engine's real reuse rule (the held ids are a proper prefix of the new prompt, or the
  request is the previous conversation + the answer + one user message), not just the longest common prefix: the
  state of the recurrent layers cannot be rolled back, so a partial common prefix is not reusable.
- `ingested_tokens` excludes cached tokens.
- A cancelled request's client gets 409 `cancelled` (not streamed yet) or an error event (stream started).
- The routes of other parts (`/api/...` registered in `src/server/hooks.h`) receive `{}` when a POST or PUT has no
  body; a non-empty body must be `application/json` and valid JSON (415 / 400 otherwise).
- `/health` `vision` and `workspace` are always present now (they were present only when true).
- While loading, `vision` is false and `context_length` is absent.

## Tool calling on /v1/chat/completions

The server now takes OpenAI tool definitions and returns tool calls. The client runs the tools itself and sends
the results back as `tool` messages. The server never runs a tool.

Request:
- `tools`: an array of at most 128 `{"type":"function","function":{"name","description"?,"parameters"?}}`.
  The name must match `^[A-Za-z0-9_-]{1,64}$`. Anything else gives 400 `invalid_tools`. An empty array means
  no tools, as in 1.1.0.
- The list is put into the prompt as `[AVAILABLE_TOOLS]` in a canonical form:
  - the JSON as received, with key order kept;
  - `", "` and `": "` as separators;
  - non-ASCII text kept as UTF-8, and `/` not escaped;
  - numbers written as Python's `json.dumps` writes them (`1.5`, `10`, `1e+20`).

  The same tools always give the same bytes. **Send your tools in a stable order**, or the cached prompt cannot be
  reused.
- `tool_choice`:
  - `"auto"` is the default.
  - `"none"` still puts the tools block in the prompt, so the prompt does not change. It bans the `[TOOL_CALLS]`
    token. That changes the sampling, and it is never on by default.
  - `"required"` and a named function give 400 `not_supported`, because they need constrained decoding.
  - `parallel_tool_calls` is ignored: the model may emit several calls.
- An assistant message can carry `tool_calls:[{"id","type":"function","function":{"name","arguments":"<string>"}}]`
  with `content` null or a string. `arguments` must be a string: an object gives 400 `invalid_tools`.
- A message `{"role":"tool","tool_call_id":..,"content":..}` must come after an assistant message with tool calls,
  or after another tool message. Otherwise the request gets 400 `invalid_conversation`. The content is a string or
  text parts. `tool_call_id` and `name` are accepted, but the template has no ids, so they are not used.

Response:
- `message.tool_calls`: one entry per call, with id `call_<24 hex>`. `arguments` is the generated text with the
  white space around it stripped. It is never repaired, so it may not be valid JSON.
- `content` is null when calls exist and the content is only white space.
- `finish_reason` is `tool_calls` when the answer ended normally after at least one call. A call cut by
  `max_tokens` gives `length`, with the partial call.
- Streaming, for each call:
  1. `{"tool_calls":[{"index":i,"id":..,"type":"function","function":{"name":..,"arguments":""}}]}` once the name is
     complete;
  2. `{"tool_calls":[{"index":i,"function":{"arguments":"<piece>"}}]}` deltas;
  3. at the end, `finish_reason` `tool_calls`.

Prompt reuse: the server remembers the calls it returned. A request that holds the previous conversation, then that
answer, then either one user message or one or more tool messages, continues from the engine state, so the
conversation is not computed again:
- the answer must have the same content (compared with white space stripped when there are calls), the same
  reasoning, and the same calls by name and arguments (stripped);
- call ids are not compared.

### Decisions
- `tool_choice:"none"` without tools (or with an empty list) does nothing, so a 1.1.0 request that sent it gets
  exactly the same tokens.
- When the model emits `[TOOL_CALLS]` in a request without tools, it is still reported as `tool_calls`. 1.1.0
  dropped that text.
- The tool call id is made by the server when the name is complete. It uses the same random source as the chat ids.
- Whitespace is stripped from the arguments while they stream: leading white space is dropped, and trailing white
  space is held back until more text follows. So the streamed pieces join up to exactly the non-streaming
  `arguments`.
- Role `function` (the old OpenAI form) is still refused.
- `/v1/tokenize` with `messages` takes the same `tools` and counts the tools block.

## Stop sequences, logprobs, penalties and logit_bias

### Stop sequences (`stop`)
- `stop` is a string or an array of at most 4 strings of 1 to 256 bytes each. `""`, `[]` and `null` mean no stop
  string, as in 1.1.0. An empty string inside an array, a fifth entry or a longer string is a 400.
- Matching runs on the decoded answer text only: never on the reasoning, never on tool-call names or arguments.
- The answer ends just before the earliest match. When two strings match at the same byte, the first one listed wins.
  `finish_reason` is `"stop"` and the choice gets `"stop_reason":"<matched string>"`.
- Text that could be the start of a stop string is held back until it is clear, so a stop string is never streamed.
  Held text is released when the answer ends or when a tool call starts.
- `stop_reason` is sent only when the request had stop strings. It is `null` when the answer ended another way
  (EOS or length). A request without `stop` gets exactly the 1.1.0 response.
- After a stop the engine state holds text the client never saw. The next request is therefore not continued at the
  message level. The engine re-reads the conversation, unless its held tokens happen to be an exact token prefix of
  the new prompt; reusing that prefix is always exact. Stop strings never change the tokens that are generated before
  the match.

### Log probabilities (`logprobs`, `top_logprobs`)
- `logprobs: true` adds `choices[0].logprobs = {"content":[...],"reasoning_content":[...]}`. `top_logprobs` (0 to 20,
  default 0) adds the most likely alternatives to each entry. `top_logprobs` above 0 without `logprobs: true` is a 400.
- An entry is `{"token","logprob","bytes","top_logprobs":[{"token","logprob","bytes"},...]}`:
  - `token` is the token's bytes made valid UTF-8, and `bytes` holds the exact bytes.
  - The values are the log-softmax of the model's raw logits: temperature 1, before min_p, top_k, top_p and the
    penalties, computed in double. They describe the model, not the sampler.
  - A value of minus infinity is written as -9999.0. `top_logprobs` is always an array, empty when 0 alternatives
    were asked.
- Each generated token goes into the list of the channel it was produced in (answer or reasoning). Control tokens
  ([THINK], [/THINK], [TOOL_CALLS], [ARGS], EOS) and the tokens of tool-call names and arguments are left out.
- When streaming, each chunk carries `logprobs` for the tokens of its delta. Entries whose text is still held back
  (an incomplete character or a possible stop string) come with the next delta of their channel, or in the final
  chunk. The entries of the tokens that formed a matched stop string are still reported.
- logprobs make the engine read the whole logit row for every token instead of the GPU candidates. The sampled tokens
  are unchanged: the code1 reference request gives the same text with and without logprobs.

### Penalties and `logit_bias` (opt-in: they change the tokens)
- `presence_penalty` and `frequency_penalty` take values in [-2, 2]. `logit_bias` is an object
  `{"<token id>": bias}` with at most 1024 entries; each bias is in [-100, 100].
  - A key that is not a decimal token id below the vocabulary size is a 400.
  - A bias of -100 bans the token (its logit becomes minus infinity). Entries with bias 0 are ignored.
- They act on a copy of the raw logits, before the temperature:
  - first the penalty: `presence * [c > 0] + frequency * c` is subtracted from every token generated `c > 0` times in
    this request. All channels and control tokens count.
  - then the bias is added. After that the normal sampling chain runs.
- Any non-neutral value makes the request use the whole logit row. With the neutral values (absent, 0, `{}`) the
  1.1.0 code path runs unchanged.
- `Sampler::adjust` and `LogitAdjust` are declared in src/model/sampler.h.

### Decisions
- `stop_reason` appears only for requests that sent stop strings, so that 1.1.0 clients and tests see unchanged
  bodies.
- Tokens of tool calls get no logprob entry (the contract names only the two text channels).
- The penalty is subtracted first and the bias added second, as two float operations. The contract's formula is the
  same up to float rounding order.
- The interface for these features is `ChatRequest::stop`, `logprobs`, `top_logprobs`, `presence_penalty`,
  `frequency_penalty` and `logit_bias`, plus `TokenSink::logprob(channel, TokenLogprob)` and
  `TokenSink::stop_matched(string)`, both with default no-ops. The `StopMatcher` helper is in src/server/api.h.

## Thinking budget, hidden reasoning, continue, answer recipe

### Thinking budget (`max_reasoning_tokens`, opt-in: it changes the tokens)
- `max_reasoning_tokens` is an integer >= 1. Absent or null means no budget.
- When that many reasoning tokens were generated and the model is still thinking, the next token is `[/THINK]`. It is
  forced: it is not sampled and uses no random number. It counts as a completion token, not as a reasoning token.
- The choice then has `"reasoning_truncated":true` (when streaming, on the final chunk).

### Hidden reasoning (`include_reasoning`)
- `"include_reasoning":false` sends no `reasoning_content`, neither text nor logprobs. The model thinks as usual, and
  `usage.completion_tokens_details.reasoning_tokens` still counts it. The generated tokens do not change.
- The server keeps the reasoning of the last answer in memory. The next turn can send that answer without its
  reasoning and still continues from the engine state.
- The price: after another conversation or a restart, that reasoning is lost. The conversation is then rendered without
  it, so the model no longer sees what it thought before.

### Continue an answer cut by `max_tokens` (`continue`)
- Send the same conversation plus the partial answer as the last message
  (`{"role":"assistant","content":...,"reasoning_content":...}`, exactly as received) with `"continue": true`. The
  response holds only the new text. `usage.prompt_tokens` includes the partial answer.
- `usage.engine.continue` tells how it was done:
  - `"state"`: the engine still held the cut answer. It goes on from the last token with the same random state and the
    same penalty counts, so the tokens are those of an uncut run with the same sampling options. `seed` is ignored.
    Checked once on the real model: 200 + 300 tokens give the same text as 500, greedy and seeded.
  - `"rendered"`: anything else (another request came in between, the text was edited, the server restarted). The
    partial answer is put in the prompt and left open. The model goes on from there, but not exactly as an uncut run
    would. When only reasoning is given, the answer goes on inside the reasoning.
- The last message must be an assistant message without tool calls, else 400.
- Send the same `reasoning_effort` and `tools` as before, or the state cannot be used. The sampling options of the new
  request apply.
- `/v1/tokenize` with `messages` accepts `continue` too, and leaves the last message open.

### Answer recipe (`recipe`)
Every chat answer has a top-level `recipe` (when streaming, on the chunk that has the `finish_reason`):

```json
"recipe":{"seed":101,"temperature":1,"top_p":1,"min_p":0.005,"top_k":0,"reasoning_effort":"high","max_tokens":500,
  "max_reasoning_tokens":null,"penalties":false,"system_fingerprint":"nc-...","prompt_tokens":54,"cached_tokens":0,
  "ingest":"token_steps","prompt_ids_hash":"bee831b813d69311","output_ids_hash":"127858a998403ae7","reproducible":true}
```

- Without `seed` in the request, the server draws one in [0, 2^53) and reports it here. Send it back to get the same
  answer again (same build, same request, same cache state).
- `output_ids_hash` is computed as the `generated ids hash` line of `nc run`, so the two can be compared.
- `reproducible` is true when the request was greedy or had a seed, and no rendered continue was used.

### Decisions
- Only the request that directly follows a cut answer can use the state path: any other chat request drops it.
- After a stop string or inside a tool call the state path is not offered.
- On the state path the thinking budget counts the reasoning of the whole answer. On the rendered path it counts only
  the new reasoning.
- Stop strings are not matched across the cut: the held-back text is sent when the first part ends.
- An answer cut in the middle of a character ends with U+FFFD, as in 1.1.0. The continuation starts with the whole
  character. The client may drop that U+FFFD before it sends the partial answer back.
- With hidden reasoning, an answer cut while still thinking is empty for the client. An empty partial answer is
  accepted with `continue`; if the state is gone, the answer starts again from the beginning.
- On the state path `recipe.seed` is the seed of the first part, and `output_ids_hash` covers only the new tokens.
- `continue` with tool calls in the partial answer gives 400 `not_supported`.

## Snapshots, prompt cache, ingestion progress

### Named snapshots (`/api/sessions`)
A snapshot is the state of a conversation, kept as a file: a long document is read once, then asked about for days.
Files: `<data>\sessions\<name>.ncsess` (session format version 2) and a sidecar
`<name>.ncsess.json` (title, sizes, build, messages, last answer). `<data>` is `--data-dir DIR` (default: `data` in the
ChonkStream folder). `--sessions-gb N` limits their total size (default 64; 0 turns snapshots off). A snapshot takes
about 32 MB plus 5.2 KB per token (`--kv fp8`): 1.4 GB at 262,144 tokens.

| route | what it does |
|---|---|
| `GET /api/sessions` | the list, with `compatible`, `quota_bytes` and `used_bytes`. Also answers while the model loads (`compatible` is then null) |
| `GET /api/sessions/<name>` | the sidecar, messages included |
| `POST /api/sessions` `{"name","title","overwrite"}` | saves the state the engine holds now: 201 |
| `POST /api/sessions` `{"name","messages":[...],"reasoning_effort","tools"}` | reads these messages (the last one must be a system or an assistant message) and saves the state: 201. Put the documents in the system message |
| `POST /api/sessions/<name>/load` | restores the state: `{"name","tokens","load_ms"}` |
| `DELETE /api/sessions/<name>` | deletes it |

- Names: 1 to 64 characters of `A-Z a-z 0-9 . _ -`, without the Windows device names (`con`, `nul`, ...).
- Errors: 404 `not_found`, 409 `no_state`, `name_taken`, `session_incompatible` or `session_busy`, 507 `storage_quota`
  (the quota, or less than 1 GB would stay free on the disk), 501 `not_implemented` when snapshots are off.
- Saving and loading are jobs of the generation queue: they wait for the running answer, and `/v1/requests` lists them
  (kinds `session_save` and `session_load`). Closing the connection while the messages are read cancels the job.
- Chat field `"session":"<name>"`: the conversation starts from that snapshot. It is loaded only when the engine does not
  already hold a state that begins with it. Send the same `reasoning_effort` and `tools` as for the snapshot, and the same
  first messages; otherwise 409 `session_mismatch` and nothing is generated. `usage.engine` has `session` and
  `session_load_ms`.
- A snapshot only fits the build that wrote it: same version, commit, GPU kernels, checkpoint and `--kv`.

### Prompt cache on the disk (`--prompt-cache-gb N`, off by default)
With a quota above 0, the server keeps conversation states in `<data>\prompt-cache\` and loads the longest one that a
request extends, when the engine itself holds less. This is also the recovery after a crash or a restart: send the
conversation again. **The files contain your conversations in clear text.** `DELETE /api/prompt-cache` deletes them
(also when the cache is off) and `GET /api/prompt-cache` lists them.

- Autosave: after an answer, when nobody waits, if the conversation has at least `--prompt-cache-min T` tokens
  (default 4096) and has grown by as many since its last saved state.
- `"save_prompt_state":true` in a chat request saves the state after the prompt, before the first token. Regenerating
  the answer then reads one token. Requests with `stop` do this on their own. `usage.engine.prompt_state` is `saved`,
  `exists`, `too_short` (fewer than T tokens) or `failed`.
- `usage.engine.prompt_cache` is `hit`, `miss` or `off`, with `prompt_cache_tokens` and, on a hit, `prompt_cache_load_ms`.
  `cache_hit_tokens` of `/v1/tokenize` tells beforehand.
- When the quota is reached, the least recently used states are deleted.

### Progress of a long ingestion
`"stream":true` with `"stream_options":{"include_progress":true}` adds comment lines to the stream while the prompt is
read, at most 2 per second plus the last one. Standard clients ignore them:
`: progress {"phase":"ingest","done":61440,"total":140213,"elapsed_ms":41000}`. `total` counts the prompt tokens that were
not cached; `done` is an estimate during a layer-major pass. `ingested_tokens` of `/v1/requests` now moves during the pass too.

### Decisions
- A saved state serves a request in two ways: its token ids are a prefix of the request's ids, or the request holds the
  saved messages, the saved answer and further messages (any number of turns). The second way is needed because the text
  of an answer does not always give its token ids back.
- The state in memory is now only continued when `tools` are the same as in the previous request.
- The sidecar has some members more than planned: `key` (the ids hash, extended by the image signatures when the prompt
  has images), `tools_json`, `last.hidden`. An image is recorded as hash, type and size, never its content.
- Builds are compared with the identity taken when the server became ready, because kernels compiled later change the
  kernel hash.
- Images are refused in the `messages` of `POST /api/sessions`. A conversation with images can be saved after its answer.
- Loading a snapshot checks the whole file first, so a damaged file leaves the current conversation in place. Loading a cache
  entry checks while it reads; a damaged entry is deleted and the prompt is read normally.
- A state saved in the middle of an answer (cut or stopped) is kept without its random state: `continue` then uses the
  rendered path.
- An autosave that has begun is finished before the next request starts (about a second per GB on a fast SSD).
- `index.json` entries also have `build`, `conv` and `n_msgs`.
## Metrics, request log, admin routes

### `GET /metrics`
Prometheus text format (`text/plain; version=0.0.4`). It also answers while the model loads. Nothing is sent anywhere: a
program on this machine has to ask.

- Counters, from the start of the server: `nc_requests_total{outcome="completed"|"cancelled"|"rejected_busy"|"errors"}` (chat
  requests), `nc_prompt_tokens_total` (cached ones included), `nc_cached_tokens_total`, `nc_generated_tokens_total`
  (reasoning included), `nc_reasoning_tokens_total`, `nc_prompt_cache_hits_total`, and for the experts
  `nc_expert_lookups_total`, `nc_vram_hits_total`, `nc_ram_hits_total`, `nc_ssd_loads_total`, `nc_ssd_bytes_read_total`.
- Gauges: `nc_busy`, `nc_queue_depth`, `nc_context_tokens` (the conversation the engine holds, not the limit),
  `nc_uptime_seconds` and `nc_info{version,commit,system_fingerprint} 1`.
- Other parts of the server add their own lines (GPU temperature and power, memory mode).
- The token counters move when a job ends; the expert counters move during an answer.

### Request log
`<data>\logs\requests.jsonl` gets one JSON line when a job ends. `--request-log FILE` moves it, `--request-log off` turns it off.

```json
{"ts":1766300000.123,"id":"chatcmpl-...","kind":"chat","outcome":"completed","status":200,"finish_reason":"stop",
 "prompt_tokens":54,"cached_tokens":0,"completion_tokens":500,"reasoning_tokens":420,"prompt_ms":1317.6,"generation_ms":9228.0,
 "tokens_per_second":54.07,"effort":"high","seed":101,"prompt_ids_hash":"...","output_ids_hash":"...","system_fingerprint":"nc-..."}
```

- **It holds no text**: only counts, times and hashes. `--log-content` adds `messages` (images as hash, type and size) and
  `content`. The file then holds your conversations in clear text, and the server says so when it starts.
- At 16 MB the file becomes `requests.jsonl.1`, the older ones move up. 5 files are kept in all.
- `kind` is `chat`, `session_save`, `session_load` or `vram`. `outcome` is as in `/metrics`. Refused requests are logged too, with
  the error `code`; requests refused because the model was still loading are not.
- `status` is the HTTP status that was sent, so a stream that failed later has 200 with a `code`. 499 means that the client
  had left. Values that are not known are null.
- The file is written by a thread of its own: a slow disk does not slow down an answer.

### `POST /api/admin/vram` (game mode)
`{"mode":"reduced","vram_gb":4}`, `{"mode":"freed"}` or `{"mode":"normal"}`. The change is a job: it waits for the running
answer, then the reply is `{"vram":{...}}` with the member of `/health`. 409 `vram_mode_failed` with the reason when the engine
cannot do it, 501 `not_implemented` when this build has no game mode.

### `POST /api/admin/shutdown`
`{}` answers 202 `{"stopping":true}`. The running answer is cancelled, the usage statistics are saved and the process ends with
exit code 0. Only a client on this machine may do it (403 otherwise), also with `--allow-remote`.

### When the GPU is lost
`/health` says `device_lost`, running and new requests fail with 503 `device_lost` (an error event on a stream that has started),
and after 2 s the process ends with exit code 3, so that a start script can start it again.

### Decisions
- Memory-mode changes that the engine asks for itself (automatic game mode) go to the front of the queue, replace an earlier
  one that has not started, and do not use up a place of `--queue`.
- The admin routes need a JSON body (`{}` at least) and refuse requests from another web site, so that a page in the browser
  cannot stop the server.
- If the default log file cannot be opened, the server starts without a log and prints a warning. With an explicit
  `--request-log` it is an error.
- The tokens of a job that was cancelled are counted as far as it got.
- Requests refused while loading count as `errors` in `/metrics`.
