# nc serve and the API: what is new in 1.2 (api lane)

This file lists the server and API features added for 1.2. A later step folds it into the main documents.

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
- Every `/v1/*` route, `/api/sessions*` and `/api/admin/*` answer 503 with code `model_loading` and `Retry-After: 2`.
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
 "context_length":262144,"version":{...},"features":{"tokenize":true,"sessions":false},"engine":{...}}
```

`status` is `ok`, `loading`, `error` or `device_lost`. The features of the other parts of the server (tools, mcp,
gpu status, ...) and their `/health` members are added after `tokenize` and `sessions` when those parts are present.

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
  compute again (0 when it would start from scratch). `cache_hit_tokens` is 0 (there is no prompt cache yet).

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
