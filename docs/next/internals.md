# Internals API and the Python package

What the engine chose while it wrote an answer, token by token: the experts of every block with their gate weights and
where they came from (VRAM, RAM, SSD), the positions that the sparse-attention blocks read, the final hidden state and
the highest logits. For research and teaching. It is off unless a request asks for it, it works only for programs on this
machine, and **the generated tokens are the same with or without it**.

The API is experimental: `version` in the header changes when the format changes.

## The request field `internals`

A field of `POST /v1/chat/completions`:

```json
"internals": {"experts": true, "attention": false, "hidden": false, "top_logits": 0, "output": "stream"}
```

| member | recorded for every generated token | bytes per token | cost per token |
|---|---|---|---|
| `experts` | 10 experts in each of the 28 MoE blocks: id, gate weight, tier | 1,992 (with the record's head) | 0.02 ms |
| `attention` | the 2,048 positions read by each of the 8 attention blocks; nothing while the context has at most 2,048 tokens, because then every position is read | 65,536 | 0.1 ms |
| `hidden` | the final hidden state, the input of the output head (3,072 floats) | 12,288 | with `top_logits` |
| `top_logits` | the N highest raw logits (0 to 100) | 8 N | 2.3 ms, together with `hidden` |

Costs were measured once on an RTX 5070 Ti with `--ram-gb 12`: a 500-token answer ran at 59 to 60 tokens/s without
recording, 59 with `experts` and 53 with everything (that context was too short for sparse attention). An answer of 82
tokens after 3,149 prompt tokens ran at 74 tokens/s without recording and 71 with `attention`. `top_logits` costs most,
because the whole row of 262,144 logits has to be read back and sorted.

- `output`: `"stream"` (the default when `stream` is true) or `"file"` (the default otherwise).
- At least one part must be asked for. An unknown member is an error (400).
- A client on another machine gets 403 `local_only`, also with `--allow-remote`.
- **A recording is conversation data**: it holds the ids of the generated tokens, reasoning included, also with
  `include_reasoning: false`.

### In the stream
After the first chunk come chunks with `"choices": []`: one with `"internals": {"header": {...}}`, then one for each
generated token, before its text:

```json
"internals": {"index": 0, "token_id": 1234, "record": "<base64>"}
```

If the client reads slowly, the generation waits once 32 MB are pending.

### In a file
The recording is written to `<data>\internals\<request id>.nci`. A cancelled answer leaves no file. These routes need the
header `X-NC-Token`, as every `/api/` route:

| route | what it does |
|---|---|
| `GET /api/internals` | the list: `id`, `bytes`, `header` of each file, `used_bytes`, `quota_bytes` |
| `GET /api/internals/<id>?offset=N&length=M` | the bytes, at most 16 MB per answer; `X-Total-Bytes` gives the size of the file |
| `DELETE /api/internals/<id>` | deletes it |

`nc serve --internals-gb N` limits the total size (default 2; 0 = no files, streaming still works). With no room left at the
start the request gets 507 `storage_quota`. When the room runs out during an answer, the answer goes on without recording.
Files are deleted automatically only when you set a retention rule for them (`context.md`). When the request also names its
conversation (`"conversation":"ID"`), "Forget this" of that chat deletes the recording. A request with `"incognito":true` can only
stream its recording: with `"output":"file"` it gets 400.

### The summary
The answer (when streaming, the chunk with the `finish_reason`) has a top-level member:
`"internals": {"output":"file","id":"chatcmpl-...","file_bytes":6558724,"records":82,"bytes":6558032,"truncated":false,"record_ms":180.5}`.
`truncated` tells that some tokens have no record. `record_ms` is the time spent on recording between the tokens.

## What a record describes
One generated token and the forward pass that **produced** it. That pass read the token before it: for the first generated
token, the last token of the prompt. The other tokens of the prompt are not recorded.

- `tier` is where the expert was when it was chosen. `ssd` means that the engine had to wait for a read. An expert that was
  predicted and arrived in time counts as `ram`. The tier depends on what ran before; the ids and weights do not.
- The gate weights are those of the routed sum, in the order of the routing keys. They are not sorted by weight, because the
  key also contains the router's bias.
- The attended positions are positions that were read, not reasons: every block picks a fixed number for every token.

The byte layout (little-endian, float32 with the exact bits) is in `src/server/internals.h`. A file is `NCINTRN1`, the length
of the header, the header (JSON), then the records.

## The Python package `chonkstream`

In `python/`: pure Python 3.9 or later, only the standard library, and numpy for arrays if it is installed. It is not
published anywhere. Use it from the folder (`set PYTHONPATH=<ChonkStream>\python`) or install it with
`pip install --no-build-isolation .\python` (this needs setuptools).

```python
from chonkstream import Client
client = Client()                                    # http://127.0.0.1:8080
answer = client.chat("Why is the sky blue?", internals=["experts"])
answer.internals.expert_ids                          # uint16 (tokens, 28, 10)
answer.internals.tier_shares()                       # {'vram': 0.74, 'ram': 0.23, 'ssd': 0.04, 'unknown': 0.0}
```

It covers chat, streaming, tool calls (`run_tools` runs your Python functions), tokenize, snapshots and recordings.
`python/README.md` describes it, `python/examples` has four small programs, and
`python -m unittest discover -s tests` (in `python/`) tests it against a mock server.

## Decisions
- The field is part of the normal chat request, so it combines with tools, snapshots, images and `continue`.
- The records are binary: as JSON text, attention would take several hundred kilobytes per token.
- Per-block norms and the agreement of the MTP head are not recorded: the first needs more GPU kernels, and `nc serve` does
  not run the second.
- The chat page has no view of the recordings.
