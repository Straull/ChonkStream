# Recorded runs and jobs

Two features of `nc serve`, both behind the **Runs** button of the chat page:

- the **flight recorder** keeps every run of the model with tools, so that it can be replayed token by token or continued
  differently from any step;
- **jobs** are tasks and batches that run without the page, survive a restart, and wait for you when they need a permission.

Nothing leaves the computer. Requests without tools and incognito requests are not recorded, and their tokens are what they were.

## The flight recorder

On by default. Every chat request that offers tools, and every step of a job, is added to a file `<data>\runs\run_<id>.jsonl`:
the messages, the tool list, the sampling options, the seed and the random state, the prompt and output token ids, how the
prompt was fed, the tool calls, the questions and your answers, the exact results, and the build and model.

**The files are clear text** and hold what the tools read. `--record off` records nothing; `--record-gb N` limits the space
(default 2 GB, the oldest runs go first). The page deletes one run or all of them. "Forget this" of a chat deletes its runs, and offers
the jobs forked from them; retention rules exist for both (see `context.md`).

A conversation is one run. When you edit an earlier message or regenerate an answer, the new branch is a run of its own that
names its parent.

### Replay
**Replay** generates every step again from the recorded prompt and compares the tokens. No tool is called: the recorded
results are part of the prompts. The result is "identical", or the first token that differs, with the text around it.

- The state is rebuilt the way it was built. Token steps and ingestion passes round differently, so the recorder notes which
  part of a prompt went which way, and the replay does the same.
- A replay on another build, model or `--kv` mode is allowed, and the page says that different tokens are possible.
- Not replayed, with the reason shown: an answer that was stopped, a prompt with images (their contents are not kept), an
  answer continued with penalty counts from an earlier request, a state from a snapshot of an older build.

### Fork
**Fork here** takes a step, lets you change one message or tool result, and goes on from there as a job. The seeds are the
recorded ones, so the edit is the only difference. When the model makes a call that was recorded, with the same arguments, it
gets the recorded result. Any other call waits for you.

## Jobs

**New job** takes a task, or one task per line (a batch). The model settings are those of the page at that moment; an answer
may have at least 4,096 tokens.

### What a job may do while you are away
Only what you allow for that job:

| tool | in advance |
|---|---|
| calculator | always |
| `fs_list`, `fs_read`, `fs_search`, `retrieval_search` | yes, per tool |
| `fs_write` | below one folder you name; new files only (the API can also allow overwriting) |
| `web_fetch` | one site you name |
| `web_search` | through SearXNG only |
| PowerShell, Python, MCP tools | never: they always wait for you |

- "Always allow" of the tool settings does not count for jobs.
- **An allowed site waits for you as soon as the job has read anything private** (a file, a program output): a page that
  tells the model to send your files somewhere gets no request out. An address that looks as if it carried private data waits too.
- Everything else waits. The question stays as long as needed, also over a restart, and other jobs go on meanwhile. Your yes
  counts for that exact call. **Allow for this job** is offered for tools that only read.
- Tool results are outside text in a job as in a chat: they are marked for the model, and the question shows the passages that
  look like instructions.

### When it works
- Hours (`22:00-07:00`, local time). A step that has begun is finished after the hours.
- Only after N minutes without keyboard and mouse. A step stops when you come back and is done again later.
- Not while a full-screen program or the game mode is on (on by default).
- Your chats go first. A job starts 15 seconds after your last answer at the earliest, and a request of yours stops the step in
  progress. That step is done again with the same seed, so it gives the same tokens. Your conversation is put aside on the disk
  meanwhile and is not read again.
- The PC does not go to sleep during a step. A job cannot wake it up.

### Limits and restarts
- Steps (answers of the model, default 30) and minutes of work. A job at a limit stops; **Go on** gives it more.
- The state of the engine is saved after each step that ends with tool calls (about 32 MB plus 5.2 KB per token, deleted at the
  end). After a restart the job goes on from there. If the state no longer fits (a new build), the conversation is read again and
  the job says so.
- When the server dies during a call that may change something (a write, a program, a page, an MCP tool), the job asks before it
  runs that call again. If the server ends three times during the same step, the job pauses.

## API

All routes need the `X-NC-Token` (see `security.md`).

| route | what it does |
|---|---|
| `GET /api/runs`, `DELETE /api/runs` | the recorded runs, newest first; deletes all |
| `GET /api/runs/{id}`, `DELETE` | the steps, each with what was new in it; deletes the run |
| `GET /api/runs/{id}/steps/{n}` | one step with all its messages |
| `POST /api/runs/{id}/fork` | `{"step":2,"edits":[{"index":2,"content":"..."}],"seed"?,"title"?,"allow"?,"window"?,"limits"?,"serve"?:true}` -> 201, a job |
| `POST /api/replay` | `{"run":"run_..","from"?:1,"to"?:4}` -> 202; one at a time. `GET` shows its progress and result, `DELETE` stops it |
| `GET /api/jobs`, `POST /api/jobs` | the jobs; a new one or a batch -> 201 `{"data":[..]}` |
| `GET /api/jobs/{id}`, `DELETE` | one job with its messages and its open `question`; removes it |
| `POST /api/jobs/{id}/pause`, `/cancel`, `/resume` | `resume` takes `{"steps"?,"minutes"?}`, the new limits |
| `POST /api/jobs/{id}/decide` | `{"call_id","card","decision":"allow_once"|"allow_job"|"deny"}`, with `call_id` and `card` of the question |

```json
{"title":"Weekly notes","prompt":"...","system":"...","tools":["fs_write"],
 "allow":[{"tool":"fs_read"},{"tool":"fs_write","path":"notes/out","overwrite":false},{"tool":"web_fetch","host":"example.org"}],
 "window":{"hours":"22:00-07:00","idle_minutes":10,"not_in_game":true},"limits":{"steps":30,"minutes":120},
 "reasoning_effort":"high","temperature":0.7,"max_tokens":4096,"seed":1}
```

- `"prompts":["..",".."]` instead of `prompt` makes one job each. `messages` starts from a conversation (texts only).
- States: `queued`, `running`, `waiting`, `paused`, `stopped` (a limit), `done`, `failed`, `cancelled`; `reason` and `blocked` say why.
- `replay` and `job` are kinds in `/v1/requests`. `/health` has `jobs: {queued, running, waiting, replay}` and the features `runs` and
  `recorder`. The audit log has the decision `job_grant`.

## For integrators

- `src/runs/recorder.*` (files), `src/runs/jobs.*` and `routes.inc` (jobs, replay, forks). `cmd_serve` calls `runs::open` before the
  server starts, `runs::start` when the model is ready, `runs::stop` at the end.
- `ApiServer::local_chat()` runs a request of the server itself. It starts only when nobody else has work and gives way to clients.
- `ApiOptions::on_step` gets every request with tools, with its `RunTrace` (ids, feeding, random state). `ChatRequest::forced`
  replays one. Session files now also hold how their state was fed (`feed` in the extra data; older files still load).
- `tools::tool_call(..., JobCall*)` is the only way a job calls a tool.
- Test: `build\t_runs.exe [SCRATCH]` (no model, no GPU, no network).
