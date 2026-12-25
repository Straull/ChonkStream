# Other chat programs with ChonkStream

ChonkStream answers in the format of OpenAI's chat completions, so a chat program that lets you type in a server address can use
it. This page has the settings for two of them, [Open WebUI](#open-webui) and [OpenCode](#opencode).

> **Settings from the documentation, not yet tested with the program.** They come from the official documentation of Open WebUI
> 0.14.3 and OpenCode 2.6.7, read on 24 December 2026. The requests that these versions build, as found in their public source, were
> replayed against the server's own test program. The programs themselves were not run.

## What every program needs

| Setting | Value |
|---|---|
| Address (base URL) | `http://127.0.0.1:8080/v1` |
| API key | none; if a field must not be empty, type anything. With `--api-key`, that key |
| Model name | `mistral-5-nano` |
| Context length | 262144, or your `--ctx` |
| Longest answer | leave it empty, or 32000. Thinking counts too: with a small limit the answer can be empty |
| Thinking sent back | yes, as `reasoning_content` |

Start ChonkStream first and wait until the page says that the model is ready. If you changed the port or the model name, change them
here too.

**Why the thinking must come back.** ChonkStream keeps the state of the conversation and reads only the new message. That works when
the program sends the earlier answers back as they were, thinking included. Without it every message costs a full read of the
conversation: the answers are correct, but long chats become slow.

**Side requests.** Many programs ask the model for a title, for tags or for follow-up questions after an answer. Since 1.5.0
such a request no longer costs the long chat: a conversation of at least 4,096 tokens
[waits on the disk](API.md#a-conversation-put-aside) meanwhile. The file is in clear text and is deleted after 15 minutes. If you go on
later than that, the conversation is read again once; `--put-aside-minutes 60` keeps it for an hour. A side request still takes time,
because the engine answers one request after the other. Switch off what you do not use.

## Open WebUI

[Open WebUI](https://docs.openwebui.com/) is a chat page with accounts, documents and web search. It uses port 8080 by default, as
ChonkStream does, so give it another one:

```powershell
open-webui serve --port 3000
```

1. Open **Settings > Connections** (admin section), press **+** and choose **OpenAI-Compatible (Chat Completions)**.
2. **URL**: `http://127.0.0.1:8080/v1`. **Auth**: *None*, or *Bearer* with your key.
3. Under **Advanced**, set **Provider** to **llama.cpp**. This is the setting that sends the thinking back
   ([how reasoning is sent back](https://docs.openwebui.com/features/models/reasoning-models#how-reasoning-is-sent-back)), and it makes
   the button *Continue Response* work. ChonkStream is not llama.cpp: the extra buttons for loading, unloading and downloading models
   give an error.
4. Press **Verify Connection**, then **Save**. The model `mistral-5-nano` appears in the list.

**Side requests** ([documentation](https://docs.openwebui.com/features/models/model-settings#system-model)): titles, tags and follow-up
questions are on by default. The switches are in **Settings > System Model**; as environment variables:

```powershell
$env:ENABLE_FOLLOW_UP_GENERATION = 'False'
$env:ENABLE_TAGS_GENERATION = 'False'
$env:ENABLE_TITLE_GENERATION = 'False'
```

To keep titles, open **System Model Parameters** and set *Reasoning Effort* to `low` and *max_tokens* to 4000. Without that a title
gets 1,000 tokens, and the thinking can use all of them.

Open WebUI saves these settings after the first start. Later, change them in its settings page.

### Open WebUI in Docker

From inside a container, your PC is called `host.docker.internal`. The URL is then `http://host.docker.internal:8080/v1`, and
ChonkStream must accept that name:

```powershell
.\start.ps1 -EngineArgs '--allow-host host.docker.internal'
```

**Know the risk.** Without this option, ChonkStream refuses every request whose address does not name this PC. With it, any program in
any container on this PC can use the model. If the container's traffic arrives as traffic of this PC, a container can also open the chat
page and read the token that protects your chats and tools ([what the token protects](SECURITY-MODEL.md#the-local-server)). So:

- use it only when you trust every container that runs on this PC;
- add `--api-key`: then a caller also needs the key;
- or run Open WebUI without Docker: then the option is not needed.

It has not been tested whether Docker Desktop reaches a server that listens on 127.0.0.1. Do not use `--host 0.0.0.0` to get around it:
that opens the server to your network, and needs [`--allow-remote` and a key](USAGE.md#use-the-engine-from-another-computer).

## OpenCode

[OpenCode](https://opencode.ai/docs/) is a coding agent for the terminal. Write this into `opencode.jsonc` in your project, or into
`~/.config/opencode/opencode.json` for all projects
([documentation](https://opencode.ai/docs/models#compatible)):

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "model": "chonkstream/mistral-5-nano",
  "providers": {
    "chonkstream": {
      "name": "ChonkStream",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": { "baseURL": "http://127.0.0.1:8080/v1" },
      "models": {
        "mistral-5-nano": {
          "name": "Mistral 5 Nano (local)",
          "capabilities": {
            "tools": true,
            "input": ["text", "image"],
            "output": ["text"],
            "reasoning": { "supported": true, "effort": ["low", "high", "max"] },
          },
          "limit": { "context": 262144, "output": 32000 },
          "compatibility": { "reasoningField": "reasoning_content" },
        },
      },
    },
  },
}
```

- With `--api-key`, add `"apiKey": "{env:NC_API_KEY}"` next to `baseURL` and set that variable. Do not write the key into the file.
- `effort` gives the variants `mistral-5-nano#low`, `#high` and `#max`.
- **Side requests**: OpenCode asks for a title at the start of a session. `"agents": { "title": { "disabled": true } }` removes the
  agent that does it.
- When the conversation gets near the context length, OpenCode replaces it by a summary. The next step then reads the new, shorter
  conversation from its beginning. That is expected.
- An agent sends its instructions and the list of its tools with every request. The first step reads all of it; the following steps
  read what is new.
- A subagent is another conversation. ChonkStream keeps one conversation aside, not several, so several agents at work at the same time
  read more.

## Another program

Use the table at the top. If an answer is refused, the message says which field is meant. Frequent cases:

| Message | What to do |
|---|---|
| `a system message is only allowed as the first message` | Put all instructions into the first system message, or send the later one as a user message. The chat format of the model has no place for it |
| `host_not_allowed` (403) | The address must be `127.0.0.1` or `localhost`, or a name given with `--allow-host` |
| `foreign_origin` (403) | The program runs in a browser page of another site. ChonkStream refuses that by design |
| `only response_format {"type":"text"} is supported` | Switch off JSON mode or structured output |
| `tool_choice "required" ... not supported` | Let the model decide (`auto`) |
| the answer is empty, `finish_reason` is `length` | The limit was used up by thinking: raise it, or leave it out |
| 503 `server_busy` | Too many requests wait. `--queue N` allows more |

These are accepted without a setting: user messages that follow each other, the effort names of other vendors, and requests without a
length limit. [API.md](API.md#a-chat-request) has the rules.
