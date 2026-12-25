# chonkstream

A Python client for a local ChonkStream server (`nc serve`): chat, streaming, tool calls, tokens, snapshots, and what happened
inside the engine as arrays. Pure Python (3.9 or later), standard library only; numpy is used if it is installed. It talks to
the address you give and to nothing else.

Start the server, then, in this folder:

```
python -c "from chonkstream import Client; print(Client().chat('Hello!').text)"
```

To use it from anywhere, add this folder to `PYTHONPATH`, or run `pip install --no-build-isolation .` (needs setuptools).

## Chat

```python
from chonkstream import Client
client = Client("http://127.0.0.1:8080")

answer = client.chat("Name three rivers.", max_tokens=500, seed=1)
answer.text, answer.reasoning, answer.finish_reason, answer.usage

messages = [{"role": "user", "content": "Name three rivers."}, answer.message,
            {"role": "user", "content": "And three lakes."}]
with client.stream(messages) as stream:            # leaving the block early stops the generation
    for event in stream:
        if event.type == "content":
            print(event.text, end="", flush=True)
stream.answer                                      # the complete answer
```

Every field of the server's API can be given as a keyword: `temperature`, `stop`, `reasoning_effort`, `max_reasoning_tokens`, ...
Errors of the server are raised as `ChonkStreamError` with `status` and `code`; so is a connection that ends in the middle of an answer
(`status` is then 0). Without `max_tokens` an answer ends after 32,768 tokens at the latest, reasoning included.

## Tools

```python
def add(a: int, b: int) -> int:
    """Adds two numbers."""
    return a + b

answer, messages = client.run_tools("What is 1234 + 4321?", [add], approve=lambda call: input(f"{call.name} {call.arguments}? ") == "y")
```

The functions run in your program with your rights, and the model decides when. What a tool reads (a web page, a file from
somebody else) can influence the calls after it. Give only functions whose worst use you accept, or ask in `approve`.
`client.chat(..., tools=[add])` returns the calls in `answer.tool_calls` and runs nothing.

A result that is not a text is sent as JSON, a date and the like as its `str()`. To tell the model about a mistake, raise
`chonkstream.ToolError("...")`.

When `run_tools` fails (an error of the server, too many rounds, an exception of your function), the conversation so far is
in the exception, so that nothing has to be run twice:

```python
try:
    answer, messages = client.run_tools(question, [add])
except Exception as e:
    messages = e.messages            # give it to run_tools again to go on
    print(e)
```

## Snapshots

Snapshots and recording files need the token that the server writes to its data folder:

```python
client = Client(data_dir=r"C:\ChonkStream\data")   # or the environment variable CHONKSTREAM_DATA
document = [{"role": "system", "content": open("book.txt", encoding="utf-8").read()}]
client.save_session("book", messages=document)
client.chat(document + [{"role": "user", "content": "Who is the narrator?"}], session="book")
```

## Internals

```python
answer = client.chat("Why is the sky blue?", internals=["experts", "attention", "hidden", "top_logits"])
r = answer.internals                # a Recording: one record per generated token
r.expert_ids                        # uint16  (tokens, MoE blocks, experts per block)
r.expert_weights                    # float32, the gate weights
r.tiers                             # uint8, 0 VRAM, 1 RAM, 2 SSD
r.hidden, r.top_ids, r.top_logits   # (tokens, dim), (tokens, n), (tokens, n)
r[5].attended                       # (attention blocks, 2048) positions; None while every position is read (r[5].dense)
r.header["moe_blocks"]              # the block numbers
r.expert_counts().most_common(5)    # no numpy needed
r.save("sky.nci")                   # read it again with chonkstream.Recording.open("sky.nci")
```

The tokens are the same as without `internals`. With attention a token takes about 65 KB. For long answers let the server write
a file: `internals={"attention": True, "output": "file"}`, then `client.download_internals(answer.id, "a.nci")`.
Without numpy, `r[i].expert_ids` and the others are memoryviews with the same shape (`.tolist()`).
[docs/API.md](../docs/API.md#internals) explains what is recorded and what it costs.

Examples: `examples/chat.py`, `tools.py`, `experts.py`, `attention.py`. Tests: `python -m unittest discover -s tests`.
