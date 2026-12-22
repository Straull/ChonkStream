"""Two turns of a conversation, the second one streamed.   python examples/chat.py [http://127.0.0.1:8080]"""
import sys

from chonkstream import Client

client = Client(*sys.argv[1:2])
messages = [{"role": "user", "content": "In one sentence: what is a mixture-of-experts model?"}]
answer = client.chat(messages, max_tokens=600)
print(answer.text)

messages += [answer.message, {"role": "user", "content": "Now explain it to a ten-year-old."}]
with client.stream(messages, max_tokens=600) as stream:
    for event in stream:
        if event.type == "content":
            print(event.text, end="", flush=True)
print("\n%d prompt tokens, of which %d were still in the engine" %
      (stream.answer.usage["prompt_tokens"], stream.answer.usage["prompt_tokens_details"]["cached_tokens"]))
