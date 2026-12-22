"""chonkstream - a client for a local ChonkStream server (``nc serve``).

Standard library only; numpy is used for arrays when it is installed.

    from chonkstream import Client

    client = Client()                                     # http://127.0.0.1:8080
    print(client.chat("Say hello in French.").text)

    for event in client.stream("Count to five."):
        if event.type == "content":
            print(event.text, end="", flush=True)

    answer = client.chat("Why is the sky blue?", internals=["experts"])
    print(answer.internals.expert_ids.shape)              # (tokens, MoE blocks, experts per block)

Nothing is sent anywhere except to the server address you give.
"""
from .client import (Answer, ChatStream, ChonkStreamError, Client, Event, ToolCall, ToolError,
                     tool_schema)
from .internals import Recording, TokenRecord

__all__ = ["Answer", "ChatStream", "ChonkStreamError", "Client", "Event", "Recording", "TokenRecord",
           "ToolCall", "ToolError", "tool_schema"]
__version__ = "1.2.0.dev0"
