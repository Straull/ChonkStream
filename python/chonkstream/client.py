"""The client: see :class:`Client`."""
from __future__ import annotations

import base64
import http.client
import inspect
import json
import os
import typing
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator, Optional, Sequence, Union
from urllib.parse import quote, urlsplit

from .internals import Recording, TokenRecord

__all__ = ["Answer", "ChatStream", "ChonkStreamError", "Client", "Event", "ToolCall", "ToolError", "tool_schema"]

Messages = Union[str, Sequence[dict]]
_PART = 8 << 20                          # recordings are downloaded in parts of 8 MB


class ChonkStreamError(Exception):
    """An error answer of the server. ``status`` is the HTTP status (0: no usable answer), ``code`` and ``param`` are those
    of the server's error object (or None). ``messages`` is the conversation so far when :meth:`Client.run_tools` failed,
    otherwise None."""

    def __init__(self, message: str, status: int = 0, code: Optional[str] = None, param: Optional[str] = None):
        super().__init__(message)
        self.status, self.code, self.param = status, code, param
        self.messages: Optional[list] = None

    def __str__(self) -> str:
        s = super().__str__()
        return "%s (%s%s)" % (s, self.status, ", %s" % self.code if self.code else "") if self.status else s


def _read(read: Callable) -> bytes:
    """What ``read()`` returns; an error of the connection as a ChonkStreamError (a stopped server, a time limit)."""
    try:
        return read()
    except (OSError, http.client.HTTPException) as e:
        raise ChonkStreamError("the connection ended before the end of the answer: %s" % (e or type(e).__name__)) from e


class ToolError(Exception):
    """Raise it in a tool function to give the model an error message instead of a result."""


@dataclass
class ToolCall:
    """A function call asked by the model. ``arguments`` is the text the model wrote: it may not be valid JSON."""
    id: str
    name: str
    arguments: str = ""

    def parsed(self) -> dict:
        """The arguments as a dict; ValueError when they are not a JSON object."""
        v = json.loads(self.arguments or "{}")
        if not isinstance(v, dict):
            raise ValueError("the arguments are not a JSON object")
        return v


@dataclass
class Event:
    """One event of a stream.

    ``type`` is one of

    - ``"content"``, ``"reasoning"``: ``text`` is the new piece
    - ``"tool_call"``: ``tool_call`` is complete
    - ``"internals"``: ``record`` is a :class:`~chonkstream.TokenRecord`; it comes before the text of its token
    - ``"progress"``: ``data`` tells how much of the prompt was read
    - ``"done"``: the end; ``data`` is the server's chunk with the ``finish_reason``
    """
    type: str
    text: str = ""
    tool_call: Optional[ToolCall] = None
    record: Optional[TokenRecord] = None
    data: Optional[dict] = None


@dataclass
class Answer:
    """A complete answer. ``raw`` is the server's JSON (for a stream: the chunk that had the ``finish_reason``)."""
    id: str = ""
    text: str = ""
    reasoning: str = ""
    tool_calls: list = field(default_factory=list)
    finish_reason: Optional[str] = None
    usage: dict = field(default_factory=dict)
    recipe: dict = field(default_factory=dict)
    internals: Optional[Recording] = None
    raw: dict = field(default_factory=dict)

    @property
    def message(self) -> dict:
        """The assistant message to append to the conversation. It carries the reasoning, so that the server can go on from
        the state it holds instead of reading the conversation again."""
        m: dict = {"role": "assistant", "content": self.text}
        if self.reasoning:
            m["reasoning_content"] = self.reasoning
        if self.tool_calls:
            m["content"] = self.text or None
            m["tool_calls"] = [{"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                               for c in self.tool_calls]
        return m

    def __str__(self) -> str:
        return self.text


# ---------------------------------------------------------------------------------------------------------------- tools
_JSON_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array", dict: "object"}
_CHECKS = {"string": lambda v: isinstance(v, str), "boolean": lambda v: isinstance(v, bool),
           "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
           "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
           "array": lambda v: isinstance(v, list), "object": lambda v: isinstance(v, dict)}


def tool_schema(fn: Callable) -> dict:
    """The tool definition of a Python function: its name, its docstring as the description, and a JSON schema from its
    annotations (str, int, float, bool, list, dict, Optional and typing.Literal; str when there is none). Parameters without
    a default value are required."""
    hints = typing.get_type_hints(fn)
    props: dict = {}
    required = []
    for p in inspect.signature(fn).parameters.values():
        if p.kind not in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY):
            raise TypeError("%s: a tool cannot have *args, **kwargs or positional-only parameters" % fn.__name__)
        t = hints.get(p.name, str)
        if type(None) in typing.get_args(t):                      # Optional[X]
            rest = [a for a in typing.get_args(t) if a is not type(None)]
            t = rest[0] if len(rest) == 1 else str
        if typing.get_origin(t) is typing.Literal:
            values = list(typing.get_args(t))
            props[p.name] = {"type": _JSON_TYPES.get(type(values[0]), "string"), "enum": values}
        else:
            props[p.name] = {"type": _JSON_TYPES.get(typing.get_origin(t) or t, "string")}
        if p.default is p.empty:
            required.append(p.name)
    return {"type": "function", "function": {
        "name": fn.__name__, "description": inspect.getdoc(fn) or "",
        "parameters": {"type": "object", "properties": props, "required": required}}}


def _check_args(schema: dict, args: dict) -> None:
    """The model's arguments against a schema of tool_schema(): known names, required ones, basic types."""
    p = schema["function"]["parameters"]
    for k in p["required"]:
        if k not in args:
            raise ValueError("missing argument '%s'" % k)
    for k, v in args.items():
        d = p["properties"].get(k)
        if d is None:
            raise ValueError("unknown argument '%s'" % k)
        if v is None and k not in p["required"]:
            continue
        if not _CHECKS[d["type"]](v):
            raise ValueError("argument '%s' must be of type %s" % (k, d["type"]))
        if "enum" in d and v not in d["enum"]:
            raise ValueError("argument '%s' must be one of %s" % (k, d["enum"]))


# ---------------------------------------------------------------------------------------------------------------- stream
class ChatStream:
    """The events of a streamed answer. Iterate over it; ``answer`` grows with the events and is the complete
    :class:`Answer` at the end. Leaving a ``with`` block or calling :meth:`close` before the end stops the generation."""

    def __init__(self, conn: http.client.HTTPConnection, resp: http.client.HTTPResponse):
        self._conn, self._resp = conn, resp
        self.answer = Answer(id=resp.getheader("X-Request-Id") or "")
        self._it = self._events()

    def __iter__(self) -> Iterator[Event]:
        return self._it

    def __next__(self) -> Event:
        return next(self._it)

    def __enter__(self) -> "ChatStream":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def close(self) -> None:
        """Ends the connection. The server stops an answer that is not complete."""
        self._resp.close()
        self._conn.close()

    def result(self) -> Answer:
        """Reads what is left and returns the complete answer."""
        for _ in self._it:
            pass
        return self.answer

    def _events(self) -> Iterator[Event]:
        a = self.answer
        call: Optional[ToolCall] = None
        try:
            while True:
                line = _read(self._resp.readline)
                if not line:
                    raise ChonkStreamError("the connection ended before the end of the answer")
                line = line.rstrip(b"\r\n")
                if line.startswith(b": progress "):
                    yield Event("progress", data=json.loads(line[11:]))
                if not line.startswith(b"data: "):
                    continue
                if line == b"data: [DONE]":
                    break
                j = json.loads(line[6:])
                if "error" in j:
                    e = j["error"]
                    raise ChonkStreamError(e.get("message", "error"), self._resp.status, e.get("code"), e.get("param"))
                a.id = j.get("id") or a.id
                a.usage = j.get("usage") or a.usage
                a.recipe = j.get("recipe") or a.recipe
                inn = j.get("internals") or {}
                if "header" in inn:
                    a.internals = Recording(inn["header"])
                elif a.internals is not None and "record" in inn:
                    yield Event("internals", record=a.internals._append(base64.b64decode(inn["record"])))
                elif a.internals is not None and inn:
                    a.internals.summary = inn
                for ch in j.get("choices", []):
                    d = ch.get("delta") or {}
                    pieces = d.get("tool_calls") or []
                    if call and (d.get("content") or d.get("reasoning_content") or ch.get("finish_reason") or any("id" in t for t in pieces)):
                        yield Event("tool_call", tool_call=call)
                        call = None
                    if d.get("reasoning_content"):
                        a.reasoning += d["reasoning_content"]
                        yield Event("reasoning", d["reasoning_content"])
                    if d.get("content"):
                        a.text += d["content"]
                        yield Event("content", d["content"])
                    for t in pieces:
                        f = t.get("function", {})
                        if "id" in t:
                            call = ToolCall(t["id"], f.get("name", ""), f.get("arguments", ""))
                            a.tool_calls.append(call)
                        elif call:
                            call.arguments += f.get("arguments", "")
                    if ch.get("finish_reason"):
                        a.finish_reason = ch["finish_reason"]
                        a.raw = j
            yield Event("done", data=a.raw)
        finally:
            self.close()


# ---------------------------------------------------------------------------------------------------------------- client
class Client:
    """A client for a running ``nc serve``.

    base_url
        address of the server (plain http)
    data_dir
        the server's data folder (``--data-dir``; by default ``data`` in the ChonkStream folder), or the environment variable
        CHONKSTREAM_DATA. Needed for snapshots and recording files: their routes want the token that the server writes to
        ``run\\server-<port>.json`` there. It is read when it is needed, and again when the server was started again.
    token
        that token itself, instead of data_dir
    api_key
        the key of a server started with ``--api-key`` (default: the environment variable NC_API_KEY)
    timeout, answer_timeout
        seconds without a byte from the server before a short request, or an answer, fails (default 30 and no limit)

    The client connects to base_url directly: proxies from the environment are not used and redirects are not followed. The
    token of data_dir is only sent to this machine.
    """

    def __init__(self, base_url: str = "http://127.0.0.1:8080", *, data_dir: Optional[str] = None, token: Optional[str] = None,
                 api_key: Optional[str] = None, timeout: float = 30.0, answer_timeout: Optional[float] = None):
        u = urlsplit(base_url)
        if u.scheme != "http" or not u.hostname or u.username or u.query or u.path.rstrip("/") not in ("", "/v1"):
            raise ValueError("base_url must look like http://127.0.0.1:8080")
        self.host, self.port = u.hostname, u.port or 80
        self.timeout, self.answer_timeout = timeout, answer_timeout
        self._data_dir = data_dir or os.environ.get("CHONKSTREAM_DATA")
        self._token, self._token_given = token, token is not None
        self._api_key = api_key if api_key is not None else os.environ.get("NC_API_KEY")

    # ------------------------------------------------------------------ transport
    def _get_token(self) -> str:
        if self._token:
            return self._token
        if not self._data_dir:
            raise ChonkStreamError("this call needs the server's token: give data_dir (the server's data folder) or token")
        if not (self.host in ("localhost", "::1") or self.host.startswith("127.")):
            raise ChonkStreamError("the token file is for a server on this machine, not for %s: give token" % self.host)
        path = os.path.join(self._data_dir, "run", "server-%d.json" % self.port)
        try:
            with open(path, encoding="utf-8") as f:
                self._token = str(json.load(f)["token"])
        except (OSError, ValueError, KeyError) as e:
            raise ChonkStreamError("no token in %s: is the server running with this data folder?" % path) from e
        return self._token

    def _open(self, method: str, path: str, body: Any = None, timeout: Optional[float] = None) -> tuple:
        retry = not self._token_given
        while True:
            conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
            headers = {"Connection": "close"}
            data = None
            if body is not None:
                data = json.dumps(body, ensure_ascii=False).encode("utf-8")
                headers["Content-Type"] = "application/json"
            if self._api_key:
                headers["Authorization"] = "Bearer " + self._api_key
            if path.startswith("/api/"):
                headers["X-NC-Token"] = self._get_token()
            try:
                conn.request(method, path, data, headers)
                resp = conn.getresponse()
                if 200 <= resp.status < 300:
                    return conn, resp
                text = resp.read()
            except (OSError, http.client.HTTPException) as e:
                conn.close()
                raise ChonkStreamError("no answer from http://%s:%d: %s" % (self.host, self.port, e)) from e
            conn.close()
            try:
                err = json.loads(text)["error"]
            except (ValueError, KeyError, TypeError):
                err = {}
            if err.get("code") == "invalid_token" and retry:
                self._token, retry = None, False         # the server was started again: it has a new token
                continue
            raise ChonkStreamError(err.get("message") or "HTTP status %d" % resp.status, resp.status, err.get("code"), err.get("param"))

    def _json(self, method: str, path: str, body: Any = None, *, answer: bool = False) -> dict:
        conn, resp = self._open(method, path, body, self.answer_timeout if answer else self.timeout)
        try:
            return json.loads(_read(resp.read))
        finally:
            conn.close()

    # ------------------------------------------------------------------ chat
    @staticmethod
    def _body(messages: Messages, tools: Optional[Iterable], internals: Any, options: dict) -> dict:
        body = dict(options)
        body["messages"] = [{"role": "user", "content": messages}] if isinstance(messages, str) else list(messages)
        if tools is not None:
            body["tools"] = [t if isinstance(t, dict) else tool_schema(t) for t in tools]
        if internals:
            if internals is True:
                internals = ["experts"]
            if isinstance(internals, str):
                internals = [internals]
            if not isinstance(internals, dict):
                internals = {k: 20 if k == "top_logits" else True for k in internals}
            body["internals"] = internals
        return body

    def stream(self, messages: Messages, *, tools: Optional[Iterable] = None, internals: Any = None, progress: bool = False,
               **options: Any) -> ChatStream:
        """Starts an answer and returns its events (:class:`ChatStream`). Arguments as for :meth:`chat`; ``progress=True``
        adds events while a long prompt is read."""
        so = dict(options.pop("stream_options", None) or {}, include_usage=True)
        if progress:
            so["include_progress"] = True
        body = self._body(messages, tools, internals, options)
        body.update(stream=True, stream_options=so)
        return ChatStream(*self._open("POST", "/v1/chat/completions", body, self.answer_timeout))

    def chat(self, messages: Messages, *, tools: Optional[Iterable] = None, internals: Any = None, **options: Any) -> Answer:
        """A complete answer.

        messages
            a text (one user message) or the list of messages (``{"role": ..., "content": ...}``)
        tools
            Python functions (see :func:`tool_schema`) or OpenAI tool definitions. The calls the model asks for are in
            ``answer.tool_calls``; nothing is run (see :meth:`run_tools`)
        internals
            what to record about each generated token: True (the experts), a list of ``"experts"``, ``"attention"``,
            ``"hidden"`` and ``"top_logits"``, or the server's object, for example ``{"experts": True, "top_logits": 50}``.
            The result is ``answer.internals`` (a :class:`~chonkstream.Recording`); with ``"output": "file"`` it stays on the
            server, see :meth:`download_internals`. The generated tokens are the same with or without it
        options
            any other field of the request: ``max_tokens``, ``temperature``, ``seed``, ``reasoning_effort`` ("low", "high",
            "max"), ``stop``, ``session``, ...
        """
        if internals and not (isinstance(internals, dict) and internals.get("output") == "file"):
            return self.stream(messages, tools=tools, internals=internals, **options).result()
        j = self._json("POST", "/v1/chat/completions", self._body(messages, tools, internals, options), answer=True)
        ch = j["choices"][0]
        m = ch["message"]
        calls = [ToolCall(t["id"], t["function"]["name"], t["function"]["arguments"]) for t in m.get("tool_calls") or []]
        return Answer(id=j["id"], text=m.get("content") or "", reasoning=m.get("reasoning_content") or "", tool_calls=calls,
                      finish_reason=ch.get("finish_reason"), usage=j.get("usage") or {}, recipe=j.get("recipe") or {}, raw=j)

    def run_tools(self, messages: Messages, tools: Sequence[Callable], *, approve: Optional[Callable[[ToolCall], bool]] = None,
                  max_rounds: int = 8, max_result_chars: int = 20000, **options: Any) -> tuple:
        """Chats and runs the Python functions the model calls, until it answers without a call.

        Returns ``(answer, messages)``; append to ``messages`` to go on. The arguments are checked against the function's
        signature. ``approve(call)`` is asked before each call; when it returns False the model is told that the user refused.

        When it fails (the server's error, no final answer after ``max_rounds``, an exception of a tool), the exception has the
        conversation so far in ``messages``: every call in it has a result, so it can be given to ``run_tools`` again. The
        results of tools that already ran are not lost. The list given as ``messages`` is never changed. A ToolError of a
        function is told to the model instead. What a function returns is sent as text: a str as it is, anything else as JSON
        (what JSON does not know, like a date, as its str()).

        A call cut by ``max_tokens`` is not run: the answer comes back with ``finish_reason`` "length", and in ``messages`` such
        a call has an error as its result, so that a question can be appended.

        **The functions run in this process with your rights, and the model decides when.** Text that a tool brings in (a web
        page, a file from someone else) can influence the later calls. Give only functions whose worst use you accept, or ask
        the user in ``approve``."""
        table = {f.__name__: (f, tool_schema(f)) for f in tools}
        msgs = [{"role": "user", "content": messages}] if isinstance(messages, str) else list(messages)
        start = len(msgs)
        try:
            return self._tool_rounds(msgs, table, approve, max_rounds, max_result_chars, options)
        except BaseException as e:                       # also Ctrl+C
            new = msgs[start:]
            answered = {m["tool_call_id"] for m in new if m["role"] == "tool"}
            msgs += [{"role": "tool", "tool_call_id": c["id"], "content": "Error: the call was interrupted"}
                     for m in new for c in m.get("tool_calls", ()) if c["id"] not in answered]
            try:
                e.messages = msgs
            except AttributeError:                       # an exception class with __slots__
                pass
            raise

    @staticmethod
    def _result_text(out: Any) -> str:
        if isinstance(out, str):
            return out
        try:
            return json.dumps(out, ensure_ascii=False, default=str)
        except (TypeError, ValueError):                              # the function has done its work: never an error for the model
            return str(out)

    def _tool_rounds(self, msgs: list, table: dict, approve: Optional[Callable], max_rounds: int, max_result_chars: int, options: dict) -> tuple:
        for _ in range(max_rounds):
            a = self.chat(msgs, tools=[s for _f, s in table.values()], **options)
            msgs.append(a.message)
            if not a.tool_calls:
                return a, msgs
            if a.finish_reason != "tool_calls":                      # cut: no call is left without a result
                msgs += [{"role": "tool", "tool_call_id": c.id, "content": "Error: the answer was cut (max_tokens), this call was not run"}
                         for c in a.tool_calls]
                return a, msgs
            for c in a.tool_calls:
                try:
                    if c.name not in table:
                        raise ToolError("there is no tool named " + c.name)
                    fn, schema = table[c.name]
                    try:
                        args = c.parsed()
                        _check_args(schema, args)
                    except (ValueError, TypeError) as e:
                        raise ToolError(str(e)) from e
                    if approve is not None and not approve(c):
                        raise ToolError("the user refused this call")
                    text = self._result_text(fn(**args))             # any other exception of the function goes to the caller
                except ToolError as e:
                    text = "Error: %s" % e
                if len(text) > max_result_chars:
                    text = text[:max_result_chars] + "\n[cut: %d characters in all]" % len(text)
                msgs.append({"role": "tool", "tool_call_id": c.id, "content": text})
        raise ChonkStreamError("no final answer after %d rounds of tool calls" % max_rounds)

    # ------------------------------------------------------------------ tokens
    def tokenize(self, text: str) -> list:
        """The token ids of a plain text (no special tokens)."""
        return self._json("POST", "/v1/tokenize", {"text": text, "return_ids": True})["ids"]

    def count_tokens(self, messages: Messages, *, tools: Optional[Iterable] = None, return_ids: bool = False, **options: Any) -> dict:
        """The size of a conversation as the model reads it: ``count``, ``context_length``, ``reusable_tokens``,
        ``breakdown`` and, with return_ids, ``ids``."""
        return self._json("POST", "/v1/tokenize", dict(self._body(messages, tools, None, options), return_ids=return_ids))

    def detokenize(self, ids: Iterable, *, keep_special: bool = False) -> str:
        """The text of token ids."""
        return self._json("POST", "/v1/detokenize", {"ids": [int(i) for i in ids], "keep_special": keep_special})["text"]

    # ------------------------------------------------------------------ server
    def health(self) -> dict:
        """State, version, features and engine statistics of the server."""
        return self._json("GET", "/health")

    def requests(self) -> list:
        """The running request and the waiting ones."""
        return self._json("GET", "/v1/requests")["data"]

    def cancel(self, request_id: str) -> None:
        """Stops a running or waiting request (``answer.id``, or an id of :meth:`requests`)."""
        self._json("POST", "/v1/requests/%s/cancel" % quote(request_id, safe=""), {})

    # ------------------------------------------------------------------ snapshots (need the token)
    def sessions(self) -> dict:
        """The saved conversation states: ``data`` (the list), ``used_bytes``, ``quota_bytes``."""
        return self._json("GET", "/api/sessions")

    def session(self, name: str) -> dict:
        """One snapshot, with its messages."""
        return self._json("GET", "/api/sessions/" + quote(name, safe=""))

    def save_session(self, name: str, *, messages: Optional[Sequence[dict]] = None, title: str = "", overwrite: bool = False,
                     **options: Any) -> dict:
        """Saves the state the engine holds now; or reads ``messages`` (the last one a system or assistant message: put a long
        document in the system message) and saves that. Then ask with ``client.chat(..., session=name)``."""
        body = dict(options, name=name, title=title, overwrite=overwrite)
        if messages is not None:
            body["messages"] = list(messages)
        return self._json("POST", "/api/sessions", body, answer=True)

    def load_session(self, name: str) -> dict:
        """Puts a snapshot back into the engine."""
        return self._json("POST", "/api/sessions/%s/load" % quote(name, safe=""), {}, answer=True)

    def delete_session(self, name: str) -> None:
        """Deletes a snapshot."""
        self._json("DELETE", "/api/sessions/" + quote(name, safe=""))

    # ------------------------------------------------------------------ recordings kept by the server (need the token)
    def recordings(self) -> dict:
        """The recordings made with ``internals={..., "output": "file"}``: ``data`` (id, bytes, header), ``used_bytes``,
        ``quota_bytes``."""
        return self._json("GET", "/api/internals")

    def download_internals(self, answer_id: str, path: Optional[Union[str, os.PathLike]] = None) -> Optional[Recording]:
        """Fetches a recording by the id of its answer. With ``path`` it is written there, part by part, and None is returned;
        without it, it is returned as a :class:`~chonkstream.Recording`."""
        url = "/api/internals/" + quote(answer_id, safe="")
        parts: list = []
        out = None
        at, total = 0, 1
        try:
            while at < total:
                conn, resp = self._open("GET", "%s?offset=%d&length=%d" % (url, at, _PART), None, self.timeout)
                try:
                    b = _read(resp.read)
                    total = int(resp.getheader("X-Total-Bytes") or 0)
                finally:
                    conn.close()
                if not b:
                    raise ChonkStreamError("the recording ended early")
                at += len(b)
                if path is None:
                    parts.append(b)
                else:
                    out = out or open(path, "wb")
                    out.write(b)
        finally:
            if out:
                out.close()
        return Recording.from_bytes(b"".join(parts)) if path is None else None

    def delete_internals(self, answer_id: str) -> None:
        """Deletes a recording."""
        self._json("DELETE", "/api/internals/" + quote(answer_id, safe=""))
