"""Recordings of the internals API: what the engine chose while it computed each generated token.

A :class:`Recording` comes from ``client.chat(..., internals=[...])`` or from a file (:meth:`Recording.open`). Each
:class:`TokenRecord` describes the forward pass that *produced* one generated token; that pass read the token before it.
Values are numpy arrays when numpy is installed, else read-only memoryviews with the same shape (``v[block, k]``,
``v.tolist()``). They hold the exact bits the engine used. src/server/internals.h describes the byte layout.
"""
from __future__ import annotations

import json
import os
import struct
import sys
from collections import Counter
from typing import Any, Iterator, Optional, Union

try:
    import numpy as _np
except ImportError:                      # optional
    _np = None

__all__ = ["Recording", "TokenRecord", "TIERS"]

#: Meaning of the values of :attr:`TokenRecord.tiers`.
TIERS = ("vram", "ram", "ssd", "unknown")

_MAGIC = b"NCINTRN1"
_HEAD = struct.Struct("<IIiiiIII")
_EXPERTS, _ATTENTION, _HIDDEN, _TOP, _FORCED = 1, 2, 4, 8, 16
_FORMATS = {"f": "<f4", "H": "<u2", "B": "u1", "I": "<u4", "i": "<i4"}


def _array(data: memoryview, fmt: str, shape: tuple) -> Any:
    if _np is not None:
        return _np.frombuffer(data, dtype=_FORMATS[fmt]).reshape(shape)
    if sys.byteorder != "little":
        raise RuntimeError("reading recordings without numpy needs a little-endian machine")
    return data.cast("B").cast(fmt, shape) if data.nbytes else data


class TokenRecord:
    """One generated token and the forward pass that produced it.

    Attributes (``None`` for a part that was not recorded; M = MoE blocks, K = experts per block, A = sparse-attention
    blocks):

    ``index``           0 for the first generated token of the request
    ``token_id``        the generated token
    ``input_id``        the token the pass read (-1: an image patch)
    ``position``        position of ``input_id`` in the sequence
    ``forced``          the token was forced by ``max_reasoning_tokens``, not sampled
    ``expert_ids``      uint16 [M, K], strongest routing key first
    ``expert_weights``  float32 [M, K], the gate weights
    ``tiers``           uint8 [M, K]: index into :data:`TIERS`, where the expert was when it was chosen
    ``attended``        uint32 [A, n], ascending positions; ``None`` also while the context is short enough for
                        ``dense`` attention (then every position 0..``position`` was attended)
    ``dense``           True when the attention part was recorded and every position was attended
    ``hidden``          float32 [dim], the final hidden state (the input of the output head)
    ``top_ids``, ``top_logits``   int32 / float32 [n], the highest raw logits
    """

    __slots__ = ("index", "token_id", "input_id", "position", "forced", "expert_ids", "expert_weights", "tiers",
                 "attended", "dense", "hidden", "top_ids", "top_logits")

    def __init__(self, header: dict, data: memoryview):
        if len(data) < _HEAD.size:
            raise ValueError("damaged record: too short")
        size, self.index, self.position, self.input_id, self.token_id, flags, n_att, n_top = _HEAD.unpack_from(data)
        if size != len(data):
            raise ValueError("damaged record: %d bytes, %d expected" % (len(data), size))
        at = _HEAD.size

        def take(fmt: str, shape: tuple) -> Any:
            nonlocal at
            n = struct.calcsize(fmt)
            for d in shape:
                n *= d
            if at + n > size:
                raise ValueError("damaged record: too short")
            part = data[at:at + n]
            at += n
            return _array(part, fmt, shape)

        self.forced = bool(flags & _FORCED)
        self.expert_ids = self.expert_weights = self.tiers = self.attended = self.hidden = None
        self.top_ids = self.top_logits = None
        self.dense = False
        if flags & _EXPERTS:
            shape = (len(header["moe_blocks"]), header["top_k"])
            self.expert_weights = take("f", shape)
            self.expert_ids = take("H", shape)
            self.tiers = take("B", shape)
            at += -at % 4
        if flags & _ATTENTION:
            if n_att:
                self.attended = take("I", (len(header["attention_blocks"]), n_att))
            else:
                self.dense = True
        if flags & _HIDDEN:
            self.hidden = take("f", (header["dim"],))
        if flags & _TOP:
            self.top_ids = take("i", (n_top,))
            self.top_logits = take("f", (n_top,))
        if at != size:
            raise ValueError("damaged record: %d bytes left over" % (size - at))

    def __repr__(self) -> str:
        return "<TokenRecord %d: token %d at position %d>" % (self.index, self.token_id, self.position)


class Recording:
    """The records of one answer: a sequence of :class:`TokenRecord`, plus arrays over all tokens.

    ``header`` is the description sent by the server: ``moe_blocks`` and ``attention_blocks`` (block numbers), ``top_k``,
    ``n_experts``, ``attention_top_k``, ``dim``, ``vocab``, ``parts``, ``build``, ...
    ``summary`` is the server's closing summary (``record_ms``, ``bytes``, ...) or None.
    """

    def __init__(self, header: dict):
        if header.get("format") != "chonkstream-internals" or header.get("version") != 1:
            raise ValueError("not a recording this version of chonkstream can read: %r version %r"
                             % (header.get("format"), header.get("version")))
        self.header = header
        self.summary: Optional[dict] = None
        self._raw: list = []
        self._parsed: dict = {}

    # ---- building and files
    def _append(self, record: Union[bytes, memoryview]) -> TokenRecord:
        v = memoryview(record)
        t = TokenRecord(self.header, v)
        self._parsed[len(self._raw)] = t
        self._raw.append(v)
        return t

    @classmethod
    def from_bytes(cls, data: Union[bytes, memoryview]) -> "Recording":
        """Reads the content of a ``.nci`` file. An incomplete last record (full disk) is left out."""
        v = memoryview(data)
        if len(v) < 12 or bytes(v[:8]) != _MAGIC:
            raise ValueError("not a recording (.nci) file")
        n, = struct.unpack_from("<I", v, 8)
        self = cls(json.loads(bytes(v[12:12 + n]).decode("utf-8")))
        at = 12 + n
        while at + _HEAD.size <= len(v):
            size, = struct.unpack_from("<I", v, at)
            if size < _HEAD.size or at + size > len(v):
                break
            self._raw.append(v[at:at + size])
            at += size
        return self

    @classmethod
    def open(cls, path: Union[str, os.PathLike]) -> "Recording":
        """Reads a ``.nci`` file (the whole file goes to memory)."""
        with open(path, "rb") as f:
            return cls.from_bytes(f.read())

    def save(self, path: Union[str, os.PathLike]) -> None:
        """Writes the recording as a ``.nci`` file."""
        h = json.dumps(self.header).encode("ascii")
        h += b" " * (-len(h) % 4)
        with open(path, "wb") as f:
            f.write(_MAGIC + struct.pack("<I", len(h)) + h)
            for r in self._raw:
                f.write(r)

    # ---- a sequence of tokens
    def __len__(self) -> int:
        return len(self._raw)

    def __getitem__(self, i: int) -> TokenRecord:
        i = range(len(self._raw))[i]
        if i not in self._parsed:
            self._parsed[i] = TokenRecord(self.header, self._raw[i])
        return self._parsed[i]

    def __iter__(self) -> Iterator[TokenRecord]:
        return (self[i] for i in range(len(self)))

    def __repr__(self) -> str:
        return "<Recording: %d tokens, %s>" % (len(self), ", ".join(self.header.get("parts", [])))

    @property
    def token_ids(self) -> list:
        """The generated token ids."""
        return [t.token_id for t in self]

    @property
    def positions(self) -> list:
        """The position each pass read."""
        return [t.position for t in self]

    # ---- arrays over all tokens (numpy)
    def _stack(self, name: str) -> Any:
        if _np is None:
            raise ImportError("arrays over all tokens need numpy; without it, read them token by token: recording[i]." + name)
        parts = [getattr(t, name) for t in self]
        if not parts or any(p is None for p in parts):
            raise ValueError("%s was not recorded for every token (parts: %s)" % (name, self.header.get("parts")))
        return _np.stack(parts)

    @property
    def expert_ids(self) -> Any:
        """uint16 [tokens, M, K]"""
        return self._stack("expert_ids")

    @property
    def expert_weights(self) -> Any:
        """float32 [tokens, M, K]"""
        return self._stack("expert_weights")

    @property
    def tiers(self) -> Any:
        """uint8 [tokens, M, K], see :data:`TIERS`"""
        return self._stack("tiers")

    @property
    def attended(self) -> Any:
        """uint32 [tokens, A, n]; an error when some tokens were computed with dense attention (short context)"""
        return self._stack("attended")

    @property
    def hidden(self) -> Any:
        """float32 [tokens, dim]"""
        return self._stack("hidden")

    @property
    def top_ids(self) -> Any:
        """int32 [tokens, n]"""
        return self._stack("top_ids")

    @property
    def top_logits(self) -> Any:
        """float32 [tokens, n]"""
        return self._stack("top_logits")

    # ---- summaries that need no numpy
    def expert_counts(self) -> Counter:
        """How often each expert was chosen: ``Counter({(block number, expert): times})``."""
        c: Counter = Counter()
        blocks = self.header["moe_blocks"]
        for t in self:
            if t.expert_ids is None:
                raise ValueError("the experts were not recorded")
            for b, row in zip(blocks, t.expert_ids.tolist()):
                c.update((b, e) for e in row)
        return c

    def tier_shares(self) -> dict:
        """The share of the chosen experts that came from each tier: ``{"vram": 0.6, "ram": 0.39, "ssd": 0.01, "unknown": 0.0}``."""
        n = [0] * len(TIERS)
        for t in self:
            if t.tiers is None:
                raise ValueError("the experts were not recorded")
            for row in t.tiers.tolist():
                for x in row:
                    n[min(x, len(TIERS) - 1)] += 1
        total = sum(n) or 1
        return {name: k / total for name, k in zip(TIERS, n)}
