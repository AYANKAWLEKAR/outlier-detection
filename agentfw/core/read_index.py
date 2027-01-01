"""Value hashes and the bounded per-session read index (read-index design, sections 1 and 2).

``value_hashes`` hashes every value of the **raw** arguments, per path (spelled as
``normalize.flatten`` spells it), so long strings are included. ``ReadIndex`` keeps value hash ->
tools that named it, as a bit mask over a small per-session tool table. It holds hashes only,
never argument text. Both bounds err towards "unread": what is dropped or refused looks unread.
``truncated`` says that this happened: such a call is scored as unread, never blocked for it alone
(``trajectory.rule_block``), and teaches nothing unless a person approved it.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from typing import Any, Self

import xxhash

from agentfw.core.patterns import MAX_DEPTH

__all__ = [
    "MAX_DEPTH",
    "MAX_HASH_CHARS",
    "MAX_TOOLS",
    "MAX_VALUES",
    "Hashes",
    "ReadIndex",
    "text_hash",
    "value_hashes",
    "value_text",
]

MAX_VALUES = 2000  # per session
MAX_TOOLS = 64  # per session
MAX_HASH_CHARS = 4096

Hashes = Mapping[str, tuple[int, ...]]

_INT_LO, _INT_HI = -(1 << 63), 1 << 64  # beyond this, the hex form of ``core.fingerprint``
_hash = xxhash.xxh64_intdigest


def value_text(v: object) -> str:
    """A value as text; a number by its digits, so that ``412``, ``412.0`` and ``"412"`` are one."""
    if isinstance(v, str):
        return v
    if isinstance(v, float) and v.is_integer():  # False for NaN and the infinities
        v = int(v)
    if isinstance(v, int) and not _INT_LO <= v < _INT_HI:
        return f"#int:{v:x}"  # ``str`` refuses ints past the digit limit
    return str(v)


def text_hash(v: str) -> int:
    """The hash of one text. A cut one is seeded with its length: it differs from its own prefix."""
    if len(v) <= MAX_HASH_CHARS:
        return _hash(v.encode("utf-8", "surrogatepass"))
    return _hash(v[:MAX_HASH_CHARS].encode("utf-8", "surrogatepass"), seed=len(v))


def _walk(path: str, v: object, depth: int, out: dict[str, list[int]]) -> None:
    if isinstance(v, str):
        h = text_hash(v)
    elif isinstance(v, dict | Mapping):
        if depth < MAX_DEPTH:
            for k, child in v.items():
                _walk(f"{path}.{k}" if path else str(k), child, depth + 1, out)
        return
    elif isinstance(v, list | tuple):
        if depth < MAX_DEPTH:
            child_path = f"{path}[]"
            for child in v:
                _walk(child_path, child, depth + 1, out)
        return
    elif v is None or isinstance(v, bool):
        return
    else:
        h = _hash(value_text(v).encode("utf-8", "surrogatepass"))
    hs = out.get(path)
    if hs is None:
        out[path] = [h]
    else:
        hs.append(h)


def value_hashes(args: Mapping[str, object]) -> dict[str, tuple[int, ...]]:
    """64-bit xxHash of every value on every argument path. ``None`` and booleans are skipped;
    numbers hash by their text (``412``, ``412.0`` and ``"412"`` match). Deterministic across
    processes; never raises on odd shapes."""
    out: dict[str, list[int]] = {}
    _walk("", args, 0, out)
    return {k: tuple(v) for k, v in out.items()}


class ReadIndex:
    """Value hash -> the tools that named it, for one session; oldest value first.

    ``truncated`` is set for good once a value is dropped (``MAX_VALUES``) or refused
    (``MAX_TOOLS``), or from the start when earlier calls are unknown.
    """

    def __init__(self, *, truncated: bool = False) -> None:
        self.truncated = truncated
        self._tools: dict[str, int] = {}  # tool -> bit number, in table order
        self._values: OrderedDict[int, int] = OrderedDict()  # hash -> tool bit mask

    def __len__(self) -> int:
        return len(self._values)

    def add(self, tool: str, hashes: Hashes) -> None:
        """Record that ``tool`` named these values; naming a value again makes it newest."""
        if not hashes:
            return
        n = self._tools.get(tool)
        if n is None:
            if len(self._tools) >= MAX_TOOLS:
                self.truncated = True
                return
            n = self._tools[tool] = len(self._tools)
        bit = 1 << n
        values = self._values
        for hs in hashes.values():
            for h in hs:
                mask = values.get(h)
                if mask is not None:
                    values[h] = mask | bit
                    values.move_to_end(h)
                    continue
                values[h] = bit
                if len(values) > MAX_VALUES:
                    values.popitem(last=False)
                    self.truncated = True

    def named_by(self, hashes: Hashes) -> dict[str, tuple[frozenset[str], ...]]:
        """Per path, for each value in order, the tools that named it (empty if none)."""
        none: frozenset[str] = frozenset()
        if not self._values:
            return {path: (none,) * len(hs) for path, hs in hashes.items()}
        names = list(self._tools)
        sets: dict[int, frozenset[str]] = {0: none}
        out: dict[str, tuple[frozenset[str], ...]] = {}
        for path, hs in hashes.items():
            row = []
            for h in hs:
                mask = self._values.get(h, 0)
                tools = sets.get(mask)
                if tools is None:
                    tools = sets[mask] = frozenset(t for n, t in enumerate(names) if mask >> n & 1)
                row.append(tools)
            out[path] = tuple(row)
        return out

    def to_dict(self) -> dict[str, object]:
        """JSON form. ``values`` is a list, oldest first, so key sorting keeps the order."""
        return {
            "tools": list(self._tools),
            "values": [[h, mask] for h, mask in self._values.items()],
            "truncated": self.truncated,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Self:
        ix = cls(truncated=d["truncated"])
        ix._tools = {t: n for n, t in enumerate(d["tools"])}
        ix._values = OrderedDict((h, mask) for h, mask in d["values"])
        return ix
