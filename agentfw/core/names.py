"""Argument names as text, for people and for records.

A name is the caller's, and for some tools it is data: ``metadata.<order number>``,
``notify.<mail address>``, or a sentence meant for whoever approves the call. ``shown`` keeps the
parts that read like a name and puts ``*`` for the others, and for a long number in a name
(``customfield_*``); ``record_name`` adds a hash, so that two masked names stay two. Words joined
by ``_``, ``-`` or dots do read like a name, so a line for people has a name it asks about in
quotes (``render``).
"""

from __future__ import annotations

import re

import xxhash

from agentfw.core.patterns import is_id_like

__all__ = ["MAX_SHOWN", "record_name", "shown"]

MAX_SHOWN = 80
_WORD = re.compile(r"([A-Za-z0-9_$-]{1,40})(\[\])*")
# ``file_contents``, ``ship_address1``: the form of an id, and no id
_WORDS = re.compile(r"[a-z]+\d*(_([a-z]+\d*|\d+))*")
_DIGITS = 3  # ``sha256`` and ``line1`` are names; more digits are a number that belongs to someone
_NUMBER = re.compile(rf"\d{{{_DIGITS + 1},}}")


def _readable(part: str) -> str:
    """What of a part reads like a name."""
    m = _WORD.fullmatch(part)
    if m is None:
        return "*"
    word: str = m[1]
    if _WORDS.fullmatch(word):
        return _NUMBER.sub("*", part)
    return "*" if is_id_like(word) or sum(c.isdigit() for c in word) > _DIGITS else part


def shown(path: str) -> str:
    """``path`` for a line somebody reads: one line, at most ``MAX_SHOWN`` characters."""
    if "@" in path:
        return "*"  # an address: which of the dots are its own is not known
    parts: list[str] = []
    for part in map(_readable, path.split(".")):
        if part != "*" or parts[-1:] != ["*"]:
            parts.append(part)
    text = ".".join(parts)
    return text if len(text) <= MAX_SHOWN else text[: MAX_SHOWN - 1] + "\u2026"


def record_name(path: str) -> str:
    """``path`` for a key or a log: as shown, with a hash of the whole where something is masked."""
    text = shown(path)
    if text == path:
        return text
    return f"{text}#{xxhash.xxh64_hexdigest(path.encode('utf-8', 'surrogatepass'))}"
