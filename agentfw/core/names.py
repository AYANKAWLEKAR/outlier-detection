"""Argument names as text, for people and for records.

A name is the caller's, and for some tools it is data: ``metadata.<order number>``,
``notify.<mail address>``, ``headers.<key>``, or a sentence meant for whoever approves the call.
``shown`` keeps the parts that read like a name and puts ``*`` for the others, and for a long number
in a name (``customfield_*``) or one behind a hyphen (``SAD-*``); ``record_name`` adds a hash, so
that two masked names stay two. Words joined by ``_``, ``-`` or dots do read like a name, so a line
for people has a name it asks about in quotes (``render``). A key or token is hidden if it begins
like one, also behind a word (``my_ghp_...``), or is long and not made of words; the id of a channel
or a video, if it is not mostly words. A login or an id of small letters alone looks like a word and
is shown, and so is a short one: ``shown`` hides much, and promises nothing.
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
# how keys and tokens begin that their makers mark, at the start of a name or of a word in it
_KEY = re.compile(
    r"(?:^|[_$-])(?:A[KS]IA[A-Z0-9]{8}"
    r"|(?:AIza|eyJ|gh[oprsu]_|github_pat_|glpat-|xox[a-z]-|[prs]k_(?:live|test)_|whsec_)"
    r"[A-Za-z0-9_-]{8})"
)
# the number of a ticket (``SAD-263``)
_BEHIND = re.compile(r"-\d+(?![A-Za-z\d])")
_CODE = re.compile(r"(?=[A-Z]*\d)(?=\d*[A-Z])[A-Z\d]{7,}")  # ``C0QWMTZKB``
_MIXED = 7  # letters and digits, from which on a name not of small letters alone is mostly words
_LONG = 16  # and from which on any name has to be made of words
_ONE_CASE = re.compile(rf"[A-Z\d]{{{_LONG},}}|[a-z\d]{{{_LONG},}}")
_PIECE = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")  # ``user``, ``ID``, ``For``, ``2``


def _digits(text: str) -> int:
    return sum(c.isdigit() for c in text)


def _no_words(word: str) -> bool:
    """Whether ``word`` is not made of words, as an id or a random key is."""
    size = sum(c.isalnum() for c in word)
    pieces = _PIECE.findall(word)
    if size >= _LONG and (
        3 * len(pieces) > size
        or any(run.isupper() or re.search(r"\d[a-z]", run) for run in _ONE_CASE.findall(word))
    ):
        return True
    if size < _MIXED or not re.search(r"[A-Z\d]", word):
        return False
    words = sum(len(p) for p in pieces if len(p) >= 3 and p.isalpha())
    return 2 * words < size or _CODE.search(word) is not None


def _readable(part: str) -> str:
    """What of a part reads like a name."""
    m = _WORD.fullmatch(part)
    if m is None:
        return "*"
    word: str = m[1]
    if word.isdigit() or _KEY.search(word):
        return "*"
    if _WORDS.fullmatch(word):
        part = _NUMBER.sub("*", part)  # ``555_123_4567`` is one number, whatever is between
        return re.sub(r"\d+", "*", part) if _digits(part) > _DIGITS else part
    if is_id_like(word) or _digits(word) > _DIGITS or _no_words(word):
        return "*"
    return _BEHIND.sub("-*", part)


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
