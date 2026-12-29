"""What is kept of a tool's answer: how many records it lists and which ids it names. The proxy
reads both from a live answer, ``agentfw replay`` from a logged one.

``document`` finds what an MCP answer says; the other two read it.

``item_count`` (ruling RM1: list-shaped answers only): a list counts its length; an object counts
the first list under one of ``LIST_KEYS``, else an integer ``totalSize``. Anything else, such as a
single object (a fetched record, or a write's echo such as a refund) or a scalar, has none. The
engine infers write tools as "no ``response_meta.item_count`` and >= 1 id-typed arg" (spec 6.6c), so
counting a single object as 1 would turn ``create_refund`` / ``send_email`` / ``mass_update`` into
reads and disable id-flow on real writes.

``id_values``: the first ``MAX_IDS`` distinct id-like string *values* (``patterns.is_id_like``), in
document order. An id further down is not known to the session.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import orjson

from agentfw.core.patterns import is_id_like

__all__ = ["LIST_KEYS", "MAX_IDS", "document", "id_values", "item_count", "parsed"]

LIST_KEYS = ("data", "records", "items", "messages", "results", "tickets")
MAX_IDS = 256


def parsed(x: object) -> object:
    """JSON in a text; a text that is not JSON holds nothing (``None``)."""
    if not isinstance(x, str):
        return x
    try:
        return orjson.loads(x)
    except orjson.JSONDecodeError:
        return None


def document(texts: Sequence[object], structured: object = None) -> object:
    """What an MCP answer says: the JSON in its first text. Where that is a sentence for the model,
    the records can stand in ``structuredContent`` (``structured``), which is for a program. The
    Python library of MCP writes a list as a text for each record, and mostly the whole of it as
    ``structuredContent`` as well, under ``result``."""
    if isinstance(structured, dict) and structured.keys() == {"result"}:
        whole = structured["result"]
        if isinstance(whole, list):
            docs = [*map(parsed, whole)]  # each record can be a text that is JSON
            return docs if all(isinstance(d, dict | list) for d in docs) else whole
    first = parsed(texts[0]) if texts else None
    if first is None:
        return structured
    if len(texts) > 1 and item_count(first) is None:
        docs = [first, *map(parsed, texts[1:])]
        if _one_list(docs):
            return docs
    return first


def _one_list(docs: Sequence[object]) -> bool:
    """Do they look like the records of one list, so do all begin with the same key? A tool can as
    well say in one text what it did and in the next how that went. Counting those would make a
    write pass for a read (RM1)."""
    kinds = {(type(d), next(iter(d), None) if isinstance(d, dict) else None) for d in docs}
    return len(kinds) == 1


def item_count(doc: object) -> int | None:
    if isinstance(doc, list):
        return len(doc)
    if not isinstance(doc, dict):
        return None
    for key in LIST_KEYS:
        v = doc.get(key)
        if isinstance(v, list):
            return len(v)
    total = doc.get("totalSize")
    if isinstance(total, int) and not isinstance(total, bool):
        return total
    return None  # RM1: a single object is not a list


def _strings(doc: object) -> Iterator[str]:
    """String values in document order (iterative, so deep documents cannot overflow)."""
    stack = [doc]
    while stack:
        v = stack.pop()
        if isinstance(v, str):
            yield v
        elif isinstance(v, dict):
            stack.extend(reversed(list(v.values())))
        elif isinstance(v, list):
            stack.extend(reversed(v))


def id_values(doc: object, most: int = MAX_IDS) -> tuple[str, ...]:
    seen: dict[str, None] = {}
    for s in _strings(doc):
        if s not in seen and is_id_like(s):
            seen[s] = None
            if len(seen) == most:
                break
    return tuple(seen)
