"""Bounded response metadata (spec 2.3, D-003) from an MCP ``CallToolResult``.

* ``item_count`` and ``ids``: the first text block is parsed as JSON and read by ``core.response``.
  Text that is not JSON has neither, and an error result has no ``item_count``.
* ``bytes``: UTF-8 length of every text block.
* ``error``: the result's ``is_error`` flag (``isError`` on the wire).
* ``fp``: ``core.fingerprint.resp_fingerprint`` of the text blocks joined by newlines (the same
  function the synth generator uses), with the extracted ``item_count`` and ``error``; ``None``
  when the text has no words.
"""

from __future__ import annotations

import orjson
from mcp.types import CallToolResult, TextContent

from agentfw.core.envelope import ResponseMeta
from agentfw.core.fingerprint import resp_fingerprint
from agentfw.core.response import id_values, item_count

__all__ = ["extract_response_meta"]

_NOT_JSON = object()


def extract_response_meta(result: CallToolResult) -> ResponseMeta:
    texts = [c.text for c in result.content if isinstance(c, TextContent)]
    doc: object = _NOT_JSON
    if texts:
        try:
            doc = orjson.loads(texts[0])
        except orjson.JSONDecodeError:
            doc = _NOT_JSON
    parsed = doc is not _NOT_JSON
    count = item_count(doc) if parsed and not result.is_error else None
    error = bool(result.is_error)
    return ResponseMeta(
        item_count=count,
        bytes=sum(len(t.encode()) for t in texts),
        error=error,
        ids=id_values(doc) if parsed else (),
        fp=resp_fingerprint("\n".join(texts), count, error),
    )
