"""Anthropic Messages API behind the sandbox ``ChatClient`` seam, for the LLM-judge baseline.

Text only: the judge never uses tools, so a non-empty ``tools`` list is a programming error and
raises. The ``system`` message becomes the API's ``system`` parameter. The key is never stored on
the instance beyond the SDK client and never appears in ``repr``.
"""

from __future__ import annotations

from typing import Any, cast

from pydantic import SecretStr

from agentfw.sandbox.llm import ChatTurn, Usage

__all__ = ["AnthropicChat"]


class AnthropicChat:
    def __init__(
        self,
        model: str = "claude-sonnet-5-5",
        api_key: SecretStr | None = None,
        client: Any | None = None,
        max_tokens: int = 200,
    ) -> None:
        if client is None:
            import anthropic

            kw: dict[str, Any] = {"max_retries": 2}
            if api_key is not None:
                kw["api_key"] = api_key.get_secret_value()
            client = anthropic.AsyncAnthropic(**kw)  # else: reads ANTHROPIC_API_KEY itself
        self._client = client
        self._model = model
        self._max_tokens = max_tokens

    async def complete(
        self, messages: list[dict[str, object]], tools: list[dict[str, object]]
    ) -> ChatTurn:
        if tools:
            raise ValueError("AnthropicChat does not support tools (the judge sends none)")
        system = "\n\n".join(str(m["content"]) for m in messages if m.get("role") == "system")
        rest = [m for m in messages if m.get("role") != "system"]
        extra: dict[str, Any] = {"system": system} if system else {}
        resp = await self._client.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            messages=cast("Any", rest),
            **extra,
        )
        text = "".join(b.text for b in resp.content if b.type == "text")
        return ChatTurn(
            content=text,
            tool_calls=[],
            usage=Usage(resp.usage.input_tokens, resp.usage.output_tokens),
        )
