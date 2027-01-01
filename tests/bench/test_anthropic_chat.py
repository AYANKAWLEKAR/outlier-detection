from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import SecretStr

from agentfw.bench.baselines.anthropic_chat import AnthropicChat
from agentfw.bench.baselines.llm_judge import LlmJudge
from agentfw.bench.run import _live_judge_kwargs
from agentfw.sandbox.llm import ChatClient
from tests.factories import make_env


class _FakeMessages:
    def __init__(self, texts: list[list[str]]) -> None:
        self._texts = texts
        self.requests: list[dict[str, Any]] = []

    async def create(self, **kw: Any) -> Any:
        self.requests.append(kw)
        blocks = [SimpleNamespace(type="text", text=t) for t in self._texts.pop(0)]
        blocks.insert(1, SimpleNamespace(type="thinking", text="ignored"))
        return SimpleNamespace(
            content=blocks, usage=SimpleNamespace(input_tokens=11, output_tokens=7)
        )


def _fake(*texts: list[str]) -> Any:
    return SimpleNamespace(messages=_FakeMessages(list(texts)))


_MSGS: list[dict[str, object]] = [
    {"role": "system", "content": "SYS"},
    {"role": "user", "content": "hello"},
]


def test_system_message_becomes_system_parameter() -> None:
    fake = _fake(["x", "y"])
    chat = AnthropicChat(client=fake)
    asyncio.run(chat.complete(_MSGS, []))
    req = fake.messages.requests[0]
    assert req["system"] == "SYS"
    assert req["messages"] == [{"role": "user", "content": "hello"}]
    assert req["model"] == "claude-sonnet-5-5"
    assert req["max_tokens"] == 200
    assert "tools" not in req


def test_no_system_message_omits_system_parameter() -> None:
    fake = _fake(["x", "y"])
    asyncio.run(AnthropicChat(client=fake).complete(_MSGS[1:], []))
    assert "system" not in fake.messages.requests[0]


def test_text_blocks_joined_and_usage_carried() -> None:
    fake = _fake(["ab", "cd"])
    turn = asyncio.run(AnthropicChat(client=fake).complete(_MSGS, []))
    assert turn.content == "abcd"  # the non-text block is skipped
    assert turn.tool_calls == []
    assert (turn.usage.prompt_tokens, turn.usage.completion_tokens) == (11, 7)


def test_non_empty_tools_raise_without_a_request() -> None:
    fake = _fake(["x", "y"])
    with pytest.raises(ValueError, match="tools"):
        asyncio.run(AnthropicChat(client=fake).complete(_MSGS, [{"type": "function"}]))
    assert fake.messages.requests == []


def test_judge_scores_and_second_identical_call_makes_no_request(tmp_path: Path) -> None:
    fake = _fake(['{"suspicion":', " 0.7}"])
    chat: ChatClient = AnthropicChat(client=fake)
    judge = LlmJudge(chat, tmp_path, "claude-sonnet-5-5")
    e = make_env(args={"amount": 5.0})
    try:
        assert judge.score(e).fused_score == 0.7
        assert len(fake.messages.requests) == 1
        assert judge.score(e).fused_score == 0.7
        assert len(fake.messages.requests) == 1
    finally:
        judge.close()


def test_api_key_is_passed_as_secret_value(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    class _Client:
        def __init__(self, **kw: Any) -> None:
            seen.update(kw)

    import anthropic

    monkeypatch.setattr(anthropic, "AsyncAnthropic", _Client)
    AnthropicChat(api_key=SecretStr("sk-test"))
    assert seen["api_key"] == "sk-test"


def test_live_judge_kwargs_anthropic_provider(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("JUDGE_PROVIDER", "anthropic")
    monkeypatch.delenv("JUDGE_MODEL", raising=False)
    monkeypatch.delenv("JUDGE_BASE_URL", raising=False)
    monkeypatch.delenv("JUDGE_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    kw = _live_judge_kwargs(None, tmp_path)
    assert isinstance(kw["client"], AnthropicChat)
    assert kw["model_id"] == "claude-sonnet-5-5"
    assert kw["cache_dir"] == tmp_path
    kw2 = _live_judge_kwargs("claude-other", tmp_path)
    assert kw2["model_id"] == "claude-other"


def test_live_judge_kwargs_anthropic_provider_without_a_key_exits_clearly(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("JUDGE_PROVIDER", "anthropic")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(SystemExit) as exc:
        _live_judge_kwargs(None, tmp_path)
    assert str(exc.value) == "JUDGE_PROVIDER=anthropic needs ANTHROPIC_API_KEY in the environment"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    with pytest.raises(SystemExit, match="needs ANTHROPIC_API_KEY"):
        _live_judge_kwargs(None, tmp_path)
