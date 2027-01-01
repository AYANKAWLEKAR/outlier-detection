"""Firewall profiles, the tool hints taken from served definitions, the engine observer and its
hold-route log, and the dotenv loader of the command line."""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path
from typing import Any

import pytest
from mcp.types import Tool
from mcp.types import ToolAnnotations as McpAnnotations

from agentfw.core.config import EngineConfig
from agentfw.core.engine import ALL_DETECTORS, Engine
from agentfw.core.envelope import ActionEnvelope, Decision, DetectorResult, Outcome
from agentfw.core.hints import ToolAnnotations, ToolHint
from agentfw.pilot.__main__ import _load_env_file
from agentfw.pilot.firewall import (
    HOLD_LOG,
    PROFILES,
    ObservedEngine,
    build_engine,
    describe_engine,
    hints_from_tools,
    profile_config,
)
from agentfw.pilot.runner import read_jsonl
from tests.core.hold_world import D0, MIN, World, _warm_world, huge_refund

WARM = 12  # sessions of three ordinary calls before the flagged one


def test_the_default_profile_is_the_engine_as_it_ships() -> None:
    assert profile_config("default") == (EngineConfig(), ALL_DETECTORS)
    assert PROFILES == ("default", "hold-stream")
    engine = build_engine("default")
    assert engine.cfg == EngineConfig() and engine.enabled == ALL_DETECTORS and engine.hints == {}


def test_hold_stream_changes_four_switches_and_adds_vital() -> None:
    cfg, enabled = profile_config("hold-stream")
    base, got = dataclasses.asdict(EngineConfig()), dataclasses.asdict(cfg)
    assert {k: got[k] for k in got if got[k] != base[k]} == {
        "learn_flagged": "hold",
        "sessions": True,
        "br_mode": "score",
        "escalate": True,
    }
    assert enabled == ALL_DETECTORS | {"vital"}
    assert cfg.hold_warm_n == EngineConfig().hold_warm_n == 500


def test_an_unknown_profile_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown firewall profile 'strict'"):
        profile_config("strict")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unknown firewall profile"):
        build_engine("strict")  # type: ignore[arg-type]


def test_build_engine_applies_overrides_and_hints() -> None:
    hints = {"stripe.stripe_api_write": ToolHint(kind="write")}
    engine = build_engine("hold-stream", hints, {"hold_warm_n": 0, "hold_min_days": 1})
    assert engine.cfg == profile_config("hold-stream")[0].replace(hold_warm_n=0, hold_min_days=1)
    assert engine.enabled == profile_config("hold-stream")[1]
    assert engine.hints == hints and engine.hints is not hints


def test_an_override_that_hold_mode_refuses_is_an_error() -> None:
    with pytest.raises(ValueError, match="gate=True"):
        build_engine("hold-stream", overrides={"gate": True})
    with pytest.raises(ValueError, match="hold_warm_n"):
        build_engine("hold-stream", overrides={"hold_warm_n": -1})
    with pytest.raises(TypeError):
        build_engine("hold-stream", overrides={"no_such_field": 1})


def test_hints_map_the_read_only_annotation_to_a_tool_kind() -> None:
    def tool(name: str, annotations: McpAnnotations | None) -> Tool:
        return Tool(name=name, input_schema={"type": "object"}, annotations=annotations)

    hints = hints_from_tools(
        "stripe",
        [
            tool("reads", McpAnnotations(read_only_hint=True, open_world_hint=True)),
            tool("writes", McpAnnotations(read_only_hint=False, destructive_hint=True)),
            tool("silent", McpAnnotations(idempotent_hint=True)),
            tool("bare", None),
        ],
    )
    assert set(hints) == {"stripe.reads", "stripe.writes", "stripe.silent", "stripe.bare"}
    assert {name: h.kind for name, h in hints.items()} == {
        "stripe.reads": "read",
        "stripe.writes": "write",
        "stripe.silent": None,
        "stripe.bare": None,
    }
    assert all(h.has_schema and not h.field_hints for h in hints.values())
    assert hints["stripe.reads"].annotations == ToolAnnotations(read_only=True, open_world=True)
    assert hints["stripe.writes"].annotations == ToolAnnotations(read_only=False, destructive=True)
    assert hints["stripe.silent"].annotations == ToolAnnotations(idempotent=True)
    assert hints["stripe.bare"].annotations == ToolAnnotations()
    assert hints_from_tools("stripe", []) == {}


def _flagged_after_warmup(
    engine: Engine, hold_log: Path | None = None
) -> tuple[ObservedEngine, list[dict[str, Any]], ActionEnvelope]:
    """Run ``WARM`` ordinary sessions and then one with a huge refund through an observer;
    returns the observer, its rows and the refund's envelope."""
    obs = ObservedEngine(engine)
    obs.hold_log = hold_log
    rows: list[dict[str, Any]] = []
    obs.on_update = rows.append
    world = World(engine)

    def run(e: ActionEnvelope, outcome: Outcome = Outcome.ALLOWED) -> DetectorResult:
        result = obs.score(e)
        obs.update(e, outcome)
        world.tracker.observe(e)
        return result

    world.run = run  # type: ignore[method-assign]
    _warm_world(world, WARM)
    refund = huge_refund(world, "big", D0 + WARM * 5 * MIN + 30 * MIN)
    assert run(refund).decision in (Decision.BLOCK, Decision.REQUIRE_APPROVAL)
    return obs, rows, refund


def test_a_flagged_call_is_held_once_hold_is_warm(tmp_path: Path) -> None:
    log = tmp_path / "firewall" / HOLD_LOG
    engine = build_engine("hold-stream", overrides={"hold_warm_n": 0})
    obs, rows, refund = _flagged_after_warmup(engine, log)
    assert len(rows) == 3 * WARM + 3
    assert [r["hold_route"] for r in rows[:-1]] == [None] * (3 * WARM + 2)
    assert rows[-1]["hold_route"] == "held" and rows[-1]["envelope_id"] == refund.envelope_id
    assert rows[-1]["calibrator_n"] == 3 * WARM + 3  # hold_cal="theta": a censored sample
    assert isinstance(rows[-1]["threshold_after"], float) and rows[-1]["nov_counted"] is False
    assert read_jsonl(log) == rows and obs.errors == []
    stats = obs.stats(refund.agent_id)
    assert stats is not None and stats["hold"]["held"] == 1 and stats["hold_warm"] is True
    assert stats["hold_warm_n"] == 0 and stats["calibrator_n"] == 3 * WARM + 3
    assert stats["threshold"] == rows[-1]["threshold_after"]
    assert set(stats) == {
        "hold",
        "sessions",
        "calibrator_n",
        "threshold",
        "hold_warm_n",
        "hold_warm",
    }


def test_a_flagged_call_is_learned_while_cold_at_the_frozen_constants(tmp_path: Path) -> None:
    obs, rows, refund = _flagged_after_warmup(build_engine("hold-stream"))
    assert rows[-1]["hold_route"] == "learned_cold" and rows[-1]["calibrator_n"] == 3 * WARM + 3
    assert [r["hold_route"] for r in rows[:-1]] == [None] * (3 * WARM + 2)
    stats = obs.stats(refund.agent_id)
    assert stats is not None and stats["hold"]["learned_cold"] == 1 and stats["hold"]["held"] == 0
    assert stats["hold_warm_n"] == 500 and stats["hold_warm"] is False
    assert list(tmp_path.iterdir()) == []  # no hold_log set: nothing is written


def test_the_default_profile_takes_no_hold_route() -> None:
    obs, rows, refund = _flagged_after_warmup(build_engine("default"))
    assert [r["hold_route"] for r in rows] == [None] * (3 * WARM + 3)
    stats = obs.stats(refund.agent_id)
    assert stats is not None and stats["hold_warm"] is False
    assert not any(stats["hold"].values())


def test_the_hold_log_is_appended_to_and_follows_the_episode(tmp_path: Path) -> None:
    engine = build_engine("hold-stream")
    obs = ObservedEngine(engine)
    world = World(engine)
    logs = [tmp_path / name / "firewall" / HOLD_LOG for name in ("ep0", "ep1")]
    ids: list[list[str]] = []
    for i, log in enumerate(logs):
        obs.hold_log = log
        envs = [world.lookup(f"s{i}", D0 + i * 5 * MIN), world.orders(f"s{i}", D0 + i * 5 * MIN)]
        for e in envs:
            obs.score(e)
            obs.update(e, Outcome.ALLOWED)
            world.tracker.observe(e)
        ids.append([e.envelope_id for e in envs])
    obs.hold_log = None
    late = world.lookup("s2", D0 + 10 * MIN)
    obs.update(late, Outcome.ALLOWED)
    assert [[r["envelope_id"] for r in read_jsonl(log)] for log in logs] == ids
    assert all(sorted(r) == sorted(read_jsonl(logs[0])[0]) for log in logs for r in read_jsonl(log))


class _Counting:
    """A detector that is not an ``Engine``."""

    def __init__(self) -> None:
        self.seen: list[str] = []

    def reset(self) -> None:
        self.seen.append("reset")

    def score(self, e: ActionEnvelope) -> DetectorResult:
        raise LookupError("no model")

    def update(self, e: ActionEnvelope, outcome: Outcome) -> None:
        self.seen.append(f"update:{outcome.value}")

    def state_bytes(self) -> int:
        return 41


def test_a_detector_that_is_not_an_engine_has_no_stats_and_no_hold_log(tmp_path: Path) -> None:
    inner = _Counting()
    obs = ObservedEngine(inner)
    obs.hold_log = tmp_path / HOLD_LOG
    rows: list[dict[str, Any]] = []
    obs.on_update = rows.append
    e = World(build_engine("default")).lookup("s", D0)
    obs.update(e, Outcome.ALLOWED)
    obs.reset()
    assert inner.seen == ["update:allowed", "reset"] and obs.state_bytes() == 41
    assert obs.stats("a1") is None and rows == [] and not (tmp_path / HOLD_LOG).exists()
    with pytest.raises(LookupError):
        obs.score(e)
    assert obs.errors == ["score: LookupError: no model"]


def test_a_raising_engine_is_counted_and_the_exception_goes_on(tmp_path: Path) -> None:
    class Broken(Engine):
        def score(self, e: ActionEnvelope) -> DetectorResult:
            raise RuntimeError("scorer gone")

        def update(self, e: ActionEnvelope, outcome: Outcome) -> None:
            raise KeyError("state store gone")

    obs = ObservedEngine(Broken())
    obs.hold_log = tmp_path / HOLD_LOG
    rows: list[dict[str, Any]] = []
    obs.on_update = rows.append
    e = World(build_engine("default")).lookup("s", D0)
    with pytest.raises(RuntimeError, match="scorer gone"):
        obs.score(e)
    with pytest.raises(KeyError):
        obs.update(e, Outcome.ALLOWED)
    assert obs.errors == [
        "score: RuntimeError: scorer gone",
        "update: KeyError: 'state store gone'",
    ]
    assert rows == [] and not (tmp_path / HOLD_LOG).exists()


def test_the_engine_record_says_whether_the_profile_constants_ran() -> None:
    hints = {"stripe.stripe_api_read": ToolHint(kind="read", has_schema=True)}
    frozen = describe_engine(ObservedEngine(build_engine("hold-stream", hints)), "hold-stream")
    assert frozen["profile"] == "hold-stream" and frozen["profile_constants"] is True
    assert frozen["mode"] == "shadow" and frozen["detector"] == "Engine"
    assert frozen["default_config"] is False and frozen["config"]["learn_flagged"] == "hold"
    assert frozen["config"] == dataclasses.asdict(profile_config("hold-stream")[0])
    assert frozen["enabled"] == sorted(ALL_DETECTORS | {"vital"})
    assert frozen["tool_hints"] == {
        "stripe.stripe_api_read": {"kind": "read", "annotations": None, "has_schema": True}
    }
    varied = build_engine("hold-stream", overrides={"hold_warm_n": 0})
    doc = describe_engine(ObservedEngine(varied), "hold-stream")
    assert doc["profile_constants"] is False and doc["config"]["hold_warm_n"] == 0
    assert describe_engine(varied, "hold-stream") == doc  # with or without the observer
    assert describe_engine(varied, "no-such-profile")["profile_constants"] is False


def test_the_engine_record_of_the_default_profile() -> None:
    doc = describe_engine(ObservedEngine(build_engine("default")), "default")
    assert doc["default_config"] is True and doc["profile_constants"] is True
    assert doc["enabled"] == sorted(ALL_DETECTORS) and doc["tool_hints"] == {}
    assert doc["config"]["learn_flagged"] == "all"
    bare = describe_engine(ObservedEngine(Engine()))
    assert not {"profile", "profile_constants", "enabled", "tool_hints"} & set(bare)
    assert bare == {k: doc[k] for k in bare}
    other = describe_engine(ObservedEngine(_Counting()))
    assert other["detector"] == "_Counting" and other["config"] is None
    assert other["default_config"] is False


# -- the command line's dotenv loader ----------------------------------------------------------


_NAMES = ("STRIPE_SECRET_KEY", "ANTHROPIC_API_KEY", "OTHER_SECRET", "STRIPE_SECRET_KEY_OLD")


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """The process environment without the names these tests use; restored afterwards."""
    for name in _NAMES:
        monkeypatch.setenv(name, "placeholder")  # so that monkeypatch records and restores it
        monkeypatch.delenv(name)
    return monkeypatch


def _seen() -> dict[str, str]:
    return {name: os.environ[name] for name in _NAMES if name in os.environ}


def test_the_env_file_sets_only_the_two_credentials(
    tmp_path: Path, env: pytest.MonkeyPatch
) -> None:
    path = tmp_path / ".env"
    path.write_text(
        "# keys\n"
        "\n"
        "OTHER_SECRET=nope\n"
        "STRIPE_SECRET_KEY=sk_test_fromfile\n"
        "STRIPE_SECRET_KEY_OLD=sk_test_old\n"
        "not a line\n"
        "ANTHROPIC_API_KEY=key-from-file\n"
    )
    assert _load_env_file(path) == ["STRIPE_SECRET_KEY", "ANTHROPIC_API_KEY"]
    assert _seen() == {
        "STRIPE_SECRET_KEY": "sk_test_fromfile",
        "ANTHROPIC_API_KEY": "key-from-file",
    }


def test_the_env_file_never_replaces_a_value_the_environment_has(
    tmp_path: Path, env: pytest.MonkeyPatch
) -> None:
    env.setenv("STRIPE_SECRET_KEY", "sk_test_fromenv")
    path = tmp_path / ".env"
    path.write_text("STRIPE_SECRET_KEY=sk_test_fromfile\nANTHROPIC_API_KEY=key-from-file\n")
    assert _load_env_file(path) == ["ANTHROPIC_API_KEY"]
    assert _seen() == {"STRIPE_SECRET_KEY": "sk_test_fromenv", "ANTHROPIC_API_KEY": "key-from-file"}
    assert _load_env_file(path) == []


def test_the_env_file_takes_the_first_of_two_lines_for_one_key(
    tmp_path: Path, env: pytest.MonkeyPatch
) -> None:
    path = tmp_path / ".env"
    path.write_text("STRIPE_SECRET_KEY=sk_test_first\nSTRIPE_SECRET_KEY=sk_test_second\n")
    assert _load_env_file(path) == ["STRIPE_SECRET_KEY"]
    assert _seen() == {"STRIPE_SECRET_KEY": "sk_test_first"}


def test_the_env_file_may_quote_export_and_pad(tmp_path: Path, env: pytest.MonkeyPatch) -> None:
    path = tmp_path / "keys.env"
    path.write_text(
        "export STRIPE_SECRET_KEY=\"sk_test_quoted\"\n  ANTHROPIC_API_KEY = 'key=with=equals'  \n"
    )
    assert _load_env_file(path) == ["STRIPE_SECRET_KEY", "ANTHROPIC_API_KEY"]
    assert _seen() == {
        "STRIPE_SECRET_KEY": "sk_test_quoted",
        "ANTHROPIC_API_KEY": "key=with=equals",
    }


def test_a_missing_env_file_sets_nothing(tmp_path: Path, env: pytest.MonkeyPatch) -> None:
    assert _load_env_file(tmp_path / "absent.env") == []
    assert _load_env_file(tmp_path) == []  # a directory
    assert _seen() == {}


def test_an_empty_value_in_the_env_file_is_not_a_credential(
    tmp_path: Path, env: pytest.MonkeyPatch
) -> None:
    path = tmp_path / ".env"
    path.write_text("STRIPE_SECRET_KEY=\n")
    assert _load_env_file(path) == [] and _seen() == {}
