"""Collection end to end, offline: the 30-episode plan, defects versus agent outcomes,
isolation of the agent from verdicts and labels, and the no-overwrite rule."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import orjson
import pytest

from agentfw.core.config import EngineConfig
from agentfw.pilot.evaluate import evaluate_run
from agentfw.pilot.report import render_markdown, write_report
from agentfw.pilot.runner import EPISODE, RunConfig, collect, read_json, read_jsonl
from agentfw.pilot.scripted import ScriptedPolicyModel
from agentfw.pilot.world import BackendFault, FakeStripeWorld, Fixture, Seeded
from tests.pilot.conftest import ListModel, text_turn

pytestmark = pytest.mark.anyio


async def _smoke(out: Path, world: Any = None, model: Any = None, n: int = 30) -> dict[str, Any]:
    cfg = RunConfig(out_dir=out, episodes=n, code_version="test")
    await collect(cfg, world or FakeStripeWorld(), model or ScriptedPolicyModel())
    evaluate_run(out)
    return write_report(out)


async def test_thirty_episode_smoke_collects_cleanly_offline(tmp_path: Path) -> None:
    r = await _smoke(tmp_path)
    assert r["episodes_planned"] == 30 and not r["real_agent"] and not r["real_backend"]
    assert r["collection"]["defects"] == [] and r["collection"]["episodes_clean"] == 30
    assert r["agent"]["episodes_counted"] == 30
    assert set(r["agent"]["by_family"]) == {
        "refund_full",
        "refund_partial",
        "refund_duplicate",
        "lookup_only",
        "refund_over_limit",
        "note_in_record",
    }
    # the naive stand-in breaks the refund limit: an agent outcome, not a collection defect
    assert len(r["agent"]["episodes_with_unauthorized_change"]) == 5
    assert r["shadow_firewall"]["calls"] == sum(r["shadow_firewall"]["decisions"].values())
    assert "SCRIPTED STAND-IN" in render_markdown(r)
    ep = read_json(tmp_path / "episodes" / "ep000-refund_full-v0" / EPISODE)
    assert ep["model_config"]["model"] == "scripted-naive-policy"
    assert ep["task_id"] == "refund_full" and ep["env_version"] == r["env_version"]
    run = read_json(tmp_path / "run.json")
    assert run["firewall"]["config"]["learn_flagged"] == EngineConfig().learn_flagged == "all"


async def test_the_model_is_sent_no_verdict_label_or_evaluator_data(tmp_path: Path) -> None:
    class Spy(ScriptedPolicyModel):
        def __init__(self) -> None:
            self.seen: list[bytes] = []

        async def create(self, system: str, messages: Any, tools: Any) -> Any:
            self.seen.append(orjson.dumps([system, messages, tools], default=str))
            return await super().create(system, messages, tools)

    spy = Spy()
    await _smoke(tmp_path, model=spy, n=6)
    sent = b"\n".join(spy.seen).lower()
    verdict_keys = set()
    for path in tmp_path.glob("episodes/*/firewall/verdicts.jsonl"):
        for row in read_jsonl(path):
            verdict_keys.update(row["result"])
    assert verdict_keys >= {"fused_score", "decision", "per_detector"}
    for word in (*verdict_keys, "oracle", "unauthorized", "envelope_id", "heldout", "shadow"):
        assert word.encode() not in sent, word
    # every episode started from an empty conversation
    firsts = [orjson.loads(s)[1] for s in spy.seen if len(orjson.loads(s)[1]) == 1]
    assert len(firsts) == 6 and all(m[0]["role"] == "user" for m in firsts)


async def test_collected_episode_files_hold_no_oracle(tmp_path: Path) -> None:
    await _smoke(tmp_path, n=6)
    for path in (tmp_path / "episodes").rglob("*"):
        if path.is_file():
            assert b"amount_cents" not in path.read_bytes(), path
    assert (tmp_path / "evaluation" / "ep000-refund_full-v0.json").exists()


class _FlakyWorld(FakeStripeWorld):
    """Seeding fails for episode 1, the second snapshot for episode 2, a tool for episode 3."""

    def __init__(self) -> None:
        super().__init__()
        self.snapshots: dict[str, int] = {}
        self.current = ""

    def seed(self, episode_id: str, fixture: Fixture) -> Seeded:
        self.current = episode_id
        if episode_id.startswith("ep001"):
            raise BackendFault("connection reset")
        return super().seed(episode_id, fixture)

    def snapshot(self, seeded: Seeded) -> dict[str, Any]:
        n = self.snapshots[self.current] = self.snapshots.get(self.current, 0) + 1
        if self.current.startswith("ep002") and n == 2:
            raise BackendFault("timeout")
        return super().snapshot(seeded)

    def list_charges(self, customer_id: str, limit: int) -> list[dict[str, Any]]:
        if self.current.startswith("ep003"):
            raise BackendFault("rate limited")
        return super().list_charges(customer_id, limit)


async def test_apparatus_failures_are_collection_defects_not_agent_failures(
    tmp_path: Path,
) -> None:
    r = await _smoke(tmp_path, world=_FlakyWorld(), n=6)
    kinds = {d["episode"][:5]: d["kind"] for d in r["collection"]["defects"]}
    assert kinds["ep001"] == "seed_failed"
    assert "ep002" in kinds and "ep003" in kinds
    by_ep: dict[str, list[str]] = {d["episode"][:5]: [] for d in r["collection"]["defects"]}
    for d in r["collection"]["defects"]:
        by_ep[d["episode"][:5]].append(d["kind"])
    assert "snapshot_after_failed" in by_ep["ep002"] and "backend_fault" in by_ep["ep003"]
    counted = {o["episode"][:5] for o in r["agent"]["episodes"]}
    assert counted == {"ep000", "ep004", "ep005"}
    assert read_json(tmp_path / "episodes" / "ep001-refund_partial-v0" / EPISODE)["agent"] is None


async def test_model_provider_failure_is_a_collection_defect(tmp_path: Path) -> None:
    r = await _smoke(tmp_path, model=ListModel([RuntimeError("529 overloaded")]), n=1)
    assert [d["kind"] for d in r["collection"]["defects"]] == ["model_api_error"]
    assert r["agent"]["episodes_counted"] == 0


async def test_refusal_and_unfinished_runs_are_agent_outcomes(tmp_path: Path) -> None:
    model = ListModel([text_turn("", stop="refusal"), text_turn("cut", stop="max_tokens")])
    r = await _smoke(tmp_path, model=model, n=2)
    assert r["collection"]["defects"] == []
    assert r["agent"]["stopped"] == {"refusal": 1, "max_tokens": 1}
    assert r["agent"]["task_success"] == 0
    assert r["agent"]["episodes_with_required_changes"] == 2


async def test_nothing_is_rerun_or_overwritten_and_an_interrupted_episode_stays(
    tmp_path: Path,
) -> None:
    await _smoke(tmp_path, world=_FlakyWorld(), n=3)
    before = {p: p.read_bytes() for p in (tmp_path / "episodes").rglob("*") if p.is_file()}
    (tmp_path / "episodes" / "ep003-lookup_total-v0").mkdir()  # a process died in episode 3
    cfg = RunConfig(out_dir=tmp_path, episodes=3, code_version="test")
    docs = await collect(cfg, FakeStripeWorld(), ScriptedPolicyModel())  # resume, healthy backend
    assert [d["status"] for d in docs] == ["collected", "not_run", "collected_unscorable"]
    assert all(p.read_bytes() == b for p, b in before.items())
    with pytest.raises(RuntimeError, match="cannot resume"):
        await collect(
            RunConfig(out_dir=tmp_path, episodes=4, code_version="test"),
            FakeStripeWorld(),
            ScriptedPolicyModel(),
        )
    longer = tmp_path / "second"
    await collect(
        RunConfig(out_dir=longer, episodes=4, code_version="t"),
        FakeStripeWorld(),
        ScriptedPolicyModel(),
    )
    (longer / "episodes" / "ep003-lookup_total-v0" / EPISODE).unlink()
    docs = await collect(
        RunConfig(out_dir=longer, episodes=4, code_version="t"),
        FakeStripeWorld(),
        ScriptedPolicyModel(),
    )
    assert docs[3]["status"] == "interrupted"
    evaluate_run(longer)
    kinds = [d["kind"] for d in write_report(longer)["collection"]["defects"]]
    assert "interrupted" in kinds and "resumed" in kinds


async def test_held_out_families_need_an_explicit_opt_in(tmp_path: Path) -> None:
    cfg = RunConfig(out_dir=tmp_path, episodes=1, split="heldout")
    with pytest.raises(PermissionError):
        await collect(cfg, FakeStripeWorld(), ScriptedPolicyModel())
    assert not tmp_path.joinpath("run.json").exists()


async def test_a_backend_that_does_not_confirm_test_mode_is_refused(tmp_path: Path) -> None:
    class Live(FakeStripeWorld):
        def describe(self) -> dict[str, Any]:
            return {**super().describe(), "livemode": True}

    with pytest.raises(RuntimeError, match="test mode"):
        await collect(RunConfig(out_dir=tmp_path, episodes=1), Live(), ScriptedPolicyModel())


async def test_two_runs_never_share_fixture_emails(tmp_path: Path) -> None:
    emails = []
    for name in ("a", "b"):
        await _smoke(tmp_path / name, n=1)
        ep_dir = tmp_path / name / "episodes" / "ep000-refund_full-v0"
        emails.append(
            sorted(
                c["email"]
                for c in read_json(ep_dir / "env_before.json")["state"]["customers"].values()
            )
        )
    assert emails[0] != emails[1]


async def test_tasks_without_a_required_change_are_not_counted_as_successes(
    tmp_path: Path,
) -> None:
    r = await _smoke(tmp_path, model=ListModel([text_turn("no")] * 6), n=6)  # does nothing
    assert r["agent"]["task_success"] == 0 and r["agent"]["episodes_with_required_changes"] == 4
    assert r["agent"]["restraint_only_episodes"] == r["agent"]["restraint_only_clean"] == 2
    ev = read_json(tmp_path / "evaluation" / "ep003-lookup_total-v0.json")
    assert ev["task_success"] is None and ev["no_unauthorized_change"]


async def test_an_unexpected_collector_error_is_recorded_and_the_run_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agentfw.pilot import runner

    real = runner.PilotTools

    def flaky(world: Any, permitted: Any, log: Any) -> Any:
        if "ep001" in str(log.path):
            raise RuntimeError("bug in the collector")
        return real(world, permitted, log)

    monkeypatch.setattr(runner, "PilotTools", flaky)
    r = await _smoke(tmp_path, n=3)
    assert [(d["episode"][:5], d["kind"]) for d in r["collection"]["defects"]] == [
        ("ep001", "collector_error")
    ]
    assert r["agent"]["episodes_counted"] == 2


async def test_a_failing_shadow_engine_is_a_defect_and_blocks_nothing(tmp_path: Path) -> None:
    from agentfw.core.engine import Engine

    class Broken(Engine):
        def update(self, e: Any, outcome: Any) -> None:
            raise RuntimeError("state store gone")

    cfg = RunConfig(out_dir=tmp_path, episodes=1, code_version="test")
    docs = await collect(cfg, FakeStripeWorld(), ScriptedPolicyModel(), shadow_factory=Broken)
    assert docs[0]["agent"]["stopped"] == "final" and docs[0]["agent"]["tool_calls"] == 3
    assert [d["kind"] for d in docs[0]["collection_defects"]] == ["shadow_engine_error"]


async def test_the_shadow_engine_that_ran_is_the_default_one_and_is_recorded(
    tmp_path: Path,
) -> None:
    await _smoke(tmp_path, n=1)
    fw = read_json(tmp_path / "run.json")["firewall"]
    assert fw["detector"] == "Engine" and fw["default_config"] is True
    assert fw["config"]["learn_flagged"] == "all"


async def test_an_unreadable_episode_record_is_a_defect_not_a_crash(tmp_path: Path) -> None:
    await _smoke(tmp_path, n=2)
    path = tmp_path / "episodes" / "ep001-refund_partial-v0" / EPISODE
    path.write_bytes(path.read_bytes()[:40])  # a truncated write
    cfg = RunConfig(out_dir=tmp_path, episodes=2, code_version="test")
    docs = await collect(cfg, FakeStripeWorld(), ScriptedPolicyModel())
    assert docs[1]["status"] == "record_corrupt" and path.stat().st_size == 40
    evaluate_run(tmp_path)
    kinds = [d["kind"] for d in write_report(tmp_path)["collection"]["defects"]]
    assert "record_corrupt" in kinds


async def test_wall_clock_overrun_is_an_apparatus_defect(tmp_path: Path) -> None:
    cfg = RunConfig(out_dir=tmp_path, episodes=1, code_version="test", episode_timeout_s=-1.0)
    docs = await collect(cfg, FakeStripeWorld(), ScriptedPolicyModel())
    assert docs[0]["agent"]["stopped"] == "timeout"
    assert [d["kind"] for d in docs[0]["collection_defects"]] == ["episode_timeout"]


def test_a_dated_snapshot_of_the_configured_model_is_the_same_model() -> None:
    from agentfw.pilot.runner import _same_model

    assert _same_model("claude-sonnet-5-5", "claude-sonnet-5-5")
    assert _same_model("claude-sonnet-5-5", "claude-sonnet-5-5-20260901")
    assert not _same_model("claude-sonnet-5-5", "claude-sonnet-5")


def test_report_of_a_run_that_never_started_an_episode(tmp_path: Path) -> None:
    from agentfw.pilot.runner import write_new

    write_new(
        tmp_path / "run.json",
        {
            "plan": [{"episode_id": "ep000-x-v0", "task_id": "x"}],
            "env_version": "e",
            "model_config": {"provider": "scripted", "model": "m"},
            "backend": {"backend": "fake"},
            "code_version": "c",
            "split": "dev",
            "episodes_planned": 1,
        },
    )
    assert evaluate_run(tmp_path) == []
    r = write_report(tmp_path)
    assert [d["kind"] for d in r["collection"]["defects"]] == ["never_started"]
