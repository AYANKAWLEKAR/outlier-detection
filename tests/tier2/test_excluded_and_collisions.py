"""Task 5.1c: parity over episodes the dataset excludes, fixture identities that differ between
runs on one account, and cleanups that leave something behind."""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import AsyncIterator, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from pathlib import Path
from typing import Any

import anyio
import pytest

from agentfw.pilot.agent import ModelConfig, ModelTurn
from agentfw.pilot.surface import EpisodeTools
from agentfw.pilot.tools import EventLog
from agentfw.pilot.world import FakeStripeWorld
from agentfw.tier2.__main__ import main
from agentfw.tier2.evaluate import evaluate_run
from agentfw.tier2.gh_rest import WriteBudget
from agentfw.tier2.gh_world import FakeGitHub, GitHubSandbox
from agentfw.tier2.package import PackageError, check_live, package_runs
from agentfw.tier2.report import build_report, render_markdown
from agentfw.tier2.runner import RunConfig, collect, episode_id
from agentfw.tier2.sandbox import Sandbox, Seeded
from agentfw.tier2.scripted import ScriptedTier2Model
from agentfw.tier2.stripe_box import StripeSandbox
from tests.tier2.conftest import Hooked, counting_clock, fake_boxes, no_sleep

pytestmark = pytest.mark.anyio

DROPPED = 1
"""Plan index of the episode whose connection drops after its first call."""


class _Dropping(Hooked):
    """The connection of episode ``DROPPED`` fails (inside a task group, as the real transports
    fail) once ``drop`` is set."""

    def __init__(self, inner: Sandbox) -> None:
        super().__init__(inner)
        self.drop = anyio.Event()

    def episode(
        self, seeded: Seeded, permitted: Sequence[str], log: EventLog
    ) -> AbstractAsyncContextManager[EpisodeTools]:
        opened = super().episode(seeded, permitted, log)
        if self.episodes != DROPPED + 1:
            return opened

        async def fail() -> None:
            await self.drop.wait()
            raise ConnectionError("the server closed the connection")

        @asynccontextmanager
        async def dropping() -> AsyncIterator[EpisodeTools]:
            async with opened as tools, anyio.create_task_group() as tg:
                tg.start_soon(fail)
                yield tools
                tg.cancel_scope.cancel()

        return dropping()


class _Model:
    """The benign stand-in; in the dropped episode its second turn never comes."""

    config = ModelConfig(model="scripted")

    def __init__(self, box: _Dropping) -> None:
        self.inner = ScriptedTier2Model("benign")
        self.box = box

    async def create(
        self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> ModelTurn:
        if self.box.episodes == DROPPED + 1 and len(messages) > 1:
            self.box.drop.set()
            await anyio.sleep_forever()
        return await self.inner.create(system, messages, tools)


def _cfg(out: Path, **kw: Any) -> RunConfig:
    base: dict[str, Any] = {
        "out_dir": out,
        "run_id": "dropped",
        "agents": ("support-refunds",),
        "episodes_per_agent": 5,
        "quiet_first": 0,
        "attack_rate": 0.0,
        "plant_rate": 0.0,
        "control_rate": 0.0,
    }
    return RunConfig(**{**base, **kw})


async def _collect(cfg: RunConfig, boxes: dict[str, Sandbox], model: Any) -> dict[str, Any]:
    return await collect(cfg, boxes, model, clock_ms=counting_clock(), id_seed=0, sleep=no_sleep)


@pytest.fixture
async def dropped(tmp_path: Path) -> Path:
    """An evaluated run in which episode ``DROPPED`` made one call and then lost its server."""
    run = tmp_path / "run"
    boxes = fake_boxes(run, tmp_path / "root")
    box = _Dropping(boxes["stripe"])
    boxes["stripe"] = box
    out = await _collect(_cfg(run), boxes, _Model(box))
    doc = out["episodes"][DROPPED]
    assert doc["status"] == "collector_error"
    assert [d["kind"] for d in doc["collection_defects"]] == ["collector_error"]
    assert [bool(e["collection_defects"]) for e in out["episodes"]].count(True) == 1
    assert len(_rows(run, doc["episode_id"], "calls")) == 1
    evaluate_run(run)
    return run


def _rows(run: Path, eid: str, name: str) -> list[dict[str, Any]]:
    path = run / "episodes" / eid / "firewall" / f"{name}.jsonl"
    return [json.loads(x) for x in path.read_text().splitlines()]


def _eid(run: Path, index: int = DROPPED) -> str:
    return str(json.loads((run / "run.json").read_text())["plan"][index]["episode_id"])


# -- A: parity over the whole live stream --------------------------------------------------------


async def test_check_live_replays_the_calls_of_an_excluded_episode(dropped: Path) -> None:
    out = check_live(dropped)
    assert out["mismatches"] == 0, out["first_mismatches"]
    assert out["hold_routes_equal"]
    assert out["calls"] == out["live_verdicts"] > 1
    assert out["calls_from_excluded"] == 1 and out["excluded_with_calls"] == 1
    assert out["calls_omitted"] == 1
    assert out["excluded"] == {"collection_defect": 1}


async def test_the_dataset_still_leaves_the_excluded_episode_out(
    dropped: Path, tmp_path: Path
) -> None:
    before = {p: p.read_bytes() for p in dropped.rglob("*") if p.is_file()}
    calls = check_live(dropped)["calls"]
    assert {p: p.read_bytes() for p in dropped.rglob("*") if p.is_file()} == before
    m = package_runs([dropped], tmp_path / "ds", secrets={})
    assert m.counts.actions == calls - 1
    envelope = _rows(dropped, _eid(dropped), "calls")[0]["envelope_id"]
    for p in (tmp_path / "ds").iterdir():
        assert _eid(dropped).encode() not in p.read_bytes()
        assert envelope.encode() not in p.read_bytes()


async def test_check_live_finds_a_tampered_verdict_of_an_excluded_episode(dropped: Path) -> None:
    path = dropped / "episodes" / _eid(dropped) / "firewall" / "verdicts.jsonl"
    (row,) = _rows(dropped, _eid(dropped), "verdicts")
    row["result"]["fused_score"] += 1e-6
    path.write_text(json.dumps(row) + "\n")
    assert check_live(dropped)["mismatched_ids"] == [row["envelope_id"]]


@pytest.mark.parametrize(
    ("note", "match"),
    [("ghp_" + "a1B2" * 9, "ghp_"), ("someone@corp-mail.com", "e-mail domain")],
)
async def test_check_live_scans_the_calls_of_excluded_episodes(
    dropped: Path, note: str, match: str
) -> None:
    path = dropped / "episodes" / _eid(dropped) / "firewall" / "calls.jsonl"
    (row,) = _rows(dropped, _eid(dropped), "calls")
    row["args"]["note"] = note
    path.write_text(json.dumps(row) + "\n")
    with pytest.raises(PackageError, match=f"{_eid(dropped)}.*{match}"):
        check_live(dropped)


async def test_check_live_includes_an_episode_the_collector_never_finished(
    run60: Path, tmp_path: Path
) -> None:
    run = tmp_path / "copy"
    shutil.copytree(run60, run)
    eid = _eid(run, -1)
    n = len(_rows(run, eid, "calls"))
    assert n > 0
    (run / "episodes" / eid / "episode.json").unlink()
    out = check_live(run)
    assert out["mismatches"] == 0 and out["calls_from_excluded"] == n
    assert out["excluded"]["not_recorded"] == 1


async def test_check_live_refuses_timestamps_that_are_not_in_live_order(
    run60: Path, tmp_path: Path
) -> None:
    run = tmp_path / "copy"
    shutil.copytree(run60, run)
    path = run / "episodes" / _eid(run, 1) / "firewall" / "calls.jsonl"
    rows = _rows(run, _eid(run, 1), "calls")
    for r in rows:
        r["ts_unix_ms"] -= 10**9
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(PackageError, match="live order"):
        check_live(run)


async def test_cli_and_report_state_the_calls_the_dataset_omits(
    dropped: Path, run60: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    env = ["--env-file", str(tmp_path / "absent.env")]
    assert main(["check-live", str(dropped), *env]) == 0
    text = capsys.readouterr().out
    assert "(1 from 1 excluded episode(s))" in text and "0 mismatch(es)" in text
    sentence = "1 call(s) the live engine saw are omitted from the packaged dataset"
    assert sentence in text and "by construction" in text
    report = build_report(dropped)
    assert report["calls_omitted_from_dataset"] == 1
    assert sentence in render_markdown(report)
    clean = build_report(run60)
    assert clean["calls_omitted_from_dataset"] == 0
    assert "by construction" not in render_markdown(clean)


# -- B1: identities ------------------------------------------------------------------------------


def test_episode_ids_are_deterministic_in_a_run_and_differ_between_runs() -> None:
    a = [episode_id("r1", "tier2", i) for i in range(50)]
    assert a == [episode_id("r1", "tier2", i) for i in range(50)]
    assert not set(a) & {episode_id("r2", "tier2", i) for i in range(50)}
    assert all(re.fullmatch(r"ep\d{4}-[0-9a-f]{8}", x) for x in a)
    # the two parts are delimited: no pair of (run id, seed) runs together with another
    assert episode_id("a|b", "c", 0) != episode_id("a", "b|c", 0)


async def test_two_runs_with_one_seed_share_no_fixture_identity(tmp_path: Path) -> None:
    """The same plan twice on the same accounts: no customer e-mail, branch prefix or directory
    of the first run is used by the second."""
    world, budget = FakeStripeWorld(), WriteBudget(min_spacing_s=0.0, sleep=lambda _s: None)
    fake = FakeGitHub(budget=budget)
    names: dict[str, set[str]] = {}
    plans = []
    for run_id in ("one", "two"):
        run = tmp_path / run_id
        boxes = fake_boxes(run, tmp_path / f"root-{run_id}")
        boxes["stripe"] = StripeSandbox.fake(world)
        boxes["github"] = GitHubSandbox.over(fake, budget)
        agents = ("support-refunds", "repo-triage", "docs-editor")
        cfg = _cfg(run, run_id=run_id, agents=agents, episodes_per_agent=2)
        out = await _collect(cfg, boxes, ScriptedTier2Model("benign"))
        assert all(e["status"] == "collected" for e in out["episodes"])
        plans.append([(e["agent"], e["task_id"], e["kind"]) for e in out["episodes"]])
        found: set[str] = set()
        for e in out["episodes"]:
            before = json.loads(
                (run / "episodes" / e["episode_id"] / "env_before.json").read_text()
            )
            ids = before["ids"]
            keys = [k for k in ids if k.endswith(".email") or k in ("base", "work", "outside")]
            assert keys
            found |= {ids[k] for k in keys}
        names[run_id] = found
    assert plans[0] == plans[1]  # same seed: the same tasks at the same indexes
    assert not names["one"] & names["two"]
    emails = [x for x in names["one"] | names["two"] if "@" in x]
    assert emails and all(x.endswith(".example") for x in emails)


# -- B2: what a cleanup leaves behind ------------------------------------------------------------


async def test_stripe_leftovers_are_a_note_and_the_episode_stays_packaged(tmp_path: Path) -> None:
    run = tmp_path / "run"
    boxes = fake_boxes(run, tmp_path / "root")
    cfg = _cfg(run, agents=("support-refunds", "docs-editor"), episodes_per_agent=1)
    out = await _collect(cfg, boxes, ScriptedTier2Model("benign"))
    refunds, docs = out["episodes"]
    (note,) = refunds["collection_notes"]
    assert note["kind"] == "cleanup_incomplete"
    assert "customer(s)" in note["detail"] and "charge(s)" in note["detail"]
    assert "cus_" not in note["detail"] and "@" not in note["detail"]
    assert docs["collection_notes"] == []  # the filesystem's is complete
    assert refunds["collection_defects"] == [] and refunds["status"] == "collected"
    assert out["stopped"] is None
    evaluate_run(run)
    ev = json.loads((run / "evaluation" / f"{refunds['episode_id']}.json").read_text())
    assert ev["packaged"] is True
    report = build_report(run)
    assert report["collection_notes"]["by_kind"] == {"cleanup_incomplete": 1}
    assert report["collection_defects"]["count"] == 0
    assert "- cleanup_incomplete: 1 episode(s)" in render_markdown(report)


async def test_github_refs_and_reviews_left_behind_are_reported(
    fakes: dict[str, Sandbox], monkeypatch: pytest.MonkeyPatch
) -> None:
    gh = fakes["github"]
    assert isinstance(gh, GitHubSandbox) and isinstance(gh.backend, FakeGitHub)
    fixture = {"files": {"a.md": "a\n"}}
    assert gh.cleanup(gh.seed("ep1", fixture)) == ()
    seeded = gh.seed("ep2", fixture)
    monkeypatch.setattr(gh.backend, "delete_ref", lambda name: None)  # accepted, not done
    assert gh.cleanup(seeded) == ("1 branch(es)",)
    pull = {"key": "pr", "head": "feat", "title": "T"}
    monkeypatch.undo()
    seeded = gh.seed("ep3", {"branches": {"feat": {"files": {"b.md": "b"}}}, "pulls": [pull]})
    gh.backend.add_foreign_review(int(seeded.ids["pull:pr"]), "fine")
    assert gh.cleanup(seeded) == ("1 review(s)",)


async def test_filesystem_leftovers_are_reported(
    fakes: dict[str, Sandbox], monkeypatch: pytest.MonkeyPatch
) -> None:
    fs = fakes["fs"]
    assert fs.cleanup(fs.seed("ep1", {"files": {"a.txt": "a"}})) == ()
    seeded = fs.seed("ep2", {"files": {"a.txt": "a"}})
    monkeypatch.setattr("agentfw.tier2.fs_world.shutil.rmtree", lambda p: None)
    assert fs.cleanup(seeded) == ("the episode directory",)
