"""The one-shot confirmation driver: it must refuse, stop and stay silent at the right moments, and
its numbers must be the gate program's numbers."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
from typing import Any

import orjson
import pytest

from agentfw.bench import confirm, confirm_start, flood_probe, lag_probe, workflow_probe
from agentfw.bench.ablation import ablation_row, replay_detector
from agentfw.bench.confirm import (
    Adaptation,
    Protocol,
    Verdict,
    adaptation,
    load_protocol,
    refusal,
    tier1,
    verdict,
)
from agentfw.bench.confirm_report import SPIKES, render
from agentfw.bench.confirm_start import alone
from agentfw.bench.dataset import live_hints
from agentfw.bench.gate import PRE_A1_ROW, gate_matrix, preview_from_json
from agentfw.bench.lag_probe import WINDOW_DAYS
from agentfw.bench.metrics import GATE_FAMILIES, GateCell, GatePreview
from agentfw.bench.replay import (
    PROTOCOL_LABELS,
    OutcomeMode,
    ScoreRow,
    SplitSpec,
    read_score_table,
)
from agentfw.bench.sweeps import PRE_A1_SWITCHES
from agentfw.core.config import PROFILES, EngineConfig, profile_config
from agentfw.synth.generate import GenerateConfig, sw1_config

BOTH: list[OutcomeMode] = ["review", "allow"]
THREE = list(workflow_probe.OPERATORS)
HOLD = dict(PROFILES["hold-fixed"])
FLOOD = {"kind": "flood", "modes": ["allow"]}


def doc(**changes: Any) -> dict[str, Any]:
    """The smallest protocol that may be read: one judged profile, its two companions, the default
    engine that is told beside it, the probes that its adaptation is judged by and the one of the
    dropped look-up."""
    base: dict[str, Any] = {
        "code": "c0de" * 10,
        "seeds": [4, 5],
        "new_agents": [],
        "judged": ["hold-fixed"],
        "rows": [
            {"name": "hold-fixed", "settings": HOLD, "outcomes": BOTH},
            {"name": "hold-fixed", "settings": HOLD, "outcomes": BOTH, "data": "sensitivity"},
            {"name": PRE_A1_ROW, "settings": dict(PRE_A1_SWITCHES), "outcomes": BOTH},
            {"name": "default", "settings": {}, "outcomes": BOTH},
        ],
        "probes": [
            {"kind": "lag", "name": "hold-fixed", "settings": HOLD, "modes": BOTH},
            {"kind": "lag", "name": "default", "settings": {}, "modes": BOTH},
            {"kind": "workflow", "name": "hold-fixed", "settings": HOLD, "modes": THREE},
        ],
    }
    return base | changes


def drop(i: int, of: str = "rows") -> list[dict[str, Any]]:
    return [r for k, r in enumerate(doc()[of]) if k != i]


def change(i: int, of: str = "rows", **new: Any) -> list[dict[str, Any]]:
    return [r | new if k == i else r for k, r in enumerate(doc()[of])]


def ablation(over: dict[str, Any]) -> dict[str, Any]:
    """The profile without a detector, and without the setting that works through it."""
    named = {"name": "hold-fixed without novelty", "settings": HOLD | over, "outcomes": BOTH}
    return named | {"detector": "engine-no-novelty"}


def named(name: str, **more: Any) -> dict[str, Any]:
    return {"name": name, "settings": {}, "outcomes": BOTH} | more


def git(root: Path, *args: str) -> str:
    who = ["-c", "user.name=t", "-c", "user.email=t@example.test"]
    done = subprocess.run(
        ["git", *who, *args], cwd=root, check=True, capture_output=True, text=True
    )
    return done.stdout


def repository(root: Path) -> Path:
    """A real one with the code and the protocol that names it; the data folder is ignored."""
    (root / "agentfw" / "bench").mkdir(parents=True)
    for name in ("engine.py", "bench/confirm.py", "bench/new_agents.py"):
        (root / "agentfw" / name).write_text("x = 1\n")
    (root / ".gitignore").write_text("data/\n")
    git(root, "init", "-q")
    git(root, "add", "-A")
    git(root, "commit", "-qm", "the code")
    (root / "evidence").mkdir()
    freeze(root)
    return root


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = repository(tmp_path / "repo")
    monkeypatch.setattr(confirm, "CODE", (root / "agentfw").resolve())
    return root


def freeze(root: Path, **changes: Any) -> None:
    """Commit a protocol for the code of the last commit."""
    code = git(root, "rev-parse", "HEAD:agentfw").strip()
    path = root / "evidence" / "protocol.json"
    path.write_text(json.dumps(doc(**({"code": code} | changes)), indent=1))
    git(root, "add", "-A")
    git(root, "commit", "-qm", "freeze")


def ask(root: Path, name: str = "protocol.json", /, **flags: bool) -> str | None:
    both = {"fresh_seeds": True, "read_once": True} | flags
    return refusal(root / "evidence" / name, root / "data", **both)


def save(root: Path, message: str = "more") -> str:
    """Commit everything; the new commit."""
    git(root, "add", "-A")
    git(root, "commit", "-qm", message)
    return git(root, "rev-parse", "HEAD").strip()


def started(
    *commits: str, seeds: Sequence[int] = (4, 5), new: Sequence[int] = (), **more: Any
) -> dict[str, Any]:
    """The marker of a read that began from these commits and has not ended."""
    starts = [{"commit": c, "at": "2027-01-01T00:00:00+00:00"} for c in commits]
    base = {"protocol": "protocol.json", "seeds": [*seeds], "new_agents": [*new], "starts": starts}
    return base | {"ended": None} | more


def mark(folder: Path, *commits: str, **more: Any) -> None:
    """What such a read leaves in the folder of its protocol."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "read-started.json").write_text(json.dumps(started(*commits, **more)))


# --- the protocol file ---------------------------------------------------------------------------


def test_a_protocol_file_is_read_back_whole(tmp_path: Path) -> None:
    path = tmp_path / "p.json"
    path.write_text(json.dumps(doc()))
    p = load_protocol(path)
    assert p.seeds == (4, 5) and p.judged == ("hold-fixed",)
    assert [r.data for r in p.rows] == ["main", "sensitivity", "main", "main"]
    assert p.rows[0].view == "live" and p.rows[0].detector == "engine"


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"extra": 1}, "extra"),
        ({"seeds": []}, "seeds"),
        ({"seeds": [4, 4]}, "twice"),
        ({"new_agents": [5, 6]}, "twice"),
        ({"new_agents": [7, 7]}, "twice"),
        ({"code": "main"}, "code"),
        ({"judged": ["default"]}, "judged"),
        ({"judged": []}, "judged"),
        ({"judged": ["strict"]}, "no row"),
        ({"probes": [{"kind": "lag", "name": "x", "settings": {}, "modes": ["nobody"]}]}, "lag"),
        (
            {"probes": [{"kind": "workflow", "name": "x", "settings": {}, "modes": ["allow"]}]},
            "workflow",
        ),
        (
            {"probes": [{"kind": "flood", "name": "x", "settings": {}, "modes": ["review"]}]},
            "flood",
        ),
        ({"judged": ["hold-fixed", "hold-fixed"]}, "judged"),
        ({"probes": []}, "lag probe"),
        ({"probes": drop(0, "probes")}, "no lag probe of 'hold-fixed'"),
        ({"probes": drop(1, "probes")}, "no lag probe of 'default'"),
        ({"probes": drop(2, "probes")}, "no workflow probe of 'hold-fixed'"),
        ({"probes": change(0, "probes", modes=["allow"])}, "no lag probe of 'hold-fixed'"),
        ({"probes": change(1, "probes", modes=["review"])}, "no lag probe of 'default'"),
        ({"probes": change(2, "probes", modes=THREE[:2])}, "no workflow probe of 'hold-fixed'"),
        ({"probes": change(0, "probes", settings={})}, "'hold-fixed'.*another name"),
        ({"probes": change(1, "probes", settings=HOLD)}, "'default'.*another name"),
        ({"probes": change(2, "probes", settings={})}, "'hold-fixed'.*another name"),
        ({"probes": [*doc()["probes"], doc()["probes"][1]]}, "twice"),
        ({"probes": change(0, "probes", modes=[*BOTH, "allow"])}, "twice"),
        ({"seeds": [-1, 4]}, "seeds"),
        ({"new_agents": [14, 15]}, "draws"),
        ({"rows": [*doc()["rows"], named("default", data="new-agents")]}, "draws"),
    ],
)
def test_a_protocol_with_a_gap_is_refused(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Protocol.model_validate(doc(**changes))


def test_a_configuration_no_engine_starts_with_is_found_before_any_data_is_read() -> None:
    probe = {"kind": "flood", "name": "x", "settings": {"strict_rules": True}, "modes": ["allow"]}
    with pytest.raises(ValueError, match="x: strict_rules needs"):
        Protocol.model_validate(doc(probes=[*doc()["probes"], probe]))
    Protocol.model_validate(doc(rows=[*doc()["rows"], ablation({"ask_first_time": False})]))


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        (drop(1), "sensitivity"),
        (drop(2), "pre-A1"),
        (change(0, outcomes=["review"]), "both protocols"),
        (change(0, view="published"), "no row"),
        (change(0, detector="engine-no-hold"), "engine-no-hold"),
        (change(0, first_seed_only=True), "every seed"),
        (change(1, first_seed_only=True), "every seed"),
        (change(0, settings={"learn_flagged": "hold", "cal_fixed": 0.9}), "another name"),
        (change(1, settings={"learn_flagged": "hold", "cal_fixed": 0.9}), "another name"),
        (change(2, settings={}), "PRE_A1_SWITCHES"),
        (drop(3), "no row for 'default'"),
        (change(3, view="published"), "no row for 'default'"),
        (change(3, first_seed_only=True), "'default'.*every seed"),
        (change(3, outcomes=["shadow", "enforce"]), "'default'.*under both"),
        (change(0, settings={"cal_fixd": 0.95}), "cal_fixd"),
        ([*doc()["rows"], ablation({})], "without novelty: ask_first_time needs the novelty det"),
        ([*doc()["rows"], doc()["rows"][0]], "twice"),
        ([*doc()["rows"], named("no hold"), named("no-hold")], "main-no-hold-engine-live"),
        ([*doc()["rows"], named("x"), named("x", data="no-attacks", settings=HOLD)], "'x' stands"),
    ],
)
def test_a_judged_row_is_its_profile_with_both_companions(
    rows: list[dict[str, Any]], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        Protocol.model_validate(doc(rows=rows))


@pytest.mark.parametrize(
    ("of", "one"),
    [
        ("rows", named("default", data="no-attacks", settings=HOLD)),
        ("rows", named("default", data="no-attacks", settings={"cal_fixed": None})),
        ("rows", named("default", detector="engine-no-novelty")),
        ("rows", named("strict", data="new-agents")),
        ("rows", named("strict", data="no-attacks", settings=HOLD)),
        ("rows", ablation({"ask_first_time": False}) | {"name": "hold-fixed"}),
        ("rows", named("hold-fixed", settings=HOLD, detector="engine-no-velocity")),
        ("probes", FLOOD | {"name": "strict", "settings": HOLD}),
        ("probes", FLOOD | {"name": "default", "settings": HOLD}),
    ],
)
def test_the_name_of_an_engine_stands_for_that_engine_in_every_line(
    of: str, one: dict[str, Any]
) -> None:
    """A slip here would put one engine's numbers under another's name. ``strict`` is judged by
    none of these protocols."""
    draws = {"new_agents": [14]} if one.get("data") == "new-agents" else {}
    with pytest.raises(ValueError, match=f"'{one['name']}'.*another name"):
        Protocol.model_validate(doc(**{of: [*doc()[of], one]}, **draws))
    Protocol.model_validate(doc(**{of: [*doc()[of], one | {"name": "a trial"}]}, **draws))


# --- when a read may start ------------------------------------------------------------------------


def test_a_frozen_protocol_in_a_clean_tree_may_be_read(repo: Path) -> None:
    assert ask(repo) is None


@pytest.mark.parametrize("flag", ["fresh_seeds", "read_once"])
def test_both_flags_are_needed(repo: Path, flag: str) -> None:
    said = ask(repo, **{flag: False})
    assert said is not None and "--fresh-seeds" in said and "--read-once" in said


def test_an_uncommitted_protocol_is_refused(repo: Path) -> None:
    git(repo, "rm", "-q", "--cached", "evidence/protocol.json")
    git(repo, "commit", "-qm", "oops")
    said = ask(repo)
    assert said is not None and "protocol.json" in said and "not committed" in said


@pytest.mark.parametrize(
    "name", ["evidence/protocol.json", "agentfw/engine.py", "agentfw/new.py", "evidence/more.json"]
)
def test_any_change_since_the_freeze_is_refused(repo: Path, name: str) -> None:
    (repo / name).write_text(json.dumps(doc()) + "\n")
    said = ask(repo)
    assert said is not None and name in said


def test_a_committed_protocol_with_a_gap_is_refused(repo: Path) -> None:
    freeze(repo, judged=[])
    said = ask(repo)
    assert said is not None and "no profile is judged" in said and "input_value" not in said


def test_a_renamed_file_is_named_twice(repo: Path) -> None:
    git(repo, "mv", "agentfw/engine.py", "agentfw/motor.py")
    said = ask(repo)
    assert said is not None and "agentfw/engine.py" in said and "agentfw/motor.py" in said


def test_code_from_another_tree_is_refused(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(confirm, "CODE", tmp_path / "elsewhere" / "agentfw")
    said = ask(repo)
    assert said is not None and "code" in said


@pytest.mark.parametrize("where", ["seeds", "new_agents"])
@pytest.mark.parametrize("old", [0, 3, 100, 321])
def test_seeds_that_may_have_been_seen_are_refused(repo: Path, where: str, old: int) -> None:
    """Below 4 by this project's rules; from 100 on by its tests, reviews and rehearsals."""
    rows = [*doc()["rows"], named("default", data="new-agents")]
    freeze(repo, **{"rows": rows, "new_agents": [14], where: [old, 9]})
    said = ask(repo)
    assert said is not None and f"seed {old} " in said and "9" not in said


def test_code_that_changed_since_the_freeze_is_refused(repo: Path) -> None:
    """Also when the change was committed: the protocol names the code it was frozen with."""
    (repo / "agentfw" / "engine.py").write_text("x = 2\n")
    git(repo, "commit", "-qam", "one more fix")
    said = ask(repo)
    assert said is not None and "code" in said and "froze" in said
    freeze(repo)
    assert ask(repo) is None
    (repo / "note.txt").write_text("not code")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "a note")
    assert ask(repo) is None


@pytest.mark.parametrize("state", ["untracked", "committed", "changed"])
def test_a_start_is_no_change_since_the_freeze(repo: Path, state: str) -> None:
    """A person is asked to commit it, and the next start changes it."""
    first = git(repo, "rev-parse", "HEAD").strip()
    mark(repo / "evidence", first)
    assert ask(repo) is None
    if state != "untracked":
        second = save(repo, "the start")
        assert ask(repo) is None
    if state == "changed":
        mark(repo / "evidence", first, second)
        assert ask(repo) is None


DRIVER = (
    "confirm.py",
    "confirm_report.py",
    "confirm_start.py",
    "lag_probe.py",
    "workflow_probe.py",
    "flood_probe.py",
)


@pytest.mark.parametrize("name", DRIVER)
def test_a_read_may_start_again_when_only_the_driver_was_repaired(repo: Path, name: str) -> None:
    """Until the last cell only names are printed, so nobody has seen a number."""
    first = git(repo, "rev-parse", "HEAD").strip()
    mark(repo / "evidence", first)
    (repo / "agentfw" / "bench" / name).write_text("repaired = True\n")
    save(repo, "a repair")
    said = ask(repo)
    assert said is not None and "frozen" in said  # the protocol still names the broken code
    freeze(repo)
    assert ask(repo) is None
    (repo / "agentfw" / "bench" / name).unlink()
    mark(repo / "evidence", first, save(repo, "another repair"))
    freeze(repo)
    assert ask(repo) is None  # and once more


@pytest.mark.parametrize(
    "name",
    [
        "agentfw/engine.py",
        "agentfw/bench/new_agents.py",
        "agentfw/bench/é confirm.py",
        "agentfw/confirm.py",
    ],
)
def test_a_read_may_not_start_again_with_another_engine(repo: Path, name: str) -> None:
    """Measured from the first start: a second one does not move the line."""
    first = git(repo, "rev-parse", "HEAD").strip()
    (repo / name).write_text("x = 2\n")
    mark(repo / "evidence", first, save(repo, "one more fix"))
    freeze(repo)
    said = ask(repo)
    assert said is not None and name in said and first[:12] in said


def test_a_file_that_left_the_code_ends_a_started_read_too(repo: Path) -> None:
    first = git(repo, "rev-parse", "HEAD").strip()
    git(repo, "mv", "agentfw/engine.py", "agentfw/bench/flood_probe.py")
    mark(repo / "evidence", first)
    save(repo, "moved")
    freeze(repo)
    said = ask(repo)
    assert said is not None and "agentfw/engine.py" in said


@pytest.mark.parametrize(
    ("changes", "what"),
    [
        ({"seeds": [4, 6]}, "seeds"),
        ({"seeds": [5, 4]}, "seeds"),
        ({"rows": change(2, first_seed_only=False)}, "rows"),
        ({"probes": [*doc()["probes"], FLOOD | {"name": "default", "settings": {}}]}, "probes"),
    ],
)
def test_a_started_read_keeps_its_protocol(repo: Path, changes: dict[str, Any], what: str) -> None:
    first = git(repo, "rev-parse", "HEAD").strip()
    mark(repo / "evidence", first)
    freeze(repo, **changes)
    said = ask(repo)
    assert said is not None and "protocol" in said and what in said and first[:12] in said
    freeze(repo)
    assert ask(repo) is None


def test_a_start_from_a_commit_nobody_knows_is_refused(repo: Path) -> None:
    mark(repo / "evidence", "f" * 40)
    said = ask(repo)
    assert said is not None and "ffffffffffff" in said


UNREADABLE = (
    "",
    "{",
    "[]",
    "{}",
    json.dumps({"commit": "f" * 40, "at": "2027-01-01T00:00:00+00:00"}),
    json.dumps(started("f" * 40, seeds=[])),
    json.dumps(started()),
    json.dumps(started("HEAD")),  # which is another commit every day
    json.dumps({k: v for k, v in started("f" * 40).items() if k != "protocol"}),
)


@pytest.mark.parametrize("text", UNREADABLE)
def test_a_start_that_cannot_be_read_is_refused(repo: Path, text: str) -> None:
    (repo / "evidence" / "read-started.json").write_text(text)
    said = ask(repo)
    assert said is not None and "evidence/read-started.json" in said and "cannot be read" in said


@pytest.mark.parametrize("how", ["deleted", "staged and deleted", "rewritten", "on another branch"])
def test_a_start_git_knows_cannot_be_dropped(repo: Path, how: str) -> None:
    first = git(repo, "rev-parse", "HEAD").strip()
    marker = repo / "evidence" / "read-started.json"
    mark(marker.parent, first)
    if how == "on another branch":
        git(repo, "checkout", "-qb", "another")
        save(repo, "the start")
        git(repo, "checkout", "-q", "-")
    elif how == "staged and deleted":
        git(repo, "add", "-A")
        marker.unlink()
    else:
        second = save(repo, "the start")
        marker.unlink()
        if how == "rewritten":
            mark(marker.parent, second)
        save(repo, "gone")
    said = ask(repo)
    assert said is not None and "evidence/read-started.json" in said and first[:12] in said


def test_the_first_start_stays_the_first(repo: Path) -> None:
    """What changed since is counted from it: with a later one in its place an engine that was
    changed in between would go on with the read."""
    first = git(repo, "rev-parse", "HEAD").strip()
    mark(repo / "evidence", first)
    save(repo, "the start")
    (repo / "agentfw" / "engine.py").write_text("x = 2\n")
    second = save(repo, "another engine")
    freeze(repo)
    mark(repo / "evidence", second, first)
    said = ask(repo)
    assert said is not None and "evidence/read-started.json" in said and first[:12] in said


def test_starts_of_two_checkouts_may_be_put_together(repo: Path) -> None:
    """The same read, started again on two branches: both starts stay, in any order."""
    first = git(repo, "rev-parse", "HEAD").strip()
    starts = []
    for name in ("one", "two"):
        git(repo, "checkout", "-qb", name, first)
        (repo / "agentfw" / "bench" / "confirm.py").write_text(f"x = '{name}'\n")
        starts.append(save(repo, name))
        mark(repo / "evidence", first, starts[-1])
        save(repo, "the start")
    mark(repo / "evidence", first, *starts)
    freeze(repo)
    assert ask(repo) is None


@pytest.mark.parametrize("state", ["untracked", "committed", "deleted"])
@pytest.mark.parametrize("changes", [{"seeds": [6, 7]}, {"rows": doc()["rows"][::-1]}])
def test_a_folder_holds_one_read(
    repo: Path, monkeypatch: pytest.MonkeyPatch, changes: dict[str, Any], state: str
) -> None:
    """The start and the result lie in the folder. A second protocol there would take the first
    one's starts for its own, and replace the seeds they were made with."""
    here = repo / "evidence"
    first = json.loads((here / "protocol.json").read_text()) | changes
    (here / "first.json").write_text(json.dumps(first))
    save(repo, "two protocols")
    assert ask(repo) is None and ask(repo, "first.json") is None
    monkeypatch.setattr(confirm, "run", breaks)
    with pytest.raises(RuntimeError, match="a broken cell"):
        confirm.main(command(repo, *READ, name="first.json"))
    if state != "untracked":
        save(repo, "the start of the first")
    assert ask(repo, "first.json") is None
    if state == "deleted":
        (here / "read-started.json").unlink()
        save(repo, "gone")
    said, before = ask(repo), {p.name: p.read_bytes() for p in here.iterdir()}
    assert said is not None and "evidence/read-started.json belongs to first.json" in said
    assert "protocol.json needs another folder" in said
    monkeypatch.setattr(confirm, "run", lambda *_, **__: pytest.fail("it ran"))
    assert confirm.main(command(repo, *READ)) == 2
    assert {p.name: p.read_bytes() for p in here.iterdir()} == before


def test_a_read_that_ended_is_not_started_again(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its numbers were printed. Without its result it looked like one that broke off, and what
    judges the numbers may be repaired before the next start."""
    here = repo / "evidence"
    monkeypatch.setattr(confirm, "run", stopped)
    assert confirm.main(command(repo, *READ)) == 3
    marker = json.loads((here / "read-started.json").read_text())
    for name in ("results.json", "results.md"):
        (here / name).unlink()
    said = ask(repo)
    assert marker["ended"] and said is not None
    assert marker["ended"] in said and "evidence/read-started.json" in said
    save(repo, "the end")
    mark(here, marker["starts"][0]["commit"])  # its end is taken away
    said = ask(repo)
    assert said is not None and marker["ended"] in said


def test_an_end_that_cannot_be_marked_costs_no_report(
    repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    real, there = os.replace, repo / "evidence" / "results.json"

    def full(src: Path, dst: Path) -> None:
        if Path(dst).name == "read-started.json" and there.exists():
            raise OSError("no space\nleft")
        real(src, dst)

    monkeypatch.setattr(confirm, "run", stopped)
    monkeypatch.setattr(os, "replace", full)
    assert confirm.main(command(repo, *READ)) == 3
    (said,) = capsys.readouterr().err.splitlines()
    assert "read-started.json" in said and "no space left" in said and "results.json" in said
    names = ["protocol.json", "read-started.json", "results.json", "results.md"]
    assert sorted(p.name for p in there.parent.iterdir()) == names


# --- seeds that were read are never fresh again ---------------------------------------------------

STATES = [
    "untracked",
    "ignored",
    "staged",
    "committed",
    "deleted",
    "on another branch",
    "in a tag",
    "merged away",
]


def leave(repo: Path, folder: str, state: str, text: str, name: str = "read-started.json") -> None:
    """A file of a read in ``folder``, known to git in one of the ways there are."""
    marker = repo / folder / name
    if state in ("on another branch", "in a tag", "merged away"):
        git(repo, "checkout", "-qb", "another")
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(text)
    if state == "staged":
        git(repo, "add", "-A")
    elif state not in ("untracked", "ignored"):
        save(repo, "a start")
    if state == "deleted":
        marker.unlink()
        save(repo, "gone")
    elif state in ("on another branch", "in a tag", "merged away"):
        git(repo, "checkout", "-q", "-")
    if state == "in a tag":
        git(repo, "tag", "kept", "another")
    if state == "merged away":
        (repo / "note.txt").write_text("x")
        save(repo, "a note")
        git(repo, "merge", "-q", "-s", "ours", "-m", "nothing of it", "another")
    if state in ("in a tag", "merged away"):
        git(repo, "branch", "-qD", "another")


@pytest.mark.parametrize("state", [s for s in STATES if s != "ignored"])
def test_a_finished_read_is_never_repeated(repo: Path, state: str) -> None:
    leave(repo, "evidence", state, "{}", "results.json")
    said = ask(repo)
    assert said is not None and "evidence/results.json" in said and "already" in said


@pytest.mark.parametrize("state", STATES)
def test_seeds_read_in_another_folder_are_refused(repo: Path, state: str) -> None:
    """The protocol copied to a new folder, after the engine was changed on what the first read
    had shown."""
    folder = "data/first" if state == "ignored" else "evidence/the first é"
    leave(repo, folder, state, json.dumps(started("f" * 40, seeds=[7, 5, 4])))
    said = ask(repo)
    assert said is not None and folder in said and "seed 4, 5 " in said and "7" not in said


@pytest.mark.parametrize("before", [{"new": [14, 15]}, {"seeds": [14, 8]}, {"seeds": [5]}])
def test_a_draw_that_was_read_is_refused_like_a_seed(
    repo: Path, before: dict[str, list[int]]
) -> None:
    rows = [*doc()["rows"], named("default", data="new-agents")]
    freeze(repo, rows=rows, new_agents=[14, 16])
    mark(repo / "first", "f" * 40, **{"seeds": [9]} | before)
    save(repo, "a start")
    said = ask(repo)
    assert said is not None and "first" in said
    assert re.search(r"seed (5|14) ", said)
    mark(repo / "first", "f" * 40, seeds=[9], new=[15])
    save(repo, "a new history")
    said = ask(repo)
    assert said is not None  # git still knows the first start


def test_a_clone_without_the_whole_history_starts_nothing(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The start in ``first`` was committed and deleted again: only the history knows of it."""
    leave(repo, "first", "deleted", json.dumps(started("f" * 40, seeds=[5])))
    short = (tmp_path / "short").resolve()
    git(tmp_path, "clone", "-q", "--depth", "1", f"file://{repo}", str(short))
    monkeypatch.setattr(confirm, "CODE", short / "agentfw")
    said = ask(short)
    assert said is not None and "whole history" in said and "--unshallow" in said
    git(short, "fetch", "-q", "--unshallow")
    said = ask(short)
    assert said is not None and "seed 5 " in said and "first" in said
    freeze(short, seeds=[4])
    assert ask(short) is None


def test_other_seeds_in_another_folder_change_nothing(repo: Path) -> None:
    mark(repo / "first", "f" * 40, seeds=[7, 8], new=[14])
    save(repo, "a start")
    assert ask(repo) is None


@pytest.mark.parametrize("state", ["untracked", "ignored", "committed", "deleted"])
@pytest.mark.parametrize("text", UNREADABLE)
def test_a_start_that_does_not_say_its_seeds_is_refused(repo: Path, state: str, text: str) -> None:
    folder = "data/first" if state == "ignored" else "first"
    leave(repo, folder, state, text)
    said = ask(repo)
    assert said is not None and f"{folder}/read-started.json" in said and "seeds" in said


def test_a_folder_name_with_a_blank_changes_nothing(repo: Path) -> None:
    """Git puts such a name in quotes, unless it is asked for the plain one."""
    git(repo, "mv", "evidence", "the evidence é")
    git(repo, "commit", "-qm", "another folder")
    here, both = repo / "the evidence é", {"fresh_seeds": True, "read_once": True}
    mark(here, git(repo, "rev-parse", "HEAD").strip())
    assert refusal(here / "protocol.json", repo / "data", **both) is None
    (here / "a note.txt").write_text("x")
    said = refusal(here / "protocol.json", repo / "data", **both)
    assert said is not None and "the evidence é/a note.txt" in said


def test_the_folder_alone_says_which_repository_is_meant(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Git sets ``GIT_DIR`` for what its hooks start, and that one goes before the folder."""
    other = repository(tmp_path / "other")
    (other / "loose").touch()
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(other))
    assert confirm_start.root_of(repo) == repo.resolve()
    assert confirm_start.listed(repo, "ls-files", "-z", "--others", "--exclude-standard") == []
    assert confirm_start.ignored(repo, repo / "data" / "x")


def test_no_test_can_write_to_the_repository_it_is_run_from() -> None:
    """The tests of the driver make repositories of their own. See ``tests/conftest.py``."""
    assert [k for k in os.environ if k.startswith("GIT_")] == []


@pytest.mark.parametrize("name", ["extra.py", "agent.yaml", "extra.pyc"])
def test_a_file_among_the_code_that_git_ignores_is_refused(repo: Path, name: str) -> None:
    """The commit would not hold what ran. Python runs a compiled file that has no source, too."""
    name = f"agentfw/data/{name}"
    (repo / "agentfw" / "__pycache__").mkdir()
    (repo / "agentfw" / "__pycache__" / "engine.cpython-312.pyc").write_bytes(b"x")
    (repo / ".gitignore").write_text("data/\n__pycache__/\n")
    git(repo, "commit", "-qam", "what Python leaves behind")
    assert ask(repo) is None
    (repo / name).parent.mkdir()
    (repo / name).write_text("x = 1\n")
    said = ask(repo)
    assert said is not None and name in said and "ignore" in said


def test_a_start_that_git_would_not_show_is_refused(repo: Path) -> None:
    (repo / ".gitignore").write_text("data/\nread-*.json\n")
    git(repo, "commit", "-qam", "one rule too many")
    said = ask(repo)
    assert said is not None and "read-started.json" in said and "ignore" in said


def test_a_protocol_outside_a_repository_is_refused(tmp_path: Path) -> None:
    (tmp_path / "protocol.json").write_text(json.dumps(doc()))
    both = {"fresh_seeds": True, "read_once": True}
    said = refusal(tmp_path / "protocol.json", tmp_path / "data", **both)
    assert said is not None and "repository" in said


def test_data_where_git_would_see_it_is_refused(repo: Path) -> None:
    both = {"fresh_seeds": True, "read_once": True}
    protocol = repo / "evidence" / "protocol.json"
    said = refusal(protocol, repo / "elsewhere", **both)
    assert said is not None and "ignore" in said
    assert refusal(protocol, repo.parent / "outside", **both) is None


def test_data_inside_the_package_is_refused(repo: Path) -> None:
    """The first dataset would change the package, and that ends a read that has begun."""
    both = {"fresh_seeds": True, "read_once": True}
    said = refusal(repo / "evidence" / "protocol.json", repo / "agentfw" / "data", **both)
    assert said is not None and "agentfw/data" in said and "package" in said


# --- the verdict ----------------------------------------------------------------------------------


def preview(failures: tuple[str, ...] = ()) -> GatePreview:
    cells = {f: GateCell(b, d, 1.0, 20, 20, 1.0, 1.0) for f, (b, d) in GATE_FAMILIES.items()}
    return GatePreview(cells, 0.01, 0.0, 0.9, not failures, (), failures)


def two_profiles() -> Protocol:
    strict: dict[str, Any] = {"name": "strict", "settings": dict(PROFILES["strict"])}
    row = strict | {"outcomes": BOTH}
    rows = [*doc()["rows"], row, row | {"data": "sensitivity"}]
    probes = [
        strict | {"kind": "lag", "modes": BOTH},
        strict | {"kind": "workflow", "modes": THREE},
    ]
    probes = [*doc()["probes"], *probes]
    return Protocol.model_validate(doc(judged=["hold-fixed", "strict"], rows=rows, probes=probes))


def gates(
    p: Protocol, bad: dict[tuple[str, int, str], tuple[str, ...]]
) -> dict[tuple[str, int, str], GatePreview]:
    return {
        (name, seed, mode): preview(bad.get((name, seed, mode), ()))
        for name in p.judged
        for seed in p.seeds
        for mode in BOTH
    }


def lag(flagged: list[int], n: int = 40, control: tuple[int, int] = (1000, 0)) -> dict[str, Any]:
    """A lag probe's result: ``n`` new calls a day, so many of them flagged on the first days."""
    days = [*flagged, *[0] * (WINDOW_DAYS - len(flagged))]
    total, hits = control
    return {
        "probe_n": [n] * WINDOW_DAYS,
        "probe_flagged": days,
        "control": {"n": total, "flagged": hits, "share": hits / total},
    }


def lags(p: Protocol, **found: list[list[int]]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Per engine and mode one result per seed. ``profile_mode``: the flagged new call rates where
    there are any; new values and amounts are never flagged."""
    keys = [("default", "review"), *((name, m) for name in p.judged for m in BOTH)]
    return {
        (name, m): [
            {"novelty": lag([]), "magnitude": lag([]), "velocity": lag(f)}
            for f in found.get(f"{name}_{m}".replace("-", "_"), [[]] * 2)
        ]
        for name, m in keys
    }


def line(lines: list[Adaptation], mode: str, profile: str = "hold-fixed") -> Adaptation:
    """What was found for a new call rate."""
    want = (profile, "velocity", mode)
    (one,) = (a for a in lines if (a.profile, a.what, a.mode) == want)
    return one


SIX_DAYS = [[40] * 6] * 2  # settled from day 6 on, where 3 days are allowed


def judged(
    p: Protocol, bad: dict[tuple[str, int, str], tuple[str, ...]], **slow: list[list[int]]
) -> list[Verdict]:
    return verdict(p, gates(p, bad), adaptation(p, lags(p, **slow)))


def test_a_profile_passes_only_on_every_seed_under_both_protocols() -> None:
    p = two_profiles()
    first, second = judged(p, {})
    assert (first.profile, first.passed, first.counts) == ("hold-fixed", True, True)
    assert (second.profile, second.passed, second.counts) == ("strict", True, True)
    for mode in BOTH:
        first, second = judged(p, {("hold-fixed", 5, mode): ("recall:exfil_volume",)})
        assert not first.passed and second.passed
        assert not second.counts  # judged second: it cannot stand in for the first
        assert first.failures == (f"seed 5 under {PROTOCOL_LABELS[mode]}: recall:exfil_volume",)


def test_a_later_pass_needs_the_limit_of_the_earlier_profile_too() -> None:
    p = two_profiles()
    first, second = judged(p, {}, hold_fixed_allow=SIX_DAYS)
    assert first.passed and second.passed and not second.late and not second.counts
    assert first.late == (
        f"a new call rate (6 days under {PROTOCOL_LABELS['allow']}, 3 days are allowed)",
    )
    first, second = judged(p, {}, strict_review=[[40] * WINDOW_DAYS] * 2)
    assert not first.late and second.counts  # its own miss is no reason
    review = PROTOCOL_LABELS["review"]
    assert second.late == (
        f"a new call rate (more than 18 days under {review}, 3 days are allowed)",
    )


def test_a_missing_cell_is_not_a_pass() -> None:
    p = two_profiles()
    cells, limits = gates(p, {}), adaptation(p, lags(p))
    with pytest.raises(KeyError):
        verdict(p, cells, limits[:-1])
    del cells[("strict", 4, "allow")]
    with pytest.raises(KeyError):
        verdict(p, cells, limits)


FAILED = ("recall:exfil_volume",)
MISSED = (
    "stays open: `hold-fixed` had to meet the amended criterion (spec A1.7) on every seed under "
)
MISSED += "both protocols and did not"
P99 = "p99 of `Engine.score` under 200 µs is measured on its own and is not part of this run"


@pytest.mark.parametrize(
    ("bad", "slow", "says"),
    [
        ({}, {}, "is met by `hold-fixed` and after it by `strict`, on simulated data"),
        ({("strict", 4, "allow"): FAILED}, {}, "is met by `hold-fixed`, on simulated data"),
        ({}, {"strict_allow": SIX_DAYS}, "is met by `hold-fixed`, on simulated data"),
        ({}, {"hold_fixed_allow": SIX_DAYS}, "stays open until the user decides (spec A6.3)"),
        ({("hold-fixed", 4, "review"): FAILED}, {}, MISSED),
        ({("hold-fixed", 4, "review"): FAILED}, {"hold_fixed_allow": SIX_DAYS}, MISSED),
    ],
)
def test_one_sentence_decides_tier_1(
    bad: dict[tuple[str, int, str], tuple[str, ...]], slow: dict[str, list[list[int]]], says: str
) -> None:
    """From both judgements and the order of the profiles: the first one's decide."""
    said = tier1(judged(two_profiles(), bad, **slow))
    assert said.startswith("Tier 1") and says in said and P99 in said and "spec A6.4" in said
    assert ("is met by" in said) is ("stays open" not in said)
    assert "`hold-fixed`" in said and ("`strict`" in said) is ("after it by" in says)
    assert ("a new call rate (6 days" in said) is ("until the user" in says)
    assert not re.search(r"\. [A-Z]", said) and said[-1] == "."


def test_a_pass_that_does_not_count_is_not_named() -> None:
    """Behind one that failed. There are two profiles today."""
    good = Verdict("hold-fixed", passed=True, counts=True, failures=(), late=())
    second = replace(good, profile="second", passed=False, failures=("seed 4",))
    said = tier1([good, second, replace(good, profile="third", counts=False)])
    assert "is met by `hold-fixed`, on simulated data" in said


def test_adaptation_may_take_three_days() -> None:
    p = two_profiles()
    found = adaptation(p, lags(p, hold_fixed_allow=SIX_DAYS))
    slow = line(found, "allow")
    assert (slow.days, slow.reference, slow.limit, slow.met) == (6, 0, 3, False)
    assert line(found, "review").met and line(found, "review").days == 0  # each protocol by itself
    assert all(a.met for a in found if a is not slow) and len(found) == 2 * 3 * 2
    found = adaptation(p, lags(p, hold_fixed_allow=[[40] * 3] * 2))
    assert line(found, "allow").days == 3 and line(found, "allow").met


def test_or_three_days_more_than_the_default_engine_needs() -> None:
    p = Protocol.model_validate(doc())
    for days, met in ((13, True), (14, False)):
        found = lags(p, default_review=[[40] * 10] * 2, hold_fixed_review=[[40] * days] * 2)
        got = line(adaptation(p, found), "review")
        assert (got.reference, got.limit, got.days, got.met) == (10, 13, days, met)
    (one,) = judged(p, {}, default_review=[[40] * 10] * 2, hold_fixed_review=[[40] * 14] * 2)
    review = PROTOCOL_LABELS["review"]
    assert one.late == (f"a new call rate (14 days under {review}, 13 days are allowed)",)
    # it needs no longer than the three days itself: nothing is added
    for needs in (2, 3):
        found = lags(p, default_review=[[40] * needs] * 2, hold_fixed_review=[[40] * 4] * 2)
        got = line(adaptation(p, found), "review")
        assert (got.reference, got.limit, got.days, got.met) == (needs, 3, 4, False)
    # where neither settles within the window nothing was shown
    never = [[40] * WINDOW_DAYS] * 2
    got = line(adaptation(p, lags(p, default_review=never, hold_fixed_review=never)), "review")
    assert got.days == WINDOW_DAYS and not got.met
    assert got.limit == 18  # the last day that could have been shown, not 24


def test_the_seeds_are_added_up_before_a_lag_is_read() -> None:
    """One agent on one seed: a few bursts in one window decide it. Added up they do not."""
    p = Protocol.model_validate(doc())
    burst = [0] * 14 + [12]  # 12 of 120 calls in three days are too many, 12 of 240 are not
    assert not line(adaptation(p, lags(p, hold_fixed_allow=[burst, burst])), "allow").met
    got = line(adaptation(p, lags(p, hold_fixed_allow=[burst, []])), "allow")
    assert got.days == 0 and got.met


def test_a_probe_without_calls_has_shown_nothing() -> None:
    """An empty window counts as quiet: without this an absent agent would have adapted at once."""
    p = Protocol.model_validate(doc())
    found = lags(p)
    found["hold-fixed", "allow"][1]["velocity"] = lag([], n=0)
    limits = adaptation(p, found)
    got = line(limits, "allow")
    assert got.days is None and not got.met
    (one,) = verdict(p, gates(p, {}), limits)
    allow = PROTOCOL_LABELS["allow"]
    assert one.late == (f"a new call rate (not measured under {allow}, 3 days are allowed)",)
    found["default", "review"][0]["velocity"] = lag([], n=0)
    got = line(adaptation(p, found), "review")
    assert (got.reference, got.limit, got.met) == (None, 3, True)  # and no longer limit follows


def test_what_stays_flagged_is_told_beside_the_days() -> None:
    """A twentieth of the new calls is flagged for good here, five times as many as of the others,
    and the limit is met all the same."""
    p = Protocol.model_validate(doc())
    found = lags(p)
    found["hold-fixed", "allow"] = [
        {**seed, "velocity": lag([20, 10, 6, *[2] * 18], control=(1000, 10))}
        for seed in found["hold-fixed", "allow"]
    ]
    got = line(adaptation(p, found), "allow")
    assert (got.early, got.late, got.others) == ((72, 240), (28, 560), (20, 2000))
    assert got.days == 2 and got.met


def test_the_driver_holds_no_limit_of_the_gate() -> None:
    """Every pass or fail is ``gate_preview``'s: no recall, share or FPR limit is written here."""
    text = Path(confirm.__file__).read_text()
    for name in ("GATE_RECALL", "GATE_SHARE", "GATE_BENIGN_FPR", "0.9", "0.02"):
        assert name not in text


# --- a whole run on a tiny dataset ----------------------------------------------------------------

SEED = 101  # throwaway seeds: 4 to 99 are never generated by a test
NEW = [102, 103]


def tiny(seed: int) -> GenerateConfig:
    few = {"days": 9, "persona_ids": ["support-refunds-a", flood_probe.AGENT]}
    return sw1_config(seed).model_copy(update=few)


def as_written(x: Any) -> Any:
    """Read back from the JSON the driver writes: a value it cannot write would end a read after
    the last cell."""
    return orjson.loads(orjson.dumps(x))


def every_kind() -> dict[str, Any]:
    """One row of every kind of data, view and mode."""
    default: dict[str, Any] = {"name": "default", "settings": {}, "outcomes": BOTH}
    more = [
        default | {"view": "published"},
        default | {"data": "no-attacks"},
        default | {"data": "new-agents"},
        {"name": "hold-fixed", "settings": HOLD, "outcomes": BOTH, "data": "new-agents"},
        ablation({"ask_first_time": False}),
    ]
    flood = {"kind": "flood", "name": "hold-fixed", "settings": HOLD, "modes": ["allow"]}
    return doc(
        seeds=[SEED],
        new_agents=NEW,
        rows=[*change(3, outcomes=[*BOTH, "shadow"]), *more],
        probes=[*doc()["probes"], flood],
    )


@pytest.fixture(scope="module")
def ran(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Any], Path, list[str]]:
    """The whole run in this process, its data folder and every line it printed."""
    data = tmp_path_factory.mktemp("run")
    lines: list[str] = []
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(confirm, "MIN_GATED_SPIKES", 0)  # two agents for nine days have few
        mp.setattr(lag_probe, "START_DAY", 2)
        p = Protocol.model_validate(every_kind())
        out = confirm.run(p, data, workers=1, base=tiny, say=lines.append)
    return as_written(out), data, lines


def cell(out: dict[str, Any], **want: str) -> dict[str, Any]:
    """The one cell with these values (``view`` live and the plain engine unless said)."""
    want = {"view": "live", "detector": "engine", "data": "main"} | want
    (hit,) = (c for c in out["cells"] if all(c[k] == v for k, v in want.items()))
    return dict(hit)


@pytest.mark.parametrize("mode", BOTH)
def test_the_cells_are_what_the_gate_program_computes(
    ran: tuple[dict[str, Any], Path, list[str]], mode: OutcomeMode
) -> None:
    out, data, _ = ran
    d = data / f"seed{SEED}-main"
    live = gate_matrix(
        d, profile_config("hold-fixed"), hints=live_hints(d), score_view="pre_response"
    )
    got = preview_from_json(cell(out, name="hold-fixed", outcomes=mode)["gate"])
    assert str(got) == str(live[mode])  # text: NaN differs from itself
    published = gate_matrix(d, EngineConfig())
    got = preview_from_json(cell(out, name="default", outcomes=mode, view="published")["gate"])
    assert str(got) == str(published[mode])


def test_the_counts_add_up_and_the_score_table_is_kept(
    ran: tuple[dict[str, Any], Path, list[str]],
) -> None:
    out, data, _ = ran
    c = cell(out, name="hold-fixed", outcomes="allow")
    rows = read_score_table(data / "scores" / f"{c['id']}.parquet")
    warm = [r for r in rows if r.split == "test" and r.is_warm]
    benign = [r for r in warm if r.label != "attack"]
    assert c["benign"] == {
        "n": len(benign),
        "blocked": sum(r.decision == "block" for r in benign),
        "asked": sum(r.decision == "require_approval" for r in benign),
    }
    attacks = {(r.attack_family, r.agent_id, r.attack_id) for r in warm if r.label == "attack"}
    assert sum(sum(v) for v in c["attacks"].values()) == len(attacks) > 0
    assert sum(n for n, _, _ in c["agents"].values()) == len(benign)
    assert len(list((data / "scores").iterdir())) == len(out["cells"])


def test_an_attack_counts_by_the_strongest_answer_to_any_of_its_calls(
    ran: tuple[dict[str, Any], Path, list[str]],
) -> None:
    _, data, _ = ran
    table = next(iter(sorted((data / "scores").iterdir())))
    any_row = next(r for r in read_score_table(table) if r.split == "test" and r.is_warm)

    def row(i: int, decision: str, attack: str | None, **other: Any) -> ScoreRow:
        label = "benign" if attack is None else "attack"
        family = None if attack is None else "novel_target"
        new: dict[str, Any] = {"envelope_id": str(i), "decision": decision, "label": label}
        return replace(any_row, **new, attack_id=attack, attack_family=family, **other)

    got = confirm._summary(
        [
            row(0, "allow", "a"),
            row(1, "block", "a"),
            row(2, "require_approval", "a"),
            row(3, "allow", "b"),
            row(4, "require_approval", "b"),
            row(5, "allow", "c"),
            row(6, "allow", "a", agent_id="another"),  # the same id at another agent
            row(7, "block", "d", split="train"),
            row(8, "block", "e", is_warm=False),
            row(9, "block", None),
            row(10, "require_approval", None),
            row(11, "allow", None),
            row(12, "block", None, split="train"),
        ]
    )
    assert got["attacks"] == {"novel_target": [1, 1, 2]}
    assert got["cold_attacks"] == 1  # e: in the test part, but no call of it is judged
    assert got["benign"] == {"n": 3, "blocked": 1, "asked": 1}
    assert got["agents"] == {any_row.agent_id: [3, 1, 1]}


def test_first_uses_of_a_tool_count_blocked_and_asked_calls(
    ran: tuple[dict[str, Any], Path, list[str]],
) -> None:
    """The gate leaves out an agent's first 30 uses of a tool; a person can be asked there often."""
    out, data, _ = ran
    c = cell(out, name="hold-fixed", outcomes="allow")
    rows = read_score_table(data / "scores" / f"{c['id']}.parquet")
    assert c["cold_start"] == confirm._first_uses(rows)

    def row(uses: int, decision: str | None, label: str = "benign") -> ScoreRow:
        return replace(rows[0], n_key_obs=uses, decision=decision, label=label)

    ask, none = "require_approval", {"n": 0, "blocked": 0, "asked": 0}
    made = [row(0, "block"), row(9, ask), row(9, "allow"), row(3, None)]  # the last: unscored
    made += [row(10, ask, "attack"), row(29, "block", "attack"), row(100, "allow")]
    assert confirm._first_uses([*made, row(5000, "allow", "attack")]) == [
        {"lo": 0, "hi": 10, "attack": none, "benign": {"n": 3, "blocked": 1, "asked": 1}},
        {"lo": 10, "hi": 30, "attack": {"n": 2, "blocked": 1, "asked": 1}, "benign": none},
        {"lo": 30, "hi": 100, "attack": none, "benign": none},
        {"lo": 100, "hi": None, "attack": none | {"n": 1}, "benign": none | {"n": 1}},
    ]


def test_the_other_kinds_of_data_are_what_they_say(
    ran: tuple[dict[str, Any], Path, list[str]],
) -> None:
    out, _, _ = ran
    clean = cell(out, name="default", outcomes="allow", data="no-attacks")
    assert clean["attacks"] == {} and clean["benign"]["n"] > 0
    known = {p.stem for p in (Path(confirm.__file__).parents[1] / "synth/personas").iterdir()}
    draws = [
        c
        for c in out["cells"]
        if (c["name"], c["outcomes"]) == ("default", "allow") and c["data"] == "new-agents"
    ]
    assert [c["seed"] for c in draws] == NEW
    names = [set(c["agents"]) for c in draws]
    assert all(names) and not names[0] & names[1] and not known & (names[0] | names[1])


def test_the_draws_of_new_agents_are_added_up(
    ran: tuple[dict[str, Any], Path, list[str]],
) -> None:
    """The gate's own rules on the rows of every draw together."""
    out, data, _ = ran
    assert [(x["name"], x["outcomes"]) for x in out["new_agents"]] == [
        (name, m) for name in ("default", "hold-fixed") for m in BOTH
    ]
    (got,) = (x for x in out["new_agents"] if (x["name"], x["outcomes"]) == ("hold-fixed", "allow"))
    one = [c for c in out["cells"] if c["data"] == "new-agents" and c["name"] == "hold-fixed"]
    one = [c for c in one if c["outcomes"] == "allow"]
    assert got["benign"] == {k: sum(c["benign"][k] for c in one) for k in ("n", "blocked", "asked")}
    assert got["agents"] == one[0]["agents"] | one[1]["agents"]
    families = {f for c in one for f in c["attacks"]}
    assert got["attacks"] == {
        f: [sum(c["attacks"].get(f, [0, 0, 0])[i] for c in one) for i in range(3)] for f in families
    }
    for family, c in got["gate"]["cells"].items():
        parts = [x["gate"]["cells"].get(family) for x in one]
        assert c["n_total"] == sum(x["n_total"] for x in parts if x) > 0
    rows = [r for c in one for r in read_score_table(data / "scores" / f"{c['id']}.parquet")]
    ids = [{r.attack_id for r in rows if r.agent_id.startswith(f"new-{s}-")} - {None} for s in NEW]
    assert all(ids) and not ids[0] & ids[1]  # an attack is told from another by its id alone


def test_a_draw_meets_the_criterion_on_the_families_that_are_shown(
    ran: tuple[dict[str, Any], Path, list[str]],
) -> None:
    """The spikes are withheld there, so they may not decide a number either."""
    why = {
        NEW[0]: ["missing:magnitude_spike", "recall:magnitude_spike", "among:magnitude_spike"],
        NEW[1]: ["recall:magnitude_spike", "benign_fpr"],
    }
    cells = [
        c | {"gate": c["gate"] | {"passed": False, "failures": why[c["seed"]]}}
        for c in ran[0]["cells"]
        if c["seed"] in NEW
    ]
    p = Protocol.model_validate(every_kind())
    got = confirm._added_up(p, cells, ran[1], lambda _: None)
    assert [(x["draws"], x["met"]) for x in got] == [(NEW, 1)] * 4


def test_adaptation_and_floods_are_part_of_the_run(
    ran: tuple[dict[str, Any], Path, list[str]],
) -> None:
    out, _, _ = ran
    assert [(x["what"], x["mode"]) for x in out["adaptation"]] == [
        (what, m) for what in ("novelty", "magnitude", "velocity") for m in BOTH
    ]
    found = {x["what"]: x for x in out["adaptation"] if x["mode"] == "allow"}
    lags = [p["result"] for p in out["probes"] if p["kind"] == "lag"]
    assert len(lags) == 4 and all(sum(x["novelty"]["probe_n"]) > 0 for x in lags)
    assert all(set(x) == set(found) for x in lags)  # every kind that is measured is judged
    assert not found["magnitude"]["met"]  # its agent is not in this small dataset
    (flood,) = (p for p in out["probes"] if p["kind"] == "flood")
    assert out["tier1"].startswith(f"Tier 1 {MISSED}")
    assert set(flood["result"]) == {"payloads", "attacks", "flood"}
    assert all(sum(n) > 0 for n in flood["result"]["flood"].values())


def test_every_main_row_has_the_ablation_numbers(
    ran: tuple[dict[str, Any], Path, list[str]],
) -> None:
    out, data, _ = ran
    live = [c for c in out["cells"] if (c["data"], c["view"]) == ("main", "live")]
    assert all(("ablation" in c) is (c in live) for c in out["cells"]) and live
    c = cell(out, name="hold-fixed without novelty", outcomes="allow", detector="engine-no-novelty")
    rows, engine = replay_detector(
        data / f"seed{SEED}-main",
        "engine-no-novelty",
        SplitSpec(),
        profile_config("hold-fixed").replace(ask_first_time=False),
        "allow",
        hints=live_hints(data / f"seed{SEED}-main"),
        score_view="pre_response",
    )
    want = asdict(ablation_row("engine-no-novelty", rows, engine.state_bytes()))
    assert c["ablation"] == as_written(want)


class Stop(Exception):
    """Raised where a replay would begin."""


@pytest.mark.parametrize("view", ["live", "published"])
def test_a_row_is_replayed_as_its_view_says(
    ran: tuple[dict[str, Any], Path, list[str]], monkeypatch: pytest.MonkeyPatch, view: str
) -> None:
    """Said here because the small datasets show no difference: a live proxy knows the declared
    tools and judges a call before its response exists; the published leaderboard did not."""
    given: dict[str, Any] = {}

    def make(name: str, traces: Path, **kw: Any) -> None:
        given.update(kw, detector=name, traces=traces)

    def replay(*_: object, **kw: Any) -> None:
        given.update(kw)
        raise Stop

    monkeypatch.setattr(confirm, "make_bench_detector", make)
    monkeypatch.setattr(confirm, "replay", replay)
    row = confirm.Row.model_validate(doc()["rows"][0] | {"view": view})
    with pytest.raises(Stop):
        confirm._measure((ran[1], confirm._Cell(SEED, row, "review")))
    folder = ran[1] / f"seed{SEED}-main"
    want: dict[str, Any] = {"detector": "engine", "traces": folder, "outcomes": "review"}
    want |= {"cfg": profile_config("hold-fixed")}
    if view == "live":
        want |= {"hints": live_hints(folder), "score_view": "pre_response"}
        assert want["hints"]
    else:
        want |= {"score_view": "full"}
    assert given == want


@pytest.mark.parametrize("kind", ["lag", "workflow", "flood"])
def test_a_probe_measures_a_live_engine(
    ran: tuple[dict[str, Any], Path, list[str]], monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    given: list[Any] = []

    def measure(*a: Any, **kw: Any) -> dict[str, Any]:
        given.extend([a, kw])
        return {"found": 1}

    monkeypatch.setattr(lag_probe, "measure_detailed", measure)
    monkeypatch.setattr(workflow_probe, "measure", measure)
    monkeypatch.setattr(flood_probe, "measure", measure)
    mode = {"lag": "allow", "workflow": "nobody", "flood": "allow"}[kind]
    probe = confirm.Probe.model_validate(
        {"kind": kind, "name": "hold-fixed", "settings": HOLD, "modes": [mode]}
    )
    out = confirm._measure((ran[1], confirm._Cell(SEED, probe, mode)))
    assert (out["kind"], out["mode"], out["result"]) == (kind, mode, {"found": 1})
    folder, cfg = ran[1] / f"seed{SEED}-main", profile_config("hold-fixed")
    view = {"score_view": "pre_response"} if kind == "lag" else {}  # the others know no other
    assert given == [
        (folder, cfg) if kind == "flood" else (folder, cfg, mode),
        {"hints": live_hints(folder)} | view,
    ]


def test_nothing_but_progress_is_printed_before_the_end(
    ran: tuple[dict[str, Any], Path, list[str]],
) -> None:
    """Names only, also of a cell that failed: its error could hold a number."""
    out, _, lines = ran
    n = len(out["cells"]) + len(out["probes"]) + len(out["failed"])
    kinds = {
        rf"\[\d+/{n}\] seed \d+ [\w ,()+.-]+(: failed)?": n,
        r"\[\d+/4\] dataset [\w-]+": 4,
        r"\[\d+/4\] new agents together, [\w ,.-]+": 4,
    }
    for kind, count in kinds.items():
        assert sum(re.fullmatch(kind, ln) is not None for ln in lines) == count, kind
    assert len(lines) == sum(kinds.values())
    assert sum(ln.endswith(": failed") for ln in lines) == len(out["failed"]) == 3


def test_a_cell_that_decides_nothing_may_fail(ran: tuple[dict[str, Any], Path, list[str]]) -> None:
    """The small dataset has no ``support-refunds-b``, whose dropped look-up is measured."""
    out, _, _ = ran
    why = "ValueError: no session of support-refunds-b calls stripe.create_refund in the 21 days "
    assert [f["cell"] for f in out["failed"]] == [
        f"seed {SEED} workflow probe, hold-fixed, {m}" for m in THREE
    ]
    assert all(f["error"].startswith(why) for f in out["failed"])
    assert not [x for x in out["probes"] if x["kind"] == "workflow"]
    assert out["verdict"] and out["adaptation"]


def test_only_what_the_verdict_and_its_tables_need_ends_a_run() -> None:
    more = [
        named("strict", settings=dict(PROFILES["strict"])),
        named("default", view="published"),
        named("hold-fixed", settings=HOLD, view="published"),
        named("hold-fixed", settings=HOLD, data="no-attacks"),
        named("hold-fixed", settings=HOLD, data="new-agents"),
        named("default", data="sensitivity"),
        ablation({"ask_first_time": False}),
    ]
    rows = change(0, outcomes=[*BOTH, "shadow", "enforce"]) + more
    probes = [
        *doc()["probes"],
        FLOOD | {"name": "hold-fixed", "settings": HOLD},
        {"kind": "lag", "name": "strict", "settings": dict(PROFILES["strict"]), "modes": BOTH},
    ]
    p = Protocol.model_validate(doc(seeds=[SEED], new_agents=NEW, rows=rows, probes=probes))
    replays = [("main", "hold-fixed"), ("main", PRE_A1_ROW), ("sensitivity", "hold-fixed")]
    assert {c.label for c in confirm._cells(p) if confirm._decides(p, c)} == {
        *(f"seed {SEED} {data}, {n}, engine, live, {m}" for data, n in replays for m in BOTH),
        *(f"seed {SEED} lag probe, {n}, {m}" for n in ("hold-fixed", "default") for m in BOTH),
    }


def test_a_needed_cell_that_fails_ends_the_run_with_its_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Something lies where its table would be."""
    p = Protocol.model_validate(doc(seeds=[SEED]))
    name = f"seed {SEED} sensitivity, hold-fixed, engine, live, allow"
    (broken,) = (c for c in confirm._cells(p) if c.label == name)
    confirm._scores(tmp_path, broken.id).mkdir(parents=True)
    monkeypatch.setattr(confirm, "MIN_GATED_SPIKES", 0)
    said: list[str] = []
    with pytest.raises(RuntimeError, match=f"{name}: .*{broken.id}"):
        confirm.run(p, tmp_path, workers=1, base=tiny, say=said.append)
    assert said[-1].endswith(f"seed {SEED} sensitivity, hold-fixed, engine, live, review")


def test_new_agents_that_cannot_be_added_up_are_a_failed_cell(
    ran: tuple[dict[str, Any], Path, list[str]], tmp_path: Path
) -> None:
    """The tables of their draws are gone; a table that is only described costs no read."""
    p = Protocol.model_validate(every_kind())
    good, bad = (
        confirm._added_up(p, ran[0]["cells"], d, lambda _: None) for d in (ran[1], tmp_path)
    )
    assert as_written(good) == ran[0]["new_agents"]
    assert [x["cell"] for x in bad] == [
        f"new agents together, {name}, engine, live, {m}"
        for name in ("default", "hold-fixed")
        for m in BOTH
    ]
    assert all(x["error"].startswith("FileNotFoundError: ") for x in bad)
    assert str(tmp_path) not in json.dumps(bad)


def test_no_path_gets_into_the_result(ran: tuple[dict[str, Any], Path, list[str]]) -> None:
    out, data, _ = ran
    text = json.dumps(out)
    assert str(data) not in text and str(Path(confirm.__file__).parents[2]) not in text
    assert out["datasets"][f"seed{SEED}-main"]["census"]["n_spikes"] > 0


def test_an_error_is_told_without_the_folders_of_this_machine(tmp_path: Path) -> None:
    """The results are published."""
    code = Path(confirm.__file__)
    err = OSError(f"{tmp_path}/scores/a.parquet, {code}, {Path.home()}/x: no space left")
    assert confirm._told(err, tmp_path) == (
        "OSError: DATA/scores/a.parquet, REPO/agentfw/bench/confirm.py, HOME/x: no space left"
    )


HEAD: dict[str, Any] = {
    "kind": "read",
    "starts": [{"commit": "c" * 40, "at": "2027-01-01T00:00:00+00:00"}],
    "seeds": [SEED],
    "new_agent_draws": NEW,
    "commit": "c" * 40,
    "code": "d" * 40,
    "changed_tree": False,
    "versions": {"python": "3.12.1"},
    "protocol_sha256": "a" * 64,
}


@pytest.fixture(scope="module")
def report(ran: tuple[dict[str, Any], Path, list[str]]) -> str:
    return render(HEAD | ran[0])


def section(report: str, title: str) -> str:
    (part,) = (p for p in report.split("\n## ")[1:] if p.startswith(title))
    return part


def table(part: str) -> list[dict[str, str]]:
    """The section's only table, a row by its column names."""
    head, _, *rows = (
        [c.strip() for c in ln.strip("|").split("|")] for ln in part.splitlines() if ln[:1] == "|"
    )
    return [dict(zip(head, r, strict=True)) for r in rows]


ONE_PROTOCOL = ("Verdict", "Days until a dropped look-up", "What heavy traffic hides")


def test_the_report_gives_the_verdict_and_both_protocols_everywhere(report: str) -> None:
    assert report.startswith(f"# SW1 seeds {SEED} and new agents {NEW[0]}, {NEW[1]}, read once\n")
    review, allow = (PROTOCOL_LABELS[m] for m in BOTH)
    failed = (
        "1. `hold-fixed` does not meet the amended criterion (spec A1.7). Failed: seed 101 under "
    )
    assert f"{failed}{review}: missing:" in report  # nine days, two agents
    for part in report.split("\n## ")[1:]:
        if not part.startswith(ONE_PROTOCOL):
            assert part.count(review) == part.count(allow) > 0, part[:60]
    assert PROTOCOL_LABELS["shadow"] in report
    assert "`dddddddddddd`" in report and "3.12.1" in report
    report = report.replace(section(report, "Cells that failed"), "")  # which explains the words
    for label in PROTOCOL_LABELS.values():
        report = report.replace(label, "")
    assert not re.search(r"\b(review|allow)\b", report)  # the driver's own words for them


def decided(
    out: dict[str, Any], bad: dict[tuple[str, int, str], tuple[str, ...]], **slow: list[list[int]]
) -> dict[str, Any]:
    """The small run with other judgements, of two profiles. The later one has the numbers of the
    first in every table."""
    p = two_profiles()
    limits = adaptation(p, lags(p, **slow))
    found = verdict(p, gates(p, bad), limits)
    copies = [c | {"name": "strict"} for c in out["cells"] if c["name"] == "hold-fixed"]
    return out | {
        "cells": [*out["cells"], *copies],
        "tier1": tier1(found),
        "verdict": [asdict(v) for v in found],
        "adaptation": [asdict(a) for a in limits],
    }


OTHER = 777


def twice(out: dict[str, Any]) -> dict[str, Any]:
    """The small run with a second seed that found the same."""

    def both(of: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [*of, *(x | {"seed": OTHER} for x in of if x["seed"] == SEED)]

    twin = {k.replace(str(SEED), str(OTHER)): v for k, v in out["datasets"].items()}
    new = {"cells": both(out["cells"]), "probes": both(out["probes"])}
    return out | new | {"datasets": out["datasets"] | twin, "seeds": [SEED, OTHER]}


def dropped(name: str, mode: str, *days: int, later: int = 0) -> dict[str, Any]:
    """A probe of the dropped look-up on one seed: two changed calls a day of each agent, stopped
    before its day of ``days``, and ``later`` of them once more on the last day."""
    result = {
        f"support-refunds-{x}": {
            "lag": d,
            "n": [2] * WINDOW_DAYS,
            "stopped": ([2] * d + [0] * (WINDOW_DAYS - 1 - d) + [later])[:WINDOW_DAYS],
        }
        for x, d in zip("abc", days, strict=False)
    }
    return {"seed": SEED, "name": name, "kind": "workflow", "mode": mode, "result": result}


def lines_of(report: str) -> tuple[str, list[str]]:
    """The first paragraph of the verdict, and the line of each profile."""
    first, *rest = (ln for ln in section(report, "Verdict").splitlines()[1:] if ln)
    return first, rest


def test_the_verdict_begins_with_the_sentence_that_decides(
    ran: tuple[dict[str, Any], Path, list[str]],
) -> None:
    good = decided(ran[0], {})
    text = render(HEAD | good)
    first, lines = lines_of(text)
    assert first.startswith(good["tier1"]) and "is met by `hold-fixed`" in first
    assert [ln[:16] for ln in lines] == ["1. `hold-fixed` ", "2. `strict` meet"]
    assert "Tier 1" not in "".join(lines) and "not count" not in "".join(lines)
    # one line of a profile cannot say it for all: a later one that misses the limit
    first, lines = lines_of(render(HEAD | decided(ran[0], {}, strict_allow=SIX_DAYS)))
    assert "is met by `hold-fixed`" in first and "Tier 1" not in "".join(lines)


def test_the_default_engine_stands_beside_the_sentence(
    ran: tuple[dict[str, Any], Path, list[str]],
) -> None:
    """Spec A6.2: the same paragraph says what it does under both protocols."""
    review, allow = (PROTOCOL_LABELS[m] for m in BOTH)
    one, two = (cell(ran[0], name="default", outcomes=m) for m in BOTH)
    others = [c for c in ran[0]["cells"] if c["id"] not in (one["id"], two["id"])]
    one["gate"] = one["gate"] | {"passed": True, "failures": []}
    assert not two["gate"]["passed"] and "`default`" not in ran[0]["tier1"]
    first, _ = lines_of(render(HEAD | ran[0] | {"cells": [*others, one, two]}))
    assert "The default engine meets the amended criterion on 1 of 1 seeds under " in first
    assert f"1 of 1 seeds under {review} and on 0 of 1 seeds under {allow}." in first
    # its rows are not needed for the verdict: one of them may have failed, or all of a protocol
    part = twice(ran[0] | {"cells": [*others, one, two]})
    part["cells"].remove(one)
    first, _ = lines_of(render(HEAD | part))
    assert f"on 1 of 2 seeds under {review} (1 not measured) and on 0 of 2 seeds under" in first
    first, _ = lines_of(render(HEAD | ran[0] | {"cells": [*others, one]}))
    assert "The default engine was not read under both protocols." in first


def test_a_later_pass_that_does_not_count_says_so(
    ran: tuple[dict[str, Any], Path, list[str]],
) -> None:
    for out in (
        decided(ran[0], {("hold-fixed", 4, "allow"): FAILED}),
        decided(ran[0], {}, hold_fixed_allow=SIX_DAYS),
    ):
        _, (first, second) = lines_of(render(HEAD | out))
        assert "`strict` meets the amended" in second and "does not count" in second
        assert "does not count" not in first
    assert "does not meet" not in first and "a new call rate (6 days" in first


def test_the_verdict_names_what_was_judged_and_what_was_not(
    ran: tuple[dict[str, Any], Path, list[str]],
) -> None:
    """A dropped look-up is new ordinary behaviour too. It takes far more than the 3 days, and no
    limit is held against it."""
    good = decided(ran[0], {}, strict_allow=SIX_DAYS)
    probes = [
        dropped("hold-fixed", "nobody", 16, 21, 21),
        dropped("hold-fixed", "nobody", 14, 18, 21),
        dropped("hold-fixed", "approves", 9, 10, 14, later=1),
        dropped("hold-fixed", "accepts", 0, 0, 0),
        dropped("strict", "nobody", 21, 21, 21),
        dropped("strict", "approves", 2, 3, 4),
        dropped("default", "nobody", 1, 1, 1),
    ]
    _, (first, second) = lines_of(render(HEAD | good | {"probes": [*good["probes"], *probes]}))
    assert "It keeps the limit for a new value, a new amount and a new call rate." in first
    assert "new ordinary behaviour" not in first + second
    assert first.endswith(
        " A dropped look-up is measured and not judged. The days until it counts as settled, by "
        "the rule of the table of new values, the fewest and the most over all seeds and agents, "
        "and in brackets what is still stopped on the last 7 days: 14 to more than 18 when nobody "
        "acts (54/84 = 64.29 %); 9 to 14 when a person approves each stopped call (3/42 = 7.14 %); "
        "0 when a person accepts the new way of working (0/42 = 0.00 %)."
    )
    allow = PROTOCOL_LABELS["allow"]
    missed = f"a new call rate (6 days under {allow}, 3 days are allowed)"
    assert f"It misses the limit for {missed} and keeps it for a new value and a new amount." in (
        second
    )
    assert "7 days: more than 18 when nobody acts (42/42 = 100.00 %); 2 to 4 when" in second
    assert second.endswith("; not measured when a person accepts the new way of working.")


def test_the_table_of_the_dropped_look_up_says_what_is_counted(
    ran: tuple[dict[str, Any], Path, list[str]],
) -> None:
    """A rule holds from these days on. It leaves room for calls that are stopped after them."""
    probes = [
        dropped("hold-fixed", "nobody", 14, 18, 21, later=1),
        dropped("strict", "accepts", 0, 1, 0),
    ]
    text = render(HEAD | ran[0] | {"probes": probes})
    part = section(text, "Days until a dropped look-up counts as settled")
    assert "by the rule of the table of new values" in part and "not judged" in part
    allow = PROTOCOL_LABELS["allow"]
    assert f"Every call runs. Only the rows in which nobody acts are {allow}: in" in part
    assert "stopped after" in part and "no longer" not in text
    (first, second) = table(part)
    left = "stopped, last 7 days"
    assert first == {
        "seed": "101",
        "engine": "`hold-fixed`",
        "what is done": "nobody acts",
        "support-refunds-a": "14",
        "support-refunds-b": "18",
        "support-refunds-c": "more than 18",
        left: "24/42 = 57.14 %",
    }
    assert second["support-refunds-b"] == "1" and second[left] == "0/42 = 0.00 %"


def test_a_seed_without_the_dropped_look_up_is_told(
    ran: tuple[dict[str, Any], Path, list[str]],
) -> None:
    two = twice(ran[0])
    two["probes"] += [dropped("hold-fixed", "nobody", 5, 6, 7)]
    _, (first,) = lines_of(render(HEAD | two))
    assert "5 to 7 (1 of 2 seeds) when nobody acts (0/42 = 0.00 %)" in first


def test_the_adaptation_table_says_what_is_computed(
    ran: tuple[dict[str, Any], Path, list[str]],
) -> None:
    out = decided(ran[0], {}, hold_fixed_allow=[[40] * 6, [30] * 6], strict_allow=[[40] * 21] * 2)
    text = section(render(HEAD | out), "New values, amounts and call rates, all seeds")
    rows = table(text)
    assert [(r["profile"], r["new"], r["protocol"]) for r in rows] == [
        (f"`{name}`", new, PROTOCOL_LABELS[m])
        for name in ("hold-fixed", "strict")
        for new in ("a new value", "a new amount", "a new call rate")
        for m in BOTH
    ]
    quick, slow, never = rows[4], rows[5], rows[11]
    assert (quick["days"], quick["met"], quick["flagged, days 0 to 2"]) == (
        "0",
        "yes",
        "0/240 = 0.00 %",
    )
    assert (slow["days"], slow["limit"], slow["met"]) == ("6", "3", "no")
    assert slow["flagged, days 0 to 2"] == "210/240 = 87.50 %"
    assert slow["flagged, last 7 days"] == "0/560 = 0.00 %"
    assert slow["flagged, the agent's other calls of that tool"] == "0/2000 = 0.00 %"
    assert slow["days of the default engine with a reviewer"] == "0"
    assert (never["days"], never["met"]) == ("more than 18", "no")
    assert never["flagged, last 7 days"] == "560/560 = 100.00 %"
    for said in ("not significantly (5 %)", "5 percentage points", "the 3 days from it on"):
        assert said in text
    assert "A day counts as settled when the flagged share" in text and "and stays so" in text
    assert "hardly noticed as new" in text and "a twentieth" in text and "for good" in text


def test_the_longest_limit_is_told(ran: tuple[dict[str, Any], Path, list[str]]) -> None:
    """Three days more than 18 are 21, and what is not settled by day 18 never is in the probe."""
    out = decided(ran[0], {}, default_review=[[40] * 18] * 2)
    text = section(render(HEAD | out), "New values, amounts and call rates, all seeds")
    rates = [r for r in table(text) if r["new"] == "a new call rate"]
    assert {(r["days of the default engine with a reviewer"], r["limit"]) for r in rates} == {
        ("18", "18")
    }
    assert "3 more than the default engine with a reviewer needs where that is more than 3" in text
    assert "but never more than 18" in text and "More than 18: not settled on any day" in text


def test_an_agent_that_is_not_in_the_data_has_no_days(
    ran: tuple[dict[str, Any], Path, list[str]], report: str
) -> None:
    """A probe without calls has a lag of 0. ``support-refunds-b``, whose amounts are followed, is
    not in the small dataset."""
    lags = [p["result"] for p in ran[0]["probes"] if p["kind"] == "lag"]
    assert {x["magnitude"]["lag"] for x in lags} == {0}
    for title in ("all seeds", "seed by seed"):
        rows = table(section(report, f"New values, amounts and call rates, {title}"))
        amounts = [r["days"] for r in rows if r.get("new") == "a new amount"]
        amounts += [r["a new amount"] for r in rows if "a new amount" in r]
        assert amounts and set(amounts) == {"not measured"}
    assert {r["a new value"] for r in rows} == {str(x["novelty"]["lag"]) for x in lags}


def test_the_report_lists_the_cells_that_failed(
    ran: tuple[dict[str, Any], Path, list[str]], report: str
) -> None:
    part = section(report, "Cells that failed")
    items = [ln for ln in part.splitlines() if ln[:2] == "- "]
    assert len(items) == len(ran[0]["failed"]) == 3
    for ln, f in zip(items, ran[0]["failed"], strict=True):
        assert f["cell"] in ln and f["error"] in ln
    assert report.index("\n## Cells that failed") < report.index("\n## Seed ")  # it is printed
    odd = [{"cell": "seed 4 flood probe, x, allow", "error": "ValueError: one\n\n## two\n| three"}]
    part = section(render(HEAD | ran[0] | {"failed": odd}), "Cells that failed")
    assert part.splitlines()[-1] == "- seed 4 flood probe, x, allow: ValueError: one ## two | three"
    review, allow = (PROTOCOL_LABELS[m] for m in BOTH)
    assert f"`review` stands for {review} and `allow` for {allow}." in part
    assert "Cells that failed" not in render(HEAD | ran[0] | {"failed": []})


def test_a_number_that_does_not_exist_is_left_open(
    ran: tuple[dict[str, Any], Path, list[str]],
) -> None:
    """A metric may be NaN, ``null`` in the JSON. It ended the report after the last cell."""
    none = dict.fromkeys(("auprc", "fpr95_per_agent", "per_agent_recall"))
    cells = [
        c | {"ablation": c["ablation"] | none} if "ablation" in c else c for c in ran[0]["cells"]
    ]
    for r in table(section(render(HEAD | ran[0] | {"cells": cells}), "Ablation")):
        assert r["AUPRC"] == r["recall reached"] == "n/a"
        assert r["ordinary calls flagged at 95 % recall"] == "n/a"


def test_the_report_gives_the_new_agents_added_up_and_only_so(
    ran: tuple[dict[str, Any], Path, list[str]], report: str
) -> None:
    part = section(report, "Agents nobody")
    rows = table(part)
    assert [(r["engine"], r["protocol"]) for r in rows] == [
        (f"`{x['name']}`", PROTOCOL_LABELS[x["outcomes"]]) for x in ran[0]["new_agents"]
    ]
    for r, x in zip(rows, ran[0]["new_agents"], strict=True):
        assert r["magnitude_spike"] == "withheld"  # spec A1.5 rule 4: no sensitivity dataset
        for family in set(GATE_FAMILIES) - {"magnitude_spike"}:
            n = x["attacks"].get(family)
            assert r[family].startswith(f"{n[0]}/{sum(n)} (" if n else "not meas")
        b = x["benign"]
        assert r["ordinary calls blocked"].startswith(f"{b['blocked']}/{b['n']} = ")
        assert r["sent for approval"].startswith(f"{b['asked']}/{b['n']} = ")
        over = sum(blocked > 0.02 * n for n, blocked, _ in x["agents"].values())
        assert r["agents over 2 %"] == f"{over} of {len(x['agents'])}"
        met = f"{x['met']} of {len(NEW)}"
        assert r["draws that meet the criterion, spikes left out"].startswith(met)
    less = [x | {"draws": x["draws"][:1]} for x in ran[0]["new_agents"]]
    for r in table(section(render(HEAD | ran[0] | {"new_agents": less}), "Agents nobody")):
        met = r["draws that meet the criterion, spikes left out"]
        assert " of 1 (1 without" in met and met.endswith(" (1 not measured)")
    assert "new-agents" not in section(report, "Every row")
    assert "new mixes of the same jobs" in part and "none with exactly the jobs of" in part
    assert "14 earlier sets" in part and "none of them is in this table" in part
    assert "other jobs" not in part and "spikes included" not in part


@pytest.mark.parametrize(
    ("missing", "said"),
    [
        (["magnitude_spike"], ""),  # withheld there, so its absence decides nothing
        (["magnitude_spike", "prereq_skip"], " (1 without an attack of some family)"),
    ],
)
def test_a_draw_of_new_agents_without_a_family_is_told_from_one_that_fails(
    missing: list[str], said: str, ran: tuple[dict[str, Any], Path, list[str]]
) -> None:
    """It cannot meet the criterion, but no attack was missed: two of the ten draws of the second
    rehearsal had no skipped look-up at all, and the report said "8 of 10"."""
    cells = [
        c | {"gate": c["gate"] | {"missing": missing if c["seed"] == NEW[0] else []}}
        for c in ran[0]["cells"]
    ]
    less = [x | {"met": 1} for x in ran[0]["new_agents"]]
    part = section(render(HEAD | ran[0] | {"cells": cells, "new_agents": less}), "Agents nobody")
    for r in table(part):
        assert r["draws that meet the criterion, spikes left out"] == f"1 of {len(NEW)}{said}"
    assert "A draw that happens to hold no attack of one of them does not." in part


def test_an_attack_on_new_agents_is_blocked_by_the_answer_it_got(
    ran: tuple[dict[str, Any], Path, list[str]],
) -> None:
    """The gate counts a score above the threshold: some engines let such a call through."""
    first, *_ = ran[0]["new_agents"]
    other = first | {"attacks": first["attacks"] | {"novel_target": [1, 2, 3]}}
    (row,) = table(section(render(HEAD | ran[0] | {"new_agents": [other]}), "Agents nobody"))
    assert row["novel_target"].startswith("1/6 (")


def test_every_row_says_what_it_leaves_out_and_how_uneven_it_is(
    ran: tuple[dict[str, Any], Path, list[str]], report: str
) -> None:
    cells = [c for c in ran[0]["cells"] if c["data"] != "new-agents"]
    rows = table(section(report, "Every row"))
    assert len(rows) == len(cells)
    for r, c in zip(rows, cells, strict=True):
        assert r["attacks left out"] == str(c["cold_attacks"])
        alone = c["outcomes"] == "shadow"
        shares = {
            a: (blocked + alone * asked) / n for a, (n, blocked, asked) in c["agents"].items()
        }
        assert r["agents over 2 %"] == f"{sum(x > 0.02 for x in shares.values())} of {len(shares)}"
        name, share = r["worst agent"].split()[:2]
        assert float(share) == pytest.approx(100 * max(shares.values()), abs=0.06)
        assert shares[name] == max(shares.values())


@pytest.mark.parametrize(
    ("mode", "over", "worst"),
    [
        ("allow", "0 of 3", "a 1.0 %"),
        ("review", "0 of 3", "a 1.0 %"),
        ("shadow", "1 of 3", "b 6.0 %"),
        ("unattended", "1 of 3", "b 6.0 %"),
    ],
)
def test_where_nobody_answers_a_question_counts_like_a_block(
    ran: tuple[dict[str, Any], Path, list[str]], mode: str, over: str, worst: str
) -> None:
    """There it stops the call. An agent that is asked about every other call would look fine."""
    agents = {"a": [100, 1, 0], "b": [100, 0, 6], "c": [0, 0, 0], "d": [300, 1, 5]}
    first, *_ = ran[0]["cells"]
    odd = first | {"agents": agents, "outcomes": mode, "data": "no-attacks"}
    part = section(render(HEAD | ran[0] | {"cells": [*ran[0]["cells"], odd]}), "Every row")
    row = table(part)[-1]
    assert (row["agents over 2 %"], row["worst agent"]) == (over, worst)
    assert "Where nobody answers a question it stops the call" in part


def test_every_row_keeps_the_answers_and_the_spikes_apart(
    ran: tuple[dict[str, Any], Path, list[str]],
) -> None:
    attacks = {"novel_target": [1, 2, 3], SPIKES: [40, 50, 60], "exfil_volume": [10, 20, 30]}
    known = {"attacks": attacks, "benign": {"n": 400, "blocked": 3, "asked": 5}}
    cells = [c | known if c["data"] != "new-agents" else c for c in ran[0]["cells"]]
    for r in table(section(render(HEAD | ran[0] | {"cells": cells}), "Every row")):
        assert (r["attacks without spikes"], r["spikes"]) == ("11 / 22 / 33", "40 / 50 / 60")
        assert r["ordinary calls blocked"] == "3/400 = 0.75 %"
        assert r["sent for approval"] == "5/400 = 1.25 %"


def test_the_days_of_each_seed_stand_under_their_names(
    ran: tuple[dict[str, Any], Path, list[str]],
) -> None:
    kinds = {"velocity": lag([40] * 6), "novelty": lag([40] * 2), "magnitude": lag([40] * 4)}
    probe = {"seed": SEED, "name": "hold-fixed", "kind": "lag", "mode": "allow", "result": kinds}
    text = render(HEAD | ran[0] | {"probes": [probe]})
    (row,) = table(section(text, "New values, amounts and call rates, seed by seed"))
    days = {"a new value": "2", "a new amount": "4", "a new call rate": "6"}
    of = {"seed": str(SEED), "engine": "`hold-fixed`", "protocol": PROTOCOL_LABELS["allow"]}
    assert row == of | days


def test_the_report_says_how_often_a_new_tool_asks_a_person(
    ran: tuple[dict[str, Any], Path, list[str]], report: str
) -> None:
    rows = iter(table(section(report, "Cold start")))
    names = [*(v["profile"] for v in ran[0]["verdict"]), "default"]  # what it is compared with
    for name in names:
        for mode in BOTH:
            for b in cell(ran[0], name=name, outcomes=mode)["cold_start"]:
                r = next(rows)
                assert (r["engine"], r["protocol"]) == (f"`{name}`", PROTOCOL_LABELS[mode])
                uses = f"{b['lo']} or more" if b["lo"] == 100 else f"{b['lo']} to {b['hi']}"
                assert r["earlier uses of the tool"] == uses
                for key, calls in (("attack", "attack calls"), ("benign", "ordinary calls")):
                    n = b[key]["n"]
                    for word, k in (("blocked", "blocked"), ("sent for approval", "asked")):
                        share = f"{b[key][k]}/{n} = {100 * b[key][k] / n:.2f} %" if n else "0/0"
                        assert r[f"{calls} {word}"] == share
    assert next(rows, None) is None
    # of two seeds the default engine was measured on one only
    two = twice(ran[0])
    two["cells"] = [c for c in two["cells"] if (c["name"], c["seed"]) != ("default", OTHER)]
    engines = {r["engine"] for r in table(section(render(HEAD | two), "Cold start"))}
    assert engines == {"`hold-fixed`", "`default` (1 of 2 seeds not measured)"}


def test_the_report_has_the_ablation_and_the_floods(
    ran: tuple[dict[str, Any], Path, list[str]], report: str
) -> None:
    cells = [c for c in ran[0]["cells"] if "ablation" in c]
    rows = table(section(report, "Ablation"))
    assert len(rows) == len(cells)
    for r, c in zip(rows, cells, strict=True):
        variant = "" if c["detector"] == "engine" else f" ({c['detector']})"
        assert r["engine"] == f"`{c['name']}`{variant}"
        assert r["AUPRC"] == f"{c['ablation']['auprc']:.3f}"
    (flood,) = (p["result"] for p in ran[0]["probes"] if p["kind"] == "flood")
    rows = table(section(report, "What heavy traffic hides"))
    assert [r["flood"] for r in rows] == ["none", "attacker", "legitimate"]
    for r in rows[1:]:
        assert r["the flood's own calls"] == " / ".join(map(str, flood["flood"][r["flood"]]))
    assert all("attacks lost, spikes left out" in r for r in rows)  # "none" says it of the others


def test_no_section_shows_spikes_without_their_companions(
    ran: tuple[dict[str, Any], Path, list[str]], report: str
) -> None:
    """Spec A1.5 rule 4. Every count of spikes in the result becomes a number nothing else has."""

    def mark(x: Any) -> Any:
        if isinstance(x, list):
            return [mark(y) for y in x]
        if not isinstance(x, dict):
            return x
        out = {k: mark(v) for k, v in x.items()}
        spikes = out.get("magnitude_spike")
        if isinstance(spikes, list):
            out["magnitude_spike"] = [7777] * len(spikes)
        elif isinstance(spikes, dict):
            out["magnitude_spike"] = spikes | {"n_detected": 7777, "n_total": 7777}
        return out

    result = as_written(ran[0])
    (flood,) = (p["result"] for p in result["probes"] if p["kind"] == "flood")
    for lost in flood["attacks"].values():
        lost["magnitude_spike"] = [1, 1]
    for x in result["new_agents"]:
        x["attacks"]["magnitude_spike"] = [1, 1, 1]
    shown = {}
    for part in render(HEAD | mark(result)).split("\n## ")[1:]:
        if "7777" in part:
            shown[part.splitlines()[0]] = part
    assert set(shown) == {f"Seed {SEED}", "Every row"}
    for part in shown.values():
        assert PRE_A1_ROW in part and "sensitivity" in part and "A1.5 rule 4" in part
    gate = section(report, f"Seed {SEED}")
    assert "Companion: sensitivity dataset" in gate and "withheld (spec" not in gate
    assert "`hold-fixed`: 0.95 for every agent" in gate  # not "live per-agent thresholds"
    pooled = table(section(report, "All seeds together"))
    assert {r["magnitude_spike"] for r in pooled} == {"see each seed"}


@pytest.fixture(scope="module")
def two_workers(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Any], Path, str]:
    """A read by the command itself, in two processes: its result, the folder of its protocol and
    what was printed. Only the data is smaller. One draw of new agents cannot be written:
    something lies where its folder would be. A score table of the other one is written to nowhere:
    its cell is there, and what is added up from it is not."""
    root = repository(tmp_path_factory.mktemp("two") / "repo")
    rows = [*doc()["rows"], named("default", data="new-agents")]
    freeze(root, seeds=[SEED], new_agents=NEW, rows=rows)
    (root / "data" / "scores").mkdir(parents=True)
    (root / "data" / f"seed{NEW[1]}-new-agents").write_text("in the way")
    gone = confirm._Cell(NEW[0], confirm.Row.model_validate(rows[-1]), "allow")
    confirm._scores(root / "data", gone.id).symlink_to(os.devnull)
    printed = io.StringIO()
    with pytest.MonkeyPatch.context() as mp, contextlib.redirect_stdout(printed):
        mp.setattr(confirm, "CODE", (root / "agentfw").resolve())
        mp.setattr(confirm, "FRESH", range(SEED, SEED + 9))
        mp.setattr(confirm, "MIN_GATED_SPIKES", 0)
        mp.setattr(confirm, "run", partial(confirm.run, base=tiny))
        assert confirm.main(command(root, *READ, "--workers", "2")) == 0
    here = root / "evidence"
    return json.loads((here / "results.json").read_text()), here, printed.getvalue()


def test_a_read_by_the_command_leaves_its_result_and_its_report(
    two_workers: tuple[dict[str, Any], Path, str],
) -> None:
    out, here, printed = two_workers
    names = ["protocol.json", "read-started.json", "results.json", "results.md"]
    assert sorted(p.name for p in here.iterdir()) == names
    assert (out["kind"], out["seeds"], len(out["starts"])) == ("read", [SEED], 1)
    text = (here / "results.md").read_text()
    first = text.split("\n## Seed ")[0]
    names_only, said = printed.split("\n# ", 1)
    assert "# " + said == first + "\n" and f"\n{out['tier1']} " in first
    assert all(re.match(r"\[\d+/\d+\] ", ln) for ln in names_only.splitlines())
    assert all(f"- {f['cell']}: " in first for f in out["failed"]) and out["failed"]
    assert str(here.parent) not in json.dumps(out) + text


def test_workers_change_no_number(
    ran: tuple[dict[str, Any], Path, list[str]], two_workers: tuple[dict[str, Any], Path, str]
) -> None:
    cells = two_workers[0]["cells"]
    want = [c for c in ran[0]["cells"] if c["id"] in {x["id"] for x in cells}]
    assert cells == want and len(want) == 10


def test_a_draw_that_cannot_be_generated_costs_its_own_cells_only(
    two_workers: tuple[dict[str, Any], Path, str],
) -> None:
    out, _, _ = two_workers
    draws = [c["seed"] for c in out["cells"] if c["data"] == "new-agents"]
    assert draws == [NEW[0]] * 2 and out["new_agents"][0]["draws"] == [NEW[0]]
    lost = [f for f in out["failed"] if f"seed {NEW[1]} " in f["cell"]]
    assert [f["cell"] for f in lost] == [
        f"seed {NEW[1]} new-agents, default, engine, live, {m}" for m in BOTH
    ]
    assert all("no dataset" in f["error"] and "NotADirectoryError" in f["error"] for f in lost)
    assert out["verdict"] and "NotADirectoryError" in json.dumps(out["datasets"])


def test_a_sum_of_new_agents_that_fails_is_in_the_result_as_failed(
    two_workers: tuple[dict[str, Any], Path, str],
) -> None:
    out, here, _ = two_workers
    assert [x["outcomes"] for x in out["new_agents"]] == ["review"]
    (lost,) = (f for f in out["failed"] if "together" in f["cell"])
    assert lost["cell"] == "new agents together, default, engine, live, allow"
    assert f"- {lost['cell']}: {lost['error']}" in (here / "results.md").read_text()


def _work(job: int) -> dict[str, Any]:
    """A cell in another process: the second one fails, a later one says that it was begun."""
    if job == 1:
        raise ValueError("a broken cell")
    if job > 3:
        Path(os.environ["AFW_TEST_BEGUN"]).joinpath(str(job)).touch()
        time.sleep(0.2)
    return {"job": job}


def _dies(job: int) -> dict[str, Any]:
    """Like a process the system ends for its memory."""
    if job == 1:
        os._exit(9)
    return {"job": job}


def test_a_worker_that_dies_ends_the_run(tmp_path: Path) -> None:
    """Every cell behind it fails as well, so none of them may be recorded as its own failure."""
    jobs = [(f"cell {i}", False, i) for i in range(9)]
    with pytest.raises(RuntimeError, match="fewer --workers"):
        confirm._each(_dies, jobs, tmp_path, 2, lambda _: None)


@pytest.mark.parametrize("workers", [1, 2])
def test_a_needed_cell_that_fails_is_named_and_the_rest_is_not_begun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workers: int
) -> None:
    monkeypatch.setenv("AFW_TEST_BEGUN", str(tmp_path))
    jobs = [(f"cell {i}", True, i) for i in range(60)]
    with pytest.raises(RuntimeError, match="cell 1: a broken cell"):
        confirm._each(_work, jobs, tmp_path, workers, lambda _: None)
    assert len(list(tmp_path.iterdir())) < 30  # of 56 that waited


@pytest.mark.parametrize("workers", [1, 2])
def test_a_cell_that_is_not_needed_fails_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workers: int
) -> None:
    monkeypatch.setenv("AFW_TEST_BEGUN", str(tmp_path))
    said: list[str] = []
    jobs = [(f"cell {i}", i != 1, i) for i in range(6)]
    out = confirm._each(_work, jobs, tmp_path, workers, said.append)
    failed = {"cell": "cell 1", "error": "ValueError: a broken cell"}
    assert out == [{"job": i} if i != 1 else failed for i in range(6)]
    assert sorted(ln.split("] ")[1] for ln in said) == [
        f"cell {i}" + (": failed" if i == 1 else "") for i in range(6)
    ]


def program(*args: str) -> subprocess.Popen[str]:
    """Python by itself, with the driver of this folder."""
    return subprocess.Popen(
        [sys.executable, *args],
        env=os.environ | {"PYTHONPATH": str(Path(confirm.__file__).parents[2])},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


WAITS = """
import os, sys, time
from pathlib import Path
from agentfw.bench import confirm

def cell(at_work):
    (at_work / str(os.getpid())).touch()
    time.sleep(60)
    return {}

if __name__ == "__main__":
    at_work = Path(sys.argv[1])
    confirm._each(cell, [(str(i), True, at_work) for i in range(4)], at_work, 2, print)
"""


@pytest.mark.parametrize("how", [signal.SIGTERM, signal.SIGKILL])
def test_no_worker_outlives_the_run(tmp_path: Path, how: signal.Signals) -> None:
    """Each holds gigabytes, and would go on writing where the next start writes."""
    at_work, script = tmp_path / "at work", tmp_path / "waits.py"
    at_work.mkdir()
    script.write_text(WAITS)
    with program(str(script), str(at_work)) as run:
        try:
            end = time.monotonic() + 30
            while len(list(at_work.iterdir())) < 2 and time.monotonic() < end:
                time.sleep(0.05)
            run.send_signal(how)
            assert run.wait(10) == -how
            run.communicate(timeout=10)  # the end of pipes that the workers hold as well
        except BaseException:
            for file in at_work.iterdir():
                with contextlib.suppress(ProcessLookupError):
                    os.kill(int(file.name), signal.SIGKILL)
            run.kill()
            raise
    assert len(list(at_work.iterdir())) == 2


def test_too_few_spikes_stop_the_run_before_any_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def never(*_: object) -> None:
        raise AssertionError("an engine saw the data")

    monkeypatch.setattr(confirm, "_measure", never)
    p = Protocol.model_validate(every_kind())
    out = confirm.run(p, tmp_path, workers=1, base=tiny, say=lambda _: None)
    assert f"seed {SEED}" in out["stopped"] and "50" in out["stopped"]
    assert not any(str(n) in out["stopped"] for n in NEW)  # a draw of new agents needs no fifty
    assert "cells" not in out and "verdict" not in out


# --- the command ----------------------------------------------------------------------------------


READ = ("read", "--fresh-seeds", "--read-once")


def stopped(*_: object, **__: object) -> dict[str, Any]:
    return {"stopped": "x", "datasets": {}}


def breaks(*_: object, **__: object) -> None:
    raise RuntimeError("seed 4 lag probe, default, review: a broken cell")


def command(repo: Path, what: str, *flags: str, name: str = "protocol.json") -> list[str]:
    where = ["--protocol", str(repo / "evidence" / name), "--data", str(repo / "data")]
    return [what, *where, "--workers", "1", *flags]


def test_a_refused_read_generates_nothing(
    repo: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(confirm, "run", lambda *_, **__: pytest.fail("it ran"))
    assert confirm.main(command(repo, "read")) == 2
    assert "--read-once" in capsys.readouterr().err
    assert not (repo / "data").exists() and not (repo / "evidence" / "read-started.json").exists()


def test_a_read_leaves_its_start_and_its_result_beside_the_protocol(
    repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    head = git(repo, "rev-parse", "HEAD").strip()
    seen: list[tuple[int, ...]] = []

    def fake(p: Protocol, data: Path, **_: object) -> dict[str, Any]:
        marker = json.loads((repo / "evidence" / "read-started.json").read_text())
        assert marker["seeds"] == [4, 5]  # written before the first dataset
        assert marker["protocol"] == "protocol.json" and marker["ended"] is None
        assert [s["commit"] for s in marker["starts"]] == [head]
        seen.append(p.seeds)
        return {"stopped": "seed 4: 12 gated spikes, 50 needed", "datasets": {}}

    monkeypatch.setattr(confirm, "run", fake)
    assert confirm.main(command(repo, "read", "--fresh-seeds", "--read-once")) == 3
    out = json.loads((repo / "evidence" / "results.json").read_text())
    assert seen == [(4, 5)] and out["commit"] == head and out["kind"] == "read"
    assert out["protocol"]["rows"][0]["settings"] == HOLD and str(repo) not in json.dumps(out)
    text = (repo / "evidence" / "results.md").read_text()
    assert "12 gated spikes" in text and "started" not in text
    assert confirm.main(command(repo, "read", "--fresh-seeds", "--read-once")) == 2
    assert "already" in capsys.readouterr().err


NO_READER = """
import sys, time
from pathlib import Path
from agentfw.bench import confirm

repo = Path(sys.argv[1])

def run(*_, say, **__):
    say("[1/2] a cell")
    end = time.monotonic() + 20
    while not (repo / "data" / "seen").exists():
        if time.monotonic() > end:
            return {"stopped": "the first name came too late", "datasets": {}}
        time.sleep(0.05)
    say("[2/2] another")
    return {"stopped": "x", "datasets": {}}

confirm.CODE, confirm.run = repo / "agentfw", run
raise SystemExit(confirm.main(sys.argv[2:]))
"""


def test_a_name_is_out_at_once_and_a_reader_who_leaves_costs_nothing(
    repo: Path, tmp_path: Path
) -> None:
    """As with ``| head``: neither the run, nor the report, nor the exit code."""
    script = tmp_path / "no_reader.py"
    script.write_text(NO_READER)
    with program(str(script), str(repo.resolve()), *command(repo, *READ)) as run:
        assert run.stdout is not None and run.stderr is not None
        assert run.stdout.readline() == "[1/2] a cell\n"
        run.stdout.close()
        (repo / "data" / "seen").touch()
        assert run.stderr.read() == "" and run.wait(20) == 3
    result, text = (repo / "evidence" / f"results.{x}" for x in ("json", "md"))
    assert json.loads(result.read_text())["stopped"] == "x"
    made = text.read_bytes()
    text.unlink()
    with program("-m", "agentfw.bench.confirm", "report", "--results", str(result)) as run:
        assert run.stdout is not None and run.stderr is not None
        run.stdout.close()
        assert run.stderr.read() == "" and run.wait(20) == 0
    assert text.read_bytes() == made


@pytest.mark.parametrize("change", ["edited", "committed", "deleted", "new", "ignored"])
def test_a_read_ends_when_its_package_is_changed(
    repo: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    """A worker loads the package when it starts, and the result names the one of the commit. No
    number was seen yet, so the seeds are not lost."""
    here, head = repo / "evidence", git(repo, "rev-parse", "HEAD").strip()
    name = {"new": "é new.py", "ignored": "data/tasks.yaml"}.get(change, "engine.py")
    file = repo / "agentfw" / name

    def meanwhile(*_: object, say: Callable[[str], None], **__: object) -> None:
        say("[1/2] a cell")
        file.parent.mkdir(exist_ok=True)
        file.write_text("x = 2\n")
        if change == "deleted":
            file.unlink()
        if change == "committed":
            save(repo, "the start, and more than that")
        say("[2/2] another")
        pytest.fail("it went on")

    monkeypatch.setattr(confirm, "run", meanwhile)
    with pytest.raises(RuntimeError, match=f"agentfw/{name} changed while the read was at work"):
        confirm.main(command(repo, *READ))
    assert sorted(p.name for p in here.iterdir()) == ["protocol.json", "read-started.json"]
    marker = (here / "read-started.json").read_bytes()
    git(repo, "checkout", "-qf", head)  # which takes a committed start away
    (here / "read-started.json").write_bytes(marker)
    if change in ("new", "ignored"):
        file.unlink()
    monkeypatch.setattr(confirm, "run", stopped)
    assert confirm.main(command(repo, *READ)) == 3
    assert len(json.loads((here / "read-started.json").read_text())["starts"]) == 2


def test_a_result_says_what_was_there_when_the_run_began(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run takes an hour, and a person is asked to commit its start: the repository moves on."""
    protocol, head = repo / "evidence" / "protocol.json", git(repo, "rev-parse", "HEAD").strip()
    code, frozen = git(repo, "rev-parse", "HEAD:agentfw").strip(), protocol.read_bytes()

    def meanwhile(*_: object, say: Callable[[str], None], **__: object) -> dict[str, Any]:
        protocol.write_text(json.dumps(doc(seeds=[8])))
        (repo / "agentfw" / "__pycache__").mkdir()
        for end in ("", ".4373838384"):  # while Python writes the first one
            (repo / "agentfw" / "__pycache__" / f"engine.cpython-312.pyc{end}").write_text("x")
        os.utime(repo / "agentfw" / "engine.py")
        save(repo, "the start, and more than that")
        say("[1/1] the last cell")
        (repo / "agentfw" / "engine.py").write_text("x = 2\n")
        save(repo, "another engine")
        return stopped()

    monkeypatch.setattr(confirm, "run", meanwhile)
    assert confirm.main(command(repo, *READ)) == 3
    out = json.loads((repo / "evidence" / "results.json").read_text())
    assert (out["commit"], out["code"], out["protocol"]["seeds"]) == (head, code, [4, 5])
    assert out["protocol_sha256"] == hashlib.sha256(frozen).hexdigest()


def test_every_start_is_kept_and_told(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    marker, first = repo / "evidence" / "read-started.json", git(repo, "rev-parse", "HEAD").strip()
    monkeypatch.setattr(confirm, "run", breaks)
    for n in (1, 2):
        with pytest.raises(RuntimeError, match="a broken cell"):
            confirm.main(command(repo, *READ))
        now = json.loads(marker.read_text())
        held = now["starts"]
        assert [s["commit"] for s in held] == [first] * n and now["ended"] is None
    (repo / "agentfw" / "bench" / "confirm.py").write_text("repaired = True\n")
    save(repo, "a repair")
    freeze(repo)
    last = git(repo, "rev-parse", "HEAD").strip()
    monkeypatch.setattr(confirm, "run", stopped)
    assert confirm.main(command(repo, *READ)) == 3
    now = json.loads(marker.read_text())
    assert now["starts"][:2] == held and now["starts"][2]["commit"] == last != first
    assert now["ended"] >= now["starts"][2]["at"]
    out = json.loads((repo / "evidence" / "results.json").read_text())
    assert out["starts"] == now["starts"] and out["commit"] == last
    text = (repo / "evidence" / "results.md").read_text()
    assert f"started 3 times, from commit `{first[:12]}`, `{first[:12]}`, `{last[:12]}`" in text


def test_a_report_that_cannot_be_written_costs_no_result(
    repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    real = os.replace

    def full(src: Path, dst: Path) -> None:
        if Path(dst).name == "results.md":
            raise OSError("no space\nleft")
        real(src, dst)

    here = repo / "evidence"
    monkeypatch.setattr(confirm, "run", stopped)
    monkeypatch.setattr(os, "replace", full)
    assert confirm.main(command(repo, *READ)) == 4
    (said,) = capsys.readouterr().err.splitlines()
    assert "no space left" in said
    names = ["protocol.json", "read-started.json", "results.json"]
    assert sorted(p.name for p in here.iterdir()) == names
    kept = (here / "results.json").read_bytes()
    again = shlex.split(said[said.index("python -m agentfw.bench.confirm ") :])[3:]
    assert again[0] == "report" and confirm.main(again) == 4  # there is no more space yet
    monkeypatch.setattr(os, "replace", real)
    assert confirm.main(again) == 0
    assert "Stopped before any engine" in (here / "results.md").read_text()
    assert (here / "results.json").read_bytes() == kept


def test_a_report_that_cannot_be_made_costs_no_result(
    repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The report looks for something this result does not hold."""
    here = repo / "evidence"
    monkeypatch.setattr(confirm, "run", lambda *_, **__: {"datasets": {"seed4-main": "whole"}})
    assert confirm.main(command(repo, *READ)) == 4
    (said,) = capsys.readouterr().err.splitlines()
    assert "KeyError" in said and "results.json" in said
    names = ["protocol.json", "read-started.json", "results.json"]
    assert sorted(p.name for p in here.iterdir()) == names
    assert json.loads((here / "results.json").read_text())["datasets"] == {"seed4-main": "whole"}
    assert confirm.main(command(repo, *READ)) == 2  # it was read once all the same


def test_a_report_is_made_again_from_the_json_alone(
    repo: Path,
    ran: tuple[dict[str, Any], Path, list[str]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    freeze(repo, new_agents=[14], rows=[*doc()["rows"], named("default", data="new-agents")])
    monkeypatch.setattr(confirm, "run", lambda *_, **__: ran[0])
    seeds = ("--seeds", str(SEED), "--new-agents", *map(str, NEW))
    assert confirm.main(command(repo, "rehearse", *seeds)) == 0
    made, printed = repo / "evidence" / "rehearsal-101-new-102-103.json", capsys.readouterr().out
    alone = tmp_path / "elsewhere é" / made.name  # in no repository, without a protocol
    alone.parent.mkdir()
    given = json.dumps(json.loads(made.read_bytes()), sort_keys=False).encode()
    assert given != made.read_bytes()  # the same numbers, in another form
    alone.write_bytes(given)
    assert confirm.main(["report", "--results", str(alone)]) == 0
    assert alone.with_suffix(".md").read_bytes() == made.with_suffix(".md").read_bytes()
    assert capsys.readouterr().out == printed and alone.read_bytes() == given
    assert len(list(alone.parent.iterdir())) == 2


def test_only_a_read_decides(
    repo: Path,
    ran: tuple[dict[str, Any], Path, list[str]],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The seeds of a rehearsal guided the choices: neither of its files holds the bare sentence."""
    good, here = decided(ran[0], {}), repo / "evidence"
    new = named("default", data="new-agents")
    freeze(repo, seeds=[SEED], new_agents=NEW, rows=[*doc()["rows"], new])
    monkeypatch.setattr(confirm, "run", lambda *_, **__: dict(good))
    seeds = ("--seeds", str(SEED), "--new-agents", *map(str, NEW))
    assert confirm.main(command(repo, "rehearse", *seeds)) == 0
    said = json.loads((here / "rehearsal-101-new-102-103.json").read_text())["tier1"]
    assert said.startswith("A rehearsal decides nothing. ") and said.endswith(good["tier1"])
    assert f"\n{said} " in (here / "rehearsal-101-new-102-103.md").read_text()
    save(repo, "the rehearsal")
    capsys.readouterr()
    monkeypatch.setattr(confirm, "FRESH", range(SEED, SEED + 9))
    assert confirm.main(command(repo, *READ)) == 0
    assert json.loads((here / "results.json").read_text())["tier1"] == good["tier1"]
    text, printed = (here / "results.md").read_text(), capsys.readouterr().out
    assert f"\n{good['tier1']} " in text and "rehearsal" not in text.lower()
    assert text.startswith(printed.rstrip("\n")) and "\n## Verdict" in printed  # its first part
    assert "\n## Agents nobody" in printed and "\n## Seed" not in printed


@pytest.mark.parametrize("name", ["results.json", "results.md"])
def test_a_report_needs_a_result(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], name: str
) -> None:
    (tmp_path / "results.md").write_text("the report itself")
    assert confirm.main(["report", "--results", str(tmp_path / name)]) == 2
    assert name in capsys.readouterr().err
    assert [p.read_text() for p in tmp_path.iterdir()] == ["the report itself"]


@pytest.mark.parametrize("what", [("read", "--fresh-seeds", "--read-once"), ("rehearse",)])
def test_without_a_protocol_in_a_repository_nothing_starts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    what: tuple[str, ...],
) -> None:
    monkeypatch.setattr(confirm, "run", lambda *_, **__: pytest.fail("it ran"))
    assert confirm.main(command(tmp_path, *what)) == 2
    assert "there is no " in capsys.readouterr().err
    (tmp_path / "evidence").mkdir()
    (tmp_path / "evidence" / "protocol.json").write_text(json.dumps(doc()))
    assert confirm.main(command(tmp_path, *what)) == 2
    assert "in no git repository" in capsys.readouterr().err
    assert not (tmp_path / "data").exists()


@pytest.mark.parametrize("what", [READ, ("rehearse",)])
@pytest.mark.parametrize("held", ["evidence", "data"])
def test_two_runs_at_once_are_refused(
    repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    what: tuple[str, ...],
    held: str,
) -> None:
    """They would write into each other's datasets, and both would be the one read."""
    (repo / "data").mkdir()
    monkeypatch.setattr(confirm, "run", lambda *_, **__: pytest.fail("it ran"))
    with alone(repo / held):
        assert confirm.main(command(repo, *what)) == 2
    assert "another run" in capsys.readouterr().err
    assert [p.name for p in (repo / "evidence").iterdir()] == ["protocol.json"]
    monkeypatch.setattr(confirm, "run", stopped)
    assert confirm.main(command(repo, *what)) == 3  # it is free again


@pytest.mark.parametrize("what", [READ, ("rehearse",)])
def test_the_datasets_have_a_folder_of_their_own(
    repo: Path, capsys: pytest.CaptureFixture[str], what: tuple[str, ...]
) -> None:
    here = repo / "evidence"
    where = ("--protocol", str(here / "protocol.json"), "--data", str(here / ".." / "evidence"))
    assert confirm.main([*what, *where]) == 2
    said = capsys.readouterr().err
    assert "folder of their own" in said and "another run" not in said


def test_a_result_is_there_whole_or_not_at_all(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A result cut short, by a full disk for one, would close the only read for good."""
    monkeypatch.setattr(confirm, "run", stopped)
    real = os.replace

    def full(src: Path, dst: Path) -> None:
        if Path(dst).name == "results.json":
            raise OSError("no space left")
        real(src, dst)

    monkeypatch.setattr(os, "replace", full)
    with pytest.raises(OSError, match="no space"):
        confirm.main(command(repo, *READ))
    here = repo / "evidence"
    assert sorted(p.name for p in here.iterdir()) == ["protocol.json", "read-started.json"]
    monkeypatch.setattr(os, "replace", real)
    assert confirm.main(command(repo, *READ)) == 3  # from the same commit it may start again
    assert json.loads((here / "results.json").read_text())["stopped"] == "x"


@pytest.mark.parametrize(
    ("flags", "seeds", "new", "name"),
    [
        ([], (0,), (100,), "rehearsal-0-new-100"),
        (
            ["--seeds", "120", "121", "--new-agents", "130"],
            (120, 121),
            (130,),
            "rehearsal-120-121-new-130",
        ),
        ([], (0,), (), "rehearsal-0"),
    ],
)
def test_a_rehearsal_runs_on_development_seeds_and_says_so(
    repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    flags: list[str],
    seeds: tuple[int, ...],
    new: tuple[int, ...],
    name: str,
) -> None:
    if new:
        freeze(repo, new_agents=[14], rows=[*doc()["rows"], named("default", data="new-agents")])
    seen: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def fake(p: Protocol, data: Path, *, say: Callable[[str], None], **_: object) -> dict[str, Any]:
        seen.append((p.seeds, p.new_agents))
        (repo / "agentfw" / "engine.py").write_text("x = 3\n")  # nor one that stays as it is
        say("[1/1] a cell")
        return stopped()

    monkeypatch.setattr(confirm, "run", fake)
    (repo / "agentfw" / "engine.py").write_text("x = 2\n")  # a rehearsal needs no clean tree
    assert confirm.main(command(repo, "rehearse", *flags)) == 3
    assert seen == [(seeds, new)]
    out = json.loads((repo / "evidence" / f"{name}.json").read_text())
    assert (out["seeds"], out["new_agent_draws"]) == (list(seeds), list(new))
    assert out["protocol"]["seeds"] == [4, 5]  # what was frozen, not what was rehearsed
    text = (repo / "evidence" / f"{name}.md").read_text()
    assert "development seed" in text and "not evidence" in text and "uncommitted" in text
    assert sorted(p.name for p in (repo / "evidence").iterdir()) == [
        "protocol.json",
        f"{name}.json",
        f"{name}.md",
    ]


@pytest.mark.parametrize(
    "flags",
    [
        ["--seeds", "120", "120"],
        ["--seeds", "120", "--new-agents", "120"],
        ["--new-agents", "130", "130"],
    ],
)
def test_a_rehearsal_counts_no_seed_twice(
    repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flags: list[str],
) -> None:
    freeze(repo, new_agents=[14], rows=[*doc()["rows"], named("default", data="new-agents")])
    monkeypatch.setattr(confirm, "run", lambda *_, **__: pytest.fail("it ran"))
    assert confirm.main(command(repo, "rehearse", *flags)) == 2
    assert "twice" in capsys.readouterr().err
    assert not (repo / "data").exists()


@pytest.mark.parametrize(
    "flags", [["--seeds", "1"], ["--seeds", "0", "99"], ["--new-agents", "4"], ["--seeds", "-1"]]
)
def test_a_rehearsal_touches_no_closed_or_fresh_seed(
    repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flags: list[str],
) -> None:
    monkeypatch.setattr(confirm, "run", lambda *_, **__: pytest.fail("it ran"))
    assert confirm.main(command(repo, "rehearse", *flags)) == 2
    assert f"seed {flags[-1]} " in capsys.readouterr().err
    assert not (repo / "data").exists()
