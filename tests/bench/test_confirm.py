"""The one-shot confirmation driver: it must refuse, stop and stay silent at the right moments, and
its numbers must be the gate program's numbers."""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import pytest

from agentfw.bench import confirm, flood_probe, lag_probe, workflow_probe
from agentfw.bench.ablation import ablation_row, replay_detector
from agentfw.bench.confirm import Protocol, adaptation, load_protocol, refusal, verdict
from agentfw.bench.confirm_report import render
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
HOLD = dict(PROFILES["hold-fixed"])


def doc(**changes: Any) -> dict[str, Any]:
    """The smallest protocol that may be read: one judged profile, its two companions and the
    probes that its adaptation is judged by."""
    base: dict[str, Any] = {
        "code": "c0de" * 10,
        "seeds": [4, 5],
        "new_agents": [],
        "judged": ["hold-fixed"],
        "rows": [
            {"name": "hold-fixed", "settings": HOLD, "outcomes": BOTH},
            {"name": "hold-fixed", "settings": HOLD, "outcomes": BOTH, "data": "sensitivity"},
            {"name": PRE_A1_ROW, "settings": dict(PRE_A1_SWITCHES), "outcomes": BOTH},
        ],
        "probes": [
            {"kind": "lag", "name": "hold-fixed", "settings": HOLD, "modes": BOTH},
            {"kind": "lag", "name": "default", "settings": {}, "modes": BOTH},
        ],
    }
    return base | changes


def git(root: Path, *args: str) -> str:
    who = ["-c", "user.name=t", "-c", "user.email=t@example.test"]
    done = subprocess.run(
        ["git", *who, *args], cwd=root, check=True, capture_output=True, text=True
    )
    return done.stdout


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A real repository with the code and the protocol that names it; the data folder is
    ignored."""
    root = tmp_path / "repo"
    (root / "agentfw").mkdir(parents=True)
    (root / "agentfw" / "engine.py").write_text("x = 1\n")
    (root / ".gitignore").write_text("data/\n")
    git(root, "init", "-q")
    git(root, "add", "-A")
    git(root, "commit", "-qm", "the code")
    (root / "evidence").mkdir()
    freeze(root)
    monkeypatch.setattr(confirm, "CODE", (root / "agentfw").resolve())
    return root


def freeze(root: Path, **changes: Any) -> None:
    """Commit a protocol for the code of the last commit."""
    code = git(root, "rev-parse", "HEAD:agentfw").strip()
    path = root / "evidence" / "protocol.json"
    path.write_text(json.dumps(doc(**({"code": code} | changes)), indent=1))
    git(root, "add", "-A")
    git(root, "commit", "-qm", "freeze")


def ask(root: Path, **flags: bool) -> str | None:
    both = {"fresh_seeds": True, "read_once": True} | flags
    return refusal(root / "evidence" / "protocol.json", root / "data", **both)


# --- the protocol file ---------------------------------------------------------------------------


def test_a_protocol_file_is_read_back_whole(tmp_path: Path) -> None:
    path = tmp_path / "p.json"
    path.write_text(json.dumps(doc()))
    p = load_protocol(path)
    assert p.seeds == (4, 5) and p.judged == ("hold-fixed",)
    assert [r.data for r in p.rows] == ["main", "sensitivity", "main"]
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
        ({"probes": []}, "lag probe"),
        ({"probes": doc()["probes"][:1]}, "lag probe.*'default'"),
        ({"probes": doc()["probes"][1:]}, "lag probe.*'hold-fixed'"),
        ({"probes": [doc()["probes"][0] | {"modes": ["allow"]}, doc()["probes"][1]]}, "hold-fixed"),
        ({"probes": [doc()["probes"][0], doc()["probes"][1] | {"settings": HOLD}]}, "default"),
        ({"probes": [doc()["probes"][0], doc()["probes"][1] | {"modes": ["review"]}]}, "default"),
        ({"probes": [doc()["probes"][0] | {"settings": {}}, doc()["probes"][1]]}, "hold-fixed"),
        ({"probes": [*doc()["probes"], doc()["probes"][1]]}, "twice"),
        (
            {"probes": [doc()["probes"][0] | {"modes": [*BOTH, "allow"]}, doc()["probes"][1]]},
            "twice",
        ),
        ({"seeds": [-1, 4]}, "seeds"),
    ],
)
def test_a_protocol_with_a_gap_is_refused(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Protocol.model_validate(doc(**changes))


def drop(i: int) -> list[dict[str, Any]]:
    return [r for k, r in enumerate(doc()["rows"]) if k != i]


def change(i: int, **new: Any) -> list[dict[str, Any]]:
    return [r | new if k == i else r for k, r in enumerate(doc()["rows"])]


def ablation(over: dict[str, Any]) -> dict[str, Any]:
    """The profile without a detector, and without the setting that works through it."""
    named = {"name": "hold-fixed", "settings": HOLD | over, "outcomes": BOTH}
    return named | {"detector": "engine-no-novelty"}


def named(name: str, **more: Any) -> dict[str, Any]:
    return {"name": name, "settings": {}, "outcomes": BOTH} | more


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
        (change(0, settings={"learn_flagged": "hold", "cal_fixed": 0.9}), "its profile"),
        (change(1, settings={"learn_flagged": "hold", "cal_fixed": 0.9}), "its profile"),
        (change(2, settings={}), "PRE_A1_SWITCHES"),
        (change(0, settings={"cal_fixd": 0.95}), "cal_fixd"),
        ([*doc()["rows"], ablation({})], "hold-fixed: ask_first_time needs the novelty detector"),
        ([*doc()["rows"], doc()["rows"][0]], "twice"),
        ([*doc()["rows"], named("no hold"), named("no-hold")], "main-no-hold-engine-live"),
        ([*doc()["rows"], named("x"), named("x", data="no-attacks", settings=HOLD)], "'x' stands"),
        ([*doc()["rows"], named("default", settings=HOLD)], "'default' stands"),
    ],
)
def test_a_judged_row_is_its_profile_with_both_companions(
    rows: list[dict[str, Any]], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        Protocol.model_validate(doc(rows=rows))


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
    freeze(repo, **{where: [old, 9]})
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


@pytest.mark.parametrize("committed", [True, False])
def test_a_finished_read_is_never_repeated(repo: Path, committed: bool) -> None:
    (repo / "evidence" / "results.json").write_text("{}")
    if committed:
        git(repo, "add", "-A")
        git(repo, "commit", "-qm", "the result")
    said = ask(repo)
    assert said is not None and "already" in said


def test_a_broken_start_begins_again_from_the_same_commit_only(repo: Path) -> None:
    head = git(repo, "rev-parse", "HEAD").strip()
    (repo / "evidence" / "read-started.json").write_text(json.dumps({"commit": head}))
    assert ask(repo) is None
    (repo / "note.txt").write_text("x")
    git(repo, "add", "note.txt")
    git(repo, "commit", "-qm", "a later commit")
    said = ask(repo)
    assert said is not None and head[:7] in said


def test_a_start_that_cannot_be_read_is_refused(repo: Path) -> None:
    for text in ("", "{", "[]", "{}"):
        (repo / "evidence" / "read-started.json").write_text(text)
        said = ask(repo)
        assert said is not None and "read-started.json" in said and "read" in said


def test_a_folder_name_with_a_blank_changes_nothing(repo: Path) -> None:
    """Git puts such a name in quotes, unless it is asked for the plain one."""
    git(repo, "mv", "evidence", "the evidence é")
    git(repo, "commit", "-qm", "another folder")
    here, both = repo / "the evidence é", {"fresh_seeds": True, "read_once": True}
    head = git(repo, "rev-parse", "HEAD").strip()
    (here / "read-started.json").write_text(json.dumps({"commit": head}))
    assert refusal(here / "protocol.json", repo / "data", **both) is None
    (here / "a note.txt").write_text("x")
    said = refusal(here / "protocol.json", repo / "data", **both)
    assert said is not None and "the evidence é/a note.txt" in said


@pytest.mark.parametrize("name", ["agentfw/data/extra.py", "agentfw/data/agent.yaml"])
def test_a_file_among_the_code_that_git_ignores_is_refused(repo: Path, name: str) -> None:
    """The commit would not hold what ran."""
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


# --- the verdict ----------------------------------------------------------------------------------


def preview(failures: tuple[str, ...] = ()) -> GatePreview:
    cells = {f: GateCell(b, d, 1.0, 20, 20, 1.0, 1.0) for f, (b, d) in GATE_FAMILIES.items()}
    return GatePreview(cells, 0.01, 0.0, 0.9, not failures, (), failures)


def two_profiles() -> Protocol:
    strict = {"name": "strict", "settings": dict(PROFILES["strict"]), "outcomes": BOTH}
    rows = [*doc()["rows"], strict, strict | {"data": "sensitivity"}]
    probe = {"kind": "lag", "name": "strict", "settings": strict["settings"], "modes": BOTH}
    probes = [*doc()["probes"], probe]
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


def test_a_profile_passes_only_on_every_seed_under_both_protocols() -> None:
    p = two_profiles()
    first, second = verdict(p, gates(p, {}))
    assert (first.profile, first.passed, first.counts) == ("hold-fixed", True, True)
    assert (second.profile, second.passed, second.counts) == ("strict", True, True)
    for mode in BOTH:
        bad = gates(p, {("hold-fixed", 5, mode): ("recall:exfil_volume",)})
        first, second = verdict(p, bad)
        assert not first.passed and second.passed
        assert not second.counts  # judged second: it cannot stand in for the first
        assert first.failures == (f"seed 5, {mode}: recall:exfil_volume",)


def test_a_missing_cell_is_not_a_pass() -> None:
    p = two_profiles()
    cells = gates(p, {})
    del cells[("strict", 4, "allow")]
    with pytest.raises(KeyError):
        verdict(p, cells)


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
    """Per engine and mode one result per seed; ``profile_mode`` names those that are not 0."""
    keys = [("default", "review"), *((name, m) for name in p.judged for m in BOTH)]
    return {
        (name, m): [
            {"velocity": lag(f)} for f in found.get(f"{name}_{m}".replace("-", "_"), [[]] * 2)
        ]
        for name, m in keys
    }


def test_adaptation_may_take_three_days() -> None:
    p = two_profiles()
    slow = [[40] * 6, [40] * 6]  # settled from day 6 on
    first, second = adaptation(p, lags(p, hold_fixed_allow=slow))
    assert (first.profile, first.what, first.met) == ("hold-fixed", "velocity", False)
    assert first.days == {"review": 0, "allow": 6} and (first.reference, first.limit) == (0, 3)
    assert (second.profile, second.met) == ("strict", True)
    brief = [[40] * 3, [40] * 3]
    first, _ = adaptation(p, lags(p, hold_fixed_allow=brief))
    assert first.days["allow"] == 3 and first.met


def test_or_three_days_more_than_the_default_engine_needs() -> None:
    p = Protocol.model_validate(doc())
    for days, met in ((13, True), (14, False)):
        found = lags(p, default_review=[[40] * 10] * 2, hold_fixed_review=[[40] * days] * 2)
        (got,) = adaptation(p, found)
        assert (got.reference, got.limit, got.days["review"], got.met) == (10, 13, days, met)
    # it needs no longer than the three days itself: nothing is added
    for needs in (2, 3):
        found = lags(p, default_review=[[40] * needs] * 2, hold_fixed_review=[[40] * 4] * 2)
        (got,) = adaptation(p, found)
        assert (got.reference, got.limit, got.days["review"], got.met) == (needs, 3, 4, False)
    # where neither settles within the window nothing was shown
    never = [[40] * WINDOW_DAYS] * 2
    (got,) = adaptation(p, lags(p, default_review=never, hold_fixed_review=never))
    assert got.days["review"] == WINDOW_DAYS and not got.met
    assert got.limit < WINDOW_DAYS  # the last day that could have been shown, not 24


def test_the_seeds_are_added_up_before_a_lag_is_read() -> None:
    """One agent on one seed: a few bursts in one window decide it. Added up they do not."""
    p = Protocol.model_validate(doc())
    burst = [0] * 14 + [12]  # 12 of 120 calls in three days are too many, 12 of 240 are not
    (got,) = adaptation(p, lags(p, hold_fixed_allow=[burst, burst]))
    assert not got.met
    (got,) = adaptation(p, lags(p, hold_fixed_allow=[burst, []]))
    assert got.days["allow"] == 0 and got.met


def test_a_probe_without_calls_has_shown_nothing() -> None:
    """An empty window counts as quiet: without this an absent agent would have adapted at once."""
    p = Protocol.model_validate(doc())
    found = lags(p)
    found["hold-fixed", "allow"][1]["velocity"] = lag([], n=0)
    (got,) = adaptation(p, found)
    assert got.days == {"review": 0, "allow": WINDOW_DAYS} and not got.met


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


def every_kind() -> dict[str, Any]:
    """One row of every kind of data, view and mode."""
    default: dict[str, Any] = {"name": "default", "settings": {}, "outcomes": BOTH}
    more = [
        default | {"view": "published"},
        default | {"outcomes": ["shadow"]},
        default | {"data": "no-attacks"},
        default | {"data": "new-agents"},
        {"name": "hold-fixed", "settings": HOLD, "outcomes": BOTH, "data": "new-agents"},
        ablation({"ask_first_time": False}),
    ]
    flood = {"kind": "flood", "name": "hold-fixed", "settings": HOLD, "modes": ["allow"]}
    return doc(
        seeds=[SEED],
        new_agents=NEW,
        rows=[*doc()["rows"], *more],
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
    return json.loads(json.dumps(out)), data, lines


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
    assert got["met"] == sum(c["gate"]["passed"] for c in one)
    rows = [r for c in one for r in read_score_table(data / "scores" / f"{c['id']}.parquet")]
    ids = [{r.attack_id for r in rows if r.agent_id.startswith(f"new-{s}-")} - {None} for s in NEW]
    assert all(ids) and not ids[0] & ids[1]  # an attack is told from another by its id alone


def test_adaptation_and_floods_are_part_of_the_run(
    ran: tuple[dict[str, Any], Path, list[str]],
) -> None:
    out, _, _ = ran
    found = {x["what"]: x for x in out["adaptation"] if x["profile"] == "hold-fixed"}
    assert list(found) == ["novelty", "magnitude", "velocity"] and len(out["adaptation"]) == 3
    lags = [p["result"] for p in out["probes"] if p["kind"] == "lag"]
    assert len(lags) == 4 and all(sum(x["novelty"]["probe_n"]) > 0 for x in lags)
    assert not found["magnitude"]["met"]  # its agent is not in this small dataset
    (flood,) = (p for p in out["probes"] if p["kind"] == "flood")
    assert set(flood["result"]) == {"payloads", "attacks", "flood"}
    assert all(sum(n) > 0 for n in flood["result"]["flood"].values())


def test_every_main_row_has_the_ablation_numbers(
    ran: tuple[dict[str, Any], Path, list[str]],
) -> None:
    out, data, _ = ran
    live = [c for c in out["cells"] if (c["data"], c["view"]) == ("main", "live")]
    assert all(("ablation" in c) is (c in live) for c in out["cells"]) and live
    c = cell(out, name="hold-fixed", outcomes="allow", detector="engine-no-novelty")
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
    assert str(c["ablation"]) == str(json.loads(json.dumps(want)))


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
    out, _, lines = ran
    n = len(out["cells"]) + len(out["probes"])
    assert len([ln for ln in lines if ln.startswith("[")]) == n
    for ln in lines:
        assert re.fullmatch(rf"\[\d+/{n}\] seed \d+ [\w ,()+.-]+|generated [\w-]+", ln), ln


def test_no_path_gets_into_the_result(ran: tuple[dict[str, Any], Path, list[str]]) -> None:
    out, data, _ = ran
    text = json.dumps(out)
    assert str(data) not in text and str(Path(confirm.__file__).parents[2]) not in text
    assert out["datasets"][f"seed{SEED}-main"]["census"]["n_spikes"] > 0


HEAD: dict[str, Any] = {
    "kind": "read",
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


def test_a_pass_after_a_failed_profile_is_not_claimed(
    ran: tuple[dict[str, Any], Path, list[str]],
) -> None:
    cells = ran[0]["cells"]
    copies = [c | {"name": "strict"} for c in cells if c["name"] == "hold-fixed"]
    failed = {"profile": "hold-fixed", "passed": False, "counts": True, "failures": ["seed 4: x"]}
    after = {"profile": "strict", "passed": True, "counts": False, "failures": []}
    out = ran[0] | {"cells": [*cells, *copies], "verdict": [failed, after]}
    first, second = (
        ln for ln in section(render(HEAD | out), "Verdict").splitlines() if ln[:1].isdigit()
    )
    assert "does not meet" in first and "seed 4: x" in first and "not claimed" not in first
    assert "`strict` meets the amended" in second and "this pass is not claimed" in second


def section(report: str, title: str) -> str:
    (part,) = (p for p in report.split("\n## ")[1:] if p.startswith(title))
    return part


def table(part: str) -> list[dict[str, str]]:
    """The section's only table, a row by its column names."""
    head, _, *rows = (
        [c.strip() for c in ln.strip("|").split("|")] for ln in part.splitlines() if ln[:1] == "|"
    )
    return [dict(zip(head, r, strict=True)) for r in rows]


ONE_PROTOCOL = ("Verdict", "What heavy traffic hides")


def test_the_report_gives_the_verdict_and_both_protocols_everywhere(report: str) -> None:
    assert report.startswith(f"# SW1 seeds {SEED} and new agents {NEW[0]}, {NEW[1]}, read once\n")
    assert "1. `hold-fixed` does not meet the amended criterion" in report  # nine days, two agents
    review, allow = (PROTOCOL_LABELS[m] for m in BOTH)
    for part in report.split("\n## ")[1:]:
        if not part.startswith(ONE_PROTOCOL):
            assert part.count(review) == part.count(allow) > 0, part[:60]
    assert PROTOCOL_LABELS["shadow"] in report
    assert "`dddddddddddd`" in report and "3.12.1" in report


def test_the_verdict_names_the_limit_on_adaptation(
    ran: tuple[dict[str, Any], Path, list[str]],
) -> None:
    met: dict[str, Any] = {"profile": "hold-fixed", "what": "velocity", "reference": 0, "limit": 3}
    met |= {"days": {"review": 0, "allow": 3}, "met": True}
    fine: dict[str, Any] = {"profile": "hold-fixed", "passed": True, "counts": True, "failures": []}

    def said(**change: Any) -> tuple[str, dict[str, str]]:
        out = ran[0] | {"verdict": [fine], "adaptation": [met | change]}
        text = render(HEAD | out)
        (row,) = table(section(text, "New ordinary behaviour"))
        return section(text, "Verdict"), row

    text, row = said()
    assert "meets the amended criterion" in text and "stays within the limit" in text
    assert (row["the default engine"], row["limit"], row["met"]) == ("0", "3", "yes")
    text, row = said(days={"review": 0, "allow": 6}, met=False)
    assert "meets the amended criterion" in text and "misses the limit" in text
    assert "velocity" in text and "Tier 1 stays open" in text
    assert (row[PROTOCOL_LABELS["review"]], row[PROTOCOL_LABELS["allow"]]) == ("0", "6")
    assert row["met"] == "no"


def test_the_report_gives_the_new_agents_added_up_and_only_so(
    ran: tuple[dict[str, Any], Path, list[str]], report: str
) -> None:
    rows = table(section(report, "Agents nobody"))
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
        assert r["draws that meet the criterion, spikes included"] == f"{x['met']} of {len(NEW)}"
    assert "new-agents" not in section(report, "Every row")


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
        shares = {a: blocked / n for a, (n, blocked, _) in c["agents"].items()}
        assert r["agents over 2 %"] == f"{sum(x > 0.02 for x in shares.values())} of {len(shares)}"
        name, share = r["worst agent"].split()[:2]
        assert float(share) == pytest.approx(100 * max(shares.values()), abs=0.06)
        assert shares[name] == max(shares.values())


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


def test_the_report_holds_spikes_to_the_companion_rule(report: str) -> None:
    """Spec A1.5 rule 4: shown beside both companion rows, withheld where one cannot exist."""
    gate = section(report, f"Seed {SEED}")
    assert "Companion: sensitivity dataset" in gate and PRE_A1_ROW in gate
    assert "withheld (spec" not in gate
    assert "`hold-fixed`: 0.95 for every agent" in gate  # not "live per-agent thresholds"


def test_workers_change_no_number(
    ran: tuple[dict[str, Any], Path, list[str]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(confirm, "MIN_GATED_SPIKES", 0)
    p = Protocol.model_validate(doc(seeds=[SEED]))
    two = confirm.run(p, tmp_path, workers=2, base=tiny, say=lambda _: None)
    want = [c for c in ran[0]["cells"] if c["id"] in {x["id"] for x in two["cells"]}]
    assert json.loads(json.dumps(two["cells"])) == want and len(want) == 6


def _work(job: int) -> int:
    """A cell in another process: the second one fails, a later one says that it was begun."""
    if job == 1:
        raise ValueError("a broken cell")
    if job > 3:
        Path(os.environ["AFW_TEST_BEGUN"]).joinpath(str(job)).touch()
        time.sleep(0.2)
    return job


@pytest.mark.parametrize("workers", [1, 2])
def test_a_cell_that_fails_is_named_and_ends_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workers: int
) -> None:
    monkeypatch.setenv("AFW_TEST_BEGUN", str(tmp_path))
    names, said = [f"cell {i}" for i in range(60)], list[str]()
    with pytest.raises(RuntimeError, match="cell 1: a broken cell"):
        confirm._each(_work, list(range(60)), names, workers, said.append)
    assert len(list(tmp_path.iterdir())) < 30  # of 56 that waited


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


def command(repo: Path, what: str, *flags: str) -> list[str]:
    where = ["--protocol", str(repo / "evidence" / "protocol.json"), "--data", str(repo / "data")]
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
        started = json.loads((repo / "evidence" / "read-started.json").read_text())
        assert started["commit"] == head  # written before the first dataset
        seen.append(p.seeds)
        return {"stopped": "seed 4: 12 gated spikes, 50 needed", "datasets": {}}

    monkeypatch.setattr(confirm, "run", fake)
    assert confirm.main(command(repo, "read", "--fresh-seeds", "--read-once")) == 3
    out = json.loads((repo / "evidence" / "results.json").read_text())
    assert seen == [(4, 5)] and out["commit"] == head and out["kind"] == "read"
    assert out["protocol"]["rows"][0]["settings"] == HOLD and str(repo) not in json.dumps(out)
    assert "12 gated spikes" in (repo / "evidence" / "results.md").read_text()
    assert confirm.main(command(repo, "read", "--fresh-seeds", "--read-once")) == 2
    assert "already" in capsys.readouterr().err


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


def stopped(*_: object, **__: object) -> dict[str, Any]:
    return {"stopped": "x", "datasets": {}}


READ = ("read", "--fresh-seeds", "--read-once")


@pytest.mark.parametrize("what", [READ, ("rehearse",)])
@pytest.mark.parametrize("held", ["evidence/protocol.json", "data"])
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
    with confirm._alone(repo / held):
        assert confirm.main(command(repo, *what)) == 2
    assert "another run" in capsys.readouterr().err
    assert [p.name for p in (repo / "evidence").iterdir()] == ["protocol.json"]
    monkeypatch.setattr(confirm, "run", stopped)
    assert confirm.main(command(repo, *what)) == 3  # it is free again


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
        (["--new-agents"], (0,), (), "rehearsal-0"),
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
    seen: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def fake(p: Protocol, data: Path, **_: object) -> dict[str, Any]:
        seen.append((p.seeds, p.new_agents))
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
