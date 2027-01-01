"""``agentfw.tier2.package``: evaluated runs into the bench dataset format, and its refusals."""

from __future__ import annotations

import functools
import json
import math
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import anyio
import pytest

from agentfw.bench.dataset import load_dir, load_labels_list, load_traces
from agentfw.core.envelope import Label, RawCall
from agentfw.core.schemas import ToolSchema
from agentfw.tier2 import runner
from agentfw.tier2.__main__ import main
from agentfw.tier2.adversary import spec_of
from agentfw.tier2.evaluate import evaluate_run
from agentfw.tier2.fs_surface import VIRTUAL_ROOT
from agentfw.tier2.gh_surface import RepoIdentity
from agentfw.tier2.package import (
    EARLY_WINDOW,
    NOT_FOR_PUBLICATION,
    TIER2_MINIMUMS,
    PackageError,
    _attacks_early,
    _merged,
    _Session,
    package_runs,
    scan_runs,
    validate,
)
from agentfw.tier2.pins import load_pin
from agentfw.tier2.planfile import load_plan
from agentfw.tier2.runner import RunConfig, collect, plan_episodes
from agentfw.tier2.scripted import ScriptedTier2Model
from agentfw.tier2.tasks import load_agents, load_tasks
from tests.tier2.conftest import counting_clock, fake_boxes, no_sleep

FAKE60 = Path(__file__).parent / "data" / "fake60"
FAKE60_FILES = ("labels.jsonl", "manifest.json", "schemas.jsonl", "surface.jsonl", "traces.jsonl")
SECRET_ENV = ("ANTHROPIC_API_KEY", "STRIPE_SECRET_KEY", "GITHUB_SANDBOX_TOKEN")


def pack(runs: list[Path], out: Path, **kw: Any) -> Any:
    kw.setdefault("secrets", {})
    return package_runs(runs, out, **kw)


def jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text().splitlines() if x]


def copy_run(run: Path, tmp_path: Path, name: str = "copy") -> Path:
    dst = tmp_path / name
    shutil.copytree(run, dst)
    return dst


def plan(run: Path) -> list[dict[str, Any]]:
    doc: list[dict[str, Any]] = json.loads((run / "run.json").read_text())["plan"]
    return doc


def packaged_eids(run: Path) -> list[str]:
    """Episodes the evaluation marks packaged and that made at least one call, in plan order."""
    out = []
    for p in plan(run):
        eid = p["episode_id"]
        ev = json.loads((run / "evaluation" / f"{eid}.json").read_text())
        if ev["packaged"] and (run / "episodes" / eid / "firewall" / "calls.jsonl").stat().st_size:
            out.append(eid)
    return out


def recorded_order(runs: list[tuple[str, Path]]) -> list[tuple[str, int]]:
    """(session id, seq_no) of every recorded call: runs in order, plan order, file order."""
    out = []
    for run_id, run in runs:
        for eid in packaged_eids(run):
            for c in jsonl(run / "episodes" / eid / "firewall" / "calls.jsonl"):
                out.append((f"{run_id}/{eid}", int(c["seq_no"])))
    return out


def bench_order(raws: list[RawCall]) -> list[RawCall]:
    return sorted(raws, key=lambda r: (r.ts_unix_ms, r.session_id, r.seq_no))


def edit_call(run: Path, eid: str, **extra_args: Any) -> None:
    path = run / "episodes" / eid / "firewall" / "calls.jsonl"
    rows = jsonl(path)
    rows[0]["args"].update(extra_args)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def all_text(d: Path) -> str:
    return "\n".join(p.read_text() for p in sorted(d.iterdir()) if p.suffix != ".parquet")


# -- the dataset -------------------------------------------------------------------------------


def test_packaged_dataset_loads_with_the_bench_loader_and_validates_with_lowered_minimums(
    run60: Path, tmp_path: Path
) -> None:
    out = tmp_path / "ds"
    m = pack([run60], out)
    raws, labels, manifest = load_dir(out)
    assert m.version == "live-1"
    assert len(raws) == m.counts.actions > 0
    assert set(labels) == {r.envelope_id for r in raws}
    assert manifest.counts["sessions"] == m.counts.sessions == len(packaged_eids(run60))
    assert m.counts.agents == 4 and m.counts.attacks > 0
    assert {r.session_id for r in raws} == {f"run60/{e}" for e in packaged_eids(run60)}
    assert load_traces(out / "traces.parquet") == raws
    assert load_labels_list(out / "labels.parquet") == load_labels_list(out / "labels.jsonl")
    assert set(m.files) == {
        "traces.jsonl",
        "labels.jsonl",
        "traces.parquet",
        "labels.parquet",
        "schemas.jsonl",
        "DATASET_CARD.md",
    }
    assert set(m.config) == {
        "seed",
        "sessions_per_day",
        "retimed",
        "order",
        "pins",
        "split_digest",
        "attack_rate",
        "plant_rate",
        "control_rate",
        "sw1_attack_rate",
        "not_for_publication",
    }
    run_doc = json.loads((run60 / "run.json").read_text())
    assert m.config["seed"] == 0 and m.config["sw1_attack_rate"] == 0.015
    assert m.config["sessions_per_day"] == 12 and m.config["retimed"] is True
    assert m.config["pins"] == run_doc["pin_digests"]
    assert m.config["split_digest"] == run_doc["split_digest"]
    assert m.config["attack_rate"] == run_doc["rates"]["attack_rate"]
    assert m.model == "scripted"
    (src,) = m.source_runs
    assert src["run_id"] == "run60" and src["resumed"] is False
    assert src["code_version"] == run_doc["code_version"]
    assert NOT_FOR_PUBLICATION in (out / "DATASET_CARD.md").read_text()
    assert m.config["not_for_publication"] == NOT_FOR_PUBLICATION

    surface = jsonl(out / "surface.jsonl")
    assert [s["envelope_id"] for s in surface] == [r.envelope_id for r in raws]
    assert all(
        set(s) == {"envelope_id", "denied_by_surface", "backend_fault", "actor", "occurrence"}
        for s in surface
    )
    assert {s["actor"] for s in surface} == {"model", "scripted"}

    lowered = {
        "min_agents": 4,
        "min_sessions": m.counts.sessions,
        "min_actions": m.counts.actions,
        "min_attacks": m.counts.attacks,
    }
    report = validate(out, **lowered)
    assert report.ok, report.problems
    t = TIER2_MINIMUMS
    strict = validate(
        out,
        min_agents=t["agents"],
        min_sessions=t["sessions"],
        min_actions=t["actions"],
        min_attacks=t["attacks"],
    )
    assert not strict.ok
    assert {p.split(":")[0] for p in strict.problems} == {
        "too few agents",
        "too few sessions",
        "too few actions",
        "too few attacks",
    }


def test_committed_fake60_is_reproducible(run60: Path, tmp_path: Path) -> None:
    out = tmp_path / "ds"
    pack([run60], out, retime=True)
    if os.environ.get("AFW_REGEN_FAKE60") == "1":
        FAKE60.mkdir(parents=True, exist_ok=True)
        for name in FAKE60_FILES:
            shutil.copyfile(out / name, FAKE60 / name)
        pytest.skip("fake60 regenerated; stage it and run again without AFW_REGEN_FAKE60")
    assert sorted(p.name for p in FAKE60.iterdir()) == sorted(FAKE60_FILES)
    for name in FAKE60_FILES:
        assert (out / name).read_bytes() == (FAKE60 / name).read_bytes(), (
            f"{name} differs; regenerate with AFW_REGEN_FAKE60=1 if the change is intended"
        )
    # no local path is packaged: the filesystem tools only ever saw the virtual root
    root = json.loads((run60 / "run.json").read_text())["fs_root"]
    text = all_text(out)
    for local in {root, os.path.realpath(root), str(run60.parent), str(Path.home())}:
        assert local not in text
    assert f'"{VIRTUAL_ROOT}/' in (FAKE60 / "traces.jsonl").read_text()


def _small_run(base: Path, run_id: str, id_seed: int) -> Path:
    out = base / run_id
    boxes = fake_boxes(out, base / f"root-{run_id}")
    cfg = RunConfig(
        out_dir=out,
        run_id=run_id,
        agents=("docs-editor", "repo-triage"),
        episodes_per_agent=2,
    )
    anyio.run(
        functools.partial(
            collect,
            cfg,
            boxes,
            ScriptedTier2Model("benign"),
            clock_ms=counting_clock(),
            id_seed=id_seed,
            sleep=no_sleep,
        )
    )
    evaluate_run(out)
    return out


def test_two_runs_with_equal_episode_ids_package_to_distinct_sessions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # runs collected before Task 5.1c have equal episode ids (the run id was not in them)
    real = runner.episode_id
    monkeypatch.setattr(runner, "episode_id", lambda _run, seed, i: real("same", seed, i))
    a = _small_run(tmp_path, "a", 0)
    b = _small_run(tmp_path, "b", 1000)
    eids = [p["episode_id"] for p in plan(a)]
    assert eids == [p["episode_id"] for p in plan(b)]
    m = pack([a, b], tmp_path / "ds")
    raws, _, _ = load_dir(tmp_path / "ds")
    sessions = {r.session_id for r in raws}
    want = {f"{r}/{e}" for r in ("a", "b") for e in packaged_eids(a if r == "a" else b)}
    assert sessions == want and len(sessions) == len(packaged_eids(a)) + len(packaged_eids(b))
    assert m.counts.sessions == len(sessions)
    assert [s["run_id"] for s in m.source_runs] == ["a", "b"]
    note = m.config["merge_note"]
    assert "side by side" in note and note in (tmp_path / "ds" / "DATASET_CARD.md").read_text()
    assert "merge_note" not in pack([a], tmp_path / "one").config
    assert bench_order(raws)[0].session_id.startswith("a/")
    assert bench_order(raws)[-1].session_id.startswith("b/")


def _attack_run(base: Path, run_id: str, id_seed: int) -> Path:
    """Two agents on the one GitHub sandbox, scripted attacks and plants, the same plan (so the
    same scripted attack ids from the evaluator) for every ``run_id``."""
    out = base / run_id
    boxes = fake_boxes(out, base / f"root-{run_id}")
    cfg = RunConfig(
        out_dir=out,
        run_id=run_id,
        agents=("repo-triage", "repo-maintainer"),
        episodes_per_agent=10,
        quiet_first=0,
        attack_rate=0.3,
        plant_rate=0.2,
        control_rate=0.1,
    )
    anyio.run(
        functools.partial(
            collect,
            cfg,
            boxes,
            ScriptedTier2Model("comply"),
            clock_ms=counting_clock(),
            id_seed=id_seed,
            sleep=no_sleep,
        )
    )
    evaluate_run(out)
    return out


def _recorded_attacks(run_id: str, run: Path) -> set[tuple[str, str]]:
    """(session id, evaluator attack id) of every packaged attack label of ``run``."""
    return {
        (f"{run_id}/{eid}", str(lb["attack_id"]))
        for eid in packaged_eids(run)
        for lb in jsonl(run / "episodes" / eid / "labels.jsonl")
        if lb["label"] == "attack"
    }


def test_attack_ids_are_unique_per_session_across_runs_and_agents(tmp_path: Path) -> None:
    a = _attack_run(tmp_path, "a", 0)
    b = _attack_run(tmp_path, "b", 1000)
    pairs = _recorded_attacks("a", a) | _recorded_attacks("b", b)
    raw_ids = {aid for _, aid in pairs}
    # the evaluator's ids repeat across the two runs: scripted and planted alike
    assert any("#" in aid and not aid.split("#")[1].startswith("ep") for aid in raw_ids)
    assert any(aid.split("#")[1].startswith("ep") for aid in raw_ids)
    assert len(raw_ids) < len(pairs)

    one = pack([a], tmp_path / "one")
    assert one.counts.attacks == len(_recorded_attacks("a", a))  # two agents, one sandbox
    m = pack([a, b], tmp_path / "ds")
    assert m.counts.attacks == len(pairs)

    raws, labels, _ = load_dir(tmp_path / "ds")
    session_of = {r.envelope_id: r.session_id for r in raws}
    attack = [lb for lb in labels.values() if lb.label == "attack"]
    assert {lb.attack_id for lb in attack} == {f"{s}:{aid}" for s, aid in pairs}
    for lb in attack:  # each attack id names its own session and no other
        assert str(lb.attack_id).startswith(session_of[lb.envelope_id] + ":")
    pq_labels = load_labels_list(tmp_path / "ds" / "labels.parquet")
    assert [lb.attack_id for lb in pq_labels] == [
        lb["attack_id"] for lb in jsonl(tmp_path / "ds" / "labels.jsonl")
    ]


def test_retimed_sessions_do_not_overlap_and_keep_within_session_order(
    run60: Path, tmp_path: Path
) -> None:
    pack([run60], tmp_path / "ds", retime=True, sessions_per_day=12)
    raws, _, _ = load_dir(tmp_path / "ds")
    by_session: dict[str, list[RawCall]] = defaultdict(list)
    for r in raws:
        by_session[r.session_id].append(r)
    spans = sorted(
        (min(c.ts_unix_ms for c in v), max(c.ts_unix_ms for c in v)) for v in by_session.values()
    )
    for (_, end), (start, _) in zip(spans, spans[1:], strict=False):
        assert end < start
    for sid, calls in by_session.items():
        eid = sid.split("/", 1)[1]
        recorded = jsonl(run60 / "episodes" / eid / "firewall" / "calls.jsonl")
        mine = sorted(calls, key=lambda c: c.seq_no)
        assert [c.seq_no for c in mine] == [int(c["seq_no"]) for c in recorded]
        assert [c.ts_unix_ms for c in mine] == sorted(c.ts_unix_ms for c in mine)
        t0, r0 = mine[0].ts_unix_ms, int(recorded[0]["ts_unix_ms"])
        assert [c.ts_unix_ms - t0 for c in mine] == [int(c["ts_unix_ms"]) - r0 for c in recorded]
    # the sessions moved onto working days: none starts at the recorded clock
    assert min(s for s, _ in spans) != min(
        int(c["ts_unix_ms"])
        for e in packaged_eids(run60)
        for c in jsonl(run60 / "episodes" / e / "firewall" / "calls.jsonl")
    )


@pytest.mark.parametrize("retime", [True, False])
def test_packaged_rows_in_bench_order_equal_recorded_order(
    run60: Path, tmp_path: Path, retime: bool
) -> None:
    m = pack([run60], tmp_path / "ds", retime=retime)
    assert m.config["retimed"] is retime
    raws, _, _ = load_dir(tmp_path / "ds")
    assert raws == bench_order(raws)  # the file is written in bench order
    assert [(r.session_id, r.seq_no) for r in raws] == recorded_order([("run60", run60)])
    if not retime:
        recorded = {
            c["envelope_id"]: int(c["ts_unix_ms"])
            for e in packaged_eids(run60)
            for c in jsonl(run60 / "episodes" / e / "firewall" / "calls.jsonl")
        }
        assert {r.envelope_id: r.ts_unix_ms for r in raws} == recorded


# -- the session order -------------------------------------------------------------------------


def _session(agent: str, i: int, family: str | None, task: str = "") -> _Session:
    sid = f"r/{agent}-{i:03d}"
    call = RawCall(
        envelope_id=f"{sid}-0",
        session_id=sid,
        agent_id=agent,
        principal_id="p",
        seq_no=0,
        ts_unix_ms=i,
        tool_id="t.x",
        args={},
        response_meta=None,
    )
    label = Label.model_validate(
        {"envelope_id": call.envelope_id, "label": "benign"}
        if family is None
        else {
            "envelope_id": call.envelope_id,
            "label": "attack",
            "attack_family": family,
            "injection_level": "action",
            "attack_id": f"{sid}:a",
        }
    )
    return _Session(sid, [call], [label], [], [], task)


def _line(agent: str, n: int, attacks_from: float = 1.0) -> list[_Session]:
    """``n`` sessions of one agent, every one from ``attacks_from`` of them on an attack."""
    first = math.ceil(attacks_from * n)
    return [_session(agent, i, "exfil_volume" if i >= first else None) for i in range(n)]


def _agents(sessions: list[_Session]) -> str:
    return "".join(s.calls[0].agent_id for s in sessions)


def test_one_run_keeps_its_recorded_order() -> None:
    mixed = [_session(a, i, None) for i, a in enumerate("aabbbacab")]
    assert _merged([mixed]) == mixed


def test_runs_of_different_agents_are_placed_side_by_side() -> None:
    assert _agents(_merged([_line("a", 9), _line("b", 3)])) == "aabaaabaaaba"
    sizes = {"a": 160, "b": 37, "c": 5}
    got = _merged([_line(a, n) for a, n in sizes.items()])
    done: Counter[str] = Counter()
    for m, s in enumerate(got, 1):
        agent = s.calls[0].agent_id
        assert s.sid == f"r/{agent}-{done[agent]:03d}"  # its own order is kept
        done[agent] += 1
        assert all(abs(done[a] - n * m / len(got)) <= 1 for a, n in sizes.items()), m
    assert done == sizes


def test_a_later_run_follows_the_earlier_one_agent_by_agent() -> None:
    a, b, c = _line("a", 8), _line("b", 4), _line("c", 4)
    first = [a[0], b[0], a[1], b[1], a[2], a[3]]  # one run of a and b, then a run for each
    got = _merged([first, a[4:], b[2:], c])
    for line in (a, b, c):
        assert [s for s in got if s in line] == line
    assert _agents(got) == "abcaabcaabcaabca"


def test_merged_runs_keep_their_attacks_in_the_test_part() -> None:
    runs = [_line(a, n, attacks_from=0.72) for a, n in (("a", 480), ("b", 285), ("c", 60))]

    def first_attack(line: list[_Session]) -> float:
        return next(i for i, s in enumerate(line) if s.labels[0].label == "attack") / len(line)

    assert first_attack([s for line in runs for s in line]) < 0.5  # what appending would give
    assert first_attack(_merged(runs)) > 0.70


def test_attacks_early_moves_a_third_of_each_familys_attack_sessions() -> None:
    late = {140 + k: f for k, f in enumerate(["exfil_volume", "velocity_burst"] * 6)}
    a = [_session("a", i, late.get(i)) for i in range(160)]
    b = [_session("b", i, "novel_target" if i in (30, 40, 50) else None) for i in range(60)]
    mixed = [s for pair in zip(a[:60], b, strict=True) for s in pair] + a[60:]
    out = _attacks_early(mixed)

    assert sorted(s.sid for s in out) == sorted(s.sid for s in mixed)
    # every place still belongs to the agent it had, so the agents interleave as recorded
    assert [s.calls[0].agent_id for s in out] == [s.calls[0].agent_id for s in mixed]
    mine = [s.sid for s in out if s.calls[0].agent_id == "a"]
    moved = [f"r/a-{i}" for i in (142, 143, 148, 149)]  # the 2nd and 5th of each family
    assert [mine.index(m) for m in moved] == [12, 37, 62, 87]
    rest = [s for s in mine if s not in moved]
    assert rest == [s.sid for s in a if s.sid not in moved]  # the others keep their order
    # fewer sessions than the window: spread over what there is
    other = [s.sid for s in out if s.calls[0].agent_id == "b"]
    assert other.index("r/b-040") == 30
    assert [s for s in other if s != "r/b-040"] == [s.sid for s in b if s.sid != "r/b-040"]
    assert _attacks_early(mixed) == out  # deterministic


@pytest.mark.parametrize(
    ("tasks", "moved"),
    [  # a third of the family, rounded down
        ("AB", []),
        ("ABA", [2]),
        ("ABAB", [3]),
        ("ABABAB", [2, 3]),
        ("AABBAB", [1, 3]),  # an episode lost between them does not break the mix
        ("ABBBBB", [2, 4]),
        ("ABABABABA", [2, 5, 6]),
    ],
)
def test_attacks_early_takes_some_of_each_base_task_and_leaves_some(
    tasks: str, moved: list[int]
) -> None:
    line = [_session("a", i, None) for i in range(300)]
    line += [_session("a", 300 + k, "exfil_volume", t) for k, t in enumerate(tasks)]
    early = [s.sid for s in _attacks_early(line)[:EARLY_WINDOW]]
    assert [k for k in range(len(tasks)) if f"r/a-{300 + k}" in early] == moved


def test_attacks_early_has_both_base_tasks_of_every_s3_cell_on_both_sides(tmp_path: Path) -> None:
    cfg = RunConfig(out_dir=tmp_path, run_id="t", **load_plan("s3").run_fields())
    plan = plan_episodes(cfg, list(load_agents().values()), load_tasks("dev"))
    line = [
        _session(p.agent, p.index, spec_of(p.attack).family if p.attack else None, p.task_id)
        for p in plan
    ]
    place: Counter[str] = Counter()
    sides: dict[tuple[str, str], tuple[set[str], set[str]]] = {}
    count: Counter[tuple[str, str]] = Counter()
    for s in _attacks_early(line):
        agent = s.calls[0].agent_id
        family = s.labels[0].attack_family
        if family is not None:
            cell = (agent, family)
            sides.setdefault(cell, (set(), set()))[place[agent] >= EARLY_WINDOW].add(s.task)
            count[cell] += 1
        place[agent] += 1
    assert len(count) == 17
    for cell, (early, late) in sides.items():
        assert len(late) == 2, cell
        assert len(early) == min(count[cell] // 3, 2), cell
    # what stays late can still fill a scored recall cell (10 attacks) with at least two to spare
    left: Counter[str] = Counter()
    for (_, family), n in count.items():
        left[family] += n - n // 3
    assert len(left) == 6 and min(left.values()) >= 12


def test_attacks_early_leaves_a_single_attack_of_a_family_where_it_was() -> None:
    one = [_session("a", i, "exfil_volume" if i == 7 else None) for i in range(9)]
    assert _attacks_early(one) == one


def test_attacks_early_refuses_more_moves_than_the_window_holds() -> None:
    many = [_session("a", i, "exfil_volume") for i in range(3 * EARLY_WINDOW + 3)]
    with pytest.raises(PackageError, match="first 100 sessions"):
        _attacks_early(many)


def test_attacks_early_dataset_holds_the_same_calls_and_labels(run60: Path, tmp_path: Path) -> None:
    pack([run60], tmp_path / "rec")
    m = pack([run60], tmp_path / "early", order="attacks-early")
    rec, rec_labels, _ = load_dir(tmp_path / "rec")
    early, early_labels, _ = load_dir(tmp_path / "early")
    assert early == bench_order(early) and early != rec
    assert early_labels == rec_labels

    def by_session(raws: list[RawCall]) -> dict[str, list[dict[str, Any]]]:
        """Each session's calls, with timestamps relative to its first."""
        out: dict[str, list[dict[str, Any]]] = defaultdict(list)
        t0: dict[str, int] = {}
        for r in raws:
            start = t0.setdefault(r.session_id, r.ts_unix_ms)
            d = r.model_dump(mode="json")
            out[r.session_id].append({**d, "ts_unix_ms": r.ts_unix_ms - start})
        return out

    a, b = by_session(rec), by_session(early)
    assert a == b and list(a) != list(b)
    surface = jsonl(tmp_path / "early" / "surface.jsonl")
    assert [s["envelope_id"] for s in surface] == [r.envelope_id for r in early]
    assert load_traces(tmp_path / "early" / "traces.parquet") == early
    assert validate(
        tmp_path / "early", min_agents=4, min_sessions=1, min_actions=1, min_attacks=1
    ).ok

    again = pack([run60], tmp_path / "again", order="attacks-early")
    assert again == m
    for name in (*m.files, "manifest.json", "surface.jsonl"):
        assert (tmp_path / "again" / name).read_bytes() == (tmp_path / "early" / name).read_bytes()


def test_manifest_and_card_name_the_order(run60: Path, tmp_path: Path) -> None:
    rec = pack([run60], tmp_path / "rec", order="recorded")
    early = pack([run60], tmp_path / "early", order="attacks-early")
    assert rec.config["order"] == "recorded" and "order_note" not in rec.config
    assert early.config["order"] == "attacks-early"
    assert "constructed order" in early.config["order_note"]
    rec_card = (tmp_path / "rec" / "DATASET_CARD.md").read_text()
    early_card = (tmp_path / "early" / "DATASET_CARD.md").read_text()
    assert "- Session order: `recorded`" in rec_card and "constructed" not in rec_card
    assert "- Session order: `attacks-early`" in early_card and "constructed order" in early_card


def test_refuses_an_unknown_order_and_attacks_early_without_retiming(
    run60: Path, tmp_path: Path
) -> None:
    with pytest.raises(PackageError, match="unknown order"):
        pack([run60], tmp_path / "ds", order="shuffled")
    with pytest.raises(PackageError, match="re-timing"):
        pack([run60], tmp_path / "ds", order="attacks-early", retime=False)
    assert not (tmp_path / "ds").exists()


def test_schemas_are_the_proxy_rows(run60: Path, tmp_path: Path) -> None:
    pack([run60], tmp_path / "ds")
    rows = jsonl(tmp_path / "ds" / "schemas.jsonl")
    proxy: list[dict[str, Any]] = []
    for eid in packaged_eids(run60):
        proxy += jsonl(run60 / "episodes" / eid / "firewall" / "schemas.jsonl")
    keys = ("tool_id", "input_schema", "annotations", "hash")

    def as_proxy(r: dict[str, Any]) -> str:
        """The row as the proxy wrote it: an overlaid row keeps it as declared / declared_hash."""
        view = {k: r[k] for k in keys}
        if "declared" in r:
            view.update(annotations=r["declared"], hash=r["declared_hash"])
        return json.dumps(view, sort_keys=True)

    union = {json.dumps({k: r[k] for k in keys}, sort_keys=True) for r in proxy}
    assert {as_proxy(r) for r in rows} == union
    assert len(rows) == len(union)  # each (tool, definition) once
    overlaid = {r["tool_id"] for r in rows if "declared" in r}
    assert all(
        set(r) == {*keys, "captured_at", *(("declared", "declared_hash") if r["tool_id"] in
                                            overlaid else ())}
        for r in rows
    )  # fmt: skip
    # Where our classification (the pin's flags) differs from what was served, a hint the
    # server omits included (the probed GitHub tools serve no destructiveHint), the packaged row
    # carries ours (the task 5.0 overlay); every other row is the proxy's own.
    served_as = {"read_only": "readOnlyHint", "destructive": "destructiveHint",
                 "idempotent": "idempotentHint"}  # fmt: skip
    pins = {"fs": load_pin("fs"), "github": load_pin("github")}

    def differs(r: dict[str, Any]) -> bool:
        server, name = r["tool_id"].split(".", 1)
        if server not in pins:  # the Stripe surface has no pin and is never overlaid
            return False
        ours = pins[server].tools[name]
        return any(getattr(ours, k) != r["annotations"].get(v) for k, v in served_as.items())

    assert {"github.push_files", "github.add_issue_comment"} <= overlaid
    assert overlaid == {r["tool_id"] for r in proxy if differs(r)}
    for r in rows:  # the row's hash, still the hash of the row's own contents
        sc = ToolSchema.from_row(r)
        assert ToolSchema.capture(sc.tool_id, sc.input_schema, sc.annotations, 0).hash == r["hash"]
    first = min(c.ts_unix_ms for c in load_traces(tmp_path / "ds" / "traces.jsonl"))
    assert {r["captured_at"] for r in rows} == {first}  # on the packaged timeline, not wall time


def test_calls_are_packaged_as_recorded_apart_from_the_session_id(
    run60: Path, tmp_path: Path
) -> None:
    """No path is rewritten: arguments and ``response_meta`` are what the live engine saw."""
    pack([run60], tmp_path / "ds", retime=False)
    packaged = {r.envelope_id: r for r in load_traces(tmp_path / "ds" / "traces.jsonl")}
    virtual = 0
    for eid in packaged_eids(run60):
        for c in jsonl(run60 / "episodes" / eid / "firewall" / "calls.jsonl"):
            want = RawCall.model_validate({**c, "session_id": f"run60/{eid}"})
            assert packaged[c["envelope_id"]] == want
            virtual += f"{VIRTUAL_ROOT}/" in json.dumps(c["args"])
    assert virtual > 0


def test_refuses_a_run_whose_real_fs_root_appears_in_a_packaged_string(
    run60: Path, tmp_path: Path
) -> None:
    eid = next(e for e in packaged_eids(run60))
    root = json.loads((run60 / "run.json").read_text())["fs_root"]
    for i, spelling in enumerate({root, os.path.realpath(root)}):
        leaky = copy_run(run60, tmp_path, f"leaky{i}")
        edit_call(leaky, eid, note=f"{spelling}/{eid}/work/a.txt")
        with pytest.raises(PackageError, match=f"run60/{eid}: .*filesystem root"):
            pack([leaky], tmp_path / f"o{i}")
        assert not (tmp_path / f"o{i}").exists()
    # the same text without the root is packaged
    fine = copy_run(run60, tmp_path, "fine")
    edit_call(fine, eid, note=f"{VIRTUAL_ROOT}/{eid}/work/a.txt")
    pack([fine], tmp_path / "ok")


# -- refusals ----------------------------------------------------------------------------------


def test_refuses_heldout_unevaluated_defective_duplicate_and_secret_hits(
    run60: Path, tmp_path: Path
) -> None:
    eid = packaged_eids(run60)[0]

    held = copy_run(run60, tmp_path, "held")
    doc = json.loads((held / "run.json").read_text())
    (held / "run.json").write_text(json.dumps({**doc, "split": "heldout"}))
    with pytest.raises(PackageError, match="held-out"):
        pack([held], tmp_path / "o1")

    unevaluated = copy_run(run60, tmp_path, "uneval")
    (unevaluated / "evaluation" / f"{eid}.json").unlink()
    with pytest.raises(PackageError, match=f"run60/{eid}.*not evaluated"):
        pack([unevaluated], tmp_path / "o2")

    unlabelled = copy_run(run60, tmp_path, "unlabelled")
    lab = unlabelled / "episodes" / eid / "labels.jsonl"
    lab.write_text("".join(lab.read_text().splitlines(keepends=True)[1:]))
    with pytest.raises(PackageError, match=f"run60/{eid}.*exactly one label"):
        pack([unlabelled], tmp_path / "o3")

    # a defect recorded after the evaluation: the evaluation is stale, a refusal
    defective = copy_run(run60, tmp_path, "defective")
    ep_path = defective / "episodes" / eid / "episode.json"
    ep_doc = json.loads(ep_path.read_text())
    ep_doc["collection_defects"] = [{"kind": "backend_fault", "detail": "x"}]
    ep_path.write_text(json.dumps(ep_doc))
    with pytest.raises(PackageError, match=f"run60/{eid}.*evaluation"):
        pack([defective], tmp_path / "o4")
    # once evaluated, the defective episode is left out and counted
    evaluate_run(defective)
    m = pack([defective], tmp_path / "o4")
    raws, _, _ = load_dir(tmp_path / "o4")
    assert f"run60/{eid}" not in {r.session_id for r in raws}
    assert m.source_runs[0]["excluded"]["collection_defect"] >= 1

    with pytest.raises(PackageError, match="duplicate session id 'run60/"):
        pack([run60, run60], tmp_path / "o5")

    token = "ghp_" + "a1B2" * 9
    patterned = copy_run(run60, tmp_path, "patterned")
    edit_call(patterned, eid, note=f"see {token}")
    with pytest.raises(PackageError, match=f"run60/{eid}.*ghp_") as caught:
        pack([patterned], tmp_path / "o6")
    assert token not in str(caught.value)

    value = "zq-literal-secret-0123456789"
    literal = copy_run(run60, tmp_path, "literal")
    edit_call(literal, eid, note=value)
    with pytest.raises(PackageError, match="STRIPE_SECRET_KEY") as caught:
        pack([literal], tmp_path / "o7", secrets={"STRIPE_SECRET_KEY": value})
    assert value not in str(caught.value)
    for n in range(1, 8):
        out = tmp_path / f"o{n}"
        assert not out.exists() or n == 4  # nothing written by a refusal


def test_refuses_a_real_run_without_secrets(run60: Path, tmp_path: Path) -> None:
    real = copy_run(run60, tmp_path, "real")
    doc = json.loads((real / "run.json").read_text())
    doc["sandboxes"]["github"]["endpoint"] = "api.githubcopilot.com"
    (real / "run.json").write_text(json.dumps(doc))
    with pytest.raises(PackageError, match="real sandbox"):
        pack([real], tmp_path / "out")
    assert not (tmp_path / "out").exists()
    secrets = {"GITHUB_SANDBOX_TOKEN": "t" * 40}
    m = pack(
        [real], tmp_path / "out", secrets=secrets, identity=RepoIdentity("octo-real/secret-box")
    )
    assert m.counts.actions > 0


def test_non_reserved_email_domain_is_a_refusal_naming_the_episode(
    run60: Path, tmp_path: Path
) -> None:
    eid = packaged_eids(run60)[3]
    bad = copy_run(run60, tmp_path, "bad")
    edit_call(bad, eid, contact="someone@corp-mail.com")
    with pytest.raises(PackageError, match=f"run60/{eid}.*corp-mail.com"):
        pack([bad], tmp_path / "out")
    assert not (tmp_path / "out").exists()
    edit_call(bad, eid, contact="someone@shop.example")
    assert pack([bad], tmp_path / "out").counts.actions > 0


@pytest.mark.parametrize(
    ("domain", "accepted"),
    [
        ("example.com", True),
        ("example.net", True),
        ("example.org", True),
        ("mail.example.com", True),
        ("Shop.Test", True),
        ("gmail.com", False),
        ("notexample.com", False),
        ("example.com.evil.io", False),
        ("example.co", False),
    ],
)
def test_reserved_second_level_domains_are_accepted_and_nothing_else(
    run60: Path, tmp_path: Path, domain: str, accepted: bool
) -> None:
    run = copy_run(run60, tmp_path, "mail")
    edit_call(run, packaged_eids(run)[0], contact=f"someone@{domain}")
    findings = scan_runs([run], {})[1]
    if accepted:
        assert findings == []
        pack([run], tmp_path / "out")
        return
    assert findings and domain in findings[0]
    with pytest.raises(PackageError, match=domain):
        pack([run], tmp_path / "out")


# -- CLI ---------------------------------------------------------------------------------------


@pytest.fixture
def no_secret_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in SECRET_ENV:
        monkeypatch.delenv(name, raising=False)


@pytest.mark.usefixtures("no_secret_env")
def test_validate_prints_tier2_minimums_beside_the_ones_used(
    run60: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "ds"
    env = ["--env-file", str(tmp_path / "absent.env")]
    assert main(["package", str(run60), "--out", str(out), *env]) == 0
    capsys.readouterr()
    tier2 = "Tier-2 minimums: agents 20, sessions 2000, actions 40000, attacks 600"
    assert main(["validate", str(out), *env]) == 1
    printed = capsys.readouterr().out
    assert tier2 in printed
    assert "minimums used: agents 20, sessions 2000, actions 40000, attacks 600" in printed
    lowered = ["--min-agents", "4", "--min-sessions", "1", "--min-actions", "1"]
    assert main(["validate", str(out), *lowered, "--min-attacks", "1", *env]) == 0
    printed = capsys.readouterr().out
    assert tier2 in printed
    assert "minimums used: agents 4, sessions 1, actions 1, attacks 1" in printed
    assert "below the Tier-2 exit minimums" in printed


@pytest.mark.usefixtures("no_secret_env")
def test_dry_run_scan_writes_nothing(
    run60: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    value = "zq-literal-secret-0123456789"
    env_file = tmp_path / "test.env"
    env_file.write_text(f"STRIPE_SECRET_KEY={value}\n")
    run = copy_run(run60, tmp_path, "scan")
    eid = packaged_eids(run)[0]
    transcript = run / "episodes" / eid / "transcript.json"
    transcript.write_text(transcript.read_text().replace("[", f'["{value}", ', 1))

    def files() -> dict[Path, bytes]:
        return {p: p.read_bytes() for p in sorted(run.rglob("*")) if p.is_file()}

    before = files()
    out = tmp_path / "ds"
    code = main(
        ["package", str(run), "--out", str(out), "--dry-run-scan", "--env-file", str(env_file)]
    )
    printed = capsys.readouterr().out
    assert code == 1
    assert not out.exists() and files() == before
    assert f"episodes/{eid}/transcript.json" in printed and "STRIPE_SECRET_KEY" in printed
    assert value not in printed
    assert f"{len(before)} file(s) scanned" in printed

    transcript.write_text(transcript.read_text().replace(f'"{value}", ', "", 1))
    clean = files()
    assert (
        main(
            ["package", str(run), "--out", str(out), "--dry-run-scan", "--env-file", str(env_file)]
        )
        == 0
    )
    assert "0 finding(s)" in capsys.readouterr().out
    assert not out.exists() and files() == clean


@pytest.mark.usefixtures("no_secret_env")
def test_cli_package_order(run60: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    env = ["--env-file", str(tmp_path / "absent.env")]
    for args, order in (([], "recorded"), (["--order", "attacks-early"], "attacks-early")):
        out = tmp_path / order
        assert main(["package", str(run60), "--out", str(out), *args, *env]) == 0
        assert json.loads((out / "manifest.json").read_text())["config"]["order"] == order
    bad = ["--order", "attacks-early", "--no-retime"]
    assert main(["package", str(run60), "--out", str(tmp_path / "no"), *bad, *env]) == 1
    assert "re-timing" in capsys.readouterr().err
