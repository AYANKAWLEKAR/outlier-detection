"""Read fresh simulated data once, for a protocol that was committed before the data existed.

    python -m agentfw.bench.confirm rehearse --protocol P.json --data DIR [--workers N]
    python -m agentfw.bench.confirm read --protocol P.json --data DIR --fresh-seeds --read-once
        [--workers N]
    python -m agentfw.bench.confirm report --results FILE.json

    python -m agentfw.bench.confirm rehearse ... --seeds 120 121 122 --new-agents 130 131

::

    both flags, no result yet, tree clean, protocol committed, the code it names, seeds fresh?
        | no: the reason is named, exit 2                    | yes
        v                                                    v
      refused                          read-started.json -> generate every dataset
                                                             v
      results.json <- verdict <- every cell <- 50 gated spikes in every main dataset?
          v                                           no: recorded, nothing is replayed, exit 3
      results.md, exit 0

Exit 1: an error ended the run before its result. Exit 4: ``results.json`` is there and its text
could not be made. ``report`` makes the ``.md`` beside any result again, from that file alone.

``read`` runs once, and a folder holds one read. Its start (``read-started.json``) and its result
are written beside the protocol, where git shows them; commit both. A run that broke off starts
again from zero: a replay is deterministic, so nothing is gained by resuming. It may do so from a
later commit if only the driver was repaired. A repair is possible because until the last cell only
names are printed: nobody has seen a number. :mod:`agentfw.bench.confirm_start` holds these rules.
Leave the package alone while a read is at work: a change ends the read with its next cell, and one
that is taken back before that is not seen.

``rehearse`` is the same run on seeds that may be looked at, 0 (which guided every choice) or any
from 100 on; it writes ``rehearsal-<seeds>-new-<draws>.json`` and ``.md``, marked as no evidence.
While a run is at work, a second one with the same data folder, or with a protocol in the same
folder, is refused.

What is judged, per profile in the order of the protocol:

* the amended criterion (spec A1.7) on every seed under both protocols. The driver holds no limit
  of its own: a cell passes or fails by :func:`agentfw.bench.metrics.gate_preview`, on the rows
  :mod:`agentfw.bench.gate` would have judged;
* the user's rule on adaptation (:func:`adaptation`), all seeds added up, for a new value, a new
  amount and a new call rate.

:func:`tier1` makes one sentence of both. Everything else is described and decides nothing: a
dropped look-up, other engines, replays that really block, agents nobody has tuned anything on
(:mod:`agentfw.bench.new_agents`, their draws added up), floods. An error there is the result of
that cell and the run goes on; one in a cell the verdict needs ends it with the cell's name.

Every cell's score table stays in ``DIR/scores``, so a later question needs no second read.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import platform
import re
import shlex
import sys
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import BrokenExecutor, ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, fields
from functools import lru_cache, partial
from multiprocessing import parent_process
from multiprocessing.process import BaseProcess
from pathlib import Path
from threading import Thread
from typing import Any, Literal, Self, cast

import numpy as np
import orjson
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    ValidationError,
    field_validator,
    model_validator,
)

from agentfw.bench import flood_probe, lag_probe, workflow_probe
from agentfw.bench.ablation import ablation_row
from agentfw.bench.confirm_report import NEW, REFERENCE, SPIKES, in_days, render
from agentfw.bench.confirm_start import (
    STARTED,
    Refused,
    alone,
    begin,
    end,
    git,
    ignored,
    listed,
    not_as_in,
    not_the_same_read,
    root_of,
    spent,
    write_whole,
)
from agentfw.bench.dataset import dataset_id, live_hints, load_dir
from agentfw.bench.gate import (
    PRE_A1_ROW,
    dataset_census,
    preview_from_json,
    sensitivity_refusal,
    thresholds_of,
)
from agentfw.bench.live_split import gate_rows
from agentfw.bench.metrics import COLD_START_BUCKETS, GatePreview, gate_preview
from agentfw.bench.new_agents import write_agents
from agentfw.bench.registry import ENGINE_VARIANTS, make_bench_detector, make_detector
from agentfw.bench.replay import (
    PROTOCOL_LABELS,
    OutcomeMode,
    ScoreRow,
    SplitSpec,
    canonical_hash,
    read_score_table,
    replay,
    write_score_table,
)
from agentfw.bench.sweeps import PRE_A1_SWITCHES
from agentfw.core.config import PROFILES, EngineConfig, ProfileName, profile_config
from agentfw.core.envelope import Label, RawCall
from agentfw.core.hints import ToolHint
from agentfw.synth.generate import GenerateConfig, generate, sw1_config

__all__ = [
    "REFERENCE",
    "Adaptation",
    "Probe",
    "Protocol",
    "Row",
    "Verdict",
    "adaptation",
    "load_protocol",
    "main",
    "refusal",
    "run",
    "tier1",
    "verdict",
]

#: The package that runs. A read refuses when it is not the tree whose commit it would record.
CODE = Path(__file__).resolve().parents[1]
#: Seed 0 guided every choice, seeds 1 to 3 stay closed (decision 016), and from 100 on the tests,
#: the reviews and the rehearsals generate what they like.
FRESH = range(4, 100)
#: A dataset with fewer spikes in the gated cell is not valid (spec A1.4, D-026).
MIN_GATED_SPIKES = 50
#: The user's rule of 2026-11-16: after so many days a new ordinary behaviour is no longer flagged.
MAX_LAG_DAYS = 3
RESULTS = "results.json"
_PROGRAM = "agentfw.bench.confirm"
_REHEARSED = "A rehearsal decides nothing. On fresh seeds the same results would say:"
_BOTH: tuple[OutcomeMode, OutcomeMode] = ("review", "allow")
_FIELDS = frozenset(f.name for f in fields(EngineConfig))

DataName = Literal["main", "sensitivity", "no-attacks", "new-agents"]


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class _Named(_Frozen):
    """A named engine configuration: the default one with ``settings`` on top."""

    name: str
    settings: dict[str, Any]

    @field_validator("settings")
    @classmethod
    def _known(cls, v: dict[str, Any]) -> dict[str, Any]:
        if unknown := sorted(set(v) - _FIELDS):
            raise ValueError(f"unknown engine settings: {unknown}")
        EngineConfig().replace(**v)  # its own checks
        return v

    def config(self) -> EngineConfig:
        return EngineConfig().replace(**self.settings)

    def _starts(self, detector: str = "engine") -> None:
        """An engine refuses some settings together, or without a detector they work through. That
        is found here: in the middle of a read it would cost the seeds."""
        try:
            make_detector(detector, cfg=self.config(), hints={"x.get": ToolHint(kind="read")})
        except ValueError as err:
            raise ValueError(f"{self.name}: {err}") from err

    def keeps_its_name(self, detector: str) -> bool:
        """``default`` and the names of the profiles stand for exactly that engine."""
        if self.name == REFERENCE:
            return not self.settings and detector == "engine"
        if self.name in PROFILES:
            its_own = profile_config(cast(ProfileName, self.name))
            return self.config() == its_own and detector == "engine"
        return True


class Row(_Named):
    """One line of the protocol: a configuration on one kind of data under some replay modes.

    ``view`` ``"live"`` is what a proxy sees: declared read and write tools, a call scored before
    its response exists. ``"published"`` is what ``python -m agentfw.bench.gate`` computes."""

    outcomes: tuple[OutcomeMode, ...]
    data: DataName = "main"
    view: Literal["live", "published"] = "live"
    detector: str = "engine"
    first_seed_only: bool = False

    @model_validator(mode="after")
    def _fits(self) -> Self:
        if self.detector not in ENGINE_VARIANTS:
            raise ValueError(f"unknown engine variant {self.detector!r}")
        if not self.outcomes or len(set(self.outcomes)) != len(self.outcomes):
            raise ValueError(f"{self.name}: no outcome mode, or one given twice")
        if (one := set(_BOTH) & set(self.outcomes)) and one != set(_BOTH):
            raise ValueError(f"{self.name}: both protocols or neither (spec A1.5 rule 1)")
        self._starts(self.detector)
        return self


_MODES: dict[str, tuple[str, ...]] = {
    "lag": _BOTH,
    "workflow": workflow_probe.OPERATORS,
    "flood": ("allow",),
}


class Probe(_Named):
    """``lag``: how long new ordinary behaviour is flagged, under replay modes. ``workflow``: how
    long a dropped step is, by what the person does. ``flood``: what heavy traffic hides."""

    kind: Literal["lag", "workflow", "flood"]
    modes: tuple[str, ...]

    @model_validator(mode="after")
    def _fits(self) -> Self:
        known = _MODES[self.kind]
        if not self.modes or set(self.modes) - set(known):
            raise ValueError(f"the modes of a {self.kind} probe are {known}, not {self.modes}")
        if len(set(self.modes)) != len(self.modes):  # its seeds would be added up twice
            raise ValueError(f"{self.name}: a mode of the {self.kind} probe is given twice")
        self._starts()
        return self


class Protocol(_Frozen):
    """What is computed on which seeds, and which profiles are judged, in order (:func:`verdict`).
    ``code``: the git tree of the package the protocol was frozen with. ``new_agents``: the seeds of
    the draws of new agents, which the rows on that data run on."""

    code: str = Field(pattern="^[0-9a-f]{40}$")
    seeds: tuple[NonNegativeInt, ...]
    new_agents: tuple[NonNegativeInt, ...]
    judged: tuple[ProfileName, ...]
    rows: tuple[Row, ...]
    probes: tuple[Probe, ...]

    @model_validator(mode="after")
    def _complete(self) -> Self:
        every = [*self.seeds, *self.new_agents]
        if not self.seeds or len(set(every)) != len(every):
            raise ValueError("seeds: none, or one given twice")
        if bool(self.new_agents) != any(r.data == "new-agents" for r in self.rows):
            raise ValueError("rows on new agents need draws of them, and draws need such rows")
        rows = [(r.name, r.data, r.view, r.detector) for r in self.rows]
        probes = [(x.name, x.kind) for x in self.probes]
        if len(set(rows)) != len(rows) or len(set(probes)) != len(probes):
            raise ValueError("a row or a probe is given twice")
        if not self.judged or len(set(self.judged)) != len(self.judged):
            raise ValueError("no profile is judged, or one is judged twice")
        engines: dict[tuple[str, str], dict[str, Any]] = {}
        for x in (*self.rows, *self.probes):
            detector = x.detector if isinstance(x, Row) else "engine"
            if not x.keeps_its_name(detector):
                raise ValueError(f"{x.name!r} is another engine: this one needs another name")
            if engines.setdefault((x.name, detector), x.settings) != x.settings:
                raise ValueError(f"{x.name!r} stands for two configurations")
        for name in self.judged:
            for data in ("main", "sensitivity"):
                self._judging_row(name, data)
            self._probe("lag", name, _BOTH)
            self._probe("workflow", name, workflow_probe.OPERATORS)
        self._judging_row(REFERENCE, "main")  # what it does is told beside the verdict (A6.2)
        self._probe("lag", REFERENCE, _BOTH)
        if self._judging_row(PRE_A1_ROW, "main").settings != PRE_A1_SWITCHES:
            raise ValueError("the companion row's settings are not PRE_A1_SWITCHES")
        ids = [c.id for c in _cells(self)]
        if len(set(ids)) != len(ids):
            one = next(i for i in ids if ids.count(i) > 1)
            raise ValueError(f"two cells would keep their scores under {one}")
        return self

    def _probe(self, kind: str, name: str, modes: Sequence[str]) -> None:
        probe = next((x for x in self.probes if (x.name, x.kind) == (name, kind)), None)
        if probe is None or set(modes) - set(probe.modes):
            raise ValueError(f"no {kind} probe of {name!r} under {', '.join(modes)}")

    def _judging_row(self, name: str, data: str) -> Row:
        """The row a judgement needs (spec A1.5): live view, plain engine, both protocols, every
        seed."""
        for r in self.rows:
            if (r.name, r.data, r.view, r.detector) == (name, data, "live", "engine"):
                if r.first_seed_only or not set(_BOTH) <= set(r.outcomes):
                    raise ValueError(f"{name!r} on {data} data must run on every seed, under both")
                return r
        raise ValueError(f"no row for {name!r} on {data} data in the live view")


def load_protocol(path: Path) -> Protocol:
    return Protocol.model_validate_json(path.read_bytes())


# --- may it start? --------------------------------------------------------------------------------


def _package(root: Path) -> str:
    return CODE.relative_to(root).as_posix()


def _code(root: Path) -> str:
    """The git tree of the package that runs, in the last commit."""
    return git(root, "rev-parse", f"HEAD:{_package(root)}")


def refusal(protocol: Path, data: Path, *, fresh_seeds: bool, read_once: bool) -> str | None:
    """Why a read may not start; ``None`` when it may."""
    if not (fresh_seeds and read_once):
        return "a read needs both --fresh-seeds and --read-once"
    protocol, data = protocol.resolve(), data.resolve()
    here = protocol.parent
    if (root := root_of(here)) is None:
        return f"{protocol.name} is in no git repository"
    name, own, result = (
        x.relative_to(root).as_posix() for x in (protocol, here / STARTED, here / RESULTS)
    )
    if (here / RESULTS).exists() or git(root, "rev-list", "--all", "--full-history", "--", result):
        return f"{result} already holds a read"
    if not CODE.is_relative_to(root):
        return "the code that would run is not the code of the protocol's repository"
    if not git(root, "ls-files", "--", name):
        return f"{name} is not committed"
    try:
        p = load_protocol(protocol)
    except ValidationError as err:
        return _gaps(err)
    seeds = (*p.seeds, *p.new_agents)
    if (why := spent(root, own, seeds)) is not None:
        return why
    everything = ("status", "--porcelain", "-z", "--no-renames", "--untracked-files=all")
    if changed := [x[3:] for x in listed(root, *everything) if x[3:] != own]:
        return f"changed since the freeze: {', '.join(changed)}"
    if hidden := not_as_in("HEAD", root, _package(root)):  # the tree is clean: git ignores them
        return f"git ignores {', '.join(hidden)}: the commit would not say what ran"
    if data.is_relative_to(CODE):
        inside = data.relative_to(root).as_posix()
        return f"the data folder {inside} is inside the package, and a read ends when that changes"
    if ignored(root, here / STARTED):
        return f"git ignores {own}: nobody would see that a read began"
    if data.is_relative_to(root) and not ignored(root, data / "x"):
        return f"git does not ignore the data folder {data.relative_to(root).as_posix()}"
    if old := [s for s in seeds if s not in FRESH]:
        return f"seed {', '.join(map(str, old))} is not fresh"
    if (code := _code(root)) != p.code:
        return f"the code is {code[:12]}, and the protocol was frozen with {p.code[:12]}"
    return not_the_same_read(root, own, name, _package(root))


def _gaps(err: ValidationError) -> str:
    return "the protocol: " + "; ".join(e["msg"] for e in err.errors())


# --- the cells ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Cell:
    """One replay (``spec`` a :class:`Row`) or one probe measurement on one dataset."""

    seed: int
    spec: Row | Probe
    mode: str

    @property
    def dataset(self) -> str:
        """The folder it reads; the stream without attacks is the main one, filtered in memory."""
        kind = self.spec.data if isinstance(self.spec, Row) else "main"
        return _folder(self.seed, "main" if kind == "no-attacks" else kind)

    @property
    def label(self) -> str:
        s = self.spec
        if isinstance(s, Probe):
            return f"seed {self.seed} {s.kind} probe, {s.name}, {self.mode}"
        return f"seed {self.seed} {s.data}, {s.name}, {s.detector}, {s.view}, {self.mode}"

    @property
    def id(self) -> str:
        return re.sub(r"[^\w]+", "-", self.label).strip("-").lower()


def _folder(seed: int, data: str) -> str:
    return f"seed{seed}-{data}"


def _cells(p: Protocol) -> list[_Cell]:
    """Seed by seed, so that a process reads a dataset once for many cells."""

    def on(row: Row) -> Sequence[int]:
        every = p.new_agents if row.data == "new-agents" else p.seeds
        return every[:1] if row.first_seed_only else every

    rows = [_Cell(seed, row, mode) for row in p.rows for seed in on(row) for mode in row.outcomes]
    probes = [_Cell(seed, probe, m) for probe in p.probes for seed in p.seeds for m in probe.modes]
    return sorted(rows, key=lambda c: c.seed) + sorted(probes, key=lambda c: c.seed)


def _decides(p: Protocol, cell: _Cell) -> bool:
    """Whether the verdict or the gate tables of the judged profiles need the cell. Any other one
    may fail: then its error is its result."""
    s = cell.spec
    if isinstance(s, Probe):
        return s.kind == "lag" and s.name in (*p.judged, REFERENCE)
    if (s.view, s.detector) != ("live", "engine") or cell.mode not in _BOTH:
        return False
    return s.name in {"main": (*p.judged, PRE_A1_ROW), "sensitivity": p.judged}.get(s.data, ())


@lru_cache(maxsize=1)
def _load(d: str) -> tuple[list[RawCall], dict[str, Label]]:
    raws, labels, _ = load_dir(d)
    return raws, labels


def _measure(job: tuple[Path, _Cell]) -> dict[str, Any]:
    data, cell = job
    d, s = data / cell.dataset, cell.spec
    head: dict[str, Any] = {"id": cell.id, "seed": cell.seed, "name": s.name}
    if isinstance(s, Probe):
        cfg, hints, mode = s.config(), live_hints(d), cast(Any, cell.mode)
        if s.kind == "lag":
            result = lag_probe.measure_detailed(
                d, cfg, mode, hints=hints, score_view="pre_response"
            )
        elif s.kind == "workflow":
            result = workflow_probe.measure(d, cfg, mode, hints=hints)
        else:
            result = flood_probe.measure(d, cfg, hints=hints)
        return head | {"kind": s.kind, "mode": cell.mode, "result": result}
    raws, labels = _load(str(d))
    if s.data == "no-attacks":
        raws = [r for r in raws if not ((x := labels.get(r.envelope_id)) and x.label == "attack")]
    live = s.view == "live"
    seen: dict[str, Any] = {"hints": live_hints(d)} if live else {}
    engine = make_bench_detector(s.detector, d, cfg=s.config(), **seen)
    rows = replay(
        raws,
        labels,
        engine,
        SplitSpec(),
        outcomes=cast(Any, cell.mode),
        score_view="pre_response" if live else "full",
    )
    write_score_table(rows, _scores(data, cell.id))
    head |= {"data": s.data, "detector": s.detector, "view": s.view, "outcomes": cell.mode}
    head |= _summary(rows)
    head["cold_start"] = _first_uses(rows)
    if live and s.data == "main":
        head["ablation"] = asdict(ablation_row(s.detector, rows, engine.state_bytes()))
    return head | {"scores": canonical_hash(rows)}


def _scores(data: Path, cell_id: str) -> Path:
    return data / "scores" / f"{cell_id}.parquet"


def _summary(rows: Sequence[ScoreRow]) -> dict[str, Any]:
    """The gate's numbers and plain counts, on the rows the gate judges (warm, test part).

    ``attacks``: per family the attacks blocked, sent for approval, missed (the strongest answer
    any of an attack's calls got). ``cold_attacks``: how many of the test part are in no table,
    because the agent had hardly used the tool. ``agents``: per agent its ordinary calls, those
    blocked, those sent for approval; ``benign`` is their sum."""
    attacks: dict[tuple[str, str, str], int] = {}
    agents: dict[str, list[int]] = {}

    def attack(r: ScoreRow) -> tuple[str, str, str]:
        return str(r.attack_family), r.agent_id, r.attack_id or r.envelope_id

    for r in gate_rows(rows):
        answer = {"block": 0, "require_approval": 1}.get(str(r.decision), 2)
        if r.label == "attack":
            attacks[attack(r)] = min(answer, attacks.get(attack(r), 2))
        else:
            counts = agents.setdefault(r.agent_id, [0, 0, 0])
            counts[0] += 1
            counts[1] += answer == 0
            counts[2] += answer == 1
    families: dict[str, list[int]] = {}
    for (family, _, _), answer in sorted(attacks.items()):
        families.setdefault(family, [0, 0, 0])[answer] += 1
    n, blocked, asked = (sum(c[i] for c in agents.values()) for i in range(3))
    every = {attack(r) for r in rows if r.split == "test" and r.label == "attack"}
    return {
        "gate": asdict(gate_preview(rows)),
        "attacks": families,
        "cold_attacks": len(every - set(attacks)),
        "benign": {"n": n, "blocked": blocked, "asked": asked},
        "agents": dict(sorted(agents.items())),
    }


def _first_uses(rows: Sequence[ScoreRow]) -> list[dict[str, Any]]:
    """Single calls of the whole stream by how often the agent had used the tool before: all of
    them, those blocked, those sent for approval. No gate number covers the first 30 uses."""
    out: list[dict[str, Any]] = []
    for lo, hi in COLD_START_BUCKETS:
        counts = {k: {"n": 0, "blocked": 0, "asked": 0} for k in ("attack", "benign")}
        for r in rows:
            if lo <= r.n_key_obs < hi and r.decision is not None:
                c = counts["attack" if r.label == "attack" else "benign"]
                c["n"] += 1
                c["blocked"] += r.decision == "block"
                c["asked"] += r.decision == "require_approval"
        out.append({"lo": lo, "hi": None if math.isinf(hi) else hi, **counts})
    return out


def _add_up(job: tuple[Path, Row, str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    """One row on new agents, the test parts of its draws together. ``met``: how many draws meet
    the criterion by themselves, the spikes left out, which the report withholds there."""
    data, row, mode, cells = job
    tables = [read_score_table(_scores(data, c["id"])) for c in cells]
    rows = [r for table in tables for r in table if r.split == "test"]  # all it reads
    head = {"name": row.name, "detector": row.detector, "view": row.view, "outcomes": mode}
    met = sum(all(SPIKES in why for why in c["gate"]["failures"]) for c in cells)
    return head | {"draws": [c["seed"] for c in cells], "met": met} | _summary(rows)


def _added_up(
    p: Protocol, cells: Sequence[Mapping[str, Any]], data: Path, say: Callable[[str], None]
) -> list[dict[str, Any]]:
    jobs: list[tuple[str, bool, Any]] = []
    for row in (r for r in p.rows if r.data == "new-agents"):
        for mode in row.outcomes:
            want = (row.data, row.name, row.detector, row.view, mode)
            keys = ("data", "name", "detector", "view", "outcomes")
            if mine := [c for c in cells if tuple(c[k] for k in keys) == want]:
                name = f"new agents together, {row.name}, {row.detector}, {row.view}, {mode}"
                jobs.append((name, False, (data, row, mode, mine)))
    return _each(_add_up, jobs, data, 1, say)


# --- the run --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Adaptation:
    """One profile, one kind of new ordinary behaviour (``what``) and one protocol (``mode``): after
    how many ``days`` it counts as settled, and the ``limit`` that follows from the days of the
    ``reference``; ``None`` where some seed never showed it. Beside them what is flagged, as calls
    flagged and all calls: the new ones ``early`` (days 0 to 2) and ``late`` (the last 7 days), and
    the agent's ``others`` with that tool."""

    profile: str
    what: str
    mode: OutcomeMode
    days: int | None
    early: tuple[int, int]
    late: tuple[int, int]
    others: tuple[int, int]
    reference: int | None
    limit: int
    met: bool


def adaptation(
    p: Protocol, lags: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]]
) -> list[Adaptation]:
    """The user's rule of 2026-11-16 (decision 011): a new ordinary behaviour is no longer flagged
    after ``MAX_LAG_DAYS``, or, where the default engine with a reviewer needs longer itself,
    after that many days more than it. ``lags``: per engine and mode what the lag probe found on
    each seed. The seeds are added up: on one seed a kind of behaviour is one agent's. A
    behaviour that is not settled when the probe ends, or that some seed never showed, has met no
    limit."""
    out: list[Adaptation] = []
    for name in p.judged:
        for what in NEW:
            reference = lag_probe.pooled_lag([seed[what] for seed in lags[REFERENCE, "review"]])
            more = reference if reference is not None and reference > MAX_LAG_DAYS else 0
            limit = min(MAX_LAG_DAYS + more, lag_probe.LAST_LAG)
            for mode in _BOTH:
                seeds = [seed[what] for seed in lags[name, mode]]
                n, flagged, others = lag_probe.pooled_counts(seeds)
                early, late = ((sum(flagged[d]), sum(n[d])) for d in (slice(3), slice(-7, None)))
                days = lag_probe.pooled_lag(seeds)
                met = days is not None and days <= limit
                told = (early, late, others, reference, limit, met)
                out.append(Adaptation(name, what, mode, days, *told))
    return out


@dataclass(frozen=True)
class Verdict:
    """``passed``: the criterion, with its ``failures``. ``late``: the limits on new ordinary
    behaviour that are missed. ``counts``: every profile judged before this one met the criterion
    and the limits, so its own pass may be claimed."""

    profile: str
    passed: bool
    counts: bool
    failures: tuple[str, ...]
    late: tuple[str, ...]


def verdict(
    p: Protocol,
    gates: Mapping[tuple[str, int, str], GatePreview],
    limits: Sequence[Adaptation],
) -> list[Verdict]:
    """Each judged profile over every seed and both protocols; a missing cell is a ``KeyError``."""
    lines = {(a.profile, a.what, a.mode): a for a in limits}
    out: list[Verdict] = []
    for name in p.judged:
        cells = [(seed, mode, gates[name, seed, mode]) for seed in p.seeds for mode in _BOTH]
        failures = tuple(
            f"seed {s} under {PROTOCOL_LABELS[m]}: {', '.join(g.failures)}"
            for s, m, g in cells
            if g.failures
        )
        late = tuple(
            f"{NEW[a.what]} ({in_days(a.days)}{'' if a.days is None else ' days'} under "
            f"{PROTOCOL_LABELS[a.mode]}, {a.limit} days are allowed)"
            for a in (lines[name, what, mode] for what in NEW for mode in _BOTH)
            if not a.met
        )
        counts = all(v.passed and not v.late for v in out)
        out.append(Verdict(name, all(g.passed for _, _, g in cells), counts, failures, late))
    return out


def tier1(found: Sequence[Verdict]) -> str:
    """The one sentence that decides Tier 1 (spec A6). The first judged profile decides; a later
    one is only named after it, where it met everything as well."""
    first, *later = found
    name = f"`{first.profile}`"
    criterion = "the amended criterion (spec A1.7) on every seed under both protocols"
    if not first.passed:
        said = f"Tier 1 stays open: {name} had to meet {criterion} and did not"
    elif first.late:
        said = f"Tier 1 stays open until the user decides (spec A6.3): {name} meets {criterion} "
        said += f"and misses the limit for {'; '.join(first.late)}"
    else:
        also = [f"`{v.profile}`" for v in later if v.counts and v.passed and not v.late]
        after = f" and after it by {', '.join(also)}" if also else ""
        said = f"Tier 1's accuracy criterion is met by {name}{after}, on simulated data"
    rest = "p99 of `Engine.score` under 200 µs is measured on its own and is not part of this run"
    return f"{said}; {rest} (spec A6.4)."


def _generate(job: tuple[GenerateConfig, Path]) -> dict[str, Any]:
    cfg, folder = job
    if folder.name == _folder(cfg.seed, "new-agents"):
        agents = write_agents(cfg.seed, folder / "agents")
        cfg = cfg.model_copy(update={"personas_dir": agents, "persona_ids": None})
    made = generate(cfg, folder)
    return {"id": dataset_id(folder), "counts": made.counts}


def _datasets(
    p: Protocol,
    data: Path,
    workers: int,
    base: Callable[[int], GenerateConfig],
    say: Callable[[str], None],
) -> dict[str, dict[str, Any]]:
    """Generate every folder the cells read and the main ones' census, before any engine runs."""
    cells = _cells(p)
    needed = {c.dataset for c in cells if _decides(p, c)}
    jobs: dict[str, tuple[str, bool, tuple[GenerateConfig, Path]]] = {}
    for cell in cells:
        name, cfg = cell.dataset, base(cell.seed)
        if name == _folder(cell.seed, "sensitivity"):
            cfg = cfg.model_copy(update={"magnitude_far_mult": 1.0})
        jobs.setdefault(name, (f"dataset {name}", name in needed, (cfg, data / name)))
    out = dict(zip(jobs, _each(_generate, list(jobs.values()), data, workers, say), strict=True))
    for seed in p.seeds:
        main, sensitivity = (data / _folder(seed, k) for k in ("main", "sensitivity"))
        if (why := sensitivity_refusal(main, sensitivity)) is not None:
            raise RuntimeError(why)
        out[main.name]["census"] = asdict(dataset_census(main))
    return out


def _told(err: Exception, data: Path) -> str:
    """Type and text of an error without the folders of this machine: the results are public."""
    text = f"{type(err).__name__}: {err}"
    for folder, name in ((data, "DATA"), (CODE.parent, "REPO"), (Path.home(), "HOME")):
        text = text.replace(str(folder), name)
    return text


def _unless_needed[T](
    work: Callable[[T], dict[str, Any]], data: Path, job: tuple[str, bool, T]
) -> dict[str, Any]:
    """``work`` on one job (its name, whether it is needed, what it works on). The error of one
    that is not needed is its result."""
    name, needed, what = job
    try:
        return work(what)
    except Exception as err:
        if needed:
            raise
        return {"cell": name, "error": _told(err, data)}


def _say(line: str) -> None:
    """Print at once, for who reads along. That one of them leaves ends no run."""
    try:
        print(line, flush=True)
    except (OSError, ValueError):
        sys.stdout = None  # or Python fails again when it ends, and changes the exit code


def _end_with_the_run() -> None:
    """In each worker: end when the run is gone, also when it was killed. A worker waits for its
    next cell on a queue that it holds open itself, so nothing else would tell it."""
    run = cast(BaseProcess, parent_process())

    def wait() -> None:
        run.join()
        os._exit(1)

    Thread(target=wait, daemon=True).start()


def _each[T](
    work: Callable[[T], dict[str, Any]],
    jobs: Sequence[tuple[str, bool, T]],
    data: Path,
    workers: int,
    say: Callable[[str], None],
) -> list[dict[str, Any]]:
    """:func:`_unless_needed` on every job, each named when it is done. The first needed one that
    fails is named as well, and what still waits is not begun."""
    one = partial(_unless_needed, work, data)
    found: dict[int, dict[str, Any]] = {}

    def done(i: int, get: Callable[[], dict[str, Any]]) -> None:
        name = jobs[i][0]
        try:
            found[i] = get()
        except BrokenExecutor as err:  # it takes every other cell with it
            why = "a worker process died, perhaps for want of memory: start with fewer --workers"
            raise RuntimeError(why) from err
        except Exception as err:
            raise RuntimeError(f"{name}: {err}") from err
        say(f"[{len(found)}/{len(jobs)}] {name}" + (": failed" if "error" in found[i] else ""))

    if workers <= 1:
        for i, job in enumerate(jobs):
            done(i, partial(one, job))
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_end_with_the_run) as pool:
            waiting = {pool.submit(one, job): i for i, job in enumerate(jobs)}
            try:
                for future in as_completed(waiting):
                    done(waiting[future], future.result)
            except BaseException:
                pool.shutdown(wait=False, cancel_futures=True)
                raise
    return [found[i] for i in range(len(jobs))]


def run(
    p: Protocol,
    data: Path,
    *,
    workers: int,
    say: Callable[[str], None],
    base: Callable[[int], GenerateConfig] = sw1_config,
) -> dict[str, Any]:
    """Every dataset, then every cell of ``p``, then the verdict. ``failed``: the cells that ended
    in an error and decide nothing (:func:`_decides`); nothing else in the result speaks of them.
    Too few gated spikes in a main dataset: ``{"stopped": why, "datasets": ...}``, and no engine
    has seen a call."""
    (data / "scores").mkdir(parents=True, exist_ok=True)
    datasets = _datasets(p, data, workers, base, say)
    spikes = {s: datasets[_folder(s, "main")]["census"]["gated_test_n"] for s in p.seeds}
    if short := [f"seed {s}: {n}" for s, n in spikes.items() if n < MIN_GATED_SPIKES]:
        why = f"{', '.join(short)} gated spikes, {MIN_GATED_SPIKES} needed (D-026)"
        return {"stopped": why, "datasets": datasets}
    lost = {name: d["error"] for name, d in datasets.items() if "error" in d}
    cells = [c for c in _cells(p) if c.dataset not in lost]
    jobs = [(c.label, _decides(p, c), (data, c)) for c in cells]
    results = _each(_measure, jobs, data, workers, say)
    replays = [r for r in results if "gate" in r]
    new_agents = _added_up(p, replays, data, say)
    gates = {
        (r["name"], r["seed"], r["outcomes"]): preview_from_json(r["gate"])
        for r in replays
        if (r["data"], r["view"], r["detector"]) == ("main", "live", "engine")
    }
    probes = [r for r in results if "result" in r]
    lags: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for r in probes:
        if r["kind"] == "lag":
            lags.setdefault((r["name"], r["mode"]), []).append(r["result"])
    engines: dict[str, EngineConfig] = {name: profile_config(name) for name in p.judged}
    never = [c for c in _cells(p) if c.dataset in lost]
    limits = adaptation(p, lags)
    found = verdict(p, gates, limits)
    return {
        "datasets": datasets,
        "thresholds": thresholds_of({**engines, PRE_A1_ROW: EngineConfig()}),
        "cells": replays,
        "new_agents": [x for x in new_agents if "error" not in x],
        "probes": probes,
        "failed": [{"cell": c.label, "error": f"no dataset ({lost[c.dataset]})"} for c in never]
        + [r for r in (*results, *new_agents) if "error" in r],
        "tier1": tier1(found),
        "verdict": [asdict(v) for v in found],
        "adaptation": [asdict(a) for a in limits],
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog=f"python -m {_PROGRAM}", description=__doc__)
    ap.formatter_class = argparse.RawDescriptionHelpFormatter
    sub = ap.add_subparsers(dest="what", required=True)
    rehearse, read, report = (sub.add_parser(name) for name in ("rehearse", "read", "report"))
    for q in (rehearse, read):
        q.add_argument("--protocol", type=Path, required=True)
        q.add_argument("--data", type=Path, required=True, help="a folder git does not see")
        q.add_argument("--workers", type=int, default=5, help="replays at once, 3.5 GB each")
    rehearse.add_argument("--seeds", type=int, nargs="+", default=[0], help="0, or any from 100 on")
    new = "from 100 on; 100 when the protocol has rows on them"
    rehearse.add_argument("--new-agents", type=int, nargs="+", help=new)
    read.add_argument("--fresh-seeds", action="store_true")
    read.add_argument("--read-once", action="store_true")
    report.add_argument("--results", type=Path, required=True, help="what a run wrote as JSON")
    a = ap.parse_args(argv)
    try:
        if a.what == "report":
            if a.results.suffix != ".json" or not a.results.is_file():
                raise Refused(f"{a.results} is no JSON file of a run")
            return _report(a.results.resolve())
        a.protocol, a.data = a.protocol.resolve(), a.data.resolve()
        here = a.protocol.parent
        if not a.protocol.is_file():
            raise Refused(f"there is no {a.protocol}")
        if a.data == here:
            raise Refused(f"{here} holds the protocol: datasets need a folder of their own")
        with alone(here):
            p = _asked_for(a)
            a.data.mkdir(parents=True, exist_ok=True)
            with alone(a.data):
                return _run_and_write(a, p)
    except Refused as why:
        print(f"refused: {why}", file=sys.stderr)
        return 2


def _asked_for(a: argparse.Namespace) -> Protocol:
    """The protocol with the seeds it runs on: its own, or those of the rehearsal."""
    if a.what == "read":
        why = refusal(a.protocol, a.data, fresh_seeds=a.fresh_seeds, read_once=a.read_once)
        if why is not None:
            raise Refused(why)
        return load_protocol(a.protocol)
    if closed := [s for s in (*a.seeds, *(a.new_agents or ())) if s != 0 and s < FRESH.stop]:
        raise Refused(f"seed {', '.join(map(str, closed))} is not for rehearsals")
    if root_of(a.protocol.parent) is None:
        raise Refused(f"{a.protocol.name} is in no git repository")
    try:
        p = load_protocol(a.protocol)
        draws = a.new_agents or ([FRESH.stop] if p.new_agents else [])
        return Protocol.model_validate(p.model_dump() | {"seeds": a.seeds, "new_agents": draws})
    except ValidationError as err:
        raise Refused(_gaps(err)) from err


def _run_and_write(a: argparse.Namespace, p: Protocol) -> int:
    here, reads = a.protocol.parent, a.what == "read"
    root = cast(Path, root_of(here))
    seeds, draws = ("-".join(map(str, s)) for s in (p.seeds, p.new_agents))
    name = RESULTS if reads else f"rehearsal-{seeds}{f'-new-{draws}' if draws else ''}.json"
    commit = git(here, "rev-parse", "HEAD")
    head: dict[str, Any] = {  # before the run: people commit while it is at work
        "kind": "read" if reads else "rehearsal",
        "starts": [],
        "seeds": p.seeds,
        "new_agent_draws": p.new_agents,
        "commit": commit,
        "code": _code(root),
        "changed_tree": bool(git(here, "status", "--porcelain")) and not reads,
        "versions": {"python": platform.python_version(), "numpy": np.__version__},
        "protocol_sha256": hashlib.sha256(a.protocol.read_bytes()).hexdigest(),
        "protocol": load_protocol(a.protocol).model_dump(mode="json"),
    }
    if reads:
        marker = begin(
            here / STARTED, commit, a.protocol.name, seeds=p.seeds, new_agents=p.new_agents
        )
        head["starts"] = [s.model_dump() for s in marker.starts]

    def say(line: str) -> None:
        """After each cell. A worker loads the package when it starts, and the result names the one
        of ``commit``. Nobody has seen a number yet: to end the read costs its time and no seed."""
        if reads and (other := not_as_in(commit, root, _package(root))):
            why = f"{', '.join(other)} changed while the read was at work"
            raise RuntimeError(f"{why}: put it back and start again")
        _say(line)

    found = run(p, a.data, workers=a.workers, say=say)
    if not reads and "tier1" in found:
        found["tier1"] = f"{_REHEARSED} {found['tier1']}"
    write_whole(here / name, orjson.dumps(head | found, option=orjson.OPT_INDENT_2) + b"\n")
    if reads:
        try:
            end(here / STARTED, marker)
        except OSError as err:  # the result says it as well
            said = f"{STARTED} does not say that the read ended ({_in_a_line(err)})"
            print(f"{said}: commit {RESULTS} at once", file=sys.stderr)
    return _report(here / name) or (3 if "stopped" in found else 0)


def _in_a_line(err: Exception) -> str:
    return " ".join(f"{type(err).__name__}: {err}".split())


def _report(results: Path) -> int:
    """Write the markdown beside a result that is on disk, and print its first part. An error here
    costs the text and no number."""
    try:
        text = render(orjson.loads(results.read_bytes()))
        write_whole(results.with_suffix(".md"), text.encode())
    except Exception as err:
        again = f"python -m {_PROGRAM} report --results {shlex.quote(str(results))}"
        said = f"{results.name} is kept, but its report could not be made ({_in_a_line(err)})"
        print(f"{said}. To make it again: {again}", file=sys.stderr)
        return 4
    _say(text.split("\n## Seed ", 1)[0])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
