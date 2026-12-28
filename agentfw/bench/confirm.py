"""Read fresh simulated data once, for a protocol that was committed before the data existed.

    python -m agentfw.bench.confirm rehearse --protocol P.json --data DIR [--workers N]
    python -m agentfw.bench.confirm read --protocol P.json --data DIR --fresh-seeds --read-once
        [--workers N]

    python -m agentfw.bench.confirm rehearse ... --seeds 120 121 122 --new-agents 130 131

::

    both flags, no result yet, tree clean, protocol committed, the code it names, seeds fresh?
        | no: the reason is named, exit 2                    | yes
        v                                                    v
      refused                          read-started.json -> generate every dataset
                                                             v
      results.json, .md <- verdict <- every cell <- 50 gated spikes in every main dataset?
          exit 0                                      no: recorded, nothing is replayed, exit 3

``read`` runs once. Its start (``read-started.json``: the commit) and its result are written beside
the protocol, where git shows them. A run that died before its result starts again from zero, from
the same commit only: a replay is deterministic, so nothing is gained by resuming.
``rehearse`` is the same run on seeds that may be looked at, 0 (which guided every choice) or any
from 100 on; it writes ``rehearsal-<seeds>-new-<draws>.json`` and ``.md``, marked as no evidence.
Two runs with one protocol or in one data folder at the same time are refused.

What is judged, per profile in the order of the protocol:

* the amended criterion (spec A1.7) on every seed under both protocols. The driver holds no limit
  of its own: a cell passes or fails by :func:`agentfw.bench.metrics.gate_preview`, on the rows
  :mod:`agentfw.bench.gate` would have judged;
* the user's rule on adaptation (:func:`adaptation`), all seeds added up.

Everything else is described and decides nothing: other engines, replays that really block, agents
nobody has tuned anything on (:mod:`agentfw.bench.new_agents`, their draws added up), floods.

Until the last cell is done only names are printed. Every cell's score table stays in
``DIR/scores``, so a later question needs no second read.
"""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields
from functools import lru_cache, partial
from pathlib import Path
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
from agentfw.bench.ablation import ablation_row, parallel_map
from agentfw.bench.confirm_report import render
from agentfw.bench.dataset import dataset_id, live_hints, load_dir
from agentfw.bench.gate import PRE_A1_ROW, dataset_census, sensitivity_refusal, thresholds_of
from agentfw.bench.live_split import gate_rows
from agentfw.bench.metrics import GatePreview, cold_start_curve, gate_preview
from agentfw.bench.new_agents import write_agents
from agentfw.bench.registry import ENGINE_VARIANTS, make_bench_detector, make_detector
from agentfw.bench.replay import (
    OutcomeMode,
    ScoreRow,
    SplitSpec,
    canonical_hash,
    read_score_table,
    replay,
    write_score_table,
)
from agentfw.bench.sweeps import PRE_A1_SWITCHES
from agentfw.core.config import EngineConfig, ProfileName, profile_config
from agentfw.core.envelope import Label, RawCall
from agentfw.core.hints import ToolHint
from agentfw.synth.generate import GenerateConfig, generate, sw1_config

__all__ = [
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
#: The lag probe that says what the default engine needs itself (:func:`adaptation`).
REFERENCE = "default"
STARTED, RESULTS = "read-started.json", "results.json"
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
    """What is computed on which seeds, and which profiles are judged, in order: a later one's
    pass counts only when every earlier one passed. ``code``: the git tree of the package the
    protocol was frozen with. ``new_agents``: the seeds of the draws of new agents, which the rows
    on that data run on."""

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
        rows = [(r.name, r.data, r.view, r.detector) for r in self.rows]
        probes = [(x.name, x.kind) for x in self.probes]
        if len(set(rows)) != len(rows) or len(set(probes)) != len(probes):
            raise ValueError("a row or a probe is given twice")
        if not self.judged:
            raise ValueError("no profile is judged")
        for name in self.judged:
            for data in ("main", "sensitivity"):
                row = self._judging_row(name, data)
                if row.config() != profile_config(name):
                    raise ValueError(f"{name!r} on {data} data is not its profile")
            self._lag_probe(name, profile_config(name), _BOTH)
        self._lag_probe(REFERENCE, EngineConfig(), _BOTH)
        if self._judging_row(PRE_A1_ROW, "main").settings != PRE_A1_SWITCHES:
            raise ValueError("the companion row's settings are not PRE_A1_SWITCHES")
        engines: dict[tuple[str, str], dict[str, Any]] = {}
        for x in (*self.rows, *self.probes):
            detector = x.detector if isinstance(x, Row) else "engine"
            if engines.setdefault((x.name, detector), x.settings) != x.settings:
                raise ValueError(f"{x.name!r} stands for two configurations")
        ids = [c.id for c in _cells(self)]
        if len(set(ids)) != len(ids):
            one = next(i for i in ids if ids.count(i) > 1)
            raise ValueError(f"two cells would keep their scores under {one}")
        return self

    def _lag_probe(self, name: str, cfg: EngineConfig, modes: Sequence[str]) -> None:
        probe = next((x for x in self.probes if (x.name, x.kind) == (name, "lag")), None)
        if probe is None or probe.config() != cfg or set(modes) - set(probe.modes):
            raise ValueError(f"no lag probe of {name!r} with its own settings under {modes}")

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


def _git(where: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=where, capture_output=True, text=True, check=True)
    return done.stdout.rstrip("\n")


def _listed(where: Path, *args: str) -> list[str]:
    """What a git command lists with ``-z``: names as they are, not in quotes."""
    return [x for x in _git(where, *args).split("\0") if x]


def _ignored(root: Path, path: Path) -> bool:
    asked = ["git", "check-ignore", "-q", str(path)]
    return subprocess.run(asked, cwd=root, check=False).returncode == 0


def _root(where: Path) -> Path | None:
    try:
        return Path(_git(where, "rev-parse", "--show-toplevel"))
    except subprocess.CalledProcessError:
        return None


def _code(root: Path) -> str:
    """The git tree of the package that runs, in the last commit."""
    return _git(root, "rev-parse", f"HEAD:{CODE.relative_to(root).as_posix()}")


def refusal(protocol: Path, data: Path, *, fresh_seeds: bool, read_once: bool) -> str | None:
    """Why a read may not start; ``None`` when it may."""
    if not (fresh_seeds and read_once):
        return "a read needs both --fresh-seeds and --read-once"
    protocol, data = protocol.resolve(), data.resolve()
    here = protocol.parent
    if (here / RESULTS).exists():
        return f"{RESULTS} already holds this protocol's read"
    if (root := _root(here)) is None:
        return f"{protocol.name} is in no git repository"
    if not CODE.is_relative_to(root):
        return "the code that would run is not the code of the protocol's repository"
    name = protocol.relative_to(root).as_posix()
    if not _git(root, "ls-files", "--", name):
        return f"{name} is not committed"
    marker = here / STARTED
    own = marker.relative_to(root).as_posix()
    everything = ("status", "--porcelain", "-z", "--no-renames", "--untracked-files=all")
    if changed := [x[3:] for x in _listed(root, *everything) if x != f"?? {own}"]:
        return f"changed since the freeze: {', '.join(changed)}"
    unseen = ("ls-files", "-z", "--others", "--ignored", "--exclude-standard", "--", str(CODE))
    if hidden := [x for x in _listed(root, *unseen) if not x.endswith((".pyc", ".DS_Store"))]:
        return f"git ignores {', '.join(hidden)}: the commit would not say what ran"
    if _ignored(root, marker):
        return f"git ignores {own}: nobody would see that a read began"
    if data.is_relative_to(root) and not _ignored(root, data / "x"):
        return f"git does not ignore the data folder {data.relative_to(root).as_posix()}"
    try:
        p = load_protocol(protocol)
    except ValidationError as err:
        return _gaps(err)
    if old := [s for s in (*p.seeds, *p.new_agents) if s not in FRESH]:
        return f"seed {', '.join(map(str, old))} is not fresh"
    if (code := _code(root)) != p.code:
        return f"the code is {code[:12]}, and the protocol was frozen with {p.code[:12]}"
    if marker.exists():
        try:
            first = str(json.loads(marker.read_text())["commit"])
        except (ValueError, KeyError, TypeError):
            return f"{own} cannot be read: from which commit did a read start?"
        if first != _git(root, "rev-parse", "HEAD"):
            return f"a read was started from another commit ({first[:12]})"
    return None


class _Refused(Exception):
    """Why nothing is started."""


def _gaps(err: ValidationError) -> str:
    return "the protocol: " + "; ".join(e["msg"] for e in err.errors())


@contextmanager
def _alone(path: Path) -> Iterator[None]:
    """No other run works with ``path``, a file or a folder, at the same time."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except FileNotFoundError as err:
        raise _Refused(f"there is no {path}") from err
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as err:
            raise _Refused(f"another run is at work with {path.name}") from err
        yield
    finally:
        os.close(fd)  # which gives the lock back


def _write(path: Path, data: bytes) -> None:
    """The whole file or none: half a result would close the only read for good."""
    tmp = path.with_name(f".{path.name}.tmp")
    try:
        with tmp.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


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
    head["cold_start"] = [asdict(c) for c in cold_start_curve(rows, "row")]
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


def _added_up(p: Protocol, cells: Sequence[Mapping[str, Any]], data: Path) -> list[dict[str, Any]]:
    """Each row on new agents, the test parts of all its draws together. ``met``: how many draws
    meet the criterion by themselves; one draw has a handful of attacks of some families."""
    out: list[dict[str, Any]] = []
    for row in (r for r in p.rows if r.data == "new-agents"):
        for mode in row.outcomes:
            want = (row.data, row.name, row.detector, row.view, mode)
            keys = ("data", "name", "detector", "view", "outcomes")
            mine = [c for c in cells if tuple(c[k] for k in keys) == want]
            tables = [read_score_table(_scores(data, c["id"])) for c in mine]
            rows = [r for table in tables for r in table if r.split == "test"]  # all it reads
            if rows:
                head = {"name": row.name, "detector": row.detector, "view": row.view}
                met = sum(c["gate"]["passed"] for c in mine)
                draws = [c["seed"] for c in mine]
                out.append(head | {"outcomes": mode, "draws": draws, "met": met} | _summary(rows))
    return out


# --- the run --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Verdict:
    """``counts``: every profile judged before this one passed, so its own pass may be claimed."""

    profile: str
    passed: bool
    counts: bool
    failures: tuple[str, ...]


def verdict(p: Protocol, gates: Mapping[tuple[str, int, str], GatePreview]) -> list[Verdict]:
    """Each judged profile over every seed and both protocols; a missing cell is a ``KeyError``."""
    out: list[Verdict] = []
    for name in p.judged:
        cells = [(seed, mode, gates[name, seed, mode]) for seed in p.seeds for mode in _BOTH]
        failures = tuple(
            f"seed {s}, {m}: {', '.join(g.failures)}" for s, m, g in cells if g.failures
        )
        passed = all(g.passed for _, _, g in cells)
        out.append(Verdict(name, passed, all(v.passed for v in out), failures))
    return out


@dataclass(frozen=True)
class Adaptation:
    """One profile and one kind of new ordinary behaviour (``what``): the ``days`` it is flagged
    under each protocol, those of the ``reference`` and the ``limit`` that follows from them."""

    profile: str
    what: str
    days: dict[str, int]
    reference: int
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
        for what in lags[REFERENCE, "review"][0]:

            def days(engine: str, mode: str, what: str = what) -> int:
                seeds = [found[what] for found in lags[engine, mode]]
                if not all(sum(seed["probe_n"]) for seed in seeds):
                    return lag_probe.WINDOW_DAYS  # no call of the kind: nothing was shown
                return lag_probe.pooled_lag(seeds)

            reference = days(REFERENCE, "review")
            limit = MAX_LAG_DAYS + (reference if reference > MAX_LAG_DAYS else 0)
            limit = min(limit, lag_probe.WINDOW_DAYS - 1)
            took: dict[str, int] = {m: days(name, m) for m in _BOTH}
            met = max(took.values()) <= limit
            out.append(Adaptation(name, what, took, reference, limit, met))
    return out


def _generate(job: tuple[GenerateConfig, Path]) -> None:
    generate(*job)


def _datasets(
    cells: Sequence[_Cell],
    data: Path,
    workers: int,
    base: Callable[[int], GenerateConfig],
    say: Callable[[str], None],
) -> dict[str, dict[str, Any]]:
    """Generate every folder the cells read and the main ones' census, before any engine runs."""
    jobs: dict[str, tuple[GenerateConfig, Path]] = {}
    for cell in cells:
        folder = data / cell.dataset
        cfg = base(cell.seed)
        if cell.dataset == _folder(cell.seed, "sensitivity"):
            cfg = cfg.model_copy(update={"magnitude_far_mult": 1.0})
        elif cell.dataset == _folder(cell.seed, "new-agents") and cell.dataset not in jobs:
            agents = write_agents(cell.seed, folder / "agents")
            cfg = cfg.model_copy(update={"personas_dir": agents, "persona_ids": None})
        jobs.setdefault(cell.dataset, (cfg, folder))
    parallel_map(_generate, list(jobs.values()), workers)
    out: dict[str, dict[str, Any]] = {}
    for name in jobs:
        manifest = json.loads((data / name / "manifest.json").read_text())
        out[name] = {"id": dataset_id(data / name), "counts": manifest["counts"]}
        say(f"generated {name}")
    for seed in sorted({c.seed for c in cells if c.dataset == _folder(c.seed, "main")}):
        main, sensitivity = (data / _folder(seed, k) for k in ("main", "sensitivity"))
        if (why := sensitivity_refusal(main, sensitivity)) is not None:
            raise RuntimeError(why)
        out[main.name]["census"] = asdict(dataset_census(main))
    return out


def _each[T, R](
    work: Callable[[T], R],
    jobs: Sequence[T],
    names: Sequence[str],
    workers: int,
    say: Callable[[str], None],
) -> list[R]:
    """``work`` on every job, each named when it is done. The first that fails is named as well,
    and what still waits is not begun."""
    found: dict[int, R] = {}

    def done(i: int, get: Callable[[], R]) -> None:
        try:
            found[i] = get()
        except Exception as err:
            raise RuntimeError(f"{names[i]}: {err}") from err
        say(f"[{len(found)}/{len(jobs)}] {names[i]}")

    if workers <= 1:
        for i, job in enumerate(jobs):
            done(i, partial(work, job))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            waiting = {pool.submit(work, job): i for i, job in enumerate(jobs)}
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
    base: Callable[[int], GenerateConfig] = sw1_config,
    say: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Every dataset, then every cell of ``p``, then the verdict. Too few gated spikes in a main
    dataset: ``{"stopped": why, "datasets": ...}``, and no engine has seen a call."""
    (data / "scores").mkdir(parents=True, exist_ok=True)
    cells = _cells(p)
    datasets = _datasets(cells, data, workers, base, say)
    spikes = {s: datasets[_folder(s, "main")]["census"]["gated_test_n"] for s in p.seeds}
    if short := [f"seed {s}: {n}" for s, n in spikes.items() if n < MIN_GATED_SPIKES]:
        why = f"{', '.join(short)} gated spikes, {MIN_GATED_SPIKES} needed (D-026)"
        return {"stopped": why, "datasets": datasets}
    results = _each(_measure, [(data, c) for c in cells], [c.label for c in cells], workers, say)
    replays = [r for r in results if "gate" in r]
    gates = {
        (r["name"], r["seed"], r["outcomes"]): GatePreview(**r["gate"])
        for r in replays
        if (r["data"], r["view"], r["detector"]) == ("main", "live", "engine")
    }
    probes = [r for r in results if "result" in r]
    lags: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for r in probes:
        if r["kind"] == "lag":
            lags.setdefault((r["name"], r["mode"]), []).append(r["result"])
    engines: dict[str, EngineConfig] = {name: profile_config(name) for name in p.judged}
    return {
        "datasets": datasets,
        "thresholds": thresholds_of({**engines, PRE_A1_ROW: EngineConfig()}),
        "cells": replays,
        "new_agents": _added_up(p, replays, data),
        "probes": probes,
        "verdict": [asdict(v) for v in verdict(p, gates)],
        "adaptation": [asdict(a) for a in adaptation(p, lags)],
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m agentfw.bench.confirm", description=__doc__)
    ap.formatter_class = argparse.RawDescriptionHelpFormatter
    sub = ap.add_subparsers(dest="what", required=True)
    rehearse, read = sub.add_parser("rehearse"), sub.add_parser("read")
    for q in (rehearse, read):
        q.add_argument("--protocol", type=Path, required=True)
        q.add_argument("--data", type=Path, required=True, help="a folder git does not see")
        q.add_argument("--workers", type=int, default=5, help="replays at once, 3.5 GB each")
    rehearse.add_argument("--seeds", type=int, nargs="+", default=[0], help="0, or any from 100 on")
    rehearse.add_argument("--new-agents", type=int, nargs="*", default=[100], help="from 100 on")
    read.add_argument("--fresh-seeds", action="store_true")
    read.add_argument("--read-once", action="store_true")
    a = ap.parse_args(argv)
    a.protocol, a.data = a.protocol.resolve(), a.data.resolve()
    try:
        with _alone(a.protocol):
            p = _asked_for(a)
            a.data.mkdir(parents=True, exist_ok=True)
            with _alone(a.data):
                return _run_and_write(a, p)
    except _Refused as why:
        print(f"refused: {why}", file=sys.stderr)
        return 2


def _asked_for(a: argparse.Namespace) -> Protocol:
    """The protocol with the seeds it runs on: its own, or those of the rehearsal."""
    if a.what == "read":
        why = refusal(a.protocol, a.data, fresh_seeds=a.fresh_seeds, read_once=a.read_once)
        if why is not None:
            raise _Refused(why)
        return load_protocol(a.protocol)
    if closed := [s for s in (*a.seeds, *a.new_agents) if s != 0 and s < FRESH.stop]:
        raise _Refused(f"seed {', '.join(map(str, closed))} is not for rehearsals")
    if _root(a.protocol.parent) is None:
        raise _Refused(f"{a.protocol.name} is in no git repository")
    seeds = {"seeds": a.seeds, "new_agents": a.new_agents}
    try:
        return Protocol.model_validate(load_protocol(a.protocol).model_dump() | seeds)
    except ValidationError as err:
        raise _Refused(_gaps(err)) from err


def _run_and_write(a: argparse.Namespace, p: Protocol) -> int:
    here, reads = a.protocol.parent, a.what == "read"
    root = cast(Path, _root(here))
    seeds, draws = ("-".join(map(str, s)) for s in (p.seeds, p.new_agents))
    name = RESULTS if reads else f"rehearsal-{seeds}{f'-new-{draws}' if draws else ''}.json"
    changed = bool(_git(here, "status", "--porcelain")) and not reads
    commit = _git(here, "rev-parse", "HEAD")
    if reads:
        now = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
        _write(here / STARTED, orjson.dumps({"commit": commit, "at": now}) + b"\n")
    payload = {
        "kind": "read" if reads else "rehearsal",
        "seeds": p.seeds,
        "new_agent_draws": p.new_agents,
        "commit": commit,
        "code": _code(root),
        "changed_tree": changed,
        "versions": {"python": platform.python_version(), "numpy": np.__version__},
        "protocol_sha256": hashlib.sha256(a.protocol.read_bytes()).hexdigest(),
        "protocol": load_protocol(a.protocol).model_dump(mode="json"),
        **run(p, a.data, workers=a.workers),
    }
    blob = orjson.dumps(payload, option=orjson.OPT_INDENT_2) + b"\n"
    text = render(orjson.loads(blob))
    _write(here / name, blob)
    _write((here / name).with_suffix(".md"), text.encode())
    print(text.split("\n## Seed ", 1)[0])
    return 3 if "stopped" in payload else 0


if __name__ == "__main__":
    raise SystemExit(main())
