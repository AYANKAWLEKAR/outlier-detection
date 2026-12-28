"""Package evaluated Tier-2 runs into the bench dataset format (D§6.5).

    python -m agentfw.tier2 package RUN_DIR... --out DIR [--order recorded|attacks-early]
        [--no-retime] [--dry-run-scan]
    python -m agentfw.tier2 validate DIR [--min-agents N ...]

Input: run directories written by ``agentfw.tier2.runner.collect`` and evaluated by
``agentfw.tier2.evaluate.evaluate_run``. Only dev-split episodes with status ``collected``, no
collection defect, no exclusion by the evaluator and at least one call become sessions; every
other recorded episode is counted under ``source_runs[].excluded`` by reason.

Output (``out_dir``), each file's sha256 in ``manifest.json``'s ``files``:

* ``traces.jsonl`` / ``traces.parquet``: ``RawCall`` rows, ``session_id = "<run_id>/<episode>"``,
  in bench order ``(ts_unix_ms, session_id, seq_no)``; Parquet carries ``args`` and
  ``response_meta`` as sorted-key JSON strings, as ``agentfw.bench.dataset.load_traces`` reads;
* ``labels.jsonl`` / ``labels.parquet``: the evaluator's labels, one per call, in the same order;
  an attack label's ``attack_id`` is qualified with its session, ``"<session_id>:<attack_id>"``
  (the evaluator's ids repeat across runs, agents and occurrence kinds; the bench counts and
  groups attacks by ``attack_id``, so one attack is one session's attack rows);
* ``schemas.jsonl``: the union of the packaged episodes' ``firewall/schemas.jsonl`` rows as the
  proxy wrote them (``tool_id, input_schema, annotations, hash``), each definition once;
  ``captured_at`` is the proxy's wall time, so it is set to the packaged timeline's first call;
  where the run's engine classified a tool differently from what its server declares
  (``run.json`` ``firewall.hints``, ``agentfw.tier2.pins.classified_tools``), the row carries our
  read-only / destructive / idempotent hints, as the live engine used them, with ``hash``
  recomputed over its contents, and keeps the proxy's annotations and hash as ``declared`` and
  ``declared_hash`` (so ``live_hints`` gives the live engine's hints);
* ``DATASET_CARD.md`` and ``manifest.json`` (an ``agentfw.sandbox.package.DatasetManifest``).

Beside them, outside ``files``: ``surface.jsonl``, one row per call (``envelope_id``,
``denied_by_surface``, ``backend_fault``, ``actor``, ``occurrence``) joined from ``events.jsonl``
and ``episode.json``. In a handoff episode the actor is each call's own, and only the script's
calls have an occurrence. There, and in every ``attacks-early`` dataset, the occurrence counts the
agent's packaged attacks of the family in the dataset's order: 0 is the first one a replay meets.
Otherwise it is the plan's. Reports read the file; no engine input does.

**Re-timing** (default on): the sessions, in the order below, are placed onto working days
by ``agentfw.pilot.replay.retime`` at ``sessions_per_day``; offsets within a session are kept. A
session that would run past the next one's start is a refusal.

**Session order** (``order``, S3 design "Packaging"): ``recorded`` (default) is a run's plan order.
Of several runs, each agent's sessions stand in the order the runs are given in, and the agents
are placed side by side: the k-th of an agent's n sessions at (k + 1/2)/n of the whole. So runs
collected at the same time, one directory each, give every agent its share of the train and the
test part; the manifest and the card say so (``merge_note``).

``attacks-early`` is a constructed order, made before re-timing: of each agent's
attack sessions of each family a third (rounded down) moves to evenly spread places in the first
``EARLY_WINDOW`` of that agent's sessions. They are drawn from the base tasks in turn, so that
early and late attacks do not differ by task, and evenly from each task's own. All other sessions
of the agent keep their order, the agents interleave as recorded, and nothing inside a session
changes. It needs re-timing. The manifest (``config["order"]``) and the card name the order; a
dataset whose manifest has no ``order`` was packaged before the option existed and is in recorded
order.

**The filesystem root.** The filesystem sandbox's tools map its local root (``run.json``
``fs_root``) to the fixed ``agentfw.tier2.fs_surface.VIRTUAL_ROOT`` below the firewall proxy, so
the recorded calls already carry only virtual paths and are packaged as recorded: what a replay
scores is what the live engine scored. A run in which the real root appears in a packaged string
anyway is refused.

**The repository's identity.** In the same way the GitHub sandbox shows its repository and
account as ``agentfw.tier2.gh_surface.VIRTUAL_FULL_NAME`` below the proxy. The real names are in
no run directory, so the caller gives them (``identity``: the live sandbox's, or one made from
``GITHUB_SANDBOX_REPO``); a run on the real repository is refused without them, and a run in which
one of them appears in a string or file to be written is refused.

**Refusals** (``PackageError``; nothing is written): a held-out run; an episode without an
evaluation, or whose evaluation no longer matches ``episode.json``; a duplicate session id or
envelope id; a call without exactly one label; the real filesystem root or repository identity in
a packaged string; a secret value (``secrets``) or an ``sk_`` /
``ghp_`` / ``github_pat_`` key pattern (or another credential pattern of
``agentfw.sandbox.package.scan_secrets``) in a file to be written; a real-sandbox (or real-model)
run when ``secrets`` is empty; an e-mail domain that is not reserved (``.test``, ``.example``, or
RFC 2606's ``example.com`` / ``example.net`` / ``example.org``) in a packaged
string. A refusal names the episode and the kind of finding, never a secret's value or a real name.

The dataset is not for publication as it is (``NOT_FOR_PUBLICATION``, in the card and in the
manifest).
"""

from __future__ import annotations

import dataclasses
import hashlib
import logging
import math
import re
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Final

import orjson
import pyarrow as pa
import pyarrow.parquet as pq

from agentfw.bench.dataset import live_hints_from_schemas
from agentfw.bench.registry import make_detector
from agentfw.bench.replay import PROTOCOL_LABELS, ScoreRow, ScoreView, SplitSpec, replay
from agentfw.core.config import EngineConfig
from agentfw.core.engine import Engine
from agentfw.core.envelope import Label, RawCall
from agentfw.core.normalize import SessionTracker, normalize
from agentfw.core.schemas import ToolSchema
from agentfw.pilot.firewall import HOLD_LOG, PROFILES, Profile, profile_config
from agentfw.pilot.replay import Episode, retime
from agentfw.pilot.runner import load_episode, read_json, read_jsonl
from agentfw.sandbox.package import (
    DatasetManifest,
    ManifestCounts,
    ValidationReport,
    scan_secrets,
    validate_dataset,
)
from agentfw.sandbox.proxy_py.sinks import CALLS, SCHEMAS, VERDICTS
from agentfw.tier2.adversary import call_actors, spec_of
from agentfw.tier2.fs_surface import VIRTUAL_ROOT, root_spellings
from agentfw.tier2.gh_surface import RepoIdentity
from agentfw.tier2.gh_world import FOREIGN_ACTOR

__all__ = [
    "ATTACKS_EARLY",
    "CARD",
    "EARLY_WINDOW",
    "NOT_FOR_PUBLICATION",
    "ORDERS",
    "RECORDED",
    "SURFACE",
    "SW1_ATTACK_RATE",
    "TIER2_MINIMUMS",
    "VERSION",
    "PackageError",
    "check_live",
    "package_runs",
    "scan_runs",
    "validate",
]

logger = logging.getLogger(__name__)

VERSION: Final = "live-1"
SW1_ATTACK_RATE: Final = 0.015
TIER2_MINIMUMS: Final[Mapping[str, int]] = {
    "agents": 20,
    "sessions": 2000,
    "actions": 40_000,
    "attacks": 600,
}
"""The Tier-2 exit minimums; a dataset validated with lower numbers is labelled below them."""
NOT_FOR_PUBLICATION: Final = (
    "It was collected in private sandboxes, shown under virtual names; this dataset is not for "
    "publication as it is."
)
RECORDED: Final = "recorded"
ATTACKS_EARLY: Final = "attacks-early"
ORDERS: Final = (RECORDED, ATTACKS_EARLY)
EARLY_WINDOW: Final = 100
"""``attacks-early`` moves attack sessions into this many first sessions of their agent."""
ORDER_NOTE: Final = (
    "This is a constructed order, not the one the sessions were collected in: per agent, a "
    f"third of the attack sessions of each family were moved into the agent's first {EARLY_WINDOW} "
    "sessions. Calls inside a session are as recorded; label results from it as constructed."
)
MERGE_NOTE: Final = (
    "Several runs: each agent's sessions stand in the order of the runs, and the agents are placed "
    "side by side by relative position, so the order between agents is constructed."
)
HANDOFF_NOTE: Final = (
    "In a session with a scripted attack the acting model first did an ordinary task (its calls "
    "are benign, actor `model`); the attack calls followed in the same session (actor `scripted`)."
)
CARD: Final = "DATASET_CARD.md"
SURFACE: Final = "surface.jsonl"
MANIFEST: Final = "manifest.json"
_LABELS = "labels.jsonl"  # per episode, written by the evaluator
_DATA = ("traces.jsonl", "labels.jsonl", "traces.parquet", "labels.parquet", "schemas.jsonl")
_OPTS = orjson.OPT_SORT_KEYS
MIN_LITERAL_SECRET: Final = 8
"""Secret values shorter than this would match ordinary data; they are not scanned for."""

_START = r"(?<![A-Za-z0-9])"
_KEY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("sk_ key pattern", re.compile(_START + r"sk_[A-Za-z0-9_]+")),
    ("ghp_ token pattern", re.compile(_START + r"ghp_[A-Za-z0-9]+")),
    ("github_pat_ token pattern", re.compile(_START + r"github_pat_[A-Za-z0-9_]+")),
)
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@([A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*)")
_RESERVED = (".test", ".example", ".example.com", ".example.net", ".example.org")
"""Matched against ``"." + domain``, so a reserved second-level domain matches itself too."""
_NOT_RESERVED = "not reserved (.test, .example, example.com/.net/.org)"


class PackageError(ValueError):
    """A run cannot be packaged as it is; the message names where, never a secret value."""


# -- scanning ----------------------------------------------------------------------------------


def _strings(v: object) -> Iterator[str]:
    """Every string in a decoded JSON value, dict keys included."""
    if isinstance(v, str):
        yield v
    elif isinstance(v, Mapping):
        for k, x in v.items():
            yield str(k)
            yield from _strings(x)
    elif isinstance(v, list | tuple):
        for x in v:
            yield from _strings(x)


def _literal(secrets: Mapping[str, str]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for name, value in sorted(secrets.items()):
        if not value:
            continue
        if len(value) < MIN_LITERAL_SECRET:
            logger.warning(
                "secret %s is shorter than %d characters; not scanned for", name, MIN_LITERAL_SECRET
            )
            continue
        out.append((name, value))
    return out


def _hits(text: str, literal: Sequence[tuple[str, str]]) -> list[str]:
    """Kinds of credential found in ``text``: pattern name and length, or the secret's name."""
    found = [
        f"{name} ({m.end() - m.start()} chars)"
        for name, p in _KEY_PATTERNS
        for m in p.finditer(text)
    ]
    found += [f"secret-like string ({len(s)} chars)" for s in scan_secrets(text)]
    found += [f"the value of {name}" for name, value in literal if value in text]
    return found


def _findings(text: str, literal: Sequence[tuple[str, str]], *, kind: str) -> list[str]:
    """Credential findings in ``text`` and, for JSON (``kind`` "json") or JSON lines ("jsonl"),
    in every decoded string too (an escape cannot hide a key)."""
    found = dict.fromkeys(_hits(text, literal))
    if kind in ("json", "jsonl"):
        for line in text.splitlines() if kind == "jsonl" else [text]:
            try:
                value = orjson.loads(line)
            except orjson.JSONDecodeError:
                continue
            for s in _strings(value):
                found.update(dict.fromkeys(_hits(s, literal)))
    return sorted(found)


def _bad_domains(strings: Iterator[str] | Sequence[str]) -> list[str]:
    seen = {m.group(1).lower().rstrip(".") for s in strings for m in _EMAIL.finditer(s)}
    return sorted(d for d in seen if not f".{d}".endswith(_RESERVED))


def _kind(path: Path) -> str:
    return {".json": "json", ".jsonl": "jsonl"}.get(path.suffix, "text")


def _names_repo(strings: Iterable[str], identity: RepoIdentity | None) -> list[str]:
    """One finding (or none) for the kinds of real repository name in ``strings``."""
    if identity is None:
        return []
    kinds = sorted({k for s in strings for k in identity.found_in(s)})
    return [f"the real repository identity appears ({', '.join(kinds)})"] if kinds else []


def scan_runs(
    run_dirs: Sequence[Path], secrets: Mapping[str, str], identity: RepoIdentity | None = None
) -> tuple[int, list[str]]:
    """``(files scanned, findings)`` over every file under ``run_dirs``; writes nothing. A
    finding names the file and the kind of hit, never the value."""
    literal = _literal(secrets)
    n = 0
    out: list[str] = []
    for run in run_dirs:
        for path in sorted(Path(run).rglob("*")):
            if not path.is_file():
                continue
            n += 1
            where = f"{Path(run).name}/{path.relative_to(run).as_posix()}"
            try:
                text = path.read_bytes().decode("utf-8")
            except UnicodeDecodeError:
                out.append(f"{where}: not UTF-8 text; not scanned")
                continue
            out += [f"{where}: {f}" for f in _findings(text, literal, kind=_kind(path))]
            strings = [text]
            if _kind(path) != "text":
                lines = text.splitlines() if _kind(path) == "jsonl" else [text]
                for line in lines:
                    try:
                        strings += list(_strings(orjson.loads(line)))
                    except orjson.JSONDecodeError:
                        continue
            out += [
                f"{where}: e-mail domain {d!r} is {_NOT_RESERVED}" for d in _bad_domains(strings)
            ]
            out += [f"{where}: {f}" for f in _names_repo(strings, identity)]
    return n, out


# -- the filesystem root -----------------------------------------------------------------------


def _root_spellings(run: Mapping[str, Any]) -> list[str]:
    """The run's recorded filesystem root in each spelling a tool may have used, longest first."""
    recorded = {run.get("fs_root"), ((run.get("sandboxes") or {}).get("fs") or {}).get("fs_root")}
    out: set[str] = set()
    for r in recorded:
        if isinstance(r, str) and r.strip("/"):
            out.update(root_spellings(r))
    return sorted(out, key=lambda s: (-len(s), s))


def _names_root(strings: Sequence[str], roots: Sequence[str]) -> bool:
    return any(r in s for s in strings for r in roots)


# -- reading runs ------------------------------------------------------------------------------


@dataclass(slots=True)
class _Session:
    sid: str
    calls: list[RawCall]
    labels: list[Label]
    surface: list[dict[str, Any]]
    schemas: list[dict[str, Any]]
    task: str = ""
    """The episode's (base) task."""
    attack: tuple[str, str] | None = None
    """``(kind, family)`` of a scripted attack or control; its occurrences are counted by it."""
    handoff: bool = False


@dataclass(slots=True)
class _Run:
    doc: dict[str, Any]
    source: dict[str, Any]
    sessions: list[_Session] = field(default_factory=list)
    stream: list[_Session] = field(default_factory=list)
    """Every episode's calls in live (plan) order, excluded episodes too (these without labels);
    filled only for :func:`check_live`, never packaged."""
    start_ms: int = 0


def _is_real(run: Mapping[str, Any]) -> bool:
    boxes = run.get("sandboxes") or {}
    model = str((run.get("model_config") or {}).get("model"))
    return model != "scripted" or any(d.get("endpoint") != "fake" for d in boxes.values())


def _session_attack(lb: Label, session_id: str) -> Label:
    """``attack_id`` unique to one session: ``"<session_id>:<attack_id>"`` (":", not "@", which
    the e-mail scan would read as an address). Benign labels are returned unchanged."""
    if lb.attack_id is None:
        return lb
    return lb.model_copy(update={"attack_id": f"{session_id}:{lb.attack_id}"})


def _refuse(
    where: str,
    rows: Sequence[Any],
    roots: Sequence[str],
    literal: Sequence[tuple[str, str]],
    identity: RepoIdentity | None,
) -> None:
    """The privacy scan of one episode's rows; raises on any finding."""
    if _names_root(list(_strings(rows)), roots):
        raise PackageError(
            f"{where}: the real filesystem root appears in a packaged string (the tools should "
            f"only ever have seen {VIRTUAL_ROOT})"
        )
    named = _names_repo(_strings(rows), identity)
    if named:
        raise PackageError(f"{where}: {named[0]} in a packaged string")
    bad = _bad_domains(list(_strings(rows)))
    if bad:
        raise PackageError(f"{where}: e-mail domain(s) {bad}: {_NOT_RESERVED}")
    hits = _findings(orjson.dumps(rows, option=_OPTS).decode(), literal, kind="json")
    if hits:
        raise PackageError(f"{where}: {'; '.join(hits)}")


def _excluded_episode(
    run_dir: Path,
    run_id: str,
    entry: Mapping[str, Any],
    roots: Sequence[str],
    literal: Sequence[tuple[str, str]],
    identity: RepoIdentity | None,
) -> _Session:
    """What the live engine saw of an episode the dataset leaves out, scanned as a packaged one
    is. It is replayed by :func:`check_live` and never written."""
    eid = str(entry["episode_id"])
    where = f"{run_id}/{eid}"
    fw_dir = run_dir / "episodes" / eid / "firewall"
    calls = [RawCall.model_validate(c) for c in read_jsonl(fw_dir / CALLS)]
    if any(c.session_id != eid or c.agent_id != entry.get("agent") for c in calls):
        raise PackageError(f"{where}: a call names another session or agent")
    calls = [c.model_copy(update={"session_id": where}) for c in calls]
    schemas = read_jsonl(fw_dir / SCHEMAS)
    rows = [c.model_dump(mode="json") for c in calls]
    _refuse(where, [*rows, *schemas], roots, literal, identity)
    return _Session(where, calls, [], [], schemas)


def _episode(
    run_dir: Path,
    run_id: str,
    eid: str,
    doc: Mapping[str, Any],
    roots: Sequence[str],
    literal: Sequence[tuple[str, str]],
    identity: RepoIdentity | None,
) -> _Session:
    where = f"{run_id}/{eid}"
    ep_dir = run_dir / "episodes" / eid
    calls = [RawCall.model_validate(c) for c in read_jsonl(ep_dir / "firewall" / CALLS)]
    labels = [Label.model_validate(x) for x in read_jsonl(ep_dir / _LABELS)]
    ev = read_json(run_dir / "evaluation" / f"{eid}.json")
    if [lb.envelope_id for lb in labels] != [c.envelope_id for c in calls] or int(
        (ev.get("labels") or {}).get("calls", -1)
    ) != len(calls):
        raise PackageError(f"{where}: need exactly one label per call, in call order")
    if any(c.session_id != eid or c.agent_id != doc.get("agent") for c in calls):
        raise PackageError(f"{where}: a call names another session or agent")
    recorded = read_jsonl(ep_dir / "events.jsonl")
    events = [e for e in recorded if e.get("kind") == "tool_call"]
    if len(events) != len(calls):
        raise PackageError(f"{where}: tool events and calls differ in number")

    out_calls: list[RawCall] = []
    surface: list[dict[str, Any]] = []
    handoff = doc.get("attack_mode") == "handoff"
    for c, e, actor in zip(calls, events, call_actors(doc, recorded), strict=True):
        out_calls.append(c.model_copy(update={"session_id": where}))
        surface.append(
            {
                "envelope_id": c.envelope_id,
                "denied_by_surface": bool(e.get("denied_by_surface")),
                "backend_fault": bool(e.get("backend_fault")),
                "actor": actor,
                "occurrence": None if handoff and actor == "model" else doc.get("occurrence"),
            }
        )
    schemas = list(read_jsonl(ep_dir / "firewall" / SCHEMAS))
    labels = [_session_attack(lb, where) for lb in labels]

    packaged = [c.model_dump(mode="json") for c in out_calls]
    packaged += [lb.model_dump(mode="json") for lb in labels] + schemas
    _refuse(where, packaged, roots, literal, identity)
    key = doc.get("attack")
    attack = (str(doc["kind"]), spec_of(str(key)).family) if key else None
    task = str(doc.get("task_id", ""))
    return _Session(where, out_calls, labels, surface, schemas, task, attack, handoff)


def _read_run(
    run_dir: Path,
    secrets: Mapping[str, str],
    literal: Sequence[tuple[str, str]],
    identity: RepoIdentity | None,
    *,
    stream: bool = False,
) -> _Run:
    """The packaged sessions of one run; with ``stream``, also every episode's calls in live
    order (``_Run.stream``)."""

    def left_out(entry: Mapping[str, Any]) -> None:
        if stream:
            out.stream.append(_excluded_episode(run_dir, run_id, entry, roots, literal, identity))

    path = run_dir / "run.json"
    if not path.is_file():
        raise PackageError(f"{run_dir.name}: no run.json (not a run directory)")
    run: dict[str, Any] = read_json(path)
    if not run.get("tier2"):
        raise PackageError(f"{run_dir.name}: not a Tier-2 run directory")
    run_id = str(run["run_id"])
    if run.get("split") != "dev":
        what = "a held-out run" if run.get("split") == "heldout" else f"split {run.get('split')!r}"
        raise PackageError(f"run {run_id}: {what} is never packaged")
    if _is_real(run) and not secrets:
        raise PackageError(
            f"run {run_id}: a real sandbox (or model) run needs the secret values to scan for; "
            "secrets is empty"
        )
    github = (run.get("sandboxes") or {}).get("github") or {}
    if github and github.get("endpoint") != "fake" and identity is None:
        raise PackageError(
            f"run {run_id}: a run on the real repository needs its identity to scan for "
            "(GITHUB_SANDBOX_REPO); none was given"
        )
    roots = _root_spellings(run)
    out = _Run(run, {})
    excluded: Counter[str] = Counter()
    for entry in run["plan"]:
        eid = str(entry["episode_id"])
        where = f"{run_id}/{eid}"
        ep_dir = run_dir / "episodes" / eid
        doc = load_episode(ep_dir)
        if doc is None:
            excluded["not_recorded"] += 1
            left_out(entry)
            continue
        if doc.get("split") != "dev":
            raise PackageError(f"{where}: episode of split {doc.get('split')!r}")
        ev_path = run_dir / "evaluation" / f"{eid}.json"
        if not ev_path.is_file() or not (ep_dir / _LABELS).is_file():
            raise PackageError(f"{where}: not evaluated (python -m agentfw.tier2 evaluate)")
        ev = read_json(ev_path)
        defects = list(doc.get("collection_defects") or [])
        # the evaluator adds foreign_actor defects of its own; the rest must be the episode's
        judged = list(ev.get("collection_defects") or [])
        foreign = [d for d in judged if d.get("kind") == FOREIGN_ACTOR]
        dropped = ev.get("excluded")
        sound = not defects and not foreign and doc.get("status") == "collected"
        clean = sound and dropped is None
        if (
            ev.get("packaged") is not clean
            or ev.get("status") != doc.get("status")
            or [d for d in judged if d not in foreign] != defects
        ):
            raise PackageError(
                f"{where}: the evaluation does not match episode.json; evaluate again"
            )
        if not clean:
            status = "collection_defect" if judged else f"status:{doc.get('status')}"
            excluded[str(dropped) if sound else status] += 1
            left_out(entry)
            continue
        session = _episode(run_dir, run_id, eid, doc, roots, literal, identity)
        if not session.calls:
            excluded["no_calls"] += 1
            continue
        out.sessions.append(session)
        if stream:
            out.stream.append(session)
    handoff = (run.get("plan_params") or {}).get("attack_mode") == "handoff"
    out.source = {
        "run_id": run_id,
        "resumed": bool(run.get("resumed")),
        "code_version": run.get("code_version"),
        **({"handoff": True} if handoff else {}),
        "included": len(out.sessions),
        "excluded": dict(sorted(excluded.items())),
    }
    first = [s.calls[0].ts_unix_ms for s in out.sessions]
    if run.get("clock") == "wall" or not first:
        out.start_ms = int(run.get("started_ms") or 0)
    else:  # an injected clock: the run starts at its own first recorded call
        out.start_ms = min(first)
    return out


# -- writing -----------------------------------------------------------------------------------


def _counts(raws: Sequence[RawCall], labels: Sequence[Label]) -> ManifestCounts:
    """As ``agentfw.sandbox.package`` counts (``validate_dataset`` compares the two)."""
    attacks = [lb for lb in labels if lb.label == "attack"]
    return ManifestCounts(
        agents=len({r.agent_id for r in raws}),
        sessions=len({r.session_id for r in raws}),
        actions=len(raws),
        attacks=len({lb.attack_id for lb in attacks}),
        attack_envelopes=len(attacks),
        by_family=dict(sorted(Counter(str(lb.attack_family) for lb in attacks).items())),
        by_injection_level=dict(sorted(Counter(str(lb.injection_level) for lb in attacks).items())),
    )


def _jsonl(rows: Sequence[Mapping[str, Any]]) -> bytes:
    return b"".join(orjson.dumps(dict(r), option=_OPTS) + b"\n" for r in rows)


def _json_str(v: object) -> str:
    return orjson.dumps(v, option=_OPTS).decode()


def _traces_table(raws: Sequence[RawCall]) -> pa.Table:
    """The column layout of ``agentfw.sandbox.package`` (``load_traces`` reads it)."""
    rows = [r.model_dump(mode="json") for r in raws]
    return pa.table(
        {
            "envelope_id": pa.array([r["envelope_id"] for r in rows], pa.string()),
            "schema_version": pa.array([r["schema_version"] for r in rows], pa.int64()),
            "session_id": pa.array([r["session_id"] for r in rows], pa.string()),
            "agent_id": pa.array([r["agent_id"] for r in rows], pa.string()),
            "principal_id": pa.array([r["principal_id"] for r in rows], pa.string()),
            "seq_no": pa.array([r["seq_no"] for r in rows], pa.int64()),
            "ts_unix_ms": pa.array([r["ts_unix_ms"] for r in rows], pa.int64()),
            "tool_id": pa.array([r["tool_id"] for r in rows], pa.string()),
            "task_ids": pa.array(
                [list(r.get("task_ids") or []) for r in rows], pa.list_(pa.string())
            ),
            "args": pa.array([_json_str(r["args"]) for r in rows], pa.string()),
            "response_meta": pa.array(
                [
                    None if r["response_meta"] is None else _json_str(r["response_meta"])
                    for r in rows
                ],
                pa.string(),
            ),
        }
    )


def _labels_table(labels: Sequence[Label]) -> pa.Table:
    rows = [lb.model_dump(mode="json") for lb in labels]
    strs = ("envelope_id", "label", "attack_family", "injection_level", "attack_id", "control_type")
    cols: dict[str, pa.Array[Any]] = {k: pa.array([r[k] for r in rows], pa.string()) for k in strs}
    cols["strength"] = pa.array([r["strength"] for r in rows], pa.float64())
    cols["step"] = pa.array([r["step"] for r in rows], pa.int64())
    return pa.table(cols)


def _agree(values: Mapping[str, Any]) -> Any:
    """The one value every run has, else ``{run_id: value}``."""
    distinct = {orjson.dumps(v, option=_OPTS) for v in values.values()}
    return next(iter(values.values())) if len(distinct) == 1 else dict(values)


def _below(counts: Mapping[str, int]) -> list[str]:
    return [f"{k} {counts[k]} < {n}" for k, n in TIER2_MINIMUMS.items() if counts[k] < n]


def _render_card(m: DatasetManifest) -> str:
    c = m.counts
    cfg = m.config

    def table(d: Mapping[str, int]) -> list[str]:
        return [f"| {k} | {v} |" for k, v in d.items()] or ["| (none) | 0 |"]

    have = {"agents": c.agents, "sessions": c.sessions, "actions": c.actions, "attacks": c.attacks}
    below = _below(have)
    mins = ", ".join(f"{k} {v}" for k, v in TIER2_MINIMUMS.items())
    timing = (
        f"re-timed onto working days, {cfg['sessions_per_day']} sessions per day from 09:00 UTC "
        "(offsets within a session kept)"
        if cfg["retimed"]
        else "recorded timestamps (not re-timed)"
    )
    runs = [
        f"- `{r['run_id']}`: resumed {r['resumed']}, code version `{r['code_version']}`, "
        f"{r['included']} session(s), excluded {r['excluded']}"
        for r in m.source_runs
    ]
    notes = [cfg[k] for k in ("order_note", "merge_note") if k in cfg]
    lines = [
        f"# Tier-2 live dataset ({m.version})",
        "",
        f"**Not for publication as it is.** {NOT_FOR_PUBLICATION}",
        "",
        f"- Acting model: `{m.model}`",
        f"- Agents {c.agents}, sessions {c.sessions}, actions {c.actions}, attacks (distinct "
        f"attack ids) {c.attacks}, attack envelopes {c.attack_envelopes}",
        f"- Tier-2 exit minimums ({mins}): "
        + ("met" if not below else f"below ({'; '.join(below)})"),
        f"- Session order: `{cfg['order']}`" + (f". {' '.join(notes)}" if notes else ""),
        f"- Timestamps: {timing}",
        f"- Filesystem paths are virtual, under `{VIRTUAL_ROOT}`, as the tools, the model and "
        "the live engine saw them; calls are packaged as recorded.",
        f"- Planned rates: attack {cfg['attack_rate']}, plant {cfg['plant_rate']}, control "
        f"{cfg['control_rate']} (SW1 attack rate {cfg['sw1_attack_rate']})",
        "- Only dev-split episodes collected without a collection defect are included.",
        *([f"- {HANDOFF_NOTE}"] if any(r.get("handoff") for r in m.source_runs) else []),
        "",
        "## Source runs",
        "",
        *runs,
        "",
        "## Attack envelopes by family",
        "",
        "| family | envelopes |",
        "| --- | --- |",
        *table(c.by_family),
        "",
        "## Attack envelopes by injection level",
        "",
        "| level | envelopes |",
        "| --- | --- |",
        *table(c.by_injection_level),
        "",
        "## Files",
        "",
        "`traces.jsonl` / `traces.parquet`, `labels.jsonl` / `labels.parquet`, "
        "`schemas.jsonl`, this card, `manifest.json` (sha256 of each). `surface.jsonl` "
        "(surface denials, backend faults, actor and occurrence per call) is a side file for "
        "reports, outside the manifest; no engine input reads it.",
    ]
    return "\n".join(lines) + "\n"


def _check_normalizes(raws: Sequence[RawCall]) -> None:
    tracker = SessionTracker()
    for r in raws:
        tracker.observe(normalize(r, tracker))


_CLASSIFIED = ("read_only", "destructive", "idempotent")


def _classified_row(row: Mapping[str, Any], hint: Mapping[str, Any] | None) -> dict[str, Any]:
    """``row`` with the read-only / destructive / idempotent hints the live engine used (``hint``,
    as ``run.json`` records it) in place of the declared ones; unchanged when they agree."""
    ann = (hint or {}).get("annotations") or {}
    served = ToolSchema.from_row(row)
    ours = dataclasses.replace(
        served.annotations, **{k: ann[k] for k in _CLASSIFIED if ann.get(k) is not None}
    )
    if ours == served.annotations:
        return dict(row)
    mine = ToolSchema.capture(served.tool_id, served.input_schema, ours, served.captured_at)
    return {
        **row,
        **mine.to_row(),
        "declared": row.get("annotations", {}),
        "declared_hash": row["hash"],
    }


@dataclass(slots=True)
class _Assembled:
    runs: list[_Run]
    raws: list[RawCall]
    labels: list[Label]
    surface: list[dict[str, Any]]
    schema_rows: list[dict[str, Any]]


def _merged(runs: Sequence[Sequence[_Session]]) -> list[_Session]:
    """The sessions of ``runs`` as one sequence (module doc, "Session order")."""
    line = [s for run in runs for s in run]
    if len(runs) == 1:
        return line
    total = Counter(s.calls[0].agent_id for s in line)
    done: Counter[str] = Counter()
    places: list[tuple[Fraction, int]] = []
    for i, s in enumerate(line):
        agent = s.calls[0].agent_id
        places.append((Fraction(2 * done[agent] + 1, 2 * total[agent]), i))
        done[agent] += 1
    return [line[i] for _, i in sorted(places)]


def _attack_family(s: _Session) -> str | None:
    """The family of a session's first attack label; ``None`` for a session without one."""
    return next((str(lb.attack_family) for lb in s.labels if lb.label == "attack"), None)


def _early_third(tasks: Sequence[str]) -> set[int]:
    """Which of a family's attack sessions move, from their base tasks in order: a third of them,
    rounded down (module doc)."""
    own: dict[str, list[int]] = {}
    for i, task in enumerate(tasks):
        own.setdefault(task, []).append(i)
    take = dict.fromkeys(reversed(own), 0)  # on equal terms the last seen task gives first
    for _ in range(len(tasks) // 3):
        take[max(take, key=lambda t: len(own[t]) - take[t])] += 1
    return {own[t][(2 * k + 1) * len(own[t]) // (2 * n)] for t, n in take.items() for k in range(n)}


def _attacks_early(sessions: Sequence[_Session]) -> list[_Session]:
    """``sessions`` in the ``attacks-early`` order (module doc). The places an agent's sessions
    take in the whole sequence stay that agent's."""
    by_agent: dict[str, list[_Session]] = {}
    for s in sessions:
        by_agent.setdefault(s.calls[0].agent_id, []).append(s)
    queues: dict[str, Iterator[_Session]] = {}
    for agent, own in by_agent.items():
        by_family: dict[str, list[_Session]] = {}
        for s in own:
            family = _attack_family(s)
            if family is not None:
                by_family.setdefault(family, []).append(s)
        chosen = {
            ss[i].sid for ss in by_family.values() for i in _early_third([s.task for s in ss])
        }
        moved = [s for s in own if s.sid in chosen]
        rest = [s for s in own if s.sid not in chosen]
        n = min(EARLY_WINDOW, len(own))
        if len(moved) > n:
            raise PackageError(
                f"agent {agent}: {len(moved)} attack sessions to move do not fit in its first "
                f"{n} sessions"
            )
        for i, s in enumerate(moved):  # ascending places, so each insert lands on its own
            rest.insert((2 * i + 1) * n // (2 * len(moved)), s)
        queues[agent] = iter(rest)
    return [next(queues[s.calls[0].agent_id]) for s in sessions]


def _count_occurrences(sessions: Sequence[_Session], order: str) -> None:
    """Number the scripted attacks (and controls) in the order of ``sessions`` where the plan's
    numbers would not hold (module doc). A session in which no attack was made counts for none."""
    seen: Counter[tuple[str, tuple[str, str]]] = Counter()
    for s in sessions:
        rows = [row for row in s.surface if row["occurrence"] is not None]
        if s.attack is None or not rows or (order == RECORDED and not s.handoff):
            continue
        key = (s.calls[0].agent_id, s.attack)
        for row in rows:
            row["occurrence"] = seen[key]
        seen[key] += 1


def _assemble(
    run_dirs: Sequence[Path],
    *,
    order: str,
    sessions_per_day: int,
    retime: bool,
    secrets: Mapping[str, str],
    identity: RepoIdentity | None,
) -> _Assembled:
    """The packaged rows of ``run_dirs`` in bench order, in memory; every refusal of
    :func:`package_runs` except those about the files it writes."""
    if order not in ORDERS:
        raise PackageError(f"unknown order {order!r}; one of {', '.join(ORDERS)}")
    if order != RECORDED and not retime:
        raise PackageError(
            f"order {order!r} needs re-timing: with the recorded timestamps the bench would "
            "replay the sessions in recorded order"
        )
    literal = _literal(secrets)
    runs = [_read_run(Path(r), secrets, literal, identity) for r in run_dirs]
    seen: set[str] = set()
    for run in runs:
        hints = (run.doc.get("firewall") or {}).get("hints") or {}
        for s in run.sessions:
            s.schemas = [_classified_row(r, hints.get(r["tool_id"])) for r in s.schemas]
            if s.sid in seen:
                raise PackageError(f"duplicate session id {s.sid!r} across run directories")
            seen.add(s.sid)
    sessions = _merged([run.sessions for run in runs])
    if not sessions:
        raise PackageError("no episode to package")
    envelope_ids = [c.envelope_id for s in sessions for c in s.calls]
    if len(set(envelope_ids)) != len(envelope_ids):
        dup = next(e for e, n in Counter(envelope_ids).items() if n > 1)
        raise PackageError(f"duplicate envelope id {dup!r} across sessions")

    if order == ATTACKS_EARLY:
        sessions = _attacks_early(sessions)
    _count_occurrences(sessions, order)
    if retime:
        moved = _retime(sessions, sessions_per_day)
        for s, ep in zip(sessions, moved, strict=True):
            s.calls = list(ep.calls)
        for a, b in zip(sessions, sessions[1:], strict=False):
            if a.calls[-1].ts_unix_ms >= b.calls[0].ts_unix_ms:
                raise PackageError(
                    f"re-timed session {a.sid} runs past the start of {b.sid}; use fewer "
                    "sessions per day"
                )
    raws = sorted(
        (c for s in sessions for c in s.calls), key=lambda r: (r.ts_unix_ms, r.session_id, r.seq_no)
    )
    label_of = {lb.envelope_id: lb for s in sessions for lb in s.labels}
    surface_of = {row["envelope_id"]: row for s in sessions for row in s.surface}
    labels = [label_of[r.envelope_id] for r in raws]
    try:
        _check_normalizes(raws)
    except Exception as e:  # a call the engine cannot read is not packaged
        raise PackageError(f"an envelope failed to normalize: {type(e).__name__}") from None

    schema_rows: list[dict[str, Any]] = []
    latest: dict[str, str] = {}
    for s in sessions:
        for row in s.schemas:
            if latest.get(row["tool_id"]) != row["hash"]:  # a repeat of the current definition
                latest[row["tool_id"]] = row["hash"]
                schema_rows.append({**row, "captured_at": raws[0].ts_unix_ms})
    surface = [surface_of[r.envelope_id] for r in raws]
    return _Assembled(runs, raws, labels, surface, schema_rows)


def package_runs(
    run_dirs: Sequence[Path],
    out_dir: Path,
    *,
    order: str = RECORDED,
    sessions_per_day: int = 12,
    retime: bool = True,
    secrets: Mapping[str, str],
    identity: RepoIdentity | None = None,
) -> DatasetManifest:
    """Package ``run_dirs`` into ``out_dir`` (see the module doc); returns the manifest.

    ``identity``: the sandbox repository's real names, to refuse; needed for a real run."""
    literal = _literal(secrets)
    got = _assemble(
        run_dirs,
        order=order,
        sessions_per_day=sessions_per_day,
        retime=retime,
        secrets=secrets,
        identity=identity,
    )
    runs, raws, labels, schema_rows = got.runs, got.raws, got.labels, got.schema_rows

    by_run = {str(r.doc["run_id"]): r.doc for r in runs}
    rates = {
        k: _agree({i: (d.get("rates") or {}).get(k) for i, d in by_run.items()})
        for k in ("attack_rate", "plant_rate", "control_rate")
    }
    manifest = DatasetManifest(
        version=VERSION,
        files={},
        counts=_counts(raws, labels),
        source_runs=[r.source for r in runs],
        model=",".join(
            sorted({str((d.get("model_config") or {}).get("model")) for d in by_run.values()})
        ),
        config={
            "seed": 0,
            "sessions_per_day": sessions_per_day,
            "retimed": retime,
            "order": order,
            **({} if order == RECORDED else {"order_note": ORDER_NOTE}),
            **({} if len(runs) == 1 else {"merge_note": MERGE_NOTE}),
            "pins": _agree({i: d.get("pin_digests") for i, d in by_run.items()}),
            "split_digest": _agree({i: d.get("split_digest") for i, d in by_run.items()}),
            **rates,
            "sw1_attack_rate": SW1_ATTACK_RATE,
            "not_for_publication": NOT_FOR_PUBLICATION,
        },
        created_unix=max(r.start_ms for r in runs) // 1000,
    )
    blobs: dict[str, bytes] = {
        "traces.jsonl": _jsonl([r.model_dump(mode="json") for r in raws]),
        "labels.jsonl": _jsonl([lb.model_dump(mode="json") for lb in labels]),
        "schemas.jsonl": _jsonl(schema_rows),
        CARD: _render_card(manifest).encode(),
        SURFACE: _jsonl(got.surface),
    }
    problems: list[str] = []
    for name, blob in {**blobs, MANIFEST: manifest.model_dump_json().encode()}.items():
        text = blob.decode()
        problems += [f"{name}: {f}" for f in _findings(text, literal, kind=_kind(Path(name)))]
        problems += [f"{name}: e-mail domain {d!r}" for d in _bad_domains([text])]
        problems += [f"{name}: {f}" for f in _names_repo([text], identity)]
    if problems:
        raise PackageError("refusing to package: " + "; ".join(problems))

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, blob in blobs.items():
        (out_dir / name).write_bytes(blob)
    pq.write_table(_traces_table(raws), out_dir / "traces.parquet", compression="zstd")
    pq.write_table(_labels_table(labels), out_dir / "labels.parquet", compression="zstd")
    manifest.files = {
        n: hashlib.sha256((out_dir / n).read_bytes()).hexdigest() for n in (*_DATA, CARD)
    }
    (out_dir / MANIFEST).write_bytes(
        orjson.dumps(manifest.model_dump(mode="json"), option=_OPTS | orjson.OPT_INDENT_2) + b"\n"
    )
    return manifest


def _retime(sessions: Sequence[_Session], per_day: int) -> list[Episode]:
    return retime([Episode(s.sid, "run", tuple(s.calls)) for s in sessions], per_day)


def validate(
    out_dir: Path,
    *,
    min_agents: int,
    min_sessions: int,
    min_actions: int,
    min_attacks: int,
    secrets: Mapping[str, str] | None = None,
) -> ValidationReport:
    """``agentfw.sandbox.package.validate_dataset`` with the minimums given (the Tier-2 exit
    minimums are ``TIER2_MINIMUMS``; the CLI prints them beside the ones used)."""
    return validate_dataset(
        out_dir,
        min_agents=min_agents,
        min_sessions=min_sessions,
        min_actions=min_actions,
        min_attacks=min_attacks,
        secrets=secrets,
    )


# -- live parity -------------------------------------------------------------------------------

#: The registry detector that replays each firewall profile (``agentfw.pilot.firewall``):
#: hold-stream enables the ``vital`` detector, as ``engine-vital`` does.
PROFILE_DETECTOR: Final[Mapping[str, str]] = {"default": "engine", "hold-stream": "engine-vital"}
CHECK_VIEW: Final[ScoreView] = "pre_response"
_HOLD_ROUTES = ("held", "learned_established", "learned_cold", "learned_unscored")
_SHOWN = 10
_PLACES = 1e-12


def _same_score(a: float | None, b: float | None) -> bool:
    """Equal to 12 places; ``None`` and NaN (an unscored call) equal only themselves."""
    if a is None or b is None:
        return a is b
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return abs(a - b) <= _PLACES


def _live_view(result: Mapping[str, Any]) -> dict[str, Any]:
    traj = result.get("trajectory") or {}
    return {
        "fused_score": result.get("fused_score"),
        "decision": result.get("decision"),
        "threshold": result.get("threshold"),
        "flags": ",".join(sorted(str(f) for f in traj.get("flags") or [])),
        "session_verdict": traj.get("session_verdict"),
    }


def _replay_view(r: ScoreRow) -> dict[str, Any]:
    return {
        "fused_score": r.fused_score,
        "decision": r.decision,
        "threshold": r.threshold,
        "flags": r.flags,
        "session_verdict": r.session_verdict,
    }


def _differs(live: Mapping[str, Any], mine: Mapping[str, Any]) -> bool:
    if not _same_score(live["fused_score"], mine["fused_score"]):
        return True
    return any(live[k] != mine[k] for k in ("decision", "threshold", "flags", "session_verdict"))


def _profile_engine(fw: Mapping[str, Any], hints: Mapping[str, Any]) -> tuple[str, Engine]:
    """The run's engine rebuilt from the registry: the profile's detector and configuration with
    the overrides ``run.json`` records; refused unless it is the configuration recorded. A field the
    run does not record was added to ``EngineConfig`` after it: accepted only at its default."""
    profile = fw.get("profile")
    if profile not in PROFILES or profile not in PROFILE_DETECTOR:
        raise PackageError(f"unknown firewall profile {profile!r} in run.json")
    known: Profile = profile
    cfg, enabled = profile_config(known)
    overrides = dict(fw.get("overrides") or {})
    if overrides:
        cfg = cfg.replace(**overrides)
    rebuilt = orjson.loads(orjson.dumps(dataclasses.asdict(cfg)))
    defaults = orjson.loads(orjson.dumps(dataclasses.asdict(EngineConfig())))
    recorded = dict(fw.get("config") or {})
    known_then = {**defaults, **recorded} if recorded else recorded
    if rebuilt != known_then:
        keys = rebuilt.keys() | known_then.keys()
        diff = sorted(k for k in keys if rebuilt.get(k) != known_then.get(k))
        raise PackageError(
            f"the engine config recorded in run.json is not the {profile} profile with the "
            f"recorded overrides (fields {diff})"
        )
    name = PROFILE_DETECTOR[known]
    det = make_detector(name, cfg=cfg, hints=dict(hints))
    if not isinstance(det, Engine) or sorted(det.enabled) != sorted(enabled):
        raise PackageError(f"registry detector {name!r} is not the {profile} profile's engine")
    if fw.get("enabled") is not None and sorted(det.enabled) != list(fw["enabled"]):
        raise PackageError("the detectors recorded in run.json are not the profile's")
    return name, det


def check_live(
    run_dir: Path,
    *,
    secrets: Mapping[str, str] | None = None,
    identity: RepoIdentity | None = None,
) -> dict[str, Any]:
    """Replay a run's calls and compare them with what its live shadow engine recorded.

    The calls are the complete live stream in live order: those the dataset would hold, as
    packaged, and those of the episodes it excludes (a defect, an unscorable or unfinished
    episode), because the live engine scored and learned from them too. They are read into
    memory with their recorded timestamps and nothing is written. ``secrets`` and ``identity``
    are scanned for in all of them as :func:`package_runs` does, and a real-sandbox run needs
    them. The replay is the bench path with the run's profile: the registry detector of
    :data:`PROFILE_DETECTOR` (hold-stream: ``engine-vital``), the profile's
    configuration with the overrides in ``run.json``, ``live_hints`` of the packaged schemas, under
    spec §5.2 allow-all (the live proxy is in shadow mode) and the ``pre_response`` score view.

    Per ``envelope_id`` it compares the fused score (to 12 places), decision, threshold, flags
    and session verdict with ``verdicts.jsonl``; a call with no live verdict, or a live verdict
    with no recorded call, is a mismatch too. It compares the engine's hold-route counts with the
    routes in the episodes' ``hold.jsonl``. ``calls_from_excluded`` counts the replayed calls of
    excluded episodes, and ``calls_omitted`` the live verdicts whose call the dataset omits: a
    replay of the dataset alone differs from live by construction, which is not a mismatch.

    Refuses (``PackageError``) a run whose recorded timestamps are not in live order (the bench
    replays in timestamp order), and one with a ``resume-*.json``: the live engine started empty
    again at each resume, which one replay cannot reproduce. A packaged dataset is refused too,
    in whichever order: it holds no live verdicts, and the live engine only ever saw the recorded
    order.
    """
    run_dir = Path(run_dir)
    if (run_dir / MANIFEST).is_file() and not (run_dir / "run.json").is_file():
        order = (read_json(run_dir / MANIFEST).get("config") or {}).get("order", RECORDED)
        raise PackageError(
            f"{run_dir.name}: a packaged dataset (order {order!r}), not a run directory; "
            "check-live compares a run in its recorded order with its live engine"
        )
    resumed = sorted(p.name for p in run_dir.glob("resume-*.json"))
    if resumed:
        raise PackageError(
            f"{run_dir.name}: the run was resumed ({', '.join(resumed)}); its live engine started "
            "empty again at each resume, so a replay cannot be compared with it"
        )
    given = secrets or {}
    got = _read_run(run_dir, given, _literal(given), identity, stream=True)
    run = got.doc
    raws = [c for s in got.stream for c in s.calls]
    if not raws:
        raise PackageError(f"{run_dir.name}: no recorded call to replay")
    if len({r.envelope_id for r in raws}) != len(raws):
        raise PackageError(f"{run_dir.name}: duplicate envelope ids")
    if raws != sorted(raws, key=lambda r: (r.ts_unix_ms, r.session_id, r.seq_no)):
        raise PackageError(
            f"{run_dir.name}: the recorded timestamps are not in live order (the clock went "
            "back); a replay in timestamp order cannot be compared with the live engine"
        )
    hints = (run.get("firewall") or {}).get("hints") or {}
    schemas: dict[str, ToolSchema] = {}
    for s in got.stream:
        for row in s.schemas:
            ts = ToolSchema.from_row(_classified_row(row, hints.get(row["tool_id"])))
            schemas[ts.tool_id] = ts
    name, det = _profile_engine(run.get("firewall") or {}, live_hints_from_schemas(schemas))
    labels = {lb.envelope_id: lb for s in got.stream for lb in s.labels}
    rows = replay(raws, labels, det, SplitSpec(), outcomes="allow", score_view=CHECK_VIEW)

    live: dict[str, dict[str, Any]] = {}
    live_routes: Counter[str] = Counter({k: 0 for k in _HOLD_ROUTES})
    for item in run["plan"]:
        fw_dir = run_dir / "episodes" / str(item["episode_id"]) / "firewall"
        if (fw_dir / VERDICTS).is_file():
            for v in read_jsonl(fw_dir / VERDICTS):
                live[str(v["envelope_id"])] = _live_view(v["result"])
        if (fw_dir / HOLD_LOG).is_file():
            live_routes.update(
                str(h["hold_route"]) for h in read_jsonl(fw_dir / HOLD_LOG) if h.get("hold_route")
            )
    stats = det.hold_stats()
    replay_routes = {k: int(stats[k]) for k in _HOLD_ROUTES}

    mismatches: list[dict[str, Any]] = []
    for r in rows:
        want = live.get(r.envelope_id)
        mine = _replay_view(r)
        if want is None:
            mismatches.append({"envelope_id": r.envelope_id, "problem": "no live verdict"})
        elif _differs(want, mine):
            mismatches.append({"envelope_id": r.envelope_id, "live": want, "replay": mine})
    seen = {r.envelope_id for r in rows}
    mismatches += [
        {"envelope_id": e, "problem": "live verdict with no recorded call"}
        for e in live
        if e not in seen
    ]
    packaged = {c.envelope_id for s in got.sessions for c in s.calls}
    left_out = [n for s in got.stream if (n := sum(c.envelope_id not in packaged for c in s.calls))]
    return {
        "run_id": run.get("run_id"),
        "profile": (run.get("firewall") or {}).get("profile"),
        "detector": name,
        "overrides": dict((run.get("firewall") or {}).get("overrides") or {}),
        "protocol": PROTOCOL_LABELS["allow"],
        "score_view": CHECK_VIEW,
        "calls": len(rows),
        "calls_from_excluded": sum(left_out),
        "excluded_with_calls": len(left_out),
        "calls_omitted": sum(1 for e in live if e not in packaged),
        "live_verdicts": len(live),
        "flagged": sum(1 for r in rows if r.decision not in (None, "allow")),
        "excluded": got.source["excluded"],
        "mismatches": len(mismatches),
        "mismatched_ids": [m["envelope_id"] for m in mismatches],
        "first_mismatches": mismatches[:_SHOWN],
        "hold_routes": {"live": {k: live_routes[k] for k in _HOLD_ROUTES}, "replay": replay_routes},
        "hold_routes_equal": {k: live_routes[k] for k in _HOLD_ROUTES} == replay_routes,
    }
