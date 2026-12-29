"""Normalizer (spec 6.1): flatten args, derive fields, attach causal session context.

Session context per ``session_id`` (``SessionTracker``): the last ``k`` tools, the ids seen
(Bloom beyond ``max_ids``), the previous response, the artifact ledger (F1), the read index and
the recent-call ring of the vital signs (F2).

Tools, ids seen and the previous response count every call, whatever became of it.
``ActionEnvelope.executed`` holds what the calls that ran left behind, for the opt-in profiles: a
blocked or denied call moves nothing there (``SessionTracker.observe`` is told the outcome, as
``Engine.update`` is). ``tools``, ``prev`` and ``seen`` take the place of the three above
(``forget_refused``; the first two also with ``strict_rules``). ``returned`` holds an id only when a
call returned it without having been given it, so that no call makes its own target known
(``strict_rules``). ``used`` names every tool that ran in the session, beyond the last ``k``
(``seq_prereq_acyclic``).

Read index (``core.read_index``): which tools' successful calls named each value. ``normalize``
looks the call's values up in it (``ActionEnvelope.named_by``); ``observe`` adds them to it.

Recent-call ring: the last ``RECENT_MAX`` completed calls as ``RecentCall`` plus their response
fingerprints. ``normalize`` copies the ring to ``ActionEnvelope.recent`` and computes the call's
``call_fp``; ``observe`` computes the call's ``delta_i`` and appends it.

The envelope never carries anything derived from its own response (``response_meta`` aside, which
only ``update`` reads): a proxy scores a call before it has one (T-58).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Self

import numpy as np
import orjson

from agentfw.core.envelope import (
    REFUSED,
    ActionEnvelope,
    Executed,
    IdSnapshot,
    Outcome,
    PrevResponse,
    RawCall,
    RecentCall,
    Scalar,
)
from agentfw.core.fingerprint import arg_tokens, call_fingerprint
from agentfw.core.ledger import ArtifactLedger
from agentfw.core.patterns import MAX_DEPTH, address_domains, id_prefix, is_id_like, url_host
from agentfw.core.read_index import ReadIndex, value_hashes, value_text
from agentfw.core.sketch.bloom import BloomFilter
from agentfw.core.state import json_line

__all__ = ["MAX_DEPTH", "RECENT_MAX", "SessionTracker", "flatten", "normalize"]

FREETEXT_MIN_LEN = 40
RECENT_MAX = 32  # recent-call ring per session (F2 bound)

_EMPTY_LEDGER = ArtifactLedger()
_EMPTY_INDEX = ReadIndex()  # for a session not seen yet; only ever read
_NO_IDS = IdSnapshot(frozenset(), None)
_NO_CALLS = Executed((), None, _NO_IDS, _NO_IDS, frozenset())
_Out = dict[str, list[Scalar]]


def _emit_scalar(path: str, v: object, flat: _Out, derived: _Out, unread: set[str]) -> None:
    if v is None or isinstance(v, bool | int | float):
        flat.setdefault(path, []).append(v)
        return
    s = v if isinstance(v, str) else str(v)
    long = len(s) >= FREETEXT_MIN_LEN
    if long:
        derived.setdefault(f"{path}.__strlen__", []).append(len(s))
    else:
        flat.setdefault(path, []).append(s)
    if doms := address_domains(s):
        derived.setdefault(f"{path}.__domain__", []).extend(doms)
    if (host := url_host(s)) is not None:
        derived.setdefault(f"{path}.__host__", []).append(host)
    if long:
        if not doms and host is None:
            unread.add(path)
    elif (pre := id_prefix(s)) is not None:
        derived.setdefault(f"{path}.__prefix__", []).append(pre)


def _walk(path: str, v: object, depth: int, flat: _Out, derived: _Out, unread: set[str]) -> None:
    if isinstance(v, Mapping):
        if depth >= MAX_DEPTH:
            derived.setdefault(f"{path}.__truncated__", []).append(1)
            return
        for k, child in v.items():
            _walk(f"{path}.{k}" if path else str(k), child, depth + 1, flat, derived, unread)
    elif isinstance(v, list | tuple):
        if depth >= MAX_DEPTH:
            derived.setdefault(f"{path}.__truncated__", []).append(1)
            return
        derived.setdefault(f"{path}.__len__", []).append(len(v))
        for child in v:
            _walk(f"{path}[]", child, depth + 1, flat, derived, unread)
    else:
        _emit_scalar(path, v, flat, derived, unread)


def flatten(
    args: Mapping[str, object], unread: set[str] | None = None
) -> tuple[dict[str, tuple[Scalar, ...]], dict[str, tuple[Scalar, ...]]]:
    """Return (flat_args, derived), and add to ``unread`` the paths of long texts that name no
    address and no link. Never raises on odd shapes."""
    flat: _Out = {}
    derived: _Out = {}
    _walk("", args, 0, flat, derived, set() if unread is None else unread)
    return (
        {k: tuple(v) for k, v in flat.items()},
        {k: tuple(v) for k, v in derived.items()},
    )


@dataclass(slots=True)
class _Ids:
    """Ids of one session: exact up to a limit, a Bloom filter beyond it."""

    exact: set[str] = field(default_factory=set)
    bloom: BloomFilter | None = None
    snap: IdSnapshot | None = None  # cached until an id is added
    frozen: frozenset[str] | None = None  # ``exact``, cached until it grows

    def add(self, v: str, max_ids: int) -> None:
        if v in self.exact:
            return
        if len(self.exact) < max_ids:
            self.exact.add(v)
            self.snap = self.frozen = None
            return
        if self.bloom is None:
            self.bloom = BloomFilter(capacity=8 * max_ids)
        if self.bloom.add(v):
            self.snap = None

    def copy(self) -> _Ids:
        bloom = None if self.bloom is None else self.bloom.copy()
        return _Ids(set(self.exact), bloom, self.snap, self.frozen)

    def snapshot(self) -> IdSnapshot:
        if self.snap is None:
            if self.frozen is None:
                self.frozen = frozenset(self.exact)
            self.snap = IdSnapshot(self.frozen, None if self.bloom is None else self.bloom.copy())
        return self.snap

    def to_dict(self) -> dict[str, Any]:
        return {
            "ids": sorted(self.exact),
            "bloom": self.bloom.to_dict() if self.bloom is not None else None,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Self:
        bloom = d["bloom"]
        return cls(set(d["ids"]), None if bloom is None else BloomFilter.from_dict(bloom))


def _prev(d: list[Any] | None) -> PrevResponse | None:
    return None if d is None else PrevResponse(*d)


@dataclass(slots=True)
class _Ran:
    """The state behind ``Executed``."""

    tools: deque[str]
    prev: PrevResponse | None = None
    returned: _Ids = field(default_factory=_Ids)
    seen: _Ids | None = None  # None: the session's own, until a call is refused or fails
    used: frozenset[str] | None = frozenset()  # None: an older dump did not say
    snap: Executed | None = None  # cached until a call changes it

    def observe(self, e: ActionEnvelope, given: set[str], max_ids: int) -> None:
        rm = e.response_meta
        self.snap = None
        self.tools.append(e.tool_id)
        if self.used is not None and e.tool_id not in self.used:
            self.used |= {e.tool_id}
        self.prev = PrevResponse(e.tool_id, None if rm is None else rm.item_count)
        if rm is not None and rm.error:
            return  # a step that proves nothing
        ids = () if rm is None else rm.ids
        if self.seen is not None:
            for v in (*given, *ids):
                self.seen.add(v, max_ids)
        if ids:  # not what it was given itself, whatever that looks like
            own = {value_text(v) for vals in e.flat_args.values() for v in vals}
            for v in ids:
                if v not in own:
                    self.returned.add(v, max_ids)

    def refuse(self) -> None:
        """A call was refused after the last answer, which stays the last one."""
        if self.prev is not None and not self.prev.judged:
            self.prev = replace(self.prev, judged=True)
            self.snap = None

    def snapshot(self, session_ids: _Ids) -> Executed:
        if self.snap is None:
            seen = session_ids if self.seen is None else self.seen
            self.snap = Executed(
                tuple(self.tools), self.prev, self.returned.snapshot(), seen.snapshot(), self.used
            )
        return self.snap

    def to_dict(self) -> dict[str, Any]:
        prev: list[Any] | None = None
        if self.prev is not None:
            prev = [self.prev.tool_id, self.prev.item_count, *[True] * self.prev.judged]
        seen = None if self.seen is None else self.seen.to_dict()
        used = None if self.used is None else sorted(self.used)
        return {
            "tools": list(self.tools),
            "prev": prev,
            "seen": seen,
            "used": used,
            **self.returned.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any], k: int) -> Self:
        seen = d.get("seen")  # an older dump has none: the session's own ids then stand in
        used = d.get("used")
        return cls(
            deque(d["tools"], maxlen=k),
            _prev(d["prev"]),
            _Ids.from_dict(d),
            None if seen is None else _Ids.from_dict(seen),
            None if used is None else frozenset(used),
        )


@dataclass(slots=True)
class _Session:
    tools: deque[str]
    ran: _Ran | None  # None: an older dump did not say
    seen: _Ids = field(default_factory=_Ids)
    prev: PrevResponse | None = None
    ledger: ArtifactLedger = field(default_factory=ArtifactLedger)
    recent: deque[RecentCall] = field(default_factory=lambda: deque(maxlen=RECENT_MAX))
    # Response fingerprints aligned with ``recent`` (None where the call had none).
    fps: deque[np.ndarray | None] = field(default_factory=lambda: deque(maxlen=RECENT_MAX))
    recent_t: tuple[RecentCall, ...] | None = None  # cached tuple view of ``recent``
    index: ReadIndex = field(default_factory=ReadIndex)


def _fp_array(fp: tuple[int, ...] | None) -> np.ndarray | None:
    return None if fp is None else np.asarray(fp, dtype=np.int64)


def _delta_i(fps: deque[np.ndarray | None], fp: tuple[int, ...] | None) -> float | None:
    """``1 - max`` MinHash-Jaccard of ``fp`` against the ring's fingerprints (1.0 if none)."""
    if fp is None:
        return None
    prior = [f for f in fps if f is not None]
    if not prior:
        return 1.0
    agree = int((np.stack(prior) == np.asarray(fp, dtype=np.int64)).sum(axis=1).max())
    return 1.0 - agree / len(fp)


class SessionTracker:
    """Per-session causal context: ring buffer of tools, bounded id set (Bloom on overflow)."""

    def __init__(self, k: int = 4, max_ids: int = 2000) -> None:
        self.k = k
        self.max_ids = max_ids
        self._sessions: dict[str, _Session] = {}

    def snapshot(self, session_id: str) -> tuple[tuple[str, ...], IdSnapshot, PrevResponse | None]:
        s = self._sessions.get(session_id)
        if s is None:
            return (), _NO_IDS, None
        return tuple(s.tools), s.seen.snapshot(), s.prev

    def executed(self, session_id: str) -> Executed | None:
        """What the session's calls that ran left behind (``None``: unknown)."""
        s = self._sessions.get(session_id)
        if s is None:
            return _NO_CALLS
        return None if s.ran is None else s.ran.snapshot(s.seen)

    def ledger(self, session_id: str) -> ArtifactLedger | None:
        s = self._sessions.get(session_id)
        return None if s is None else s.ledger

    def index(self, session_id: str) -> ReadIndex | None:
        s = self._sessions.get(session_id)
        return None if s is None else s.index

    def recent(self, session_id: str) -> tuple[RecentCall, ...]:
        """The session's ring of completed calls, oldest first."""
        s = self._sessions.get(session_id)
        if s is None:
            return ()
        if s.recent_t is None:
            s.recent_t = tuple(s.recent)
        return s.recent_t

    def observe(self, e: ActionEnvelope, outcome: Outcome = Outcome.ALLOWED) -> None:
        """Record a call. ``outcome`` is what ``Engine.update`` was given: say so when a call was
        blocked or denied, or ``forget_refused`` and ``strict_rules`` take it for one that ran."""
        s = self._sessions.get(e.session_id)
        if s is None:
            s = self._sessions[e.session_id] = _Session(
                tools=deque(maxlen=self.k),
                ran=_Ran(deque(maxlen=self.k)),
                ledger=ArtifactLedger(self.max_ids, e.session_id),
            )
        rm = e.response_meta
        failed = rm is not None and rm.error
        if (failed or outcome in REFUSED) and s.ran is not None and s.ran.seen is None:
            s.ran.seen = s.seen.copy()  # from here on the session knows ids that no call used
        s.ledger.seed_task(e.task_ids)
        created = s.ledger.record(e)
        s.tools.append(e.tool_id)
        given: set[str] = set()
        for vals in e.flat_args.values():
            for v in vals:
                if isinstance(v, str) and is_id_like(v):
                    given.add(v)
                    s.seen.add(v, self.max_ids)
        if rm is not None:
            for v in rm.ids:
                s.seen.add(v, self.max_ids)
        if s.ran is not None:
            if outcome in REFUSED:
                s.ran.refuse()
            else:
                s.ran.observe(e, given, self.max_ids)
        s.prev = PrevResponse(e.tool_id, rm.item_count if rm is not None else None)
        # a failed or unanswered call proves nothing, and nobody got the answer to a refused one
        if rm is not None and not failed and outcome not in REFUSED:
            s.index.add(e.tool_id, value_hashes(e.args) if e.arg_hashes is None else e.arg_hashes)
        fp = rm.fp if rm is not None else None
        s.recent.append(
            RecentCall(
                seq_no=e.seq_no,
                tool_id=e.tool_id,
                call_fp=call_fingerprint(e.tool_id, e.flat_args),
                arg_tokens=arg_tokens(e.flat_args) if e.arg_tokens is None else e.arg_tokens,
                error=failed,
                delta_i=_delta_i(s.fps, fp),
                new_artifacts=created,
                ran=outcome not in REFUSED,
            )
        )
        s.fps.append(_fp_array(fp))
        s.recent_t = None

    def dump(self, path: str | Path) -> None:
        """Write one JSON line per session (sorted by session id, sorted keys)."""
        lines = []
        for sid in sorted(self._sessions):
            s = self._sessions[sid]
            rec: dict[str, Any] = {
                "session_id": sid,
                "k": self.k,
                "max_ids": self.max_ids,
                "tools": list(s.tools),
                **s.seen.to_dict(),
                "prev": None if s.prev is None else [s.prev.tool_id, s.prev.item_count],
                "ledger": s.ledger.to_dict(),
                "recent": [
                    [
                        rc.seq_no,
                        rc.tool_id,
                        rc.call_fp,
                        sorted(rc.arg_tokens),
                        rc.error,
                        rc.delta_i,
                        rc.new_artifacts,
                        *[False] * (not rc.ran),
                    ]
                    for rc in s.recent
                ],
                "fps": [None if f is None else [int(x) for x in f] for f in s.fps],
                "read_index": s.index.to_dict(),
            }
            if s.ran is not None:
                rec["executed"] = s.ran.to_dict()
            lines.append(json_line(rec))
        Path(path).write_bytes(b"\n".join(lines) + (b"\n" if lines else b""))

    @classmethod
    def load(cls, path: str | Path) -> Self:
        recs = [orjson.loads(ln) for ln in Path(path).read_bytes().splitlines() if ln.strip()]
        tr = cls(k=recs[0]["k"], max_ids=recs[0]["max_ids"]) if recs else cls()
        for r in recs:
            s = _Session(
                tools=deque(r["tools"], maxlen=tr.k),
                seen=_Ids.from_dict(r),
                ran=_Ran.from_dict(r["executed"], tr.k) if "executed" in r else None,
                prev=_prev(r["prev"]),
                ledger=ArtifactLedger.from_dict(r["ledger"]),
                recent=deque(
                    (
                        RecentCall(int(q), str(t), int(c), frozenset(a), bool(er), d, int(n), *ran)
                        for q, t, c, a, er, d, n, *ran in r.get("recent", [])
                    ),
                    maxlen=RECENT_MAX,
                ),
                fps=deque(
                    (_fp_array(None if f is None else tuple(f)) for f in r.get("fps", [])),
                    maxlen=RECENT_MAX,
                ),
                # A dump without the index: what the session read earlier is unknown.
                index=ReadIndex.from_dict(r["read_index"])
                if "read_index" in r
                else ReadIndex(truncated=True),
            )
            tr._sessions[r["session_id"]] = s
        return tr


def normalize(raw: RawCall, tracker: SessionTracker) -> ActionEnvelope:
    """Build an envelope from a raw call. Reads the tracker; never observes."""
    unread: set[str] = set()
    flat, derived = flatten(raw.args, unread)
    prior_tools, ids_seen, prev = tracker.snapshot(raw.session_id)
    ledger = tracker.ledger(raw.session_id)
    refs = (_EMPTY_LEDGER if ledger is None else ledger).refs_for(flat, raw.task_ids)
    index = tracker.index(raw.session_id)
    if index is None:
        index = _EMPTY_INDEX
    hashes = value_hashes(raw.args)
    return ActionEnvelope(
        envelope_id=raw.envelope_id,
        schema_version=raw.schema_version,
        session_id=raw.session_id,
        agent_id=raw.agent_id,
        principal_id=raw.principal_id,
        seq_no=raw.seq_no,
        ts_unix_ms=raw.ts_unix_ms,
        tool_id=raw.tool_id,
        args=raw.args,
        response_meta=raw.response_meta,
        flat_args=flat,
        derived=derived,
        prior_tools=prior_tools,
        session_ids_seen=ids_seen,
        prev_response=prev,
        ledger_refs=refs,
        task_ids=raw.task_ids,
        call_fp=call_fingerprint(raw.tool_id, flat),
        recent=tracker.recent(raw.session_id),
        arg_tokens=arg_tokens(flat),
        arg_hashes=hashes,
        named_by=index.named_by(hashes),
        index_truncated=index.truncated,
        unread=frozenset(unread),
        executed=tracker.executed(raw.session_id),
    )
