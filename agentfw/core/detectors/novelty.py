"""Novelty detector: Good-Turing unseen-mass per (agent, tool, path) (spec §6.5).

Scored paths: CATEGORICAL and ID typed paths, plus the derived ``__domain__`` / ``__host__`` /
``__prefix__`` paths (categorical by construction). Values are keyed by
``base.value_key(v, freetext_min_len)``: ``str(v)``, hashed when it is that long or longer (so a
long derived host or a 400-digit int is never stored) or when ``str`` refuses a huge int.

A value is *seen* when it is in the record's LRU (``novelty_lru`` entries) or its count-min
estimate in the lazily allocated ``evicted`` sketch is > 0 (D-011). Seen scores 0; unseen scores
``(1 - n_singletons / n_total) * min(1, n_total / novelty_full_n)`` (``novelty_full_n`` = 50 by
user decision, decision 008; spec §6.5: 200); a path's score is the max over its values. Evidence:
``p_unseen`` (= n_singletons / n_total of the record used; per call: see below), ``unseen_score``
(the unseen formula), ``n_total``, ``n_distinct``, ``value_hash`` (xxhash64 hex), ``prior_used``;
the raw value is added only for non-ID types.

BOOL-typed paths (FR2 N1) are tracked too, but only a value that *contradicts* BOOL
(``schema_infer.contradicts_bool``: a number outside {0, 1}) is scored there: as an unseen value
against the field's observed boolean vocabulary, with the same formula and ramp, no prior, and
evidence ``type_violation="bool"``. Boolean-like values in a BOOL path produce no score. Without
this, a count field with only 0/1 history is typed BOOL and its first large value (scored before
the update that retypes the field) would be invisible to every detector.

Amendment A1.3 (``mag_bool_numeric``, wired by the engine as ``numeric_ref``): that score is only
a fallback. ``numeric_ref(agent, tool, path)`` is ``MagnitudeDetector.has_ref``: True when
magnitude has a usable reference for the field (a warm own record, which it now learns from the
BOOL-typed 0 / 1 numbers, or a warm pooled prior) and therefore scores the contradicting value
by its size; novelty then emits nothing for the path. It is asked only when a value contradicts
BOOL. Tracking of BOOL paths in ``update`` is the same either way. With ``numeric_ref=None``
(the switch off, or the engine without magnitude) the FR2 N1 score is always emitted.

Remaining limits with the switch on (pinned in ``tests/core/test_engine.py``): (1) the cold
window: while the field holds fewer than ``mag_cold_n`` learned numbers and no warm pooled prior
exists (the first observations, or a history of ``True`` / ``False`` only, which is never
pushed), magnitude is cold and the fallback scores the first number outside {0, 1} as unseen,
whatever its size (0.30 after ``[1]*25``, 1.0 after ``[True]*60``). (2) A constant history flags
the next integer: after ``[1]*60`` the field never varied, so magnitude's scale is the
``mag_eps`` floor and a ``2`` scores about 1.0 (z = 8.1), as for any constant numeric field; it
stays so on later ones while the first was BLOCKED, since a blocked call learns nothing. (3) A
contradiction that is not above the learned range is no longer flagged: once magnitude has a
reference it scores the value by its size alone, with the field's direction (§6.3), and novelty
emits nothing. A negative number in an ``up`` field (``qty`` / ``amount`` / ``count`` / ``total``
names, money / count hints) scores about 0.01 (one-sided, z = 0: after ``[0, 1]*40`` both ``-5``
and ``-10000`` in ``qty``), and so does a fraction between 0 and 1 in any field; a ``both`` field
still scores a large negative number by its size. Before the amendment novelty scored each of
them 1.0. (4) Under ``mag_bool_numeric=True`` an infinite number in a BOOL-typed field scores 1.0
by magnitude; with the switch off it is scored by no detector (pre-amendment behaviour). With the
switch off (pre-amendment) the first number outside {0, 1} scores by novelty alone, and after a
learned BOOL -> NUMERIC switch magnitude starts cold (it never pushed the BOOL-typed history).

Cold keys (``n_total < mag_cold_n``, ruling NV1) may consult the pooled prior (§6.10) via
``PriorSource.novelty_ref``: a value is then seen if either record has it, and an unseen value is
scored with the prior's counts times ``prior_novelty_discount`` (D-012). With no prior the
behaviour is exactly the formula above.

Lenient reads (``lenient_reads``): an unseen value of an ID path on a tool declared a read scores
at most ``fusion.support_line``, with evidence ``supports: "any"``: an agent that looks up records
looks up new ones, so a new one only backs up another reason (``rule_block.backed_up``). That an
argument names records shows by ``type_min_obs`` learned calls that each brought a new one; one that
always names the same few opens a mailbox, a folder or an account, and there a new value counts in
full. The derived paths are judged in full: an id of a new kind is still new.

How many new ones is another matter: when a day brings more than ``_FRESH_TIMES`` times as many as
any of the last ``FRESH_DAYS`` days that brought some (``FreshRecord``, at least
``_FRESH_MIN_DAYS`` of them), a second score at ``fusion.ask_line`` asks about it (evidence
``asks: "records"``, ``observed``: how many with this call). Only learned calls count, so the limit
can triple from one day to the next and no faster, unless somebody approves more. Some APIs number
their records, so the whole numbers of a NUMERIC argument have the same limit, once
``type_min_obs`` calls each brought a new one; that is all this detector says about a number.

Per call (``learn_per_call``, ``NoveltyRecord.push_call``): the share of new values is meant to say
how often a session's next value is one nobody had. Counted by value, one approved list of fifty new
files says that new files are usual, and a branch that its own task names twenty times says that
branches are used again. So a call weighs one and its values share that weight; a value stays a
single one until a second session uses it; and a session counts each value once (``n_uses``, which
then stands for ``n_total`` in the share, not in the ramp). While one session alone has used the
path (``only``) all its values are single ones, so what another session brings scores 0; that one
session is held to the few values it uses by its calls. There is no sketch then: what fell out of
the LRU is new again.

Where new values come back, as a case does when its customer writes again, few uses are new though
most sessions bring one. So the record keeps the latest sessions that used the path too
(``sessions``, ``core.by_session``; one that goes on for days is another one every day), each with
whether it brought a new value. When more of them did than the line for an approval leaves (one less
``fusion.ask_line``), and at least ``hold_min_sessions``, a new value is no reason by itself: it
scores at most ``fusion.support_line`` with ``supports: "any"``, as above. This takes a fixed
threshold (``cal_fixed``).

A session that goes on for days has days of its own to be held to. Two threads with a project each
share none, so by who else uses a value a new one is no news in either, and a foreign project would
pass in both. So where the session that asks used the path on a day before, a new value scores at
least ``(n - k) / (n + 1)``: of ``n`` such later days, of any session, ``k`` brought one (evidence
``later_days``: ``n``, where that is what decides). A session on its first day is not held to it.
That goes by the agent's own record, not by a prior.

Amendment A2 revision 2 (``hold_nov_count``): the engine calls ``count_unseen`` for a held first
sighting. It adds one to ``n_total``, ``n_singletons`` and ``n_distinct`` (creating the record if
needed; per call, ``n_singletons`` and ``n_uses`` grow by the share of the call's values that are
new) without adding the value to the LRU or the sketch: the field's estimated new-value rate keeps
growing while held values stay unseen. Per call its session counts as one that brought a new value
as well, and on a path of a type that is not counted so, that is all that counts (``note_new``).

``score`` is pure: it never reorders the LRU. Only ``update`` touches LRU order. When an evicted
value reappears it is re-inserted with count ``estimate + 1`` (and ``n_singletons`` decremented if
the estimate was 1).
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, ClassVar, Self

import xxhash

from agentfw.core.by_session import DAY_MS, SESSIONS_MAX, drop_oldest, session_day, session_hash
from agentfw.core.config import EngineConfig
from agentfw.core.detectors.base import PriorSource, iter_fields, value_key
from agentfw.core.envelope import ActionEnvelope, DetectorScore, FieldType, Scalar
from agentfw.core.fusion import ask_line, support_line
from agentfw.core.hints import ToolHint, declared
from agentfw.core.patterns import try_number
from agentfw.core.read_index import value_text
from agentfw.core.schema_infer import TypeView, contradicts_bool
from agentfw.core.sketch.cms import CountMinSketch
from agentfw.core.state import StateStore, key_fresh, key_nov, register_record

__all__ = ["FRESH_DAYS", "NAME", "FreshRecord", "NoveltyDetector", "NoveltyRecord"]

NAME = "novelty"
FRESH_DAYS = 7  # days with new records that today is compared with
_FRESH_MIN_DAYS = 2  # fewer say nothing about what is usual
_FRESH_TIMES = 3  # so many times the most of one of them is too many
_SCORED = frozenset({FieldType.CATEGORICAL, FieldType.ID})
_TRACKED = _SCORED | {FieldType.BOOL}  # BOOL: only type-violating values are scored

# What a session did on a day that it used a path (``NoveltyRecord.sessions``), added up.
_BROUGHT = 1  # a value nobody had used, after another session had used the path
_LATER = 2  # it had used the path on a day before
_BROUGHT_LATER = 4  # on such a day a value nobody had used


@register_record
@dataclass(slots=True)
class NoveltyRecord:
    KIND: ClassVar[str] = "nov"
    seen: OrderedDict[str, int]
    n_total: int
    n_singletons: float  # whole unless ``learn_per_call``
    n_distinct: int
    evicted: CountMinSketch | None
    #: ``learn_per_call``: the values one session used, with its hash and the weight each brought.
    one_session: dict[str, tuple[str, float]]
    #: and those of several: the hashes of the latest, the last one last.
    shared: dict[str, list[str]]
    #: The weight of every first use of a value in a session. 0: never counted.
    n_uses: float
    #: The hash of the session, while all that was learned of the path is from that one.
    only: str
    #: The latest sessions that used the path, by ``session_day``, each with what it did that day.
    sessions: dict[str, int]

    def __init__(
        self,
        seen: OrderedDict[str, int] | None = None,
        n_total: int = 0,
        n_singletons: float = 0,
        n_distinct: int = 0,
        evicted: CountMinSketch | None = None,
        one_session: dict[str, tuple[str, float]] | None = None,
        shared: dict[str, list[str]] | None = None,
        n_uses: float = 0,
        only: str = "",
        sessions: dict[str, int] | None = None,
    ) -> None:
        self.seen = OrderedDict() if seen is None else seen
        self.n_total = n_total
        self.n_singletons = n_singletons
        self.n_distinct = n_distinct
        self.evicted = evicted
        self.one_session = {} if one_session is None else one_session
        self.shared = {} if shared is None else shared
        self.n_uses = n_uses
        self.only = only
        self.sessions = {} if sessions is None else sessions

    def is_seen(self, v: str) -> bool:
        return v in self.seen or (self.evicted is not None and self.evicted.estimate(v) > 0)

    def count_new(self, values: Iterable[str]) -> int:
        """How many different ones of ``values`` it does not hold. The sketch is not asked: after
        enough values it takes any for a known one."""
        return sum(v not in self.seen for v in set(values))

    def push(self, v: str, cfg: EngineConfig) -> None:
        """Fold one value in: LRU + singleton bookkeeping, evicting to the sketch (D-011)."""
        self.n_total += 1
        self.forget_sessions()
        count = self.seen.get(v)
        if count is not None:
            if count == 1:
                self.n_singletons = max(0, self.n_singletons - 1)
            self.seen[v] = count + 1
            self.seen.move_to_end(v)
            return
        est = self.evicted.estimate(v) if self.evicted is not None else 0
        if est > 0:  # evicted earlier: already counted in n_distinct
            if est == 1:
                self.n_singletons = max(0, self.n_singletons - 1)
            self.seen[v] = est + 1
        else:
            self.seen[v] = 1
            self.n_singletons += 1
            self.n_distinct += 1
        while len(self.seen) > cfg.novelty_lru:
            old, c = self.seen.popitem(last=False)
            if self.evicted is None:
                self.evicted = CountMinSketch(cfg.cms_width, cfg.cms_depth)
            self.evicted.add(old, c)

    def p_unseen(self, who: str = "") -> float:
        """The share of new values, of a record that is not empty. ``who``: the hash of the session
        that asks (``learn_per_call``)."""
        uses = self.n_total if who == self.only else self.n_uses or self.n_total
        return min(1.0, self.n_singletons / uses)

    def usual(self, least: int, rare: float) -> bool:
        """Whether more than ``rare`` of the latest sessions, and at least ``least`` of them,
        brought a value nobody had used."""
        some = sum(did & _BROUGHT for did in self.sessions.values())
        return some >= least and some > rare * len(self.sessions)

    def new_to(self, who: str, today: str) -> tuple[float, int]:
        """How new a value nobody had used is to a session that used the path on a day before, and
        the later days, of all sessions, which say so. To any other one: 0."""
        did = self.sessions.get(today)
        if not (self._was_here(who) if did is None else did & _LATER):
            return 0.0, 0
        later = [did for did in self.sessions.values() if did & _LATER]
        none = sum(not did & _BROUGHT_LATER for did in later)
        return none / (len(later) + 1), len(later)

    def _was_here(self, who: str) -> bool:
        return any(day.startswith(who) for day in self.sessions)

    def forget_sessions(self) -> None:
        """Without ``learn_per_call`` nobody counts them."""
        self.n_uses, self.only = 0, ""
        self.sessions.clear()

    def used_by(self, session: str, ts_unix_ms: int) -> str:
        """Note the session of a call before the call is counted. Returns its ``session_day``."""
        who, today = session_hash(session), session_day(session, ts_unix_ms)
        if not self.n_total:
            self.only = who
        elif self.only != who:
            self.only = ""
        if today not in self.sessions:
            self.sessions[today] = _LATER if self._was_here(who) else 0
            drop_oldest(self.sessions)
        return today

    def brought(self, today: str) -> None:
        """Note that a session named a value nobody had used. To the first of all everything is
        new, so while it is alone that says nothing to the others."""
        if not self.only:
            self.sessions[today] |= _BROUGHT
        if self.sessions[today] & _LATER:
            self.sessions[today] |= _BROUGHT_LATER

    def push_call(
        self, values: Sequence[str], session: str, ts_unix_ms: int, cfg: EngineConfig
    ) -> None:
        """Fold one call in by its different ``values``, at least one (``learn_per_call``)."""
        who, today = session_hash(session), self.used_by(session, ts_unix_ms)
        uses = self.n_uses or self.n_total  # of what was learned without the switch: the values
        self.n_total += 1
        weight = 1 / len(values)
        for v in values:
            count = self.seen.get(v, 0)
            if not count:
                self.one_session[v] = who, weight
                self.n_singletons += weight
                self.n_distinct += 1
                self.brought(today)
            if not count or self._first_use(v, who):
                uses += weight
            self.seen[v] = count + 1
            self.seen.move_to_end(v)
        self.n_uses = uses
        while len(self.seen) > cfg.novelty_lru:
            old, _ = self.seen.popitem(last=False)
            self.one_session.pop(old, None)  # it stays counted: one session used it
            self.shared.pop(old, None)

    def _first_use(self, v: str, who: str) -> bool:
        """Whether a session uses the known ``v`` for the first time, as far as is remembered."""
        if (first := self.one_session.get(v)) is not None:
            if first[0] == who:
                return False
            del self.one_session[v]
            self.n_singletons = max(0.0, self.n_singletons - first[1])
            self.shared[v] = [first[0], who]
            return True
        users = self.shared.setdefault(v, [])
        if known := who in users:
            users.remove(who)
        users.append(who)
        del users[:-SESSIONS_MAX]
        return not known

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "seen": [[v, c] for v, c in self.seen.items()],  # LRU order, oldest first
            "n_total": self.n_total,
            "n_singletons": self.n_singletons,
            "n_distinct": self.n_distinct,
            "evicted": None if self.evicted is None else self.evicted.to_dict(),
        }
        # omitted while empty: dumps of other configurations stay as they were
        if self.one_session:
            out["one_session"] = [[v, s, w] for v, (s, w) in self.one_session.items()]
        if self.shared:
            out["shared"] = [[v, *users] for v, users in self.shared.items()]
        if self.n_uses:
            out["n_uses"] = self.n_uses
        if self.only:
            out["only"] = self.only
        if self.sessions:
            out["sessions"] = [[day, did] for day, did in self.sessions.items()]
        return out

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Self:
        ev, single = d.get("evicted"), d["n_singletons"]
        return cls(
            OrderedDict((str(v), int(c)) for v, c in d["seen"]),
            int(d["n_total"]),
            single if isinstance(single, float) else int(single),
            int(d["n_distinct"]),
            None if ev is None else CountMinSketch.from_dict(ev),
            {str(v): (str(s), float(w)) for v, s, w in d.get("one_session", ())},
            {str(v): [str(s) for s in users] for v, *users in d.get("shared", ())},
            float(d.get("n_uses", 0)),
            str(d.get("only", "")),
            {str(day): int(did) for day, did in d.get("sessions", ())},
        )


@register_record
@dataclass(slots=True)
class FreshRecord:
    """How many records an (agent, declared read, argument) named for the first time
    (``lenient_reads``): ``today``, on ``day``, and on each of the last ``FRESH_DAYS`` days before
    it that brought any, oldest first. ``calls``: how many calls ever brought one."""

    KIND: ClassVar[str] = "fresh"
    day: int
    today: int = 0
    recent: list[int] = field(default_factory=list)
    calls: int = 0

    def on(self, day: int) -> tuple[int, list[int]]:
        """The count of ``day`` so far, and of those before it. A call dated before the latest day
        counts on the latest."""
        if day <= self.day:
            return self.today, self.recent
        return 0, [*self.recent, self.today][-FRESH_DAYS:]

    def add(self, day: int, new: int) -> None:
        self.today, self.recent = self.on(day)
        self.day = max(self.day, day)
        self.today += new
        self.calls += 1

    def to_dict(self) -> dict[str, object]:
        recent = list(self.recent)
        return {"day": self.day, "today": self.today, "recent": recent, "calls": self.calls}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Self:
        recent = [int(n) for n in d["recent"]]
        return cls(int(d["day"]), int(d["today"]), recent, int(d["calls"]))


def _vhash(v: str) -> str:
    return xxhash.xxh64_hexdigest(v.encode("utf-8", "surrogatepass"))


def _whole(values: Iterable[Scalar], max_len: int) -> list[str]:
    """The whole numbers among ``values`` by their digits: ``412``, ``412.0`` and ``"412"`` are
    one. Of ``max_len`` digits and more a hash is kept, as of a text."""
    out = []
    for v in values:
        n = try_number(v)
        if n is not None and n.is_integer():
            out.append(value_key(value_text(v.strip() if isinstance(v, str) else v), max_len))
    return out


class NoveltyDetector:
    name: str = NAME

    def __init__(
        self,
        store: StateStore,
        cfg: EngineConfig,
        priors: PriorSource | None = None,
        numeric_ref: Callable[[str, str, str], bool] | None = None,
        hints: Mapping[str, ToolHint] = MappingProxyType({}),
    ) -> None:
        self._store = store
        self._cfg = cfg
        self._priors = priors
        # spec A1.3: ``numeric_ref(agent, tool, path)`` is True when magnitude can score a
        # BOOL-contradicting number of that field by its size; novelty then stays silent.
        self._numeric_ref = numeric_ref
        self._hints = hints

    def _record(self, key: str) -> NoveltyRecord | None:
        rec = self._store.get(key)
        return rec if isinstance(rec, NoveltyRecord) else None

    def _prior(self, rec: NoveltyRecord | None, tool: str, path: str) -> NoveltyRecord | None:
        """Pooled prior for a cold key (the 1.10 plug-in point); None when not applicable."""
        own_n = rec.n_total if rec is not None else 0
        if self._priors is None or own_n >= self._cfg.mag_cold_n:
            return None
        return self._priors.novelty_ref(tool, path)

    def _score_path(
        self,
        rec: NoveltyRecord | None,
        prior: NoveltyRecord | None,
        values: tuple[Scalar, ...],
        field_name: str,
        is_id: bool,
        who: str,
        today: str,
        violation: str | None = None,
    ) -> DetectorScore | None:
        """``who`` asks, ``today``: its ``session_day``; both empty without ``learn_per_call``."""
        basis = prior if prior is not None else rec
        n_total = basis.n_total if basis is not None else 0
        n_distinct = basis.n_distinct if basis is not None else 0
        p_unseen, s_unseen = 0.0, 0.0
        if basis is not None and n_total > 0:
            p_unseen = basis.p_unseen(who)
            s_unseen = (1.0 - p_unseen) * min(1.0, n_total / self._cfg.novelty_full_n)
        if prior is not None:
            s_unseen *= self._cfg.prior_novelty_discount
        own = rec if today and prior is None else None  # to be asked about a new value, once
        later_days = 0
        best: tuple[float, str] | None = None
        for raw in values:
            if raw is None:
                continue
            v = value_key(raw, self._cfg.freetext_min_len)
            seen = (rec is not None and rec.is_seen(v)) or (prior is not None and prior.is_seen(v))
            if not seen and own is not None:
                s, n = own.new_to(who, today)
                own = None
                if s > s_unseen:
                    s_unseen, later_days = s, n
            s = 0.0 if seen else s_unseen
            if best is None or s > best[0]:
                best = (s, v)
        if best is None:
            return None
        s, v = best
        ev: dict[str, object] = {
            "p_unseen": p_unseen,
            "unseen_score": s_unseen,
            "n_total": n_total,
            "n_distinct": n_distinct,
            "value_hash": _vhash(v),
            "prior_used": prior is not None,
        }
        if later_days:
            ev["later_days"] = later_days
        if not is_id:
            ev["value"] = v
        if violation is not None:
            ev["type_violation"] = violation
        return DetectorScore(NAME, field_name, s, ev)

    def score(self, e: ActionEnvelope, types: TypeView) -> list[DetectorScore]:
        out: list[DetectorScore] = []
        numeric_ref = self._numeric_ref
        lenient = self._lenient(e.tool_id)
        who = today = ""
        if self._cfg.learn_per_call:
            who, today = session_hash(e.session_id), session_day(e.session_id, e.ts_unix_ms)
        for path, values in iter_fields(e):
            ft = types(path)
            if lenient and ft is FieldType.NUMERIC and path in e.flat_args:
                rec = self._record(key_nov(e.agent_id, e.tool_id, path))
                fresh = self._store.get(key_fresh(e.agent_id, e.tool_id, path))
                if rec is None or not isinstance(fresh, FreshRecord):
                    continue
                if fresh.calls >= self._cfg.type_min_obs:
                    out += self._too_many(e, path, self._numbers(values), rec, fresh)
                continue
            if ft is FieldType.BOOL:
                bad = tuple(v for v in values if v is not None and contradicts_bool(v))
                if bad and not (
                    numeric_ref is not None and numeric_ref(e.agent_id, e.tool_id, path)
                ):
                    rec = self._record(key_nov(e.agent_id, e.tool_id, path))
                    ds = self._score_path(rec, None, bad, path, False, who, today, "bool")
                    if ds is not None:
                        out.append(ds)
                continue
            if ft not in _SCORED:
                continue
            rec = self._record(key_nov(e.agent_id, e.tool_id, path))
            prior = self._prior(rec, e.tool_id, path)
            ds = self._score_path(rec, prior, values, path, ft is FieldType.ID, who, today)
            if ds is None:
                continue
            if ds.score > 0.0 and self._usual(rec if prior is None else prior):
                ds = self._backs_up(ds)
            if not (lenient and ft is FieldType.ID):
                out.append(ds)
                continue
            fresh = self._store.get(key_fresh(e.agent_id, e.tool_id, path))
            if rec is None or not isinstance(fresh, FreshRecord):
                out.append(ds)
                continue
            if ds.score > 0.0 and fresh.calls >= self._cfg.type_min_obs:
                ds = self._backs_up(ds)
            out.append(ds)
            out += self._too_many(e, path, self._keys(values), rec, fresh)
        return out

    def _usual(self, rec: NoveltyRecord | None) -> bool:
        """``learn_per_call``: whether so many sessions bring a new value that one less their share
        asks nobody. Then one is no reason by itself. Without a fixed threshold nobody can say how
        many that takes."""
        cfg = self._cfg
        if rec is None or not cfg.learn_per_call or cfg.cal_fixed is None:
            return False
        return rec.usual(cfg.hold_min_sessions, 1.0 - ask_line(cfg))

    def _backs_up(self, ds: DetectorScore) -> DetectorScore:
        """``ds`` as a score that only counts beside another reason (``rule_block.backed_up``)."""
        top = min(ds.score, support_line(self._cfg))
        return replace(ds, score=top, evidence={**ds.evidence, "supports": "any"})

    def _lenient(self, tool: str) -> bool:
        return self._cfg.lenient_reads and declared(self._hints, tool, "read")

    def _too_many(
        self,
        e: ActionEnvelope,
        path: str,
        keys: list[str],
        rec: NoveltyRecord,
        fresh: FreshRecord,
    ) -> list[DetectorScore]:
        """The question about a read that brings more new records than any recent day."""
        today, recent = fresh.on(e.ts_unix_ms // DAY_MS)
        if len(recent) < _FRESH_MIN_DAYS:
            return []
        new = rec.count_new(keys)
        if new == 0 or today + new <= _FRESH_TIMES * max(recent):
            return []
        ev = {"asks": "records", "observed": today + new, "n_total": rec.n_total}
        return [DetectorScore(NAME, path, ask_line(self._cfg), ev)]

    def note_new(self, agent: str, tool: str, path: str, session: str, ts_unix_ms: int) -> None:
        """``learn_per_call``: note that a call of ``session`` named a new value of the path, and
        count nothing else of it."""
        rec = self._record(key_nov(agent, tool, path))
        if rec is not None:
            rec.brought(rec.used_by(session, ts_unix_ms))

    def count_unseen(
        self,
        agent: str,
        tool: str,
        path: str,
        values: tuple[Scalar, ...] = (),
        session: str = "",
        ts_unix_ms: int = 0,
    ) -> None:
        """Count one new singleton value of the path without learning the value (A2 rev. 2). Of a
        call of ``session`` that named ``values`` its new ones, by their share
        (``learn_per_call``)."""
        key = key_nov(agent, tool, path)
        rec = self._record(key)
        if rec is None:
            rec = NoveltyRecord()
            self._store.put(key, rec)
        new = 1
        if self._cfg.learn_per_call:
            rec.brought(rec.used_by(session, ts_unix_ms))
            weight = 1.0
            if keys := set(self._keys(values)):
                new = sum(not rec.is_seen(k) for k in keys)
                weight = new / len(keys)
            rec.n_uses = (rec.n_uses or rec.n_total) + weight
            rec.n_singletons += weight
        else:
            rec.n_singletons += 1
            rec.forget_sessions()
        rec.n_total += 1
        rec.n_distinct += new

    def _numbers(self, values: tuple[Scalar, ...]) -> list[str]:
        return _whole(values, self._cfg.freetext_min_len)

    def _keys(self, values: tuple[Scalar, ...]) -> list[str]:
        """``values`` as they are kept."""
        max_len = self._cfg.freetext_min_len
        return [value_key(v, max_len) for v in values if v is not None]

    def update(self, e: ActionEnvelope, types: TypeView) -> None:
        lenient = self._lenient(e.tool_id)
        for path, values in iter_fields(e):
            ft = types(path)
            numbers = lenient and ft is FieldType.NUMERIC and path in e.flat_args
            if not numbers and ft not in _TRACKED:
                continue
            if not (keys := self._numbers(values) if numbers else self._keys(values)):
                continue
            key = key_nov(e.agent_id, e.tool_id, path)
            rec = self._record(key)
            if rec is None:
                rec = NoveltyRecord()
                self._store.put(key, rec)
            names_records = numbers or (lenient and ft is FieldType.ID)
            if names_records and (new := rec.count_new(keys)):
                self._count_fresh(e, path, new)
            if self._cfg.learn_per_call:
                rec.push_call(list(dict.fromkeys(keys)), e.session_id, e.ts_unix_ms, self._cfg)
                continue
            for k in keys:
                rec.push(k, self._cfg)

    def _count_fresh(self, e: ActionEnvelope, path: str, new: int) -> None:
        key, day = key_fresh(e.agent_id, e.tool_id, path), e.ts_unix_ms // DAY_MS
        fresh = self._store.get(key)
        if not isinstance(fresh, FreshRecord):
            fresh = FreshRecord(day)
            self._store.put(key, fresh)
        fresh.add(day, new)
