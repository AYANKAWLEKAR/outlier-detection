"""A small synthetic agent for the A2 learning-boundary tests (``test_engine_hold_boundaries.py``,
``test_engine_hold_routes.py``, ``test_engine_hold_scope.py``).

One agent, three tools, sessions of three calls one minute apart, a session every five minutes
from midnight of day ``D0``: ``crm.get_customer`` (responds with one item and the customer id),
``orders.list`` (responds with 2-6 items) and ``stripe.create_refund`` (a write: an ID-typed
``customer_id`` from a pool of six, a lognormal ``amount``, ``currency``, a categorical ``reason``
out of three and a small two-sided integer ``adjust``). Every call goes through ``normalize`` and
a ``SessionTracker`` that observes it after the update, as the replay and the sandbox proxy do.
No label reaches the engine: every outcome is ``ALLOWED`` unless a test says otherwise.

The warm-up is :data:`WARM_SESSIONS` sessions (510 calls, more than ``hold_warm_n = 500``), all on
day ``D0``, so the calibrator is warm, the two earlier tools are mined prerequisites of the refund
and every reference is warm. Its first :data:`ONE_OFF` sessions use a one-off customer and reason
each: a never-seen value then scores ``1 - singletons / n`` (about 0.96, below 1), while no
warm-up call scored high on it (each was a singleton among singletons, scoring 0).

Preconditions of a fixture are checked with :func:`require`, which raises ``FixtureError`` (not
``AssertionError``), so that a strict ``xfail(raises=AssertionError)`` can never be satisfied by
a broken fixture.
"""

from __future__ import annotations

import copy
import itertools
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from functools import cache
from typing import Any, Final

import numpy as np
import pytest

from agentfw.core.config import EngineConfig
from agentfw.core.engine import ALL_DETECTORS, Engine
from agentfw.core.envelope import (
    ActionEnvelope,
    Decision,
    DetectorResult,
    JsonValue,
    Outcome,
    ResponseMeta,
)
from agentfw.core.hold import HoldEntry, HoldRecord, HoldTable, Touch, pattern_key
from agentfw.core.normalize import SessionTracker, normalize
from agentfw.core.state import key_hold
from tests.a2.candidates import CANDIDATES
from tests.factories import make_raw

AGENT: Final = "a1"
LOOKUP: Final = "crm.get_customer"
ORDERS: Final = "orders.list"
REFUND: Final = "stripe.create_refund"
CUSTOMERS: Final = tuple(f"cus_known{i:04d}" for i in range(6))
REASONS: Final = ("duplicate", "requested", "damaged")
DAY: Final = 86_400_000
MIN: Final = 60_000
D0: Final = 20_000 * DAY  # midnight UTC
WARM_SESSIONS: Final = 170  # 510 calls, the last at 14:12 on D0
ONE_OFF: Final = 17
FLAGGED: Final = frozenset({Decision.BLOCK, Decision.REQUIRE_APPROVAL})
FROZEN: Final = CANDIDATES["frozen"]  # == EngineConfig().replace(learn_flagged="hold")
HUGE: Final = 1e6  # a refund amount the warmed magnitude reference scores 1.0 (bucket 19)

_ids = itertools.count()

Snapshot = dict[str, tuple[str, dict[str, Any]]]


class FixtureError(RuntimeError):
    """A fixture precondition failed: the test setup is wrong, not the engine requirement."""


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise FixtureError(msg)


def day(n: int, minute: int = 600) -> int:
    """Timestamp of minute ``minute`` (default 10:00) of day ``D0 + n``."""
    return D0 + n * DAY + minute * MIN


def snapshot(eng: Engine) -> Snapshot:
    """Every record of the store: key -> (kind, serialised data), deep-copied."""
    return {k: (r.KIND, copy.deepcopy(r.to_dict())) for k, r in eng.store.items()}


def pick(snap: Snapshot, keep: Callable[[str, str], bool]) -> Snapshot:
    """The records whose (key, kind) satisfy ``keep``."""
    return {k: v for k, v in snap.items() if keep(k, v[0])}


def without_refused(snap: Snapshot) -> Snapshot:
    """``snap`` with velocity's refused-attempt minutes dropped (route 1 of the route table)."""
    out: Snapshot = {}
    for k, (kind, data) in snap.items():
        if kind == "vel":
            data = {f: v for f, v in data.items() if f != "refused"}
        out[k] = (kind, data)
    return out


@dataclass
class World:
    """An engine plus the harness's session tracker; ``run`` is one replay step."""

    eng: Engine
    tracker: SessionTracker = field(default_factory=SessionTracker)
    seq: dict[str, int] = field(default_factory=dict)

    @property
    def cfg(self) -> EngineConfig:
        return self.eng.cfg

    def env(
        self,
        tool: str,
        args: dict[str, JsonValue],
        session: str,
        ts: int,
        *,
        item_count: int | None = None,
        ids: tuple[str, ...] = (),
    ) -> ActionEnvelope:
        n = self.seq.get(session, 0)
        self.seq[session] = n + 1
        rm = ResponseMeta(item_count=item_count, ids=ids) if item_count is not None else None
        raw = make_raw(
            envelope_id=f"e{next(_ids):012d}",
            agent_id=AGENT,
            session_id=session,
            seq_no=n,
            ts_unix_ms=ts,
            tool_id=tool,
            args=args,
            response_meta=rm,
        )
        return normalize(raw, self.tracker)

    def run(self, e: ActionEnvelope, outcome: Outcome = Outcome.ALLOWED) -> DetectorResult:
        r = self.eng.score(e)
        self.eng.update(e, outcome)
        self.tracker.observe(e)
        return r

    def lookup(self, session: str, ts: int, customer: str = CUSTOMERS[0]) -> ActionEnvelope:
        return self.env(
            LOOKUP, {"customer_id": customer}, session, ts, item_count=1, ids=(customer,)
        )

    def orders(
        self, session: str, ts: int, customer: str = CUSTOMERS[0], items: int = 3, **kw: JsonValue
    ) -> ActionEnvelope:
        args: dict[str, JsonValue] = {"customer_id": customer, "status": "open", **kw}
        return self.env(ORDERS, args, session, ts, item_count=items)

    def refund(
        self,
        session: str,
        ts: int,
        customer: str = CUSTOMERS[0],
        amount: float = 36.6,
        *,
        reason: str = REASONS[0],
        adjust: int | float = 5,
    ) -> ActionEnvelope:
        args: dict[str, JsonValue] = {
            "customer_id": customer,
            "amount": amount,
            "currency": "usd",
            "reason": reason,
            "adjust": adjust,
        }
        return self.env(REFUND, args, session, ts)

    def prelude(self, session: str, ts: int, customer: str = CUSTOMERS[0]) -> None:
        """The two calls a refund normally follows (lookup, orders) at ``ts`` and a minute later."""
        self.run(self.lookup(session, ts, customer))
        self.run(self.orders(session, ts + MIN, customer))

    def session(
        self,
        session: str,
        ts: int,
        customer: str = CUSTOMERS[0],
        items: int = 3,
        outcome: Outcome = Outcome.ALLOWED,
        **refund_kw: Any,
    ) -> DetectorResult:
        """A full session (lookup, orders, refund as given); returns the refund's result."""
        self.run(self.lookup(session, ts, customer))
        self.run(self.orders(session, ts + MIN, customer, items))
        return self.run(self.refund(session, ts + 2 * MIN, customer, **refund_kw), outcome)

    def fork(self, cfg: EngineConfig | None = None) -> World:
        """An independent copy (store, tracker), optionally under another config. The score cache
        and the ``hold_stats`` counters are process state: they start empty."""
        eng = Engine(self.cfg if cfg is None else cfg, enabled=self.eng.enabled)
        for k, r in self.eng.store.items():
            eng.store.put(k, copy.deepcopy(r))
        return World(eng, copy.deepcopy(self.tracker), dict(self.seq))

    def learner(self) -> World:
        """A fork that learns every non-refused call (``learn_flagged="all"``): the control that
        shows what a held call would have moved."""
        return self.fork(self.cfg.replace(learn_flagged="all"))

    def stats(self) -> dict[str, int]:
        return self.eng.hold_stats()

    def key(self, e: ActionEnvelope) -> str:
        """The pattern key ``score`` gives ``e`` now (score is pure)."""
        return pattern_key(e, self.eng.score(e).per_detector, self.cfg)

    def held(self, e: ActionEnvelope, outcome: Outcome = Outcome.ALLOWED) -> bool:
        """Run ``e``; whether the engine held it (the ``held`` counter moved by one)."""
        before = self.stats()["held"]
        self.run(e, outcome)
        return self.stats()["held"] == before + 1

    def entry(self, key: str) -> HoldEntry | None:
        rec = self.eng.store.get(key_hold(AGENT))
        return rec.keys.get(key) if isinstance(rec, HoldRecord) else None

    def established(self, key: str) -> bool:
        e = self.entry(key)
        return e is not None and e.established

    def hold_table(self) -> HoldTable:
        table = self.eng._hold
        require(table is not None, "engine is not in hold mode")
        assert table is not None
        return table


def _warm_world(w: World, sessions: int, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    for i in range(sessions):
        amount = round(float(rng.lognormal(3.6, 0.35)), 2)
        adjust = int(rng.integers(2, 9))
        items = int(rng.integers(2, 7))
        once = i < ONE_OFF
        w.session(
            f"w{i:03d}",
            D0 + i * 5 * MIN,
            f"cus_once{i:05d}" if once else CUSTOMERS[i % len(CUSTOMERS)],
            items,
            amount=amount,
            reason=f"note{i:03d}" if once else REASONS[i % len(REASONS)],
            adjust=adjust,
        )


@cache
def _warm(cfg: EngineConfig, enabled: frozenset[str], sessions: int) -> World:
    w = World(Engine(cfg, enabled=enabled))
    _warm_world(w, sessions)
    return w


def warm_world(
    cfg: EngineConfig = FROZEN,
    enabled: frozenset[str] = ALL_DETECTORS,
    sessions: int = WARM_SESSIONS,
) -> World:
    """A fresh copy of the warmed world (built once per argument set, then forked)."""
    return _warm(cfg, frozenset(enabled), sessions).fork()


# -- spies ---------------------------------------------------------------------------------------


def cal_spy(eng: Engine, monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, float]]:
    """What the calibrator receives: ``("obs", fused)`` real scores, ``("cens", theta)``."""
    fed: list[tuple[str, float]] = []
    observe, censored = eng.calibrator.observe, eng.calibrator.observe_censored

    def spy_obs(agent: str, fused: float, outcome: Outcome) -> None:
        fed.append(("obs", fused))
        observe(agent, fused, outcome)

    def spy_cens(agent: str, theta: float) -> None:
        fed.append(("cens", theta))
        censored(agent, theta)

    monkeypatch.setattr(eng.calibrator, "observe", spy_obs)
    monkeypatch.setattr(eng.calibrator, "observe_censored", spy_cens)
    return fed


def touch_spy(w: World, monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, Touch]]:
    """Every recurrence-table touch: (pattern key, result)."""
    table = w.hold_table()
    seen: list[tuple[str, Touch]] = []
    touch = table.touch

    def spy(agent: str, key: str, session_id: str, ts_unix_ms: int, *, share: bool) -> Touch:
        t = touch(agent, key, session_id, ts_unix_ms, share=share)
        seen.append((key, t))
        return t

    monkeypatch.setattr(table, "touch", spy)
    return seen


# -- acceptance ----------------------------------------------------------------------------------


def accept(
    w: World,
    make: Callable[[World, str, int], ActionEnvelope],
    key: str,
    days: Iterable[int] = (2, 3, 4),
) -> None:
    """Get ``key`` established under the frozen rule (3 sessions on 3 days, share 0.10): one
    session per day, each running ``make(w, session, ts)`` (which may run a prelude itself and
    returns the call to flag). After the warm-up day a one-day gap makes the previous-day total 0,
    so a lone session qualifies its day."""
    for i, d in enumerate(days):
        e = make(w, f"acc{i}", day(d))
        require(w.key(e) == key, f"acceptance call {i} has key {w.key(e)}, not {key}")
        w.run(e)
    require(w.established(key), f"{key} not established after acceptance")


def huge_refund(w: World, session: str, ts: int) -> ActionEnvelope:
    """A full session whose refund is HUGE: key ``stripe.create_refund|magnitude|amount|19``."""
    w.prelude(session, ts)
    return w.refund(session, ts + 2 * MIN, amount=HUGE)


def bare_refund(w: World, session: str, ts: int) -> ActionEnvelope:
    """A typical refund with no lookup or orders before it: the prerequisite-skip key."""
    return w.refund(session, ts)


MAG_KEY: Final = f"{REFUND}|magnitude|amount|19"
PREREQ_KEY: Final = f"{REFUND}|sequence||prereq:{LOOKUP}"
