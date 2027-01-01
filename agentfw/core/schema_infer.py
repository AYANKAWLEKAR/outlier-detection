"""Sticky per-agent field type inference (spec §6.2).

State per ``(agent, tool, path)`` is a :class:`TypeRecord`: cumulative counts, a bounded set of
distinct values, a reservoir sample and a window of the last ``type_sticky_window``
observations.

Rules (first match wins) over counts ``n`` (cumulative for the first assignment, the window
for changes):

* bool: every value is a boolean-like: Python ``bool``, int/float ``0``/``1``, or a string that
  stripped and lowercased is one of ``true``, ``false``, ``0``, ``1``.
* numeric: >= 95% parse via ``try_number`` and are not id-like (numeric strings count).
* id: >= 90% id-like, or (``n >= 50``, distinct/n >= 0.9 and mean length <= 40).
* freetext: mean length > 40 and distinct/n > 0.9.
* categorical: otherwise.

Lifecycle: the field is ``UNKNOWN`` until ``n_total >= type_min_obs``; the first assignment uses
the cumulative counts and is *not* reported as a change. Afterwards a change requires a full
window whose rule result differs from the current type *and* that holds no residual evidence for
the old type (no numeric flag if it was numeric, no bool flag if bool, no id-like value if id).
This makes the new rule hold over the last 100 observations on their own, so a handful of odd
values never flips a type.

One exception (final-review fix I3): a ``BOOL`` field switches to ``NUMERIC`` *immediately* on the
first number outside {0, 1} (a non-bool int, or a finite float / numeric string that is not
id-like). Int/float 0 and 1 are boolish, so a count that starts as 0/1 would otherwise be typed
BOOL and stay BOOL, and magnitude/novelty would skip it. Python ``bool`` and ``"true"``/``"false"``
never trigger the switch, nor do NaN/inf.

How the detectors treat a BOOL-typed field that carries numbers (Amendment A1.3,
``EngineConfig.mag_bool_numeric``; pinned in ``tests/core/test_engine.py``): with the switch on,
magnitude learns the field's values that parse as finite numbers (its 0 / 1 ints, floats and
numeric strings; never Python bools or ``"true"`` / ``"false"``) and scores a number outside
{0, 1} by its size with ``type_violation="bool"``, so a learned BOOL -> NUMERIC switch starts
with a warm magnitude record; novelty scores that number as unseen only while magnitude has no
usable reference. Remaining limits: (1) the cold window: with fewer than ``mag_cold_n`` learned
numbers and no warm pooled prior (the first observations, or a ``True`` / ``False``-only
history) the first number outside {0, 1} is scored by novelty's fallback whatever its size.
(2) A constant history flags the next integer: after ``[1]*60`` a ``2`` scores about 1.0 through
magnitude's ``mag_eps`` floor, as for any constant numeric field, and stays so on later ones
while the first was BLOCKED, since a blocked call never retypes the field and learns nothing.
(3) A contradiction that is not above the learned range is no longer flagged: magnitude scores it
by its size with the field's direction and novelty is silent, so a negative number in an ``up``
field (a negative count in ``qty``) and a fraction between 0 and 1 in any field score about 0.01
where novelty used to score 1.0. (4) Under ``mag_bool_numeric=True`` an infinite number in a
BOOL-typed field scores 1.0 by magnitude; with the switch off it is scored by no detector
(pre-amendment behaviour).
With the switch off (pre-amendment behaviour) magnitude skips BOOL-typed fields: the first
number outside {0, 1} scores 1.0 by novelty whatever its magnitude, and after a learned
BOOL -> NUMERIC switch the field is in magnitude cold start for ``mag_cold_n`` observations
unless a pooled prior exists.

``None`` values carry no information and are skipped. Strings of ``freetext_min_len`` or more
characters are never stored: the distinct set, reservoir and window keep ``#<xxh64 hex>``
instead (their true length still feeds ``sum_len``). The reservoir RNG is stateless (splitmix64
of ``(seed, n_total)``, ``seed = xxh64(key)``, the same value as ``synth.sampler.stable_hash``),
so it needs no persisted generator state and ``type_of`` stays pure. Distinct cardinality beyond
the 1024 cap is estimated as ``len(distinct) + distinct_overflow`` (an upper bound)."""

from __future__ import annotations

import math
from collections import Counter, deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar, Self

import xxhash

from agentfw.core.config import EngineConfig
from agentfw.core.envelope import FieldType, Scalar
from agentfw.core.patterns import is_id_like, try_number
from agentfw.core.state import StateStore, key_type, register_record

__all__ = ["TypeChange", "TypeInference", "TypeRecord", "TypeView", "contradicts_bool", "truth"]

_DISTINCT_CAP = 1024
_BIGINT = "<bigint>"  # bounded stand-in for ints too large to stringify
_BOOL_STRINGS = frozenset({"true", "false", "0", "1"})
_NUMERIC_FRAC = 0.95
_ID_FRAC = 0.9
_ID_CARD_MIN_N = 50
_ID_CARD_RATIO = 0.9
_ID_CARD_MAX_MEAN_LEN = 40
_FREETEXT_MEAN_LEN = 40
_FREETEXT_RATIO = 0.9
_MASK = 0xFFFFFFFFFFFFFFFF

_NUMERIC_SUFFIXES = ("__len__", "__strlen__", "__truncated__")
_CATEGORICAL_SUFFIXES = ("__domain__", "__host__", "__prefix__")

Obs = tuple[bool, bool, bool, int, str]  # (is_numeric, is_bool, is_idlike, length, stored_str)


def _splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & _MASK
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK
    return x ^ (x >> 31)


@register_record
@dataclass(slots=True)
class TypeRecord:
    KIND: ClassVar[str] = "type"
    seed: int = 0
    n_numeric: int = 0
    n_bool: int = 0
    n_idlike: int = 0
    n_total: int = 0
    sum_len: int = 0
    distinct: set[str] = field(default_factory=set)
    distinct_overflow: int = 0
    reservoir: list[str] = field(default_factory=list)
    window: deque[Obs] = field(default_factory=lambda: deque(maxlen=100))
    type: FieldType = FieldType.UNKNOWN
    confidence: float = 0.0
    changes: int = 0
    reservoir_size: int = 64
    # Derived from ``window`` (Task 3.2, speed only): the sums of its first four components and
    # the multiplicity of its fifth, kept equal to a recount by ``_push``. Never serialized;
    # rebuilt from ``window`` on construction (``from_dict`` included).
    w_num: int = field(init=False, compare=False, repr=False)
    w_bool: int = field(init=False, compare=False, repr=False)
    w_id: int = field(init=False, compare=False, repr=False)
    w_len: int = field(init=False, compare=False, repr=False)
    w_stored: Counter[str] = field(init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        self.rebuild_window_counters()

    def rebuild_window_counters(self) -> None:
        """Recount the derived window counters from ``window``."""
        w = self.window
        self.w_num = sum(o[0] for o in w)
        self.w_bool = sum(o[1] for o in w)
        self.w_id = sum(o[2] for o in w)
        self.w_len = sum(o[3] for o in w)
        self.w_stored = Counter(o[4] for o in w)

    def to_dict(self) -> dict[str, object]:
        return {
            "seed": self.seed,
            "n_numeric": self.n_numeric,
            "n_bool": self.n_bool,
            "n_idlike": self.n_idlike,
            "n_total": self.n_total,
            "sum_len": self.sum_len,
            "distinct": sorted(self.distinct),
            "distinct_overflow": self.distinct_overflow,
            "reservoir": list(self.reservoir),
            "window": [list(o) for o in self.window],
            "window_max": self.window.maxlen,
            "type": self.type.value,
            "confidence": self.confidence,
            "changes": self.changes,
            "reservoir_size": self.reservoir_size,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Self:
        return cls(
            seed=d["seed"],
            n_numeric=d["n_numeric"],
            n_bool=d["n_bool"],
            n_idlike=d["n_idlike"],
            n_total=d["n_total"],
            sum_len=d["sum_len"],
            distinct=set(d["distinct"]),
            distinct_overflow=d["distinct_overflow"],
            reservoir=list(d["reservoir"]),
            window=deque((tuple(o) for o in d["window"]), maxlen=d["window_max"]),
            type=FieldType(d["type"]),
            confidence=d["confidence"],
            changes=d["changes"],
            reservoir_size=d["reservoir_size"],
        )


@dataclass(slots=True)
class TypeChange:
    key: str
    old: FieldType
    new: FieldType
    n_total: int


def _is_boolish(v: Scalar) -> bool:
    if isinstance(v, bool):
        return True
    if isinstance(v, int | float):
        return v == 0 or v == 1
    return isinstance(v, str) and v.strip().lower() in _BOOL_STRINGS


def truth(v: Scalar) -> bool | None:
    """A boolean-like value as true or false; ``None`` for any other."""
    if not _is_boolish(v):
        return None
    return v.strip().lower() in ("true", "1") if isinstance(v, str) else bool(v)


def _is_num(v: Scalar) -> bool:
    """The inference's numeric flag: parses as a number and is not id-like."""
    return try_number(v) is not None and not (isinstance(v, str) and is_id_like(v))


def contradicts_bool(v: Scalar) -> bool:
    """A number outside {0, 1}: evidence that a field typed BOOL is really a count (I3). In a
    BOOL-typed field magnitude scores such a value by its size (A1.3, ``mag_bool_numeric``) and
    novelty scores it as unseen (FR2 N1) when magnitude has no reference or the switch is off."""
    return _contradicts_bool(v, _is_num(v))


def _contradicts_bool(v: Scalar, num: bool) -> bool:
    if isinstance(v, bool) or not num:
        return False
    if isinstance(v, int):  # exact, also for ints too large for a float
        return v not in (0, 1)
    x = try_number(v)
    return x is not None and math.isfinite(x) and x not in (0.0, 1.0)


def _speaker(given: Sequence[Scalar]) -> Sequence[Scalar]:
    """The one value that says for a list of what kind it is (``learn_per_call``): its first, or the
    first number that is no switch where that one reads like a switch, as in ``[1, 40]``."""
    if len(given) > 1 and _is_boolish(given[0]):
        return [next(filter(contradicts_bool, given), given[0])]
    return given[:1]


def _render(v: Scalar) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, str):
        return v
    try:
        return repr(v)
    except ValueError:  # int beyond the interpreter's 4300-digit str limit
        return _BIGINT


def _classify(
    n: int, n_num: int, n_bool: int, n_id: int, sum_len: int, n_distinct: int
) -> tuple[FieldType, float]:
    """Apply the §6.2 rules to counts; returns ``(type, confidence)``."""
    if n_bool == n:
        return FieldType.BOOL, 1.0
    if n_num >= _NUMERIC_FRAC * n:
        return FieldType.NUMERIC, n_num / n
    ratio = min(1.0, n_distinct / n)
    mean_len = sum_len / n
    if n_id >= _ID_FRAC * n:
        return FieldType.ID, n_id / n
    if n >= _ID_CARD_MIN_N and ratio >= _ID_CARD_RATIO and mean_len <= _ID_CARD_MAX_MEAN_LEN:
        return FieldType.ID, ratio
    if mean_len > _FREETEXT_MEAN_LEN and ratio > _FREETEXT_RATIO:
        return FieldType.FREETEXT, ratio
    return FieldType.CATEGORICAL, 1.0 - ratio


class TypeInference:
    def __init__(self, store: StateStore, cfg: EngineConfig) -> None:
        self._store = store
        self._cfg = cfg

    def _get(self, key: str) -> TypeRecord | None:
        rec = self._store.get(key)
        return rec if isinstance(rec, TypeRecord) else None

    def record(self, agent: str, tool: str, path: str) -> TypeRecord | None:
        return self._get(key_type(agent, tool, path))

    def type_of(self, agent: str, tool: str, path: str) -> FieldType:
        """Current type; pure (reads only, never creates or mutates state)."""
        rec = self._get(key_type(agent, tool, path))
        return FieldType.UNKNOWN if rec is None else rec.type

    def observe(
        self, agent: str, tool: str, path: str, values: tuple[Scalar, ...]
    ) -> TypeChange | None:
        """Record observations; returns the last real type change (first assignment is not one)."""
        key = key_type(agent, tool, path)
        rec = self._get(key)
        change: TypeChange | None = None
        given = [v for v in values if v is not None]
        for v in _speaker(given) if self._cfg.learn_per_call else given:
            if rec is None:
                rec = TypeRecord(
                    seed=xxhash.xxh64_intdigest(key.encode("utf-8", "surrogatepass")),
                    window=deque(maxlen=self._cfg.type_sticky_window),
                    reservoir_size=self._cfg.reservoir_size,
                )
                self._store.put(key, rec)
            ch = self._push(key, rec, v)
            if ch is not None:
                change = ch
        return change

    def _push(self, key: str, rec: TypeRecord, v: Scalar) -> TypeChange | None:
        s = _render(v)
        length = len(s)
        idlike = isinstance(v, str) and is_id_like(v)
        num = try_number(v) is not None and not idlike
        boolish = _is_boolish(v)
        stored = (
            s if length < self._cfg.freetext_min_len else f"#{xxhash.xxh64_hexdigest(s.encode())}"
        )

        rec.n_total += 1
        rec.n_numeric += num
        rec.n_bool += boolish
        rec.n_idlike += idlike
        rec.sum_len += length
        if stored in rec.distinct:
            pass
        elif len(rec.distinct) < _DISTINCT_CAP:
            rec.distinct.add(stored)
        else:
            rec.distinct_overflow += 1
        if len(rec.reservoir) < rec.reservoir_size:
            rec.reservoir.append(stored)
        else:
            j = _splitmix64(rec.seed ^ (rec.n_total * 0x9E3779B97F4A7C15 & _MASK)) % rec.n_total
            if j < rec.reservoir_size:
                rec.reservoir[j] = stored
        w = rec.window
        if w.maxlen != 0:  # deque(maxlen=0) keeps nothing: the append was a no-op before 3.2
            if w.maxlen is not None and len(w) == w.maxlen:  # the append evicts w[0]
                o_num, o_bool, o_id, o_len, o_stored = w[0]
                rec.w_num -= o_num
                rec.w_bool -= o_bool
                rec.w_id -= o_id
                rec.w_len -= o_len
                left = rec.w_stored[o_stored] - 1
                if left:
                    rec.w_stored[o_stored] = left
                else:
                    del rec.w_stored[o_stored]
            w.append((num, boolish, idlike, length, stored))
            rec.w_num += num
            rec.w_bool += boolish
            rec.w_id += idlike
            rec.w_len += length
            rec.w_stored[stored] += 1

        if rec.type is FieldType.BOOL and _contradicts_bool(v, num):
            rec.type, rec.confidence = FieldType.NUMERIC, rec.n_numeric / rec.n_total
            rec.changes += 1
            return TypeChange(
                key=key, old=FieldType.BOOL, new=FieldType.NUMERIC, n_total=rec.n_total
            )
        if rec.type is FieldType.UNKNOWN:
            if rec.n_total >= self._cfg.type_min_obs:
                n_distinct = min(rec.n_total, len(rec.distinct) + rec.distinct_overflow)
                rec.type, rec.confidence = _classify(
                    rec.n_total, rec.n_numeric, rec.n_bool, rec.n_idlike, rec.sum_len, n_distinct
                )
            return None
        return self._maybe_change(key, rec)

    def _maybe_change(self, key: str, rec: TypeRecord) -> TypeChange | None:
        w = rec.window
        if w.maxlen is None or len(w) < w.maxlen:
            return None
        n = len(w)
        n_num, n_bool, n_id = rec.w_num, rec.w_bool, rec.w_id  # = sums over the window
        new, conf = _classify(n, n_num, n_bool, n_id, rec.w_len, len(rec.w_stored))
        old = rec.type
        if new is old:
            rec.confidence = conf
            return None
        residual = {FieldType.NUMERIC: n_num, FieldType.BOOL: n_bool, FieldType.ID: n_id}.get(
            old, 0
        )
        if residual > 0:
            return None
        rec.type, rec.confidence = new, conf
        rec.changes += 1
        return TypeChange(key=key, old=old, new=new, n_total=rec.n_total)


class TypeView:
    """Callable ``path -> FieldType`` bound to one ``(agent, tool)``.

    Derived paths are typed by construction: ``__len__``/``__strlen__``/``__truncated__`` are
    numeric; ``__domain__``/``__host__``/``__prefix__`` are categorical.
    """

    def __init__(self, inference: TypeInference, agent: str, tool: str) -> None:
        self._inference = inference
        self._agent = agent
        self._tool = tool

    def __call__(self, path: str) -> FieldType:
        last = path.rsplit(".", 1)[-1]
        if last in _NUMERIC_SUFFIXES:
            return FieldType.NUMERIC
        if last in _CATEGORICAL_SUFFIXES:
            return FieldType.CATEGORICAL
        return self._inference.type_of(self._agent, self._tool, path)
