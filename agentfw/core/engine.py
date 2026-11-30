"""The engine (spec §6): every sub-detector composed behind the harness ``Detector`` protocol.

``score(e)`` (pure): look up the type of every flat and derived path once (``TypeView`` as of
*before* this envelope), run the enabled sub-detectors, fuse (§6.7), and read the agent's
calibrated threshold and decision band (§6.8). The result carries ``field_types`` for every
path. The engine remembers ``(envelope_id, fused, threshold, flagged, key, count_path)`` of the
last score (``flagged``: decision ``BLOCK`` or ``REQUIRE_APPROVAL``; ``key``: the A2 pattern key and
``count_path``: the novelty path revision 2 would count, or ``None``, both computed only with
``learn_flagged="hold"`` for a flagged call); that cache is not detector state (it is not in the
store and never counted by ``state_bytes``).

``update(e, outcome)``: nothing moves unless the outcome is ``ALLOWED`` / ``APPROVED`` (a blocked
or denied action never moves a baseline; two exceptions (Task 1.15): with the opt-in
``cal_censor="winsorize"`` a ``BLOCKED`` call the engine itself would block (fused >= threshold)
adds that threshold to the calibrator, and with ``vel_count_attempts`` (default on by user
decision, decision 008; off = spec) a refused call counts in velocity's current window -- neither
moves a baseline distribution).

Amendment A2 (opt-in ``learn_flagged="hold"``; default ``"all"`` = the rule below unchanged;
the other ``hold_*`` values are the frozen revision-2 fallback point, e.g. ``hold_min_days=3`` and
``hold_min_share=0.10``, see ``EngineConfig``): an
``ALLOWED`` call that ``score()`` just flagged (its cache entry, so never an unscored call: one
that a fresh score flags is learned as below and counted in
``hold_stats()["learned_unscored"]``), once
the agent's calibrator is warm (``n_scored >= hold_warm_n``, read before anything moves), touches
the agent's recurrence table (``agentfw.core.hold``) under its pattern key. While that key is not
established the call is **held**: only velocity's refused window counts it (``observe_refused``)
and, with ``hold_cal="theta"`` (the default; ``"skip"`` is opt-in), the calibrator gets the
threshold once per (session, key); no detector, prior, type or real-score calibrator sample moves.
Once the key is established the call is learned as below, except that the calibrator takes its
fused score only on the first touch of the (session, key). ``APPROVED`` calls, unflagged calls
and cold agents are learned as below. Under ``"hold"`` every call, whatever its outcome, flag or
cache entry, is first counted in the agent's daily session counter
(``HoldTable.observe_session``; a no-op with ``hold_min_share=0``).

Revision 2 (``hold_nov_count``, default ``"id"``; ``"off"`` is opt-in and nothing below happens): a
held call whose top hit (``hold.top_hit``, the hit its pattern key is built from) is a novelty hit
that is not a BOOL type violation, on a path typed ``ID`` (``"id"``) or ``ID`` / ``CATEGORICAL``
(``"all"``), and whose key had no entry in the hold table before this touch, is counted as a new
singleton of that path's novelty record (``NoveltyDetector.count_unseen``: ``n_total``,
``n_singletons`` and ``n_distinct`` + 1; the value stays unseen and the call stays held). Without
it, holding exactly the first sightings freezes the field's new-value rate and every new id scores
about 1 for ever. Stated approximations: (1) a held value that is seen again is not un-singled; (2)
a key that later establishes is counted once more when its value is first learned; (3) a key evicted
from the hold table and seen again is counted again.

Revision 3 (``hold_cal_est``, default ``"once"``: the rule above; revision 3 was investigated and
not retained): the opt-in ``"all"`` feeds the calibrator the fused score of every call of an
established key, as an unflagged allowed call does.

A call that is learned (outcome ``ALLOWED`` or ``APPROVED``, and not held under Amendment A2:
the "as below" of the paragraphs above), in order:

1. the fused score and threshold that decided ``e``: the cached ones when they are ``e``'s, else
   a fresh pure score (and the current threshold) computed *before* anything below mutates state;
2. sub-detector updates (with the same pre-envelope types as ``score``);
3. pooled priors (§6.10): every finite value of a NUMERIC-typed path (never a BOOL-typed one,
   whatever ``mag_bool_numeric`` says: spec A1.3) as ``signed_log1p(x)`` (and the previous
   response's ``item_count`` under magnitude's ``__resp__.item_count``, unless
   ``mag_resp_signal`` is off) when magnitude is enabled;
   every CATEGORICAL / ID value (derived ``__domain__`` / ``__host__`` / ``__prefix__`` included)
   under novelty's key ``value_key(v)`` when novelty is enabled. ``PooledPriors`` applies
   ``priors_mode``;
4. the calibrator, with the fused score from step 1 -- unless ``cal_censor`` says otherwise for a
   call the engine itself blocked (fused >= threshold): ``"drop"`` skips it, ``"winsorize"``
   feeds the threshold instead, both only once the agent's calibrator holds
   ``cal_censor_min_n`` scores (Task 1.15, ``docs/decisions/008-tier1-gate.md``);
5. type inference, last, over the flat paths (derived paths are typed by construction).

Freetext never reaches state: the normalizer already replaced strings of ``freetext_min_len``+
characters by a derived ``__strlen__`` length.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from time import perf_counter_ns
from types import MappingProxyType

from agentfw.core.calibration import Calibrator
from agentfw.core.config import (
    CAL_CENSOR_MODES,
    HOLD_CAL_EST_MODES,
    HOLD_CAL_MODES,
    HOLD_NOV_COUNT_MODES,
    LEARN_FLAGGED_MODES,
    EngineConfig,
)
from agentfw.core.detectors.base import SubDetector, signed_log1p, value_key
from agentfw.core.detectors.magnitude import RESP_FIELD, MagnitudeDetector
from agentfw.core.detectors.novelty import NoveltyDetector
from agentfw.core.detectors.sequence import SequenceDetector
from agentfw.core.detectors.velocity import VelocityDetector
from agentfw.core.envelope import (
    ActionEnvelope,
    Decision,
    DetectorResult,
    DetectorScore,
    FieldType,
    Outcome,
)
from agentfw.core.fusion import FusionResult, fuse
from agentfw.core.hints import ToolHint
from agentfw.core.hold import HoldTable, pattern_key, top_hit
from agentfw.core.patterns import try_number
from agentfw.core.priors import PooledPriors
from agentfw.core.schema_infer import TypeInference, TypeView
from agentfw.core.state import DictStore, StateStore

__all__ = ["ALL_DETECTORS", "DETECTOR_ORDER", "Engine"]

DETECTOR_ORDER = ("magnitude", "novelty", "velocity", "sequence")
ALL_DETECTORS = frozenset(DETECTOR_ORDER)

_LEARN = frozenset({Outcome.ALLOWED, Outcome.APPROVED})
_FLAGGED = frozenset({Decision.BLOCK, Decision.REQUIRE_APPROVAL})  # as the replay's review loop
_HOLD_STATS = (
    "held",
    "learned_established",
    "learned_cold",
    "learned_unscored",
    "cal_skipped_repeat",
    "nov_counted",
)
_NOV_COUNT_TYPES: Mapping[str, frozenset[FieldType]] = MappingProxyType(
    {
        "off": frozenset(),
        "id": frozenset({FieldType.ID}),
        "all": frozenset({FieldType.ID, FieldType.CATEGORICAL}),
    }
)
_CATEGORICAL = frozenset({FieldType.CATEGORICAL, FieldType.ID})
_NO_HINTS: Mapping[str, ToolHint] = MappingProxyType({})


def _finite_y(v: object) -> float | None:
    """``signed_log1p(x)`` of a finite numeric value, else ``None`` (NaN/±inf/non-numbers)."""
    x = try_number(v)
    return signed_log1p(x) if x is not None and math.isfinite(x) else None


class _CallTypes(TypeView):
    """A ``TypeView`` pinned to the types looked up once for one call (other paths fall through)."""

    def __init__(
        self, inference: TypeInference, agent: str, tool: str, types: dict[str, FieldType]
    ) -> None:
        super().__init__(inference, agent, tool)
        self.types = types

    def __call__(self, path: str) -> FieldType:
        t = self.types.get(path)
        return t if t is not None else TypeView.__call__(self, path)


class Engine:
    def __init__(
        self,
        cfg: EngineConfig = EngineConfig(),  # noqa: B008 - frozen dataclass, safe as a default
        store: StateStore | None = None,
        enabled: frozenset[str] = ALL_DETECTORS,
        hints: Mapping[str, ToolHint] = _NO_HINTS,
    ) -> None:
        unknown = set(enabled) - ALL_DETECTORS
        if unknown:
            raise ValueError(f"unknown detectors {sorted(unknown)}; known: {DETECTOR_ORDER}")
        if cfg.cal_censor not in CAL_CENSOR_MODES:
            raise ValueError(f"unknown cal_censor {cfg.cal_censor!r}; known: {CAL_CENSOR_MODES}")
        if cfg.learn_flagged not in LEARN_FLAGGED_MODES:
            raise ValueError(
                f"unknown learn_flagged {cfg.learn_flagged!r}; known: {LEARN_FLAGGED_MODES}"
            )
        if cfg.hold_cal not in HOLD_CAL_MODES:
            raise ValueError(f"unknown hold_cal {cfg.hold_cal!r}; known: {HOLD_CAL_MODES}")
        if cfg.hold_nov_count not in HOLD_NOV_COUNT_MODES:
            raise ValueError(
                f"unknown hold_nov_count {cfg.hold_nov_count!r}; known: {HOLD_NOV_COUNT_MODES}"
            )
        if cfg.hold_cal_est not in HOLD_CAL_EST_MODES:
            raise ValueError(
                f"unknown hold_cal_est {cfg.hold_cal_est!r}; known: {HOLD_CAL_EST_MODES}"
            )
        if cfg.hold_min_sessions < 2:
            raise ValueError(f"hold_min_sessions must be >= 2, got {cfg.hold_min_sessions}")
        if cfg.hold_min_days < 1:
            raise ValueError(f"hold_min_days must be >= 1, got {cfg.hold_min_days}")
        if cfg.hold_max_keys < 1:
            raise ValueError(f"hold_max_keys must be >= 1, got {cfg.hold_max_keys}")
        if cfg.hold_warm_n < 0:
            raise ValueError(f"hold_warm_n must be >= 0, got {cfg.hold_warm_n}")
        if not 0.0 <= cfg.hold_min_share <= 1.0:  # NaN fails too
            raise ValueError(f"hold_min_share must be in [0, 1], got {cfg.hold_min_share}")
        if cfg.learn_flagged == "hold" and cfg.cal_censor != "none":
            raise ValueError(
                "learn_flagged='hold' needs cal_censor='none' (one censoring at a time)"
            )
        self.cfg = cfg
        self.store: StateStore = DictStore() if store is None else store
        self.enabled = frozenset(enabled)
        self.hints = hints
        self.inference = TypeInference(self.store, cfg)
        self.priors = PooledPriors(self.store, cfg)
        self.calibrator = Calibrator(self.store, cfg)
        self._feed_numeric_priors = "magnitude" in self.enabled and cfg.priors_mode != "off"
        self._feed_categorical_priors = "novelty" in self.enabled and cfg.priors_mode != "off"
        magnitude = MagnitudeDetector(self.store, cfg, self.priors, hints)
        # spec A1.3: novelty leaves a BOOL-contradicting number to magnitude wherever magnitude
        # has a reference for the field -- only when magnitude runs and the switch is on.
        numeric_ref = (
            magnitude.has_ref if "magnitude" in self.enabled and cfg.mag_bool_numeric else None
        )
        built: dict[str, SubDetector] = {
            "magnitude": magnitude,
            "novelty": NoveltyDetector(self.store, cfg, self.priors, numeric_ref),
            "velocity": VelocityDetector(self.store, cfg, hints),
            "sequence": SequenceDetector(self.store, cfg, hints),
        }
        self._detectors = tuple(built[n] for n in DETECTOR_ORDER if n in self.enabled)
        vel = built["velocity"]
        self._velocity = (
            vel if isinstance(vel, VelocityDetector) and "velocity" in self.enabled else None
        )
        nov = built["novelty"]
        self._novelty = (
            nov if isinstance(nov, NoveltyDetector) and "novelty" in self.enabled else None
        )
        self._hold = HoldTable(self.store, cfg) if cfg.learn_flagged == "hold" else None
        self._nov_count_types = _NOV_COUNT_TYPES[cfg.hold_nov_count]
        # (envelope_id, fused, threshold, flagged, pattern key or None, path to count or None)
        self._cache: tuple[str, float, float, bool, str | None, str | None] | None = None
        self._hold_stats = dict.fromkeys(_HOLD_STATS, 0)  # process counters, not store state

    # -- Detector protocol ---------------------------------------------------------------------

    def reset(self) -> None:
        self.store.clear()
        self._cache = None
        self._hold_stats = dict.fromkeys(_HOLD_STATS, 0)

    def hold_stats(self) -> dict[str, int]:
        """A2 counters since construction or ``reset()``: ``held`` (not learned),
        ``learned_established`` / ``learned_cold`` (flagged ``ALLOWED`` calls learned because their
        key is established / the calibrator was not warm yet), ``learned_unscored`` (``ALLOWED``
        calls learned in full because ``update`` found no score of their own, and which a fresh
        score at that moment flags: no hold decision was made for them, whatever it would have
        been), ``cal_skipped_repeat`` (an
        established call, under ``hold_cal_est="once"``, whose calibrator sample was skipped as a
        repeat of its (session, key))
        and ``nov_counted`` (held calls counted in a novelty record, revision 2)."""
        return dict(self._hold_stats)

    def score(self, e: ActionEnvelope) -> DetectorResult:
        t0 = perf_counter_ns()
        view = self._view(e)
        per, fr = self._fuse(e, view)
        agent = e.agent_id
        theta = self.calibrator.threshold(agent)
        decision = self.calibrator.decide(agent, fr.fused)
        flagged = decision in _FLAGGED  # NaN fused decides ALLOW: never flagged
        key: str | None = None
        count_path: str | None = None
        if flagged and self._hold is not None:
            key = pattern_key(e, per, self.cfg)
            count_path = self._nov_count_path(per, view)
        self._cache = (e.envelope_id, fr.fused, theta, flagged, key, count_path)
        return DetectorResult(
            fused_score=fr.fused,
            per_detector=per,
            reasons=fr.reasons,
            latency_us=(perf_counter_ns() - t0) / 1000.0,
            threshold=theta,
            decision=decision,
            field_types=view.types,
        )

    def update(self, e: ActionEnvelope, outcome: Outcome) -> None:
        cached = self._cache
        fused: float | None = None
        theta = math.nan
        key: str | None = None
        count_path: str | None = None
        if cached is not None and cached[0] == e.envelope_id:
            self._cache = None
            # key and count_path are set only for a flagged call under "hold"
            _, fused, theta, _, key, count_path = cached
        # False: an established key's repeat in its session skips the calibrator (under
        # hold_cal_est="once")
        cal_once = True
        if self._hold is not None:  # every call, any outcome: the agent's daily session count
            self._hold.observe_session(e.agent_id, e.session_id, e.ts_unix_ms)
        if key is not None and outcome is Outcome.ALLOWED and self._hold is not None:
            agent, stats = e.agent_id, self._hold_stats
            if self.calibrator.n_scored(agent) < self.cfg.hold_warm_n:
                stats["learned_cold"] += 1
            else:
                t = self._hold.touch(agent, key, e.session_id, e.ts_unix_ms)
                if not t.established:  # held: counted as an attempt, learned nowhere else
                    stats["held"] += 1
                    if t.new and count_path is not None and self._novelty is not None:
                        self._novelty.count_unseen(agent, e.tool_id, count_path)
                        stats["nov_counted"] += 1
                    if self._velocity is not None:
                        self._velocity.observe_refused(e)
                    if self.cfg.hold_cal == "theta" and t.first_in_session:
                        self.calibrator.observe_censored(agent, theta)
                    return
                stats["learned_established"] += 1
                cal_once = t.first_in_session or self.cfg.hold_cal_est == "all"
        censor = self.cfg.cal_censor
        if censor != "none" and self.calibrator.n_scored(e.agent_id) < self.cfg.cal_censor_min_n:
            censor = "none"  # still in shadow: learn like the spec
        if outcome not in _LEARN:
            if self._velocity is not None:
                self._velocity.observe_refused(e)  # no-op unless vel_count_attempts
            if outcome is Outcome.BLOCKED and censor == "winsorize":
                if fused is None:  # pure score and current threshold, nothing has moved yet
                    fused = self._fuse(e, self._view(e))[1].fused
                    theta = self.calibrator.threshold(e.agent_id)
                if fused >= theta:  # only the engine's own blocks are tail mass
                    self.calibrator.observe_censored(e.agent_id, theta)
            return
        view = self._view(e)
        if fused is None:
            fused = self._fuse(e, view)[1].fused  # pure: before any state below moves
            theta = self.calibrator.threshold(e.agent_id)
            if (
                self._hold is not None
                and outcome is Outcome.ALLOWED
                and self.calibrator.decide(e.agent_id, fused) in _FLAGGED
            ):  # flagged now, but never offered to the hold table: counted, learned as today
                self._hold_stats["learned_unscored"] += 1
        for d in self._detectors:
            d.update(e, view)
        self._observe_priors(e, view)
        if not cal_once:
            self._hold_stats["cal_skipped_repeat"] += 1
        elif censor == "none" or fused < theta:
            self.calibrator.observe(e.agent_id, fused, outcome)
        elif censor == "winsorize":
            self.calibrator.observe(e.agent_id, theta, outcome)
        agent, tool = e.agent_id, e.tool_id
        for path, values in e.flat_args.items():
            self.inference.observe(agent, tool, path, values)

    def state_bytes(self) -> int:
        return self.store.nbytes()

    # -- internals ------------------------------------------------------------------------------

    def _nov_count_path(self, per: tuple[DetectorScore, ...], view: _CallTypes) -> str | None:
        """The path revision 2 counts if the call is held under a new key, else ``None``."""
        if not self._nov_count_types:
            return None
        top = top_hit(per)
        if (
            top is None
            or top.detector != "novelty"
            or top.field is None
            or "type_violation" in top.evidence
        ):
            return None
        return top.field if view.types.get(top.field) in self._nov_count_types else None

    def _view(self, e: ActionEnvelope) -> _CallTypes:
        base = TypeView(self.inference, e.agent_id, e.tool_id)
        types = {path: base(path) for path in e.flat_args}
        for path in e.derived:
            types[path] = base(path)
        return _CallTypes(self.inference, e.agent_id, e.tool_id, types)

    def _fuse(
        self, e: ActionEnvelope, view: TypeView
    ) -> tuple[tuple[DetectorScore, ...], FusionResult]:
        per: list[DetectorScore] = []
        for d in self._detectors:
            per.extend(d.score(e, view))
        return tuple(per), fuse(per, self.cfg)

    def _observe_priors(self, e: ActionEnvelope, view: _CallTypes) -> None:
        num, cat = self._feed_numeric_priors, self._feed_categorical_priors
        if not (num or cat):
            return
        priors, tool, max_len = self.priors, e.tool_id, self.cfg.freetext_min_len
        for src in (e.flat_args, e.derived):
            for path, values in src.items():
                ft = view.types[path]
                if num and ft is FieldType.NUMERIC:
                    for v in values:
                        if (y := _finite_y(v)) is not None:
                            priors.observe_numeric(tool, path, y)
                elif cat and ft in _CATEGORICAL:
                    for v in values:
                        if v is not None:
                            priors.observe_categorical(tool, path, value_key(v, max_len))
        prev = e.prev_response  # magnitude learns the same value under the same field
        if not (num and self.cfg.mag_resp_signal) or prev is None:
            return
        if (y := _finite_y(prev.item_count)) is not None:
            priors.observe_numeric(prev.tool_id, RESP_FIELD, y)
