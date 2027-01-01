"""The engine (spec §6): every sub-detector composed behind the harness ``Detector`` protocol.

``score(e)`` (pure): look up the type of every flat and derived path once (``TypeView`` as of
*before* this envelope), run the enabled sub-detectors, fuse (§6.7), read the agent's calibrated
threshold and decide (``core.trajectory.decide``: the §6.8 band, then the trajectory stages; with
every switch off exactly ``Calibrator.decide``). The result carries ``field_types`` for every
path. The engine remembers the fused score, threshold, trajectory and scores of the last score
(keyed by ``envelope_id``) and, only with ``learn_flagged="hold"`` for a flagged call (decision
``BLOCK`` or ``REQUIRE_APPROVAL``), its patterns (``_Pattern``: the A2 key, and the novelty path
revision 2 would count); that cache is not detector state (it is not in the store and never counted
by ``state_bytes``).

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
the agent's calibrator is warm (``n_scored >= hold_warm_n``, read before anything moves; earlier
with ``hold_from_start``, below), touches
the agent's recurrence table (``agentfw.core.hold``) under its pattern key. While that key is not
established the call is **held**: only velocity's refused window counts it (``observe_refused``)
and, with ``hold_cal="theta"`` (the default; ``"skip"`` is opt-in), the calibrator gets the
threshold once per (session, key); no detector, prior, type or real-score calibrator sample moves.
Once the key is established the call is learned as below (never one that breaks a rule under
``strict_rules``, below), except that the calibrator takes its
fused score only on the first touch of the (session, key). ``APPROVED`` calls, unflagged calls
and cold agents are learned as below. Under ``"hold"`` every call, whatever its outcome, flag or
cache entry, is counted in the agent's daily session counter before the hold rule looks at it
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

Warm-up ceiling (``cal_warm_ceiling``, default ``None``: off; only with ``"hold"``; not part of
Amendment A2): while the agent's calibrator holds fewer than ``hold_warm_n`` samples, an ``ALLOWED``
call gives it ``min(fused, ceiling)`` in place of the fused score, whether or not the call was
scored before ``update``. The detectors learn the call as below. ``Engine.warm_capped`` counts the
lowered samples. From ``hold_warm_n`` on the rules above apply unchanged, so a flagged call without
a score of its own is learned in full again (decision 011, open failure 13).

The settings of the two opt-in profiles (``config.PROFILES``; spec A5, decision 020), all off by
default. The first five need ``"hold"``:

- ``hold_from_start`` (needs ``cal_fixed`` too): the hold rule applies from an agent's first call.
  Before ``hold_warm_n`` samples it leaves out a call that nothing but new values flags, which is
  learned in full (``_learns_flagged``).
- ``hold_each_reason``: a held call waits until the pattern of every hit that alone would get it
  flagged is established, not of the top hit only (``_patterns``). A call that breaks a rule
  (``strict_rules``) still brings the table its top pattern only.
- ``ask_first_time``: a person is asked about a tool or an argument that the agent uses for the
  first time, a rare kind of text and a switch turned the other way
  (``core.detectors.first_time``), and with ``strict_rules`` about a write that names nothing looked
  up. Never a block for that alone.
- ``ask_while_learning``: while a tool is new to the agent, a person is asked from a lower line on.
  Such a call gets no pattern key, so what runs is learned.
- ``strict_rules``: an ``ALLOWED`` call that breaks a proven read or lookup rule is never learned,
  however often its pattern recurs (``_hold_break``); an approval teaches. A refused call leaves
  the session as it was here too.
- ``cal_fixed``: θ is that number for every agent from the first call. The calibrator still counts
  its samples, because ``hold_warm_n`` is a number of samples.
- ``forget_refused``: a refused call leaves the session as it was, and what failed makes no id
  known (``_judged``).
- ``seq_prereq_acyclic``: a step is required only where sessions show that it comes first, so two
  tools cannot require each other, and a session's first use of a tool goes by how the sessions
  before it began (``SequenceDetector._required``).
- ``lenient_reads``: a tool declared a read is stopped neither for its place in the order nor for a
  record it never read before, up to a number a day (``core.detectors.novelty``).
- ``learn_per_call``: one call is one example, however long a list it carries. How usual something
  is (a new value, a look-up, a read before a write, a new name, a text) goes by how many sessions
  have it, and one that goes on for days counts once a day (``core.by_session``). A step that a
  session takes again in the same place says nothing new about the order. Amounts, types, rates and
  sums still count every call.
- ``strict`` alone: ``seq_read_index`` and ``rule_block`` (A4), without which the read rule and the
  block for a clear break do not exist.

``accept_order`` ends an order check for one agent, tool and name at a person's word, and
``withdraw_order`` starts it again. Both work in every configuration and move nothing learned.

``"hold"`` and the trajectory features (``docs/decisions/014-hold-with-trajectory.md``). Hold
mode runs with three trajectory switches (``_HOLD_LIFTED``): ``br_mode="score"``, ``escalate``
with no judge, and ``sessions`` in shadow (``session_enforce`` off). None of them changes a
score, a threshold or a decision, so under ``"hold"`` the decision is still the §6.8 band on the
agent's own threshold and "flagged" means what it means with every switch off. Everything else
is refused at start-up, each refused item named in the error: ``br_mode="modulate"``, ``gate``,
``session_enforce``, ``authority`` and ``provisional`` (each can change a call's decision, and
what hold does with such a call is not built), ``flow_ledger`` and ``seq_age_discount`` (they
move scores, so hold with one of them is a different scoring candidate), and an injected judge,
whether passed to the constructor or assigned to ``Engine.judge`` later (``None`` is always
accepted). A configuration with one lifted and one refused switch is refused. The ``vital`` detector
runs with it (T-30): it is reported only, and no call is held for what it says.
With ``sessions`` on, a held call is recorded in its session's flag
window, call count, verdict and fused mass like every executed call: the session book records
the call before the hold branch returns. Nothing flows the other way: no trajectory signal (a
blast radius, an escalation, a session's density, verdict or mass) ever grants, speeds up or
releases learning. ``rule_block`` (opt-in, hold only; ``core.trajectory.rule_block``) turns an
approval request into a block when the call breaks a well-established read or lookup rule. Both are
flagged, so for the same outcome the call is held or learned as without it. The hold branch of
``update`` reads the call's pattern key, its session and
timestamp and the calibrator's sample count, as it does with every switch off.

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

Vital signs (F2, Task 1.5) are opt-in: ``enabled`` defaults to the v1 four (``ALL_DETECTORS``)
and accepts ``"vital"`` too (``KNOWN_DETECTORS``). Vital scores are never fused (T-07): fusion
runs over the v1 scores only, then the vital scores are appended to ``per_detector`` and their
reasons (score > ``reason_min``, highest first) after the v1 reasons. So the fused score, the
decision and every piece of state are the same with and without ``"vital"``.

Trajectory (F3, Task 1.7): every result carries a ``TrajectoryInfo``: the regime (T-06: per-key
history = the sequence detector's unigram count of the (agent, tool) >= ``mag_cold_n``; schemas =
the tool's hint ``has_schema``), the blast radius ``b`` (``core.blast``; ``None`` while
``br_mode="off"``), irreversibility and the threshold the decision used. ``br_mode="score"`` also
sets ``Reason.blast_radius = b`` on every reason; ``"modulate"`` decides against
``θ_eff = θ · (1 − br_k · b)``. ``DetectorResult.threshold``, the calibrator and every piece of
state keep the agent's own θ, so modulation moves decisions only. ``b`` reads the sequence
detector's kind records (write kind, item counts) and never writes, so ``score`` stays pure.

Session flags (F7 substrate, Task 2.1): ``score`` also derives the call's flags
(``core.trajectory.flags``) into ``TrajectoryInfo.flags`` and caches them with the fused score.
Everything else about sessions sits behind one gate, ``Engine._book`` (T-34, ruling R15): a
``SessionBook`` when ``sessions``, ``provisional`` or ``session_enforce`` -- any feature that
needs session records -- is on, else None (no ``sess:`` record is ever written, ``density`` is
None and the session settings are not validated). With it, ``score`` reads the session's flag
window into ``TrajectoryInfo.density`` (T-09; pure, ``SessionBook.peek``), and ``update`` first
records the call's flags in that window -- for **every** outcome, before the early return
above, since a blocked call is still a step of the session -- with the cached flags when they
are ``e``'s, else a fresh pure evaluation computed before anything moves (its fused score and
threshold then serve step 1). Session records are never read by a detector, so scores,
decisions and every other record are the same with and without the gate -- except the decisions
``session_enforce`` makes.

Provisional flags (F6, Task 2.2; ``core.trajectory.provisional``): with ``provisional``, ``decide``
allows a reversible call the band would block, with flag ``PROVISIONAL``, and irreversibility
always uses the blast radius (T-35; also whenever the session gate is open or ``br_mode``,
``gate`` or ``escalate`` is on, so the derived flags never depend on an unrelated switch: T-61).
``score`` runs the lifecycle step (``advance``) on a *copy*
of the session record, so its ``UNRESOLVED`` / ``OFF_TRACK`` flags and density are what ``update``
then records; ``update`` runs the same step on the stored record, opens the call's ``ProvEntry``
when it was provisional and executed (outcome ``ALLOWED`` / ``APPROVED``; a call refused outside
the engine opens none but keeps its flags in the window), and records the flags (T-36).

Pre-execution gate (F4, Task 3.1; ``core.trajectory.gate``): with ``gate``, ``decide`` runs the
gate on every irreversible call (irreversibility again from the blast radius whatever
``br_mode``, T-35 / T-41) with the call's envelope, its pinned types and the sequence detector,
which the gate reads at call time (no snapshot is kept; ``score`` stays pure). Its outcome is
``TrajectoryInfo.gate``; with ``escalate`` off a gate block is the only way the engine blocks
with ``gate`` on, since an escalation is ``REQUIRE_APPROVAL`` and a reversible call is capped
there (or provisional).

Escalation (F5, Task 3.2; ``core.trajectory.escalate``; T-12, T-42, T-60): with ``escalate``,
``decide`` escalates an irreversible call it would block or hold for approval (not a gate block)
and the injected ``judge`` (``Engine(judge=...)``, default none) may break a tie inside the
approval band, shown the envelope and the result's reasons only. The escalation's "fresh
re-score" is the fused score this evaluation just computed: within one pure ``score`` the store
and the envelope are the same, and the Python fast path skips nothing (T-12), so recomputing it
could only return the same number (T-60; the Go port, whose fast path takes shortcuts, keeps a
real re-score). A re-score that confirms a gate escalation blocks again. With the session gate
open, ``update`` on an envelope it did not just score evaluates it afresh, so the escalation (and
the judge) runs again there; with the gate shut it only fuses the scores again and no trajectory
stage runs.

Session verdicts (F7, Task 3.3; ``core.trajectory.session``, T-43): behind the session gate,
``_evaluate`` runs, in order: ``decide``; the call's flags from that decision; the provisional
step on a copy; the density including this call; the verdict (``ladder``: ``HALT`` also when the
session was halted before this call) and the session's fused mass; last, the session overlay
(``session_overlay``) on the halted state read *before* this call -- with ``session_enforce`` a
call of an already halted session is ``BLOCK``ed and its reasons start with ``HALT_REASON``. The
flags, density and verdict never see the overlay. ``update`` records the same flags and stores
the same verdict (sticky ``halted``) and mass (``SessionBook.record``), so what ``score`` reports
is what the record holds; ``release_session`` clears a halt. The mass is reported, never
thresholded.

Verdict authority (F8, Task 3.4; ``core.trajectory.authority``, T-14, T-44 - T-50): every call's
``TrajectoryInfo.maturity`` (and the count that set it, ``maturity_n``) is graded from the scores
its decision rests on (``grade``; the contributor floor drops to ``θ_eff - cal_delta`` when that
is under 0.3, so θ_eff is computed first: T-50), and every reason the engine emits carries that
maturity and the regime (``fusion.annotate``), whatever ``authority`` says. With ``authority``,
``decide``'s ceiling caps the decision by it (before the session overlay, which it does not cap,
T-47); the flags are derived from the decision before the cap (``TrajectoryInfo.capped_from``),
so given the same outcomes the session window, densities and verdicts do not depend on the
switch. Off: decisions are unchanged.
"""

from __future__ import annotations

import dataclasses
import logging
import math
from collections.abc import Mapping, Sequence
from time import perf_counter_ns
from types import MappingProxyType
from typing import Any, NamedTuple

from agentfw.core.blast import blast_radius, irreversible, regime_of
from agentfw.core.calibration import Calibrator
from agentfw.core.config import (
    BR_MODES,
    CAL_CENSOR_MODES,
    HOLD_CAL_EST_MODES,
    HOLD_CAL_MODES,
    HOLD_NOV_COUNT_MODES,
    LEARN_FLAGGED_MODES,
    EngineConfig,
)
from agentfw.core.detectors.base import SubDetector, signed_log1p, value_key
from agentfw.core.detectors.first_time import FirstTime
from agentfw.core.detectors.magnitude import RESP_FIELD, MagnitudeDetector
from agentfw.core.detectors.novelty import NoveltyDetector
from agentfw.core.detectors.sequence import LearnedRule, OrderCheck, SequenceDetector
from agentfw.core.detectors.velocity import VelocityDetector
from agentfw.core.detectors.vital import VitalDetector
from agentfw.core.envelope import (
    ActionEnvelope,
    Decision,
    DetectorResult,
    DetectorScore,
    FieldType,
    Outcome,
    Reason,
    TrajectoryInfo,
)
from agentfw.core.fusion import FusionResult, annotate, fuse
from agentfw.core.hints import ToolHint
from agentfw.core.hold import HoldTable, pattern_key, top_hit
from agentfw.core.normalize import RECENT_MAX
from agentfw.core.patterns import try_number
from agentfw.core.priors import PooledPriors
from agentfw.core.schema_infer import TypeInference, TypeView
from agentfw.core.state import DictStore, StateStore
from agentfw.core.trajectory import provisional
from agentfw.core.trajectory.authority import grade
from agentfw.core.trajectory.decide import (
    HALT_REASON,
    ask_early_line,
    decide,
    session_overlay,
)
from agentfw.core.trajectory.escalate import Judge
from agentfw.core.trajectory.flags import Flag, derive_flags
from agentfw.core.trajectory.rule_block import (
    backed_up,
    broken_rule,
    rule_reason,
    teaches_nothing,
    without_guess,
)
from agentfw.core.trajectory.session import SessionBook, SessionRecord, ladder

__all__ = ["ALL_DETECTORS", "DETECTOR_ORDER", "KNOWN_DETECTORS", "VITAL", "Engine"]

DETECTOR_ORDER = ("magnitude", "novelty", "velocity", "sequence")  # the fused (v1) detectors
ALL_DETECTORS = frozenset(DETECTOR_ORDER)
VITAL = "vital"
KNOWN_DETECTORS = ALL_DETECTORS | {VITAL}

_log = logging.getLogger(__name__)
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
#: The trajectory-feature switches of ``EngineConfig`` (off: ``False`` or ``"off"``).
_TRAJECTORY_SWITCHES = (
    "seq_age_discount",
    "flow_ledger",
    "br_mode",
    "sessions",
    "session_enforce",
    "provisional",
    "gate",
    "escalate",
    "authority",
)
#: The (switch, value) pairs hold mode (``learn_flagged="hold"``) runs with: none of them changes
#: a score, a threshold, a decision or what is learned. Every other value of a trajectory switch
#: that is not off is refused at start-up, like an injected judge; ``vital`` is allowed (T-30)
#: (``docs/decisions/014-hold-with-trajectory.md``).
_HOLD_LIFTED: frozenset[tuple[str, object]] = frozenset(
    {("br_mode", "score"), ("escalate", True), ("sessions", True)}
)
#: The detector a setting works through: without it the setting would be off and nobody told.
_NEEDS = MappingProxyType(
    {"strict_rules": "sequence", "ask_while_learning": "sequence", "ask_first_time": "novelty"}
)
#: Settings that go by what the tools declare: nothing declared, and they do little.
_BY_KIND = ("seq_read_index", "strict_rules", "lenient_reads")
_NO_HINTS: Mapping[str, ToolHint] = MappingProxyType({})
#: Flags the provisional lifecycle raises on a later call (``provisional.advance``).
_LIFECYCLE = frozenset({Flag.UNRESOLVED, Flag.OFF_TRACK})


def _switch_on(name: str, value: object) -> bool:
    """Whether a trajectory switch is on, as the stage that reads it sees it: a mode switch
    (``br_mode``) is off at ``"off"``; every other switch is read for truthiness, so the string
    ``"off"`` on one of them turns it on."""
    return value != "off" if name == "br_mode" else bool(value)


def _hold_refusal(refused: Sequence[str]) -> str:
    """The message of a refusal under hold mode: it names what is refused and nothing else."""
    return (
        f"learn_flagged='hold' does not run with {', '.join(refused)} "
        "(docs/decisions/014-hold-with-trajectory.md says what it runs with)"
    )


def _finite_y(v: object) -> float | None:
    """``signed_log1p(x)`` of a finite numeric value, else ``None`` (NaN/±inf/non-numbers)."""
    x = try_number(v)
    return signed_log1p(x) if x is not None and math.isfinite(x) else None


class _Pattern(NamedTuple):
    """One reason a flagged call is held for, until its pattern is established."""

    key: str  # in the hold table
    asks: object  # what the reason asks about, when it does no more than ask
    count_path: str | None  # the path to which it is a new value (revision 2)
    counts: bool  # whether the value counts as one there, or only its session as one that has some


_Scored = tuple[
    ActionEnvelope,
    float,
    float,
    TrajectoryInfo,
    tuple[DetectorScore, ...],
    tuple[_Pattern, ...],
]
#: What has to recur in a share of a day's sessions: every pattern but a first time, which recurs
#: on days. Too many new records and a large answer are asked about, but they are no first time.
_SHARED = frozenset[object]({None, "records", "answer"})
#: The detectors that say more of a call than that it brings a new value.
_BEYOND_NEW = ALL_DETECTORS - {"novelty"}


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
        judge: Judge | None = None,
    ) -> None:
        unknown = set(enabled) - KNOWN_DETECTORS
        if unknown:
            known = (*DETECTOR_ORDER, VITAL)
            raise ValueError(f"unknown detectors {sorted(unknown)}; known: {known}")
        if cfg.cal_censor not in CAL_CENSOR_MODES:
            raise ValueError(f"unknown cal_censor {cfg.cal_censor!r}; known: {CAL_CENSOR_MODES}")
        if cfg.br_mode not in BR_MODES:
            raise ValueError(f"unknown br_mode {cfg.br_mode!r}; known: {BR_MODES}")
        if not 0.0 <= cfg.br_k <= 1.0:  # keeps θ_eff >= 0
            raise ValueError(f"br_k must be in [0, 1], got {cfg.br_k}")
        if cfg.provisional:
            provisional.check_config(cfg)
        if cfg.gate and not 0.0 <= cfg.gate_flow_rate <= 1.0:
            raise ValueError(f"gate_flow_rate must be in [0, 1], got {cfg.gate_flow_rate}")
        for name, on in (("rule_block", cfg.rule_block), ("strict_rules", cfg.strict_rules)):
            if on and cfg.learn_flagged != "hold":  # not designed with any other way of learning
                raise ValueError(f"{name} needs learn_flagged='hold'")
            if on and not 0.0 < cfg.gate_flow_rate <= 1.0:  # NaN fails too; 0 needs no history
                raise ValueError(
                    f"gate_flow_rate must be in (0, 1] with {name}, got {cfg.gate_flow_rate}"
                )
        line = (1.0 if cfg.cal_fixed is None else cfg.cal_fixed) - cfg.cal_delta
        if cfg.strict_rules and not min(cfg.gate_flow_rate, cfg.prereq_rate) >= line:
            # a break scores how often its rule is kept: under the line it would run without a
            # question and still never be learned
            raise ValueError(
                f"strict_rules needs gate_flow_rate and prereq_rate >= {line:.6g}, where an "
                f"approval starts, got {cfg.gate_flow_rate} and {cfg.prereq_rate}"
            )
        if cfg.escalate and not 0.0 <= cfg.judge_allow < cfg.judge_block <= 1.0:
            raise ValueError(
                "need 0 <= judge_allow < judge_block <= 1, got "
                f"judge_allow={cfg.judge_allow}, judge_block={cfg.judge_block}"
            )
        if cfg.authority and not 0 < cfg.mat_warm_n <= cfg.mat_mature_n:
            raise ValueError(
                "need 0 < mat_warm_n <= mat_mature_n, got "
                f"mat_warm_n={cfg.mat_warm_n}, mat_mature_n={cfg.mat_mature_n}"
            )
        if cfg.seq_age_discount and cfg.age_h < 1:  # ω divides by age_h
            raise ValueError(f"age_h must be >= 1 with seq_age_discount, got {cfg.age_h}")
        if VITAL in enabled:  # a window of 0 would slice the whole history (``[-0:]``)
            for name in ("vital_w_loop", "vital_w_loop_polling", "vital_w_spin", "vital_w_stall"):
                if getattr(cfg, name) < 1:
                    raise ValueError(f"{name} must be >= 1 with vital, got {getattr(cfg, name)}")
            for name in ("vital_w_spin", "vital_w_stall"):  # need a full window of ``recent``
                if getattr(cfg, name) > RECENT_MAX:
                    raise ValueError(
                        f"{name} must be <= {RECENT_MAX} (the recent-call ring) with vital, "
                        f"got {getattr(cfg, name)}"
                    )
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
        if cfg.hold_from_start and (cfg.learn_flagged != "hold" or cfg.cal_fixed is None):
            # a threshold that starts low and moves only on what stays under it stays low: the
            # ratchet of decision 008
            raise ValueError("hold_from_start needs learn_flagged='hold' and cal_fixed")
        if cfg.hold_each_reason and cfg.learn_flagged != "hold":
            raise ValueError("hold_each_reason needs learn_flagged='hold'")
        if cfg.ask_first_time and not cfg.hold_from_start:
            # an agent's first calls are the ones it would ask about, and they taught in full
            raise ValueError("ask_first_time needs hold_from_start")
        if cfg.ask_while_learning and not cfg.hold_from_start:
            # a learned threshold starts at the same line and leaves it as the agent goes on
            raise ValueError("ask_while_learning needs hold_from_start")
        if cfg.lenient_reads and cfg.cal_fixed is None:
            # it asks about too many new records: a question ends at the line of a fixed threshold
            raise ValueError("lenient_reads needs cal_fixed")
        for name in ("ask_first_time", "ask_while_learning", "lenient_reads"):
            if getattr(cfg, name) and not cfg.cal_delta > 0.0:
                # no line for a question under that of a block: a first use would be blocked, and
                # nobody could let it in
                raise ValueError(f"{name} needs cal_delta > 0, got {cfg.cal_delta}")
        for name, detector in _NEEDS.items():
            if getattr(cfg, name) and detector not in enabled:
                raise ValueError(f"{name} needs the {detector} detector")
        if cfg.forget_refused and cfg.flow_ledger:
            raise ValueError("forget_refused does nothing with flow_ledger, which keeps them")
        if cfg.hold_warm_n < 0:
            raise ValueError(f"hold_warm_n must be >= 0, got {cfg.hold_warm_n}")
        if not 0.0 <= cfg.hold_min_share <= 1.0:  # NaN fails too
            raise ValueError(f"hold_min_share must be in [0, 1], got {cfg.hold_min_share}")
        if (fixed := cfg.cal_fixed) is not None:
            if not cfg.cal_delta < fixed <= 1.0:  # NaN fails too; at cal_delta every call is asked
                raise ValueError(f"cal_fixed must be in ({cfg.cal_delta}, 1], got {fixed}")
            if cfg.cal_warm_ceiling is not None:
                raise ValueError("cal_warm_ceiling does nothing with cal_fixed")
        if (ceiling := cfg.cal_warm_ceiling) is not None:
            low = max(1.0 - cfg.cal_delta, cfg.cal_theta0)
            if not low <= ceiling <= 1.0:  # NaN fails too; below it unflagged calls would count
                raise ValueError(f"cal_warm_ceiling must be in [{low}, 1], got {ceiling}")
            if cfg.learn_flagged != "hold":  # hold takes over where the ceiling ends
                raise ValueError("cal_warm_ceiling needs learn_flagged='hold'")
        if cfg.learn_flagged == "hold" and cfg.cal_censor != "none":
            raise ValueError(
                "learn_flagged='hold' needs cal_censor='none' (one censoring at a time)"
            )
        if cfg.learn_flagged == "hold":
            # Hold mode runs with the switches of ``_HOLD_LIFTED`` only (decision 014). A stage
            # that can change the decision (a modulated θ, a gate block, a provisional allow, a
            # ceiling, a session block, a judge's tie-break) is refused because what hold does
            # with such a call is not built; ``flow_ledger`` and ``seq_age_discount`` because
            # they move scores, which makes a different scoring candidate. ``vital`` runs with hold
            # since T-30 was decided (contiguous-run loop rule): its scores are never fused and
            # never name the hold key (``hold.top_hit``). Every refused item is named.
            refused = [
                f"{n}={v!r}"
                for n in _TRAJECTORY_SWITCHES
                if _switch_on(n, v := getattr(cfg, n)) and (n, v) not in _HOLD_LIFTED
            ]
            if judge is not None:
                refused.append("a judge")
            if refused:
                raise ValueError(_hold_refusal(refused))
        by_kind = [n for n in _BY_KIND if getattr(cfg, n)]
        if by_kind and not any(h.declares for h in hints.values()):
            _log.warning(
                "no tool declares whether it reads or writes: %s can do little", ", ".join(by_kind)
            )
        self.cfg = cfg
        self.store: StateStore = DictStore() if store is None else store
        self.enabled = frozenset(enabled)
        self.hints = hints
        # F5's optional tie-breaker, consulted only with ``escalate`` on; read through the
        # ``judge`` property, written through its setter (refused under hold) after this
        self._judge = judge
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
        sequence = SequenceDetector(self.store, cfg, hints)
        self._sequence = sequence  # kind records and counts for the trajectory (read-only)
        built: dict[str, SubDetector] = {
            "magnitude": magnitude,
            "novelty": NoveltyDetector(self.store, cfg, self.priors, numeric_ref, hints),
            "velocity": VelocityDetector(self.store, cfg, hints),
            "sequence": sequence,
        }
        self._detectors = tuple(built[n] for n in DETECTOR_ORDER if n in self.enabled)
        # Reported, never fused (T-07); stateless, so it has no update to run.
        self._vital = (
            VitalDetector(cfg, hints, sequence.is_write) if VITAL in self.enabled else None
        )
        vel = built["velocity"]
        self._velocity = (
            vel if isinstance(vel, VelocityDetector) and "velocity" in self.enabled else None
        )
        # The one session gate (T-34, ruling R15): ``_book`` is None exactly when no feature needs
        # session records; recording (``update``) and density (``_evaluate``) both test it. A later
        # feature that needs the window ORs its switch into this expression.
        sessions_on = cfg.sessions or cfg.provisional or cfg.session_enforce
        self._book: SessionBook | None = SessionBook(self.store, cfg) if sessions_on else None
        # Irreversibility from the blast radius (the full F3 rule) whenever a feature reads it
        # (T-35, T-41, T-42) or the session gate is open (T-61): the flags it feeds
        # (``NOVEL_READ``, ``ID_FLOW_VIOLATION``) then never depend on an unrelated switch.
        self._irr_from_b = (
            cfg.br_mode != "off"
            or cfg.provisional
            or cfg.gate
            or cfg.escalate
            or self._book is not None
        )
        # Asks and never blocks, so it is not one of the fused detectors
        self._first = FirstTime(self.store, cfg) if cfg.ask_first_time else None
        nov = built["novelty"]
        self._novelty = (
            nov if isinstance(nov, NoveltyDetector) and "novelty" in self.enabled else None
        )
        self._hold = HoldTable(self.store, cfg) if cfg.learn_flagged == "hold" else None
        self._nov_count_types = _NOV_COUNT_TYPES[cfg.hold_nov_count]
        # (the call as judged, fused, threshold, trajectory, scores, patterns) of the last score;
        # patterns only for a flagged call under "hold", that of its top hit first
        self._cache: _Scored | None = None
        self._hold_stats = dict.fromkeys(_HOLD_STATS, 0)  # process counters, not store state
        self.warm_capped = 0  # calibrator samples lowered to ``cal_warm_ceiling``; as above
        self.rule_held = 0  # calls ``strict_rules`` kept out (also in ``hold_stats()["held"]``)
        self.orders_accepted = 0  # checks switched off by ``accept_order``

    @property
    def judge(self) -> Judge | None:
        """F5's optional tie-breaker (module docstring). Assigning one under
        ``learn_flagged="hold"`` raises ``ValueError``, as passing one to the constructor does
        (decision 014); ``None`` is always accepted."""
        return self._judge

    @judge.setter
    def judge(self, judge: Judge | None) -> None:
        if judge is not None and self.cfg.learn_flagged == "hold":
            raise ValueError(_hold_refusal(["a judge"]))
        self._judge = judge

    # -- Detector protocol ---------------------------------------------------------------------

    def reset(self) -> None:
        self.store.clear()
        if self._book is not None:
            self._book.reset()
        self._cache = None
        self._hold_stats = dict.fromkeys(_HOLD_STATS, 0)
        self.warm_capped = self.rule_held = self.orders_accepted = 0

    def hold_stats(self) -> dict[str, int]:
        """A2 counters since construction or ``reset()``: ``held`` (not learned),
        ``learned_established`` / ``learned_cold`` (flagged ``ALLOWED`` calls learned because their
        key is established / the calibrator was not warm yet; with ``hold_from_start`` the second
        are only those that nothing but new values flagged), ``learned_unscored`` (``ALLOWED``
        calls learned in full because ``update`` found no score of their own, and which a fresh
        score at that moment flags: no hold decision was made for them, whatever it would have
        been), ``cal_skipped_repeat`` (an
        established call, under ``hold_cal_est="once"``, whose calibrator sample was skipped as a
        repeat of its (session, key))
        and ``nov_counted`` (held calls counted in a novelty record, revision 2)."""
        return dict(self._hold_stats)

    def session_stats(self) -> dict[str, int]:
        """Halted session records in the store now and evicted since construction or ``reset()``
        (``SessionBook.halted_stats``, T-51); zeros while the session gate is shut. A scan, for
        reports: not for the call path."""
        if self._book is None:
            return {"halted_stored": 0, "halted_evicted": 0}
        return self._book.halted_stats()

    def score(self, e: ActionEnvelope) -> DetectorResult:
        t0 = perf_counter_ns()
        e = self._judged(e)
        view, per, fr, theta, traj, decision = self._evaluate(e)
        patterns: tuple[_Pattern, ...] = ()
        # Flagged as the replay's review loop sees it. Under "hold" only the switches of
        # ``_HOLD_LIFTED`` can be on (checked in ``__init__``) and none of them changes the
        # decision: ``br_mode="score"`` leaves θ_eff = θ, an escalation without a judge returns
        # the band of the same fused score, and a session verdict in shadow blocks nothing. So
        # ``decision`` is still the §6.8 band on the agent's own threshold
        # (``Calibrator.decide``), or a block in place of an approval (``rule_block``): flagged
        # either way; a NaN fused decides ALLOW and is never flagged.
        # A call that is asked about only because its tool is new gets none: learned as if not.
        if self._hold is not None and decision in _FLAGGED and not traj.asked_while_learning:
            patterns = self._patterns(e, per, theta, view)
        self._cache = (e, fr.fused, theta, traj, per, patterns)
        return DetectorResult(
            fused_score=fr.fused,
            per_detector=per,
            reasons=annotate(fr.reasons, traj.blast_radius, traj.maturity, traj.regime),
            latency_us=(perf_counter_ns() - t0) / 1000.0,
            threshold=theta,
            decision=decision,
            field_types=view.types,
            trajectory=traj,
        )

    def _judged(self, e: ActionEnvelope) -> ActionEnvelope:
        """The call as it stands after the calls that ran (``forget_refused``, ``strict_rules``): a
        refused call leaves the session where it was. What stopped a call stops it again, and a
        refused call is no step before the next one. Only the size of the last answer is a question
        from then on."""
        ran = e.executed
        if ran is None:
            return e
        cfg, changed = self.cfg, dict[str, Any]()
        if (cfg.forget_refused or cfg.strict_rules) and (
            ran.tools != e.prior_tools or ran.prev != e.prev_response
        ):
            prev = ran.prev
            if prev is not None and prev.judged and cfg.cal_fixed is None:
                prev = dataclasses.replace(prev, judged=False)  # there is no line for a question
            changed = {"prior_tools": ran.tools, "prev_response": prev}
        if cfg.forget_refused and ran.seen is not e.session_ids_seen:
            changed["session_ids_seen"] = ran.seen
        return dataclasses.replace(e, **changed) if changed else e

    def update(self, e: ActionEnvelope, outcome: Outcome) -> None:
        e = self._judged(e)
        cached = self._cache
        fused: float | None = None
        theta = math.nan
        traj: TrajectoryInfo | None = None
        per: tuple[DetectorScore, ...] = ()
        patterns: tuple[_Pattern, ...] = ()
        if cached is not None and cached[0].envelope_id == e.envelope_id:
            self._cache = None
            _, fused, theta, traj, per, patterns = cached
        unscored = fused is None  # no score of this call's own (read before the book fills it)
        book = self._book
        if book is not None:  # first, for every outcome (blocked calls enter the window)
            if traj is None:  # pure: nothing below has moved yet
                _, per, fr, theta, traj, _ = self._evaluate(e)
                fused = fr.fused
            assert fused is not None
            flags = traj.flags
            if self.cfg.provisional:
                rec = book.ensure(e.session_id)
                flags = self._advance(rec, e, fused, traj, per, outcome)
            book.record(e, flags, fused)
            book.maybe_evict(e.ts_unix_ms)
        # False: an established key's repeat in its session skips the calibrator (under
        # hold_cal_est="once")
        cal_once = True
        if self._hold is not None:  # every call, any outcome: the agent's daily session count
            self._hold.observe_session(e.agent_id, e.session_id, e.ts_unix_ms)
        if self.cfg.strict_rules and outcome is Outcome.ALLOWED:
            if fused is None:  # pure: nothing a score reads has moved yet
                per, fr = self._fuse(e, self._view(e))
                fused, theta = fr.fused, self.calibrator.threshold(e.agent_id)
            if teaches_nothing(per, self.cfg):
                self._hold_break(e, fused, theta, per)
                return
        if patterns and outcome is Outcome.ALLOWED and self._hold is not None:
            agent, stats = e.agent_id, self._hold_stats
            if self._learns_flagged(agent, per, theta):
                stats["learned_cold"] += 1
            else:
                touched = [
                    self._hold.touch(
                        agent, p.key, e.session_id, e.ts_unix_ms, share=p.asks in _SHARED
                    )
                    for p in patterns
                ]
                first = touched[0].first_in_session
                if not all(t.established for t in touched):
                    # held: counted as an attempt, learned nowhere else
                    stats["held"] += 1
                    self._count_held(
                        e, [p for p, t in zip(patterns, touched, strict=True) if t.new]
                    )
                    if self._velocity is not None:
                        self._velocity.observe_refused(e)
                    if self.cfg.hold_cal == "theta" and first:
                        self.calibrator.observe_censored(agent, theta)
                    return
                stats["learned_established"] += 1
                cal_once = first or self.cfg.hold_cal_est == "all"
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
            unscored
            and self._hold is not None
            and outcome is Outcome.ALLOWED
            and self.calibrator.decide(e.agent_id, fused) in _FLAGGED
        ):  # flagged now, but never offered to the hold table: counted, learned as today
            self._hold_stats["learned_unscored"] += 1
        # what the calibrator takes for this call
        learned = self._warm_sample(e.agent_id, fused) if outcome is Outcome.ALLOWED else fused
        irr = self._irreversible(e) if self.cfg.seq_age_discount else False
        for d in self._detectors:
            if d is self._sequence:
                approved = outcome is Outcome.APPROVED
                self._sequence.update(e, view, irreversible=irr, approved=approved)
            else:
                d.update(e, view)
        if self._first is not None:
            self._first.update(e, view)
        self._observe_priors(e, view)
        if not cal_once:
            self._hold_stats["cal_skipped_repeat"] += 1
        elif censor == "none" or fused < theta:
            self.calibrator.observe(e.agent_id, learned, outcome)
        elif censor == "winsorize":
            self.calibrator.observe(e.agent_id, theta, outcome)
        agent, tool = e.agent_id, e.tool_id
        for path, values in e.flat_args.items():
            self.inference.observe(agent, tool, path, values)

    def state_bytes(self) -> int:
        return self.store.nbytes()

    def release_session(self, session_id: str) -> None:
        """Release a halted session (F7, a human's or a policy's call): clear its halt, its
        verdict and its flag window (``SessionBook.release``). No-op while the session gate is
        shut or for a session without a record."""
        if self._book is not None:
            self._book.release(session_id)

    def accept_order(self, e: ActionEnvelope) -> tuple[OrderCheck, ...]:
        """A person says of a stopped call that this is how the agent works from now on. Every
        order check that alone would flag ``e`` (required step, previous tool, lookup, read) is
        switched off for this agent, tool and name until ``withdraw_order``. Returns them, for the
        caller's audit log; empty when the order of the calls is not what stopped it. Nothing
        learned moves. Where the session's index is incomplete, a missing read or look-up is only a
        guess and stays switched on: approve such a call instead.

        An attacker gets the same opening, so keep this behind the control that guards approvals.
        The irreversible-call gate (``gate``) reads its own evidence and is not affected."""
        if "sequence" not in self.enabled:
            return ()
        e = self._judged(e)
        view, _, _, _, traj, _ = self._evaluate(e)
        # also when the usual line stopped it: one word is enough
        line = self._flag_line(e.agent_id, e.tool_id, traj.threshold_eff)
        got = self._sequence.accept(e, view, line)
        if got:
            self.orders_accepted += len(got)
            self._judge_again(e.agent_id, e.tool_id)
        return got

    def withdraw_order(self, check: OrderCheck) -> bool:
        """Switch a check ``accept_order`` ended on again; False when it was not off."""
        if not self._sequence.withdraw(check):
            return False
        self._judge_again(check.agent_id, check.tool_id)
        return True

    def learned_rules(self) -> tuple[LearnedRule, ...]:
        """The order the agents keep, for a report: each required step, look-up and read that a
        call of an agent would be flagged without now, and that a write names something looked up
        (``sought``), with how often its learned calls kept it and, where that is not the same for
        a session's first call, with how often those did (``SequenceDetector.rules``). That a tool
        never came after the two before it is no rule, and not listed. Read-only."""

        def line(agent: str, tool: str) -> float:
            return self._flag_line(agent, tool, self.calibrator.threshold(agent))

        return self._sequence.rules(self.inference.type_of, line)

    def unknown_form(self, e: ActionEnvelope, path: str) -> bool:
        """For a report of a call that was flagged for a missing look-up of ``path``: is the id in
        no form that the engine remembers, so that it cannot tell whether it was looked up?
        Read-only."""
        return self._sequence.unknown_form(self._judged(e), path)

    def _judge_again(self, agent: str, tool: str) -> None:
        """An order check of ``agent`` and ``tool`` went off or on: a call of theirs that waits for
        its outcome is scored again, or ``update`` would go by what no longer holds. What else
        flags it stays: a person who accepts the order says nothing about the amount."""
        if self._cache is not None:
            waiting = self._cache[0]
            if (waiting.agent_id, waiting.tool_id) == (agent, tool):
                self.score(waiting)

    # -- internals ------------------------------------------------------------------------------

    def _warm_sample(self, agent: str, fused: float) -> float:
        """The calibrator's sample for an ``ALLOWED`` call that scored ``fused``: lowered to
        ``cal_warm_ceiling``, and counted, while the agent is still warming up."""
        ceiling = self.cfg.cal_warm_ceiling
        if (
            ceiling is None
            or not fused > ceiling
            or self.calibrator.n_scored(agent) >= self.cfg.hold_warm_n
        ):
            return fused
        self.warm_capped += 1
        return ceiling

    def _learns_flagged(self, agent: str, per: Sequence[DetectorScore], theta: float) -> bool:
        """Is a flagged ``ALLOWED`` call learned in full because its agent is new? With
        ``hold_from_start`` only one that nothing but its new values gets flagged: which fields
        bring something new every time is not known yet, and a held value would never show it."""
        if self.calibrator.n_scored(agent) >= self.cfg.hold_warm_n:
            return False
        if not self.cfg.hold_from_start:
            return True
        rest = fuse(
            [p for p in per if p.detector in _BEYOND_NEW or "asks" in p.evidence], self.cfg
        ).fused
        return self.calibrator.decide(agent, rest, theta) not in _FLAGGED

    def _hold_break(
        self, e: ActionEnvelope, fused: float, theta: float, per: tuple[DetectorScore, ...]
    ) -> None:
        """``strict_rules``: ``e`` ran and breaks a proven rule. An attempt: no baseline learns it.
        The recurrence table and the calibrator get what any other held call gives them: its
        pattern, and the threshold once per session and pattern; while the agent is new (and
        without ``hold_from_start``) the calibrator gets the score instead, and the table nothing.
        An established pattern does not help a call that breaks a rule."""
        assert self._hold is not None  # checked at start-up
        agent = e.agent_id
        self._hold_stats["held"] += 1
        self.rule_held += 1
        if self._velocity is not None:
            self._velocity.observe_refused(e)
        new = self.calibrator.n_scored(agent) < self.cfg.hold_warm_n
        if new and not self.cfg.hold_from_start:
            self.calibrator.observe(agent, self._warm_sample(agent, fused), Outcome.ALLOWED)
            return
        t = self._hold.touch(agent, pattern_key(e, per, self.cfg), e.session_id, e.ts_unix_ms)
        if self.cfg.hold_cal == "theta" and t.first_in_session:
            self.calibrator.observe_censored(agent, theta)

    def _evaluate(
        self, e: ActionEnvelope
    ) -> tuple[
        _CallTypes, tuple[DetectorScore, ...], FusionResult, float, TrajectoryInfo, Decision
    ]:
        """Pure: types, scores, fusion, the agent's θ, the trajectory (flags, density, session
        verdict and mass included) and the decision (``core.trajectory.decide``, then the
        session overlay, whose reason leads ``FusionResult.reasons`` when it blocks)."""
        view = self._view(e)
        per, fr = self._fuse(e, view)
        theta = self.calibrator.threshold(e.agent_id)
        traj0 = self._trajectory(e, theta, per)
        if self.cfg.strict_rules:
            fr = FusionResult(
                without_guess(fr.fused, per, traj0.threshold_eff, self.cfg), fr.reasons
            )
        reasons: tuple[Reason, ...] = ()
        judge = self._judge  # the attribute, not the property: this is the score path
        if judge is not None:
            reasons = annotate(fr.reasons, traj0.blast_radius, traj0.maturity, traj0.regime)
        decision, traj = decide(
            fr.fused,
            traj0,
            self.cfg,
            e=e,
            types=view,
            seq=self._sequence,
            rescore=lambda: fr.fused,  # T-60: the same computation on the same state
            judge=judge,
            reasons=reasons,
            rule=broken_rule(per, self.cfg) if self.cfg.rule_block else None,
            new_tool=self._is_early(e.agent_id, e.tool_id),
        )
        rule = traj.rule_block
        if decision in _FLAGGED and (self.cfg.strict_rules or self.cfg.forget_refused):
            rule = broken_rule(per, self.cfg, guess=True)  # also where its score alone stops it
        if rule is not None:  # say which path broke it, before anything else
            rest = (r for r in fr.reasons if r.detector != "sequence")
            fr = FusionResult(fr.fused, (rule_reason(per, rule), *rest))
        hint = self.hints.get(e.tool_id)
        # flags from the decision before the authority ceiling (T-46): the call's own evidence
        pre_cap = decision if traj.capped_from is None else traj.capped_from
        flags = traj.flags | derive_flags(per, pre_cap, traj.irreversible, hint, self.cfg)
        book = self._book
        if book is None:
            traj = dataclasses.replace(traj, flags=frozenset(flags))
            return view, per, fr, theta, traj, decision
        rec = book.peek(e.session_id)
        if self.cfg.provisional:  # the lifecycle step on a copy: the stored record stays
            scratch = SessionRecord() if rec is None else rec.copy()
            theta_eff = traj.threshold_eff
            flags |= provisional.advance(scratch, e, fr.fused, theta_eff, per, self.cfg)
        halted = rec is not None and rec.halted  # before this call (T-43)
        density = book.density_with(rec, flags)
        traj = dataclasses.replace(
            traj,
            flags=frozenset(flags),
            density=density,
            session_verdict=ladder(density, halted, self.cfg),  # = book.verdict_with, computed once
            session_mass=book.mass_with(rec, fr.fused),
        )
        decision, traj = session_overlay(decision, traj, halted, self.cfg)
        if self.cfg.session_enforce and halted:
            fr = FusionResult(fr.fused, (HALT_REASON, *fr.reasons))
        return view, per, fr, theta, traj, decision

    def _advance(
        self,
        rec: SessionRecord,
        e: ActionEnvelope,
        fused: float,
        traj: TrajectoryInfo,
        per: tuple[DetectorScore, ...],
        outcome: Outcome,
    ) -> frozenset[Flag]:
        """``update``'s provisional step on the stored record: the lifecycle flags of ``e`` (the
        ones ``score`` previewed on a copy, from the same record), then ``e``'s own entry when
        ``decide`` made it provisional and it executed (``ALLOWED`` / ``APPROVED``: only an
        executed call can produce an artifact; T-36). Returns the flags to record, which keep
        ``PROVISIONAL`` either way."""
        flags = provisional.advance(rec, e, fused, traj.threshold_eff, per, self.cfg)
        if Flag.PROVISIONAL in traj.flags and outcome in _LEARN:
            provisional.open_entry(rec, e, fused, per, self.cfg)
        return (traj.flags - _LIFECYCLE) | flags

    def _is_early(self, agent: str, tool: str) -> bool:
        """``ask_while_learning``: is a call judged by the lower line of a new tool?"""
        return self.cfg.ask_while_learning and self._sequence.is_new(agent, tool)

    def _flag_line(self, agent: str, tool: str, theta: float) -> float:
        """From which score on a call is flagged, where ``theta`` blocks it."""
        line = theta - self.cfg.cal_delta
        return min(line, ask_early_line(self.cfg)) if self._is_early(agent, tool) else line

    def _irreversible(self, e: ActionEnvelope) -> bool:
        """Irreversibility of ``e`` from the blast radius whatever ``br_mode`` is (T-35); read
        before any detector learns ``e``, so it matches what ``score`` saw."""
        seq, hint = self._sequence, self.hints.get(e.tool_id)
        is_write = seq.is_write(e.agent_id, e.tool_id)
        b = blast_radius(e, hint, is_write, seq.has_item_count(e.agent_id, e.tool_id))
        return irreversible(b, hint, is_write, self.cfg.irreversible_b)

    def _trajectory(
        self, e: ActionEnvelope, theta: float, per: tuple[DetectorScore, ...]
    ) -> TrajectoryInfo:
        cfg, seq = self.cfg, self._sequence
        agent, tool = e.agent_id, e.tool_id
        hint = self.hints.get(tool)
        has_schema = hint is not None and hint.has_schema
        regime = regime_of(has_schema, seq.n_tool(agent, tool), cfg.mag_cold_n)
        b: float | None = None
        theta_eff = theta
        if not self._irr_from_b:
            irr = irreversible(None, hint, False)
        else:
            is_write = seq.is_write(agent, tool)
            b_val = blast_radius(e, hint, is_write, seq.has_item_count(agent, tool))
            irr = irreversible(b_val, hint, is_write, cfg.irreversible_b)
            if cfg.br_mode != "off":  # else b serves the irreversibility of F4-F6 only (T-35)
                b = b_val
            if cfg.br_mode == "modulate":
                theta_eff = theta * (1.0 - cfg.br_k * b_val)
        # graded against θ_eff: the contributor floor is where a band can intervene (T-50)
        g = grade(per, regime, cfg, theta_eff)
        return TrajectoryInfo(regime, b, irr, theta_eff, maturity=g.maturity, maturity_n=g.n)

    def _patterns(
        self, e: ActionEnvelope, per: tuple[DetectorScore, ...], theta: float, view: _CallTypes
    ) -> tuple[_Pattern, ...]:
        """What a flagged call is held for: the pattern of its top hit and, with
        ``hold_each_reason``, of every other hit that alone would get it flagged. A question is
        the top hit only where the others together would not get it flagged."""
        top = top_hit(per)
        if top is not None and "asks" in top.evidence:
            real = [d for d in per if d.detector in ALL_DETECTORS and "asks" not in d.evidence]
            fused = fuse(real, self.cfg).fused
            if self.calibrator.decide(e.agent_id, fused, theta) in _FLAGGED:
                top = top_hit(real)
        hits: list[DetectorScore | None] = [top]
        if self.cfg.hold_each_reason:
            hits += [
                d
                for d in per
                if d is not top
                and d.detector in ALL_DETECTORS
                and self.calibrator.decide(e.agent_id, d.score, theta) in _FLAGGED
            ]
        return tuple(
            _Pattern(
                pattern_key(e, per, self.cfg, d),
                None if d is None else d.evidence.get("asks"),
                *self._nov_count(d, view),
            )
            for d in hits
        )

    def _count_held(self, e: ActionEnvelope, new: Sequence[_Pattern]) -> None:
        """A held call and the patterns it is the first of: each counts as one more value or name
        its field never had, though what it is stays unknown."""
        if self._first is not None:
            self._first.count_held(e, {p.asks for p in new})
        for p in new:
            if p.count_path is None or self._novelty is None:
                continue
            path = p.count_path
            if not p.counts:
                self._novelty.note_new(e.agent_id, e.tool_id, path, e.session_id, e.ts_unix_ms)
                continue
            values = e.flat_args.get(path) or e.derived.get(path, ())
            self._novelty.count_unseen(
                e.agent_id, e.tool_id, path, values, e.session_id, e.ts_unix_ms
            )
            self._hold_stats["nov_counted"] += 1

    def _nov_count(self, hit: DetectorScore | None, view: _CallTypes) -> tuple[str | None, bool]:
        """The path of which a call held for ``hit`` under a new key names a new value, and whether
        the value counts as one (revision 2: on paths of the chosen types). With
        ``learn_per_call`` its session counts on a path of any type."""
        if (
            hit is None
            or not self._nov_count_types
            or hit.detector != "novelty"
            or hit.field is None
            or "type_violation" in hit.evidence
            or "asks" in hit.evidence
        ):
            return None, False
        counts = view.types.get(hit.field) in self._nov_count_types
        return hit.field if counts or self.cfg.learn_per_call else None, counts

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
        if self.cfg.lenient_reads or self.cfg.learn_per_call:
            per = list(backed_up(per, self.cfg))
        if self._first is not None:
            per.extend(self._first.score(e, view))
        fr = fuse(per, self.cfg)
        if self._vital is None:
            return tuple(per), fr
        vital = self._vital.score(e, view)
        reasons = fr.reasons + fuse(vital, self.cfg).reasons  # vital reasons only, fused unused
        return (*per, *vital), FusionResult(fr.fused, reasons)

    def _observe_priors(self, e: ActionEnvelope, view: _CallTypes) -> None:
        num, cat = self._feed_numeric_priors, self._feed_categorical_priors
        if not (num or cat):
            return
        priors, tool, max_len = self.priors, e.tool_id, self.cfg.freetext_min_len
        for src in (e.flat_args, e.derived):
            for path, values in src.items():
                ft = view.types[path]
                if num and ft is FieldType.NUMERIC:
                    ys = [y for v in values if (y := _finite_y(v)) is not None]
                    priors.observe_numbers(tool, path, ys)
                elif cat and ft in _CATEGORICAL:
                    keys = [value_key(v, max_len) for v in values if v is not None]
                    priors.observe_values(tool, path, keys, e.session_id, e.ts_unix_ms)
        prev = e.prev_response  # magnitude learns the same value under the same field
        if not (num and self.cfg.mag_resp_signal) or prev is None:
            return
        if (y := _finite_y(prev.item_count)) is not None:
            priors.observe_numeric(prev.tool_id, RESP_FIELD, y)
