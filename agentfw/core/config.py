"""Engine configuration: every tuned constant of the Tier 1 engine lives here."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, Final, Literal

__all__ = [
    "BR_MODES",
    "BrMode",
    "CAL_CENSOR_MODES",
    "CalCensor",
    "Direction",
    "EngineConfig",
    "HOLD_CAL_EST_MODES",
    "HOLD_CAL_MODES",
    "HOLD_NOV_COUNT_MODES",
    "LEARN_FLAGGED_MODES",
    "PROFILES",
    "HoldCal",
    "HoldCalEst",
    "HoldNovCount",
    "LearnFlagged",
    "PriorsMode",
    "ProfileName",
    "ScoreModel",
    "VelCountStat",
    "profile_config",
]

PriorsMode = Literal["all", "money_count_only", "off"]
Direction = Literal["up", "both"]
CalCensor = Literal["none", "drop", "winsorize"]
VelCountStat = Literal["logz", "poisson"]
ScoreModel = Literal["z", "tail"]
BrMode = Literal["off", "score", "modulate"]
LearnFlagged = Literal["all", "hold"]
HoldCal = Literal["skip", "theta"]
HoldNovCount = Literal["off", "id", "all"]
HoldCalEst = Literal["once", "all"]
ProfileName = Literal["hold-fixed", "strict"]
CAL_CENSOR_MODES: tuple[CalCensor, ...] = ("none", "drop", "winsorize")
BR_MODES: tuple[BrMode, ...] = ("off", "score", "modulate")
LEARN_FLAGGED_MODES: tuple[LearnFlagged, ...] = ("all", "hold")
HOLD_CAL_MODES: tuple[HoldCal, ...] = ("skip", "theta")
HOLD_NOV_COUNT_MODES: tuple[HoldNovCount, ...] = ("off", "id", "all")
HOLD_CAL_EST_MODES: tuple[HoldCalEst, ...] = ("once", "all")


@dataclasses.dataclass(frozen=True, slots=True)
class EngineConfig:
    # Normalization / session (§6.1)
    k_prior_tools: int = 4
    max_session_ids: int = 2000
    freetext_min_len: int = 40
    # Type inference (§6.2)
    type_min_obs: int = 10
    type_sticky_window: int = 100
    reservoir_size: int = 64
    # Magnitude (§6.3)
    mag_probs: tuple[float, ...] = (0.05, 0.25, 0.5, 0.75, 0.95)
    ewma_alpha: float = 0.02
    mag_cold_n: int = 30
    z0: float = 3.0
    tau: float = 0.75
    mag_eps: float = 0.05
    # Sweep switches (Task 1.14, Open Decisions 2 and 5). ``mag_direction_default``: direction of
    # numeric fields with no money/count hint and no up-keyword in their name.
    # ``mag_resp_signal``: score/learn the previous response's ``item_count`` (§2.3).
    mag_direction_default: Direction = "both"
    mag_resp_signal: bool = True
    # Amendment A1.2: how a value's distance from the median becomes a score. "tail" (default):
    # a two-piece robust scale on the side the value falls on, the normal upper-tail probability
    # p of its z, and the posterior ``tail_prior / (tail_prior + (1 - tail_prior) * p)``; "z"
    # (spec §6.3, pre-amendment): the IQR-scaled robust z through ``squash(z, z0, tau)``. No
    # state differs between the two.
    mag_score: ScoreModel = "tail"
    # Prior anomaly rate of the tail score. Equals ``cal_alpha`` by definition (D-023); a field of
    # its own so that a ``cal_alpha`` sweep moves thresholds and not scores. Fixed by the spec:
    # never swept, never tuned against benchmark recall.
    tail_prior: float = 0.005
    # Amendment A1.3: in a BOOL-typed field (a history of only 0 and 1) magnitude also learns the
    # values that parse as finite numbers (never Python bools or "true"/"false") and scores the
    # ones that contradict BOOL (a number outside {0, 1}); novelty then scores such a value only
    # while magnitude has no usable reference for the field. Default True; False: the
    # pre-amendment behaviour (magnitude skips BOOL-typed fields, novelty scores the
    # contradiction as unseen).
    mag_bool_numeric: bool = True
    # Pooled priors (§6.10)
    prior_iqr_inflate: float = 1.5
    prior_novelty_discount: float = 0.67
    priors_mode: PriorsMode = "all"
    # Velocity (§6.4)
    vel_short_min: int = 10
    vel_long_min: int = 1440
    vel_eps: float = 0.25
    vel_cold_n: int = 30
    vel_sum_signal: bool = True  # money-sum windows next to the call count (Task 1.14 sweep)
    # Task 1.15 switch (decision 008): refused (blocked / denied) calls still count as attempts in
    # the short window's scored count; they never enter the history baseline. Default on by user
    # decision (2026-11-10, decision 008 "User decision"); False = spec.
    vel_count_attempts: bool = True
    # Amendment A1.1: how the count signal turns the short-window count into z. "poisson"
    # (default): the normal deviate of the Poisson upper tail at the key's median window count,
    # over its over-dispersion; "logz" (spec §6.4, pre-amendment): robust z of ln(1 + count).
    # The money sum is always "logz".
    vel_count_stat: VelCountStat = "poisson"
    # Novelty (§6.5)
    novelty_lru: int = 10_000
    # Novelty ramp min(1, n / novelty_full_n): 50 by user decision (2026-11-10, decision 008);
    # spec §6.5: 200.
    novelty_full_n: int = 50
    cms_width: int = 2048
    cms_depth: int = 4
    # Sequence (§6.6)
    trans_min_ctx: int = 20
    trans_smoothing: float = 0.5
    prereq_min_n: int = 50
    prereq_rate: float = 0.90  # docs/decisions/003-prereq-threshold.md (spec: 0.95)
    # Task 1.15 switch (docs/decisions/008-tier1-gate.md): ``s_prereq`` = the mined rate of the
    # missing prerequisite instead of 1.0. Default on by user decision (2026-11-10, decision 008);
    # False = spec §6.6(b).
    seq_prereq_graded: bool = True
    # Rounds (2026-12-28, opt-in). In a long session each of two alternating tools is found before
    # the other in nearly every case, and both rules then stop the first call of every new session.
    # True: a required step that itself needs this tool first, directly or through other steps, is
    # no requirement. docs/decisions/020-opt-in-profiles.md.
    seq_prereq_acyclic: bool = False
    # Lenient reads (2026-12-28, opt-in; needs cal_fixed and the kinds the tools declare). A read
    # changes nothing, but one in an unusual order, or of a record never read before, was stopped
    # like a write, and with it the look-up a write asks for. True: for a declared read the order
    # only adds to a burst of calls, and a new record id only backs up another reason, once
    # ``type_min_obs`` calls each brought a new one; far more new ones in a day than on any recent
    # day are a question of their own, also where a record has a number for a name. Every other new
    # value, how much is read and how fast is judged as before.
    # docs/decisions/020-opt-in-profiles.md.
    lenient_reads: bool = False
    # Learn per call (2026-12-28, opt-in). False: every element of a list is learned as if it were a
    # call, and a value used twice by one task as a value used again, so one approved list of fifty
    # new files makes new files ordinary, and an agent whose every task has its own branch looks as
    # if it kept to a few. True: one call is one example, what counts as used again is what a second
    # session used, and how usual something is (a new value, a look-up, a step, a new name, a text)
    # goes by how many sessions have it, however often each repeats it; one that goes on for days
    # counts once a day. Amounts, types and rates still count every call. It needs sessions that
    # end: give every task one of its own. docs/decisions/020-opt-in-profiles.md.
    learn_per_call: bool = False
    # Age discount (F6, Task 2.3): ``s_trans`` of a tool this agent has used fewer than ``age_h``
    # times is scaled by ``ω = c0[tool] / age_h`` (0 at first use, 1 from the ``age_h``-th
    # earlier use on), or by 1 once an irreversible call named it a producer (``ValidatedRecord``).
    # Prereq, flow, magnitude and novelty are never discounted. False = no change at all.
    seq_age_discount: bool = False
    age_h: int = 3
    # Read index (2026-12-25, opt-in): the sequence detector's fourth part, ``read``. A call to a
    # tool declared as a write (``ToolHint.kind``) whose argument value no declared read named
    # earlier in the session scores how often this (agent, tool, path)'s values had been read,
    # from ``prereq_min_n`` learned calls and a rate of ``prereq_rate`` on. False = no record, no
    # evidence key, no change. docs/superpowers/specs/2026-12-25-read-index-design.md.
    seq_read_index: bool = False
    # Rule block (2026-12-26, opt-in; needs learn_flagged="hold"). A call the band sends for
    # approval is blocked when it breaks a well-established read or lookup rule
    # (``trajectory.rule_block``): an unread path, or a missing id whose rate is at least
    # ``gate_flow_rate``. No score or threshold changes. False = no change at all.
    rule_block: bool = False
    # Strict rules (2026-12-27, opt-in; needs learn_flagged="hold", not ``rule_block``). An
    # ``ALLOWED`` call that breaks such a rule is never learned, however often it recurs; only an
    # approval or ``Engine.accept_order`` lets the new way in. False = no change at all.
    # docs/superpowers/specs/2026-12-27-strict-rules-design.md.
    strict_rules: bool = False
    # Refused calls (2026-12-28, opt-in). False: a stopped call counts as a step that was made and
    # has named its own target, so sending it again passes, and so does a look-up of an id that does
    # not exist. True: a refused call leaves the session as it was, and only calls that did not fail
    # make an id known. ``strict_rules`` does the first by itself and keeps its own, narrower record
    # of what was looked up. docs/decisions/020-opt-in-profiles.md.
    forget_refused: bool = False
    # First times (2026-12-28, opt-in): a field is judged by its own history, and one without a
    # history by nothing, so a target named in another argument or an amount sent as text passed.
    # True: a person is asked when an agent uses a tool or an argument for the first time, turns a
    # switch it always left as it was, or sends a text where numbers, ids, addresses or links are
    # usual; with ``strict_rules`` also when a write names nothing that was looked up although its
    # tool's calls do. Never more than asked. Needs ``hold_from_start``.
    # docs/decisions/020-opt-in-profiles.md.
    ask_first_time: bool = False
    # An agent's first uses of a tool (2026-12-28, opt-in): a score is worth as much as is known, so
    # under one fixed threshold the first uses of a tool are watched least. True: until the agent
    # has used a tool ``type_min_obs + novelty_full_n`` times, when an unseen value counts in full,
    # a person is asked from ``cal_theta0 - cal_delta`` on, where a learned threshold starts.
    # Declared reads are left out. What runs is learned as before. Needs ``hold_from_start``.
    # docs/decisions/020-opt-in-profiles.md.
    ask_while_learning: bool = False
    # Id flow (§6.7-6.8)
    flow_min_obs: int = 20
    # Task 1.4 switch (T-04): "present" = a ledger ref on the envelope or a session_ids_seen hit,
    # so ids seeded from the task input count as flowing. False = v3 (session_ids_seen only).
    flow_ledger: bool = False
    # Vital signs (F2, Task 1.5; opt-in through ``Engine(enabled=...)``, never fused: T-07).
    # Loop: exact ``call_fp`` matches in the last ``vital_w_loop`` calls (``vital_w_loop_polling``
    # for read-only + idempotent tools), retries of an errored call exempt up to ``vital_r_max``;
    # an arg-token Jaccard >= ``vital_jaccard`` is a near-duplicate. Spin: ``vital_w_spin``
    # completed calls with ``delta_i < vital_spin_di`` (T-58). Stall: ``vital_w_stall`` completed
    # calls without a new artifact, or reads with ``delta_i < vital_stall_di``.
    vital_w_loop: int = 8
    vital_w_loop_polling: int = 32
    vital_r_max: int = 3
    vital_jaccard: float = 0.9
    vital_w_spin: int = 4
    vital_spin_di: float = 0.1
    vital_w_stall: int = 6
    vital_stall_di: float = 0.3
    # Blast radius (§6.9 lexical + structural, F3 annotation terms; Task 1.7, core.blast).
    # "off": no b (``TrajectoryInfo.blast_radius`` None); "score": b on every reason and on
    # ``TrajectoryInfo``; "modulate": also decide against ``θ_eff = θ · (1 − br_k · b)``.
    # ``irreversible_b``: a write at or above this b is irreversible (F4's gate input).
    br_mode: BrMode = "off"
    br_k: float = 0.6
    irreversible_b: float = 0.6
    # Session flag window (F7 substrate, Task 2.1; core.trajectory). Every call derives flags
    # (``derive_flags``: a score counts from ``flag_min``); with ``sessions`` (T-34: it opens the
    # engine's one session gate, which later session features also open; shut = no
    # ``sess:`` records, ``TrajectoryInfo.density`` None) ``update`` records them, for every
    # outcome, in a per-session window of the last ``session_window`` calls, and ``density`` =
    # Σ of each call's highest flag weight / ``session_window`` (T-09). Every
    # ``sess_sweep_every`` records, non-halted sessions idle > ``sess_idle_ms`` are evicted; a
    # halted session is evicted only when idle > ``sess_halted_idle_ms`` and ``session_enforce``
    # is off, else never (T-15 as amended by T-51). ``prov_unresolved_weight``: the weight of an
    # ``UNRESOLVED`` flag (Task 2.2).
    sessions: bool = False
    session_window: int = 6
    flag_min: float = 0.5
    sess_idle_ms: int = 1_800_000
    sess_sweep_every: int = 4096
    sess_halted_idle_ms: int = 86_400_000
    prov_unresolved_weight: float = 0.125
    # Session verdicts (F7, Task 3.3; core.trajectory.session; T-43). Behind the session gate,
    # every call gets a verdict on the density including it: >= ``theta_halt`` -> halt (sticky
    # until ``Engine.release_session`` or, while ``session_enforce`` is off, until the record
    # is evicted after ``sess_halted_idle_ms``), >= ``theta_warn`` -> warn, else ok; shadow only
    # (reported, recorded) unless ``session_enforce`` (it also opens the session gate, T-34),
    # which blocks every call of a session already halted before it.
    theta_warn: float = 0.33
    theta_halt: float = 0.6
    session_enforce: bool = False
    # Provisional flags (F6, Task 2.2; core.trajectory.provisional). With ``provisional`` (it also
    # opens the session gate, T-34) a reversible call the bands would block is allowed with flag
    # ``PROVISIONAL`` and stays open for ``prov_ttl`` later calls of its session: consumed
    # (validated) or repeated benignly (absorbed), else ``UNRESOLVED``. From the
    # ``prov_min_calls``-th call on, unresolved mass above ``prov_budget`` of the session's scored
    # mass raises ``OFF_TRACK`` once. Irreversibility then always uses the blast radius, also
    # under ``br_mode="off"`` (T-35).
    provisional: bool = False
    prov_ttl: int = 3
    prov_budget: float = 0.25
    prov_min_calls: int = 8
    # Pre-execution gate (F4, Task 3.1; core.trajectory.gate). With ``gate`` an irreversible call
    # (irreversibility then always uses the blast radius, also under ``br_mode="off"``: T-35,
    # T-41) is checked before it executes: an id-typed value with no ledger producer on a warm
    # key whose ids flow at least ``gate_flow_rate`` of the time blocks (flag
    # ``PREREQ_MISSING``); a cold key or ``fused >= θ_eff`` escalates (``REQUIRE_APPROVAL``,
    # then the escalation stage when ``escalate`` is on). A reversible call is never blocked:
    # capped at ``REQUIRE_APPROVAL`` (or provisional, when ``provisional`` is on).
    gate: bool = False
    gate_flow_rate: float = 0.90
    # Two-tier escalation (F5, Task 3.2; core.trajectory.escalate; T-12, T-42). With ``escalate``
    # an irreversible call whose decision after the gate is ``BLOCK`` or ``REQUIRE_APPROVAL``
    # (a gate escalation or a band candidate; never a gate block) is re-scored fresh from the
    # store: the more severe of that decision and the fresh score's band stands (a confirmed
    # gate escalation is ``BLOCK`` again). Then, inside the approval band only, an injected judge
    # (``Engine(judge=...)``) may move it: score >= ``judge_block`` -> ``BLOCK``,
    # <= ``judge_allow`` -> ``ALLOW``. Irreversibility then always uses the blast radius (T-35).
    escalate: bool = False
    judge_block: float = 0.8
    judge_allow: float = 0.2
    # Verdict authority (F8, Task 3.4; core.trajectory.authority; T-14, T-44 - T-50). Every call
    # gets a maturity from the evidence counts of the scores that fused into its decision:
    # ``cold`` n < ``mat_warm_n``, ``warm`` n < ``mat_mature_n``, else ``mature`` (``bare`` when
    # the regime is ``bare``). With ``authority`` the decision is capped by it (mature -> block,
    # warm -> require_approval, cold -> allow + warn notice, bare -> allow + inform notice; F4's
    # prerequisite block in a schema regime is exempt) and a cold call gets flag ``COLD_START``.
    authority: bool = False
    mat_warm_n: int = 30
    mat_mature_n: int = 300
    # Fusion (§6.11)
    fusion_bonus: float = 0.15
    fusion_bonus_gate: float = 0.5
    reason_min: float = 0.3
    # Calibration
    cal_alpha: float = 0.005
    cal_theta0: float = 0.6
    cal_blend_n: int = 500
    cal_delta: float = 0.1
    # Task 1.15 switch (docs/decisions/008-tier1-gate.md): what the calibrator learns from a call
    # the engine itself blocked (fused >= the threshold that scored it). "none" (spec §6.8): the
    # fused score of every allowed call; "drop": nothing; "winsorize": the threshold instead of the
    # fused score, also when the call was BLOCKED with fused >= threshold (tail mass kept, value
    # not).
    cal_censor: CalCensor = "none"
    # ... applied only once the agent's calibrator holds this many scores (shadow, then censor).
    cal_censor_min_n: int = 0
    # Warm-up ceiling (2026-12-24, opt-in; needs learn_flagged="hold"). Hold starts at hold_warm_n
    # samples; before that about 3 calls scoring near 1 are enough to saturate the threshold. With a
    # value C, an ALLOWED call made before then gives the calibrator min(score, C); an APPROVED call
    # gives its real score. C is at least 1 - cal_delta, so only flagged calls are lowered. The
    # score formula and the band do not change; a lower threshold does change what is flagged later.
    # docs/superpowers/specs/2026-12-24-warm-up-ceiling-design.md. None: off.
    cal_warm_ceiling: float | None = None
    # Fixed threshold (2026-12-27, opt-in). A value is the threshold of every agent from the first
    # call on, so nothing an agent does moves it; ``cal_blend_n`` plays no part, and ``cal_theta0``
    # only where ``ask_while_learning`` sets its lower line (``cal_theta0 - cal_delta``).
    # The calibrator still counts, for ``hold_warm_n``. More than ``cal_delta``, at most 1.
    # docs/decisions/020-opt-in-profiles.md. None: each agent's own quantile, as above.
    cal_fixed: float | None = None
    # Amendment A2 (hold what the engine flags), opt-in. "all" (today): every ALLOWED or APPROVED
    # call is learned from. "hold": once the agent's calibrator is warm (hold_warm_n scores), a
    # flagged ALLOWED call is held back from the detector baselines until its pattern recurs; with
    # hold_cal="theta" the calibrator gets the threshold in place of its score. Frozen from the
    # seed-0 grid: the pre-registered fallback point of revision 2,
    # hold-theta-w500-s3-d3-m10-nid (docs/decisions/evidence/a2-gate/grid-r2.md).
    # No point met both the criterion and the adaptation-lag limit on seed 0, so none was
    # selected; these constants are the fallback rule's point. The freeze was decided after seeds
    # 1-3 had been replayed once in error (at the revision-3 constants), so it is not blind to
    # them. hold_cal_est="all" (revision 3, a later protocol amendment) was investigated and not
    # retained: docs/decisions/evidence/a2-gate/rev3-investigation/README.md. See
    # docs/decisions/011-a2-hold-flagged.md.
    # "hold" is refused at Engine start-up with cal_censor other than "none". Of the trajectory
    # switches above it runs with br_mode="score", escalate (without a judge) and sessions only;
    # the engine refuses it with every other one and with a judge. The vital detector runs with
    # it since T-30 (docs/decisions/014-hold-with-trajectory.md, 015-vital-loop-run.md).
    learn_flagged: LearnFlagged = "all"
    # What the calibrator sees for a held call: "skip" nothing, "theta" the threshold.
    hold_cal: HoldCal = "theta"
    hold_warm_n: int = 500
    # Hold from an agent's first call on (2026-12-27, opt-in; needs learn_flagged="hold" and
    # cal_fixed). Before ``hold_warm_n`` samples a flagged ALLOWED call is then learned only if
    # nothing but its new values gets it flagged: which fields bring something new every time is
    # not known yet, and a value that is held never shows it. A size, a rate or an order of calls
    # that gets a call flagged keeps it out of the baselines from the start.
    # docs/decisions/020-opt-in-profiles.md. False: every flagged call is learned until then.
    hold_from_start: bool = False
    # Hold for each reason (2026-12-28, opt-in; needs learn_flagged="hold"). A held call waits for
    # the pattern of its top hit; once that is established the call is learned in full. True: it
    # waits for the pattern of every hit that alone would get it flagged, so an accepted pattern
    # vouches for itself and for nothing that comes with it. docs/decisions/020-opt-in-profiles.md.
    hold_each_reason: bool = False
    hold_min_sessions: int = 3
    hold_min_days: int = 3
    hold_max_keys: int = 4096
    # Revision 1 (task 6a): a day counts toward hold_min_days only if the key was flagged that day
    # in >= max(1, ceil(hold_min_share * D)) distinct sessions of the agent, D = max(the agent's
    # distinct sessions on the previous day, so far today). 0.0: off (the rule above unchanged).
    hold_min_share: float = 0.10
    # Revision 2 (task 6b): a held call whose top hit is a novelty first sighting (its key new in
    # the hold table) still counts as a new value of the field's novelty record (counts only, the
    # value stays unseen), on paths typed "id": ID, "all": ID or CATEGORICAL. "off": never.
    hold_nov_count: HoldNovCount = "id"
    # Revision 3 (task 6c): what the calibrator sees for a call whose key is established. "once":
    # its fused score on the first touch of each (session, key) only. "all": every such call's
    # fused score, as for an unflagged allowed call.
    hold_cal_est: HoldCalEst = "once"

    def replace(self, **kw: Any) -> EngineConfig:
        """Return a copy with the given fields changed (``TypeError`` on unknown names)."""
        return dataclasses.replace(self, **kw)


_HOLD_FIXED: Final = {
    "learn_flagged": "hold",
    "cal_fixed": 0.95,
    "hold_from_start": True,
    "hold_each_reason": True,
    "ask_first_time": True,
    "ask_while_learning": True,
    "seq_prereq_acyclic": True,
    "lenient_reads": True,
    "forget_refused": True,
    "learn_per_call": True,
}
#: Opt-in profiles, simplest first (docs/decisions/020-opt-in-profiles.md). The default engine has
#: none of these settings.
#: "hold-fixed": a flagged call teaches only once the pattern of each of its reasons recurs (a new
#: value alone also while the agent is new), and every agent has the same threshold, which nothing
#: it does can move. A person is asked about a tool or an argument used for the first time, and
#: earlier while a tool is new. A refused or failed call makes no id known, two tools cannot require
#: each other, and a tool declared a read is stopped neither for its place in the order nor for a
#: record it never read before.
#: "strict": the same, and a write to a target nobody looked up is blocked and never learned where
#: the agent always looks first, until a person accepts the new way of working. It needs the kinds
#: the tools declare.
PROFILES: Final[Mapping[ProfileName, Mapping[str, Any]]] = MappingProxyType(
    {
        "hold-fixed": MappingProxyType(_HOLD_FIXED),
        "strict": MappingProxyType(
            {**_HOLD_FIXED, "seq_read_index": True, "rule_block": True, "strict_rules": True}
        ),
    }
)


def profile_config(name: ProfileName, **kw: Any) -> EngineConfig:
    """``EngineConfig()`` with a profile and the further fields ``kw``. A field of the profile can
    only be given its own value (``ValueError``); an unknown name is a ``KeyError``."""
    p = PROFILES[name]
    if changed := sorted(k for k, v in kw.items() if k in p and v != p[k]):
        raise ValueError(f"not the {name} profile: {changed}")
    return EngineConfig(**{**p, **kw})
