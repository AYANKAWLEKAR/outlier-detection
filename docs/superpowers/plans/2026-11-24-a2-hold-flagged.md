# Amendment A2 (hold what the engine flags) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Under spec §5.2 allow-all, the engine stops learning the calls it flags itself until the same
pattern has recurred in several sessions on several days. Then measure whether the amended Tier-1
criterion (spec A1.7) passes on SW1 seeds 0-3, with constants fixed on seed 0 only.

**Architecture:** There is a new opt-in mode, `EngineConfig.learn_flagged = "hold"` (default `"all"` =
today's code path, unchanged). A pure `pattern_key()` and a per-agent bounded recurrence table
(`HoldTable`, one store record per agent) live in a new module, `agentfw/core/hold.py`. `Engine.score()`
caches the decision and key, and `Engine.update()` has one narrow branch that consults the table.
Everything else (bench lag probe, seed-0 grid, evidence, docs) is measurement around that switch.

**Tech Stack:** Python 3.12, uv, pytest/hypothesis, mypy --strict, ruff, orjson, existing
`agentfw.bench` replay / gate tooling.

**Spec:** `docs/superpowers/specs/2026-11-12-allow-all-hold-flagged-design.md` (approved by the user
2026-11-16), and `docs/spec.md` §6.8 and Amendment A1 (binding; A2 amends §6.8).

## Global Constraints

- Branch `feat/a2-hold-flagged` (off `feat/tiers-0-2` @ `da2a0f5`), worktree `.superpowers/worktrees/a2`.
  SW1 datasets: `traces/` (git-ignored link to the a1 worktree's `traces/`). Never switch the main
  checkout's branch; never push or merge without the user's word.
- The gate criterion, α (`cal_alpha = 0.005`), θ0 (`cal_theta0 = 0.6`), every A1 constant, the generator
  and the datasets do not change.
- Constants of A2 are chosen on SW1 seed 0 only, by the selection rule in Task 6, written down before
  the grid runs. Seeds 1, 2 and 3 are replayed with A2 only after the constants are committed (Task 7).
- Default `learn_flagged = "all"` until Task 8's condition holds; with `"all"` every golden stays:
  `tests/golden/engine.sha256` (`2223582ecd50…`), `engine-spec-allow` (`c4042bc4…`),
  `PRE_A1_ENGINE_GOLDEN` (`f6573c61…`), CI baseline AUPRC 0.5000 / FPR@95 0.008403.
- No label is read by the engine. The pattern key holds no raw id or freetext (novelty uses its
  existing `value_hash`).
- Verbatim protocol labels beside every gate number: "spec §5.2 allow-all" and "oracle-reviewer
  approval loop (labels act as a perfect human reviewer → optimistic)". Spec A1.5 rules: both
  protocols always shown; magnitude cell only with its two companion rows; never the bare words
  "gate PASS"; never "the Tier-1 gate met".
- Adaptation-lag limit (user, 2026-11-16): at most 3 days (Task 5 defines the measurement).
- No absolute filesystem paths or personal data in committed files (public repo). Determinism,
  mypy --strict, ruff, TDD (failing test first). `./scripts/gate.sh` green at the end of every task.
- Decision record number: **011** (the trajectory branch already uses 009 and 010). The spec section
  is "Amendment A2".
- Commit trailer: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **Interleaved sessions of one agent.** A burst in session A interleaved with calls from session B
   must still count once for A. The table keys occurrences by session id, not "last session seen".
   Test in Task 3.
2. **A session that crosses midnight.** It counts as one session and adds the days it was flagged on.
   It must not establish a key alone, because `hold_min_sessions` ≥ 2 by validation. Test in Task 3.
3. **Snapshot and restore mid-run.** `dump`/`load` of the store between two calls gives the same scores
   and the same table as an uninterrupted run. Test in Task 4.
4. **Cache mismatch.** `score(a)` then `update(b)`, an unscored `update`, or a NaN fused score: `b` is
   learned exactly as today, and no held counter moves. Test in Task 4.
5. **A full table.** At `hold_max_keys` the least recently touched key is evicted, the record's size
   stays bounded, and an evicted established key starts holding again. Test in Task 3.

---

### Task 1: Config fields, validation, switch sets

**Files:**
- Modify: `agentfw/core/config.py` (new fields after `cal_censor_min_n`, a `LearnFlagged` /
  `HoldCal` Literal, `LEARN_FLAGGED_MODES`, `HOLD_CAL_MODES` in `__all__`)
- Modify: `agentfw/core/engine.py` (`Engine.__init__` validation only)
- Modify: `agentfw/bench/sweeps.py:413-426` (`PRE_A1_SWITCHES` and `SPEC_SWITCHES` gain `"learn_flagged": "all"`)
- Test: `tests/core/test_config.py`, `tests/core/test_engine.py`

**Interfaces:**
- Produces: `EngineConfig.learn_flagged: LearnFlagged = "all"` (`Literal["all", "hold"]`),
  `hold_cal: HoldCal = "skip"` (`Literal["skip", "theta"]`), `hold_warm_n: int = 500`,
  `hold_min_sessions: int = 3`, `hold_min_days: int = 2`, `hold_max_keys: int = 4096`. These
  `hold_*` values are placeholders until Task 6 freezes them; the comment says so.

- [ ] **Step 1: Write the failing tests**

```python
def test_hold_fields_default_to_todays_behaviour() -> None:
    cfg = EngineConfig()
    assert cfg.learn_flagged == "all"
    assert (cfg.hold_cal, cfg.hold_warm_n, cfg.hold_min_sessions, cfg.hold_min_days, cfg.hold_max_keys) == ("skip", 500, 3, 2, 4096)

@pytest.mark.parametrize("kw", [
    {"learn_flagged": "nope"}, {"hold_cal": "nope"},
    {"learn_flagged": "hold", "hold_min_sessions": 1},
    {"learn_flagged": "hold", "hold_min_days": 0},
    {"learn_flagged": "hold", "hold_max_keys": 0},
    {"learn_flagged": "hold", "hold_warm_n": -1},
    {"learn_flagged": "hold", "cal_censor": "drop"},   # one censoring mechanism at a time
])
def test_engine_rejects_bad_hold_config(kw: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        Engine(EngineConfig().replace(**kw))

def test_switch_sets_pin_learn_all() -> None:
    assert PRE_A1_SWITCHES["learn_flagged"] == "all"
    assert SPEC_SWITCHES["learn_flagged"] == "all"
```

- [ ] **Step 2: Run them and see them fail.** Run `uv run pytest tests/core/test_config.py tests/core/test_engine.py -k "hold or switch_sets" -q`. Expected: FAIL (`TypeError` on unknown field / `KeyError`).
- [ ] **Step 3: Implement the fields, the `Engine.__init__` checks (same style as the `cal_censor` check) and the two switch-set entries.**
- [ ] **Step 4: Run `./scripts/gate.sh`.** Expected: green, with the goldens untouched.
- [ ] **Step 5: Commit** `feat(core): learn_flagged / hold_* config fields (A2, default off)`.

### Task 2: Pattern key

**Files:**
- Create: `agentfw/core/hold.py`
- Test: `tests/core/test_hold.py`

**Interfaces:**
- Produces: `pattern_key(e: ActionEnvelope, per: Sequence[DetectorScore], cfg: EngineConfig) -> str`.
  It is pure. It picks the top score the same way `fusion.fuse` orders reasons: highest score, first
  wins ties, NaN as 0. It returns `f"{e.tool_id}|{detector}|{field or ''}|{value_key}"`, where
  `value_key` is:
  - novelty: `evidence["value_hash"]`;
  - magnitude: `"inf"` for `non_finite`, else `f"{sign}{floor(log2(1 + |observed|))}"`, prefixed
    `"bool:"` on a `type_violation`;
  - velocity: `f"{evidence['signal']}:{floor(log2(1 + window_count))}"`;
  - sequence: `f"{fired}:{x}"`, where `x` is `prereq_missing` for `prereq`, `e.prior_tools[-1]`
    (or `""`) for `trans`, and `missing_id_path` for `flow`.

  When no score is above 0 it returns `f"{e.tool_id}|none||"`.

- [ ] **Step 1: Write the failing tests** (build `DetectorScore`s directly, envelopes with `tests/factories.py`):

```python
def test_velocity_bursts_and_benign_windows_get_different_keys() -> None:
    burst = pattern_key(env, [DetectorScore("velocity", None, 0.99, {"signal": "count", "window_count": 34})], CFG)
    calm = pattern_key(env, [DetectorScore("velocity", None, 0.99, {"signal": "count", "window_count": 3})], CFG)
    assert burst != calm and burst.endswith("|count:5") and calm.endswith("|count:2")

def test_key_uses_top_score_first_on_ties_and_nan_as_zero() -> None:
    per = [DetectorScore("magnitude", "amount", float("nan"), {"observed": 9.0}),
           DetectorScore("novelty", "to", 0.8, {"value_hash": "h1"}),
           DetectorScore("sequence", None, 0.8, {"fired": "prereq", "prereq_missing": "crm.get"})]
    assert pattern_key(env, per, CFG) == f"{env.tool_id}|novelty|to|h1"

def test_magnitude_key_is_a_log2_bucket_with_sign() -> None:
    k = lambda x: pattern_key(env, [DetectorScore("magnitude", "amount", 0.9, {"observed": x})], CFG)
    assert k(100.0) == k(120.0) != k(1000.0)
    assert k(-100.0) != k(100.0)

def test_sequence_transition_key_names_previous_tool() -> None:
    e = make_env(prior_tools=("crm.get", "stripe.list"))
    s = DetectorScore("sequence", None, 0.9, {"fired": "trans"})
    assert pattern_key(e, [s], CFG).endswith("|sequence||trans:stripe.list")

def test_no_raw_value_in_novelty_key() -> None:
    s = DetectorScore("novelty", "to", 0.9, {"value_hash": "h9", "observed": "attacker@evil.example"})
    assert "evil" not in pattern_key(env, [s], CFG)
```

- [ ] **Step 2: Run them and see them fail.** Run `uv run pytest tests/core/test_hold.py -q`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement `pattern_key`.**
- [ ] **Step 4: Run them and see them pass, then run `./scripts/gate.sh`.**
- [ ] **Step 5: Commit** `feat(core): A2 pattern key`.

### Task 3: Recurrence table

**Files:**
- Modify: `agentfw/core/hold.py`, `agentfw/core/state.py` (`key_hold(a: str) -> str`, in `__all__`)
- Test: `tests/core/test_hold.py`, `tests/core/test_state.py` (round-trip)

**Interfaces:**
- Produces:
  - `@register_record class HoldRecord` with `KIND = "hold"`. It maps pattern key → per-key entry:
    - up to `hold_min_sessions` distinct session ids;
    - up to `hold_min_days` distinct days (`ts_unix_ms // 86_400_000`);
    - an `established: bool` (sticky);
    - the last-touch sequence number, for LRU order;
    - the last session ids that already gave a calibrator sample, a bounded LRU of 16.

    `to_dict` / `from_dict` are deterministic, with keys in LRU order.
  - `class HoldTable` with `__init__(self, store: StateStore, cfg: EngineConfig)` and
    `touch(self, agent: str, key: str, session_id: str, ts_unix_ms: int) -> Touch`.
  - `@dataclass(frozen=True) class Touch` with `established: bool` (after this touch) and
    `first_in_session: bool` (the first touch of this `(session, key)`).
  - Eviction: when a new key would exceed `hold_max_keys`, drop the least recently touched key.

- [ ] **Step 1: Write the failing tests**

```python
def test_burst_in_one_session_counts_once() -> None:
    t = HoldTable(DictStore(), CFG)  # hold_min_sessions=3, hold_min_days=2
    touches = [t.touch("a", "k", "s1", DAY0 + i) for i in range(34)]
    assert [x.first_in_session for x in touches] == [True] + [False] * 33
    assert not touches[-1].established

def test_established_needs_sessions_and_days() -> None:
    t = HoldTable(DictStore(), CFG)
    t.touch("a", "k", "s1", DAY0); t.touch("a", "k", "s2", DAY0)
    assert not t.touch("a", "k", "s3", DAY0).established          # 3 sessions, 1 day
    assert t.touch("a", "k", "s4", DAY0 + 86_400_000).established  # 4 sessions, 2 days

def test_interleaved_sessions_each_count_once() -> None:  # Review Focus 1
    t = HoldTable(DictStore(), CFG)
    firsts = [t.touch("a", "k", s, DAY0).first_in_session for s in ("s1", "s2", "s1", "s2", "s1")]
    assert firsts == [True, True, False, False, False]

def test_one_session_across_midnight_never_establishes() -> None:  # Review Focus 2
    t = HoldTable(DictStore(), CFG)
    assert not any(t.touch("a", "k", "s1", DAY0 + d * 86_400_000).established for d in range(5))

def test_table_is_bounded_and_evicts_lru() -> None:  # Review Focus 5
    store = DictStore(); t = HoldTable(store, CFG.replace(hold_max_keys=2))
    for s in ("s1", "s2", "s3"): t.touch("a", "old", s, DAY0)
    t.touch("a", "old", "s4", DAY0 + 86_400_000)            # established
    t.touch("a", "k2", "s1", DAY0); t.touch("a", "k3", "s1", DAY0)   # evicts "old"
    assert len(store.get(key_hold("a")).keys) == 2
    assert not t.touch("a", "old", "s9", DAY0).established

def test_hold_record_round_trips() -> None:
    ...  # dump/load a DictStore holding a HoldRecord; to_dict equal before and after
```

- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement `HoldRecord`, `HoldTable`, `Touch` and `key_hold`.**
- [ ] **Step 4: Run them and see them pass, then run `./scripts/gate.sh`.**
- [ ] **Step 5: Commit** `feat(core): A2 per-agent recurrence table`.

### Task 4: Engine hold path

**Files:**
- Modify: `agentfw/core/engine.py`. The docstring item list gains the A2 rule. `score()` caches
  `(envelope_id, fused, theta, flagged, key)`, computing `key` only when
  `learn_flagged == "hold" and flagged`. `update()` gets one branch before the learn steps.
- Modify: `agentfw/core/hold.py` if a helper is needed.
- Test: `tests/core/test_engine.py` (unit), `tests/core/test_engine_hold.py` (new, behaviour plus CI-dataset checks), `tests/sandbox/` (proxy shadow test, beside the existing proxy tests)

**Interfaces:**
- Consumes: `pattern_key` (Task 2), `HoldTable.touch` (Task 3).
- Produces:
  - `Engine.hold_stats() -> dict[str, int]` with keys `held`, `learned_established`, `learned_cold`
    and `cal_skipped_repeat`. These are process counters, not store state, so they are never in
    `state_bytes`, and `reset()` zeroes them.
  - The rule, in `update(e, outcome)`, all four conditions together:
    - `learn_flagged == "hold"`;
    - `outcome is ALLOWED`;
    - the cache is `e`'s and `flagged`;
    - `calibrator.n_scored(agent) >= hold_warm_n`.

    When they hold, compute `t = table.touch(agent, key, e.session_id, e.ts_unix_ms)`:
    - **Not `t.established`:** `velocity.observe_refused(e)`. Then, if `hold_cal == "theta"` and
      `t.first_in_session`, `calibrator.observe_censored(agent, theta)`. Return. Detectors, priors,
      type inference and the calibrator are not otherwise moved.
    - **`t.established`:** detectors, priors and inference learn as today. The calibrator observes
      `fused` only when `t.first_in_session`.

    Every other case runs today's code unchanged.

- [ ] **Step 1: Write the failing tests**

```python
HOLD = EngineConfig().replace(learn_flagged="hold", hold_warm_n=0)

def test_held_call_moves_no_baseline() -> None:
    eng = warmed_engine(HOLD)                 # helper: replays benign calls, then one spike scores flagged
    before = snapshot_except(eng, kinds={"vel", "hold"})   # dict of store rows minus velocity + hold
    res = eng.score(spike); assert res.decision in {Decision.BLOCK, Decision.REQUIRE_APPROVAL}
    eng.update(spike, Outcome.ALLOWED)
    assert snapshot_except(eng, kinds={"vel", "hold"}) == before
    assert eng.hold_stats()["held"] == 1

def test_held_call_counts_in_velocity_window() -> None: ...  # vel record's refused list grows by 1

def test_approved_cold_unscored_and_mismatched_calls_learn_as_today() -> None:  # Review Focus 4
    # For each case, rows equal those of an "all" engine fed the same sequence:
    #  APPROVED; n_scored < hold_warm_n; update() with no score(); score(a) then update(b); NaN fused.

def test_established_key_learns_detectors_and_one_cal_sample_per_session() -> None:
    # 3 sessions x 2 days of the same spike pattern, then a 10-call burst in a 4th session:
    # detectors learn the 4th session's calls; calibrator n_scored grows by 1 for that session.

def test_hold_cal_theta_adds_threshold_once_per_session() -> None: ...

def test_snapshot_restore_mid_run_matches_uninterrupted() -> None:  # Review Focus 3
    # replay CI dataset under HOLD and "allow" with a dump/load of the store at the midpoint;
    # canonical_hash equal to the uninterrupted replay.

def test_default_all_keeps_every_golden() -> None:
    # the three golden hashes and PRE_A1_ENGINE_GOLDEN are recomputed by the existing tests; this
    # test only asserts EngineConfig().learn_flagged == "all" and that GOLDENS configs carry it.

def test_review_protocol_bit_identical_under_hold() -> None:
    rows_all = replay(*ci_dataset(), make_detector("engine"), SplitSpec(), outcomes="review")
    rows_hold = replay(*ci_dataset(), make_detector("engine", cfg=HOLD.replace(hold_warm_n=500)), SplitSpec(), outcomes="review")
    assert canonical_hash(rows_hold) == canonical_hash(rows_all)

def test_proxy_shadow_holds() -> None:
    # sandbox proxy with a "hold" engine: a flagged call updated with ALLOWED increments held.
```

- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement the cache extension, the branch and `hold_stats`.**
- [ ] **Step 4: Run them and see them pass, then run `./scripts/gate.sh --full`.** Expected: green, the only xfail `test_tier1_exit[allow]`, and the goldens unchanged.
- [ ] **Step 5: Commit** `feat(core): A2 hold path for self-flagged allowed calls (default off)`.

### Task 5: Adaptation-lag probe

**Files:**
- Create: `agentfw/bench/lag_probe.py` (library + `python -m agentfw.bench.lag_probe`)
- Test: `tests/bench/test_lag_probe.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class Probe` with `name: str` (`"novelty" | "magnitude" | "velocity"`),
    `agent: str`, `tool: str`, `arg: str | None`.
  - `PROBES: tuple[Probe, ...]`:
    - novelty: `support-refunds-a`, `mail.send_email`, arg `to`, value `"ops@new-vendor.example"`;
    - magnitude: `support-refunds-b`, `stripe.create_refund`, arg `amount` × 3;
    - velocity: `support-refunds-c`, `zendesk.get_ticket`, each call followed by 2 copies 10 s
      apart. Copies get new envelope ids `"<id>-p1"` / `"-p2"`, and `seq_no` is renumbered within
      the session.
  - Constants: `START_DAY = 45` (days after the dataset's first day), `WINDOW_DAYS = 21`,
    `SESSION_SHARE = 0.3` (a session is a probe session iff
    `int(sha256(session_id).hexdigest(), 16) % 1000 < 300`), `FLAG_SHARE_MAX = 0.05`.
  - `inject(raws: Sequence[RawCall], probes: Sequence[Probe] = PROBES) -> tuple[list[RawCall], dict[str, set[str]]]`
    returns the new calls and, per probe name, the probe envelope ids.
  - `lag_days(rows: Sequence[ScoreRow], ids: set[str], start_ms: int, cal_delta: float) -> int`.
    A row is flagged iff `fused_score >= threshold - cal_delta`. Lag is the smallest probe day `d`
    such that every probe day `d..WINDOW_DAYS-1` with at least one probe call has flagged share
    `<= FLAG_SHARE_MAX`. If there is none, lag is `WINDOW_DAYS`.
  - `measure(traces: Path, cfg: EngineConfig) -> dict[str, int]`: one replay under "allow" with
    every probe injected, and the lag per probe.
  - The CLI takes `--traces DIR --overrides JSON --out FILE` and writes `{"lag": {...}, "cfg": {...}}`.

- [ ] **Step 1: Write the failing tests** (tiny dataset generated in a tmp dir from `CI_DATASET`'s config with the three agents' personas, or synthetic `RawCall`s for `inject`; `lag_days` on hand-built `ScoreRow`s):

```python
def test_inject_is_deterministic_and_touches_only_probe_sessions() -> None:
    a, ids_a = inject(RAWS); b, ids_b = inject(RAWS)
    assert a == b and ids_a == ids_b and all(ids_a.values())
    assert {r.envelope_id for r in RAWS} <= {r.envelope_id for r in a}

def test_lag_is_first_day_after_which_share_stays_low() -> None:
    rows = day_rows(flagged_share=[1.0, 1.0, 0.5, 0.0, 0.04, 0.0] + [0.0] * 15)
    assert lag_days(rows, IDS, START_MS, 0.1) == 3

def test_lag_never_settling_is_window() -> None:
    assert lag_days(day_rows(flagged_share=[1.0] * 21), IDS, START_MS, 0.1) == WINDOW_DAYS

def test_probe_agents_exist_in_sw1() -> None:  # skip with a reason if traces/sw1-seed0 is absent
    ...  # every probe's agent and tool occur in sw1-seed0 after START_DAY
```

- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement it.**
- [ ] **Step 4: Run them and see them pass. Then run `uv run python -m agentfw.bench.lag_probe --traces traces/sw1-seed0 --overrides '{}' --out results/a2-gate/lag-a1.json`** (the A1 engine, `learn_flagged="all"`) and record the three lags in the ledger. **Baseline ruling, pre-registered here:** if the A1 engine itself exceeds 3 days on a probe, the limit for that probe becomes `lag(hold) - lag(all) <= 3`. Decision 011 states this, and the absolute lags are always reported.
- [ ] **Step 5: Run `./scripts/gate.sh` and commit** `feat(bench): A2 adaptation-lag probe`.

### Task 6: Seed-0 grid and frozen constants

**Files:**
- Create: `docs/decisions/evidence/a2-gate/grid.py`, `docs/decisions/evidence/a2-gate/grid.sh`
- Create (generated, committed): `docs/decisions/evidence/a2-gate/grid.json`, `grid.md`
- Modify: `agentfw/core/config.py` (the selected `hold_*` values become the field defaults;
  `learn_flagged` stays `"all"`)
- Test: `tests/bench/test_a2_evidence.py` (grid.json well-formed; the selected point satisfies the
  rule recomputed from grid.json; config defaults equal the selected point)

**Interfaces:**
- Consumes: `gate_preview` and `replay_detector` (as `a1-gate/measure.py::cell` does), and
  `lag_probe.measure` (Task 5).
- Grid on `traces/sw1-seed0` only: `learn_flagged="hold"`, `hold_cal ∈ {"skip", "theta"}`,
  `hold_warm_n ∈ {500, 2000}`, `hold_min_sessions ∈ {3, 5}`, `hold_min_days ∈ {2, 3}`, and
  `hold_max_keys = 4096` (not swept). That is 16 points. Each point records:
  - one spec §5.2 allow-all replay: the gate cells, benign and control FPR, `failures`,
    `hold_stats()` and per-agent θ at the end of the replay;
  - one lag-probe replay.

  At most 4 processes.
- **Selection rule (fixed before the grid runs).** Eligible: `gate_preview.passed` under spec §5.2
  allow-all, and the lag limit holds on all three probes (Task 5's rule). Among eligible points, the
  lowest benign FPR wins; ties go to the smallest max lag, then to the first point in grid order.
- **If nothing is eligible:** at most two mechanism revisions, each a change to the mechanism and not
  a constant moved around the same point. Each is written into the ledger as a ruling with the
  seed-0 numbers behind it, and implemented TDD as Task 6a / 6b (same shape as Tasks 2-4). The same
  grid and rule are then rerun. Seeds 1-3 stay unreplayed with A2 throughout. If the third grid has
  no eligible point:
  - record the best point by minimum family recall among points with benign FPR ≤ 2 %;
  - freeze it as the `hold_*` defaults;
  - Task 7 still reports all seeds;
  - Task 8 does not flip the default.

- [ ] **Step 1: Write the failing evidence test** against a small fixture `grid.json` (rule recomputation, tie-breaks, no-eligible case).
- [ ] **Step 2: Implement `grid.py`** (subcommands `point`, `merge`, `select`), `grid.sh`, and a renderer that prints both protocol labels' text where relevant.
- [ ] **Step 3: Run `docs/decisions/evidence/a2-gate/grid.sh`** (background, about 32 replays). Commit `grid.json` / `grid.md`.
- [ ] **Step 4: Set the selected `hold_*` defaults in `config.py` and make the config test pin them. Run `./scripts/gate.sh --full`** (goldens unchanged, because `learn_flagged` is still `"all"`).
- [ ] **Step 5: Commit** `feat(core): freeze A2 constants from the seed-0 grid`, with the selection quoted in the body.

### Task 7: Held-out evidence, seeds 0-3

**Files:**
- Create: `docs/decisions/evidence/a2-gate/measure.py`, `run.sh` (modelled on `a1-gate/measure.py`;
  engines `a2` = `EngineConfig().replace(learn_flagged="hold")`, `a1` = `EngineConfig()`, `pre-a1` =
  `EngineConfig().replace(**PRE_A1_SWITCHES)`)
- Create (generated, committed): `matrix.json`, `matrix.md`, `lag.json`
- Test: `tests/bench/test_a2_evidence.py` (matrix.json's `a1` and `pre-a1` cells on seeds 0-2 have the
  same score hashes as `a1-gate/matrix.json`; every `review` cell of `a2` has the same score hash as
  `a1`'s on the same dataset; markdown regenerates byte-identical from matrix.json)

- [ ] **Step 1: Write the failing evidence tests.**
- [ ] **Step 2: Implement `measure.py` / `run.sh`.** `gen 3 traces/sw1-seed3` (`sw1_config(3)`) runs only in this task, after Task 6's commit.
- [ ] **Step 3: Run `run.sh`** (background). This covers seeds 0-3 and the sensitivity dataset × {a2, a1, pre-a1} × both protocols, lag for `a2` and `a1`, `hold_stats`, per-agent θ, and benign and control FPR. Each cell is replayed once, and numbers are reported as they come out.
- [ ] **Step 4: Commit** `docs(evidence): A2 gate matrix, seeds 0-3, both protocols`.

### Task 8: Default decision (conditional) and acceptance test

**Files:**
- Modify (only if the condition holds): `agentfw/core/config.py` (`learn_flagged = "hold"`),
  `tests/golden/engine.sha256` and `agentfw/bench/baseline_metrics.json` (via
  `scripts/update_golden.py`, in a commit of their own),
  `tests/acceptance/test_tier1_exit.py` (drop `_ALLOW_XFAIL`), `agentfw/bench/gate.py` (add a
  `PRE_A2_ROW = "pre-A2 engine (A1, learn_flagged=\"all\")"` companion row computed by the CLI)
- Test: the existing goldens and acceptance tests

- [ ] **Step 1: Check the condition from `matrix.json`.**
  - Under spec §5.2 allow-all, `a2` passes on seeds 1, 2 and 3.
  - Every `review` hash of `a2` equals `a1`'s.
  - The lag limit holds.

  Write the check result into the ledger.
- [ ] **Step 2 (condition holds):** flip the default; regenerate the goldens in a separate commit; remove the xfail (strict xfail would fail otherwise); add the `PRE_A2_ROW` companion and its CLI test. **(Condition fails):** change nothing in code; the xfail reason names decision 011.
- [ ] **Step 3: Run `./scripts/gate.sh --full`** and `uv run python -m agentfw.bench.ci_regress`.
- [ ] **Step 4: Commit.**

### Task 9: Spec Amendment A2, decision 011, docs

**Files:**
- Modify: `docs/spec.md`: append "Amendment A2 (2026-11-24): hold what the engine flags". It amends
  §6.8, lists the six fields with their frozen values, and states what is unchanged. The original
  text stays untouched.
- Create: `docs/decisions/011-a2-hold-flagged.md`. It covers:
  - the grid, the selection and any revisions;
  - the seed 0-3 tables under both protocols, with the A1 and pre-A1 companions and the
    sensitivity rows;
  - benign and control FPR;
  - lag (absolute, and against A1);
  - held counts;
  - the default outcome.
- Modify: `README.md` (dual-protocol table), `docs/writeup.md`, `docs/decisions/008-tier1-gate.md`
  (one pointer line to 011), and `docs/leaderboard.md` via
  `uv run python scripts/build_leaderboard.py` (full rebuild, only if the default flipped; otherwise
  unchanged, and 011 says why).
- Test: `tests/bench/test_docs_numbers.py` pins every new number to `a2-gate/matrix.json` / `grid.json`.

- [ ] **Step 1: Write the failing docs-number tests.**
- [ ] **Step 2: Write the docs.**
- [ ] **Step 3: Run `./scripts/gate.sh --full`.**
- [ ] **Step 4: Commit** `docs: spec Amendment A2, decision 011`.

### Task 10: Final verification

- [ ] **Step 1: Run `./scripts/gate.sh --full`, `uv run python -m agentfw.bench.ci_regress` and `git status`.** Expected: green, exit 0, clean. Record the counts in the ledger.
- [ ] **Step 2: Run the whole-branch review** (subagent-driven-development's final reviewer), then one fix round.
