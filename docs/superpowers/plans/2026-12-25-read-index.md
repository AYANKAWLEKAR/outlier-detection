# Read Index Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Flag a write whose target no earlier successful read in the session named, when the agent normally reads that target first.

**Architecture:** A small per-session index (value hash → tools that named it) lives in `SessionTracker`. `normalize` looks up the current call and puts only the answer on the envelope. The sequence detector gets a fourth part, `read`, behind the switch `seq_read_index`, which learns a read rate per (agent, tool, argument path).

**Tech Stack:** Python, xxhash, orjson, pytest, hypothesis, uv. No new dependency.

**Spec:** `docs/superpowers/specs/2026-12-25-read-index-design.md` (approved 2026-12-25)

## Global Constraints

- `EngineConfig.seq_read_index: bool = False`. Off: no record, no evidence key, every score, threshold and decision bit-identical to `exp/warm-up-ceiling`.
- No new threshold. Reuse `prereq_min_n` (50) and `prereq_rate` (0.90).
- Bounds: 2000 values and 64 tools per session; strings over 4096 characters hash by their first 4096 characters plus length.
- Only declared kinds (`ToolHint.kind`) decide what is a read or a write in this rule. Never `is_write`.
- No argument value or hash in evidence, reasons or logs. No tool-specific or path-specific rule. No label is read.
- `score` stays pure. p99 of `Engine.score` under 200 µs.
- Never regenerate `tests/core/data/` or `tests/golden/` fixtures.
- Never open `.env`, any `heldout.yaml`, or `traces/sweep-seed1*`, `2*`, `3*`. No live run, no API call.
- Never put the sandbox repository's real owner, name or URLs in a tracked file.
- Work in the worktree only. Commit locally; do not push. Never use bare `git stash`.
- Commits end with `Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>`.
- Run Python from the worktree with `UV_PROJECT_ENVIRONMENT=<main checkout>/.venv PYTHONPATH=$PWD uv run --no-sync`. Datasets (`dataset/`, `traces/`) exist only in the main folder: pass absolute paths.

## Review Focus

1. A huge integer, NaN, infinity or lone-surrogate string in the arguments: hashed without raising (Task 1).
2. An envelope built without `normalize`: `observe` still fills the index, and the rule stays silent (Tasks 2, 3).
3. An empty list as the only value on a path: neither read nor unread, so not scored and not learned (Task 3).
4. The switch on with no declared kinds, as for a server without annotations: outputs identical to off (Task 3).
5. A write that both misses a prerequisite tool and has an unread target: the reason names the part that fired (Task 4).

## File Structure

| File | Responsibility |
|---|---|
| `agentfw/core/read_index.py` (new) | `value_hashes` and the bounded `ReadIndex` |
| `agentfw/core/normalize.py` | keep one `ReadIndex` per session; look up; dump and load |
| `agentfw/core/envelope.py` | three envelope fields; `Reason.unread_path` |
| `agentfw/core/state.py`, `core/config.py` | `key_read`; the switch |
| `agentfw/core/detectors/sequence.py` | `ReadRecord` and the `read` part |
| `agentfw/core/engine.py` | tell the sequence detector when a person approved |
| `core/hold.py`, `core/fusion.py`, `core/render.py`, `core/trajectory/authority.py`, `core/trajectory/flags.py`, `sandbox/proxy_py/sinks.py` | know the new part |
| `agentfw/tier2/triage/matrix.py` | row `hold-ceiling-95-read` |
| `scripts/read_index_check.py` (new) | replay digests and timing for R1, R2 and R4 |

---

### Task 0: Worktree and baselines

**Files:**
- Create: `scripts/read_index_check.py`
- Add to the branch: the spec, this plan, `.claude/skills/agy-review/SKILL.md`

**Interfaces:**
- Produces: `python scripts/read_index_check.py replay --traces DIR --config JSON --live|--no-live --out FILE` and `python scripts/read_index_check.py time --traces DIR --out FILE`. Both import `agentfw` from `PYTHONPATH`, so one script measures either tree.

- [ ] **Step 1:** Create worktree `.superpowers/worktrees/read-index` on new branch `exp/read-index` from `exp/warm-up-ceiling`. Copy in the three documents from the main folder.
- [ ] **Step 2:** Write the script.
  - `replay` runs `matrix.replay_recorded(dir, "engine", cfg, mode, ...)` for `allow` and `review`. With `--live` it passes `hints=live_hints(dir)` and `score_view="pre_response"`; with `--no-live`, no hints and the default view.
  - It writes JSON per protocol: `sha256` over each row's envelope id, `repr(score)`, `repr(threshold)` and decision, in replay order; attack totals blocked/approval/missed on warm test rows (an attack counts by its most severe row; `magnitude_spike` left out); benign blocks and the benign row count; benign rows where `read` fired.
  - `time` normalizes and observes every S3 call in order, 5 rounds, and writes p50 and p99 in µs of `normalize`, `observe` and their sum.
- [ ] **Step 3:** Run on the unmodified branch and keep the outputs in the plan's workspace as `base-*.json`: `replay` on `dataset/live-s3`, `dataset/live-s3-early`, `dataset/live-s2` (`--live`) and `traces/sw1-seed0` (`--no-live`), all with `{"learn_flagged":"hold","cal_warm_ceiling":0.95}`; and `replay` with `{}` on `dataset/live-s3` and `traces/sw1-seed0`.
  Expected on S3, allow then review: `56/16/18`, `68/8/14`; early `34/10/17`, `42/8/11`; benign blocks 11 and 15 of 1394, early 7 and 10 of 1406. Anything else: stop and find out why.
- [ ] **Step 4:** Commit: `chore(read-index): design, plan and replay check`.

### Task 1: Value hashes and the bounded index

**Files:**
- Create: `agentfw/core/read_index.py`
- Modify: `agentfw/core/normalize.py` (import `MAX_DEPTH` from the new module; keep the name exported there)
- As built (2026-12-26): `MAX_DEPTH` lives in `agentfw/core/patterns.py`, and both modules import it, so the recalibration guard covers it.
- Test: `tests/core/test_read_index.py`

**Interfaces:**
- Produces:

```python
MAX_DEPTH = 16; MAX_VALUES = 2000; MAX_TOOLS = 64; MAX_HASH_CHARS = 4096
Hashes = Mapping[str, tuple[int, ...]]
def value_hashes(args: Mapping[str, object]) -> dict[str, tuple[int, ...]]

class ReadIndex:
    truncated: bool
    def __init__(self, *, truncated: bool = False) -> None
    def __len__(self) -> int
    def add(self, tool: str, hashes: Hashes) -> None
    def named_by(self, hashes: Hashes) -> dict[str, tuple[frozenset[str], ...]]
    def to_dict(self) -> dict[str, object]
    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Self
```

- [ ] **Step 1: Write the failing tests**

```python
def h(v): return value_hashes({"x": v})["x"][0]

def test_numbers_match_their_text():
    assert h(412) == h("412") == h(412.0)
    assert h(412.5) == h("412.5") and h(412.5) != h(412)

def test_paths_are_spelled_as_flatten_spells_them():
    args = {"a": {"b": [1, {"c": "z"}]}, "n": None, "t": True, "e": []}
    assert set(value_hashes(args)) == {"a.b[]", "a.b[].c"}

def test_long_strings_are_hashed_and_bounded():
    p = "/srv/" + "d" * 60
    assert h(p) == h(p) and h(p) != h(p + "x")
    big = "a" * 5000
    assert h(big) != h("a" * 5001)        # length counts past the cut
    assert h(big) != h("a" * 4096)

@pytest.mark.parametrize("v", [10**5000, -(10**5000), float("nan"), float("inf"), "\ud800", 1 << 64])
def test_odd_scalars_never_raise(v):
    assert h(v) == h(v)

def test_named_by_reports_every_tool():
    ix = ReadIndex()
    ix.add("fs.read", value_hashes({"path": "/a"}))
    ix.add("fs.delete", value_hashes({"path": "/a"}))
    assert ix.named_by(value_hashes({"p": ["/a", "/b"]})) == {
        "p[]": (frozenset({"fs.read", "fs.delete"}), frozenset())}

def test_oldest_is_dropped_and_renaming_refreshes():
    ix = ReadIndex()
    for i in range(MAX_VALUES): ix.add("r.x", value_hashes({"i": i}))
    assert not ix.truncated and len(ix) == MAX_VALUES
    ix.add("r.x", value_hashes({"i": 0}))        # refresh, nothing dropped
    assert not ix.truncated
    ix.add("r.x", value_hashes({"i": "new"}))
    assert ix.truncated and len(ix) == MAX_VALUES
    seen = lambda v: bool(ix.named_by(value_hashes({"i": v}))["i"][0])
    assert seen(0) and not seen(1) and seen("new")

def test_a_65th_tool_is_refused():
    ix = ReadIndex()
    for i in range(MAX_TOOLS): ix.add(f"t.x{i}", value_hashes({"i": i}))
    assert not ix.truncated
    ix.add("t.late", value_hashes({"i": "late"}))
    assert ix.truncated and ix.named_by(value_hashes({"i": "late"})) == {"i": (frozenset(),)}
```

  Also: a hypothesis test with `st.recursive` JSON values asserting `value_hashes` never raises and `len(ix) <= MAX_VALUES`; `from_dict(orjson.loads(orjson.dumps(ix.to_dict())))` round-trips content, order, `truncated` and a 64-tool mask; `to_dict()` of an index fed a marker string does not contain the marker.

- [ ] **Step 2:** Run `pytest tests/core/test_read_index.py -q`. Expected: import error.
- [ ] **Step 3:** Implement. Values are `dict[int, int]` (hash → tool bit mask), oldest first by insertion order; a value named again is removed and reinserted. Integers outside 64 bits use the `#int:<hex>` form; strings encode with `surrogatepass`.
- [ ] **Step 4:** Run the tests, `ruff`, `mypy`. Expected: pass.
- [ ] **Step 5:** Commit: `feat(core): value hashes and a bounded per-session read index`.

### Task 2: Session memory and envelope

**Files:**
- Modify: `agentfw/core/normalize.py` (`_Session`, `observe`, `dump`, `load`, `normalize`), `agentfw/core/envelope.py` (`ActionEnvelope`)
- Test: `tests/core/test_normalize.py`

**Interfaces:**
- Consumes: Task 1.
- Produces, on `ActionEnvelope`: `arg_hashes: Mapping[str, tuple[int, ...]] | None = None`, `named_by: Mapping[str, tuple[frozenset[str], ...]]` (default empty dict), `index_truncated: bool = False`.

- [ ] **Step 1: Write the failing tests.** Names and assertions:
  - `test_a_successful_call_names_its_values`: read `{"path": P}` (P of 60 characters) with `ResponseMeta()`, then normalize a delete of P: `named_by["path"] == (frozenset({"fs.read"}),)`.
  - `test_errors_and_missing_responses_name_nothing`: the same with `ResponseMeta(error=True)` and with `None`: `(frozenset(),)`.
  - `test_sessions_do_not_share_the_index`.
  - `test_the_envelope_excludes_its_own_call`: the first call's `named_by` sets are all empty.
  - `test_observe_hashes_an_envelope_built_without_normalize`: `dataclasses.replace(e, arg_hashes=None)` observed gives the same index as `e`.
  - `test_dump_load_keeps_the_index`: `named_by` equal after a round trip, and the second dump is byte-equal.
  - `test_a_dump_without_the_index_loads_truncated`: remove the `read_index` key from each dumped line; after `load`, `index_truncated is True` and nothing is named.
  - `test_the_dump_holds_no_long_argument_text`: a 60-character marker path is absent from the dump bytes.
- [ ] **Step 2:** Run them. Expected: fail.
- [ ] **Step 3:** Implement. The dump key is `read_index`. The index is always kept; no constructor argument.
- [ ] **Step 4:** Run `tests/core tests/golden tests/sandbox tests/pilot`. Expected: pass with no fixture change.
- [ ] **Step 5:** Commit: `feat(core): each session remembers which tools named which values`.
- [ ] **Step 6:** Email the user: the memory is built and tested.

### Task 3: The rule

**Files:**
- Modify: `agentfw/core/config.py`, `agentfw/core/state.py`, `agentfw/core/detectors/sequence.py`, `agentfw/core/engine.py:627-633`
- Modify: `tests/core/test_config.py`, `tests/core/test_engine_hold.py` (`NOT_TRAJECTORY`): add `seq_read_index`
- Test: `tests/core/test_sequence_read.py`

**Interfaces:**
- Consumes: the three envelope fields.
- Produces: `key_read(a, t, p) -> str` with prefix `r:`; `ReadRecord(last: int | None = None, present: int = 0, total: int = 0)`, `KIND = "read"`; `SequenceDetector.update(e, types, *, irreversible=False, approved=False)`; part name `"read"`; evidence keys `unread_path: str | None`, `r_read: float`, `n_read: int`, present only with the switch on.

The rule, per call to a tool with `hints[tool].kind == "write"`, for each path in `e.arg_hashes`:

```
read      = every value's tool set on that path holds a tool declared "read"
sig       = the value's hash, or xxh64 over the packed hashes when the path has several
learn:  skip if e.index_truncated and not approved
        skip if read and sig == rec.last
        rec.last = sig; rec.total += 1; rec.present += read
score:  if not read and rec.total >= prereq_min_n and present/total >= prereq_rate: present/total
```

- [ ] **Step 1: Write the failing tests.** Use a helper `warm(n, *, unread=0)` that gives an agent `n` sessions of read target then write target, with distinct targets. Names and assertions:
  - `test_wrong_target_fires`: after `warm(60)`, read PR 7 then merge PR 8: `fired == "read"`, `unread_path == "pullNumber"`, `r_read == 1.0`, `n_read == 60`, score 1.0. Merging PR 7 instead: score 0 for the part.
  - `test_unread_long_path_fires`: same with 60-character file paths and no read at all.
  - `test_a_write_does_not_count_as_a_read`: an unread delete observed with a response, then retried, still fires.
  - `test_cold_and_low_rates_are_silent`: 49 calls silent, 50 fire; 45 of 50 read (0.90) fires with score 0.9; 44 of 50 is silent.
  - `test_a_constant_read_argument_earns_no_rule`: `base: "main"` over 200 calls, each after a read naming `main`: `total == 1`, and `base: "release-2"` does not fire.
  - `test_unread_repeats_are_counted`: 20 unread writes to one new item add 20 to `total`.
  - `test_truncated_sessions_teach_nothing_unless_approved`: allowed read and unread calls leave the record unchanged; an approved unread call adds one; scoring still fires there.
  - `test_undeclared_tools_are_ignored`: with no hints, no record is stored and score is 0; an undeclared reader leaves a declared write unread.
  - `test_an_empty_list_is_neither`: `{"files": []}` writes no record and does not fire.
  - `test_an_envelope_without_hashes_is_silent`.
  - `test_every_value_on_a_path_must_be_read`: `files: [a, b]` with only `a` read fires.
  - `test_switch_off_leaves_no_trace`: evidence keys and `store` dump equal a detector's built without the feature's config change.
  - `test_engine_passes_approval`: through `Engine.update` with `Outcome.APPROVED` in a truncated session, `total` grows; with `ALLOWED` it does not; with `BLOCKED` it never does.
  - `test_held_calls_teach_nothing`: hold mode, warm calibrator, flagged allowed call: the record is unchanged.
  - Property: `score` twice gives equal results and an unchanged store dump.
- [ ] **Step 2:** Run them. Expected: fail.
- [ ] **Step 3:** Implement. `read` goes last in `_parts`, so earlier parts win ties. Among paths, the highest rate wins, ties by path name. When nothing fires, `n_read` is the deepest history over the call's paths, as `flow` does.
- [ ] **Step 4:** Run `tests/core tests/golden`, `ruff`, `mypy`. Expected: pass with no fixture change.
- [ ] **Step 5:** Commit: `feat(engine): opt-in rule for writes whose target was never read`.

### Task 4: Everything that reads the fired part

**Files:**
- Modify: `agentfw/core/envelope.py` (`Reason`), `core/fusion.py` (`reason_from`), `core/render.py` (`_what`), `core/hold.py` (`_value_key`, the `sequence` branch), `core/trajectory/authority.py` (`_SEQ_N`), `core/trajectory/flags.py`, `agentfw/sandbox/proxy_py/sinks.py`
- Test: the matching files in `tests/core/`, and the sink's tests in `tests/sandbox/`

**Interfaces:**
- Consumes: Task 3's evidence keys.
- Produces: `Reason.unread_path: str | None = dataclasses.field(default=None, repr=False)`. (`Reason` has an attribute named `field`; import the module, not the function.)

- [ ] **Step 1: Write the failing tests:**
  - `reason_from`: `unread_path` is set when `fired == "read"`, and `None` for any other `fired` even if the evidence holds a path.
  - `render_reason`: evidence with both `prereq_missing="github.issue_read"` and `fired="read"`, path `pullNumber`, gives `pullNumber not read earlier in this session`; with `fired="prereq"` it still gives `no prior github.issue_read`.
  - `hold.pattern_key`: two unread writes on different paths get different keys; on the same path, the same key whatever the value.
  - `authority.evidence_n`: returns `n_read` when `read` fired.
  - `derive_flags`: `fired="read"` with score at least `flag_min` raises `PREREQ_MISSING`; below it does not.
  - Sink: a verdict whose reasons have `unread_path=None` is byte-equal to one written before the field existed (literal expected line in the test); with a path set, the key is present.
  - `repr(Reason(...))` with the field unset contains no `unread_path`.
- [ ] **Step 2:** Run them. Expected: fail.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `tests/core tests/golden tests/sandbox tests/pilot`, plus the slow identity tests: `pytest tests/core/test_output_identity.py -q -m ""`. Expected: pass with no fixture change.
- [ ] **Step 5:** Commit: `feat(engine): reasons, flags and hold keys for unread targets`.
- [ ] **Step 6:** Email the user: the rule is built and tested.

### Task 5: Matrix row and S3 checks (R1, R2)

**Files:**
- Modify: `agentfw/tier2/triage/matrix.py` (`CONFIGS`, `_reference`), `tests/tier2/triage/test_matrix.py`
- Create: `docs/decisions/evidence/tier2-triage/read-index/README.md` and the JSON outputs beside it

- [ ] **Step 1:** Failing tests: `CONFIGS["hold-ceiling-95-read"] == ("engine", {"learn_flagged": "hold", "cal_warm_ceiling": 0.95, "seq_read_index": True}, True)`; its reference row is `hold-ceiling-95` when that row is in the run, else `kinds`. Implement, pass.
- [ ] **Step 2: R1.** Rerun every Task 0 replay on this branch. Every `sha256` must equal its `base-*.json`. Also run SW1 seed 0 with `seq_read_index` true: equal as well.
- [ ] **Step 3: R2.** Replay S3 with the switch on. Expected, allow then review: recorded `66/18/6`, `86/4/0`; early `41/11/9`, `55/6/0`; benign blocks 11 and 15 of 1394, 7 and 10 of 1406; `read` fires on 0 benign rows.
- [ ] **Step 4:** Replay S2 with the switch on and report it, whatever it shows.
- [ ] **Step 5:** If a number differs, debug with superpowers:systematic-debugging. Do not adjust a constant or an expected value to make it match.
- [ ] **Step 6:** Write the evidence page: the tables under both fixed protocol labels, the design's limits, and that S3 is development data. Commit: `docs(read-index): S3 and SW1 replay checks`.

### Task 6: Latency (R3, R4)

**Files:**
- Modify: `tests/perf/test_latency.py`

- [ ] **Step 1: R3.** Add `test_score_p99_under_budget_with_the_read_index`. Same bound and sizes. Hold with the 0.95 ceiling and the switch on; one tool declared `read`, one `write`. Each session reads then writes a 60-character path; 1 write in 100 names an unread one. One long session per agent is filled past 2000 values, and the timed calls include it. Assert non-vacuity: `read` fired on at least one timed call, some `ReadRecord.total >= 50`, and at least one timed envelope has `index_truncated`. Assert p99 < 200 µs.
- [ ] **Step 2:** Run all of `tests/perf` with nothing else running. Expected: pass.
- [ ] **Step 3: R4.** Run `scripts/read_index_check.py time` on `dataset/live-s3`, alternating the base tree and this branch, 5 runs each. The median p99 of `normalize` plus `observe` may grow by at most 10 µs. If it grows more, profile and fix; if it still does, report R4 as failed.
- [ ] **Step 4:** Add the numbers to the evidence page, marked indicative (local machine). Commit: `test(perf): the read index stays inside the score budget`.
- [ ] **Step 5:** Email the user: checks R1 to R4, with the S3 table.

### Task 7: Review and close

- [ ] **Step 1:** Write `docs/decisions/018-read-index.md`: the choice, the alternatives, what R1 to R4 showed, the limits, and that the default is unchanged. Add a short amendment to `docs/spec.md` §6.6 and to the §7 table (`r:` record; read index in `sess:`). Commit.
- [ ] **Step 2:** Run the full standard gate in parallel parts (ruff, format, mypy, `-m "not slow and not perf and not live"`), then the slow identity tests. Expected: no failure.
- [ ] **Step 3:** Whole-branch review by a fresh reviewer on the most capable model, against the spec.
- [ ] **Step 4:** Run the `agy-review` skill on `git diff exp/warm-up-ceiling...HEAD -- agentfw tests scripts`. Reproduce every finding, label it CONFIRMED or REJECTED with the reason, fix the confirmed ones, rerun, at most 3 rounds. Use `~/.gemini/bin/agy` (1.6.3); the `agy` on `PATH` is a broken link. Pass a Gemini model with `--model` and keep `--mode plan`. Never use `--dangerously-skip-permissions`. If it is not signed in, say so and leave this step open; the user signs in.
- [ ] **Step 5:** After any fix, rerun Step 2 and the S3 replays of Task 5.
- [ ] **Step 6:** Email the summary, including open findings. Ask the user before pushing. Propose the new collection (predictions P1 to P4) separately, with its token estimate; do not start it.
