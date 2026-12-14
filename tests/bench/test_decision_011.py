"""Decision 011 (Amendment A2, hold what the engine flags) traces to the committed seed-0 grids.

Every row of the decision's grid tables is rendered here from
``docs/decisions/evidence/a2-gate/grid-r*.json`` and must stand in the document byte for byte; the
constants table is rendered from ``EngineConfig()``. The spec A1.5 wording rules that bind decision
008 bind 011 too (both protocol labels verbatim, no unqualified gate claim, no shortened protocol
name next to a measured number). The outcome it records is checked against the code: the default
is unchanged, the frozen constants are the revision-2 fallback point, the spec §5.2 allow-all
acceptance parameter is still a strict expected failure whose reason names the decision, and the
held-out disclosure stands in the text.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import orjson
import pytest

from agentfw.bench import lag_probe
from agentfw.bench.replay import PROTOCOL_LABELS
from agentfw.core import engine, hold
from agentfw.core.config import EngineConfig
from tests.acceptance import test_tier1_exit as tier1
from tests.bench.test_docs_numbers import (
    MEASURED,
    SHORT_PROTOCOL,
    gate_scope,
    prose_units,
    unqualified_gate_claims,
)

ROOT = Path(__file__).resolve().parents[2]
DECISIONS = ROOT / "docs/decisions"
D011 = DECISIONS / "011-a2-hold-flagged.md"
EVIDENCE = DECISIONS / "evidence/a2-gate"
A1_MATRIX = DECISIONS / "evidence/a1-gate/matrix.json"

PROBES = ("novelty", "magnitude", "velocity")
GRIDS = (
    "grid-r0",
    "grid-r0-reviewref",
    "grid-r1",
    "grid-r1-reviewref",
    "grid-r2",
    "grid-r3",
)
# (grid file, point) of every engine the decision tabulates, in table order.
ALLOW_POINTS = (
    ("grid-r2", "a1"),
    ("grid-r0", "hold-skip-w500-s3-d2"),
    ("grid-r2", "hold-theta-w500-s3-d2-m05-nid"),
    ("grid-r2", "hold-theta-w500-s3-d3-m10-nid"),
    ("grid-r3", "hold-theta-w500-s3-d2-m05-nid-ca"),
)
REVIEW_POINTS = (("grid-r2", "a1-review"),)
FROZEN = "hold-theta-w500-s3-d3-m10-nid"
REV3 = "hold-theta-w500-s3-d2-m05-nid-ca"
HOLD_FIELDS = (
    "learn_flagged",
    "hold_cal",
    "hold_warm_n",
    "hold_min_sessions",
    "hold_min_days",
    "hold_max_keys",
    "hold_min_share",
    "hold_nov_count",
    "hold_cal_est",
)


# Counts that start a sentence in 011 are spelled out; a count with no entry here raises KeyError.
NUMBER_WORDS = dict(
    enumerate(
        ("Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten")
    )
)


def _grid(name: str) -> dict[str, Any]:
    g: dict[str, Any] = orjson.loads((EVIDENCE / f"{name}.json").read_bytes())
    return g


def _text() -> str:
    return D011.read_text()


def _flat() -> str:
    """The document with whitespace collapsed, so a wrapped sentence is one string."""
    return " ".join(_text().split())


def _pt(grid: str, name: str) -> dict[str, Any]:
    p: dict[str, Any] = _grid(grid)["points"][name]
    return p


def _pct(x: float) -> str:
    return f"{100 * x:.2f} %"


def _limit(ref_lag: dict[str, int]) -> dict[str, int]:
    """The plan's rule: 3 days, or the reference engine's own lag plus 3 when that exceeds 3."""
    return {p: 3 if ref_lag[p] <= 3 else ref_lag[p] + 3 for p in PROBES}


def _criterion_points(grid: str) -> dict[str, dict[str, Any]]:
    return {n: p for n, p in _grid(grid)["points"].items() if n.startswith("hold") and p["passed"]}


def _eligible(grid: str, stat: str, reference: str) -> list[str]:
    """Hold points of ``grid`` meeting the criterion and the lag limit, for one lag statistic
    (``lag`` = R10, ``lag_r8``) and one reference point."""
    lim = _limit(_pt(grid, reference)[stat])
    return [
        n for n, p in _criterion_points(grid).items() if all(p[stat][k] <= lim[k] for k in PROBES)
    ]


def _table_block(text: str, first_row: str) -> tuple[list[str], str]:
    """The table around ``first_row`` (the contiguous run of lines starting with ``|``) and the
    paragraph that introduces it, whitespace collapsed."""
    lines = text.splitlines()
    i = lines.index(first_row)
    lo = hi = i
    while lo > 0 and lines[lo - 1].startswith("|"):
        lo -= 1
    while hi + 1 < len(lines) and lines[hi + 1].startswith("|"):
        hi += 1
    intro = "\n".join(lines[:lo]).rstrip().rsplit("\n\n", 1)[-1]
    return lines[lo : hi + 1], " ".join(intro.split())


def _three(d: dict[str, int]) -> str:
    return " / ".join(str(d[p]) for p in PROBES)


def grid_row(name: str) -> str:
    """One revision's outcome: how many hold points met the criterion, the lag limit, and both."""
    g = _grid(name)
    lim: dict[str, int] = g["lag_limit"]
    hold = [p for n, p in g["points"].items() if n.startswith("hold")]
    crit = [p for p in hold if p["passed"]]
    lag_ok = [p for p in hold if all(p["lag"][k] <= lim[k] for k in PROBES)]
    both = [p for p in crit if p in lag_ok]
    assert g["selected"] is None, name
    return (
        f"| `{name}` | `{g['lag_reference']}` | {_three(lim)} | {len(hold)} | {len(crit)} "
        f"| {len(lag_ok)} | {len(both)} | none | `{g['fallback']}` |"
    )


def point_row(grid: str, name: str) -> str:
    """One engine on seed 0: criterion, FPRs, lowest family recall, both lag statistics, counts."""
    p = _grid(grid)["points"][name]
    fam, c = min(p["cells"].items(), key=lambda kv: (kv[1]["recall"], kv[0]))
    hs = p["hold_stats"]
    return (
        f"| `{name}` | {'met' if p['passed'] else 'not met'} | {p['benign_fpr']:.2%} "
        f"| {p['control_fpr']:.2%} | {c['recall']:.3f} ({c['n_detected']}/{c['n_total']} {fam}) "
        f"| {_three(p['lag'])} | {_three(p['lag_r8'])} | {hs['held']} "
        f"| {hs['learned_established']} |"
    )


def _fmt(v: object) -> str:
    if isinstance(v, str):
        return f'`"{v}"`'
    if isinstance(v, float):
        return f"`{v:.2f}`"
    return f"`{v}`"


def constant_row(field: str) -> str:
    return f"| `{field}` | {_fmt(getattr(EngineConfig(), field))} |"


def test_011_is_the_only_decision_file_the_config_comment_can_mean() -> None:
    assert [p.name for p in DECISIONS.glob("011*.md")] == [D011.name]
    assert f"docs/decisions/{D011.name}" in (ROOT / "agentfw/core/config.py").read_text()


def _config_a2_comment() -> str:
    """The comment block above ``learn_flagged`` in ``config.py``, whitespace collapsed."""
    src = (ROOT / "agentfw/core/config.py").read_text()
    block = src[src.index("# Amendment A2 (hold what") : src.index("learn_flagged: LearnFlagged")]
    return " ".join(ln.strip().lstrip("#").strip() for ln in block.splitlines())


def test_config_comment_states_what_grid_r2_shows() -> None:
    """The comment that says where the frozen constants come from agrees with ``grid-r2.json``:
    some hold points met the criterion, some the lag limit, none both, so none was selected; it
    names the outcome, not the engine's decision, as what is learned; and it discloses that the
    freeze followed the replay of seeds 1-3."""
    g = _grid("grid-r2")
    lim: dict[str, int] = g["lag_limit"]
    hold_pts = [p for n, p in g["points"].items() if n.startswith("hold")]
    crit = [p for p in hold_pts if p["passed"]]
    lag_ok = [p for p in hold_pts if all(p["lag"][k] <= lim[k] for k in PROBES)]
    assert crit and lag_ok and not [p for p in crit if p in lag_ok]
    assert g["selected"] is None
    c = _config_a2_comment()
    assert "No point met the adaptation-lag limit" not in c
    assert "No point met both the criterion and the adaptation-lag limit on seed 0" in c
    assert "every ALLOWED or APPROVED call is learned from" in c
    assert "does not block" not in c
    assert 'with hold_cal="theta" the calibrator gets the threshold' in c
    assert "after seeds 1-3 had been replayed once in error" in c


def test_011_carries_both_protocol_labels_verbatim() -> None:
    text = _text()
    assert PROTOCOL_LABELS["allow"] in text
    assert PROTOCOL_LABELS["review"] in text


def test_011_never_claims_the_gate_is_met_unqualified() -> None:
    text = _text()
    assert unqualified_gate_claims(text) == []
    assert "gate PASS" not in text


def test_011_measured_numbers_name_the_protocol_by_its_verbatim_label() -> None:
    """Spec A1.5 rule 1, as for decision 008."""
    bad = []
    for unit in prose_units(_text()):
        rest = unit.replace(PROTOCOL_LABELS["allow"], "").replace(PROTOCOL_LABELS["review"], "")
        if MEASURED.search(rest) and SHORT_PROTOCOL.search(rest):
            bad.append(unit)
    assert bad == []


EVIDENCE_DOCS = (
    "EXPERIMENT-LOG.md",
    "tdd-plan.md",
    "rev3-investigation/README.md",
    "in-pattern-evidence/README.md",
)


@pytest.mark.parametrize("name", EVIDENCE_DOCS)
def test_a2_evidence_docs_follow_the_protocol_wording_rules(name: str) -> None:
    """Spec A1.5 rule 1 and the gate-claim rule, as for 008 and 011, in the A2 evidence documents
    011 sends its readers to: a paragraph or list item that quotes a measured share or rate (a
    decimal such as 0.95, or a percentage: what ``MEASURED`` matches) names the protocol by its
    verbatim label only, and no paragraph claims the gate is met unqualified. Counts and days
    ("12 days") are not matched, so those are checked by reading, not by this test."""
    text = (EVIDENCE / name).read_text()
    bad = []
    for unit in prose_units(text):
        rest = unit.replace(PROTOCOL_LABELS["allow"], "").replace(PROTOCOL_LABELS["review"], "")
        if MEASURED.search(rest) and SHORT_PROTOCOL.search(rest):
            bad.append(unit)
    assert bad == []
    assert unqualified_gate_claims(text) == []
    assert "gate PASS" not in text


def test_011_holds_no_absolute_paths_or_addresses() -> None:
    text = _text()
    assert not re.search(r"(?<![\w.])/(Users|home|private|tmp)/", text)
    assert "~/" not in text
    assert not re.search(r"[\w.+-]+@[\w-]+\.\w+", text)


@pytest.mark.parametrize("name", GRIDS)
def test_011_grid_outcome_rows_are_the_grid_json(name: str) -> None:
    assert grid_row(name) in _text()


@pytest.mark.parametrize(("grid", "name"), [*ALLOW_POINTS, *REVIEW_POINTS])
def test_011_point_rows_are_the_grid_json(grid: str, name: str) -> None:
    assert point_row(grid, name) in _text()


def test_011_point_tables_keep_the_two_protocols_apart() -> None:
    """Each point table is introduced by the label of the protocol its rows were replayed under,
    and holds exactly the rows of that protocol."""
    text = _text()
    allow, review = PROTOCOL_LABELS["allow"], PROTOCOL_LABELS["review"]
    for points, label, other in ((ALLOW_POINTS, allow, review), (REVIEW_POINTS, review, allow)):
        rows = [point_row(grid, name) for grid, name in points]
        for grid, name in points:
            assert _pt(grid, name)["protocol"] == label
        block, intro = _table_block(text, rows[0])
        assert block[2:] == rows, label  # after the header and the rule line
        assert label in intro, label
        assert other not in intro, label
        assert "not gate results" in intro or "selection-seed measurement" in intro, label


def test_011_quotes_no_fraction_that_is_not_a_tabulated_cell() -> None:
    """Every ``n/N`` in the text, table or prose, is a recall cell of a tabulated point."""
    cells = {
        f"{c['n_detected']}/{c['n_total']}"
        for grid, name in (*ALLOW_POINTS, *REVIEW_POINTS)
        for c in _pt(grid, name)["cells"].values()
    }
    quoted = re.findall(r"(?<![\w/])\d+/\d+(?![\w/])", _text())
    assert len(quoted) >= len(ALLOW_POINTS) + len(REVIEW_POINTS)
    assert [q for q in quoted if q not in cells] == []


def test_011_prose_numbers_are_the_grid_json() -> None:
    """The sentences that carry a measured number outside the tables, rendered from the JSON."""
    text = _flat()
    a1, review, frozen = _pt("grid-r2", "a1"), _pt("grid-r2", "a1-review"), _pt("grid-r2", FROZEN)
    env = orjson.loads(A1_MATRIX.read_bytes())["counts"]["0"]["envelopes"]
    hs = frozen["hold_stats"]

    def low(p: dict[str, Any]) -> float:
        return min(float(c["recall"]) for c in p["cells"].values())

    r2 = _criterion_points("grid-r2")
    twin = "hold-theta-w500-s5-d3-m10-nid"
    costly = sorted(r2, key=lambda n: (r2[n]["control_fpr"], r2[n]["benign_fpr"]))[-2:]
    assert sorted(costly) == sorted([FROZEN, twin])
    assert sorted(sorted(r2, key=lambda n: r2[n]["benign_fpr"])[-2:]) == sorted([FROZEN, twin])
    base = _pt("grid-r2", "hold-theta-w500-s3-d2-m05-nid")
    vel, vel_base = frozen["cells"]["velocity_burst"], base["cells"]["velocity_burst"]
    totals = {sum(c["n_detected"] for c in p["cells"].values()) for p in (frozen, base)}
    assert len(totals) == 1
    others = [p["control_fpr"] for n, p in r2.items() if n not in costly]
    novel = {n: p["cells"]["novel_target"] for n, p in r2.items()}
    lower = {c["n_detected"] for n, c in novel.items() if n not in costly}
    assert len(lower) == 1
    best = {
        g: min(p["lag"]["velocity"] for n, p in _criterion_points(g).items() if n != FROZEN)
        for g in ("grid-r2", "grid-r3")
    }
    cap = math.ceil(EngineConfig().hold_min_share * hold._DAY_SESSIONS)
    expected = [
        f"lowest gated family is at {low(frozen):.3f}; the default engine's is at {low(a1):.3f}",
        f"Benign FPR rises from {_pct(a1['benign_fpr'])} to {_pct(frozen['benign_fpr'])}",
        f"Control FPR rises from {_pct(a1['control_fpr'])} to {_pct(frozen['control_fpr'])}",
        f"{NUMBER_WORDS[len(r2)]} points of `grid-r2` meet it",
        f"control FPR between {_pct(min(others))} and {_pct(max(others))}",
        f"({novel[FROZEN]['n_detected']} against {lower.pop()} of {novel[FROZEN]['n_total']})",
        f"({vel['n_detected']} against {vel_base['n_detected']} of {vel['n_total']})",
        f"both detect {totals.pop()} attacks in the six gated families",
        f"{round(100 * hs['held'] / env)} % of all calls are held** ({hs['held']:,} of {env:,})",
        f"{hs['learned_established']:,} flagged calls were learned through an accepted key, and "
        f"{hs['learned_cold']} flagged calls were learned before the calibrator was warm",
        f"flagged allowed calls are learned ({hs['learned_cold']} on seed 0)",
        f"number of calls held out of the {env:,} in the dataset",
        f"SW1 seed 0 (`{frozen['dataset_sha']}`)",
        f"(`a1`) has lags {_three(a1['lag_r8'])}, which gives the limits "
        f"{_three(_limit(a1['lag_r8']))}",
        f"Its lags became {_three(a1['lag'])}, so the call-rate limit fell from "
        f"{_limit(a1['lag_r8'])['velocity']} days to {_limit(a1['lag'])['velocity']}",
        f"(`a1-review`, {_three(review['lag'])}), which gives the limits "
        f"{_three(_grid('grid-r2')['lag_limit'])}",
        f"the limits would be {_three(_limit(review['lag_r8']))}",
        f"the best need {best['grid-r2']} days (`grid-r2`) and {best['grid-r3']} days (`grid-r3`)",
        f"does not recover on the call-rate probe in {frozen['lag']['velocity']} days",
        f"({cap} at the frozen share and the cap)",
    ]
    assert _limit(review["lag"]) == _grid("grid-r2")["lag_limit"]
    assert [e for e in expected if e not in text] == []


def test_011_eligibility_statements_hold_for_both_lag_statistics() -> None:
    """R10: nothing eligible against either reference, in any grid. R8: nothing with the ``a1``
    reference; with ``a1-review``, two ``grid-r3`` points, revision 3 among them."""
    text = _flat()
    grids = ("grid-r0-reviewref", "grid-r1-reviewref", "grid-r2", "grid-r3")
    for g in grids:
        for ref in ("a1", "a1-review"):
            assert _eligible(g, "lag", ref) == [], (g, ref)
        assert _eligible(g, "lag_r8", "a1") == [], g
    for g in grids[:3]:
        assert _eligible(g, "lag_r8", "a1-review") == [], g
    r8 = _eligible("grid-r3", "lag_r8", "a1-review")
    assert len(r8) == 2 and REV3 in r8
    assert "Against either reference, no hold point met the criterion and the lag limit" in text
    assert "With the `a1` reference no point is eligible either" in text
    assert "two `grid-r3` points, revision 3 among them, would be eligible" in text


def test_011_numbers_taken_from_other_records_stand_in_them() -> None:
    """Three counts that come from prose records, not JSON: each is in its source as quoted."""
    text = _flat()
    rev3 = " ".join((EVIDENCE / "rev3-investigation/README.md").read_text().split())
    inpat = " ".join((EVIDENCE / "in-pattern-evidence/README.md").read_text().split())
    plan = (EVIDENCE / "tdd-plan.md").read_text()
    assert "690 attack-labelled calls" in rev3 and "690 attack-labelled calls" in text
    assert "29 features" in inpat and "29 enumerated features" in text
    unit = re.search(r"\| unit-level expected failures \(`tests/core`\) \| \d+ \| (\d+):", plan)
    replay = re.search(r"\| replay-level expected failures \(`tests/a2`\) \| \d+ \| (\d+),", plan)
    assert unit and replay
    assert f"({replay.group(1)} at replay level, {unit.group(1)} at unit level)" in text


@pytest.mark.parametrize("field", HOLD_FIELDS)
def test_011_constants_table_is_the_config_defaults(field: str) -> None:
    assert constant_row(field) in _text()


def test_011_records_the_outcome_the_code_has() -> None:
    """Default unchanged; frozen candidate = revision 2's fallback; revision 3 on record only."""
    text = _text()
    cfg = EngineConfig()
    assert cfg.learn_flagged == "all"
    assert 'The default stays `learn_flagged="all"`' in text
    r2 = _grid("grid-r2")
    assert r2["fallback"] == FROZEN and r2["selected"] is None
    for field, value in r2["points"][FROZEN]["overrides"].items():
        if field != "learn_flagged":
            assert getattr(cfg, field) == value, field
    assert _grid("grid-r3")["fallback"] == REV3
    assert cfg.hold_cal_est == "once"
    assert _grid("grid-r3")["points"][REV3]["overrides"]["hold_cal_est"] == "all"


def test_011_discloses_the_held_out_replay_and_what_it_costs() -> None:
    text = _flat()
    assert "Seeds 1, 2 and 3 were replayed" in text
    assert "no longer unseen" in text
    assert "fresh seeds" in text
    assert "No held-out result exists for the frozen candidate" in text
    assert "The results matrix was not produced" in text
    assert not (EVIDENCE / "matrix.md").exists()  # else the disclosure above is out of date
    assert "now say that no matrix was produced" in text
    assert "still point" not in text and "stale `matrix.md`" not in text
    for g in GRIDS:  # the re-rendered headers no longer promise a matrix
        md = (EVIDENCE / f"{g}.md").read_text()
        assert "matrix.md" not in md and "No results matrix was produced" in md, g
    assert "A2_SEEDS_1_3_NO_LONGER_HELD_OUT" in (EVIDENCE / "run.sh").read_text()


def test_the_allow_all_acceptance_parameter_still_fails_and_names_011() -> None:
    mark = tier1._ALLOW_XFAIL.mark
    assert mark.name == "xfail" and mark.kwargs["strict"] is True
    assert mark.kwargs["raises"] is AssertionError
    marks: list[pytest.Mark] = vars(tier1.test_tier1_exit)["pytestmark"]
    [param] = [m for m in marks if m.name == "parametrize"]
    [allow] = [p for p in param.args[1] if getattr(p, "values", None) == ("allow",)]
    assert tier1._ALLOW_XFAIL in allow.marks
    assert D011.name in mark.kwargs["reason"]
    assert "008-tier1-gate.md" in mark.kwargs["reason"]


def test_008_status_header_points_to_011() -> None:
    header = gate_scope("008").split("\n## Amendment A1 (2026-11-11)\n")[0]
    assert D011.name in header


def test_011_amount_probe_lag_carries_no_adaptation_information() -> None:
    """The lag section's amount-probe sentence, checked on every point of every committed grid
    (the references included) from the stored per-day counts: R10 lag 0 (recomputed, and as
    stored), the first pooled window not significantly above the bare control share, and no window
    significantly above the control share plus the margin."""
    text = _flat()
    for g in GRIDS:
        for name, p in _grid(g)["points"].items():
            d = p["lag_detail"]["magnitude"]
            n, f, c = d["probe_n"], d["probe_flagged"], d["control"]["share"]
            assert p["lag"]["magnitude"] == 0, (g, name)
            assert lag_probe.lag_from_counts(n, f, c) == 0, (g, name)
            onset_n, onset_f = sum(n[:3]), sum(f[:3])
            assert onset_n > 0, (g, name)
            assert lag_probe.binom_sf(onset_f, onset_n, c) > lag_probe.ALPHA_SETTLE, (g, name)
            margin = min(1.0, c + lag_probe.FLAG_SHARE_MAX)
            for k in range(lag_probe.WINDOW_DAYS - 2):
                wn, wf = sum(n[k : k + 3]), sum(f[k : k + 3])
                assert not wn or lag_probe.binom_sf(wf, wn, margin) > lag_probe.ALPHA_SETTLE
    assert (
        "On every point of every committed grid, the `a1` and `a1-review` references included, "
        "its R10 lag is 0, its first pooled window (probe days 0 to 2) is not significantly above "
        f"its control share (binomial tail above {lag_probe.ALPHA_SETTLE}, without the "
        f"{round(100 * lag_probe.FLAG_SHARE_MAX)} % margin), and no window is significantly above "
        f"the control share plus {round(100 * lag_probe.FLAG_SHARE_MAX)} %"
    ) in text
    assert 'the statistic cannot tell "settled from day 0" from "never flagged"' in text


def test_011_states_the_day_and_share_rule_limits_and_their_tests() -> None:
    """Open failures 11-14: each limit is stated, every number in it comes from the code, and
    every test it cites exists in the file it names."""
    text = _flat()
    share = EngineConfig().hold_min_share
    cap = math.ceil(share * hold._DAY_SESSIONS)
    alone = max(d for d in range(1, 100) if max(1, math.ceil(share * d)) == 1)
    assert (
        f"up to the {hold._DAY_SESSIONS} cap, and a day then qualifies only with {cap} flagged "
        "sessions"
    ) in text
    for needle in (
        "the denominator is the sessions seen so far that day",
        f"flagged in any one of the day's first {alone} sessions qualifies the day alone",
        "reachable in ordinary operation",
        "trusts the envelope's `ts_unix_ms` and `session_id`",
        "reachable only by a caller that controls the envelope",
        "That guard does not remove the forward-dated cases, and it makes the second one stricter",
        "until the clock reaches that day at most that one day can qualify for any key",
        "This fails closed",
        "which has one slot",
        "`hold_stats()` counts as `learned_unscored` those of them that a fresh score flags",
        "The calls are still learned in full",
        "The count is not a bound on missed holds",
        "its amount never enters the windowed money sum",
        "the novelty key names only the first unseen value",
    ):
        assert needle in text, needle
    cited = re.findall(r"`(tests/[\w/]+\.py)::(\w+)`", _text())
    assert len(cited) >= 5
    for path, test in cited:
        assert f"def {test}(" in (ROOT / path).read_text(), (path, test)


def test_011_records_the_two_code_changes_made_after_the_final_review() -> None:
    """The day guard and the ``learned_unscored`` counter (2026-11-30) are disclosed as a change
    of the hold code after the freeze, are no longer listed as owed, and what they leave open is
    still stated."""
    text = _flat()
    log = (EVIDENCE / "EXPERIMENT-LOG.md").read_text()
    assert "learned_unscored" in engine._HOLD_STATS
    assert "| D22 | 2026-11-30 |" in log
    for needle in (
        "Amended 2026-11-30",
        "**The hold code changed after the freeze and the final review.**",
        "(`EXPERIMENT-LOG.md` D22)",
        "A touch dated before the agent's current day counts toward the current day",
        "With the share at 0 there is no daily counter, and a touch's day is taken from the "
        "envelope as supplied",
        "The grids were not run again: every other point was measured with the earlier code",
        "A rule that does not trust the envelope's timestamp (open failure 12)",
        "The guard changes one documented case, the far-future timestamp of open failure 12",
        "its table of counters does not list the new one",
        "The minor findings of the final whole-branch review that were parked, not fixed",
    ):
        assert needle in text, needle
    for gone in (
        "The fix is owed",
        "A count of flagged calls learned without their own score",
        "counts none of these",
        "upper bound on missed holds",
        "cannot see that holding did not happen",
    ):
        assert gone not in text, gone


def test_frozen_point_replayed_with_the_changed_code_is_its_grid_r2_entry() -> None:
    """The one replay made after the two code changes (seed 0, the frozen point, same script):
    every field equals the committed grid-r2 entry, the new counter apart, which reads 0."""
    after = orjson.loads((EVIDENCE / "post-fix-check" / f"{FROZEN}.json").read_bytes())
    before = _pt("grid-r2", FROZEN)
    assert set(after) == set(before)
    for field in sorted(set(after) - {"hold_stats"}):
        assert after[field] == before[field], field
    assert after["hold_stats"] == {**before["hold_stats"], "learned_unscored": 0}
    assert "learned_unscored" not in before["hold_stats"]
    text = _flat()
    assert "every field of its `grid-r2.json` entry is reproduced exactly" in text
    assert "`learned_unscored` reads 0 there" in text
    assert "`evidence/a2-gate/post-fix-check/`" in text


def test_011_names_the_refreeze_among_the_choices_after_the_held_out_replay() -> None:
    text = _flat()
    log = (EVIDENCE / "EXPERIMENT-LOG.md").read_text()
    assert "| D13 |" in log
    assert "(`EXPERIMENT-LOG.md` D13) at the user's instruction" in text
    # "R15" is a ruling of the working ledger, which is not committed: the record cites D13 only
    assert "ruling R15" not in text and "ruling R15" not in log
