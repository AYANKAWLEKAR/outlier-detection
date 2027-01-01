"""Spec Amendment A2 (``docs/spec.md``) describes the opt-in hold switch as the code has it.

The amendment is appended: the spec text before it is pinned by hash. Its configuration table is
rendered from ``EngineConfig()``, the bounds and names it quotes are read from the code, every test
it cites exists, and the A1.5 wording rules that bind the decision records bind it too. It records
no gate result: the outcome it points to is decision 011's.
"""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path

import pytest

from agentfw.bench import confirm
from agentfw.bench.replay import PROTOCOL_LABELS
from agentfw.core import config as cfgmod
from agentfw.core import engine, hold
from agentfw.core.config import EngineConfig
from agentfw.core.state import key_hold
from tests.bench.test_docs_numbers import (
    MEASURED,
    SHORT_PROTOCOL,
    prose_units,
    unqualified_gate_claims,
)

ROOT = Path(__file__).resolve().parents[2]
SPEC = ROOT / "docs/spec.md"
D011 = ROOT / "docs/decisions/011-a2-hold-flagged.md"
HEAD = "\n## Amendment A2 (2026-12-01): hold what the engine flags (optional, default unchanged)\n"
NEXT = "\n## Amendment A3 (2026-12-26): read index (optional, default unchanged)\n"
A4 = "\n## Amendment A4 (2026-12-27): rule block (optional, default unchanged)\n"
A5 = (
    "\n## Amendment A5 (2026-12-27): strict rules and a fixed threshold "
    "(optional, default unchanged)\n"
)
LAST = "\n## Amendment A6 (2026-12-28): which configuration may close Tier 1 (default unchanged)\n"
# sha256 of docs/spec.md as it stood before Amendment A2 was appended (§1-§10 and Amendment A1)
BEFORE_A2 = "8b5880e65a2139ec46e2445d39fe2184056414a15079af08378b0785fe99a832"
# field -> the "other values" cell of the configuration table
OTHER_VALUES = {
    "learn_flagged": '`"hold"`',
    "hold_cal": '`"skip"`',
    "hold_warm_n": "any integer ≥ 0",
    "hold_min_sessions": "any integer ≥ 2",
    "hold_min_days": "any integer ≥ 1",
    "hold_max_keys": "any integer ≥ 1",
    "hold_min_share": "0 to 1; 0 turns the share rule off",
    "hold_nov_count": '`"off"`, `"all"`',
    "hold_cal_est": '`"all"`',
}


def _a2() -> str:
    text = SPEC.read_text()
    assert text.count(HEAD) == 1
    assert text.count(NEXT) == 1
    return text.split(HEAD)[1].split(NEXT)[0]


def _flat() -> str:
    return " ".join(_a2().split())


def _fmt(v: object) -> str:
    return f'`"{v}"`' if isinstance(v, str) else f"`{v}`"


def test_spec_text_before_a2_is_unchanged() -> None:
    before = SPEC.read_text().split(HEAD)[0]
    assert hashlib.sha256(before.encode()).hexdigest() == BEFORE_A2
    assert _a2().count("\n## ") == 0  # A3 follows A2 directly
    a3, rest = SPEC.read_text().split(NEXT)[1].split(A4)
    a4, rest = rest.split(A5)
    a5, a6 = rest.split(LAST)
    for text in (a3, a4, a5, a6):  # one directly after the other, A6 last
        assert text.count("\n## ") == 0


def test_a2_status_says_optional_and_the_default_is_unchanged() -> None:
    assert EngineConfig().learn_flagged == "all"
    text = _flat()
    for needle in (
        "Status: **optional and experimental. The default engine is unchanged.**",
        '`learn_flagged` defaults to `"all"`',
        "It is not claimed to be poisoning-safe, and it is not recommended for use",
        "This section records no gate result",
        "`docs/decisions/011-a2-hold-flagged.md`",
    ):
        assert needle in text, needle


@pytest.mark.parametrize("field", sorted(OTHER_VALUES))
def test_a2_configuration_table_is_the_config(field: str) -> None:
    row = f"| `{field}` | {_fmt(getattr(EngineConfig(), field))} | {OTHER_VALUES[field]} |"
    assert row in _a2(), row


def test_a2_configuration_table_lists_every_mode_the_code_accepts() -> None:
    modes = {
        "learn_flagged": cfgmod.LEARN_FLAGGED_MODES,
        "hold_cal": cfgmod.HOLD_CAL_MODES,
        "hold_nov_count": cfgmod.HOLD_NOV_COUNT_MODES,
        "hold_cal_est": cfgmod.HOLD_CAL_EST_MODES,
    }
    for field, accepted in modes.items():
        default = getattr(EngineConfig(), field)
        others = ", ".join(f'`"{m}"`' for m in accepted if m != default)
        assert OTHER_VALUES[field] == others, field
    hold_fields = {f for f in EngineConfig.__dataclass_fields__ if f.startswith("hold_")}
    of_a5 = {"hold_from_start", "hold_each_reason"}
    assert hold_fields - of_a5 | {"learn_flagged"} == set(OTHER_VALUES)


def test_the_spec_describes_every_setting_of_the_profiles() -> None:
    """Amendments A2 to A5 do; A5's table of the profiles is ``config.PROFILES``."""
    text, table = SPEC.read_text().split(HEAD)[1].split("### A5.8 Two named profiles")
    fixed, strict = (set(p) for p in cfgmod.PROFILES.values())
    for field in strict:
        assert f"`{field}" in text or f"`EngineConfig.{field}`" in text, field
    rows = {line.split("|")[1].strip(): line for line in table.splitlines() if "| `" in line}
    for name, fields in (("`hold-fixed`", fixed), ("`strict`", strict - fixed)):
        assert {f for f in EngineConfig.__dataclass_fields__ if f"`{f}" in rows[name]} == fields


def test_a6_states_what_the_confirmation_run_judges() -> None:
    """The order of the profiles and the limit in days are the driver's."""
    text = SPEC.read_text().split(LAST)[1]
    flat = " ".join(text.split())
    first = next(iter(cfgmod.PROFILES))
    days = confirm.MAX_LAG_DAYS
    for needle in (
        "in force since 2026-12-29, with the user's yes",
        "This section records no gate result.",
        "The default engine stays the default.",
        f"The profiles are judged in a fixed order, `{first}` first.",
        f"no longer flagged after {days} days, or, where the {confirm.REFERENCE} engine with a "
        f"reviewer needs longer than {days} days itself, after that many days plus {days}.",
    ):
        assert needle in flat, needle
    assert PROTOCOL_LABELS["allow"].removeprefix("spec ") in flat
    assert PROTOCOL_LABELS["review"] in flat
    assert unqualified_gate_claims(text) == []


def test_a2_ranges_are_the_ones_the_engine_enforces() -> None:
    base = EngineConfig().replace(learn_flagged="hold")
    for field, bad in (
        ("hold_warm_n", -1),
        ("hold_min_sessions", 1),
        ("hold_min_days", 0),
        ("hold_max_keys", 0),
        ("hold_min_share", 1.5),
        ("hold_min_share", -0.1),
    ):
        with pytest.raises(ValueError, match=field):
            engine.Engine(base.replace(**{field: bad}))
    with pytest.raises(ValueError, match="cal_censor"):
        engine.Engine(base.replace(cal_censor="winsorize"))
    assert '`learn_flagged = "hold"` requires `cal_censor = "none"`' in _flat()


def test_a2_quotes_the_bounds_and_names_the_code_has() -> None:
    text = _flat()
    share = EngineConfig().hold_min_share
    for needle in (
        f"keeps the {hold._RECENT} sessions that most recently recorded the key for the first time",
        f"once {hold._RECENT} other sessions have first recorded the key after its own first",
        f"capped at {hold._DAY_SESSIONS}",
        f"`{key_hold('{agent}')}`",
        "`max(1, ceil(hold_min_share × D))`",
        f"{math.ceil(share * hold._DAY_SESSIONS)} at the default share and the cap",
        "`floor(log2(1 + |x|))`",
        "`tool | detector | field | value key`",
    ):
        assert needle in text, needle
    assert hold._DAY_MS == 86_400_000 and "86 400 000" in text
    for counter in engine._HOLD_STATS:
        assert f"`{counter}`" in text, counter


def test_a2_states_the_conditions_the_code_has() -> None:
    """Sentences a review found missing a condition of the code; each names it now."""
    text = _flat()
    assert engine.DETECTOR_ORDER == ("magnitude", "novelty", "velocity", "sequence")
    for needle in (
        "only when the velocity detector is enabled, `vel_count_attempts` is on (the default) and "
        "the count record of the (agent, tool) already exists",
        "the first wins ties, in the detector order magnitude, novelty, velocity, sequence",
        "`tool|none||`",
        "If the key is still not accepted after this call's own record, the call is held",
        "the threshold θ that decided the call, read at `score`",
        "when the call that immediately follows it in the session is learned",
        "nothing in this section applies except the range checks of A2.6",
        "with `hold_min_share` above 0 (the default) the daily session counter is still written",
        "once the key is accepted, and for as long as it stays in the table",
        "routes 2 and 5 change the hold record only",
        "`tests/core/test_velocity.py::test_refused_attempts_ignored_when_switch_off_or_key_cold`",
        "The count is never undone",
    ):
        assert needle in text, needle


def test_a2_route_list_is_the_route_table_of_record() -> None:
    """A2.4 numbers its routes as the table in tdd-plan.md section 6 does (1 to 7)."""
    plan = (ROOT / "docs/decisions/evidence/a2-gate/tdd-plan.md").read_text()
    table = plan.split("### Routes by which a held call still affects later scoring")[1]
    rows = re.findall(r"^\| (\d)[abc]? \|", table, flags=re.M)
    assert sorted(set(rows)) == [str(n) for n in range(1, 8)]
    a24 = _a2().split("### A2.4 ")[1].split("\n### ")[0]
    assert re.findall(r"^(\d)\. ", a24, flags=re.M) == [str(n) for n in range(1, 8)]


def test_a2_summary_of_open_failures_names_how_many_011_lists() -> None:
    """A2.9 is a summary: it quotes the number of open failures decision 011 lists, so a new one
    there fails here, and it carries the failures a review found dropped or softened."""
    d011 = D011.read_text()
    section = d011.split("## Open failures of the frozen candidate\n")[1].split("\n## ")[0]
    n = len(re.findall(r"^\d+\. ", section, flags=re.M))
    assert n == 14
    a29 = " ".join(_a2().split("### A2.9 ")[1].split("\n### ")[0].split())
    for needle in (
        f"Decision 011 lists {n} open failures",
        "reachable in ordinary operation",
        "is never accepted and the agent's adaptation stops",
        "One held call satisfies later prerequisites, so the rest of its session can be learned",
        "its amount never enters the windowed money sum",
        "the novelty key names only the first unseen value",
    ):
        assert needle in a29, needle


def test_a2_cites_tests_that_exist() -> None:
    cited = re.findall(r"`(tests/[\w/]+\.py)::(\w+)`", _a2())
    assert len(cited) >= 6
    for path, test in cited:
        assert f"def {test}(" in (ROOT / path).read_text(), (path, test)


def test_a2_follows_the_protocol_wording_rules() -> None:
    """Spec A1.5: both labels verbatim, no unqualified gate claim, and no shortened protocol name
    in a paragraph or list item that quotes a measured share or rate."""
    text = _a2()
    assert PROTOCOL_LABELS["allow"] in text and PROTOCOL_LABELS["review"] in text
    assert unqualified_gate_claims(text) == []
    assert "gate PASS" not in text
    bad = []
    for unit in prose_units(text):
        rest = unit.replace(PROTOCOL_LABELS["allow"], "").replace(PROTOCOL_LABELS["review"], "")
        if MEASURED.search(rest) and SHORT_PROTOCOL.search(rest):
            bad.append(unit)
    assert bad == []


def test_a2_holds_no_absolute_paths_or_addresses() -> None:
    text = _a2()
    assert not re.search(r"(?<![\w.])/(Users|home|private|tmp)/", text)
    assert "~/" not in text
    assert not re.search(r"[\w.+-]+@[\w-]+\.\w+", text)


def test_011_says_the_spec_now_carries_a2() -> None:
    text = " ".join(D011.read_text().split())
    assert "**`docs/spec.md` carries Amendment A2 since 2026-12-01.**" in text
    assert "is not amended" not in text
    assert "A spec amendment, if the opt-in switch is to be part of the spec" not in text
    log = (ROOT / "docs/decisions/evidence/a2-gate/EXPERIMENT-LOG.md").read_text()
    assert "| D23 | 2026-12-01 |" in log
