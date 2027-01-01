"""``hold_from_start``: a flagged call is held back from an agent's first call on. Only a call that
nothing but a new value flags is still learned while the agent is new, because nobody knows yet
which of its fields always bring something new (``docs/decisions/020-opt-in-profiles.md``)."""

from __future__ import annotations

import copy
from typing import Any, Final

import pytest

from agentfw.core.config import EngineConfig, profile_config
from agentfw.core.engine import Engine
from agentfw.core.envelope import ActionEnvelope, Decision, Outcome, ResponseMeta
from agentfw.core.hints import ToolHint
from agentfw.core.hold import HoldRecord
from agentfw.core.state import key_hold
from tests.core.test_rule_block import warm
from tests.core.test_sequence_read import AGENT, READ, Args, Session, target
from tests.core.test_strict_rules import FLAGGED, contents

PAY: Final = "pay.send"
HINTS: Final = {PAY: ToolHint(kind="write")}
WAIT: Final = EngineConfig(learn_flagged="hold", cal_fixed=0.95)  # new agents learn everything
START: Final = WAIT.replace(hold_from_start=True)
CITIES: Final = ("Oslo", "Bergen", "Tromso")


def pay(amount: int, city: str = "Oslo") -> ActionEnvelope:
    return Session().env(PAY, {"amount": amount, "city": city}, ResponseMeta())


def young(*cfgs: EngineConfig, n: int = 60) -> tuple[Engine, ...]:
    """An agent with ``n`` ordinary payments of 40 to 99 to three cities, every one approved; one
    engine per config, all of them fed the same calls."""
    engines = tuple(Engine(cfg, hints=HINTS) for cfg in cfgs)
    for i in range(n):
        e = pay(40 + i % 60, CITIES[i % 3])
        for eng in engines:
            eng.score(e)
            eng.update(e, Outcome.APPROVED)
    return engines


def baselines(eng: Engine, *kinds: str) -> dict[str, dict[str, object]]:
    return {k: copy.deepcopy(r.to_dict()) for k, r in eng.store.items() if k.startswith(kinds)}


def patterns(eng: Engine) -> int:
    """How many patterns the agent's recurrence table knows."""
    rec = eng.store.get(key_hold(AGENT))
    assert isinstance(rec, HoldRecord)
    return len(rec.keys)


def send(eng: Engine, e: ActionEnvelope) -> tuple[Decision | None, set[str]]:
    """The decision on an allowed call, and the detectors that alone would have flagged it."""
    res = eng.score(e)
    eng.update(e, Outcome.ALLOWED)
    return res.decision, {p.detector for p in res.per_detector if p.score >= 0.85}


@pytest.mark.parametrize(
    "over",
    [{"cal_fixed": None}, {"learn_flagged": "all"}, {"cal_fixed": None, "learn_flagged": "all"}],
)
def test_refused_at_start_up(over: dict[str, Any]) -> None:
    """With a threshold built from the agent's own scores, holding from the first call would feed
    it only its own starting value (decision 008)."""
    Engine(START)
    with pytest.raises(ValueError, match="hold_from_start"):
        Engine(START.replace(**over))


def test_off_by_default() -> None:
    assert EngineConfig().hold_from_start is False


def test_an_unusual_amount_in_the_first_calls_is_not_learned() -> None:
    for cfg, moved in ((START, False), (WAIT, True)):
        (eng,) = young(cfg)
        assert eng.calibrator.n_scored(AGENT) < cfg.hold_warm_n
        before = baselines(eng, "m:", "p:m:")
        decision, by = send(eng, pay(90_000))
        assert decision in FLAGGED and by == {"magnitude"}
        assert (baselines(eng, "m:", "p:m:") != before) is moved
        stats = eng.hold_stats()
        assert (stats["held"], stats["learned_cold"]) == ((0, 1) if moved else (1, 0))


def test_a_new_value_alone_is_learned_until_the_agent_is_known() -> None:
    eng, known = young(START, START.replace(hold_warm_n=50))
    decision, by = send(eng, pay(50, "Riga"))
    assert decision in FLAGGED and by == {"novelty"}
    assert eng.hold_stats()["learned_cold"] == 1 and eng.hold_stats()["held"] == 0
    assert send(eng, pay(50, "Riga"))[0] is Decision.ALLOW

    # the same agent, and now it is known
    assert send(known, pay(50, "Riga"))[0] in FLAGGED
    assert known.hold_stats()["held"] == 1
    assert send(known, pay(50, "Riga"))[0] in FLAGGED


def test_a_new_value_with_an_unusual_amount_is_held_whole() -> None:
    (eng,) = young(START)
    before = baselines(eng, "m:", "n:", "p:")
    decision, by = send(eng, pay(90_000, "Riga"))
    assert decision is Decision.BLOCK and by == {"magnitude", "novelty"}
    assert baselines(eng, "m:", "n:", "p:") == before
    assert send(eng, pay(50, "Riga"))[0] in FLAGGED  # the city is still new


def test_approved_and_ordinary_calls_are_learned_as_ever() -> None:
    a, b = young(START, WAIT)
    for e, o in ((pay(90_000, "Riga"), Outcome.APPROVED), (pay(60), Outcome.ALLOWED)):
        for eng in (a, b):
            eng.score(e)
            eng.update(e, o)
    assert contents(a) == contents(b) and a.hold_stats() == b.hold_stats()


def test_nothing_differs_once_the_agent_is_known() -> None:
    a, b = young(START.replace(hold_warm_n=50), WAIT.replace(hold_warm_n=50))
    for e in (pay(90_000), pay(50, "Riga"), pay(90_000, "Riga"), pay(60)):
        ra, rb = a.score(e), b.score(e)
        assert (ra.fused_score, ra.decision) == (rb.fused_score, rb.decision)
        a.update(e, Outcome.ALLOWED)
        b.update(e, Outcome.ALLOWED)
    assert contents(a) == contents(b) and a.hold_stats() == b.hold_stats()


def test_a_held_pattern_can_recur_from_the_first_call_on() -> None:
    """What is held early is on the recurrence table, so a new habit is not lost."""
    (eng,) = young(START)
    assert patterns(eng) == 0
    send(eng, pay(90_000))
    assert patterns(eng) == 1


def test_a_rule_break_in_the_first_calls_is_held_like_any_other() -> None:
    (eng,) = warm(profile_config("strict"), ids=False, n=60, broken=0)
    assert eng.calibrator.n_scored(AGENT) < eng.cfg.hold_warm_n
    s = Session()
    s.observe(READ, target(20))
    args: Args = target(30)
    e = s.env("gh.merge_pull_request", args)
    assert eng.score(e).decision is Decision.BLOCK
    n = eng.calibrator.n_scored(AGENT)
    for _ in range(3):  # sent three times in one session
        eng.score(e)
        eng.update(e, Outcome.ALLOWED)
    assert eng.rule_held == 3 and patterns(eng) == 1
    assert eng.calibrator.n_scored(AGENT) == n + 1  # the threshold, once per session and pattern
