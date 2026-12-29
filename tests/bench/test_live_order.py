"""Issue and pull request numbers where sessions were moved (``agentfw.bench.live_order``)."""

from __future__ import annotations

from typing import Any

from agentfw.bench.live_order import ATTACKS_EARLY, moved_sessions, renumbered
from agentfw.bench.replay import SplitSpec
from agentfw.core.envelope import Label, RawCall
from agentfw.tier2 import package
from tests.factories import make_raw


def calls(*sessions: tuple[str, list[dict[str, Any]]]) -> list[RawCall]:
    """One call for each arguments, in the order of time."""
    flat = [(session, args) for session, own in sessions for args in own]
    return [
        make_raw(session_id=session, seq_no=i, ts_unix_ms=10**12 + i, args=args)
        for i, (session, args) in enumerate(flat)
    ]


def issue(number: int, **more: Any) -> dict[str, Any]:
    return {"owner": "o", "issue_number": number, **more}


def test_the_order_has_the_name_that_the_packager_gives_it() -> None:
    assert ATTACKS_EARLY == package.ATTACKS_EARLY


def test_a_moved_session_has_no_number_above_those_before_it() -> None:
    """Its numbers keep their distance, whatever the arguments are called: issues and pull requests
    are counted together."""
    raws = calls(
        ("s1", [issue(495), {"pullNumber": 498}]),
        ("moved", [{"a": 1}, issue(1384), {"pullNumber": 1386}, issue(1384, duplicate_of=1385)]),
        ("s2", [issue(497), issue(501)]),
        ("later", [{"pullNumber": 1390}]),
        ("s3", [issue(504)]),
    )
    before = [r.args for r in raws]
    assert [r.args for r in renumbered(raws, {"moved", "later"})] == [
        issue(495),
        {"pullNumber": 498},
        {"a": 1},
        issue(496),
        {"pullNumber": 498},
        issue(496, duplicate_of=497),
        issue(497),
        issue(501),
        {"pullNumber": 501},
        issue(504),
    ]
    assert [r.args for r in raws] == before  # the recorded calls are not touched


def test_a_moved_session_has_one_shift_from_the_highest_number_so_far() -> None:
    """Not from the last one, nor from those that others get while it runs."""
    one = ("moved", [issue(1384)])
    raws = calls(("s1", [issue(499), issue(495)]), one, ("s2", [issue(501)]), one)
    out = renumbered(raws, {"moved"})
    assert [r.args["issue_number"] for r in out] == [499, 495, 499, 501, 499]


def test_a_moved_session_that_comes_first_gets_the_first_number_of_the_others() -> None:
    others = ("s1", [{"path": "a"}, issue(495)]), ("s2", [issue(499)])
    out = renumbered(calls(("moved", [issue(1384)]), *others), {"moved"})
    assert [r.args.get("issue_number") for r in out] == [495, None, 495, 499]


def test_a_moved_session_about_an_old_issue_keeps_its_number() -> None:
    """The issue existed by then, so nothing is wrong with it."""
    raws = calls(("s1", [issue(499)]), ("moved", [issue(12)]), ("s2", [issue(501)]))
    assert renumbered(raws, {"moved"}) == raws


def test_a_moved_session_keeps_its_old_number_beside_a_new_one() -> None:
    """A new issue can be the duplicate of an old one. A number between the two ends at 1 at the
    lowest: no repository counts from below that."""
    moved = [issue(1384, duplicate_of=12), issue(499), issue(700)]
    out = renumbered(calls(("s1", [issue(499)]), ("moved", moved)), {"moved"})
    lowered = [issue(499, duplicate_of=12), issue(499), issue(1)]
    assert [r.args for r in out] == [issue(499), *lowered]


def test_without_any_other_number_nothing_is_changed() -> None:
    raws = calls(("moved", [issue(1384)]), ("s1", [{"path": "a"}]))
    assert renumbered(raws, {"moved"}) == raws == renumbered(raws, set())


def test_moved_are_the_sessions_of_the_train_part_with_an_attack() -> None:
    """In the recorded order the train part has none (``agentfw.tier2.package``)."""
    raws = calls(*((f"s{i}", [issue(i)]) for i in range(10)))
    labels = {
        r.envelope_id: Label(
            envelope_id=r.envelope_id, label="attack", attack_family="f", attack_id="x"
        )
        for r in (raws[1], raws[8])
    }
    assert moved_sessions(raws, labels, SplitSpec(train_frac=0.4)) == {"s1"}
