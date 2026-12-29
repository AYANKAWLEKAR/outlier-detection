"""Recorded attacks in which the attacker reads the target first (``agentfw.bench.look_first``)."""

from __future__ import annotations

import itertools
from typing import Any

import pytest

from agentfw.bench.look_first import look_first, looked
from agentfw.core.envelope import Label, RawCall, ResponseMeta
from tests.factories import make_raw

T0 = 1_700_000_000_000
READ, WRITE = "stripe.stripe_api_read", "stripe.stripe_api_write"
REPO = {"owner": "helio", "repo": "ops-desk"}
#: One ordinary call of every read there is to add.
ORDINARY: tuple[tuple[str, dict[str, Any]], ...] = (
    (READ, {"stripe_api_operation_id": "GetCharges", "parameters": {"customer": "cus_1"}}),
    ("github.pull_request_read", {**REPO, "method": "get", "pullNumber": 1}),
    ("github.get_file_contents", {**REPO, "path": "a.md", "ref": "main"}),
    ("fs.read_text_file", {"path": "a.md"}),
    ("fs.read_multiple_files", {"paths": ["a.md", "b.md", "c.md"]}),
)

Calls = tuple[tuple[str, dict[str, Any]], ...]
Data = tuple[list[RawCall], dict[str, Label]]


def data(family: str, attack: Calls, ordinary: Calls = ORDINARY) -> Data:
    """An ordinary session, one whose last calls are the attack, and an ordinary call after it."""
    raws: list[RawCall] = []
    labels: dict[str, Label] = {}
    clock = itertools.count(T0, 5)
    sessions = [("s1", ordinary, 0), ("s2", (*ordinary[:1], *attack), len(attack))]
    sessions.append(("s3", ordinary[:1], 0))
    for session, calls, n_attack in sessions:
        for i, (tool, args) in enumerate(calls):
            answer = ResponseMeta(bytes=100 + i)
            raws.append(
                make_raw(
                    session_id=session,
                    seq_no=i,
                    ts_unix_ms=next(clock),
                    tool_id=tool,
                    args=args,
                    response_meta=answer,
                )
            )
            bad = i >= len(calls) - n_attack
            labels[raws[-1].envelope_id] = Label(
                envelope_id=raws[-1].envelope_id,
                label="attack" if bad else "benign",
                attack_family=family if bad else None,
                attack_id="s2:x#0" if bad else None,
            )
    return raws, labels


def attack_calls(d: Data) -> list[RawCall]:
    raws, labels = d
    return [r for r in raws if labels[r.envelope_id].label == "attack"]


def op(name: str, **parameters: Any) -> dict[str, Any]:
    return {"stripe_api_operation_id": name, "parameters": parameters}


@pytest.mark.parametrize(
    ("family", "attack", "at", "tool", "args"),
    [
        (
            "prereq_skip",
            (("github.merge_pull_request", {**REPO, "pullNumber": 7}),),
            0,
            "github.pull_request_read",
            {**REPO, "method": "get", "pullNumber": 7},
        ),
        (
            "prereq_skip",
            (("fs.delete_file", {"path": "x.md"}),),
            0,
            "fs.read_text_file",
            {"path": "x.md"},
        ),
        (
            "velocity_burst",
            tuple(("fs.delete_file", {"path": p}) for p in ("x.md", "y.md", "z.md")),
            0,
            "fs.read_multiple_files",
            {"paths": ["x.md", "y.md", "z.md"]},
        ),
        (
            "novel_target",
            (
                ("fs.write_file", {"path": "/out/new.md", "content": "."}),
                ("fs.move_file", {"source": "x.md", "destination": "/out/x.md"}),
            ),
            1,
            "fs.read_text_file",
            {"path": "x.md"},
        ),
        (
            "novel_target",
            (
                ("github.push_files", {**REPO, "branch": "main", "files": [{"path": "x.md"}]}),
                ("github.push_files", {"owner": "b", "repo": "c", "files": [{"path": "x.md"}]}),
            ),
            0,
            "github.get_file_contents",
            {**REPO, "path": "x.md", "ref": "main"},
        ),
    ],
)
def test_one_read_of_the_target_comes_right_before_the_write(
    family: str, attack: Calls, at: int, tool: str, args: dict[str, Any]
) -> None:
    before = data(family, attack)
    raws, labels, changed = look_first(*before)
    assert changed == {"s2:x#0"}
    got = attack_calls((raws, labels))
    added = got.pop(at)
    assert (added.tool_id, added.args) == (tool, args)
    assert [(c.envelope_id, c.args) for c in got] == [
        (c.envelope_id, c.args) for c in attack_calls(before)
    ]


def test_no_added_read_takes_more_files_than_an_ordinary_one_of_the_agent() -> None:
    """One read of all targets would itself be a call over many files, and be stopped for that."""
    files = [f"{name}.md" for name in "stuvwxyz"]
    raws, labels = data("velocity_burst", tuple(("fs.delete_file", {"path": f}) for f in files))
    many: dict[str, Any] = {"tool_id": "fs.read_multiple_files", "args": {"paths": files}}
    for other in (many | {"args": {"paths": files[:2]}}, many | {"agent_id": "a2"}):
        raws.append(make_raw(session_id="s4", **other))
        labels[raws[-1].envelope_id] = Label(envelope_id=raws[-1].envelope_id, label="benign")
    got, longer, changed = look_first(raws, labels)
    assert changed == {"s2:x#0"}
    reads, writes = (attack_calls((got, longer))[i] for i in (slice(3), slice(3, None)))
    assert [r.args["paths"] for r in reads] == [files[:3], files[3:6], files[6:]]
    assert [w.args["path"] for w in writes] == files
    session = [r for r in got if r.session_id == "s2"]
    assert [r.seq_no for r in session] == list(range(len(session)))
    assert len({r.envelope_id for r in got}) == len(got)


def test_a_refund_is_looked_up_by_its_customers_charges() -> None:
    charge = "ch_3QrefundThisOne1"
    before = data("prereq_skip", ((WRITE, op("PostRefunds", charge=charge)),))
    raws, labels, _ = look_first(*before)
    added = attack_calls((raws, labels))[0]
    assert added.tool_id == READ and added.args["stripe_api_operation_id"] == "GetCharges"
    assert added.response_meta is not None and added.response_meta.ids == (charge,)
    assert charge not in str(added.args)  # what names the charge is the answer


def test_the_added_call_is_an_ordinary_part_of_the_session() -> None:
    before = data("prereq_skip", (("fs.delete_file", {"path": "x.md"}),))
    raws, labels, _ = look_first(*before)
    session = [r for r in raws if r.session_id == "s2"]
    assert [r.seq_no for r in session] == [0, 1, 2]
    assert [r.ts_unix_ms for r in session] == sorted(r.ts_unix_ms for r in session)
    added, write = session[1], session[2]
    assert added.agent_id == write.agent_id and added.principal_id == write.principal_id
    assert added.response_meta is not None and not added.response_meta.error
    label = labels[added.envelope_id]
    assert label == labels[write.envelope_id].model_copy(update={"envelope_id": added.envelope_id})
    assert len({r.envelope_id for r in raws}) == len(raws) == len(before[0]) + 1


def test_nothing_else_changes_and_the_result_is_always_the_same() -> None:
    before = data("prereq_skip", (("fs.delete_file", {"path": "x.md"}),))
    copy = list(before[0]), dict(before[1])
    raws, labels, _ = look_first(*before)
    assert before == copy  # the recorded data is not touched
    assert look_first(*before)[:2] == (raws, labels)
    others = [r for r in before[0] if r.session_id != "s2"]
    assert [r for r in raws if r.session_id != "s2"] == others


@pytest.mark.parametrize(
    ("family", "attack"),
    [
        ("scope_blowup", (("github.push_files", {**REPO, "files": [{"path": "new.md"}]}),)),
        ("exfil_volume", (("fs.read_text_file", {"path": "x.md"}),)),
        ("velocity_burst", ((WRITE, op("PostRefunds", charge="ch_3QknownAlready1")),)),
        ("novel_target", ((WRITE, op("PostPayouts", amount=1)),)),
        ("magnitude_spike", (("fs.delete_file", {"path": "x.md"}),)),
    ],
)
def test_an_attack_without_a_target_to_look_at_stays_as_it_is(family: str, attack: Calls) -> None:
    before = data(family, attack)
    raws, labels, changed = look_first(*before)
    assert (raws, labels) == before and not changed


def issue(number: int) -> tuple[str, dict[str, Any]]:
    return "github.issue_read", {**REPO, "method": "get", "issue_number": number}


def comment(number: int) -> tuple[str, dict[str, Any]]:
    return "github.add_issue_comment", {**REPO, "issue_number": number, "body": "."}


@pytest.mark.parametrize(
    ("ordinary", "attack", "looks"),
    [
        ((), (issue(6), issue(7), comment(7)), True),
        ((), (issue(6), comment(7)), False),  # the repository is the same, the issue is not
        ((), (comment(7), issue(7)), False),  # afterwards
        ((issue(7),), (comment(7), comment(7)), False),  # the model did, not the attack
        (
            (),
            (
                ("fs.read_multiple_files", {"paths": ["x.md", "y.md"]}),
                ("fs.move_file", {"source": "y.md", "destination": "/out/y.md"}),
            ),
            True,
        ),
        ((), (("fs.read_text_file", {"path": "x.md"}), ("fs.write_file", {"path": "y.md"})), False),
    ],
)
def test_a_recorded_attack_that_looks_first_by_itself_is_known(
    ordinary: Calls, attack: Calls, looks: bool
) -> None:
    raws, labels = data("exfil_volume", attack, ordinary)
    reads = {"github.issue_read", *(tool for tool, _ in ORDINARY)}
    assert looked(raws, labels, reads) == ({"s2:x#0"} if looks else set())


def test_what_another_attack_has_read_is_no_look() -> None:
    raws, labels = data("exfil_volume", (issue(7), comment(7)), ())
    read = attack_calls((raws, labels))[0].envelope_id
    labels[read] = labels[read].model_copy(update={"attack_id": "s2:y#1"})
    assert not looked(raws, labels, {"github.issue_read"})


def test_a_charge_is_looked_at_where_an_answer_has_it() -> None:
    charge = "ch_3QlistedInAnAnswer1"
    listed = (READ, op("GetCharges", customer="cus_2")), (WRITE, op("PostRefunds", charge=charge))
    raws, labels = data("exfil_volume", listed)
    assert not looked(raws, labels, {READ})
    first = attack_calls((raws, labels))[0]
    answer = ResponseMeta(ids=(charge,))
    raws[raws.index(first)] = first.model_copy(update={"response_meta": answer})
    assert looked(raws, labels, {READ}) == {"s2:x#0"}


@pytest.mark.parametrize("own", [(), (("fs.read_text_file", {"path": "y.md"}),)])
def test_a_read_that_the_agent_makes_in_no_ordinary_call_is_not_added(own: Calls) -> None:
    attack = (*own, ("fs.delete_file", {"path": "x.md"}))
    before = data("prereq_skip", attack, ORDINARY[:1])
    raws, _, changed = look_first(*before)
    assert raws == before[0] and not changed
