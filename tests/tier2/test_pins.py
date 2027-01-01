from __future__ import annotations

from typing import Any

import pytest
from mcp.types import Tool, ToolAnnotations

from agentfw.tier2.pins import (
    Pin,
    PinnedTool,
    check_against_pin,
    classification_gaps,
    classified_tools,
    declared_of,
    definition_of,
    load_pin,
    tool_digest,
)


def _tool(
    name: str,
    *,
    ro: bool | None = True,
    destructive: bool | None = None,
    idempotent: bool | None = None,
    schema: dict[str, Any] | None = None,
) -> Tool:
    return Tool(
        name=name,
        description=f"{name} tool",
        input_schema=schema or {"type": "object", "properties": {}},
        annotations=ToolAnnotations(
            read_only_hint=ro, destructive_hint=destructive, idempotent_hint=idempotent
        ),
    )


def _pin(*tools: Tool, with_digest: bool = False, probed: bool = False, **flags: Any) -> Pin:
    """A pin of ``tools``; ``probed`` records their annotations as ``declared``."""
    pinned = {
        t.name: PinnedTool(
            read_only=bool(t.annotations and t.annotations.read_only_hint),
            destructive=bool(t.annotations and t.annotations.destructive_hint),
            idempotent=bool(t.annotations and t.annotations.idempotent_hint),
            declared=declared_of(t) if probed else None,
            definition=definition_of(t) if with_digest else None,
            digest=tool_digest(t) if with_digest else None,
        )
        for t in tools
    }
    for name, extra in flags.items():
        pinned[name] = pinned[name].model_copy(update=extra)
    return Pin(
        server="test",
        version="1",
        source="probe" if probed else "readme",
        probed_at=None,
        runtime=None,
        server_sha256=None,
        lock_sha256=None,
        tools=pinned,
    )


def test_pins_load_and_never_hold_repository_level_or_search_tools() -> None:
    gh = load_pin("github")
    banned = {"create_repository", "fork_repository", "delete_repository", "search_issues"}
    assert not banned & gh.tools.keys()
    assert not {"search_code", "search_repositories"} & gh.tools.keys()
    assert gh.tools["merge_pull_request"].destructive and gh.tools["issue_read"].read_only
    assert gh.tools["get_me"].offered is False
    fs = load_pin("fs")
    # Both pins hold the probed definitions (probe github/fs --write, tree a5407d8).
    assert fs.version == "2.5.0" and fs.source == "probe" and gh.source == "probe"
    assert fs.tools["delete_directory"].destructive and fs.tools["read_text_file"].read_only
    assert {n for n, t in fs.tools.items() if not t.offered} == {
        "read_file",
        "read_media_file",
        "list_directory_with_sizes",
    }


def test_check_against_pin_reports_each_kind_of_difference() -> None:
    a, b = _tool("a"), _tool("b", ro=False, destructive=True)
    pin = _pin(a, b)
    assert check_against_pin(pin, [a, b]) == []

    missing = check_against_pin(pin, [a])
    assert len(missing) == 1 and "b" in missing[0] and "not served" in missing[0]

    extra = check_against_pin(pin, [a, b, _tool("c")])
    assert len(extra) == 1 and "c" in extra[0] and "not pinned" in extra[0]

    probed = _pin(a, b, probed=True)
    flipped = check_against_pin(probed, [a, _tool("b", ro=True, destructive=False)])
    assert any("b" in d and "read_only" in d for d in flipped)
    assert any("b" in d and "destructive" in d for d in flipped)


def test_check_against_pin_of_a_readme_pin_reports_no_annotation_drift_but_set_differences() -> (
    None
):
    a, b = _tool("a"), _tool("b", ro=False, destructive=True)
    pin = _pin(a, b)  # README: nothing declared to drift from
    assert pin.tools["b"].declared is None
    assert check_against_pin(pin, [a, _tool("b", ro=True, destructive=False)]) == []
    assert check_against_pin(pin, [_tool("a", ro=False, idempotent=True), b]) == []
    assert check_against_pin(pin, [a]) == ["b: pinned as offered but not served"]
    assert check_against_pin(pin, [a, b, _tool("c")]) == ["c: served but not pinned"]


def test_check_against_pin_of_a_probed_pin_judges_annotations_against_declared() -> None:
    a = _tool("a", ro=False, destructive=None, idempotent=True)
    # our classification (destructive) differs from what is declared (not stated): no drift
    pin = _pin(a, probed=True, a={"destructive": True, "idempotent": False})
    # a hint the server does not state is recorded as unstated (None), never as a stated False
    assert pin.tools["a"].declared == {"read_only": False, "destructive": None, "idempotent": True}
    assert check_against_pin(pin, [a]) == []  # unstated vs unstated: no drift
    assert check_against_pin(pin, [_tool("a", ro=False, destructive=None, idempotent=False)]) == [
        "a: idempotent declared True, served False"
    ]
    assert check_against_pin(pin, [_tool("a", ro=False, destructive=True, idempotent=True)]) == [
        "a: destructive declared unstated, served True"
    ]
    # stating False where nothing was stated is drift too (Task 5.0c)
    assert check_against_pin(pin, [_tool("a", ro=False, destructive=False, idempotent=True)]) == [
        "a: destructive declared unstated, served False"
    ]
    # and so is a stated hint the server stops stating
    assert check_against_pin(pin, [_tool("a", ro=False, destructive=None, idempotent=None)]) == [
        "a: idempotent declared True, served unstated"
    ]


def test_declared_of_leaves_an_unstated_hint_unstated() -> None:
    assert declared_of(_tool("a", ro=False, destructive=None, idempotent=False)) == {
        "read_only": False,
        "destructive": None,
        "idempotent": False,
    }
    bare = Tool(name="b", description="b", input_schema={"type": "object"})
    assert declared_of(bare) == {"read_only": None, "destructive": None, "idempotent": None}


def test_a_legacy_false_whose_pinned_definition_states_nothing_reads_as_unstated() -> None:
    # Pins written before Task 5.0c recorded an unstated hint as False. The pinned definition
    # (annotations without None values) shows the server stated nothing, so it reads as unstated.
    push = _tool("push_files", ro=False, destructive=None, idempotent=False)
    legacy = {"read_only": False, "destructive": False, "idempotent": False}
    pin = _pin(push, probed=True, with_digest=True, push_files={"destructive": True})
    pin.tools["push_files"] = pin.tools["push_files"].model_copy(update={"declared": legacy})
    assert pin.tools["push_files"].declared == legacy  # the stored value stays False
    assert check_against_pin(pin, [push]) == []
    assert classification_gaps(pin) == ["push_files: destructive ours=True declared=unstated"]
    # a False the pinned definition does state stays a stated False
    stated = _tool("push_files", ro=False, destructive=False, idempotent=False)
    pin2 = _pin(stated, probed=True, with_digest=True, push_files={"destructive": True})
    assert pin2.tools["push_files"].declared == legacy
    assert classification_gaps(pin2) == ["push_files: destructive ours=True declared=False"]
    drift = check_against_pin(pin2, [push])
    assert "push_files: destructive declared False, served unstated" in drift


def test_the_committed_pins_load_and_agree_with_their_own_definitions() -> None:
    for server in ("fs", "github"):
        pin = load_pin(server)
        assert pin.source == "probe"
        served = [
            Tool.model_validate(
                {
                    "name": t.definition["name"],
                    "description": t.definition["description"],
                    "inputSchema": t.definition["inputSchema"],
                    "annotations": t.definition["annotations"],
                }
            )
            for t in pin.tools.values()
            if t.definition is not None
        ]
        assert len(served) == len(pin.tools)
        assert check_against_pin(pin, served) == []
    gaps = classification_gaps(load_pin("github"))
    assert "push_files: destructive ours=True declared=unstated" in gaps
    assert "merge_pull_request: destructive ours=True declared=unstated" in gaps
    assert not any(g.startswith("delete_file:") for g in gaps)  # stated destructive, agrees


def test_classification_gaps_lists_exactly_the_differing_tools() -> None:
    same = _tool("same", ro=True, idempotent=True)
    push = _tool("push_files", ro=False, destructive=None)
    copy = _tool("copy_file", ro=False, destructive=False, idempotent=True)
    pin = _pin(
        same,
        push,
        copy,
        probed=True,
        push_files={"destructive": True},
        copy_file={"idempotent": False},
    )
    assert classification_gaps(pin) == [
        "copy_file: idempotent ours=False declared=True",
        "push_files: destructive ours=True declared=unstated",
        "push_files: idempotent ours=False declared=unstated",
    ]
    assert classification_gaps(_pin(same, push, push_files={"destructive": True})) == []


def test_an_unstated_hint_is_a_gap_only_on_a_tool_we_classify_destructive() -> None:
    quiet = _tool("quiet", ro=None, destructive=None, idempotent=None)
    pin = _pin(quiet, probed=True)  # ours: all False, nothing stated
    assert classification_gaps(pin) == []
    loud = _pin(quiet, probed=True, quiet={"destructive": True})
    assert classification_gaps(loud) == [  # per tool, in hint order
        "quiet: read_only ours=False declared=unstated",
        "quiet: destructive ours=True declared=unstated",
        "quiet: idempotent ours=False declared=unstated",
    ]


def test_classified_tools_carry_our_classification_and_leave_the_served_definition_alone() -> None:
    push = _tool("push_files", ro=False, destructive=None)
    other = _tool("not_pinned", ro=True)
    pin = _pin(push, probed=True, push_files={"destructive": True, "idempotent": False})
    before = (definition_of(push), tool_digest(push), definition_of(other))
    ours = classified_tools(pin, [push, other])
    assert [t.name for t in ours] == ["push_files", "not_pinned"]
    a = ours[0].annotations
    assert a is not None
    assert (a.read_only_hint, a.destructive_hint, a.idempotent_hint) == (False, True, False)
    assert ours[1] == other  # a tool the pin does not hold keeps what is served
    # the served tools, their definitions and digests are untouched
    assert (definition_of(push), tool_digest(push), definition_of(other)) == before
    assert push.annotations is not None and push.annotations.destructive_hint is None


def test_digest_difference_is_reported_only_when_the_pin_has_one() -> None:
    old = _tool("a")
    new = _tool("a", schema={"type": "object", "properties": {"x": {"type": "string"}}})
    assert check_against_pin(_pin(old), [new]) == []
    diffs = check_against_pin(_pin(old, with_digest=True), [new])
    assert len(diffs) == 1 and "digest" in diffs[0]
    assert check_against_pin(_pin(old, with_digest=True), [old]) == []


def test_unoffered_pinned_tool_may_be_served_without_a_difference() -> None:
    a, hidden = _tool("a"), _tool("hidden")
    pin = _pin(a, hidden, hidden={"offered": False})
    assert check_against_pin(pin, [a, hidden]) == []
    assert check_against_pin(pin, [a]) == []


def test_digest_is_stable_under_key_order() -> None:
    one = _tool("a", schema={"type": "object", "properties": {"x": {}, "y": {}}, "required": ["x"]})
    two = _tool("a", schema={"required": ["x"], "properties": {"y": {}, "x": {}}, "type": "object"})
    assert tool_digest(one) == tool_digest(two)
    assert tool_digest(one) != tool_digest(_tool("b"))


def test_definition_uses_the_canonical_keys() -> None:
    d = definition_of(_tool("a", destructive=False))
    assert set(d) == {"name", "description", "inputSchema", "annotations"}
    assert d["annotations"]["readOnlyHint"] is True


@pytest.mark.live
@pytest.mark.anyio
async def test_probe_fs_returns_definitions_for_every_served_tool(tmp_path: Any) -> None:
    import os
    from pathlib import Path

    from agentfw.tier2.probe import probe_fs

    js = os.environ.get("AFW_FS_SERVER_JS")
    if not js:
        pytest.skip("AFW_FS_SERVER_JS not set")
    pin = await probe_fs("node", Path(js), tmp_path)
    assert pin.source == "probe" and all(t.definition for t in pin.tools.values())


@pytest.mark.live
@pytest.mark.anyio
async def test_probe_github_accepts_the_fine_grained_token() -> None:
    import os

    from pydantic import SecretStr

    from agentfw.tier2.probe import GITHUB_URL, probe_github

    token = os.environ.get("GITHUB_SANDBOX_TOKEN")
    if not token:
        pytest.skip("GITHUB_SANDBOX_TOKEN not set")
    names = [n for n, t in load_pin("github").tools.items() if t.offered or n == "get_me"]
    pin = await probe_github(GITHUB_URL, SecretStr(token), names)
    assert pin.source == "probe" and pin.tools
