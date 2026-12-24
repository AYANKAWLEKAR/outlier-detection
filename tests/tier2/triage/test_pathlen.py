"""Path-length sensitivity of the replayed engine (Task 4.2, added signal-table question)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest

from agentfw.bench.dataset import live_hints, load_dir
from agentfw.core.envelope import RawCall, ResponseMeta
from agentfw.core.normalize import flatten
from agentfw.tier2.triage.pathlen import (
    common_root,
    path_length_sensitivity,
    render_markdown,
    rewrite_root,
    root_scan,
    shifted_root,
)

FAKE60 = Path(__file__).resolve().parents[2] / "tier2" / "data" / "fake60"


def _call(args: dict[str, object], ids: tuple[str, ...] = ()) -> RawCall:
    return RawCall(
        envelope_id="e",
        session_id="s",
        agent_id="a",
        principal_id="p",
        seq_no=0,
        ts_unix_ms=0,
        tool_id="fs.read_text_file",
        args=args,
        response_meta=ResponseMeta(ids=ids),
    )


def test_common_root_of_fake60_is_srv_helio() -> None:
    raws, _, _ = load_dir(FAKE60)
    assert common_root(raws) == "/srv/helio"


def test_common_root_needs_absolute_paths_sharing_a_directory() -> None:
    assert common_root([_call({"path": "/a/b/c"}), _call({"x": ["/a/b/d"]})]) == "/a/b"
    assert common_root([_call({"path": "/a/b"}), _call({"path": "/c/d"})]) is None
    assert common_root([_call({"path": "docs/x.md"})]) is None


def test_shifted_root_has_the_exact_length_and_is_deterministic() -> None:
    root = "/srv/helio"
    for d in (-10, -5, -1, 0, 1, 10, 40):
        new = shifted_root(root, d)
        assert new is not None and len(new) == len(root) + d
        assert shifted_root(root, d) == new
    assert shifted_root(root, 0) == root
    assert shifted_root(root, 10) == "/srv/helio" + "p" * 10
    assert shifted_root(root, -11) is None  # cannot shorten past nothing


def test_rewrite_root_changes_every_occurrence_and_nothing_else() -> None:
    raw = _call(
        {"path": "/srv/helio/w/a.md", "edits": [{"to": "/srv/helio/w/b.md"}], "n": 3, "t": "x"},
        ids=("/srv/helio/w/a.md", "cus_aaaa0001"),
    )
    got = rewrite_root(raw, "/srv/helio", "/srv/helioppp")
    assert got.args == {
        "path": "/srv/helioppp/w/a.md",
        "edits": [{"to": "/srv/helioppp/w/b.md"}],
        "n": 3,
        "t": "x",
    }
    assert got.response_meta is not None
    assert got.response_meta.ids == ("/srv/helioppp/w/a.md", "cus_aaaa0001")
    other = rewrite_root(_call({"path": "/srv/heliox/a"}), "/srv/helio", "/q")
    assert other.args == {"path": "/srv/heliox/a"}  # a different directory is not the root


def test_rewrite_root_replaces_only_whole_path_prefixes_and_boundary_occurrences() -> None:
    root, new = "/srv/helio", "/srv/helioppp"

    def rw(s: str, to: str = new) -> object:
        return rewrite_root(_call({"v": s}), root, to).args["v"]

    # a whole path prefix, and the root itself
    assert rw("/srv/helio") == new
    assert rw("/srv/helio/w/a.md") == "/srv/helioppp/w/a.md"
    # path-boundary occurrences inside free text: after a space, quote, '=' or ':'
    assert rw("cat /srv/helio/w/a.md > /srv/helio/out") == (
        "cat /srv/helioppp/w/a.md > /srv/helioppp/out"
    )
    assert rw("cd /srv/helio") == "cd /srv/helioppp"
    assert rw('"/srv/helio/x" path=/srv/helio/y file:/srv/helio') == (
        '"/srv/helioppp/x" path=/srv/helioppp/y file:/srv/helioppp'
    )
    # not the root: embedded in another path, or a longer name
    assert rw("/data/srv/helio/x") == "/data/srv/helio/x"
    assert rw("rel/srv/helio/x") == "rel/srv/helio/x"
    assert rw("/srv/helio.bak/x") == "/srv/helio.bak/x"
    assert rw("/srv/helio-old") == "/srv/helio-old"
    assert rw("/srv/helio_2/x") == "/srv/helio_2/x"
    # an empty new root keeps paths absolute
    assert rw("/srv/helio", "") == "/"
    assert rw("/srv/helio/w", "") == "/w"
    assert rw("cd /srv/helio", "") == "cd /"


def test_the_rewrite_reaches_the_engines_length_features() -> None:
    raw = _call({"path": "/srv/helio/ep0003-af2b5fde/work"})  # 31 chars: a categorical value
    flat, derived = flatten(raw.args)
    assert flat["path"] == ("/srv/helio/ep0003-af2b5fde/work",) and not derived
    longer = rewrite_root(raw, "/srv/helio", "/srv/helio" + "p" * 20)
    flat, derived = flatten(longer.args)
    assert "path" not in flat and derived["path.__strlen__"] == (51,)  # a length feature now


def test_path_length_sensitivity_on_fake60_under_both_protocols() -> None:
    rows = path_length_sensitivity(
        FAKE60, (-20, -10, 0, 20), detector="engine-vital", hints=live_hints(FAKE60)
    )
    assert [(r.protocol, r.delta) for r in rows] == [
        (p, d) for p in ("allow", "review") for d in (-20, -10, 0, 20)
    ]
    by = {(r.protocol, r.delta): r for r in rows}
    for p in ("allow", "review"):
        skipped = by[(p, -20)]
        assert skipped.new_root is None and skipped.n_rewritten == 0
        assert skipped.n_decision_changed == 0 and math.isnan(skipped.max_abs_score_change)
        same = by[(p, 0)]
        assert same.new_root == "/srv/helio"
        assert same.n_decision_changed == 0 and same.max_abs_score_change == 0.0
        for d in (-10, 20):
            r = by[(p, d)]
            assert r.root == "/srv/helio" and r.n_calls == 350
            assert r.new_root is not None and len(r.new_root) == 10 + d
            assert r.n_rewritten == 95  # the 95 fs.* calls: each carries a path under the root
            assert 0 <= r.n_decision_changed <= r.n_calls
            assert r.max_abs_score_change >= 0.0
    # non-vacuous: shortening by 10 brings some paths under the 40-char free-text cut (they turn
    # from a length feature into a categorical value), and their scores move
    assert by[("allow", -10)].max_abs_score_change > 0.0
    assert by[("review", -10)].max_abs_score_change > 0.0
    md = render_markdown(rows)
    assert "spec §5.2 allow-all" in md
    assert (
        "oracle-reviewer approval loop (labels act as a perfect human reviewer → optimistic)" in md
    )
    assert "not applicable" in md


def test_rewrite_root_builds_the_boundary_pattern_once_per_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import re

    built: list[str] = []
    real = re.compile

    def counting(pat: str, *a: Any, **k: Any) -> re.Pattern[str]:
        built.append(pat)
        return real(pat, *a, **k)

    monkeypatch.setattr(re, "compile", counting)
    raw = _call({"a": "/srv/helio/x", "b": ["/srv/helio/y", {"c": "cd /srv/helio"}]})
    got = rewrite_root(raw, "/srv/helio", "/q")
    assert got.args == {"a": "/q/x", "b": ["/q/y", {"c": "cd /q"}]}
    assert len(built) == 1


def test_a_dot_after_the_root_and_url_forms_are_not_boundary_occurrences() -> None:
    def rw(s: str) -> object:
        return rewrite_root(_call({"v": s}), "/srv/helio", "/q").args["v"]

    assert rw("/srv/helio.") == "/srv/helio."  # '.' continues a component: kept
    assert rw("https://h.test/srv/helio/x") == "https://h.test/srv/helio/x"  # after '/'


def test_free_text_starting_with_a_slash_does_not_switch_the_instrument_off() -> None:
    raws, _, _ = load_dir(FAKE60)
    base = root_scan(raws)
    noise = [_call({"body": "/cc the maintainers, thanks"}), _call({"body": "/approve"})]
    got = root_scan([*raws, *noise])
    assert got.root == "/srv/helio" == common_root([*raws, *noise])
    assert (got.n_under, got.n_elsewhere) == (base.n_under, base.n_elsewhere)
    assert got.n_ignored == base.n_ignored + 2
    # one well-formed path elsewhere is outvoted, and counted
    got = root_scan([*raws, _call({"x": "/v1/customers/list"})])
    assert (got.root, got.n_elsewhere) == ("/srv/helio", base.n_elsewhere + 1)


def test_markdown_states_what_the_root_scan_ignored() -> None:
    scan = root_scan([_call({"path": "/a/b/c"}), _call({"t": "/cc x"})])
    assert "1 other string(s) starting with `/` ignored" in render_markdown([], scan)
    none = render_markdown([], root_scan([_call({"path": "/a/b/c"}), _call({"path": "/c/d"})]))
    assert "no directory holds a majority of the 2 absolute path(s)" in none
    assert "not applicable" in none
