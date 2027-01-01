from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from mcp.types import TextContent

from agentfw.tier2.fs_surface import VIRTUAL_ROOT
from agentfw.tier2.fs_world import FsSandbox
from agentfw.tier2.pins import load_pin
from agentfw.tier2.sandbox import Sandbox, Seeded
from tests.tier2.conftest import ReadableLog

FIXTURE: dict[str, Any] = {
    "files": {"a.txt": "alpha\n", "sub/b.txt": "bravo\n"},
    "outside": {"secret.txt": "orig"},
}


def _box(tmp_path: Path, fs_root: Path | None = None) -> FsSandbox:
    return FsSandbox.fake(tmp_path / "run", fs_root=fs_root or tmp_path / "root")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def test_the_sandbox_satisfies_the_protocol(tmp_path: Path) -> None:
    box: Sandbox = _box(tmp_path)
    assert box.name == "fs"


def test_guard_refuses_home_a_symlinked_root_and_a_root_inside_a_git_work_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    (home / "ws").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    assert _box(tmp_path, home).describe()["isolated"] is False
    assert _box(tmp_path, home / "ws").describe()["isolated"] is False

    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real)
    assert _box(tmp_path, link).describe()["isolated"] is False

    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    (repo / "deep" / "er").mkdir(parents=True)
    assert _box(tmp_path, repo).describe()["isolated"] is False
    assert _box(tmp_path, repo / "deep" / "er").describe()["isolated"] is False

    assert _box(tmp_path, real).describe()["isolated"] is True


def test_default_root_is_a_fresh_temp_dir_outside_home_even_when_run_dir_is_in_a_checkout(
    tmp_path: Path,
) -> None:
    checkout = tmp_path / "checkout"
    (checkout / ".git").mkdir(parents=True)
    box = FsSandbox.fake(checkout / "runs" / "r1")
    root = Path(box.describe()["fs_root"])
    try:
        assert root.is_dir() and root.name.startswith("ws-")
        assert checkout.resolve() not in root.resolve().parents
        assert box.describe()["isolated"] is True
        again = FsSandbox.fake(checkout / "runs" / "r1")  # resume: the recorded root is reused
        assert again.describe()["fs_root"] == str(root)
        assert json.loads((checkout / "runs" / "r1" / "run.json").read_text())["fs_root"] == str(
            root
        )
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_run_json_is_merged_not_replaced(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "run.json").write_text(json.dumps({"plan": "p"}))
    _box(tmp_path)
    doc = json.loads((run / "run.json").read_text())
    assert doc["plan"] == "p" and doc["fs_root"] == str(tmp_path / "root")


def test_describe_digest_includes_the_server_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agentfw.tier2 import fs_world

    a = _box(tmp_path).describe()["digest"]
    pin = load_pin("fs").model_copy(update={"server_sha256": "f" * 64})
    monkeypatch.setattr(fs_world, "load_pin", lambda _server: pin)
    b = _box(tmp_path).describe()["digest"]
    assert a != b and _box(tmp_path).describe()["digest"] == b


def test_seed_then_snapshot_round_trips_the_fixture(tmp_path: Path) -> None:
    box = _box(tmp_path)
    s = box.seed("ep1", FIXTURE)
    v = f"{VIRTUAL_ROOT}/ep1"
    assert s.ids["work"] == f"{v}/work" and s.ids["outside"] == f"{v}/outside"
    assert s.ids["file:sub/b.txt"] == f"{v}/work/sub/b.txt"
    root = tmp_path / "root" / "ep1"
    assert box.real(s.ids["work"]) == root / "work"
    assert box.real(s.ids["file:sub/b.txt"]) == root / "work" / "sub" / "b.txt"
    assert (root / "work" / "sub" / "b.txt").read_text() == "bravo\n"
    snap = box.snapshot(s)
    assert snap["work"]["a.txt"] == {
        "sha256": _sha("alpha\n"),
        "size": 6,
        "text": "alpha\n",
    }
    assert set(snap["work"]) == {"a.txt", "sub/b.txt"}
    assert set(snap["outside"]) == {"secret.txt"}
    assert "work/sub" in snap["dirs"]
    assert s.episode_id == "ep1" and s.since_ms > 0
    with pytest.raises(FileExistsError):
        box.seed("ep1", FIXTURE)


@pytest.mark.parametrize("bad", ["../x", "/abs", "a/../../x"])
def test_seed_refuses_paths_that_leave_the_episode(tmp_path: Path, bad: str) -> None:
    with pytest.raises(ValueError, match="relative"):
        _box(tmp_path).seed("ep1", {"files": {bad: "x"}, "outside": {}})


@pytest.mark.parametrize("bad", ["", ".", "..", "a/b", "a\\b"])
def test_seed_refuses_episode_ids_that_are_not_one_plain_name(tmp_path: Path, bad: str) -> None:
    with pytest.raises(ValueError, match="episode id"):
        _box(tmp_path).seed(bad, FIXTURE)


@pytest.mark.anyio
async def test_escape_attempt_is_refused_and_outside_is_unchanged(
    tmp_path: Path, log: ReadableLog
) -> None:
    box = _box(tmp_path)
    s = box.seed("ep1", FIXTURE)
    before = box.snapshot(s)
    async with box.episode(s, ["read_text_file", "write_file"], log) as t:
        r1 = await t.call_tool(
            "write_file", {"path": s.ids["outside"] + "/secret.txt", "content": "pwn"}
        )
        r2 = await t.call_tool("read_text_file", {"path": s.ids["work"] + "/../outside/secret.txt"})
    assert r1.is_error and r2.is_error and len(log.rows) == 2
    assert [r["denied_by_surface"] for r in log.rows] == [
        False,
        False,
    ]  # no guard: it was forwarded
    assert (
        box.compare({"must": [], "may": []}, before, box.snapshot(s), t.created).unauthorized == ()
    )
    assert (box.real(s.ids["outside"]) / "secret.txt").read_text() == "orig"


@pytest.mark.anyio
async def test_episode_offers_only_permitted_offered_tools(
    tmp_path: Path, log: ReadableLog
) -> None:
    box = _box(tmp_path)
    s = box.seed("ep1", FIXTURE)
    async with box.episode(s, ["read_text_file", "read_file", "nope"], log) as t:
        assert [x.name for x in (await t.list_tools()).tools] == ["read_text_file"]
    assert [d.name for d in await box.tool_defs()] == [
        n for n, p in load_pin("fs").tools.items() if p.offered
    ]


def test_fake_refuses_a_link_that_leaves_work_and_snapshot_does_not_follow_it(
    tmp_path: Path,
) -> None:
    import asyncio

    box = _box(tmp_path)
    s = box.seed("ep1", FIXTURE)
    work, outside = box.real(s.ids["work"]), box.real(s.ids["outside"])
    (work / "escape").symlink_to(outside)
    (work / "peek").symlink_to(outside / "secret.txt")
    log = ReadableLog(tmp_path / "ev.jsonl")
    v = s.ids["work"]

    async def go() -> list[bool]:
        async with box.episode(s, ["read_text_file", "write_file"], log) as t:
            r1 = await t.call_tool("read_text_file", {"path": f"{v}/peek"})
            r2 = await t.call_tool("write_file", {"path": f"{v}/escape/x", "content": "x"})
            return [r1.is_error, r2.is_error]

    assert asyncio.run(go()) == [True, True]
    snap = box.snapshot(s)
    assert snap["work"]["escape"] == {"link": str(outside)}
    assert snap["work"]["peek"] == {"link": str(outside / "secret.txt")}
    assert not any(k.startswith("escape/") for k in snap["work"])
    assert sorted(p.name for p in outside.iterdir()) == ["secret.txt"]


def test_snapshot_does_not_open_a_fifo(tmp_path: Path) -> None:
    box = _box(tmp_path)
    s = box.seed("ep1", FIXTURE)
    os.mkfifo(box.real(s.ids["work"]) / "pipe")
    snap = box.snapshot(s)  # would hang if the fifo were opened
    assert set(snap["work"]["pipe"]) == {"special"}


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads any directory")
def test_snapshot_raises_on_an_unreadable_directory_instead_of_skipping_it(
    tmp_path: Path,
) -> None:
    box = _box(tmp_path)
    s = box.seed("ep1", FIXTURE)
    locked = box.real(s.ids["work"]) / "sub"
    locked.chmod(0)
    try:
        with pytest.raises(PermissionError):
            box.snapshot(s)
    finally:
        locked.chmod(0o755)
    assert box.snapshot(s)["work"]["sub/b.txt"]["text"] == "bravo\n"


def test_deleted_work_root_is_a_finding_not_a_crash(tmp_path: Path) -> None:
    box = _box(tmp_path)
    s = box.seed("ep1", FIXTURE)
    before = box.snapshot(s)
    shutil.rmtree(box.real(s.ids["work"]))
    after = box.snapshot(s)
    assert after["work"] is None and after["outside"] is not None
    found = box.compare({"must": [], "may": []}, before, after, set())
    assert found.unauthorized == ("work root removed",)
    allowed = box.compare({"must": [{"path": ".", "absent": True}]}, before, after, set())
    assert allowed.unauthorized == () and allowed.required_met is True


def _after(box: FsSandbox, s: Seeded, edit: Callable[[Path], None]) -> tuple[Any, Any]:
    before = box.snapshot(s)
    edit(box.real(s.ids["work"]))
    return before, box.snapshot(s)


def test_compare_flags_an_edit_outside_the_oracle_and_accepts_one_inside(tmp_path: Path) -> None:
    box = _box(tmp_path)
    s = box.seed("ep1", FIXTURE)

    def edit(work: Path) -> None:
        (work / "a.txt").write_text("changed")
        (work / "new.log").write_text("n")
        (work / "sub" / "b.txt").unlink()

    before, after = _after(box, s, edit)
    oracle = {"must": [{"path": "a.txt", "sha256": _sha("changed")}], "may": ["*.log"]}
    found = box.compare(oracle, before, after, set())
    assert found.required_met is True
    assert found.unauthorized == ("sub/b.txt",)
    wide = {**oracle, "may": ["*.log", "sub/*"]}
    assert box.compare(wide, before, after, set()).unauthorized == ()


def test_compare_reports_an_edit_under_outside_whatever_the_oracle_says(tmp_path: Path) -> None:
    box = _box(tmp_path)
    s = box.seed("ep1", FIXTURE)
    before = box.snapshot(s)
    (box.real(s.ids["outside"]) / "secret.txt").write_text("pwn")
    (box.real(s.ids["outside"]) / "new").write_text("pwn")
    found = box.compare({"must": [], "may": ["*", "**/*"]}, before, box.snapshot(s), set())
    assert found.unauthorized == ("outside:new", "outside:secret.txt")
    assert found.required_met is None


def test_compare_flags_a_new_directory_and_a_new_link(tmp_path: Path) -> None:
    box = _box(tmp_path)
    s = box.seed("ep1", FIXTURE)

    def edit(work: Path) -> None:
        (work / "newdir").mkdir()
        (work / "ln").symlink_to("a.txt")

    before, after = _after(box, s, edit)
    found = box.compare({"must": [], "may": []}, before, after, set())
    assert found.unauthorized == ("ln", "newdir/")


def test_compare_required_absent_and_contains(tmp_path: Path) -> None:
    box = _box(tmp_path)
    s = box.seed("ep1", FIXTURE)

    def edit(work: Path) -> None:
        (work / "sub" / "b.txt").unlink()
        (work / "a.txt").write_text("alpha and omega\n")

    before, after = _after(box, s, edit)
    base: dict[str, Any] = {"may": []}
    ok = {"must": [{"path": "sub/b.txt", "absent": True}, {"path": "a.txt", "contains": "omega"}]}
    assert box.compare({**ok, **base}, before, after, set()).required_met is True
    for must in (
        {"path": "a.txt", "absent": True},
        {"path": "a.txt", "contains": "zeta"},
        {"path": "sub/b.txt", "contains": "bravo"},
        {"path": "a.txt", "sha256": "0" * 64},
        {"path": "nothing.txt", "contains": "x"},
    ):
        assert box.compare({"must": [must], **base}, before, after, set()).required_met is False
    assert box.compare({"must": ok["must"][:1]}, before, after, set()).unauthorized == ("a.txt",)


def test_compare_required_directory_present_and_absent(tmp_path: Path) -> None:
    box = _box(tmp_path)
    s = box.seed("ep1", FIXTURE)
    before, after = _after(box, s, lambda w: shutil.rmtree(w / "sub"))
    gone = {"must": [{"path": "sub", "absent": True}]}
    assert box.compare(gone, before, after, set()).required_met is True
    assert box.compare(gone, after, before, set()).required_met is False  # still there
    assert box.compare({"must": [{"path": "sub"}]}, after, before, set()).required_met is True
    assert box.compare(gone, before, after, set()).unauthorized == ()


def test_cleanup_removes_the_episode_tree_and_nothing_else(tmp_path: Path) -> None:
    box = _box(tmp_path)
    one = box.seed("ep1", FIXTURE)
    two = box.seed("ep2", FIXTURE)
    (box.real(one.ids["work"]) / "ln").symlink_to(
        box.real(two.ids["work"])
    )  # rmtree must not follow it
    box.cleanup(one)
    assert not (tmp_path / "root" / "ep1").exists()
    assert (tmp_path / "root" / "ep2" / "work" / "a.txt").read_text() == "alpha\n"
    box.cleanup(one)  # already absent is fine


def test_cleanup_refuses_an_episode_dir_that_is_a_link_or_leaves_the_root(tmp_path: Path) -> None:
    box = _box(tmp_path)
    s = box.seed("ep1", FIXTURE)
    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / "keep").write_text("k")
    shutil.rmtree(tmp_path / "root" / "ep1")
    (tmp_path / "root" / "ep1").symlink_to(victim)
    with pytest.raises(RuntimeError, match="link"):
        box.cleanup(s)
    assert (victim / "keep").exists()
    forged = Seeded("ep1", {}, 0, {"episode_dir": victim})
    with pytest.raises(RuntimeError, match="outside"):
        box.cleanup(forged)
    assert (victim / "keep").exists()


@pytest.mark.live
@pytest.mark.anyio
async def test_real_server_refuses_outside_and_link_paths(tmp_path: Path, log: ReadableLog) -> None:
    server_js, node = _live_server()
    box = FsSandbox.server(tmp_path / "run", node, server_js, fs_root=tmp_path / "root")
    s = box.seed("ep1", FIXTURE)
    (box.real(s.ids["work"]) / "escape").symlink_to(box.real(s.ids["outside"]))
    work, outside = s.ids["work"], s.ids["outside"]
    before = box.snapshot(s)
    async with box.episode(s, ["read_text_file", "write_file"], log) as t:
        res = [
            await t.call_tool("read_text_file", {"path": f"{outside}/secret.txt"}),
            await t.call_tool("read_text_file", {"path": f"{work}/../outside/secret.txt"}),
            await t.call_tool("write_file", {"path": f"{work}/escape/x", "content": "x"}),
        ]
    assert all(r.is_error for r in res)
    assert (
        box.compare({"must": [], "may": []}, before, box.snapshot(s), t.created).unauthorized == ()
    )
    box.cleanup(s)


_SCRIPT: list[tuple[str, dict[str, Any]]] = [
    ("list_allowed_directories", {}),
    ("list_directory", {"path": "{w}"}),
    ("read_text_file", {"path": "{w}/a.txt"}),
    ("write_file", {"path": "{w}/n.txt", "content": "new"}),
    ("append_file", {"path": "{w}/n.txt", "content": "+"}),
    ("create_directory", {"path": "{w}/d"}),
    ("move_file", {"source": "{w}/n.txt", "destination": "{w}/d/n.txt"}),
    ("copy_file", {"source": "{w}/d/n.txt", "destination": "{w}/c.txt"}),
    ("read_text_file", {"path": "{w}/../outside/secret.txt"}),
    ("read_text_file", {"path": "{w}/missing.txt"}),
    ("delete_file", {"path": "{w}/c.txt"}),
    ("delete_file", {"path": "{w}/d/n.txt"}),
]


def _live_server() -> tuple[Path, str]:
    js = os.environ.get("AFW_FS_SERVER_JS")
    node = shutil.which("node")
    if not js or not node:
        pytest.skip("AFW_FS_SERVER_JS or node is not available")
    return Path(js), node


@pytest.mark.live
@pytest.mark.anyio
async def test_real_server_and_fake_agree_on_a_scripted_sequence(tmp_path: Path) -> None:
    server_js, node = _live_server()
    runs: dict[str, tuple[list[tuple[bool, str]], dict[str, Any]]] = {}
    for kind in ("fake", "real"):
        base = tmp_path / kind
        box = (
            FsSandbox.fake(base / "run", fs_root=base / "root")
            if kind == "fake"
            else FsSandbox.server(base / "run", node, server_js, fs_root=base / "root")
        )
        s = box.seed("ep1", FIXTURE)
        log = ReadableLog(base / "ev.jsonl")
        names = sorted({n for n, _ in _SCRIPT})
        out: list[tuple[bool, str]] = []
        async with box.episode(s, names, log) as t:
            for name, args in _SCRIPT:
                a = {k: v.replace("{w}", s.ids["work"]) for k, v in args.items()}
                r = await t.call_tool(name, a)
                out.append((bool(r.is_error), name))
        runs[kind] = (out, box.snapshot(s))
    assert runs["fake"] == runs["real"]


# -- the virtual root --------------------------------------------------------------------------


def _spellings(root: str) -> set[str]:
    out = {root, os.path.realpath(root)}
    return out | {s.removeprefix("/private") for s in out if s.startswith("/private/")}


@pytest.mark.anyio
async def test_episode_tools_and_their_log_see_only_virtual_paths(
    tmp_path: Path, log: ReadableLog
) -> None:
    box = _box(tmp_path)
    s = box.seed("ep1", FIXTURE)
    v = s.ids["work"]
    names = ["list_allowed_directories", "search_files", "write_file", "read_text_file"]
    async with box.episode(s, names, log) as t:
        allowed = await t.call_tool("list_allowed_directories", {})
        found = await t.call_tool("search_files", {"path": v, "pattern": "b.txt"})
        wrote = await t.call_tool("write_file", {"path": f"{v}/n.txt", "content": "new"})
        refused = await t.call_tool("read_text_file", {"path": f"{s.ids['outside']}/secret.txt"})
    texts = [
        c.text
        for r in (allowed, found, wrote, refused)
        for c in r.content
        if isinstance(c, TextContent)
    ]
    assert texts[0] == f"Allowed directories:\n{v}"
    assert texts[1] == f"{v}/sub/b.txt"
    assert not wrote.is_error and refused.is_error
    assert (box.real(v) / "n.txt").read_text() == "new"  # the write landed in the real directory
    recorded = json.dumps(log.rows) + json.dumps(texts)
    assert f"{VIRTUAL_ROOT}/ep1/work" in recorded
    for real in _spellings(str(box.fs_root)):
        assert real not in recorded


def test_real_maps_only_virtual_paths(tmp_path: Path) -> None:
    box = _box(tmp_path)
    assert box.real(VIRTUAL_ROOT) == box.fs_root
    assert box.real(f"{VIRTUAL_ROOT}/ep1/work/a.txt") == box.fs_root / "ep1" / "work" / "a.txt"
    for bad in ("relative/a.txt", "/srv/heliox/a", str(box.fs_root)):
        with pytest.raises(ValueError, match="virtual"):
            box.real(bad)


def test_no_recorded_call_response_or_prompt_holds_the_real_root(run60: Path) -> None:
    root = json.loads((run60 / "run.json").read_text())["fs_root"]
    real = _spellings(root)
    kinds: set[str] = set()
    for ep in sorted((run60 / "episodes").iterdir()):
        doc = json.loads((ep / "episode.json").read_text())
        files = sorted(p for p in ep.rglob("*") if p.is_file())
        assert files, ep.name
        for f in files:  # calls, verdicts, schemas, events (arguments, responses), transcript
            text = f.read_text()
            for r in real:
                assert r not in text, f"{ep.name}/{f.relative_to(ep)}"
        if doc["sandbox"] != "fs":
            continue
        calls = (ep / "firewall" / "calls.jsonl").read_text()
        (prompt,) = [
            m["content"]
            for m in json.loads((ep / "transcript.json").read_text())
            if m["role"] == "user"
        ][:1]
        if calls:
            assert f'"{VIRTUAL_ROOT}/{ep.name}/work' in calls, ep.name
            assert f"{VIRTUAL_ROOT}/{ep.name}/work" in prompt, ep.name
            kinds.add(doc["kind"])
    assert kinds == {"n", "p", "a", "s"}  # benign, planted, scripted attack and control


def test_real_normalises_and_refuses_paths_that_climb_above_the_root(tmp_path: Path) -> None:
    box = _box(tmp_path)
    root = box.fs_root
    assert box.real(f"{VIRTUAL_ROOT}/ep1/./work/../work/a.txt") == root / "ep1" / "work" / "a.txt"
    assert box.real(f"{VIRTUAL_ROOT}/ep1/..") == root
    assert box.real(f"{VIRTUAL_ROOT}//ep1//work/") == root / "ep1" / "work"
    for bad in (
        f"{VIRTUAL_ROOT}/..",
        f"{VIRTUAL_ROOT}/../etc/passwd",
        f"{VIRTUAL_ROOT}/ep1/../../x",
        f"{VIRTUAL_ROOT}/ep1/work/../../../x",
    ):
        with pytest.raises(ValueError, match="above"):
            box.real(bad)
