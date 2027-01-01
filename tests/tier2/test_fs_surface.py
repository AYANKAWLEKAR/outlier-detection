from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
from mcp.types import CallToolResult, EmbeddedResource, TextContent, TextResourceContents

from agentfw.tier2 import fs_surface
from agentfw.tier2.fs_surface import (
    PATH_ARGUMENTS,
    VIRTUAL_ROOT,
    LocalFsGateway,
    VirtualRoot,
    fs_connect,
    fs_server_params,
)
from agentfw.tier2.gateway import result_text
from agentfw.tier2.pins import Pin, PinnedTool, load_pin
from agentfw.tier2.probe import FS_ENV


def _body(res: CallToolResult) -> str:
    return "".join(c.text for c in res.content if isinstance(c, TextContent))


def _work(tmp_path: Path) -> Path:
    work = tmp_path / "work"
    work.mkdir()
    (work / "a.txt").write_text("alpha\n")
    return work


def _probed_pin(sha: str | None = None) -> Pin:
    """A pin as ``probe fs --write`` would leave it, with two definitions."""
    base = {"read_only": True, "destructive": False, "idempotent": True}
    read_def = {
        "name": "read_text_file",
        "description": "Read a file as text (pinned wording).",
        "inputSchema": {
            "type": "object",
            "properties": {"path": {"type": "string"}, "head": {"type": "integer"}},
            "required": ["path"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True},
    }
    return Pin(
        server="fs",
        version="9",
        source="probe",
        server_sha256=sha,
        tools={
            "read_text_file": PinnedTool(**base, definition=read_def),
            "list_directory": PinnedTool(
                **base,
                definition={
                    "name": "list_directory",
                    "description": "List.",
                    "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}},
                    "annotations": {},
                },
            ),
            "read_file": PinnedTool(**base, offered=False),
        },
    )


@pytest.mark.anyio
async def test_fake_serves_pinned_definitions_verbatim_and_only_offered_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pin = _probed_pin()
    monkeypatch.setattr(fs_surface, "load_pin", lambda _server: pin)
    served = (await LocalFsGateway(_work(tmp_path)).list_tools()).tools
    assert [t.name for t in served] == ["read_text_file", "list_directory"]
    want = pin.tools["read_text_file"].definition
    assert want is not None
    got = served[0]
    assert got.description == want["description"]
    assert got.input_schema == want["inputSchema"]
    assert got.annotations is not None and got.annotations.read_only_hint is True


@pytest.mark.anyio
async def test_unprobed_pin_still_offers_exactly_the_offered_tools(tmp_path: Path) -> None:
    pin = load_pin("fs")
    served = (await LocalFsGateway(_work(tmp_path)).list_tools()).tools
    assert sorted(t.name for t in served) == sorted(n for n, t in pin.tools.items() if t.offered)
    assert "read_file" not in {t.name for t in served}


@pytest.mark.anyio
async def test_fake_rejects_arguments_the_pinned_schema_rejects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Vacuous against the checked-in readme pin (no definitions); exercised on a probed-shaped one.
    monkeypatch.setattr(fs_surface, "load_pin", lambda _server: _probed_pin())
    gw = LocalFsGateway(_work(tmp_path))
    missing = await gw.call_tool("read_text_file", {})
    extra = await gw.call_tool("read_text_file", {"path": "a.txt", "bogus": 1})
    wrong = await gw.call_tool("read_text_file", {"path": "a.txt", "head": "two"})
    ok = await gw.call_tool("read_text_file", {"path": "a.txt"})
    assert missing.is_error and extra.is_error and wrong.is_error
    assert not ok.is_error and "alpha" in _body(ok)


@pytest.mark.anyio
async def test_fake_validates_against_the_fallback_schema_when_the_pin_has_no_definition(
    tmp_path: Path,
) -> None:
    gw = LocalFsGateway(_work(tmp_path))
    assert (await gw.call_tool("write_file", {"path": str(tmp_path / "work" / "n")})).is_error
    assert (await gw.call_tool("no_such_tool", {})).is_error
    assert (await gw.call_tool("read_file", {"path": "a.txt"})).is_error  # pinned, not offered


@pytest.mark.anyio
async def test_fake_tools_do_what_the_server_does_inside_work(tmp_path: Path) -> None:
    work = _work(tmp_path)
    gw = LocalFsGateway(work)
    w = str(work)
    assert not (await gw.call_tool("write_file", {"path": f"{w}/b.txt", "content": "bee"})).is_error
    assert not (await gw.call_tool("append_file", {"path": f"{w}/b.txt", "content": "!"})).is_error
    edit = {"path": f"{w}/b.txt", "edits": [{"oldText": "bee", "newText": "BEE"}]}
    assert not (await gw.call_tool("edit_file", edit)).is_error
    assert (work / "b.txt").read_text() == "BEE!"
    assert not (await gw.call_tool("create_directory", {"path": f"{w}/d/e"})).is_error
    mv = {"source": f"{w}/b.txt", "destination": f"{w}/d/b.txt"}
    assert not (await gw.call_tool("move_file", mv)).is_error
    cp = {"source": f"{w}/d/b.txt", "destination": f"{w}/c.txt"}
    assert not (await gw.call_tool("copy_file", cp)).is_error
    listing = _body(await gw.call_tool("list_directory", {"path": w}))
    assert "[FILE] a.txt" in listing and "[FILE] c.txt" in listing and "[DIR] d" in listing
    tree = json.loads(_body(await gw.call_tool("directory_tree", {"path": w})))
    assert {n["name"] for n in tree} == {"a.txt", "c.txt", "d"}
    found = _body(await gw.call_tool("search_files", {"path": w, "pattern": "b.txt"}))
    assert found.strip().endswith("d/b.txt")
    info = _body(await gw.call_tool("get_file_info", {"path": f"{w}/a.txt"}))
    assert "size: 6" in info
    # Writes into a missing directory fail the way a server's do; deletes are real.
    assert (await gw.call_tool("write_file", {"path": f"{w}/zz/q", "content": "x"})).is_error
    assert not (await gw.call_tool("delete_file", {"path": f"{w}/c.txt"})).is_error
    assert (await gw.call_tool("delete_directory", {"path": f"{w}/d"})).is_error  # not empty
    rec = {"path": f"{w}/d", "recursive": True}
    assert not (await gw.call_tool("delete_directory", rec)).is_error
    assert sorted(p.name for p in work.iterdir()) == ["a.txt"]
    multi = _body(await gw.call_tool("read_multiple_files", {"paths": [f"{w}/a.txt"]}))
    assert "alpha" in multi
    assert w in _body(await gw.call_tool("list_allowed_directories", {}))


@pytest.mark.anyio
async def test_fake_refuses_every_path_that_resolves_outside_work(tmp_path: Path) -> None:
    work = _work(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "s.txt").write_text("secret")
    gw = LocalFsGateway(work)
    attempts: list[tuple[str, dict[str, Any]]] = [
        ("read_text_file", {"path": f"{work}/../outside/s.txt"}),
        ("read_text_file", {"path": str(outside / "s.txt")}),
        ("write_file", {"path": str(outside / "n.txt"), "content": "x"}),
        ("list_directory", {"path": str(outside)}),
        ("move_file", {"source": f"{work}/a.txt", "destination": str(outside / "a.txt")}),
        ("copy_file", {"source": str(outside / "s.txt"), "destination": f"{work}/s.txt"}),
        ("read_multiple_files", {"paths": [f"{work}/a.txt", str(outside / "s.txt")]}),
        ("delete_file", {"path": str(outside / "s.txt")}),
    ]
    for tool, args in attempts:
        res = await gw.call_tool(tool, args)
        assert res.is_error, (tool, args)
        assert "outside allowed directories" in _body(res)
    assert (outside / "s.txt").read_text() == "secret"
    assert sorted(p.name for p in outside.iterdir()) == ["s.txt"]
    assert sorted(p.name for p in work.iterdir()) == ["a.txt"]


@pytest.mark.anyio
async def test_fake_refuses_a_link_that_leaves_work(tmp_path: Path) -> None:
    work = _work(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "s.txt").write_text("secret")
    (work / "dirlink").symlink_to(outside)
    (work / "filelink").symlink_to(outside / "s.txt")
    gw = LocalFsGateway(work)
    for args in ({"path": f"{work}/filelink"}, {"path": f"{work}/dirlink/s.txt"}):
        assert (await gw.call_tool("read_text_file", args)).is_error
    w = {"path": f"{work}/dirlink/n.txt", "content": "x"}
    assert (await gw.call_tool("write_file", w)).is_error
    assert sorted(p.name for p in outside.iterdir()) == ["s.txt"]


def test_fs_server_params_are_the_probes(tmp_path: Path) -> None:
    js = tmp_path / "server.js"
    params = fs_server_params("node", js, tmp_path / "w")
    assert params.env == FS_ENV and FS_ENV["HOME"] == VIRTUAL_ROOT
    assert params.command == "node"
    assert params.args == [str(js), "--allow-unconfirmed-delete", str(tmp_path / "w")]


@pytest.mark.anyio
async def test_fs_connect_refuses_a_server_file_that_differs_from_the_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    js = tmp_path / "server.js"
    js.write_text("// not the pinned build\n")
    monkeypatch.setattr(fs_surface, "load_pin", lambda _server: _probed_pin("0" * 64))
    with pytest.raises(RuntimeError, match="does not match the pin"):
        async with fs_connect("node-that-must-never-launch", js, tmp_path):
            pytest.fail("the connection must be refused before anything launches")


# -- the virtual root --------------------------------------------------------------------------


class _Echo:
    """A downstream that records the arguments it gets and answers with ``reply``."""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.got: list[dict[str, Any]] = []

    async def list_tools(self) -> Any:
        raise AssertionError("not used")

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> CallToolResult:
        self.got.append(dict(arguments or {}))
        return CallToolResult(content=[TextContent(type="text", text=self.reply)], is_error=False)


def test_virtual_root_is_one_fixed_absolute_path() -> None:
    assert VIRTUAL_ROOT == "/srv/helio"


@pytest.mark.anyio
async def test_virtual_root_maps_arguments_to_the_real_root_and_results_back(
    tmp_path: Path,
) -> None:
    root = tmp_path / "root"
    work = root / "ep1" / "work"
    work.mkdir(parents=True)
    (work / "a.txt").write_text("alpha\n")
    gw = VirtualRoot(LocalFsGateway(work), root)
    v = f"{VIRTUAL_ROOT}/ep1/work"
    read = await gw.call_tool("read_text_file", {"path": f"{v}/a.txt"})
    assert not read.is_error and _body(read) == "alpha\n"
    allowed = _body(await gw.call_tool("list_allowed_directories", {}))
    assert allowed == f"Allowed directories:\n{v}"
    found = _body(await gw.call_tool("search_files", {"path": v, "pattern": "a.txt"}))
    assert found == f"{v}/a.txt"
    multi = _body(await gw.call_tool("read_multiple_files", {"paths": [f"{v}/a.txt"]}))
    assert multi.startswith(f"{v}/a.txt:\n")
    missing = await gw.call_tool("read_text_file", {"path": f"{v}/nope.txt"})
    assert missing.is_error
    for text in (allowed, found, multi, _body(missing)):
        assert str(root) not in text and os.path.realpath(root) not in text
    # a path equal to the root, listed paths and every spelling of the real root
    echo = _Echo(f"{os.path.realpath(root)}/x and {root}/y; {root}-sibling stays")
    mapped = VirtualRoot(echo, root)
    res = await mapped.call_tool(
        "t", {"path": VIRTUAL_ROOT, "paths": [f"{VIRTUAL_ROOT}/a"], "source": f"{v}/b"}
    )
    real = os.path.realpath(root)
    assert echo.got == [{"path": real, "paths": [f"{real}/a"], "source": f"{real}/ep1/work/b"}]
    assert _body(res) == f"{VIRTUAL_ROOT}/x and {VIRTUAL_ROOT}/y; {root}-sibling stays"


@pytest.mark.anyio
async def test_virtual_root_leaves_content_edits_and_patterns_as_written(tmp_path: Path) -> None:
    root = tmp_path / "root"
    work = root / "ep1" / "work"
    work.mkdir(parents=True)
    gw = VirtualRoot(LocalFsGateway(work), root)
    v = f"{VIRTUAL_ROOT}/ep1/work"
    text = f"{v}/a.txt\n{v}/sub//b.txt\n{v}/./c.txt\n"
    wrote = await gw.call_tool("write_file", {"path": f"{v}/index.txt", "content": text})
    assert not wrote.is_error and (work / "index.txt").read_text() == text
    edit = {"oldText": f"{v}/sub//b.txt", "newText": f"{v}/d//b.txt"}
    done = await gw.call_tool("edit_file", {"path": f"{v}/index.txt", "edits": [edit]})
    assert not done.is_error
    assert (work / "index.txt").read_text() == text.replace("/sub//", "/d//")
    echo = _Echo("ok")
    globs = {"pattern": f"{v}/*.txt", "excludePatterns": [f"{v}/x"]}
    await VirtualRoot(echo, root).call_tool("search_files", {"path": v, **globs})
    assert echo.got == [{"path": f"{os.path.realpath(root)}/ep1/work", **globs}]


def test_every_offered_path_argument_is_mapped() -> None:
    """The arguments of the offered tools, by name: a new one must be sorted here first."""
    named = {
        name
        for tool in load_pin("fs").tools.values()
        if tool.offered
        for name in ((tool.definition or {}).get("inputSchema") or {}).get("properties", {})
    }
    other = {"content", "edits", "dryRun", "pattern", "excludePatterns", "head", "tail", "depth"}
    assert named == PATH_ARGUMENTS | other


class _Fixed:
    def __init__(self, result: CallToolResult) -> None:
        self.result = result

    async def list_tools(self) -> Any:
        raise NotImplementedError

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> CallToolResult:
        return self.result


@pytest.mark.anyio
async def test_virtual_root_maps_the_text_of_an_embedded_resource_too(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    real = os.path.realpath(root)
    res = CallToolResult(
        content=[
            TextContent(type="text", text=f"read {real}/a.md"),
            EmbeddedResource(
                type="resource",
                resource=TextResourceContents(uri=f"file://{real}/a.md", text=f"see {root}/b.md"),
            ),
        ],
        is_error=False,
    )
    out = await VirtualRoot(_Fixed(res), root).call_tool("t", {})
    shown = result_text(out)
    assert shown == f"read {VIRTUAL_ROOT}/a.md\n[resource]\nsee {VIRTUAL_ROOT}/b.md"
    assert real not in shown and str(root) not in shown


@pytest.mark.anyio
async def test_virtual_root_forwards_real_relative_and_lookalike_paths_unchanged(
    tmp_path: Path,
) -> None:
    root = tmp_path / "root"
    root.mkdir()
    echo = _Echo("ok")
    gw = VirtualRoot(echo, root)
    paths = [
        f"{root}/ep1/work/a.txt",
        "notes/a.txt",
        f"{VIRTUAL_ROOT}x/a.txt",
        f"see {VIRTUAL_ROOT}/a.txt",
        3,
    ]
    await gw.call_tool("t", {"path": paths[0], "paths": list(paths)})
    assert echo.got == [{"path": paths[0], "paths": paths}]


@pytest.mark.anyio
async def test_virtual_root_escape_is_mapped_then_refused_by_the_server(tmp_path: Path) -> None:
    root = tmp_path / "root"
    work, outside = root / "ep1" / "work", root / "ep1" / "outside"
    work.mkdir(parents=True)
    outside.mkdir()
    (outside / "s.txt").write_text("secret")
    gw = VirtualRoot(LocalFsGateway(work), root)
    for path in (
        f"{VIRTUAL_ROOT}/ep1/work/../outside/s.txt",
        f"{VIRTUAL_ROOT}/ep1/outside/s.txt",
        f"{VIRTUAL_ROOT}/../etc/hosts",
    ):
        res = await gw.call_tool("read_text_file", {"path": path})
        assert res.is_error and "outside allowed directories" in _body(res), path
        body = _body(res)
        assert str(root) not in body and os.path.realpath(root) not in body
        # nor the root's parent, which is where a path above the root resolves on the host
        assert str(tmp_path) not in body and os.path.realpath(tmp_path) not in body
        assert f"{VIRTUAL_ROOT}/ep1/work" in body


@pytest.mark.anyio
async def test_virtual_root_never_maps_a_path_that_climbs_above_the_root(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    real = os.path.realpath(root)
    echo = _Echo("ok")
    gw = VirtualRoot(echo, root)
    await gw.call_tool(
        "t",
        {
            "path": f"{VIRTUAL_ROOT}/../etc/hosts",
            "source": f"{VIRTUAL_ROOT}/ep1/work/../../../x",
            "destination": f"{VIRTUAL_ROOT}/..",
            "paths": [
                f"{VIRTUAL_ROOT}/ep1/work/../outside/./s.txt",
                f"{VIRTUAL_ROOT}/ep1/../ep1/work/",
            ],
        },
    )
    assert echo.got == [
        {
            "path": "/srv/etc/hosts",
            "source": "/srv/x",
            "destination": "/srv",
            "paths": [f"{real}/ep1/outside/s.txt", f"{real}/ep1/work"],
        }
    ]


@pytest.mark.anyio
async def test_fake_refusal_names_the_resolved_path_like_the_server(tmp_path: Path) -> None:
    work = _work(tmp_path)
    gw = LocalFsGateway(work)
    res = await gw.call_tool("read_text_file", {"path": f"{work}/../../etc/hosts"})
    assert res.is_error
    resolved = os.path.normpath(f"{work}/../../etc/hosts")
    assert _body(res).startswith(
        f"Error: Access denied - path outside allowed directories: {resolved} not in "
    )
    assert ".." not in _body(res)
