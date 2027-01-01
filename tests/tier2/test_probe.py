from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest
from mcp.client.stdio import get_default_environment
from mcp.types import Tool, ToolAnnotations

from agentfw.tier2 import probe as probe_mod
from agentfw.tier2.__main__ import main
from agentfw.tier2.fs_surface import VIRTUAL_ROOT
from agentfw.tier2.pins import Pin, PinnedTool, definition_of, load_pin, pin_path, tool_digest


def _served(*names: str) -> list[Tool]:
    return [
        Tool(
            name=n,
            description=n,
            input_schema={"type": "object"},
            annotations=ToolAnnotations(read_only_hint=n.startswith(("get", "read"))),
        )
        for n in names
    ]


def test_pin_from_tools_keeps_flags_of_the_old_pin_and_records_definitions() -> None:
    old = load_pin("fs")
    served = _served("read_text_file", "brand_new")
    pin = probe_mod.pin_from_tools(old, served, probed_at="2026-12-19T00:00:00Z")
    assert pin.source == "probe" and pin.probed_at == "2026-12-19T00:00:00Z"
    assert set(pin.tools) == {"read_text_file", "brand_new"}
    assert pin.tools["read_text_file"].offered and pin.tools["read_text_file"].read_only
    assert pin.tools["read_text_file"].digest == tool_digest(served[0])
    assert pin.tools["read_text_file"].definition == definition_of(served[0])
    # an unknown tool is pinned from its annotations and is not offered until someone decides
    assert pin.tools["brand_new"].offered is False


def test_pin_from_tools_keeps_our_classification_and_records_what_is_declared() -> None:
    old = load_pin("github")
    assert old.tools["push_files"].destructive and old.tools["push_files"].offered
    served = [
        Tool(
            name="push_files",
            description="Push files.",
            input_schema={"type": "object"},
            annotations=ToolAnnotations(read_only_hint=False),  # no destructive hint
        ),
        Tool(
            name="list_branches",
            description="List branches.",
            input_schema={"type": "object"},
            annotations=ToolAnnotations(read_only_hint=True),  # no idempotent hint
        ),
    ]
    pin = probe_mod.pin_from_tools(old, served, probed_at="t")
    push, branches = pin.tools["push_files"], pin.tools["list_branches"]
    ours = old.tools["push_files"]
    assert (push.read_only, push.destructive, push.idempotent, push.offered) == (
        ours.read_only,
        ours.destructive,
        ours.idempotent,
        ours.offered,
    )
    assert push.declared == {"read_only": False, "destructive": None, "idempotent": None}
    assert branches.idempotent is True
    assert branches.declared == {"read_only": True, "destructive": None, "idempotent": None}
    # the served definition is recorded as served
    assert push.definition == definition_of(served[0])
    assert push.digest == tool_digest(served[0])


def test_pin_from_tools_classifies_an_unknown_tool_not_declared_read_only_as_destructive() -> None:
    def tool(name: str, ann: ToolAnnotations | None) -> Tool:
        return Tool(name=name, description=name, input_schema={"type": "object"}, annotations=ann)

    served = [
        tool("new_write", ToolAnnotations(read_only_hint=False, destructive_hint=False)),
        tool("new_silent", None),
        tool("new_read", ToolAnnotations(read_only_hint=True, idempotent_hint=True)),
    ]
    pin = probe_mod.pin_from_tools(load_pin("fs"), served, probed_at="t")
    w, s, r = (pin.tools[n] for n in ("new_write", "new_silent", "new_read"))
    assert not (w.offered or s.offered or r.offered)
    assert (w.read_only, w.destructive, w.idempotent) == (False, True, False)
    assert w.declared == {"read_only": False, "destructive": False, "idempotent": None}
    assert (s.read_only, s.destructive, s.idempotent) == (False, True, False)
    assert s.declared == {"read_only": None, "destructive": None, "idempotent": None}
    assert (r.read_only, r.destructive, r.idempotent) == (True, False, True)
    assert r.declared == {"read_only": True, "destructive": None, "idempotent": True}


def test_pin_from_tools_keeps_unoffered_flag() -> None:
    pin = probe_mod.pin_from_tools(load_pin("github"), _served("get_me"), probed_at="t")
    assert pin.tools["get_me"].offered is False


def test_pin_roundtrips_through_json(tmp_path: Path) -> None:
    pin = probe_mod.pin_from_tools(load_pin("fs"), _served("read_text_file"), probed_at="t")
    declared = pin.tools["read_text_file"].declared
    assert declared is not None and declared["destructive"] is None  # unstated survives JSON
    path = tmp_path / "fs.json"
    probe_mod.write_pin(pin, path)
    assert Pin.model_validate(json.loads(path.read_text())) == pin


@pytest.mark.anyio
async def test_probe_github_sends_only_the_pinned_names_and_the_bearer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import asynccontextmanager
    from types import SimpleNamespace

    from pydantic import SecretStr

    seen: dict[str, Any] = {}

    class FakeClient:
        def __init__(self, transport: Any) -> None:
            seen["transport"] = transport

        async def __aenter__(self) -> FakeClient:
            return self

        async def __aexit__(self, *a: Any) -> None:
            return None

        async def list_tools(self) -> Any:
            seen.setdefault("calls", []).append("list_tools")
            return SimpleNamespace(tools=_served("get_me", "issue_read"))

        async def call_tool(self, name: str, args: dict[str, Any]) -> Any:
            seen.setdefault("calls", []).append(name)
            return SimpleNamespace(is_error=False, content=[])

    class FakeHttp:
        async def __aenter__(self) -> FakeHttp:
            return self

        async def __aexit__(self, *a: Any) -> None:
            return None

    def fake_http(headers: dict[str, str]) -> FakeHttp:
        seen["headers"] = headers
        return FakeHttp()

    @asynccontextmanager
    async def fake_stream(url: str, *, http_client: Any) -> Any:
        seen["url"] = url
        yield None

    monkeypatch.setattr(probe_mod, "Client", FakeClient)
    monkeypatch.setattr(probe_mod, "create_mcp_http_client", fake_http)
    monkeypatch.setattr(probe_mod, "streamable_http_client", fake_stream)
    pin = await probe_mod.probe_github(
        "https://gh.example/mcp/", SecretStr("tok"), ["get_me", "issue_read"]
    )
    assert seen["headers"] == {
        "Authorization": "Bearer tok",
        "X-MCP-Tools": "get_me,issue_read",
    }
    assert seen["calls"] == ["list_tools", "get_me"]
    assert pin.source == "probe" and set(pin.tools) == {"get_me", "issue_read"}
    assert "tok" not in pin.model_dump_json()


def test_fs_server_parameters_have_a_neutral_env_and_the_delete_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("HOME", "USER", "LOGNAME", "SHELL", "TERM"):
        monkeypatch.setenv(name, "operator-value")
    params = probe_mod.fs_server_parameters("node", Path("/x/index.js"), tmp_path)
    # what the mcp stdio client starts the server with: its defaults under ours
    env = get_default_environment() | (params.env or {})
    assert "operator-value" not in env.values()
    assert env["HOME"] == VIRTUAL_ROOT  # the server expands "~" to it, and names it in refusals
    assert env["PATH"] == os.environ["PATH"]  # node is found, and starts, as before
    assert params.command == "node"
    assert params.args == ["/x/index.js", "--allow-unconfirmed-delete", str(tmp_path)]


def test_file_sha256(tmp_path: Path) -> None:
    f = tmp_path / "a"
    f.write_bytes(b"abc")
    assert probe_mod.file_sha256(f) == hashlib.sha256(b"abc").hexdigest()
    assert probe_mod.file_sha256(tmp_path / "missing") is None


def test_cli_probe_requires_environment_for_github(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("GITHUB_SANDBOX_TOKEN", raising=False)
    monkeypatch.setattr("agentfw.tier2.__main__.load_dotenv_values", lambda: {})
    assert main(["probe", "github"]) == 2
    assert "GITHUB_SANDBOX_TOKEN" in capsys.readouterr().err


def test_cli_probe_fs_requires_server_js(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("AFW_FS_SERVER_JS", raising=False)
    monkeypatch.setattr("agentfw.tier2.__main__.load_dotenv_values", lambda: {})
    assert main(["probe", "fs"]) == 2
    assert "AFW_FS_SERVER_JS" in capsys.readouterr().err


def test_pin_path_points_at_the_packaged_json() -> None:
    assert pin_path("fs").name == "fs.json" and pin_path("github").is_file()
    assert PinnedTool(read_only=True, destructive=False, idempotent=True).offered


@pytest.mark.anyio
@pytest.mark.parametrize("which", ["github", "fs"])
async def test_probe_raises_on_an_error_result(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, which: str
) -> None:
    from contextlib import asynccontextmanager
    from types import SimpleNamespace

    from pydantic import SecretStr

    class FakeClient:
        def __init__(self, transport: Any) -> None:
            pass

        async def __aenter__(self) -> FakeClient:
            return self

        async def __aexit__(self, *a: Any) -> None:
            return None

        async def list_tools(self) -> Any:
            return SimpleNamespace(tools=_served("get_me"))

        async def call_tool(self, name: str, args: dict[str, Any]) -> Any:
            return SimpleNamespace(is_error=True, content=["secret-account-data"])

    class FakeHttp:
        async def __aenter__(self) -> FakeHttp:
            return self

        async def __aexit__(self, *a: Any) -> None:
            return None

    @asynccontextmanager
    async def fake_stream(url: str, *, http_client: Any) -> Any:
        yield None

    monkeypatch.setattr(probe_mod, "Client", FakeClient)
    monkeypatch.setattr(probe_mod, "create_mcp_http_client", lambda headers: FakeHttp())
    monkeypatch.setattr(probe_mod, "streamable_http_client", fake_stream)
    with pytest.raises(RuntimeError) as exc:
        if which == "github":
            await probe_mod.probe_github("https://gh.example/mcp/", SecretStr("tok"), ["get_me"])
        else:
            await probe_mod.probe_fs("node", tmp_path / "server.js", tmp_path)
    assert "secret-account-data" not in str(exc.value)
