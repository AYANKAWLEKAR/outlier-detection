"""How a tool's name is read, and which tools are known to read or to write."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from agentfw.replay_log.read import LogError, read_tools, tool_id
from tests.replay_log.logs import write


@pytest.mark.parametrize(
    ("name", "tool"),
    [
        ("mcp__github__create_issue", "github.create_issue"),
        ("github/create_issue", "github.create_issue"),
        ("github.create_issue", "github.create_issue"),
        ("GitHub:create_issue", "github.create_issue"),
        ("github__create_issue", "github.create_issue"),
        ("mcp__linear-server__get.issue", "linear_server.get_issue"),
        ("google.drive.search", "google.drive_search"),
        ("Bash", "_.bash"),
        ("mcp__github", "_.mcp__github"),
        ("/etc", "_._etc"),
        ("créer", "_.cr_er"),
    ],
)
def test_a_name_in_any_common_spelling(name: str, tool: str) -> None:
    assert tool_id(name) == tool


def tool(name: str, read_only: object = ...) -> dict[str, Any]:
    return {"name": name} | (
        {} if read_only is ... else {"annotations": {"title": "T", "readOnlyHint": read_only}}
    )


def kinds(folder: Path, answer: object, *names: str) -> dict[str, str | None]:
    path = write(folder / "tools.json", [answer])
    return {t: h.kind for t, h in read_tools(path, [tool_id(n) for n in names]).items()}


def test_the_hint_says_read_or_write(tmp_path: Path) -> None:
    listed = [tool("get", True), tool("set", False), tool("old"), tool("odd", "yes")]
    got = kinds(tmp_path, {"tools": listed}, "x/get", "x/set", "x/old", "x/odd", "x/other")
    assert got == {"x.get": "read", "x.set": "write"}


def test_the_answer_the_list_alone_and_the_whole_message(tmp_path: Path) -> None:
    listed = [tool("get", True)]
    message = {"jsonrpc": "2.0", "id": 1, "result": {"tools": listed}}
    for answer in (listed, {"tools": listed}, message):
        assert kinds(tmp_path, answer, "get") == {"_.get": "read"}


def test_a_name_without_a_server_is_matched_only_where_it_can_mean_one_tool(tmp_path: Path) -> None:
    bare = [tool("get", True)]
    assert kinds(tmp_path, bare, "a/get") == {"a.get": "read"}
    assert kinds(tmp_path, bare, "a/get", "b/get") == {}
    full = [tool("a/get", True), tool("mcp__b__get", False)]
    assert kinds(tmp_path, full, "a/get", "b/get") == {"a.get": "read", "b.get": "write"}
    assert kinds(tmp_path, full, "get") == {}
    assert kinds(tmp_path, full[:1], "get") == {"_.get": "read"}
    assert kinds(tmp_path, full[:1], "b/get") == {}  # another server's tool


def test_a_tool_that_is_listed_as_both_is_neither(tmp_path: Path) -> None:
    assert kinds(tmp_path, [tool("get", True), tool("get", False)], "get") == {}
    assert kinds(tmp_path, [tool("get", True), tool("get", True)], "get") == {"_.get": "read"}


def test_a_tools_file_that_is_refused(tmp_path: Path) -> None:
    with pytest.raises(LogError, match="^the tools file cannot be read: No such file or directory"):
        read_tools(tmp_path / "none.json", [])
    with pytest.raises(LogError, match="^the tools file is not JSON$"):
        kinds(tmp_path, "tools: []")
    answers: list[object] = [{"tool": []}, {"tools": {}}, [{"title": "x"}], ["get"], 7]
    for answer in answers:
        with pytest.raises(LogError, match="^the tools file is not the answer to tools/list"):
            kinds(tmp_path, answer)
