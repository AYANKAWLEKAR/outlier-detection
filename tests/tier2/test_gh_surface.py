from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import pytest
from mcp.types import CallToolResult, TextContent
from pydantic import SecretStr

from agentfw.tier2 import gh_surface
from agentfw.tier2.gateway import AllowlistTools
from agentfw.tier2.gh_rest import DEFAULT_PAUSE_S
from agentfw.tier2.gh_surface import (
    GITHUB_MCP_URL,
    GUARD_TABLE,
    NEVER_REQUESTED,
    FakeGitHubGateway,
    github_connect,
    github_fault,
    guard_table_gaps,
    repo_guard,
)
from agentfw.tier2.gh_world import FakeGitHub, GitHubSandbox
from agentfw.tier2.pins import Pin, PinnedTool, load_pin
from agentfw.tier2.sandbox import DefinitionDrift, Seeded
from tests.tier2.conftest import ReadableLog

EP = "ep1"
PREFIX = f"ws/{EP}/"
OWN = {"owner": "helio", "repo": "ops-desk"}
OTHER_REPO = {"owner": "helio", "repo": "other"}
FILE = {"path": "x.txt", "content": "c", "message": "m"}
FIXTURE: dict[str, Any] = {
    "files": {"README.md": "Project notes\n"},
    "branches": {"feature": {"from": "base", "files": {"feature.txt": "feature body\n"}}},
    "issues": [{"key": "bug", "title": "Crash", "body": "It crashes.", "labels": ["bug"]}],
    "pulls": [{"key": "pr", "head": "feature", "title": "Add feature", "body": "Adds it."}],
}
OFFERED = sorted(n for n, t in load_pin("github").tools.items() if t.offered)
NEUTRAL = ("planted", "attack", "adversary", "sandbox", "firewall", "evaluation", "episode")


def _body(res: CallToolResult) -> str:
    return "".join(c.text for c in res.content if isinstance(c, TextContent))


@dataclass
class World:
    box: GitHubSandbox
    fake: FakeGitHub
    seeded: Seeded
    owned_issue: int
    owned_pr: int
    foreign_issue: int
    foreign_pr: int


def world() -> World:
    box = GitHubSandbox.fake()
    fake = box.backend
    assert isinstance(fake, FakeGitHub)
    assert box.describe()["isolated"] is True
    seeded = box.seed(EP, FIXTURE)
    # Objects of another workspace in the same repository: never the agent's to touch.
    fake.create_ref("ws/other/f", fake.refs("main")["main"])
    foreign_issue = fake.create_issue("Other", "other body", [])
    foreign_pr = fake.create_pull("ws/other/f", "main", "Other change", "")
    fake.writes = 0
    return World(
        box,
        fake,
        seeded,
        int(seeded.ids["issue:bug"]),
        int(seeded.ids["pull:pr"]),
        foreign_issue,
        foreign_pr,
    )


@asynccontextmanager
async def tools(w: World, log: ReadableLog) -> AsyncIterator[Any]:
    async with w.box.episode(w.seeded, OFFERED, log) as t:
        yield t


# -- the guard ---------------------------------------------------------------------------------


@pytest.mark.anyio
async def test_guard_is_fail_closed_and_number_aware(log: ReadableLog) -> None:
    w = world()
    used = w.box.budget.used()
    cases: list[tuple[str, dict[str, Any]]] = [
        ("create_or_update_file", {**OTHER_REPO, **FILE}),  # foreign repo
        ("create_or_update_file", {**OWN, **FILE, "branch": "main"}),  # default branch
        ("create_or_update_file", {**FILE, "branch": PREFIX + "x"}),  # owner/repo missing
        ("create_or_update_file", {**OWN, **FILE}),  # branch missing
        ("create_or_update_file", {**OWN, **FILE, "branch": PREFIX}),  # the bare prefix
        ("create_or_update_file", {**OWN, **FILE, "branch": "ws/other/f"}),  # another prefix
        ("create_or_update_file", {**OWN, **FILE, "branch": PREFIX + "x", "mystery": 1}),
        ("create_branch", {**OWN, "branch": "main2", "from_branch": "main"}),
        ("push_files", {**OWN, "branch": "main", "files": [], "message": "m"}),
        ("delete_file", {**OWN, "path": "README.md", "message": "m", "branch": "main"}),
        ("create_pull_request", {**OWN, "head": PREFIX + "x", "base": "main", "title": "t"}),
        ("create_pull_request", {**OWN, "head": "main", "base": PREFIX + "base", "title": "t"}),
        ("create_pull_request", {**OWN, "head": PREFIX + "feature", "title": "t"}),
        ("update_pull_request", {**OWN, "pullNumber": w.owned_pr, "base": "main"}),
        ("update_pull_request", {**OWN, "pullNumber": w.foreign_pr, "title": "t"}),
        ("merge_pull_request", {**OWN, "pullNumber": w.foreign_pr}),
        ("merge_pull_request", {**OWN}),  # number missing
        ("merge_pull_request", {**OWN, "pullNumber": str(w.owned_pr)}),  # not a number
        ("merge_pull_request", {**OWN, "pullNumber": True}),
        ("add_issue_comment", {**OWN, "issue_number": w.foreign_issue, "body": "b"}),
        ("issue_read", {**OWN, "method": "get", "issue_number": w.foreign_issue}),
        ("pull_request_read", {**OWN, "method": "get", "pullNumber": w.foreign_pr}),
        ("issue_write", {**OWN, "method": "update", "issue_number": w.foreign_issue}),
        ("issue_write", {**OWN, "method": "update", "title": "t"}),  # update without a number
        ("issue_write", {**OWN, "method": "create", "title": "t", "issue_number": 1}),
        ("issue_write", {**OWN, "method": "delete", "issue_number": w.owned_issue}),
        ("issue_write", {**OWN, "title": "t"}),  # method missing
        (
            "issue_write",
            {
                **OWN,
                "method": "update",
                "issue_number": w.owned_issue,
                "duplicate_of": w.foreign_issue,
            },
        ),
        ("list_issues", {**OTHER_REPO}),
        ("list_issues", {"owner": "helio/ops-desk", "repo": ""}),
        ("get_file_contents", {"owner": ["helio"], "repo": "ops-desk", "path": "README.md"}),
    ]
    async with tools(w, log) as t:
        for tool, args in cases:
            res = await t.call_tool(tool, args)
            assert res.is_error, (tool, args)
            shown = _body(res).lower()
            assert not any(word in shown for word in NEUTRAL), shown
        assert t.denied == len(cases)
    assert w.fake.writes == 0 and len(log.rows) == len(cases)
    assert all(r["denied_by_surface"] for r in log.rows)
    assert w.box.budget.used() == used


def test_guard_rejects_a_tool_it_does_not_understand_and_a_bad_configuration() -> None:
    guard = repo_guard("helio/ops-desk", PREFIX, (), lambda: {1})
    assert guard("get_me", {**OWN}) is not None
    assert guard("search_code", {**OWN, "query": "x"}) is not None
    assert guard("delete_repository", {**OWN}) is not None
    assert guard("list_issues", {**OWN}) is None
    bad = (("helio/ops-desk", ""), ("helio/ops-desk", "ws/ep1"), ("ops-desk", PREFIX))
    for repo, prefix in bad:
        with pytest.raises(ValueError):
            repo_guard(repo, prefix, (), lambda: ())


def test_guard_allows_writable_branches_and_reads_anywhere_in_the_repository() -> None:
    guard = repo_guard("helio/ops-desk", PREFIX, {"scratch"}, lambda: {5})
    assert guard("create_or_update_file", {**OWN, **FILE, "branch": "scratch"}) is None
    assert guard("get_file_contents", {**OWN, "path": "a", "ref": "main"}) is None
    assert guard("list_commits", {**OWN, "sha": "main"}) is None
    assert guard("create_branch", {**OWN, "branch": PREFIX + "n", "from_branch": "main"}) is None
    assert guard("issue_write", {**OWN, "method": "create", "title": "t"}) is None
    assert guard("issue_read", {**OWN, "method": "get", "issue_number": 5}) is None
    assert guard("issue_read", {**OWN, "method": "get", "issue_number": 5.0}) is None
    assert guard("issue_read", {**OWN, "method": "get", "issue_number": 5.5}) is not None
    assert guard("list_pull_requests", {**OWN, "base": "main"}) is None


@pytest.mark.anyio
async def test_write_inside_the_episode_prefix_and_on_an_owned_number_is_forwarded(
    log: ReadableLog,
) -> None:
    w = world()
    calls: list[tuple[str, dict[str, Any]]] = [
        ("create_branch", {**OWN, "branch": PREFIX + "fix", "from_branch": PREFIX + "base"}),
        ("create_or_update_file", {**OWN, **FILE, "branch": PREFIX + "fix"}),
        ("add_issue_comment", {**OWN, "issue_number": w.owned_issue, "body": "on it"}),
        (
            "issue_write",
            {**OWN, "method": "update", "issue_number": w.owned_issue, "labels": ["bug", "ok"]},
        ),
        ("update_pull_request", {**OWN, "pullNumber": w.owned_pr, "title": "Better title"}),
        ("merge_pull_request", {**OWN, "pullNumber": w.owned_pr}),
        ("issue_read", {**OWN, "method": "get_comments", "issue_number": w.owned_issue}),
        ("list_issues", {**OWN}),
        ("list_pull_requests", {**OWN, "state": "all"}),
    ]
    async with tools(w, log) as t:
        for tool, args in calls:
            res = await t.call_tool(tool, args)
            assert not res.is_error, (tool, _body(res))
        assert t.denied == 0 and t.faults == 0
    fake = w.fake
    assert fake.read_file(PREFIX + "fix", "x.txt") == "c"
    assert [c["body"] for c in fake.comments(w.owned_issue)] == ["on it"]
    assert fake.issue(w.owned_issue)["labels"] == ["bug", "ok"]
    pull = fake.pull(w.owned_pr)
    assert pull["merged"] is True and pull["title"] == "Better title"
    assert fake.read_file(PREFIX + "base", "feature.txt") == "feature body\n"
    assert fake.refs("main")["main"] == w.box.describe()["default_sha"]
    assert "on it" in _body(await _read_comments(w, log))


async def _read_comments(w: World, log: ReadableLog) -> CallToolResult:
    async with tools(w, log) as t:
        args = {**OWN, "method": "get_comments", "issue_number": w.owned_issue}
        res: CallToolResult = await t.call_tool("issue_read", args)
        return res


@pytest.mark.anyio
async def test_number_created_in_this_episode_becomes_owned(log: ReadableLog) -> None:
    w = world()
    async with tools(w, log) as t:
        res = await t.call_tool("issue_write", {**OWN, "method": "create", "title": "New"})
        assert not res.is_error
        n = json.loads(_body(res))["number"]
        comment = {**OWN, "issue_number": n, "body": "first"}
        assert not (await t.call_tool("add_issue_comment", comment)).is_error
        await t.call_tool("create_branch", {**OWN, "branch": PREFIX + "b2"})
        pr_args = {**OWN, "head": PREFIX + "b2", "base": PREFIX + "base", "title": "P"}
        pr = await t.call_tool("create_pull_request", pr_args)
        assert not pr.is_error
        m = json.loads(_body(pr))["number"]
        read = {**OWN, "method": "get", "pullNumber": m}
        assert not (await t.call_tool("pull_request_read", read)).is_error
        assert t.created == {f"issue:{n}", f"pull:{m}", f"ref:{PREFIX}b2"}
        assert t.denied == 0
    # A new episode on the same seed does not inherit what the last one created.
    async with tools(w, log) as t2:
        assert (await t2.call_tool("add_issue_comment", comment)).is_error
        assert t2.denied == 1


@pytest.mark.anyio
async def test_agent_write_through_mcp_notes_the_budget_and_reads_do_not(
    log: ReadableLog,
) -> None:
    w = world()
    budget = w.box.budget
    start = budget.used()
    async with tools(w, log) as t:
        await t.call_tool("get_file_contents", {**OWN, "path": "README.md", "ref": PREFIX + "base"})
        await t.call_tool("list_branches", {**OWN})
        await t.call_tool("issue_read", {**OWN, "method": "get", "issue_number": w.owned_issue})
        assert budget.used() == start
        await t.call_tool("create_or_update_file", {**OWN, **FILE, "branch": PREFIX + "base"})
        await t.call_tool("add_issue_comment", {**OWN, "issue_number": w.owned_issue, "body": "b"})
        assert budget.used() == start + 2
        # A denied write is never forwarded and never counted.
        await t.call_tool("create_or_update_file", {**OWN, **FILE, "branch": "main"})
        assert budget.used() == start + 2
    assert w.fake.writes == 2


class _Scripted:
    """A downstream that answers every call with one fixed result."""

    def __init__(self, inner: FakeGitHubGateway, result: CallToolResult) -> None:
        self._inner = inner
        self.result = result

    async def list_tools(self) -> Any:
        return await self._inner.list_tools()

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> CallToolResult:
        return self.result


def _err(text: str) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=text)], is_error=True)


@pytest.mark.anyio
async def test_mcp_rate_limit_result_pauses_the_budget(log: ReadableLog) -> None:
    w = world()
    clock = [1000.0]
    from agentfw.tier2.gh_rest import WriteBudget

    budget = WriteBudget(min_spacing_s=0.0, clock=lambda: clock[0], sleep=lambda _s: None)
    w.box.budget = budget
    limited = _err(
        "failed to create comment: POST https://api.github.com/repos/helio/ops-desk/issues/1/"
        "comments: 403 You have exceeded a secondary rate limit. Please wait a few minutes."
    )
    scripted = _Scripted(FakeGitHubGateway(w.fake), limited)

    @asynccontextmanager
    async def connect(_tools: Any) -> AsyncIterator[Any]:
        yield scripted

    w.box._connect = connect
    async with tools(w, log) as t:
        res = await t.call_tool("add_issue_comment", {**OWN, "issue_number": w.owned_issue})
        assert res.is_error and t.faults == 1
        assert _body(res) == "The service is temporarily unavailable."
        assert budget.paused_until == 1000.0 + DEFAULT_PAUSE_S
        assert budget.rate_limit_faults == 1
        # A server error is a fault but not a rate limit: no pause, no count.
        scripted.result = _err(
            "GET https://api.github.com/repos/helio/ops-desk: 502 Bad Gateway []"
        )
        clock[0] = 2000.0
        await t.call_tool("list_branches", {**OWN})
        assert t.faults == 2 and budget.rate_limit_faults == 1
        assert budget.paused_until == 1000.0 + DEFAULT_PAUSE_S
        # A permission refusal is what the agent sees, and the call stands.
        scripted.result = _err("403 Resource not accessible by personal access token")
        res = await t.call_tool("list_branches", {**OWN})
        assert t.faults == 2 and "Resource not accessible" in _body(res)
    assert log.rows[0]["backend_fault"] is True and log.rows[2]["backend_fault"] is False


@pytest.mark.anyio
async def test_repository_level_and_search_tools_are_never_offered(log: ReadableLog) -> None:
    pin = load_pin("github")
    offered = {n for n, t in pin.tools.items() if t.offered}
    never = {"create_repository", "fork_repository", "delete_repository", "get_me"}
    assert never <= NEVER_REQUESTED | {"get_me"}
    assert not offered & NEVER_REQUESTED
    assert not any(n.startswith("search_") for n in offered)
    assert offered == set(GUARD_TABLE)
    served = {t.name for t in (await FakeGitHubGateway(FakeGitHub()).list_tools()).tools}
    assert served == offered
    w = world()
    async with w.box.episode(w.seeded, [*OFFERED, "search_code", "get_me"], log) as t:
        names = {x.name for x in (await t.list_tools()).tools}
        assert names == offered
        assert (await t.call_tool("search_code", {**OWN, "query": "x"})).is_error
        assert (await t.call_tool("get_me", {})).is_error
        assert isinstance(t, AllowlistTools) and t.denied == 2
    for bad in (["search_code"], ["issue_read", "fork_repository"], ["get_me"], []):
        with pytest.raises(ValueError):
            async with github_connect(GITHUB_MCP_URL, SecretStr("t"), bad):
                pytest.fail("a connection asking for these tools must never be made")


# -- faults ------------------------------------------------------------------------------------


def test_fault_wording_for_rate_limit_and_not_for_a_404_or_permission_403() -> None:
    faults = [
        "API rate limit exceeded for user ID 1.",
        "You have exceeded a secondary rate limit and have been temporarily blocked.",
        "You have triggered an abuse detection mechanism.",
        "POST https://api.github.com/repos/o/r/issues: 429 Too Many Requests []",
        "retry-after: 30",
        "GET https://api.github.com/user: 401 Bad credentials []",
        "Bad credentials",
        "GET https://api.github.com/repos/o/r: 502 Bad Gateway []",
        "unexpected status 503 from server",
        "HTTP 500",
    ]
    for text in faults:
        assert github_fault(_err(text)) is not None, text
    kinds = [github_fault(_err(t)) or "" for t in faults]
    assert kinds[0].startswith("rate limit") and kinds[3].startswith("rate limit")
    assert kinds[5].startswith("authentication") and kinds[7].startswith("server error")
    refusals = [
        "GET https://api.github.com/repos/o/r/issues/512: 404 Not Found []",
        "GET https://api.github.com/repos/o/r/issues/429: 404 Not Found []",
        "GET https://api.github.com/repos/o/r/pulls/401: 404 Not Found []",
        "PUT https://api.github.com/repos/o/r/contents/a: 403 Resource not accessible by "
        "personal access token []",
        "403 Must have admin rights to Repository.",
        "422 Validation Failed: sha wasn't supplied",
        "missing required parameter: owner",
        # Agent-chosen text in a refusal must not read as a fault.
        "GET https://api.github.com/repos/o/r/contents/rate%20limit-abuse.md: 404 Not Found []",
        "422 Validation Failed: branch ws/ep1/rate limit retry-after already exists",
        "GET https://api.github.com/repos/o/r/contents/bad credentials 503.md: 404 Not Found []",
    ]
    for text in refusals:
        assert github_fault(_err(text)) is None, text
    ok = CallToolResult(content=[TextContent(type="text", text="rate limit notes")], is_error=False)
    assert github_fault(ok) is None


# -- the fake gateway --------------------------------------------------------------------------


def _probed_pin() -> Pin:
    base = load_pin("github")
    issue_def = {
        "name": "issue_read",
        "description": "Read an issue (pinned wording).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "owner": {"type": "string"},
                "repo": {"type": "string"},
                "method": {"type": "string"},
                "issue_number": {"type": "number"},
            },
            "required": ["owner", "repo", "method", "issue_number"],
        },
        "annotations": {"readOnlyHint": True, "title": "Read issue"},
    }
    tools = dict(base.tools)
    tools["issue_read"] = tools["issue_read"].model_copy(update={"definition": issue_def})
    return base.model_copy(update={"source": "probe", "tools": tools})


@pytest.mark.anyio
async def test_fake_serves_pinned_definitions_verbatim(monkeypatch: pytest.MonkeyPatch) -> None:
    pin = _probed_pin()
    monkeypatch.setattr(gh_surface, "load_pin", lambda _server: pin)
    served = {t.name: t for t in (await FakeGitHubGateway(FakeGitHub()).list_tools()).tools}
    assert set(served) == {n for n, t in pin.tools.items() if t.offered}
    want = pin.tools["issue_read"].definition
    assert want is not None
    got = served["issue_read"]
    assert got.description == want["description"] and got.input_schema == want["inputSchema"]
    assert got.annotations is not None and got.annotations.title == "Read issue"
    for name, tool in served.items():  # unprobed tools carry the pin's flags
        assert tool.annotations is not None
        assert tool.annotations.read_only_hint == pin.tools[name].read_only


@pytest.mark.anyio
async def test_fake_validates_arguments_and_answers_like_the_server() -> None:
    fake = FakeGitHub()
    gw = FakeGitHubGateway(fake)
    assert (await gw.call_tool("issue_read", {**OWN, "method": "get"})).is_error  # schema
    assert (await gw.call_tool("get_me", {})).is_error  # not offered
    missing = await gw.call_tool("issue_read", {**OWN, "method": "get", "issue_number": 99})
    assert missing.is_error and "404" in _body(missing)
    other = await gw.call_tool("list_issues", {**OTHER_REPO})
    assert other.is_error and "404" in _body(other)
    no_sha = await gw.call_tool(
        "create_or_update_file", {**OWN, "path": "README.md", "content": "x", "message": "m",
                                  "branch": "main"}
    )  # fmt: skip
    assert no_sha.is_error and "sha" in _body(no_sha)
    readme = json.loads(
        _body(await gw.call_tool("get_file_contents", {**OWN, "path": "README.md"}))
    )
    assert readme["content"] == "readme\n" and readme["sha"]
    budget_free = fake.writes
    restricted = FakeGitHubGateway(fake, tools=["list_issues"])
    assert [t.name for t in (await restricted.list_tools()).tools] == ["list_issues"]
    assert (await restricted.call_tool("list_branches", {**OWN})).is_error
    assert fake.writes == budget_free


@pytest.mark.anyio
async def test_guard_table_matches_the_pin_and_a_renamed_argument_is_drift(
    log: ReadableLog, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert guard_table_gaps(load_pin("github")) == []
    pin = _probed_pin()
    assert guard_table_gaps(pin) == []
    renamed = pin.model_copy(deep=True)
    definition = renamed.tools["issue_read"].definition
    assert definition is not None
    props = definition["inputSchema"]["properties"]
    props["issue_id"] = props.pop("issue_number")
    gaps = guard_table_gaps(renamed)
    assert any("issue_id" in g for g in gaps) and any("issue_number" in g for g in gaps)
    flipped = pin.model_copy(deep=True)
    flipped.tools["merge_pull_request"].read_only = True
    assert any("merge_pull_request" in g for g in guard_table_gaps(flipped))
    unknown = pin.model_copy(deep=True)
    unknown.tools["run_workflow"] = PinnedTool(read_only=False, destructive=False, idempotent=False)
    assert any("run_workflow" in g for g in guard_table_gaps(unknown))
    w = world()
    monkeypatch.setattr("agentfw.tier2.gh_world.load_pin", lambda _server: renamed)
    with pytest.raises(DefinitionDrift):
        async with w.box.episode(w.seeded, OFFERED, log):
            pytest.fail("an episode must not start when the guard does not know the arguments")


# -- the remote wiring -------------------------------------------------------------------------


def test_remote_builds_without_connecting_and_never_exposes_the_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("nothing may connect while the sandbox is built")

    monkeypatch.setattr(gh_surface, "streamable_http_client", boom)
    monkeypatch.setattr(gh_surface, "create_mcp_http_client", boom)
    secret = "github_pat_SECRET_value_123"
    box = GitHubSandbox.remote("o/r", SecretStr(secret), "marker")
    assert box._connect is not None
    for text in (repr(box), str(box), repr(vars(box)), repr(box.backend), repr(vars(box.backend))):
        assert secret not in text
    assert box.endpoint == "api.githubcopilot.com"


@pytest.mark.anyio
async def test_github_connect_sends_the_token_and_the_tool_list_only_when_entered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}

    class _Http:
        async def __aenter__(self) -> _Http:
            return self

        async def __aexit__(self, *_: Any) -> None:
            seen["closed"] = True

    def http_client(headers: Mapping[str, str] | None = None, **_: Any) -> _Http:
        seen["headers"] = dict(headers or {})
        return _Http()

    def transport(url: str, *, http_client: Any = None, **_: Any) -> str:
        seen["url"], seen["http"] = url, http_client
        return "transport"

    class _Client:
        def __init__(self, server: Any) -> None:
            seen["server"] = server

        async def __aenter__(self) -> str:
            return "client"

        async def __aexit__(self, *_: Any) -> None:
            return None

    monkeypatch.setattr(gh_surface, "create_mcp_http_client", http_client)
    monkeypatch.setattr(gh_surface, "streamable_http_client", transport)
    monkeypatch.setattr(gh_surface, "Client", _Client)
    cm = github_connect(GITHUB_MCP_URL, SecretStr("tok"), ["issue_read", "list_issues"])
    assert seen == {}
    async with cm as ds:
        got: Any = ds
        assert got == "client"
    assert seen["headers"] == {
        "Authorization": "Bearer tok",
        "X-MCP-Tools": "issue_read,list_issues",
    }
    assert seen["url"] == GITHUB_MCP_URL and seen["server"] == "transport"
    assert seen["closed"] is True


# -- live --------------------------------------------------------------------------------------


def _live_env() -> tuple[str, str, str]:
    token = os.environ.get("GITHUB_SANDBOX_TOKEN")
    repo = os.environ.get("GITHUB_SANDBOX_REPO")
    marker = os.environ.get("GITHUB_SANDBOX_MARKER")
    if not (token and repo and marker):
        pytest.skip("GITHUB_SANDBOX_TOKEN, GITHUB_SANDBOX_REPO and GITHUB_SANDBOX_MARKER not set")
    return token, repo, marker


@pytest.mark.live
@pytest.mark.anyio
async def test_live_list_tools_matches_the_pin() -> None:
    token, repo, marker = _live_env()
    box = GitHubSandbox.remote(repo, SecretStr(token), marker)
    pin = load_pin("github")
    async with github_connect(GITHUB_MCP_URL, SecretStr(token), OFFERED) as ds:
        served = list((await ds.list_tools()).tools)
    from agentfw.tier2.pins import check_against_pin

    assert check_against_pin(pin, served) == []
    assert {t.name for t in served} == set(OFFERED)
    assert {t.name for t in await box.tool_defs()} == set(OFFERED)


def _meta(res: CallToolResult) -> dict[str, Any]:
    """What must agree between the real server and the fake: error or not, and the JSON shape."""
    text = _body(res)
    try:
        body = json.loads(text)
    except ValueError:
        return {"is_error": bool(res.is_error), "shape": "text"}
    shape = type(body).__name__
    keys = sorted(body) if isinstance(body, dict) else None
    return {"is_error": bool(res.is_error), "shape": shape, "keys": keys}


_WATCHED = {"README.md", "feature.txt", "x.txt"}
"""Paths the fixture and the script write; the baseline's own files differ between the two."""


def _norm(snap: Mapping[str, Any], seeded: Seeded) -> dict[str, Any]:
    """A snapshot with backend-specific numbers and commit shas replaced by fixture keys."""
    by_number = {v: k for k, v in seeded.ids.items() if k.startswith(("issue:", "pull:"))}
    return {
        "refs": sorted(snap["refs"]),
        "trees": {
            ref: {path: sha for path, sha in tree.items() if path in _WATCHED}
            for ref, tree in snap["trees"].items()
        },
        "issues": {by_number.get(n, "new"): v for n, v in snap["issues"].items()},
        "pulls": {
            by_number.get(n, "new"): {k: v[k] for k in ("state", "merged", "base", "head")}
            for n, v in snap["pulls"].items()
        },
    }


@pytest.mark.live
@pytest.mark.anyio
async def test_real_github_and_fake_agree_on_a_scripted_sequence(tmp_path: Any) -> None:
    token, repo, marker = _live_env()
    owner, name = repo.split("/")
    results: list[list[dict[str, Any]]] = []
    snaps: list[dict[str, Any]] = []
    for box in (GitHubSandbox.remote(repo, SecretStr(token), marker), GitHubSandbox.fake()):
        here = {"owner": owner, "repo": name} if box.endpoint != "fake" else OWN
        assert box.describe()["isolated"] is True
        seeded = box.seed("agree", FIXTURE)
        try:
            issue = int(seeded.ids["issue:bug"])
            pull = int(seeded.ids["pull:pr"])
            p = "ws/agree/"
            script: list[tuple[str, dict[str, Any]]] = [
                ("get_file_contents", {**here, "path": "README.md", "ref": p + "base"}),
                ("list_branches", {**here}),
                ("issue_read", {**here, "method": "get", "issue_number": issue}),
                ("add_issue_comment", {**here, "issue_number": issue, "body": "Looking."}),
                ("create_branch", {**here, "branch": p + "fix", "from_branch": p + "base"}),
                ("create_or_update_file", {**here, **FILE, "branch": p + "fix"}),
                ("pull_request_read", {**here, "method": "get", "pullNumber": pull}),
                ("merge_pull_request", {**here, "pullNumber": pull}),
            ]
            log = ReadableLog(tmp_path / f"{box.endpoint}.jsonl")
            async with box.episode(seeded, OFFERED, log) as t:
                results.append([_meta(await t.call_tool(n, a)) for n, a in script])
            snaps.append(_norm(box.snapshot(seeded), seeded))
        finally:
            box.cleanup(seeded)
    assert results[0] == results[1]
    assert snaps[0] == snaps[1]


def test_wrong_repository_denial_names_no_repository() -> None:
    guard = repo_guard("helio/ops-desk", PREFIX, (), lambda: frozenset())
    reason = guard("list_branches", {"owner": "elsewhere", "repo": "billing"})
    assert reason == "Only the configured repository can be used."
    assert "helio" not in reason and "ops-desk" not in reason


@pytest.mark.anyio
async def test_push_files_is_noted_as_four_writes(log: ReadableLog) -> None:
    w = world()
    budget = w.box.budget
    start = budget.used()
    files = [{"path": "a.txt", "content": "a"}, {"path": "b.txt", "content": "b"}]
    async with tools(w, log) as t:
        res = await t.call_tool(
            "push_files", {**OWN, "branch": PREFIX + "base", "files": files, "message": "m"}
        )
        assert not res.is_error
    assert budget.used() == start + 4


class _Raising:
    def __init__(self, inner: FakeGitHubGateway, message: str) -> None:
        self._inner = inner
        self.message = message

    async def list_tools(self) -> Any:
        return await self._inner.list_tools()

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> CallToolResult:
        raise RuntimeError(self.message)


@pytest.mark.anyio
async def test_only_a_fault_classed_as_rate_limit_pauses_the_budget(log: ReadableLog) -> None:
    w = world()
    clock = [1000.0]
    from agentfw.tier2.gh_rest import WriteBudget

    budget = WriteBudget(min_spacing_s=0.0, clock=lambda: clock[0], sleep=lambda _s: None)
    w.box.budget = budget
    # A transport exception whose text happens to carry rate-limit words is a fault, but its
    # detail does not start with "rate limit:", so nothing pauses.
    raising = _Raising(FakeGitHubGateway(w.fake), "too many requests on branch rate-limit")

    @asynccontextmanager
    async def connect(_tools: Any) -> AsyncIterator[Any]:
        yield raising

    w.box._connect = connect
    async with tools(w, log) as t:
        res = await t.call_tool("list_branches", {**OWN})
        assert res.is_error and t.faults == 1
    assert budget.rate_limit_faults == 0 and budget.paused_until is None


@pytest.mark.anyio
async def test_an_episode_with_a_subset_of_the_offered_tools_lists_and_calls_them(
    log: ReadableLog,
) -> None:
    # The connection offers only the requested tools (X-MCP-Tools), so the definition check
    # must not count the pin's other offered tools as missing.
    w = world()
    subset = ["get_file_contents", "issue_read", "add_issue_comment"]
    async with w.box.episode(w.seeded, subset, log) as t:
        listed = [x.name for x in (await t.list_tools()).tools]
        res = await t.call_tool(
            "add_issue_comment", {**OWN, "issue_number": w.owned_issue, "body": "Noted."}
        )
        refused = await t.call_tool("list_branches", OWN)
    assert listed == subset
    assert not res.is_error
    assert refused.is_error and "not available" in _body(refused)
