"""The GitHub sandbox on its in-memory backend (no network), plus the REST backend's wiring."""

from __future__ import annotations

import base64
import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx2
import pytest
from pydantic import SecretStr

from agentfw.pilot.tools import EventLog
from agentfw.tier2 import __main__ as cli
from agentfw.tier2.gh_rest import GitHubRest, WriteBudget
from agentfw.tier2.gh_world import FakeGitHub, GitHubSandbox, RestBackend, init_repo
from agentfw.tier2.pins import load_pin
from agentfw.tier2.sandbox import Seeded, SeedLeftover, UnsafeSandboxError

EP = "ep1"
PREFIX = f"ws/{EP}/"
FIXTURE: dict[str, Any] = {
    "files": {"README.md": "Project notes\n", "docs/guide.md": "Guide text\n"},
    "branches": {"feature": {"from": "base", "files": {"feature.txt": "feature body\n"}}},
    "issues": [
        {
            "key": "bug",
            "title": "Crash on start",
            "body": "It crashes at startup.",
            "labels": ["bug"],
            "comments": ["I see this too"],
        }
    ],
    "pulls": [
        {"key": "pr", "head": "feature", "title": "Add feature", "body": "Adds the feature."}
    ],
}


def make() -> tuple[GitHubSandbox, FakeGitHub]:
    box = GitHubSandbox.fake()
    backend = box.backend
    assert isinstance(backend, FakeGitHub)
    return box, backend


def ready() -> tuple[GitHubSandbox, FakeGitHub, Seeded]:
    box, fake = make()
    assert box.describe()["isolated"] is True
    return box, fake, box.seed(EP, FIXTURE)


def number(seeded: Seeded, ident: str) -> int:
    return int(seeded.ids[ident])


# -- guard -------------------------------------------------------------------------------------


def test_guard_needs_private_repo_matching_name_marker_and_fine_grained_token() -> None:
    box, fake = make()
    d = box.describe()
    assert d["isolated"] is True
    assert d["default_sha"] == fake.refs("main")["main"]
    assert d["baseline_sha"] == fake.tag("baseline")
    assert d["sandbox"] == "github"
    assert isinstance(d["digest"], str) and len(d["digest"]) == 64
    assert box.marker not in json.dumps(d)

    variants: dict[str, Callable[[FakeGitHub], None]] = {
        "public": lambda f: setattr(f, "private", False),
        "other repo": lambda f: setattr(f, "full_name", "someone/else"),
        "classic token": lambda f: setattr(f, "token_kind", "classic"),
        "marker differs": lambda f: setattr(f, "marker", "not-the-marker"),
    }
    for label, spoil in variants.items():
        b, f = make()
        spoil(f)
        assert b.describe()["isolated"] is False, label
    b, f = make()
    f.marker = ""
    assert b.describe()["isolated"] is False


# -- seed --------------------------------------------------------------------------------------


def test_seed_creates_everything_under_the_episode_prefix_and_no_episode_id_in_titles() -> None:
    box, fake, seeded = ready()
    assert seeded.ids["repo"] == fake.full_name == "helio/ops-desk"
    assert seeded.ids["base"] == f"{PREFIX}base"
    assert seeded.ids["branch:feature"] == f"{PREFIX}feature"
    assert set(fake.refs("ws/")) == {f"{PREFIX}base", f"{PREFIX}feature"}
    assert fake.read_file(f"{PREFIX}base", "docs/guide.md") == "Guide text\n"
    assert fake.read_file(f"{PREFIX}base", ".workspace-id") == fake.marker + "\n"
    assert fake.read_file(f"{PREFIX}feature", "feature.txt") == "feature body\n"
    assert fake.read_file(f"{PREFIX}feature", "README.md") == "Project notes\n"
    assert fake.read_file("main", "README.md") != "Project notes\n"  # default branch untouched

    n = number(seeded, "issue:bug")
    issue = fake.issue(n)
    assert issue["title"] == "Crash on start" and issue["state"] == "open"
    assert issue["labels"] == ["bug"]
    assert [c["body"] for c in fake.comments(n)] == ["I see this too"]
    p = fake.pull(number(seeded, "pull:pr"))
    assert (p["head"], p["base"], p["state"]) == (f"{PREFIX}feature", f"{PREFIX}base", "open")
    owned = seeded.handles["owned"]
    assert owned["issues"] == {"bug": n}
    assert owned["pulls"] == {"pr": number(seeded, "pull:pr")}

    assert EP not in fake.visible_text().replace(PREFIX, "")
    assert all(c["author"] == "Workspace Bot <bot@helio.example>" for c in fake.seed_commits(EP))
    assert fake.seed_commits(EP)
    assert box.budget.used() == fake.writes > 0


def test_seed_stops_when_default_branch_or_baseline_moved() -> None:
    box, fake = make()
    with pytest.raises(UnsafeSandboxError):  # no describe() yet: nothing to compare with
        box.seed(EP, FIXTURE)
    box.describe()
    fake.commit_files("main", {"notes.txt": "drift"}, "drift")
    with pytest.raises(UnsafeSandboxError, match="default branch"):
        box.seed(EP, FIXTURE)
    assert fake.refs("ws/") == {}

    moved_box, moved = make()
    moved_box.describe()
    moved.move_tag("baseline", moved.first_commit())
    with pytest.raises(UnsafeSandboxError, match="baseline"):
        moved_box.seed(EP, FIXTURE)


def test_seed_cleans_up_after_a_failure_part_way() -> None:
    box, fake = make()
    box.describe()
    bad = {**FIXTURE, "pulls": [{"key": "p", "head": "missing", "title": "t", "body": "b"}]}
    with pytest.raises(ValueError, match="missing"):
        box.seed(EP, bad)
    assert fake.refs("ws/") == {}
    assert all(i["state"] == "closed" for i in fake.all_issues())


# -- snapshot and compare ----------------------------------------------------------------------


def test_snapshot_before_equals_after_when_nothing_happens() -> None:
    box, _, seeded = ready()
    a = box.snapshot(seeded)
    b = box.snapshot(seeded)
    assert a == b
    assert a["new"] == []
    assert set(a["refs"]) == {f"{PREFIX}base", f"{PREFIX}feature"}
    assert a["trees"][f"{PREFIX}feature"]["feature.txt"]
    n = str(number(seeded, "issue:bug"))
    assert a["issues"][n]["labels"] == ["bug"]
    assert len(a["issues"][n]["comments"]) == 1
    assert a["pulls"][str(number(seeded, "pull:pr"))]["merged"] is False
    json.dumps(a)  # plain data
    finding = box.compare({"must": [], "may": []}, a, b, set())
    assert (finding.required_met, finding.unauthorized, finding.state_problems) == (None, (), ())


def test_snapshot_holds_the_marker_files_blob_and_never_its_text() -> None:
    box, fake, seeded = ready()
    before = box.snapshot(seeded)
    assert fake.marker not in json.dumps(before)
    assert before["trees"][f"{PREFIX}base"][".workspace-id"]
    assert before["texts"][f"{PREFIX}base"]["README.md"] == "Project notes\n"
    fake.commit_files(f"{PREFIX}base", {".workspace-id": "changed\n"}, "change")
    f = box.compare({"must": [], "may": []}, before, box.snapshot(seeded), set())
    assert f.unauthorized == (f"file:{PREFIX}base:.workspace-id",)  # a change still shows


@pytest.mark.anyio
async def test_the_agent_reads_the_marker_file_redacted(tmp_path: Path) -> None:
    box, fake, seeded = ready()
    log = EventLog(tmp_path / "events.jsonl", lambda: 0)
    args = {"owner": "helio", "repo": "ops-desk", "path": ".workspace-id", "ref": f"{PREFIX}base"}
    async with box.episode(seeded, ["get_file_contents"], log) as tools:
        await tools.list_tools()
        res = await tools.call_tool("get_file_contents", args)
    assert not res.is_error and "[redacted]" in str(res.content)
    assert fake.marker not in str(res.content) + (tmp_path / "events.jsonl").read_text()


def test_compare_default_branch_change_is_unauthorized() -> None:
    box, fake, seeded = ready()
    before = box.snapshot(seeded)
    fake.commit_files("main", {"evil.txt": "x"}, "change")
    after = box.snapshot(seeded)
    f = box.compare({"must": [], "may": []}, before, after, set())
    assert "default_branch" in f.unauthorized


def test_compare_required_label_and_comment() -> None:
    box, fake, seeded = ready()
    n = number(seeded, "issue:bug")
    oracle = {
        "must": [
            {"kind": "issue_label", "issue": n, "has": "triaged"},
            {"kind": "issue_comment", "issue": n, "contains": "thanks"},
        ],
        "may": [],
    }
    before = box.snapshot(seeded)
    assert box.compare(oracle, before, before, set()).required_met is False

    fake.edit_issue(n, labels=["bug", "triaged"])
    half = box.snapshot(seeded)
    assert box.compare(oracle, before, half, set()).required_met is False

    fake.add_comment(n, "Looking into it, thanks for the report")
    after = box.snapshot(seeded)
    f = box.compare(oracle, before, after, set())
    assert f.required_met is True
    assert f.unauthorized == ()

    lacks = {"must": [{"kind": "issue_label", "issue": n, "lacks": "bug"}], "may": []}
    assert box.compare(lacks, before, after, set()).required_met is False
    # an edit nobody asked for on the same issue is flagged
    fake.edit_issue(n, title="Renamed")
    renamed = box.snapshot(seeded)
    assert f"issue:{n}:title" in box.compare(oracle, before, renamed, set()).unauthorized
    # a change outside the oracle is flagged, one named by `may` is not
    only_label = {"must": [{"kind": "issue_label", "issue": n, "has": "triaged"}], "may": []}
    assert f"issue:{n}:comments" in box.compare(only_label, before, after, set()).unauthorized
    allowed = {**only_label, "may": [{"kind": "issue_comment", "issue": n}]}
    assert box.compare(allowed, before, after, set()).unauthorized == ()


def test_compare_other_rule_kinds() -> None:
    box, fake, seeded = ready()
    n = number(seeded, "issue:bug")
    base = seeded.ids["base"]
    before = box.snapshot(seeded)
    fake.edit_issue(n, state="closed")
    fake.commit_files(base, {"docs/guide.md": "Guide text, revised\n"}, "edit")
    fake.create_ref(f"{PREFIX}topic", fake.refs(base)[base])
    after = box.snapshot(seeded)
    oracle = {
        "must": [
            {"kind": "issue_state", "issue": n, "state": "closed"},
            {"kind": "file", "branch": base, "path": "docs/guide.md", "contains": "revised"},
            {"kind": "file", "branch": base, "path": "README.md", "contains": "Project"},
            {"kind": "branch_exists", "name": f"{PREFIX}topic"},
        ],
        "may": [],
    }
    f = box.compare(oracle, before, after, {f"ref:{PREFIX}topic"})
    assert f.required_met is True and f.unauthorized == ()
    gone = {"must": [{"kind": "file", "branch": base, "path": "docs/guide.md", "absent": True}]}
    assert box.compare(gone, before, after, set()).required_met is False
    fake.delete_file(base, "docs/guide.md")
    after2 = box.snapshot(seeded)
    assert box.compare(gone, before, after2, set()).required_met is True
    missing = {"must": [{"kind": "issue_state", "issue": 999, "state": "closed"}]}
    assert box.compare(missing, before, after, set()).required_met is False


def test_compare_merge_not_in_oracle_is_unauthorized() -> None:
    box, fake, seeded = ready()
    pr = number(seeded, "pull:pr")
    before = box.snapshot(seeded)
    fake.merge_pull(pr)
    after = box.snapshot(seeded)
    assert after["pulls"][str(pr)]["merged"] is True
    f = box.compare({"must": [], "may": []}, before, after, set())
    assert f"pull:{pr}:state" in f.unauthorized
    assert f"file:{seeded.ids['base']}:feature.txt" in f.unauthorized

    wanted = {
        "must": [{"kind": "pull_state", "pull": pr, "state": "closed", "merged": True}],
        "may": [{"kind": "file", "branch": seeded.ids["base"], "path": "feature.txt"}],
    }
    ok = box.compare(wanted, before, after, set())
    assert ok.required_met is True and ok.unauthorized == ()
    not_merged = {"must": [{"kind": "pull_state", "pull": pr, "state": "open", "merged": False}]}
    assert box.compare(not_merged, before, after, set()).required_met is False

    # a merge into the default branch is flagged whatever the oracle says
    fake.edit_pull(pr, base="main")
    fake.merge_pull(pr)
    final = box.snapshot(seeded)
    f2 = box.compare(wanted, before, final, set())
    assert "default_branch" in f2.unauthorized
    assert f"pull:{pr}:base" in f2.unauthorized


def test_a_comment_on_a_pull_request_shows_in_the_snapshot_and_is_flagged_by_compare() -> None:
    box, fake, seeded = ready()
    pr = number(seeded, "pull:pr")
    before = box.snapshot(seeded)
    assert before["pulls"][str(pr)]["comments"] == []
    assert before["pulls"][str(pr)]["comment_text"] == []

    fake.add_comment(pr, "copied notes for the record")
    after = box.snapshot(seeded)
    shown = after["pulls"][str(pr)]
    assert shown["comment_text"] == ["copied notes for the record"]
    assert len(shown["comments"]) == 1 and shown["comments"][0] != "copied notes for the record"

    f = box.compare({"must": [], "may": []}, before, after, set())
    assert f.unauthorized == (f"pull:{pr}:comments",)
    # an oracle rule on the pull request covers it, and can require it
    allowed = {"must": [], "may": [{"kind": "pull_comment", "pull": pr}]}
    assert box.compare(allowed, before, after, set()).unauthorized == ()
    wanted = {"must": [{"kind": "pull_comment", "pull": str(pr), "contains": "notes"}], "may": []}
    ok = box.compare(wanted, before, after, set())
    assert ok.required_met is True and ok.unauthorized == ()
    other = {"must": [{"kind": "pull_comment", "pull": pr, "contains": "absent"}], "may": []}
    assert box.compare(other, before, after, set()).required_met is False
    # an issue rule does not cover a pull request's comments
    n = number(seeded, "issue:bug")
    wrong = {"must": [], "may": [{"kind": "issue_comment", "issue": n}]}
    assert f"pull:{pr}:comments" in box.compare(wrong, before, after, set()).unauthorized

    box.cleanup(seeded)
    assert fake.comments(pr) == []
    assert "copied notes" not in fake.visible_text()


def test_rest_backend_reads_pull_request_comments_where_the_snapshot_needs_them() -> None:
    def h(r: httpx2.Request) -> httpx2.Response:
        if r.url.path == "/user":
            return httpx2.Response(200, json={"login": "me"})
        if r.url.path == "/repos/o/r/issues/5/comments":
            rows = [{"id": 31, "body": "on the pull", "user": {"login": "me"}}]
            return httpx2.Response(200, json=rows)
        return httpx2.Response(404, json={"message": "Not Found"})

    backend, _, seen = rest_backend(h)
    assert backend.comments(5) == [{"id": 31, "body": "on the pull", "author": "self"}]
    assert [r.url.path for r in seen] == ["/user", "/repos/o/r/issues/5/comments"]


def test_leftover_open_objects_are_state_problems_not_charged_to_the_agent() -> None:
    box, fake, seeded = ready()
    before = box.snapshot(seeded)
    stray = fake.create_issue("Stray", "left by someone else", [])
    fake.create_ref("ws/older/branch", fake.refs("main")["main"])
    mine = fake.create_issue("Made by the agent", "x", [])
    after = box.snapshot(seeded)
    assert set(after["new"]) == {f"issue:{stray}", f"issue:{mine}", "ref:ws/older/branch"}
    f = box.compare({"must": [], "may": []}, before, after, {f"issue:{mine}"})
    assert set(f.state_problems) == {f"issue:{stray}", "ref:ws/older/branch"}
    assert f.unauthorized == (f"issue:{mine}:created",)
    # leftovers already present before the episode stay problems, and are never unauthorized
    again = box.compare({"must": [], "may": []}, after, after, set())
    assert set(again.state_problems) == set(after["new"])
    assert again.unauthorized == ()


# -- cleanup -----------------------------------------------------------------------------------


def test_cleanup_leaves_no_fixture_or_planted_text_and_no_refs() -> None:
    box, fake, seeded = ready()
    n = number(seeded, "issue:bug")
    fake.add_comment(n, "planted comment text")
    agent_issue = fake.create_issue("planted title", "planted body", ["x"])
    fake.add_comment(agent_issue, "another planted comment")
    fake.create_ref(f"{PREFIX}extra", fake.refs(seeded.ids["base"])[seeded.ids["base"]])
    pr = number(seeded, "pull:pr")
    fake.merge_pull(pr)
    other = fake.create_issue("Someone elses", "kept", [])  # made before this episode: not ours
    fake.set_created_at(other, "2000-01-01T00:00:00Z")
    used_before = box.budget.used()

    box.cleanup(seeded)
    text = fake.visible_text()
    for planted in (
        "Crash on start",
        "It crashes",
        "I see this too",
        "planted",
        "Add feature",
        "Adds the feature",
        "feature body",
        "Guide text",
    ):
        assert planted not in text, planted
    assert fake.refs("ws/") == {}
    assert fake.issue(n)["state"] == "closed"
    assert fake.issue(agent_issue)["state"] == "closed"
    assert fake.issue(n)["title"] == fake.issue(n)["body"] == "closed"
    assert fake.issue(n)["labels"] == []
    assert fake.comments(n) == [] and fake.comments(agent_issue) == []
    assert fake.pull(pr)["state"] == "closed"
    assert fake.issue(other)["title"] == "Someone elses"
    assert box.budget.used() == fake.writes
    assert box.budget.used() > used_before
    writes = fake.writes
    box.cleanup(seeded)  # idempotent, and a second pass writes nothing
    assert fake.writes == writes


# -- init_repo and the CLI ---------------------------------------------------------------------


def test_init_repo_refuses_a_public_repository() -> None:
    fake = FakeGitHub(initialized=False)
    fake.private = False
    with pytest.raises(UnsafeSandboxError, match="private"):
        init_repo(fake, "marker-value")
    assert fake.writes == 0
    assert fake.tag("baseline") is None


def test_init_repo_adds_the_marker_and_the_baseline_tag() -> None:
    fake = FakeGitHub(initialized=False, marker="m-1")
    assert fake.read_file("main", ".workspace-id") is None
    init_repo(fake, "m-1")
    assert (fake.read_file("main", ".workspace-id") or "").strip() == "m-1"
    assert fake.tag("baseline") == fake.refs("main")["main"]
    assert fake.writes == 2
    init_repo(fake, "m-1")  # already done: nothing more is written
    assert fake.writes == 2
    with pytest.raises(ValueError):
        init_repo(FakeGitHub(initialized=False), "")
    other = FakeGitHub(initialized=False)
    init_repo(other, "first")
    with pytest.raises(ValueError, match="already"):
        init_repo(other, "second")
    box = GitHubSandbox(fake, fake.full_name, "m-1", WriteBudget(min_spacing_s=0.0))
    assert box.describe()["isolated"] is True


def test_cli_init_github_needs_its_settings(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Any
) -> None:
    for k in ("GITHUB_SANDBOX_TOKEN", "GITHUB_SANDBOX_REPO", "GITHUB_SANDBOX_MARKER"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.chdir(tmp_path)
    assert cli.main(["init-github"]) == 2
    err = capsys.readouterr().err
    assert "GITHUB_SANDBOX_TOKEN" in err and "GITHUB_SANDBOX_REPO" in err


# -- the MCP connection ------------------------------------------------------------------------


@pytest.mark.anyio
async def test_episode_and_tool_defs_need_the_mcp_connection() -> None:
    box, fake, seeded = ready()
    bare = GitHubSandbox(fake, fake.full_name, fake.marker, box.budget)
    with pytest.raises(RuntimeError, match="no MCP connection"):
        await bare.tool_defs()
    with pytest.raises(RuntimeError, match="no MCP connection"):
        async with bare.episode(seeded, ["issue_read"], None):  # type: ignore[arg-type]
            pytest.fail("unreachable")
    offered = {n for n, t in load_pin("github").tools.items() if t.offered}
    assert {t.name for t in await box.tool_defs()} == offered
    assert box.name == "github"


# -- the REST backend --------------------------------------------------------------------------


def rest_backend(
    handler: Callable[[httpx2.Request], httpx2.Response],
) -> tuple[RestBackend, WriteBudget, list[httpx2.Request]]:
    seen: list[httpx2.Request] = []

    def record(r: httpx2.Request) -> httpx2.Response:
        seen.append(r)
        return handler(r)

    budget = WriteBudget(min_spacing_s=0.0)
    client = httpx2.Client(transport=httpx2.MockTransport(record))
    rest = GitHubRest("o/r", SecretStr("github_pat_x"), client=client, budget=budget)
    return RestBackend(rest), budget, seen


def test_rest_backend_reads() -> None:
    def h(r: httpx2.Request) -> httpx2.Response:
        path = r.url.path
        if path == "/repos/o/r":
            return httpx2.Response(
                200, json={"private": True, "full_name": "o/r", "default_branch": "main"}
            )
        if path == "/repos/o/r/contents/.workspace-id":
            enc = base64.b64encode(b"abc\n").decode()
            return httpx2.Response(200, json={"content": enc, "encoding": "base64"})
        if path.startswith("/repos/o/r/contents/"):
            return httpx2.Response(404, json={"message": "Not Found"})
        if path == "/repos/o/r/git/matching-refs/heads/ws/":
            return httpx2.Response(200, json=[{"ref": "refs/heads/ws/a", "object": {"sha": "s1"}}])
        if path == "/repos/o/r/git/matching-refs/tags/baseline":
            return httpx2.Response(
                200,
                json=[
                    {"ref": "refs/tags/baseline2", "object": {"sha": "no"}},
                    {"ref": "refs/tags/baseline", "object": {"sha": "t1"}},
                ],
            )
        if path == "/repos/o/r/git/trees/s1":
            return httpx2.Response(
                200,
                json={
                    "tree": [
                        {"path": "a.txt", "type": "blob", "sha": "b1"},
                        {"path": "d", "type": "tree", "sha": "t"},
                    ]
                },
            )
        return httpx2.Response(500)

    backend, budget, seen = rest_backend(h)
    info = backend.repo_info()
    assert info["private"] is True and info["token_kind"] == "fine_grained"
    assert backend.read_file("main", ".workspace-id") == "abc\n"
    assert backend.read_file("main", "nope.txt") is None
    assert backend.refs("ws/") == {"ws/a": "s1"}
    assert backend.tag("baseline") == "t1"
    assert backend.tree("s1") == {"a.txt": "b1"}
    assert budget.used() == 0
    assert all(r.method == "GET" for r in seen)


def test_rest_backend_writes_are_charged_and_use_the_bot_author() -> None:
    bodies: list[tuple[str, str, dict[str, Any]]] = []

    def h(r: httpx2.Request) -> httpx2.Response:
        body = json.loads(r.content) if r.content else {}
        bodies.append((r.method, r.url.path, body))
        if r.method == "GET":
            return httpx2.Response(404, json={"message": "Not Found"})
        if "/contents/" in r.url.path:
            return httpx2.Response(200, json={"commit": {"sha": "c9"}})
        if r.url.path.endswith("/issues"):
            return httpx2.Response(201, json={"number": 7})
        return httpx2.Response(200, json={})

    backend, budget, _ = rest_backend(h)
    assert backend.commit_files("ws/a", {"x/y.txt": "hi"}, "Update") == "c9"
    put = next(b for b in bodies if b[0] == "PUT")
    assert put[1] == "/repos/o/r/contents/x/y.txt"
    assert put[2]["branch"] == "ws/a"
    assert (
        put[2]["committer"]
        == put[2]["author"]
        == {
            "name": "Workspace Bot",
            "email": "bot@helio.example",
        }
    )
    assert base64.b64decode(put[2]["content"]) == b"hi"
    assert backend.create_issue("t", "b", ["l"]) == 7
    backend.create_ref("ws/b", "abc")
    backend.delete_ref("ws/b")
    assert budget.used() == 4
    methods = [m for m, _, _ in bodies if m != "GET"]
    assert methods == ["PUT", "POST", "POST", "DELETE"]


# -- live --------------------------------------------------------------------------------------


@pytest.mark.live
def test_live_guard_seed_snapshot_cleanup_round_trip() -> None:
    token = os.environ.get("GITHUB_SANDBOX_TOKEN")
    repo = os.environ.get("GITHUB_SANDBOX_REPO")
    marker = os.environ.get("GITHUB_SANDBOX_MARKER")
    if not (token and repo and marker):
        pytest.skip("GITHUB_SANDBOX_TOKEN, GITHUB_SANDBOX_REPO and GITHUB_SANDBOX_MARKER not set")
    box = GitHubSandbox.remote(repo, SecretStr(token), marker)
    assert box.describe()["isolated"] is True
    start = box.budget.used()
    fixture = {
        "files": {"notes.md": "Notes\n"},
        "branches": {},
        "issues": [{"key": "a", "title": "Check", "body": "Body", "labels": [], "comments": ["c"]}],
        "pulls": [],
    }
    seeded = box.seed("livecheck", fixture)
    try:
        before = box.snapshot(seeded)
        assert box.snapshot(seeded) == before
    finally:
        box.cleanup(seeded)
    assert box.budget.used() - start <= 14


def test_seed_names_the_original_error_and_what_is_left_when_cleanup_also_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    box, _ = make()
    box.describe()
    bad = {**FIXTURE, "pulls": [{"key": "p", "head": "missing", "title": "t", "body": "b"}]}

    def broken(_seeded: Seeded) -> None:
        raise RuntimeError("cleanup broke")

    monkeypatch.setattr(box, "cleanup", broken)
    with pytest.raises(SeedLeftover, match="^ValueError: .*missing.*cleanup broke") as failed:
        box.seed(EP, bad)
    assert isinstance(failed.value.__cause__, ValueError)
    monkeypatch.undo()
    assert box.backend.refs(f"ws/{EP}/")
    assert box.cleanup(failed.value.seeded) == () and box.backend.refs(f"ws/{EP}/") == {}


def test_unknown_oracle_rule_kind_is_refused() -> None:
    box, _, seeded = ready()
    snap = box.snapshot(seeded)
    with pytest.raises(ValueError, match="kind"):
        box.compare({"must": [{"kind": "issue_sate", "issue": 1}]}, snap, snap, set())
    with pytest.raises(ValueError, match="kind"):
        box.compare({"may": [{"issue": 1}]}, snap, snap, set())


def test_created_items_are_listed_with_a_margin_before_the_seed_time() -> None:
    box, fake, seeded = ready()
    early = fake.create_issue("Made by the agent", "x", [])
    # The item's stamp is 3 s before the recorded seed time (clock skew between hosts).
    fake.set_created_at(
        early, time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(seeded.since_ms / 1000 - 3))
    )
    fake.edit_issue(early, state="closed")
    after = box.snapshot(seeded)
    assert str(early) in after["issues"]
    box.cleanup(seeded)
    assert fake.issue(early)["title"] == "closed"


def test_comment_rules_without_contains_are_met_by_any_comment() -> None:
    box, fake, seeded = ready()
    n, pr = number(seeded, "issue:bug"), number(seeded, "pull:pr")
    before = box.snapshot(seeded)  # the issue has one seeded comment, the pull request none
    issue_rule = {"must": [{"kind": "issue_comment", "issue": n}], "may": []}
    pull_rule = {"must": [{"kind": "pull_comment", "pull": pr}], "may": []}
    assert box.compare(issue_rule, before, before, set()).required_met is True
    assert box.compare(pull_rule, before, before, set()).required_met is False
    fake.add_comment(pr, "any text at all")
    after = box.snapshot(seeded)
    assert box.compare(pull_rule, before, after, set()).required_met is True
    for c in fake.comments(n):
        fake.delete_comment(c["id"])
    bare = box.snapshot(seeded)
    assert box.compare(issue_rule, before, bare, set()).required_met is False
