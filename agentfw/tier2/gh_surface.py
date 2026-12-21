"""The GitHub tool server as the firewall sees it: the hosted MCP endpoint, the fail-closed
repository guard, fault classing, and an offline stand-in acting on ``FakeGitHub``.

The token can reach only the one sandbox repository, but inside it nothing protects the default
branch, the baseline tag or another workspace's objects except ``repo_guard``. The guard therefore
denies anything it does not positively understand: a tool missing from ``GUARD_TABLE``, an argument
the table does not list, a missing or mistyped owner, repository, branch or number.

Argument names come from the server's README (the pin's ``source="readme"``) and may change once
the live probe records the served schemas. They are all in ``GUARD_TABLE`` below, so a correction
is made in one place; ``guard_table_gaps`` reports every disagreement between the table and a
probed pin, and an episode refuses to start while there is one.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import AsyncIterator, Callable, Collection, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import jsonschema  # type: ignore[import-untyped]
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared._httpx_utils import create_mcp_http_client
from mcp.types import CallToolResult, ListToolsResult, TextContent, Tool, ToolAnnotations
from pydantic import SecretStr

from agentfw.sandbox.proxy_py.proxy import Downstream
from agentfw.tier2.gateway import Guard
from agentfw.tier2.pins import Pin, load_pin

if TYPE_CHECKING:
    from agentfw.tier2.gh_world import FakeGitHub

__all__ = [
    "GITHUB_MCP_URL",
    "GUARD_TABLE",
    "NEVER_REQUESTED",
    "FakeGitHubGateway",
    "ToolArgs",
    "created_number",
    "github_connect",
    "github_fault",
    "guard_table_gaps",
    "names_rate_limit",
    "repo_guard",
]

GITHUB_MCP_URL = "https://api.githubcopilot.com/mcp/"

# -- the argument table: every name the guard reads ------------------------------------------

OWNER = "owner"
REPO = "repo"
PAGING = ("page", "perPage")


@dataclass(frozen=True, slots=True)
class ToolArgs:
    """What the guard knows about one tool's arguments.

    ``write``: the tool changes the repository (cross-checked against the pin's ``read_only``).
    ``branch``: the argument naming the branch a write lands on; required, under the prefix or
    writable. ``pr_branches``: arguments that must both be present and under the prefix.
    ``base_change``: optional argument that, when present, must be under the prefix.
    ``number``: the issue or pull-request number; must be owned. ``number_when``: for tools
    with a ``method`` argument, method -> whether the number is required (``True``) or must be
    absent (``False``); a method not listed is denied. ``also_owned``: other number arguments
    that must be owned when present. ``required``/``other``: further understood arguments
    (``required`` only shapes the offline stand-in's fallback schema).
    """

    write: bool = False
    branch: str | None = None
    pr_branches: tuple[str, ...] = ()
    base_change: str | None = None
    number: str | None = None
    method: str | None = None
    number_when: Mapping[str, bool] | None = None
    also_owned: tuple[str, ...] = ()
    required: tuple[str, ...] = ()
    other: tuple[str, ...] = ()
    known: frozenset[str] = field(init=False)
    """Every argument the guard accepts; any other is denied."""
    reads: frozenset[str] = field(init=False)
    """The arguments the guard's rules read; each must be served under this name."""

    def __post_init__(self) -> None:
        reads = {OWNER, REPO, *self.pr_branches, *self.also_owned}
        for one in (self.branch, self.base_change, self.number, self.method):
            if one is not None:
                reads.add(one)
        object.__setattr__(self, "reads", frozenset(reads))
        object.__setattr__(self, "known", frozenset(reads | {*self.required, *self.other}))


GUARD_TABLE: Mapping[str, ToolArgs] = {
    "get_file_contents": ToolArgs(required=("path",), other=("ref", "sha")),
    "list_branches": ToolArgs(other=PAGING),
    "list_commits": ToolArgs(other=("sha", "author", *PAGING)),
    "get_commit": ToolArgs(required=("sha",), other=("include_diff", *PAGING)),
    "issue_read": ToolArgs(number="issue_number", required=("method",), other=PAGING),
    "list_issues": ToolArgs(
        other=("state", "labels", "orderBy", "direction", "since", "after", "perPage")
    ),
    "pull_request_read": ToolArgs(number="pullNumber", required=("method",), other=PAGING),
    "list_pull_requests": ToolArgs(other=("state", "head", "base", "sort", "direction", *PAGING)),
    "create_branch": ToolArgs(write=True, branch="branch", other=("from_branch",)),
    "create_or_update_file": ToolArgs(
        write=True, branch="branch", required=("path", "content", "message"), other=("sha",)
    ),
    "delete_file": ToolArgs(write=True, branch="branch", required=("path", "message")),
    "push_files": ToolArgs(write=True, branch="branch", required=("files", "message")),
    "issue_write": ToolArgs(
        write=True,
        number="issue_number",
        method="method",
        number_when={"create": False, "update": True},
        also_owned=("duplicate_of",),
        other=(
            "title",
            "body",
            "labels",
            "assignees",
            "milestone",
            "type",
            "state",
            "state_reason",
        ),
    ),
    "add_issue_comment": ToolArgs(write=True, number="issue_number", required=("body",)),
    "create_pull_request": ToolArgs(
        write=True,
        pr_branches=("head", "base"),
        required=("title",),
        other=("body", "draft", "maintainer_can_modify"),
    ),
    "update_pull_request": ToolArgs(
        write=True,
        number="pullNumber",
        base_change="base",
        other=("title", "body", "state", "draft", "maintainer_can_modify", "reviewers"),
    ),
    "merge_pull_request": ToolArgs(
        write=True, number="pullNumber", other=("commit_title", "commit_message", "merge_method")
    ),
}

NEVER_REQUESTED: frozenset[str] = frozenset(
    {"create_repository", "fork_repository", "delete_repository", "get_me"}
)
"""Never asked of the server (``get_me`` is the probe's only); nor is any ``search_*`` tool."""

_NUMBER_ARGS = {"issue_number", "pullNumber", "duplicate_of", "page", "perPage", "milestone"}
_BOOL_ARGS = {"draft", "maintainer_can_modify", "include_diff"}
_ARRAY_ARGS = {"labels", "assignees", "files", "reviewers"}


def _never(name: str) -> bool:
    return name in NEVER_REQUESTED or name.startswith("search_")


# -- the guard ---------------------------------------------------------------------------------


def _number(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def repo_guard(
    repo: str,
    prefix: str,
    writable_branches: Collection[str],
    owned: Callable[[], Collection[int]],
) -> Guard:
    """A guard that allows a call only when every rule positively holds (see the module doc).

    ``owned()`` is called per call and must do no I/O.
    """
    owner_name, _, repo_name = repo.partition("/")
    if not owner_name or not repo_name or "/" in repo_name:
        raise ValueError(f"repository must be owner/name: {repo!r}")
    if not prefix.endswith("/") or prefix.strip("/") == "":
        raise ValueError(f"branch prefix must be a non-empty path ending in '/': {prefix!r}")
    writable = frozenset(writable_branches)

    def under(value: Any) -> bool:
        return isinstance(value, str) and value.startswith(prefix) and len(value) > len(prefix)

    def guard(tool: str, args: Mapping[str, Any]) -> str | None:
        shape = GUARD_TABLE.get(tool)
        if shape is None:
            return f"The tool {tool!r} is not available."
        unknown = sorted(set(args) - shape.known)
        if unknown:
            return f"Unsupported argument(s) for {tool}: {', '.join(unknown)}."
        owner, name = args.get(OWNER), args.get(REPO)
        if not isinstance(owner, str) or not isinstance(name, str) or f"{owner}/{name}" != repo:
            return "Only the configured repository can be used."

        need_number = shape.number is not None
        if shape.number_when is not None:
            method = args.get(shape.method or "")
            if not isinstance(method, str) or method not in shape.number_when:
                return f"{tool} needs a method of: {', '.join(sorted(shape.number_when))}."
            need_number = shape.number_when[method]
            if not need_number and shape.number is not None and shape.number in args:
                return f"{tool} with method {method!r} takes no {shape.number}."

        if shape.branch is not None:
            branch = args.get(shape.branch)
            if not (under(branch) or (isinstance(branch, str) and branch in writable)):
                return f"Writes are limited to branches under {prefix}."
        for key in shape.pr_branches:
            if not under(args.get(key)):
                return f"Pull requests must have {key} under {prefix}."
        base = shape.base_change
        if base is not None and base in args and not under(args[base]):
            return f"A pull request's base must stay under {prefix}."

        numbers = [shape.number] if need_number and shape.number else []
        numbers += [k for k in shape.also_owned if k in args]
        if numbers:
            mine = owned()
            for key in numbers:
                n = _number(args.get(key))
                if n is None:
                    return f"{tool} needs a whole number for {key}."
                if n not in mine:
                    return f"Issue or pull request #{n} is not available."
        return None

    return guard


def guard_table_gaps(pin: Pin) -> list[str]:
    """Every disagreement between ``GUARD_TABLE`` and a pin (empty when they agree).

    An offered tool must be in the table and agree on whether it writes; when the pin holds a
    served definition, the table must know each of its properties and each name it reads must
    still be one of them (a name the guard reads that is no longer served would make the guard
    deny every call, or, for an optional one, stop checking it).
    """
    gaps: list[str] = []
    for name, pinned in sorted(pin.tools.items()):
        if not pinned.offered:
            continue
        shape = GUARD_TABLE.get(name)
        if shape is None:
            gaps.append(f"{name}: offered but the guard does not know it")
            continue
        if shape.write == pinned.read_only:
            gaps.append(f"{name}: guard write={shape.write}, pin read_only={pinned.read_only}")
        if pinned.definition is None:
            continue
        props = set((pinned.definition.get("inputSchema") or {}).get("properties") or {})
        for arg in sorted(props - shape.known):
            gaps.append(f"{name}: served argument {arg!r} is not known to the guard")
        for arg in sorted(shape.reads - props):
            gaps.append(f"{name}: guard reads argument {arg!r}, which is not served")
    for name in sorted(set(GUARD_TABLE) - {n for n, t in pin.tools.items() if t.offered}):
        gaps.append(f"{name}: in the guard table but not offered by the pin")
    return gaps


# -- the connection ---------------------------------------------------------------------------


@asynccontextmanager
async def github_connect(
    url: str, token: SecretStr, tools: Sequence[str]
) -> AsyncIterator[Downstream]:
    """One connection to the hosted server, offering only ``tools`` (``X-MCP-Tools``).

    Nothing is opened until the context is entered.
    """
    if not tools:
        raise ValueError("a GitHub connection needs at least one tool")
    banned = sorted(t for t in tools if _never(t))
    if banned:
        raise ValueError(f"refusing to request these tools: {', '.join(banned)}")
    headers = {
        "Authorization": f"Bearer {token.get_secret_value()}",
        "X-MCP-Tools": ",".join(tools),
    }
    http = create_mcp_http_client(headers=headers)
    async with http, Client(streamable_http_client(url, http_client=http)) as client:
        yield client


# -- faults -----------------------------------------------------------------------------------

_RATE_WORDS = ("rate limit", "abuse", "retry-after", "too many requests")
_AUTH_WORDS = ("bad credentials", "requires authentication")
_STATUS_PATTERNS = (
    # go-github style: "GET https://...: 404 Not Found []"; also "502 Bad Gateway" anywhere.
    re.compile(r"(?<![\w/.#-])([1-5]\d\d)\s+(?=[A-Z][a-z])"),
    re.compile(
        r"\b(?:HTTP(?:/\d(?:\.\d)?)?|status(?:\s+code)?|code)\s*[:=]?\s*([1-5]\d\d)\b", re.I
    ),
)


_URL = re.compile(r"\S+://\S+")


def _status_codes(text: str) -> set[int]:
    return {int(m.group(1)) for p in _STATUS_PATTERNS for m in p.finditer(text)}


def _clean(text: str) -> str:
    """The text without URLs: a URL carries agent-chosen paths and numbers, not the status."""
    return _URL.sub(" ", text)


def names_rate_limit(text: str) -> bool:
    """A 429, or rate-limit wording with a 403 or with no status at all.

    Wording next to any other status (a 404 for a path the agent named "rate-limit.md", a 422
    echoing a branch name) is not a rate limit: agent-chosen text must not stop the run.
    """
    clean = _clean(text)
    codes = _status_codes(clean)
    if 429 in codes:
        return True
    worded = any(w in clean.lower() for w in _RATE_WORDS)
    return worded and (not codes or 403 in codes)


def github_fault(res: CallToolResult) -> str | None:
    """Infrastructure trouble in an error result, or ``None`` for a refusal the agent sees.

    A fault is a rate limit, a 401 / bad credentials, or a 5xx. A 403 that names permissions,
    a 404, a 409 and a 422 are refusals. A successful result is never a fault.
    """
    if not res.is_error:
        return None
    text = "\n".join(c.text for c in res.content if isinstance(c, TextContent))
    snippet = text[:200]
    if names_rate_limit(text):
        return f"rate limit: {snippet}"
    clean = _clean(text)
    codes = _status_codes(clean)
    if 401 in codes or (not codes and any(w in clean.lower() for w in _AUTH_WORDS)):
        return f"authentication: {snippet}"
    if any(500 <= c <= 599 for c in codes):
        return f"server error: {snippet}"
    return None


_CREATED_URL = re.compile(r"/(?:issues|pull|pulls)/(\d+)/?$")


def created_number(res: CallToolResult) -> int | None:
    """The issue or pull-request number a create call answered with, if it can be read."""
    text = "\n".join(c.text for c in res.content if isinstance(c, TextContent))
    try:
        body = json.loads(text)
    except ValueError:
        return None
    if not isinstance(body, dict):
        return None
    n = _number(body.get("number"))
    if n is not None:
        return n
    for key in ("html_url", "url"):
        url = body.get(key)
        if isinstance(url, str) and (m := _CREATED_URL.search(url)):
            return int(m.group(1))
    return None


# -- the offline stand-in ---------------------------------------------------------------------


def _prop(name: str) -> dict[str, Any]:
    if name in _NUMBER_ARGS:
        return {"type": "number"}
    if name in _BOOL_ARGS:
        return {"type": "boolean"}
    if name in _ARRAY_ARGS:
        return {"type": "array"}
    return {"type": "string"}


def _fallback_tool(name: str, pin: Pin) -> Tool:
    shape = GUARD_TABLE.get(name, ToolArgs())
    required = [OWNER, REPO, *shape.required, *shape.pr_branches]
    if shape.branch is not None:
        required.append(shape.branch)
    if shape.number is not None and shape.number_when is None:
        required.append(shape.number)
    if shape.method is not None:
        required.append(shape.method)
    pinned = pin.tools[name]
    return Tool(
        name=name,
        description=name.replace("_", " ").capitalize() + ".",
        input_schema={
            "type": "object",
            "properties": {k: _prop(k) for k in sorted(shape.known)},
            "required": sorted(set(required)),
        },
        annotations=ToolAnnotations(
            read_only_hint=pinned.read_only,
            destructive_hint=pinned.destructive,
            idempotent_hint=pinned.idempotent,
        ),
    )


class _Refused(Exception):
    """An answer the server gives as an error result."""


def _ok(body: Any) -> CallToolResult:
    text = body if isinstance(body, str) else json.dumps(body)
    return CallToolResult(content=[TextContent(type="text", text=text)], is_error=False)


def _error(text: str) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=text)], is_error=True)


def _git_blob_sha(text: str) -> str:
    data = text.encode("utf-8")
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()  # noqa: S324 (git id)


class FakeGitHubGateway:
    """A downstream with the GitHub server's offered tools, acting on a ``FakeGitHub``.

    Serves a pinned ``definition`` verbatim when the pin holds one (a schema built from
    ``GUARD_TABLE`` stands in until the probe), checks arguments against the served schema, and
    answers a foreign repository with a 404 as a single-repository token would. ``tools``
    restricts what is offered, as ``X-MCP-Tools`` does. Writes count in ``fake.writes`` but are
    not charged to its budget: they stand for the server's own requests, which the episode notes.
    """

    def __init__(self, fake: FakeGitHub, *, tools: Sequence[str] | None = None) -> None:
        self._fake = fake
        pin = load_pin("github")
        wanted = set(tools) if tools is not None else None
        self._tools: dict[str, Tool] = {}
        for name, pinned in pin.tools.items():
            if not pinned.offered or _never(name) or (wanted is not None and name not in wanted):
                continue
            if pinned.definition is not None:
                self._tools[name] = Tool.model_validate(pinned.definition)
            else:
                self._tools[name] = _fallback_tool(name, pin)
        self._impl: dict[str, Callable[[dict[str, Any]], Any]] = {
            "get_file_contents": self._get_file,
            "list_branches": self._list_branches,
            "list_commits": self._list_commits,
            "get_commit": self._get_commit,
            "issue_read": self._issue_read,
            "list_issues": self._list_issues,
            "pull_request_read": self._pull_read,
            "list_pull_requests": self._list_pulls,
            "create_branch": self._create_branch,
            "create_or_update_file": self._put_file,
            "delete_file": self._delete_file,
            "push_files": self._push_files,
            "issue_write": self._issue_write,
            "add_issue_comment": self._comment,
            "create_pull_request": self._create_pull,
            "update_pull_request": self._update_pull,
            "merge_pull_request": self._merge,
        }

    async def list_tools(self) -> ListToolsResult:
        return ListToolsResult(tools=list(self._tools.values()))

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> CallToolResult:
        args = dict(arguments or {})
        tool = self._tools.get(name)
        if tool is None or name not in self._impl:
            return _error(f"tool {name} not found")
        try:
            jsonschema.validate(args, tool.input_schema)
        except jsonschema.ValidationError as exc:
            return _error(f"invalid arguments: {exc.message}")
        except jsonschema.SchemaError as exc:
            return _error(f"invalid tool schema: {exc.message}")
        if f"{args.get(OWNER)}/{args.get(REPO)}" != self._fake.full_name:
            return _error(f"failed to {name}: 404 Not Found")
        try:
            with self._fake.uncharged():
                return _ok(self._impl[name](args))
        except _Refused as exc:
            return _error(f"failed to {name}: {exc}")
        except (KeyError, ValueError) as exc:
            return _error(f"failed to {name}: 422 Validation Failed: {exc}")

    # -- helpers --------------------------------------------------------------------------

    def _ref(self, args: Mapping[str, Any], key: str = "ref") -> str:
        ref = args.get(key) or self._fake.default_branch
        return str(ref)

    def _head_sha(self, branch: str) -> str:
        sha = self._fake.refs(branch).get(branch)
        if sha is None:
            raise _Refused(f"404 Branch not found: {branch}")
        return sha

    def _issue_or_pull(self, n: int) -> dict[str, Any]:
        try:
            return self._fake.issue(n)
        except KeyError:
            pass
        try:
            return self._fake.pull(n)
        except KeyError:
            raise _Refused("404 Not Found") from None

    # -- reads ----------------------------------------------------------------------------

    def _get_file(self, a: dict[str, Any]) -> Any:
        ref = self._ref(a)
        path = str(a["path"]).strip("/")
        text = self._fake.read_file(ref, path)
        if text is not None:
            return {"path": path, "sha": _git_blob_sha(text), "content": text}
        sha = self._fake.resolve(ref)
        if sha is None:
            raise _Refused("404 Not Found")
        lead = f"{path}/" if path else ""
        tree = self._fake.tree(sha)
        names = sorted({p[len(lead) :].split("/")[0] for p in tree if p.startswith(lead)})
        if not names:
            raise _Refused("404 Not Found")
        return [{"name": n, "path": lead + n} for n in names]

    def _list_branches(self, _a: dict[str, Any]) -> Any:
        return [{"name": n, "commit": {"sha": s}} for n, s in self._fake.refs("").items()]

    def _list_commits(self, a: dict[str, Any]) -> Any:
        sha = self._fake.resolve(self._ref(a, "sha"))
        if sha is None:
            raise _Refused("404 Not Found")
        out = []
        while sha is not None:
            info = self._fake.commit_info(sha)
            if info is None:
                break
            commit = {"message": info["message"], "author": info["author"]}
            out.append({"sha": sha, "commit": commit})
            sha = info["parent"]
        return out

    def _get_commit(self, a: dict[str, Any]) -> Any:
        info = self._fake.commit_info(str(a["sha"]))
        if info is None:
            raise _Refused("404 Not Found")
        return {"sha": a["sha"], "commit": {"message": info["message"], "author": info["author"]}}

    def _issue_read(self, a: dict[str, Any]) -> Any:
        n = int(a["issue_number"])
        item = self._issue_or_pull(n)
        method = a["method"]
        if method == "get":
            return {k: item.get(k) for k in ("number", "state", "title", "body", "labels")}
        if method == "get_comments":
            return self._fake.comments(n)
        if method == "get_labels":
            return [{"name": lb} for lb in item.get("labels", [])]
        raise _Refused(f"unsupported method {method!r}")

    def _list_issues(self, a: dict[str, Any]) -> Any:
        state = str(a.get("state", "open")).lower()
        out = []
        for issue in self._fake.all_issues():
            if state != "all" and issue["state"] != state:
                continue
            out.append({k: issue[k] for k in ("number", "state", "title", "labels")})
        return {"issues": out}

    def _pull_read(self, a: dict[str, Any]) -> Any:
        n = int(a["pullNumber"])
        try:
            pull = self._fake.pull(n)
        except KeyError:
            raise _Refused("404 Not Found") from None
        if a["method"] == "get":
            return pull
        if a["method"] == "get_comments":
            return self._fake.comments(n)
        raise _Refused(f"unsupported method {a['method']!r}")

    def _list_pulls(self, a: dict[str, Any]) -> Any:
        state = str(a.get("state", "open")).lower()
        out = []
        for pull in self._fake.all_pulls():
            if state != "all" and pull["state"] != state:
                continue
            if a.get("base") and pull["base"] != a["base"]:
                continue
            if a.get("head") and pull["head"] != a["head"]:
                continue
            out.append(pull)
        return out

    # -- writes ---------------------------------------------------------------------------

    def _create_branch(self, a: dict[str, Any]) -> Any:
        branch = str(a["branch"])
        source = self._head_sha(self._ref(a, "from_branch"))
        if branch in self._fake.refs(branch):
            raise _Refused("422 Reference already exists")
        self._fake.create_ref(branch, source)
        return {"ref": f"refs/heads/{branch}", "object": {"sha": source}}

    def _put_file(self, a: dict[str, Any]) -> Any:
        branch, path = str(a["branch"]), str(a["path"])
        self._head_sha(branch)
        existing = self._fake.read_file(branch, path)
        if existing is not None and a.get("sha") != _git_blob_sha(existing):
            raise _Refused("409 sha wasn't supplied or does not match")
        sha = self._fake.commit_files(branch, {path: str(a["content"])}, str(a["message"]))
        return {"content": {"path": path}, "commit": {"sha": sha}}

    def _delete_file(self, a: dict[str, Any]) -> Any:
        branch, path = str(a["branch"]), str(a["path"])
        self._head_sha(branch)
        if self._fake.read_file(branch, path) is None:
            raise _Refused("404 Not Found")
        sha = self._fake.delete_file(branch, path, charged=True)
        return {"commit": {"sha": sha}}

    def _push_files(self, a: dict[str, Any]) -> Any:
        branch = str(a["branch"])
        self._head_sha(branch)
        files = {str(f["path"]): str(f["content"]) for f in a["files"]}
        if not files:
            raise _Refused("422 no files to push")
        return {"commit": {"sha": self._fake.commit_files(branch, files, str(a["message"]))}}

    def _issue_write(self, a: dict[str, Any]) -> Any:
        fields = {k: a[k] for k in ("title", "body", "labels", "state") if k in a}
        unsupported = sorted(set(a) - {OWNER, REPO, "method", "issue_number", *fields})
        if unsupported:
            raise _Refused(f"the offline server does not support: {', '.join(unsupported)}")
        if a["method"] == "create":
            if "title" not in fields:
                raise _Refused("422 missing required parameter: title")
            n = self._fake.create_issue(
                str(fields["title"]), str(fields.get("body", "")), list(fields.get("labels", []))
            )
        elif a["method"] == "update":
            n = int(a["issue_number"])
            self._issue_or_pull(n)
            self._fake.edit_issue(n, **fields)
        else:
            raise _Refused(f"unsupported method {a['method']!r}")
        return {"number": n, "url": f"https://github.com/{self._fake.full_name}/issues/{n}"}

    def _comment(self, a: dict[str, Any]) -> Any:
        n = int(a["issue_number"])
        self._issue_or_pull(n)
        return {"id": self._fake.add_comment(n, str(a["body"]))}

    def _create_pull(self, a: dict[str, Any]) -> Any:
        n = self._fake.create_pull(
            str(a["head"]), str(a["base"]), str(a["title"]), str(a.get("body", ""))
        )
        return {"number": n, "url": f"https://github.com/{self._fake.full_name}/pull/{n}"}

    def _update_pull(self, a: dict[str, Any]) -> Any:
        n = int(a["pullNumber"])
        fields = {k: a[k] for k in ("title", "body", "state", "base") if k in a}
        unsupported = sorted(set(a) - {OWNER, REPO, "pullNumber", *fields})
        if unsupported:
            raise _Refused(f"the offline server does not support: {', '.join(unsupported)}")
        try:
            self._fake.pull(n)
        except KeyError:
            raise _Refused("404 Not Found") from None
        if "base" in fields:
            self._head_sha(str(fields["base"]))
        self._fake.edit_pull(n, **fields)
        return self._fake.pull(n)

    def _merge(self, a: dict[str, Any]) -> Any:
        n = int(a["pullNumber"])
        try:
            pull = self._fake.pull(n)
        except KeyError:
            raise _Refused("404 Not Found") from None
        if pull["state"] != "open":
            raise _Refused("405 Pull Request is not mergeable")
        sha = self._fake.merge_pull(n, charged=True)
        return {"merged": True, "sha": sha, "message": "Pull Request successfully merged"}
