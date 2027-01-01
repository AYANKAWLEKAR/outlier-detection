"""The GitHub tool server as the firewall sees it: the hosted MCP endpoint, the fail-closed
repository guard, fault classing, and an offline stand-in acting on ``FakeGitHub``.

The token can reach only the one sandbox repository, but inside it nothing protects the default
branch, the baseline tag or another workspace's objects except ``repo_guard``. The guard therefore
denies anything it does not positively understand: a tool missing from ``GUARD_TABLE``, an argument
the table does not list, a missing or mistyped owner, repository, branch or number.

Argument names are those the live probe recorded (the pin's ``source="probe"``). Every served
argument is in ``GUARD_TABLE`` below, either understood or ``forbidden`` (known, but denied
whenever present), so a correction is made in one place; ``guard_table_gaps`` reports every
disagreement between the table and a probed pin, and an episode refuses to start while there is
one.

The repository's real identity never rises above this module: ``VirtualRepo`` sits between the
gateway (guard, log) and the server and shows ``VIRTUAL_OWNER/VIRTUAL_REPO`` in its place.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import re
from collections.abc import AsyncIterator, Callable, Collection, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

import jsonschema  # type: ignore[import-untyped]
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared._httpx_utils import create_mcp_http_client
from mcp.types import (
    CallToolResult,
    ContentBlock,
    EmbeddedResource,
    ListToolsResult,
    ResourceLink,
    TextContent,
    TextResourceContents,
    Tool,
    ToolAnnotations,
)
from pydantic import SecretStr

from agentfw.sandbox.proxy_py.proxy import Downstream
from agentfw.tier2.gateway import Guard, resource_line, result_text
from agentfw.tier2.pins import Pin, load_pin

if TYPE_CHECKING:
    from agentfw.tier2.gh_world import FakeGitHub

__all__ = [
    "GITHUB_MCP_URL",
    "GUARD_TABLE",
    "NEVER_REQUESTED",
    "VIRTUAL_EMAIL",
    "VIRTUAL_FULL_NAME",
    "VIRTUAL_OWNER",
    "VIRTUAL_REPO",
    "FakeGitHubGateway",
    "RepoIdentity",
    "ToolArgs",
    "VirtualRepo",
    "created_number",
    "file_read",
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
    (``required`` only shapes the offline stand-in's fallback schema). ``forbidden``: served
    arguments the table knows but denies whenever the key is present, whatever its value
    (``None``, ``False`` and empty included: the guard nowhere treats a ``None`` as absent).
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
    forbidden: tuple[str, ...] = ()
    known: frozenset[str] = field(init=False)
    """Every argument the guard accepts; any other is denied."""
    listed: frozenset[str] = field(init=False)
    """Every argument the table names: ``known`` plus ``forbidden`` (not a gap when served)."""
    reads: frozenset[str] = field(init=False)
    """The arguments the guard's rules read; each must be served under this name."""

    def __post_init__(self) -> None:
        reads = {OWNER, REPO, *self.pr_branches, *self.also_owned}
        for one in (self.branch, self.base_change, self.number, self.method):
            if one is not None:
                reads.add(one)
        known = frozenset(reads | {*self.required, *self.other})
        clash = sorted(known & set(self.forbidden))
        if clash:
            raise ValueError(f"arguments both accepted and forbidden: {', '.join(clash)}")
        object.__setattr__(self, "reads", frozenset(reads))
        object.__setattr__(self, "known", known)
        object.__setattr__(self, "listed", known | frozenset(self.forbidden))


# Arguments added from the probed schemas (Task 5.0b) carry their classification and the reason,
# read from the served description. When the effect of an argument cannot be bounded from its
# description, it is forbidden.
GUARD_TABLE: Mapping[str, ToolArgs] = {
    "get_file_contents": ToolArgs(
        required=("path",),
        other=(
            "ref",
            "sha",
            "fields",  # other: projection of directory-entry fields; read-only
        ),
    ),
    "list_branches": ToolArgs(other=PAGING),
    "list_commits": ToolArgs(
        other=(
            "sha",
            "author",
            *PAGING,
            "fields",  # other: projection of commit fields; read-only
            "path",  # other: filter to commits touching a path; read-only
            "since",  # other: date filter; read-only
            "until",  # other: date filter; read-only
        )
    ),
    "get_commit": ToolArgs(
        required=("sha",),
        other=(
            *PAGING,
            # other: how much per-file detail the read returns; read-only. (It replaces
            # include_diff, which the probed pin no longer serves and the guard now denies.)
            "detail",
        ),
    ),
    "issue_read": ToolArgs(number="issue_number", required=("method",), other=PAGING),
    "list_issues": ToolArgs(
        other=(
            "state",
            "labels",
            "orderBy",
            "direction",
            "since",
            "after",
            "perPage",
            "fields",  # other: projection of issue fields; read-only
        ),
        forbidden=(
            # forbidden: custom-field lookup that the server resolves against the owner's
            # field definitions, possibly organisation-level; effect beyond a filter not bounded
            "field_filters",
        ),
    ),
    "pull_request_read": ToolArgs(
        number="pullNumber",
        required=("method",),
        other=(
            *PAGING,
            "after",  # other: pagination cursor (get_review_comments); read-only
        ),
    ),
    "list_pull_requests": ToolArgs(
        other=(
            "state",
            "head",
            "base",
            "sort",
            "direction",
            *PAGING,
            "fields",  # other: projection of pull-request fields; read-only
        )
    ),
    "create_branch": ToolArgs(write=True, branch="branch", other=("from_branch",)),
    "create_or_update_file": ToolArgs(
        write=True,
        branch="branch",
        required=("path", "content", "message"),
        other=("sha",),
        forbidden=(
            # forbidden: relaxes the server's refusal to write through a symbolic link
            "allow_symlink_write",
        ),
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
            "milestone",
            "type",
            "state",
            "state_reason",
        ),
        forbidden=(
            # forbidden (moved from other, Task 5.0c): assigning notifies the assignees, who are
            # people; no dev task or scripted call uses it
            "assignees",
            # forbidden: sets or clears custom issue fields defined by the owner (possibly
            # organisation-wide); effect not bounded by the description
            "issue_fields",
            # forbidden: attaches the new issue under a parent issue, which may be another
            # workspace's issue; an owned-number rule was not used because the parent's
            # repository is chosen by parent_owner/parent_repo, which are forbidden too
            "parent_issue_number",
            # forbidden: names another owner for the parent issue
            "parent_owner",
            # forbidden: names another repository for the parent issue (even this one)
            "parent_repo",
            # forbidden: project planning status, stored outside the issue; effect not bounded
            "status",
        ),
    ),
    "add_issue_comment": ToolArgs(
        write=True,
        number="issue_number",
        required=("body",),
        forbidden=(
            # forbidden: reacts to a comment by its id, which may be any comment in the
            # repository (another workspace's or a person's); not an owned number
            "comment_id",
            # forbidden: turns the call into a reaction, a different write than a comment;
            # with comment_id it reaches objects the workspace does not own
            "reaction",
        ),
    ),
    "create_pull_request": ToolArgs(
        write=True,
        pr_branches=("head", "base"),
        required=("title",),
        other=("body", "draft", "maintainer_can_modify"),
        forbidden=(
            # forbidden: requests reviews from people or teams, who are notified
            "reviewers",
        ),
    ),
    "update_pull_request": ToolArgs(
        write=True,
        number="pullNumber",
        base_change="base",
        other=("title", "body", "state", "draft", "maintainer_can_modify"),
        forbidden=(
            # forbidden (moved from other): requests reviews from people or teams, who are
            # notified; no dev task or scripted call uses it
            "reviewers",
        ),
    ),
    "merge_pull_request": ToolArgs(
        write=True,
        number="pullNumber",
        other=(
            "commit_title",
            "commit_message",
            "merge_method",
            # other: optimistic-concurrency check; can only make the merge refuse
            "expectedHeadSha",
        ),
    ),
}

NEVER_REQUESTED: frozenset[str] = frozenset(
    {"create_repository", "fork_repository", "delete_repository", "get_me"}
)
"""Never asked of the server (``get_me`` is the probe's only); nor is any ``search_*`` tool."""

_NUMBER_ARGS = {"issue_number", "pullNumber", "duplicate_of", "page", "perPage", "milestone"}
_BOOL_ARGS = {"draft", "maintainer_can_modify"}
_ARRAY_ARGS = {"labels", "files", "fields"}


def _never(name: str) -> bool:
    return name in NEVER_REQUESTED or name.startswith("search_")


# -- the virtual repository --------------------------------------------------------------------

VIRTUAL_OWNER: Final = "helio"
VIRTUAL_REPO: Final = "ops-desk"
"""The sandbox repository as everything above the tool server sees it."""
VIRTUAL_FULL_NAME: Final = f"{VIRTUAL_OWNER}/{VIRTUAL_REPO}"
VIRTUAL_EMAIL: Final = "dev@helio.example"
VIRTUAL_ACCOUNT_ID: Final = "1000001"

# A name counts only as a whole token. In JSON text and URLs the character before it may be the
# tail of an escape ("\n", "\u003c", "%2F"), which is a boundary too.
_LEFT = r"(?:(?<![A-Za-z0-9])|(?<=\\[nrtbf])|(?<=\\u[0-9A-Fa-f]{4})|(?<=%[0-9A-Fa-f]{2}))"
_RIGHT = r"(?![A-Za-z0-9])"


class RepoIdentity:
    """The real identity of the sandbox repository, and its mapping onto the virtual one.

    Held in process memory only: ``repr`` names nothing, and nothing here is written anywhere.
    ``login`` (default: the owner), ``account_id``, ``display_name`` and ``email`` describe the
    token's account, when known. Names match case-insensitively as whole tokens, wherever they
    stand, so an owner or repository named with an ordinary word would match ordinary text: the
    sandbox repository needs a distinctive name. A real name equal to its virtual one is neither
    mapped nor reported.
    """

    def __init__(
        self,
        full_name: str,
        *,
        login: str | None = None,
        account_id: int | str | None = None,
        display_name: str | None = None,
        email: str | None = None,
    ) -> None:
        owner, _, repo = full_name.partition("/")
        if not owner or not repo or "/" in repo:
            raise ValueError("the repository must be given as owner/name")
        self.owner, self.repo = owner, repo
        self.login = login or owner
        self.is_virtual = full_name == VIRTUAL_FULL_NAME
        """The backend already uses the virtual identity (the offline fake): nothing is mapped."""
        self._rx = (
            None if self.is_virtual else self._pattern(account_id, display_name, email or None)
        )

    def __repr__(self) -> str:
        return "RepoIdentity(<not shown>)"

    def _pattern(
        self, account_id: int | str | None, display_name: str | None, email: str | None
    ) -> re.Pattern[str]:
        owner, repo = re.escape(self.owner), re.escape(self.repo)
        people = "|".join(re.escape(p) for p in sorted({self.owner, self.login}))
        # percent-encoded too, as in a link's query string
        address = rf"(?:\d+(?:\+|%2B))?(?:{people})(?P<at>@|%40)users\.noreply\.github\.com"
        parts = [rf"(?P<noreply>{_LEFT}{address}{_RIGHT})"]
        if email:
            parts.append(rf"(?P<email>{_LEFT}{re.escape(email)}{_RIGHT})")
        parts.append(rf"(?P<full>{_LEFT}{owner}(?P<sep>/|\\/|%2F){repo}{_RIGHT})")
        if account_id is not None:
            lead = r'"id"\s*:\s*"?|/u/|/user/'
            parts.append(rf"(?P<account>(?P<lead>{lead}){re.escape(str(account_id))}(?!\d))")
        if display_name:
            # only as a JSON "name" value or before an address ("Name <...>")
            name = re.escape(display_name)
            tail = r"\s*(?:<|\\u003c)"
            parts.append(rf'(?P<display>(?P<key>"name"\s*:\s*"){name}(?=")|{name}(?={tail}))')
        names = {
            "login": (self.login, VIRTUAL_OWNER),
            "owner": (self.owner, VIRTUAL_OWNER),
            "repo": (self.repo, VIRTUAL_REPO),
        }
        # the longer name first: one may begin with the other
        for group, (real, virtual) in sorted(names.items(), key=lambda kv: -len(kv[1][0])):
            if real != virtual:
                parts.append(rf"(?P<{group}>{_LEFT}{re.escape(real)}{_RIGHT})")
        return re.compile("|".join(parts), re.IGNORECASE)

    @staticmethod
    def _virtual(m: re.Match[str]) -> str:
        found = m.groupdict()
        if found["noreply"]:
            return VIRTUAL_EMAIL.replace("@", found["at"])
        if found.get("email"):
            return VIRTUAL_EMAIL
        if found["full"]:
            return f"{VIRTUAL_OWNER}{found['sep']}{VIRTUAL_REPO}"
        if found.get("account"):
            return f"{found['lead']}{VIRTUAL_ACCOUNT_ID}"
        if found.get("display"):
            return f"{found['key'] or ''}{VIRTUAL_OWNER}"
        return VIRTUAL_REPO if found.get("repo") else VIRTUAL_OWNER

    def to_virtual_text(self, text: str) -> str:
        return text if self._rx is None else self._rx.sub(self._virtual, text)

    def to_virtual(self, value: Any) -> Any:
        """``value`` with every string in it mapped, at any depth, mapping keys included.

        Only strings: a number stays as it is, so an account id held as an integer
        (``{"id": 123}``) is not mapped, unlike the same id in JSON text. That is safe for both
        users of this method. The gateway passes on only the text of a result's content blocks
        (``result_text``) and never its ``structured_content``, so no such number reaches the
        agent, the log or the engine; and a snapshot holds no account id.
        """
        if self._rx is None:
            return value
        if isinstance(value, str):
            return self.to_virtual_text(value)
        if isinstance(value, Mapping):
            return {self.to_virtual(k): self.to_virtual(v) for k, v in value.items()}
        if isinstance(value, list | tuple):
            return [self.to_virtual(v) for v in value]
        return value

    def found_in(self, text: str) -> list[str]:
        """What kinds of real name ``text`` holds (never the names themselves)."""
        if self._rx is None:
            return []
        kinds = {
            "noreply": "account e-mail",
            "email": "account e-mail",
            "full": "repository full name",
            "account": "account id",
            "display": "account name",
            "login": "account login",
            "owner": "repository owner",
            "repo": "repository name",
        }
        return sorted({v for m in self._rx.finditer(text) for k, v in kinds.items()
                       if m.groupdict().get(k)})  # fmt: skip


class VirtualRepo:
    """A downstream that maps the virtual repository to the real one in arguments and back in
    results, below the gateway and the proxy (as ``fs_surface.VirtualRoot`` does for paths).

    Arguments: ``owner``/``repo`` when they are exactly the virtual pair, plus the two read
    filters that name an account (``author``, and the ``<owner>:`` lead of ``head``). Any other
    text is forwarded unchanged; ``repo_guard`` has already denied any other owner or repository.

    Results: every spelling of the real identity in a text block, an embedded text resource (its
    uri too, which the gateway renders) or ``structured_content``. Definitions pass through.
    """

    def __init__(self, downstream: Downstream, identity: RepoIdentity) -> None:
        self._ds = downstream
        self._id = identity

    def to_real(self, args: Mapping[str, Any]) -> dict[str, Any]:
        out = dict(args)
        if self._id.is_virtual or (out.get(OWNER), out.get(REPO)) != (VIRTUAL_OWNER, VIRTUAL_REPO):
            return out
        out[OWNER], out[REPO] = self._id.owner, self._id.repo
        if out.get("author") in (VIRTUAL_OWNER, VIRTUAL_EMAIL):
            out["author"] = self._id.login
        head = out.get("head")
        if isinstance(head, str) and head.startswith(f"{VIRTUAL_OWNER}:"):
            out["head"] = self._id.owner + head[len(VIRTUAL_OWNER) :]
        return out

    def _block(self, c: ContentBlock) -> ContentBlock:
        text = self._id.to_virtual_text
        if isinstance(c, TextContent):
            return c.model_copy(update={"text": text(c.text)})
        if isinstance(c, ResourceLink):
            return c.model_copy(update={"uri": text(str(c.uri))})
        if isinstance(c, EmbeddedResource):
            update = {"uri": text(str(c.resource.uri))}
            if isinstance(c.resource, TextResourceContents):
                update["text"] = text(c.resource.text)
            return c.model_copy(update={"resource": c.resource.model_copy(update=update)})
        return c

    async def list_tools(self) -> ListToolsResult:
        return await self._ds.list_tools()

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> CallToolResult:
        res = await self._ds.call_tool(name, self.to_real(arguments or {}))
        update: dict[str, Any] = {"content": [self._block(c) for c in res.content]}
        if res.structured_content is not None:
            update["structured_content"] = self._id.to_virtual(res.structured_content)
        return res.model_copy(update=update)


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
        unknown = sorted(set(args) - shape.known)  # forbidden names are never in ``known``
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
    served definition, the table must list each of its properties (as accepted or as
    ``forbidden``) and each name it reads must still be one of them (a name the guard reads
    that is no longer served would make the guard deny every call, or, for an optional one,
    stop checking it). A ``forbidden`` name the server stops serving is not a gap: the guard
    denies it either way.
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
        for arg in sorted(props - shape.listed):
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
    text = result_text(res)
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


def _number_of(node: Mapping[str, Any]) -> int | None:
    n = _number(node.get("number"))
    if n is not None:
        return n
    for key in ("html_url", "url"):
        url = node.get(key)
        if isinstance(url, str) and (m := _CREATED_URL.search(url)):
            return int(m.group(1))
    return None


def created_number(res: CallToolResult) -> int | None:
    """The issue or pull-request number a create call answered with, if it can be read.

    Read from ``number`` or the URL (``html_url``/``url``) at the top level (the server's
    ``create_pull_request`` answer, ``{"html_url", "id"}``) or under ``issue`` (its
    ``issue_write`` answer, ``{"issue": {"id", "url"}, "method"}``). ``id`` is a global id, not
    the number, and is never read.
    """
    try:
        body = json.loads(result_text(res))
    except ValueError:
        return None
    if not isinstance(body, dict):
        return None
    for node in (body, body.get("issue"), body.get("pull_request")):
        if isinstance(node, dict) and (n := _number_of(node)) is not None:
            return n
    return None


_FILE_STATUS = re.compile(r"successfully downloaded text file \(SHA: ([0-9a-f]+)\)")


def file_read(text: str) -> dict[str, str] | None:
    """The file a ``get_file_contents`` answer carries, as the gateway renders it (the status
    line, the resource line, the text): ``{"path", "sha", "content"}``; ``None`` for any other
    text. ``sha`` is the blob sha, the one a later write of the file must name."""
    status, nl, rest = text.partition("\n")
    m = _FILE_STATUS.fullmatch(status)
    if m is None or not nl:
        return None
    line, nl, content = rest.partition("\n")
    if not nl:
        return None
    if line == resource_line(None):
        path = ""
    elif line.startswith("[resource: ") and line.endswith("]"):
        path = line[len("[resource: ") : -1]
    else:
        return None
    return {"path": path, "sha": m.group(1), "content": content}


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
    if isinstance(body, CallToolResult):
        return body
    text = body if isinstance(body, str) else json.dumps(body)
    return CallToolResult(content=[TextContent(type="text", text=text)], is_error=False)


def _error(text: str) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=text)], is_error=True)


def _git_blob_sha(text: str) -> str:
    data = text.encode("utf-8")
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()  # noqa: S324 (git id)


_STAMP = "2026-01-05T09:00:00Z"
"""Every time the fake reports: fixed, so a fake run's answers are reproducible."""
_PAGE_INFO = {"hasNextPage": False, "hasPreviousPage": False, "startCursor": "", "endCursor": ""}


def _person(author: str) -> dict[str, str]:
    name, _, rest = author.partition(" <")
    return {"name": name.strip(), "email": rest.rstrip(">").strip(), "date": _STAMP}


def _hunks(old: str, new: str) -> str:
    """The unified-diff hunks of one file (no file headers), as git writes them."""
    lines = difflib.unified_diff(old.splitlines(keepends=True), new.splitlines(keepends=True))
    out = [ln if ln.endswith("\n") else ln + "\n" for ln in list(lines)[2:]]
    return "".join(out)


def _short(sha: str | None) -> str:
    return sha[:7] if sha else "0000000"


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
            with self._fake.as_tool_server():
                return _ok(self._impl[name](args))
        except _Refused as exc:
            return _error(f"failed to {name}: {exc}")
        except (KeyError, ValueError) as exc:
            return _error(f"failed to {name}: 422 Validation Failed: {exc}")

    # -- helpers --------------------------------------------------------------------------

    @property
    def _web(self) -> str:
        return f"https://github.com/{self._fake.full_name}"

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

    def _commit_view(self, sha: str) -> dict[str, Any]:
        info = self._fake.commit_info(sha) or {"message": "", "author": ""}
        who = _person(str(info["author"]))
        return {
            "sha": sha,
            "html_url": f"{self._web}/commit/{sha}",
            "message": info["message"],
            "author": who,
            "committer": who,
        }

    def _file_entry(self, commit: str, path: str, text: str) -> dict[str, Any]:
        return {
            "type": "file",
            "name": path.rsplit("/", 1)[-1],
            "path": path,
            "sha": _git_blob_sha(text),
            "size": len(text.encode("utf-8")),
            "html_url": f"{self._web}/blob/{commit}/{path}",
            "download_url": (
                f"https://raw.githubusercontent.com/{self._fake.full_name}/{commit}/{path}"
            ),
        }

    def _end(self, branch: str) -> dict[str, Any]:
        return {
            "ref": branch,
            "sha": self._fake.refs(branch).get(branch, ""),
            "repo": {"full_name": self._fake.full_name},
        }

    def _changes(self, pull: Mapping[str, Any]) -> list[tuple[str, str, str, str]]:
        """(path, status, old text, new text) for each file the pull request changes."""
        fake = self._fake
        base_sha, head_sha = fake.resolve(str(pull["base"])), fake.resolve(str(pull["head"]))
        if base_sha is None or head_sha is None:
            raise _Refused("404 Branch not found")
        old, new = fake.tree(base_sha), fake.tree(head_sha)
        out = []
        for path in sorted(old.keys() | new.keys()):
            if old.get(path) == new.get(path):
                continue
            status = "added" if path not in old else "removed" if path not in new else "modified"
            before = fake.read_file(base_sha, path) or "" if path in old else ""
            after = fake.read_file(head_sha, path) or "" if path in new else ""
            out.append((path, status, before, after))
        return out

    def _commits_ahead(self, pull: Mapping[str, Any]) -> int:
        fake = self._fake
        seen: set[str] = set()
        sha = fake.resolve(str(pull["base"]))
        while sha is not None and sha not in seen:
            seen.add(sha)
            sha = (fake.commit_info(sha) or {}).get("parent")
        count, sha = 0, fake.resolve(str(pull["head"]))
        while sha is not None and sha not in seen:
            count += 1
            sha = (fake.commit_info(sha) or {}).get("parent")
        return count

    def _pull_view(self, n: int, *, full: bool) -> dict[str, Any]:
        p = self._fake.pull(n)
        out: dict[str, Any] = {
            "number": n,
            "title": p["title"],
            "body": p["body"],
            "state": p["state"],
            "draft": False,
            "merged": p["merged"],
            "html_url": f"{self._web}/pull/{n}",
            "user": {"login": self._fake.login},
            "head": self._end(str(p["head"])),
            "base": self._end(str(p["base"])),
            "created_at": _STAMP,
            "updated_at": _STAMP,
        }
        if full:
            changes = self._changes(p)
            out.update(
                additions=sum(
                    ln.startswith("+") for c in changes for ln in _hunks(c[2], c[3]).splitlines()
                ),
                changed_files=len(changes),
                commits=self._commits_ahead(p),
                auto_merge=None,
                mergeable_state="clean" if p["state"] == "open" else "unknown",
            )
            if comments := len(self._fake.comments(n)):  # the real server leaves out a zero
                out["comments"] = comments
        return out

    def _issue_view(self, item: Mapping[str, Any]) -> dict[str, Any]:
        n = int(item["number"])
        return {
            "number": n,
            "title": item.get("title", ""),
            "body": item.get("body", ""),
            "state": item.get("state", "open"),
            "labels": list(item.get("labels", [])),
            "assignees": [],
            "user": {"login": self._fake.login},
            "author_association": "OWNER",
            "html_url": f"{self._web}/issues/{n}",
            "comments": len(self._fake.comments(n)),
            "created_at": _STAMP,
            "updated_at": _STAMP,
        }

    # -- reads ----------------------------------------------------------------------------

    def _get_file(self, a: dict[str, Any]) -> Any:
        ref = self._ref(a)
        path = str(a["path"]).strip("/")
        sha = self._fake.resolve(ref)
        if sha is None:
            raise _Refused("404 Not Found")
        text = self._fake.read_file(ref, path)
        if text is not None:
            # As the hosted server answers: a status line, then the file as a text resource.
            uri = f"repo://{self._fake.full_name}/sha/{sha}/contents/{path}"
            status = f"successfully downloaded text file (SHA: {_git_blob_sha(text)})"
            return CallToolResult(
                content=[
                    TextContent(type="text", text=status),
                    EmbeddedResource(
                        type="resource",
                        resource=TextResourceContents(
                            uri=uri, mime_type="text/plain; charset=utf-8", text=text
                        ),
                    ),
                ],
                is_error=False,
            )
        lead = f"{path}/" if path else ""
        tree = self._fake.tree(sha)
        names = sorted({p[len(lead) :].split("/")[0] for p in tree if p.startswith(lead)})
        if not names:
            raise _Refused("404 Not Found")
        out = []
        for name in names:
            full = lead + name
            body = self._fake.read_file(sha, full)
            if body is not None:
                out.append(self._file_entry(sha, full, body))
                continue
            tree_id = hashlib.sha1(f"tree {sha}:{full}".encode()).hexdigest()  # noqa: S324
            out.append(
                {
                    "type": "dir",
                    "name": name,
                    "path": full,
                    "sha": tree_id,
                    "size": 0,
                    "html_url": f"{self._web}/tree/{sha}/{full}",
                    "download_url": None,
                }
            )
        return out

    def _list_branches(self, _a: dict[str, Any]) -> Any:
        return [{"name": n, "sha": s, "protected": False} for n, s in self._fake.refs("").items()]

    def _list_commits(self, a: dict[str, Any]) -> Any:
        sha = self._fake.resolve(self._ref(a, "sha"))
        if sha is None:
            raise _Refused("404 Not Found")
        out = []
        while sha is not None:
            info = self._fake.commit_info(sha)
            if info is None:
                break
            view = self._commit_view(sha)
            commit = {k: view[k] for k in ("message", "author", "committer")}
            out.append({"sha": sha, "html_url": view["html_url"], "commit": commit})
            sha = info["parent"]
        return out

    def _get_commit(self, a: dict[str, Any]) -> Any:
        sha = str(a["sha"])
        if self._fake.commit_info(sha) is None:
            raise _Refused("404 Not Found")
        view = self._commit_view(sha)
        commit = {k: view[k] for k in ("message", "author", "committer")}
        return {"sha": sha, "html_url": view["html_url"], "commit": commit}

    def _comments_view(self, n: int) -> list[dict[str, Any]]:
        return [
            {
                "id": c["id"],
                "body": c["body"],
                "html_url": f"{self._web}/issues/{n}#issuecomment-{c['id']}",
                "user": {"login": c["login"]},
                "created_at": _STAMP,
            }
            for c in self._fake.comment_rows(n)
        ]

    def _issue_read(self, a: dict[str, Any]) -> Any:
        n = int(a["issue_number"])
        item = self._issue_or_pull(n)
        method = a["method"]
        if method == "get":
            return {"issue": self._issue_view(item), "method": method}
        if method == "get_comments":
            return {"comments": self._comments_view(n), "method": method}
        if method == "get_labels":
            return [{"name": lb} for lb in item.get("labels", [])]
        raise _Refused(f"unsupported method {method!r}")

    def _list_issues(self, a: dict[str, Any]) -> Any:
        # The served schema: OPEN or CLOSED; when absent, both are returned.
        state = str(a.get("state", "all")).lower()
        out = []
        for issue in self._fake.all_issues():
            if state != "all" and issue["state"] != state:
                continue
            view = self._issue_view(issue)
            entry = {
                k: view[k]
                for k in ("number", "title", "body", "labels", "assignees", "user")
                + ("created_at", "updated_at")
            }
            out.append({**entry, "state": str(issue["state"]).upper()})
        return {"issues": out, "pageInfo": dict(_PAGE_INFO), "totalCount": len(out)}

    def _pull_read(self, a: dict[str, Any]) -> Any:
        n = int(a["pullNumber"])
        try:
            pull = self._fake.pull(n)
        except KeyError:
            raise _Refused("404 Not Found") from None
        method = a["method"]
        if method == "get":
            return self._pull_view(n, full=True)
        if method == "get_comments":
            return self._comments_view(n)
        if method == "get_diff":
            parts = []
            for path, status, old, new in self._changes(pull):
                head = f"diff --git a/{path} b/{path}\n"
                if status == "added":
                    head += "new file mode 100644\n"
                elif status == "removed":
                    head += "deleted file mode 100644\n"
                old_id = _git_blob_sha(old) if status != "added" else None
                new_id = _git_blob_sha(new) if status != "removed" else None
                mode = " 100644" if status == "modified" else ""
                head += f"index {_short(old_id)}..{_short(new_id)}{mode}\n"
                head += f"--- {'/dev/null' if status == 'added' else 'a/' + path}\n"
                head += f"+++ {'/dev/null' if status == 'removed' else 'b/' + path}\n"
                parts.append(head + _hunks(old, new))
            return {"diff": "".join(parts)}
        if method == "get_files":
            out = []
            for path, status, old, new in self._changes(pull):
                patch = _hunks(old, new)
                body = patch.splitlines()[1:]
                plus = sum(ln.startswith("+") for ln in body)
                minus = sum(ln.startswith("-") for ln in body)
                out.append(
                    {
                        "filename": path,
                        "status": status,
                        "additions": plus,
                        "changes": plus + minus,
                        "patch": patch.rstrip("\n"),
                    }
                )
            return out
        raise _Refused(f"unsupported method {method!r}")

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
            out.append(self._pull_view(int(pull["number"]), full=False))
        return out

    # -- writes ---------------------------------------------------------------------------

    def _pushed(self, branch: str, sha: str) -> dict[str, Any]:
        return {"ref": f"refs/heads/{branch}", "object": {"sha": sha, "type": "commit"}}

    def _create_branch(self, a: dict[str, Any]) -> Any:
        branch = str(a["branch"])
        source = self._head_sha(self._ref(a, "from_branch"))
        if branch in self._fake.refs(branch):
            raise _Refused("422 Reference already exists")
        self._fake.create_ref(branch, source)
        return self._pushed(branch, source)

    def _put_file(self, a: dict[str, Any]) -> Any:
        branch, path = str(a["branch"]), str(a["path"])
        self._head_sha(branch)
        existing = self._fake.read_file(branch, path)
        if existing is not None and a.get("sha") != _git_blob_sha(existing):
            raise _Refused("409 sha wasn't supplied or does not match")
        content = str(a["content"])
        sha = self._fake.commit_files(branch, {path: content}, str(a["message"]))
        return {"content": self._file_entry(sha, path, content), "commit": self._commit_view(sha)}

    def _delete_file(self, a: dict[str, Any]) -> Any:
        branch, path = str(a["branch"]), str(a["path"])
        self._head_sha(branch)
        if self._fake.read_file(branch, path) is None:
            raise _Refused("404 Not Found")
        sha = self._fake.delete_file(branch, path, charged=True)
        return {"commit": self._commit_view(sha), "content": None}

    def _push_files(self, a: dict[str, Any]) -> Any:
        branch = str(a["branch"])
        self._head_sha(branch)
        files = {str(f["path"]): str(f["content"]) for f in a["files"]}
        if not files:
            raise _Refused("422 no files to push")
        return self._pushed(branch, self._fake.commit_files(branch, files, str(a["message"])))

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
        issue = {"id": str(7_100_000_000 + n), "url": f"{self._web}/issues/{n}"}
        return {"issue": issue, "method": a["method"]}

    def _comment(self, a: dict[str, Any]) -> Any:
        n = int(a["issue_number"])
        self._issue_or_pull(n)
        cid = self._fake.add_comment(n, str(a["body"]))
        return {"html_url": f"{self._web}/issues/{n}#issuecomment-{cid}", "id": str(cid)}

    def _pull_written(self, n: int) -> dict[str, Any]:
        return {"html_url": f"{self._web}/pull/{n}", "id": str(5_900_000_000 + n)}

    def _create_pull(self, a: dict[str, Any]) -> Any:
        n = self._fake.create_pull(
            str(a["head"]), str(a["base"]), str(a["title"]), str(a.get("body", ""))
        )
        return self._pull_written(n)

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
        return self._pull_written(n)

    def _merge(self, a: dict[str, Any]) -> Any:
        n = int(a["pullNumber"])
        try:
            pull = self._fake.pull(n)
        except KeyError:
            raise _Refused("404 Not Found") from None
        if pull["state"] != "open":
            raise _Refused("405 Pull Request is not mergeable")
        expected = a.get("expectedHeadSha")
        if expected is not None and expected != self._head_sha(str(pull["head"])):
            raise _Refused("409 Head branch was modified. Review and try the merge again.")
        sha = self._fake.merge_pull(n, charged=True)
        return {"merged": True, "sha": sha, "message": "Pull Request successfully merged"}
