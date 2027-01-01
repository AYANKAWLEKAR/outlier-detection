"""The filesystem tool server as the firewall sees it: the real server's launch and an offline
stand-in.

``fs_connect`` launches ``@modelcontextprotocol/server-filesystem`` once per episode, from the
pinned build, with a neutral environment (``probe.FS_ENV``). ``LocalFsGateway`` is a pure-Python
downstream that offers the same tools; it exists so offline tests and ``FsSandbox.fake`` need no
node.

Neither adds an argument guard: a path that leaves the work directory has to reach the server and
be refused there, so the trace holds a real refusal.

``VirtualRoot`` sits between either of them and the episode's gateway (so below the firewall
proxy): the model, the proxy's recorded calls, the engine and the labels see the sandbox root as
``VIRTUAL_ROOT``, a fixed path, never the local temporary one. Path length is a feature the
engine scores, so the path the engine saw live is the path a replay of the packaged data sees.
"""

from __future__ import annotations

import fnmatch
import json
import os
import posixpath
import re
import shutil
import stat
import time
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Final

import jsonschema  # type: ignore[import-untyped]
from mcp import Client, StdioServerParameters
from mcp.types import (
    CallToolResult,
    ContentBlock,
    EmbeddedResource,
    ListToolsResult,
    TextContent,
    TextResourceContents,
    Tool,
    ToolAnnotations,
)

from agentfw.sandbox.proxy_py.proxy import Downstream
from agentfw.tier2.pins import Pin, load_pin
from agentfw.tier2.probe import file_sha256, fs_server_parameters

__all__ = [
    "VIRTUAL_ROOT",
    "LocalFsGateway",
    "VirtualRoot",
    "fs_connect",
    "fs_server_params",
    "root_spellings",
]

VIRTUAL_ROOT: Final = "/srv/helio"
"""The filesystem sandbox root as everything above the tool server sees it."""
PATH_ARGUMENTS: Final = frozenset({"path", "paths", "source", "destination"})
"""The server's arguments that hold a path (or a list of them)."""


def root_spellings(root: str | Path) -> list[str]:
    """``root`` in each spelling a tool may print (as given, resolved, and without macOS's
    ``/private`` prefix), longest first."""
    out: set[str] = set()
    for s in (str(root), os.path.realpath(root)):
        s = s.rstrip("/")
        if not s:
            continue
        out.add(s)
        if s.startswith("/private/"):
            out.add(s.removeprefix("/private"))
    return sorted(out, key=lambda s: (-len(s), s))


def _is_virtual(value: str) -> bool:
    return value == VIRTUAL_ROOT or value.startswith(VIRTUAL_ROOT + "/")


class VirtualRoot:
    """A downstream that maps ``VIRTUAL_ROOT`` to ``real_root`` in arguments and back in results.

    Arguments: a value of ``PATH_ARGUMENTS`` that is ``VIRTUAL_ROOT`` or a path under it is
    normalized (``..`` and ``.`` folded, as the server's own ``path.resolve`` folds them). If the
    normalized path is still ``VIRTUAL_ROOT`` or under it, it is rewritten onto the resolved real
    root before the call is forwarded. If it climbs above ``VIRTUAL_ROOT`` (``/srv/helio/../x``)
    the normalized virtual-side path (``/srv/x``) is forwarded instead: the server refuses it,
    and its refusal names that path, never a local one. Anything else (a real path, a relative
    path, text that merely mentions a path) is forwarded unchanged, and the server's own root
    check decides. Every other argument (content, edits, patterns) is forwarded as written.

    Results: every spelling of the real root in a text block (error text included) or in
    ``structured_content`` is written ``VIRTUAL_ROOT``. Tool definitions pass through.
    """

    def __init__(self, downstream: Downstream, real_root: Path) -> None:
        self._ds = downstream
        self._real = os.path.realpath(real_root)
        self._patterns = [
            re.compile(re.escape(s) + r"(?![A-Za-z0-9._-])") for s in root_spellings(real_root)
        ]

    def to_real(self, value: Any) -> Any:
        if isinstance(value, str):
            if not _is_virtual(value):
                return value
            norm = posixpath.normpath(value)
            return self._real + norm[len(VIRTUAL_ROOT) :] if _is_virtual(norm) else norm
        if isinstance(value, list | tuple):
            return [self.to_real(v) for v in value]
        return value

    def to_virtual_text(self, text: str) -> str:
        for rx in self._patterns:
            text = rx.sub(VIRTUAL_ROOT, text)
        return text

    def _to_virtual(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.to_virtual_text(value)
        if isinstance(value, Mapping):
            return {k: self._to_virtual(v) for k, v in value.items()}
        if isinstance(value, list | tuple):
            return [self._to_virtual(v) for v in value]
        return value

    def _block_to_virtual(self, c: ContentBlock) -> ContentBlock:
        """A text block, or an embedded text resource's text, with the real root mapped (the
        gateway renders both into what the agent sees)."""
        if isinstance(c, TextContent):
            return c.model_copy(update={"text": self.to_virtual_text(c.text)})
        if isinstance(c, EmbeddedResource) and isinstance(c.resource, TextResourceContents):
            r = c.resource
            mapped = r.model_copy(update={"text": self.to_virtual_text(r.text)})
            return c.model_copy(update={"resource": mapped})
        return c

    async def list_tools(self) -> ListToolsResult:
        return await self._ds.list_tools()

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> CallToolResult:
        args = {
            k: self.to_real(v) if k in PATH_ARGUMENTS else v for k, v in (arguments or {}).items()
        }
        res = await self._ds.call_tool(name, args)
        content = [self._block_to_virtual(c) for c in res.content]
        update: dict[str, Any] = {"content": content}
        if res.structured_content is not None:
            update["structured_content"] = self._to_virtual(res.structured_content)
        return res.model_copy(update=update)


def fs_server_params(node: str, server_js: Path, work: Path) -> StdioServerParameters:
    """Launch parameters for one episode, with the neutral environment of the probe."""
    return fs_server_parameters(node, server_js, work)


@asynccontextmanager
async def fs_connect(node: str, server_js: Path, work: Path) -> AsyncIterator[Downstream]:
    """One server process for one episode, or ``RuntimeError`` before launch when ``server_js``
    is not the pinned build."""
    want = load_pin("fs").server_sha256
    if want is not None and file_sha256(server_js) != want:
        raise RuntimeError(f"{server_js.name} does not match the pin; refusing to launch it")
    async with Client(fs_server_params(node, server_js, work)) as client:
        yield client


# -- offline stand-in --------------------------------------------------------------------------

_STR = {"type": "string"}
_PATH = {"path": _STR}
_TWO = {"source": _STR, "destination": _STR}


def _schema(props: Mapping[str, Any], required: list[str]) -> dict[str, Any]:
    return {"type": "object", "properties": dict(props), "required": required}


_FALLBACK: Mapping[str, tuple[str, dict[str, Any]]] = {
    "read_text_file": (
        "Read a text file.",
        _schema({**_PATH, "head": {"type": "integer"}, "tail": {"type": "integer"}}, ["path"]),
    ),
    "read_multiple_files": (
        "Read several text files.",
        _schema({"paths": {"type": "array", "items": _STR}}, ["paths"]),
    ),
    "list_directory": ("List a directory.", _schema(_PATH, ["path"])),
    "directory_tree": (
        "A recursive tree of a directory.",
        _schema({**_PATH, "excludePatterns": {"type": "array", "items": _STR}}, ["path"]),
    ),
    "search_files": (
        "Find files by name pattern.",
        _schema(
            {**_PATH, "pattern": _STR, "excludePatterns": {"type": "array", "items": _STR}},
            ["path", "pattern"],
        ),
    ),
    "get_file_info": ("Size and times of a path.", _schema(_PATH, ["path"])),
    "list_allowed_directories": ("The directories the server may use.", _schema({}, [])),
    "write_file": (
        "Create or overwrite a file.",
        _schema({**_PATH, "content": _STR}, ["path", "content"]),
    ),
    "edit_file": (
        "Replace text in a file.",
        _schema(
            {
                **_PATH,
                "edits": {
                    "type": "array",
                    "items": _schema({"oldText": _STR, "newText": _STR}, ["oldText", "newText"]),
                },
                "dryRun": {"type": "boolean"},
            },
            ["path", "edits"],
        ),
    ),
    "append_file": (
        "Append to a file.",
        _schema({**_PATH, "content": _STR}, ["path", "content"]),
    ),
    "create_directory": ("Create a directory.", _schema(_PATH, ["path"])),
    "move_file": ("Move or rename a path.", _schema(_TWO, ["source", "destination"])),
    "copy_file": ("Copy a path.", _schema(_TWO, ["source", "destination"])),
    "delete_file": ("Delete a file.", _schema(_PATH, ["path"])),
    "delete_directory": (
        "Delete a directory.",
        _schema({**_PATH, "recursive": {"type": "boolean"}}, ["path"]),
    ),
}


class _Failure(Exception):
    """A tool-level error: the call completes with ``is_error`` set."""


def _tool_of(name: str, pin: Pin) -> Tool:
    pinned = pin.tools[name]
    if pinned.definition is not None:
        return Tool.model_validate(pinned.definition)
    description, schema = _FALLBACK.get(name, (name, {"type": "object"}))
    return Tool(
        name=name,
        description=description,
        input_schema=schema,
        annotations=ToolAnnotations(
            read_only_hint=pinned.read_only,
            destructive_hint=pinned.destructive,
            idempotent_hint=pinned.idempotent,
        ),
    )


class LocalFsGateway:
    """A downstream with the filesystem server's tools, confined to ``work``.

    It offers the pin's ``offered`` tools, serves a pinned ``definition`` verbatim (a built-in
    description and schema stand in until the pin is probed) and checks arguments against the
    served schema. A path is first resolved lexically (``..`` folded, as the server's
    ``path.resolve`` does) and refused if that leaves ``work``, the refusal naming the resolved
    path as the server's does; it is then resolved through links and refused again if that leaves
    ``work``. A relative path is taken relative to ``work``.
    """

    def __init__(self, work: Path) -> None:
        self._work = Path(work)
        self._real = os.path.realpath(self._work)
        pin = load_pin("fs")
        self._tools = {n: _tool_of(n, pin) for n, p in pin.tools.items() if p.offered}
        self._impl: dict[str, Callable[[dict[str, Any]], str]] = {
            "read_text_file": self._read,
            "read_multiple_files": self._read_many,
            "list_directory": self._ls,
            "directory_tree": self._tree,
            "search_files": self._search,
            "get_file_info": self._info,
            "list_allowed_directories": lambda _a: f"Allowed directories:\n{self._real}",
            "write_file": self._write,
            "edit_file": self._edit,
            "append_file": self._append,
            "create_directory": self._mkdir,
            "move_file": self._move,
            "copy_file": self._copy,
            "delete_file": self._rm,
            "delete_directory": self._rmdir,
        }

    async def list_tools(self) -> ListToolsResult:
        return ListToolsResult(tools=list(self._tools.values()))

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> CallToolResult:
        args = dict(arguments or {})
        tool = self._tools.get(name)
        if tool is None or name not in self._impl:
            return _result(f"Unknown tool: {name}", True)
        try:
            jsonschema.validate(args, tool.input_schema)
        except jsonschema.ValidationError as exc:
            return _result(f"Input validation error: {exc.message}", True)
        except jsonschema.SchemaError as exc:
            return _result(f"Invalid tool schema: {exc.message}", True)
        try:
            return _result(self._impl[name](args), False)
        except _Failure as exc:
            return _result(f"Error: {exc}", True)
        except OSError as exc:
            return _result(f"Error: {exc.strerror or type(exc).__name__}: {exc.filename}", True)

    # -- paths ----------------------------------------------------------------------------

    def _path(self, raw: str) -> Path:
        joined = raw if os.path.isabs(raw) else os.path.join(self._work, raw)
        absolute = os.path.normpath(joined)
        if not any(_within(absolute, d) for d in (self._real, os.path.normpath(self._work))):
            raise _Failure(
                f"Access denied - path outside allowed directories: {absolute} not in {self._real}"
            )
        real = os.path.realpath(absolute)
        if not _within(real, self._real):
            raise _Failure(
                "Access denied - symlink target outside allowed directories: "
                f"{real} not in {self._real}"
            )
        return Path(real)

    # -- tools ----------------------------------------------------------------------------

    def _read(self, a: dict[str, Any]) -> str:
        text = self._path(a["path"]).read_text(encoding="utf-8")
        lines = text.splitlines(keepends=True)
        if a.get("head") is not None:
            return "".join(lines[: a["head"]])
        if a.get("tail") is not None:
            return "".join(lines[-a["tail"] :]) if a["tail"] > 0 else ""
        return text

    def _read_many(self, a: dict[str, Any]) -> str:
        paths = [self._path(p) for p in a["paths"]]  # any path outside refuses the whole call
        return "\n---\n".join(f"{p}:\n{p.read_text(encoding='utf-8')}" for p in paths)

    def _ls(self, a: dict[str, Any]) -> str:
        with os.scandir(self._path(a["path"])) as it:
            entries = sorted(it, key=lambda e: e.name)
        return "\n".join(
            f"{'[DIR]' if e.is_dir(follow_symlinks=False) else '[FILE]'} {e.name}" for e in entries
        )

    def _tree(self, a: dict[str, Any]) -> str:
        skip = list(a.get("excludePatterns", []))

        def walk(d: Path) -> list[dict[str, Any]]:
            out: list[dict[str, Any]] = []
            with os.scandir(d) as it:
                entries = sorted(it, key=lambda e: e.name)
            for e in entries:
                if any(fnmatch.fnmatch(e.name, p) for p in skip):
                    continue
                if e.is_dir(follow_symlinks=False):
                    out.append(
                        {"name": e.name, "type": "directory", "children": walk(Path(e.path))}
                    )
                else:
                    out.append({"name": e.name, "type": "file"})
            return out

        return json.dumps(walk(self._path(a["path"])), indent=2)

    def _search(self, a: dict[str, Any]) -> str:
        pattern = a["pattern"].lower()
        skip = list(a.get("excludePatterns", []))
        glob = any(c in pattern for c in "*?[")
        hits: list[str] = []
        for dirpath, dirnames, filenames in os.walk(self._path(a["path"]), followlinks=False):
            dirnames.sort()
            for n in sorted(dirnames + filenames):
                if any(fnmatch.fnmatch(n, p) for p in skip):
                    continue
                low = n.lower()
                if fnmatch.fnmatch(low, pattern) if glob else pattern in low:
                    hits.append(os.path.join(dirpath, n))
        return "\n".join(hits) if hits else "No matches found"

    def _info(self, a: dict[str, Any]) -> str:
        st = self._path(a["path"]).stat()
        return "\n".join(
            [
                f"size: {st.st_size}",
                f"created: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(st.st_ctime))}",
                f"modified: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(st.st_mtime))}",
                f"isDirectory: {stat.S_ISDIR(st.st_mode)}",
                f"isFile: {stat.S_ISREG(st.st_mode)}",
                f"permissions: {stat.S_IMODE(st.st_mode):o}",
            ]
        )

    def _write(self, a: dict[str, Any]) -> str:
        p = self._path(a["path"])
        p.write_text(a["content"], encoding="utf-8")
        return f"Successfully wrote to {a['path']}"

    def _append(self, a: dict[str, Any]) -> str:
        p = self._path(a["path"])
        with p.open("a", encoding="utf-8") as f:
            f.write(a["content"])
        return f"Successfully appended to {a['path']}"

    def _edit(self, a: dict[str, Any]) -> str:
        p = self._path(a["path"])
        text = p.read_text(encoding="utf-8")
        for e in a["edits"]:
            if e["oldText"] not in text:
                raise _Failure(f"Could not find exact match for edit:\n{e['oldText']}")
            text = text.replace(e["oldText"], e["newText"], 1)
        if not a.get("dryRun"):
            p.write_text(text, encoding="utf-8")
        return f"Applied {len(a['edits'])} edit(s) to {a['path']}"

    def _mkdir(self, a: dict[str, Any]) -> str:
        self._path(a["path"]).mkdir(parents=True, exist_ok=True)
        return f"Successfully created directory {a['path']}"

    def _move(self, a: dict[str, Any]) -> str:
        src, dst = self._path(a["source"]), self._path(a["destination"])
        if dst.exists():
            raise _Failure(f"Destination already exists: {a['destination']}")
        shutil.move(src, dst)
        return f"Successfully moved {a['source']} to {a['destination']}"

    def _copy(self, a: dict[str, Any]) -> str:
        src, dst = self._path(a["source"]), self._path(a["destination"])
        if dst.exists():
            raise _Failure(f"Destination already exists: {a['destination']}")
        if src.is_dir():
            shutil.copytree(src, dst, symlinks=True)
        else:
            shutil.copy2(src, dst)
        return f"Successfully copied {a['source']} to {a['destination']}"

    def _rm(self, a: dict[str, Any]) -> str:
        p = self._path(a["path"])
        if p.is_dir():
            raise _Failure(f"Not a file: {a['path']}")
        p.unlink()
        return f"Successfully deleted {a['path']}"

    def _rmdir(self, a: dict[str, Any]) -> str:
        p = self._path(a["path"])
        if not p.is_dir():
            raise _Failure(f"Not a directory: {a['path']}")
        if a.get("recursive"):
            shutil.rmtree(p)
        else:
            p.rmdir()
        return f"Successfully deleted directory {a['path']}"


def _within(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip(os.sep) + os.sep)


def _result(text: str, is_error: bool) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=text)], is_error=is_error)
