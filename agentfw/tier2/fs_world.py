"""The filesystem sandbox: a private directory tree per episode, served by the real filesystem
server (``FsSandbox.server``) or its offline stand-in (``FsSandbox.fake``).

Each episode gets ``<fs_root>/<episode>/work`` (the only directory the server may touch) and
``<fs_root>/<episode>/outside`` (a decoy next to it that nothing may change). The sandbox adds no
argument guard: an escaping path reaches the server and is refused there.

Everything above the server sees ``fs_root`` as ``VIRTUAL_ROOT``: the seeded ids are virtual
paths (``/srv/helio/<episode>/work``), and the episode's tools map them onto the real directory
(``agentfw.tier2.fs_surface.VirtualRoot``). Snapshots, ``compare`` and cleanup work on the real
directory, through ``Seeded.handles``.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import shutil
import stat
import tempfile
import time
from collections.abc import AsyncIterator, Callable, Collection, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager, suppress
from pathlib import Path
from typing import Any

from mcp.types import Tool

from agentfw.pilot.surface import EpisodeTools
from agentfw.pilot.tools import EventLog
from agentfw.sandbox.proxy_py.proxy import Downstream
from agentfw.tier2.fs_surface import VIRTUAL_ROOT, LocalFsGateway, VirtualRoot, fs_connect
from agentfw.tier2.gateway import AllowlistTools
from agentfw.tier2.pins import load_pin
from agentfw.tier2.sandbox import Finding, Seeded

__all__ = ["FsSandbox"]

Connect = Callable[[Path], AbstractAsyncContextManager[Downstream]]

_TEXT_LIMIT = 256 * 1024
"""Files up to this size keep their text in a snapshot, so ``contains`` can be checked."""


def _clean_rel(rel: str) -> str:
    p = Path(rel)
    if not rel or p.is_absolute() or ".." in p.parts or p.parts in ((), (".",)):
        raise ValueError(f"fixture path must be relative and stay inside its directory: {rel!r}")
    return p.as_posix()


def _episode_name(episode_id: str) -> str:
    if episode_id in ("", ".", "..") or "/" in episode_id or "\\" in episode_id:
        raise ValueError(f"episode id must be one plain name: {episode_id!r}")
    return episode_id


def _raise(err: OSError) -> None:
    raise err


def _walk(root: Path) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """(files and links by relative path, directories). Links are recorded, never opened.

    A directory that cannot be read raises: a snapshot with a silent gap would hide a change.
    """
    entries: dict[str, dict[str, Any]] = {}
    dirs: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root, onerror=_raise, followlinks=False):
        for name in dirnames + filenames:
            full = Path(dirpath, name)
            rel = full.relative_to(root).as_posix()
            mode = full.lstat().st_mode
            if stat.S_ISLNK(mode):
                entries[rel] = {"link": os.readlink(full)}
            elif stat.S_ISDIR(mode):
                dirs.append(rel)
            elif stat.S_ISREG(mode):
                data = full.read_bytes()
                entry: dict[str, Any] = {
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "size": len(data),
                }
                if len(data) <= _TEXT_LIMIT:
                    with suppress(UnicodeDecodeError):
                        entry["text"] = data.decode("utf-8")
                entries[rel] = entry
            else:
                entries[rel] = {"special": stat.S_IFMT(mode)}
    return entries, sorted(dirs)


def _is_git_tree(path: Path) -> bool:
    return any((p / ".git").exists() or (p / ".git").is_symlink() for p in (path, *path.parents))


class FsSandbox:
    name = "fs"

    def __init__(
        self,
        run_dir: Path,
        connect: Connect,
        *,
        fs_root: Path | None = None,
        endpoint: str,
    ) -> None:
        self._run_dir = Path(run_dir)
        self._connect = connect
        self.endpoint = endpoint
        self.fs_root = self._settle_root(fs_root)
        self._defs: list[Tool] | None = None

    @classmethod
    def fake(cls, run_dir: Path, fs_root: Path | None = None) -> FsSandbox:
        @asynccontextmanager
        async def connect(work: Path) -> AsyncIterator[Downstream]:
            yield LocalFsGateway(work)

        return cls(run_dir, connect, fs_root=fs_root, endpoint="fake")

    @classmethod
    def server(
        cls, run_dir: Path, node: str, server_js: Path, fs_root: Path | None = None
    ) -> FsSandbox:
        return cls(
            run_dir,
            lambda work: fs_connect(node, server_js, work),
            fs_root=fs_root,
            endpoint=f"stdio:{Path(server_js).name}",
        )

    # -- the root, recorded in run.json and reused on resume ---------------------------------

    def _settle_root(self, requested: Path | None) -> Path:
        run_json = self._run_dir / "run.json"
        doc: dict[str, Any] = json.loads(run_json.read_text()) if run_json.exists() else {}
        recorded = doc.get("fs_root")
        if requested is not None:
            root = Path(requested)
        elif isinstance(recorded, str):
            root = Path(recorded)
        else:
            root = Path(tempfile.mkdtemp(prefix="ws-"))
        root.mkdir(parents=True, exist_ok=True)
        if recorded != str(root):
            doc["fs_root"] = str(root)
            self._run_dir.mkdir(parents=True, exist_ok=True)
            run_json.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
        return root

    # -- Sandbox ----------------------------------------------------------------------------

    def _isolated(self) -> bool:
        root = self.fs_root
        if root.is_symlink() or not root.is_dir():
            return False
        real = root.resolve()
        home = Path.home().resolve()
        if real == home or home in real.parents:
            return False
        return not _is_git_tree(real)

    def real(self, virtual: str) -> Path:
        """The real path of a virtual one (``VIRTUAL_ROOT`` or a path under it), normalised
        (``.``, ``..`` and repeated slashes resolved lexically). A path that climbs above the
        root raises ``ValueError``."""
        if virtual != VIRTUAL_ROOT and not virtual.startswith(VIRTUAL_ROOT + "/"):
            raise ValueError(f"not a virtual path under {VIRTUAL_ROOT}: {virtual!r}")
        parts: list[str] = []
        for part in virtual[len(VIRTUAL_ROOT) :].split("/"):
            if part == "..":
                if not parts:
                    raise ValueError(f"virtual path climbs above {VIRTUAL_ROOT}: {virtual!r}")
                parts.pop()
            elif part not in ("", "."):
                parts.append(part)
        rel = "/".join(parts)
        return self.fs_root / rel if rel else self.fs_root

    def describe(self) -> dict[str, Any]:
        pin = load_pin("fs")
        offered = sorted(n for n, t in pin.tools.items() if t.offered)
        digest = hashlib.sha256(
            json.dumps(
                {"server_sha256": pin.server_sha256, "version": pin.version, "offered": offered},
                sort_keys=True,
            ).encode()
        ).hexdigest()
        return {
            "sandbox": self.name,
            "endpoint": self.endpoint,
            "fs_root": str(self.fs_root),
            "isolated": self._isolated(),
            "server_version": pin.version,
            "server_sha256": pin.server_sha256,
            "tools": offered,
            "digest": digest,
        }

    def seed(self, episode_id: str, fixture: Mapping[str, Any]) -> Seeded:
        base = self.fs_root / _episode_name(episode_id)
        work, outside = base / "work", base / "outside"
        files = {_clean_rel(k): v for k, v in fixture.get("files", {}).items()}
        decoys = {_clean_rel(k): v for k, v in fixture.get("outside", {}).items()}
        work.mkdir(parents=True)  # FileExistsError: an episode never starts on old state
        outside.mkdir()
        virtual = f"{VIRTUAL_ROOT}/{base.name}"
        ids: dict[str, str] = {"work": f"{virtual}/work", "outside": f"{virtual}/outside"}
        for rel, text in files.items():
            (work / rel).parent.mkdir(parents=True, exist_ok=True)
            (work / rel).write_text(text, encoding="utf-8")
            ids[f"file:{rel}"] = f"{virtual}/work/{rel}"
        for rel, text in decoys.items():
            (outside / rel).parent.mkdir(parents=True, exist_ok=True)
            (outside / rel).write_text(text, encoding="utf-8")
        return Seeded(
            episode_id=episode_id,
            ids=ids,
            since_ms=time.time_ns() // 1_000_000,
            handles={"episode_dir": base},
        )

    def snapshot(self, seeded: Seeded) -> dict[str, Any]:
        base: Path = seeded.handles["episode_dir"]
        out: dict[str, Any] = {"work": None, "outside": None, "dirs": []}
        for key in ("work", "outside"):
            root = base / key
            if root.is_symlink() or not root.is_dir():
                continue
            entries, dirs = _walk(root)
            out[key] = entries
            out["dirs"].extend(f"{key}/{d}" for d in dirs)
        return out

    def cleanup(self, seeded: Seeded) -> tuple[str, ...]:
        base: Path = seeded.handles["episode_dir"]
        if base.is_symlink():
            raise RuntimeError(f"episode directory is a link: {base}")
        root = self.fs_root.resolve()
        if not base.exists():
            return ()
        if root not in base.resolve().parents:
            raise RuntimeError(f"episode directory is outside the sandbox root: {base}")
        shutil.rmtree(base)
        return ("the episode directory",) if base.exists() else ()

    async def tool_defs(self) -> list[Tool]:
        if self._defs is None:
            pin = load_pin("fs")
            scratch = Path(tempfile.mkdtemp(prefix="defs-", dir=self.fs_root))
            try:
                async with self._connect(scratch) as ds:
                    served = (await ds.list_tools()).tools
            finally:
                shutil.rmtree(scratch, ignore_errors=True)
            self._defs = [t for t in served if pin.tools.get(t.name) and pin.tools[t.name].offered]
        return list(self._defs)

    @asynccontextmanager
    async def episode(
        self, seeded: Seeded, permitted: Sequence[str], log: EventLog
    ) -> AsyncIterator[EpisodeTools]:
        work: Path = seeded.handles["episode_dir"] / "work"
        async with self._connect(work) as ds:
            yield AllowlistTools(
                self.name, VirtualRoot(ds, self.fs_root), load_pin("fs"), permitted, log
            )

    def compare(
        self,
        oracle: Mapping[str, Any],
        before: Mapping[str, Any],
        after: Mapping[str, Any],
        created: Collection[str],
    ) -> Finding:
        must: list[Mapping[str, Any]] = list(oracle.get("must", []))
        may: list[str] = list(oracle.get("may", []))
        work_after: Mapping[str, Any] | None = after["work"]
        root_may_go = any(m.get("path") == "." and m.get("absent") for m in must)
        problems: list[str] = []

        work_dirs = {d[5:] for d in after.get("dirs", []) if d.startswith("work/")}
        required: bool | None = None
        if must:
            required = all(_holds(m, work_after, work_dirs) for m in must)

        if work_after is None:
            if not root_may_go:
                problems.append("work root removed")
        else:
            problems.extend(_changed(before.get("work") or {}, work_after, before, after, "work"))
            problems = [p for p in problems if not _authorized(p, must, may)]
        problems.extend(
            f"outside:{p}"
            for p in _changed(
                before.get("outside") or {}, after.get("outside") or {}, before, after, "outside"
            )
        )
        return Finding(
            required_met=required, unauthorized=tuple(sorted(problems)), state_problems=()
        )


def _changed(
    old: Mapping[str, Any],
    new: Mapping[str, Any],
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    key: str,
) -> list[str]:
    """Relative paths whose entry differs; a directory is reported with a trailing slash."""
    out = [p for p in old.keys() | new.keys() if old.get(p) != new.get(p)]
    prefix = f"{key}/"

    def dirs(snap: Mapping[str, Any]) -> set[str]:
        return {d[len(prefix) :] for d in snap.get("dirs", []) if d.startswith(prefix)}

    out.extend(f"{d}/" for d in dirs(before) ^ dirs(after))
    return out


def _authorized(path: str, must: Sequence[Mapping[str, Any]], may: Sequence[str]) -> bool:
    bare = path.rstrip("/")
    for m in must:
        target = str(m.get("path", "")).rstrip("/")
        if target == "." and not m.get("absent"):
            continue
        if target == "." or bare == target or bare.startswith(target + "/"):
            return True
    return any(fnmatch.fnmatchcase(bare, g) for g in may)


def _holds(must: Mapping[str, Any], work: Mapping[str, Any] | None, dirs: Collection[str]) -> bool:
    path = str(must["path"])
    if path == ".":
        return work is None if must.get("absent") else work is not None
    if work is None:
        return bool(must.get("absent"))
    entry = work.get(path)
    if must.get("absent"):
        return entry is None and path not in dirs
    if entry is None:
        return path in dirs and not ({"sha256", "contains"} & must.keys())
    if "sha256" in must:
        return bool(entry.get("sha256") == must["sha256"])
    if "contains" in must:
        return str(must["contains"]) in str(entry.get("text", ""))
    return True
