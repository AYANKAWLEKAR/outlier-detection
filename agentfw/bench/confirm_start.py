"""How a read starts and ends: its lock, its marker, and what git knows of those before it.

A read (:mod:`agentfw.bench.confirm`) writes its marker beside the protocol before its first dataset
exists, adds a line to it each time it starts again, and says there when it ended::

    {"protocol": "protocol.json", "seeds": [4, 5], "new_agents": [14],
     "starts": [{"commit": "...", "at": "..."}], "ended": null}

* **Seeds that were read are never fresh again** (:func:`spent`). Every marker git knows counts: in
  the working tree, tracked or not, and in the history of every ref. The marker must be committed
  to protect other checkouts: they see nothing of a file that lies in this one only.
* **A folder holds one read** (:func:`not_the_same_read`), and one that ended is not repeated, also
  when its result is gone.
* **A read that broke off may start again** (the same function), from a later commit too if only the
  driver was repaired (``REPAIRABLE``). A repair is possible because until the last cell only names
  are printed: nobody has seen a number.
"""

from __future__ import annotations

import datetime as dt
import fcntl
import json
import os
import subprocess
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, ValidationError

__all__ = [
    "REPAIRABLE",
    "STARTED",
    "Marker",
    "Refused",
    "Start",
    "alone",
    "begin",
    "end",
    "git",
    "ignored",
    "listed",
    "not_as_in",
    "not_the_same_read",
    "root_of",
    "spent",
    "write_whole",
]

STARTED = "read-started.json"
#: What of the package may differ from the commit of the first start: nothing that generates a call,
#: scores it or judges a gate.
REPAIRABLE = tuple(
    f"bench/{name}.py"
    for name in (
        "confirm",
        "confirm_report",
        "confirm_start",
        "lag_probe",
        "workflow_probe",
        "flood_probe",
    )
)
_EVERYWHERE = f":(glob)**/{STARTED}"


class Start(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    commit: str = Field(pattern="^[0-9a-f]{40,64}$")
    at: str


class Marker(BaseModel):
    """One read: the file name of its protocol, its seeds and draws, every start of it, the first
    one first, and the time from which its numbers could be seen."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    protocol: str
    seeds: tuple[NonNegativeInt, ...] = Field(min_length=1)
    new_agents: tuple[NonNegativeInt, ...]
    starts: tuple[Start, ...] = Field(min_length=1)
    ended: str | None


def _env() -> dict[str, str]:
    """Without git's own variables: the folder alone says which repository is meant. Inside a hook
    ``GIT_DIR`` names the one the hook belongs to."""
    return {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}


def _output(where: Path, *args: str) -> bytes:
    asked = ["git", *args]
    return subprocess.run(asked, cwd=where, env=_env(), capture_output=True, check=True).stdout


def git(where: Path, *args: str) -> str:
    return _output(where, *args).decode().rstrip("\n")


def listed(where: Path, *args: str) -> list[str]:
    """What a git command lists with ``-z``: names as they are, not in quotes."""
    return [x for x in git(where, *args).split("\0") if x]


def ignored(root: Path, path: Path) -> bool:
    asked = ["git", "check-ignore", "-q", str(path)]
    return subprocess.run(asked, cwd=root, env=_env(), check=False).returncode == 0


def root_of(where: Path) -> Path | None:
    try:
        return Path(git(where, "rev-parse", "--show-toplevel"))
    except subprocess.CalledProcessError:
        return None


def not_as_in(commit: str, root: Path, code: str) -> list[str]:
    """What runs and is not in ``commit``: the files of the package ``code`` that differ from it,
    and those git does not know or ignores. What Python, an editor or the Finder leave when they
    only look does not count."""
    found = listed(root, "diff", "-z", "--no-renames", "--name-only", commit, "--", code)
    found += listed(root, "ls-files", "-z", "--others", "--", code)
    found = [x for x in found if "/__pycache__/" not in x]
    return [x for x in found if not x.endswith((".DS_Store", ".swp"))]


def _known(root: Path) -> Iterator[tuple[str, bytes, bool]]:
    """Every marker: its path, its text, and whether that is the file as it lies there now."""
    for path in listed(root, "ls-files", "-z", "--cached", "--others", "--", _EVERYWHERE):
        file = root / path
        there = file.is_file()  # or only staged
        yield path, file.read_bytes() if there else _output(root, "show", f":{path}"), there
    # Without --full-history git leaves out the side of a merge that the merge threw away.
    for commit in git(root, "rev-list", "--all", "--full-history", "--", _EVERYWHERE).split():
        for line in listed(root, "ls-tree", "-r", "-z", "--full-tree", commit):
            head, path = line.split("\t", 1)
            if PurePosixPath(path).name == STARTED:
                yield path, _output(root, "cat-file", "blob", head.split()[2]), False


def spent(root: Path, own: str, seeds: Iterable[int]) -> str | None:
    """Why ``seeds`` are not fresh: a read with another marker than ``own`` was started with one of
    them, or its marker does not say with which it was, or git has only the last commits and cannot
    know. ``None``: git knows of no such read."""
    if git(root, "rev-parse", "--is-shallow-repository") == "true":
        return (
            "this clone has not the whole history, where a read with these seeds may be: "
            "run git fetch --unshallow"
        )
    for path, text, _ in _known(root):
        if path == own:
            continue
        try:
            read = Marker.model_validate_json(text)
        except ValidationError:
            return f"{path} does not say with which seeds a read was started"
        if both := sorted({*read.seeds, *read.new_agents} & set(seeds)):
            folder = PurePosixPath(path).parent
            return f"seed {', '.join(map(str, both))} was already read for a protocol in {folder}"
    return None


def not_the_same_read(root: Path, own: str, protocol: str, code: str) -> str | None:
    """Why ``protocol`` may not start after what the marker ``own`` of its folder says, now or
    earlier: that was another protocol, the read ended, a start is missing by now or another one
    stands first, the protocol says something else than at the first one, or more of the package
    ``code`` than ``REPAIRABLE`` has changed since. ``None``: it is the same read, or the first."""
    now, name = json.loads((root / protocol).read_bytes()), PurePosixPath(protocol).name
    try:
        found = [(Marker.model_validate_json(x), there) for p, x, there in _known(root) if p == own]
    except ValidationError:
        return f"{own} cannot be read: from which commit did a read start?"
    for marker, _ in found:
        if marker.protocol != name:
            return f"{own} belongs to {marker.protocol}, and {name} needs another folder"
        if marker.ended is not None:
            return f"{own} says that this read ended at {marker.ended}, and its result is gone"
    starts = [s for marker, there in found if there for s in marker.starts]
    if lost := [s for marker, _ in found for s in marker.starts if s not in starts]:
        return f"git knows of a start from {lost[0].commit[:12]} that is missing in {own}"
    if not starts:
        return None
    if firsts := {marker.starts[0] for marker, _ in found} - {starts[0]}:
        commit = firsts.pop().commit[:12]
        return f"git knows that the read was first started from {commit}, and {own} says otherwise"
    first = starts[0].commit
    since = f"a read was started from {first[:12]}, and since then"
    try:
        then = json.loads(_output(root, "show", f"{first}:{protocol}"))
    except (subprocess.CalledProcessError, ValueError):
        return f"a read was started from {first[:12]}, where git finds no {protocol}"
    said = [{k: json.dumps(v, sort_keys=True) for k, v in x.items()} for x in (then, now)]
    if other := [k for k in said[0] | said[1] if k != "code" and said[0].get(k) != said[1].get(k)]:
        return f"{since} the protocol was changed: {', '.join(sorted(other))}"
    between = ("diff-tree", "-r", "-z", "--no-renames", "--name-only", first, "HEAD", "--", code)
    may = {f"{code}/{name}" for name in REPAIRABLE}
    if other := [x for x in listed(root, *between) if x not in may]:
        return f"{since} more than the driver was changed: {', '.join(other)}"
    return None


class Refused(Exception):
    """Why nothing is started."""


@contextmanager
def alone(folder: Path) -> Iterator[None]:
    """No other run works with ``folder`` at the same time."""
    fd = os.open(folder, os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as err:
            raise Refused(f"another run is at work with {folder.name}") from err
        yield
    finally:
        os.close(fd)  # which gives the lock back


def write_whole(path: Path, data: bytes) -> None:
    """The whole file or none: half a result would close the only read for good."""
    tmp = path.with_name(f".{path.name}.tmp")
    try:
        with tmp.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def begin(
    file: Path, commit: str, protocol: str, *, seeds: Sequence[int], new_agents: Sequence[int]
) -> Marker:
    """Write a start from ``commit`` into the marker; those it holds stay as they are."""
    held = Marker.model_validate_json(file.read_bytes()).starts if file.exists() else ()
    marker = Marker(
        protocol=protocol,
        seeds=tuple(seeds),
        new_agents=tuple(new_agents),
        starts=(*held, Start(commit=commit, at=_now())),
        ended=None,
    )
    _keep(file, marker)
    return marker


def end(file: Path, marker: Marker) -> None:
    """Write into the marker that the read is over."""
    _keep(file, marker.model_copy(update={"ended": _now()}))


def _keep(file: Path, marker: Marker) -> None:
    write_whole(file, marker.model_dump_json(indent=2).encode() + b"\n")


def _now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
