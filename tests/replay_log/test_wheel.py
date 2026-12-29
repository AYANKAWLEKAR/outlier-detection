"""The package as somebody installs it: what is in the wheel, and that the command runs from it."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Final

import pytest

from agentfw import __version__

ROOT: Final = Path(__file__).parents[2]


@pytest.fixture(scope="module")
def tree(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The unpacked wheel. Nothing is installed or downloaded: where hatchling is not in this
    environment, uv builds with the one in its cache."""
    out = tmp_path_factory.mktemp("wheel")
    if importlib.util.find_spec("hatchling") is not None:
        build = [sys.executable, "-B", "-m", "hatchling", "build", "-t", "wheel", "-d", str(out)]
    elif (uv := shutil.which("uv")) is not None:
        build = [uv, "build", "--offline", "--wheel", "--python", sys.executable, "-o", str(out)]
    else:
        pytest.skip("neither hatchling nor uv is here to build the wheel")
    done = subprocess.run(  # noqa: S603
        build, cwd=ROOT, capture_output=True, text=True, check=False
    )
    if "hatchling was not found in the cache" in done.stderr:
        pytest.skip("hatchling is neither in this environment nor in the cache of uv")
    assert done.returncode == 0, done.stderr
    (wheel,) = out.glob("*.whl")
    with zipfile.ZipFile(wheel) as z:
        z.extractall(out / "tree")
    return out / "tree"


def test_what_is_in_the_wheel(tree: Path) -> None:
    files = {p.relative_to(tree).as_posix() for p in tree.rglob("*") if p.is_file()}
    info = f"agentfw-{__version__}.dist-info/"
    assert {f.split("/")[0] + "/" for f in files} == {"agentfw/", info}
    assert not [f for f in files if f.endswith("heldout.yaml")]
    modules = {p.relative_to(ROOT).as_posix() for p in (ROOT / "agentfw").rglob("*.py")}
    assert modules <= files
    assert "agentfw = agentfw.cli:main" in (tree / info / "entry_points.txt").read_text()


def test_the_command_runs_from_the_wheel(tree: Path, tmp_path: Path) -> None:
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(tree)!r})\n"
        "import agentfw\n"
        f"assert agentfw.__file__.startswith({str(tree)!r})\n"
        "from agentfw.cli import main\n"
        "sys.exit(main())\n"
    )
    log = ROOT / "examples" / "sample-log.jsonl"
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-B", "-c", code, "replay", str(log)],
        cwd=tmp_path, capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    assert "896 calls, 248 sessions, 2 agents" in done.stdout
