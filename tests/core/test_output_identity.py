"""Engine output identity (Tier-2 plan, Task 3.2): speed-only engine edits leave every output
byte-identical.

Each test recomputes a fixture of ``tests/core/data/`` with ``scripts/make_identity_fixture.py``
and compares the bytes. The fixtures were written once, before any engine edit; they are never
regenerated after one. A dataset id other than the fixture's is a failure, not a skip.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import orjson
import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load_script() -> ModuleType:
    name = "_make_identity_fixture_script"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts/make_identity_fixture.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses resolve their module through sys.modules
    spec.loader.exec_module(mod)  # importing must not run the script
    return mod


fx = _load_script()


def _check(case: str) -> None:
    want_bytes = fx.fixture_path(case).read_bytes()
    want = orjson.loads(want_bytes)
    got = fx.compute_case(case)
    assert got.doc["dataset_id"] == want["dataset_id"], (
        f"{case}: dataset {got.doc['dataset_id']} is not the fixture's {want['dataset_id']}"
    )
    fx.check_coverage(case, got)
    assert sorted(got.doc["runs"]) == sorted(want["runs"])
    for run, w in want["runs"].items():
        assert got.doc["runs"][run] == w, f"{case}: replay {run} differs from the fixture"
    assert fx.dumps(got.doc) == want_bytes


#: The fake60 identity case's own input: the pre-Task-5.0b fake60, frozen (Task 5.0c). The
#: current ``tests/tier2/data/fake60`` may change; the identity input never does.
FROZEN_FAKE60 = ROOT / "tests" / "core" / "data" / "fake60-identity"
FROZEN_FAKE60_FILES = (
    "labels.jsonl",
    "manifest.json",
    "schemas.jsonl",
    "surface.jsonl",
    "traces.jsonl",
)


def test_fake60_identity_input_is_the_frozen_copy() -> None:
    from agentfw.bench.dataset import dataset_id

    assert fx.CASES["fake60"] == FROZEN_FAKE60
    assert FROZEN_FAKE60 != ROOT / "tests" / "tier2" / "data" / "fake60"
    names = sorted(p.name for p in FROZEN_FAKE60.iterdir() if p.suffix != ".md")
    assert names == sorted(FROZEN_FAKE60_FILES)
    assert (FROZEN_FAKE60 / "README.md").is_file()
    want = orjson.loads(fx.fixture_path("fake60").read_bytes())["dataset_id"]
    assert dataset_id(FROZEN_FAKE60) == want


def test_identity_fake60() -> None:
    _check("fake60")


@pytest.mark.slow
def test_identity_sw1_seed0() -> None:
    if not (fx.CASES["sw1-seed0"] / "manifest.json").exists():
        pytest.fail(f"traces/sw1-seed0 is absent; generate it first: {fx.SW1_GENERATE}")
    _check("sw1-seed0")


@pytest.mark.slow
def test_identity_pilot_002() -> None:
    if not (fx.CASES["pilot-002"] / "run.json").exists():
        pytest.skip(
            "runs/mcp-holdstream-002 is absent: a recorded live pilot run, not reproducible "
            "from the repository"
        )
    _check("pilot-002")
