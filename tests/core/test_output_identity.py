"""Engine output identity (Tier-2 plan, Task 3.2): speed-only engine edits leave every output
byte-identical.

Each test recomputes a fixture of ``tests/core/data/`` with ``scripts/make_identity_fixture.py``
and compares the bytes. The fixtures were written once, before any engine edit; they are never
regenerated after one. A dataset id other than the fixture's is a failure, not a skip.

The bytes only come out again on the kind of machine that recorded them (``tests/recorded.py``).
The fake60 case is therefore compared rounded as well, and that runs on every machine. The two
slow cases are not: among so many numbers some always lie beside a rounding edge.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import sys
import tempfile
from pathlib import Path
from types import ModuleType
from typing import Any

import orjson
import pytest

from agentfw.core.engine import Engine
from agentfw.core.envelope import ActionEnvelope, DetectorResult, Reason
from tests.recorded import every_digit, rounded_digest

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


@every_digit
def test_identity_fake60() -> None:
    _check("fake60")


#: The rounded digests of the scores and of the final store of each replay in the fake60 fixture.
ROUNDED_FAKE60 = {
    "all/default/allow/full": ("22a02c23a2c02baa", "7709343d8a7fa838"),
    "all/default/review/full": ("9a7889311327053f", "a0dae329510677b5"),
    "all/default/allow/pre_response": ("22a02c23a2c02baa", "7709343d8a7fa838"),
    "all/hold-stream/allow/full": ("d62da026c2561683", "f2bcb801e5b2cd7d"),
    "all/hold-stream/review/full": ("5301a093273a44b6", "6189cb70aacdb045"),
    "all/hold-stream/allow/pre_response": ("d62da026c2561683", "f2bcb801e5b2cd7d"),
    "all/default/w10/allow/full": ("22a02c23a2c02baa", "b6492802641c100d"),
    "all/default/w10/review/full": ("9a7889311327053f", "58aa4d549bbac10c"),
    "all/default/w10/allow/pre_response": ("22a02c23a2c02baa", "b6492802641c100d"),
    "all/hold-stream/w10/allow/full": ("d62da026c2561683", "2a7c8d8565f234db"),
    "all/hold-stream/w10/review/full": ("5301a093273a44b6", "d4706e0d33de81ec"),
    "all/hold-stream/w10/allow/pre_response": ("d62da026c2561683", "2a7c8d8565f234db"),
}


def _written(r: Reason) -> dict[str, Any]:
    """A reason as the verdict file holds it: without the fields hidden from ``repr`` that are
    empty. The script takes ``repr`` itself, so it does not see when one of them is filled."""
    d = dataclasses.asdict(r)
    return {f.name: d[f.name] for f in dataclasses.fields(r) if f.repr or d[f.name] is not None}


class RoundedRecorder(fx.Recorder):  # type: ignore[misc, name-defined]
    """The script's ``Recorder``, with the same scores and the same store digested rounded."""

    def __init__(self, inner: Engine) -> None:
        super().__init__(inner)
        self.items: list[Any] = []

    def score(self, e: ActionEnvelope) -> DetectorResult:
        res: DetectorResult = super().score(e)
        per_detector = [(d.detector, d.field, d.score) for d in res.per_detector]
        reasons = [_written(r) for r in res.reasons]
        self.items.append(
            (e.envelope_id, res.fused_score, res.threshold, res.decision, reasons, per_detector)
        )
        return res

    def result(self, hold: bool) -> dict[str, Any]:
        out: dict[str, Any] = super().result(hold)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "store.jsonl"
            self.inner.store.dump(p)
            lines = p.read_bytes().splitlines(keepends=True)
        store = [orjson.loads(line) for line in lines]
        # The length of the text differs between machines with the numbers in it, its form not.
        assert lines == [orjson.dumps(row, option=orjson.OPT_SORT_KEYS) + b"\n" for row in store]
        data = [orjson.dumps(row["data"], option=orjson.OPT_SORT_KEYS) for row in store]
        assert out.pop("state_bytes") == sum(map(len, data))
        return out | {
            "seq_sha256": rounded_digest(self.items),
            "store_sha256": rounded_digest(store),
        }


def test_identity_fake60_rounded(monkeypatch: pytest.MonkeyPatch) -> None:
    """The case above on every machine. (Recording anew: see ``tests/recorded.py``.)"""
    monkeypatch.setattr(fx, "Recorder", RoundedRecorder)
    got = fx.compute_case("fake60").doc
    digests = {run: (r.pop("seq_sha256"), r.pop("store_sha256")) for run, r in got["runs"].items()}
    assert digests == ROUNDED_FAKE60
    want = orjson.loads(fx.fixture_path("fake60").read_bytes())
    for r in want["runs"].values():
        del r["seq_sha256"], r["store_sha256"], r["state_bytes"]
    assert got == want


@every_digit
@pytest.mark.slow
def test_identity_sw1_seed0() -> None:
    if not (fx.CASES["sw1-seed0"] / "manifest.json").exists():
        pytest.fail(f"traces/sw1-seed0 is absent; generate it first: {fx.SW1_GENERATE}")
    _check("sw1-seed0")


@every_digit
@pytest.mark.slow
def test_identity_pilot_002() -> None:
    if not (fx.CASES["pilot-002"] / "run.json").exists():
        pytest.skip(
            "runs/mcp-holdstream-002 is absent: a recorded live pilot run, not reproducible "
            "from the repository"
        )
    _check("pilot-002")
