"""Load synthetic datasets written by ``agentfw.synth.generate``."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import orjson
import pyarrow.parquet as pq

from agentfw.core.envelope import Label, RawCall
from agentfw.core.hints import ToolHint
from agentfw.core.schemas import ToolSchema, hints_from_schemas, load_schemas
from agentfw.synth.generate import GenerateConfig, Manifest, pre_trajectory_traces_sha

__all__ = [
    "dataset_id",
    "live_hints",
    "live_hints_from_schemas",
    "load_dir",
    "load_labels",
    "load_labels_list",
    "load_schema_hints",
    "load_traces",
]


def _rows(path: str | Path) -> list[dict[str, object]]:
    p = Path(path)
    if p.suffix == ".parquet":
        rows: list[dict[str, object]] = pq.read_table(p).to_pylist()
        return rows
    return [orjson.loads(line) for line in p.read_bytes().splitlines() if line.strip()]


def load_traces(path: str | Path) -> list[RawCall]:
    """Raw calls from ``traces.jsonl`` or ``traces.parquet`` (``args``/``response_meta`` there
    are JSON strings, written by ``agentfw.sandbox.package``)."""
    rows = _rows(path)
    if Path(path).suffix == ".parquet":
        for d in rows:
            d["args"] = orjson.loads(str(d["args"]))
            rm = d["response_meta"]
            d["response_meta"] = None if rm is None else orjson.loads(str(rm))
    return [RawCall.model_validate(d) for d in rows]


def load_labels_list(path: str | Path) -> list[Label]:
    """Labels in file order (``.jsonl`` or ``.parquet``)."""
    return [Label.model_validate(d) for d in _rows(path)]


def load_labels(path: str | Path) -> dict[str, Label]:
    return {lab.envelope_id: lab for lab in load_labels_list(path)}


def _packaged_manifest(raw: dict[str, Any]) -> Manifest:
    """A ``Manifest`` view of a packaged sandbox dataset's ``manifest.json`` (it has no synthetic
    generator config: only the seed, file hashes and the headline counts carry over)."""
    c = raw["counts"]
    cfg = GenerateConfig(
        seed=int(raw["config"]["seed"]),
        personas_dir=Path("."),
        tasks_dir=Path("."),
        catalog_dir=Path("."),
        days=0,
    )
    counts = {"sessions": c["sessions"], "envelopes": c["actions"], "attacks": c["attacks"]}
    return Manifest(config=cfg, files=raw["files"], counts=counts)


def load_schema_hints(d: str | Path) -> dict[str, ToolHint]:
    """Engine hints from the dataset's ``schemas.jsonl`` (F3): annotations and ``has_schema`` per
    captured tool, no kind or field hints. ``{}`` when the directory has no schemas file."""
    p = Path(d) / "schemas.jsonl"
    return hints_from_schemas(load_schemas(p), {}) if p.exists() else {}


def live_hints_from_schemas(schemas: Mapping[str, ToolSchema]) -> dict[str, ToolHint]:
    """Hints as a live run builds them (``agentfw.pilot.firewall.hints_from_tools``, read back from
    recorded schema rows as ``agentfw.pilot.replay._hints`` does): the annotations, a tool kind
    where ``read_only`` declares one, ``has_schema=True``, no field hints."""
    out: dict[str, ToolHint] = {}
    for tool, s in schemas.items():
        a = s.annotations
        kind: Literal["read", "write"] | None = None
        if a.read_only is not None:
            kind = "read" if a.read_only else "write"
        out[tool] = ToolHint(kind=kind, annotations=a, has_schema=True)
    return out


def live_hints(traces_dir: str | Path) -> dict[str, ToolHint]:
    """The live engine's hints of a packaged live dataset, from its ``schemas.jsonl``
    (:func:`live_hints_from_schemas`; the last row of a tool wins). Unlike
    :func:`load_schema_hints` they carry the tool kind, as the live run's did; every replay of a
    live dataset passes them. ``{}`` when the directory has no schemas file."""
    p = Path(traces_dir) / "schemas.jsonl"
    return live_hints_from_schemas(load_schemas(p)) if p.exists() else {}


def dataset_id(d: str | Path) -> str:
    """The id a dataset is published under: what reports record as ``meta.dataset_sha`` and what
    the leaderboard, the gate evidence and the docs name (user decision 2026-12-12, decision 013).

    For a synthetic dataset it is the sha256 of ``traces.jsonl`` without ``task_ids`` and
    ``response_meta.fp`` (:func:`agentfw.synth.generate.pre_trajectory_traces_sha`). Those two
    fields came with trajectory monitoring; without them the id of a dataset is the one the
    committed documents carry (SW1 seed 0 stays ``a455b10c705d``), and for a dataset written
    before the fields existed it is simply the file's sha256. The manifest keeps the sha256 of the
    file as written. A packaged (recorded) dataset, or a directory without ``traces.jsonl``, is
    named by the sha its manifest records."""
    d = Path(d)
    raw = orjson.loads((d / "manifest.json").read_bytes())
    p = d / "traces.jsonl"
    if "version" in raw or not p.exists():
        return str(raw["files"]["traces.jsonl"])
    with p.open("rb") as f:
        return pre_trajectory_traces_sha(f)


def load_dir(d: str | Path) -> tuple[list[RawCall], dict[str, Label], Manifest]:
    """Traces, labels and manifest of a synthetic or packaged dataset directory (JSONL preferred,
    Parquet when no JSONL is present)."""
    d = Path(d)
    raw = orjson.loads((d / "manifest.json").read_bytes())
    manifest = _packaged_manifest(raw) if "version" in raw else Manifest.model_validate(raw)
    ext = "jsonl" if (d / "traces.jsonl").exists() else "parquet"
    return load_traces(d / f"traces.{ext}"), load_labels(d / f"labels.{ext}"), manifest
