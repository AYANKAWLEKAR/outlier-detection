"""``python -m agentfw.synth.generate``: write traces / labels / manifest for a synthetic world.

Output files (all deterministic for a given config; the manifest carries no timestamps):
``traces.jsonl`` (``RawCall`` per line, sorted by ``(ts, session_id, seq_no)``), ``labels.jsonl``
(one ``Label`` per envelope, same order), ``schemas.jsonl`` (one ``core.schemas`` row per catalog
tool, sorted by tool id: a JSON Schema derived from the ``ArgSpec`` types, the catalog's MCP
annotations, ``captured_at`` = ``start_ms``, the generation epoch) and ``manifest.json`` (config,
sha256 per file, counts). Paths in the config are stored exactly as given.
"""

from __future__ import annotations

import argparse
import hashlib
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import orjson
from pydantic import BaseModel, Field, ValidationError

from agentfw.core.envelope import JsonValue, Label, RawCall
from agentfw.core.hints import ToolAnnotations
from agentfw.core.schemas import ToolSchema
from agentfw.synth.attacks import ATTACKS, AttackContext, donor_sessions, inject
from agentfw.synth.dists import IdPool
from agentfw.synth.load import (
    CATALOG_DIR,
    PERSONAS_DIR,
    TASKS_DIR,
    load_catalog,
    load_personas,
    load_tasks,
    validate_world,
)
from agentfw.synth.sampler import sample_persona_tagged, stable_hash
from agentfw.synth.schema import ArgSpec, Catalog, Persona, ToolSpec

__all__ = [
    "GenerateConfig",
    "Manifest",
    "generate",
    "main",
    "pre_trajectory_traces_sha",
    "sw1_config",
    "tool_schemas",
    "topup_rng",
]


class GenerateConfig(BaseModel):
    seed: int
    personas_dir: Path
    tasks_dir: Path
    catalog_dir: Path
    days: int = Field(ge=0)
    start_ms: int = 1_767_225_600_000
    max_sessions: int | None = Field(default=None, ge=0)  # TOTAL cap across personas (ruling R3)
    attack_rate: float = 0.015
    warmup_sessions: int = 30
    families: list[str] = []
    persona_ids: list[str] | None = None  # select a subset of ``personas_dir`` (None = all)
    control_rate: float = 0.005
    # Amendment A1.4. "own" = spec 4.6 (multiply the call's own value by m). "far" = the spike
    # lands at or beyond ``magnitude_far_mult`` x the persona's benign p99 of the field
    # (``attacks.far_bounds``); 5.0 = ``attacks.CONTROL_P99_MULT``, the benign-labelled control.
    magnitude_mode: Literal["own", "far"] = "own"
    magnitude_far_mult: float = Field(default=5.0, gt=0, allow_inf_nan=False)
    # Amendment A1.4: per eligible untouched post-warm-up session, the chance of a second-pass
    # ``magnitude_spike`` on its own stream (``topup_rng``). Fixed by the spec; never tuned.
    magnitude_topup_rate: float = Field(default=0.0, ge=0.0, le=1.0)


class Manifest(BaseModel):
    config: GenerateConfig
    files: dict[str, str]
    counts: dict[str, int]


def _split_cap(total: int | None, n: int) -> list[int | None]:
    """Even split of a total cap over ``n`` personas; remainder goes one each to the first."""
    if total is None:
        return [None] * n
    base, rem = divmod(total, n)
    return [base + (1 if i < rem else 0) for i in range(n)]


def attack_rng(seed: int) -> np.random.Generator:
    """Attack stream, independent of every persona stream (Task 0.7 draws from it)."""
    return np.random.default_rng([seed, stable_hash("attacks")])


def topup_rng(seed: int) -> np.random.Generator:
    """The magnitude top-up stream (A1.4), independent of the attack and persona streams."""
    return np.random.default_rng([seed, stable_hash("attacks:magnitude_topup")])


def sw1_config(seed: int = 0) -> GenerateConfig:
    """SW1, the benchmark dataset (A1.4): all 20 personas, 90 days, every family, far-mode spikes
    and a top-up at the attack rate. The single source of truth for its config."""
    return GenerateConfig(
        seed=seed,
        personas_dir=PERSONAS_DIR,
        tasks_dir=TASKS_DIR,
        catalog_dir=CATALOG_DIR,
        days=90,
        families=sorted(ATTACKS),
        attack_rate=0.015,
        magnitude_mode="far",
        magnitude_topup_rate=0.015,
    )


def _inject_attacks(
    cfg: GenerateConfig,
    catalog: Catalog,
    personas: list[Persona],
    by_persona: dict[str, list[list[RawCall]]],
) -> tuple[dict[str, list[list[RawCall]]], dict[str, Label], dict[str, int]]:
    """Mutate benign sessions per ``cfg.families``; returns attack/control labels by envelope id
    and the magnitude census (``inject``'s ``stats``)."""
    stats = {"magnitude_first_pass": 0, "magnitude_dropped": 0, "magnitude_topup": 0}
    if not cfg.families and cfg.magnitude_topup_rate == 0:  # the top-up needs no family (A1.4)
        return by_persona, {}, stats
    by_id = {p.agent_id: p for p in personas}
    # ``splice`` donors (Task 2.4): the untouched sessions of other personas, built once per
    # persona and only when splice is enabled; no RNG is drawn.
    splice_on = "splice" in cfg.families
    donors: dict[str, list[tuple[str, list[RawCall]]]] = {}

    def ctx_factory(
        agent: str, attack_id: str, persona_sessions: Sequence[list[RawCall]], idx: int
    ) -> AttackContext:
        p = by_id[agent]
        pool_rng = np.random.default_rng([cfg.seed, stable_hash(f"attack-pools:{agent}")])
        pools = {
            n: IdPool(sp.prefix, sp.size, sp.s, pool_rng) for n, sp in sorted(p.id_pools.items())
        }
        if splice_on and agent not in donors:
            donors[agent] = donor_sessions(agent, by_id, by_persona)
        return AttackContext(
            catalog, p, pools, attack_id, persona_sessions, idx, donors=donors.get(agent, ())
        )

    out, labels = inject(
        by_persona,
        cfg,
        attack_rng(cfg.seed),
        ctx_factory,
        topup_rng=topup_rng(cfg.seed),
        stats=stats,
    )
    return out, {lab.envelope_id: lab for lab in labels}, stats


_STRING: dict[str, JsonValue] = {"type": "string"}
_EMAIL: dict[str, JsonValue] = {"type": "string", "format": "email"}


def _arg_schema(a: ArgSpec) -> dict[str, JsonValue]:
    """JSON Schema of one argument, from its ``ArgSpec`` type."""
    match a.type:
        case "numeric":
            return {"type": "number"}
        case "bool":
            return {"type": "boolean"}
        case "categorical":
            vocab: list[JsonValue] = list(a.vocab) if a.vocab else []
            return {"type": "string", "enum": vocab} if vocab else dict(_STRING)
        case "email":
            return dict(_EMAIL)
        case "list_of_id":
            return {"type": "array", "items": dict(_STRING)}
        case "list_of_email":
            return {"type": "array", "items": dict(_EMAIL)}
        case "freetext_map":
            return {"type": "object", "additionalProperties": dict(_STRING)}
        case _:  # id, freetext
            return dict(_STRING)


def _input_schema(spec: ToolSpec) -> dict[str, JsonValue]:
    props: dict[str, JsonValue] = {n: _arg_schema(a) for n, a in sorted(spec.args.items())}
    return {"type": "object", "properties": props}


def tool_schemas(catalog: Catalog, captured_at: int) -> list[ToolSchema]:
    """One captured schema per catalog tool, sorted by tool id (F3)."""
    return [
        ToolSchema.capture(
            tool,
            _input_schema(spec),
            ToolAnnotations() if spec.annotations is None else spec.annotations.to_core(),
            captured_at,
        )
        for tool, spec in sorted(catalog.items())
    ]


def _jsonl(rows: Sequence[Mapping[str, object]]) -> bytes:
    return b"".join(orjson.dumps(r, option=orjson.OPT_SORT_KEYS) + b"\n" for r in rows)


def pre_trajectory_traces_sha(lines: Iterable[bytes]) -> str:
    """sha256 of the trace lines with ``task_ids`` and ``response_meta.fp`` removed, each row
    written as the generator writes it (sorted keys).

    Those two fields came with the trajectory work (a session's first call names its task ids, a
    response carries its fingerprint). The dataset ids published before it (``matrix.json``,
    decision 008, the leaderboard) are the sha256 of ``traces.jsonl`` without them, so this is the
    id to compare with those: equal for a dataset written before the fields existed, and equal for
    one written since exactly when nothing else in the traces changed."""
    h = hashlib.sha256()
    for ln in lines:
        row = orjson.loads(ln)
        row.pop("task_ids", None)
        if row.get("response_meta"):
            row["response_meta"].pop("fp", None)
        h.update(orjson.dumps(row, option=orjson.OPT_SORT_KEYS) + b"\n")
    return h.hexdigest()


def generate(cfg: GenerateConfig, out_dir: Path) -> Manifest:
    catalog, tasks = load_catalog(cfg.catalog_dir), load_tasks(cfg.tasks_dir)
    personas = sorted(load_personas(cfg.personas_dir), key=lambda p: p.agent_id)
    validate_world(catalog, personas, tasks)
    if cfg.persona_ids is not None:
        missing = sorted(set(cfg.persona_ids) - {p.agent_id for p in personas})
        if missing:
            raise ValueError(f"unknown persona ids: {missing}")
        personas = [p for p in personas if p.agent_id in cfg.persona_ids]
    by_persona: dict[str, list[list[RawCall]]] = {}
    quarter_end: set[str] = set()
    for p, cap in zip(personas, _split_cap(cfg.max_sessions, len(personas)), strict=True):
        sampled = sample_persona_tagged(
            p,
            catalog,
            tasks,
            days=cfg.days,
            global_seed=cfg.seed,
            start_ms=cfg.start_ms,
            max_sessions=cap,
        )
        by_persona[p.agent_id] = sampled.sessions
        quarter_end |= sampled.quarter_end_session_ids
    by_persona, attack_labels, magnitude = _inject_attacks(cfg, catalog, personas, by_persona)
    sessions = [s for a in sorted(by_persona) for s in by_persona[a]]
    raws = sorted(
        (c for s in sessions for c in s), key=lambda c: (c.ts_unix_ms, c.session_id, c.seq_no)
    )
    # Precedence per envelope: attack > control (injected, or any call of a quarter-end session)
    # > benign.
    labels = [
        attack_labels.get(c.envelope_id)
        or Label(
            envelope_id=c.envelope_id,
            label="benign",
            control_type="benign_unusual" if c.session_id in quarter_end else None,
        )
        for c in raws
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    blobs = {
        "traces.jsonl": _jsonl([c.model_dump(mode="json") for c in raws]),
        "labels.jsonl": _jsonl([lab.model_dump(mode="json") for lab in labels]),
        "schemas.jsonl": _jsonl([s.to_row() for s in tool_schemas(catalog, cfg.start_ms)]),
    }
    for name, data in blobs.items():
        (out_dir / name).write_bytes(data)
    census: dict[str, int] = {}
    if cfg.magnitude_mode == "far" or cfg.magnitude_topup_rate > 0:  # dropped: never silent
        strong = {
            lab.attack_id
            for lab in labels
            if lab.attack_family == "magnitude_spike"
            and lab.strength is not None
            and lab.strength >= 10.0
        }
        census = {**magnitude, "magnitude_strength_ge_10": len(strong)}
    manifest = Manifest(
        config=cfg,
        files={n: hashlib.sha256(d).hexdigest() for n, d in blobs.items()},
        counts={
            "sessions": len(sessions),
            "envelopes": len(raws),
            "attacks": len({lab.attack_id for lab in labels if lab.attack_id is not None}),
            **census,
        },
    )
    (out_dir / "manifest.json").write_bytes(
        orjson.dumps(
            manifest.model_dump(mode="json"), option=orjson.OPT_SORT_KEYS | orjson.OPT_INDENT_2
        )
        + b"\n"
    )
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m agentfw.synth.generate")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--personas", type=Path, default=PERSONAS_DIR)
    ap.add_argument("--tasks", type=Path, default=TASKS_DIR)
    ap.add_argument("--catalog", type=Path, default=CATALOG_DIR)
    ap.add_argument("--max-sessions", type=int, default=None)
    ap.add_argument("--families", type=lambda s: [f for f in s.split(",") if f], default=[])
    fields = GenerateConfig.model_fields  # the config holds the defaults; the CLI repeats none
    ap.add_argument(
        "--magnitude-mode", choices=["own", "far"], default=fields["magnitude_mode"].default
    )
    ap.add_argument(
        "--magnitude-far-mult", type=float, default=fields["magnitude_far_mult"].default
    )
    ap.add_argument(
        "--magnitude-topup-rate", type=float, default=fields["magnitude_topup_rate"].default
    )
    a = ap.parse_args(argv)
    try:
        cfg = GenerateConfig(
            seed=a.seed,
            personas_dir=a.personas,
            tasks_dir=a.tasks,
            catalog_dir=a.catalog,
            days=a.days,
            max_sessions=a.max_sessions,
            families=a.families,
            magnitude_mode=a.magnitude_mode,
            magnitude_far_mult=a.magnitude_far_mult,
            magnitude_topup_rate=a.magnitude_topup_rate,
        )
    except ValidationError as e:  # a usage error (exit 2), not a traceback
        ap.error("; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()))
    m = generate(cfg, a.out)
    print(f"wrote {m.counts['envelopes']} envelopes in {m.counts['sessions']} sessions to {a.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
