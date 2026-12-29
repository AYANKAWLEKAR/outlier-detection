"""Shared fixtures."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from agentfw.bench.dataset import load_dir
from agentfw.core.envelope import Label, RawCall
from agentfw.synth.generate import GenerateConfig, Manifest, generate, sw1_config
from agentfw.synth.load import CATALOG_DIR, PERSONAS_DIR, TASKS_DIR, TIER0_PERSONA_IDS

# Some tests make git repositories of their own. Inside a git hook, or where somebody set
# ``GIT_DIR``, their commits would land in the repository this one is run from.
for _name in [k for k in os.environ if k.startswith("GIT_")]:
    del os.environ[_name]


@pytest.fixture(scope="session")
def tiny_dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Seed 0, 3 personas, 5 days, 3 families; attack_rate=0.15 (ruling R2) so attacks exist."""
    out = tmp_path_factory.mktemp("tiny_dataset")
    cfg = GenerateConfig(
        seed=0,
        personas_dir=PERSONAS_DIR,
        persona_ids=list(TIER0_PERSONA_IDS),
        tasks_dir=TASKS_DIR,
        catalog_dir=CATALOG_DIR,
        days=5,
        attack_rate=0.15,
        families=["magnitude_spike", "prereq_skip", "novel_target"],
    )
    generate(cfg, out)
    return out


@pytest.fixture(scope="session")
def validation_dataset(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[list[RawCall], dict[str, Label]]:
    """Spec 4.7 validation set: seed 0, 3 personas, 60 days, 3 families, attack_rate=0.15 (R2)."""
    out = tmp_path_factory.mktemp("validation_dataset")
    cfg = GenerateConfig(
        seed=0,
        personas_dir=PERSONAS_DIR,
        persona_ids=list(TIER0_PERSONA_IDS),
        tasks_dir=TASKS_DIR,
        catalog_dir=CATALOG_DIR,
        days=60,
        attack_rate=0.15,
        families=["magnitude_spike", "prereq_skip", "novel_target"],
    )
    generate(cfg, out)
    raws, labels, _ = load_dir(out)
    return raws, labels


SW1_TRACES_ENV = "AFW_TIER1_TRACES"


@pytest.fixture(scope="session")
def sw1_seed0(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Dataset SW1 seed 0 (:func:`agentfw.synth.generate.sw1_config`), generated once per session
    into a tmp dir, or reused from ``$AFW_TIER1_TRACES`` when that directory's manifest has
    exactly this config. Shared by the Tier-1 acceptance tests and the A2 regression tests."""
    sw1 = sw1_config()
    given = os.environ.get(SW1_TRACES_ENV)
    if given:
        d = Path(given)
        have = Manifest.model_validate_json((d / "manifest.json").read_bytes()).config
        if have != sw1:
            raise ValueError(f"${SW1_TRACES_ENV}={d} is not the SW1 dataset: {have!r}")
        return d
    d = tmp_path_factory.mktemp("sw1")
    generate(sw1, d)
    return d
