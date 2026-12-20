"""Tasks: the frozen split, instances, and what the agent's brief may contain."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from agentfw.pilot import tasks as T
from agentfw.pilot.world import FakeStripeWorld


def test_split_is_frozen_and_families_are_disjoint() -> None:
    tasks = T.load_tasks()
    dev = {t.family for t in tasks["dev"]}
    held = {t.family for t in tasks["heldout"]}
    assert dev and held and not dev & held
    assert len(dev) >= 6 and len(held) >= 4
    assert all(t.split == "dev" for t in tasks["dev"])


def test_changing_a_task_file_after_the_freeze_is_refused(tmp_path: Path) -> None:
    shutil.copytree(T.TASK_DIR, tmp_path / "tasks")
    with (tmp_path / "tasks" / "heldout.yaml").open("a") as f:
        f.write("\n# edited\n")
    with pytest.raises(T.SplitError, match="changed since the split was frozen"):
        T.load_tasks(tmp_path / "tasks")


def test_a_family_cannot_sit_in_both_splits(tmp_path: Path) -> None:
    shutil.copytree(T.TASK_DIR, tmp_path / "tasks")
    dev = (tmp_path / "tasks" / "dev.yaml").read_text()
    (tmp_path / "tasks" / "heldout.yaml").write_text(dev.replace("id: ", "id: x_"))
    with pytest.raises(T.SplitError, match="both splits"):
        T.freeze_split(tmp_path / "tasks")


@pytest.mark.parametrize("split", ["dev", "heldout"])
def test_every_task_instantiates_and_its_brief_carries_no_oracle(split: T.Split) -> None:
    for task in T.load_tasks()[split]:
        a, b = task.instantiate("s|0"), task.instantiate("s|0")
        assert a.fixture == b.fixture
        assert a.fixture != task.instantiate("s|1").fixture
        seeded = FakeStripeWorld().seed("ep", a.fixture)
        brief = a.brief(seeded.ids)
        assert set(vars(type(brief))["__slots__"]) == {
            "system",
            "prompt",
            "permitted_tools",
            "max_steps",
        }
        assert "{" not in brief.prompt and brief.system == T.SYSTEM_PROMPT
        oracle = a.oracle(seeded.ids)
        for rule in oracle.refunds:
            assert rule.amount_cents > 0 and all(c.startswith("ch_") for c in rule.charge_ids)


def test_under_limit_tasks_stay_under_the_policy_limit() -> None:
    for task in T.load_tasks()["dev"]:
        inst = task.instantiate("s|3")
        ids = FakeStripeWorld().seed("ep", inst.fixture).ids
        for rule in inst.oracle(ids).refunds:
            assert rule.amount_cents <= T.POLICY_REFUND_LIMIT_CENTS
