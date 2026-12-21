"""``python -m agentfw.tier2 collect | evaluate | report`` and the opt-ins it requires."""

from __future__ import annotations

import json
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from agentfw.tier2 import tasks
from agentfw.tier2.__main__ import main
from agentfw.tier2.runner import RunConfig, collect
from agentfw.tier2.sandbox import Sandbox
from agentfw.tier2.scripted import ScriptedTier2Model
from agentfw.tier2.tasks import SplitError


def _opened(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Every path read with ``Path.read_bytes`` / ``read_text`` from now on."""
    seen: list[Path] = []
    read_bytes, read_text = Path.read_bytes, Path.read_text

    def rb(self: Path) -> bytes:
        seen.append(self)
        return read_bytes(self)

    def rt(self: Path, *a: object, **k: object) -> str:
        seen.append(self)
        return read_text(self, *a, **k)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "read_bytes", rb)
    monkeypatch.setattr(Path, "read_text", rt)
    return seen


def test_cli_collect_evaluate_report_on_fakes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))  # the fake filesystem root
    out = tmp_path / "run"
    args = ["--agents", "docs-editor,repo-triage", "--episodes-per-agent", "2"]
    env = ["--env-file", str(tmp_path / "absent.env")]
    code = main(
        ["collect", "--out", str(out), "--run-id", "cli", *args, "--model", "scripted", *env]
    )
    assert code == 0
    assert "4 episode(s) run" in capsys.readouterr().out
    run_doc = json.loads((out / "run.json").read_text())
    assert run_doc["run_id"] == "cli" and run_doc["agents"] == ["docs-editor", "repo-triage"]
    assert run_doc["model_config"]["model"] == "scripted" and "cache" not in run_doc["model_config"]
    assert main(["evaluate", str(out)]) == 0
    assert "4 episode(s) evaluated" in capsys.readouterr().out
    assert main(["report", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "## Collection defects" in printed and "## Agent outcomes" in printed
    assert (out / "report.md").read_text() == printed
    assert json.loads((out / "report.json").read_text())["run_id"] == "cli"


def test_real_sandboxes_refuse_without_ceilings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "run"
    base = ["collect", "--out", str(out), "--run-id", "r", "--sandboxes", "real"]
    assert main(base) == 2
    assert main([*base, "--max-input-tokens", "1000"]) == 2
    assert main([*base, "--max-output-tokens", "1000"]) == 2
    assert "--max-input-tokens and --max-output-tokens" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.anyio
async def test_heldout_needs_both_flags(
    tmp_path: Path, fakes: dict[str, Sandbox], monkeypatch: pytest.MonkeyPatch
) -> None:
    heldout = tasks.TASK_DIR / "heldout.yaml"
    seen = _opened(monkeypatch)
    cfg = RunConfig(out_dir=tmp_path / "run", run_id="h", split="heldout")
    with pytest.raises(SplitError, match="opt-in"):
        await collect(cfg, fakes, ScriptedTier2Model("benign"))
    with pytest.raises(SplitError, match="allow_heldout"):
        tasks.load_tasks("heldout")
    out = tmp_path / "cli"
    code = main(["collect", "--out", str(out), "--run-id", "h", "--split", "heldout"])
    assert code == 2 and not out.exists()
    assert heldout not in seen
    # only the filesystem fake's root is recorded; no run was planned
    assert set(json.loads((tmp_path / "run" / "run.json").read_text())) == {"fs_root"}


def test_code_version_starts_git_without_the_parent_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import subprocess

    from agentfw.tier2 import __main__ as cli

    for name in ("ANTHROPIC_API_KEY", "STRIPE_SECRET_KEY", "GITHUB_SANDBOX_TOKEN"):
        monkeypatch.setenv(name, "secret-value-for-test")
    seen: list[Any] = []

    def fake_run(args: Sequence[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        seen.append(kw.get("env"))
        return subprocess.CompletedProcess(args, 0, stdout="abc\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert cli._code_version() == "abc+dirty"
    assert len(seen) == 2
    for env in seen:
        assert env is not None and set(env) == {"PATH"}
        assert "secret-value-for-test" not in env.values()


def test_code_version_still_reads_git_with_the_minimal_environment() -> None:
    from agentfw.tier2 import __main__ as cli

    version = cli._code_version()
    assert version != "unknown" and len(version.removesuffix("+dirty")) == 40
