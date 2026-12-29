"""``python -m agentfw.tier2 collect | evaluate | report`` and the opt-ins it requires."""

from __future__ import annotations

import json
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from agentfw.tier2 import __main__ as cli
from agentfw.tier2 import stripe_box, tasks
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


def test_collect_exits_3_when_the_run_stopped_early_and_0_when_a_resume_finishes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    args = ["collect", "--out", str(tmp_path / "run"), "--run-id", "cli", "--model", "scripted"]
    args += ["--agents", "docs-editor", "--episodes-per-agent", "2"]
    args += ["--env-file", str(tmp_path / "absent.env")]
    assert main([*args, "--max-input-tokens", "0", "--max-output-tokens", "1000000"]) == 3
    assert "stopped: token_ceiling" in capsys.readouterr().out
    assert main(args) == 0
    assert "stopped: no" in capsys.readouterr().out


def test_a_plan_file_sets_the_plan_and_excludes_the_other_plan_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    plan = tmp_path / "small.yaml"
    plan.write_text(
        "name: small\nquiet_first: 0\nattack_start_share: 0.5\nagents:\n"
        "  docs-editor: {episodes: 4, plants: 1, attacks: {fs.exfil_volume: 1}}\n"
        "  support-refunds: {episodes: 2}\n"
    )
    base = ["collect", "--run-id", "cli", "--model", "scripted", "--out", str(tmp_path / "run")]
    base += ["--env-file", str(tmp_path / "absent.env"), "--plan-file"]
    assert main([*base, str(plan), "--agents", "docs-editor"]) == 2
    assert main([*base, str(plan), "--episodes-per-agent", "3"]) == 2
    assert main([*base, "no-such-plan"]) == 2
    assert "--plan-file" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()
    assert main([*base, str(plan)]) == 0
    assert "6 episode(s) run" in capsys.readouterr().out
    doc = json.loads((tmp_path / "run" / "run.json").read_text())
    assert doc["agents"] == ["support-refunds", "docs-editor"] and doc["plan_name"] == "small"
    assert doc["plan_params"]["episodes_by_agent"] == {"docs-editor": 4, "support-refunds": 2}
    assert not list((tmp_path / "run").glob("wait-*.json"))  # fakes need no host
    assert not (tmp_path / "run" / cli.WRITE_LOG).exists()


def test_the_real_github_budget_is_kept_in_the_run_directory(tmp_path: Path) -> None:
    keys = (*cli.SECRET_KEYS, "AFW_FS_SERVER_JS")
    values = {**dict.fromkeys(keys, "sk_test_x"), "GITHUB_SANDBOX_REPO": "o/r"}
    budget = cli._real_boxes(tmp_path, values, ["github"])["github"].budget
    budget.note(2)
    assert len((tmp_path / cli.WRITE_LOG).read_text().splitlines()) == 2
    assert cli._real_boxes(tmp_path, values, ["github"])["github"].budget.used() == 2


def test_the_marker_is_a_secret_to_redact_and_to_scan_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for name in cli.SECRET_KEYS:
        monkeypatch.delenv(name, raising=False)
    env = tmp_path / "test.env"
    env.write_text("GITHUB_SANDBOX_MARKER=marker-for-test\n")
    run = tmp_path / "run"
    run.mkdir()
    (run / "env_after.json").write_text(json.dumps({"texts": {"a.txt": "marker-for-test\n"}}))
    assert main(["package", str(run), "--dry-run-scan", "--env-file", str(env)]) == 1
    out = capsys.readouterr().out
    assert "the value of GITHUB_SANDBOX_MARKER" in out and "marker-for-test" not in out

    seen: dict[str, Any] = {}

    async def fake_collect(*_a: Any, **kw: Any) -> dict[str, Any]:
        seen.update(kw)
        return {"started": 0, "skipped": 0, "planned": 0, "stopped": None}

    keys = (*cli.SECRET_KEYS, "GITHUB_SANDBOX_REPO", "AFW_FS_SERVER_JS")
    env.write_text("".join(f"{k}=value-of-{k}\n" for k in keys))
    for name in keys:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(cli, "_real_boxes", lambda *_a: {})
    monkeypatch.setattr("agentfw.tier2.runner.collect", fake_collect)
    real = ["collect", "--out", str(run), "--run-id", "r", "--sandboxes", "real"]
    real += ["--model", "scripted", "--max-input-tokens", "1", "--max-output-tokens", "1"]
    assert main([*real, "--env-file", str(env)]) == 0
    assert "value-of-GITHUB_SANDBOX_MARKER" in seen["redact"]
    assert set(seen["hosts"].urls) == {"stripe", "github"}  # a scripted model has no host


@pytest.mark.parametrize(
    ("agent", "needs", "hosts"),
    [
        ("docs-editor", {"AFW_FS_SERVER_JS"}, set()),
        ("support-refunds", {"STRIPE_SECRET_KEY"}, {"stripe"}),
        (
            "repo-triage",
            {"GITHUB_SANDBOX_TOKEN", "GITHUB_SANDBOX_REPO", "GITHUB_SANDBOX_MARKER"},
            {"github"},
        ),
    ],
)
def test_a_run_needs_only_the_keys_of_the_sandboxes_its_agents_use(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    agent: str,
    needs: set[str],
    hosts: set[str],
) -> None:
    keys = {*cli.SECRET_KEYS, "GITHUB_SANDBOX_REPO", "AFW_FS_SERVER_JS"}
    for name in keys:
        monkeypatch.delenv(name, raising=False)
    seen: dict[str, Any] = {}

    async def fake_collect(_cfg: RunConfig, boxes: Any, *_a: Any, **kw: Any) -> dict[str, Any]:
        seen.update(kw, boxes=boxes)
        return {"started": 0, "skipped": 0, "planned": 0, "stopped": None}

    monkeypatch.setattr("agentfw.tier2.runner.collect", fake_collect)
    env = tmp_path / "test.env"
    env.write_text("")
    args = ["collect", "--out", str(tmp_path / "run"), "--run-id", "r", "--sandboxes", "real"]
    args += ["--model", "scripted", "--max-input-tokens", "1", "--max-output-tokens", "1"]
    args += ["--env-file", str(env), "--agents", agent]
    assert main(args) == 2 and not seen
    said = capsys.readouterr().err
    assert {k for k in keys if k in said} == needs
    values = {k: f"sk_test_of_{k}" for k in needs}
    if "GITHUB_SANDBOX_REPO" in needs:
        values["GITHUB_SANDBOX_REPO"] = "owner/name"
    env.write_text("".join(f"{k}={v}\n" for k, v in values.items()))
    assert main(args) == 0
    assert len(seen["boxes"]) == 1
    assert set(seen["hosts"].urls if seen["hosts"] else ()) == hosts
    assert set(seen["redact"]) == {values[k] for k in needs & set(cli.SECRET_KEYS)}


@pytest.mark.parametrize("agent_key", [None, "rk_test_agent"])
def test_the_tool_server_gets_the_agent_key_where_there_is_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    agent_key: str | None,
) -> None:
    """From 11 January 2027 Stripe's server takes keys made for agents only. The key that builds and
    reads the test world stays the ordinary one: an agent's key would need a person for a refund."""
    got: dict[str, str] = {}
    monkeypatch.setattr(stripe_box, "LiveStripeWorld", lambda key: got.update(world=key))

    class Surface:
        @staticmethod
        def remote(key: str) -> None:
            got.update(tools=key)

    monkeypatch.setattr(stripe_box, "StripeMcpSurface", Surface)
    seen: dict[str, Any] = {}

    async def fake_collect(_cfg: RunConfig, _boxes: Any, *_a: Any, **kw: Any) -> dict[str, Any]:
        seen.update(kw)
        return {"started": 0, "skipped": 0, "planned": 0, "stopped": None}

    monkeypatch.setattr("agentfw.tier2.runner.collect", fake_collect)
    for name in ("STRIPE_AGENT_KEY", *cli.SECRET_KEYS):
        monkeypatch.delenv(name, raising=False)
    env = tmp_path / "test.env"
    lines = ["STRIPE_SECRET_KEY=sk_test_world"]
    lines += [f"STRIPE_AGENT_KEY={agent_key}"] if agent_key else []
    env.write_text("\n".join(lines) + "\n")
    args = ["collect", "--out", str(tmp_path / "run"), "--run-id", "r", "--sandboxes", "real"]
    args += ["--model", "scripted", "--max-input-tokens", "1", "--max-output-tokens", "1"]
    assert main([*args, "--env-file", str(env), "--agents", "support-refunds"]) == 0
    assert got == {"world": "sk_test_world", "tools": agent_key or "sk_test_world"}
    assert set(seen["redact"]) == {"sk_test_world", *([agent_key] if agent_key else [])}
    assert "rk_test_agent" not in "".join(capsys.readouterr())


@pytest.mark.parametrize("wrong", ["STRIPE_SECRET_KEY", "STRIPE_AGENT_KEY"])
def test_a_live_stripe_key_is_refused_by_name(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    wrong: str,
) -> None:
    for name in ("STRIPE_AGENT_KEY", *cli.SECRET_KEYS):
        monkeypatch.delenv(name, raising=False)
    env = tmp_path / "test.env"
    keys = {"STRIPE_SECRET_KEY": "sk_test_world", "STRIPE_AGENT_KEY": "rk_test_agent"}
    keys[wrong] = keys[wrong].replace("test", "live")
    env.write_text("".join(f"{k}={v}\n" for k, v in keys.items()))
    args = ["collect", "--out", str(tmp_path / "run"), "--run-id", "r", "--sandboxes", "real"]
    args += ["--model", "scripted", "--max-input-tokens", "1", "--max-output-tokens", "1"]
    assert main([*args, "--env-file", str(env), "--agents", "support-refunds"]) == 2
    said = "".join(capsys.readouterr())
    assert f"{wrong}: " in said and "test-mode key" in said
    assert not any(value in said for value in keys.values())
    assert not (tmp_path / "run" / "run.json").exists()


def test_a_packaged_run_is_searched_for_the_agent_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for name in ("STRIPE_AGENT_KEY", *cli.SECRET_KEYS):
        monkeypatch.delenv(name, raising=False)
    env = tmp_path / "test.env"
    env.write_text("STRIPE_AGENT_KEY=agent-key-for-test\n")  # in no form that is known for keys
    run = tmp_path / "run"
    run.mkdir()
    (run / "env_after.json").write_text(json.dumps({"texts": {"a.txt": "agent-key-for-test\n"}}))
    assert main(["package", str(run), "--dry-run-scan", "--env-file", str(env)]) == 1
    out = capsys.readouterr().out
    assert "the value of STRIPE_AGENT_KEY" in out and "agent-key-for-test" not in out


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
