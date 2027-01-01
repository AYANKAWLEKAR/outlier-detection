"""``python -m agentfw.tier2 <command>``.

    probe fs|github [--write]          read a server's tool list (and rewrite its pin)
    init-github                        marker file and baseline tag in the sandbox repository
    collect --out DIR --run-id ID [--agents a,b] [--episodes-per-agent N | --plan-file NAME|PATH]
        [--sandboxes fake|real] [--model anthropic|scripted]
        [--max-input-tokens N --max-output-tokens N] [--cache]
        [--split dev|heldout --i-understand-heldout] [--env-file .env]
    evaluate DIR [--i-understand-heldout]  findings and labels of a collected run
    report DIR                         the collection report (report.json, report.md)
    package RUN_DIR... --out DIR [--order recorded|attacks-early] [--no-retime]
        [--sessions-per-day N] [--dry-run-scan] [--env-file .env]
                                       evaluated runs into the bench dataset format
    validate DIR [--min-agents N --min-sessions N --min-actions N --min-attacks N]
        [--env-file .env]              check a packaged dataset (Tier-2 minimums by default)
    check-live RUN_DIR [--env-file .env]
                                       replay a run's whole live call stream and compare
                                       with its live engine

``package`` and ``check-live`` read ``GITHUB_SANDBOX_REPO`` too, only to refuse a run in which the
repository's real name appears; it is never printed there.

``collect`` exits 0 when every planned episode is recorded and 3 when the run stopped before that
(``stopped: <reason>`` is printed and a ``stop-*.json`` written: ``cleanup_failed``,
``seed_timeout``, ``consecutive_defects``, ``rate_limit``, ``token_ceiling`` or
``hosts_unreachable``); running the same command again resumes it. 2 is a usage or settings error.

``--plan-file`` names a plan of counts (``s3``, ``s3-smoke``: ``agentfw/tier2/plans``) or a path to
one. With real sandboxes ``collect`` needs the keys of those its agents use, and no others. Before
each episode it waits up to an hour for the hosts that one needs. The times of GitHub writes are
kept in the run directory (``github_writes.log``) for the hourly budget.

Secrets (``ANTHROPIC_API_KEY``, ``STRIPE_SECRET_KEY``, ``STRIPE_AGENT_KEY``,
``GITHUB_SANDBOX_TOKEN``, ``GITHUB_SANDBOX_MARKER``) are read from the environment or the env file,
never printed, and scrubbed from everything a run writes. ``STRIPE_AGENT_KEY`` may be left out: it
is the key the agents' Stripe tools use in place of ``STRIPE_SECRET_KEY``, which goes on building
and reading the test world.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import anyio
import yaml
from pydantic import SecretStr

from agentfw.tier2 import probe
from agentfw.tier2.gh_rest import GitHubRest, WriteBudget
from agentfw.tier2.gh_surface import RepoIdentity
from agentfw.tier2.gh_world import RestBackend, init_repo
from agentfw.tier2.pins import Pin, load_pin, pin_path
from agentfw.tier2.sandbox import UnsafeSandboxError

ENV_KEYS = (
    "GITHUB_SANDBOX_TOKEN",
    "GITHUB_SANDBOX_REPO",
    "GITHUB_SANDBOX_MARKER",
    "AFW_FS_SERVER_JS",
    "STRIPE_SECRET_KEY",
    "STRIPE_AGENT_KEY",
    "ANTHROPIC_API_KEY",
)
SECRET_KEYS = (
    "ANTHROPIC_API_KEY",
    "STRIPE_SECRET_KEY",
    "STRIPE_AGENT_KEY",
    "GITHUB_SANDBOX_TOKEN",
    "GITHUB_SANDBOX_MARKER",
)
"""Scrubbed from what a run writes and scanned for. The marker opens nothing, but it keys
``repo_digest``: with it the repository's real name can be guessed back."""
BOX_KEYS: Mapping[str, tuple[str, ...]] = {
    "stripe": ("STRIPE_SECRET_KEY",),
    "github": ("GITHUB_SANDBOX_TOKEN", "GITHUB_SANDBOX_REPO", "GITHUB_SANDBOX_MARKER"),
    "fs": ("AFW_FS_SERVER_JS",),
}
"""What each real sandbox needs from the environment or the env file."""
WRITE_LOG = "github_writes.log"
"""In the run directory: the wall-clock time of each GitHub write, one per line."""
DEFAULT_EPISODES = 12
STOPPED_EARLY = 3
"""Exit code of a ``collect`` that ended before the plan did (see the module doc)."""


def load_dotenv_values(path: Path = Path(".env")) -> dict[str, str]:
    """Only the names in ``ENV_KEYS`` from a dotenv file; values are never printed."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for line in path.read_text().splitlines():
        key, sep, value = line.partition("=")
        key = key.strip()
        if sep and key in ENV_KEYS:
            values[key] = value.strip().strip("'\"")
    return values


def _setting(name: str) -> str | None:
    return os.environ.get(name) or load_dotenv_values().get(name)


def _probe(server: str, write: bool) -> int:
    pin: Pin
    if server == "github":
        token = _setting("GITHUB_SANDBOX_TOKEN")
        if not token:
            print("GITHUB_SANDBOX_TOKEN is not set (environment or .env)", file=sys.stderr)
            return 2
        names = [n for n, t in load_pin("github").tools.items() if t.offered or n == "get_me"]
        pin = anyio.run(probe.probe_github, probe.GITHUB_URL, SecretStr(token), names)
    else:
        js = _setting("AFW_FS_SERVER_JS")
        if not js:
            print("AFW_FS_SERVER_JS is not set (environment or .env)", file=sys.stderr)
            return 2
        with tempfile.TemporaryDirectory(prefix="afw-probe-") as root:
            pin = anyio.run(probe.probe_fs, "node", Path(js), Path(root))
    print(f"{pin.server} {pin.version}: {len(pin.tools)} tools served")
    if write:
        probe.write_pin(pin, pin_path("github" if server == "github" else "fs"))
        print("pin written")
    return 0


def _init_github() -> int:
    wanted = ("GITHUB_SANDBOX_TOKEN", "GITHUB_SANDBOX_REPO", "GITHUB_SANDBOX_MARKER")
    values = {k: _setting(k) for k in wanted}
    missing = [k for k, v in values.items() if not v]
    if missing:
        print(f"not set (environment or .env): {', '.join(missing)}", file=sys.stderr)
        return 2
    token, repo, marker = (values[k] or "" for k in wanted)
    rest = GitHubRest(repo, SecretStr(token), budget=WriteBudget())
    try:
        init_repo(RestBackend(rest), marker)
    except (UnsafeSandboxError, ValueError) as e:
        print(f"init-github: {e}", file=sys.stderr)
        return 1
    print(f"{repo}: marker file and baseline tag are in place")
    return 0


def _code_version() -> str:
    here = Path(__file__).parent
    # Child processes never get the parent environment, which may hold the loaded secrets.
    env = {"PATH": os.environ.get("PATH", "")}
    try:
        sha = subprocess.run(  # noqa: S603
            ["git", "rev-parse", "HEAD"],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
            cwd=here,
            env=env,
        ).stdout.strip()
        dirty = subprocess.run(  # noqa: S603
            ["git", "status", "--porcelain", "--", "agentfw"],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
            cwd=here.parents[1],
            env=env,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return sha + ("+dirty" if dirty else "")


def _settings(env_file: Path, names: Sequence[str]) -> dict[str, str]:
    """``names`` from the environment, else from ``env_file``; missing names are left out."""
    from_file = load_dotenv_values(env_file)
    out: dict[str, str] = {}
    for name in names:
        value = os.environ.get(name) or from_file.get(name)
        if value:
            out[name] = value
    return out


def _real_boxes(out: Path, values: Mapping[str, str], names: Iterable[str]) -> dict[str, Any]:
    """The real sandboxes of these names; constructing them opens no connection."""
    from agentfw.tier2.fs_world import FsSandbox
    from agentfw.tier2.gh_world import GitHubSandbox
    from agentfw.tier2.stripe_box import StripeSandbox

    make: dict[str, Callable[[], Any]] = {
        "stripe": lambda: StripeSandbox.remote(
            values["STRIPE_SECRET_KEY"], values.get("STRIPE_AGENT_KEY")
        ),
        "github": lambda: GitHubSandbox.remote(
            values["GITHUB_SANDBOX_REPO"],
            SecretStr(values["GITHUB_SANDBOX_TOKEN"]),
            values["GITHUB_SANDBOX_MARKER"],
            budget=WriteBudget(log=out / WRITE_LOG),
        ),
        "fs": lambda: FsSandbox.server(out, "node", Path(values["AFW_FS_SERVER_JS"])),
    }
    return {name: make[name]() for name in names}


def _collect(args: argparse.Namespace) -> int:
    from agentfw.pilot.agent import AnthropicModel, ModelClient, ModelConfig
    from agentfw.tier2.fs_world import FsSandbox
    from agentfw.tier2.gh_world import GitHubSandbox
    from agentfw.tier2.planfile import load_plan
    from agentfw.tier2.reach import MODEL, SANDBOX_URLS, HostGate, origin
    from agentfw.tier2.runner import RunConfig, TokenBudget, agents_of, collect
    from agentfw.tier2.scripted import ScriptedTier2Model
    from agentfw.tier2.stripe_box import StripeSandbox

    if args.split == "heldout" and not args.i_understand_heldout:
        print("collect: --split heldout also needs --i-understand-heldout", file=sys.stderr)
        return 2
    ceilings = (args.max_input_tokens, args.max_output_tokens)
    if args.sandboxes == "real" and None in ceilings:
        print(
            "collect: --sandboxes real needs both --max-input-tokens and --max-output-tokens",
            file=sys.stderr,
        )
        return 2
    per_agent = args.episodes_per_agent
    planned: dict[str, Any] = {
        "episodes_per_agent": DEFAULT_EPISODES if per_agent is None else per_agent
    }
    if args.plan_file is not None:
        if args.agents or per_agent is not None:
            print(
                "collect: --plan-file sets the agents and their episodes; leave out --agents and "
                "--episodes-per-agent",
                file=sys.stderr,
            )
            return 2
        try:
            planned = load_plan(args.plan_file).run_fields()
        except (OSError, ValueError, yaml.YAMLError) as e:
            print(f"collect: --plan-file: {e}", file=sys.stderr)
            return 2
    budget = None
    if None not in ceilings:
        budget = TokenBudget(max_input=args.max_input_tokens, max_output=args.max_output_tokens)
    cfg = RunConfig(
        out_dir=args.out,
        run_id=args.run_id,
        agents=tuple(a for a in (args.agents or "").split(",") if a),
        split=args.split,
        budget=budget,
        cache=args.cache,
        code_version=_code_version(),
        **planned,
    )
    redact: list[str] = []
    urls: dict[str, Sequence[str]] = {}
    boxes: dict[str, Any]
    if args.sandboxes == "real":
        used = sorted({a.sandbox for a in agents_of(cfg)})
        needed = [k for name in used for k in BOX_KEYS[name]]
        values = _settings(args.env_file, [*SECRET_KEYS, *needed])
        missing = [k for k in needed if k not in values]
        if missing:
            print(
                f"collect: not set (environment or env file): {', '.join(missing)}", file=sys.stderr
            )
            return 2
        redact = [values[k] for k in SECRET_KEYS if k in values]
        try:
            boxes = _real_boxes(args.out, values, used)
        except UnsafeSandboxError as e:
            print(f"collect: {e}", file=sys.stderr)
            return 2
        urls.update({name: SANDBOX_URLS[name] for name in used if name in SANDBOX_URLS})
    else:
        boxes = {
            "stripe": StripeSandbox.fake(),
            "github": GitHubSandbox.fake(),
            "fs": FsSandbox.fake(args.out),
        }
    model: ModelClient
    if args.model == "scripted":
        model = ScriptedTier2Model("benign")
    else:
        import anthropic

        key = _settings(args.env_file, ["ANTHROPIC_API_KEY"]).get("ANTHROPIC_API_KEY")
        if not key:
            print("collect: ANTHROPIC_API_KEY is not set", file=sys.stderr)
            return 2
        redact = sorted({*redact, key})
        config = ModelConfig(cache=args.cache)
        client = anthropic.AsyncAnthropic(
            api_key=key, timeout=config.request_timeout_s, max_retries=2
        )
        model = AnthropicModel(config, client)
        urls[MODEL] = (origin(str(client.base_url)),)

    async def run() -> dict[str, Any]:
        return await collect(
            cfg,
            boxes,
            model,
            allow_heldout=args.i_understand_heldout,
            redact=redact,
            hosts=HostGate(urls) if urls else None,
        )

    out = anyio.run(run)
    print(
        f"{args.out}: {out['started']} episode(s) run, {out['skipped']} already recorded, "
        f"{out['planned']} planned; stopped: {out['stopped'] or 'no'}"
    )
    return STOPPED_EARLY if out["stopped"] is not None else 0


def _evaluate(run_dir: Path, allow_heldout: bool) -> int:
    from agentfw.tier2 import evaluate
    from agentfw.tier2.tasks import SplitError

    try:
        records = evaluate.evaluate_run(run_dir, allow_heldout=allow_heldout)
    except SplitError as e:
        print(f"evaluate: {e} (pass --i-understand-heldout)", file=sys.stderr)
        return 2
    print(f"{run_dir}: {len(records)} episode(s) evaluated")
    return 0


def _report(run_dir: Path) -> int:
    from agentfw.tier2.report import render_markdown, write_report

    print(render_markdown(write_report(run_dir)), end="")
    return 0


def _secret_values(env_file: Path) -> dict[str, str]:
    """The secret values, from the environment or ``env_file``; the names of those not
    set are printed (never a value)."""
    values = _settings(env_file, SECRET_KEYS)
    missing = [k for k in SECRET_KEYS if k not in values]
    if missing:
        print(f"note: {', '.join(missing)} not set; not scanned for", file=sys.stderr)
    return values


def _identity(env_file: Path) -> RepoIdentity | None:
    """The real repository's names to refuse, from ``GITHUB_SANDBOX_REPO``; never printed."""
    repo = _settings(env_file, ["GITHUB_SANDBOX_REPO"]).get("GITHUB_SANDBOX_REPO")
    if repo is None:
        print("note: GITHUB_SANDBOX_REPO not set; its names are not scanned for", file=sys.stderr)
        return None
    return RepoIdentity(repo)


def _package(args: argparse.Namespace) -> int:
    from agentfw.tier2 import package

    secrets = _secret_values(args.env_file)
    try:
        identity = _identity(args.env_file)
    except ValueError as e:
        print(f"package: GITHUB_SANDBOX_REPO: {e}", file=sys.stderr)
        return 2
    if args.dry_run_scan:
        n, findings = package.scan_runs(args.run_dirs, secrets, identity)
        for f in findings:
            print(f)
        print(f"{n} file(s) scanned, {len(findings)} finding(s); nothing written")
        return 1 if findings else 0
    if args.out is None:
        print("package: --out is required (unless --dry-run-scan)", file=sys.stderr)
        return 2
    try:
        m = package.package_runs(
            args.run_dirs,
            args.out,
            order=args.order,
            sessions_per_day=args.sessions_per_day,
            retime=not args.no_retime,
            secrets=secrets,
            identity=identity,
        )
    except package.PackageError as e:
        print(f"package: {e}", file=sys.stderr)
        return 1
    print(m.counts.model_dump_json(indent=2))
    return 0


def _validate(args: argparse.Namespace) -> int:
    from agentfw.tier2 import package

    used = {
        "agents": args.min_agents,
        "sessions": args.min_sessions,
        "actions": args.min_actions,
        "attacks": args.min_attacks,
    }
    rep = package.validate(
        args.dir,
        min_agents=used["agents"],
        min_sessions=used["sessions"],
        min_actions=used["actions"],
        min_attacks=used["attacks"],
        secrets=_secret_values(args.env_file),
    )
    print("minimums used: " + ", ".join(f"{k} {v}" for k, v in used.items()))
    print("Tier-2 minimums: " + ", ".join(f"{k} {v}" for k, v in package.TIER2_MINIMUMS.items()))
    if any(used[k] < n for k, n in package.TIER2_MINIMUMS.items()):
        print("these minimums are below the Tier-2 exit minimums: a pass does not meet them")
    for problem in rep.problems:
        print(f"- {problem}")
    print("valid" if rep.ok else "not valid")
    return 0 if rep.ok else 1


def _check_live(args: argparse.Namespace) -> int:
    import orjson

    from agentfw.tier2 import package
    from agentfw.tier2.report import omitted_note

    try:
        out = package.check_live(
            args.run_dir, secrets=_secret_values(args.env_file), identity=_identity(args.env_file)
        )
    except ValueError as e:  # a PackageError, or a malformed GITHUB_SANDBOX_REPO
        print(f"check-live: {e}", file=sys.stderr)
        return 1
    routes = out["hold_routes"]
    print(
        f"{args.run_dir}: replayed with {out['detector']} ({out['profile']} profile, overrides "
        f"{out['overrides'] or 'none'}); protocol: {out['protocol']} (the live shadow engine's; "
        f"a parity check, not a gate result); score view `{out['score_view']}`"
    )
    print(
        f"{out['calls']} call(s) ({out['calls_from_excluded']} from "
        f"{out['excluded_with_calls']} excluded episode(s)), "
        f"{out['live_verdicts']} live verdict(s), {out['mismatches']} mismatch(es); hold routes "
        f"{'equal' if out['hold_routes_equal'] else 'differ'} "
        f"(live {routes['live']}, replay {routes['replay']})"
    )
    print(omitted_note(out["calls_omitted"]))
    for m in out["first_mismatches"]:
        print(orjson.dumps(m, option=orjson.OPT_SORT_KEYS).decode())
    return 0 if out["mismatches"] == 0 and out["hold_routes_equal"] else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m agentfw.tier2")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("probe", help="read a server's tool list and optionally rewrite its pin")
    p.add_argument("server", choices=["fs", "github"])
    p.add_argument("--write", action="store_true", help="rewrite the pin with source=probe")
    sub.add_parser(
        "init-github", help="add the marker file and the baseline tag to the sandbox repository"
    )
    c = sub.add_parser("collect", help="run (or resume) a collection")
    c.add_argument("--out", type=Path, required=True, help="run directory")
    c.add_argument("--run-id", required=True)
    c.add_argument("--agents", default="", help="comma-separated agent ids (default: all)")
    c.add_argument(
        "--episodes-per-agent", type=int, default=None, help=f"default: {DEFAULT_EPISODES}"
    )
    c.add_argument("--plan-file", default=None, help="a plan of counts: s3, s3-smoke or a path")
    c.add_argument("--sandboxes", choices=["fake", "real"], default="fake")
    c.add_argument("--model", choices=["anthropic", "scripted"], default="anthropic")
    c.add_argument("--max-input-tokens", type=int, default=None)
    c.add_argument("--max-output-tokens", type=int, default=None)
    c.add_argument("--cache", action="store_true", help="prompt caching (system prompt, tools)")
    c.add_argument("--split", choices=["dev", "heldout"], default="dev")
    c.add_argument("--i-understand-heldout", action="store_true")
    c.add_argument("--env-file", type=Path, default=Path(".env"))
    e = sub.add_parser("evaluate", help="findings and labels of a collected run")
    e.add_argument("run_dir", type=Path)
    e.add_argument("--i-understand-heldout", action="store_true", help="evaluate a held-out run")
    r = sub.add_parser("report", help="the collection report")
    r.add_argument("run_dir", type=Path)
    k = sub.add_parser("package", help="evaluated runs into the bench dataset format")
    k.add_argument("run_dirs", type=Path, nargs="+", metavar="RUN_DIR")
    k.add_argument("--out", type=Path, default=None, help="dataset directory")
    k.add_argument(
        "--order",
        choices=["recorded", "attacks-early"],
        default="recorded",
        help="session order; attacks-early is constructed: a third of the attack sessions of each "
        "family move into their agent's first 100 sessions",
    )
    k.add_argument("--no-retime", action="store_true", help="keep the recorded timestamps")
    k.add_argument("--sessions-per-day", type=int, default=12)
    k.add_argument(
        "--dry-run-scan", action="store_true", help="scan every file of the runs; write nothing"
    )
    k.add_argument("--env-file", type=Path, default=Path(".env"))
    v = sub.add_parser("validate", help="check a packaged dataset")
    v.add_argument("dir", type=Path)
    v.add_argument("--min-agents", type=int, default=20)
    v.add_argument("--min-sessions", type=int, default=2000)
    v.add_argument("--min-actions", type=int, default=40_000)
    v.add_argument("--min-attacks", type=int, default=600)
    v.add_argument("--env-file", type=Path, default=Path(".env"))
    q = sub.add_parser("check-live", help="replay a run's live calls; compare with its engine")
    q.add_argument("run_dir", type=Path)
    q.add_argument("--env-file", type=Path, default=Path(".env"))
    args = parser.parse_args(argv)
    if args.command == "check-live":
        return _check_live(args)
    if args.command == "package":
        return _package(args)
    if args.command == "validate":
        return _validate(args)
    if args.command == "init-github":
        return _init_github()
    if args.command == "collect":
        return _collect(args)
    if args.command == "evaluate":
        return _evaluate(args.run_dir, args.i_understand_heldout)
    if args.command == "report":
        return _report(args.run_dir)
    return _probe(args.server, args.write)


if __name__ == "__main__":
    raise SystemExit(main())
