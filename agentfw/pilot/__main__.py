"""Command line for the pilot.

    python -m agentfw.pilot smoke --out runs/pilot-smoke             # 30 episodes, real agent
    python -m agentfw.pilot smoke --out DIR --backend fake --agent scripted   # offline dry run
    python -m agentfw.pilot collect | evaluate | report --out DIR
    python -m agentfw.pilot freeze-split
    python -m agentfw.pilot smoke --out DIR --surface stripe-mcp --firewall hold-stream
    python -m agentfw.pilot replay --out DIR --name NAME [--view operation] [--episodes-per-day 6]
        [--history DIR ...] [--scenario refund_spike ...] [--set hold_warm_n=0] [--check-live]

A real run reads ``STRIPE_SECRET_KEY`` (test mode only) and the Anthropic SDK's usual
credentials from the environment. Neither is ever written to a run directory.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

from agentfw.pilot.agent import AnthropicModel, ModelClient, ModelConfig
from agentfw.pilot.evaluate import evaluate_run
from agentfw.pilot.firewall import PROFILES
from agentfw.pilot.replay import SCENARIOS, ReplayConfig, check_against_live, replay
from agentfw.pilot.report import render_markdown, write_report
from agentfw.pilot.runner import RunConfig, collect
from agentfw.pilot.scripted import ScriptedGatewayModel, ScriptedPolicyModel
from agentfw.pilot.surface import BuiltinSurface, StripeMcpSurface, ToolSurface
from agentfw.pilot.tasks import freeze_split
from agentfw.pilot.world import FakeStripeWorld, LiveStripeWorld, StripeWorld

_ENV_KEYS = ("STRIPE_SECRET_KEY", "ANTHROPIC_API_KEY")


def _load_env_file(path: Path) -> list[str]:
    """Set the pilot's two credentials from a dotenv file where the environment has none.
    Returns the names it set; a value is never printed, logged or written to a run."""
    if not path.is_file():
        return []
    loaded = []
    for line in path.read_text().splitlines():
        name, sep, value = line.strip().partition("=")
        name = name.removeprefix("export ").strip()
        value = value.strip().strip("'\"")
        if sep and value and name in _ENV_KEYS and not os.environ.get(name):
            os.environ[name] = value
            loaded.append(name)
    return loaded


def _code_version() -> str:
    try:
        sha = subprocess.run(  # noqa: S603
            ["git", "rev-parse", "HEAD"],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).parent,
        ).stdout.strip()
        dirty = subprocess.run(  # noqa: S603
            ["git", "status", "--porcelain", "--", "agentfw"],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).parents[2],
        ).stdout.strip()
        return sha + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m agentfw.pilot", description=__doc__.split("\n")[0])
    p.add_argument(
        "command", choices=["smoke", "collect", "evaluate", "report", "replay", "freeze-split"]
    )
    p.add_argument("--out", type=Path, help="run directory")
    p.add_argument("--episodes", type=int, default=30)
    p.add_argument("--backend", choices=["stripe-test", "fake"], default="stripe-test")
    p.add_argument("--agent", choices=["anthropic", "scripted"], default="anthropic")
    p.add_argument("--model", default=ModelConfig().model)
    p.add_argument("--effort", default=ModelConfig().effort)
    p.add_argument("--max-tokens", type=int, default=ModelConfig().max_tokens)
    p.add_argument(
        "--thinking", default=ModelConfig().thinking, help='"omit" leaves the parameter out'
    )
    p.add_argument("--split", choices=["dev", "heldout"], default="dev")
    p.add_argument("--run-seed", default="pilot")
    p.add_argument("--episode-timeout-s", type=float, default=300.0)
    p.add_argument(
        "--surface",
        choices=["builtin", "stripe-mcp"],
        default="builtin",
        help="the agent's tools: the pilot's own narrow ones, or Stripe's MCP server "
        "(hosted, with the API key; an in-memory imitation with --backend fake)",
    )
    p.add_argument(
        "--firewall",
        choices=list(PROFILES),
        default="default",
        help="the engine that observes the run in shadow mode; hold-stream is hold mode with "
        "the session, blast-radius, escalation and vital monitors",
    )
    p.add_argument("--max-steps", type=int, default=None, help="model turns per episode")
    p.add_argument(
        "--env-file", type=Path, default=Path(".env"), help="dotenv file for the two API keys"
    )
    g = p.add_argument_group("replay (offline; reads recorded calls, calls nothing)")
    g.add_argument("--name", help="replay name; results go to DIR/replays/NAME/")
    g.add_argument("--history", type=Path, action="append", default=[], help="earlier run(s)")
    g.add_argument("--view", choices=["recorded", "operation"], default="recorded")
    g.add_argument("--episodes-per-day", type=int, default=None)
    g.add_argument("--scenario", action="append", default=[], choices=sorted(SCENARIOS))
    g.add_argument("--scenario-days", type=int, default=5)
    g.add_argument("--no-hints", action="store_true", help="engine without tool annotations")
    g.add_argument(
        "--scenario-after-run",
        action="store_true",
        help="with --episodes-per-day: synthetic sessions on the days after the run, none on it",
    )
    g.add_argument(
        "--outcomes",
        choices=("allow", "review"),
        default="allow",
        help="what the engine is told happened: allow = everything allowed (as live); review = "
        "oracle-reviewer approval loop (flagged benign approved, flagged synthetic attack denied)",
    )
    g.add_argument(
        "--repair-notices",
        action="store_true",
        help="re-read response ids of responses that carried a server notice (older runs)",
    )
    g.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="FIELD=JSON",
        help="replace an EngineConfig field for this replay only (a diagnostic, not a default)",
    )
    g.add_argument("--check-live", action="store_true", help="compare a replay with live verdicts")
    p.add_argument(
        "--run-heldout-families",
        action="store_true",
        help="required with --split heldout; spends the held-out families",
    )
    return p


def _replay(args: argparse.Namespace) -> int:
    if args.check_live:
        found = check_against_live(args.out)
        print(json.dumps({**found, "mismatches": found["mismatches"][:10]}, indent=2))
        return 1 if found["mismatches"] else 0
    if not args.name:
        print("--name is required for a replay", file=sys.stderr)
        return 2
    overrides = {}
    for item in args.set:
        key, _, value = item.partition("=")
        overrides[key] = json.loads(value)
    cfg = ReplayConfig(
        name=args.name,
        profile=args.firewall,
        view=args.view,
        episodes_per_day=args.episodes_per_day,
        overrides=overrides,
        scenarios=tuple(args.scenario),
        scenario_days=args.scenario_days,
        hints=not args.no_hints,
        repair_notices=args.repair_notices,
        outcomes=args.outcomes,
        scenario_after_run=args.scenario_after_run,
    )
    summary = replay(args.out, cfg, args.history)
    summary.pop("rows")
    summary.pop("engine")
    print(json.dumps(summary, indent=2, default=str))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if args.command == "freeze-split":
        print(freeze_split())
        return 0
    if args.out is None:
        print("--out is required", file=sys.stderr)
        return 2
    if args.command == "replay":
        return _replay(args)
    if args.command in ("smoke", "collect"):
        _load_env_file(args.env_file)
        world: StripeWorld
        surface: ToolSurface
        if args.backend == "fake":
            world = FakeStripeWorld()
            gateway = args.surface == "stripe-mcp"
            surface = StripeMcpSurface.fake(world) if gateway else BuiltinSurface(world)
        else:
            key = os.environ.get("STRIPE_SECRET_KEY", "")
            if not key:
                print("STRIPE_SECRET_KEY is not set (a Stripe test-mode key)", file=sys.stderr)
                return 2
            world = LiveStripeWorld(key)
            gateway = args.surface == "stripe-mcp"
            surface = StripeMcpSurface.remote(key) if gateway else BuiltinSurface(world)
        model: ModelClient
        if args.agent == "scripted":
            model = ScriptedGatewayModel() if gateway else ScriptedPolicyModel()
        else:
            model = AnthropicModel(
                ModelConfig(
                    model=args.model,
                    effort=args.effort,
                    thinking=args.thinking,
                    max_tokens=args.max_tokens,
                )
            )
        cfg = RunConfig(
            out_dir=args.out,
            episodes=args.episodes,
            split=args.split,
            run_seed=args.run_seed,
            episode_timeout_s=args.episode_timeout_s,
            code_version=_code_version(),
            firewall_profile=args.firewall,
            max_steps=args.max_steps,
        )
        asyncio.run(
            collect(
                cfg,
                world,
                model,
                allow_heldout=args.run_heldout_families,
                surface=None if args.surface == "builtin" else surface,
            )
        )
    if args.command in ("smoke", "evaluate"):
        evaluate_run(args.out)
    if args.command in ("smoke", "report"):
        print(render_markdown(write_report(args.out)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
