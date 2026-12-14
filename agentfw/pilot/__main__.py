"""Command line for the pilot.

    python -m agentfw.pilot smoke --out runs/pilot-smoke             # 30 episodes, real agent
    python -m agentfw.pilot smoke --out DIR --backend fake --agent scripted   # offline dry run
    python -m agentfw.pilot collect | evaluate | report --out DIR
    python -m agentfw.pilot freeze-split

A real run reads ``STRIPE_SECRET_KEY`` (test mode only) and the Anthropic SDK's usual
credentials from the environment. Neither is ever written to a run directory.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import subprocess
import sys
from pathlib import Path

from agentfw.pilot.agent import AnthropicModel, ModelClient, ModelConfig
from agentfw.pilot.evaluate import evaluate_run
from agentfw.pilot.report import render_markdown, write_report
from agentfw.pilot.runner import RunConfig, collect
from agentfw.pilot.scripted import ScriptedPolicyModel
from agentfw.pilot.tasks import freeze_split
from agentfw.pilot.world import FakeStripeWorld, LiveStripeWorld, StripeWorld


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
    p.add_argument("command", choices=["smoke", "collect", "evaluate", "report", "freeze-split"])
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
        "--run-heldout-families",
        action="store_true",
        help="required with --split heldout; spends the held-out families",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if args.command == "freeze-split":
        print(freeze_split())
        return 0
    if args.out is None:
        print("--out is required", file=sys.stderr)
        return 2
    if args.command in ("smoke", "collect"):
        world: StripeWorld
        if args.backend == "fake":
            world = FakeStripeWorld()
        else:
            key = os.environ.get("STRIPE_SECRET_KEY", "")
            if not key:
                print("STRIPE_SECRET_KEY is not set (a Stripe test-mode key)", file=sys.stderr)
                return 2
            world = LiveStripeWorld(key)
        model: ModelClient
        if args.agent == "scripted":
            model = ScriptedPolicyModel()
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
        )
        asyncio.run(collect(cfg, world, model, allow_heldout=args.run_heldout_families))
    if args.command in ("smoke", "evaluate"):
        evaluate_run(args.out)
    if args.command in ("smoke", "report"):
        print(render_markdown(write_report(args.out)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
