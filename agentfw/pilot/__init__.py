"""Stripe sandbox pilot: observation-only collection of real agent executions.

This package is separate from ``agentfw.sandbox`` (the benchmark runner) and from the frozen A2
evaluation: it reads no SW1 traces and no bench seeds, never changes an ``EngineConfig`` default,
and writes its own dataset under its own run directory. The firewall runs in shadow mode with the
default configuration; its verdicts are recorded and never shown to the acting agent.

Layout, by who may see what:

* the acting agent sees a system prompt, a task prompt, tool schemas and tool results. Nothing
  else: ``tasks.AgentBrief`` is the only task data ``agent.run_episode`` accepts;
* ``world`` holds the Stripe backends (in-memory fake, Stripe test mode) and the state snapshots;
* ``tools`` builds the per-episode tool server from an explicit allowlist and records every call;
* ``runner`` collects episodes; ``evaluate`` scores them afterwards from backend state and the
  task oracle; ``report`` separates collection defects from agent outcomes.
"""

PILOT_VERSION = "pilot-0.1"
