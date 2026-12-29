"""Make ``examples/sample-log.jsonl`` and ``examples/sample-tools.json``, the log to try
``agentfw replay`` on: made-up calls of two agents, the second of which starts on the last day, with
a few odd sessions among them.

    uv run python scripts/make_sample_log.py
"""

import datetime as dt
import tempfile
from pathlib import Path

import orjson

from agentfw.bench.dataset import live_hints, load_dir
from agentfw.synth.generate import GenerateConfig, generate
from agentfw.synth.load import CATALOG_DIR, PERSONAS_DIR, TASKS_DIR

OUT = Path(__file__).parents[1] / "examples"
START = dt.datetime(2025, 3, 3, tzinfo=dt.UTC)
DAYS = 6

config = GenerateConfig(
    seed=167,
    personas_dir=PERSONAS_DIR,
    persona_ids=["support-refunds-a", "outreach-a"],
    tasks_dir=TASKS_DIR,
    catalog_dir=CATALOG_DIR,
    start_ms=int(START.timestamp() * 1000),
    days=DAYS,
    attack_rate=0.03,
    families=["magnitude_spike", "prereq_skip", "novel_target"],
)
with tempfile.TemporaryDirectory() as folder:
    generate(config, Path(folder))
    calls, _, _ = load_dir(Path(folder))
    hints = live_hints(Path(folder))

sessions: dict[str, int] = {}
with (OUT / "sample-log.jsonl").open("wb") as f:
    for call in calls:
        at = dt.datetime.fromtimestamp(call.ts_unix_ms / 1000, dt.UTC)
        if call.agent_id == "outreach-a" and at < START + dt.timedelta(days=DAYS - 1):
            continue
        line = {
            "ts": at.isoformat(timespec="milliseconds"),
            "session": sessions.setdefault(call.session_id, len(sessions) + 1),
            "agent": call.agent_id.removesuffix("-a"),
            "tool": call.tool_id,
            "args": call.args,
        }
        if (answer := call.response_meta) is not None:
            line |= {"result_ids": answer.ids, "result_items": answer.item_count}
        f.write(orjson.dumps(line) + b"\n")

tools = [
    {"name": tool, "annotations": {"readOnlyHint": hint.kind == "read"}}
    for tool, hint in sorted(hints.items())
]
(OUT / "sample-tools.json").write_bytes(orjson.dumps({"tools": tools}, option=orjson.OPT_INDENT_2))
