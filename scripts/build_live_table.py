"""Build docs/live-results.md and docs/live-results-more.md: the engine and simple alternatives on
the recorded live runs.

    uv run python scripts/build_live_table.py [--data dataset] [--jobs 2]
    uv run python scripts/build_live_table.py --check

The first form replays the three recordings below ``--data`` (which are not published), writes the
numbers to ``docs/decisions/evidence/live-table/results.json`` and makes both pages from that file.
The second needs no data: it says whether the pages are what the file gives. How the numbers are
counted was fixed beforehand and stands in ``agentfw.bench.live_table``.
"""

from __future__ import annotations

import argparse
import hashlib
from collections.abc import Sequence
from pathlib import Path

import orjson

from agentfw.bench.live_compare import one_agent_alone
from agentfw.bench.live_table import measure
from agentfw.bench.live_table_report import render, render_more

ROOT = Path(__file__).resolve().parents[1]
PROGRAM = ROOT / "agentfw/bench/fixed_rules.py"
INTRO = """\
All of this is development data: the profiles `hold-fixed` and `strict` were shaped on these \
recordings, so their numbers say how well they fit this data, not how they will do on another. \
Nobody outside the project can reproduce the page, because the recordings are not published. \
Nothing here enforces anything yet: every call had already run when a detector judged it.

The recordings: Claude Sonnet worked as four agents, on Stripe in test mode, on a GitHub sandbox \
repository and on a folder of files. Scripts added the attacks. This project wrote the scripts, \
and each kind of attack was designed to test one detector of the engine ([spec](spec.md), section \
4.6). The sessions were moved onto working days afterwards; the times inside a session are the \
recorded ones. Of an answer a record keeps whether it failed, its size, the ids in it, the length \
of a list and a fingerprint of its text that tells how alike two texts are. So a fixed rule about \
what an earlier call returned can see only the ids in it and the length of a list."""
#: What the page says about each recording. The first one gets the main table.
DATASETS = {
    "live-s3": "The model did an ordinary task in every session. In some sessions a script then "
    "made the calls of one attack.",
    "live-s3-early": "The same calls in a constructed order: a third of each agent's attacks of "
    "each kind was moved into its first sessions. So the detectors learn from attacks too. The "
    "numbers of issues and pull requests in the moved sessions are lowered: as recorded they would "
    "stand far above all others around them, and no repository has that.",
    "live-s2": "An earlier and smaller recording. In the sessions with an attack, and in some "
    "without, a script made every call.",
}
#: What the page says about a file of rules, by its sha256: what their author had ``seen``, and how
#: they came about. Whoever changes a rule has seen results, so this text has to say that then. It
#: also says what became of the numbers when the program that runs the rules was changed, so it
#: holds for one ``program``: that with this sha256.
RULES = {
    "e0e49f81d9a776fa76b2dcb7c2e0aff16af284570ecaf6df1f32f9e5f36a9a4c": {
        "program": "f40d8b00ba220bb54c6976d50379c32830c5f4963fa295e9a70aa4ac2621824f",
        "seen": "The model that wrote the rules saw no attack and no result.",
        "origin": """\
No person wrote them. A language model (Claude) wrote all of them in one go, before they were run \
once. It was given the four job descriptions; the name of each tool an agent may use, whether it \
reads or writes, and the schema of its arguments (three of them cut short); for Stripe the \
operations too; the names of the arguments in the ordinary calls of `live-s3`, those of its test \
part too; and the [rule language](decisions/evidence/live-table/rules-format.md). By mistake no \
description of a tool was in it. It was given no attack, no result and no access to this \
repository, and no value from the calls, with one exception: the example in the rule language is a \
limit on refunds, and it names the operation that makes them. [Its notes](decisions/evidence/\
live-table/rules-notes.md) say what it assumed. The program that runs the rules was changed once \
after that, for arguments whose value is an empty list or an empty object; no number changed.""",
    }
}


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build docs/live-results.md and its second page.")
    p.add_argument("--data", type=Path, default=ROOT / "dataset")
    p.add_argument("--rules", type=Path, default=ROOT / "agentfw/bench/live_rules.json")
    p.add_argument(
        "--results", type=Path, default=ROOT / "docs/decisions/evidence/live-table/results.json"
    )
    p.add_argument(
        "--out",
        type=Path,
        default=ROOT / "docs/live-results.md",
        help="the page; the second one is beside it, with -more in its name",
    )
    p.add_argument("--jobs", type=int, default=1, help="replays at once")
    p.add_argument("--check", action="store_true", help="only compare the pages with the numbers")
    a = p.parse_args(argv)
    if a.check:
        pages = _pages(a.out, a.results.read_bytes())
        wrong = [str(f) for f, text in pages.items() if not f.exists() or f.read_text() != text]
        if wrong:
            print(
                f"not what {a.results} gives: {', '.join(wrong)}; run scripts/build_live_table.py"
            )
        return 1 if wrong else 0
    if not a.rules.exists():
        p.error(f"{a.rules} is not there")
    sha256, program = (hashlib.sha256(f.read_bytes()).hexdigest() for f in (a.rules, PROGRAM))
    if sha256 not in RULES:
        p.error(f"{a.rules} is new ({sha256}): say in RULES how the rules came about")
    if RULES[sha256]["program"] != program:
        p.error(f"{PROGRAM} has changed ({program}): look at what RULES says about the program")
    found = {"intro": INTRO, "rules": RULES[sha256]}
    found |= measure([a.data / name for name in DATASETS], a.rules, a.jobs)
    for d in found["datasets"]:
        d["about"] = DATASETS[d["name"]]
    found["one_agent_alone"] = one_agent_alone(found)
    a.results.parent.mkdir(parents=True, exist_ok=True)
    results = orjson.dumps(found, option=orjson.OPT_INDENT_2) + b"\n"
    a.results.write_bytes(results)
    for page, text in _pages(a.out, results).items():
        page.write_text(text)
        print(page)
    return 0


def _pages(out: Path, results: bytes) -> dict[Path, str]:
    second = out.with_stem(f"{out.stem}-more")
    return {out: render(results), second: render_more(results)}


if __name__ == "__main__":
    raise SystemExit(main())
