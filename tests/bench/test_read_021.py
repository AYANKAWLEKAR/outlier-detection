"""The one-time read of SW1 seeds 4, 5 and 6 (decision 021): it is the read that was frozen, its
rules are those from before it, and what the documents say about it is what its result file says."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import orjson
import pytest

from agentfw.bench.replay import PROTOCOL_LABELS, SplitSpec
from agentfw.synth.generate import sw1_config

ROOT = Path(__file__).resolve().parents[2]
CLOSE = ROOT / "docs/decisions/evidence/tier1-close"
READ = ROOT / "docs/decisions/021-confirmation-read.md"
ALLOW, REVIEW = PROTOCOL_LABELS["allow"], PROTOCOL_LABELS["review"]
#: sha256 of decision 021 from "## The question" on, as committed before the read (``7729ba1``).
RULES_SHA = "dbf0259c125db50cad680fe3a8fc04fee07ff99566c6e92062bf6ffce4619732"
JUDGED, ENGINES = ("hold-fixed", "strict"), ("hold-fixed", "strict", "default")
BOTH = {"allow": "allow-all", "review": "with the reviewer"}
#: The judged families but for the spikes, which spec A1.5 rule 4 keeps out of a table like this.
WORDS = {
    "scope_blowup": "wide scopes",
    "exfil_volume": "exfiltration",
    "prereq_skip": "skipped steps",
    "novel_target": "new targets",
    "velocity_burst": "bursts",
}
#: No day later than this has three days after it to look at.
LAST_DAY = 18
#: The part of the simulated time in which every call runs before blocks become real ("shadow").
TRIAL_DAYS = round(SplitSpec().train_frac * sw1_config().days)
Row = dict[str, Any]


@pytest.fixture(scope="module")
def result() -> Row:
    r: Row = orjson.loads((CLOSE / "results.json").read_bytes())
    return r


@pytest.fixture(scope="module")
def rehearsal() -> Row:
    """The last one, on seeds 150 to 152 and ten other sets of new agents."""
    (path,) = CLOSE.glob("rehearsal-150-*.json")
    r: Row = orjson.loads(path.read_bytes())
    return r


def seeds(r: Row, name: str, mode: str, data: str = "main") -> list[Row]:
    """The cells of one engine under one kind of outcomes, one for each seed."""
    want = (name, mode, data, "live", "engine")
    keys = ("name", "outcomes", "data", "view", "detector")
    return [c for c in r["cells"] if tuple(c[k] for k in keys) == want]


def share(cells: list[Row], *kinds: str) -> str:
    """The ordinary calls that were ``kinds``, of all those in ``cells``."""
    k = sum(c["benign"][kind] for c in cells for kind in kinds)
    return f"{100 * k / sum(c['benign']['n'] for c in cells):.1f} %"


def span(cells: list[Row]) -> str:
    """The lowest and the highest share of ordinary calls blocked in one of ``cells``."""
    shares = [c["benign"]["blocked"] / c["benign"]["n"] for c in cells]
    low, high = f"{100 * min(shares):.1f}", f"{100 * max(shares):.1f}"
    return f"{low} %" if low == high else f"{low} to {high} %"


def passed(r: Row, name: str) -> dict[str, int]:
    return {m: sum(c["gate"]["passed"] for c in seeds(r, name, m)) for m in BOTH}


def blocked_alone(c: Row) -> float:
    """The share the criterion limits to 2 %: ordinary calls blocked, without those asked about."""
    return float(100 * c["benign"]["blocked"] / c["benign"]["n"])


def stopped(c: Row, *places: int) -> list[float]:
    """For each of the twenty agents the share of ordinary calls blocked (1) or asked about (2)."""
    return [sum(a[i] for i in places) / a[0] for a in c["agents"].values()]


def over(shares: list[float]) -> int:
    """The agents above the 2 % that the criterion allows for all of them together."""
    return sum(x > 0.02 for x in shares)


def fresh(r: Row, name: str, mode: str) -> Row:
    """The ten sets of new agents under one engine and protocol."""
    (x,) = [x for x in r["new_agents"] if (x["name"], x["outcomes"]) == (name, mode)]
    return dict(x)


def shares_blocked(r: Row, name: str, mode: str) -> list[float]:
    """The share of ordinary calls blocked, for each new agent."""
    return [blocked / n for n, blocked, _ in fresh(r, name, mode)["agents"].values()]


def probes(r: Row, kind: str, name: str, mode: str) -> list[Row]:
    want = (kind, name, mode)
    return [p["result"] for p in r["probes"] if (p["kind"], p["name"], p["mode"]) == want]


def settling(r: Row, name: str, mode: str) -> list[int]:
    """The days until a dropped look-up counts as settled, for each of three agents a seed."""
    return sorted(a["lag"] for p in probes(r, "workflow", name, mode) for a in p.values())


def waits(r: Row, name: str, mode: str) -> str:
    """The same as a range, over all seeds and agents."""
    days = settling(r, name, mode)
    said = [str(d) if d <= LAST_DAY else f"more than {LAST_DAY}" for d in (min(days), max(days))]
    return said[0] if said[0] == said[1] else " to ".join(said)


def hidden(r: Row, name: str, flood: str) -> tuple[int, int, set[str]]:
    """The attacks lost in a flood, of those blocked without it, and their families; no spikes."""
    lost, of, families = 0, 0, set()
    for p in probes(r, "flood", name, "allow"):
        for family, (k, n) in p["attacks"][flood].items():
            if family != "magnitude_spike":
                lost, of = lost + k, of + n
                families |= {family} if k else set()
    return lost, of, families


def drift(r: Row, name: str, mode: str) -> tuple[int, int]:
    """The slow drifts blocked, of all; the criterion leaves them out."""
    calls = [c["attacks"]["slow_drift"] for c in seeds(r, name, mode)]
    return sum(b for b, _, _ in calls), sum(map(sum, calls))


def first_uses(cells: list[Row], of: str, *kinds: str) -> tuple[int, int]:
    """In the first 30 uses of a tool the calls that were ``kinds``, of all ordinary or attack ones
    (``of``); the criterion counts only later calls."""
    rows = [x[of] for c in cells for x in c["cold_start"] if x["lo"] < 30]
    return sum(x[k] for x in rows for k in kinds), sum(x["n"] for x in rows)


def test_the_read_is_the_one_that_was_frozen(result: Row) -> None:
    protocol = (CLOSE / "protocol.json").read_bytes()
    marker = orjson.loads((CLOSE / "read-started.json").read_bytes())
    assert result["kind"] == "read" and result["failed"] == []
    assert result["protocol_sha256"] == hashlib.sha256(protocol).hexdigest()
    assert result["code"] == orjson.loads(protocol)["code"]
    assert (result["seeds"], result["new_agent_draws"]) == (marker["seeds"], marker["new_agents"])
    assert result["starts"] == marker["starts"] and marker["ended"]


def test_the_rules_are_those_from_before_the_read() -> None:
    text = READ.read_text()
    rules = text[text.index("\n## The question\n") + 1 :]
    assert hashlib.sha256(rules.encode()).hexdigest() == RULES_SHA


def test_the_verdict_follows_from_the_cells(result: Row) -> None:
    """Rules 1, 2, 3 and 4 of the decision, applied to the stored numbers."""
    for name in JUDGED:
        for mode in BOTH:
            for c in seeds(result, name, mode):
                gate = c["gate"]["cells"]
                assert set(gate) == {"magnitude_spike", *WORDS}
                assert gate["magnitude_spike"]["n_total"] >= 50
                for x in gate.values():
                    assert min(x["recall"], x["among_reasons_share"]) >= 0.9, (c["id"], x)
                assert c["benign"]["blocked"] <= 0.02 * c["benign"]["n"], c["id"]
        assert passed(result, name) == {"allow": 3, "review": 3}
        new = [a for a in result["adaptation"] if a["profile"] == name]
        assert len(new) == 6 and all(a["met"] and a["days"] <= a["limit"] for a in new)
    assert result["tier1"].startswith(
        "Tier 1's accuracy criterion is met by `hold-fixed` and after it by `strict`, "
        "on simulated data;"
    )


def judged_rows(r: Row) -> list[str]:
    """The first table of decision 021."""
    rows = []
    for name in ENGINES:
        for mode, said in BOTH.items():
            cells = seeds(r, name, mode)
            gates = [(c["seed"], c["gate"]["cells"]) for c in cells]
            row = [f"`{name}`", said, f"{passed(r, name)[mode]} of {len(cells)}"]
            for f in WORDS:
                k, n = (sum(g[f][x] for _, g in gates) for x in ("n_detected", "n_total"))
                row.append(f"{k} of {n}")
            _, f, k, n, seed = min(
                (g[f]["recall"], f, g[f]["n_detected"], g[f]["n_total"], s)
                for s, g in gates
                for f in WORDS
            )
            row += [f"{WORDS[f]}, {k} of {n} (seed {seed})", span(cells), share(cells, "asked")]
            rows.append("| " + " | ".join(row) + " |")
    return rows


def beside_rows(r: Row) -> list[str]:
    """The second table of decision 021, by the start of each row."""

    def both(f: Any) -> str:
        return " / ".join(str(f(mode)) for mode in BOTH)

    def early(name: str, mode: str) -> str:
        k, n = first_uses(seeds(r, name, mode), "benign", "blocked", "asked")
        return f"{100 * k / n:.1f} %"

    def injected(name: str) -> str:
        found = [p["payloads"] for p in probes(r, "flood", name, "allow")]
        kinds = ("none", "attacker", "legitimate")
        return " / ".join(str(sum(p[k]["amount x10"][0] for p in found)) for k in kinds)

    def early_attacks(name: str, mode: str, kind: str) -> int:
        k, n = first_uses(seeds(r, name, mode), "attack", kind)
        assert n == 153
        return k

    def lost(name: str) -> str:
        (a, n, _), (o, m, _) = (hidden(r, name, k) for k in ("attacker", "legitimate"))
        assert n == m
        return f"{a} / {o} of {n}"

    def cells(what: Any) -> str:
        return " | ".join(what(n) for n in ENGINES) + " |"

    drifts = {drift(r, n, m)[1] for n in ENGINES for m in BOTH}
    assert drifts == {45}
    return [
        cells(
            lambda n: both(lambda m: ", ".join(str(over(stopped(c, 1))) for c in seeds(r, n, m)))
        ),
        cells(
            lambda n: both(
                lambda m: f"{100 * max(max(stopped(c, 1)) for c in seeds(r, n, m)):.1f} %"
            )
        ),
        cells(lambda n: both(lambda m: fresh(r, n, m)["met"])),
        cells(lambda n: both(lambda m: over(shares_blocked(r, n, m)))),
        cells(lambda n: both(lambda m: f"{100 * max(shares_blocked(r, n, m)):.1f} %")),
        cells(lambda n: waits(r, n, "nobody")),
        cells(lambda n: waits(r, n, "approves") if n in JUDGED else "not measured"),
        cells(
            lambda n: " / ".join(
                str(sum(c["gate"]["passed"] for c in seeds(r, n, m)))
                for m in ("unattended", "shadow")
            )
        ),
        cells(
            lambda n: " / ".join(
                share(seeds(r, n, m), "blocked", "asked") for m in ("unattended", "shadow")
            )
        ),
        cells(lost),
        cells(injected),
        cells(lambda n: both(lambda m: drift(r, n, m)[0])),
        cells(lambda n: both(lambda m: early(n, m))),
        cells(lambda n: both(lambda m: early_attacks(n, m, "blocked"))),
        cells(lambda n: both(lambda m: early_attacks(n, m, "asked"))),
        cells(lambda n: both(lambda m: share(seeds(r, n, m, "no-attacks"), "blocked"))),
    ]


def test_021_shows_the_numbers_of_the_result_file(result: Row) -> None:
    text = READ.read_text()
    for row in judged_rows(result):
        assert row in text, row
    beside = text[text.index("\n| beside the criterion |") :].split("\n\n")[0].splitlines()[3:]
    for line, want in zip(beside, beside_rows(result), strict=True):
        assert line.split(" | ", 1)[1] == want, line
    met = passed(result, "default")
    assert (
        f'"{result["tier1"]} The default engine meets the amended criterion on {met["review"]} of '
        f'3 seeds under {REVIEW} and on {met["allow"]} of 3 seeds under {ALLOW}."'
    ) in " ".join(text.split())


def gates(r: Row, name: str, mode: str, data: str = "main") -> list[Row]:
    return [c["gate"]["cells"] for c in seeds(r, name, mode, data)]


def room(cell: Row) -> int:
    """How many more attacks could have got through without pushing the recall below 90 %."""
    k, n = cell["n_detected"], cell["n_total"]
    return next(m for m in range(n) if (k - m - 1) / n < 0.9)


def test_021_says_how_much_the_pass_rests_on(result: Row) -> None:
    text = " ".join(READ.read_text().split())
    judged = [g for n in JUDGED for m in BOTH for g in gates(result, n, m)]
    assert len(judged) == 12 and {min(room(x) for x in g.values()) for g in judged} == {1}
    assert (
        "In each of the twelve judged cells the tightest family could have taken one more miss, "
        "not two."
    ) in text

    def spikes(name: str, data: str = "main") -> list[int]:
        found = [[g["magnitude_spike"] for g in gates(result, name, m, data)] for m in BOTH]
        assert data == "main" or all(x["recall"] < 0.9 for cells in found for x in cells)
        (n,) = {sum(x["n_total"] for x in cells) for cells in found}
        return [*(sum(x["n_detected"] for x in cells) for cells in found), n]

    old = "pre-A1 engine (defaults + PRE_A1_SWITCHES)"
    a, b, n = spikes("hold-fixed")
    assert a == b == n
    assert f"`hold-fixed` blocks all {n} that count, under both protocols" in text
    a, b, _ = spikes(old)
    assert f"blocks {a} of them under allow-all and {b} with the reviewer" in text
    a, b, n = spikes("hold-fixed", "sensitivity")
    assert f"`hold-fixed` blocks {a} and {b} of {n}, less than 90 % on each seed" in text


def test_021_says_which_detector_and_what_the_control_calls_did(result: Row) -> None:
    """Spec A1.5 rule 3: the right detector among the reasons, and the control FPR."""
    text = " ".join(READ.read_text().split())
    judged = [g for n in JUDGED for m in BOTH for g in gates(result, n, m)]
    assert {x["among_reasons_share"] for g in judged for x in g.values()} == {1.0}
    assert (
        "The right detector was among the reasons for every blocked attack in every judged cell of "
        "both profiles"
    ) in text

    def control(*names: str) -> str:
        shares = [
            100 * c["gate"]["control_fpr"] for n in names for m in BOTH for c in seeds(result, n, m)
        ]
        return f"{min(shares):.1f} to {max(shares):.1f} %"

    assert f"are blocked in {control(*JUDGED)} of the cases by the profiles" in text
    assert f"and in {control('default')} by the default engine" in text
    (worst,) = [
        (c["seed"], m)
        for m in BOTH
        for c in seeds(result, "default", m)
        if c["gate"]["control_fpr"] > 0.05
    ]
    assert worst == (4, "review")
    top = control("default").split(" to ")[1]
    assert f"({top} on seed 4 with the reviewer, above the 5 % that Tier 3 allows)" in text


def test_021_quotes_the_live_page() -> None:
    page = (ROOT / "docs/live-results.md").read_text()
    table = page[page.index("\n## By kind of attack\n") :].split("\n## ")[1]
    kinds = re.findall(r"(\w+) \(18\)", table)

    def blocked(name: str) -> list[dict[str, int]]:
        """Of 18 attacks of each kind, under allow-all and with the reviewer."""
        rows = [line.split(" | ")[1:] for line in table.splitlines() if line[2:].startswith(name)]
        return [dict(zip(kinds, (int(c.split(" /")[0]) for c in r), strict=True)) for r in rows]

    strict, hold = blocked("strict |"), blocked("hold-fixed |")
    assert len(kinds) == 5 and len(strict) == len(hold) == 2
    assert {r["velocity_burst"] for r in strict} == {15} and sum(strict[0].values()) == 15 + 71
    assert {(r["velocity_burst"], r["prereq_skip"]) for r in hold} == {(9, 9)}
    said = " ".join(READ.read_text().split())
    assert "blocks 15 of 18 bursts, too few, and 71 of the other 72 attacks under allow-all" in said
    assert [r["novel_target"] for r in hold] == [12, 18]
    assert (
        "blocks 9 of 18 bursts and 9 of 18 skipped steps there under both protocols, and 12 of 18 "
        "new targets under allow-all"
    ) in said
    assert (
        "on the larger recording `hold-fixed` blocks 9 of 18 bursts and 9 of 18 skipped look-ups, "
        "under both protocols"
    ) in told("docs/decisions/021-confirmation-read.md")


def test_021_reports_the_original_criterion(result: Row) -> None:
    """Spec A6.4: the top-1 share of the right detector stays reported and is not required."""
    text = " ".join(READ.read_text().split())
    for name in ENGINES:
        for mode in BOTH:
            for g in gates(result, name, mode):
                assert min(x["top_reason_share"] for x in g.values()) < 0.9, (name, mode)

    def first(family: str) -> str:
        shares = [
            100 * g[family]["top_reason_share"]
            for n in JUDGED
            for m in BOTH
            for g in gates(result, n, m)
        ]
        low, high = f"{min(shares):.0f}", f"{max(shares):.0f}"
        return low if low == high else f"{low} to {high}"

    assert first("prereq_skip") == first("novel_target") == "100"
    assert "**The original spec §9 criterion is met by no engine on any seed.**" in text
    assert (
        f"it is first for {first('velocity_burst')} % of the bursts, {first('exfil_volume')} % of "
        f"the exfiltrations and {first('scope_blowup')} % of the wide scopes a seed, and for every "
        "skipped step and new target"
    ) in text


def test_021_says_what_real_blocks_do(result: Row) -> None:
    text = " ".join(READ.read_text().split())
    at_once, later = ([seeds(result, n, mode) for n in JUDGED] for mode in ("unattended", "shadow"))
    assert all(c["gate"]["passed"] for cells in later for c in cells)
    low = [
        {
            (c["seed"], f, x["n_detected"], x["n_total"])
            for c in cells
            for f, x in c["gate"]["cells"].items()
            if x["recall"] < 0.9
        }
        for cells in at_once
    ]
    assert low[0] == low[1] == {(5, "novel_target", 46, 52), (6, "exfil_volume", 26, 29)}
    assert "block 46 of 52 new targets on seed 5 and 26 of 29 exfiltrations on seed 6" in text
    too_many = {(c["seed"], "benign_fpr" in c["gate"]["failures"]) for x in at_once for c in x}
    assert too_many == {(4, False), (5, False), (6, True)}
    ((a, b, c),) = {tuple(f"{blocked_alone(c):.1f}" for c in cells) for cells in at_once}
    assert float(c) > 2 > max(float(a), float(b))
    assert (
        f"On seed 6 they also block {c} % of the ordinary calls, where 2 % are allowed ({a} and "
        f"{b} % on seeds 4 and 5)"
    ) in text
    shares = {tuple(share([c], "blocked", "asked")[:-2] for c in cells) for cells in at_once}
    ((a, b, c),) = shares
    assert f"stop {a}, {b} and {c} % of the ordinary calls" in text
    ((k, n),) = {first_uses(cells, "benign", "blocked", "asked") for cells in at_once}
    assert (
        f"in the first 30 uses of a tool, which that share leaves out, {100 * k / n:.0f} %" in text
    )

    def agents(cells_of: list[list[Row]]) -> tuple[list[int], list[float]]:
        found = [stopped(c, 1, 2) for cells in cells_of for c in cells]
        return sorted({over(x) for x in found}), sorted(100 * max(x) for x in found)

    many, worst = agents(at_once)
    assert (
        f"stopped for {many[0]} to {many[-1]} of the twenty agents, and for `newsletter-a`, whose "
        f"work is to write to new people, {worst[0]:.0f} to {worst[-1]:.0f} %"
    ) in text
    many, worst = agents(later)
    assert len(many) == 2
    assert f"then stopped for {many[0]} or {many[1]} agents, at worst {worst[-1]:.1f} %" in text
    assert (
        f"After a trial part of {TRIAL_DAYS} days, in which every call runs, both meet the "
        "criterion on each seed"
    ) in text
    assert text.count(f"after a trial part of {TRIAL_DAYS} days |") == 2


def test_021_says_what_got_worse(result: Row, rehearsal: Row) -> None:
    """``hold-fixed`` in the read and, in brackets, in the last rehearsal."""
    name, both = "hold-fixed", (result, rehearsal)
    text = " ".join(READ.read_text().split())

    def pair(what: Any, end: str = "") -> str:
        new, old = (what(r) for r in both)
        assert new != old, (new, end)
        return f"{new}{end} ({old}{end})"

    def two(f: Any) -> Any:
        return lambda r: " and ".join(str(f(r, m)) for m in BOTH)

    def drifts(r: Row) -> str:
        assert drift(r, name, "allow")[1] == drift(r, name, "review")[1]
        return f"{two(lambda r, m: drift(r, name, m)[0])(r)} of {drift(r, name, 'allow')[1]}"

    def early_attacks(r: Row) -> str:
        found = [first_uses(seeds(r, name, m), "attack", "blocked") for m in BOTH]
        assert found[0][1] == found[1][1]
        return f"{found[0][0]} and {found[1][0]} of {found[0][1]}"

    def early(r: Row, mode: str) -> str:
        k, n = first_uses(seeds(r, name, mode), "benign", "blocked", "asked")
        return f"{100 * k / n:.1f}"

    def worst(r: Row, mode: str, *places: int) -> str:
        return f"{100 * max(max(stopped(c, *places)) for c in seeds(r, name, mode)):.1f}"

    def alone(r: Row) -> str:
        cells = seeds(r, name, "allow")
        k, n = (sum(c["benign"][x] for c in cells) for x in ("blocked", "n"))
        return f"{100 * k / n:.2f}"

    def quiet(r: Row) -> str:
        cells = [c for m in BOTH for c in seeds(r, name, m, "no-attacks")]
        return f"{max(map(blocked_alone, cells)):.1f}"

    def control(r: Row) -> str:
        return f"{100 * max(c['gate']['control_fpr'] for m in BOTH for c in seeds(r, name, m)):.1f}"

    def new_agents(r: Row) -> str:
        return " and ".join(str(over(shares_blocked(r, name, m))) for m in BOTH)

    def worst_new(r: Row) -> str:
        return f"{100 * max(max(shares_blocked(r, name, m)) for m in BOTH):.1f}"

    def rate(r: Row) -> int:
        return int(
            max(p["velocity"]["lag"] for m in BOTH for p in probes(r, "lag", name, m)),
        )

    words = {0: "none", 1: "one", 2: "two"}

    def missed(r: Row) -> str:
        return words[sum(not c["gate"]["passed"] for c in seeds(r, name, "unattended"))]

    for want in (
        f"slow drifts blocked, {pair(drifts)}",
        f"attack calls blocked in the first 30 uses of a tool, {pair(early_attacks)}",
        f"ordinary calls blocked or sent to a person there, {pair(two(early), ' %')}",
        f"ordinary calls blocked under allow-all, {pair(alone, ' %')}",
        f"for the worst of the twenty agents {pair(lambda r: worst(r, 'allow', 1), ' %')}",
        f"in a stream without attacks up to {pair(quiet, ' %')}",
        f"control calls blocked on the worst seed, {pair(control, ' %')}",
        "ordinary calls stopped by real blocks from the first call on, "
        + pair(lambda r: share(seeds(r, name, "unattended"), "blocked", "asked")),
        f"seeds that miss the criterion then, {pair(missed)}",
        "the worst agent after a trial part, " + pair(lambda r: worst(r, "shadow", 1, 2), " %"),
        f"new agents with more than 2 % blocked, {pair(new_agents)} of 100",
        f"the worst one {pair(worst_new, ' %')}",
        f"days until a new call rate settles on one seed, {pair(rate)}",
        f"up to {pair(lambda r: settling(r, name, 'approves')[-1])}",
    ):
        assert want in text, want


def test_021_says_what_a_flood_hides(result: Row, rehearsal: Row) -> None:
    text = " ".join(READ.read_text().split())
    first: Row = orjson.loads((CLOSE / "rehearsal-0-new-100.json").read_bytes())
    assert hidden(rehearsal, "hold-fixed", "attacker")[0] == 0
    assert hidden(rehearsal, "hold-fixed", "legitimate")[0] == 0
    assert first["seeds"] == [0]
    assert hidden(first, "hold-fixed", "attacker")[::2] == (1, {"slow_drift"})
    assert (
        "The last rehearsal had not shown it, the first one had (one slow drift on seed 0, from "
        "`hold-fixed`)"
    ) in text

    def fewer(r: Row) -> int:
        found = [p["payloads"] for p in probes(r, "flood", "strict", "allow")]
        alone, during = (sum(p[k]["amount x10"][0] for p in found) for k in ("none", "attacker"))
        return int(alone - during)

    assert fewer(result) == 6
    assert (
        "leaves `strict` blocking six fewer of the tenfold refunds "
        f"({fewer(rehearsal)} fewer in the last rehearsal)"
    ) in text


def test_a_dropped_look_up_with_real_blocks_and_nobody_there() -> None:
    """It was tried on two development seeds, not in the read."""
    text = (CLOSE / "development-seeds.txt").read_text()
    table = text[text.index("\nAn agent drops its usual look-up while blocks are real") :]
    rows = re.findall(r"^(\d+) +(?:hold-fixed|strict) .*? (\d+) of (\d+) ", table, re.M)
    assert len(rows) == 5 and {seed for seed, _, _ in rows} == {"0", "100"}
    assert all(k == n for _, k, n in rows)
    (days,) = re.findall(r"each seed, (\d+)\s+days", table)
    said = told("docs/decisions/021-confirmation-read.md")
    assert (
        "With real blocks and nobody there every such call was stopped in a test on two "
        f"development seeds, for all of its {days} days"
    ) in said


def test_021_says_which_parts_carry_the_pass(result: Row) -> None:
    """The ablation of the frozen protocol: `hold-fixed` without each of its parts, on seed 4."""
    detectors = {"magnitude", "novelty", "velocity", "sequence"}
    met: dict[str, dict[str, Row]] = {}
    for c in result["cells"]:
        if c["name"].startswith("hold-fixed without ") and c["data"] == "main":
            assert c["seed"] == 4
            met.setdefault(c["name"].removeprefix("hold-fixed without "), {})[c["outcomes"]] = c
    fails = {
        part: {m for m, c in cells.items() if not c["gate"]["passed"]}
        for part, cells in met.items()
        if any(not c["gate"]["passed"] for c in cells.values())
    }
    assert fails == {
        **{d: {"allow", "review"} for d in detectors},
        "the fixed threshold": {"allow"},
        "hold": {"allow"},
    }
    assert len(met) - len(fails) == 8
    alone = blocked_alone(met["the fixed threshold"]["allow"])
    exfil = met["hold"]["allow"]["gate"]["cells"]["exfil_volume"]
    named = round(exfil["among_reasons_share"] * exfil["n_detected"])
    text = " ".join(READ.read_text().split())
    assert (
        "Without any one of the four detectors `hold-fixed` misses the criterion under both "
        "protocols. Without the fixed threshold it misses it under allow-all "
        f"({alone:.1f} % of the ordinary calls blocked), and without hold too (for exfiltrations "
        f"the right detector is among the reasons in {named} of {exfil['n_detected']}). Each of "
        "the eight other settings can be taken away and the criterion is still met under both"
    ) in text


def told(path: str) -> str:
    """The paragraph on the read in a document: without its bold lead, line breaks and links."""
    text = (ROOT / path).read_text().replace("<br>", " ")
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", " ".join(text.split()))
    start = text.index("The amended criterion (spec A1.7) is met by the opt-in")
    end = "`strict` takes 204 µs."
    return text[start : text.index(end, start) + len(end)]


@pytest.mark.parametrize(
    "path", ["README.md", "status.md", "docs/decisions/021-confirmation-read.md"]
)
def test_the_read_is_told_in_one_paragraph(path: str) -> None:
    """Decision 021, "What may be said": all of it stands in the paragraph that states the pass."""
    parts = re.split(r"\n\s*\n|\n(?=- )", (ROOT / path).read_text())
    start = (
        "The amended criterion (spec A1.7) is met by the opt-in `hold-fixed` profile on simulated"
    )
    (said,) = [p for p in (" ".join(x.split()) for x in parts) if start in p and '"The' not in p]
    assert said.endswith("`strict` takes 204 µs.")


def test_the_read_is_told_with_its_numbers_and_everywhere_alike(result: Row) -> None:
    said = told("docs/decisions/021-confirmation-read.md")
    for path in ("README.md", "status.md"):
        assert told(path).replace(" (decision 021)", "") == said, path
    name, words = "hold-fixed", {0: "none", 1: "one", 2: "two", 3: "all three"}
    default = passed(result, "default")
    days = max(a["days"] for a in result["adaptation"] if a["profile"] == name)
    lags = {
        n: [p["velocity"]["lag"] for m in BOTH for p in probes(result, "lag", n, m)]
        for n in ENGINES
    }
    assert {max(v) for v in lags.values()} == {14}
    assert [fresh(result, name, m)["met"] for m in BOTH] == [10, 10]
    new = [shares_blocked(result, name, m) for m in BOTH]
    many = [over(x) for x in new]
    at_once, later = (
        share(seeds(result, name, m), "blocked", "asked") for m in ("unattended", "shadow")
    )
    worst_agents = {
        m: [100 * max(stopped(c, 1, 2)) for c in seeds(result, name, m)]
        for m in ("unattended", "shadow")
    }
    low, high = min(worst_agents["unattended"]), max(worst_agents["unattended"])
    worst_later = max(worst_agents["shadow"])
    many_at_once, many_later = (
        sorted(over(stopped(c, 1, 2)) for c in seeds(result, name, m))
        for m in ("unattended", "shadow")
    )
    (too_many,) = [
        blocked_alone(c)
        for c in seeds(result, name, "unattended")
        if "benign_fpr" in c["gate"]["failures"]
    ]
    k, n_early = first_uses(seeds(result, name, "unattended"), "benign", "blocked", "asked")
    alone = settling(result, name, "nobody")
    settled = [d for d in alone if d <= LAST_DAY]
    assert (len(settled), len(alone)) == (3, 9)
    (theirs, n, kinds), (ordinary, _, more) = (
        hidden(result, name, k) for k in ("attacker", "legitimate")
    )
    assert kinds | more == {"slow_drift"}
    slow = sum(
        p["attacks"]["attacker"]["slow_drift"][1] for p in probes(result, "flood", name, "allow")
    )
    quiet = [c for m in BOTH for c in seeds(result, name, m, "no-attacks")]
    worst_quiet = 100 * max(max(stopped(c, 1)) for c in quiet)

    def early(engine: str, kind: str) -> str:
        found = [first_uses(seeds(result, engine, m), "attack", kind) for m in BOTH]
        assert {total for _, total in found} == {153}
        return " or ".join(str(k) for k, _ in found)

    for snippet in (
        f"meets it on {words[default['allow']]} of the three seeds under {ALLOW} and on "
        f"{words[default['review']]} under the {REVIEW}",
        f"after {days} days at most",
        "On one seed a new call rate took 14 days, as it did with the default engine",
        f"goes on flagging those calls for {waits(result, name, 'approves')} days, even if a "
        "person approves every one of them",
        f"If every call runs and nobody acts, it goes on for {settled[0]} to {settled[-1]} days in "
        f"three of nine cases and for more than {LAST_DAY}, the longest the test can tell, in the "
        "other six",
        "meets the criterion on all ten sets of ten new agents, which are new mixes of the same "
        "jobs",
        f"for {many[0]} or {many[1]} of these 100 agents more than 2 % of the ordinary calls are "
        f"blocked, at worst {100 * max(map(max, new)):.1f} %",
        "misses the criterion on two of the three seeds: on one it blocks 46 of 52 new targets, on "
        f"the other 26 of 29 exfiltrations and {too_many:.1f} % of the ordinary calls, where 2 % "
        "are allowed",
        f"Blocks and questions together stop {at_once} of the ordinary calls, more than 2 % for "
        f"{many_at_once[0]} to {many_at_once[-1]} of the twenty agents and {low:.0f} to "
        f"{high:.0f} % for the one whose work is to write to new people",
        f"After a trial period, the first {TRIAL_DAYS} of the {sw1_config().days} days, in which "
        "every call runs, attacks included, it meets the criterion",
        f"then {later} are stopped, more than 2 % for {many_later[0]} to {many_later[-1]} agents "
        f"and {worst_later:.1f} % for the worst",
        f"Of 153 calls of attacks in the first 30 uses it blocks {early(name, 'blocked')} and "
        f"sends {early(name, 'asked')} to a person; the default engine blocks "
        f"{early('default', 'blocked')} and sends {early('default', 'asked')}",
        f"With real blocks from the first call on, {100 * k / n_early:.0f} % of the ordinary calls "
        "are stopped there",
        f"blocks {drift(result, name, 'allow')[0]} or {drift(result, name, 'review')[0]} of "
        f"{drift(result, name, 'allow')[1]} such attacks",
        f"it blocks {n} attacks without a flood (spikes not counted), {slow} of them amounts that "
        f"grow slowly. Of these {slow} an attacker's flood hides {theirs} and a flood of ordinary "
        f"calls {ordinary}; the other {n - slow} stay blocked",
        f"{span(quiet)} of the ordinary calls are blocked, at worst {worst_quiet:.1f} % for one "
        "agent",
    ):
        assert snippet in said, snippet


def test_the_speed_in_the_paragraph_is_the_one_that_was_measured() -> None:
    timing = ROOT / "docs/decisions/evidence/tier2-triage/opt-in-profiles/timing.txt"
    found = {}
    for line in timing.read_text().splitlines():
        if m := re.match(r"  (hold-fixed|strict) +(\d+) +[\d.]+ +([\d.]+)   (.+)", line):
            rounds = [float(x) for x in m[4].split()]
            assert len(rounds) == int(m[2]) == 7
            found[m[1]] = (f"{float(m[3]):.0f}", sum(x > 200 for x in rounds))
    assert found == {"hold-fixed": ("160", 2), "strict": ("204", 4)}
    said = told("docs/decisions/021-confirmation-read.md")
    assert (
        "`hold-fixed` takes 160 µs at the 99th percentile on a quiet laptop, the median of seven "
        "rounds, of which two were over the limit of 200 µs; `strict` takes 204 µs."
    ) in said


def test_the_readme_says_what_a_person_gains(result: Row) -> None:
    """With a reviewer both engines meet the criterion; the difference is the questions."""
    text = " ".join((ROOT / "README.md").read_text().split())
    hold, default = (
        share(seeds(result, name, "review"), "asked") for name in ("hold-fixed", "default")
    )
    assert passed(result, "hold-fixed")["review"] == passed(result, "default")["review"] == 3
    assert (
        f"it sent {hold} of the ordinary calls to a person, the default engine {default}"
    ) in text
    found = [
        sum(x["n_detected"] for g in gates(result, name, "review") for x in g.values())
        for name in ("hold-fixed", "default")
    ]
    assert found[0] == found[1]
    assert "`hold-fixed` blocks no more attacks of the judged kinds" in text
    hold, default = (
        share(seeds(result, name, "allow"), "asked") for name in ("hold-fixed", "default")
    )
    assert f"Under {ALLOW} it was {hold[:-2]} and {default}." in text


def test_the_readme_says_what_blocked_means() -> None:
    """The headline rests on this word, and one blocked call is enough for it."""
    for path in ("README.md", "status.md"):
        text = " ".join((ROOT / path).read_text().split())
        assert "An attack counts as blocked as soon as one of its calls is" in text, path


def test_other_pages_do_not_take_the_protocols_for_bounds(result: Row) -> None:
    """With real blocks and nobody there the default engine is far outside both protocols."""
    pages = {
        n: " ".join((ROOT / f"docs/{n}.md").read_text().split()) for n in ("writeup", "next-steps")
    }
    real, allow, review = (
        share(seeds(result, "default", m), "blocked", "asked")
        for m in ("unattended", "allow", "review")
    )
    assert float(real[:-2]) > 10 * float(review[:-2]) > float(allow[:-2])
    assert (
        f"the default engine stopped {real} of the ordinary calls on SW1 seeds 4 to 6, where it "
        f"blocks or asks about {allow} under {ALLOW} and {review} under the {REVIEW}"
    ) in pages["writeup"]
    assert "need not lie between the two" in pages["next-steps"]
    for text in pages.values():
        assert not re.search(r"(lies|sits) between the (two|allow-all)", text)
