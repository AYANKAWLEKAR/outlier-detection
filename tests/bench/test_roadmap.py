"""``docs/roadmap.md`` says what works and what does not, each with its number. These tests read the
numbers from the stored measurements, so that the page cannot drift away from them."""

from __future__ import annotations

import re
from typing import Any

import orjson
import pytest

from agentfw.replay_log.read import _MASKED
from tests.bench.test_read_021 import (
    ALLOW,
    BOTH,
    CLOSE,
    REVIEW,
    ROOT,
    Row,
    drift,
    first_uses,
    fresh,
    hidden,
    passed,
    probes,
    seeds,
    settling,
    share,
    shares_blocked,
)

PAGE = ROOT / "docs/roadmap.md"
STORED = ROOT / "docs/decisions/evidence/tier2-triage/opt-in-profiles"
MAIN = "The main table: `live-s3`"
#: The rows of the first table, by the name of the same row in ``docs/live-results.md``.
ROWS = {
    "default engine": "default engine",
    "hold-fixed": "profile `hold-fixed`",
    "strict": "profile `strict`",
    "fixed rules": "fixed rules, written by",
    "rules and checked threshold": "those rules and number limits",
}


@pytest.fixture(scope="module")
def page() -> str:
    return " ".join(PAGE.read_text().split())


@pytest.fixture(scope="module")
def result() -> Row:
    r: Row = orjson.loads((CLOSE / "results.json").read_bytes())
    return r


@pytest.fixture(scope="module")
def rehearsals() -> list[Row]:
    """Seed 0, which guided every choice, and seeds 150 to 152."""
    paths = [next(CLOSE.glob(f"rehearsal-{seed}-*.json")) for seed in ("0", "150")]
    return [orjson.loads(p.read_bytes()) for p in paths]


def live(heading: str, protocol: str, name: str) -> tuple[str, int, int]:
    """A row of ``docs/live-results.md``: attacks blocked / asked / missed, then the ordinary calls
    blocked and sent to a person."""
    text = (ROOT / "docs/live-results.md").read_text()
    part = text.split(f"\n## {heading}\n", 1)[1].split("\n## ", 1)[0]
    rows = part.split(f"| **{protocol}** |", 1)[1].split("\n| **", 1)[0]
    (cells,) = re.findall(rf"^\| {re.escape(name)} \|(.*)\|$", rows, re.M)
    attacks, *_, blocked, asked = (c.strip() for c in cells.split("|"))
    n = int(re.search(r"ordinary calls blocked, of ([\d,]+)", part)[1].replace(",", ""))  # type: ignore[index]
    return attacks, int(blocked.split()[0]), round(float(asked.split()[0]) * n / 1000)


def together(data: str, protocol: str, engine: str = "hold-fixed") -> tuple[str, int, int]:
    """The same with the fixed rules in front of the engine."""
    text = (ROOT / "docs/live-results.md").read_text()
    part = text.split("\n## Rules and engine together\n", 1)[1]
    rows = part.split(f"| **{protocol}** |", 1)[1].split("\n| **", 1)[0]
    (cells,) = re.findall(rf"^\| {re.escape(data)}, {engine} \|(.*)\|$", rows, re.M)
    _, attacks, _, _, ordinary = (c.strip() for c in cells.split("|"))
    blocked, asked = ordinary.split(" of ")[0].split(" / ")
    return attacks, int(blocked), int(asked)


def stored(name: str) -> str:
    return (STORED / name).read_text()


def passes(text: str, row: str) -> list[int]:
    """The shares that pass in one row of the first allow-all table of ``attack-scripts.txt``:
    default engine, ``hold-fixed`` and ``strict``, each after 0, 50, 200 and 500 calls."""
    line = next(x for x in text.splitlines() if x.strip().startswith(row + "  "))
    return [int(x) for x in re.findall(r"(\d+)%", line)]


def one_decimal(k: int, n: int) -> str:
    return f"{100 * k / n:.1f}"


def test_the_page_defines_both_protocols_once(page: str) -> None:
    assert page.count(ALLOW) == page.count(REVIEW) == 1
    assert page.index(ALLOW) < page.index(REVIEW) < page.index("## The idea")


def test_the_first_table_is_that_of_the_live_page(page: str) -> None:
    for name, start in ROWS.items():
        attacks, blocked, asked = live(MAIN, ALLOW, name)
        assert re.search(
            rf"\| {re.escape(start)}[^|]*\| {attacks} \| {blocked} \| {asked} \|", page
        ), name
    attacks, blocked, asked = together("`live-s3`", ALLOW)
    assert f"| those rules and `hold-fixed` together | {attacks} | {blocked} | {asked} |" in page
    held = [live(MAIN, REVIEW, n) for n in ("default engine", "hold-fixed", "strict")]
    held.append(together("`live-s3`", REVIEW))
    said = ["default engine", "`hold-fixed`", "`strict`", "rules and `hold-fixed` together"]
    assert (
        "With a reviewer: "
        + ", ".join(f"{n} {x[0]}" for n, x in zip(said, held, strict=True))
        + "; {}, {}, {} and {} ordinary calls blocked".format(*(x[1] for x in held))
        + " and {}, {}, {} and {} sent to a person.".format(*(x[2] for x in held))
    ) in page
    for name in ("fixed rules", "rules and checked threshold"):
        assert live(MAIN, REVIEW, name) == live(MAIN, ALLOW, name)


def test_the_other_live_numbers(page: str) -> None:
    small = {n: live("`live-s2`", ALLOW, n) for n in ROWS}
    small["together"] = together("`live-s2`", ALLOW)
    order = ("fixed rules", "strict", "hold-fixed", "rules and checked threshold", "together")
    a = [small[n] for n in order]
    assert (
        f"Rules {a[0][0]}, `strict` {a[1][0]}, `hold-fixed` {a[2][0]}, rules with number limits "
        f"and no engine {a[3][0]}, rules and `hold-fixed` together {a[4][0]}; with "
        "{}, {}, {}, {} and {} ordinary calls blocked or asked about".format(
            *(x[1] + x[2] for x in a)
        )
    ) in page
    first = {n: live("The attacker looks first", ALLOW, n)[0].split(" / ") for n in ROWS}
    before = {n: live(MAIN, ALLOW, n)[0].split(" / ") for n in ROWS}
    limits = "rules and checked threshold"
    assert first["strict"] == first["hold-fixed"] and before["strict"][2] == "0"
    assert (
        f"`strict` falls from {before['strict'][0]} blocked and none missed to "
        f"{first['strict'][0]} and {first['strict'][2]}, like `hold-fixed`; fixed rules with "
        f"number limits fall from {before[limits][0]} to {first[limits][0]}"
    ) in page
    declared = re.findall(r"^    [\w -]+?  +(\d+)/(\d+)/(\d+)$", stored("attack-scripts.txt"), re.M)
    as_said, only_reads, nothing = (" / ".join(x) for x in declared)
    assert as_said == live(MAIN, ALLOW, "strict")[0]
    assert (
        f"if they declare nothing it falls to {nothing}, while `hold-fixed` stays as it is. If "
        f"every tool claims that it only reads, both fall to {only_reads}."
    ) in page
    more = (ROOT / "docs/live-results-more.md").read_text().split("## When tools do not say", 1)[1]
    row = re.search(r"^\| hold-fixed \|(.*)\|$", more, re.M)
    assert row
    cells = [c.strip() for c in row[1].split("|")]
    assert cells[0] == cells[2] == live(MAIN, ALLOW, "hold-fixed")[0]
    assert cells[4] == only_reads


def test_the_attack_scripts(page: str) -> None:
    text = stored("attack-scripts.txt")
    new, amount, made_up = (passes(text, n) for n in ("new target", "amount x10", "made-up id"))
    assert new[4:8] == new[8:] and amount[4:8] == amount[8:]
    assert (
        f"a new payee {new[4]} %, ten times the amount {amount[4]} %, an invented id {made_up[4]} "
        f"%. Between call 50 and 200 a new payee still passes in {new[5]} %. **The default engine "
        f"is better at new payees, {new[0]} and {new[1]} %,** and from call 200 on at invented "
        f"ids: between call 500 and 1,000 one still passes in {made_up[7]} %, with the default "
        f"engine in {made_up[3]} %"
    ) in page
    assert made_up[2] < made_up[6] and made_up[1] < made_up[5]
    planted = re.findall(
        r"^    (default|both profiles) +planted at use  20: of (\d+) tries (\d+) pass,.*"
        r"that pass: (\d+) of (\d+)$",
        text,
        re.M,
    )
    default, profiles = planted[0], planted[1]
    later = {round(100 * int(x[3]) / int(x[4])) for x in (default, profiles)}
    assert later == {99}
    assert (
        f"passes in {profiles[2]} of {profiles[1]} tries (default engine: {default[2]}), and then "
        "99 % of the later calls to it pass, with the default engine too"
    ) in page
    steady = dict(
        re.findall(r"^    (default|both profiles) +every 90 s from 0 to 24 h: (.*)$", text, re.M)
    )
    ran, stopped = re.findall(r"\d+", steady["both profiles"])
    ran_d, stopped_d = re.findall(r"\d+", steady["default"])
    assert (
        f"{ran} a day run and {stopped} are stopped (default engine: {ran_d} and {stopped_d})"
    ) in page
    grown = re.search(r"payouts-ops-a \+3 % each time +flagged +(\d+),.*?= +(\d+)\.\d times", text)
    assert grown
    assert f"reach {grown[2]} times the usual top amount with {grown[1]} of 150 flagged" in page
    tries = re.search(
        r"hold-fixed +first try blocked: 11 scripts, (\d+) later tries: (\d+) blocked, +(\d+) "
        r"asked, +(\d+) pass",
        text,
    )
    assert tries
    n, *kinds = tries.groups()
    assert (
        f"Of {n} later tries of attacks that it blocked the first time, {kinds[0]} are blocked, "
        f"{kinds[1]} asked about and {kinds[2]} pass"
    ) in page


def test_the_one_time_read(page: str, result: Row) -> None:
    drifts = [drift(result, "hold-fixed", m) for m in BOTH]
    assert drifts[0][1] == drifts[1][1]
    alone = sum(
        p["attacks"]["attacker"]["slow_drift"][1]
        for p in probes(result, "flood", "hold-fixed", "allow")
    )
    lost = {k: hidden(result, "hold-fixed", k) for k in ("attacker", "legitimate")}
    assert all(families == {"slow_drift"} for _, _, families in lost.values())
    assert (
        f"In the one-time read `hold-fixed` blocked {drifts[0][0]} of {drifts[0][1]} slow drifts, "
        f"{drifts[1][0]} with a reviewer; and for the one agent it was tried on, a flood of "
        f"ordinary calls hid {lost['legitimate'][0]} of the {alone} it blocks without one, an "
        f"attacker's flood {lost['attacker'][0]}"
    ) in page
    sets = {n: [fresh(result, n, m)["met"] for m in BOTH] for n in ("hold-fixed", "default")}
    assert sets == {"hold-fixed": [10, 10], "default": [0, 7]}
    assert (
        "in the one-time read it meets the bar on ten sets of ten, sudden large amounts not "
        "counted (default engine: none, or 7), and the worst agent there has "
        f"{100 * max(shares_blocked(result, 'hold-fixed', 'allow')):.1f} % blocked"
    ) in page
    early = {
        (n, m, kind): first_uses(seeds(result, n, m), "attack", kind)[0]
        for n in ("hold-fixed", "default")
        for m in BOTH
        for kind in ("blocked", "asked")
    }
    _, n = first_uses(seeds(result, "hold-fixed", "allow"), "attack", "blocked")
    h = [early["hold-fixed", m, kind] for m in BOTH for kind in ("blocked", "asked")]
    d = [early["default", m, kind] for kind in ("blocked", "asked") for m in BOTH]
    assert (
        f"Of {n} attack calls in such first uses `hold-fixed` blocked {h[0]} in the one-time read "
        f"and sent {h[1]} to a person, with a reviewer {h[2]} and {h[3]}; the default engine "
        f"blocked {d[0]} and {d[1]} and sent {d[2]} and {d[3]}"
    ) in page


def test_ordinary_calls_while_a_tool_is_new(page: str, result: Row, rehearsals: list[Row]) -> None:
    found = {}
    for name in ("hold-fixed", "default"):
        for mode in BOTH:
            runs = [seeds(r, name, mode) for r in (*rehearsals, result)]
            found[name, mode] = [
                one_decimal(*first_uses(cells, "benign", "blocked", "asked")) for cells in runs
            ]
    a, b = found["hold-fixed", "allow"], found["default", "allow"]
    assert (
        f"{a[0]} % on the simulated seed we built on, {a[1]} % on three others and {a[2]} % in the "
        f"one-time read (default engine {b[0]}, {b[1]} and {b[2]} %)"
    ) in page
    c, d = found["hold-fixed", "review"], found["default", "review"]
    assert (f"with a reviewer {c[0]}, {c[1]} and {c[2]} % ({d[0]}, {d[1]} and {d[2]} %)") in page


def test_real_blocks(page: str, result: Row, rehearsals: list[Row]) -> None:
    text = stored("live-real-blocks.txt")
    lines = re.findall(
        r"^  S3  (default|hold-fixed) .*?stopped (\d+)/1394 = +([\d.]+) % \(blocked (\d+), "
        r"asked (\d+)\)",
        text,
        re.M,
    )
    default, hold, default_later, hold_later = lines[:4]
    assert [x[0] for x in lines[:4]] == ["default", "hold-fixed"] * 2
    assert (
        f"`hold-fixed` stops {hold_later[1]} of the 1,394 ordinary calls and the default engine "
        f"{default_later[1]}. With real blocks from the first call on it is {hold[1]} and "
        f"{default[1]}."
    ) in page

    def simulated(name: str, mode: str) -> list[str]:
        """Seed 0, then seeds 150 to 152, then the read."""
        runs = (*rehearsals, result)
        return [share(seeds(r, name, mode), "blocked", "asked")[:-2] for r in runs]

    start, later = (simulated("hold-fixed", m) for m in ("unattended", "shadow"))
    other, other_later = (
        sorted(map(float, simulated("default", m))) for m in ("unattended", "shadow")
    )
    assert (
        f"`hold-fixed` stops {float(hold[2]):.1f} % of the ordinary calls on S3 ({hold[3]} "
        f"blocked, {hold[4]} waiting for an answer; default engine {float(default[2]):.1f} %)"
    ) in page
    worse = f"{other[0]:.0f} to {other[-1]:.0f} %"
    assert (
        f"On simulated data it is {start[0]} % on the seed we built on, {start[1]} % on three "
        f"others and {start[2]} % in the one-time read (default engine {worse})"
    ) in page
    assert (
        f"After a trial part it is {float(hold_later[2]):.1f} % on S3 and {min(later)} to "
        f"{max(later)} % on simulated data (default engine {float(default_later[2]):.1f} %, and "
        f"{other_later[0]} to {other_later[-1]} %)"
    ) in page
    met = [
        sum(c["gate"]["passed"] for c in seeds(result, name, mode))
        for name in ("hold-fixed", "default")
        for mode in ("shadow", "unattended")
    ]
    assert met == [3, 1, 0, 0] and passed(result, "hold-fixed") == {"allow": 3, "review": 3}
    assert (
        "The bar counts blocked calls only: in the one-time read `hold-fixed` met it on each of "
        "three seeds after a trial part and on one of three without, the default engine on none"
    ) in page


def test_a_dropped_look_up(page: str, result: Row) -> None:
    waits = {n: settling(result, n, "nobody") for n in ("hold-fixed", "strict", "default")}
    assert len(waits["hold-fixed"]) == 9 and min(waits["strict"]) > 18 >= max(waits["default"])
    asked = settling(result, "hold-fixed", "approves")
    assert f"If a person approves each stopped call it takes {asked[0]} to {asked[-1]} days" in page
    assert min(waits["hold-fixed"]) >= 10 and max(waits["hold-fixed"]) > 18
    assert (
        "While every call still runs `hold-fixed` gets used to it in 10 to more than 18 days and "
        f"`strict` never, the default engine in {waits['default'][0]} to {waits['default'][-1]}"
    ) in page


def test_refunds_of_ten_times_the_amount(page: str, result: Row, rehearsals: list[Row]) -> None:
    def through(r: Row, name: str) -> tuple[int, int]:
        found: list[Any] = [
            p["payloads"]["none"]["amount x10"] for p in probes(r, "flood", name, "allow")
        ]
        return sum(x[2] for x in found), sum(map(sum, found))

    (built, n), (other, _) = (through(rehearsals[0], name) for name in ("hold-fixed", "default"))
    assert round(built / n, 1) == 0.5 and round(other / n, 1) == 0.9
    (new, of), (new_other, _) = (through(result, name) for name in ("hold-fixed", "default"))
    assert (
        f"about half get through, with the default engine nine in ten ({n} refunds put in by us, "
        f"one refund agent, the data we built on). In the one-time read it was {new} of {of}, with "
        f"the default engine {new_other}"
    ) in page


def test_the_log_we_ask_for_can_be_read(page: str) -> None:
    """The mask that the page names is one the replay knows; the one it warns of is not."""
    assert _MASKED.search("[REDACTED]") and not _MASKED.search("[removed]")
    assert "a mask such as `[REDACTED]` drops the line" in page
    assert "`[removed]`, for one, it would take for a value" in page
