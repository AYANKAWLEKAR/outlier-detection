"""The new agents: valid worlds, drawn from the seed alone, inside the stated ranges."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentfw.bench import new_agents
from agentfw.bench.new_agents import draw, write_agents
from agentfw.synth.load import load_catalog, load_personas, load_tasks, validate_world
from agentfw.synth.schema import Persona

SEEDS = range(100, 140)  # 4 to 9 are for the confirmation read


@pytest.fixture(scope="module")
def drawn() -> list[Persona]:
    return [p for s in SEEDS for p in draw(s)]


def test_every_draw_is_a_valid_world_of_ten_new_agents() -> None:
    catalog, tasks = load_catalog(), load_tasks()
    known = {p.agent_id for p in load_personas()}
    for seed in SEEDS:
        agents = draw(seed)
        assert len({a.agent_id for a in agents} - known) == 10
        validate_world(catalog, agents, tasks)


def test_the_seed_decides_the_draw() -> None:
    assert draw(100) == draw(100)
    a, b = draw(100), draw(101)
    assert [p.tasks for p in a] != [p.tasks for p in b]
    assert not {p.agent_id for p in a} & {p.agent_id for p in b}


def test_the_files_are_read_back_as_drawn(tmp_path: Path) -> None:
    assert write_agents(100, tmp_path / "a") == tmp_path / "a"
    assert sorted(load_personas(tmp_path / "a"), key=lambda p: p.agent_id) == draw(100)
    write_agents(100, tmp_path / "a")  # a second time, as after a run that broke off
    (tmp_path / "a" / "someone-else.yaml").write_text("agent_id: someone-else")
    with pytest.raises(ValueError, match="someone-else"):  # the generator would take it as well
        write_agents(100, tmp_path / "a")


def test_every_parameter_stays_in_the_range_of_the_twenty(drawn: list[Persona]) -> None:
    """The ranges are those of the 20 SW1 agents, so the new ones are new, not stranger."""
    twenty = load_personas()

    def span(what: str, of: list[Persona]) -> tuple[float, float]:
        return min(_all(of, what)), max(_all(of, what))

    for what in ("rate", "skip", "retry", "abandon", "dropout", "flow", "pool", "pool_s"):
        (lo, hi), (a, b) = span(what, twenty), span(what, drawn)
        assert lo <= a and b <= hi, what
    for what in ("refund_mu", "refund_sigma", "domains", "domains_s", "recipients"):
        (lo, hi), (a, b) = span(what, twenty), span(what, drawn)
        assert lo <= a and b <= hi, what
    few = [n for n in _all(twenty, "recipients") if n < 20]
    assert max(few) < max(_all(twenty, "recipients")), "no agent mails a list: nothing to leave out"
    assert max(_all(drawn, "recipients")) <= max(few)


def _all(of: list[Persona], what: str) -> list[float]:
    return [v for p in of for v in _values(p, what)]


def _values(p: Persona, what: str) -> list[float]:
    f = p.fields
    refund = f.get("stripe.create_refund.amount")
    domains = f.get("mail.send_email.to.__domain__")
    to = f.get("mail.send_email.to.__len__")
    found: dict[str, list[float | None]] = {
        "rate": [p.session_rate.lam],
        "skip": [p.noise.skip_lookup],
        "retry": [p.noise.retry],
        "abandon": [p.noise.abandon],
        "dropout": [p.noise.arg_dropout],
        "flow": [p.id_flow_rate],
        "pool": [float(s.size) for s in p.id_pools.values()],
        "pool_s": [s.s for s in p.id_pools.values()],
        "refund_mu": [refund.mu] if refund else [],
        "refund_sigma": [refund.sigma] if refund else [],
        "domains": [float(domains.vocab_size or 0)] if domains else [],
        "domains_s": [domains.s] if domains else [],
        "recipients": [to.lam] if to else [],
    }
    return [v for v in found[what] if v is not None]


def test_the_draws_cover_every_ordinary_job_and_no_scheduled_one(drawn: list[Persona]) -> None:
    jobs = {t.name for p in drawn for t in p.tasks}
    assert jobs == set(load_tasks()) - {new_agents.QUARTER_END_TASK}
    assert all(2 <= len(p.tasks) <= 5 for p in drawn)
