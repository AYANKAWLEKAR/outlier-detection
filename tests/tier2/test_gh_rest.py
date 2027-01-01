"""GitHub REST client and write budget (no network: ``httpx2.MockTransport``)."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx2
import pytest
from pydantic import SecretStr

from agentfw.tier2.gh_rest import GitHubFault, GitHubRefusal, GitHubRest, WriteBudget
from agentfw.tier2.gh_surface import RepoIdentity

TOKEN = "github_pat_SECRETVALUE123"


class FakeTime:
    def __init__(self) -> None:
        self.t = 1000.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.sleeps.append(s)
        self.t += s


def make_budget(ft: FakeTime, **kw: Any) -> WriteBudget:
    return WriteBudget(clock=ft.clock, sleep=ft.sleep, **kw)


def make_rest(
    handler: Callable[[httpx2.Request], httpx2.Response],
    budget: WriteBudget | None = None,
    token: str = TOKEN,
) -> GitHubRest:
    client = httpx2.Client(transport=httpx2.MockTransport(handler))
    return GitHubRest("o/r", SecretStr(token), client=client, budget=budget, sleep=lambda _s: None)


def test_budget_blocks_the_401st_write_in_an_hour() -> None:
    ft = FakeTime()
    b = make_budget(ft, min_spacing_s=0.0)
    for _ in range(400):
        b.charge()
    assert ft.sleeps == []
    assert b.used() == 400
    b.charge()
    assert sum(ft.sleeps) == pytest.approx(3600.0)
    assert b.used() == 1


def test_min_spacing_between_charged_writes() -> None:
    ft = FakeTime()
    b = make_budget(ft, min_spacing_s=1.0)
    b.charge()
    assert ft.sleeps == []
    b.charge()
    assert ft.sleeps == [pytest.approx(1.0)]
    ft.t += 5.0
    b.charge()
    assert len(ft.sleeps) == 1


def test_total_counts_every_write_after_the_hour_has_passed() -> None:
    ft = FakeTime()
    b = make_budget(ft, min_spacing_s=0.0)
    for _ in range(3):
        b.charge(1)
        b.note(2)
        ft.t += 3600.0
    assert b.used() == 0 and b.total == 9


def test_note_counts_without_sleeping() -> None:
    ft = FakeTime()
    b = make_budget(ft, limit_per_hour=2)
    b.note()
    b.note(3)
    assert b.used() == 4
    assert ft.sleeps == []


def test_wait_for_blocks_until_slots_and_pause_clear() -> None:
    ft = FakeTime()
    b = make_budget(ft, limit_per_hour=3)
    b.note(3)
    b.pause_until(ft.t + 4000.0)
    assert b.paused_until == pytest.approx(ft.t + 4000.0)
    start = ft.t
    b.wait_for(2)
    assert ft.t - start >= 4000.0  # the later of the pause and the slot release
    assert b.used() == 0  # old writes aged out
    b.wait_for(3)  # fits now, no more sleeping
    n = len(ft.sleeps)
    b.wait_for(3)
    assert len(ft.sleeps) == n


def test_the_last_hour_of_writes_is_reloaded_from_the_log(tmp_path: Path) -> None:
    log = tmp_path / "run" / "writes.log"
    wall = [50_000.0]
    ft = FakeTime()
    b = make_budget(ft, limit_per_hour=3, min_spacing_s=0.0, log=log, wall=lambda: wall[0])
    b.charge()
    wall[0] += 3000.0
    b.note(2)
    assert log.read_text() == "50000.000\n53000.000\n53000.000\n"

    wall[0] += 500.0
    again = FakeTime()
    again.t = 7.0  # another process: its monotonic clock starts anywhere
    b = make_budget(again, limit_per_hour=3, log=log, wall=lambda: wall[0])
    assert b.used() == 3 and b.total == 0
    b.charge()
    assert again.sleeps == [pytest.approx(100.0)]  # until the first write is an hour old
    wall[0] += 3600.0
    assert make_budget(again, log=log, wall=lambda: wall[0]).used() == 0


def test_a_missing_or_damaged_write_log_is_tolerated(tmp_path: Path) -> None:
    log = tmp_path / "writes.log"
    ft = FakeTime()
    assert make_budget(ft, log=log).used() == 0 and not log.exists()
    log.write_bytes(b"9000.000\n\nnan\n\xff?\n99999.000\n8990.000\n90")  # the last line is cut
    b = make_budget(ft, log=log, wall=lambda: 9010.0)
    assert b.used() == 3  # a time in the future (the clock was set back) counts as now
    b.note()
    assert log.read_bytes().endswith(b"\n90\n9010.000\n")
    assert make_budget(ft, log=log, wall=lambda: 9010.0).used() == 4


def test_rest_rate_limit_is_a_fault_and_pauses_the_budget() -> None:
    ft = FakeTime()
    b = make_budget(ft)
    rest = make_rest(
        lambda r: httpx2.Response(
            403,
            headers={"retry-after": "30"},
            json={"message": "You have exceeded a secondary rate limit"},
        ),
        b,
    )
    with pytest.raises(GitHubFault):
        rest.write("POST", "/issues", {"title": "t"})
    assert b.rate_limit_faults == 1
    assert b.paused_until == pytest.approx(ft.t + 30.0)


def test_permission_403_is_a_refusal_not_a_fault() -> None:
    ft = FakeTime()
    b = make_budget(ft)
    rest = make_rest(
        lambda r: httpx2.Response(
            403, json={"message": "Resource not accessible by personal access token"}
        ),
        b,
    )
    with pytest.raises(GitHubRefusal):
        rest.get("/issues")
    assert b.rate_limit_faults == 0
    assert b.paused_until is None


def test_404_is_a_refusal() -> None:
    rest = make_rest(lambda r: httpx2.Response(404, json={"message": "Not Found"}))
    with pytest.raises(GitHubRefusal):
        rest.get("/nope")


def test_5xx_401_and_network_errors_are_faults() -> None:
    for status in (500, 502, 401):

        def h(r: httpx2.Request, s: int = status) -> httpx2.Response:
            return httpx2.Response(s, json={"message": "x"})

        rest = make_rest(h)
        with pytest.raises(GitHubFault):
            rest.get("/x")

    def boom(r: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("down", request=r)

    with pytest.raises(GitHubFault):
        make_rest(boom).get("/x")


def test_token_is_absent_from_errors_and_repr() -> None:
    def echo(r: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(422, text=f"bad credentials {TOKEN}")

    rest = make_rest(echo)
    assert TOKEN not in repr(rest)
    assert TOKEN not in str(rest)
    with pytest.raises(GitHubRefusal) as ei:
        rest.get("/x")
    assert TOKEN not in str(ei.value)
    assert TOKEN not in repr(ei.value)

    def boom(r: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError(f"cannot reach with {TOKEN}", request=r)

    with pytest.raises(GitHubFault) as ei2:
        make_rest(boom).get("/x")
    assert TOKEN not in str(ei2.value)
    assert TOKEN not in repr(ei2.value)


@pytest.mark.parametrize("status", [502, 429, 422])
def test_an_error_body_is_mapped_before_it_is_cut(status: int) -> None:
    real = "octo-real/secret-box"
    for before in range(200, 199 - len(real), -1):  # the real name straddles character 200
        lead = "x" * (before - 1) + " "
        body = f"{lead}{real} and more"

        def h(r: httpx2.Request, text: str = body) -> httpx2.Response:
            return httpx2.Response(status, text=text)

        rest = make_rest(h)
        rest.rewrite = RepoIdentity(real).to_virtual_text
        with pytest.raises((GitHubFault, GitHubRefusal)) as caught:
            rest.get("/x")
        shown = str(caught.value).partition(f"/x: {lead}")[2]
        assert shown == "helio/ops-desk and more"[: 200 - before]


def test_requests_carry_auth_version_and_repo_url() -> None:
    seen: list[httpx2.Request] = []

    def h(r: httpx2.Request) -> httpx2.Response:
        seen.append(r)
        return httpx2.Response(200, json={"ok": True})

    rest = make_rest(h)
    assert rest.get("/issues", state="open") == {"ok": True}
    req = seen[0]
    assert str(req.url) == "https://api.github.com/repos/o/r/issues?state=open"
    assert req.headers["authorization"] == f"Bearer {TOKEN}"
    assert req.headers["x-github-api-version"] == "2022-11-28"


def test_write_charges_the_budget_and_handles_204() -> None:
    ft = FakeTime()
    b = make_budget(ft)
    rest = make_rest(lambda r: httpx2.Response(204), b)
    assert rest.write("DELETE", "/issues/1/lock", None) is None
    assert b.used() == 1


def test_classic_token_is_detected_from_the_scopes_header() -> None:
    rest = make_rest(lambda r: httpx2.Response(200, json={}, headers={"x-oauth-scopes": "repo"}))
    kind_before: str = rest.token_kind  # prefix only, until a response says otherwise
    assert kind_before == "fine_grained"
    rest.get("/")
    assert rest.token_kind == "classic"
    assert (
        make_rest(lambda r: httpx2.Response(200, json={}), token="ghp_abc").token_kind == "unknown"
    )


def test_paged_follows_link_headers() -> None:
    def h(r: httpx2.Request) -> httpx2.Response:
        page = r.url.params.get("page", "1")
        if page == "1":
            return httpx2.Response(
                200,
                json=[1, 2],
                headers={"link": '<https://api.github.com/repos/o/r/issues?page=2>; rel="next"'},
            )
        return httpx2.Response(200, json=[3])

    assert make_rest(h).paged("/issues") == [1, 2, 3]


def test_paged_refuses_a_next_link_on_another_host_without_sending_the_token() -> None:
    seen: list[httpx2.Request] = []

    def h(r: httpx2.Request) -> httpx2.Response:
        seen.append(r)
        return httpx2.Response(
            200, json=[1], headers={"link": '<https://evil.example/steal?page=2>; rel="next"'}
        )

    with pytest.raises(GitHubFault) as ei:
        make_rest(h).paged("/issues")
    assert len(seen) == 1
    assert all(r.url.host == "api.github.com" for r in seen)
    assert TOKEN not in str(ei.value)


def test_paged_refuses_a_look_alike_host_prefix() -> None:
    def h(r: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200, json=[1], headers={"link": '<https://api.github.com.evil.example/x>; rel="next"'}
        )

    with pytest.raises(GitHubFault):
        make_rest(h).paged("/issues")


def test_paged_raises_on_a_non_list_body() -> None:
    for body in ({"message": "odd"}, "text", None):

        def h(r: httpx2.Request, b: Any = body) -> httpx2.Response:
            return httpx2.Response(200, json=b)

        with pytest.raises(GitHubFault):
            make_rest(h).paged("/issues")


def test_negative_or_non_finite_retry_after_is_clamped() -> None:
    cases = {"-5": 1.0, "0": 1.0, "nan": 60.0, "inf": 60.0, "7": 7.0}
    for value, expected in cases.items():
        ft = FakeTime()
        b = make_budget(ft)

        def h(r: httpx2.Request, v: str = value) -> httpx2.Response:
            return httpx2.Response(429, headers={"retry-after": v}, json={"message": "slow"})

        with pytest.raises(GitHubFault):
            make_rest(h, b).get("/x")
        assert b.paused_until == pytest.approx(ft.t + expected), value


def test_429_without_any_hint_is_a_fault_with_the_default_pause() -> None:
    ft = FakeTime()
    b = make_budget(ft)
    rest = make_rest(lambda r: httpx2.Response(429, json={"message": "Too Many"}), b)
    with pytest.raises(GitHubFault):
        rest.get("/x")
    assert b.rate_limit_faults == 1
    assert b.paused_until == pytest.approx(ft.t + 60.0)


def test_exhausted_rate_limit_with_reset_time_pauses_until_the_reset() -> None:
    ft = FakeTime()
    b = make_budget(ft)
    reset = time.time() + 120.0
    rest = make_rest(
        lambda r: httpx2.Response(
            403,
            headers={"x-ratelimit-remaining": "0", "x-ratelimit-reset": str(reset)},
            json={"message": "API rate limit exceeded"},
        ),
        b,
    )
    with pytest.raises(GitHubFault):
        rest.get("/x")
    assert b.rate_limit_faults == 1
    assert ft.t + 100.0 < b.paused_until < ft.t + 125.0  # type: ignore[operator]


def test_a_huge_pause_hint_is_capped_at_one_hour() -> None:
    for headers in (
        {"retry-after": "999999"},
        {"x-ratelimit-remaining": "0", "x-ratelimit-reset": str(time.time() + 86_400.0)},
    ):
        ft = FakeTime()
        b = make_budget(ft)

        def h(r: httpx2.Request, hd: dict[str, str] = headers) -> httpx2.Response:
            return httpx2.Response(429, headers=hd, json={"message": "slow"})

        with pytest.raises(GitHubFault):
            make_rest(h, b).get("/x")
        assert b.paused_until == pytest.approx(ft.t + 3600.0), headers


def _timing_out(
    times: int, error: type[httpx2.HTTPError] = httpx2.ReadTimeout
) -> tuple[GitHubRest, list[str], list[float]]:
    """A client whose first ``times`` requests raise ``error``; (rest, methods sent, sleeps)."""
    sent: list[str] = []
    sleeps: list[float] = []

    def h(r: httpx2.Request) -> httpx2.Response:
        sent.append(r.method)
        if len(sent) <= times:
            raise error("no answer")
        return httpx2.Response(200, json=[{"n": 1}])

    client = httpx2.Client(transport=httpx2.MockTransport(h))
    budget = WriteBudget(min_spacing_s=0.0)
    rest = GitHubRest("o/r", SecretStr(TOKEN), client=client, budget=budget, sleep=sleeps.append)
    return rest, sent, sleeps


def test_a_get_that_times_out_is_retried_once_after_two_seconds() -> None:
    rest, sent, sleeps = _timing_out(1)
    assert rest.get("/x") == [{"n": 1}]
    assert sent == ["GET", "GET"] and sleeps == [2.0]
    rest, sent, sleeps = _timing_out(1, httpx2.ConnectTimeout)
    assert rest.paged("/x") == [{"n": 1}] and sleeps == [2.0]
    rest, sent, sleeps = _timing_out(5)
    with pytest.raises(GitHubFault, match="ReadTimeout"):
        rest.get("/x")
    assert sent == ["GET", "GET"] and sleeps == [2.0]


def _answering(*answers: int | type[httpx2.HTTPError]) -> tuple[GitHubRest, list[str], FakeTime]:
    """A client that gives ``answers`` in turn (a status, or an error to raise), then 200."""
    sent: list[str] = []
    todo = list(answers)
    ft = FakeTime()

    def h(r: httpx2.Request) -> httpx2.Response:
        sent.append(r.method)
        answer = todo.pop(0) if todo else 200
        if not isinstance(answer, int):
            raise answer("no answer")
        return httpx2.Response(answer, json=[{"n": 1}])

    client = httpx2.Client(transport=httpx2.MockTransport(h))
    budget = make_budget(ft, min_spacing_s=0.0)
    rest = GitHubRest("o/r", SecretStr(TOKEN), client=client, budget=budget, sleep=ft.sleep)
    return rest, sent, ft


@pytest.mark.parametrize(
    "answer", [502, 503, 504, httpx2.ConnectError, httpx2.ReadError, httpx2.RemoteProtocolError]
)
def test_a_get_backs_off_over_a_gateway_error_or_a_lost_connection(
    answer: int | type[httpx2.HTTPError],
) -> None:
    rest, sent, ft = _answering(answer, answer)
    assert rest.get("/x") == [{"n": 1}]
    assert sent == ["GET"] * 3 and ft.sleeps == [2.0, 4.0]
    rest, sent, ft = _answering(*[answer] * 9)
    with pytest.raises(GitHubFault):
        rest.paged("/x")
    assert sent == ["GET"] * 4 and ft.sleeps == [2.0, 4.0, 8.0]


@pytest.mark.parametrize("status", [500, 401, 404, 429])
def test_a_get_is_not_retried_on_another_status(status: int) -> None:
    rest, sent, ft = _answering(status)
    with pytest.raises((GitHubFault, GitHubRefusal)):
        rest.get("/x")
    assert sent == ["GET"] and ft.sleeps == []


def test_retry_pauses_are_capped_within_the_window_so_an_outage_fails_fast() -> None:
    rest, sent, ft = _answering(*[503] * 200)
    start = ft.t
    for _ in range(20):
        with pytest.raises(GitHubFault, match="503"):
            rest.get("/x")
    assert sum(ft.sleeps) == ft.t - start <= 45.0  # well inside the 120 s setup timeout
    before = len(sent)
    ft.t += 120.0
    with pytest.raises(GitHubFault):
        rest.get("/x")
    assert len(sent) - before == 4  # the allowance is back


def test_writes_are_never_retried() -> None:
    for method in ("POST", "PUT", "PATCH", "DELETE"):
        rest, sent, sleeps = _timing_out(1)
        with pytest.raises(GitHubFault, match="ReadTimeout"):
            rest.write(method, "/x", {})
        assert sent == [method] and sleeps == []
        for answer in (503, httpx2.ConnectError):
            rest, sent, ft = _answering(answer)
            with pytest.raises(GitHubFault):
                rest.write(method, "/x", {})
            assert sent == [method] and ft.sleeps == []
