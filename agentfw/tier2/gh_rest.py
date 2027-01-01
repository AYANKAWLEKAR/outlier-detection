"""GitHub REST client for the Tier-2 sandbox repository, and the shared write budget.

Faults (network, 5xx, 401, rate limits) are retryable infrastructure trouble; refusals
(every other 4xx) are the server saying no. The token never appears in a message or repr.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import httpx2
from pydantic import SecretStr

API = "https://api.github.com"
API_VERSION = "2022-11-28"
WINDOW_S = 3600.0
DEFAULT_PAUSE_S = 60.0
MAX_PAUSE_S = 3600.0
READ_BACKOFF_S = (2.0, 4.0, 8.0)
"""Pauses before the retries of a GET that met a gateway error or lost its connection. One that
timed out is tried once more only: each further attempt could cost a whole client timeout."""
READ_BACKOFF_CAP_S = 45.0
READ_BACKOFF_WINDOW_S = 120.0
"""At most ``READ_BACKOFF_CAP_S`` of these pauses in any such window, whatever the number of
requests: in an outage a cleanup's many reads must not outlast the collector's setup timeout."""
RETRY_STATUS = frozenset({502, 503, 504})


class GitHubFault(Exception):
    """Network error, 5xx, 401, or a rate-limit answer."""


class GitHubRefusal(Exception):
    """A 4xx that is not a rate limit (404, 422, 403 permission, ...)."""


class WriteBudget:
    """Sliding one-hour write counter shared by REST writes and the agent's MCP writes.

    With ``log``, every write also appends its wall-clock time (one number per line, nothing
    else) to that file, and a new budget starts with the last hour found there: GitHub goes on
    counting across a restart. Waiting and spacing use the monotonic ``clock`` throughout."""

    def __init__(
        self,
        limit_per_hour: int = 400,
        min_spacing_s: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        *,
        log: Path | None = None,
        wall: Callable[[], float] = time.time,
    ) -> None:
        self.limit_per_hour = limit_per_hour
        self.min_spacing_s = min_spacing_s
        self._clock = clock
        self._sleep = sleep
        self._stamps: deque[float] = deque()
        self._last_charge: float | None = None
        self.paused_until: float | None = None
        self.rate_limit_faults = 0
        self.total = 0
        """Every write this budget counted; ``used`` forgets those older than an hour, and
        includes those loaded from ``log``."""
        self._log = log
        self._wall = wall
        self._torn = False
        if log is not None and log.exists():
            self._load(log.read_bytes())

    def _load(self, data: bytes) -> None:
        """Take over the last hour's writes. A line that is not a number is skipped, and so is a
        last line without its newline (cut short, its number cannot be trusted)."""
        self._torn = bool(data) and not data.endswith(b"\n")
        now, wall = self._clock(), self._wall()
        ages: list[float] = []
        for line in data.split(b"\n")[:-1]:
            try:
                age = max(wall - float(line), 0.0)  # a clock set back: count it as just made
            except ValueError:
                continue
            if age < WINDOW_S:
                ages.append(age)
        self._stamps.extend(now - age for age in sorted(ages, reverse=True))

    def now(self) -> float:
        return self._clock()

    def _prune(self, now: float) -> None:
        while self._stamps and self._stamps[0] <= now - WINDOW_S:
            self._stamps.popleft()

    def _record(self, n: int) -> None:
        now = self._clock()
        self._stamps.extend([now] * n)
        self.total += n
        if self._log is not None and n > 0:
            self._log.parent.mkdir(parents=True, exist_ok=True)
            with self._log.open("a") as f:
                f.write("\n" * self._torn + f"{self._wall():.3f}\n" * n)
            self._torn = False

    def used(self) -> int:
        self._prune(self._clock())
        return len(self._stamps)

    def pause_until(self, t: float) -> None:
        if self.paused_until is None or t > self.paused_until:
            self.paused_until = t

    def wait_for(self, n: int) -> None:
        """Block until ``n`` slots are free and any pause has passed."""
        if n > self.limit_per_hour:
            raise ValueError(f"cannot wait for {n} slots with a limit of {self.limit_per_hour}")
        while True:
            now = self._clock()
            if self.paused_until is not None:
                if now < self.paused_until:
                    self._sleep(self.paused_until - now)
                    continue
                self.paused_until = None
            self._prune(now)
            excess = len(self._stamps) + n - self.limit_per_hour
            if excess > 0:
                release = self._stamps[excess - 1] + WINDOW_S
                self._sleep(max(release - now, 0.0))
                continue
            return

    def charge(self, n: int = 1) -> None:
        """Wait for ``n`` slots and the minimum spacing, then count them."""
        self.wait_for(n)
        if self._last_charge is not None:
            gap = self._last_charge + self.min_spacing_s - self._clock()
            if gap > 0:
                self._sleep(gap)
        self._record(n)
        self._last_charge = self._clock()

    def note(self, n: int = 1) -> None:
        """Count ``n`` writes made elsewhere; never sleeps."""
        self._record(n)


def _names_rate_limit(resp: httpx2.Response) -> bool:
    h = resp.headers
    if "retry-after" in h or h.get("x-ratelimit-remaining") == "0":
        return True
    text = resp.text.lower()
    return "rate limit" in text or "abuse" in text


def _clamp(seconds: float) -> float:
    """A pause of one second to one hour; a non-finite hint falls back to the default pause."""
    return min(max(seconds, 1.0), MAX_PAUSE_S) if math.isfinite(seconds) else DEFAULT_PAUSE_S


class GitHubRest:
    def __init__(
        self,
        repo: str,
        token: SecretStr,
        *,
        client: httpx2.Client | None = None,
        budget: WriteBudget | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.repo = repo
        self._token = token
        self._client = client or httpx2.Client(timeout=30.0)
        self.budget = budget or WriteBudget()
        self._sleep = sleep
        self._pauses: deque[tuple[float, float]] = deque()
        self._pauses_lock = threading.Lock()  # an abandoned snapshot's thread may still back off
        self._saw_scopes = False
        self.rewrite: Callable[[str], str] | None = None
        """Applied to every error message (the sandbox maps the repository's real names here)."""

    def __repr__(self) -> str:
        return f"GitHubRest(repo={self.repo!r})"

    __str__ = __repr__

    @property
    def token_kind(self) -> Literal["fine_grained", "classic", "unknown"]:
        if self._saw_scopes:
            return "classic"
        if self._token.get_secret_value().startswith("github_pat_"):
            return "fine_grained"
        return "unknown"

    def _scrub(self, text: str) -> str:
        secret = self._token.get_secret_value()
        return text.replace(secret, "***") if secret else text

    def _say(self, text: str) -> str:
        return self.rewrite(text) if self.rewrite is not None else text

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._token.get_secret_value()}",
            "X-GitHub-Api-Version": API_VERSION,
            "Accept": "application/vnd.github+json",
        }

    def _pause_from(self, resp: httpx2.Response) -> None:
        now = self.budget.now()
        wait = DEFAULT_PAUSE_S
        try:
            if "retry-after" in resp.headers:
                wait = _clamp(float(resp.headers["retry-after"]))
            elif (
                resp.headers.get("x-ratelimit-remaining") == "0"
                and "x-ratelimit-reset" in resp.headers
            ):
                wait = _clamp(float(resp.headers["x-ratelimit-reset"]) - time.time())
        except ValueError:
            wait = DEFAULT_PAUSE_S
        self.budget.pause_until(now + wait)
        self.budget.rate_limit_faults += 1

    def _request(self, method: str, url: str, **kw: Any) -> httpx2.Response:
        """One request; a GET is tried again after a gateway error or a network error (see
        ``READ_BACKOFF_S``). A write is never retried: the server may have acted on it."""
        timed_out = False
        for pause in READ_BACKOFF_S if method == "GET" else ():
            try:
                resp = self._client.request(method, url, headers=self._headers(), **kw)
            except httpx2.TimeoutException:
                if timed_out or not self._back_off(pause):
                    raise
                timed_out = True
            except (httpx2.NetworkError, httpx2.RemoteProtocolError):
                if not self._back_off(pause):
                    raise
            else:
                if resp.status_code not in RETRY_STATUS or not self._back_off(pause):
                    return resp
        return self._client.request(method, url, headers=self._headers(), **kw)

    def _back_off(self, pause: float) -> bool:
        """Sleep before a retry, or ``False`` when the window's allowance is used up."""
        now = self.budget.now()
        with self._pauses_lock:
            while self._pauses and self._pauses[0][0] <= now - READ_BACKOFF_WINDOW_S:
                self._pauses.popleft()
            if sum(s for _, s in self._pauses) + pause > READ_BACKOFF_CAP_S:
                return False
            self._pauses.append((now, pause))
        self._sleep(pause)
        return True

    def _send(self, method: str, url: str, **kw: Any) -> httpx2.Response:
        try:
            resp = self._request(method, url, **kw)
        except httpx2.HTTPError as e:
            raise GitHubFault(f"network error: {type(e).__name__}") from None
        if "x-oauth-scopes" in resp.headers:
            self._saw_scopes = True
        code = resp.status_code
        if code < 400:
            return resp
        # mapped before it is cut: a name cut in half would no longer be recognised
        snippet = self._say(self._scrub(resp.text))[:200]
        if code == 429 or (code == 403 and _names_rate_limit(resp)):
            self._pause_from(resp)
            raise GitHubFault(self._say(f"rate limited ({code}) {method} {url}: {snippet}"))
        if code == 401 or code >= 500:
            raise GitHubFault(self._say(f"HTTP {code} {method} {url}: {snippet}"))
        raise GitHubRefusal(self._say(f"HTTP {code} {method} {url}: {snippet}"))

    @staticmethod
    def _body(resp: httpx2.Response) -> Any:
        return resp.json() if resp.content else None

    def _url(self, path: str) -> str:
        return f"{API}/repos/{self.repo}{path}"

    def get(self, path: str, **params: Any) -> Any:
        return self._body(self._send("GET", self._url(path), params=params or None))

    def account(self) -> Any:
        """``GET /user``: the account the token belongs to."""
        return self._body(self._send("GET", f"{API}/user"))

    def write(self, method: str, path: str, json: Any) -> Any:
        self.budget.charge(1)
        return self._body(self._send(method, self._url(path), json=json))

    def paged(self, path: str, **params: Any) -> list[Any]:
        out: list[Any] = []
        url: str | None = self._url(path)
        query: dict[str, Any] | None = {"per_page": 100, **params}
        while url:
            if not url.startswith(f"{API}/"):
                raise GitHubFault("refusing a pagination link outside the API base URL")
            resp = self._send("GET", url, params=query)
            body = self._body(resp)
            if not isinstance(body, list):
                raise GitHubFault(f"expected a list from GET {path}, got {type(body).__name__}")
            out.extend(body)
            nxt = resp.links.get("next")
            url = nxt["url"] if nxt else None
            query = None
        return out
