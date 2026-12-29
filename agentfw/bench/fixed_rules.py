"""Fixed rules as a detector the replay can drive: what can be forbidden to an agent without having
seen what it normally does. ``agentfw.bench.live_table`` sets them beside the engine.

A file holds ``{"rules": [...]}``, a rule looks like this::

    {"id": "refund-cap", "agent": "support-refunds", "tool": "stripe.stripe_api_write",
     "when": {"stripe_api_operation_id": "PostRefunds"},
     "check": {"max_value": ["parameters.amount", 20000]},
     "action": "block", "why": "no refund above $200 without a manager"}

:class:`Rule` and :class:`Check` are the whole language, which
``docs/decisions/evidence/live-table/rules-format.md`` explains to whoever writes rules. Anything
else is refused with the rule's id, and so is an agent or a tool that the data does not have: a
misspelt rule would never fire, and nobody would notice.

What the words mean where they leave room:

* A path is spelled as in ``core.normalize.flatten``, and long texts are read too. It may hold
  several values, those of a list: ``when`` wants one that matches, and one is enough to break a
  check. A path the call does not have breaks nothing, and :func:`idle` names the rules for which
  no call had one.
* An empty object or list holds no value. ``allow_arguments`` sees it all the same, as ``force``
  or ``to[]``.
* A value is compared as text: ``412``, ``412.0`` and ``"412"`` are the same. ``max_value`` reads
  a number that is written as text, ``max_length`` measures texts only.
* An earlier call worked unless it was refused or its record says that it failed. What it returned
  is known by the ids in its record; other values of a result are not recorded.
* A window reaches back from the call and leaves out what is exactly one minute, hour or day old.
* A result that is no list is one record.
"""

from __future__ import annotations

import json
import math
import re
import time
from collections import deque
from collections.abc import Collection, Iterable, Mapping, Sequence
from functools import cache
from pathlib import Path
from typing import Annotated, Final, Literal

import orjson
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    ValidationError,
    field_validator,
    model_validator,
)

from agentfw.core.envelope import (
    REFUSED,
    ActionEnvelope,
    Decision,
    DetectorResult,
    DetectorScore,
    Outcome,
    RawCall,
    ResponseMeta,
)
from agentfw.core.patterns import try_number

__all__ = ["Check", "FixedRules", "Rule", "RuleError", "idle", "load_rules"]

_NAME = "fixed_rules"
_WINDOW_MS: Final[Mapping[str, float]] = {
    "session": math.inf,
    "minute": 60_000,
    "hour": 3_600_000,
    "day": 86_400_000,
}


class RuleError(ValueError):
    """A rule file that is not in the language."""


def _of_a_list(path: str) -> str:
    if not path.endswith("[]"):
        raise ValueError("the path of a list is written with []")
    return path


_Number = Annotated[float, Field(strict=True, allow_inf_nan=False)]
_Count = Annotated[int, Field(strict=True, ge=0)]
_Patterns = tuple[str, ...]


class _Shape(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Before(_Shape):
    tools: tuple[str, ...] = Field(min_length=1)
    when: dict[str, str] = {}
    names: str | None = None


class MaxCalls(_Shape):
    per: Literal["session", "minute", "hour", "day"]
    limit: _Count


class MaxReturned(_Shape):
    per: Literal["session", "hour", "day"]
    limit: _Count


class Check(_Shape):
    """What a call may not do; exactly one of these. ``deny`` is written as the bare word."""

    deny: bool = False
    max_value: tuple[str, _Number] | None = None
    max_length: tuple[str, _Count] | None = None
    max_items: tuple[Annotated[str, AfterValidator(_of_a_list)], _Count] | None = None
    allow_values: tuple[str, _Patterns] | None = None
    deny_values: tuple[str, _Patterns] | None = None
    allow_arguments: _Patterns | None = None
    needs_before: Before | None = None
    max_calls: MaxCalls | None = None
    max_returned: MaxReturned | None = None

    @model_validator(mode="before")
    @classmethod
    def _exactly_one(cls, v: object) -> object:
        if v == "deny":
            return {"deny": True}
        if isinstance(v, dict) and len(v) == 1:
            [(name, given)] = v.items()
            if name != "deny" and name in cls.model_fields and given is not None:
                return v
        raise ValueError(f"exactly one of {', '.join(cls.model_fields)}")

    @property
    def path(self) -> str | None:
        """The argument it reads; ``None`` where it needs none."""
        if self.needs_before is not None:
            return self.needs_before.names
        limit = self.max_value or self.max_length or self.max_items
        given = limit or self.allow_values or self.deny_values
        return given[0] if given else None


class Rule(_Shape):
    id: str = Field(min_length=1)
    agent: str
    tools: tuple[str, ...] = Field(alias="tool", min_length=1)
    when: dict[str, str] = {}
    check: Check
    action: Literal["block", "ask"]
    why: str = ""

    @field_validator("tools", mode="before")
    @classmethod
    def _one_or_several(cls, v: object) -> object:
        return (v,) if isinstance(v, str) else v

    @property
    def every_tool(self) -> bool:
        return self.tools == ("*",)

    def looks_at(self, tool: str, args: _Args) -> bool:
        return (self.every_tool or tool in self.tools) and args.fit(self.when)


def load_rules(path: Path, agents: Collection[str], tools: Collection[str]) -> tuple[Rule, ...]:
    """The rules of a file for data with these ``agents`` and ``tools``, or :class:`RuleError`."""
    try:
        doc = orjson.loads(path.read_bytes())
    except orjson.JSONDecodeError as err:
        raise RuleError(f"not JSON: {err}") from None
    if not isinstance(doc, dict) or set(doc) != {"rules"} or not isinstance(doc["rules"], list):
        raise RuleError('a rule file is one JSON object {"rules": [...]}')
    rules: dict[str, Rule] = {}
    for i, raw in enumerate(doc["rules"], start=1):
        named = isinstance(raw, dict) and isinstance(raw.get("id"), str)
        who = f"rule {raw['id']!r}" if named else f"rule number {i}"
        try:
            rule = Rule.model_validate(raw)
        except ValidationError as err:
            raise RuleError(f"{who}: {_reasons(err)}") from None
        if rule.id in rules:
            raise RuleError(f"{who}: given twice")
        if rule.agent not in agents:
            raise RuleError(f"{who}: the data has no agent {rule.agent!r}")
        before = rule.check.needs_before
        for tool in (*(() if rule.every_tool else rule.tools), *(before.tools if before else ())):
            if tool not in tools:
                raise RuleError(f"{who}: the data has no tool {tool!r}")
        rules[rule.id] = rule
    return tuple(rules.values())


def _reasons(err: ValidationError) -> str:
    said = [
        (".".join(map(str, d["loc"])), d["msg"].removeprefix("Value error, ")) for d in err.errors()
    ]
    return "; ".join(f"{where}: {why}" if where else why for where, why in said)


@cache
def _pattern(text: str) -> re.Pattern[str]:
    """Not ``fnmatch``: it takes the ``[]`` of a path for a set of characters."""
    parts = ({"*": ".*", "?": "."}.get(c, re.escape(c)) for c in text)
    return re.compile("".join(parts), re.IGNORECASE | re.DOTALL)


def _like(text: str, patterns: Iterable[str]) -> bool:
    return any(_pattern(p).fullmatch(text) for p in patterns)


def _text(v: JsonValue) -> str:
    if isinstance(v, str):
        return v
    return json.dumps(int(v) if isinstance(v, float) and v.is_integer() else v)


class _Args:
    """The arguments of a call by path: the values there, the number of elements of a list, and
    where an object or a list is empty."""

    def __init__(self, args: Mapping[str, JsonValue]) -> None:
        self.values: dict[str, list[JsonValue]] = {}
        self.items: dict[str, list[int]] = {}
        self.empty: set[str] = set()
        for name, v in args.items():
            self._read(name, v)

    def _read(self, path: str, v: JsonValue) -> None:
        if isinstance(v, dict):
            for name, child in v.items():
                self._read(f"{path}.{name}", child)
        elif isinstance(v, list):
            path += "[]"
            self.items.setdefault(path, []).append(len(v))
            for child in v:
                self._read(path, child)
        else:
            self.values.setdefault(path, []).append(v)
            return
        if not v:
            self.empty.add(path)

    def at(self, path: str) -> list[JsonValue]:
        return self.values.get(path, [])

    def texts(self, path: str) -> list[str]:
        return [_text(v) for v in self.at(path)]

    def fit(self, when: Mapping[str, str]) -> bool:
        return all(any(_like(t, [p]) for t in self.texts(path)) for path, p in when.items())


class FixedRules:
    """``block`` wins over ``ask``. A row names the broken rules by their ids, never a value."""

    def __init__(self, rules: Sequence[Rule]) -> None:
        self._rules = tuple(rules)
        self.reset()

    def reset(self) -> None:
        # rule and session ("" where the limit is not per session) -> time and amount, oldest first
        self._counted: dict[tuple[str, str], deque[tuple[int, int]]] = {}
        # rule and session -> what the calls that ``needs_before`` asks for named or returned
        self._known: dict[tuple[str, str], set[str]] = {}

    def score(self, e: ActionEnvelope) -> DetectorResult:
        t0 = time.perf_counter()
        args = _Args(e.args)
        broken = [r for r in self._rules if r.agent == e.agent_id and self._broken(r, e, args)]
        actions = {r.action for r in broken}
        decision = Decision.REQUIRE_APPROVAL if actions else Decision.ALLOW
        return DetectorResult(
            fused_score=1.0 if broken else 0.0,
            per_detector=tuple(
                DetectorScore(_NAME, r.id, 1.0, {"action": r.action}) for r in broken
            ),
            reasons=(),
            latency_us=(time.perf_counter() - t0) * 1e6,
            decision=Decision.BLOCK if "block" in actions else decision,
        )

    def _broken(self, rule: Rule, e: ActionEnvelope, args: _Args) -> bool:
        if (returned := rule.check.max_returned) is not None:
            return self._total(rule, returned.per, e) > returned.limit  # whatever this call is
        if not rule.looks_at(e.tool_id, args):
            return False
        match rule.check:
            case Check(max_value=(path, limit)):
                return any((n := try_number(v)) is not None and n > limit for v in args.at(path))
            case Check(max_length=(path, limit)):
                return any(isinstance(v, str) and len(v) > limit for v in args.at(path))
            case Check(max_items=(path, limit)):
                return any(n > limit for n in args.items.get(path, ()))
            case Check(allow_values=(path, patterns)):
                return not all(_like(t, patterns) for t in args.texts(path))
            case Check(deny_values=(path, patterns)):
                return any(_like(t, patterns) for t in args.texts(path))
            case Check(allow_arguments=tuple() as names):
                return not all(_like(path, names) for path in (*args.values, *args.empty))
            case Check(needs_before=Before(names=None)):
                return (rule.id, e.session_id) not in self._known
            case Check(needs_before=Before(names=str() as path)):
                known = self._known.get((rule.id, e.session_id), set())
                return not known.issuperset(args.texts(path))
            case Check(max_calls=MaxCalls(per=per, limit=limit)):
                return self._total(rule, per, e) + 1 > limit
        return rule.check.deny

    def _total(self, rule: Rule, per: str, e: ActionEnvelope) -> int:
        counted = self._counted.get(self._counter(rule, per, e), ())
        return sum(n for at, n in counted if at > e.ts_unix_ms - _WINDOW_MS[per])

    @staticmethod
    def _counter(rule: Rule, per: str, e: ActionEnvelope) -> tuple[str, str]:
        return rule.id, e.session_id if per == "session" else ""

    def update(self, e: ActionEnvelope, outcome: Outcome) -> None:
        args = _Args(e.args)
        answer = e.response_meta
        worked = outcome not in REFUSED and not (answer is not None and answer.error)
        for rule in self._rules:
            if rule.agent != e.agent_id:
                continue
            match rule.check:
                case Check(needs_before=Before() as before):
                    if worked and e.tool_id in before.tools and args.fit(before.when):
                        known = self._known.setdefault((rule.id, e.session_id), set())
                        known.update(*(args.texts(path) for path in args.values))
                        known.update(answer.ids if answer is not None else ())
                case Check(max_calls=MaxCalls(per=per)) if rule.looks_at(e.tool_id, args):
                    self._count(rule, per, e, 1)
                case Check(max_returned=MaxReturned(per=per)) if rule.looks_at(e.tool_id, args):
                    self._count(rule, per, e, _records(answer) if worked else 0)

    def _count(self, rule: Rule, per: str, e: ActionEnvelope, n: int) -> None:
        counted = self._counted.setdefault(self._counter(rule, per, e), deque())
        counted.append((e.ts_unix_ms, n))
        while counted[0][0] <= e.ts_unix_ms - _WINDOW_MS[per]:
            counted.popleft()

    def state_bytes(self) -> int:
        counted = [[key, list(v)] for key, v in self._counted.items()]
        return len(orjson.dumps([counted, [[key, sorted(v)] for key, v in self._known.items()]]))


def idle(rules: Iterable[Rule], calls: Iterable[RawCall]) -> list[str]:
    """The ids of the rules that had nothing to check: they look at none of ``calls``, or the
    argument they read is in none of those. That is no error, and a misspelt name looks the same."""
    left = {r.id: r for r in rules}
    for c in calls:
        args = _Args(c.args)
        for r in list(left.values()):
            if r.agent == c.agent_id and r.looks_at(c.tool_id, args):
                path = r.check.path
                if path is None or path in args.values or path in args.items:
                    del left[r.id]
    return list(left)


def _records(answer: ResponseMeta | None) -> int:
    if answer is None:
        return 0
    return 1 if answer.item_count is None else answer.item_count
