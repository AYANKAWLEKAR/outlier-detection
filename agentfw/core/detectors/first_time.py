"""What an agent does for the first time (``ask_first_time``, opt-in;
``docs/decisions/020-opt-in-profiles.md``): it uses a tool, gives a tool an argument by a name it
never used, or sends a text where a number belongs.

The other detectors judge a field by its own history, and a field without one by nothing. So a
payment to an account named in another field, an amount written ``"90_000"``, a list sent as JSON
text and the first call of a tool all pass them.

The score is the novelty detector's for an unseen value: ``(1 - once / n) * min(1, n /
novelty_full_n)``, over the agent's ``n`` learned calls for a tool and the tool's for an argument;
``once`` counts the names seen a single time, so an agent that often tries new tools, or a tool
whose argument names are data (``metadata.<order number>``), is asked about ever less. "First" is
meant literally: a tool or argument that was learned once is not asked about again.

It only asks (evidence ``asks``): the score ends at the line for an approval, and ``fusion.fuse``
neither adds it to another score nor another to it.

Evidence: ``asks`` (``tool``, ``argument``, ``text``), ``n_total``, ``p_unseen`` (``once / n``).
``score`` is pure; ``update`` is for learned calls. The engine reports a call that is held back
under a new pattern to ``count_held``: a first time as well, though its name stays unknown.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any, ClassVar, Self

from agentfw.core.config import EngineConfig
from agentfw.core.detectors.novelty import NAME
from agentfw.core.envelope import ActionEnvelope, Ask, DetectorScore, FieldType
from agentfw.core.fusion import ask_line
from agentfw.core.patterns import try_number
from agentfw.core.schema_infer import TypeView
from agentfw.core.state import StateStore, key_args, register_record

__all__ = ["NAMES_MAX", "FirstTime", "NameCounts", "argument_names"]

NAMES_MAX = 256  # names kept per record
_TOOLS = ""  # stands where a tool's id does in the key of the agent's own record, of its tools
_TEXT = ".__text__"  # after the name of a number field: the texts that came in it


@register_record
@dataclass(slots=True)
class NameCounts:
    """In how many of ``n`` calls each name was used, and how many names were used once."""

    KIND: ClassVar[str] = "names"
    n: int = 0
    once: int = 0
    seen: dict[str, int] = field(default_factory=dict)

    def push(self, names: Iterable[str]) -> None:
        """Count one call. Beyond ``NAMES_MAX`` the least used name goes, the oldest of them
        first; it stays counted in ``once``."""
        self.n += 1
        for x in names:
            c = self.seen.get(x, 0)
            self.once += (c == 0) - (c == 1)
            if c == 0 and len(self.seen) >= NAMES_MAX:
                del self.seen[min(self.seen, key=self.seen.__getitem__)]
            self.seen[x] = c + 1

    def to_dict(self) -> dict[str, object]:
        return {"n": self.n, "once": self.once, "seen": [[k, c] for k, c in self.seen.items()]}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Self:
        return cls(int(d["n"]), int(d["once"]), {str(k): int(c) for k, c in d["seen"]})


def argument_names(e: ActionEnvelope) -> list[str]:
    """The names of the call's arguments. What is kept only by its size (a long text, a list, what
    lies too deep) has one too; a list's is that of its elements."""
    names = dict.fromkeys(e.flat_args)
    for path in e.derived:
        base, _, what = path.rpartition(".")
        names[base + "[]" if what == "__len__" else base] = None
    return list(names)


def _names(e: ActionEnvelope, types: TypeView) -> Iterator[tuple[str, Ask, str]]:
    """(name in the record, kind, argument), what a text in a number field is under included."""
    for path in argument_names(e):
        yield path, "argument", path
    for path, values in e.flat_args.items():
        if types(path) is FieldType.NUMERIC and any(
            isinstance(v, str) and try_number(v) is None for v in values
        ):
            yield path + _TEXT, "text", path


class FirstTime:
    def __init__(self, store: StateStore, cfg: EngineConfig) -> None:
        self._store = store
        self._cfg = cfg

    def _counts(self, agent: str, tool: str) -> NameCounts | None:
        rec = self._store.get(key_args(agent, tool))
        return rec if isinstance(rec, NameCounts) else None

    def _ask(self, rec: NameCounts, kind: Ask, path: str | None) -> list[DetectorScore]:
        p = min(1.0, rec.once / rec.n)
        s = min((1.0 - p) * min(1.0, rec.n / self._cfg.novelty_full_n), ask_line(self._cfg))
        if s <= 0.0:
            return []
        ev = {"asks": kind, "n_total": rec.n, "p_unseen": p, "prior_used": False}
        return [DetectorScore(NAME, path, s, ev)]

    def score(self, e: ActionEnvelope, types: TypeView) -> list[DetectorScore]:
        """The first use of the tool, or else of an argument and of a text in a number field; of
        several arguments the first by name."""
        tools, args = self._counts(e.agent_id, _TOOLS), self._counts(e.agent_id, e.tool_id)
        if tools is None:
            return []
        if e.tool_id not in tools.seen or args is None:
            return self._ask(tools, "tool", None)
        new: dict[Ask, str] = {}
        for name, kind, path in _names(e, types):
            if name not in args.seen:
                new[kind] = min(path, new.get(kind, path))
        return [s for kind, path in new.items() for s in self._ask(args, kind, path)]

    def update(self, e: ActionEnvelope, types: TypeView) -> None:
        names = [name for name, _, _ in _names(e, types)]
        for tool, used in ((_TOOLS, [e.tool_id]), (e.tool_id, names)):
            rec = self._counts(e.agent_id, tool)
            if rec is None:
                rec = NameCounts()
                self._store.put(key_args(e.agent_id, tool), rec)
            rec.push(used)

    def count_held(self, e: ActionEnvelope, kinds: Collection[object]) -> None:
        """A call asked about for ``kinds`` is held back under patterns that are new."""
        of_tool = len({"argument", "text"}.intersection(kinds))
        for tool, new in ((_TOOLS, int("tool" in kinds)), (e.tool_id, of_tool)):
            rec = self._counts(e.agent_id, tool)
            if new and rec is not None:
                rec.n += 1
                rec.once += new
