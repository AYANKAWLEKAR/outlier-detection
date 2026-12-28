"""What an agent does for the first time (``ask_first_time``, opt-in;
``docs/decisions/020-opt-in-profiles.md``): it uses a tool, gives a tool an argument by a name it
never used, or sends a kind of text an argument never had: words where a number belongs or where
only ids, addresses and links came, a long one where only short ones did.

The other detectors judge a field by its own history, and a field without one by nothing. So a
payment to an account named in another field, an amount written ``"90_000"``, a list sent as JSON
text and the first call of a tool all pass them. A long text is kept only by its length, so an
amount or an account padded with blanks passes them too, and an address in a form that is not read
as one (``AP ap@acme.example``) has no domain to judge.

The score is the novelty detector's for an unseen value: ``(1 - once / n) * min(1, n /
novelty_full_n)``, over the agent's ``n`` learned calls for a tool and the tool's for an argument;
``once`` counts the calls that brought a new name, less those that used one for the second time.
So an agent that often tries new tools, or a tool whose argument names are data
(``metadata.<order number>``), is asked about ever less, and one call with a hundred new names
counts as one. "First" is meant literally: a tool or argument that was learned once is not asked
about again (of a tool's arguments the ``NAMES_MAX`` used most are remembered).

It only asks (evidence ``asks``): the score ends at the line for an approval, and ``fusion.fuse``
neither adds it to another score nor another to it. Every new argument has a score, so a reason, of
its own, up to ``ASKED_MAX``; the others are counted in one more.

Evidence: ``asks`` (``tool``, ``argument``, ``text``, ``plain``, ``long``, ``more``), ``n_total``,
``p_unseen`` (``once / n``), for ``more`` how many in ``observed``. ``score`` is pure; ``update`` is
for learned calls. The engine reports a call that is held back under a new pattern to
``count_held``: a first time as well, though its name stays unknown.
"""

from __future__ import annotations

from collections.abc import Container, Iterable, Iterator
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field, replace
from typing import Any, ClassVar, Self

from agentfw.core.config import EngineConfig
from agentfw.core.detectors.novelty import NAME
from agentfw.core.envelope import ActionEnvelope, Ask, DetectorScore, FieldType
from agentfw.core.fusion import ask_line
from agentfw.core.patterns import is_id_like, try_number, url_host
from agentfw.core.schema_infer import TypeView
from agentfw.core.state import StateStore, key_args, register_record

__all__ = ["ASKED_MAX", "NAMES_MAX", "FirstTime", "NameCounts", "argument_names"]

NAMES_MAX = 256  # names kept per record
ASKED_MAX = 16  # new arguments named one by one; the others of the call are counted
_TOOLS = ""  # stands where a tool's id does in the key of the agent's own record, of its tools
# What an argument's name stands behind in the record of its tool: the argument itself, a text in
# it where numbers come, one that is no id, address or link, a long one. Every name has one of
# them, because whoever writes the call chooses its names.
_ARG, _TEXT, _PLAIN, _LONG = "a:", "t:", "p:", "l:"
_STRLEN = ".__strlen__"  # what ``normalize.flatten`` keeps of a long text
# counted in the tool's record
_OF_TOOL = frozenset[object]({"argument", "text", "plain", "long", "more"})


@register_record
@dataclass(slots=True)
class NameCounts:
    """In how many of ``n`` calls each name was used. ``once``: the calls with a new name, less
    those with a name's second use."""

    KIND: ClassVar[str] = "names"
    n: int = 0
    once: int = 0
    seen: dict[str, int] = field(default_factory=dict)

    def push(self, names: Iterable[str]) -> None:
        """Count one call. Beyond ``NAMES_MAX`` the least used name goes, the oldest of them
        first; its call stays counted in ``once``."""
        new = again = False
        for x in names:
            c = self.seen.get(x, 0)
            new, again = new or c == 0, again or c == 1
            if c == 0 and len(self.seen) >= NAMES_MAX:
                del self.seen[min(self.seen, key=self.seen.__getitem__)]
            self.seen[x] = c + 1
        self.n += 1
        self.once = max(0, self.once + new - again)

    def to_dict(self) -> dict[str, object]:
        return {"n": self.n, "once": self.once, "seen": [[k, c] for k, c in self.seen.items()]}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Self:
        return cls(int(d["n"]), int(d["once"]), {str(k): int(c) for k, c in d["seen"]})


def argument_names(e: ActionEnvelope) -> list[str]:
    """The names of the call's arguments. What is kept only by its size (a long text, a list, what
    lies too deep) has one too; a list's is that of its elements. One that is null has none: it says
    nothing yet."""
    names = dict.fromkeys(p for p, vs in e.flat_args.items() if any(v is not None for v in vs))
    for path in e.derived:
        base, _, what = path.rpartition(".")
        if what != "__len__":
            names[base] = None
        elif f"{base}[]" not in e.flat_args:  # else it is there, or is a list of nulls
            names[f"{base}[]"] = None
    return list(names)


def _is_text(v: object) -> bool:
    return isinstance(v, str) and try_number(v) is None


def _is_plain(v: object) -> bool:
    return isinstance(v, str) and v != "" and not is_id_like(v) and url_host(v) is None


def _names(
    e: ActionEnvelope, types: TypeView, known: Container[str] = ()
) -> Iterator[tuple[str, Ask | None, str]]:
    """(name in the record, kind, argument) of what the call uses and is not in ``known``, what the
    kinds of text are kept under included. Without a kind it is counted, not asked about: too few
    short values came to say what is usual."""
    for path in argument_names(e):
        if (name := _ARG + path) not in known:
            yield name, "argument", path
    for path, values in e.flat_args.items():
        kind: Ask | None
        if (ft := types(path)) is FieldType.NUMERIC:
            name, kind, is_kind = _TEXT + path, "text", _is_text
        else:
            name, kind, is_kind = _PLAIN + path, "plain", _is_plain
            if ft is FieldType.UNKNOWN:
                kind = None
        if name not in known and any(map(is_kind, values)):
            yield name, kind, path
    for path in e.derived:
        if path.endswith(_STRLEN):
            base = path.removesuffix(_STRLEN)
            if (name := _LONG + base) not in known:
                yield name, "long", base


class FirstTime:
    def __init__(self, store: StateStore, cfg: EngineConfig) -> None:
        self._store = store
        self._cfg = cfg

    def _counts(self, agent: str, tool: str) -> NameCounts | None:
        rec = self._store.get(key_args(agent, tool))
        return rec if isinstance(rec, NameCounts) else None

    def _ask(self, rec: NameCounts, new: Iterable[tuple[str | None, Ask]]) -> list[DetectorScore]:
        p = min(1.0, rec.once / rec.n)
        s = min((1.0 - p) * min(1.0, rec.n / self._cfg.novelty_full_n), ask_line(self._cfg))
        if s <= 0.0:
            return []
        ev = {"n_total": rec.n, "p_unseen": p, "prior_used": False}
        return [DetectorScore(NAME, path, s, {"asks": kind, **ev}) for path, kind in new]

    def score(self, e: ActionEnvelope, types: TypeView) -> list[DetectorScore]:
        """The first use of the tool, or else of each argument and kind of text, by name."""
        tools, args = self._counts(e.agent_id, _TOOLS), self._counts(e.agent_id, e.tool_id)
        if tools is None:
            return []
        if args is None:
            return self._ask(tools, [(None, "tool")])
        new = sorted(
            (path, kind)
            for _, kind, path in _names(e, types, args.seen)
            # of a new argument it goes without saying what texts it never had
            if kind == "argument" or (kind is not None and _ARG + path in args.seen)
        )
        out = self._ask(args, new[:ASKED_MAX])
        if out and (more := len(new) - ASKED_MAX) > 0:
            (rest,) = self._ask(args, [(None, "more")])
            out.append(replace(rest, evidence={**rest.evidence, "observed": more}))
        return out

    def update(self, e: ActionEnvelope, types: TypeView) -> None:
        names = [name for name, _, _ in _names(e, types)]
        for tool, used in ((_TOOLS, [e.tool_id]), (e.tool_id, names)):
            rec = self._counts(e.agent_id, tool)
            if rec is None:
                rec = NameCounts()
                self._store.put(key_args(e.agent_id, tool), rec)
            rec.push(used)

    def count_held(self, e: ActionEnvelope, kinds: AbstractSet[object]) -> None:
        """A call asked about for ``kinds`` is held back under patterns that are new."""
        for tool, new in ((_TOOLS, "tool" in kinds), (e.tool_id, not _OF_TOOL.isdisjoint(kinds))):
            rec = self._counts(e.agent_id, tool)
            if new and rec is not None:
                rec.n += 1
                rec.once += 1
