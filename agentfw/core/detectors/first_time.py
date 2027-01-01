"""What an agent does for the first time (``ask_first_time``, opt-in;
``docs/decisions/020-opt-in-profiles.md``): it uses a tool, gives a tool an argument by a name it
never used or a value in a list that never held one, sends words where a number belongs or where
only ids, addresses and links came, a long text where only short ones did, or turns a switch it
always left as it was.

The other detectors judge a field by its own history, and a field without one by nothing. So a
payment to an account named in another field, an amount written ``"90_000"``, a list sent as JSON
text and the first call of a tool all pass them. An address or a link in a form that is not read as
one (``AP ap@acme.example``) has no domain to judge, and a long text is kept only by its length: an
amount or an account padded with blanks passes them too.

The score is the novelty detector's for an unseen value: ``(1 - p) * min(1, n / novelty_full_n)``
over the ``n`` learned calls of the tool, for a tool those of the agent. ``p`` says how often such
a thing is new: the share of the latest fifty or so calls that brought a new name. So an agent
that often tries new tools, or a tool whose argument names are data (``metadata.<order number>``),
is asked about ever less, and one call with a hundred new names counts as one. That names are data
in one place says nothing about the next: a name counts, and is judged, where it is new, among the
arguments themselves or inside one of them. A session that names a thing of its own twenty times
over would hide how usual that is; so with ``learn_per_call`` it is the share of the latest sessions
(``core.by_session``), where that is more and at least ``hold_min_sessions`` brought a new name.
What the first ``SESSIONS_MIN`` bring does not count there: an agent finds its tools, and what they
take, one by one, and would be asked about none of them.

A tool, an argument, a switch and that an argument's texts can be long are known once they were
learned (of a tool's arguments the ``NAMES_MAX`` used most are remembered). A text in place of a
number, an id, an address or a link is not: nobody else reads what it says, so a yes to ``"1,200"``
is none to ``"900,000"``. It is asked about until this very text was learned (``TEXTS_MAX`` are
kept, no long one), or until so many of the argument's latest calls bring one that the score falls
under the line: more than 15 % of them, in the profiles. An agent that looks twenty things up by id
and one in words of its own, in every session, would be asked about these for ever; so with
``learn_per_call`` it is the share of the tool's latest sessions here too, where that is more.

It only asks (evidence ``asks``): the score ends at the line for an approval, and ``fusion.fuse``
neither adds it to another score nor another to it. Every question is a score, so a reason, of its
own, up to ``ASKED_MAX``; the others are counted in one more.

Evidence: ``asks`` (``tool``, ``argument``, ``text``, ``plain``, ``long``, ``switch``, ``more``),
``n_total``, ``p_unseen`` (``p``), for ``more`` how many in ``observed``. ``score`` is pure;
``update`` is for learned calls. The engine reports a call that is held back under a new pattern to
``count_held``: it brought a new name as well, though the name stays unknown.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field, replace
from functools import lru_cache
from itertools import chain
from typing import Any, ClassVar, Final, Self

from agentfw.core.by_session import SESSIONS_MIN, drop_oldest, session_day, session_hash
from agentfw.core.config import EngineConfig
from agentfw.core.detectors.novelty import NAME
from agentfw.core.envelope import ActionEnvelope, Ask, DetectorScore, FieldType
from agentfw.core.fusion import ask_line
from agentfw.core.patterns import address_domains, is_id_like, try_number, url_host
from agentfw.core.schema_infer import TypeView, truth
from agentfw.core.state import StateStore, key_args, register_record

__all__ = [
    "ASKED_MAX",
    "NAMES_MAX",
    "TEXTS_MAX",
    "FirstTime",
    "NameCounts",
    "Use",
    "argument_names",
]

NAMES_MAX = 256  # names kept per record
TEXTS_MAX = 64  # texts kept per argument
ASKED_MAX = 16  # questions named one by one; the others of the call are counted
_TOOLS = ""  # stands where a tool's id does in the key of the agent's own record, of its tools
_STRLEN = ".__strlen__"  # what ``normalize.flatten`` keeps of a long text
_FADE = 1.0 - 1.0 / 50  # what a call counts for once another one follows

# What comes in an argument, by kind.
_TEXT: Final = "text"  # among numbers, a text that is none
_PLAIN: Final = "plain"  # a text that is no id, address or link
_LONG: Final = "long"
_ON, _OFF = "true", "false"
_MAYBE_SWITCH = frozenset({FieldType.BOOL, FieldType.UNKNOWN})
_Kinds = Mapping[str, Sequence[str | None]]  # with the texts of each; None: a long one, not kept
_Did = str | tuple[str, str]  # a place with a new name, or an argument with the kind of its text


def _share(weight: float, n: int) -> float:
    """The share among ``n`` calls, the older the less they count, of those that add up to
    ``weight`` when they are counted so."""
    return min(1.0, weight * (1.0 - _FADE) / (1.0 - _FADE**n)) if n > 0 else 0.0


@dataclass(slots=True)
class Use:
    """An argument of a tool, or a tool of an agent, that ``n`` calls had, with a value in it.
    ``kinds``: what came in it, by kind the calls that brought one, faded, and ``n`` at the last of
    them. ``texts``: the latest texts of a kind that is rare in it."""

    n: int = 0
    kinds: dict[str, tuple[float, int]] = field(default_factory=dict)
    texts: dict[str, None] = field(default_factory=dict)

    def share(self, kind: str) -> float:
        """How many of the latest calls with it brought this kind."""
        weight, at = self.kinds.get(kind, (0.0, self.n))
        return _share(weight * _FADE ** (self.n - at), self.n)

    def push(self, kinds: _Kinds, rare: float = 0.0) -> None:
        """Count a call that brings ``kinds``. ``rare``: the share up to which their texts are worth
        keeping."""
        self.n += 1
        for kind, texts in kinds.items():
            weight, at = self.kinds.get(kind, (0.0, self.n))
            self.kinds[kind] = (weight * _FADE ** (self.n - at) + 1.0, self.n)
            if texts and self.share(kind) <= rare:
                for text in texts:
                    if text is not None:
                        self.texts.pop(text, None)
                        self.texts[text] = None
        while len(self.texts) > TEXTS_MAX:
            del self.texts[next(iter(self.texts))]


@register_record
@dataclass(slots=True)
class NameCounts:
    """The names that ``n`` calls used. A name is new somewhere: among the call's arguments (``""``)
    or inside one of them (``metadata``). ``fresh``: by the place, the calls after the first that
    brought a new one there, faded, and ``n`` at the last of them. ``sessions``
    (``learn_per_call``): the latest, each by a hash of its name, with the places where it brought
    one while ``SESSIONS_MIN`` others were known, and the arguments in which it brought a text, each
    with its kind."""

    KIND: ClassVar[str] = "names"
    n: int = 0
    fresh: dict[str, tuple[float, int]] = field(default_factory=dict)
    seen: dict[str, Use] = field(default_factory=dict)
    sessions: dict[str, set[_Did]] = field(default_factory=dict)

    def rate(self, place: str = "") -> float:
        """How many of the latest calls brought a new name there; the first call says nothing about
        it."""
        weight, at = self.fresh.get(place, (0.0, self.n))
        return _share(weight * _FADE ** (self.n - at), self.n - 1)

    def in_sessions(self, least: int, what: _Did) -> float:
        """How many of the latest sessions did it, once ``least`` of them did."""
        some = sum(what in did for did in self.sessions.values())
        return some / len(self.sessions) if some >= least else 0.0

    def share(self, least: int, place: str = "") -> float:
        """That, or how many of the latest sessions brought one: the larger."""
        return max(self.rate(place), self.in_sessions(least, place))

    def is_new(self, name: str, holds: bool) -> bool:
        """Was the name never used, or never with a value and now it ``holds`` one?"""
        use = self.seen.get(name)
        return use is None or (use.n == 0 and holds)

    def places(self, new: Iterable[str]) -> dict[str, list[str]]:
        """Where each of these names is new: in the longest part of it, up to a dot, that a known
        name has as well, which comes first, and in the longer ones, new themselves."""
        known = {""}
        for name in self.seen:
            while (name := name.rpartition(".")[0]) not in known:
                known.add(name)
        out = {}
        for name in new:
            at = [name.rpartition(".")[0]]
            while at[-1] not in known:
                at.append(at[-1].rpartition(".")[0])
            out[name] = at[::-1]
        return out

    def count(
        self,
        new: Collection[str],
        session: str | None = None,
        texts: Iterable[tuple[str, str]] = (),
    ) -> None:
        """Count a call that brought a new name in each of these places, and these kinds of text, by
        argument."""
        first = self.n == 0
        self.n += 1
        if session is not None:
            who = session_hash(session)
            others = len(self.sessions) - (who in self.sessions)
            mine = self.sessions.setdefault(who, set())
            if len(mine) < NAMES_MAX:
                mine.update(texts, new if others >= SESSIONS_MIN else ())
            drop_oldest(self.sessions)
        if first:
            return
        for place in new:
            weight, at = self.fresh.pop(place, (0.0, self.n))
            self.fresh[place] = (weight * _FADE ** (self.n - at) + 1.0, self.n)
        while len(self.fresh) > NAMES_MAX:
            del self.fresh[next(iter(self.fresh))]

    def push(
        self,
        used: Mapping[str, _Kinds | None],
        rare: float = 0.0,
        session: str | None = None,
        *,
        nested: bool = True,
    ) -> None:
        """Count one call; ``None``: a name with no value. Beyond ``NAMES_MAX`` the least used name
        goes, the oldest of them first. Not ``nested``: a dot in a name says nothing."""
        new = [name for name, kinds in used.items() if self.is_new(name, kinds is not None)]
        places = {""} if new else set()
        if new and nested:
            places = set(chain.from_iterable(self.places(new).values()))
        for name, kinds in used.items():
            use = self.seen.get(name)
            if use is None:
                if len(self.seen) >= NAMES_MAX:
                    del self.seen[min(self.seen, key=lambda x: self.seen[x].n)]
                use = self.seen[name] = Use()
            if kinds is not None:
                use.push(kinds, rare)
        texts = [(x, kind) for x, kinds in used.items() if kinds for kind in kinds if kinds[kind]]
        self.count(places, session, texts)

    def to_dict(self) -> dict[str, object]:
        seen = [[x, u.n, {k: [*c] for k, c in u.kinds.items()}, [*u.texts]] for x, u in
                self.seen.items()]  # fmt: skip
        fresh = [[place, *counts] for place, counts in self.fresh.items()]
        out: dict[str, object] = {"n": self.n, "fresh": fresh, "seen": seen}
        if self.sessions:
            out["sessions"] = [
                [who, *(x if isinstance(x, str) else [*x] for x in sorted(did, key=str))]
                for who, did in self.sessions.items()
            ]
        return out

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Self:
        seen = {
            str(x): Use(
                int(n),
                {str(k): (float(w), int(at)) for k, (w, at) in kinds.items()},
                dict.fromkeys(map(str, texts)),
            )
            for x, n, kinds, texts in d["seen"]
        }
        fresh = {str(place): (float(w), int(at)) for place, w, at in d["fresh"]}
        sessions = {
            str(who): {x if isinstance(x, str) else (str(x[0]), str(x[1])) for x in did}
            for who, *did in d.get("sessions", ())
        }
        return cls(int(d["n"]), fresh, seen, sessions)


def argument_names(e: ActionEnvelope) -> dict[str, bool]:
    """The names of the call's arguments, each with whether it holds a value. What is kept only by
    its size (a long text, what lies too deep) holds one. A list has the name of its elements, and
    no value if it is empty or they are objects, whose values have names of their own. An argument
    that is null has no name: it says nothing yet."""
    names = {
        p: True
        for p, vs in e.flat_args.items()
        if vs and (vs[0] is not None or any(v is not None for v in vs))
    }
    for path in e.derived:
        base, _, what = path.rpartition(".")
        if what != "__len__":
            names[base] = True
        elif f"{base}[]" not in e.flat_args:  # else it is there, or is a list of nulls
            names.setdefault(f"{base}[]", False)
    return names


@lru_cache(maxsize=4096)
def _is_plain(s: str) -> bool:
    return s != "" and not (is_id_like(s) or url_host(s) is not None or address_domains(s))


def _used(e: ActionEnvelope, types: TypeView) -> dict[str, dict[str, list[str | None]] | None]:
    """The call's arguments, each with the kinds of value it brings and their texts."""
    out: dict[str, dict[str, list[str | None]] | None] = {
        name: {} if holds else None for name, holds in argument_names(e).items()
    }
    for path, values in e.flat_args.items():
        if (kinds := out.get(path)) is None:
            continue
        ft = types(path)
        for v in values:
            if ft in _MAYBE_SWITCH and (on := truth(v)) is not None:
                kinds[_ON if on else _OFF] = []
            elif isinstance(v, str):
                if _is_plain(v):
                    kinds.setdefault(_PLAIN, []).append(v)
                if ft is FieldType.NUMERIC and try_number(v) is None:
                    kinds.setdefault(_TEXT, []).append(v)
    for at in e.derived:
        if at.endswith(_STRLEN) and (kinds := out[path := at.removesuffix(_STRLEN)]) is not None:
            if path in e.unread:
                kinds.setdefault(_PLAIN, []).append(None)
            if types(path) is FieldType.NUMERIC:
                kinds.setdefault(_TEXT, []).append(None)
            kinds[_LONG] = []
    return out


class FirstTime:
    def __init__(self, store: StateStore, cfg: EngineConfig) -> None:
        self._store = store
        self._cfg = cfg
        self._rare = 1.0 - ask_line(cfg)  # the share up to which a text's score reaches the line
        self._some = cfg.hold_min_sessions  # so many did it: it is usual

    def _counts(self, agent: str, tool: str) -> NameCounts | None:
        rec = self._store.get(key_args(agent, tool))
        return rec if isinstance(rec, NameCounts) else None

    def _question(self, kind: str, ft: FieldType, use: Use) -> Ask | None:
        """What a person is asked about a value of this kind; ``None``: it is counted only. Too few
        values say nothing about what is usual."""
        if kind == _LONG:
            return _LONG
        if kind == _TEXT:
            return _TEXT
        if kind == _PLAIN:
            few = ft is FieldType.UNKNOWN and use.n < self._cfg.type_min_obs
            return None if few or ft is FieldType.NUMERIC else _PLAIN
        return "switch" if ft is FieldType.BOOL else None

    def _questions(
        self, args: NameCounts, path: str, kinds: _Kinds, ft: FieldType
    ) -> list[tuple[Ask, float]]:
        """What is asked about a known argument, each with how often it brings such a value."""
        use, out = args.seen[path], list[tuple[Ask, float]]()
        for kind, texts in kinds.items():
            if (asks := self._question(kind, ft, use)) is None:
                continue
            p = use.share(kind)
            if kind in use.kinds:
                if p > self._rare or all(t in use.texts for t in texts):
                    continue
                p = max(p, args.in_sessions(self._some, (path, kind)))
                if p > self._rare:
                    continue
            out.append((asks, p))
        # what a long text says goes before how long it is
        return out if len(out) < 2 else [x for x in out if x[0] != _LONG]

    def _ask(self, path: str | None, kind: Ask, p: float, n: int) -> DetectorScore:
        s = min((1.0 - p) * min(1.0, n / self._cfg.novelty_full_n), ask_line(self._cfg))
        ev = {"asks": kind, "n_total": n, "p_unseen": p, "prior_used": False}
        return DetectorScore(NAME, path, s, ev)

    def score(self, e: ActionEnvelope, types: TypeView) -> list[DetectorScore]:
        """The first use of the tool, or else of each argument, and each kind of value that is new
        or rare in one, by name."""
        tools, args = self._counts(e.agent_id, _TOOLS), self._counts(e.agent_id, e.tool_id)
        if tools is None:
            return []
        out: list[DetectorScore] = []
        if args is None:
            out.append(self._ask(None, "tool", tools.share(self._some), tools.n))
        else:
            new: list[tuple[str, Ask, float]] = []
            names: list[str] = []
            for path, kinds in _used(e, types).items():
                if args.is_new(path, kinds is not None):
                    names.append(path)  # it goes without saying what texts it never had
                elif kinds:
                    new += [(path, *x) for x in self._questions(args, path, kinds, types(path))]
            if names:
                where = {path: at[0] for path, at in args.places(names).items()}
                share = {place: args.share(self._some, place) for place in set(where.values())}
                new += [(path, "argument", share[place]) for path, place in where.items()]
            out.extend(self._ask(path, asks, p, args.n) for path, asks, p in sorted(new))
        out = [d for d in out if d.score > 0.0]
        if (more := len(out) - ASKED_MAX) > 0:
            top = max(out[ASKED_MAX:], key=lambda d: d.score)
            ev = {**top.evidence, "asks": "more", "observed": more}
            out[ASKED_MAX:] = [replace(top, field=None, evidence=ev)]
        return out

    def update(self, e: ActionEnvelope, types: TypeView) -> None:
        for tool, used in ((_TOOLS, {e.tool_id: {}}), (e.tool_id, _used(e, types))):
            rec = self._counts(e.agent_id, tool)
            if rec is None:
                rec = NameCounts()
                self._store.put(key_args(e.agent_id, tool), rec)
            rec.push(used, self._rare, self._session(e), nested=tool != _TOOLS)

    def count_held(self, e: ActionEnvelope, kinds: AbstractSet[object]) -> None:
        """A call asked about for ``kinds`` is held back under patterns that are new."""
        if "tool" in kinds and (tools := self._counts(e.agent_id, _TOOLS)) is not None:
            tools.count({""}, self._session(e))
        args = self._counts(e.agent_id, e.tool_id)
        if args is not None and ("argument" in kinds or "more" in kinds):
            new = [x for x, holds in argument_names(e).items() if args.is_new(x, holds)]
            if new:  # the further ones can all be texts in known arguments
                args.count(set(chain.from_iterable(args.places(new).values())), self._session(e))

    def _session(self, e: ActionEnvelope) -> str | None:
        return session_day(e.session_id, e.ts_unix_ms) if self._cfg.learn_per_call else None
