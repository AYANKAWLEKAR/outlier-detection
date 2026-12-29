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
is asked about ever less, and one call with a hundred new names counts as one. A session that names
a thing of its own twenty times over would hide that; so with ``learn_per_call`` it is the share of
the latest ``SESSIONS_MAX`` sessions, where that is more and at least ``hold_min_sessions`` brought
a new name.

A tool, an argument, a switch and that an argument's texts can be long are known once they were
learned (of a tool's arguments the ``NAMES_MAX`` used most are remembered). A text in place of a
number, an id, an address or a link is not: nobody else reads what it says, so a yes to ``"1,200"``
is none to ``"900,000"``. It is asked about until this very text was learned (``TEXTS_MAX`` are
kept, no long one), or until so many of the argument's latest calls bring one that the score falls
under the line: more than 15 % of them, in the profiles.

It only asks (evidence ``asks``): the score ends at the line for an approval, and ``fusion.fuse``
neither adds it to another score nor another to it. Every question is a score, so a reason, of its
own, up to ``ASKED_MAX``; the others are counted in one more.

Evidence: ``asks`` (``tool``, ``argument``, ``text``, ``plain``, ``long``, ``switch``, ``more``),
``n_total``, ``p_unseen`` (``p``), for ``more`` how many in ``observed``. ``score`` is pure;
``update`` is for learned calls. The engine reports a call that is held back under a new pattern to
``count_held``: it brought a new name as well, though the name stays unknown.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Any, ClassVar, Final, Self

from agentfw.core.config import EngineConfig
from agentfw.core.detectors.novelty import NAME, session_hash
from agentfw.core.envelope import ActionEnvelope, Ask, DetectorScore, FieldType
from agentfw.core.fusion import ask_line
from agentfw.core.patterns import address_domains, is_id_like, try_number, url_host
from agentfw.core.schema_infer import TypeView, truth
from agentfw.core.state import StateStore, key_args, register_record

__all__ = [
    "ASKED_MAX",
    "NAMES_MAX",
    "SESSIONS_MAX",
    "TEXTS_MAX",
    "FirstTime",
    "NameCounts",
    "Use",
    "argument_names",
]

NAMES_MAX = 256  # names kept per record
SESSIONS_MAX = 64  # sessions kept per record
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
    """The names that ``n`` calls used. ``fresh``: the calls after the first that brought a new
    one, faded. ``sessions`` (``learn_per_call``): the latest, each by a hash of its name, with
    whether it brought a new one. To the first of all everything is new, which says nothing."""

    KIND: ClassVar[str] = "names"
    n: int = 0
    fresh: float = 0.0
    seen: dict[str, Use] = field(default_factory=dict)
    sessions: dict[str, bool] = field(default_factory=dict)

    @property
    def rate(self) -> float:
        """How many of the latest calls brought a new name; the first call says nothing about it."""
        return _share(self.fresh, self.n - 1)

    def share(self, least: int) -> float:
        """That, or how many of the latest sessions brought one: the larger, once ``least`` did."""
        some = sum(self.sessions.values())
        return self.rate if some < least else max(self.rate, some / len(self.sessions))

    def count(self, new: bool, session: str | None = None) -> None:
        if session is not None:
            who = session_hash(session)
            if who not in self.sessions:
                self.sessions[who] = new and self.n > 0
                if len(self.sessions) > SESSIONS_MAX:
                    del self.sessions[next(iter(self.sessions))]
            elif new and len(self.sessions) > 1:
                self.sessions[who] = True
        if self.n:
            self.fresh = self.fresh * _FADE + new
        self.n += 1

    def push(
        self, used: Mapping[str, _Kinds | None], rare: float = 0.0, session: str | None = None
    ) -> None:
        """Count one call; ``None``: a name with no value. Beyond ``NAMES_MAX`` the least used name
        goes, the oldest of them first."""
        new = False
        for name, kinds in used.items():
            use = self.seen.get(name)
            if use is None:
                new = True
                if len(self.seen) >= NAMES_MAX:
                    del self.seen[min(self.seen, key=lambda x: self.seen[x].n)]
                use = self.seen[name] = Use()
            if kinds is not None:
                new = new or use.n == 0
                use.push(kinds, rare)
        self.count(new, session)

    def to_dict(self) -> dict[str, object]:
        seen = [[x, u.n, {k: [*c] for k, c in u.kinds.items()}, [*u.texts]] for x, u in
                self.seen.items()]  # fmt: skip
        out: dict[str, object] = {"n": self.n, "fresh": self.fresh, "seen": seen}
        if self.sessions:  # omitted while empty: dumps of other configurations stay as they were
            out["sessions"] = [[who, new] for who, new in self.sessions.items()]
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
        sessions = {str(who): bool(new) for who, new in d.get("sessions", ())}
        return cls(int(d["n"]), float(d["fresh"]), seen, sessions)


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

    def _questions(self, kinds: _Kinds, ft: FieldType, use: Use) -> list[tuple[Ask, float]]:
        """What is asked about a known argument, each with how often it brings such a value."""
        out: list[tuple[Ask, float]] = []
        for kind, texts in kinds.items():
            if (asks := self._question(kind, ft, use)) is None:
                continue
            p = use.share(kind)
            if kind not in use.kinds or (
                p <= self._rare and any(t not in use.texts for t in texts)
            ):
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
            for path, kinds in _used(e, types).items():
                use = args.seen.get(path)
                if use is None or (use.n == 0 and kinds is not None):
                    # it goes without saying what texts it never had
                    new.append((path, "argument", args.share(self._some)))
                elif kinds:
                    new += [(path, *x) for x in self._questions(kinds, types(path), use)]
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
            rec.push(used, self._rare, self._session(e))

    def count_held(self, e: ActionEnvelope, kinds: AbstractSet[object]) -> None:
        """A call asked about for ``kinds`` is held back under patterns that are new."""
        named = "argument" in kinds or "more" in kinds
        for tool, new in ((_TOOLS, "tool" in kinds), (e.tool_id, named)):
            rec = self._counts(e.agent_id, tool)
            if new and rec is not None:
                rec.count(new=True, session=self._session(e))

    def _session(self, e: ActionEnvelope) -> str | None:
        return e.session_id if self._cfg.learn_per_call else None
