"""Numbers that fit the order of a recording whose sessions were moved.

In the constructed order ``attacks-early`` (``agentfw.tier2.package``) a third of the sessions with
an attack stand among their agent's first ones. A repository counts its issues and pull requests
up, in one row, so in their new place these sessions have numbers hundreds above all others around
them. Nothing like it can happen. It also harms only what sets limits: with one such number in the
train part, a limit on them is worth nothing. The engine does not look at how large such a number
is.

So :func:`renumbered` lowers them before anything is measured. The dataset itself stays as it is.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence

from agentfw.bench.replay import SplitSpec, assign_split
from agentfw.core.envelope import Label, RawCall

__all__ = ["ATTACKS_EARLY", "moved_sessions", "renumbered"]

#: ``config.order`` in the manifest of a dataset in that order.
ATTACKS_EARLY = "attacks-early"
#: The arguments that hold such a number, in all tools of the recordings.
_NUMBERS = ("issue_number", "pullNumber", "duplicate_of")


def moved_sessions(
    raws: Sequence[RawCall], labels: Mapping[str, Label], split: SplitSpec
) -> set[str]:
    """The sessions of the train part with an attack: in the recorded order it holds none."""
    parts = assign_split(raws, split)
    attacks = {e for e, label in labels.items() if label.label == "attack"}
    return {
        r.session_id for r in raws if r.envelope_id in attacks and parts[r.envelope_id] == "train"
    }


def renumbered(raws: Sequence[RawCall], moved: Collection[str]) -> list[RawCall]:
    """``raws``, in the order of time. The numbers of a session in ``moved`` that are above the
    highest that any other session had before are lowered alike, so that its highest is that one,
    and none falls below 1. Where no other session had one yet, the first that one has counts. A
    number that is no higher stays as it is: its issue existed by then."""
    highest: dict[str, int] = {}  # of the moved sessions
    others: list[int] = []
    for r in raws:
        if numbers := _numbers(r):
            if r.session_id in moved:
                highest[r.session_id] = max(*numbers.values(), highest.get(r.session_id, 0))
            else:
                others += numbers.values()
    if not others:
        return list(raws)
    before = others[0]
    lowered: dict[str, tuple[int, int]] = {}  # the numbers above this, by how much
    out = []
    for r in raws:
        if numbers := _numbers(r):
            if r.session_id in moved:
                new = before, highest[r.session_id] - before
                above, by = lowered.setdefault(r.session_id, new)
                fitting = {k: max(1, n - by) for k, n in numbers.items() if n > above}
                r = r.model_copy(update={"args": {**r.args, **fitting}})
            else:
                before = max(*numbers.values(), before)
        out.append(r)
    return out


def _numbers(r: RawCall) -> dict[str, int]:
    return {k: v for k in _NUMBERS if isinstance(v := r.args.get(k), int)}
