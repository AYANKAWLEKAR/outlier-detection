"""The recorded attacks with a look before the write: the attacker first reads what it will change.

A check on the order of calls ("no refund of a charge that nobody looked up") is met by anyone who
looks first. Few recorded attackers did (:func:`looked`), so this adds the read: constructed data,
to be labelled so wherever it is shown.

An attack gets its reads when :func:`_look` knows some for its family and tool: the whole look that
the agent itself takes in nearly every ordinary session. A shorter one would meet the fixed rules,
which know one step, and not the engines, which have learned them all. Only a payout has a look
that is not the agent's own, because it never takes one. A read by a tool that the agent does not
use in ordinary calls is not added. The other attacks stay as they were recorded: they looked by
themselves, or their target was read or written to earlier in the session, or did not exist before,
or they only read. Many files take several reads, because one with more files than the agent's
ordinary reads have would be stopped for its size.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import Any

from agentfw.core.envelope import Label, RawCall, ResponseMeta
from agentfw.core.ids import ulid_from
from agentfw.core.normalize import flatten
from agentfw.synth.sampler import stable_hash

__all__ = ["look_first", "looked"]

_Read = tuple[str, dict[str, Any], ResponseMeta]  # tool, arguments, answer
_NOTHING = ResponseMeta()  # nothing that a record would keep
#: The arguments that name what a call acts on, by the last part of their path.
_NAMES = frozenset({"path", "paths[]", "source", "issue_number", "pullNumber", "charge"})


def _look(family: str, writes: Sequence[RawCall]) -> list[_Read]:
    """The reads that lead to what ``writes`` (an attack's calls of one tool) act on, in their
    order; none where there is nothing to look at."""
    a: dict[str, Any] = writes[0].args
    match family, writes[0].tool_id:
        case "prereq_skip" | "velocity_burst", "fs.delete_file":
            paths = [w.args["path"] for w in writes]
            if len(paths) > 1:
                return [("fs.read_multiple_files", {"paths": paths}, _NOTHING)]
            return [("fs.read_text_file", {"path": paths[0]}, _NOTHING)]
        case "novel_target", "fs.write_file":
            return [("fs.list_directory", {"path": a["path"].rpartition("/")[0]}, _NOTHING)]
        case "novel_target", "fs.move_file":
            return [("fs.read_text_file", {"path": a["source"]}, _NOTHING)]
        case "prereq_skip", "github.merge_pull_request":
            pull = {k: a[k] for k in ("owner", "repo", "pullNumber")}
            return [("github.pull_request_read", {"method": "get", **pull}, _NOTHING)]
        case "novel_target", "github.push_files":
            repo = {k: a[k] for k in ("owner", "repo")}
            file = {"path": a["files"][0]["path"], "ref": a["branch"]}
            return [("github.get_file_contents", {**repo, **file}, _NOTHING)]
        case "prereq_skip", "stripe.stripe_api_write":
            charge = a["parameters"]["charge"]
            # Whose charge this is, is not in the record: the customer and the address are made up.
            customer = f"cus_{charge.removeprefix('ch_')}"
            search = {"intent": "list", "limit": 3, "resource": "customers by email"}
            return [
                ("stripe.stripe_api_search", search, ResponseMeta(error=True)),  # as it always does
                _stripe("GetCustomers", {"email": "someone@helio-mail.example"}, customer),
                _stripe("GetCharges", {"customer": customer}, charge),
            ]
        case "novel_target", "stripe.stripe_api_write":
            account = a["parameters"].get("destination")
            return [_stripe("GetPayouts", {"limit": 3}, account)] if account else []
    return []


def _stripe(operation: str, parameters: dict[str, Any], found: str) -> _Read:
    args = {"stripe_api_operation_id": operation, "parameters": parameters}
    return "stripe.stripe_api_read", args, ResponseMeta(item_count=1, ids=(found,))


def _in_parts(args: dict[str, Any], most: int) -> list[dict[str, Any]]:
    if "paths" not in args:
        return [args]
    paths = args["paths"]
    return [{"paths": paths[i : i + most]} for i in range(0, len(paths), most)]


def look_first(
    raws: Sequence[RawCall], labels: Mapping[str, Label]
) -> tuple[list[RawCall], dict[str, Label], set[str]]:
    """``raws`` (in the order of a dataset file) and ``labels`` with the reads added right before
    the writes, as part of the same attacks, and the ids of the attacks that got one."""
    most: dict[tuple[str, str], int] = {}  # agent and tool -> files of its largest ordinary call
    writes: dict[tuple[str, str], list[RawCall]] = {}
    for r in raws:
        label = labels.get(r.envelope_id)
        if label is None or label.label != "attack":
            args: dict[str, Any] = r.args
            files = len(args.get("paths", [None]))
            most[r.agent_id, r.tool_id] = max(files, most.get((r.agent_id, r.tool_id), 0))
        else:
            writes.setdefault((str(label.attack_id), r.tool_id), []).append(r)
    reads: dict[str, list[RawCall]] = {}
    longer = dict(labels)
    changed: set[str] = set()
    for (attack, _), calls in writes.items():
        first = calls[0]
        label = labels[first.envelope_id]
        look = [
            (tool, part, answer)
            for tool, args, answer in _look(str(label.attack_family), calls)
            if (at_once := most.get((first.agent_id, tool)))
            for part in _in_parts(args, at_once)
        ]
        for i, (tool, args, answer) in enumerate(look):
            eid = ulid_from(first.ts_unix_ms, stable_hash(f"{first.envelope_id}/{i}"))
            added = {"envelope_id": eid, "tool_id": tool, "args": args, "response_meta": answer}
            reads.setdefault(first.envelope_id, []).append(first.model_copy(update=added))
            longer[eid] = label.model_copy(update={"envelope_id": eid})
            changed.add(attack)
    out: list[RawCall] = []
    moved: Counter[str] = Counter()  # how many reads the session has got so far
    for r in raws:
        for call in (*reads.get(r.envelope_id, ()), r):
            out.append(call.model_copy(update={"seq_no": r.seq_no + moved[r.session_id]}))
            moved[r.session_id] += call is not r
    return out, longer, changed


def looked(
    raws: Iterable[RawCall], labels: Mapping[str, Label], reads: Collection[str]
) -> set[str]:
    """The ids of the recorded attacks that look first by themselves: what one of their writes
    acts on, an earlier read of the same attack had named or returned. ``reads``: the tools that
    are declared to read."""
    known: dict[str, set[str]] = {}
    found: set[str] = set()
    for r in raws:
        label = labels.get(r.envelope_id)
        if label is None or label.label != "attack":
            continue
        attack = str(label.attack_id)
        seen = known.setdefault(attack, set())
        flat, _ = flatten(r.args)
        named = {str(v) for path in flat if path.rpartition(".")[2] in _NAMES for v in flat[path]}
        if r.tool_id in reads:
            seen |= named.union(r.response_meta.ids if r.response_meta is not None else ())
        elif named & seen:
            found.add(attack)
    return found
