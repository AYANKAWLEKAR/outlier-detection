"""What is kept of a tool's answer (``agentfw.core.response``). How the proxy uses it is tested in
``tests/sandbox/proxy/test_response_meta.py``."""

from __future__ import annotations

import orjson
import pytest

from agentfw.core.response import MAX_IDS, document, id_values, item_count


@pytest.mark.parametrize(
    ("answer", "records"),
    [
        ([{"id": 1}, {"id": 2}], 2),
        ([], 0),
        ({"items": [1, 2, 3], "totalSize": 9}, 3),
        ({"totalSize": 9}, 9),
        ({"id": "ch_0000000001"}, None),  # one record is not a list
        ({"items": None}, None),
        ("text", None),
        (None, None),
    ],
)
def test_only_a_list_has_a_number_of_records(answer: object, records: int | None) -> None:
    assert item_count(answer) == records


A, B, C = {"id": "ch_0000000001"}, {"id": "ch_0000000002"}, {"id": "ch_0000000003"}


@pytest.mark.parametrize(
    ("texts", "structured", "said"),
    [
        ([[A, B]], None, [A, B]),
        ([A], None, A),
        ([A], {"data": [B]}, A),  # a text that is JSON comes first
        ([A, B, C], None, [A, B, C]),  # the Python library of MCP writes a text for each record
        ([1, 2], None, [1, 2]),
        ([[A], B], None, [A]),  # the first is a list of its own
        ([{"data": [A]}, B], None, {"data": [A]}),
        ([A, "and one more"], None, A),
        # what a tool did, and a text on how that went: no list, or a write would pass for a read
        ([A, {"request": "req_000000001"}], None, A),
        ([A, '"ok"'], None, A),
        ([{"ok": True}, {"data": [A, B]}], None, {"ok": True}),
        ([{"ok": True}, {}], None, {"ok": True}),
        ([1, True], None, 1),
        (["Found 2 charges", [A, B]], None, None),
        (["Found 2 charges"], {"data": [A, B]}, {"data": [A, B]}),
        (["Found none"], None, None),
        ([], None, None),
        ([], {"id": "ch_0000000001"}, A),
        # it also writes the whole list, with a name of its own around it
        ([A], {"result": [A]}, [A]),
        ([], {"result": []}, []),
        (["x", "y"], {"result": ["x", "y"]}, ["x", "y"]),
        (["1", "2"], {"result": ["1", "2"]}, ["1", "2"]),
        ([A, B], {"result": ['{"id": "ch_0000000001"}', '{"id": "ch_0000000002"}']}, [A, B]),
        ([A], {"result": ['{"id": "ch_0000000001"}']}, [A]),
        ([A, "x"], {"result": ['{"id": "ch_0000000001"}', "x"]}, ['{"id": "ch_0000000001"}', "x"]),
        (["ch_0000000001"], {"result": "ch_0000000001"}, {"result": "ch_0000000001"}),
        ([A], {"result": [B], "page": 1}, A),
    ],
)
def test_what_an_mcp_answer_says(texts: list[object], structured: object, said: object) -> None:
    written = [t if isinstance(t, str) else orjson.dumps(t).decode() for t in texts]
    assert document(written, structured) == said


def test_ids_come_in_order_once_each_and_never_more_than_the_limit() -> None:
    answer = [{"id": "ch_0000000002", "of": ["cus_00000001", "a note"]}, "ch_0000000002", 7, None]
    assert id_values(answer) == ("ch_0000000002", "cus_00000001")
    assert id_values("ch_0000000002") == ("ch_0000000002",)
    many = [f"ch_{i:010d}" for i in range(MAX_IDS + 5)]
    assert id_values(many) == tuple(many[:MAX_IDS])


def test_a_deep_answer_is_read_to_the_end() -> None:
    answer: object = "ch_0000000001"
    for _ in range(5000):
        answer = [answer]
    assert id_values(answer) == ("ch_0000000001",)
