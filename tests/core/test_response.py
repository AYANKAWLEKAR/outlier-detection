"""What is kept of a tool's answer (``agentfw.core.response``). How the proxy uses it is tested in
``tests/sandbox/proxy/test_response_meta.py``."""

from __future__ import annotations

import pytest

from agentfw.core.response import MAX_IDS, id_values, item_count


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
