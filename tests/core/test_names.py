"""Argument names shown to people and kept in records (``agentfw.core.names``)."""

from __future__ import annotations

import pytest

from agentfw.core.names import MAX_SHOWN, record_name, shown

PLAIN = (
    "amount",
    "parameters.charge",
    "to[]",
    "files[].path",
    "a[][].b",
    "to.__domain__",
    "__resp__.item_count",
    "pullNumber",
    "x-request-id",
    "address_line1",
    "$top",
    "sha256",
    "file_contents",  # words, though a short one, "_" and eight letters is how an id looks
    "email_address2",
    "ship_address1",
    "line2_text",
    "range.start_timestamp",
    "stripe.create_customer",
)


@pytest.mark.parametrize("name", PLAIN)
def test_a_name_that_reads_like_one_stays(name: str) -> None:
    assert shown(name) == name == record_name(name)


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("split.acct_9Zz8Yy7Xx6Ww5Vv4", "split.*"),  # an id
        ("split.cus_NffrFeUfNVaHib", "split.*"),  # one without a digit
        ("metadata.order 4711", "metadata.*"),
        ("metadata.4917612345678", "metadata.*"),  # a phone number
        ("metadata.INV-20261228[].sum", "metadata.*.sum"),
        ("customfield_10010", "customfield_*"),  # only its number
        ("iso_8601_date[].fy2025", "iso_*_date[].fy*"),
        ("metadata.order_4711_4712.sum", "metadata.order_*_*.sum"),
        ("metadata.cus_1234abcd5678", "metadata.*"),
        ("limits.d41d8cd98f00b204e9800998ecf8427e", "limits.*"),
        ("jane.roe@example.org", "*"),  # its dots cannot be told from the path's
        ("notify.jane.roe@example.org", "*"),
        ("metadata.call Jane at home, she owes us. Now", "metadata.*"),
        ("note (checked by finance, ticket 4411)", "*"),
        ("x\nallowed (mature: 1,140 observations); nothing unusual", "*"),
        ("a.\u202eb", "a.*"),  # text that runs backwards
        ("stra\u00dfe", "*"),
        ("k" * 41, "*"),
        ("a..b", "a.*.b"),
        ("", "*"),
        ("a.b c.d e.f", "a.*.f"),  # one mark for what lies side by side
        ("a.\ud800", "a.*"),  # half a character, as a broken client sends it
    ],
)
def test_what_may_be_data_is_masked(name: str, text: str) -> None:
    assert shown(name) == text


def test_a_long_path_is_cut() -> None:
    long = ".".join(["part"] * 40)
    assert shown(long) == long[: MAX_SHOWN - 1] + "\u2026"
    assert len(shown(long)) == MAX_SHOWN


def test_masked_names_stay_apart_in_a_record() -> None:
    a, b = record_name("metadata.order 1"), record_name("metadata.order 2")
    assert a != b and a == record_name("metadata.order 1")
    assert a.startswith("metadata.*#") and "order" not in a
    assert record_name("a.\ud800") != record_name("a.\ud801")
