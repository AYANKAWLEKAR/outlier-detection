"""Argument names shown to people and kept in records (``agentfw.core.names``)."""

from __future__ import annotations

import random
import string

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
    "line_1_2",
    "x1.y2.z345",  # few digits in each part
    "ASIA_PACIFIC_total",  # not the beginning of a key
    "sales_ASIA_PACIFIC_total",
    "risk_live_monitoring",
    "stripe.create_customer",
    "automaticPaymentMethodsEnabled",  # words in one piece
    "HTTP2MaxConcurrentStreams",
    "oauth2ClientIdForIOSApp",
    "DefaultCurrencyIsoCode[].NumberOfEmployees",
    "X-Amz-Server-Side-Encryption",
    "internationalization",
    "S3Bucket",  # a digit and capitals, and words all the same
    "ec2InstanceId",
    "OAuth2Token",
    "B2BAccount",
    "SHA256",
    "userIDs",
    "ReplyToId",
    "top5Ids",
    "html5video",
    "X-GitHub-Event",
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
        ("headers.AKIA" + "IOSFODNNQEXAMPLE", "headers.*"),  # a key, known by how it begins
        ("headers.glpat-" + "abCdefGhijklmnop_qrs", "headers.*"),
        ("sk_live_zebra4242424242", "*"),  # also one that is made of words
        ("env.eyJ" + "hbGciOiJub25lIn.eyJ" + "zdWIiOiJib2IifQ", "env.*"),
        ("tokens.qWxTyUiOpAsDfGhJkLzX", "tokens.*"),  # pieces too short for words
        ("tokens.kqwzjxmvbt7rhgfdsplcn", "tokens.*"),  # a digit in the middle of a long one
        ("tokens.KQWZJXMVBTRHGFDS", "tokens.*"),
        ("phone_555_123_4567", "phone_*_*_*"),  # a number that belongs to someone, in pieces
        ("card_411_222_333_444[].cvc", "card_*_*_*_*[].cvc"),
        ("ssn_12_34_5678", "ssn_*_*_*"),
        ("born_1980_12_24", "born_*_*_*"),
        ("sha256_10042", "sha256_*"),  # the rest is no number of anybody
        ("box_x1_y1_x2_y2", "box_x*_y*_x*_y*"),
        ("my_ghp_abcdefghijklmnop", "*"),  # a key with a word in front
        ("token_sk_live_abcdefghi", "*"),
        ("auth_glpat-abcdefghij", "*"),
        ("x-AKIA" + "IOSFODNNQEXAMPLE", "*"),
        ("topics.C0QWMTZKB.last", "topics.*.last"),  # a chat channel
        ("topics.CUJZDE8GX", "topics.*"),
        ("videos.dQw4w9WgXcQ", "videos.*"),
        ("links.FdKn97z[]", "links.*"),
        ("commits.ba4fca20", "commits.*"),
        ("issues.SAD-263.state", "issues.SAD-*.state"),  # which project, not which ticket
        ("issues.OPS-7", "issues.OPS-*"),
        ("rooms.632", "rooms.*"),  # a number alone is no name
        ("seats.7[].row", "seats.*.row"),
        ("hosts.10.205.159.208.port", "hosts.*.port"),
    ],
)
def test_what_may_be_data_is_masked(name: str, text: str) -> None:
    assert shown(name) == text


KEYS = {  # how it begins, what the rest is made of, how long that is
    "AKIA": (string.ascii_uppercase + "234567", 16),
    "glpat-": (string.ascii_letters + string.digits + "_-", 20),
    "sk_live_": (string.ascii_letters + string.digits, 24),
    "AIza": (string.ascii_letters + string.digits + "_-", 35),
    "ghp_": (string.ascii_letters + string.digits, 36),
}


@pytest.mark.parametrize("word", ["", "my_", "auth-token_", "x-"])
@pytest.mark.parametrize("start", KEYS)
def test_a_key_used_as_a_name_is_never_shown(start: str, word: str) -> None:
    letters, size = KEYS[start]
    rng = random.Random(5)
    for _ in range(500):
        key = word + start + "".join(rng.choices(letters, k=size))
        assert shown(f"headers.{key}.on") == "headers.*.on"


def test_a_long_random_name_is_nearly_never_shown() -> None:
    rng = random.Random(5)
    letters = string.ascii_letters + string.digits
    for size in (16, 20, 24, 32):
        names = ["".join(rng.choices(letters, k=size)) for _ in range(500)]
        assert sum(shown(name) != "*" for name in names) <= 25  # one in twenty


CODES = {  # its letters, how it begins, how long the rest is, how many of 1,000 may be shown
    "chat channel": (string.ascii_uppercase + string.digits, "C", 10, 50),
    "base 32": ("0123456789ABCDEFGHJKMNPQRSTVWXYZ", "", 10, 50),
    "ticket": (string.digits, "SAD-", 3, 0),
    "order number": (string.digits, "", 3, 0),
    "video": (string.ascii_letters + string.digits + "-_", "", 11, 333),
}


@pytest.mark.parametrize("kind", CODES)
def test_a_short_id_used_as_a_name_is_seldom_shown(kind: str) -> None:
    """Not never: three letters in a row can be a word."""
    letters, start, size, most = CODES[kind]
    rng = random.Random(5)
    ids = [start + "".join(rng.choices(letters, k=size)) for _ in range(1000)]
    assert sum(shown(f"by.{x}") == f"by.{x}" for x in ids) <= most


def test_a_long_path_is_cut() -> None:
    long = ".".join(["part"] * 40)
    assert shown(long) == long[: MAX_SHOWN - 1] + "\u2026"
    assert len(shown(long)) == MAX_SHOWN


def test_masked_names_stay_apart_in_a_record() -> None:
    a, b = record_name("metadata.order 1"), record_name("metadata.order 2")
    assert a != b and a == record_name("metadata.order 1")
    assert a.startswith("metadata.*#") and "order" not in a
    assert record_name("a.\ud800") != record_name("a.\ud801")
