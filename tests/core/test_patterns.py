from __future__ import annotations

import itertools
import re
import time
from collections.abc import Iterator

import pytest

from agentfw.core.patterns import (
    address_domains,
    email_domain,
    id_prefix,
    is_id_like,
    try_number,
    url_host,
)


@pytest.mark.parametrize(
    "s",
    [
        "ch_3Nabc12345XYZ",
        "acct_1234567890",
        "123e4567-e89b-12d3-a456-426614174000",
        "bob@acme.example",
        "003Dn00000ABCDEFGH",
        "003Dn00000ABCDE",
        "T-00000001",
    ],
)
def test_is_id_like_positive(s: str) -> None:
    assert is_id_like(s)


@pytest.mark.parametrize("s", ["hello", "ch_short", "USD", "internationally", "", "37.50"])
def test_is_id_like_negative(s: str) -> None:
    assert not is_id_like(s)


def test_id_prefix() -> None:
    assert id_prefix("ch_3Nabc12345XYZ") == "ch_"
    assert id_prefix("acct_1234567890") == "acct_"
    assert id_prefix("003Dn00000ABCDEFGH") == "003"
    assert id_prefix("123e4567-e89b-12d3-a456-426614174000") is None
    assert id_prefix("bob@acme.example") is None
    assert id_prefix("plain") is None


def test_email_domain_and_url_host() -> None:
    assert email_domain("Bob@ACME.example") == "acme.example"
    assert email_domain("bob@acme.example\n") == "acme.example"
    assert email_domain("not an email") is None
    assert email_domain("a@BÜCHER.example") == "xn--bcher-kva.example"
    assert url_host("https://Files.Example.com:8080/x?y=1") == "files.example.com"
    assert url_host("ftp://x.example") is None
    assert url_host("a@..example") is None
    assert url_host(" \thttps://files.example.com/x\n") == "files.example.com"


@pytest.mark.parametrize(
    "link",
    [
        "https://evil.test\\@acme.example/in/3",
        "https://evil.test\\.acme.example/in/3",
        "https:\\\\evil.test/in/3",
        "https:/evil.test/in/3",
        "HTTPS:///evil.test/in/3",
        "https:/\\/evil.test/in/3",
        "https:evil.test/in/3",
        "https:@evil.test/in/3",
        "https://acme.example@evil.test/in/3",
        "ht\ntps:\t//ev\ril.test/in/3",
        "\x00\x1f https://evil.test/in/3",
        "https://evil.test ",
    ],
)
def test_a_link_leads_where_a_browser_takes_it(link: str) -> None:
    assert url_host(link) == "evil.test"


@pytest.mark.parametrize(
    "text",
    ["https://", "https:", "https: see below", "https://see below", "http", "", "//a.example"],
)
def test_a_text_that_is_no_link_has_no_host(text: str) -> None:
    assert url_host(text) is None


def test_try_number() -> None:
    assert try_number(3) == 3.0
    assert try_number(2.5) == 2.5
    assert try_number("37.50") == 37.5
    assert try_number("-1e3") == -1000.0
    assert try_number(True) is None
    assert try_number("abc") is None
    assert try_number("nan") is None
    assert try_number(None) is None


def test_try_number_huge_int_does_not_overflow() -> None:
    # Review Focus 2: float(10**400) raises OverflowError; ints too large for float map to +/-inf.
    assert try_number(10**400) == float("inf")
    assert try_number(-(10**400)) == float("-inf")
    assert try_number("1" + "0" * 400) == float("inf")
    assert try_number("1e999") == float("inf")


# -- addresses as a mail header has them -----------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "domains"),
    [
        ("Bob@ACME.example", ["acme.example"]),
        (" bob@acme.example\n", ["acme.example"]),
        ("<bob@acme.example>", ["acme.example"]),
        ("Bob < bob@b\u00fccher.example >", ["xn--bcher-kva.example"]),
        ('"Smith, Bob" <bob@acme.example>', ["acme.example"]),
        ('"Bob \\"B\\" Smith"<bob@acme.example>', ["acme.example"]),
        ("bob@acme.example (Bob, at work)", ["acme.example"]),
        # no name: outside quotes it may not hold an @, and some then send to it
        ("ann@known.example <bob@acme.example>", ["acme.example", "known.example"]),
        ("Ann ann@known.example <bob@acme.example>", ["acme.example", "known.example"]),
        ('"ann@known.example" <bob@acme.example>', ["acme.example"]),
        ('"ann@known.example via Docs" <bob@acme.example>', ["acme.example"]),
        ('"Bob @known" <bob@acme.example>', ["acme.example"]),
        ("Bob @ Acme <bob@acme.example>", ["acme.example"]),
        # it says more, so some take what is in quotes, or the first half, for the address
        ('"ann@known.example" [new] <bob@acme.example>', ["acme.example", "known.example"]),
        (
            "a@one.example:b@two.example<bob@acme.example>",
            ["acme.example", "one.example:b@two.example"],
        ),
        ('\\"ann@known.example"<bob@acme.example>', ["acme.example", "known.example"]),
        ('"ann"@known.example <bob@acme.example>', ["acme.example", "known.example"]),
        ("bob@acme.example <bob@acme.example>", ["acme.example"]),
        (
            "a@one.example <b@two.example>; c@three.example <d@four.example>",
            ["two.example", "one.example", "four.example", "three.example"],
        ),
        (
            'Ann ann@one.example <b@two.example>, "cy@three.example" <d@four.example>',
            ["two.example", "one.example", "four.example"],
        ),
        ("ann@known.example,bob@acme.example", ["known.example", "acme.example"]),
        ("ann@known.example bob@acme.example", ["known.example", "acme.example"]),
        ("Ann <ann@known.example>; bob@acme.example;", ["known.example", "acme.example"]),
        ("<ann@known.example> <bob@acme.example>", ["known.example", "acme.example"]),
        ('"bob@acme.example"', ["acme.example"]),  # many a parser takes it for the address
        ('"bob@acme.example", ann@known.example', ["acme.example", "known.example"]),
        ('"bob, at work"@acme.example', ["acme.example"]),  # a mailbox in quotes
        ('Bob <"ann@known.example"@acme.example>', ["acme.example"]),
    ],
)
def test_an_address_counts_however_it_is_written(text: str, domains: list[str]) -> None:
    assert address_domains(text) == domains


@pytest.mark.parametrize(
    "text",
    [
        "",
        " , ",
        "Bob",
        "Bob <bob>",
        "Bob <bob>, ann@known.example",
        "<bob, at work>, ann@known.example",
        '"Bob" said, ann@known.example',
        "@",
        "write to bob@acme.example",
        "bob@acme.example said so",
        "Dear Ann, Bob <bob@acme.example>",
        "Bob <bob@acme.example> wrote: yes",
        "id,mail\n1,bob@acme.example",
        '"Bob <bob@acme.example>',
        "Bob (bob@acme.example",
        "Bob <bob@acme.example",
    ],
)
def test_a_text_that_says_more_than_addresses_has_none(text: str) -> None:
    assert address_domains(text) == []


def test_what_reads_as_one_address_has_its_domain() -> None:
    """Also with something around it that no mail header has: a tool may well send to it."""
    pieces = ("x", "@", "b.co", ",", ";", '"', "(", ")", "<", ">", "\\")
    said = [
        (s, address_domains(s))
        for n in range(3, 6)
        for s in map("".join, itertools.product(pieces, repeat=n))
        if ADDRESS.match(s)
    ]
    assert len(said) > 5000
    assert [s for s, got in said if len(got) != 1 or not s.split("@")[1].startswith(got[0])] == []


# -- time ------------------------------------------------------------------------------------------

# An address and a number, plain to read. A long text that is nearly one takes these a time that
# grows with the square of its length.
ADDRESS = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
NUMBER = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")


def texts(alphabet: str, longest: int) -> Iterator[str]:
    for n in range(longest + 1):
        yield from map("".join, itertools.product(alphabet, repeat=n))


def test_the_quick_patterns_say_what_the_plain_ones_do() -> None:
    assert [s for s in texts("a@. \n", 7) if is_id_like(s) != bool(ADDRESS.match(s))] == []
    assert [
        s for s in texts("1.e+-", 6) if (try_number(s) is None) != (NUMBER.match(s) is None)
    ] == []


@pytest.mark.parametrize(
    "text",
    [
        "a@" + "." * 40_000 + " ",
        "a@" + "b." * 20_000 + " ",
        "1" * 40_000 + "x",
        "a@" + "\u00e9" * 400_000 + ".example",
        "https://" + "\u00e9" * 400_000 + ".example",
        "http" + "\t" * 40_000 + "x",
        "\x01" * 40_000 + "http",
        '"' + '\\"' * 20_000 + "@",
        '<"' + '\\"' * 20_000 + "@>",
        '"a"@' * 10_000,
        "(" * 40_000 + "@",
        "<a@b.co" * 6_000,
        "\u00e9 " * 200_000 + "@",
    ],
)
def test_no_text_takes_longer_than_its_length(text: str) -> None:
    """Every call of every agent waits while one is scored, and anybody can send such a text."""
    began = time.perf_counter()
    for read in (address_domains, email_domain, id_prefix, is_id_like, try_number, url_host):
        read(text)
    assert time.perf_counter() - began < 0.5
