"""String pattern helpers: id-likeness, prefixes, email domains, URL hosts, numeric parsing.

They see texts of any length from agents and tools, and every call waits for them: none may take a
time that grows faster than the text.

Also ``MAX_DEPTH``, shared by ``normalize`` and ``read_index``: this file is covered by the
recalibration guard (``bench.calibrated``), so changing the limit fails that test.
"""

from __future__ import annotations

import re
from urllib.parse import urlsplit

__all__ = [
    "MAX_DEPTH",
    "address_domains",
    "email_domain",
    "id_prefix",
    "is_id_like",
    "try_number",
    "url_host",
]

MAX_DEPTH = 16  # container nesting that ``flatten`` and ``value_hashes`` walk

_PREFIXED = re.compile(r"^[A-Za-z]{1,6}_[A-Za-z0-9]{8,}$")
_UUID = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")
# one @, no blank, a dot inside what follows; the first such dot, so that there is one way to match
_EMAIL = re.compile(r"^[^@\s]+@[^@\s][^@\s.]*\.[^@\s]+$")
_SFID = re.compile(r"^[0-9a-zA-Z]{15}([0-9a-zA-Z]{3})?$")
_TICKET = re.compile(r"^([A-Z]{1,4}-)\d{6,}$")
_NUMERIC = re.compile(r"^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$")
# what a list of addresses is made of: a quoted name or mailbox, a comment, <address>, separators,
# other text; last, a quote or bracket that does not close
_PARTS = re.compile(
    r'"(?:[^"\\]++|\\.)*+"(?:@[^\s"(<,;]++)?|\([^()]*+\)|<[^<>]*+>|[,;]+|[^"(<,;]+|["(<]', re.DOTALL
)
_BOX = re.compile(r'"(?:[^"\\]++|\\.)*+"(?=@)', re.DOTALL)  # a mailbox in quotes
_SKIPPED = r"[\t\n\r]*+"  # what browsers drop wherever it stands in a link
_LINK = re.compile(
    rf"[\x00-\x20]*+{_SKIPPED.join('http')}{_SKIPPED}s?{_SKIPPED}:[\t\n\r/\\]*+", re.IGNORECASE
)
_MARKS = re.compile(r'["(<,;]')  # of all but plain text
_OPEN = frozenset('"(<')
_MAX_HOST = 253  # characters of a host name


def _is_sfid(s: str) -> bool:
    # A bare 15/18-char alnum string is only an id if its 3-char key prefix has a digit
    # (0015..., 003..., 00Q..., a0B...); this keeps ordinary 15-letter words out.
    return _SFID.match(s) is not None and any(c.isdigit() for c in s[:3])


def is_id_like(s: str) -> bool:
    return bool(
        _PREFIXED.match(s) or _UUID.match(s) or _EMAIL.match(s) or _TICKET.match(s) or _is_sfid(s)
    )


def id_prefix(s: str) -> str | None:
    if _UUID.match(s) or _EMAIL.match(s):
        return None
    if _PREFIXED.match(s):
        return s[: s.index("_") + 1]
    if (m := _TICKET.match(s)) is not None:
        return m.group(1)
    if _is_sfid(s):
        return s[:3]
    return None


def _idna(host: str) -> str:
    host = host.lower()
    if host.isascii() or len(host) > _MAX_HOST:
        return host
    try:
        return host.encode("idna").decode("ascii")
    except UnicodeError:
        return host


def email_domain(s: str) -> str | None:
    if not _EMAIL.match(s):
        return None
    return _idna(s.rsplit("@", 1)[1].rstrip())


def _domain(s: str) -> str | None:
    """That of one address, whose mailbox may be in quotes and then say anything."""
    if (m := _BOX.match(s)) is not None:
        s = "x" + s[m.end() :]
    return email_domain(s)


def _listed(s: str) -> list[str]:
    out: list[str] = []
    named: list[str] = []  # in the present entry: the domains of the addresses in <>,
    bare: list[str] = []  # of those without,
    loose: list[str] = []  # and of those of them that are not in quotes,
    words = stray = False  # anything else, and such of it as is not in quotes
    for m in _PARTS.finditer(s + ","):
        part = m[0]
        if part[0] in ",;":
            if words and not named:
                return []
            before = bare if stray else loose  # quotes make a name if nothing else is said
            out += [*named, *(d for d in before if d not in named)] if named else bare
            named, bare, loose, words, stray = [], [], [], False, False
        elif part in _OPEN:
            return []
        elif part[0] == "(" or part.isspace():
            continue
        elif part[0] == "<":
            if (domain := _domain(part[1:-1].strip())) is None:
                return []
            named.append(domain)
        elif named:  # it goes on after the address
            return []
        else:
            mailbox = part[0] == '"' and part[-1] != '"'
            quoted = part[0] == '"' and not mailbox
            for said in [part] if mailbox else part.strip('"').split():
                if (domain := _domain(said)) is None:
                    words = True
                    if quoted:
                        continue
                    stray = True
                    domain = _idna(said.partition("@")[2])  # no address, but some send to it
                if domain:
                    bare.append(domain)
                    if not quoted:
                        loose.append(domain)
    return out


def address_domains(s: str) -> list[str]:
    """The domain of each address in a text that is nothing but addresses, written as in the header
    of a mail: with a name (``AP <ap@acme.example>``), a comment, quotes or blanks around it, or
    several in one text. An address in front of the one in ``<>`` counts as well, since some send to
    it, unless nothing but a name in quotes stands there. A text that says anything else has none,
    also when it mentions an address, unless it reads as one on the whole
    (``x,ap@acme.example``)."""
    if "@" not in s:
        return []
    whole = email_domain(s)
    if whole is not None and _MARKS.search(s) is None:
        return [whole]
    return _listed(s) or ([] if whole is None else [whole])


def url_host(s: str) -> str | None:
    """The host a link leads to, read as browsers do: a backslash is a slash, any number of them may
    follow the scheme, also none, and tabs and line ends count for nothing."""
    s = s.strip()
    if (m := _LINK.match(s)) is None:
        return None
    try:
        host = urlsplit("https://" + s[m.end() :].replace("\\", "/")).hostname
    except ValueError:
        return None
    return _idna(host) if host and host.split() == [host] else None


def try_number(v: object) -> float | None:
    """Parse ``v`` as a number, or ``None``. Never raises.

    Bools are not numbers. Ints too large for a float saturate to ``+/-inf`` (as does
    ``"1e999"``); callers treat non-finite values separately.
    """
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        try:
            return float(v)
        except OverflowError:  # int too large for a float: saturate to +/-inf
            return float("inf") if v > 0 else float("-inf")
    if isinstance(v, float):
        return v
    if isinstance(v, str) and _NUMERIC.match(v.strip()):
        return float(v)
    return None
