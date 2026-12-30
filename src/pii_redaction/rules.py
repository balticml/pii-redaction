"""The rule layer: identifiers with a fixed shape, accepted only when their check digits hold.

    e-mail       a plain address pattern
    IBAN         country, check digits, the country's length, mod 97 (spaces every 4 allowed)
    card         13 to 19 digits in groups, a network's first digit, the Luhn check
    national ID  PESEL, Lithuanian asmens kodas, German Steuer-ID, French NIR, Spanish DNI/NIE
                 (each with its check digit) and the UK National Insurance number (letter rules)
    phone        9 to 15 digits in a phone number's shape (`phone_valid`)

Where two rules claim the same characters, the first in that list wins. `web/rules.js` is the
same code for the browser; `tests/rules_cases.json` is run by both test suites.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from typing import NamedTuple

from pii_redaction import checksums as cs

LABELS = ("NAME", "ADDRESS", "BIRTHDATE", "EMAIL", "PHONE", "IBAN", "CARD", "ID")


class Span(NamedTuple):
    start: int
    end: int
    label: str


# Python's [^\W_] is a Unicode letter or digit, like [\p{L}\p{N}] in the browser. Digits are
# written [0-9]: Python's \d would also take other scripts' digits, the browser's does not.
NOT_AFTER = r"(?<![^\W_])"
NOT_BEFORE = r"(?![^\W_])"

EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
IBAN = re.compile(NOT_AFTER + r"[A-Za-z]{2}[0-9]{2}(?: ?[A-Za-z0-9]){11,30}")  # any case
CARD = re.compile(r"(?<![0-9])[0-9](?:[ -]?[0-9]){12,22}(?![0-9])")
ELEVEN_DIGITS = re.compile(
    NOT_AFTER + r"(?:[0-9]{11}|[0-9]{2} [0-9]{3} [0-9]{3} [0-9]{3})" + NOT_BEFORE
)
FR_NIR = re.compile(
    NOT_AFTER
    + r"[12] ?[0-9]{2} ?[0-9]{2} ?(?:[0-9]{2}|2A|2B) ?[0-9]{3} ?[0-9]{3} ?[0-9]{2}"
    + NOT_BEFORE
)
ES_DNI = re.compile(NOT_AFTER + r"(?:[0-9]{8}|[XYZ]-?[0-9]{7})-?[A-Z]" + NOT_BEFORE)
UK_NINO = re.compile(NOT_AFTER + r"[A-Z]{2} ?[0-9]{2} ?[0-9]{2} ?[0-9]{2} ?[A-D]" + NOT_BEFORE)
PHONE = re.compile(NOT_AFTER + r"(?<!\+)(?:\+|\()?[0-9][0-9 ()./-]{7,22}[0-9]" + NOT_BEFORE)
PHONE_DIGITS = (9, 15)
AREA_CODE = re.compile(
    r"(?:\+[0-9]{1,3} ?)?\(0?[0-9]{1,4}\) ?[0-9 /-]+"
)  # (58) 341 22 07, +49 (0)171 …
DOTTED = re.compile(r"0[0-9](?:\.[0-9]{2}){4}")  # 07.62.18.44.03
SPACED = re.compile(r"[0-9]{1,5}(?: [0-9]{1,5}){2,}")  # 604 118 273, 8 655 20417


def _compact(text: str) -> str:
    return re.sub(r"[ -]", "", text)


def find_emails(text: str) -> Iterator[Span]:
    for m in EMAIL.finditer(text):
        yield Span(m.start(), m.end(), "EMAIL")


def find_ibans(text: str) -> Iterator[Span]:
    """The candidate is cut at the length its country prescribes, then checked."""
    for m in IBAN.finditer(text):
        length = cs.IBAN_LENGTH.get(m.group()[:2].upper())
        if length is None:
            continue
        seen = 0
        for i, c in enumerate(m.group()):
            seen += c != " "
            if seen == length:
                end = m.start() + i + 1
                break
        else:
            continue
        compact = _compact(text[m.start() : end]).upper()
        if not text[end : end + 1].isalnum() and cs.iban_valid(compact):
            yield Span(m.start(), end, "IBAN")


def find_cards(text: str) -> Iterator[Span]:
    """Groups are dropped from the end until the digits pass, so '4111 … 1111 12' still counts."""
    for m in CARD.finditer(text):
        groups = list(re.finditer(r"[0-9]+", m.group()))
        for n in range(len(groups), 0, -1):
            end = m.start() + groups[n - 1].end()
            if cs.card_valid(_compact(text[m.start() : end])):
                yield Span(m.start(), end, "CARD")
                break


def find_ids(text: str) -> Iterator[Span]:
    checks: list[tuple[re.Pattern[str], Callable[[str], bool]]] = [
        (
            ELEVEN_DIGITS,
            lambda d: cs.pesel_valid(d) or cs.lt_code_valid(d) or cs.de_tax_id_valid(d),
        ),
        (FR_NIR, cs.fr_nir_valid),
        (ES_DNI, cs.es_dni_valid),
        (UK_NINO, cs.uk_nino_valid),
    ]
    for pattern, valid in checks:
        for m in pattern.finditer(text):
            if valid(_compact(m.group())):
                yield Span(m.start(), m.end(), "ID")


def phone_valid(candidate: str) -> bool:
    """9 to 15 digits written the way phone numbers are, so that order numbers and dates stay out.

    That is an international prefix, a leading 0 or an area code in brackets, groups separated
    by spaces, or French pairs with dots. Hyphens or slashes alone are not enough.
    """
    digits = sum(c.isdigit() for c in candidate)
    if not PHONE_DIGITS[0] <= digits <= PHONE_DIGITS[1]:
        return False
    if "(" in candidate or ")" in candidate:
        return AREA_CODE.fullmatch(candidate) is not None
    if "." in candidate:
        return DOTTED.fullmatch(candidate) is not None
    if candidate.startswith(("+", "0")):
        return True
    return SPACED.fullmatch(candidate) is not None


def find_phones(text: str) -> Iterator[Span]:
    for m in PHONE.finditer(text):
        if phone_valid(m.group()):
            yield Span(m.start(), m.end(), "PHONE")


FINDERS = (find_emails, find_ibans, find_cards, find_ids, find_phones)  # in order of precedence


def find(text: str) -> list[Span]:
    """Every identifier the rules accept in `text`, left to right, without overlaps."""
    taken: list[Span] = []
    for finder in FINDERS:
        for span in finder(text):
            if not any(span.start < t.end and t.start < span.end for t in taken):
                taken.append(span)
    return sorted(taken)


def merge(model: list[Span], rules: list[Span]) -> list[Span]:
    """The model's spans and the rules' in one list; overlapping spans become one.

    A merged span covers both and takes the rule's label when a rule is part of it, since a
    checksum is the stronger evidence. Missing a detail costs more than a wider bar.
    """
    ranked = sorted([(s, 1) for s in rules] + [(s, 0) for s in model])
    out: list[tuple[Span, int]] = []
    for span, from_rule in ranked:
        if out and span.start < out[-1][0].end:
            last, last_rule = out[-1]
            label = last.label if last_rule >= from_rule else span.label
            out[-1] = (Span(last.start, max(last.end, span.end), label), max(last_rule, from_rule))
        else:
            out.append((span, from_rule))
    return [s for s, _ in out]
