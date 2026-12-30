"""Check digits of the identifiers the rules recognise, and generators that respect them.

Validation is what makes a rule more than a pattern: an 11-digit order number passes the PESEL
pattern, and its check digit fails nine times in ten. `web/rules.js` has the same functions;
`tests/rules_cases.json` keeps the two in step.
"""

from __future__ import annotations

import datetime as dt
import random
import string

# Length of a full IBAN per country, for the countries the demo writes in and their neighbours.
IBAN_LENGTH = {
    "AT": 20, "BE": 16, "BG": 22, "CH": 21, "CY": 28, "CZ": 24, "DE": 22, "DK": 18, "EE": 20,
    "ES": 24, "FI": 18, "FR": 27, "GB": 22, "GR": 27, "HR": 21, "HU": 28, "IE": 22, "IT": 27,
    "LT": 20, "LU": 20, "LV": 21, "MT": 31, "NL": 18, "NO": 15, "PL": 28, "PT": 25, "RO": 24,
    "SE": 24, "SI": 19, "SK": 24,
}  # fmt: skip


def _mod97(digits: str) -> int:
    rest = 0
    for i in range(0, len(digits), 7):
        rest = int(str(rest) + digits[i : i + 7]) % 97
    return rest


def _iban_digits(iban: str) -> str:
    """The IBAN rearranged for mod 97: the first four characters moved to the end, A=10 … Z=35."""
    moved = iban[4:] + iban[:4]
    return "".join(str(int(c, 36)) for c in moved)


def iban_valid(compact: str) -> bool:
    """An IBAN without spaces: known country, its length, check digits (ISO 13616, mod 97 = 1)."""
    if len(compact) < 5 or not compact[:2].isalpha() or not compact[2:4].isdigit():
        return False
    if IBAN_LENGTH.get(compact[:2]) != len(compact) or not compact.isalnum():
        return False
    return _mod97(_iban_digits(compact.upper())) == 1


def iban_of(country: str, bban: str) -> str:
    """The IBAN of a country code and a BBAN: the two check digits computed and put between."""
    check = 98 - _mod97(_iban_digits(f"{country}00{bban}"))
    return f"{country}{check:02d}{bban}"


def make_iban(country: str, rng: random.Random) -> str:
    """A well-formed IBAN of `country` with random digits: valid check digits, no real bank."""
    bban = "".join(rng.choice(string.digits) for _ in range(IBAN_LENGTH[country] - 4))
    return iban_of(country, bban)


def luhn_valid(digits: str) -> bool:
    total = 0
    for i, c in enumerate(reversed(digits)):
        d = int(c) * (2 if i % 2 else 1)
        total += d - 9 if d > 9 else d
    return total % 10 == 0


def luhn_digit(body: str) -> str:
    """The digit that makes `body` + digit pass the Luhn check."""
    return str(next(d for d in range(10) if luhn_valid(body + str(d))))


CARD_PREFIXES = {"visa": ("4",), "mastercard": ("51", "52", "53", "54", "55"), "amex": ("34", "37")}


def card_valid(digits: str) -> bool:
    """13 to 19 digits, the first one of a payment network (2 to 6), and the Luhn check."""
    return 13 <= len(digits) <= 19 and digits[0] in "23456" and luhn_valid(digits)


def make_card(rng: random.Random) -> str:
    network = rng.choice(["visa", "visa", "mastercard", "mastercard", "amex"])
    prefix = rng.choice(CARD_PREFIXES[network])
    length = 15 if network == "amex" else 16
    body = prefix + "".join(rng.choice(string.digits) for _ in range(length - len(prefix) - 1))
    return body + luhn_digit(body)


def _date(year: int, month: int, day: int) -> bool:
    try:
        dt.date(year, month, day)
    except ValueError:
        return False
    return True


PESEL_WEIGHTS = (1, 3, 7, 9, 1, 3, 7, 9, 1, 3)
# The month field of a PESEL adds 80, 0, 20, 40 or 60 for the 1800s, 1900s, 2000s, 2100s, 2200s.
PESEL_CENTURY = {80: 1800, 0: 1900, 20: 2000, 40: 2100, 60: 2200}


def pesel_valid(digits: str) -> bool:
    """Polish PESEL: 11 digits, a real birth date in the first six, the weighted check digit."""
    if len(digits) != 11 or not digits.isdigit():
        return False
    year, month, day = int(digits[:2]), int(digits[2:4]), int(digits[4:6])
    offset = next((o for o in PESEL_CENTURY if 0 < month - o <= 12), None)
    if offset is None or not _date(PESEL_CENTURY[offset] + year, month - offset, day):
        return False
    total = sum(int(d) * w for d, w in zip(digits, PESEL_WEIGHTS, strict=False))
    return (10 - total % 10) % 10 == int(digits[10])


def make_pesel(born: dt.date, female: bool, rng: random.Random) -> str:
    offset = next(o for o, c in PESEL_CENTURY.items() if c <= born.year < c + 100)
    head = f"{born.year % 100:02d}{born.month + offset:02d}{born.day:02d}"
    serial = f"{rng.randrange(1000):03d}{rng.choice('02468' if female else '13579')}"
    total = sum(int(d) * w for d, w in zip(head + serial, PESEL_WEIGHTS, strict=True))
    return head + serial + str((10 - total % 10) % 10)


def _lt_check(digits: str) -> int:
    for weights in ((1, 2, 3, 4, 5, 6, 7, 8, 9, 1), (3, 4, 5, 6, 7, 8, 9, 1, 2, 3)):
        rest = sum(int(d) * w for d, w in zip(digits, weights, strict=False)) % 11
        if rest != 10:
            return rest
    return 0


def lt_code_valid(digits: str) -> bool:
    """Lithuanian asmens kodas: sex and century digit 1 to 6, a real birth date, the check digit."""
    if len(digits) != 11 or not digits.isdigit() or digits[0] not in "123456":
        return False
    century = 1800 + 100 * ((int(digits[0]) - 1) // 2)
    if not _date(century + int(digits[1:3]), int(digits[3:5]), int(digits[5:7])):
        return False
    return _lt_check(digits) == int(digits[10])


def make_lt_code(born: dt.date, female: bool, rng: random.Random) -> str:
    first = 2 * ((born.year - 1800) // 100) + (2 if female else 1)
    head = f"{first}{born.year % 100:02d}{born.month:02d}{born.day:02d}{rng.randrange(1000):03d}"
    return head + str(_lt_check(head))


def de_tax_id_valid(digits: str) -> bool:
    """German Steuer-ID: 11 digits, no leading 0, the ISO 7064 MOD 11,10 check digit.

    In the first ten digits one digit appears twice or three times and every other once.
    """
    if len(digits) != 11 or not digits.isdigit() or digits[0] == "0":
        return False
    counts = sorted((digits[:10].count(d) for d in set(digits[:10])), reverse=True)
    if counts[0] not in (2, 3) or counts[1:] != [1] * len(counts[1:]):
        return False
    return _iso7064_mod11_10(digits[:10]) == int(digits[10])


def _iso7064_mod11_10(digits: str) -> int:
    product = 10
    for d in digits:
        total = (int(d) + product) % 10 or 10
        product = (total * 2) % 11
    return (11 - product) % 10


def make_de_tax_id(rng: random.Random) -> str:
    while True:
        digits = [rng.randrange(1, 10)] + [rng.randrange(10) for _ in range(9)]
        body = "".join(map(str, digits))
        candidate = body + str(_iso7064_mod11_10(body))
        if de_tax_id_valid(candidate):
            return candidate


def fr_nir_valid(compact: str) -> bool:
    """French NIR (numéro de sécurité sociale): 13 characters, then the key 97 - n mod 97.

    Corsica writes 2A or 2B as the département; for the key they count as 19 and 18.
    """
    if len(compact) != 15 or compact[0] not in "12" or not compact[13:].isdigit():
        return False
    body = compact[:13].replace("2A", "19", 1).replace("2B", "18", 1)
    if not body.isdigit() or not 1 <= int(compact[3:5]) <= 12:
        return False
    return 97 - int(body) % 97 == int(compact[13:])


def make_fr_nir(born: dt.date, female: bool, rng: random.Random) -> str:
    body = (
        f"{2 if female else 1}{born.year % 100:02d}{born.month:02d}"
        f"{rng.randrange(1, 96):02d}{rng.randrange(1, 990):03d}{rng.randrange(1, 1000):03d}"
    )
    return f"{body}{97 - int(body) % 97:02d}"


DNI_LETTERS = "TRWAGMYFPDXBNJZSQVHLCKE"


def es_dni_valid(compact: str) -> bool:
    """Spanish DNI (8 digits and a letter) or NIE (X, Y or Z, 7 digits, a letter): mod 23."""
    if len(compact) != 9:
        return False
    number = compact[:8]
    if number[0] in "XYZ":
        number = str("XYZ".index(number[0])) + number[1:]
    return number.isdigit() and DNI_LETTERS[int(number) % 23] == compact[8]


def make_es_dni(rng: random.Random) -> str:
    number = rng.randrange(10**8)
    return f"{number:08d}{DNI_LETTERS[number % 23]}"


# UK National Insurance number: two letters, six digits, A to D. No check digit: the letter
# rules are the whole validation (the first letter never D, F, I, Q, U, V, the second never
# D, F, I, O, Q, U, V, and a few pairs never issued).
NINO_FIRST = "ABCEGHJKLMNOPRSTWXYZ"
NINO_SECOND = "ABCEGHJKLMNPRSTWXYZ"
NINO_NOT_ISSUED = {"BG", "GB", "KN", "NK", "NT", "TN", "ZZ"}


def uk_nino_valid(compact: str) -> bool:
    return (
        len(compact) == 9
        and compact[0] in NINO_FIRST
        and compact[1] in NINO_SECOND
        and compact[:2] not in NINO_NOT_ISSUED
        and compact[2:8].isdigit()
        and compact[8] in "ABCD"
    )


def make_uk_nino(rng: random.Random) -> str:
    while True:
        pair = rng.choice(NINO_FIRST) + rng.choice(NINO_SECOND)
        if pair not in NINO_NOT_ISSUED:
            return f"{pair}{rng.randrange(10**6):06d}{rng.choice('ABCD')}"
