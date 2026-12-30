from __future__ import annotations

import datetime as dt
import json
import random
from pathlib import Path
from typing import Any

import pytest

from pii_redaction import checksums as cs
from pii_redaction import rules, values
from pii_redaction.rules import Span

CASES = json.loads((Path(__file__).parent / "rules_cases.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", CASES["find"], ids=lambda c: c["text"][:30])
def test_rules_find_the_shared_cases(case: dict[str, Any]) -> None:
    assert [list(s) for s in rules.find(case["text"])] == case["spans"]


@pytest.mark.parametrize("case", CASES["merge"])
def test_merge_matches_the_shared_cases(case: dict[str, Any]) -> None:
    model = [Span(*s) for s in case["model"]]
    found = [Span(*s) for s in case["rules"]]
    assert [list(s) for s in rules.merge(model, found)] == case["merged"]


def changed_last(value: str) -> str:
    last = value[-1]
    if last.isdigit():
        return value[:-1] + str((int(last) + 1) % 10)
    return value[:-1] + ("B" if last == "A" else "A")


def test_generated_identifiers_pass_their_checks_and_a_changed_digit_fails() -> None:
    rng = random.Random(0)
    born = dt.date(1985, 3, 12)
    made = [
        (cs.make_iban("PL", rng), cs.iban_valid),
        (cs.make_card(rng), cs.card_valid),
        (cs.make_pesel(born, True, rng), cs.pesel_valid),
        (cs.make_lt_code(born, False, rng), cs.lt_code_valid),
        (cs.make_de_tax_id(rng), cs.de_tax_id_valid),
        (cs.make_fr_nir(born, True, rng), cs.fr_nir_valid),
        (cs.make_es_dni(rng), cs.es_dni_valid),
    ]
    for value, valid in made:
        assert valid(value), value
        assert not valid(changed_last(value)), value


def test_the_rules_find_every_generated_iban_in_a_sentence() -> None:
    rng = random.Random(1)
    for _ in range(50):
        iban = cs.make_iban(rng.choice(["PL", "DE", "LT", "FR", "ES"]), rng)
        text = f"Please pay into {iban} by Friday."
        assert [text[s.start : s.end] for s in rules.find(text)] == [iban]


def test_the_rules_find_every_generated_iban_of_every_language_as_written() -> None:
    rng = random.Random(2)
    for lang in values.LANGUAGES:
        for _ in range(20):
            iban = values.iban(lang, rng)  # GB with a bank code in letters, grouped or not
            text = f"Account: {iban}."
            assert [text[s.start : s.end] for s in rules.find(text)] == [iban]
