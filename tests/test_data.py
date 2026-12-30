from __future__ import annotations

import random

import pytest

from pii_redaction import data, rules

CARRIER = {
    "id": "pl-0042",
    "lang": "pl",
    "female": True,
    "female_2": False,
    "text": "Nazywam się {NAME}, PESEL {ID}. Konto: {IBAN}. Pozdrawiam, {NAME}",
}


def test_fill_marks_exactly_the_inserted_values() -> None:
    for seed in range(20):
        row = data.fill(CARRIER, random.Random(seed))
        texts = [row["text"][s:e] for s, e, _ in row["spans"]]
        assert [label for *_, label in row["spans"]] == ["NAME", "ID", "IBAN", "NAME"]
        assert texts[0] == texts[3]  # the same placeholder, the same person
        assert "{" not in row["text"]


def test_filled_identifiers_pass_the_rules() -> None:
    for seed in range(20):
        row = data.fill(CARRIER, random.Random(seed))
        found = {(s.start, s.end) for s in rules.find(row["text"])}
        assert {(s, e) for s, e, label in row["spans"] if label in ("ID", "IBAN")} <= found


def test_splits_are_by_carrier_one_in_ten() -> None:
    ids = [f"en-{i:04d}" for i in (0, 1, 2, 10, 11, 19)]
    assert [data.split_of(i) for i in ids] == [
        "test", "validation", "train", "test", "validation", "train",
    ]  # fmt: skip


def test_marked_text_becomes_text_and_spans() -> None:
    text, spans = data.parse_marked("Hi [[NAME|Anna]], call [[PHONE|604 118 273]].")
    assert text == "Hi Anna, call 604 118 273."
    assert [text[s.start : s.end] for s in spans] == ["Anna", "604 118 273"]


def test_an_unknown_label_is_an_error() -> None:
    with pytest.raises(ValueError, match="unknown label"):
        data.parse_marked("[[PET|Rex]]")


def test_the_hand_written_messages_parse_and_cover_every_language() -> None:
    rows = data.load_realistic()
    assert {r["lang"] for r in rows} == {"en", "pl", "de", "fr", "es", "lt"}
    for r in rows:
        assert all(0 <= s.start < s.end <= len(r["text"]) for s in r["spans"])
