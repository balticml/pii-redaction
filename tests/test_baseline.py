from __future__ import annotations

import json

from pii_redaction import baseline
from pii_redaction.rules import Span

TEXT = "Anna Nowak wrote. Call ANNA  NOWAK on 604 118 273."


def answer(*details: tuple[str, str]) -> str:
    return json.dumps({"details": [{"text": t, "type": k} for t, k in details]})


def test_every_exact_occurrence_of_a_copied_detail_is_marked() -> None:
    assert baseline.locate("a@b.example, again a@b.example", "a@b.example", "EMAIL") == [
        Span(0, 11, "EMAIL"),
        Span(19, 30, "EMAIL"),
    ]


def test_a_rewritten_detail_is_looked_up_with_whitespace_and_case_relaxed() -> None:
    assert baseline.locate(TEXT, "anna nowak", "NAME") == [
        Span(0, 10, "NAME"),
        Span(23, 34, "NAME"),
    ]
    assert baseline.locate(TEXT, " 604 118 273 ", "PHONE") == [Span(38, 49, "PHONE")]


def test_an_invented_or_empty_detail_counts_as_nothing() -> None:
    assert baseline.locate(TEXT, "Jan Kowalski", "NAME") == []
    assert baseline.locate(TEXT, "  ", "NAME") == []


def test_an_answer_becomes_sorted_spans_and_an_unknown_type_is_a_name() -> None:
    got = baseline.parse(TEXT, answer(("604 118 273", "PHONE"), ("Anna Nowak", "PERSON")))
    assert got == [Span(0, 10, "NAME"), Span(38, 49, "PHONE")]


def test_an_answer_that_is_not_the_asked_json_gives_no_spans() -> None:
    for bad in ["not json", "[]", '{"details": "Anna"}', '{"details": [7, {"text": 3}]}', "{}"]:
        assert baseline.parse(TEXT, bad) == []
