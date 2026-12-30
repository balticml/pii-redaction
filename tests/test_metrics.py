from __future__ import annotations

from pii_redaction import metrics
from pii_redaction.rules import Span

TEXT = "Anna Nowak, ul. Długa 5."
GOLD = [Span(0, 10, "NAME"), Span(12, 23, "ADDRESS")]


def test_a_detail_is_caught_whatever_the_label_and_punctuation_may_stay_visible() -> None:
    bars = [Span(0, 10, "ADDRESS"), Span(12, 14, "ADDRESS"), Span(16, 23, "NAME")]
    s = metrics.score([TEXT], [GOLD], [bars])
    assert s["caught"] == 1.0
    assert s["exact_f1"] == 0.0


def test_half_a_name_is_not_caught() -> None:
    s = metrics.score([TEXT], [GOLD], [[Span(0, 4, "NAME"), Span(12, 23, "ADDRESS")]])
    assert s["caught"] == 0.5
    assert s["by_label"]["NAME"]["caught"] == 0.0


def test_a_bar_on_nothing_lowers_precision() -> None:
    s = metrics.score([TEXT], [GOLD], [[*GOLD, Span(10, 11, "NAME")]])
    assert s["precise"] == round(2 / 3, 4)
    assert s["exact_f1"] == round(2 * (2 / 3) / (2 / 3 + 1), 4)


def test_errors_list_misses_and_strays() -> None:
    rows = [{"id": "x", "lang": "pl", "text": TEXT, "spans": GOLD}]
    [e] = metrics.errors(rows, [[Span(0, 10, "NAME"), Span(10, 11, "NAME")]])
    assert e["missed"] == [["ul. Długa 5", "ADDRESS"]]
    assert e["stray"] == [[",", "NAME"]]
