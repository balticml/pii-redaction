from __future__ import annotations

import numpy as np

from pii_redaction import words
from pii_redaction.rules import Span
from pii_redaction.tagging import IGNORE, TAG_ID, TAGS, Floats, decode, features, word_tags


def one_hot(tags: list[str]) -> Floats:
    out = np.zeros((len(tags), len(TAGS)), dtype=np.float32)
    for i, t in enumerate(tags):
        out[i, TAG_ID[t]] = 1
    return out


def test_tags_round_trip_through_decode() -> None:
    text = "Dear Anna Nowak, call +48 501 234 567."
    spans = [Span(5, 15, "NAME"), Span(22, 37, "PHONE")]
    ws = words.split(text)
    tags = [TAGS[t] for t in word_tags(ws, spans)]
    # the "+" is punctuation at the edge: left out, as the rules' span covers it anyway
    assert decode(text, ws, one_hot(tags)) == [spans[0], Span(23, 37, "PHONE")]


def test_a_word_partly_inside_a_span_counts_as_inside() -> None:
    ws = words.split("Kowalskiego")
    assert word_tags(ws, [Span(0, 8, "NAME")]) == [TAG_ID["B-NAME"]]


def test_only_a_words_first_token_carries_its_label() -> None:
    [w] = features([[10, 11, 12], [13]], [TAG_ID["B-NAME"], TAG_ID["O"]], 16, 2, bos=1, eos=2)
    assert w.input_ids == [1, 10, 11, 12, 13, 2]
    assert w.word_tokens == [1, 4]
    assert w.labels == [IGNORE, TAG_ID["B-NAME"], IGNORE, IGNORE, TAG_ID["O"], IGNORE]


def test_a_word_longer_than_a_window_is_cut() -> None:
    wins = features([list(range(10, 30))], None, 8, 2, bos=1, eos=2)
    assert len(wins[0].input_ids) == 8


def test_punctuation_at_the_ends_of_a_span_is_dropped() -> None:
    text = ", Anna . -"
    spans = decode(text, words.split(text), one_hot(["B-NAME", "I-NAME", "I-NAME", "B-CARD"]))
    assert spans == [Span(2, 6, "NAME")]
