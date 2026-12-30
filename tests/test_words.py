from __future__ import annotations

import json
from pathlib import Path

from pii_redaction import words

CASES = json.loads((Path(__file__).parent / "words_cases.json").read_text(encoding="utf-8"))


def test_split_and_pieces_match_the_shared_cases() -> None:
    for case in CASES["split"]:
        ws = words.split(case["text"])
        assert [list(w) for w in ws] == case["words"]
        assert words.pieces(case["text"], ws) == case["pieces"]


def test_pieces_put_the_text_back_together_up_to_trailing_whitespace() -> None:
    text = "Jan Kowalski,\n\nul. Długa 5  "
    assert "".join(words.pieces(text, words.split(text))) == text.rstrip()


def test_windows_match_the_shared_cases() -> None:
    for case in CASES["windows"]:
        got = words.windows(case["n_tokens"], case["budget"], case["overlap"])
        assert [list(w) for w in got] == case["windows"]


def test_windows_cover_every_word_within_the_budget() -> None:
    n_tokens = [1, 3, 2, 2, 4, 1, 1, 2, 3, 1]
    got = words.windows(n_tokens, 6, 2)
    assert {i for a, b in got for i in range(a, b)} == set(range(len(n_tokens)))
    assert all(sum(n_tokens[a:b]) <= 6 for a, b in got)
