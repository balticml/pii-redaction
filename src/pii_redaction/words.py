"""Words: the unit the tagger labels, split the same way here and in `web/words.js`.

A word is a run of letters and digits or a single other character; whitespace separates words
and belongs to none. Each word is tokenized on its own together with the whitespace before it,
so every token belongs to exactly one word and a word's character offsets are known without a
tokenizer offset mapping, which transformers.js does not provide. Training, evaluation and the
browser all go through this, so the model never sees a tokenization it was not trained on.
`tests/words_cases.json` is read by both test suites.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import NamedTuple, Protocol

WORD = re.compile(r"[^\W_]+|[^\w\s]|_")


class Word(NamedTuple):
    start: int
    end: int


class Tokenizer(Protocol):
    def __call__(self, text: list[str], *, add_special_tokens: bool) -> dict[str, list[list[int]]]:
        """Hugging Face's batch call: one list of ids per text."""


def split(text: str) -> list[Word]:
    return [Word(m.start(), m.end()) for m in WORD.finditer(text)]


def pieces(text: str, words: Sequence[Word]) -> list[str]:
    """Each word with the whitespace before it: what the tokenizer sees for that word."""
    out, prev = [], 0
    for w in words:
        out.append(text[prev : w.end])
        prev = w.end
    return out


def windows(n_tokens: Sequence[int], budget: int, overlap: int) -> list[tuple[int, int]]:
    """Word ranges [a, b) whose tokens fit in `budget`, overlapping by `overlap` words.

    A detail cut by the end of one window is whole in the next. A single word longer than the
    budget gets a window of its own (and is cut by the caller).
    """
    out: list[tuple[int, int]] = []
    a = 0
    while a < len(n_tokens):
        b, used = a, 0
        while b < len(n_tokens) and (b == a or used + n_tokens[b] <= budget):
            used += n_tokens[b]
            b += 1
        out.append((a, b))
        if b == len(n_tokens):
            break
        a = max(a + 1, b - overlap)
        while a < b and sum(n_tokens[a : b + 1]) > budget:  # the next window must reach past b
            a += 1
    return out


def encode(tokenizer: Tokenizer, text: str) -> tuple[list[Word], list[list[int]]]:
    """The words of `text` and the token ids of each, without special tokens."""
    words = split(text)
    if not words:
        return [], []
    return words, tokenizer(pieces(text, words), add_special_tokens=False)["input_ids"]
