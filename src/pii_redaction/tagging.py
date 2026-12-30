"""Spans to word labels and back: the BIO scheme the tagger is trained on, and its decoding.

A word inside a detail is `B-<LABEL>` where the detail starts and `I-<LABEL>` after; every other
word is `O`. Only a word's first token carries the label, so a long surname split into five
tokens counts once. `web/tagging.js` decodes the same way.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from pii_redaction.rules import LABELS, Span
from pii_redaction.words import Word, windows

TAGS = ("O", *(f"{p}-{label}" for label in LABELS for p in ("B", "I")))
TAG_ID = {t: i for i, t in enumerate(TAGS)}
IGNORE = -100  # tokens that carry no label: specials and every token after a word's first

Floats = npt.NDArray[np.float32]


def word_tags(words: Sequence[Word], spans: Sequence[Span]) -> list[int]:
    """The tag id of every word. A word that a span only partly covers counts as inside it."""
    tags = [TAG_ID["O"]] * len(words)
    for span in spans:
        inside = [i for i, w in enumerate(words) if w.start < span.end and span.start < w.end]
        for k, i in enumerate(inside):
            tags[i] = TAG_ID[f"{'B' if k == 0 else 'I'}-{span.label}"]
    return tags


class Window(NamedTuple):
    """One model input: whole words `first_word` onwards, as many as fit."""

    first_word: int
    input_ids: list[int]
    word_tokens: list[int]  # position of each word's first token in input_ids, -1 if it has none
    labels: list[int]


def features(  # noqa: PLR0913 (the special ids are the tokenizer's, passed in to keep it out)
    ids: Sequence[Sequence[int]],
    tags: Sequence[int] | None,
    max_length: int,
    overlap: int,
    *,
    bos: int,
    eos: int,
) -> list[Window]:
    """The windows of one text, each `max_length` tokens at most with the two special tokens.

    A single word longer than a window is cut. Without `tags` every label is IGNORE.
    """
    out = []
    for a, b in windows([len(t) for t in ids], max_length - 2, overlap):
        input_ids, firsts, labels = [bos], [], [IGNORE]
        for i in range(a, b):
            piece = list(ids[i][: max(0, max_length - 1 - len(input_ids))])
            firsts.append(len(input_ids) if piece else -1)
            if piece:
                labels += [tags[i] if tags is not None else IGNORE] + [IGNORE] * (len(piece) - 1)
            input_ids += piece
        input_ids.append(eos)
        labels.append(IGNORE)
        out.append(Window(a, input_ids, firsts, labels))
    return out


def decode(text: str, words: Sequence[Word], scores: Floats) -> list[Span]:
    """Spans from per-word tag scores ([words, tags]); an I- without its B- starts a span.

    Punctuation at either end of a span is left out and a span of punctuation only is
    dropped: a bar over "." or "-" hides nothing.
    """
    runs: list[tuple[int, int, str]] = []  # first word, last word, label
    for i, tag_id in enumerate(scores.argmax(-1).tolist()):
        tag = TAGS[tag_id]
        if tag == "O":
            continue
        label = tag[2:]
        if tag.startswith("I-") and runs and runs[-1][2] == label and runs[-1][1] == i - 1:
            runs[-1] = (runs[-1][0], i, label)
        else:
            runs.append((i, i, label))
    spans = []
    for a, b, label in runs:
        kept = [w for w in words[a : b + 1] if text[w.start : w.end].isalnum()]
        if kept:
            spans.append(Span(kept[0].start, kept[-1].end, label))
    return spans
