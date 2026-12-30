"""The trained tagger on whole texts: windows in, per-word scores out, spans decoded.

The same path for PyTorch (evaluation) and ONNX Runtime (the export's parity check). A word
seen by two overlapping windows gets the mean of its scores in both.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from pii_redaction import words
from pii_redaction.rules import Span
from pii_redaction.tagging import Floats, Window, decode, features
from pii_redaction.words import Tokenizer

# input ids [batch, seq] and attention mask -> logits [batch, seq, tags]
Forward = Callable[[np.ndarray, np.ndarray], Floats]


def batches(windows: Sequence[Window], size: int, pad: int) -> list[tuple[np.ndarray, np.ndarray]]:
    out = []
    for i in range(0, len(windows), size):
        chunk = windows[i : i + size]
        width = max(len(w.input_ids) for w in chunk)
        ids = np.full((len(chunk), width), pad, dtype=np.int64)
        mask = np.zeros((len(chunk), width), dtype=np.int64)
        for k, w in enumerate(chunk):
            ids[k, : len(w.input_ids)] = w.input_ids
            mask[k, : len(w.input_ids)] = 1
        out.append((ids, mask))
    return out


def word_scores(
    windows: Sequence[Window], logits: Sequence[Floats], n_words: int, n_tags: int
) -> Floats:
    """[n_words, n_tags]: each word's first-token logits, averaged over the windows it is in.

    A word no window gave a token to scores 0 everywhere, which decodes as O (tag 0).
    """
    total = np.zeros((n_words, n_tags), dtype=np.float32)
    seen = np.zeros(n_words, dtype=np.float32)
    for w, out in zip(windows, logits, strict=True):
        for k, pos in enumerate(w.word_tokens):
            if pos >= 0:
                total[w.first_word + k] += out[pos]
                seen[w.first_word + k] += 1
    mean: Floats = (total / np.maximum(seen, 1)[:, None]).astype(np.float32)
    return mean


def tag_texts(  # noqa: PLR0913 (the tokenizer's ids come in so this stays framework-free)
    texts: Sequence[str],
    tokenizer: Tokenizer,
    forward: Forward,
    *,
    special: tuple[int, int, int],
    max_length: int,
    overlap: int,
    batch_size: int = 32,
) -> list[list[Span]]:
    """Spans the model finds in each text. `special` is (bos, eos, pad)."""
    bos, eos, pad = special
    encoded = [words.encode(tokenizer, t) for t in texts]
    per_text = [features(ids, None, max_length, overlap, bos=bos, eos=eos) for _, ids in encoded]
    flat = [w for ws in per_text for w in ws]
    logits: list[Floats] = []
    for ids, mask in batches(flat, batch_size, pad):
        logits += list(forward(ids, mask))
    out: list[list[Span]] = []
    i = 0
    for text, (ws, _), wins in zip(texts, encoded, per_text, strict=True):
        chunk, i = logits[i : i + len(wins)], i + len(wins)
        if not ws:
            out.append([])
            continue
        out.append(decode(text, ws, word_scores(wins, chunk, len(ws), chunk[0].shape[-1])))
    return out
