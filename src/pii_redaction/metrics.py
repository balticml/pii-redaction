"""How a redaction is scored: details caught, bars that hit a detail, exact spans.

caught     a detail counts as caught when every letter and digit of it is under some bar,
           whatever label the bar carries: a name hidden as ADDRESS is still hidden.
           This is the recall that matters, since a missed detail is the costly error.
precise    the share of bars that cover at least one character of a detail.
exact      a bar with the detail's start, end and label (F1), for comparing taggers.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from pii_redaction.rules import LABELS, Span


def covered(text: str, span: Span, bars: Sequence[Span]) -> bool:
    return all(
        not text[i].isalnum() or any(b.start <= i < b.end for b in bars)
        for i in range(span.start, span.end)
    )


def overlaps(a: Span, b: Span) -> bool:
    return a.start < b.end and b.start < a.end


def score(
    texts: Sequence[str], gold: Sequence[Sequence[Span]], pred: Sequence[Sequence[Span]]
) -> dict[str, Any]:
    """Counts and rates over a set; `by_label` breaks the recall down by the detail's label."""
    n_gold = n_caught = n_pred = n_hit = n_exact = 0
    by_label: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for text, g, p in zip(texts, gold, pred, strict=True):
        for span in g:
            hit = covered(text, span, p)
            n_gold += 1
            n_caught += hit
            by_label[span.label][0] += 1
            by_label[span.label][1] += hit
        n_pred += len(p)
        n_hit += sum(any(overlaps(b, s) for s in g) for b in p)
        n_exact += len(set(g) & set(p))
    exact_p = n_exact / n_pred if n_pred else 1.0
    exact_r = n_exact / n_gold if n_gold else 1.0
    return {
        "n_texts": len(texts),
        "n_details": n_gold,
        "n_bars": n_pred,
        "caught": _rate(n_caught, n_gold),
        "precise": _rate(n_hit, n_pred),
        "exact_f1": round(2 * exact_p * exact_r / (exact_p + exact_r), 4) if n_exact else 0.0,
        "by_label": {
            label: {
                "n": by_label[label][0],
                "caught": _rate(by_label[label][1], by_label[label][0]),
            }
            for label in LABELS
            if label in by_label
        },
    }


def _rate(k: int, n: int) -> float | None:
    return round(k / n, 4) if n else None


def errors(rows: Sequence[dict[str, Any]], pred: Sequence[Sequence[Span]]) -> list[dict[str, Any]]:
    """Every missed detail and every bar on nothing, for reading what went wrong."""
    out = []
    for row, p in zip(rows, pred, strict=True):
        text, gold = row["text"], row["spans"]
        missed = [[text[s.start : s.end], s.label] for s in gold if not covered(text, s, p)]
        stray = [
            [text[b.start : b.end], b.label] for b in p if not any(overlaps(b, s) for s in gold)
        ]
        if missed or stray:
            out.append({"id": row["id"], "lang": row["lang"], "missed": missed, "stray": stray})
    return out
