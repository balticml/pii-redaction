"""An open LLM asked to list the personal details, scored like the tagger.

    pii-baseline --model qwen2.5:7b-instruct-q4_K_M
    pii-baseline --model qwen2.5:7b-instruct-q4_K_M --test-per-language 50

Runs locally through Ollama (no API, no cost) on the hand-written messages and a seeded sample
of the held-out texts. The LLM answers with JSON, each detail copied as written; every place
the copied text occurs is marked. A detail the LLM rewrites (other spacing, another case) is
looked up again with whitespace and case relaxed; one it invents counts as nothing. Writes
`runs/<timestamp>-baseline-<model>/` with the same `eval/*.json` as `pii-eval`, plus
`answers.jsonl`.
"""

from __future__ import annotations

import json
import random
import re
import time
from pathlib import Path
from typing import Any

import httpx

from pii_redaction import data, evaluate, metrics
from pii_redaction.cli import parser, prepare_console
from pii_redaction.files import new_run_dir, write_json
from pii_redaction.rules import LABELS, Span

OLLAMA = "http://localhost:11434/api/chat"
PROMPT = """Find every personal detail in the text below: names of people, postal addresses, \
e-mail addresses, phone numbers, bank account numbers (IBAN), payment card numbers, national \
ID numbers and dates of birth. Company names, product names, order and invoice numbers are not \
personal details.

Answer with JSON only, in this form:
{"details": [{"text": "<the detail, copied exactly as it appears>", "type": "<one of: \
NAME, ADDRESS, EMAIL, PHONE, IBAN, CARD, ID, BIRTHDATE>"}]}
If there are none, answer {"details": []}.

Text:
"""


def locate(text: str, detail: str, label: str) -> list[Span]:
    """Every occurrence of `detail` in `text`; whitespace and case relaxed if it is not there."""
    detail = detail.strip()
    if not detail:
        return []
    spans = [Span(m.start(), m.end(), label) for m in re.finditer(re.escape(detail), text)]
    if spans:
        return spans
    loose = r"\s+".join(re.escape(part) for part in detail.split())
    return [Span(m.start(), m.end(), label) for m in re.finditer(loose, text, re.I)]


def parse(text: str, answer: str) -> list[Span]:
    try:
        details = json.loads(answer).get("details", [])
    except (json.JSONDecodeError, AttributeError):
        return []
    spans: set[Span] = set()
    for d in details if isinstance(details, list) else []:
        if isinstance(d, dict) and isinstance(d.get("text"), str):
            label = d.get("type") if d.get("type") in LABELS else "NAME"
            spans.update(locate(text, d["text"], str(label)))
    return sorted(spans)


def ask(client: httpx.Client, model: str, text: str) -> tuple[str, float]:
    t = time.perf_counter()
    response = client.post(
        OLLAMA,
        json={
            "model": model,
            "messages": [{"role": "user", "content": PROMPT + text}],
            "stream": False,
            "format": "json",
            # JSON mode can run on in whitespace; no honest answer here is longer than this
            "options": {"temperature": 0, "seed": 0, "num_predict": 1024},
        },
    )
    response.raise_for_status()
    return response.json()["message"]["content"], (time.perf_counter() - t) * 1000


def run(model: str, test_per_language: int) -> Path:
    sets = evaluate.eval_sets()
    rng = random.Random(0)
    by_lang: dict[str, list[data.Row]] = {}
    for row in sets["test"]:
        by_lang.setdefault(row["lang"], []).append(row)
    sets["test"] = [
        r for rows in by_lang.values() for r in rng.sample(rows, min(test_per_language, len(rows)))
    ]
    run_dir = new_run_dir("runs", f"baseline-{model.split(':', maxsplit=1)[0]}")
    answers: list[dict[str, Any]] = []
    with httpx.Client(timeout=600) as client:
        ask(client, model, "warm-up")
        for name, rows in sets.items():
            pred, ms = [], []
            for row in rows:
                answer, took = ask(client, model, row["text"])
                pred.append(parse(row["text"], answer))
                ms.append(took)
                answers.append({"set": name, "id": row["id"], "answer": answer, "ms": round(took)})
            report = evaluate.report(rows, pred)
            result = {model: report, "median_ms": round(sorted(ms)[len(ms) // 2])}
            write_json(run_dir / "eval" / f"{name}.json", result)
            write_json(run_dir / "eval" / f"{name}-errors.json", metrics.errors(rows, pred))
            s = report["all"]
            print(
                f"{name}: caught {s['caught']} precise {s['precise']} "
                f"exact F1 {s['exact_f1']}, {result['median_ms']} ms"
            )
    with (run_dir / "answers.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(a, ensure_ascii=False) + "\n" for a in answers)
    write_json(run_dir / "summary.json", {"model": model, "test_per_language": test_per_language})
    return run_dir


def main(argv: list[str] | None = None) -> None:
    prepare_console()
    p = parser(__doc__)
    p.add_argument("--model", default="qwen2.5:7b-instruct-q4_K_M")
    p.add_argument("--test-per-language", type=int, default=50)
    a = p.parse_args(argv)
    print(run(a.model, a.test_per_language))


if __name__ == "__main__":
    main()
