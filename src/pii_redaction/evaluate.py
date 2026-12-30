"""Score a run on the held-out texts and the hand-written messages, three ways.

    pii-eval --run runs/<dir>

    rules         the rule layer alone (`rules.py`), the obvious baseline
    model         the tagger alone
    model+rules   both, merged (`rules.merge`): what the widget does

Writes `<run>/eval/<set>.json` (scores overall and per language) and `<run>/eval/<set>-errors.json`
(every missed detail and every stray bar of model+rules).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from pii_redaction import data, metrics, rules
from pii_redaction.cli import parser, prepare_console
from pii_redaction.files import read_json, write_json
from pii_redaction.predict import Forward, tag_texts
from pii_redaction.rules import Span


def torch_forward(model: torch.nn.Module, device: str) -> Forward:
    @torch.no_grad()
    def forward(ids: np.ndarray, mask: np.ndarray) -> np.ndarray:
        out = model(
            input_ids=torch.from_numpy(ids).to(device),
            attention_mask=torch.from_numpy(mask).to(device),
        )
        logits: np.ndarray = out.logits.float().cpu().numpy()
        return logits

    return forward


def model_tagger(run_dir: Path) -> Callable[[Sequence[str]], list[list[Span]]]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_dir = run_dir / "model"
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = (
        AutoModelForTokenClassification.from_pretrained(model_dir, reference_compile=False)
        .to(device)
        .eval()
    )
    summary = read_json(run_dir / "summary.json")
    special = (tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id)
    forward = torch_forward(model, device)

    def tag(texts: Sequence[str]) -> list[list[Span]]:
        return tag_texts(
            texts,
            tokenizer,
            forward,
            special=special,
            max_length=summary["max_length"],
            overlap=summary["overlap"],
        )

    return tag


def report(rows: Sequence[data.Row], pred: Sequence[Sequence[Span]]) -> dict[str, Any]:
    texts = [r["text"] for r in rows]
    gold = [r["spans"] for r in rows]
    out: dict[str, Any] = {"all": metrics.score(texts, gold, pred)}
    for lang in sorted({r["lang"] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r["lang"] == lang]
        out[lang] = metrics.score(
            [texts[i] for i in idx], [gold[i] for i in idx], [pred[i] for i in idx]
        )
    return out


def eval_sets(data_dir: Path = data.DATA_DIR) -> dict[str, list[data.Row]]:
    return {"test": data.read_split("test", data_dir), "hand_written": data.load_realistic()}


def run(run_dir: Path, data_dir: Path = data.DATA_DIR) -> dict[str, Any]:
    tag = model_tagger(run_dir)
    results: dict[str, Any] = {}
    for name, rows in eval_sets(data_dir).items():
        texts = [r["text"] for r in rows]
        by_rules = [rules.find(t) for t in texts]
        by_model = tag(texts)
        merged = [rules.merge(m, r) for m, r in zip(by_model, by_rules, strict=True)]
        results[name] = {
            "rules": report(rows, by_rules),
            "model": report(rows, by_model),
            "model+rules": report(rows, merged),
        }
        write_json(run_dir / "eval" / f"{name}.json", results[name])
        write_json(run_dir / "eval" / f"{name}-errors.json", metrics.errors(rows, merged))
    return results


def main(argv: list[str] | None = None) -> None:
    prepare_console()
    p = parser(__doc__)
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--data-dir", type=Path, default=data.DATA_DIR)
    a = p.parse_args(argv)
    for name, systems in run(a.run, a.data_dir).items():
        for system, r in systems.items():
            s = r["all"]
            print(
                f"{name:13} {system:12} caught {s['caught']}  precise {s['precise']}  "
                f"exact F1 {s['exact_f1']}"
            )


if __name__ == "__main__":
    main()
