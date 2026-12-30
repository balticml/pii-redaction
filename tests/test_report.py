from __future__ import annotations

from pathlib import Path

import pytest

from pii_redaction import evaluate, report
from pii_redaction.files import write_json
from pii_redaction.rules import Span
from pii_redaction.values import LANGUAGES

LLM = "tiny-llm:1b"


@pytest.fixture
def results(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """One evaluated run, one baseline run and one export, with made-up scores.

    One text per language, a name and a phone number in each: the rules find the phone, the
    model both, the LLM the name.
    """
    monkeypatch.chdir(tmp_path)
    name, phone = Span(0, 4, "NAME"), Span(11, 22, "PHONE")
    rows = [
        {"id": f"{lang}-0", "lang": lang, "text": "Anna, tel. 604 118 273", "spans": [name, phone]}
        for lang in LANGUAGES
    ]
    systems = {
        "rules": evaluate.report(rows, [[phone]] * len(rows)),
        "model": evaluate.report(rows, [[name]] * len(rows)),
        "model+rules": evaluate.report(rows, [[name, phone]] * len(rows)),
    }
    run = Path("runs/20260101-000000-tiny")
    baseline = Path("runs/20260101-010000-baseline-tiny-llm")
    for split in ("hand_written", "test"):
        write_json(run / "eval" / f"{split}.json", systems)
        write_json(baseline / "eval" / f"{split}.json", {LLM: systems["model"], "median_ms": 420})
    write_json(run / "summary.json", {"layers": 2, "seed": 42})
    Path("runs/20260101-020000-not-evaluated").mkdir()
    export = {
        "run": run.name,
        "params": 1_500_000,
        "vocab": [256000, 1200],
        "size_mb": {"model_quantized.onnx": 2.5},
        "tokenizer": {"bytes": [34_000_000, 400_000], "score_pruned": systems["rules"]["all"]},
        "parity": {"n": 6, "model_quantized.onnx": {"same_spans": 5}},
        "latency_ms_cpu_4_threads": 3.4,
    }
    artifact = Path("artifacts/tiny")
    write_json(artifact / "export.json", export)
    return run, artifact


def test_the_tables_hold_every_run_language_and_kind(results: tuple[Path, Path]) -> None:
    run, artifact = results
    lines = report.render(run, artifact).splitlines()
    assert "| rules alone | — | 50.0 | 100.0 | 66.7 | 50.0 | 100.0 |" in lines
    shipped = (
        f"| {run.name} (shipped) | 2 layers, seed 42 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |"
    )
    assert shipped in lines
    assert not any("not-evaluated" in line for line in lines)
    llm_row = next(line for line in lines if line.startswith("| 20260101-010000-baseline"))
    assert f"{LLM}, 420 ms median per text" in llm_row
    assert f"| language | details | rules alone | model + rules | {LLM} |" in lines
    for lang in LANGUAGES:
        assert f"| {lang} | 2 | 50.0 | 100.0 | 50.0 |" in lines
    assert "| NAME | 6 | 0.0 | 100.0 | 100.0 |" in lines
    assert "| PHONE | 6 | 100.0 | 100.0 | 0.0 |" in lines
    assert not any(line.startswith("| IBAN") for line in lines)  # a kind with no detail: no row
    browser = (
        f"| {run.name} | 1.5M | 1,200 of 256,000 | 2.5 MB | 0.4 MB | 5 of 6 | 50.0 | 100.0 | 3 ms |"
    )
    assert lines[-1] == browser


def test_main_rewrites_only_the_results_block(results: tuple[Path, Path]) -> None:
    run, artifact = results
    readme = Path("README.md")
    readme.write_text("# x\n<!-- RESULTS:BEGIN -->\nold\n<!-- RESULTS:END -->\nkept\n", "utf-8")
    report.main(["--shipped", str(run), "--artifact", str(artifact)])
    text = readme.read_text("utf-8")
    assert text.startswith("# x\n<!-- RESULTS:BEGIN -->\n**Hand-written")
    assert text.endswith("<!-- RESULTS:END -->\nkept\n")
    assert "old" not in text
