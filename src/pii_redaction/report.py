"""README tables from `runs/` and `artifacts/`; nothing in them is typed by hand.

    pii-report --shipped runs/<dir> --artifact artifacts/mmbert-small-pii-redaction

Rewrites the block between `<!-- RESULTS:BEGIN -->` and `<!-- RESULTS:END -->` in README.md.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from pii_redaction.cli import parser, prepare_console
from pii_redaction.files import read_json
from pii_redaction.rules import LABELS
from pii_redaction.values import LANGUAGES

README = Path("README.md")
BLOCK = re.compile(r"(<!-- RESULTS:BEGIN -->\n).*?(<!-- RESULTS:END -->)", re.S)


def pct(x: float | None) -> str:
    return "—" if x is None else f"{100 * x:.1f}"


def table(head: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def runs(root: Path = Path("runs")) -> tuple[list[Path], list[Path]]:
    """Model runs and baseline runs that have been evaluated, oldest first."""
    done = sorted(p for p in root.iterdir() if (p / "eval" / "hand_written.json").exists())
    return [p for p in done if "baseline" not in p.name], [p for p in done if "baseline" in p.name]


def llm(run: Path, name: str) -> tuple[str, dict[str, Any], int]:
    result = read_json(run / "eval" / f"{name}.json")
    model = next(k for k in result if k != "median_ms")
    return model, result[model], result["median_ms"]


def scores(hand_written: dict[str, Any], held_out: dict[str, Any]) -> list[str]:
    hw, te = hand_written["all"], held_out["all"]
    values = (hw["caught"], hw["precise"], hw["exact_f1"], te["caught"], te["precise"])
    return [pct(v) for v in values]


def system_scores(run: Path, system: str) -> list[str]:
    hand_written, held_out = (
        read_json(run / "eval" / f"{n}.json") for n in ("hand_written", "test")
    )
    return scores(hand_written[system], held_out[system])


def overview(shipped: Path, models: list[Path], baselines: list[Path]) -> list[str]:
    rows = [["rules alone", "—", *system_scores(models[0], "rules")]]
    for run in models:
        s = read_json(run / "summary.json")
        name = f"{run.name}{' (shipped)' if run == shipped else ''}"
        what = f"{s['layers']} layers, seed {s['seed']}"
        rows.append([name, what, *system_scores(run, "model+rules")])
    for run in baselines:
        model, hw, ms = llm(run, "hand_written")
        what = f"{model}, {ms} ms median per text"
        rows.append([run.name, what, *scores(hw, llm(run, "test")[1])])
    head = ["run", "model", "caught", "precise", "exact F1", "held-out caught", "held-out precise"]
    hw = read_json(shipped / "eval" / "hand_written.json")["rules"]["all"]
    title = (
        f"**Hand-written messages ({hw['n_texts']}, {hw['n_details']} details) "
        "and held-out texts (%)**"
    )
    return [title, "", table(head, rows), ""]


def breakdown(shipped: Path, baselines: list[Path]) -> list[str]:
    ship = read_json(shipped / "eval" / "hand_written.json")
    columns = [("rules alone", ship["rules"]), ("model + rules", ship["model+rules"])]
    if baselines:
        model, result, _ = llm(baselines[-1], "hand_written")
        columns.append((model, result))
    names = [n for n, _ in columns]
    by_lang = [
        [lang, str(ship["model+rules"][lang]["n_details"])]
        + [pct(r[lang]["caught"]) for _, r in columns]
        for lang in LANGUAGES
    ]
    counts = ship["model+rules"]["all"]["by_label"]
    by_kind = [
        [label, str(counts[label]["n"])]
        + [pct(r["all"]["by_label"][label]["caught"]) for _, r in columns]
        for label in LABELS
        if label in counts
    ]
    return [
        "**Details caught per language and per kind, hand-written messages (%)**",
        "",
        table(["language", "details", *names], by_lang),
        "",
        table(["kind", "details", *names], by_kind),
        "",
    ]


def browser(artifact: Path) -> list[str]:
    e = read_json(artifact / "export.json")
    score = e["tokenizer"]["score_pruned"]
    head = ["run", "params", "vocab", "int8", "tokenizer", "int8 = fp32 spans"]
    head += ["caught", "precise", "ORT CPU"]
    row = [
        e["run"],
        f"{e['params'] / 1e6:.1f}M",
        f"{e['vocab'][1]:,} of {e['vocab'][0]:,}",
        f"{e['size_mb']['model_quantized.onnx']} MB",
        f"{e['tokenizer']['bytes'][1] / 1e6:.1f} MB",
        f"{e['parity']['model_quantized.onnx']['same_spans']} of {e['parity']['n']}",
        pct(score["caught"]),
        pct(score["precise"]),
        f"{e['latency_ms_cpu_4_threads']:.0f} ms",
    ]
    return ["**Browser artifact**", "", table(head, [row])]


def render(shipped: Path, artifact: Path) -> str:
    models, baselines = runs()
    lines = overview(shipped, models, baselines) + breakdown(shipped, baselines) + browser(artifact)
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    prepare_console()
    p = parser(__doc__)
    p.add_argument("--shipped", required=True, type=Path)
    p.add_argument("--artifact", required=True, type=Path)
    a = p.parse_args(argv)
    text = README.read_text(encoding="utf-8")
    if not BLOCK.search(text):
        raise SystemExit("README.md has no RESULTS block")
    tables = render(a.shipped, a.artifact)
    README.write_text(
        BLOCK.sub(lambda m: m.group(1) + tables + m.group(2), text), encoding="utf-8", newline="\n"
    )
    print(tables)


if __name__ == "__main__":
    main()
