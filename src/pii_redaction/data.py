"""Training and test texts: carriers filled with made-up details, and the hand-written set.

    pii-data                      # data/pii/{train,validation,test}.jsonl
    pii-data --train-fills 16

Each carrier (`carriers.py`) is filled several times with a new made-up person each time, so
the tagger sees the same sentence around many names, numbers and formats. Carriers are split
by id before filling (one in ten for validation, one in ten for test), so no test text shares
a sentence with a training text. The placeholders give the exact character span of every
detail; the rows hold the text and its spans, nothing else.

The hand-written messages in `data/realistic/test.jsonl` mark details inline as
`[[LABEL|text]]`; `load_realistic` turns them into the same rows. No model is trained on them.
"""

from __future__ import annotations

import json
import random
import re
import unicodedata
import zlib
from pathlib import Path
from typing import Any

from pii_redaction import values
from pii_redaction.carriers import OUT_DIR as CARRIERS_DIR
from pii_redaction.carriers import PLACEHOLDER
from pii_redaction.cli import parser, prepare_console
from pii_redaction.rules import LABELS, Span

DATA_DIR = Path("data/pii")
REALISTIC = Path("data/realistic/test.jsonl")
SPLITS = ("train", "validation", "test")
LABEL_OF = {
    "NAME": "NAME",
    "FIRST_NAME": "NAME",
    "LAST_NAME": "NAME",
    "NAME_2": "NAME",
    "EMAIL": "EMAIL",
    "PHONE": "PHONE",
    "ADDRESS": "ADDRESS",
    "IBAN": "IBAN",
    "CARD": "CARD",
    "ID": "ID",
    "BIRTHDATE": "BIRTHDATE",
}
MARK = re.compile(r"\[\[([A-Z]+)\|(.+?)\]\]", re.S)

Row = dict[str, Any]


def split_of(carrier_id: str) -> str:
    bucket = int(carrier_id.rsplit("-", 1)[1]) % 10
    return "test" if bucket == 0 else "validation" if bucket == 1 else "train"


def fill(carrier: Row, rng: random.Random) -> Row:
    """One copy of the carrier with every placeholder replaced; repeats get the same value."""
    lang = carrier["lang"]
    person = values.make_person(lang, rng, carrier["female"])
    second = values.make_person(lang, rng, carrier["female_2"])
    make = {
        "NAME": lambda: values.full_name(person, rng),
        "FIRST_NAME": lambda: person.first,
        "LAST_NAME": lambda: person.last,
        "NAME_2": lambda: values.full_name(second, rng),
        "EMAIL": lambda: values.email(person, rng),
        "PHONE": lambda: values.phone(lang, rng),
        "ADDRESS": lambda: values.address(lang, rng),
        "IBAN": lambda: values.iban(lang, rng),
        "CARD": lambda: values.card(rng),
        "ID": lambda: values.national_id(lang, person, rng),
        "BIRTHDATE": lambda: values.birthdate(lang, person.born, rng),
    }
    chosen: dict[str, str] = {}
    out: list[str] = []
    spans: list[list[Any]] = []
    pos = 0
    length = 0
    for m in PLACEHOLDER.finditer(carrier["text"]):
        out.append(carrier["text"][pos : m.start()])
        length += m.start() - pos
        key = m.group(1)
        value = chosen.setdefault(key, make[key]())
        spans.append([length, length + len(value), LABEL_OF[key]])
        out.append(value)
        length += len(value)
        pos = m.end()
    out.append(carrier["text"][pos:])
    text = "".join(out)
    if rng.random() < 0.05:  # people who never press shift
        text = text.lower()
    return {"id": carrier["id"], "lang": lang, "text": text, "spans": spans}


def read_carriers(directory: Path = CARRIERS_DIR) -> list[Row]:
    rows: list[Row] = []
    for path in sorted(directory.glob("*.jsonl")):
        rows += [json.loads(line) for line in path.read_text("utf-8").splitlines() if line]
    return rows


def build(carriers: list[Row], fills: dict[str, int], seed: int = 42) -> dict[str, list[Row]]:
    out: dict[str, list[Row]] = {s: [] for s in SPLITS}
    for carrier in carriers:
        split = split_of(carrier["id"])
        rng = random.Random(zlib.crc32(f"{seed}-{carrier['id']}".encode()))
        n = fills[split] if PLACEHOLDER.search(carrier["text"]) else 1
        for k in range(n):
            row = fill(carrier, rng)
            row["id"] = f"{carrier['id']}-{k}"
            out[split].append(row)
    return out


def parse_marked(marked: str) -> tuple[str, list[Span]]:
    """`[[NAME|Anna Nowak]] wrote` -> ("Anna Nowak wrote", [Span(0, 10, "NAME")])."""
    text: list[str] = []
    spans: list[Span] = []
    pos = length = 0
    for m in MARK.finditer(marked):
        if m.group(1) not in LABELS:
            raise ValueError(f"unknown label {m.group(1)!r} in {marked[:60]!r}")
        text.append(marked[pos : m.start()])
        length += m.start() - pos
        spans.append(Span(length, length + len(m.group(2)), m.group(1)))
        text.append(m.group(2))
        length += len(m.group(2))
        pos = m.end()
    text.append(marked[pos:])
    return "".join(text), spans


def load_realistic(path: Path = REALISTIC) -> list[Row]:
    rows = []
    for line in path.read_text("utf-8").splitlines():
        if line:
            r = json.loads(line)
            text, spans = parse_marked(unicodedata.normalize("NFC", r["marked"]))
            rows.append({"id": r["id"], "lang": r["lang"], "text": text, "spans": spans})
    return rows


def read_split(split: str, directory: Path = DATA_DIR) -> list[Row]:
    lines = (directory / f"{split}.jsonl").read_text("utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line]
    for r in rows:
        r["spans"] = [Span(*s) for s in r["spans"]]
    return rows


def main(argv: list[str] | None = None) -> None:
    prepare_console()
    p = parser(__doc__)
    p.add_argument("--train-fills", type=int, default=12)
    p.add_argument("--eval-fills", type=int, default=4)
    p.add_argument("--carriers", type=Path, default=CARRIERS_DIR)
    p.add_argument("--out", type=Path, default=DATA_DIR)
    a = p.parse_args(argv)
    fills = {"train": a.train_fills, "validation": a.eval_fills, "test": a.eval_fills}
    splits = build(read_carriers(a.carriers), fills)
    a.out.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        with (a.out / f"{name}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        langs = sorted({r["lang"] for r in rows})
        print(f"{name}: {len(rows)} texts, {[sum(r['lang'] == x for r in rows) for x in langs]}")


if __name__ == "__main__":
    main()
