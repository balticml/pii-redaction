"""Carrier texts: realistic messages written by a local LLM with placeholders for every detail.

    pii-carriers --per-language 360
    pii-carriers --languages lt --per-language 20 --model gpt-oss:20b

A carrier is an e-mail, chat message, CRM note, contract excerpt or form in one language, with
`{NAME}`, `{IBAN}`, … where the personal details go. `data.py` fills the placeholders with
made-up values many times over, so every character of training text has an exact label and no
real detail is ever needed. The LLM writes the language around the details; it never sees or
writes a value.

A text is kept only if it uses every placeholder it was given and no other, and if neither the
rules (`rules.py`) nor the first-name lists (`values.py`) find a detail the model wrote out
itself: an unmarked name or number would teach the tagger that such things are not personal.

Runs against Ollama on this machine (no API, no cost), resumes where it stopped, and seeds
every request from the carrier's id. Writes `data/carriers/<language>.jsonl`, which is
committed: regenerating takes about three hours on one GPU and an LLM's output can change
between versions.
"""

from __future__ import annotations

import json
import random
import re
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from pii_redaction import rules, values
from pii_redaction.cli import parser, prepare_console

OLLAMA = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "gpt-oss:20b"
OUT_DIR = Path("data/carriers")
NO_DETAILS_SHARE = 0.1  # carriers with no personal detail at all: what the tagger leaves alone
ATTEMPTS = 4

LANGUAGE_NAME = {
    "en": "British English",
    "pl": "Polish",
    "de": "German",
    "fr": "French",
    "es": "Spanish (Spain)",
    "lt": "Lithuanian",
}
ID_NAME = {
    "en": "National Insurance number",
    "pl": "PESEL number",
    "de": "Steuer-ID (tax identification number)",
    "fr": "numéro de sécurité sociale",
    "es": "DNI number",
    "lt": "asmens kodas (personal code)",
}

PLACEHOLDERS = {
    "NAME": "the full name of {who}",
    "FIRST_NAME": "the first name of {who} (the same person as {{NAME}})",
    "LAST_NAME": "the surname of {who} (the same person as {{NAME}})",
    "NAME_2": "the full name of a second person ({who_2})",
    "EMAIL": "an e-mail address",
    "PHONE": "a phone number",
    "ADDRESS": "a postal address (street, number, postcode, town)",
    "IBAN": "a bank account number (IBAN)",
    "CARD": "a payment card number",
    "ID": "the {id_name}",
    "BIRTHDATE": "a date of birth",
}


@dataclass(frozen=True)
class Genre:
    kind: str  # what to write
    who: str  # the person {NAME} stands for
    who_2: str  # the person {NAME_2} stands for, if the genre has one
    scenarios: tuple[str, ...]
    pool: tuple[str, ...]  # placeholders that make sense here


GENRES = (
    Genre(
        "an e-mail from a customer to the customer service of {business}",
        "the customer",
        "",
        (
            "a refund for a product that arrived damaged",
            "the wrong item was delivered",
            "changing the delivery address of an open order",
            "cancelling a subscription and confirming the last payment",
            "a correction of the name or address on an invoice",
            "a warranty repair",
            "being charged twice for one order",
            "a locked customer account",
            "a parcel marked delivered that never arrived",
        ),
        ("NAME", "FIRST_NAME", "EMAIL", "PHONE", "ADDRESS", "IBAN", "CARD", "ID"),
    ),
    Genre(
        "a reply from a customer service agent of {business} to a customer",
        "the customer",
        "the agent who signs the reply",
        (
            "confirming a refund",
            "asking for missing details to process a return",
            "confirming a new delivery address",
            "explaining why an order is late",
        ),
        ("NAME", "LAST_NAME", "NAME_2", "EMAIL", "PHONE", "ADDRESS", "IBAN"),
    ),
    Genre(
        "an internal note in a CRM, written by an employee of {business} after a phone call",
        "the customer who called",
        "the employee who took the call",
        (
            "the customer wants to change their contract",
            "a complaint that must be escalated",
            "a callback was promised",
            "the customer updated their contact details",
        ),
        ("NAME", "NAME_2", "PHONE", "EMAIL", "BIRTHDATE", "ADDRESS", "ID"),
    ),
    Genre(
        "an excerpt of a contract: the clause naming the parties and the payment terms",
        "the first party, a private person",
        "the second party, a private person",
        (
            "a flat rental agreement",
            "an employment contract",
            "the private sale of a used car",
            "a loan between two people",
            "a service agreement with a freelancer",
        ),
        ("NAME", "NAME_2", "ADDRESS", "ID", "IBAN", "BIRTHDATE"),
    ),
    Genre(
        "a job application e-mail",
        "the applicant",
        "the recruiter it is addressed to",
        (
            "for a warehouse position",
            "for a junior accountant role",
            "for a nurse position at a clinic",
            "for an internship in marketing",
        ),
        ("NAME", "NAME_2", "EMAIL", "PHONE", "ADDRESS", "BIRTHDATE"),
    ),
    Genre(
        "an e-mail from HR to the payroll team about an employee",
        "the employee",
        "the HR person who writes",
        (
            "a new hire starting next month",
            "a change of bank account for salaries",
            "an employee moving to a new address",
            "a parental leave starting soon",
        ),
        ("NAME", "NAME_2", "ID", "IBAN", "ADDRESS", "BIRTHDATE", "PHONE"),
    ),
    Genre(
        "a claim description sent to an insurance company",
        "the policy holder",
        "a witness",
        ("a car accident", "water damage in a flat", "a stolen bicycle", "luggage lost on a trip"),
        ("NAME", "NAME_2", "ID", "BIRTHDATE", "ADDRESS", "PHONE", "IBAN"),
    ),
    Genre(
        "a complaint sent to a bank",
        "the account holder",
        "",
        (
            "a card payment the holder did not make",
            "a transfer that did not arrive",
            "a fee charged by mistake",
            "a blocked card while travelling",
        ),
        ("NAME", "IBAN", "CARD", "PHONE", "EMAIL", "ADDRESS"),
    ),
    Genre(
        "a short, informal chat message to the support of {business}, typed quickly on a phone",
        "the customer",
        "",
        (
            "where is my parcel",
            "please call me back",
            "change the address for tomorrow's delivery",
            "the payment failed",
        ),
        ("NAME", "FIRST_NAME", "PHONE", "EMAIL", "ADDRESS", "CARD"),
    ),
    Genre(
        "a booking request e-mail",
        "the person booking",
        "a second guest or patient",
        (
            "a hotel room for two nights",
            "an appointment at a dental clinic",
            "a table for a birthday dinner",
            "a driving lesson",
        ),
        ("NAME", "NAME_2", "BIRTHDATE", "PHONE", "EMAIL", "CARD"),
    ),
    Genre(
        "a web form submission pasted as plain text, one 'Field: value' per line, followed by "
        "the free-text message the person typed",
        "the person who filled in the form",
        "",
        (
            "a contact form of {business}",
            "a returns form",
            "an account registration",
            "a quote request",
        ),
        ("NAME", "EMAIL", "PHONE", "ADDRESS", "BIRTHDATE", "ID", "IBAN"),
    ),
    Genre(
        "a GDPR request sent to {business}",
        "the person making the request",
        "",
        ("access to all data held about them", "deletion of their account and data"),
        ("NAME", "EMAIL", "ADDRESS", "BIRTHDATE", "ID", "PHONE"),
    ),
    Genre(
        "short meeting notes from a team at {business}",
        "a customer discussed in the meeting",
        "the colleague who will follow up",
        ("a key customer's renewal", "an unhappy customer's escalation"),
        ("NAME", "NAME_2", "EMAIL", "PHONE"),
    ),
    Genre(
        "a message from a parent to a school",
        "the parent",
        "the child",
        ("the child will be absent", "a change of contact details", "a school trip consent"),
        ("NAME", "NAME_2", "PHONE", "EMAIL", "ADDRESS", "BIRTHDATE"),
    ),
)

BUSINESSES = (
    "an online electronics shop",
    "a furniture store",
    "a mobile network operator",
    "an energy supplier",
    "a fashion web shop",
    "a car rental company",
    "a gym chain",
    "an internet provider",
    "a travel agency",
    "a pharmacy chain",
    "a bike shop",
    "a software company",
)
LENGTHS = (("20 to 60 words", 0.3), ("60 to 130 words", 0.5), ("130 to 220 words", 0.2))
SUBJECT = re.compile(r"^(subject|betreff|temat|objet|asunto|tema|tema laiško)\s*:.*\n+", re.I)
PLACEHOLDER = re.compile(r"\{([A-Z_0-9]+)\}")
WORD = re.compile(r"[^\W\d_][^\W\d_'-]+")
# Capitalised words that are first names in some list and ordinary words in the texts.
NOT_NAMES = {m.capitalize() for ms in values.MONTHS.values() for m in ms.split()} | {
    "Will", "May", "Mark", "Grace", "Hope", "Rose", "Faith", "Bill", "Frank", "Max", "Ernest",
    "Victoria", "Amber", "Lily", "Florence", "Paris", "Lina", "Rasa", "Maria", "Salvador",
    "Ana", "Nina", "Vita",
}  # fmt: skip


@dataclass(frozen=True)
class Spec:
    """What one carrier is asked to be; drawn from its id, so a rerun asks the same."""

    id: str
    lang: str
    genre: int
    business: str
    scenario: str
    length: str
    placeholders: tuple[str, ...]
    female: bool
    female_2: bool


def make_spec(lang: str, index: int) -> Spec:
    cid = f"{lang}-{index:04d}"
    rng = random.Random(zlib.crc32(cid.encode()))
    g = rng.randrange(len(GENRES))
    genre = GENRES[g]
    business = rng.choice(BUSINESSES)
    length = rng.choices([n for n, _ in LENGTHS], [w for _, w in LENGTHS])[0]
    chosen: list[str] = []
    if rng.random() >= NO_DETAILS_SHARE:
        others = [p for p in genre.pool if p not in ("NAME", "FIRST_NAME", "LAST_NAME")]
        chosen = rng.sample(others, k=min(len(others), rng.randint(1, 4)))
        if rng.random() < 0.9:
            chosen.insert(0, "NAME")
            extra = [p for p in ("FIRST_NAME", "LAST_NAME") if p in genre.pool]
            if extra and rng.random() < 0.35:
                chosen.append(rng.choice(extra))
        if "NAME_2" in chosen and "NAME" not in chosen:
            chosen.remove("NAME_2")
    return Spec(
        cid,
        lang,
        g,
        business,
        rng.choice(genre.scenarios).replace("{business}", business),
        length,
        tuple(chosen),
        rng.random() < 0.5,
        rng.random() < 0.5,
    )


def prompt(spec: Spec) -> str:
    genre = GENRES[spec.genre]
    kind = genre.kind.replace("{business}", spec.business)
    lines = [f"Write {kind} in {LANGUAGE_NAME[spec.lang]}. Topic: {spec.scenario}."]
    if not spec.placeholders:
        lines.append(
            "The text contains no personal details at all: no names of people, no e-mail "
            "addresses, phone numbers, postal addresses, account, card or ID numbers, no dates "
            "of birth. Refer to people by role. It may name companies and products and give "
            "order or invoice numbers, amounts, dates and times."
        )
    else:
        who = f"{genre.who}, a {'woman' if spec.female else 'man'}"
        who_2 = f"{genre.who_2}, a {'woman' if spec.female_2 else 'man'}"
        lines.append(
            "Where a personal detail goes, write a placeholder instead of the detail, exactly as "
            "given, in curly braces:"
        )
        for p in spec.placeholders:
            meaning = PLACEHOLDERS[p].format(who=who, who_2=who_2, id_name=ID_NAME[spec.lang])
            lines.append(f"- {{{p}}}: {meaning}")
        lines.append(
            "Use every placeholder at least once. Do not invent any other personal detail: no "
            "other names of people, e-mail addresses, phone numbers, addresses, account, card "
            "or ID numbers; refer to anyone else by role. Write everything else out normally: "
            "company and product names, order or invoice numbers, amounts, dates and times."
        )
        if spec.lang in ("pl", "lt", "de"):
            lines.append(
                "A placeholder stands for the name in its basic form; you may still write the "
                "sentence as the grammar of the language needs."
            )
    lines.append(
        f"Length: {spec.length}. Output only the text itself: no subject line, no title, no "
        "notes, no markdown."
    )
    return "\n".join(lines)


def clean(text: str) -> str:
    text = text.strip().replace("\r\n", "\n")
    text = SUBJECT.sub("", text)
    text = re.split(r"\n\s*-{3,}", text)[0]  # a word count or a note after a rule
    text = re.sub(r"[\[(<*]+(\{[A-Z_0-9]+\})[\])>*]+", r"\1", text)  # [{NAME}] -> {NAME}
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def problems(spec: Spec, text: str, names: set[str]) -> list[str]:
    """Why `text` cannot be a carrier for `spec`; empty when it can."""
    found = set(PLACEHOLDER.findall(text))
    out = [f"missing {{{p}}}" for p in spec.placeholders if p not in found]
    out += [f"unknown {{{p}}}" for p in sorted(found - set(spec.placeholders))]
    bare = PLACEHOLDER.sub("", text)
    if "{" in bare or "}" in bare or "**" in bare or "#" in bare:
        out.append("braces or markdown left")
    out += [f"wrote a {s.label}: {bare[s.start : s.end]!r}" for s in rules.find(bare)]
    out += [f"wrote a name: {w}" for w in WORD.findall(bare) if w in names and w not in NOT_NAMES]
    words = len(bare.split())
    low, high = (int(n) for n in re.findall(r"\d+", spec.length))
    if not 0.6 * low <= words <= 1.6 * high:
        out.append(f"{words} words")
    return out


def generate(spec: Spec, model: str, client: httpx.Client) -> dict[str, Any] | None:
    names = values.first_names(spec.lang)
    for attempt in range(ATTEMPTS):
        response = client.post(
            OLLAMA,
            json={
                "model": model,
                "prompt": prompt(spec),
                "stream": False,
                "think": "low",
                "options": {"temperature": 0.9, "seed": zlib.crc32(spec.id.encode()) + attempt},
            },
        )
        response.raise_for_status()
        text = clean(response.json()["response"])
        issues = problems(spec, text, names)
        if not issues:
            return {
                "id": spec.id,
                "lang": spec.lang,
                "genre": spec.genre,
                "female": spec.female,
                "female_2": spec.female_2,
                "model": model,
                "text": text,
            }
        print(f"{spec.id} attempt {attempt + 1}: {'; '.join(issues)[:160]}")
    return None


def run(languages: list[str], per_language: int, model: str, workers: int, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=600) as client:
        for lang in languages:
            path = out_dir / f"{lang}.jsonl"
            done = set()
            if path.exists():
                done = {json.loads(line)["id"] for line in path.read_text("utf-8").splitlines()}
            todo = [s for i in range(per_language) if (s := make_spec(lang, i)).id not in done]
            print(f"{lang}: {len(done)} done, {len(todo)} to write")
            out = path.open("a", encoding="utf-8", newline="\n")
            with ThreadPoolExecutor(workers) as pool, out as f:
                for row in pool.map(lambda s: generate(s, model, client), todo):
                    if row is not None:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        f.flush()


def main(argv: list[str] | None = None) -> None:
    prepare_console()
    p = parser(__doc__)
    p.add_argument("--languages", default=",".join(values.LANGUAGES))
    p.add_argument("--per-language", type=int, default=360)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--out", type=Path, default=OUT_DIR)
    a = p.parse_args(argv)
    run(a.languages.split(","), a.per_language, a.model, a.workers, a.out)


if __name__ == "__main__":
    main()
