from __future__ import annotations

from pii_redaction import carriers, values

SPEC = carriers.make_spec("pl", 7)
NAMES = values.first_names("en")


def spec(*placeholders: str) -> carriers.Spec:
    return carriers.Spec(
        "en-0001", "en", 0, "a shop", "a refund", "20 to 60 words", placeholders, True, False
    )


def test_specs_are_drawn_from_the_id() -> None:
    assert carriers.make_spec("pl", 7) == SPEC
    assert carriers.make_spec("pl", 8) != SPEC


def test_the_prompt_lists_every_placeholder() -> None:
    text = carriers.prompt(SPEC)
    assert all(f"{{{p}}}" in text for p in SPEC.placeholders)


def test_a_carrier_must_use_its_placeholders_and_no_other() -> None:
    good = (
        "Hello, I would like a refund for order 48213 please, it arrived broken. "
        "Pay into {IBAN}. Thanks, {NAME}"
    )
    s = spec("NAME", "IBAN")
    assert carriers.problems(s, good, NAMES) == []
    assert "missing {IBAN}" in carriers.problems(s, good.replace("{IBAN}", "my account"), NAMES)
    assert "unknown {PHONE}" in carriers.problems(s, good + " {PHONE}", NAMES)


def test_a_detail_the_llm_wrote_itself_rejects_the_carrier() -> None:
    text = (
        "Hello, I need a refund for order 48213, it arrived broken and I am not happy at all. "
        "Call me on +44 7700 900123. {NAME}"
    )
    assert any("PHONE" in p for p in carriers.problems(spec("NAME"), text, NAMES))
    text = (
        "Hello, I need a refund for order 48213, it arrived broken and my sister Olivia "
        "agrees with me. {NAME}"
    )
    assert any("Olivia" in p for p in carriers.problems(spec("NAME"), text, NAMES))


def test_clean_drops_subject_lines_brackets_and_notes() -> None:
    raw = "Subject: Refund\n\nHi, [{NAME}] here.\n\n---\n(120 words)"
    assert carriers.clean(raw) == "Hi, {NAME} here."
