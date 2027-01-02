"""A bank entry approved while its source was not checked is used, with a note that its source is
not checked: the writer argues it on the paper's own reasoning, and the researcher sees it."""

from __future__ import annotations

from logos_writing.bank.data import Bank
from logos_writing.bank.guidance import UNCHECKED_SOURCE, _entry, step_techniques, unchecked_source
from logos_writing.gate_words import SOURCE_UNCHECKED, threat_line


def _bank() -> Bank:
    rules = [
        {"id": "rule.a", "status": "approved", "verification": "unverified", "statement": "A."},
        {"id": "rule.b", "status": "approved", "verification": "primary", "statement": "B."},
    ]
    techniques = [
        {"id": "tq.a", "status": "approved", "verification": "unverified", "steps": ["s1"]},
        {"id": "tq.b", "status": "approved", "verification": "primary", "steps": ["s1"]},
    ]
    return Bank("r", "h", {"rules": rules, "techniques": techniques})


def test_an_approved_entry_with_an_unchecked_source_carries_the_note():
    bank = _bank()
    assert _entry(bank, {"id": "rule.a", "statement": "A."})["source"] == UNCHECKED_SOURCE
    assert "source" not in _entry(bank, {"id": "rule.b", "statement": "B."})
    by = {t["id"]: t for t in step_techniques(bank, "s1")}
    assert by["tq.a"]["source"] == UNCHECKED_SOURCE and "source" not in by["tq.b"]
    assert not unchecked_source({"status": "draft", "verification": "unverified"})


def test_the_lock_marks_an_approved_threat_whose_source_is_not_checked():
    row = {
        "name": "Confounding",
        "status": "approved",
        "verification": "unverified",
        "applies": "yes",
        "coverage": "none",
        "ground": "g",
        "checks": [],
    }
    assert SOURCE_UNCHECKED in threat_line(row)
    assert SOURCE_UNCHECKED not in threat_line({**row, "verification": "primary"})
