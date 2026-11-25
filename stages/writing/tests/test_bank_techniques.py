"""Each step's writer is given the Writing Bank's techniques for that step: a draft technique as a
suggestion, an approved one as a rule."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from logos_writing.bank.data import Bank
from logos_writing.bank.guidance import STEP_TECHNIQUES, step_techniques

RELEASE = Path(__file__).parent / "fixtures" / "writing_bank" / "release-2026.11.12.json.gz"


def _bank() -> Bank:
    return Bank.from_release(json.loads(gzip.decompress(RELEASE.read_bytes())))


def test_the_writer_of_a_step_reads_the_techniques_the_bank_ties_to_it():
    found = step_techniques(_bank(), "discussion.m2.s2")
    assert 0 < len(found) <= STEP_TECHNIQUES
    assert all(t["how"] and t["principle"] for t in found)
    ids = {t["id"] for t in found}
    # explaining a result is weighed against the other causes that could produce it
    assert "tq.cr-other-causes" in ids or "tq.pp-disc-account-for-results" in ids


def test_a_draft_technique_is_a_suggestion():
    bank = _bank()
    found = step_techniques(bank, "discussion.m2.s2")
    by_id = {t["id"]: t for t in bank.entries("techniques")}
    for t in found:
        assert t["use"] == ("rule" if by_id[t["id"]]["status"] == "approved" else "suggestion")


def test_a_step_no_technique_names_gets_none():
    assert step_techniques(_bank(), "no.such.step") == []
