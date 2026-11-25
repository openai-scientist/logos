"""Before the researcher locks the claims, the lock shows where they disagree with what the record
and the stage found: a claim of prediction no analysis measures, an approved threat that applies
with no full check and no place in the plan, and an approved threat the record cannot settle."""

from __future__ import annotations

from logos_writing.gate_words import INCONSISTENT_HEAD, lock_prompt
from logos_writing.steps.axis import THREAT_TABLE
from logos_writing.steps.evaluate import inconsistencies

from .test_question_scope import _pkg


class Ctx:
    def __init__(self, threats=None):
        self.threats = threats

    def exists(self, step, name):
        return (step, name) == ("axis", THREAT_TABLE) and self.threats is not None

    def read_json(self, step, name):
        return {"threats": self.threats}


def _claim(sid, text, type_="conclusion"):
    return {"statement_id": sid, "type": type_, "text": text, "label": "IN"}


def test_a_claim_of_prediction_no_analysis_measures_is_shown_at_the_lock():
    pkg = _pkg(confirmatory_predicts=False, exploratory_predicts=False)
    found = inconsistencies(Ctx(), pkg, [_claim("C1", "The record predicts dropout well.")])
    assert found == ["C1 speaks of prediction, which no analysis of the record measures"]
    assert not inconsistencies(Ctx(), pkg, [_claim("C1", "Approved units go with less dropout.")])


def test_an_approved_threat_that_applies_unchecked_and_unstated_is_shown():
    threat = {
        "threat": "vt.confounding",
        "name": "Confounding",
        "status": "approved",
        "applies": "yes",
        "coverage": "none",
        "ground": "observational records",
        "mitigation": "adjust and bound.",
        "why": "",
    }
    pkg = _pkg(confirmatory_predicts=True, exploratory_predicts=True)
    found = inconsistencies(Ctx([threat]), pkg, [_claim("C1", "x")])
    assert len(found) == 1 and "Confounding" in found[0]
    stated = [_claim("C1", "x"), _claim("LIM-threat-confounding", "y", "limitation")]
    assert inconsistencies(Ctx([threat]), pkg, stated) == []
    draft = {**threat, "status": "draft"}
    assert inconsistencies(Ctx([draft]), pkg, [_claim("C1", "x")]) == []
    # a check that tests it fully leaves nothing to state
    checked = {**threat, "coverage": "full"}
    assert inconsistencies(Ctx([checked]), pkg, [_claim("C1", "x")]) == []


def test_an_approved_threat_the_record_cannot_settle_is_put_to_the_researcher():
    threat = {
        "threat": "vt.population-time-shift",
        "name": "Population shift",
        "status": "approved",
        "applies": "unclear",
        "coverage": "none",
        "ground": "",
        "mitigation": "validate on a later cohort.",
        "why": "the record does not say which years the rows span",
    }
    pkg = _pkg(confirmatory_predicts=True, exploratory_predicts=True)
    found = inconsistencies(Ctx([threat]), pkg, [_claim("C1", "x")])
    assert len(found) == 1 and "does not say whether" in found[0] and "later cohort" in found[0]
    assert inconsistencies(Ctx([{**threat, "status": "draft"}]), pkg, [_claim("C1", "x")]) == []


def test_the_lock_prompt_lists_them():
    text = lock_prompt({"labels": [], "not_written": [], "inconsistent": ["C1 speaks of x"]})
    assert INCONSISTENT_HEAD in text and "- C1 speaks of x" in text


def test_the_lock_shows_each_threat_as_read_and_where_the_paper_puts_it():
    from logos_engine.i18n import CATALOGS

    import logos_writing.words_vi  # noqa: F401

    base = {"ground": "g", "why": "", "checks": []}
    threats = [
        {**base, "name": "Confounding", "applies": "yes", "coverage": "partial", "checks": ["e"]},
        {**base, "name": "Multiplicity", "applies": "yes", "coverage": "full", "checks": ["A"]},
        {**base, "name": "Shift", "applies": "unclear", "coverage": "none", "ground": ""},
        {**base, "name": "Reactivity", "applies": "no", "coverage": "none"},
    ]
    text = lock_prompt({"labels": [], "not_written": [], "threats": threats})
    assert (
        "- Confounding: applies (g); checks of the record test it in part (e); the paper "
        "states it as a limitation" in text
    )
    assert "- Multiplicity: applies (g); a check of the record tests it (A); set aside" in text
    assert "listed among the open issues for you to check" in text
    assert "- Reactivity: does not apply (g); no check of the record tests it; set aside" in text
    shown = CATALOGS["vi"].text(text)
    assert "bài nêu nó là một giới hạn" in shown and "Các mối đe dọa tới tính hợp lệ" in shown
