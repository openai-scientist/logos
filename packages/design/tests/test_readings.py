"""Step 5 written out before any result: how each result will be read, the figures the report will
show, and how hypotheses handed on together are read as one family."""

from __future__ import annotations

import copy
from typing import Any

from fixtures import bank_data, bank_decisions, bank_question, gpa_data
from test_inputs import AGG, gpa_input

from logos_design import fill
from logos_design.export import document
from logos_design.inputs import DesignInput, prefilled, question_of, tightened


def _two(second: dict[str, Any] | None = None) -> dict[str, Any]:
    doc = gpa_input()
    h2 = copy.deepcopy(doc["hypotheses"][0])
    h2.update(
        {
            "id": "H2",
            "statement": "Students working more than 15 hours a week fail more courses.",
            "prediction": "Working students fail more courses.",
        }
    )
    h2.update(second or {})
    doc["hypotheses"].append(h2)
    return doc


def _filled(doc: dict[str, Any], hid: str = "H1", **kw: Any):
    parsed = DesignInput.model_validate(doc)
    question = question_of(parsed, hid)
    data = tightened(gpa_data(), parsed)
    decisions, _ = prefilled(parsed, hid, ["mean_difference"])
    level = kw.pop("level", "confirmation")
    decisions = decisions.model_copy(update={"sesoi": 0.15, "level": level})
    return fill(question, data, decisions, aggregates=AGG, **kw)


def test_each_result_of_the_rule_has_its_reading_and_the_predicted_side_fits():
    p = _filled(gpa_input()).protocol
    by = {r.id: r for r in p.readings}
    # "decrease": the working group is predicted lower on a measure where higher reads better
    assert by["worse"].hypothesis == "fits_side"
    assert by["better_meaningful"].hypothesis == "against"
    assert by["equivalent"].hypothesis == "against"
    assert by["inconclusive"].hypothesis == "not_settled"
    assert "0.15" in by["better_meaningful"].when
    # an interval within the margin that excludes zero is "equivalent" only: no two overlap
    assert "not wholly within ±0.15" in by["better_size_unclear"].when
    assert "Working more than 15 h" in by["worse"].say
    # of groups a side is higher or lower: more deaths are not "better" (bench 1222-181941-93d6)
    assert "is lower than" in by["worse"].say and by["worse"].conclusion == "Lower"
    said = " ".join([p.analysis.rule.text, *(r.say + r.conclusion + r.when for r in by.values())])
    assert "better" not in said.lower() and "worse" not in said.lower()
    # what qualifies every reading: the refutation the hypothesis stage named, the rivals left open
    assert "±0.15" in by["falsified"].say
    assert by["rivals_open"].hypothesis == "qualifies"


def test_a_model_predicted_to_score_lower_is_not_read_as_predicted_better():
    """predicted-side-flipped-at-lock: "AP model minus baseline" predicted below 0."""

    def fits(direction, metric="average_precision"):
        question = bank_question(question_type="predict", hypothesis={"direction": direction})
        decisions = bank_decisions(arms=[], primary_metric=metric)
        return {r.id: r.hypothesis for r in fill(question, bank_data(), decisions)
                .protocol.readings}  # fmt: skip

    lower, higher = fits("decrease"), fits("increase")
    assert (lower["worse"], lower["better_meaningful"]) == ("fits_side", "against")
    assert (higher["worse"], higher["better_meaningful"]) == ("against", "fits")
    # where less is better, a lower score is the better side
    assert fits("decrease", "brier")["better_meaningful"] == "fits"


def test_an_exploration_reads_every_result_as_a_lead():
    p = _filled(gpa_input(), level="exploration").protocol
    assert any(r.id == "exploration" for r in p.readings)
    assert p.readings[0].say.startswith("As a lead only")


def test_a_hypothesis_of_no_difference_is_supported_only_by_equivalence():
    p = _filled(gpa_input(direction="no_difference")).protocol
    by = {r.id: r.hypothesis for r in p.readings}
    assert by["equivalent"] == "fits" and by["better_meaningful"] == "against"
    # as far on the other side goes against it too; short of that size it settles nothing
    assert by["worse_meaningful"] == "against" and by["worse"] == "not_settled"


def test_two_primary_hypotheses_share_the_level_by_holm_at_confirmation():
    p = _filled(_two()).protocol
    admin = {"title": "H1", "version": 1, "status": "draft", "lock_hash": None, "history": []}
    assert "family" in {section["id"] for section in document(p, admin)["sections"]}
    # a live critic: the analysis said no correction was needed beside another primary hypothesis
    assert p.analysis.multiplicity == "family"
    assert p.family is not None and p.family.primary == 2
    assert p.family.combine == "holm" and p.family.combine_set_by == "standard"
    assert p.family.alpha == 0.025
    # the rule says the family sets its level (live run v5: it read "95%" under Holm)
    # the rule says how Execution judges its tests in the family (live run v5)
    assert p.analysis.rule.family and "Holm-adjusted p-value with 0.05" in p.analysis.rule.family
    assert "held to 0.025" in p.analysis.rule.family
    assert p.diagnosis is not None and p.diagnosis.alpha == 0.025
    assert any(r.id == "family_holm" for r in p.readings)
    # the same document gives the same family to each of its designs
    other = _filled(_two(), hid="H2").protocol
    assert other.family is not None and other.family.key == p.family.key
