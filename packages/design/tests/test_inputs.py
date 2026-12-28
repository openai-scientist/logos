"""The Design Input Standard: what is missing, what a design starts from, and what steps 2, 5 and 7
read from it (the causal diagram, the published effects, the rivals' checks)."""

from __future__ import annotations

from typing import Any

import pytest
from fixtures import SHA, gpa_data

from logos_design import fill
from logos_design.fill import Aggregates
from logos_design.inputs import (
    DesignInput,
    prefilled,
    question_of,
    required_gaps,
    schema,
    tightened,
)
from logos_design.model import DataLimit, RivalCheck
from logos_design.parts import not_applied

AGG = Aggregates(n_a=120, n_b=300, sd=0.6)


def _col(name: str, role: str, measured: str = "before_time_zero", **kw: Any) -> dict[str, Any]:
    return {
        "name": name,
        "meaning": f"the {name}",
        "kind": "numeric",
        "role": role,
        "measured": measured,
        **kw,
    }


def gpa_input(**hypothesis: Any) -> dict[str, Any]:
    h = {
        "id": "H1",
        "statement": "Students working more than 15 hours a week have a lower final GPA.",
        "question_type": "compare_groups",
        "claim": "associational",
        "population": {"text": "First-year students of one university, 2024"},
        "outcome": {"column": "gpa_cuoi_nam", "horizon": "end of the year"},
        "contrast": {
            "kind": "groups",
            "groups": {
                "a": [{"column": "gio_lam", "op": ">", "value": 15}],
                "b": [{"column": "gio_lam", "op": "==", "value": 0}],
                "a_label": "Working more than 15 h",
                "b_label": "Not working",
            },
            "text": "Working more than 15 hours against not working",
        },
        "direction": "decrease",
        "prediction": "The mean GPA of students who work more than 15 hours is lower.",
        "falsification": "An interval wholly within ±0.15 grade points.",
        "summary_measure": "mean_difference",
        "confounders": [
            {"name": "thu_nhap_gd", "measured": True, "reason": "Family income drives both"},
            {"name": "nganh", "measured": True, "reason": "Some majors leave more free time"},
        ],
        "mediators": ["gio_tu_hoc"],
        "diagram": {
            "nodes": [
                {"name": n, "measured": True}
                for n in ("gio_lam", "gpa_cuoi_nam", "thu_nhap_gd", "nganh", "gio_tu_hoc")
            ],
            "edges": [
                ["thu_nhap_gd", "gio_lam"],
                ["thu_nhap_gd", "gpa_cuoi_nam"],
                ["nganh", "gio_lam"],
                ["nganh", "gpa_cuoi_nam"],
                ["gio_lam", "gio_tu_hoc"],
                ["gio_tu_hoc", "gpa_cuoi_nam"],
            ],
        },
        "rivals": [
            {
                "statement": "Students who work were already weaker",
                "check": {"kind": "adjust_for", "column": "gpa_nam_truoc"},
            },
            {"statement": "Workers skip exams", "check": {"kind": "none"}},
        ],
        "prior_evidence": [
            {"source": "doi:10.1000/x", "metric": "mean_difference", "low": 0.1, "high": 0.3}
        ],
        "sesoi_suggestion": {"value": 0.15, "basis": "literature", "source": "doi:10.1000/x"},
        "origin": {"kind": "theory"},
        **hypothesis,
    }
    return {
        "schema": "logos.design-input/1.0",
        "produced_by": "hypothesis stage",
        "produced_at": "2026-12-09T10:00:00Z",
        "data": {
            "workspace_id": "ws-data",
            "clean_version_id": "cv-3",
            "sha256": SHA,
            "rows": 1200,
            "source": "Survey of first-year students, 2024; consent on file",
            "unit": "one student",
            "one_row_per_unit": True,
            "time_zero": "the start of the school year",
            "dictionary": [
                _col("gpa_cuoi_nam", "outcome", "at_outcome"),
                _col("gio_lam", "exposure"),
                _col("thu_nhap_gd", "covariate"),
                _col("gio_tu_hoc", "covariate", "after_time_zero"),
                _col("nganh", "covariate", kind="categorical"),
                _col("nam_hoc", "covariate"),
                _col("gpa_nam_truoc", "covariate"),
            ],
        },
        "hypotheses": [h],
        "researcher": {
            "prior_knowledge": "The column list and the published descriptor; no relation.",
            "intended_use": "The student office decides whether to cap work hours.",
        },
    }


def _design(doc: dict[str, Any]):
    parsed = DesignInput.model_validate(doc)
    question = question_of(parsed, "H1")
    data = tightened(gpa_data(), parsed)
    decisions, proposals = prefilled(parsed, "H1", ["mean_difference"])
    return parsed, question, data, decisions, proposals


def test_what_no_design_can_be_made_without_is_named():
    doc = gpa_input()
    doc["hypotheses"][0]["outcome"]["column"] = "gpa_unknown"
    (gap,) = required_gaps(DesignInput.model_validate(doc), "H1")
    assert gap.field == "hypotheses.outcome" and "gpa_unknown" in gap.message


def test_the_input_starts_the_design_with_the_researchers_words_and_suggestions_as_proposals():
    _, question, data, decisions, proposals = _design(gpa_input())
    assert question.external and question.hypothesis is not None
    assert decisions.population == "First-year students of one university, 2024"
    assert decisions.known_before and decisions.sesoi is None  # the number stays a proposal
    assert decisions.sesoi_basis == "literature"
    assert {v.column for v in decisions.variables} == {"thu_nhap_gd", "nganh", "gio_tu_hoc"}
    assert proposals[0]["field"] == "sesoi" and proposals[0]["value"] == 0.15
    late = next(c for c in data.columns if c.name == "gio_tu_hoc")
    assert late.measured_after_outcome  # the input only tightens


def test_an_adjustment_that_leaves_a_backdoor_open_is_reported():
    _, question, data, decisions, _ = _design(gpa_input())
    without = [v for v in decisions.variables if v.column != "nganh"]
    filled = fill(
        question,
        data,
        decisions.model_copy(update={"sesoi": 0.15, "variables": without, "level": "confirmation"}),
        aggregates=AGG,
    )
    check = filled.protocol.dag_check
    assert check is not None and not check.valid
    found = [p for p in filled.problems if p.code == "ADJUSTMENT_SET_INVALID"]
    assert found and "nganh" in check.problems[0]


def test_a_rival_with_a_check_becomes_a_robustness_fork():
    _, question, data, decisions, _ = _design(gpa_input())
    p = fill(question, data, decisions, aggregates=AGG).protocol
    testable, untestable = p.rivals
    assert testable.testable and not untestable.testable
    fork = next(f for f in p.forks if f.source == "rival")
    assert "gpa_nam_truoc" in fork.change


def test_a_rival_check_on_a_column_known_after_the_outcome_is_refused():
    doc = gpa_input(
        rivals=[
            {
                "statement": "Students who study less work more",
                "check": {"kind": "adjust_for", "column": "gio_tu_hoc"},
            }
        ]
    )
    _, question, data, decisions, _ = _design(doc)
    p = fill(question, data, decisions, aggregates=AGG).protocol
    (rival,) = p.rivals
    assert not rival.testable and "gio_tu_hoc" in rival.how
    assert not any(f.source == "rival" for f in p.forks)
    # nor one with the outcome or what it is compared by: it would run and tell nothing apart
    for kind in ("adjust_for", "negative_control_outcome"):
        for column in (data.outcome, *decisions.exposed):
            check = RivalCheck(rival=rival.statement, kind=kind, column=column)
            d = decisions.model_copy(update={"rival_checks": [check]})
            (said,) = fill(question, data, d, aggregates=AGG).protocol.rivals
            assert not said.testable and "itself is about" in said.how


def test_what_defines_the_population_selects_the_rows_of_both_groups():
    doc = gpa_input()
    later = {"column": "nam_hoc", "op": ">=", "value": 2}
    doc["hypotheses"][0]["population"]["eligibility"] = [later]
    _, question, _, decisions, _ = _design(doc)
    assert all(side[-1].column == "nam_hoc" for side in (decisions.groups.a, decisions.groups.b))
    assert not_applied(question, decisions) == ""


def test_a_column_the_question_learned_is_known_too_late_stays_out_of_the_plan():
    doc = gpa_input()
    doc["hypotheses"][0]["asked"] = {"known_after": ["nganh"]}
    data = tightened(gpa_data(), DesignInput.model_validate(doc))
    assert data.column("nganh").measured_after_outcome
    assert not data.column("nam_hoc").measured_after_outcome


@pytest.mark.parametrize(("value", "status", "before", "changed", "late"), [
    ("before_groups", "said", "yes", "no", False),
    ("before_groups", "assumed", "unknown", "unknown", False),
    ("after_groups", "sourced", "no", "unknown", False),
    ("before_outcome", "said", "unknown", "unknown", False),
    ("after_outcome", "said", "no", "unknown", True),
    (None, "not_known", "unknown", "unknown", False),
])  # fmt: skip
def test_a_covariate_starts_with_what_is_known_of_its_time_and_no_more(
    value, status, before, changed, late
):
    doc = gpa_input()
    column = next(c for c in doc["data"]["dictionary"] if c["name"] == "nganh")
    said = {"value": value, "status": status, "words": "w", "source": "r"}
    column |= {"measured": "unknown", "timing": said}
    _, _, data, decisions, _ = _design(doc)
    answer = next(v for v in decisions.variables if v.column == "nganh")
    assert (answer.before, answer.changed_by_exposure) == (before, changed)
    assert data.column("nganh").measured_after_outcome is late


def test_when_a_column_was_measured_stated_in_the_input_is_not_an_open_question_again():
    facts = gpa_data()
    asked = [c.model_copy(update={"timing_open": True}) for c in facts.columns]
    doc = gpa_input()
    columns = {c["name"]: c for c in doc["data"]["dictionary"]}
    columns["nganh"]["measured"] = "unknown"
    # what an assistant took for granted leaves the question open; what a person said closes it
    said = {"value": "before_groups", "words": "Set on entry.", "source": "r"}
    columns["nam_hoc"] |= {"measured": "before_time_zero", "timing": {**said, "status": "assumed"}}
    columns["gpa_nam_truoc"] |= {"measured": "unknown", "timing": {**said, "status": "said"}}
    limit = DataLimit(id="t", kind="timing_open", text="Nobody said for sure: gpa_nam_truoc, nganh",
                      columns=["gpa_nam_truoc", "nganh"])  # fmt: skip
    data = tightened(facts.model_copy(update={"columns": asked, "limitations": [limit]}),
                     DesignInput.model_validate(doc))  # fmt: skip
    (kept,) = data.limitations  # what is said since is no longer told as unknown
    assert (kept.text, kept.columns) == ("Nobody said for sure: nganh", ["nganh"])
    assert not data.column("thu_nhap_gd").timing_open  # stated: before time zero
    assert data.column("nganh").timing_open and data.column("nam_hoc").timing_open
    assert not data.column("gpa_nam_truoc").timing_open
    assert data.column("gio_tu_hoc").measured_after_outcome


def test_the_question_stage_validates_against_this_schema():
    """The question stage checks its output against a copy of this schema: the copy is this one."""
    import json
    from pathlib import Path

    copy_path = Path(__file__).parents[2] / "question/src/logos_question/design-input.schema.json"
    assert json.loads(copy_path.read_text(encoding="utf-8")) == schema()


def test_an_amount_starts_the_design_without_two_groups_and_its_step_is_settled():
    from fixtures import gpa_data, gpa_question

    from logos_design import fill
    from logos_design.fill import Aggregates

    contrast = {"kind": "amount", "text": "more against less work",
                "exposure": {"column": "gio_lam"}}  # fmt: skip
    parsed = DesignInput.model_validate(gpa_input(contrast=contrast))
    assert not required_gaps(parsed, "H1")
    decisions, _ = prefilled(parsed, "H1", ["mean_difference"])
    assert decisions.groups is None and decisions.exposed == ["gio_lam"]
    counted = Aggregates(n=400, sd=0.5, exposure_quarters=[5.0, 15.0])
    made = fill(gpa_question(), gpa_data(), decisions, aggregates=counted)
    assert not [p for p in made.problems if p.field == "groups"]
    settled = made.protocol.decisions.exposure
    assert (settled.step, settled.step_from) == (10.0, "quarters")
    assert "each 10 more of gio_lam" in made.protocol.analysis.rule.text
    assert "straight_line" in [f.id for f in made.protocol.forks]
