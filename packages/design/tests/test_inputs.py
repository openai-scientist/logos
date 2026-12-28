"""The Design Input Standard: what is missing, what a design starts from, and what steps 2, 5 and 7
read from it (the causal diagram, the published effects, the rivals' checks)."""

from __future__ import annotations

from typing import Any

import pytest
from fixtures import SHA, gpa_data
from pydantic import ValidationError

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


def test_a_complete_input_has_no_required_gap():
    parsed = DesignInput.model_validate(gpa_input())
    assert required_gaps(parsed, "H1") == []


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


def test_a_valid_adjustment_set_holds_against_the_diagram():
    _, question, data, decisions, _ = _design(gpa_input())
    filled = fill(question, data, decisions.model_copy(update={"sesoi": 0.15}), aggregates=AGG)
    check = filled.protocol.dag_check
    assert check is not None and check.valid, check
    assert set(check.adjustment) == {"thu_nhap_gd", "nganh"}
    assert not any(p.code == "ADJUSTMENT_SET_INVALID" for p in filled.problems)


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


def test_a_common_cause_drawn_as_not_measured_is_a_limit_not_a_fault():
    doc = gpa_input()
    drawn = doc["hypotheses"][0]["diagram"]
    drawn["nodes"].append({"name": "motivation", "measured": False})
    drawn["edges"] += [["motivation", "gio_lam"], ["motivation", "gpa_cuoi_nam"]]
    _, question, data, decisions, _ = _design(doc)
    check = fill(question, data, decisions, aggregates=AGG).protocol.dag_check
    assert check.valid and any("motivation" in w for w in check.warnings), check
    # it excuses nothing a measured column can block
    left = [v for v in decisions.variables if v.column != "nganh"]
    check = fill(question, data, decisions.model_copy(update={"variables": left}),
                 aggregates=AGG).protocol.dag_check  # fmt: skip
    assert not check.valid and "nganh" in check.problems[0]


def test_a_rival_with_a_check_becomes_a_robustness_fork():
    _, question, data, decisions, _ = _design(gpa_input())
    p = fill(question, data, decisions, aggregates=AGG).protocol
    testable, untestable = p.rivals
    assert testable.testable and not untestable.testable
    fork = next(f for f in p.forks if f.source == "rival")
    assert "gpa_nam_truoc" in fork.change


def test_the_design_gives_a_rival_its_check_and_adds_one_of_its_own():
    """48 of 48 rivals of the live runs came in words alone and no tool of Design could test one."""
    _, question, data, decisions, _ = _design(gpa_input())
    before = fill(question, data, decisions, aggregates=AGG).protocol
    open_one = next(r for r in before.rivals if not r.testable)
    checks = [
        {"rival": r, "kind": "adjust_for", "column": "gpa_nam_truoc"}
        for r in (open_one.statement, "Stronger students choose fewer hours")
    ]
    decided = type(decisions).model_validate({**decisions.model_dump(), "rival_checks": checks})
    p = fill(question, data, decided, aggregates=AGG).protocol
    assert len(p.rivals) == len(before.rivals) + 1 and all(r.testable for r in p.rivals)
    assert sum(f.source == "rival" for f in p.forks) == 3
    run = [f.check for f in p.forks if f.source == "rival"]
    assert run == [{"adjust_for": "gpa_nam_truoc"}] * 3


def test_two_checks_of_one_rival_are_both_carried_out():
    """A live design gave one rival six columns, and the plan kept the last without a word."""
    _, question, data, decisions, _ = _design(gpa_input())
    before = fill(question, data, decisions, aggregates=AGG).protocol
    rival = next(r for r in before.rivals if not r.testable).statement
    rows = {"column": "gpa_nam_truoc", "op": ">", "value": 2}
    checks = [
        {"rival": rival, "kind": "adjust_for", "column": "gpa_nam_truoc"},
        {"rival": rival, "kind": "restrict", "filter": rows},
    ]
    decided = type(decisions).model_validate({**decisions.model_dump(), "rival_checks": checks})
    p = fill(question, data, decided, aggregates=AGG).protocol
    run = [next(iter(f.check)) for f in p.forks if f.source == "rival"]
    assert run == ["adjust_for", "adjust_for", "restrict"]  # the first is the question's own


def test_a_rival_the_main_analysis_already_adjusts_for_is_not_run_twice():
    _, question, data, decisions, _ = _design(gpa_input(rivals=[
        {"statement": "Majors differ", "check": {"kind": "adjust_for", "column": "nganh"}}
    ]))  # fmt: skip
    p = fill(question, data, decisions, aggregates=AGG).protocol
    assert "nganh" in p.adjust_for and p.rivals[0].testable
    assert "already holds nganh equal" in p.rivals[0].how
    assert not any(f.source == "rival" for f in p.forks)


def test_a_rival_the_plan_dropped_is_told_and_breaks_no_read():
    from logos_design.critique import promise

    _, question, data, decisions, _ = _design(gpa_input())
    asked = {**(question.hypothesis.get("asked") or {}), "rivals": ["Majors differ"]}
    hypothesis = {**question.hypothesis, "asked": asked}
    question = question.model_copy(update={"hypothesis": hypothesis})
    p = fill(question, data, decisions, aggregates=AGG).protocol
    lost = promise(p.model_copy(update={"rivals": []}))
    assert any("is not in the plan" in x for x in lost)


def test_the_margins_considered_carry_their_sources():
    _, question, data, decisions, _ = _design(gpa_input())
    p = fill(question, data, decisions.model_copy(update={"sesoi": 0.15}), aggregates=AGG).protocol
    kinds = {m.kind: m for m in p.margins}
    assert kinds["literature_low"].value == 0.1 and kinds["literature_high"].value == 0.3
    assert kinds["suggested"].source.startswith("literature")
    assert kinds["researcher"].value == 0.15
    assert kinds["detectable"].value == p.diagnosis.detectable  # type: ignore[union-attr]


def test_the_estimand_carries_the_direction_and_the_falsification():
    _, question, data, decisions, _ = _design(gpa_input())
    e = fill(question, data, decisions, aggregates=AGG).protocol.estimand
    assert e is not None and e.direction == "decrease" and "±0.15" in (e.falsification or "")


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


def test_what_defines_the_population_selects_the_rows_of_both_groups():
    doc = gpa_input()
    later = {"column": "nam_hoc", "op": ">=", "value": 2}
    doc["hypotheses"][0]["population"]["eligibility"] = [later]
    _, question, _, decisions, _ = _design(doc)
    assert all(side[-1].column == "nam_hoc" for side in (decisions.groups.a, decisions.groups.b))
    assert not_applied(question, decisions) == ""


def test_a_condition_both_groups_hold_keeps_its_column_in_the_adjustment():
    doc = gpa_input()
    held = {"column": "thu_nhap_gd", "op": "<", "value": 20}
    doc["hypotheses"][0]["population"]["eligibility"] = [held]
    _, question, data, decisions, _ = _design(doc)
    p = fill(question, data, decisions, aggregates=AGG).protocol
    assert set(p.adjust_for) == {"thu_nhap_gd", "nganh"} and p.dag_check.exposure == "gio_lam"


@pytest.mark.parametrize("said", [{"unit": "hộ", "source": "X"}, {}])
def test_a_short_unit_is_taken_as_it_is_and_none_stops_no_plan(said):
    doc = gpa_input()
    del doc["data"]["unit"], doc["data"]["source"]
    doc["data"] |= said
    parsed = DesignInput.model_validate(doc)
    assert (parsed.data.unit, parsed.data.source) == (said.get("unit"), said.get("source"))


def _question_target() -> dict[str, Any]:
    doc = gpa_input(
        kind="question",
        statement="What is the final GPA of first-year students who work?",
        question_type="describe",
        claim="descriptive",
        contrast={"kind": "none", "text": "No comparison"},
        direction="none",
        answered_when="The mean final GPA is estimated with its interval.",
        summary_measure=None,
        confounders=[],
        mediators=[],
        diagram=None,
        rivals=[],
        prior_evidence=[],
        sesoi_suggestion=None,
    )
    for key in ("prediction", "falsification"):
        del doc["hypotheses"][0][key]
    return doc


def test_a_question_target_carries_when_it_is_answered_and_predicts_nothing():
    parsed = DesignInput.model_validate(_question_target())
    target = parsed.hypothesis("H1")
    assert target is not None and target.kind == "question" and target.prediction is None
    question = question_of(parsed, "H1")
    data = tightened(gpa_data(), parsed)
    decisions, _ = prefilled(parsed, "H1", ["mean"])
    e = fill(question, data, decisions, aggregates=AGG).protocol.estimand
    assert e is not None
    assert e.answered_when == "The mean final GPA is estimated with its interval."
    assert e.prediction is None and e.falsification is None


def test_a_hypothesis_without_a_prediction_and_a_question_with_one_are_refused():
    no_prediction = gpa_input()
    del no_prediction["hypotheses"][0]["prediction"]
    with pytest.raises(ValidationError, match="prediction"):
        DesignInput.model_validate(no_prediction)
    predicting = _question_target()
    predicting["hypotheses"][0]["prediction"] = "Working students score lower."
    with pytest.raises(ValidationError, match="no prediction"):
        DesignInput.model_validate(predicting)


def test_a_column_the_question_learned_is_known_too_late_stays_out_of_the_plan():
    doc = gpa_input()
    doc["hypotheses"][0]["asked"] = {"known_after": ["nganh"]}
    data = tightened(gpa_data(), DesignInput.model_validate(doc))
    assert data.column("nganh").measured_after_outcome
    assert not data.column("nam_hoc").measured_after_outcome


def test_the_question_stage_validates_against_this_schema():
    """The question stage checks its output against a copy of this schema: the copy is this one."""
    import json
    from pathlib import Path

    copy_path = Path(__file__).parents[2] / "question/src/logos_question/design-input.schema.json"
    assert json.loads(copy_path.read_text(encoding="utf-8")) == schema()


def test_a_contrast_of_nested_sets_of_columns_starts_the_design_with_them():
    sets = [
        {"id": "set_1", "label": "Work", "columns": ["gio_lam"]},
        {"id": "set_2", "label": "Work and income", "columns": ["gio_lam", "thu_nhap_gd"]},
    ]
    contrast = {"kind": "feature_sets", "text": "each set against the smaller", "sets": sets}
    parsed = DesignInput.model_validate(gpa_input(contrast=contrast))
    decisions, _ = prefilled(parsed, "H1", ["mean_difference"])
    assert [(f.id, f.columns) for f in decisions.feature_sets] == [
        ("set_1", ["gio_lam"]),
        ("set_2", ["gio_lam", "thu_nhap_gd"]),
    ]
    plain, _ = prefilled(DesignInput.model_validate(gpa_input()), "H1", ["mean_difference"])
    assert plain.feature_sets == []


def test_a_comparison_of_groups_takes_an_estimator_and_keeps_the_platforms_beside_it():
    from logos_design import check
    from logos_design.parts import PLATFORM_METHOD

    _, question, data, decisions, _ = _design(gpa_input())
    code = "def estimate(rows, y, group, adjust_for):\n    return 0.0, 1.0, None\n"
    written = {"id": "mine", "kind": "estimator", "label": "By week", "learns": False,
               "why": "Rows of a week are alike", "code": code}  # fmt: skip

    def made(**more):
        own = [{**written, **more}]
        off = [{"id": PLATFORM_METHOD, "reason": "Not wanted beside it"}]
        body = {**decisions.model_dump(), "own_methods": own, "forks_off": off}
        return fill(question, data, type(decisions).model_validate(body), aggregates=AGG)

    got = made()
    assert not [p for p in got.problems if p.code == "OWN_METHOD_INVALID"]
    assert got.protocol.level == fill(question, data, decisions, aggregates=AGG).protocol.level
    assert check.plan(got.protocol)["own_estimator"]["code"] == code
    # live: the plan also said to read the conclusion on the platform's own intervals, the review
    # called it two rules four times, and no tool of the assistant could take it out
    assert not {"skewed_outcome", "unequal_spread"} & {x.id for x in got.protocol.if_then}
    assert next(f for f in got.protocol.forks if f.id == PLATFORM_METHOD).kept
    # as many other ways as the study writes, each a check of its own beside the main one
    body = {**decisions.model_dump(), "own_methods": [
        written, *({**written, "id": i, "beside": True} for i in ("matched", "ranks")),
    ]}  # fmt: skip
    many = fill(question, data, type(decisions).model_validate(body), aggregates=AGG)
    assert not [p for p in many.problems if p.code == "OWN_METHOD_INVALID"]
    assert {"own:matched", "own:ranks"} <= {f.id for f in many.protocol.forks if f.kept}
    refused = made(code="import os\n" + code).problems
    assert [p for p in refused if p.code == "OWN_METHOD_INVALID"]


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
