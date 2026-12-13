from datetime import UTC, datetime

import pytest

from logos_data.record import MemoryRecord
from logos_question import design_input, framing
from logos_question.handoff import publish
from logos_question.objects import Decision

from .test_handoff import _hypothesis, _question, _theory_citation


@pytest.mark.parametrize(("family", "outcome_role"), [("effect", "outcome"), ("associate", "y")])
def test_builds_the_ed_input_using_approved_statements_and_explicit_design_fields(
    family, outcome_role
):
    record = MemoryRecord()
    _theory_citation(record)
    question = record.append(
        _question("What affects GPA?", family, main=True, chosen_by="person:dat")
    )
    original = record.append(
        _hypothesis(question, "Work lowers GPA.").model_copy(
            update={"columns": {outcome_role: ["gpa"]}}
        )
    )
    record.append(_hypothesis(question, "Weak students work more.", rival=True))
    snapshot = publish(record, by="person:dat")
    data = {
        "workspace_id": "data-1",
        "clean_version_id": "clean-1",
        "sha256": "a" * 64,
        "rows": 400,
        "source": "Licensed study dataset",
        "unit": "one student",
        "one_row_per_unit": True,
        "dictionary": [
            {
                "name": "gpa",
                "meaning": "Grade average",
                "kind": "numeric",
                "role": "outcome",
                "measured": "at_outcome",
            }
        ],
    }
    spec = {
        "id": original.id,
        "question_type": "explore",
        "claim": "exploratory",
        "population": {"text": "Undergraduate students"},
        "direction": "decrease",
        "contrast": {"kind": "none", "text": "No group contrast"},
        "prediction": "Lower GPA with more work",
        "origin": {"kind": "theory"},
    }
    fields = {
        "data": data,
        "hypotheses": [spec],
        "researcher": {"prior_knowledge": "The published column descriptions."},
    }
    now = datetime(2026, 12, 10, tzinfo=UTC)
    output = design_input.build(snapshot, fields, at=now)
    assert output["schema"] == "logos.design-input/1.0"
    assert output["data"]["one_row_per_unit"] is True
    assert output["hypotheses"][0]["statement"] == original.statement
    assert output["hypotheses"][0]["falsification"] == original.refuted_if
    with pytest.raises(design_input.InputRefused, match="approved outcome column: gpa"):
        wrong = {**spec, "outcome": {"column": "work_hours"}}
        design_input.build(snapshot, {**fields, "hypotheses": [wrong]}, at=now)

    with pytest.raises(design_input.InputRefused, match="approved hypothesis"):
        design_input.build(snapshot, {**fields, "hypotheses": [{**spec, "id": "new"}]}, at=now)
    with pytest.raises(design_input.InputRefused, match="direction"):
        invalid = {**fields, "hypotheses": [{**spec, "direction": "bad"}]}
        design_input.build(snapshot, invalid, at=now)


def test_a_question_without_hypotheses_hands_on_the_question_itself():
    record = MemoryRecord()
    question = record.append(
        _question("How many students work?", "describe", main=True, chosen_by="person:dat",
                  done_when="The share of students who work is estimated with its interval.")
    )  # fmt: skip
    snapshot = publish(record, by="person:dat")
    now = datetime(2026, 12, 10, tzinfo=UTC)
    with pytest.raises(design_input.InputRefused, match="no hypothesis"):
        design_input.build(snapshot, {}, at=now)
    target = {
        "question_type": "describe",
        "claim": "descriptive",
        "population": {"text": "Undergraduate students"},
        "direction": "none",
        "contrast": {"kind": "none", "text": "No comparison"},
        "origin": {"kind": "theory"},
    }
    fields = {
        "data": {
            "workspace_id": "data-1",
            "clean_version_id": "clean-1",
            "sha256": "a" * 64,
            "rows": 400,
            "source": "Licensed study dataset",
            "unit": "one student",
            "dictionary": [
                {"name": "works", "meaning": "Works for pay", "kind": "binary",
                 "role": "outcome", "measured": "at_outcome"}
            ],
        },
        "hypotheses": [target],
        "researcher": {"prior_knowledge": "The published column descriptions."},
    }  # fmt: skip
    output = design_input.build(snapshot, fields, at=now)
    made = output["hypotheses"][0]
    assert made["kind"] == "question" and made["id"] == question.id
    assert made["statement"] == question.text
    assert made["answered_when"] == question.done_when
    assert "prediction" not in made and "falsification" not in made
    with pytest.raises(design_input.InputRefused, match="makes no prediction"):
        invented = {**target, "prediction": "Most students work"}
        design_input.build(snapshot, {**fields, "hypotheses": [invented]}, at=now)
    with pytest.raises(design_input.InputRefused, match="once"):
        design_input.build(snapshot, {**fields, "hypotheses": [target, target]}, at=now)


def test_a_question_that_never_said_when_it_is_answered_takes_the_researchers_words():
    record = MemoryRecord()
    question = record.append(_question("How many students work?", "describe", main=True,
                                       chosen_by="person:dat"))  # fmt: skip
    # a describe question holds hypotheses too: one is handed without them only when the
    # researcher carries it on without, and design then has nothing to test
    record.append(Decision(stop=framing.HYPOTHESIS_DEFERRED, subject=question.id,
                           choice="deferred", reason="Counts first.", by="person:dat"))  # fmt: skip
    snapshot = publish(record, by="person:dat")
    now = datetime(2026, 12, 10, tzinfo=UTC)
    with pytest.raises(design_input.InputRefused, match="answered_when") as refused:
        design_input.build(snapshot, {"hypotheses": [{"question_type": "describe"}]}, at=now)
    assert refused.value.code == "INPUT_INCOMPLETE"
