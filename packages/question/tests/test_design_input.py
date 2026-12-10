from datetime import UTC, datetime

import pytest

from logos_data.record import MemoryRecord
from logos_question import design_input
from logos_question.handoff import publish

from .test_handoff import _hypothesis, _question


def test_builds_the_ed_input_using_approved_statements_and_explicit_design_fields():
    record = MemoryRecord()
    question = record.append(_question("What affects GPA?", main=True, chosen_by="person:dat"))
    original = record.append(_hypothesis(question, "Work lowers GPA."))
    record.append(_hypothesis(question, "Weak students work more.", rival=True))
    snapshot = publish(record, by="person:dat")
    data = {
        "workspace_id": "data-1", "clean_version_id": "clean-1", "sha256": "a" * 64,
        "rows": 400, "source": "Licensed study dataset", "unit": "one student",
        "dictionary": [{"name": "gpa", "meaning": "Grade average", "kind": "numeric",
                        "role": "outcome", "measured": "at_outcome"}],
    }
    spec = {
        "id": original.id, "question_type": "explore", "claim": "exploratory",
        "population": {"text": "Undergraduate students"}, "direction": "decrease",
        "contrast": {"kind": "none", "text": "No group contrast"},
        "prediction": "Lower GPA with more work", "origin": {"kind": "theory"},
    }
    fields = {"data": data, "hypotheses": [spec],
              "researcher": {"prior_knowledge": "The published column descriptions."}}
    now = datetime(2026, 12, 10, tzinfo=UTC)
    output = design_input.build(snapshot, fields, at=now)
    assert output["schema"] == "logos.design-input/1.0"
    assert output["hypotheses"][0]["statement"] == original.statement
    assert output["hypotheses"][0]["falsification"] == original.refuted_if

    with pytest.raises(design_input.InputRefused, match="approved hypothesis"):
        design_input.build(snapshot, {**fields, "hypotheses": [{**spec, "id": "new"}]}, at=now)
    with pytest.raises(design_input.InputRefused, match="direction"):
        invalid = {**fields, "hypotheses": [{**spec, "direction": "bad"}]}
        design_input.build(snapshot, invalid, at=now)


def test_a_question_without_hypotheses_cannot_create_a_design_input():
    record = MemoryRecord()
    record.append(_question("How many students work?", "describe", main=True,
                            chosen_by="person:dat"))  # fmt: skip
    snapshot = publish(record, by="person:dat")
    with pytest.raises(design_input.InputRefused, match="requires at least one"):
        design_input.build(snapshot, {}, at=datetime(2026, 12, 10, tzinfo=UTC))
