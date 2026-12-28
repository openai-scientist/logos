"""Which of the assistant's decisions wait for the researcher: only one that makes the plan answer
another question than the one they chose."""

from __future__ import annotations

import pytest
from logos_design.model import QuestionFacts

from management.workspace.design.decision import asks_another, changed
from management.workspace.design.service import Design

ASKED = {"outcome": "price", "population": "Stones the shop sold", "sesoi": 250,
         "confirm_on": "unseen rows"}  # fmt: skip
START = {"level": "confirmation", "outcome": "price", "population": "Stones the shop sold"}


def _design(asked=ASKED, decisions=START) -> Design:
    question = QuestionFacts.model_validate({
        "object_id": "q", "version": 1, "status": "approved", "question_type": "compare_groups",
        "text": "Does the video raise the price?",
        "hypothesis": {"id": "h", **({"asked": asked} if asked else {})},
    })  # fmt: skip
    empty = Design("d", "w", "t", None, question, None, "dw")  # type: ignore[arg-type]
    return changed(empty, decisions)


@pytest.mark.parametrize(("values", "waits"), [
    ({"primary_metric": "mean_difference"}, False),
    ({"variables": [{"column": "carat", "before": "yes", "changed_by_exposure": "no"}]}, False),
    ({"sesoi": 250}, False),  # the size the question set
    ({"sesoi": 100}, True),
    ({"outcome": "carat"}, True),
    ({"population": "Stones of the last fifth"}, True),
    ({"level": "exploration"}, True),
])  # fmt: skip
def test_only_a_change_of_the_question_waits(values, waits):
    design = _design()
    assert asks_another(design, changed(design, values)) is waits


def test_groups_once_set_are_moved_only_with_the_researcher():
    def groups(a, b):
        return {"groups": {"a": [{"column": "media", "op": "==", "value": a}],
                           "b": [{"column": "media", "op": "==", "value": b}],
                           "a_label": a, "b_label": b}}  # fmt: skip

    design = _design(decisions={**START, **groups("video", "photos")})
    assert asks_another(design, changed(design, groups("video", "none")))
