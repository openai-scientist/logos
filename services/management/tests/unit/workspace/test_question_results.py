"""What a hypothesis hands on claims no more than its question."""

from __future__ import annotations

from management.workspace.question import results
from management.workspace.question.store import QuestionRecord


def test_the_level_a_hypothesis_hands_on_never_claims_above_its_question():
    """Stated before looking, it is confirmatory only when its question may claim more than an
    exploration: a question whose ceiling is an exploration hands on an exploratory level."""
    from types import SimpleNamespace

    def level(look, ceiling):
        q = SimpleNamespace(id="q", family="predict", ceiling=ceiling, targets={"target": ["y"]},
                            rivals=[], threats=[], population="", done_when="")  # fmt: skip
        x = SimpleNamespace(id="h", question="q", columns={}, test=None, look=look, rival=False)
        h = SimpleNamespace(all_questions=[q], current=[q], hypotheses=[x], failed=[],
                            data=None, record=QuestionRecord([], None, None, False))  # fmt: skip
        made = results._for_design(h, x)
        return made["level"], made["for_design_basis"]["level"]

    assert level("before", "association")[0] == "confirmatory"
    assert level("after", "association")[0] == "exploratory"
    found, basis = level("before", "explore")
    assert found == "exploratory" and "ceiling (explore)" in basis
