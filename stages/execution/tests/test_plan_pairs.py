"""Which configuration Execution reads against which: the no-skill baseline (ed-1.3) is always
the reference, whatever order the plan names its arms in."""

from __future__ import annotations

import pytest
from logos_design import fill
from logos_design.model import ColumnFact, DataFacts, Decisions, HandedRule, QuestionFacts, Sealed

from logos_execution.plan import pairs


def _protocol(arms: list[str]):
    data = DataFacts(
        handoff_schema_version="1.2", workspace_id="ws", data_version_id="dv",
        clean_version_id="cv", clean_sha256="a" * 64, rows=600, outcome="y",
        outcome_kind="binary", positive_class="yes",
        columns=[ColumnFact(name="y", role="outcome"),
                 *(ColumnFact(name=f"x{i}", kind="continuous") for i in (1, 2))],
        constraints=[HandedRule(kind="sealed_part", columns=[])], readiness="confirmation",
        sealed=Sealed(method="random", rows=200), looks=[], published=True,
    )  # fmt: skip
    question = QuestionFacts(
        object_id="q-1", version=1, status="approved", question_type="compare_methods",
        text="Does logistic regression predict y better than a constant?", looked="before",
    )  # fmt: skip
    decisions = Decisions(
        level="confirmation", outcome="y", primary_metric="roc_auc", sesoi=0.05, arms=arms,
        known_before="Only the column list.", sesoi_basis="practical",
        sesoi_source="A model that ranks cases this much better than chance is worth using.",
    )  # fmt: skip
    return fill(question, data, decisions).protocol


@pytest.mark.parametrize(
    "arms",
    [
        ["model:logistic_regression", "model:no_skill"],
        ["model:no_skill", "model:logistic_regression"],
    ],
)
def test_a_model_is_read_against_the_no_skill_baseline(arms):
    protocol = _protocol(arms)
    ids = {c.model: c.id for c in protocol.matrix}
    assert pairs(protocol) == [(ids["logistic_regression"], ids["no_skill"])]
