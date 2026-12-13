"""What a locked comparison of two groups hands on: one 0/1 group Execution can read, the
registry family that computes the plan's estimator, the event and the reference levels."""

from __future__ import annotations

from typing import Any

from logos_contract.artifacts.experiment_design import AnalysisFamily
from logos_design import fill
from logos_design.fill import Aggregates
from logos_design.model import (
    ColumnFact,
    DataFacts,
    Decisions,
    Groups,
    QuestionFacts,
    RowFilter,
)

from management.workspace.design.handoff import STANDARDIZED_RD, experiment


def _data(kind: str = "binary") -> DataFacts:
    return DataFacts(
        handoff_schema_version="1.2",
        workspace_id="ws",
        data_version_id="dv-1",
        clean_version_id="cv-1",
        clean_sha256="a" * 64,
        rows=400,
        outcome="y",
        outcome_kind=kind,
        positive_class="yes" if kind == "binary" else None,
        columns=[ColumnFact(name=n) for n in ("y", "balance", "age", "job")],
        readiness="exploration",
        looks=[],
        published=True,
    )


def _protocol(groups: Groups, kind: str = "binary", **decisions: Any):
    question = QuestionFacts(
        object_id="q", version=1, status="committed", question_type="compare_groups", text="A test"
    )
    d = Decisions(
        level="exploration",
        outcome="y",
        primary_metric="risk_difference" if kind == "binary" else "mean_difference",
        groups=groups,
        **decisions,
    )
    return fill(
        question, _data(kind), d, aggregates=Aggregates(n_a=100, n_b=200, p_a=0.2, p_b=0.2)
    ).protocol


def _threshold() -> Groups:
    return Groups(
        a=[RowFilter(column="balance", op=">=", value=1000)],
        b=[RowFilter(column="balance", op="<", value=1000)],
        a_label="High",
        b_label="Low",
    )


def test_a_threshold_becomes_one_group_and_a_standardized_risk_difference():
    found = experiment(_protocol(_threshold()), "d" * 36)
    assert found.family == AnalysisFamily.logistic_regression
    assert found.metric == STANDARDIZED_RD
    assert found.exposure == ["design_group"] and found.reference_level == "0"
    assert found.event_level == "yes"
    (t,) = found.transforms
    assert t.kind == "at_least" and t.variables == ["balance"] and t.cut == 1000.0


def test_the_lower_side_first_reads_the_reference_as_one():
    low_first = Groups(
        a=[RowFilter(column="balance", op="<", value=1000)],
        b=[RowFilter(column="balance", op=">=", value=1000)],
        a_label="Low",
        b_label="High",
    )
    assert experiment(_protocol(low_first), "d" * 36).reference_level == "1"


def test_two_sets_of_levels_without_adjustment_compare_shares():
    levels = Groups(
        a=[RowFilter(column="job", op="in", value=["admin", "manager"])],
        b=[RowFilter(column="job", op="in", value=["blue-collar"])],
        a_label="Office",
        b_label="Manual",
    )
    found = experiment(_protocol(levels), "d" * 36)
    assert found.family == AnalysisFamily.two_proportion
    (t,) = found.transforms
    assert (
        t.kind == "binarize" and t.levels == ["admin", "manager"] and t.against == ["blue-collar"]
    )


def test_a_continuous_outcome_with_a_threshold_is_a_linear_regression():
    found = experiment(_protocol(_threshold(), kind="continuous"), "d" * 36)
    assert found.family == AnalysisFamily.linear_regression
    assert found.metric == "mean_difference" and found.event_level is None


def test_groups_with_rows_between_them_are_handed_on_with_the_rows_left_out():
    gap = Groups(
        a=[RowFilter(column="balance", op=">", value=15)],
        b=[RowFilter(column="balance", op="==", value=0)],
        a_label="Over 15",
        b_label="None",
    )
    found = experiment(_protocol(gap), "d" * 36)
    assert found.family == AnalysisFamily.logistic_regression
    assert [t.kind for t in found.transforms][-1] == "ratio"
    (row,) = found.population
    assert row.variable == "balance" and row.min == 0.0


def test_a_family_hands_on_the_study_level_for_execution_to_share_by_holm():
    """Execution shares the study's level across a family by Holm's step-down itself (as the
    experiment-design stage hands it on): the design hands on 0.05, not the 0.025 its power was
    planned at, or the level would be divided twice."""
    from logos_design.model import FamilyPlan

    from management.workspace.design.handoff import _family_block

    p = _protocol(_threshold())
    family = FamilyPlan(
        key="k", this="H1", members=[], primary=2, combine="holm", alpha=0.025, text="Holm"
    )
    p = p.model_copy(update={"family": family})
    assert experiment(p, "d" * 36).alpha == 0.05
    block = _family_block(p)
    assert block is not None
    assert block["alpha"] == 0.05 and block["alpha_planned_power"] == 0.025


def test_dry_run_checks_numeric_binary_outcomes_on_only_the_two_approved_groups():
    import pandas as pd

    from management.workspace.design.run import program_check

    groups = Groups(
        a=[RowFilter(column="job", op="==", value="office")],
        b=[RowFilter(column="job", op="==", value="manual")],
        a_label="Office",
        b_label="Manual",
    )
    protocol = _protocol(groups)
    frame = pd.DataFrame({"job": ["office", "manual", "other"] * 40, "y": [0, 1] * 60})
    for positive in (1, 1.0, 0):
        binary = protocol.model_copy(
            update={
                "data": protocol.data.model_copy(update={"positive_class": positive}),
            }
        )
        assert program_check(frame, binary, "d" * 36) == {
            "ok": True,
            "family": "two_proportion",
            "metric": "difference_of_proportions",
            "rows": 80,
        }
