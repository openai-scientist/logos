# ruff: noqa: E501 -- a table of cases: one case per line reads better than wrapped
"""Designs to test the core with: plans that each carry one fault, and one sound design per
question type with a small table it can run on.

The faults are classic errors of the literature: a forgotten unit, learning outside the folds, a
plain t-test on folds, a forbidden or late column, no baseline, accuracy on a rare class, no
correction, too few folds, a rule written after the fact."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from logos_design import fill
from logos_design.model import (
    ColumnFact,
    DataFacts,
    Decisions,
    Deviation,
    Groups,
    HandedRule,
    QuestionFacts,
    RowFilter,
    Sealed,
    VariableAnswer,
)

#: Problems that only say a step is still to do, not that the design is wrong.
PROCESS = {"DRY_RUN_REQUIRED", "SUBMISSION_NOT_READY"}
REASON = "Changed on purpose as a seeded fault, to see it caught."


# ---- inputs ------------------------------------------------------------------------------------


def question(qtype: str, **kw: Any) -> QuestionFacts:
    base = dict(
        object_id=f"q-{qtype}",
        version=1,
        status="approved",
        question_type=qtype,
        text=f"A {qtype.replace('_', ' ')} question",
        looked="before",
    )
    base.update(kw)
    return QuestionFacts(**base)


def bank(**kw: Any) -> DataFacts:
    base = dict(
        handoff_schema_version="1.2",
        workspace_id="ws",
        data_version_id="dv",
        clean_version_id="cv",
        clean_sha256="a" * 64,
        rows=360,
        outcome="y",
        outcome_kind="binary",
        positive_class="yes",
        columns=[
            ColumnFact(name="y", role="outcome"),
            ColumnFact(name="duration", forbidden=True),
            ColumnFact(name="age"),
            ColumnFact(name="job"),
            ColumnFact(name="contact_date", role="time"),
        ],
        constraints=[
            HandedRule(kind="forbidden_column", columns=["duration"]),
            HandedRule(kind="time_index", columns=["contact_date"]),
        ],
        readiness="confirmation",
        sealed=Sealed(method="by_time", rows=72),
        published=True,
    )
    base.update(kw)
    return DataFacts(**base)


def gpa(**kw: Any) -> DataFacts:
    base = dict(
        handoff_schema_version="1.2",
        workspace_id="ws",
        data_version_id="dv",
        clean_version_id="cv",
        clean_sha256="b" * 64,
        rows=300,
        outcome="gpa",
        outcome_kind="continuous",
        columns=[
            ColumnFact(name="gpa", role="outcome"),
            ColumnFact(name="hours"),
            ColumnFact(name="income"),
            ColumnFact(name="study"),
            ColumnFact(name="major"),
        ],
        readiness="confirmation",
        published=True,
    )
    base.update(kw)
    return DataFacts(**base)


def sales(**kw: Any) -> DataFacts:
    base = dict(
        handoff_schema_version="1.2",
        workspace_id="ws",
        data_version_id="dv",
        clean_version_id="cv",
        clean_sha256="c" * 64,
        rows=300,
        outcome="sales",
        outcome_kind="continuous",
        columns=[
            ColumnFact(name="sales", role="outcome"),
            ColumnFact(name="day", role="time"),
            ColumnFact(name="price"),
            ColumnFact(name="promo"),
        ],
        constraints=[HandedRule(kind="time_index", columns=["day"])],
        readiness="analysis",
        published=True,
    )
    base.update(kw)
    return DataFacts(**base)


def bank_decisions(**kw: Any) -> Decisions:
    base = dict(
        level="exploration",
        outcome="y",
        primary_metric="average_precision",
        sesoi=0.01,
        arms=["imbalance:class_weight", "imbalance:smote"],
        known_before="Only the column list and the class counts; no relation to the outcome.",
        sesoi_basis="practical",
        sesoi_source="The fraud team acts on a gain of one point of average precision.",
    )
    base.update(kw)
    return Decisions(**base)


def gpa_groups() -> Groups:
    return Groups(
        a=[RowFilter(column="hours", op=">", value=15)],
        b=[RowFilter(column="hours", op="==", value=0)],
        a_label="More than 15 h",
        b_label="None",
    )


def gpa_decisions(**kw: Any) -> Decisions:
    base = dict(
        level="exploration",
        outcome="gpa",
        primary_metric="mean_difference",
        sesoi=0.15,
        sesoi_basis="literature",
        sesoi_source="A tenth to a fifth of a grade point in published studies of work hours.",
        known_before="The data descriptor and the column list; no relation to the outcome.",
        groups=gpa_groups(),
        variables=[
            VariableAnswer(column="income", before="yes", changed_by_exposure="no"),
            VariableAnswer(column="study", before="no", changed_by_exposure="yes"),
        ],
    )
    base.update(kw)
    return Decisions(**base)


def dev(field_name: str, standard: Any, value: Any) -> Deviation:
    return Deviation(field=field_name, standard_value=standard, value=value, reason=REASON)


# ---- the cases ------------------------------------------------------------------------------------


@dataclass
class Case:
    name: str
    expect: str
    build: Any  # () -> the codes of the problems that block


def _codes(filled) -> list[str]:
    return [p.code for p in filled.problems if p.blocking]


def plan_faults() -> list[Case]:
    cm = question("compare_methods")
    pr = question("predict")
    grouped = bank(
        columns=[*bank().columns, ColumnFact(name="client", role="unit")],
        constraints=[*bank().constraints, HandedRule(kind="split_by_group", columns=["client"])],
    )
    base_cm = fill(cm, bank(), bank_decisions()).protocol
    base_pr = fill(pr, bank(constraints=[]), bank_decisions(arms=[])).protocol
    base_conf = fill(cm, bank(), bank_decisions(level="confirmation")).protocol

    def f(*a, **k):
        return lambda: _codes(fill(*a, **k))

    return [
        Case("a unit's rows on both sides", "STANDARD_RULE_FIXED",
             f(cm, grouped, bank_decisions(), deviations=[dev("validation.group_by", ["client"], [])])),
        Case("learning outside the folds", "STANDARD_RULE_FIXED",
             f(cm, bank(), bank_decisions(), deviations=[dev("validation.learned_in_fold", base_cm.validation.learned_in_fold, [])])),
        Case("plain t-test on folds", "STANDARD_RULE_FIXED",
             f(pr, bank(constraints=[]), bank_decisions(arms=[]), deviations=[dev("analysis.test", base_pr.analysis.test, "paired_t")])),
        Case("forbidden column as a predictor", "COLUMN_FORBIDDEN",
             f(pr, bank(), bank_decisions(arms=[], features=["duration", "age"]))),
        Case("column measured after the outcome", "COLUMN_FORBIDDEN",
             f(pr, bank(columns=[*bank().columns, ColumnFact(name="paid", measured_after_outcome=True)]),
               bank_decisions(arms=[], features=["paid", "age"]))),
        Case("no baseline", "STANDARD_RULE_FIXED",
             f(cm, bank(), bank_decisions(), deviations=[dev("matrix.baseline", "logistic_regression", None)])),
        Case("accuracy on a rare class", "CHOICE_NOT_ALLOWED",
             f(cm, bank(), bank_decisions(primary_metric="accuracy"))),
        Case("no correction for several comparisons", "STANDARD_RULE_FIXED",
             f(cm, bank(), bank_decisions(level="confirmation"),
               deviations=[dev("analysis.multiplicity", base_conf.analysis.multiplicity, "none")])),
        Case("two folds", "STANDARD_RULE_FIXED",
             f(pr, bank(constraints=[]), bank_decisions(arms=[]), deviations=[dev("validation.folds", 5, 2)])),
        Case("the rule changed by a deviation", "STANDARD_RULE_FIXED",
             f(cm, bank(), bank_decisions(), deviations=[dev("analysis.rule", base_cm.analysis.rule.model_dump(), {"template": "any"})])),
    ]  # fmt: skip


def clean_plans() -> list[tuple[str, Any, Any, Any]]:
    """Sound designs, one per question type: (type, question, data, decisions)."""
    return [
        ("compare_methods", question("compare_methods"), bank(), bank_decisions(level="confirmation")),
        ("compare_groups", question("compare_groups"), gpa(), gpa_decisions(level="confirmation")),
        ("predict", question("predict"), bank(constraints=[]), bank_decisions(arms=[])),
        ("describe", question("describe"), gpa(), Decisions(level="exploration", outcome="gpa", primary_metric="mean", target=0.1)),
        ("cluster", question("cluster"), gpa(), Decisions(level="exploration", primary_metric="stability", features=["hours", "study", "income"], target=0.6)),
        ("forecast", question("forecast"), sales(), Decisions(level="exploration", outcome="sales", primary_metric="mae", sesoi=1.0, horizon=1)),
        ("explore", question("explore"), gpa(), Decisions(level="exploration", outcome="gpa")),
        ("ablation", question("ablation"), bank(constraints=[]), bank_decisions(arms=["ablation:class_weight", "ablation:smote", "ablation:tuning"])),
    ]  # fmt: skip


# ---- tables ------------------------------------------------------------------------


def tables() -> dict[str, Any]:
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(11)
    n = 300
    bank_table = pd.DataFrame(
        {
            "age": rng.integers(18, 80, n).astype(float),
            "job": rng.choice(["admin", "services", "retired"], n),
            "contact_date": pd.date_range("2020-01-01", periods=n, freq="D").astype(str),
            "y": rng.choice(["yes", "no"], n, p=[0.2, 0.8]),
        }
    )
    gpa_table = pd.DataFrame(
        {
            "hours": rng.choice([0.0, 5.0, 20.0], n),
            "gpa": rng.normal(3, 0.4, n),
            "income": rng.normal(10, 2, n),
            "study": rng.normal(12, 3, n),
            "major": rng.choice(["a", "b"], n),
        }
    )
    sales_table = pd.DataFrame(
        {
            "day": np.arange(n).astype(float),
            "price": rng.normal(10, 1, n),
            "promo": rng.choice([0.0, 1.0], n),
            "sales": rng.normal(100, 10, n),
        }
    )
    return {"bank": bank_table, "gpa": gpa_table, "sales": sales_table}
