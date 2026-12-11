"""Inputs of the two examples of the ED specification: Bank Marketing (a method comparison on
data in time order with a sealed tail) and students' work and GPA (a comparison of groups with
adjustment, no seal)."""

from __future__ import annotations

from typing import Any

from logos_design.model import (
    ColumnFact,
    DataFacts,
    Decisions,
    Groups,
    HandedRule,
    LookFact,
    QuestionFacts,
    RowFilter,
    Sealed,
    VariableAnswer,
)

SHA = "a" * 64


def bank_data(**changes: Any) -> DataFacts:
    base = dict(
        handoff_schema_version="1.2",
        workspace_id="ws-data",
        data_version_id="dv-1",
        clean_version_id="cv-3",
        clean_sha256=SHA,
        rows=41188,
        outcome="y",
        outcome_kind="binary",
        positive_class="yes",
        columns=[
            ColumnFact(name="y", role="outcome"),
            ColumnFact(name="duration", forbidden=True),
            ColumnFact(name="age"),
            ColumnFact(name="contact_date", role="time"),
        ],
        constraints=[
            HandedRule(kind="forbidden_column", columns=["duration"]),
            HandedRule(kind="time_index", columns=["contact_date"]),
            HandedRule(kind="keep_row_order", columns=["contact_date"]),
            HandedRule(kind="sealed_part", columns=[]),
        ],
        readiness="confirmation",
        sealed=Sealed(method="by_time", rows=8238),
        looks=[],
        published=True,
    )
    base.update(changes)
    return DataFacts(**base)


def bank_question(**changes: Any) -> QuestionFacts:
    base = dict(
        object_id="q-bank",
        version=1,
        status="approved",
        question_type="compare_methods",
        text="Does SMOTE give a higher average precision than class weighting?",
        looked="before",
    )
    base.update(changes)
    return QuestionFacts(**base)


def bank_decisions(**changes: Any) -> Decisions:
    base = dict(
        level="confirmation",
        outcome="y",
        primary_metric="average_precision",
        sesoi=0.01,
        arms=["imbalance:class_weight", "imbalance:smote"],
        # steps 3 and 5 of ed-1.2: what was known before, where the margin comes from
        known_before="Only the column list and the class counts; no relation to the outcome.",
        sesoi_basis="practical",
        sesoi_source="The fraud team acts on a gain of one point of average precision.",
    )
    base.update(changes)
    return Decisions(**base)


def gpa_data(**changes: Any) -> DataFacts:
    base = dict(
        handoff_schema_version="1.2",
        workspace_id="ws-data",
        data_version_id="dv-9",
        clean_version_id="cv-3",
        clean_sha256=SHA,
        rows=1200,
        outcome="gpa_cuoi_nam",
        outcome_kind="continuous",
        columns=[
            ColumnFact(name="gpa_cuoi_nam", role="outcome"),
            ColumnFact(name="gio_lam"),
            ColumnFact(name="thu_nhap_gd"),
            ColumnFact(name="gio_tu_hoc"),
            ColumnFact(name="nganh"),
            ColumnFact(name="nam_hoc"),
            ColumnFact(name="gpa_nam_truoc"),
        ],
        constraints=[],
        readiness="confirmation",
        sealed=None,
        looks=[],
        published=True,
    )
    base.update(changes)
    return DataFacts(**base)


def gpa_question(**changes: Any) -> QuestionFacts:
    base = dict(
        object_id="q-gpa",
        version=2,
        status="approved",
        question_type="compare_groups",
        text="Do students working more than 15 hours a week have a lower GPA?",
        looked="before",
    )
    base.update(changes)
    return QuestionFacts(**base)


def gpa_decisions(**changes: Any) -> Decisions:
    base = dict(
        level="confirmation",
        outcome="gpa_cuoi_nam",
        primary_metric="mean_difference",
        sesoi=0.15,
        sesoi_basis="literature",
        sesoi_source="A tenth to a fifth of a grade point in published studies of work hours.",
        known_before="The data descriptor and the column list; no relation to the outcome.",
        groups=Groups(
            a=[RowFilter(column="gio_lam", op=">", value=15)],
            b=[RowFilter(column="gio_lam", op="==", value=0)],
            a_label="Working more than 15 h",
            b_label="Not working",
        ),
        variables=[
            VariableAnswer(column="thu_nhap_gd", before="yes", changed_by_exposure="no"),
            VariableAnswer(column="gio_tu_hoc", before="no", changed_by_exposure="yes"),
            VariableAnswer(column="nganh", before="yes", changed_by_exposure="no"),
            VariableAnswer(column="nam_hoc", before="yes", changed_by_exposure="no"),
            VariableAnswer(column="gpa_nam_truoc", before="unknown", changed_by_exposure="maybe"),
        ],
    )
    base.update(changes)
    return Decisions(**base)


LOOK_ALL = LookFact(columns=["gio_lam", "gpa_cuoi_nam"], part="all")
