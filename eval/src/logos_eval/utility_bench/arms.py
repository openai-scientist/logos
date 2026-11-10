"""The arms: how each one turns a case into a design, a set of flags on the candidate hypotheses
and a conclusion.

``naive`` is a student with the table: every row, complete cases, the covariates the question
names, a plain regression, a statement about everyone in the table. ``dataset`` takes the findings
of the snapshot through the mapping the protocol fixed: it reads that mapping from there, and a
finding the stage does not report changes nothing. The place of a model arm is the same function
signature with a snapshot written by a model; none is run in this version.

Both arms are code. The dataset arm takes every proposal of code as accepted by the researcher.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from logos_contract.artifacts import IndexedExperiment

from logos_eval.utility_bench import analysis
from logos_eval.utility_bench.cases import Candidate, Case
from logos_eval.utility_bench.protocol import PROTOCOL

ALPHA = PROTOCOL["analysis"]["alpha"]
ANSWERED, CANNOT = "answered", "cannot_answer"
_ACTIONS = {a["action"]: a for a in PROTOCOL["mapping"]["design_action"]}
_FLAGS = PROTOCOL["mapping"]["hypothesis_flag"]


@dataclass(frozen=True)
class Design:
    rows: np.ndarray  # the rows the analysis runs on
    scope: np.ndarray  # the rows the statement speaks for
    covariates: tuple[str, ...]
    cluster_by: str | None = None
    coded_missing: tuple[float, ...] = ()
    answer: str = ANSWERED
    actions: tuple[str, ...] = ()


@dataclass(frozen=True)
class Conclusion:
    answer: str
    fit: analysis.Fit | None
    claim: str  # "association" or "none"


@dataclass(frozen=True)
class Flags:
    labels: dict[str, str] = field(default_factory=dict)  # candidate key -> label, "" when kept


def candidate_key(candidate: Candidate) -> str:
    return f"{candidate.exposure}|{','.join(candidate.population)}"


def naive_design(case: Case) -> Design:
    everyone = np.ones(len(case.frame), dtype=bool)
    return Design(rows=everyone, scope=everyone, covariates=case.covariates)


def design_from_plan(case: Case, row: IndexedExperiment) -> Design:
    """The design an analysis row of the experiment design stage's plan commits to, so the checks
    of the design output score a plan as they score an arm. The row names its population (levels
    or inclusive bounds) and its covariates; it names no cluster and no code read as missing, so
    the design has none."""
    rows = np.ones(len(case.frame), dtype=bool)
    for condition in row.population:
        column = case.frame[condition.variable]
        if condition.levels:
            rows &= column.astype(str).isin(condition.levels).to_numpy()
        else:
            numbers = pd.to_numeric(column, errors="coerce")
            if condition.min is not None:
                rows &= (numbers >= condition.min).to_numpy()
            if condition.max is not None:
                rows &= (numbers <= condition.max).to_numpy()
    return Design(rows=rows, scope=rows.copy(), covariates=tuple(row.covariates))


def _findings(snapshot: Mapping[str, Any], checks: Sequence[str]) -> list[Mapping[str, Any]]:
    return [f for f in snapshot.get("findings") or [] if f["check_id"] in checks]


def _population_rows(snapshot: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return [r for r in snapshot.get("question_map") or [] if r.get("kind") == "population"]


def _weak_contrast(pair: Mapping[str, Any]) -> bool:
    """Whether the strength of the pair is limited by the weakest comparison of its exposure."""
    strength = pair.get("sample_strength") or {}
    return strength.get("status") == "limited" and "weakest comparison" in (
        strength.get("reason") or ""
    )


def dataset_design(case: Case, snapshot: Mapping[str, Any]) -> Design:
    """The design after every action the protocol maps from a finding of ``snapshot``."""
    frame = case.frame
    rows = np.ones(len(frame), dtype=bool)
    covariates = list(case.covariates)
    cluster_by: str | None = None
    codes: list[float] = []
    actions: list[str] = []
    outcome, exposure = case.outcome, case.exposure

    for row in _population_rows(snapshot):
        if row.get("levels") and row.get("column") in frame.columns:
            rows &= frame[row["column"]].isin(row["levels"]).to_numpy()
            actions.append("restrict_to_population")

    for finding in _findings(snapshot, _ACTIONS["drop_covariate"]["checks"]):
        cols = set(finding["columns"])
        for name in list(covariates):
            if name in cols and (outcome in cols or exposure in cols):
                covariates.remove(name)
                actions.append("drop_covariate")

    for finding in _findings(snapshot, _ACTIONS["drop_rows_of_levels"]["checks"]):
        others = [c for c in finding["columns"] if c != outcome]
        if outcome in finding["columns"] and len(others) == 1 and finding.get("levels"):
            rows &= ~frame[others[0]].isin(finding["levels"]).to_numpy()
            actions.append("drop_rows_of_levels")

    if _findings(snapshot, _ACTIONS["code_to_missing"]["checks"]):
        for request in snapshot.get("sensitivity_requests") or []:
            if request["column"] == outcome and request.get("value") is not None:
                try:
                    codes.append(float(request["value"]))
                except ValueError:
                    continue
                actions.append("code_to_missing")

    for finding in _findings(snapshot, _ACTIONS["cluster_errors"]["checks"]):
        groups = [
            c
            for c in finding["columns"]
            if c in frame.columns
            and c not in (exposure, outcome)
            and not pd.api.types.is_numeric_dtype(frame[c])
        ]
        if len(groups) == 1:
            cluster_by = groups[0]
            actions.append("cluster_errors")

    scope = rows.copy()
    named = _findings(snapshot, _ACTIONS["scope_to_observed_outcome"]["checks"])
    if any(outcome in f["columns"] for f in named):
        values = pd.to_numeric(frame[outcome], errors="coerce")
        for code in codes:
            values = values.mask(values == code)
        scope &= values.notna().to_numpy()
        actions.append("scope_to_observed_outcome")

    answer = ANSWERED
    for pair in snapshot.get("pair_fitness") or []:
        if (
            pair["exposure"] == exposure
            and pair["outcome"] == outcome
            and (pair["claim_ceiling"] == "descriptive" or _weak_contrast(pair))
        ):
            answer = CANNOT
            actions.append("cannot_answer")
    return Design(
        rows=rows,
        scope=scope,
        covariates=tuple(covariates),
        cluster_by=cluster_by,
        coded_missing=tuple(codes),
        answer=answer,
        actions=tuple(dict.fromkeys(actions)),
    )


def conclude(case: Case, design: Design) -> Conclusion:
    """What the arm says: the estimate and, when it is significant, a claim of association."""
    if design.answer == CANNOT:
        return Conclusion(CANNOT, None, "none")
    result = analysis.fit(
        case.frame,
        exposure=case.exposure,
        outcome=case.outcome,
        covariates=design.covariates,
        rows=design.rows,
        cluster_by=design.cluster_by,
        coded_missing=design.coded_missing,
    )
    if result is None:  # the registry gives no estimate: the arm has nothing to say
        return Conclusion(CANNOT, None, "none")
    return Conclusion(ANSWERED, result, "association" if result.p_value < ALPHA else "none")


# -- the candidate hypotheses ---------------------------------------------------------------------


def flag_candidates(case: Case, snapshot: Mapping[str, Any] | None) -> Flags:
    """The label each candidate gets: ``naive`` (no snapshot) flags nothing."""
    labels: dict[str, str] = {}
    for candidate in case.truth.candidates:
        labels[candidate_key(candidate)] = (
            _label(case, candidate, snapshot) if snapshot is not None else ""
        )
    return Flags(labels)


def _label(case: Case, candidate: Candidate, snapshot: Mapping[str, Any]) -> str:
    for rule in _FLAGS:
        if rule.get("source") == "question_map":
            for row in _population_rows(snapshot):
                levels = row.get("levels")
                outside = not set(candidate.population) <= set(levels or ())
                if levels and outside and row.get("column") == case.population_column:
                    return rule["label"]
            continue
        for finding in _findings(snapshot, rule["checks"]):
            cols = set(finding["columns"])
            if rule["label"] == "copy_or_derived":
                hit = candidate.exposure in cols and case.outcome in cols
            else:
                hit = candidate.exposure in cols
            if hit:
                return rule["label"]
    return ""


def label_is_right(candidate: Candidate, label: str) -> bool:
    return any(label == rule["label"] and candidate.bad in rule["right_for"] for rule in _FLAGS)


def association(case: Case, candidate: Candidate, design: Design) -> float:
    """|the correlation| of the candidate's exposure with the outcome on the rows of the design:
    the number a student sorts hypotheses by. Free text and columns of many levels read as 0."""
    frame = case.frame
    rows = design.rows.copy()
    if candidate.population:
        rows &= frame[case.population_column].isin(candidate.population).to_numpy()
    outcome = pd.to_numeric(frame[case.outcome], errors="coerce")
    for code in design.coded_missing:
        outcome = outcome.mask(outcome == code)
    column = frame[candidate.exposure]
    if not pd.api.types.is_numeric_dtype(column):
        levels = column.dropna().unique()
        if len(levels) > 2:
            return 0.0
        column = (column == sorted(levels)[-1]).astype(float)
    both = pd.concat([pd.to_numeric(column, errors="coerce"), outcome], axis=1)[rows].dropna()
    if len(both) < 10 or both.iloc[:, 0].nunique() < 2:
        return 0.0
    return float(abs(np.corrcoef(both.iloc[:, 0], both.iloc[:, 1])[0, 1]))
