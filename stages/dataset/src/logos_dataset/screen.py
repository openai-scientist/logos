"""The screening of the primary table: what to ask the table operation ``screening``, and how its
answer becomes the published findings.

The prelude screens the table before any outcome is known, so every column counts as a measurement.
``refresh`` screens it again once the question map or the outcome names columns: the checks that
relate columns to each other then stop reading the values of the outcomes."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from logos_contract import TableCall
from logos_contract.handoff_dataset import Finding
from logos_engine import RunContext
from logos_engine.harness import Actor, Workspace

from logos_dataset import tables
from logos_dataset.settings import DatasetSettings
from logos_dataset.workspace import (
    PRIMARY,
    columns_of,
    dictionary_of,
    outcome_column,
    put,
    put_anomalies,
    put_findings,
    question_rows,
)

#: Every finding of this module has an id that starts so; a new screening replaces them all.
PREFIX = "screen:"
#: The workspace object of the checks that could not judge; None until a screening has answered.
SKIPPED_CHECKS = "skipped_checks"
_MISSING_ANOMALY = "missing:"
_MISSING_MODEL = "missing_model"
#: The arguments of the operation that are settings of the same name.
_SAME_NAME = (
    "min_cell",
    "max_levels",
    "ordinal_max_levels",
    "missing_pattern_share",
    "co_missing_jaccard",
    "mcar_alpha",
    "little_max_columns",
    "missing_model_alpha",
    "missing_model_auc",
    "missing_model_max_predictors",
    "zero_excess_min",
    "zero_share_min",
    "floor_ceiling_share",
    "floor_ceiling_min_levels",
    "rounding_whipple",
    "rounding_min_levels",
    "rare_event_share",
    "sparse_level_rows",
    "cluster_min_units",
    "cluster_icc_min",
    "drift_fraction",
    "drift_min_d",
    "drift_alpha",
    "linear_vif",
    "linear_max_missing",
    "positivity_bound",
    "positivity_share_max",
    "positivity_min_rows_per_parameter",
)
#: The reasons a data card records. The others are the ordinary answer of a table a check does not
#: apply to, such as a table with no missing cell.
_CARD_REASONS = ("check_failed", "not_finite", "not_estimable")


def screening_call(
    settings: DatasetSettings,
    numeric: list[str],
    dates: list[str],
    identifiers: list[str],
    outcomes: Sequence[str] = (),
    positivity: Sequence[dict[str, Any]] = (),
) -> TableCall:
    """The call of the operation, with its thresholds from ``settings``."""
    return tables.call(
        "screening",
        numeric=numeric,
        dates=dates,
        identifiers=identifiers,
        outcomes=list(outcomes),
        positivity=list(positivity),
        missing_share_max=settings.high_missing,
        leakage_association=settings.leakage_threshold,
        max_columns=settings.numeric_compare_max,
        **{name: getattr(settings, name) for name in _SAME_NAME},
    )


def finding_id(check_id: str, columns: list[str]) -> str:
    """One id per check and list of columns: the list is written as JSON, so that no column name
    can make two lists read alike."""
    return f"{PREFIX}{check_id}:{json.dumps(columns, ensure_ascii=False)}"


def _finding(entry: dict[str, Any]) -> Finding:
    return Finding(id=finding_id(entry["check_id"], entry["columns"]), **entry)


def _missing_anomaly(entry: dict[str, Any]) -> dict[str, Any]:
    """The note on a column whose missing rows other columns can tell apart, named by the strongest
    of those columns."""
    column, by = entry["columns"][:2]
    return {
        "id": f"{_MISSING_ANOMALY}{column}:by:{by}",
        "kind": "structured_missingness",
        "columns": [column, by],
        "counts": {"n_missing": entry["counts"]["n_missing"]},
        "text": f"{by} tells the rows where {column} is missing from the others: its missing "
        "cells may follow how the data were collected, so dropping them can bias an analysis",
        "source": "code",
    }


def record(ws: Workspace, answer: dict[str, Any]) -> None:
    """Replace the findings of the last screening by those of ``answer``. An answer that holds no
    screening (the output firewall withheld it) leaves no finding, because the earlier ones may
    have read an outcome as a measurement, and leaves the skipped checks at None."""
    screened = answer.get("screening")
    found = (screened or {}).get("findings", [])
    put_findings(ws, [_finding(e) for e in found], drop_prefix=PREFIX)
    put_anomalies(
        ws,
        [_missing_anomaly(e) for e in found if e["check_id"] == _MISSING_MODEL],
        drop_prefix=_MISSING_ANOMALY,
    )
    put(ws, SKIPPED_CHECKS, None if screened is None else screened["not_applicable"], Actor.code)


def card_gaps(answer: dict[str, Any]) -> list[str]:
    """What the data card says about the checks that broke on this table."""
    skipped = (answer.get("screening") or {}).get("not_applicable", [])
    return [
        f"The screening check {s['check_id']} reached no conclusion on "
        f"{', '.join(s['columns']) or 'this table'} ({s['reason']})."
        for s in skipped
        if s["reason"] in _CARD_REASONS
    ]


def refresh(ctx: RunContext, ws: Workspace) -> None:
    """Screen the table again with the outcomes and exposures of the question map. Names are kept
    only when the table has them: a column made by the recipe is not in the table screened."""
    present = set(columns_of(ws))
    rows = question_rows(ws)

    def named(kind: str) -> list[str]:
        return [r["column"] for r in rows if r["kind"] == kind and r["column"] in present]

    outcomes = list(dict.fromkeys(named("outcome")))
    if (chosen := outcome_column(ws)) in present and chosen not in outcomes:
        outcomes.append(chosen)
    covariates = [c for c in dict.fromkeys(named("covariate")) if c not in outcomes]
    positivity = [
        {"exposure": exposure, "covariates": covariates}
        for exposure in dict.fromkeys(named("exposure"))
        if exposure not in outcomes
    ]
    dictionary = [r for r in dictionary_of(ws) if r["column"] in present]
    call = screening_call(
        ctx.settings,
        [r["column"] for r in dictionary if r["type"] == "numeric"],
        [r["column"] for r in dictionary if r["type"] == "date"],
        [c for c in (ws.get("identifiers") or {}).get(PRIMARY, []) if c in present],
        outcomes,
        positivity,
    )
    (answer,) = tables.answered(ctx, ws, PRIMARY, [call])
    record(ws, answer)
