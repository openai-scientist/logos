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
from logos_engine import RunContext, StepError
from logos_engine.harness import Actor, Workspace

from logos_dataset import tables
from logos_dataset.settings import DatasetSettings
from logos_dataset.workspace import (
    PRIMARY,
    columns_of,
    declared_outcomes,
    dictionary_of,
    put,
    put_anomalies,
    put_findings,
    question_rows,
)

#: Every finding of this module has an id that starts so; a new screening replaces them all.
PREFIX = "screen:"
#: The workspace object of the checks that could not judge; None until a screening has answered.
SKIPPED_CHECKS = "skipped_checks"
#: The ``check_id`` of the skipped check that stands for a screening that could not run at all.
WHOLE = "screening"
#: The anomalies of measurement that the ``missingness`` answer finds: no screening looks for them.
MEASUREMENT_ANOMALIES = ("near_copy", "scale_shift", "unit_break")
_ANOMALIES_WITHHELD = "the output firewall withheld the missingness answer"
_NOT_RUN_GAP = "The screening could not run"
_NO_SCREENING = "the answer holds no screening"
_RUNNER_FAILED = "RUNNER_FAILED"  # the code of ``local.run_job`` for a job that failed
_RUNNER_STOPPED = "the runner could not compute the screening"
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


def finding_id(check_id: str, columns: list[str], statistic: str | None = None) -> str:
    """One id per check, list of columns and statistic: the list is written as JSON, so that no
    column name can make two lists read alike. A check that finds both ends of a scale on one column
    (``floor_ceiling``) gives two findings of that column, told apart by their statistic."""
    named = f"{PREFIX}{check_id}:{json.dumps(columns, ensure_ascii=False)}"
    return named if statistic is None else f"{named}:{statistic}"


def _finding(entry: dict[str, Any]) -> Finding:
    statistic = (entry.get("statistic") or {}).get("name")
    return Finding(id=finding_id(entry["check_id"], entry["columns"], statistic), **entry)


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


def not_run_reason(answer: dict[str, Any]) -> str | None:
    """Why ``answer`` holds no screening (the output firewall withheld it, or the operation
    refused the request), or None when it holds one. The reasons are fixed texts that name no
    column and no cell."""
    if isinstance(answer.get("screening"), dict):
        return None
    error = answer.get("error")
    return error if isinstance(error, str) and error else _NO_SCREENING


def _not_run(reason: str) -> dict[str, Any]:
    """The skipped check that stands for the whole screening."""
    return {"check_id": WHOLE, "columns": [], "reason": reason}


def _not_run_gap(reason: str) -> str:
    return (
        f"{_NOT_RUN_GAP} ({reason}): no finding came from it, so the missing cells, scales and "
        "structure of the table are not checked."
    )


def record(ws: Workspace, answer: dict[str, Any]) -> None:
    """Replace the findings of the last screening by those of ``answer``. An answer that holds no
    screening leaves no finding, because the earlier ones may have read an outcome as a
    measurement, and says so: one skipped check named ``screening``, with the reason, and a gap on
    the data card. The skipped checks are a list from here on; None is a workspace that no
    screening has recorded."""
    reason = not_run_reason(answer)
    screened = answer["screening"] if reason is None else {}
    found = screened.get("findings", [])
    put_findings(ws, [_finding(e) for e in found], drop_prefix=PREFIX)
    put_anomalies(
        ws,
        [_missing_anomaly(e) for e in found if e["check_id"] == _MISSING_MODEL],
        drop_prefix=_MISSING_ANOMALY,
    )
    skipped = [_not_run(reason)] if reason is not None else screened["not_applicable"]
    kept = [s for s in ws.get(SKIPPED_CHECKS) or [] if s["check_id"] in MEASUREMENT_ANOMALIES]
    put(ws, SKIPPED_CHECKS, [*skipped, *kept], Actor.code)
    _put_card_gap(ws, [] if reason is None else [_not_run_gap(reason)])


def note_unchecked_anomalies(ws: Workspace) -> None:
    """Say that the anomalies of measurement were not looked for: the output firewall withheld the
    answer that finds them, and no finding of them then means nothing. A later screening keeps
    these entries, because it does not look for these anomalies either."""
    unchecked = [
        {"check_id": name, "columns": [], "reason": _ANOMALIES_WITHHELD}
        for name in MEASUREMENT_ANOMALIES
    ]
    put(ws, SKIPPED_CHECKS, [*(ws.get(SKIPPED_CHECKS) or []), *unchecked], Actor.code)


def _put_card_gap(ws: Workspace, gap: list[str]) -> None:
    """The gap of a screening that could not run, on the data card: the one of an earlier screening
    goes, the one of this screening stays once."""
    card = ws.get("data_card")
    if not card:
        return
    kept = [g for g in card["gaps"] if not g.startswith(_NOT_RUN_GAP)]
    gaps = list(dict.fromkeys([*kept, *gap]))
    if gaps != card["gaps"]:
        put(ws, "data_card", {**card, "gaps": gaps}, Actor.code)


def skipped_for_pairs(ws: Workspace) -> list[dict[str, Any]] | None:
    """The skipped checks as the fitness of a pair reads them: None, a screening that has not run,
    when none was recorded. A screening that could not run is the one entry that says why, so the
    pair states the reason."""
    skipped: list[dict[str, Any]] | None = ws.get(SKIPPED_CHECKS)
    return skipped


def card_gaps(answer: dict[str, Any]) -> list[str]:
    """What the data card says about a screening that could not run and about the checks that broke
    on this table."""
    if (reason := not_run_reason(answer)) is not None:
        return [_not_run_gap(reason)]
    return [
        f"The screening check {s['check_id']} reached no conclusion on "
        f"{', '.join(s['columns']) or 'this table'} ({s['reason']})."
        for s in answer["screening"]["not_applicable"]
        if s["reason"] in _CARD_REASONS
    ]


def refresh(ctx: RunContext, ws: Workspace) -> None:
    """Screen the table again with the outcomes and exposures of the question map. Names are kept
    only when the table has them: a column made by the recipe is not in the table screened."""
    present = set(columns_of(ws))
    rows = question_rows(ws)

    def named(kind: str) -> list[str]:
        return [r["column"] for r in rows if r["kind"] == kind and r["column"] in present]

    outcomes = declared_outcomes(ws)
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
    try:
        (answer,) = tables.answered(ctx, ws, PRIMARY, [call])
    except StepError as error:
        # the output firewall of a runner stopped the job, which ends as a failed job: the question
        # or the outcome is already stored, so the findings of the last screening, which may have
        # read an outcome as a measurement, must not outlive it. A runner that is away or holds
        # another file is no screening answer and stops the step as before.
        if error.code != _RUNNER_FAILED:
            raise
        answer = {"error": _RUNNER_STOPPED}
    record(ws, answer)
