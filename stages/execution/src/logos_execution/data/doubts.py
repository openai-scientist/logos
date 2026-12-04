"""The forks that answer the doubts of the dataset stage. A value that looks wrong to a statistical
check stays in the table, so the main program reads it; each doubt the locked plan carries is run
the other way here and published beside the main result. A fork changes no verdict and no grade.

A suspect code, a far value and a rule nobody confirmed each have a fork of their own: the main
program without the rows that hold them. The doubts that cells are missing because of their own
value share one fork per hypothesis, because one imputation of the program's variables answers all
of them. It shifts only
the imputed outcome, so a doubt about another column is answered under missing at random only, and
the fork says so."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from logos_analysis.frame import missing_codes
from logos_analysis.program import prepare
from logos_contract.artifacts import DataCard, IndexedExperiment, MissingCodes
from logos_tables.checks import DataCheck, failing_mask
from logos_tables.numeric_anomalies import far_from_middle

from logos_execution.data.missingness import sensitivity_result
from logos_execution.data.results import program_result
from logos_execution.data.subgroups import unit_column
from logos_execution.settings import ExecutionSettings

DATA_DOUBT = "data_doubt"
MISSING_NOT_AT_RANDOM = "missing_not_at_random"
SUSPECT_CODE = "suspect_code"
EXTREME_VALUES = "extreme_values"
UNCONFIRMED_RULE = "unconfirmed_rule"


def fork_groups(hypothesis: dict[str, Any]) -> list[list[dict[str, Any]]]:
    """The doubts of one hypothesis of the plan, one list per fork: the doubts about missing cells
    together, then every other doubt alone."""
    requests = list(hypothesis.get("sensitivity_requests") or [])
    missing = [r for r in requests if r["kind"] == MISSING_NOT_AT_RANDOM]
    return [
        *([missing] if missing else []),
        *([r] for r in requests if r["kind"] != MISSING_NOT_AT_RANDOM),
    ]


def _doubted_rows(
    request: dict[str, Any], frame: pd.DataFrame, card: DataCard
) -> tuple[np.ndarray | None, str]:
    """Which rows hold the doubted values, and the rule in words. The rows are None, with the
    reason in place of the rule, when the doubt cannot be located. The request states what to look
    for: the code of a suspect-code doubt, the distance of an extreme-values doubt (the distance
    the dataset stage's check used). A far value is judged among the values the card does not
    declare as missing, as that check judged it."""
    column = request["column"]
    if column not in frame.columns:
        return None, f"the table has no column {column}"
    if request["kind"] == UNCONFIRMED_RULE:
        stated = request.get("rule")
        if stated is None:
            return None, f"the request does not state the rule of {column}"
        rows = failing_mask(frame, DataCheck(id=request["id"], columns=[column], **stated))
        return rows.to_numpy(dtype=bool), f"{column} breaking a rule nobody confirmed"
    if request["kind"] == EXTREME_VALUES:
        distance = request.get("distance")
        if distance is None:
            return None, f"the request does not state the distance for the values of {column}"
        variable = card.variable(column)
        declared = missing_codes(variable) if variable is not None else []
        rows = far_from_middle(frame[column], distance, declared).to_numpy(dtype=bool)
        return rows, f"{column} more than {distance:g} robust spreads from its median"
    value = request.get("value")
    if value is None:
        return None, f"the request does not state the suspect code of {column}"
    numbers = pd.to_numeric(frame[column], errors="coerce")
    return numbers.eq(float(value)).to_numpy(dtype=bool), f"{column} equal to {value}"


def _missing_fork(
    requests: list[dict[str, Any]],
    program: IndexedExperiment,
    card: DataCard,
    frame: pd.DataFrame,
    keep: np.ndarray,
    seed: int,
    limits: ExecutionSettings,
) -> dict[str, Any]:
    """The imputation with shifted outcomes, at any share of incomplete rows."""
    body = sensitivity_result(
        program,
        card,
        frame,
        keep,
        seed,
        share_at=0.0,
        imputations=limits.sensitivity_imputations,
        deltas=limits.sensitivity_deltas,
        min_cell=limits.min_cell,
    )
    shifted = program.outcome[0]
    return {
        **body,
        "shifted_column": shifted,
        "not_shifted": [r["column"] for r in requests if r["column"] != shifted],
    }


def _read_as_missing(request: dict[str, Any], program: IndexedExperiment) -> Any:
    """The rule of the main program that leaves out the rows this doubt names, when the researcher
    read the code as missing: the main program already reads without them, so the fork reads with
    them."""
    value = request.get("value")
    if request["kind"] != SUSPECT_CODE or value is None:
        return None
    return next(
        (
            r
            for r in program.drop_rows
            if r.variable == request["column"] and r.value == float(value)
        ),
        next(
            (
                r
                for r in program.missing_codes
                if r.variable == request["column"] and float(value) in r.codes
            ),
            None,
        ),
    )


def _fork_with_rows(
    rule: Any,
    said: str,
    program: IndexedExperiment,
    card: DataCard,
    frame: pd.DataFrame,
    keep: np.ndarray,
    seed: int,
    limits: ExecutionSettings,
    merge_rare_below: int | None,
) -> dict[str, Any]:
    """The fork of a code the main program leaves out: the main program on the rows the rule
    leaves in, and the rows it took out. ``rows_added`` counts the rows the fork reads and the
    main program does not; under the minimum cell it is hidden, and so is ``n_used``."""
    field = "missing_codes" if isinstance(rule, MissingCodes) else "drop_rows"
    wider = program.model_copy(update={field: [r for r in getattr(program, field) if r != rule]})
    unit = unit_column(frame)
    both = [
        prepare(p, card, frame, seed, keep, unit_column=unit, merge_rare_below=merge_rare_below)
        for p in (program, wider)
    ]
    if any(isinstance(b, str) for b in both):
        gap = next(b for b in both if isinstance(b, str))
        return {"status": "gap", "gap": gap, "rule": said}
    added = len(both[1].frame) - len(both[0].frame)
    if added == 0:
        return {"status": "not_needed", "rule": said, "rows_added": 0}
    result = program_result(
        wider,
        card,
        frame,
        keep,
        seed,
        limits.permutation_k,
        kind=DATA_DOUBT,
        merge_rare_below=merge_rare_below,
    )
    if result.get("estimate") is None:
        return {"status": "gap", "gap": result.get("not_computed"), "rule": said}
    shown = added >= limits.min_cell
    return {
        "status": "done",
        "rule": f"{said}, kept (the main program leaves them out)",
        "rows_added": added if shown else f"<{limits.min_cell}",
        "n_used": result["n_used"] if shown else None,
        "estimate": result["estimate"],
        "se_method": result.get("se_method"),
        "permutation_p": result.get("permutation_p"),
        "fallback": result.get("fallback"),
    }


def fork_body(
    requests: list[dict[str, Any]],
    program: IndexedExperiment,
    card: DataCard,
    frame: pd.DataFrame,
    keep: np.ndarray,
    seed: int,
    limits: ExecutionSettings,
    merge_rare_below: int | None,
) -> dict[str, Any]:
    """What one fork found on the rows ``keep`` selects. ``status`` is ``done``, ``not_needed`` (no
    row the main program uses holds a doubted value, so the fork would be the main program) or
    ``gap``. ``rows_left_out`` counts the rows the main program uses and the fork leaves out; when
    that count is under the minimum cell it is hidden, and so is ``n_used``, which with the public
    number of rows of the main program would give it away."""
    if requests[0]["kind"] == MISSING_NOT_AT_RANDOM:
        return _missing_fork(requests, program, card, frame, keep, seed, limits)
    doubted, rule = _doubted_rows(requests[0], frame, card)
    if doubted is None:
        return {"status": "gap", "gap": rule}
    if (read := _read_as_missing(requests[0], program)) is not None:
        return _fork_with_rows(
            read, rule, program, card, frame, keep, seed, limits, merge_rare_below
        )
    main = prepare(
        program,
        card,
        frame,
        seed,
        keep,
        unit_column=unit_column(frame),
        merge_rare_below=merge_rare_below,
    )
    if isinstance(main, str):
        return {"status": "gap", "gap": main, "rule": rule}
    left_out = int(doubted[frame.index.get_indexer(main.frame.index)].sum())
    if left_out == 0:
        return {"status": "not_needed", "rule": rule, "rows_left_out": 0}
    result = program_result(
        program,
        card,
        frame,
        keep & ~doubted,
        seed,
        limits.permutation_k,
        kind=DATA_DOUBT,
        merge_rare_below=merge_rare_below,
    )
    if result.get("estimate") is None:
        return {"status": "gap", "gap": result.get("not_computed"), "rule": rule}
    shown = left_out >= limits.min_cell
    return {
        "status": "done",
        "rule": rule,
        "rows_left_out": left_out if shown else f"<{limits.min_cell}",
        "n_used": result["n_used"] if shown else None,
        "estimate": result["estimate"],
        "se_method": result.get("se_method"),
        "permutation_p": result.get("permutation_p"),
        "fallback": result.get("fallback"),
        **(
            {"separation_merged": result["separation_merged"]}
            if result.get("separation_merged")
            else {}
        ),
    }
