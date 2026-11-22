"""The test of each rival explanation the plan names, run by code right after the unseal.

The hypothesis stage names the rivals of a hypothesis (a confounder, a mediator, a direct effect of
another column, the order of time, selection, measurement error) and the design stage says which
the adjustment of the main program handles. After the unseal code computes, for each rival that
names columns, the main program once more on the confirmation rows:

- when the main program adjusts for every column of the rival, without them: how far the
  adjustment moved the estimate;
- else with them added: what is left of the estimate when they are held fixed.

A confounder that names no column is the cause no column measures: its test is the E-value of the
main estimate, which code computed with the verdicts. A rival of the order of time, of how the rows
were selected or of how a column was measured cannot be told apart on the rows of the table, and
the entry says why. The kind of a rival changes only how its result is read (``report.rivals``).

Every test is post hoc and computed once: no verdict, grade, flag or assessment reads it."""

from __future__ import annotations

from typing import Any

from logos_analysis.program import outcome_sources
from logos_contract.artifacts import IndexedExperiment
from logos_engine import RunContext
from logos_engine.harness import Workspace

from logos_execution import names, programs
from logos_execution.data.results import program_result
from logos_execution.data.tables import part_rows
from logos_execution.workspace import (
    DataUnavailable,
    base_seed,
    card_for,
    held,
    lock_of,
    mapping,
    plan_of,
    put,
)

KEY = "rival_tests"
#: The seed of the test of rival ``n`` of the run counts from the base seed plus this offset.
RIVAL_OFFSET = 6000
WITHOUT, WITH, EVALUE, NOT_TESTABLE, GAP = "without", "with", "evalue", "not_testable", "gap"
COMPUTED_ONCE = "a test after the unseal runs one computation; no second path checks it"
#: Why the rows of the table cannot tell a rival of these kinds from the hypothesis.
UNTESTABLE = {
    "reverse_order": "rows measured at one time cannot show which of the two came first; the "
    "time order the dictionary records is what speaks to it",
    "selection": "the table holds only the rows that were selected, so it cannot show how the "
    "people left out would have answered",
    "measurement_error": "the table holds one measurement of each column, so it cannot show how "
    "far a measurement is off",
}


def barred_columns(main: IndexedExperiment) -> set[str]:
    """The columns a rival may not add as a covariate: the exposure and the outcome of the main
    program, and the columns its transforms read to make them."""
    program = main.model_dump(mode="json")
    return {
        *main.exposure,
        *main.outcome,
        *outcome_sources(program),
        *outcome_sources({**program, "outcome": program["exposure"]}),
    }


def _rival_test(
    ctx: RunContext,
    ws: Workspace,
    hypothesis: dict[str, Any],
    rival: dict[str, Any],
    number: int,
) -> dict[str, Any]:
    hid = hypothesis["id"]
    main = programs.main_program(plan_of(ws), hid)
    entry: dict[str, Any] = {
        "id": f"{hid}.rival{number}",
        "hypothesis_id": hid,
        "analysis": "rival",
        "rival": rival,
        "computed_once": COMPUTED_ONCE,
    }
    kind, columns = rival.get("kind"), list(rival.get("columns") or [])
    if kind in UNTESTABLE:
        return {**entry, "test": NOT_TESTABLE, "reason": UNTESTABLE[kind]}
    if not columns:
        found = mapping(ws, "evalues").get(hid)
        if not found:
            return {**entry, "test": GAP, "reason": "the main result has no E-value"}
        if "gap" in found:
            return {**entry, "test": GAP, "reason": f"no E-value: {found['gap']}"}
        return {**entry, "test": EVALUE, "evalue": found}
    barred = barred_columns(main)
    # a rival such as a mediator names the whole path, the exposure and the outcome with it: the
    # test holds fixed the other columns it names
    named = [c for c in columns if c in barred]
    columns = [c for c in columns if c not in barred]
    if not columns:
        return {
            **entry,
            "test": GAP,
            "reason": f"{', '.join(named)} is the exposure or the outcome of the main program",
        }
    planned = (mapping(ws, "results").get(main.experiment_id) or {}).get("estimate")
    if planned is None:
        return {**entry, "test": GAP, "reason": "the main program has no estimate to compare"}
    adjusted = set(main.covariates)
    test = WITHOUT if set(columns) <= adjusted else WITH
    covariates = (
        [c for c in main.covariates if c not in columns]
        if test == WITHOUT
        else list(dict.fromkeys([*main.covariates, *columns]))
    )
    variant = main.model_copy(
        update={
            "experiment_id": f"{main.experiment_id}-rival-{number}",
            "covariates": covariates,
            "role": "exploratory",
        }
    )
    seed = base_seed(lock_of(ws)) + RIVAL_OFFSET + number
    entry |= {
        "test": test,
        "experiment_id": variant.experiment_id,
        "covariates": covariates,
        "seed": seed,
        "planned": planned,
    }
    try:
        data = held(ctx, ws)
        card = card_for(ctx, ws, hid, columns)
    except DataUnavailable as error:
        return {**entry, "test": GAP, "reason": str(error)}
    try:
        # no permutations: the test reads how far the estimate moves, not a p value
        result = program_result(
            variant,
            card,
            data.primary,
            part_rows(data.labels, names.CONFIRMATION),
            seed,
            0,
            kind="post_hoc",
        )
    except Exception as error:  # noqa: BLE001 - a failed post hoc test is a gap, not a failed run
        return {**entry, "test": GAP, "reason": f"the test raised {type(error).__name__}"}
    result.pop("seconds")
    return {**entry, "result": result}


def run_rival_tests(ctx: RunContext, ws: Workspace) -> None:
    """Write the object ``rival_tests``: one entry for each rival of each hypothesis of the plan,
    in plan order. A plan that names no rival gives an empty list."""
    found: list[dict[str, Any]] = []
    for hypothesis in plan_of(ws).hypotheses:
        for rival in hypothesis.get("rivals") or []:
            found.append(_rival_test(ctx, ws, hypothesis, dict(rival), len(found) + 1))
    put(ws, KEY, found)
